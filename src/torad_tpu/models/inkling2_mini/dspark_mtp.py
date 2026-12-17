"""3-layer TP=4 DSpark MTP speculative drafter for Inkling 2 Mini (`mtp.safetensors`).

Reuses Inkling 2 Small's production TPU Pallas DSpark kernels (`dspark_qk_rms_rope_v3`,
`dspark_rms_rope_v3`, `dspark_two_way_attn_v3`, `dspark_paged_two_way_attn_v3`, and
`update_global_kv_pages_v3`) directly at Mini's TP=4 geometry:
  - H=2304, I=9216 (I_loc=2304/chip), H_q=24 (6/chip), H_kv=8 (2/chip), D=128
  - Local 1024-token SWA layers [0, 2] + Global paged INT8 layer [1]
  - block_size=8 (K=7 draft tokens), markov_rank=256, target_layer_ids=[5, 23, 41, 48]
  - Native BF16 drafter weights + FP64-folded `hidden_out.{weight,bias}` into vocab-sharded `unembed`.
"""

from __future__ import annotations

import json
import math
import os
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from jax import lax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from torad_tpu.models.inkling2_mini.kernels_fast import (
    bf16_dense_nk_pallas,
    bf16_dense_pallas_v3,
    dspark_swiglu_pallas,
    mini_dspark_markov_greedy_pallas,
    mini_dspark_markov_logits_pallas,
)
from torad_tpu.models.inkling2_mini.moe_ep4_pallas import _should_use_pallas
from torad_tpu.models.inkling2_mini.prefill_kv_pallas import prefill_update_global_kv_pages_pallas
from torad_tpu.models.inkling2_mini.spec import (
    FINAL_LOGIT_SOFTCAPPING,
    HEAD_DIM,
    HIDDEN_SIZE,
    KV_HEADS_PER_CHIP,
    LOCAL_KV_DIM,
    LOCAL_Q_DIM,
    MTP_DRAFT_DEPTH,
    MTP_INTERMEDIATE_SIZE,
    MTP_LOCAL_LAYER_IDS,
    MTP_MARKOV_RANK,
    MTP_NUM_LAYERS,
    MTP_ROPE_THETA,
    PAGE_SIZE,
    Q_HEADS_PER_CHIP,
    RMS_NORM_EPS,
    SLIDING_WINDOW_SIZE,
    UNPADDED_VOCAB_SIZE,
    V5P_NUM_CHIPS,
)
from torad_tpu.kernels.quantization.kv_tokens import quantize_kv_tokens
from torad_tpu.kernels.primitives.fused import (
    dspark_paged_two_way_attn_v3,
    dspark_qk_rms_rope_v3,
    dspark_rms_rope_jax_v3,
    dspark_rms_rope_v3,
    dspark_two_way_attn_v3,
)
from torad_tpu.kernels.primitives.router import (
    update_global_kv_pages_v3,
    update_swa_ring_v3,
)
from torad_tpu.kernels.collectives.gather import all_gather_f32_i32_tp
from torad_tpu.kernels.primitives.prefill import (
    dspark_swa_ring_valid_mask,
    scatter_global_kv_masked,
)

_MTP_LOCAL_TO_SWA_IDX: dict[int, int] = {layer: idx for idx, layer in enumerate(MTP_LOCAL_LAYER_IDS)}
_MTP_NUM_LOCAL_LAYERS: int = len(MTP_LOCAL_LAYER_IDS)  # 2 (layers 0 and 2)
_NEG_INF: float = -1e30
# Decode (`Q <= 8`, any `B`) and tiny prefill chunks write the local SWA context ring with Small's aliased
# in-place kernel. Wider prefill chunks keep the masked XLA scatter (windowed to the trailing ring).
_DSPARK_INPLACE_SWA_MAX_TOKENS: int = 16


class MiniDSparkWeights(NamedTuple):
    """4-chip TP=4 weights for Mini's official 3-layer DSpark MTP drafter (MXU `(K, N)` layout)."""

    # Per-layer stacked (3, ...)
    input_norm: jax.Array      # (3, 2304) bf16
    post_attn_norm: jax.Array  # (3, 2304) bf16
    dflare_norm: jax.Array     # (3, 2304) bf16
    qkv_proj: jax.Array        # (3, 4, 2304, 1280) bf16 (sharded axis 1 -> [q(768), k(256), v(256)])
    kv_ctx_proj: jax.Array     # (3, 4, 2304, 512) bf16  (sharded axis 1 -> [k_ctx(256), v_ctx(256)])
    o_proj: jax.Array          # (3, 3072, 2304) bf16    (sharded axis 1 -> 768/chip, direct (K, N))
    q_norm: jax.Array          # (3, 128) bf16
    k_norm: jax.Array          # (3, 128) bf16
    k_norm_ctx: jax.Array      # (3, 128) bf16
    gate_up_proj: jax.Array    # (3, 4, 2304, 4608) bf16 (sharded axis 1 -> [gate(2304), up(2304)])
    down_proj: jax.Array       # (3, 9216, 2304) bf16    (sharded axis 1 -> 2304/chip, direct (K, N))

    # Top-level draft & recurrent Markov head
    final_norm: jax.Array      # (2304,) bf16
    fuse_alpha: jax.Array      # (4, 4) float32 (softmax(fuse_weight, axis=-1))
    mask_embed: jax.Array      # (2304,) bf16
    markov_dflare_norm: jax.Array  # (2304,) bf16
    markov_w1: jax.Array       # (V, 256) bf16 (replicated ~98 MiB)
    rnn_proj_w: jax.Array      # (512 + 4608, 768) bf16 (direct (K, N): [:512] step, [512:] ctx)
    rnn_proj_b: jax.Array      # (768,) float32
    fold_weight: jax.Array     # (256, V) bf16 (sharded axis 1 -> V_loc/chip, direct RHS)
    fold_bias: jax.Array       # (V,) bf16     (sharded axis 0 -> V_loc/chip)


class MiniDSparkKVCache(NamedTuple):
    """4-chip TP=4 split KV cache for Mini's 3-layer DSpark MTP drafter.

    - Layers 0 & 2 (`local_layer_ids=[0, 2]`): 1024-token BF16 SWA ring per slot.
    - Layer 1 (global): full-context paged INT8 KV sharing the target engine's `block_tables`.
    - `last_f_rnn`: per-slot Markov anchor feature `(max_slots, 2304)` resident on TPU.
    """

    k_ctx_swa: jax.Array      # (2, max_slots, 8, 1024, 128) bf16 -> 2 kv heads/chip
    v_ctx_swa: jax.Array      # (2, max_slots, 8, 1024, 128) bf16 -> 2 kv heads/chip
    ctx_pos_swa: jax.Array    # (max_slots, 1024) int32
    k_pages_glob: jax.Array   # (1, num_phys_pages, 8, 1024, 128) int8 -> 2 kv heads/chip
    v_pages_glob: jax.Array   # (1, num_phys_pages, 8, 1024, 128) int8 -> 2 kv heads/chip
    k_scales_glob: jax.Array  # (1, num_phys_pages, 8, 8, 128) bf16 -> 2 kv heads/chip
    v_scales_glob: jax.Array  # (1, num_phys_pages, 8, 8, 128) bf16 -> 2 kv heads/chip
    last_f_rnn: jax.Array     # (max_slots, 2304) bf16


def mini_dspark_weight_specs() -> MiniDSparkWeights:
    rep = P()
    sh0_1d = P("tp")
    sh1_2 = P(None, "tp")
    sh1_3 = P(None, "tp", None)
    sh1_4 = P(None, "tp", None, None)
    return MiniDSparkWeights(
        input_norm=rep,
        post_attn_norm=rep,
        dflare_norm=rep,
        qkv_proj=sh1_4,
        kv_ctx_proj=sh1_4,
        o_proj=sh1_3,
        q_norm=rep,
        k_norm=rep,
        k_norm_ctx=rep,
        gate_up_proj=sh1_4,
        down_proj=sh1_3,
        final_norm=rep,
        fuse_alpha=rep,
        mask_embed=rep,
        markov_dflare_norm=rep,
        markov_w1=rep,
        rnn_proj_w=rep,
        rnn_proj_b=rep,
        fold_weight=sh1_2,
        fold_bias=sh0_1d,
    )


def mini_dspark_kv_specs() -> MiniDSparkKVCache:
    sh2_5 = P(None, None, "tp", None, None)
    return MiniDSparkKVCache(
        k_ctx_swa=sh2_5,
        v_ctx_swa=sh2_5,
        ctx_pos_swa=P(),
        k_pages_glob=sh2_5,
        v_pages_glob=sh2_5,
        k_scales_glob=sh2_5,
        v_scales_glob=sh2_5,
        last_f_rnn=P(),
    )


def allocate_mini_dspark_kv_cache(
    mesh: Mesh,
    *,
    max_slots: int = 32,
    num_phys_pages: int = 512,
    swa_window: int = SLIDING_WINDOW_SIZE,
) -> MiniDSparkKVCache:
    """Allocate sharded 4-chip DSpark split KV state matching Small's paged INT8 + SWA layouts."""
    specs = mini_dspark_kv_specs()
    n_kv = KV_HEADS_PER_CHIP * V5P_NUM_CHIPS  # 8

    def _zeros(shape, dtype, spec):
        return jax.jit(lambda: jnp.zeros(shape, dtype=dtype), out_shardings=NamedSharding(mesh, spec))()

    def _ones(shape, dtype, spec):
        return jax.jit(lambda: jnp.ones(shape, dtype=dtype), out_shardings=NamedSharding(mesh, spec))()

    def _neg1(shape, dtype, spec):
        return jax.jit(lambda: jnp.full(shape, -1, dtype=dtype), out_shardings=NamedSharding(mesh, spec))()

    return MiniDSparkKVCache(
        k_ctx_swa=_zeros((_MTP_NUM_LOCAL_LAYERS, max_slots, n_kv, swa_window, HEAD_DIM), jnp.bfloat16, specs.k_ctx_swa),
        v_ctx_swa=_zeros((_MTP_NUM_LOCAL_LAYERS, max_slots, n_kv, swa_window, HEAD_DIM), jnp.bfloat16, specs.v_ctx_swa),
        ctx_pos_swa=_neg1((max_slots, swa_window), jnp.int32, specs.ctx_pos_swa),
        k_pages_glob=_zeros((1, num_phys_pages, n_kv, PAGE_SIZE, HEAD_DIM), jnp.int8, specs.k_pages_glob),
        v_pages_glob=_zeros((1, num_phys_pages, n_kv, PAGE_SIZE, HEAD_DIM), jnp.int8, specs.v_pages_glob),
        k_scales_glob=_ones((1, num_phys_pages, n_kv, 8, 128), jnp.bfloat16, specs.k_scales_glob),
        v_scales_glob=_ones((1, num_phys_pages, n_kv, 8, 128), jnp.bfloat16, specs.v_scales_glob),
        last_f_rnn=_zeros((max_slots, HIDDEN_SIZE), jnp.bfloat16, specs.last_f_rnn),
    )


# ---------------------------------------------------------------------------
# Official `mtp.safetensors` Packer & Streaming Loader (TP=4, FP64-Folded Head)
# ---------------------------------------------------------------------------
_ST_NP_DTYPE = {
    "BF16": ml_dtypes.bfloat16,
    "F16": np.float16,
    "F32": np.float32,
}


def _put_sharded(arr: np.ndarray, mesh: Mesh, spec: P) -> jax.Array:
    sharding = NamedSharding(mesh, spec)
    np_arr = np.asarray(arr)
    return jax.make_array_from_callback(
        np_arr.shape,
        sharding,
        lambda idx: np.ascontiguousarray(np_arr[idx]),
    )


def pack_mini_dspark_weights_tp4(
    raw: Mapping[str, np.ndarray | jax.Array],
    unembed: np.ndarray | jax.Array,
    mesh: Mesh,
) -> MiniDSparkWeights:
    """Pack raw `mtp.safetensors` tensors + target `unembed` into sharded 4-chip `MiniDSparkWeights`."""
    n_chips = int(mesh.shape["tp"])
    if n_chips != V5P_NUM_CHIPS:
        raise ValueError(f"Expected 4-chip ('tp',) mesh, got tp={n_chips}")

    def get(name: str, dtype=None) -> np.ndarray:
        arr = np.asarray(raw[name])
        if dtype is not None and arr.dtype != dtype:
            arr = arr.astype(dtype)
        return arr

    specs = mini_dspark_weight_specs()
    bf16 = ml_dtypes.bfloat16

    fuse_w = get("fuse_weight", np.float32)  # (4, 4)
    if fuse_w.shape != (MTP_NUM_LAYERS + 1, 4):
        raise ValueError(f"Expected fuse_weight shape {(MTP_NUM_LAYERS + 1, 4)}, got {fuse_w.shape}")
    fuse_shift = fuse_w - np.max(fuse_w, axis=-1, keepdims=True)
    fuse_alpha = (np.exp(fuse_shift) / np.sum(np.exp(fuse_shift), axis=-1, keepdims=True)).astype(np.float32)

    i_loc = MTP_INTERMEDIATE_SIZE // n_chips  # 2304
    in_norms, post_norms, df_norms = [], [], []
    qkv_list, kv_ctx_list, o_list = [], [], []
    qn_list, kn_list, knc_list = [], [], []
    gu_list, down_list = [], []

    for il in range(MTP_NUM_LAYERS):
        p = f"layers.{il}."
        in_norms.append(get(p + "input_layernorm.weight", bf16))
        post_norms.append(get(p + "post_attention_layernorm.weight", bf16))
        df_norms.append(get(p + "dflare_norm.weight", bf16))
        qn_list.append(get(p + "self_attn.q_norm.weight", bf16))
        kn_list.append(get(p + "self_attn.k_norm.weight", bf16))
        knc_list.append(get(p + "self_attn.k_norm_ctx.weight", bf16))

        wq = get(p + "self_attn.q_proj.weight", bf16)
        wk = get(p + "self_attn.k_proj.weight", bf16)
        wv = get(p + "self_attn.v_proj.weight", bf16)
        wkc = get(p + "self_attn.k_proj_ctx.weight", bf16)
        wvc = get(p + "self_attn.v_proj_ctx.weight", bf16)
        wo = get(p + "self_attn.o_proj.weight", bf16)
        wg = get(p + "mlp.gate_proj.weight", bf16)
        wu = get(p + "mlp.up_proj.weight", bf16)
        wd = get(p + "mlp.down_proj.weight", bf16)

        qkv_chips, kv_ctx_chips, gu_chips = [], [], []
        for c in range(n_chips):
            qkv_chips.append(
                np.ascontiguousarray(
                    np.concatenate(
                        [
                            wq[c * LOCAL_Q_DIM : (c + 1) * LOCAL_Q_DIM],
                            wk[c * LOCAL_KV_DIM : (c + 1) * LOCAL_KV_DIM],
                            wv[c * LOCAL_KV_DIM : (c + 1) * LOCAL_KV_DIM],
                        ],
                        axis=0,
                    ).T
                )
            )
            kv_ctx_chips.append(
                np.ascontiguousarray(
                    np.concatenate(
                        [
                            wkc[c * LOCAL_KV_DIM : (c + 1) * LOCAL_KV_DIM],
                            wvc[c * LOCAL_KV_DIM : (c + 1) * LOCAL_KV_DIM],
                        ],
                        axis=0,
                    ).T
                )
            )
            gu_chips.append(
                np.ascontiguousarray(
                    np.concatenate(
                        [
                            wg[c * i_loc : (c + 1) * i_loc],
                            wu[c * i_loc : (c + 1) * i_loc],
                        ],
                        axis=0,
                    ).T
                )
            )
        qkv_list.append(np.stack(qkv_chips, axis=0))
        kv_ctx_list.append(np.stack(kv_ctx_chips, axis=0))
        o_list.append(np.ascontiguousarray(wo.T))
        gu_list.append(np.stack(gu_chips, axis=0))
        down_list.append(np.ascontiguousarray(wd.T))

    final_norm = get("norm.weight", bf16)
    mask_embed = get("mask_embed", bf16)
    markov_df = get("markov_head.dflare_norm.weight", bf16)
    markov_w1 = get("markov_head.markov_w1.weight", bf16)
    rnn_proj_w = np.ascontiguousarray(get("markov_head.rnn_proj.weight", bf16).T)
    rnn_proj_b = get("markov_head.rnn_proj.bias", np.float32)

    # FP64-fold `markov_head.hidden_out.{weight,bias}` into vocab-sharded `unembed` per chip.
    ho_w = get("markov_head.hidden_out.weight", np.float64)  # (2304, 256)
    ho_b = get("markov_head.hidden_out.bias", np.float64)    # (2304,)
    unemb_np = np.asarray(unembed)
    vocab = int(unemb_np.shape[0])
    if vocab % n_chips != 0:
        raise ValueError(f"Unembed vocab {vocab} not divisible by {n_chips}")
    v_loc = vocab // n_chips
    fold_w_parts, fold_b_parts = [], []
    for c in range(n_chips):
        u_c = unemb_np[c * v_loc : (c + 1) * v_loc].astype(np.float64)
        fold_w_parts.append(np.ascontiguousarray((u_c @ ho_w).astype(np.float32).astype(bf16).T))
        fold_b_parts.append((u_c @ ho_b).astype(np.float32).astype(bf16))
    fold_w = np.concatenate(fold_w_parts, axis=1)  # (256, V) bf16
    fold_b = np.concatenate(fold_b_parts, axis=0)  # (V,) bf16

    return MiniDSparkWeights(
        input_norm=_put_sharded(np.stack(in_norms, axis=0), mesh, specs.input_norm),
        post_attn_norm=_put_sharded(np.stack(post_norms, axis=0), mesh, specs.post_attn_norm),
        dflare_norm=_put_sharded(np.stack(df_norms, axis=0), mesh, specs.dflare_norm),
        qkv_proj=_put_sharded(np.stack(qkv_list, axis=0), mesh, specs.qkv_proj),
        kv_ctx_proj=_put_sharded(np.stack(kv_ctx_list, axis=0), mesh, specs.kv_ctx_proj),
        o_proj=_put_sharded(np.stack(o_list, axis=0), mesh, specs.o_proj),
        q_norm=_put_sharded(np.stack(qn_list, axis=0), mesh, specs.q_norm),
        k_norm=_put_sharded(np.stack(kn_list, axis=0), mesh, specs.k_norm),
        k_norm_ctx=_put_sharded(np.stack(knc_list, axis=0), mesh, specs.k_norm_ctx),
        gate_up_proj=_put_sharded(np.stack(gu_list, axis=0), mesh, specs.gate_up_proj),
        down_proj=_put_sharded(np.stack(down_list, axis=0), mesh, specs.down_proj),
        final_norm=_put_sharded(final_norm, mesh, specs.final_norm),
        fuse_alpha=_put_sharded(fuse_alpha, mesh, specs.fuse_alpha),
        mask_embed=_put_sharded(mask_embed, mesh, specs.mask_embed),
        markov_dflare_norm=_put_sharded(markov_df, mesh, specs.markov_dflare_norm),
        markov_w1=_put_sharded(markov_w1, mesh, specs.markov_w1),
        rnn_proj_w=_put_sharded(rnn_proj_w, mesh, specs.rnn_proj_w),
        rnn_proj_b=_put_sharded(rnn_proj_b, mesh, specs.rnn_proj_b),
        fold_weight=_put_sharded(fold_w, mesh, specs.fold_weight),
        fold_bias=_put_sharded(fold_b, mesh, specs.fold_bias),
    )


def resolve_mini_mtp_source(source: str | Path, *, base_source: str | None = None, is_url: bool = False) -> str:
    """Resolve an explicit `mtp.safetensors` path/URL or auto-discover beside a Mini checkpoint."""
    raw = str(source).strip()
    if raw.lower() in ("auto", "mtp.safetensors") and base_source is not None:
        if is_url:
            return f"{base_source.rstrip('/')}/mtp.safetensors"
        return str(Path(base_source) / "mtp.safetensors")
    if raw.startswith(("http://", "https://", "gs://", "s3://")):
        return raw if raw.lower().split("?", 1)[0].endswith(".safetensors") else f"{raw.rstrip('/')}/mtp.safetensors"
    p = Path(raw).expanduser()
    if p.is_dir():
        return str(p / "mtp.safetensors")
    if "/" in raw and not p.exists():
        # HF repo[@revision] shorthand, e.g. thinkingmachines/Inkling-2-Mini@ed40e7da...
        repo, _, rev = raw.partition("@")
        rev = rev or "main"
        return f"https://huggingface.co/{repo}/resolve/{rev}/mtp.safetensors"
    return str(p)


def load_mini_dspark_tp4(
    mtp_source: str | Path,
    unembed: np.ndarray | jax.Array,
    mesh: Mesh,
    *,
    cache_path: Path | None = None,
) -> MiniDSparkWeights:
    """Load official Mini `mtp.safetensors` from disk, HF repo, HTTP(S), or GCS onto 4 TPU chips."""
    from torad_tpu.models.inkling2_small.loader.gguf_stream_loader import (
        _is_remote_source,
        download_file_parallel,
    )

    resolved = resolve_mini_mtp_source(mtp_source)
    cleanup_tmp = False
    if _is_remote_source(resolved):
        if cache_path is None:
            cache_path = Path(f"/tmp/mini_dspark_mtp_{os.getpid()}.safetensors")
            cleanup_tmp = True
        local_path = download_file_parallel(resolved, cache_path, max_workers=16)
    else:
        local_path = Path(resolved).expanduser()
        if not local_path.is_file():
            raise FileNotFoundError(f"Mini DSpark mtp.safetensors not found at {local_path}")

    try:
        with local_path.open("rb") as fh:
            raw8 = fh.read(8)
            if len(raw8) != 8:
                raise ValueError(f"Truncated safetensors header in {local_path}")
            hlen = struct.unpack("<Q", raw8)[0]
            hdr = json.loads(fh.read(hlen).decode("utf-8"))
            data_start = 8 + hlen

            tensors: dict[str, np.ndarray] = {}
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                dt_str = str(meta["dtype"])
                if dt_str not in _ST_NP_DTYPE:
                    raise ValueError(f"Unsupported MTP tensor dtype {dt_str!r} for {name}")
                lo, hi = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                fh.seek(data_start + lo)
                buf = fh.read(hi - lo)
                if len(buf) != hi - lo:
                    raise EOFError(f"Truncated read for {name} in {local_path}")
                shape = tuple(int(d) for d in meta["shape"])
                tensors[name] = np.frombuffer(buf, dtype=_ST_NP_DTYPE[dt_str]).reshape(shape)
        return pack_mini_dspark_weights_tp4(tensors, unembed, mesh)
    finally:
        if cleanup_tmp:
            try:
                local_path.unlink(missing_ok=True)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# DSpark Math Primitives
# ---------------------------------------------------------------------------
def _rms_norm(x: jax.Array, weight: jax.Array) -> jax.Array:
    xf = x.astype(jnp.float32)
    inv = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(RMS_NORM_EPS))
    return (xf * inv * weight.astype(jnp.float32)).astype(jnp.bfloat16)


def _mix_rmsnorm(targets: jax.Array, alpha: jax.Array, weight: jax.Array) -> jax.Array:
    """`RMSNorm(sum_t alpha[t] * targets[..., t, :])` matching vLLM ops/dspark.py."""
    mixed = jnp.einsum("...td,t->...d", targets.astype(jnp.float32), alpha.astype(jnp.float32))
    return _rms_norm(mixed, weight)


def _bf16_mm_kn(x: jax.Array, w_kn: jax.Array, *, out_dtype=jnp.bfloat16) -> jax.Array:
    y = lax.dot_general(
        x.astype(jnp.bfloat16),
        w_kn.astype(jnp.bfloat16),
        (((x.ndim - 1,), (0,)), ((), ())),
        precision=lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    return y if out_dtype == jnp.float32 else y.astype(jnp.bfloat16)


def _bf16_mm_nk(x: jax.Array, w_nk: jax.Array, *, out_dtype=jnp.bfloat16) -> jax.Array:
    y = lax.dot_general(
        x.astype(jnp.bfloat16),
        w_nk.astype(jnp.bfloat16),
        (((x.ndim - 1,), (1,)), ((), ())),
        precision=lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    return y if out_dtype == jnp.float32 else y.astype(jnp.bfloat16)


def _markov_gate(raw: jax.Array, state: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Exact BF16 recurrent Markov head gating (vLLM ops/dspark.py:markov_gate)."""
    rank = state.shape[-1]
    r_bf = raw.astype(jnp.bfloat16).astype(jnp.float32)
    gate_in = r_bf[..., :rank]
    cand_in = r_bf[..., rank : 2 * rank]
    out_in = r_bf[..., 2 * rank : 3 * rank]
    st_f = state.astype(jnp.float32)

    gate = jax.nn.sigmoid(gate_in).astype(jnp.bfloat16).astype(jnp.float32)
    cand = jnp.tanh(cand_in).astype(jnp.bfloat16).astype(jnp.float32)
    keep = (gate * st_f).astype(jnp.bfloat16).astype(jnp.float32)
    upd = ((jnp.float32(1.0) - gate).astype(jnp.bfloat16).astype(jnp.float32) * cand).astype(jnp.bfloat16).astype(jnp.float32)
    new_state = (keep + upd).astype(jnp.bfloat16)
    latent = jnp.tanh(out_in).astype(jnp.bfloat16)
    return new_state, latent


def _apply_ctx_rope(k_raw: jax.Array, k_norm_ctx: jax.Array, positions: jax.Array, *, use_pallas: bool | None) -> jax.Array:
    if _should_use_pallas(use_pallas):
        return dspark_rms_rope_v3(k_raw, k_norm_ctx, positions, freq_base=MTP_ROPE_THETA, eps=RMS_NORM_EPS)
    return dspark_rms_rope_jax_v3(k_raw, k_norm_ctx, positions, freq_base=MTP_ROPE_THETA, eps=RMS_NORM_EPS)


# ---------------------------------------------------------------------------
# Split-KV Context Commit & On-Device Drafting (Reusing Small Pallas Kernels)
# ---------------------------------------------------------------------------
def dspark_project_context_kv_tp4(
    dspark: MiniDSparkWeights,
    target_features: jax.Array,  # (B, T, 4, 2304) bf16 (target visits 5, 23, 41, 48)
    positions: jax.Array,        # (B, T) int32
    *,
    use_pallas: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Project target features into per-layer TP=4 context KV `(3, B, T, 2, 128)` bf16."""
    bsz, t_len = int(target_features.shape[0]), int(target_features.shape[1])
    k_layers, v_layers = [], []
    kv_ctx_w3 = dspark.kv_ctx_proj[:, 0]  # (3, 2304, 512)
    for l in range(MTP_NUM_LAYERS):
        ctx = _mix_rmsnorm(target_features, dspark.fuse_alpha[l], dspark.dflare_norm[l])
        kv = bf16_dense_pallas_v3(ctx, kv_ctx_w3, layer_idx=l, out_dtype=jnp.bfloat16, use_pallas=use_pallas)
        k_raw = kv[..., :LOCAL_KV_DIM].reshape(bsz, t_len, KV_HEADS_PER_CHIP, HEAD_DIM)
        v_raw = kv[..., LOCAL_KV_DIM:].reshape(bsz, t_len, KV_HEADS_PER_CHIP, HEAD_DIM)
        k_rot = _apply_ctx_rope(k_raw, dspark.k_norm_ctx[l], positions, use_pallas=use_pallas)
        k_layers.append(k_rot)
        v_layers.append(v_raw)
    return jnp.stack(k_layers, axis=0), jnp.stack(v_layers, axis=0)


def _dspark_swa_ring_inplace_update(
    k_ctx_swa: jax.Array,   # (2, max_slots, H_kv, ring, 128) bf16
    v_ctx_swa: jax.Array,
    ctx_pos_swa: jax.Array, # (max_slots, ring) int32
    k_new: jax.Array,       # (2, B, T, H_kv, 128) bf16 per local layer
    v_new: jax.Array,
    slot_ids: jax.Array,    # (B,) int32
    positions: jax.Array,   # (B, T) int32
    valid: jax.Array,       # (B, T) bool (rejected / padded tokens are never written)
    *,
    use_pallas: bool | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """One aliased Small SWA-ring launch for both local layers' K/V plus `ctx_pos_swa`.

    The DSpark ring is BF16 and unscaled, so the kernel's scale operands are unit-size placeholders whose
    outputs are discarded; the large K/V pools and `ctx_pos_swa` are updated in place.
    """
    n_layers, n_slots, h_kv, ring, _ = k_ctx_swa.shape
    bsz, t_len = int(positions.shape[0]), int(positions.shape[1])
    pool_sc = lambda: jnp.zeros((n_layers, n_slots, h_kv, ring), dtype=jnp.bfloat16)
    new_sc = lambda: jnp.zeros((n_layers, bsz, h_kv, t_len), dtype=jnp.bfloat16)
    k_out, v_out, _, _, pos_out = update_swa_ring_v3(
        k_ctx_swa, v_ctx_swa, pool_sc(), pool_sc(),
        k_new.transpose(0, 1, 3, 2, 4), v_new.transpose(0, 1, 3, 2, 4), new_sc(), new_sc(),
        slot_ids, positions, valid,
        swa_ring_pos=ctx_pos_swa, use_pallas=use_pallas, interpret=interpret,
    )
    return k_out, v_out, pos_out


def dspark_commit_tp4(
    dspark: MiniDSparkWeights,
    dkv: MiniDSparkKVCache,
    target_features: jax.Array,  # (B, T, 4, 2304) bf16
    positions: jax.Array,        # (B, T) int32
    slot_ids: jax.Array,         # (B,) int32
    valid_mask: jax.Array,       # (B, T) bool
    write_phys_pages: jax.Array, # (B, T) int32
    write_page_offs: jax.Array,  # (B, T) int32
    *,
    use_pallas: bool | None = None,
    prefill_block_table: jax.Array | None = None,
    prefill_start_pos: jax.Array | None = None,
    prefill_n_valid: jax.Array | None = None,
) -> MiniDSparkKVCache:
    """Commit accepted target taps into Mini's split DSpark KV cache + per-slot `last_f_rnn`."""
    bsz, t_len = int(target_features.shape[0]), int(target_features.shape[1])
    n_tok = bsz * t_len
    swa_ctx = int(dkv.k_ctx_swa.shape[3])
    b_idx = jnp.arange(bsz, dtype=jnp.int32)

    # SWA ring slots for layers 0 and 2 (preserve last <=1024 valid tokens).
    # When `t_len > swa_ctx` (e.g. T=2048 prefill), slice only the trailing 1024-token window
    # so we cut SWA projection/RoPE/scatter traffic in half with zero ring wrap collisions.
    if t_len > swa_ctx:
        q_iota = jnp.arange(t_len, dtype=jnp.int32)[None, :]
        last_valid_swa = jnp.max(jnp.where(valid_mask, q_iota, jnp.int32(-1)), axis=1)
        win_start = jnp.clip(last_valid_swa + 1 - swa_ctx, 0, t_len - swa_ctx)
        if bsz == 1:
            ws0 = win_start[0]
            swa_pos = lax.dynamic_slice_in_dim(positions, ws0, swa_ctx, axis=1)
            swa_valid = lax.dynamic_slice_in_dim(valid_mask, ws0, swa_ctx, axis=1)
            swa_taps = lax.dynamic_slice_in_dim(target_features, ws0, swa_ctx, axis=1)
        else:
            swa_pos = jax.vmap(lambda a, w: lax.dynamic_slice_in_dim(a, w, swa_ctx, axis=0))(positions, win_start)
            swa_valid = jax.vmap(lambda a, w: lax.dynamic_slice_in_dim(a, w, swa_ctx, axis=0))(valid_mask, win_start)
            swa_taps = jax.vmap(lambda a, w: lax.dynamic_slice_in_dim(a, w, swa_ctx, axis=0))(target_features, win_start)
        swa_t_len = swa_ctx
    else:
        swa_pos = positions
        swa_valid = dspark_swa_ring_valid_mask(valid_mask, ring_size=swa_ctx)
        swa_taps = target_features
        swa_t_len = t_len

    k_ctx_swa = dkv.k_ctx_swa
    v_ctx_swa = dkv.v_ctx_swa
    ctx_pos_swa = dkv.ctx_pos_swa
    k_pages_glob = dkv.k_pages_glob
    v_pages_glob = dkv.v_pages_glob
    k_scales_glob = dkv.k_scales_glob
    v_scales_glob = dkv.v_scales_glob

    swa_k_new: list[jax.Array] = []
    swa_v_new: list[jax.Array] = []

    kv_ctx_w3 = dspark.kv_ctx_proj[:, 0]  # (3, 2304, 512)
    for l in range(MTP_NUM_LAYERS):
        if l in _MTP_LOCAL_TO_SWA_IDX:
            ctx_h = _mix_rmsnorm(swa_taps, dspark.fuse_alpha[l], dspark.dflare_norm[l])  # (B, swa_t_len, 2304)
            kv = bf16_dense_pallas_v3(ctx_h, kv_ctx_w3, layer_idx=l, out_dtype=jnp.bfloat16, use_pallas=use_pallas)
            k_c = _apply_ctx_rope(
                kv[..., :LOCAL_KV_DIM].reshape(bsz, swa_t_len, KV_HEADS_PER_CHIP, HEAD_DIM),
                dspark.k_norm_ctx[l],
                swa_pos,
                use_pallas=use_pallas,
            )
            swa_k_new.append(k_c)
            swa_v_new.append(kv[..., LOCAL_KV_DIM:].reshape(bsz, swa_t_len, KV_HEADS_PER_CHIP, HEAD_DIM))
        else:
            ctx_h = _mix_rmsnorm(target_features, dspark.fuse_alpha[l], dspark.dflare_norm[l])  # (B, T, 2304)
            kv = bf16_dense_pallas_v3(ctx_h, kv_ctx_w3, layer_idx=l, out_dtype=jnp.bfloat16, use_pallas=use_pallas)
            k_c = _apply_ctx_rope(
                kv[..., :LOCAL_KV_DIM].reshape(bsz, t_len, KV_HEADS_PER_CHIP, HEAD_DIM),
                dspark.k_norm_ctx[l],
                positions,
                use_pallas=use_pallas,
            )
            v_c = kv[..., LOCAL_KV_DIM:].reshape(bsz, t_len, KV_HEADS_PER_CHIP, HEAD_DIM)
            gkq, gksc, gvq, gvsc = quantize_kv_tokens(k_c, v_c, dtype=jnp.int8)
            gksc = jnp.where(jnp.isfinite(gksc), gksc, jnp.zeros_like(gksc))
            gvsc = jnp.where(jnp.isfinite(gvsc), gvsc, jnp.zeros_like(gvsc))
            flat_k = gkq.reshape(1, n_tok, KV_HEADS_PER_CHIP, HEAD_DIM)
            flat_v = gvq.reshape(1, n_tok, KV_HEADS_PER_CHIP, HEAD_DIM)
            flat_ks = gksc.reshape(1, n_tok, KV_HEADS_PER_CHIP)
            flat_vs = gvsc.reshape(1, n_tok, KV_HEADS_PER_CHIP)
            flat_pp = write_phys_pages.reshape(n_tok)
            flat_po = write_page_offs.reshape(n_tok)
            flat_val = valid_mask.reshape(n_tok)
            if (
                bsz == 1
                and t_len > 16
                and _should_use_pallas(use_pallas)
                and prefill_block_table is not None
                and prefill_start_pos is not None
                and prefill_n_valid is not None
            ):
                k_pages_glob, v_pages_glob, k_scales_glob, v_scales_glob = prefill_update_global_kv_pages_pallas(
                    k_pages_glob,
                    v_pages_glob,
                    k_scales_glob,
                    v_scales_glob,
                    flat_k,
                    flat_v,
                    flat_ks,
                    flat_vs,
                    prefill_block_table,
                    prefill_start_pos,
                    prefill_n_valid,
                )
            elif n_tok <= 256:
                k_pages_glob, v_pages_glob, k_scales_glob, v_scales_glob = update_global_kv_pages_v3(
                    k_pages_glob,
                    v_pages_glob,
                    k_scales_glob,
                    v_scales_glob,
                    flat_k,
                    flat_v,
                    flat_pp,
                    flat_po,
                    flat_val,
                    k_new_sc=flat_ks,
                    v_new_sc=flat_vs,
                    use_pallas=use_pallas,
                )
            else:
                k_pages_glob, v_pages_glob, k_scales_glob, v_scales_glob = scatter_global_kv_masked(
                    k_pages_glob,
                    v_pages_glob,
                    k_scales_glob,
                    v_scales_glob,
                    flat_k,
                    flat_v,
                    flat_ks,
                    flat_vs,
                    flat_pp,
                    flat_po,
                    flat_val,
                )

    assert len(swa_k_new) == _MTP_NUM_LOCAL_LAYERS
    if swa_t_len <= _DSPARK_INPLACE_SWA_MAX_TOKENS:
        k_ctx_swa, v_ctx_swa, ctx_pos_swa = _dspark_swa_ring_inplace_update(
            k_ctx_swa, v_ctx_swa, ctx_pos_swa,
            jnp.stack(swa_k_new, axis=0), jnp.stack(swa_v_new, axis=0),
            slot_ids, swa_pos, swa_valid,
            use_pallas=use_pallas,
        )
    else:
        slot_pos_swa = swa_pos % swa_ctx
        pos_swa_safe = jnp.where(swa_valid, slot_pos_swa, jnp.int32(swa_ctx))
        ctx_pos_swa = ctx_pos_swa.at[slot_ids[:, None], pos_swa_safe].set(swa_pos, mode="drop")
        s_idx = slot_ids[:, None, None]
        h_idx = jnp.arange(KV_HEADS_PER_CHIP, dtype=jnp.int32)[None, :, None]
        p_idx_swa = pos_swa_safe[:, None, :]
        for swa_i in range(_MTP_NUM_LOCAL_LAYERS):
            k_ctx_swa = k_ctx_swa.at[swa_i, s_idx, h_idx, p_idx_swa].set(swa_k_new[swa_i].transpose(0, 2, 1, 3), mode="drop")
            v_ctx_swa = v_ctx_swa.at[swa_i, s_idx, h_idx, p_idx_swa].set(swa_v_new[swa_i].transpose(0, 2, 1, 3), mode="drop")

    # Update per-slot `last_f_rnn` ONLY on the single last valid position per row.
    any_valid = jnp.any(valid_mask, axis=1)
    last_idx = jnp.max(
        jnp.where(valid_mask, jnp.arange(t_len, dtype=jnp.int32)[None, :], jnp.int32(0)),
        axis=1,
    )
    last_taps = target_features[b_idx, last_idx]  # (B, 4, 2304)
    new_f_rnn = _mix_rmsnorm(last_taps, dspark.fuse_alpha[MTP_NUM_LAYERS], dspark.markov_dflare_norm)
    safe_sids = jnp.where(any_valid, slot_ids, jnp.int32(dkv.last_f_rnn.shape[0]))
    last_f_rnn = dkv.last_f_rnn.at[safe_sids].set(new_f_rnn, mode="drop")

    return MiniDSparkKVCache(
        k_ctx_swa=k_ctx_swa,
        v_ctx_swa=v_ctx_swa,
        ctx_pos_swa=ctx_pos_swa,
        k_pages_glob=k_pages_glob,
        v_pages_glob=v_pages_glob,
        k_scales_glob=k_scales_glob,
        v_scales_glob=v_scales_glob,
        last_f_rnn=last_f_rnn,
    )


def _run_dspark_markov_head_tp4(
    dspark: MiniDSparkWeights,
    unembed_shard: jax.Array,      # (V_loc, 2304) bf16
    hidden: jax.Array,             # (B, K, 2304) bf16
    f_rnn: jax.Array,              # (B, 2304) bf16
    anchor_tokens: jax.Array,      # (B,) int32
    *,
    stochastic_mode: str = "greedy",
    temps: jax.Array | None = None,
    top_ps: jax.Array | None = None,
    draft_key: jax.Array | None = None,
    use_pallas: bool | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]:
    """Run Mini's `K`-step recurrent Markov head in greedy or Top-64 stochastic mode."""
    bsz, draft_k = int(hidden.shape[0]), int(hidden.shape[1])
    chip_rank = lax.axis_index("tp")
    v_loc = int(unembed_shard.shape[0])
    eff_vocab = min(UNPADDED_VOCAB_SIZE, v_loc * V5P_NUM_CHIPS)

    base_logits = bf16_dense_nk_pallas(
        hidden, unembed_shard, out_dtype=jnp.bfloat16, use_pallas=use_pallas
    )  # (B, K, V_loc) bf16
    ctx_in = jnp.concatenate([hidden, jnp.broadcast_to(f_rnn[:, None, :], hidden.shape)], axis=-1)
    w_rec = dspark.rnn_proj_w[: 2 * MTP_MARKOV_RANK, :]   # (512, 768)
    w_ctx = dspark.rnn_proj_w[2 * MTP_MARKOV_RANK :, :]   # (4608, 768)
    rnn_ctx = (
        bf16_dense_pallas_v3(ctx_in, w_ctx, out_dtype=jnp.float32, use_pallas=use_pallas)
        + dspark.rnn_proj_b[None, None, :]
    )  # (B, K, 768)

    valid_limit = jnp.clip(jnp.int32(eff_vocab) - chip_rank * jnp.int32(v_loc), jnp.int32(0), jnp.int32(v_loc))
    fold_bias_8 = jnp.broadcast_to(dspark.fold_bias.astype(jnp.bfloat16)[None, :], (8, v_loc))
    init_state = jnp.zeros((bsz, MTP_MARKOV_RANK), dtype=jnp.bfloat16)

    if stochastic_mode == "greedy":
        def _step_greedy(carry, step_inputs):
            state, prev_tok = carry
            step_ctx, step_base = step_inputs
            rec_in = jnp.concatenate([state, dspark.markov_w1[prev_tok]], axis=-1)
            raw = step_ctx + bf16_dense_pallas_v3(rec_in, w_rec, out_dtype=jnp.float32, use_pallas=use_pallas)
            new_state, latent = _markov_gate(raw, state)
            loc_mv, loc_local_mi = mini_dspark_markov_greedy_pallas(
                latent,
                step_base,
                dspark.fold_weight,
                fold_bias_8,
                valid_limit=valid_limit,
                cap=FINAL_LOGIT_SOFTCAPPING,
                use_pallas=use_pallas,
            )
            loc_mi = chip_rank * v_loc + loc_local_mi
            av, ai = all_gather_f32_i32_tp(loc_mv, loc_mi, axis_name="tp", axis=-1)
            next_tok = jnp.take_along_axis(ai, jnp.argmax(av, axis=-1, keepdims=True), axis=-1)[:, 0]
            return (new_state, next_tok), next_tok

        _, drafted = lax.scan(
            _step_greedy,
            (init_state, anchor_tokens),
            (rnn_ctx.swapaxes(0, 1), base_logits.swapaxes(0, 1)),
            unroll=draft_k,
        )
        return drafted.swapaxes(0, 1), None, None, None

    # Stochastic Top-64 candidate drafting (handles mixed greedy/stochastic rows via `temps <= 1e-5`).
    assert temps is not None and top_ps is not None and draft_key is not None
    b_1d = jnp.arange(bsz, dtype=jnp.int32)
    is_greedy = temps <= jnp.float32(1e-5)
    safe_t = jnp.where(is_greedy, jnp.float32(1.0), temps)[:, None]
    k_loc_cand = min(16, v_loc)
    k_eff = min(64, k_loc_cand * V5P_NUM_CHIPS)
    u_cand = jax.random.uniform(
        draft_key, (draft_k, bsz, k_eff), dtype=jnp.float32, minval=1e-7, maxval=1.0 - 1e-7
    )
    gumbel_cand = -jnp.log(-jnp.log(u_cand))

    def _step_stoch(carry, step_inputs):
        state, prev_tok = carry
        step_ctx, step_base, g_step = step_inputs
        rec_in = jnp.concatenate([state, dspark.markov_w1[prev_tok]], axis=-1)
        raw = step_ctx + bf16_dense_pallas_v3(rec_in, w_rec, out_dtype=jnp.float32, use_pallas=use_pallas)
        new_state, latent = _markov_gate(raw, state)
        masked = mini_dspark_markov_logits_pallas(
            latent,
            step_base,
            dspark.fold_weight,
            fold_bias_8,
            valid_limit=valid_limit,
            cap=FINAL_LOGIT_SOFTCAPPING,
            neg_inf=_NEG_INF,
            use_pallas=use_pallas,
        )

        lv, li = lax.top_k(masked, k_loc_cand)
        gi = chip_rank * v_loc + li.astype(jnp.int32)
        av, ai = all_gather_f32_i32_tp(lv, gi, axis_name="tp", axis=-1, tiled=True)
        qv, top_idx = lax.top_k(av, k_eff)
        qi = jnp.take_along_axis(ai, top_idx, axis=-1)
        greedy_tok = qi[:, 0]

        valid_k = qv > (_NEG_INF * 0.5)
        q_scaled = jnp.where(valid_k, (qv - qv[:, :1]) / safe_t, jnp.float32(_NEG_INF))
        q_raw = jnp.where(valid_k, jnp.exp(q_scaled), jnp.float32(0.0))
        q_raw = q_raw / jnp.maximum(jnp.sum(q_raw, axis=-1, keepdims=True), jnp.float32(1e-12))

        q_cdf_excl = jnp.cumsum(q_raw, axis=-1) - q_raw
        q_keep = (q_cdf_excl < top_ps[:, None]) | (jnp.arange(k_eff, dtype=jnp.int32)[None, :] == 0)
        q_dist = jnp.where(q_keep & valid_k, q_raw, jnp.float32(0.0))
        q_dist = q_dist / jnp.maximum(jnp.sum(q_dist, axis=-1, keepdims=True), jnp.float32(1e-12))

        cand_score = jnp.where(
            q_dist > 0.0,
            jnp.log(jnp.maximum(q_dist, jnp.float32(1e-30))) + g_step,
            jnp.float32(_NEG_INF),
        )
        pick = jnp.argmax(cand_score, axis=-1)
        sampled_tok = qi[b_1d, pick]
        next_tok = jnp.where(is_greedy, greedy_tok, sampled_tok)
        q_prob = jnp.where(is_greedy, jnp.float32(1.0), q_dist[b_1d, pick])
        return (new_state, next_tok), (next_tok, q_prob, q_dist, qi)

    _, (draft_toks, q_probs, q_dists, q_ids) = lax.scan(
        _step_stoch,
        (init_state, anchor_tokens),
        (rnn_ctx.swapaxes(0, 1), base_logits.swapaxes(0, 1), gumbel_cand),
        unroll=draft_k,
    )
    return (
        draft_toks.swapaxes(0, 1),
        q_probs.swapaxes(0, 1),
        q_dists.swapaxes(0, 1),
        q_ids.swapaxes(0, 1),
    )


def dspark_draft_from_kv_tp4(
    dspark: MiniDSparkWeights,
    dkv: MiniDSparkKVCache,
    embed_shard: jax.Array,       # (V_loc, 2304) bf16
    embed_norm: jax.Array,        # (2304,) bf16
    unembed_shard: jax.Array,     # (V_loc, 2304) bf16
    anchor_tokens: jax.Array,     # (B,) int32
    anchor_positions: jax.Array,  # (B,) int32
    slot_ids: jax.Array,          # (B,) int32
    block_tables: jax.Array,      # (B, max_pages) int32
    *,
    draft_depth: int = MTP_DRAFT_DEPTH,
    shared_prefix_pages: int | jax.Array = 0,
    stochastic_mode: str = "greedy",
    temps: jax.Array | None = None,
    top_ps: jax.Array | None = None,
    draft_key: jax.Array | None = None,
    use_pallas: bool | None = None,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]:
    """Production TP=4 3-layer DSpark drafter reading split SWA + paged INT8 KV on device."""
    draft_k = int(draft_depth)
    if not 1 <= draft_k <= 7:
        raise ValueError(f"Expected 1 <= draft_depth <= 7, got {draft_k}")
    bsz = int(anchor_tokens.shape[0])
    block = draft_k + 1
    chip_rank = lax.axis_index("tp")
    v_loc = int(embed_shard.shape[0])
    scale = 1.0 / math.sqrt(float(HEAD_DIM))

    # 1. Vocab-sharded anchor embedding + broadcast mask_embed for K draft slots.
    lo = chip_rank * v_loc
    in_shard = (anchor_tokens >= lo) & (anchor_tokens < lo + v_loc)
    local_id = jnp.where(in_shard, anchor_tokens - lo, jnp.int32(0))
    emb_local = jnp.where(in_shard[:, None], embed_shard[local_id], jnp.bfloat16(0))
    anchor_emb = _rms_norm(lax.psum(emb_local.astype(jnp.float32), axis_name="tp"), embed_norm)

    masks = jnp.broadcast_to(dspark.mask_embed[None, None, :], (bsz, draft_k, HIDDEN_SIZE))
    residual = jnp.concatenate([anchor_emb[:, None, :], masks], axis=1)  # (B, block, 2304)
    block_pos = anchor_positions[:, None] + jnp.arange(block, dtype=jnp.int32)[None, :]

    ctx_pos_swa = dkv.ctx_pos_swa[slot_ids]  # (B, 1024)
    ctx_valid_swa = (
        (ctx_pos_swa >= 0)
        & (ctx_pos_swa < anchor_positions[:, None])
        & ((anchor_positions[:, None] - ctx_pos_swa) <= SLIDING_WINDOW_SIZE)
    )
    f_rnn = dkv.last_f_rnn[slot_ids]  # (B, 2304) bf16

    # 2. 3 dense TP=4 layers: Local SWA (0, 2) via `dspark_two_way_attn_v3`, Global (1) via `dspark_paged_two_way_attn_v3`.
    qkv_w3 = dspark.qkv_proj[:, 0]      # (3, 2304, 1280)
    gu_w3 = dspark.gate_up_proj[:, 0]   # (3, 2304, 4608)
    for l in range(MTP_NUM_LAYERS):
        h = _rms_norm(residual, dspark.input_norm[l])
        qkv = bf16_dense_pallas_v3(h, qkv_w3, layer_idx=l, out_dtype=jnp.bfloat16, use_pallas=use_pallas)
        q = qkv[..., :LOCAL_Q_DIM].reshape(bsz, block, Q_HEADS_PER_CHIP, HEAD_DIM)
        k = qkv[..., LOCAL_Q_DIM : LOCAL_Q_DIM + LOCAL_KV_DIM].reshape(bsz, block, KV_HEADS_PER_CHIP, HEAD_DIM)
        v = qkv[..., LOCAL_Q_DIM + LOCAL_KV_DIM :].reshape(bsz, block, KV_HEADS_PER_CHIP, HEAD_DIM)

        q, k = dspark_qk_rms_rope_v3(
            q, k, dspark.q_norm[l], dspark.k_norm[l], block_pos,
            freq_base=MTP_ROPE_THETA, eps=RMS_NORM_EPS, use_pallas=use_pallas,
        )
        if l in _MTP_LOCAL_TO_SWA_IDX:
            swa_i = _MTP_LOCAL_TO_SWA_IDX[l]
            attn_out = dspark_two_way_attn_v3(
                q, k, v,
                dkv.k_ctx_swa[swa_i, slot_ids],
                dkv.v_ctx_swa[swa_i, slot_ids],
                ctx_valid_swa,
                scale=scale,
                flatten_heads=True,
            )  # (B, block, 768)
        else:
            attn_out = dspark_paged_two_way_attn_v3(
                q, k, v,
                dkv.k_pages_glob,
                dkv.v_pages_glob,
                dkv.k_scales_glob,
                dkv.v_scales_glob,
                block_tables,
                anchor_positions,
                num_splits=(1 if bsz == 1 else 2),
                shared_prefix_pages=shared_prefix_pages,
                scale=scale,
                flatten_heads=True,
                use_pallas=use_pallas,
            )  # (B, block, 768)

        o_part = bf16_dense_pallas_v3(
            attn_out, dspark.o_proj, layer_idx=l, out_dtype=jnp.float32, use_pallas=use_pallas
        )
        residual = (residual.astype(jnp.float32) + lax.psum(o_part, axis_name="tp")).astype(jnp.bfloat16)

        h_mlp = _rms_norm(residual, dspark.post_attn_norm[l])
        act = dspark_swiglu_pallas(h_mlp, gu_w3, layer_idx=l, use_pallas=use_pallas)
        mlp_part = bf16_dense_pallas_v3(
            act, dspark.down_proj, layer_idx=l, out_dtype=jnp.float32, use_pallas=use_pallas
        )
        residual = (residual.astype(jnp.float32) + lax.psum(mlp_part, axis_name="tp")).astype(jnp.bfloat16)

    hidden = _rms_norm(residual, dspark.final_norm)[:, 1:, :]  # (B, K, 2304)
    return _run_dspark_markov_head_tp4(
        dspark,
        unembed_shard,
        hidden,
        f_rnn,
        anchor_tokens,
        stochastic_mode=stochastic_mode,
        temps=temps,
        top_ps=top_ps,
        draft_key=draft_key,
        use_pallas=use_pallas,
    )


def dspark_draft_block_tp4(
    dspark: MiniDSparkWeights,
    embed_shard: jax.Array,       # (V_loc, 2304) bf16
    embed_norm: jax.Array,        # (2304,) bf16
    unembed_shard: jax.Array,     # (V_loc, 2304) bf16
    anchor_tokens: jax.Array,     # (B,) int32
    anchor_positions: jax.Array,  # (B,) int32
    anchor_features: jax.Array,   # (B, 4, 2304) bf16 (target visits 5, 23, 41, 48 at anchor)
    ctx_k: jax.Array,             # (3, B, 2, ctx_len, 128) bf16 or int8
    ctx_v: jax.Array,             # (3, B, 2, ctx_len, 128) bf16 or int8
    ctx_valid: jax.Array,         # (B, ctx_len) bool
    *,
    ctx_k_sc: jax.Array | None = None,
    ctx_v_sc: jax.Array | None = None,
    draft_depth: int = MTP_DRAFT_DEPTH,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Stateless flat-context TP=4 DSpark draft helper (kept for standalone unit & AOT checks)."""
    draft_k = int(draft_depth)
    bsz = int(anchor_tokens.shape[0])
    block = draft_k + 1
    chip_rank = lax.axis_index("tp")
    v_loc = int(embed_shard.shape[0])

    lo = chip_rank * v_loc
    in_shard = (anchor_tokens >= lo) & (anchor_tokens < lo + v_loc)
    local_id = jnp.where(in_shard, anchor_tokens - lo, jnp.int32(0))
    emb_local = jnp.where(in_shard[:, None], embed_shard[local_id], jnp.bfloat16(0))
    anchor_emb = _rms_norm(lax.psum(emb_local.astype(jnp.float32), axis_name="tp"), embed_norm)

    masks = jnp.broadcast_to(dspark.mask_embed[None, None, :], (bsz, draft_k, HIDDEN_SIZE))
    residual = jnp.concatenate([anchor_emb[:, None, :], masks], axis=1)
    block_pos = anchor_positions[:, None] + jnp.arange(block, dtype=jnp.int32)[None, :]

    qkv_w3 = dspark.qkv_proj[:, 0]
    gu_w3 = dspark.gate_up_proj[:, 0]
    for l in range(MTP_NUM_LAYERS):
        h = _rms_norm(residual, dspark.input_norm[l])
        qkv = bf16_dense_pallas_v3(h, qkv_w3, layer_idx=l, out_dtype=jnp.bfloat16, use_pallas=use_pallas)
        q = qkv[..., :LOCAL_Q_DIM].reshape(bsz, block, Q_HEADS_PER_CHIP, HEAD_DIM)
        k = qkv[..., LOCAL_Q_DIM : LOCAL_Q_DIM + LOCAL_KV_DIM].reshape(bsz, block, KV_HEADS_PER_CHIP, HEAD_DIM)
        v = qkv[..., LOCAL_Q_DIM + LOCAL_KV_DIM :].reshape(bsz, block, KV_HEADS_PER_CHIP, HEAD_DIM)

        q, k = dspark_qk_rms_rope_v3(
            q, k, dspark.q_norm[l], dspark.k_norm[l], block_pos,
            freq_base=MTP_ROPE_THETA, eps=RMS_NORM_EPS, use_pallas=use_pallas,
        )
        attn_out = dspark_two_way_attn_v3(
            q, k, v,
            ctx_k[l], ctx_v[l], ctx_valid,
            k_ctx_sc=(ctx_k_sc[l] if ctx_k_sc is not None else None),
            v_ctx_sc=(ctx_v_sc[l] if ctx_v_sc is not None else None),
            flatten_heads=True,
        )
        o_part = bf16_dense_pallas_v3(
            attn_out, dspark.o_proj, layer_idx=l, out_dtype=jnp.float32, use_pallas=use_pallas
        )
        residual = (residual.astype(jnp.float32) + lax.psum(o_part, axis_name="tp")).astype(jnp.bfloat16)

        h_mlp = _rms_norm(residual, dspark.post_attn_norm[l])
        act = dspark_swiglu_pallas(h_mlp, gu_w3, layer_idx=l, use_pallas=use_pallas)
        mlp_part = bf16_dense_pallas_v3(
            act, dspark.down_proj, layer_idx=l, out_dtype=jnp.float32, use_pallas=use_pallas
        )
        residual = (residual.astype(jnp.float32) + lax.psum(mlp_part, axis_name="tp")).astype(jnp.bfloat16)

    hidden = _rms_norm(residual, dspark.final_norm)[:, 1:, :]
    f_rnn = _mix_rmsnorm(anchor_features, dspark.fuse_alpha[MTP_NUM_LAYERS], dspark.markov_dflare_norm)
    drafted, _, _, _ = _run_dspark_markov_head_tp4(
        dspark, unembed_shard, hidden, f_rnn, anchor_tokens, stochastic_mode="greedy", use_pallas=use_pallas,
    )
    return drafted


__all__ = [
    "MiniDSparkKVCache",
    "MiniDSparkWeights",
    "allocate_mini_dspark_kv_cache",
    "dspark_commit_tp4",
    "dspark_draft_block_tp4",
    "dspark_draft_from_kv_tp4",
    "dspark_project_context_kv_tp4",
    "load_mini_dspark_tp4",
    "mini_dspark_kv_specs",
    "mini_dspark_weight_specs",
    "pack_mini_dspark_weights_tp4",
    "resolve_mini_mtp_source",
]
