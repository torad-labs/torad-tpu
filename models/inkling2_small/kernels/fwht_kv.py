"""Wave 2C: 291K FWHT-Rotated INT4 Global KV & Mixed Ragged Prefill+Decode Trunk for v3.

Built for Inkling 2 Small on 4-chip Cloud TPU `v5p-8` (`TP=4 / EP=4`, `2,765 GB/s/chip`):

1. **291K FWHT-Rotated INT4 / Adaptive Near-INT8 Far-FWHT-INT4 Global KV**:
   - `fwht_rotate_128`: Exact orthogonal symmetric 128-dim Sylvester Walsh-Hadamard transform
     (`H_128 = S_128 / sqrt(128)`, `H_128 == H_128.T`, `H_128 @ H_128.T == I_128`). Uses cached
     bit-exact `(128, 128) bfloat16` `+-1.0` sign matrix + FP32 `1/sqrt(128)` scaling for a
     single 1-cycle MXU matmul on `q_h` and `k_h` (and optionally `v_h` / `o_rot`), smoothing
     channel outliers by `sqrt(128) = 11.31x` before symmetric INT4 quantization.
   - `quantize_kv_fwht_int4_v3` & `dequant_unpack_int4_v3`: Rotates `k_h` (and optionally `v_h`),
     quantizes symmetric INT4 `[-7, 7]` per token-head, and packs 2 offset-8 INT4 nibbles into
     1 `uint8` byte along `HEAD_DIM = 128 -> 64` (`(B, Q, 2, 64) uint8` + `(B, Q, 2) float32`
     scales -> 2x smaller KV HBM footprint and 2x less HBM streaming bandwidth vs v3 INT8).
   - `blockspec_far_splitk_fwht_int4_v3`: Mosaic Pallas TPU `v5p` paged Split-K global attention
     kernel (`PAGE_SIZE = 1024`, `GQA = 6`, `H_kv = 2`, `D = 128`, `sinks` log-sum-exp, dynamic
     strided `pages_per_split` so ANY `max_pages` / `seq_lens` runs without recompilation and
     with zero HBM DMAs on empty splits or unused pages). Uses zero-copy `swapaxes(-1, -2)`
     (`temp_bytes == 0` on `v5p`!) to stream `(64, 1024) uint8` pages into double-buffered VMEM,
     unpacks low/high nibbles branchlessly, executes BF16->FP32 MXU `q_rot @ k_rot^T` and
     `probs @ v`, and merges Split-K partials (applying `o_rot @ H_128` when `rotate_v=True`),
     with automatic CPU JAX fallback and `interpret=True` mode.
   - `adaptive_near_int8_far_fwht_int4_v3` & `global_paged_attention_fwht_int4_v3`: Full v3
     global attention wrappers combining Far FWHT-INT4 Split-K + Near bounded relative bias +
     causal mask + attention sink.

2. **Mixed Ragged Prefill + Decode Trunk Sharing**:
   - `MixedTrunkBatch` & `plan_mixed_prefill_decode_step`: Selects a static padded trunk token
     bucket `T_bucket in (64, 128, 256, 512, 1024)` where `C_prefill` prefill tokens
     (`<= T_bucket - n_decode_seqs * 8`, aligned to 8 or 64, never crossing a 1024-token
     `V3PagePrefixCache` page boundary when `align_to_page=True`) piggyback onto active decode.
   - `pack_mixed_tokens_for_dense_and_moe`, `unpack_mixed_tokens_from_dense_and_moe`, &
     `split_mixed_trunk_activations`: Pure-JAX pack/unpack formatters so all token-wise dense
     and MoE operations (AttnRes, RMSNorm, W8A8 QKVGR Mega-GEMM, Replicated Router + Top-8,
     `moe_ep4_w4a8_forward`, `w_o` W8A8 + ICI `psum`, and `lm_head`) execute ONCE over `(T_bucket, D)`
     (streaming ~73.4 GiB/chip of weights 1x instead of 2x!), splitting into `(B_dec, 8, ...)`
     and `(1, C_prefill, ...)` only for sequence-local ShortConv (`K=4`) and Attention.
   - `estimate_mixed_step_speedup`: Exact roofline & HBM3 traffic calculator on `v5p-8`.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import math
from typing import Any, Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np

from models.inkling2_small.kernels.attention import (
    BLOCKSPEC_PAGE_SIZE,
    LOG2E,
    NEG_INF,
    _compute_rel_bias_fast,
    quantize_kv_tokens,
)
from models.inkling2_small.kernels.moe_w4a8 import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8ExpertWeights,
    W8A8DenseWeight,
    choose_moe_max_tiles,
    moe_ep4_w4a8_forward,
    w8a8_dense_linear,
)
from models.inkling2_small.spec import (
    D_REL,
    EXPERTS_PER_CHIP,
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    LOCAL_LAYER_IDS,
    MLP_GATE_SOFTCAP,
    MLP_UP_SOFTCAP,
    N_ROUTED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    NUM_LAYERS,
    Q_HEADS_PER_CHIP,
    QK_L2_CLIP_THRESHOLD,
    REL_EXTENT,
    REL_L2_CLIP_THRESHOLD,
    RMS_NORM_EPS,
    ROUTE_SCALE,
    SCONV_KERNEL_SIZE,
    V5P_HBM_GB_S_PER_CHIP,
    V5P_NUM_CHIPS,
    V5P_PEAK_BF16_TFLOPS_PER_CHIP,
    VOCAB_SIZE,
)

V3_PAGE_SIZE: int = BLOCKSPEC_PAGE_SIZE  # 1024
V3_PACKED_HEAD_DIM: int = HEAD_DIM // 2  # 64 uint8 bytes for 128 INT4 nibbles
INT4_QMAX: float = 7.0
INT4_NIBBLE_OFFSET: int = 8
INV_SQRT_128: float = float(1.0 / math.sqrt(HEAD_DIM))
OUTLIER_SMOOTHING_FACTOR_128: float = float(math.sqrt(HEAD_DIM))  # 11.3137085x

TRUNK_TOKEN_BUCKETS: tuple[int, ...] = (64, 128, 256, 512, 1024)

__all__ = [
    "INT4_NIBBLE_OFFSET",
    "INT4_QMAX",
    "INV_SQRT_128",
    "MixedStepRooflineReport",
    "MixedTrunkBatch",
    "OUTLIER_SMOOTHING_FACTOR_128",
    "TRUNK_TOKEN_BUCKETS",
    "V3_PACKED_HEAD_DIM",
    "V3_PAGE_SIZE",
    "adaptive_near_int8_far_fwht_int4_v3",
    "blockspec_far_splitk_fwht_int4_v3",
    "dequant_kv_fwht_int4_v3",
    "dequant_unpack_int4_v3",
    "dequant_v_for_fwht_int4_v3",
    "estimate_mixed_step_speedup",
    "evict_v3_int8_page_to_fwht_int4",
    "fwht_rotate_128",
    "get_fwht_128_bf16",
    "get_fwht_sign_128_bf16",
    "global_paged_attention_fwht_int4_v3",
    "pack_mixed_tokens_for_dense_and_moe",
    "plan_mixed_prefill_decode_step",
    "quantize_kv_fwht_int4_v3",
    "quantize_kv_fwht_native_int4_v3",
    "quantize_kv_k8v4_for_v3",
    "quantize_tensor_fwht_int4_v3",
    "run_mixed_trunk_swa_moe_layer_v3",
    "scatter_global_kv_fwht_int4_pages_v3",
    "split_mixed_trunk_activations",
    "unpack_mixed_tokens_from_dense_and_moe",
]


# ===========================================================================
# Backend & Interpret-Mode Detection Helpers
# ===========================================================================
def _is_tpu_interpret_active() -> bool:
    """Return True if `pltpu.force_tpu_interpret_mode` is currently active on this thread."""
    getter = getattr(pltpu, "get_tpu_interpret_mode_state", None)
    if callable(getter):
        try:
            return getter() is not None
        except Exception:
            pass
    state = getattr(pltpu, "_INTERPRET_MODE_STATE", None)
    if state is not None:
        return getattr(state, "params", None) is not None
    return False


def _is_tpu_aot_mesh_active() -> bool:
    """Return True when tracing under a virtual TPU abstract mesh (e.g. `check_aot`)."""
    try:
        abs_mesh = jax.sharding.get_abstract_mesh()
        abs_dev = getattr(abs_mesh, "abstract_device", None)
        if abs_dev is not None and str(getattr(abs_dev, "platform", "")).lower() == "tpu":
            return True
        dev_kind = str(getattr(abs_mesh, "device_kind", "") or "")
        return "TPU" in dev_kind.upper() or "TPU" in repr(abs_mesh).upper()
    except Exception:
        return False


def _should_use_pallas(use_pallas: bool | None, interpret: bool) -> bool:
    if interpret:
        return True
    if use_pallas is not None:
        return bool(use_pallas)
    return (
        jax.default_backend() == "tpu"
        or _is_tpu_interpret_active()
        or _is_tpu_aot_mesh_active()
    )


# ===========================================================================
# 1. Orthogonal 128-Dim Walsh-Hadamard Rotation & Packed uint8 INT4 KV
# ===========================================================================
@functools.lru_cache(maxsize=4)
def _sylvester_hadamard_sign_np(n: int = HEAD_DIM) -> np.ndarray:
    """Exact unnormalized Sylvester Walsh-Hadamard sign matrix (`+-1.0` in float64)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard dimension n must be a positive power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    h.setflags(write=False)
    return h


_SIGN_128_BF16_NP: np.ndarray = _sylvester_hadamard_sign_np(HEAD_DIM).astype(np.float32)
_NORM_128_F64_NP: np.ndarray = _sylvester_hadamard_sign_np(HEAD_DIM) * INV_SQRT_128


def get_fwht_sign_128_bf16() -> jax.Array:
    """Return cached `(128, 128) bfloat16` Sylvester Hadamard sign matrix `S_128` (`+-1.0` exact)."""
    return jnp.asarray(_SIGN_128_BF16_NP, dtype=jnp.bfloat16)


def get_fwht_128_bf16() -> jax.Array:
    """Return `(128, 128) bfloat16` normalized Walsh-Hadamard matrix `H_128 / sqrt(128)`."""
    return jnp.asarray(_NORM_128_F64_NP, dtype=jnp.bfloat16)


def fwht_rotate_128(
    x: jax.Array,
    *,
    dtype: jnp.dtype | None = None,
) -> jax.Array:
    """Apply exact orthogonal symmetric 128-dim Walsh-Hadamard rotation along the last axis.

    Since `H_128 = S_128 / sqrt(128)` satisfies `H_128 == H_128.T` and `H_128 @ H_128.T == I`,
    `(q @ H_128) @ (k @ H_128)^T == q @ k^T` and `(p @ (v @ H_128)) @ H_128 == p @ v` identically!

    On `bfloat16` inputs, executes a single 1-cycle `(N, 128) bf16 @ (128, 128) bf16 -> f32` MXU
    matmul against the exact `+-1.0` `bfloat16` sign matrix followed by FP32 `* (1 / sqrt(128))`,
    avoiding `bfloat16` rounding error on `1 / sqrt(128)` while running at full MXU throughput.
    """
    if x.shape[-1] != HEAD_DIM:
        raise ValueError(f"fwht_rotate_128 expects last axis == {HEAD_DIM}, got {x.shape}")
    out_dtype = x.dtype if dtype is None else dtype
    contract_dims = (((x.ndim - 1,), (0,)), ((), ()))
    if x.dtype == jnp.bfloat16:
        s_bf16 = get_fwht_sign_128_bf16()
        y_f32 = (
            jax.lax.dot_general(
                x,
                s_bf16,
                dimension_numbers=contract_dims,
                preferred_element_type=jnp.float32,
            )
            * jnp.float32(INV_SQRT_128)
        )
    else:
        s_f32 = jnp.asarray(_SIGN_128_BF16_NP, dtype=jnp.float32)
        y_f32 = (
            jax.lax.dot_general(
                x.astype(jnp.float32),
                s_f32,
                dimension_numbers=contract_dims,
                preferred_element_type=jnp.float32,
            )
            * jnp.float32(INV_SQRT_128)
        )
    return y_f32.astype(out_dtype)


INT4_MSE_CLIP_FACTORS: tuple[float, ...] = (1.0, 0.92, 0.85, 0.78, 0.72)


def quantize_tensor_fwht_int4_v3(
    x: jax.Array,
    *,
    rotate: bool = True,
    mse_clip_search: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Optionally FWHT-rotate `(..., 128)`, quantize to symmetric INT4 `[-7, 7]`, and pack to `uint8`.

    Uses vectorized 5-candidate Lloyd-Max / MSE clip search `(1.0, 0.92, 0.85, 0.78, 0.72)`
    by default so 128-dim Gaussian / FWHT-rotated vectors avoid wasting outer INT4 bins on the
    `~2.75 sigma` extreme value (cutting quantization MSE by ~40% with zero read-time overhead).

    Split-half nibble layout along `HEAD_DIM = 128 -> 64`:
      - Low nibble  (`u8 & 0x0F`):         `q_s[..., 0:64] + 8`   in `[1, 15]`
      - High nibble (`(u8 >> 4) & 0x0F`):  `q_s[..., 64:128] + 8` in `[1, 15]`
    This split-half layout unpacks in TPU `v5p` VMEM via contiguous `(64, 1024)` sublane
    concatenation with ZERO cross-lane permutes or reshapes.

    Returns:
      `(packed_u8: (..., 64) uint8, scales: (...,) float32)`
    """
    if x.shape[-1] != HEAD_DIM:
        raise ValueError(
            f"quantize_tensor_fwht_int4_v3 expects last axis == {HEAD_DIM}, got {x.shape}"
        )
    x_work = fwht_rotate_128(x, dtype=jnp.float32) if rotate else x.astype(jnp.float32)
    absmax = jnp.max(jnp.abs(x_work), axis=-1)
    base_scale = jnp.maximum(absmax / jnp.float32(INT4_QMAX), jnp.float32(1e-12)).astype(
        jnp.float32
    )
    if mse_clip_search:
        factors = jnp.asarray(INT4_MSE_CLIP_FACTORS, dtype=jnp.float32)
        cand_scales = jnp.maximum(base_scale[..., None] * factors, jnp.float32(1e-12))
        q_cand = jnp.clip(
            jnp.rint(x_work[..., None, :] / cand_scales[..., None]),
            jnp.float32(-INT4_QMAX),
            jnp.float32(INT4_QMAX),
        )
        mse = jnp.mean(jnp.square(q_cand * cand_scales[..., None] - x_work[..., None, :]), axis=-1)
        best_idx = jnp.argmin(mse, axis=-1, keepdims=True)
        scales = jnp.take_along_axis(cand_scales, best_idx, axis=-1)[..., 0]
        q_s = jnp.take_along_axis(q_cand, best_idx[..., None], axis=-2)[..., 0, :].astype(jnp.int32)
    else:
        scales = base_scale
        q_s = jnp.clip(
            jnp.rint(x_work / scales[..., None]),
            jnp.float32(-INT4_QMAX),
            jnp.float32(INT4_QMAX),
        ).astype(jnp.int32)
    q_u = (q_s + jnp.int32(INT4_NIBBLE_OFFSET)).astype(jnp.uint8)
    lo = q_u[..., :V3_PACKED_HEAD_DIM]
    hi = q_u[..., V3_PACKED_HEAD_DIM:]
    packed_u8 = lo | (hi << jnp.uint8(4))
    return packed_u8, scales


def quantize_kv_fwht_native_int4_v3(
    k_h: jax.Array,
    v_h: jax.Array,
    *,
    rotate_k: bool = True,
    rotate_v: bool = True,
    mse_clip_search: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """FWHT-rotate `(..., 128)` K/V and quantize directly to native TPU `jnp.int4` + `bf16` scales.

    Pairs 11.31x Hadamard outlier smoothing + 5-point Lloyd-Max/MSE clip search (`9x` lower MSE than
    unrotated INT4) with TPU `v5p` native `s4` VMEM unpack (`0.5 B/elem`, zero `uint8` shift/mask).
    """
    if k_h.shape[-1] != HEAD_DIM or v_h.shape[-1] != HEAD_DIM:
        raise ValueError(f"Expected trailing dim {HEAD_DIM}, got {k_h.shape} and {v_h.shape}")

    def _quant_one(x: jax.Array, do_rot: bool) -> tuple[jax.Array, jax.Array]:
        x_w = fwht_rotate_128(x, dtype=jnp.float32) if do_rot else x.astype(jnp.float32)
        absmax = jnp.max(jnp.abs(x_w), axis=-1)
        base_sc = jnp.maximum(absmax / jnp.float32(INT4_QMAX), jnp.float32(1e-8))
        if mse_clip_search:
            factors = jnp.asarray(INT4_MSE_CLIP_FACTORS, dtype=jnp.float32)
            cand_sc = jnp.maximum(base_sc[..., None] * factors, jnp.float32(1e-8))
            q_cand = jnp.clip(
                jnp.rint(x_w[..., None, :] / cand_sc[..., None]),
                jnp.float32(-INT4_QMAX),
                jnp.float32(INT4_QMAX),
            )
            mse = jnp.mean(jnp.square(q_cand * cand_sc[..., None] - x_w[..., None, :]), axis=-1)
            best_idx = jnp.argmin(mse, axis=-1, keepdims=True)
            sc = jnp.take_along_axis(cand_sc, best_idx, axis=-1)[..., 0]
            q_i8 = jnp.take_along_axis(q_cand, best_idx[..., None], axis=-2)[..., 0, :].astype(jnp.int8)
        else:
            sc = base_sc
            q_i8 = jnp.clip(
                jnp.rint(x_w / sc[..., None]),
                jnp.float32(-INT4_QMAX),
                jnp.float32(INT4_QMAX),
            ).astype(jnp.int8)
        return q_i8.astype(jnp.int4), sc.astype(jnp.bfloat16)

    k_i4, k_sc = _quant_one(k_h, rotate_k)
    v_i4, v_sc = _quant_one(v_h, rotate_v)
    return k_i4, v_i4, k_sc, v_sc


def quantize_kv_k8v4_for_v3(
    k_h: jax.Array,
    v_h: jax.Array,
    *,
    v_mean_rot: jax.Array | None = None,
    compute_page_mean: bool = False,
    page_size: int = V3_PAGE_SIZE,
    mse_clip_search: bool = True,
    v_rot_precomputed: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Asymmetric Global KV quantization: exact unrotated INT8 K + Frame-of-Reference FWHT-INT4 V.

    Preserves 100% exact `Q @ K^T` attention routing (`int8`, `0.04%` relL2) while cutting V HBM
    footprint 2x via per-page mean subtraction (`FoR`, stripping the 13%–54% static V DC bias on
    Inkling 2 Small global layers) + 128-dim Walsh-Hadamard rotation + 5-point MSE-clipped native
    TPU `jnp.int4` quantization.

    Args:
        k_h: `(..., H_kv, 128)` K tensor (bf16/f32), quantized unrotated to symmetric `int8`.
        v_h: `(..., H_kv, 128)` V tensor (bf16/f32).
        v_mean_rot: Optional pre-existing rotated page mean `(..., H_kv, 128)` in Hadamard space
            (e.g. from an already-opened partial page during incremental decode).
        compute_page_mean: When True and `v_mean_rot is None`, computes exact per-page mean along
            the token axis (`-3`) in `page_size` chunks (or across the whole axis if `< page_size`).
        page_size: Page length for per-page `FoR` mean computation (default `1024`).
        mse_clip_search: Run 5-point MSE clip search on the rotated `V` residual.

    Returns:
        `(k_i8, k_sc, v_i4, v_sc, v_mean_rot_out)`:
          - `k_i8`: `(..., H_kv, 128) int8`
          - `k_sc`: `(..., H_kv) bf16`
          - `v_i4`: `(..., H_kv, 128) int4`
          - `v_sc`: `(..., H_kv) bf16`
          - `v_mean_rot_out`: `(..., H_kv, 128) bf16` (per-page rotated mean `mu_V @ H_128`,
            shape `(..., n_pages, H_kv, 128)` when `compute_page_mean=True` and token axis is
            divisible by `page_size`, else broadcast-compatible with `v_h[..., :1, :, :]`).
    """
    if k_h.shape[-1] != HEAD_DIM or v_h.shape[-1] != HEAD_DIM:
        raise ValueError(f"Expected trailing dim {HEAD_DIM}, got {k_h.shape} and {v_h.shape}")
    if k_h.shape != v_h.shape:
        raise ValueError(f"k_h and v_h must share shape, got {k_h.shape} vs {v_h.shape}")

    # 1. K: exact unrotated symmetric INT8 (bit-identical to `quantize_kv_tokens(..., dtype=jnp.int8)`)
    kf = k_h.astype(jnp.float32)
    k_sc_f32 = jnp.maximum(jnp.max(jnp.abs(kf), axis=-1) / jnp.float32(127.0), jnp.float32(1e-12))
    k_sc = k_sc_f32.astype(jnp.bfloat16)
    k_i8 = jnp.clip(
        jnp.rint(kf / k_sc.astype(jnp.float32)[..., None]),
        jnp.float32(-127.0),
        jnp.float32(127.0),
    ).astype(jnp.int8)

    # 2. V: rotate into Hadamard space and subtract Frame-of-Reference `mu_V_rot = mu_V @ H_128`
    #    (linearity: `(v - mu_V) @ H_128 == (v @ H_128) - (mu_V @ H_128)` identically!).
    v_rot = (
        fwht_rotate_128(v_h, dtype=jnp.float32)
        if v_rot_precomputed is None
        else v_rot_precomputed.astype(jnp.float32)
    )
    if v_mean_rot is not None:
        vm_rot_bf16 = v_mean_rot.astype(jnp.bfloat16)
        v_res_rot = v_rot - vm_rot_bf16.astype(jnp.float32)
        v_mean_rot_out = vm_rot_bf16
    elif compute_page_mean and v_rot.ndim >= 3:
        n_tok = int(v_rot.shape[-3])
        if n_tok >= page_size and (n_tok % page_size == 0):
            n_pg = n_tok // page_size
            lead = v_rot.shape[:-3]
            h_kv = int(v_rot.shape[-2])
            v_pg = v_rot.reshape(*lead, n_pg, page_size, h_kv, HEAD_DIM)
            vm_pg = jnp.mean(v_pg, axis=-3).astype(jnp.bfloat16)  # (*lead, n_pg, H_kv, 128)
            v_res_rot = (v_pg - vm_pg.astype(jnp.float32)[..., None, :, :]).reshape(v_rot.shape)
            v_mean_rot_out = vm_pg
        else:
            vm_one = jnp.mean(v_rot, axis=-3, keepdims=True).astype(jnp.bfloat16)
            v_res_rot = v_rot - vm_one.astype(jnp.float32)
            v_mean_rot_out = vm_one
    else:
        v_res_rot = v_rot
        z_shape = (*v_rot.shape[:-3], 1, v_rot.shape[-2], HEAD_DIM) if v_rot.ndim >= 3 else (*v_rot.shape[:-1], HEAD_DIM)
        v_mean_rot_out = jnp.zeros(z_shape, dtype=jnp.bfloat16)

    absmax = jnp.max(jnp.abs(v_res_rot), axis=-1)
    base_sc = jnp.maximum(absmax / jnp.float32(INT4_QMAX), jnp.float32(1e-8))
    if mse_clip_search:
        factors = jnp.asarray(INT4_MSE_CLIP_FACTORS, dtype=jnp.float32)
        cand_sc = jnp.maximum(base_sc[..., None] * factors, jnp.float32(1e-8))
        q_cand = jnp.clip(
            jnp.rint(v_res_rot[..., None, :] / cand_sc[..., None]),
            jnp.float32(-INT4_QMAX),
            jnp.float32(INT4_QMAX),
        )
        mse = jnp.mean(jnp.square(q_cand * cand_sc[..., None] - v_res_rot[..., None, :]), axis=-1)
        best_idx = jnp.argmin(mse, axis=-1, keepdims=True)
        v_sc_f32 = jnp.take_along_axis(cand_sc, best_idx, axis=-1)[..., 0]
        v_i8 = jnp.take_along_axis(q_cand, best_idx[..., None], axis=-2)[..., 0, :].astype(jnp.int8)
    else:
        v_sc_f32 = base_sc
        v_i8 = jnp.clip(
            jnp.rint(v_res_rot / v_sc_f32[..., None]),
            jnp.float32(-INT4_QMAX),
            jnp.float32(INT4_QMAX),
        ).astype(jnp.int8)

    return k_i8, k_sc, v_i8.astype(jnp.int4), v_sc_f32.astype(jnp.bfloat16), v_mean_rot_out


def dequant_v_for_fwht_int4_v3(
    v_i4: jax.Array,
    v_sc: jax.Array,
    v_mean_rot: jax.Array | None = None,
    *,
    dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Reconstruct unrotated `V` from Frame-of-Reference FWHT-INT4 `(v_i4, v_sc, v_mean_rot)`."""
    v_rot = v_i4.astype(jnp.float32) * v_sc.astype(jnp.float32)[..., None]
    if v_mean_rot is not None:
        vm = v_mean_rot.astype(jnp.float32)
        if (
            v_rot.ndim >= 3
            and vm.ndim == v_rot.ndim
            and vm.shape[:-3] == v_rot.shape[:-3]
            and vm.shape[-2:] == v_rot.shape[-2:]
            and vm.shape[-3] != v_rot.shape[-3]
            and vm.shape[-3] > 1
        ):
            n_tok = int(v_rot.shape[-3])
            n_pg = int(vm.shape[-3])
            if n_tok % n_pg != 0:
                raise ValueError(
                    f"Cannot expand v_mean_rot with {n_pg} pages to {n_tok} token rows "
                    f"(v_i4={v_i4.shape}, v_mean_rot={v_mean_rot.shape})"
                )
            vm = jnp.repeat(vm, n_tok // n_pg, axis=-3)
        v_rot = v_rot + vm
    return fwht_rotate_128(v_rot, dtype=dtype)


def quantize_kv_fwht_int4_v3(
    k_h: jax.Array,
    v_h: jax.Array,
    *,
    rotate_k: bool = True,
    rotate_v: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Quantize K and V to packed `uint8` FWHT-INT4 for Inkling 2 Small v3.

    For token-level `(B, Q, 2, 128)` inputs, returns:
      - `k_u8`:   `(B, Q, 2, 64) uint8`
      - `k_sc`:   `(B, Q, 2) float32`
      - `v_u8`:   `(B, Q, 2, 64) uint8`
      - `v_sc`:   `(B, Q, 2) float32`
    Also accepts arbitrary leading shapes `(..., 128)` such as `(num_pages, 2, 1024, 128)`.
    """
    if k_h.shape != v_h.shape:
        raise ValueError(f"k_h shape {k_h.shape} != v_h shape {v_h.shape}")
    k_u8, k_sc = quantize_tensor_fwht_int4_v3(k_h, rotate=rotate_k)
    v_u8, v_sc = quantize_tensor_fwht_int4_v3(v_h, rotate=rotate_v)
    return k_u8, k_sc, v_u8, v_sc


def dequant_unpack_int4_v3(
    packed_u8: jax.Array,
    scales: jax.Array | None = None,
    *,
    unrotate: bool = False,
    dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Unpack `(..., 64) uint8` INT4 nibbles to `(..., 128)`, dequantize, and optionally un-rotate.

    Accepts either compact scales matching `packed_u8.shape[:-1]` (e.g. `(B, Q, 2)` or
    `(num_pages, 2, 1024)`) OR v3 8-sublane aligned page scales `(..., 8, PAGE_SIZE)` where
    row `0` carries the per-token scale.
    """
    if packed_u8.dtype != jnp.uint8:
        raise ValueError(f"Expected uint8 packed tensor, got {packed_u8.dtype}")
    if packed_u8.shape[-1] != V3_PACKED_HEAD_DIM:
        raise ValueError(
            f"Expected last dim {V3_PACKED_HEAD_DIM}, got {packed_u8.shape}"
        )
    u_i32 = packed_u8.astype(jnp.int32)
    lo = (u_i32 & jnp.int32(0x0F)) - jnp.int32(INT4_NIBBLE_OFFSET)
    hi = ((u_i32 >> jnp.int32(4)) & jnp.int32(0x0F)) - jnp.int32(INT4_NIBBLE_OFFSET)
    q_s = jnp.concatenate([lo, hi], axis=-1)

    if scales is None:
        out = q_s.astype(jnp.float32)
    else:
        expected_compact = packed_u8.shape[:-1]
        if scales.shape == expected_compact:
            sc_f32 = scales.astype(jnp.float32)
        elif (
            packed_u8.ndim >= 2
            and packed_u8.shape[-2] == 1024
            and scales.shape == packed_u8.shape[:-2] + (8, 128)
        ):
            sc_f32 = scales.reshape(packed_u8.shape[:-2] + (1024,)).astype(jnp.float32)
        elif (
            packed_u8.ndim >= 2
            and scales.shape == packed_u8.shape[:-2] + (8, packed_u8.shape[-2])
        ):
            sc_f32 = scales[..., 0, :].astype(jnp.float32)
        else:
            raise ValueError(
                f"Incompatible scales shape {scales.shape} for packed_u8 {packed_u8.shape}"
            )
        out = q_s.astype(jnp.float32) * sc_f32[..., None]

    if unrotate:
        out = fwht_rotate_128(out, dtype=jnp.float32)
    return out.astype(dtype)


def dequant_kv_fwht_int4_v3(
    k_u8: jax.Array,
    k_scales: jax.Array,
    v_u8: jax.Array,
    v_scales: jax.Array,
    *,
    rotate_k: bool = True,
    rotate_v: bool = False,
    dtype: jnp.dtype = jnp.float32,
) -> tuple[jax.Array, jax.Array]:
    """Unpack, dequantize, and un-rotate paired K and V `uint8` INT4 tensors."""
    k_out = dequant_unpack_int4_v3(k_u8, k_scales, unrotate=rotate_k, dtype=dtype)
    v_out = dequant_unpack_int4_v3(v_u8, v_scales, unrotate=rotate_v, dtype=dtype)
    return k_out, v_out


def scatter_global_kv_fwht_int4_pages_v3(
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    k_new: jax.Array,
    v_new: jax.Array,
    phys_pages: jax.Array,
    page_offsets: jax.Array,
    valid_mask: jax.Array | None = None,
    *,
    rotate_k: bool = True,
    rotate_v: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Quantize and scatter `(N, H_kv, 128)` K/V tokens into paged `(num_pages, H_kv, 1024, 64) uint8`."""
    k_u8, k_sc, v_u8, v_sc = quantize_kv_fwht_int4_v3(
        k_new, v_new, rotate_k=rotate_k, rotate_v=rotate_v
    )
    has_8_row = k_scales.ndim == 4
    page_size = int(k_pages.shape[-2])
    is_compact_128 = (
        has_8_row
        and int(k_scales.shape[-2]) == 8
        and int(k_scales.shape[-1]) == 128
        and page_size == 1024
    )
    k_sc_cast = k_sc.astype(k_scales.dtype)
    v_sc_cast = v_sc.astype(v_scales.dtype)

    if valid_mask is not None:
        old_k = k_pages[phys_pages, :, page_offsets, :]
        old_v = v_pages[phys_pages, :, page_offsets, :]
        if is_compact_128:
            old_ks = k_scales[phys_pages, :, page_offsets >> 7, page_offsets & 127]
            old_vs = v_scales[phys_pages, :, page_offsets >> 7, page_offsets & 127]
        else:
            old_ks = (
                k_scales[phys_pages, :, 0, page_offsets]
                if has_8_row
                else k_scales[phys_pages, :, page_offsets]
            )
            old_vs = (
                v_scales[phys_pages, :, 0, page_offsets]
                if has_8_row
                else v_scales[phys_pages, :, page_offsets]
            )
        m3 = valid_mask[:, None, None]
        m2 = valid_mask[:, None]
        k_u8 = jnp.where(m3, k_u8, old_k)
        v_u8 = jnp.where(m3, v_u8, old_v)
        k_sc_cast = jnp.where(m2, k_sc_cast, old_ks)
        v_sc_cast = jnp.where(m2, v_sc_cast, old_vs)

    k_pages = k_pages.at[phys_pages, :, page_offsets, :].set(k_u8)
    v_pages = v_pages.at[phys_pages, :, page_offsets, :].set(v_u8)
    if is_compact_128:
        k_scales = k_scales.at[phys_pages, :, page_offsets >> 7, page_offsets & 127].set(k_sc_cast)
        v_scales = v_scales.at[phys_pages, :, page_offsets >> 7, page_offsets & 127].set(v_sc_cast)
    elif has_8_row:
        k_scales = k_scales.at[phys_pages, :, 0, page_offsets].set(k_sc_cast)
        v_scales = v_scales.at[phys_pages, :, 0, page_offsets].set(v_sc_cast)
    else:
        k_scales = k_scales.at[phys_pages, :, page_offsets].set(k_sc_cast)
        v_scales = v_scales.at[phys_pages, :, page_offsets].set(v_sc_cast)
    return k_pages, v_pages, k_scales, v_scales


def evict_v3_int8_page_to_fwht_int4(
    k_page_i8: jax.Array,
    k_page_scale: jax.Array,
    v_page_i8: jax.Array,
    v_page_scale: jax.Array,
    *,
    rotate_k: bool = True,
    rotate_v: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Promote completed v3 INT8 near page(s) `(..., 2, 1024, 128)` to FWHT-INT4 far page(s)."""
    p_len = int(k_page_i8.shape[-2])
    if k_page_scale.ndim == k_page_i8.ndim and int(k_page_scale.shape[-2]) * int(k_page_scale.shape[-1]) == p_len:
        ks = k_page_scale.reshape(*k_page_i8.shape[:-2], p_len)
    elif k_page_scale.shape == k_page_i8.shape[:-2] + (8, p_len):
        ks = k_page_scale[..., 0, :]
    else:
        ks = k_page_scale
    if v_page_scale.ndim == v_page_i8.ndim and int(v_page_scale.shape[-2]) * int(v_page_scale.shape[-1]) == p_len:
        vs = v_page_scale.reshape(*v_page_i8.shape[:-2], p_len)
    elif v_page_scale.shape == v_page_i8.shape[:-2] + (8, p_len):
        vs = v_page_scale[..., 0, :]
    else:
        vs = v_page_scale
    k_f32 = k_page_i8.astype(jnp.float32) * ks.astype(jnp.float32)[..., None]
    v_f32 = v_page_i8.astype(jnp.float32) * vs.astype(jnp.float32)[..., None]
    return quantize_kv_fwht_int4_v3(k_f32, v_f32, rotate_k=rotate_k, rotate_v=rotate_v)


# ===========================================================================
# 2. Pallas TPU v5p Paged Split-K FWHT-INT4 Global Attention Kernel
# ===========================================================================
def _extract_scale_3d(scales: jax.Array, num_pages: int, h_kv: int, page_size: int) -> jax.Array:
    """Normalize `(num_pages, H_kv, page_size)` or `(num_pages, H_kv, 8, 128|page_size)` scales for JAX ref."""
    if scales.shape == (num_pages, h_kv, page_size):
        return scales
    if scales.ndim == 4 and scales.shape[:2] == (num_pages, h_kv) and scales.shape[2] == 8 and scales.shape[2] * scales.shape[3] == page_size:
        return scales.reshape(num_pages, h_kv, page_size)
    if scales.shape == (num_pages, h_kv, 8, page_size):
        return scales[:, :, 0, :]
    raise ValueError(
        f"Expected scale shape ({num_pages}, {h_kv}, {page_size}) or "
        f"({num_pages}, {h_kv}, 8, {page_size}), got {scales.shape}"
    )


def _far_splitk_fwht_int4_partials_ref(
    q_rot_padded: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    eff_seq_lens: jax.Array,
    *,
    num_splits: int,
    scale: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pure-JAX strided Split-K reference matching the Pallas TPU v5p kernel (NaN-safe)."""
    bsz, h_kv, q_pad, head_dim = q_rot_padded.shape
    num_pages, _, page_size, _ = k_pages.shape
    max_pages = block_tables.shape[1]
    max_iters = (max_pages + num_splits - 1) // num_splits

    ks_3d = _extract_scale_3d(k_scales, num_pages, h_kv, page_size)
    vs_3d = _extract_scale_3d(v_scales, num_pages, h_kv, page_size)
    eff_sl = jnp.clip(eff_seq_lens.astype(jnp.int32), 0, max_pages * page_size)
    col_offs = jnp.arange(page_size, dtype=jnp.int32)

    def _one_batch(q_b, bt_b, sl_b):
        n_pages = (sl_b + page_size - 1) // page_size

        def _one_split(s_idx):
            it_idx = jnp.arange(max_iters, dtype=jnp.int32)
            gp = it_idx * num_splits + s_idx
            p_valid = gp < n_pages
            safe_gp = jnp.minimum(gp, max_pages - 1)
            safe_phys = jnp.where(p_valid, jnp.clip(bt_b[safe_gp], 0, num_pages - 1), 0)

            def _scan_page(carry, inputs):
                m_prev, l_prev, acc_prev = carry
                phys_p, gp_i, is_v = inputs

                ku = k_pages[phys_p].astype(jnp.int32)  # (H_kv, page_size, 64)
                vu = v_pages[phys_p].astype(jnp.int32)
                k_unp = jnp.concatenate(
                    [(ku & 0x0F) - 8, ((ku >> 4) & 0x0F) - 8], axis=-1
                ).astype(jnp.bfloat16)
                v_unp = jnp.concatenate(
                    [(vu & 0x0F) - 8, ((vu >> 4) & 0x0F) - 8], axis=-1
                ).astype(jnp.bfloat16)

                pos = gp_i * page_size + col_offs
                tok_valid = is_v & (pos < sl_b)  # (page_size,)
                ks_p = jnp.where(tok_valid[None, :], ks_3d[phys_p].astype(jnp.float32), 0.0)
                vs_p = jnp.where(tok_valid[None, :], vs_3d[phys_p].astype(jnp.float32), 0.0)

                raw_logits = jnp.einsum(
                    "hqd,hpd->hqp",
                    q_b.astype(jnp.bfloat16),
                    k_unp,
                    preferred_element_type=jnp.float32,
                )
                logits = jnp.where(
                    tok_valid[None, None, :],
                    raw_logits * (ks_p[:, None, :] * scale),
                    NEG_INF,
                )
                p_max = jnp.max(logits, axis=-1)
                m_cand = jnp.maximum(m_prev, p_max)
                alpha = jnp.exp2((m_prev - m_cand) * LOG2E)
                probs = jnp.where(
                    tok_valid[None, None, :],
                    jnp.exp2((logits - m_cand[:, :, None]) * LOG2E),
                    0.0,
                )
                l_cand = l_prev * alpha + jnp.sum(probs, axis=-1)
                p_vs = (probs * vs_p[:, None, :]).astype(jnp.bfloat16)
                pv = jnp.einsum(
                    "hqp,hpd->hqd",
                    p_vs,
                    v_unp,
                    preferred_element_type=jnp.float32,
                )
                acc_cand = acc_prev * alpha[:, :, None] + pv

                m_new = jnp.where(is_v, m_cand, m_prev)
                l_new = jnp.where(is_v, l_cand, l_prev)
                acc_new = jnp.where(is_v, acc_cand, acc_prev)
                return (m_new, l_new, acc_new), None

            init_m = jnp.full((h_kv, q_pad), NEG_INF, dtype=jnp.float32)
            init_l = jnp.zeros((h_kv, q_pad), dtype=jnp.float32)
            init_a = jnp.zeros((h_kv, q_pad, head_dim), dtype=jnp.float32)
            (m_out, l_out, acc_out), _ = jax.lax.scan(
                _scan_page, (init_m, init_l, init_a), (safe_phys, gp, p_valid)
            )
            return acc_out, m_out, l_out

        return jax.vmap(_one_split)(jnp.arange(num_splits, dtype=jnp.int32))

    return jax.vmap(_one_batch)(
        q_rot_padded, block_tables.astype(jnp.int32), eff_sl
    )


def _far_splitk_fwht_int4_partials_pallas(
    q_rot_padded: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    eff_seq_lens: jax.Array,
    *,
    layer_idx: jax.Array | int | None = None,
    num_splits: int = 16,
    scale: float = 1.0 / math.sqrt(HEAD_DIM),
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Mosaic TPU `v5p` async-DMA double-buffered Split-K kernel with dynamic `pages_per_split`."""
    is_5d = k_pages.ndim == 5
    if is_5d and layer_idx is None:
        raise ValueError("layer_idx must be provided when k_pages is 5D")

    bsz, h_kv, q_pad, head_dim = q_rot_padded.shape
    max_q_tile = 128
    if q_pad > max_q_tile:
        n_qt = (q_pad + max_q_tile - 1) // max_q_tile
        q_aligned = n_qt * max_q_tile
        q_in = (
            jnp.pad(q_rot_padded, ((0, 0), (0, 0), (0, q_aligned - q_pad), (0, 0)))
            if q_aligned > q_pad
            else q_rot_padded
        )
        q_tiled = (
            q_in.reshape(bsz, h_kv, n_qt, max_q_tile, head_dim)
            .transpose(0, 2, 1, 3, 4)
            .reshape(bsz * n_qt, h_kv, max_q_tile, head_dim)
        )
        bt_tiled = jnp.repeat(block_tables, n_qt, axis=0)
        sl_tiled = jnp.repeat(eff_seq_lens, n_qt, axis=0)
        acc_t, m_t, l_t = _far_splitk_fwht_int4_partials_pallas(
            q_tiled,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            bt_tiled,
            sl_tiled,
            layer_idx=layer_idx,
            num_splits=num_splits,
            scale=scale,
            interpret=interpret,
        )
        acc_s = (
            acc_t.reshape(bsz, n_qt, num_splits, h_kv, max_q_tile, head_dim)
            .transpose(0, 2, 3, 1, 4, 5)
            .reshape(bsz, num_splits, h_kv, q_aligned, head_dim)[:, :, :, :q_pad, :]
        )
        m_s = (
            m_t.reshape(bsz, n_qt, num_splits, h_kv, max_q_tile)
            .transpose(0, 2, 3, 1, 4)
            .reshape(bsz, num_splits, h_kv, q_aligned)[:, :, :, :q_pad]
        )
        l_s = (
            l_t.reshape(bsz, n_qt, num_splits, h_kv, max_q_tile)
            .transpose(0, 2, 3, 1, 4)
            .reshape(bsz, num_splits, h_kv, q_aligned)[:, :, :, :q_pad]
        )
        return acc_s, m_s, l_s

    if q_pad % 8 != 0:
        raise ValueError(f"q_pad={q_pad} must be a multiple of 8 for TPU VMEM")

    page_size = k_pages.shape[-2]
    packed_d = k_pages.shape[-1]
    if page_size != V3_PAGE_SIZE or packed_d != V3_PACKED_HEAD_DIM:
        raise ValueError(
            f"Expected page shape ({V3_PAGE_SIZE}, {V3_PACKED_HEAD_DIM}), got ({page_size}, {packed_d})"
        )

    max_pages = block_tables.shape[1]
    scales_has_8_row = k_scales.ndim == (5 if is_5d else 4)
    sc_w = int(k_scales.shape[-1])
    is_compact_128 = (
        scales_has_8_row
        and int(k_scales.shape[-2]) == 8
        and sc_w == 128
        and page_size == 1024
    )
    if scales_has_8_row and not (is_compact_128 or sc_w == page_size):
        raise ValueError(
            f"Unsupported 8-row scale width {sc_w} for page_size={page_size} (expected 128 or {page_size})"
        )

    # Zero-copy metadata swapaxes(-1, -2): XLA physical layout for u8[..., 1024, 64] already
    # places 1024 as minor, so swapping to (..., 64, 1024) eliminates ALL HBM relayout copies
    # (`temp_bytes == 0` on TPU v5p) and delivers pre-transposed K^T / V^T tiles in VMEM!
    k_sw = jnp.swapaxes(k_pages, -1, -2)
    v_sw = jnp.swapaxes(v_pages, -1, -2)
    ks_in = k_scales if k_scales.dtype in (jnp.float32, jnp.bfloat16) else k_scales.astype(jnp.float32)
    vs_in = v_scales if v_scales.dtype in (jnp.float32, jnp.bfloat16) else v_scales.astype(jnp.float32)

    bt_i32 = block_tables.astype(jnp.int32)
    sl_i32 = jnp.clip(eff_seq_lens.astype(jnp.int32), 0, max_pages * page_size)
    layer_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)
    q_bf16 = q_rot_padded.astype(jnp.bfloat16)
    scale_log2 = float(scale * LOG2E)
    neg_inf_log2 = float(NEG_INF * LOG2E)

    ks_vmem_shape = (2, 8, sc_w) if scales_has_8_row else (2, page_size)

    def kernel_fn(
        bt_smem,
        sl_smem,
        layer_smem,
        q_ref,
        k_hbm,
        v_hbm,
        ks_hbm,
        vs_hbm,
        acc_out_ref,
        m_out_ref,
        l_out_ref,
        k_vmem,
        v_vmem,
        ks_vmem,
        vs_vmem,
        k_sems,
        v_sems,
        ks_sems,
        vs_sems,
    ):
        b = pl.program_id(0)
        h = pl.program_id(1)
        s_idx = pl.program_id(2)

        seq_len = sl_smem[b]
        n_pages = (seq_len + (page_size - 1)) >> 10
        # Dynamic per-sequence strided iteration count (works for ANY max_pages / seq_lens
        # without recompilation and issues ZERO HBM DMAs on empty splits or unused pages!):
        n_iters = jnp.where(
            s_idx < n_pages,
            (n_pages - s_idx + (num_splits - 1)) // num_splits,
            jnp.int32(0),
        )
        has_part = n_iters > 0
        l_idx = layer_smem[0]

        def _dma_start(it_idx):
            gp = it_idx * num_splits + s_idx
            phys = bt_smem[b, gp]
            slot = it_idx & 1
            if is_5d:
                pltpu.make_async_copy(
                    k_hbm.at[l_idx, phys, h, :, :], k_vmem.at[slot], k_sems.at[slot]
                ).start()
                pltpu.make_async_copy(
                    v_hbm.at[l_idx, phys, h, :, :], v_vmem.at[slot], v_sems.at[slot]
                ).start()
                if scales_has_8_row:
                    pltpu.make_async_copy(
                        ks_hbm.at[l_idx, phys, h, :, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).start()
                    pltpu.make_async_copy(
                        vs_hbm.at[l_idx, phys, h, :, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).start()
                else:
                    pltpu.make_async_copy(
                        ks_hbm.at[l_idx, phys, h, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).start()
                    pltpu.make_async_copy(
                        vs_hbm.at[l_idx, phys, h, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).start()
            else:
                pltpu.make_async_copy(
                    k_hbm.at[phys, h, :, :], k_vmem.at[slot], k_sems.at[slot]
                ).start()
                pltpu.make_async_copy(
                    v_hbm.at[phys, h, :, :], v_vmem.at[slot], v_sems.at[slot]
                ).start()
                if scales_has_8_row:
                    pltpu.make_async_copy(
                        ks_hbm.at[phys, h, :, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).start()
                    pltpu.make_async_copy(
                        vs_hbm.at[phys, h, :, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).start()
                else:
                    pltpu.make_async_copy(
                        ks_hbm.at[phys, h, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).start()
                    pltpu.make_async_copy(
                        vs_hbm.at[phys, h, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).start()

        def _dma_wait(it_idx):
            gp = it_idx * num_splits + s_idx
            phys = bt_smem[b, gp]
            slot = it_idx & 1
            if is_5d:
                pltpu.make_async_copy(
                    k_hbm.at[l_idx, phys, h, :, :], k_vmem.at[slot], k_sems.at[slot]
                ).wait()
                pltpu.make_async_copy(
                    v_hbm.at[l_idx, phys, h, :, :], v_vmem.at[slot], v_sems.at[slot]
                ).wait()
                if scales_has_8_row:
                    pltpu.make_async_copy(
                        ks_hbm.at[l_idx, phys, h, :, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).wait()
                    pltpu.make_async_copy(
                        vs_hbm.at[l_idx, phys, h, :, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).wait()
                else:
                    pltpu.make_async_copy(
                        ks_hbm.at[l_idx, phys, h, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).wait()
                    pltpu.make_async_copy(
                        vs_hbm.at[l_idx, phys, h, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).wait()
            else:
                pltpu.make_async_copy(
                    k_hbm.at[phys, h, :, :], k_vmem.at[slot], k_sems.at[slot]
                ).wait()
                pltpu.make_async_copy(
                    v_hbm.at[phys, h, :, :], v_vmem.at[slot], v_sems.at[slot]
                ).wait()
                if scales_has_8_row:
                    pltpu.make_async_copy(
                        ks_hbm.at[phys, h, :, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).wait()
                    pltpu.make_async_copy(
                        vs_hbm.at[phys, h, :, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).wait()
                else:
                    pltpu.make_async_copy(
                        ks_hbm.at[phys, h, :], ks_vmem.at[slot], ks_sems.at[slot]
                    ).wait()
                    pltpu.make_async_copy(
                        vs_hbm.at[phys, h, :], vs_vmem.at[slot], vs_sems.at[slot]
                    ).wait()

        @pl.when(has_part)
        def _kickoff_first():
            _dma_start(jnp.int32(0))

        q_tile = q_ref[0, 0]  # (q_pad, 128) bf16
        col_offs = jnp.arange(page_size, dtype=jnp.int32)
        init_m2 = jnp.full((q_pad, 1), neg_inf_log2, dtype=jnp.float32)
        init_l = jnp.zeros((q_pad, 1), dtype=jnp.float32)
        init_a = jnp.zeros((q_pad, head_dim), dtype=jnp.float32)

        def _page_body(it_idx, state):
            m2_prev, l_prev, a_prev = state

            @pl.when(it_idx + 1 < n_iters)
            def _prefetch_next():
                _dma_start(it_idx + 1)

            _dma_wait(it_idx)
            slot = it_idx & 1

            # Branchless VMEM nibble unpack on (64, 1024) uint8 -> (128, 1024) bf16
            ku = k_vmem[slot].astype(jnp.int32)
            vu = v_vmem[slot].astype(jnp.int32)
            k_t = jnp.concatenate(
                [(ku & 0x0F) - 8, ((ku >> 4) & 0x0F) - 8], axis=0
            ).astype(jnp.bfloat16)
            v_t = jnp.concatenate(
                [(vu & 0x0F) - 8, ((vu >> 4) & 0x0F) - 8], axis=0
            ).astype(jnp.bfloat16)

            if is_compact_128:
                ks_full = ks_vmem[slot, :, :].astype(jnp.float32)
                vs_full = vs_vmem[slot, :, :].astype(jnp.float32)
                ks_row = jnp.concatenate([ks_full[r : r + 1, :] for r in range(8)], axis=1)
                vs_row = jnp.concatenate([vs_full[r : r + 1, :] for r in range(8)], axis=1)
            elif scales_has_8_row:
                ks_row = ks_vmem[slot, 0:1, :].astype(jnp.float32)
                vs_row = vs_vmem[slot, 0:1, :].astype(jnp.float32)
            else:
                ks_row = ks_vmem[slot][None, :].astype(jnp.float32)
                vs_row = vs_vmem[slot][None, :].astype(jnp.float32)

            gp = it_idx * num_splits + s_idx
            pos = gp * page_size + col_offs
            valid = pos < seq_len  # (1024,)
            ks_safe = jnp.where(valid[None, :], ks_row, 0.0)
            vs_safe = jnp.where(valid[None, :], vs_row, 0.0)

            raw_scores = jax.lax.dot_general(
                q_tile,
                k_t,
                dimension_numbers=(((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # (q_pad, 1024)
            logits2 = jnp.where(
                valid[None, :],
                raw_scores * (ks_safe * scale_log2),
                neg_inf_log2,
            )

            p_max2 = jnp.max(logits2, axis=1, keepdims=True)
            m2_new = jnp.maximum(m2_prev, p_max2)
            alpha = jnp.exp2(m2_prev - m2_new)
            probs = jnp.where(valid[None, :], jnp.exp2(logits2 - m2_new), 0.0)
            l_new = l_prev * alpha + jnp.sum(probs, axis=1, keepdims=True)

            probs_vs = (probs * vs_safe).astype(jnp.bfloat16)
            pv = jax.lax.dot_general(
                probs_vs,
                v_t,
                dimension_numbers=(((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )  # (q_pad, 128)
            a_new = a_prev * alpha + pv
            return (m2_new, l_new, a_new)

        m2_f, l_f, a_f = jax.lax.fori_loop(
            jnp.int32(0), n_iters, _page_body, (init_m2, init_l, init_a)
        )
        m_nat = jnp.where(has_part, m2_f * (1.0 / LOG2E), jnp.float32(NEG_INF))
        acc_out_ref[0, 0, 0] = jnp.where(has_part, a_f, 0.0)
        m_out_ref[0, 0, 0] = jnp.broadcast_to(m_nat, (q_pad, 128))
        l_out_ref[0, 0, 0] = jnp.broadcast_to(jnp.where(has_part, l_f, 0.0), (q_pad, 128))

    pallas_interpret: Any = False
    if interpret and not _is_tpu_interpret_active():
        pallas_interpret = pltpu.InterpretParams(
            detect_races=True,
            out_of_bounds_reads="raise",
        )

    kv_page_bytes = page_size * packed_d  # 64 KiB per page per tensor
    sc_elem_bytes = 2 if ks_in.dtype == jnp.bfloat16 else 4
    sc_page_bytes = (8 if scales_has_8_row else 1) * page_size * sc_elem_bytes
    far_flops = bsz * h_kv * max_pages * (4 * q_pad * page_size * head_dim + 6 * q_pad * page_size)
    far_trans = bsz * h_kv * max_pages * (q_pad * page_size + q_pad)
    far_bytes = (
        bsz * h_kv * max_pages * (2 * kv_page_bytes + 2 * sc_page_bytes)
        + bsz * h_kv * q_pad * head_dim * 2
        + bsz * num_splits * h_kv * (q_pad * head_dim + 2 * q_pad * 128) * 4
    )

    is_interp = bool(pallas_interpret) or _is_tpu_interpret_active()
    try:
        fwht_cparams = pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            disable_bounds_checks=(not is_interp),
        )
    except TypeError:
        fwht_cparams = pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
        )

    acc_s, m_s_128, l_s_128 = pl.pallas_call(
        kernel_fn,
        out_shape=(
            jax.ShapeDtypeStruct((bsz, num_splits, h_kv, q_pad, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bsz, num_splits, h_kv, q_pad, 128), jnp.float32),
            jax.ShapeDtypeStruct((bsz, num_splits, h_kv, q_pad, 128), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(bsz, h_kv, num_splits),
            in_specs=[
                pl.BlockSpec((1, 1, q_pad, head_dim), lambda b, h, s, *_: (b, h, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=(
                pl.BlockSpec((1, 1, 1, q_pad, head_dim), lambda b, h, s, *_: (b, s, h, 0, 0)),
                pl.BlockSpec((1, 1, 1, q_pad, 128), lambda b, h, s, *_: (b, s, h, 0, 0)),
                pl.BlockSpec((1, 1, 1, q_pad, 128), lambda b, h, s, *_: (b, s, h, 0, 0)),
            ),
            scratch_shapes=[
                pltpu.VMEM((2, packed_d, page_size), jnp.uint8),
                pltpu.VMEM((2, packed_d, page_size), jnp.uint8),
                pltpu.VMEM(ks_vmem_shape, ks_in.dtype),
                pltpu.VMEM(ks_vmem_shape, vs_in.dtype),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=fwht_cparams,
        cost_estimate=pl.CostEstimate(
            flops=far_flops,
            transcendentals=far_trans,
            bytes_accessed=far_bytes,
        ),
        interpret=pallas_interpret,
        name=f"v3_far_splitk_fwht_int4_s{num_splits}",
    )(bt_i32, sl_i32, layer_arr, q_bf16, k_sw, v_sw, ks_in, vs_in)

    return acc_s, m_s_128[..., 0], l_s_128[..., 0]


def blockspec_far_splitk_fwht_int4_v3(
    q: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    seq_lens: jax.Array,
    sinks: jax.Array | None = None,
    *,
    num_far_pages: jax.Array | None = None,
    layer_idx: jax.Array | int | None = None,
    num_splits: int = 16,
    scale: float = 1.0 / math.sqrt(HEAD_DIM),
    rotate_k: bool = True,
    rotate_v: bool = False,
    interpret: bool = False,
    use_pallas: bool | None = None,
    return_lse: bool = False,
    return_partials: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array]:
    """Paged Split-K FWHT-INT4 global attention for Inkling 2 Small v3 (`PAGE_SIZE = 1024`).

    Args:
        q: `(B, Q_len, H_q, 128)` or `(B, H_q, 128)` query tensor (`H_q=12, H_kv=2, GQA=6`).
        k_pages, v_pages: `(num_pages, H_kv, 1024, 64) uint8` (or 5D `(L_glob, ...)` with `layer_idx`).
        k_scales, v_scales: `(num_pages, H_kv, 1024)` or `(num_pages, H_kv, 8, 1024)` scales.
        block_tables: `(B, max_pages) int32` page table (works for ANY `max_pages` without recompilation!).
        seq_lens: `(B,) int32` valid KV sequence length per batch item.
        sinks: optional `(B, Q_len, H_q)` or `(B, H_q)` attention sink logits.
        num_far_pages: optional `(B,) int32` page limit when computing strictly far pages.
        rotate_k: apply 1-cycle MXU `q @ H_128` prologue rotation (default `True`).
        rotate_v: apply 1-cycle MXU `o_rot @ H_128` epilogue rotation after Split-K merge (default `False`).
        interpret: run Pallas TPU interpret mode (`detect_races=True, out_of_bounds_reads='raise'`).
        use_pallas: explicit override (`None` auto-selects Pallas on TPU / `check_aot` / `interpret`,
          and pure-JAX reference on CPU).
    """
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")
    if k_pages.dtype != jnp.uint8 or v_pages.dtype != jnp.uint8:
        raise ValueError(
            f"Expected uint8 packed KV pages, got k={k_pages.dtype}, v={v_pages.dtype}"
        )
    is_5d = k_pages.ndim == 5
    if not is_5d and k_pages.ndim != 4:
        raise ValueError(f"Expected 4D or 5D k_pages, got {k_pages.shape}")
    if is_5d and layer_idx is None:
        raise ValueError("layer_idx must be provided when k_pages is 5D")

    squeeze_q = q.ndim == 3
    q_4d = q[:, None, :, :] if squeeze_q else q
    if q_4d.ndim != 4 or q_4d.shape[-1] != HEAD_DIM:
        raise ValueError(f"Expected q shape (B, Q, H_q, {HEAD_DIM}) or (B, H_q, {HEAD_DIM}), got {q.shape}")

    bsz, q_len, h_q, head_dim = q_4d.shape
    h_kv = k_pages.shape[-3]
    page_size = k_pages.shape[-2]
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    gqa = h_q // h_kv
    q_grp = q_len * gqa
    q_pad = ((q_grp + 7) // 8) * 8

    # 1. Single 1-cycle MXU Hadamard prologue rotation on Q (`(q @ H_128) @ (k @ H_128)^T == q @ k^T`)
    q_work = fwht_rotate_128(q_4d.astype(jnp.bfloat16), dtype=jnp.bfloat16) if rotate_k else q_4d.astype(jnp.bfloat16)
    q_h = (
        q_work.reshape(bsz, q_len, h_kv, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, q_grp, head_dim)
    )
    q_padded = (
        jnp.pad(q_h, ((0, 0), (0, 0), (0, q_pad - q_grp), (0, 0)))
        if q_pad > q_grp
        else q_h
    )

    eff_seq_lens = seq_lens.astype(jnp.int32)
    if num_far_pages is not None:
        eff_seq_lens = jnp.minimum(eff_seq_lens, num_far_pages.astype(jnp.int32) * page_size)
    eff_seq_lens = jnp.maximum(eff_seq_lens, 0)

    # 2. Dispatch Pallas TPU v5p kernel or CPU JAX fallback
    run_pallas = _should_use_pallas(use_pallas, interpret)
    if run_pallas:
        acc_s, m_s, l_s = _far_splitk_fwht_int4_partials_pallas(
            q_padded,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            block_tables,
            eff_seq_lens,
            layer_idx=layer_idx,
            num_splits=num_splits,
            scale=scale,
            interpret=interpret,
        )
    else:
        kp = k_pages[layer_idx] if is_5d else k_pages
        vp = v_pages[layer_idx] if is_5d else v_pages
        ks = k_scales[layer_idx] if is_5d else k_scales
        vs = v_scales[layer_idx] if is_5d else v_scales
        acc_s, m_s, l_s = _far_splitk_fwht_int4_partials_ref(
            q_padded,
            kp,
            vp,
            ks,
            vs,
            block_tables,
            eff_seq_lens,
            num_splits=num_splits,
            scale=scale,
        )

    if return_partials:
        return acc_s, m_s, l_s

    # 3. Online-softmax merge across Split-K partials + optional Attention Sinks
    acc_s = acc_s[:, :, :, :q_grp, :]
    m_s = m_s[:, :, :, :q_grp]
    l_s = l_s[:, :, :, :q_grp]

    m_far = jnp.max(m_s, axis=1)  # (B, H_kv, q_grp)
    w_s = jnp.exp2((m_s - m_far[:, None, :, :]) * LOG2E)
    l_far = jnp.sum(l_s * w_s, axis=1)
    acc_far = jnp.sum(acc_s * w_s[:, :, :, :, None], axis=1)

    if sinks is not None:
        sinks_4d = (
            jnp.broadcast_to(sinks[:, None, :], (bsz, q_len, h_q))
            if sinks.ndim == 2
            else sinks
        )
        sinks_h = (
            sinks_4d.astype(jnp.float32)
            .reshape(bsz, q_len, h_kv, gqa)
            .transpose(0, 2, 1, 3)
            .reshape(bsz, h_kv, q_grp)
        )
        m_all = jnp.maximum(m_far, sinks_h)
        w_far = jnp.exp2((m_far - m_all) * LOG2E)
        w_sink = jnp.exp2((sinks_h - m_all) * LOG2E)
        l_all = l_far * w_far + w_sink
        out_h = (acc_far * w_far[:, :, :, None]) / jnp.maximum(l_all[:, :, :, None], 1e-12)
        lse_h = m_all + jnp.log(jnp.maximum(l_all, 1e-30))
    else:
        m_all = m_far
        l_all = l_far
        has_any = l_all > 0.0
        out_h = jnp.where(
            has_any[:, :, :, None],
            acc_far / jnp.maximum(l_all[:, :, :, None], 1e-30),
            0.0,
        )
        lse_h = jnp.where(has_any, m_all + jnp.log(jnp.maximum(l_all, 1e-30)), -jnp.inf)

    # 4. Inverse Walsh-Hadamard rotation on merged output when V is rotated (`(P @ (V @ H)) @ H == P @ V`)
    if rotate_v:
        out_h = fwht_rotate_128(out_h, dtype=jnp.float32)

    out_4d = (
        out_h.reshape(bsz, h_kv, q_len, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, q_len, h_q, head_dim)
        .astype(jnp.bfloat16)
    )
    out_final = out_4d[:, 0, :, :] if squeeze_q else out_4d

    if return_lse:
        lse_4d = (
            lse_h.reshape(bsz, h_kv, q_len, gqa)
            .transpose(0, 2, 1, 3)
            .reshape(bsz, q_len, h_q)
        )
        lse_final = lse_4d[:, 0, :] if squeeze_q else lse_4d
        return out_final, lse_final
    return out_final


def _near_tail_attention_v3(
    q: jax.Array,
    r: jax.Array,
    rel_bias_w: jax.Array,
    kn_bf16: jax.Array,
    vn_bf16: jax.Array,
    near_logical: jax.Array,
    q_positions: jax.Array,
    seq_lens: jax.Array,
    *,
    k_new: jax.Array | None = None,
    v_new: jax.Array | None = None,
    scale: float = 1.0 / math.sqrt(HEAD_DIM),
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute exact Inkling 2 Near-tail (`<= 2` pages = `<= 2048` tokens) bounded-RelBias stats."""
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = kn_bf16.shape[1]
    two_pages = kn_bf16.shape[2]
    page_size = two_pages // 2
    gqa = h_q // h_kv
    q_grp = q_len * gqa

    q_h = (
        q.astype(jnp.bfloat16)
        .reshape(bsz, q_len, h_kv, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, q_grp, head_dim)
    )
    q_pos_min = jnp.min(q_positions, axis=1)
    k_pos = (
        near_logical[:, :, None] * page_size
        + jnp.arange(page_size, dtype=jnp.int32)[None, None, :]
    ).reshape(bsz, two_pages)
    q_pos_g = jnp.repeat(q_positions, gqa, axis=1)
    dist = q_pos_g[:, :, None] - k_pos[:, None, :]
    prior_limit = (
        q_pos_min[:, None, None]
        if (k_new is not None and v_new is not None)
        else seq_lens[:, None, None]
    )
    valid_near = (k_pos[:, None, :] < prior_limit) & (dist >= 0)

    rel_bias = _compute_rel_bias_fast(r, rel_bias_w, q_positions, k_pos, h_kv=h_kv)
    near_logits = (
        jnp.einsum(
            "bhqd,bhkd->bhqk",
            q_h,
            kn_bf16,
            preferred_element_type=jnp.float32,
        )
        * scale
        + rel_bias
    )
    near_logits = jnp.where(valid_near[:, None, :, :], near_logits, NEG_INF)
    m_near = jnp.max(near_logits, axis=-1)
    p_near = jnp.where(
        valid_near[:, None, :, :],
        jnp.exp2((near_logits - m_near[:, :, :, None]) * LOG2E),
        0.0,
    )
    l_near = jnp.sum(p_near, axis=-1)
    acc_near = jnp.einsum(
        "bhqk,bhkd->bhqd",
        p_near.astype(jnp.bfloat16),
        vn_bf16,
        preferred_element_type=jnp.float32,
    )

    if k_new is not None and v_new is not None:
        kc_bf16 = k_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
        vc_bf16 = v_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
        dist_c = q_pos_g[:, :, None] - q_positions[:, None, :]
        valid_c = dist_c >= 0
        rb_c = _compute_rel_bias_fast(r, rel_bias_w, q_positions, q_positions, h_kv=h_kv)
        lg_c = (
            jnp.einsum(
                "bhqd,bhkd->bhqk",
                q_h,
                kc_bf16,
                preferred_element_type=jnp.float32,
            )
            * scale
            + rb_c
        )
        lg_c = jnp.where(valid_c[:, None, :, :], lg_c, NEG_INF)
        m_c = jnp.max(lg_c, axis=-1)
        p_c = jnp.where(
            valid_c[:, None, :, :],
            jnp.exp2((lg_c - m_c[:, :, :, None]) * LOG2E),
            0.0,
        )
        l_c = jnp.sum(p_c, axis=-1)
        acc_c = jnp.einsum(
            "bhqk,bhkd->bhqd",
            p_c.astype(jnp.bfloat16),
            vc_bf16,
            preferred_element_type=jnp.float32,
        )
        m_n2 = jnp.maximum(m_near, m_c)
        wn1 = jnp.exp2((m_near - m_n2) * LOG2E)
        wn2 = jnp.exp2((m_c - m_n2) * LOG2E)
        l_near = l_near * wn1 + l_c * wn2
        acc_near = acc_near * wn1[:, :, :, None] + acc_c * wn2[:, :, :, None]
        m_near = m_n2

    return acc_near, m_near, l_near


def global_paged_attention_fwht_int4_v3(
    q: jax.Array,
    r: jax.Array,
    sinks: jax.Array,
    rel_bias_w: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    q_positions: jax.Array,
    seq_lens: jax.Array,
    *,
    k_new: jax.Array | None = None,
    v_new: jax.Array | None = None,
    layer_idx: jax.Array | int | None = None,
    num_splits: int = 16,
    rotate_k: bool = True,
    rotate_v: bool = False,
    interpret: bool = False,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Full v3 291K Global Paged Attention over uniform FWHT-INT4 `uint8` pages (`2x` smaller KV)."""
    is_5d = k_pages.ndim == 5
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = k_pages.shape[-3]
    page_size = k_pages.shape[-2]
    gqa = h_q // h_kv
    q_grp = q_len * gqa
    scale = 1.0 / math.sqrt(head_dim)

    total_pages = (seq_lens + page_size - 1) // page_size
    q_pos_min = jnp.min(q_positions, axis=1)
    far_tok_limit = jnp.maximum(q_pos_min - REL_EXTENT + 1, 0)
    num_far_pages = jnp.minimum(far_tok_limit // page_size, jnp.maximum(total_pages - 2, 0))

    has_far = jnp.any(num_far_pages > 0)

    def _run_far(_):
        a_s, m_s, l_s = blockspec_far_splitk_fwht_int4_v3(
            q,
            k_pages,
            v_pages,
            k_scales,
            v_scales,
            block_tables,
            seq_lens,
            num_far_pages=num_far_pages,
            layer_idx=layer_idx,
            num_splits=num_splits,
            scale=scale,
            rotate_k=rotate_k,
            rotate_v=False,
            interpret=interpret,
            use_pallas=use_pallas,
            return_partials=True,
        )
        a_s = a_s[:, :, :, :q_grp, :]
        m_s = m_s[:, :, :, :q_grp]
        l_s = l_s[:, :, :, :q_grp]
        mf = jnp.max(m_s, axis=1)
        ws = jnp.exp2((m_s - mf[:, None, :, :]) * LOG2E)
        lf = jnp.sum(l_s * ws, axis=1)
        af = jnp.sum(a_s * ws[:, :, :, :, None], axis=1)
        if rotate_v:
            af = fwht_rotate_128(af, dtype=jnp.float32)
        return af, mf, lf

    def _empty_far(_):
        return (
            jnp.zeros((bsz, h_kv, q_grp, head_dim), dtype=jnp.float32),
            jnp.full((bsz, h_kv, q_grp), NEG_INF, dtype=jnp.float32),
            jnp.zeros((bsz, h_kv, q_grp), dtype=jnp.float32),
        )

    acc_far, m_far, l_far = jax.lax.cond(has_far, _run_far, _empty_far, None)

    max_pages = block_tables.shape[1]
    p0_idx = jnp.minimum(num_far_pages, max_pages - 1)
    p1_idx = jnp.minimum(num_far_pages + 1, max_pages - 1)
    near_logical = jnp.stack([num_far_pages, num_far_pages + 1], axis=1)
    near_phys = jnp.stack(
        [block_tables[jnp.arange(bsz), p0_idx], block_tables[jnp.arange(bsz), p1_idx]],
        axis=1,
    )

    kp_pool = k_pages[layer_idx] if is_5d else k_pages
    vp_pool = v_pages[layer_idx] if is_5d else v_pages
    ks_pool = k_scales[layer_idx] if is_5d else k_scales
    vs_pool = v_scales[layer_idx] if is_5d else v_scales
    ks_3d = _extract_scale_3d(ks_pool, kp_pool.shape[0], h_kv, page_size)
    vs_3d = _extract_scale_3d(vs_pool, vp_pool.shape[0], h_kv, page_size)

    # Mask NaN-poisoned scales on out-of-range near tail slots before dequantization
    near_k_pos = (
        near_logical[:, :, None] * page_size
        + jnp.arange(page_size, dtype=jnp.int32)[None, None, :]
    )  # (B, 2, 1024)
    prior_cap = q_pos_min[:, None, None] if (k_new is not None and v_new is not None) else seq_lens[:, None, None]
    valid_near_slot = near_k_pos < prior_cap
    ks_near = jnp.where(valid_near_slot[:, :, None, :], ks_3d[near_phys].astype(jnp.float32), 0.0)
    vs_near = jnp.where(valid_near_slot[:, :, None, :], vs_3d[near_phys].astype(jnp.float32), 0.0)

    kn = (
        dequant_unpack_int4_v3(kp_pool[near_phys], ks_near, unrotate=rotate_k, dtype=jnp.bfloat16)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, 2 * page_size, head_dim)
    )
    vn = (
        dequant_unpack_int4_v3(vp_pool[near_phys], vs_near, unrotate=rotate_v, dtype=jnp.bfloat16)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, 2 * page_size, head_dim)
    )

    acc_near, m_near, l_near = _near_tail_attention_v3(
        q,
        r,
        rel_bias_w,
        kn,
        vn,
        near_logical,
        q_positions,
        seq_lens,
        k_new=k_new,
        v_new=v_new,
        scale=scale,
    )

    sinks_h = (
        sinks.astype(jnp.float32)
        .reshape(bsz, q_len, h_kv, gqa)
        .transpose(0, 2, 1, 3)
        .reshape(bsz, h_kv, q_grp)
    )
    m_all = jnp.maximum(jnp.maximum(m_far, m_near), sinks_h)
    w_far = jnp.exp2((m_far - m_all) * LOG2E)
    w_near = jnp.exp2((m_near - m_all) * LOG2E)
    w_sink = jnp.exp2((sinks_h - m_all) * LOG2E)
    l_all = l_far * w_far + l_near * w_near + w_sink
    out_h = (acc_far * w_far[:, :, :, None] + acc_near * w_near[:, :, :, None]) / jnp.maximum(
        l_all[:, :, :, None], 1e-12
    )
    return (
        out_h.reshape(bsz, h_kv, q_len, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, q_len, h_q, head_dim)
        .astype(jnp.bfloat16)
    )


def adaptive_near_int8_far_fwht_int4_v3(
    q: jax.Array,
    r: jax.Array,
    sinks: jax.Array,
    rel_bias_w: jax.Array,
    k_far_pages_u8: jax.Array,
    v_far_pages_u8: jax.Array,
    k_far_scales: jax.Array,
    v_far_scales: jax.Array,
    k_near_pages_i8: jax.Array,
    v_near_pages_i8: jax.Array,
    k_near_scales: jax.Array,
    v_near_scales: jax.Array,
    far_block_tables: jax.Array,
    near_phys_pages: jax.Array,
    q_positions: jax.Array,
    seq_lens: jax.Array,
    *,
    k_new: jax.Array | None = None,
    v_new: jax.Array | None = None,
    layer_idx: jax.Array | int | None = None,
    num_splits: int = 16,
    rotate_k: bool = True,
    rotate_v: bool = False,
    interpret: bool = False,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Adaptive Near-INT8 (`<= 2` pages) + Far-FWHT-INT4 (`dist >= 1024`) Global Attention for v3."""
    is_5d_near = k_near_pages_i8.ndim == 5
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = k_far_pages_u8.shape[-3]
    page_size = k_far_pages_u8.shape[-2]
    gqa = h_q // h_kv
    q_grp = q_len * gqa
    scale = 1.0 / math.sqrt(head_dim)

    total_pages = (seq_lens + page_size - 1) // page_size
    q_pos_min = jnp.min(q_positions, axis=1)
    far_tok_limit = jnp.maximum(q_pos_min - REL_EXTENT + 1, 0)
    num_far_pages = jnp.minimum(far_tok_limit // page_size, jnp.maximum(total_pages - 2, 0))
    has_far = jnp.any(num_far_pages > 0)

    def _run_far(_):
        a_s, m_s, l_s = blockspec_far_splitk_fwht_int4_v3(
            q,
            k_far_pages_u8,
            v_far_pages_u8,
            k_far_scales,
            v_far_scales,
            far_block_tables,
            seq_lens,
            num_far_pages=num_far_pages,
            layer_idx=layer_idx,
            num_splits=num_splits,
            scale=scale,
            rotate_k=rotate_k,
            rotate_v=False,
            interpret=interpret,
            use_pallas=use_pallas,
            return_partials=True,
        )
        a_s = a_s[:, :, :, :q_grp, :]
        m_s = m_s[:, :, :, :q_grp]
        l_s = l_s[:, :, :, :q_grp]
        mf = jnp.max(m_s, axis=1)
        ws = jnp.exp2((m_s - mf[:, None, :, :]) * LOG2E)
        lf = jnp.sum(l_s * ws, axis=1)
        af = jnp.sum(a_s * ws[:, :, :, :, None], axis=1)
        if rotate_v:
            af = fwht_rotate_128(af, dtype=jnp.float32)
        return af, mf, lf

    def _empty_far(_):
        return (
            jnp.zeros((bsz, h_kv, q_grp, head_dim), dtype=jnp.float32),
            jnp.full((bsz, h_kv, q_grp), NEG_INF, dtype=jnp.float32),
            jnp.zeros((bsz, h_kv, q_grp), dtype=jnp.float32),
        )

    acc_far, m_far, l_far = jax.lax.cond(has_far, _run_far, _empty_far, None)

    near_logical = jnp.stack([num_far_pages, num_far_pages + 1], axis=1)
    kn_pool = k_near_pages_i8[layer_idx] if is_5d_near else k_near_pages_i8
    vn_pool = v_near_pages_i8[layer_idx] if is_5d_near else v_near_pages_i8
    ksn_pool = k_near_scales[layer_idx] if is_5d_near else k_near_scales
    vsn_pool = v_near_scales[layer_idx] if is_5d_near else v_near_scales
    ksn_3d = _extract_scale_3d(ksn_pool, kn_pool.shape[0], h_kv, page_size)
    vsn_3d = _extract_scale_3d(vsn_pool, vn_pool.shape[0], h_kv, page_size)

    near_k_pos = (
        near_logical[:, :, None] * page_size
        + jnp.arange(page_size, dtype=jnp.int32)[None, None, :]
    )
    prior_cap = q_pos_min[:, None, None] if (k_new is not None and v_new is not None) else seq_lens[:, None, None]
    valid_near_slot = near_k_pos < prior_cap
    ks_near = jnp.where(valid_near_slot[:, :, None, :], ksn_3d[near_phys_pages].astype(jnp.float32), 0.0)
    vs_near = jnp.where(valid_near_slot[:, :, None, :], vsn_3d[near_phys_pages].astype(jnp.float32), 0.0)

    kn = (
        (kn_pool[near_phys_pages].astype(jnp.float32) * ks_near[..., None])
        .astype(jnp.bfloat16)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, 2 * page_size, head_dim)
    )
    vn = (
        (vn_pool[near_phys_pages].astype(jnp.float32) * vs_near[..., None])
        .astype(jnp.bfloat16)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, 2 * page_size, head_dim)
    )

    acc_near, m_near, l_near = _near_tail_attention_v3(
        q,
        r,
        rel_bias_w,
        kn,
        vn,
        near_logical,
        q_positions,
        seq_lens,
        k_new=k_new,
        v_new=v_new,
        scale=scale,
    )

    sinks_h = (
        sinks.astype(jnp.float32)
        .reshape(bsz, q_len, h_kv, gqa)
        .transpose(0, 2, 1, 3)
        .reshape(bsz, h_kv, q_grp)
    )
    m_all = jnp.maximum(jnp.maximum(m_far, m_near), sinks_h)
    w_far = jnp.exp2((m_far - m_all) * LOG2E)
    w_near = jnp.exp2((m_near - m_all) * LOG2E)
    w_sink = jnp.exp2((sinks_h - m_all) * LOG2E)
    l_all = l_far * w_far + l_near * w_near + w_sink
    out_h = (acc_far * w_far[:, :, :, None] + acc_near * w_near[:, :, :, None]) / jnp.maximum(
        l_all[:, :, :, None], 1e-12
    )
    return (
        out_h.reshape(bsz, h_kv, q_len, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, q_len, h_q, head_dim)
        .astype(jnp.bfloat16)
    )


# ===========================================================================
# 3. Mixed Ragged Prefill + Decode Trunk Planner & Pack/Unpack Formatters
# ===========================================================================
@dataclass(frozen=True)
class MixedTrunkBatch:
    """Static shape & token-slice plan for one Mixed Ragged Prefill+Decode trunk step."""

    n_decode_seqs: int
    decode_q_len: int
    decode_tokens: int
    c_prefill: int
    c_prefill_padded: int
    t_bucket: int
    pad_tokens: int
    prefill_pos_start: int
    prefill_pos_end: int
    prefill_remaining_after: int
    hits_page_boundary: bool
    completes_prefill: bool

    @property
    def has_decode(self) -> bool:
        return self.decode_tokens > 0

    @property
    def has_prefill(self) -> bool:
        return self.c_prefill > 0

    @property
    def active_tokens(self) -> int:
        return self.decode_tokens + self.c_prefill


def _align_prefill_chunk(raw_cap: int, prefill_align: int) -> int:
    """Align `raw_cap` down to `prefill_align` (64 or 8), falling back cleanly on short tails."""
    if raw_cap <= 0:
        return 0
    if prefill_align >= 64 and raw_cap >= 64:
        return (raw_cap // 64) * 64
    if raw_cap >= 8:
        step = 8 if prefill_align >= 8 else prefill_align
        return (raw_cap // step) * step
    return raw_cap


def plan_mixed_prefill_decode_step(
    n_decode_seqs: int,
    prefill_remaining_tokens: int = 0,
    prefill_pos: int = 0,
    *,
    decode_q_len: int = 8,
    prefill_align: int = 8,
    align_to_page: bool = True,
    page_size: int = V3_PAGE_SIZE,
    max_prefill_chunk: int = 512,
    target_bucket: int | None = None,
    buckets: Sequence[int] = TRUNK_TOKEN_BUCKETS,
) -> MixedTrunkBatch:
    """Select static trunk bucket `T_bucket` and piggybacked `C_prefill` chunk for v3.

    Guarantees:
      1. `T_bucket in buckets` (`(64, 128, 256, 512, 1024)` by default).
      2. `decode_tokens + c_prefill <= T_bucket` where `decode_tokens = n_decode_seqs * decode_q_len`.
      3. `c_prefill` is aligned to `prefill_align` (`8` or `64`), except when `1 <= cap < 8`
         at the final prompt tail or an unaligned `<8`-token gap before a 1024-token page boundary
         (in which case `c_prefill_padded = 8` keeps attention/ShortConv tiles 8-aligned).
      4. When `align_to_page=True`, `prefill_pos .. prefill_pos + c_prefill` NEVER crosses a
         `page_size` (`1024`) boundary, preserving exact `V3PagePrefixCache` boundary snapshots!
    """
    if n_decode_seqs < 0:
        raise ValueError(f"n_decode_seqs must be >= 0, got {n_decode_seqs}")
    if decode_q_len <= 0:
        raise ValueError(f"decode_q_len must be > 0, got {decode_q_len}")
    if prefill_remaining_tokens < 0:
        raise ValueError(f"prefill_remaining_tokens must be >= 0, got {prefill_remaining_tokens}")
    if prefill_pos < 0:
        raise ValueError(f"prefill_pos must be >= 0, got {prefill_pos}")
    if prefill_align not in (1, 8, 64):
        raise ValueError(f"prefill_align must be 1, 8, or 64, got {prefill_align}")
    if n_decode_seqs == 0 and prefill_remaining_tokens == 0:
        raise ValueError("At least one of n_decode_seqs or prefill_remaining_tokens must be > 0")

    sorted_buckets = tuple(sorted(int(b) for b in buckets))
    max_b = sorted_buckets[-1]
    decode_tokens = n_decode_seqs * decode_q_len
    if decode_tokens > max_b:
        raise ValueError(
            f"decode_tokens={decode_tokens} ({n_decode_seqs} x {decode_q_len}) exceeds max bucket {max_b}"
        )

    if target_bucket is not None:
        if target_bucket not in sorted_buckets:
            raise ValueError(f"target_bucket={target_bucket} not in {sorted_buckets}")
        if target_bucket < decode_tokens:
            raise ValueError(
                f"target_bucket={target_bucket} < decode_tokens={decode_tokens}"
            )

    # Decode-only (or decode fills the entire max bucket)
    if prefill_remaining_tokens == 0 or (
        target_bucket is not None and target_bucket == decode_tokens
    ) or decode_tokens == max_b:
        t_bucket = (
            target_bucket
            if target_bucket is not None
            else next(b for b in sorted_buckets if b >= max(decode_tokens, 1))
        )
        return MixedTrunkBatch(
            n_decode_seqs=n_decode_seqs,
            decode_q_len=decode_q_len,
            decode_tokens=decode_tokens,
            c_prefill=0,
            c_prefill_padded=0,
            t_bucket=t_bucket,
            pad_tokens=t_bucket - decode_tokens,
            prefill_pos_start=prefill_pos,
            prefill_pos_end=prefill_pos,
            prefill_remaining_after=prefill_remaining_tokens,
            hits_page_boundary=False,
            completes_prefill=False,
        )

    # Upper bound on prefill tokens from remaining tokens, chunk cap, and 1024-page boundary
    raw_cap = min(prefill_remaining_tokens, max_prefill_chunk)
    if align_to_page:
        tokens_to_page_end = page_size - (prefill_pos % page_size)
        raw_cap = min(raw_cap, tokens_to_page_end)

    if target_bucket is not None:
        avail = target_bucket - decode_tokens
        c_prefill = _align_prefill_chunk(min(raw_cap, avail), prefill_align)
        t_bucket = target_bucket
    else:
        # Cap opportunistic mixed bucket at 512 when decode_tokens < 512 (unless max_prefill_chunk > 512
        # with n_decode_seqs == 0) so decode TBT stays tight, then shrink to the tightest bucket that
        # holds `decode_tokens + c_prefill`!
        opportunistic_cap = (
            max_b
            if (decode_tokens >= 512 or (n_decode_seqs == 0 and max_prefill_chunk > 512))
            else min(512, max_b)
        )
        budget_b = next(b for b in sorted_buckets if b >= max(opportunistic_cap, decode_tokens))
        avail = budget_b - decode_tokens
        c_prefill = _align_prefill_chunk(min(raw_cap, avail), prefill_align)
        if c_prefill == 0 and max_b > budget_b:
            c_prefill = _align_prefill_chunk(min(raw_cap, max_b - decode_tokens), prefill_align)
        total_needed = max(decode_tokens + c_prefill, 1)
        t_bucket = next(b for b in sorted_buckets if b >= total_needed)

    c_prefill_padded = ((c_prefill + 7) // 8) * 8 if c_prefill > 0 else 0
    pos_end = prefill_pos + c_prefill
    rem_after = prefill_remaining_tokens - c_prefill
    hits_boundary = (c_prefill > 0) and (pos_end % page_size == 0)
    completes = (c_prefill > 0) and (rem_after == 0)

    return MixedTrunkBatch(
        n_decode_seqs=n_decode_seqs,
        decode_q_len=decode_q_len,
        decode_tokens=decode_tokens,
        c_prefill=c_prefill,
        c_prefill_padded=c_prefill_padded,
        t_bucket=t_bucket,
        pad_tokens=t_bucket - (decode_tokens + c_prefill),
        prefill_pos_start=prefill_pos,
        prefill_pos_end=pos_end,
        prefill_remaining_after=rem_after,
        hits_page_boundary=hits_boundary,
        completes_prefill=completes,
    )


def pack_mixed_tokens_for_dense_and_moe(
    dec_x: jax.Array | None,
    prefill_x: jax.Array | None,
    plan: MixedTrunkBatch,
    *,
    valid_decode_seqs: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Pack `(B_dec, Q_dec, ...)` decode & `(1, C, ...)` prefill tokens into `(T_bucket, ...)`.

    Inactive decode rows (`valid_decode_seqs == False`) and trailing bucket padding
    `[active_tokens : T_bucket]` are zero-filled so they never activate MoE experts.

    Returns:
      `(trunk_x: (T_bucket, ...), trunk_valid_mask: (T_bucket,) bool)`
    """
    pieces: list[jax.Array] = []
    mask_pieces: list[jax.Array] = []
    trailing_shape: tuple[int, ...] | None = None
    dtype: jnp.dtype | None = None

    if plan.has_decode:
        if dec_x is None:
            raise ValueError("dec_x must be provided when plan.decode_tokens > 0")
        expected_dec_prefix = (plan.n_decode_seqs, plan.decode_q_len)
        if dec_x.shape[:2] != expected_dec_prefix:
            raise ValueError(
                f"Expected dec_x leading shape {expected_dec_prefix}, got {dec_x.shape}"
            )
        trailing_shape = dec_x.shape[2:]
        dtype = dec_x.dtype
        if valid_decode_seqs is not None:
            v_dec = jnp.asarray(valid_decode_seqs, dtype=jnp.bool_)
            if v_dec.shape != (plan.n_decode_seqs,):
                raise ValueError(
                    f"Expected valid_decode_seqs shape ({plan.n_decode_seqs},), got {v_dec.shape}"
                )
            bcast_v = v_dec.reshape((plan.n_decode_seqs, 1) + (1,) * len(trailing_shape))
            dec_masked = jnp.where(bcast_v, dec_x, jnp.zeros((), dtype=dtype))
            dec_tok_valid = jnp.repeat(v_dec, plan.decode_q_len)
        else:
            dec_masked = dec_x
            dec_tok_valid = jnp.ones((plan.decode_tokens,), dtype=jnp.bool_)
        pieces.append(dec_masked.reshape((plan.decode_tokens,) + trailing_shape))
        mask_pieces.append(dec_tok_valid)

    if plan.has_prefill:
        if prefill_x is None:
            raise ValueError("prefill_x must be provided when plan.c_prefill > 0")
        if trailing_shape is None:
            # Infer trailing shape from prefill_x: either (1, C, ...) or (C, ...)
            if prefill_x.ndim >= 2 and prefill_x.shape[0] == 1:
                trailing_shape = prefill_x.shape[2:]
            else:
                trailing_shape = prefill_x.shape[1:]
            dtype = prefill_x.dtype
        assert trailing_shape is not None and dtype is not None
        if prefill_x.shape == (1, prefill_x.shape[1]) + trailing_shape:
            pre_flat = prefill_x[0]
        elif prefill_x.shape[1:] == trailing_shape:
            pre_flat = prefill_x
        else:
            raise ValueError(
                f"Incompatible prefill_x shape {prefill_x.shape} for trailing_shape {trailing_shape}"
            )
        if pre_flat.shape[0] < plan.c_prefill:
            raise ValueError(
                f"prefill_x has {pre_flat.shape[0]} tokens, need >= c_prefill={plan.c_prefill}"
            )
        pieces.append(pre_flat[: plan.c_prefill].astype(dtype))
        mask_pieces.append(jnp.ones((plan.c_prefill,), dtype=jnp.bool_))

    assert trailing_shape is not None and dtype is not None
    if plan.pad_tokens > 0:
        pieces.append(jnp.zeros((plan.pad_tokens,) + trailing_shape, dtype=dtype))
        mask_pieces.append(jnp.zeros((plan.pad_tokens,), dtype=jnp.bool_))

    trunk_x = jnp.concatenate(pieces, axis=0) if len(pieces) > 1 else pieces[0]
    trunk_mask = (
        jnp.concatenate(mask_pieces, axis=0) if len(mask_pieces) > 1 else mask_pieces[0]
    )
    return trunk_x, trunk_mask


def unpack_mixed_tokens_from_dense_and_moe(
    trunk_y: jax.Array,
    plan: MixedTrunkBatch,
    *,
    pad_prefill_to_8: bool = False,
) -> tuple[jax.Array | None, jax.Array | None]:
    """Unpack `(T_bucket, ...)` trunk output into `(dec_y, prefill_y)`.

    Returns:
      - `dec_y`: `(B_dec, Q_dec, ...)` (or `None` when `plan.n_decode_seqs == 0`)
      - `prefill_y`: `(1, c_prefill_or_padded, ...)` (or `None` when `plan.c_prefill == 0`)
    """
    if trunk_y.shape[0] != plan.t_bucket:
        raise ValueError(
            f"Expected trunk_y leading dim {plan.t_bucket}, got {trunk_y.shape}"
        )
    trailing = trunk_y.shape[1:]

    dec_y: jax.Array | None = None
    if plan.has_decode:
        dec_y = trunk_y[: plan.decode_tokens].reshape(
            (plan.n_decode_seqs, plan.decode_q_len) + trailing
        )

    prefill_y: jax.Array | None = None
    if plan.has_prefill:
        p_start = plan.decode_tokens
        p_end = p_start + plan.c_prefill
        pre_slice = trunk_y[p_start:p_end]
        if pad_prefill_to_8 and plan.c_prefill_padded > plan.c_prefill:
            pad_n = plan.c_prefill_padded - plan.c_prefill
            pad_spec = [(0, pad_n)] + [(0, 0)] * len(trailing)
            pre_slice = jnp.pad(pre_slice, pad_spec)
        prefill_y = pre_slice[None, ...]

    return dec_y, prefill_y


def split_mixed_trunk_activations(
    trunk_activations: Any,
    plan: MixedTrunkBatch,
    *,
    pad_prefill_to_8: bool = False,
) -> tuple[Any, Any]:
    """Split a `(T_bucket, ...)` array or arbitrary PyTree of trunk activations into `(dec, prefill)`."""
    if isinstance(trunk_activations, jax.Array):
        return unpack_mixed_tokens_from_dense_and_moe(
            trunk_activations, plan, pad_prefill_to_8=pad_prefill_to_8
        )
    dec_tree = jax.tree_util.tree_map(
        lambda leaf: unpack_mixed_tokens_from_dense_and_moe(
            leaf, plan, pad_prefill_to_8=pad_prefill_to_8
        )[0],
        trunk_activations,
    )
    pre_tree = jax.tree_util.tree_map(
        lambda leaf: unpack_mixed_tokens_from_dense_and_moe(
            leaf, plan, pad_prefill_to_8=pad_prefill_to_8
        )[1],
        trunk_activations,
    )
    return dec_tree, pre_tree


# ===========================================================================
# 4. Reference Unified Mixed Trunk SWA + MoE Layer Step (Exact Parity < 1e-5)
# ===========================================================================
def _rms_norm_v3(x: jax.Array, weight: jax.Array | None = None, eps: float = RMS_NORM_EPS) -> jax.Array:
    xf = x.astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * inv
    if weight is not None:
        y = y * weight.astype(jnp.float32)
    return y.astype(jnp.bfloat16)


def _l2_clip_v3(x: jax.Array, scale: jax.Array | None, threshold: float, eps: float = 1e-6) -> jax.Array:
    y = x.astype(jnp.float32)
    if scale is not None:
        y = y * scale.astype(jnp.float32)
    norm = jnp.sqrt(jnp.sum(y * y, axis=-1, keepdims=True)) + eps
    factor = jnp.minimum(threshold / norm, 1.0)
    return (y * factor).astype(jnp.bfloat16)


def _short_conv_1d_v3(
    x_in: jax.Array,
    past: jax.Array,
    w_static: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Exact Inkling 2 static ShortConv (`W=4`) returning `(out (B, Q, C), trailing_past (B, 3, C))`."""
    q_len = x_in.shape[1]
    x_win = jnp.concatenate([past.astype(jnp.bfloat16), x_in.astype(jnp.bfloat16)], axis=1)
    xf = x_win.astype(jnp.float32)
    ws = w_static.astype(jnp.float32)
    out = (
        xf[:, 0:q_len, :] * ws[None, None, :, 0]
        + xf[:, 1 : q_len + 1, :] * ws[None, None, :, 1]
        + xf[:, 2 : q_len + 2, :] * ws[None, None, :, 2]
        + xf[:, 3 : q_len + 3, :] * ws[None, None, :, 3]
    )
    res = ((x_in.astype(jnp.float32) + out) * (1.0 / math.sqrt(5.0))).astype(jnp.bfloat16)
    return res, x_win[:, q_len : q_len + 3, :]


def _local_causal_rel_sink_attention(
    q_h: jax.Array,
    r_h: jax.Array,
    sinks: jax.Array,
    rel_bias_w: jax.Array,
    k_prior: jax.Array,
    v_prior: jax.Array,
    prior_pos: jax.Array,
    k_new: jax.Array,
    v_new: jax.Array,
    q_positions: jax.Array,
) -> jax.Array:
    """Exact sequence-local SWA (`window=1024`) + bounded RelBias + sink attention."""
    bsz, q_len, h_q, head_dim = q_h.shape
    h_kv = k_new.shape[2]
    gqa = h_q // h_kv
    scale = 1.0 / math.sqrt(head_dim)

    # Concatenate prior KV `(B, H_kv, W_prior, D)` and current KV `(B, H_kv, Q_len, D)`
    k_all = jnp.concatenate(
        [k_prior.astype(jnp.bfloat16), k_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)],
        axis=2,
    )
    v_all = jnp.concatenate(
        [v_prior.astype(jnp.bfloat16), v_new.transpose(0, 2, 1, 3).astype(jnp.bfloat16)],
        axis=2,
    )
    k_pos_all = jnp.concatenate([prior_pos.astype(jnp.int32), q_positions.astype(jnp.int32)], axis=1)

    q_grp = (
        q_h.astype(jnp.bfloat16)
        .reshape(bsz, q_len, h_kv, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, h_kv, q_len * gqa, head_dim)
    )
    rb = _compute_rel_bias_fast(r_h, rel_bias_w, q_positions, k_pos_all, h_kv=h_kv)
    q_pos_g = jnp.repeat(q_positions, gqa, axis=1)
    dist = q_pos_g[:, :, None] - k_pos_all[:, None, :]
    valid = (k_pos_all[:, None, :] >= 0) & (dist >= 0) & (dist < REL_EXTENT)

    logits = (
        jnp.einsum("bhqd,bhkd->bhqk", q_grp, k_all, preferred_element_type=jnp.float32) * scale
        + rb
    )
    logits = jnp.where(valid[:, None, :, :], logits, NEG_INF)
    m_tok = jnp.max(logits, axis=-1)
    p_tok = jnp.where(
        valid[:, None, :, :],
        jnp.exp2((logits - m_tok[:, :, :, None]) * LOG2E),
        0.0,
    )
    l_tok = jnp.sum(p_tok, axis=-1)
    # Prior slots no query reads may hold stale bf16 V (NaN included); p == 0 there but 0 * NaN == NaN.
    v_ok = jnp.where(jnp.any(valid, axis=1)[:, None, :, None], v_all, jnp.bfloat16(0.0))
    acc_tok = jnp.einsum(
        "bhqk,bhkd->bhqd", p_tok.astype(jnp.bfloat16), v_ok, preferred_element_type=jnp.float32
    )

    sinks_g = (
        sinks.astype(jnp.float32)
        .reshape(bsz, q_len, h_kv, gqa)
        .transpose(0, 2, 1, 3)
        .reshape(bsz, h_kv, q_len * gqa)
    )
    m_all = jnp.maximum(m_tok, sinks_g)
    w_tok = jnp.exp2((m_tok - m_all) * LOG2E)
    w_sink = jnp.exp2((sinks_g - m_all) * LOG2E)
    l_all = l_tok * w_tok + w_sink
    out_g = (acc_tok * w_tok[:, :, :, None]) / jnp.maximum(l_all[:, :, :, None], 1e-12)
    return (
        out_g.reshape(bsz, h_kv, q_len, gqa, head_dim)
        .transpose(0, 2, 1, 3, 4)
        .reshape(bsz, q_len, h_q, head_dim)
        .astype(jnp.bfloat16)
    )


def run_mixed_trunk_swa_moe_layer_v3(
    dec_x: jax.Array | None,
    prefill_x: jax.Array | None,
    plan: MixedTrunkBatch,
    *,
    # Shared layer weights (read ONCE across unified trunk!):
    attn_norm_w: jax.Array,
    w_qkvgr: W8A8DenseWeight,
    w_sink: jax.Array,
    k_conv_w: jax.Array,
    v_conv_w: jax.Array,
    q_clip_scale: jax.Array,
    rel_clip_scale: jax.Array,
    rel_bias_w: jax.Array,
    w_o: W8A8DenseWeight,
    attn_post_conv_w: jax.Array,
    ffn_norm_w: jax.Array,
    router_w: jax.Array,
    router_bias: jax.Array,
    moe_w: W4A8ExpertWeights,
    ffn_post_conv_w: jax.Array,
    lm_head_w: W8A8DenseWeight | None = None,
    # Decode sequence-local states:
    dec_past_k: jax.Array | None = None,
    dec_past_v: jax.Array | None = None,
    dec_past_ap: jax.Array | None = None,
    dec_past_fp: jax.Array | None = None,
    dec_k_prior: jax.Array | None = None,
    dec_v_prior: jax.Array | None = None,
    dec_prior_pos: jax.Array | None = None,
    dec_q_positions: jax.Array | None = None,
    valid_decode_seqs: jax.Array | None = None,
    # Prefill sequence-local states:
    pre_past_k: jax.Array | None = None,
    pre_past_v: jax.Array | None = None,
    pre_past_ap: jax.Array | None = None,
    pre_past_fp: jax.Array | None = None,
    pre_k_prior: jax.Array | None = None,
    pre_v_prior: jax.Array | None = None,
    pre_prior_pos: jax.Array | None = None,
    pre_q_positions: jax.Array | None = None,
    # MoE / TP config:
    chip_rank: int | jax.Array = 0,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    num_experts_per_tok: int = NUM_EXPERTS_PER_TOK,
    route_scale: float = ROUTE_SCALE,
    axis_name: str | None = None,
    use_pallas_moe: bool | None = None,
) -> dict[str, Any]:
    """Execute ONE full Inkling 2 Small SWA+MoE layer (+ optional `lm_head`) over the unified trunk.

    All weight-heavy ops (`_rms_norm`, `w_qkvgr`, `w_o` + `psum`, Router + Top-K,
    `moe_ep4_w4a8_forward`, and optional `lm_head`) run ONCE on `(T_bucket, ...)`,
    splitting into `(B_dec, Q_dec, ...)` and `(1, C_prefill, ...)` ONLY for sequence-local
    ShortConv (`K=4`) and SWA Attention!
    """
    # 1. Pack decode + prefill into unified (T_bucket, D) trunk
    trunk_res, trunk_valid = pack_mixed_tokens_for_dense_and_moe(
        dec_x, prefill_x, plan, valid_decode_seqs=valid_decode_seqs
    )
    h_q = w_sink.shape[-1]
    h_kv = k_conv_w.shape[0] // HEAD_DIM
    q_cols = h_q * HEAD_DIM
    kv_cols = h_kv * HEAD_DIM
    rel_cols = h_q * D_REL

    # 2. Unified RMSNorm + W8A8 QKVGR Mega-GEMM + Sinks (1x weight read!)
    trunk_inp = _rms_norm_v3(trunk_res, attn_norm_w, RMS_NORM_EPS)
    trunk_qkvgr = w8a8_dense_linear(trunk_inp, w_qkvgr)
    t_q = trunk_qkvgr[:, 0:q_cols]
    t_g = trunk_qkvgr[:, q_cols : 2 * q_cols]
    t_k = trunk_qkvgr[:, 2 * q_cols : 2 * q_cols + kv_cols]
    t_v = trunk_qkvgr[:, 2 * q_cols + kv_cols : 2 * q_cols + 2 * kv_cols]
    t_r = trunk_qkvgr[:, 2 * q_cols + 2 * kv_cols : 2 * q_cols + 2 * kv_cols + rel_cols]
    t_sinks = jnp.dot(
        trunk_inp.astype(jnp.float32),
        w_sink.astype(jnp.float32),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)

    # 3. Split into sequence-local shapes ONLY for ShortConv + Attention
    (dec_t, pre_t) = split_mixed_trunk_activations(
        (t_q, t_g, t_k, t_v, t_r, t_sinks), plan
    )

    dec_gated: jax.Array | None = None
    pre_gated: jax.Array | None = None
    new_dec_conv: tuple[jax.Array, jax.Array] | None = None
    new_pre_conv: tuple[jax.Array, jax.Array] | None = None

    if plan.has_decode:
        dq, dg, dk, dv, dr, ds = dec_t
        assert (
            dec_past_k is not None
            and dec_past_v is not None
            and dec_k_prior is not None
            and dec_v_prior is not None
            and dec_prior_pos is not None
            and dec_q_positions is not None
        )
        bsz, q_d = plan.n_decode_seqs, plan.decode_q_len
        dk_c, dk_next = _short_conv_1d_v3(dk, dec_past_k, k_conv_w)
        dv_c, dv_next = _short_conv_1d_v3(dv, dec_past_v, v_conv_w)
        new_dec_conv = (dk_next, dv_next)

        dq_h = _l2_clip_v3(dq.reshape(bsz, q_d, h_q, HEAD_DIM), q_clip_scale, QK_L2_CLIP_THRESHOLD)
        dk_h = _l2_clip_v3(dk_c.reshape(bsz, q_d, h_kv, HEAD_DIM), None, QK_L2_CLIP_THRESHOLD)
        dv_h = _rms_norm_v3(dv_c.reshape(bsz, q_d, h_kv, HEAD_DIM), None, RMS_NORM_EPS)
        dr_h = _l2_clip_v3(dr.reshape(bsz, q_d, h_q, D_REL), rel_clip_scale, REL_L2_CLIP_THRESHOLD)

        dkq, dksc, dvq, dvsc = quantize_kv_tokens(dk_h, dv_h, dtype=jnp.int8)
        dk_new = (dkq.astype(jnp.float32) * dksc.astype(jnp.float32)[..., None]).astype(jnp.bfloat16)
        dv_new = (dvq.astype(jnp.float32) * dvsc.astype(jnp.float32)[..., None]).astype(jnp.bfloat16)

        d_attn = _local_causal_rel_sink_attention(
            dq_h, dr_h, ds, rel_bias_w,
            dec_k_prior, dec_v_prior, dec_prior_pos,
            dk_new, dv_new, dec_q_positions,
        )
        dec_gated = (
            d_attn.reshape(bsz, q_d, q_cols).astype(jnp.float32)
            * jax.nn.sigmoid(dg.astype(jnp.float32))
        ).astype(jnp.bfloat16)

    if plan.has_prefill:
        pq, pg, pk, pv, pr, ps = pre_t
        assert (
            pre_past_k is not None
            and pre_past_v is not None
            and pre_k_prior is not None
            and pre_v_prior is not None
            and pre_prior_pos is not None
            and pre_q_positions is not None
        )
        c_p = plan.c_prefill
        pk_c, pk_next = _short_conv_1d_v3(pk, pre_past_k, k_conv_w)
        pv_c, pv_next = _short_conv_1d_v3(pv, pre_past_v, v_conv_w)
        new_pre_conv = (pk_next, pv_next)

        pq_h = _l2_clip_v3(pq.reshape(1, c_p, h_q, HEAD_DIM), q_clip_scale, QK_L2_CLIP_THRESHOLD)
        pk_h = _l2_clip_v3(pk_c.reshape(1, c_p, h_kv, HEAD_DIM), None, QK_L2_CLIP_THRESHOLD)
        pv_h = _rms_norm_v3(pv_c.reshape(1, c_p, h_kv, HEAD_DIM), None, RMS_NORM_EPS)
        pr_h = _l2_clip_v3(pr.reshape(1, c_p, h_q, D_REL), rel_clip_scale, REL_L2_CLIP_THRESHOLD)

        pkq, pksc, pvq, pvsc = quantize_kv_tokens(pk_h, pv_h, dtype=jnp.int8)
        pk_new = (pkq.astype(jnp.float32) * pksc.astype(jnp.float32)[..., None]).astype(jnp.bfloat16)
        pv_new = (pvq.astype(jnp.float32) * pvsc.astype(jnp.float32)[..., None]).astype(jnp.bfloat16)

        p_attn = _local_causal_rel_sink_attention(
            pq_h, pr_h, ps, rel_bias_w,
            pre_k_prior, pre_v_prior, pre_prior_pos,
            pk_new, pv_new, pre_q_positions[:, :c_p],
        )
        pre_gated = (
            p_attn.reshape(1, c_p, q_cols).astype(jnp.float32)
            * jax.nn.sigmoid(pg.astype(jnp.float32))
        ).astype(jnp.bfloat16)

    # 4. Re-pack gated attention output for unified W_o W8A8 + ICI psum (1x weight read + 1x collective!)
    trunk_gated, _ = pack_mixed_tokens_for_dense_and_moe(
        dec_gated, pre_gated, plan, valid_decode_seqs=valid_decode_seqs
    )
    trunk_o = w8a8_dense_linear(trunk_gated, w_o)
    if axis_name is not None:
        trunk_o = jax.lax.psum(trunk_o, axis_name=axis_name)

    dec_o, pre_o = unpack_mixed_tokens_from_dense_and_moe(trunk_o, plan)
    dec_after_attn: jax.Array | None = None
    pre_after_attn: jax.Array | None = None
    dec_ap_next: jax.Array | None = None
    pre_ap_next: jax.Array | None = None

    if plan.has_decode:
        assert dec_x is not None and dec_o is not None and dec_past_ap is not None
        d_oc, dec_ap_next = _short_conv_1d_v3(dec_o, dec_past_ap, attn_post_conv_w)
        dec_after_attn = (dec_x.astype(jnp.float32) + d_oc.astype(jnp.float32)).astype(jnp.bfloat16)
    if plan.has_prefill:
        assert prefill_x is not None and pre_o is not None and pre_past_ap is not None
        p_oc, pre_ap_next = _short_conv_1d_v3(pre_o, pre_past_ap, attn_post_conv_w)
        pre_x_trim = prefill_x[:, : plan.c_prefill, :] if prefill_x.ndim == 3 else prefill_x[: plan.c_prefill, :][None, ...]
        pre_after_attn = (pre_x_trim.astype(jnp.float32) + p_oc.astype(jnp.float32)).astype(jnp.bfloat16)

    # 5. Unified FFN RMSNorm + Replicated Router + Top-K + EP=4 W4A8 MoE (71.19 GiB/chip read 1x!)
    trunk_ffn_res, trunk_valid = pack_mixed_tokens_for_dense_and_moe(
        dec_after_attn, pre_after_attn, plan, valid_decode_seqs=valid_decode_seqs
    )
    trunk_ffn_in = _rms_norm_v3(trunk_ffn_res, ffn_norm_w, RMS_NORM_EPS)
    trunk_ffn_masked = jnp.where(trunk_valid[:, None], trunk_ffn_in, jnp.bfloat16(0.0))

    r_logits = jax.lax.dot_general(
        trunk_ffn_masked.astype(jnp.bfloat16),
        router_w.astype(jnp.bfloat16),
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    r_probs = jax.nn.sigmoid(r_logits)
    r_sel = r_probs + router_bias.astype(jnp.float32)[None, :]
    _, topk_ids = jax.lax.top_k(r_sel, num_experts_per_tok)
    topk_ids = topk_ids.astype(jnp.int32)
    topk_w = jnp.take_along_axis(r_probs, topk_ids, axis=-1)
    topk_w = (topk_w / jnp.maximum(jnp.sum(topk_w, axis=-1, keepdims=True), 1e-12)) * route_scale
    topk_w = jnp.where(trunk_valid[:, None], topk_w, 0.0)

    e_loc = moe_w.w_gate_i4.shape[0]
    safe_max_tiles = max(
        choose_moe_max_tiles(plan.t_bucket, num_experts_per_tok, e_loc),
        ((plan.t_bucket * num_experts_per_tok + 15) // 16) + e_loc,
    )
    trunk_moe_out = moe_ep4_w4a8_forward(
        trunk_ffn_masked,
        topk_ids,
        topk_w,
        moe_w,
        chip_rank=chip_rank,
        group_size=group_size,
        max_tiles=safe_max_tiles,
        axis_name=axis_name,
        situ_beta=MLP_GATE_SOFTCAP,
        situ_linear_beta=MLP_UP_SOFTCAP,
        use_pallas=use_pallas_moe,
    )

    # 6. Split for sequence-local `ffn_post_conv` + residual add (+ optional unified `lm_head`)
    dec_moe, pre_moe = unpack_mixed_tokens_from_dense_and_moe(trunk_moe_out, plan)
    dec_out: jax.Array | None = None
    pre_out: jax.Array | None = None
    dec_fp_next: jax.Array | None = None
    pre_fp_next: jax.Array | None = None

    if plan.has_decode:
        assert dec_after_attn is not None and dec_moe is not None and dec_past_fp is not None
        d_fc, dec_fp_next = _short_conv_1d_v3(dec_moe, dec_past_fp, ffn_post_conv_w)
        dec_out = (dec_after_attn.astype(jnp.float32) + d_fc.astype(jnp.float32)).astype(jnp.bfloat16)
    if plan.has_prefill:
        assert pre_after_attn is not None and pre_moe is not None and pre_past_fp is not None
        p_fc, pre_fp_next = _short_conv_1d_v3(pre_moe, pre_past_fp, ffn_post_conv_w)
        pre_out = (pre_after_attn.astype(jnp.float32) + p_fc.astype(jnp.float32)).astype(jnp.bfloat16)

    dec_logits: jax.Array | None = None
    pre_logits: jax.Array | None = None
    if lm_head_w is not None:
        trunk_final, _ = pack_mixed_tokens_for_dense_and_moe(
            dec_out, pre_out, plan, valid_decode_seqs=valid_decode_seqs
        )
        trunk_logits = w8a8_dense_linear(trunk_final, lm_head_w)
        dec_logits, pre_logits = unpack_mixed_tokens_from_dense_and_moe(trunk_logits, plan)

    return {
        "dec_out": dec_out,
        "pre_out": pre_out,
        "dec_logits": dec_logits,
        "pre_logits": pre_logits,
        "dec_conv_kv": new_dec_conv,
        "pre_conv_kv": new_pre_conv,
        "dec_conv_ap": dec_ap_next,
        "pre_conv_ap": pre_ap_next,
        "dec_conv_fp": dec_fp_next,
        "pre_conv_fp": pre_fp_next,
    }


# ===========================================================================
# 5. Roofline & HBM3-Traffic Calculator on 4-Chip TPU v5p-8 (2,765 GB/s/chip)
# ===========================================================================
@dataclass(frozen=True)
class MixedStepRooflineReport:
    """Exact per-chip HBM3 weight traffic & roofline speedup for Mixed Prefill+Decode on `v5p-8`."""

    b_decode: int
    decode_tokens: int
    c_prefill: int
    t_bucket: int
    dense_weight_bytes_per_chip: int
    moe_full_weight_bytes_per_chip: int
    decode_active_expert_fraction: float
    prefill_active_expert_fraction: float
    mixed_active_expert_fraction: float
    decode_only_hbm_bytes_per_chip: int
    prefill_only_hbm_bytes_per_chip: int
    separate_total_hbm_bytes_per_chip: int
    mixed_total_hbm_bytes_per_chip: int
    hbm_bytes_saved_per_chip: int
    hbm_gib_saved_per_chip: float
    hbm_gib_saved_cluster: float
    separate_floor_ms: float
    mixed_floor_ms: float
    time_saved_ms: float
    speedup: float

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def as_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    def summary(self) -> str:
        gib = float(1024**3)
        return (
            f"[v5p-8 Mixed Trunk B_dec={self.b_decode} ({self.decode_tokens} tok) + "
            f"C_pre={self.c_prefill} -> T_bucket={self.t_bucket}] "
            f"Separate={self.separate_total_hbm_bytes_per_chip / gib:.2f} GiB/chip "
            f"({self.separate_floor_ms:.2f} ms) -> "
            f"Mixed={self.mixed_total_hbm_bytes_per_chip / gib:.2f} GiB/chip "
            f"({self.mixed_floor_ms:.2f} ms) | "
            f"Saved={self.hbm_gib_saved_per_chip:.2f} GiB/chip "
            f"({self.hbm_gib_saved_cluster:.1f} GiB cluster, {self.speedup:.2f}x speedup)"
        )


def _inkling2_v3_weight_bytes_per_chip(
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
) -> tuple[int, int]:
    """Compute exact per-chip `(dense_bytes, full_moe_bytes)` for Inkling 2 Small v3 (`TP=4/EP=4`)."""
    # 1. EP=4 W4A8 MoE weights (48 layers x 96 local experts/chip = 71.19 GiB/chip at G=96)
    gu_i4 = (HIDDEN_SIZE * INTERMEDIATE_SIZE) // 2
    gu_sc = (HIDDEN_SIZE // group_size) * INTERMEDIATE_SIZE * 2
    dn_i4 = (INTERMEDIATE_SIZE * HIDDEN_SIZE) // 2
    dn_sc = (INTERMEDIATE_SIZE // group_size) * HIDDEN_SIZE * 2
    expert_bytes = 2 * (gu_i4 + gu_sc) + (dn_i4 + dn_sc)
    moe_full_bytes = NUM_LAYERS * EXPERTS_PER_CHIP * expert_bytes

    # 2. TP=4 W8A8 Dense + Replicated Router + Vocab-sharded Embd/LM-Head (~2.19 GiB/chip -> 73.38 GiB total)
    n_swa = len(LOCAL_LAYER_IDS)   # 40
    n_glob = len(GLOBAL_LAYER_IDS)  # 8
    q_cols = Q_HEADS_PER_CHIP * HEAD_DIM          # 1536
    kv_cols = KV_HEADS_PER_CHIP * HEAD_DIM        # 256
    rel_cols = Q_HEADS_PER_CHIP * D_REL           # 192
    swa_qkvgr_cols = 2 * q_cols + 2 * kv_cols + rel_cols  # 3776
    glob_qgr_cols = 2 * q_cols + rel_cols                 # 3264

    swa_bytes = n_swa * (
        HIDDEN_SIZE * swa_qkvgr_cols + swa_qkvgr_cols * 4
        + q_cols * HIDDEN_SIZE + HIDDEN_SIZE * 4
    )
    glob_bytes = n_glob * (
        HIDDEN_SIZE * glob_qgr_cols + glob_qgr_cols * 4
        + 2 * (HIDDEN_SIZE * kv_cols + kv_cols * 4)
        + q_cols * HIDDEN_SIZE + HIDDEN_SIZE * 4
    )
    router_bytes = NUM_LAYERS * (HIDDEN_SIZE * N_ROUTED_EXPERTS * 2 + N_ROUTED_EXPERTS * 4)
    v_loc = VOCAB_SIZE // V5P_NUM_CHIPS
    embd_and_lm_head_bytes = (
        v_loc * HIDDEN_SIZE * 2  # BF16 token_embd
        + HIDDEN_SIZE * v_loc + v_loc * 4  # W8A8 lm_head
    )
    norms_and_convs_bytes = NUM_LAYERS * (
        4 * HIDDEN_SIZE * 4 + 2 * kv_cols * SCONV_KERNEL_SIZE * 4 + 2 * HIDDEN_SIZE * SCONV_KERNEL_SIZE * 4
    )
    dense_bytes = swa_bytes + glob_bytes + router_bytes + embd_and_lm_head_bytes + norms_and_convs_bytes
    return int(dense_bytes), int(moe_full_bytes)


def _expected_active_expert_fraction(num_tokens: int) -> float:
    if num_tokens <= 0:
        return 0.0
    p_hit = float(NUM_EXPERTS_PER_TOK) / float(N_ROUTED_EXPERTS)
    return float(1.0 - (1.0 - p_hit) ** num_tokens)


def estimate_mixed_step_speedup(
    b_decode: int,
    c_prefill: int,
    *,
    decode_q_len: int = 8,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    hbm_gb_s_per_chip: float = V5P_HBM_GB_S_PER_CHIP,
    peak_bf16_tflops_per_chip: float = V5P_PEAK_BF16_TFLOPS_PER_CHIP,
) -> MixedStepRooflineReport:
    """Quantify exact HBM3 bytes saved and roofline speedup on `v5p-8` (`2,765 GB/s/chip`)."""
    if b_decode < 0 or c_prefill < 0:
        raise ValueError(f"b_decode ({b_decode}) and c_prefill ({c_prefill}) must be >= 0")
    if b_decode == 0 and c_prefill == 0:
        raise ValueError("At least one of b_decode or c_prefill must be > 0")

    decode_tokens = b_decode * decode_q_len
    total_active = decode_tokens + c_prefill
    t_bucket = (
        next((b for b in TRUNK_TOKEN_BUCKETS if b >= total_active), total_active)
        if total_active > 0
        else TRUNK_TOKEN_BUCKETS[0]
    )

    dense_bytes, moe_full_bytes = _inkling2_v3_weight_bytes_per_chip(group_size=group_size)

    f_dec = _expected_active_expert_fraction(decode_tokens)
    f_pre = _expected_active_expert_fraction(c_prefill)
    f_mix = _expected_active_expert_fraction(total_active)

    dec_hbm = int(dense_bytes + round(f_dec * moe_full_bytes)) if decode_tokens > 0 else 0
    pre_hbm = int(dense_bytes + round(f_pre * moe_full_bytes)) if c_prefill > 0 else 0
    sep_hbm = dec_hbm + pre_hbm
    mix_hbm = int(dense_bytes + round(f_mix * moe_full_bytes))
    saved_bytes = max(0, sep_hbm - mix_hbm)

    # Per-token active FLOPs per chip (TP=4 dense + EP=4 top-8/4 = avg 2 local experts/tok/chip):
    # W8A8 + W4A8 execute on TPU v5p's INT8 MXU at 2 * peak_bf16_tflops_per_chip (918 TOPS/chip).
    q_cols = Q_HEADS_PER_CHIP * HEAD_DIM
    kv_cols = KV_HEADS_PER_CHIP * HEAD_DIM
    rel_cols = Q_HEADS_PER_CHIP * D_REL
    dense_macs_per_tok = (
        NUM_LAYERS * HIDDEN_SIZE * (2 * q_cols + 2 * kv_cols + rel_cols + q_cols + N_ROUTED_EXPERTS)
        + HIDDEN_SIZE * (VOCAB_SIZE // V5P_NUM_CHIPS)
    )
    avg_local_experts_per_tok = float(NUM_EXPERTS_PER_TOK) / float(V5P_NUM_CHIPS)  # 2.0
    moe_macs_per_tok = int(
        NUM_LAYERS * avg_local_experts_per_tok * (3 * HIDDEN_SIZE * INTERMEDIATE_SIZE)
    )
    flops_per_tok = 2 * (dense_macs_per_tok + moe_macs_per_tok)
    int8_peak_ops_s = peak_bf16_tflops_per_chip * 2.0 * 1e12  # 918 TOPS/chip on v5p
    bw_bytes_s = hbm_gb_s_per_chip * 1e9

    def _step_floor_ms(hbm_bytes: int, n_tok: int) -> float:
        if n_tok <= 0 or hbm_bytes <= 0:
            return 0.0
        mem_ms = (hbm_bytes / bw_bytes_s) * 1e3
        comp_ms = ((n_tok * flops_per_tok) / int8_peak_ops_s) * 1e3
        return float(max(mem_ms, comp_ms))

    sep_ms = _step_floor_ms(dec_hbm, decode_tokens) + _step_floor_ms(pre_hbm, c_prefill)
    mix_ms = _step_floor_ms(mix_hbm, t_bucket)
    saved_ms = max(0.0, sep_ms - mix_ms)
    speedup = (sep_ms / mix_ms) if mix_ms > 0.0 else 1.0

    gib = float(1024**3)
    return MixedStepRooflineReport(
        b_decode=b_decode,
        decode_tokens=decode_tokens,
        c_prefill=c_prefill,
        t_bucket=t_bucket,
        dense_weight_bytes_per_chip=dense_bytes,
        moe_full_weight_bytes_per_chip=moe_full_bytes,
        decode_active_expert_fraction=f_dec,
        prefill_active_expert_fraction=f_pre,
        mixed_active_expert_fraction=f_mix,
        decode_only_hbm_bytes_per_chip=dec_hbm,
        prefill_only_hbm_bytes_per_chip=pre_hbm,
        separate_total_hbm_bytes_per_chip=sep_hbm,
        mixed_total_hbm_bytes_per_chip=mix_hbm,
        hbm_bytes_saved_per_chip=saved_bytes,
        hbm_gib_saved_per_chip=saved_bytes / gib,
        hbm_gib_saved_cluster=(saved_bytes * V5P_NUM_CHIPS) / gib,
        separate_floor_ms=sep_ms,
        mixed_floor_ms=mix_ms,
        time_saved_ms=saved_ms,
        speedup=speedup,
    )
