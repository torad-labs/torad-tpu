"""Compiled 4-chip TP=4 / EP=4 fused TPU engine for Inkling 2 Mini.

Architecture:
  - Executes all 48 visits (prelude 0..5, 3x core 6..17 with cross-pass message controllers,
    coda 18..23), vocab-sharded embed, and TP=4 FP32 unembed + softcap in ONE compiled XLA
    step under `jax.shard_map` over `Mesh(devices, ('tp',))`.
  - Reuses Inkling 2 Small's production TPU Pallas kernels directly for attention and
    in-place KV/ShortConv updates:
      * SWA prefill: `build_swa_prefill_kv_band_v3` + `prefill_flash_band_pallas_v3`
      * SWA decode/verify (`B=1..32, Q=1..8`): `swa_ring_verify_flash_pallas_v3`
      * Global prefill (`Q=1..2048`): `chunked_prefill_attention_v3`
      * Global decode/verify (`B=1..32, Q=1..8`): `global_paged_attention_concurrent_v4`
      * O(update) in-place pool updaters: `update_swa_ring_v3`, `update_global_kv_pages_v3`,
        `update_shortconv_slots_v3`
  - Uses Mini's original packed NVFP4 (layers 0..19) and MXFP8 (layers 20..23) EP=4 Dual-TC
    Pallas MoE (`torad_tpu.models.inkling2_mini.moe_ep4_pallas`) with zero weight requantization and
    native vLLM-aligned BF16/FP32 attention, router, controller, clip, and unembed math.
"""

from __future__ import annotations

import functools
import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from torad_tpu.models.inkling2_mini.decode_fusion import (
    accepted_conv_pallas,
    controlled_norm_pallas,
    mini_global_gate_wo_pallas,
    mini_global_qkv_prep_cs_q8_pallas,
    mini_global_qkv_prep_q8_pallas,
    post_conv_controlled_norm_q8_pallas,
    post_conv_norm_q8_pallas,
    post_conv_res_2d_pallas,
    update_global_kv_pages_unstacked_b1_pallas,
    update_swa_ring_unstacked_b1_pallas,
)
from torad_tpu.models.inkling2_mini.dspark_mtp import (
    MiniDSparkKVCache,
    MiniDSparkWeights,
    allocate_mini_dspark_kv_cache,
    dspark_commit_tp4,
    dspark_draft_from_kv_tp4,
    mini_dspark_kv_specs,
    mini_dspark_weight_specs,
)
from torad_tpu.models.inkling2_mini.kernels_fast import (
    bf16_dense_nk_pallas,
    bf16_dense_pallas_v3,
    mini_ctrl_mlp_norm_pallas,
    mini_ctrl_qkv_norm_pallas,
    mini_global_qkv_dense_pallas,
    mini_router_pallas,
    mini_swa_fused_m1_pallas,
    mini_swa_fused_q8_pallas,
)
from torad_tpu.models.inkling2_mini.moe_ep4_pallas import (
    _should_use_pallas,
    mini_ep4_moe_forward,
    mini_ep4_router_moe_forward,
    psum_f32_to_bf16,
)
from torad_tpu.models.inkling2_mini.prefill_kv_pallas import (
    prefill_update_global_kv_pages_pallas,
    prefill_update_swa_ring_pallas,
)
from torad_tpu.models.inkling2_mini.sharding import mini_tp4_kv_specs, mini_tp4_weight_specs
from torad_tpu.models.inkling2_mini.spec import (
    CORE_START,
    D_REL,
    FINAL_LOGIT_SOFTCAPPING,
    HEAD_DIM,
    HIDDEN_SIZE,
    KV_HEADS_PER_CHIP,
    LOCAL_DYN_CONV_DIM,
    LOCAL_KV_DIM,
    LOCAL_Q_DIM,
    LOCAL_R_DIM,
    LOG_SCALING_ALPHA,
    LOG_SCALING_N_FLOOR,
    MINI_GLOBAL_QRGS_COLS,
    MTP_DRAFT_DEPTH,
    NUM_ATTN_RES_BLOCKS,
    NUM_GLOBAL_VISITS,
    NUM_LOCAL_VISITS,
    NUM_NVFP4_LAYERS,
    NUM_VISITS,
    PAGE_SIZE,
    Q_HEADS_PER_CHIP,
    QK_L2_CLIP_THRESHOLD,
    REL_L2_CLIP_THRESHOLD,
    RMS_NORM_EPS,
    SLIDING_WINDOW_SIZE,
    UNPADDED_VOCAB_SIZE,
    V5P_NUM_CHIPS,
    VISIT_BLOCK_SCHEDULE,
    MiniTP4KVCache,
    MiniTP4Weights,
)
from torad_tpu.kernels.attention.dispatch import chunked_prefill_attention_v3
from torad_tpu.kernels.quantization.kv_tokens import quantize_kv_tokens
from torad_tpu.kernels.attention.sliding_window import (
    build_swa_prefill_kv_band_v3,
    prefill_flash_band_pallas_v3,
    swa_ring_verify_flash_pallas_v3,
)
from torad_tpu.kernels.primitives.fused import (
    attn_res_mix_norm_v3,
    post_conv_res_m1_pallas_v3,
    post_conv_res_q8_pallas_v3,
)
from torad_tpu.kernels.attention.paged import global_paged_attention_concurrent_v4
from torad_tpu.kernels.primitives.router import (
    update_global_kv_pages_v3,
    update_shortconv_slots_v3,
    update_swa_ring_v3,
)
from torad_tpu.cache.paging.allocation import KVPagePoolExhausted
from torad_tpu.models.inkling2_small.metadata import advance_rng_seed_lcg
from torad_tpu.kernels.collectives.gather import all_gather_f32_i32_tp
from torad_tpu.kernels.primitives.prefill import (
    scatter_global_kv_masked,
    scatter_swa_ring_masked,
)
from torad_tpu.models.inkling2_small.scan import _gather_accepted_3taps

# Production prefill chunk buckets (padded via n_valid_tokens so live requests never compile new shapes).
MINI_PREFILL_BUCKETS: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024, 2048)
MINI_DECODE_BATCH_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)

# Same header for plain and speculative steps. The last three fields are batch-wide.
_TOKEN, _POS, _SLOT, _VALID, _TEMP, _TOP_P, _IGNORE_EOS, _SEED, _SHARED, _ANCHOR_ONLY = range(10)
_DECODE_HEADER = 10


# ---------------------------------------------------------------------------
# Native-Parity Arithmetic Primitives (vLLM ab18334a aligned)
# ---------------------------------------------------------------------------
def _round_bf16(x: jax.Array) -> jax.Array:
    return x.astype(jnp.bfloat16)


def _rms(x: jax.Array) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    var = jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + jnp.float32(RMS_NORM_EPS)
    # Match Mini's checkpoint: rsqrt can cross a BF16 midpoint after gamma.
    return x_f32 * (1.0 / lax.optimization_barrier(jnp.sqrt(var)))


def _norm(x: jax.Array, weight: jax.Array) -> jax.Array:
    return _round_bf16(_rms(x) * weight.astype(jnp.bfloat16))


def _clip(
    x: jax.Array,
    limit: float,
    scale: jax.Array | None = None,
    tau: jax.Array | None = None,
) -> jax.Array:
    y = x.astype(jnp.float32)
    if scale is not None:
        y = y * scale.astype(jnp.bfloat16).astype(jnp.float32)
    norm = jnp.linalg.norm(y, axis=-1, keepdims=True)
    y = _round_bf16(y * jnp.minimum(jnp.float32(1.0), jnp.float32(limit) / (norm + jnp.float32(1e-6))))
    if tau is not None:
        y = _round_bf16(y.astype(jnp.float32) * tau)
    return y


def _bf16_linear(x: jax.Array, weight: jax.Array, *, output_dtype=jnp.bfloat16) -> jax.Array:
    out = lax.dot_general(
        x.astype(jnp.bfloat16),
        weight.astype(jnp.bfloat16),
        (((x.ndim - 1,), (1,)), ((), ())),
        precision=lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    if output_dtype == jnp.float32:
        return out
    return _round_bf16(out)


def _wo_tp4(
    y: jax.Array,
    wo: jax.Array,
    layer_idx: jax.Array | int,
    *,
    use_pallas: bool | None,
    return_f32: bool = False,
) -> jax.Array:
    """Project the local attention heads and round only after combining all chips."""
    partial = bf16_dense_pallas_v3(
        y, wo, layer_idx=layer_idx, out_dtype=jnp.float32, use_pallas=use_pallas,
    )
    if return_f32:
        return lax.psum(partial, axis_name="tp")
    return psum_f32_to_bf16(partial, axis_name="tp")


def _split_qrg_s(qrg_s: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Unpack 128-aligned `[q(768), gate(768), r(96), sink(6), pad(26)]` columns."""
    q_raw = qrg_s[:, :LOCAL_Q_DIM]
    gate = qrg_s[:, LOCAL_Q_DIM : 2 * LOCAL_Q_DIM]
    r_raw = qrg_s[:, 2 * LOCAL_Q_DIM : 2 * LOCAL_Q_DIM + LOCAL_R_DIM]
    sink = qrg_s[:, 2 * LOCAL_Q_DIM + LOCAL_R_DIM : 2 * LOCAL_Q_DIM + LOCAL_R_DIM + Q_HEADS_PER_CHIP]
    return q_raw, gate, r_raw, sink


def _attn_res_mix(
    blocks_normed: jax.Array,  # (4, T, D) bf16, or compact M1 (8, D) bf16 (rows 0..3 valid)
    cur: jax.Array,            # (T, D) bf16 or f32
    queries: jax.Array,        # (Q_m, D) or (D,) f32
    count: jax.Array | int,    # number of filled completed blocks in [0..4]
) -> jax.Array:
    """Fast FP32 AttnRes mix over pre-normalized `blocks_normed[:count]` + `cur` (zero HIGHEST MXU)."""
    q2d = jnp.atleast_2d(queries).astype(jnp.float32)  # (Q_m, D)
    q_m = int(q2d.shape[0])
    t_len = int(cur.shape[0])
    inv_sqrt_d = jnp.float32(HIDDEN_SIZE**-0.5)

    slots = jnp.arange(NUM_ATTN_RES_BLOCKS + 1, dtype=jnp.int32)
    valid = (slots < jnp.asarray(count, dtype=jnp.int32)) | (slots == NUM_ATTN_RES_BLOCKS)

    if blocks_normed.ndim == 2:
        # Compact 8-sublane B=1 layout: blocks_normed is (8, D) (rows 0..3 valid), cur is (8, D) (row 0 live).
        b_f32 = [blocks_normed[s : s + 1].astype(jnp.float32) for s in range(NUM_ATTN_RES_BLOCKS)]
        cur0_norm = _rms(cur[0:1])  # (1, D) f32
        outs = []
        for m in range(q_m):
            qm = q2d[m][None, :]  # (1, D)
            sc = jnp.stack(
                [jnp.sum(b_f32[s] * qm, axis=-1) for s in range(NUM_ATTN_RES_BLOCKS)]
                + [jnp.sum(cur0_norm * qm, axis=-1)],
                axis=-1,
            ) * inv_sqrt_d  # (1, 5)
            sc = jnp.where(valid[None, :], sc, jnp.float32(-jnp.inf))
            pr = jax.nn.softmax(sc, axis=-1)  # (1, 5)
            mix0 = pr[:, NUM_ATTN_RES_BLOCKS : NUM_ATTN_RES_BLOCKS + 1] * cur0_norm
            for s in range(NUM_ATTN_RES_BLOCKS):
                mix0 = mix0 + pr[:, s : s + 1] * b_f32[s]
            outs.append(jnp.pad(mix0, ((0, t_len - 1), (0, 0))))
        return jnp.stack(outs, axis=0)  # (Q_m, 8, D) f32

    cur_norm = _rms(cur)  # (T, D) f32

    if t_len <= 64:
        # Pure VPU FP32 dot: avoids 6-pass Precision.HIGHEST MXU emulation on skinny decode shapes.
        b_f32 = [blocks_normed[s].astype(jnp.float32) for s in range(NUM_ATTN_RES_BLOCKS)]
        outs = []
        for m in range(q_m):
            qm = q2d[m][None, :]  # (1, D)
            sc = jnp.stack(
                [jnp.sum(b_f32[s] * qm, axis=-1) for s in range(NUM_ATTN_RES_BLOCKS)]
                + [jnp.sum(cur_norm * qm, axis=-1)],
                axis=-1,
            ) * inv_sqrt_d  # (T, 5)
            sc = jnp.where(valid[None, :], sc, jnp.float32(-jnp.inf))
            pr = jax.nn.softmax(sc, axis=-1)  # (T, 5)
            mix = pr[:, NUM_ATTN_RES_BLOCKS : NUM_ATTN_RES_BLOCKS + 1] * cur_norm
            for s in range(NUM_ATTN_RES_BLOCKS):
                mix = mix + pr[:, s : s + 1] * b_f32[s]
            outs.append(mix)
        return jnp.stack(outs, axis=0)  # (Q_m, T, D) f32

    # Prefill (T > 64): single-pass MXU scores/mix with zero 4D broadcast temp.
    cur_norm_bf16 = _round_bf16(cur_norm)
    scores_blk = lax.dot_general(
        blocks_normed.astype(jnp.bfloat16),
        q2d,
        (((2,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ) * inv_sqrt_d  # (4, T, Q_m)
    scores_cur = lax.dot_general(
        cur_norm_bf16,
        q2d,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ) * inv_sqrt_d  # (T, Q_m)
    scores_all = jnp.concatenate([scores_blk, scores_cur[None, :, :]], axis=0)  # (5, T, Q_m)
    scores_all = jnp.where(valid[:, None, None], scores_all, jnp.float32(-jnp.inf))
    probs = jax.nn.softmax(scores_all, axis=0)  # (5, T, Q_m)
    w_blk = probs[:NUM_ATTN_RES_BLOCKS]  # (4, T, Q_m)
    w_cur = probs[NUM_ATTN_RES_BLOCKS]   # (T, Q_m)
    mixed_tmd = (
        lax.dot_general(
            w_blk,
            blocks_normed.astype(jnp.bfloat16),
            (((0,), (0,)), ((1,), (1,))),
            preferred_element_type=jnp.float32,
        )
        + w_cur[:, :, None] * cur_norm[:, None, :]
    )  # (T, Q_m, D) f32
    return jnp.swapaxes(mixed_tmd, 0, 1)  # (Q_m, T, D) f32


def _cross_pass_messages(bank_normed: jax.Array, queries: jax.Array) -> jax.Array:
    """Mix pre-normalized `(blocks[2], x)` bank `(2, T, D)` bf16 with 4 queries `(4, D)` -> `(4, T, D)` f32."""
    t_len = int(bank_normed.shape[1])
    q = queries.astype(jnp.float32)  # (4, D)
    inv_sqrt_d = jnp.float32(HIDDEN_SIZE**-0.5)
    if t_len <= 64:
        b0 = bank_normed[0].astype(jnp.float32)
        b1 = bank_normed[1].astype(jnp.float32)
        outs = []
        for s in range(4):
            qs = q[s][None, :]
            s0 = jnp.sum(b0 * qs, axis=-1) * inv_sqrt_d
            s1 = jnp.sum(b1 * qs, axis=-1) * inv_sqrt_d
            p0 = jax.nn.sigmoid(s0 - s1)[:, None]
            outs.append(p0 * b0 + (jnp.float32(1.0) - p0) * b1)
        return jnp.stack(outs, axis=0)
    scores = lax.dot_general(
        bank_normed.astype(jnp.bfloat16),
        q,
        (((2,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ) * inv_sqrt_d  # (2, T, 4)
    p0 = jax.nn.sigmoid(scores[0] - scores[1])  # (T, 4)
    b0_f = bank_normed[0].astype(jnp.float32)
    b1_f = bank_normed[1].astype(jnp.float32)
    return jnp.stack(
        [p0[:, s : s + 1] * b0_f + (jnp.float32(1.0) - p0[:, s : s + 1]) * b1_f for s in range(4)],
        axis=0,
    )


def _static_sconv_1d(
    x: jax.Array,       # (T, C) bf16
    past: jax.Array,    # (3, C) bf16 (oldest..newest)
    weight: jax.Array,  # (C, 4) bf16 (chronological oldest..newest)
    valid_len: jax.Array | int,
    *,
    return_new: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Causal 4-tap static ShortConv `(y + x) / sqrt(5)` returning `(y, new_past_3 or raw inputs for verify)`."""
    t_len = x.shape[0]
    hist = jnp.concatenate([past.astype(jnp.bfloat16), x.astype(jnp.bfloat16)], axis=0)  # (3+T, C)
    taps = weight.astype(jnp.float32).T  # (4, C)
    y = jnp.zeros((t_len, x.shape[1]), dtype=jnp.float32)
    for i in range(4):
        y = y + hist[i : i + t_len].astype(jnp.float32) * taps[i][None, :]
    y = (y + hist[3:].astype(jnp.float32)) * jnp.float32(1.0 / math.sqrt(5.0))
    if return_new:
        return _round_bf16(y), x.astype(jnp.bfloat16)
    v_idx = jnp.clip(jnp.asarray(valid_len, dtype=jnp.int32), 0, t_len)
    new_past = lax.dynamic_slice_in_dim(hist, v_idx, 3, axis=0)
    return _round_bf16(y), new_past


def _dynamic_sconv_1d(
    x: jax.Array,         # (T, C) bf16 (C = KV_HEADS_PER_CHIP * 128 = 256)
    past: jax.Array,      # (3, C) bf16
    static_w: jax.Array,  # (4, C) bf16 (current-first)
    dyn: jax.Array,       # (T, KV_HEADS_PER_CHIP, 4) bf16
    valid_len: jax.Array | int,
    *,
    return_new: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Causal 4-tap dynamic global ShortConv `(y + x) / 3` returning `(y, new_past_3 or raw inputs for verify)`."""
    t_len = x.shape[0]
    hist = jnp.concatenate([past.astype(jnp.bfloat16), x.astype(jnp.bfloat16)], axis=0)
    static = static_w.astype(jnp.float32).reshape(4, 1, KV_HEADS_PER_CHIP, HEAD_DIM)
    delta = dyn.astype(jnp.float32).transpose(2, 0, 1)[..., None]  # (4, T, H_kv, 1)
    taps = (static + delta).reshape(4, t_len, x.shape[1])
    y = jnp.zeros((t_len, x.shape[1]), dtype=jnp.float32)
    for i in range(4):
        offset = 3 - i
        y = y + hist[offset : offset + t_len].astype(jnp.float32) * taps[i]
    y = (y + hist[3:].astype(jnp.float32)) * jnp.float32(1.0 / 3.0)
    if return_new:
        return _round_bf16(y), x.astype(jnp.bfloat16)
    v_idx = jnp.clip(jnp.asarray(valid_len, dtype=jnp.int32), 0, t_len)
    new_past = lax.dynamic_slice_in_dim(hist, v_idx, 3, axis=0)
    return _round_bf16(y), new_past


def _slice_past3_batched(hist: jax.Array, n_valid_b: jax.Array) -> jax.Array:
    """Extract post-chunk 3-tap ShortConv lag from `(B, 3+Q, C)` for per-row `n_valid_b`."""
    q_len = int(hist.shape[1]) - 3
    idx_b = jnp.clip(n_valid_b.astype(jnp.int32), 0, q_len)
    return jax.vmap(lambda h, off: lax.dynamic_slice_in_dim(h, off, 3, axis=0))(hist, idx_b)


def _quantize_kv_pair(k: jax.Array, v: jax.Array, kv_dtype) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Convert BF16 `(..., H_kv, D)` K/V into cache storage dtype (`bf16` or `int8`) + BF16 scales."""
    if kv_dtype == jnp.bfloat16:
        ones = jnp.ones(k.shape[:-1], dtype=jnp.bfloat16)
        return k.astype(jnp.bfloat16), v.astype(jnp.bfloat16), ones, ones
    kq, ksc, vq, vsc = quantize_kv_tokens(k, v, dtype=kv_dtype)
    return kq, vq, ksc, vsc


def _dequantize_kv_for_attn(
    k: jax.Array,
    v: jax.Array,
    kq: jax.Array,
    vq: jax.Array,
    ksc: jax.Array,
    vsc: jax.Array,
    kv_dtype,
) -> tuple[jax.Array, jax.Array]:
    """Return KV in cache-matching BF16 so intra-burst Q=2..8 matches sequential Q=1 in INT8 mode."""
    if kv_dtype == jnp.bfloat16:
        return k, v
    k_attn = (kq.astype(jnp.bfloat16) * ksc.astype(jnp.bfloat16)[..., None]).astype(jnp.bfloat16)
    v_attn = (vq.astype(jnp.bfloat16) * vsc.astype(jnp.bfloat16)[..., None]).astype(jnp.bfloat16)
    return k_attn, v_attn


def _advance_mini_plain_meta(
    meta: jax.Array,       # (B, 10 + max_pages) int32
    next_toks: jax.Array,  # (B,) int32
    hit_stop: jax.Array,   # (B,) bool
) -> jax.Array:
    """On-device metadata advancer for pipelined Q=1 plain decode (zero H2D on chained steps)."""
    valid = meta[:, _VALID] != jnp.int32(0)
    still_valid = valid & (~hit_stop.astype(jnp.bool_))
    p_next = meta[:, _POS] + jnp.int32(1)
    next_seed = advance_rng_seed_lcg(meta[0, _SEED])
    m_next = meta.at[:, _TOKEN].set(jnp.where(still_valid, next_toks.astype(jnp.int32), meta[:, _TOKEN]))
    m_next = m_next.at[:, _POS].set(jnp.where(still_valid, p_next, meta[:, _POS]))
    m_next = m_next.at[:, _VALID].set(jnp.where(still_valid, meta[:, _VALID], jnp.int32(0)))
    m_next = m_next.at[0, _SEED].set(next_seed)
    return m_next


def _advance_mini_dspark_meta(
    meta: jax.Array,         # (B, 10 + max_pages) int32
    emitted_raw: jax.Array,  # (B, Q) int32
    n_accepts: jax.Array,    # (B,) int32
    hit_stop: jax.Array,     # (B,) bool
) -> jax.Array:
    """On-device metadata advancer for pipelined fused DSpark (and anchor_only) decode."""
    bsz, q_len = int(emitted_raw.shape[0]), int(emitted_raw.shape[1])
    b_1d = jnp.arange(bsz, dtype=jnp.int32)
    valid = meta[:, _VALID] != jnp.int32(0)
    still_valid = valid & (~hit_stop.astype(jnp.bool_))
    n_acc = jnp.clip(n_accepts.astype(jnp.int32), jnp.int32(1), jnp.int32(q_len))
    next_anchor = emitted_raw[b_1d, n_acc - jnp.int32(1)].astype(jnp.int32)
    p_next = meta[:, _POS] + n_acc
    next_seed = advance_rng_seed_lcg(meta[0, _SEED])
    m_next = meta.at[:, _TOKEN].set(jnp.where(still_valid, next_anchor, meta[:, _TOKEN]))
    m_next = m_next.at[:, _POS].set(jnp.where(still_valid, p_next, meta[:, _POS]))
    m_next = m_next.at[:, _VALID].set(jnp.where(still_valid, meta[:, _VALID], jnp.int32(0)))
    m_next = m_next.at[0, _SEED].set(next_seed)
    return m_next


# ---------------------------------------------------------------------------
# Pure-JAX CPU Fallback for Local SWA Ring Attention (matches Small Pallas FP32 math)
# ---------------------------------------------------------------------------
def _swa_ring_attention_jax_fallback(
    q: jax.Array,           # (B, Q, H_q, 128) bf16
    r: jax.Array,           # (B, Q, H_q, 16) bf16
    sinks: jax.Array,       # (B, Q, H_q) bf16
    rel_bias_w: jax.Array,  # (1024, 16) bf16
    k_ring: jax.Array,      # (B, H_kv, 1024, 128) bf16/int8
    v_ring: jax.Array,      # (B, H_kv, 1024, 128) bf16/int8
    k_sc: jax.Array,        # (B, H_kv, 1024) bf16
    v_sc: jax.Array,        # (B, H_kv, 1024) bf16
    ring_pos: jax.Array,    # (B, 1024) int32
    q_positions: jax.Array, # (B, Q) int32
    k_new: jax.Array,       # (B, Q, H_kv, 128) bf16
    v_new: jax.Array,       # (B, Q, H_kv, 128) bf16
    gate: jax.Array,        # (B, Q, H_q * 128) bf16
) -> jax.Array:
    """Exact FP32 SWA ring attention reference for CPU testing (same math as Small's Pallas SWA)."""
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = k_new.shape[2]
    g_ratio = h_q // h_kv
    scale = jnp.float32(head_dim**-0.5)
    inv_scale = jnp.float32(math.sqrt(head_dim))

    k_prior = k_ring.astype(jnp.float32) * k_sc.astype(jnp.float32)[..., None]  # (B, H_kv, 1024, D)
    v_prior = v_ring.astype(jnp.float32) * v_sc.astype(jnp.float32)[..., None]
    k_all = jnp.concatenate([k_prior, k_new.transpose(0, 2, 1, 3).astype(jnp.float32)], axis=2)  # (B, H_kv, 1024+Q, D)
    v_all = jnp.concatenate([v_prior, v_new.transpose(0, 2, 1, 3).astype(jnp.float32)], axis=2)
    pos_all = jnp.concatenate([ring_pos.astype(jnp.int32), q_positions.astype(jnp.int32)], axis=1)  # (B, 1024+Q)

    q_min = jnp.min(q_positions, axis=1, keepdims=True)  # (B, 1)
    prior_valid = (ring_pos >= 0) & (ring_pos < q_min)  # (B, 1024)
    new_valid = jnp.ones((bsz, q_len), dtype=jnp.bool_)
    key_valid = jnp.concatenate([prior_valid, new_valid], axis=1)  # (B, 1024+Q)

    # Profile: r (B, Q, H_q, 16) @ rel_bias_w.T (16, 1024) -> (B, Q, H_q, 1024) bf16
    profile = _bf16_linear(r, rel_bias_w, output_dtype=jnp.bfloat16).astype(jnp.float32)
    dist = q_positions[:, :, None] - pos_all[:, None, :]  # (B, Q, 1024+Q)
    vis = key_valid[:, None, :] & (dist >= 0) & (dist < SLIDING_WINDOW_SIZE)
    # Prevent duplicate match if ring already contained a position equal to q_positions
    dist_safe = jnp.clip(dist, 0, SLIDING_WINDOW_SIZE - 1)
    bias = jnp.take_along_axis(profile, dist_safe[:, :, None, :], axis=-1)  # (B, Q, H_q, 1024+Q)
    bias = jnp.where(vis[:, :, None, :], bias, jnp.float32(0.0))

    q_g = q.astype(jnp.bfloat16).reshape(bsz, q_len, h_kv, g_ratio, head_dim)
    qk = jnp.einsum(
        "bqkgd,bksd->bqkgs",
        q_g,
        k_all.astype(jnp.bfloat16),
        precision=lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    ).reshape(bsz, q_len, h_q, -1)
    scores = (qk + bias * inv_scale) * scale
    scores = jnp.where(vis[:, :, None, :], scores, jnp.float32(-jnp.inf))

    lse = jax.scipy.special.logsumexp(scores, axis=-1)  # (B, Q, H_q)
    probs = _round_bf16(jax.nn.softmax(scores, axis=-1))
    out_f32 = jnp.einsum(
        "bqkgs,bksd->bqkgd",
        probs.reshape(bsz, q_len, h_kv, g_ratio, -1),
        v_all.astype(jnp.bfloat16),
        precision=lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    ).reshape(bsz, q_len, h_q * head_dim)

    sink_scale = jax.nn.sigmoid(lse - sinks.astype(jnp.float32))
    gate_scale = jax.nn.sigmoid(gate.astype(jnp.float32))
    return _round_bf16((out_f32 * gate_scale) * jnp.repeat(sink_scale, head_dim, axis=-1))


def _swa_attend(
    q: jax.Array,           # (B, Q, 6, 128)
    r: jax.Array,           # (B, Q, 6, 16)
    sinks: jax.Array,       # (B, Q, 6)
    rel_bias_w: jax.Array,  # (1024, 16)
    k_ring: jax.Array,      # (B, 2, 1024, 128)
    v_ring: jax.Array,      # (B, 2, 1024, 128)
    k_sc: jax.Array,        # (B, 2, 1024)
    v_sc: jax.Array,        # (B, 2, 1024)
    ring_pos: jax.Array,    # (B, 1024)
    q_positions: jax.Array, # (B, Q)
    k_new: jax.Array,       # (B, Q, 2, 128)
    v_new: jax.Array,       # (B, Q, 2, 128)
    gate: jax.Array,        # (B, Q, 768)
    *,
    n_valid_tokens: jax.Array | int | None = None,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Dispatch SWA attention to Small's production Pallas kernels on TPU/interpret or FP32 JAX on CPU."""
    bsz, q_len = int(q.shape[0]), int(q.shape[1])
    if not _should_use_pallas(use_pallas):
        return _swa_ring_attention_jax_fallback(
            q, r, sinks, rel_bias_w, k_ring, v_ring, k_sc, v_sc,
            ring_pos, q_positions, k_new, v_new, gate,
        )
    if q_len <= 8:
        out = swa_ring_verify_flash_pallas_v3(
            q, r, sinks, rel_bias_w, k_ring, v_ring, k_sc, v_sc,
            ring_pos, q_positions, k_new=k_new, v_new=v_new, gate=gate,
        )
        return out.reshape(bsz, q_len, LOCAL_Q_DIM)
    # Chunked prefill (B=1, Q > 8): Small's Flash-SWA band builder + Pallas Flash kernel.
    start_pos = q_positions[:, 0]
    band = build_swa_prefill_kv_band_v3(
        k_ring, v_ring, k_sc, v_sc, ring_pos, k_new, v_new, start_pos,
        q_padded_len=max(q_len, 128),
    )
    out = prefill_flash_band_pallas_v3(
        q, r, sinks, rel_bias_w, *band, start_pos,
        is_swa=True, gate=gate, n_valid_tokens=n_valid_tokens,
    )
    return out.reshape(bsz, q_len, LOCAL_Q_DIM)


# ---------------------------------------------------------------------------
# Vocab-Sharded Embed & TP=4 FP32 Softcapped Unembed
# ---------------------------------------------------------------------------
def _embed_tp4(
    token_ids: jax.Array,   # (T,) int32
    embed_shard: jax.Array, # (V_loc, 2304) bf16
    embed_norm: jax.Array,  # (2304,) bf16
    chip_rank: jax.Array,
) -> jax.Array:
    v_loc = int(embed_shard.shape[0])
    lo = chip_rank * v_loc
    hi = lo + v_loc
    in_shard = (token_ids >= lo) & (token_ids < hi)
    local_ids = jnp.where(in_shard, token_ids - lo, jnp.int32(0))
    gathered = jnp.where(in_shard[:, None], embed_shard[local_ids], jnp.bfloat16(0))
    full = lax.psum(gathered.astype(jnp.float32), axis_name="tp")
    return _norm(full, embed_norm)


_NEG_INF: float = -1e30
_LOG2E: float = 1.4426950408889634


def _unembed_tp4(
    blocks_last: jax.Array,    # (4, M, 2304) bf16
    x_last: jax.Array,         # (M, 2304) bf16
    output_query: jax.Array,   # (2304,) f32
    final_norm: jax.Array,     # (2304,) bf16
    unembed_shard: jax.Array,  # (V_loc, 2304) bf16
    *,
    return_logits: bool = True,
    return_local_logits: bool = False,
    normed_override: jax.Array | None = None,
    unpadded_vocab_size: int = UNPADDED_VOCAB_SIZE,
    use_pallas: bool | None = None,
) -> jax.Array:
    """TP=4 readout: FP32 AttnRes -> BF16 norm -> FP32 local unembed -> FP32 softcap -> gather/local/argmax."""
    v_loc = int(unembed_shard.shape[0])
    eff_vocab = min(unpadded_vocab_size, v_loc * V5P_NUM_CHIPS)
    if normed_override is not None:
        normed = normed_override
    else:
        hidden = _attn_res_mix(blocks_last, x_last, output_query, NUM_ATTN_RES_BLOCKS)[0]  # (M, 2304) f32
        normed = _norm(hidden, final_norm)  # (M, 2304) bf16
    local_logits = bf16_dense_nk_pallas(
        normed, unembed_shard, out_dtype=jnp.float32, use_pallas=use_pallas
    )  # (M, V_loc) f32
    cap = jnp.float32(FINAL_LOGIT_SOFTCAPPING)
    local_logits = cap * jnp.tanh(local_logits / cap)
    chip_rank = lax.axis_index("tp")
    v_ids = chip_rank * v_loc + jnp.arange(v_loc, dtype=jnp.int32)
    valid_v = v_ids[None, :] < eff_vocab
    if return_local_logits:
        return jnp.where(valid_v, local_logits, jnp.float32(_NEG_INF))
    if return_logits:
        full = lax.all_gather(local_logits, axis_name="tp", axis=-1, tiled=True)
        return full[..., :eff_vocab]
    # Fast greedy argmax across shards (mask padded vocab ids >= eff_vocab).
    masked = jnp.where(valid_v, local_logits, jnp.float32(-jnp.inf))
    loc_mv = jnp.max(masked, axis=-1)
    loc_mi = chip_rank * v_loc + jnp.argmax(masked, axis=-1).astype(jnp.int32)
    all_vals, all_idxs = all_gather_f32_i32_tp(loc_mv, loc_mi, axis_name="tp", axis=-1)
    return jnp.take_along_axis(all_idxs, jnp.argmax(all_vals, axis=-1, keepdims=True), axis=-1)[:, 0]


def _greedy_from_local_logits_tp4(local_logits: jax.Array, chip_rank: jax.Array) -> jax.Array:
    """Fast distributed argmax over `(..., V_loc)` masked FP32 logits -> `(...,)` int32."""
    v_loc = int(local_logits.shape[-1])
    loc_mv = jnp.max(local_logits, axis=-1)
    loc_mi = chip_rank * v_loc + jnp.argmax(local_logits, axis=-1).astype(jnp.int32)
    all_vals, all_idxs = all_gather_f32_i32_tp(loc_mv, loc_mi, axis_name="tp", axis=-1)
    return jnp.take_along_axis(all_idxs, jnp.argmax(all_vals, axis=-1, keepdims=True), axis=-1)[..., 0]


def _sample_from_local_logits_tp4(
    local_logits: jax.Array,  # (B, V_loc) f32 (padded vocab masked to _NEG_INF)
    temps: jax.Array,         # (B,) f32
    top_ps: jax.Array,        # (B,) f32
    rng_key: jax.Array,
    chip_rank: jax.Array,
    valid_rows: jax.Array,
) -> jax.Array:
    """On-device TP=4 sampler: per-row greedy (`temp<=1e-5`), full-vocab Gumbel, or distributed top-256 top-p."""
    bsz, v_loc = int(local_logits.shape[0]), int(local_logits.shape[1])
    b_1d = jnp.arange(bsz, dtype=jnp.int32)
    is_greedy = temps <= jnp.float32(1e-5)
    safe_t = jnp.where(is_greedy, jnp.float32(1.0), temps)[:, None]
    use_top_p = top_ps < jnp.float32(0.9999)
    k_gumbel, k_topp = jax.random.split(rng_key, 2)

    def full_vocab():
        valid_v = local_logits > (_NEG_INF * 0.5)
        scaled = jnp.where(valid_v, local_logits / safe_t, jnp.float32(_NEG_INF))
        chip_key = jax.random.fold_in(k_gumbel, chip_rank)
        u = jax.random.uniform(chip_key, local_logits.shape, dtype=jnp.float32, minval=1e-7, maxval=1.0 - 1e-7)
        gumbel_scores = jnp.where(valid_v, scaled - jnp.log(-jnp.log(u)), jnp.float32(_NEG_INF))
        return _greedy_from_local_logits_tp4(gumbel_scores, chip_rank)

    def nucleus():
        k_loc = min(64, v_loc)
        lv, li = lax.top_k(local_logits, k_loc)
        gi = chip_rank * v_loc + li.astype(jnp.int32)
        av, ai = all_gather_f32_i32_tp(lv, gi, axis_name="tp", axis=-1, tiled=True)  # (B, 4*k_loc)
        k_tot = int(av.shape[-1])
        order = jnp.argsort(-av, axis=-1)
        vs = jnp.take_along_axis(av, order, axis=-1)
        ids_s = jnp.take_along_axis(ai, order, axis=-1)
        v_ok = vs > (_NEG_INF * 0.5)
        p_raw = jnp.where(v_ok, jnp.exp(jnp.where(v_ok, (vs - vs[:, :1]) / safe_t, -1e9)), jnp.float32(0.0))
        p_raw = p_raw / jnp.maximum(jnp.sum(p_raw, axis=-1, keepdims=True), jnp.float32(1e-12))
        cdf_excl = jnp.cumsum(p_raw, axis=-1) - p_raw
        keep = (cdf_excl < top_ps[:, None]) | (jnp.arange(k_tot, dtype=jnp.int32)[None, :] == 0)
        p_nuc = jnp.where(keep & v_ok, p_raw, jnp.float32(0.0))
        p_nuc = p_nuc / jnp.maximum(jnp.sum(p_nuc, axis=-1, keepdims=True), jnp.float32(1e-12))
        u_tp = jax.random.uniform(k_topp, (bsz, 1), dtype=jnp.float32)
        cdf = jnp.cumsum(p_nuc, axis=-1)
        last_nz = jnp.max(jnp.where(p_nuc > 0.0, jnp.arange(k_tot, dtype=jnp.int32)[None, :], jnp.int32(0)), axis=-1)
        pick = jnp.minimum(jnp.sum((cdf <= u_tp).astype(jnp.int32), axis=-1), last_nz)
        return ids_s[b_1d, pick]

    # Predicates depend only on replicated request fields, so all TP ranks
    # execute the same collectives, including for a partially filled bucket.
    def run_if_needed(rows, sample):
        return lax.cond(jnp.any(valid_rows & rows), sample, lambda: jnp.zeros(bsz, jnp.int32))

    greedy = run_if_needed(is_greedy, lambda: _greedy_from_local_logits_tp4(local_logits, chip_rank))
    full_tok = run_if_needed(~is_greedy & ~use_top_p, full_vocab)
    topp_tok = run_if_needed(~is_greedy & use_top_p, nucleus)
    stoch_tok = jnp.where(use_top_p, topp_tok, full_tok)
    return jnp.where(is_greedy, greedy, stoch_tok)


def _select_accepted_conv_3(past: jax.Array, new: jax.Array, n_accepts: jax.Array) -> jax.Array:
    """Small's compact selection: gather only the 3 taps, never a 3+Q window."""
    idx = n_accepts[:, None] + jnp.arange(3, dtype=jnp.int32)[None, :]
    return _gather_accepted_3taps(past, new, idx)


_K_CONV_PACKED_COL_OFFSETS: tuple[int, ...] = tuple(
    MINI_GLOBAL_QRGS_COLS if (v % 6) < 5 else 0 for v in range(NUM_VISITS)
)
_V_CONV_PACKED_COL_OFFSETS: tuple[int, ...] = tuple(
    (MINI_GLOBAL_QRGS_COLS + LOCAL_KV_DIM) if (v % 6) < 5 else 0 for v in range(NUM_VISITS)
)


def _accepted_conv_state(pending, n_accepts):
    past, updates = pending
    # Unrolled B=1 keeps the original 48 producer buffers, not a stack.
    if not isinstance(updates[0], tuple):
        return tuple(_select_accepted_conv_3(prev, delta, n_accepts) for prev, delta in zip(past, updates, strict=True))
    out = []
    for idx, (prev, delta) in enumerate(zip(past, updates, strict=True)):
        col_offsets = None
        if len(delta) == NUM_VISITS and delta[0].ndim == 2 and int(delta[0].shape[-1]) != int(prev.shape[-1]):
            col_offsets = _K_CONV_PACKED_COL_OFFSETS if idx == 0 else _V_CONV_PACKED_COL_OFFSETS
        out.append(accepted_conv_pallas(prev, delta, n_accepts, col_offsets=col_offsets))
    return tuple(out)


# ---------------------------------------------------------------------------
# Scanned 48-Visit Control Flow (Prelude + 3x Core + Coda; ~7x Smaller HLO)
# ---------------------------------------------------------------------------
def _run_48_visits_scanned(
    x: jax.Array,
    blocks: jax.Array,
    local_fn,
    global_fn,
    *,
    collect_taps: bool = False,
) -> tuple[
    jax.Array,
    jax.Array,
    tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array] | None,
]:
    """Execute Mini's exact 48-visit schedule via `jax.lax.scan` (7 compiled bodies vs 48 unrolled).

    Returns `(x, blocks, swa_40, glob_8, conv_48, taps_3)` where:
      - `swa_40  = (swa_k, swa_v, swa_ksc, swa_vsc)` with leading dim 40
      - `glob_8  = (glob_k, glob_v, glob_ksc, glob_vsc)` with leading dim 8
      - `conv_48 = (k_conv, v_conv, attn_conv, mlp_conv)` with leading dim 48
      - `taps_3  = (tap5, tap23, tap41)` entry hidden states to visits 5, 23, 41 when `collect_taps=True`
    """
    zero = jnp.int32(0)
    one = jnp.int32(1)
    two = jnp.int32(2)
    three = jnp.int32(3)
    five = jnp.int32(5)
    six = jnp.int32(6)

    # Phase 1: Blocks 0, 1, 2 (Prelude + Core Pass 0) — 15 uncontrolled NVFP4 local + 3 global.
    # Peel `local_off == 0` with static Python `is_block_start=True` so the 4-step inner scan has
    # static `is_block_start=False` and skips 32x 36 MB dead `blocks` dynamic-update-slice copies.
    def _p1_block(carry, blk_idx):
        cur_x, cur_blocks, prel_x, prel_blocks = carry
        (cur_x, cur_blocks), loc0 = local_fn(
            cur_x, cur_blocks, None,
            six * blk_idx, five * blk_idx, five * blk_idx, six * blk_idx, blk_idx,
            True, blk_idx == zero,
            is_controlled=False, is_nvfp4=True,
        )

        def _p1_local(l_carry, local_off):
            lx, lb = l_carry
            phys_layer = six * blk_idx + local_off
            loc_idx = five * blk_idx + local_off
            swa_visit = five * blk_idx + local_off
            visit = six * blk_idx + local_off
            return local_fn(
                lx, lb, None,
                phys_layer, loc_idx, swa_visit, visit, blk_idx,
                False, False,
                is_controlled=False, is_nvfp4=True,
            )

        (cur_x, cur_blocks), loc_rest = lax.scan(
            _p1_local, (cur_x, cur_blocks), jnp.arange(1, 5, dtype=jnp.int32)
        )
        loc_deltas = tuple(jnp.concatenate([a[None], b], axis=0) for a, b in zip(loc0, loc_rest))
        entry_x = cur_x if collect_taps else None
        cur_x, glob_delta = global_fn(
            cur_x, cur_blocks, None,
            six * blk_idx + five, blk_idx, blk_idx, six * blk_idx + five, blk_idx,
            is_controlled=False, is_nvfp4=True,
        )
        is_blk0 = blk_idx == zero
        prel_x = jnp.where(is_blk0, cur_x, prel_x)
        prel_blocks = jnp.where(is_blk0, cur_blocks, prel_blocks)
        return (cur_x, cur_blocks, prel_x, prel_blocks), (loc_deltas, glob_delta, entry_x)

    (x, blocks, prelude_x, prelude_blocks), (p1_loc, p1_glb, p1_entries) = lax.scan(
        _p1_block, (x, blocks, x, blocks), jnp.arange(3, dtype=jnp.int32)
    )

    # Phase 2: Core Passes 1 & 2 (Blocks 3..6) — 2 passes x 2 blocks x (5 controlled local + 1 global).
    def _p2_pass(carry, pass_i):
        prev_x, prev_blocks = carry
        if prev_blocks.ndim == 2:
            b2 = jnp.pad(prev_blocks[2:3], ((0, int(prev_x.shape[0]) - 1), (0, 0)))
            bank = jnp.stack([b2, _round_bf16(_rms(prev_x))], axis=0)
        else:
            bank = jnp.stack([prev_blocks[2], _round_bf16(_rms(prev_x))], axis=0)

        def _p2_block(b_carry, sub_blk):
            bx, bb = b_carry
            phys_block = one + sub_blk
            visit_block = three + two * pass_i + sub_blk
            (bx, bb), loc0 = local_fn(
                bx, bb, bank,
                six * phys_block, five * phys_block, five * visit_block, six * visit_block, phys_block,
                True, False,
                is_controlled=True, is_nvfp4=True,
            )

            def _p2_local(l_carry, local_off):
                lx, lb = l_carry
                phys_layer = six * phys_block + local_off
                loc_idx = five * phys_block + local_off
                swa_visit = five * visit_block + local_off
                visit = six * visit_block + local_off
                return local_fn(
                    lx, lb, bank,
                    phys_layer, loc_idx, swa_visit, visit, phys_block,
                    False, False,
                    is_controlled=True, is_nvfp4=True,
                )

            (bx, bb), loc_rest = lax.scan(_p2_local, (bx, bb), jnp.arange(1, 5, dtype=jnp.int32))
            loc_deltas = tuple(jnp.concatenate([a[None], b], axis=0) for a, b in zip(loc0, loc_rest))
            entry_x = bx if collect_taps else None
            bx, glob_delta = global_fn(
                bx, bb, bank,
                six * phys_block + five, phys_block, visit_block, six * visit_block + five, phys_block,
                is_controlled=True, is_nvfp4=True,
            )
            return (bx, bb), (loc_deltas, glob_delta, entry_x)

        (out_x, out_blocks), (b_loc, b_glb, b_entries) = lax.scan(
            _p2_block, (prelude_x, prelude_blocks), jnp.arange(2, dtype=jnp.int32)
        )
        return (out_x, out_blocks), (b_loc, b_glb, b_entries)

    (x, blocks), (p2_loc, p2_glb, p2_entries) = lax.scan(_p2_pass, (x, blocks), jnp.arange(2, dtype=jnp.int32))

    # Phase 3: Coda (Block 7) — 2 uncontrolled NVFP4 local + 3 MXFP8 local + 1 MXFP8 global.
    (x, blocks), p3a_0 = local_fn(
        x, blocks, None,
        jnp.int32(18), jnp.int32(15), jnp.int32(35), jnp.int32(42),
        three, True, False,
        is_controlled=False, is_nvfp4=True,
    )
    (x, blocks), p3a_1 = local_fn(
        x, blocks, None,
        jnp.int32(19), jnp.int32(16), jnp.int32(36), jnp.int32(43),
        three, False, False,
        is_controlled=False, is_nvfp4=True,
    )
    p3a_loc = tuple(jnp.stack([a, b], axis=0) for a, b in zip(p3a_0, p3a_1))

    def _p3b_local(l_carry, local_off):
        lx, lb = l_carry
        return local_fn(
            lx, lb, None,
            jnp.int32(18) + local_off, jnp.int32(15) + local_off,
            jnp.int32(35) + local_off, jnp.int32(42) + local_off,
            three, False, False,
            is_controlled=False, is_nvfp4=False,
        )

    (x, blocks), p3b_loc = lax.scan(_p3b_local, (x, blocks), jnp.arange(2, 5, dtype=jnp.int32))
    x, p3_glb = global_fn(
        x, blocks, None,
        jnp.int32(23), three, jnp.int32(7), jnp.int32(47), three,
        is_controlled=False, is_nvfp4=False,
    )

    # Assemble chronological (40 SWA, 8 Global, 48 Conv) arrays.
    swa_40 = tuple(
        jnp.concatenate(
            [
                p1_loc[i].reshape((15,) + p1_loc[i].shape[2:]),
                p2_loc[i].reshape((20,) + p2_loc[i].shape[3:]),
                p3a_loc[i],
                p3b_loc[i],
            ],
            axis=0,
        )
        for i in range(4)
    )
    glob_8 = tuple(
        jnp.concatenate(
            [
                p1_glb[i],
                p2_glb[i].reshape((4,) + p2_glb[i].shape[2:]),
                p3_glb[i][None],
            ],
            axis=0,
        )
        for i in range(4)
    )
    conv_48 = tuple(
        jnp.concatenate(
            [
                jnp.concatenate([p1_loc[j], p1_glb[j][:, None]], axis=1).reshape((18,) + p1_glb[j].shape[1:]),
                jnp.concatenate([p2_loc[j], p2_glb[j][:, :, None]], axis=2).reshape((24,) + p2_glb[j].shape[2:]),
                p3a_loc[j],
                p3b_loc[j],
                p3_glb[j][None],
            ],
            axis=0,
        )
        for j in range(4, 8)
    )
    taps_3 = (p1_entries[0], p2_entries[0, 0], p2_entries[1, 1]) if collect_taps else None
    return x, blocks, swa_40, glob_8, conv_48, taps_3


def _run_48_visits_unrolled(
    x: jax.Array,
    blocks: jax.Array,
    local_fn,
    global_fn,
    *,
    collect_taps: bool = False,
    unstack_conv: bool = False,
    unstack_kv: bool = False,
    fuse_next_attn: bool = False,
):
    """Unrolled 48-visit schedule for low-latency TPU decode (`B <= 4`).

    Eliminates all 47 `lax.scan` while-loop control-flow barriers, removes 40 dead
    `is_block_start` copies, passes static Python `int`/`bool` indices so Mosaic/XLA
    LHS can overlap visit `v`'s MoE `psum` with visit `v+1`'s AttnRes + QKV DMA.
    When `fuse_next_attn=True`, each visit's MLP post-conv also fuses with the next
    visit's AttnRes + Norm (or Controlled Norm), eliminating 45 additional Pallas launches.
    """
    swa_parts: list[tuple[jax.Array, ...]] = []
    glob_parts: list[tuple[jax.Array, ...]] = []
    conv_parts: list[tuple[jax.Array, ...]] = []
    taps_by_gv: dict[int, jax.Array] = {}

    prelude_x = x
    prelude_blocks = blocks
    bank: jax.Array | None = None
    next_qkv_in: jax.Array | None = None
    n_blocks_sched = len(VISIT_BLOCK_SCHEDULE)

    for b_idx, (phys_block, is_controlled, swa_base, glob_visit_idx, visit_base) in enumerate(VISIT_BLOCK_SCHEDULE):
        if visit_base in (18, 30):
            if blocks.ndim == 2:
                b2 = jnp.pad(blocks[2:3], ((0, int(x.shape[0]) - 1), (0, 0)))
                bank = jnp.stack([b2, _round_bf16(_rms(x))], axis=0)
            else:
                bank = jnp.stack([blocks[2], _round_bf16(_rms(x))], axis=0)
            x = prelude_x
            blocks = prelude_blocks
            next_qkv_in = None
        elif not is_controlled:
            bank = None

        for local_off in range(5):
            phys_layer = 6 * phys_block + local_off
            loc_idx = 5 * phys_block + local_off
            swa_visit = swa_base + local_off
            visit = visit_base + local_off
            is_nvfp4 = phys_layer < NUM_NVFP4_LAYERS
            if fuse_next_attn:
                if local_off < 4:
                    n_spec = ("local", phys_layer + 1, loc_idx + 1, phys_block + 1, is_controlled, bank)
                else:
                    n_spec = ("global", 6 * phys_block + 5, phys_block, phys_block + 1, is_controlled, bank)
                (x, blocks, next_qkv_in), l_out = local_fn(
                    x,
                    blocks,
                    bank,
                    phys_layer,
                    loc_idx,
                    swa_visit,
                    visit,
                    phys_block,
                    local_off == 0,
                    visit == 0,
                    is_controlled=is_controlled,
                    is_nvfp4=is_nvfp4,
                    precomputed_qkv_in=next_qkv_in,
                    next_attn_spec=n_spec,
                )
            else:
                (x, blocks), l_out = local_fn(
                    x,
                    blocks,
                    bank,
                    phys_layer,
                    loc_idx,
                    swa_visit,
                    visit,
                    phys_block,
                    local_off == 0,
                    visit == 0,
                    is_controlled=is_controlled,
                    is_nvfp4=is_nvfp4,
                )
            swa_parts.append(l_out[:4])
            conv_parts.append(l_out[4:8])

        if collect_taps and glob_visit_idx in (0, 3, 6):
            taps_by_gv[glob_visit_idx] = x

        g_phys_layer = 6 * phys_block + 5
        g_visit = visit_base + 5
        if fuse_next_attn:
            g_next_spec = None
            if b_idx + 1 < n_blocks_sched:
                n_pb, n_ctrl, _, _, n_vbase = VISIT_BLOCK_SCHEDULE[b_idx + 1]
                # Visits 17->18 and 29->30 reset x=prelude_x & recompute bank, so don't fuse across them.
                if n_vbase not in (18, 30):
                    n_bank = bank if n_ctrl else None
                    g_next_spec = ("local", 6 * n_pb, 5 * n_pb, n_pb, n_ctrl, n_bank)
            (x, next_qkv_in), g_out = global_fn(
                x,
                blocks,
                bank,
                g_phys_layer,
                phys_block,
                glob_visit_idx,
                g_visit,
                phys_block,
                is_controlled=is_controlled,
                is_nvfp4=(g_phys_layer < NUM_NVFP4_LAYERS),
                precomputed_qkv_in=next_qkv_in,
                next_attn_spec=g_next_spec,
            )
        else:
            x, g_out = global_fn(
                x,
                blocks,
                bank,
                g_phys_layer,
                phys_block,
                glob_visit_idx,
                g_visit,
                phys_block,
                is_controlled=is_controlled,
                is_nvfp4=(g_phys_layer < NUM_NVFP4_LAYERS),
            )
        glob_parts.append(g_out[:4])
        conv_parts.append(g_out[4:8])

        if glob_visit_idx == 0:
            prelude_x = x
            prelude_blocks = blocks

    if unstack_kv:
        swa_40 = tuple(tuple(p[i] for p in swa_parts) for i in range(len(swa_parts[0])))
        glob_8 = tuple(tuple(p[i] for p in glob_parts) for i in range(len(glob_parts[0])))
    else:
        swa_40 = tuple(jnp.stack([p[i] for p in swa_parts], axis=0) for i in range(4))
        glob_8 = tuple(jnp.stack([p[i] for p in glob_parts], axis=0) for i in range(4))
    conv_48 = tuple(zip(*conv_parts, strict=True))
    if not unstack_conv:
        conv_48 = tuple(jnp.stack(stream) for stream in conv_48)
    taps_3 = (taps_by_gv[0], taps_by_gv[3], taps_by_gv[6]) if collect_taps else None
    return x, blocks, swa_40, glob_8, conv_48, taps_3


# ---------------------------------------------------------------------------
# Single-Step 48-Visit Prefill Forward (B=1, Chunk Width T with n_valid_tokens)
# ---------------------------------------------------------------------------
def _mini_tp4_prefill_body(
    weights: MiniTP4Weights,
    kv: MiniTP4KVCache,
    token_ids: jax.Array,    # (T,) int32
    slot_id: jax.Array,      # () int32
    start_pos: jax.Array,    # () int32
    n_valid: jax.Array,      # () int32
    block_table: jax.Array,  # (max_pages,) int32
    dspark_weights: MiniDSparkWeights | None = None,
    dkv: MiniDSparkKVCache | None = None,
    *,
    use_pallas: bool | None = None,
    return_logits: bool = True,
    readout: jax.Array | bool = True,
):
    t_len = int(token_ids.shape[0])
    chip_rank = lax.axis_index("tp")
    kv_dtype = kv.k_pages.dtype
    has_dspark = (dspark_weights is not None) and (dkv is not None)
    eff_pallas = _should_use_pallas(use_pallas)
    use_ar_pallas = eff_pallas and (t_len >= 2)

    positions = start_pos + jnp.arange(t_len, dtype=jnp.int32)
    valid_tok = jnp.arange(t_len, dtype=jnp.int32) < n_valid
    tau_global = (
        jnp.float32(1.0)
        + jnp.float32(LOG_SCALING_ALPHA)
        * jnp.log(jnp.maximum(jnp.float32(1.0), (positions.astype(jnp.float32) + jnp.float32(1.0)) / jnp.float32(LOG_SCALING_N_FLOOR)))
    )[:, None, None]  # (T, 1, 1) f32

    x = _embed_tp4(token_ids, weights.embed, weights.embed_norm, chip_rank)  # (T, 2304) bf16
    blocks = jnp.zeros((NUM_ATTN_RES_BLOCKS, t_len, HIDDEN_SIZE), dtype=jnp.bfloat16)

    slot_ring_pos = kv.swa_ring_pos[slot_id][None]  # (1, 1024)
    q_pos_2d = positions[None, :]  # (1, T)
    # Hoist slot ShortConv history once outside the scan (eliminates 48x per-layer slot gathers).
    ck_s = kv.k_conv[:, slot_id, :3]     # (48, 3, 256)
    cv_s = kv.v_conv[:, slot_id, :3]     # (48, 3, 256)
    ca_s = kv.attn_conv[:, slot_id, :3]  # (48, 3, 2304)
    cm_s = kv.mlp_conv[:, slot_id, :3]   # (48, 3, 2304)

    w_loc_qkv = weights.local_attn.qkvgr_gs[:, 0]  # (20, 2304, 2176)
    w_glb_qrg = weights.global_attn.qrg_s[:, 0]    # (4, 2304, 1664)
    w_glb_kwd = weights.global_attn.k_wd[:, 0]     # (4, 2304, 384)
    w_glb_vwd = weights.global_attn.v_wd[:, 0]     # (4, 2304, 384)

    def _local_step(
        cur_x, cur_blocks, bank,
        phys_layer, loc_idx, swa_visit, visit, phys_block,
        is_block_start, is_visit0,
        *, is_controlled: bool, is_nvfp4: bool,
    ):
        if isinstance(is_block_start, bool):
            before = phys_block if is_block_start else (phys_block + jnp.int32(1))
        else:
            before = jnp.where(is_block_start, phys_block, phys_block + jnp.int32(1))
        after = phys_block + jnp.int32(1)
        messages = None
        if is_controlled:
            assert bank is not None
            core_idx = phys_layer - jnp.int32(CORE_START)
            messages = _cross_pass_messages(bank, weights.controllers.msg_queries[core_idx])
            mixed_res = _attn_res_mix(cur_blocks, cur_x, weights.local_attn_queries[loc_idx], before)[0]
            if isinstance(is_visit0, bool):
                mixed = cur_x.astype(jnp.float32) if is_visit0 else mixed_res
            else:
                mixed = jnp.where(is_visit0, cur_x.astype(jnp.float32), mixed_res)
            norm_w = weights.local_attn.attn_norm[loc_idx]
            dest_qkv = jnp.broadcast_to(mixed[None, :, :], (3, t_len, HIDDEN_SIZE))
            norm_w3 = jnp.broadcast_to(norm_w[None, :], (3, HIDDEN_SIZE))
            qkv_in = mini_ctrl_qkv_norm_pallas(
                dest_qkv,
                messages[:3],
                weights.controllers.down_pairs,
                weights.controllers.gain_forget,
                norm_w3,
                core_idx=core_idx,
                use_pallas=use_pallas,
            )
            proj = bf16_dense_pallas_v3(
                qkv_in, w_loc_qkv, layer_idx=loc_idx, controlled_qkv=True, use_pallas=use_pallas,
            )
        else:
            has_ar = (not is_visit0) if isinstance(is_visit0, bool) else (~is_visit0)
            q_in = attn_res_mix_norm_v3(
                cur_blocks, before, cur_x,
                weights.local_attn_queries[loc_idx],
                weights.local_attn.attn_norm[loc_idx],
                has_attn_res=has_ar,
                squeeze_single=True,
                use_pallas=use_ar_pallas,
            )
            proj = bf16_dense_pallas_v3(
                q_in, w_loc_qkv, layer_idx=loc_idx, out_dtype=jnp.bfloat16, use_pallas=use_pallas,
            )

        qrg_s = proj[:, :MINI_GLOBAL_QRGS_COLS]
        k_raw = proj[:, MINI_GLOBAL_QRGS_COLS : MINI_GLOBAL_QRGS_COLS + LOCAL_KV_DIM]
        v_raw = proj[:, MINI_GLOBAL_QRGS_COLS + LOCAL_KV_DIM :]

        q_raw, gate, r_raw, sink = _split_qrg_s(qrg_s)

        k_c, new_kc = _static_sconv_1d(k_raw, ck_s[visit], weights.local_attn.k_sconv[loc_idx], n_valid)
        v_c, new_vc = _static_sconv_1d(v_raw, cv_s[visit], weights.local_attn.v_sconv[loc_idx], n_valid)
        k = _clip(k_c.reshape(t_len, KV_HEADS_PER_CHIP, HEAD_DIM), QK_L2_CLIP_THRESHOLD)
        v = _round_bf16(_rms(v_c.reshape(t_len, KV_HEADS_PER_CHIP, HEAD_DIM)))
        q = _clip(q_raw.reshape(t_len, Q_HEADS_PER_CHIP, HEAD_DIM), QK_L2_CLIP_THRESHOLD, weights.local_attn.q_clip_scale[loc_idx])
        r = _clip(r_raw.reshape(t_len, Q_HEADS_PER_CHIP, D_REL), REL_L2_CLIP_THRESHOLD, weights.local_attn.r_clip_scale[loc_idx])

        kq, vq, ksc, vsc = _quantize_kv_pair(k, v, kv_dtype)
        k_attn, v_attn = _dequantize_kv_for_attn(k, v, kq, vq, ksc, vsc, kv_dtype)

        y = _swa_attend(
            q[None], r[None], sink[None], weights.local_attn.rel_proj_t[loc_idx],
            kv.swa_k_ring[swa_visit, slot_id][None],
            kv.swa_v_ring[swa_visit, slot_id][None],
            kv.swa_k_sc[swa_visit, slot_id][None],
            kv.swa_v_sc[swa_visit, slot_id][None],
            slot_ring_pos, q_pos_2d, k_attn[None], v_attn[None], gate[None],
            n_valid_tokens=n_valid, use_pallas=use_pallas,
        )[0]  # (T, 768)

        attn_out = _wo_tp4(y, weights.local_attn.wo, loc_idx, use_pallas=use_pallas)
        attn_c, new_ac = _static_sconv_1d(attn_out, ca_s[visit], weights.attn_sconv[phys_layer], n_valid)

        attn_f32 = attn_c.astype(jnp.float32)
        if isinstance(is_block_start, bool):
            next_blocks = cur_blocks.at[phys_block].set(_round_bf16(_rms(cur_x))) if is_block_start else cur_blocks
            residual = attn_f32 if is_block_start else (cur_x.astype(jnp.float32) + attn_f32)
        else:
            next_blocks = jnp.where(is_block_start, cur_blocks.at[phys_block].set(_round_bf16(_rms(cur_x))), cur_blocks)
            residual = jnp.where(is_block_start, attn_f32, cur_x.astype(jnp.float32) + attn_f32)

        if is_controlled:
            assert messages is not None
            core_idx = phys_layer - jnp.int32(CORE_START)
            z_mlp = _attn_res_mix(next_blocks, residual, weights.mlp_queries[phys_layer], after)[0]
            rows = mini_ctrl_mlp_norm_pallas(
                z_mlp,
                messages[3],
                weights.controllers.down_pairs,
                weights.controllers.gain_forget,
                weights.mlp_norm[phys_layer],
                core_idx=core_idx,
                use_pallas=use_pallas,
            )
        else:
            rows = attn_res_mix_norm_v3(
                next_blocks, after, residual,
                weights.mlp_queries[phys_layer],
                weights.mlp_norm[phys_layer],
                has_attn_res=True,
                squeeze_single=True,
                use_pallas=use_ar_pallas,
            )
        ids, rw = mini_router_pallas(
            rows, weights.router_w, weights.router_b,
            layer_idx=phys_layer, valid_tok=valid_tok, use_pallas=use_pallas,
        )
        moe_layer = phys_layer if is_nvfp4 else (phys_layer - jnp.int32(NUM_NVFP4_LAYERS))
        ffn = mini_ep4_moe_forward(
            rows, ids, rw,
            weights.nvfp4 if is_nvfp4 else weights.mxfp8,
            layer_idx=moe_layer,
            is_nvfp4=is_nvfp4,
            chip_rank=chip_rank,
            axis_name="tp",
            use_pallas=use_pallas,
        )
        ffn_c, new_mc = _static_sconv_1d(ffn, cm_s[visit], weights.mlp_sconv[phys_layer], n_valid)
        next_x = _round_bf16(residual + ffn_c.astype(jnp.float32))
        return (next_x, next_blocks), (kq, vq, ksc, vsc, new_kc, new_vc, new_ac, new_mc)

    def _global_step(
        cur_x, cur_blocks, bank,
        phys_layer, glob_idx, glob_visit_idx, visit, phys_block,
        *, is_controlled: bool, is_nvfp4: bool,
    ):
        after = phys_block + jnp.int32(1)
        messages = None
        if is_controlled:
            assert bank is not None
            core_idx = phys_layer - jnp.int32(CORE_START)
            messages = _cross_pass_messages(bank, weights.controllers.msg_queries[core_idx])
            mixed3 = _attn_res_mix(cur_blocks, cur_x, weights.global_attn_queries[glob_idx], after)
            qkv_norms = jnp.stack(
                [
                    weights.global_attn.q_norm[glob_idx],
                    weights.global_attn.k_norm[glob_idx],
                    weights.global_attn.v_norm[glob_idx],
                ],
                axis=0,
            )
            qkv_in = mini_ctrl_qkv_norm_pallas(
                mixed3,
                messages[:3],
                weights.controllers.down_pairs,
                weights.controllers.gain_forget,
                qkv_norms,
                core_idx=core_idx,
                use_pallas=use_pallas,
            )
            q_in, k_in, v_in = qkv_in[0], qkv_in[1], qkv_in[2]
        else:
            qkv_norms = jnp.stack(
                [
                    weights.global_attn.q_norm[glob_idx],
                    weights.global_attn.k_norm[glob_idx],
                    weights.global_attn.v_norm[glob_idx],
                ],
                axis=0,
            )
            qkv_in = attn_res_mix_norm_v3(
                cur_blocks, after, cur_x,
                weights.global_attn_queries[glob_idx],
                qkv_norms,
                has_attn_res=True,
                squeeze_single=False,
                use_pallas=use_ar_pallas,
            )
            q_in, k_in, v_in = qkv_in[0], qkv_in[1], qkv_in[2]

        qrg_s = bf16_dense_pallas_v3(q_in, w_glb_qrg, layer_idx=glob_idx, out_dtype=jnp.bfloat16, use_pallas=use_pallas)
        k_wd = bf16_dense_pallas_v3(k_in, w_glb_kwd, layer_idx=glob_idx, out_dtype=jnp.bfloat16, use_pallas=use_pallas)
        v_wd = bf16_dense_pallas_v3(v_in, w_glb_vwd, layer_idx=glob_idx, out_dtype=jnp.bfloat16, use_pallas=use_pallas)

        q_raw, gate, r_raw, sink = _split_qrg_s(qrg_s)

        k_raw = k_wd[:, :LOCAL_KV_DIM]
        k_dyn = k_wd[:, LOCAL_KV_DIM : LOCAL_KV_DIM + LOCAL_DYN_CONV_DIM].reshape(t_len, KV_HEADS_PER_CHIP, 4)
        v_raw = v_wd[:, :LOCAL_KV_DIM]
        v_dyn = v_wd[:, LOCAL_KV_DIM : LOCAL_KV_DIM + LOCAL_DYN_CONV_DIM].reshape(t_len, KV_HEADS_PER_CHIP, 4)

        k_c, new_kc = _dynamic_sconv_1d(k_raw, ck_s[visit], weights.global_attn.k_static_w[glob_idx], k_dyn, n_valid)
        v_c, new_vc = _dynamic_sconv_1d(v_raw, cv_s[visit], weights.global_attn.v_static_w[glob_idx], v_dyn, n_valid)
        k = _clip(k_c.reshape(t_len, KV_HEADS_PER_CHIP, HEAD_DIM), QK_L2_CLIP_THRESHOLD)
        v = _round_bf16(_rms(v_c.reshape(t_len, KV_HEADS_PER_CHIP, HEAD_DIM)))
        q = _clip(q_raw.reshape(t_len, Q_HEADS_PER_CHIP, HEAD_DIM), QK_L2_CLIP_THRESHOLD, weights.global_attn.q_clip_scale[glob_idx], tau_global)
        r = _clip(r_raw.reshape(t_len, Q_HEADS_PER_CHIP, D_REL), REL_L2_CLIP_THRESHOLD, weights.global_attn.r_clip_scale[glob_idx], tau_global)

        kq, vq, ksc, vsc = _quantize_kv_pair(k, v, kv_dtype)
        k_attn, v_attn = _dequantize_kv_for_attn(k, v, kq, vq, ksc, vsc, kv_dtype)

        y = chunked_prefill_attention_v3(
            q, r, sink, weights.global_attn.rel_proj_t[glob_idx],
            k_attn, v_attn,
            kv.k_pages, kv.v_pages, kv.k_scales, kv.v_scales,
            block_table, start_pos,
            is_swa=False, layer_idx=glob_visit_idx,
            use_pallas=use_pallas, gate=gate, n_valid_tokens=n_valid,
        ).reshape(t_len, LOCAL_Q_DIM)

        attn_out = _wo_tp4(y, weights.global_attn.wo, glob_idx, use_pallas=use_pallas)
        attn_c, new_ac = _static_sconv_1d(attn_out, ca_s[visit], weights.attn_sconv[phys_layer], n_valid)

        residual = cur_x.astype(jnp.float32) + attn_c.astype(jnp.float32)
        if is_controlled:
            assert messages is not None
            core_idx = phys_layer - jnp.int32(CORE_START)
            z_mlp = _attn_res_mix(cur_blocks, residual, weights.mlp_queries[phys_layer], after)[0]
            rows = mini_ctrl_mlp_norm_pallas(
                z_mlp,
                messages[3],
                weights.controllers.down_pairs,
                weights.controllers.gain_forget,
                weights.mlp_norm[phys_layer],
                core_idx=core_idx,
                use_pallas=use_pallas,
            )
        else:
            rows = attn_res_mix_norm_v3(
                cur_blocks, after, residual,
                weights.mlp_queries[phys_layer],
                weights.mlp_norm[phys_layer],
                has_attn_res=True,
                squeeze_single=True,
                use_pallas=use_ar_pallas,
            )
        ids, rw = mini_router_pallas(
            rows, weights.router_w, weights.router_b,
            layer_idx=phys_layer, valid_tok=valid_tok, use_pallas=use_pallas,
        )
        moe_layer = phys_layer if is_nvfp4 else (phys_layer - jnp.int32(NUM_NVFP4_LAYERS))
        ffn = mini_ep4_moe_forward(
            rows, ids, rw,
            weights.nvfp4 if is_nvfp4 else weights.mxfp8,
            layer_idx=moe_layer,
            is_nvfp4=is_nvfp4,
            chip_rank=chip_rank,
            axis_name="tp",
            use_pallas=use_pallas,
        )
        ffn_c, new_mc = _static_sconv_1d(ffn, cm_s[visit], weights.mlp_sconv[phys_layer], n_valid)
        next_x = _round_bf16(residual + ffn_c.astype(jnp.float32))
        return next_x, (kq, vq, ksc, vsc, new_kc, new_vc, new_ac, new_mc)

    x, blocks, swa_40, glob_8, conv_48, taps_3 = _run_48_visits_scanned(
        x, blocks, _local_step, _global_step, collect_taps=has_dspark,
    )

    # --- Bulk In-Place KV & ShortConv Pool Updates ---
    new_kv = _apply_prefill_kv_updates(
        kv, slot_id, positions, n_valid, block_table,
        swa_40[0], swa_40[1], swa_40[2], swa_40[3],
        glob_8[0], glob_8[1], glob_8[2], glob_8[3],
        conv_48[0], conv_48[1], conv_48[2], conv_48[3],
        use_pallas=use_pallas,
    )

    last_idx = jnp.clip(n_valid - jnp.int32(1), 0, t_len - 1)
    if has_dspark:
        assert dspark_weights is not None and dkv is not None and taps_3 is not None
        hidden_all = _attn_res_mix(blocks, x, weights.output_query, NUM_ATTN_RES_BLOCKS)[0]
        normed_all = _norm(hidden_all, weights.final_norm)  # (T, 2304) bf16 = tap 48
        taps4 = jnp.stack([taps_3[0], taps_3[1], taps_3[2], normed_all], axis=1)[None, ...]  # (1, T, 4, 2304)
        log_pages = jnp.clip(positions // PAGE_SIZE, 0, block_table.shape[0] - 1)
        phys_pages = block_table[log_pages][None, :]
        page_offs = (positions % PAGE_SIZE)[None, :]
        new_dkv = dspark_commit_tp4(
            dspark_weights,
            dkv,
            taps4,
            positions[None, :],
            slot_id.reshape(1),
            valid_tok[None, :],
            phys_pages,
            page_offs,
            use_pallas=use_pallas,
            prefill_block_table=block_table,
            prefill_start_pos=start_pos,
            prefill_n_valid=n_valid,
        )
    # Only a terminal chunk needs the vocabulary projection. Keep tap 48 and
    # both cache commits unconditional; readout is replicated across all chips.
    def project():
        return _unembed_tp4(
            blocks[:, last_idx, :][:, None, :],
            x[last_idx, :][None, :],
            weights.output_query,
            weights.final_norm,
            weights.unembed,
            return_logits=return_logits,
            normed_override=normed_all[last_idx, :][None, :] if has_dspark else None,
        )[0]

    def skip():
        if return_logits:
            vocab = min(UNPADDED_VOCAB_SIZE, weights.unembed.shape[0] * V5P_NUM_CHIPS)
            return jnp.zeros((vocab,), jnp.float32)
        return jnp.int32(0)

    out = lax.cond(readout, project, skip)
    if has_dspark:
        return out, new_kv, new_dkv
    return out, new_kv


def _apply_prefill_kv_updates(
    kv: MiniTP4KVCache,
    slot_id: jax.Array,
    positions: jax.Array,     # (T,) int32
    n_valid: jax.Array,       # () int32
    block_table: jax.Array,   # (max_pages,) int32
    swa_k: jax.Array,         # (40, T, 2, 128)
    swa_v: jax.Array,         # (40, T, 2, 128)
    swa_ksc: jax.Array,       # (40, T, 2)
    swa_vsc: jax.Array,       # (40, T, 2)
    glob_k: jax.Array,        # (8, T, 2, 128)
    glob_v: jax.Array,        # (8, T, 2, 128)
    glob_ksc: jax.Array,      # (8, T, 2)
    glob_vsc: jax.Array,      # (8, T, 2)
    k_conv_new: jax.Array,    # (48, 3, 256)
    v_conv_new: jax.Array,    # (48, 3, 256)
    attn_conv_new: jax.Array, # (48, 3, 2304)
    mlp_conv_new: jax.Array,  # (48, 3, 2304)
    *,
    use_pallas: bool | None = None,
) -> MiniTP4KVCache:
    t_len = int(positions.shape[0])
    idx = jnp.arange(t_len, dtype=jnp.int32)
    valid_all = idx < n_valid
    # For SWA ring (width 1024), only the last <=1024 valid tokens remain in window.
    valid_swa = valid_all & (idx >= jnp.maximum(jnp.int32(0), n_valid - jnp.int32(SLIDING_WINDOW_SIZE)))
    use_prefill_kv_pallas = (
        _should_use_pallas(use_pallas)
        and (kv.swa_k_ring.dtype == jnp.int8)
        and (kv.k_pages.dtype == jnp.int8)
    )

    # 1. SWA ring update (aliased in-place Pallas block-DMA for T>16 eliminates multi-GB XLA pool copies).
    if t_len <= 16:
        swa_k_5d = swa_k.transpose(0, 2, 1, 3)[:, None]
        swa_v_5d = swa_v.transpose(0, 2, 1, 3)[:, None]
        swa_ks_4d = swa_ksc.transpose(0, 2, 1)[:, None]
        swa_vs_4d = swa_vsc.transpose(0, 2, 1)[:, None]
        # update_swa_ring_v3 expects k_new_q: (L, B, H_kv, Q, D) and k_new_sc: (L, B, H_kv, Q).
        swa_kr, swa_vr, swa_ks, swa_vs, swa_rp = update_swa_ring_v3(
            kv.swa_k_ring, kv.swa_v_ring, kv.swa_k_sc, kv.swa_v_sc,
            swa_k_5d, swa_v_5d, swa_ks_4d, swa_vs_4d,
            slot_id.reshape(1), positions[None, :], valid_swa[None, :],
            swa_ring_pos=kv.swa_ring_pos, use_pallas=use_pallas,
        )
    elif use_prefill_kv_pallas:
        swa_kr, swa_vr, swa_ks, swa_vs, swa_rp = prefill_update_swa_ring_pallas(
            kv.swa_k_ring, kv.swa_v_ring, kv.swa_k_sc, kv.swa_v_sc, kv.swa_ring_pos,
            swa_k, swa_v, swa_ksc, swa_vsc,
            slot_id, positions[0], n_valid,
        )
    else:
        swa_k_5d = swa_k.transpose(0, 2, 1, 3)[:, None]
        swa_v_5d = swa_v.transpose(0, 2, 1, 3)[:, None]
        swa_ks_4d = swa_ksc.transpose(0, 2, 1)[:, None]
        swa_vs_4d = swa_vsc.transpose(0, 2, 1)[:, None]
        swa_kr, swa_vr, swa_ks, swa_vs, swa_rp = scatter_swa_ring_masked(
            kv.swa_k_ring, kv.swa_v_ring, kv.swa_k_sc, kv.swa_v_sc, kv.swa_ring_pos,
            swa_k_5d, swa_v_5d, swa_ks_4d, swa_vs_4d,
            slot_id.reshape(1), positions[None, :], valid_all[None, :],
            ring_size=SLIDING_WINDOW_SIZE,
        )

    # 2. Global KV page update (aliased in-place Pallas block-DMA for T>16 eliminates multi-GB pool copies).
    if t_len > 16 and use_prefill_kv_pallas:
        kp, vp, ks, vs = prefill_update_global_kv_pages_pallas(
            kv.k_pages, kv.v_pages, kv.k_scales, kv.v_scales,
            glob_k, glob_v, glob_ksc, glob_vsc,
            block_table, positions[0], n_valid,
        )
    else:
        log_pages = jnp.clip(positions // PAGE_SIZE, 0, block_table.shape[0] - 1)
        phys_pages = block_table[log_pages]
        page_offs = positions % PAGE_SIZE
        if t_len <= 256:
            kp, vp, ks, vs = update_global_kv_pages_v3(
                kv.k_pages, kv.v_pages, kv.k_scales, kv.v_scales,
                glob_k, glob_v, phys_pages, page_offs, valid_all,
                k_new_sc=glob_ksc, v_new_sc=glob_vsc, use_pallas=use_pallas,
            )
        else:
            kp, vp, ks, vs = scatter_global_kv_masked(
                kv.k_pages, kv.v_pages, kv.k_scales, kv.v_scales,
                glob_k, glob_v, glob_ksc, glob_vsc,
                phys_pages, page_offs, valid_all,
            )

    # 3. ShortConv 3->4 padded slot updates.
    def _pad4(arr3: jax.Array) -> jax.Array:
        return jnp.pad(arr3, ((0, 0), (0, 1), (0, 0)))  # (48, 4, C)

    slot_1 = slot_id.reshape(1)
    v_slot = (n_valid > 0).reshape(1)
    kc = update_shortconv_slots_v3(kv.k_conv, slot_1, _pad4(k_conv_new)[:, None], v_slot, use_pallas=use_pallas)
    vc = update_shortconv_slots_v3(kv.v_conv, slot_1, _pad4(v_conv_new)[:, None], v_slot, use_pallas=use_pallas)
    ac = update_shortconv_slots_v3(kv.attn_conv, slot_1, _pad4(attn_conv_new)[:, None], v_slot, use_pallas=use_pallas)
    mc = update_shortconv_slots_v3(kv.mlp_conv, slot_1, _pad4(mlp_conv_new)[:, None], v_slot, use_pallas=use_pallas)

    return MiniTP4KVCache(
        k_pages=kp, v_pages=vp, k_scales=ks, v_scales=vs,
        swa_k_ring=swa_kr, swa_v_ring=swa_vr, swa_k_sc=swa_ks, swa_v_sc=swa_vs, swa_ring_pos=swa_rp,
        k_conv=kc, v_conv=vc, attn_conv=ac, mlp_conv=mc,
    )


# ---------------------------------------------------------------------------
# Single-Step 48-Visit Batched Decode / Speculative Verify (B=1..32, Q=1..8)
# ---------------------------------------------------------------------------
def _static_sconv_batched(
    x: jax.Array,       # (B, Q, C) bf16
    past: jax.Array,    # (B, 3, C) bf16
    weight: jax.Array,  # (C, 4) bf16
    n_valid_b: jax.Array,  # (B,) int32
    *,
    return_new: bool = False,
) -> tuple[jax.Array, jax.Array]:
    fn = functools.partial(_static_sconv_1d, return_new=return_new)
    return jax.vmap(fn, in_axes=(0, 0, None, 0))(x, past, weight, n_valid_b)


def _dynamic_sconv_batched(
    x: jax.Array,         # (B, Q, C) bf16
    past: jax.Array,      # (B, 3, C) bf16
    static_w: jax.Array,  # (4, C) bf16
    dyn: jax.Array,       # (B, Q, H_kv, 4) bf16
    n_valid_b: jax.Array, # (B,) int32
    *,
    return_new: bool = False,
) -> tuple[jax.Array, jax.Array]:
    fn = functools.partial(_dynamic_sconv_1d, return_new=return_new)
    return jax.vmap(fn, in_axes=(0, 0, None, 0, 0))(x, past, static_w, dyn, n_valid_b)


def _run_mini_tp4_decode_visits(
    weights: MiniTP4Weights,
    kv: MiniTP4KVCache,
    token_ids: jax.Array,           # (B, Q) int32
    slot_ids: jax.Array,            # (B,) int32
    q_positions: jax.Array,         # (B, Q) int32
    seq_lens: jax.Array,            # (B,) int32 (prior sequence length before current Q tokens)
    block_tables: jax.Array,        # (B, max_pages) int32
    valid_mask: jax.Array,          # (B, Q) bool
    shared_prefix_pages: jax.Array, # () int32
    *,
    use_pallas: bool | None = None,
    collect_taps: bool = False,
    defer_conv: bool = False,
    consecutive_q_pos: bool = False,
):
    """Run embed + all 48 visits for decode/verify without scattering state.

    Deferred verify returns past and raw per-visit inputs separately. Only
    the stop-clamped acceptance count determines the next ShortConv lags.
    """
    bsz, q_len = int(token_ids.shape[0]), int(token_ids.shape[1])
    n_tok = bsz * q_len
    chip_rank = lax.axis_index("tp")
    kv_dtype = kv.k_pages.dtype
    eff_pallas = _should_use_pallas(use_pallas)
    pad_m1_to_8 = eff_pallas and (bsz == 1) and (q_len == 1) and (not defer_conv)
    eff_t = 8 if pad_m1_to_8 else n_tok
    use_ar_pallas = eff_pallas and (pad_m1_to_8 or n_tok >= 2)
    use_m1_swa = pad_m1_to_8 and (kv_dtype == jnp.int8)
    use_q8_swa = eff_pallas and (kv_dtype == jnp.int8) and (2 <= q_len <= 8)
    use_m1_post_conv = pad_m1_to_8
    use_q8_post_conv = eff_pallas and (2 <= q_len <= 8)
    unstack_conv = use_q8_post_conv and bsz == 1
    return_new = defer_conv or unstack_conv

    flat_ids = token_ids.reshape(n_tok)
    flat_valid = valid_mask.reshape(n_tok)
    flat_valid_r = jnp.pad(flat_valid, (0, 7), constant_values=False) if pad_m1_to_8 else flat_valid
    n_valid_b = jnp.sum(valid_mask.astype(jnp.int32), axis=1)  # (B,)

    flat_pos = q_positions.reshape(n_tok).astype(jnp.float32)
    tau_global = (
        jnp.float32(1.0)
        + jnp.float32(LOG_SCALING_ALPHA)
        * jnp.log(jnp.maximum(jnp.float32(1.0), (flat_pos + jnp.float32(1.0)) / jnp.float32(LOG_SCALING_N_FLOOR)))
    )[:, None, None]  # (B*Q, 1, 1)

    x = _embed_tp4(flat_ids, weights.embed, weights.embed_norm, chip_rank)  # (B*Q, 2304)
    if pad_m1_to_8:
        # Small's end-to-end M1 compact 8-sublane fast path: row 0 live, rows 1..7 zero;
        # compact `blocks (8, 2304)` activates `_attn_res_mix_norm_compact_m1_kernel` (72 KiB!).
        x = jnp.pad(x, ((0, 7), (0, 0)))
        blocks = jnp.zeros((8, HIDDEN_SIZE), dtype=jnp.bfloat16)
    else:
        blocks = jnp.zeros((NUM_ATTN_RES_BLOCKS, n_tok, HIDDEN_SIZE), dtype=jnp.bfloat16)

    batch_ring_pos = kv.swa_ring_pos[slot_ids]  # (B, 1024)
    # Hoist batched ShortConv history once outside loop (eliminates 48x per-layer slot gathers).
    ck_b = kv.k_conv[:, slot_ids, :3]     # (48, B, 3, 256)
    cv_b = kv.v_conv[:, slot_ids, :3]     # (48, B, 3, 256)
    ca_b = kv.attn_conv[:, slot_ids, :3]  # (48, B, 3, 2304)
    cm_b = kv.mlp_conv[:, slot_ids, :3]   # (48, B, 3, 2304)

    # Hoist padded SWA / Post-Conv metadata once per step for fused TPU Pallas kernels.
    ck_b_8 = cv_b_8 = ks_slot_8 = vs_slot_8 = valid_f32_m1 = None
    swa_ks_ro = swa_vs_ro = valid_8_bf16 = qp0_mod_w = None
    if use_q8_swa or unstack_conv:
        ck_b_8 = jnp.pad(ck_b, ((0, 0), (0, 0), (0, 5), (0, 0)))
        cv_b_8 = jnp.pad(cv_b, ((0, 0), (0, 0), (0, 5), (0, 0)))
    if use_m1_swa:
        ck_b_8 = jnp.pad(ck_b[:, 0], ((0, 0), (0, 5), (0, 0)))  # (48, 8, 256)
        cv_b_8 = jnp.pad(cv_b[:, 0], ((0, 0), (0, 5), (0, 0)))
        ks_slot_8 = jnp.broadcast_to(kv.swa_k_sc[:, slot_ids[0], :, None, :], (NUM_LOCAL_VISITS, KV_HEADS_PER_CHIP, 8, SLIDING_WINDOW_SIZE))
        vs_slot_8 = jnp.broadcast_to(kv.swa_v_sc[:, slot_ids[0], :, None, :], (NUM_LOCAL_VISITS, KV_HEADS_PER_CHIP, 8, SLIDING_WINDOW_SIZE))
        rp0 = batch_ring_pos[0]
        qp0 = q_positions[0, 0]
        v1d = (rp0 >= 0) & (rp0 < qp0) & ((qp0 - rp0) < SLIDING_WINDOW_SIZE)
        valid_f32_m1 = jnp.broadcast_to(v1d.astype(jnp.float32)[None, :], (8, SLIDING_WINDOW_SIZE))
    elif use_q8_swa:
        swa_ks_ro = jnp.broadcast_to(kv.swa_k_sc[:, slot_ids, :, None, :], (NUM_LOCAL_VISITS, bsz, KV_HEADS_PER_CHIP, 8, SLIDING_WINDOW_SIZE))
        swa_vs_ro = jnp.broadcast_to(kv.swa_v_sc[:, slot_ids, :, None, :], (NUM_LOCAL_VISITS, bsz, KV_HEADS_PER_CHIP, 8, SLIDING_WINDOW_SIZE))
        q_min = q_positions[:, :1]  # (B, 1)
        q_i8 = q_min + jnp.arange(8, dtype=jnp.int32)[None, :]  # (B, 8)
        v_bq = (
            (batch_ring_pos[:, None, :] >= 0)
            & (batch_ring_pos[:, None, :] < q_min[:, :, None])
            & ((q_i8[:, :, None] - batch_ring_pos[:, None, :]) < SLIDING_WINDOW_SIZE)
        )
        valid_8_bf16 = v_bq.astype(jnp.bfloat16)
        qp0_mod_w = q_positions[:, 0] % SLIDING_WINDOW_SIZE

    ca_b_8 = cm_b_8 = None
    if use_m1_post_conv:
        ca_b_8 = jnp.pad(ca_b[:, 0], ((0, 0), (0, 5), (0, 0)))  # (48, 8, 2304)
        cm_b_8 = jnp.pad(cm_b[:, 0], ((0, 0), (0, 5), (0, 0)))
    elif use_q8_post_conv:
        ca_b_8 = jnp.pad(ca_b, ((0, 0), (0, 0), (0, 5), (0, 0)))  # (48, B, 8, 2304)
        cm_b_8 = jnp.pad(cm_b, ((0, 0), (0, 0), (0, 5), (0, 0)))

    w_loc_qkv = weights.local_attn.qkvgr_gs[:, 0]  # (20, 2304, 2176)
    w_glb_qrg = weights.global_attn.qrg_s[:, 0]    # (4, 2304, 1664)
    w_glb_kwd = weights.global_attn.k_wd[:, 0]     # (4, 2304, 384)
    w_glb_vwd = weights.global_attn.v_wd[:, 0]     # (4, 2304, 384)

    fuse_control = eff_pallas and bsz == 1 and 1 <= q_len <= 8
    fuse_b1_q8 = eff_pallas and bsz == 1 and 2 <= q_len <= 8
    unstack_kv = fuse_b1_q8 and (kv_dtype == jnp.int8)
    use_fused_router_moe = eff_pallas and (n_tok <= 8) and (int(weights.router_w.shape[-1]) == 128)
    router_b_8 = (
        jnp.broadcast_to(weights.router_b[:, None, :].astype(jnp.float32), (weights.router_b.shape[0], 8, 128))
        if use_fused_router_moe
        else None
    )
    valid_tok_8 = (
        jnp.pad(
            flat_valid_r.astype(jnp.int32),
            (0, max(0, 8 - int(flat_valid_r.shape[0]))),
            constant_values=0,
        )
        if use_fused_router_moe
        else None
    )
    nvfp4_recip_all = (
        jnp.stack(
            [
                jnp.float32(1.0) / (jnp.float32(1536.0) * weights.nvfp4.w13_denom.astype(jnp.float32)),
                jnp.float32(1.0) / (jnp.float32(1536.0) * weights.nvfp4.w2_denom.astype(jnp.float32)),
            ],
            axis=-1,
        )
        if use_fused_router_moe
        else None
    )
    ck_b_8_2d = ck_b_8[:, 0] if (fuse_b1_q8 and ck_b_8 is not None) else None
    cv_b_8_2d = cv_b_8[:, 0] if (fuse_b1_q8 and cv_b_8 is not None) else None
    ca_b_8_2d = ca_b_8[:, 0] if (fuse_b1_q8 and ca_b_8 is not None) else None
    cm_b_8_2d = cm_b_8[:, 0] if (fuse_b1_q8 and cm_b_8 is not None) else None
    global_qkv_norms_all = jnp.stack(
        [weights.global_attn.q_norm, weights.global_attn.k_norm, weights.global_attn.v_norm],
        axis=1,
    )  # (4, 3, 2304) bf16
    mlp_queries_3d = weights.mlp_queries[:, None, :] if fuse_b1_q8 else None
    mlp_norm_f32_3d = weights.mlp_norm.astype(jnp.float32)[:, None, :] if fuse_b1_q8 else None
    loc_attn_queries_3d = weights.local_attn_queries[:, None, :] if fuse_b1_q8 else None
    loc_attn_norm_f32_3d = weights.local_attn.attn_norm.astype(jnp.float32)[:, None, :] if fuse_b1_q8 else None
    glb_attn_queries_4d = weights.global_attn_queries[:, :, None, :] if fuse_b1_q8 else None
    glb_attn_norm_f32_4d = global_qkv_norms_all.astype(jnp.float32)[:, :, None, :] if fuse_b1_q8 else None
    use_global_prep_q8 = fuse_b1_q8 and (kv_dtype == jnp.int8)
    use_global_prep_cs = use_global_prep_q8 and unstack_kv and consecutive_q_pos
    glb_k_st_8 = glb_v_st_8 = glb_q_clip_8 = glb_r_clip_8 = tau_8_128 = None
    glb_rbw8_all = glb_rbw_pad_rev_T_all = None
    if use_global_prep_q8:
        glb_k_st_8 = jnp.pad(weights.global_attn.k_static_w.astype(jnp.float32), ((0, 0), (0, 4), (0, 0)))
        glb_v_st_8 = jnp.pad(weights.global_attn.v_static_w.astype(jnp.float32), ((0, 0), (0, 4), (0, 0)))
        glb_q_clip_8 = jnp.pad(
            weights.global_attn.q_clip_scale.astype(jnp.bfloat16).astype(jnp.float32),
            ((0, 0), (0, 2), (0, 0)),
        )
        glb_r_clip_8 = jnp.pad(
            weights.global_attn.r_clip_scale.astype(jnp.bfloat16).astype(jnp.float32),
            ((0, 0), (0, 2), (0, HEAD_DIM - D_REL)),
        )
        tau_col = jnp.pad(tau_global[:, 0, :], ((0, 8 - n_tok), (0, 0))) if n_tok < 8 else tau_global[:, 0, :]
        tau_8_128 = jnp.broadcast_to(tau_col, (8, HEAD_DIM))
        if use_global_prep_cs:
            glb_rbw8_all = jnp.pad(
                weights.global_attn.rel_proj_t[:, :8, :].astype(jnp.bfloat16),
                ((0, 0), (0, 0), (0, HEAD_DIM - D_REL)),
            )
            glb_rbw_pad_rev_T_all = jnp.pad(
                weights.global_attn.rel_proj_t.astype(jnp.bfloat16)[:, ::-1, :].swapaxes(1, 2),
                ((0, 0), (0, 0), (2048, 4096)),
            )

    def _finish_mlp_b1_q8(residual_2d, ffn_f32, cur_blocks, visit, phys_layer, next_attn_spec):
        assert cm_b_8_2d is not None
        if next_attn_spec is None:
            next_x, new_mc = post_conv_res_2d_pallas(
                residual_2d, ffn_f32, cm_b_8_2d, weights.mlp_sconv_8,
                visit=visit, phys_layer=phys_layer, add_residual=True,
            )
            return next_x, None, new_mc
        n_kind, n_phys_layer, n_idx, n_count, n_ctrl, n_bank = next_attn_spec
        if n_kind == "local":
            n_q = loc_attn_queries_3d
            n_nw = loc_attn_norm_f32_3d
        else:
            n_q = glb_attn_queries_4d
            n_nw = glb_attn_norm_f32_4d
        if n_ctrl:
            next_x, next_qkv_in, new_mc, _ = post_conv_controlled_norm_q8_pallas(
                residual_2d, ffn_f32, cm_b_8_2d, weights.mlp_sconv_8,
                cur_blocks, n_bank, n_q, n_nw, weights.controllers,
                visit=visit, phys_layer=phys_layer,
                core_idx=n_phys_layer - CORE_START, count=n_count,
                add_residual=True, mlp=False, q_idx=n_idx,
            )
        else:
            next_x, next_qkv_in, new_mc, _ = post_conv_norm_q8_pallas(
                residual_2d, ffn_f32, cm_b_8_2d, weights.mlp_sconv_8,
                cur_blocks, n_q, n_nw,
                visit=visit, phys_layer=phys_layer, count=n_count,
                add_residual=True, q_idx=n_idx,
            )
        return next_x, next_qkv_in, new_mc

    def _controlled_qkv(cur_blocks, cur_x, bank, query, norm_w, phys_layer, before):
        # Only passes 1 and 2 of the core are controlled (never visit zero).
        core = phys_layer - CORE_START
        ctrl = weights.controllers
        if fuse_control:
            return controlled_norm_pallas(
                cur_blocks, cur_x, bank, query, norm_w, ctrl, core_idx=core, count=before,
            ), None

        messages = _cross_pass_messages(bank, ctrl.msg_queries[core])
        mixed = _attn_res_mix(cur_blocks, cur_x, query, before)
        qkv = mini_ctrl_qkv_norm_pallas(
            jnp.broadcast_to(mixed, (3, eff_t, HIDDEN_SIZE)),
            messages[:3], ctrl.down_pairs, ctrl.gain_forget,
            jnp.broadcast_to(norm_w, (3, HIDDEN_SIZE)),
            core_idx=core, use_pallas=use_pallas,
        )
        return qkv, messages[3]

    def _mlp_rows(blocks, residual, bank, message, phys_layer, after):
        query = weights.mlp_queries[phys_layer]
        norm_w = weights.mlp_norm[phys_layer]
        if bank is None:
            return attn_res_mix_norm_v3(
                blocks, after, residual, query, norm_w,
                has_attn_res=True, squeeze_single=True, use_pallas=use_ar_pallas,
            )
        core = phys_layer - CORE_START
        ctrl = weights.controllers
        if fuse_control:
            return controlled_norm_pallas(
                blocks, residual, bank, query, norm_w, ctrl, core_idx=core, count=after, mlp=True,
            )
        return mini_ctrl_mlp_norm_pallas(
            _attn_res_mix(blocks, residual, query, after)[0],
            message, ctrl.down_pairs, ctrl.gain_forget, norm_w,
            core_idx=core, use_pallas=use_pallas,
        )

    def _apply_post_conv_attn(cur_x, attn_out, visit, phys_layer, is_block_start):
        if use_m1_post_conv:
            assert ca_b_8 is not None
            # Under `pad_m1_to_8`, `cur_x` and `attn_out` are ALREADY `(8, 2304)` (zero pad/slice!).
            if isinstance(is_block_start, bool):
                r_in = jnp.zeros((8, HIDDEN_SIZE), jnp.bfloat16) if is_block_start else cur_x
                res_8, ac8 = post_conv_res_m1_pallas_v3(
                    r_in, attn_out, ca_b_8, weights.attn_sconv_8,
                    layer_idx=visit, w_idx=phys_layer, add_residual=(not is_block_start),
                )
            else:
                r_in = jnp.where(is_block_start, jnp.zeros((8, HIDDEN_SIZE), jnp.bfloat16), cur_x)
                res_8, ac8 = post_conv_res_m1_pallas_v3(
                    r_in, attn_out, ca_b_8, weights.attn_sconv_8,
                    layer_idx=visit, w_idx=phys_layer, add_residual=True,
                )
            return res_8, res_8, ac8[:3][None]
        if use_q8_post_conv:
            assert ca_b_8 is not None
            attn_bq = attn_out.reshape(bsz, q_len, HIDDEN_SIZE)
            cur_bq = cur_x.reshape(bsz, q_len, HIDDEN_SIZE)
            if isinstance(is_block_start, bool):
                res_bq = post_conv_res_q8_pallas_v3(
                    cur_bq, attn_bq, ca_b_8, weights.attn_sconv_8,
                    layer_idx=visit, w_idx=phys_layer, add_residual=(not is_block_start),
                )
            else:
                r_in = jnp.where(is_block_start, jnp.zeros_like(cur_bq), cur_bq)
                res_bq = post_conv_res_q8_pallas_v3(
                    r_in, attn_bq, ca_b_8, weights.attn_sconv_8,
                    layer_idx=visit, w_idx=phys_layer, add_residual=True,
                )
            new_ac = attn_bq if return_new else _slice_past3_batched(
                jnp.concatenate([ca_b[visit], attn_bq], axis=1), n_valid_b,
            )
            return res_bq.reshape(n_tok, HIDDEN_SIZE), res_bq, new_ac
        attn_c, new_ac = _static_sconv_batched(
            attn_out.reshape(bsz, q_len, HIDDEN_SIZE),
            ca_b[visit],
            weights.attn_sconv[phys_layer],
            n_valid_b,
            return_new=return_new,
        )
        attn_f32 = attn_c.reshape(n_tok, HIDDEN_SIZE).astype(jnp.float32)
        if isinstance(is_block_start, bool):
            res_f32 = attn_f32 if is_block_start else (cur_x.astype(jnp.float32) + attn_f32)
        else:
            res_f32 = jnp.where(is_block_start, attn_f32, cur_x.astype(jnp.float32) + attn_f32)
        return res_f32, res_f32, new_ac

    def _apply_post_conv_mlp(res_carry, ffn, visit, phys_layer):
        if use_m1_post_conv:
            assert cm_b_8 is not None
            # Under `pad_m1_to_8`, `res_carry` and `ffn` are ALREADY `(8, 2304)` (zero pad/slice!).
            nx_8, mc8 = post_conv_res_m1_pallas_v3(
                res_carry, ffn, cm_b_8, weights.mlp_sconv_8,
                layer_idx=visit, w_idx=phys_layer, add_residual=True,
            )
            return nx_8, mc8[:3][None]
        if use_q8_post_conv:
            assert cm_b_8 is not None
            ffn_bq = ffn.reshape(bsz, q_len, HIDDEN_SIZE)
            nx_bq = post_conv_res_q8_pallas_v3(
                res_carry, ffn_bq, cm_b_8, weights.mlp_sconv_8,
                layer_idx=visit, w_idx=phys_layer, add_residual=True,
            )
            new_mc = ffn_bq if return_new else _slice_past3_batched(
                jnp.concatenate([cm_b[visit], ffn_bq], axis=1), n_valid_b,
            )
            return nx_bq.reshape(n_tok, HIDDEN_SIZE), new_mc
        ffn_c, new_mc = _static_sconv_batched(
            ffn.reshape(bsz, q_len, HIDDEN_SIZE),
            cm_b[visit],
            weights.mlp_sconv[phys_layer],
            n_valid_b,
            return_new=return_new,
        )
        return _round_bf16(res_carry + ffn_c.reshape(n_tok, HIDDEN_SIZE).astype(jnp.float32)), new_mc

    def _local_step(
        cur_x, cur_blocks, bank,
        phys_layer, loc_idx, swa_visit, visit, phys_block,
        is_block_start, is_visit0,
        *, is_controlled: bool, is_nvfp4: bool,
        precomputed_qkv_in=None,
        next_attn_spec=None,
    ):
        if isinstance(is_block_start, bool):
            before = phys_block if is_block_start else (phys_block + 1)
            after = phys_block + 1
        else:
            before = jnp.where(is_block_start, phys_block, phys_block + jnp.int32(1))
            after = phys_block + jnp.int32(1)
        mlp_message = None
        if precomputed_qkv_in is not None:
            if is_controlled:
                proj = bf16_dense_pallas_v3(
                    precomputed_qkv_in, w_loc_qkv, layer_idx=loc_idx, controlled_qkv=True, use_pallas=use_pallas,
                )
            else:
                proj = bf16_dense_pallas_v3(
                    precomputed_qkv_in, w_loc_qkv, layer_idx=loc_idx, out_dtype=jnp.bfloat16, use_pallas=use_pallas,
                )
        elif is_controlled:
            qkv_in, mlp_message = _controlled_qkv(
                cur_blocks, cur_x, bank, weights.local_attn_queries[loc_idx],
                weights.local_attn.attn_norm[loc_idx], phys_layer, before,
            )
            proj = bf16_dense_pallas_v3(
                qkv_in, w_loc_qkv, layer_idx=loc_idx, controlled_qkv=True, use_pallas=use_pallas,
            )
        else:
            has_ar = (not is_visit0) if isinstance(is_visit0, bool) else (~is_visit0)
            q_in = attn_res_mix_norm_v3(
                cur_blocks, before, cur_x,
                weights.local_attn_queries[loc_idx],
                weights.local_attn.attn_norm[loc_idx],
                has_attn_res=has_ar,
                squeeze_single=True,
                use_pallas=use_ar_pallas,
            )
            proj = bf16_dense_pallas_v3(
                q_in, w_loc_qkv, layer_idx=loc_idx, out_dtype=jnp.bfloat16, use_pallas=use_pallas,
            )

        swa_wo_partial = None
        if use_m1_swa:
            assert proj is not None and ck_b_8 is not None and cv_b_8 is not None
            assert ks_slot_8 is not None and vs_slot_8 is not None and valid_f32_m1 is not None
            # Under `pad_m1_to_8`, `proj` is ALREADY `(8, 2176)` and `gated_8` stays `(8, 768)`!
            gated_8, kq_h, vq_h, kvsc_h, kwin_8, vwin_8 = mini_swa_fused_m1_pallas(
                proj,
                ck_b_8, cv_b_8,
                weights.local_attn.k_sconv_8, weights.local_attn.v_sconv_8,
                weights.local_attn.q_clip_8, weights.local_attn.r_clip_8,
                weights.local_attn.rel_bias_rev_t,
                kv.swa_k_ring, kv.swa_v_ring,
                ks_slot_8, vs_slot_8, valid_f32_m1, q_positions,
                swa_idx=swa_visit, loc_idx=loc_idx, layer_idx=visit, slot_id=slot_ids[0],
            )
            y = gated_8
            # Native (B, H, Q, D) / (B, H, Q) layout matching update_swa_ring_v3 directly (zero transpose).
            kq = kq_h[:, 0, :][None, :, None, :]
            vq = vq_h[:, 0, :][None, :, None, :]
            ksc = kvsc_h[:, 0, 0][None, :, None]
            vsc = kvsc_h[:, 0, 1][None, :, None]
            new_kc = kwin_8[:3][None]
            new_vc = vwin_8[:3][None]
        elif use_q8_swa:
            assert proj is not None and ck_b_8 is not None and cv_b_8 is not None
            assert swa_ks_ro is not None and swa_vs_ro is not None and valid_8_bf16 is not None and qp0_mod_w is not None
            proj_bq = proj.reshape(bsz, q_len, -1)
            if unstack_kv:
                out0_swa, kq, vq, kvsc_raw = mini_swa_fused_q8_pallas(
                    proj_bq, ck_b_8, cv_b_8,
                    weights.local_attn.k_sconv_8, weights.local_attn.v_sconv_8,
                    weights.local_attn.q_clip_8, weights.local_attn.r_clip_8,
                    weights.local_attn.rel_bias_rev_t,
                    kv.swa_k_ring, kv.swa_v_ring,
                    swa_ks_ro, swa_vs_ro, valid_8_bf16, slot_ids, qp0_mod_w,
                    swa_idx=swa_visit, loc_idx=loc_idx, layer_idx=visit,
                    wo_all=weights.local_attn.wo,
                    return_raw_kvsc=True,
                )
                ksc = kvsc_raw
                vsc = kvsc_raw
                swa_wo_partial = out0_swa[0]
                y = None
                # Pass full packed `proj` directly to `accepted_conv_pallas` (zero HBM slice!).
                new_kc = proj
                new_vc = proj
            else:
                out0_swa, kq_bhqd, vq_bhqd, ks_bhq, vs_bhq = mini_swa_fused_q8_pallas(
                    proj_bq, ck_b_8, cv_b_8,
                    weights.local_attn.k_sconv_8, weights.local_attn.v_sconv_8,
                    weights.local_attn.q_clip_8, weights.local_attn.r_clip_8,
                    weights.local_attn.rel_bias_rev_t,
                    kv.swa_k_ring, kv.swa_v_ring,
                    swa_ks_ro, swa_vs_ro, valid_8_bf16, slot_ids, qp0_mod_w,
                    swa_idx=swa_visit, loc_idx=loc_idx, layer_idx=visit,
                    wo_all=weights.local_attn.wo if fuse_b1_q8 else None,
                )
                if fuse_b1_q8:
                    swa_wo_partial = out0_swa[0]
                    y = None
                else:
                    y = out0_swa.reshape(n_tok, LOCAL_Q_DIM)
                # Keep native (B, H, Q, D) / (B, H, Q) layout (eliminates 160 double-transposes!).
                kq, vq, ksc, vsc = kq_bhqd, vq_bhqd, ks_bhq, vs_bhq
                if fuse_b1_q8:
                    new_kc = proj
                    new_vc = proj
                else:
                    k_raw = proj[:, MINI_GLOBAL_QRGS_COLS : MINI_GLOBAL_QRGS_COLS + LOCAL_KV_DIM]
                    v_raw = proj[:, MINI_GLOBAL_QRGS_COLS + LOCAL_KV_DIM :]
                    new_kc = k_raw.reshape(bsz, q_len, LOCAL_KV_DIM)
                    new_vc = v_raw.reshape(bsz, q_len, LOCAL_KV_DIM)
                    if not return_new:
                        new_kc = _slice_past3_batched(jnp.concatenate([ck_b[visit], new_kc], axis=1), n_valid_b)
                        new_vc = _slice_past3_batched(jnp.concatenate([cv_b[visit], new_vc], axis=1), n_valid_b)
        else:
            qrg_s = proj[:, :MINI_GLOBAL_QRGS_COLS]
            k_raw = proj[:, MINI_GLOBAL_QRGS_COLS : MINI_GLOBAL_QRGS_COLS + LOCAL_KV_DIM]
            v_raw = proj[:, MINI_GLOBAL_QRGS_COLS + LOCAL_KV_DIM :]
            qrg_use = qrg_s[:1] if pad_m1_to_8 else qrg_s
            k_use = k_raw[:1] if pad_m1_to_8 else k_raw
            v_use = v_raw[:1] if pad_m1_to_8 else v_raw
            q_raw, gate, r_raw, sink = _split_qrg_s(qrg_use)
            k_c, new_kc = _static_sconv_batched(
                k_use.reshape(bsz, q_len, LOCAL_KV_DIM),
                ck_b[visit],
                weights.local_attn.k_sconv[loc_idx],
                n_valid_b,
                return_new=return_new,
            )
            v_c, new_vc = _static_sconv_batched(
                v_use.reshape(bsz, q_len, LOCAL_KV_DIM),
                cv_b[visit],
                weights.local_attn.v_sconv[loc_idx],
                n_valid_b,
                return_new=return_new,
            )
            k = _clip(k_c.reshape(bsz, q_len, KV_HEADS_PER_CHIP, HEAD_DIM), QK_L2_CLIP_THRESHOLD)
            v = _round_bf16(_rms(v_c.reshape(bsz, q_len, KV_HEADS_PER_CHIP, HEAD_DIM)))
            q = _clip(q_raw.reshape(bsz, q_len, Q_HEADS_PER_CHIP, HEAD_DIM), QK_L2_CLIP_THRESHOLD, weights.local_attn.q_clip_scale[loc_idx])
            r = _clip(r_raw.reshape(bsz, q_len, Q_HEADS_PER_CHIP, D_REL), REL_L2_CLIP_THRESHOLD, weights.local_attn.r_clip_scale[loc_idx])

            kq_q, vq_q, ksc_q, vsc_q = _quantize_kv_pair(k, v, kv_dtype)
            k_attn, v_attn = _dequantize_kv_for_attn(k, v, kq_q, vq_q, ksc_q, vsc_q, kv_dtype)

            y = _swa_attend(
                q, r, sink.reshape(bsz, q_len, Q_HEADS_PER_CHIP),
                weights.local_attn.rel_proj_t[loc_idx],
                kv.swa_k_ring[swa_visit, slot_ids],
                kv.swa_v_ring[swa_visit, slot_ids],
                kv.swa_k_sc[swa_visit, slot_ids],
                kv.swa_v_sc[swa_visit, slot_ids],
                batch_ring_pos, q_positions, k_attn, v_attn, gate.reshape(bsz, q_len, LOCAL_Q_DIM),
                use_pallas=use_pallas,
            ).reshape(n_tok, LOCAL_Q_DIM)
            if pad_m1_to_8:
                y = jnp.pad(y, ((0, 7), (0, 0)))
            kq = kq_q.transpose(0, 2, 1, 3)
            vq = vq_q.transpose(0, 2, 1, 3)
            ksc = ksc_q.transpose(0, 2, 1)
            vsc = vsc_q.transpose(0, 2, 1)
            if fuse_b1_q8:
                new_kc = new_kc[0]
                new_vc = new_vc[0]

        moe_layer = (
            phys_layer
            if is_nvfp4
            else (phys_layer - NUM_NVFP4_LAYERS if isinstance(phys_layer, int) else phys_layer - jnp.int32(NUM_NVFP4_LAYERS))
        )

        if fuse_b1_q8:
            assert ca_b_8_2d is not None and router_b_8 is not None and valid_tok_8 is not None
            if swa_wo_partial is not None:
                attn_f32 = lax.psum(swa_wo_partial, axis_name="tp")
            else:
                attn_f32 = _wo_tp4(y, weights.local_attn.wo, loc_idx, use_pallas=use_pallas, return_f32=True)
            if is_controlled:
                residual, rows, new_ac, blk_val = post_conv_controlled_norm_q8_pallas(
                    cur_x, attn_f32, ca_b_8_2d, weights.attn_sconv_8,
                    cur_blocks, bank, mlp_queries_3d, mlp_norm_f32_3d,
                    weights.controllers,
                    visit=visit, phys_layer=phys_layer,
                    core_idx=phys_layer - CORE_START, count=after,
                    add_residual=(not is_block_start), mlp=True,
                    is_block_start=is_block_start, block_slot=phys_block, q_idx=phys_layer,
                )
            else:
                residual, rows, new_ac, blk_val = post_conv_norm_q8_pallas(
                    cur_x, attn_f32, ca_b_8_2d, weights.attn_sconv_8,
                    cur_blocks, mlp_queries_3d, mlp_norm_f32_3d,
                    visit=visit, phys_layer=phys_layer, count=after,
                    add_residual=(not is_block_start),
                    is_block_start=is_block_start, block_slot=phys_block, q_idx=phys_layer,
                )
            next_blocks = cur_blocks.at[phys_block].set(blk_val) if is_block_start else cur_blocks
            ffn_f32 = mini_ep4_router_moe_forward(
                rows, weights.router_w, router_b_8, valid_tok_8,
                weights.nvfp4 if is_nvfp4 else weights.mxfp8,
                router_layer_idx=phys_layer, moe_layer_idx=moe_layer,
                is_nvfp4=is_nvfp4, chip_rank=chip_rank, n_tok=n_tok,
                axis_name="tp", return_padded8=False, return_f32=True,
                recip_pair=(nvfp4_recip_all[moe_layer] if (is_nvfp4 and nvfp4_recip_all is not None) else None),
                use_pallas=use_pallas,
            )
            next_x, next_qkv_in, new_mc = _finish_mlp_b1_q8(
                residual, ffn_f32, next_blocks, visit, phys_layer, next_attn_spec,
            )
            return (next_x, next_blocks, next_qkv_in), (kq, vq, ksc, vsc, new_kc, new_vc, new_ac, new_mc)

        attn_out = _wo_tp4(y, weights.local_attn.wo, loc_idx, use_pallas=use_pallas)

        blk_val = _round_bf16(_rms(cur_x[0:1]))[0] if pad_m1_to_8 else _round_bf16(_rms(cur_x))
        if isinstance(is_block_start, bool):
            next_blocks = cur_blocks.at[phys_block].set(blk_val) if is_block_start else cur_blocks
        else:
            next_blocks = jnp.where(
                is_block_start, cur_blocks.at[phys_block].set(blk_val), cur_blocks
            )
        residual, res_carry, new_ac = _apply_post_conv_attn(cur_x, attn_out, visit, phys_layer, is_block_start)

        rows = _mlp_rows(next_blocks, residual, bank, mlp_message, phys_layer, after)
        if use_fused_router_moe:
            assert router_b_8 is not None and valid_tok_8 is not None
            ffn = mini_ep4_router_moe_forward(
                rows, weights.router_w, router_b_8, valid_tok_8,
                weights.nvfp4 if is_nvfp4 else weights.mxfp8,
                router_layer_idx=phys_layer, moe_layer_idx=moe_layer,
                is_nvfp4=is_nvfp4, chip_rank=chip_rank, n_tok=n_tok,
                axis_name="tp", return_padded8=pad_m1_to_8, return_f32=False,
                recip_pair=(nvfp4_recip_all[moe_layer] if (is_nvfp4 and nvfp4_recip_all is not None) else None),
                use_pallas=use_pallas,
            )
        else:
            ids, rw = mini_router_pallas(
                rows, weights.router_w, weights.router_b,
                layer_idx=phys_layer, valid_tok=flat_valid_r, use_pallas=use_pallas,
            )
            ffn = mini_ep4_moe_forward(
                rows,
                ids[:1] if pad_m1_to_8 else ids,
                rw[:1] if pad_m1_to_8 else rw,
                weights.nvfp4 if is_nvfp4 else weights.mxfp8,
                layer_idx=moe_layer,
                is_nvfp4=is_nvfp4,
                chip_rank=chip_rank,
                axis_name="tp",
                return_padded8=pad_m1_to_8,
                use_pallas=use_pallas,
            )
        next_x, new_mc = _apply_post_conv_mlp(res_carry, ffn, visit, phys_layer)
        return (next_x, next_blocks), (kq, vq, ksc, vsc, new_kc, new_vc, new_ac, new_mc)

    def _global_step(
        cur_x, cur_blocks, bank,
        phys_layer, glob_idx, glob_visit_idx, visit, phys_block,
        *, is_controlled: bool, is_nvfp4: bool,
        precomputed_qkv_in=None,
        next_attn_spec=None,
    ):
        after = (phys_block + 1) if isinstance(phys_block, int) else (phys_block + jnp.int32(1))
        mlp_message = None
        if precomputed_qkv_in is not None:
            qkv_in = precomputed_qkv_in
        else:
            qkv_norms = global_qkv_norms_all[glob_idx]
            if is_controlled:
                qkv_in, mlp_message = _controlled_qkv(
                    cur_blocks, cur_x, bank, weights.global_attn_queries[glob_idx],
                    qkv_norms, phys_layer, after,
                )
            else:
                qkv_in = attn_res_mix_norm_v3(
                    cur_blocks, after, cur_x,
                    weights.global_attn_queries[glob_idx],
                    qkv_norms,
                    has_attn_res=True,
                    squeeze_single=False,
                    use_pallas=use_ar_pallas,
                )

        qrg_s, k_wd, v_wd = mini_global_qkv_dense_pallas(
            qkv_in, w_glb_qrg, w_glb_kwd, w_glb_vwd, layer_idx=glob_idx, use_pallas=use_pallas,
        )

        glb_wo_partial = None
        if use_global_prep_cs:
            assert ck_b_8_2d is not None and cv_b_8_2d is not None
            assert glb_k_st_8 is not None and glb_v_st_8 is not None
            assert glb_q_clip_8 is not None and glb_r_clip_8 is not None and tau_8_128 is not None
            assert glb_rbw8_all is not None and glb_rbw_pad_rev_T_all is not None
            hb_cs, gk, gv, gkvsc_raw = mini_global_qkv_prep_cs_q8_pallas(
                qrg_s, k_wd, v_wd, ck_b_8_2d, cv_b_8_2d,
                glb_k_st_8, glb_v_st_8, glb_q_clip_8, glb_r_clip_8, tau_8_128, glb_rbw8_all,
                visit=visit, glob_idx=glob_idx,
            )
            gks = gkvsc_raw
            gvs = gkvsc_raw
            sink = qrg_s[:, 2 * LOCAL_Q_DIM + LOCAL_R_DIM : 2 * LOCAL_Q_DIM + LOCAL_R_DIM + Q_HEADS_PER_CHIP]
            # Pass raw `k_wd`/`v_wd` (384 cols, offset 0) directly to `accepted_conv_pallas` (zero HBM slice!).
            new_kc = k_wd
            new_vc = v_wd
            q_hb_dummy = hb_cs[0].reshape(1, q_len, Q_HEADS_PER_CHIP, HEAD_DIM)
            r_hb_dummy = hb_cs[1].reshape(1, q_len, Q_HEADS_PER_CHIP, D_REL)
            out_hb = global_paged_attention_concurrent_v4(
                q_hb_dummy, r_hb_dummy, sink.reshape(bsz, q_len, Q_HEADS_PER_CHIP),
                weights.global_attn.rel_proj_t[glob_idx],
                kv.k_pages, kv.v_pages, kv.k_scales, kv.v_scales,
                block_tables, q_positions, seq_lens,
                k_new=None, v_new=None, layer_idx=glob_visit_idx,
                shared_prefix_pages=shared_prefix_pages,
                use_pallas=use_pallas,
                gate=None,
                precomputed_hb_cs=hb_cs,
                precomputed_rbw_pad_rev_T=glb_rbw_pad_rev_T_all[glob_idx],
                return_raw_out_hb=True,
            )
            glb_wo_partial = mini_global_gate_wo_pallas(out_hb, qrg_s, weights.global_attn.wo, glob_idx=glob_idx)
            y = None
        elif use_global_prep_q8:
            assert ck_b_8_2d is not None and cv_b_8_2d is not None
            assert glb_k_st_8 is not None and glb_v_st_8 is not None
            assert glb_q_clip_8 is not None and glb_r_clip_8 is not None and tau_8_128 is not None
            if unstack_kv:
                q, r, k_attn, v_attn, gk, gv, gkvsc_raw = mini_global_qkv_prep_q8_pallas(
                    qrg_s, k_wd, v_wd, ck_b_8_2d, cv_b_8_2d,
                    glb_k_st_8, glb_v_st_8, glb_q_clip_8, glb_r_clip_8, tau_8_128,
                    visit=visit, glob_idx=glob_idx, return_raw_kv=True,
                )
                gks = gkvsc_raw
                gvs = gkvsc_raw
            else:
                q, r, k_attn, v_attn, gk, gv, gks, gvs = mini_global_qkv_prep_q8_pallas(
                    qrg_s, k_wd, v_wd, ck_b_8_2d, cv_b_8_2d,
                    glb_k_st_8, glb_v_st_8, glb_q_clip_8, glb_r_clip_8, tau_8_128,
                    visit=visit, glob_idx=glob_idx,
                )
            gate = qrg_s[:, LOCAL_Q_DIM : 2 * LOCAL_Q_DIM]
            sink = qrg_s[:, 2 * LOCAL_Q_DIM + LOCAL_R_DIM : 2 * LOCAL_Q_DIM + LOCAL_R_DIM + Q_HEADS_PER_CHIP]
            # Pass raw `k_wd`/`v_wd` (384 cols, offset 0) directly to `accepted_conv_pallas` (zero HBM slice!).
            new_kc = k_wd
            new_vc = v_wd
            y = global_paged_attention_concurrent_v4(
                q, r, sink.reshape(bsz, q_len, Q_HEADS_PER_CHIP),
                weights.global_attn.rel_proj_t[glob_idx],
                kv.k_pages, kv.v_pages, kv.k_scales, kv.v_scales,
                block_tables, q_positions, seq_lens,
                k_new=k_attn, v_new=v_attn, layer_idx=glob_visit_idx,
                shared_prefix_pages=shared_prefix_pages,
                use_pallas=use_pallas,
                gate=gate.reshape(bsz, q_len, LOCAL_Q_DIM),
            ).reshape(n_tok, LOCAL_Q_DIM)
        else:
            if pad_m1_to_8:
                qrg_s, k_wd, v_wd = qrg_s[:1], k_wd[:1], v_wd[:1]

            q_raw, gate, r_raw, sink = _split_qrg_s(qrg_s)

            k_raw = k_wd[:, :LOCAL_KV_DIM].reshape(bsz, q_len, LOCAL_KV_DIM)
            k_dyn = k_wd[:, LOCAL_KV_DIM : LOCAL_KV_DIM + LOCAL_DYN_CONV_DIM].reshape(bsz, q_len, KV_HEADS_PER_CHIP, 4)
            v_raw = v_wd[:, :LOCAL_KV_DIM].reshape(bsz, q_len, LOCAL_KV_DIM)
            v_dyn = v_wd[:, LOCAL_KV_DIM : LOCAL_KV_DIM + LOCAL_DYN_CONV_DIM].reshape(bsz, q_len, KV_HEADS_PER_CHIP, 4)

            k_c, new_kc = _dynamic_sconv_batched(
                k_raw, ck_b[visit], weights.global_attn.k_static_w[glob_idx], k_dyn, n_valid_b,
                return_new=return_new,
            )
            v_c, new_vc = _dynamic_sconv_batched(
                v_raw, cv_b[visit], weights.global_attn.v_static_w[glob_idx], v_dyn, n_valid_b,
                return_new=return_new,
            )
            if fuse_b1_q8:
                new_kc = new_kc[0]
                new_vc = new_vc[0]
            k = _clip(k_c.reshape(bsz, q_len, KV_HEADS_PER_CHIP, HEAD_DIM), QK_L2_CLIP_THRESHOLD)
            v = _round_bf16(_rms(v_c.reshape(bsz, q_len, KV_HEADS_PER_CHIP, HEAD_DIM)))
            q = _clip(
                q_raw.reshape(n_tok, Q_HEADS_PER_CHIP, HEAD_DIM),
                QK_L2_CLIP_THRESHOLD,
                weights.global_attn.q_clip_scale[glob_idx],
                tau_global,
            ).reshape(bsz, q_len, Q_HEADS_PER_CHIP, HEAD_DIM)
            r = _clip(
                r_raw.reshape(n_tok, Q_HEADS_PER_CHIP, D_REL),
                REL_L2_CLIP_THRESHOLD,
                weights.global_attn.r_clip_scale[glob_idx],
                tau_global,
            ).reshape(bsz, q_len, Q_HEADS_PER_CHIP, D_REL)

            kq, vq, ksc, vsc = _quantize_kv_pair(k, v, kv_dtype)
            k_attn, v_attn = _dequantize_kv_for_attn(k, v, kq, vq, ksc, vsc, kv_dtype)

            y = global_paged_attention_concurrent_v4(
                q, r, sink.reshape(bsz, q_len, Q_HEADS_PER_CHIP),
                weights.global_attn.rel_proj_t[glob_idx],
                kv.k_pages, kv.v_pages, kv.k_scales, kv.v_scales,
                block_tables, q_positions, seq_lens,
                k_new=k_attn, v_new=v_attn, layer_idx=glob_visit_idx,
                shared_prefix_pages=shared_prefix_pages,
                use_pallas=use_pallas,
                gate=gate.reshape(bsz, q_len, LOCAL_Q_DIM),
            ).reshape(n_tok, LOCAL_Q_DIM)
            if pad_m1_to_8:
                y = jnp.pad(y, ((0, 7), (0, 0)))

            gk = kq.reshape(n_tok, KV_HEADS_PER_CHIP, HEAD_DIM)
            gv = vq.reshape(n_tok, KV_HEADS_PER_CHIP, HEAD_DIM)
            gks = ksc.reshape(n_tok, KV_HEADS_PER_CHIP)
            gvs = vsc.reshape(n_tok, KV_HEADS_PER_CHIP)

        moe_layer = (
            phys_layer
            if is_nvfp4
            else (phys_layer - NUM_NVFP4_LAYERS if isinstance(phys_layer, int) else phys_layer - jnp.int32(NUM_NVFP4_LAYERS))
        )

        if fuse_b1_q8:
            assert ca_b_8_2d is not None and router_b_8 is not None and valid_tok_8 is not None
            if glb_wo_partial is not None:
                attn_f32 = lax.psum(glb_wo_partial, axis_name="tp")
            else:
                assert y is not None
                attn_f32 = _wo_tp4(y, weights.global_attn.wo, glob_idx, use_pallas=use_pallas, return_f32=True)
            if is_controlled:
                residual, rows, new_ac, _ = post_conv_controlled_norm_q8_pallas(
                    cur_x, attn_f32, ca_b_8_2d, weights.attn_sconv_8,
                    cur_blocks, bank, mlp_queries_3d, mlp_norm_f32_3d,
                    weights.controllers,
                    visit=visit, phys_layer=phys_layer,
                    core_idx=phys_layer - CORE_START, count=after,
                    add_residual=True, mlp=True, q_idx=phys_layer,
                )
            else:
                residual, rows, new_ac, _ = post_conv_norm_q8_pallas(
                    cur_x, attn_f32, ca_b_8_2d, weights.attn_sconv_8,
                    cur_blocks, mlp_queries_3d, mlp_norm_f32_3d,
                    visit=visit, phys_layer=phys_layer, count=after,
                    add_residual=True, q_idx=phys_layer,
                )
            ffn_f32 = mini_ep4_router_moe_forward(
                rows, weights.router_w, router_b_8, valid_tok_8,
                weights.nvfp4 if is_nvfp4 else weights.mxfp8,
                router_layer_idx=phys_layer, moe_layer_idx=moe_layer,
                is_nvfp4=is_nvfp4, chip_rank=chip_rank, n_tok=n_tok,
                axis_name="tp", return_padded8=False, return_f32=True,
                recip_pair=(nvfp4_recip_all[moe_layer] if (is_nvfp4 and nvfp4_recip_all is not None) else None),
                use_pallas=use_pallas,
            )
            next_x, next_qkv_in, new_mc = _finish_mlp_b1_q8(
                residual, ffn_f32, cur_blocks, visit, phys_layer, next_attn_spec,
            )
            return (next_x, next_qkv_in), (gk, gv, gks, gvs, new_kc, new_vc, new_ac, new_mc)

        attn_out = _wo_tp4(y, weights.global_attn.wo, glob_idx, use_pallas=use_pallas)
        residual, res_carry, new_ac = _apply_post_conv_attn(cur_x, attn_out, visit, phys_layer, False)

        rows = _mlp_rows(cur_blocks, residual, bank, mlp_message, phys_layer, after)
        if use_fused_router_moe:
            assert router_b_8 is not None and valid_tok_8 is not None
            ffn = mini_ep4_router_moe_forward(
                rows, weights.router_w, router_b_8, valid_tok_8,
                weights.nvfp4 if is_nvfp4 else weights.mxfp8,
                router_layer_idx=phys_layer, moe_layer_idx=moe_layer,
                is_nvfp4=is_nvfp4, chip_rank=chip_rank, n_tok=n_tok,
                axis_name="tp", return_padded8=pad_m1_to_8, return_f32=False,
                recip_pair=(nvfp4_recip_all[moe_layer] if (is_nvfp4 and nvfp4_recip_all is not None) else None),
                use_pallas=use_pallas,
            )
        else:
            ids, rw = mini_router_pallas(
                rows, weights.router_w, weights.router_b,
                layer_idx=phys_layer, valid_tok=flat_valid_r, use_pallas=use_pallas,
            )
            ffn = mini_ep4_moe_forward(
                rows,
                ids[:1] if pad_m1_to_8 else ids,
                rw[:1] if pad_m1_to_8 else rw,
                weights.nvfp4 if is_nvfp4 else weights.mxfp8,
                layer_idx=moe_layer,
                is_nvfp4=is_nvfp4,
                chip_rank=chip_rank,
                axis_name="tp",
                return_padded8=pad_m1_to_8,
                use_pallas=use_pallas,
            )
        next_x, new_mc = _apply_post_conv_mlp(res_carry, ffn, visit, phys_layer)
        return next_x, (gk, gv, gks, gvs, new_kc, new_vc, new_ac, new_mc)

    x, blocks, swa_40, glob_8, conv_48, taps_3 = (
        _run_48_visits_unrolled(
            x, blocks, _local_step, _global_step,
            collect_taps=collect_taps,
            unstack_conv=unstack_conv,
            unstack_kv=unstack_kv,
            fuse_next_attn=fuse_b1_q8,
        )
        if (eff_pallas and bsz <= 4)
        else _run_48_visits_scanned(x, blocks, _local_step, _global_step, collect_taps=collect_taps)
    )
    if return_new:
        if fuse_b1_q8:
            past = (ck_b_8_2d, cv_b_8_2d, ca_b_8_2d, cm_b_8_2d)
        elif unstack_conv:
            past = (ck_b_8, cv_b_8, ca_b_8, cm_b_8)
        else:
            past = (ck_b, cv_b, ca_b, cm_b)
        pending = (past, conv_48)
        conv_48 = pending if defer_conv else _accepted_conv_state(pending, n_valid_b)
    if pad_m1_to_8:
        x = x[:1]
        blocks = blocks[:NUM_ATTN_RES_BLOCKS, None, :]
        if taps_3 is not None:
            taps_3 = tuple(t[:1] for t in taps_3)
    return x, blocks, swa_40, glob_8, conv_48, taps_3


def _scatter_decode_state(
    kv: MiniTP4KVCache,
    swa_40,
    glob_8,
    conv_3_48,
    slot_ids: jax.Array,      # (B,) int32
    q_positions: jax.Array,   # (B, Q) int32
    block_tables: jax.Array,  # (B, max_pages) int32
    accept_mask: jax.Array,   # (B, Q) bool
    *,
    use_pallas: bool | None = None,
) -> tuple[MiniTP4KVCache, jax.Array, jax.Array]:
    """Scatter accepted `(B, Q)` KV + ShortConv state into TPU HBM pools; returns `(new_kv, phys_pages_2d, page_offs_2d)`."""
    bsz, q_len = int(q_positions.shape[0]), int(q_positions.shape[1])
    n_tok = bsz * q_len
    if isinstance(swa_40[0], tuple):
        swa_kr, swa_vr, swa_ks, swa_vs, swa_rp = update_swa_ring_unstacked_b1_pallas(
            kv.swa_k_ring, kv.swa_v_ring, kv.swa_k_sc, kv.swa_v_sc, kv.swa_ring_pos,
            swa_40[0], swa_40[1], swa_40[2],
            slot_ids, q_positions, accept_mask,
        )
    else:
        swa_kr, swa_vr, swa_ks, swa_vs, swa_rp = update_swa_ring_v3(
            kv.swa_k_ring, kv.swa_v_ring, kv.swa_k_sc, kv.swa_v_sc,
            swa_40[0],
            swa_40[1],
            swa_40[2],
            swa_40[3],
            slot_ids, q_positions, accept_mask,
            swa_ring_pos=kv.swa_ring_pos, use_pallas=use_pallas,
        )

    log_pages = jnp.clip(q_positions // PAGE_SIZE, 0, block_tables.shape[1] - 1)
    b_iota = jnp.arange(bsz, dtype=jnp.int32)[:, None]
    phys_pages_2d = block_tables[b_iota, log_pages]
    page_offs_2d = q_positions % PAGE_SIZE
    if isinstance(glob_8[0], tuple):
        kp, vp, ks, vs = update_global_kv_pages_unstacked_b1_pallas(
            kv.k_pages, kv.v_pages, kv.k_scales, kv.v_scales,
            glob_8[0], glob_8[1], glob_8[2],
            phys_pages_2d.reshape(n_tok),
            page_offs_2d.reshape(n_tok),
            accept_mask.reshape(n_tok),
        )
    else:
        kp, vp, ks, vs = update_global_kv_pages_v3(
            kv.k_pages, kv.v_pages, kv.k_scales, kv.v_scales,
            glob_8[0], glob_8[1],
            phys_pages_2d.reshape(n_tok),
            page_offs_2d.reshape(n_tok),
            accept_mask.reshape(n_tok),
            k_new_sc=glob_8[2],
            v_new_sc=glob_8[3],
            use_pallas=use_pallas,
        )

    def _pad4_b(lag: jax.Array) -> jax.Array:
        # accepted_conv_pallas emits the DMA-ready fourth row itself.
        return lag if lag.shape[2] == 4 else jnp.pad(lag, ((0, 0), (0, 0), (0, 1), (0, 0)))

    slot_valid = jnp.any(accept_mask, axis=1)
    kc = update_shortconv_slots_v3(kv.k_conv, slot_ids, _pad4_b(conv_3_48[0]), slot_valid, use_pallas=use_pallas)
    vc = update_shortconv_slots_v3(kv.v_conv, slot_ids, _pad4_b(conv_3_48[1]), slot_valid, use_pallas=use_pallas)
    ac = update_shortconv_slots_v3(kv.attn_conv, slot_ids, _pad4_b(conv_3_48[2]), slot_valid, use_pallas=use_pallas)
    mc = update_shortconv_slots_v3(kv.mlp_conv, slot_ids, _pad4_b(conv_3_48[3]), slot_valid, use_pallas=use_pallas)

    new_kv = MiniTP4KVCache(
        k_pages=kp, v_pages=vp, k_scales=ks, v_scales=vs,
        swa_k_ring=swa_kr, swa_v_ring=swa_vr, swa_k_sc=swa_ks, swa_v_sc=swa_vs, swa_ring_pos=swa_rp,
        k_conv=kc, v_conv=vc, attn_conv=ac, mlp_conv=mc,
    )
    return new_kv, phys_pages_2d, page_offs_2d


def _mini_tp4_decode_body(
    weights: MiniTP4Weights,
    kv: MiniTP4KVCache,
    token_ids: jax.Array,           # (B, Q) int32
    slot_ids: jax.Array,            # (B,) int32
    q_positions: jax.Array,         # (B, Q) int32
    seq_lens: jax.Array,            # (B,) int32
    block_tables: jax.Array,        # (B, max_pages) int32
    valid_mask: jax.Array,          # (B, Q) bool
    shared_prefix_pages: jax.Array, # () int32
    dspark_weights: MiniDSparkWeights | None = None,
    dkv: MiniDSparkKVCache | None = None,
    *,
    use_pallas: bool | None = None,
    return_logits: bool = True,
):
    bsz, q_len = int(token_ids.shape[0]), int(token_ids.shape[1])
    has_dspark = (dspark_weights is not None) and (dkv is not None)
    x, blocks, swa_40, glob_8, conv_48, taps_3 = _run_mini_tp4_decode_visits(
        weights, kv, token_ids, slot_ids, q_positions, seq_lens, block_tables,
        valid_mask, shared_prefix_pages,
        use_pallas=use_pallas,
        collect_taps=has_dspark,
    )
    new_kv, phys_pages_2d, page_offs_2d = _scatter_decode_state(
        kv, swa_40, glob_8, conv_48, slot_ids, q_positions, block_tables, valid_mask, use_pallas=use_pallas,
    )

    if has_dspark:
        assert dspark_weights is not None and dkv is not None and taps_3 is not None
        hidden_all = _attn_res_mix(blocks, x, weights.output_query, NUM_ATTN_RES_BLOCKS)[0]
        normed_all = _norm(hidden_all, weights.final_norm)  # (B*Q, 2304)
        taps4 = jnp.stack([taps_3[0], taps_3[1], taps_3[2], normed_all], axis=1).reshape(bsz, q_len, 4, HIDDEN_SIZE)
        new_dkv = dspark_commit_tp4(
            dspark_weights, dkv, taps4, q_positions, slot_ids, valid_mask,
            phys_pages_2d, page_offs_2d, use_pallas=use_pallas,
        )
        out = _unembed_tp4(
            blocks, x, weights.output_query, weights.final_norm, weights.unembed,
            return_logits=return_logits, normed_override=normed_all, use_pallas=use_pallas,
        )
        shaped = out.reshape(bsz, q_len, int(out.shape[-1])) if return_logits else out.reshape(bsz, q_len)
        return shaped, new_kv, new_dkv

    out = _unembed_tp4(
        blocks, x, weights.output_query, weights.final_norm, weights.unembed,
        return_logits=return_logits, use_pallas=use_pallas,
    )
    shaped = out.reshape(bsz, q_len, int(out.shape[-1])) if return_logits else out.reshape(bsz, q_len)
    return shaped, new_kv


def _mini_tp4_plain_sampled_body(
    weights: MiniTP4Weights,
    kv: MiniTP4KVCache,
    token_ids: jax.Array,           # (B, 1) int32
    slot_ids: jax.Array,            # (B,) int32
    q_positions: jax.Array,         # (B, 1) int32
    seq_lens: jax.Array,            # (B,) int32
    block_tables: jax.Array,        # (B, max_pages) int32
    valid_rows: jax.Array,          # (B,) bool
    shared_prefix_pages: jax.Array, # () int32
    temps: jax.Array,               # (B,) f32
    top_ps: jax.Array,              # (B,) f32
    rng_seed: jax.Array,            # () int32
    dspark_weights: MiniDSparkWeights | None = None,
    dkv: MiniDSparkKVCache | None = None,
    *,
    use_pallas: bool | None = None,
):
    """Batched Q=1 plain decode with on-device per-row greedy/Gumbel/top-p sampling and optional DSpark commit."""
    bsz = int(token_ids.shape[0])
    chip_rank = lax.axis_index("tp")
    has_dspark = (dspark_weights is not None) and (dkv is not None)
    valid_mask = valid_rows[:, None]
    x, blocks, swa_40, glob_8, conv_48, taps_3 = _run_mini_tp4_decode_visits(
        weights, kv, token_ids, slot_ids, q_positions, seq_lens, block_tables,
        valid_mask, shared_prefix_pages,
        use_pallas=use_pallas,
        collect_taps=has_dspark,
    )
    new_kv, phys_pages_2d, page_offs_2d = _scatter_decode_state(
        kv, swa_40, glob_8, conv_48, slot_ids, q_positions, block_tables, valid_mask, use_pallas=use_pallas,
    )
    hidden_all = _attn_res_mix(blocks, x, weights.output_query, NUM_ATTN_RES_BLOCKS)[0]
    normed_all = _norm(hidden_all, weights.final_norm)
    local_logits = _unembed_tp4(
        blocks, x, weights.output_query, weights.final_norm, weights.unembed,
        return_local_logits=True, normed_override=normed_all, use_pallas=use_pallas,
    )  # (B, V_loc)
    rng_key = jax.random.PRNGKey(rng_seed.astype(jnp.uint32))
    next_toks = _sample_from_local_logits_tp4(local_logits, temps, top_ps, rng_key, chip_rank, valid_rows)
    if has_dspark:
        assert dspark_weights is not None and dkv is not None and taps_3 is not None
        taps4 = jnp.stack([taps_3[0], taps_3[1], taps_3[2], normed_all], axis=1).reshape(bsz, 1, 4, HIDDEN_SIZE)
        new_dkv = dspark_commit_tp4(
            dspark_weights, dkv, taps4, q_positions, slot_ids, valid_mask,
            phys_pages_2d, page_offs_2d, use_pallas=use_pallas,
        )
        return next_toks, new_kv, new_dkv
    return next_toks, new_kv


def _mini_tp4_dspark_step_body(
    weights: MiniTP4Weights,
    kv: MiniTP4KVCache,
    dspark_weights: MiniDSparkWeights,
    dkv: MiniDSparkKVCache,
    anchor_tokens: jax.Array,       # (B,) int32
    slot_ids: jax.Array,            # (B,) int32
    anchor_positions: jax.Array,    # (B,) int32
    block_tables: jax.Array,        # (B, max_pages) int32
    valid_rows: jax.Array,          # (B,) bool
    shared_prefix_pages: jax.Array, # () int32
    temps: jax.Array,               # (B,) f32
    top_ps: jax.Array,              # (B,) f32
    ignore_eos: jax.Array,          # (B,) bool
    rng_seed: jax.Array,            # () int32
    anchor_only: jax.Array,         # () bool (True folds plain Q=1 decode into fused step!)
    *,
    draft_depth: int = MTP_DRAFT_DEPTH,
    stochastic_mode: str = "greedy",
    stop_token_ids: tuple[int, ...] = (),
    use_pallas: bool | None = None,
) -> tuple[jax.Array, jax.Array, MiniTP4KVCache, MiniDSparkKVCache]:
    """Single fused XLA step: on-device 3-layer DSpark draft -> Q=K+1 target verify -> exact accept -> stop clamp -> scatter."""
    draft_k = int(draft_depth)
    q_len = draft_k + 1
    bsz = int(anchor_tokens.shape[0])
    chip_rank = lax.axis_index("tp")
    v_loc = int(weights.unembed.shape[0])
    lo = chip_rank * v_loc
    b_1d = jnp.arange(bsz, dtype=jnp.int32)
    q_iota = jnp.arange(q_len, dtype=jnp.int32)
    anchor_only_b = jnp.asarray(anchor_only, dtype=jnp.bool_)

    root_key = jax.random.PRNGKey(rng_seed.astype(jnp.uint32))
    k_draft, k_acc, k_res_gumbel, k_res_topp = jax.random.split(root_key, 4)

    # 1. On-device 3-layer DSpark drafting reading Mini's split SWA + paged INT8 KV.
    draft_k_toks, q_probs, q_dists, q_ids = dspark_draft_from_kv_tp4(
        dspark_weights,
        dkv,
        weights.embed,
        weights.embed_norm,
        weights.unembed,
        anchor_tokens,
        anchor_positions,
        slot_ids,
        block_tables,
        draft_depth=draft_k,
        shared_prefix_pages=shared_prefix_pages,
        stochastic_mode=stochastic_mode,
        temps=temps,
        top_ps=top_ps,
        draft_key=k_draft,
        use_pallas=use_pallas,
    )

    # 2. Target 48-visit verification on `Q = K + 1` tokens `[anchor, d_0 .. d_{K-1}]` (deferred state commit).
    toks_q = jnp.concatenate([anchor_tokens[:, None], draft_k_toks], axis=1)  # (B, Q)
    q_positions = anchor_positions[:, None] + q_iota[None, :]               # (B, Q)
    valid_verify_tok = valid_rows[:, None] & jnp.where(anchor_only_b, (q_iota == 0)[None, :], True)

    x, blocks, swa_40, glob_8, conv_hist_48, taps_3 = _run_mini_tp4_decode_visits(
        weights,
        kv,
        toks_q,
        slot_ids,
        q_positions,
        anchor_positions,
        block_tables,
        valid_verify_tok,
        shared_prefix_pages,
        use_pallas=use_pallas,
        collect_taps=True,
        defer_conv=True,
        consecutive_q_pos=True,
    )
    assert taps_3 is not None

    hidden_all = _attn_res_mix(blocks, x, weights.output_query, NUM_ATTN_RES_BLOCKS)[0]
    normed_all = _norm(hidden_all, weights.final_norm)  # (B*Q, 2304)
    local_logits_bq = _unembed_tp4(
        blocks, x, weights.output_query, weights.final_norm, weights.unembed,
        return_local_logits=True, normed_override=normed_all, use_pallas=use_pallas,
    ).reshape(bsz, q_len, v_loc)

    # 3. Exact greedy OR exact Leviathan stochastic rejection verification.
    def match_count(matches):
        accepted = matches & (~anchor_only_b)
        return jnp.sum(jnp.cumprod(accepted.astype(jnp.int32), axis=1), axis=1, dtype=jnp.int32)

    def greedy_verify():
        target = _greedy_from_local_logits_tp4(local_logits_bq, chip_rank)
        n = match_count(target[:, :draft_k] == draft_k_toks)
        return n, target[b_1d, n]

    if stochastic_mode == "greedy":
        n_match, corr_tok = greedy_verify()
    else:
        assert q_probs is not None and q_dists is not None and q_ids is not None
        is_greedy = temps <= jnp.float32(1e-5)
        safe_t = jnp.where(is_greedy, jnp.float32(1.0), temps)[:, None, None]
        use_top_p = top_ps < jnp.float32(0.9999)
        u_acc = jax.random.uniform(k_acc, (bsz, draft_k), dtype=jnp.float32)

        def accept(p_draft):
            ratio = p_draft / jnp.maximum(q_probs, jnp.float32(1e-12))
            n_match = match_count(u_acc < jnp.minimum(jnp.float32(1.0), ratio))
            is_reject = (n_match < jnp.int32(draft_k)) & (~anchor_only_b)
            safe_nm = jnp.minimum(n_match, jnp.int32(draft_k - 1))
            q_dist_nm = q_dists[b_1d, safe_nm]  # (B, K_cand)
            q_ids_nm = q_ids[b_1d, safe_nm]     # (B, K_cand)
            q_sub_mask = is_reject[:, None]
            return n_match, q_dist_nm, q_ids_nm, q_sub_mask

        # Keep each distribution inside its branch: only counts and tokens
        # cross the conditional, not a (B, Q, V_local) probability tensor.
        def full_verify():
            valid_v = local_logits_bq > (_NEG_INF * 0.5)
            m_loc = jnp.max(local_logits_bq, axis=-1)  # (B, Q)
            m_glb = lax.pmax(m_loc, axis_name="tp")
            exp_loc = jnp.where(
                valid_v,
                jnp.exp(jnp.where(valid_v, (local_logits_bq - m_glb[..., None]) / safe_t, jnp.float32(-1e9))),
                jnp.float32(0.0),
            )
            sum_glb = lax.psum(jnp.sum(exp_loc, axis=-1), axis_name="tp")
            p_loc_full = exp_loc / jnp.maximum(sum_glb[..., None], jnp.float32(1e-12))  # (B, Q, V_loc)

            in_sh = (draft_k_toks >= lo) & (draft_k_toks < lo + v_loc)
            loc_dk = jnp.where(in_sh, draft_k_toks - lo, jnp.int32(0))
            p_dk_loc = jnp.take_along_axis(p_loc_full[:, :draft_k, :], loc_dk[..., None], axis=-1)[..., 0]
            p_draft_full = lax.psum(jnp.where(in_sh, p_dk_loc, jnp.float32(0.0)), axis_name="tp")  # (B, K)
            n_match, q_dist_nm, q_ids_nm, q_sub_mask = accept(p_draft_full)

            # Full-vocab residual sample via distributed Gumbel-max on `(B, V_loc)` (7x cheaper than all K!).
            p_nm_loc = p_loc_full[b_1d, n_match]  # (B, V_loc)
            q_in_sh = (q_ids_nm >= lo) & (q_ids_nm < lo + v_loc) & q_sub_mask
            q_loc_idx = jnp.where(q_in_sh, q_ids_nm - lo, jnp.int32(0))
            q_val_sub = jnp.where(q_in_sh, q_dist_nm, jnp.float32(0.0))
            b_grid = jnp.broadcast_to(b_1d[:, None], q_ids_nm.shape)
            res_full_loc = jnp.maximum(p_nm_loc.at[b_grid, q_loc_idx].add(-q_val_sub), jnp.float32(0.0))
            res_full_sum = lax.psum(jnp.sum(res_full_loc, axis=-1), axis_name="tp")
            eff_full_loc = jnp.where((res_full_sum > jnp.float32(1e-9))[:, None], res_full_loc, p_nm_loc)
            chip_gkey = jax.random.fold_in(k_res_gumbel, chip_rank)
            u_g = jax.random.uniform(chip_gkey, eff_full_loc.shape, dtype=jnp.float32, minval=1e-7, maxval=1.0 - 1e-7)
            g_scores = jnp.where(
                eff_full_loc > jnp.float32(0.0),
                jnp.log(jnp.maximum(eff_full_loc, jnp.float32(1e-30))) - jnp.log(-jnp.log(u_g)),
                jnp.float32(_NEG_INF),
            )
            corr_full = _greedy_from_local_logits_tp4(g_scores, chip_rank)
            return n_match, corr_full

        def nucleus_verify():
            k_loc = min(64, v_loc)
            lv, li = lax.top_k(local_logits_bq, k_loc)  # (B, Q, k_loc)
            gi = lo + li.astype(jnp.int32)
            av, ai = all_gather_f32_i32_tp(lv, gi, axis_name="tp", axis=-1, tiled=True)  # (B, Q, 4*k_loc)
            k_tot = int(av.shape[-1])
            order = jnp.argsort(-av, axis=-1)
            vs = jnp.take_along_axis(av, order, axis=-1)
            ids_s = jnp.take_along_axis(ai, order, axis=-1)
            v_ok = vs > (_NEG_INF * 0.5)
            p_top_raw = jnp.where(
                v_ok,
                jnp.exp(jnp.where(v_ok, (vs - vs[..., :1]) / safe_t, jnp.float32(-1e9))),
                jnp.float32(0.0),
            )
            p_top_raw = p_top_raw / jnp.maximum(jnp.sum(p_top_raw, axis=-1, keepdims=True), jnp.float32(1e-12))
            cdf_excl = jnp.cumsum(p_top_raw, axis=-1) - p_top_raw
            keep_top = (cdf_excl < top_ps[:, None, None]) | (jnp.arange(k_tot, dtype=jnp.int32)[None, None, :] == 0)
            p_nuc = jnp.where(keep_top & v_ok, p_top_raw, jnp.float32(0.0))
            p_nuc = p_nuc / jnp.maximum(jnp.sum(p_nuc, axis=-1, keepdims=True), jnp.float32(1e-12))  # (B, Q, k_tot)

            p_draft_nuc = jnp.sum(
                jnp.where(ids_s[:, :draft_k, :] == draft_k_toks[..., None], p_nuc[:, :draft_k, :], jnp.float32(0.0)),
                axis=-1,
            )  # (B, K)
            n_match, q_dist_nm, q_ids_nm, q_sub_mask = accept(p_draft_nuc)

            # Top-256 nucleus residual sample on `(B, k_tot)`.
            p_nuc_nm = p_nuc[b_1d, n_match]  # (B, k_tot)
            ids_nm = ids_s[b_1d, n_match]    # (B, k_tot)
            q_on_top = jnp.sum(
                jnp.where(
                    (ids_nm[:, :, None] == q_ids_nm[:, None, :]) & q_sub_mask[:, None, :],
                    q_dist_nm[:, None, :],
                    jnp.float32(0.0),
                ),
                axis=-1,
            )
            res_nuc = jnp.maximum(p_nuc_nm - q_on_top, jnp.float32(0.0))
            res_nuc_sum = jnp.sum(res_nuc, axis=-1, keepdims=True)
            eff_nuc = jnp.where(res_nuc_sum > jnp.float32(1e-9), res_nuc / jnp.maximum(res_nuc_sum, jnp.float32(1e-12)), p_nuc_nm)
            u_tp = jax.random.uniform(k_res_topp, (bsz, 1), dtype=jnp.float32)
            cdf_nuc = jnp.cumsum(eff_nuc, axis=-1)
            last_nz = jnp.max(jnp.where(eff_nuc > 0.0, jnp.arange(k_tot, dtype=jnp.int32)[None, :], jnp.int32(0)), axis=-1)
            pick_nuc = jnp.minimum(jnp.sum((cdf_nuc <= u_tp).astype(jnp.int32), axis=-1), last_nz)
            corr_nuc = ids_nm[b_1d, pick_nuc]
            return n_match, corr_nuc

        # One warm executable serves every mixture. Do not let padding
        # (temp=0, top_p=1) trigger a greedy or full-vocab collective.
        def run_if_needed(rows, verify):
            empty = jnp.zeros((bsz,), jnp.int32)
            return lax.cond(jnp.any(valid_rows & rows), verify, lambda: (empty, empty))

        n_greedy, tok_greedy = run_if_needed(is_greedy, greedy_verify)
        n_full, tok_full = run_if_needed(~is_greedy & ~use_top_p, full_verify)
        n_top, tok_top = run_if_needed(~is_greedy & use_top_p, nucleus_verify)
        n_match = jnp.where(is_greedy, n_greedy, jnp.where(use_top_p, n_top, n_full))
        corr_tok = jnp.where(is_greedy, tok_greedy, jnp.where(use_top_p, tok_top, tok_full))

    # Assemble emitted sequence `[d_0 .. d_{n_match-1}, corr_tok]` (length `n_match + 1`).
    emitted_raw = jnp.pad(draft_k_toks, ((0, 0), (0, 1)), constant_values=0)  # (B, Q)
    emitted_raw = emitted_raw.at[b_1d, n_match].set(corr_tok)
    n_raw_emit = n_match + jnp.int32(1)  # (B,) in [1..Q]

    # 4. Stop-token clamping BEFORE KV / ShortConv / DSpark scatter (no post-EOS state pollution).
    if stop_token_ids:
        is_stop = jnp.zeros((bsz, q_len), dtype=jnp.bool_)
        for st_id in stop_token_ids:
            is_stop = is_stop | (emitted_raw == jnp.int32(st_id))
        is_stop = is_stop & (~ignore_eos[:, None]) & (q_iota[None, :] < n_raw_emit[:, None])
        any_stop = jnp.any(is_stop, axis=1)
        first_stop = jnp.argmax(is_stop.astype(jnp.int32), axis=1)
        n_clamped = jnp.where(any_stop, first_stop + jnp.int32(1), n_raw_emit)
    else:
        n_clamped = n_raw_emit

    n_accepts = jnp.where(valid_rows, n_clamped, jnp.int32(0))  # (B,) in [0..Q]
    accept_mask = q_iota[None, :] < n_accepts[:, None]          # (B, Q)

    # 5. Scatter ONLY accepted `[0 .. n_accepts - 1]` tokens into SWA, Global KV, ShortConv, and DSpark KV.
    conv_3_48 = _accepted_conv_state(conv_hist_48, n_accepts)
    new_kv, phys_pages_2d, page_offs_2d = _scatter_decode_state(
        kv, swa_40, glob_8, conv_3_48, slot_ids, q_positions, block_tables, accept_mask, use_pallas=use_pallas,
    )
    taps4 = jnp.stack([taps_3[0], taps_3[1], taps_3[2], normed_all], axis=1).reshape(bsz, q_len, 4, HIDDEN_SIZE)
    new_dkv = dspark_commit_tp4(
        dspark_weights, dkv, taps4, q_positions, slot_ids, accept_mask,
        phys_pages_2d, page_offs_2d, use_pallas=use_pallas,
    )
    return emitted_raw, n_accepts, new_kv, new_dkv


# ---------------------------------------------------------------------------
# High-Level 4-Chip Serving / Evaluation Engine (`MiniTP4Engine`)
# ---------------------------------------------------------------------------
def allocate_mini_tp4_kv_cache(
    mesh: Mesh,
    *,
    max_slots: int = 32,
    num_phys_pages: int = 512,
    kv_mode: str = "bf16",
) -> MiniTP4KVCache:
    """Allocate sharded 4-chip KV and ShortConv pools matching Small's exact 5D HBM layouts."""
    if kv_mode not in ("bf16", "int8"):
        raise ValueError(f"Unsupported kv_mode={kv_mode!r}; expected 'bf16' or 'int8'")
    kv_dtype = jnp.bfloat16 if kv_mode == "bf16" else jnp.int8
    specs = mini_tp4_kv_specs()

    def _zeros(shape, dtype, spec):
        return jax.jit(
            lambda: jnp.zeros(shape, dtype=dtype),
            out_shardings=NamedSharding(mesh, spec),
        )()

    def _ones(shape, dtype, spec):
        return jax.jit(
            lambda: jnp.ones(shape, dtype=dtype),
            out_shardings=NamedSharding(mesh, spec),
        )()

    def _neg1(shape, dtype, spec):
        return jax.jit(
            lambda: jnp.full(shape, -1, dtype=dtype),
            out_shardings=NamedSharding(mesh, spec),
        )()

    n_kv_global = KV_HEADS_PER_CHIP * V5P_NUM_CHIPS  # 8
    return MiniTP4KVCache(
        k_pages=_zeros((NUM_GLOBAL_VISITS, num_phys_pages, n_kv_global, PAGE_SIZE, HEAD_DIM), kv_dtype, specs.k_pages),
        v_pages=_zeros((NUM_GLOBAL_VISITS, num_phys_pages, n_kv_global, PAGE_SIZE, HEAD_DIM), kv_dtype, specs.v_pages),
        k_scales=_ones((NUM_GLOBAL_VISITS, num_phys_pages, n_kv_global, 8, 128), jnp.bfloat16, specs.k_scales),
        v_scales=_ones((NUM_GLOBAL_VISITS, num_phys_pages, n_kv_global, 8, 128), jnp.bfloat16, specs.v_scales),
        swa_k_ring=_zeros((NUM_LOCAL_VISITS, max_slots, n_kv_global, SLIDING_WINDOW_SIZE, HEAD_DIM), kv_dtype, specs.swa_k_ring),
        swa_v_ring=_zeros((NUM_LOCAL_VISITS, max_slots, n_kv_global, SLIDING_WINDOW_SIZE, HEAD_DIM), kv_dtype, specs.swa_v_ring),
        swa_k_sc=_ones((NUM_LOCAL_VISITS, max_slots, n_kv_global, SLIDING_WINDOW_SIZE), jnp.bfloat16, specs.swa_k_sc),
        swa_v_sc=_ones((NUM_LOCAL_VISITS, max_slots, n_kv_global, SLIDING_WINDOW_SIZE), jnp.bfloat16, specs.swa_v_sc),
        swa_ring_pos=_neg1((max_slots, SLIDING_WINDOW_SIZE), jnp.int32, specs.swa_ring_pos),
        k_conv=_zeros((NUM_VISITS, max_slots, 4, LOCAL_KV_DIM * V5P_NUM_CHIPS), jnp.bfloat16, specs.k_conv),
        v_conv=_zeros((NUM_VISITS, max_slots, 4, LOCAL_KV_DIM * V5P_NUM_CHIPS), jnp.bfloat16, specs.v_conv),
        attn_conv=_zeros((NUM_VISITS, max_slots, 4, HIDDEN_SIZE), jnp.bfloat16, specs.attn_conv),
        mlp_conv=_zeros((NUM_VISITS, max_slots, 4, HIDDEN_SIZE), jnp.bfloat16, specs.mlp_conv),
    )


@dataclass
class MiniSlotBoundarySnapshot:
    """Host-resident per-slot SWA + ShortConv (+ optional DSpark SWA/RNN) boundary snapshot for prefix reuse."""

    position: int
    swa_k_ring: np.ndarray     # (40, 8, 1024, 128)
    swa_v_ring: np.ndarray     # (40, 8, 1024, 128)
    swa_k_sc: np.ndarray       # (40, 8, 1024)
    swa_v_sc: np.ndarray       # (40, 8, 1024)
    swa_ring_pos: np.ndarray   # (1024,)
    k_conv: np.ndarray         # (48, 4, 1024)
    v_conv: np.ndarray         # (48, 4, 1024)
    attn_conv: np.ndarray      # (48, 4, 2304)
    mlp_conv: np.ndarray       # (48, 4, 2304)
    dspark_k_ctx_swa: np.ndarray | None = None    # (2, 8, 1024, 128)
    dspark_v_ctx_swa: np.ndarray | None = None    # (2, 8, 1024, 128)
    dspark_ctx_pos_swa: np.ndarray | None = None  # (1024,)
    dspark_last_f_rnn: np.ndarray | None = None   # (2304,)


@dataclass
class _SlotState:
    slot_id: int
    position: int = 0
    pages: list[int] = field(default_factory=list)


class MiniTP4Engine:
    """4-chip TP=4 / EP=4 serving and evaluation engine for Inkling 2 Mini (with optional fused DSpark MTP)."""

    def __init__(
        self,
        mesh: Mesh,
        weights: MiniTP4Weights,
        *,
        dspark_weights: MiniDSparkWeights | None = None,
        draft_depth: int = MTP_DRAFT_DEPTH,
        stop_token_ids: Sequence[int] = (),
        max_slots: int = 32,
        num_phys_pages: int = 512,
        max_pages_per_seq: int = 432,
        kv_mode: str = "bf16",
        use_pallas: bool | None = None,
    ):
        self.mesh = mesh
        self.weights = weights
        self.dspark_weights = dspark_weights
        self.draft_depth = int(draft_depth) if dspark_weights is not None else 0
        self.stop_token_ids: tuple[int, ...] = tuple(sorted({int(t) for t in stop_token_ids}))
        self.max_slots = max_slots
        self.num_phys_pages = num_phys_pages
        self.max_pages_per_seq = min(max_pages_per_seq, num_phys_pages)
        self.kv_mode = kv_mode
        self.use_pallas = use_pallas
        # Keep BF16 stores observable to FP32 consumers within Mini's TPU graphs.
        self._tpu_opts = {"xla_allow_excess_precision": False} if mesh.devices.flat[0].platform == "tpu" else None

        self.kv = allocate_mini_tp4_kv_cache(
            mesh, max_slots=max_slots, num_phys_pages=num_phys_pages, kv_mode=kv_mode,
        )
        self.dkv: MiniDSparkKVCache | None = (
            allocate_mini_dspark_kv_cache(mesh, max_slots=max_slots, num_phys_pages=num_phys_pages)
            if dspark_weights is not None
            else None
        )
        self._w_specs = mini_tp4_weight_specs()
        self._kv_specs = mini_tp4_kv_specs()
        self._dw_specs = mini_dspark_weight_specs()
        self._dkv_specs = mini_dspark_kv_specs()
        self._rep_sharding = NamedSharding(mesh, P())

        # Page & slot allocators (page 0 reserved as safe dummy sink page; slot 0 valid).
        self._free_pages: list[int] = list(range(num_phys_pages - 1, 0, -1))
        self._page_refcount: dict[int, int] = {}
        self._free_slots: list[int] = list(range(max_slots - 1, -1, -1))
        self._slots: dict[int, _SlotState] = {}
        self._rng_counter: int = 1

        # Compiled XLA caches keyed by static shape signature.
        self._fn_cache_lock = threading.Lock()
        self._prefill_fns: dict[tuple[int, bool, bool], Any] = {}
        self._decode_fns: dict[tuple[int, int, bool, bool], Any] = {}
        self._plain_sampled_fns: dict[tuple[int, bool, tuple[int, ...]], Any] = {}
        self._dspark_fns: dict[tuple[int, int, str, tuple[int, ...]], Any] = {}
        self._compiled_prefill: dict[tuple[int, bool, bool], Any] = {}
        self._compiled_plain_sampled: dict[tuple[int, bool, tuple[int, ...]], Any] = {}
        self._compiled_dspark: dict[tuple[int, int, str, tuple[int, ...]], Any] = {}
        self._copy_slot_fn = self._build_copy_slot_fn()
        self._copy_page_fn = self._build_copy_page_fn()
        self._reset_slot_fn = self._build_reset_slot_fn()
        self._extract_slot_fn = self._build_extract_slot_fn()
        self._restore_slot_fn = self._build_restore_slot_fn()

    @property
    def has_dspark(self) -> bool:
        return self.dspark_weights is not None and self.dkv is not None

    def _next_seed(self) -> int:
        seed = self._rng_counter
        self._rng_counter = (self._rng_counter + 1) & 0x7FFFFFFF or 1
        return seed

    def _build_copy_slot_fn(self):
        kv_specs = self._kv_specs
        dkv_specs = self._dkv_specs
        mesh = self.mesh
        has_dkv = self.dkv is not None

        if has_dkv:
            @jax.jit(donate_argnums=(0, 1))
            def _copy_both(kv: MiniTP4KVCache, dkv: MiniDSparkKVCache, src: jax.Array, dst: jax.Array):
                def _body(k, dk, s, d):
                    nk = k._replace(
                        swa_k_ring=k.swa_k_ring.at[:, d].set(k.swa_k_ring[:, s]),
                        swa_v_ring=k.swa_v_ring.at[:, d].set(k.swa_v_ring[:, s]),
                        swa_k_sc=k.swa_k_sc.at[:, d].set(k.swa_k_sc[:, s]),
                        swa_v_sc=k.swa_v_sc.at[:, d].set(k.swa_v_sc[:, s]),
                        swa_ring_pos=k.swa_ring_pos.at[d].set(k.swa_ring_pos[s]),
                        k_conv=k.k_conv.at[:, d].set(k.k_conv[:, s]),
                        v_conv=k.v_conv.at[:, d].set(k.v_conv[:, s]),
                        attn_conv=k.attn_conv.at[:, d].set(k.attn_conv[:, s]),
                        mlp_conv=k.mlp_conv.at[:, d].set(k.mlp_conv[:, s]),
                    )
                    ndk = dk._replace(
                        k_ctx_swa=dk.k_ctx_swa.at[:, d].set(dk.k_ctx_swa[:, s]),
                        v_ctx_swa=dk.v_ctx_swa.at[:, d].set(dk.v_ctx_swa[:, s]),
                        ctx_pos_swa=dk.ctx_pos_swa.at[d].set(dk.ctx_pos_swa[s]),
                        last_f_rnn=dk.last_f_rnn.at[d].set(dk.last_f_rnn[s]),
                    )
                    return nk, ndk

                return jax.shard_map(
                    _body,
                    mesh=mesh,
                    in_specs=(kv_specs, dkv_specs, P(), P()),
                    out_specs=(kv_specs, dkv_specs),
                    check_vma=False,
                )(kv, dkv, src, dst)

            return _copy_both

        @jax.jit(donate_argnums=(0,))
        def _copy(kv: MiniTP4KVCache, src: jax.Array, dst: jax.Array) -> MiniTP4KVCache:
            def _body(k, s, d):
                return k._replace(
                    swa_k_ring=k.swa_k_ring.at[:, d].set(k.swa_k_ring[:, s]),
                    swa_v_ring=k.swa_v_ring.at[:, d].set(k.swa_v_ring[:, s]),
                    swa_k_sc=k.swa_k_sc.at[:, d].set(k.swa_k_sc[:, s]),
                    swa_v_sc=k.swa_v_sc.at[:, d].set(k.swa_v_sc[:, s]),
                    swa_ring_pos=k.swa_ring_pos.at[d].set(k.swa_ring_pos[s]),
                    k_conv=k.k_conv.at[:, d].set(k.k_conv[:, s]),
                    v_conv=k.v_conv.at[:, d].set(k.v_conv[:, s]),
                    attn_conv=k.attn_conv.at[:, d].set(k.attn_conv[:, s]),
                    mlp_conv=k.mlp_conv.at[:, d].set(k.mlp_conv[:, s]),
                )

            return jax.shard_map(
                _body, mesh=mesh, in_specs=(kv_specs, P(), P()), out_specs=kv_specs, check_vma=False,
            )(kv, src, dst)

        return _copy

    def _build_copy_page_fn(self):
        kv_specs = self._kv_specs
        dkv_specs = self._dkv_specs
        mesh = self.mesh
        has_dkv = self.dkv is not None

        if has_dkv:
            @jax.jit(donate_argnums=(0, 1))
            def _copy_both(kv: MiniTP4KVCache, dkv: MiniDSparkKVCache, src_p: jax.Array, dst_p: jax.Array):
                def _body(k, dk, sp, dp):
                    nk = k._replace(
                        k_pages=k.k_pages.at[:, dp].set(k.k_pages[:, sp]),
                        v_pages=k.v_pages.at[:, dp].set(k.v_pages[:, sp]),
                        k_scales=k.k_scales.at[:, dp].set(k.k_scales[:, sp]),
                        v_scales=k.v_scales.at[:, dp].set(k.v_scales[:, sp]),
                    )
                    ndk = dk._replace(
                        k_pages_glob=dk.k_pages_glob.at[:, dp].set(dk.k_pages_glob[:, sp]),
                        v_pages_glob=dk.v_pages_glob.at[:, dp].set(dk.v_pages_glob[:, sp]),
                        k_scales_glob=dk.k_scales_glob.at[:, dp].set(dk.k_scales_glob[:, sp]),
                        v_scales_glob=dk.v_scales_glob.at[:, dp].set(dk.v_scales_glob[:, sp]),
                    )
                    return nk, ndk

                return jax.shard_map(
                    _body,
                    mesh=mesh,
                    in_specs=(kv_specs, dkv_specs, P(), P()),
                    out_specs=(kv_specs, dkv_specs),
                    check_vma=False,
                )(kv, dkv, src_p, dst_p)

            return _copy_both

        @jax.jit(donate_argnums=(0,))
        def _copy(kv: MiniTP4KVCache, src_p: jax.Array, dst_p: jax.Array) -> MiniTP4KVCache:
            def _body(k, sp, dp):
                return k._replace(
                    k_pages=k.k_pages.at[:, dp].set(k.k_pages[:, sp]),
                    v_pages=k.v_pages.at[:, dp].set(k.v_pages[:, sp]),
                    k_scales=k.k_scales.at[:, dp].set(k.k_scales[:, sp]),
                    v_scales=k.v_scales.at[:, dp].set(k.v_scales[:, sp]),
                )

            return jax.shard_map(
                _body, mesh=mesh, in_specs=(kv_specs, P(), P()), out_specs=kv_specs, check_vma=False,
            )(kv, src_p, dst_p)

        return _copy

    def _build_reset_slot_fn(self):
        kv_specs = self._kv_specs
        dkv_specs = self._dkv_specs
        mesh = self.mesh
        has_dkv = self.dkv is not None

        if has_dkv:
            @jax.jit(donate_argnums=(0, 1))
            def _reset_both(kv: MiniTP4KVCache, dkv: MiniDSparkKVCache, dst: jax.Array):
                def _body(k, dk, d):
                    nk = k._replace(
                        swa_ring_pos=k.swa_ring_pos.at[d].set(-1),
                        k_conv=k.k_conv.at[:, d].set(0),
                        v_conv=k.v_conv.at[:, d].set(0),
                        attn_conv=k.attn_conv.at[:, d].set(0),
                        mlp_conv=k.mlp_conv.at[:, d].set(0),
                    )
                    ndk = dk._replace(
                        ctx_pos_swa=dk.ctx_pos_swa.at[d].set(-1),
                        last_f_rnn=dk.last_f_rnn.at[d].set(0),
                    )
                    return nk, ndk

                return jax.shard_map(
                    _body,
                    mesh=mesh,
                    in_specs=(kv_specs, dkv_specs, P()),
                    out_specs=(kv_specs, dkv_specs),
                    check_vma=False,
                )(kv, dkv, dst)

            return _reset_both

        @jax.jit(donate_argnums=(0,))
        def _reset(kv: MiniTP4KVCache, dst: jax.Array) -> MiniTP4KVCache:
            def _body(k, d):
                return k._replace(
                    swa_ring_pos=k.swa_ring_pos.at[d].set(-1),
                    k_conv=k.k_conv.at[:, d].set(0),
                    v_conv=k.v_conv.at[:, d].set(0),
                    attn_conv=k.attn_conv.at[:, d].set(0),
                    mlp_conv=k.mlp_conv.at[:, d].set(0),
                )

            return jax.shard_map(
                _body, mesh=mesh, in_specs=(kv_specs, P()), out_specs=kv_specs, check_vma=False,
            )(kv, dst)

        return _reset

    def _build_restore_slot_fn(self):
        kv_specs = self._kv_specs
        dkv_specs = self._dkv_specs
        mesh = self.mesh
        has_dkv = self.dkv is not None

        sh_swa = P(None, "tp", None, None)
        sh_swa_sc = P(None, "tp", None)
        sh_kv_conv = P(None, None, "tp")
        rep = P()

        if has_dkv:
            @jax.jit(donate_argnums=(0, 1))
            def _restore_both(
                kv, dkv, dst,
                swa_k, swa_v, swa_ks, swa_vs, swa_rp, kc, vc, ac, mc,
                dk_swa, dv_swa, dpos_swa, df_rnn,
            ):
                def _body(k, dk, d, sk, sv, sks, svs, srp, kc_, vc_, ac_, mc_, dks, dvs, dps, dfr):
                    nk = k._replace(
                        swa_k_ring=k.swa_k_ring.at[:, d].set(sk),
                        swa_v_ring=k.swa_v_ring.at[:, d].set(sv),
                        swa_k_sc=k.swa_k_sc.at[:, d].set(sks),
                        swa_v_sc=k.swa_v_sc.at[:, d].set(svs),
                        swa_ring_pos=k.swa_ring_pos.at[d].set(srp),
                        k_conv=k.k_conv.at[:, d].set(kc_),
                        v_conv=k.v_conv.at[:, d].set(vc_),
                        attn_conv=k.attn_conv.at[:, d].set(ac_),
                        mlp_conv=k.mlp_conv.at[:, d].set(mc_),
                    )
                    ndk = dk._replace(
                        k_ctx_swa=dk.k_ctx_swa.at[:, d].set(dks),
                        v_ctx_swa=dk.v_ctx_swa.at[:, d].set(dvs),
                        ctx_pos_swa=dk.ctx_pos_swa.at[d].set(dps),
                        last_f_rnn=dk.last_f_rnn.at[d].set(dfr),
                    )
                    return nk, ndk

                return jax.shard_map(
                    _body,
                    mesh=mesh,
                    in_specs=(
                        kv_specs, dkv_specs, rep,
                        sh_swa, sh_swa, sh_swa_sc, sh_swa_sc, rep, sh_kv_conv, sh_kv_conv, rep, rep,
                        sh_swa, sh_swa, rep, rep,
                    ),
                    out_specs=(kv_specs, dkv_specs),
                    check_vma=False,
                )(kv, dkv, dst, swa_k, swa_v, swa_ks, swa_vs, swa_rp, kc, vc, ac, mc, dk_swa, dv_swa, dpos_swa, df_rnn)

            return _restore_both

        @jax.jit(donate_argnums=(0,))
        def _restore(kv, dst, swa_k, swa_v, swa_ks, swa_vs, swa_rp, kc, vc, ac, mc):
            def _body(k, d, sk, sv, sks, svs, srp, kc_, vc_, ac_, mc_):
                return k._replace(
                    swa_k_ring=k.swa_k_ring.at[:, d].set(sk),
                    swa_v_ring=k.swa_v_ring.at[:, d].set(sv),
                    swa_k_sc=k.swa_k_sc.at[:, d].set(sks),
                    swa_v_sc=k.swa_v_sc.at[:, d].set(svs),
                    swa_ring_pos=k.swa_ring_pos.at[d].set(srp),
                    k_conv=k.k_conv.at[:, d].set(kc_),
                    v_conv=k.v_conv.at[:, d].set(vc_),
                    attn_conv=k.attn_conv.at[:, d].set(ac_),
                    mlp_conv=k.mlp_conv.at[:, d].set(mc_),
                )

            return jax.shard_map(
                _body,
                mesh=mesh,
                in_specs=(kv_specs, rep, sh_swa, sh_swa, sh_swa_sc, sh_swa_sc, rep, sh_kv_conv, sh_kv_conv, rep, rep),
                out_specs=kv_specs,
                check_vma=False,
            )(kv, dst, swa_k, swa_v, swa_ks, swa_vs, swa_rp, kc, vc, ac, mc)

        return _restore

    def _build_extract_slot_fn(self):
        kv_specs = self._kv_specs
        dkv_specs = self._dkv_specs
        mesh = self.mesh
        has_dkv = self.dkv is not None

        sh_swa = P(None, "tp", None, None)
        sh_swa_sc = P(None, "tp", None)
        sh_kv_conv = P(None, None, "tp")
        rep = P()

        if has_dkv:
            @jax.jit
            def _extract_both(kv: MiniTP4KVCache, dkv: MiniDSparkKVCache, src: jax.Array):
                def _body(k, dk, s):
                    return (
                        k.swa_k_ring[:, s], k.swa_v_ring[:, s], k.swa_k_sc[:, s], k.swa_v_sc[:, s],
                        k.swa_ring_pos[s], k.k_conv[:, s], k.v_conv[:, s], k.attn_conv[:, s], k.mlp_conv[:, s],
                        dk.k_ctx_swa[:, s], dk.v_ctx_swa[:, s], dk.ctx_pos_swa[s], dk.last_f_rnn[s],
                    )

                return jax.shard_map(
                    _body,
                    mesh=mesh,
                    in_specs=(kv_specs, dkv_specs, rep),
                    out_specs=(
                        sh_swa, sh_swa, sh_swa_sc, sh_swa_sc, rep, sh_kv_conv, sh_kv_conv, rep, rep,
                        sh_swa, sh_swa, rep, rep,
                    ),
                    check_vma=False,
                )(kv, dkv, src)

            return _extract_both

        @jax.jit
        def _extract(kv: MiniTP4KVCache, src: jax.Array):
            def _body(k, s):
                return (
                    k.swa_k_ring[:, s], k.swa_v_ring[:, s], k.swa_k_sc[:, s], k.swa_v_sc[:, s],
                    k.swa_ring_pos[s], k.k_conv[:, s], k.v_conv[:, s], k.attn_conv[:, s], k.mlp_conv[:, s],
                )

            return jax.shard_map(
                _body,
                mesh=mesh,
                in_specs=(kv_specs, rep),
                out_specs=(sh_swa, sh_swa, sh_swa_sc, sh_swa_sc, rep, sh_kv_conv, sh_kv_conv, rep, rep),
                check_vma=False,
            )(kv, src)

        return _extract

    def _put_sharded(self, arr: np.ndarray, spec: P) -> jax.Array:
        np_arr = np.asarray(arr)
        return jax.make_array_from_callback(
            np_arr.shape,
            NamedSharding(self.mesh, spec),
            lambda idx: np.ascontiguousarray(np_arr[idx]),
        )

    def _put_rep(self, arr: Any, dtype: Any | None = None) -> jax.Array:
        np_arr = np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)
        return jax.device_put(np_arr, self._rep_sharding)

    def _alloc_page(self, owner_id: str = "mini-tp4") -> int:
        if not self._free_pages:
            raise KVPagePoolExhausted((owner_id,))
        p = self._free_pages.pop()
        self._page_refcount[p] = 1
        return p

    def _release_page(self, p: int) -> None:
        rc = self._page_refcount.get(p, 0) - 1
        if rc <= 0:
            self._page_refcount.pop(p, None)
            self._free_pages.append(p)
        else:
            self._page_refcount[p] = rc

    def pin_pages(self, pages: Sequence[int]) -> None:
        """Increment refcount on existing physical pages (for prefix cache ownership)."""
        for p in pages:
            pi = int(p)
            if pi not in self._page_refcount:
                raise ValueError(f"Cannot pin unallocated physical page {pi}")
            self._page_refcount[pi] += 1

    def unpin_pages(self, pages: Sequence[int]) -> None:
        """Decrement refcount on physical pages and return to free pool when zero."""
        for p in pages:
            self._release_page(int(p))

    def free_page_count(self) -> int:
        return len(self._free_pages)

    def free_slot_count(self) -> int:
        return len(self._free_slots)

    def slot_pages(self, slot_id: int) -> list[int]:
        return list(self._slots[slot_id].pages)

    def _copy_page(self, old_p: int, new_p: int) -> None:
        if self.dkv is not None:
            self.kv, self.dkv = self._copy_page_fn(self.kv, self.dkv, jnp.int32(old_p), jnp.int32(new_p))
        else:
            self.kv = self._copy_page_fn(self.kv, jnp.int32(old_p), jnp.int32(new_p))

    def _ensure_pages(self, st: _SlotState, target_len: int) -> None:
        needed = (target_len + PAGE_SIZE - 1) // PAGE_SIZE
        if needed > self.max_pages_per_seq:
            raise ValueError(f"Sequence length {target_len} exceeds max_pages_per_seq={self.max_pages_per_seq}")
        # Copy-on-write any writable tail page (`pi >= st.position // PAGE_SIZE`) shared with another slot/cache.
        write_start_page = st.position // PAGE_SIZE
        owner_id = f"slot-{st.slot_id}"
        for pi in range(write_start_page, len(st.pages)):
            old_p = st.pages[pi]
            if self._page_refcount.get(old_p, 0) > 1:
                new_p = self._alloc_page(owner_id)
                if pi == write_start_page and (st.position % PAGE_SIZE) != 0:
                    self._copy_page(old_p, new_p)
                self._release_page(old_p)
                st.pages[pi] = new_p
        while len(st.pages) < needed:
            st.pages.append(self._alloc_page(owner_id))

    def allocate_slot(self) -> int:
        if not self._free_slots:
            raise RuntimeError("Out of active sequence slots in MiniTP4Engine")
        sid = self._free_slots.pop()
        self._slots[sid] = _SlotState(slot_id=sid)
        if self.dkv is not None:
            self.kv, self.dkv = self._reset_slot_fn(self.kv, self.dkv, jnp.int32(sid))
        else:
            self.kv = self._reset_slot_fn(self.kv, jnp.int32(sid))
        return sid

    def fork_slot(self, src_slot: int) -> int:
        """Fork a sequence slot, sharing all global KV pages via refcounting (zero 400K page copy)."""
        src = self._slots[src_slot]
        if not self._free_slots:
            raise RuntimeError("Out of active sequence slots in MiniTP4Engine")
        dst_id = self._free_slots.pop()
        if self.dkv is not None:
            self.kv, self.dkv = self._copy_slot_fn(self.kv, self.dkv, jnp.int32(src_slot), jnp.int32(dst_id))
        else:
            self.kv = self._copy_slot_fn(self.kv, jnp.int32(src_slot), jnp.int32(dst_id))
        used_pages = (src.position + PAGE_SIZE - 1) // PAGE_SIZE
        shared = list(src.pages[:used_pages])
        for p in shared:
            self._page_refcount[p] = self._page_refcount.get(p, 0) + 1
        self._slots[dst_id] = _SlotState(slot_id=dst_id, position=src.position, pages=shared)
        return dst_id

    def free_slot(self, slot_id: int) -> None:
        st = self._slots.pop(slot_id, None)
        if st is None:
            return
        for p in st.pages:
            self._release_page(p)
        self._free_slots.append(slot_id)

    def slot_position(self, slot_id: int) -> int:
        return self._slots[slot_id].position

    def ensure_slot_pages(self, slot_id: int, target_len: int) -> None:
        """Ensure `slot_id` owns writable pages through `target_len` tokens (COW if shared)."""
        self._ensure_pages(self._slots[slot_id], int(target_len))

    def advance_slot_position(self, slot_id: int, delta: int) -> None:
        st = self._slots.get(slot_id)
        if st is not None:
            st.position += int(delta)

    def extract_slot_snapshot(self, slot_id: int) -> MiniSlotBoundarySnapshot:
        """Extract host-side SWA + ShortConv (+ DSpark SWA/RNN) boundary snapshot via one compiled slice."""
        st = self._slots[slot_id]
        sid_arr = self._put_rep(slot_id, np.int32)
        if self.dkv is not None:
            outs = self._extract_slot_fn(self.kv, self.dkv, sid_arr)
            host = [np.array(a) for a in outs]
            return MiniSlotBoundarySnapshot(
                position=st.position,
                swa_k_ring=host[0], swa_v_ring=host[1], swa_k_sc=host[2], swa_v_sc=host[3],
                swa_ring_pos=host[4], k_conv=host[5], v_conv=host[6], attn_conv=host[7], mlp_conv=host[8],
                dspark_k_ctx_swa=host[9], dspark_v_ctx_swa=host[10],
                dspark_ctx_pos_swa=host[11], dspark_last_f_rnn=host[12],
            )
        outs = self._extract_slot_fn(self.kv, sid_arr)
        host = [np.array(a) for a in outs]
        return MiniSlotBoundarySnapshot(
            position=st.position,
            swa_k_ring=host[0], swa_v_ring=host[1], swa_k_sc=host[2], swa_v_sc=host[3],
            swa_ring_pos=host[4], k_conv=host[5], v_conv=host[6], attn_conv=host[7], mlp_conv=host[8],
        )

    def restore_slot_snapshot(
        self,
        slot_id: int,
        snapshot: MiniSlotBoundarySnapshot,
        shared_pages: Sequence[int],
    ) -> None:
        """Bind `slot_id` onto pinned `shared_pages` and restore its SWA/ShortConv/DSpark boundary state."""
        st = self._slots[slot_id]
        pages_list = [int(p) for p in shared_pages]
        self.pin_pages(pages_list)
        for p in st.pages:
            self._release_page(p)
        st.pages = pages_list
        st.position = int(snapshot.position)

        sh_swa = P(None, "tp", None, None)
        sh_swa_sc = P(None, "tp", None)
        sh_kv_conv = P(None, None, "tp")
        rep = P()
        args = (
            self._put_sharded(snapshot.swa_k_ring, sh_swa),
            self._put_sharded(snapshot.swa_v_ring, sh_swa),
            self._put_sharded(snapshot.swa_k_sc, sh_swa_sc),
            self._put_sharded(snapshot.swa_v_sc, sh_swa_sc),
            self._put_sharded(snapshot.swa_ring_pos, rep),
            self._put_sharded(snapshot.k_conv, sh_kv_conv),
            self._put_sharded(snapshot.v_conv, sh_kv_conv),
            self._put_sharded(snapshot.attn_conv, rep),
            self._put_sharded(snapshot.mlp_conv, rep),
        )
        if self.dkv is not None:
            if (
                snapshot.dspark_k_ctx_swa is None
                or snapshot.dspark_v_ctx_swa is None
                or snapshot.dspark_ctx_pos_swa is None
                or snapshot.dspark_last_f_rnn is None
            ):
                raise ValueError("Snapshot is missing DSpark state required by this engine")
            d_args = (
                self._put_sharded(snapshot.dspark_k_ctx_swa, sh_swa),
                self._put_sharded(snapshot.dspark_v_ctx_swa, sh_swa),
                self._put_sharded(snapshot.dspark_ctx_pos_swa, rep),
                self._put_sharded(snapshot.dspark_last_f_rnn, rep),
            )
            self.kv, self.dkv = self._restore_slot_fn(self.kv, self.dkv, jnp.int32(slot_id), *args, *d_args)
        else:
            self.kv = self._restore_slot_fn(self.kv, jnp.int32(slot_id), *args)

    def _jit_packed_step(self, body, has_ds: bool, *, out_spec: Any = None):
        """One replicated request buffer in, one result PyTree out; donate only the KV pools."""
        eff_out_spec = P() if out_spec is None else out_spec
        inputs = (self._w_specs, self._kv_specs, P())
        outputs = (eff_out_spec, self._kv_specs)
        if has_ds:
            inputs += (self._dw_specs, self._dkv_specs)
            outputs += (self._dkv_specs,)
        mapped = jax.shard_map(body, mesh=self.mesh, in_specs=inputs, out_specs=outputs, check_vma=False)
        return jax.jit(mapped, donate_argnums=(1, 4) if has_ds else (1,), compiler_options=self._tpu_opts)

    def _run_packed_step_dev(self, fn, request: jax.Array) -> Any:
        if self.has_dspark:
            out, self.kv, self.dkv = fn(self.weights, self.kv, request, self.dspark_weights, self.dkv)
        else:
            out, self.kv = fn(self.weights, self.kv, request)
        return out

    def _run_packed_step(self, fn, packed: np.ndarray) -> Any:
        return self._run_packed_step_dev(fn, self._put_rep(packed))

    def _prefill_request(
        self, st: _SlotState, ids: np.ndarray, bucket: int, *, readout: bool,
    ) -> np.ndarray:
        # Header, padded tokens and the physical block table share one H2D transfer.
        packed = np.zeros(4 + bucket + self.max_pages_per_seq, dtype=np.int32)
        packed[:4] = st.slot_id, st.position, len(ids), readout
        packed[4 : 4 + len(ids)] = ids
        packed[4 + bucket : 4 + bucket + len(st.pages)] = st.pages
        return packed

    def _get_prefill_fn(self, chunk_width: int, return_logits: bool):
        has_ds = self.has_dspark
        key = (chunk_width, return_logits, has_ds)
        with self._fn_cache_lock:
            fn = self._prefill_fns.get(key)
            if fn is None:
                use_pallas = self.use_pallas

                def run(w, kv, packed, *ds):
                    sid, pos, n_valid, readout = packed[:4]
                    return _mini_tp4_prefill_body(
                        w, kv, packed[4 : 4 + chunk_width], sid, pos, n_valid,
                        packed[4 + chunk_width :], *ds,
                        use_pallas=use_pallas, return_logits=return_logits, readout=readout != 0,
                    )

                fn = self._jit_packed_step(run, has_ds)
                self._prefill_fns[key] = fn
        return fn

    def _get_decode_fn(self, bsz: int, q_len: int, return_logits: bool):
        has_ds = self.has_dspark
        key = (bsz, q_len, return_logits, has_ds)
        fn = self._decode_fns.get(key)
        if fn is None:
            w_specs = self._w_specs
            kv_specs = self._kv_specs
            dw_specs = self._dw_specs
            dkv_specs = self._dkv_specs
            mesh = self.mesh
            use_pallas = self.use_pallas

            if has_ds:
                def _run_ds(w, kv, ids, sids, qpos, slens, bts, vmask, sh_pages, dw, dkv):
                    body = functools.partial(
                        _mini_tp4_decode_body,
                        use_pallas=use_pallas,
                        return_logits=return_logits,
                    )
                    return jax.shard_map(
                        body,
                        mesh=mesh,
                        in_specs=(w_specs, kv_specs, P(), P(), P(), P(), P(), P(), P(), dw_specs, dkv_specs),
                        out_specs=(P(), kv_specs, dkv_specs),
                        check_vma=False,
                    )(w, kv, ids, sids, qpos, slens, bts, vmask, sh_pages, dw, dkv)

                fn = jax.jit(_run_ds, donate_argnums=(1, 10), compiler_options=self._tpu_opts)
            else:
                def _run(w, kv, ids, sids, qpos, slens, bts, vmask, sh_pages):
                    body = functools.partial(
                        _mini_tp4_decode_body,
                        use_pallas=use_pallas,
                        return_logits=return_logits,
                    )
                    return jax.shard_map(
                        body,
                        mesh=mesh,
                        in_specs=(w_specs, kv_specs, P(), P(), P(), P(), P(), P(), P()),
                        out_specs=(P(), kv_specs),
                        check_vma=False,
                    )(w, kv, ids, sids, qpos, slens, bts, vmask, sh_pages)

                fn = jax.jit(_run, donate_argnums=(1,), compiler_options=self._tpu_opts)
            self._decode_fns[key] = fn
        return fn

    def _decode_request(
        self,
        slot_ids: Sequence[int],
        tokens: Sequence[int],
        bucket: int,
        q_len: int,
        temperatures: Sequence[float] | None,
        top_ps: Sequence[float] | None,
        shared_prefix_pages: int,
        *,
        ignore_eos: Sequence[bool] | None = None,
        anchor_only: bool = False,
        preallocate_lookahead: bool = False,
    ) -> np.ndarray:
        """Pack the step once, including page mappings after allocation/copy-on-write.

        Pass 1 guarantees mandatory pages (`position + q_len`) for every active row before
        optional Pass 2 pre-allocates lookahead pages (`position + 2 * q_len`) so chained
        on-device steps never overrun their block table.
        """
        packed = np.zeros((bucket, _DECODE_HEADER + self.max_pages_per_seq), dtype=np.int32)
        floats = packed.view(np.float32)
        floats[:, _TOP_P] = 1.0
        max_ctx_pages = self.max_pages_per_seq * PAGE_SIZE
        # Pass 1: mandatory pages for every active slot
        for sid in slot_ids:
            st = self._slots[sid]
            self._ensure_pages(st, st.position + q_len)
        # Pass 2: optional lookahead pages for async 1-step pipelining
        if preallocate_lookahead:
            for sid in slot_ids:
                st = self._slots[sid]
                la_target = st.position + 2 * q_len
                if la_target <= max_ctx_pages:
                    try:
                        self._ensure_pages(st, la_target)
                    except (KVPagePoolExhausted, RuntimeError, ValueError):
                        break
        for i, sid in enumerate(slot_ids):
            st = self._slots[sid]
            packed[i, _TOKEN] = tokens[i]
            packed[i, _POS] = st.position
            packed[i, _SLOT] = sid
            packed[i, _VALID] = 1
            if temperatures is not None:
                floats[i, _TEMP] = temperatures[i]
            if top_ps is not None:
                floats[i, _TOP_P] = top_ps[i]
            if ignore_eos is not None:
                packed[i, _IGNORE_EOS] = ignore_eos[i]
            packed[i, _DECODE_HEADER : _DECODE_HEADER + len(st.pages)] = st.pages
        packed[0, _SEED] = self._next_seed()
        packed[0, _SHARED] = shared_prefix_pages
        packed[0, _ANCHOR_ONLY] = anchor_only
        return packed

    def _get_plain_sampled_fn(self, bsz: int):
        has_ds = self.has_dspark
        stop_ids = self.stop_token_ids
        key = (bsz, has_ds, stop_ids)
        with self._fn_cache_lock:
            fn = self._plain_sampled_fns.get(key)
            if fn is None:
                use_pallas = self.use_pallas

                def run(w, kv, m, *ds):
                    pos = m[:, _POS]
                    valid_rows = m[:, _VALID] != 0
                    ignore_eos = m[:, _IGNORE_EOS] != 0
                    res = _mini_tp4_plain_sampled_body(
                        w, kv, m[:, _TOKEN, None], m[:, _SLOT], pos[:, None], pos,
                        m[:, _DECODE_HEADER:], valid_rows, m[0, _SHARED],
                        lax.bitcast_convert_type(m[:, _TEMP], jnp.float32),
                        lax.bitcast_convert_type(m[:, _TOP_P], jnp.float32),
                        m[0, _SEED], *ds, use_pallas=use_pallas,
                    )
                    next_toks = res[0]
                    hit_stop = jnp.zeros((bsz,), dtype=jnp.bool_)
                    for st_id in stop_ids:
                        hit_stop = hit_stop | (next_toks == jnp.int32(st_id))
                    hit_stop = hit_stop & valid_rows & (~ignore_eos)
                    next_meta = _advance_mini_plain_meta(m, next_toks, hit_stop)
                    if has_ds:
                        return (next_toks, next_meta), res[1], res[2]
                    return (next_toks, next_meta), res[1]

                fn = self._jit_packed_step(run, has_ds, out_spec=(P(), P()))
                self._plain_sampled_fns[key] = fn
        return fn

    def _get_dspark_fn(self, bsz: int, draft_depth: int, stochastic_mode: str):
        stop_ids = self.stop_token_ids
        key = (bsz, draft_depth, stochastic_mode, stop_ids)
        with self._fn_cache_lock:
            fn = self._dspark_fns.get(key)
            if fn is None:
                use_pallas = self.use_pallas
                q_len = int(draft_depth) + 1

                def run(w, kv, m, dw, dkv):
                    valid_rows = m[:, _VALID] != 0
                    ignore_eos = m[:, _IGNORE_EOS] != 0
                    emitted, counts, new_kv, new_dkv = _mini_tp4_dspark_step_body(
                        w, kv, dw, dkv, m[:, _TOKEN], m[:, _SLOT], m[:, _POS],
                        m[:, _DECODE_HEADER:], valid_rows, m[0, _SHARED],
                        lax.bitcast_convert_type(m[:, _TEMP], jnp.float32),
                        lax.bitcast_convert_type(m[:, _TOP_P], jnp.float32),
                        ignore_eos, m[0, _SEED], m[0, _ANCHOR_ONLY] != 0,
                        draft_depth=draft_depth, stochastic_mode=stochastic_mode,
                        stop_token_ids=stop_ids, use_pallas=use_pallas,
                    )
                    if stop_ids:
                        q_iota = jnp.arange(q_len, dtype=jnp.int32)[None, :]
                        is_stop = jnp.zeros((bsz, q_len), dtype=jnp.bool_)
                        for st_id in stop_ids:
                            is_stop = is_stop | (emitted == jnp.int32(st_id))
                        hit_stop = jnp.any(is_stop & (q_iota < counts[:, None]), axis=1) & valid_rows & (~ignore_eos)
                    else:
                        hit_stop = jnp.zeros((bsz,), dtype=jnp.bool_)
                    next_meta = _advance_mini_dspark_meta(m, emitted, counts, hit_stop)
                    return (emitted, counts, next_meta), new_kv, new_dkv

                fn = self._jit_packed_step(run, True, out_spec=(P(), P(), P()))
                self._dspark_fns[key] = fn
        return fn

    def _sds_tree(self, tree: Any) -> Any:
        return jax.tree_util.tree_map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding),
            tree,
        )

    def _sds_rep(self, shape: tuple[int, ...], dtype: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(self.mesh, P()))

    def _compile_packed_step(self, fn, shape: tuple[int, ...]):
        args = (self._sds_tree(self.weights), self._sds_tree(self.kv), self._sds_rep(shape, jnp.int32))
        if self.has_dspark:
            args += (self._sds_tree(self.dspark_weights), self._sds_tree(self.dkv))
        return fn.lower(*args).compile()

    def compile_prefill(self, bucket_width: int, return_logits: bool = True) -> Any:
        """Buffer-free AOT compile of one prefill chunk shape (thread-safe alongside live traffic)."""
        has_ds = self.has_dspark
        key = (int(bucket_width), bool(return_logits), has_ds)
        with self._fn_cache_lock:
            comp = self._compiled_prefill.get(key)
        if comp is not None:
            return comp
        fn = self._get_prefill_fn(int(bucket_width), bool(return_logits))
        comp = self._compile_packed_step(fn, (4 + int(bucket_width) + self.max_pages_per_seq,))
        with self._fn_cache_lock:
            self._compiled_prefill.setdefault(key, comp)
            return self._compiled_prefill[key]

    def compile_plain_sampled(self, bsz: int) -> Any:
        """Buffer-free AOT compile of one batched Q=1 sampled decode shape (thread-safe)."""
        has_ds = self.has_dspark
        key = (int(bsz), has_ds, self.stop_token_ids)
        with self._fn_cache_lock:
            comp = self._compiled_plain_sampled.get(key)
        if comp is not None:
            return comp
        fn = self._get_plain_sampled_fn(int(bsz))
        comp = self._compile_packed_step(fn, (int(bsz), _DECODE_HEADER + self.max_pages_per_seq))
        with self._fn_cache_lock:
            self._compiled_plain_sampled.setdefault(key, comp)
            return self._compiled_plain_sampled[key]

    def compile_dspark(self, bsz: int, draft_depth: int, stochastic_mode: str = "greedy") -> Any:
        """Buffer-free AOT compile of one fused DSpark draft+verify shape (thread-safe)."""
        if not self.has_dspark:
            raise RuntimeError("compile_dspark called without loaded DSpark weights")
        key = (int(bsz), int(draft_depth), str(stochastic_mode), self.stop_token_ids)
        with self._fn_cache_lock:
            comp = self._compiled_dspark.get(key)
        if comp is not None:
            return comp
        fn = self._get_dspark_fn(int(bsz), int(draft_depth), str(stochastic_mode))
        comp = self._compile_packed_step(fn, (int(bsz), _DECODE_HEADER + self.max_pages_per_seq))
        with self._fn_cache_lock:
            self._compiled_dspark.setdefault(key, comp)
            return self._compiled_dspark[key]

    def is_prefill_warm(self, bucket_width: int, return_logits: bool = True) -> bool:
        return (int(bucket_width), bool(return_logits), self.has_dspark) in self._compiled_prefill

    def is_plain_sampled_warm(self, bsz: int) -> bool:
        return (int(bsz), self.has_dspark, self.stop_token_ids) in self._compiled_plain_sampled

    def is_dspark_warm(self, bsz: int, draft_depth: int, stochastic_mode: str = "greedy") -> bool:
        return (int(bsz), int(draft_depth), str(stochastic_mode), self.stop_token_ids) in self._compiled_dspark

    def warmup(
        self,
        *,
        prefill_chunk: int = 2048,
        include_scoring_logits: bool = True,
        dspark_batches: Sequence[tuple[int, int]] = (),
        dspark_modes: Sequence[str] = ("greedy",),
    ) -> dict[str, float]:
        """Compile essential TPU shapes up front so live requests never compile under timing."""
        import sys
        import time

        timings: dict[str, float] = {}
        sid = self.allocate_slot()
        try:
            st = self._slots[sid]
            self._ensure_pages(st, 1)
            bt_1d = jnp.asarray(self._block_table_array(st))

            t0 = time.perf_counter()
            fn_pf = self._get_prefill_fn(prefill_chunk, True)
            packed = self._prefill_request(st, np.empty(0, np.int32), prefill_chunk, readout=True)
            out_pf = self._run_packed_step(fn_pf, packed)
            jax.block_until_ready((out_pf, self.kv, self.dkv))
            dt = time.perf_counter() - t0
            timings[f"prefill_{prefill_chunk}_s"] = dt
            print(f"[mini-tp4 warmup] prefill_{prefill_chunk} compiled in {dt:.1f}s", file=sys.stderr, flush=True)

            bt_2d = bt_1d[None, :]
            shapes = [(False, "decode_b1_q1_greedy_s")]
            if include_scoring_logits:
                shapes.append((True, "decode_b1_q1_logits_s"))
            for ret_logits, label in shapes:
                t0 = time.perf_counter()
                fn_dec = self._get_decode_fn(1, 1, ret_logits)
                if self.has_dspark:
                    out_d, self.kv, self.dkv = fn_dec(
                        self.weights, self.kv,
                        jnp.zeros((1, 1), dtype=jnp.int32),
                        jnp.asarray([sid], dtype=jnp.int32),
                        jnp.zeros((1, 1), dtype=jnp.int32),
                        jnp.zeros((1,), dtype=jnp.int32),
                        bt_2d, jnp.zeros((1, 1), dtype=jnp.bool_), jnp.int32(0),
                        self.dspark_weights, self.dkv,
                    )
                    jax.block_until_ready((out_d, self.kv, self.dkv))
                else:
                    out_d, self.kv = fn_dec(
                        self.weights, self.kv,
                        jnp.zeros((1, 1), dtype=jnp.int32),
                        jnp.asarray([sid], dtype=jnp.int32),
                        jnp.zeros((1, 1), dtype=jnp.int32),
                        jnp.zeros((1,), dtype=jnp.int32),
                        bt_2d, jnp.zeros((1, 1), dtype=jnp.bool_), jnp.int32(0),
                    )
                    jax.block_until_ready((out_d, self.kv))
                dt = time.perf_counter() - t0
                timings[label] = dt
                print(f"[mini-tp4 warmup] {label} compiled in {dt:.1f}s", file=sys.stderr, flush=True)

            if self.has_dspark:
                ds_targets = list(dspark_batches) if dspark_batches else [(1, max(1, self.draft_depth))]
                for b_ds, k_ds in ds_targets:
                    for smode in dspark_modes:
                        label = f"dspark_b{b_ds}_k{k_ds}_{smode}_s"
                        t0 = time.perf_counter()
                        fn_ds = self._get_dspark_fn(b_ds, k_ds, smode)
                        packed = np.zeros((b_ds, _DECODE_HEADER + self.max_pages_per_seq), np.int32)
                        packed[:, _SLOT] = sid
                        packed[:, _DECODE_HEADER:] = self._block_table_array(st)
                        packed[:, _SEED] = 1
                        packed.view(np.float32)[:, _TOP_P] = 1.0
                        result = self._run_packed_step(fn_ds, packed)
                        jax.block_until_ready((result, self.kv, self.dkv))
                        dt = time.perf_counter() - t0
                        timings[label] = dt
                        print(f"[mini-tp4 warmup] {label} compiled in {dt:.1f}s", file=sys.stderr, flush=True)
        finally:
            self.free_slot(sid)
        return timings

    def _block_table_array(self, st: _SlotState) -> np.ndarray:
        bt = np.zeros((self.max_pages_per_seq,), dtype=np.int32)
        if st.pages:
            bt[: len(st.pages)] = st.pages
        return bt

    @staticmethod
    def _choose_prefill_bucket(remaining: int, max_chunk: int = 1024) -> int:
        if remaining >= max_chunk:
            return max_chunk
        for b in MINI_PREFILL_BUCKETS:
            if b >= remaining:
                return min(b, max_chunk)
        return max_chunk

    def prefill_chunk(
        self,
        slot_id: int,
        token_ids: Sequence[int],
        *,
        return_logits: bool = True,
        bucket_width: int | None = None,
        readout: bool = True,
    ) -> jax.Array | None:
        """Return last-token logits or a greedy token; intermediate chunks can request cache updates only."""
        ids_np = np.asarray(token_ids, dtype=np.int32)
        take = len(ids_np)
        if ids_np.ndim != 1 or take == 0:
            raise ValueError("Expected non-empty 1D chunk token_ids")
        st = self._slots[slot_id]
        if take == 1 and bucket_width is None and readout:
            out = self.decode_step([slot_id], [[int(ids_np[0])]], return_logits=return_logits)
            return out[0, 0]

        use_single_tpu_bucket = _should_use_pallas(self.use_pallas)
        if bucket_width is None:
            bucket = 2048 if use_single_tpu_bucket else self._choose_prefill_bucket(take, max_chunk=max(2048, take))
        else:
            bucket = int(bucket_width)
        if take > bucket:
            raise ValueError(f"Chunk length {take} exceeds bucket_width={bucket}")

        self._ensure_pages(st, st.position + take)
        packed = self._prefill_request(st, ids_np, bucket, readout=readout)
        eff_ret_logits = True if use_single_tpu_bucket else return_logits
        pf_key = (bucket, eff_ret_logits, self.has_dspark)
        fn = self._compiled_prefill.get(pf_key) or self._get_prefill_fn(bucket, eff_ret_logits)
        out = self._run_packed_step(fn, packed)
        st.position += take
        if not readout:
            return None
        if not return_logits and eff_ret_logits:
            return jnp.argmax(out).astype(jnp.int32)
        return out

    def prefill(
        self,
        slot_id: int,
        token_ids: Sequence[int],
        *,
        return_logits: bool = True,
        max_chunk: int = 2048,
    ) -> jax.Array:
        """Prefill arbitrary length token sequence into `slot_id` using padded warm buckets."""
        ids_np = np.asarray(token_ids, dtype=np.int32)
        if ids_np.ndim != 1 or len(ids_np) == 0:
            raise ValueError("Expected non-empty 1D token_ids")
        st = self._slots[slot_id]
        # Single-token advance uses Q=1 decode when warmed (e.g. eval_mini scoring) or before
        # serving prefill warmup; when serving prefill buckets are warm, pad into warm prefill
        # so 1-token probes never trigger live XLA compilation under `_exec_lock`.
        decode_1_warm = (1, 1, bool(return_logits), self.has_dspark) in self._decode_fns
        if len(ids_np) == 1 and (decode_1_warm or not self._compiled_prefill):
            out = self.decode_step([slot_id], [[int(ids_np[0])]], return_logits=return_logits)
            return out[0, 0]

        self._ensure_pages(st, st.position + len(ids_np))

        import sys
        import time

        offset = 0
        out = None
        last_ret_logits = False
        t_start = time.perf_counter()
        use_single_tpu_bucket = _should_use_pallas(self.use_pallas)
        log_progress = len(ids_np) >= 16384
        next_log = 32768
        while offset < len(ids_np):
            rem = len(ids_np) - offset
            # Pad chunks directly into the smallest already-warm prefill bucket (or `max_chunk` on TPU)
            # with `n_valid_tokens` tail-skipping and unified `return_logits=True` so live prefills and
            # canary probes never trigger extra XLA compilations under `_exec_lock`.
            capped_rem = min(rem, max_chunk)
            warm_pf = [
                b for (b, ret_l, has_ds) in self._compiled_prefill
                if has_ds == self.has_dspark and ret_l and b >= capped_rem
            ]
            if warm_pf:
                bucket = min(warm_pf)
            elif use_single_tpu_bucket:
                bucket = max_chunk
            else:
                bucket = self._choose_prefill_bucket(rem, max_chunk=max_chunk)
            take = min(rem, bucket)
            is_last = (offset + take) == len(ids_np)
            warm_ret_true = (bucket, True, self.has_dspark) in self._compiled_prefill
            eff_ret_logits = True if (use_single_tpu_bucket or warm_ret_true) else (return_logits and is_last)
            last_ret_logits = eff_ret_logits
            pf_key = (bucket, eff_ret_logits, self.has_dspark)
            fn = self._compiled_prefill.get(pf_key) or self._get_prefill_fn(bucket, eff_ret_logits)
            packed = self._prefill_request(st, ids_np[offset : offset + take], bucket, readout=is_last)
            out = self._run_packed_step(fn, packed)
            st.position += take
            offset += take
            if log_progress and offset >= next_log:
                jax.block_until_ready((out, self.kv, self.dkv))
                dt = time.perf_counter() - t_start
                print(
                    f"[mini-tp4 prefill] {offset}/{len(ids_np)} in {dt:.1f}s ({offset / dt:.0f} tok/s)",
                    file=sys.stderr,
                    flush=True,
                )
                next_log += 32768
        assert out is not None
        if not return_logits and last_ret_logits:
            return jnp.argmax(out).astype(jnp.int32)
        return out

    def decode_step(
        self,
        slot_ids: Sequence[int],
        token_ids: Sequence[Sequence[int]],
        *,
        return_logits: bool = False,
        shared_prefix_pages: int = 0,
    ) -> jax.Array:
        """Batched single-step decode (`Q=1`) or speculative verify (`Q=2..8`) for `B=1..32` slots."""
        b_real = len(slot_ids)
        if b_real == 0:
            raise ValueError("Expected non-empty slot_ids")
        q_len = len(token_ids[0])
        if not 1 <= q_len <= 8:
            raise ValueError(f"Expected 1 <= q_len <= 8, got {q_len}")
        b_bucket = next((b for b in MINI_DECODE_BATCH_BUCKETS if b >= b_real), b_real)

        tok_arr = np.zeros((b_bucket, q_len), dtype=np.int32)
        sid_arr = np.zeros((b_bucket,), dtype=np.int32)
        qpos_arr = np.zeros((b_bucket, q_len), dtype=np.int32)
        slen_arr = np.zeros((b_bucket,), dtype=np.int32)
        bt_arr = np.zeros((b_bucket, self.max_pages_per_seq), dtype=np.int32)
        vmask_arr = np.zeros((b_bucket, q_len), dtype=np.bool_)

        for i, sid in enumerate(slot_ids):
            st = self._slots[sid]
            self._ensure_pages(st, st.position + q_len)
            tok_arr[i] = token_ids[i]
            sid_arr[i] = sid
            slen_arr[i] = st.position
            qpos_arr[i] = st.position + np.arange(q_len, dtype=np.int32)
            bt_arr[i] = self._block_table_array(st)
            vmask_arr[i] = True
            st.position += q_len

        fn = self._get_decode_fn(b_bucket, q_len, return_logits)
        if self.has_dspark:
            out, self.kv, self.dkv = fn(
                self.weights, self.kv,
                jnp.asarray(tok_arr), jnp.asarray(sid_arr),
                jnp.asarray(qpos_arr), jnp.asarray(slen_arr),
                jnp.asarray(bt_arr), jnp.asarray(vmask_arr),
                jnp.int32(shared_prefix_pages),
                self.dspark_weights, self.dkv,
            )
        else:
            out, self.kv = fn(
                self.weights, self.kv,
                jnp.asarray(tok_arr), jnp.asarray(sid_arr),
                jnp.asarray(qpos_arr), jnp.asarray(slen_arr),
                jnp.asarray(bt_arr), jnp.asarray(vmask_arr),
                jnp.int32(shared_prefix_pages),
            )
        return out[:b_real]

    def submit_plain_sampled(
        self,
        slot_ids: Sequence[int],
        token_ids: Sequence[int],
        *,
        temperatures: Sequence[float] | None = None,
        top_ps: Sequence[float] | None = None,
        ignore_eos: Sequence[bool] | None = None,
        shared_prefix_pages: int = 0,
        batch_bucket: int | None = None,
        preallocate_lookahead: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        """Dispatch batched Q=1 sampled decode asynchronously; returns `(next_toks_dev, next_meta_dev)`."""
        b_real = len(slot_ids)
        if b_real == 0:
            raise ValueError("Expected non-empty slot_ids")
        b_bucket = (
            int(batch_bucket)
            if batch_bucket is not None
            else next((b for b in MINI_DECODE_BATCH_BUCKETS if b >= b_real), b_real)
        )
        packed = self._decode_request(
            slot_ids, token_ids, b_bucket, 1, temperatures, top_ps, shared_prefix_pages,
            ignore_eos=ignore_eos, preallocate_lookahead=preallocate_lookahead,
        )
        ps_key = (b_bucket, self.has_dspark, self.stop_token_ids)
        fn = self._compiled_plain_sampled.get(ps_key) or self._get_plain_sampled_fn(b_bucket)
        next_toks, next_meta = self._run_packed_step(fn, packed)
        return next_toks, next_meta

    def submit_plain_sampled_from_meta(
        self,
        batch_bucket: int,
        meta_dev: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Dispatch a chained Q=1 sampled decode directly from on-device `meta_dev` (zero H2D)."""
        b_bucket = int(batch_bucket)
        ps_key = (b_bucket, self.has_dspark, self.stop_token_ids)
        fn = self._compiled_plain_sampled.get(ps_key) or self._get_plain_sampled_fn(b_bucket)
        next_toks, next_meta = self._run_packed_step_dev(fn, meta_dev)
        return next_toks, next_meta

    def decode_step_sampled(
        self,
        slot_ids: Sequence[int],
        token_ids: Sequence[int],
        *,
        temperatures: Sequence[float] | None = None,
        top_ps: Sequence[float] | None = None,
        ignore_eos: Sequence[bool] | None = None,
        shared_prefix_pages: int = 0,
        batch_bucket: int | None = None,
    ) -> list[int]:
        """Batched Q=1 decode with on-device per-row greedy/Gumbel/top-p sampling."""
        b_real = len(slot_ids)
        next_toks_dev, _ = self.submit_plain_sampled(
            slot_ids,
            token_ids,
            temperatures=temperatures,
            top_ps=top_ps,
            ignore_eos=ignore_eos,
            shared_prefix_pages=shared_prefix_pages,
            batch_bucket=batch_bucket,
            preallocate_lookahead=False,
        )
        out = np.asarray(next_toks_dev)
        for sid in slot_ids:
            self.advance_slot_position(sid, 1)
        return out[:b_real].tolist()

    def _resolve_dspark_dispatch_mode(
        self,
        b_bucket: int,
        k_draft: int,
        temperatures: Sequence[float] | None,
        b_real: int,
    ) -> str:
        stochastic_mode = (
            "stochastic" if temperatures is not None and any(float(temperatures[i]) > 1e-5 for i in range(b_real))
            else "greedy"
        )
        if (
            stochastic_mode == "greedy"
            and not self.is_dspark_warm(b_bucket, k_draft, "greedy")
            and self.is_dspark_warm(b_bucket, k_draft, "stochastic")
        ):
            # An all-greedy batch must not compile live: the warm stochastic program treats
            # temperature <= 1e-5 rows as exact greedy (draft argmax, match-on-argmax accept).
            stochastic_mode = "stochastic"
        return stochastic_mode

    def submit_dspark_step(
        self,
        slot_ids: Sequence[int],
        anchor_tokens: Sequence[int],
        *,
        draft_depth: int | None = None,
        temperatures: Sequence[float] | None = None,
        top_ps: Sequence[float] | None = None,
        ignore_eos: Sequence[bool] | None = None,
        shared_prefix_pages: int = 0,
        anchor_only: bool = False,
        batch_bucket: int | None = None,
        preallocate_lookahead: bool = True,
    ) -> tuple[jax.Array, jax.Array, jax.Array, str]:
        """Dispatch fused DSpark step asynchronously; returns `(emitted_dev, counts_dev, next_meta_dev, mode)`."""
        if not self.has_dspark:
            raise RuntimeError("submit_dspark_step called on MiniTP4Engine without loaded DSpark weights")
        b_real = len(slot_ids)
        if b_real == 0:
            raise ValueError("Expected non-empty slot_ids")
        k_draft = int(self.draft_depth if draft_depth is None else draft_depth)
        if not 1 <= k_draft <= 7:
            raise ValueError(f"Expected 1 <= draft_depth <= 7, got {k_draft}")
        q_len = k_draft + 1
        b_bucket = (
            int(batch_bucket)
            if batch_bucket is not None
            else next((b for b in MINI_DECODE_BATCH_BUCKETS if b >= b_real), b_real)
        )
        stochastic_mode = self._resolve_dspark_dispatch_mode(b_bucket, k_draft, temperatures, b_real)

        # The folded plain path commits just the anchor, even at the last context slot.
        packed = self._decode_request(
            slot_ids, anchor_tokens, b_bucket, 1 if anchor_only else q_len,
            temperatures, top_ps, shared_prefix_pages,
            ignore_eos=ignore_eos, anchor_only=anchor_only,
            preallocate_lookahead=preallocate_lookahead,
        )
        ds_key = (b_bucket, k_draft, stochastic_mode, self.stop_token_ids)
        fn = self._compiled_dspark.get(ds_key) or self._get_dspark_fn(b_bucket, k_draft, stochastic_mode)
        emitted, counts, next_meta = self._run_packed_step(fn, packed)
        return emitted, counts, next_meta, stochastic_mode

    def submit_dspark_step_from_meta(
        self,
        batch_bucket: int,
        draft_depth: int,
        stochastic_mode: str,
        meta_dev: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Dispatch a chained fused DSpark step directly from on-device `meta_dev` (zero H2D)."""
        if not self.has_dspark:
            raise RuntimeError("submit_dspark_step_from_meta called on MiniTP4Engine without loaded DSpark weights")
        b_bucket = int(batch_bucket)
        k_draft = int(draft_depth)
        ds_key = (b_bucket, k_draft, str(stochastic_mode), self.stop_token_ids)
        fn = self._compiled_dspark.get(ds_key) or self._get_dspark_fn(b_bucket, k_draft, str(stochastic_mode))
        emitted, counts, next_meta = self._run_packed_step_dev(fn, meta_dev)
        return emitted, counts, next_meta

    def dspark_decode_step(
        self,
        slot_ids: Sequence[int],
        anchor_tokens: Sequence[int],
        *,
        draft_depth: int | None = None,
        temperatures: Sequence[float] | None = None,
        top_ps: Sequence[float] | None = None,
        ignore_eos: Sequence[bool] | None = None,
        shared_prefix_pages: int = 0,
        anchor_only: bool = False,
        batch_bucket: int | None = None,
    ) -> tuple[list[list[int]], list[int]]:
        """Fused single-step DSpark draft + target verify + stop-clamp + KV/ShortConv/DSpark scatter."""
        k_draft = int(self.draft_depth if draft_depth is None else draft_depth)
        q_len = k_draft + 1
        emitted_dev, counts_dev, _, _ = self.submit_dspark_step(
            slot_ids,
            anchor_tokens,
            draft_depth=k_draft,
            temperatures=temperatures,
            top_ps=top_ps,
            ignore_eos=ignore_eos,
            shared_prefix_pages=shared_prefix_pages,
            anchor_only=anchor_only,
            batch_bucket=batch_bucket,
            preallocate_lookahead=False,
        )
        emitted_np = np.asarray(emitted_dev)
        counts_np = np.asarray(counts_dev)

        emitted_lists: list[list[int]] = []
        n_accepts: list[int] = []
        for i, sid in enumerate(slot_ids):
            na = max(1, min(q_len, int(counts_np[i])))
            self.advance_slot_position(sid, na)
            emitted_lists.append(emitted_np[i, :na].tolist())
            n_accepts.append(na)
        return emitted_lists, n_accepts


@dataclass
class MiniTP4CacheHandle:
    """Lightweight handle for `bench_mini.py` / `eval_mini.py` compatibility."""

    slot_id: int
    position: int
    capacity: int


class MiniTP4ModelAdapter:
    """Drop-in `MiniModel`-compatible adapter backed by 4-chip `MiniTP4Engine`."""

    def __init__(self, engine: MiniTP4Engine):
        self.engine = engine
        self.device = engine.mesh.devices.flat[0]
        self._layers = engine.weights

    def init_cache(self, capacity: int) -> MiniTP4CacheHandle:
        sid = self.engine.allocate_slot()
        return MiniTP4CacheHandle(slot_id=sid, position=0, capacity=capacity)

    def fork_cache(self, cache: MiniTP4CacheHandle) -> MiniTP4CacheHandle:
        new_sid = self.engine.fork_slot(cache.slot_id)
        return MiniTP4CacheHandle(
            slot_id=new_sid,
            position=self.engine.slot_position(new_sid),
            capacity=cache.capacity,
        )

    def free_cache(self, cache: MiniTP4CacheHandle) -> None:
        self.engine.free_slot(cache.slot_id)

    def prefill(
        self,
        token_ids: Sequence[int],
        cache: MiniTP4CacheHandle,
    ) -> tuple[jax.Array, MiniTP4CacheHandle]:
        logits = self.engine.prefill(cache.slot_id, token_ids, return_logits=True)
        pos = self.engine.slot_position(cache.slot_id)
        return logits, MiniTP4CacheHandle(slot_id=cache.slot_id, position=pos, capacity=cache.capacity)

    def decode_greedy(
        self,
        token_id: int,
        cache: MiniTP4CacheHandle,
    ) -> tuple[int, MiniTP4CacheHandle]:
        """Single-token argmax-only TP4 decode step (avoids 201k-vocab logit all-gather)."""
        next_tok = int(self.engine.decode_step([cache.slot_id], [[int(token_id)]], return_logits=False)[0, 0])
        pos = self.engine.slot_position(cache.slot_id)
        return next_tok, MiniTP4CacheHandle(slot_id=cache.slot_id, position=pos, capacity=cache.capacity)

    def generate(self, token_ids: Sequence[int], *, max_new_tokens: int, eos_token_id: int):
        """Greedy continuation compatible with `torad_tpu.models.inkling2_mini.text.generate_text`."""
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        cache = self.init_cache(len(token_ids) + max_new_tokens - 1)
        try:
            logits, cache = self.prefill(token_ids, cache)
            for step in range(max_new_tokens):
                token = int(jnp.argmax(logits))
                if token == eos_token_id:
                    return
                yield token
                if step + 1 == max_new_tokens:
                    return
                toks = self.engine.decode_step([cache.slot_id], [[token]], return_logits=False)
                # Keep `logits` variable uniform by yielding via decode_step directly on next step
                next_tok = int(toks[0, 0])
                if next_tok == eos_token_id:
                    return
                # Fast loop: stay in argmax-only TP4 decode_step (no 800 KiB logit all_gather!)
                yield next_tok
                cur = next_tok
                for _ in range(step + 2, max_new_tokens):
                    cur = int(self.engine.decode_step([cache.slot_id], [[cur]], return_logits=False)[0, 0])
                    if cur == eos_token_id:
                        return
                    yield cur
                return
        finally:
            self.free_cache(cache)
