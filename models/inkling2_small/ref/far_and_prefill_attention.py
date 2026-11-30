"""Pure-JAX references for Inkling 2 Small Far-Context Paged Decode & Prefill Attention.

Complements `models/inkling2_small/ref/rel_paged_attention.py`:
  1. Far-context paged decode (`kv_pos <= seq_len - 1 - 1024`, zero relative bias) +
     full global paged decode (`near + far` LSE merge + gated sink) for the 8 global layers
     (`5, 11, 17, 23, 29, 35, 41, 47`).
  2. Causal relative-bias prefill attention + fused gated sink for BOTH sliding-window
     (`is_local=True`, window=1024) and global (`is_local=False`, relative bias for
     `0 <= dist < 1024`, zero bias for `dist >= 1024`) layers.
  3. Load-time transform `prepare_rel_proj_prefill` producing `(16, 1280)` bf16
     `[128 zeros | rel_proj[:, ::-1] | 128 zeros]` for zero-gather barrel-roll prefill.

Also exposes `computation` + `get_inputs` for direct `/maxkernel` handoff on TPU v5p.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from models.inkling2_small.ref.rel_paged_attention import (
    PAGE_SIZE,
    far_paged_decode_attention_ref,
    merge_near_far_lse_with_gate_sink,
    prepare_rel_proj_rev_padded,
    rel_paged_decode_attention_ref,
)
from models.inkling2_small.spec import (
    D_REL,
    HEAD_DIM,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
)

PREFILL_BQ = 128
PREFILL_BKV = 128
PREFILL_NEAR_BLOCKS = REL_EXTENT // PREFILL_BKV + 1          # 9 blocks cover block_dist 0..8
PREFILL_BIAS_COLS = PREFILL_NEAR_BLOCKS * PREFILL_BKV        # 1152 = 9 * 128
PREFILL_REL_PROJ_COLS = (PREFILL_NEAR_BLOCKS + 1) * PREFILL_BKV  # 1280 = 10 * 128


def prepare_rel_proj_prefill(rel_logits_proj: jax.Array) -> jax.Array:
    """Load-time transform for causal prefill: reverse distance axis + 128 zero-pads on both sides.

    Input:  `rel_logits_proj` of shape `(d_rel, 1024)` where col `d` is bias at distance `d`.
    Output: `(d_rel, 1280)` bf16 where col `u in 0..1279` holds distance `d = 1151 - u`:
      - `u in 0..127`    (`d in 1151..1024`): 0.0 (out-of-range far distances)
      - `u in 128..1151` (`d in 1023..0`):    `rel_logits_proj[:, d]`
      - `u in 1152..1279` (`d in -1..-128`):  0.0 (causal / negative distances)

    For any `(BQ=128, BKV=128)` tile with `block_dist = q_blk - k_blk in 0..8`, shifting row `i`
    of `r_q @ P_prefill` left by `127 - i` produces `(128, 1152)` whose slice
    `[:, (8 - block_dist) * 128 : (9 - block_dist) * 128]` holds exact relative biases at
    `d(i, j) = block_dist * 128 + i - j` (with exact 0.0 outside `0 <= d < 1024`).
    """
    if rel_logits_proj.shape != (D_REL, REL_EXTENT):
        raise ValueError(
            f"Expected rel_logits_proj shape {(D_REL, REL_EXTENT)}, got {rel_logits_proj.shape}"
        )
    rev = rel_logits_proj[:, ::-1].astype(jnp.bfloat16)
    z = jnp.zeros((D_REL, PREFILL_BKV), dtype=jnp.bfloat16)
    return jnp.concatenate([z, rev, z], axis=1)


def global_paged_decode_attention_ref(
    q: jax.Array,               # (B, H_q, D) bf16
    r: jax.Array,               # (B, H_q, d_rel) bf16
    rel_logits_proj: jax.Array, # (d_rel, 1024) bf16
    k_cache: jax.Array,         # (num_pages, H_kv, page_size, D) bf16
    v_cache: jax.Array,         # (num_pages, H_kv, page_size, D) bf16
    block_tables: jax.Array,    # (B, max_pages) int32
    seq_lens: jax.Array,        # (B,) int32
    gate: jax.Array,            # (B, H_q, D) bf16
    sinks: jax.Array,           # (B, H_q) float32
    *,
    scale: float | None = None,
) -> jax.Array:
    """Exact pure-JAX reference for Inkling 2 global-layer paged decode attention + gate_sink."""
    return rel_paged_decode_attention_ref(
        q,
        r,
        rel_logits_proj,
        k_cache,
        v_cache,
        block_tables,
        seq_lens,
        gate,
        sinks,
        is_local=False,
        apply_sink=True,
        scale=scale,
    )


def rel_prefill_attention_ref(
    q: jax.Array,               # (B, H_q, T, D) bf16
    r: jax.Array,               # (B, H_q, T, d_rel) bf16
    k: jax.Array,               # (B, H_kv, T, D) bf16
    v: jax.Array,               # (B, H_kv, T, D) bf16
    rel_logits_proj: jax.Array, # (d_rel, 1024) bf16
    gate: jax.Array,            # (B, H_q, T, D) bf16
    sinks: jax.Array,           # (B, H_q) float32 or bf16
    *,
    is_local: bool = True,
    scale: float | None = None,
) -> jax.Array:
    """Exact pure-JAX FP32 reference for Inkling 2 causal relative-bias prefill + gate_sink.

    - `is_local=True`: sliding window `0 <= q_pos - k_pos < 1024` with relative bias.
    - `is_local=False`: full causal attention (`k_pos <= q_pos`); relative bias for
      `0 <= dist < 1024` and zero bias for `dist >= 1024`.
    - Fuses post-softmax gated attention sink: `attn_out * sigmoid(gate) * sigmoid(lse - sink)`.
    """
    _, h_q, seq_len, d = q.shape
    h_kv = k.shape[1]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    q_f32 = q.astype(jnp.float32)
    r_f32 = r.astype(jnp.float32)
    k_rep = jnp.repeat(k, gqa, axis=1).astype(jnp.float32)  # (B, H_q, T, D)
    v_rep = jnp.repeat(v, gqa, axis=1).astype(jnp.float32)  # (B, H_q, T, D)

    logits = jnp.einsum("bhtd,bhsd->bhts", q_f32, k_rep) * sm_scale

    positions = jnp.arange(seq_len, dtype=jnp.int32)
    dist = positions[:, None] - positions[None, :]  # (T, T)
    in_rel = (dist >= 0) & (dist < REL_EXTENT)
    clamped = jnp.clip(dist, 0, REL_EXTENT - 1)

    bias_table = jnp.einsum(
        "bhtr,rd->bhtd", r_f32, rel_logits_proj.astype(jnp.float32)
    )  # (B, H_q, T, 1024)
    gathered_bias = jnp.take_along_axis(bias_table, clamped[None, None, :, :], axis=-1)
    rel_bias = jnp.where(in_rel[None, None, :, :], gathered_bias, 0.0)
    logits = logits + rel_bias

    valid = in_rel if is_local else (dist >= 0)
    logits = jnp.where(valid[None, None, :, :], logits, -1e30)

    m = jnp.max(logits, axis=-1, keepdims=True)
    exp_l = jnp.where(valid[None, None, :, :], jnp.exp(logits - m), 0.0)
    denom = jnp.sum(exp_l, axis=-1, keepdims=True)
    lse = m + jnp.log(denom)  # (B, H_q, T, 1)
    probs = exp_l / denom
    attn_out = jnp.einsum("bhts,bhsd->bhtd", probs, v_rep)

    g_f32 = gate.astype(jnp.float32)
    s_f32 = sinks.astype(jnp.float32)[:, :, None, None]
    out = attn_out * jax.nn.sigmoid(g_f32) * jax.nn.sigmoid(lse - s_f32)
    return out.astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# Standard MaxKernel entry points (4-chip TPU v5p per-chip TP=4: 12Q / 2KV)
# ---------------------------------------------------------------------------
def computation(q, r, k, v, rel_logits_proj, gate, sinks):
    """Default MaxKernel entrypoint: global causal relative-bias prefill + gate_sink."""
    return rel_prefill_attention_ref(
        q, r, k, v, rel_logits_proj, gate, sinks, is_local=False
    )


def get_inputs(batch_size: int = 1, seq_len: int = 2048, seed: int = 0):
    """Realistic 4-chip TPU v5p per-chip Inkling 2 Small prefill inputs (12Q / 2KV, D=128)."""
    rng = np.random.default_rng(seed)
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, seq_len, HEAD_DIM)),
        jnp.bfloat16,
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(batch_size, Q_HEADS_PER_CHIP, seq_len, D_REL)),
        jnp.bfloat16,
    )
    k = jnp.asarray(
        rng.normal(0, 0.4, size=(batch_size, KV_HEADS_PER_CHIP, seq_len, HEAD_DIM)),
        jnp.bfloat16,
    )
    v = jnp.asarray(
        rng.normal(0, 0.4, size=(batch_size, KV_HEADS_PER_CHIP, seq_len, HEAD_DIM)),
        jnp.bfloat16,
    )
    rel_proj = jnp.asarray(
        rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)),
        jnp.bfloat16,
    )
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, seq_len, HEAD_DIM)),
        jnp.bfloat16,
    )
    sinks = jnp.asarray(
        rng.normal(0, 1.0, size=(batch_size, Q_HEADS_PER_CHIP)),
        jnp.float32,
    )
    return (q, r, k, v, rel_proj, gate, sinks)


def far_decode_computation(
    q, r, rel_logits_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks
):
    """MaxKernel entrypoint for global paged decode (near + far LSE merge + gate_sink)."""
    return global_paged_decode_attention_ref(
        q, r, rel_logits_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks
    )


def get_far_decode_inputs(batch_size: int = 32, max_pages: int = 32, seed: int = 0):
    """Realistic 4-chip TPU v5p per-chip global paged decode inputs (12Q / 2KV, up to 4096 ctx)."""
    rng = np.random.default_rng(seed)
    num_pages = batch_size * max_pages
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    r = jnp.asarray(
        rng.normal(0, 0.3, size=(batch_size, Q_HEADS_PER_CHIP, D_REL)), jnp.bfloat16
    )
    rel_proj = jnp.asarray(rng.normal(0, 0.2, size=(D_REL, REL_EXTENT)), jnp.bfloat16)
    k_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    v_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM)),
        jnp.bfloat16,
    )
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(batch_size, max_pages),
        jnp.int32,
    )
    seq_lens = jnp.asarray(
        rng.integers(1, max_pages * PAGE_SIZE + 1, size=(batch_size,)), jnp.int32
    )
    gate = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, Q_HEADS_PER_CHIP, HEAD_DIM)), jnp.bfloat16
    )
    sinks = jnp.asarray(
        rng.normal(0, 1.0, size=(batch_size, Q_HEADS_PER_CHIP)), jnp.float32
    )
    return (q, r, rel_proj, k_cache, v_cache, block_tables, seq_lens, gate, sinks)


__all__ = [
    "PAGE_SIZE",
    "PREFILL_BIAS_COLS",
    "PREFILL_BKV",
    "PREFILL_BQ",
    "PREFILL_NEAR_BLOCKS",
    "PREFILL_REL_PROJ_COLS",
    "computation",
    "far_decode_computation",
    "far_paged_decode_attention_ref",
    "get_far_decode_inputs",
    "get_inputs",
    "global_paged_decode_attention_ref",
    "merge_near_far_lse_with_gate_sink",
    "prepare_rel_proj_prefill",
    "prepare_rel_proj_rev_padded",
    "rel_prefill_attention_ref",
]
