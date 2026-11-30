"""Pure-JAX references & helpers for Inkling 2 Small DSpark Bidirectional RoPE Attention.

Ground-truth spec from `thinkingmachines/Inkling-2-Small/config.json` (`mtp_config`) and
`vllm/models/inkling2/nvidia/dspark.py` (`Inkling2DraftSelfAttention`):
  - `hidden_size = 4608`, `num_hidden_layers = 5`
    (`local_layer_ids = (0, 1, 3, 4)`, `global_layer_ids = (2,)`)
  - `num_attention_heads = 48` (`12` / chip at TP=4), `num_key_value_heads = 8`
    (`2` / chip at TP=4, `gqa = 6`), `head_dim = 128`
  - `sliding_window_size = 1024`, `block_size = 8` (1 anchor + 7 mask tokens drafting
    7 tokens in parallel), `is_causal = False` (NON-CAUSAL / BIDIRECTIONAL across the
    8-token draft block!)
  - `rope_theta = 1_000_000.0`, `rms_norm_eps = 1e-6`, `max_position_embeddings = 1_048_576`
  - Draft KV stays BF16 (draft values are unnormalized; at 291K, 1 global layer =
    `0.278 GiB/chip`, while 4 local SWA ring layers with `ring_pages = 10` take only
    `5.00 MiB/chip`!).
  - Exact attention mask rule (standard `1 / sqrt(128)` scaled dot-product attention,
    NO relative bias, NO gate sink):
      * Context tokens live at `[0 .. block_start - 1]` and the current 8-token draft block
        lives at `[block_start .. block_start + 7]` (`seq_len = block_start + 8`, scattered
        into the paged BF16 KV cache before attention).
      * Local layers `[0, 1, 3, 4]`: every token in the 8-token block attends bidirectionally
        to ALL positions `kv_pos` with `max(0, block_start - 1024) <= kv_pos < block_start + 8`
        (window width up to `1032` tokens, spanning at most `10` 128-token pages even when
        `block_start` straddles a 128-token page boundary!).
      * Global layer `2`: every token in the 8-token block attends bidirectionally to ALL
        positions `0 <= kv_pos < block_start + 8`.

Provides:
  1. `dspark_qk_norm_rope_ref`: exact upstream `ops/dspark.py` Q/K per-head RMSNorm (fp32 ->
     bf16 round -> fp32) + Neox RoPE -> bf16, with dynamic fp32 `cos/sin` (up to 1M+ pos)
     or optional precomputed `cos_sin`.
  2. `scatter_dspark_kv_bf16`: scatters context KV or 8-token draft block KV into paged BF16
     cache with optional O(1) `ring_pages` modulo wrap and optional `valid_mask`.
  3. `dspark_block_decode_ref`: exact FP32 bidirectional block-decode reference supporting
     BOTH linear paged tables (local or global) and O(1) `ring_pages` modulo wrap (local).
  4. `choose_num_splits`, `dspark_block_decode_global_splitk_ref`, `dspark_splitk_merge_ref`:
     BF16 Split-K heuristic and exact Split-K / merge references for global layer 2.
  5. `/maxkernel` entrypoints: `computation`, `get_inputs`, `global_computation`,
     `get_global_inputs`.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from models.inkling2_small.ref.rel_paged_attention import (
    PAGE_SIZE,
    gather_paged_kv_for_seq,
)
from models.inkling2_small.spec import (
    HEAD_DIM,
    HIDDEN_SIZE,
    KV_HEADS_PER_CHIP,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    Q_HEADS_PER_CHIP,
    RMS_NORM_EPS,
    SLIDING_WINDOW_SIZE,
)

# ---------------------------------------------------------------------------
# Inkling 2 Small DSpark bundled drafter constants (`mtp_config`)
# ---------------------------------------------------------------------------
DSPARK_HIDDEN_SIZE = HIDDEN_SIZE                # 4608
DSPARK_NUM_LAYERS = 5
DSPARK_LOCAL_LAYER_IDS = (0, 1, 3, 4)
DSPARK_GLOBAL_LAYER_IDS = (2,)
DSPARK_NUM_Q_HEADS = NUM_Q_HEADS                # 48 (12 / chip at TP=4)
DSPARK_NUM_KV_HEADS = NUM_KV_HEADS              # 8  (2 / chip at TP=4)
DSPARK_Q_HEADS_PER_CHIP = Q_HEADS_PER_CHIP      # 12
DSPARK_KV_HEADS_PER_CHIP = KV_HEADS_PER_CHIP    # 2
DSPARK_GQA_RATIO = DSPARK_NUM_Q_HEADS // DSPARK_NUM_KV_HEADS  # 6
DSPARK_HEAD_DIM = HEAD_DIM                      # 128
DSPARK_SLIDING_WINDOW_SIZE = SLIDING_WINDOW_SIZE  # 1024
DSPARK_BLOCK_SIZE = 8                           # 1 anchor + 7 mask tokens
DSPARK_ROPE_THETA = 1_000_000.0
DSPARK_RMS_NORM_EPS = RMS_NORM_EPS              # 1e-6
DSPARK_MAX_POSITION_EMBEDDINGS = 1_048_576
DSPARK_BF16_KV_BYTES_PER_HEAD_TOKEN = 2 * DSPARK_HEAD_DIM * 2  # 512 B (K + V in bf16)


def dspark_min_ring_pages(
    sliding_window_size: int = DSPARK_SLIDING_WINDOW_SIZE,
    block_size: int = DSPARK_BLOCK_SIZE,
    page_size: int = PAGE_SIZE,
) -> int:
    """Minimum physical ring pages needed so a local draft block never collides in the ring.

    For `sliding_window_size=1024`, `block_size=8`, `page_size=128`:
    when `block_start % 128 in {121..127}` and `block_start >= 1024`,
    `win_start = block_start - 1024` falls near the end of page `p - 8` while
    `block_start + 7` crosses into page `p + 1`, spanning `10` distinct pages.
    """
    if sliding_window_size < 0 or block_size <= 0 or page_size <= 0:
        raise ValueError(
            f"Invalid window/block/page parameters: "
            f"sliding_window_size={sliding_window_size}, block_size={block_size}, page_size={page_size}"
        )
    max_span_minus_one = sliding_window_size + block_size - 1
    return ((page_size - 1 + max_span_minus_one) // page_size) + 1


DSPARK_MIN_RING_PAGES = dspark_min_ring_pages()  # 10

# Split-K heuristic constants for DSpark global layer 2 (BF16 paged KV on TPU v5p)
ALLOWED_NUM_SPLITS = (1, 2, 4, 8, 16, 32)
DEFAULT_TARGET_PROGRAMS = 64
# 16 BF16 pages = 2,048 tokens = 1.00 MiB KV/head per split (amortizes DMA + merge overhead)
DEFAULT_MIN_PAGES_PER_SPLIT = 16
DEFAULT_MAX_SPLITS = 16


def choose_num_splits(
    batch_size: int,
    max_seq_len: int,
    h_kv: int = DSPARK_KV_HEADS_PER_CHIP,
    *,
    target_programs: int = DEFAULT_TARGET_PROGRAMS,
    min_pages_per_split: int = DEFAULT_MIN_PAGES_PER_SPLIT,
    max_splits: int = DEFAULT_MAX_SPLITS,
) -> int:
    """Pick power-of-2 Split-K factor for DSpark global layer 2 on TPU v5p MegaCore.

    Unlike main-model global layers, DSpark global layer 2 has no relative bias or near/far
    split and sweeps ALL pages `[0 .. ceil(max_seq_len / 128))`.

    Examples (`h_kv=2`, `target_programs=64`, `min_pages_per_split=16`, `max_splits=16`):
      - `B=1,  ctx <= 3,968`  -> 1
      - `B=1,  ctx = 4,096`   -> 2
      - `B=1,  ctx = 8,192`   -> 4
      - `B=1,  ctx = 16,384`  -> 8
      - `B=1,  ctx = 32,768`  -> 16
      - `B=1,  ctx = 294,912` -> 16
      - `B=4,  ctx = 294,912` -> 8
      - `B=8,  ctx = 294,912` -> 4
      - `B=16, ctx = 294,912` -> 2
      - `B=16, ctx = 524,288` -> 2
      - `B=32, ctx = 294,912` -> 1
      - `B=64, ctx = 524,288` -> 1
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if h_kv <= 0:
        raise ValueError(f"h_kv must be positive, got {h_kv}")
    if max_splits not in ALLOWED_NUM_SPLITS:
        raise ValueError(f"max_splits must be in {ALLOWED_NUM_SPLITS}, got {max_splits}")
    if min_pages_per_split <= 0 or target_programs <= 0:
        raise ValueError("min_pages_per_split and target_programs must be positive")

    total_pages = (max(0, int(max_seq_len)) + PAGE_SIZE - 1) // PAGE_SIZE
    if total_pages < 2 * min_pages_per_split:
        return 1

    base_programs = batch_size * h_kv
    splits_for_concurrency = target_programs // base_programs
    splits_for_pages = total_pages // min_pages_per_split
    raw = min(max_splits, splits_for_concurrency, splits_for_pages)
    if raw <= 1:
        return 1

    return 1 << (raw.bit_length() - 1)


# ---------------------------------------------------------------------------
# 1. Exact Q/K Per-Head RMSNorm + Neox RoPE Reference (matches upstream ops/dspark.py)
# ---------------------------------------------------------------------------
def compute_dspark_rope_inv_freq(
    head_dim: int = DSPARK_HEAD_DIM,
    rope_theta: float = DSPARK_ROPE_THETA,
) -> jax.Array:
    """Compute Neox RoPE inverse frequencies `(head_dim // 2,)` in fp64 then cast to fp32."""
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be positive and even, got {head_dim}")
    inv_freq_f64 = 1.0 / (
        float(rope_theta) ** (np.arange(0, head_dim, 2, dtype=np.float64) / float(head_dim))
    )
    return jnp.asarray(inv_freq_f64, dtype=jnp.float32)


def _resolve_positions_for_qk(q_shape: tuple[int, ...], positions: jax.Array) -> jax.Array:
    """Validate and resolve `positions` for 4D `(B, block, H, D)` or 3D `(T, H, D)` Q/K."""
    if len(q_shape) == 4:
        b_sz, block_size = q_shape[0], q_shape[1]
        if positions.shape == (b_sz, block_size):
            return positions.astype(jnp.int32)
        if positions.shape == (b_sz,):
            return positions.astype(jnp.int32)[:, None] + jnp.arange(
                block_size, dtype=jnp.int32
            )[None, :]
        raise ValueError(
            f"For 4D q {q_shape}, expected positions shape {(b_sz, block_size)} or {(b_sz,)}, "
            f"got {positions.shape}"
        )
    if len(q_shape) == 3:
        t_sz = q_shape[0]
        if positions.shape != (t_sz,):
            raise ValueError(
                f"For 3D q {q_shape}, expected positions shape {(t_sz,)}, got {positions.shape}"
            )
        return positions.astype(jnp.int32)
    raise ValueError(f"Expected 3D or 4D q/k, got shape {q_shape}")


def _validate_norm_weight(w: jax.Array, h: int, d: int, name: str) -> jax.Array:
    if w.shape not in ((d,), (h, d)):
        raise ValueError(f"Expected {name} shape {(d,)} or {(h, d)}, got {w.shape}")
    return w.astype(jnp.float32)


def dspark_qk_norm_rope_ref(
    q: jax.Array,               # (B, block_size, H_q, D) or (T, H_q, D) bf16
    k: jax.Array,               # (B, block_size, H_kv, D) or (T, H_kv, D) bf16
    q_norm_w: jax.Array,        # (D,) or (H_q, D) bf16/f32
    k_norm_w: jax.Array,        # (D,) or (H_kv, D) bf16/f32
    positions: jax.Array,       # (B, block_size) or (B,) block_starts or (T,) int32
    *,
    rope_theta: float = DSPARK_ROPE_THETA,
    eps: float = DSPARK_RMS_NORM_EPS,
    cos_sin: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Exact upstream `ops/dspark.py` per-head Q/K RMSNorm + Neox RoPE reference.

    Exact numerics:
      1. Per-head RMSNorm in fp32 -> **rounded to bf16 -> cast back to fp32**
      2. Neox RoPE in fp32 (`x1 = x[..., :D/2], x2 = x[..., D/2:]`,
         `o1 = x1 * cos - x2 * sin`, `o2 = x2 * cos + x1 * sin`) -> `bf16`.

    Computes `cos/sin` dynamically in fp32 from `positions` by default so positions up to
    `1,048,576` require zero HBM cos/sin table, or accepts optional precomputed
    `cos_sin = (cos, sin)` (either per-token `(..., D/2)` or lookup table `(max_pos, D/2)`).
    """
    if q.ndim != k.ndim or q.ndim not in (3, 4):
        raise ValueError(f"q and k must both be 3D or 4D, got q={q.shape}, k={k.shape}")
    if q.shape[:-2] != k.shape[:-2] or q.shape[-1] != k.shape[-1]:
        raise ValueError(f"Incompatible q {q.shape} and k {k.shape}")

    h_q, d = q.shape[-2], q.shape[-1]
    h_kv = k.shape[-2]
    if d % 2 != 0:
        raise ValueError(f"head_dim must be even for Neox RoPE, got {d}")
    half_d = d // 2

    pos = _resolve_positions_for_qk(q.shape, positions)
    qw_f32 = _validate_norm_weight(q_norm_w, h_q, d, "q_norm_w")
    kw_f32 = _validate_norm_weight(k_norm_w, h_kv, d, "k_norm_w")

    if cos_sin is None:
        inv_freq = compute_dspark_rope_inv_freq(head_dim=d, rope_theta=rope_theta)
        freqs = pos.astype(jnp.float32)[..., None] * inv_freq  # (*pos.shape, half_d)
        cos = jnp.cos(freqs)
        sin = jnp.sin(freqs)
    else:
        cos_in, sin_in = cos_sin
        if cos_in.shape != sin_in.shape:
            raise ValueError(f"cos/sin shapes must match, got {cos_in.shape} vs {sin_in.shape}")
        expected_direct = (*pos.shape, half_d)
        if cos_in.shape == expected_direct:
            cos = cos_in.astype(jnp.float32)
            sin = sin_in.astype(jnp.float32)
        elif cos_in.ndim == 2 and cos_in.shape[1] == half_d:
            cos = cos_in[pos].astype(jnp.float32)
            sin = sin_in[pos].astype(jnp.float32)
        else:
            raise ValueError(
                f"Expected cos/sin shape {expected_direct} or (max_pos, {half_d}), "
                f"got {cos_in.shape}"
            )

    cos_h = cos[..., None, :]  # (..., 1, half_d)
    sin_h = sin[..., None, :]  # (..., 1, half_d)

    def _norm_and_rotate(x: jax.Array, w_f32: jax.Array) -> jax.Array:
        x_f32 = x.astype(jnp.float32)
        var = jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True)
        rstd = jax.lax.rsqrt(var + jnp.float32(eps))
        # Exact upstream intermediate bf16 rounding between RMSNorm and Neox RoPE
        x_norm_f32 = (x_f32 * rstd * w_f32).astype(jnp.bfloat16).astype(jnp.float32)
        x1 = x_norm_f32[..., :half_d]
        x2 = x_norm_f32[..., half_d:]
        o1 = x1 * cos_h - x2 * sin_h
        o2 = x2 * cos_h + x1 * sin_h
        return jnp.concatenate([o1, o2], axis=-1).astype(jnp.bfloat16)

    return _norm_and_rotate(q, qw_f32), _norm_and_rotate(k, kw_f32)


# ---------------------------------------------------------------------------
# 2. Paged BF16 KV Scatter (Linear & O(1) Ring-Buffer Wrap)
# ---------------------------------------------------------------------------
def scatter_dspark_kv_bf16(
    k_cache: jax.Array,         # (num_pages, H_kv, PAGE_SIZE, D) bf16
    v_cache: jax.Array,         # (num_pages, H_kv, PAGE_SIZE, D) bf16
    k_new: jax.Array,           # (B, T_new, H_kv, D) or (B, H_kv, D) bf16/f32
    v_new: jax.Array,           # (B, T_new, H_kv, D) or (B, H_kv, D) bf16/f32
    block_tables: jax.Array,    # (B, max_pages) or (B, ring_pages) int32
    positions: jax.Array,       # (B, T_new) explicit positions OR (B,) start_positions int32
    *,
    ring_pages: int | None = None,
    valid_mask: jax.Array | None = None,  # optional (B, T_new) bool
) -> tuple[jax.Array, jax.Array]:
    """Scatter context KV or 8-token draft block KV into paged BF16 cache.

    Supports both:
      - Linear paged tables (`ring_pages=None`): `page_slot = pos // PAGE_SIZE`
      - O(1) local SWA ring buffers (`ring_pages >= 10`): `page_slot = (pos // PAGE_SIZE) % ring_pages`
      - Optional `valid_mask (B, T_new)` bool for variable-length context batches (masked
        writes are dropped cleanly via `mode="drop"` without touching any valid slot).
    """
    if k_cache.ndim != 4 or v_cache.ndim != 4 or k_cache.shape != v_cache.shape:
        raise ValueError(
            f"Expected matching 4D KV caches (num_pages, H_kv, PAGE_SIZE, D), "
            f"got k={k_cache.shape}, v={v_cache.shape}"
        )
    if k_cache.dtype != jnp.bfloat16 or v_cache.dtype != jnp.bfloat16:
        raise ValueError(
            f"DSpark draft KV MUST remain bf16, got k={k_cache.dtype}, v={v_cache.dtype}"
        )
    if k_new.shape != v_new.shape:
        raise ValueError(f"k_new shape {k_new.shape} != v_new shape {v_new.shape}")

    if k_new.ndim == 3:
        k_new_4d = k_new[:, None, :, :]
        v_new_4d = v_new[:, None, :, :]
    elif k_new.ndim == 4:
        k_new_4d = k_new
        v_new_4d = v_new
    else:
        raise ValueError(f"Expected 3D or 4D k_new/v_new, got {k_new.shape}")

    num_pages, h_kv, page_size, d = k_cache.shape
    b_sz, t_new, h_kv_new, d_new = k_new_4d.shape
    if h_kv_new != h_kv or d_new != d:
        raise ValueError(
            f"k_new (H_kv={h_kv_new}, D={d_new}) incompatible with cache (H_kv={h_kv}, D={d})"
        )
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected 2D block_tables ({b_sz}, pages), got {block_tables.shape}"
        )
    if ring_pages is not None:
        if ring_pages <= 0 or block_tables.shape[1] < ring_pages:
            raise ValueError(
                f"ring_pages={ring_pages} incompatible with block_tables {block_tables.shape}"
            )

    if positions.shape == (b_sz, t_new):
        pos = positions.astype(jnp.int32)
    elif positions.shape == (b_sz,):
        pos = positions.astype(jnp.int32)[:, None] + jnp.arange(t_new, dtype=jnp.int32)[None, :]
    else:
        raise ValueError(
            f"Expected positions shape {(b_sz, t_new)} or {(b_sz,)}, got {positions.shape}"
        )

    if valid_mask is not None:
        if valid_mask.shape != (b_sz, t_new):
            raise ValueError(
                f"Expected valid_mask shape {(b_sz, t_new)}, got {valid_mask.shape}"
            )
        safe_pos = jnp.where(valid_mask, pos, jnp.int32(0))
    else:
        safe_pos = pos

    logical_pages = safe_pos // page_size
    if ring_pages is not None:
        page_slots = logical_pages % ring_pages
    else:
        page_slots = logical_pages
    page_offsets = safe_pos % page_size

    batch_idx = jnp.arange(b_sz, dtype=jnp.int32)[:, None]
    phys_pages = block_tables[batch_idx, page_slots]  # (B, T_new) int32
    head_idx = jnp.arange(h_kv, dtype=jnp.int32)

    k_bf16 = k_new_4d.astype(jnp.bfloat16)
    v_bf16 = v_new_4d.astype(jnp.bfloat16)

    if valid_mask is not None:
        phys_pages = jnp.where(valid_mask, phys_pages, jnp.int32(num_pages))
        new_k = k_cache.at[
            phys_pages[:, :, None], head_idx[None, None, :], page_offsets[:, :, None], :
        ].set(k_bf16, mode="drop")
        new_v = v_cache.at[
            phys_pages[:, :, None], head_idx[None, None, :], page_offsets[:, :, None], :
        ].set(v_bf16, mode="drop")
        return new_k, new_v

    new_k = k_cache.at[
        phys_pages[:, :, None], head_idx[None, None, :], page_offsets[:, :, None], :
    ].set(k_bf16)
    new_v = v_cache.at[
        phys_pages[:, :, None], head_idx[None, None, :], page_offsets[:, :, None], :
    ].set(v_bf16)
    return new_k, new_v


# ---------------------------------------------------------------------------
# 3. Exact FP32 Bidirectional Block-Decode Reference (Local SWA & Global)
# ---------------------------------------------------------------------------
def dspark_block_decode_ref(
    q: jax.Array,               # (B, block_size, H_q, D) bf16
    k_cache: jax.Array,         # (num_pages, H_kv, PAGE_SIZE, D) bf16
    v_cache: jax.Array,         # (num_pages, H_kv, PAGE_SIZE, D) bf16
    block_tables: jax.Array,    # (B, max_pages) or (B, ring_pages) int32
    block_starts: jax.Array,    # (B,) int32 (context length before current block)
    *,
    is_local: bool,
    sliding_window_size: int = DSPARK_SLIDING_WINDOW_SIZE,
    ring_pages: int | None = None,
    scale: float | None = None,
) -> jax.Array:
    """Exact FP32 non-causal/bidirectional DSpark block-decode reference.

    Every token in the `block_size`-token draft block `[block_start .. block_start + block_size - 1]`
    attends bidirectionally (non-causally!) with standard `1 / sqrt(D)` scaling (no relative bias,
    no gate sink) to:
      - `is_local=True`: `max(0, block_start - sliding_window_size) <= kv_pos < block_start + block_size`
        (supports BOTH linear `block_tables` and O(1) `ring_pages >= 10` modulo wrap, running in
        O(1) memory even at `block_start = 291,000`!).
      - `is_local=False`: `0 <= kv_pos < block_start + block_size` (linear `block_tables`).

    NaN-safe: invalid / stale KV slots are masked to `0.0` before matmuls.
    Returns `(B, block_size, H_q, D)` bf16.
    """
    if q.ndim != 4:
        raise ValueError(f"Expected 4D q (B, block_size, H_q, D), got {q.shape}")
    if k_cache.ndim != 4 or v_cache.ndim != 4 or k_cache.shape != v_cache.shape:
        raise ValueError(
            f"Expected matching 4D KV caches (num_pages, H_kv, PAGE_SIZE, D), "
            f"got k={k_cache.shape}, v={v_cache.shape}"
        )
    b_sz, block_size, h_q, d = q.shape
    _, h_kv, page_size, kv_d = k_cache.shape
    if kv_d != d:
        raise ValueError(f"q head_dim={d} != kv head_dim={kv_d}")
    if h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
    if block_tables.ndim != 2 or block_tables.shape[0] != b_sz:
        raise ValueError(
            f"Expected block_tables ({b_sz}, pages), got {block_tables.shape}"
        )
    if block_starts.shape != (b_sz,):
        raise ValueError(f"Expected block_starts ({b_sz},), got {block_starts.shape}")

    if not is_local and ring_pages is not None:
        raise ValueError("Global DSpark layer (is_local=False) does not support ring_pages")

    min_ring = dspark_min_ring_pages(sliding_window_size, block_size, page_size)
    if ring_pages is not None:
        if ring_pages < min_ring:
            raise ValueError(
                f"ring_pages={ring_pages} < minimum {min_ring} required for "
                f"window={sliding_window_size}, block_size={block_size}, page_size={page_size}"
            )
        if block_tables.shape[1] < ring_pages:
            raise ValueError(
                f"block_tables width {block_tables.shape[1]} < ring_pages={ring_pages}"
            )

    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale
    max_pages = block_tables.shape[1]

    outs = []
    if is_local:
        p_offsets = jnp.arange(min_ring, dtype=jnp.int32)
        slot_offsets = jnp.arange(min_ring * page_size, dtype=jnp.int32)
        for b in range(b_sz):
            bs = block_starts[b].astype(jnp.int32)
            win_start = jnp.maximum(jnp.int32(0), bs - jnp.int32(sliding_window_size))
            win_end_excl = bs + jnp.int32(block_size)
            last_page = (win_end_excl - jnp.int32(1)) // page_size
            first_page_base = last_page - jnp.int32(min_ring - 1)
            logical_pages = jnp.maximum(jnp.int32(0), first_page_base + p_offsets)
            if ring_pages is not None:
                page_slots = logical_pages % ring_pages
            else:
                page_slots = jnp.minimum(logical_pages, jnp.int32(max_pages - 1))
            phys_pages = block_tables[b, page_slots]  # (min_ring,) int32

            k_seq, v_seq = gather_paged_kv_for_seq(k_cache, v_cache, phys_pages)
            kv_positions = first_page_base * page_size + slot_offsets
            valid = (kv_positions >= win_start) & (kv_positions < win_end_excl)

            k_safe = jnp.where(valid[:, None, None], k_seq.astype(jnp.float32), jnp.float32(0.0))
            v_safe = jnp.where(valid[:, None, None], v_seq.astype(jnp.float32), jnp.float32(0.0))
            k_rep = jnp.repeat(k_safe, gqa, axis=1)  # (S, H_q, D)
            v_rep = jnp.repeat(v_safe, gqa, axis=1)  # (S, H_q, D)

            q_b = q[b].astype(jnp.float32)  # (block_size, H_q, D)
            logits = jnp.einsum("thd,shd->ths", q_b, k_rep) * sm_scale
            logits = jnp.where(valid[None, None, :], logits, jnp.float32(-1e30))

            m = jnp.max(logits, axis=-1, keepdims=True)
            exp_l = jnp.where(valid[None, None, :], jnp.exp(logits - m), jnp.float32(0.0))
            probs = exp_l / jnp.sum(exp_l, axis=-1, keepdims=True)
            out_b = jnp.einsum("ths,shd->thd", probs, v_rep)
            outs.append(out_b)
    else:
        max_len = max_pages * page_size
        kv_positions = jnp.arange(max_len, dtype=jnp.int32)
        for b in range(b_sz):
            bs = block_starts[b].astype(jnp.int32)
            seq_len = bs + jnp.int32(block_size)
            valid = (kv_positions >= 0) & (kv_positions < seq_len)

            k_seq, v_seq = gather_paged_kv_for_seq(k_cache, v_cache, block_tables[b])
            k_safe = jnp.where(valid[:, None, None], k_seq.astype(jnp.float32), jnp.float32(0.0))
            v_safe = jnp.where(valid[:, None, None], v_seq.astype(jnp.float32), jnp.float32(0.0))
            k_rep = jnp.repeat(k_safe, gqa, axis=1)
            v_rep = jnp.repeat(v_safe, gqa, axis=1)

            q_b = q[b].astype(jnp.float32)
            logits = jnp.einsum("thd,shd->ths", q_b, k_rep) * sm_scale
            logits = jnp.where(valid[None, None, :], logits, jnp.float32(-1e30))

            m = jnp.max(logits, axis=-1, keepdims=True)
            exp_l = jnp.where(valid[None, None, :], jnp.exp(logits - m), jnp.float32(0.0))
            probs = exp_l / jnp.sum(exp_l, axis=-1, keepdims=True)
            out_b = jnp.einsum("ths,shd->thd", probs, v_rep)
            outs.append(out_b)

    return jnp.stack(outs, axis=0).astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# 4. Global Split-K & Merge Pure-JAX FP32 References (Global Layer 2)
# ---------------------------------------------------------------------------
def dspark_block_decode_global_splitk_ref(
    q: jax.Array,               # (B, block_size, H_q, D) bf16
    k_cache: jax.Array,         # (num_pages, H_kv, PAGE_SIZE, D) bf16
    v_cache: jax.Array,         # (num_pages, H_kv, PAGE_SIZE, D) bf16
    block_tables: jax.Array,    # (B, max_pages) int32
    block_starts: jax.Array,    # (B,) int32
    *,
    num_splits: int,
    scale: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Exact pure-JAX FP32 Split-K reference for DSpark global layer 2 bidirectional decode.

    Partitions `[0, num_active_pages)` (`seq_len = block_start + block_size`) evenly across
    `split_idx in 0..num_splits-1`. Empty splits (`p_start >= p_end`) emit `out = 0.0`,
    `lse = -inf`.

    Returns:
      `(out_parts_f32 (B, block_size, H_q, num_splits, D),
        lse_parts_f32 (B, block_size, H_q, num_splits))`.
    """
    if num_splits <= 0:
        raise ValueError(f"num_splits must be positive, got {num_splits}")
    b_sz, block_size, h_q, d = q.shape
    h_kv = k_cache.shape[1]
    page_size = k_cache.shape[2]
    gqa = h_q // h_kv
    sm_scale = (1.0 / math.sqrt(d)) if scale is None else scale

    max_len = block_tables.shape[1] * page_size
    kv_positions = jnp.arange(max_len, dtype=jnp.int32)

    batch_outs = []
    batch_lses = []
    for b in range(b_sz):
        bs = block_starts[b].astype(jnp.int32)
        seq_len = bs + jnp.int32(block_size)
        num_active_pages = (seq_len + page_size - 1) // page_size
        pages_per_split = (num_active_pages + num_splits - 1) // num_splits

        k_seq, v_seq = gather_paged_kv_for_seq(k_cache, v_cache, block_tables[b])
        valid_all = (kv_positions >= 0) & (kv_positions < seq_len)
        k_safe = jnp.where(valid_all[:, None, None], k_seq.astype(jnp.float32), jnp.float32(0.0))
        v_safe = jnp.where(valid_all[:, None, None], v_seq.astype(jnp.float32), jnp.float32(0.0))
        k_rep = jnp.repeat(k_safe, gqa, axis=1)  # (max_len, H_q, D)
        v_rep = jnp.repeat(v_safe, gqa, axis=1)  # (max_len, H_q, D)

        q_b = q[b].astype(jnp.float32)  # (block_size, H_q, D)
        logits_all = jnp.einsum("thd,shd->ths", q_b, k_rep) * sm_scale

        split_outs = []
        split_lses = []
        for s in range(num_splits):
            p_start_raw = s * pages_per_split
            p_end = jnp.minimum(p_start_raw + pages_per_split, num_active_pages)
            p_start = jnp.minimum(p_start_raw, p_end)
            has_part = p_start < p_end

            tok_start = p_start * page_size
            tok_end_excl = jnp.minimum(p_end * page_size, seq_len)
            valid = has_part & (kv_positions >= tok_start) & (kv_positions < tok_end_excl)

            logits = jnp.where(valid[None, None, :], logits_all, jnp.float32(-1e30))
            m = jnp.max(logits, axis=-1)
            exp_l = jnp.where(valid[None, None, :], jnp.exp(logits - m[..., None]), jnp.float32(0.0))
            denom = jnp.sum(exp_l, axis=-1)
            safe_denom = jnp.where(has_part, denom, jnp.float32(1.0))
            lse_s = jnp.where(has_part, m + jnp.log(safe_denom), jnp.float32(-jnp.inf))
            probs = jnp.where(has_part, exp_l / safe_denom[..., None], jnp.float32(0.0))
            out_s = jnp.einsum("ths,shd->thd", probs, v_rep)

            split_outs.append(out_s)
            split_lses.append(lse_s)

        batch_outs.append(jnp.stack(split_outs, axis=2))  # (block_size, H_q, S, D)
        batch_lses.append(jnp.stack(split_lses, axis=2))  # (block_size, H_q, S)

    return jnp.stack(batch_outs, axis=0), jnp.stack(batch_lses, axis=0)


def dspark_splitk_merge_ref(
    out_parts: jax.Array,  # (B, block_size, H_q, num_splits, D) f32
    lse_parts: jax.Array,  # (B, block_size, H_q, num_splits) f32 (-inf on empty splits)
) -> jax.Array:
    """Exact pure-JAX FP32 FlashDecoding Split-K merge for DSpark global layer 2 (no gate sink).

    Handles arbitrary empty splits (`lse = -inf`) with zero `logaddexp` and zero NaN.
    Returns `(B, block_size, H_q, D)` bf16.
    """
    out_f32 = out_parts.astype(jnp.float32)
    lse_f32 = lse_parts.astype(jnp.float32)

    valid = lse_f32 > jnp.float32(-1e20)
    lse_safe = jnp.where(valid, lse_f32, jnp.float32(-1e30))
    m_all = jnp.max(lse_safe, axis=-1)  # (B, block_size, H_q)

    w = jnp.where(valid, jnp.exp(lse_safe - m_all[..., None]), jnp.float32(0.0))
    denom = jnp.sum(w, axis=-1)  # (B, block_size, H_q)
    num = jnp.sum(jnp.where(valid[..., None], out_f32 * w[..., None], jnp.float32(0.0)), axis=3)
    return (num / denom[..., None]).astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# 5. Standard /maxkernel Entry Points (4-chip TPU v5p per-chip TP=4: 12Q / 2KV)
# ---------------------------------------------------------------------------
def computation(q, k_cache, v_cache, block_tables, block_starts):
    """Default /maxkernel entrypoint: DSpark local SWA ring bidirectional block decode."""
    ring_pages = int(block_tables.shape[1])
    return dspark_block_decode_ref(
        q,
        k_cache,
        v_cache,
        block_tables,
        block_starts,
        is_local=True,
        sliding_window_size=DSPARK_SLIDING_WINDOW_SIZE,
        ring_pages=ring_pages,
    )


def get_inputs(
    batch_size: int = 16,
    ring_pages: int = DSPARK_MIN_RING_PAGES,
    block_start_min: int = 0,
    block_start_max: int = 291_000,
    seed: int = 0,
):
    """Realistic 4-chip TPU v5p per-chip DSpark local SWA ring inputs (12Q / 2KV, block=8)."""
    if ring_pages < DSPARK_MIN_RING_PAGES:
        raise ValueError(
            f"ring_pages must be >= {DSPARK_MIN_RING_PAGES}, got {ring_pages}"
        )
    rng = np.random.default_rng(seed)
    num_pages = batch_size * ring_pages
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, DSPARK_BLOCK_SIZE, DSPARK_Q_HEADS_PER_CHIP, DSPARK_HEAD_DIM)),
        jnp.bfloat16,
    )
    k_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, DSPARK_KV_HEADS_PER_CHIP, PAGE_SIZE, DSPARK_HEAD_DIM)),
        jnp.bfloat16,
    )
    v_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, DSPARK_KV_HEADS_PER_CHIP, PAGE_SIZE, DSPARK_HEAD_DIM)),
        jnp.bfloat16,
    )
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(batch_size, ring_pages),
        jnp.int32,
    )
    block_starts = jnp.asarray(
        rng.integers(block_start_min, block_start_max + 1, size=(batch_size,)),
        jnp.int32,
    )
    return (q, k_cache, v_cache, block_tables, block_starts)


def global_computation(q, k_cache, v_cache, block_tables, block_starts):
    """/maxkernel entrypoint: DSpark global layer 2 bidirectional block decode."""
    return dspark_block_decode_ref(
        q,
        k_cache,
        v_cache,
        block_tables,
        block_starts,
        is_local=False,
        ring_pages=None,
    )


def get_global_inputs(
    batch_size: int = 1,
    max_pages: int = 256,
    seed: int = 0,
):
    """Realistic 4-chip TPU v5p per-chip DSpark global layer 2 decode inputs (12Q / 2KV, block=8)."""
    rng = np.random.default_rng(seed)
    num_pages = batch_size * max_pages
    q = jnp.asarray(
        rng.normal(0, 0.5, size=(batch_size, DSPARK_BLOCK_SIZE, DSPARK_Q_HEADS_PER_CHIP, DSPARK_HEAD_DIM)),
        jnp.bfloat16,
    )
    k_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, DSPARK_KV_HEADS_PER_CHIP, PAGE_SIZE, DSPARK_HEAD_DIM)),
        jnp.bfloat16,
    )
    v_cache = jnp.asarray(
        rng.normal(0, 0.4, size=(num_pages, DSPARK_KV_HEADS_PER_CHIP, PAGE_SIZE, DSPARK_HEAD_DIM)),
        jnp.bfloat16,
    )
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(batch_size, max_pages),
        jnp.int32,
    )
    max_bs = max(0, max_pages * PAGE_SIZE - DSPARK_BLOCK_SIZE)
    low = max_bs // 2
    block_starts = jnp.asarray(
        rng.integers(low, max_bs + 1, size=(batch_size,)),
        jnp.int32,
    )
    return (q, k_cache, v_cache, block_tables, block_starts)


__all__ = [
    "ALLOWED_NUM_SPLITS",
    "DEFAULT_MAX_SPLITS",
    "DEFAULT_MIN_PAGES_PER_SPLIT",
    "DEFAULT_TARGET_PROGRAMS",
    "DSPARK_BF16_KV_BYTES_PER_HEAD_TOKEN",
    "DSPARK_BLOCK_SIZE",
    "DSPARK_GLOBAL_LAYER_IDS",
    "DSPARK_GQA_RATIO",
    "DSPARK_HEAD_DIM",
    "DSPARK_HIDDEN_SIZE",
    "DSPARK_KV_HEADS_PER_CHIP",
    "DSPARK_LOCAL_LAYER_IDS",
    "DSPARK_MAX_POSITION_EMBEDDINGS",
    "DSPARK_MIN_RING_PAGES",
    "DSPARK_NUM_KV_HEADS",
    "DSPARK_NUM_LAYERS",
    "DSPARK_NUM_Q_HEADS",
    "DSPARK_Q_HEADS_PER_CHIP",
    "DSPARK_RMS_NORM_EPS",
    "DSPARK_ROPE_THETA",
    "DSPARK_SLIDING_WINDOW_SIZE",
    "PAGE_SIZE",
    "choose_num_splits",
    "computation",
    "compute_dspark_rope_inv_freq",
    "dspark_block_decode_global_splitk_ref",
    "dspark_block_decode_ref",
    "dspark_min_ring_pages",
    "dspark_qk_norm_rope_ref",
    "dspark_splitk_merge_ref",
    "get_global_inputs",
    "get_inputs",
    "global_computation",
    "scatter_dspark_kv_bf16",
]
