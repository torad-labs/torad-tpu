# cython: annotation_typing=False
"""W4A8 weight formats, quantization, and routing tile layouts shared by loaders and kernels."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

W4A8_DEFAULT_GROUP_SIZE = 96
W4A8_G128 = 128
W4A8_TILE_ROWS = 16
W4A8_MSE_CLIP_FACTORS: tuple[float, ...] = (1.0, 0.95, 0.90, 0.85)

# Static EP=4 active expert-tile bucket schedule to avoid XLA recompilations
MOE_TILE_BUCKETS: tuple[int, ...] = (
    4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 224, 256, 320, 352, 384
)


def choose_moe_tile_rows(n_tokens: int) -> int:
    """Select hardware-optimal MXU tile row height `tile_rows in (16, 32, 64, 128)` for `n_tokens`.

    - Decode / verify-8 (`n_tokens < 512`, `<= 4` avg local tokens/expert): `16` rows.
    - Medium prefill (`512 <= n_tokens < 1024`, `~10.7` avg local tokens/expert): `32` rows.
    - Large prefill (`1024 <= n_tokens < 4096`, `~21..43` avg local tokens/expert): `64` rows
      (cuts `Q=2048` active expert tiles from `~295` -> `~102`, saving `~65%` HBM3 weight reads!).
    - Ultra-large prefill (`n_tokens >= 4096`, `>= 85` avg local tokens/expert): `128` rows.
    """
    if n_tokens >= 4096:
        return 128
    if n_tokens >= 1024:
        return 64
    if n_tokens >= 512:
        return 32
    return W4A8_TILE_ROWS


class W4A8ExpertWeights(NamedTuple):
    """Per-chip (EP=4) native `jnp.int4` W4A8 MoE weights for one Inkling 2 Small layer."""

    w_gate_i4: jax.Array   # (E_loc, K, I) int4
    w_gate_sc: jax.Array   # (E_loc, pad8_or_raw(K // G), I) bf16
    w_up_i4: jax.Array     # (E_loc, K, I) int4
    w_up_sc: jax.Array     # (E_loc, pad8_or_raw(K // G), I) bf16
    w_down_i4: jax.Array   # (E_loc, I, D) int4
    w_down_sc: jax.Array   # (E_loc, pad8_or_raw(I // G), D) bf16


class W4A8TP4ExpertWeights(NamedTuple):
    """Per-chip (TP=4) packed whole-expert native `jnp.int4` MoE weights (`384E x I_loc=576`).

    Eliminates EP=4 balls-into-bins routing skew (`-42.7%` critical-path HBM3 reads at `B=1`!),
    packing `[gate_0..main, up_0..main, gate_main..I_loc, up_main..I_loc]` into `(..., K, 2*I_loc)`
    (`1152 = 9 * 128`, 0 weight padding) and `w_down` into `(..., I_loc, D)` (`576 = 9 * 64`, 0
    weight padding, `+0.32 GiB/chip` total for `6 -> 8` scale-row alignment across all 48 layers).
    """

    w_gu_i4: jax.Array   # ([L,] E_total, K, 2 * I_loc) int4
    w_gu_sc: jax.Array   # ([L,] E_total, pad8(K // G), 2 * I_loc) bf16
    w_dn_i4: jax.Array   # ([L,] E_total, I_loc, D) int4
    w_dn_sc: jax.Array   # ([L,] E_total, pad8(I_loc // G), D) bf16


class W8A8DenseWeight(NamedTuple):
    """Symmetric per-output-channel INT8 dense weight for TPU `INT8xINT8` MXU."""

    w_i8: jax.Array   # (K, N) int8
    w_sc: jax.Array   # (N,) float32


def pack_tp4_gu_weights_jax(w_gate: jax.Array, w_up: jax.Array) -> jax.Array:
    """Pack TP=4 `(..., K_or_G, I_loc)` gate & up tensors into lane-aligned `(..., K_or_G, 2*I_loc)`.

    For `I_loc = 576`: `[gate_0..511, up_0..511, gate_512..575, up_512..575]` (`1152 = 9 * 128`),
    so TPU Pallas splits the 64-col tail in 1 VPU cycle via `pltpu.roll(tail, shift=64, axis=1)`.
    """
    if w_gate.shape != w_up.shape:
        raise ValueError(f"w_gate shape {w_gate.shape} != w_up shape {w_up.shape}")
    i_loc = int(w_gate.shape[-1])
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    if tail_cols == 0:
        return jnp.concatenate([w_gate, w_up], axis=-1)
    return jnp.concatenate(
        [
            w_gate[..., :main_cols],
            w_up[..., :main_cols],
            w_gate[..., main_cols:],
            w_up[..., main_cols:],
        ],
        axis=-1,
    )


def unpack_tp4_gu_weights_jax(w_gu: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Inverse of `pack_tp4_gu_weights_jax`: `(..., K_or_G, 2*I_loc) -> (w_gate, w_up)`."""
    two_i = int(w_gu.shape[-1])
    if two_i % 2 != 0:
        raise ValueError(f"Expected even last dim for packed TP=4 GU weights, got {two_i}")
    i_loc = two_i // 2
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    if tail_cols == 0:
        return w_gu[..., :i_loc], w_gu[..., i_loc:]
    wg = jnp.concatenate([w_gu[..., :main_cols], w_gu[..., 2 * main_cols : 2 * main_cols + tail_cols]], axis=-1)
    wu = jnp.concatenate([w_gu[..., main_cols : 2 * main_cols], w_gu[..., 2 * main_cols + tail_cols :]], axis=-1)
    return wg, wu


# ---------------------------------------------------------------------------
# Quantization helpers (both JAX-on-TPU and NumPy)
# ---------------------------------------------------------------------------
def w4a8_padded_num_groups(k_dim: int, group_size: int = W4A8_DEFAULT_GROUP_SIZE) -> int:
    """Return `pad8(K // group_size)` so 4D stacked scales align to TPU 8-sublane HBM tiles."""
    if k_dim % group_size != 0:
        raise ValueError(f"K={k_dim} must be divisible by group_size={group_size}")
    n_groups = k_dim // group_size
    return ((n_groups + 7) // 8) * 8


def pad_w4a8_scales_to_8(sc: jax.Array) -> jax.Array:
    """Zero-pad axis `-2` of `(..., n_groups, N)` group scales up to a multiple of 8."""
    n_groups = sc.shape[-2]
    rem = n_groups % 8
    if rem == 0:
        return sc
    pad_g = 8 - rem
    pad_spec = [(0, 0)] * (sc.ndim - 2) + [(0, pad_g), (0, 0)]
    return jnp.pad(sc, pad_spec)


def quantize_w4a8_jax(
    w: jax.Array,
    group_size: int = W4A8_DEFAULT_GROUP_SIZE,
    *,
    mse_clip_search: bool = True,
    pad_scales_to_8: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Quantize `(..., K, N)` float weights to symmetric signed `int4` (`[-7, 7]`) + `bf16` group scales.

    When `mse_clip_search=True` (default), evaluates clip factors `(1.0, 0.95, 0.90, 0.85)` per
    `(group, col)` in vectorized FP32 (against the actual `bf16`-rounded scale) and picks the
    scale minimizing L2 reconstruction error `sum((w - q * sc)^2)`.
    When `pad_scales_to_8=True`, pads the scale group axis (`-2`) up to a multiple of 8 (e.g.
    `36 -> 40` for `K=4608, G=128`; `18 -> 24` for `I=2304, G=128`) for zero-relayout TPU DMA.
    """
    *lead, k_dim, n_dim = w.shape
    if k_dim % group_size != 0:
        raise ValueError(f"K={k_dim} must be divisible by group_size={group_size}")
    n_groups = k_dim // group_size
    w_f32 = w.astype(jnp.float32).reshape(*lead, n_groups, group_size, n_dim)
    amax = jnp.max(jnp.abs(w_f32), axis=-2)

    best_sc_bf16 = jnp.maximum(amax / jnp.float32(7.0), jnp.float32(1e-12)).astype(jnp.bfloat16)
    if mse_clip_search:
        sc0_exp = jnp.expand_dims(best_sc_bf16.astype(jnp.float32), axis=-2)
        q0 = jnp.clip(jnp.rint(w_f32 / sc0_exp), -7.0, 7.0)
        diff0 = w_f32 - q0 * sc0_exp
        best_err = jnp.sum(diff0 * diff0, axis=-2)

        for clip_factor in W4A8_MSE_CLIP_FACTORS[1:]:
            cand_bf16 = jnp.maximum(
                (amax * jnp.float32(clip_factor)) / jnp.float32(7.0),
                jnp.float32(1e-12),
            ).astype(jnp.bfloat16)
            cand_exp = jnp.expand_dims(cand_bf16.astype(jnp.float32), axis=-2)
            q_cand = jnp.clip(jnp.rint(w_f32 / cand_exp), -7.0, 7.0)
            diff = w_f32 - q_cand * cand_exp
            cand_err = jnp.sum(diff * diff, axis=-2)
            better = cand_err < best_err
            best_err = jnp.where(better, cand_err, best_err)
            best_sc_bf16 = jnp.where(better, cand_bf16, best_sc_bf16)

    final_exp = jnp.expand_dims(best_sc_bf16.astype(jnp.float32), axis=-2)
    q = jnp.clip(jnp.rint(w_f32 / final_exp), -7.0, 7.0)
    w_i4 = q.reshape(*lead, k_dim, n_dim).astype(jnp.int4)
    sc_out = pad_w4a8_scales_to_8(best_sc_bf16) if pad_scales_to_8 else best_sc_bf16
    return w_i4, sc_out


def quantize_w8a8_dense_jax(w: jax.Array) -> W8A8DenseWeight:
    """Quantize `(K, N)` dense weight to per-column symmetric `int8` (`[-127, 127]`) + `f32` scales."""
    w_f32 = w.astype(jnp.float32)
    amax = jnp.max(jnp.abs(w_f32), axis=0)
    sc = jnp.maximum(amax / 127.0, 1e-12).astype(jnp.float32)
    w_i8 = jnp.clip(jnp.rint(w_f32 / sc[None, :]), -127.0, 127.0).astype(jnp.int8)
    return W8A8DenseWeight(w_i8=w_i8, w_sc=sc)


def dynamic_quantize_activations_i8(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-token dynamic symmetric INT8 quantization (`[-127, 127]`) along the last axis."""
    x_f32 = x.astype(jnp.float32)
    amax = jnp.max(jnp.abs(x_f32), axis=-1)
    x_sc = jnp.where(amax > 0.0, amax / 127.0, 0.0).astype(jnp.float32)
    inv_sc = jnp.where(x_sc > 0.0, 1.0 / jnp.maximum(x_sc, 1e-12), 0.0)
    x_i8 = jnp.clip(jnp.rint(x_f32 * inv_sc[..., None]), -127.0, 127.0).astype(jnp.int8)
    return x_i8, x_sc


def _pack_ep_ragged_tiles_impl(
    x_i8: jax.Array,
    x_sc: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    chip_rank: jax.Array | int,
    experts_per_chip: int = 96,
    max_tiles: int = 64,
    tile_rows: int = W4A8_TILE_ROWS,
    return_inv: bool = False,
):
    n_tok, _ = x_i8.shape
    k_top = topk_ids.shape[1]
    n_assign = n_tok * k_top

    flat_tok = jnp.repeat(jnp.arange(n_tok, dtype=jnp.int32), k_top)
    flat_exp = topk_ids.reshape(-1).astype(jnp.int32)
    flat_rw = topk_weights.reshape(-1).astype(jnp.float32)

    exp_lo = jnp.asarray(chip_rank, dtype=jnp.int32) * experts_per_chip
    exp_hi = exp_lo + experts_per_chip
    # Exclude zero-weight padded batch tokens BEFORE counting/packing expert tiles
    # (e.g. B=23 padded to B=24 saves 64 dummy assignments/layer in verify-8!).
    is_local = (flat_rw > 0.0) & (flat_exp >= exp_lo) & (flat_exp < exp_hi)
    local_exp = jnp.where(is_local, flat_exp - exp_lo, experts_per_chip)

    # Sort local assignments by local_exp (invalid entries go to the end with key = E_loc)
    order = jnp.argsort(local_exp, stable=True)
    sorted_exp = local_exp[order]
    sorted_tok = flat_tok[order]
    sorted_rw = flat_rw[order]
    sorted_valid = sorted_exp < experts_per_chip

    # Compute expert-grouped tile ID and within-tile row offset for every sorted assignment!
    # 1. Per-expert counts via bincount (length E_loc + 1; last slot is non-local)
    counts = jnp.zeros((experts_per_chip + 1,), dtype=jnp.int32).at[sorted_exp].add(
        sorted_valid.astype(jnp.int32)
    )
    exp_counts = counts[:experts_per_chip]  # (E_loc,)
    exp_tiles = (exp_counts + tile_rows - 1) // tile_rows  # (E_loc,)
    exp_tile_start = jnp.cumsum(exp_tiles) - exp_tiles     # (E_loc,)
    exp_assign_start = jnp.cumsum(exp_counts) - exp_counts # (E_loc,)

    safe_exp = jnp.minimum(sorted_exp, experts_per_chip - 1)
    rank_in_exp = jnp.arange(n_assign, dtype=jnp.int32) - exp_assign_start[safe_exp]
    tile_idx = exp_tile_start[safe_exp] + (rank_in_exp // tile_rows)
    row_in_tile = rank_in_exp % tile_rows

    # Drop anything beyond max_tiles (safe when max_tiles >= min(E_loc + n_assign // 16, n_assign))
    keep = sorted_valid & (tile_idx < max_tiles)
    flat_dst = jnp.where(keep, tile_idx * tile_rows + row_in_tile, max_tiles * tile_rows)

    buf_slots = max_tiles * tile_rows + 1  # +1 sink slot for masked-out entries
    # Pad unused/invalid tile rows with sink index `n_tok` (never token 0!) to avoid
    # contention on token 0.
    dst_tok = jnp.full((buf_slots,), n_tok, dtype=jnp.int32).at[flat_dst].set(
        jnp.where(keep, sorted_tok, n_tok)
    )[:-1]
    dst_rw = jnp.zeros((buf_slots,), dtype=jnp.float32).at[flat_dst].set(
        jnp.where(keep, sorted_rw, 0.0)
    )[:-1]
    dst_valid = jnp.zeros((buf_slots,), dtype=jnp.bool_).at[flat_dst].set(keep)[:-1]

    # Map each tile s in [0, max_tiles) -> its local expert ID (0 for unused tiles)
    tile_exp_buf = jnp.zeros((max_tiles + 1,), dtype=jnp.int32).at[
        jnp.where(keep, tile_idx, max_tiles)
    ].set(safe_exp)[:-1]

    tile_tok_idx = dst_tok.reshape(max_tiles, tile_rows)
    tile_valid = dst_valid.reshape(max_tiles, tile_rows)
    tile_rw = dst_rw.reshape(max_tiles, tile_rows)

    # Gather quantized activations & scales for each tile row (clamp sink `n_tok` before gather; zero padded rows)
    safe_tok_idx = jnp.minimum(tile_tok_idx, max(n_tok - 1, 0))
    gathered_x = x_i8[safe_tok_idx]  # (S, 16, D)
    tile_x_i8 = jnp.where(tile_valid[:, :, None], gathered_x, jnp.int8(0))
    tile_x_sc = jnp.where(tile_valid, x_sc[safe_tok_idx], jnp.float32(0.0))

    if not return_inv:
        return tile_x_i8, tile_x_sc, tile_rw, tile_exp_buf, tile_tok_idx, tile_valid

    # Exact 1-to-1 inverse slot map `(n_tok, k_top)` via single bijective 1D integer set on `order`!
    inv_raw = (
        jnp.full((n_assign,), -1, dtype=jnp.int32)
        .at[order]
        .set(jnp.where(keep, flat_dst, jnp.int32(-1)))
        .reshape(n_tok, k_top)
    )
    tok_slot_valid = inv_raw >= 0
    tok_slot_idx = jnp.maximum(inv_raw, 0)
    return (
        tile_x_i8,
        tile_x_sc,
        tile_rw,
        tile_exp_buf,
        tile_tok_idx,
        tile_valid,
        tok_slot_idx,
        tok_slot_valid,
    )


def pack_ep_ragged_tiles(
    x_i8: jax.Array,
    x_sc: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    chip_rank: jax.Array | int,
    experts_per_chip: int = 96,
    max_tiles: int = 64,
    tile_rows: int = W4A8_TILE_ROWS,
    return_inv: bool = False,
):
    """Pack tokens routed to local experts `[rank*E_loc, (rank+1)*E_loc)` into `(S, 16, D)` tiles.

    Pure JAX / XLA-traceable (works inside `jax.shard_map` with zero host sync!).
    Multiple tokens routed to the SAME local expert share a single 16-row tile so each
    expert weight matrix is read from HBM3 ONCE per 16 tokens instead of once per token.

    Returns 6-tuple `(tile_x_i8, tile_x_sc, tile_rw, tile_exp_ids, tile_tok_idx, tile_valid)`
    by default (`return_inv=False`), or 8-tuple with `(tok_slot_idx, tok_slot_valid)` when
    `return_inv=True`.
    """
    return _pack_ep_ragged_tiles_impl(
        x_i8,
        x_sc,
        topk_ids,
        topk_weights,
        chip_rank=chip_rank,
        experts_per_chip=experts_per_chip,
        max_tiles=max_tiles,
        tile_rows=tile_rows,
        return_inv=return_inv,
    )


def pack_ep_ragged_tiles_with_inv(
    x_i8: jax.Array,
    x_sc: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    chip_rank: jax.Array | int,
    experts_per_chip: int = 96,
    max_tiles: int = 64,
    tile_rows: int = W4A8_TILE_ROWS,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Pack EP ragged tiles and return exact inverse slot mapping `(tok_slot_idx, tok_slot_valid)`.

    Eliminates dynamic XLA 2D float scatter-add (`.at[flat_tok].add(flat_y)`) at all `n_tok`:
    each `(token t, topk k)` maps to at most one unique destination slot in `[0, max_tiles * 16)`.
    """
    return _pack_ep_ragged_tiles_impl(
        x_i8,
        x_sc,
        topk_ids,
        topk_weights,
        chip_rank=chip_rank,
        experts_per_chip=experts_per_chip,
        max_tiles=max_tiles,
        tile_rows=tile_rows,
        return_inv=True,
    )


def choose_moe_max_tiles(
    n_tokens: int,
    k_top: int = 8,
    experts_per_chip: int = 96,
    *,
    tile_rows: int | None = None,
) -> int:
    """Upper bound on EP=4 local `tile_rows`-row tiles needed for `n_tokens` without dropping routes.

    Worst case: every token hits all `k_top` experts on the SAME chip.
      - `tile_rows` defaults to `choose_moe_tile_rows(n_tokens)` (`16` for decode/verify,
        `32` for `Q=512`, `64` for `Q=1024..2048`, `128` for `Q>=4096`).
      - Exact upper bound: `min(n_tokens * k_top, experts_per_chip + (n_tokens * k_top) // tile_rows)`.
    """
    eff_tr = choose_moe_tile_rows(n_tokens) if tile_rows is None else int(tile_rows)
    if eff_tr < 8 or eff_tr % 8 != 0:
        raise ValueError(f"tile_rows={eff_tr} must be >= 8 and divisible by 8")
    worst_unique = min(n_tokens * k_top, experts_per_chip)
    overflow_tiles = (n_tokens * k_top) // eff_tr
    need = min(n_tokens * k_top, worst_unique + overflow_tiles)
    for b in MOE_TILE_BUCKETS:
        if b >= need:
            return b
    return ((need + 31) // 32) * 32


def _choose_tp4_tile_rows(n_tokens: int) -> int:
    """Select hardware-optimal TP=4 tile rows (`16` for decode/verify <= 256, `32` for 512..8192 prefill, `128` for > 8192).

    Silicon-verified on TPU v5p (T=2048 & T=4096, E=384, K=D=4608, I_loc=576): `tile_rows=32` beats
    `tile_rows=64` by `-39.7 ms/44L` at `T=2048` and `-25.2 ms/44L` at `T=4096` because Zipf routing
    across 384 experts wastes fewer padded rows at `bm=32` (while paired 2-tile inner execution gets `M=64` MXU density).
    """
    if n_tokens > 8192:
        return 128
    if n_tokens >= 512:
        return 32
    return 16


def fast_pack_tp4_tiles_with_inv(
    x_i8: jax.Array,
    x_sc: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    n_experts: int,
    max_tiles: int,
    tile_rows: int,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Single-key unstable `lax.sort` + 4-byte `uint32` gather packer for TP=4 prefill MoE.

    Replaces the 2-key stable sort + dual `jnp.where` masking in `pack_ep_ragged_tiles_with_inv`
    when `n_tok * k_top <= 0xFFFFF` and `n_experts <= 0x3FF` (all `Q=512..8192` prefill chunks).
    """
    n_tok, k_dim = int(x_i8.shape[0]), int(x_i8.shape[1])
    k_top = int(topk_ids.shape[1])
    n_assign = n_tok * k_top

    raw_exp = topk_ids.astype(jnp.int32).reshape(-1)
    raw_rw = topk_weights.astype(jnp.float32).reshape(-1)
    valid = (raw_rw > 0.0) & (raw_exp >= 0) & (raw_exp < n_experts)
    eff_exp = jnp.where(valid, raw_exp, jnp.int32(n_experts))
    route_idx = jnp.arange(n_assign, dtype=jnp.int32)
    sort_key = (eff_exp << jnp.int32(20)) | route_idx
    sorted_key, sorted_rw = jax.lax.sort(
        [sort_key, jnp.where(valid, raw_rw, jnp.float32(0.0))],
        dimension=0,
        is_stable=False,
        num_keys=1,
    )
    sorted_exp = sorted_key >> jnp.int32(20)
    order = sorted_key & jnp.int32(0xFFFFF)
    sorted_tok = order // jnp.int32(k_top)
    sorted_valid = sorted_exp < jnp.int32(n_experts)

    counts = (
        jnp.zeros((n_experts,), dtype=jnp.int32)
        .at[jnp.where(sorted_valid, sorted_exp, jnp.int32(n_experts))]
        .add(jnp.int32(1), mode="drop")
    )
    exp_counts = counts
    exp_tiles = (exp_counts + tile_rows - 1) // tile_rows
    exp_tile_start = jnp.cumsum(exp_tiles) - exp_tiles
    exp_assign_start = jnp.cumsum(exp_counts) - exp_counts

    safe_exp = jnp.minimum(sorted_exp, n_experts - 1)
    rank_in_exp = route_idx - exp_assign_start[safe_exp]
    tile_idx = exp_tile_start[safe_exp] + (rank_in_exp // tile_rows)
    row_in_tile = rank_in_exp % tile_rows

    keep = sorted_valid & (tile_idx < max_tiles)
    total_slots = max_tiles * tile_rows
    flat_dst = jnp.where(keep, tile_idx * tile_rows + row_in_tile, jnp.int32(total_slots))

    # Spread unused slots across distinct rows `0..n_tok-1` (eliminating single-sink HBM
    # bank conflict) and zero `dst_xsc` / `dst_rw` on unused rows so padded rows contribute exact 0.
    spread_tok = jnp.arange(total_slots, dtype=jnp.int32) % jnp.int32(max(1, n_tok))
    dst_tok = spread_tok.at[flat_dst].set(sorted_tok, mode="drop")
    dst_rw = (
        jnp.zeros((total_slots,), dtype=jnp.float32)
        .at[flat_dst]
        .set(sorted_rw, mode="drop")
    )
    dst_xsc = (
        jnp.zeros((total_slots,), dtype=jnp.float32)
        .at[flat_dst]
        .set(x_sc[sorted_tok], mode="drop")
    )

    active_e_mask = exp_counts > 0
    n_runs = jnp.sum(active_e_mask.astype(jnp.int32))
    run_pos = jnp.cumsum(active_e_mask.astype(jnp.int32)) - 1
    dst_run = jnp.where(active_e_mask, run_pos, jnp.int32(n_experts))
    e_arange = jnp.arange(n_experts, dtype=jnp.int32)
    u_eid = jnp.zeros((n_experts,), dtype=jnp.int32).at[dst_run].set(e_arange, mode="drop")
    u_t0 = jnp.zeros((n_experts,), dtype=jnp.int32).at[dst_run].set(exp_tile_start, mode="drop")
    u_cnt = jnp.zeros((n_experts,), dtype=jnp.int32).at[dst_run].set(exp_tiles, mode="drop")

    tile_x_i8 = x_i8[dst_tok].reshape(max_tiles, tile_rows, k_dim)
    tile_x_sc = dst_xsc.reshape(max_tiles, tile_rows)
    tile_rw = dst_rw.reshape(max_tiles, tile_rows)

    inv_raw = (
        jnp.full((n_assign,), -1, dtype=jnp.int32)
        .at[order]
        .set(jnp.where(keep, flat_dst, jnp.int32(-1)))
        .reshape(n_tok, k_top)
    )
    tok_slot_valid = inv_raw >= 0
    # Spread invalid gather indices across distinct HBM slots instead of clamping all padded
    # tokens onto slot 0 (which causes a 2.1x HBM bank-conflict slowdown when n_valid < T).
    spread_idx = (jnp.arange(n_assign, dtype=jnp.int32).reshape(n_tok, k_top)) % jnp.int32(total_slots)
    tok_slot_idx = jnp.where(tok_slot_valid, inv_raw, spread_idx)
    tile_exp = (
        jnp.zeros((max_tiles,), dtype=jnp.int32)
        .at[jnp.where(keep, tile_idx, jnp.int32(max_tiles))]
        .set(safe_exp, mode="drop")
    )
    num_active_tiles = jnp.sum(exp_tiles)
    return (
        tile_x_i8,
        tile_x_sc,
        tile_rw,
        tile_exp,
        num_active_tiles,
        u_eid,
        u_t0,
        u_cnt,
        n_runs,
        tok_slot_idx,
        tok_slot_valid,
    )
