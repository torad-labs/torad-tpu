"""Mixed Ragged Prefill + Decode trunk sharing for v3.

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

It composes attention, dense and MoE kernels, so it sits with the fused primitives above those families.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import jax
import jax.numpy as jnp

from torad_tpu.kernels.attention.dispatch import LOG2E, NEG_INF, _compute_rel_bias_fast
from torad_tpu.kernels.moe.w4a8 import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8ExpertWeights,
    W8A8DenseWeight,
    choose_moe_max_tiles,
    moe_ep4_w4a8_forward,
    w8a8_dense_linear,
)
from torad_tpu.kernels.quantization.kv_layout import V3_PAGE_SIZE
from torad_tpu.kernels.quantization.kv_tokens import quantize_kv_tokens
from torad_tpu.models.inkling2_small.config import (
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

TRUNK_TOKEN_BUCKETS: tuple[int, ...] = (64, 128, 256, 512, 1024)

__all__ = [
    "MixedStepRooflineReport",
    "MixedTrunkBatch",
    "TRUNK_TOKEN_BUCKETS",
    "estimate_mixed_step_speedup",
    "pack_mixed_tokens_for_dense_and_moe",
    "plan_mixed_prefill_decode_step",
    "run_mixed_trunk_swa_moe_layer_v3",
    "split_mixed_trunk_activations",
    "unpack_mixed_tokens_from_dense_and_moe",
]


# ===========================================================================
# 1. Mixed Ragged Prefill + Decode Trunk Planner & Pack/Unpack Formatters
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
# 2. Reference Unified Mixed Trunk SWA + MoE Layer Step (Exact Parity < 1e-5)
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
# 3. Roofline & HBM3-Traffic Calculator on 4-Chip TPU v5p-8 (2,765 GB/s/chip)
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
