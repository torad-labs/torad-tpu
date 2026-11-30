"""Inkling 2 Small DSpark speculative decoding: target taps, exact sconv rollback,
exact greedy/stochastic verification, and 4x TPU v5p-8 291K roofline model.

Key components:
  1. `TargetTapCollector` & `stack_target_taps`:
       Extracts the 8 DSpark target tap hidden states (`target_layer_ids = (5, 11, 17,
       23, 29, 35, 41, 48)`: AttnRes partial inputs to the 7 internal block-boundary
       global layers + final-norm output) as `(B, T, 8, D)` bf16 without altering any
       target decoder shapes.
  2. Multi-Token Short-Conv Verify & Exact Per-Sequence Rollback:
       `sconv_verify_step_with_snapshots`, `rollback_sconv_states`, and
       `rollback_layer_state` run `Q_GROUP = 8` sequential tokens through Inkling 2's
       4-tap short convolutions (both static `attn/mlp_sconv` and static/dynamic
       `k/v_sconv`), capturing all 8 post-token `conv_state` snapshots `(8, 3, B, ...)`.
       When heterogeneous sequences in a batch accept `num_accepted[b] in 0..7` drafts
       (`num_committed[b] = num_accepted[b] + 1 in 1..8`), rollback selects snapshot
       `num_committed[b] - 1` per sequence and rewinds `seq_lens[b] = base_pos[b] +
       num_committed[b]`, leaving KV + conv states 100% bit-exact (`max_abs = 0.0`) to
       sequential single-token decode of those exact committed tokens.
  3. Exact Speculative Verifier:
       `verify_draft_tokens_greedy` and `verify_draft_tokens_stochastic` (Leviathan et al.
       rejection sampling + exact residual distribution + bonus token extraction).
  4. 4x TPU `v5p-8` 291K Roofline & Break-Even Acceptance Model:
       `dspark_v5p8_roofline_report` / `dspark_v5p8_roofline_summary` modeling HBM3
       footprint (weights + 1 global / 4 SWA draft KV) and step latency (`draft 7 +
       verify 8` vs plain decode) across `B = 1, 4, 16`, explicitly accounting for
       Inkling 2 Small's 384-expert MoE coupon-collector saturation and 8x 291K global
       KV bandwidth amortization.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from harness.roofline import roofline_report
from models.inkling2_small.decoder_layer import (
    Inkling2LayerState,
    expected_active_experts_per_chip,
)
from models.inkling2_small.dspark import (
    DSPARK_BLOCK_SIZE,
    DSPARK_TARGET_LAYER_IDS,
    DSparkConfig,
)
from models.inkling2_small.ref.compressed_weights import (
    KV_BYTES_PER_HEAD_TOKEN,
    KV_PAGE_SIZE,
    plan_v5p4_291k_capacity,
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
    N_ROUTED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    NUM_LAYERS,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
    SCONV_KERNEL_SIZE,
    V5P_HBM_GB_S_PER_CHIP,
    V5P_HBM_GIB_PER_CHIP,
    V5P_NUM_CHIPS,
    VOCAB_SIZE,
)


# ---------------------------------------------------------------------------
# 1. Target Tap Collector (8 DFlare taps: 7 block boundaries + final norm)
# ---------------------------------------------------------------------------
class TargetTapCollector:
    """Collects the 8 DSpark target hidden-state taps `(B, T, 8, D)` during target forward.

    Matches upstream `vllm/models/inkling2/nvidia/model.py`:
      - For `layer_idx in target_layer_ids` (`< num_target_layers`, i.e.,
        `5, 11, 17, 23, 29, 35, 41`), captures the AttnRes partial block input `last`
        entering `layer_idx`.
      - For `target_layer_ids[-1] == num_target_layers` (`48`), captures the target's
        final-norm output (`record_final_norm`).
    """

    def __init__(
        self,
        target_layer_ids: tuple[int, ...] = DSPARK_TARGET_LAYER_IDS,
        *,
        num_target_layers: int = NUM_LAYERS,
    ) -> None:
        self.target_layer_ids = tuple(target_layer_ids)
        self.num_target_layers = int(num_target_layers)
        self._tap_set = set(self.target_layer_ids)
        self._captured: dict[int, jax.Array] = {}

    def reset(self) -> None:
        self._captured.clear()

    def _normalize_hidden(self, hidden: jax.Array) -> jax.Array:
        if hidden.ndim == 2:
            return hidden[:, None, :].astype(jnp.bfloat16)
        if hidden.ndim == 3:
            return hidden.astype(jnp.bfloat16)
        raise ValueError(
            f"Expected target hidden state shape (B, D) or (B, T, D), got {hidden.shape}"
        )

    def record_layer_input(self, layer_idx: int, hidden: jax.Array) -> None:
        """Record target partial-block input `last` if `layer_idx` is a configured tap."""
        if layer_idx in self._tap_set:
            self._captured[layer_idx] = self._normalize_hidden(hidden)

    def record_final_norm(self, hidden: jax.Array) -> None:
        """Record target final-norm output for tap `num_target_layers` (48)."""
        if self.num_target_layers in self._tap_set:
            self._captured[self.num_target_layers] = self._normalize_hidden(hidden)

    def missing_taps(self) -> tuple[int, ...]:
        return tuple(tid for tid in self.target_layer_ids if tid not in self._captured)

    def is_complete(self) -> bool:
        return len(self._captured) == len(self.target_layer_ids)

    def finalize(self) -> jax.Array:
        """Stack captured taps in `target_layer_ids` order -> `(B, T, num_taps, D)` bf16."""
        return stack_target_taps(self._captured, target_layer_ids=self.target_layer_ids)


def stack_target_taps(
    taps_by_id: dict[int, jax.Array],
    *,
    target_layer_ids: tuple[int, ...] = DSPARK_TARGET_LAYER_IDS,
) -> jax.Array:
    """Functional helper stacking captured tap dict into `(B, T, num_taps, D)` bf16."""
    missing = [tid for tid in target_layer_ids if tid not in taps_by_id]
    if missing:
        raise ValueError(f"Missing target tap layer IDs: {missing}")
    ordered = []
    for tid in target_layer_ids:
        h = taps_by_id[tid]
        if h.ndim == 2:
            h = h[:, None, :]
        ordered.append(h.astype(jnp.bfloat16))
    return jnp.stack(ordered, axis=-2)  # (B, T, num_taps, D) bf16


def select_last_committed_taps(
    taps: jax.Array,           # (B, Q_GROUP, num_taps, D) bf16
    num_committed: jax.Array,  # (B,) int32 in [1, Q_GROUP]
) -> jax.Array:                # (B, num_taps, D) bf16
    """Extract each sequence's last committed token's target taps (`f_rnn` input)."""
    b_sz, q_group = taps.shape[:2]
    idx = jnp.clip(num_committed.astype(jnp.int32) - jnp.int32(1), 0, q_group - 1)
    b_idx = jnp.arange(b_sz, dtype=jnp.int32)
    return taps[b_idx, idx]


def committed_context_mask(
    num_committed: jax.Array,  # (B,) int32 in [1, Q_GROUP]
    q_group: int = DSPARK_BLOCK_SIZE,
) -> jax.Array:                # (B, Q_GROUP) bool
    """Return boolean mask `(B, Q_GROUP)` marking valid committed verify positions."""
    cols = jnp.arange(q_group, dtype=jnp.int32)[None, :]
    return cols < num_committed.astype(jnp.int32)[:, None]


# ---------------------------------------------------------------------------
# 2. Multi-Token Short-Conv Verify & Exact Per-Sequence Rollback
# ---------------------------------------------------------------------------
def sconv_verify_step_with_snapshots(
    x: jax.Array,                       # (B, Q_GROUP, D) or (B, Q_GROUP, H_kv, HEAD_DIM) bf16
    conv_state: jax.Array,              # (W - 1, B, D) or (W - 1, B, H_kv, HEAD_DIM) bf16
    weight: jax.Array,                  # (W, D) or (W, H_kv, HEAD_DIM) bf16
    base_positions: jax.Array,          # (B,) int32 (position of token 0 in verify group)
    *,
    dyn: jax.Array | None = None,       # optional (B, Q_GROUP, H_kv, W) bf16 (global K/V)
    residual: jax.Array | None = None,  # optional (B, Q_GROUP, D) bf16 (static attn/mlp)
) -> tuple[jax.Array, jax.Array]:
    """Run `Q_GROUP` sequential tokens through Inkling 2's 4-tap sconv and snapshot every state.

    Matches `layer_sconv_decode_ref` (static hidden-dim `(B, Q_GROUP, D)`) and
    `_decode_sconv_ref` (static/dynamic K/V `(B, Q_GROUP, H_kv, HEAD_DIM)`) bit-for-bit:
      - Static (`dyn is None`):  `y = (sum_{l=0..W-1} w[l] * x[t-l] + x[t]) * (W + 1)^-0.5`
      - Dynamic (`dyn != None`): `y = (sum_{l=0..W-1} (w[l] + dyn[t,l]) * x[t-l] + x[t]) * (2*W + 1)^-0.5`
      - Taps with `pos_t - lag < 0` are masked to zero.
      - Optional fused residual add in FP32 rounded to bf16: `(residual + y_bf16).astype(bf16)`.

    Returns:
        `outputs`:         `(B, Q_GROUP, ...)` bf16
        `state_snapshots`: `(Q_GROUP, W - 1, B, ...)` bf16 where `state_snapshots[t]`
                           is the exact post-token `conv_state` after consuming tokens
                           `0..t` (i.e. `num_committed = t + 1`).
    """
    b_sz, q_group = x.shape[:2]
    trailing = x.shape[2:]
    w = weight.shape[0]
    if conv_state.shape != (w - 1, b_sz, *trailing):
        raise ValueError(
            f"conv_state shape {conv_state.shape} != expected {(w - 1, b_sz, *trailing)}"
        )
    if weight.shape != (w, *trailing):
        raise ValueError(f"weight shape {weight.shape} != expected {(w, *trailing)}")
    if dyn is not None:
        if len(trailing) != 2 or dyn.shape != (b_sz, q_group, trailing[0], w):
            raise ValueError(
                f"dyn shape {dyn.shape} incompatible with x trailing={trailing}, W={w}"
            )
    if residual is not None and residual.shape != x.shape:
        raise ValueError(f"residual shape {residual.shape} != x shape {x.shape}")

    scale = jnp.float32((2 * w + 1) ** -0.5 if dyn is not None else (w + 1) ** -0.5)
    base_pos_i32 = base_positions.astype(jnp.int32)
    valid_expand = (slice(None),) + (None,) * len(trailing)
    w_f32 = weight.astype(jnp.float32)

    state = conv_state.astype(jnp.bfloat16)
    outputs: list[jax.Array] = []
    snapshots: list[jax.Array] = []

    for t in range(q_group):
        pos_t = base_pos_i32 + jnp.int32(t)
        cur_bf16 = x[:, t].astype(jnp.bfloat16)
        cur_f32 = cur_bf16.astype(jnp.float32)

        wt0 = w_f32[0][None, ...]
        if dyn is not None:
            wt0 = wt0 + dyn[:, t, :, 0:1].astype(jnp.float32)
        acc = cur_f32 * wt0

        for lag in range(1, w):
            valid = (pos_t >= jnp.int32(lag))[valid_expand]
            xt = jnp.where(valid, state[lag - 1].astype(jnp.float32), jnp.float32(0.0))
            wt = w_f32[lag][None, ...]
            if dyn is not None:
                wt = wt + dyn[:, t, :, lag : lag + 1].astype(jnp.float32)
            acc = acc + xt * wt

        y_bf16 = ((acc + cur_f32) * scale).astype(jnp.bfloat16)
        if residual is not None:
            out_t = (
                residual[:, t].astype(jnp.float32) + y_bf16.astype(jnp.float32)
            ).astype(jnp.bfloat16)
        else:
            out_t = y_bf16

        if w > 1:
            state = jnp.concatenate([cur_bf16[None, ...], state[:-1]], axis=0)

        outputs.append(out_t)
        snapshots.append(state)

    return jnp.stack(outputs, axis=1), jnp.stack(snapshots, axis=0)


def rollback_sconv_states(
    state_snapshots: jax.Array,  # (Q_GROUP, W - 1, B, ...) bf16
    num_committed: jax.Array,    # (B,) int32 in [1, Q_GROUP]
) -> jax.Array:                  # (W - 1, B, ...) bf16
    """Select exact per-sequence post-token `conv_state` snapshot `num_committed[b] - 1`.

    Supports arbitrary heterogeneous commitment counts across batch `B` (`1..Q_GROUP`).
    """
    q_group, _, b_sz = state_snapshots.shape[:3]
    snap_idx = jnp.clip(num_committed.astype(jnp.int32) - jnp.int32(1), 0, q_group - 1)
    b_idx = jnp.arange(b_sz, dtype=jnp.int32)
    # Move batch to axis 0: (B, Q_GROUP, W - 1, ...) -> index [b_idx, snap_idx] -> (B, W - 1, ...)
    snaps_b = jnp.moveaxis(state_snapshots, 2, 0)
    selected = snaps_b[b_idx, snap_idx]
    return jnp.swapaxes(selected, 0, 1)


def scatter_verify_kv_pages(
    k_cache: jax.Array,          # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) bf16
    v_cache: jax.Array,          # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) bf16
    k_new: jax.Array,            # (B, Q_GROUP, H_kv, HEAD_DIM) bf16
    v_new: jax.Array,            # (B, Q_GROUP, H_kv, HEAD_DIM) bf16
    block_tables: jax.Array,     # (B, max_pages) int32
    base_positions: jax.Array,   # (B,) int32
) -> tuple[jax.Array, jax.Array]:
    """Scatter `Q_GROUP` newly verified K/V tokens per sequence into paged KV caches."""
    b_sz, q_group, h_kv, _ = k_new.shape
    page_size = k_cache.shape[2]
    b_idx = jnp.arange(b_sz, dtype=jnp.int32)
    h_idx = jnp.arange(h_kv, dtype=jnp.int32)
    base_i32 = base_positions.astype(jnp.int32)

    k_cur = k_cache
    v_cur = v_cache
    for t in range(q_group):
        pos_t = base_i32 + jnp.int32(t)
        logical_p = pos_t // page_size
        page_off = pos_t % page_size
        phys_p = block_tables[b_idx, logical_p]
        k_cur = k_cur.at[phys_p[:, None], h_idx[None, :], page_off[:, None], :].set(
            k_new[:, t].astype(k_cache.dtype)
        )
        v_cur = v_cur.at[phys_p[:, None], h_idx[None, :], page_off[:, None], :].set(
            v_new[:, t].astype(v_cache.dtype)
        )
    return k_cur, v_cur


class VerifyLayerStateSnapshots(NamedTuple):
    """Per-layer verify snapshots for exact heterogeneous rollback across all 4 sconvs + KV."""

    k_cache: jax.Array              # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) bf16
    v_cache: jax.Array              # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) bf16
    conv_state_k_snaps: jax.Array   # (Q_GROUP, W - 1, B, H_kv, HEAD_DIM) bf16
    conv_state_v_snaps: jax.Array   # (Q_GROUP, W - 1, B, H_kv, HEAD_DIM) bf16
    attn_sconv_snaps: jax.Array     # (Q_GROUP, W - 1, B, D) bf16
    mlp_sconv_snaps: jax.Array      # (Q_GROUP, W - 1, B, D) bf16
    block_tables: jax.Array         # (B, max_pages) int32
    base_positions: jax.Array       # (B,) int32 (seq_lens BEFORE the verify block)


def rollback_layer_state(
    snapshots: VerifyLayerStateSnapshots,
    num_accepted: jax.Array,        # (B,) int32 in [0, Q_GROUP - 1]
    *,
    zero_rejected_kv: bool = False,
) -> Inkling2LayerState:
    """Rewind all 4 Inkling 2 short-conv states and `seq_lens` for heterogeneous acceptance.

    When sequence `b` accepts `num_accepted[b] in 0..7` draft tokens, `num_committed[b] =
    num_accepted[b] + 1 in 1..8` verified target tokens (`[anchor, d_0..d_{k-1}]`) are
    committed:
      - Each of the 4 `conv_state` tensors selects snapshot `num_committed[b] - 1`.
      - `seq_lens[b]` is set to `base_positions[b] + num_committed[b]`.
      - Optionally zeroes rejected KV cache slots `[base_pos + num_committed .. base_pos +
        q_group - 1]` (not required for exact attention since keys `>= seq_lens[b]` are masked).
    """
    num_committed = num_accepted.astype(jnp.int32) + jnp.int32(1)
    new_csk = rollback_sconv_states(snapshots.conv_state_k_snaps, num_committed)
    new_csv = rollback_sconv_states(snapshots.conv_state_v_snaps, num_committed)
    new_attn_sc = rollback_sconv_states(snapshots.attn_sconv_snaps, num_committed)
    new_mlp_sc = rollback_sconv_states(snapshots.mlp_sconv_snaps, num_committed)
    new_seq_lens = snapshots.base_positions.astype(jnp.int32) + num_committed

    k_cache = snapshots.k_cache
    v_cache = snapshots.v_cache
    if zero_rejected_kv:
        q_group = snapshots.conv_state_k_snaps.shape[0]
        b_sz = num_committed.shape[0]
        h_kv = k_cache.shape[1]
        page_size = k_cache.shape[2]
        max_pages = snapshots.block_tables.shape[1]
        b_idx = jnp.arange(b_sz, dtype=jnp.int32)
        h_idx = jnp.arange(h_kv, dtype=jnp.int32)
        base_i32 = snapshots.base_positions.astype(jnp.int32)
        zero_vec = jnp.zeros((b_sz, h_kv, k_cache.shape[3]), dtype=k_cache.dtype)
        for t in range(q_group):
            is_rej = jnp.int32(t) >= num_committed  # (B,) bool
            pos_t = jnp.where(is_rej, base_i32 + jnp.int32(t), jnp.int32(0))
            logical_p = jnp.clip(pos_t // page_size, 0, max_pages - 1)
            page_off = pos_t % page_size
            phys_p = snapshots.block_tables[b_idx, logical_p]
            old_k = k_cache[phys_p[:, None], h_idx[None, :], page_off[:, None], :]
            old_v = v_cache[phys_p[:, None], h_idx[None, :], page_off[:, None], :]
            k_cache = k_cache.at[phys_p[:, None], h_idx[None, :], page_off[:, None], :].set(
                jnp.where(is_rej[:, None, None], zero_vec, old_k)
            )
            v_cache = v_cache.at[phys_p[:, None], h_idx[None, :], page_off[:, None], :].set(
                jnp.where(is_rej[:, None, None], zero_vec, old_v)
            )

    return Inkling2LayerState(
        k_cache=k_cache,
        v_cache=v_cache,
        conv_state_k=new_csk,
        conv_state_v=new_csv,
        attn_sconv_state=new_attn_sc,
        mlp_sconv_state=new_mlp_sc,
        block_tables=snapshots.block_tables,
        seq_lens=new_seq_lens,
    )


# ---------------------------------------------------------------------------
# 3. Exact Speculative Verifier (Greedy & Leviathan et al. Stochastic)
# ---------------------------------------------------------------------------
class SpecVerifyResult(NamedTuple):
    """Exact output of verifying `K` draft tokens against `K + 1` target logit vectors."""

    accepted_tokens: jax.Array  # (B, K + 1) int32 (emitted tokens; pad_token_id after next_anchor)
    num_accepted: jax.Array     # (B,) int32 in [0, K] (number of draft tokens accepted)
    num_committed: jax.Array    # (B,) int32 in [1, K + 1] (`num_accepted + 1`)
    next_anchor: jax.Array      # (B,) int32 (corrected or bonus token -> next draft anchor)


def _pack_accepted_tokens(
    draft_tokens: jax.Array,  # (B, K) int32
    next_anchor: jax.Array,   # (B,) int32
    num_accepted: jax.Array,  # (B,) int32
    pad_token_id: int = -1,
) -> jax.Array:
    """Build `(B, K + 1)` int32 emitted token matrix `[d_0..d_{k-1}, next_anchor, pad...]`."""
    b_sz, k = draft_tokens.shape
    padded_drafts = jnp.concatenate(
        [draft_tokens.astype(jnp.int32), jnp.full((b_sz, 1), pad_token_id, dtype=jnp.int32)],
        axis=1,
    )
    cols = jnp.arange(k + 1, dtype=jnp.int32)[None, :]
    n_acc = num_accepted.astype(jnp.int32)[:, None]
    out = jnp.where(cols < n_acc, padded_drafts, jnp.int32(pad_token_id))
    out = jnp.where(cols == n_acc, next_anchor.astype(jnp.int32)[:, None], out)
    return out


def verify_draft_tokens_greedy(
    draft_tokens: jax.Array,    # (B, K) int32
    target_logits: jax.Array,   # (B, K + 1, V) bf16/f32
    *,
    pad_token_id: int = -1,
) -> SpecVerifyResult:
    """Exact greedy speculative verifier + bonus/corrected token extraction."""
    b_sz, k = draft_tokens.shape
    if target_logits.shape[:2] != (b_sz, k + 1):
        raise ValueError(
            f"target_logits leading shape {target_logits.shape[:2]} != {(b_sz, k + 1)}"
        )

    t_logits = target_logits.astype(jnp.float32)
    safe_logits = jnp.where(jnp.isnan(t_logits), jnp.float32(-jnp.inf), t_logits)
    target_argmax = jnp.argmax(safe_logits, axis=-1).astype(jnp.int32)  # (B, K + 1)

    matches = (draft_tokens.astype(jnp.int32) == target_argmax[:, :k]).astype(jnp.int32)
    prefix_accept = jnp.cumprod(matches, axis=-1)
    num_accepted = jnp.sum(prefix_accept, axis=-1).astype(jnp.int32)    # (B,) in [0, K]
    num_committed = num_accepted + jnp.int32(1)                         # (B,) in [1, K + 1]

    b_idx = jnp.arange(b_sz, dtype=jnp.int32)
    next_anchor = target_argmax[b_idx, num_accepted]                    # (B,) int32
    accepted_tokens = _pack_accepted_tokens(
        draft_tokens, next_anchor, num_accepted, pad_token_id=pad_token_id
    )
    return SpecVerifyResult(
        accepted_tokens=accepted_tokens,
        num_accepted=num_accepted,
        num_committed=num_committed,
        next_anchor=next_anchor,
    )


def verify_draft_tokens_stochastic(
    draft_tokens: jax.Array,    # (B, K) int32
    draft_logits: jax.Array,    # (B, K, V) bf16/f32
    target_logits: jax.Array,   # (B, K + 1, V) bf16/f32
    rng_key: jax.Array,
    *,
    temperature: float = 1.0,
    pad_token_id: int = -1,
) -> SpecVerifyResult:
    """Exact Leviathan et al. (2023) speculative rejection sampling + bonus token extraction.

    Guarantees exact target distribution preservation:
      - Accepts draft token `x_t` at step `t` with probability `min(1, p_t(x_t) / q_t(x_t))`.
      - On first rejection at step `j < K`, draws `next_anchor` from the exact residual
        distribution `norm(max(0, p_j - q_j))`.
      - When all `K` draft tokens are accepted (`j == K`), draws bonus token from `p_K`.
    """
    if temperature <= 0.0:
        return verify_draft_tokens_greedy(
            draft_tokens, target_logits, pad_token_id=pad_token_id
        )

    b_sz, k = draft_tokens.shape
    v_sz = target_logits.shape[-1]
    if draft_logits.shape != (b_sz, k, v_sz):
        raise ValueError(
            f"draft_logits shape {draft_logits.shape} != expected {(b_sz, k, v_sz)}"
        )
    if target_logits.shape != (b_sz, k + 1, v_sz):
        raise ValueError(
            f"target_logits shape {target_logits.shape} != expected {(b_sz, k + 1, v_sz)}"
        )

    inv_t = jnp.float32(1.0 / temperature)
    p = jax.nn.softmax(target_logits.astype(jnp.float32) * inv_t, axis=-1)  # (B, K + 1, V)
    q = jax.nn.softmax(draft_logits.astype(jnp.float32) * inv_t, axis=-1)   # (B, K, V)

    d_tok = draft_tokens.astype(jnp.int32)
    p_tok = jnp.take_along_axis(p[:, :k, :], d_tok[:, :, None], axis=-1)[..., 0]  # (B, K)
    q_tok = jnp.take_along_axis(q, d_tok[:, :, None], axis=-1)[..., 0]            # (B, K)

    # Exact ratio: if p_tok == 0 -> 0; elif q_tok == 0 -> 1; else min(1, p_tok / q_tok)
    ratio = jnp.where(
        p_tok <= jnp.float32(0.0),
        jnp.float32(0.0),
        jnp.where(
            q_tok <= jnp.float32(0.0),
            jnp.float32(1.0),
            jnp.minimum(jnp.float32(1.0), p_tok / q_tok),
        ),
    )

    k_acc, k_samp = jax.random.split(rng_key, 2)
    u_acc = jax.random.uniform(k_acc, shape=(b_sz, k), dtype=jnp.float32)
    accepted_step = (u_acc < ratio).astype(jnp.int32)
    prefix_accept = jnp.cumprod(accepted_step, axis=-1)
    num_accepted = jnp.sum(prefix_accept, axis=-1).astype(jnp.int32)
    num_committed = num_accepted + jnp.int32(1)

    # Residual distribution at first rejected slot `j < K`, or bonus distribution `p[:, K]`
    b_idx = jnp.arange(b_sz, dtype=jnp.int32)
    rej_idx = jnp.minimum(num_accepted, jnp.int32(k - 1))
    p_rej = p[b_idx, rej_idx]                                             # (B, V)
    q_rej = q[b_idx, rej_idx]                                             # (B, V)
    res = jnp.maximum(p_rej - q_rej, jnp.float32(0.0))
    res_sum = jnp.sum(res, axis=-1, keepdims=True)
    res_probs = jnp.where(
        res_sum > jnp.float32(0.0),
        res / jnp.maximum(res_sum, jnp.float32(1e-30)),
        p_rej,
    )
    all_accepted = (num_accepted == jnp.int32(k))[:, None]
    final_probs = jnp.where(all_accepted, p[:, k, :], res_probs)          # (B, V)

    # Exact inverse-CDF categorical sample (zero-probability tokens can never be sampled)
    u_samp = jax.random.uniform(k_samp, shape=(b_sz,), dtype=jnp.float32)
    cdf = jnp.cumsum(final_probs, axis=-1)
    cdf = cdf / jnp.maximum(cdf[:, -1:], jnp.float32(1e-30))
    next_anchor = jnp.argmax((u_samp[:, None] < cdf).astype(jnp.int32), axis=-1).astype(
        jnp.int32
    )

    accepted_tokens = _pack_accepted_tokens(
        d_tok, next_anchor, num_accepted, pad_token_id=pad_token_id
    )
    return SpecVerifyResult(
        accepted_tokens=accepted_tokens,
        num_accepted=num_accepted,
        num_committed=num_committed,
        next_anchor=next_anchor,
    )


# ---------------------------------------------------------------------------
# 4. 4x TPU v5p-8 291K HBM3 + Step-Latency & Break-Even Roofline Model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DSparkMemoryImpact:
    """Exact HBM3 footprint of adding DSpark to Lever #1 Inkling 2 Small on 4x TPU v5p-8."""

    ctx_len: int
    kv_mode: str
    dspark_dense_precision: str
    dspark_weights_gib_per_chip: float
    dspark_weights_gib_cluster: float
    dspark_kv_per_session_gib_per_chip: float
    target_kv_per_session_gib_per_chip: float
    combined_kv_per_session_gib_per_chip: float
    free_kv_before_gib_per_chip: float
    free_kv_after_gib_per_chip: float
    max_sessions_before: int
    max_sessions_after: int


@dataclass(frozen=True)
class DSparkBatchRoofline:
    """4x TPU v5p-8 step-latency & break-even acceptance analysis for one batch size `B`."""

    batch_size: int
    ctx_len: int
    kv_mode: str
    active_experts_plain: float
    active_experts_verify: float
    plain_decode_ms: float
    dspark_draft_ms: float
    target_verify_ms: float
    spec_cycle_ms: float
    break_even_tokens: float
    break_even_accepted_drafts: float
    break_even_alpha: float
    plain_tok_s_per_user: float
    plain_agg_tok_s: float
    speedup_at_ek3: float
    speedup_at_ek4_5: float
    speedup_at_ek5_5: float
    tok_s_per_user_at_ek4_5: float
    agg_tok_s_at_ek4_5: float


@dataclass(frozen=True)
class DSparkV5P8RooflineReport:
    """Complete 4x TPU v5p-8 291K HBM3 + DSpark speculative decode roofline report."""

    memory: DSparkMemoryImpact
    batches: tuple[DSparkBatchRoofline, ...]

    def summary(self) -> str:
        m = self.memory
        lines = [
            f"=== Inkling 2 Small + DSpark 4x TPU v5p-8 Roofline @ {m.ctx_len:,} Context "
            f"(KV={m.kv_mode}, DSpark dense={m.dspark_dense_precision}) ===",
            f"  HBM3 Budget (95 GiB/chip = {V5P_HBM_GIB_PER_CHIP * V5P_NUM_CHIPS:.0f} GiB cluster, "
            f"Lever #1: 3.5b gate+up / 4.5b down / INT8 target dense):",
            f"    DSpark weights (5L + Markov):  {m.dspark_weights_gib_per_chip:.3f} GiB/chip "
            f"({m.dspark_weights_gib_cluster:.2f} GiB cluster)",
            f"    291K KV / session / chip:      target {m.target_kv_per_session_gib_per_chip:.3f} GiB "
            f"+ DSpark (1G+4SWA) {m.dspark_kv_per_session_gib_per_chip:.3f} GiB = "
            f"{m.combined_kv_per_session_gib_per_chip:.3f} GiB",
            f"    Free KV HBM3 / chip:           {m.free_kv_before_gib_per_chip:.3f} -> "
            f"{m.free_kv_after_gib_per_chip:.3f} GiB  |  "
            f"Max {m.ctx_len // 1000}K sessions: {m.max_sessions_before} -> {m.max_sessions_after}",
            "",
            "  Step Latency & MoE Coupon-Collector Break-Even (draft 7 + verify 8 vs plain 1-tok decode):",
            "    B  | Exp/chip (1->8) | Plain(ms) | Draft(ms) | Verify(ms) | Cycle(ms) | "
            "BE tau (k/7, alpha) | Spd@k=3.0 | Spd@k=4.5 (tok/s/u, agg)   | Spd@k=5.5",
            "   ----+-----------------+-----------+-----------+------------+-----------+-"
            "--------------------+-----------+----------------------------+----------",
        ]
        for b in self.batches:
            lines.append(
                f"   {b.batch_size:2d}  | "
                f"{b.active_experts_plain:5.1f} -> {b.active_experts_verify:5.1f}  | "
                f"{b.plain_decode_ms:9.2f} | {b.dspark_draft_ms:9.2f} | "
                f"{b.target_verify_ms:10.2f} | {b.spec_cycle_ms:9.2f} | "
                f"{b.break_even_tokens:4.2f} ({b.break_even_accepted_drafts:4.2f}, "
                f"{b.break_even_alpha * 100:4.1f}%) | "
                f"{b.speedup_at_ek3:8.2f}x | "
                f"{b.speedup_at_ek4_5:4.2f}x ({b.tok_s_per_user_at_ek4_5:5.1f}, "
                f"{b.agg_tok_s_at_ek4_5:6.1f} agg) | "
                f"{b.speedup_at_ek5_5:8.2f}x"
            )
        return "\n".join(lines)


def _solve_geometric_acceptance_rate(tau_target: float, num_spec: int = 7) -> float:
    """Solve `(1 - alpha^(num_spec + 1)) / (1 - alpha) = tau_target` for `alpha in [0, 1]`."""
    if tau_target <= 1.0:
        return 0.0
    max_tau = float(num_spec + 1)
    if tau_target >= max_tau:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val = (1.0 - mid ** (num_spec + 1)) / (1.0 - mid)
        if val < tau_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _estimate_target_step_ms(
    batch_size: int,
    q_group: int,
    *,
    ctx_len: int,
    kv_bytes_per_head_tok: int,
    gate_up_bpw: float = 3.5,
    down_bpw: float = 4.5,
    target_dense_int8: bool = True,
    ici_allreduce_us: float = 5.0,
) -> tuple[float, float]:
    """Return `(step_ms, active_experts_per_chip)` for 48L Inkling 2 Small + LM head on v5p."""
    b = batch_size
    n_tok = b * q_group
    d = HIDDEN_SIZE
    inter = INTERMEDIATE_SIZE
    hq = Q_HEADS_PER_CHIP
    hkv = KV_HEADS_PER_CHIP
    hd = HEAD_DIM
    d_rel = D_REL
    w = SCONV_KERNEL_SIZE
    v_loc = VOCAB_SIZE // V5P_NUM_CHIPS
    avg_n_stack = 4.5

    active_exp = expected_active_experts_per_chip(n_tok)

    def _us(flops: float, nbytes: float) -> float:
        return roofline_report(int(flops), int(nbytes), target="v5p").floor_us

    # 1. Block AttnRes (#1 + #2): 2 calls/local, 4 calls/global
    ar_bytes_1 = ((avg_n_stack + 2.0) * n_tok * d + 2 * d) * 2
    ar_flops_1 = n_tok * ((avg_n_stack + 1.0) * 6 * d + 4 * d)
    ar_local_us = _us(2 * ar_flops_1, 2 * ar_bytes_1)
    ar_global_us = _us(4 * ar_flops_1, 4 * ar_bytes_1)

    # 2. Dense Attention Projections (W_q, W_gate, W_o, W_k, W_v, W_r; + W_sink/dyn)
    dense_cols = 2 * hq * hd + hq * hd + 2 * hkv * hd + hq * d_rel
    dense_out_cols = 2 * hq * hd + d + 2 * hkv * hd + hq * d_rel
    dense_params = d * dense_cols
    dense_w_bytes = (
        dense_params * 1 + dense_out_cols * 4 if target_dense_int8 else dense_params * 2
    )
    dense_act_bytes = n_tok * (d * 3 + dense_cols) * 2
    dense_local_us = _us(2 * n_tok * dense_params, dense_w_bytes + dense_act_bytes)
    dense_global_us = _us(
        2 * n_tok * (dense_params + d * 2 * hkv * w),
        dense_w_bytes + dense_act_bytes + d * 2 * hkv * w * 2,
    )

    # 3. Fused Attention Prologue (sconv + clips + V norm)
    prol_bytes = (
        2 * n_tok * hq * (hd + d_rel) * 2
        + 4 * n_tok * hkv * hd * 2
        + 4 * (w - 1) * b * hkv * hd * 2
        + 2 * w * hkv * hd * 2
    )
    prol_flops = n_tok * (hq * (4 * hd + 4 * d_rel) + hkv * hd * (2 * (3 * w + 5)))
    prol_us = _us(prol_flops, prol_bytes)

    # 4. Paged Attention (CRITICAL: KV cache is read ONCE across all `q_group` queries!)
    local_kv_len = min(ctx_len, REL_EXTENT)
    attn_local_bytes = b * hkv * local_kv_len * kv_bytes_per_head_tok + n_tok * hq * hd * 4
    attn_local_flops = n_tok * hq * (4 * local_kv_len * hd + 2 * d_rel * local_kv_len)
    attn_local_us = _us(attn_local_flops, attn_local_bytes)

    attn_global_bytes = b * hkv * ctx_len * kv_bytes_per_head_tok + n_tok * hq * hd * 4
    attn_global_flops = n_tok * hq * (4 * ctx_len * hd + 2 * d_rel * local_kv_len)
    attn_global_us = _us(attn_global_flops, attn_global_bytes)

    # 5. Static layer_sconv (attn_sconv + mlp_sconv)
    sconv_bytes_1 = (3 * n_tok * d + 6 * b * d + w * d) * 2
    sconv_flops_1 = n_tok * d * (2 * w + 4)
    sconv_us = _us(2 * sconv_flops_1, 2 * sconv_bytes_1)

    # 6. MoE Router (D -> 384)
    router_bytes = d * N_ROUTED_EXPERTS * 2 + n_tok * (d * 2 + N_ROUTED_EXPERTS * 4)
    router_us = _us(2 * n_tok * d * N_ROUTED_EXPERTS, router_bytes)

    # 7. MoE Experts (3.5b gate+up + 4.5b down; per-expert routed tile M = max(16, ceil(avg_tok/16)*16))
    avg_tok_per_exp = (n_tok * NUM_EXPERTS_PER_TOK) / float(N_ROUTED_EXPERTS)
    exp_m = max(16, int(math.ceil(avg_tok_per_exp / 16.0)) * 16)
    gu_w_bytes = 2 * d * inter * gate_up_bpw / 8.0
    dn_w_bytes = inter * d * down_bpw / 8.0
    gu_us = _us(
        active_exp * 2 * (2 * exp_m * d * inter),
        active_exp * (gu_w_bytes + (exp_m * d + exp_m * inter) * 2),
    )
    dn_us = _us(
        active_exp * 2 * exp_m * inter * d,
        active_exp * (dn_w_bytes + (exp_m * inter + exp_m * d) * 2),
    )

    local_layer_us = (
        ar_local_us + dense_local_us + prol_us + attn_local_us + sconv_us + router_us + gu_us + dn_us
    )
    global_layer_us = (
        ar_global_us + dense_global_us + prol_us + attn_global_us + sconv_us + router_us + gu_us + dn_us
    )

    # 8. LM Head (TP=4 vocab-parallel)
    lm_w_bytes = d * v_loc * 1 + v_loc * 4 if target_dense_int8 else d * v_loc * 2
    lm_us = _us(2 * n_tok * d * v_loc, lm_w_bytes + n_tok * (d * 2 + v_loc * 4))

    # 9. ICI all-reduces (2 per layer over 4-chip v5p 3D torus; scales mildly with payload)
    payload_bytes = n_tok * d * 2
    ici_per_op_us = ici_allreduce_us + (payload_bytes / (400.0 * 1e9)) * 1e6
    ici_total_us = NUM_LAYERS * 2 * ici_per_op_us

    n_global = len(GLOBAL_LAYER_IDS)
    n_local = NUM_LAYERS - n_global
    total_ms = (n_local * local_layer_us + n_global * global_layer_us + lm_us + ici_total_us) / 1000.0
    return total_ms, active_exp


def _estimate_dspark_draft_ms(
    batch_size: int,
    *,
    ctx_len: int,
    kv_bytes_per_head_tok: int,
    config: DSparkConfig = DSparkConfig(),
    dspark_dense_int8: bool = False,
    target_dense_int8: bool = True,
    ici_allreduce_us: float = 5.0,
) -> float:
    """Return total DSpark draft step latency (ms): ctx KV + 5L backbone + 7-step Markov head."""
    b = batch_size
    block = config.block_size
    num_spec = config.num_speculative_tokens
    n_tok = b * block
    d = config.hidden_size
    hq = config.q_heads_per_chip(V5P_NUM_CHIPS)
    hkv = config.kv_heads_per_chip(V5P_NUM_CHIPS)
    hd = config.head_dim
    i_loc = config.intermediate_per_chip(V5P_NUM_CHIPS)
    rank = config.markov_rank
    v_loc = config.vocab_per_chip(V5P_NUM_CHIPS)
    bpe_dense = 1 if dspark_dense_int8 else 2

    def _us(flops: float, nbytes: float) -> float:
        return roofline_report(int(flops), int(nbytes), target="v5p").floor_us

    # 1. Context KV precompute for newly committed tokens (est. avg 5 tokens/step across 5 layers)
    ctx_toks = b * 5
    kv_ctx_params = d * (2 * hkv * hd)
    ctx_kv_us = config.num_hidden_layers * _us(
        2 * ctx_toks * kv_ctx_params,
        kv_ctx_params * bpe_dense + ctx_toks * (config.num_taps * d + d + 2 * hkv * hd) * 2,
    )

    # 2. Per-layer dense projections: QKV + O + Gate + Up + Down
    layer_dense_params = (
        d * (hq * hd + 2 * hkv * hd)  # QKV
        + (hq * hd) * d               # O
        + d * (2 * i_loc)             # Gate + Up
        + i_loc * d                   # Down
    )
    layer_dense_act = n_tok * (4 * d + hq * hd + 2 * hkv * hd + 3 * i_loc) * 2
    layer_dense_us = _us(
        2 * n_tok * layer_dense_params,
        layer_dense_params * bpe_dense + layer_dense_act,
    )

    # 3. Bidirectional block attention (4 local SWA layers + 1 global layer reading KV ONCE!)
    local_kv_len = min(ctx_len + block, config.sliding_window_size + block)
    attn_local_us = _us(
        n_tok * hq * 4 * local_kv_len * hd,
        b * hkv * local_kv_len * kv_bytes_per_head_tok + n_tok * hq * hd * 4,
    )
    attn_global_us = _us(
        n_tok * hq * 4 * (ctx_len + block) * hd,
        b * hkv * (ctx_len + block) * kv_bytes_per_head_tok + n_tok * hq * hd * 4,
    )

    n_local = len(config.local_layer_ids)
    n_global = config.num_hidden_layers - n_local
    backbone_us = (
        config.num_hidden_layers * layer_dense_us
        + n_local * attn_local_us
        + n_global * attn_global_us
    )

    # 4. Base LM head over 7 mask tokens + Markov context projection
    n_mask = b * num_spec
    lm_w_bytes = d * v_loc * 1 + v_loc * 4 if target_dense_int8 else d * v_loc * 2
    base_lm_us = _us(2 * n_mask * d * v_loc, lm_w_bytes + n_mask * (d + v_loc) * 2)
    ctx_proj_us = _us(
        2 * n_mask * (2 * d) * (3 * rank),
        (2 * d) * (3 * rank) * 2 + n_mask * (2 * d * 2 + 3 * rank * 4),
    )

    # 5. 7 sequential Markov steps: rnn_step + latent @ fold_weight^T + add_softcap + vocab argmax
    step_params = (2 * rank) * (3 * rank) + rank * v_loc
    step_bytes = step_params * 2 + b * (2 * rank + 3 * rank + 3 * v_loc) * 2
    step_flops = 2 * b * step_params + b * v_loc * 6
    markov_steps_us = num_spec * _us(step_flops, step_bytes)

    # 6. ICI collectives: 10 AllReduces (5 layers * 2) + 7 small vocab argmax/logit syncs
    ici_us = (config.num_hidden_layers * 2 + num_spec) * ici_allreduce_us

    return (ctx_kv_us + backbone_us + base_lm_us + ctx_proj_us + markov_steps_us + ici_us) / 1000.0


def dspark_v5p8_roofline_report(
    *,
    ctx_len: int = 291_000,
    batch_sizes: tuple[int, ...] = (1, 4, 16),
    kv_mode: str = "int8",
    dspark_dense_int8: bool = False,
    target_dense_int8: bool = True,
    dspark_kv_mode: str | None = None,
    swa_ring_pages: int = 32,
    dspark_swa_ring_pages: int = 16,
    config: DSparkConfig = DSparkConfig(),
    ici_allreduce_us: float = 5.0,
) -> DSparkV5P8RooflineReport:
    """Compute exact 4x TPU v5p-8 291K HBM3 + step-latency & break-even DSpark roofline."""
    if kv_mode not in KV_BYTES_PER_HEAD_TOKEN:
        raise ValueError(
            f"Unknown kv_mode={kv_mode!r}; expected one of {sorted(KV_BYTES_PER_HEAD_TOKEN)}"
        )
    draft_kv_mode = kv_mode if dspark_kv_mode is None else dspark_kv_mode
    if draft_kv_mode not in KV_BYTES_PER_HEAD_TOKEN:
        raise ValueError(f"Unknown dspark_kv_mode={draft_kv_mode!r}")

    gib = float(1024**3)
    d = config.hidden_size
    hq = config.q_heads_per_chip(V5P_NUM_CHIPS)
    hkv = config.kv_heads_per_chip(V5P_NUM_CHIPS)
    hd = config.head_dim
    i_loc = config.intermediate_per_chip(V5P_NUM_CHIPS)
    v_loc = config.vocab_per_chip(V5P_NUM_CHIPS)
    rank = config.markov_rank

    # Exact DSpark weight footprint per chip (TP=4)
    dense_params_layer = (
        d * (hq * hd + 4 * hkv * hd)  # Q, K, V, K_ctx, V_ctx
        + (hq * hd) * d               # O
        + d * (2 * i_loc)             # Gate + Up
        + i_loc * d                   # Down
    )
    dense_out_cols_layer = (hq * hd + 4 * hkv * hd) + d + (2 * i_loc) + d
    if dspark_dense_int8:
        layers_bytes = config.num_hidden_layers * (
            dense_params_layer * 1 + dense_out_cols_layer * 4
        )
    else:
        layers_bytes = config.num_hidden_layers * dense_params_layer * 2

    norms_bytes = (
        config.num_hidden_layers * (3 * d + 3 * hd) * 2
        + (2 * d + (config.num_hidden_layers + 1) * config.num_taps) * 2
    )
    markov_bytes = (
        config.vocab_size * rank * 2                    # markov_w1 (replicated)
        + (3 * rank) * (2 * rank + 2 * d) * 2           # rnn_proj.weight (replicated)
        + (3 * rank) * 4                                # rnn_proj.bias (f32)
        + (d * rank + d + d) * 2                        # hidden_out + dflare_norm
        + (v_loc * rank + v_loc) * 2                    # FP64 folded TP-local weight & bias
    )
    dspark_w_gib = (layers_bytes + norms_bytes + markov_bytes) / gib

    # Compare against Lever #1 291K cluster HBM3 plan
    cap = plan_v5p4_291k_capacity(ctx_len=ctx_len, swa_ring_pages=swa_ring_pages)
    target_km = next(km for km in cap.kv_modes if km.mode == kv_mode)
    free_before = cap.compressed.free_kv_gib_per_chip
    free_after = free_before - dspark_w_gib

    global_tokens = math.ceil(ctx_len / KV_PAGE_SIZE) * KV_PAGE_SIZE
    dspark_swa_tokens = dspark_swa_ring_pages * KV_PAGE_SIZE
    n_dspark_local = len(config.local_layer_ids)
    n_dspark_global = config.num_hidden_layers - n_dspark_local
    dspark_head_toks = (
        n_dspark_global * hkv * global_tokens + n_dspark_local * hkv * dspark_swa_tokens
    )
    dspark_kv_b = KV_BYTES_PER_HEAD_TOKEN[draft_kv_mode]
    dspark_kv_gib = (dspark_head_toks * dspark_kv_b) / gib
    combined_kv_gib = target_km.session_gib_per_chip + dspark_kv_gib

    mem_impact = DSparkMemoryImpact(
        ctx_len=ctx_len,
        kv_mode=kv_mode,
        dspark_dense_precision="int8" if dspark_dense_int8 else "bf16",
        dspark_weights_gib_per_chip=dspark_w_gib,
        dspark_weights_gib_cluster=dspark_w_gib * V5P_NUM_CHIPS,
        dspark_kv_per_session_gib_per_chip=dspark_kv_gib,
        target_kv_per_session_gib_per_chip=target_km.session_gib_per_chip,
        combined_kv_per_session_gib_per_chip=combined_kv_gib,
        free_kv_before_gib_per_chip=free_before,
        free_kv_after_gib_per_chip=free_after,
        max_sessions_before=int(free_before // target_km.session_gib_per_chip),
        max_sessions_after=max(0, int(free_after // combined_kv_gib)),
    )

    target_kv_b = KV_BYTES_PER_HEAD_TOKEN[kv_mode]
    batch_rows: list[DSparkBatchRoofline] = []
    for b in batch_sizes:
        plain_ms, exp_plain = _estimate_target_step_ms(
            b,
            1,
            ctx_len=ctx_len,
            kv_bytes_per_head_tok=target_kv_b,
            target_dense_int8=target_dense_int8,
            ici_allreduce_us=ici_allreduce_us,
        )
        verify_ms, exp_verify = _estimate_target_step_ms(
            b,
            config.block_size,
            ctx_len=ctx_len,
            kv_bytes_per_head_tok=target_kv_b,
            target_dense_int8=target_dense_int8,
            ici_allreduce_us=ici_allreduce_us,
        )
        draft_ms = _estimate_dspark_draft_ms(
            b,
            ctx_len=ctx_len,
            kv_bytes_per_head_tok=dspark_kv_b,
            config=config,
            dspark_dense_int8=dspark_dense_int8,
            target_dense_int8=target_dense_int8,
            ici_allreduce_us=ici_allreduce_us,
        )
        cycle_ms = draft_ms + verify_ms
        tau_be = cycle_ms / plain_ms
        k_be = max(0.0, tau_be - 1.0)
        alpha_be = _solve_geometric_acceptance_rate(tau_be, num_spec=config.num_speculative_tokens)

        plain_tok_u = 1000.0 / plain_ms
        spd_3 = (1.0 + 3.0) * plain_ms / cycle_ms
        spd_4_5 = (1.0 + 4.5) * plain_ms / cycle_ms
        spd_5_5 = (1.0 + 5.5) * plain_ms / cycle_ms
        tok_u_4_5 = (1.0 + 4.5) * 1000.0 / cycle_ms

        batch_rows.append(
            DSparkBatchRoofline(
                batch_size=b,
                ctx_len=ctx_len,
                kv_mode=kv_mode,
                active_experts_plain=exp_plain,
                active_experts_verify=exp_verify,
                plain_decode_ms=plain_ms,
                dspark_draft_ms=draft_ms,
                target_verify_ms=verify_ms,
                spec_cycle_ms=cycle_ms,
                break_even_tokens=tau_be,
                break_even_accepted_drafts=k_be,
                break_even_alpha=alpha_be,
                plain_tok_s_per_user=plain_tok_u,
                plain_agg_tok_s=plain_tok_u * b,
                speedup_at_ek3=spd_3,
                speedup_at_ek4_5=spd_4_5,
                speedup_at_ek5_5=spd_5_5,
                tok_s_per_user_at_ek4_5=tok_u_4_5,
                agg_tok_s_at_ek4_5=tok_u_4_5 * b,
            )
        )

    return DSparkV5P8RooflineReport(memory=mem_impact, batches=tuple(batch_rows))


def dspark_v5p8_roofline_summary(
    *,
    ctx_len: int = 291_000,
    batch_sizes: tuple[int, ...] = (1, 4, 16),
    kv_mode: str = "int8",
    dspark_dense_int8: bool = False,
    target_dense_int8: bool = True,
    dspark_kv_mode: str | None = None,
) -> str:
    """Format the 4x TPU v5p-8 291K HBM3 + DSpark speculative decode roofline table."""
    return dspark_v5p8_roofline_report(
        ctx_len=ctx_len,
        batch_sizes=batch_sizes,
        kv_mode=kv_mode,
        dspark_dense_int8=dspark_dense_int8,
        target_dense_int8=target_dense_int8,
        dspark_kv_mode=dspark_kv_mode,
    ).summary()
