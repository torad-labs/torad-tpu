"""End-to-end Inkling 2 Small single-layer decode harness for 4-chip TPU v5p (TP=4 / EP=4).

Wires the exact Inkling 2 Small decoder layer architecture verified against both
upstream `vllm/models/inkling2/nvidia/{model,attention,moe,sconv}.py` and
`torad-llama.cpp/src/models/inkling2.cpp`:

  1. Block Attention Residual #1 + sublayer RMSNorm:
       - Layer 0 (`N_STACK == 0`): direct RMSNorm on `last`.
       - Local layers (`is_local=True`, 40/48): 1 query `(D,)` + 1 `attn_norm` -> shared `x_q=x_k=x_v`.
       - Global layers (`is_local=False`, 8/48): 3 queries `(3, D)` + 3 norms -> separate `x_q, x_k, x_v`.
  2. Attention projections (TP=4 sharded: 12 Q / 2 KV heads per chip):
       - Query side from `x_q`: `q_raw`, `r_raw`, `gate`, `sinks`.
       - KV side from `x_k, x_v`: `k_raw`, `v_raw` (+ dynamic sconv taps `dk`, `dv` on global layers).
  3. Fused Attention Prologue (`attn_prologue_decode_pallas`):
       - K/V short conv (`W=4`, static on local, dynamic on global) + 3-tap `conv_state` shift.
       - K L2-clip (`22.6274`), gamma-free V RMSNorm (`eps=1e-6`), scaled Q/R L2-clip (`22.6274` / `8.0`)
         + global log-scaling `tau = 1 + 0.1 * log(max((pos + 1) / 128000, 1.0))`.
  4. Paged KV cache scatter at `(block_tables[b, pos // 128], :, pos % 128, :)`.
  5. Relative-bias Paged Attention + Gated LSE Sink:
       - Local layers: `rel_paged_near_decode_pallas(..., apply_sink=True)`.
       - Global layers: `rel_paged_near_decode_pallas(..., apply_sink=False)` + pluggable
         `far_attn_fn` (defaulting to `far_paged_decode_attention_ref`) +
         `merge_near_far_lse_with_gate_sink`.
  6. Row-parallel O-projection + TP all-reduce (`collective_fn`).
  7. Static `attn_sconv` (`layer_sconv_decode_pallas`, `W=4, D=4608, (W+1)^-0.5`):
       - On block-start layers (`layer_idx % 6 == 0`): commit incoming `last` onto `stack`
         (`stack` grows by 1) and start a fresh partial block `mid_last = attn_conv`.
       - Otherwise: fuse residual add `mid_last = last + attn_conv` inside `layer_sconv`.
  8. Block Attention Residual #2 (`block_attn_res_pallas`) + `mlp_norm` -> `x_mlp`.
  9. MoE Router (FP32 logits, bias-assisted sigmoid top-8 selection, unbiased `log_sigmoid`
     softmax renormalization * `route_scale = 8.0`) -> local EP=4 slot dispatch ->
     3-bit Gate+Up+SiTU (`moe_3bit_gate_up_situ_pallas`) ->
     4-bit Down+RouterScale (`moe_4bit_down_pallas`) -> slot sum + EP all-reduce (`collective_fn`).
 10. Static `mlp_sconv` (`layer_sconv_decode_pallas`) with fused residual add of `mid_last` -> `new_last`.

Both `inkling2_decode_layer_ref` and `inkling2_decode_layer_pallas` accept an optional
`collective_fn` hook (default identity for $0 single-device checks; pass
`lambda x: jax.lax.psum(x, "tp")` inside 4-chip `shard_map` on Cloud TPU `v5p-8`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from harness.roofline import RooflineResult, roofline_report
from models.inkling2_small.kernels.attn_prologue import attn_prologue_decode_pallas
from models.inkling2_small.kernels.block_attn_res import block_attn_res_pallas
from models.inkling2_small.kernels.far_and_prefill_attention import (
    far_paged_decode_pallas,
)
from models.inkling2_small.kernels.layer_sconv import layer_sconv_decode_pallas
from models.inkling2_small.kernels.moe_3bit_gate_up_situ import (
    moe_3bit_gate_up_situ_pallas,
)
from models.inkling2_small.kernels.moe_4bit_down import moe_4bit_down_pallas
from models.inkling2_small.kernels.rel_paged_attention import (
    rel_paged_near_decode_pallas,
)
from models.inkling2_small.ref.attn_prologue import attn_prologue_decode_ref
from models.inkling2_small.ref.block_attn_res import block_attn_res_ref
from models.inkling2_small.ref.layer_sconv import layer_sconv_decode_ref
from models.inkling2_small.ref.moe_3bit_gate_up_situ import (
    K_SUPER_TILE,
    Packed3BitWeights,
    moe_3bit_gate_up_situ_ref,
    quantize_pack_3bit_tpu,
)
from models.inkling2_small.ref.moe_4bit_down import (
    K_TILE,
    Packed4BitWeights,
    moe_4bit_down_ref,
    quantize_pack_4bit_tpu,
)
from models.inkling2_small.ref.rel_paged_attention import (
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
    far_paged_decode_attention_ref,
    merge_near_far_lse_with_gate_sink,
    prepare_rel_proj_rev_padded,
    rel_paged_decode_attention_ref,
)
from models.inkling2_small.spec import (
    D_REL,
    EXPERTS_PER_CHIP,
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    N_LAYERS_PER_ATTN_RES_BLOCK,
    N_ROUTED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    NUM_LAYERS,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
    RMS_NORM_EPS,
    ROUTE_SCALE,
    SCONV_KERNEL_SIZE,
    V5P_HBM_GB_S_PER_CHIP,
    V5P_NUM_CHIPS,
    plan_v5p4_memory,
)


# ---------------------------------------------------------------------------
# PyTree containers for single-chip (TP=4 / EP=4) layer weights & decode state
# ---------------------------------------------------------------------------
class Inkling2LayerWeights(NamedTuple):
    """Per-chip (TP=4 / EP=4 shard) weights for one Inkling 2 Small decoder layer.

    Notes on conventions:
      - `attn_res_q` and `mlp_res_q` are pre-scaled by `D**-0.5` at load time,
        matching upstream `Inkling2AttnRes._load_query` and `ref/block_attn_res.py`.
      - `attn_res_q` has shape `(1, D)` on local layers (`None` allowed on layer 0)
        and `(3, D)` on global layers (separate Q, K, V mixes).
      - `attn_norm_w` has shape `(1, D)` on local layers and `(3, D)` on global layers.
      - `w_dk`, `w_dv` are `None` on local layers (static K/V sconv) and
        `(D, H_kv * W)` bf16 on global layers (dynamic K/V sconv).
    """

    # Block AttnRes #1 & Attention input RMSNorm(s)
    attn_res_q: jax.Array | None
    attn_norm_w: jax.Array               # (1, D) local or (3, D) global, bf16

    # Attention linear projections (TP-sharded)
    w_q: jax.Array                       # (D, H_q * HEAD_DIM) bf16
    w_r: jax.Array                       # (D, H_q * D_REL) bf16
    w_gate: jax.Array                    # (D, H_q * HEAD_DIM) bf16
    w_sink: jax.Array                    # (D, H_q) bf16
    w_k: jax.Array                       # (D, H_kv * HEAD_DIM) bf16
    w_v: jax.Array                       # (D, H_kv * HEAD_DIM) bf16
    w_dk: jax.Array | None               # Global only: (D, H_kv * W) bf16
    w_dv: jax.Array | None               # Global only: (D, H_kv * W) bf16

    # Attention prologue weights
    wk_sconv: jax.Array                  # (W, H_kv, HEAD_DIM) bf16
    wv_sconv: jax.Array                  # (W, H_kv, HEAD_DIM) bf16
    q_scale: jax.Array                   # (H_q, HEAD_DIM) bf16
    r_scale: jax.Array                   # (H_q, D_REL) bf16

    # Relative position bias table (both raw for ref and reversed+padded for Pallas)
    rel_logits_proj: jax.Array | None    # (D_REL, 1024) bf16
    rel_proj_rev_pad: jax.Array | None   # (D_REL, 1152) bf16

    # Output projection (row-parallel) + post-attention static short conv
    w_o: jax.Array                       # (H_q * HEAD_DIM, D) bf16
    attn_sconv_w: jax.Array              # (W, D) bf16

    # Block AttnRes #2 & MLP input RMSNorm
    mlp_res_q: jax.Array                 # (D,) bf16/f32
    mlp_norm_w: jax.Array                # (D,) bf16

    # MoE router (replicated across EP=4)
    router_w: jax.Array                  # (D, E_total) bf16
    router_bias: jax.Array               # (E_total,) float32

    # MoE routed experts (EP=4 sharded: E_local experts on this chip)
    gate_3bit: Packed3BitWeights         # 3.50 bpw (E_local, D//512, 32/16/16, I)
    up_3bit: Packed3BitWeights           # 3.50 bpw (E_local, D//512, 32/16/16, I)
    down_4bit: Packed4BitWeights         # 5.00 bpw (E_local, I//256, 32/16, D)

    # Post-MLP static short conv
    mlp_sconv_w: jax.Array               # (W, D) bf16


class Inkling2LayerState(NamedTuple):
    """Per-layer decode state on one TPU chip."""

    k_cache: jax.Array                   # (num_pages, H_kv, 128, 128) bf16
    v_cache: jax.Array                   # (num_pages, H_kv, 128, 128) bf16
    conv_state_k: jax.Array              # (W - 1, B, H_kv, 128) bf16
    conv_state_v: jax.Array              # (W - 1, B, H_kv, 128) bf16
    attn_sconv_state: jax.Array          # (W - 1, B, D) bf16
    mlp_sconv_state: jax.Array           # (W - 1, B, D) bf16
    block_tables: jax.Array              # (B, max_pages) int32
    seq_lens: jax.Array                  # (B,) int32 (total valid tokens incl. current decode token)


# ---------------------------------------------------------------------------
# Shared exact building blocks (used identically by ref and Pallas paths)
# ---------------------------------------------------------------------------
def _linear_bf16(x: jax.Array, w: jax.Array) -> jax.Array:
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def _linear_f32(x: jax.Array, w: jax.Array) -> jax.Array:
    return jnp.dot(x, w, preferred_element_type=jnp.float32)


def _rms_norm(x: jax.Array, norm_w: jax.Array, eps: float = RMS_NORM_EPS) -> jax.Array:
    xf = x.astype(jnp.float32)
    rstd = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps))
    return (xf * rstd * norm_w.astype(jnp.float32)[None, :]).astype(jnp.bfloat16)


def scatter_kv_pages(
    k_cache: jax.Array,          # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) bf16
    v_cache: jax.Array,          # (num_pages, H_kv, PAGE_SIZE, HEAD_DIM) bf16
    k_new: jax.Array,            # (B, H_kv, HEAD_DIM) bf16
    v_new: jax.Array,            # (B, H_kv, HEAD_DIM) bf16
    block_tables: jax.Array,     # (B, max_pages) int32
    positions: jax.Array,        # (B,) int32
) -> tuple[jax.Array, jax.Array]:
    """Scatter newly computed decode K/V vectors into head-major paged KV caches."""
    b_sz, h_kv, _ = k_new.shape
    page_size = k_cache.shape[2]
    logical_pages = positions // page_size
    page_offsets = positions % page_size
    batch_idx = jnp.arange(b_sz, dtype=jnp.int32)
    phys_pages = block_tables[batch_idx, logical_pages]  # (B,) int32
    head_idx = jnp.arange(h_kv, dtype=jnp.int32)

    new_k_cache = k_cache.at[
        phys_pages[:, None], head_idx[None, :], page_offsets[:, None], :
    ].set(k_new.astype(k_cache.dtype))
    new_v_cache = v_cache.at[
        phys_pages[:, None], head_idx[None, :], page_offsets[:, None], :
    ].set(v_new.astype(v_cache.dtype))
    return new_k_cache, new_v_cache


def inkling2_moe_route(
    x_mlp: jax.Array,            # (B, D) bf16
    router_w: jax.Array,         # (D, E_total) bf16
    router_bias: jax.Array,      # (E_total,) f32
    *,
    top_k: int = NUM_EXPERTS_PER_TOK,
    route_scale: float = ROUTE_SCALE,
) -> tuple[jax.Array, jax.Array]:
    """Exact Inkling 2 MoE router: bias-assisted sigmoid top-k + unbiased log-sigmoid renorm.

    Matches upstream `vllm/models/inkling2/nvidia/ops/moe.py` (`_selection_keys`,
    `_log_sigmoid`, `_routing_weights`) and `torad-llama.cpp/src/models/inkling2.cpp`:
      1. `logits = x @ router_w` in FP32.
      2. Select `top_k` experts by `sigmoid(logits) + router_bias`.
      3. Renormalize UNBIASED `sigmoid(selected_logits)` in log-space via
         `softmax(log_sigmoid(selected_logits)) * route_scale` (prevents 0/0 underflow).
    """
    logits = _linear_f32(x_mlp, router_w)  # (B, E_total) f32
    selection_scores = jax.nn.sigmoid(logits) + router_bias.astype(jnp.float32)[None, :]
    _, top_ids = jax.lax.top_k(selection_scores, k=top_k)            # (B, top_k) int32
    selected_logits = jnp.take_along_axis(logits, top_ids, axis=-1)  # (B, top_k) f32
    log_probs = jax.nn.log_sigmoid(selected_logits)
    top_weights = jax.nn.softmax(log_probs, axis=-1) * jnp.float32(route_scale)
    return top_ids.astype(jnp.int32), top_weights.astype(jnp.float32)


def pack_local_moe_slots(
    x_mlp: jax.Array,            # (B, D) bf16
    top_ids: jax.Array,          # (B, top_k) int32 (global expert IDs)
    top_weights: jax.Array,      # (B, top_k) f32
    *,
    e_local: int,
    ep_rank: int | jax.Array,
    num_slots: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pack this EP shard's active experts into static `(num_slots, M, D)` TPU tiles.

    Each slot `s` runs one local expert `active_expert_ids[s]` over token rows `0..M-1`
    (`M = ceil(B / 16) * 16`, exact bf16 TPU tile alignment). Non-routed `(s, b)` pairs
    and padding rows `b >= B` receive zeroed activations and `router_weight = 0.0`, so
    the combine step is a direct FP32 sum across `axis=0` with zero scatter-add overhead.
    """
    b_sz, d = x_mlp.shape
    slot_m = max(16, ((b_sz + 15) // 16) * 16)
    pad_b = slot_m - b_sz

    ep_start = jnp.asarray(ep_rank, dtype=jnp.int32) * jnp.int32(e_local)
    in_local = (top_ids >= ep_start) & (top_ids < ep_start + jnp.int32(e_local))
    local_ids = jnp.where(in_local, top_ids - ep_start, jnp.int32(-1))  # (B, top_k)

    # (E_local, B) weight matrix: entry [e, b] = routing weight if token b picked local expert e
    e_range = jnp.arange(e_local, dtype=jnp.int32)[:, None, None]  # (E_local, 1, 1)
    match = local_ids[None, :, :] == e_range                       # (E_local, B, top_k)
    expert_token_w = jnp.sum(
        jnp.where(match, top_weights[None, :, :], jnp.float32(0.0)),
        axis=-1,
    )  # (E_local, B) f32
    expert_active = jnp.any(match, axis=(1, 2))  # (E_local,) bool

    # Rank active experts strictly ahead of inactive experts; inactive experts get weight 0.
    expert_score = jnp.sum(expert_token_w, axis=-1) + jnp.where(
        expert_active, jnp.float32(1e-6), jnp.float32(0.0)
    )
    slot_scores, active_expert_ids = jax.lax.top_k(expert_score, k=num_slots)
    slot_valid = slot_scores > jnp.float32(0.0)

    slot_weights_b = jnp.where(
        slot_valid[:, None],
        expert_token_w[active_expert_ids],
        jnp.float32(0.0),
    )  # (num_slots, B) f32

    if pad_b > 0:
        x_padded = jnp.pad(x_mlp.astype(jnp.bfloat16), ((0, pad_b), (0, 0)))
        slot_weights = jnp.pad(slot_weights_b, ((0, 0), (0, pad_b)))
    else:
        x_padded = x_mlp.astype(jnp.bfloat16)
        slot_weights = slot_weights_b

    routed_mask = (slot_weights > jnp.float32(0.0))[:, :, None]  # (num_slots, slot_m, 1)
    slot_x = jnp.where(routed_mask, x_padded[None, :, :], jnp.bfloat16(0.0))
    return slot_x, active_expert_ids.astype(jnp.int32), slot_weights.astype(jnp.float32)


def _run_decoder_layer(
    stack: jax.Array,
    last: jax.Array,
    weights: Inkling2LayerWeights,
    state: Inkling2LayerState,
    *,
    layer_idx: int,
    is_local: bool | None,
    ep_rank: int | jax.Array,
    top_k: int,
    route_scale: float,
    moe_num_slots: int | None,
    collective_fn: Callable[[jax.Array], jax.Array] | None,
    use_pallas: bool,
    far_attn_fn: Callable[..., tuple[jax.Array, jax.Array]],
    eps: float = RMS_NORM_EPS,
) -> tuple[jax.Array, jax.Array, Inkling2LayerState]:
    if is_local is None:
        is_local = layer_idx not in GLOBAL_LAYER_IDS
    is_block_start = (layer_idx % N_LAYERS_PER_ATTN_RES_BLOCK) == 0
    collective = (lambda t: t) if collective_fn is None else collective_fn

    b_sz, d = last.shape
    h_q = weights.q_scale.shape[0]
    head_dim = weights.q_scale.shape[1]
    d_rel = weights.r_scale.shape[1]
    sconv_w, h_kv, _ = weights.wk_sconv.shape
    e_local = weights.gate_3bit.scales.shape[0]
    inter_size = weights.gate_3bit.scales.shape[-1]

    attn_res_fn = block_attn_res_pallas if use_pallas else block_attn_res_ref
    prologue_fn = attn_prologue_decode_pallas if use_pallas else attn_prologue_decode_ref
    sconv_fn = layer_sconv_decode_pallas if use_pallas else layer_sconv_decode_ref

    # ------------------------------------------------------------------
    # 1. Block AttnRes #1 + Attention Input RMSNorm(s)
    # ------------------------------------------------------------------
    n_stack = stack.shape[0]
    if n_stack == 0:
        if is_local:
            x_q = _rms_norm(last, weights.attn_norm_w[0], eps=eps)
            x_k = x_v = x_q
        else:
            x_q = _rms_norm(last, weights.attn_norm_w[0], eps=eps)
            x_k = _rms_norm(last, weights.attn_norm_w[1], eps=eps)
            x_v = _rms_norm(last, weights.attn_norm_w[2], eps=eps)
    else:
        if weights.attn_res_q is None:
            raise ValueError("weights.attn_res_q must be provided when stack.shape[0] > 0")
        if is_local:
            x_q = attn_res_fn(
                stack,
                last,
                weights.attn_res_q[0],
                norm_w=weights.attn_norm_w[0],
                eps=eps,
                norm_eps=eps,
            )
            x_k = x_v = x_q
        else:
            x_q = attn_res_fn(
                stack, last, weights.attn_res_q[0], norm_w=weights.attn_norm_w[0], eps=eps, norm_eps=eps
            )
            x_k = attn_res_fn(
                stack, last, weights.attn_res_q[1], norm_w=weights.attn_norm_w[1], eps=eps, norm_eps=eps
            )
            x_v = attn_res_fn(
                stack, last, weights.attn_res_q[2], norm_w=weights.attn_norm_w[2], eps=eps, norm_eps=eps
            )

    # ------------------------------------------------------------------
    # 2. Attention Projections (Q, R, Gate, Sinks, K, V, and global Dyn K/V)
    # ------------------------------------------------------------------
    q_raw = _linear_bf16(x_q, weights.w_q).reshape(b_sz, h_q, head_dim)
    r_raw = _linear_bf16(x_q, weights.w_r).reshape(b_sz, h_q, d_rel)
    gate = _linear_bf16(x_q, weights.w_gate).reshape(b_sz, h_q, head_dim)
    sinks = _linear_f32(x_q, weights.w_sink)  # (B, H_q) f32

    k_raw = _linear_bf16(x_k, weights.w_k).reshape(b_sz, h_kv, head_dim)
    v_raw = _linear_bf16(x_v, weights.w_v).reshape(b_sz, h_kv, head_dim)
    if not is_local:
        if weights.w_dk is None or weights.w_dv is None:
            raise ValueError("Global layer requires weights.w_dk and weights.w_dv")
        dk = _linear_bf16(x_k, weights.w_dk).reshape(b_sz, h_kv, sconv_w)
        dv = _linear_bf16(x_v, weights.w_dv).reshape(b_sz, h_kv, sconv_w)
    else:
        dk = None
        dv = None

    # ------------------------------------------------------------------
    # 3. Fused Attention Prologue (K/V sconv + K/Q/R clip + V norm + tau)
    # ------------------------------------------------------------------
    positions = state.seq_lens.astype(jnp.int32) - jnp.int32(1)
    q_out, r_out, k_out, v_out, new_csk, new_csv = prologue_fn(
        q_raw,
        r_raw,
        k_raw,
        v_raw,
        state.conv_state_k,
        state.conv_state_v,
        weights.wk_sconv,
        weights.wv_sconv,
        dk,
        dv,
        weights.q_scale,
        weights.r_scale,
        positions,
        has_tau=not is_local,
        eps=eps,
    )

    # ------------------------------------------------------------------
    # 4. Paged KV Cache Scatter
    # ------------------------------------------------------------------
    new_k_cache, new_v_cache = scatter_kv_pages(
        state.k_cache,
        state.v_cache,
        k_out,
        v_out,
        state.block_tables,
        positions,
    )

    # ------------------------------------------------------------------
    # 5. Relative-Bias Paged Attention + Gated LSE Sink
    # ------------------------------------------------------------------
    if use_pallas:
        if weights.rel_proj_rev_pad is None:
            raise ValueError("Pallas path requires precomputed weights.rel_proj_rev_pad")
        if is_local:
            attn_heads = rel_paged_near_decode_pallas(
                q_out,
                r_out,
                weights.rel_proj_rev_pad,
                new_k_cache,
                new_v_cache,
                state.block_tables,
                state.seq_lens,
                gate,
                sinks,
                apply_sink=True,
            )
        else:
            out_near, lse_near = rel_paged_near_decode_pallas(
                q_out,
                r_out,
                weights.rel_proj_rev_pad,
                new_k_cache,
                new_v_cache,
                state.block_tables,
                state.seq_lens,
                gate,
                sinks,
                apply_sink=False,
            )
            if far_attn_fn is far_paged_decode_pallas:
                attn_heads = far_paged_decode_pallas(
                    q_out,
                    new_k_cache,
                    new_v_cache,
                    state.block_tables,
                    state.seq_lens,
                    out_near=out_near,
                    lse_near=lse_near,
                    gate=gate,
                    sinks=sinks,
                )
            else:
                out_far, lse_far = far_attn_fn(
                    q_out,
                    new_k_cache,
                    new_v_cache,
                    state.block_tables,
                    state.seq_lens,
                )
                attn_heads = merge_near_far_lse_with_gate_sink(
                    out_near, lse_near, out_far, lse_far, gate, sinks
                )
    else:
        if weights.rel_logits_proj is None:
            raise ValueError("Ref path requires weights.rel_logits_proj")
        attn_heads = rel_paged_decode_attention_ref(
            q_out,
            r_out,
            weights.rel_logits_proj,
            new_k_cache,
            new_v_cache,
            state.block_tables,
            state.seq_lens,
            gate,
            sinks,
            is_local=is_local,
            apply_sink=True,
        )

    # ------------------------------------------------------------------
    # 6. O-Projection + TP AllReduce
    # ------------------------------------------------------------------
    attn_partial = _linear_bf16(attn_heads.reshape(b_sz, h_q * head_dim), weights.w_o)
    attn_reduced = collective(attn_partial)

    # ------------------------------------------------------------------
    # 7. Static attn_sconv + Residual Add / 6-Layer Block Commit
    # ------------------------------------------------------------------
    if is_block_start:
        # First layer of each 6-layer block commits incoming `last` onto `stack`
        # and starts a fresh partial block from `attn_conv`.
        new_stack = jnp.concatenate([stack, last.astype(jnp.bfloat16)[None, :, :]], axis=0)
        mid_last, new_attn_sconv_state = sconv_fn(
            attn_reduced,
            state.attn_sconv_state,
            weights.attn_sconv_w,
            positions,
            residual=None,
        )
    else:
        new_stack = stack
        mid_last, new_attn_sconv_state = sconv_fn(
            attn_reduced,
            state.attn_sconv_state,
            weights.attn_sconv_w,
            positions,
            residual=last,
        )

    # ------------------------------------------------------------------
    # 8. Block AttnRes #2 + MLP Input RMSNorm
    # ------------------------------------------------------------------
    x_mlp = attn_res_fn(
        new_stack,
        mid_last,
        weights.mlp_res_q,
        norm_w=weights.mlp_norm_w,
        eps=eps,
        norm_eps=eps,
    )

    # ------------------------------------------------------------------
    # 9. MoE Router -> 3-bit Gate+Up+SiTU -> 4-bit Down+RouterScale -> EP AllReduce
    # ------------------------------------------------------------------
    top_ids, top_weights = inkling2_moe_route(
        x_mlp,
        weights.router_w,
        weights.router_bias,
        top_k=top_k,
        route_scale=route_scale,
    )
    num_slots = min(e_local, b_sz * top_k) if moe_num_slots is None else moe_num_slots
    slot_x, active_expert_ids, slot_weights = pack_local_moe_slots(
        x_mlp,
        top_ids,
        top_weights,
        e_local=e_local,
        ep_rank=ep_rank,
        num_slots=num_slots,
    )

    if use_pallas:
        bn_gate_up = 256 if (inter_size % 256 == 0) else 128
        bn_down = 256 if (d % 256 == 0) else 128
        h_slots = moe_3bit_gate_up_situ_pallas(
            slot_x,
            weights.gate_3bit.lo2,
            weights.gate_3bit.hi1,
            weights.gate_3bit.scales,
            weights.up_3bit.lo2,
            weights.up_3bit.hi1,
            weights.up_3bit.scales,
            active_expert_ids,
            bn=bn_gate_up,
        )
        y_slots = moe_4bit_down_pallas(
            h_slots,
            weights.down_4bit.q4,
            weights.down_4bit.scales,
            active_expert_ids,
            slot_weights,
            bn=bn_down,
        )
    else:
        h_slots = moe_3bit_gate_up_situ_ref(
            slot_x,
            weights.gate_3bit.lo2,
            weights.gate_3bit.hi1,
            weights.gate_3bit.scales,
            weights.up_3bit.lo2,
            weights.up_3bit.hi1,
            weights.up_3bit.scales,
            active_expert_ids,
        )
        y_slots = moe_4bit_down_ref(
            h_slots,
            weights.down_4bit.q4,
            weights.down_4bit.scales,
            active_expert_ids,
            slot_weights,
        )

    moe_partial = jnp.sum(y_slots[:, :b_sz, :].astype(jnp.float32), axis=0).astype(jnp.bfloat16)
    moe_reduced = collective(moe_partial)

    # ------------------------------------------------------------------
    # 10. Static mlp_sconv + Fused Residual Add into `last`
    # ------------------------------------------------------------------
    new_last, new_mlp_sconv_state = sconv_fn(
        moe_reduced,
        state.mlp_sconv_state,
        weights.mlp_sconv_w,
        positions,
        residual=mid_last,
    )

    new_state = Inkling2LayerState(
        k_cache=new_k_cache,
        v_cache=new_v_cache,
        conv_state_k=new_csk,
        conv_state_v=new_csv,
        attn_sconv_state=new_attn_sconv_state,
        mlp_sconv_state=new_mlp_sconv_state,
        block_tables=state.block_tables,
        seq_lens=state.seq_lens,
    )
    return new_stack, new_last, new_state


def inkling2_decode_layer_ref(
    stack: jax.Array,
    last: jax.Array,
    weights: Inkling2LayerWeights,
    state: Inkling2LayerState,
    *,
    layer_idx: int = 1,
    is_local: bool | None = None,
    ep_rank: int | jax.Array = 0,
    top_k: int = NUM_EXPERTS_PER_TOK,
    route_scale: float = ROUTE_SCALE,
    moe_num_slots: int | None = None,
    collective_fn: Callable[[jax.Array], jax.Array] | None = None,
    eps: float = RMS_NORM_EPS,
) -> tuple[jax.Array, jax.Array, Inkling2LayerState]:
    """Pure-JAX reference for one full Inkling 2 Small decode layer (TP=4 / EP=4 shard)."""
    return _run_decoder_layer(
        stack,
        last,
        weights,
        state,
        layer_idx=layer_idx,
        is_local=is_local,
        ep_rank=ep_rank,
        top_k=top_k,
        route_scale=route_scale,
        moe_num_slots=moe_num_slots,
        collective_fn=collective_fn,
        use_pallas=False,
        far_attn_fn=far_paged_decode_attention_ref,
        eps=eps,
    )


def inkling2_decode_layer_pallas(
    stack: jax.Array,
    last: jax.Array,
    weights: Inkling2LayerWeights,
    state: Inkling2LayerState,
    *,
    layer_idx: int = 1,
    is_local: bool | None = None,
    ep_rank: int | jax.Array = 0,
    top_k: int = NUM_EXPERTS_PER_TOK,
    route_scale: float = ROUTE_SCALE,
    moe_num_slots: int | None = None,
    collective_fn: Callable[[jax.Array], jax.Array] | None = None,
    far_attn_fn: Callable[..., jax.Array | tuple[jax.Array, jax.Array]] = far_paged_decode_pallas,
    eps: float = RMS_NORM_EPS,
) -> tuple[jax.Array, jax.Array, Inkling2LayerState]:
    """Full Pallas TPU v5p decode layer wiring all custom Inkling 2 Small kernels.

    For global layers (`is_local=False`), `far_attn_fn` defaults to
    `far_paged_decode_pallas` (with fused near+far LSE merge and gate sink in VMEM).
    """
    return _run_decoder_layer(
        stack,
        last,
        weights,
        state,
        layer_idx=layer_idx,
        is_local=is_local,
        ep_rank=ep_rank,
        top_k=top_k,
        route_scale=route_scale,
        moe_num_slots=moe_num_slots,
        collective_fn=collective_fn,
        use_pallas=True,
        far_attn_fn=far_attn_fn,
        eps=eps,
    )


# ---------------------------------------------------------------------------
# Concrete & abstract fixture builders (for tests, AOT, and TPU benchmarking)
# ---------------------------------------------------------------------------
def make_random_layer_weights(
    *,
    hidden_size: int = HIDDEN_SIZE,
    intermediate_size: int = INTERMEDIATE_SIZE,
    h_q: int = Q_HEADS_PER_CHIP,
    h_kv: int = KV_HEADS_PER_CHIP,
    e_total: int = N_ROUTED_EXPERTS,
    e_local: int = EXPERTS_PER_CHIP,
    is_local: bool = True,
    seed: int = 0,
) -> Inkling2LayerWeights:
    """Create concrete random weights for one Inkling 2 Small TP/EP shard."""
    rng = np.random.default_rng(seed)
    n_attn_in = 1 if is_local else 3
    q_scale_inv = hidden_size ** -0.5

    def _bf16(shape, std=0.05):
        return jnp.asarray(rng.normal(0.0, std, size=shape), dtype=jnp.bfloat16)

    rel_proj = _bf16((D_REL, REL_EXTENT), std=0.15)
    rel_proj_rev_pad = prepare_rel_proj_rev_padded(rel_proj)

    gate_3bit = quantize_pack_3bit_tpu(
        rng.normal(0.0, 0.04, size=(e_local, hidden_size, intermediate_size))
    )
    up_3bit = quantize_pack_3bit_tpu(
        rng.normal(0.0, 0.04, size=(e_local, hidden_size, intermediate_size))
    )
    down_4bit = quantize_pack_4bit_tpu(
        rng.normal(0.0, 0.04, size=(e_local, intermediate_size, hidden_size))
    )

    return Inkling2LayerWeights(
        attn_res_q=jnp.asarray(
            rng.normal(0.0, 0.2 * q_scale_inv, size=(n_attn_in, hidden_size)),
            dtype=jnp.bfloat16,
        ),
        attn_norm_w=jnp.asarray(
            1.0 + 0.1 * rng.normal(size=(n_attn_in, hidden_size)), dtype=jnp.bfloat16
        ),
        w_q=_bf16((hidden_size, h_q * HEAD_DIM)),
        w_r=_bf16((hidden_size, h_q * D_REL)),
        w_gate=_bf16((hidden_size, h_q * HEAD_DIM)),
        w_sink=_bf16((hidden_size, h_q), std=0.1),
        w_k=_bf16((hidden_size, h_kv * HEAD_DIM)),
        w_v=_bf16((hidden_size, h_kv * HEAD_DIM)),
        w_dk=None if is_local else _bf16((hidden_size, h_kv * SCONV_KERNEL_SIZE), std=0.05),
        w_dv=None if is_local else _bf16((hidden_size, h_kv * SCONV_KERNEL_SIZE), std=0.05),
        wk_sconv=_bf16((SCONV_KERNEL_SIZE, h_kv, HEAD_DIM), std=0.2),
        wv_sconv=_bf16((SCONV_KERNEL_SIZE, h_kv, HEAD_DIM), std=0.2),
        q_scale=jnp.asarray(1.0 + 0.1 * rng.normal(size=(h_q, HEAD_DIM)), dtype=jnp.bfloat16),
        r_scale=jnp.asarray(1.0 + 0.1 * rng.normal(size=(h_q, D_REL)), dtype=jnp.bfloat16),
        rel_logits_proj=rel_proj,
        rel_proj_rev_pad=rel_proj_rev_pad,
        w_o=_bf16((h_q * HEAD_DIM, hidden_size)),
        attn_sconv_w=_bf16((SCONV_KERNEL_SIZE, hidden_size), std=0.2),
        mlp_res_q=jnp.asarray(
            rng.normal(0.0, 0.2 * q_scale_inv, size=(hidden_size,)), dtype=jnp.bfloat16
        ),
        mlp_norm_w=jnp.asarray(
            1.0 + 0.1 * rng.normal(size=(hidden_size,)), dtype=jnp.bfloat16
        ),
        router_w=_bf16((hidden_size, e_total), std=0.25),
        router_bias=jnp.asarray(rng.normal(0.0, 0.4, size=(e_total,)), dtype=jnp.float32),
        gate_3bit=gate_3bit,
        up_3bit=up_3bit,
        down_4bit=down_4bit,
        mlp_sconv_w=_bf16((SCONV_KERNEL_SIZE, hidden_size), std=0.2),
    )


def make_abstract_layer_weights(
    *,
    hidden_size: int = HIDDEN_SIZE,
    intermediate_size: int = INTERMEDIATE_SIZE,
    h_q: int = Q_HEADS_PER_CHIP,
    h_kv: int = KV_HEADS_PER_CHIP,
    e_total: int = N_ROUTED_EXPERTS,
    e_local: int = EXPERTS_PER_CHIP,
    is_local: bool = True,
) -> Inkling2LayerWeights:
    """Create ShapeDtypeStruct abstract weights for $0 TPU v5p AOT compilation."""
    n_attn_in = 1 if is_local else 3
    num_kp_gu = hidden_size // K_SUPER_TILE
    num_kp_dn = intermediate_size // K_TILE
    s = jax.ShapeDtypeStruct

    return Inkling2LayerWeights(
        attn_res_q=s((n_attn_in, hidden_size), jnp.bfloat16),
        attn_norm_w=s((n_attn_in, hidden_size), jnp.bfloat16),
        w_q=s((hidden_size, h_q * HEAD_DIM), jnp.bfloat16),
        w_r=s((hidden_size, h_q * D_REL), jnp.bfloat16),
        w_gate=s((hidden_size, h_q * HEAD_DIM), jnp.bfloat16),
        w_sink=s((hidden_size, h_q), jnp.bfloat16),
        w_k=s((hidden_size, h_kv * HEAD_DIM), jnp.bfloat16),
        w_v=s((hidden_size, h_kv * HEAD_DIM), jnp.bfloat16),
        w_dk=None if is_local else s((hidden_size, h_kv * SCONV_KERNEL_SIZE), jnp.bfloat16),
        w_dv=None if is_local else s((hidden_size, h_kv * SCONV_KERNEL_SIZE), jnp.bfloat16),
        wk_sconv=s((SCONV_KERNEL_SIZE, h_kv, HEAD_DIM), jnp.bfloat16),
        wv_sconv=s((SCONV_KERNEL_SIZE, h_kv, HEAD_DIM), jnp.bfloat16),
        q_scale=s((h_q, HEAD_DIM), jnp.bfloat16),
        r_scale=s((h_q, D_REL), jnp.bfloat16),
        rel_logits_proj=None,
        rel_proj_rev_pad=s((D_REL, REL_PROJ_ALIGNED_COLS), jnp.bfloat16),
        w_o=s((h_q * HEAD_DIM, hidden_size), jnp.bfloat16),
        attn_sconv_w=s((SCONV_KERNEL_SIZE, hidden_size), jnp.bfloat16),
        mlp_res_q=s((hidden_size,), jnp.bfloat16),
        mlp_norm_w=s((hidden_size,), jnp.bfloat16),
        router_w=s((hidden_size, e_total), jnp.bfloat16),
        router_bias=s((e_total,), jnp.float32),
        gate_3bit=Packed3BitWeights(
            lo2=s((e_local, num_kp_gu, 32, intermediate_size), jnp.uint32),
            hi1=s((e_local, num_kp_gu, 16, intermediate_size), jnp.uint32),
            scales=s((e_local, num_kp_gu, 16, intermediate_size), jnp.bfloat16),
        ),
        up_3bit=Packed3BitWeights(
            lo2=s((e_local, num_kp_gu, 32, intermediate_size), jnp.uint32),
            hi1=s((e_local, num_kp_gu, 16, intermediate_size), jnp.uint32),
            scales=s((e_local, num_kp_gu, 16, intermediate_size), jnp.bfloat16),
        ),
        down_4bit=Packed4BitWeights(
            q4=s((e_local, num_kp_dn, 32, hidden_size), jnp.uint32),
            scales=s((e_local, num_kp_dn, 16, hidden_size), jnp.bfloat16),
        ),
        mlp_sconv_w=s((SCONV_KERNEL_SIZE, hidden_size), jnp.bfloat16),
    )


def make_random_layer_state(
    seq_lens_list: list[int],
    *,
    hidden_size: int = HIDDEN_SIZE,
    h_kv: int = KV_HEADS_PER_CHIP,
    max_pages: int | None = None,
    seed: int = 1,
) -> Inkling2LayerState:
    """Create concrete decode layer state with shuffled non-contiguous paged KV tables."""
    rng = np.random.default_rng(seed)
    b_sz = len(seq_lens_list)
    min_pages = max(1, (max(seq_lens_list) + PAGE_SIZE - 1) // PAGE_SIZE)
    max_pages = min_pages if max_pages is None else max(max_pages, min_pages)
    num_pages = b_sz * max_pages

    return Inkling2LayerState(
        k_cache=jnp.asarray(
            rng.normal(0.0, 0.4, size=(num_pages, h_kv, PAGE_SIZE, HEAD_DIM)),
            dtype=jnp.bfloat16,
        ),
        v_cache=jnp.asarray(
            rng.normal(0.0, 0.4, size=(num_pages, h_kv, PAGE_SIZE, HEAD_DIM)),
            dtype=jnp.bfloat16,
        ),
        conv_state_k=jnp.asarray(
            rng.normal(0.0, 0.4, size=(SCONV_KERNEL_SIZE - 1, b_sz, h_kv, HEAD_DIM)),
            dtype=jnp.bfloat16,
        ),
        conv_state_v=jnp.asarray(
            rng.normal(0.0, 0.4, size=(SCONV_KERNEL_SIZE - 1, b_sz, h_kv, HEAD_DIM)),
            dtype=jnp.bfloat16,
        ),
        attn_sconv_state=jnp.asarray(
            rng.normal(0.0, 0.4, size=(SCONV_KERNEL_SIZE - 1, b_sz, hidden_size)),
            dtype=jnp.bfloat16,
        ),
        mlp_sconv_state=jnp.asarray(
            rng.normal(0.0, 0.4, size=(SCONV_KERNEL_SIZE - 1, b_sz, hidden_size)),
            dtype=jnp.bfloat16,
        ),
        block_tables=jnp.asarray(
            rng.permutation(num_pages).astype(np.int32).reshape(b_sz, max_pages),
            dtype=jnp.int32,
        ),
        seq_lens=jnp.asarray(seq_lens_list, dtype=jnp.int32),
    )


def make_abstract_layer_state(
    *,
    batch_size: int = 16,
    hidden_size: int = HIDDEN_SIZE,
    h_kv: int = KV_HEADS_PER_CHIP,
    max_pages: int = 32,
    num_pages: int | None = None,
) -> Inkling2LayerState:
    """Create ShapeDtypeStruct abstract decode state for $0 TPU v5p AOT compilation."""
    num_pages = batch_size * max_pages if num_pages is None else num_pages
    s = jax.ShapeDtypeStruct
    return Inkling2LayerState(
        k_cache=s((num_pages, h_kv, PAGE_SIZE, HEAD_DIM), jnp.bfloat16),
        v_cache=s((num_pages, h_kv, PAGE_SIZE, HEAD_DIM), jnp.bfloat16),
        conv_state_k=s((SCONV_KERNEL_SIZE - 1, batch_size, h_kv, HEAD_DIM), jnp.bfloat16),
        conv_state_v=s((SCONV_KERNEL_SIZE - 1, batch_size, h_kv, HEAD_DIM), jnp.bfloat16),
        attn_sconv_state=s((SCONV_KERNEL_SIZE - 1, batch_size, hidden_size), jnp.bfloat16),
        mlp_sconv_state=s((SCONV_KERNEL_SIZE - 1, batch_size, hidden_size), jnp.bfloat16),
        block_tables=s((batch_size, max_pages), jnp.int32),
        seq_lens=s((batch_size,), jnp.int32),
    )


# ---------------------------------------------------------------------------
# 4-chip TPU v5p (v5p-8) per-layer & 48-layer decode roofline budget
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LayerRooflineBudget:
    """Theoretical per-layer & 48-layer decode latency and tok/s ceiling on 4x TPU v5p."""

    batch_size: int
    ctx_len: int
    active_experts_per_chip: float
    avg_n_stack: float
    stage_floors_us: dict[str, float]
    local_layer_hbm_bytes: int
    global_layer_hbm_bytes: int
    local_layer_floor_us: float
    global_layer_floor_us: float
    total_48l_floor_ms: float
    ici_48l_est_ms: float
    total_48l_with_ici_ms: float
    tok_s_per_user_ceiling: float
    tok_s_aggregate_ceiling: float
    tok_s_per_user_with_ici: float
    tok_s_aggregate_with_ici: float

    def summary(self) -> str:
        lines = [
            f"=== Inkling 2 Small 4x TPU v5p (v5p-8) Decode Roofline "
            f"(B={self.batch_size}, ctx={self.ctx_len}, "
            f"active_experts/chip={self.active_experts_per_chip:.1f}) ===",
            f"  Per-stage floor (us/layer, 1 chip @ {V5P_HBM_GB_S_PER_CHIP:.0f} GB/s HBM3):",
        ]
        for name, us in self.stage_floors_us.items():
            lines.append(f"    {name:<30s}: {us:7.2f} us")
        lines.extend(
            [
                f"  Local layer (40/48):  {self.local_layer_hbm_bytes / 1e6:7.2f} MB -> "
                f"{self.local_layer_floor_us:6.2f} us",
                f"  Global layer (8/48):  {self.global_layer_hbm_bytes / 1e6:7.2f} MB -> "
                f"{self.global_layer_floor_us:6.2f} us",
                f"  48-layer HBM3/MXU floor: {self.total_48l_floor_ms:6.2f} ms/step  -> "
                f"{self.tok_s_per_user_ceiling:6.1f} tok/s/user | "
                f"{self.tok_s_aggregate_ceiling:7.1f} agg tok/s",
                f"  48-layer + ICI est (~{self.ici_48l_est_ms:.2f} ms): "
                f"{self.total_48l_with_ici_ms:6.2f} ms/step  -> "
                f"{self.tok_s_per_user_with_ici:6.1f} tok/s/user | "
                f"{self.tok_s_aggregate_with_ici:7.1f} agg tok/s",
            ]
        )
        return "\n".join(lines)


def expected_active_experts_per_chip(
    batch_size: int,
    *,
    e_total: int = N_ROUTED_EXPERTS,
    e_local: int = EXPERTS_PER_CHIP,
    top_k: int = NUM_EXPERTS_PER_TOK,
) -> float:
    """Coupon-collector expectation of distinct active local experts per chip."""
    p_not_picked = (e_total - top_k) / float(e_total)
    return float(e_local * (1.0 - (p_not_picked ** batch_size)))


def layer_roofline_budget(
    *,
    batch_size: int = 16,
    ctx_len: int = 4096,
    active_experts_per_chip: float | None = None,
    gate_up_bpw: float = 3.5,
    down_bpw: float = 5.0,
    ici_allreduce_us: float = 5.0,
) -> LayerRooflineBudget:
    """Compute per-stage, per-layer, and 48-layer decode roofline on 4x TPU v5p (TP=4 / EP=4).

    Uses exact packed bit-widths of our Pallas kernels:
      - `moe_3bit_gate_up_situ_pallas`: 3.50 bpw (3-bit planes + G=32 bf16 scales)
      - `moe_4bit_down_pallas`:         5.00 bpw (4-bit nibbles + G=16 bf16 scales)
    """
    b = batch_size
    d = HIDDEN_SIZE
    inter = INTERMEDIATE_SIZE
    hq = Q_HEADS_PER_CHIP
    hkv = KV_HEADS_PER_CHIP
    hd = HEAD_DIM
    d_rel = D_REL
    w = SCONV_KERNEL_SIZE

    if active_experts_per_chip is None:
        active_experts_per_chip = expected_active_experts_per_chip(b)

    # Average completed AttnRes stack depth across layers 0..47:
    # layer 0 has 0 (1), layers 1..6 have 1 (6), ..., layers 37..42 have 7 (6), layers 43..47 have 8 (5)
    avg_n_stack = 4.5

    def _stage(flops: int, nbytes: int) -> RooflineResult:
        return roofline_report(int(flops), int(nbytes), target="v5p")

    # 1. Block AttnRes (#1 + #2) — 2 calls/local layer, 4 calls/global layer
    ar_bytes_1 = int(((avg_n_stack + 2.0) * b * d + 2 * d) * 2)
    ar_flops_1 = int(b * ((avg_n_stack + 1.0) * 6 * d + 4 * d))
    ar_local = _stage(2 * ar_flops_1, 2 * ar_bytes_1)
    ar_global = _stage(4 * ar_flops_1, 4 * ar_bytes_1)

    # 2. Dense Attention Projections (Q, R, Gate, Sink, K, V, O; + Dyn K/V on global)
    dense_cols_local = hq * hd + hq * d_rel + hq * hd + hq + 2 * hkv * hd + hq * hd
    dense_w_local_bytes = d * dense_cols_local * 2
    dense_act_bytes = b * (d * 3 + dense_cols_local) * 2
    dense_local_flops = 2 * b * d * dense_cols_local
    dense_local = _stage(dense_local_flops, dense_w_local_bytes + dense_act_bytes)

    dense_dyn_bytes = d * (2 * hkv * w) * 2
    dense_global = _stage(
        dense_local_flops + 2 * b * d * (2 * hkv * w),
        dense_w_local_bytes + dense_act_bytes + dense_dyn_bytes,
    )

    # 3. Fused Attention Prologue
    prol_bytes = (
        2 * b * hq * (hd + d_rel) * 2
        + 4 * b * hkv * hd * 2
        + 4 * (w - 1) * b * hkv * hd * 2
        + 2 * w * hkv * hd * 2
        + hq * (hd + d_rel) * 2
        + b * 4
    )
    prol_flops = b * (hq * (4 * hd + 4 * d_rel) + hkv * hd * (2 * (3 * w + 5)))
    prol = _stage(prol_flops, prol_bytes)

    # 4. Paged Attention (near 1024 on local; full ctx_len on global)
    local_kv_len = min(ctx_len, REL_EXTENT)
    attn_local_bytes = b * hkv * local_kv_len * hd * 2 * 2 + b * hq * hd * 4
    attn_local_flops = b * hq * (4 * local_kv_len * hd + 2 * d_rel * local_kv_len)
    attn_local = _stage(attn_local_flops, attn_local_bytes)

    attn_global_bytes = b * hkv * ctx_len * hd * 2 * 2 + b * hq * hd * 4
    attn_global_flops = b * hq * (4 * ctx_len * hd + 2 * d_rel * local_kv_len)
    attn_global = _stage(attn_global_flops, attn_global_bytes)

    # 5. Static layer_sconv (attn_sconv + mlp_sconv = 2 calls/layer)
    sconv_bytes_1 = (9 * b * d + w * d) * 2 + b * 4
    sconv_flops_1 = b * d * (2 * w + 4)
    sconv_pair = _stage(2 * sconv_flops_1, 2 * sconv_bytes_1)

    # 6. MoE Router (D -> 384)
    router_bytes = d * N_ROUTED_EXPERTS * 2 + b * (d * 2 + N_ROUTED_EXPERTS * 4)
    router_flops = 2 * b * d * N_ROUTED_EXPERTS
    router = _stage(router_flops, router_bytes)

    # 7. MoE Experts (3-bit Gate+Up+SiTU + 4-bit Down+RouterScale)
    # Effective rows processed per active expert slot is padded to M=max(16, ceil(B/16)*16)
    slot_m = max(16, ((b + 15) // 16) * 16)
    gu_w_bytes_per_exp = int(2 * d * inter * gate_up_bpw / 8.0)
    dn_w_bytes_per_exp = int(inter * d * down_bpw / 8.0)
    gu_bytes = int(active_experts_per_chip * (gu_w_bytes_per_exp + (slot_m * d + slot_m * inter) * 2))
    gu_flops = int(active_experts_per_chip * 2 * (2 * slot_m * d * inter))
    moe_gu = _stage(gu_flops, gu_bytes)

    dn_bytes = int(active_experts_per_chip * (dn_w_bytes_per_exp + (slot_m * inter + slot_m * d) * 2))
    dn_flops = int(active_experts_per_chip * 2 * slot_m * inter * d)
    moe_dn = _stage(dn_flops, dn_bytes)

    local_floor_us = (
        ar_local.floor_us
        + dense_local.floor_us
        + prol.floor_us
        + attn_local.floor_us
        + sconv_pair.floor_us
        + router.floor_us
        + moe_gu.floor_us
        + moe_dn.floor_us
    )
    global_floor_us = (
        ar_global.floor_us
        + dense_global.floor_us
        + prol.floor_us
        + attn_global.floor_us
        + sconv_pair.floor_us
        + router.floor_us
        + moe_gu.floor_us
        + moe_dn.floor_us
    )

    local_bytes = (
        ar_local.bytes_accessed
        + dense_local.bytes_accessed
        + prol.bytes_accessed
        + attn_local.bytes_accessed
        + sconv_pair.bytes_accessed
        + router.bytes_accessed
        + moe_gu.bytes_accessed
        + moe_dn.bytes_accessed
    )
    global_bytes = (
        ar_global.bytes_accessed
        + dense_global.bytes_accessed
        + prol.bytes_accessed
        + attn_global.bytes_accessed
        + sconv_pair.bytes_accessed
        + router.bytes_accessed
        + moe_gu.bytes_accessed
        + moe_dn.bytes_accessed
    )

    n_global = len(GLOBAL_LAYER_IDS)
    n_local = NUM_LAYERS - n_global
    total_48l_ms = (n_local * local_floor_us + n_global * global_floor_us) / 1000.0
    # 2 small AllReduces per layer (TP attn + EP MoE) over 4-chip v5p 3D torus ICI
    ici_48l_ms = (NUM_LAYERS * 2 * ici_allreduce_us) / 1000.0
    total_with_ici_ms = total_48l_ms + ici_48l_ms

    tok_u_ceil = 1000.0 / total_48l_ms
    tok_u_ici = 1000.0 / total_with_ici_ms

    stage_floors = {
        "Block AttnRes (#1+#2, local)": ar_local.floor_us,
        "Block AttnRes (#1+#2, global)": ar_global.floor_us,
        "Dense Attn Proj (QKV/R/G/O)": dense_local.floor_us,
        "Attn Prologue (K/V sconv+clip)": prol.floor_us,
        f"Paged Attn local (win={local_kv_len})": attn_local.floor_us,
        f"Paged Attn global (ctx={ctx_len})": attn_global.floor_us,
        "Static sconv (attn+mlp, 2x)": sconv_pair.floor_us,
        "MoE Router (4608->384)": router.floor_us,
        f"MoE 3-bit Gate+Up+SiTU ({gate_up_bpw:.1f}b)": moe_gu.floor_us,
        f"MoE 4-bit Down+Scale ({down_bpw:.1f}b)": moe_dn.floor_us,
    }

    return LayerRooflineBudget(
        batch_size=b,
        ctx_len=ctx_len,
        active_experts_per_chip=active_experts_per_chip,
        avg_n_stack=avg_n_stack,
        stage_floors_us=stage_floors,
        local_layer_hbm_bytes=local_bytes,
        global_layer_hbm_bytes=global_bytes,
        local_layer_floor_us=local_floor_us,
        global_layer_floor_us=global_floor_us,
        total_48l_floor_ms=total_48l_ms,
        ici_48l_est_ms=ici_48l_ms,
        total_48l_with_ici_ms=total_with_ici_ms,
        tok_s_per_user_ceiling=tok_u_ceil,
        tok_s_aggregate_ceiling=tok_u_ceil * b,
        tok_s_per_user_with_ici=tok_u_ici,
        tok_s_aggregate_with_ici=tok_u_ici * b,
    )


def format_v5p8_roofline_summary(ctx_len: int = 4096) -> str:
    """Format cluster HBM3 plan + B=1, B=16 (8-slot & expected), B=32 roofline budgets."""
    mem_plan = plan_v5p4_memory(gate_up_bpw=3.5, down_bpw=5.0)
    parts = [
        mem_plan.summary(),
        "",
        layer_roofline_budget(batch_size=1, ctx_len=ctx_len).summary(),
        "",
        layer_roofline_budget(
            batch_size=16, ctx_len=ctx_len, active_experts_per_chip=8.0
        ).summary(),
        "",
        layer_roofline_budget(batch_size=16, ctx_len=ctx_len).summary(),
        "",
        layer_roofline_budget(batch_size=32, ctx_len=ctx_len).summary(),
    ]
    return "\n".join(parts)
