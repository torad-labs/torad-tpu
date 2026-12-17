# cython: annotation_typing=False
"""Core 48-layer sharded Inkling 2 Small target forward (W4A8 MoE + BlockSpec 291K).

Executes the exact 48-layer Inkling 2 Small architecture (abliterated `Q3_K_M-imatrix` streamed
from Cloudflare R2) across 4 TPU `v5p` chips (`TP=4 / EP=4`) inside compiled `jax.shard_map`
programs with `jax.lax.scan`; one core serves decode `B x 1`, verify `B x 8` and prefill `1 x Q`:

  - Exact Input Norm (`token_embd_norm`) & Block Attention Residuals (`mix` over 6-layer blocks,
    layer-0 no attn_res, exact block commit `if il % 6 == 0: blocks.push_back(residual)` else `+`).
  - Exact ShortConv (`W=4`): static on 40 SWA layers & attn/ffn post-convs (`1/sqrt(5)`), dynamic
    per-KV-head on 8 Global layers (`1/3`), with exact per-session rollback for DSpark verify-8.
  - Exact Q/K/R L2-clip (`22.6274`, `8.0`), gamma-free V RMSNorm, Global log-scaling `tau`
    (`floor=128000, alpha=0.1`), bounded relative position bias (`0..1023`, `0` beyond), and
    learned attention sinks (`sinks` virtual zero-value logit).
  - Real-silicon 2,269 GB/s `W4A8` native `jnp.int4` MoE (`moe_ep4_w4a8_forward`, `G=96`) +
    1,856 GB/s `W8A8` dense projections + `BF16 lax.psum` (20-48 us across 4-chip 3D torus) +
    213 us `BlockSpec` Global Paged Attention (`page_size=1024`, zero `BoundsCheck 13`).
"""

from __future__ import annotations

import inspect
from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P

from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.kernels.attention.common import NEG_INF, _has_abstract_tpu_mesh, _is_tpu_interpret_active
from torad_tpu.kernels.attention.dispatch import (
    chunked_prefill_attention_v3, global_paged_attention_v3, swa_ring_attention_v3,
)
from torad_tpu.kernels.attention.swa_decode import swa_fused_m1_pallas_v3, swa_ring_m1_pallas_v3
from torad_tpu.kernels.quantization.kv_tokens import quantize_kv_tokens
from torad_tpu.kernels.attention.sliding_window import build_swa_q8_ring_mask_v3, swa_fused_q8_pallas_v3
from torad_tpu.kernels.moe.mixed import MixedW3W4TP4ExpertWeights, moe_tp4_mixed_w3w4_stacked_forward
from torad_tpu.kernels.moe.w4a8 import (
    W4A8TP4ExpertWeights,
    moe_ep4_w4a8_forward,
    moe_tp4_w4a8_forward,
    w8a8_dense_pallas_v3,
)
from torad_tpu.kernels.primitives.fused import (
    GLOB_KV_DYN_PADDED_COLS,
    GLOB_QGRS_PADDED_COLS,
    SWA_QKVGRS_PADDED_COLS,
    attn_res_mix_norm_v3,
    post_conv_res_m1_pallas_v3,
    post_conv_res_q8_pallas_v3,
    split_glob_kv_dyn,
    split_glob_qgrs,
    split_swa_qkvgrs,
)
from torad_tpu.kernels.quantization.kv import (
    dequant_v_for_fwht_int4_v3,
    fwht_rotate_128,
    quantize_kv_fwht_native_int4_v3,
    quantize_kv_k8v4_for_v3,
)
from torad_tpu.kernels.collectives.overlap import psum_scatter_depthwise_conv_allgather_v3
from torad_tpu.kernels.primitives.router import (
    router_matmul_sigmoid_topk_pallas_v3,
    update_global_kv_pages_v3,
    update_shortconv_slots_v3,
    update_swa_ring_v3,
)
from torad_tpu.kernels.collectives.wire import ici_lowbit_psum_v3
from torad_tpu.kernels.collectives.gather import all_gather_f32_i32_tp
from torad_tpu.kernels.primitives.prefill import (
    extract_last_valid_hidden,
    extract_trailing_conv_from_inputs,
    extract_trailing_conv_state,
    mask_padded_moe_tokens,
    scatter_global_kv_masked,
    scatter_swa_ring_masked,
)
from torad_tpu.cache.paging.transfer import (
    QuestPageBoundsV3,
    select_layer_quest_block_tables_v3,
    update_quest_page_bounds_scatter_v3,
)
from torad_tpu.models.inkling2_small.scan import (
    CompactVerifyConvRingV3,
    choose_v3_scan_unroll,
    extract_verify_conv_new_tokens_v3,
    pack_compact_verify_conv_ring_v3,
)
from torad_tpu.models.inkling2_small.config import (
    D_REL,
    HEAD_DIM,
    HIDDEN_SIZE,
    NUM_EXPERTS_PER_TOK,
    NUM_LAYERS,
    N_LAYERS_PER_ATTN_RES_BLOCK,
    RMS_NORM_EPS,
    SCONV_KERNEL_SIZE,
    SLIDING_WINDOW_SIZE,
)
from torad_tpu.models.inkling2_small.state import (
    GLOBAL_NEAR_RING_SIZE,
    GlobalKVPoolV3,
    SWA_RING_SIZE,
    SessionSlotStatesV3,
)
from torad_tpu.models.inkling2_small.numerics import (
    _l2_clip,
    _rms_norm,
    _short_conv_1d,
    _w8a8_dense_linear_f32,
)
from torad_tpu.models.inkling2_small.sampling import LIVE_NAN_TOKEN_SENTINEL


# ---------------------------------------------------------------------------
# Core 48-Layer Sharded Forward Step (works for Decode B x 1, Verify B x 8, & Prefill 1 x Q)
# ---------------------------------------------------------------------------
def _embed_tokens_with_optional_vision(
    tok_ids: jax.Array,
    token_embd: jax.Array,
    token_embd_norm: jax.Array,
    *,
    v_start: int | jax.Array,
    v_loc: int,
    psum_fn: Callable[[jax.Array], jax.Array],
    vision_embd: jax.Array | None = None,
) -> jax.Array:
    """Embed vocab-sharded positive `tok_ids` + `token_embd_norm`, bypassing norm where `tok_ids < 0`."""
    if vision_embd is None:
        local_ids = tok_ids - v_start
        in_shard = (local_ids >= 0) & (local_ids < v_loc)
        safe_ids = jnp.where(in_shard, local_ids, 0)
        emb_loc = jnp.where(in_shard[..., None], token_embd[safe_ids], jnp.bfloat16(0.0))
        emb = psum_fn(emb_loc)
        return _rms_norm(emb, token_embd_norm, RMS_NORM_EPS)

    safe_global = jnp.maximum(tok_ids, jnp.int32(0))
    local_ids = safe_global - v_start
    in_shard = (tok_ids >= 0) & (local_ids >= 0) & (local_ids < v_loc)
    safe_ids = jnp.where(in_shard, local_ids, 0)
    emb_loc = jnp.where(in_shard[..., None], token_embd[safe_ids], jnp.bfloat16(0.0))
    emb = psum_fn(emb_loc)
    text_cur = _rms_norm(emb, token_embd_norm, RMS_NORM_EPS)
    vis_bf16 = vision_embd if vision_embd.dtype == jnp.bfloat16 else vision_embd.astype(jnp.bfloat16)
    return jnp.where((tok_ids < 0)[:, :, None], vis_bf16, text_cur)


def _compute_k8v4_for_segment_means(
    g_vm_layer: jax.Array,
    v_h: jax.Array,
    write_phys_pages: jax.Array,
    write_page_offs: jax.Array,
    q_positions: jax.Array,
    block_tables: jax.Array,
    tok_mask_2d: jax.Array,
    *,
    v_rot_precomputed: jax.Array | None = None,
    fast_decode_cond: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Compute strictly causal per-page FoR means `(vm_tok, gvm_upd)` for one global layer.

    Each 1024-token segment contains at most one newly opened page (`write_page_offs == 0`),
    whose reference depends only on its opening token `v0` (and the prior page's stored mean
    when `pos >= 1024`), never on future tokens in the chunk.
    """
    bsz, q_len = write_phys_pages.shape
    vm_existing = g_vm_layer[write_phys_pages, :, 0, :]  # (B, Q, 2, 128) bf16
    n_segs = (q_len + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE

    def _compute_all_segs(_):
        b_idx_vm = jnp.arange(bsz, dtype=jnp.int32)
        t_idx_vm = jnp.arange(q_len, dtype=jnp.int32)[None, :]
        max_bt_pages = int(block_tables.shape[1])
        num_vm_pages = int(g_vm_layer.shape[0])
        vm_tok_cur = vm_existing
        seg_vm_list: list[jax.Array] = []
        prev_seg_has_open: jax.Array | None = None
        prev_seg_phys: jax.Array | None = None
        prev_seg_vm: jax.Array | None = None
        for seg_i in range(n_segs):
            t0 = seg_i * BLOCKSPEC_PAGE_SIZE
            t1 = min(q_len, t0 + BLOCKSPEC_PAGE_SIZE)
            seg_off0 = (write_page_offs[:, t0:t1] == 0) & tok_mask_2d[:, t0:t1]
            seg_has_open = jnp.any(seg_off0, axis=1)  # (B,) bool
            if t1 - t0 == 1:
                seg_open_idx = jnp.full((bsz,), t0, dtype=jnp.int32)
            else:
                seg_open_idx = t0 + jnp.argmax(seg_off0.astype(jnp.int32), axis=1)
            seg_phys = write_phys_pages[b_idx_vm, seg_open_idx]  # (B,) int32
            seg_pos = q_positions[b_idx_vm, seg_open_idx]        # (B,) int32
            if v_rot_precomputed is not None:
                v0_rot = v_rot_precomputed[b_idx_vm, seg_open_idx].astype(jnp.float32)
            else:
                v0_seg = v_h[b_idx_vm, seg_open_idx]                 # (B, 2, 128) bf16
                v0_rot = fwht_rotate_128(v0_seg, dtype=jnp.float32)  # (B, 2, 128) f32
            has_prev_pg = seg_pos >= BLOCKSPEC_PAGE_SIZE
            prev_log = jnp.clip((seg_pos // BLOCKSPEC_PAGE_SIZE) - 1, 0, max_bt_pages - 1)
            prev_phys = jnp.clip(block_tables[b_idx_vm, prev_log], 0, num_vm_pages - 1)
            vm_prev = g_vm_layer[prev_phys, :, 0, :]  # (B, 2, 128) bf16
            if prev_seg_has_open is not None and prev_seg_phys is not None and prev_seg_vm is not None:
                use_prev_seg = prev_seg_has_open & (prev_phys == prev_seg_phys)
                vm_prev = jnp.where(use_prev_seg[:, None, None], prev_seg_vm, vm_prev)
            seg_vm = jnp.where(
                has_prev_pg[:, None, None],
                (jnp.float32(0.75) * vm_prev.astype(jnp.float32) + jnp.float32(0.25) * v0_rot).astype(
                    jnp.bfloat16
                ),
                (jnp.float32(0.5) * v0_rot).astype(jnp.bfloat16),
            )
            seg_vm = jnp.where(seg_has_open[:, None, None], seg_vm, jnp.bfloat16(0.0))
            in_seg_page = (
                seg_has_open[:, None]
                & (write_phys_pages == seg_phys[:, None])
                & (t_idx_vm >= seg_open_idx[:, None])
            )
            vm_tok_cur = jnp.where(in_seg_page[:, :, None, None], seg_vm[:, None, :, :], vm_tok_cur)
            seg_vm_list.append(seg_vm)
            prev_seg_has_open = seg_has_open
            prev_seg_phys = seg_phys
            prev_seg_vm = seg_vm
        return vm_tok_cur, jnp.stack(seg_vm_list, axis=1)  # (B, n_segs, 2, 128) bf16

    if fast_decode_cond and n_segs == 1:
        any_open = jnp.any((write_page_offs == 0) & tok_mask_2d)
        return jax.lax.cond(
            any_open,
            _compute_all_segs,
            lambda _: (vm_existing, jnp.zeros((bsz, 1, 2, HEAD_DIM), dtype=jnp.bfloat16)),
            None,
        )
    return _compute_all_segs(None)


def _scatter_k8v4_for_segment_means(
    g_vm_ro: jax.Array,
    all_gvm: jax.Array,
    write_phys_pages: jax.Array,
    write_page_offs: jax.Array,
    global_write_mask: jax.Array,
    *,
    fast_decode_cond: bool = False,
) -> jax.Array:
    """Scatter each newly opened physical page's FoR mean independently (never summing page IDs)."""
    num_blocks = int(g_vm_ro.shape[0])
    num_vm_pages = int(g_vm_ro.shape[1])
    bsz, q_len = write_phys_pages.shape
    n_segs = (q_len + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE

    def _do_scatter(g_vm_in: jax.Array) -> jax.Array:
        b_idx_vm = jnp.arange(bsz, dtype=jnp.int32)
        l_idx_vm = jnp.arange(num_blocks, dtype=jnp.int32)[:, None]
        g_vm = g_vm_in
        for seg_i in range(n_segs):
            t0 = seg_i * BLOCKSPEC_PAGE_SIZE
            t1 = min(q_len, t0 + BLOCKSPEC_PAGE_SIZE)
            seg_off0_w = (write_page_offs[:, t0:t1] == 0) & global_write_mask[:, t0:t1]
            seg_has_w = jnp.any(seg_off0_w, axis=1)
            if t1 - t0 == 1:
                seg_open_w = jnp.full((bsz,), t0, dtype=jnp.int32)
            else:
                seg_open_w = t0 + jnp.argmax(seg_off0_w.astype(jnp.int32), axis=1)
            seg_phys_w = write_phys_pages[b_idx_vm, seg_open_w]
            safe_phys_w = jnp.where(seg_has_w, seg_phys_w, jnp.int32(num_vm_pages))
            vm_bcast = jnp.broadcast_to(
                all_gvm[:, :, seg_i, :, None, :],
                (num_blocks, bsz, 2, 8, HEAD_DIM),
            )
            g_vm = g_vm.at[l_idx_vm, safe_phys_w[None, :]].set(vm_bcast, mode="drop")
        return g_vm

    if fast_decode_cond and n_segs == 1:
        any_open_w = jnp.any((write_page_offs == 0) & global_write_mask)
        return jax.lax.cond(any_open_w, _do_scatter, lambda g: g, g_vm_ro)
    return _do_scatter(g_vm_ro)


def _target_forward_core(
    # Per-chip (unsqueezed) weights:
    token_embd,
    token_embd_norm,
    output_res_query,
    output_norm,
    lm_head_i8,
    lm_head_sc,
    swa_w,
    glob_w,
    moe_w,
    # Per-chip (unsqueezed) KV & slot states:
    gkv,
    slots,
    # Replicated runtime batch inputs:
    tok_ids,          # (B, Q) i32
    q_positions,      # (B, Q) i32
    slot_ids,         # (B,) i32
    valid_batch,      # (B,) bool (False for padded batch slots)
    block_tables,     # (B, max_pages) i32
    seq_lens,         # (B,) i32 (total KV len INCLUDING current Q tokens!)
    write_phys_pages, # (B, Q) i32
    write_page_offs,  # (B, Q) i32
    *,
    num_blocks: int,
    num_layers: int,
    v_loc: int,
    group_size: int,
    log_scale_floor: int,
    log_scale_alpha: float,
    situ_beta: float,
    situ_linear_beta: float,
    qk_clip: float,
    rel_clip_thr: float,
    route_scale: float,
    final_logit_softcapping: float,
    unpadded_vocab_size: int,
    moe_max_tiles: int,
    is_prefill: bool,
    global_num_splits: int = 16,
    compute_greedy: bool = True,
    compute_topk: bool = True,
    return_logits_loc: bool = False,
    logits_mode: str = "all",
    compute_taps: bool = True,
    update_conv_slots: bool = True,
    update_swa_slots: bool = True,
    valid_tok_mask: jax.Array | None = None,
    n_valid_tokens: jax.Array | None = None,
    shared_prefix_pages: int | jax.Array = 0,
    ici_wire_mode: str = "bf16",
    quest_top_k_pages: int | None = None,
    quest_min_context_tokens: int = 0,
    vision_embd: jax.Array | None = None,
    collect_moe_calib: bool = False,
):
    """Per-chip 48-layer forward core used inside `shard_map` (both standalone and fused DSpark)."""
    if logits_mode not in ("all", "last", "none"):
        raise ValueError(f"Unsupported logits_mode={logits_mode!r}")
    rank = jax.lax.axis_index("tp")
    bsz, q_len = tok_ids.shape
    n_tok = bsz * q_len

    def _psum_tp(arr: jax.Array) -> jax.Array:
        if ici_wire_mode == "bf16" or (ici_wire_mode == "auto" and n_tok < 32):
            return jax.lax.psum(arr, axis_name="tp")
        return ici_lowbit_psum_v3(arr, axis_name="tp", mode=ici_wire_mode)

    # 1. Vocab-sharded Token Embedding + RMSNorm (bypassed where `tok_ids < 0` when `vision_embd` provided)
    cur_raw = _embed_tokens_with_optional_vision(
        tok_ids,
        token_embd,
        token_embd_norm,
        v_start=rank * v_loc,
        v_loc=v_loc,
        psum_fn=lambda arr: jax.lax.psum(arr, axis_name="tp"),
        vision_embd=vision_embd,
    )  # (B, Q, D)

    # For B=1, Q=1 decode on TPU: keep `cur` natively 8-row-aligned (`(8, D)`, row 0 = live token,
    # rows 1..7 = 0) and `blocks_normed` compact 8-sublane `(8, D)` (`72 KiB` vs `576 KiB` = 8x less HBM!)
    # so all 97 `AttnRes` calls run in ONE vectorized 8-sublane pass and `w8a8_dense` / `MoE` have 0 pad!
    pad_m1_to_8 = (bsz == 1) and (q_len == 1) and (not is_prefill) and (jax.default_backend() == "tpu")
    if pad_m1_to_8:
        cur = jnp.pad(cur_raw.reshape(1, HIDDEN_SIZE), ((0, 7), (0, 0)))
        blocks_normed = jnp.zeros((8, HIDDEN_SIZE), dtype=jnp.bfloat16)
    else:
        cur = cur_raw
        blocks_normed = jnp.zeros((8, bsz, q_len, HIDDEN_SIZE), dtype=jnp.bfloat16)
    taps = (
        jnp.zeros((8, bsz, q_len, HIDDEN_SIZE), dtype=jnp.bfloat16)
        if compute_taps
        else jnp.zeros((1,), dtype=jnp.bfloat16)
    )

    # Strictly READ-ONLY prior SWA ring_pos (ring_pos < q_pos_min); current tokens are passed via k_new/v_new!
    swa_ring_pos_ro = slots.swa_ring_pos  # (slot_table_size, 1024)
    cur_ring_pos = swa_ring_pos_ro[slot_ids]  # (B, 1024)

    # Hoist SWA ring validity mask ONCE across all 40 SWA layers for B=1, Q=1!
    # When `swa_w.rel_bias_rev_t` `(40, 16, 1024)` is present, `swa_ring_m1_pallas_v3` rolls in VMEM
    # via hardware `pltpu.roll`, eliminating the `60 MiB/step` hoisted `_rbw_2x` HBM copy!
    swa_rev_t_all = getattr(swa_w, "rel_bias_rev_t", None)
    if pad_m1_to_8 and swa_w.rel_bias.shape[1] == SWA_RING_SIZE:
        _rp0 = cur_ring_pos[0]
        _qp0 = q_positions[0, 0]
        _sdist = _qp0 - _rp0
        _svalid = (_rp0 >= 0) & (_rp0 < _qp0) & (_sdist >= 0) & (_sdist < SLIDING_WINDOW_SIZE)
        swa_valid_f32_hoisted: jax.Array | None = jnp.broadcast_to(
            _svalid.astype(jnp.float32)[None, :], (8, SWA_RING_SIZE)
        )
        if swa_rev_t_all is None:
            _rbw_rev = swa_w.rel_bias.astype(jnp.bfloat16)[:, ::-1, :]
            _rbw_2x = jnp.concatenate([_rbw_rev, _rbw_rev], axis=1)
            _swa_off = (SWA_RING_SIZE - 1 - (_qp0 % SWA_RING_SIZE)) % SWA_RING_SIZE
            swa_rbw_aligned_all: jax.Array | None = jax.lax.dynamic_slice(
                _rbw_2x, (0, _swa_off, 0), (swa_w.rel_bias.shape[0], SWA_RING_SIZE, D_REL)
            )
        else:
            swa_rbw_aligned_all = None
    else:
        swa_valid_f32_hoisted = None
        swa_rbw_aligned_all = None

    # Keep compact new-token conv windows `(B, Q, C)` only when Q > 1 on decode/verify (DSpark rollback);
    # Otherwise yield only the 3-step trailing state `(B, 3, C)`!
    save_conv_win = (not is_prefill) and (q_len > 1)

    # Keep large KV pools & conv state tables READ-ONLY inside `lax.scan`!
    g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro = gkv.k_pages, gkv.v_pages, gkv.k_scales, gkv.v_scales
    g_vm_ro = gkv.v_means_rot
    is_k8v4_for = g_vm_ro is not None
    has_hybrid_near = gkv.near_k_ring is not None
    g_nkr_ro = gkv.near_k_ring
    g_nvr_ro = gkv.near_v_ring
    g_nks_ro = gkv.near_k_sc
    g_nvs_ro = gkv.near_v_sc
    g_nrp_ro = gkv.near_ring_pos
    swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro = (
        slots.swa_k_ring, slots.swa_v_ring, slots.swa_k_sc, slots.swa_v_sc,
    )
    ck_ro, cv_ro, cap_ro, cfp_ro = (
        slots.conv_k, slots.conv_v, slots.conv_attn_post, slots.conv_ffn_post,
    )
    # Hoist all 48 layers' ShortConv slot slices ONCE before the loop (4 slices instead of 192 gathers!)
    ck_b = ck_ro[:, slot_ids]    # (48, B, 3, 256)
    cv_b = cv_ro[:, slot_ids]    # (48, B, 3, 256)
    cap_b = cap_ro[:, slot_ids]  # (48, B, 3, c_post)
    cfp_b = cfp_ro[:, slot_ids]  # (48, B, 3, c_post)
    c_post = int(cap_ro.shape[-1])
    post_conv_is_sharded = c_post < HIDDEN_SIZE
    tp_post = HIDDEN_SIZE // c_post
    tok_mask_2d = (
        jnp.broadcast_to(valid_batch[:, None], (bsz, q_len))
        if valid_tok_mask is None
        else (valid_batch[:, None] & valid_tok_mask.astype(jnp.bool_))
    )
    swa_ring_size_cur = int(swa_kr_ro.shape[3])
    trim_swa_kv_in_layer = bool(update_swa_slots and q_len > swa_ring_size_cur)
    if trim_swa_kv_in_layer:
        swa_q_iota = jnp.arange(q_len, dtype=jnp.int32)[None, :]
        swa_last_valid = jnp.max(jnp.where(tok_mask_2d, swa_q_iota, jnp.int32(-1)), axis=1)
        swa_ws_vec = jnp.clip(
            swa_last_valid + 1 - swa_ring_size_cur, 0, q_len - swa_ring_size_cur
        )
        swa_win_start: jax.Array | None = swa_ws_vec
        swa_delta_q_len = swa_ring_size_cur
        if bsz == 1:
            swa_qpos_scatter = jax.lax.dynamic_slice_in_dim(
                q_positions, swa_ws_vec[0], swa_ring_size_cur, axis=1
            )
            swa_mask_scatter = jax.lax.dynamic_slice_in_dim(
                tok_mask_2d, swa_ws_vec[0], swa_ring_size_cur, axis=1
            )
        else:
            _sl_swa_2d = jax.vmap(
                lambda a, ws: jax.lax.dynamic_slice_in_dim(a, ws, swa_ring_size_cur, axis=0),
                in_axes=(0, 0),
                out_axes=0,
            )
            swa_qpos_scatter = _sl_swa_2d(q_positions, swa_ws_vec)
            swa_mask_scatter = _sl_swa_2d(tok_mask_2d, swa_ws_vec)
    else:
        swa_win_start = None
        swa_delta_q_len = q_len
        swa_qpos_scatter = q_positions
        swa_mask_scatter = tok_mask_2d
    _chunked_prefill_accepts_n_valid = bool(
        is_prefill and ("n_valid_tokens" in inspect.signature(chunked_prefill_attention_v3).parameters)
    )
    if pad_m1_to_8:
        v0_m1 = valid_batch[0] & (
            valid_tok_mask[0, 0].astype(jnp.bool_) if valid_tok_mask is not None else jnp.bool_(True)
        )
        valid_tok_8_hoisted: jax.Array | None = jnp.pad(v0_m1[None], ((0, 7),), constant_values=False)
        row0_mask_8_f32: jax.Array | None = (jnp.arange(8, dtype=jnp.int32) == 0).astype(jnp.float32)[:, None]
    else:
        v0_m1 = None
        valid_tok_8_hoisted = None
        row0_mask_8_f32 = None

    n_swa_layers_init = int(swa_w.w_qkvgr_i8.shape[0])
    is_tpu_exec = bool(
        (jax.default_backend() == "tpu")
        or _has_abstract_tpu_mesh()
        or (_is_tpu_interpret_active() and jax.sharding.get_abstract_mesh().empty)
    )
    if (
        swa_rev_t_all is None
        and swa_w.rel_bias.ndim == 3
        and tuple(swa_w.rel_bias.shape[1:]) == (SLIDING_WINDOW_SIZE, D_REL)
    ):
        swa_rev_t_all = jnp.swapaxes(swa_w.rel_bias.astype(jnp.bfloat16)[:, ::-1, :], 1, 2)
    swa_kv_conv_ok = bool(
        swa_w.k_conv.ndim == 3
        and swa_w.v_conv.ndim == 3
        and tuple(swa_w.k_conv.shape[1:]) in ((8, 256), (256, 4))
        and tuple(swa_w.v_conv.shape[1:]) in ((8, 256), (256, 4))
    )
    use_fused_swa_m1 = bool(
        pad_m1_to_8
        and (swa_w.w_qkvgr_i8.shape[-1] == SWA_QKVGRS_PADDED_COLS)
        and (swa_kr_ro.shape[-2] == SLIDING_WINDOW_SIZE)
        and (swa_w.rel_bias.shape[1] == SLIDING_WINDOW_SIZE)
        and (swa_rev_t_all is not None)
        and (swa_w.k_conv.ndim == 3 and swa_w.k_conv.shape[-2] == 8 and swa_w.k_conv.shape[-1] == 256)
        and (swa_w.v_conv.ndim == 3 and swa_w.v_conv.shape[-2] == 8 and swa_w.v_conv.shape[-1] == 256)
        and (swa_valid_f32_hoisted is not None)
    )
    use_fused_swa_q8 = bool(
        (not pad_m1_to_8)
        and (not is_prefill)
        and (2 <= q_len <= 8)
        and save_conv_win
        and is_tpu_exec
        and (swa_w.w_qkvgr_i8.shape[-1] == SWA_QKVGRS_PADDED_COLS)
        and (swa_kr_ro.shape[-2] == SLIDING_WINDOW_SIZE)
        and (swa_w.rel_bias.shape[1] == SLIDING_WINDOW_SIZE)
        and (swa_rev_t_all is not None)
        and swa_kv_conv_ok
    )
    if use_fused_swa_m1:
        ck_b_8: jax.Array | None = jnp.pad(ck_b[:, 0], ((0, 0), (0, 5), (0, 0)))
        cv_b_8: jax.Array | None = jnp.pad(cv_b[:, 0], ((0, 0), (0, 5), (0, 0)))
        swa_q_clip_8: jax.Array | None = jnp.pad(
            swa_w.q_clip.reshape(n_swa_layers_init, 2, 6, HEAD_DIM), ((0, 0), (0, 0), (0, 2), (0, 0))
        )
        swa_rel_clip_8: jax.Array | None = jnp.pad(
            swa_w.rel_clip.reshape(n_swa_layers_init, 2, 6, D_REL), ((0, 0), (0, 0), (0, 2), (0, 128 - D_REL))
        )
        swa_ks_slot_8: jax.Array | None = jnp.broadcast_to(
            swa_ks_ro[:, slot_ids[0], :, None, :], (n_swa_layers_init, 2, 8, SWA_RING_SIZE)
        )
        swa_vs_slot_8: jax.Array | None = jnp.broadcast_to(
            swa_vs_ro[:, slot_ids[0], :, None, :], (n_swa_layers_init, 2, 8, SWA_RING_SIZE)
        )
        swa_valid_8_bf16: jax.Array | None = None
        swa_qp0_mod_w: jax.Array | None = None
    elif use_fused_swa_q8:
        ck_b_8 = jnp.pad(ck_b, ((0, 0), (0, 0), (0, 5), (0, 0)))
        cv_b_8 = jnp.pad(cv_b, ((0, 0), (0, 0), (0, 5), (0, 0)))
        swa_q_clip_8 = jnp.pad(
            swa_w.q_clip.reshape(n_swa_layers_init, 2, 6, HEAD_DIM), ((0, 0), (0, 0), (0, 2), (0, 0))
        )
        swa_rel_clip_8 = jnp.pad(
            swa_w.rel_clip.reshape(n_swa_layers_init, 2, 6, D_REL), ((0, 0), (0, 0), (0, 2), (0, 128 - D_REL))
        )
        swa_ks_slot_8 = jnp.broadcast_to(
            swa_ks_ro[:, slot_ids, :, None, :], (n_swa_layers_init, bsz, 2, 8, SWA_RING_SIZE)
        )
        swa_vs_slot_8 = jnp.broadcast_to(
            swa_vs_ro[:, slot_ids, :, None, :], (n_swa_layers_init, bsz, 2, 8, SWA_RING_SIZE)
        )
        swa_valid_8_bf16, swa_qp0_mod_w = build_swa_q8_ring_mask_v3(
            cur_ring_pos, q_positions, sliding_window=SLIDING_WINDOW_SIZE
        )
        if q_len < 8:
            q_row_valid = (jnp.arange(8, dtype=jnp.int32) < q_len)[None, :, None]
            swa_valid_8_bf16 = jnp.where(
                valid_batch[:, None, None] & q_row_valid,
                swa_valid_8_bf16,
                jnp.bfloat16(0.0),
            )
        else:
            swa_valid_8_bf16 = jnp.where(
                valid_batch[:, None, None],
                swa_valid_8_bf16,
                jnp.bfloat16(0.0),
            )
    else:
        ck_b_8 = cv_b_8 = swa_q_clip_8 = swa_rel_clip_8 = swa_ks_slot_8 = swa_vs_slot_8 = None
        swa_valid_8_bf16 = swa_qp0_mod_w = None

    use_fused_post_conv_m1 = bool(
        pad_m1_to_8
        and (not post_conv_is_sharded)
        and isinstance(moe_w, (W4A8TP4ExpertWeights, MixedW3W4TP4ExpertWeights))
        and (swa_w.attn_post_conv.ndim == 3 and swa_w.attn_post_conv.shape[-2] == 8 and swa_w.attn_post_conv.shape[-1] == HIDDEN_SIZE)
        and (swa_w.ffn_post_conv.ndim == 3 and swa_w.ffn_post_conv.shape[-2] == 8 and swa_w.ffn_post_conv.shape[-1] == HIDDEN_SIZE)
        and (glob_w.attn_post_conv.ndim == 3 and glob_w.attn_post_conv.shape[-2] == 8 and glob_w.attn_post_conv.shape[-1] == HIDDEN_SIZE)
        and (glob_w.ffn_post_conv.ndim == 3 and glob_w.ffn_post_conv.shape[-2] == 8 and glob_w.ffn_post_conv.shape[-1] == HIDDEN_SIZE)
    )
    _pconv_shapes_ok = bool(
        (swa_w.attn_post_conv.ndim == 3 and tuple(swa_w.attn_post_conv.shape[-2:]) in ((8, HIDDEN_SIZE), (HIDDEN_SIZE, 4)))
        and (swa_w.ffn_post_conv.ndim == 3 and tuple(swa_w.ffn_post_conv.shape[-2:]) in ((8, HIDDEN_SIZE), (HIDDEN_SIZE, 4)))
        and (glob_w.attn_post_conv.ndim == 3 and tuple(glob_w.attn_post_conv.shape[-2:]) in ((8, HIDDEN_SIZE), (HIDDEN_SIZE, 4)))
        and (glob_w.ffn_post_conv.ndim == 3 and tuple(glob_w.ffn_post_conv.shape[-2:]) in ((8, HIDDEN_SIZE), (HIDDEN_SIZE, 4)))
    )
    use_fused_post_conv_q8 = bool(
        (not pad_m1_to_8)
        and (not is_prefill)
        and (2 <= q_len <= 8)
        and save_conv_win
        and (not post_conv_is_sharded)
        and is_tpu_exec
        and _pconv_shapes_ok
    )
    if use_fused_post_conv_m1:
        cap_b_8: jax.Array | None = jnp.pad(cap_b[:, 0], ((0, 0), (0, 5), (0, 0)))
        cfp_b_8: jax.Array | None = jnp.pad(cfp_b[:, 0], ((0, 0), (0, 5), (0, 0)))
        swa_ap_w8: jax.Array | None = swa_w.attn_post_conv
        glob_ap_w8: jax.Array | None = glob_w.attn_post_conv
    elif use_fused_post_conv_q8:
        cap_b_8 = jnp.pad(cap_b, ((0, 0), (0, 0), (0, 5), (0, 0)))
        cfp_b_8 = jnp.pad(cfp_b, ((0, 0), (0, 0), (0, 5), (0, 0)))

        def _norm_pconv_8d(w_pc: jax.Array) -> jax.Array:
            if w_pc.shape[-2] == 8:
                return w_pc
            return jnp.pad(jnp.swapaxes(w_pc.astype(jnp.float32), 1, 2), ((0, 0), (0, 4), (0, 0)))

        swa_ap_w8 = _norm_pconv_8d(swa_w.attn_post_conv)
        glob_ap_w8 = _norm_pconv_8d(glob_w.attn_post_conv)
    else:
        cap_b_8 = cfp_b_8 = swa_ap_w8 = glob_ap_w8 = None

    def _conv_out(win):
        if save_conv_win:
            return extract_verify_conv_new_tokens_v3(win)
        if n_valid_tokens is not None:
            return extract_trailing_conv_state(win, n_valid_tokens)
        return win[:, q_len : q_len + 3, :]

    def _conv_delta_from_inputs(past_in, x_new):
        if save_conv_win:
            return x_new.astype(jnp.bfloat16)
        return extract_trailing_conv_from_inputs(past_in, x_new, n_valid_tokens)

    # Helper: shared MoE + post-conv + residual add for layer `il` (read-only on hoisted `cfp_b`)
    def _run_moe_ffn(
        cur_in, blocks_n, n_blks, il, ffn_res_q, ffn_norm_w, router_w_stack, router_b_stack, router_l_idx, ffn_pconv_stack,
        router_w_sc_stack=None,
    ):
        res_ffn = cur_in
        x_ffn = attn_res_mix_norm_v3(
            blocks_n, n_blks, cur_in, ffn_res_q, ffn_norm_w,
            eps=RMS_NORM_EPS, squeeze_single=True,
        )  # (8, D) if pad_m1_to_8 else (B, Q, D), 0 B temp!
        # Zero padded batch slots and padded/trimmed tokens before MoE so they activate 0 expert tiles
        if pad_m1_to_8:
            assert v0_m1 is not None and valid_tok_8_hoisted is not None and row0_mask_8_f32 is not None
            x_ffn_8: jax.Array | None = jnp.where(v0_m1, x_ffn, jnp.bfloat16(0.0))
            x_flat = x_ffn_8[0:1]
            # Fused VMEM Pallas Router (`x @ router_w + sigmoid + bias + 8-pass top-k + norm`, kills 384x iota_reduce!)
            _rw_sc_kw = {"router_w_sc": router_w_sc_stack} if router_w_sc_stack is not None else {}
            topk_ids_8, topk_w_8 = router_matmul_sigmoid_topk_pallas_v3(
                x_ffn_8,
                router_w_stack,
                router_b_stack,
                valid_tok=valid_tok_8_hoisted,
                layer_idx=jnp.int32(router_l_idx),
                topk=NUM_EXPERTS_PER_TOK,
                route_scale=route_scale,
                invalid_expert_id=-1,
                **_rw_sc_kw,
            )
            topk_ids, topk_w = topk_ids_8[0:1], topk_w_8[0:1]
        else:
            x_ffn_8 = None
            x_ffn_masked, valid_tok_moe = mask_padded_moe_tokens(x_ffn, valid_batch, valid_tok_mask)
            x_router_flat = x_ffn.reshape(n_tok, HIDDEN_SIZE)
            x_flat = x_ffn_masked.reshape(n_tok, HIDDEN_SIZE)
            _rw_sc_kw = {"router_w_sc": router_w_sc_stack} if router_w_sc_stack is not None else {}
            topk_ids, topk_w = router_matmul_sigmoid_topk_pallas_v3(
                x_router_flat,
                router_w_stack,
                router_b_stack,
                valid_tok=valid_tok_moe,
                layer_idx=jnp.int32(router_l_idx),
                topk=NUM_EXPERTS_PER_TOK,
                route_scale=route_scale,
                invalid_expert_id=-1,
                **_rw_sc_kw,
            )

        if post_conv_is_sharded:
            moe_axis = None
        else:
            moe_axis = "tp" if (ici_wire_mode == "bf16" or (ici_wire_mode == "auto" and n_tok < 32)) else None
        if isinstance(moe_w, MixedW3W4TP4ExpertWeights):
            moe_raw = moe_tp4_mixed_w3w4_stacked_forward(
                x_flat, topk_ids, topk_w, moe_w,
                layer_idx=jnp.int32(il),
                group_size_w4=group_size,
                max_tiles=moe_max_tiles,
                axis_name=moe_axis,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                x_padded8=x_ffn_8,
                return_padded8=use_fused_post_conv_m1,
            )
        elif isinstance(moe_w, W4A8TP4ExpertWeights):
            moe_raw = moe_tp4_w4a8_forward(
                x_flat, topk_ids, topk_w, moe_w,
                layer_idx=jnp.int32(il),
                group_size=group_size,
                max_tiles=moe_max_tiles,
                axis_name=moe_axis,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                x_padded8=x_ffn_8,
                return_padded8=use_fused_post_conv_m1,
            )
        else:
            moe_raw = moe_ep4_w4a8_forward(
                x_flat, topk_ids, topk_w, moe_w,
                chip_rank=rank,
                layer_idx=jnp.int32(il),
                group_size=group_size,
                max_tiles=moe_max_tiles,
                axis_name=moe_axis,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                # Real v5p-8 sweep: fused FFN wins at n_tok==1 (B=1 plain), while split_q2(bk=2304,bn=2304)
                # beats fused FFN by -3.93 ms at B=1 verify-8 (n_tok=8) and -7.22 ms at B=2 verify-8 (n_tok=16)!
                prefer_fused_ffn=(n_tok == 1),
            )

        if collect_moe_calib:
            e_tot_cal = int(router_b_stack.shape[-1])
            safe_ids_cal = jnp.where(
                (topk_ids >= 0) & (topk_ids < e_tot_cal),
                topk_ids,
                jnp.int32(e_tot_cal),
            ).reshape(-1)
            rc_cal = jnp.bincount(safe_ids_cal, length=e_tot_cal + 1)[:e_tot_cal].astype(jnp.int32)
            # Collect shard-local down-projection intermediate Gram (I_loc, I_loc) per chip (#19).
            if isinstance(moe_w, W4A8TP4ExpertWeights):
                from torad_tpu.kernels.moe.w3_reference import _unpack_tp4_gu_cols_ref
                from torad_tpu.kernels.moe.w4a8 import situ_activation

                i_loc_cal = int(moe_w.w_dn_i4.shape[2])
                n_gu_cal = 2 * i_loc_cal
                n_g_gu_cal = HIDDEN_SIZE // group_size
                k_top_cal = int(topk_ids.shape[1])
                n_sub_cal = min(n_tok, 64)
                sub_idx = jnp.linspace(0, max(n_tok - 1, 0), n_sub_cal).astype(jnp.int32)
                x_sub = x_flat[sub_idx].astype(jnp.float32)  # (n_sub, K)
                ids_sub = topk_ids[sub_idx]                   # (n_sub, k_top)

                def _accum_mid_gram(h_acc, step_i):
                    ids_t = ids_sub[step_i]
                    v_t = (ids_t >= 0) & (ids_t < e_tot_cal)
                    safe_t = jnp.clip(ids_t, 0, e_tot_cal - 1)
                    w_e = moe_w.w_gu_i4[il, safe_t].astype(jnp.float32).reshape(
                        k_top_cal, n_g_gu_cal, group_size, n_gu_cal
                    )
                    s_e = moe_w.w_gu_sc[il, safe_t, :n_g_gu_cal, :].astype(jnp.float32)
                    xg_t = x_sub[step_i].reshape(n_g_gu_cal, group_size)
                    gu_e = jnp.sum(jnp.einsum("gk,egkn->egn", xg_t, w_e) * s_e, axis=1)
                    g_e, u_e = _unpack_tp4_gu_cols_ref(gu_e, i_loc_cal)
                    mid_e = situ_activation(
                        g_e, u_e, beta=situ_beta, linear_beta=situ_linear_beta
                    ).astype(jnp.float32)
                    mid_e = jnp.where(v_t[:, None], mid_e, jnp.float32(0.0))
                    h_acc = h_acc + jnp.einsum("ei,ej->ij", mid_e, mid_e)
                    return h_acc, None

                h_mid_cal, _ = jax.lax.scan(
                    _accum_mid_gram,
                    jnp.zeros((i_loc_cal, i_loc_cal), dtype=jnp.float32),
                    jnp.arange(n_sub_cal, dtype=jnp.int32),
                )
            else:
                h_mid_cal = jnp.zeros((1, 1), dtype=jnp.float32)
            calib_pkt = (x_flat.astype(jnp.bfloat16), rc_cal, h_mid_cal)
        else:
            calib_pkt = None

        if use_fused_post_conv_m1:
            assert cfp_b_8 is not None
            if moe_axis is None:
                moe_raw = _psum_tp(moe_raw)
            cur_next, fp_win_8 = post_conv_res_m1_pallas_v3(
                res_ffn,
                moe_raw,
                cfp_b_8,
                ffn_pconv_stack,
                layer_idx=jnp.int32(il),
                w_idx=jnp.int32(router_l_idx),
                add_residual=True,
            )
            return cur_next, fp_win_8[0:3][None, :, :], calib_pkt

        if use_fused_post_conv_q8:
            assert cfp_b_8 is not None
            if moe_axis is None:
                moe_raw = _psum_tp(moe_raw)
            moe_out = moe_raw.reshape(bsz, q_len, HIDDEN_SIZE).astype(jnp.bfloat16)
            ffn_pconv_8 = (
                ffn_pconv_stack
                if ffn_pconv_stack.shape[-2] == 8
                else jnp.pad(jnp.swapaxes(ffn_pconv_stack.astype(jnp.float32), 1, 2), ((0, 0), (0, 4), (0, 0)))
            )
            cur_next = post_conv_res_q8_pallas_v3(
                res_ffn,
                moe_out,
                cfp_b_8,
                ffn_pconv_8,
                layer_idx=jnp.int32(il),
                w_idx=jnp.int32(router_l_idx),
                add_residual=True,
                return_past_out=False,
            )
            return cur_next, moe_out, calib_pkt

        ffn_pconv_w = ffn_pconv_stack[router_l_idx]
        past_fp = cfp_b[il]  # (B, 3, c_post) hoisted before loop!
        if post_conv_is_sharded:
            ffn_out, fp_win = psum_scatter_depthwise_conv_allgather_v3(
                moe_raw.reshape(bsz, q_len, HIDDEN_SIZE),
                past_fp,
                ffn_pconv_w,
                axis_name="tp",
                tp_size=tp_post,
            )
            fp_delta = _conv_out(fp_win)
        else:
            if moe_axis is None:
                moe_raw = _psum_tp(moe_raw)
            moe_out = moe_raw.reshape(bsz, q_len, HIDDEN_SIZE)
            ffn_out, _ = _short_conv_1d(moe_out, past_fp, ffn_pconv_w, None, return_window=False)
            fp_delta = _conv_delta_from_inputs(past_fp, moe_out)
        if pad_m1_to_8:
            assert row0_mask_8_f32 is not None
            cur_next = (
                (res_ffn.astype(jnp.float32) + ffn_out.reshape(1, HIDDEN_SIZE).astype(jnp.float32))
                * row0_mask_8_f32
            ).astype(jnp.bfloat16)
        else:
            cur_next = (res_ffn.astype(jnp.float32) + ffn_out.astype(jnp.float32)).astype(jnp.bfloat16)
        return cur_next, fp_delta, calib_pkt

    # ---- SWA layer body (runs 5 times per AttnRes block; tiny carry!) ----
    def _swa_layer(carry, sub_idx):
        cur_x, blocks_n, n_blks, blk_idx = carry
        swa_i = blk_idx * 5 + sub_idx
        il = blk_idx * 6 + sub_idx
        res = cur_x

        # Single-pass VMEM AttnRes #1 + RMSNorm (static False on layer 0 -> 0 blocks DMA; static True on 1..39!)
        has_ar_arg = (
            (swa_i > 0)
            if (isinstance(swa_i, int) and num_layers == NUM_LAYERS)
            else swa_w.has_attn_res[swa_i]
        )
        inp = attn_res_mix_norm_v3(
            blocks_n, n_blks, cur_x,
            swa_w.attn_res_query[swa_i],
            swa_w.attn_norm[swa_i],
            has_attn_res=has_ar_arg,
            eps=RMS_NORM_EPS,
            squeeze_single=True,
        )

        # Fused SWA Pallas W8A8 Mega-GEMM (fixes XLA 409 GB/s M=8..192 cliff; 0-pad at M=1 & M=8!)
        swa_i_arr = jnp.int32(swa_i)
        qkvgr_raw = w8a8_dense_pallas_v3(inp, swa_w.w_qkvgr_i8, swa_w.w_qkvgr_sc, layer_idx=swa_i_arr)

        if use_fused_swa_m1:
            # End-to-end Dual-TC VMEM-fused SWA prologue + ring attention + gating (`w_qkvgr -> w_o` with 0 XLA glue!)
            assert (
                ck_b_8 is not None and cv_b_8 is not None
                and swa_q_clip_8 is not None and swa_rel_clip_8 is not None
                and swa_rev_t_all is not None
                and swa_ks_slot_8 is not None and swa_vs_slot_8 is not None
                and swa_valid_f32_hoisted is not None
            )
            gated, kq_8, vq_8, kv_sc_8, k_win_8, v_win_8 = swa_fused_m1_pallas_v3(
                qkvgr_raw,
                ck_b_8,
                cv_b_8,
                swa_w.k_conv,
                swa_w.v_conv,
                swa_q_clip_8,
                swa_rel_clip_8,
                swa_rev_t_all,
                swa_kr_ro,
                swa_vr_ro,
                swa_ks_slot_8,
                swa_vs_slot_8,
                swa_valid_f32_hoisted,
                q_positions,
                swa_idx=swa_i_arr,
                layer_idx=jnp.int32(il),
                slot_id=slot_ids[0],
                qk_clip=qk_clip,
                rel_clip_thr=rel_clip_thr,
                rms_norm_eps=RMS_NORM_EPS,
            )
            kq_t = kq_8[:, 0:1, :][None, :, :, :]  # (1, 2, 1, 128) int8
            vq_t = vq_8[:, 0:1, :][None, :, :, :]  # (1, 2, 1, 128) int8
            ks_t = kv_sc_8[:, 0:1, 0][None, :, :]  # (1, 2, 1) bf16
            vs_t = kv_sc_8[:, 0:1, 1][None, :, :]  # (1, 2, 1) bf16
            k_conv_delta = k_win_8[0:3][None, :, :]  # (1, 3, 256) bf16
            v_conv_delta = v_win_8[0:3][None, :, :]  # (1, 3, 256) bf16
            o_loc_raw = w8a8_dense_pallas_v3(gated, swa_w.w_o_i8, swa_w.w_o_sc, layer_idx=swa_i_arr)  # (8, D)
            o_loc = o_loc_raw[0:1].reshape(1, 1, HIDDEN_SIZE) if (not use_fused_post_conv_m1) else o_loc_raw
        elif use_fused_swa_q8:
            # End-to-end Dual-TC VMEM-fused SWA Verify-8 (`w_qkvgr -> w_o` with 0 XLA prologue/gather glue!)
            assert (
                ck_b_8 is not None and cv_b_8 is not None
                and swa_q_clip_8 is not None and swa_rel_clip_8 is not None
                and swa_rev_t_all is not None
                and swa_ks_slot_8 is not None and swa_vs_slot_8 is not None
                and swa_valid_8_bf16 is not None and swa_qp0_mod_w is not None
            )
            gated, kq_t, vq_t, ks_t, vs_t = swa_fused_q8_pallas_v3(
                qkvgr_raw,
                ck_b_8,
                cv_b_8,
                swa_w.k_conv,
                swa_w.v_conv,
                swa_q_clip_8,
                swa_rel_clip_8,
                swa_rev_t_all,
                swa_kr_ro,
                swa_vr_ro,
                swa_ks_slot_8,
                swa_vs_slot_8,
                swa_valid_8_bf16,
                slot_ids,
                swa_qp0_mod_w,
                swa_idx=swa_i_arr,
                layer_idx=jnp.int32(il),
                qk_clip=qk_clip,
                rel_clip_thr=rel_clip_thr,
                rms_norm_eps=RMS_NORM_EPS,
                ks_indexed_by_slot=False,
            )
            k_conv_delta = qkvgr_raw[:, :, 3072:3328].astype(jnp.bfloat16)
            v_conv_delta = qkvgr_raw[:, :, 3328:3584].astype(jnp.bfloat16)
            o_loc = w8a8_dense_pallas_v3(gated, swa_w.w_o_i8, swa_w.w_o_sc, layer_idx=swa_i_arr)
        else:
            qkvgr = qkvgr_raw[0:1].reshape(1, 1, -1) if pad_m1_to_8 else qkvgr_raw
            if swa_w.w_qkvgr_i8.shape[-1] == SWA_QKVGRS_PADDED_COLS:
                q_p, g_p, k_p, v_p, r_p, sinks = split_swa_qkvgrs(qkvgr)
            else:
                q_p = qkvgr[..., 0:1536]
                g_p = qkvgr[..., 1536:3072]
                k_p = qkvgr[..., 3072:3328]
                v_p = qkvgr[..., 3328:3584]
                r_p = qkvgr[..., 3584:3776]
                inp_3d = inp[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else inp
                sinks = jnp.dot(inp_3d.astype(jnp.float32), swa_w.w_sink[swa_i].astype(jnp.float32)).astype(jnp.bfloat16)

            # K/V Static ShortConv (hoisted slot slices -> 0 per-layer gather_fusion!)
            past_k = ck_b[il]
            past_v = cv_b[il]
            k_c, _ = _short_conv_1d(k_p, past_k, swa_w.k_conv[swa_i], None, return_window=False)
            v_c, _ = _short_conv_1d(v_p, past_v, swa_w.v_conv[swa_i], None, return_window=False)
            k_conv_delta = _conv_delta_from_inputs(past_k, k_p)
            v_conv_delta = _conv_delta_from_inputs(past_v, v_p)

            # Q/K/R L2-clip & V gamma-free RMSNorm
            q_h = _l2_clip(q_p.reshape(bsz, q_len, 12, HEAD_DIM), swa_w.q_clip[swa_i], qk_clip)
            k_h = _l2_clip(k_c.reshape(bsz, q_len, 2, HEAD_DIM), None, qk_clip)
            v_h = _rms_norm(v_c.reshape(bsz, q_len, 2, HEAD_DIM), None, RMS_NORM_EPS)
            r_h = _l2_clip(r_p.reshape(bsz, q_len, 12, D_REL), swa_w.rel_clip[swa_i], rel_clip_thr)

            # Quantize K/V & pass strictly READ-ONLY 1024-slot prior ring + dequantized k_new/v_new!
            kq, ksc, vq, vsc = quantize_kv_tokens(k_h, v_h, dtype=jnp.int8)  # (B, Q, 2, 128), (B, Q, 2)
            k_new_q = kq.astype(jnp.bfloat16) * ksc.astype(jnp.bfloat16)[..., None]  # (B, Q, 2, 128) bf16
            v_new_q = vq.astype(jnp.bfloat16) * vsc.astype(jnp.bfloat16)[..., None]  # (B, Q, 2, 128) bf16
            if trim_swa_kv_in_layer:
                assert swa_win_start is not None
                if bsz == 1:
                    _ws0 = swa_win_start[0]
                    kq_s = jax.lax.dynamic_slice_in_dim(kq, _ws0, swa_ring_size_cur, axis=1)
                    vq_s = jax.lax.dynamic_slice_in_dim(vq, _ws0, swa_ring_size_cur, axis=1)
                    ksc_s = jax.lax.dynamic_slice_in_dim(ksc, _ws0, swa_ring_size_cur, axis=1)
                    vsc_s = jax.lax.dynamic_slice_in_dim(vsc, _ws0, swa_ring_size_cur, axis=1)
                else:
                    _sl_swa_kv = jax.vmap(
                        lambda a, ws: jax.lax.dynamic_slice_in_dim(a, ws, swa_ring_size_cur, axis=0),
                        in_axes=(0, 0),
                        out_axes=0,
                    )
                    kq_s = _sl_swa_kv(kq, swa_win_start)
                    vq_s = _sl_swa_kv(vq, swa_win_start)
                    ksc_s = _sl_swa_kv(ksc, swa_win_start)
                    vsc_s = _sl_swa_kv(vsc, swa_win_start)
            else:
                kq_s, vq_s, ksc_s, vsc_s = kq, vq, ksc, vsc
            kq_t = kq_s.transpose(0, 2, 1, 3)  # (B, 2, swa_delta_q_len, 128)
            vq_t = vq_s.transpose(0, 2, 1, 3)
            ks_t = ksc_s.transpose(0, 2, 1)    # (B, 2, swa_delta_q_len)
            vs_t = vsc_s.transpose(0, 2, 1)

            if pad_m1_to_8 and swa_kr_ro.shape[-2] == SLIDING_WINDOW_SIZE and swa_w.rel_bias.shape[1] == SLIDING_WINDOW_SIZE:
                gated = swa_ring_m1_pallas_v3(
                    q_h, r_h, sinks, swa_w.rel_bias[swa_i],
                    swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro, cur_ring_pos, q_positions,
                    k_new=k_new_q, v_new=v_new_q,
                    rbw_aligned=(swa_rbw_aligned_all[swa_i] if swa_rbw_aligned_all is not None else None),
                    valid_f32=swa_valid_f32_hoisted,
                    layer_idx=swa_i_arr,
                    slot_id=slot_ids[0],
                    rel_bias_rev_t=swa_rev_t_all,
                    gate=g_p,
                    return_padded8=True,
                )  # (8, 1536) bf16
                o_loc_raw = w8a8_dense_pallas_v3(gated, swa_w.w_o_i8, swa_w.w_o_sc, layer_idx=swa_i_arr)  # (8, D)
                o_loc = o_loc_raw[0:1].reshape(1, 1, HIDDEN_SIZE) if (not use_fused_post_conv_m1) else o_loc_raw
            else:
                kr_cur = swa_kr_ro[swa_i, slot_ids]  # (B, 2, 1024, 128) contiguous read-only HBM DMA!
                vr_cur = swa_vr_ro[swa_i, slot_ids]
                ks_cur = swa_ks_ro[swa_i, slot_ids]  # (B, 2, 1024)
                vs_cur = swa_vs_ro[swa_i, slot_ids]
                attn_out = swa_ring_attention_v3(
                    q_h, r_h, sinks, swa_w.rel_bias[swa_i],
                    kr_cur, vr_cur, ks_cur, vs_cur, cur_ring_pos, q_positions,
                    k_new=k_new_q, v_new=v_new_q,
                    rbw_aligned=(swa_rbw_aligned_all[swa_i] if swa_rbw_aligned_all is not None else None),
                    valid_f32=swa_valid_f32_hoisted,
                    ring_is_modulo=True,
                    n_valid_tokens=n_valid_tokens,
                    gate=g_p,
                )  # (B, Q, 12, 128) — fused VMEM sigmoid(gate)!
                gated = attn_out.reshape(bsz, q_len, 1536)
                o_loc = w8a8_dense_pallas_v3(gated, swa_w.w_o_i8, swa_w.w_o_sc, layer_idx=swa_i_arr)

        is_static_sub = isinstance(sub_idx, int)
        if use_fused_post_conv_m1 and is_static_sub:
            assert cap_b_8 is not None
            o_sum_8 = _psum_tp(o_loc)
            if sub_idx == 0:
                res_norm_1 = _rms_norm(res[0:1], None, RMS_NORM_EPS)[0]
                blocks_n = blocks_n.at[blk_idx].set(res_norm_1)
                n_blks = n_blks + 1
            cur_after_attn, ap_win_8 = post_conv_res_m1_pallas_v3(
                res,
                o_sum_8,
                cap_b_8,
                swa_w.attn_post_conv,
                layer_idx=jnp.int32(il),
                w_idx=swa_i_arr,
                add_residual=(sub_idx != 0),
            )
            ap_conv_delta = ap_win_8[0:3][None, :, :]
        elif use_fused_post_conv_q8:
            assert cap_b_8 is not None and swa_ap_w8 is not None
            o_sum = _psum_tp(o_loc).astype(jnp.bfloat16)
            ap_conv_delta = o_sum
            if is_static_sub:
                if sub_idx == 0:
                    res_norm = _rms_norm(res, None, RMS_NORM_EPS)
                    blocks_n = blocks_n.at[blk_idx].set(res_norm)
                    n_blks = n_blks + 1
                cur_after_attn = post_conv_res_q8_pallas_v3(
                    res,
                    o_sum,
                    cap_b_8,
                    swa_ap_w8,
                    layer_idx=jnp.int32(il),
                    w_idx=swa_i_arr,
                    add_residual=(sub_idx != 0),
                    return_past_out=False,
                )
            else:
                is_block_start = (sub_idx == 0)
                res_norm = _rms_norm(res, None, RMS_NORM_EPS)
                blocks_n = jnp.where(is_block_start, blocks_n.at[blk_idx].set(res_norm), blocks_n)
                n_blks = jnp.where(is_block_start, n_blks + 1, n_blks)
                o_conv = post_conv_res_q8_pallas_v3(
                    res,
                    o_sum,
                    cap_b_8,
                    swa_ap_w8,
                    layer_idx=jnp.int32(il),
                    w_idx=swa_i_arr,
                    add_residual=False,
                    return_past_out=False,
                )
                cur_after_attn = jnp.where(
                    is_block_start,
                    o_conv,
                    (res.astype(jnp.float32) + o_conv.astype(jnp.float32)).astype(jnp.bfloat16),
                )
        else:
            past_ap = cap_b[il]
            if post_conv_is_sharded:
                o_conv, ap_win = psum_scatter_depthwise_conv_allgather_v3(
                    o_loc.reshape(bsz, q_len, HIDDEN_SIZE),
                    past_ap,
                    swa_w.attn_post_conv[swa_i],
                    axis_name="tp",
                    tp_size=tp_post,
                )
                ap_conv_delta = _conv_out(ap_win)
            else:
                o_loc_1 = o_loc[0:1].reshape(1, 1, HIDDEN_SIZE) if (pad_m1_to_8 and o_loc.ndim == 2) else o_loc
                o_sum = _psum_tp(o_loc_1)
                o_conv, _ = _short_conv_1d(o_sum, past_ap, swa_w.attn_post_conv[swa_i], None, return_window=False)
                ap_conv_delta = _conv_delta_from_inputs(past_ap, o_sum)

            # Exact 6-layer block commit (`inkling2.cpp` L908-915):
            # sub_idx == 0 <=> il % 6 == 0: commit `res` onto `blocks_n[blk_idx]` & start new stream!
            # When `sub_idx` is a static Python int (unrolled 5-iter loop), dead RMSNorms & copies are elided!
            if is_static_sub:
                if sub_idx == 0:
                    if pad_m1_to_8:
                        assert row0_mask_8_f32 is not None
                        res_norm_1 = _rms_norm(res[0:1], None, RMS_NORM_EPS)[0]
                        blocks_n = blocks_n.at[blk_idx].set(res_norm_1)
                        cur_after_attn = (o_conv.reshape(1, HIDDEN_SIZE).astype(jnp.float32) * row0_mask_8_f32).astype(jnp.bfloat16)
                    else:
                        res_norm = _rms_norm(res, None, RMS_NORM_EPS)
                        blocks_n = blocks_n.at[blk_idx].set(res_norm)
                        cur_after_attn = o_conv
                    n_blks = n_blks + 1
                else:
                    if pad_m1_to_8:
                        assert row0_mask_8_f32 is not None
                        cur_after_attn = (
                            (res.astype(jnp.float32) + o_conv.reshape(1, HIDDEN_SIZE).astype(jnp.float32))
                            * row0_mask_8_f32
                        ).astype(jnp.bfloat16)
                    else:
                        cur_after_attn = (res.astype(jnp.float32) + o_conv.astype(jnp.float32)).astype(jnp.bfloat16)
            else:
                is_block_start = (sub_idx == 0)
                if pad_m1_to_8:
                    assert row0_mask_8_f32 is not None
                    res_norm_1 = _rms_norm(res[0:1], None, RMS_NORM_EPS)[0]
                    blocks_n = jnp.where(is_block_start, blocks_n.at[blk_idx].set(res_norm_1), blocks_n)
                else:
                    res_norm = _rms_norm(res, None, RMS_NORM_EPS)
                    blocks_n = jnp.where(is_block_start, blocks_n.at[blk_idx].set(res_norm), blocks_n)
                n_blks = jnp.where(is_block_start, n_blks + 1, n_blks)
                if pad_m1_to_8:
                    assert row0_mask_8_f32 is not None
                    o_conv_f32 = o_conv.reshape(1, HIDDEN_SIZE).astype(jnp.float32)
                    after_f32 = jnp.where(is_block_start, o_conv_f32, res.astype(jnp.float32) + o_conv_f32)
                    cur_after_attn = (after_f32 * row0_mask_8_f32).astype(jnp.bfloat16)
                else:
                    cur_after_attn = jnp.where(
                        is_block_start,
                        o_conv,
                        (res.astype(jnp.float32) + o_conv.astype(jnp.float32)).astype(jnp.bfloat16),
                    )

        # MoE FFN
        cur_next, fp_out, swa_cal = _run_moe_ffn(
            cur_after_attn, blocks_n, n_blks, il,
            swa_w.ffn_res_query[swa_i], swa_w.ffn_norm[swa_i],
            swa_w.router_w, swa_w.router_bias, swa_i, swa_w.ffn_post_conv,
            router_w_sc_stack=getattr(swa_w, "router_w_sc", None),
        )

        swa_delta = (kq_t, vq_t, ks_t, vs_t, k_conv_delta, v_conv_delta, ap_conv_delta, fp_out, swa_cal)
        return (cur_next, blocks_n, n_blks, blk_idx), swa_delta

    unroll_plan = choose_v3_scan_unroll(is_prefill, bsz, q_len, num_blocks)

    # ---- Outer 8-block scan: 5 SWA layers + 1 Global layer per block (icache-safe unroll!) ----
    def _attn_res_block(carry, blk_idx):
        cur_x, blocks_n, n_blks, taps_arr = carry

        # 1. Run 5 SWA layers (sub_idx = 0..4): static Python loop when swa_unroll==5 elides 32 dead RMSNorms!
        if unroll_plan.swa_unroll >= 5:
            swa_carry = (cur_x, blocks_n, n_blks, blk_idx)
            swa_delta_list = []
            for _sub in range(5):
                swa_carry, _sd = _swa_layer(swa_carry, _sub)
                swa_delta_list.append(_sd)
            cur_x, blocks_n, n_blks, _ = swa_carry
            swa_deltas = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *swa_delta_list)
        else:
            (cur_x, blocks_n, n_blks, _), swa_deltas = jax.lax.scan(
                _swa_layer,
                (cur_x, blocks_n, n_blks, blk_idx),
                jnp.arange(5, dtype=jnp.int32),
                unroll=unroll_plan.swa_unroll,
            )

        # 2. Capture DSpark target tap at entry to Global layer il = blk_idx*6 + 5
        # Target layers are [5, 11, 17, 23, 29, 35, 41] => blk_idx in 0..6!
        if compute_taps:
            tap_val = cur_x[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else cur_x
            if isinstance(blk_idx, int):
                if blk_idx < 7:
                    taps_arr = taps_arr.at[blk_idx].set(tap_val)
            else:
                taps_arr = jnp.where(
                    blk_idx < 7,
                    taps_arr.at[blk_idx].set(tap_val),
                    taps_arr,
                )

        # 3. Global layer (il = blk_idx*6 + 5): Single-pass 3-query VMEM AttnRes + 3 norms (0 B temp!)
        il = blk_idx * 6 + 5
        blk_idx_arr = jnp.int32(blk_idx)
        res = cur_x
        inp_qkv = attn_res_mix_norm_v3(
            blocks_n, n_blks, cur_x,
            glob_w.attn_res_query[blk_idx],
            jnp.stack(
                [glob_w.attn_q_norm[blk_idx], glob_w.attn_k_norm[blk_idx], glob_w.attn_v_norm[blk_idx]],
                axis=0,
            ),
            eps=RMS_NORM_EPS,
        )  # (3, 8, D) if pad_m1_to_8 else (3, B, Q, D)
        inp_q, inp_k, inp_v = inp_qkv[0], inp_qkv[1], inp_qkv[2]

        # Fused Global Q-branch Pallas W8A8 Mega-GEMM (`3328` w/ packed w_sink -> 0 extra GEMMs)
        qgr_raw = w8a8_dense_pallas_v3(inp_q, glob_w.w_qgr_i8, glob_w.w_qgr_sc, layer_idx=blk_idx_arr)
        qgr = qgr_raw[0:1].reshape(1, 1, -1) if pad_m1_to_8 else qgr_raw
        if glob_w.w_qgr_i8.shape[-1] == GLOB_QGRS_PADDED_COLS:
            q_p, g_p, r_p, sinks = split_glob_qgrs(qgr)
        else:
            q_p = qgr[..., 0:1536]
            g_p = qgr[..., 1536:3072]
            r_p = qgr[..., 3072:3264]
            inp_q_3d = inp_q[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else inp_q
            sinks = jnp.dot(inp_q_3d.astype(jnp.float32), glob_w.w_sink[blk_idx].astype(jnp.float32)).astype(jnp.bfloat16)

        # Fused Global K/V Pallas W8A8 GEMMs (eliminates 16 stacked-weight XLA gathers & quant/dequant chains/step)
        k_raw_p = w8a8_dense_pallas_v3(inp_k, glob_w.w_k_i8, glob_w.w_k_sc, layer_idx=blk_idx_arr)
        v_raw_p = w8a8_dense_pallas_v3(inp_v, glob_w.w_v_i8, glob_w.w_v_sc, layer_idx=blk_idx_arr)
        k_raw = k_raw_p[0:1].reshape(1, 1, -1) if pad_m1_to_8 else k_raw_p
        v_raw = v_raw_p[0:1].reshape(1, 1, -1) if pad_m1_to_8 else v_raw_p
        if glob_w.w_k_i8.shape[-1] == GLOB_KV_DYN_PADDED_COLS:
            k_p, k_dyn = split_glob_kv_dyn(k_raw)
            v_p, v_dyn = split_glob_kv_dyn(v_raw)
        else:
            inp_k_3d = inp_k[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else inp_k
            inp_v_3d = inp_v[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else inp_v
            k_p, v_p = k_raw, v_raw
            k_dyn = jnp.dot(inp_k_3d.astype(jnp.float32), glob_w.k_conv_proj[blk_idx].astype(jnp.float32)).reshape(
                bsz, q_len, 2, SCONV_KERNEL_SIZE
            )
            v_dyn = jnp.dot(inp_v_3d.astype(jnp.float32), glob_w.v_conv_proj[blk_idx].astype(jnp.float32)).reshape(
                bsz, q_len, 2, SCONV_KERNEL_SIZE
            )

        past_k = ck_b[il]
        past_v = cv_b[il]
        k_c, _ = _short_conv_1d(k_p, past_k, glob_w.k_conv[blk_idx], k_dyn, return_window=False)
        v_c, _ = _short_conv_1d(v_p, past_v, glob_w.v_conv[blk_idx], v_dyn, return_window=False)
        g_k_conv_delta = _conv_delta_from_inputs(past_k, k_p)
        g_v_conv_delta = _conv_delta_from_inputs(past_v, v_p)

        q_h = _l2_clip(q_p.reshape(bsz, q_len, 12, HEAD_DIM), glob_w.q_clip[blk_idx], qk_clip)
        k_h = _l2_clip(k_c.reshape(bsz, q_len, 2, HEAD_DIM), None, qk_clip)
        v_h = _rms_norm(v_c.reshape(bsz, q_len, 2, HEAD_DIM), None, RMS_NORM_EPS)
        r_h = _l2_clip(r_p.reshape(bsz, q_len, 12, D_REL), glob_w.rel_clip[blk_idx], rel_clip_thr)

        # Global log-scaling `tau`: 1 + alpha * log(max(1, (pos + 1) / floor))
        tau = 1.0 + log_scale_alpha * jnp.log(
            jnp.maximum((q_positions.astype(jnp.float32) + 1.0) / float(log_scale_floor), 1.0)
        )
        q_h = (q_h.astype(jnp.float32) * tau[:, :, None, None]).astype(jnp.bfloat16)
        r_h = (r_h.astype(jnp.float32) * tau[:, :, None, None]).astype(jnp.bfloat16)

        # Global KV quantization:
        #   - `hybrid_int4`: Near 2048-token unrotated INT8 ring + Far FWHT-INT4 (K & V + 5-pt MSE clip search)!
        #   - `k8v4_for`: Exact unrotated INT8 K + Frame-of-Reference (FoR) + H_128 FWHT-INT4 V!
        #   - `int4`: FWHT-rotated (q_h, k_h) + INT4 paged pool.
        #   - `int8`: lossless symmetric INT8 paged pool.
        if has_hybrid_near:
            assert (
                g_nkr_ro is not None
                and g_nvr_ro is not None
                and g_nks_ro is not None
                and g_nvs_ro is not None
                and g_nrp_ro is not None
            )
            q_for_far = fwht_rotate_128(q_h)
            gkq, gvq, gksc, gvsc = quantize_kv_fwht_native_int4_v3(
                k_h.reshape(n_tok, 2, HEAD_DIM),
                v_h.reshape(n_tok, 2, HEAD_DIM),
                rotate_k=True,
                rotate_v=True,
                mse_clip_search=True,
            )
            nkq, nksc, nvq, nvsc = quantize_kv_tokens(k_h, v_h, dtype=jnp.int8)
            k_new_q = nkq.astype(jnp.bfloat16) * nksc.astype(jnp.bfloat16)[..., None]
            v_new_q = nvq.astype(jnp.bfloat16) * nvsc.astype(jnp.bfloat16)[..., None]
            nkq_t = nkq.transpose(0, 2, 1, 3)  # (B, 2, Q, 128) int8
            nvq_t = nvq.transpose(0, 2, 1, 3)
            nks_t = nksc.transpose(0, 2, 1)    # (B, 2, Q) bf16
            nvs_t = nvsc.transpose(0, 2, 1)
            gvm_upd = jnp.zeros((1,), dtype=jnp.bfloat16)
        elif is_k8v4_for:
            assert g_vm_ro is not None
            q_for_far = q_h
            v_rot_f32 = fwht_rotate_128(v_h, dtype=jnp.float32)
            vm_tok, gvm_upd = _compute_k8v4_for_segment_means(
                g_vm_ro[blk_idx],
                v_h,
                write_phys_pages,
                write_page_offs,
                q_positions,
                block_tables,
                tok_mask_2d,
                v_rot_precomputed=v_rot_f32,
                fast_decode_cond=(not is_prefill),
            )
            gkq, gksc, gvq, gvsc, _ = quantize_kv_k8v4_for_v3(
                k_h.reshape(n_tok, 2, HEAD_DIM),
                v_h.reshape(n_tok, 2, HEAD_DIM),
                v_mean_rot=vm_tok.reshape(n_tok, 2, HEAD_DIM),
                compute_page_mean=False,
                mse_clip_search=True,
                v_rot_precomputed=v_rot_f32.reshape(n_tok, 2, HEAD_DIM),
            )
            k_new_q = (gkq.astype(jnp.bfloat16) * gksc.astype(jnp.bfloat16)[..., None]).reshape(
                bsz, q_len, 2, HEAD_DIM
            )
            if is_prefill:
                v_new_q = dequant_v_for_fwht_int4_v3(
                    gvq, gvsc, vm_tok.reshape(n_tok, 2, HEAD_DIM)
                ).reshape(bsz, q_len, 2, HEAD_DIM)
            else:
                v_new_q = (
                    gvq.astype(jnp.float32) * gvsc.astype(jnp.float32)[..., None]
                    + vm_tok.reshape(n_tok, 2, HEAD_DIM).astype(jnp.float32)
                ).astype(jnp.bfloat16).reshape(bsz, q_len, 2, HEAD_DIM)
            nkq_t = nvq_t = jnp.zeros((1,), dtype=jnp.int8)
            nks_t = nvs_t = jnp.zeros((1,), dtype=jnp.bfloat16)
        else:
            if g_kp_ro.dtype == jnp.int4:
                q_for_far = fwht_rotate_128(q_h)
                k_for_far = fwht_rotate_128(k_h)
            else:
                q_for_far = q_h
                k_for_far = k_h
            gkq, gksc, gvq, gvsc = quantize_kv_tokens(
                k_for_far.reshape(n_tok, 2, HEAD_DIM),
                v_h.reshape(n_tok, 2, HEAD_DIM),
                dtype=g_kp_ro.dtype,
            )
            k_new_q = (gkq.astype(jnp.bfloat16) * gksc.astype(jnp.bfloat16)[..., None]).reshape(
                bsz, q_len, 2, HEAD_DIM
            )
            v_new_q = (gvq.astype(jnp.bfloat16) * gvsc.astype(jnp.bfloat16)[..., None]).reshape(
                bsz, q_len, 2, HEAD_DIM
            )
            nkq_t = nvq_t = jnp.zeros((1,), dtype=jnp.int8)
            nks_t = nvs_t = jnp.zeros((1,), dtype=jnp.bfloat16)
            gvm_upd = jnp.zeros((1,), dtype=jnp.bfloat16)

        # Global Paged Attention (strictly read-only on 5D `g_kp_ro/g_vp_ro` + quantized `k_new_q/v_new_q`!)
        if is_prefill:
            _accepts_n_valid = _chunked_prefill_accepts_n_valid
            if bsz == 1:
                _nv_kw = (
                    {
                        "n_valid_tokens": (
                            n_valid_tokens[0]
                            if (n_valid_tokens is not None and getattr(n_valid_tokens, "ndim", 0) >= 1)
                            else n_valid_tokens
                        )
                    }
                    if _accepts_n_valid
                    else {}
                )
                attn_out_1 = chunked_prefill_attention_v3(
                    q_for_far[0], r_h[0], sinks[0], glob_w.rel_bias[blk_idx],
                    k_new_q[0], v_new_q[0],
                    g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro,
                    block_tables[0], q_positions[0, 0],
                    is_swa=False,
                    layer_idx=blk_idx_arr,
                    gate=g_p[0],
                    q_unrotated=(q_h[0] if has_hybrid_near else None),
                    unrotate_far_acc_fwht=has_hybrid_near,
                    v_means_rot=(g_vm_ro if is_k8v4_for else None),
                    v_is_fwht_rotated=is_k8v4_for,
                    near_k_ring=(g_nkr_ro[blk_idx, slot_ids[0]] if has_hybrid_near else None),
                    near_v_ring=(g_nvr_ro[blk_idx, slot_ids[0]] if has_hybrid_near else None),
                    near_k_sc=(g_nks_ro[blk_idx, slot_ids[0]] if has_hybrid_near else None),
                    near_v_sc=(g_nvs_ro[blk_idx, slot_ids[0]] if has_hybrid_near else None),
                    near_ring_pos=(g_nrp_ro[slot_ids[0]] if has_hybrid_near else None),
                    **_nv_kw,
                )
                attn_out = attn_out_1[None, ...]
            else:
                attn_rows = [
                    chunked_prefill_attention_v3(
                        q_for_far[_bi], r_h[_bi], sinks[_bi], glob_w.rel_bias[blk_idx],
                        k_new_q[_bi], v_new_q[_bi],
                        g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro,
                        block_tables[_bi], q_positions[_bi, 0],
                        is_swa=False,
                        layer_idx=blk_idx_arr,
                        gate=g_p[_bi],
                        q_unrotated=(q_h[_bi] if has_hybrid_near else None),
                        unrotate_far_acc_fwht=has_hybrid_near,
                        v_means_rot=(g_vm_ro if is_k8v4_for else None),
                        v_is_fwht_rotated=is_k8v4_for,
                        near_k_ring=(g_nkr_ro[blk_idx, slot_ids[_bi]] if has_hybrid_near else None),
                        near_v_ring=(g_nvr_ro[blk_idx, slot_ids[_bi]] if has_hybrid_near else None),
                        near_k_sc=(g_nks_ro[blk_idx, slot_ids[_bi]] if has_hybrid_near else None),
                        near_v_sc=(g_nvs_ro[blk_idx, slot_ids[_bi]] if has_hybrid_near else None),
                        near_ring_pos=(g_nrp_ro[slot_ids[_bi]] if has_hybrid_near else None),
                        **(
                            {
                                "n_valid_tokens": (
                                    n_valid_tokens[_bi]
                                    if (n_valid_tokens is not None and getattr(n_valid_tokens, "ndim", 0) >= 1)
                                    else n_valid_tokens
                                )
                            }
                            if _accepts_n_valid
                            else {}
                        ),
                    )
                    for _bi in range(bsz)
                ]
                attn_out = jnp.stack(attn_rows, axis=0)
        else:
            if (
                quest_top_k_pages is not None
                and quest_top_k_pages > 0
                and gkv.quest_k_min is not None
                and gkv.quest_k_max is not None
                and block_tables.shape[1] > quest_top_k_pages
            ):
                bt_far: jax.Array | None = select_layer_quest_block_tables_v3(
                    q_for_far,
                    QuestPageBoundsV3(k_min=gkv.quest_k_min, k_max=gkv.quest_k_max),
                    blk_idx_arr,
                    block_tables,
                    q_positions,
                    top_k_pages=quest_top_k_pages,
                    min_context_tokens=quest_min_context_tokens,
                    page_size=BLOCKSPEC_PAGE_SIZE,
                )
                sp_far: int | jax.Array = 0
            else:
                bt_far = None
                sp_far = shared_prefix_pages
            attn_out = global_paged_attention_v3(
                q_for_far, r_h, sinks, glob_w.rel_bias[blk_idx],
                g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro,
                block_tables, q_positions, seq_lens,
                k_new=k_new_q, v_new=v_new_q,
                layer_idx=blk_idx_arr,
                num_splits=global_num_splits,
                shared_prefix_pages=sp_far,
                gate=g_p,
                q_unrotated=(q_h if has_hybrid_near else None),
                unrotate_far_acc_fwht=has_hybrid_near,
                v_means_rot=(g_vm_ro if is_k8v4_for else None),
                v_is_fwht_rotated=is_k8v4_for,
                v_new_is_fwht_rotated=is_k8v4_for,
                near_k_ring=(g_nkr_ro[blk_idx, slot_ids] if has_hybrid_near else None),
                near_v_ring=(g_nvr_ro[blk_idx, slot_ids] if has_hybrid_near else None),
                near_k_sc=(g_nks_ro[blk_idx, slot_ids] if has_hybrid_near else None),
                near_v_sc=(g_nvs_ro[blk_idx, slot_ids] if has_hybrid_near else None),
                near_ring_pos=(g_nrp_ro[slot_ids] if has_hybrid_near else None),
                far_block_tables=bt_far,
            )

        gated = attn_out.reshape(bsz, q_len, 1536)
        if use_fused_post_conv_m1:
            assert cap_b_8 is not None
            gated_8 = jnp.pad(gated.reshape(1, 1536), ((0, 7), (0, 0)))
            o_loc_8 = w8a8_dense_pallas_v3(gated_8, glob_w.w_o_i8, glob_w.w_o_sc, layer_idx=blk_idx_arr)
            o_sum_8 = _psum_tp(o_loc_8)
            cur_after_attn, ap_win_8 = post_conv_res_m1_pallas_v3(
                res,
                o_sum_8,
                cap_b_8,
                glob_w.attn_post_conv,
                layer_idx=jnp.int32(il),
                w_idx=blk_idx_arr,
                add_residual=True,
            )
            g_ap_delta = ap_win_8[0:3][None, :, :]
        elif use_fused_post_conv_q8:
            assert cap_b_8 is not None and glob_ap_w8 is not None
            o_loc = w8a8_dense_pallas_v3(gated, glob_w.w_o_i8, glob_w.w_o_sc, layer_idx=blk_idx_arr)
            o_sum = _psum_tp(o_loc).astype(jnp.bfloat16)
            cur_after_attn = post_conv_res_q8_pallas_v3(
                res,
                o_sum,
                cap_b_8,
                glob_ap_w8,
                layer_idx=jnp.int32(il),
                w_idx=blk_idx_arr,
                add_residual=True,
                return_past_out=False,
            )
            g_ap_delta = o_sum
        else:
            o_loc = w8a8_dense_pallas_v3(gated, glob_w.w_o_i8, glob_w.w_o_sc, layer_idx=blk_idx_arr)

            past_ap = cap_b[il]
            if post_conv_is_sharded:
                o_conv, ap_win = psum_scatter_depthwise_conv_allgather_v3(
                    o_loc.reshape(bsz, q_len, HIDDEN_SIZE),
                    past_ap,
                    glob_w.attn_post_conv[blk_idx],
                    axis_name="tp",
                    tp_size=tp_post,
                )
                g_ap_delta = _conv_out(ap_win)
            else:
                o_sum = _psum_tp(o_loc)
                o_conv, _ = _short_conv_1d(o_sum, past_ap, glob_w.attn_post_conv[blk_idx], None, return_window=False)
                g_ap_delta = _conv_delta_from_inputs(past_ap, o_sum)

            if pad_m1_to_8:
                assert row0_mask_8_f32 is not None
                cur_after_attn = (
                    (res.astype(jnp.float32) + o_conv.reshape(1, HIDDEN_SIZE).astype(jnp.float32))
                    * row0_mask_8_f32
                ).astype(jnp.bfloat16)
            else:
                cur_after_attn = (res.astype(jnp.float32) + o_conv.astype(jnp.float32)).astype(jnp.bfloat16)

        cur_next, fp_out, glob_cal = _run_moe_ffn(
            cur_after_attn, blocks_n, n_blks, il,
            glob_w.ffn_res_query[blk_idx], glob_w.ffn_norm[blk_idx],
            glob_w.router_w, glob_w.router_bias, blk_idx, glob_w.ffn_post_conv,
            router_w_sc_stack=getattr(glob_w, "router_w_sc", None),
        )

        blk_delta = (
            swa_deltas,
            gkq, gvq, gksc, gvsc, gvm_upd,
            nkq_t, nvq_t, nks_t, nvs_t,
            g_k_conv_delta, g_v_conv_delta, g_ap_delta, fp_out, glob_cal,
        )
        return (cur_next, blocks_n, n_blks, taps_arr), blk_delta

    init_carry = (cur, blocks_normed, jnp.int32(0), taps)
    n_swa_layers = num_blocks * 5
    if unroll_plan.outer_unroll >= num_blocks:
        carry = init_carry
        blk_delta_list = []
        for _blk in range(num_blocks):
            carry, _bd = _attn_res_block(carry, _blk)
            blk_delta_list.append(_bd)
        final_carry = carry
        all_deltas = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *blk_delta_list)
    else:
        final_carry, all_deltas = jax.lax.scan(
            _attn_res_block,
            init_carry,
            jnp.arange(num_blocks, dtype=jnp.int32),
            unroll=unroll_plan.outer_unroll,
        )
    (
        all_swa_deltas,
        all_gkq, all_gvq, all_gksc, all_gvsc, all_gvm,
        all_nkq, all_nvq, all_nks, all_nvs,
        all_g_ck, all_g_cv, all_g_cap, all_g_cfp, all_glob_cal,
    ) = all_deltas
    (
        all_swa_kq, all_swa_vq, all_swa_ks, all_swa_vs,
        all_swa_ck, all_swa_cv, all_swa_cap, all_swa_cfp, all_swa_cal,
    ) = all_swa_deltas
    swa_kq_40 = all_swa_kq.reshape(n_swa_layers, bsz, 2, swa_delta_q_len, HEAD_DIM)
    swa_vq_40 = all_swa_vq.reshape(n_swa_layers, bsz, 2, swa_delta_q_len, HEAD_DIM)
    swa_ks_40 = all_swa_ks.reshape(n_swa_layers, bsz, 2, swa_delta_q_len)
    swa_vs_40 = all_swa_vs.reshape(n_swa_layers, bsz, 2, swa_delta_q_len)
    cur, blocks_normed, n_blks, taps = final_carry

    # ---- Donated in-place KV & ShortConv updates AFTER scan (zero read-before-write HBM gathers!) ----

    # 2) Hardware-calibrated in-place SWA 1024-token ring update (+ optional 2048-token Global Near INT8 ring):
    #    - Small decode (`n_tok <= 16`, B=1..2): aliased Pallas DMA (1.3-1.8x faster on v5p).
    #    - Batched decode / prefill (`n_tok > 16`): donated XLA scatter (+2ms at B=24, +44ms at Q=2048).
    if update_swa_slots:
        if n_tok <= 16 and not trim_swa_kv_in_layer:
            swa_kr, swa_vr, swa_ks, swa_vs, swa_ring_pos = update_swa_ring_v3(
                swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro,
                swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40,
                slot_ids, swa_qpos_scatter, swa_mask_scatter,
                swa_ring_pos=swa_ring_pos_ro,
            )
            if has_hybrid_near:
                assert (
                    g_nkr_ro is not None
                    and g_nvr_ro is not None
                    and g_nks_ro is not None
                    and g_nvs_ro is not None
                    and g_nrp_ro is not None
                )
                g_nkr, g_nvr, g_nks, g_nvs, g_nrp = update_swa_ring_v3(
                    g_nkr_ro, g_nvr_ro, g_nks_ro, g_nvs_ro,
                    all_nkq, all_nvq, all_nks, all_nvs,
                    slot_ids, q_positions, tok_mask_2d,
                    swa_ring_pos=g_nrp_ro,
                )
            else:
                g_nkr, g_nvr, g_nks, g_nvs, g_nrp = None, None, None, None, None
        else:
            swa_kr, swa_vr, swa_ks, swa_vs, swa_ring_pos = scatter_swa_ring_masked(
                swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro, swa_ring_pos_ro,
                swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40,
                slot_ids, swa_qpos_scatter, swa_mask_scatter,
                ring_size=swa_ring_size_cur,
            )
            if has_hybrid_near:
                assert (
                    g_nkr_ro is not None
                    and g_nvr_ro is not None
                    and g_nks_ro is not None
                    and g_nvs_ro is not None
                    and g_nrp_ro is not None
                )
                g_nkr, g_nvr, g_nks, g_nvs, g_nrp = scatter_swa_ring_masked(
                    g_nkr_ro, g_nvr_ro, g_nks_ro, g_nvs_ro, g_nrp_ro,
                    all_nkq, all_nvq, all_nks, all_nvs,
                    slot_ids, q_positions, tok_mask_2d,
                    ring_size=GLOBAL_NEAR_RING_SIZE,
                )
            else:
                g_nkr, g_nvr, g_nks, g_nvs, g_nrp = None, None, None, None, None
        swa_kv_deltas: tuple[Any, ...] | None = None
    else:
        swa_kr, swa_vr, swa_ks, swa_vs, swa_ring_pos = (
            swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro, swa_ring_pos_ro,
        )
        g_nkr, g_nvr, g_nks, g_nvs, g_nrp = (
            g_nkr_ro, g_nvr_ro, g_nks_ro, g_nvs_ro, g_nrp_ro,
        )
        if has_hybrid_near:
            swa_kv_deltas = (
                swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40,
                all_nkq, all_nvq, all_nks, all_nvs,
            )
        else:
            swa_kv_deltas = (swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40)

    # 3) ShortConv updates:
    #    - Verify-8 (`save_conv_win=True`): return compact `CompactVerifyConvRingV3` (eliminates `986.6 MB` concat!)
    #    - Prefill / Plain Q=1 (`save_conv_win=False`): O(B) aliased Pallas slot update (`0 B` temp!)
    ck_h: jax.Array | CompactVerifyConvRingV3
    cv_h: jax.Array | CompactVerifyConvRingV3
    cap_h: jax.Array | CompactVerifyConvRingV3
    cfp_h: jax.Array | CompactVerifyConvRingV3
    if save_conv_win:
        ck_h = pack_compact_verify_conv_ring_v3(all_swa_ck, all_g_ck, q_len=q_len, has_past_prefix=False)
        cv_h = pack_compact_verify_conv_ring_v3(all_swa_cv, all_g_cv, q_len=q_len, has_past_prefix=False)
        cap_h = pack_compact_verify_conv_ring_v3(all_swa_cap, all_g_cap, q_len=q_len, has_past_prefix=False)
        cfp_h = pack_compact_verify_conv_ring_v3(all_swa_cfp, all_g_cfp, q_len=q_len, has_past_prefix=False)
        ck, cv, cap, cfp = ck_ro, cv_ro, cap_ro, cfp_ro
    else:
        ck_arr = jnp.concatenate([all_swa_ck, all_g_ck[:, None, ...]], axis=1).reshape(num_layers, bsz, 3, 256)
        cv_arr = jnp.concatenate([all_swa_cv, all_g_cv[:, None, ...]], axis=1).reshape(num_layers, bsz, 3, 256)
        cap_arr = jnp.concatenate([all_swa_cap, all_g_cap[:, None, ...]], axis=1).reshape(num_layers, bsz, 3, c_post)
        cfp_arr = jnp.concatenate([all_swa_cfp, all_g_cfp[:, None, ...]], axis=1).reshape(num_layers, bsz, 3, c_post)
        ck_h, cv_h, cap_h, cfp_h = ck_arr, cv_arr, cap_arr, cfp_arr
        if update_conv_slots:
            ck = update_shortconv_slots_v3(ck_ro, slot_ids, ck_arr, valid_batch)
            cv = update_shortconv_slots_v3(cv_ro, slot_ids, cv_arr, valid_batch)
            cap = update_shortconv_slots_v3(cap_ro, slot_ids, cap_arr, valid_batch)
            cfp = update_shortconv_slots_v3(cfp_ro, slot_ids, cfp_arr, valid_batch)
        else:
            ck, cv, cap, cfp = ck_ro, cv_ro, cap_ro, cfp_ro

    def _pick_last_tok(arr: jax.Array) -> jax.Array:
        if n_valid_tokens is not None:
            return extract_last_valid_hidden(arr, n_valid_tokens)
        return arr[..., -1:, :]

    # 4. Final output_res_query mix + output_norm + tap[7] + W8A8 vocab-sharded lm_head + softcap(30.0)
    if logits_mode == "none":
        # Non-final prefill chunk: skip lm_head, softcap, greedy argmax, & top_k completely!
        if compute_taps:
            cur_out = attn_res_mix_norm_v3(
                blocks_normed, n_blks, cur, output_res_query, output_norm,
                eps=RMS_NORM_EPS, squeeze_single=True,
            )  # (B, Q, D), 0 B temp!
            cur_out_3d = cur_out[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else cur_out
            taps = taps.at[7].set(cur_out_3d)
        greedy_ids = jnp.zeros((bsz, 1), dtype=jnp.int32)
        top_vals = None
        top_ids = None
        logits_loc_out = None
    else:
        if logits_mode == "last":
            if compute_taps:
                cur_out = attn_res_mix_norm_v3(
                    blocks_normed, n_blks, cur, output_res_query, output_norm,
                    eps=RMS_NORM_EPS, squeeze_single=True,
                )
                cur_out_3d = cur_out[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else cur_out
                taps = taps.at[7].set(cur_out_3d)
                h_for_logits = _pick_last_tok(cur_out_3d)  # (B, 1, D)
            else:
                # Slice last valid token BEFORE output_res_query & output_norm (up to 2048x less work!)
                if pad_m1_to_8:
                    cur_out = attn_res_mix_norm_v3(
                        blocks_normed, n_blks, cur, output_res_query, output_norm,
                        eps=RMS_NORM_EPS, squeeze_single=True,
                    )
                    h_for_logits = cur_out[0:1].reshape(1, 1, HIDDEN_SIZE)
                else:
                    cur_last = _pick_last_tok(cur)
                    blocks_last = _pick_last_tok(blocks_normed)
                    h_for_logits = attn_res_mix_norm_v3(
                        blocks_last, n_blks, cur_last, output_res_query, output_norm,
                        eps=RMS_NORM_EPS, squeeze_single=True,
                    )
        else:
            cur_out = attn_res_mix_norm_v3(
                blocks_normed, n_blks, cur, output_res_query, output_norm,
                eps=RMS_NORM_EPS, squeeze_single=True,
            )
            cur_out_3d = cur_out[0:1].reshape(1, 1, HIDDEN_SIZE) if pad_m1_to_8 else cur_out
            if compute_taps:
                taps = taps.at[7].set(cur_out_3d)
            h_for_logits = cur_out_3d

        logits_loc = _w8a8_dense_linear_f32(h_for_logits, lm_head_i8, lm_head_sc)  # (B, Q_out, V_loc) f32
        global_v = rank * v_loc + jnp.arange(v_loc, dtype=jnp.int32)
        raw_valid_v = global_v[None, None, :] < unpadded_vocab_size
        # tanh would otherwise turn +/-Inf into ordinary capped logits; finite inputs stay finite after tanh.
        loc_nonfinite = jnp.any(raw_valid_v & (~jnp.isfinite(logits_loc)), axis=-1)
        if final_logit_softcapping > 0.0:
            logits_loc = final_logit_softcapping * jnp.tanh(logits_loc / final_logit_softcapping)
        logits_loc = jnp.where(raw_valid_v, logits_loc, NEG_INF)

        # Fast on-device greedy argmax across chips (skipped when full_vocab Gumbel sampler runs directly!)
        if compute_greedy:
            # Carry the fault in the existing packed gather; no extra collective.
            loc_max_val = jnp.where(loc_nonfinite, jnp.float32(jnp.nan), jnp.max(logits_loc, axis=-1))
            loc_max_id = rank * v_loc + jnp.argmax(logits_loc, axis=-1).astype(jnp.int32)
            all_vals, all_ids = all_gather_f32_i32_tp(loc_max_val, loc_max_id, axis_name="tp", axis=-1)
            best_chip = jnp.argmax(all_vals, axis=-1)
            greedy_ids = jnp.take_along_axis(all_ids, best_chip[..., None], axis=-1)[..., 0]  # (B, Q_out)
            any_nonfinite = jnp.any(~jnp.isfinite(all_vals), axis=-1)
            greedy_ids = jnp.where(any_nonfinite, jnp.int32(LIVE_NAN_TOKEN_SENTINEL), greedy_ids)
        else:
            greedy_ids = jnp.zeros((bsz, logits_loc.shape[1]), dtype=jnp.int32)

        # Top-64 per chip -> single bitcast tiled gather `(B, Q_out, 64 * C)` for top-p sampling!
        if compute_topk and not return_logits_loc:
            k_cand = min(64, v_loc)
            top_v_loc, top_i_loc = jax.lax.top_k(logits_loc, k_cand)                           # (B, Q_out, k_cand)
            top_v_loc = jnp.where(loc_nonfinite[..., None], jnp.float32(jnp.nan), top_v_loc)
            top_i_glob = rank * v_loc + top_i_loc.astype(jnp.int32)
            top_vals, top_ids = all_gather_f32_i32_tp(
                top_v_loc, top_i_glob, axis_name="tp", axis=-1, tiled=True
            )
        else:
            top_vals = None
            top_ids = None

        if return_logits_loc and not compute_greedy:
            # Plain full-vocab sampling owns the only gather in this mode.
            logits_loc = jnp.where(raw_valid_v & loc_nonfinite[..., None], jnp.float32(jnp.nan), logits_loc)
        logits_loc_out = logits_loc if return_logits_loc else None

    # Verify normally writes tentative paged KV before acceptance. Unlike a
    # rejected draft, a corrupt row will not have a next step to overwrite it.
    global_write_mask = tok_mask_2d
    if not update_swa_slots and not update_conv_slots and compute_greedy and logits_mode == "all":
        row_nonfinite = jnp.any((greedy_ids < 0) & tok_mask_2d, axis=-1)
        global_write_mask = tok_mask_2d & (~row_nonfinite[:, None])

    # 1) Hardware-calibrated in-place Global KV pool update:
    #    - Decode / verify-8 (`n_tok <= 256`): aliased Pallas DMA (wins t=1..192 on TPU v5p).
    #    - Large chunked prefill (`n_tok > 256`): donated XLA bulk scatter (+4.6ms faster at Q=2048).
    if n_tok <= 256:
        g_kp, g_vp, g_ks, g_vs = update_global_kv_pages_v3(
            g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro,
            all_gkq, all_gvq,
            write_phys_pages, write_page_offs, global_write_mask,
            k_new_sc=all_gksc, v_new_sc=all_gvsc,
        )
    else:
        g_kp, g_vp, g_ks, g_vs = scatter_global_kv_masked(
            g_kp_ro, g_vp_ro, g_ks_ro, g_vs_ro,
            all_gkq, all_gvq, all_gksc, all_gvsc,
            write_phys_pages, write_page_offs, global_write_mask,
        )

    if gkv.quest_k_min is not None and gkv.quest_k_max is not None:
        q_bounds = QuestPageBoundsV3(k_min=gkv.quest_k_min, k_max=gkv.quest_k_max)
        for _gl_i in range(num_blocks):
            q_bounds = update_quest_page_bounds_scatter_v3(
                q_bounds,
                _gl_i,
                all_gkq[_gl_i],
                write_phys_pages,
                valid_mask=global_write_mask,
                k_scale=all_gksc[_gl_i],
            )
        new_q_kmin, new_q_kmax = q_bounds.k_min, q_bounds.k_max
    else:
        new_q_kmin, new_q_kmax = None, None

    if is_k8v4_for:
        assert g_vm_ro is not None
        g_vm: jax.Array | None = _scatter_k8v4_for_segment_means(
            g_vm_ro, all_gvm, write_phys_pages, write_page_offs, global_write_mask,
            fast_decode_cond=(not is_prefill),
        )
    else:
        g_vm = None

    new_gkv = GlobalKVPoolV3(
        k_pages=g_kp,
        v_pages=g_vp,
        k_scales=g_ks,
        v_scales=g_vs,
        near_k_ring=g_nkr,
        near_v_ring=g_nvr,
        near_k_sc=g_nks,
        near_v_sc=g_nvs,
        near_ring_pos=g_nrp,
        quest_k_min=new_q_kmin,
        quest_k_max=new_q_kmax,
        v_means_rot=g_vm,
    )
    new_slots = SessionSlotStatesV3(
        swa_k_ring=swa_kr, swa_v_ring=swa_vr, swa_k_sc=swa_ks, swa_v_sc=swa_vs,
        swa_ring_pos=swa_ring_pos,
        conv_k=ck, conv_v=cv, conv_attn_post=cap, conv_ffn_post=cfp,
    )
    taps_ret = taps.transpose(1, 2, 0, 3) if compute_taps else taps
    if collect_moe_calib:
        swa_x_c, swa_rc_c, swa_hm_c = all_swa_cal
        glob_x_c, glob_rc_c, glob_hm_c = all_glob_cal
        all_x_48 = jnp.concatenate([swa_x_c, glob_x_c[:, None, ...]], axis=1).reshape(num_layers, n_tok, HIDDEN_SIZE)
        all_rc_48 = jnp.concatenate([swa_rc_c, glob_rc_c[:, None, ...]], axis=1).reshape(num_layers, -1)
        hm_dim = int(glob_hm_c.shape[-1])
        all_hm_48 = jnp.concatenate([swa_hm_c, glob_hm_c[:, None, ...]], axis=1).reshape(num_layers, hm_dim, hm_dim)
        return (
            new_gkv, new_slots, greedy_ids, top_vals, top_ids,
            taps_ret, ck_h, cv_h, cap_h, cfp_h, swa_kv_deltas, logits_loc_out,
            all_x_48, all_rc_48, all_hm_48,
        )
    return (
        new_gkv, new_slots, greedy_ids, top_vals, top_ids,
        taps_ret, ck_h, cv_h, cap_h, cfp_h, swa_kv_deltas, logits_loc_out,
    )


def _make_sharded_forward_fn(
    mesh: Mesh,
    *,
    num_layers: int,
    group_size: int,
    log_scale_floor: int,
    log_scale_alpha: float,
    situ_beta: float,
    situ_linear_beta: float,
    qk_clip: float,
    rel_clip_thr: float,
    route_scale: float,
    final_logit_softcapping: float,
    unpadded_vocab_size: int,
    moe_max_tiles: int,
    is_prefill: bool,
    global_num_splits: int = 16,
    logits_mode: str = "all",
    compute_taps: bool = True,
    use_padded_prefill: bool = False,
    ici_wire_mode: str = "bf16",
    has_vision: bool = False,
):
    """Build a compiled 4-chip `shard_map` forward pass for chunked prefill (`logits_mode`: 'all'|'last'|'none')."""
    if logits_mode not in ("all", "last", "none"):
        raise ValueError(f"Unsupported logits_mode={logits_mode!r}")
    num_blocks = num_layers // N_LAYERS_PER_ATTN_RES_BLOCK

    def _body_core(
        token_embd,
        token_embd_norm,
        output_res_query,
        output_norm,
        lm_head_i8,
        lm_head_sc,
        swa_w,
        glob_w,
        moe_w,
        gkv,
        slots,
        tok_ids,
        q_positions,
        slot_ids,
        valid_batch,
        block_tables,
        seq_lens,
        write_phys_pages,
        write_page_offs,
        valid_tok_mask=None,
        n_valid_tokens=None,
        vision_embd=None,
    ):
        v_loc = int(token_embd.shape[1])
        (
            new_gkv, new_slots, greedy_ids, top_vals, top_ids,
            taps_out, _, _, _, _, _, _,
        ) = _target_forward_core(
            token_embd[0],
            token_embd_norm[0],
            output_res_query[0],
            output_norm[0],
            lm_head_i8[0],
            lm_head_sc[0],
            jax.tree.map(lambda a: a[0], swa_w),
            jax.tree.map(lambda a: a[0], glob_w),
            jax.tree.map(lambda a: a[0], moe_w),
            jax.tree.map(lambda a: a[0], gkv),
            jax.tree.map(lambda a: a[0], slots),
            tok_ids,
            q_positions,
            slot_ids,
            valid_batch,
            block_tables,
            seq_lens,
            write_phys_pages,
            write_page_offs,
            num_blocks=num_blocks,
            num_layers=num_layers,
            v_loc=v_loc,
            group_size=group_size,
            log_scale_floor=log_scale_floor,
            log_scale_alpha=log_scale_alpha,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            qk_clip=qk_clip,
            rel_clip_thr=rel_clip_thr,
            route_scale=route_scale,
            final_logit_softcapping=final_logit_softcapping,
            unpadded_vocab_size=unpadded_vocab_size,
            moe_max_tiles=moe_max_tiles,
            is_prefill=is_prefill,
            global_num_splits=global_num_splits,
            compute_topk=(logits_mode != "none"),
            logits_mode=logits_mode,
            compute_taps=compute_taps,
            update_conv_slots=True,
            update_swa_slots=True,
            valid_tok_mask=valid_tok_mask,
            n_valid_tokens=n_valid_tokens,
            ici_wire_mode=ici_wire_mode,
            vision_embd=vision_embd,
        )
        taps_ret = taps_out if compute_taps else jnp.zeros((1,), dtype=jnp.bfloat16)
        if logits_mode == "none":
            return (
                jax.tree.map(lambda a: a[None, ...], new_gkv),
                jax.tree.map(lambda a: a[None, ...], new_slots),
                greedy_ids,
                taps_ret,
            )
        return (
            jax.tree.map(lambda a: a[None, ...], new_gkv),
            jax.tree.map(lambda a: a[None, ...], new_slots),
            greedy_ids,
            top_vals,
            top_ids,
            taps_ret,
        )

    sharded_spec = P("tp")
    rep_spec = P()
    base_in_specs = (
        sharded_spec, sharded_spec, sharded_spec, sharded_spec, sharded_spec, sharded_spec,
        sharded_spec, sharded_spec, sharded_spec,
        sharded_spec, sharded_spec,
        rep_spec, rep_spec, rep_spec, rep_spec, rep_spec, rep_spec, rep_spec, rep_spec,
    )
    in_specs: tuple[P, ...] = base_in_specs + (rep_spec, rep_spec) if use_padded_prefill else base_in_specs
    if has_vision:
        in_specs = in_specs + (rep_spec,)
    out_specs: tuple[Any, ...]
    if logits_mode == "none":
        out_specs = (sharded_spec, sharded_spec, rep_spec, rep_spec)
    else:
        out_specs = (sharded_spec, sharded_spec, rep_spec, rep_spec, rep_spec, rep_spec)

    if use_padded_prefill and has_vision:
        def _body_padded_vision(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w, gkv, slots,
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
            valid_tok_mask, n_valid_tokens, vision_embd,
        ):
            return _body_core(
                token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
                swa_w, glob_w, moe_w, gkv, slots,
                tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
                valid_tok_mask=valid_tok_mask, n_valid_tokens=n_valid_tokens, vision_embd=vision_embd,
            )

        return jax.jit(
            jax.shard_map(_body_padded_vision, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
            donate_argnums=(9, 10),
        )

    if use_padded_prefill:
        def _body_padded(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w, gkv, slots,
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
            valid_tok_mask, n_valid_tokens,
        ):
            return _body_core(
                token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
                swa_w, glob_w, moe_w, gkv, slots,
                tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
                valid_tok_mask=valid_tok_mask, n_valid_tokens=n_valid_tokens,
            )

        return jax.jit(
            jax.shard_map(_body_padded, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
            donate_argnums=(9, 10),
        )

    if has_vision:
        def _body_vision(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w, gkv, slots,
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
            vision_embd,
        ):
            return _body_core(
                token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
                swa_w, glob_w, moe_w, gkv, slots,
                tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
                vision_embd=vision_embd,
            )

        return jax.jit(
            jax.shard_map(_body_vision, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
            donate_argnums=(9, 10),
        )

    def _body(
        token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
        swa_w, glob_w, moe_w, gkv, slots,
        tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
    ):
        return _body_core(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w, gkv, slots,
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens, write_phys_pages, write_page_offs,
        )

    return jax.jit(
        jax.shard_map(_body, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
        donate_argnums=(9, 10),
    )
