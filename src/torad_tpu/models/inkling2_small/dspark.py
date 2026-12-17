# cython: annotation_typing=False
"""Tuned DSpark drafter programs: commit target taps into the 5-layer KV cache and draft 7 tokens.

Both run inside the target-verify XLA step, so the drafter never syncs the host. Exact 5-layer
Tuned DSpark (`dspark_fuse`, `dflare_norm`, ctx K/V with NeoX RoPE, bidirectional 8-token block
attention, 7-step recurrent Markov head with FP64-folded `lm_head`).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P

from torad_tpu.kernels.attention.common import LOG2E, NEG_INF
from torad_tpu.kernels.quantization.kv_tokens import quantize_kv_tokens
from torad_tpu.kernels.moe.w4a8 import w8a8_dense_pallas_v3
from torad_tpu.kernels.primitives.fused import (
    dspark_paged_two_way_attn_v3,
    dspark_qk_rms_rope_v3,
    dspark_rms_rope_v3,
    dspark_two_way_attn_v3,
)
from torad_tpu.kernels.primitives.router import update_global_kv_pages_v3
from torad_tpu.models.inkling2_small.loader.gguf_stream_loader import TunedDSparkWeightsV3
from torad_tpu.kernels.collectives.wire import ici_lowbit_psum_v3
from torad_tpu.kernels.collectives.gather import all_gather_f32_i32_tp
from torad_tpu.kernels.primitives.prefill import dspark_swa_ring_valid_mask, scatter_global_kv_masked
from torad_tpu.models.inkling2_small.config import HEAD_DIM, HIDDEN_SIZE, RMS_NORM_EPS, SLIDING_WINDOW_SIZE
from torad_tpu.models.inkling2_small.state import DSparkSlotKVStateV3
from torad_tpu.models.inkling2_small.numerics import _rms_norm, _w8a8_dense_linear_f32


_DSPARK_LOCAL_LAYERS: tuple[int, ...] = (0, 1, 3, 4)
_DSPARK_LOCAL_IDX: dict[int, int] = {0: 0, 1: 1, 3: 2, 4: 3}
_DSPARK_GLOBAL_LAYER: int = 2


# ---------------------------------------------------------------------------
# Compiled 4-Chip Tuned DSpark Commit & Draft-7 Functions
# ---------------------------------------------------------------------------
class _DSparkArraysV3(NamedTuple):
    """Pure-JAX array subset of `TunedDSparkWeightsV3` for clean `shard_map` tracing."""
    fuse_alpha: jax.Array
    dflare_norm: jax.Array
    attn_norm: jax.Array
    ffn_norm: jax.Array
    q_norm: jax.Array
    k_norm: jax.Array
    k_ctx_norm: jax.Array
    w_qkv_i8: jax.Array
    w_qkv_sc: jax.Array
    w_kv_ctx_i8: jax.Array
    w_kv_ctx_sc: jax.Array
    w_o_i8: jax.Array
    w_o_sc: jax.Array
    w_gate_up_i8: jax.Array
    w_gate_up_sc: jax.Array
    w_down_i8: jax.Array
    w_down_sc: jax.Array
    dspark_norm: jax.Array
    output_norm: jax.Array
    mask_embd: jax.Array
    markov_w1: jax.Array
    joint_proj_step_w: jax.Array
    joint_proj_ctx_w: jax.Array
    joint_proj_b: jax.Array
    fold_w: jax.Array
    fold_b: jax.Array


def _dspark_arrays(dw: TunedDSparkWeightsV3) -> _DSparkArraysV3:
    return _DSparkArraysV3(**{f: getattr(dw, f) for f in _DSparkArraysV3._fields})


def _dspark_commit_core(
    dw,
    dkv: DSparkSlotKVStateV3,
    taps: jax.Array,
    positions: jax.Array,
    slot_ids: jax.Array,
    valid_mask: jax.Array,
    write_phys_pages: jax.Array,
    write_page_offs: jax.Array,
    *,
    rope_freq_base: float,
    commit_global: jax.Array | bool = True,
    commit_local: jax.Array | bool = True,
) -> DSparkSlotKVStateV3:
    """Per-chip DSpark split KV commit (1024 SWA ring + full-context paged INT8 Layer 2) + `last_f_rnn`."""
    bsz, n_t, _, _ = taps.shape
    n_tok = int(bsz * n_t)
    swa_ctx = dkv.k_ctx_swa.shape[3]
    b_idx = jnp.arange(bsz, dtype=jnp.int32)

    taps_bf16 = taps if taps.dtype == jnp.bfloat16 else taps.astype(jnp.bfloat16)  # (B, N_tok, 8, D)
    s_2d = slot_ids[:, None]
    s_idx = slot_ids[:, None, None]                         # (B, 1, 1)
    h2_idx = jnp.arange(2, dtype=jnp.int32)[None, :, None]  # (1, 2, 1)

    def _run_global_commit(_):
        glob_mixed = jnp.einsum(
            "t,bntd->bnd",
            dw.fuse_alpha[2].astype(jnp.bfloat16),
            taps_bf16,
            preferred_element_type=jnp.float32,
        )
        ctx_h_g = _rms_norm(glob_mixed, dw.dflare_norm[2], RMS_NORM_EPS)  # (B, N_tok, D)
        kv_c_g = w8a8_dense_pallas_v3(ctx_h_g, dw.w_kv_ctx_i8, dw.w_kv_ctx_sc, layer_idx=2)
        k_c_g = kv_c_g[..., 0:256].reshape(bsz, n_t, 2, HEAD_DIM)
        v_c_g = kv_c_g[..., 256:512].reshape(bsz, n_t, 2, HEAD_DIM)
        k_c_g = dspark_rms_rope_v3(k_c_g, dw.k_ctx_norm[2], positions, freq_base=rope_freq_base, eps=RMS_NORM_EPS)
        gkq, gksc, gvq, gvsc = quantize_kv_tokens(k_c_g, v_c_g, dtype=jnp.int8)
        gksc = jnp.where(jnp.isfinite(gksc), gksc, jnp.zeros_like(gksc))
        gvsc = jnp.where(jnp.isfinite(gvsc), gvsc, jnp.zeros_like(gvsc))
        gkq_5 = gkq[None, ...]
        gvq_5 = gvq[None, ...]
        gksc_5 = gksc[None, ...]
        gvsc_5 = gvsc[None, ...]
        if n_tok <= 256:
            return update_global_kv_pages_v3(
                dkv.k_pages_glob,
                dkv.v_pages_glob,
                dkv.k_scales_glob,
                dkv.v_scales_glob,
                gkq_5,
                gvq_5,
                write_phys_pages,
                write_page_offs,
                valid_mask,
                k_new_sc=gksc_5,
                v_new_sc=gvsc_5,
            )
        return scatter_global_kv_masked(
            dkv.k_pages_glob,
            dkv.v_pages_glob,
            dkv.k_scales_glob,
            dkv.v_scales_glob,
            gkq_5,
            gvq_5,
            gksc_5,
            gvsc_5,
            write_phys_pages,
            write_page_offs,
            valid_mask,
        )

    if isinstance(commit_global, (bool, int)):
        if commit_global:
            k_pages_glob, v_pages_glob, k_scales_glob, v_scales_glob = _run_global_commit(None)
        else:
            k_pages_glob, v_pages_glob, k_scales_glob, v_scales_glob = (
                dkv.k_pages_glob,
                dkv.v_pages_glob,
                dkv.k_scales_glob,
                dkv.v_scales_glob,
            )
    else:
        k_pages_glob, v_pages_glob, k_scales_glob, v_scales_glob = jax.lax.cond(
            jnp.asarray(commit_global, dtype=jnp.bool_),
            _run_global_commit,
            lambda _: (dkv.k_pages_glob, dkv.v_pages_glob, dkv.k_scales_glob, dkv.v_scales_glob),
            None,
        )

    def _run_local_commit(_):
        k_swa = dkv.k_ctx_swa
        v_swa = dkv.v_ctx_swa
        c_pos = dkv.ctx_pos_swa
        f_rnn = dkv.last_f_rnn
        # Local layers (0, 1, 3, 4): 1024-slot ring. When a prefill chunk exceeds `swa_ctx`,
        # slice to the trailing `swa_ctx` valid tokens BEFORE fuse_alpha/norm/W8A8/RoPE.
        if n_t > swa_ctx:
            q_iota = jnp.arange(n_t, dtype=jnp.int32)[None, :]
            last_valid_swa = jnp.max(jnp.where(valid_mask, q_iota, jnp.int32(-1)), axis=1)  # (B,)
            win_start = jnp.clip(last_valid_swa + 1 - swa_ctx, 0, n_t - swa_ctx)            # (B,)
            if bsz == 1:
                ws0 = win_start[0]
                taps_swa = jax.lax.dynamic_slice_in_dim(taps_bf16, ws0, swa_ctx, axis=1)
                pos_swa = jax.lax.dynamic_slice_in_dim(positions, ws0, swa_ctx, axis=1)
                valid_swa = jax.lax.dynamic_slice_in_dim(valid_mask, ws0, swa_ctx, axis=1)
            else:
                taps_swa = jax.vmap(
                    lambda a, ws: jax.lax.dynamic_slice_in_dim(a, ws, swa_ctx, axis=0),
                    in_axes=(0, 0),
                )(taps_bf16, win_start)
                pos_swa = jax.vmap(
                    lambda a, ws: jax.lax.dynamic_slice_in_dim(a, ws, swa_ctx, axis=0),
                    in_axes=(0, 0),
                )(positions, win_start)
                valid_swa = jax.vmap(
                    lambda a, ws: jax.lax.dynamic_slice_in_dim(a, ws, swa_ctx, axis=0),
                    in_axes=(0, 0),
                )(valid_mask, win_start)
            n_t_swa = swa_ctx
        else:
            taps_swa = taps_bf16
            pos_swa = positions
            valid_swa = dspark_swa_ring_valid_mask(valid_mask, ring_size=swa_ctx)
            n_t_swa = n_t

        slot_pos_swa = pos_swa % swa_ctx  # (B, n_t_swa)
        pos_swa_safe = jnp.where(valid_swa, slot_pos_swa, jnp.int32(swa_ctx))
        c_pos = c_pos.at[s_2d, pos_swa_safe].set(pos_swa, mode="drop")

        local_idx = jnp.asarray((0, 1, 3, 4), dtype=jnp.int32)
        local_mixed = jnp.einsum(
            "lt,bntd->lbnd",
            dw.fuse_alpha[local_idx].astype(jnp.bfloat16),
            taps_swa,
            preferred_element_type=jnp.float32,
        )
        p_idx_swa = pos_swa_safe[:, None, :]  # (B, 1, n_t_swa)
        for il, swa_i in _DSPARK_LOCAL_IDX.items():
            ctx_h = _rms_norm(local_mixed[swa_i], dw.dflare_norm[il], RMS_NORM_EPS)  # (B, n_t_swa, D)
            kv_c = w8a8_dense_pallas_v3(ctx_h, dw.w_kv_ctx_i8, dw.w_kv_ctx_sc, layer_idx=il)
            k_c = kv_c[..., 0:256].reshape(bsz, n_t_swa, 2, HEAD_DIM)
            v_c = kv_c[..., 256:512].reshape(bsz, n_t_swa, 2, HEAD_DIM)
            k_c = dspark_rms_rope_v3(k_c, dw.k_ctx_norm[il], pos_swa, freq_base=rope_freq_base, eps=RMS_NORM_EPS)
            kc_t = k_c.transpose(0, 2, 1, 3)
            vc_t = v_c.transpose(0, 2, 1, 3)
            k_swa = k_swa.at[swa_i, s_idx, h2_idx, p_idx_swa].set(kc_t, mode="drop")
            v_swa = v_swa.at[swa_i, s_idx, h2_idx, p_idx_swa].set(vc_t, mode="drop")

        # Update per-slot `last_f_rnn` ONLY on the single last valid position.
        any_valid = jnp.any(valid_mask, axis=1)                        # (B,)
        last_pos_idx = jnp.max(
            jnp.where(valid_mask, jnp.arange(n_t, dtype=jnp.int32)[None, :], jnp.int32(0)),
            axis=1,
        )
        last_taps = taps_bf16[b_idx, last_pos_idx]                     # (B, 8, D) bf16
        last_mix = jnp.einsum(
            "t,btd->bd",
            dw.fuse_alpha[5].astype(jnp.bfloat16),
            last_taps,
            preferred_element_type=jnp.float32,
        )
        new_f_rnn = _rms_norm(last_mix, dw.dspark_norm, RMS_NORM_EPS)  # (B, D) bf16
        safe_sids = jnp.where(any_valid, slot_ids, jnp.int32(f_rnn.shape[0]))
        f_rnn = f_rnn.at[safe_sids].set(new_f_rnn, mode="drop")
        return k_swa, v_swa, c_pos, f_rnn

    if isinstance(commit_local, (bool, int)):
        if commit_local:
            k_ctx_swa, v_ctx_swa, ctx_pos_swa, last_f_rnn = _run_local_commit(None)
        else:
            k_ctx_swa, v_ctx_swa, ctx_pos_swa, last_f_rnn = (
                dkv.k_ctx_swa,
                dkv.v_ctx_swa,
                dkv.ctx_pos_swa,
                dkv.last_f_rnn,
            )
    else:
        k_ctx_swa, v_ctx_swa, ctx_pos_swa, last_f_rnn = jax.lax.cond(
            jnp.asarray(commit_local, dtype=jnp.bool_),
            _run_local_commit,
            lambda _: (dkv.k_ctx_swa, dkv.v_ctx_swa, dkv.ctx_pos_swa, dkv.last_f_rnn),
            None,
        )

    return DSparkSlotKVStateV3(
        k_ctx_swa=k_ctx_swa,
        v_ctx_swa=v_ctx_swa,
        ctx_pos_swa=ctx_pos_swa,
        k_pages_glob=k_pages_glob,
        v_pages_glob=v_pages_glob,
        k_scales_glob=k_scales_glob,
        v_scales_glob=v_scales_glob,
        last_f_rnn=last_f_rnn,
    )


def _make_dspark_commit_fn(mesh: Mesh, *, rope_freq_base: float):
    """Commit target hidden-state taps `(B, N_tok, 8, D)` into DSpark's 5-layer KV cache & `last_f_rnn`."""

    def _body(
        dw, dkv, taps, positions, slot_ids, valid_mask, write_phys_pages, write_page_offs,
        commit_global, commit_local,
    ):
        dw = jax.tree.map(lambda a: a[0], dw)
        dkv = jax.tree.map(lambda a: a[0], dkv)
        new_dkv = _dspark_commit_core(
            dw,
            dkv,
            taps,
            positions,
            slot_ids,
            valid_mask,
            write_phys_pages,
            write_page_offs,
            rope_freq_base=rope_freq_base,
            commit_global=commit_global,
            commit_local=commit_local,
        )
        return jax.tree.map(lambda a: a[None, ...], new_dkv)

    return jax.jit(
        jax.shard_map(
            _body, mesh=mesh,
            in_specs=(P("tp"), P("tp"), P(), P(), P(), P(), P(), P(), P(), P()),
            out_specs=P("tp"),
            check_vma=False,
        ),
        donate_argnums=(1,),
    )


def _dspark_draft7_core(
    token_embd: jax.Array,
    token_embd_norm: jax.Array,
    lm_head_i8: jax.Array,
    lm_head_sc: jax.Array,
    dw,
    dkv: DSparkSlotKVStateV3,
    anchor_tokens: jax.Array,
    anchor_pos: jax.Array,
    slot_ids: jax.Array,
    block_tables: jax.Array,
    *,
    rope_freq_base: float,
    final_logit_softcapping: float,
    unpadded_vocab_size: int,
    global_num_splits: int = 1,
    shared_prefix_pages: int | jax.Array = 0,
    stochastic_mode: str = "greedy",
    temps: jax.Array | None = None,
    top_ps: jax.Array | None = None,
    draft_key: jax.Array | None = None,
    compute_confidences: bool = False,
    ici_wire_mode: str = "bf16",
    gumbel_draft7_override: jax.Array | None = None,
    draft_depth: int = 7,
) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None, jax.Array | None]:
    """Per-chip 5-layer Tuned DSpark (fused W8A8 + 2-way online softmax) + `draft_depth`-step Markov head."""
    draft_k = int(draft_depth)
    if draft_k < 1 or draft_k > 15:
        raise ValueError(f"draft_depth must be in [1, 15], got {draft_k}")
    rank = jax.lax.axis_index("tp")
    v_loc = int(token_embd.shape[0])
    bsz = anchor_tokens.shape[0]
    block = draft_k + 1
    ds_ntok = bsz * block
    scale = 1.0 / math.sqrt(HEAD_DIM)
    d_ff = int(dw.w_gate_up_i8.shape[-1]) // 2

    def _ds_psum_tp(arr: jax.Array) -> jax.Array:
        if ici_wire_mode == "bf16" or (ici_wire_mode == "auto" and ds_ntok < 32):
            return jax.lax.psum(arr, axis_name="tp")
        return ici_lowbit_psum_v3(arr, axis_name="tp", mode=ici_wire_mode)

    # 1. Build 8-token input block: [rms_norm(tok_embd[anchor]), mask_embd x 7]
    v_start = rank * v_loc
    loc_id = anchor_tokens - v_start
    in_s = (loc_id >= 0) & (loc_id < v_loc)
    emb_loc = jnp.where(in_s[:, None], token_embd[jnp.where(in_s, loc_id, 0)], jnp.bfloat16(0.0))
    anc_emb = _rms_norm(jax.lax.psum(emb_loc, axis_name="tp"), token_embd_norm, RMS_NORM_EPS)  # (B, D)
    masks = jnp.broadcast_to(dw.mask_embd[None, None, :], (bsz, block - 1, HIDDEN_SIZE))
    cur = jnp.concatenate([anc_emb[:, None, :], masks], axis=1)  # (B, 8, D)
    blk_pos = anchor_pos[:, None] + jnp.arange(block, dtype=jnp.int32)[None, :]  # (B, 8)

    ctx_pos_swa = dkv.ctx_pos_swa[slot_ids]    # (B, swa_ctx)
    ctx_valid_swa = (
        (ctx_pos_swa >= 0)
        & (ctx_pos_swa < anchor_pos[:, None])
        & ((anchor_pos[:, None] - ctx_pos_swa) <= SLIDING_WINDOW_SIZE)
    )
    f_rnn = dkv.last_f_rnn[slot_ids]  # (B, D) bf16 (resident on TPU!)

    # 2. 5 Dense Transformer Layers with Pallas W8A8 Linears + VMEM RoPE + Full-Context Paged Layer 2
    for il in range(5):
        res = cur
        h = _rms_norm(cur, dw.attn_norm[il], RMS_NORM_EPS)
        qkv = w8a8_dense_pallas_v3(h, dw.w_qkv_i8, dw.w_qkv_sc, layer_idx=il)
        q_raw = qkv[..., 0:1536].reshape(bsz, block, 12, HEAD_DIM)
        k_raw = qkv[..., 1536:1792].reshape(bsz, block, 2, HEAD_DIM)
        v_blk = qkv[..., 1792:2048].reshape(bsz, block, 2, HEAD_DIM)
        q, k_blk = dspark_qk_rms_rope_v3(
            q_raw, k_raw, dw.q_norm[il], dw.k_norm[il], blk_pos,
            freq_base=rope_freq_base, eps=RMS_NORM_EPS,
        )

        if il in _DSPARK_LOCAL_IDX:
            swa_i = _DSPARK_LOCAL_IDX[il]
            k_ctx_l = dkv.k_ctx_swa[swa_i, slot_ids]  # (B, 2, swa_ctx, 128) bf16
            v_ctx_l = dkv.v_ctx_swa[swa_i, slot_ids]
            a_out = dspark_two_way_attn_v3(
                q, k_blk, v_blk, k_ctx_l, v_ctx_l, ctx_valid_swa,
                scale=scale, flatten_heads=True,
            )  # (B, block, 1536) bf16
        else:
            a_out = dspark_paged_two_way_attn_v3(
                q,
                k_blk,
                v_blk,
                dkv.k_pages_glob,
                dkv.v_pages_glob,
                dkv.k_scales_glob,
                dkv.v_scales_glob,
                block_tables,
                anchor_pos,
                num_splits=global_num_splits,
                shared_prefix_pages=shared_prefix_pages,
                scale=scale,
                flatten_heads=True,
            )  # (B, block, 1536) bf16

        o_loc = w8a8_dense_pallas_v3(a_out, dw.w_o_i8, dw.w_o_sc, layer_idx=il)
        o_sum = _ds_psum_tp(o_loc)
        cur = (res.astype(jnp.float32) + o_sum.astype(jnp.float32)).astype(jnp.bfloat16)

        res2 = cur
        h2 = _rms_norm(cur, dw.ffn_norm[il], RMS_NORM_EPS)
        gu = w8a8_dense_pallas_v3(h2, dw.w_gate_up_i8, dw.w_gate_up_sc, layer_idx=il, out_dtype=jnp.float32)
        ffn_act = (jax.nn.silu(gu[..., :d_ff]) * gu[..., d_ff:]).astype(jnp.bfloat16)
        d_loc = w8a8_dense_pallas_v3(ffn_act, dw.w_down_i8, dw.w_down_sc, layer_idx=il)
        d_sum = _ds_psum_tp(d_loc)
        cur = (res2.astype(jnp.float32) + d_sum.astype(jnp.float32)).astype(jnp.bfloat16)

    hidden = _rms_norm(cur, dw.output_norm, RMS_NORM_EPS)[:, 1:, :]  # (B, draft_k, D)

    # 3. Precompute base logits (B, draft_k, V_loc) via W8A8 lm_head & Markov context projection
    base_logits = _w8a8_dense_linear_f32(hidden, lm_head_i8, lm_head_sc)  # (B, draft_k, V_loc) f32
    f_rnn_b = jnp.broadcast_to(f_rnn[:, None, :], (bsz, draft_k, HIDDEN_SIZE))
    ctx_in = jnp.concatenate([hidden, f_rnn_b], axis=-1).astype(jnp.bfloat16)  # (B, draft_k, 9216)
    ctx_proj = (
        jnp.dot(ctx_in, dw.joint_proj_ctx_w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        + dw.joint_proj_b[None, None, :]
    )

    # 4. Exact 7-step Recurrent Markov Head (`dflash.cpp` L689-725)
    global_v = rank * v_loc + jnp.arange(v_loc, dtype=jnp.int32)
    cap = final_logit_softcapping
    init_state = jnp.zeros((bsz, 256), dtype=jnp.float32)

    if stochastic_mode == "greedy":
        def _markov_step_greedy(carry, step_idx):
            state, prev_tok = carry  # state: (B, 256) f32, prev_tok: (B,) i32
            w1_prev = dw.markov_w1[prev_tok].astype(jnp.float32)  # (B, 256)
            step_in = jnp.concatenate([state, w1_prev], axis=-1).astype(jnp.bfloat16)  # (B, 512)
            j_all = (
                jnp.dot(step_in, dw.joint_proj_step_w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
                + ctx_proj[:, step_idx, :]
            )
            gate = jax.nn.sigmoid(j_all[:, :256])
            cand = jnp.tanh(j_all[:, 256:512])
            state_new = cand + gate * (state - cand)
            latent = jnp.tanh(j_all[:, 512:768]).astype(jnp.bfloat16)
            bias_loc = (
                jnp.dot(latent, dw.fold_w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
                + dw.fold_b.astype(jnp.float32)[None, :]
            )
            logits_loc = base_logits[:, step_idx, :] + bias_loc
            if cap > 0.0:
                logits_loc = cap * jnp.tanh(logits_loc / cap)
            valid_v = global_v[None, :] < unpadded_vocab_size
            logits_loc = jnp.where(valid_v, logits_loc, NEG_INF)
            loc_mv = jnp.max(logits_loc, axis=-1)
            loc_mi = rank * v_loc + jnp.argmax(logits_loc, axis=-1).astype(jnp.int32)
            av, ai = all_gather_f32_i32_tp(loc_mv, loc_mi, axis_name="tp", axis=-1)
            m_glob = jnp.max(av, axis=-1)
            next_tok = jnp.take_along_axis(ai, jnp.argmax(av, axis=-1, keepdims=True), axis=-1)[:, 0]
            if compute_confidences:
                exp_loc = jnp.where(valid_v, jnp.exp2((logits_loc - m_glob[:, None]) * LOG2E), 0.0)
                z_glob = jnp.maximum(jax.lax.psum(jnp.sum(exp_loc, axis=-1), axis_name="tp"), 1e-12)
                top1_conf = 1.0 / z_glob
                return (state_new, next_tok), (next_tok, top1_conf)
            return (state_new, next_tok), next_tok

        _, out_g = jax.lax.scan(
            _markov_step_greedy, (init_state, anchor_tokens), jnp.arange(draft_k, dtype=jnp.int32), unroll=draft_k
        )
        if compute_confidences:
            draft_toks, conf_g = out_g
            return draft_toks.T, None, None, None, conf_g.T
        return out_g.T, None, None, None, None  # (B, draft_k) int32

    if stochastic_mode not in ("full_vocab", "top_p"):
        raise AssertionError(f"Unsupported stochastic_mode={stochastic_mode!r}")
    # Top-64 Candidate Leviathan Proposal (`dflash.cpp:735`, `speculative.cpp:1659` `draw_k = 64`):
    # Tuned DSpark was trained strictly on the teacher's top-64 tokens (`train_dspark.py` `tk_ids`
    # of size 64); its 199,994 tail logits are unsupervised. Proposing strictly from the renormalized
    # global top-64 draft candidates (`q(v) = 0` outside top-64) while verifying against the exact
    # full-200,058-vocab target `p(v)` with residual `max(0, p(v) - q_64(v))` preserves 100% exact
    # target sampling (`min(p, q_64) + max(0, p - q_64) == p` identically for all 200,058 tokens)
    # and eliminates unsupervised tail draws from poisoning the 7-step Markov chain.
    assert temps is not None and (draft_key is not None or gumbel_draft7_override is not None)
    if stochastic_mode == "top_p":
        assert top_ps is not None
    k_loc_cand = min(64, v_loc)
    k_cand_max = 64
    b_1d = jnp.arange(bsz, dtype=jnp.int32)
    is_greedy = temps <= 1e-5
    safe_t = jnp.where(is_greedy, 1.0, temps)[:, None]  # (B, 1)
    if (
        gumbel_draft7_override is not None
        and gumbel_draft7_override.ndim == 3
        and gumbel_draft7_override.shape[:2] == (draft_k, bsz)
        and gumbel_draft7_override.shape[2] >= k_cand_max
    ):
        gumbel_cand7 = gumbel_draft7_override[:, :, :k_cand_max]
    else:
        assert draft_key is not None
        u_cand7 = jax.random.uniform(
            draft_key, (draft_k, bsz, k_cand_max), dtype=jnp.float32, minval=1e-7, maxval=1.0 - 1e-7
        )
        gumbel_cand7 = -jnp.log(-jnp.log(u_cand7))

    ctx_steps = jnp.swapaxes(ctx_proj, 0, 1)      # (draft_k, B, 768) f32
    base_steps = jnp.swapaxes(base_logits, 0, 1)  # (draft_k, B, V_loc) f32
    valid_v = global_v[None, :] < unpadded_vocab_size

    def _markov_step_top64_candidate(carry, step_inputs):
        ctx_step, base_step, g_step = step_inputs
        state, prev_tok = carry
        w1_prev = dw.markov_w1[prev_tok].astype(jnp.float32)
        step_in = jnp.concatenate([state, w1_prev], axis=-1).astype(jnp.bfloat16)
        j_all = (
            jnp.dot(step_in, dw.joint_proj_step_w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
            + ctx_step
        )
        gate = jax.nn.sigmoid(j_all[:, :256])
        cand = jnp.tanh(j_all[:, 256:512])
        state_new = cand + gate * (state - cand)
        latent = jnp.tanh(j_all[:, 512:768]).astype(jnp.bfloat16)
        bias_loc = (
            jnp.dot(latent, dw.fold_w.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
            + dw.fold_b.astype(jnp.float32)[None, :]
        )
        logits_loc = base_step + bias_loc
        if cap > 0.0:
            logits_loc = cap * jnp.tanh(logits_loc / cap)
        logits_loc = jnp.where(valid_v, logits_loc, NEG_INF)

        lv, li = jax.lax.top_k(logits_loc, k_loc_cand)
        gi = rank * v_loc + li.astype(jnp.int32)
        av, ai = all_gather_f32_i32_tp(lv, gi, axis_name="tp", axis=-1, tiled=True)  # (B, 4 * k_loc_cand)
        k_eff = min(64, int(av.shape[-1]))
        qv_64, top_idx_64 = jax.lax.top_k(av, k_eff)                                 # (B, k_eff), sorted desc
        qi_64 = jnp.take_along_axis(ai, top_idx_64, axis=-1)                         # (B, k_eff)
        greedy_tok = qi_64[:, 0]

        valid_64 = qv_64 > (NEG_INF * 0.5)
        q_scaled = jnp.where(valid_64, (qv_64 - qv_64[:, :1]) / safe_t, NEG_INF)
        q_raw = jnp.where(valid_64, jnp.exp(q_scaled), 0.0)
        q_raw = q_raw / jnp.maximum(jnp.sum(q_raw, axis=-1, keepdims=True), 1e-12)

        if stochastic_mode == "top_p":
            assert top_ps is not None
            q_cdf_excl = jnp.cumsum(q_raw, axis=-1) - q_raw
            q_keep = (q_cdf_excl < top_ps[:, None]) | (jnp.arange(k_eff, dtype=jnp.int32)[None, :] == 0)
            q_dist = jnp.where(q_keep & valid_64, q_raw, 0.0)
            q_dist = q_dist / jnp.maximum(jnp.sum(q_dist, axis=-1, keepdims=True), 1e-12)
        else:
            q_dist = q_raw

        g_eff = g_step[:, :k_eff]
        cand_score = jnp.where(
            q_dist > 0.0,
            jnp.log(jnp.maximum(q_dist, 1e-30)) + g_eff,
            NEG_INF,
        )
        d_pick = jnp.argmax(cand_score, axis=-1)
        sampled_tok = qi_64[b_1d, d_pick]
        next_tok = jnp.where(is_greedy, greedy_tok, sampled_tok)
        q_prob = jnp.where(is_greedy, 1.0, q_dist[b_1d, d_pick])
        return (state_new, next_tok), (next_tok, q_prob, q_dist, qi_64)

    _, (draft_toks, q_probs, q_dists, q_ids) = jax.lax.scan(
        _markov_step_top64_candidate,
        (init_state, anchor_tokens),
        (ctx_steps, base_steps, gumbel_cand7),
        unroll=draft_k,
    )
    q_dists_sw = jnp.swapaxes(q_dists, 0, 1)  # (B, draft_k, k_eff) f32
    conf7_cand = q_dists_sw[:, :, 0] if compute_confidences else None
    return (
        draft_toks.T,                         # (B, draft_k) i32
        q_probs.T,                            # (B, draft_k) f32
        q_dists_sw,                           # (B, draft_k, 64) f32
        jnp.swapaxes(q_ids, 0, 1),            # (B, draft_k, 64) i32
        conf7_cand,
    )
