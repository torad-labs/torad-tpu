# cython: annotation_typing=False
"""Compiled decode programs: the plain single-token step and the fused target-verify + DSpark draft step.

The packed host->TPU `meta` header widths live here because these programs unpack them.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P

from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.kernels.attention.common import LOG2E, NEG_INF
from torad_tpu.kernels.primitives.router import update_swa_ring_v3
from torad_tpu.models.inkling2_small.verification import (
    apply_trimmed_verify_rejection,
    build_in_graph_verify_mask,
    is_residual_rejection_v3,
)
from torad_tpu.models.inkling2_small.metadata import advance_dspark_meta_on_device, advance_plain_meta_on_device
from torad_tpu.kernels.collectives.gather import all_gather_f32_i32_tp
from torad_tpu.kernels.primitives.prefill import scatter_swa_ring_masked
from torad_tpu.models.inkling2_small.scan import select_accepted_conv_window_v3
from torad_tpu.models.inkling2_small.config import N_LAYERS_PER_ATTN_RES_BLOCK
from torad_tpu.models.inkling2_small.state import GLOBAL_NEAR_RING_SIZE, SessionSlotStatesV3
from torad_tpu.models.inkling2_small.sampling import (
    LIVE_NAN_TOKEN_SENTINEL,
    _sample_from_gathered_topk_on_device,
    _sharded_zero_z_gumbel_argmax,
)
from torad_tpu.models.inkling2_small.forward import _target_forward_core
from torad_tpu.models.inkling2_small.dspark import _dspark_commit_core, _dspark_draft7_core


# Packed single-array host->TPU decode metadata layouts (1 PCIe transfer instead of 11!)
# Plain decode:  [tok, qpos, sid, valid, sl, wp, wo, temp_bits, top_p_bits, rng_seed, shared_p, bt...]
_PLAIN_META_HDR = 11
# DSpark decode: [anc, anc_pos, sid, valid, wp8(8), wo8(8), temp_bits, top_p_bits, rng_seed, min_surv_bits, shared_p, bt...]
_DSPARK_META_HDR = 25


def _make_plain_decode_step_fn(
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
    global_num_splits: int = 1,
    has_dspark: bool = True,
    dspark_rope_freq_base: float = 1_000_000.0,
    stochastic_mode: str = "greedy",
    enable_shared_prefix: bool = False,
    ici_wire_mode: str = "bf16",
    stop_token_ids: tuple[int, ...] = (),
    quest_top_k_pages: int | None = None,
    quest_min_context_tokens: int = 0,
):
    """Single-dispatch compiled 4-chip plain decode step: target Q=1 (+ fused DSpark commit + sampling).

    Packs all host per-step metadata + block tables into ONE single `(B, 11 + pb) int32` transfer
    (eliminating 10 extra per-step host->4-chip RPCs!) and receives ONLY `(B,) int32` back.
    """
    if stochastic_mode not in ("greedy", "full_vocab", "top_p"):
        raise ValueError(f"Unsupported stochastic_mode={stochastic_mode!r}")
    num_blocks = num_layers // N_LAYERS_PER_ATTN_RES_BLOCK

    def _run_plain(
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
        packed_meta,
        dw=None,
        dkv=None,
    ):
        token_embd = token_embd[0]
        token_embd_norm = token_embd_norm[0]
        output_res_query = output_res_query[0]
        output_norm = output_norm[0]
        lm_head_i8 = lm_head_i8[0]
        lm_head_sc = lm_head_sc[0]
        swa_w = jax.tree.map(lambda a: a[0], swa_w)
        glob_w = jax.tree.map(lambda a: a[0], glob_w)
        moe_w = jax.tree.map(lambda a: a[0], moe_w)
        gkv = jax.tree.map(lambda a: a[0], gkv)
        slots = jax.tree.map(lambda a: a[0], slots)
        v_loc = int(token_embd.shape[0])

        tok_ids = packed_meta[:, 0:1]
        q_positions = packed_meta[:, 1:2]
        slot_ids = packed_meta[:, 2]
        valid_batch = packed_meta[:, 3] != 0
        seq_lens = packed_meta[:, 4]
        write_phys_pages = packed_meta[:, 5:6]
        write_page_offs = packed_meta[:, 6:7]
        temps = jax.lax.bitcast_convert_type(packed_meta[:, 7], jnp.float32)
        top_ps = jax.lax.bitcast_convert_type(packed_meta[:, 8], jnp.float32)
        rng_seed = jax.lax.bitcast_convert_type(packed_meta[0, 9], jnp.uint32)
        shared_prefix_pages = packed_meta[0, 10] if enable_shared_prefix else 0
        block_tables = packed_meta[:, _PLAIN_META_HDR:]

        (
            new_gkv, new_slots, greedy_ids, top_vals, top_ids,
            taps_out, _, _, _, _, _, logits_loc,
        ) = _target_forward_core(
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
            is_prefill=False,
            global_num_splits=global_num_splits,
            compute_greedy=(stochastic_mode != "full_vocab"),
            compute_topk=(stochastic_mode == "top_p"),
            return_logits_loc=(stochastic_mode == "full_vocab"),
            compute_taps=has_dspark,
            update_conv_slots=True,
            update_swa_slots=True,
            shared_prefix_pages=shared_prefix_pages,
            ici_wire_mode=ici_wire_mode,
            quest_top_k_pages=quest_top_k_pages,
            quest_min_context_tokens=quest_min_context_tokens,
        )

        if stochastic_mode == "greedy":
            next_tokens = greedy_ids[:, 0]
        elif stochastic_mode == "full_vocab":
            assert logits_loc is not None
            rank = jax.lax.axis_index("tp")
            next_tokens, _ = _sharded_zero_z_gumbel_argmax(
                logits_loc[:, 0, :],
                temps,
                temps <= 1e-5,
                jax.random.key(rng_seed, impl="rbg"),
                rank,
                v_loc,
                greedy_tok=None,
            )
        else:
            assert top_vals is not None and top_ids is not None
            next_tokens = _sample_from_gathered_topk_on_device(
                top_vals[:, 0, :],
                top_ids[:, 0, :],
                greedy_ids[:, 0],
                temps,
                top_ps,
                jax.random.key(rng_seed, impl="rbg"),
            )

        row_nonfinite = valid_batch & (next_tokens < 0)
        next_tokens = jnp.where(valid_batch, next_tokens, jnp.int32(0))
        row_ignore_eos = (packed_meta[:, 3] & jnp.int32(2)) != jnp.int32(0)
        plain_hit_stop = row_nonfinite
        if stop_token_ids:
            eos_hit = jnp.zeros_like(valid_batch)
            for _stid in stop_token_ids:
                eos_hit = eos_hit | (next_tokens == jnp.int32(_stid))
            plain_hit_stop = plain_hit_stop | (eos_hit & (~row_ignore_eos))
        next_meta = advance_plain_meta_on_device(
            packed_meta,
            next_tokens,
            page_size=BLOCKSPEC_PAGE_SIZE,
            meta_hdr=_PLAIN_META_HDR,
            hit_stop=plain_hit_stop,
        )

        if has_dspark:
            assert dw is not None and dkv is not None
            dw_c = jax.tree.map(lambda a: a[0], dw)
            dkv_c = jax.tree.map(lambda a: a[0], dkv)
            new_dkv = _dspark_commit_core(
                dw_c,
                dkv_c,
                taps_out,
                q_positions,
                slot_ids,
                (valid_batch & (~row_nonfinite))[:, None],
                write_phys_pages,
                write_page_offs,
                rope_freq_base=dspark_rope_freq_base,
            )
            return (
                jax.tree.map(lambda a: a[None, ...], new_gkv),
                jax.tree.map(lambda a: a[None, ...], new_slots),
                jax.tree.map(lambda a: a[None, ...], new_dkv),
                next_tokens,
                next_meta,
            )
        return (
            jax.tree.map(lambda a: a[None, ...], new_gkv),
            jax.tree.map(lambda a: a[None, ...], new_slots),
            next_tokens,
            next_meta,
        )

    sh = P("tp")
    rep = P()
    if has_dspark:
        def _body_d(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w,
            gkv, slots, dw, dkv, packed_meta,
        ):
            return _run_plain(
                token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
                swa_w, glob_w, moe_w, gkv, slots, packed_meta, dw=dw, dkv=dkv,
            )

        in_specs = (sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, rep)
        return jax.jit(
            jax.shard_map(_body_d, mesh=mesh, in_specs=in_specs, out_specs=(sh, sh, sh, rep, rep), check_vma=False),
            donate_argnums=(9, 10, 12),
        )

    def _body_p(
        token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
        swa_w, glob_w, moe_w,
        gkv, slots, packed_meta,
    ):
        return _run_plain(
            token_embd, token_embd_norm, output_res_query, output_norm, lm_head_i8, lm_head_sc,
            swa_w, glob_w, moe_w, gkv, slots, packed_meta,
        )

    in_specs = (sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, rep)
    return jax.jit(
        jax.shard_map(_body_p, mesh=mesh, in_specs=in_specs, out_specs=(sh, sh, rep, rep), check_vma=False),
        donate_argnums=(9, 10),
    )


def _make_fused_dspark_step_fn(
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
    dspark_rope_freq_base: float,
    dspark_final_logit_softcapping: float,
    dspark_unpadded_vocab_size: int,
    global_num_splits: int = 16,
    stochastic_mode: str = "greedy",
    enable_adaptive_verify: bool = False,
    enable_shared_prefix: bool = False,
    ici_wire_mode: str = "bf16",
    draft_depth: int = 7,
    stop_token_ids: tuple[int, ...] = (),
    quest_top_k_pages: int | None = None,
    quest_min_context_tokens: int = 0,
):
    """Single compiled 4-chip TPU step: draft K -> verify K+1 -> accept -> post-accept scatter -> DSpark commit."""
    if stochastic_mode not in ("greedy", "full_vocab", "top_p"):
        raise ValueError(f"Unsupported stochastic_mode={stochastic_mode!r}")
    draft_k = int(draft_depth)
    if draft_k < 1 or draft_k > 15:
        raise ValueError(f"draft_depth must be in [1, 15], got {draft_k}")
    verify_q = draft_k + 1
    meta_c_base = 4 + 2 * verify_q
    meta_hdr = meta_c_base + 5
    num_blocks = num_layers // N_LAYERS_PER_ATTN_RES_BLOCK

    def _run_fused(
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
        dw,
        dkv,
        packed_meta,      # (B, meta_hdr + max_pages) i32 (single host->TPU transfer!)
        anchor_only,      # () bool scalar: True folds plain 1-token anchor-only decode into fused verify!
    ):
        token_embd = token_embd[0]
        token_embd_norm = token_embd_norm[0]
        output_res_query = output_res_query[0]
        output_norm = output_norm[0]
        lm_head_i8 = lm_head_i8[0]
        lm_head_sc = lm_head_sc[0]
        swa_w = jax.tree.map(lambda a: a[0], swa_w)
        glob_w = jax.tree.map(lambda a: a[0], glob_w)
        moe_w = jax.tree.map(lambda a: a[0], moe_w)
        gkv = jax.tree.map(lambda a: a[0], gkv)
        slots = jax.tree.map(lambda a: a[0], slots)
        dw = jax.tree.map(lambda a: a[0], dw)
        dkv = jax.tree.map(lambda a: a[0], dkv)
        anchor_only_b = jnp.asarray(anchor_only, dtype=jnp.bool_)

        anchor_tokens = packed_meta[:, 0]
        anchor_pos = packed_meta[:, 1]
        slot_ids = packed_meta[:, 2]
        valid_batch = packed_meta[:, 3] != 0
        write_phys8 = packed_meta[:, 4 : 4 + verify_q]
        write_offs8 = packed_meta[:, 4 + verify_q : meta_c_base]
        temps = (
            jax.lax.bitcast_convert_type(packed_meta[:, meta_c_base + 0], jnp.float32)
            if stochastic_mode != "greedy"
            else None
        )
        top_ps = (
            jax.lax.bitcast_convert_type(packed_meta[:, meta_c_base + 1], jnp.float32)
            if stochastic_mode != "greedy"
            else None
        )
        rng_seed = (
            jax.lax.bitcast_convert_type(packed_meta[0, meta_c_base + 2], jnp.uint32)
            if stochastic_mode != "greedy"
            else None
        )
        min_survival = (
            jax.lax.bitcast_convert_type(packed_meta[0, meta_c_base + 3], jnp.float32)
            if enable_adaptive_verify
            else 0.0
        )
        shared_prefix_pages = packed_meta[0, meta_c_base + 4] if enable_shared_prefix else 0
        block_tables = packed_meta[:, meta_hdr:]

        v_loc = int(token_embd.shape[0])
        bsz = anchor_tokens.shape[0]
        b_1d = jnp.arange(bsz, dtype=jnp.int32)

        if stochastic_mode != "greedy":
            assert rng_seed is not None
            k_draft, k_acc, k_res = jax.random.split(jax.random.key(rng_seed, impl="rbg"), 3)
        else:
            k_draft = k_acc = k_res = None

        # 1. On-device 5-layer Tuned DSpark + `draft_k`-step Markov draft (reads `dkv.last_f_rnn` on-device!)
        draft7, q_draft7, q_aux7, q_ids7, conf7 = _dspark_draft7_core(
            token_embd,
            token_embd_norm,
            lm_head_i8,
            lm_head_sc,
            dw,
            dkv,
            anchor_tokens,
            anchor_pos,
            slot_ids,
            block_tables,
            rope_freq_base=dspark_rope_freq_base,
            final_logit_softcapping=dspark_final_logit_softcapping,
            unpadded_vocab_size=dspark_unpadded_vocab_size,
            global_num_splits=global_num_splits,
            shared_prefix_pages=(shared_prefix_pages if enable_shared_prefix else 0),
            stochastic_mode=stochastic_mode,
            temps=temps,
            top_ps=top_ps,
            draft_key=k_draft,
            compute_confidences=enable_adaptive_verify,
            ici_wire_mode=ici_wire_mode,
            draft_depth=draft_k,
        )  # draft7: (B, draft_k) i32

        anchor_slot_mask = (jnp.arange(verify_q, dtype=jnp.int32) == jnp.int32(0))[None, :]
        anchor_valid_tok = valid_batch[:, None] & anchor_slot_mask
        if enable_adaptive_verify and conf7 is not None:
            adaptive_verify_tok = build_in_graph_verify_mask(
                valid_batch, conf7, min_survival=min_survival
            )  # (B, verify_q) bool
            valid_verify_tok = jnp.where(anchor_only_b, anchor_valid_tok, adaptive_verify_tok)
        else:
            valid_verify_tok = jnp.where(
                anchor_only_b,
                anchor_valid_tok,
                jnp.broadcast_to(valid_batch[:, None], (bsz, verify_q)),
            )

        # 2. Assemble `verify_q`-token target verification inputs directly on-device
        toks8 = jnp.concatenate([anchor_tokens[:, None], draft7], axis=1)           # (B, verify_q)
        qpos8 = anchor_pos[:, None] + jnp.arange(verify_q, dtype=jnp.int32)[None, :]  # (B, verify_q)
        seq_lens = anchor_pos + jnp.where(anchor_only_b, jnp.int32(1), jnp.int32(verify_q))  # (B,)

        # 3. 48-layer target verify-8 (`update_conv_slots=False`, `update_swa_slots=False`!)
        (
            new_gkv, new_slots, greedy8, top_vals, top_ids,
            taps8, ck_h, cv_h, cap_h, cfp_h, swa_kv_deltas, logits_loc8,
        ) = _target_forward_core(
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
            toks8,
            qpos8,
            slot_ids,
            valid_batch,
            block_tables,
            seq_lens,
            write_phys8,
            write_offs8,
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
            is_prefill=False,
            global_num_splits=global_num_splits,
            compute_topk=(stochastic_mode == "top_p"),
            return_logits_loc=(stochastic_mode == "full_vocab"),
            update_conv_slots=False,
            update_swa_slots=False,
            valid_tok_mask=valid_verify_tok,
            shared_prefix_pages=shared_prefix_pages if enable_shared_prefix else 0,
            ici_wire_mode=ici_wire_mode,
            quest_top_k_pages=quest_top_k_pages,
            quest_min_context_tokens=quest_min_context_tokens,
        )

        # 4. On-device exact verification (greedy OR zero-top_k full_vocab OR top-256 top_p Leviathan!)
        # When `anchor_only_b` is True, `valid_verify_tok[:, 1:]` is False so `accepted_drafts` is
        # forced to 0 (`n_accepts == 1`) and `has_rej` is False -> slot 0 emits the exact unmodified
        # target token (greedy / full_vocab / top_p) and KV/ShortConv/DSpark commit only slot 0!
        if stochastic_mode == "greedy":
            matches = (greedy8[:, :draft_k] == draft7)                                  # (B, draft_k)
            matches, n_accepts = apply_trimmed_verify_rejection(matches, valid_verify_tok)
            accepted_drafts = n_accepts - 1
            emitted8 = jnp.concatenate([draft7, jnp.zeros((bsz, 1), dtype=jnp.int32)], axis=1)
            emitted8 = emitted8.at[b_1d, accepted_drafts].set(greedy8[b_1d, accepted_drafts])
        elif stochastic_mode == "full_vocab":
            # Full-200,058-vocab distributed Gumbel-max Leviathan verification against Top-64 candidate `q_64`!
            assert (
                logits_loc8 is not None
                and q_draft7 is not None
                and q_aux7 is not None
                and q_ids7 is not None
            )
            assert temps is not None and k_acc is not None and k_res is not None
            rank = jax.lax.axis_index("tp")
            q_probs64 = q_aux7                                                          # (B, draft_k, K_cand) f32
            q_ids64 = q_ids7                                                            # (B, draft_k, K_cand) i32
            is_greedy = temps <= 1e-5                                                   # (B,)
            safe_t = jnp.where(is_greedy, 1.0, temps)[:, None, None]                    # (B, 1, 1)

            valid_v8 = logits_loc8 > (NEG_INF * 0.5)                                    # (B, verify_q, V_loc)
            scaled8 = jnp.where(valid_v8, logits_loc8 / safe_t, NEG_INF)
            m_loc8 = jnp.max(scaled8, axis=-1)                                          # (B, verify_q)
            m_glob8 = jax.lax.pmax(m_loc8, axis_name="tp")                              # (B, verify_q)
            exp_loc8 = jnp.exp2((scaled8 - m_glob8[..., None]) * LOG2E)
            exp_loc8 = jnp.where(valid_v8, exp_loc8, 0.0)

            loc_d = draft7 - rank * v_loc                                               # (B, draft_k) i32
            in_s = (loc_d >= 0) & (loc_d < v_loc)                                       # (B, draft_k) bool
            j_7 = jnp.arange(draft_k, dtype=jnp.int32)[None, :]                         # (1, draft_k)
            exp_d_loc7 = jnp.where(
                in_s,
                exp_loc8[b_1d[:, None], j_7, jnp.where(in_s, loc_d, 0)],
                0.0,
            )                                                                           # (B, draft_k) f32
            exp_d_loc8 = jnp.pad(exp_d_loc7, ((0, 0), (0, 1)))                          # (B, verify_q) f32
            sum_exp_loc8 = jnp.sum(exp_loc8, axis=-1)                                   # (B, verify_q) f32
            packed8 = jax.lax.psum(jnp.stack([sum_exp_loc8, exp_d_loc8], axis=0), axis_name="tp")
            z_glob8 = jnp.maximum(packed8[0], 1e-12)                                    # (B, verify_q) f32
            p_loc8 = exp_loc8 / z_glob8[..., None]                                      # (B, verify_q, V_loc) f32
            p_draft = packed8[1, :, :draft_k] / z_glob8[:, :draft_k]                    # (B, draft_k) f32

            acc_prob = jnp.minimum(1.0, p_draft / jnp.maximum(q_draft7, 1e-12))         # (B, draft_k)
            u_acc = jax.random.uniform(k_acc, (bsz, draft_k), dtype=jnp.float32)
            matches_stoch = u_acc < acc_prob
            matches_greedy = (greedy8[:, :draft_k] == draft7)
            matches = jnp.where(is_greedy[:, None], matches_greedy, matches_stoch)      # (B, draft_k)
            matches, n_accepts = apply_trimmed_verify_rejection(matches, valid_verify_tok)
            accepted_drafts = n_accepts - 1
            has_rej = is_residual_rejection_v3(accepted_drafts, valid_verify_tok)

            # Exact Leviathan residual (`max(0, p_k(v) - q_64(v))` on rejection, `p_k(v)` on full accept):
            # Tokens outside DSpark's top-64 have `q_64(v) = 0` and keep 100% of `p_k(v)` (`sampling.cpp:1287`).
            p_k_loc = p_loc8[b_1d, accepted_drafts, :]                                  # (B, V_loc) f32
            rej_step = jnp.minimum(accepted_drafts, draft_k - 1)                        # (B,) i32
            q_cand_p = q_probs64[b_1d, rej_step, :].astype(jnp.float32)                 # (B, K_cand) f32
            q_cand_id = q_ids64[b_1d, rej_step, :]                                      # (B, K_cand) i32
            loc_q_id = q_cand_id - rank * v_loc                                         # (B, K_cand) i32
            in_chip = (loc_q_id >= 0) & (loc_q_id < v_loc) & has_rej[:, None]
            safe_loc_id = jnp.where(in_chip, loc_q_id, jnp.int32(0))
            delta_q = jnp.where(in_chip, q_cand_p, jnp.float32(0.0))
            p_sub_loc = p_k_loc.at[b_1d[:, None], safe_loc_id].add(-delta_q)
            p_res_loc = jnp.where(has_rej[:, None], jnp.maximum(0.0, p_sub_loc), p_k_loc)
            res_sum = jax.lax.psum(jnp.sum(p_res_loc, axis=-1), axis_name="tp")         # (B,) f32
            p_final_loc = jnp.where(res_sum[:, None] > 1e-12, p_res_loc, p_k_loc)       # (B, V_loc) f32

            chip_res_key = jax.random.fold_in(k_res, rank)
            u_res = jax.random.uniform(
                chip_res_key, p_final_loc.shape, dtype=jnp.float32, minval=1e-7, maxval=1.0 - 1e-7
            )
            g_res_loc = -jnp.log(-jnp.log(u_res))
            res_score = jnp.where(
                p_final_loc > 0.0,
                jnp.log(jnp.maximum(p_final_loc, 1e-30)) + g_res_loc,
                NEG_INF,
            )
            loc_rv = jnp.max(res_score, axis=-1)                                        # (B,) f32
            loc_ri = rank * v_loc + jnp.argmax(res_score, axis=-1).astype(jnp.int32)    # (B,) i32
            all_rv, all_ri = all_gather_f32_i32_tp(loc_rv, loc_ri, axis_name="tp", axis=-1)
            sampled_final = jnp.take_along_axis(
                all_ri, jnp.argmax(all_rv, axis=-1, keepdims=True), axis=-1
            )[:, 0]

            final_tok = jnp.where(is_greedy, greedy8[b_1d, accepted_drafts], sampled_final)
            emitted8 = jnp.concatenate([draft7, jnp.zeros((bsz, 1), dtype=jnp.int32)], axis=1)
            emitted8 = emitted8.at[b_1d, accepted_drafts].set(final_tok)
        else:
            assert top_vals is not None and top_ids is not None
            assert temps is not None and top_ps is not None and rng_seed is not None
            q_nuc7 = q_aux7
            k_total = int(top_vals.shape[-1])
            is_greedy = temps <= 1e-5                                                   # (B,)
            safe_t = jnp.where(is_greedy, 1.0, temps)[:, None, None]                    # (B, 1, 1)

            v_f32 = top_vals.astype(jnp.float32)                                        # (B, verify_q, K)
            order = jnp.argsort(-v_f32, axis=-1)
            v_s = jnp.take_along_axis(v_f32, order, axis=-1)
            ids_s = jnp.take_along_axis(top_ids, order, axis=-1)
            scaled = (v_s - v_s[..., :1]) / safe_t
            scaled = jnp.where(v_s > (NEG_INF * 0.5), scaled, -1e9)
            p_raw = jnp.exp(scaled)
            p_raw = p_raw / jnp.maximum(jnp.sum(p_raw, axis=-1, keepdims=True), 1e-12)
            cdf_excl = jnp.cumsum(p_raw, axis=-1) - p_raw
            keep = (cdf_excl < top_ps[:, None, None]) | (jnp.arange(k_total, dtype=jnp.int32)[None, None, :] == 0)
            p_nuc = jnp.where(keep, p_raw, 0.0)
            p_nuc = p_nuc / jnp.maximum(jnp.sum(p_nuc, axis=-1, keepdims=True), 1e-12)  # (B, verify_q, K)

            assert q_draft7 is not None and q_nuc7 is not None and q_ids7 is not None
            assert k_acc is not None and k_res is not None
            p_draft = jnp.sum(
                jnp.where(ids_s[:, :draft_k, :] == draft7[:, :, None], p_nuc[:, :draft_k, :], 0.0),
                axis=-1,
            )                                                                           # (B, draft_k)
            acc_prob = jnp.minimum(1.0, p_draft / jnp.maximum(q_draft7, 1e-12))         # (B, draft_k)
            u_acc = jax.random.uniform(k_acc, (bsz, draft_k), dtype=jnp.float32)
            matches_stoch = u_acc < acc_prob
            matches_greedy = (greedy8[:, :draft_k] == draft7)
            matches = jnp.where(is_greedy[:, None], matches_greedy, matches_stoch)      # (B, draft_k)
            matches, n_accepts = apply_trimmed_verify_rejection(matches, valid_verify_tok)
            accepted_drafts = n_accepts - 1
            has_rej = is_residual_rejection_v3(accepted_drafts, valid_verify_tok)

            p_k = p_nuc[b_1d, accepted_drafts, :]                                       # (B, K)
            ids_k = ids_s[b_1d, accepted_drafts, :]                                     # (B, K)
            rej_step = jnp.minimum(accepted_drafts, draft_k - 1)
            q_nuc_k = q_nuc7[b_1d, rej_step, :]                                         # (B, K)
            q_ids_k = q_ids7[b_1d, rej_step, :]                                         # (B, K)
            q_at_p = jnp.sum(
                jnp.where(q_ids_k[:, None, :] == ids_k[:, :, None], q_nuc_k[:, None, :], 0.0),
                axis=-1,
            )                                                                           # (B, K)
            p_res_unnorm = jnp.where(has_rej[:, None], jnp.maximum(0.0, p_k - q_at_p), p_k)
            res_sum = jnp.sum(p_res_unnorm, axis=-1, keepdims=True)
            p_final = jnp.where(res_sum > 1e-12, p_res_unnorm / jnp.maximum(res_sum, 1e-12), p_k)
            u_res = jax.random.uniform(k_res, (bsz, 1), dtype=jnp.float32)
            cdf_final = jnp.cumsum(p_final, axis=-1)
            last_nz = jnp.max(
                jnp.where(p_final > 0.0, jnp.arange(k_total, dtype=jnp.int32)[None, :], jnp.int32(0)),
                axis=-1,
            )
            pick_idx = jnp.minimum(jnp.sum((cdf_final <= u_res).astype(jnp.int32), axis=-1), last_nz)
            sampled_final = ids_k[b_1d, pick_idx]
            final_tok = jnp.where(is_greedy, greedy8[b_1d, accepted_drafts], sampled_final)

            emitted8 = jnp.concatenate([draft7, jnp.zeros((bsz, 1), dtype=jnp.int32)], axis=1)
            emitted8 = emitted8.at[b_1d, accepted_drafts].set(final_tok)

        bad_verify_tok = greedy8 < 0
        if valid_verify_tok is not None:
            bad_verify_tok &= valid_verify_tok
        row_nonfinite = valid_batch & jnp.any(bad_verify_tok, axis=1)
        emitted8 = jnp.where(row_nonfinite[:, None], jnp.int32(LIVE_NAN_TOKEN_SENTINEL), emitted8)
        emitted8 = jnp.where(valid_batch[:, None], emitted8, jnp.int32(0))
        n_accepts = jnp.where(row_nonfinite, jnp.int32(1), n_accepts)

        # Clamp `n_accepts` at the earliest stop token (`<|content_model_end_sampling|>` / `<|endoftext|>`)
        # BEFORE post-accept KV/ShortConv/DSpark scatter so 0 post-EOS tokens ever enter slot/page state
        # and 100% of completed DSpark turns park cleanly!
        row_ignore_eos = (packed_meta[:, 3] & jnp.int32(2)) != jnp.int32(0)
        if stop_token_ids:
            is_stop = jnp.zeros_like(emitted8, dtype=jnp.bool_)
            for _stid in stop_token_ids:
                is_stop = is_stop | (emitted8 == jnp.int32(_stid))
            is_stop = is_stop & (~row_ignore_eos[:, None])
            j_idx = jnp.arange(verify_q, dtype=jnp.int32)[None, :]
            first_stop_plus1 = jnp.min(
                jnp.where(is_stop, j_idx + jnp.int32(1), jnp.int32(verify_q)),
                axis=1,
            )
            n_accepts = jnp.where(
                valid_batch,
                jnp.minimum(n_accepts, first_stop_plus1),
                jnp.int32(1),
            )
            dspark_hit_stop = jnp.any(
                is_stop & (j_idx < n_accepts[:, None]),
                axis=1,
            )
            dspark_hit_stop |= row_nonfinite
        else:
            dspark_hit_stop = row_nonfinite

        # 5. Post-accept ONLY SWA 1024-slot ring scatter (+ optional 2048-slot Global Near INT8 ring) &
        #    compact ShortConv `[n_accepts : n_accepts + 3]` selection (`-986.6 MB` cluster peak HBM!)
        write_batch = valid_batch & (~row_nonfinite)
        accept_mask = write_batch[:, None] & (jnp.arange(verify_q, dtype=jnp.int32)[None, :] < n_accepts[:, None])
        assert swa_kv_deltas is not None
        if len(swa_kv_deltas) == 8:
            swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40, near_kq_8, near_vq_8, near_ks_8, near_vs_8 = swa_kv_deltas
        else:
            swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40 = swa_kv_deltas
            near_kq_8 = near_vq_8 = near_ks_8 = near_vs_8 = None
        if bsz * verify_q <= 16:
            new_swa_kr, new_swa_vr, new_swa_ks, new_swa_vs, new_swa_ring_pos = update_swa_ring_v3(
                new_slots.swa_k_ring, new_slots.swa_v_ring, new_slots.swa_k_sc, new_slots.swa_v_sc,
                swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40,
                slot_ids, qpos8, accept_mask,
                swa_ring_pos=new_slots.swa_ring_pos,
            )
            if near_kq_8 is not None:
                assert (
                    new_gkv.near_k_ring is not None
                    and new_gkv.near_v_ring is not None
                    and new_gkv.near_k_sc is not None
                    and new_gkv.near_v_sc is not None
                    and new_gkv.near_ring_pos is not None
                    and near_vq_8 is not None
                    and near_ks_8 is not None
                    and near_vs_8 is not None
                )
                upd_nkr, upd_nvr, upd_nks, upd_nvs, upd_nrp = update_swa_ring_v3(
                    new_gkv.near_k_ring, new_gkv.near_v_ring, new_gkv.near_k_sc, new_gkv.near_v_sc,
                    near_kq_8, near_vq_8, near_ks_8, near_vs_8,
                    slot_ids, qpos8, accept_mask,
                    swa_ring_pos=new_gkv.near_ring_pos,
                )
                new_gkv = new_gkv._replace(
                    near_k_ring=upd_nkr,
                    near_v_ring=upd_nvr,
                    near_k_sc=upd_nks,
                    near_v_sc=upd_nvs,
                    near_ring_pos=upd_nrp,
                )
        else:
            new_swa_kr, new_swa_vr, new_swa_ks, new_swa_vs, new_swa_ring_pos = scatter_swa_ring_masked(
                new_slots.swa_k_ring, new_slots.swa_v_ring, new_slots.swa_k_sc, new_slots.swa_v_sc,
                new_slots.swa_ring_pos,
                swa_kq_40, swa_vq_40, swa_ks_40, swa_vs_40,
                slot_ids, qpos8, accept_mask,
            )
            if near_kq_8 is not None:
                assert (
                    new_gkv.near_k_ring is not None
                    and new_gkv.near_v_ring is not None
                    and new_gkv.near_k_sc is not None
                    and new_gkv.near_v_sc is not None
                    and new_gkv.near_ring_pos is not None
                    and near_vq_8 is not None
                    and near_ks_8 is not None
                    and near_vs_8 is not None
                )
                upd_nkr, upd_nvr, upd_nks, upd_nvs, upd_nrp = scatter_swa_ring_masked(
                    new_gkv.near_k_ring, new_gkv.near_v_ring, new_gkv.near_k_sc, new_gkv.near_v_sc,
                    new_gkv.near_ring_pos,
                    near_kq_8, near_vq_8, near_ks_8, near_vs_8,
                    slot_ids, qpos8, accept_mask,
                    ring_size=GLOBAL_NEAR_RING_SIZE,
                )
                new_gkv = new_gkv._replace(
                    near_k_ring=upd_nkr,
                    near_v_ring=upd_nvr,
                    near_k_sc=upd_nks,
                    near_v_sc=upd_nvs,
                    near_ring_pos=upd_nrp,
                )

        # If Global KV wrote unaccepted tail slots beyond `n_accepts` that won't be overwritten on a
        # subsequent step? Note next step's `anchor_pos = old_anchor_pos + n_accepts` ALWAYS overwrites
        # `[old_anchor_pos + n_accepts ..]` cleanly and `seq_lens` bounds attention to `< cur_len`!
        final_slots = SessionSlotStatesV3(
            swa_k_ring=new_swa_kr,
            swa_v_ring=new_swa_vr,
            swa_k_sc=new_swa_ks,
            swa_v_sc=new_swa_vs,
            swa_ring_pos=new_swa_ring_pos,
            conv_k=select_accepted_conv_window_v3(new_slots.conv_k, ck_h, slot_ids, n_accepts, write_batch),
            conv_v=select_accepted_conv_window_v3(new_slots.conv_v, cv_h, slot_ids, n_accepts, write_batch),
            conv_attn_post=select_accepted_conv_window_v3(new_slots.conv_attn_post, cap_h, slot_ids, n_accepts, write_batch),
            conv_ffn_post=select_accepted_conv_window_v3(new_slots.conv_ffn_post, cfp_h, slot_ids, n_accepts, write_batch),
        )

        # 6. On-device DSpark KV commit + `last_f_rnn` update ONLY for accepted positions `[0..n_accepts)`!
        final_dkv = _dspark_commit_core(
            dw,
            dkv,
            taps8,
            qpos8,
            slot_ids,
            accept_mask,
            write_phys8,
            write_offs8,
            rope_freq_base=dspark_rope_freq_base,
        )

        # 7. On-device next-step metadata advance (<2 us, masks any EOS row to valid_batch=0!)
        next_meta = advance_dspark_meta_on_device(
            packed_meta,
            emitted8,
            n_accepts,
            verify_q=verify_q,
            page_size=BLOCKSPEC_PAGE_SIZE,
            hit_stop=dspark_hit_stop,
        )

        return (
            jax.tree.map(lambda a: a[None, ...], new_gkv),
            jax.tree.map(lambda a: a[None, ...], final_slots),
            jax.tree.map(lambda a: a[None, ...], final_dkv),
            emitted8,
            n_accepts,
            next_meta,
        )

    sh = P("tp")
    rep = P()
    in_specs = (sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, sh, rep, rep)
    out_specs = (sh, sh, sh, rep, rep, rep)
    _sharded = jax.shard_map(_run_fused, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)

    def _entry(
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
        dw,
        dkv,
        packed_meta,
        anchor_only=False,
    ):
        return _sharded(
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
            dw,
            dkv,
            packed_meta,
            jnp.asarray(anchor_only, dtype=jnp.bool_),
        )

    return jax.jit(
        _entry,
        donate_argnums=(9, 10, 12),
    )
