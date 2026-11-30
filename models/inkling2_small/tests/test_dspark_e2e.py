"""End-to-end verification for Inkling 2 Small DSpark 5-layer draft, Markov head,
HF `mtp.safetensors` TP=4 loader, bit-exact target sconv rollback, speculative verifier,
and 4-chip TPU `v5p-8` AOT compilation + 291K roofline.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from harness.local_check import check_aot
from models.inkling2_small.dspark import (
    DSparkConfig,
    DSparkKVState,
    add_softcap,
    dspark_block_decode_attention_ref,
    dspark_draft_block,
    dspark_store_context_kv,
    fold_markov_head,
    load_dspark_safetensors,
    make_abstract_dspark_kv_state,
    make_abstract_dspark_weights,
    make_empty_dspark_kv_state,
    markov_gate,
    mix_rmsnorm,
    write_synthetic_dspark_safetensors,
)
from models.inkling2_small.ref.attn_prologue import attn_prologue_decode_ref
from models.inkling2_small.ref.layer_sconv import layer_sconv_decode_ref
from models.inkling2_small.ref.rel_paged_attention import (
    PAGE_SIZE,
    rel_paged_decode_attention_ref,
)
from models.inkling2_small.spec_decode import (
    TargetTapCollector,
    VerifyLayerStateSnapshots,
    committed_context_mask,
    dspark_v5p8_roofline_report,
    dspark_v5p8_roofline_summary,
    rollback_layer_state,
    rollback_sconv_states,
    scatter_verify_kv_pages,
    sconv_verify_step_with_snapshots,
    select_last_committed_taps,
    verify_draft_tokens_greedy,
    verify_draft_tokens_stochastic,
)


def _np_round_bf16_bits(x_f32: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE-754 RNE fp32 -> bf16 -> fp32 matching `_round_bf16` in `ops/dspark.py`."""
    arr = np.asarray(x_f32, dtype=np.float32)
    bits = arr.view(np.uint32)
    # Handle NaN/Inf cleanly; for finite values apply exact RNE bit formula from ops/dspark.py
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(
        0xFFFF0000
    )
    return rounded.view(np.float32)


# ---------------------------------------------------------------------------
# 1. Exact unit parity: mix_rmsnorm, add_softcap, markov_gate, FP64 fold_markov_head
# ---------------------------------------------------------------------------
def test_mix_rmsnorm_exact_parity():
    rng = np.random.default_rng(101)
    rows, taps, hidden = 7, 8, 512
    targets = jnp.asarray(rng.normal(0.0, 1.3, size=(rows, taps, hidden)), dtype=jnp.bfloat16)
    fuse_w = jnp.asarray(rng.normal(0.0, 0.5, size=(6, taps)), dtype=jnp.bfloat16)
    alpha = jax.nn.softmax(fuse_w.astype(jnp.float32), axis=-1)[2]
    weight = jnp.asarray(1.0 + 0.2 * rng.normal(size=(hidden,)), dtype=jnp.bfloat16)
    eps = 1e-6

    got = mix_rmsnorm(targets, alpha, weight, eps=eps)

    # Explicit numpy fp32 tap-by-tap reference matching `_mix_rmsnorm_kernel`
    t_np = np.asarray(targets, dtype=np.float32)
    a_np = np.asarray(alpha, dtype=np.float32)
    w_np = np.asarray(weight, dtype=np.float32)
    mixed = np.zeros((rows, hidden), dtype=np.float32)
    for tap in range(taps):
        mixed = mixed + t_np[:, tap, :] * a_np[tap]
    inv_rms = 1.0 / np.sqrt(np.mean(mixed * mixed, axis=-1, keepdims=True) + np.float32(eps))
    ref = jnp.asarray(mixed * inv_rms * w_np[None, :], dtype=jnp.bfloat16)

    max_abs = float(jnp.max(jnp.abs(got.astype(jnp.float32) - ref.astype(jnp.float32))))
    print(f"\n[mix_rmsnorm] max_abs={max_abs:.3e}")
    assert got.dtype == jnp.bfloat16
    assert max_abs == 0.0


def test_add_softcap_bf16_boundary():
    # Include adversarial pairs where bf16(a + b) != f32(a + b), plus large magnitudes
    a = jnp.array(
        [[1.0, 20.0, -45.0, 0.125, 100.0, -0.00390625, 3.5, 15.25]],
        dtype=jnp.bfloat16,
    )
    b = jnp.array(
        [[1e-4, 0.03125, -15.5, 0.0005, 50.0, 0.00390625, -3.5, 14.75]],
        dtype=jnp.bfloat16,
    )
    softcap = 30.0
    got = add_softcap(a, b, softcap=softcap)

    a_f32 = np.asarray(a, dtype=np.float32)
    b_f32 = np.asarray(b, dtype=np.float32)
    x_bf16 = _np_round_bf16_bits(a_f32 + b_f32)
    ref_f32 = np.float32(softcap) * np.tanh(x_bf16 / np.float32(softcap))
    ref = jnp.asarray(_np_round_bf16_bits(ref_f32), dtype=jnp.bfloat16)

    max_abs = float(jnp.max(jnp.abs(got.astype(jnp.float32) - ref.astype(jnp.float32))))
    print(f"\n[add_softcap] max_abs={max_abs:.3e}")
    assert got.dtype == jnp.bfloat16
    assert max_abs == 0.0
    # Verify capping holds strictly within [-30, 30]
    assert float(jnp.max(jnp.abs(got.astype(jnp.float32)))) <= softcap


def test_markov_gate_all_bf16_rounding_boundaries():
    rng = np.random.default_rng(202)
    rows, rank = 16, 256
    # Mix random f32 (with non-zero low 16 mantissa bits) + exact bf16 half-ULP tie cases
    raw_np = rng.normal(0.0, 2.5, size=(rows, 3 * rank)).astype(np.float32)
    # Inject exact bf16 tie-to-even midpoints into row 0
    raw_np[0, :8] = np.array(
        [1.0 + 2.0**-8, 1.0 + 3.0 * 2.0**-8, -1.0 - 2.0**-8, 0.0, 0.5 + 2.0**-9, 10.0, -10.0, 1e-3],
        dtype=np.float32,
    )
    state_np = rng.normal(0.0, 1.2, size=(rows, rank)).astype(np.float32)
    state = jnp.asarray(state_np, dtype=jnp.bfloat16)
    raw = jnp.asarray(raw_np, dtype=jnp.float32)

    got_state, got_latent = markov_gate(raw, state)

    # Bit-exact NumPy step-by-step reference matching `_markov_gate_kernel` verbatim
    g = _np_round_bf16_bits(raw_np[:, :rank])
    c = _np_round_bf16_bits(raw_np[:, rank : 2 * rank])
    o = _np_round_bf16_bits(raw_np[:, 2 * rank : 3 * rank])
    s = np.asarray(state, dtype=np.float32)

    g = _np_round_bf16_bits(np.float32(1.0) / (np.float32(1.0) + np.exp(-g)))
    c = _np_round_bf16_bits(np.tanh(c))
    keep = _np_round_bf16_bits(g * s)
    one_minus_g = _np_round_bf16_bits(np.float32(1.0) - g)
    update = _np_round_bf16_bits(one_minus_g * c)
    ref_state = jnp.asarray(_np_round_bf16_bits(keep + update), dtype=jnp.bfloat16)
    ref_latent = jnp.asarray(_np_round_bf16_bits(np.tanh(o)), dtype=jnp.bfloat16)

    state_max_abs = float(
        jnp.max(jnp.abs(got_state.astype(jnp.float32) - ref_state.astype(jnp.float32)))
    )
    latent_max_abs = float(
        jnp.max(jnp.abs(got_latent.astype(jnp.float32) - ref_latent.astype(jnp.float32)))
    )
    print(f"\n[markov_gate] state_max_abs={state_max_abs:.3e}, latent_max_abs={latent_max_abs:.3e}")
    assert got_state.dtype == jnp.bfloat16 and got_latent.dtype == jnp.bfloat16
    assert state_max_abs == 0.0
    assert latent_max_abs == 0.0


def test_fold_markov_head_fp64_and_tp4_parity():
    rng = np.random.default_rng(303)
    vocab, hidden, rank, batch = 2048, 512, 64, 5
    lm_head = jnp.asarray(rng.normal(0.0, 0.08, size=(vocab, hidden)), dtype=jnp.bfloat16)
    hidden_out_w = jnp.asarray(rng.normal(0.0, 0.08, size=(hidden, rank)), dtype=jnp.bfloat16)
    hidden_out_b = jnp.asarray(rng.normal(0.0, 0.05, size=(hidden,)), dtype=jnp.bfloat16)
    latent = jnp.asarray(rng.normal(0.0, 0.6, size=(batch, rank)), dtype=jnp.bfloat16)

    # 1. Unsharded FP64 fold vs unfolded `(latent @ hidden_out_w.T + hidden_out_b) @ lm_head.T`
    fw, fb = fold_markov_head(lm_head, hidden_out_w, hidden_out_b, chunk_rows=512)
    folded_bias = (
        fb.astype(jnp.float32)[None, :]
        + jnp.dot(latent, fw.T, preferred_element_type=jnp.float32)
    ).astype(jnp.bfloat16)

    # Exact FP64 unfolded reference
    lat_f64 = np.asarray(latent, dtype=np.float32).astype(np.float64)
    how_f64 = np.asarray(hidden_out_w, dtype=np.float32).astype(np.float64)
    hob_f64 = np.asarray(hidden_out_b, dtype=np.float32).astype(np.float64)
    lm_f64 = np.asarray(lm_head, dtype=np.float32).astype(np.float64)
    unfolded_f64 = (lat_f64 @ how_f64.T + hob_f64[None, :]) @ lm_f64.T
    unfolded_diff = float(np.max(np.abs(np.asarray(folded_bias, dtype=np.float32) - unfolded_f64)))

    # 2. TP=4 vocab-sharded fold parity (must be BIT-EXACT to unsharded fold!)
    v_loc = vocab // 4
    shard_fw, shard_fb = [], []
    for r in range(4):
        lm_r = lm_head[r * v_loc : (r + 1) * v_loc]
        fw_r, fb_r = fold_markov_head(lm_r, hidden_out_w, hidden_out_b, chunk_rows=256)
        shard_fw.append(fw_r)
        shard_fb.append(fb_r)
    cat_fw = jnp.concatenate(shard_fw, axis=0)
    cat_fb = jnp.concatenate(shard_fb, axis=0)

    tp4_fw_diff = float(jnp.max(jnp.abs(cat_fw.astype(jnp.float32) - fw.astype(jnp.float32))))
    tp4_fb_diff = float(jnp.max(jnp.abs(cat_fb.astype(jnp.float32) - fb.astype(jnp.float32))))

    # 3. Verify true FP64 accumulation (even with jax_enable_x64=False) using catastrophic cancellation
    h_cancel = jnp.array([[1e4, -1e4, 0.25, 0.5]], dtype=jnp.bfloat16)
    p_cancel = jnp.array([[1.0], [1.0], [1.0], [0.0]], dtype=jnp.bfloat16)
    b_cancel = jnp.array([1.0, 1.0, 0.0, 1.0], dtype=jnp.bfloat16)
    fw_c, fb_c = fold_markov_head(h_cancel, p_cancel, b_cancel)
    assert float(fw_c[0, 0]) == 0.25
    assert float(fb_c[0]) == 0.5

    print(
        f"\n[fold_markov_head] unfolded_vs_folded_max_abs={unfolded_diff:.3e}, "
        f"tp4_fw_max_abs={tp4_fw_diff:.3e}, tp4_fb_max_abs={tp4_fb_diff:.3e}"
    )
    assert unfolded_diff < 2e-2
    assert tp4_fw_diff == 0.0
    assert tp4_fb_diff == 0.0


# ---------------------------------------------------------------------------
# 2. Synthetic mtp.safetensors -> TP=4 sharded load vs TP=1 5-layer DSpark + Markov
# ---------------------------------------------------------------------------
def test_dspark_safetensors_tp4_vs_tp1_e2e(tmp_path):
    cfg = DSparkConfig(
        hidden_size=256,
        num_hidden_layers=5,
        local_layer_ids=(0, 1, 3, 4),  # layer 2 global
        num_attention_heads=16,        # 4/chip at TP=4
        num_key_value_heads=8,         # 2/chip at TP=4
        head_dim=64,
        intermediate_size=512,         # 128/chip at TP=4
        sliding_window_size=16,        # small window to exercise SWA vs global layer 2!
        block_size=8,
        markov_rank=64,
        target_layer_ids=(5, 11, 17, 23, 29, 35, 41, 48),
        vocab_size=512,                # 128/chip at TP=4
        unpadded_vocab_size=500,
        final_logit_softcapping=30.0,
    )

    ckpt_path = write_synthetic_dspark_safetensors(tmp_path / "mtp.safetensors", cfg, seed=11)
    ckpt_prefixed = write_synthetic_dspark_safetensors(
        tmp_path / "mtp_prefixed.safetensors", cfg, seed=11, prefixed=True
    )

    rng = np.random.default_rng(42)
    b_sz, t_ctx = 3, 22  # t_ctx = 22 > sliding_window_size=16 -> tests local vs global mask!
    lm_head_full = jnp.asarray(rng.normal(0.0, 0.06, size=(cfg.vocab_size, cfg.hidden_size)), dtype=jnp.bfloat16)
    embed_full = jnp.asarray(rng.normal(0.0, 0.08, size=(cfg.vocab_size, cfg.hidden_size)), dtype=jnp.bfloat16)
    embed_norm_w = jnp.asarray(1.0 + 0.05 * rng.normal(size=(cfg.hidden_size,)), dtype=jnp.bfloat16)

    # Collect 8 target taps via TargetTapCollector to verify exact tap pipeline
    collector = TargetTapCollector(target_layer_ids=cfg.target_layer_ids, num_target_layers=48)
    for lid in range(48):
        h = jnp.asarray(rng.normal(0.0, 0.5, size=(b_sz, t_ctx, cfg.hidden_size)), dtype=jnp.bfloat16)
        collector.record_layer_input(lid, h)
    collector.record_final_norm(
        jnp.asarray(rng.normal(0.0, 0.5, size=(b_sz, t_ctx, cfg.hidden_size)), dtype=jnp.bfloat16)
    )
    assert collector.is_complete() and collector.missing_taps() == ()
    context_taps = collector.finalize()  # (B, 22, 8, D)
    assert context_taps.shape == (b_sz, t_ctx, 8, cfg.hidden_size)

    # Heterogeneous valid context lengths [22, 18, 9]
    ctx_counts = jnp.array([22, 18, 9], dtype=jnp.int32)
    ctx_mask = committed_context_mask(ctx_counts, q_group=t_ctx)
    ctx_positions = jnp.broadcast_to(jnp.arange(t_ctx, dtype=jnp.int32)[None, :], (b_sz, t_ctx))
    last_taps = select_last_committed_taps(context_taps, ctx_counts)  # (B, 8, D)
    anchor_ids = jnp.array([17, 255, 490], dtype=jnp.int32)

    # --- TP=1 unsharded reference ---
    w_tp1 = load_dspark_safetensors(
        ckpt_path, lm_head_weight=lm_head_full, config=cfg, tp_rank=0, tp_size=1
    )
    # Also verify prefixed checkpoint loads identically to unprefixed
    w_tp1_pref = load_dspark_safetensors(
        ckpt_prefixed, lm_head_weight=lm_head_full, config=cfg, tp_rank=0, tp_size=1
    )
    for l1, l2 in zip(jax.tree_util.tree_leaves(w_tp1), jax.tree_util.tree_leaves(w_tp1_pref)):
        assert float(jnp.max(jnp.abs(l1.astype(jnp.float32) - l2.astype(jnp.float32)))) == 0.0

    kv_tp1 = make_empty_dspark_kv_state(b_sz, max_pages=4, config=cfg, tp_size=1, page_size=16, seed=7)
    kv_tp1 = dspark_store_context_kv(
        context_taps, ctx_positions, w_tp1, kv_tp1, cfg, context_valid=ctx_mask
    )
    assert np.array_equal(np.asarray(kv_tp1.context_seq_lens), np.asarray(ctx_counts))
    out_tp1 = dspark_draft_block(
        anchor_ids,
        last_taps,
        w_tp1,
        kv_tp1,
        embed_full,
        embed_norm_w,
        lm_head_full,
        cfg,
    )

    # --- TP=4 sharded across 4 chips using real SPMD collectives via jax.vmap(axis_name="tp") ---
    v_loc = cfg.vocab_per_chip(4)
    w_shards = []
    kv_shards = []
    lm_shards = []
    emb_shards = []
    for r in range(4):
        lm_r = lm_head_full[r * v_loc : (r + 1) * v_loc]
        emb_r = embed_full[r * v_loc : (r + 1) * v_loc]
        w_r = load_dspark_safetensors(
            ckpt_path, lm_head_weight=lm_r, config=cfg, tp_rank=r, tp_size=4
        )
        kv_r = make_empty_dspark_kv_state(b_sz, max_pages=4, config=cfg, tp_size=4, page_size=16, seed=7)
        w_shards.append(w_r)
        kv_shards.append(kv_r)
        lm_shards.append(lm_r)
        emb_shards.append(emb_r)

    def _stack(items):
        return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *items)

    w_tp4 = _stack(w_shards)
    kv_tp4 = _stack(kv_shards)
    lm_tp4 = jnp.stack(lm_shards, axis=0)
    emb_tp4 = jnp.stack(emb_shards, axis=0)
    vocab_offsets = jnp.arange(4, dtype=jnp.int32) * jnp.int32(v_loc)

    def _run_tp_rank(w_r, kv_r, lm_r, emb_r, v_off):
        kv_ctx = dspark_store_context_kv(
            context_taps, ctx_positions, w_r, kv_r, cfg, context_valid=ctx_mask
        )
        return dspark_draft_block(
            anchor_ids,
            last_taps,
            w_r,
            kv_ctx,
            emb_r,
            embed_norm_w,
            lm_r,
            cfg,
            collective_fn=lambda x: jax.lax.psum(x.astype(jnp.float32), "tp"),
            vocab_all_gather_fn=lambda x: jax.lax.all_gather(x, "tp", axis=-1, tiled=True),
            vocab_offset=v_off,
        )

    out_tp4 = jax.vmap(_run_tp_rank, axis_name="tp")(w_tp4, kv_tp4, lm_tp4, emb_tp4, vocab_offsets)

    # All 4 TP chips must agree BIT-FOR-BIT on tokens, logits, and final_rnn_state
    for r in range(1, 4):
        assert np.array_equal(
            np.asarray(out_tp4.draft_tokens[0]), np.asarray(out_tp4.draft_tokens[r])
        )
        assert (
            float(
                jnp.max(
                    jnp.abs(
                        out_tp4.draft_logits[0].astype(jnp.float32)
                        - out_tp4.draft_logits[r].astype(jnp.float32)
                    )
                )
            )
            == 0.0
        )
        assert (
            float(
                jnp.max(
                    jnp.abs(
                        out_tp4.final_rnn_state[0].astype(jnp.float32)
                        - out_tp4.final_rnn_state[r].astype(jnp.float32)
                    )
                )
            )
            == 0.0
        )

    # Verify TP=4 context KV caches across all 5 layers match TP=1 BIT-EXACTLY (0.0)
    h_kv_loc = cfg.kv_heads_per_chip(4)
    for r in range(4):
        kv_r_ctx = dspark_store_context_kv(
            context_taps, ctx_positions, w_shards[r], kv_shards[r], cfg, context_valid=ctx_mask
        )
        for li in range(cfg.num_hidden_layers):
            sl = slice(r * h_kv_loc, (r + 1) * h_kv_loc)
            assert (
                float(
                    jnp.max(
                        jnp.abs(
                            kv_r_ctx.k_caches[li].astype(jnp.float32)
                            - kv_tp1.k_caches[li][:, sl].astype(jnp.float32)
                        )
                    )
                )
                == 0.0
            )
            assert (
                float(
                    jnp.max(
                        jnp.abs(
                            kv_r_ctx.v_caches[li].astype(jnp.float32)
                            - kv_tp1.v_caches[li][:, sl].astype(jnp.float32)
                        )
                    )
                )
                == 0.0
            )

    logits_diff = float(
        jnp.max(
            jnp.abs(
                out_tp4.draft_logits[0].astype(jnp.float32)
                - out_tp1.draft_logits.astype(jnp.float32)
            )
        )
    )
    state_diff = float(
        jnp.max(
            jnp.abs(
                out_tp4.final_rnn_state[0].astype(jnp.float32)
                - out_tp1.final_rnn_state.astype(jnp.float32)
            )
        )
    )
    tok1_np = np.asarray(out_tp1.draft_tokens)
    tok4_np = np.asarray(out_tp4.draft_tokens[0])
    tok_match = int(np.sum(tok4_np == tok1_np))
    tok_total = int(tok1_np.size)
    # Any greedy token differing under bf16 reduction order must be a near-tie within 2*logits_diff
    for b in range(b_sz):
        for t in range(cfg.num_speculative_tokens):
            if tok4_np[b, t] != tok1_np[b, t]:
                l1 = np.asarray(out_tp1.draft_logits[b, t], dtype=np.float32)
                gap = float(l1[tok1_np[b, t]] - l1[tok4_np[b, t]])
                assert gap <= 2.0 * logits_diff, (
                    f"Non-tie token flip at b={b}, t={t}: gap={gap:.4e} > 2*{logits_diff:.4e}"
                )

    print(
        f"\n[TP=4 vs TP=1 5-layer DSpark + Markov] ctx_kv_max_abs=0.000e+00, "
        f"logits_max_abs={logits_diff:.3e}, rnn_state_max_abs={state_diff:.3e}, "
        f"greedy_tok_match={tok_match}/{tok_total}"
    )
    assert out_tp4.draft_tokens[0].shape == (b_sz, 7)
    assert out_tp4.draft_logits[0].shape == (b_sz, 7, cfg.vocab_size)
    assert out_tp4.final_rnn_state[0].shape == (b_sz, cfg.markov_rank)
    assert logits_diff < 5e-2
    assert state_diff < 2e-2
    assert tok_match >= tok_total - 1

    # --- Optional INT8 dense mode sanity check ---
    w_tp1_i8 = load_dspark_safetensors(
        ckpt_path,
        lm_head_weight=lm_head_full,
        config=cfg,
        tp_rank=0,
        tp_size=1,
        use_int8_dense=True,
    )
    kv_i8 = make_empty_dspark_kv_state(b_sz, max_pages=4, config=cfg, tp_size=1, page_size=16, seed=7)
    kv_i8 = dspark_store_context_kv(
        context_taps, ctx_positions, w_tp1_i8, kv_i8, cfg, context_valid=ctx_mask, use_pallas_int8=False
    )
    out_i8 = dspark_draft_block(
        anchor_ids,
        last_taps,
        w_tp1_i8,
        kv_i8,
        embed_full,
        embed_norm_w,
        lm_head_full,
        cfg,
        use_pallas_int8=False,
    )
    i8_f32 = out_i8.draft_logits.astype(jnp.float32)
    bf_f32 = out_tp1.draft_logits.astype(jnp.float32)
    i8_diff = float(jnp.max(jnp.abs(i8_f32 - bf_f32)))
    i8_mae = float(jnp.mean(jnp.abs(i8_f32 - bf_f32)))
    i8_cos = float(
        jnp.sum(i8_f32 * bf_f32)
        / (jnp.linalg.norm(i8_f32) * jnp.linalg.norm(bf_f32) + 1e-12)
    )
    print(
        f"[INT8 dense vs BF16 dense 5-layer DSpark] "
        f"logits_max_abs={i8_diff:.3e}, mae={i8_mae:.3e}, cos={i8_cos:.5f}"
    )
    assert i8_diff < 2e-1
    assert i8_mae < 2.5e-2
    assert i8_cos > 0.995


# ---------------------------------------------------------------------------
# 3. Bit-exact 8-token target sconv verify + rollback across ALL 8 counts k=0..7
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("is_local", [True, False], ids=["local_static_kv", "global_dynamic_kv"])
def test_sconv_verify_and_rollback_bit_exact_all_8_counts(is_local: bool):
    rng = np.random.default_rng(707 if is_local else 808)
    b_sz = 8
    q_group = 8
    d = 256
    h_q = 6
    h_kv = 2
    head_dim = 64
    d_rel = 16
    w = 4
    max_pages = 6
    num_pages = b_sz * max_pages

    # Heterogeneous batch B=8 where sequence b accepts EXACTLY b draft tokens (0..7)
    # -> commits num_committed[b] = b + 1 in 1..8!
    # Base positions cover pos=0,1,2 (partial lag masking!), 3, page-crossing 125 & 127, and steady-state!
    base_positions = jnp.array([0, 1, 2, 3, 17, 125, 127, 260], dtype=jnp.int32)
    num_accepted = jnp.arange(b_sz, dtype=jnp.int32)       # [0, 1, 2, 3, 4, 5, 6, 7]
    num_committed = num_accepted + jnp.int32(1)            # [1, 2, 3, 4, 5, 6, 7, 8]

    def _bf16(shape, std=0.6):
        return jnp.asarray(rng.normal(0.0, std, size=shape), dtype=jnp.bfloat16)

    # Initial states before the 8-token verify block
    k_cache_0 = _bf16((num_pages, h_kv, PAGE_SIZE, head_dim), std=0.4)
    v_cache_0 = _bf16((num_pages, h_kv, PAGE_SIZE, head_dim), std=0.4)
    csk_0 = _bf16((w - 1, b_sz, h_kv, head_dim))
    csv_0 = _bf16((w - 1, b_sz, h_kv, head_dim))
    attn_cs_0 = _bf16((w - 1, b_sz, d))
    mlp_cs_0 = _bf16((w - 1, b_sz, d))
    block_tables = jnp.asarray(
        rng.permutation(num_pages).astype(np.int32).reshape(b_sz, max_pages),
        dtype=jnp.int32,
    )

    # Weights
    wk = _bf16((w, h_kv, head_dim), std=0.3)
    wv = _bf16((w, h_kv, head_dim), std=0.3)
    attn_sw = _bf16((w, d), std=0.3)
    mlp_sw = _bf16((w, d), std=0.3)
    q_scale = jnp.asarray(1.0 + 0.1 * rng.normal(size=(h_q, head_dim)), dtype=jnp.bfloat16)
    r_scale = jnp.asarray(1.0 + 0.1 * rng.normal(size=(h_q, d_rel)), dtype=jnp.bfloat16)
    rel_proj = _bf16((d_rel, 1024), std=0.15)

    # 8 verify tokens' pre-conv inputs + 1 subsequent post-rollback decode token
    k_ver = _bf16((b_sz, q_group, h_kv, head_dim))
    v_ver = _bf16((b_sz, q_group, h_kv, head_dim))
    dk_ver = None if is_local else _bf16((b_sz, q_group, h_kv, w), std=0.25)
    dv_ver = None if is_local else _bf16((b_sz, q_group, h_kv, w), std=0.25)
    attn_x_ver = _bf16((b_sz, q_group, d))
    attn_res_ver = _bf16((b_sz, q_group, d))
    mlp_x_ver = _bf16((b_sz, q_group, d))
    mlp_res_ver = _bf16((b_sz, q_group, d))

    # Subsequent single-token decode inputs (after rollback)
    q_next = _bf16((b_sz, h_q, head_dim))
    r_next = _bf16((b_sz, h_q, d_rel))
    k_next = _bf16((b_sz, h_kv, head_dim))
    v_next = _bf16((b_sz, h_kv, head_dim))
    dk_next = None if is_local else _bf16((b_sz, h_kv, w), std=0.25)
    dv_next = None if is_local else _bf16((b_sz, h_kv, w), std=0.25)
    gate_next = _bf16((b_sz, h_q, head_dim))
    sinks_next = jnp.asarray(rng.normal(0.0, 0.3, size=(b_sz, h_q)), dtype=jnp.float32)
    attn_x_next = _bf16((b_sz, d))
    attn_res_next = _bf16((b_sz, d))
    mlp_x_next = _bf16((b_sz, d))
    mlp_res_next = _bf16((b_sz, d))

    # --- PATH A: 8-token verify with snapshots + heterogeneous rollback ---
    k_conv_ver, csk_snaps = sconv_verify_step_with_snapshots(
        k_ver, csk_0, wk, base_positions, dyn=dk_ver
    )
    v_conv_ver, csv_snaps = sconv_verify_step_with_snapshots(
        v_ver, csv_0, wv, base_positions, dyn=dv_ver
    )
    attn_out_ver, attn_snaps = sconv_verify_step_with_snapshots(
        attn_x_ver, attn_cs_0, attn_sw, base_positions, residual=attn_res_ver
    )
    mlp_out_ver, mlp_snaps = sconv_verify_step_with_snapshots(
        mlp_x_ver, mlp_cs_0, mlp_sw, base_positions, residual=mlp_res_ver
    )
    k_cache_ver, v_cache_ver = scatter_verify_kv_pages(
        k_cache_0, v_cache_0, k_conv_ver, v_conv_ver, block_tables, base_positions
    )

    snaps = VerifyLayerStateSnapshots(
        k_cache=k_cache_ver,
        v_cache=v_cache_ver,
        conv_state_k_snaps=csk_snaps,
        conv_state_v_snaps=csv_snaps,
        attn_sconv_snaps=attn_snaps,
        mlp_sconv_snaps=mlp_snaps,
        block_tables=block_tables,
        base_positions=base_positions,
    )
    # Test WITHOUT zeroing rejected KV (proves attention mask ignores rejected slots bit-exactly!)
    rolled = rollback_layer_state(snaps, num_accepted, zero_rejected_kv=False)
    # Also test WITH zero_rejected_kv=True
    rolled_zeroed = rollback_layer_state(snaps, num_accepted, zero_rejected_kv=True)

    # Run subsequent single-token decode step on rolled-back state
    next_positions = rolled.seq_lens  # next token sits at index = new_seq_lens!
    next_seq_lens_after = rolled.seq_lens + jnp.int32(1)
    q_o_a, r_o_a, k_o_a, v_o_a, csk_a, csv_a = attn_prologue_decode_ref(
        q_next,
        r_next,
        k_next,
        v_next,
        rolled.conv_state_k,
        rolled.conv_state_v,
        wk,
        wv,
        dk_next,
        dv_next,
        q_scale,
        r_scale,
        next_positions,
        has_tau=not is_local,
    )
    kc_a, vc_a = scatter_verify_kv_pages(
        rolled.k_cache,
        rolled.v_cache,
        k_o_a[:, None],
        v_o_a[:, None],
        rolled.block_tables,
        next_positions,
    )
    attn_heads_a = rel_paged_decode_attention_ref(
        q_o_a,
        r_o_a,
        rel_proj,
        kc_a,
        vc_a,
        rolled.block_tables,
        next_seq_lens_after,
        gate_next,
        sinks_next,
        is_local=is_local,
        apply_sink=True,
    )
    attn_sc_a, attn_cs_a = layer_sconv_decode_ref(
        attn_x_next, rolled.attn_sconv_state, attn_sw, next_positions, residual=attn_res_next
    )
    mlp_sc_a, mlp_cs_a = layer_sconv_decode_ref(
        mlp_x_next, rolled.mlp_sconv_state, mlp_sw, next_positions, residual=mlp_res_next
    )

    # --- PATH B: Ground-truth sequential 1-token decode of ONLY num_committed[b] tokens per seq ---
    csk_ref_list, csv_ref_list, attn_cs_ref_list, mlp_cs_ref_list = [], [], [], []
    kc_ref = k_cache_0
    vc_ref = v_cache_0
    for b in range(b_sz):
        csk_b = csk_0[:, b : b + 1]
        csv_b = csv_0[:, b : b + 1]
        acs_b = attn_cs_0[:, b : b + 1]
        mcs_b = mlp_cs_0[:, b : b + 1]
        bt_b = block_tables[b : b + 1]
        n_comm = int(num_committed[b])
        for t in range(n_comm):
            pos_t = base_positions[b : b + 1] + jnp.int32(t)
            # Single-token K/V sconv via attn_prologue_decode_ref's exact _decode_sconv_ref
            # (extract pre-clip/norm via sconv_verify_step_with_snapshots with q_group=1 or direct)
            dk_t = None if dk_ver is None else dk_ver[b : b + 1, t]
            dv_t = None if dv_ver is None else dv_ver[b : b + 1, t]
            # Verify against single-token layer_sconv_decode_ref & _decode_sconv_ref
            from models.inkling2_small.ref.attn_prologue import _decode_sconv_ref

            k_t, csk_b = _decode_sconv_ref(k_ver[b : b + 1, t], csk_b, wk, dk_t, pos_t)
            v_t, csv_b = _decode_sconv_ref(v_ver[b : b + 1, t], csv_b, wv, dv_t, pos_t)
            ao_t, acs_b = layer_sconv_decode_ref(
                attn_x_ver[b : b + 1, t], acs_b, attn_sw, pos_t, residual=attn_res_ver[b : b + 1, t]
            )
            mo_t, mcs_b = layer_sconv_decode_ref(
                mlp_x_ver[b : b + 1, t], mcs_b, mlp_sw, pos_t, residual=mlp_res_ver[b : b + 1, t]
            )
            # Every committed verify output must be BIT-EXACT (max_abs == 0.0)!
            assert float(jnp.max(jnp.abs(k_conv_ver[b, t].astype(jnp.float32) - k_t[0].astype(jnp.float32)))) == 0.0
            assert float(jnp.max(jnp.abs(v_conv_ver[b, t].astype(jnp.float32) - v_t[0].astype(jnp.float32)))) == 0.0
            assert float(jnp.max(jnp.abs(attn_out_ver[b, t].astype(jnp.float32) - ao_t[0].astype(jnp.float32)))) == 0.0
            assert float(jnp.max(jnp.abs(mlp_out_ver[b, t].astype(jnp.float32) - mo_t[0].astype(jnp.float32)))) == 0.0

            kc_ref, vc_ref = scatter_verify_kv_pages(
                kc_ref, vc_ref, k_t[:, None], v_t[:, None], bt_b, pos_t
            )

        csk_ref_list.append(csk_b)
        csv_ref_list.append(csv_b)
        attn_cs_ref_list.append(acs_b)
        mlp_cs_ref_list.append(mcs_b)

    csk_ref = jnp.concatenate(csk_ref_list, axis=1)
    csv_ref = jnp.concatenate(csv_ref_list, axis=1)
    attn_cs_ref = jnp.concatenate(attn_cs_ref_list, axis=1)
    mlp_cs_ref = jnp.concatenate(mlp_cs_ref_list, axis=1)
    seq_lens_ref = base_positions + num_committed

    # Run identical subsequent single-token decode step on ground-truth sequential state
    q_o_b, r_o_b, k_o_b, v_o_b, csk_b_next, csv_b_next = attn_prologue_decode_ref(
        q_next,
        r_next,
        k_next,
        v_next,
        csk_ref,
        csv_ref,
        wk,
        wv,
        dk_next,
        dv_next,
        q_scale,
        r_scale,
        seq_lens_ref,
        has_tau=not is_local,
    )
    kc_b, vc_b = scatter_verify_kv_pages(
        kc_ref, vc_ref, k_o_b[:, None], v_o_b[:, None], block_tables, seq_lens_ref
    )
    attn_heads_b = rel_paged_decode_attention_ref(
        q_o_b,
        r_o_b,
        rel_proj,
        kc_b,
        vc_b,
        block_tables,
        seq_lens_ref + jnp.int32(1),
        gate_next,
        sinks_next,
        is_local=is_local,
        apply_sink=True,
    )
    attn_sc_b, attn_cs_b = layer_sconv_decode_ref(
        attn_x_next, attn_cs_ref, attn_sw, seq_lens_ref, residual=attn_res_next
    )
    mlp_sc_b, mlp_cs_b = layer_sconv_decode_ref(
        mlp_x_next, mlp_cs_ref, mlp_sw, seq_lens_ref, residual=mlp_res_next
    )

    def _max_abs(x, y):
        return float(jnp.max(jnp.abs(x.astype(jnp.float32) - y.astype(jnp.float32))))

    errs = {
        "rolled_csk": _max_abs(rolled.conv_state_k, csk_ref),
        "rolled_csv": _max_abs(rolled.conv_state_v, csv_ref),
        "rolled_attn_cs": _max_abs(rolled.attn_sconv_state, attn_cs_ref),
        "rolled_mlp_cs": _max_abs(rolled.mlp_sconv_state, mlp_cs_ref),
        "next_k_out": _max_abs(k_o_a, k_o_b),
        "next_v_out": _max_abs(v_o_a, v_o_b),
        "next_attn_heads": _max_abs(attn_heads_a, attn_heads_b),
        "next_attn_sconv": _max_abs(attn_sc_a, attn_sc_b),
        "next_mlp_sconv": _max_abs(mlp_sc_a, mlp_sc_b),
        "next_csk": _max_abs(csk_a, csk_b_next),
        "next_csv": _max_abs(csv_a, csv_b_next),
        "next_attn_cs": _max_abs(attn_cs_a, attn_cs_b),
        "next_mlp_cs": _max_abs(mlp_cs_a, mlp_cs_b),
    }
    mode_tag = "local/static" if is_local else "global/dynamic"
    print(f"\n[sconv rollback BIT-EXACT ({mode_tag}, k=0..7)] max_abs={max(errs.values()):.3e} | {errs}")
    assert np.array_equal(np.asarray(rolled.seq_lens), np.asarray(seq_lens_ref))
    for name, val in errs.items():
        assert val == 0.0, f"{name} mismatch: {val}"

    # Verify zero_rejected_kv=True strictly zeroes slots >= new_seq_lens while preserving active slots
    for b in range(b_sz):
        bp = int(base_positions[b])
        nc = int(num_committed[b])
        for t in range(nc, q_group):
            pos = bp + t
            phys = int(block_tables[b, pos // PAGE_SIZE])
            off = pos % PAGE_SIZE
            assert float(jnp.max(jnp.abs(rolled_zeroed.k_cache[phys, :, off, :]))) == 0.0
            assert float(jnp.max(jnp.abs(rolled_zeroed.v_cache[phys, :, off, :]))) == 0.0


# ---------------------------------------------------------------------------
# 4. Greedy & Stochastic Speculative Verifier Tests (0%, 100%, & Distribution)
# ---------------------------------------------------------------------------
def test_verify_draft_tokens_greedy():
    b_sz, k, vocab = 8, 7, 32
    rng = np.random.default_rng(505)
    target_ids = rng.integers(0, vocab, size=(b_sz, k + 1), dtype=np.int32)
    # Construct logits peaking sharply at target_ids
    target_logits = jnp.full((b_sz, k + 1, vocab), -10.0, dtype=jnp.bfloat16)
    b_idx = jnp.arange(b_sz)[:, None]
    t_idx = jnp.arange(k + 1)[None, :]
    target_logits = target_logits.at[b_idx, t_idx, target_ids].set(10.0)

    # Sequence b matches first b draft tokens, mismatches at b (if b < 7), and matches again at b+1
    # (proving prefix-only acceptance!)
    draft_tokens = np.array(target_ids[:, :k], copy=True)
    for b in range(k):
        draft_tokens[b, b] = (draft_tokens[b, b] + 1) % vocab

    res = verify_draft_tokens_greedy(jnp.asarray(draft_tokens), target_logits, pad_token_id=-1)
    expected_acc = np.arange(b_sz, dtype=np.int32)
    expected_comm = expected_acc + 1
    expected_anchor = np.array([target_ids[b, b] for b in range(b_sz)], dtype=np.int32)

    assert np.array_equal(np.asarray(res.num_accepted), expected_acc)
    assert np.array_equal(np.asarray(res.num_committed), expected_comm)
    assert np.array_equal(np.asarray(res.next_anchor), expected_anchor)
    for b in range(b_sz):
        emitted = np.asarray(res.accepted_tokens[b])
        assert np.array_equal(emitted[:b], target_ids[b, :b])
        assert emitted[b] == target_ids[b, b]
        assert np.all(emitted[b + 1 :] == -1)


def test_verify_draft_tokens_stochastic_extremes_and_distribution():
    k, vocab = 7, 8
    # 1. Extreme case: 0% accept (disjoint support where target puts 0 prob on draft_tokens)
    target_logits_0 = jnp.full((4, k + 1, vocab), -100.0, dtype=jnp.float32)
    target_logits_0 = target_logits_0.at[:, :, 5].set(0.0)  # target puts 100% prob on token 5
    draft_logits_0 = jnp.full((4, k, vocab), -100.0, dtype=jnp.float32)
    draft_logits_0 = draft_logits_0.at[:, :, 2].set(0.0)    # draft puts 100% prob on token 2
    draft_toks_0 = jnp.full((4, k), 2, dtype=jnp.int32)

    res0 = verify_draft_tokens_stochastic(
        draft_toks_0, draft_logits_0, target_logits_0, jax.random.PRNGKey(0), temperature=1.0
    )
    assert np.all(np.asarray(res0.num_accepted) == 0)
    assert np.all(np.asarray(res0.num_committed) == 1)
    assert np.all(np.asarray(res0.next_anchor) == 5)

    # 2. Extreme case: 100% accept (draft_logits == target_logits[:, :k])
    rng = np.random.default_rng(606)
    shared_logits = jnp.asarray(rng.normal(0.0, 1.5, size=(16, k, vocab)), dtype=jnp.float32)
    bonus_logits = jnp.full((16, 1, vocab), -100.0, dtype=jnp.float32).at[:, :, 7].set(0.0)
    target_logits_100 = jnp.concatenate([shared_logits, bonus_logits], axis=1)
    draft_toks_100 = jax.random.categorical(jax.random.PRNGKey(1), shared_logits, axis=-1).astype(
        jnp.int32
    )
    res100 = verify_draft_tokens_stochastic(
        draft_toks_100, shared_logits, target_logits_100, jax.random.PRNGKey(2), temperature=1.0
    )
    assert np.all(np.asarray(res100.num_accepted) == k)
    assert np.all(np.asarray(res100.num_committed) == k + 1)
    assert np.all(np.asarray(res100.next_anchor) == 7)

    # 3. Statistical target-distribution preservation check (Leviathan et al. Theorem 1)
    n_trials = 80_000
    p_logits = jnp.array([1.2, -0.4, 0.7, -1.1, 0.2, 1.5, -0.8, 0.1], dtype=jnp.float32)
    q_logits = jnp.array([-0.5, 1.3, 0.1, 0.8, -0.6, 0.4, 1.1, -0.9], dtype=jnp.float32)
    p_true = np.asarray(jax.nn.softmax(p_logits))
    q_true = np.asarray(jax.nn.softmax(q_logits))
    theoretical_accept = float(np.sum(np.minimum(p_true, q_true)))

    k_draft, k_ver = jax.random.split(jax.random.PRNGKey(999), 2)
    d_toks = jax.random.categorical(k_draft, q_logits, shape=(n_trials, 1)).astype(jnp.int32)
    d_log = jnp.broadcast_to(q_logits[None, None, :], (n_trials, 1, vocab))
    t_log = jnp.broadcast_to(p_logits[None, None, :], (n_trials, 2, vocab))

    res_stat = verify_draft_tokens_stochastic(d_toks, d_log, t_log, k_ver, temperature=1.0)
    emitted_first = np.asarray(res_stat.accepted_tokens[:, 0])
    empirical_p = np.bincount(emitted_first, minlength=vocab) / float(n_trials)
    empirical_accept = float(np.mean(np.asarray(res_stat.num_accepted)))

    tv_dist = 0.5 * float(np.sum(np.abs(empirical_p - p_true)))
    max_prob_err = float(np.max(np.abs(empirical_p - p_true)))
    acc_err = abs(empirical_accept - theoretical_accept)
    print(
        f"\n[stochastic verify N={n_trials}] TV_dist={tv_dist:.4f}, "
        f"max_prob_err={max_prob_err:.4f}, accept={empirical_accept:.4f} "
        f"(theory={theoretical_accept:.4f}, err={acc_err:.4f})"
    )
    assert tv_dist < 0.008
    assert max_prob_err < 0.006
    assert acc_err < 0.008


# ---------------------------------------------------------------------------
# 5. Full 5-layer DSpark TPU v5p AOT compilation (B=1 & B=16) + 291K Roofline
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("batch_size,use_int8", [(1, False), (16, False), (16, True)])
def test_dspark_v5p_aot_full_5layer_production_shapes(batch_size: int, use_int8: bool):
    cfg = DSparkConfig()  # Exact Inkling 2 Small: D=4608, I=18432 (4608/chip), 12Q/2KV, 5L, r=256
    tp_size = 4
    v_loc = cfg.vocab_per_chip(tp_size)  # 50256
    s = jax.ShapeDtypeStruct

    weights = make_abstract_dspark_weights(cfg, tp_size=tp_size, use_int8_dense=use_int8)
    kv_state = make_abstract_dspark_kv_state(
        batch_size=batch_size, max_pages=16, config=cfg, tp_size=tp_size
    )
    anchor_ids = s((batch_size,), jnp.int32)
    last_taps = s((batch_size, cfg.num_taps, cfg.hidden_size), jnp.bfloat16)
    embed_tokens = s((v_loc, cfg.hidden_size), jnp.bfloat16)
    embed_norm_w = s((cfg.hidden_size,), jnp.bfloat16)
    lm_head_w = s((v_loc, cfg.hidden_size), jnp.bfloat16)

    def _draft_step(anc, taps, w, kv, emb, enw, lmh):
        return dspark_draft_block(
            anc,
            taps,
            w,
            kv,
            emb,
            enw,
            lmh,
            cfg,
            block_attn_fn=dspark_block_decode_attention_ref,
            use_pallas_int8=use_int8,
        )

    aot = check_aot(
        _draft_step,
        (anchor_ids, last_taps, weights, kv_state, embed_tokens, embed_norm_w, lm_head_w),
        target="v5p",
    )
    prec = "INT8-Pallas" if use_int8 else "BF16"
    print(f"\n[DSpark 5L + Markov AOT v5p | B={batch_size} | {prec}] {aot.summary()}")
    assert aot.device_kind
    assert aot.generated_code_bytes > 0


def test_dspark_v5p8_291k_roofline_summary():
    report_bf16 = dspark_v5p8_roofline_report(
        ctx_len=291_000, batch_sizes=(1, 4, 16), kv_mode="int8", dspark_dense_int8=False
    )
    report_i8 = dspark_v5p8_roofline_report(
        ctx_len=291_000, batch_sizes=(1, 4, 16), kv_mode="int8", dspark_dense_int8=True
    )
    summary_bf16 = dspark_v5p8_roofline_summary(
        ctx_len=291_000, batch_sizes=(1, 4, 16), kv_mode="int8", dspark_dense_int8=False
    )
    summary_i8 = dspark_v5p8_roofline_summary(
        ctx_len=291_000, batch_sizes=(1, 4, 16), kv_mode="int8", dspark_dense_int8=True
    )
    print("\n" + summary_bf16)
    print("\n" + summary_i8)

    # Sanity assertions on HBM3 budget & roofline physics
    assert 0.85 < report_bf16.memory.dspark_weights_gib_per_chip < 1.00
    assert 0.45 < report_i8.memory.dspark_weights_gib_per_chip < 0.60
    assert report_bf16.memory.max_sessions_after >= 16  # 16+ concurrent 291K sessions on v5p-8!
    for row in report_bf16.batches:
        assert row.active_experts_verify > row.active_experts_plain
        assert 1.0 < row.break_even_tokens < 4.5
        assert 0.0 < row.break_even_alpha < 0.90
        assert row.speedup_at_ek4_5 > 1.5
