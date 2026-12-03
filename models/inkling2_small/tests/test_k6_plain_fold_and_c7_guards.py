"""Verification suite for K6 (plain-decode fold into fused DSpark), C7 (ici_wire_mode + shard_post_conv guard), and S8 (required route_scale).

Covers:
  1. K6 — Warmup program reduction:
       - `build_tiered_warmup_plan()` emits 4 essential decode shapes (down from 8) and 12
         secondary decode shapes (down from 24), with ZERO `DecodeShape(..., plain=True)` entries.
       - With vision + DSpark, foreground boot compiles 7 essential programs (down from 11).
  2. K6 — Traced `anchor_only` scalar inside `_make_fused_dspark_step_fn`:
       - Across all 3 `stochastic_mode` regimes (`greedy`, `full_vocab`, `top_p`), a SINGLE compiled
         executable handles both `anchor_only=False` (speculative multi-token accept) and
         `anchor_only=True` (0 draft tokens accepted -> `n_accepts == 1`, only slot 0 committed to
         KV / ShortConv / DSpark state, and stochastic sampling draws from the unmodified target
         distribution `p_0` rather than the rejection residual `max(0, p_0 - q_0)`).
  3. K6 — End-to-end `LiveTPUv3Engine` folded plain decode, async chaining, & DSpark state sync:
       - With `dspark_weights` active, `decode_step_plain`, `submit_plain_step`, and
         `submit_plain_step_from_meta` dispatch through `_fused_dspark_fns` (`anchor_only=True`)
         and compile ZERO `_plain_decode_fns` / `_plain_decode_compiled` programs.
       - Interleaving `decode_step_plain` -> `decode_step_dspark` -> `decode_step_plain` keeps
         DSpark state (`dkv`) 100% synchronized and matches a standalone `dspark_weights=None`
         engine bit-for-bit.
       - Near-`max_context` (`len(token_ids) == max_context - 1`) plain fallback succeeds with
         only 1 token of headroom and zero `_plain_decode_fns`.
       - Without DSpark (`dspark_weights=None`), `_plain_decode_fns` still handles plain decode
         cleanly with `_fused_dspark_fns == {}`.
  4. C7 — `LiveTPUv3Engine.__init__` rejects `shard_post_conv=True` with `ici_wire_mode != "bf16"`:
       - Fails fast with a clear `ValueError` for `"int8"`, `"fp8_e4m3"`, `"auto"`, and mixed-case
         variants; accepts `(shard_post_conv=True, ici_wire_mode="bf16")` and
         `(shard_post_conv=False, ici_wire_mode=...)`.
  5. S8 — Required keyword-only `route_scale` across `inplace_kv_router.py`:
       - Every router entrypoint has `inspect.Parameter.empty` default, raises `TypeError` if
         omitted, and matches `ROUTE_SCALE` (`8.0`) scaling when passed explicitly.
"""

from __future__ import annotations

import inspect
import os

# Must run before jax initializes so multi-chip engine tests see 4 CPU devices when run standalone.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from models.inkling2_small.kernels import inplace_kv_router as router_mod
from models.inkling2_small.serving import engine as engine_mod
from models.inkling2_small.serving.engine import LiveTPUv3Engine
from models.inkling2_small.serving.warmup_planner import build_tiered_warmup_plan
from models.inkling2_small.spec import ROUTE_SCALE
from models.inkling2_small.tests.test_flash_swa_and_optimizations import _make_tiny_4chip_v3_bundle


# ---------------------------------------------------------------------------
# 1. K6 — Warmup Plan Counts (11 -> 7 Essential, -12 Secondary Plain)
# ---------------------------------------------------------------------------
def test_k6_warmup_plan_drops_all_plain_decode_shapes():
    plan = build_tiered_warmup_plan()
    assert len(plan.essential.prefill) == 1
    assert len(plan.essential.decode) == 4
    assert len(plan.secondary.decode) == 12
    assert all(not s.plain for s in plan.select("all").decode)

    plan_vis = build_tiered_warmup_plan(include_vision=True)
    # Essential boot with vision + DSpark: 2 prefill + 1 shared commit + 4 decode = 7 programs.
    assert len(plan_vis.essential.prefill) == 2
    assert len(plan_vis.essential.decode) == 4
    assert all(not s.plain for s in plan_vis.select("all").decode)


# ---------------------------------------------------------------------------
# 2. K6 — Traced `anchor_only` Scalar in `_make_fused_dspark_step_fn`
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("stochastic_mode", ["greedy", "full_vocab", "top_p"])
def test_k6_fused_dspark_anchor_only_forces_single_token_and_exact_target_dist(
    monkeypatch, stochastic_mode: str
):
    """One compiled executable handles both `anchor_only=False` and `anchor_only=True`:
    - `anchor_only=False`: accepts matching draft tokens (`n_accepts == 2`), commits 2 slots.
    - `anchor_only=True`: forces 0 draft accepts (`n_accepts == 1`), masks `valid_tok_mask[:, 1:] = False`,
      commits ONLY slot 0 to SWA / ShortConv / DSpark, and samples from exact target `p_0`
      (NOT residual `max(0, p_0 - q_0)`!).
    """
    devs = jax.local_devices(backend="cpu")
    n_chips = 4 if len(devs) >= 4 else 1
    mesh = Mesh(np.asarray(devs[:n_chips]), ("tp",))
    sh_tp = NamedSharding(mesh, P("tp"))
    sh_rep = NamedSharding(mesh, P())

    bsz = 64 if stochastic_mode != "greedy" else 4
    draft_k = 1
    verify_q = 2
    v_loc = 32
    v_tot = n_chips * v_loc

    # Target puts 100% probability mass on token 5 at position 0, and token 9 at position 1.
    # Draft proposes token 5 with q_prob = 1.0!
    # CRITICAL CHECK: if `anchor_only=True` erroneously treated slot 0 as a rejection (`has_rej=True`),
    # residual `p_0 - q_0 = 0` would collapse or distort a mixed distribution; so for stochastic modes
    # we use a 2-token target (p(5)=0.6, p(11)=0.4) vs a draft peaking at q(5)=0.95, q(11)=0.05:
    #   - residual `norm(max(0, p - q))` puts 100% mass on token 11!
    #   - unmodified target `p_0` puts 60% on token 5 and 40% on token 11!
    tgt_logits = np.full((v_tot,), -40.0, dtype=np.float32)
    if stochastic_mode == "greedy":
        tgt_logits[5] = 8.0
        tgt_logits[11] = 2.0
    else:
        tgt_logits[5] = float(np.log(0.6))
        tgt_logits[11] = float(np.log(0.4))

    q_ids64 = np.arange(min(64, v_tot), dtype=np.int32)
    q_p64 = np.zeros((len(q_ids64),), dtype=np.float32)
    q_p64[5] = 0.95
    q_p64[11] = 0.05

    def _fake_draft_core(_te, *_a, **_kw):
        d7 = jnp.full((bsz, draft_k), 5, dtype=jnp.int32)
        if stochastic_mode == "greedy":
            return d7, None, None, None, None
        qd7 = jnp.full((bsz, draft_k), 0.95, dtype=jnp.float32)
        qp = jnp.broadcast_to(jnp.asarray(q_p64, dtype=jnp.float32)[None, None, :], (bsz, draft_k, len(q_ids64)))
        qi = jnp.broadcast_to(jnp.asarray(q_ids64, dtype=jnp.int32)[None, None, :], (bsz, draft_k, len(q_ids64)))
        return d7, qd7, qp, qi, None

    def _fake_target_fwd(token_embd, *_a, valid_tok_mask=None, **_kw):
        lg_1d = token_embd[:, 0]  # (v_loc,)
        logits_loc8 = jnp.broadcast_to(lg_1d[None, None, :], (bsz, verify_q, v_loc))
        g8 = jnp.broadcast_to(jnp.asarray([5, 9], dtype=jnp.int32)[None, :], (bsz, verify_q))
        if stochastic_mode == "top_p":
            k_tot = min(32, v_tot)
            tv = jnp.broadcast_to(jnp.asarray(tgt_logits[:k_tot], dtype=jnp.float32)[None, None, :], (bsz, verify_q, k_tot))
            ti = jnp.broadcast_to(jnp.arange(k_tot, dtype=jnp.int32)[None, None, :], (bsz, verify_q, k_tot))
        else:
            tv = ti = None
        # Record `valid_tok_mask` into `gkv` so we can assert slots 1..verify_q-1 are masked out!
        gkv_mask_rec = (
            valid_tok_mask.astype(jnp.int32)
            if valid_tok_mask is not None
            else jnp.ones((bsz, verify_q), dtype=jnp.int32)
        )
        z_conv = jnp.zeros((1, bsz, 3, 1), dtype=jnp.bfloat16)
        swa_d = (
            jnp.zeros((1, bsz, 2, verify_q, 1), jnp.int8),
            jnp.zeros((1, bsz, 2, verify_q, 1), jnp.int8),
            jnp.zeros((1, bsz, 2, verify_q), jnp.bfloat16),
            jnp.zeros((1, bsz, 2, verify_q), jnp.bfloat16),
        )
        taps8 = jnp.zeros((bsz, verify_q, 8, 1), dtype=jnp.bfloat16)
        return (
            gkv_mask_rec,
            engine_mod.SessionSlotStatesV3(
                *(jnp.zeros((bsz, verify_q), jnp.int32) for _ in range(9))
            ),
            g8,
            tv,
            ti,
            taps8,
            z_conv,
            z_conv,
            z_conv,
            z_conv,
            swa_d,
            logits_loc8 if stochastic_mode == "full_vocab" else None,
        )

    def _record_swa(kr, vr, ks, vs, *args, swa_ring_pos=None):
        accept_mask = args[-1]
        return accept_mask.astype(jnp.int32), vr, ks, vs, swa_ring_pos

    def _record_swa_masked(kr, vr, ks, vs, rp, *args, **kwargs):
        accept_mask = args[-1]
        return accept_mask.astype(jnp.int32), vr, ks, vs, rp

    def _record_conv(st, _h, _sids, n_acc, write_b):
        return jnp.broadcast_to(jnp.where(write_b, n_acc, 0)[:, None], st.shape)

    def _record_dspark_commit(_dw, _dkv, _taps, _qpos, _sids, accept_mask, *_a, **_kw):
        return accept_mask.astype(jnp.int32)

    monkeypatch.setattr(engine_mod, "_dspark_draft7_core", _fake_draft_core)
    monkeypatch.setattr(engine_mod, "_target_forward_core", _fake_target_fwd)
    monkeypatch.setattr(engine_mod, "update_swa_ring_v3", _record_swa)
    monkeypatch.setattr(engine_mod, "scatter_swa_ring_masked", _record_swa_masked)
    monkeypatch.setattr(engine_mod, "select_accepted_conv_window_v3", _record_conv)
    monkeypatch.setattr(engine_mod, "_dspark_commit_core", _record_dspark_commit)

    step_fn = engine_mod._make_fused_dspark_step_fn(
        mesh,
        num_layers=6,
        group_size=96,
        log_scale_floor=128000,
        log_scale_alpha=0.1,
        situ_beta=1.0,
        situ_linear_beta=1.0,
        qk_clip=1.0,
        rel_clip_thr=1.0,
        route_scale=ROUTE_SCALE,
        final_logit_softcapping=30.0,
        unpadded_vocab_size=v_tot,
        moe_max_tiles=1,
        dspark_rope_freq_base=1e6,
        dspark_final_logit_softcapping=30.0,
        dspark_unpadded_vocab_size=v_tot,
        stochastic_mode=stochastic_mode,
        draft_depth=draft_k,
    )

    hdr = 4 + 2 * verify_q + 5
    meta_np = np.zeros((bsz, hdr + 1), dtype=np.int32)
    meta_np[:, 1] = 10
    meta_np[:, 2] = np.arange(bsz, dtype=np.int32)
    meta_np[:, 3] = 1
    meta_np[:, 4 + 2 * verify_q + 0] = np.float32(0.0 if stochastic_mode == "greedy" else 1.0).view(np.int32)
    meta_np[:, 4 + 2 * verify_q + 1] = np.float32(1.0 if stochastic_mode != "top_p" else 0.99).view(np.int32)
    meta_np[0, 4 + 2 * verify_q + 2] = np.uint32(12345).view(np.int32)

    tok_embd_arg = jax.device_put(jnp.asarray(tgt_logits.reshape(n_chips, v_loc, 1)), sh_tp)
    w_args = tuple(jax.device_put(jnp.zeros((n_chips, 1), dtype=jnp.int32), sh_tp) for _ in range(8))
    dw_arg = jax.device_put(jnp.zeros((n_chips, 1), dtype=jnp.int32), sh_tp)

    def _fresh_state():
        gkv_s = jax.device_put(jnp.zeros((n_chips, bsz, verify_q), dtype=jnp.int32), sh_tp)
        slots_s = engine_mod.SessionSlotStatesV3(
            *(jax.device_put(jnp.zeros((n_chips, bsz, verify_q), dtype=jnp.int32), sh_tp) for _ in range(9))
        )
        dkv_s = jax.device_put(jnp.zeros((n_chips, bsz, verify_q), dtype=jnp.int32), sh_tp)
        return gkv_s, slots_s, dkv_s

    # Lower & compile ONCE with abstract `anchor_only` bool scalar!
    gkv0, slots0, dkv0 = _fresh_state()
    meta_j = jax.device_put(jnp.asarray(meta_np), sh_rep)
    compiled = step_fn.lower(
        tok_embd_arg, *w_args, gkv0, slots0, dw_arg, dkv0, meta_j, jax.device_put(np.bool_(False), sh_rep)
    ).compile()

    # 1) Run with `anchor_only=False` -> speculative accepts occur (`n_accepts == 2` on accepted rows)
    gkv_f, slots_f, dkv_f, em_f, n_acc_f, next_m_f = compiled(
        tok_embd_arg, *w_args, gkv0, slots0, dw_arg, dkv0, meta_j, jax.device_put(np.bool_(False), sh_rep)
    )
    assert np.all(np.asarray(gkv_f)[0] == 1)  # all verify slots valid
    if stochastic_mode == "greedy":
        np.testing.assert_array_equal(np.asarray(n_acc_f), np.full((bsz,), 2, dtype=np.int32))
        np.testing.assert_array_equal(np.asarray(em_f), np.tile(np.array([5, 9], dtype=np.int32), (bsz, 1)))
        np.testing.assert_array_equal(np.asarray(next_m_f)[:, 1], np.full((bsz,), 12, dtype=np.int32))
    else:
        assert int(np.sum(np.asarray(n_acc_f) == 2)) > 0

    # 2) Run the EXACT SAME compiled executable with `anchor_only=True` -> 0 draft accepts!
    gkv1, slots1, dkv1 = _fresh_state()
    gkv_t, slots_t, dkv_t, em_t, n_acc_t, next_m_t = compiled(
        tok_embd_arg, *w_args, gkv1, slots1, dw_arg, dkv1, meta_j, jax.device_put(np.bool_(True), sh_rep)
    )
    np.testing.assert_array_equal(np.asarray(n_acc_t), np.ones((bsz,), dtype=np.int32))
    # Only slot 0 valid in target forward, SWA scatter, ShortConv commit, and DSpark commit!
    expected_mask = np.zeros((bsz, verify_q), dtype=np.int32)
    expected_mask[:, 0] = 1
    np.testing.assert_array_equal(np.asarray(gkv_t)[0], expected_mask)
    np.testing.assert_array_equal(np.asarray(slots_t.swa_k_ring)[0], expected_mask)
    np.testing.assert_array_equal(np.asarray(slots_t.conv_k)[0, :, 0], np.ones((bsz,), dtype=np.int32))
    np.testing.assert_array_equal(np.asarray(dkv_t)[0], expected_mask)
    # `advance_dspark_meta_on_device` advanced anchor_pos by exactly 1 (10 -> 11) and anchor_tok = em_t[:, 0]!
    np.testing.assert_array_equal(np.asarray(next_m_t)[:, 1], np.full((bsz,), 11, dtype=np.int32))
    np.testing.assert_array_equal(np.asarray(next_m_t)[:, 0], np.asarray(em_t)[:, 0])

    if stochastic_mode == "greedy":
        np.testing.assert_array_equal(np.asarray(em_t)[:, 0], np.full((bsz,), 5, dtype=np.int32))
    else:
        # Collect 20 rounds (1,280 samples) with `anchor_only=True` and confirm empirical P(5) ≈ 0.60
        # (a residual-buggy implementation would produce P(5) == 0.00!).
        tok5_hits = 0
        total_draws = 0
        for r_i in range(20):
            m_r = meta_np.copy()
            m_r[0, 4 + 2 * verify_q + 2] = np.uint32(50_000 + r_i * 997).view(np.int32)
            g_r, s_r, d_r = _fresh_state()
            _, _, _, em_r, n_acc_r, _ = compiled(
                tok_embd_arg, *w_args, g_r, s_r, dw_arg, d_r,
                jax.device_put(jnp.asarray(m_r), sh_rep),
                jax.device_put(np.bool_(True), sh_rep),
            )
            np.testing.assert_array_equal(np.asarray(n_acc_r), np.ones((bsz,), dtype=np.int32))
            p0 = np.asarray(em_r)[:, 0]
            assert set(int(x) for x in p0).issubset({5, 11})
            tok5_hits += int(np.sum(p0 == 5))
            total_draws += bsz
        emp_p5 = tok5_hits / float(total_draws)
        assert abs(emp_p5 - 0.60) < 0.06, f"{stochastic_mode}: expected P(5)≈0.60, got {emp_p5:.3f}"


# ---------------------------------------------------------------------------
# 3. K6 — End-to-End Engine Parity, DSpark State Sync, Chained Plain, & No-DSpark Fallback
# ---------------------------------------------------------------------------
def test_k6_live_engine_folded_plain_sync_and_no_dspark_fallback():
    """End-to-end 4-chip LiveTPUv3Engine verification:
    - DSpark engine: `decode_step_plain`, `submit_plain_step`, `submit_plain_step_from_meta`, and
      near-`max_context` fallback compile ZERO `_plain_decode_fns` / `_plain_decode_compiled`.
    - Interleaving plain (`anchor_only=True`) and DSpark (`anchor_only=False`) steps keeps `dkv`
      synchronized and produces bit-exact continuation matching a `dspark_weights=None` engine.
    - Non-DSpark engine (`dspark_weights=None`) still runs `_plain_decode_fns` cleanly.
    """
    weights, dspark_w, _ = _make_tiny_4chip_v3_bundle(seed=61)
    prompt = [3, 7, 11, 15, 19]

    eng_dspark = LiveTPUv3Engine(
        weights,
        dspark_weights=dspark_w,
        max_context=16,
        max_slots=4,
        global_kv_pages=8,
        dspark_ctx_len=64,
        enable_prefix_cache=False,
    )
    eng_nodspark = LiveTPUv3Engine(
        weights,
        dspark_weights=None,
        max_context=16,
        max_slots=4,
        global_kv_pages=8,
        dspark_ctx_len=64,
        enable_prefix_cache=False,
    )

    # 1) Ground-truth standalone plain decode (`dspark_weights=None` uses `_plain_decode_fns`)
    t_ref = eng_nodspark.prefill("ref", prompt, temperature=0.0)
    ref_seq = [t_ref]
    for _ in range(10):
        t_ref = eng_nodspark.decode_step_plain(["ref"], [t_ref])[0]
        ref_seq.append(t_ref)
    assert eng_nodspark._fused_dspark_fns == {}
    assert len(eng_nodspark._plain_decode_fns) == 1
    eng_nodspark.close_session("ref")

    # 2) Interleaved plain -> dspark -> plain -> chained async plain on DSpark engine
    t_mix = eng_dspark.prefill("mix", prompt, temperature=0.0)
    mix_seq = [t_mix]
    # Step 1: plain (`anchor_only=True`) via folded fused program
    t_mix = eng_dspark.decode_step_plain(["mix"], [t_mix])[0]
    mix_seq.append(t_mix)
    assert eng_dspark.sessions["mix"].dspark_pos == len(prompt) + 1
    assert eng_dspark._plain_decode_fns == {}
    assert eng_dspark._plain_decode_compiled == {}

    # Step 2: switch back to speculative DSpark (`anchor_only=False`) on the same session!
    em_ds = eng_dspark.decode_step_dspark(["mix"], [t_mix])[0]
    mix_seq.extend(em_ds)
    t_mix = em_ds[-1]
    assert eng_dspark._plain_decode_fns == {}

    # Step 3: async `submit_plain_step` + chained `submit_plain_step_from_meta` until `max_context - 1`
    if len(eng_dspark.sessions["mix"].token_ids) + 2 <= eng_dspark.max_context:
        sig, tok0_dev, next_meta = eng_dspark.submit_plain_step(
            ["mix"], [t_mix], temperatures=[0.0], top_ps=[1.0]
        )
        assert sig.mode == "plain" and sig.verify_q == 1
        tok0 = int(np.asarray(tok0_dev)[0])
        eng_dspark.commit_plain_materialized(["mix"], [t_mix], [(tok0,)])
        mix_seq.append(tok0)
        tok1_dev, _ = eng_dspark.submit_plain_step_from_meta(sig, next_meta)
        tok1 = int(np.asarray(tok1_dev)[0])
        eng_dspark.commit_plain_materialized(["mix"], [tok0], [(tok1,)])
        mix_seq.append(tok1)
        t_mix = tok1

    # Step 4: drive all the way to `len(token_ids) == max_context - 1` (1 token remaining -> forced plain fallback!)
    while len(eng_dspark.sessions["mix"].token_ids) < eng_dspark.max_context - 1:
        t_mix = eng_dspark.decode_step_plain(["mix"], [t_mix])[0]
        mix_seq.append(t_mix)
    assert len(eng_dspark.sessions["mix"].token_ids) == eng_dspark.max_context - 1
    em_last = eng_dspark.decode_step_dspark(["mix"], [t_mix])[0]
    assert len(em_last) == 1
    mix_seq.append(em_last[0])

    # ZERO `_plain_decode_fns` or `_plain_decode_compiled` created across every path!
    assert eng_dspark._plain_decode_fns == {}
    assert eng_dspark._plain_decode_compiled == {}
    assert len(eng_dspark._fused_dspark_fns) == 1
    assert mix_seq[: len(ref_seq)] == ref_seq
    eng_dspark.close_session("mix")


# ---------------------------------------------------------------------------
# 4. C7 — Reject Incompatible `ici_wire_mode` + `shard_post_conv=True` at Init
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_wire_mode", ["int8", "fp8_e4m3", "auto", "INT8", " fp8_e4m3 "])
def test_c7_rejects_shard_post_conv_with_non_bf16_ici_wire_mode(bad_wire_mode: str):
    """`LiveTPUv3Engine.__init__` MUST reject `shard_post_conv=True` + `ici_wire_mode != 'bf16'`
    immediately with a clear `ValueError` instead of silently ignoring `ici_wire_mode`.
    """
    with pytest.raises(ValueError, match="shard_post_conv=True requires ici_wire_mode='bf16'"):
        LiveTPUv3Engine(
            None,  # type: ignore[arg-type] — guard must fail fast before touching weights/devices!
            shard_post_conv=True,
            ici_wire_mode=bad_wire_mode,
        )


def test_c7_accepts_compatible_shard_post_conv_and_ici_wire_mode_combinations():
    weights, _, _ = _make_tiny_4chip_v3_bundle(seed=73)

    # Valid combination 1: `shard_post_conv=True` + `ici_wire_mode="bf16"` (case/whitespace normalized)
    eng_shd = LiveTPUv3Engine(
        weights,
        dspark_weights=None,
        max_context=128,
        max_slots=2,
        global_kv_pages=4,
        shard_post_conv=True,
        ici_wire_mode=" BF16 ",
        enable_prefix_cache=False,
    )
    assert eng_shd.ici_wire_mode == "bf16"
    assert eng_shd.shard_post_conv is (eng_shd.num_chips > 1)

    # Valid combination 2: `shard_post_conv=False` + non-bf16 `ici_wire_mode` (`int8`, `fp8_e4m3`, `auto`)
    for wire in ("int8", "fp8_e4m3", "auto"):
        eng_wire = LiveTPUv3Engine(
            weights,
            dspark_weights=None,
            max_context=128,
            max_slots=2,
            global_kv_pages=4,
            shard_post_conv=False,
            ici_wire_mode=wire,
            enable_prefix_cache=False,
        )
        assert eng_wire.shard_post_conv is False
        assert eng_wire.ici_wire_mode == wire


# ---------------------------------------------------------------------------
# 5. S8 — Required Keyword-Only `route_scale` Across `inplace_kv_router.py`
# ---------------------------------------------------------------------------
def test_s8_inplace_kv_router_requires_explicit_route_scale():
    router_fns = (
        router_mod.router_sigmoid_topk_jax_v3,
        router_mod.router_sigmoid_topk_pallas_v3,
        router_mod.router_sigmoid_topk_sortfree_jax_v3,
        router_mod.router_sigmoid_topk_v3,
        router_mod.router_matmul_sigmoid_topk_pallas_v3,
    )
    for fn in router_fns:
        param = inspect.signature(fn).parameters["route_scale"]
        assert param.default is inspect.Parameter.empty, f"{fn.__name__} must not default route_scale"
        assert param.kind is inspect.Parameter.KEYWORD_ONLY

    rng = np.random.default_rng(88)
    logits = jnp.asarray(rng.normal(0.0, 1.0, (4, 16)), dtype=jnp.float32)
    bias = jnp.asarray(rng.normal(0.0, 0.1, (16,)), dtype=jnp.float32)
    for fn in router_fns[:-1]:
        with pytest.raises(TypeError, match="route_scale"):
            fn(logits, bias)
        extra = {"interpret": True} if fn is router_mod.router_sigmoid_topk_pallas_v3 else {}
        ids, weights = fn(logits, bias, topk=4, route_scale=ROUTE_SCALE, **extra)
        assert ids.shape == (4, 4)
        np.testing.assert_allclose(np.asarray(jnp.sum(weights, axis=-1)), ROUTE_SCALE, rtol=1e-5, atol=1e-5)

    x_bf16 = jnp.asarray(rng.normal(0.0, 1.0, (4, 16)), dtype=jnp.bfloat16)
    rw = jnp.asarray(rng.normal(0.0, 0.1, (16, 16)), dtype=jnp.bfloat16)
    with pytest.raises(TypeError, match="route_scale"):
        router_mod.router_matmul_sigmoid_topk_pallas_v3(x_bf16, rw, bias, topk=4)
    ids_m, w_m = router_mod.router_matmul_sigmoid_topk_pallas_v3(
        x_bf16, rw, bias, topk=4, route_scale=ROUTE_SCALE
    )
    assert ids_m.shape == (4, 4)
    np.testing.assert_allclose(np.asarray(jnp.sum(w_m, axis=-1)), ROUTE_SCALE, rtol=1e-5, atol=1e-5)
