"""Permanent fast-path regression invariants for 4-chip Cloud TPU v5p-8 serving (`torad-tpu-serve`).

Banks every architectural, kernel, drafter, warmup, scheduler, HTTP, and binary-portability property
that makes Inkling 2 Small + Tuned DSpark run at full speed on Cloud TPU v5p-8 so no future change
can silently regress defaults, drop out of fused Pallas kernels, reintroduce live XLA compiles,
starve active decode under prefill storms, track cyclic GC tokens, or link newer glibc symbols.
"""

from __future__ import annotations

import gc
import inspect
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from models.inkling2_small.kernels import moe_w4a8 as moe_mod
from models.inkling2_small.loader.gguf_stream_loader import TunedDSparkWeightsV3
from models.inkling2_small.serving import cli as cli_mod
from models.inkling2_small.serving import engine as engine_mod
from models.inkling2_small.serving import http_app as http_mod
from models.inkling2_small.serving import prefill_ici as ici_mod
from models.inkling2_small.serving import prefill_storm_guard as storm_mod
from models.inkling2_small.serving import scheduler as sched_mod
from models.inkling2_small.serving import turn_continuity as tc_mod
from models.inkling2_small.serving import warmup_planner as warmup_mod
from scripts import build_binary as build_bin_mod


# ---------------------------------------------------------------------------
# 1. Out-of-the-Box Production CLI & Server Defaults
# ---------------------------------------------------------------------------
def test_permanent_production_cli_and_server_defaults():
    """Starting `torad-tpu-serve` with only `--model` MUST apply every production fast-path default."""
    cfg = cli_mod.parse_server_args(["--model", "gs://bucket/inkling2-small-v5p-w4a8"], environ={})
    assert cfg.kv_mode == "int8"
    assert cfg.max_context == 442_368
    assert cfg.advertised_context == 409_600
    assert cfg.max_batch_size == 32
    assert cfg.draft_depth == 7
    assert cfg.host_kv_gb == pytest.approx(224.0)
    assert cfg.idle_offload_ttl_s == pytest.approx(1800.0)
    assert cfg.kv_disk_gb == pytest.approx(256.0)
    assert cfg.disable_mmproj is False
    assert cfg.batch_draft_depths is None  # Resolves to DEFAULT_BATCH_DRAFT_DEPTHS

    sig = inspect.signature(http_mod.run_v3_gguf_server).parameters
    assert sig["draft_depth"].default == 7
    assert sig["idle_offload_ttl_s"].default == pytest.approx(1800.0)
    assert sig["host_kv_gb"].default == pytest.approx(224.0)
    assert sig["kv_disk_gb"].default == pytest.approx(256.0)
    assert sig["disable_mmproj"].default is False


# ---------------------------------------------------------------------------
# 2. Production v5p-8 XLA / libtpu Collective & Unthrottled 64 MiB VMEM Flags
# ---------------------------------------------------------------------------
def test_permanent_v5p_libtpu_flags_synced_between_python_and_c_launcher():
    """Python bootstrap and native ELF C launcher MUST bake identical `lhs_async_v5p` flags
    with async collective fusion + MegaCore AG fusion and NO scoped VMEM throttle.
    """
    env: dict[str, str] = {}
    applied = ici_mod.ensure_v5p_libtpu_flags(env)
    assert applied == ici_mod.V5P_PRODUCTION_LIBTPU_FLAGS
    assert build_bin_mod.DEFAULT_V5P_LIBTPU_INIT_ARGS == ici_mod.V5P_PRODUCTION_LIBTPU_FLAGS

    required_flags = (
        "--xla_tpu_enable_latency_hiding_scheduler=true",
        "--xla_tpu_enable_async_collective_fusion=true",
        "--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true",
        "--xla_tpu_enable_async_collective_fusion_multiple_steps=true",
        "--xla_enable_async_all_reduce=true",
        "--xla_tpu_megacore_fusion_allow_ags=true",
        "--xla_tpu_enable_data_parallel_all_reduce_opt=true",
    )
    for flag in required_flags:
        assert flag in applied, f"Missing required v5p XLA flag: {flag}"
    # Throttling scoped VMEM to 60 MiB regresses 48-layer decode by ~10 ms/step on v5p-8.
    assert "--xla_tpu_scoped_vmem_limit_kib" not in applied


# ---------------------------------------------------------------------------
# 3. Tuned DSpark Drafter Architecture, Fused W8A8/RoPE/Attn, & Adaptive K(B)
# ---------------------------------------------------------------------------
def test_permanent_dspark_batch_adaptive_draft_depths_and_fused_drafter_graph(monkeypatch):
    """Verify `DEFAULT_BATCH_DRAFT_DEPTHS` and trace `_dspark_draft7_core` to guarantee all 5
    DSpark layers hit `w8a8_dense_pallas_v3`, `dspark_qk_rms_rope_v3`, `dspark_two_way_attn_v3`,
    `dspark_paged_two_way_attn_v3`, and Top-64 Candidate Markov drafting on `full_vocab`.
    """
    assert warmup_mod.DEFAULT_BATCH_DRAFT_DEPTHS == {
        1: 7,
        2: 7,
        4: 7,
        8: 7,
        16: 7,
        32: 4,
    }
    resolved = {
        b: warmup_mod.resolve_draft_k_for_batch(b, max_draft_depth=7)
        for b in (1, 2, 4, 8, 12, 16, 24, 32)
    }
    assert resolved == {1: 7, 2: 7, 4: 7, 8: 7, 12: 7, 16: 7, 24: 4, 32: 4}

    devs = jax.local_devices(backend="cpu")
    if len(devs) < 4:
        pytest.skip("Requires 4 JAX host CPU devices")
    mesh = Mesh(np.asarray(devs[:4]), ("tp",))
    sh_tp = NamedSharding(mesh, P("tp"))
    sh_rep = NamedSharding(mesh, P())

    w8a8_calls: list[int] = []
    rope_calls: list[int] = []
    swa_attn_calls: list[int] = []
    paged_attn_calls: list[int] = []
    top64_gather_widths: list[int] = []

    def _spy_w8a8(x, w_i8, w_sc, *, layer_idx=None, out_dtype=jnp.bfloat16):
        w8a8_calls.append(-1 if layer_idx is None else int(layer_idx))
        return jnp.zeros(x.shape[:-1] + (int(w_i8.shape[-1]),), dtype=out_dtype)

    def _spy_rope(q_raw, k_raw, *_a, **_kw):
        rope_calls.append(int(q_raw.shape[1]))
        return q_raw.astype(jnp.bfloat16), k_raw.astype(jnp.bfloat16)

    def _spy_swa_attn(q, *_a, **_kw):
        swa_attn_calls.append(int(q.shape[1]))
        return jnp.zeros((int(q.shape[0]), int(q.shape[1]), 1536), dtype=jnp.bfloat16)

    def _spy_paged_attn(q, *_a, **_kw):
        paged_attn_calls.append(int(q.shape[1]))
        return jnp.zeros((int(q.shape[0]), int(q.shape[1]), 1536), dtype=jnp.bfloat16)

    orig_ag = engine_mod.all_gather_f32_i32_tp

    def _spy_ag(vals, ids, *args, **kwargs):
        if kwargs.get("tiled"):
            top64_gather_widths.append(int(vals.shape[-1]))
        return orig_ag(vals, ids, *args, **kwargs)

    monkeypatch.setattr(engine_mod, "w8a8_dense_pallas_v3", _spy_w8a8)
    monkeypatch.setattr(engine_mod, "dspark_qk_rms_rope_v3", _spy_rope)
    monkeypatch.setattr(engine_mod, "dspark_two_way_attn_v3", _spy_swa_attn)
    monkeypatch.setattr(engine_mod, "dspark_paged_two_way_attn_v3", _spy_paged_attn)
    monkeypatch.setattr(engine_mod, "all_gather_f32_i32_tp", _spy_ag)

    d_m = engine_mod.HIDDEN_SIZE  # 4608
    d_ff = 3072
    v_loc = 128
    v_tot = 4 * v_loc

    def _tp(dtype, *s):
        return jax.ShapeDtypeStruct((4,) + s, dtype, sharding=sh_tp)

    def _rep(dtype, *s):
        return jax.ShapeDtypeStruct(s, dtype, sharding=sh_rep)

    dw_spec = TunedDSparkWeightsV3(
        fuse_alpha=_tp(jnp.float32, 6, 8),
        dflare_norm=_tp(jnp.float32, 5, d_m),
        attn_norm=_tp(jnp.float32, 5, d_m),
        ffn_norm=_tp(jnp.float32, 5, d_m),
        q_norm=_tp(jnp.float32, 5, 128),
        k_norm=_tp(jnp.float32, 5, 128),
        k_ctx_norm=_tp(jnp.float32, 5, 128),
        w_qkv_i8=_tp(jnp.int8, 5, d_m, 2048),
        w_qkv_sc=_tp(jnp.float32, 5, 2048),
        w_kv_ctx_i8=_tp(jnp.int8, 5, d_m, 512),
        w_kv_ctx_sc=_tp(jnp.float32, 5, 512),
        w_o_i8=_tp(jnp.int8, 5, 1536, d_m),
        w_o_sc=_tp(jnp.float32, 5, d_m),
        w_gate_up_i8=_tp(jnp.int8, 5, d_m, 2 * d_ff),
        w_gate_up_sc=_tp(jnp.float32, 5, 2 * d_ff),
        w_down_i8=_tp(jnp.int8, 5, d_ff, d_m),
        w_down_sc=_tp(jnp.float32, 5, d_m),
        dspark_norm=_tp(jnp.float32, d_m),
        output_norm=_tp(jnp.float32, d_m),
        mask_embd=_tp(jnp.bfloat16, d_m),
        markov_w1=_tp(jnp.bfloat16, v_tot, 256),
        joint_proj_step_w=_tp(jnp.bfloat16, 512, 768),
        joint_proj_ctx_w=_tp(jnp.bfloat16, 9216, 768),
        joint_proj_b=_tp(jnp.float32, 768),
        fold_w=_tp(jnp.bfloat16, 256, v_loc),
        fold_b=_tp(jnp.bfloat16, v_loc),
        rope_freq_base=10000.0,
        final_logit_softcapping=30.0,
        unpadded_vocab_size=500,
    )
    dw_arrs_spec = engine_mod._dspark_arrays(dw_spec)
    dkv_spec = engine_mod.DSparkSlotKVStateV3(
        k_ctx_swa=_tp(jnp.bfloat16, 4, 9, 2, 64, 128),
        v_ctx_swa=_tp(jnp.bfloat16, 4, 9, 2, 64, 128),
        ctx_pos_swa=_tp(jnp.int32, 9, 64),
        k_pages_glob=_tp(jnp.int8, 1, 4, 2, 1024, 128),
        v_pages_glob=_tp(jnp.int8, 1, 4, 2, 1024, 128),
        k_scales_glob=_tp(jnp.bfloat16, 1, 4, 2, 8, 1024),
        v_scales_glob=_tp(jnp.bfloat16, 1, 4, 2, 8, 1024),
        last_f_rnn=_tp(jnp.bfloat16, 9, d_m),
    )

    for b, draft_k in ((12, 7), (32, 4)):
        w8a8_calls.clear()
        rope_calls.clear()
        swa_attn_calls.clear()
        paged_attn_calls.clear()
        top64_gather_widths.clear()

        @jax.jit
        def _trace_dspark(tok_e, tok_n, lm_i8, lm_sc, dw, dkv, anc_t, anc_p, sids, bt, temps, seed):
            def _shard(te, tn, li, ls, dw_s, dkv_s, at, ap, si, bt_s, tp_s, sd):
                key = jax.random.key(sd, impl="rbg")
                d_toks, q_d, q_p64, q_i64, _ = engine_mod._dspark_draft7_core(
                    te[0],
                    tn[0],
                    li[0],
                    ls[0],
                    jax.tree.map(lambda a: a[0], dw_s),
                    jax.tree.map(lambda a: a[0], dkv_s),
                    at,
                    ap,
                    si,
                    bt_s,
                    rope_freq_base=10000.0,
                    final_logit_softcapping=30.0,
                    unpadded_vocab_size=500,
                    global_num_splits=2,
                    stochastic_mode="full_vocab",
                    temps=tp_s,
                    draft_key=key,
                    draft_depth=draft_k,
                )
                return d_toks, q_d, q_p64, q_i64

            return jax.shard_map(
                _shard,
                mesh=mesh,
                in_specs=(
                    P("tp"), P("tp"), P("tp"), P("tp"), P("tp"), P("tp"),
                    P(), P(), P(), P(), P(), P(),
                ),
                out_specs=(P(), P(), P(), P()),
                check_vma=False,
            )(tok_e, tok_n, lm_i8, lm_sc, dw, dkv, anc_t, anc_p, sids, bt, temps, seed)

        traced = _trace_dspark.trace(
            _tp(jnp.bfloat16, v_loc, d_m),
            _tp(jnp.float32, d_m),
            _tp(jnp.int8, d_m, v_loc),
            _tp(jnp.bfloat16, v_loc),
            dw_arrs_spec,
            dkv_spec,
            _rep(jnp.int32, b),
            _rep(jnp.int32, b),
            _rep(jnp.int32, b),
            _rep(jnp.int32, b, 2),
            _rep(jnp.float32, b),
            _rep(jnp.uint32),
        )
        # 5 layers * 4 projections (`w_qkv`, `w_o`, `w_gate_up`, `w_down`) = 20 W8A8 Pallas calls
        assert len(w8a8_calls) == 20
        assert rope_calls == [draft_k + 1] * 5
        assert swa_attn_calls == [draft_k + 1] * 4
        assert paged_attn_calls == [draft_k + 1]
        # `jax.lax.scan` traces `_markov_step_top64_candidate` once (gathering 64 candidates/chip)
        assert top64_gather_widths == [64]
        assert traced.out_info[0].shape == (b, draft_k)
        assert traced.out_info[2].shape == (b, draft_k, 64)
        assert traced.out_info[3].shape == (b, draft_k, 64)


def test_permanent_dspark_top64_candidate_leviathan_exact_full_vocab_target(monkeypatch):
    """Permanent mathematical invariant:
    1. `_dspark_draft7_core` (`full_vocab` & `top_p`) NEVER proposes tokens outside DSpark's global
       top-64 candidates, even when unsupervised tail logits carry substantial softmax mass.
    2. `_make_fused_dspark_step_fn` (`stochastic_mode='full_vocab'`) verifies Top-64 `q_64` against
       the untruncated full-vocab target `p` with residual `max(0, p(v) - q_64(v))` (preserving 100%
       of `p(v)` outside top-64), reproducing the exact full-vocab target marginal distribution!
    """
    devs = jax.local_devices(backend="cpu")
    if len(devs) < 4:
        pytest.skip("Requires 4 JAX host CPU devices")
    mesh = Mesh(np.asarray(devs[:4]), ("tp",))
    sh_tp = NamedSharding(mesh, P("tp"))
    sh_rep = NamedSharding(mesh, P())

    v_loc = 64
    v_tot = 4 * v_loc          # 256
    v_unpadded = 250           # last 6 padded tokens must NEVER be drafted or emitted
    bsz = 64
    draft_k = 1
    verify_q = 2

    rng = np.random.default_rng(20261202)
    # Construct draft logits where top-64 tokens sit across ALL 4 chips, and tokens outside top-64
    # sit right below the 64th logit so a buggy full-vocab drafter would sample tail ~55% of steps!
    draft_logits = np.full((v_tot,), 1.5, dtype=np.float32)
    top64_true = rng.choice(v_unpadded, size=64, replace=False)
    draft_logits[top64_true] = np.linspace(5.0, 2.2, 64, dtype=np.float32)
    draft_logits[v_unpadded:] = -1e30
    top64_set = set(int(x) for x in top64_true)

    # Target distribution puts mass BOTH inside top-64 AND on tail tokens outside top-64!
    tgt_logits = rng.normal(0.0, 1.4, size=(v_tot,)).astype(np.float32)
    tgt_logits[top64_true[:8]] += 2.6
    tgt_outside = [v for v in range(v_unpadded) if v not in top64_set]
    tgt_logits[tgt_outside[:6]] += 3.1  # High-probability target tokens OUTSIDE DSpark's top-64!
    tgt_logits[v_unpadded:] = -1e30

    p_true = np.exp(tgt_logits[:v_unpadded] - np.max(tgt_logits[:v_unpadded]))
    p_true /= np.sum(p_true)

    # Compute exact Top-64 q_64 from `draft_logits` to verify `_make_fused_dspark_step_fn` residual
    q_vals64 = np.sort(draft_logits[top64_true])[::-1]
    q_ids64_sorted = top64_true[np.argsort(-draft_logits[top64_true])].astype(np.int32)
    q_p64 = np.exp(q_vals64 - q_vals64[0])
    q_p64 /= np.sum(q_p64)

    draft_logits_sh = jax.device_put(
        jnp.asarray(draft_logits.reshape(4, v_loc)), sh_tp
    )
    tgt_logits_sh = jax.device_put(
        jnp.asarray(tgt_logits.reshape(4, v_loc)), sh_tp
    )

    # 1. Verify Top-64 proposal inside shard_map never draws outside `top64_set`
    @jax.jit
    def _sample_top64_proposals(d_sh, seed_u32):
        def _body(d_loc_1, sd):
            rank = jax.lax.axis_index("tp")
            d_loc = jnp.broadcast_to(d_loc_1[0][None, :], (bsz, v_loc))
            lv, li = jax.lax.top_k(d_loc, 64)
            gi = rank * v_loc + li.astype(jnp.int32)
            av, ai = engine_mod.all_gather_f32_i32_tp(lv, gi, axis_name="tp", axis=-1, tiled=True)
            qv_64, top_i = jax.lax.top_k(av, 64)
            qi_64 = jnp.take_along_axis(ai, top_i, axis=-1)
            q_raw = jnp.exp(qv_64 - qv_64[:, :1])
            q_dist = q_raw / jnp.sum(q_raw, axis=-1, keepdims=True)
            u = jax.random.uniform(jax.random.key(sd, impl="rbg"), (bsz, 64), minval=1e-7, maxval=1.0 - 1e-7)
            g = -jnp.log(-jnp.log(u))
            pick = jnp.argmax(jnp.log(q_dist) + g, axis=-1)
            b_i = jnp.arange(bsz, dtype=jnp.int32)
            return qi_64[b_i, pick], q_dist[b_i, pick], q_dist, qi_64

        return jax.shard_map(
            _body, mesh=mesh, in_specs=(P("tp"), P()), out_specs=(P(), P(), P(), P()), check_vma=False
        )(d_sh, seed_u32)

    proposed_all: list[int] = []
    for s in range(1, 9):
        d_tok, _, _, _ = _sample_top64_proposals(draft_logits_sh, jnp.uint32(s))
        proposed_all.extend(int(x) for x in np.asarray(d_tok))
    assert all(tok in top64_set for tok in proposed_all)

    # 2. Verify `_make_fused_dspark_step_fn` (`stochastic_mode='full_vocab'`) exact marginal distribution
    def _fake_draft_core(_te, *_a, draft_key=None, **_kw):
        u = jax.random.uniform(draft_key, (bsz, 64), dtype=jnp.float32, minval=1e-7, maxval=1.0 - 1e-7)
        g = -jnp.log(-jnp.log(u))
        qp = jnp.broadcast_to(jnp.asarray(q_p64, dtype=jnp.float32)[None, :], (bsz, 64))
        qi = jnp.broadcast_to(jnp.asarray(q_ids64_sorted, dtype=jnp.int32)[None, :], (bsz, 64))
        pick = jnp.argmax(jnp.log(qp) + g, axis=-1)
        b_i = jnp.arange(bsz, dtype=jnp.int32)
        d7 = qi[b_i, pick][:, None]
        qd7 = qp[b_i, pick][:, None]
        return d7, qd7, qp[:, None, :], qi[:, None, :], None

    def _fake_target_fwd(token_embd, *_a, **_kw):
        # `token_embd` carries `tgt_logits` shard `(v_loc, 1)` on each chip!
        lg_1d = token_embd[:, 0]  # (v_loc,)
        logits_loc8 = jnp.broadcast_to(lg_1d[None, None, :], (bsz, verify_q, v_loc))
        rank = jax.lax.axis_index("tp")
        loc_m = jnp.max(lg_1d)
        loc_i = rank * v_loc + jnp.argmax(lg_1d).astype(jnp.int32)
        av, ai = engine_mod.all_gather_f32_i32_tp(
            jnp.full((bsz, verify_q), loc_m, jnp.float32),
            jnp.full((bsz, verify_q), loc_i, jnp.int32),
            axis_name="tp",
            axis=-1,
        )
        g8 = jnp.take_along_axis(ai, jnp.argmax(av, axis=-1, keepdims=True), axis=-1)[..., 0]
        z_conv = jnp.zeros((1, bsz, 3, 1), dtype=jnp.bfloat16)
        swa_d = (
            jnp.zeros((1, bsz, 2, verify_q, 1), jnp.int8),
            jnp.zeros((1, bsz, 2, verify_q, 1), jnp.int8),
            jnp.zeros((1, bsz, 2, verify_q), jnp.bfloat16),
            jnp.zeros((1, bsz, 2, verify_q), jnp.bfloat16),
        )
        taps8 = jnp.zeros((bsz, verify_q, 8, 1), dtype=jnp.bfloat16)
        return (
            jnp.zeros((1,), jnp.int32),
            engine_mod.SessionSlotStatesV3(
                *(jnp.zeros((1, bsz, 1), jnp.int32) for _ in range(9))
            ),
            g8,
            None,
            None,
            taps8,
            z_conv,
            z_conv,
            z_conv,
            z_conv,
            swa_d,
            logits_loc8,
        )

    monkeypatch.setattr(engine_mod, "_dspark_draft7_core", _fake_draft_core)
    monkeypatch.setattr(engine_mod, "_target_forward_core", _fake_target_fwd)
    monkeypatch.setattr(
        engine_mod,
        "scatter_swa_ring_masked",
        lambda kr, vr, ks, vs, rp, *_a, **_kw: (kr, vr, ks, vs, rp),
    )
    monkeypatch.setattr(
        engine_mod,
        "select_accepted_conv_window_v3",
        lambda st, *_a, **_kw: st,
    )
    monkeypatch.setattr(engine_mod, "_dspark_commit_core", lambda _dw, dkv, *_a, **_kw: dkv)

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
        route_scale=1.0,
        final_logit_softcapping=30.0,
        unpadded_vocab_size=v_unpadded,
        moe_max_tiles=1,
        dspark_rope_freq_base=1e6,
        dspark_final_logit_softcapping=30.0,
        dspark_unpadded_vocab_size=v_unpadded,
        stochastic_mode="full_vocab",
        draft_depth=draft_k,
    )

    hdr = 4 + 2 * verify_q + 5
    meta_base = np.zeros((bsz, hdr + 1), dtype=np.int32)
    meta_base[:, 2] = np.arange(bsz, dtype=np.int32)
    meta_base[:, 3] = 1
    t_bits = np.float32(1.0).view(np.int32)
    meta_base[:, 4 + 2 * verify_q + 0] = t_bits
    meta_base[:, 4 + 2 * verify_q + 1] = t_bits

    tok_embd_arg = jax.device_put(jnp.asarray(tgt_logits.reshape(4, v_loc, 1)), sh_tp)
    w_args = tuple(jax.device_put(jnp.zeros((4, 1), dtype=jnp.int32), sh_tp) for _ in range(8))
    dw_arg = jax.device_put(jnp.zeros((4, 1), dtype=jnp.int32), sh_tp)
    gkv_state = jax.device_put(jnp.zeros((4, 1), dtype=jnp.int32), sh_tp)
    slots_state = engine_mod.SessionSlotStatesV3(
        *(jax.device_put(jnp.zeros((4, bsz, 1), dtype=jnp.int32), sh_tp) for _ in range(9))
    )
    dkv_state = jax.device_put(jnp.zeros((4, 1), dtype=jnp.int32), sh_tp)

    counts = np.zeros((v_tot,), dtype=np.int64)
    n_rounds = 125  # 125 * 64 = 8,000 independent position-0 samples!
    for r_i in range(n_rounds):
        m = meta_base.copy()
        m[0, 4 + 2 * verify_q + 2] = np.uint32(10_000 + r_i * 7919).view(np.int32)
        gkv_state, slots_state, dkv_state, emitted, _n_acc, _ = step_fn(
            tok_embd_arg,
            *w_args,
            gkv_state,
            slots_state,
            dw_arg,
            dkv_state,
            jax.device_put(jnp.asarray(m), sh_rep),
        )
        pos0_toks = np.asarray(emitted)[:, 0]
        np.add.at(counts, pos0_toks, 1)

    # Zero padded tokens (>= 250) ever emitted
    assert int(np.sum(counts[v_unpadded:])) == 0
    # High-probability target tokens OUTSIDE DSpark's top-64 MUST be emitted at their exact `p_true` rate!
    emp = counts[:v_unpadded] / float(bsz * n_rounds)
    outside_mass_true = float(np.sum(p_true[tgt_outside[:6]]))
    outside_mass_emp = float(np.sum(emp[tgt_outside[:6]]))
    assert outside_mass_true > 0.15
    assert abs(outside_mass_emp - outside_mass_true) < 0.025
    assert float(np.max(np.abs(emp - p_true))) < 0.025


# ---------------------------------------------------------------------------
# 4. 100% Fused Pallas Target Verify & Prefill Coverage (`P1-D`, `K1`, `K2`)
# ---------------------------------------------------------------------------
def test_permanent_target_verify_and_moe_fused_pallas_dispatch(monkeypatch):
    """Every reachable decode `(B, K(B)+1)` and prefill `Q <= 256` MUST stay on Pallas kernels."""
    from models.inkling2_small.tests.test_work_soak_scheduler_and_draft import (
        test_all_reachable_batch_draft_depths_hit_fused_pallas_paths,
    )

    test_all_reachable_batch_draft_depths_hit_fused_pallas_paths(monkeypatch)

    # Verify `moe_tp4_w4a8_pallas_or_xla` threshold boundaries directly (`<= 8` small, `9..256` VMEM K1)
    small_hits: list[int] = []
    vmem_hits: list[int] = []
    ref_hits: list[int] = []
    monkeypatch.setattr(moe_mod, "_is_tpu_backend", lambda: True)
    monkeypatch.setattr(
        moe_mod,
        "w4a16_moe_tp4_small_dedup_pallas",
        lambda x, *_a, **_kw: (small_hits.append(int(x.shape[0])), x)[1],
    )
    monkeypatch.setattr(
        moe_mod,
        "w4a8_moe_tp4_dedup_in_vmem_pallas",
        lambda x, *_a, **_kw: (vmem_hits.append(int(x.shape[0])), x)[1],
    )
    monkeypatch.setattr(
        moe_mod,
        "moe_tp4_w4a8_ref",
        lambda x, *_a, **_kw: (ref_hits.append(int(x.shape[0])), x)[1],
    )

    w_dummy = moe_mod.W4A8TP4ExpertWeights(
        w_gu_i4=jnp.zeros((1, 4, 4608, 768), dtype=jnp.int4),
        w_gu_sc=jnp.ones((1, 4, 48, 768), dtype=jnp.bfloat16),
        w_dn_i4=jnp.zeros((1, 4, 384, 4608), dtype=jnp.int4),
        w_dn_sc=jnp.ones((1, 4, 8, 4608), dtype=jnp.bfloat16),
    )
    for n_tok in (3, 4, 8):
        _ = moe_mod.moe_tp4_w4a8_forward(
            jnp.zeros((n_tok, 4608), dtype=jnp.bfloat16),
            jnp.zeros((n_tok, 8), dtype=jnp.int32),
            jnp.ones((n_tok, 8), dtype=jnp.float32),
            w_dummy,
            layer_idx=0,
            axis_name=None,
        )
    for n_tok in (16, 32, 48, 64, 96, 256):
        _ = moe_mod.moe_tp4_w4a8_forward(
            jnp.zeros((n_tok, 4608), dtype=jnp.bfloat16),
            jnp.zeros((n_tok, 8), dtype=jnp.int32),
            jnp.ones((n_tok, 8), dtype=jnp.float32),
            w_dummy,
            layer_idx=0,
            axis_name=None,
        )
    assert small_hits == [3, 4, 8]
    assert vmem_hits == [16, 32, 48, 64, 96, 256]
    assert ref_hits == []


# ---------------------------------------------------------------------------
# 5. Fast Warm Bring-Up (`7` Essential Shapes) + Zero Live Compiles (`P1-A`, `K6`)
# ---------------------------------------------------------------------------
def test_permanent_trimmed_essential_warmup_and_zero_live_compiles():
    """Essential warmup stays minimal (`(2048,)` prefill + `(1, 32)` fused decode, plain folded via
    `anchor_only`) while guaranteeing ZERO synchronous live compiles across all batch sizes and
    prompt lengths.
    """
    assert warmup_mod.ESSENTIAL_PREFILL_CHUNKS == (2048,)
    assert warmup_mod.ESSENTIAL_DECODE_BUCKETS == (1, 32)
    plan = warmup_mod.build_tiered_warmup_plan()
    assert len(plan.essential.prefill) == 1
    assert len(plan.essential.decode) == 4
    assert len(plan.secondary.decode) == 12
    assert all(not s.plain for s in plan.select("all").decode)
    plan_vis = warmup_mod.build_tiered_warmup_plan(include_vision=True)
    # 2 prefill ((1, 2048) text + vision) + 1 shared prefill_commit + 4 decode = 7 essential shapes.
    assert len(plan_vis.essential.prefill) == 2
    assert len(plan_vis.essential.decode) == 4

    from models.inkling2_small.tests.test_warmup_planner import (
        test_before_background_warmup_ends_all_live_decode_and_prefill_compile_nothing,
    )

    test_before_background_warmup_ends_all_live_decode_and_prefill_compile_nothing()


# ---------------------------------------------------------------------------
# 6. Anti-Starvation Scheduler & `PrefillStormGuard` Balance
# ---------------------------------------------------------------------------
def test_permanent_storm_guard_never_starves_active_decode():
    """Active decode MUST retain >= 55% of TPU wall time during heavy cold-prefill storms,
    with >= 2 decode steps between heavy prefill slices and single-pass active interleave.
    """
    assert storm_mod.DEFAULT_MAX_PREFILL_TIME_SHARE == pytest.approx(0.25)
    assert 0.35 <= storm_mod.DEFAULT_BACKLOG_PREFILL_TIME_SHARE <= 0.50
    assert storm_mod.DEFAULT_MIN_DECODE_STEPS_PER_PREFILL >= 4
    assert storm_mod.DEFAULT_BACKLOG_MIN_DECODE_STEPS_PER_PREFILL >= 2
    assert storm_mod.DEFAULT_BACKLOG_MAX_DECODE_STEPS_WITHOUT_PREFILL >= 8
    assert storm_mod.DEFAULT_MAX_CONCURRENT_HEAVY_PREFILLS == 2

    guard = storm_mod.PrefillStormGuard()
    # After a heavy ~450ms prefill slice while 16 decoders are active, 1 decode step MUST NOT
    # re-trigger heavy prefill (the root cause of the 94% prefill / 6% decode starvation bug).
    guard.record_prefill_slice(0.45, while_decode_active=True)
    guard.record_decode_step(0.045, has_waiting_prefill=True, has_heavy_backlog=True)
    assert (
        guard.should_interleave_prefill(
            has_active_decode=True,
            has_heavy_backlog=True,
            active_decode_count=16,
            backlog_jobs=6,
        )
        is False
    )
    # Warm interactive turns (`<= 512` cold tokens) still bypass heavy debt after 1 decode step.
    assert (
        guard.should_interleave_prefill(
            has_active_decode=True,
            has_warm_prefill=True,
            has_heavy_backlog=True,
            active_decode_count=16,
            backlog_jobs=6,
        )
        is True
    )


# ---------------------------------------------------------------------------
# 7. Zero-GC Token Cache, Lock-Free `/health`, & Unbuffered SSE Headers
# ---------------------------------------------------------------------------
def test_permanent_untracked_token_cache_lockfree_health_and_unbuffered_sse():
    """Multi-100K transcripts MUST NOT allocate cyclic-GC-tracked Python objects, `/health`
    MUST read cached HBM without calling `device.memory_stats()`, and SSE MUST disable proxy buffering.
    """
    cache = tc_mod.TurnTranscriptTokenCache()
    digest = b"\x01" * 32
    cache.record_prefix_tokens(digest, list(range(4096)))
    entry = cache._entries[digest]
    assert isinstance(entry.tokens, np.ndarray)
    assert entry.tokens.dtype == np.int32
    assert entry.tokens.flags.writeable is False
    assert gc.is_tracked(entry.tokens) is False

    # Lock-free cached HBM read
    eng = engine_mod.LiveTPUv3Engine.__new__(engine_mod.LiveTPUv3Engine)
    calls = [0]
    eng.devices = [
        SimpleNamespace(
            memory_stats=lambda: (calls.__setitem__(0, calls[0] + 1), {"bytes_in_use": 80 * 1024**3})[1],
            platform="cpu",
        )
    ]
    eng._cached_chip0_hbm_gib = 91.3
    eng._cached_chip0_hbm_ts = 100.0
    assert eng.cached_chip0_hbm_gib() == pytest.approx(91.3)
    assert calls[0] == 0

    # Unbuffered SSE headers
    async def _empty_iter():
        if False:
            yield b""

    stream = http_mod._GenerationStream(
        _empty_iter(),
        SimpleNamespace(response_headers={"x-request-id": "req-1"}, close=lambda: None),
    )
    assert stream.headers["cache-control"] == "no-cache"
    assert stream.headers["x-accel-buffering"] == "no"


# ---------------------------------------------------------------------------
# 8. Ubuntu 22.04 Cloud TPU VM Binary Portability (`GLIBC <= 2.35`)
# ---------------------------------------------------------------------------
def test_permanent_ubuntu_2204_glibc_ceiling_enforced():
    """Cloud TPU v5p VMs run Ubuntu 22.04 (`glibc 2.35`); release bundles MUST reject `> 2.35`."""
    assert build_bin_mod.MAX_TPU_VM_GLIBC_VERSION == (2, 35)


# ---------------------------------------------------------------------------
# 9. Zero-Flag Production Winners & Short-Prefill Tail-Skip Invariants
# ---------------------------------------------------------------------------
def test_permanent_winners_default_on_and_short_prefill_fast_path():
    """Proven v5p winners MUST be enabled out-of-the-box without hidden env vars, and `<2K`
    partial prefill chunks MUST preserve fine-grained `n_valid_tokens` skipping and conflict-free
    MoE gather indices.
    """
    from models.inkling2_small.kernels import attention as attn_mod

    # 1. Prologue-quant MoE kernel is ON by default (opt-out only via 0/false/off/no).
    assert moe_mod._prologue_quant_opt_in_from_env({}) is True
    assert moe_mod._prologue_quant_opt_in_from_env({"TORAD_TPU_MOE_PROLOGUE_QUANT": "0"}) is False

    # 2. Long-ctx far prefill preserves bq <= 512 for Q <= 1024 (<2K prompts) and uses 4096 at Q >= 2048.
    for q_tok in (128, 256, 512, 1024):
        _, bq, _, _ = attn_mod._choose_long_ctx_far_tiling(2, q_tok * 6, 1024)
        assert bq <= 512, f"Q={q_tok} must keep bq<=512 for n_valid tail skipping, got {bq}"
    _, bq_2048, _, _ = attn_mod._choose_long_ctx_far_tiling(2, 2048 * 6, 1024)
    assert bq_2048 == 4096

    # 3. fast_pack_tp4_tiles_with_inv spreads invalid tok_slot_idx (no slot-0 HBM bank conflicts).
    x_i8 = jnp.zeros((64, 128), dtype=jnp.int8)
    x_sc = jnp.ones((64,), dtype=jnp.float32)
    ids = jnp.full((64, 8), -1, dtype=jnp.int32).at[:30].set(jnp.arange(8, dtype=jnp.int32)[None, :])
    wts = jnp.zeros((64, 8), dtype=jnp.float32).at[:30].set(0.125)
    packed = moe_mod.fast_pack_tp4_tiles_with_inv(
        x_i8, x_sc, ids, wts, n_experts=16, max_tiles=32, tile_rows=32
    )
    tok_slot_idx, tok_slot_valid = packed[-2], packed[-1]
    padded_idxs = np.asarray(tok_slot_idx)[~np.asarray(tok_slot_valid)]
    assert padded_idxs.size == 34 * 8
    assert len(set(padded_idxs.tolist())) > 64, "Invalid gather indices must spread across slots, not pile on 0"


# ---------------------------------------------------------------------------
# 10. Native INT8-QK Global Decode & Native INT8 48L Router Invariants
# ---------------------------------------------------------------------------
def test_permanent_int8_qk_global_decode_and_native_int8_router():
    """Lock in zero-flag INT8-QK Stage-2 global decode (`int8` & `int4` KV pools) and native INT8
    48-layer MoE router (`router_matmul_sigmoid_topk_pallas_v3` + optional `router_w_sc` fields).
    """
    from models.inkling2_small.kernels import attention as attn_mod
    from models.inkling2_small.kernels import global_attn_concurrent_v4 as g4_mod
    from models.inkling2_small.kernels import inplace_kv_router as router_mod
    from models.inkling2_small.loader.gguf_stream_loader import (
        StackedGlobalDenseV3,
        StackedSWADenseV3,
    )

    # 1. Global concurrent v4 defaults to INT8-QK Stage-2 far decode, with exact BF16 Stage-1 & Near.
    g4_sig = inspect.signature(g4_mod.global_paged_attention_concurrent_v4).parameters
    assert g4_sig["use_int8_qk"].default is True
    g4_src = inspect.getsource(g4_mod)
    assert "disable_bounds_checks=(not _is_tpu_interpret_active())" in g4_src
    assert "_FAR_SUB_PAGE_CHUNK if q_pad <= 32 else 512" in g4_src

    # 2. `global_paged_attention_v3` dispatches both `int8` and `int4` pools to `global_attn_concurrent_v4`.
    attn_src = inspect.getsource(attn_mod.global_paged_attention_v3)
    assert "k_pages.dtype in (jnp.int8, jnp.int4)" in attn_src

    # 3. Stacked dense weights support optional `router_w_sc` without breaking existing checkpoints.
    from models.inkling2_small.loader import sharded_checkpoint as sc_mod

    assert "router_w_sc" in StackedSWADenseV3._fields
    assert "router_w_sc" in StackedGlobalDenseV3._fields
    sc_src = inspect.getsource(sc_mod._reconstruct_pytrees)
    assert 'arrays_by_name.get(f"main.swa.{f}")' in sc_src
    assert 'arrays_by_name.get(f"main.glob.{f}")' in sc_src

    # 4. Native INT8 router matches BF16 router top-8 experts & weights closely on CPU path.
    rng = np.random.default_rng(7)
    t_tok, d_dim, e_dim = 16, 256, 128
    x_bf = jnp.asarray(rng.normal(0.0, 0.5, (t_tok, d_dim)), dtype=jnp.bfloat16)
    rw_bf = jnp.asarray(rng.normal(0.0, 0.15, (2, d_dim, e_dim)), dtype=jnp.bfloat16)
    rb_f32 = jnp.asarray(rng.normal(0.0, 0.05, (2, e_dim)), dtype=jnp.float32)

    rwf = rw_bf.astype(jnp.float32)
    am = jnp.max(jnp.abs(rwf), axis=-2, keepdims=True)
    wsc = jnp.where(am > 0.0, am / 127.0, 0.0)
    winv = jnp.where(wsc > 0.0, 1.0 / jnp.maximum(wsc, 1e-12), 0.0)
    rw_i8 = jnp.clip(jnp.rint(rwf * winv), -127.0, 127.0).astype(jnp.int8)
    rw_sc = wsc[:, 0, :]

    ids_bf, w_bf = router_mod.router_matmul_sigmoid_topk_pallas_v3(
        x_bf, rw_bf, rb_f32, layer_idx=jnp.int32(1), route_scale=1.0
    )
    ids_i8, w_i8 = router_mod.router_matmul_sigmoid_topk_pallas_v3(
        x_bf, rw_i8, rb_f32, router_w_sc=rw_sc, layer_idx=jnp.int32(1), route_scale=1.0
    )
    overlap = float(
        np.mean([
            len(set(np.asarray(ids_bf)[r].tolist()) & set(np.asarray(ids_i8)[r].tolist())) / 8.0
            for r in range(t_tok)
        ])
    )
    assert overlap >= 0.95, f"INT8 router top-8 overlap too low: {overlap:.4f}"
    assert np.all(np.isfinite(np.asarray(w_i8)))
    assert np.allclose(np.sum(np.asarray(w_i8), axis=-1), 1.0, atol=1e-4)

