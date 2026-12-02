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
    assert cfg.max_context == 327_680
    assert cfg.advertised_context == 294_912
    assert cfg.max_batch_size == 32
    assert cfg.draft_depth == 7
    assert cfg.host_kv_gb == pytest.approx(128.0)
    assert cfg.idle_offload_ttl_s == pytest.approx(1800.0)
    assert cfg.kv_disk_gb == pytest.approx(256.0)
    assert cfg.disable_mmproj is False
    assert cfg.batch_draft_depths is None  # Resolves to DEFAULT_BATCH_DRAFT_DEPTHS

    sig = inspect.signature(http_mod.run_v3_gguf_server).parameters
    assert sig["draft_depth"].default == 7
    assert sig["idle_offload_ttl_s"].default == pytest.approx(1800.0)
    assert sig["host_kv_gb"].default == pytest.approx(128.0)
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
    `dspark_paged_two_way_attn_v3`, and Zero-`Z` Gumbel Markov drafting on `full_vocab`.
    """
    assert warmup_mod.DEFAULT_BATCH_DRAFT_DEPTHS == {
        1: 7,
        2: 7,
        4: 7,
        8: 3,
        16: 3,
        32: 2,
    }
    resolved = {
        b: warmup_mod.resolve_draft_k_for_batch(b, max_draft_depth=7)
        for b in (1, 2, 4, 8, 12, 16, 24, 32)
    }
    assert resolved == {1: 7, 2: 7, 4: 7, 8: 3, 12: 3, 16: 3, 24: 2, 32: 2}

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
    zero_z_calls: list[int] = []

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

    orig_zero_z = engine_mod._sharded_zero_z_gumbel_argmax

    def _spy_zero_z(*args, **kwargs):
        zero_z_calls.append(1)
        return orig_zero_z(*args, **kwargs)

    monkeypatch.setattr(engine_mod, "w8a8_dense_pallas_v3", _spy_w8a8)
    monkeypatch.setattr(engine_mod, "dspark_qk_rms_rope_v3", _spy_rope)
    monkeypatch.setattr(engine_mod, "dspark_two_way_attn_v3", _spy_swa_attn)
    monkeypatch.setattr(engine_mod, "dspark_paged_two_way_attn_v3", _spy_paged_attn)
    monkeypatch.setattr(engine_mod, "_sharded_zero_z_gumbel_argmax", _spy_zero_z)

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

    for b, draft_k in ((4, 7), (12, 3)):
        w8a8_calls.clear()
        rope_calls.clear()
        swa_attn_calls.clear()
        paged_attn_calls.clear()
        zero_z_calls.clear()

        @jax.jit
        def _trace_dspark(tok_e, tok_n, lm_i8, lm_sc, dw, dkv, anc_t, anc_p, sids, bt, temps, seed):
            def _shard(te, tn, li, ls, dw_s, dkv_s, at, ap, si, bt_s, tp_s, sd):
                key = jax.random.key(sd, impl="rbg")
                d_toks, q_d, _, _, _ = engine_mod._dspark_draft7_core(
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
                return d_toks, q_d

            return jax.shard_map(
                _shard,
                mesh=mesh,
                in_specs=(
                    P("tp"), P("tp"), P("tp"), P("tp"), P("tp"), P("tp"),
                    P(), P(), P(), P(), P(), P(),
                ),
                out_specs=(P(), P()),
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
        # `jax.lax.scan` traces `_markov_step_full_vocab_zero_z` once and unrolls `draft_k` steps in HLO
        assert len(zero_z_calls) == 1
        assert traced.out_info[0].shape == (b, draft_k)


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
# 5. Fast Warm Bring-Up (`11` Essential Shapes) + Zero Live Compiles (`P1-A`)
# ---------------------------------------------------------------------------
def test_permanent_trimmed_essential_warmup_and_zero_live_compiles():
    """Essential warmup stays minimal (`(2048,)` prefill + `(1, 32)` decode) while guaranteeing
    ZERO synchronous live compiles across all batch sizes and prompt lengths.
    """
    assert warmup_mod.ESSENTIAL_PREFILL_CHUNKS == (2048,)
    assert warmup_mod.ESSENTIAL_DECODE_BUCKETS == (1, 32)
    plan = warmup_mod.build_tiered_warmup_plan()
    assert len(plan.essential.prefill) == 1
    assert len(plan.essential.decode) == 8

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
