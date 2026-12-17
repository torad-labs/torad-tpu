"""Warmup contracts without a TPU checkpoint."""

from itertools import combinations_with_replacement
from types import SimpleNamespace

import numpy as np
import pytest

from torad_tpu.engine.compilation.coordinator import CompileCoordinator
from torad_tpu.engine.compilation.shapes import (
    DecodeShape,
    build_tiered_warmup_plan,
    coalesced_q_buckets,
    decode_batch_buckets,
    decode_sampling_mode,
    prefill_chunk_buckets,
)


def _prefill(tier):
    return {(s.batch_size, s.q_len, s.logits_mode) for s in tier.prefill}


def _decode(tier):
    return {(s.batch_size, s.stochastic_mode, s.shared_prefix, s.plain) for s in tier.decode}


MODES = ("full_vocab", "top_p")
DEFAULT_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32)


def test_first_traffic_waits_only_for_essential_shapes():
    plan = build_tiered_warmup_plan()
    assert plan.essential.slot_page_helpers
    assert not plan.secondary.slot_page_helpers
    # Boot waits for one prefill width (B=1 prefill pads up to it) and essential (1, 32)
    # decode programs (K6 folds plain fallback into the fused verify program via anchor_only).
    assert _prefill(plan.essential) == {(1, 4096, "last")}
    assert _decode(plan.essential) == {
        (1, "full_vocab", False, False),
        (1, "top_p", False, False),
        (32, "full_vocab", True, False),
        (32, "top_p", True, False),
    }


def test_secondary_covers_every_other_reachable_shape():
    plan = build_tiered_warmup_plan()
    assert _prefill(plan.secondary) == {
        (1, 16, "last"), (1, 64, "last"), (1, 256, "last"), (1, 512, "last"),
        (1, 1024, "last"), (1, 2048, "last"),
        (4, 256, "last"), (4, 512, "last"),
    }
    # High-value interactive buckets warm first in secondary.
    sec_prefill_qs = [s.q_len for s in plan.secondary.prefill if s.batch_size == 1]
    assert sec_prefill_qs[0] == 2048
    assert sec_prefill_qs.index(512) < sec_prefill_qs.index(16)
    assert sec_prefill_qs.index(256) < sec_prefill_qs.index(16)
    every_decode = {
        (b, mode, b >= 2, False) for b in DEFAULT_BUCKETS for mode in MODES
    }
    assert _decode(plan.secondary) == every_decode - _decode(plan.essential)
    assert len(plan.secondary.decode) == len(_decode(plan.secondary)) == 12
    combined = plan.select("all")
    assert combined.prefill == plan.essential.prefill + plan.secondary.prefill
    assert combined.decode == plan.essential.decode + plan.secondary.decode
    assert combined.slot_page_helpers
    with pytest.raises(ValueError, match="tier"):
        plan.select("unknown")


def test_capacity_decides_every_bucket_a_request_can_pad_to():
    # 20 rows pad to 24 and 40 rows to 48: both are dispatched, so both are warmed.
    assert decode_batch_buckets(20) == (1, 2, 4, 8, 12, 16, 24)
    assert decode_batch_buckets(40) == (*DEFAULT_BUCKETS, 48)
    assert decode_batch_buckets(70)[-3:] == (48, 64, 72)
    # A 1000-token prompt runs one 1024-wide chunk even though 1024 > max_context.
    assert prefill_chunk_buckets(1000) == (16, 64, 256, 512, 1024)
    assert prefill_chunk_buckets(16) == (16,)
    assert coalesced_q_buckets(300) == (256, 512)
    assert coalesced_q_buckets(100) == (256,)

    plan = build_tiered_warmup_plan(max_context=1000, max_slots=20)
    assert {s.q_len for s in plan.select("all").prefill if s.batch_size == 1} == {16, 64, 256, 512, 1024}
    assert {s.batch_size for s in plan.select("all").decode} == {1, 2, 4, 8, 12, 16, 24}
    # Coalesced prefill packs four sessions, so fewer slots never reach it.
    small = build_tiered_warmup_plan(max_context=256, max_slots=3).select("all")
    assert {s.batch_size for s in small.prefill} == {1}


def test_greedy_rows_never_select_a_program_of_their_own():
    assert decode_sampling_mode([0.0, 0.0], [1.0, 0.9]) == "full_vocab"
    assert decode_sampling_mode([0.0, 1.0], [0.5, 1.0]) == "full_vocab"
    assert decode_sampling_mode([1.0], [1.0]) == "full_vocab"
    assert decode_sampling_mode([0.0, 0.7], [1.0, 0.95]) == "top_p"
    assert decode_sampling_mode([0.7], [0.95]) == "top_p"


def test_shared_prefix_follows_the_batch_size():
    assert DecodeShape(4, "top_p", shared_prefix=False) == DecodeShape(4, "top_p", shared_prefix=True)
    assert DecodeShape(4, "top_p").shared_prefix
    assert not DecodeShape(1, "top_p", shared_prefix=True).shared_prefix


def test_explicit_buckets_are_respected():
    plan = build_tiered_warmup_plan(
        prefill_chunks=(64, 256, 256, 512, 2048),
        decode_batches=(1, 2, 2),
        essential_decode_batches=(2,),
        max_context=256,
        max_slots=2,
    )
    combined = plan.select("all")
    assert _prefill(combined) == {(1, 64, "last"), (1, 256, "last")}
    assert len(combined.decode) == len(_decode(combined)) == 4
    assert _decode(plan.essential) == {
        (2, "full_vocab", True, False),
        (2, "top_p", True, False),
    }


@pytest.fixture
def tiny_engine():
    """The engine's real AOT/dispatch paths with tiny, donated JAX kernels."""

    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from torad_tpu.engine import executor as runtime

    engine = runtime.LiveTPUv3Engine.__new__(runtime.LiveTPUv3Engine)
    engine.devices = jax.local_devices(backend="cpu")[:1]
    mesh = Mesh(np.asarray(engine.devices), ("tp",))
    engine._sharding_rep = NamedSharding(mesh, P())
    state_sharding = NamedSharding(mesh, P("tp"))

    def state():
        return jax.device_put(np.zeros((1,), dtype=np.int32), state_sharding)

    engine.max_context = 2048
    engine.max_slots = 32
    engine.PAGE_BUCKETS = (2,)
    engine.max_pages_per_seq = 2
    engine.draft_depth = 7
    engine.enable_adaptive_verify = None
    engine.adaptive_min_survival = 0.15
    engine.dspark_weights = object()
    engine._w_common = ()
    engine.gkv, engine.slots, engine.dkv, engine._dspark_arrs = (state() for _ in range(4))
    engine._compile_state = jax.tree.map(
        runtime._compile_arg, ((), engine.gkv, engine.slots, engine._dspark_arrs, engine.dkv),
    )
    engine._compiler = CompileCoordinator()
    engine._plain_decode_compiled = {}
    engine._fused_dspark_compiled = {}
    engine._prefill_compiled = {}
    engine._prefill_commit_compiled = {}

    def get_prefill(is_prefill, b, q, pages, mode, *, use_padded_prefill, has_vision):
        @jax.jit(donate_argnums=(0, 1), out_shardings=(
            state_sharding, state_sharding,
            *((engine._sharding_rep,) * (2 if mode == "none" else 4)),
        ))
        def prefill(gkv, slots, tokens, *meta):
            taps = jnp.zeros((b, q, 8, runtime.HIDDEN_SIZE), dtype=jnp.bfloat16)
            # No valid rows during a dummy prefill, as for the production kernels.
            step = jnp.sum(meta[2], dtype=jnp.int32)
            outputs = (tokens,) if mode == "none" else (tokens, tokens, tokens)
            return gkv + step, slots + step, *outputs, taps

        return prefill

    @jax.jit(donate_argnums=(1,), out_shardings=state_sharding)
    def commit(dw, dkv, taps, positions, slots, mask, write_phys, write_offs, commit_global, commit_local):
        return dkv + jnp.sum(mask, dtype=jnp.int32)

    def get_decode(key):
        if isinstance(key, runtime.PlainDecodeKey):
            @jax.jit(donate_argnums=(0, 1, 3), out_shardings=(
                state_sharding, state_sharding, state_sharding,
                engine._sharding_rep, engine._sharding_rep,
            ))
            def decode_plain(gkv, slots, dw, dkv, meta):
                step = jnp.sum(meta[:, 3], dtype=jnp.int32)
                return gkv + step, slots + step, dkv + step, meta[:, 0], meta

            return decode_plain

        @jax.jit(donate_argnums=(0, 1, 3), out_shardings=(
            state_sharding, state_sharding, state_sharding,
            engine._sharding_rep, engine._sharding_rep, engine._sharding_rep,
        ))
        def decode_fused(gkv, slots, dw, dkv, meta, anchor_only):
            step = jnp.sum(meta[:, 3], dtype=jnp.int32)
            emitted = jnp.broadcast_to(meta[:, 0:1], (meta.shape[0], key.depth + 1))
            n_acc = jnp.where(anchor_only, jnp.ones((meta.shape[0],), jnp.int32), jnp.full((meta.shape[0],), 2, jnp.int32))
            return gkv + step, slots + step, dkv + step, emitted, n_acc, meta

        return decode_fused

    engine._programs = SimpleNamespace(prefill=get_prefill, decode=get_decode)
    engine._dspark_commit_fn = commit
    return engine


def test_compile_only_does_not_donate_buffers_and_live_dispatch_reuses_programs(tiny_engine, monkeypatch):
    engine = tiny_engine
    engine.max_context = 16  # one prefill width
    engine.max_slots = 2  # decode buckets 1 and 2, no coalesced prefill
    original = (engine.gkv, engine.slots, engine.dkv)

    def unexpected_device_work(*args, **kwargs):
        pytest.fail("compile-only warmup must not run helpers or transfer dummy inputs")

    with monkeypatch.context() as m:
        m.setattr(engine, "_put_replicated", unexpected_device_work)
        m.setattr(engine, "_warmup_slot_page_helpers", unexpected_device_work)
        first = engine.warmup_shapes(run_dummy_exec=False)
        # Prefill and its commit, then fused decode at B=1,2 in both sampling modes (0 plain programs!).
        assert first["compiled"] == 6
        assert first["workers"] == 1
        assert engine._plain_decode_compiled == {}
        m.setenv("TORAD_TPU_WARMUP_WORKERS", "2")
        again = engine.warmup_shapes(run_dummy_exec=False)
        assert again["compiled"] == 0
        assert again["skipped_cached"] == 6
        assert again["workers"] == 2

    for before, after in zip(original, (engine.gkv, engine.slots, engine.dkv), strict=True):
        assert before is after and not before.is_deleted()

    with monkeypatch.context() as m:
        m.setattr(engine._programs, "prefill", unexpected_device_work)
        m.setattr(engine._programs, "decode", unexpected_device_work)
        positions = np.arange(16, dtype=np.int32)[None]
        slot_ids = np.zeros(1, dtype=np.int32)
        valid_mask = np.ones((1, 16), dtype=np.bool_)
        greedy, _, _, taps, _ = engine._run_forward_raw(
            is_prefill=True, tok_ids=positions, q_positions=positions, slot_ids=slot_ids,
            valid_batch=np.ones(1, dtype=np.bool_), block_tables=np.zeros((1, 2), dtype=np.int32),
            seq_lens=np.full(1, 16, dtype=np.int32), write_phys=np.zeros_like(positions),
            write_offs=positions, logits_mode="last", valid_tok_mask=valid_mask,
            n_valid_tokens=np.full(1, 16, dtype=np.int32),
        )
        np.testing.assert_array_equal(greedy, positions)
        engine._commit_prefill_taps(
            taps, positions, slot_ids, valid_mask, np.zeros_like(positions), positions
        )
        assert int(engine.dkv[0]) == 16

        # K6: `_dispatch_plain_meta` folds into the already-warmed fused program (width 25 + 2 = 27)
        # with `anchor_only=True`, compiling ZERO `_plain_decode_compiled` programs.
        meta = np.zeros((1, 27), dtype=np.int32)
        meta[0, 0] = 37
        tokens, _ = engine._dispatch_plain_meta(1, 2, "full_vocab", *engine._put_replicated(meta))
        np.testing.assert_array_equal(tokens, [37])
        assert engine._plain_decode_compiled == {}


@pytest.mark.parametrize("vision_only", [False, True])
def test_invalid_worker_count_is_rejected_before_any_shape_is_compiled(tiny_engine, vision_only):
    warm = tiny_engine.warmup_vision_prefill if vision_only else tiny_engine.warmup_shapes
    with pytest.raises(ValueError, match="warmup compile workers"):
        warm(max_compile_workers=0, run_dummy_exec=False)
    assert not tiny_engine._prefill_compiled


def test_live_compile_counters_follow_actual_cache_even_after_manifest_warmup(tiny_engine):
    from concurrent.futures import ThreadPoolExecutor

    from torad_tpu.engine.compilation.manifest import (
        ABIEnvironmentSpec,
        WarmupCoverageAuditorV3,
    )

    abi = ABIEnvironmentSpec("test", 1, "int8", "bf16", False, 7, 2, "a" * 64)
    auditor = WarmupCoverageAuditorV3(abi, expected_shapes=[])
    tiny_engine.warmup_auditor = auditor
    tiny_engine._compiler = CompileCoordinator(auditor)
    tiny_engine._dspark_commit_fn = SimpleNamespace(lower=lambda: SimpleNamespace(compile=lambda: object()))
    dispatch = tiny_engine._prefill_commit_program
    with ThreadPoolExecutor(max_workers=1) as pool:
        first, _ = dispatch(1, 16, (), executor=pool)
        first.result()
        dispatch(1, 16, (), executor=pool)
    assert auditor.coverage_report()["warm_dispatch_hits"] == 0
    dispatch(1, 16, ())
    assert auditor.coverage_report()["warm_dispatch_hits"] == 1
    assert auditor.coverage_report()["unexpected_compile_misses"] == 0
    # A recorded warm shape is not an executable in a new process.
    tiny_engine._prefill_commit_compiled.clear()
    compiled, _ = dispatch(1, 16, ())
    compiled.result()
    assert auditor.coverage_report()["unexpected_compile_misses"] == 1
    dispatch(1, 16, ())
    assert auditor.coverage_report()["warm_dispatch_hits"] == 2


def test_trace_failure_releases_joined_dispatch_and_cache_reader(tiny_engine):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    tracing, release = Event(), Event()

    def fail_lower():
        tracing.set()
        release.wait()
        raise ValueError("could not lower commit")

    tiny_engine._dspark_commit_fn = SimpleNamespace(lower=fail_lower)
    dispatch = tiny_engine._prefill_commit_program
    with ThreadPoolExecutor(max_workers=1) as caller:
        owner = caller.submit(dispatch, 1, 16, ())
        try:
            assert tracing.wait(5)
            joined, second_owner = dispatch(1, 16, ())
            assert not second_owner
        finally:
            release.set()
        with pytest.raises(ValueError, match="could not lower commit"):
            owner.result()
        assert joined.done()
        with pytest.raises(ValueError, match="could not lower commit"):
            joined.result()
    with tiny_engine.quiesce_compiles_for_cache_snapshot(timeout_s=0) as idle:
        assert idle


def test_cancelled_warmup_releases_live_waiters_and_snapshot_barrier(tiny_engine):
    from concurrent.futures import CancelledError, ThreadPoolExecutor
    from threading import Event

    def executable():
        return "ready"

    tiny_engine._dspark_commit_fn = SimpleNamespace(lower=lambda: SimpleNamespace(compile=lambda: executable))
    gate = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(gate.wait)
        try:
            queued, owner = tiny_engine._prefill_commit_program(1, 16, (), executor=pool)
            joined, second_owner = tiny_engine._prefill_commit_program(1, 16, ())
            assert owner and not second_owner and tiny_engine.compiling
            with tiny_engine.quiesce_compiles_for_cache_snapshot(timeout_s=0) as idle:
                assert not idle
            pool.shutdown(wait=False, cancel_futures=True)
        finally:
            gate.set()

    with tiny_engine.quiesce_compiles_for_cache_snapshot(timeout_s=0) as idle:
        assert idle and not tiny_engine.compiling
    for program in (queued, joined):
        assert program.done()
        with pytest.raises(CancelledError):
            program.result()
    retried, owner = tiny_engine._prefill_commit_program(1, 16, ())
    assert owner and retried.result()() == "ready"


def test_foreground_compile_waves_publish_and_report_cache_diagnostics(tiny_engine, monkeypatch):
    import jax

    engine = tiny_engine
    engine.max_context = 16  # one prefill width
    engine.max_slots = 2  # decode buckets 1 and 2, no coalesced prefill
    engine.global_kv_pages = 1536
    engine.global_kv_mode = "int8"
    engine._init_batch_draft_depths({1: 7, 2: 4})
    listeners, durations, waves = [], [], []
    monkeypatch.setattr(jax, "monitoring", SimpleNamespace(
        register_event_listener=listeners.append, unregister_event_listener=listeners.remove,
        register_event_duration_secs_listener=durations.append,
        unregister_event_duration_listener=durations.remove,
    ))

    def helpers(has_dspark):
        assert has_dspark
        for name in ("cache_hits", "cache_misses", "compile_requests_use_cache"):
            listeners[0]("/jax/compilation_cache/" + name)
        durations[0]("/jax/core/compile/backend_compile_duration", 0.125)
        durations[0]("/jax/compilation_cache/cache_retrieval_time_sec", 0.025)
        waves.append("helpers")

    def wave():
        # Every program of the announced wave exists, so a snapshot can publish all of it.
        assert not engine._compiler.busy
        waves.append("wave")

    monkeypatch.setattr(engine, "_warmup_slot_page_helpers", helpers)
    # Full-vocab decode and the prefill/commit pair fill the first wave of four, top-p the second.
    report = engine.warmup_shapes(on_wave_done=wave, max_compile_workers=2)
    assert waves == ["wave", "wave", "helpers", "wave"]
    assert not listeners and not durations
    assert engine._plain_decode_compiled == {}
    assert report["compiled"] == len(report["shapes"]) == 6
    assert all(s["compile_ms"] > 0 and not s["in_memory_hit"] for s in report["shapes"])
    assert {s["shape"]["program_kind"] for s in report["shapes"]} == {"prefill", "prefill_commit", "dspark_decode"}
    diag = report["cache_diagnostics"]
    assert diag["cache_hits"] == diag["cache_misses"] == diag["compile_requests_use_cache"] == 1
    assert diag["backend_compile_s"] == 0.125 and diag["cache_retrieval_s"] == 0.025
    params = diag["static_buffer_params"]
    assert (params["batch_draft_depths"][1], params["batch_draft_depths"][2]) == (7, 4)
    assert params["global_kv_pages"] == 1536 and params["kv_mode"] == "int8" and params["has_dspark"]
    monkeypatch.setattr(jax, "monitoring", None)
    again = engine.warmup_shapes(run_dummy_exec=False)
    assert again["skipped_cached"] == 6
    assert all(s["in_memory_hit"] and s["compile_ms"] == 0 for s in again["shapes"])
    assert again["cache_diagnostics"]["new_compilations"] == 0


def test_publisher_waits_for_the_whole_wave_without_blocking_live_compiles(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    coordinator = CompileCoordinator()
    waiting = Event()
    cond = coordinator._condition
    wait = cond.wait

    def signal_wait(timeout=None):
        waiting.set()
        return wait(timeout)

    monkeypatch.setattr(cond, "wait", signal_wait)

    def snapshot():
        with coordinator.quiesce() as acquired:
            assert not coordinator.busy
            return acquired

    def lowered(value):
        return lambda: SimpleNamespace(compile=lambda: value)

    with ThreadPoolExecutor(max_workers=2) as pool:
        with coordinator.wave():
            reader = pool.submit(snapshot)
            assert waiting.wait(10)
            # A reader waiting for the boundary strands neither the rest of this wave nor live dispatch.
            warm, owned = coordinator.compile_once({}, ("warm",), lowered(42), pool, shape_desc=None)
            assert owned and warm.result(timeout=10) == 42
            live, owned = coordinator.compile_once({}, ("live",), lowered(7), shape_desc=None)
            assert owned and live.result() == 7
            assert not reader.done()
            with coordinator.quiesce(timeout_s=0) as acquired:
                assert not acquired
        assert reader.result(timeout=10)


def test_live_decode_joins_an_in_flight_compile_while_other_shapes_compile(tiny_engine, monkeypatch):
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, current_thread

    engine = tiny_engine
    engine.max_context = 16
    engine.max_slots = 16
    decode = engine._programs.decode
    held = (2, 12)
    compile_started = {b: Event() for b in held}
    release = {b: Event() for b in held}
    joined = Event()
    compile_counts = Counter()

    def observed_decode(key):
        fn = decode(key)
        batch, stochastic_mode = key.batch, key.mode
        hold = batch in held and stochastic_mode == "full_vocab"

        def lower(*operands):
            assert current_thread().name.startswith("warmup-caller")
            lowered = fn.lower(*operands)

            def compile():
                assert current_thread().name.startswith("xla-warmup")
                compile_counts[batch, stochastic_mode] += 1
                if hold:
                    compile_started[batch].set()
                    assert release[batch].wait(10)
                return lowered.compile()

            return SimpleNamespace(compile=compile)

        return SimpleNamespace(lower=lower)

    monkeypatch.setattr(engine._programs, "decode", observed_decode)
    decode_program = engine._decode_program

    def observed_decode_program(**kwargs):
        result = decode_program(**kwargs)
        if kwargs.get("executor") is None:
            joined.set()
        return result

    monkeypatch.setattr(engine, "_decode_program", observed_decode_program)
    meta = np.zeros((2, 27), dtype=np.int32)
    meta[:, 0] = [17, 42]
    meta_j, = engine._put_replicated(meta)

    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="warmup-caller") as warm_pool,
        ThreadPoolExecutor(max_workers=1) as live_pool,
    ):
        warming = warm_pool.submit(
            engine.warmup_shapes, tier="secondary", run_dummy_exec=False, max_compile_workers=3,
        )
        try:
            assert all(started.wait(10) for started in compile_started.values())
            live = live_pool.submit(engine._dispatch_dspark_meta, 2, 2, "full_vocab", meta_j)
            assert joined.wait(10)
            release[2].set()
            tokens, _, _ = live.result(timeout=10)
            np.testing.assert_array_equal(tokens[:, 0], [17, 42])
            assert not warming.done()  # Live decode does not wait for the other bucket.
        finally:
            for event in release.values():
                event.set()
        assert warming.result(timeout=10)["skipped_cached"] == 0
    # Every secondary fused program compiled once; the live step joined, not recompiled.
    secondary = build_tiered_warmup_plan(max_context=16, max_slots=16).secondary
    assert compile_counts == {(s.batch_size, s.stochastic_mode): 1 for s in secondary.decode if not s.plain}


def test_essential_dummy_dispatch_warms_helpers_and_leaves_reserved_state_unchanged(tiny_engine, monkeypatch):
    engine = tiny_engine
    engine.max_context = 256  # one essential prefill width
    engine.max_slots = 2
    helpers = []
    monkeypatch.setattr(engine, "_warmup_slot_page_helpers", helpers.append)
    monkeypatch.setenv("TORAD_TPU_WARMUP_WORKERS", "2")
    summary = engine.warmup_shapes(tier="essential", max_compile_workers=1)
    assert helpers == [True]
    assert summary["ran_slot_page_helpers"]
    assert summary["workers"] == 1
    # The widest reachable prefill width + commit, plus B=1 and ceiling B=2 fused decode in both modes (0 plain!).
    assert summary["compiled"] == 6
    assert engine._plain_decode_compiled == {}
    assert tuple(int(arr[0]) for arr in (engine.gkv, engine.slots, engine.dkv)) == (0, 0, 0)


# ---------------------------------------------------------------------------
# After warmup, live dispatch reaches exactly the warmed programs.
# ---------------------------------------------------------------------------
_PAGE = 1024
_VOCAB = 8


class _RecordingCache(dict):
    """A compiled-program cache that remembers which programs dispatch looked up."""

    def __init__(self):
        super().__init__()
        self.dispatched = set()

    def get(self, key, default=None):
        if key in self:
            self.dispatched.add(key)
        return super().get(key, default)


class _PageCacheStub:
    """Prefix caching on (page-aligned chunks, branch-point snapshots) without a real cache."""

    evictable_page_count = 0

    def insert_or_pin_page(self, parent_hash, page_hash, phys_page, snapshot=None):
        return phys_page, False


def _dispatch_engine(*, max_slots, max_context, dspark, prefix_cache):
    """Real warmup, chunk planning and decode dispatch; programs are host fakes."""
    from threading import RLock

    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from torad_tpu.engine import executor as runtime

    engine = runtime.LiveTPUv3Engine.__new__(runtime.LiveTPUv3Engine)
    engine.devices = jax.local_devices(backend="cpu")[:1]
    engine._sharding_rep = NamedSharding(Mesh(np.asarray(engine.devices), ("tp",)), P())
    engine._exec_lock = RLock()
    engine._compiler = CompileCoordinator()
    caches = {
        "prefill": _RecordingCache(), "prefill_commit": _RecordingCache(),
        "plain_decode": _RecordingCache(), "dspark_decode": _RecordingCache(),
    }
    engine._prefill_compiled = caches["prefill"]
    engine._prefill_commit_compiled = caches["prefill_commit"]
    engine._plain_decode_compiled = caches["plain_decode"]
    engine._fused_dspark_compiled = caches["dspark_decode"]
    engine.warmup_auditor = None

    engine.max_slots = max_slots
    engine.max_context = max_context
    engine.max_pages_per_seq = -(-max_context // _PAGE)
    engine.PAGE_BUCKETS = (engine.max_pages_per_seq,)
    engine.draft_depth = 7 if dspark else 0
    engine._init_batch_draft_depths(None)
    engine.enable_adaptive_verify = None
    engine.adaptive_min_survival = 0.15
    state = object() if dspark else None
    engine.dspark_weights = engine.dkv = engine._dspark_arrs = engine._dspark_commit_fn = state
    engine.gkv = engine.slots = object()
    engine._w_common = ()
    engine._compile_state = ((), engine.gkv, engine.slots, state, state)
    engine.dspark_ctx_len = 4096
    engine.prefix_cache = _PageCacheStub() if prefix_cache else None
    engine._async_snapshotter = None
    engine.capture_slot_boundary = lambda *args, **kwargs: None
    engine.weights = SimpleNamespace(unpadded_vocab_size=_VOCAB)
    engine._rng = np.random.default_rng(0)
    engine.total_prefill_tokens = 0
    engine.total_decode_tokens = 0
    engine.dspark_steps = 0
    engine.dspark_accepted_total = 0
    engine._dspark_bucket_stats = {}
    # Session and allocator state the numerical canary probe opens and closes.
    engine.sessions = {}
    engine._free_slots = list(range(max_slots, 0, -1))
    engine._free_pages = []
    engine._async_turn_parker = None
    engine._reset_slot_fn = lambda slots, slot_id: slots
    engine._reset_gkv_near_slot_fn = engine._reset_dkv_slot_fn = engine._reset_quest_page_fn = None
    engine._numerical_canary_probe_sid = None
    engine._numerical_canary_nan_hook = None
    engine.live_nan_events = 0
    engine.peak_resident = 0
    return engine, caches


def _fake_program(kind, key):
    def prefill(gkv, slots, tokens, *meta):
        b = tokens.shape[0]
        vals = np.broadcast_to(np.float32([3.0, 1.0]), (b, 1, 2))
        ids = np.broadcast_to(np.int32([1, 2]), (b, 1, 2))
        return gkv, slots, np.ones((b, 1), np.int32), vals, ids, None

    def commit(dw, dkv, *taps_and_meta):
        return dkv

    def plain(gkv, slots, *state_and_meta):
        meta = np.asarray(state_and_meta[-1])
        if key[-1]:  # has DSpark: keep its cache in step
            return gkv, slots, state_and_meta[1], meta[:, 0], meta
        return gkv, slots, meta[:, 0], meta

    def fused(gkv, slots, dw, dkv, meta, anchor_only=False):
        meta_arr = np.asarray(meta)
        b = meta_arr.shape[0]
        pb = int(key[1]) if isinstance(key, tuple) and len(key) >= 2 else 0
        vq = max(1, (meta_arr.shape[1] - pb - 9) // 2) if pb > 0 else 8
        return gkv, slots, dkv, np.zeros((b, vq), np.int32), np.ones((b,), np.int32), meta

    return {"prefill": prefill, "prefill_commit": commit, "plain_decode": plain, "dspark_decode": fused}[kind]


def _drive_decode(engine, *, dspark):
    """Every batch size, sampling mix and shared-prefix layout the scheduler can hand over."""
    n_max = engine.max_slots
    rows = {
        "greedy": [(0.0, 1.0), (0.0, 0.95)],
        "full_vocab": [(1.0, 1.0)],
        "nucleus": [(0.7, 0.95)],
        "greedy+full_vocab": [(0.0, 0.95), (1.0, 1.0)],
        "greedy+nucleus": [(0.0, 1.0), (0.8, 0.9)],
        "all": [(0.0, 0.95), (1.0, 1.0), (0.6, 0.8)],
    }
    headroom = 2 * (engine.draft_depth + 1) + 2
    lengths = [min(100, engine.max_context - headroom)]
    if engine.max_context >= 3 * _PAGE + headroom:
        lengths.append(3 * _PAGE - 10)  # two shared far pages when the batch shares them
    for length in lengths:
        for share in (False, True):
            if share and length <= 2 * _PAGE:
                continue  # sessions share far pages only past the first two
            for n in range(1, n_max + 1):
                for pattern in rows.values():
                    engine.sessions = {}
                    engine._free_pages = list(range(10_000, 10_000 + 8 * n_max * engine.max_pages_per_seq))
                    shared_pages = [1, 2]
                    sids = []
                    for i in range(n):
                        sid = f"s{i}"
                        sess = engine.sessions[sid] = _new_session(sid, i + 1)
                        sess.token_ids = [1] * length
                        if share:
                            sess.page_table = list(shared_pages)
                        engine.ensure_pages(sess, length + 1)
                        sids.append(sid)
                    temps = [pattern[i % len(pattern)][0] for i in range(n)]
                    tps = [pattern[i % len(pattern)][1] for i in range(n)]
                    toks = [1] * n
                    # The plain kernel runs at any batch size: always without DSpark, and
                    # with it for rows near the context limit or when drafting is off.
                    sig, _, next_meta = engine.submit_plain_step(sids, toks, temperatures=temps, top_ps=tps)
                    engine.submit_plain_step_from_meta(sig, next_meta)
                    if dspark:
                        sig, _, _, next_meta = engine.submit_dspark_step(
                            sids, toks, temperatures=temps, top_ps=tps,
                        )
                        engine.submit_dspark_step_from_meta(sig, next_meta)
    engine.sessions = {}


def _new_session(sid, slot_id):
    from torad_tpu.engine.executor import LiveSession

    return LiveSession(session_id=sid, slot_id=slot_id)


def _prefill_session(engine, sid, slot_id, total, pos, targets=()):
    sess = engine.sessions[sid] = _new_session(sid, slot_id)
    sess.prefill_tokens = [1] * total
    sess.prefill_pos = pos
    sess.dspark_pos = pos
    sess.snapshot_target_pages = frozenset(targets)
    engine.ensure_pages(sess, total)
    return sess


def _drive_prefill(engine):
    """Prompt lengths, resumes mid-page and on a page, branch-point snapshots and chunk caps."""
    lengths = [
        n for n in (1, 15, 16, 17, 64, 65, 255, 257, 511, 512, 513, 1000, 1023, 1024, 1025,
                    1500, 2047, 2048, 2049, 3000, 4097, 5000)
        if n <= engine.max_context
    ] or [engine.max_context]
    resumes = (0, 300, 1023, 1024, 1500, 2048)
    caps = (None, 16, 100, 512, 2048)
    target_sets = ((), (1, 2, 3, 4))
    for total in lengths:
        for pos in (p for p in resumes if p < total):
            for cap in caps:
                for targets in target_sets:
                    engine.sessions = {}
                    engine._free_pages = list(range(1, 64))
                    _prefill_session(engine, "p", 1, total, pos, targets)
                    first = None
                    while first is None:
                        n, first = engine.prefill_one_chunk("p", max_chunk_tokens=cap)
                        assert n > 0

    # Several sessions waiting at once: the coalesced pass plus solo chunks for the rest.
    remaining = [n for n in (10, 200, 300, 600, 1500) if n <= engine.max_context]
    for group in range(2, min(4, engine.max_slots) + 1):
        for sizes in combinations_with_replacement(remaining, group):
            for budget in (512, 2048):
                engine.sessions = {}
                engine._free_pages = list(range(1, 64))
                sids = [f"b{i}" for i in range(group)]
                for i, (sid, size) in enumerate(zip(sids, sizes)):
                    resumed = min(100 * i, engine.max_context - size)
                    _prefill_session(engine, sid, i + 1, size + resumed, resumed)
                pending = list(sids)
                while pending:
                    temps = [0.0 if i % 2 else 1.0 for i in range(len(pending))]
                    results = engine.prefill_batched_chunks(
                        pending, temperatures=temps, top_ps=[0.95] * len(pending), max_total_tokens=budget,
                    )
                    pending = [sid for sid, (_, first) in zip(pending, results) if first is None]
    engine.sessions = {}

    # The numerical canary probes an isolated, unaligned prefill.
    engine._free_pages = list(range(1, 64))
    for total in (n for n in (1, 17, 300, 1500, 2049, 5000) if n <= engine.max_context):
        assert engine.run_numerical_canary_probe([1] * total) is not None


@pytest.mark.parametrize(
    ("max_slots", "max_context", "dspark", "prefix_cache"),
    [
        (12, 8192, True, True),
        (40, 8192, True, False),
        (20, 300, True, True),
        (3, 1000, False, True),
        (32, 8192, False, False),
    ],
)
def test_after_warmup_dispatch_compiles_nothing_and_reaches_every_warmed_program(
    max_slots, max_context, dspark, prefix_cache,
):
    engine, caches = _dispatch_engine(
        max_slots=max_slots, max_context=max_context, dspark=dspark, prefix_cache=prefix_cache,
    )
    names = {id(cache): name for name, cache in caches.items()}
    serving = False
    compiled_while_serving = []

    def compile_once(cache, key, lower, executor=None, shape_desc=None):
        if serving:
            compiled_while_serving.append((names[id(cache)], key))
        program = cache[key] = _fake_program(names[id(cache)], key)
        return program, True

    engine._compiler.compile_once = compile_once
    summary = engine.warmup_shapes(run_dummy_exec=False, max_compile_workers=1)
    warmed = {name: set(cache) for name, cache in caches.items()}
    assert summary["compiled"] == sum(map(len, warmed.values()))

    serving = True
    _drive_decode(engine, dspark=dspark)
    _drive_prefill(engine)

    assert compiled_while_serving == []
    # Warmup compiles nothing dispatch cannot reach, either.
    assert {name: cache.dispatched for name, cache in caches.items()} == warmed


@pytest.mark.parametrize(("max_context", "dspark"), [(8192, True), (1000, False)])
def test_before_background_warmup_ends_b1_prefill_pads_up_to_an_essential_program(max_context, dspark):
    engine, caches = _dispatch_engine(max_slots=4, max_context=max_context, dspark=dspark, prefix_cache=True)
    names = {id(cache): name for name, cache in caches.items()}
    compiled_while_serving = []

    def compile_once(cache, key, lower, executor=None, shape_desc=None):
        if executor is None:
            compiled_while_serving.append((names[id(cache)], key))
        program = cache[key] = _fake_program(names[id(cache)], key)
        return program, True

    engine._compiler.compile_once = compile_once
    engine.warmup_shapes(tier="essential", run_dummy_exec=False, max_compile_workers=1)

    for total in (n for n in (1, 17, 300, 1000, 1500, 2049, 5000) if n <= max_context):
        for pos in (p for p in (0, 300, 1024) if p < total):
            for cap in (None, 16, 512):
                engine.sessions = {}
                engine._free_pages = list(range(1, 64))
                _prefill_session(engine, "p", 1, total, pos, (1, 2))
                first = None
                while first is None:
                    _, first = engine.prefill_one_chunk("p", max_chunk_tokens=cap)
    assert compiled_while_serving == []


def test_before_background_warmup_ends_all_live_decode_and_prefill_compile_nothing():
    """Permanent invariant: after ONLY `tier='essential'` (before background secondary warmup completes),
    ALL live traffic across `n in 1..max_slots` (`max_slots=32`) — DSpark decode, plain decode fallback
    (including near-`max_context` spillover), `B=1` text + vision prefill, and `prefill_batched_chunks` —
    MUST pad into already-warm essential programs and compile NOTHING on the live serving thread!
    """
    from torad_tpu.engine import executor as runtime

    engine, caches = _dispatch_engine(
        max_slots=32, max_context=8192, dspark=True, prefix_cache=True,
    )
    engine.vision_encoder = object()
    names = {id(cache): name for name, cache in caches.items()}
    serving = False
    compiled_while_serving = []

    def compile_once(cache, key, lower, executor=None, shape_desc=None):
        if serving or executor is None:
            compiled_while_serving.append((names[id(cache)], key))
        program = cache[key] = _fake_program(names[id(cache)], key)
        return program, True

    engine._compiler.compile_once = compile_once
    engine.warmup_shapes(tier="essential", run_dummy_exec=False, max_compile_workers=1)

    serving = True
    # 1. Drive ALL `n in 1..32` across DSpark & plain async pipeline decode in all sampling/shared-prefix regimes.
    _drive_decode(engine, dspark=True)

    # 2. Drive synchronous `decode_step_dspark` and near-`max_context` plain spillover across ALL `n in 1..32`.
    for n in range(1, engine.max_slots + 1):
        for mode_temps, mode_tps in (([0.0] * n, [1.0] * n), ([0.8] * n, [0.9] * n)):
            engine.sessions = {}
            engine._free_pages = list(range(10_000, 12_000))
            sids = []
            for i in range(n):
                sid = f"sync-{i}"
                sess = engine.sessions[sid] = _new_session(sid, i + 1)
                # Mix normal-length rows with a near-max_context row (`max_context - 1`) that forces plain fallback!
                tok_len = (engine.max_context - 1) if (i == 0 and n % 3 == 0) else 256
                sess.token_ids = [1] * tok_len
                engine.ensure_pages(sess, tok_len + 1)
                sids.append(sid)
            out = engine.decode_step_dspark(sids, [1] * n, temperatures=mode_temps, top_ps=mode_tps)
            assert len(out) == n and all(len(row) >= 1 for row in out)

    # 3. Drive `B=1` text prefill, `prefill_batched_chunks`, and canary probes while secondary is still cold.
    _drive_prefill(engine)

    # 4. Drive `B=1` vision prefill AND mixed vision + text `prefill_batched_chunks`.
    emb = np.ones((8, runtime.HIDDEN_SIZE), dtype=np.float32)
    for total in (64, 300, 1500, 2500):
        for cap in (None, 256, 512):
            engine.sessions = {}
            engine._free_pages = list(range(1, 128))
            s_vis = _new_session("vis", 1)
            s_vis.prefill_tokens = [1] * 12 + list(range(-2008, -2000)) + [1] * (total - 20)
            s_vis.vision_spans = ((12, 20, emb),)
            engine.sessions["vis"] = s_vis
            engine.ensure_pages(s_vis, total)
            first = None
            while first is None:
                cn, first = engine.prefill_one_chunk("vis", max_chunk_tokens=cap)
                assert cn > 0

    engine.sessions = {}
    engine._free_pages = list(range(1, 128))
    s_v0 = _new_session("mv0", 1)
    s_v0.prefill_tokens = [1] * 8 + list(range(-2008, -2000)) + [1] * 184
    s_v0.vision_spans = ((8, 16, emb),)
    engine.sessions["mv0"] = s_v0
    engine.ensure_pages(s_v0, 200)
    for j in range(1, 4):
        _prefill_session(engine, f"mt{j}", j + 1, 200, 0)
    pending_mix = ["mv0", "mt1", "mt2", "mt3"]
    while pending_mix:
        res_mix = engine.prefill_batched_chunks(pending_mix, max_total_tokens=2048)
        pending_mix = [sid for sid, (_, ftok) in zip(pending_mix, res_mix) if ftok is None]
    engine.sessions = {}

    assert compiled_while_serving == []


def test_draft_sweep_reuses_only_programs_with_matching_verify_width(tiny_engine):
    from benchmarks.bench_batch_draft_depths_v3 import set_engine_draft_depth_inplace
    from torad_tpu.engine.pipeline import dspark_meta_layout

    engine = tiny_engine
    engine.max_context, engine.max_slots = 16, 1
    # The configured maximum is seven but the initial bucket was warmed at four.
    engine._init_batch_draft_depths({1: 4})
    engine.warmup_shapes(run_dummy_exec=False, max_compile_workers=1)
    for depth in (2, 7, 4):
        set_engine_draft_depth_inplace(engine, depth)
        width = dspark_meta_layout(depth + 1)[1] + 2
        meta, = engine._put_replicated(np.zeros((1, width), dtype=np.int32))
        tokens, _, next_meta = engine._dispatch_dspark_meta(1, 2, "full_vocab", meta)
        assert tokens.shape == (1, depth + 1)
        assert next_meta.shape == (1, width)
    assert engine.warmup_shapes(run_dummy_exec=False, max_compile_workers=1)["compiled"] == 0


def test_adaptive_verify_defaults_off_even_on_large_batches(tiny_engine):
    engine = tiny_engine
    engine.max_context = 16  # one prefill width
    engine.max_slots = 8  # decode buckets 1, 2, 4 and 8
    fused = engine._fused_dspark_compiled

    engine.enable_adaptive_verify = None
    engine.warmup_shapes(run_dummy_exec=False, max_compile_workers=1)
    assert {(key.batch, key.adaptive) for key in fused} == {(b, False) for b in (1, 2, 4, 8)}

    unset = set(fused)
    engine.enable_adaptive_verify = True
    engine.warmup_shapes(run_dummy_exec=False, max_compile_workers=1)
    assert {(key.batch, key.adaptive) for key in set(fused) - unset} == {(b, True) for b in (1, 2, 4, 8)}


def test_a_stop_request_after_a_wave_admits_no_further_wave(tiny_engine, monkeypatch):
    engine = tiny_engine
    engine.max_context = 16
    engine.max_slots = 2
    engine.global_kv_pages = 1536
    engine.global_kv_mode = "int8"
    engine._init_batch_draft_depths({1: 7, 2: 4})
    events = []
    monkeypatch.setattr(engine, "_warmup_slot_page_helpers", lambda has_dspark: events.append("helpers"))

    def wave_done():
        events.append("wave")
        return True  # shutdown requested

    report = engine.warmup_shapes(on_wave_done=wave_done, max_compile_workers=2)
    # The wave in flight finishes; the second wave and the helper wave are not admitted.
    assert events == ["wave"]
    assert report["stopped_early"] is True and report["ran_slot_page_helpers"] is False
    assert 0 < report["compiled"] < 6
