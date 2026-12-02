"""Warmup contracts without a TPU checkpoint."""

import pytest

from models.inkling2_small.serving.warmup_planner import build_tiered_warmup_plan


def _prefill(tier):
    return {(s.batch_size, s.q_len, s.logits_mode) for s in tier.prefill}


def _decode(tier):
    return {(s.batch_size, s.stochastic_mode, s.shared_prefix, s.plain) for s in tier.decode}


def test_first_traffic_waits_only_for_essential_shapes():
    plan = build_tiered_warmup_plan()
    assert plan.essential.slot_page_helpers
    assert not plan.secondary.slot_page_helpers
    assert _prefill(plan.essential) == {
        (1, 2048, "last"),
        (1, 2048, "none"),
    }
    assert _decode(plan.essential) == {
        (1, "full_vocab", False, False),
        (8, "full_vocab", False, False),
    }


def test_secondary_covers_remaining_live_shapes_without_dead_none_variants():
    plan = build_tiered_warmup_plan()
    assert _prefill(plan.secondary) == {
        (1, 16, "last"), (1, 64, "last"), (1, 256, "last"),
        (1, 512, "last"), (1, 512, "none"), (1, 1024, "last"), (1, 1024, "none"),
        (4, 256, "last"), (4, 512, "last"),
    }
    # High-value interactive buckets warm first in secondary.
    sec_prefill_qs = [s.q_len for s in plan.secondary.prefill if s.batch_size == 1 and s.logits_mode == "last"]
    assert sec_prefill_qs.index(512) < sec_prefill_qs.index(16)
    assert sec_prefill_qs.index(256) < sec_prefill_qs.index(16)
    assert _decode(plan.secondary) == {
        *((b, "full_vocab", False, False) for b in (2, 4, 12, 16, 24, 32)),
        (1, "full_vocab", False, True),
        *((b, "full_vocab", True, False) for b in (2, 4, 8, 12, 16, 24, 32)),
        *((b, "top_p", False, False) for b in (1, 4, 8, 12, 16, 24, 32)),
        (1, "greedy", False, False),
    }
    combined = plan.select("all")
    assert combined.prefill == plan.essential.prefill + plan.secondary.prefill
    assert combined.decode == plan.essential.decode + plan.secondary.decode
    assert combined.slot_page_helpers
    with pytest.raises(ValueError, match="tier"):
        plan.select("unknown")


def test_explicit_buckets_and_disabled_features_are_respected():
    plan = build_tiered_warmup_plan(
        prefill_chunks=(64, 256, 256, 512, 2048),
        decode_batches=(1, 2, 2, 4, 32),
        max_context=256,
        max_slots=2,
        include_stochastic=False,
        include_top_p=True,
        include_greedy=False,
        include_shared_prefix=True,
        include_batched_prefill=True,
    )
    combined = plan.select("all")
    assert _prefill(combined) == {(1, 64, "last"), (1, 256, "last")}
    assert _decode(combined) == {(1, "top_p", False, False)}
    assert len(combined.prefill) == 2

    plan = build_tiered_warmup_plan(
        prefill_chunks=(), decode_batches=(1, 2, 2, 4), max_slots=4,
        include_shared_prefix=False, include_batched_prefill=True,
    )
    assert _prefill(plan.select("all")) == {(4, 256, "last"), (4, 512, "last")}
    assert sum(s.batch_size == 2 and s.stochastic_mode == "full_vocab"
               for s in plan.select("all").decode) == 1
    assert not any(s.shared_prefix for s in plan.select("all").decode)


@pytest.fixture
def tiny_engine():
    """The engine's real AOT/dispatch paths with tiny, donated JAX kernels."""
    from threading import Lock

    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from models.inkling2_small.serving import engine as runtime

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
    engine._dspark_meta_hdr = 25
    engine._dspark_meta_c_base = 20
    engine.dspark_weights = object()
    engine._w_common = ()
    engine.gkv, engine.slots, engine.dkv, engine._dspark_arrs = (state() for _ in range(4))
    engine._compile_state = jax.tree.map(
        runtime._compile_arg, ((), engine.gkv, engine.slots, engine._dspark_arrs, engine.dkv),
    )
    engine._compile_lock = Lock()
    engine._compiles_in_flight = {}
    engine._plain_decode_compiled = {}
    engine._fused_dspark_compiled = {}
    engine._prefill_compiled = {}
    engine._prefill_commit_compiled = {}

    def get_prefill(is_prefill, b, q, pages, mode, *, use_padded_prefill):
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
    def commit(dw, dkv, taps, positions, slots, mask):
        return dkv + jnp.sum(mask, dtype=jnp.int32)

    def get_decode(*args, plain=False, **kwargs):
        @jax.jit(donate_argnums=(0, 1, 3), out_shardings=(
            state_sharding, state_sharding, state_sharding,
            *((engine._sharding_rep,) * (2 if plain else 3)),
        ))
        def decode(gkv, slots, dw, dkv, meta):
            if plain:
                step = jnp.sum(meta[:, 3], dtype=jnp.int32)
                return gkv + step, slots + step, dkv + step, meta[:, 0], meta
            step = jnp.sum(meta[:, 3], dtype=jnp.int32)
            return gkv + step, slots + step, dkv + step, meta[:, 0], meta[:, 1], meta

        return decode

    engine._get_fwd_fn = get_prefill
    engine._get_plain_decode_fn = lambda *a, **kw: get_decode(*a, plain=True, **kw)
    engine._get_fused_dspark_fn = get_decode
    engine._dspark_commit_fn = commit
    return engine


def test_compile_only_does_not_donate_buffers_and_live_dispatch_reuses_programs(tiny_engine, monkeypatch):
    import numpy as np

    engine = tiny_engine
    original = (engine.gkv, engine.slots, engine.dkv)

    def unexpected_device_work(*args, **kwargs):
        pytest.fail("compile-only warmup must not run helpers or transfer dummy inputs")

    with monkeypatch.context() as m:
        m.setattr(engine, "_put_replicated", unexpected_device_work)
        m.setattr(engine, "_warmup_slot_page_helpers", unexpected_device_work)
        options = dict(
            prefill_chunks=(16,), decode_batches=(1, 2), include_batched_prefill=False,
            include_greedy=False, include_top_p=False, include_shared_prefix=False, run_dummy_exec=False,
        )
        first = engine.warmup_shapes(**options)
        assert first["compiled"] == 5  # prefill, commit, two fused decode buckets, plain fallback
        assert first["workers"] == 1
        m.setenv("TORAD_TPU_WARMUP_WORKERS", "2")
        again = engine.warmup_shapes(**options)
        assert again["compiled"] == 0
        assert again["skipped_cached"] == 5
        assert again["workers"] == 2

    for before, after in zip(original, (engine.gkv, engine.slots, engine.dkv), strict=True):
        assert before is after and not before.is_deleted()

    with monkeypatch.context() as m:
        m.setattr(engine, "_get_fwd_fn", unexpected_device_work)
        m.setattr(engine, "_get_plain_decode_fn", unexpected_device_work)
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
        engine._commit_prefill_taps(taps, positions, slot_ids, valid_mask)
        assert int(engine.dkv[0]) == 16

        meta = np.zeros((1, 13), dtype=np.int32)
        meta[0, 0] = 37
        tokens, _ = engine._dispatch_plain_meta(1, 2, "full_vocab", False, *engine._put_replicated(meta))
        np.testing.assert_array_equal(tokens, [37])


def test_live_decode_joins_an_in_flight_compile_while_other_shapes_compile(tiny_engine, monkeypatch):
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, current_thread
    from types import SimpleNamespace

    import numpy as np

    engine = tiny_engine
    get_fused = engine._get_fused_dspark_fn
    compile_started = {2: Event(), 16: Event()}
    release = {2: Event(), 16: Event()}
    joined = Event()
    compile_counts = Counter()

    def observed_get_fused(batch, *args, **kwargs):
        fn = get_fused(batch, *args, **kwargs)

        def lower(*operands):
            assert current_thread().name.startswith("warmup-caller")
            lowered = fn.lower(*operands)

            def compile():
                assert current_thread().name.startswith("xla-warmup")
                compile_counts[batch] += 1
                compile_started[batch].set()
                assert release[batch].wait(10)
                return lowered.compile()

            return SimpleNamespace(compile=compile)

        return SimpleNamespace(lower=lower)

    monkeypatch.setattr(engine, "_get_fused_dspark_fn", observed_get_fused)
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
            engine.warmup_shapes, tier="secondary", run_dummy_exec=False,
            prefill_chunks=(), decode_batches=(2, 16),
            include_shared_prefix=False, include_batched_prefill=False,
            include_top_p=False, include_greedy=False, max_compile_workers=2,
        )
        try:
            assert all(started.wait(10) for started in compile_started.values())
            live = live_pool.submit(engine._dispatch_dspark_meta, 2, 2, "full_vocab", False, False, meta_j)
            assert joined.wait(10)
            release[2].set()
            tokens, _, _ = live.result(timeout=10)
            np.testing.assert_array_equal(tokens, [17, 42])
            assert not warming.done()  # Live decode does not wait for the other bucket.
        finally:
            for event in release.values():
                event.set()
        assert warming.result(timeout=10)["compiled"] == 2
    assert compile_counts == {2: 1, 16: 1}


def test_essential_dummy_dispatch_warms_helpers_and_leaves_reserved_state_unchanged(tiny_engine, monkeypatch):
    engine = tiny_engine
    helpers = []
    monkeypatch.setattr(engine, "_warmup_slot_page_helpers", helpers.append)
    monkeypatch.setenv("TORAD_TPU_WARMUP_WORKERS", "2")
    summary = engine.warmup_shapes(
        tier="essential", max_compile_workers=1, prefill_chunks=(16, 512), decode_batches=(1, 2),
    )
    assert helpers == [True]
    assert summary["ran_slot_page_helpers"]
    assert summary["workers"] == 1
    assert summary["compiled"] == 4  # two 512-token fallback prefill modes, one commit, and B=1 full_vocab decode
    assert tuple(int(arr[0]) for arr in (engine.gkv, engine.slots, engine.dkv)) == (0, 0, 0)


def test_adaptive_verify_defaults_off_even_on_large_batches(tiny_engine, monkeypatch):
    engine = tiny_engine
    seen_adaptive: list[tuple[int, bool]] = []
    orig = engine._decode_program

    def spy_decode_program(**kwargs):
        if not kwargs.get("plain"):
            seen_adaptive.append((int(kwargs["batch"]), bool(kwargs["adaptive"])))
        return orig(**kwargs)

    monkeypatch.setattr(engine, "_decode_program", spy_decode_program)
    engine.enable_adaptive_verify = None
    engine.warmup_shapes(
        tier="all",
        run_dummy_exec=False,
        prefill_chunks=(),
        decode_batches=(4, 8),
        include_shared_prefix=False,
        include_batched_prefill=False,
        include_top_p=False,
        include_greedy=False,
        max_compile_workers=1,
    )
    assert set(seen_adaptive) == {(4, False), (8, False)}

    seen_adaptive.clear()
    engine.enable_adaptive_verify = True
    engine.warmup_shapes(
        tier="all",
        run_dummy_exec=False,
        prefill_chunks=(),
        decode_batches=(8,),
        include_shared_prefix=False,
        include_batched_prefill=False,
        include_top_p=False,
        include_greedy=False,
        max_compile_workers=1,
    )
    assert seen_adaptive == [(8, True)]
