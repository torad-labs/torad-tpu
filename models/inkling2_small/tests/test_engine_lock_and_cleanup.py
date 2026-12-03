"""Lock-held critical sections, exec-lock telemetry, and per-session cleanup tests.

Covers the Seat-3 changes:
- `_hold_exec_lock` measures hold time, logs `[torad-tpu-lock]` past 250 ms and exposes
  `exec_lock_stats()` (`lock_holds_over_250ms`, `max_lock_hold_ms`, `last_slow_lock_phase`).
- Waits on async parker/snapshotter run OUTSIDE `_exec_lock` (`_exec_lock_released`).
- `MultiSourceDraftArbitratorV3` keeps per-session state bounded by an LRU `max_sessions`
  cap and drops it on `clear_session`.
- Router kernels require explicit keyword-only `route_scale` (no default; callers pass `ROUTE_SCALE` = 8.0).
"""

from __future__ import annotations

from threading import Event, Thread
import time

import pytest

from models.inkling2_small.kernels import inplace_kv_router as router_mod
from models.inkling2_small.serving import engine as engine_mod
from models.inkling2_small.serving import multi_source_draft_arbitrator as arb_mod
from models.inkling2_small.serving.scan_pipeline import AsyncBoundarySnapshotter
from models.inkling2_small.spec import ROUTE_SCALE


def _bare_engine():
    eng = engine_mod.LiveTPUv3Engine.__new__(engine_mod.LiveTPUv3Engine)
    eng._exec_lock = engine_mod.RLock()
    eng.exec_lock_holds_over_250ms = 0
    eng.exec_lock_max_hold_ms = 0.0
    eng.exec_lock_last_slow_phase = ""
    eng._exec_lock_over_by_phase = {}
    return eng


def test_hold_exec_lock_fast_hold_records_nothing(capsys):
    eng = _bare_engine()
    with eng._hold_exec_lock("decode"):
        pass
    assert eng.exec_lock_holds_over_250ms == 0
    assert eng.exec_lock_last_slow_phase == ""
    stats = eng.exec_lock_stats()
    assert stats["lock_holds_over_250ms"] == 0
    assert stats["last_slow_lock_phase"] == ""
    assert "[torad-tpu-lock]" not in capsys.readouterr().err


def test_hold_exec_lock_slow_hold_logs_and_counts(capsys):
    eng = _bare_engine()
    clock = iter([1000.0, 1000.3])  # 300 ms hold

    real_time = engine_mod.time
    engine_mod.time = type("T", (), {"perf_counter": lambda: next(clock)})  # type: ignore[assignment]
    try:
        with eng._hold_exec_lock("prefill"):
            pass
    finally:
        engine_mod.time = time
    assert eng.exec_lock_holds_over_250ms == 1
    assert eng.exec_lock_last_slow_phase == "prefill"
    assert eng.exec_lock_max_hold_ms == pytest.approx(300.0, abs=1.0)
    err = capsys.readouterr().err
    assert "[torad-tpu-lock] phase=prefill" in err
    assert "held_ms=" in err
    stats = eng.exec_lock_stats()
    assert stats["lock_holds_over_250ms"] == 1
    assert stats["lock_holds_over_250ms_by_phase"]["prefill"] == 1


def test_exec_lock_released_lets_waiter_in():
    eng = _bare_engine()
    entered = Event()

    def waiter():
        with eng._exec_lock:
            entered.set()

    with eng._hold_exec_lock("outer"):
        with eng._exec_lock_released():
            t = Thread(target=waiter)
            t.start()
            assert entered.wait(timeout=1.0)
            t.join()
    # Lock is usable again after the released section.
    with eng._exec_lock:
        pass


def test_wait_for_hashes_default_timeout_is_bounded():
    import inspect

    sig = inspect.signature(AsyncBoundarySnapshotter.wait_for_hashes)
    assert sig.parameters["timeout"].default == pytest.approx(0.25)


def test_route_scale_defaults_match_spec():
    import inspect

    import jax.numpy as jnp

    assert ROUTE_SCALE == 8.0
    checked = set()
    for name in dir(router_mod):
        obj = getattr(router_mod, name)
        fn = obj.__func__ if isinstance(obj, (staticmethod, classmethod)) else obj
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            continue
        param = sig.parameters.get("route_scale")
        if param is not None:
            checked.add(name)
            assert param.default is inspect.Parameter.empty, f"{name} route_scale must have no default"
            assert param.kind is inspect.Parameter.KEYWORD_ONLY, f"{name} route_scale must be keyword-only"

    expected_entrypoints = {
        "router_sigmoid_topk_jax_v3",
        "router_sigmoid_topk_pallas_v3",
        "router_sigmoid_topk_sortfree_jax_v3",
        "router_sigmoid_topk_v3",
        "router_matmul_sigmoid_topk_pallas_v3",
    }
    assert expected_entrypoints.issubset(checked)

    r_logits = jnp.zeros((2, 16), dtype=jnp.float32)
    r_bias = jnp.zeros((16,), dtype=jnp.float32)
    for fn_name in (
        "router_sigmoid_topk_jax_v3",
        "router_sigmoid_topk_pallas_v3",
        "router_sigmoid_topk_sortfree_jax_v3",
        "router_sigmoid_topk_v3",
    ):
        with pytest.raises(TypeError, match="route_scale"):
            getattr(router_mod, fn_name)(r_logits, r_bias)
    with pytest.raises(TypeError, match="route_scale"):
        router_mod.router_matmul_sigmoid_topk_pallas_v3(
            jnp.zeros((2, 16), dtype=jnp.bfloat16),
            jnp.zeros((16, 16), dtype=jnp.bfloat16),
            r_bias,
        )


def test_arbitrator_session_lrb_cap_and_clear():
    arb = arb_mod.MultiSourceDraftArbitratorV3(max_sessions=3)
    for idx in range(5):
        arb.record_outcome("local_pld", proposed_count=4, accepted_count=2, session_id=f"s{idx}")
    snap = arb.stats()
    assert snap["sessions_tracked"] == 3
    # Oldest sessions evicted (LRU); newest three remain.
    assert "s0" not in arb._sessions and "s1" not in arb._sessions
    assert set(arb._sessions) == {"s2", "s3", "s4"}
    arb.clear_session("s4")
    assert "s4" not in arb._sessions
    assert arb.stats()["sessions_capacity"] == 3
    # Clearing an unknown session is a no-op.
    arb.clear_session("s-does-not-exist")


def test_arbitrator_rejects_nonpositive_max_sessions():
    with pytest.raises(ValueError):
        arb_mod.MultiSourceDraftArbitratorV3(max_sessions=0)
