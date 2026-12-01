from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
import subprocess
import sys

import pytest

from models.inkling2_small.serving import multi_turn_session_affinity_predictor as affinity


class Clock:
    now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def _pages(count):
    return tuple(bytes([i]) for i in range(count))


def _observe(predictor, clock, pause, *, tenant="team", tools=("Bash",)):
    predictor.record_turn_completed("training", tenant_id=tenant, assistant_tool_names=tools)
    clock.advance(pause)
    assert predictor.record_next_turn_arrived("training") == pytest.approx(pause)
    assert predictor.record_next_turn_arrived("training") is None


@pytest.mark.parametrize(("tools", "reason", "expected"), [
    (["Read", "Grep", "Glob"], "tool_calls", "fast_tool"),
    (["BASH"], "stop", "shell_exec"),
    (["mcp__terminal__run_in_terminal"], "tool_use", "shell_exec"),
    (["shell_exec"], "tool_calls", "shell_exec"),
    (["Subagent", "Bash"], "tool_calls", "subagent_wait"),
    (["Agent"], "tool_use", "subagent_wait"),
    (["thread_wait"], "tool_use", "subagent_wait"),
    (["truncate_text"], "tool_use", "fast_tool"),
    ([], "tool_use", "fast_tool"),
    ([], "stop", "human_idle"),
])
def test_pause_category_from_finish_signal_and_slowest_tool(tools, reason, expected):
    assert affinity.classify_turn_pause_category(tools, finish_reason=reason) == expected


def test_cold_start_priors_return_immutable_watch_entries():
    clock = Clock()
    predictor = affinity.AgentThinkTimePredictorV3(clock=clock)
    for tools, median in [(["Read"], 0.25), (["Bash"], 12), (["Wait"], 35), ([], 120)]:
        hashes = list(_pages(2))
        entry = predictor.record_turn_completed("s", assistant_tool_names=tools, page_hashes=hashes)
        hashes.clear()
        assert entry.parked_at == 100
        assert 0 <= entry.predicted_return_p25_s <= entry.predicted_return_p50_s == median
        assert entry.page_hashes == _pages(2)
        with pytest.raises(FrozenInstanceError):
            entry.priority_score = 0


def test_online_learning_is_local_bounded_and_has_global_category_fallback():
    clock = Clock()
    predictor = affinity.AgentThinkTimePredictorV3(clock=clock, max_history_per_bucket=3)
    _observe(predictor, clock, 1.0, tenant="team")
    first = predictor.record_turn_completed("fresh", tenant_id="team", assistant_tool_names=["Bash"])
    assert 1.0 < first.predicted_return_p50_s < 12.0

    for elapsed in [2, 3, 20, 30, 50]:
        _observe(predictor, clock, elapsed, tenant="team")
    trained = predictor.record_turn_completed("trained", tenant_id="team", assistant_tool_names=["Bash"])
    fallback = predictor.record_turn_completed("cold", tenant_id="other", assistant_tool_names=["Bash"])
    human = predictor.record_turn_completed("human", tenant_id="other")

    assert trained.predicted_return_p25_s == 25
    assert trained.predicted_return_p50_s == 30
    assert fallback.predicted_return_p50_s == trained.predicted_return_p50_s
    assert human.predicted_return_p50_s == 120
    assert predictor.stats()["global_quantiles"]["shell_exec"] == {
        "samples": 3, "p25": 25, "p50": 30, "p90": 46,
    }

    for _ in range(3):
        _observe(predictor, clock, 6, tenant="other")
    retrained = predictor.record_turn_completed("trained", tenant_id="team", assistant_tool_names=["Bash"])
    assert retrained.predicted_return_p50_s == 30


def test_promotion_waits_until_p25_minus_lead_and_never_emits_twice():
    clock = Clock()
    predictor = affinity.AgentThinkTimePredictorV3(clock=clock, max_history_per_bucket=1, lead_time_s=1.5)
    _observe(predictor, clock, 20)
    predictor.record_turn_completed("build", tenant_id="team", assistant_tool_names=["Bash"],
                                    page_hashes=_pages(3))

    clock.advance(18.25)
    assert predictor.recommend_jit_promotions(free_hbm_pages=100) == ()
    clock.advance(0.25)
    decisions = predictor.recommend_jit_promotions(free_hbm_pages=35)
    assert len(decisions) == 1
    assert decisions[0].session_key == "build"
    assert decisions[0].tenant_id == "team"
    assert decisions[0].pause_category == "shell_exec"
    assert decisions[0].page_hashes == _pages(3)
    assert decisions[0].seconds_until_predicted_p50 == pytest.approx(1.5)
    assert 0 < decisions[0].confidence <= 1
    assert predictor.recommend_jit_promotions(free_hbm_pages=100) == ()

    clock.advance(1.5)
    assert predictor.record_next_turn_arrived("build") == 20
    assert predictor.stats()["prediction_hits"] == 1


def test_promotion_expires_after_p90_plus_lead():
    clock = Clock()
    predictor = affinity.AgentThinkTimePredictorV3(clock=clock, max_history_per_bucket=3, lead_time_s=0.5)
    for elapsed in [6, 10, 20]:
        _observe(predictor, clock, elapsed)
    for key in ("a", "b"):
        predictor.record_turn_completed(key, tenant_id="team", assistant_tool_names=["Bash"],
                                        page_hashes=_pages(1))
    clock.advance(18.5)  # p90=18; the endpoint is inclusive.
    [decision] = predictor.recommend_jit_promotions(free_hbm_pages=33)
    assert decision.session_key == "a"
    assert decision.seconds_until_predicted_p50 == pytest.approx(-8.5)
    clock.advance(0.01)
    assert predictor.recommend_jit_promotions(free_hbm_pages=100) == ()
    assert predictor.record_next_turn_arrived("b") == pytest.approx(18.51)


def test_ranked_selection_respects_capacity_and_skips_oversized_or_empty_watches():
    clock = Clock()
    predictor = affinity.AgentThinkTimePredictorV3(clock=clock, lead_time_s=10)
    predictor.record_turn_completed("too-big", assistant_tool_names=["Read"], page_hashes=_pages(8))
    predictor.record_turn_completed("no-pages", assistant_tool_names=["Read"])
    predictor.record_turn_completed("fast", assistant_tool_names=["Read"], page_hashes=_pages(2))
    predictor.record_turn_completed("shell", assistant_tool_names=["Bash"], page_hashes=_pages(3))
    predictor.record_turn_completed("subagent", assistant_tool_names=["Wait"], page_hashes=_pages(1))
    clock.advance(5)

    assert predictor.recommend_jit_promotions(free_hbm_pages=32) == ()
    selected = predictor.recommend_jit_promotions(free_hbm_pages=37, max_sessions=2)
    assert [item.session_key for item in selected] == ["fast", "shell"]
    assert sum(len(item.page_hashes) for item in selected) == 5


def test_confidence_breaks_equal_median_ties_and_max_sessions_limits_output():
    clock = Clock()
    predictor = affinity.AgentThinkTimePredictorV3(clock=clock, max_history_per_bucket=3)
    for duration in [2, 10, 40]:
        _observe(predictor, clock, duration, tenant="variable")
    for _ in range(3):
        _observe(predictor, clock, 10, tenant="steady")
    # The less certain session is inserted first; insertion order cannot outrank confidence.
    for key in ("variable", "steady"):
        predictor.record_turn_completed(key, tenant_id=key, assistant_tool_names=["Bash"],
                                        page_hashes=_pages(1))
    clock.advance(10)
    [first] = predictor.recommend_jit_promotions(free_hbm_pages=40, max_sessions=1)
    [second] = predictor.recommend_jit_promotions(free_hbm_pages=40, max_sessions=1)
    assert (first.session_key, second.session_key) == ("steady", "variable")
    assert first.confidence > second.confidence


def test_promoted_prediction_accuracy_distinguishes_early_and_late_forecasts():
    clock = Clock()
    predictor = affinity.AgentThinkTimePredictorV3(clock=clock, max_history_per_bucket=1)
    _observe(predictor, clock, 20)
    for session, elapsed in [("before-p25", 19), ("after-p90", 30)]:
        predictor.record_turn_completed(session, tenant_id="team", assistant_tool_names=["Bash"],
                                        page_hashes=_pages(1))
        clock.advance(18.5)
        assert predictor.recommend_jit_promotions(free_hbm_pages=33)[0].session_key == session
        clock.advance(elapsed - 18.5)
        assert predictor.record_next_turn_arrived(session) == elapsed

    stats = predictor.stats()
    assert stats["prediction_hits"] == 0
    assert stats["prediction_late"] == 1  # predicted return was later than actual
    assert stats["prediction_early"] == 1  # predicted return was earlier than actual


def test_watch_capacity_evicts_oldest_and_reparking_replaces_previous_turn():
    clock = Clock()
    predictor = affinity.AgentThinkTimePredictorV3(clock=clock, max_watched_sessions=2)
    predictor.record_turn_completed("repark", page_hashes=_pages(5))
    predictor.record_turn_completed("old")
    clock.advance(1)
    predictor.record_turn_completed("repark", assistant_tool_names=["Glob"], page_hashes=_pages(1))
    predictor.record_turn_completed("new")
    assert predictor.stats()["watched_sessions"] == 2
    assert predictor.record_next_turn_arrived("old") is None
    assert predictor.recommend_jit_promotions(free_hbm_pages=33)[0].page_hashes == _pages(1)
    clock.advance(0.25)
    assert predictor.record_next_turn_arrived("repark") == 0.25


def test_simultaneous_schedulers_never_receive_the_same_watch():
    clock = Clock()
    predictor = affinity.AgentThinkTimePredictorV3(clock=clock)
    for i in range(32):
        predictor.record_turn_completed(str(i), assistant_tool_names=["Read"], page_hashes=_pages(1))

    def recommend(_):
        return predictor.recommend_jit_promotions(free_hbm_pages=33, max_sessions=1)

    with ThreadPoolExecutor(max_workers=8) as pool:
        returned = [item.session_key for batch in pool.map(recommend, range(64)) for item in batch]
    assert len(returned) == len(set(returned)) == 32
    assert predictor.stats()["promotions_recommended"] == 32


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "multi_turn_session_affinity_predictor.c"
    completed = subprocess.run(
        [sys.executable, "-m", "cython", "-3",
         "-X", "annotation_typing=False,binding=True,embedsignature=False",
         "-o", str(output), str(Path(affinity.__file__))],
        capture_output=True, text=True,
    )
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
