from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from models.inkling2_small.serving import live_slo_autotune_loop as autotune
from models.inkling2_small.serving.adaptive_kv_controller import LayerAdaptiveQuestControllerV3
from models.inkling2_small.serving.dspark_calibration_monitor import DSparkNetSpeedupGuardV3
from models.inkling2_small.serving.memory_pressure_governor import (
    MemoryTelemetrySample,
    UnifiedMemoryPressureGovernorV3,
)
from models.inkling2_small.serving.slo_telemetry import DynamicInterleavePacerV3

ClosedLoopServingGovernorV3 = autotune.ClosedLoopServingGovernorV3
ControlTickInputsV3 = autotune.ControlTickInputsV3


def memory(hbm_used, host_kv_used=0):
    return MemoryTelemetrySample(hbm_used, 1000, host_kv_used, 1000, 0, 1000)


def test_critical_pressure_cancels_prefill_burst_and_requests_reclaim():
    pacer = DynamicInterleavePacerV3(
        base_prefill_budget=512, min_prefill_budget=128, max_prefill_budget=2048
    )
    governor = ClosedLoopServingGovernorV3(pacer=pacer)
    tick = ControlTickInputsV3(1, 4, 20.0, max_seq_len=65536)
    steady_memory = governor.step(tick)
    assert steady_memory.prefill_token_budget == 2048

    plan = governor.step(replace(tick, memory_sample=memory(970, 900)))
    assert plan.regime == "memory_emergency"
    assert plan.max_batch_size_cap == 2
    assert plan.prefill_token_budget == 128
    assert plan.decode_steps_per_prefill >= pacer.base_decode_steps_per_prefill
    assert not plan.allow_background_replay
    assert not plan.allow_idle_kv_defrag
    assert plan.reject_new_background_qos
    assert plan.proactive_hbm_evict_pages == 320
    assert plan.proactive_host_demote_bytes == 250
    assert len(plan.quest_layer_budgets) == 8
    assert all(
        2 <= new < old
        for new, old in zip(plan.quest_layer_budgets, steady_memory.quest_layer_budgets)
    )
    assert "capped_prefill_budget_under_memory_pressure" in plan.overrides_applied
    assert "scaled_quest_top_k_under_pressure" in plan.overrides_applied


def test_high_pressure_preserves_stricter_itl_protection_and_never_bursts():
    governor = ClosedLoopServingGovernorV3()
    tick = ControlTickInputsV3(2, 4, 50.0, memory_sample=memory(900))
    backlog = governor.step(tick)
    slow = governor.step(replace(tick, recent_max_itl_ms=245.0))
    assert backlog.regime == slow.regime == "memory_constrained"
    assert backlog.max_batch_size_cap == slow.max_batch_size_cap == 8
    assert backlog.prefill_token_budget == 1024
    assert slow.prefill_token_budget == 512
    assert slow.decode_steps_per_prefill > backlog.decode_steps_per_prefill
    assert backlog.reject_new_background_qos
    assert not backlog.allow_background_replay


def test_itl_protection_wins_over_backlog_using_the_governors_slo():
    # The injected pacer on its own would see headroom and try to catch up.
    pacer = DynamicInterleavePacerV3(max_itl_slo_ms=1000)
    governor = ClosedLoopServingGovernorV3(pacer=pacer, itl_slo_ms=100)
    queue = ControlTickInputsV3(3, 3, 40.0)

    catchup = governor.step(queue)
    assert catchup.regime == "prefill_catchup"
    assert catchup.prefill_token_budget == 3072
    protective = governor.step(replace(queue, recent_max_itl_ms=80.1))
    assert protective.regime == "itl_protective"
    assert protective.prefill_token_budget == 512
    assert protective.decode_steps_per_prefill == 4
    assert not protective.allow_background_replay
    assert not protective.allow_idle_kv_defrag
    assert "disabled_background_replay_busy" in protective.overrides_applied


@pytest.mark.parametrize(
    "decodes,prefills,used,expected_regime,replay,defrag",
    [
        (0, 0, 0, "idle_maintenance", True, True),
        (0, 0, 750, "idle_maintenance", False, True),
        (0, 0, 900, "memory_constrained", False, False),
        (0, 0, 950, "memory_emergency", False, False),
        (1, 0, 0, "steady", False, False),
        (0, 1, 0, "prefill_catchup", False, False),
        (1, 1, 750, "steady", False, False),
    ],
)
def test_only_idle_ticks_can_enable_maintenance(decodes, prefills, used, expected_regime, replay, defrag):
    governor = ClosedLoopServingGovernorV3()
    plan = governor.step(ControlTickInputsV3(decodes, prefills, 20.0, memory_sample=memory(used)))
    assert plan.regime == expected_regime
    assert plan.allow_background_replay is replay
    assert plan.allow_idle_kv_defrag is defrag


def test_missing_memory_sample_is_normal_without_resetting_hysteresis():
    governor = ClosedLoopServingGovernorV3(base_max_batch_size=1)
    idle = ControlTickInputsV3(0, 0, 0.0)
    assert governor.step(replace(idle, memory_sample=memory(950))).regime == "memory_emergency"
    normal = governor.step(idle)
    assert normal.regime == "idle_maintenance"
    assert normal.max_batch_size_cap == 1
    assert normal.allow_background_replay and normal.allow_idle_kv_defrag
    assert governor.step(replace(idle, memory_sample=memory(910))).regime == "memory_emergency"


def test_dense_quest_budgets_respect_the_actual_page_inventory():
    governor = ClosedLoopServingGovernorV3()
    tick = ControlTickInputsV3(1, 0, 0)
    assert governor.step(tick).quest_layer_budgets is None
    dense = governor.step(replace(tick, max_seq_len=2049))
    assert dense.quest_layer_budgets == (3,) * 8
    critical = governor.step(replace(tick, max_seq_len=17, memory_sample=memory(950)))
    assert critical.quest_layer_budgets == (1,) * 8

    configured = ClosedLoopServingGovernorV3(
        quest_controller=LayerAdaptiveQuestControllerV3(base_top_k_pages=12, page_size=256)
    )
    assert configured.step(tick).quest_layer_budgets == (12,) * 8
    assert configured.step(replace(tick, max_seq_len=257)).quest_layer_budgets == (2,) * 8


def test_injected_memory_policy_controls_quest_scale_and_high_qos_rejection():
    class MemoryPolicy(UnifiedMemoryPressureGovernorV3):
        def evaluate(self, sample):
            return SimpleNamespace(
                **asdict(super().evaluate(sample)),
                quest_top_k_scale=0.3,
                reject_background_tier=False,
            )

    governor = ClosedLoopServingGovernorV3(memory_governor=MemoryPolicy())
    tick = ControlTickInputsV3(3, 3, 100.0, max_seq_len=65536)
    normal = governor.step(tick)
    high = governor.step(replace(tick, memory_sample=memory(900)))
    critical = governor.step(replace(tick, memory_sample=memory(970)))
    assert high.quest_layer_budgets == tuple(max(2, int(0.3 * k)) for k in normal.quest_layer_budgets)
    assert not high.reject_new_background_qos
    assert critical.reject_new_background_qos
    assert high.max_batch_size_cap == 16


def test_dspark_uses_the_guard_decision_hints_and_periodic_reprobe():
    guard = DSparkNetSpeedupGuardV3(min_steps_before_bypass=1, probe_interval_steps=2)
    guard.observe_dspark_step(("slow",), (1,))
    governor = ClosedLoopServingGovernorV3(dspark_guard=guard)
    idle = governor.step(ControlTickInputsV3(0, 0, 0))
    assert (idle.use_dspark, idle.dspark_reason) == (True, "idle_or_unspecified")
    tick = ControlTickInputsV3(1, 0, 0, session_ids=("slow",))
    bypass = governor.step(tick)
    assert (bypass.use_dspark, bypass.dspark_reason) == (False, "below_breakeven_fallback")
    hinted = governor.step(replace(tick, has_grammar_or_pld_hint=(True,)))
    assert (hinted.use_dspark, hinted.dspark_reason) == (True, "grammar_or_pld_hint")
    probe = governor.step(tick)
    assert (probe.use_dspark, probe.dspark_reason) == (True, "periodic_reprobe")


def test_concurrent_ticks_record_each_regime_and_every_reported_override():
    governor = ClosedLoopServingGovernorV3()
    inputs = [ControlTickInputsV3(i % 2, 0, 50.0) for i in range(40)]
    with ThreadPoolExecutor(max_workers=8) as workers:
        plans = list(workers.map(governor.step, inputs))

    stats = governor.stats()
    assert stats["ticks_total"] == 40
    assert stats["regime_counts"]["idle_maintenance"] == stats["regime_counts"]["steady"] == 20
    assert sum(stats["regime_counts"].values()) == 40
    assert stats["conflict_overrides_total"] == sum(len(plan.overrides_applied) for plan in plans)
    stats["regime_counts"].clear()
    assert governor.stats()["regime_counts"]["idle_maintenance"] == 20


def test_cython_translates_arbiter_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(autotune.__file__).name
    shutil.copyfile(autotune.__file__, source)
    cythonize(
        [Extension("_live_slo_autotune_loop_test", [str(source)])],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    with source.with_suffix(".c").open() as translated:
        assert f"Generated by Cython {cython.__version__}" in translated.readline()
