"""Arbitrate live serving controls in memory, latency, backlog, and idle order."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from threading import Lock
from typing import Any

from models.inkling2_small.serving.adaptive_kv_controller import LayerAdaptiveQuestControllerV3
from models.inkling2_small.serving.dspark_calibration_monitor import DSparkNetSpeedupGuardV3
from models.inkling2_small.serving.memory_pressure_governor import (
    MemoryTelemetrySample,
    UnifiedMemoryPressureGovernorV3,
)
from models.inkling2_small.serving.slo_telemetry import DynamicInterleavePacerV3


_REGIMES = (
    "memory_emergency",
    "memory_constrained",
    "itl_protective",
    "prefill_catchup",
    "idle_maintenance",
    "steady",
)
# The base memory governor reports pressure, but does not set a Quest policy.
_QUEST_PRESSURE_SCALES = {"high": 0.75, "critical": 0.50}


@dataclass(frozen=True)
class ControlTickInputsV3:
    active_decode_count: int
    pending_prefill_count: int
    recent_max_itl_ms: float
    max_seq_len: int = 0
    memory_sample: MemoryTelemetrySample | None = None
    session_ids: tuple[str, ...] = ()
    has_grammar_or_pld_hint: tuple[bool, ...] | None = None


@dataclass(frozen=True)
class UnifiedControlPlanV3:
    regime: str
    max_batch_size_cap: int
    decode_steps_per_prefill: int
    prefill_token_budget: int
    use_dspark: bool
    dspark_reason: str
    quest_layer_budgets: tuple[int, ...] | None
    allow_background_replay: bool
    allow_idle_kv_defrag: bool
    reject_new_background_qos: bool
    proactive_hbm_evict_pages: int
    proactive_host_demote_bytes: int
    overrides_applied: tuple[str, ...]


class ClosedLoopServingGovernorV3:
    """Produce one plan per tick; the scheduler owns applying it."""

    def __init__(
        self,
        *,
        pacer: DynamicInterleavePacerV3 | None = None,
        quest_controller: LayerAdaptiveQuestControllerV3 | None = None,
        memory_governor: UnifiedMemoryPressureGovernorV3 | None = None,
        dspark_guard: DSparkNetSpeedupGuardV3 | None = None,
        base_max_batch_size: int = 16,
        itl_slo_ms: float = 250.0,
    ) -> None:
        if base_max_batch_size < 1 or not isfinite(itl_slo_ms) or itl_slo_ms <= 0:
            raise ValueError("batch cap and a finite ITL SLO must be positive")
        self._base_max_batch_size = base_max_batch_size
        self._itl_slo_ms = itl_slo_ms
        self._pacer = (
            pacer if pacer is not None else DynamicInterleavePacerV3(max_itl_slo_ms=itl_slo_ms)
        )
        self._quest = (
            quest_controller if quest_controller is not None
            else LayerAdaptiveQuestControllerV3(itl_slo_ms=itl_slo_ms)
        )
        self._quest_without_inventory = quest_controller is not None
        self._memory = (
            memory_governor if memory_governor is not None
            else UnifiedMemoryPressureGovernorV3(
                base_max_batch_size=base_max_batch_size,
                min_batch_size=min(2, base_max_batch_size),
            )
        )
        self._dspark = dspark_guard if dspark_guard is not None else DSparkNetSpeedupGuardV3()
        self._lock = Lock()
        self._regime_counts = dict.fromkeys(_REGIMES, 0)
        self._conflict_overrides_total = 0

    def step(self, inputs: ControlTickInputsV3) -> UnifiedControlPlanV3:
        """Evaluate sub-controllers and resolve their directives as one ordered tick."""
        with self._lock:
            plan = self._plan(inputs)
            self._regime_counts[plan.regime] += 1
            self._conflict_overrides_total += len(plan.overrides_applied)
            return plan

    def _plan(self, inputs: ControlTickInputsV3) -> UnifiedControlPlanV3:
        sample = inputs.memory_sample
        memory = self._memory.evaluate(sample) if sample is not None else None
        state = memory.state if memory is not None else "normal"
        constrained = state in _QUEST_PRESSURE_SCALES
        active = inputs.active_decode_count
        pending = inputs.pending_prefill_count
        idle = active == 0 and pending == 0
        itl = inputs.recent_max_itl_ms
        itl_breach = active > 0 and itl > 0.8 * self._itl_slo_ms

        if state == "critical":
            regime = "memory_emergency"
        elif state == "high":
            regime = "memory_constrained"
        elif itl_breach:
            regime = "itl_protective"
        elif pending > 0 and (active == 0 or pending >= 2):
            regime = "prefill_catchup"
        elif idle:
            regime = "idle_maintenance"
        else:
            regime = "steady"

        pacer = self._pacer
        steps, budget = pacer.recommend(
            max_itl_p95_ms=itl,
            ttft_p95_ms=0.0,  # Not part of this tick's telemetry.
            active_decodes=active,
            prefilling_count=pending,
        )
        overrides = []
        if constrained:
            limit = pacer.min_prefill_budget if state == "critical" else pacer.base_prefill_budget
            if budget > limit:
                budget = limit
                overrides.append("capped_prefill_budget_under_memory_pressure")
            if active > 0 and steps < pacer.base_decode_steps_per_prefill:
                steps = pacer.base_decode_steps_per_prefill
                overrides.append("slowed_prefill_cadence_under_memory_pressure")
        if itl_breach:
            # An injected pacer can be configured with a looser SLO. Its advice
            # cannot widen a stronger memory cap or undershoot decode priority.
            limit = max(pacer.min_prefill_budget, pacer.base_prefill_budget // 2)
            min_steps = pacer.base_decode_steps_per_prefill * 2
            if budget > limit or steps < min_steps:
                budget = min(budget, limit)
                steps = max(steps, min_steps)
                overrides.append("protected_itl_over_prefill_backlog")

        replay = idle and state == "normal"
        defrag = idle and state in ("normal", "elevated")
        if state != "normal":
            overrides.append("disabled_background_replay_under_memory_pressure")
        elif not idle:
            overrides.append("disabled_background_replay_busy")
        if constrained:
            overrides.append("disabled_idle_kv_defrag_under_memory_pressure")
        elif not idle:
            overrides.append("disabled_idle_kv_defrag_busy")

        quest = self._quest_budgets(inputs)
        if constrained and quest is not None:
            scale = getattr(memory, "quest_top_k_scale", _QUEST_PRESSURE_SCALES[state])
            total_pages = (inputs.max_seq_len + self._quest.page_size - 1) // self._quest.page_size
            scaled = tuple(max(2, int(k * scale)) for k in quest)
            if total_pages > 0:
                scaled = tuple(min(k, total_pages) for k in scaled)
            if scaled != quest:
                overrides.append("scaled_quest_top_k_under_pressure")
            quest = scaled

        if inputs.session_ids:
            routing = self._dspark.decide_batch_mode(
                inputs.session_ids, has_grammar_or_pld_hint=inputs.has_grammar_or_pld_hint
            )
            use_dspark, dspark_reason = routing.use_dspark, routing.reason
        else:
            use_dspark, dspark_reason = True, "idle_or_unspecified"

        # Current directives express background admission pressure as task
        # shedding; a governor with a separate QoS policy can set it explicitly.
        reject_background = state == "critical" or (
            state == "high" and getattr(
                memory, "reject_background_tier", getattr(memory, "shed_background_tasks", False)
            )
        )
        batch_cap = self._base_max_batch_size
        if memory is not None:
            batch_cap = min(batch_cap, memory.effective_max_batch_size)
        return UnifiedControlPlanV3(
            regime=regime,
            max_batch_size_cap=batch_cap,
            decode_steps_per_prefill=steps,
            prefill_token_budget=budget,
            use_dspark=use_dspark,
            dspark_reason=dspark_reason,
            quest_layer_budgets=quest,
            allow_background_replay=replay,
            allow_idle_kv_defrag=defrag,
            reject_new_background_qos=reject_background,
            proactive_hbm_evict_pages=memory.proactive_hbm_evict_pages if memory is not None else 0,
            proactive_host_demote_bytes=memory.proactive_host_demote_bytes if memory is not None else 0,
            overrides_applied=tuple(overrides),
        )

    def _quest_budgets(self, inputs: ControlTickInputsV3) -> tuple[int, ...] | None:
        length = inputs.max_seq_len
        if length <= 0 and not self._quest_without_inventory:
            return None
        sample = inputs.memory_sample
        hbm_free = 0.5
        if sample is not None and sample.hbm_total_pages > 0:
            hbm_free = max(0.0, min(1.0, 1.0 - sample.hbm_used_pages / sample.hbm_total_pages))
        quest = self._quest
        schedule = quest.recommend_schedule(
            max_seq_len=length,
            active_batch_size=inputs.active_decode_count,
            p95_itl_ms=inputs.recent_max_itl_ms,
            hbm_free_ratio=hbm_free,
        )
        total_pages = (length + quest.page_size - 1) // quest.page_size
        # The controller represents dense layers by None. In a numeric plan,
        # dense means all available pages, or the configured base if unknown.
        dense_k = total_pages if total_pages > 0 else quest.base_top_k_pages
        return tuple(dense_k if k is None else k for k in schedule.per_layer_top_k_pages)

    def stats(self) -> dict[str, Any]:
        """Snapshot tick and override counters without exposing mutable state."""
        with self._lock:
            return {
                "ticks_total": sum(self._regime_counts.values()),
                "regime_counts": self._regime_counts.copy(),
                "conflict_overrides_total": self._conflict_overrides_total,
            }
