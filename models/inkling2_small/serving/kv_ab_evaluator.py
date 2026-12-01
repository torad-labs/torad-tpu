"""KV mode A/B evaluator for the Inkling-2 v3 serving stack.

Compares the global-KV storage modes (`int8`, `int4`, `hybrid_int4`) together
with optional Quest sparse Far-KV selection (`quest_top_k_pages`) across three
axes before flipping the production default:

1. Deterministic needle-retrieval passkey prompts across the sink / far / near
   KV zones (`build_multi_zone_passkey_prompts`).
2. HBM page capacity math on v5p-8 (95.73 GiB/chip) via `compute_v3_hbm_kv_budget`
   (`compare_v5p_hbm_kv_modes`).
3. An end-to-end A/B matrix on synthetic or real weights
   (`run_kv_mode_ab_matrix`) that records first-token agreement, greedy
   trajectory agreement, plain vs DSpark parity, TTFT/decode throughput, and
   feeds `evaluate_kv_promotion_gate` / `format_kv_ab_report_markdown`.

The golden reference is always the `("int8", quest=None)` cell.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
from models.inkling2_small.serving.scheduler import compute_v3_hbm_kv_budget

KV_MODES = ("int8", "int4", "hybrid_int4")
DEFAULT_GOLDEN: tuple[str, Optional[int]] = ("int8", None)

# Reserved synthetic token ids for the passkey prompt builder. Real tokenizers
# place special tokens below these, so passkey needles are drawn far above them.
QUERY_CUE_TOKEN = 2


def _zone_bounds(context_length: int) -> dict[str, tuple[int, int]]:
    far_end = context_length - 2048 if context_length > 3072 else context_length - 1024
    return {
        "sink": (0, 512),
        "far": (1024, max(1024, far_end)),
        "near": (context_length - 512, context_length),
    }


@dataclass(frozen=True)
class PasskeyPromptCase:
    """One multi-zone passkey prompt.

    The prompt is `context_length` tokens: filler everywhere except a 3-token
    `needle` placed in one KV zone (sink/far/near) and a final query cue of the
    form `[QUERY_CUE_TOKEN, needle[0], needle[1]]` so the model must recall the
    final needle token. `answer_token` is that expected token.
    """

    index: int
    zone: str
    context_length: int
    needle: tuple[int, int, int]
    needle_position: int
    prompt: tuple[int, ...]
    cue: tuple[int, ...]
    answer_token: int


def build_multi_zone_passkey_prompts(
    vocab_size: int,
    *,
    context_lengths: Sequence[int] = (2560, 4096),
    seed: int = 42,
) -> list[PasskeyPromptCase]:
    """Build deterministic passkey prompts: one per (context_length, zone).

    Zones:
      - sink: position < 512
      - far:  1024 <= pos < context_length - 2048 (ctx > 3072) else
              1024 <= pos < context_length - 1024
      - near: pos >= context_length - 512
    """
    cases: list[PasskeyPromptCase] = []
    if vocab_size <= 8:
        raise ValueError(f"vocab_size must be > 8 to reserve special tokens, got {vocab_size}")
    lo = max(3, vocab_size // 8)
    idx = 0
    for ctx in context_lengths:
        ctx = int(ctx)
        if ctx < 1200:
            raise ValueError(f"context_length must be >= 1200 to host all 3 zones, got {ctx}")
        for zone_idx, zone in enumerate(("sink", "far", "near")):
            rng = np.random.default_rng(seed + 1009 * (ctx % 100000) + 7919 * zone_idx)
            needle = tuple(int(t) for t in rng.integers(lo, vocab_size, size=3))
            bounds = _zone_bounds(ctx)
            if zone == "sink":
                pos = min(64, bounds["sink"][1] - 4)
            elif zone == "far":
                far_lo, far_hi = bounds["far"]
                pos = far_lo + max(0, (far_hi - far_lo) // 2)
            else:  # near
                pos = ctx - 256
            cue = (QUERY_CUE_TOKEN, needle[0], needle[1])
            content_len = ctx - len(cue)
            fill = rng.integers(lo, vocab_size, size=content_len).tolist()
            fill[pos : pos + 3] = list(needle)
            prompt = tuple(int(t) for t in fill) + cue
            cases.append(
                PasskeyPromptCase(
                    index=idx,
                    zone=zone,
                    context_length=ctx,
                    needle=(needle[0], needle[1], needle[2]),
                    needle_position=pos,
                    prompt=prompt,
                    cue=cue,
                    answer_token=needle[2],
                )
            )
            idx += 1
    return cases


class _MockDevice:
    """Lightweight device whose `memory_stats()` reports a fixed HBM budget."""

    def __init__(self, bytes_limit: int, bytes_in_use: int):
        self._stats = {"bytes_limit": int(bytes_limit), "bytes_in_use": int(bytes_in_use)}

    def memory_stats(self) -> dict[str, int]:
        return dict(self._stats)


def compare_v5p_hbm_kv_modes(
    *,
    bytes_limit: int = int(95.73 * 1024**3),
    weights_bytes: int = int(54.2 * 1024**3),
    max_slots: int = 32,
    has_dspark: bool = True,
) -> dict[str, dict[str, Any]]:
    """Exact per-mode HBM accounting for v5p-8 via `compute_v3_hbm_kv_budget`.

    Returns `{mode: {recommended_pages, hot_tokens_capacity, bytes_per_page,
    capacity_gain_vs_int8, raw}}` for int8/int4/hybrid_int4 (hybrid carries the
    2048-token INT8 Near ring in its per-slot bytes).
    """
    devices = [_MockDevice(bytes_limit, weights_bytes)]
    out: dict[str, dict[str, Any]] = {}
    for mode in KV_MODES:
        budget = compute_v3_hbm_kv_budget(
            devices,
            max_slots=max_slots,
            has_dspark=has_dspark,
            kv_dtype_bytes=(1.0 if mode == "int8" else 0.5),
            include_hybrid_near_ring=(mode == "hybrid_int4"),
        )
        out[mode] = {
            "kv_dtype_bytes": 1.0 if mode == "int8" else 0.5,
            "include_hybrid_near_ring": mode == "hybrid_int4",
            "recommended_pages": int(budget["recommended_pages"]),
            "hot_tokens_capacity": int(budget["recommended_pages"]) * BLOCKSPEC_PAGE_SIZE,
            "bytes_per_page": int(budget["bytes_per_page"]),
            "slot_state_bytes": int(budget["slot_state_bytes"]),
            "dspark_state_bytes": int(budget["dspark_state_bytes"]),
            "available_kv_bytes": int(budget["available_kv_bytes"]),
            "raw": budget,
        }
    int8_pages = out["int8"]["recommended_pages"]
    for mode, entry in out.items():
        entry["capacity_gain_vs_int8"] = (
            entry["recommended_pages"] / int8_pages if int8_pages else float("inf")
        )
    return out


@dataclass
class KVModeEvalCell:
    kv_mode: str
    quest_top_k_pages: Optional[int]
    prompt_count: int
    first_token_agreement: float
    trajectory_token_agreement: float
    mean_prefix_match_len: float
    prefill_tok_s: float
    decode_tok_s: float
    dspark_parity_ok: Optional[bool]
    first_tokens: list[int] = field(default_factory=list)
    trajectories: list[list[int]] = field(default_factory=list)
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    decode_tokens: int = 0

    @property
    def key(self) -> str:
        quest = f"quest{self.quest_top_k_pages}" if self.quest_top_k_pages is not None else "noquest"
        return f"{self.kv_mode}/{quest}"


@dataclass
class KVABReportV3:
    cells: list[KVModeEvalCell]
    capacity: dict[str, dict[str, Any]]
    decode_steps: int
    max_context: int
    golden_key: tuple[str, Optional[int]] = DEFAULT_GOLDEN
    generated_by: str = "kv_ab_evaluator"

    def cell(self, kv_mode: str, quest_top_k_pages: Optional[int] = None) -> KVModeEvalCell:
        for c in self.cells:
            if c.kv_mode == kv_mode and c.quest_top_k_pages == quest_top_k_pages:
                return c
        raise KeyError(f"cell {kv_mode}/quest={quest_top_k_pages} not in report")

    def to_dict(self) -> dict[str, Any]:
        return {
            "cells": [asdict(c) for c in self.cells],
            "capacity": self.capacity,
            "decode_steps": self.decode_steps,
            "max_context": self.max_context,
            "golden_key": list(self.golden_key),
            "generated_by": self.generated_by,
        }

    def to_json(self) -> str:
        def _default(obj: Any):
            if isinstance(obj, (np.integer, np.floating)):
                return obj.item()
            raise TypeError(f"not serializable: {type(obj)!r}")

        return json.dumps(self.to_dict(), indent=2, default=_default)


@dataclass
class PromotionDecisionV3:
    passed: bool
    candidate: str
    kv_mode: str
    quest_top_k_pages: Optional[int]
    first_token_agreement: float
    trajectory_token_agreement: float
    capacity_gain: float
    checks: dict[str, bool]
    reasons: list[str]
    summary: str


def _greedy_tokens(engine: Any, session_id: str, prompt: Sequence[int], decode_steps: int) -> tuple[list[int], float]:
    """Greedy-decode `decode_steps` tokens: prefill + `decode_steps - 1` plain steps."""
    prefill_start = time.perf_counter()
    first = engine.prefill(session_id, list(prompt), temperature=0.0)
    prefill_s = time.perf_counter() - prefill_start
    tokens = [int(first)]
    cur = int(first)
    for _ in range(max(0, decode_steps - 1)):
        cur = engine.decode_step_plain([session_id], [cur])[0]
        tokens.append(int(cur))
    return tokens, prefill_s


def _dspark_tokens(engine: Any, session_id: str, prompt: Sequence[int], decode_steps: int) -> list[int]:
    first = engine.prefill(session_id, list(prompt), temperature=0.0)
    tokens = [int(first)]
    cur = int(first)
    while len(tokens) < decode_steps:
        emitted = engine.decode_step_dspark([session_id], [cur])[0]
        if not emitted:
            break
        tokens.extend(int(t) for t in emitted)
        cur = tokens[-1]
    return tokens[:decode_steps]


def run_kv_mode_ab_matrix(
    weights: Any,
    dspark_weights: Any = None,
    *,
    prompts: Sequence[PasskeyPromptCase],
    kv_modes: Sequence[str] = ("int8", "hybrid_int4"),
    quest_topk_choices: Sequence[Optional[int]] = (None, 2),
    decode_steps: int = 6,
    max_context: int = 4096,
    global_kv_pages: int = 8,
    dspark_ctx_len: int = 64,
    engine_factory: Optional[Callable[..., Any]] = None,
) -> KVABReportV3:
    """Run the A/B matrix and return a full `KVABReportV3`.

    Cell order: ("int8", None) golden first (if present in the requested grid),
    then every (kv_mode, quest) pair in stable first-seen order.

    `engine_factory`, if given, is called as
    `engine_factory(weights, dspark_weights=..., max_context=..., ...)` and must
    return an engine implementing `prefill`/`decode_step_plain`/
    `decode_step_dspark`/`close_session`. Defaults to `LiveTPUv3Engine`.
    """
    if engine_factory is None:
        from models.inkling2_small.serving.engine import LiveTPUv3Engine

        engine_factory = LiveTPUv3Engine

    cells: list[tuple[str, Optional[int]]] = []
    for mode in kv_modes:
        for quest in quest_topk_choices:
            q = None if quest is None else int(quest)
            if (mode, q) not in cells:
                cells.append((mode, q))
    golden_cell = ("int8", None)
    cells = ([golden_cell] if golden_cell in cells else []) + [c for c in cells if c != golden_cell]

    golden: dict[str, list[int]] = {}
    out_cells: list[KVModeEvalCell] = []

    for kv_mode, quest in cells:
        engine = engine_factory(
            weights,
            dspark_weights=dspark_weights,
            max_context=max_context,
            max_slots=max(4, len(prompts) + 1),
            global_kv_pages=global_kv_pages,
            global_kv_mode=kv_mode,
            dspark_ctx_len=dspark_ctx_len,
            quest_top_k_pages=quest,
        )
        try:
            first_tokens: list[int] = []
            trajectories: list[list[int]] = []
            prefill_time = 0.0
            decode_time = 0.0
            decoded = 0
            prompt_tokens = 0
            dspark_ok: Optional[bool] = True if dspark_weights is not None else None
            for idx, case in enumerate(prompts):
                pt = list(case.prompt)
                prompt_tokens += len(pt)
                sid = f"ab-a-{kv_mode}-{quest}-{idx}"
                t0 = time.perf_counter()
                traj, prefill_s = _greedy_tokens(engine, sid, pt, decode_steps)
                elapsed = time.perf_counter() - t0
                prefill_time += prefill_s
                decode_time += max(0.0, elapsed - prefill_s)
                decoded += len(traj) - 1
                first_tokens.append(traj[0])
                trajectories.append(traj)
                engine.close_session(sid)
                # Plain vs DSpark greedy parity check on the same prompt.
                if dspark_weights is not None:
                    sid_d = f"ab-b-{kv_mode}-{quest}-{idx}"
                    dtraj = _dspark_tokens(engine, sid_d, pt, decode_steps)
                    engine.close_session(sid_d)
                    if len(dtraj) >= len(traj):
                        dspark_ok = bool(dspark_ok) and (dtraj[: len(traj)] == traj)
                    else:
                        dspark_ok = False
            if (kv_mode, quest) == golden_cell:
                golden = {str(i): t for i, t in enumerate(trajectories)}

            agreements = []
            prefix_lens = []
            for i, traj in enumerate(trajectories):
                ref = golden.get(str(i))
                if ref is None:
                    agreements.append(1.0)
                    prefix_lens.append(float(len(traj)))
                    continue
                n = min(len(ref), len(traj))
                match = sum(1 for a, b in zip(ref, traj) if a == b)
                agreements.append(match / max(1, len(ref)))
                plen = 0
                for a, b in zip(ref, traj):
                    if a != b:
                        break
                    plen += 1
                prefix_lens.append(float(plen))
            first_agree = (
                sum(1 for i, t in enumerate(trajectories) if t[0] == golden[str(i)][0]) / len(trajectories)
                if golden else 1.0
            )
            out_cells.append(
                KVModeEvalCell(
                    kv_mode=kv_mode,
                    quest_top_k_pages=quest,
                    prompt_count=len(prompts),
                    first_token_agreement=float(first_agree),
                    trajectory_token_agreement=float(np.mean(agreements)) if agreements else 1.0,
                    mean_prefix_match_len=float(np.mean(prefix_lens)) if prefix_lens else 0.0,
                    prefill_tok_s=(prompt_tokens / prefill_time) if prefill_time > 0 else 0.0,
                    decode_tok_s=(decoded / decode_time) if decode_time > 0 else 0.0,
                    dspark_parity_ok=dspark_ok,
                    first_tokens=first_tokens,
                    trajectories=trajectories,
                    prefill_seconds=prefill_time,
                    decode_seconds=decode_time,
                    decode_tokens=decoded,
                )
            )
        finally:
            # Release device buffers between cells.
            del engine

    report = KVABReportV3(
        cells=out_cells,
        capacity=compare_v5p_hbm_kv_modes(),
        decode_steps=decode_steps,
        max_context=max_context,
        golden_key=golden_cell,
    )
    return report


def evaluate_kv_promotion_gate(
    report: KVABReportV3,
    *,
    min_first_tok_agreement: float = 0.85,
    min_traj_agreement: float = 0.75,
    min_capacity_gain: float = 1.5,
    candidate: tuple[str, Optional[int]] = ("hybrid_int4", None),
) -> PromotionDecisionV3:
    """Gate the (candidate[0], candidate[1]) cell on agreement + HBM capacity."""
    kv_mode, quest = candidate
    cell = report.cell(kv_mode, quest)
    capacity_gain = float(report.capacity.get(kv_mode, {}).get("capacity_gain_vs_int8", 0.0))
    checks = {
        "first_token_agreement": cell.first_token_agreement >= min_first_tok_agreement,
        "trajectory_agreement": cell.trajectory_token_agreement >= min_traj_agreement,
        "capacity_gain": capacity_gain >= min_capacity_gain,
    }
    reasons = [name for name, ok in checks.items() if not ok]
    passed = not reasons
    summary = (
        f"PROMOTE {cell.key}: all gates passed "
        f"(first_tok={cell.first_token_agreement:.3f}, traj={cell.trajectory_token_agreement:.3f}, "
        f"capacity={capacity_gain:.3f}x)"
        if passed
        else f"HOLD {cell.key}: failed {', '.join(reasons)} "
        f"(first_tok={cell.first_token_agreement:.3f}, traj={cell.trajectory_token_agreement:.3f}, "
        f"capacity={capacity_gain:.3f}x)"
    )
    return PromotionDecisionV3(
        passed=passed,
        candidate=cell.key,
        kv_mode=kv_mode,
        quest_top_k_pages=quest,
        first_token_agreement=cell.first_token_agreement,
        trajectory_token_agreement=cell.trajectory_token_agreement,
        capacity_gain=capacity_gain,
        checks=checks,
        reasons=reasons,
        summary=summary,
    )


def format_kv_ab_report_markdown(report: KVABReportV3, decision: Optional[PromotionDecisionV3] = None) -> str:
    lines: list[str] = []
    lines.append("# KV Mode A/B Report — int8 vs hybrid_int4")
    lines.append("")
    lines.append(f"- decode_steps: `{report.decode_steps}`  max_context: `{report.max_context}`  "
                 f"golden: `{report.golden_key[0]}/{report.golden_key[1]}`")
    lines.append("")
    lines.append("## HBM Capacity (v5p-8, 95.73 GiB/chip)")
    lines.append("")
    lines.append("| mode | pages | hot tokens | bytes/page | vs int8 |")
    lines.append("|---|---|---|---|---|")
    for mode, entry in report.capacity.items():
        lines.append(
            f"| {mode} | {entry['recommended_pages']} | {entry['hot_tokens_capacity']} "
            f"| {entry['bytes_per_page']} | {entry['capacity_gain_vs_int8']:.2f}x |"
        )
    lines.append("")
    lines.append("## Cells")
    lines.append("")
    lines.append("| cell | 1st-tok agree | traj agree | prefix match | prefill tok/s | decode tok/s | dspark parity |")
    lines.append("|---|---|---|---|---|---|---|")
    for c in report.cells:
        parity = "n/a" if c.dspark_parity_ok is None else ("yes" if c.dspark_parity_ok else "NO")
        lines.append(
            f"| {c.key} | {c.first_token_agreement:.3f} | {c.trajectory_token_agreement:.3f} "
            f"| {c.mean_prefix_match_len:.2f} | {c.prefill_tok_s:.1f} | {c.decode_tok_s:.1f} | {parity} |"
        )
    lines.append("")
    if decision is not None:
        lines.append("## Promotion Gate")
        lines.append("")
        lines.append(f"- candidate: `{decision.candidate}`")
        lines.append(f"- result: **{'PASS' if decision.passed else 'FAIL'}**")
        lines.append(f"- checks: " + ", ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in decision.checks.items()))
        if decision.reasons:
            lines.append(f"- missing: {', '.join(decision.reasons)}")
        lines.append("")
    return "\n".join(lines)


__all__ = [
    "KV_MODES",
    "PasskeyPromptCase",
    "KVModeEvalCell",
    "KVABReportV3",
    "PromotionDecisionV3",
    "build_multi_zone_passkey_prompts",
    "compare_v5p_hbm_kv_modes",
    "run_kv_mode_ab_matrix",
    "evaluate_kv_promotion_gate",
    "format_kv_ab_report_markdown",
]
