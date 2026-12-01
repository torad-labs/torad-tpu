"""Tests for the KV mode A/B evaluator (hybrid_int4 vs int8 + Quest)."""

from __future__ import annotations

import json

import pytest

from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
from models.inkling2_small.serving.kv_ab_evaluator import (
    KVABReportV3,
    KVModeEvalCell,
    PromotionDecisionV3,
    build_multi_zone_passkey_prompts,
    compare_v5p_hbm_kv_modes,
    evaluate_kv_promotion_gate,
    format_kv_ab_report_markdown,
    run_kv_mode_ab_matrix,
)


# ---------------------------------------------------------------- passkeys


def test_build_passkey_prompts_zones_and_lengths():
    cases = build_multi_zone_passkey_prompts(vocab_size=512, context_lengths=(2560, 4096), seed=42)
    assert len(cases) == 6
    assert {c.zone for c in cases} == {"sink", "far", "near"}
    assert {c.context_length for c in cases} == {2560, 4096}
    for c in cases:
        assert len(c.prompt) == c.context_length
        if c.zone == "sink":
            assert 0 <= c.needle_position < 512
        elif c.zone == "far":
            far_end = c.context_length - 2048 if c.context_length > 3072 else c.context_length - 1024
            assert 1024 <= c.needle_position < far_end
        else:
            assert c.needle_position >= c.context_length - 512
        # needle content really sits at needle_position
        assert tuple(c.prompt[c.needle_position : c.needle_position + 3]) == c.needle


def test_build_passkey_prompts_query_cue_matches_needle_prefix():
    cases = build_multi_zone_passkey_prompts(vocab_size=512, context_lengths=(2560,), seed=7)
    for c in cases:
        assert c.prompt[-3:] == (c.cue[0], c.needle[0], c.needle[1])
        assert c.answer_token == c.needle[2]


def test_build_passkey_prompts_deterministic():
    a = build_multi_zone_passkey_prompts(vocab_size=512, context_lengths=(2560,), seed=123)
    b = build_multi_zone_passkey_prompts(vocab_size=512, context_lengths=(2560,), seed=123)
    assert [c.prompt for c in a] == [c.prompt for c in b]
    assert [c.needle for c in a] == [c.needle for c in b]
    c = build_multi_zone_passkey_prompts(vocab_size=512, context_lengths=(2560,), seed=124)
    assert [c.prompt for c in c] != [c.prompt for c in a]


def test_build_passkey_prompts_rejects_tiny_vocab_and_tiny_context():
    with pytest.raises(ValueError):
        build_multi_zone_passkey_prompts(vocab_size=4)
    with pytest.raises(ValueError):
        build_multi_zone_passkey_prompts(vocab_size=512, context_lengths=(512,))


# ------------------------------------------------------------- HBM budget

def test_compare_v5p_hbm_kv_modes_hybrid_capacity_gain():
    out = compare_v5p_hbm_kv_modes()
    assert set(out) == {"int8", "int4", "hybrid_int4"}
    int8_pages = out["int8"]["recommended_pages"]
    hybrid_pages = out["hybrid_int4"]["recommended_pages"]
    int4_pages = out["int4"]["recommended_pages"]
    assert hybrid_pages >= 1.6 * int8_pages, (hybrid_pages, int8_pages)
    assert int4_pages >= hybrid_pages >= int8_pages
    assert out["hybrid_int4"]["capacity_gain_vs_int8"] >= 1.6
    assert out["int8"]["capacity_gain_vs_int8"] == pytest.approx(1.0)
    assert out["int8"]["hot_tokens_capacity"] == int8_pages * BLOCKSPEC_PAGE_SIZE
    assert out["int8"]["bytes_per_page"] > out["hybrid_int4"]["bytes_per_page"]


def test_compare_v5p_hbm_kv_modes_respects_budget():
    out = compare_v5p_hbm_kv_modes(bytes_limit=int(95.73 * 1024**3), weights_bytes=int(54.2 * 1024**3))
    for mode, entry in out.items():
        assert entry["recommended_pages"] > 0
        assert entry["available_kv_bytes"] > 0
        assert entry["bytes_per_page"] == entry["raw"]["bytes_per_page"]
    # Smaller budget -> fewer pages
    small = compare_v5p_hbm_kv_modes(bytes_limit=int(20 * 1024**3), weights_bytes=int(10 * 1024**3))
    assert small["int8"]["recommended_pages"] < out["int8"]["recommended_pages"]


# ------------------------------------------------------------- report gate

def _synthetic_report(hybrid_first=1.0, hybrid_traj=1.0, hybrid_capacity_gain=2.0) -> KVABReportV3:
    cells = [
        KVModeEvalCell("int8", None, 6, 1.0, 1.0, 6.0, 100.0, 50.0, True),
        KVModeEvalCell("hybrid_int4", None, 6, hybrid_first, hybrid_traj, 5.0, 110.0, 55.0, True),
    ]
    capacity = {
        "int8": {"recommended_pages": 100, "hot_tokens_capacity": 100 * BLOCKSPEC_PAGE_SIZE,
                 "bytes_per_page": 100, "capacity_gain_vs_int8": 1.0},
        "hybrid_int4": {"recommended_pages": int(100 * hybrid_capacity_gain),
                        "hot_tokens_capacity": int(100 * hybrid_capacity_gain) * BLOCKSPEC_PAGE_SIZE,
                        "bytes_per_page": 50, "capacity_gain_vs_int8": hybrid_capacity_gain},
    }
    return KVABReportV3(cells=cells, capacity=capacity, decode_steps=6, max_context=4096)


def test_promotion_gate_passes_on_good_report():
    decision = evaluate_kv_promotion_gate(_synthetic_report())
    assert isinstance(decision, PromotionDecisionV3)
    assert decision.passed
    assert not decision.reasons
    assert decision.checks == {"first_token_agreement": True, "trajectory_agreement": True, "capacity_gain": True}
    assert "hybrid_int4" in decision.candidate


def test_promotion_gate_fails_on_low_first_token_agreement():
    decision = evaluate_kv_promotion_gate(_synthetic_report(hybrid_first=0.5))
    assert not decision.passed
    assert "first_token_agreement" in decision.reasons


def test_promotion_gate_fails_on_low_trajectory_agreement():
    decision = evaluate_kv_promotion_gate(_synthetic_report(hybrid_traj=0.5))
    assert not decision.passed
    assert "trajectory_agreement" in decision.reasons


def test_promotion_gate_fails_on_low_capacity_gain():
    decision = evaluate_kv_promotion_gate(_synthetic_report(hybrid_capacity_gain=1.1))
    assert not decision.passed
    assert "capacity_gain" in decision.reasons


def test_report_to_dict_json_roundtrip():
    report = _synthetic_report()
    blob = report.to_json()
    data = json.loads(blob)
    assert data["decode_steps"] == 6
    assert data["cells"][0]["kv_mode"] == "int8"
    assert set(data["capacity"]) == {"int8", "hybrid_int4"}


def test_format_kv_ab_report_markdown_contains_tables_and_gate():
    report = _synthetic_report()
    decision = evaluate_kv_promotion_gate(report)
    md = format_kv_ab_report_markdown(report, decision)
    assert "| mode |" in md
    assert "hybrid_int4" in md
    assert "PASS" in md
    md_no_decision = format_kv_ab_report_markdown(report)
    assert "Promotion Gate" not in md_no_decision


# ------------------------------------------------------- end-to-end on CPU


class _FakeLiveEngine:
    """Deterministic stand-in for LiveTPUv3Engine (no XLA compiles)."""

    def __init__(self, weights, *, dspark_weights=None, max_context=4096, max_slots=4,
                 global_kv_pages=8, global_kv_mode="int8", dspark_ctx_len=64,
                 quest_top_k_pages=None, **_):
        self.global_kv_mode = global_kv_mode
        self.quest_top_k_pages = quest_top_k_pages
        self.max_context = max_context
        self._vocab = 512
        self._sessions = {}

    def _next(self, seq):
        h = 2166136261
        for t in seq:
            h = ((h ^ int(t)) * 16777619) & 0xFFFFFFFF
        return (h % (self._vocab - 16)) + 16

    def prefill(self, session_id, prompt_tokens, *, temperature=0.0, top_p=0.95):
        self._sessions[session_id] = list(prompt_tokens)
        return self._next(self._sessions[session_id])

    def decode_step_plain(self, session_ids, input_tokens, *, temperatures=None, top_ps=None, top_p=0.95):
        out = []
        for sid, tok in zip(session_ids, input_tokens):
            seq = self._sessions[sid] + [int(tok)]
            nxt = self._next(seq)
            self._sessions[sid] = seq
            out.append(nxt)
        return out

    def decode_step_dspark(self, session_ids, anchor_tokens, *, temperatures=None, top_ps=None, top_p=0.95):
        out = []
        for sid, tok in zip(session_ids, anchor_tokens):
            seq = self._sessions[sid] + [int(tok)]
            toks = []
            for _ in range(2):
                nxt = self._next(seq)
                toks.append(nxt)
                seq = seq + [nxt]
            # Real engine keeps all but the last emitted token; the next anchor carries that one.
            self._sessions[sid] = seq[:-1]
            out.append(toks)
        return out

    def close_session(self, session_id, **kwargs):
        self._sessions.pop(session_id, None)


def test_run_kv_mode_ab_matrix_end_to_end_cpu():
    vocab = 512
    prompts = build_multi_zone_passkey_prompts(vocab, context_lengths=(2560,), seed=11)
    # Fake engine: the matrix logic is what is under test; engine parity is
    # covered by test_real_silicon_stack.py on the real 4-chip engine.
    report = run_kv_mode_ab_matrix(
        None,
        object(),  # truthy dspark stand-in so parity is exercised
        engine_factory=_FakeLiveEngine,
        prompts=prompts,
        kv_modes=("int8", "hybrid_int4"),
        quest_topk_choices=(None, 2),
        decode_steps=4,
        max_context=2688,
        global_kv_pages=8,
        dspark_ctx_len=64,
    )
    assert [c.key for c in report.cells] == [
        "int8/noquest",
        "int8/quest2",
        "hybrid_int4/noquest",
        "hybrid_int4/quest2",
    ]
    golden = report.cell("int8", None)
    assert golden.first_token_agreement == pytest.approx(1.0)
    assert golden.trajectory_token_agreement == pytest.approx(1.0)
    assert golden.mean_prefix_match_len == pytest.approx(float(report.decode_steps))
    for cell in report.cells:
        assert cell.prompt_count == len(prompts)
        assert cell.prefill_seconds > 0
        assert cell.decode_tokens == (report.decode_steps - 1) * len(prompts)
        assert 0.0 <= cell.first_token_agreement <= 1.0
        assert 0.0 <= cell.trajectory_token_agreement <= 1.0
        assert cell.dspark_parity_ok is True
    # Golden always agrees with itself on every token
    assert golden.first_tokens
    assert all(len(t) == report.decode_steps for t in golden.trajectories)
    # Capacity table is attached and gate runs end to end
    decision = evaluate_kv_promotion_gate(report)
    assert isinstance(decision, PromotionDecisionV3)
    md = format_kv_ab_report_markdown(report, decision)
    assert "hybrid_int4" in md
    assert "HBM" in md


def test_kv_ab_report_to_json_is_serializable():
    report = _synthetic_report()
    data = json.loads(report.to_json())
    assert data["golden_key"] == ["int8", None]
    assert data["cells"][1]["kv_mode"] == "hybrid_int4"
