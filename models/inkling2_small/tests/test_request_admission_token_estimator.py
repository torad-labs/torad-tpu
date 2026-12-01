from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from models.inkling2_small.serving import request_admission_token_estimator as admission
from models.inkling2_small.serving.chat_format import render_inkling2_prompt
from models.inkling2_small.serving.compaction_guard import is_compaction_request


def test_counts_visible_multimodal_text_reasoning_calls_and_tool_schemas():
    messages = [
        {"role": "developer", "content": "rules"},
        {"role": "user", "content": ["café", {"type": "input_text", "text": "🧪"},
                                    {"type": "image_url", "image_url": "x" * 10_000}]},
        {"role": "assistant", "reasoning_content": "分析", "tool_calls": [
            {"function": {"name": "search", "arguments": {"query": 'a"b'}}},
        ]},
    ]
    schema = {"name": "search", "description": 'Café\n🧪"\\',
              "parameters": {"properties": {"query": {"type": "string"}}}, "type": "function"}
    guard = admission.PreTokenizationContextGuardV3(max_context=200)
    estimate = guard.estimate(messages, tools=[{"type": "function", "function": schema}])

    schema_bytes = len(json.dumps([schema], ensure_ascii=False, separators=(",", ":")).encode())
    non_schema = 'rulescafé🧪分析search{"name":"search","args":{"query":"a\\"b"}}'
    assert estimate.tool_schema_bytes == schema_bytes
    assert estimate.utf8_bytes == schema_bytes + len(non_schema.encode())
    assert estimate.message_count == 3
    assert estimate.estimated_tokens >= estimate.strict_lower_bound_tokens > 0
    assert not estimate.guaranteed_over_context
    with pytest.raises(FrozenInstanceError):
        estimate.message_count = 0


def test_megabyte_transcript_can_be_rejected_before_tokenization():
    guard = admission.PreTokenizationContextGuardV3()
    messages = [{"role": "user", "content": " I can help with this issue." * 90_000}]
    estimate = guard.estimate(messages)

    assert estimate.strict_lower_bound_tokens >= 327_680
    assert estimate.guaranteed_over_context
    assert guard.stats()["early_rejections_400"] == 1


def test_eight_bytes_per_token_does_not_prove_rejection():
    guard = admission.PreTokenizationContextGuardV3(max_context=100)
    estimate = guard.estimate([{"role": "user", "content": " " * 1_000}])

    assert estimate.estimated_tokens > 100
    assert estimate.strict_lower_bound_tokens < 100
    assert not estimate.guaranteed_over_context


def test_inclusive_context_limit_matches_the_post_tokenization_check():
    messages = [{"role": "user", "content": " one two three" * 25}]
    lower = admission.PreTokenizationContextGuardV3().estimate(messages).strict_lower_bound_tokens
    assert admission.PreTokenizationContextGuardV3(max_context=lower).estimate(
        messages
    ).guaranteed_over_context
    assert not admission.PreTokenizationContextGuardV3(max_context=lower + 1).estimate(
        messages
    ).guaranteed_over_context


def test_transformed_or_ignored_source_bytes_cannot_trigger_rejection():
    messages = [
        {"role": "user", "reasoning_content": " ignored" * 8_000, "content": [
            {"type": "image_url", "image_url": " ignored" * 8_000},
        ]},
        {"role": "assistant", "tool_calls": [
            {"function": {"name": "go", "arguments": '{"x":' + " " * 50_000 + "1}"}},
        ]},
    ]
    estimate = admission.PreTokenizationContextGuardV3(max_context=100).estimate(messages)
    assert estimate.utf8_bytes > 50_000
    assert not estimate.guaranteed_over_context


def test_compaction_matches_the_existing_guard_even_across_scan_chunks():
    history = {"role": "user", "content": " one two three" * 20_000}
    directive = {"role": "user", "content": [
        {"type": "text", "text": "x" * 32_764 + "TASKED WITH SUMMARIZING CONVERSATIONS"},
    ]}
    guard = admission.PreTokenizationContextGuardV3(max_context=100)

    active = [history, directive]
    old = [directive, history]
    for messages in (active, old):
        verdict = guard.estimate(messages)
        assert verdict.strict_lower_bound_tokens >= 100
        assert verdict.is_compaction is is_compaction_request(messages)
        assert verdict.guaranteed_over_context is not verdict.is_compaction

    assert guard.stats()["compaction_bypasses"] == 1
    assert guard.stats()["early_rejections_400"] == 1


def test_large_samples_train_estimates_and_report_pre_update_error():
    guard = admission.PreTokenizationContextGuardV3(
        ema_alpha=0.5, initial_bytes_per_token=2.0, min_calibration_tokens=256,
    )
    messages = [{"role": "user", "content": "abcdefghi." * 160}]
    guard.observe_actual_encoding(guard.estimate(messages), 255)
    assert guard.stats()["calibration_samples"] == 0

    before = guard.estimate(messages)
    guard.observe_actual_encoding(before, 400)
    stats = guard.stats()
    assert stats["effective_bytes_per_token"] == pytest.approx(3.0)
    assert stats["mean_abs_pct_error"] == pytest.approx(100 * abs(before.estimated_tokens - 400) / 400)

    for _ in range(8):
        guard.observe_actual_encoding(guard.estimate(messages), 400)
    assert abs(guard.estimate(messages).estimated_tokens - 400) / 400 < 0.05


def test_safety_ratio_ratchets_even_when_sample_is_too_small_for_ema():
    guard = admission.PreTokenizationContextGuardV3(min_calibration_tokens=256)
    estimate = guard.estimate([{"role": "user", "content": " " * 800}])
    guard.observe_actual_encoding(estimate, 110)  # 7.27 exceeds 8 / 1.15.
    assert guard.stats()["effective_max_bytes_per_token"] == pytest.approx(800 / 110 * 1.15)
    guard.observe_actual_encoding(estimate, 160)
    assert guard.stats()["effective_max_bytes_per_token"] == pytest.approx(800 / 110 * 1.15)
    assert guard.stats()["calibration_samples"] == 0


def test_stats_preserve_every_concurrent_estimate_and_observation():
    guard = admission.PreTokenizationContextGuardV3(min_calibration_tokens=1)

    def estimate_and_observe(index):
        messages = [{"role": "user", "content": "p" * (100 + index)}]
        guard.observe_actual_encoding(guard.estimate(messages), 50)

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(estimate_and_observe, range(128)))
    assert guard.stats()["estimates_total"] == 128
    assert guard.stats()["calibration_samples"] == 128


def test_lower_bound_against_published_inkling_tokenizer():
    tokenizer_path = os.environ.get("INKLING_TEST_TOKENIZER")
    if not tokenizer_path:
        pytest.skip("set INKLING_TEST_TOKENIZER to the published Inkling tokenizer")
    tokenizer = pytest.importorskip("tokenizers").Tokenizer.from_file(tokenizer_path)
    for text in (
        " " * 2_000,
        " internationalization" * 200,
        " I can help with this issue." * 2_000,
        " தமிழ்ப்பதிப்புகள் 🧪 <|message_user|>" * 150,
        "<|end_message|> user <|content_text|> data",
    ):
        messages = [{"role": "user", "content": text}]
        tools = [{"name": "test", "parameters": {"stuff": "a" * 500}}]
        actual = len(tokenizer.encode(render_inkling2_prompt(messages, tools=tools),
                                      add_special_tokens=False).ids)
        estimate = admission.PreTokenizationContextGuardV3(max_context=actual + 1).estimate(
            messages, tools=tools,
        )
        assert estimate.strict_lower_bound_tokens <= actual
        assert not estimate.guaranteed_over_context


def test_cython_translates_admission_estimator(tmp_path):
    pytest.importorskip("Cython")
    output = tmp_path / "request_admission_token_estimator.c"
    subprocess.run(
        [sys.executable, "-m", "cython", "-3", "-o", str(output), str(Path(admission.__file__))],
        check=True, capture_output=True, text=True,
    )
    assert output.stat().st_size > 0
