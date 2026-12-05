"""Behavior tests for proactive conversation checkpointing."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from models.inkling2_small.serving.proactive_compaction_cache import (
    ProactiveCompactionCoordinatorV3,
    build_background_summary_prompt,
    compute_messages_digest,
)


SYSTEM = {"role": "system", "content": "Preserve the user's constraints."}
DEVELOPER = {"role": "developer", "content": "Use exact paths."}
NEXT = {"role": "user", "content": "Continue the work."}
COMPACT = {
    "role": "user",
    "content": "Your task is to create a detailed summary of the conversation.",
}


def _turn(number, words=5):
    ids = [f"call-{number}-{i}" for i in range(2)]
    return [
        {"role": "user", "content": f"Work on task {number}."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "read", "arguments": f'{{"line":{number}}}'},
                }
                for call_id in ids
            ],
        },
        {"role": "tool", "tool_call_id": ids[0], "content": "detail " * words},
        {"role": "tool", "tool_call_id": ids[1], "content": f"file-{number}.py"},
    ]


def _history(*turns):
    return [SYSTEM, DEVELOPER, *(message for turn in turns for message in _turn(turn))]


def _coordinator(**kwargs):
    options = dict(
        advertised_context=1000, min_compressible_groups=1,
        keep_recent_groups=2, min_tokens_to_save=1,
    )
    return ProactiveCompactionCoordinatorV3(**(options | kwargs))


def _warm(coordinator, history, summary="A useful checkpoint.", tokens=5):
    plan = coordinator.maybe_plan_prewarm(history + [NEXT], prompt_tokens=1000)
    assert plan is not None
    assert coordinator.pop_next_prewarm_job() is not None
    return coordinator.complete_prewarm_job(plan[0], summary, summary_tokens=tokens)


def _word_encode(messages):
    count = sum(1 + len((message.get("content") or "").split()) for message in messages)
    return range(count)


def test_digest_is_canonical_and_ignores_top_level_metadata():
    left = [{"role": "user", "content": [{"text": "hi", "type": "text"}], "trace": "first"}]
    right = [{"content": [{"type": "text", "text": "hi"}], "role": "user", "trace": "second"}]
    digest = compute_messages_digest(left)
    assert len(digest) == 64
    assert compute_messages_digest(right) == digest


@pytest.mark.parametrize("field", ["role", "content", "tool_calls", "tool_call_id", "name"])
def test_digest_binds_semantic_fields(field):
    original = {"role": "assistant", "content": "A", "tool_calls": [{"id": "old"}]}
    changed = dict(original)
    changed[field] = "different"
    assert compute_messages_digest([original]) != compute_messages_digest([changed])


def test_background_prompt_keeps_instructions_and_covered_history():
    covered = _turn(1)
    prompt = build_background_summary_prompt([SYSTEM, DEVELOPER], covered)
    assert prompt[:-1] == [SYSTEM, DEVELOPER, *covered]
    assert prompt[-1]["role"] == "user"
    for topic in ("goals", "line numbers", "decisions", "errors", "open work"):
        assert topic in prompt[-1]["content"].lower()


def test_below_soft_watermark_does_not_queue_a_job():
    coordinator = _coordinator()
    assert coordinator.maybe_plan_prewarm(_history(1, 2) + [NEXT], prompt_tokens=779) is None
    assert coordinator.stats()["queued_jobs"] == 0


def test_watermark_is_inclusive_and_prefix_deduplicates_across_job_states():
    coordinator = _coordinator()
    messages = _history(1, 2) + [NEXT]
    plan = coordinator.maybe_plan_prewarm(messages, prompt_tokens=780)
    assert plan is not None
    assert plan[:3] == (compute_messages_digest(_turn(1)), 2, 4)
    edited_tail = messages[:-1] + [{"role": "user", "content": "A different next question."}]
    assert coordinator.maybe_plan_prewarm(edited_tail, prompt_tokens=900) is None
    assert coordinator.pop_next_prewarm_job() is not None
    assert coordinator.maybe_plan_prewarm(messages, prompt_tokens=900) is None
    assert coordinator.complete_prewarm_job(plan[0], "summary", summary_tokens=2) is not None
    assert coordinator.maybe_plan_prewarm(messages, prompt_tokens=900) is None
    assert coordinator.stats()["cached_checkpoints"] == 1


def test_atomic_groups_must_leave_enough_recent_history():
    coordinator = _coordinator()
    assert coordinator.maybe_plan_prewarm(_history(1) + [NEXT], prompt_tokens=1000) is None


def test_never_prewarms_a_compaction():
    coordinator = _coordinator()
    assert coordinator.maybe_plan_prewarm(_history(1, 2) + [COMPACT], prompt_tokens=1000) is None


def test_background_checkpoint_keeps_multiple_results_atomic_at_cut():
    coordinator = _coordinator()
    history = _history(1, 2)
    digest, lead_count, covered, prompt = coordinator.maybe_plan_prewarm(
        history + [NEXT], prompt_tokens=1000,
    )
    assert prompt[:lead_count] == history[:lead_count]
    assert covered == 4
    assert prompt[lead_count:-1] == _turn(1)
    assert coordinator.pop_next_prewarm_job() is not None
    coordinator.complete_prewarm_job(digest, "summary", summary_tokens=2)
    result = coordinator.accelerate_compaction_request(history + [COMPACT])
    assert result.accelerated
    assert result.messages[lead_count + 2:] == _turn(2) + [COMPACT]


def test_zero_recent_groups_still_never_splits_the_live_final_tool_result():
    coordinator = _coordinator(keep_recent_groups=0)
    history = _history(1, 2)
    plan = coordinator.maybe_plan_prewarm(history, prompt_tokens=1000)
    assert plan is not None
    assert plan[3][:-1] == [SYSTEM, DEVELOPER, *_turn(1), _turn(2)[0]]


def test_queued_prompt_is_a_snapshot_of_nested_tool_calls():
    coordinator = _coordinator()
    history = _history(1, 2)
    plan = coordinator.maybe_plan_prewarm(history + [NEXT], prompt_tokens=1000)
    assert plan is not None
    history[3]["tool_calls"][0]["id"] = "mutated request"
    plan[3][3]["tool_calls"][0]["id"] = "mutated plan"
    job = coordinator.pop_next_prewarm_job()
    assert job.prompt_messages[2:-1] == _turn(1)


@pytest.mark.parametrize("load", [
    {"pending_requests": 1}, {"prefilling_sessions": 1}, {"draining": True},
    {"active_decode_sessions": 3},
])
def test_scheduler_does_not_admit_or_dequeue_background_work_under_load(load):
    coordinator = _coordinator()
    assert coordinator.maybe_plan_prewarm(_history(1, 2) + [NEXT], prompt_tokens=1000)
    assert not coordinator.can_run_background_now(**({"active_decode_sessions": 0} | load))
    assert coordinator.pop_next_prewarm_job(**load) is None
    assert coordinator.stats()["queued_jobs"] == 1
    assert coordinator.can_run_background_now(active_decode_sessions=2)
    assert coordinator.pop_next_prewarm_job(active_decode_sessions=2) is not None


def test_five_more_turns_compact_with_over_70_percent_fewer_prompt_tokens():
    # Default coordinator: 409,600-token advertised window, so the 0.78 watermark is 319,488.
    coordinator = ProactiveCompactionCoordinatorV3()
    assert coordinator.advertised_context == 409_600
    prefix_turns = [_turn(n, 17_600 if n <= 17 else 12_000) for n in range(1, 21)]
    growth = [message for n in range(21, 26) for message in _turn(n, 14_000)]
    warm = [SYSTEM, DEVELOPER, *(message for turn in prefix_turns for message in turn), NEXT]
    warm_tokens = len(_word_encode(warm))
    assert 335_000 <= warm_tokens < 336_000
    assert warm_tokens >= int(coordinator.advertised_context * coordinator.soft_watermark_ratio)
    digest, lead, covered, _ = coordinator.maybe_plan_prewarm(warm, prompt_tokens=warm_tokens)
    assert coordinator.pop_next_prewarm_job(active_decode_sessions=1) is not None
    coordinator.complete_prewarm_job(digest, "technical summary " * 500, summary_tokens=1000)

    request = warm[:-1] + growth + [COMPACT]
    original_tokens = len(_word_encode(request))
    assert 405_000 <= original_tokens < 406_000
    result = coordinator.accelerate_compaction_request(request, encode_fn=_word_encode)
    assert result.accelerated and result.checkpoint_digest == digest
    assert result.messages[:lead] == [SYSTEM, DEVELOPER]
    assert [message["role"] for message in result.messages[lead:lead + 2]] == ["user", "assistant"]
    assert "technical summary" in result.messages[lead + 1]["content"]
    delta = request[lead + covered:]
    assert result.messages[lead + 2:] == delta
    assert all(actual is original for actual, original in zip(result.messages[lead + 2:], delta))
    assert result.original_message_count == len(request)
    assert result.new_message_count == len(result.messages)
    assert result.estimated_tokens_saved == original_tokens - len(_word_encode(result.messages))
    assert result.estimated_tokens_saved > 0.70 * original_tokens
    stats = coordinator.stats()
    assert stats["compactions_accelerated"] == 1
    assert stats["total_estimated_tokens_saved"] == result.estimated_tokens_saved


def _ids(messages):
    """Pretend tokens: one distinct id per word, so prefixes of the same text share ids."""
    out = []
    for message in messages:
        out.append(hash(message["role"]) % 1000)
        out.extend(hash(w) % 100_000 + 1000 for w in (message.get("content") or "").split())
    return out


def _cache_matching(cached_messages):
    cached = _ids(cached_messages)

    def matched(tokens):
        n = 0
        for a, b in zip(cached, tokens):
            if a != b:
                break
            n += 1
        return n

    return matched


def test_rewrite_is_skipped_when_the_engine_already_holds_the_original_history_warm():
    coordinator = _coordinator()
    history = _history(1, 2, 3, 4)
    _warm(coordinator, history, "short summary", tokens=3)
    request = history + [NEXT, COMPACT]
    # Warm engine: it already prefilled everything but the last two messages.
    warm = _cache_matching(history + [NEXT])
    result = coordinator.accelerate_compaction_request(
        request, encode_fn=_ids, matched_tokens_fn=warm,
    )
    assert not result.accelerated
    assert result.messages is request or result.messages == request
    assert coordinator.stats()["compactions_unmatched"] == 1
    assert coordinator.stats()["compactions_accelerated"] == 0

    # Cold engine (nothing cached beyond zero): the shorter rewritten prompt wins.
    cold = coordinator.accelerate_compaction_request(
        request, encode_fn=_ids, matched_tokens_fn=lambda _tokens: 0,
    )
    assert cold.accelerated
    # And without any cache information the old shorter-wins behavior is unchanged.
    plain = coordinator.accelerate_compaction_request(request, encode_fn=_ids)
    assert plain.accelerated and plain.estimated_tokens_saved == cold.estimated_tokens_saved


def test_saved_tokens_count_only_uncached_prefill_when_rewrite_still_wins():
    coordinator = _coordinator()
    history = _history(1, 2, 3, 4)
    _warm(coordinator, history, "short summary", tokens=3)
    request = history + [NEXT, COMPACT]
    # Only the shared system/developer lead is cached, so the rewrite saves the covered history.
    lead_only = _cache_matching([SYSTEM, DEVELOPER])
    result = coordinator.accelerate_compaction_request(
        request, encode_fn=_ids, matched_tokens_fn=lead_only,
    )
    assert result.accelerated
    full = len(_ids(request))
    rewritten = len(_ids(result.messages))
    lead = len(_ids([SYSTEM, DEVELOPER]))
    assert result.estimated_tokens_saved == (full - lead) - (rewritten - lead)


def test_longest_exact_checkpoint_wins():
    coordinator = _coordinator()
    short = _warm(coordinator, _history(1, 2), "short")
    long = _warm(coordinator, _history(1, 2, 3), "long")
    result = coordinator.accelerate_compaction_request(_history(1, 2, 3, 4) + [COMPACT])
    assert short.covered_message_count < long.covered_message_count
    assert result.checkpoint_digest == long.checkpoint_digest
    assert result.messages[4:] == _turn(3) + _turn(4) + [COMPACT]


def test_normal_turn_is_not_rewritten_even_with_a_warm_prefix():
    coordinator = _coordinator()
    _warm(coordinator, _history(1, 2))
    messages = _history(1, 2, 3) + [dict(NEXT, content="more " * 290_000)]

    def do_not_encode(_messages):
        pytest.fail("Normal turns must not be re-encoded")

    result = coordinator.accelerate_compaction_request(messages, encode_fn=do_not_encode)
    assert not result.accelerated
    assert result.messages is messages
    assert result.checkpoint_digest is None
    assert coordinator.stats()["compactions_unmatched"] == 0


@pytest.mark.parametrize("position", [0, 1, 2, 4])
def test_diverged_prefix_or_leading_instructions_cannot_reuse_summary(position):
    coordinator = _coordinator()
    _warm(coordinator, _history(1, 2))
    request = deepcopy(_history(1, 2) + [COMPACT])
    request[position]["content"] = "Changed."
    result = coordinator.accelerate_compaction_request(request)
    assert not result.accelerated
    assert result.messages == request
    assert coordinator.stats()["compactions_unmatched"] == 1


def test_a_later_system_instruction_is_not_swapped_out_for_a_summary():
    coordinator = _coordinator(keep_recent_groups=0)
    late_system = {"role": "system", "content": "Keep this exact instruction."}
    history = _history(1) + [late_system, *_turn(2)]
    _warm(coordinator, history)
    result = coordinator.accelerate_compaction_request(history + [COMPACT])
    assert result.accelerated
    assert result.messages[4:] == [late_system, *_turn(2), COMPACT]


def test_measured_savings_must_reach_the_minimum_before_rewriting():
    coordinator = _coordinator(min_tokens_to_save=10)
    _warm(coordinator, _history(1, 2))
    request = _history(1, 2) + [COMPACT]
    result = coordinator.accelerate_compaction_request(request, encode_fn=lambda _: range(20))
    assert not result.accelerated
    assert result.messages == request
    assert coordinator.stats()["total_estimated_tokens_saved"] == 0


def test_ttl_expires_relative_to_creation_and_releases_the_digest():
    now = [0.0]
    coordinator = _coordinator(ttl_s=10, clock=lambda: now[0])
    checkpoint = _warm(coordinator, _history(1, 2))
    now[0] = 9.0
    assert coordinator.accelerate_compaction_request(_history(1, 2) + [COMPACT]).accelerated
    now[0] = 10.1
    assert not coordinator.accelerate_compaction_request(_history(1, 2) + [COMPACT]).accelerated
    assert coordinator.stats()["cached_checkpoints"] == 0
    assert coordinator.maybe_plan_prewarm(
        _history(1, 2) + [NEXT], prompt_tokens=1000,
    )[0] == checkpoint.checkpoint_digest


def test_lru_preserves_a_used_checkpoint_even_when_it_is_oldest():
    coordinator = _coordinator(max_cached_checkpoints=2, clock=lambda: 0.0)
    oldest = _warm(coordinator, _history(1, 2))
    _warm(coordinator, _history(11, 12))
    assert coordinator.accelerate_compaction_request(_history(1, 2) + [COMPACT]).accelerated
    _warm(coordinator, _history(21, 22))
    assert coordinator.accelerate_compaction_request(
        _history(1, 2) + [COMPACT],
    ).checkpoint_digest == oldest.checkpoint_digest
    assert not coordinator.accelerate_compaction_request(_history(11, 12) + [COMPACT]).accelerated
    assert coordinator.stats()["cached_checkpoints"] == 2


def test_failed_job_can_be_replanned_and_only_inflight_jobs_can_complete():
    coordinator = _coordinator()
    messages = _history(1, 2) + [NEXT]
    digest, *_ = coordinator.maybe_plan_prewarm(messages, prompt_tokens=1000)
    assert coordinator.complete_prewarm_job(digest, "stray completion", summary_tokens=5) is None
    assert coordinator.pop_next_prewarm_job() is not None
    coordinator.fail_prewarm_job(digest)
    assert coordinator.stats()["inflight_jobs"] == 0
    assert coordinator.stats()["prewarms_failed"] == 1
    assert coordinator.maybe_plan_prewarm(messages, prompt_tokens=1000)[0] == digest


def test_concurrent_planners_only_enqueue_one_job_for_a_prefix():
    coordinator = _coordinator()
    messages = _history(1, 2) + [NEXT]
    with ThreadPoolExecutor(max_workers=8) as pool:
        plans = list(pool.map(
            lambda _: coordinator.maybe_plan_prewarm(messages, prompt_tokens=1000), range(16),
        ))
    assert sum(plan is not None for plan in plans) == 1
    assert coordinator.stats()["queued_jobs"] == 1


def test_async_worker_obeys_admission_and_caches_a_completed_summary():
    coordinator = _coordinator()
    digest, *_ = coordinator.maybe_plan_prewarm(_history(1, 2) + [NEXT], prompt_tokens=1000)

    async def summarize(messages):
        assert messages[2:-1] == _turn(1)
        return "Retain edits and open work.", 6

    assert asyncio.run(coordinator.run_next_prewarm_async(summarize, pending_requests=1)) is None
    checkpoint = asyncio.run(coordinator.run_next_prewarm_async(summarize))
    assert checkpoint.checkpoint_digest == digest
    assert checkpoint.summary_tokens == 6
    assert coordinator.stats()["prewarms_completed"] == 1
    assert coordinator.accelerate_compaction_request(_history(1, 2) + [COMPACT]).accelerated


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
def test_async_failure_or_cancellation_releases_the_digest(error):
    coordinator = _coordinator()
    messages = _history(1, 2) + [NEXT]
    digest, *_ = coordinator.maybe_plan_prewarm(messages, prompt_tokens=1000)

    async def summarize(_messages):
        raise error("stopped")

    with pytest.raises(error):
        asyncio.run(coordinator.run_next_prewarm_async(summarize))
    assert coordinator.stats()["inflight_jobs"] == 0
    assert coordinator.stats()["prewarms_failed"] == 1
    assert coordinator.maybe_plan_prewarm(messages, prompt_tokens=1000)[0] == digest
