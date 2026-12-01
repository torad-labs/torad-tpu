from dataclasses import replace
from pathlib import Path
import random
import shutil

import pytest

from models.inkling2_small.serving import parallel_fork_beam_planner as planner

Coordinator = planner.ParallelSampleForkCoordinatorV3
Outcome = planner.CandidateBranchOutcome


def test_one_prefill_reserves_shared_prompt_and_private_decode_pages():
    coordinator = Coordinator()
    # Two aligned prompt pages and a 700-token tail. 400 new tokens fill the
    # tail and need one more page per branch, not three copies of the prompt.
    args = dict(n=3, temperature=0.7, max_completion_tokens=400, free_slots=3)
    plan = coordinator.plan_fork("req", 2748, free_kv_pages=8, **args)
    assert isinstance(plan, planner.ForkExecutionPlanV3)
    assert plan.requested_n == plan.tpu_branches_to_run == 3
    assert not plan.greedy_deduplicated
    assert plan.shared_aligned_pages == 2
    assert plan.extra_tail_pages_needed == 2
    with pytest.raises(BufferError, match="KV pages"):
        coordinator.plan_fork("req", 2748, free_kv_pages=7, **args)
    with pytest.raises(BufferError, match="slots"):
        coordinator.plan_fork("req", 2748, **{**args, "free_slots": 2})


def test_page_aligned_forks_need_no_upfront_tail_copies():
    coordinator = Coordinator()
    plan = coordinator.plan_fork(
        "req", 2048, n=4, temperature=1.0, free_slots=4,
        free_kv_pages=6, max_completion_tokens=512,
    )
    assert plan.extra_tail_pages_needed == 0
    assert plan.shared_aligned_pages == 2
    assert plan.tpu_branches_to_run == 4
    with pytest.raises(BufferError):
        coordinator.plan_fork(
            "req", 2048, n=4, temperature=1.0, free_slots=4,
            free_kv_pages=5, max_completion_tokens=512,
        )


@pytest.mark.parametrize("temperature", [0.0, 1e-6, 1e-5])
def test_greedy_n_uses_one_execution_and_reports_only_actual_usage(temperature):
    coordinator = Coordinator()
    plan = coordinator.plan_fork(
        "greedy", 1500, n=8, temperature=temperature, free_slots=1,
        max_completion_tokens=500, free_kv_pages=2,
    )
    assert plan.requested_n == 8
    assert plan.tpu_branches_to_run == len(plan.branch_seeds) == len(plan.branch_session_ids) == 1
    assert plan.greedy_deduplicated
    assert plan.extra_tail_pages_needed == 0

    choices, actual = coordinator.expand_and_format_openai_choices(
        plan, [Outcome(0, "same", "because", completion_tokens=7)]
    )
    assert actual == 7
    assert choices == [
        {
            "index": index,
            "message": {"role": "assistant", "content": "same", "reasoning_content": "because"},
            "finish_reason": "stop",
        }
        for index in range(8)
    ]


def test_stochastic_branch_seeds_are_stable_distinct_and_request_scoped():
    coordinator = Coordinator(max_n_per_request=256)
    args = dict(n=256, temperature=0.4, free_slots=256, free_kv_pages=1024, base_seed=32)
    first = coordinator.plan_fork("request:50", 1024, **args)
    assert first == coordinator.plan_fork("request:50", 1024, **args)
    assert len(set(first.branch_seeds)) == len(set(first.branch_session_ids)) == 256
    assert all(0 <= seed < 2**31 for seed in first.branch_seeds)
    other = coordinator.plan_fork("request:51", 1024, **args)
    assert first.branch_seeds != other.branch_seeds
    assert set(first.branch_session_ids).isdisjoint(other.branch_session_ids)
    assert first.branch_seeds != coordinator.plan_fork(
        "request:50", 1024, **{**args, "base_seed": 33}
    ).branch_seeds
    assert first.branch_seeds[:2] == coordinator.plan_fork(
        "request:50", 1024, **{**args, "n": 2}
    ).branch_seeds


def test_admission_matches_shared_and_private_page_inventory_over_boundaries():
    rng = random.Random(501)
    page_size = 16
    coordinator = Coordinator(page_size=page_size)
    for _ in range(60):
        n, prompt, completion = rng.randint(1, 6), rng.randint(1, 80), rng.randrange(45)
        temperature = rng.choice((0.0, 0.000011, 0.75))
        branches = n if temperature > 1e-5 else 1
        populated_pages = (prompt + completion + page_size - 1) // page_size
        shared = prompt // page_size
        pages = shared + (populated_pages - shared) * branches
        args = dict(n=n, temperature=temperature, free_slots=branches, max_completion_tokens=completion)
        plan = coordinator.plan_fork("request", prompt, free_kv_pages=pages, **args)
        assert plan.shared_aligned_pages == shared
        assert plan.tpu_branches_to_run == branches
        assert plan.extra_tail_pages_needed == (branches - 1 if prompt % page_size else 0)
        with pytest.raises(BufferError):
            coordinator.plan_fork("request", prompt, free_kv_pages=pages - 1, **args)


@pytest.mark.parametrize("prompt,kwargs", [
    (0, {}),
    (-4, {}),
    (16, {"n": 0}),
    (16, {"n": 9}),
    (16, {"temperature": -0.1}),
    (16, {"temperature": float("nan")}),
    (16, {"temperature": float("inf")}),
    (16, {"max_completion_tokens": -1}),
])
def test_invalid_request_never_produces_an_execution_plan(prompt, kwargs):
    with pytest.raises(ValueError):
        Coordinator().plan_fork("invalid", prompt, **kwargs)


def test_final_choices_are_sorted_and_detached_with_actual_tool_call_shape():
    coordinator = Coordinator()
    plan = coordinator.plan_fork("req", 1, n=3, temperature=0.9)
    calls = ({"index": 0, "id": "call-a", "type": "function",
              "function": {"name": "lookup", "arguments": "{}"}},)
    choices, actual = coordinator.expand_and_format_openai_choices(plan, [
        Outcome(2, "third", finish_reason="length", completion_tokens=5),
        Outcome(0, "first", completion_tokens=2),
        Outcome(1, "", tool_calls=calls, finish_reason="tool_calls", completion_tokens=4),
    ])
    assert actual == 11
    assert [choice["index"] for choice in choices] == [0, 1, 2]
    assert [choice["finish_reason"] for choice in choices] == ["stop", "tool_calls", "length"]
    assert choices[1]["message"]["content"] is None
    assert "index" not in choices[1]["message"]["tool_calls"][0]
    choices[1]["message"]["tool_calls"][0]["function"]["name"] = "changed"
    assert calls[0]["index"] == 0 and calls[0]["function"]["name"] == "lookup"


@pytest.mark.parametrize("indices", [(0,), (0, 0), (0, 2), (0, 1, 2), (-1, 0)])
def test_choice_aggregation_rejects_missing_duplicate_and_unknown_branches(indices):
    coordinator = Coordinator()
    plan = coordinator.plan_fork("req", 1, n=2, temperature=1.0)
    with pytest.raises(ValueError):
        coordinator.expand_and_format_openai_choices(plan, [Outcome(i, "x") for i in indices])


def test_sse_indices_follow_stochastic_branch_and_expand_greedy_deltas():
    coordinator = Coordinator()
    delta = {"tool_calls": [{"index": 0, "function": {"arguments": '{"q":'}}]}
    stochastic = coordinator.plan_fork("req", 16, n=3, temperature=0.75)
    assert coordinator.format_openai_delta_choices(stochastic, 2, delta) == [
        {"index": 2, "delta": delta, "finish_reason": None},
    ]
    with pytest.raises(ValueError):
        coordinator.format_openai_delta_choices(stochastic, 3, delta)

    greedy = coordinator.plan_fork("req", 16, n=3, temperature=0.0)
    chunks = coordinator.format_openai_delta_choices(greedy, 0, delta)
    assert [chunk["index"] for chunk in chunks] == [0, 1, 2]
    chunks[0]["delta"]["tool_calls"][0]["function"]["arguments"] = ""
    assert chunks[1]["delta"] == delta
    assert coordinator.format_openai_delta_choices(greedy, 0, {}, finish_reason="tool_calls") == [
        {"index": i, "delta": {}, "finish_reason": "tool_calls"} for i in range(3)
    ]


def test_best_of_n_prioritizes_schema_then_completion_then_confidence_then_index():
    coordinator = Coordinator()
    invalid = Outcome(0, "bad", schema_valid=False, mean_logprob=-0.01)
    clipped = Outcome(1, "cut", finish_reason="length", mean_logprob=-0.02)
    low = Outcome(5, "low", mean_logprob=-1.5)
    high = Outcome(3, "high", mean_logprob=-0.6)
    tie = replace(high, choice_index=2, content="earlier")
    missing = Outcome(4, "unknown")
    nan = Outcome(6, "nonfinite", mean_logprob=float("nan"))
    errored = Outcome(7, "err", finish_reason="error", mean_logprob=-0.001)
    assert coordinator.select_best_candidate([invalid, clipped]) is clipped
    assert coordinator.select_best_candidate([errored, clipped]) is clipped
    assert coordinator.select_best_candidate([invalid, clipped, missing, nan, low]) is low
    assert coordinator.select_best_candidate([tie, low, high, invalid, clipped, missing, nan]) is tie
    assert coordinator.select_best_candidate([high, tie]) is tie
    with pytest.raises(ValueError):
        coordinator.select_best_candidate([])


def test_cython_translates_fork_planner_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(planner.__file__).name
    shutil.copyfile(planner.__file__, source)
    cythonize(
        [Extension("_parallel_fork_beam_planner_test", [str(source)])],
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
