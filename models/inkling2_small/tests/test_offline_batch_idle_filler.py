"""Exercise idle work admission, prefix affinity, and durable batch recovery."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil

import pytest

from models.inkling2_small.serving import offline_batch_idle_filler as batch


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


def request(custom_id, system="shared", user=None):
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": "test-model",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user or custom_id},
            ],
        },
    }


def jsonl(*requests):
    return "\n".join(json.dumps(req) for req in requests) + "\n"


def dispatch(spooler, **changes):
    return spooler.pop_dispatchable_items(**{
        "active_interactive_count": 0,
        "pending_interactive_count": 0,
        "last_interactive_completed_age_s": 0.5,
        "free_slots": 8,
        "free_hbm_ratio": 0.35,
        "memory_state": "normal",
        **changes,
    })


def test_group_key_uses_shared_instructions_tools_and_model_not_request_options():
    body = request("one")["body"]
    body["messages"].insert(1, {"role": "developer", "content": "shared instructions"})
    body["tools"] = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
    key = batch.compute_batch_prefix_group_key(body)
    assert re.fullmatch(r"[0-9a-f]{16}", key)

    same_prefix = {
        **body,
        "messages": [*body["messages"][:-1], {"role": "user", "content": "different question"}],
        "tools": [{"function": {"parameters": {"type": "object"}, "name": "read"}, "type": "function"}],
        "temperature": 0.8,
    }
    assert batch.compute_batch_prefix_group_key(same_prefix) == key
    for changed in (
        {**body, "model": "other-model"},
        {**body, "tools": []},
        {**body, "messages": [body["messages"][0], body["messages"][2]]},
        {**body, "messages": request("one", system="different")["body"]["messages"]},
    ):
        assert batch.compute_batch_prefix_group_key(changed) != key


@pytest.mark.parametrize("reason", [
    {"active_interactive_count": 1},
    {"pending_interactive_count": 1},
    {"last_interactive_completed_age_s": 0.499},
    {"free_hbm_ratio": 0.349},
    {"free_hbm_ratio": float("nan")},
    {"memory_state": "high"},
    {"free_slots": 0},
])
def test_idle_gate_leaves_the_queue_untouched_when_any_requirement_fails(reason):
    spooler = batch.OfflineBatchIdleSpoolerV3(clock=Clock())
    spooler.submit_jsonl_batch(jsonl(request("one")), batch_id="job")
    assert dispatch(spooler, **reason) == ()
    assert spooler.stats()["queued_items"] == 1
    ((job, item),) = dispatch(spooler)
    assert job == "job" and item.custom_id == "one"
    assert item.estimated_prompt_tokens > 0


def test_dispatch_clusters_but_an_older_prefix_is_not_starved_by_a_hot_group():
    def key(label):
        return batch.compute_batch_prefix_group_key(request("sample", label)["body"])

    low_hash, high_hash = sorted(("alpha", "beta"), key=key)
    spooler = batch.OfflineBatchIdleSpoolerV3(max_idle_fill_slots=2)
    spooler.submit_jsonl_batch(jsonl(
        request("old-high", high_hash), request("low-0", low_hash), request("high-1", high_hash),
    ), batch_id="first")
    assert [item.custom_id for _, item in dispatch(spooler, free_slots=1)] == ["old-high"]
    # Continuing arrivals for the just-used group must not jump the waiter's head.
    spooler.submit_jsonl_batch(jsonl(
        request("high-2", high_hash), request("low-1", low_hash),
    ), batch_id="second")
    assert [item.custom_id for _, item in dispatch(spooler)] == ["low-0", "low-1"]
    assert [item.custom_id for _, item in dispatch(spooler)] == ["high-1", "high-2"]
    assert spooler.stats()["last_dispatched_prefix_group"] == key(high_hash)
    spooler.close()


@pytest.mark.parametrize("bad", [
    "not JSON",
    jsonl(request("duplicate"), request("duplicate")),
    jsonl(request("   ")),
    jsonl({**request("bad"), "body": []}),
    jsonl({**request("bad"), "url": "/v1/responses"}),
    jsonl({**request("bad"), "method": "GET"}),
    "\n\n",
])
def test_validation_is_atomic_and_invalid_batches_leave_no_runnable_items(tmp_path, bad):
    spooler = batch.OfflineBatchIdleSpoolerV3(spool_dir=tmp_path)
    with pytest.raises(ValueError):
        spooler.submit_jsonl_batch(bad, batch_id="invalid")
    assert spooler.stats()["total_batches"] == 0
    assert dispatch(spooler) == ()
    spooler.close()


def test_results_are_idempotent_and_exported_in_submission_order():
    clock = Clock()
    spooler = batch.OfflineBatchIdleSpoolerV3(clock=clock)
    summary = spooler.submit_jsonl_batch(jsonl(request("a"), request("b")), batch_id="job")
    assert summary == batch.BatchJobSummaryV3("job", "in_progress", 2, 0, 0, 100.0, None)
    dispatch(spooler)
    clock.now = 120
    first = spooler.record_item_result("job", "b", error="decode failed")
    assert first.status == "in_progress" and first.failed_requests == 1
    assert spooler.record_item_result("job", "b", error="duplicate") == first
    final = spooler.record_item_result("job", "a", response_body={"ok": True})
    assert final == batch.BatchJobSummaryV3("job", "completed", 2, 1, 1, 100.0, 120.0)

    rows = [json.loads(line) for line in spooler.export_results_jsonl("job").splitlines()]
    assert rows == [
        {"custom_id": "a", "response": {"status_code": 200, "body": {"ok": True}}, "error": None},
        {"custom_id": "b", "response": None, "error": {"code": "batch_item_failed", "message": "decode failed"}},
    ]
    with pytest.raises(ValueError, match="already exists"):
        spooler.submit_jsonl_batch(jsonl(request("later")), batch_id="job")
    failed = spooler.submit_jsonl_batch(jsonl(request("failure")))
    assert spooler.record_item_result(failed.batch_id, "failure", error="no output").status == "failed"


def test_restart_requeues_unfinished_leases_but_never_completed_or_cancelled_items(tmp_path):
    old = batch.OfflineBatchIdleSpoolerV3(spool_dir=tmp_path, clock=Clock())
    old.submit_jsonl_batch(jsonl(request("done"), request("retry"), request("queued")), batch_id="job")
    old.submit_jsonl_batch(jsonl(request("cancelled")), batch_id="abandoned")
    old.cancel_batch("abandoned")
    assert [item.custom_id for _, item in dispatch(old, free_slots=2)] == ["done", "retry"]
    old.record_item_result("job", "done", response_body={"saved": True})
    old.close()

    restored = batch.OfflineBatchIdleSpoolerV3(spool_dir=tmp_path, clock=Clock())
    assert [
        (job, item.custom_id) for job, item in dispatch(restored)
    ] == [("job", "retry"), ("job", "queued")]
    assert json.loads(restored.export_results_jsonl("job"))["custom_id"] == "done"
    assert restored.stats()["batches_by_status"]["cancelled"] == 1
    restored.close()


def test_cancel_preserves_finished_items_and_ignores_late_results():
    spooler = batch.OfflineBatchIdleSpoolerV3(clock=Clock())
    spooler.submit_jsonl_batch(jsonl(request("done"), request("running"), request("queued")), batch_id="job")
    dispatch(spooler, free_slots=2)
    spooler.record_item_result("job", "done", response_body={"ok": True})

    cancelled = spooler.cancel_batch("job")
    assert cancelled.status == "cancelled" and cancelled.completed_requests == 1
    assert dispatch(spooler) == ()
    assert spooler.record_item_result("job", "running", response_body={"late": True}) == cancelled
    assert spooler.cancel_batch("job") == cancelled
    assert json.loads(spooler.export_results_jsonl("job"))["custom_id"] == "done"


def test_parallel_dispatch_cannot_lease_the_same_item_twice():
    spooler = batch.OfflineBatchIdleSpoolerV3(max_idle_fill_slots=3)
    spooler.submit_jsonl_batch(jsonl(*(request(str(i)) for i in range(30))), batch_id="job")
    with ThreadPoolExecutor(max_workers=8) as pool:
        leases = list(pool.map(lambda _: dispatch(spooler), range(20)))
    identifiers = [item.custom_id for lease in leases for _, item in lease]
    assert sorted(identifiers) == sorted(str(i) for i in range(30))
    assert max(map(len, leases)) == 3


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = tmp_path / Path(batch.__file__).name
    shutil.copyfile(batch.__file__, source)
    cythonize(
        [str(source)],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    assert source.with_suffix(".c").stat().st_size > 0


def test_spool_has_one_owner_and_closes_operations_cleanly(tmp_path):
    spooler = batch.OfflineBatchIdleSpoolerV3(spool_dir=tmp_path)
    spooler.submit_jsonl_batch(jsonl(request("one")), batch_id="batch")
    assert spooler.get_batch_job("batch").total_requests == 1
    with pytest.raises(RuntimeError, match="already open"):
        batch.OfflineBatchIdleSpoolerV3(spool_dir=tmp_path)
    spooler.close()
    spooler.close()
    snapshot = spooler.stats()
    snapshot["batches_by_status"]["in_progress"] = -1
    assert spooler.stats()["batches_by_status"]["in_progress"] == 1
    operations = (
        lambda: spooler.submit_jsonl_batch("bad"),
        lambda: dispatch(spooler, active_interactive_count=1),
        lambda: spooler.record_item_result("batch", "one"),
        lambda: spooler.cancel_batch("batch"),
        lambda: spooler.export_results_jsonl("batch"),
        lambda: spooler.get_batch_job("batch"),
    )
    for operation in operations:
        with pytest.raises(RuntimeError, match="OfflineBatchIdleSpoolerV3 is closed"):
            operation()
    reopened = batch.OfflineBatchIdleSpoolerV3(spool_dir=tmp_path)
    assert reopened.get_batch_job("batch").status == "in_progress"
    reopened.close()
