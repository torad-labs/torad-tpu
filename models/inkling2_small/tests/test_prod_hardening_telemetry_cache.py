from concurrent.futures import ThreadPoolExecutor
import json
import re
from threading import Event

import pytest

from models.inkling2_small.serving import memory_pressure_governor as pressure
from models.inkling2_small.serving.compact_snapshot_and_autopin import CompactBoundarySnapshotV3
from models.inkling2_small.serving import radix_subpage_cache as radix
from models.inkling2_small.serving import request_admission_token_estimator as admission
from models.inkling2_small.serving.compile_cache_manifest import (
    ABIEnvironmentSpec, build_expected_serving_shape_matrix,
)
from models.inkling2_small.serving.multi_replica_kv_directory import ReplicaKVDigestV3
from models.inkling2_small.serving.prometheus_fleet_exporter import merge_prometheus_text_blocks
from models.inkling2_small.serving.slo_telemetry import RollingSLORecorderV3
from models.inkling2_small.serving.warmup_planner import build_tiered_warmup_plan
from models.inkling2_small.tests.test_compact_snapshot_and_autopin import arrays_equal, make_boundary_snapshot
from models.inkling2_small.tests.test_radix_subpage_cache import _boundary_snapshot, _tail_snapshot


def test_scrape_quotes_tenant_and_replica_once():
    identity = 'worker"\\\nwest'
    rec = RollingSLORecorderV3()
    rec.record_request(tenant_id=identity, ttft_ms=1, tpot_ms=1)
    merged = merge_prometheus_text_blocks({identity: rec.render_prometheus()})
    quoted = r'"worker\"\\\nwest"'
    assert f'inkling_tenant_requests{{tenant={quoted},replica={quoted}}} 1.0' in merged


def test_rates_and_durations_cannot_be_negative_or_invent_elapsed_time():
    rec = RollingSLORecorderV3(clock=lambda: 1)
    rec.record_request(ttft_ms=-1, tpot_ms=-2, max_itl_ms=-3, completion_tokens=1)
    snap = rec.snapshot()
    assert [snap[k]["min"] for k in ("ttft_ms", "tpot_ms", "max_itl_ms")] == [0, 0, 0]
    assert snap["goodput"]["tokens_per_sec"] == 0


def test_large_replica_exports_a_bounded_readable_digest():
    keys = (i.to_bytes(4, "big") for i in range(50_000))
    digest = ReplicaKVDigestV3.from_page_hashes("r", keys)
    wire = digest.to_dict()
    assert wire["truncated"] and 0 < wire["page_count"] < 50_000
    assert len(wire["bitset_b64"]) <= 65_536
    restored = ReplicaKVDigestV3.from_dict(wire)
    assert all(restored.might_contain(i.to_bytes(4, "big")) for i in (0, digest.page_count - 1))
    assert not ReplicaKVDigestV3.from_page_hashes("r", [b"x"] * 100).truncated


def test_large_message_bounds_and_schema_sizes_remain_exact():
    text = "!" * 32767 + " A" + (" b Z. λ 中 🧪\x00\n\\\"" * 13000)
    expected = 6 + max((len(text.encode()) + 45) // 46, len(re.findall(r" [A-Za-z]", text)))
    result = admission.PreTokenizationContextGuardV3().estimate([{"role": "user", "content": text}])
    assert result.strict_lower_bound_tokens == expected
    assert admission._json_size(text) == len(json.dumps(text, ensure_ascii=False).encode())


@pytest.mark.parametrize("depth", [0, 7])
def test_400_page_manifest_exactly_describes_default_decode_warmup(depth):
    abi = ABIEnvironmentSpec("test", 4, "hybrid", "wire", True, depth, 400, "")
    plan = build_tiered_warmup_plan(max_context=409600)
    matrix = build_expected_serving_shape_matrix(abi)
    assert len({s.shape_digest(abi) for s in matrix}) == len(matrix)
    for name, tier in (("essential", plan.essential), ("background", plan.secondary)):
        expected = {
            ("plain_decode" if not depth or s.plain else "dspark_decode",
             s.batch_size, s.stochastic_mode, s.shared_prefix)
            for s in tier.decode if depth or not s.plain
        }
        actual = {(s.program_kind, s.batch_bucket, s.stochastic_mode, s.shared_prefix)
                  for s in matrix if s.program_kind.endswith("_decode") and s.tier == name}
        assert actual == expected
    assert all(s.page_bucket == 400 for s in matrix if s.program_kind != "prefill_commit")


def test_missing_counters_cannot_mask_other_pressure_axes():
    sample = pressure.MemoryTelemetrySample(1, float("nan"), 0, 0, 0, 0, vma_count=99, max_map_count=100)
    directive = pressure.UnifiedMemoryPressureGovernorV3().evaluate(sample)
    assert (directive.dominant_axis, directive.peak_utilization) == ("vma", 0.99)
    assert directive.proactive_hbm_evict_pages == 0


def test_unreadable_proc_fields_are_independent(tmp_path, monkeypatch):
    (tmp_path / "meminfo").write_bytes(b"\xff\nMemTotal: 12 kB\n")
    def proc_open(path, *args, **kwargs):
        if path.endswith("maps"):
            raise PermissionError(path)
        return (tmp_path / path.rsplit("/", 1)[-1]).open(*args, **kwargs)
    monkeypatch.setattr(pressure.sys, "platform", "linux")
    monkeypatch.setattr(pressure, "open", proc_open, raising=False)
    assert pressure.probe_linux_host_memory_and_vmas() == {
        "host_mem_total_bytes": 12 * 1024, "host_mem_available_bytes": None,
        "vma_count": None, "max_map_count": None,
    }


def test_eviction_keeps_pinned_descendant_reachable_and_accounted():
    tree = radix.RadixSubPagePrefixTreeV3(page_size=1)
    leaf = tree.insert_branch_point([1, 2], boundary_snapshot=_boundary_snapshot(2))
    with tree.locked(leaf):
        tree.max_nodes = 1
        tree.insert_branch_point([1], boundary_snapshot=_boundary_snapshot(1))
        assert tree.match_longest_resumable([1, 2, 3]).node is leaf
        assert tree.stats()["total_bytes"] == sum(n.nbytes for n in tree._iter_nodes())


def test_separate_tail_boundary_counts_towards_budget():
    tree = radix.RadixSubPagePrefixTreeV3(page_size=2)
    tail = _tail_snapshot(2, 3)
    node = tree.insert_branch_point([1, 2, 3], boundary_snapshot=tail.boundary_snapshot, tail_snapshot=tail)
    first = node.nbytes
    node = tree.insert_branch_point([1, 2, 3], boundary_snapshot=_boundary_snapshot(3), tail_snapshot=tail)
    assert node.nbytes - first == tail.boundary_snapshot.nbytes


def test_snapshot_lookup_does_not_hold_tree_lock_during_inflate(monkeypatch):
    # The tree stores a snapshot compactly only when that is strictly smaller. `_boundary_snapshot`
    # is fully occupied 2x2 data, which cannot shrink and is kept as is, so there is nothing to inflate.
    # This one holds a single occupied slot per ring, so the tree really keeps the compact form.
    # D=16 keeps head_dim distinct from every ring width, which the fixture needs to zero the right axis.
    original = make_boundary_snapshot(boundary=1, size={"D": 16})
    tree = radix.RadixSubPagePrefixTreeV3(page_size=1, compact_min_bytes=0)
    node = tree.insert_branch_point([1], boundary_snapshot=original)
    assert isinstance(node.boundary_snapshot, CompactBoundarySnapshotV3)
    assert node.boundary_snapshot.nbytes < original.nbytes
    entered, resume = Event(), Event()
    decompress = radix.decompress_boundary_snapshot
    def paused(blob):
        entered.set()
        assert resume.wait(5)
        return decompress(blob)
    monkeypatch.setattr(radix, "decompress_boundary_snapshot", paused)
    with ThreadPoolExecutor(max_workers=2) as workers:
        pending = workers.submit(tree.match_longest_resumable, [1, 2])
        try:
            assert entered.wait(5)
            assert workers.submit(tree.stats).result(timeout=1)["hits"] == 1
        finally:
            resume.set()
        restored = pending.result().boundary_snapshot
    assert restored.boundary_tokens == 1
    assert all(arrays_equal(a, b) for a, b in zip(original.swa_state, restored.swa_state))
    assert all(arrays_equal(a, b) for a, b in zip(original.conv_state, restored.conv_state))
    assert all(arrays_equal(a, b) for a, b in zip(original.dspark_state, restored.dspark_state))


def test_tool_argument_whitespace_cannot_weaken_future_admission():
    guard = admission.PreTokenizationContextGuardV3(max_context=100)
    messages = [{"role": "user", "content": "x" * (46 * 94)}]
    before = guard.estimate(messages)
    inflated = [{"role": "assistant", "tool_calls": [
        {"function": {"name": "f", "arguments": '{"a":' + " " * 32_768 + '1}'}},
    ]}]
    guard.observe_actual_encoding(guard.estimate(inflated), actual_tokens=40)
    after = guard.estimate(messages)
    assert after.strict_lower_bound_tokens == before.strict_lower_bound_tokens == 100
    assert after.guaranteed_over_context


def test_custom_essential_batches_select_essential_and_secondary_top_p_shapes():
    plan = build_tiered_warmup_plan(decode_batches=(2, 4, 8), essential_decode_batches=(2,))
    assert [s.batch_size for s in plan.essential.decode if s.stochastic_mode == "full_vocab"] == [2]
    assert [s.batch_size for s in plan.essential.decode if s.stochastic_mode == "top_p"] == [2]
    # Non-essential reachable batches warm top_p in the background.
    assert [s.batch_size for s in plan.secondary.decode
            if s.stochastic_mode == "top_p" and not s.plain] == [4, 8]


def test_empty_tenant_keeps_label_on_every_per_tenant_summary():
    recorder = RollingSLORecorderV3()
    recorder.record_request(tenant_id="", ttft_ms=1, tpot_ms=1)
    text = recorder.render_prometheus()
    for suffix in ("p50", "p95", "p99", "mean"):
        assert f'inkling_tenant_ttft_ms_{suffix}{{tenant=""}} 1.0\n' in text
