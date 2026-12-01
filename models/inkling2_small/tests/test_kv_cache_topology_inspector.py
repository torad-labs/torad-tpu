"""Inspect real cache topology without pinning, matching, or loading pages."""

import json
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from models.inkling2_small.serving import kv_cache_topology_inspector as topology
from models.inkling2_small.serving.nvme_kv_tier import NVMeKVTierV3
from models.inkling2_small.serving.prefix_cache import BoundarySnapshot, V3PagePrefixCache
from models.inkling2_small.serving.radix_subpage_cache import RadixSubPagePrefixTreeV3
from models.inkling2_small.serving.session_parking import TurnAwarePrefixCacheV3
from models.inkling2_small.serving.tiered_kv_manager import KVPage, TieredKVManagerV3


Inspector = topology.KVCacheTopologyInspectorV3
Residency = topology.TierResidencyBreakdown


def test_page_tree_explains_forks_depth_and_pins_without_refreshing_the_cache():
    cache = V3PagePrefixCache(page_size=4)
    root, chain, leaf, other = (bytes([i]) * 32 for i in range(81, 85))
    cache.insert_or_pin_page(None, root, 19, snapshot=BoundarySnapshot(boundary_tokens=4, nbytes=1))
    cache.insert_or_pin_page(root, chain, 21)
    cache.insert_or_pin_page(chain, leaf, 22)
    cache.insert_or_pin_page(root, other, 23, snapshot=BoundarySnapshot(boundary_tokens=8, nbytes=1))
    cache.release_pages([chain, leaf, other])

    def state():
        return cache.stats(), tuple(cache._snapshot_lru), [
            (entry.refcount, entry.last_access) for entry in cache._entries.values()
        ]

    before = state()
    report = Inspector(top_k_branches=2).inspect(prefix_cache=cache)
    assert state() == before
    assert report.tier_residency == Residency(4, 1, 3, 0, 0, 0, 0)
    assert (report.radix_node_count, report.max_prefix_depth_tokens) == (4, 12)
    assert report.branching_degree_histogram == {"leaf": 2, "linear": 1, "fork_2_4": 1, "fork_5_plus": 0}
    pinned, next_hot = report.hot_branches
    assert (pinned.depth_tokens, pinned.child_count, pinned.refcount) == (4, 2, 1)
    assert pinned.is_pinned and pinned.has_boundary_snapshot
    assert next_hot.depth_tokens == 8 and next_hot.child_count == 1 and not next_hot.is_pinned


def test_radix_reports_real_node_count_and_all_branch_degrees():
    tree = RadixSubPagePrefixTreeV3(page_size=4)

    def insert(tokens):
        return tree.insert_branch_point(tokens, boundary_snapshot=BoundarySnapshot(boundary_tokens=len(tokens)))

    insert([11])
    for sibling in range(21, 26):
        insert([11, sibling])
    pinned = insert([11, 21, 31, 41])
    insert([11, 22, 31])
    insert([11, 22, 32])
    second = insert([11, 22])
    tree.lock_node(pinned)
    tree.lock_node(pinned)
    tree.lock_node(second)
    before = tree.stats(), pinned.last_access, second.last_access

    report = Inspector(top_k_branches=3).inspect(radix_tree=tree)
    assert report.radix_node_count == tree.stats()["nodes"] == 10
    assert report.max_prefix_depth_tokens == 4
    assert report.branching_degree_histogram == {"leaf": 6, "linear": 2, "fork_2_4": 1, "fork_5_plus": 1}
    assert [(node.refcount, node.child_count, node.depth_tokens) for node in report.hot_branches] == [
        (2, 0, 4), (1, 2, 2), (0, 5, 1),
    ]
    assert all(re.fullmatch("[0-9a-f]{12}", node.node_digest) for node in report.hot_branches)
    assert (tree.stats(), pinned.last_access, second.last_access) == before


def test_radix_path_digests_do_not_change_on_compressed_edge_split_but_do_change_with_salt():
    tree = RadixSubPagePrefixTreeV3(page_size=4)
    first = tree.insert_branch_point([139876, 239876, 339876], boundary_snapshot=None)
    tree.lock_node(first)
    digest = Inspector(digest_salt=b"one", top_k_branches=1).inspect(radix_tree=tree).hot_branches[0].node_digest
    tree.insert_branch_point([139876, 239876, 439876], boundary_snapshot=None)

    report = Inspector(digest_salt=b"one").inspect(radix_tree=tree)
    assert digest == report.hot_branches[0].node_digest
    assert len({node.node_digest for node in report.hot_branches}) == 3
    changed = Inspector(digest_salt=b"two").inspect(radix_tree=tree)
    assert digest != changed.hot_branches[0].node_digest


def test_attached_radix_is_selected_once_and_empty_attached_radix_falls_back_to_pages():
    cache = TurnAwarePrefixCacheV3(page_size=4, enable_radix_subpage=True)
    cache.commit_completed_turn([1, 2, 3, 4], [19], release_caller_pins=True)
    report = Inspector().inspect(prefix_cache=cache)
    assert report.max_prefix_depth_tokens == 4 and report.radix_node_count == 1
    cache._radix.insert_branch_point([1, 2, 3, 4, 5], boundary_snapshot=None)
    auto = Inspector().inspect(prefix_cache=cache)
    explicit = Inspector().inspect(prefix_cache=cache, radix_tree=cache._radix)
    assert auto == explicit
    assert auto.max_prefix_depth_tokens == 5 and auto.radix_node_count == 2


def test_parked_age_buckets_include_exact_boundaries_without_leaking_prompt_or_session_data():
    now = [0.0]
    cache = TurnAwarePrefixCacheV3(page_size=4, clock=lambda: now[0], compact_snapshots=False)
    private_name = "synthetic-private-system-prompt"
    private_session = "synthetic-private-session-id"
    first_tokens = range(1712021181, 1712021185)
    for slot, age in enumerate([1000, 901, 900, 300, 299, 60, 59]):
        now[0] = 2000 - age
        tokens = [token + 10 * slot for token in first_tokens]
        cache.commit_completed_turn(
            tokens, [400 + slot],
            boundary_snapshot=BoundarySnapshot(swa_state=private_name.encode(), boundary_tokens=4),
            release_caller_pins=True,
        )
    cache.pin_prefix(first_tokens, name=private_name)
    now[0] = 2000
    tables = {private_session: [400, 401, 401, -1], "another-private-session": [401, 402, -1]}
    report = Inspector(clock=lambda: now[0]).inspect(prefix_cache=cache, active_session_page_tables=tables)
    assert report.parked_turn_age_histogram == {"lt_60s": 1, "60s_to_300s": 2, "300s_to_900s": 2, "gt_900s": 2}
    assert report.active_session_shared_page_ratio == pytest.approx(1 / 3)
    assert cache.stats()["parked_turns"] == 7

    payloads = (json.dumps(asdict(report)), topology.format_topology_markdown(report))
    raw_page_hash = cache.compute_page_hashes(first_tokens)[0].hex()
    for output in payloads:
        for private in (private_name, private_session, "another-private-session", "1712021181", raw_page_hash):
            assert private not in output
    assert "33.3%" in payloads[-1]
    assert "DDR5" in payloads[-1] and "NVMe" in payloads[-1]


def _page():
    k = np.zeros((1, 1, 1, 4, 2), dtype=np.int8)
    scales = np.ones((1, 1, 1, 4), dtype=ml_dtypes.bfloat16)
    return KVPage(k=k, v=k, k_scales=scales, v_scales=scales)


def test_exact_tier_intersections_use_hashes_not_slot_ids_and_do_not_touch_lru(tmp_path):
    a, b, c, d, e = (bytes([i]) * 32 for i in range(81, 86))
    cache = V3PagePrefixCache(page_size=4)
    cache.insert_or_pin_page(None, a, 47)
    cache.insert_or_pin_page(None, e, 48)
    cache.release_pages([e])
    page = _page()

    with NVMeKVTierV3(tmp_path) as disk, TieredKVManagerV3(
        num_chips=1, num_layers=1, num_kv_heads=1, page_size=4, head_dim=2,
        max_hbm_pages=8, max_host_pages=8, use_pinned_host=False, nvme_tier=disk,
    ) as manager:
        manager.insert_page(a, page)
        manager.insert_page(b, page)
        manager.insert_page(c, page, pinned=True)
        manager.insert_page(e, page)
        manager.mirror_page_async(a)
        manager.flush_d2h()
        assert manager.demote_to_host(b) and manager.demote_to_host(e)
        for digest in (b, c, d):
            disk.put_page(digest, page)

        def state():
            return manager.stats(), [
                (entry.last_access, entry.refcount) for entry in manager._entries.values()
            ], disk.stats(), [row["last_access"] for row in disk._index.values()]

        before = state()
        report = Inspector().inspect(prefix_cache=cache, tiered_kv=manager)
        assert report.tier_residency == Residency(3, 2, 1, 3, 3, 2, 1)
        manager_only = Inspector().inspect(tiered_kv=manager, nvme_tier=disk)
        assert manager_only.tier_residency == Residency(2, 1, 1, 3, 3, 1, 1)
        assert Inspector().inspect(nvme_tier=disk).tier_residency == Residency(0, 0, 0, 0, 3, 0, 0)
        assert state() == before


def test_deep_page_chain_does_not_need_recursive_walk_or_disclose_page_hashes():
    cache = V3PagePrefixCache(page_size=4)
    parent = None
    for index in range(1200):
        child = index.to_bytes(32, "little")
        cache.insert_or_pin_page(parent, child, index)
        parent = child
    report = Inspector(top_k_branches=0).inspect(prefix_cache=cache)
    assert (report.radix_node_count, report.max_prefix_depth_tokens) == (1200, 4800)
    assert report.branching_degree_histogram["linear"] == 1199
    assert report.hot_branches == ()


@pytest.mark.parametrize("tables,expected", [
    (None, 0.0), ({"private": [-1, -1]}, 0.0), ({"private": [0, 0]}, 0.0),
    ({"a": [0, 0, -1], "b": [0, -1]}, 1.0),
])
def test_empty_cache_and_sharing_count_distinct_sessions_and_allocations(tables, expected):
    report = Inspector().inspect(active_session_page_tables=tables)
    assert report.tier_residency == Residency(0, 0, 0, 0, 0, 0, 0)
    assert report.radix_node_count == 0
    assert report.max_prefix_depth_tokens == 0
    assert not any(report.branching_degree_histogram.values())
    assert not any(report.parked_turn_age_histogram.values())
    assert report.active_session_shared_page_ratio == expected
    assert report.hot_branches == ()


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "kv_cache_topology_inspector.c"
    completed = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(topology.__file__)),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
