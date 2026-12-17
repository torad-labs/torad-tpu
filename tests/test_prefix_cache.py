"""Unit tests for the Page-Aligned (1024-token) Prefix Cache (`v3_prefix_cache.py`)."""

from collections import namedtuple
import threading
import numpy as np
import pytest

from torad_tpu.cache.prefix.pages import (
    BoundarySnapshot,
    PrefixCacheEntry,
    PrefixMatch,
    V3PagePrefixCache,
    V3_PREFIX_PAGE_SIZE,
    compute_page_hashes,
    copy_payload_to_host,
    estimate_payload_nbytes,
    hash_page,
)


def _make_tokens(seed: int, length: int) -> list[int]:
    rng = np.random.default_rng(seed)
    return rng.integers(1, 131_072, size=length, dtype=np.int32).tolist()


def _make_snapshot(
    boundary_tokens: int,
    *,
    tag: int = 0,
    nbytes: int = 0,
    with_arrays: bool = False,
) -> BoundarySnapshot:
    if with_arrays:
        swa = (
            np.full((2, 4, 8), tag, dtype=np.int8),        # 64 B
            np.full((2, 4, 8), tag + 1, dtype=np.int8),    # 64 B
            np.arange(16, dtype=np.int32) + tag,           # 64 B
        )
        conv = {
            "conv_k": np.full((4, 3, 8), float(tag), dtype=np.float16),  # 192 B
            "conv_v": np.full((4, 3, 8), float(tag), dtype=np.float16),  # 192 B
        }
        dspark = (
            np.full((2, 8), float(tag), dtype=np.float16),  # 32 B
            np.arange(8, dtype=np.int32),                   # 32 B
        )
        return BoundarySnapshot(
            swa_state=swa,
            conv_state=conv,
            dspark_state=dspark,
            boundary_tokens=boundary_tokens,
            nbytes=nbytes,
        )
    return BoundarySnapshot(
        swa_state=("swa", tag),
        conv_state=("conv", tag),
        dspark_state=("dspark", tag),
        boundary_tokens=boundary_tokens,
        nbytes=nbytes if nbytes > 0 else 1024,
    )


def _insert_chain(
    cache: V3PagePrefixCache,
    hashes: list[bytes],
    phys_pages: list[int],
    *,
    snapshot_pages: set[int] | None = None,
    snap_nbytes: int = 1024,
) -> dict[int, BoundarySnapshot]:
    """Helper to insert a contiguous chain of pages and optionally attach snapshots."""
    assert len(hashes) == len(phys_pages)
    snaps: dict[int, BoundarySnapshot] = {}
    parent: bytes | None = None
    for idx, (h, pid) in enumerate(zip(hashes, phys_pages)):
        snap = None
        if snapshot_pages is None or idx in snapshot_pages:
            snap = _make_snapshot(
                (idx + 1) * cache.page_size,
                tag=pid,
                nbytes=snap_nbytes,
            )
            snaps[idx] = snap
        canonical_pid, _ = cache.insert_or_pin_page(parent, h, pid, snapshot=snap)
        assert canonical_pid >= 0
        parent = h
    return snaps


# ---------------------------------------------------------------------------
# 1. Hashing & BoundarySnapshot basics
# ---------------------------------------------------------------------------
def test_compute_page_hashes_deterministic_and_chained():
    cache = V3PagePrefixCache(page_size=V3_PREFIX_PAGE_SIZE)
    assert cache.compute_page_hashes([]) == []
    assert cache.compute_page_hashes(_make_tokens(1, 1023)) == []

    toks = _make_tokens(42, 3 * 1024 + 500)
    hashes_list = cache.compute_page_hashes(toks)
    hashes_np_i32 = cache.compute_page_hashes(np.asarray(toks, dtype=np.int32))
    hashes_np_i64 = cache.compute_page_hashes(np.asarray(toks, dtype=np.int64))
    hashes_tuple = cache.compute_page_hashes(tuple(toks))

    assert len(hashes_list) == 3
    assert all(isinstance(h, bytes) and len(h) == 32 for h in hashes_list)
    assert hashes_list == hashes_np_i32 == hashes_np_i64 == hashes_tuple

    # Verify step-by-step chaining with hash_page()
    h0 = hash_page(None, toks[0:1024])
    h1 = hash_page(h0, toks[1024:2048])
    h2 = hash_page(h1, toks[2048:3072])
    assert hashes_list == [h0, h1, h2]

    # Flipping 1 token in page 0 changes ALL subsequent page hashes (chain integrity)
    toks_flip0 = list(toks)
    toks_flip0[7] ^= 1
    h_flip0 = cache.compute_page_hashes(toks_flip0)
    assert h_flip0[0] != hashes_list[0]
    assert h_flip0[1] != hashes_list[1]
    assert h_flip0[2] != hashes_list[2]

    # Flipping 1 token in page 2 preserves pages 0 and 1, changes only page 2
    toks_flip2 = list(toks)
    toks_flip2[2048 + 511] ^= 1
    h_flip2 = cache.compute_page_hashes(toks_flip2)
    assert h_flip2[0] == hashes_list[0]
    assert h_flip2[1] == hashes_list[1]
    assert h_flip2[2] != hashes_list[2]


def test_boundary_snapshot_nbytes_and_host_copy():
    snap = _make_snapshot(1024, tag=3, with_arrays=True)
    # 64 + 64 + 64 (swa) + 192 + 192 (conv) + 32 + 32 (dspark) = 640 bytes
    assert snap.nbytes == 640
    assert snap.boundary_tokens == 1024

    # NamedTuple + nested dict deep copy isolates snapshot from subsequent source mutations
    SlotTuple = namedtuple("SlotTuple", ["k_ring", "v_ring"])
    src_k = np.arange(16, dtype=np.int8)
    src_v = np.arange(16, 32, dtype=np.int8)
    src_conv = {"k": np.ones((2, 3), dtype=np.float32)}
    copied = BoundarySnapshot.from_host_copy(
        boundary_tokens=2048,
        swa_state=SlotTuple(src_k, src_v),
        conv_state=src_conv,
    )
    assert isinstance(copied.swa_state, SlotTuple)
    assert copied.nbytes == 16 + 16 + 24

    # Mutate source buffers -> snapshot must remain unchanged
    src_k[:] = -1
    src_conv["k"][:] = 999.0
    assert np.array_equal(copied.swa_state.k_ring, np.arange(16, dtype=np.int8))
    assert np.array_equal(copied.conv_state["k"], np.ones((2, 3), dtype=np.float32))

    # Cyclic container does not infinite-loop in estimate_payload_nbytes
    cyc: dict[str, object] = {"a": np.zeros(10, dtype=np.uint8)}
    cyc["self"] = cyc
    assert estimate_payload_nbytes(cyc) == 10
    assert copy_payload_to_host(None) is None


# ---------------------------------------------------------------------------
# 2. Exact Multi-Turn Hit/Miss & len(tokens) - 1 Cap
# ---------------------------------------------------------------------------
def test_multi_turn_hits_and_never_leaves_zero_suffix_tokens():
    cache = V3PagePrefixCache(page_size=1024)
    tokens = _make_tokens(100, 3 * 1024 + 50)
    hashes = cache.compute_page_hashes(tokens)
    assert len(hashes) == 3

    # Cold miss on empty cache
    m0 = cache.match_prefix(tokens)
    assert m0 == PrefixMatch(0, 0, [], [], None, first_diverging_page=0)
    assert cache.stats()["hits"] == 0
    assert cache.stats()["misses"] == 1

    # Short prompt misses cleanly
    assert cache.match_prefix([]) == PrefixMatch(0, 0, [], [], None)
    assert cache.match_prefix(tokens[:1]) == PrefixMatch(0, 0, [], [], None)
    assert cache.match_prefix(tokens[:1023]) == PrefixMatch(0, 0, [], [], None)

    # Populate pages 0, 1, 2 with snapshots on all three boundaries
    snaps = _insert_chain(cache, hashes, [11, 12, 13], snapshot_pages={0, 1, 2})
    cache.release_pages(hashes)

    # CRITICAL: exact 1024-token prompt MUST NOT match page 0 (would leave 0 suffix tokens!)
    m_1024 = cache.match_prefix(tokens[:1024])
    assert m_1024.matched_pages == 0
    assert m_1024.matched_tokens == 0
    assert m_1024.snapshot is None
    assert cache.pinned_page_count == 0

    # 1025-token prompt matches page 0 (1024 tokens), leaving 1 suffix token!
    m_1025 = cache.match_prefix(tokens[:1025])
    assert m_1025.matched_pages == 1
    assert m_1025.matched_tokens == 1024
    assert m_1025.page_hashes == hashes[:1]
    assert m_1025.phys_pages == [11]
    assert m_1025.snapshot is snaps[0]
    assert cache.get_entry(hashes[0]).refcount == 1
    cache.release_pages(m_1025.page_hashes)

    # CRITICAL: exact 2048-token prompt caps at 1 page (1024 tokens), leaving 1024 suffix tokens!
    m_2048 = cache.match_prefix(tokens[:2048])
    assert m_2048.matched_pages == 1
    assert m_2048.matched_tokens == 1024
    assert m_2048.phys_pages == [11]
    assert m_2048.snapshot is snaps[0]
    cache.release_pages(m_2048.page_hashes)

    # 2049-token prompt matches pages 0..1 (2048 tokens), leaving 1 suffix token!
    m_2049 = cache.match_prefix(tokens[:2049])
    assert m_2049.matched_pages == 2
    assert m_2049.matched_tokens == 2048
    assert m_2049.phys_pages == [11, 12]
    assert m_2049.snapshot is snaps[1]
    cache.release_pages(m_2049.page_hashes)

    # CRITICAL: exact 3072-token prompt caps at 2 pages (2048 tokens)!
    m_3072 = cache.match_prefix(tokens[:3072])
    assert m_3072.matched_pages == 2
    assert m_3072.matched_tokens == 2048
    assert m_3072.phys_pages == [11, 12]
    assert m_3072.snapshot is snaps[1]
    cache.release_pages(m_3072.page_hashes)

    # 3073-token prompt matches all 3 pages (3072 tokens), leaving 1 suffix token!
    m_3073 = cache.match_prefix(tokens[:3073])
    assert m_3073.matched_pages == 3
    assert m_3073.matched_tokens == 3072
    assert m_3073.page_hashes == hashes
    assert m_3073.phys_pages == [11, 12, 13]
    assert m_3073.snapshot is snaps[2]
    cache.release_pages(m_3073.page_hashes)

    # Multi-turn growth: Turn 2 adds 2 more full pages + 17 suffix tokens
    turn2_tokens = tokens + _make_tokens(200, 2 * 1024 + 17)
    turn2_hashes = cache.compute_page_hashes(turn2_tokens)
    assert turn2_hashes[:3] == hashes
    assert len(turn2_hashes) == 5

    m_t2 = cache.match_prefix(turn2_tokens)
    assert m_t2.matched_pages == 3
    assert m_t2.phys_pages == [11, 12, 13]
    # Prefill pages 3 and 4 on top of pinned pages 0..2
    snap3 = _make_snapshot(4 * 1024, tag=14)
    snap4 = _make_snapshot(5 * 1024, tag=15)
    p3, dedup3 = cache.insert_or_pin_page(turn2_hashes[2], turn2_hashes[3], 14, snapshot=snap3)
    p4, dedup4 = cache.insert_or_pin_page(turn2_hashes[3], turn2_hashes[4], 15, snapshot=snap4)
    assert (p3, dedup3) == (14, False)
    assert (p4, dedup4) == (15, False)
    cache.release_pages(turn2_hashes)
    assert cache.pinned_page_count == 0

    # Turn 3 hits all 5 pages immediately!
    turn3_tokens = turn2_tokens + _make_tokens(300, 32)
    m_t3 = cache.match_prefix(turn3_tokens)
    assert m_t3.matched_pages == 5
    assert m_t3.matched_tokens == 5 * 1024
    assert m_t3.phys_pages == [11, 12, 13, 14, 15]
    assert m_t3.snapshot is snap4
    cache.release_pages(m_t3.page_hashes)


# ---------------------------------------------------------------------------
# 3. Divergent Prompts Sharing a 3-Page (3,072-Token) System Prompt Prefix
# ---------------------------------------------------------------------------
def test_divergent_prompts_share_3_page_system_prompt():
    cache = V3PagePrefixCache(page_size=1024)
    sys_prompt = _make_tokens(777, 3 * 1024)  # 3 full pages = 3,072 tokens
    prompt_a = sys_prompt + _make_tokens(801, 1024 + 40)
    prompt_b = sys_prompt + _make_tokens(802, 1024 + 65)

    hashes_a = cache.compute_page_hashes(prompt_a)
    hashes_b = cache.compute_page_hashes(prompt_b)
    assert len(hashes_a) == 4 and len(hashes_b) == 4
    assert hashes_a[:3] == hashes_b[:3]
    assert hashes_a[3] != hashes_b[3]

    # Session A prefills system prompt (pages 0..2) + branch A (page 3A) and stays ACTIVE!
    snaps_a = _insert_chain(cache, hashes_a, [1, 2, 3, 4], snapshot_pages={2, 3})

    # Concurrent Session B arrives while Session A is still active
    match_b = cache.match_prefix(prompt_b)
    assert match_b.matched_pages == 3
    assert match_b.matched_tokens == 3072
    assert match_b.phys_pages == [1, 2, 3]
    assert match_b.page_hashes == hashes_a[:3]
    assert match_b.snapshot is snaps_a[2]

    # Shared prefix pages 0..2 are pinned by BOTH sessions (refcount == 2); page 3A only by A (1)
    for h in hashes_a[:3]:
        assert cache.get_entry(h).refcount == 2
    assert cache.get_entry(hashes_a[3]).refcount == 1

    # Session B prefills divergent page 3B
    snap_3b = _make_snapshot(4096, tag=5)
    pid_3b, dedup_3b = cache.insert_or_pin_page(hashes_b[2], hashes_b[3], 5, snapshot=snap_3b)
    assert (pid_3b, dedup_3b) == (5, False)

    # Page 2 now branches to BOTH 3A and 3B
    entry_p2 = cache.get_entry(hashes_a[2])
    assert entry_p2 is not None
    assert entry_p2.children == {hashes_a[3], hashes_b[3]}

    # Close both sessions
    cache.release_pages(hashes_a)
    cache.release_pages(hashes_b)
    assert cache.pinned_page_count == 0

    # Follow-up turns on each branch share phys_pages[0:3] and diverge cleanly at page 3!
    m_a2 = cache.match_prefix(prompt_a + [999])
    m_b2 = cache.match_prefix(prompt_b + [888])
    assert m_a2.phys_pages[:3] == m_b2.phys_pages[:3] == [1, 2, 3]
    assert m_a2.phys_pages[3] == 4
    assert m_b2.phys_pages[3] == 5
    assert m_a2.snapshot is snaps_a[3]
    assert m_b2.snapshot is snap_3b
    cache.release_pages(m_a2.page_hashes)
    cache.release_pages(m_b2.page_hashes)


# ---------------------------------------------------------------------------
# 4. Snapshot-Aware Longest Match
# ---------------------------------------------------------------------------
def test_snapshot_aware_longest_match():
    cache = V3PagePrefixCache(page_size=1024)
    tokens = _make_tokens(500, 4 * 1024 + 25)
    hashes = cache.compute_page_hashes(tokens)
    assert len(hashes) == 4

    # Case 1: Pages 0..3 all cached, ONLY page 2 has a snapshot (page 3 has NO snapshot)
    snaps = _insert_chain(cache, hashes, [20, 21, 22, 23], snapshot_pages={2})
    cache.release_pages(hashes)

    # Prompt covering all 4 pages MUST stop at page 2 (3072 tokens) and NOT pin page 3!
    m = cache.match_prefix(tokens)
    assert m.matched_pages == 3
    assert m.matched_tokens == 3072
    assert m.page_hashes == hashes[:3]
    assert m.phys_pages == [20, 21, 22]
    assert m.snapshot is snaps[2]
    assert cache.get_entry(hashes[0]).refcount == 1
    assert cache.get_entry(hashes[1]).refcount == 1
    assert cache.get_entry(hashes[2]).refcount == 1
    assert cache.get_entry(hashes[3]).refcount == 0
    cache.release_pages(m.page_hashes)

    # Prompt of 2,500 tokens (max_match_pages=2 -> pages 0, 1) has NO snapshot on 0 or 1 -> MISS!
    m_short = cache.match_prefix(tokens[: 2 * 1024 + 452])
    assert m_short.matched_pages == 0
    assert m_short.matched_tokens == 0
    assert m_short.snapshot is None
    assert cache.pinned_page_count == 0

    # Attach snapshot to page 0 via set_snapshot -> now 2,500-token prompt matches page 0!
    snap0 = _make_snapshot(1024, tag=20)
    assert cache.set_snapshot(hashes[0], snap0) is True
    m_short2 = cache.match_prefix(tokens[: 2 * 1024 + 452])
    assert m_short2.matched_pages == 1
    assert m_short2.matched_tokens == 1024
    assert m_short2.phys_pages == [20]
    assert m_short2.snapshot is snap0
    cache.release_pages(m_short2.page_hashes)

    # Full prompt still leaps past snapshot-less page 1 to page 2 (and stops before snapshot-less page 3)
    m_full = cache.match_prefix(tokens)
    assert m_full.matched_pages == 3
    assert m_full.snapshot is snaps[2]
    cache.release_pages(m_full.page_hashes)

    # Case 2: Cache with pages present but ZERO snapshots anywhere -> always misses!
    cache_no_snap = V3PagePrefixCache(page_size=1024)
    _insert_chain(cache_no_snap, hashes, [1, 2, 3, 4], snapshot_pages=set())
    cache_no_snap.release_pages(hashes)
    assert cache_no_snap.cached_page_count == 4
    assert cache_no_snap.cached_snapshot_count == 0
    m_none = cache_no_snap.match_prefix(tokens)
    assert m_none == PrefixMatch(0, 0, [], [], None, first_diverging_page=4)
    assert cache_no_snap.pinned_page_count == 0


# ---------------------------------------------------------------------------
# 5. Duplicate Page Deduplication (`insert_or_pin_page`)
# ---------------------------------------------------------------------------
def test_duplicate_page_deduplication():
    cache = V3PagePrefixCache(page_size=1024)
    tokens = _make_tokens(999, 2 * 1024 + 10)
    h0, h1 = cache.compute_page_hashes(tokens)

    # Session A inserts page 0 without a snapshot
    pid_a0, dedup_a0 = cache.insert_or_pin_page(None, h0, 100, snapshot=None)
    assert (pid_a0, dedup_a0) == (100, False)
    assert cache.get_entry(h0).refcount == 1
    assert cache.get_entry(h0).snapshot is None

    # Concurrent Session B prefills identical page 0 into phys_page=200 with a snapshot
    snap0 = _make_snapshot(1024, tag=100)
    pid_b0, dedup_b0 = cache.insert_or_pin_page(None, h0, 200, snapshot=snap0)
    assert (pid_b0, dedup_b0) == (100, True)  # Caller recycles phys_page 200!
    assert cache.get_entry(h0).refcount == 2
    assert cache.get_entry(h0).snapshot is snap0
    assert cache.stats()["deduped_inserts"] == 1

    # Session C also deduplicates onto page 0 with a second snapshot -> existing snapshot preserved!
    snap0_alt = _make_snapshot(1024, tag=300)
    pid_c0, dedup_c0 = cache.insert_or_pin_page(None, h0, 300, snapshot=snap0_alt)
    assert (pid_c0, dedup_c0) == (100, True)
    assert cache.get_entry(h0).refcount == 3
    assert cache.get_entry(h0).snapshot is snap0

    # Because 200 was NOT consumed by the cache, it can immediately be reused for page 1!
    snap1 = _make_snapshot(2048, tag=200)
    pid_b1, dedup_b1 = cache.insert_or_pin_page(h0, h1, 200, snapshot=snap1)
    assert (pid_b1, dedup_b1) == (200, False)
    assert cache.cached_page_count == 2

    # Inserting a new page_hash with an already-owned phys_page fails loudly
    other_h = hash_page(None, _make_tokens(1234, 1024))
    with pytest.raises(ValueError, match="already mapped"):
        cache.insert_or_pin_page(None, other_h, 100)

    # Inserting a child with a missing parent_hash fails loudly
    missing_parent = b"\xab" * 32
    with pytest.raises(KeyError, match="Parent page_hash"):
        cache.insert_or_pin_page(missing_parent, other_h, 555)

    # Releasing all pins drops refcounts cleanly to 0
    cache.release_pages([h0, h0, h0, h1])
    assert cache.pinned_page_count == 0


# ---------------------------------------------------------------------------
# 6. Leaf-First LRU Eviction Respecting `refcount > 0` Pins
# ---------------------------------------------------------------------------
def test_leaf_first_lru_eviction_respects_pins():
    now = [10.0]

    def fake_clock() -> float:
        now[0] += 1.0
        return now[0]

    cache = V3PagePrefixCache(page_size=1024, clock=fake_clock)

    # Branch A (oldest): A0(1) -> A1(2) -> A2(3)
    ha = cache.compute_page_hashes(_make_tokens(1, 3 * 1024))
    _insert_chain(cache, ha, [1, 2, 3], snapshot_pages={0, 1, 2}, snap_nbytes=512)
    cache.release_pages(ha)

    # Branch B (newer): B0(4) -> B1(5)
    hb = cache.compute_page_hashes(_make_tokens(2, 2 * 1024))
    _insert_chain(cache, hb, [4, 5], snapshot_pages={1}, snap_nbytes=512)
    cache.release_pages(hb)

    # Branch C (ACTIVE / PINNED): C0(6) -> C1(7) (NOT released!)
    hc = cache.compute_page_hashes(_make_tokens(3, 2 * 1024))
    _insert_chain(cache, hc, [6, 7], snapshot_pages={1}, snap_nbytes=512)

    # Shared Branch D: D0(8) -> D1_active(9, pinned!) and D0(8) -> D2_idle(10, unpinned!)
    d_root = _make_tokens(4, 1024)
    hd_active = cache.compute_page_hashes(d_root + _make_tokens(5, 1024))
    hd_idle = cache.compute_page_hashes(d_root + _make_tokens(6, 1024))
    assert hd_active[0] == hd_idle[0]
    _insert_chain(cache, hd_active, [8, 9], snapshot_pages={0, 1}, snap_nbytes=512)
    # Branch D2 shares D0 (refcount on D0 becomes 2) and adds D2_idle(10), then closes!
    p_d0, dedup_d0 = cache.insert_or_pin_page(None, hd_idle[0], 999)
    assert (p_d0, dedup_d0) == (8, True)
    p_d2, dedup_d2 = cache.insert_or_pin_page(hd_idle[0], hd_idle[1], 10, snapshot=_make_snapshot(2048, nbytes=512))
    assert (p_d2, dedup_d2) == (10, False)
    cache.release_pages(hd_idle)  # D0 refcount: 2 -> 1 (still pinned by D1_active!), D2 refcount: 1 -> 0!

    assert cache.cached_page_count == 10
    assert cache.pinned_page_count == 4  # C0, C1, D0, D1_active
    assert cache.evictable_page_count == 6  # A0, A1, A2, B0, B1, D2_idle

    # Step 1: Evict 1 page -> MUST evict oldest leaf A2 (phys_page=3), NOT A0 or A1!
    freed_1 = cache.evict_pages(1)
    assert freed_1 == [3]
    assert ha[2] not in cache
    assert ha[0] in cache and ha[1] in cache
    assert cache.get_entry(ha[1]).children == set()

    # Step 2: Evict 2 more pages -> A1 then A0 (strictly leaf-first AND older than B1!)
    freed_2 = cache.evict_pages(2)
    assert freed_2 == [2, 1]
    assert ha[1] not in cache and ha[0] not in cache
    assert hb[0] in cache and hb[1] in cache

    # Step 3: Request 10 evictions -> evicts remaining unpinned leaves in LRU order: B1(5), B0(4), D2_idle(10)
    # NEVER touches pinned C0(6), C1(7), D0(8), D1_active(9)!
    freed_3 = cache.evict_pages(10)
    assert freed_3 == [5, 4, 10]
    assert cache.cached_page_count == 4
    assert cache.pinned_page_count == 4
    assert cache.evictable_page_count == 0
    assert all(h in cache for h in (hc[0], hc[1], hd_active[0], hd_active[1]))

    # Evicting again when everything is pinned returns []
    assert cache.evict_pages(5) == []
    assert cache.evict_pages(0) == []

    # Verify stats & snapshot accounting after evictions
    st = cache.stats()
    assert st["evictions"] == 6
    assert st["cached_pages"] == 4
    assert st["pinned_pages"] == 4
    assert st["cached_snapshots"] == 3  # C1, D0, D1_active
    assert st["snapshot_bytes"] == 3 * 512

    # Re-inserting a recycled physical page (e.g. phys_page=3) succeeds cleanly!
    h_new = hash_page(None, _make_tokens(99, 1024))
    pid_new, dedup_new = cache.insert_or_pin_page(None, h_new, 3)
    assert (pid_new, dedup_new) == (3, False)
    cache.release_pages([h_new] + hc + hd_active)
    assert cache.pinned_page_count == 0


def test_lru_touch_promotes_older_branch_and_handles_constant_clock():
    # Constant clock guarantees logical sequence tie-breaker works even within the same clock tick!
    cache = V3PagePrefixCache(page_size=1024, clock=lambda: 100.0)

    toks_a = _make_tokens(11, 2 * 1024 + 5)
    toks_b = _make_tokens(22, 2 * 1024 + 5)
    ha = cache.compute_page_hashes(toks_a)
    hb = cache.compute_page_hashes(toks_b)

    _insert_chain(cache, ha, [1, 2], snapshot_pages={1})
    cache.release_pages(ha)
    _insert_chain(cache, hb, [3, 4], snapshot_pages={1})
    cache.release_pages(hb)

    # Hit Branch A -> promotes Branch A to MRU above Branch B
    m_a = cache.match_prefix(toks_a)
    assert m_a.matched_pages == 2
    cache.release_pages(m_a.page_hashes)

    # Evict 2 pages -> Branch B (4, 3) MUST be evicted before hotter Branch A (2, 1)!
    freed = cache.evict_pages(2)
    assert freed == [4, 3]
    assert ha[0] in cache and ha[1] in cache
    assert hb[0] not in cache and hb[1] not in cache


def test_eviction_protects_unreferenced_parent_with_pinned_child():
    cache = V3PagePrefixCache(page_size=1024)
    ha = cache.compute_page_hashes(_make_tokens(31, 2 * 1024))
    _insert_chain(cache, ha, [10, 11], snapshot_pages={1})
    # Intentionally release ONLY the parent while child remains pinned
    cache.release_pages([ha[0]])
    assert cache.get_entry(ha[0]).refcount == 0
    assert cache.get_entry(ha[1]).refcount == 1
    # Parent is NOT a leaf so eviction must refuse to evict it!
    assert cache.evict_pages(5) == []
    assert ha[0] in cache and ha[1] in cache
    # Once child is released, both evict leaf-first: child (11) then parent (10)
    cache.release_pages([ha[1]])
    assert cache.evict_pages(5) == [11, 10]


# ---------------------------------------------------------------------------
# 7. `max_snapshots` & `max_snapshot_bytes` Memory Cap Enforcement
# ---------------------------------------------------------------------------
def test_max_snapshots_cap_and_mru_protection():
    cache = V3PagePrefixCache(page_size=1024, max_snapshots=3, max_snapshot_bytes=10**9)
    toks = _make_tokens(404, 5 * 1024 + 10)
    hashes = cache.compute_page_hashes(toks)

    # Insert 3 pages with snapshots -> all 3 retained
    _insert_chain(cache, hashes[:3], [1, 2, 3], snapshot_pages={0, 1, 2}, snap_nbytes=1000)
    cache.release_pages(hashes[:3])
    assert cache.cached_snapshot_count == 3
    assert cache.snapshot_bytes == 3000

    # Match page 0 (prompt of 1025 tokens) -> promotes page 0's snapshot to MRU!
    m0 = cache.match_prefix(toks[:1025])
    assert m0.matched_pages == 1
    cache.release_pages(m0.page_hashes)

    # Insert pages 3 and 4 with snapshots -> pages 1 and 2 (coldest) lose snapshots,
    # while hot page 0 + latest pages 3 and 4 keep theirs!
    cache.insert_or_pin_page(hashes[2], hashes[3], 4, snapshot=_make_snapshot(4096, nbytes=1000))
    cache.insert_or_pin_page(hashes[3], hashes[4], 5, snapshot=_make_snapshot(5120, nbytes=1000))
    cache.release_pages(hashes[3:5])

    assert cache.cached_page_count == 5  # All 5 HBM3 global KV pages are STILL cached!
    assert cache.cached_snapshot_count == 3
    assert cache.snapshot_bytes == 3000
    assert cache.get_entry(hashes[0]).snapshot is not None
    assert cache.get_entry(hashes[1]).snapshot is None
    assert cache.get_entry(hashes[2]).snapshot is None
    assert cache.get_entry(hashes[3]).snapshot is not None
    assert cache.get_entry(hashes[4]).snapshot is not None


def test_max_snapshot_bytes_cap_and_oversized_rejection():
    # Budget allows at most 1500 bytes of host-RAM snapshots (2 x 640 B = 1280 B fits; 3rd evicts 1st!)
    cache = V3PagePrefixCache(page_size=1024, max_snapshots=32, max_snapshot_bytes=1500)
    toks = _make_tokens(505, 4 * 1024 + 10)
    hashes = cache.compute_page_hashes(toks)

    # Insert 3 pages with real array snapshots (640 B each)
    parent: bytes | None = None
    for idx in range(3):
        snap = _make_snapshot((idx + 1) * 1024, tag=idx, with_arrays=True)
        assert snap.nbytes == 640
        cache.insert_or_pin_page(parent, hashes[idx], idx + 1, snapshot=snap)
        parent = hashes[idx]
        assert cache.snapshot_bytes <= 1500

    assert cache.cached_snapshot_count == 2
    assert cache.snapshot_bytes == 1280
    assert cache.get_entry(hashes[0]).snapshot is None
    assert cache.get_entry(hashes[1]).snapshot is not None
    assert cache.get_entry(hashes[2]).snapshot is not None

    # Single snapshot exceeding max_snapshot_bytes is gracefully dropped without evicting valid ones!
    huge_snap = _make_snapshot(4096, nbytes=2000)
    cache.insert_or_pin_page(hashes[2], hashes[3], 4, snapshot=huge_snap)
    assert cache.get_entry(hashes[3]).snapshot is None
    assert cache.cached_snapshot_count == 2
    assert cache.snapshot_bytes == 1280
    assert cache.get_entry(hashes[1]).snapshot is not None
    assert cache.get_entry(hashes[2]).snapshot is not None

    # A 1400-byte snapshot fits by evicting BOTH 640-byte snapshots cleanly!
    big_ok = _make_snapshot(4096, nbytes=1400)
    assert cache.set_snapshot(hashes[3], big_ok) is True
    assert cache.cached_snapshot_count == 1
    assert cache.snapshot_bytes == 1400
    assert cache.get_entry(hashes[3]).snapshot is big_ok
    assert cache.get_entry(hashes[1]).snapshot is None
    assert cache.get_entry(hashes[2]).snapshot is None

    # max_snapshots=0 caches pages normally with 0 snapshots
    cache_zero = V3PagePrefixCache(page_size=1024, max_snapshots=0)
    cache_zero.insert_or_pin_page(None, hashes[0], 1, snapshot=_make_snapshot(1024, nbytes=64))
    assert cache_zero.cached_page_count == 1
    assert cache_zero.cached_snapshot_count == 0
    assert cache_zero.snapshot_bytes == 0


# ---------------------------------------------------------------------------
# 8. Error Handling, Atomicity, Clear, and Thread-Safety Stress
# ---------------------------------------------------------------------------
def test_release_atomicity_and_clear_guards():
    cache = V3PagePrefixCache(page_size=1024)
    h0, h1 = cache.compute_page_hashes(_make_tokens(606, 2 * 1024))
    cache.insert_or_pin_page(None, h0, 1)
    cache.insert_or_pin_page(h0, h1, 2)

    # Atomic failure on unknown hash: h0 must stay at refcount=1
    with pytest.raises(KeyError):
        cache.release_pages([h0, b"\xff" * 32])
    assert cache.get_entry(h0).refcount == 1

    # Atomic failure on underflow: releasing h0 twice when refcount=1 fails without changing state
    with pytest.raises(ValueError, match="Refcount underflow"):
        cache.release_pages([h0, h0])
    assert cache.get_entry(h0).refcount == 1

    # clear() refuses while pages are pinned unless force=True
    with pytest.raises(RuntimeError, match="pinned pages"):
        cache.clear()

    cache.release_pages([h0, h1])
    freed = cache.clear()
    assert sorted(freed) == [1, 2]
    assert len(cache) == 0
    assert cache.snapshot_bytes == 0


def test_concurrent_multithreaded_stress_page_conservation():
    """Simulate 8 concurrent sessions sharing prefixes, evicting under pressure, and closing."""
    total_phys_pages = 24
    free_pool: list[int] = list(range(1, total_phys_pages + 1))
    pool_lock = threading.Lock()
    cache = V3PagePrefixCache(page_size=64, max_snapshots=8, max_snapshot_bytes=8 * 256)

    sys_prompts = [_make_tokens(s, 2 * 64) for s in (10, 20, 30)]
    errors: list[Exception] = []

    def alloc_page() -> int:
        while True:
            with pool_lock:
                if free_pool:
                    return free_pool.pop()
            reclaimed = cache.evict_pages(4)
            if reclaimed:
                with pool_lock:
                    free_pool.extend(reclaimed)
                    return free_pool.pop()
            # Yield briefly if all pages are momentarily pinned by sibling threads
            threading.Event().wait(0.0005)

    def worker(tid: int) -> None:
        rng = np.random.default_rng(1000 + tid)
        try:
            for step in range(40):
                base = sys_prompts[int(rng.integers(0, len(sys_prompts)))]
                n_extra = int(rng.integers(1, 3)) * 64 + int(rng.integers(1, 30))
                # Reuse a small pool of branch suffixes so dedup & hits both fire frequently
                branch_seed = 500 + int(rng.integers(0, 6))
                prompt = base + _make_tokens(branch_seed, n_extra)
                all_hashes = cache.compute_page_hashes(prompt)

                match = cache.match_prefix(prompt)
                pinned = list(match.page_hashes)
                parent: bytes | None = pinned[-1] if pinned else None

                # Prefill remaining full pages
                for idx in range(match.matched_pages, len(all_hashes)):
                    h = all_hashes[idx]
                    pid = alloc_page()
                    snap = _make_snapshot((idx + 1) * 64, tag=pid, nbytes=256)
                    canonical, deduped = cache.insert_or_pin_page(parent, h, pid, snapshot=snap)
                    if deduped and canonical != pid:
                        with pool_lock:
                            free_pool.append(pid)
                    pinned.append(h)
                    parent = h

                # Read stats concurrently
                st = cache.stats()
                assert st["cached_snapshots"] <= 8
                assert st["snapshot_bytes"] <= 8 * 256

                cache.release_pages(pinned)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Concurrent errors: {errors!r}"
    st = cache.stats()
    assert st["pinned_pages"] == 0
    assert st["hits"] > 0
    assert st["cached_snapshots"] <= 8
    assert st["snapshot_bytes"] <= 8 * 256
    # Exact physical page conservation: zero leaked or duplicated physical pages!
    assert len(free_pool) + cache.cached_page_count == total_phys_pages
    reclaimed_all = cache.evict_pages(total_phys_pages)
    free_pool.extend(reclaimed_all)
    assert sorted(free_pool) == list(range(1, total_phys_pages + 1))
    assert cache.cached_page_count == 0
    assert cache.cached_snapshot_count == 0
    assert cache.snapshot_bytes == 0
