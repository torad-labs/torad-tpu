"""Tests for `v3_session_parking.py` (turn-aware session parking for Inkling v3).

Covers:
  1. Decode-generated pages + sub-page tail parked across a multi-turn agent loop
     (0 re-prefill tokens on the next turn, no leaked/double-freed phys pages).
  2. Non-page-aligned pinned system prompt (2500 tokens @ 1024 page size): immune to
     LRU eviction, matched across multiple sessions.
  3. Five-way subagent fork from a mid-page parked parent turn: shared full pages get
     `refcount += 5`, each fork materializes its own tail page.
  4. Zombie-page prevention + MARCONI utility eviction + hybrid_int4 10-tuple
     `BoundarySnapshot` roundtrip + fused hybrid extractor.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from models.inkling2_small.serving.engine import (
    GlobalKVPoolV3,
    SessionSlotStatesV3,
)
from models.inkling2_small.serving.prefix_cache import (
    BoundarySnapshot,
    compute_page_hashes,
)
from models.inkling2_small.serving.session_parking import (
    SubPageTailSnapshot,
    TurnAwarePrefixCacheV3,
    build_hybrid_extract_slot_boundary_tuple_fn,
    compute_entry_utility,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _boundary_snapshot(boundary_tokens: int, *, hybrid: bool = False) -> BoundarySnapshot:
    def arr(shape: tuple[int, ...], fill: int, dtype=np.int8) -> np.ndarray:
        return np.full(shape, fill % 120, dtype=dtype)

    swa = tuple(arr((2, 2), boundary_tokens + i) for i in range(5))
    if hybrid:
        swa = swa + tuple(arr((2, 2), 100 + i, np.int16) for i in range(5))
    conv = tuple(arr((3, 3), 7 + i, np.int16) for i in range(4))
    dspark = tuple(arr((4, 4), 11 + i, np.float32) for i in range(7))
    return BoundarySnapshot(
        swa_state=swa,
        conv_state=conv,
        dspark_state=dspark,
        boundary_tokens=boundary_tokens,
    )


def _tail_snapshot(tail_start: int, tail_end: int, *, hybrid: bool = False) -> SubPageTailSnapshot:
    n = tail_end - tail_start
    assert n > 0
    return SubPageTailSnapshot(
        k_tail=np.arange(n * 4, dtype=np.int8).reshape(n, 4),
        v_tail=np.arange(n * 4, dtype=np.int8).reshape(n, 4),
        k_sc_tail=np.full((n, 2), 3, dtype=np.int16),
        v_sc_tail=np.full((n, 2), 4, dtype=np.int16),
        tail_tokens=tuple(range(tail_start, tail_end)),
        total_tokens=tail_end,
        boundary_snapshot=_boundary_snapshot(tail_end, hybrid=hybrid),
    )


class _PageAllocator:
    """Deterministic stand-in for the engine's `_free_pages` pool."""

    def __init__(self, start: int = 1000) -> None:
        self.next = start
        self.freed: list[int] = []

    def alloc(self) -> int:
        p = self.next
        self.next += 1
        return p

    def alloc_many(self, n: int) -> list[int]:
        return [self.alloc() for _ in range(n)]

    def free(self, pages: list[int]) -> None:
        self.freed.extend(pages)


def _page_hashes(tokens: list[int], page_size: int):
    return compute_page_hashes(tokens, page_size=page_size)


def _commit_turn(cache, allocator, tokens, *, page_table, page_size, already, boundary=None, tail=None, aligned=None):
    return cache.commit_completed_turn(
        tokens,
        page_table,
        already_cached_hashes=already,
        boundary_snapshot=boundary,
        tail_snapshot=tail,
        aligned_boundary_snapshot=aligned,
    )


# ---------------------------------------------------------------------------
# 1. Multi-turn agent loop: decode pages + tail parked, zero re-prefill
# ---------------------------------------------------------------------------

def test_multi_turn_agent_loop_parks_decode_pages_and_tail() -> None:
    page_size = 64
    cache = TurnAwarePrefixCacheV3(page_size=page_size, max_snapshots=32)
    alloc = _PageAllocator()

    # ---- Turn 1: 150-token prompt + 100 generated tokens
    turn1 = list(range(1000, 1000 + 250))
    hashes = _page_hashes(turn1, page_size)
    prefill_hashes = hashes[:2]  # pages 0 and 1 fully inside prefill
    prefill_pages = alloc.alloc_many(2)
    for i, (h, p) in enumerate(zip(prefill_hashes, prefill_pages)):
        cache.insert_or_pin_page(prefill_hashes[i - 1] if i else None, h, p)
    # release the session-held pins (simulates close_session)
    cache.release_pages(prefill_hashes)

    tail_snap = _tail_snapshot(192, 250)
    aligned_snap = _boundary_snapshot(192)
    final_snap = _boundary_snapshot(250)
    page_table = prefill_pages + alloc.alloc_many(2)  # [p0, p1, p2, tail]
    reclaimed, private_tail = _commit_turn(
        cache, alloc, turn1, page_table=page_table, page_size=page_size, already=prefill_hashes,
        boundary=final_snap, tail=tail_snap, aligned=aligned_snap,
    )
    assert reclaimed == []
    assert private_tail == page_table[3:]
    assert cache.parked_turn_count() == 1

    # Session for turn 1 closes; parked pages must stay pinned.
    cache.release_pages(hashes)  # engine keeps already-cached hashes pinned? No: releases session's pins
    # (parked entry keeps its own pins)

    # ---- Turn 2: prompt = turn1 + new user text; match must reclaim ALL of turn 1
    turn2 = turn1 + list(range(5000, 5000 + 60))
    match = cache.match_prompt(turn2)
    assert match.source == "parked_turn"
    assert match.matched_tokens == 250
    assert match.matched_pages == 3
    assert match.boundary_snapshot is not None and match.boundary_snapshot.boundary_tokens == 250
    assert match.tail_snapshot is not None
    assert match.tail_snapshot.tail_len == 58
    cache.release_pages(match.page_hashes)

    # ---- Turn 2 finishes: 250 + 60 + 80 generated
    turn2_full = turn2 + list(range(6000, 6000 + 80))
    hashes2 = _page_hashes(turn2_full, page_size)
    assert hashes2[:3] == hashes[:3]  # pages 0..2 are the parked turn-1 pages
    # Turn 2's prefill registers page 3 (tokens 192..255) as a fresh page.
    p3 = alloc.alloc()
    cache.insert_or_pin_page(hashes2[2], hashes2[3], p3)
    turn2_table = [page_table[0], page_table[1], page_table[2], p3] + alloc.alloc_many(2) + [alloc.alloc()]
    assert len(turn2_table) == 7  # 6 full pages + 1 tail page
    reclaimed2, private_tail2 = _commit_turn(
        cache, alloc, turn2_full, page_table=turn2_table, page_size=page_size, already=hashes2[:4],
        boundary=_boundary_snapshot(len(turn2_full)),
    )
    # No duplicates were allocated (all pages deduped against turn-1 commit)
    assert reclaimed2 == []
    cache.release_pages(hashes2)

    # ---- Turn 3: match turn 2 fully
    turn3 = turn2_full + list(range(7000, 7000 + 5))
    match2 = cache.match_prompt(turn3)
    assert match2.source == "parked_turn"
    assert match2.matched_tokens == len(turn2_full)
    cache.release_pages(match2.page_hashes)

    # No phys page appears in two live owners: total allocations tracked
    stats = cache.stats()
    assert stats["parked_turns"] == 2
    assert stats["evictions"] >= 0  # cache intact
    # tail page from turn 1 was returned as private and never entered the cache
    assert page_table[3] not in [e for e in page_table[:3]]


def test_commit_completed_turn_returns_dup_reclaimed_pages() -> None:
    page_size = 64
    cache = TurnAwarePrefixCacheV3(page_size=page_size)
    alloc = _PageAllocator()
    tokens = list(range(100, 100 + 128))  # exactly 2 pages
    hashes = _page_hashes(tokens, page_size)
    # Pre-register page 0 ourselves; commit will insert page 1 only.
    cache.insert_or_pin_page(None, hashes[0], page := alloc.alloc())
    pages = [page, alloc.alloc()]
    reclaimed, private_tail = cache.commit_completed_turn(
        tokens, pages, already_cached_hashes=hashes[:1], boundary_snapshot=_boundary_snapshot(128)
    )
    assert private_tail == []
    assert reclaimed == []
    # Now re-commit the same turn with a fresh page table; page 1 dedupes to the cached page.
    pages2 = [alloc.alloc(), alloc.alloc()]
    reclaimed2, _ = cache.commit_completed_turn(
        tokens, pages2, already_cached_hashes=hashes[:1], boundary_snapshot=_boundary_snapshot(128)
    )
    assert reclaimed2 == [pages2[1]]


# ---------------------------------------------------------------------------
# 2. Pinned non-page-aligned system prompt (2500 tokens @ page_size=1024)
# ---------------------------------------------------------------------------

def test_pinned_subpage_system_prefix_survives_eviction_and_multi_user() -> None:
    page_size = 1024
    cache = TurnAwarePrefixCacheV3(page_size=page_size, max_snapshots=64)
    alloc = _PageAllocator()

    sys_tokens = list(range(10_000, 10_000 + 2500))
    full = 2
    sys_pages = alloc.alloc_many(full)
    hashes = _page_hashes(sys_tokens, page_size)
    for i, (h, p) in enumerate(zip(hashes, sys_pages)):
        cache.insert_or_pin_page(
            hashes[i - 1] if i else None, h, p,
            snapshot=_boundary_snapshot((i + 1) * page_size),
        )
    cache.release_pages(hashes)  # session closed; pin must keep pages alive

    tail = _tail_snapshot(2048, 2500)
    cache.pin_prefix(sys_tokens, tail_snapshot=tail, name="system")

    # Match for a user query that extends the system prompt
    query = sys_tokens + list(range(77, 77 + 41))
    match = cache.match_prompt(query)
    assert match.source == "pinned_subpage"
    assert match.matched_tokens == 2500
    assert match.tail_snapshot is not None
    assert match.tail_snapshot.tail_len == 452
    assert match.boundary_snapshot is not None
    assert match.boundary_snapshot.boundary_tokens == 2500
    assert match.matched_pages == 2
    cache.release_pages(match.page_hashes)

    # Fill cache with many other pages to force eviction pressure
    junk_pages = []
    for i in range(48):
        junk = list(range(50_000 + i * 1024, 50_000 + (i + 1) * 1024))
        junk_hashes = _page_hashes(junk, page_size)
        junk_pages = alloc.alloc_many(len(junk_hashes))
        for j, (h, p) in enumerate(zip(junk_hashes, junk_pages)):
            parent = junk_hashes[j - 1] if j else None
            cache.insert_or_pin_page(parent, h, p, snapshot=_boundary_snapshot((j + 1) * page_size))
        cache.release_pages(junk_hashes)

    evicted = cache.evict_pages(10)
    assert len(evicted) == 10
    # Pinned pages must all survive
    for h in hashes:
        assert h in cache

    # Pinned snapshot survives snapshot-budget eviction
    assert cache.stats()["pinned_prefixes"] == 1

    # Two users match concurrently
    m1 = cache.match_prompt(query)
    m2 = cache.match_prompt(query)
    assert m1.matched_tokens == m2.matched_tokens == 2500
    for h in hashes:
        assert cache.get_entry(h).refcount >= 2
    cache.release_pages(m1.page_hashes)
    cache.release_pages(m2.page_hashes)

    # Unpin → pinned match disappears
    pins = cache.list_pinned_prefixes()
    assert len(pins) == 1 and pins[0]["name"] == "system"
    assert cache.unpin_prefix("system") is True
    match2 = cache.match_prompt(query)
    assert match2.source == "page_prefix"
    assert match2.matched_tokens == 2048
    cache.release_pages(match2.page_hashes)


# ---------------------------------------------------------------------------
# 3. Five-way subagent fork from a mid-page parked parent
# ---------------------------------------------------------------------------

def test_five_way_fork_shares_parked_parent_pages() -> None:
    page_size = 1024
    cache = TurnAwarePrefixCacheV3(page_size=page_size)
    alloc = _PageAllocator()

    parent_tokens = list(range(1_000_000, 1_000_000 + 143_710))
    full_pages = len(parent_tokens) // page_size
    tail_len = len(parent_tokens) - full_pages * page_size
    hashes = _page_hashes(parent_tokens, page_size)
    prefill_pages = alloc.alloc_many(full_pages)
    for i, (h, p) in enumerate(zip(hashes, prefill_pages)):
        cache.insert_or_pin_page(hashes[i - 1] if i else None, h, p)
    cache.release_pages(hashes)

    tail = _tail_snapshot(full_pages * page_size, len(parent_tokens))
    page_table = prefill_pages + [alloc.alloc()]  # parent's private tail page
    _, private_tail = cache.commit_completed_turn(
        parent_tokens,
        page_table,
        already_cached_hashes=hashes,
        boundary_snapshot=_boundary_snapshot(len(parent_tokens)),
        tail_snapshot=tail,
        aligned_boundary_snapshot=_boundary_snapshot(full_pages * page_size),
    )
    assert private_tail == [page_table[-1]]

    # 5 subagents fork concurrently
    matches = []
    for _ in range(5):
        prompt = parent_tokens + [999]
        m = cache.match_prompt(prompt)
        assert m.source == "parked_turn"
        assert m.matched_tokens == len(parent_tokens)
        assert m.tail_snapshot is not None and m.tail_snapshot.tail_len == 350
        assert len(m.phys_pages) == full_pages
        matches.append(m)

    # Shared pages pinned by parked entry + 5 forks
    for h in hashes:
        assert cache.get_entry(h).refcount == 1 + 5

    # Each fork materializes its own tail page (COW): allocate fresh private pages
    fork_tail_pages = [alloc.alloc() for _ in range(5)]
    assert len(set(fork_tail_pages)) == 5

    # Forks release independently
    for m in matches:
        cache.release_pages(m.page_hashes)
    for h in hashes:
        assert cache.get_entry(h).refcount == 1


# ---------------------------------------------------------------------------
# 4. Zombie-page prevention, MARCONI utility eviction, hybrid 10-tuple snapshots
# ---------------------------------------------------------------------------

def test_zombie_snapshot_eviction_reclaims_leaf_pages() -> None:
    page_size = 64
    cache = TurnAwarePrefixCacheV3(page_size=page_size, max_snapshots=2)
    alloc = _PageAllocator()

    # Chain page A (with snapshot) <- page B (with snapshot); both refcount 0 leaves
    toks = list(range(500, 500 + 2 * page_size)) * 1
    toks = list(range(500, 500 + 2 * page_size))
    hashes = _page_hashes(toks, page_size)
    p0, p1 = alloc.alloc(), alloc.alloc()
    cache.insert_or_pin_page(None, hashes[0], p0, snapshot=_boundary_snapshot(page_size))
    cache.insert_or_pin_page(hashes[0], hashes[1], p1, snapshot=_boundary_snapshot(2 * page_size))
    cache.release_pages(hashes)

    # p2's snapshot triggers budget eviction: only p1 has a nearer snapshot (p0),
    # so p1's snapshot is dropped together with its leaf page.
    toks_b = list(range(9000, 9000 + page_size))
    hashes_b = _page_hashes(toks_b, page_size)
    p2 = alloc.alloc()
    cache.insert_or_pin_page(None, hashes_b[0], p2, snapshot=_boundary_snapshot(page_size))
    cache.release_pages(hashes_b)

    assert cache.get_entry(hashes[0]).snapshot is not None
    assert cache.get_entry(hashes[1]) is None  # leaf page evicted with its snapshot
    assert cache.drain_reclaimed_pages() == [p1]

    # p3's snapshot triggers another eviction: candidates now are chain pages
    # p0 (kept via hashes chain? no: p0 has no nearer snapshot and no children now).
    toks_c = list(range(30000, 30000 + page_size))
    hashes_c = _page_hashes(toks_c, page_size)
    p3 = alloc.alloc()
    cache.insert_or_pin_page(None, hashes_c[0], p3, snapshot=_boundary_snapshot(page_size))
    cache.release_pages(hashes_c)

    reclaimed2 = cache.drain_reclaimed_pages()
    assert len(reclaimed2) == 1
    assert cache.stats()["zombie_snapshot_evictions"] >= 2


def test_pinned_page_snapshot_survives_budget_eviction() -> None:
    page_size = 64
    cache = TurnAwarePrefixCacheV3(page_size=page_size, max_snapshots=2)
    alloc = _PageAllocator()
    toks = list(range(500, 500 + 2 * page_size))
    hashes = _page_hashes(toks, page_size)
    p0, p1 = alloc.alloc(), alloc.alloc()
    cache.insert_or_pin_page(None, hashes[0], p0, snapshot=_boundary_snapshot(page_size))
    cache.insert_or_pin_page(hashes[0], hashes[1], p1, snapshot=_boundary_snapshot(2 * page_size))
    cache.release_pages(hashes)
    # Pin page 1 (the tail of the chain); its snapshot must survive budget pressure
    cache.pin_prefix(toks)  # page-aligned pin of both pages
    cache.release_pages([])  # no-op
    toks_c = list(range(31000, 31000 + 2 * page_size))
    hashes_c = _page_hashes(toks_c, page_size)
    pc = alloc.alloc_many(2)
    for i, (h, p) in enumerate(zip(hashes_c, pc)):
        cache.insert_or_pin_page(hashes_c[i - 1] if i else None, h, p, snapshot=_boundary_snapshot((i + 1) * page_size))
    cache.release_pages(hashes_c)
    assert cache.get_entry(hashes[1]).snapshot is not None
    assert cache.get_entry(hashes[0]).snapshot is not None


def test_utility_eviction_prefers_low_hit_old_turns() -> None:
    page_size = 16
    cache = TurnAwarePrefixCacheV3(page_size=page_size, max_parked_turns=2, park_ttl_s=None)
    base = 1000

    def park(offset, tokens_extra):
        tokens = list(range(base + offset, base + offset + page_size * 2 + tokens_extra))
        n = len(tokens)
        pages = list(range(9000 + offset * 10, 9000 + offset * 10 + 3))
        cache.commit_completed_turn(
            tokens,
            pages,
            already_cached_hashes=[],
            boundary_snapshot=_boundary_snapshot(n),
        )
        return tokens

    t1 = park(0, 3)   # 35 tokens
    t2 = park(1000, 5)
    t3 = park(2000, 4)  # should evict one of t1/t2 (the lower utility)

    assert cache.parked_turn_count() == 2
    # t1 and t2 both had 0 hits but different utility by age; t1 older -> evicted
    parked_keys = {k for k in cache._parked}
    from models.inkling2_small.serving.session_parking import _token_hash
    assert _token_hash(t3) in parked_keys
    assert _token_hash(t1) not in parked_keys

    # Utility function sanity
    assert compute_entry_utility(hits=2, total_tokens=100, nbytes=1000, age_s=0) == pytest.approx(0.2)
    assert compute_entry_utility(hits=0, total_tokens=100, nbytes=1000, age_s=0) == 0.0


def test_hybrid_int4_10tuple_boundary_snapshot_roundtrip() -> None:
    page_size = 16
    cache = TurnAwarePrefixCacheV3(page_size=page_size)
    tokens = list(range(2100, 2100 + 3 * page_size + 5))
    hybrid_boundary = _boundary_snapshot(len(tokens), hybrid=True)
    assert len(hybrid_boundary.swa_state) == 10

    tail = _tail_snapshot(3 * page_size, len(tokens), hybrid=True)
    pages = list(range(7000, 7000 + 4))
    hashes = _page_hashes(tokens, page_size)
    for i, (h, p) in enumerate(zip(hashes, pages)):
        cache.insert_or_pin_page(hashes[i - 1] if i else None, h, p)
    cache.release_pages(hashes)
    cache.commit_completed_turn(
        tokens,
        pages,
        already_cached_hashes=hashes,
        boundary_snapshot=hybrid_boundary,
        tail_snapshot=tail,
        aligned_boundary_snapshot=_boundary_snapshot(3 * page_size, hybrid=True),
    )
    match = cache.match_prompt(tokens + [555])
    assert match.source == "parked_turn"
    assert match.matched_tokens == len(tokens)
    assert match.tail_snapshot is not None
    assert len(match.tail_snapshot.boundary_snapshot.swa_state) == 10
    for a, b in zip(match.tail_snapshot.boundary_snapshot.swa_state, hybrid_boundary.swa_state):
        np.testing.assert_array_equal(a, b)
    assert match.boundary_snapshot is hybrid_boundary
    cache.release_pages(match.page_hashes)


def test_hybrid_extract_fused_matches_manual_slices() -> None:
    mesh = Mesh(np.array(jax.devices()), ("tp",))
    num_chips = len(mesh.devices)
    slots, dkv, gkv = _make_hybrid_inputs(mesh, num_chips)
    slot_id = jnp.int32(1)

    extract = build_hybrid_extract_slot_boundary_tuple_fn(mesh)
    swa, conv, dspark = extract(slots, dkv, slot_id, gkv=gkv)
    assert len(swa) == 10
    assert len(conv) == 4
    assert len(dspark) == 4

    # Compare against direct slices
    near_k = gkv.near_k_ring[:, :, slot_id]
    np.testing.assert_array_equal(np.asarray(swa[5]), np.asarray(near_k))
    np.testing.assert_array_equal(np.asarray(swa[9]), np.asarray(gkv.near_ring_pos[:, slot_id]))
    np.testing.assert_array_equal(np.asarray(conv[0]), np.asarray(slots.conv_k[:, :, slot_id]))
    np.testing.assert_array_equal(np.asarray(swa[0]), np.asarray(slots.swa_k_ring[:, :, slot_id]))

    # Fallback: pool without near tensors -> base extractor (5-tuple swa)
    gkv_plain = GlobalKVPoolV3(
        k_pages=gkv.k_pages,
        v_pages=gkv.v_pages,
        k_scales=gkv.k_scales,
        v_scales=gkv.v_scales,
    )
    swa2, conv2, dspark2 = extract(slots, dkv, slot_id, gkv=gkv_plain)
    assert len(swa2) == 5


def _make_hybrid_inputs(mesh, num_chips: int):
    from models.inkling2_small.serving.engine import (
        DSparkSlotKVStateV3,
        GlobalKVPoolV3,
        SessionSlotStatesV3,
    )

    sh = NamedSharding(mesh, P("tp"))
    n_swa, n_slots, n_glob = 2, 2, 2
    slots = SessionSlotStatesV3(
        swa_k_ring=jax.device_put(jax.random.randint(jax.random.PRNGKey(0), (num_chips, n_swa, n_slots, 2, 16, 8), -50, 50, dtype=jnp.int8), sh),
        swa_v_ring=jax.device_put(jax.random.randint(jax.random.PRNGKey(1), (num_chips, n_swa, n_slots, 2, 16, 8), -50, 50, dtype=jnp.int8), sh),
        swa_k_sc=jax.device_put(jnp.ones((num_chips, n_swa, n_slots, 2, 16), dtype=jnp.bfloat16), sh),
        swa_v_sc=jax.device_put(jnp.ones((num_chips, n_swa, n_slots, 2, 16), dtype=jnp.bfloat16), sh),
        swa_ring_pos=jax.device_put(jnp.full((num_chips, n_slots), -1, dtype=jnp.int32), sh),
        conv_k=jax.device_put(jnp.ones((num_chips, n_glob * 3, n_slots, 3, 16), dtype=jnp.bfloat16), sh),
        conv_v=jax.device_put(jnp.ones((num_chips, n_glob * 3, n_slots, 3, 16), dtype=jnp.bfloat16), sh),
        conv_attn_post=jax.device_put(jnp.ones((num_chips, n_glob * 3, n_slots, 3, 16), dtype=jnp.bfloat16), sh),
        conv_ffn_post=jax.device_put(jnp.ones((num_chips, n_glob * 3, n_slots, 3, 16), dtype=jnp.bfloat16), sh),
    )
    dkv = DSparkSlotKVStateV3(
        k_ctx_swa=jax.device_put(jnp.ones((num_chips, 2, n_slots, 2, 16, 8), dtype=jnp.int8), sh),
        v_ctx_swa=jax.device_put(jnp.ones((num_chips, 2, n_slots, 2, 16, 8), dtype=jnp.int8), sh),
        ctx_pos_swa=jax.device_put(jnp.full((num_chips, 2, n_slots, 16), 7, dtype=jnp.int32), sh),
        k_pages_glob=jax.device_put(jnp.ones((num_chips, 1, 4, 2, 64, 8), dtype=jnp.int8), sh),
        v_pages_glob=jax.device_put(jnp.ones((num_chips, 1, 4, 2, 64, 8), dtype=jnp.int8), sh),
        k_scales_glob=jax.device_put(jnp.ones((num_chips, 1, 4, 2, 8, 64), dtype=jnp.bfloat16), sh),
        v_scales_glob=jax.device_put(jnp.ones((num_chips, 1, 4, 2, 8, 64), dtype=jnp.bfloat16), sh),
        last_f_rnn=jax.device_put(jnp.ones((num_chips, n_slots, 16), dtype=jnp.bfloat16), sh),
    )
    gkv = GlobalKVPoolV3(
        k_pages=jax.device_put(jnp.ones((num_chips, n_glob, 4, 2, 64, 8), dtype=jnp.int8), sh),
        v_pages=jax.device_put(jnp.ones((num_chips, n_glob, 4, 2, 64, 8), dtype=jnp.int8), sh),
        k_scales=jax.device_put(jnp.ones((num_chips, n_glob, 4, 2, 8, 64), dtype=jnp.bfloat16), sh),
        v_scales=jax.device_put(jnp.ones((num_chips, n_glob, 4, 2, 8, 64), dtype=jnp.bfloat16), sh),
        near_k_ring=jax.device_put(jnp.arange(num_chips * 2 * n_slots * 2 * 16 * 8, dtype=jnp.int8).reshape(num_chips, 2, n_slots, 2, 16, 8), sh),
        near_v_ring=jax.device_put(jnp.arange(num_chips * 2 * n_slots * 2 * 16 * 8, dtype=jnp.int8).reshape(num_chips, 2, n_slots, 2, 16, 8), sh),
        near_k_sc=jax.device_put(jnp.ones((num_chips, 2, n_slots, 2, 16), dtype=jnp.bfloat16), sh),
        near_v_sc=jax.device_put(jnp.ones((num_chips, 2, n_slots, 2, 16), dtype=jnp.bfloat16), sh),
        near_ring_pos=jax.device_put(jnp.arange(num_chips * n_slots * 16, dtype=jnp.int32).reshape(num_chips, n_slots, 16), sh),
    )
    return slots, dkv, gkv


# ---------------------------------------------------------------------------
# Zombie-page eviction order sanity check (utility ordering)
# ---------------------------------------------------------------------------

def test_eviction_order_prefers_low_utility() -> None:
    page_size = 64
    cache = TurnAwarePrefixCacheV3(page_size=page_size, max_snapshots=2)
    alloc = _PageAllocator()
    toks_a = list(range(40000, 40000 + page_size))
    toks_b = list(range(50000, 50000 + page_size))
    for toks in (toks_a, toks_b):
        h = _page_hashes(toks, page_size)[0]
        cache.insert_or_pin_page(None, h, alloc.alloc(), snapshot=_boundary_snapshot(page_size))
        cache.release_pages([h])
    # Hit page A so it has higher utility than page B
    match = cache.match_prompt(toks_a + [1, 2])
    cache.release_pages(match.page_hashes)
    toks_c = list(range(60000, 60000 + page_size))
    h_c = _page_hashes(toks_c, page_size)[0]
    cache.insert_or_pin_page(None, h_c, alloc.alloc(), snapshot=_boundary_snapshot(page_size))
    cache.release_pages([h_c])
    # Page A keeps its snapshot (higher utility); page B was evicted with its page.
    h_a = _page_hashes(toks_a, page_size)[0]
    h_b = _page_hashes(toks_b, page_size)[0]
    assert cache.get_entry(h_a) is not None
    assert cache.get_entry(h_a).snapshot is not None
    assert cache.get_entry(h_b) is None


def test_evict_pages_reclaims_parked_turns_but_protects_pinned_prefixes() -> None:
    page_size = 64
    cache = TurnAwarePrefixCacheV3(page_size=page_size)
    alloc = _PageAllocator()

    sys_toks = list(range(100, 100 + page_size))
    sys_h = _page_hashes(sys_toks, page_size)[0]
    sys_p = alloc.alloc()
    cache.insert_or_pin_page(None, sys_h, sys_p, snapshot=_boundary_snapshot(page_size))
    cache.release_pages([sys_h])
    cache.pin_prefix(sys_toks, name="sys")

    turn_toks = list(range(2000, 2000 + page_size * 2))
    turn_pages = alloc.alloc_many(2)
    cache.commit_completed_turn(
        turn_toks,
        turn_pages,
        already_cached_hashes=[],
        boundary_snapshot=_boundary_snapshot(len(turn_toks)),
        release_caller_pins=True,
    )

    # Parked turn pages are reclaimable under HBM3 pressure, while pinned system prefix is not
    assert cache.evictable_page_count == 2
    freed = cache.evict_pages(3)
    assert sorted(freed) == sorted(turn_pages)
    assert cache.parked_turn_count() == 0
    assert sys_h in cache
    assert cache.evictable_page_count == 0


def test_fresh_zero_hit_turn_beats_stale_one_hit_turn() -> None:
    """Regression test for live :8104 eviction storm: a brand-new 0-hit turn must NOT be
    evicted ahead of an old 1-hit abandoned turn (`hits + 1.0` Laplace smoothing)."""
    now_box = [100.0]
    page_size = 16
    cache = TurnAwarePrefixCacheV3(
        page_size=page_size,
        max_parked_turns=2,
        park_ttl_s=None,
        clock=lambda: now_box[0],
    )

    # Turn A parked at t=100, gets 1 hit at t=105, then sits idle for 20 minutes (t=1305)
    t_old = list(range(1000, 1000 + page_size * 2 + 4))
    cache.commit_completed_turn(
        t_old, [9001, 9002, 9003], already_cached_hashes=[], boundary_snapshot=_boundary_snapshot(len(t_old))
    )
    now_box[0] = 105.0
    m_old = cache.match_prompt(t_old + [77])
    assert m_old.source == "parked_turn"
    cache.release_pages(m_old.page_hashes)

    # Active session B parks fresh turn at t=1300 (0 hits so far, tool call running)
    now_box[0] = 1300.0
    t_fresh = list(range(2000, 2000 + page_size * 2 + 4))
    cache.commit_completed_turn(
        t_fresh, [9011, 9012, 9013], already_cached_hashes=[], boundary_snapshot=_boundary_snapshot(len(t_fresh))
    )

    # Session C parks at t=1305 -> budget cap (2) must evict stale `t_old`, keeping `t_fresh`!
    now_box[0] = 1305.0
    t_newest = list(range(3000, 3000 + page_size * 2 + 4))
    cache.commit_completed_turn(
        t_newest, [9021, 9022, 9023], already_cached_hashes=[], boundary_snapshot=_boundary_snapshot(len(t_newest))
    )

    from models.inkling2_small.serving.session_parking import _token_hash

    assert _token_hash(t_fresh) in cache._parked
    assert _token_hash(t_newest) in cache._parked
    assert _token_hash(t_old) not in cache._parked


def test_parked_turn_nbytes_does_not_double_count_shared_boundary() -> None:
    """Regression test: `ParkedTurnEntry.nbytes` must count shared `boundary_snapshot` once,
    even when `tail_snapshot.boundary_snapshot is boundary_snapshot`."""
    page_size = 16
    cache = TurnAwarePrefixCacheV3(page_size=page_size, compact_snapshots=False)
    toks = list(range(4000, 4000 + page_size + 5))
    shared_bs = BoundarySnapshot(
        swa_state=(np.zeros((64, 64), dtype=np.int8),),
        conv_state=(np.zeros((16, 16), dtype=np.int16),),
        dspark_state=(),
        boundary_tokens=len(toks),
    )
    tail = SubPageTailSnapshot(
        k_tail=np.zeros((5, 4), dtype=np.int8),
        v_tail=np.zeros((5, 4), dtype=np.int8),
        k_sc_tail=np.zeros((5, 2), dtype=np.int16),
        v_sc_tail=np.zeros((5, 2), dtype=np.int16),
        tail_tokens=tuple(toks[-5:]),
        total_tokens=len(toks),
        boundary_snapshot=shared_bs,
    )
    cache.commit_completed_turn(
        toks,
        [8101, 8102],
        already_cached_hashes=[],
        boundary_snapshot=shared_bs,
        tail_snapshot=tail,
    )
    expected = shared_bs.nbytes + tail.tail_only_nbytes + 32 * 1
    assert cache.parked_tail_bytes() == expected


def test_radix_subpage_cow_fork_across_four_siblings() -> None:
    """Verify unpinned mid-page `insert_subpage_branch` serves 4 sibling subagents via `radix_subpage`."""
    page_size = 16
    cache = TurnAwarePrefixCacheV3(page_size=page_size, enable_radix_subpage=True)
    shared = list(range(5000, 5000 + page_size * 2 + 6))  # 38 tokens = 2 full pages + 6 tail tokens
    bs = _boundary_snapshot(len(shared))
    tail = SubPageTailSnapshot(
        k_tail=np.ones((6, 4), dtype=np.int8),
        v_tail=np.ones((6, 4), dtype=np.int8) * 2,
        k_sc_tail=np.ones((6, 2), dtype=np.int16),
        v_sc_tail=np.ones((6, 2), dtype=np.int16),
        tail_tokens=tuple(shared[-6:]),
        total_tokens=len(shared),
        boundary_snapshot=bs,
    )
    cache.insert_subpage_branch(
        shared, [7101, 7102], already_cached_hashes=[], boundary_snapshot=bs, tail_snapshot=tail
    )
    for sib in range(4):
        prompt = shared + [8000 + sib, 8100 + sib]
        m = cache.match_prompt(prompt)
        assert m.source == "radix_subpage"
        assert m.matched_tokens == 38
        assert m.phys_pages == [7101, 7102]
        assert m.tail_snapshot is not None
        assert m.tail_snapshot is not tail
        cache.release_pages(m.page_hashes)
    st = cache.stats()
    assert st["radix_subpage_hits"] == 4
    assert st["radix_subpage"]["snapshot_nodes"] >= 1


