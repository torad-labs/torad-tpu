"""Wire and handoff tests using real tiered and turn-aware caches."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import RLock

import ml_dtypes
import numpy as np
import pytest

from models.inkling2_small.serving import disagg_kv_handoff as handoff
from models.inkling2_small.serving.compact_snapshot_and_autopin import compress_boundary_snapshot
from models.inkling2_small.serving.prefix_cache import BoundarySnapshot, compute_page_hashes
from models.inkling2_small.serving.session_parking import SubPageTailSnapshot, TurnAwarePrefixCacheV3
from models.inkling2_small.serving.tiered_kv_manager import KVPage, TieredKVManagerV3

PAGE_SIZE = 8
SECRET = b"test-only shared key"


def _page(seed=0, *, kind="int8", replicated=False, constant=False):
    rng = np.random.default_rng(seed)
    shape = (1, 1, 1, PAGE_SIZE, 8)
    dtype = {"int8": np.int8, "int4": ml_dtypes.int4, "packed": np.uint8}[kind]
    low, high = {"int8": (-128, 128), "int4": (-8, 8), "packed": (0, 256)}[kind]

    def kv():
        data = np.zeros(shape, dtype=dtype) if constant else rng.integers(low, high, shape).astype(dtype)
        return data

    def scales():
        arr = rng.uniform(0.1, 3, shape[:-1]).astype(ml_dtypes.bfloat16)
        return np.repeat(arr[..., None, :], 8, axis=-2) if replicated else arr

    return KVPage(kv(), kv(), scales(), scales())


def _same_page(actual, expected):
    for field in ("k", "v", "k_scales", "v_scales"):
        a, e = getattr(actual, field), getattr(expected, field)
        assert a.dtype == e.dtype
        assert a.shape == e.shape
        assert a.tobytes() == e.tobytes()


def _hashes(tokens):
    return compute_page_hashes(tokens, page_size=PAGE_SIZE)


def _boundary(n):
    return BoundarySnapshot(
        conv_state=(np.arange(32, dtype=np.float32).reshape(4, 8) * n,),
        boundary_tokens=n,
    )


def _park(ep, tokens, *, compact=False):
    hashes = _hashes(tokens)
    pages = []
    for i, page_hash in enumerate(hashes):
        if ep.tiered_kv.get_page(page_hash) is None:
            ep.tiered_kv.insert_page(page_hash, _page(i))
        pages.append(ep.tiered_kv.phys_page(page_hash))
    boundary = _boundary(len(tokens))
    aligned = _boundary(len(hashes) * PAGE_SIZE) if hashes else None
    if compact:
        boundary = compress_boundary_snapshot(boundary)
        aligned = compress_boundary_snapshot(aligned) if aligned is not None else None
    rest = tuple(tokens[len(hashes) * PAGE_SIZE:])
    tail = None
    if rest:
        rng = np.random.default_rng(17)
        data = rng.integers(-8, 8, (1, 1, len(rest), 8), dtype=np.int8)
        scale = np.full((1, 1, len(rest)), 0.75, dtype=ml_dtypes.bfloat16)
        tail = SubPageTailSnapshot(data, -data, scale, scale.copy(), rest, len(tokens), boundary)
        # The tier owns only full pages; commit ignores the private tail ID.
        pages.append(-1)
    ep.prefix_cache.commit_completed_turn(
        tokens, pages, boundary_snapshot=boundary, aligned_boundary_snapshot=aligned,
        tail_snapshot=tail, release_caller_pins=True,
    )
    return tail


@pytest.fixture
def replica():
    managers = []

    def make(name, *, prefix_kwargs=None, manager_kwargs=None, **kwargs):
        tier = TieredKVManagerV3(
            num_chips=1, num_layers=1, num_kv_heads=1, head_dim=8, page_size=PAGE_SIZE,
            max_host_pages=16, use_pinned_host=False, **(manager_kwargs or {}),
        )
        managers.append(tier)
        return handoff.DisaggKVHandoffEndpointV3(
            name, tier, TurnAwarePrefixCacheV3(page_size=PAGE_SIZE, **(prefix_kwargs or {})), **kwargs,
        )

    yield make
    for tier in managers:
        tier.close()


@pytest.mark.parametrize("kind", ["int8", "int4", "packed"])
@pytest.mark.parametrize("replicated", [False, True])
def test_page_wire_preserves_values_dtypes_and_shape(kind, replicated):
    h = _hashes(range(PAGE_SIZE))[0]
    for seed in range(4):
        page = _page(seed, kind=kind, replicated=replicated)
        got_hash, got_page = handoff.decode_kv_page_wire(handoff.encode_kv_page_wire(h, page))
        assert got_hash == h
        _same_page(got_page, page)


def test_int4_and_replicated_scales_do_not_cost_unpacked_wire_bytes():
    h = b"page"
    int4 = _page(kind="int4", replicated=True)
    int8 = _page(kind="int8", replicated=False)
    assert len(handoff.encode_kv_page_wire(h, int4)) < len(handoff.encode_kv_page_wire(h, int8))


def test_compression_is_lossless_and_only_used_when_smaller():
    h = b"page"
    page = _page(constant=True)
    raw = handoff.encode_kv_page_wire(h, page)
    compressed = handoff.encode_kv_page_wire(h, page, compress_level=1)
    assert len(compressed) < len(raw)
    _same_page(handoff.decode_kv_page_wire(compressed)[1], page)
    page = _page()
    assert len(handoff.encode_kv_page_wire(h, page, compress_level=1)) <= len(
        handoff.encode_kv_page_wire(h, page)
    )


@pytest.mark.parametrize("damage", ["flip", "truncate", "empty"])
def test_page_wire_rejects_corruption(damage):
    wire = handoff.encode_kv_page_wire(b"page", _page())
    bad = {"flip": wire[:-5] + bytes([wire[-5] ^ 1]) + wire[-4:],
           "truncate": wire[:-1], "empty": b""}
    with pytest.raises(ValueError):
        handoff.decode_kv_page_wire(bad[damage])


def test_async_shared_prefix_dedup_restores_exact_turn(replica):
    source, target = replica("source"), replica("target")
    tokens = list(range(7 * PAGE_SIZE + 6))
    tail = _park(source, tokens, compact=True)
    _park(target, tokens[:4 * PAGE_SIZE])
    calls = []

    async def negotiate(hashes):
        calls.append("negotiate")
        return [h.hex() for h in target.filter_missing_page_hashes([bytes.fromhex(h) for h in hashes])]

    async def push(bundle):
        calls.append("push")
        return target.import_handoff_bundle(bundle)

    result = asyncio.run(source.ship_session_async("session", tokens, negotiate_fn=negotiate, push_bundle_fn=push))
    assert calls == ["negotiate", "push"]
    assert (result["pages_total"], result["pages_sent"], result["pages_deduped"]) == (7, 3, 4)
    assert result["wire_bytes"] > 0 and result["elapsed_ms"] >= 0
    match = target.prefix_cache.match_prompt(tokens + [999])
    assert match.source == "parked_turn"
    assert match.matched_tokens == len(tokens)
    assert match.page_hashes == _hashes(tokens)
    for h in match.page_hashes:
        _same_page(target.tiered_kv.get_page(h), source.tiered_kv.get_page(h))
    assert match.tail_snapshot.tail_tokens == tail.tail_tokens
    for field in ("k_tail", "v_tail", "k_sc_tail", "v_sc_tail"):
        assert getattr(match.tail_snapshot, field).tobytes() == getattr(tail, field).tobytes()
    np.testing.assert_array_equal(match.boundary_snapshot.conv_state[0], _boundary(len(tokens)).conv_state[0])
    divergent = target.prefix_cache.match_prompt(tokens[:7 * PAGE_SIZE] + [999] * 7)
    assert divergent.boundary_snapshot.boundary_tokens == 7 * PAGE_SIZE
    assert divergent.tail_snapshot is None
    assert source.stats()["pages_deduped_by_negotiation"] == 4
    assert target.stats()["pages_imported"] == 3


def test_materializer_reuses_prefix_pages_without_a_tier_mirror(replica):
    source = replica("source")
    tokens = list(range(2 * PAGE_SIZE))
    shared, private = _hashes(tokens)
    _park(source, tokens)
    accelerator = {shared: (41, source.tiered_kv.get_page(shared))}

    def materialize(hashes):
        for h in hashes:
            if h not in accelerator:
                accelerator[h] = (42, target.tiered_kv.get_page(h))
        return [accelerator[h][0] for h in hashes]

    target = replica("target", materialize_pages=materialize)
    target.prefix_cache.insert_or_pin_page(None, shared, 41)
    target.prefix_cache.release_pages([shared])
    missing = target.filter_missing_page_hashes([shared, private])
    assert missing == [private]
    target.import_handoff_bundle(source.export_handoff_bundle("s", tokens, missing_hashes_only=missing))
    match = target.prefix_cache.match_prompt(tokens + [999])
    assert match.phys_pages == [41, 42]
    assert target.tiered_kv.get_page(shared) is None
    _same_page(accelerator[private][1], source.tiered_kv.get_page(private))


def test_live_handoff_takes_execution_lock_before_cache_locks(replica):
    source = replica("source")
    tokens = list(range(PAGE_SIZE))
    _park(source, tokens)
    wire = source.export_handoff_bundle("session", tokens)

    class CheckedExecutionLock:
        def __init__(self):
            self.lock = RLock()

        def __enter__(self):
            if not self.lock._is_owned():
                assert not target.prefix_cache._lock._is_owned(), "prefix cache locked before engine"
                assert not target.tiered_kv._lock._is_owned(), "tier locked before engine"
            self.lock.acquire()

        def __exit__(self, *args):
            self.lock.release()

    class Engine:
        def __init__(self):
            self._exec_lock = CheckedExecutionLock()

        def materialize_handoff_pages(self, hashes):
            with self._exec_lock:
                assert target.tiered_kv.get_page(hashes[0]) is not None
                return [42]

    target = replica("target", materialize_pages=Engine().materialize_handoff_pages)
    assert target.import_handoff_bundle(wire)["pages_imported"] == 1
    match = target.prefix_cache.match_prompt(tokens + [999])
    assert match.phys_pages == [42]
    target.prefix_cache.release_pages(match.page_hashes)


def test_materializer_runs_without_cache_or_tier_locks_held(replica):
    source = replica("source")
    tokens = list(range(2 * PAGE_SIZE))
    _park(source, tokens)

    def available_from_worker(lock):
        available = lock.acquire(blocking=False)
        if available:
            lock.release()
        return available

    with ThreadPoolExecutor(max_workers=1) as worker:
        def materialize(hashes):
            for lock in (target.prefix_cache._lock, target.tiered_kv._lock):
                assert worker.submit(available_from_worker, lock).result(timeout=2)
            assert all(target.tiered_kv.get_page(h) is not None for h in hashes)
            return [50, 51]

        target = replica("target", materialize_pages=materialize)
        target.import_handoff_bundle(source.export_handoff_bundle("s", tokens))

    assert target.prefix_cache.match_prompt(tokens + [999]).phys_pages == [50, 51]


@pytest.mark.parametrize("n", [6, PAGE_SIZE, PAGE_SIZE + 1])
def test_disagg_prefill_ticket_has_first_token_and_warm_state(replica, n):
    source, target = replica("prefill"), replica("decode")
    tokens = list(range(n))
    _park(source, tokens)
    result = target.import_handoff_bundle(source.export_handoff_bundle(
        "session", tokens, reason="disagg_prefill", first_token_id=4242,
    ))
    assert target.stats()["ready_tickets"] == 1
    ticket = target.pop_prefill_ticket(result["handoff_id"])
    assert (ticket.session_id, ticket.source_replica_id, ticket.reason) == ("session", "prefill", "disagg_prefill")
    assert ticket.first_token_id == 4242
    assert ticket.tokens == tuple(tokens)
    assert ticket.page_hashes == tuple(_hashes(tokens))
    assert target.pop_prefill_ticket(result["handoff_id"]) is None
    match = target.prefix_cache.match_prompt(tokens + [ticket.first_token_id])
    assert (match.source, match.matched_tokens) == ("parked_turn", n)


def test_prefill_without_a_boundary_does_not_issue_a_decode_ticket(replica):
    source = replica("prefill")
    tokens = list(range(PAGE_SIZE))
    source.tiered_kv.insert_page(_hashes(tokens)[0], _page())
    with pytest.raises(ValueError, match="exact prefill boundary"):
        source.export_handoff_bundle("session", tokens, reason="disagg_prefill", first_token_id=42)


def test_expired_prefill_tickets_are_not_returned_as_ready(replica):
    now = [100.0]
    source = replica("prefill")
    target = replica("decode", prefix_kwargs={"park_ttl_s": 2.0, "clock": lambda: now[0]})
    tokens = list(range(PAGE_SIZE))
    _park(source, tokens)
    result = target.import_handoff_bundle(source.export_handoff_bundle(
        "session", tokens, reason="disagg_prefill", first_token_id=42,
    ))
    now[0] += 3.0
    assert target.pop_prefill_ticket(result["handoff_id"]) is None


def test_spot_drain_sends_highest_utility_first(replica):
    source, target = replica("spot"), replica("on-demand")
    sessions = []
    for i, (n, hits) in enumerate([(8, 0), (16, 3), (24, 0), (32, 0), (40, 0)]):
        tokens = list(range((i + 1) * 1000, (i + 1) * 1000 + n))
        _park(source, tokens)
        source.remember_session(f"session-{i}", tokens)
        sessions.append(tokens)
        for _ in range(hits):
            match = source.prefix_cache.match_prompt(tokens + [999])
            source.prefix_cache.release_pages(match.page_hashes)
    negotiated = []

    def missing(hashes):
        negotiated.append(hashes)
        return target.filter_missing_page_hashes(hashes)

    bundles = source.export_spot_drain_batch(2, target_missing_fn=missing)
    assert negotiated == [_hashes(sessions[1]), _hashes(sessions[4])]
    assert len(bundles) == 2
    for bundle, tokens in zip(bundles, [sessions[1], sessions[4]], strict=True):
        target.import_handoff_bundle(bundle)
        assert target.prefix_cache.match_prompt(tokens + [999]).matched_tokens == len(tokens)


def test_spot_drain_uses_explicit_session_identity_without_radix(replica):
    source = replica("spot", prefix_kwargs={"enable_radix_subpage": False})
    target = replica("target")
    tokens = list(range(PAGE_SIZE + 2))
    _park(source, tokens)
    source.remember_session("actual-client-session", tokens)
    [bundle] = source.export_spot_drain_batch()
    result = target.import_handoff_bundle(bundle)
    assert result["session_id"] == "actual-client-session"
    assert target.prefix_cache.match_prompt(tokens + [999]).matched_tokens == len(tokens)


def test_matching_hmac_imports_and_tracks_wire_bytes(replica):
    source, target = replica("source", hmac_secret=SECRET), replica("target", hmac_secret=SECRET)
    tokens = list(range(PAGE_SIZE))
    _park(source, tokens)
    wire = source.export_handoff_bundle("s", tokens)
    assert wire.startswith(b"TKHND3\x00\x01")
    target.import_handoff_bundle(wire)
    assert source.stats()["bytes_exported"] == target.stats()["bytes_imported"] == len(wire)
    assert target.stats()["bundles_imported"] == 1


@pytest.mark.parametrize("failure", ["wrong-key", "tamper", "unsigned"])
def test_hmac_rejects_unauthenticated_bundles_before_cache_changes(replica, failure):
    source = replica("source", hmac_secret={
        "unsigned": None, "wrong-key": b"other secret", "tamper": SECRET,
    }[failure])
    target = replica("target", hmac_secret=SECRET)
    tokens = list(range(PAGE_SIZE))
    _park(source, tokens)
    wire = source.export_handoff_bundle("s", tokens)
    if failure == "tamper":
        wire = wire[:20] + bytes([wire[20] ^ 1]) + wire[21:]
    with pytest.raises(PermissionError):
        target.import_handoff_bundle(wire)
    assert target.stats()["auth_failures"] == 1
    assert target.tiered_kv.get_page(_hashes(tokens)[0]) is None


def test_oversized_bundle_rejected_before_auth(replica):
    target = replica("target", max_bundle_bytes=64, hmac_secret=SECRET)
    with pytest.raises(ValueError, match="size"):
        target.import_handoff_bundle(b"x" * 65)
    assert target.stats()["auth_failures"] == 0


def test_unsigned_bundle_crc_rejects_corruption(replica):
    source, target = replica("source"), replica("target")
    tokens = list(range(PAGE_SIZE))
    _park(source, tokens)
    wire = source.export_handoff_bundle("s", tokens)
    bad = wire[:-5] + bytes([wire[-5] ^ 1]) + wire[-4:]
    with pytest.raises(ValueError, match="CRC"):
        target.import_handoff_bundle(bad)
    assert target.stats()["crc_failures"] == 1
    assert target.prefix_cache.parked_turn_count() == 0


def test_deltas_do_not_publish_incomplete_turns(replica):
    source, target = replica("source"), replica("target")
    tokens = list(range(2 * PAGE_SIZE))
    h1, h2 = _hashes(tokens)
    _park(source, tokens)
    wire = source.export_handoff_bundle("s", tokens, missing_hashes_only=[h2])
    with pytest.raises(ValueError, match="missing"):
        target.import_handoff_bundle(wire)
    assert target.prefix_cache.parked_turn_count() == 0
    assert target.tiered_kv.get_page(h2) is None
    target.tiered_kv.insert_page(h1, source.tiered_kv.get_page(h1))
    target.import_handoff_bundle(wire)
    assert target.prefix_cache.match_prompt(tokens + [999]).page_hashes == [h1, h2]


def test_concurrent_arrivals_deduplicate_existing_page_bodies(replica):
    source, target = replica("source"), replica("target")
    tokens = list(range(2 * PAGE_SIZE))
    _park(source, tokens)
    wire = source.export_handoff_bundle("s", tokens)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(target.import_handoff_bundle, [wire] * 4))
    assert len({r["handoff_id"] for r in results}) == 1
    assert target.stats()["pages_imported"] == 2
    assert target.prefix_cache.parked_turn_count() == 1


def test_import_never_publishes_phys_ids_evicted_during_restore(replica):
    source = replica("source")
    target = replica("target", manager_kwargs={"max_hbm_pages": 1})
    tokens = list(range(2 * PAGE_SIZE))
    _park(source, tokens)
    with pytest.raises(RuntimeError, match="HBM"):
        target.import_handoff_bundle(source.export_handoff_bundle("s", tokens))
    assert target.prefix_cache.parked_turn_count() == 0
