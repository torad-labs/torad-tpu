"""Tests for H2: True Active HBM Telemetry, O(1) Cache-Backed System Prompt Pinning,
Bounded Auto-Pin Caps, Last-Resort Mirrored-Pin Demotion, Always-Paced Tier-2 H2D Restore,
Zero-DMA Mirrored Free-Page Cushion, `KVPagePoolExhausted`, and `park_incomplete_prefill_to_host`.
"""

from __future__ import annotations

import os
import time
from typing import Any

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import numpy as np
import pytest

from torad_tpu.kernels.attention.dispatch import BLOCKSPEC_PAGE_SIZE
from torad_tpu.engine import executor as engine_mod
from torad_tpu.scheduler.admission import KVPagePoolExhausted
from torad_tpu.models.inkling2_small.chat import render_inkling2_prompt
from torad_tpu.cache.prefix.snapshots import (
    DEFAULT_MAX_AUTOPIN_TOKENS,
    DEFAULT_MAX_TOTAL_PINNED_PAGES,
    AutoPinCandidate,
    AutoSystemPinTracker,
    AutoSystemPrefixDetectorV3,
)
from torad_tpu.engine.executor import (
    H2D_RESTORE_BATCH_PAGES,
    MIRRORED_FREE_PAGE_CUSHION,
    LiveTPUv3Engine,
)
from torad_tpu.cache.pressure import (
    UnifiedMemoryPressureGovernorV3,
)
from torad_tpu.cache.prefix.pages import (
    BoundarySnapshot,
    V3PagePrefixCache,
    compute_page_hashes,
)
from torad_tpu.cache.prefix.turns import TurnAwarePrefixCacheV3
from tests.test_flash_swa_and_optimizations import (
    _make_tiny_4chip_v3_bundle,
)
from tests.test_prod_hardening_engine import _engine_for_close
from tests.test_tiered_kv_manager import make_manager, make_page


class _WordTokenizer:
    """Fast deterministic char-chunk tokenizer producing 1 token per 4 chars."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        assert add_special_tokens is False
        out: list[int] = []
        for i in range(0, len(text), 4):
            chunk = text[i : i + 4]
            val = 0
            for ch in chunk:
                val = ((val * 131) + ord(ch)) & 0x7FFF
            out.append(val + 1)
        return out


# --------------------------------------------------------------------------- #
# 1. True Active HBM Telemetry (`_build_memory_telemetry_sample`)
# --------------------------------------------------------------------------- #
def test_memory_telemetry_excludes_evictable_prefix_cache_pages(monkeypatch):
    """`_build_memory_telemetry_sample` reports 0 active HBM usage (not 95% critical!)
    when HBM is 95% full of clean evictable `prefix_cache` pages, while counting active/pinned pages.
    """
    from torad_tpu.engine.sessions import tiering as tiering_mod

    monkeypatch.setattr(
        tiering_mod,
        "probe_linux_host_memory_and_vmas",
        lambda: {
            "host_mem_available_bytes": 128 * 1024**3,
            "host_mem_total_bytes": 256 * 1024**3,
            "vma_count": 1000,
            "max_map_count": 262144,
        },
    )

    eng = _engine_for_close(engine_mod, None)
    eng.global_kv_pages = 3136
    evictable_n = 2980  # ~95.0% of 3,136 pages
    free_n = eng.global_kv_pages - evictable_n  # 156 pages in _free_pages
    eng._free_pages = list(range(evictable_n + 1, eng.global_kv_pages + 1))

    ps = 8
    eng.prefix_cache = TurnAwarePrefixCacheV3(page_size=ps, compact_snapshots=False)
    # Insert 2,980 independent 1-page evictable entries (refcount == 0)
    rng = np.random.default_rng(101)
    for pid in range(1, evictable_n + 1):
        toks = rng.integers(1, 50_000, size=(ps,), dtype=np.int32).tolist()
        toks[0] = pid
        h = compute_page_hashes(toks, page_size=ps)[0]
        eng.prefix_cache.insert_or_pin_page(None, h, pid)
        eng.prefix_cache.release_pages((h,))

    assert eng.prefix_cache.evictable_page_count == evictable_n
    assert len(eng._free_pages) == free_n

    sample = eng._build_memory_telemetry_sample()
    assert sample.hbm_total_pages == 3136
    assert sample.hbm_used_pages == 0

    gov = UnifiedMemoryPressureGovernorV3()
    directive = gov.evaluate(sample)
    assert directive.state == "normal"
    assert directive.trigger_live_preemption is False
    assert directive.proactive_hbm_evict_pages == 0

    # Now pin 16 pages and hold 10 pages in an active session -> hbm_used_pages == 26!
    pin_toks = list(range(70_000, 70_000 + 16 * ps))
    pin_hashes = compute_page_hashes(pin_toks, page_size=ps)
    parent: bytes | None = None
    for idx, h in enumerate(pin_hashes):
        phys = eng._free_pages.pop()
        snap = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=(idx + 1) * ps) if idx == 15 else None
        eng.prefix_cache.insert_or_pin_page(parent, h, phys, snapshot=snap)
        eng.prefix_cache.release_pages((h,))
        parent = h
    eng.prefix_cache.pin_prefix(pin_toks, name="sys-16p")

    active_pages = [eng._free_pages.pop() for _ in range(10)]
    assert len(active_pages) == 10

    sample_active = eng._build_memory_telemetry_sample()
    assert sample_active.hbm_used_pages == 16 + 10
    assert gov.evaluate(sample_active).state == "normal"


# --------------------------------------------------------------------------- #
# 2. `AutoSystemPinTracker` Caps (`max_pin_tokens=16_384`, `max_total_pinned_pages=160`)
# --------------------------------------------------------------------------- #
def test_auto_system_pin_tracker_caps_candidate_length_and_total_pinned_pages():
    assert AutoSystemPinTracker is AutoSystemPrefixDetectorV3
    assert DEFAULT_MAX_AUTOPIN_TOKENS == 16_384
    assert DEFAULT_MAX_TOTAL_PINNED_PAGES == 160

    tok = _WordTokenizer()
    tracker = AutoSystemPinTracker(
        tok,
        min_prefix_tokens=256,
        min_occurrences=2,
        max_auto_pins=32,
    )
    assert tracker.max_pin_tokens == 16_384
    assert tracker.max_total_pinned_pages == 160

    # 96K-token system prompt (~395,000 chars -> >98,000 tokens in _WordTokenizer)
    huge_sys = "S" * (98_304 * 4)
    msgs = [{"role": "system", "content": huge_sys}, {"role": "user", "content": "hi"}]
    full_ids = tok.encode(render_inkling2_prompt(msgs, tools=None, reasoning_effort=None))
    assert len(full_ids) > 96_000

    assert tracker.observe(msgs, prompt_tokens=full_ids) is None
    cand = tracker.observe(msgs, prompt_tokens=full_ids)
    assert isinstance(cand, AutoPinCandidate)
    assert len(cand.token_ids) == 16_384
    assert cand.token_ids == tuple(full_ids[:16_384])
    assert tracker.total_pinned_pages == 16

    # Fill remaining page budget up to 160 pages (9 more 16-page prefixes -> 10 * 16 == 160 pages)
    admitted: list[AutoPinCandidate] = [cand]
    for i in range(1, 12):
        m_i = [
            {"role": "system", "content": f" variant-{i:03d} " + ("P" * (20_000 * 4))},
            {"role": "user", "content": "go"},
        ]
        ids_i = tok.encode(render_inkling2_prompt(m_i))
        assert tracker.observe(m_i, prompt_tokens=ids_i) is None
        out_i = tracker.observe(m_i, prompt_tokens=ids_i)
        if i < 10:
            assert out_i is not None
            assert len(out_i.token_ids) == 16_384
            admitted.append(out_i)
        else:
            # 11th and 12th candidates exceed max_total_pinned_pages=160 -> rejected!
            assert out_i is None

    assert len(admitted) == 10
    assert tracker.total_pinned_pages == 160

    # Unmarking one 16-page prefix frees 16 pages so one more 16-page candidate can pin.
    tracker.unmark_pinned(admitted[0].prefix_hash)
    assert tracker.total_pinned_pages == 144

    m_new = [
        {"role": "system", "content": "post-unmark-" + ("Q" * (18_000 * 4))},
        {"role": "user", "content": "ok"},
    ]
    ids_new = tok.encode(render_inkling2_prompt(m_new))
    assert tracker.observe(m_new, prompt_tokens=ids_new) is None
    cand_new = tracker.observe(m_new, prompt_tokens=ids_new)
    assert cand_new is not None and len(cand_new.token_ids) == 16_384
    assert tracker.total_pinned_pages == 160


# --------------------------------------------------------------------------- #
# Shared Module-Scoped 4-Chip Engine Pair (fast single XLA compile!)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def shared_4chip_engines():
    weights, _dspark_w, _ = _make_tiny_4chip_v3_bundle(seed=311)
    eng = LiveTPUv3Engine(
        weights,
        dspark_weights=None,
        max_context=4096,
        max_slots=4,
        global_kv_pages=4,
        global_kv_mode="int8",
        enable_prefix_cache=True,
        idle_offload_ttl_s=1800.0,
        host_kv_budget_bytes=64 * 1024**2,
    )
    eng_cold = LiveTPUv3Engine(
        weights,
        dspark_weights=None,
        max_context=4096,
        max_slots=2,
        global_kv_pages=6,
        global_kv_mode="int8",
        enable_prefix_cache=False,
    )
    try:
        yield eng, eng_cold
    finally:
        if eng.tiered_kv is not None:
            eng.tiered_kv.close()


# --------------------------------------------------------------------------- #
# 3. O(1) Cache-Backed `pin_system_prompt_tokens` & Last-Resort Mirrored-Pin Demotion
# --------------------------------------------------------------------------- #
def test_o1_pin_zero_forwards_and_last_resort_mirrored_pin_demotion_roundtrip(shared_4chip_engines):
    """Verify:
    1) `pin_system_prompt_tokens` executes in O(1) with 0 TPU forward passes when pages + snapshot
       (both page-aligned and sub-page!) are already in `prefix_cache`.
    2) When `evictable_page_count == 0` and `_free_pages` is empty, an active session demotes
       mirrored idle pinned pages from HBM (preserving `PinnedPrefix` + DDR5 `pinned=True`),
       never demoting pages held by a live session.
    3) Subsequent requests transparently restore the demoted pinned prefix from `TieredKVCache`
       with exact token parity!
    """
    eng, eng_cold = shared_4chip_engines
    eng.prefix_cache.clear(force=True)
    eng._free_pages = list(range(1, eng.global_kv_pages + 1))

    rng = np.random.default_rng(312)
    # Part A: 1-page (1024-token) page-aligned system prefix warmed by a normal user request
    sys_aligned = [int(x) for x in rng.integers(1, 450, size=(BLOCKSPEC_PAGE_SIZE,))]
    warm_user_prompt = sys_aligned + [11, 22, 33, 44]
    tok_u0 = eng.prefill("warm-u0", warm_user_prompt, temperature=0.0)
    eng.close_session("warm-u0", commit_turn=True)
    eng.flush_prefix_snapshots(timeout=5.0)
    assert eng.tiered_kv is not None
    eng.tiered_kv.flush_d2h(timeout=5.0)

    # Spy on forward passes before calling `pin_system_prompt_tokens`
    fwd_calls = [0]
    orig_fwd = eng._run_forward_raw

    def _fwd_spy(*args: Any, **kwargs: Any):
        fwd_calls[0] += 1
        return orig_fwd(*args, **kwargs)

    eng._run_forward_raw = _fwd_spy  # type: ignore[method-assign]
    try:
        t0 = time.perf_counter()
        pin_key_aligned = eng.pin_system_prompt_tokens(sys_aligned, name="aligned-sys")
        pin_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        eng._run_forward_raw = orig_fwd  # type: ignore[method-assign]

    assert pin_key_aligned is not None
    assert fwd_calls[0] == 0, f"Expected 0 forward passes on O(1) cache hit, got {fwd_calls[0]}"
    assert pin_ms < 250.0
    eng.tiered_kv.flush_d2h(timeout=5.0)

    aligned_hashes = compute_page_hashes(sys_aligned, page_size=BLOCKSPEC_PAGE_SIZE)
    for h in aligned_hashes:
        ent = eng.prefix_cache.get_entry(h)
        assert ent is not None
        expected_rc = eng.prefix_cache._pinned_page_counts[h]
        assert ent.refcount == expected_rc

    # Also test O(1) sub-page pin hit on `warm_user_prompt` (1028 tokens = 1 page + 4-token parked tail!)
    fwd_calls[0] = 0
    eng._run_forward_raw = _fwd_spy  # type: ignore[method-assign]
    try:
        pin_key_sub = eng.pin_system_prompt_tokens(warm_user_prompt, name="subpage-sys")
    finally:
        eng._run_forward_raw = orig_fwd  # type: ignore[method-assign]
    assert pin_key_sub is not None
    assert fwd_calls[0] == 0
    eng.prefix_cache.unpin_prefix("subpage-sys")

    # Unpark all parked turns and pin a second 3-page prefix so ALL 4/4 HBM pages are pinned!
    eng.prefix_cache.unpark(warm_user_prompt + [tok_u0])
    with eng.prefix_cache._lock:
        for k in list(eng.prefix_cache._parked):
            eng.prefix_cache._unpark_entry_locked(k)
    sys_3p = [int(x) for x in rng.integers(1, 450, size=(3 * BLOCKSPEC_PAGE_SIZE,))]
    eng.pin_system_prompt_tokens(sys_3p, name="sys-3p")
    eng.flush_prefix_snapshots(timeout=5.0)
    eng.tiered_kv.flush_d2h(timeout=5.0)

    # Now 4/4 HBM pages are pinned (`aligned-sys` = 1p, `sys-3p` = 3p), 0 free, 0 evictable!
    assert len(eng._free_pages) == 0
    assert eng.prefix_cache.evictable_page_count == 0
    assert eng.prefix_cache.pinned_page_count == 4

    # Open an active session holding `aligned-sys` (1 page) so `aligned-sys` has active_session_refs == 1,
    # then run an unrelated 2-page session: MUST demote mirrored leaves of idle `sys-3p`, NEVER `aligned-sys`!
    s_hold = eng.begin_prefill("active-holder", sys_aligned + [99, 100])
    assert s_hold.prefill_pos == len(sys_aligned)
    unrelated_2p = [int(x) for x in rng.integers(1, 450, size=(BLOCKSPEC_PAGE_SIZE + 20,))]
    tok_unrel = eng.prefill("unrelated-live", unrelated_2p, temperature=0.0)
    tok_unrel_cold = eng_cold.prefill("unrelated-cold", unrelated_2p, temperature=0.0)
    assert tok_unrel == tok_unrel_cold
    eng_cold.close_session("unrelated-cold", commit_turn=False)

    # `aligned-sys` page stayed resident because `active-holder` held it!
    for h in aligned_hashes:
        assert eng.prefix_cache.get_entry(h) is not None
    # `sys-3p` leaves were demoted to Tier-2 DDR5 with `pinned=True` preserved!
    hashes_3p = compute_page_hashes(sys_3p, page_size=BLOCKSPEC_PAGE_SIZE)
    assert eng.prefix_cache.get_entry(hashes_3p[-1]) is None
    in_host_last, in_hbm_last, snap_last, _ = eng.tiered_kv.get_entry_metadata(hashes_3p[-1])
    assert in_host_last is True and in_hbm_last is False and snap_last is not None

    # Even a far-future TTL sweep MUST NOT evict the demoted `pinned=True` pages from DDR5!
    eng.tiered_kv.sweep_ttls(now=time.monotonic() + 1_000_000.0)
    assert eng.tiered_kv.get_restore_page(hashes_3p[-1]) is not None

    eng.close_session("active-holder", commit_turn=False)
    eng.close_session("unrelated-live", commit_turn=False)

    # Now send a follow-up request starting with `sys-3p` (3077 <= 4096 tokens!) -> restores from
    # TieredKVCache DDR5 with 0 re-prefill of the 3,072 pinned tokens and matches cold prefill bit-for-bit!
    followup_3p = sys_3p + [7, 14, 21, 28, 35]
    s_res = eng.begin_prefill("resumed-pin-3p", followup_3p)
    assert s_res.prefill_pos == 3 * BLOCKSPEC_PAGE_SIZE
    while True:
        _, tok_pin_warm = eng.prefill_one_chunk("resumed-pin-3p", temperature=0.0)
        if tok_pin_warm is not None:
            break
    tok_pin_cold = eng_cold.prefill("cold-pin-3p", followup_3p, temperature=0.0)
    assert tok_pin_warm == tok_pin_cold
    for h in hashes_3p:
        assert eng.prefix_cache._pinned_page_counts.get(h, 0) >= 1
    eng.close_session("resumed-pin-3p", commit_turn=False)
    eng_cold.close_session("cold-pin-3p", commit_turn=False)
    eng.prefix_cache.unpin_prefix("aligned-sys")
    eng.prefix_cache.unpin_prefix("sys-3p")


# --------------------------------------------------------------------------- #
# 4. Always-Paced `begin_prefill` (`len(sessions) == 1`), Zero-DMA Cushion, & `KVPagePoolExhausted`
# --------------------------------------------------------------------------- #
def test_always_paced_single_session_tier2_restore_and_batched_drain(monkeypatch):
    """When `len(self.sessions) == 1` and `missing_t2 > 16`, `begin_prefill` paces H2D restore
    to `H2D_RESTORE_BATCH_PAGES` (16 pages) instead of holding `_exec_lock` across all pages.
    """
    ps = BLOCKSPEC_PAGE_SIZE
    n_pages = 22  # > H2D_RESTORE_BATCH_PAGES (16)
    restored_batches: list[int] = []

    with make_manager(use_pinned_host=False, max_host_pages=64) as tier:
        eng = _engine_for_close(engine_mod, tier)
        eng.max_context = 64 * ps
        eng.max_pages_per_seq = 64
        eng.global_kv_pages = 64
        eng.max_slots = 4
        eng._free_slots = [3, 2, 1, 0]
        eng._free_pages = list(range(1, 65))
        eng._reset_slot_fn = lambda slots, _sid: slots
        eng._reset_gkv_near_slot_fn = None
        eng._reset_dkv_slot_fn = None
        eng._reset_quest_page_fn = None
        eng.dspark_weights = None
        eng.dkv = None
        eng.global_kv_mode = "int8"
        eng.peak_resident = 0
        eng.total_prefill_tokens = 0
        eng._put_sharded_np_tree = lambda tree: tree
        eng._sharding_rep = None
        monkeypatch.setattr(engine_mod.jax, "device_put", lambda x, *_a, **_k: x)

        def _fake_batch_restore(gkv, phys_arr, _batch_np):
            valid_n = int(np.sum(np.asarray(phys_arr) > 0))
            restored_batches.append(valid_n)
            return gkv

        eng._batch_restore_gkv_pages_fn = _fake_batch_restore
        eng.restore_slot_boundary = lambda _sid, _snap: None

        prompt = [17] * (n_pages * ps) + [99, 100, 101]
        hashes = compute_page_hashes(prompt, page_size=ps)
        snap_end = BoundarySnapshot(swa_state=(), conv_state=(), boundary_tokens=n_pages * ps)
        for idx, h in enumerate(hashes):
            tier.insert_page(
                h,
                make_page(idx + 1),
                snapshot=(snap_end if idx == n_pages - 1 else None),
                boundary_tokens=(idx + 1) * ps,
            )
            tier.demote_to_host(h)

        # Open as the VERY FIRST session (`len(eng.sessions) == 1` inside `begin_prefill`!)
        sess = eng.begin_prefill("solo-22p", prompt)
        assert len(eng.sessions) == 1
        assert restored_batches == [H2D_RESTORE_BATCH_PAGES]
        assert len(sess.pending_tier2_hashes) == n_pages
        assert sess.prefill_pos == n_pages * ps
        assert eng.can_coalesce_prefill_sessions(["solo-22p", "solo-22p"]) is False

        # Step 1 of `prefill_one_chunk` drains the remaining 6 Tier-2 pages and binds the prefix!
        def _fake_fwd(**kw):
            b, q = kw["tok_ids"].shape
            return (
                np.zeros((b, q), dtype=np.int32),
                np.ones((b, q, 4), dtype=np.float32),
                np.zeros((b, q, 4), dtype=np.int32),
                None,
                None,
            )

        eng._run_forward_raw = _fake_fwd
        eng.weights = type("W", (), {"unpadded_vocab_size": 1024})()
        eng.PREFILL_CHUNKS = (16, 64, 256, 512, 1024, 2048)
        eng.PAGE_BUCKETS = (4, 8, 16, 32, 64)

        # The six remaining pages fit, but no slot for the suffix is free.
        # Pressure recovery must leave a resumable restore, not an unbound
        # session with a zero position and 22 attached prefix pages.
        busy = eng._free_pages[6:]
        del eng._free_pages[6:]
        with pytest.raises(KVPagePoolExhausted):
            eng.prefill_one_chunk("solo-22p", temperature=0.0)
        assert sess.pending_tier2_hashes == tuple(hashes)
        assert not sess.page_table and not sess.cached_page_hashes
        eng._free_pages.extend(busy)
        cn, ftok = eng.prefill_one_chunk("solo-22p", temperature=0.0)
        assert restored_batches == [16, 6]
        assert sess.pending_tier2_hashes == ()
        assert cn == 3 and ftok == 0
        eng.close_session("solo-22p", commit_turn=False)

        # Also verify direct `prefill_batched_chunks` on a session with `pending_tier2_hashes` drains cleanly!
        for h in hashes:
            if eng.prefix_cache.get_entry(h) is not None:
                pass
        eng.prefix_cache.clear(force=True)
        eng._free_pages = list(range(1, 65))
        restored_batches.clear()

        s_a = eng.begin_prefill("batch-t2-a", prompt)
        s_b = eng.begin_prefill("batch-t2-b", [5, 6, 7, 8])
        assert len(s_a.pending_tier2_hashes) == n_pages
        assert s_b.pending_tier2_hashes == ()
        out_b = eng.prefill_batched_chunks(["batch-t2-a", "batch-t2-b"], temperatures=[0.0, 0.0])
        assert out_b == [(3, 0), (4, 0)]
        assert s_a.pending_tier2_hashes == ()
        eng.close_session("batch-t2-a", commit_turn=False)
        eng.close_session("batch-t2-b", commit_turn=False)


def test_replenish_mirrored_free_pages_zero_dma_cushion(monkeypatch):
    """`_replenish_mirrored_free_pages` reclaims up to 32 already-mirrored `refcount == 0` leaves
    on `close_session` and `sweep_idle_offload` with ZERO device extractions, leaving unmirrored pages intact.
    """
    ps = BLOCKSPEC_PAGE_SIZE
    extracts: list[int] = []

    def _extract_forbidden(_gkv, phys):
        extracts.append(int(phys))
        raise AssertionError("Zero-DMA cushion must never extract from device!")

    monkeypatch.setattr(engine_mod.jax, "device_get", lambda tree: tree)
    with make_manager(use_pinned_host=False, max_host_pages=64) as tier:
        eng = _engine_for_close(engine_mod, tier)
        eng.enable_turn_parking = False
        eng.idle_offload_ttl_s = 1800.0
        eng._extract_gkv_page_fn = _extract_forbidden
        eng._free_slots = [1]
        eng._free_pages = []

        # Insert 36 independent mirrored 1-page entries + 5 unmirrored 1-page entries (older timestamps!)
        clock_val = [100.0]
        eng.prefix_cache._clock = lambda: clock_val[0]
        unmirrored_hashes: list[bytes] = []
        for i in range(5):
            toks = [1000 + i] * ps
            h = compute_page_hashes(toks, page_size=ps)[0]
            eng.prefix_cache.insert_or_pin_page(None, h, i + 1)
            eng.prefix_cache.release_pages((h,))
            unmirrored_hashes.append(h)
            clock_val[0] += 1.0

        mirrored_hashes: list[bytes] = []
        for i in range(36):
            toks = [2000 + i] * ps
            h = compute_page_hashes(toks, page_size=ps)[0]
            phys = 10 + i
            eng.prefix_cache.insert_or_pin_page(None, h, phys)
            eng.prefix_cache.release_pages((h,))
            tier.insert_page(h, make_page(phys))
            tier.demote_to_host(h)
            mirrored_hashes.append(h)
            clock_val[0] += 1.0

        # Close a dummy session -> triggers `_replenish_mirrored_free_pages` up to 32 free pages!
        eng.sessions["dummy"] = engine_mod.LiveSession(session_id="dummy", slot_id=0)
        eng.close_session("dummy", commit_turn=False)

        assert extracts == []
        assert len(eng._free_pages) == MIRRORED_FREE_PAGE_CUSHION == 32
        # All 5 unmirrored leaves MUST still reside in `prefix_cache` (zero data drop)!
        for h_u in unmirrored_hashes:
            assert eng.prefix_cache.get_entry(h_u) is not None
        # Oldest 32 mirrored leaves were evicted; newest 4 mirrored leaves remain in HBM!
        for h_m in mirrored_hashes[:32]:
            assert eng.prefix_cache.get_entry(h_m) is None
        for h_m in mirrored_hashes[32:]:
            assert eng.prefix_cache.get_entry(h_m) is not None


def test_ensure_pages_raises_kv_page_pool_exhausted_runtime_error_and_rolls_back_partial_alloc():
    """`ensure_pages` raises `KVPagePoolExhausted` (subclassing `RuntimeError` and matching
    `'Out of global KV pages'`) and atomically rolls back partially popped pages on failure.
    """
    eng = _engine_for_close(engine_mod, None)
    eng.max_context = 16 * BLOCKSPEC_PAGE_SIZE
    eng.max_pages_per_seq = 16
    eng.global_kv_pages = 4
    eng._reset_quest_page_fn = None
    # Only 1 free page left, 0 evictable cache pages, and session asks for 2 extra pages!
    eng._free_pages = [42]
    sess = engine_mod.LiveSession(session_id="starved-pf", slot_id=0, page_table=[7])
    eng.sessions["starved-pf"] = sess

    with pytest.raises(RuntimeError, match="Out of global KV pages") as exc_info:
        eng.ensure_pages(sess, 3 * BLOCKSPEC_PAGE_SIZE)

    exc = exc_info.value
    assert isinstance(exc, KVPagePoolExhausted)
    assert isinstance(exc, RuntimeError)
    assert exc.session_ids == ("starved-pf",)
    # Partial pop of page 42 was rolled back cleanly!
    assert sess.page_table == [7]
    assert eng._free_pages == [42]


# --------------------------------------------------------------------------- #
# 5. `park_incomplete_prefill_to_host` End-to-End Bit-Exact Round-Trip
# --------------------------------------------------------------------------- #
def test_park_incomplete_prefill_to_host_roundtrip_bit_exact(shared_4chip_engines):
    """Parking an in-progress multi-chunk prefill at an aligned boundary saves pages + snapshot
    to Tier-2 DDR5, frees the session slot and HBM pages into `_free_pages`, and resumes later
    from the parked boundary with exact token parity against uninterrupted cold prefill!
    """
    eng, eng_cold = shared_4chip_engines
    eng.prefix_cache.clear(force=True)
    eng._free_pages = list(range(1, eng.global_kv_pages + 1))

    rng = np.random.default_rng(510)
    # 2 full pages + 45 tail tokens = 2,093 tokens (reuses already-compiled Q=2048 & Q=64!)
    prompt = [int(x) for x in rng.integers(1, 450, size=(2 * BLOCKSPEC_PAGE_SIZE + 45,))]

    s_pf = eng.begin_prefill("pf-partial", prompt)
    assert s_pf.prefill_pos == 0

    # Prefill 2 full pages (`2 * BLOCKSPEC_PAGE_SIZE`) respecting widest already-warm bucket
    prefilled_partial = 0
    first_tok = None
    while s_pf.prefill_pos < 2 * BLOCKSPEC_PAGE_SIZE:
        chunk_n, first_tok = eng.prefill_one_chunk("pf-partial", temperature=0.0)
        prefilled_partial += chunk_n
    assert prefilled_partial == 2 * BLOCKSPEC_PAGE_SIZE
    assert first_tok is None
    assert s_pf.prefill_pos == 2 * BLOCKSPEC_PAGE_SIZE

    # Park the incomplete prefill to Host DDR5!
    parked_pos = eng.park_incomplete_prefill_to_host("pf-partial")
    assert parked_pos == 2 * BLOCKSPEC_PAGE_SIZE
    assert "pf-partial" not in eng.sessions
    assert len(eng._free_slots) == eng.max_slots
    # All 4 HBM pages are back in `_free_pages` (demoted cleanly to Tier-2)!
    assert len(eng._free_pages) == eng.global_kv_pages
    assert eng.prefix_cache.cached_page_count == 0

    assert eng.tiered_kv is not None
    eng.tiered_kv.flush_d2h(timeout=5.0)
    hashes = compute_page_hashes(prompt, page_size=BLOCKSPEC_PAGE_SIZE)
    for p_idx in range(2):
        in_host, in_hbm, snap_i, _ = eng.tiered_kv.get_entry_metadata(hashes[p_idx])
        assert in_host is True and in_hbm is False
        if p_idx == 1:
            assert snap_i is not None and snap_i.boundary_tokens == 2 * BLOCKSPEC_PAGE_SIZE

    # Resume the parked prompt -> restores 2,048 tokens from Tier-2 and prefills ONLY the remaining 45 tokens!
    s_res = eng.begin_prefill("pf-resumed", prompt)
    assert s_res.prefill_pos == 2 * BLOCKSPEC_PAGE_SIZE
    prefilled_after_resume = 0
    tok_resumed = None
    while tok_resumed is None:
        cn, tok_resumed = eng.prefill_one_chunk("pf-resumed", temperature=0.0)
        prefilled_after_resume += cn
    assert prefilled_after_resume == len(prompt) - 2 * BLOCKSPEC_PAGE_SIZE

    tok_cold = eng_cold.prefill("pf-cold", prompt, temperature=0.0)
    assert tok_resumed == tok_cold

    # Also verify a decode step after resumed prefill matches cold decode step!
    dec_res = eng.decode_step_plain(["pf-resumed"], [tok_resumed], temperatures=[0.0])[0]
    dec_cold = eng_cold.decode_step_plain(["pf-cold"], [tok_cold], temperatures=[0.0])[0]
    assert dec_res == dec_cold

    eng.close_session("pf-resumed", commit_turn=False)
    eng_cold.close_session("pf-cold", commit_turn=False)
