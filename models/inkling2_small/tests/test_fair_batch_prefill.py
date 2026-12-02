"""Tests for `v3_fair_batch_prefill`: VTC fairness, ragged packed prefill, draft controller."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
import pytest

from models.inkling2_small.serving.fair_batch_prefill import (
    BatchAwareDraftControllerV3,
    FairRequest,
    RaggedPrefillBatchV3,
    RaggedPrefillRequest,
    VirtualTokenCounterSchedulerV3,
    expected_accepted_tokens,
    pack_ragged_prefill_chunks_v3,
)


# ---------------------------------------------------------------------------
# 1. VirtualTokenCounterSchedulerV3
# ---------------------------------------------------------------------------
class TestVirtualTokenCounter:
    def _make(self, **kw):
        return VirtualTokenCounterSchedulerV3(**kw)

    def test_weights_defaults_and_charge(self):
        vtc = self._make()
        assert vtc.w_hbm_cached == 0.0
        assert vtc.w_host_h2d == 0.05
        assert vtc.w_cold_prefill == 1.0
        assert vtc.w_decode == 3.0
        v = vtc.charge_tokens("t", hbm_cached=1000, host_h2d=100, cold_prefill=200, decode=50)
        assert v == pytest.approx(0.0 * 1000 + 0.05 * 100 + 1.0 * 200 + 3.0 * 50)
        assert vtc.virtual_time("t") == pytest.approx(v)

    def test_anonymous_tenant_defaults(self):
        vtc = self._make()
        req = vtc.submit("r0")
        assert req.tenant_id == "default"
        assert vtc.pending_count() == 1

    def test_idle_tenant_lift_prevents_hoarding(self):
        """An idle tenant cannot spend stale V=0 priority while others are working."""
        vtc = self._make()
        # heavy tenant pops its request and is actively working
        h = vtc.submit("h0", "heavy")
        h = vtc.pop_next_fair_request()
        assert h is not None
        vtc.charge_tokens("heavy", cold_prefill=10_000, decode=100)
        heavy_v = vtc.virtual_time("heavy")
        assert heavy_v > 0
        # interactive tenant returns from idle while heavy is active;
        # its V must be lifted to min active V so it cannot hoard priority
        vtc.submit("i0", "interactive")
        assert vtc.virtual_time("interactive") == pytest.approx(heavy_v)

    def test_idle_tenant_lift_not_below_current(self):
        vtc = self._make()
        vtc.charge_tokens("rich", cold_prefill=5000)
        vtc.charge_tokens("poor", cold_prefill=10)
        # new idle tenant with high past credit keeps it (max, not overwrite)
        vtc.charge_tokens("intermittent", cold_prefill=9000)
        vtc.submit("n0", "intermittent")
        assert vtc.virtual_time("intermittent") == pytest.approx(9000)

    def test_heavy_tenant_does_not_starve_interactive_tenants(self):
        """Ten 200K cold prompts from one tenant interleave with short warm turns."""
        vtc = self._make()
        heavy = [vtc.submit(f"heavy-{i}", "heavy", prompt_tokens=200_000) for i in range(10)]
        # Heavy runs its first prompt and it completes (charged)
        first = vtc.pop_next_fair_request()
        assert first is not None and first.tenant_id == "heavy"
        vtc.charge_tokens("heavy", cold_prefill=200_000)
        vtc.complete_request(first)
        # Interactive tenants arrive with short warm prompts
        interactive = [
            vtc.submit(f"int-{i}", f"tenant-{i}", prompt_tokens=32) for i in range(4)
        ]
        order = []
        for _ in range(4):
            nxt = vtc.pop_next_fair_request()
            assert nxt is not None
            order.append(nxt.tenant_id)
            if nxt.tenant_id == "heavy":
                vtc.charge_tokens("heavy", cold_prefill=200_000)
            else:
                vtc.charge_tokens(nxt.tenant_id, cold_prefill=32)
        # All four interactive tenants are served before the heavy tenant's second prompt
        assert order == ["tenant-0", "tenant-1", "tenant-2", "tenant-3"]
        for req in (heavy[0], *interactive):
            vtc.complete_request(req)

    def test_bounded_starvation_guard(self):
        """A chronically-passed-over request is served after max_skips pops."""
        vtc = self._make(max_skips=3)
        slow = vtc.submit("slow", "slow-tenant", prompt_tokens=10)
        vtc.charge_tokens("busy-tenant", cold_prefill=1000)
        # Keep slow-tenant's V high so it loses on V every round
        vtc._v["slow-tenant"] = 10_000.0  # artificially behind
        served = []
        for i in range(4):
            vtc.submit(f"fast-{i}", "busy-tenant")
            nxt = vtc.pop_next_fair_request()
            served.append(nxt.request_id if nxt else None)
            vtc.charge_tokens("busy-tenant", decode=1)
        assert "slow" in served  # bounded by max_skips, not starved forever

    def test_preemption_victim_picks_highest_v(self):
        vtc = self._make()
        vtc.charge_tokens("a", decode=10)   # V=30
        vtc.charge_tokens("b", decode=100)  # V=300
        vtc.charge_tokens("c", decode=1)    # V=3
        victim = vtc.select_preemption_victim(
            [
                {"session_id": "s-a", "tenant_id": "a", "uncommitted_tokens": 5},
                {"session_id": "s-b", "tenant_id": "b", "uncommitted_tokens": 100},
                {"session_id": "s-c", "tenant_id": "c", "uncommitted_tokens": 1},
            ]
        )
        assert victim is not None and victim.session_id == "s-b"

    def test_preemption_victim_tiebreak_and_pinning(self):
        vtc = self._make()
        vtc.charge_tokens("a", decode=10)
        vtc.charge_tokens("b", decode=10)
        # same V -> fewest uncommitted decode tokens wins
        victim = vtc.select_preemption_victim(
            [
                {"session_id": "young", "tenant_id": "a", "uncommitted_tokens": 3},
                {"session_id": "old", "tenant_id": "b", "uncommitted_tokens": 9},
            ]
        )
        assert victim is not None and victim.session_id == "young"
        # pinned sessions are never chosen
        victim = vtc.select_preemption_victim(
            [
                {"session_id": "pinned", "tenant_id": "a", "uncommitted_tokens": 1, "pinned": True},
            ]
        )
        assert victim is None
        victim = vtc.select_preemption_victim(
            [
                {"session_id": "keep", "tenant_id": "a", "uncommitted_tokens": 1},
                {"session_id": "drop", "tenant_id": "b", "uncommitted_tokens": 2},
            ],
            pinned_session="keep",
        )
        assert victim is not None and victim.session_id == "drop"


# ---------------------------------------------------------------------------
# 2. Ragged packed prefill
# ---------------------------------------------------------------------------
def _mk(session, slot, tokens, *, start_pos=0, page_table=None, align=True, total=None):
    return RaggedPrefillRequest(
        session_id=session,
        slot_id=slot,
        token_ids=list(tokens),
        start_pos=start_pos,
        page_table=page_table,
        prompt_total_tokens=total,
        align_to_page_boundary=align,
    )


class TestRaggedPrefillPack:
    def test_six_sessions_pack_into_2048(self):
        reqs = [
            _mk("s0", 0, range(17), align=False),
            _mk("s1", 1, range(180), align=False),
            _mk("s2", 2, range(512), align=False),
            _mk("s3", 3, range(1025), align=False),
            _mk("s4", 4, range(64), align=False),
            _mk("s5", 5, range(64), align=False),
        ]
        batch = pack_ragged_prefill_chunks_v3(reqs, max_total_tokens=2048, page_size=32)
        assert batch.n_sessions == 6
        assert batch.n_valid_total == 17 + 180 + 512 + 1025 + 64 + 64
        assert batch.padded_chunk <= 2048
        assert batch.padded_chunk >= batch.n_valid_total
        assert batch.skipped_sessions == ()
        # segment ids are contiguous 0..5
        seg = batch.segment_ids[0]
        assert sorted(np.unique(seg[seg >= 0]).tolist()) == [0, 1, 2, 3, 4, 5]

    def test_bucket_and_budget_respected(self):
        # 17 + 180 = 197 tokens; next bucket >= 197 is 256
        batch = pack_ragged_prefill_chunks_v3(
            [_mk("a", 0, range(17), align=False), _mk("b", 1, range(180), align=False)],
            max_total_tokens=2048,
            page_size=32,
        )
        assert batch.padded_chunk == 256
        # tiny budget forces a skip
        batch = pack_ragged_prefill_chunks_v3(
            [_mk("a", 0, range(100), align=False), _mk("b", 1, range(100), align=False)],
            max_total_tokens=128,
            page_size=32,
        )
        assert batch.skipped_sessions == ("b",)
        assert batch.n_valid_total == 100

    def test_segment_causal_mask_zero_cross_session_leak(self):
        reqs = [
            _mk("s0", 0, list(range(10)), align=False),
            _mk("s1", 1, list(range(10, 30)), align=False),
            _mk("s2", 2, list(range(30, 36)), align=False),
        ]
        batch = pack_ragged_prefill_chunks_v3(reqs, page_size=32)
        seg = batch.segment_ids[0]
        mask = batch.segment_causal_mask
        n = batch.padded_chunk
        assert mask.shape == (n, n)
        # diagonal always set within valid region
        for i in range(int(batch.n_valid_total)):
            assert mask[i, i]
        # no cross-segment visibility in either direction
        for i in range(n):
            for j in range(n):
                if seg[i] < 0 or seg[j] < 0:
                    assert not mask[i, j]
                elif seg[i] != seg[j]:
                    assert not mask[i, j]
        # within a segment, upper-triangular (query before key) is False
        sl = batch.session_slices[1]
        for i in range(sl.start_idx, sl.start_idx + sl.count):
            for j in range(sl.start_idx, sl.start_idx + sl.count):
                expected = j <= i
                assert mask[i, j] == expected

    def test_write_offsets_cross_page_boundaries(self):
        # token positions 100..109 with page_size=64 -> crosses pages 1 and 2
        page_table = [11, 23, 47, 59]
        req = _mk("s", 3, list(range(100, 110)), start_pos=100, page_table=page_table, align=False)
        batch = pack_ragged_prefill_chunks_v3([req], page_size=64)
        wp = batch.write_phys[0]
        wo = batch.write_offs[0]
        for j, abs_pos in enumerate(range(100, 110)):
            logical = abs_pos // 64
            assert wp[j] == page_table[logical]
            assert wo[j] == abs_pos % 64

    def test_page_table_too_short_raises(self):
        req = _mk("s", 0, list(range(200)), page_table=[7], align=False)
        with pytest.raises(ValueError):
            pack_ragged_prefill_chunks_v3([req], page_size=64)

    def test_default_page_table_is_identity(self):
        req = _mk("s", 0, list(range(8)), start_pos=0, page_table=None, align=False)
        batch = pack_ragged_prefill_chunks_v3([req], page_size=4)
        # positions 0..7 -> logical pages 0 and 1 -> identity physical pages 0 and 1
        assert list(batch.write_phys[0, :8]) == [0, 0, 0, 0, 1, 1, 1, 1]

    def test_complete_flags_and_adapter(self):
        reqs = [
            _mk("done", 0, list(range(32)), align=False),          # completes its prompt
            _mk("partial", 1, list(range(16)), align=False, total=100),  # does not
        ]
        batch = pack_ragged_prefill_chunks_v3(reqs, page_size=8)
        slices = {s.session_id: s for s in batch.session_slices}
        assert slices["done"].completes_prompt
        assert not slices["partial"].completes_prompt
        out = batch.to_batched_chunks_result([777, 888])
        assert out == [(32, 777), (16, None)]

    def test_adapter_rejects_wrong_arity(self):
        req = _mk("x", 0, list(range(4)), align=False)
        batch = pack_ragged_prefill_chunks_v3([req], page_size=4)
        with pytest.raises(ValueError):
            batch.to_batched_chunks_result([1, 2])

    def test_alignment_pads_slices(self):
        reqs = [
            _mk("a", 0, list(range(17)), align=True),   # occupies 0..16, next aligned start = 32
            _mk("b", 1, list(range(10)), align=True),   # starts at 32 (page_size=16)
        ]
        batch = pack_ragged_prefill_chunks_v3(reqs, page_size=16)
        slices = {s.session_id: s for s in batch.session_slices}
        assert slices["a"].start_idx == 0
        assert slices["b"].start_idx == 32  # aligned to next 16-token boundary (17 -> 32)
        # pad region between the two sessions is invalid and has segment -1
        for i in range(17, slices["b"].start_idx):
            assert not batch.valid_tok_mask[0, i]
            assert batch.segment_ids[0, i] == -1

    def test_invalid_empty_request_skipped(self):
        batch = pack_ragged_prefill_chunks_v3([_mk("empty", 0, [], align=False)])
        assert batch.n_valid_total == 0
        assert batch.skipped_sessions == ("empty",)

    def test_dtypes(self):
        batch = pack_ragged_prefill_chunks_v3(
            [_mk("a", 5, [1, 2, 3], align=False)], page_size=8
        )
        assert batch.tok_ids.dtype == np.int32
        assert batch.q_positions.dtype == np.int32
        assert batch.token_slot_ids.dtype == np.int32
        assert batch.segment_ids.dtype == np.int32
        assert batch.write_phys.dtype == np.int32
        assert batch.write_offs.dtype == np.int32
        assert batch.valid_tok_mask.dtype == np.bool_
        assert batch.segment_causal_mask.dtype == np.bool_

    def test_logits_adapter_feeds_scheduler_contract(self):
        """The `to_batched_chunks_result` output matches what `AsyncLiveTPUv3Scheduler`
        expects from `engine.prefill_batched_chunks` (`list[tuple[int, int | None]]`)."""
        reqs = [
            _mk("s0", 0, list(range(33)), align=False),
            _mk("s1", 1, list(range(65)), align=False, total=100),  # not complete
            _mk("s2", 2, list(range(17)), align=False),
        ]
        batch = pack_ragged_prefill_chunks_v3(reqs, page_size=8)
        out = batch.to_batched_chunks_result([11, None, 33])
        assert out == [(33, 11), (65, None), (17, 33)]
        for chunk_n, first_tok in out:
            assert isinstance(chunk_n, int) and chunk_n > 0
            assert first_tok is None or isinstance(first_tok, int)


# ---------------------------------------------------------------------------
# 3. BatchAwareDraftControllerV3
# ---------------------------------------------------------------------------
class TestBatchAwareDraftController:
    def test_high_acceptance_small_batch_gets_max_draft(self):
        ctl = BatchAwareDraftControllerV3()
        for B in (1, 2, 4, 8):
            assert ctl.select(B, max_seq_len=4096, alpha=0.8) == 7
            ctl.reset()

    def test_large_batch_drops_draft(self):
        ctl = BatchAwareDraftControllerV3()
        for B in (24, 32):
            assert ctl.select(B, max_seq_len=4096, alpha=0.8) in (3, 1, 0)

    def test_low_acceptance_prefers_small_draft(self):
        ctl = BatchAwareDraftControllerV3()
        assert ctl.select(2, max_seq_len=4096, alpha=0.1) <= 1

    def test_zero_acceptance_prefers_no_draft(self):
        ctl = BatchAwareDraftControllerV3()
        assert ctl.select(24, max_seq_len=4096, alpha=0.0) == 0

    def test_expected_accepted_tokens(self):
        assert expected_accepted_tokens(0, 0.8) == pytest.approx(1.0)
        assert expected_accepted_tokens(1, 0.5) == pytest.approx(1.5)
        assert expected_accepted_tokens(3, 0.8) == pytest.approx(1 + 0.8 + 0.64 + 0.512)
        assert expected_accepted_tokens(7, 0.0) == pytest.approx(1.0)
        assert expected_accepted_tokens(7, 1.0) == pytest.approx(8.0)

    def test_verify_q_mapping(self):
        ctl = BatchAwareDraftControllerV3()
        assert ctl.VERIFY_Q == {0: 1, 1: 2, 3: 4, 7: 8}

    def test_hysteresis_holds_small_changes(self):
        ctl = BatchAwareDraftControllerV3(hysteresis=0.25)
        assert ctl.select(1, 4096, alpha=0.8) == 7
        # B=8 at alpha=0.8 barely favors k=3; hysteresis keeps the current choice
        assert ctl.select(8, 4096, alpha=0.8) == 7

    def test_large_regime_change_switches(self):
        ctl = BatchAwareDraftControllerV3()
        assert ctl.select(1, 4096, alpha=0.8) == 7
        # large batch makes the MXU compute-bound: smaller horizon wins by >5%
        assert ctl.select(32, 4096, alpha=0.8) in (3, 1, 0)

    def test_hysteresis_band_blocks_descending_flip(self):
        ctl = BatchAwareDraftControllerV3(hysteresis=0.5)
        chosen = ctl.select(32, 4096, alpha=0.8)
        # one noisy sample barely nearer a neighbor should not change anything
        assert ctl.select(32, 4096, alpha=0.8) == chosen

    def test_ema_acceptance_feeds_selection(self):
        ctl = BatchAwareDraftControllerV3(ema_alpha=0.5)
        # simulate a streak of fully accepted drafts
        for _ in range(10):
            ctl.update_acceptance(7, 7)
        assert ctl.acceptance_rate is not None and ctl.acceptance_rate > 0.9
        assert ctl.select(1, 4096) == 7
        # simulate collapse
        for _ in range(10):
            ctl.update_acceptance(0, 7)
        assert ctl.acceptance_rate is not None and ctl.acceptance_rate < 0.1
        assert ctl.select(24, 4096) in (0, 1)

    def test_monotonic_goodput_prefers_more_acceptance(self):
        ctl = BatchAwareDraftControllerV3()
        # higher acceptance must never reduce goodput of a fixed choice
        for k in (0, 1, 3, 7):
            g_lo = ctl.goodput(4, k, 0.1, 4096)
            g_hi = ctl.goodput(4, k, 0.9, 4096)
            assert g_hi >= g_lo


def test_arriving_tenants_start_level_with_busy_ones_not_at_zero():
    vtc = VirtualTokenCounterSchedulerV3()
    vtc.charge_tokens("busy", decode=5000)
    # A never-seen tenant would otherwise sit at 0 and jump every busy tenant.
    assert vtc.lift_on_arrival("new", {"busy"}) == vtc.virtual_time("busy")
    # The lift never lowers a counter.
    vtc.charge_tokens("heavy", decode=90_000)
    heavy = vtc.virtual_time("heavy")
    assert vtc.lift_on_arrival("heavy", {"busy"}) == heavy
    # With nobody busy, a quiet spell earns no credit: start at the highest counter.
    idle = VirtualTokenCounterSchedulerV3()
    idle.charge_tokens("earlier", decode=900)
    assert idle.lift_on_arrival("fresh", ()) == idle.virtual_time("earlier")
