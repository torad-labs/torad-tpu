"""Tests for L2: SGLang quadratic dynamic chunked prefill sizing & vLLM-V1 rolling window page reservation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from torad_tpu.scheduler.policy import chunking as planner_mod
from torad_tpu.scheduler import admission as admission_mod
from torad_tpu.scheduler import fairness as fair_mod
from torad_tpu.scheduler import interleave as storm_mod
from torad_tpu.scheduler.policy.chunking import (
    DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR,
    PrefillCandidate,
    QuadraticPrefillCostModel,
    RooflineChunkedPrefillPlannerV3,
    WARM_PREFILL_CHUNK_BUCKETS,
    align_chunk_to_warm_bucket,
    compute_dynamic_prefill_chunk_budget,
    context_depth_chunk_cap,
    estimate_fallback_prefix_position,
    smooth_chunk_budget_to_bucket,
)
from torad_tpu.scheduler.admission import (
    DEFAULT_MIN_DECODE_HEADROOM_PAGES,
    PrefixAwareAdmissionControllerV3,
    ROLLING_PREFILL_WINDOW_PAGES,
    compute_rolling_prefill_reserved_pages,
    plan_pending_admissions_v3,
)
from torad_tpu.scheduler.fairness import (
    RaggedPrefillRequest,
    dynamic_ragged_prefill_token_budget_v3,
    pack_ragged_prefill_chunks_v3,
)
from torad_tpu.scheduler.interleave import (
    DEFAULT_MAX_CONCURRENT_FAST_COLD_PREFILLS,
    DEFAULT_MEDIUM_TOOL_TOKENS_THRESHOLD,
    PrefillStormGuard,
    choose_prefill_pass_indices,
    filter_two_lane_admission_indices,
)


# ---------------------------------------------------------------------------
# 1. SGLang Quadratic Context-Depth Chunk Sizing & Calibration
# ---------------------------------------------------------------------------
class TestQuadraticDynamicChunkSizing:
    @pytest.mark.parametrize(
        ("prefix_pos", "active_dec", "expected"),
        [
            (0, 1, 2048),
            (16_384, 16, 2048),
            (32_767, 16, 2048),
            (32_768, 1, 2048),
            (65_536, 12, 2048),
            (98_303, 16, 1024),
            (98_304, 1, 2048),
            (98_304, 8, 1024),
            (150_000, 16, 512),
            (196_607, 16, 512),
            (196_608, 1, 2048),
            (196_608, 4, 2048),
            (250_000, 12, 512),
            (196_608, 13, 256),
            (250_000, 16, 256),
            (290_000, 32, 256),
        ],
    )
    def test_context_depth_tiers_match_v5p_policy(self, prefix_pos: int, active_dec: int, expected: int):
        cap = context_depth_chunk_cap(
            prefix_pos, active_decode_count=active_dec, has_active_decode=True
        )
        assert cap == expected
        assert cap in WARM_PREFILL_CHUNK_BUCKETS

    def test_idle_decode_unlocks_full_2048_at_any_depth(self):
        for pos in (0, 65_536, 150_000, 285_000):
            assert context_depth_chunk_cap(pos, active_decode_count=0, has_active_decode=False) == 2048
            assert (
                compute_dynamic_prefill_chunk_budget(
                    pos, has_active_decode=False, active_decode_count=0, base_budget=2048
                )
                == 2048
            )

    def test_quadratic_runtime_difference_matches_v5p_scale_and_calibrates_online(self):
        model = QuadraticPrefillCostModel()
        # Exact SGLang identity: predict_chunk_ms(L, dL) == c0 + Runtime(L + dL) - Runtime(L)
        for pos, dl in ((0, 2048), (65_536, 1024), (280_000, 2048), (280_000, 256)):
            expected = model.overhead_ms + (
                model.cumulative_runtime_ms(pos + dl) - model.cumulative_runtime_ms(pos)
            )
            assert model.predict_chunk_ms(pos, dl, batch_size=1) == pytest.approx(expected)

        # Default v5p-8 hardware scale matches live :18104 traces (~450-600ms for Q=2048 at 280K)
        deep_2048 = model.predict_chunk_ms(280_000, 2048)
        deep_256 = model.predict_chunk_ms(280_000, 256)
        assert 450.0 <= deep_2048 <= 600.0
        assert deep_256 < 100.0

        # Online calibration when silicon runs 3x slower at L=260K tightens recommended bucket below 256
        base_c2 = model.quad_ms_per_token_sq
        for _ in range(12):
            model.observe(256, 1, 180.0, prefix_pos=260_000)
        assert model.quad_ms_per_token_sq > base_c2 * 2.0
        tight = model.recommend_chunk_bucket(
            260_000, has_active_decode=True, active_decode_count=16, itl_slo_ms=250.0
        )
        assert tight in WARM_PREFILL_CHUNK_BUCKETS
        assert tight <= 128

        # Online calibration when a faster kernel cuts deep latency relaxes bucket back up
        for _ in range(20):
            model.observe(512, 1, 60.0, prefix_pos=260_000)
        relaxed = model.max_chunk_tokens_for_budget(260_000, 120.0)
        assert relaxed in WARM_PREFILL_CHUNK_BUCKETS
        assert relaxed >= 512

    def test_smooth_transitions_never_emit_non_bucket_and_converge_cleanly(self):
        # Multi-tier drop: 2048 -> 256 steps smoothly 2048 -> 512 -> 256 with smooth_factor=0.75
        b1 = smooth_chunk_budget_to_bucket(256, 2048, smooth_factor=DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR)
        b2 = smooth_chunk_budget_to_bucket(256, b1, smooth_factor=DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR)
        assert b1 == 512
        assert b2 == 256

        # Multi-tier ramp-up: 256 -> 2048 steps smoothly 256 -> 1024 -> 2048 without stalling
        u1 = smooth_chunk_budget_to_bucket(2048, 256, smooth_factor=DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR)
        u2 = smooth_chunk_budget_to_bucket(2048, u1, smooth_factor=DEFAULT_DYNAMIC_CHUNK_SMOOTH_FACTOR)
        assert u1 == 1024
        assert u2 == 2048

        # Single-tier transitions step cleanly in 1 iteration
        assert smooth_chunk_budget_to_bucket(1024, 2048, smooth_factor=0.75) == 1024
        assert smooth_chunk_budget_to_bucket(512, 1024, smooth_factor=0.75) == 512
        assert smooth_chunk_budget_to_bucket(256, 512, smooth_factor=0.75) == 256
        assert smooth_chunk_budget_to_bucket(512, 256, smooth_factor=0.75) == 512
        assert smooth_chunk_budget_to_bucket(1024, 512, smooth_factor=0.75) == 1024
        assert smooth_chunk_budget_to_bucket(2048, 1024, smooth_factor=0.75) == 2048

        # Property check: no arbitrary budget / smooth_factor ever produces an unwarmed non-bucket size
        warm_set = set(WARM_PREFILL_CHUNK_BUCKETS)
        for target in (1, 17, 100, 300, 777, 1500, 2048, 4096):
            for prev in (None, 16, 128, 512, 1500, 2048):
                for sf in (0.0, 0.25, 0.5, 0.75, 1.0):
                    out = smooth_chunk_budget_to_bucket(target, prev, smooth_factor=sf)
                    assert out in warm_set
        assert align_chunk_to_warm_bucket(704, mode="floor") == 512
        assert align_chunk_to_warm_bucket(704, mode="ceil") == 1024

    def test_roofline_planner_clamps_deep_context_under_active_decode_and_calibrates_quad(self):
        planner = RooflineChunkedPrefillPlannerV3()
        deep_cand = PrefillCandidate(
            session_id="deep-250k",
            tenant_id="t1",
            total_tokens=285_000,
            prefill_pos=250_000,
            page_hashes=(),
        )
        # Idle decode gets full 4096
        plan_idle = planner.plan_next_step([deep_cand], active_decode_sessions=0)
        assert plan_idle.padded_q_bucket == 4096

        # 16 active decoders at L=250K clamp to 256 (<= 250ms SLO)
        plan_busy16 = planner.plan_next_step(
            [deep_cand], active_decode_sessions=16, active_decode_step_ms=40.0
        )
        assert plan_busy16.padded_q_bucket == 256
        assert plan_busy16.chunk_tokens_per_session == (256,)

        # 4 active decoders at L=250K allow up to 512
        plan_busy4 = planner.plan_next_step(
            [deep_cand], active_decode_sessions=4, active_decode_step_ms=30.0
        )
        assert plan_busy4.padded_q_bucket == 512

        # Deep observe_prefill_latency calibrates quadratic slope without disturbing shallow estimate
        shallow_before = planner.estimate_prefill_ms(512, 1, prefix_pos=0)
        deep_before = planner.estimate_prefill_ms(512, 1, prefix_pos=250_000)
        for _ in range(10):
            planner.observe_prefill_latency(512, 1, 240.0, prefix_pos=250_000)
        assert planner.estimate_prefill_ms(512, 1, prefix_pos=0) == pytest.approx(shallow_before)
        assert planner.estimate_prefill_ms(512, 1, prefix_pos=250_000) > deep_before
        assert planner.quadratic_model_stats()["quad_observations"] == 10
        # Exact 5 keys preserved on stats()
        assert set(planner.stats().keys()) == {
            "plans_issued",
            "coalesced_batches",
            "singleflight_holds",
            "branch_boundary_landings",
            "itl_clamped_chunks",
        }


# ---------------------------------------------------------------------------
# 2. choose_prefill_pass_indices & PrefillStormGuard Dynamic Chunking
# ---------------------------------------------------------------------------
class TestStormGuardDynamicChunkingAndToolLane:
    def test_choose_prefill_pass_indices_dynamic_depth_tiers_and_fallback(self):
        # Explicit prefix_positions clamp backlog 2048 across all 4 depth tiers
        for pos, dec_n, expected in (
            (10_000, 16, 2048),
            (64_000, 16, 1024),
            (150_000, 16, 512),
            (250_000, 4, 2048),
            (250_000, 8, 512),
            (250_000, 16, 256),
        ):
            sel = choose_prefill_pass_indices(
                [20_000],
                has_active_decode=True,
                has_heavy_backlog=True,
                prefix_positions=[pos],
                active_decode_count=dec_n,
            )
            assert sel.mode == "single_srtf"
            assert sel.token_budget == expected
            assert sel.token_budget in WARM_PREFILL_CHUNK_BUCKETS

        # Idle decode ignores depth clamping and grants full 2048
        sel_idle = choose_prefill_pass_indices(
            [20_000],
            has_active_decode=False,
            has_heavy_backlog=True,
            prefix_positions=[280_000],
            active_decode_count=0,
        )
        assert sel_idle.token_budget == 2048

        # Derived depth via total_prompt_tokens when prefix_positions is omitted
        sel_derived = choose_prefill_pass_indices(
            [25_000],
            has_active_decode=True,
            has_heavy_backlog=True,
            total_prompt_tokens=[275_000],
            active_decode_count=16,
        )
        assert sel_derived.token_budget == 256

        # Fallback estimation when prefix_positions is omitted:
        # low concurrency keeps 2048; high concurrency (16 decoders) clamps deep cold prompts
        assert estimate_fallback_prefix_position(250_000, active_decode_count=1) == 0
        assert estimate_fallback_prefix_position(250_000, active_decode_count=16) == 125_000
        sel_fb_hi = choose_prefill_pass_indices(
            [250_000],
            has_active_decode=True,
            has_heavy_backlog=True,
            active_decode_count=16,
        )
        assert sel_fb_hi.token_budget == 512

        # Smooth transition via previous_token_budget (2048 -> 512 -> 256)
        s1 = choose_prefill_pass_indices(
            [20_000],
            has_active_decode=True,
            has_heavy_backlog=True,
            prefix_positions=[250_000],
            active_decode_count=16,
            previous_token_budget=2048,
            smooth_factor=0.75,
        )
        s2 = choose_prefill_pass_indices(
            [20_000],
            has_active_decode=True,
            has_heavy_backlog=True,
            prefix_positions=[250_000],
            active_decode_count=16,
            previous_token_budget=s1.token_budget,
            smooth_factor=0.75,
        )
        assert s1.token_budget == 512
        assert s2.token_budget == 256

    def test_deep_warm_suffixes_do_not_coalesce_past_depth_cap(self):
        # Two 400-token suffixes at L=250K under 16 active decoders exceed 256 depth cap -> solo 256
        sel_deep = choose_prefill_pass_indices(
            [400, 400],
            has_active_decode=True,
            prefix_positions=[250_000, 260_000],
            active_decode_count=16,
        )
        assert sel_deep.mode == "single_srtf"
        assert sel_deep.token_budget == 256

        # Shallow 400-token suffixes at L=4096 still coalesce cleanly
        sel_shallow = choose_prefill_pass_indices(
            [400, 400],
            has_active_decode=True,
            prefix_positions=[4096, 8192],
            active_decode_count=16,
        )
        assert sel_shallow.mode == "coalesced_warm"
        assert sel_shallow.indices == (0, 1)

    def test_storm_guard_live_recommended_budget_tracks_decode_and_calibration(self):
        guard = PrefillStormGuard()
        guard.record_decode_step(0.120, has_waiting_prefill=True, has_heavy_backlog=True)
        guard.should_interleave_prefill(
            has_active_decode=True, has_heavy_backlog=True, active_decode_count=16
        )
        b_deep = guard.recommended_prefill_token_budget(250_000, has_active_decode=True)
        assert b_deep == 256
        # Switching to shallow ramps smoothly 256 -> 1024 -> 2048 (with lighter decode)
        guard.record_decode_step(0.030, has_waiting_prefill=True, has_heavy_backlog=False)
        guard.record_decode_step(0.030, has_waiting_prefill=True, has_heavy_backlog=False)
        b_ramp = guard.recommended_prefill_token_budget(
            8_192, has_active_decode=True, active_decode_count=2
        )
        assert b_ramp in (512, 1024)
        assert b_ramp in WARM_PREFILL_CHUNK_BUCKETS

    def test_medium_tool_result_fast_lane_bypasses_two_285k_cold_prefills(self):
        assert DEFAULT_MEDIUM_TOOL_TOKENS_THRESHOLD == 32_768
        assert DEFAULT_MAX_CONCURRENT_FAST_COLD_PREFILLS == 2

        # Two 285K prefills occupy the heavy lane (active_heavy=2, cap=2);
        # two 16K-32K tool-result turns + two more 285K cold prompts are waiting!
        kept, deferred = filter_two_lane_admission_indices(
            [0, 1, 2, 3],
            [285_000, 24_000, 285_000, 18_000],
            active_heavy_prefills=2,
            max_concurrent_heavy_prefills=2,
            active_fast_cold_prefills=0,
            wait_seconds_by_candidate=[3.0, 1.0, 2.0, 0.5],
        )
        # Widened fast-cold lane admits BOTH 18K & 24K tool-result turns immediately!
        assert kept == [1, 3]
        assert deferred == 2

        # Even with 1 fast-cold job already active, a 2nd 20K tool-result turn still enters
        kept_2nd, deferred_2nd = filter_two_lane_admission_indices(
            [0, 1],
            [285_000, 20_000],
            active_heavy_prefills=2,
            max_concurrent_heavy_prefills=2,
            active_fast_cold_prefills=1,
            wait_seconds_by_candidate=[5.0, 1.0],
        )
        assert kept_2nd == [1]
        assert deferred_2nd == 1

        # Even when fast-cold slots are full (active_fast_cold=2), an aged 28K tool turn (>= 8s)
        # still gets +1 aged medium-tool bypass instead of stalling 500s behind 285K cold prefills
        kept_aged, deferred_aged = filter_two_lane_admission_indices(
            [0, 1, 2],
            [285_000, 45_000, 28_000],
            active_heavy_prefills=2,
            max_concurrent_heavy_prefills=2,
            active_fast_cold_prefills=2,
            wait_seconds_by_candidate=[20.0, 12.0, 9.5],
        )
        assert kept_aged == [2]
        assert deferred_aged == 2

        # Even without active_fast_cold_prefills tracked, aged 16K-32K tool turn bypasses after 8s
        kept_untracked, _ = filter_two_lane_admission_indices(
            [0, 1],
            [285_000, 22_000],
            active_heavy_prefills=2,
            max_concurrent_heavy_prefills=2,
            wait_seconds_by_candidate=[15.0, 10.0],
        )
        assert kept_untracked == [1]

        # When a heavy slot opens: accelerated aging lets 24K tool turn waiting 4.5s beat a 285K
        # waiting 4.5s, while a truly starved 285K waiting 20s still beats it (zero starvation!).
        kept_tool_first, _ = filter_two_lane_admission_indices(
            [0, 1],
            [285_000, 24_000],
            active_heavy_prefills=1,
            max_concurrent_heavy_prefills=2,
            wait_seconds_by_candidate=[4.5, 4.5],
        )
        assert kept_tool_first == [1]

        kept_deep_starved, _ = filter_two_lane_admission_indices(
            [0, 1],
            [285_000, 24_000],
            active_heavy_prefills=1,
            max_concurrent_heavy_prefills=2,
            wait_seconds_by_candidate=[20.0, 4.5],
        )
        assert kept_deep_starved == [0]


# ---------------------------------------------------------------------------
# 3. Dynamic Ragged Prefill Packing (fair_batch_prefill.py)
# ---------------------------------------------------------------------------
class TestDynamicRaggedPrefillPacking:
    def test_ragged_pack_clamps_deep_context_under_active_decode_and_allows_2048_idle(self):
        deep_req = RaggedPrefillRequest(
            session_id="deep-a",
            slot_id=1,
            token_ids=list(range(1024)),
            start_pos=250_000,
            prompt_total_tokens=280_000,
            align_to_page_boundary=False,
        )
        # Idle: full 2048 budget packs all 1024 tokens
        idle_budget = dynamic_ragged_prefill_token_budget_v3(
            [deep_req], has_active_decode=False, active_decode_count=0
        )
        assert idle_budget == 2048
        idle_batch = pack_ragged_prefill_chunks_v3(
            [deep_req], has_active_decode=False, allow_chunk_truncation=True
        )
        assert idle_batch.n_valid_total == 1024
        assert idle_batch.padded_chunk == 1024

        # Active decode (B=16) at L=250K clamps budget to 256 warm bucket and truncates cleanly
        active_budget = dynamic_ragged_prefill_token_budget_v3(
            [deep_req], has_active_decode=True, active_decode_count=16
        )
        assert active_budget == 256
        active_batch = pack_ragged_prefill_chunks_v3(
            [deep_req],
            has_active_decode=True,
            active_decode_count=16,
            allow_chunk_truncation=True,
        )
        assert active_batch.max_total_tokens == 256
        assert active_batch.padded_chunk == 256
        assert active_batch.n_valid_total == 256
        assert active_batch.session_slices[0].count == 256
        assert active_batch.session_slices[0].completes_prompt is False
        assert active_batch.segment_causal_mask.shape == (256, 256)

        # Low concurrency (B=4) at L=250K keeps full 2048 budget; moderate (B=8) clamps to 512
        low_b_batch = pack_ragged_prefill_chunks_v3(
            [deep_req],
            has_active_decode=True,
            active_decode_count=4,
            allow_chunk_truncation=True,
        )
        assert low_b_batch.padded_chunk == 1024
        assert low_b_batch.n_valid_total == 1024

        mod_b_batch = pack_ragged_prefill_chunks_v3(
            [deep_req],
            has_active_decode=True,
            active_decode_count=8,
            allow_chunk_truncation=True,
        )
        assert mod_b_batch.padded_chunk == 512
        assert mod_b_batch.n_valid_total == 512


# ---------------------------------------------------------------------------
# 4. vLLM-V1 Rolling Window Prefill Page Reservation (admission.py)
# ---------------------------------------------------------------------------
class TestRollingWindowPrefillPageReservation:
    def test_rolling_window_unblocks_285k_and_medium_tool_turns_under_tier2(self):
        tier2_stub = SimpleNamespace(max_hbm_pages=1280)
        prompt_285k = [1] * (278 * 1024 + 512)  # 279 total pages
        prompt_tool_24k = [2] * (24 * 1024)     # 24 total pages
        prompt_warm_2k = [3] * (2 * 1024)       # 2 total pages

        # WITHOUT Tier-2: 120 free pages CANNOT admit a 279-page cold prompt
        plan_no_t2 = plan_pending_admissions_v3(
            [prompt_285k, prompt_tool_24k],
            free_unpinned_pages=120,
            evictable_cached_pages=0,
            active_decode_count=16,
            max_batch_slots_available=4,
            tiered_kv=None,
        )
        assert plan_no_t2.admitted_indices == [1]
        assert plan_no_t2.rolling_window_applied is False

        # WITH Tier-2 DDR5 backing: 285K cold prompt is charged only rolling_window=32 pages,
        # admitting 285K (32) + 24K tool turn (24) + 2K warm (2) = 58 pages, leaving 62 >= 16 headroom!
        ctrl = PrefixAwareAdmissionControllerV3(max_hol_skips=8)

        @dataclass
        class _Req:
            req_id: str
            prompt_tokens: list[int]

        plan_t2 = ctrl.plan_from_requests(
            [
                _Req("cold-285k", prompt_285k),
                _Req("tool-24k", prompt_tool_24k),
                _Req("warm-2k", prompt_warm_2k),
            ],
            free_unpinned_pages=120,
            evictable_cached_pages=0,
            active_decode_count=16,
            max_batch_slots_available=4,
            tiered_kv=tier2_stub,
        )
        assert plan_t2.admitted_indices == [0, 1, 2]
        assert plan_t2.rolling_window_applied is True
        assert plan_t2.per_candidate_new_pages == [279, 24, 2]
        assert plan_t2.per_candidate_charged_pages == (ROLLING_PREFILL_WINDOW_PAGES, 24, 2)
        assert plan_t2.free_unpinned_pages_used == 32 + 24 + 2
        assert 120 - plan_t2.free_unpinned_pages_used >= 16

    def test_rolling_window_enforces_active_decode_headroom_floor_max_8_or_active(self):
        tier2_stub = SimpleNamespace(max_hbm_pages=1280)
        prompt_285k = [1] * (278 * 1024 + 100)  # 279 pages -> rolling charge 32

        # With active_decode_count=2, headroom floor is max(8, 2) = 8 -> needs 32 + 8 = 40 pages
        assert DEFAULT_MIN_DECODE_HEADROOM_PAGES == 8
        plan_short = plan_pending_admissions_v3(
            [prompt_285k],
            free_unpinned_pages=39,
            evictable_cached_pages=0,
            active_decode_count=2,
            max_batch_slots_available=4,
            tiered_kv=tier2_stub,
        )
        assert plan_short.admitted_indices == []

        plan_exact = plan_pending_admissions_v3(
            [prompt_285k],
            free_unpinned_pages=40,
            evictable_cached_pages=0,
            active_decode_count=2,
            max_batch_slots_available=4,
            tiered_kv=tier2_stub,
        )
        assert plan_exact.admitted_indices == [0]
        assert 40 - plan_exact.free_unpinned_pages_used == 8

        # With active_decode_count=16, headroom floor is max(8, 16) = 16 -> needs 32 + 16 = 48 pages
        plan_16_short = plan_pending_admissions_v3(
            [prompt_285k],
            free_unpinned_pages=47,
            evictable_cached_pages=0,
            active_decode_count=16,
            max_batch_slots_available=4,
            tiered_kv=tier2_stub,
        )
        assert plan_16_short.admitted_indices == []

        plan_16_exact = plan_pending_admissions_v3(
            [prompt_285k],
            free_unpinned_pages=48,
            evictable_cached_pages=0,
            active_decode_count=16,
            max_batch_slots_available=4,
            tiered_kv=tier2_stub,
        )
        assert plan_16_exact.admitted_indices == [0]
        assert 48 - plan_16_exact.free_unpinned_pages_used == 16

    def test_over_total_pool_capacity_prompt_fails_fast_even_with_tier2(self):
        tier2_stub = SimpleNamespace(max_hbm_pages=256)
        oversized = [9] * (300 * 1024)  # 300 pages > 256 total pool capacity
        normal = [4] * (16 * 1024)      # 16 pages <= 256

        plan = plan_pending_admissions_v3(
            [oversized, normal],
            free_unpinned_pages=200,
            evictable_cached_pages=0,
            active_decode_count=4,
            max_batch_slots_available=4,
            tiered_kv=tier2_stub,
            total_pool_capacity=256,
        )
        # Oversized prompt MUST NOT get rolling-window admission; valid prompt behind it passes
        assert plan.admitted_indices == [1]
        assert plan.over_capacity_indices == (0,)

        # Alone on engine -> rejected cleanly (no admission), preserving idle fail-fast contract
        plan_alone = plan_pending_admissions_v3(
            [oversized],
            free_unpinned_pages=200,
            evictable_cached_pages=0,
            active_decode_count=0,
            max_batch_slots_available=4,
            tiered_kv=tier2_stub,
            total_pool_capacity=256,
        )
        assert plan_alone.admitted_indices == []
        assert plan_alone.over_capacity_indices == (0,)

    def test_compute_rolling_prefill_reserved_pages_shared_helper(self):
        sessions = {
            # 285K cold prompt at pos=16K -> 279 total pages, 16 allocated -> 263 remaining -> capped at 32
            "cold-1": SimpleNamespace(
                session_id="cold-1",
                prefill_tokens=[1] * (278 * 1024 + 512),
                page_table=list(range(16)),
            ),
            # 285K cold prompt near finish -> 279 total pages, 265 allocated -> 14 remaining (< 32)
            "cold-2": SimpleNamespace(
                session_id="cold-2",
                prefill_tokens=[2] * (278 * 1024 + 512),
                page_table=list(range(265)),
            ),
            # Active decode session (no prefill_tokens) -> 0 reserved
            "dec-1": SimpleNamespace(
                session_id="dec-1",
                prefill_tokens=[],
                page_table=list(range(200)),
            ),
            # Prefill session already backed by full page_table -> 0 reserved
            "ready-1": SimpleNamespace(
                session_id="ready-1",
                prefill_tokens=[3] * (8 * 1024),
                page_table=list(range(8)),
            ),
        }
        assert compute_rolling_prefill_reserved_pages(sessions, page_size=1024, window_pages=32) == 32 + 14
        # Works identically for list/iterable input
        assert (
            compute_rolling_prefill_reserved_pages(list(sessions.values()), page_size=1024, window_pages=32)
            == 46
        )
        # Excludes named session (for engine.ensure_pages self-exclusion)
        assert (
            compute_rolling_prefill_reserved_pages(
                sessions, page_size=1024, window_pages=32, exclude_session_id="cold-1"
            )
            == 14
        )
        # Full unwindowed mode matches legacy reservation (263 + 14 = 277)
        assert (
            compute_rolling_prefill_reserved_pages(
                sessions, page_size=1024, window_pages=32, use_rolling_window=False
            )
            == 263 + 14
        )
        assert compute_rolling_prefill_reserved_pages({}, page_size=1024, window_pages=32) == 0
        assert compute_rolling_prefill_reserved_pages(None, page_size=1024, window_pages=32) == 0


# ---------------------------------------------------------------------------
# 5. Production Cython translation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "module",
    [planner_mod, admission_mod, storm_mod, fair_mod],
    ids=[
        "adaptive_chunked_prefill_planner",
        "admission",
        "prefill_storm_guard",
        "fair_batch_prefill",
    ],
)
def test_prefill_modules_translate_with_build_directives(module, tmp_path):
    src_path = Path(module.__file__)

    pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    staged = tmp_path / src_path.name
    shutil.copyfile(src_path, staged)
    cythonize(
        [Extension(f"_l2_cy_{src_path.stem}", [str(staged)])],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    assert staged.with_suffix(".c").stat().st_size > 0
