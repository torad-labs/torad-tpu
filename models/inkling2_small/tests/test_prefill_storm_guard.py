"""Unit tests for graceful prefill-storm protection (wall-time pacing, two-lane admission, single-pass selection)."""

from __future__ import annotations

from models.inkling2_small.serving.prefill_storm_guard import (
    PrefillStormGuard,
    choose_prefill_pass_indices,
    filter_two_lane_admission_indices,
)


def test_wall_time_pacing_caps_prefill_share_under_decode_load():
    guard = PrefillStormGuard(
        max_prefill_time_share=0.25,
        min_decode_steps_per_prefill=4,
        max_decode_steps_without_prefill=16,
    )
    # Idle decode -> always allow prefill
    assert guard.should_interleave_prefill(has_active_decode=False) is True

    # Simulate 200ms heavy prefill slice while decode is active -> puts credit at -0.200s
    guard.record_prefill_slice(0.200, while_decode_active=True)

    # At 60ms/decode-step and 25% prefill share, each decode step earns 20ms credit.
    # Need 10 decode steps (600ms decode = 75% share) before next prefill slice!
    allowed_at_step = None
    for step in range(1, 15):
        guard.record_decode_step(0.060, has_waiting_prefill=True)
        if guard.should_interleave_prefill(has_active_decode=True):
            allowed_at_step = step
            break
    assert allowed_at_step == 10
    assert guard.prefill_deferrals >= 6


def test_wall_time_pacing_starvation_floor_guarantees_progress():
    guard = PrefillStormGuard(
        max_prefill_time_share=0.25,
        min_decode_steps_per_prefill=4,
        max_decode_steps_without_prefill=12,
    )
    # Massive 1.0s prefill debt, tiny 1ms decode steps
    guard.record_prefill_slice(1.0, while_decode_active=True)
    allowed = False
    for _ in range(12):
        guard.record_decode_step(0.001, has_waiting_prefill=True)
        if guard.should_interleave_prefill(has_active_decode=True):
            allowed = True
            break
    assert allowed is True


def test_two_lane_admission_caps_heavy_cold_prefills_while_passing_warm_turns():
    # Candidates: 4 heavy cold (50K each) + 3 warm cached turns (120..1800 cold tokens)
    cands = [0, 1, 2, 3, 4, 5, 6]
    cold = [50_000, 120, 80_000, 500, 100_000, 1800, 40_000]
    kept, deferred = filter_two_lane_admission_indices(
        cands,
        cold,
        active_heavy_prefills=0,
        max_concurrent_heavy_prefills=2,
        warm_cold_tokens_threshold=2048,
    )
    # First 2 heavy (0, 2) + ALL 3 warm (1, 3, 5) admitted; heavy (4, 6) deferred cleanly!
    assert kept == [0, 1, 2, 3, 5]
    assert deferred == 2

    # When 2 heavy prefills are already in flight, ONLY warm turns enter!
    kept2, deferred2 = filter_two_lane_admission_indices(
        [0, 1, 2],
        [45_000, 250, 90_000],
        active_heavy_prefills=2,
        max_concurrent_heavy_prefills=2,
        warm_cold_tokens_threshold=2048,
    )
    assert kept2 == [1]
    assert deferred2 == 2


def test_choose_prefill_pass_coalesces_warm_only_and_never_runs_multi_heavy():
    # Mix of heavy cold + 3 warm suffixes -> coalesces ONLY the warm suffixes in ONE pass!
    sel = choose_prefill_pass_indices(
        [100_000, 180, 75_000, 420, 90],
        has_active_decode=True,
        active_token_budget=512,
        coalesced_max_chunk=512,
        coalesced_batch_size=4,
    )
    assert sel.mode == "coalesced_warm"
    assert sel.indices == (1, 3, 4)

    # All heavy cold prefills -> picks SINGLE shortest-remaining job, bounded to 512 tokens (no 16-tok loop!)
    sel_heavy = choose_prefill_pass_indices(
        [120_000, 35_000, 80_000, 60_000],
        has_active_decode=True,
        active_token_budget=512,
    )
    assert sel_heavy.mode == "single_srtf"
    assert sel_heavy.indices == (1,)
    assert sel_heavy.token_budget == 512

    # Idle decode -> single SRTF gets full 2048-token chunk
    sel_idle = choose_prefill_pass_indices(
        [120_000, 35_000],
        has_active_decode=False,
        idle_token_budget=2048,
    )
    assert sel_idle.mode == "single_srtf"
    assert sel_idle.indices == (1,)
    assert sel_idle.token_budget == 2048

    # Anti-starvation: after 8 head-of-line skips, head job (0) runs
    sel_hol = choose_prefill_pass_indices(
        [120_000, 1_000],
        has_active_decode=True,
        head_hol_skips=8,
        max_hol_skips=8,
    )
    assert sel_hol.mode == "single_srtf"
    assert sel_hol.indices == (0,)
