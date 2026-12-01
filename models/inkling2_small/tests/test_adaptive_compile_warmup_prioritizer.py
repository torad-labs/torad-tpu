"""Exercise warmup scheduling and the cold-compile shield without a TPU."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

import pytest

from models.inkling2_small.serving import adaptive_compile_warmup_prioritizer as warmup
from models.inkling2_small.serving.warmup_planner import (
    DecodeShape, PrefillShape, TieredWarmupPlan, WarmupTier,
)


def test_budget_reserves_baseline_shapes_and_greedily_picks_highest_stall_value():
    baseline_prefill = PrefillShape(1, 256, "last")
    baseline_decode = DecodeShape(1, "full_vocab", plain=True)
    expensive = PrefillShape(1, 1024, "last")
    promoted = DecodeShape(8, "full_vocab")
    more_frequent = DecodeShape(4, "full_vocab")
    room = PrefillShape(1, 512, "last")
    base = TieredWarmupPlan(
        WarmupTier((baseline_prefill,), (baseline_decode, more_frequent), slot_page_helpers=True),
        WarmupTier((expensive, room), (promoted,)),
    )
    priority = warmup.TrafficDrivenWarmupPrioritizerV3()
    for shape, hits, ms in [
        (baseline_prefill, 1, 4), (baseline_decode, 1, 3),
        (expensive, 30, 25), (promoted, 5, 10), (more_frequent, 10, 4), (room, 35, 1),
    ]:
        priority.record_shape_hit(shape, weight=hits)
        priority.mark_compiled(shape, compile_ms=ms)

    plan = priority.reprioritize_warmup_plan(base, essential_budget_ms=18)

    assert plan.essential == WarmupTier((baseline_prefill, room), (baseline_decode, promoted), True)
    assert plan.secondary == WarmupTier((expensive,), (more_frequent,))
    minimal = priority.reprioritize_warmup_plan(base, essential_budget_ms=0)
    assert minimal.essential == WarmupTier((baseline_prefill,), (baseline_decode,), True)


def test_empirical_shapes_only_expand_within_envelope_and_observed_traffic_orders_secondary():
    baseline = PrefillShape(1, 256, "last")
    cold = PrefillShape(4, 512, "last")
    warm = PrefillShape(1, 1024, "last")
    empirical = PrefillShape(2, 768, "none")
    oversized_batch = PrefillShape(5, 512, "last")
    oversized_query = PrefillShape(1, 1025, "last")
    small_decode = DecodeShape(8, "top_p")
    empirical_decode = DecodeShape(5, "top_p")
    base = TieredWarmupPlan(
        WarmupTier((baseline,), ()),
        WarmupTier((cold, warm), (small_decode,), slot_page_helpers=True),
    )
    priority = warmup.TrafficDrivenWarmupPrioritizerV3()
    for shape, hits in [
        (warm, 5), (empirical, 20), (empirical_decode, 7),
        (oversized_batch, 1_000), (oversized_query, 1_000), (DecodeShape(9, "top_p"), 1_000),
    ]:
        priority.record_shape_hit(shape, weight=hits, now=7)

    plan = priority.reprioritize_warmup_plan(base, essential_budget_ms=0)
    assert plan.essential.prefill == (baseline,)
    assert plan.secondary.prefill == (empirical, warm, cold)
    assert plan.secondary.decode == (empirical_decode, small_decode)
    assert plan.secondary.slot_page_helpers


def test_exact_compiled_shape_takes_precedence_even_during_live_decodes():
    priority = warmup.TrafficDrivenWarmupPrioritizerV3()
    requested = DecodeShape(3, "full_vocab")
    assert not priority.is_compiled(requested)
    priority.mark_compiled(requested)
    priority.mark_compiled(DecodeShape(4, "full_vocab"))
    decision = priority.resolve_runtime_shape(requested, active_interactive_decodes=2)
    assert priority.is_compiled(requested)
    assert (decision.action, decision.target_shape) == ("execute_exact", requested)
    assert not decision.avoided_compile_stall and decision.padding_overhead_ratio == 1.0


def test_prefill_shield_uses_smallest_q_and_never_changes_batch_or_requires_missing_logits():
    priority = warmup.TrafficDrivenWarmupPrioritizerV3()
    for shape in [
        PrefillShape(2, 600, "last"), PrefillShape(1, 599, "last"),
        PrefillShape(2, 300, "all"), PrefillShape(2, 512, "none"),
        PrefillShape(2, 512, "last"), PrefillShape(2, 255, "last"),
    ]:
        priority.mark_compiled(shape)

    request = PrefillShape(2, 256, "none")
    decision = priority.resolve_runtime_shape(request, active_interactive_decodes=1)
    assert (decision.action, decision.target_shape, decision.padding_overhead_ratio) == (
        "pad_to_compiled", PrefillShape(2, 512, "none"), 2.0,
    )
    assert decision.avoided_compile_stall
    assert priority.resolve_runtime_shape(
        PrefillShape(2, 300, "none"), active_interactive_decodes=1,
    ).target_shape == PrefillShape(2, 512, "none")
    assert priority.resolve_runtime_shape(
        PrefillShape(2, 513, "none"), active_interactive_decodes=1,
    ).target_shape == PrefillShape(2, 600, "last")
    assert priority.resolve_runtime_shape(
        PrefillShape(2, 200, "last"), active_interactive_decodes=1, max_padding_ratio=1.1,
    ).action == "compile_cold"


def test_decode_shield_preserves_mode_shared_prefix_and_plain_kernel_choice():
    priority = warmup.TrafficDrivenWarmupPrioritizerV3()
    for shape in (
        DecodeShape(4, "greedy", shared_prefix=True, plain=True),
        DecodeShape(4, "top_p", shared_prefix=False, plain=True),
        DecodeShape(4, "top_p", shared_prefix=True, plain=False),
        DecodeShape(8, "top_p", shared_prefix=True, plain=True),
        DecodeShape(12, "top_p", shared_prefix=True, plain=True),
    ):
        priority.mark_compiled(shape)
    request = DecodeShape(6, "top_p", shared_prefix=True, plain=True)

    decision = priority.resolve_runtime_shape(request, active_interactive_decodes=1)
    assert decision.action == "pad_to_compiled"
    assert decision.target_shape == DecodeShape(8, "top_p", shared_prefix=True, plain=True)
    assert decision.avoided_compile_stall
    assert decision.padding_overhead_ratio == pytest.approx(8 / 6)

    restricted = priority.resolve_runtime_shape(request, active_interactive_decodes=1, max_padding_ratio=1.25)
    idle = priority.resolve_runtime_shape(request, active_interactive_decodes=0)
    assert restricted.action == idle.action == "compile_cold"
    assert restricted.target_shape == idle.target_shape == request
    assert not restricted.avoided_compile_stall and not idle.avoided_compile_stall
    assert priority.stats()["cold_compiles_triggered"] == 2
    assert priority.stats()["cold_stalls_avoided"] == 1


def test_profile_decays_across_restarts_without_claiming_executables_are_compiled(tmp_path):
    path = tmp_path / "telemetry" / "warmup.json"
    hot = PrefillShape(2, 512, "none")
    initial = warmup.TrafficDrivenWarmupPrioritizerV3()
    initial.record_shape_hit(hot, weight=10, now=12)
    initial.mark_compiled(hot, compile_ms=8_100)
    initial.save_profile(path, decay_factor=0.8)

    restored = warmup.TrafficDrivenWarmupPrioritizerV3()
    restored.record_shape_hit(hot, weight=1, now=13)
    assert restored.load_profile(path) == 1
    assert restored.load_profile(path) == 1  # Loading history is idempotent.
    assert not restored.is_compiled(hot)
    tracked, = restored.stats()["top_hot_shapes"]
    assert tracked["hit_count"] == 9 and tracked["estimated_compile_ms"] == 8_100
    assert tracked["last_seen_ts"] == 13 and not tracked["compiled"]
    assert initial.stats()["top_hot_shapes"][0]["hit_count"] == 10

    restored.save_profile(path, decay_factor=0.5)
    third = warmup.TrafficDrivenWarmupPrioritizerV3()
    assert third.load_profile(path) == 1
    assert third.stats()["top_hot_shapes"][0]["hit_count"] == 4.5


def test_unreadable_profiles_do_not_erase_live_or_historical_traffic(tmp_path):
    path = tmp_path / "profile.json"
    priority = warmup.TrafficDrivenWarmupPrioritizerV3()
    shape = DecodeShape(3, "top_p")
    priority.record_shape_hit(shape, weight=1, now=5)
    assert priority.load_profile(path) == 0
    for broken in ("{broken", '{"version":1,"shapes":[{"hit_count":-2}]}', "[]"):
        path.write_text(broken)
        assert priority.load_profile(path) == 0
        assert priority.stats()["tracked_count"] == 1


def test_failed_atomic_profile_replace_preserves_last_valid_state(tmp_path, monkeypatch):
    path = tmp_path / "profile.json"
    shape = DecodeShape(2, "full_vocab")
    priority = warmup.TrafficDrivenWarmupPrioritizerV3()
    priority.record_shape_hit(shape)
    priority.save_profile(path)
    original = json.loads(path.read_text())

    def fail(*_):
        raise OSError("injected rename failure")

    monkeypatch.setattr(warmup.os, "replace", fail)
    priority.record_shape_hit(DecodeShape(9, "full_vocab"))
    with pytest.raises(OSError, match="injected"):
        priority.save_profile(path)
    assert json.loads(path.read_text()) == original
    assert list(tmp_path.iterdir()) == [path]


def test_concurrent_hits_and_compile_marks_are_not_lost():
    priority = warmup.TrafficDrivenWarmupPrioritizerV3()
    shape = PrefillShape(1, 512, "last")

    def observe(ts):
        priority.record_shape_hit(shape, now=ts)
        priority.mark_compiled(shape)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(observe, range(100)))
    snapshot = priority.stats()
    assert snapshot["compiled_count"] == snapshot["tracked_count"] == 1
    tracked, = snapshot["top_hot_shapes"]
    assert tracked["hit_count"] == 100 and tracked["last_seen_ts"] == 99


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = tmp_path / Path(warmup.__file__).name
    shutil.copyfile(warmup.__file__, source)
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


def test_compiled_residency_and_padding_are_specific_to_page_bucket_and_flags():
    priority = warmup.TrafficDrivenWarmupPrioritizerV3()
    shape = DecodeShape(4, "top_p")
    spec = warmup.ShapeCompileSpec(shape, page_bucket=128, flags="quest")
    priority.record_shape_hit(spec, weight=3)
    priority.mark_compiled(shape, page_bucket=128, flags="quest")
    assert priority.is_compiled(spec)
    assert not priority.is_compiled(shape)
    assert not priority.is_compiled(shape, page_bucket=256, flags="quest")
    for page, flags, action in [(128, "quest", "pad_to_compiled"), (256, "quest", "compile_cold"),
                                (128, "dense", "compile_cold")]:
        decision = priority.resolve_runtime_shape(
            DecodeShape(3, "top_p"), active_interactive_decodes=1, page_bucket=page, flags=flags,
        )
        assert decision.action == action


def test_telemetry_and_residency_are_bounded_and_profile_hits_saturate(tmp_path):
    path = tmp_path / "profile.json"
    priority = warmup.TrafficDrivenWarmupPrioritizerV3(max_tracked_shapes=2)
    shape = DecodeShape(4, "top_p")
    for page in (64, 128, 64, 256):
        priority.record_shape_hit(shape, page_bucket=page, weight=1e308)
        priority.mark_compiled(shape, page_bucket=page)
    assert priority.stats()["tracked_count"] == 2
    assert not priority.is_compiled(shape, page_bucket=128)
    assert priority.is_compiled(shape, page_bucket=64)
    profile = priority.export_profile(decay_factor=1)
    assert {row["shape"]["page_bucket"] for row in profile["shapes"]} == {64, 256}
    assert {row["hit_count"] for row in profile["shapes"]} == {1e15}
    json.dumps(profile, allow_nan=False)

    priority.save_profile(path, decay_factor=1)
    restored = warmup.TrafficDrivenWarmupPrioritizerV3(max_tracked_shapes=1)
    assert restored.load_profile(path) == 1
    assert restored.stats()["tracked_count"] == 1
    assert not restored.is_compiled(shape, page_bucket=256)
    restored.record_shape_hit(shape, page_bucket=256, weight=1e308)
    assert restored.stats()["top_hot_shapes"][0]["hit_count"] == 1e15
