from dataclasses import fields, replace
import json
from pathlib import Path
import shutil
import zlib

import pytest

from models.inkling2_small.serving import compile_cache_manifest as manifest
from models.inkling2_small.serving.compile_cache_manifest import (
    ABIEnvironmentSpec,
    WarmupCoverageAuditorV3,
    XLAShapeDescriptor,
    build_expected_serving_shape_matrix,
)


@pytest.fixture
def abi():
    return ABIEnvironmentSpec("0.9.0", 4, "hybrid", "packed", True, 7, 320, "a" * 64)


def test_fingerprints_change_for_every_abi_input(abi):
    shape = XLAShapeDescriptor("dspark_decode", 4, 8, 320, adaptive_verify=True)
    digest = shape.shape_digest(abi)
    assert len(digest) == 64 and digest == f"{int(digest, 16):064x}"
    assert shape.shape_digest(replace(abi)) == digest
    for field in fields(abi):
        value = getattr(abi, field.name)
        changed = (
            not value if isinstance(value, bool)
            else value + 1 if isinstance(value, int)
            else value + "b"
        )
        other = replace(abi, **{field.name: changed})
        assert other.abi_digest() != abi.abi_digest()
        assert shape.shape_digest(other) != digest


def test_changing_only_the_warmup_tier_preserves_the_executable_key(abi):
    shape = XLAShapeDescriptor("prefill", 1, 256, 320)
    digest = shape.shape_digest(abi)
    assert replace(shape, tier="background").shape_digest(abi) == digest
    for name, value in {
        "program_kind": "prefill_commit",
        "batch_bucket": 2,
        "q_len": 512,
        "page_bucket": 160,
        "logits_mode": "last",
        "use_padded_prefill": False,
        "stochastic_mode": "top_p",
        "adaptive_verify": True,
        "shared_prefix": True,
    }.items():
        assert replace(shape, **{name: value}).shape_digest(abi) != digest


def test_matrix_matches_serving_buckets_and_draft_shape(abi):
    matrix = build_expected_serving_shape_matrix(abi)
    assert len({shape.shape_digest(abi) for shape in matrix}) == len(matrix)
    assert {shape.tier for shape in matrix} == {"essential", "background"}
    # When DSpark is active (`draft_depth > 0`), plain decode folds into `dspark_decode` via `anchor_only`.
    assert {shape.program_kind for shape in matrix} == {
        "prefill", "prefill_commit", "dspark_decode",
    }
    assert {s.q_len for s in matrix if s.program_kind == "prefill"} == {
        16, 64, 256, 512, 1024, 2048,
    }
    assert {s.page_bucket for s in matrix if s.program_kind != "prefill_commit"} == {320}
    assert XLAShapeDescriptor("prefill", 1, 2048, 320, logits_mode="last") in matrix
    # Every prefill chunk returns last-token logits; there is no logits-free variant.
    assert {s.logits_mode for s in matrix if s.program_kind == "prefill"} == {"last"}
    assert XLAShapeDescriptor("prefill", 1, 256, 320, logits_mode="last", tier="background") in matrix
    assert XLAShapeDescriptor(
        "prefill", 4, 512, 320, logits_mode="last", tier="background",
    ) in matrix
    assert XLAShapeDescriptor(
        "dspark_decode", 4, 8, 320, stochastic_mode="full_vocab", adaptive_verify=False,
        shared_prefix=True, tier="background",
    ) in matrix
    assert XLAShapeDescriptor(
        "dspark_decode", 8, 8, 320, stochastic_mode="full_vocab", adaptive_verify=False,
        shared_prefix=True, tier="background",
    ) in matrix
    assert XLAShapeDescriptor("prefill_commit", 1, 2048, 0, logits_mode="none") in matrix
    assert XLAShapeDescriptor("prefill_commit", 1, 256, 0, logits_mode="none", tier="background") in matrix


def test_matrix_honors_selected_buckets_and_plain_decode(abi):
    matrix = build_expected_serving_shape_matrix(
        replace(abi, draft_depth=0, max_pages_per_seq=64),
        prefill_chunks=(256, 256), batch_buckets=(1, 2, 2), essential_batches=(2,),
    )
    assert {s.program_kind for s in matrix} == {"prefill", "plain_decode"}
    assert {s.page_bucket for s in matrix} == {64}
    assert {s.q_len for s in matrix if s.program_kind == "prefill"} == {256}
    assert {s.batch_bucket for s in matrix if s.tier == "essential"} == {2}
    assert all(s.q_len == 1 and not s.adaptive_verify for s in matrix if s.program_kind == "plain_decode")


def test_cold_dispatch_recommends_smallest_compatible_warm_padding(abi):
    shape = XLAShapeDescriptor("prefill", 1, 64, 32, logits_mode="last")
    near = replace(shape, q_len=128, tier="background")
    far = replace(shape, q_len=256)
    auditor = WarmupCoverageAuditorV3(abi, [shape, near, far])
    assert auditor.mark_warm(far, compile_ms=4) == far.shape_digest(abi)
    auditor.mark_warm(near, compile_ms=2)

    miss = auditor.check_before_dispatch(shape)
    assert not miss.is_warm
    assert miss.shape_digest == shape.shape_digest(abi)
    assert miss.tier == "essential"
    assert miss.fallback_suggestion == near

    hit = auditor.check_before_dispatch(replace(near, tier="ad_hoc"))
    assert hit.is_warm and hit.tier == "background" and hit.fallback_suggestion is None
    report = auditor.coverage_report()
    assert (report["essential_warm"], report["essential_total"]) == (1, 2)
    assert report["essential_coverage_ratio"] == 0.5
    assert (report["background_warm"], report["background_total"]) == (1, 1)
    assert report["background_coverage_ratio"] == 1.0
    assert report["warm_dispatch_hits"] == 1
    assert report["unexpected_compile_misses"] == 1
    assert report["fallback_rescues_suggested"] == 1
    assert report["total_compile_ms"] == 6


def test_padding_cannot_change_modes_or_shrink_any_dimension(abi):
    shape = XLAShapeDescriptor("dspark_decode", 4, 8, 32, stochastic_mode="full_vocab")
    auditor = WarmupCoverageAuditorV3(abi, [])
    larger = replace(shape, batch_bucket=8, q_len=16, page_bucket=64)
    for name, value in {
        "program_kind": "plain_decode", "logits_mode": "last",
        "use_padded_prefill": False, "stochastic_mode": "top_p",
        "adaptive_verify": True, "shared_prefix": True,
        "batch_bucket": 2, "q_len": 4, "page_bucket": 16,
    }.items():
        auditor.mark_warm(replace(larger, **{name: value}))
    miss = auditor.check_before_dispatch(shape)
    assert not miss.is_warm and miss.tier is None and miss.fallback_suggestion is None
    report = auditor.coverage_report()
    assert report["essential_total"] == report["background_total"] == 0
    assert report["fallback_rescues_suggested"] == 0


def test_manifest_round_trip_merges_warm_shapes_and_reclassifies_tiers(abi, tmp_path):
    first = XLAShapeDescriptor("prefill", 1, 256, 320)
    second = XLAShapeDescriptor("plain_decode", 1, 1, 320)
    ad_hoc = replace(first, q_len=128, tier="ad_hoc")
    original = WarmupCoverageAuditorV3(abi, [first, second])
    original.mark_warm(first, compile_ms=40)
    original.mark_warm(ad_hoc, compile_ms=8)
    path = tmp_path / "compile_manifest.json"
    saved = original.save_manifest(path)
    assert saved == json.loads(path.read_bytes())
    assert list(tmp_path.iterdir()) == [path]
    original.save_manifest(str(path))
    assert json.loads(path.read_bytes()) == saved

    recovered = WarmupCoverageAuditorV3(abi, [replace(first, tier="background"), second])
    recovered.mark_warm(second, compile_ms=2)
    report = recovered.load_and_reconcile_manifest(str(path))
    assert report["abi_matched"] and report["restored_shapes"] == 2
    assert recovered.check_before_dispatch(first).tier == "background"
    assert recovered.check_before_dispatch(second).is_warm
    assert recovered.check_before_dispatch(ad_hoc).tier == "ad_hoc"
    assert recovered.load_and_reconcile_manifest(path)["restored_shapes"] == 0
    assert recovered.coverage_report()["total_compile_ms"] == 50


@pytest.mark.parametrize("field,value", [
    ("jax_version", "0.9.1"), ("global_kv_mode", "other"), ("libtpu_flags_sha256", "b" * 64),
])
def test_manifest_with_stale_abi_cannot_mark_shapes_warm(abi, tmp_path, field, value):
    shape = XLAShapeDescriptor("prefill", 1, 256, 320)
    original = WarmupCoverageAuditorV3(abi, [shape])
    original.mark_warm(shape)
    path = tmp_path / "compile_manifest.json"
    original.save_manifest(path)

    recovered = WarmupCoverageAuditorV3(replace(abi, **{field: value}), [shape])
    report = recovered.load_and_reconcile_manifest(path)
    assert not report["abi_matched"] and report["restored_shapes"] == 0
    assert not recovered.check_before_dispatch(shape).is_warm


@pytest.mark.parametrize("corruption", ["missing", "truncated", "crc", "shape_digest"])
def test_invalid_manifest_cannot_partially_restore(abi, tmp_path, corruption):
    shape = XLAShapeDescriptor("prefill", 1, 256, 320)
    other = replace(shape, q_len=512)
    original = WarmupCoverageAuditorV3(abi, [shape, other])
    original.mark_warm(shape)
    original.mark_warm(other)
    path = tmp_path / "compile_manifest.json"
    if corruption != "missing":
        saved = original.save_manifest(path)
        if corruption == "truncated":
            path.write_bytes(path.read_bytes()[:50])
        elif corruption == "crc":
            saved["shapes"].pop()
            path.write_text(json.dumps(saved), encoding="utf-8")
        else:
            del saved["crc32"]
            saved["shapes"][-1]["shape_digest"] = "0" * 64
            payload = json.dumps(saved, sort_keys=True, separators=(",", ":")).encode("utf-8")
            saved["crc32"] = f"{zlib.crc32(payload):08x}"
            path.write_text(json.dumps(saved), encoding="utf-8")

    recovered = WarmupCoverageAuditorV3(abi, [shape, other])
    assert recovered.load_and_reconcile_manifest(path)["restored_shapes"] == 0
    assert recovered.coverage_report()["essential_warm"] == 0


def test_warmup_auditor_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython")
    from Cython.Build import cythonize

    source = tmp_path / "compile_cache_manifest.py"
    shutil.copyfile(Path(manifest.__file__), source)
    cythonize(
        [str(source)],
        compiler_directives={
            "language_level": 3, "annotation_typing": False,
            "binding": True, "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    assert source.with_suffix(".c").stat().st_size > 0
