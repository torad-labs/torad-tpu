"""Check KV integrity and idle scheduling against CPU page payloads."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
from threading import Event
from zlib import crc32

import numpy as np
import pytest

from models.inkling2_small.serving import kv_page_checksum_scrubber as scrubber


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def page(seed=0):
    k = np.arange(seed, seed + 8, dtype=np.int8).reshape(2, 4)
    v = np.arange(seed, seed + 8, dtype=np.uint8).reshape(2, 4)
    return k, v, np.ones(2, dtype=np.float16), np.ones(2, dtype=np.float32)


def test_fingerprint_uses_logical_order_for_contiguous_and_strided_payloads():
    k = np.arange(120_000, dtype=np.int8).reshape(300, 400)[::-1, ::2]
    v = np.asfortranarray(k.astype(np.uint8))
    ks = np.array([0x3F80, 0x4000, 0x0080, 0x0001], dtype=">u2")[::-2]
    vs = np.array(1.25, dtype=np.float32)
    arrays = k, v, ks, vs

    expected = (*(crc32(a.tobytes(order="C")) for a in arrays), sum(a.nbytes for a in arrays), True)
    assert scrubber.compute_kv_arrays_fingerprint(*arrays) == expected
    assert scrubber.compute_kv_arrays_fingerprint(*(a.copy(order="C") for a in arrays)) == expected
    assert scrubber.compute_kv_arrays_fingerprint(k, v)[2:] == (0, 0, k.nbytes + v.nbytes, True)


@pytest.mark.parametrize(
    "bad_scale",
    [
        np.array([np.nan], dtype=np.float16),
        np.array([-np.inf], dtype=np.float32),
        np.array([0x7F80], dtype=np.uint16),  # +Inf in raw bfloat16
        np.array([0xFF81], dtype=">u2"),  # NaN in big-endian raw bfloat16
    ],
)
def test_nonfinite_scales_are_rejected_at_registration_and_quarantined_on_read(bad_scale):
    s = scrubber.KVPageIntegrityScrubberV3()
    k, v, _, vs = page()
    assert scrubber.compute_kv_arrays_fingerprint(k, v, bad_scale, vs)[-1] is False
    with pytest.raises(ValueError, match="non-finite"):
        s.register_page(b"p", k, v, bad_scale, vs)
    assert s.stats()["tracked_pages"] == 0

    good_scale = np.zeros_like(bad_scale)
    s.register_page(b"p", k, v, good_scale, vs)
    evicted = []
    result = s.verify_page(b"p", k, v, bad_scale, vs, on_corrupt_evict_fn=evicted.append)
    assert not result.ok and result.quarantined and result.reason == "non_finite_scales"
    assert evicted == [b"p"] and s.is_quarantined(b"p")
    assert s.verify_page(b"p", k, v, good_scale, vs).reason == "unregistered"


@pytest.mark.parametrize(
    ("transform", "reason"),
    [
        (lambda k: k ^ 1, "crc_mismatch"),
        (lambda k: k.reshape(4, 2), "shape_or_dtype_mismatch"),
        (lambda k: k.view(np.uint8), "shape_or_dtype_mismatch"),
    ],
)
def test_checksum_and_schema_failures_quarantine_before_eviction_callback(transform, reason):
    s = scrubber.KVPageIntegrityScrubberV3()
    k, v, ks, vs = page()
    s.register_page(b"p", k, v, ks, vs)
    callback_calls = []

    def evict(key):
        assert s.is_quarantined(key)
        assert s.stats()["tracked_pages"] == 0
        callback_calls.append(key)

    result = s.verify_page(b"p", transform(k), v, ks, vs, on_corrupt_evict_fn=evict)
    assert result == scrubber.ScrubVerificationResult(b"p", False, reason, True)
    assert callback_calls == [b"p"]
    with pytest.raises(ValueError, match="quarantined"):
        s.register_page(b"p", k, v, ks, vs)
    s.forget_page(b"p")
    assert not s.is_quarantined(b"p")
    assert s.register_page(b"p", k, v, ks, vs).page_hash == b"p"


def test_empty_optional_scale_is_not_the_same_schema_as_absent_scale():
    s = scrubber.KVPageIntegrityScrubberV3()
    k, v, _, _ = page()
    s.register_page(b"p", k, v, np.empty(0, dtype=np.float16))
    assert s.verify_page(b"p", k, v).reason == "shape_or_dtype_mismatch"


def test_registration_sets_age_and_successful_direct_verification_postpones_idle_scrub():
    clock = Clock()
    clock.now = 2
    arrays = page()
    s = scrubber.KVPageIntegrityScrubberV3(min_rescrub_interval_s=10, clock=clock)
    rec = s.register_page(b"p", *arrays)
    assert rec.registered_at == rec.last_verified_at == 2 and rec.verified_count == 0
    assert rec.byte_length == sum(a.nbytes for a in arrays)

    clock.now = 10
    assert s.verify_page(b"p", *arrays).ok
    clock.now = 19.99
    assert s.run_idle_scrub_tick(fetch_page_arrays_fn=lambda _: arrays).checked_pages == 0
    clock.now = 20
    summary = s.run_idle_scrub_tick(fetch_page_arrays_fn=lambda _: arrays)
    assert summary.checked_pages == summary.healthy_pages == 1
    assert s.stats()["successful_verifications"] == 2
    assert rec.verified_count == 0  # Returned records are immutable snapshots.


def test_idle_ticks_resume_round_robin_and_respect_both_budgets():
    clock = Clock()
    s = scrubber.KVPageIntegrityScrubberV3(min_rescrub_interval_s=0, clock=clock)
    arrays = page()
    for key in (b"a", b"b", b"c"):
        s.register_page(key, *arrays)
    visits = []

    def fetch(key):
        visits.append(key)
        clock.now += 0.004
        return arrays

    tick = s.run_idle_scrub_tick(max_pages=8, max_budget_ms=5, fetch_page_arrays_fn=fetch)
    assert tick.checked_pages == tick.healthy_pages == 2
    assert tick.elapsed_ms == pytest.approx(8)
    assert visits == [b"a", b"b"]
    tick = s.run_idle_scrub_tick(max_pages=1, max_budget_ms=100, fetch_page_arrays_fn=fetch)
    assert tick.checked_pages == 1 and visits[-1] == b"c"
    s.run_idle_scrub_tick(max_pages=1, max_budget_ms=100, fetch_page_arrays_fn=fetch)
    assert visits[-1] == b"a"
    assert s.run_idle_scrub_tick(max_budget_ms=0, fetch_page_arrays_fn=fetch).checked_pages == 0


def test_idle_scrub_drops_normal_evictions_and_quarantines_unreadable_or_corrupt_pages():
    clock = Clock()
    s = scrubber.KVPageIntegrityScrubberV3(min_rescrub_interval_s=0, clock=clock)
    for key in (b"gone", b"read-error", b"dirty", b"ok"):
        s.register_page(key, *page())
    evictions = []

    def fetch(key):
        if key == b"gone":
            return None
        if key == b"read-error":
            raise OSError("could not read backing file")
        return page(1 if key == b"dirty" else 0)

    tick = s.run_idle_scrub_tick(fetch_page_arrays_fn=fetch, on_corrupt_evict_fn=evictions.append)
    assert tick.checked_pages == 4 and tick.healthy_pages == 1
    assert tick.corrupted_pages == tuple(evictions) == (b"read-error", b"dirty")
    assert s.stats()["tracked_pages"] == s.stats()["read_errors"] == 1
    assert not s.is_quarantined(b"gone")
    assert s.is_quarantined(b"read-error") and s.is_quarantined(b"dirty")


def test_late_idle_read_cannot_quarantine_replacement_registered_under_same_hash():
    s = scrubber.KVPageIntegrityScrubberV3(min_rescrub_interval_s=0, clock=Clock())
    s.register_page(b"p", *page())
    started, replacement_ready = Event(), Event()
    evictions = []

    def fetch(_):
        started.set()
        assert replacement_ready.wait(5)
        return page(1)

    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(
            s.run_idle_scrub_tick, fetch_page_arrays_fn=fetch, on_corrupt_evict_fn=evictions.append
        )
        try:
            assert started.wait(5)
            s.forget_page(b"p")
            s.register_page(b"p", *page(2))
        finally:
            replacement_ready.set()
        assert result.result().corrupted_pages == ()

    assert not evictions and not s.is_quarantined(b"p")
    assert s.verify_page(b"p", *page(2)).ok


def test_registry_and_quarantine_are_bounded_without_weakening_current_quarantines():
    s = scrubber.KVPageIntegrityScrubberV3(max_tracked_pages=2)
    for key in (b"a", b"b", b"c"):
        s.register_page(key, *page())
    assert s.stats()["tracked_pages"] == 2
    assert s.verify_page(b"a", *page()).reason == "unregistered"

    for key in (b"b", b"c", b"d"):
        if key == b"d":
            s.register_page(key, *page())
        assert not s.verify_page(key, *page(1)).ok
    assert s.stats()["quarantined_pages"] == 2
    assert not s.is_quarantined(b"b")
    assert s.is_quarantined(b"c") and s.is_quarantined(b"d")


def test_failed_eviction_callback_never_readmits_the_corrupt_page():
    s = scrubber.KVPageIntegrityScrubberV3()
    s.register_page(b"p", *page())

    def fail(_):
        raise OSError("could not remove backing page")

    assert s.verify_page(b"p", *page(1), on_corrupt_evict_fn=fail).quarantined
    assert s.is_quarantined(b"p")
    assert s.stats()["eviction_callback_errors"] == 1


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = tmp_path / Path(scrubber.__file__).name
    shutil.copyfile(scrubber.__file__, source)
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
