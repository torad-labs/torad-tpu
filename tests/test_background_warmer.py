from torad_tpu.scheduler import loop as scheduler_loop
from torad_tpu.scheduler.interface import SchedulerStatus
import io
import sys
from pathlib import Path
from threading import Event, current_thread, get_ident
from types import SimpleNamespace
import urllib.request

import pytest
from fastapi.testclient import TestClient

from torad_tpu.models.inkling2_small.loader import sharded_checkpoint
from torad_tpu.api import app as http_app, preemption
from torad_tpu import startup
from torad_tpu.config import platform as prefill_ici
from torad_tpu.engine import executor as engine_module


@pytest.fixture
def server(monkeypatch, tmp_path):
    """Run the real startup and FastAPI app without TPU, GCS, or a listening socket."""
    import jax
    import tokenizers

    cache = tmp_path / "compile"
    cache.mkdir()
    main_thread = get_ident()
    monkeypatch.setenv("TORAD_TPU_COMPILE_CACHE_DIR", str(cache))
    monkeypatch.setenv("TORAD_TPU_WEIGHTS_DIR", str(tmp_path / "weights"))
    monkeypatch.delenv("TORAD_TPU_STAGED_WARMUP", raising=False)
    monkeypatch.delenv("TORAD_TPU_COMPILE_CACHE_MIRRORS", raising=False)
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)
    monkeypatch.setattr(jax, "config", SimpleNamespace(update=lambda *_: None))
    monkeypatch.setattr(prefill_ici, "ensure_v5p_libtpu_flags", lambda: None)
    monkeypatch.setattr(sharded_checkpoint, "is_sharded_checkpoint_source", lambda _: True)

    def fake_load(_source, *, compile_cache_dir=None, cache_tag=None, **_kwargs):
        assert cache_tag == "ctx8192-int8-d0-b4"
        if compile_cache_dir is not None:
            (Path(compile_cache_dir) / "restored-cache").touch()
            _kwargs["restored_cache_keys"].add("restored-cache")
        return (None, None, tmp_path / "tokenizer.json", {})

    monkeypatch.setattr(sharded_checkpoint, "load_sharded_checkpoint", fake_load)
    monkeypatch.setattr(
        tokenizers, "Tokenizer",
        SimpleNamespace(from_file=lambda _: SimpleNamespace(get_vocab=lambda: {})),
    )

    def make_scheduler(engine, _tokenizer, **_kwargs):
        return SimpleNamespace(
            engine=engine, use_dspark=False, status=lambda: SchedulerStatus(alive=True), stop=lambda timeout: None,
        )

    monkeypatch.setattr(scheduler_loop, "AsyncLiveTPUv3Scheduler", make_scheduler)
    monkeypatch.setattr(http_app, "_probe_gcp_preempted_metadata", lambda: None)

    def run(warmup_shapes, run_uvicorn, upload, *, source="gs://test-bucket/checkpoint", export=None):
        monkeypatch.setattr(
            engine_module, "LiveTPUv3Engine",
            lambda *_args, **_kwargs: SimpleNamespace(
                num_chips=4, devices=[], warmup_shapes=warmup_shapes, close=lambda: None,
            ),
        )
        monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=run_uvicorn))
        monkeypatch.setattr(sharded_checkpoint, "upload_compile_cache_to_checkpoint", upload)
        assert http_app.run_v3_gguf_server(
            model_source=source, tokenizer_source=None, dspark_source=None,
            host="127.0.0.1", port=8090, model_id="test", max_context=8192,
            max_batch_size=4, global_kv_pages=32, kv_mode="int8", api_key=None,
            log_level="info", draft_depth=0, export_checkpoint=export,
        ) == 0

    return run, cache, main_thread


def test_health_serves_during_secondary_and_uploads_each_dirty_tier(server):
    run, cache, main_thread = server
    compiling = Event()
    release = Event()
    workers = []
    uploads = []

    def warmup_shapes(*, tier, run_dummy_exec=True, **_kwargs):
        if tier == "essential":
            assert run_dummy_exec and get_ident() == main_thread
            (cache / "essential-cache").touch()
        else:
            assert tier == "secondary" and not run_dummy_exec and get_ident() != main_thread
            workers.append(current_thread())
            compiling.set()
            assert release.wait(10)
            (cache / "secondary-cache").touch()

    def upload(directory, prefix, *, cache_tag=None, **_kwargs):
        assert get_ident() != main_thread
        assert cache_tag == "ctx8192-int8-d0-b4"
        uploads.append((prefix, {p.name for p in directory.iterdir()}))

    def run_uvicorn(app, **_kwargs):
        client = TestClient(app)
        with client:
            try:
                assert compiling.wait(10)
                health = client.get("/health")
                assert health.status_code == 200
                assert health.json()["warmup_stage"] == "ready_background_warming"
                assert client.get("/v1/models").json()["data"][0]["id"] == "test"
                warmup = client.get("/metrics").json()["warmup"]
                assert warmup["cache_uploads"] == 1
                assert warmup["cache_entries_before"] == 1
                assert warmup["cache_entries_after"] == 2
                assert warmup["background_done"] is False
            finally:
                release.set()

            # The launcher, not the ASGI lifespan, owns the warmer.
            workers[0].join()
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["warmup_stage"] == "complete"
            warmup = client.get("/metrics").json()["warmup"]
            assert warmup["background_done"] is True
            assert warmup["cache_entries_after"] == 3
            assert warmup["cache_uploads"] == 2

    run(warmup_shapes, run_uvicorn, upload)
    assert uploads == [
        ("gs://test-bucket/checkpoint", {"restored-cache", "essential-cache"}),
        ("gs://test-bucket/checkpoint", {"restored-cache", "essential-cache", "secondary-cache"}),
    ]


def test_secondary_error_does_not_take_http_out_of_service(server):
    run, cache, _ = server
    compiling = Event()
    release = Event()
    workers = []
    uploads = []

    def warmup_shapes(*, tier, run_dummy_exec=True, **_kwargs):
        if tier == "secondary":
            workers.append(current_thread())
            compiling.set()
            assert release.wait(10)
            (cache / "partial-cache").touch()
            raise RuntimeError("secondary compile failed")

    def run_uvicorn(app, **_kwargs):
        client = TestClient(app)
        with client:
            try:
                assert compiling.wait(10)
                assert client.get("/health").status_code == 200
            finally:
                release.set()

            workers[0].join()
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["warmup_stage"] == "failed"
            warmup = client.get("/metrics").json()["warmup"]
            assert warmup["error"] == "secondary compile failed"
            assert warmup["background_done"] is True
            assert warmup["cache_uploads"] == 1

    run(warmup_shapes, run_uvicorn, lambda _directory, prefix, **_kw: uploads.append(prefix))
    assert uploads == ["gs://test-bucket/checkpoint"]


@pytest.mark.parametrize("write_new_file", [False, True])
def test_legacy_engine_blocks_once_and_upload_errors_are_nonfatal(server, write_new_file):
    run, cache, main_thread = server
    calls = []
    uploads = []

    def warmup_shapes():
        # Without tiers the engine warms every shape in one call; shapes are its own.
        calls.append(get_ident())
        if write_new_file:
            # A fresh file still makes the cache dirty if an old entry was evicted.
            (cache / "restored-cache").unlink()
            (cache / "fresh-cache").touch()

    def upload(_directory, prefix, **_kwargs):
        assert get_ident() != main_thread
        uploads.append(prefix)
        raise PermissionError("read-only checkpoint")

    def run_uvicorn(app, **_kwargs):
        assert calls == [main_thread]
        client = TestClient(app)
        with client:
            assert client.get("/health").status_code == 200
        warmup = client.get("/metrics").json()["warmup"]
        assert warmup["stage"] == "complete"
        assert warmup["error"] is None
        assert warmup["cache_uploads"] == 0
        assert warmup["cache_entries_before"] == warmup["cache_entries_after"] == 1

    run(warmup_shapes, run_uvicorn, upload)
    assert calls == [main_thread]
    # A failed foreground upload is retried on the final exit flush.
    assert uploads == (["gs://test-bucket/checkpoint"] * 2 if write_new_file else [])


def test_opt_out_runs_all_before_uvicorn_and_uploads_both_destinations(server, monkeypatch):
    run, cache, main_thread = server
    monkeypatch.setenv("TORAD_TPU_STAGED_WARMUP", "0")
    uploads = []

    def warmup_shapes(*, tier, run_dummy_exec=True, **_kwargs):
        assert tier == "all" and run_dummy_exec and get_ident() == main_thread
        (cache / "compiled-cache").touch()

    def upload(_directory, prefix, **_kwargs):
        uploads.append(prefix)
        if prefix.startswith("gs://"):
            raise PermissionError("read-only source")

    def run_uvicorn(app, **_kwargs):
        assert (cache / "compiled-cache").is_file()
        client = TestClient(app)
        with client:
            assert client.get("/health").status_code == 200
        assert client.get("/metrics").json()["warmup"]["cache_uploads"] == 1

    run(warmup_shapes, run_uvicorn, upload, export=str(cache.parent / "export"))
    assert set(uploads) == {"gs://test-bucket/checkpoint", str(cache.parent / "export")}


def test_stop_does_not_start_secondary_after_pending_upload(tmp_path: Path):
    from torad_tpu.engine.compilation.warmer import BackgroundShapeWarmer

    uploading = Event()
    release = Event()
    compiled = Event()

    def upload():
        uploading.set()
        assert release.wait(10)

    warmer = BackgroundShapeWarmer(
        secondary_fn=compiled.set, compile_cache_dir=tmp_path, on_cache_dirty_fn=upload,
    )
    # The coordinator can also accept timing from foreground work done by the caller.
    (tmp_path / "essential-cache").touch()
    warmer.start(essential_elapsed_s=1.25)
    try:
        assert uploading.wait(10)
        assert warmer.status()["essential_elapsed_s"] == 1.25
        warmer.stop(timeout_s=0)
        assert warmer.status()["background_done"] is False
    finally:
        release.set()
        warmer.stop(timeout_s=10)
    assert warmer.status()["background_done"] is True
    assert warmer.status()["cache_uploads"] == 1
    assert not compiled.is_set()


def test_metrics_reports_exact_warmup_timings_and_upload_count(tmp_path: Path):
    from torad_tpu.engine.compilation.warmer import BackgroundShapeWarmer

    times = iter([100.0, 101.25, 200.0, 202.5])
    compiling = Event()

    def secondary():
        (tmp_path / "secondary-cache").touch()
        compiling.set()

    warmer = BackgroundShapeWarmer(
        secondary_fn=secondary,
        compile_cache_dir=tmp_path,
        on_cache_dirty_fn=lambda: None,
        clock_fn=lambda: next(times),
    )
    warmer.warm_essential(lambda: (tmp_path / "essential-cache").touch())
    scheduler = SimpleNamespace(
        engine=SimpleNamespace(num_chips=4, devices=[]), use_dspark=False,
        status=lambda: SchedulerStatus(alive=True),
    )
    app = http_app.build_v3_app(
        scheduler, object(), model_id="test", max_context=8192,
        enable_preemption_watcher=False, background_warmer=warmer,
    )
    warmer.start()
    client = TestClient(app)
    with client:
        assert compiling.wait(10)
    assert client.get("/metrics").json()["warmup"] == {
        "stage": "complete",
        "essential_elapsed_s": 1.25,
        "background_elapsed_s": 2.5,
        "background_done": True,
        "error": None,
        "cache_uploads": 2,
        "cache_entries_before": 0,
        "cache_entries_after": 2,
        "compilation_complete": True,
        "cache_publication_complete": True,
    }


@pytest.mark.parametrize(
    ("preempted_body", "maintenance_body", "expected"),
    [
        (b"TRUE", b"NONE", True),
        (b"FALSE", b"TERMINATE_ON_HOST_MAINTENANCE", True),
        (b"FALSE", b"NONE", False),
    ],
)
def test_probe_gcp_preempted_metadata_handles_preempted_and_maintenance(
    monkeypatch, preempted_body, maintenance_body, expected
):
    def fake_urlopen(req, timeout=0.5):
        if req.full_url == preemption._GCP_PREEMPTED_URL:
            return io.BytesIO(preempted_body)
        if req.full_url == preemption._GCP_MAINTENANCE_URL:
            return io.BytesIO(maintenance_body)
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert http_app._probe_gcp_preempted_metadata(timeout_s=0.1) is expected


def test_background_warmer_ignores_atime_and_retains_watermark_on_partial_mirror_failure(tmp_path: Path):
    from torad_tpu.engine.compilation.warmer import BackgroundShapeWarmer

    (tmp_path / "restored-entry").write_bytes(b"v1")
    uploaded_snapshots: list[set[str]] = []
    returns = iter([1, 2])  # First barrier: 1/2 mirrors succeeded -> retry on next barrier!

    def on_dirty():
        keys = {
            p.name for p in tmp_path.iterdir()
            if p.is_file() and not p.name.endswith(("-atime", ".lock")) and not p.name.startswith(".")
        }
        uploaded_snapshots.append(keys)
        return next(returns)

    warmer = BackgroundShapeWarmer(
        compile_cache_dir=tmp_path,
        on_cache_dirty_fn=on_dirty,
        expected_uploads=2,
    )
    # Touching JAX LRU -atime / lock / hidden temp files must not trigger uploads.
    (tmp_path / "restored-entry-atime").write_bytes(b"ts")
    (tmp_path / "restored-entry.lock").write_bytes(b"lk")
    (tmp_path / ".tmp-writing").write_bytes(b"tmp")
    warmer.sync_completed_cache()
    assert uploaded_snapshots == []

    # Quiescent wave barrier flushes completed entries; partial mirror failure retains dirty watermark.
    (tmp_path / "wave-1-entry").write_bytes(b"exec1")
    warmer.sync_completed_cache()
    assert len(uploaded_snapshots) == 1
    assert warmer.status()["cache_uploads"] == 1
    # Retry on next barrier succeeds across all expected mirrors and advances watermark.
    warmer.sync_completed_cache()
    assert len(uploaded_snapshots) == 2
    assert warmer.status()["cache_uploads"] == 3
    # Subsequent quiescent call with no new entries must be a no-op.
    warmer.sync_completed_cache()
    assert len(uploaded_snapshots) == 2
    warmer.stop()


def test_compile_cache_tag_and_cross_region_mirrors(server, monkeypatch):
    run, cache, _main_thread = server
    tag_a = startup._build_compile_cache_tag(
        max_context=327680, kv_mode="int8", draft_depth=7, max_batch_size=32, libtpu_init_args="--flag=1"
    )
    tag_b = startup._build_compile_cache_tag(
        max_context=327680, kv_mode="int8", draft_depth=7, max_batch_size=16, libtpu_init_args="--flag=1"
    )
    tag_c = startup._build_compile_cache_tag(
        max_context=327680, kv_mode="int8", draft_depth=7, max_batch_size=32, libtpu_init_args="--flag=2"
    )
    assert tag_a != tag_b and tag_a != tag_c

    monkeypatch.setenv(
        "TORAD_TPU_COMPILE_CACHE_MIRRORS",
        "gs://mirror-bucket-a/ckpt, gs://mirror-bucket-b/ckpt",
    )
    uploads: list[str] = []
    failed_once = False

    def warmup_shapes(*, tier, run_dummy_exec=True, **_kwargs):
        if tier == "essential":
            (cache / "essential-cache").touch()

    def upload(_directory, prefix, **_kwargs):
        nonlocal failed_once
        uploads.append(prefix)
        if "mirror-bucket-b" in prefix and not failed_once:
            failed_once = True
            raise PermissionError("transient mirror error")

    def run_uvicorn(app, **_kwargs):
        client = TestClient(app)
        with client:
            assert client.get("/health").status_code == 200
        # The two acknowledged destinations must not be re-uploaded on retry.
        assert client.get("/metrics").json()["warmup"]["cache_uploads"] == 3

    run(warmup_shapes, run_uvicorn, upload)
    assert uploads == [
        "gs://test-bucket/checkpoint",
        "gs://mirror-bucket-a/ckpt",
        "gs://mirror-bucket-b/ckpt",
        "gs://mirror-bucket-b/ckpt",
    ]


def test_compilation_is_complete_while_unstaged_publisher_is_still_running(tmp_path):
    from threading import current_thread

    from torad_tpu.engine.compilation.warmer import BackgroundShapeWarmer

    entered, release = Event(), Event()
    uploads = []

    def publish(dest, keys):
        uploads.append((dest, keys, current_thread().name))
        entered.set()
        assert release.wait(10)
        return True

    warmer = BackgroundShapeWarmer(
        destinations=["primary"], publish_destination_fn=publish, compile_cache_dir=tmp_path,
        fingerprint={"jax_version": "test"}, static_buffer_params={"global_kv_pages": 42},
    )
    report = {"cache_diagnostics": {"cache_hits": 3, "new_compilations": 1}}
    try:
        (tmp_path / "new").touch()
        warmer.warm_essential(lambda: report)
        warmer.start()
        assert entered.wait(10)
        assert warmer.warmup_report() == report
        status = warmer.status()
        assert status["stage"] == "publishing" and not status["background_done"]
        assert status["compilation_complete"] and not status["cache_publication_complete"]
        assert not warmer.flush_cache_publications(timeout_s=0)
        release.set()
        assert warmer.flush_cache_publications()
        assert uploads == [("primary", ["new"], "torad-tpu-cache-publisher")]
        pub = warmer.publication_status()
        assert pub["cache_publication_complete"] and pub["last_publication_timestamp"] > 0
        assert pub["fingerprint"] == {"jax_version": "test"}
        assert pub["static_buffer_params"] == {"global_kv_pages": 42}
        assert pub["cache_hits"] == 3 and pub["new_compilations"] == 1
    finally:
        release.set()
        warmer.stop()


@pytest.mark.parametrize("failed", ["primary", "mirror"])
def test_publish_watermarks_retry_only_unacknowledged_keys_in_priority_order(tmp_path, failed):
    from torad_tpu.engine.compilation.warmer import BackgroundShapeWarmer

    uploads = []
    main = get_ident()
    reject = True

    def publish(dest, keys):
        assert get_ident() != main
        uploads.append((dest, keys))
        if reject and dest == failed:
            if dest == "primary":
                raise PermissionError("denied")
            return False
        return True

    destinations = ["primary", "mirror"]
    warmer = BackgroundShapeWarmer(
        destinations=destinations, publish_destination_fn=publish, compile_cache_dir=tmp_path,
    )
    try:
        (tmp_path / "a").touch()
        warmer.warm_essential(lambda: None)
        assert not warmer.flush_cache_publications()
        status = warmer.publication_status()
        assert status["compilation_complete"] and not status["cache_publication_complete"]
        assert status["last_publication_error"] == ("denied" if failed == "primary" else "upload_unacknowledged")
        assert status["pending_keys_by_destination"] == {d: int(d == failed) for d in destinations}
        assert status["acknowledged_keys_by_destination"] == {d: int(d != failed) for d in destinations}
        reject = False
        (tmp_path / "b").touch()
        uploads.clear()
        assert warmer.flush_cache_publications()
        assert uploads == [(d, ["a", "b"] if d == failed else ["b"]) for d in destinations]
        assert warmer.flush_cache_publications() and len(uploads) == 2
        assert warmer.publication_status()["last_publication_error"] is None
        assert warmer.publication_status()["acknowledged_keys_by_destination"] == dict.fromkeys(destinations, 2)
    finally:
        warmer.stop()


def test_staged_reports_include_secondary_diagnostics_even_with_no_cache():
    from torad_tpu.engine.compilation.warmer import BackgroundShapeWarmer

    done = Event()

    def secondary():
        done.set()
        return {"cache_diagnostics": {"cache_hits": 4, "new_compilations": 2}}

    warmer = BackgroundShapeWarmer(secondary_fn=secondary)
    warmer.warm_essential(lambda: {"cache_diagnostics": {"cache_hits": 1, "new_compilations": 3}})
    assert not warmer.status()["compilation_complete"]
    warmer.start()
    assert done.wait(10)
    warmer.stop()
    pub = warmer.publication_status()
    assert pub["compilation_complete"] and pub["cache_publication_complete"]
    assert pub["cache_hits"] == pub["new_compilations"] == 5
