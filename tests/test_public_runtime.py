"""Public runtime contracts must work without a TPU, source checkout, or benchmark imports."""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_configuration_and_help_do_not_initialize_the_accelerator(tmp_path):
    code = """
import sys
from torad_tpu import cli
from torad_tpu.config.server import ServerConfig
from torad_tpu.config.http import resolve_http_settings
from torad_tpu.engine.interface import Engine
from torad_tpu.scheduler.interface import Scheduler
cfg = cli.parse_server_args(['--model', 'model.gguf', '--max-batch-size', '8'], environ={})
assert isinstance(cfg, ServerConfig)
assert cfg.max_batch_size == 8
assert resolve_http_settings({}, model_id="fixture").replica_id == "fixture"
assert 'jax' not in sys.modules and 'libtpu' not in sys.modules
assert not any(m.startswith(('benchmarks.', 'tools.')) for m in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tmp_path,
                   env={**os.environ, "PYTHONPATH": str(ROOT / "src")})


def test_engine_and_warmup_are_usable_without_the_request_scheduler(tmp_path):
    code = """
import sys
sys.modules['torad_tpu.scheduler'] = None
from torad_tpu.engine.compilation.shapes import build_tiered_warmup_plan
from torad_tpu.engine.executor import LiveSession, LiveTPUv3Engine
assert build_tiered_warmup_plan().essential.decode
engine = LiveTPUv3Engine.__new__(LiveTPUv3Engine)
engine.sessions = {'a': LiveSession(session_id='a', slot_id=1, prefill_tokens=[3] * 3072, page_table=[2])}
assert engine.reserved_prefill_pages() == 2
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tmp_path,
                   env={**os.environ, "PYTHONPATH": str(ROOT / "src")})


@pytest.mark.parametrize("endpoint", ["/health", "/metrics"])
def test_http_observes_only_public_scheduler_state(endpoint):
    from fastapi.testclient import TestClient
    from torad_tpu.api.app import build_v3_app
    from torad_tpu.scheduler.interface import SchedulerStatus

    class Scheduler:
        engine = SimpleNamespace(devices=[], max_slots=8, num_chips=4)
        use_dspark = False

        def status(self):
            return SchedulerStatus(alive=True, active=2, prefilling=1, pending=3)

        def stop(self):
            pass

    app = build_v3_app(Scheduler(), SimpleNamespace(get_vocab=lambda: {}),
                       model_id="contract", max_context=4096, enable_preemption_watcher=False)
    response = TestClient(app).get(endpoint)
    assert response.status_code == 200
    payload = response.json()
    assert payload["active_decode_sessions"] == 2
    assert payload["prefilling_sessions"] == 1
    assert payload["pending_requests"] == 3


def test_wheel_and_native_launcher_discover_runtime_without_shipping_checkout_tools(tmp_path):
    import shutil
    from zipfile import ZipFile

    from tools.build_binary import _collect_module_targets

    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(ROOT / name, tmp_path / name)
    package = tmp_path / "src" / "torad_tpu"
    shutil.copytree(ROOT / "src" / "torad_tpu", package, ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.c"))
    new = package / "engine" / "sample_operator"
    new.mkdir()
    (new / "__init__.py").touch()
    (new / "unlisted.py").write_text("value = 73")
    for path in ("src/unrelated", "benchmarks", "tools/fleet_ops", "tests", "scripts"):
        folder = tmp_path / path
        folder.mkdir(parents=True)
        (folder / "__init__.py").touch()

    native = {t.rel_out_path + ".py" for t in _collect_module_targets(tmp_path, git_sha="abcdef0")}
    dist = tmp_path / "dist"
    subprocess.run(
        [sys.executable, "-I", "-c",
         "from setuptools.build_meta import build_wheel; build_wheel('dist')"],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )
    wheel, = dist.glob("*.whl")
    with ZipFile(wheel) as archive:
        shipped = {name for name in archive.namelist() if name.endswith(".py")}
        assert shipped == native
        assert "torad_tpu/py.typed" in archive.namelist()
        assert all(name.startswith("torad_tpu/") for name in shipped)
        assert "torad_tpu/engine/sample_operator/unlisted.py" in shipped
        assert "torad_tpu/fleet/handoff.py" in shipped
        assert "torad_tpu/fleet/rollout.py" not in shipped
        assert not any("fleet_ops/" in name or "build_binary" in name for name in shipped)

    # Run outside the checkout with checkout packages blocked and the wheel first on sys.path.
    probe = """
import importlib.metadata
import re
import sys
sys.path.insert(0, sys.argv[1])
for name in ('benchmarks', 'tools', 'tests', 'scripts', 'unrelated', 'pyarrow', 'xprof'):
    sys.modules[name] = None
dist, = importlib.metadata.distributions(path=[sys.argv[1]])
entry, = dist.entry_points.select(group='console_scripts')
assert entry.name == 'torad-tpu-serve'
assert {'uvicorn', 'pillow', 'pypdfium2'} <= {re.match('[a-zA-Z0-9_.-]+', d).group().lower() for d in dist.requires if ';' not in d}
from torad_tpu.engine.sample_operator.unlisted import value
from torad_tpu.api.app import build_v3_app
from torad_tpu.engine.executor import LiveTPUv3Engine
from torad_tpu.scheduler.loop import AsyncLiveTPUv3Scheduler
import torad_tpu
assert torad_tpu.__file__.startswith(sys.argv[1]) and value == 73
entry.load()(['--version'])
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(wheel)], cwd=dist,
        capture_output=True, text=True, check=True,
    )
    from torad_tpu import __version__

    assert __version__ in result.stdout


def test_turn_storage_preserves_wide_ids_and_budgets_their_bytes():
    from torad_tpu.cache.transcript.continuity import TurnTranscriptTokenCache

    cache = TurnTranscriptTokenCache(max_total_tokens=8)
    wide = 1 << 31
    key = cache.record_completed_turn(
        [{"role": "user", "content": "hi"}], {"role": "assistant", "content": "hello"},
        [wide], [2], 3,
    )
    assert cache.get_prefix_tokens(key) == [wide, 2, 3]
    assert cache.token_bytes <= 8 * 4
    cache.record_prefix_tokens(b"other", [wide] * 5)
    assert cache.get_prefix_tokens(b"other") is None
    assert cache.get_prefix_tokens(key) == [wide, 2, 3]


def test_offline_capacity_can_admit_after_parking_without_draining_device_state():
    from torad_tpu.engine.executor import LiveTPUv3Engine

    # The last active turn has parked. Its slot has not yet been returned by
    # the scheduler thread, which is sleeping until the next submission.
    engine = LiveTPUv3Engine.__new__(LiveTPUv3Engine)
    engine.max_slots = 1
    engine.sessions = {}
    engine._free_slots = []
    engine._free_pages = [1, 2, 3]
    engine.global_kv_pages = 6
    engine.prefix_cache = SimpleNamespace(evictable_page_count=2)
    engine.drain_async_reclaims = lambda: pytest.fail("HTTP drained device state")

    sample = engine.capacity()
    assert sample.free_slots == 1
    assert sample.available_pages == 5
    engine.sessions["active"] = object()
    assert engine.capacity().free_slots == 0
