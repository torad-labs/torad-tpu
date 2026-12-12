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
from torad_tpu.engine.interface import Engine
from torad_tpu.scheduler.interface import Scheduler
cfg = cli.parse_server_args(['--model', 'model.gguf', '--max-batch-size', '8'], environ={})
assert isinstance(cfg, ServerConfig)
assert cfg.max_batch_size == 8
assert 'jax' not in sys.modules and 'libtpu' not in sys.modules
assert not any(m.startswith(('benchmarks.', 'tools.')) for m in sys.modules)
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


def test_native_package_discovery_includes_new_nested_public_module(tmp_path):
    from tools.build_binary import _collect_module_targets

    pkg = tmp_path / "src" / "torad_tpu"
    (pkg / "kernels").mkdir(parents=True)
    (pkg / "__init__.py").write_text('__build_sha__ = "source"\n')
    (pkg / "kernels" / "__init__.py").touch()
    (pkg / "kernels" / "new_operator.py").touch()
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "benchmarks" / "trial.py").touch()
    modules = _collect_module_targets(tmp_path, git_sha="abcdef0")
    names = {m.dotted_name for m in modules}
    assert "torad_tpu.kernels.new_operator" in names
    assert all(name.startswith("torad_tpu.") for name in names)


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
