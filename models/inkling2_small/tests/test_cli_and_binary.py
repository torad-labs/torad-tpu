"""Unit tests for the clean `torad-tpu-serve` CLI and source-free binary packager."""

from __future__ import annotations

from pathlib import Path
import pytest

from models.inkling2_small.serving.cli import (
    DEFAULT_ADVERTISED_CONTEXT,
    DEFAULT_DRAFT_DEPTH,
    DEFAULT_HOST_KV_GB,
    DEFAULT_IDLE_OFFLOAD_TTL_S,
    DEFAULT_MAX_CONTEXT,
    parse_server_args,
)
from models.inkling2_small.serving.prefill_ici import V5P_PRODUCTION_LIBTPU_FLAGS
from scripts.build_binary import (
    DEFAULT_V5P_LIBTPU_INIT_ARGS,
    REPO_ROOT,
    _collect_module_targets,
)


def test_cli_defaults_and_env_overrides():
    cfg = parse_server_args([], environ={})
    assert cfg.max_context == DEFAULT_MAX_CONTEXT == 327680
    assert cfg.advertised_context == DEFAULT_ADVERTISED_CONTEXT == 294912
    assert cfg.draft_depth == DEFAULT_DRAFT_DEPTH == 7
    assert cfg.kv_mode == "int8"
    assert cfg.idle_offload_ttl_s == DEFAULT_IDLE_OFFLOAD_TTL_S == 1800.0
    assert cfg.host_kv_gb == DEFAULT_HOST_KV_GB == 128.0

    cfg_env = parse_server_args(
        ["--model", "gs://bucket/model.gguf", "--kv-mode", "hybrid_int4"],
        environ={
            "TORAD_TPU_MAX_CONTEXT": "131072",
            "TORAD_TPU_DRAFT_DEPTH": "4",
            "TORAD_TPU_IDLE_OFFLOAD_TTL_S": "900",
            "TORAD_TPU_HOST_KV_GB": "256",
        },
    )
    assert cfg_env.model == "gs://bucket/model.gguf"
    assert cfg_env.kv_mode == "hybrid_int4"
    assert cfg_env.max_context == 131072
    assert cfg_env.draft_depth == 4
    assert cfg_env.idle_offload_ttl_s == 900.0
    assert cfg_env.host_kv_gb == 256.0


def test_cli_validation_rejects_bad_bounds():
    with pytest.raises(ValueError, match="--draft-depth"):
        parse_server_args(["--draft-depth", "16"], environ={})
    with pytest.raises(ValueError, match="--draft-depth"):
        parse_server_args(["--draft-depth", "-1"], environ={})
    with pytest.raises(ValueError, match="--max-context"):
        parse_server_args(["--max-context", "0"], environ={})
    with pytest.raises(ValueError, match="Unsupported --kv-mode"):
        parse_server_args(["--kv-mode", "adaptive_fwht_int4"], environ={})


def test_binary_builder_targets_exist_and_xla_flags_stay_in_sync():
    targets = _collect_module_targets(REPO_ROOT)
    assert len(targets) >= 25
    dotted_names = {t.dotted_name for t in targets}
    assert "models.inkling2_small.serving.cli" in dotted_names
    assert "models.inkling2_small.serving.engine" in dotted_names
    assert "models.inkling2_small.serving.tiered_kv_manager" in dotted_names
    assert "models.inkling2_small.loader.gguf_stream_loader" in dotted_names
    assert "models.inkling2_small.loader.sharded_checkpoint" in dotted_names
    for t in targets:
        if t.source_path is not None:
            assert Path(t.source_path).is_file(), f"Missing target source: {t.source_path}"

    # Native launcher baked XLA flags MUST match V5P_PRODUCTION_LIBTPU_FLAGS exactly!
    assert DEFAULT_V5P_LIBTPU_INIT_ARGS == V5P_PRODUCTION_LIBTPU_FLAGS
    assert "--xla_tpu_scoped_vmem_limit_kib" not in DEFAULT_V5P_LIBTPU_INIT_ARGS


def test_pack_tarball_is_deterministic_and_launcher_honors_xla_preset(tmp_path):
    from scripts.build_binary import _LAUNCHER_C_TEMPLATE, pack_tarball_and_checksums

    assert 'getenv("TORAD_TPU_XLA_PRESET")' in _LAUNCHER_C_TEMPLATE
    assert "addsitedir" in _LAUNCHER_C_TEMPLATE
    b1 = tmp_path / "run1" / "torad-tpu-serve"
    b1.mkdir(parents=True)
    (b1 / "torad-tpu-serve").write_bytes(b"\x7fELF-stub")
    tar1, sha1, _ = pack_tarball_and_checksums(b1, tmp_path / "run1")
    b2 = tmp_path / "run2" / "torad-tpu-serve"
    b2.mkdir(parents=True)
    (b2 / "torad-tpu-serve").write_bytes(b"\x7fELF-stub")
    tar2, sha2, _ = pack_tarball_and_checksums(b2, tmp_path / "run2")
    assert sha1 == sha2 and tar1.read_bytes() == tar2.read_bytes()
