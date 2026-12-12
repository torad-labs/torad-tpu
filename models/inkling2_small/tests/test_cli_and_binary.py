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
    assert cfg.max_context == DEFAULT_MAX_CONTEXT == 442368
    assert cfg.advertised_context == DEFAULT_ADVERTISED_CONTEXT == 409600
    assert cfg.draft_depth == DEFAULT_DRAFT_DEPTH == 7
    assert cfg.kv_mode == "int8"
    assert cfg.idle_offload_ttl_s == DEFAULT_IDLE_OFFLOAD_TTL_S == 1800.0
    assert cfg.host_kv_gb == DEFAULT_HOST_KV_GB == 224.0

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
    assert "models.inkling2_small.serving.config" in dotted_names
    assert "models.inkling2_small.serving.startup" in dotted_names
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


def test_cli_rejects_nonfinite_and_negative_float_args():
    for bad in ("nan", "inf", "-inf", "-0.5"):
        with pytest.raises(ValueError, match="--host-kv-gb"):
            parse_server_args([f"--host-kv-gb={bad}"], environ={})
        with pytest.raises(ValueError, match="--host-kv-gb"):
            parse_server_args([], environ={"TORAD_TPU_HOST_KV_GB": bad})
    assert parse_server_args(["--host-kv-gb", "0"], environ={}).host_kv_gb == 0.0

    for bad in ("nan", "inf", "-inf"):
        with pytest.raises(ValueError, match="--idle-offload-ttl-seconds"):
            parse_server_args([f"--idle-offload-ttl-seconds={bad}"], environ={})
        with pytest.raises(ValueError, match="--idle-offload-ttl-seconds"):
            parse_server_args([], environ={"TORAD_TPU_IDLE_OFFLOAD_TTL_S": bad})
    assert parse_server_args(["--idle-offload-ttl-seconds", "0"], environ={}).idle_offload_ttl_s == 0.0
    assert parse_server_args(["--idle-offload-ttl-seconds=-10"], environ={}).idle_offload_ttl_s == -10.0

    for bad in ("nan", "inf", "-inf", "0", "-4"):
        with pytest.raises(ValueError, match="--kv-disk-gb"):
            parse_server_args([f"--kv-disk-gb={bad}"], environ={})
        with pytest.raises(ValueError, match="--kv-disk-gb"):
            parse_server_args([], environ={"TORAD_TPU_KV_DISK_GB": bad})


def test_disable_default_xla_flags_honored_by_prefill_ici():
    from models.inkling2_small.serving.prefill_ici import ensure_v5p_libtpu_flags

    for truthy in ("1", "true", "TRUE", "yes", "on"):
        env: dict[str, str] = {"TORAD_TPU_DISABLE_DEFAULT_XLA_FLAGS": truthy}
        out = ensure_v5p_libtpu_flags(env)
        assert out == ""
        assert "LIBTPU_INIT_ARGS" not in env

    for falsy in ("0", "false", "no", "off", ""):
        env_on: dict[str, str] = {"TORAD_TPU_DISABLE_DEFAULT_XLA_FLAGS": falsy}
        out_on = ensure_v5p_libtpu_flags(env_on)
        assert out_on == V5P_PRODUCTION_LIBTPU_FLAGS
        assert env_on["LIBTPU_INIT_ARGS"] == V5P_PRODUCTION_LIBTPU_FLAGS

    # Explicit TORAD_TPU_XLA_PRESET still takes precedence when set
    env_preset: dict[str, str] = {
        "TORAD_TPU_DISABLE_DEFAULT_XLA_FLAGS": "1",
        "TORAD_TPU_XLA_PRESET": "lhs_async_collectives",
    }
    assert ensure_v5p_libtpu_flags(env_preset) != ""


def test_launcher_sigpipe_and_bundle_wheel_and_skip_tarball_contracts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import subprocess
    import tomllib
    import scripts.build_binary as bb

    # B1: Launcher must install Python signal handlers & ignore SIGPIPE
    assert "#include <signal.h>" in bb._LAUNCHER_C_TEMPLATE
    assert "signal(SIGPIPE, SIG_IGN)" in bb._LAUNCHER_C_TEMPLATE
    assert "config.install_signal_handlers = 1" in bb._LAUNCHER_C_TEMPLATE

    # B2: Missing mandatory multimodal wheels must fail release builds by default
    def _fail_run(*_a, **_kw):
        return subprocess.CompletedProcess(args=["pip"], returncode=1, stdout="", stderr="offline")

    monkeypatch.setattr(bb.subprocess, "run", _fail_run)
    monkeypatch.setattr(bb, "_download_pypi_linux_x86_64_wheel", lambda *_a, **_kw: None)

    with pytest.raises(RuntimeError, match="Pillow|pillow|pypdfium2"):
        bb.bundle_multimodal_wheels(tmp_path / "fail_bundle")

    # Offline opt-in (`allow_missing_wheels=True`) permits dry-run tests cleanly
    assert bb.bundle_multimodal_wheels(tmp_path / "ok_offline_bundle", allow_missing_wheels=True) == []

    # B4: skip_tarball=True must NOT emit an upload_command pointing to a stale tarball
    stale_tar = tmp_path / "out" / "torad-tpu-serve-linux-x86_64.tar.gz"
    stale_tar.parent.mkdir(parents=True, exist_ok=True)
    stale_tar.write_bytes(b"stale-archive")

    def _fake_launcher(bdir: Path) -> Path:
        p = bdir / "torad-tpu-serve"
        p.write_bytes(b"\x7fELF-launcher")
        return p

    monkeypatch.setattr(bb, "compile_cython_modules", lambda *_a, **_kw: {"m": {"path": "lib_so/m.so", "bytes": 8, "sha256": "00"}})
    monkeypatch.setattr(bb, "build_native_launcher", _fake_launcher)
    monkeypatch.setattr(bb, "_verify_source_free_bundle", lambda _b: None)

    manifest = bb.build_bundle(
        stale_tar.parent,
        skip_tarball=True,
        allow_missing_wheels=True,
    )
    assert manifest["tarball"] is None
    assert manifest["r2_deploy"]["upload_command"] is None

    # The published launch recipe must accept the advertised long window on the sharded model.
    import shlex
    recipe = shlex.split(manifest["r2_deploy"]["start_command"].split("./torad-tpu-serve ", 1)[1])
    cfg = parse_server_args(recipe, environ={})
    assert cfg.model.endswith("/tpu-v5p-w4a8")
    assert (cfg.max_context, cfg.advertised_context) == (DEFAULT_MAX_CONTEXT, DEFAULT_ADVERTISED_CONTEXT)

    # C2: pyproject.toml includes uvicorn, Pillow, and pypdfium2
    pyproj = tomllib.loads((bb.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps_lower = [d.lower() for d in pyproj["project"]["dependencies"]]
    assert any(d.startswith("uvicorn") for d in deps_lower)
    assert any(d.startswith("pillow") for d in deps_lower)
    assert any(d.startswith("pypdfium2") for d in deps_lower)

    # B5: --version / -V prints version + build SHA and exits cleanly without touching TPU hardware
    from models.inkling2_small import __version__, format_version_string, get_build_sha
    from models.inkling2_small.serving.cli import build_arg_parser

    assert __version__ == "0.1.0"
    assert len(get_build_sha()) >= 6
    ver_parser = build_arg_parser(environ={})
    with pytest.raises(SystemExit) as exc_info:
        ver_parser.parse_args(["--version"])
    assert exc_info.value.code == 0
    assert __version__ in format_version_string()
    assert manifest["version"] == __version__
    assert "git_sha" in manifest



def test_verify_source_free_bundle_enforces_ubuntu_2204_glibc_2_35_ceiling(tmp_path: Path):
    import scripts.build_binary as bb

    elf64_x86_64_hdr = b"\x7fELF\x02\x01\x01" + b"\x00" * 11 + (62).to_bytes(2, "little")
    bdir = tmp_path / "torad-tpu-serve"
    (bdir / "lib").mkdir(parents=True)
    (bdir / "lib_so").mkdir(parents=True)
    (bdir / "torad-tpu-serve").write_bytes(elf64_x86_64_hdr + b"GLIBC_2.34\x00")
    (bdir / "lib" / "libpython3.12.so.1.0").write_bytes(elf64_x86_64_hdr + b"GLIBC_2.17\x00")
    (bdir / "lib_so" / "mod.so").write_bytes(elf64_x86_64_hdr + b"GLIBC_2.14\x00")

    # Ubuntu 22.04 compatible bundle passes cleanly
    bb._verify_source_free_bundle(bdir)

    # Bundling Ubuntu 24.04 libpython requiring GLIBC_2.38 MUST fail immediately
    (bdir / "lib" / "libpython3.12.so.1.0").write_bytes(elf64_x86_64_hdr + b"GLIBC_2.38\x00")
    with pytest.raises(RuntimeError, match=r"GLIBC_2\.38.*GLIBC_2\.35"):
        bb._verify_source_free_bundle(bdir)


