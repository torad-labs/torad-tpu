"""Unit tests for the clean `torad-tpu-serve` CLI and source-free binary packager."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

from torad_tpu.cli import (
    DEFAULT_ADVERTISED_CONTEXT,
    DEFAULT_DRAFT_DEPTH,
    DEFAULT_HOST_KV_GB,
    DEFAULT_IDLE_OFFLOAD_TTL_S,
    DEFAULT_MAX_CONTEXT,
    build_arg_parser,
    parse_server_args,
)
from torad_tpu.config.platform import V5P_PRODUCTION_LIBTPU_FLAGS
from tools.build_binary import (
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


def test_binary_compiles_exactly_the_runtime_package_and_xla_flags_stay_in_sync():
    from tools.build_binary import _LAUNCHER_C_TEMPLATE

    package = REPO_ROOT / "src" / "torad_tpu"
    on_disk = {
        ".".join(path.relative_to(package.parent).with_suffix("").parts)
        for path in package.rglob("*.py")
    }
    targets = _collect_module_targets(REPO_ROOT)
    dotted_names = {t.dotted_name for t in targets}
    assert dotted_names == on_disk and len(targets) == len(dotted_names)
    assert all(name == "torad_tpu" or name.startswith("torad_tpu.") for name in dotted_names)
    assert not any(part in {"tools", "benchmarks", "tests", "harness", "scripts"}
                   for name in dotted_names for part in name.split("."))
    for required in (
        "torad_tpu.__init__",
        "torad_tpu.cli",
        "torad_tpu.config.server",
        "torad_tpu.startup",
        "torad_tpu.engine.executor",
        "torad_tpu.cache.offload.tiers",
        "torad_tpu.models.inkling2_small.loader.gguf_stream_loader",
        "torad_tpu.models.inkling2_small.loader.sharded_checkpoint",
    ):
        assert required in dotted_names
    for t in targets:
        assert Path(t.source_path).is_file(), f"Missing target source: {t.source_path}"
    # Only the root package carries generated (baked) source.
    assert {t.dotted_name for t in targets if t.generated_source is not None} == {"torad_tpu.__init__"}

    # Native launcher baked XLA flags MUST match V5P_PRODUCTION_LIBTPU_FLAGS exactly, and the C template
    # must take them only from the build, never from a second hard-coded copy.
    assert DEFAULT_V5P_LIBTPU_INIT_ARGS == V5P_PRODUCTION_LIBTPU_FLAGS
    assert "--xla_tpu_scoped_vmem_limit_kib" not in DEFAULT_V5P_LIBTPU_INIT_ARGS
    assert "--xla_" not in _LAUNCHER_C_TEMPLATE
    assert 'PyImport_ImportModule("torad_tpu.cli")' in _LAUNCHER_C_TEMPLATE


def test_baked_build_metadata_reaches_the_binary_version(monkeypatch: pytest.MonkeyPatch):
    from tools.build_binary import _baked_package_init_source

    monkeypatch.delenv("TORAD_TPU_BUILD_SHA", raising=False)
    baked = types.ModuleType("baked_torad_tpu")
    baked.__file__ = str(REPO_ROOT / "src" / "torad_tpu" / "__init__.py")
    exec(compile(_baked_package_init_source(REPO_ROOT, "abc1234"), baked.__file__, "exec"), baked.__dict__)
    assert baked.get_build_sha() == "abc1234"
    assert baked.format_version_string() == f"{baked.__version__} (abc1234)"

    monkeypatch.setenv("TORAD_TPU_BUILD_SHA", "override")
    assert baked.get_build_sha() == "override"


def _runtime_imports() -> dict[str, set[str]]:
    """Absolute top-level import roots of every module that ships in the binary."""
    found: dict[str, set[str]] = {}
    for path in sorted((REPO_ROOT / "src" / "torad_tpu").rglob("*.py")):
        roots = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots.add(node.module.split(".")[0])
        found[str(path.relative_to(REPO_ROOT))] = roots
    return found


def test_shipped_runtime_never_imports_repository_tooling_or_dev_dependencies():
    forbidden = {"tools", "benchmarks", "tests", "harness", "scripts", "models",
                 "pytest", "ruff", "Cython", "setuptools", "wheel", "pyarrow", "xprof"}
    offenders = {module: sorted(roots & forbidden) for module, roots in _runtime_imports().items() if roots & forbidden}
    assert not offenders


def test_tpu_vm_installers_provide_every_third_party_package_the_runtime_imports():
    third_party = set().union(*_runtime_imports().values()) - set(sys.stdlib_module_names) - {"torad_tpu"}
    assert {"jax", "numpy", "fastapi"} <= third_party
    distribution = {"PIL": "pillow", "starlette": "fastapi"}  # starlette ships with fastapi
    installers = {name: (REPO_ROOT / "deploy" / name).read_text(encoding="utf-8").lower()
                  for name in ("install_tpu_vm.sh", "Dockerfile.tpu")}
    missing = {name: sorted(root for root in third_party if distribution.get(root, root).lower() not in text)
               for name, text in installers.items()}
    assert missing == {name: [] for name in installers}


def test_serving_cli_serves_one_replica_and_fleet_commands_run_from_the_checkout():
    with pytest.raises(SystemExit) as rejected:
        build_arg_parser(environ={}).parse_args(["gateway", "--replica", "a=http://127.0.0.1:1"])
    assert rejected.value.code == 2

    # The documented tooling entry points work from a plain checkout, with no installed package or PYTHONPATH.
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    fleet = subprocess.run(
        [sys.executable, "-m", "tools.fleet", "inspect-incident", "missing-incident.bin"],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False,
    )
    assert fleet.returncode == 1 and fleet.stderr.startswith("inspect-incident:")
    builder = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "build_binary.py"), "--help"],
        cwd="/", env=env, capture_output=True, text=True, check=False,
    )
    assert builder.returncode == 0 and "--out-dir" in builder.stdout


def test_pack_tarball_is_deterministic_and_launcher_honors_xla_preset(tmp_path):
    from tools.build_binary import _LAUNCHER_C_TEMPLATE, pack_tarball_and_checksums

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
    from torad_tpu.config.platform import ensure_v5p_libtpu_flags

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
    import tools.build_binary as bb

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
    from torad_tpu import __version__, format_version_string, get_build_sha
    from torad_tpu.cli import build_arg_parser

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
    import tools.build_binary as bb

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


