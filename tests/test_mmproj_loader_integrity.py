"""Unit tests for `mmproj_loader` streaming integrity (`V2`) and full SHA-256 cache verification (`V5`)."""

from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import threading

import pytest

from torad_tpu.models.inkling2_small.loader.mmproj_loader import (
    ABLITERATED_MMPROJ_GGUF_URL,
    ABLITERATED_MMPROJ_SHA256,
    ABLITERATED_MMPROJ_SHA256_PREFIX,
    OFFICIAL_MMPROJ_GGUF_URL,
    OFFICIAL_MMPROJ_SHA256,
    OFFICIAL_MMPROJ_SHA256_PREFIX,
    _find_cached_mmproj_in_dir,
    resolve_or_download_mmproj_gguf,
)


def test_custom_large_mmproj_server_ignoring_range_is_not_corrupted(tmp_path: Path):
    """Regression test for V2: a >4 MiB server returning HTTP 200 (ignoring Range) must never corrupt chunks."""
    # Construct a 5.25 MiB payload with unique non-repeating 64 KiB blocks
    blocks = [
        hashlib.sha256(f"block-{i}".encode("ascii")).digest() * 2048
        for i in range(84)
    ]
    payload = b"".join(blocks)
    assert len(payload) > 5 * 1024 * 1024
    expected_sha = hashlib.sha256(payload).hexdigest()
    range_headers_seen: list[str | None] = []

    class _RangeBlindHandler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()

        def do_GET(self):
            range_headers_seen.append(self.headers.get("Range"))
            # Deliberately ignore any Range header and return 200 from byte 0
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _RangeBlindHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}/custom-large-mmproj.gguf"
        resolved = resolve_or_download_mmproj_gguf(url, cache_dir=tmp_path / "cache")
        got = resolved.read_bytes()
        assert len(got) == len(payload)
        assert hashlib.sha256(got).hexdigest() == expected_sha
        assert all(r is None for r in range_headers_seen)
    finally:
        srv.shutdown()


def test_stock_official_mmproj_pin_and_cache_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify stock non-abliterated mmproj pin enforces full 64-hex SHA-256 verification."""
    assert len(OFFICIAL_MMPROJ_SHA256) == 64
    assert OFFICIAL_MMPROJ_SHA256.startswith(OFFICIAL_MMPROJ_SHA256_PREFIX)
    assert OFFICIAL_MMPROJ_SHA256 != ABLITERATED_MMPROJ_SHA256
    assert "unsloth/Inkling-2-Small-GGUF" in OFFICIAL_MMPROJ_GGUF_URL

    cache_dir = tmp_path / "stock_mmproj_cache"
    cache_dir.mkdir(parents=True)
    corrupt = cache_dir / f"mmproj-{OFFICIAL_MMPROJ_SHA256_PREFIX}.gguf"
    corrupt.write_bytes(b"GGUF-corrupted-stock-mmproj")
    assert _find_cached_mmproj_in_dir(cache_dir, OFFICIAL_MMPROJ_SHA256_PREFIX) is None
    with pytest.raises(ValueError, match="SHA-256"):
        resolve_or_download_mmproj_gguf(str(cache_dir))

    authentic = b"GGUF-stock-official-mmproj-bytes-" * 512
    auth_sha = hashlib.sha256(authentic).hexdigest()
    auth_prefix = auth_sha[:16]

    import torad_tpu.models.inkling2_small.loader.mmproj_loader as loader_mod

    monkeypatch.setattr(loader_mod, "OFFICIAL_MMPROJ_SHA256", auth_sha)
    monkeypatch.setattr(loader_mod, "OFFICIAL_MMPROJ_SHA256_PREFIX", auth_prefix)

    stock_cached = cache_dir / f"mmproj-{auth_prefix}.gguf"
    stock_cached.write_bytes(authentic)
    admitted = resolve_or_download_mmproj_gguf(
        OFFICIAL_MMPROJ_GGUF_URL,
        cache_dir=cache_dir,
    )
    assert admitted == stock_cached.resolve()


def test_official_cached_mmproj_enforces_full_sha256_and_rejects_tampered_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Regression test for V5: cached official mmproj must pass full 64-hex SHA-256 verification."""
    assert len(ABLITERATED_MMPROJ_SHA256) == 64
    assert ABLITERATED_MMPROJ_SHA256.startswith(ABLITERATED_MMPROJ_SHA256_PREFIX)

    cache_dir = tmp_path / "mmproj_cache"
    cache_dir.mkdir(parents=True)
    cached_file = cache_dir / f"mmproj-{ABLITERATED_MMPROJ_SHA256_PREFIX}.gguf"

    # 1. Corrupt file bearing the official filename must NOT be admitted from cache
    cached_file.write_bytes(b"GGUF-corrupted-official-cache-payload")
    assert _find_cached_mmproj_in_dir(cache_dir, ABLITERATED_MMPROJ_SHA256_PREFIX) is None
    with pytest.raises(ValueError, match="SHA-256"):
        resolve_or_download_mmproj_gguf(str(cache_dir))

    # 2. Authentic payload matching expected full SHA-256 is admitted cleanly, and a 1-byte flip is caught & re-fetched
    authentic = b"GGUF-authentic-official-test-bytes-" * 1024
    auth_sha = hashlib.sha256(authentic).hexdigest()
    auth_prefix = auth_sha[:16]

    import torad_tpu.models.inkling2_small.loader.mmproj_loader as loader_mod

    monkeypatch.setattr(loader_mod, "ABLITERATED_MMPROJ_SHA256", auth_sha)
    monkeypatch.setattr(loader_mod, "ABLITERATED_MMPROJ_SHA256_PREFIX", auth_prefix)

    official_cached = cache_dir / f"mmproj-{auth_prefix}.gguf"
    official_cached.write_bytes(authentic)
    admitted = resolve_or_download_mmproj_gguf(
        f"https://packs.torad.ai/packs/{auth_sha}.gguf",
        cache_dir=cache_dir,
    )
    assert admitted == official_cached.resolve()

    # Flip 1 byte in place (preserving exact file size!) -> cache check must reject & replace via HTTP GET
    tampered = bytearray(authentic)
    tampered[len(tampered) // 2] ^= 0xFF
    official_cached.write_bytes(bytes(tampered))

    class _AuthenticServer(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(authentic)))
            self.end_headers()
            self.wfile.write(authentic)

        def log_message(self, *_args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _AuthenticServer)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        repaired = resolve_or_download_mmproj_gguf(
            f"http://127.0.0.1:{srv.server_port}/{auth_sha}.gguf",
            cache_dir=cache_dir,
        )
        assert repaired.read_bytes() == authentic
        assert hashlib.sha256(repaired.read_bytes()).hexdigest() == auth_sha
    finally:
        srv.shutdown()


def test_stock_official_mmproj_pin_and_cache_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify stock non-abliterated mmproj pin enforces full 64-hex SHA-256 verification."""
    assert len(OFFICIAL_MMPROJ_SHA256) == 64
    assert OFFICIAL_MMPROJ_SHA256.startswith(OFFICIAL_MMPROJ_SHA256_PREFIX)
    assert OFFICIAL_MMPROJ_SHA256 != ABLITERATED_MMPROJ_SHA256
    assert "unsloth/Inkling-2-Small-GGUF" in OFFICIAL_MMPROJ_GGUF_URL

    cache_dir = tmp_path / "stock_mmproj_cache"
    cache_dir.mkdir(parents=True)
    corrupt = cache_dir / f"mmproj-{OFFICIAL_MMPROJ_SHA256_PREFIX}.gguf"
    corrupt.write_bytes(b"GGUF-corrupted-stock-mmproj")
    assert _find_cached_mmproj_in_dir(cache_dir, OFFICIAL_MMPROJ_SHA256_PREFIX) is None
    with pytest.raises(ValueError, match="SHA-256"):
        resolve_or_download_mmproj_gguf(str(cache_dir))

    authentic = b"GGUF-stock-official-mmproj-bytes-" * 512
    auth_sha = hashlib.sha256(authentic).hexdigest()
    auth_prefix = auth_sha[:16]

    import torad_tpu.models.inkling2_small.loader.mmproj_loader as loader_mod

    monkeypatch.setattr(loader_mod, "OFFICIAL_MMPROJ_SHA256", auth_sha)
    monkeypatch.setattr(loader_mod, "OFFICIAL_MMPROJ_SHA256_PREFIX", auth_prefix)

    stock_cached = cache_dir / f"mmproj-{auth_prefix}.gguf"
    stock_cached.write_bytes(authentic)
    admitted = resolve_or_download_mmproj_gguf(
        OFFICIAL_MMPROJ_GGUF_URL,
        cache_dir=cache_dir,
    )
    assert admitted == stock_cached.resolve()
