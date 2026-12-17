# cython: annotation_typing=False
"""Torad TPU serving runtime. Importing the package never initializes JAX."""

from __future__ import annotations

import functools
import os
from pathlib import Path

__version__ = "0.1.0"
__build_sha__ = "source"
__native_source_sha256__ = ""


@functools.lru_cache(maxsize=1)
def _read_git_head_short_sha() -> str:
    """Resolve short git SHA from `.git/HEAD` without spawning a subprocess."""
    try:
        git_dir = Path(__file__).resolve().parents[2] / ".git"
        head_file = git_dir / "HEAD"
        if not head_file.is_file():
            return "source"
        raw = head_file.read_text(encoding="utf-8").strip()
        if raw.startswith("ref: "):
            ref_path = git_dir / raw[5:].strip()
            if ref_path.is_file():
                sha = ref_path.read_text(encoding="utf-8").strip()
                if len(sha) >= 7:
                    return sha[:7]
            packed = git_dir / "packed-refs"
            if packed.is_file():
                ref_name = raw[5:].strip()
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if not line or line.startswith(("#", "^")):
                        continue
                    parts = line.split()
                    if len(parts) == 2 and parts[1] == ref_name and len(parts[0]) >= 7:
                        return parts[0][:7]
            return "source"
        if len(raw) >= 7:
            return raw[:7]
    except Exception:
        pass
    return "source"


def get_build_sha(*, allow_checkout: bool = True) -> str:
    """Use the compiled snapshot for isolated runs; Git labels are for display only."""
    if not allow_checkout and __native_source_sha256__:
        return __native_source_sha256__
    env_sha = os.environ.get("TORAD_TPU_BUILD_SHA", "").strip()
    if env_sha or not allow_checkout:
        return env_sha
    if __build_sha__ and __build_sha__ != "source":
        return __build_sha__
    return _read_git_head_short_sha()


def format_version_string() -> str:
    """Human-readable `<version> (<sha>)` string for `--version` and startup banners."""
    sha = get_build_sha()
    return f"{__version__} ({sha})" if sha else __version__


__all__ = ["__build_sha__", "__version__", "format_version_string", "get_build_sha"]
