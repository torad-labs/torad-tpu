"""Shared pytest teardown hooks to bound JAX/XLA CPU JIT memory across test modules."""

from __future__ import annotations

import ctypes
import gc
import sys

import pytest

try:
    _LIBC = ctypes.CDLL("libc.so.6") if sys.platform.startswith("linux") else None
    _MALLOC_TRIM = getattr(_LIBC, "malloc_trim", None) if _LIBC is not None else None
except OSError:
    _MALLOC_TRIM = None


@pytest.fixture(autouse=True, scope="module")
def _release_jax_cpu_caches_after_module():
    """Evict accumulated XLA CPU executables between test modules so CI stays within 7 GiB RAM."""
    yield
    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        clear_fn = getattr(jax_mod, "clear_caches", None)
        if callable(clear_fn):
            try:
                clear_fn()
            except Exception:
                pass
    gc.collect()
    if _MALLOC_TRIM is not None:
        try:
            _MALLOC_TRIM(0)
        except Exception:
            pass
