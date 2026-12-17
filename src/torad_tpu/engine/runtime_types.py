# cython: annotation_typing=False
"""Shared session state, execution lock decorator, and compilation helpers for `LiveTPUv3Engine`."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import wraps
from typing import TYPE_CHECKING, Any

import jax
import numpy as np

from torad_tpu.engine.speculation.grammar import ToolJumpForwardDrafterV3
from torad_tpu.engine.speculation.lookup import PromptLookupIndexV3


MIRRORED_FREE_PAGE_CUSHION: int = 32
BEGIN_PREFILL_ASYNC_WAIT_TIMEOUT_S: float = 0.015
BEGIN_PREFILL_ASYNC_WAIT_BUDGET_S: float = 0.030


def _compile_arg(arr: Any) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(arr.shape, arr.dtype, sharding=arr.sharding, weak_type=arr.weak_type)


def _compiled_result(program: Any) -> Any:
    return program.result() if isinstance(program, Future) else program


class _AnchorTokenView:
    """Zero-XLA-compile 1D `(B,)` view of slot-0 anchor tokens from `(B, verify_q)` DSpark output."""

    __slots__ = ("_emitted",)

    def __init__(self, emitted: Any) -> None:
        self._emitted = emitted

    @property
    def shape(self) -> tuple[int, ...]:
        sh: tuple[Any, ...] = getattr(self._emitted, "shape", ())
        return (int(sh[0]),) if len(sh) >= 1 else ()

    @property
    def ndim(self) -> int:
        return 1 if len(getattr(self._emitted, "shape", ())) >= 1 else 0

    @property
    def dtype(self) -> Any:
        return getattr(self._emitted, "dtype", np.int32)

    def __len__(self) -> int:
        sh = self.shape
        return sh[0] if sh else 0

    def block_until_ready(self) -> _AnchorTokenView:
        fn = getattr(self._emitted, "block_until_ready", None)
        if fn is not None:
            fn()
        return self

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        arr = np.asarray(self._emitted)
        col = arr[:, 0] if arr.ndim >= 2 else arr
        if dtype is not None:
            return np.asarray(col, dtype=dtype)
        return np.array(col, copy=True) if copy else np.asarray(col)

    def __getitem__(self, idx: Any) -> Any:
        return np.asarray(self)[idx]


@dataclass
class LiveSession:
    session_id: str
    slot_id: int
    token_ids: list[int] = field(default_factory=list)
    page_table: list[int] = field(default_factory=list)  # logical page -> physical global page
    cached_page_hashes: list[bytes] = field(default_factory=list)  # prefix pages owned/pinned in V3PagePrefixCache
    dspark_pos: int = 0
    prefill_tokens: list[int] = field(default_factory=list)
    prefill_tokens_arr: np.ndarray | None = None
    prefill_pos: int = 0
    snapshot_target_pages: frozenset[int] = field(default_factory=frozenset)
    precomputed_page_hashes: tuple[bytes, ...] = ()
    last_snapshot_committed_page: int = 0
    pld_index: PromptLookupIndexV3 | None = None
    last_pld_valid_len: int = 0
    last_pld_source: str = "local_pld"
    tenant_id: str = "default"
    tool_grammar_drafter: ToolJumpForwardDrafterV3 | None = None
    last_grammar_valid_len: int = 0
    grammar_observed_count: int = 0
    vision_spans: tuple[tuple[int, int, Any], ...] = ()
    pending_tier2_hashes: tuple[bytes, ...] = ()
    staged_tier2_pins: list[bytes] = field(default_factory=list)
    prompt_token_count: int = 0
    deferred_dspark_local: tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    deferred_wt_pages: list[tuple[bytes, int, int]] = field(default_factory=list)


def _serialize_engine_execution(method: Any) -> Any:
    @wraps(method)
    def locked(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._hold_exec_lock(method.__name__):
            return method(self, *args, **kwargs)

    return locked


class _EngineMixinBase:
    """Typing base for `LiveTPUv3Engine` lifecycle mixins (zero runtime overhead)."""

    if TYPE_CHECKING:
        gkv: Any
        slots: Any
        dkv: Any
        peak_resident: int
        sessions: dict[str, LiveSession]
        _numerical_canary_probe_sid: str | None
        grammar_proposals_total: int
        grammar_tokens_proposed: int
        grammar_tokens_accepted: int
        pld_proposals_total: int
        pld_tokens_proposed: int
        pld_tokens_accepted: int
        repo_span_hits: int
        live_nan_events: int
        total_prefill_tokens: int

        def __getattr__(self, name: str) -> Any: ...
