"""Host-side contracts. Importing these must not initialize an accelerator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

if TYPE_CHECKING:
    import jax
    from torad_tpu.engine.pipeline import PipelineBatchSignature


class SessionSlotUnavailable(RuntimeError):
    """A logical slot is free but its previous owner has not released the physical state."""


@dataclass(frozen=True, slots=True)
class Capacity:
    """An observational sample; unlike free_page_count this never drains device reclaims."""

    free_slots: int
    free_pages: int
    total_pages: int
    evictable_pages: int = 0

    @property
    def available_pages(self) -> int:
        return self.free_pages + self.evictable_pages


class SessionView(Protocol):
    """Read-only progress needed for prefill planning, page budgets and delivery."""

    @property
    def token_ids(self) -> Sequence[int]: ...
    @property
    def page_table(self) -> Sequence[int]: ...
    @property
    def prefill_tokens(self) -> Sequence[int]: ...
    @property
    def prefill_pos(self) -> int: ...
    @property
    def last_snapshot_committed_page(self) -> int: ...
    @property
    def pending_tier2_hashes(self) -> Sequence[bytes]: ...


class PrefillSession(SessionView, Protocol):
    """The scheduler may request a branch-point snapshot before the first chunk."""

    snapshot_target_pages: frozenset[int]


class SessionEngine(Protocol):
    """Only the scheduler thread may allocate, reclaim and close device state."""

    num_chips: int
    max_slots: int
    max_context: int

    @property
    def sessions(self) -> Mapping[str, SessionView]: ...
    @property
    def compiling(self) -> bool: ...
    @property
    def async_snapshots(self) -> bool: ...
    @property
    def free_unpinned_page_count(self) -> int: ...
    def capacity(self) -> Capacity: ...
    def cache_progress(self) -> tuple[int, int]: ...
    @property
    def has_pending_snapshots(self) -> bool: ...
    def snapshot_pending(self, page_hash: bytes) -> bool: ...
    def close(self) -> None: ...
    @property
    def free_page_count(self) -> int: ...
    @property
    def free_slot_count(self) -> int: ...
    def drain_async_reclaims(self) -> int: ...
    def reserved_prefill_pages(self, *, exclude_session_id: str | None = None) -> int: ...

    def begin_prefill(
        self, session_id: str, prompt_tokens: list[int], *, tenant_id: str = "default",
        precomputed_hashes: Sequence[bytes] | None = None,
        vision_spans: tuple[tuple[int, int, Any], ...] = (),
    ) -> PrefillSession: ...

    def prefill_one_chunk(
        self, session_id: str, *, temperature: float = 0.0, top_p: float = 0.95,
        max_chunk_tokens: int | None = None,
    ) -> tuple[int, int | None]: ...

    def prefill_batched_chunks(
        self, session_ids: list[str], *, temperatures: list[float], top_ps: list[float],
    ) -> list[tuple[int, int | None]]: ...

    def prefill(
        self, session_id: str, prompt_tokens: list[int], *,
        temperature: float = 0.0, top_p: float = 0.95,
    ) -> int: ...

    def close_session(
        self, session_id: str, *, commit_turn: bool = True, finish_reason: str | None = None,
        assistant_tool_names: Sequence[str] = (),
    ) -> None: ...


class DecodeEngine(Protocol):
    @property
    def dspark_weights(self) -> object | None: ...
    @property
    def draft_depth(self) -> int: ...
    @property
    def supports_stochastic_dspark(self) -> bool: ...

    def resolve_warm_decode_bucket(
        self, active_sess: Sequence[SessionView], stochastic_mode: str, *, plain: bool,
    ) -> int: ...

    def verify_q_for_batch(self, batch_size: int) -> int: ...
    def draft_k_for_batch(self, batch_size: int) -> int: ...
    def uses_adaptive_verify(self) -> bool: ...

    def decode_step_plain(
        self, session_ids: list[str], input_tokens: list[int], *,
        temperatures: list[float] | None = None, top_ps: list[float] | None = None,
        top_p: float = 0.95, ignore_eos: Sequence[bool] | None = None,
    ) -> list[int]: ...

    def decode_step_dspark(
        self, session_ids: list[str], anchor_tokens: list[int], *,
        temperatures: list[float] | None = None, top_ps: list[float] | None = None,
        top_p: float = 0.95, ignore_eos: Sequence[bool] | None = None,
        budgeted_bucket: int | None = None,
    ) -> list[list[int]]: ...


@runtime_checkable
class PipelinedDecode(Protocol):
    """Submit before materializing the previous step; commit in session order."""

    def submit_plain_step(
        self, session_ids: list[str], input_tokens: list[int], *,
        temperatures: list[float] | None = None, top_ps: list[float] | None = None,
        top_p: float = 0.95, preallocate_lookahead: bool = True,
        ignore_eos: Sequence[bool] | None = None,
    ) -> tuple[PipelineBatchSignature, Any, jax.Array]: ...

    def submit_dspark_step(
        self, session_ids: list[str], anchor_tokens: list[int], *,
        temperatures: list[float] | None = None, top_ps: list[float] | None = None,
        top_p: float = 0.95, preallocate_lookahead: bool = True,
        ignore_eos: Sequence[bool] | None = None, budgeted_bucket: int | None = None,
    ) -> tuple[PipelineBatchSignature, jax.Array, jax.Array, jax.Array]: ...

    def submit_plain_step_from_meta(
        self, sig: PipelineBatchSignature, meta_dev: jax.Array,
    ) -> tuple[Any, jax.Array]: ...

    def submit_dspark_step_from_meta(
        self, sig: PipelineBatchSignature, meta_dev: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]: ...

    def commit_plain_materialized(
        self, session_ids: tuple[str, ...] | list[str], input_tokens: tuple[int, ...] | list[int],
        emitted_tokens: tuple[tuple[int, ...], ...] | list[tuple[int, ...]],
    ) -> None: ...

    def commit_dspark_materialized(
        self, session_ids: tuple[str, ...] | list[str], anchor_tokens: tuple[int, ...] | list[int],
        emitted_tokens: tuple[tuple[int, ...], ...] | list[tuple[int, ...]], *, b_pad: int | None = None,
        submitted_at: float | None = None,
    ) -> None: ...


class Engine(SessionEngine, DecodeEngine, PipelinedDecode, Protocol):
    def maybe_refresh_cached_hbm(self) -> float: ...
    def maybe_enforce_memory_pressure(self) -> object: ...
    def can_coalesce_prefill_sessions(self, session_ids: Sequence[str]) -> bool: ...

    def warmup_shapes(
        self, *, tier: str = "all", max_compile_workers: int | None = None,
        run_dummy_exec: bool = True, on_wave_done: Callable[[], bool | None] | None = None,
        include_vision: bool | None = None,
    ) -> dict[str, Any]: ...
