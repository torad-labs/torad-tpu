"""Power-of-2 XLA Shape Bucketing & Step-Owned Async CPU Prep for Inkling 2 Small on TPU v5p-8.

Ported from `torad-llama.cpp` commits `bab61e7ee`, `e0d715fcc`, `6be0ddde4`, `33398519b`, and
`docs/torad/research/inkling-2-small/22-step-owned-serving.md` onto Inkling 2 Small's 4-chip
TPU `v5p-8` serving stack.

Two core production primitives:

1. `XLAShapeBucketer`:
   Maps dynamic serving dimensions onto static power-of-2 XLA compilation buckets so TPU `v5p`
   NEVER triggers mid-session recompilations:
     - `batch_buckets      = (1, 4, 8, 16, 32)`
     - `page_buckets       = (16, 64, 256, 1024, 2560, 4096)` (up to 524K ctx @ page_size=128)
     - `draft_feed_buckets = (8, 16, 32, 64, 128, 256)`       (DSpark verify / draft-feed pow2)
     - `chunk_buckets      = (128, 256, 512, 1024, 2048, 4096)` (chunked prefill)
   Provides `pad_to_bucket`, `unpad_from_bucket`, `make_valid_mask`, `bucket_key`, and
   `warmup_bucket_plan` (minimal startup precompile set).

2. `StepOwnedDispatcher` (Doc 22 §2-6):
   Strict ownership split between:
     - **Request / Planner Owner** (CPU-only): operates exclusively on immutable CPU facts
       (`request_id`, `slot_id`, `slot_incarnation`, `committed_pos`, `known_prompt_tokens`,
       `has_pending_draft_catchup`). Produces immutable `StepPlan`s and NEVER touches live
       device buffers, mutates KV slots, or acquires physical grants during lookahead.
     - **Execution Owner**: owns `ResourceOwner` / `ResourceLease` grants (atomic all-or-nothing,
       separating device compute release from slow-reader host output release), active
       `StepFuture`s, and completion retirement.

   Hard invariants enforced by construction:
     - **At most 1 submitted device step + at most 1 prepared CPU lookahead `StepPlan`**
       (Doc 22 §6): while Step N (Session A) executes on TPU `v5p`, CPU prepares Step N+1
       (Session B's known prompt/decode work) with zero waiting on A.
     - **Generation tokens (`slot_incarnation`)** (Doc 22 §5-6): canceling a request invalidates
       its generation immediately; late completions release resources cleanly and NEVER commit
       tokens to a canceled request or a reused slot's new tenant.
     - **`6be0ddde4` (deferred draft/MTP catch-up flush)**: a stopped or canceled slot CANNOT
       release its KV pages until any pending deferred DSpark/MTP catch-up write completes
       (`release_slot` checks `has_pending_draft_catchup` and flushes first!).
     - **`33398519b` (reachable-only prompt prefix sharing)**: `select_shareable_prefixes(...)`
       shares ONLY committed prefixes belonging to reachable `ACTIVE`/`PAUSED` sessions — NEVER
       attaches a new request onto a canceled, draining, uncommitted, or invalidated generation!
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Literal, Sequence, TypeVar

import jax
import jax.numpy as jnp
import numpy as np

from models.inkling2_small.serving.kv_session_manager import (
    PAGE_SIZE,
    KVSessionManager,
    SessionStatus,
)

# ---------------------------------------------------------------------------
# 1. Power-of-2 XLA Shape Bucketing (`XLAShapeBucketer`)
# ---------------------------------------------------------------------------
DEFAULT_BATCH_BUCKETS: tuple[int, ...] = (1, 4, 8, 16, 32)
DEFAULT_PAGE_BUCKETS: tuple[int, ...] = (16, 64, 256, 1024, 2560, 4096)  # 4096 * 128 = 524,288 tok
DEFAULT_DRAFT_FEED_BUCKETS: tuple[int, ...] = (8, 16, 32, 64, 128, 256)
DEFAULT_CHUNK_BUCKETS: tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096)

StepMode = Literal["decode", "prefill", "spec_verify", "draft_feed"]
ArrayLike = TypeVar("ArrayLike", np.ndarray, jax.Array)


@dataclass(frozen=True)
class BucketShapeKey:
    """Immutable, hashable XLA compilation cache key for a bucketed serving step."""

    mode: StepMode
    batch_bucket: int
    page_bucket: int
    token_bucket: int
    kv_format: str = "int8"

    def __str__(self) -> str:
        return (
            f"BucketShapeKey(mode={self.mode}, B={self.batch_bucket}, "
            f"pages={self.page_bucket}, tokens={self.token_bucket}, kv={self.kv_format})"
        )


class XLAShapeBucketer:
    """Static power-of-2 XLA shape bucketer eliminating mid-session TPU v5p recompilations."""

    def __init__(
        self,
        *,
        batch_buckets: Sequence[int] = DEFAULT_BATCH_BUCKETS,
        page_buckets: Sequence[int] = DEFAULT_PAGE_BUCKETS,
        draft_feed_buckets: Sequence[int] = DEFAULT_DRAFT_FEED_BUCKETS,
        chunk_buckets: Sequence[int] = DEFAULT_CHUNK_BUCKETS,
    ) -> None:
        self.batch_buckets = self._validate_buckets("batch_buckets", batch_buckets)
        self.page_buckets = self._validate_buckets("page_buckets", page_buckets)
        self.draft_feed_buckets = self._validate_buckets("draft_feed_buckets", draft_feed_buckets)
        self.chunk_buckets = self._validate_buckets("chunk_buckets", chunk_buckets)

    @staticmethod
    def _validate_buckets(name: str, buckets: Sequence[int]) -> tuple[int, ...]:
        vals = tuple(int(b) for b in buckets)
        if not vals:
            raise ValueError(f"{name} must be non-empty.")
        if vals[0] <= 0:
            raise ValueError(f"{name} values must be positive, got {vals}")
        for i in range(1, len(vals)):
            if vals[i] <= vals[i - 1]:
                raise ValueError(f"{name} must be strictly increasing, got {vals}")
        return vals

    @staticmethod
    def select_bucket(value: int, buckets: tuple[int, ...], *, name: str = "value") -> int:
        """Select the smallest static bucket >= `value` (0 maps to `buckets[0]` with empty mask)."""
        v = int(value)
        if v < 0:
            raise ValueError(f"{name} must be non-negative, got {v}")
        if v == 0:
            return buckets[0]
        for b in buckets:
            if b >= v:
                return b
        raise ValueError(f"{name}={v} exceeds maximum XLA bucket {buckets[-1]}")

    def bucket_batch(self, batch_size: int) -> int:
        return self.select_bucket(batch_size, self.batch_buckets, name="batch_size")

    def bucket_pages(self, num_pages: int) -> int:
        return self.select_bucket(num_pages, self.page_buckets, name="num_pages")

    def bucket_draft_feed(self, draft_tokens: int) -> int:
        return self.select_bucket(draft_tokens, self.draft_feed_buckets, name="draft_tokens")

    def bucket_chunk(self, chunk_len: int) -> int:
        return self.select_bucket(chunk_len, self.chunk_buckets, name="chunk_len")

    @staticmethod
    def pad_to_bucket(
        arr: ArrayLike,
        axis: int,
        bucket: int,
        *,
        pad_value: int | float | bool = 0,
    ) -> ArrayLike:
        """Pad `arr` along `axis` to static `bucket` length (supports both NumPy and JAX arrays)."""
        if arr.ndim == 0:
            raise ValueError("Cannot pad a 0-D scalar array along an axis.")
        ax = axis if axis >= 0 else arr.ndim + axis
        if ax < 0 or ax >= arr.ndim:
            raise IndexError(f"axis={axis} out of range for ndim={arr.ndim}")
        orig_len = int(arr.shape[ax])
        target = int(bucket)
        if target < orig_len:
            raise ValueError(
                f"Cannot pad axis {ax} of length {orig_len} down to smaller bucket {target}."
            )
        if orig_len == target:
            return arr
        pad_width = [(0, 0)] * arr.ndim
        pad_width[ax] = (0, target - orig_len)
        if isinstance(arr, jax.Array):
            const = jnp.asarray(pad_value, dtype=arr.dtype)
            return jnp.pad(arr, pad_width, mode="constant", constant_values=const)
        const_np = np.asarray(pad_value, dtype=arr.dtype).item()
        return np.pad(arr, pad_width, mode="constant", constant_values=const_np)

    @staticmethod
    def unpad_from_bucket(
        arr: ArrayLike,
        axis: int,
        orig_len: int,
    ) -> ArrayLike:
        """Slice `arr` along `axis` back to exact `orig_len` (works for both NumPy and JAX)."""
        if arr.ndim == 0:
            raise ValueError("Cannot unpad a 0-D scalar array along an axis.")
        ax = axis if axis >= 0 else arr.ndim + axis
        if ax < 0 or ax >= arr.ndim:
            raise IndexError(f"axis={axis} out of range for ndim={arr.ndim}")
        length = int(orig_len)
        if length < 0 or length > int(arr.shape[ax]):
            raise ValueError(
                f"orig_len={length} out of bounds for axis {ax} with bucket len {arr.shape[ax]}."
            )
        slices = [slice(None)] * arr.ndim
        slices[ax] = slice(0, length)
        return arr[tuple(slices)]

    @staticmethod
    def make_valid_mask(
        orig_len: int,
        bucket: int,
        *,
        backend: Literal["numpy", "jax"] = "numpy",
    ) -> np.ndarray | jax.Array:
        """Build boolean `(bucket,)` mask with `True` for `[:orig_len]` and `False` for padding."""
        n = int(orig_len)
        b = int(bucket)
        if n < 0 or n > b:
            raise ValueError(f"orig_len={n} must satisfy 0 <= orig_len <= bucket={b}")
        if backend == "jax":
            return jnp.arange(b, dtype=jnp.int32) < n
        return np.arange(b, dtype=np.int32) < n

    def bucket_key(
        self,
        *,
        mode: StepMode,
        batch_size: int,
        num_pages: int,
        chunk_len: int | None = None,
        draft_tokens: int | None = None,
        kv_format: str = "int8",
    ) -> BucketShapeKey:
        """Map live dynamic step dimensions onto an immutable static XLA `BucketShapeKey`."""
        b_bkt = self.bucket_batch(batch_size)
        p_bkt = self.bucket_pages(num_pages)

        if mode == "decode":
            t_bkt = 1
        elif mode == "prefill":
            if chunk_len is None:
                raise ValueError("`chunk_len` is required when mode='prefill'.")
            t_bkt = self.bucket_chunk(chunk_len)
        elif mode in ("spec_verify", "draft_feed"):
            if draft_tokens is None:
                raise ValueError(f"`draft_tokens` is required when mode={mode!r}.")
            t_bkt = self.bucket_draft_feed(draft_tokens)
        else:
            raise ValueError(f"Unsupported mode={mode!r}")

        return BucketShapeKey(
            mode=mode,
            batch_bucket=b_bkt,
            page_bucket=p_bkt,
            token_bucket=t_bkt,
            kv_format=str(kv_format),
        )

    def warmup_bucket_plan(
        self,
        *,
        include_modes: Sequence[StepMode] = ("decode", "prefill", "draft_feed"),
        kv_formats: Sequence[str] = ("int8",),
        max_batch: int | None = None,
        max_pages: int | None = None,
        spec_tokens_per_req: int = 8,
    ) -> list[BucketShapeKey]:
        """Return the minimal deduplicated startup XLA precompile set covering every active bucket.

        Avoids wasteful impossible pairs (e.g. `batch_bucket > draft_feed_bucket` or `batch > 1`
        for single-sequence chunked prefill), while guaranteeing 100% coverage across every
        `batch_buckets`, `page_buckets`, `chunk_buckets`, and `draft_feed_buckets` tier.
        """
        batches = tuple(b for b in self.batch_buckets if max_batch is None or b <= max_batch)
        pages = tuple(p for p in self.page_buckets if max_pages is None or p <= max_pages)
        if not batches or not pages:
            return []

        plan: list[BucketShapeKey] = []
        seen: set[BucketShapeKey] = set()

        def _add(k: BucketShapeKey) -> None:
            if k not in seen:
                seen.add(k)
                plan.append(k)

        for kv_fmt in kv_formats:
            if "decode" in include_modes:
                for b in batches:
                    for p in pages:
                        _add(BucketShapeKey("decode", b, p, 1, kv_fmt))

            if "prefill" in include_modes:
                # Chunked prefill runs one sequence chunk at a time (B=1) against its prefix pages
                prefill_b = batches[0]
                for c in self.chunk_buckets:
                    for p in pages:
                        _add(BucketShapeKey("prefill", prefill_b, p, c, kv_fmt))

            for spec_mode in ("draft_feed", "spec_verify"):
                if spec_mode in include_modes:
                    # Pair each batch tier with its natural DSpark draft-feed bucket (B * spec_tokens)
                    # AND ensure every draft_feed_bucket value is represented at least once!
                    covered_df: set[int] = set()
                    for b in batches:
                        df = self.bucket_draft_feed(min(b * spec_tokens_per_req, self.draft_feed_buckets[-1]))
                        covered_df.add(df)
                        for p in pages:
                            _add(BucketShapeKey(spec_mode, b, p, df, kv_fmt))
                    # Cover any remaining draft_feed_buckets using largest feasible batch <= df
                    for df in self.draft_feed_buckets:
                        if df not in covered_df:
                            feasible_b = max((b for b in batches if b <= df), default=batches[0])
                            for p in pages:
                                _add(BucketShapeKey(spec_mode, feasible_b, p, df, kv_fmt))

        return plan


# ---------------------------------------------------------------------------
# 2. Step-Owned Async CPU Prep & Execution Contracts (Doc 22 §2-6)
# ---------------------------------------------------------------------------
class DispatcherError(RuntimeError):
    """Base error for `StepOwnedDispatcher` ownership & lifetime violations."""


class StepInFlightError(DispatcherError):
    """Raised when attempting to submit a 2nd concurrent device step while 1 is in flight."""


class StepNotReadyError(DispatcherError):
    """Raised when reading output rows from a `StepFuture` before device completion."""


class ResourceBusyError(DispatcherError):
    """Raised when a conflicting device or host-output resource is still leased."""


class PendingDraftCatchupError(DispatcherError):
    """Raised if KV release is attempted while a deferred draft/MTP catch-up write is pending (`6be0ddde4`)."""


class SlotState(str, Enum):
    """Lifecycle state of a logical serving slot owned solely by the request planner."""

    IDLE = "idle"
    ACTIVE = "active"
    PAUSED = "paused"
    STOPPED_DRAINING = "stopped_draining"
    CANCELED_DRAINING = "canceled_draining"


@dataclass(frozen=True)
class RequestGenerationRef:
    """Immutable shared identity tying logical request, slot, and monotonic incarnation together."""

    request_id: str
    slot_id: int
    slot_incarnation: int


@dataclass(frozen=True)
class PrefixShareCandidate:
    """Reachable committed prefix candidate returned by `select_shareable_prefixes` (`33398519b`)."""

    source_slot_id: int
    source_request_id: str
    source_incarnation: int
    shared_prefix_len: int
    shared_full_pages: int


@dataclass(frozen=True)
class PrefixShareGrant:
    """CPU-planned prefix share attachment from a reachable committed source slot to a target."""

    target: RequestGenerationRef
    source_slot_id: int
    source_request_id: str
    source_incarnation: int
    shared_prefix_len: int
    shared_full_pages: int


@dataclass(frozen=True)
class StepPlan:
    """CPU-only immutable step description produced by the Request/Planner Owner (Doc 22 §2 & §6).

    Holds ONLY immutable CPU values — NEVER holds live device buffers, KV allocations, or locks.
    """

    step_id: int
    mode: StepMode
    request_generations: tuple[RequestGenerationRef, ...]
    committed_positions: tuple[int, ...]
    bucket_shape: BucketShapeKey
    prefix_shares: tuple[PrefixShareGrant, ...]
    pending_draft_catchup: tuple[RequestGenerationRef, ...]
    input_token_spans: tuple[tuple[int, ...], ...] = ()
    dependent_on_step_id: int | None = None
    max_seq_pages: int = 0


@dataclass
class ResourceLease:
    """Execution-owner resource grant separating device compute lifetime from host output reader lifetime."""

    step_id: int
    device_resources: frozenset[str]
    host_output_resources: frozenset[str]
    compute_released: bool = False
    output_released: bool = False


class ResourceOwner:
    """Atomic all-or-nothing physical resource lease manager (Doc 22 §3).

    Guarantees:
      1. Conflicting resources for a submission are acquired ALL together or NONE (zero partial
         reservations held waiting on another reservation).
      2. Device compute resources release when execution finishes, while host output buffers stay
         protected until the final CPU reader calls `result.release()`.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._device_leases: dict[str, int] = {}      # resource_name -> step_id
        self._host_output_leases: dict[str, int] = {} # resource_name -> step_id

    def active_device_resources(self) -> dict[str, int]:
        with self._lock:
            return dict(self._device_leases)

    def active_host_output_resources(self) -> dict[str, int]:
        with self._lock:
            return dict(self._host_output_leases)

    def acquire_all_or_none(
        self,
        step_id: int,
        *,
        device_resources: Sequence[str],
        host_output_resources: Sequence[str],
    ) -> ResourceLease:
        dev_set = frozenset(device_resources)
        out_set = frozenset(host_output_resources)
        with self._lock:
            dev_conflicts = [r for r in dev_set if r in self._device_leases]
            out_conflicts = [r for r in out_set if r in self._host_output_leases]
            if dev_conflicts or out_conflicts:
                details: list[str] = []
                if dev_conflicts:
                    details.append(
                        "device="
                        + ",".join(f"{r}(held by step {self._device_leases[r]})" for r in sorted(dev_conflicts))
                    )
                if out_conflicts:
                    details.append(
                        "host_output="
                        + ",".join(
                            f"{r}(held by step {self._host_output_leases[r]})" for r in sorted(out_conflicts)
                        )
                    )
                raise ResourceBusyError(
                    f"Cannot acquire resources for step {step_id}: busy " + "; ".join(details)
                )
            for r in dev_set:
                self._device_leases[r] = step_id
            for r in out_set:
                self._host_output_leases[r] = step_id
            return ResourceLease(
                step_id=step_id,
                device_resources=dev_set,
                host_output_resources=out_set,
            )

    def release_compute(self, lease: ResourceLease) -> None:
        with self._lock:
            if lease.compute_released:
                return
            for r in lease.device_resources:
                if self._device_leases.get(r) == lease.step_id:
                    del self._device_leases[r]
            lease.compute_released = True

    def release_output(self, lease: ResourceLease) -> None:
        with self._lock:
            if lease.output_released:
                return
            for r in lease.host_output_resources:
                if self._host_output_leases.get(r) == lease.step_id:
                    del self._host_output_leases[r]
            lease.output_released = True

    def release_all(self, lease: ResourceLease) -> None:
        self.release_compute(lease)
        self.release_output(lease)


@dataclass
class StepExecutionOutput:
    """Payload returned by an execution backend callable for a submitted `StepPlan`."""

    emitted_tokens: Sequence[int | None]
    next_positions: Sequence[int] | None = None
    output_rows: Any = None


@dataclass
class StepResult:
    """Immutable step output frozen to the submission's exact row generations & resource lease."""

    step_id: int
    row_generations: tuple[RequestGenerationRef, ...]
    emitted_tokens: tuple[int | None, ...]
    next_positions: tuple[int, ...]
    output_rows: Any
    host_output_buffer_id: str
    lease: ResourceLease
    _resource_owner: ResourceOwner = field(repr=False)

    @property
    def released(self) -> bool:
        return self.lease.output_released

    def release(self) -> None:
        """Release the host output buffer grant once the CPU reader/sampler finishes reading."""
        self._resource_owner.release_output(self.lease)


class StepFuture:
    """Handle owned by the Execution Owner representing one submitted async device step."""

    def __init__(
        self,
        step_id: int,
        plan: StepPlan,
        lease: ResourceLease,
        resource_owner: ResourceOwner,
        host_output_buffer_id: str,
    ) -> None:
        self.step_id = int(step_id)
        self.plan = plan
        self.lease = lease
        self.host_output_buffer_id = host_output_buffer_id
        self._resource_owner = resource_owner
        self._done_event = threading.Event()
        self._result: StepResult | None = None
        self._exception: BaseException | None = None

    @property
    def done(self) -> bool:
        return self._done_event.is_set()

    @property
    def failed(self) -> bool:
        return self._done_event.is_set() and self._exception is not None

    @property
    def exception(self) -> BaseException | None:
        return self._exception

    def _set_output(self, exec_out: StepExecutionOutput) -> None:
        n_rows = len(self.plan.request_generations)
        emitted = tuple(exec_out.emitted_tokens)
        if len(emitted) != n_rows:
            raise ValueError(
                f"Step {self.step_id} produced {len(emitted)} emitted_tokens for {n_rows} planned rows."
            )
        if exec_out.next_positions is not None:
            nxt_pos = tuple(int(p) for p in exec_out.next_positions)
            if len(nxt_pos) != n_rows:
                raise ValueError(
                    f"Step {self.step_id} produced {len(nxt_pos)} next_positions for {n_rows} planned rows."
                )
        else:
            nxt_pos = tuple(
                self.plan.committed_positions[i]
                + (
                    len(self.plan.input_token_spans[i])
                    if self.plan.mode == "prefill" and i < len(self.plan.input_token_spans)
                    else (1 if emitted[i] is not None else 0)
                )
                for i in range(n_rows)
            )
        self._result = StepResult(
            step_id=self.step_id,
            row_generations=self.plan.request_generations,
            emitted_tokens=emitted,
            next_positions=nxt_pos,
            output_rows=exec_out.output_rows,
            host_output_buffer_id=self.host_output_buffer_id,
            lease=self.lease,
            _resource_owner=self._resource_owner,
        )
        # Device compute finishes as soon as producer completes; host output stays leased until reader releases
        self._resource_owner.release_compute(self.lease)
        self._done_event.set()

    def _set_exception(self, exc: BaseException) -> None:
        self._exception = exc
        # On execution failure, release ALL grants so nothing leaks
        self._resource_owner.release_all(self.lease)
        self._done_event.set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done_event.wait(timeout=timeout)

    def result(self, *, block: bool = True, timeout: float | None = None) -> StepResult:
        """Return `StepResult` once complete; raises `StepNotReadyError` if `block=False` and pending."""
        if not self._done_event.is_set():
            if not block:
                raise StepNotReadyError(
                    f"Step {self.step_id} has not completed yet; output rows are inaccessible."
                )
            finished = self._done_event.wait(timeout=timeout)
            if not finished:
                raise StepNotReadyError(f"Timed out waiting for step {self.step_id}.")
        if self._exception is not None:
            raise self._exception
        assert self._result is not None
        return self._result


@dataclass(frozen=True)
class StepCommitOutcome:
    """Result of retiring a completed `StepFuture` on the Request/Planner Owner."""

    step_id: int
    committed_requests: tuple[RequestGenerationRef, ...]
    dropped_stale_requests: tuple[RequestGenerationRef, ...]
    failed: bool = False
    error: str | None = None


@dataclass
class _SlotRecord:
    """Internal CPU-owned slot state (mutated ONLY by the Request/Planner Owner)."""

    slot_id: int
    status: SlotState = SlotState.IDLE
    slot_incarnation: int = 0
    committed_incarnation: int = 0
    request_id: str | None = None
    session_id: str | None = None
    mode: StepMode = "prefill"
    known_prompt_tokens: tuple[int, ...] = ()
    committed_pos: int = 0
    emitted_tokens: list[int] = field(default_factory=list)
    canceled: bool = False
    has_pending_draft_catchup: bool = False
    draft_catchup_tokens: tuple[int, ...] = ()
    kv_pages_held: bool = False
    kv_pages: tuple[int, ...] = ()
    draft_tokens_proposed: int = 0

    @property
    def current_ref(self) -> RequestGenerationRef | None:
        if self.request_id is None:
            return None
        return RequestGenerationRef(
            request_id=self.request_id,
            slot_id=self.slot_id,
            slot_incarnation=self.slot_incarnation,
        )


class StepOwnedDispatcher:
    """Step-Owned Async CPU Planner & Execution Dispatcher (Doc 22 §2-6 + `6be0ddde4` + `33398519b`).

    Separates pure-CPU request planning from physical device execution with:
      - At most 1 submitted device step (`_inflight_future`) + 1 prepared CPU lookahead (`_prepared_lookahead`)
      - Monotonic `slot_incarnation` generation tokens blocking stale commits to reused slots
      - Deferred draft/MTP catch-up flush guard (`6be0ddde4`) preventing KV release before catch-up completes
      - Reachable-only prompt prefix sharing (`33398519b`) excluding canceled/uncommitted/invalidated slots
      - Power-of-2 XLA shape bucketing via `XLAShapeBucketer` on every `StepPlan`
    """

    def __init__(
        self,
        *,
        num_slots: int = 32,
        bucketer: XLAShapeBucketer | None = None,
        kv_manager: KVSessionManager | None = None,
        page_size: int = PAGE_SIZE,
        draft_catchup_flush_fn: Callable[[int, int, tuple[int, ...]], None] | None = None,
        kv_release_fn: Callable[[int, int, tuple[int, ...]], None] | None = None,
        num_host_output_buffers: int = 2,
    ) -> None:
        if num_slots <= 0:
            raise ValueError(f"num_slots must be positive, got {num_slots}")
        if num_host_output_buffers <= 0:
            raise ValueError(f"num_host_output_buffers must be positive, got {num_host_output_buffers}")

        self.num_slots = int(num_slots)
        self.page_size = int(page_size)
        self.bucketer = bucketer or XLAShapeBucketer()
        self.kv_manager = kv_manager
        self._default_draft_flush_fn = draft_catchup_flush_fn
        self._default_kv_release_fn = kv_release_fn
        self._num_host_output_buffers = int(num_host_output_buffers)

        self._lock = threading.RLock()
        self._slots: dict[int, _SlotRecord] = {i: _SlotRecord(slot_id=i) for i in range(self.num_slots)}
        self._request_to_slot: dict[str, int] = {}

        # Execution owner state (strictly <= 1 submitted device step + <= 1 CPU lookahead)
        self.resource_owner = ResourceOwner()
        self._inflight_future: StepFuture | None = None
        self._prepared_lookahead: StepPlan | None = None
        self._next_step_id: int = 1
        self._output_buf_cursor: int = 0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tpu-step-exec")
        self._closed = False

        # Observability & audit trail (verifies ordering invariants in tests & telemetry)
        self.audit_events: list[tuple[str, int, int]] = []
        self.prepared_plans_created: int = 0
        self.prepared_plans_consumed: int = 0
        self.prepared_plans_rebound: int = 0
        self.prepared_plans_discarded: int = 0
        self.stale_commits_dropped: int = 0
        self.draft_catchup_flushes_completed: int = 0
        self.steps_submitted: int = 0
        self.steps_retired: int = 0

    def close(self, *, wait: bool = True) -> None:
        """Shut down the execution worker thread cleanly."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=wait)

    def __enter__(self) -> StepOwnedDispatcher:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(wait=True)

    # ---- Introspection properties ----
    @property
    def inflight_step_count(self) -> int:
        with self._lock:
            return 1 if self._inflight_future is not None else 0

    @property
    def prepared_lookahead_count(self) -> int:
        with self._lock:
            return 1 if self._prepared_lookahead is not None else 0

    @property
    def inflight_future(self) -> StepFuture | None:
        with self._lock:
            return self._inflight_future

    @property
    def prepared_lookahead(self) -> StepPlan | None:
        with self._lock:
            return self._prepared_lookahead

    def get_slot_snapshot(self, slot_id: int) -> dict[str, Any]:
        """Return a pure-CPU immutable snapshot of a slot's current ownership state."""
        with self._lock:
            s = self._slots[slot_id]
            return {
                "slot_id": s.slot_id,
                "status": s.status,
                "slot_incarnation": s.slot_incarnation,
                "committed_incarnation": s.committed_incarnation,
                "request_id": s.request_id,
                "session_id": s.session_id,
                "mode": s.mode,
                "committed_pos": s.committed_pos,
                "known_prompt_len": len(s.known_prompt_tokens),
                "emitted_tokens": tuple(s.emitted_tokens),
                "canceled": s.canceled,
                "has_pending_draft_catchup": s.has_pending_draft_catchup,
                "kv_pages_held": s.kv_pages_held,
                "kv_pages": s.kv_pages,
            }

    # ---- Request / Planner Owner Mutations (pure CPU, never waits on device) ----
    def admit_request(
        self,
        request_id: str,
        prompt_tokens: Sequence[int] | np.ndarray,
        *,
        slot_id: int | None = None,
        session_id: str | None = None,
        committed_pos: int = 0,
        mode: StepMode = "prefill",
        pending_draft_catchup: bool = False,
        draft_catchup_tokens: Sequence[int] = (),
        kv_pages: Sequence[int] = (),
        draft_tokens_proposed: int = 0,
    ) -> RequestGenerationRef:
        """Admit a request into an `IDLE` slot on CPU with a fresh monotonic `slot_incarnation`."""
        tok_tuple = tuple(int(t) for t in np.asarray(prompt_tokens, dtype=np.int32).reshape(-1))
        if committed_pos < 0 or committed_pos > len(tok_tuple):
            raise ValueError(
                f"committed_pos={committed_pos} must be in [0, {len(tok_tuple)}]."
            )

        with self._lock:
            if request_id in self._request_to_slot:
                raise ValueError(f"Request {request_id!r} is already admitted.")

            chosen: _SlotRecord | None = None
            if slot_id is not None:
                cand = self._slots[slot_id]
                if cand.status != SlotState.IDLE or cand.kv_pages_held or cand.has_pending_draft_catchup:
                    raise ResourceBusyError(
                        f"Slot {slot_id} is not idle/reusable "
                        f"(status={cand.status.value}, kv_pages_held={cand.kv_pages_held}, "
                        f"pending_draft_catchup={cand.has_pending_draft_catchup})."
                    )
                chosen = cand
            else:
                for sid in range(self.num_slots):
                    cand = self._slots[sid]
                    if (
                        cand.status == SlotState.IDLE
                        and not cand.kv_pages_held
                        and not cand.has_pending_draft_catchup
                    ):
                        chosen = cand
                        break
            if chosen is None:
                raise ResourceBusyError(f"All {self.num_slots} slots are occupied or draining.")

            chosen.slot_incarnation += 1
            chosen.committed_incarnation = chosen.slot_incarnation
            chosen.status = SlotState.ACTIVE
            chosen.request_id = request_id
            chosen.session_id = session_id or request_id
            chosen.mode = mode
            chosen.known_prompt_tokens = tok_tuple
            chosen.committed_pos = int(committed_pos)
            chosen.emitted_tokens = []
            chosen.canceled = False
            chosen.has_pending_draft_catchup = bool(pending_draft_catchup)
            chosen.draft_catchup_tokens = tuple(int(t) for t in draft_catchup_tokens)
            chosen.kv_pages_held = True
            chosen.kv_pages = tuple(int(p) for p in kv_pages)
            chosen.draft_tokens_proposed = int(draft_tokens_proposed)

            self._request_to_slot[request_id] = chosen.slot_id
            return RequestGenerationRef(
                request_id=request_id,
                slot_id=chosen.slot_id,
                slot_incarnation=chosen.slot_incarnation,
            )

    def pause_slot(self, slot_id: int) -> None:
        """Pause an active slot (remains reachable for committed prefix sharing while resident)."""
        with self._lock:
            s = self._slots[slot_id]
            if s.status != SlotState.ACTIVE:
                raise DispatcherError(f"Cannot pause slot {slot_id} in state {s.status.value}.")
            s.status = SlotState.PAUSED

    def mark_pending_draft_catchup(
        self,
        slot_id: int,
        tokens: Sequence[int] = (),
    ) -> None:
        """Record a deferred DSpark/MTP catch-up write that must flush before KV release (`6be0ddde4`)."""
        with self._lock:
            s = self._slots[slot_id]
            if s.status == SlotState.IDLE:
                raise DispatcherError(f"Cannot mark pending draft catch-up on IDLE slot {slot_id}.")
            s.has_pending_draft_catchup = True
            s.draft_catchup_tokens = tuple(int(t) for t in tokens)

    def flush_pending_draft_catchup(
        self,
        slot_id: int,
        *,
        flush_fn: Callable[[int, int, tuple[int, ...]], None] | None = None,
    ) -> bool:
        """Execute pending deferred DSpark/MTP catch-up write for `slot_id` (`6be0ddde4`)."""
        with self._lock:
            s = self._slots[slot_id]
            if not s.has_pending_draft_catchup:
                return False
            incarnation = s.slot_incarnation
            pending_toks = s.draft_catchup_tokens
            fn = flush_fn or self._default_draft_flush_fn

        # Execute flush outside lock? Keep atomic relative to release_slot on same slot by running
        # under lock or guarding state; flush is lightweight host/queue enqueue.
        if fn is not None:
            fn(slot_id, incarnation, pending_toks)

        with self._lock:
            s = self._slots[slot_id]
            s.has_pending_draft_catchup = False
            s.draft_catchup_tokens = ()
            self.draft_catchup_flushes_completed += 1
            self.audit_events.append(("draft_catchup_flush", slot_id, incarnation))
            return True

    def stop_slot(self, slot_id: int) -> RequestGenerationRef | None:
        """Mark a slot stopped (e.g. EOS / stop string); enters draining until flushed & released."""
        with self._lock:
            s = self._slots[slot_id]
            if s.status == SlotState.IDLE:
                return None
            old_ref = s.current_ref
            if s.request_id is not None:
                self._request_to_slot.pop(s.request_id, None)
            s.status = SlotState.STOPPED_DRAINING
            s.slot_incarnation += 1  # invalidate prior incarnation so late completions cannot commit
            self.audit_events.append(("slot_stopped", slot_id, s.slot_incarnation))
            return old_ref

    def cancel_request(self, request_id: str) -> RequestGenerationRef | None:
        """Cancel a request mid-flight or queued: invalidates generation immediately (Doc 22 §5).

        Does NOT cancel an in-flight device transfer or prematurely free KV pages; late completions
        release resources cleanly and never commit tokens to a canceled request or a reused slot.
        """
        with self._lock:
            slot_id = self._request_to_slot.pop(request_id, None)
            if slot_id is None:
                return None
            s = self._slots[slot_id]
            old_ref = s.current_ref
            s.canceled = True
            s.status = SlotState.CANCELED_DRAINING
            s.slot_incarnation += 1  # invalidate prior generation immediately!
            self.audit_events.append(("request_canceled", slot_id, s.slot_incarnation))
            return old_ref

    def _slot_in_inflight_step(self, slot_id: int) -> bool:
        fut = self._inflight_future
        if fut is None:
            return False
        return any(ref.slot_id == slot_id for ref in fut.plan.request_generations)

    def release_slot(
        self,
        slot_id: int,
        *,
        flush_fn: Callable[[int, int, tuple[int, ...]], None] | None = None,
        kv_release_fn: Callable[[int, int, tuple[int, ...]], None] | None = None,
        allow_auto_flush: bool = True,
    ) -> bool:
        """Release a stopped/canceled slot's KV pages ONLY after in-flight work AND deferred
        draft/MTP catch-up flush complete (`6be0ddde4` + Doc 22 §3).
        """
        with self._lock:
            s = self._slots[slot_id]
            if s.status == SlotState.IDLE and not s.kv_pages_held:
                return False
            if self._slot_in_inflight_step(slot_id):
                raise ResourceBusyError(
                    f"Cannot release slot {slot_id} while step {self._inflight_future.step_id} "
                    "is still in flight (cancellation is not DMA completion)."
                )
            if s.status in (SlotState.ACTIVE, SlotState.PAUSED):
                # Transition to draining first so prefix sharing stops immediately
                if s.request_id is not None:
                    self._request_to_slot.pop(s.request_id, None)
                s.status = SlotState.STOPPED_DRAINING
                s.slot_incarnation += 1

            # `6be0ddde4` invariant: NEVER release KV pages while deferred draft catch-up is pending!
            if s.has_pending_draft_catchup:
                if not allow_auto_flush:
                    raise PendingDraftCatchupError(
                        f"Slot {slot_id} has pending deferred draft/MTP catch-up; "
                        "must flush before releasing KV pages (6be0ddde4)."
                    )
                self.flush_pending_draft_catchup(slot_id, flush_fn=flush_fn)
                assert not s.has_pending_draft_catchup

            incarnation = s.slot_incarnation
            pages = s.kv_pages
            rel_fn = kv_release_fn or self._default_kv_release_fn
            if rel_fn is not None:
                rel_fn(slot_id, incarnation, pages)

            self.audit_events.append(("kv_pages_release", slot_id, incarnation))
            s.kv_pages_held = False
            s.kv_pages = ()
            s.status = SlotState.IDLE
            s.request_id = None
            s.session_id = None
            s.known_prompt_tokens = ()
            s.committed_pos = 0
            s.emitted_tokens = []
            s.canceled = False
            s.draft_tokens_proposed = 0
            return True

    # ---- `33398519b` Reachable-Only Prompt Prefix Sharing ----
    def select_shareable_prefixes(
        self,
        query_tokens: Sequence[int] | np.ndarray,
        *,
        exclude_slot_ids: Sequence[int] = (),
        min_prefix_tokens: int | None = None,
        page_align: bool = True,
    ) -> list[PrefixShareCandidate]:
        """Return ONLY reachable active/committed prefix candidates matching `query_tokens` (`33398519b`).

        Strictly excludes:
          - `IDLE`, `STOPPED_DRAINING`, `CANCELED_DRAINING` slots
          - Canceled slots or slots whose `slot_incarnation != committed_incarnation`
          - Uncommitted token spans beyond `slot.committed_pos`
          - Non-resident / closed sessions if `self.kv_manager` is attached
        """
        q_arr = np.asarray(query_tokens, dtype=np.int32).reshape(-1)
        q_len = int(q_arr.shape[0])
        min_toks = self.page_size if min_prefix_tokens is None else int(min_prefix_tokens)
        if q_len == 0 or q_len < min_toks:
            return []

        excluded = set(int(x) for x in exclude_slot_ids)
        candidates: list[PrefixShareCandidate] = []

        with self._lock:
            for sid, s in self._slots.items():
                if sid in excluded:
                    continue
                # Strict reachability check (`33398519b`)
                if s.status not in (SlotState.ACTIVE, SlotState.PAUSED):
                    continue
                if s.canceled or s.request_id is None:
                    continue
                if s.slot_incarnation != s.committed_incarnation:
                    continue
                if s.committed_pos < min_toks:
                    continue
                if self.kv_manager is not None and s.session_id is not None:
                    kv_sess = self.kv_manager.sessions.get(s.session_id)
                    if kv_sess is None or kv_sess.status not in (
                        SessionStatus.ACTIVE,
                        SessionStatus.PAUSED,
                    ):
                        continue

                # Compare STRICTLY within committed frontier [0 : committed_pos)
                max_cmp = min(q_len, s.committed_pos, len(s.known_prompt_tokens))
                if max_cmp < min_toks:
                    continue

                match_len = 0
                src_toks = s.known_prompt_tokens
                for i in range(max_cmp):
                    if int(q_arr[i]) == src_toks[i]:
                        match_len += 1
                    else:
                        break

                if page_align:
                    match_len = (match_len // self.page_size) * self.page_size

                if match_len >= min_toks:
                    candidates.append(
                        PrefixShareCandidate(
                            source_slot_id=sid,
                            source_request_id=s.request_id,
                            source_incarnation=s.slot_incarnation,
                            shared_prefix_len=match_len,
                            shared_full_pages=match_len // self.page_size,
                        )
                    )

        candidates.sort(key=lambda c: (-c.shared_prefix_len, c.source_slot_id))
        return candidates

    # ---- CPU-Only Lookahead Planning (Doc 22 §2 & §6) ----
    def _build_plan_for_slots(
        self,
        slots: Sequence[_SlotRecord],
        *,
        step_id: int,
        mode: StepMode,
        kv_format: str,
        dependent_on_step_id: int | None,
    ) -> StepPlan:
        refs = tuple(
            RequestGenerationRef(
                request_id=s.request_id,  # type: ignore[arg-type]
                slot_id=s.slot_id,
                slot_incarnation=s.slot_incarnation,
            )
            for s in slots
        )
        committed_positions = tuple(s.committed_pos for s in slots)
        pending_catchup = tuple(
            ref for ref, s in zip(refs, slots) if s.has_pending_draft_catchup
        )

        # Compute immutable known input spans (unprefilled prompt suffix for prefill, or latest token)
        input_spans: list[tuple[int, ...]] = []
        prefix_shares: list[PrefixShareGrant] = []
        max_pages = 1

        for ref, s in zip(refs, slots):
            total_known = len(s.known_prompt_tokens)
            pages_needed = max(1, (max(total_known, s.committed_pos) + self.page_size - 1) // self.page_size)
            if pages_needed > max_pages:
                max_pages = pages_needed

            if mode == "prefill":
                # Check reachable-only prefix sharing for unprefilled slots (`33398519b`)
                effective_start = s.committed_pos
                if s.committed_pos == 0 and total_known >= self.page_size:
                    cands = self.select_shareable_prefixes(
                        s.known_prompt_tokens,
                        exclude_slot_ids=(s.slot_id,),
                    )
                    if cands:
                        best = cands[0]
                        prefix_shares.append(
                            PrefixShareGrant(
                                target=ref,
                                source_slot_id=best.source_slot_id,
                                source_request_id=best.source_request_id,
                                source_incarnation=best.source_incarnation,
                                shared_prefix_len=best.shared_prefix_len,
                                shared_full_pages=best.shared_full_pages,
                            )
                        )
                        effective_start = min(best.shared_prefix_len, total_known)
                span = s.known_prompt_tokens[
                    effective_start : effective_start + self.bucketer.chunk_buckets[-1]
                ]
                input_spans.append(span)
            else:
                # Decode / spec_verify / draft_feed: use latest known token on CPU
                last_tok = (
                    (s.emitted_tokens[-1],)
                    if s.emitted_tokens
                    else (s.known_prompt_tokens[-1:] if s.known_prompt_tokens else ())
                )
                input_spans.append(last_tok)

        if mode == "prefill":
            chunk_len = max((len(sp) for sp in input_spans), default=1)
            chunk_len = max(1, min(chunk_len, self.bucketer.chunk_buckets[-1]))
            bkt_shape = self.bucketer.bucket_key(
                mode="prefill",
                batch_size=len(slots),
                num_pages=max_pages,
                chunk_len=chunk_len,
                kv_format=kv_format,
            )
        elif mode in ("spec_verify", "draft_feed"):
            total_draft = sum(max(1, s.draft_tokens_proposed) for s in slots)
            bkt_shape = self.bucketer.bucket_key(
                mode=mode,
                batch_size=len(slots),
                num_pages=max_pages,
                draft_tokens=total_draft,
                kv_format=kv_format,
            )
        else:
            bkt_shape = self.bucketer.bucket_key(
                mode="decode",
                batch_size=len(slots),
                num_pages=max_pages,
                kv_format=kv_format,
            )

        return StepPlan(
            step_id=step_id,
            mode=mode,
            request_generations=refs,
            committed_positions=committed_positions,
            bucket_shape=bkt_shape,
            prefix_shares=tuple(prefix_shares),
            pending_draft_catchup=pending_catchup,
            input_token_spans=tuple(input_spans),
            dependent_on_step_id=dependent_on_step_id,
            max_seq_pages=max_pages,
        )

    def _is_ref_live(self, ref: RequestGenerationRef) -> bool:
        s = self._slots[ref.slot_id]
        return (
            s.status == SlotState.ACTIVE
            and not s.canceled
            and s.request_id == ref.request_id
            and s.slot_incarnation == ref.slot_incarnation
        )

    def prepare_next_step(
        self,
        *,
        mode: StepMode | None = None,
        max_batch_size: int | None = None,
        kv_format: str = "int8",
    ) -> StepPlan | None:
        """Prepare AT MOST ONE CPU-only lookahead `StepPlan` without touching device resources (Doc 22 §6).

        While Step N (e.g. Session A) executes on TPU v5p, this selects independent ready work
        (e.g. Session B with known CPU prompt/decode state) and freezes an immutable `StepPlan`
        holding `step_id`, `request_generations`, `committed_positions`, pow2 `bucket_shape`,
        reachable-only `prefix_shares`, and `pending_draft_catchup`.

        NEVER waits on `_inflight_future`, NEVER mutates KV slots, NEVER acquires a `ResourceLease`.
        """
        with self._lock:
            # Enforce <= 1 prepared unsubmitted lookahead StepPlan!
            if self._prepared_lookahead is not None:
                if any(self._is_ref_live(ref) for ref in self._prepared_lookahead.request_generations):
                    return self._prepared_lookahead
                # All members were canceled/invalidated -> discard stale lookahead
                self._prepared_lookahead = None
                self.prepared_plans_discarded += 1

            inflight_slots = (
                {ref.slot_id for ref in self._inflight_future.plan.request_generations}
                if self._inflight_future is not None
                else set()
            )

            # Gather independent ACTIVE slots not currently waiting on the in-flight device step
            ready: list[_SlotRecord] = []
            for sid in range(self.num_slots):
                s = self._slots[sid]
                if s.status != SlotState.ACTIVE or s.canceled or s.request_id is None:
                    continue
                if sid in inflight_slots:
                    # Doc 22 §6: do not guess A's unconfirmed token while A is in flight!
                    continue
                if mode is not None and s.mode != mode:
                    continue
                ready.append(s)

            if not ready:
                return None

            chosen_mode: StepMode = mode if mode is not None else ready[0].mode
            same_mode = [s for s in ready if s.mode == chosen_mode]
            cap = (
                int(max_batch_size)
                if max_batch_size is not None
                else (1 if chosen_mode == "prefill" else self.bucketer.batch_buckets[-1])
            )
            selected = same_mode[:cap]
            if not selected:
                return None

            step_id = self._next_step_id
            self._next_step_id += 1
            plan = self._build_plan_for_slots(
                selected,
                step_id=step_id,
                mode=chosen_mode,
                kv_format=kv_format,
                dependent_on_step_id=None,
            )
            self._prepared_lookahead = plan
            self.prepared_plans_created += 1
            return plan

    def rebind_prepared_plan(self) -> StepPlan | None:
        """Rebind the prepared CPU lookahead against live generations before submission (Doc 22 §6).

        Drops only canceled/invalidated members; preserves still-valid members unchanged without
        reconstructing the plan when all members remain valid.
        """
        with self._lock:
            plan = self._prepared_lookahead
            if plan is None:
                return None

            live_refs = [ref for ref in plan.request_generations if self._is_ref_live(ref)]
            if not live_refs:
                self._prepared_lookahead = None
                self.prepared_plans_discarded += 1
                return None

            # Also verify any prefix_shares still point to reachable live generations (`33398519b`)
            valid_shares = tuple(
                sh
                for sh in plan.prefix_shares
                if self._is_ref_live(sh.target)
                and self._slots[sh.source_slot_id].status in (SlotState.ACTIVE, SlotState.PAUSED)
                and not self._slots[sh.source_slot_id].canceled
                and self._slots[sh.source_slot_id].slot_incarnation == sh.source_incarnation
            )

            if len(live_refs) == len(plan.request_generations) and len(valid_shares) == len(
                plan.prefix_shares
            ):
                # Fast path: consume prepared plan directly without reconstructing!
                self._prepared_lookahead = None
                self.prepared_plans_consumed += 1
                return plan

            # Partial invalidation: preserve still-valid members cleanly
            self._prepared_lookahead = None
            self.prepared_plans_rebound += 1
            surviving_slots = [self._slots[ref.slot_id] for ref in live_refs]
            return self._build_plan_for_slots(
                surviving_slots,
                step_id=plan.step_id,
                mode=plan.mode,
                kv_format=plan.bucket_shape.kv_format,
                dependent_on_step_id=plan.dependent_on_step_id,
            )

    # ---- Execution Owner Submission & Retirement ----
    def _next_output_buffer_id(self) -> str:
        buf_id = f"host_output_buf_{self._output_buf_cursor % self._num_host_output_buffers}"
        self._output_buf_cursor += 1
        return buf_id

    def submit_step(
        self,
        plan: StepPlan,
        execute_fn: Callable[[StepPlan], StepExecutionOutput],
        *,
        host_output_buffer_id: str | None = None,
    ) -> StepFuture:
        """Submit ONE device step asynchronously under atomic `ResourceLease` protection.

        Enforces at most 1 submitted device step at a time (`StepInFlightError`). Returns
        `StepFuture` immediately without blocking the caller / request owner!
        """
        with self._lock:
            if self._closed:
                raise DispatcherError("StepOwnedDispatcher is closed.")
            if self._inflight_future is not None:
                raise StepInFlightError(
                    f"Cannot submit step {plan.step_id}: step {self._inflight_future.step_id} "
                    "is already in flight (at most 1 submitted device step allowed)."
                )
            # If the caller is explicitly submitting the cached prepared lookahead, consume it
            if self._prepared_lookahead is plan:
                self._prepared_lookahead = None
                self.prepared_plans_consumed += 1

            out_buf_id = host_output_buffer_id or self._next_output_buffer_id()
            dev_resources = ["tpu_mesh_compute"] + [
                f"slot_kv:{ref.slot_id}" for ref in plan.request_generations
            ]
            lease = self.resource_owner.acquire_all_or_none(
                plan.step_id,
                device_resources=dev_resources,
                host_output_resources=[out_buf_id],
            )
            fut = StepFuture(
                step_id=plan.step_id,
                plan=plan,
                lease=lease,
                resource_owner=self.resource_owner,
                host_output_buffer_id=out_buf_id,
            )
            self._inflight_future = fut
            self.steps_submitted += 1

        def _run() -> None:
            try:
                exec_out = execute_fn(plan)
                if not isinstance(exec_out, StepExecutionOutput):
                    raise TypeError(
                        f"execute_fn must return StepExecutionOutput, got {type(exec_out).__name__}"
                    )
                fut._set_output(exec_out)
            except BaseException as exc:  # noqa: BLE001
                fut._set_exception(exc)

        self._executor.submit(_run)
        return fut

    def submit_prepared_step(
        self,
        execute_fn: Callable[[StepPlan], StepExecutionOutput],
        *,
        host_output_buffer_id: str | None = None,
    ) -> StepFuture | None:
        """Rebind and submit the prepared CPU lookahead `StepPlan` once the device is ready."""
        with self._lock:
            if self._inflight_future is not None:
                raise StepInFlightError(
                    f"Cannot submit prepared step: step {self._inflight_future.step_id} is still in flight."
                )
            bound_plan = self.rebind_prepared_plan()
            if bound_plan is None:
                return None
            return self.submit_step(
                bound_plan,
                execute_fn,
                host_output_buffer_id=host_output_buffer_id,
            )

    def apply_step_result(
        self,
        result: StepResult,
        *,
        release_output: bool = True,
    ) -> StepCommitOutcome:
        """Commit rows of a completed `StepResult` strictly matching live `slot_incarnation`s.

        Stale/canceled/reused-slot rows are dropped safely with ZERO mutation to new tenants.
        """
        committed: list[RequestGenerationRef] = []
        dropped: list[RequestGenerationRef] = []

        with self._lock:
            for idx, ref in enumerate(result.row_generations):
                s = self._slots[ref.slot_id]
                is_matching_live = (
                    s.status == SlotState.ACTIVE
                    and not s.canceled
                    and s.request_id == ref.request_id
                    and s.slot_incarnation == ref.slot_incarnation
                )
                if is_matching_live:
                    s.committed_pos = int(result.next_positions[idx])
                    s.committed_incarnation = s.slot_incarnation
                    tok = result.emitted_tokens[idx]
                    if tok is not None:
                        s.emitted_tokens.append(int(tok))
                    if s.mode == "prefill" and s.committed_pos >= len(s.known_prompt_tokens):
                        s.mode = "decode"
                    committed.append(ref)
                else:
                    self.stale_commits_dropped += 1
                    dropped.append(ref)

            if release_output:
                result.release()

        return StepCommitOutcome(
            step_id=result.step_id,
            committed_requests=tuple(committed),
            dropped_stale_requests=tuple(dropped),
        )

    def retire_step(
        self,
        future: StepFuture,
        *,
        wait: bool = True,
        timeout: float | None = None,
        release_output: bool = True,
    ) -> StepCommitOutcome:
        """Retire a completed `StepFuture`, commit valid generations, and clear in-flight ownership."""
        if wait:
            if not future.wait(timeout=timeout):
                raise StepNotReadyError(f"Timed out waiting for step {future.step_id} to complete.")
        elif not future.done:
            raise StepNotReadyError(f"Step {future.step_id} is still running.")

        with self._lock:
            if self._inflight_future is future:
                self._inflight_future = None
            self.steps_retired += 1

        if future.failed:
            exc = future.exception
            return StepCommitOutcome(
                step_id=future.step_id,
                committed_requests=(),
                dropped_stale_requests=future.plan.request_generations,
                failed=True,
                error=str(exc) if exc is not None else "unknown error",
            )

        res = future.result(block=False)
        return self.apply_step_result(res, release_output=release_output)


__all__ = [
    "BucketShapeKey",
    "DEFAULT_BATCH_BUCKETS",
    "DEFAULT_CHUNK_BUCKETS",
    "DEFAULT_DRAFT_FEED_BUCKETS",
    "DEFAULT_PAGE_BUCKETS",
    "DispatcherError",
    "PendingDraftCatchupError",
    "PrefixShareCandidate",
    "PrefixShareGrant",
    "RequestGenerationRef",
    "ResourceBusyError",
    "ResourceLease",
    "ResourceOwner",
    "SlotState",
    "StepCommitOutcome",
    "StepExecutionOutput",
    "StepFuture",
    "StepInFlightError",
    "StepMode",
    "StepNotReadyError",
    "StepOwnedDispatcher",
    "StepPlan",
    "StepResult",
    "XLAShapeBucketer",
]
