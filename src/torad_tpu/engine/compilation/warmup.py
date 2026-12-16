# cython: annotation_typing=False
"""Prepare warmup waves from abstract sharded arguments; live buffers stay with the executor."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.engine.compilation.coordinator import CompileFuture, Program
from torad_tpu.engine.compilation.shapes import DecodeShape, PrefillShape, WarmupTier
from torad_tpu.models.inkling2_small.config import HIDDEN_SIZE
from torad_tpu.models.inkling2_small.metadata import PLAIN_META_HDR, dspark_meta_layout

Executable = Program | Future[Program]
Request = tuple[Executable, bool]
Submit = Callable[[ThreadPoolExecutor], Executable]

logger = logging.getLogger(__name__)

_CACHE_EVENTS = {
    "/jax/compilation_cache/cache_hits": "cache_hits",
    "/jax/compilation_cache/cache_misses": "cache_misses",
    "/jax/compilation_cache/compile_requests_use_cache": "compile_requests_use_cache",
    "/jax/core/compile/backend_compile_duration": "backend_compile_s",
    "/jax/compilation_cache/cache_retrieval_time_sec": "cache_retrieval_s",
}


@contextmanager
def _cache_diagnostics() -> Iterator[tuple[dict[str, float], Callable[[], None]]]:
    """JAX listeners are process-wide. Count only threads that called the returned scope hook."""
    counts: dict[str, float] = {
        "cache_hits": 0, "cache_misses": 0, "compile_requests_use_cache": 0,
        "backend_compile_s": 0.0, "cache_retrieval_s": 0.0, "new_compilations": 0,
    }
    scope = threading.local()
    lock = threading.Lock()

    def enter_scope() -> None:
        scope.active = True

    def observe(event: str, value: float = 1, **_metadata: Any) -> None:
        key = _CACHE_EVENTS.get(event)
        if key and getattr(scope, "active", False):
            with lock:
                counts[key] += value
                if key == "backend_compile_s":
                    counts["new_compilations"] += 1

    enter_scope()
    removers: list[Callable[[Callable[..., None]], None]] = []
    try:
        for register, unregister in (
            ("register_event_listener", "unregister_event_listener"),
            ("register_event_duration_secs_listener", "unregister_event_duration_listener"),
        ):
            # Diagnostics are optional; a JAX build without the listener API still warms.
            try:
                remove = getattr(jax.monitoring, unregister)
                getattr(jax.monitoring, register)(observe)
                removers.append(remove)
            except Exception:
                logger.debug("JAX %s unavailable", register, exc_info=True)
        yield counts, enter_scope
    finally:
        scope.active = False
        for remove in removers:
            try:
                remove(observe)
            except Exception:
                logger.debug("Could not remove a JAX warmup listener", exc_info=True)


def worker_count(requested: int | None, *, is_tpu: bool) -> int:
    if requested is None:
        default = min(8, max(2, (os.cpu_count() or 4) // 8)) if is_tpu else 1
        requested = int(os.environ.get("TORAD_TPU_WARMUP_WORKERS", default))
    if requested < 1:
        raise ValueError("warmup compile workers must be at least 1")
    return requested


@dataclass(frozen=True, slots=True)
class DecodeRun:
    batch: int
    plain: bool
    width: int
    verify_q: int
    program: Executable

    def metadata(self, min_survival: float) -> np.ndarray:
        meta = np.zeros((self.batch, self.width), dtype=np.int32)
        if self.plain:
            meta[:, 4] = 1
            base = 7
        else:
            base = dspark_meta_layout(self.verify_q)[0]
            meta[0, base + 3] = np.float32(min_survival).view(np.int32)
        meta[:, base] = np.float32(1.0).view(np.int32)
        meta[:, base + 1] = np.float32(0.95).view(np.int32)
        return meta


@dataclass(frozen=True, slots=True)
class PrefillRun:
    shape: PrefillShape
    pages: int
    program: Executable

    def metadata(self) -> tuple[Any, ...]:
        b, q = self.shape.batch_size, self.shape.q_len
        positions = np.broadcast_to(np.arange(q, dtype=np.int32), (b, q))
        vision = (jnp.zeros((b, q, HIDDEN_SIZE), dtype=jnp.bfloat16),) if self.shape.has_vision else ()
        return (
            np.zeros((b, q), dtype=np.int32), positions, np.zeros(b, dtype=np.int32),
            np.zeros(b, dtype=np.bool_), np.zeros((b, self.pages), dtype=np.int32),
            np.full(b, q if b == 1 else 1, dtype=np.int32),
            np.zeros((b, q), dtype=np.int32), positions % BLOCKSPEC_PAGE_SIZE,
            np.zeros((b, q), dtype=np.bool_), np.ones(b, dtype=np.int32), *vision,
        )


@dataclass(slots=True)
class WarmupResult:
    prefill: list[PrefillRun] = field(default_factory=list)
    decode: list[DecodeRun] = field(default_factory=list)
    commits: dict[tuple[int, int], Executable] = field(default_factory=dict)
    compiled: int = 0
    skipped_cached: int = 0
    compile_ms: float = 0.0
    requests: list[tuple[dict[str, Any], Executable, bool]] = field(default_factory=list)
    cache_diagnostics: dict[str, float] = field(default_factory=dict)
    stopped_early: bool = False

    def record(self, request: Request, shape: dict[str, Any]) -> Executable:
        program, owned = request
        if owned:
            self.compiled += 1
        else:
            self.skipped_cached += 1
        self.requests.append((shape, program, owned))
        return program

    def shape_reports(self) -> list[dict[str, Any]]:
        """Per program: its own compile time, or an in-memory hit that compiled nothing."""
        return [
            {
                "shape": shape,
                "compile_ms": program.compile_ms if isinstance(program, CompileFuture) else 0.0,
                "in_memory_hit": not owned and not isinstance(program, Future),
            }
            for shape, program, owned in self.requests
        ]


@dataclass(frozen=True, slots=True)
class WarmupCompiler:
    """Only compile callbacks may interact with executable caches. No access to sessions or live KV."""

    state: tuple[Any, Any, Any, Any, Any]
    sharding: jax.sharding.Sharding
    prefill: Callable[..., Request]
    decode: Callable[..., Request]
    commit: Callable[..., Request] | None
    verify_width: Callable[[int], int]
    fused_decode: bool

    @property
    def has_draft(self) -> bool:
        return self.state[3] is not None and self.state[4] is not None

    def _spec(self, dtype: Any, *shape: int) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, dtype, sharding=self.sharding)

    def _submit_prefill(
        self, shape: PrefillShape, pages: int, executor: ThreadPoolExecutor, result: WarmupResult,
    ) -> Executable:
        weights, gkv, slots, _, _ = self.state
        b, q = shape.batch_size, shape.q_len
        spec = self._spec
        tokens, rows = spec(np.int32, b, q), spec(np.int32, b)
        vision = (spec(jnp.bfloat16, b, q, HIDDEN_SIZE),) if shape.has_vision else ()
        args = (
            *weights, gkv, slots, tokens, tokens, rows, spec(np.bool_, b),
            spec(np.int32, b, pages), rows, tokens, tokens, spec(np.bool_, b, q), rows, *vision,
        )
        key = (q > 1, b, q, pages, shape.logits_mode, True) + (("vision",) if shape.has_vision else ())
        program = result.record(self.prefill(key, args, executor), {
            "program_kind": "prefill", "batch_bucket": b, "q_len": q, "page_bucket": pages,
            "has_vision": shape.has_vision, "logits_mode": shape.logits_mode,
        })
        result.prefill.append(PrefillRun(shape, pages, program))
        return program

    def _submit_commit(
        self, b: int, q: int, executor: ThreadPoolExecutor, result: WarmupResult,
    ) -> Executable:
        assert self.commit is not None
        spec = self._spec
        tokens = spec(np.int32, b, q)
        flag = spec(np.bool_)
        args = (
            self.state[3], self.state[4], spec(jnp.bfloat16, b, q, 8, HIDDEN_SIZE),
            tokens, spec(np.int32, b), spec(np.bool_, b, q), tokens, tokens,
            flag, flag,
        )
        program = result.record(
            self.commit(b, q, args, executor), {"program_kind": "prefill_commit", "batch_bucket": b, "q_len": q},
        )
        result.commits[b, q] = program
        return program

    def _submit_decode(
        self, shape: DecodeShape, pages: int, executor: ThreadPoolExecutor, result: WarmupResult,
    ) -> Executable:
        weights, gkv, slots, dw, dkv = self.state
        b = shape.batch_size
        plain = shape.plain or not (self.has_draft and self.fused_decode)
        verify_q = 1 if plain else self.verify_width(b)
        width = (PLAIN_META_HDR if plain else dspark_meta_layout(verify_q)[1]) + pages
        draft_state = (dw, dkv) if self.has_draft else ()
        anchor = () if plain else (self._spec(np.bool_),)
        args = (*weights, gkv, slots, *draft_state, self._spec(np.int32, b, width), *anchor)
        program = result.record(self.decode(
            plain=plain, batch=b, pages=pages, mode=shape.stochastic_mode,
            has_dspark=self.has_draft, args=args, executor=executor,
        ), {
            "program_kind": "plain_decode" if plain else "dspark_decode", "batch_bucket": b,
            "q_len": verify_q, "page_bucket": pages, "stochastic_mode": shape.stochastic_mode, "plain": plain,
        })
        result.decode.append(DecodeRun(b, plain, width, verify_q, program))
        return program

    def compile(
        self, plan: WarmupTier, page_buckets: Sequence[int], *, workers: int,
        on_wave_done: Callable[[], bool | None] | None = None, warm_helpers: Callable[[bool], None] | None = None,
        wave: Callable[[], AbstractContextManager[None]] | None = None,
    ) -> WarmupResult:
        """Compile in waves of whole prefill/commit pairs, with full-vocab decode first.

        With `on_wave_done`, each wave (and the slot/page helpers after them) runs inside `wave`,
        which a cache snapshot waits behind, and is announced once all its programs exist.
        """
        result = WarmupResult()
        decodes = [s for s in plan.decode if not s.plain or (self.has_draft and self.fused_decode)]
        staged = on_wave_done is not None

        def decode(shape: DecodeShape) -> tuple[Submit, ...]:
            return (partial(self._submit_decode, shape, page_buckets[0], result=result),)

        groups: list[tuple[Submit, ...]] = []
        if staged:
            groups += [decode(s) for s in decodes if s.stochastic_mode == "full_vocab"]
        commits: set[tuple[int, int]] = set()
        for pages in page_buckets:
            for pf in plan.prefill:
                b, q = pf.batch_size, pf.q_len
                pair: list[Submit] = [partial(self._submit_prefill, pf, pages, result=result)]
                if self.has_draft and self.commit is not None and (b, q) not in commits:
                    commits.add((b, q))
                    pair.append(partial(self._submit_commit, b, q, result=result))
                groups.append(tuple(pair))
        groups += [decode(s) for s in decodes if not staged or s.stochastic_mode != "full_vocab"]

        capacity = max(4, workers)
        waves: list[list[Submit]] = []
        for group in groups:
            if not waves or (staged and len(waves[-1]) + len(group) > capacity):
                waves.append([])
            waves[-1].extend(group)

        def admit() -> AbstractContextManager[None]:
            return wave() if staged and wave is not None else nullcontext()

        started = time.perf_counter()
        with (
            _cache_diagnostics() as (diagnostics, enter_scope),
            ThreadPoolExecutor(max_workers=workers, thread_name_prefix="xla-warmup", initializer=enter_scope) as executor,
        ):
            for submits in waves:
                with admit():
                    programs = [submit(executor) for submit in submits]
                    if warm_helpers is not None and not staged:
                        warm_helpers(self.has_draft)  # Overlap with the single unstaged wave.
                    for program in programs:
                        if isinstance(program, Future):
                            program.result()
                if on_wave_done is not None and on_wave_done():
                    # Shutdown was requested: XLA cannot be interrupted, so finish this wave and admit no more.
                    result.stopped_early = True
                    break
            if warm_helpers is not None and (staged or not waves) and not result.stopped_early:
                with admit():
                    warm_helpers(self.has_draft)
                if on_wave_done is not None:
                    on_wave_done()
        result.compile_ms = (time.perf_counter() - started) * 1000.0
        if not diagnostics["cache_misses"]:
            diagnostics["cache_misses"] = max(
                0, diagnostics["compile_requests_use_cache"] - diagnostics["cache_hits"],
            )
        # JAX times compile_or_get_cached, including successful persistent lookups.
        # Never count those as new backend compilations.
        attempts = diagnostics["new_compilations"] or result.compiled
        diagnostics["new_compilations"] = max(diagnostics["cache_misses"], attempts - diagnostics["cache_hits"])
        result.cache_diagnostics = diagnostics
        return result
