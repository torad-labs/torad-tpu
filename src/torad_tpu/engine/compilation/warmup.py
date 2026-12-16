# cython: annotation_typing=False
"""Prepare warmup waves from abstract sharded arguments; live buffers stay with the executor."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from torad_tpu.config.context import BLOCKSPEC_PAGE_SIZE
from torad_tpu.engine.compilation.coordinator import Program
from torad_tpu.engine.compilation.shapes import DecodeShape, PrefillShape, WarmupTier
from torad_tpu.models.inkling2_small.config import HIDDEN_SIZE
from torad_tpu.models.inkling2_small.metadata import PLAIN_META_HDR, dspark_meta_layout

Executable = Program | Future[Program]
Request = tuple[Executable, bool]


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

    def record(self, request: Request) -> Executable:
        program, owned = request
        if owned:
            self.compiled += 1
        else:
            self.skipped_cached += 1
        return program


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
        program = result.record(self.prefill(key, args, executor))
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
        program = result.record(self.commit(b, q, args, executor))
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
        ))
        result.decode.append(DecodeRun(b, plain, width, verify_q, program))
        return program

    def compile(
        self, plan: WarmupTier, page_buckets: Sequence[int], *, workers: int,
        on_wave_done: Callable[[], None] | None = None, warm_helpers: Callable[[bool], None] | None = None,
    ) -> WarmupResult:
        """Background waves publish only complete prefill/commit pairs, with full-vocab decode first."""
        result = WarmupResult()
        decodes = [s for s in plan.decode if not s.plain or (self.has_draft and self.fused_decode)]
        wave: list[Executable] = []
        started = time.perf_counter()

        def finish_wave() -> None:
            for program in wave:
                if isinstance(program, Future):
                    program.result()
            wave.clear()

        def make_room(size: int) -> None:
            if on_wave_done is not None and len(wave) + size > max(4, workers):
                finish_wave()
                on_wave_done()

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="xla-warmup") as executor:
            if on_wave_done is not None:
                for shape in decodes:
                    if shape.stochastic_mode == "full_vocab":
                        make_room(1)
                        wave.append(self._submit_decode(shape, page_buckets[0], executor, result))
            for pages in page_buckets:
                for pf in plan.prefill:
                    pair = (pf.batch_size, pf.q_len)
                    commit = self.has_draft and self.commit is not None and pair not in result.commits
                    make_room(2 if commit else 1)
                    wave.append(self._submit_prefill(pf, pages, executor, result))
                    if commit:
                        wave.append(self._submit_commit(*pair, executor, result))
            for shape in decodes:
                if on_wave_done is None or shape.stochastic_mode != "full_vocab":
                    make_room(1)
                    wave.append(self._submit_decode(shape, page_buckets[0], executor, result))
            if warm_helpers is not None:
                warm_helpers(self.has_draft)
            finish_wave()
        result.compile_ms = (time.perf_counter() - started) * 1000.0
        return result
