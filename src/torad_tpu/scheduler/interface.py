"""The API submits work and observes counters, never the scheduler's live collections."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import threading
from typing import Any, Callable, Protocol

from torad_tpu.engine.interface import Engine


@dataclass(frozen=True, slots=True)
class SchedulerStatus:
    alive: bool
    active: int = 0
    prefilling: int = 0
    pending: int = 0
    incoming: int = 0
    paused: int = 0
    in_flight: bool = False
    detokenizer_alive: bool | None = None
    stopping: bool = False
    compiling: bool = False

    @property
    def work(self) -> int:
        return self.active + self.prefilling + self.pending + self.incoming + self.paused + self.in_flight

    @property
    def busy(self) -> bool:
        return self.work > 0


class OutputQueue(Protocol):
    async def aget(self) -> dict[str, Any] | None: ...
    def get_nowait(self) -> dict[str, Any] | None: ...
    def empty(self) -> bool: ...
    def qsize(self) -> int: ...


class Scheduler(Protocol):
    @property
    def engine(self) -> Engine: ...
    @property
    def use_dspark(self) -> bool: ...
    @property
    def supports_request_seed(self) -> bool: ...
    def status(self) -> SchedulerStatus: ...
    def pop_request_accounting(self, req_id: str) -> dict[str, Any] | None: ...
    def stop(self, timeout: float | None = 2.0) -> None: ...
    def enqueue_auto_pin(self, token_ids: list[int], *, name: str = "auto-system") -> None: ...

    def submit(
        self, prompt_tokens: list[int], *, max_tokens: int, temperature: float, top_p: float,
        stop_strings: tuple[str, ...] = (), loop: asyncio.AbstractEventLoop | None = None,
        cancelled: threading.Event | None = None, tenant_id: str = "default",
        prefill_viability_check: Callable[[int], str | None] | None = None,
        background: bool = False, ignore_eos: bool = False,
        vision_spans: tuple[tuple[int, int, Any], ...] = (),
        precomputed_page_hashes: tuple[bytes, ...] | None = None,
        deadline_at: float | None = None, deadline_monotonic: float | None = None,
    ) -> tuple[str, OutputQueue]: ...
