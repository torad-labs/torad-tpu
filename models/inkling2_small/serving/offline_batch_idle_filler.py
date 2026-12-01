"""Durable, prefix-grouped offline work admitted only by an idle snapshot."""

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import blake2b
import json
from math import isfinite
from operator import index
import os
from pathlib import Path
import sqlite3
from threading import Lock
import time
from typing import Any
from uuid import uuid4


_CHAT_ENDPOINT = "/v1/chat/completions"
_BATCH_STATUSES = ("validating", "in_progress", "completed", "cancelled", "failed")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    batch_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    total_requests INTEGER NOT NULL,
    completed_requests INTEGER NOT NULL DEFAULT 0,
    failed_requests INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    completed_at REAL
);
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES jobs(batch_id),
    custom_id TEXT NOT NULL,
    body TEXT NOT NULL,
    prefix_group_key TEXT NOT NULL,
    estimated_prompt_tokens INTEGER NOT NULL,
    state TEXT NOT NULL,
    response_body TEXT,
    error TEXT,
    UNIQUE (batch_id, custom_id)
);
CREATE INDEX IF NOT EXISTS runnable_by_prefix ON items(prefix_group_key, id)
    WHERE state = 'queued';
CREATE INDEX IF NOT EXISTS items_by_job ON items(batch_id, id);
"""
_SELECT_QUEUED = """
SELECT id, batch_id, custom_id, body, prefix_group_key, estimated_prompt_tokens
FROM items WHERE state = 'queued'
"""


@dataclass(frozen=True)
class BatchItemSpec:
    custom_id: str
    body: dict[str, Any]
    prefix_group_key: str
    estimated_prompt_tokens: int


@dataclass(frozen=True)
class BatchJobSummaryV3:
    batch_id: str
    status: str
    total_requests: int
    completed_requests: int
    failed_requests: int
    created_at: float
    completed_at: float | None


def _json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_batch_prefix_group_key(body: Mapping[str, Any]) -> str:
    """Group requests by model, tools, and leading system/developer messages.

    Message and tool order are significant; JSON object key order and
    request-specific suffixes are not.
    """
    messages = body.get("messages") or ()
    leading = []
    if isinstance(messages, (list, tuple)):
        for msg in messages:
            if not isinstance(msg, Mapping) or msg.get("role") not in ("system", "developer"):
                break
            leading.append(dict(msg))
    prefix = _json((body.get("model"), leading, body.get("tools") or []))
    return blake2b(prefix.encode("utf-8"), digest_size=8).hexdigest()


def _parse_batch(text: str) -> list[tuple[str, str, str, int]]:
    items = []
    seen: set[str] = set()
    for line_number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
            custom_id = row.get("custom_id")
            if not isinstance(custom_id, str) or not custom_id.strip():
                raise ValueError("custom_id must be a non-empty string")
            if custom_id in seen:
                raise ValueError(f"duplicate custom_id {custom_id!r}")
            if row.get("method") != "POST" or row.get("url") != _CHAT_ENDPOINT:
                raise ValueError(f"expected POST {_CHAT_ENDPOINT}")
            body = row.get("body")
            if not isinstance(body, dict):
                raise ValueError("body must be an object")
            prefix = compute_batch_prefix_group_key(body)
            prompt_bytes = _json((body.get("messages") or [], body.get("tools") or [])).encode("utf-8")
            # A bounded-cost, tokenizer-free estimate, not billing usage.
            tokens = (len(prompt_bytes) + 3) // 4
            items.append((custom_id, _json(body), prefix, tokens))
            seen.add(custom_id)
        except ValueError as exc:
            raise ValueError(f"batch line {line_number}: {exc}") from exc
    if not items:
        raise ValueError("batch must contain at least one item")
    return items


class OfflineBatchIdleSpoolerV3:
    """One scheduler-owned spool per directory; one database transaction per change.

    Recovery requeues unfinished leases, so dispatch is at-least-once across
    restarts. Recorded outcomes are final. The warm-prefix hint is process
    local: recovery does not assume HBM retained its contents.
    """

    def __init__(
        self,
        *,
        spool_dir: Path | str | None = None,
        max_idle_fill_slots: int = 4,
        min_free_hbm_ratio: float = 0.35,
        interactive_quiet_grace_s: float = 0.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._slot_limit = index(max_idle_fill_slots)
        if self._slot_limit < 0:
            raise ValueError("max_idle_fill_slots must be non-negative")
        if not isfinite(min_free_hbm_ratio) or not 0 <= min_free_hbm_ratio <= 1:
            raise ValueError("min_free_hbm_ratio must be in [0, 1]")
        if not isfinite(interactive_quiet_grace_s) or interactive_quiet_grace_s < 0:
            raise ValueError("interactive_quiet_grace_s must be finite and non-negative")
        self._min_hbm = min_free_hbm_ratio
        self._quiet_grace = interactive_quiet_grace_s
        self._clock = clock
        self._lock = Lock()
        self._warm_group: str | None = None
        self._closed: bool = False
        self._closed_stats: dict[str, Any] | None = None

        database = ":memory:"
        if spool_dir is not None:
            directory = Path(spool_dir)
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            database = str(directory / "offline-batches.sqlite3")
            fd = os.open(database, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            os.close(fd)

        self._db = sqlite3.connect(database, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA foreign_keys = ON")
            if spool_dir is not None:
                self._db.execute("PRAGMA journal_mode = WAL")
                self._db.execute("PRAGMA synchronous = FULL")
            self._db.executescript(_SCHEMA)
            with self._db:
                self._db.execute("UPDATE items SET state = 'queued' WHERE state = 'dispatched'")
        except BaseException:
            self._db.close()
            raise

    @contextmanager
    def _write(self):
        # Callers hold the process lock until both the database and any
        # in-memory scheduling hint have been updated.
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            yield

    def _job(self, batch_id: str) -> BatchJobSummaryV3:
        row = self._db.execute("SELECT * FROM jobs WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is None:
            raise KeyError(batch_id)
        return BatchJobSummaryV3(**dict(row))

    def submit_jsonl_batch(self, jsonl_text: str, *, batch_id: str | None = None) -> BatchJobSummaryV3:
        """Validate the entire JSONL batch before publishing any runnable item."""
        items = _parse_batch(jsonl_text)
        if batch_id is None:
            batch_id = f"batch_{uuid4().hex}"
        elif not isinstance(batch_id, str) or not batch_id.strip():
            raise ValueError("batch_id must be a non-empty string")
        with self._lock, self._write():
            if self._db.execute("SELECT 1 FROM jobs WHERE batch_id = ?", (batch_id,)).fetchone():
                raise ValueError(f"batch {batch_id!r} already exists")
            created_at = self._clock()
            self._db.execute(
                "INSERT INTO jobs (batch_id, status, total_requests, created_at) VALUES (?, 'in_progress', ?, ?)",
                (batch_id, len(items), created_at),
            )
            self._db.executemany(
                """INSERT INTO items (batch_id, custom_id, body, prefix_group_key, estimated_prompt_tokens, state)
                   VALUES (?, ?, ?, ?, ?, 'queued')""",
                ((batch_id, *item) for item in items),
            )
            return BatchJobSummaryV3(batch_id, "in_progress", len(items), 0, 0, created_at, None)

    def pop_dispatchable_items(
        self,
        *,
        active_interactive_count: int,
        pending_interactive_count: int,
        last_interactive_completed_age_s: float,
        free_slots: int,
        free_hbm_ratio: float,
        memory_state: str = "normal",
    ) -> tuple[tuple[str, BatchItemSpec], ...]:
        """Lease background work only when the scheduler reports idle headroom.

        The scheduler supplies fresh slot counts including already leased work;
        this method does not reserve TPU resources or preempt running jobs.
        """
        if (
            active_interactive_count != 0
            or pending_interactive_count != 0
            or memory_state != "normal"
            or not (last_interactive_completed_age_s >= self._quiet_grace)
            or not (free_hbm_ratio >= self._min_hbm)
        ):
            return ()
        limit = min(index(free_slots), self._slot_limit)
        if limit <= 0:
            return ()

        with self._lock:
            warm = self._warm_group
            with self._write():
                rows = []
                if warm is not None:
                    rows = self._db.execute(
                        _SELECT_QUEUED + " AND prefix_group_key = ? ORDER BY id LIMIT ?", (warm, limit)
                    ).fetchall()
                if len(rows) < limit:
                    clause = "" if warm is None else " AND prefix_group_key != ?"
                    params = (limit - len(rows),) if warm is None else (warm, limit - len(rows))
                    rows.extend(self._db.execute(
                        _SELECT_QUEUED + clause + " ORDER BY prefix_group_key, id LIMIT ?", params
                    ).fetchall())

                dispatched = tuple(
                    (row["batch_id"], BatchItemSpec(
                        row["custom_id"], json.loads(row["body"]),
                        row["prefix_group_key"], row["estimated_prompt_tokens"],
                    ))
                    for row in rows
                )
                self._db.executemany(
                    "UPDATE items SET state = 'dispatched' WHERE id = ?",
                    ((row["id"],) for row in rows),
                )
            if dispatched:
                self._warm_group = dispatched[-1][1].prefix_group_key
            return dispatched

    def record_item_result(
        self,
        batch_id: str,
        custom_id: str,
        *,
        response_body: Mapping[str, Any] | None = None,
        error: str | None = None,
    ) -> BatchJobSummaryV3:
        """Record one final outcome; duplicate results do not change the first."""
        if (response_body is None) == (error is None):
            raise ValueError("provide exactly one of response_body or error")
        if response_body is not None and not isinstance(response_body, Mapping):
            raise TypeError("response_body must be a mapping")
        if error is not None and (not isinstance(error, str) or not error.strip()):
            raise ValueError("error must be a non-empty string")
        response = None if response_body is None else _json(dict(response_body))

        with self._lock, self._write():
            job = self._job(batch_id)
            row = self._db.execute(
                "SELECT state FROM items WHERE batch_id = ? AND custom_id = ?", (batch_id, custom_id)
            ).fetchone()
            if row is None:
                raise KeyError((batch_id, custom_id))
            if job.status != "in_progress" or row["state"] not in ("queued", "dispatched"):
                return job

            state = "failed" if error is not None else "completed"
            self._db.execute(
                "UPDATE items SET state = ?, response_body = ?, error = ? WHERE batch_id = ? AND custom_id = ?",
                (state, response, error, batch_id, custom_id),
            )
            completed = job.completed_requests + int(error is None)
            failed = job.failed_requests + int(error is not None)
            status, finished_at = "in_progress", None
            if completed + failed == job.total_requests:
                status = "completed" if completed else "failed"
                finished_at = max(job.created_at, self._clock())
            self._db.execute(
                """UPDATE jobs SET status = ?, completed_requests = ?, failed_requests = ?, completed_at = ?
                   WHERE batch_id = ?""",
                (status, completed, failed, finished_at, batch_id),
            )
            return BatchJobSummaryV3(
                batch_id, status, job.total_requests, completed, failed, job.created_at, finished_at
            )

    def cancel_batch(self, batch_id: str) -> BatchJobSummaryV3:
        """Stop further dispatch and preserve previously recorded outcomes."""
        with self._lock, self._write():
            job = self._job(batch_id)
            if job.status != "in_progress":
                return job
            finished_at = max(job.created_at, self._clock())
            self._db.execute(
                "UPDATE items SET state = 'cancelled' WHERE batch_id = ? AND state IN ('queued', 'dispatched')",
                (batch_id,),
            )
            self._db.execute(
                "UPDATE jobs SET status = 'cancelled', completed_at = ? WHERE batch_id = ?",
                (finished_at, batch_id),
            )
            return BatchJobSummaryV3(
                batch_id, "cancelled", job.total_requests, job.completed_requests, job.failed_requests,
                job.created_at, finished_at,
            )

    def export_results_jsonl(self, batch_id: str) -> str:
        """Export recorded results in submission order, including partial batches."""
        with self._lock:
            self._job(batch_id)
            rows = self._db.execute(
                """SELECT custom_id, response_body, error FROM items
                   WHERE batch_id = ? AND state IN ('completed', 'failed') ORDER BY id""",
                (batch_id,),
            ).fetchall()
        lines = []
        for row in rows:
            error = row["error"]
            lines.append(_json({
                "custom_id": row["custom_id"],
                "response": {"status_code": 200, "body": json.loads(row["response_body"])}
                if error is None else None,
                "error": {"code": "batch_item_failed", "message": error} if error is not None else None,
            }))
        return "".join(line + "\n" for line in lines)

    def _stats_locked(self) -> dict[str, Any]:
        batches = dict.fromkeys(_BATCH_STATUSES, 0)
        batches.update(dict(self._db.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status")))
        items = dict(self._db.execute("SELECT state, COUNT(*) FROM items GROUP BY state"))
        return {
            "total_batches": sum(batches.values()),
            "batches_by_status": batches,
            "queued_items": items.get("queued", 0),
            "in_flight_items": items.get("dispatched", 0),
            "completed_items": items.get("completed", 0),
            "failed_items": items.get("failed", 0),
            "cancelled_items": items.get("cancelled", 0),
            "last_dispatched_prefix_group": self._warm_group,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                if self._closed_stats is not None:
                    return dict(self._closed_stats)
                return {
                    "total_batches": 0,
                    "batches_by_status": dict.fromkeys(_BATCH_STATUSES, 0),
                    "queued_items": 0,
                    "in_flight_items": 0,
                    "completed_items": 0,
                    "failed_items": 0,
                    "cancelled_items": 0,
                    "last_dispatched_prefix_group": self._warm_group,
                }
            return self._stats_locked()

    def close(self) -> None:
        """Close the connection; a new owner will recover any unfinished leases."""
        with self._lock:
            if self._closed:
                return
            try:
                self._closed_stats = self._stats_locked()
            except sqlite3.Error:
                self._closed_stats = None
            self._closed = True
            self._db.close()
