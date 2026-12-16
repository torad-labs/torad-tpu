# cython: annotation_typing=False
"""Durable, prefix-grouped offline work admitted only by an idle snapshot."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
import fcntl
from hashlib import blake2b
import json
from math import isfinite
from operator import index
import os
from pathlib import Path
import sqlite3
from threading import RLock
import time
from typing import Any
from uuid import uuid4


_CHAT_ENDPOINT = "/v1/chat/completions"
_MESSAGE_BATCH_MARKER = "_torad_message_batch_created_at"
_BATCH_STATUSES = ("validating", "in_progress", "completed", "cancelled", "failed", "expired")
_TERMINAL_STATUSES = ("completed", "cancelled", "failed", "expired")
_MAX_BATCH_ITEMS_DEFAULT = 10_000
_MAX_JSONL_BYTES_DEFAULT = 64 * 1024 * 1024
_MAX_RETAINED_BATCHES_DEFAULT = 4096
_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    batch_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    total_requests INTEGER NOT NULL,
    completed_requests INTEGER NOT NULL DEFAULT 0,
    failed_requests INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    completed_at REAL,
    expires_at REAL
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
    dispatch_generation INTEGER NOT NULL DEFAULT 0,
    UNIQUE (batch_id, custom_id)
);
CREATE TABLE IF NOT EXISTS retired_batch_ids (
    batch_id TEXT PRIMARY KEY,
    retired_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS spool_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runnable_by_prefix ON items(prefix_group_key, id)
    WHERE state = 'queued';
CREATE INDEX IF NOT EXISTS items_by_job ON items(batch_id, id);
"""
_SELECT_JOB_COLS = (
    "batch_id, status, total_requests, completed_requests, failed_requests, created_at, completed_at, expires_at"
)
_SELECT_QUEUED = """
WITH prefix_heads AS (
    SELECT items.prefix_group_key, MIN(items.id) AS group_min_id
    FROM items
    WHERE items.state = 'queued'
      AND EXISTS (SELECT 1 FROM jobs WHERE jobs.batch_id = items.batch_id AND jobs.status = 'in_progress')
    GROUP BY items.prefix_group_key
)
SELECT i.id, i.batch_id, i.custom_id, i.body, i.prefix_group_key, i.estimated_prompt_tokens
FROM prefix_heads AS p
JOIN items AS i ON p.prefix_group_key = i.prefix_group_key
WHERE i.state = 'queued'
  AND EXISTS (SELECT 1 FROM jobs WHERE jobs.batch_id = i.batch_id AND jobs.status = 'in_progress')
ORDER BY p.group_min_id ASC, i.prefix_group_key ASC, i.id ASC
LIMIT ?
"""


@dataclass(frozen=True)
class BatchItemSpec:
    custom_id: str
    body: dict[str, Any]
    prefix_group_key: str
    estimated_prompt_tokens: int
    dispatch_generation: int = field(default=0, compare=False)


@dataclass(frozen=True)
class BatchJobSummaryV3:
    batch_id: str
    status: str
    total_requests: int
    completed_requests: int
    failed_requests: int
    created_at: float
    completed_at: float | None
    expires_at: float | None = None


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


def _parse_batch(
    text: str,
    *,
    max_items: int = _MAX_BATCH_ITEMS_DEFAULT,
    max_bytes: int = _MAX_JSONL_BYTES_DEFAULT,
) -> list[tuple[str, str, str, int]]:
    if not isinstance(text, str):
        raise ValueError("batch payload must be a JSONL string")
    if len(text.encode("utf-8")) > max_bytes:
        raise ValueError(f"batch payload exceeds {max_bytes} bytes")
    items: list[tuple[str, str, str, int]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        if len(items) >= max_items:
            raise ValueError(f"batch line {line_number}: batch exceeds {max_items} items")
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
        max_batch_items: int = _MAX_BATCH_ITEMS_DEFAULT,
        max_jsonl_bytes: int = _MAX_JSONL_BYTES_DEFAULT,
        max_retained_batches: int = _MAX_RETAINED_BATCHES_DEFAULT,
        batch_ttl_s: float | None = None,
        clock: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
    ) -> None:
        self._slot_limit = index(max_idle_fill_slots)
        if self._slot_limit < 0:
            raise ValueError("max_idle_fill_slots must be non-negative")
        if not isfinite(min_free_hbm_ratio) or not 0 <= min_free_hbm_ratio <= 1:
            raise ValueError("min_free_hbm_ratio must be in [0, 1]")
        if not isfinite(interactive_quiet_grace_s) or interactive_quiet_grace_s < 0:
            raise ValueError("interactive_quiet_grace_s must be finite and non-negative")
        self._max_batch_items = index(max_batch_items)
        self._max_jsonl_bytes = index(max_jsonl_bytes)
        self._max_retained_batches = index(max_retained_batches)
        if min(self._max_batch_items, self._max_jsonl_bytes, self._max_retained_batches) <= 0:
            raise ValueError("batch and retention bounds must be positive")
        self._batch_ttl_s: float | None = None if batch_ttl_s is None else float(batch_ttl_s)
        if self._batch_ttl_s is not None and (not isfinite(self._batch_ttl_s) or self._batch_ttl_s <= 0):
            raise ValueError("batch_ttl_s must be finite and positive")
        self._min_hbm = min_free_hbm_ratio
        self._quiet_grace = interactive_quiet_grace_s
        self._clock = time.monotonic if clock is None else clock
        # Durable SQLite timestamps use epoch wall clock (time.time) by default,
        # never monotonic process uptime across restarts; custom test clocks
        # passed via clock= continue to drive deterministic tests.
        if wall_clock is not None:
            self._wall_clock = wall_clock
        elif clock is None or clock is time.monotonic:
            self._wall_clock = time.time
        else:
            self._wall_clock = clock
        self._lock = RLock()
        self._warm_group: str | None = None
        self._closed: bool = False
        self._closed_stats: dict[str, Any] | None = None

        database = ":memory:"
        self._lock_fd: int | None = None
        try:
            if spool_dir is not None:
                directory = Path(spool_dir)
                directory.mkdir(parents=True, exist_ok=True, mode=0o700)
                self._lock_fd = os.open(directory / ".spool.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                try:
                    fcntl.flock(self._lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError("Offline batch spool is already open") from exc
                database = str(directory / "offline-batches.sqlite3")
                fd = os.open(database, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                os.close(fd)

            self._db = sqlite3.connect(
                database,
                check_same_thread=False,
                timeout=30.0,
                isolation_level=None,
            )
            self._db.row_factory = sqlite3.Row
            try:
                self._db.execute("PRAGMA busy_timeout = 30000")
                self._db.execute("PRAGMA foreign_keys = ON")
                if spool_dir is not None:
                    self._db.execute("PRAGMA journal_mode = WAL")
                    self._db.execute("PRAGMA synchronous = FULL")
                self._db.executescript(_SCHEMA)
                with self._lock, self._write():
                    self._migrate_schema_locked()
                    self._db.execute("UPDATE items SET state = 'queued' WHERE state = 'dispatched'")
            except BaseException:
                self._closed = True
                self._db.close()
                raise
        except BaseException:
            if self._lock_fd is not None:
                os.close(self._lock_fd)
                self._lock_fd = None
            raise

    def _migrate_legacy_wall_times_locked(self) -> None:
        # Old Anthropic jobs persisted their Unix creation time in the first
        # item. Fold that stamp into the durable job without inventing a wall
        # timestamp for native legacy jobs that never recorded one.
        path = f"$.{_MESSAGE_BATCH_MARKER}"
        rows = self._db.execute(
            """SELECT j.batch_id, j.created_at, j.completed_at, i.id, json_extract(i.body, ?) AS stamp
               FROM jobs AS j JOIN items AS i
                 ON i.id = (SELECT MIN(id) FROM items WHERE batch_id = j.batch_id)
               WHERE json_type(i.body, ?) IN ('integer', 'real')""",
            (path, path),
        ).fetchall()
        for row in rows:
            created, completed, stamp = row["created_at"], row["completed_at"], row["stamp"]
            if not isfinite(stamp) or stamp < 0:
                continue
            ended = None if completed is None else stamp + max(0.0, completed - created)
            self._db.execute(
                "UPDATE jobs SET created_at = ?, completed_at = ? WHERE batch_id = ?",
                (stamp, ended, row["batch_id"]),
            )
            self._db.execute("UPDATE items SET body = json_set(body, ?, json('true')) WHERE id = ?", (path, row["id"]))

    def _migrate_schema_locked(self) -> None:
        job_cols = {row["name"] for row in self._db.execute("PRAGMA table_info(jobs)").fetchall()}
        migrated_legacy_clock = False
        if "expires_at" not in job_cols:
            self._db.execute("ALTER TABLE jobs ADD COLUMN expires_at REAL")
            migrated_legacy_clock = True
        item_cols = {row["name"] for row in self._db.execute("PRAGMA table_info(items)").fetchall()}
        if "dispatch_generation" not in item_cols:
            self._db.execute("ALTER TABLE items ADD COLUMN dispatch_generation INTEGER NOT NULL DEFAULT 0")
        meta = dict(self._db.execute("SELECT key, value FROM spool_meta").fetchall())
        has_jobs = self._db.execute("SELECT 1 FROM jobs LIMIT 1").fetchone() is not None
        if migrated_legacy_clock or ("clock_domain" not in meta and has_jobs):
            # Legacy pre-migration databases persisted process-monotonic created_at
            # values; rebase active rows into the current wall-clock domain so
            # enabling TTL or expire_stale_batches cannot immediately expire them.
            now = self._now()
            rebased_expiry = None if self._batch_ttl_s is None else now + self._batch_ttl_s
            self._db.execute(
                """UPDATE jobs
                   SET created_at = ?, expires_at = COALESCE(expires_at, ?)
                   WHERE status = 'in_progress'""",
                (now, rebased_expiry),
            )
        elif has_jobs and self._db.execute("PRAGMA user_version").fetchone()[0] == 0:
            self._migrate_legacy_wall_times_locked()
        if "clock_domain" not in meta:
            domain = "epoch" if self._wall_clock is time.time else "custom"
            self._db.execute(
                "INSERT OR REPLACE INTO spool_meta (key, value) VALUES ('clock_domain', ?)",
                (domain,),
            )
        if "next_dispatch_generation" not in meta:
            max_gen_row = self._db.execute("SELECT COALESCE(MAX(dispatch_generation), 0) FROM items").fetchone()
            next_gen = int(max_gen_row[0]) + 1 if max_gen_row is not None else 1
            self._db.execute(
                "INSERT OR REPLACE INTO spool_meta (key, value) VALUES ('next_dispatch_generation', ?)",
                (str(max(1, next_gen)),),
            )
        if self._db.execute("PRAGMA user_version").fetchone()[0] == 0:
            self._db.execute("PRAGMA user_version = 1")

    def _now(self) -> float:
        return float(self._wall_clock())

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("OfflineBatchIdleSpoolerV3 is closed")

    _ensure_open_locked = _ensure_open

    @contextmanager
    def _write(self):
        # Callers hold the process lock until both the database and any
        # in-memory scheduling hint have been updated.
        self._ensure_open()
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._db.execute("COMMIT")
        except BaseException:
            if self._db.in_transaction:
                try:
                    self._db.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            raise

    @staticmethod
    def _summary_from_row(row: sqlite3.Row) -> BatchJobSummaryV3:
        return BatchJobSummaryV3(
            row["batch_id"], row["status"], row["total_requests"],
            row["completed_requests"], row["failed_requests"],
            row["created_at"], row["completed_at"], row["expires_at"],
        )

    def _job(self, batch_id: str) -> BatchJobSummaryV3:
        self._ensure_open()
        row = self._db.execute(
            f"SELECT {_SELECT_JOB_COLS} FROM jobs WHERE batch_id = ?", (batch_id,)
        ).fetchone()
        if row is None:
            raise KeyError(batch_id)
        return self._summary_from_row(row)

    def get_batch_job(self, batch_id: str) -> BatchJobSummaryV3:
        with self._lock:
            return self._job(batch_id)

    def _expire_stale_locked(self, now: float, *, max_age_s: float | None = None) -> tuple[BatchJobSummaryV3, ...]:
        if max_age_s is not None:
            rows = self._db.execute(
                f"""SELECT {_SELECT_JOB_COLS} FROM jobs
                    WHERE status = 'in_progress'
                      AND ((expires_at IS NOT NULL AND expires_at <= ?) OR (? - created_at >= ?))""",
                (now, now, max_age_s),
            ).fetchall()
        else:
            # Honor each batch's persisted expires_at without overriding older
            # batches using a different instance's batch_ttl_s.
            rows = self._db.execute(
                f"""SELECT {_SELECT_JOB_COLS} FROM jobs
                    WHERE status = 'in_progress' AND expires_at IS NOT NULL AND expires_at <= ?""",
                (now,),
            ).fetchall()
        expired: list[BatchJobSummaryV3] = []
        for row in rows:
            bid = row["batch_id"]
            finished_at = max(row["created_at"], now)
            self._db.execute(
                "UPDATE items SET state = 'expired' WHERE batch_id = ? AND state IN ('queued', 'dispatched')",
                (bid,),
            )
            self._db.execute(
                "UPDATE jobs SET status = 'expired', completed_at = ? WHERE batch_id = ?",
                (finished_at, bid),
            )
            expired.append(BatchJobSummaryV3(
                bid, "expired", row["total_requests"], row["completed_requests"],
                row["failed_requests"], row["created_at"], finished_at, row["expires_at"],
            ))
        return tuple(expired)

    def _prune_terminal_batches_locked(self, now: float) -> None:
        total = self._db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        excess = total - self._max_retained_batches + 1
        if excess <= 0:
            return
        victims = self._db.execute(
            """SELECT batch_id FROM jobs
               WHERE status IN ('completed', 'cancelled', 'failed', 'expired')
               ORDER BY created_at ASC, rowid ASC
               LIMIT ?""",
            (excess,),
        ).fetchall()
        for row in victims:
            bid = row["batch_id"]
            self._db.execute("DELETE FROM items WHERE batch_id = ?", (bid,))
            self._db.execute("DELETE FROM jobs WHERE batch_id = ?", (bid,))
            self._db.execute(
                "INSERT OR IGNORE INTO retired_batch_ids (batch_id, retired_at) VALUES (?, ?)",
                (bid, now),
            )
        max_retired = max(65536, 16 * self._max_retained_batches)
        retired_count = self._db.execute("SELECT COUNT(*) FROM retired_batch_ids").fetchone()[0]
        if retired_count > max_retired:
            self._db.execute(
                """DELETE FROM retired_batch_ids WHERE batch_id IN (
                       SELECT batch_id FROM retired_batch_ids ORDER BY retired_at ASC, rowid ASC LIMIT ?
                   )""",
                (retired_count - max_retired,),
            )
        remaining = self._db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        if remaining >= self._max_retained_batches:
            raise ValueError("maximum retained active batches reached")

    def submit_jsonl_batch(self, jsonl_text: str, *, batch_id: str | None = None) -> BatchJobSummaryV3:
        """Validate the entire JSONL batch before publishing any runnable item."""
        with self._lock:
            self._ensure_open()
            items = _parse_batch(
                jsonl_text,
                max_items=self._max_batch_items,
                max_bytes=self._max_jsonl_bytes,
            )
            if batch_id is None:
                batch_id = f"batch_{uuid4().hex}"
            elif not isinstance(batch_id, str) or not batch_id.strip():
                raise ValueError("batch_id must be a non-empty string")
            with self._write():
                created_at = self._now()
                self._expire_stale_locked(created_at)
                if self._db.execute(
                    "SELECT 1 FROM jobs WHERE batch_id = ? UNION ALL SELECT 1 FROM retired_batch_ids WHERE batch_id = ?",
                    (batch_id, batch_id),
                ).fetchone():
                    raise ValueError(f"batch {batch_id!r} already exists")
                self._prune_terminal_batches_locked(created_at)
                expires_at = None if self._batch_ttl_s is None else created_at + self._batch_ttl_s
                self._db.execute(
                    """INSERT INTO jobs (batch_id, status, total_requests, created_at, expires_at)
                       VALUES (?, 'in_progress', ?, ?, ?)""",
                    (batch_id, len(items), created_at, expires_at),
                )
                self._db.executemany(
                    """INSERT INTO items (batch_id, custom_id, body, prefix_group_key, estimated_prompt_tokens, state)
                       VALUES (?, ?, ?, ?, ?, 'queued')""",
                    ((batch_id, *item) for item in items),
                )
                return BatchJobSummaryV3(batch_id, "in_progress", len(items), 0, 0, created_at, None, expires_at)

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
        with self._lock:
            self._ensure_open()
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

            with self._write():
                self._expire_stale_locked(self._now())
                rows = self._db.execute(_SELECT_QUEUED, (limit,)).fetchall()

                dispatched_list: list[tuple[str, BatchItemSpec]] = []
                if rows:
                    gen_row = self._db.execute(
                        "SELECT value FROM spool_meta WHERE key = 'next_dispatch_generation'"
                    ).fetchone()
                    next_gen = int(gen_row[0]) if gen_row is not None else 1
                    updates: list[tuple[int, int]] = []
                    for row in rows:
                        gen = next_gen
                        next_gen += 1
                        dispatched_list.append((row["batch_id"], BatchItemSpec(
                            row["custom_id"], json.loads(row["body"]),
                            row["prefix_group_key"], row["estimated_prompt_tokens"],
                            dispatch_generation=gen,
                        )))
                        updates.append((gen, row["id"]))
                    self._db.executemany(
                        "UPDATE items SET state = 'dispatched', dispatch_generation = ? WHERE id = ?",
                        updates,
                    )
                    self._db.execute(
                        "INSERT OR REPLACE INTO spool_meta (key, value) VALUES ('next_dispatch_generation', ?)",
                        (str(next_gen),),
                    )
                dispatched = tuple(dispatched_list)
            if dispatched:
                self._warm_group = dispatched[-1][1].prefix_group_key
            return dispatched

    def record_dispatched_item_result(
        self,
        batch_id: str,
        custom_id: str,
        *,
        dispatch_generation: int,
        response_body: Mapping[str, Any] | None = None,
        error: str | None = None,
    ) -> BatchJobSummaryV3 | None:
        """Strict worker completion API requiring the exact active dispatch generation.

        Returns None when the batch or item was already pruned/retired while
        the worker was executing so late callbacks never crash with KeyError.
        """
        with self._lock:
            self._ensure_open()
            if isinstance(dispatch_generation, bool):
                raise ValueError("dispatch_generation must be a positive integer")
            gen = index(dispatch_generation)
            if gen <= 0:
                raise ValueError("dispatch_generation must be a positive integer")
            try:
                return self.record_item_result(
                    batch_id,
                    custom_id,
                    response_body=response_body,
                    error=error,
                    dispatch_generation=gen,
                )
            except KeyError:
                return None

    def record_item_result(
        self,
        batch_id: str,
        custom_id: str,
        *,
        response_body: Mapping[str, Any] | None = None,
        error: str | None = None,
        dispatch_generation: int | None = None,
    ) -> BatchJobSummaryV3:
        """Record one final outcome; duplicate or stale-generation results do not change state."""
        with self._lock:
            self._ensure_open()
            if (response_body is None) == (error is None):
                raise ValueError("provide exactly one of response_body or error")
            if response_body is not None and not isinstance(response_body, Mapping):
                raise TypeError("response_body must be a mapping")
            if error is not None and (not isinstance(error, str) or not error.strip()):
                raise ValueError("error must be a non-empty string")
            if isinstance(dispatch_generation, bool):
                raise ValueError("dispatch_generation must be a positive integer")
            expected_gen = None if dispatch_generation is None else index(dispatch_generation)
            if expected_gen is not None and expected_gen <= 0:
                raise ValueError("dispatch_generation must be a positive integer")
            response = None if response_body is None else _json(dict(response_body))

            with self._write():
                now = self._now()
                self._expire_stale_locked(now)
                job = self._job(batch_id)
                row = self._db.execute(
                    "SELECT state, dispatch_generation FROM items WHERE batch_id = ? AND custom_id = ?",
                    (batch_id, custom_id),
                ).fetchone()
                if row is None:
                    raise KeyError((batch_id, custom_id))
                if job.status != "in_progress" or row["state"] not in ("queued", "dispatched"):
                    return job
                if expected_gen is not None and (
                    row["state"] != "dispatched" or int(row["dispatch_generation"]) != expected_gen
                ):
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
                    finished_at = max(job.created_at, now)
                self._db.execute(
                    """UPDATE jobs SET status = ?, completed_requests = ?, failed_requests = ?, completed_at = ?
                       WHERE batch_id = ?""",
                    (status, completed, failed, finished_at, batch_id),
                )
                return BatchJobSummaryV3(
                    batch_id, status, job.total_requests, completed, failed, job.created_at, finished_at, job.expires_at
                )

    def cancel_batch(self, batch_id: str) -> BatchJobSummaryV3:
        """Stop further dispatch and preserve previously recorded outcomes."""
        with self._lock, self._write():
            now = self._now()
            self._expire_stale_locked(now)
            job = self._job(batch_id)
            if job.status != "in_progress":
                return job
            finished_at = max(job.created_at, now)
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
                job.created_at, finished_at, job.expires_at,
            )

    def expire_batch(self, batch_id: str) -> BatchJobSummaryV3:
        """Transition an active batch to expired without disturbing finished items."""
        with self._lock, self._write():
            now = self._now()
            self._expire_stale_locked(now)
            job = self._job(batch_id)
            if job.status != "in_progress":
                return job
            finished_at = max(job.created_at, now)
            self._db.execute(
                "UPDATE items SET state = 'expired' WHERE batch_id = ? AND state IN ('queued', 'dispatched')",
                (batch_id,),
            )
            self._db.execute(
                "UPDATE jobs SET status = 'expired', completed_at = ? WHERE batch_id = ?",
                (finished_at, batch_id),
            )
            return BatchJobSummaryV3(
                batch_id, "expired", job.total_requests, job.completed_requests, job.failed_requests,
                job.created_at, finished_at, job.expires_at,
            )

    def expire_stale_batches(self, max_age_s: float | None = None) -> tuple[BatchJobSummaryV3, ...]:
        """Expire active batches past their persisted expires_at (or explicit max_age_s override)."""
        with self._lock:
            self._ensure_open()
            age = None if max_age_s is None else float(max_age_s)
            if age is not None and (not isfinite(age) or age < 0):
                raise ValueError("max_age_s must be finite and non-negative")
            with self._write():
                return self._expire_stale_locked(self._now(), max_age_s=age)

    def _export_snapshot_locked(self, batch_id: str) -> tuple[BatchJobSummaryV3, list[sqlite3.Row]]:
        """Sweep expiry once and capture batch summary + all ordered item states atomically."""
        self._ensure_open()
        with self._write():
            self._expire_stale_locked(self._now())
            job = self._job(batch_id)
            rows = self._db.execute(
                """SELECT custom_id, state, response_body, error FROM items
                   WHERE batch_id = ? ORDER BY id""",
                (batch_id,),
            ).fetchall()
        return job, rows

    def export_results_jsonl(self, batch_id: str) -> str:
        """Export recorded results in submission order, including partial batches."""
        with self._lock:
            _, rows = self._export_snapshot_locked(batch_id)
        lines = []
        for row in rows:
            if row["state"] not in ("completed", "failed"):
                continue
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
            "expired_items": items.get("expired", 0),
            "last_dispatched_prefix_group": self._warm_group,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                if self._closed_stats is not None:
                    return deepcopy(self._closed_stats)
                return {
                    "total_batches": 0,
                    "batches_by_status": dict.fromkeys(_BATCH_STATUSES, 0),
                    "queued_items": 0,
                    "in_flight_items": 0,
                    "completed_items": 0,
                    "failed_items": 0,
                    "cancelled_items": 0,
                    "expired_items": 0,
                    "last_dispatched_prefix_group": self._warm_group,
                }
            with self._write():
                self._expire_stale_locked(self._now())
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
            try:
                if self._lock_fd is not None:
                    try:
                        self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                    except sqlite3.Error:
                        pass
            finally:
                try:
                    self._db.close()
                finally:
                    if self._lock_fd is not None:
                        os.close(self._lock_fd)
                        self._lock_fd = None
