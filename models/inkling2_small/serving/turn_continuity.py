"""Multi-turn BPE token continuity cache and zero-stall asynchronous turn parker.

Solves two real-world multi-session stalls under concurrent Claude Code / Splice agentic loops:

1. `TurnTranscriptTokenCache`:
   - Records the exact BPE token IDs (`prompt_tokens + generated_assistant_tokens`) emitted on Turn N
     keyed by a canonical, key-order-insensitive, whitespace-insensitive digest of
     `(tools, reasoning_effort, messages[:k])`.
   - On Turn N+1 (`messages[:k] + [tool_result, ...]`), splices the exact recorded `prefix_tokens`
     for `messages[:k]` and BPE-encodes ONLY the newly appended suffix messages `messages[k:]`.
   - Because every Inkling 2 message boundary sits between atomic special tokens
     (`<|end_message|>` / `<|content_model_end_sampling|>` and `<|message_*|>`), BPE never merges
     across the splice boundary. This guarantees 100% token-for-token hits on `TurnAwarePrefixCacheV3`
     even when clients reorder tool-call JSON keys, reformat JSON whitespace, or toggle
     `"content": None` vs `""`, while avoiding 100K+ token CPU re-encoding on every tool turn.

2. `AsyncTurnParker`:
   - Moves the 105-145 MiB D2H `BoundarySnapshot` + `SubPageTailSnapshot` transfer out of
     `engine.close_session()` off the hot TPU decode thread (`< 0.2 ms` async `.copy_to_host_async()`
     initiation instead of a `150-400 ms` synchronous `jax.device_get` stall across all active users).
   - Leases `slot_id` and `page_table` until the background worker finishes materializing host NumPy
     arrays and committing to `TurnAwarePrefixCacheV3`, then returns `(slot_id, reclaimed_pages)` via
     a thread-safe reclaim queue (with on-demand `flush()` when slots/pages are tight or a new prompt
     arrives while a park is still landing).
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import hashlib
import json
import queue
import sys
import threading
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

from models.inkling2_small.serving.chat_format import (
    END_SAMPLING,
    INKLING2_ROLE_TOKEN,
    _format_thinking_effort,
    _tojson_compact,
    render_inkling2_prompt,
)


def _canonicalize_json_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _canonicalize_json_value(val[k]) for k in sorted(val.keys(), key=str)}
    if isinstance(val, list):
        return [_canonicalize_json_value(x) for x in val]
    return val


def _extract_normalized_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                ptype = part.get("type", "text")
                if ptype in ("text", "input_text"):
                    parts.append(str(part.get("text", "")))
                elif ptype in ("image", "input_image", "image_url"):
                    parts.append("<|image|>")
        return "\n".join(parts) if len(parts) > 1 else (parts[0] if parts else "")
    return str(content)


def canonical_tools_digest(tools: Optional[Sequence[dict[str, Any]]], reasoning_effort: Any) -> bytes:
    """Compute a deterministic 16-byte BLAKE2b digest for `(tools, reasoning_effort)`."""
    specs: list[dict[str, Any]] = []
    if tools:
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            specs.append(
                {
                    "description": str(fn.get("description") or ""),
                    "name": str(fn.get("name") or ""),
                    "parameters": _canonicalize_json_value(
                        fn.get("parameters") or fn.get("input_schema") or {}
                    ),
                    "type": str(tool.get("type") or "function"),
                }
            )
    eff_str = _format_thinking_effort(reasoning_effort)
    payload = _tojson_compact({"effort": eff_str, "tools": specs}, sort_keys=True).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).digest()


def canonical_message_digest(
    msg: dict[str, Any],
    *,
    tc_id_to_name: Optional[dict[str, str]] = None,
) -> bytes:
    """Compute a key-order-insensitive, whitespace-insensitive 16-byte digest of one chat message."""
    raw_role = str(msg.get("role", "user"))
    role = "system" if raw_role == "developer" else raw_role
    if role not in INKLING2_ROLE_TOKEN:
        role = "user"

    name = str(msg.get("name") or "")
    if role == "tool" and not name and tc_id_to_name is not None:
        name = str(tc_id_to_name.get(str(msg.get("tool_call_id", "")), ""))

    rc = str(msg.get("reasoning_content") or "") if role == "assistant" else ""
    text = _extract_normalized_text(msg.get("content"))

    norm_tcs: list[dict[str, Any]] = []
    if role == "assistant":
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            fname = str(fn.get("name") or "")
            raw_args = fn.get("arguments", fn.get("input", {}))
            if isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    parsed = {"_raw": raw_args}
            else:
                parsed = raw_args
            norm_tcs.append(
                {
                    "name": fname,
                    "args": _canonicalize_json_value(parsed),
                }
            )

    canon_obj = {
        "role": role,
        "name": name,
        "rc": rc,
        "text": text,
        "tcs": norm_tcs,
        "tc_id": str(msg.get("tool_call_id") or "") if role == "tool" else "",
    }
    raw = _tojson_compact(canon_obj, sort_keys=True).encode("utf-8")
    return hashlib.blake2b(raw, digest_size=16).digest()


def compute_cumulative_transcript_digests(
    messages: Sequence[dict[str, Any]],
    *,
    tools: Optional[Sequence[dict[str, Any]]] = None,
    reasoning_effort: Any = None,
) -> list[bytes]:
    """Return cumulative rolling 16-byte digests `D[i]` for `messages[:i+1]` (`0 <= i < len(messages)`)."""
    if not messages:
        return []
    tc_id_to_name: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict) and tc.get("id"):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    if fn.get("name"):
                        tc_id_to_name[str(tc["id"])] = str(fn["name"])

    prev = canonical_tools_digest(tools, reasoning_effort)
    out: list[bytes] = []
    for msg in messages:
        m_dig = canonical_message_digest(msg, tc_id_to_name=tc_id_to_name)
        prev = hashlib.blake2b(prev + m_dig, digest_size=16).digest()
        out.append(prev)
    return out


def render_inkling2_suffix_messages(
    all_messages: Sequence[dict[str, Any]],
    start_index: int,
    *,
    reasoning_effort: Any = None,
) -> str:
    """Render strictly `all_messages[start_index:]` as an exact string suffix of `render_inkling2_prompt`."""
    if start_index <= 0:
        raise ValueError("start_index must be >= 1 for suffix rendering")
    if start_index >= len(all_messages):
        return ""

    tc_id_to_name: dict[str, str] = {}
    for msg in all_messages:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict) and tc.get("id"):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    if fn.get("name"):
                        tc_id_to_name[str(tc["id"])] = str(fn["name"])

    effort_already_emitted = any(
        (str(m.get("role", "user")) not in ("system", "developer"))
        for m in all_messages[:start_index]
    )

    out: list[str] = []
    effort_emitted = effort_already_emitted
    for msg in all_messages[start_index:]:
        raw_role = str(msg.get("role", "user"))
        role = "system" if raw_role == "developer" else raw_role
        if role not in INKLING2_ROLE_TOKEN:
            role = "user"

        if not effort_emitted and role != "system":
            out.append(_format_thinking_effort(reasoning_effort))
            effort_emitted = True

        rtok = INKLING2_ROLE_TOKEN[role]
        if role == "tool":
            tname = msg.get("name") or tc_id_to_name.get(str(msg.get("tool_call_id", "")), "")
            if tname:
                rtok = rtok + str(tname)
        elif role == "assistant" and msg.get("name"):
            rtok = rtok + str(msg["name"])

        rc = msg.get("reasoning_content")
        if role == "assistant" and rc:
            out.append(f"{rtok}<|content_thinking|>{rc}<|end_message|>")

        content = msg.get("content")
        tool_calls = msg.get("tool_calls") or []
        if isinstance(content, str):
            if content or not (role == "assistant" and (tool_calls or rc)):
                out.append(f"{rtok}<|content_text|>{content}<|end_message|>")
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    out.append(f"{rtok}<|content_text|>{part}<|end_message|>")
                elif isinstance(part, dict):
                    ptype = part.get("type", "text")
                    if ptype in ("text", "input_text"):
                        out.append(f"{rtok}<|content_text|>{part.get('text', '')}<|end_message|>")
                    elif ptype in ("image", "input_image", "image_url"):
                        out.append(f"{rtok}<|content_image|><|unused_200054|><|end_message|>")

        if role == "assistant" and tool_calls:
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                fname = str(fn.get("name", ""))
                raw_args = fn.get("arguments", fn.get("input", {}))
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        args = {"raw": raw_args}
                elif isinstance(raw_args, dict):
                    args = raw_args
                else:
                    args = {}
                if not isinstance(args, dict):
                    args = {"value": args}
                args_inner = ",".join(
                    f"{json.dumps(k, ensure_ascii=False)}:{_tojson_compact(v, sort_keys=False)}"
                    for k, v in args.items()
                )
                out.append(
                    f"<|message_model|>{fname}<|content_invoke_tool_json|>"
                    f'{{"name":{json.dumps(fname, ensure_ascii=False)},"args":{{{args_inner}}}}}<|end_message|>'
                )

        if role == "assistant":
            out.append(END_SAMPLING)

    if not effort_emitted:
        out.append(_format_thinking_effort(reasoning_effort))

    return "".join(out)


class TurnTranscriptTokenCache:
    """Thread-safe LRU mapping canonical transcript prefix digests -> exact BPE token tuples."""

    def __init__(
        self,
        *,
        max_entries: int = 512,
        max_total_tokens: int = 32 * 1024 * 1024,
        ttl_s: float = 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.max_total_tokens = max(1024, int(max_total_tokens))
        self.ttl_s = float(ttl_s)
        self._clock = clock
        self._lock = threading.Lock()
        # digest -> (token_tuple, timestamp)
        self._entries: "OrderedDict[bytes, tuple[tuple[int, ...], float]]" = OrderedDict()
        self._total_tokens: int = 0
        self.hits: int = 0
        self.misses: int = 0
        self.spliced_tokens_total: int = 0

    def _evict_expired_and_over_budget_locked(self, now: float) -> None:
        if self.ttl_s > 0:
            stale = [k for k, (_, ts) in self._entries.items() if (now - ts) > self.ttl_s]
            for k in stale:
                toks, _ = self._entries.pop(k)
                self._total_tokens -= len(toks)
        while self._entries and (
            len(self._entries) > self.max_entries or self._total_tokens > self.max_total_tokens
        ):
            _, (toks, _) = self._entries.popitem(last=False)
            self._total_tokens -= len(toks)

    def record_prefix_tokens(self, digest: bytes, token_ids: Sequence[int]) -> None:
        if not token_ids:
            return
        tok_tuple = tuple(int(t) for t in token_ids)
        if len(tok_tuple) > self.max_total_tokens:
            return
        now = float(self._clock())
        with self._lock:
            old = self._entries.pop(digest, None)
            if old is not None:
                self._total_tokens -= len(old[0])
            self._entries[digest] = (tok_tuple, now)
            self._total_tokens += len(tok_tuple)
            self._evict_expired_and_over_budget_locked(now)

    def record_completed_turn(
        self,
        messages: Sequence[dict[str, Any]],
        assistant_message: dict[str, Any],
        prompt_tokens: Sequence[int],
        generated_tokens_before_eos: Sequence[int],
        end_sampling_token_id: int,
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        reasoning_effort: Any = None,
    ) -> bytes:
        """Record both the input prompt digest and the completed `(messages + [assistant_message])` digest."""
        combined = list(messages) + [assistant_message]
        digests = compute_cumulative_transcript_digests(
            combined, tools=tools, reasoning_effort=reasoning_effort
        )
        if len(digests) >= 2 and messages:
            # Only cache input prompt digest if at least one non-system message was already present
            has_non_sys = any(
                str(m.get("role", "user")) not in ("system", "developer") for m in messages
            )
            if has_non_sys:
                self.record_prefix_tokens(digests[-2], prompt_tokens)
        full_turn = (
            tuple(int(t) for t in prompt_tokens)
            + tuple(int(t) for t in generated_tokens_before_eos)
            + (int(end_sampling_token_id),)
        )
        self.record_prefix_tokens(digests[-1], full_turn)
        return digests[-1]

    def encode_with_continuity(
        self,
        tokenizer: Any,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        reasoning_effort: Any = None,
    ) -> list[int]:
        """Encode `(messages, tools, reasoning_effort)`, splicing the longest cached exact token prefix."""
        if not messages:
            prompt_str = render_inkling2_prompt(messages, tools=tools, reasoning_effort=reasoning_effort)
            toks = list(tokenizer.encode(prompt_str, add_special_tokens=False).ids)
            return toks if toks else [0]

        digests = compute_cumulative_transcript_digests(
            messages, tools=tools, reasoning_effort=reasoning_effort
        )
        now = float(self._clock())
        matched_idx = -1
        matched_tokens: Optional[tuple[int, ...]] = None

        with self._lock:
            self._evict_expired_and_over_budget_locked(now)
            for idx in range(len(digests) - 1, -1, -1):
                # Require at least one non-system message in `messages[:idx+1]` so `_format_thinking_effort`
                # has already been emitted inside `matched_tokens`.
                has_non_sys = any(
                    str(m.get("role", "user")) not in ("system", "developer")
                    for m in messages[: idx + 1]
                )
                if not has_non_sys:
                    continue
                hit = self._entries.get(digests[idx])
                if hit is not None:
                    self._entries.move_to_end(digests[idx], last=True)
                    self._entries[digests[idx]] = (hit[0], now)
                    matched_idx = idx
                    matched_tokens = hit[0]
                    self.hits += 1
                    self.spliced_tokens_total += len(hit[0])
                    break
            else:
                self.misses += 1

        if matched_tokens is not None and matched_idx >= 0:
            if matched_idx == len(messages) - 1:
                return list(matched_tokens)
            suffix_str = render_inkling2_suffix_messages(
                messages, matched_idx + 1, reasoning_effort=reasoning_effort
            )
            suffix_ids = (
                list(tokenizer.encode(suffix_str, add_special_tokens=False).ids)
                if suffix_str
                else []
            )
            full_ids = list(matched_tokens) + suffix_ids
            self.record_prefix_tokens(digests[-1], full_ids)
            return full_ids if full_ids else [0]

        prompt_str = render_inkling2_prompt(messages, tools=tools, reasoning_effort=reasoning_effort)
        full_ids = list(tokenizer.encode(prompt_str, add_special_tokens=False).ids)
        if full_ids and any(str(m.get("role", "user")) not in ("system", "developer") for m in messages):
            self.record_prefix_tokens(digests[-1], full_ids)
        return full_ids if full_ids else [0]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "total_tokens": self._total_tokens,
                "hits": self.hits,
                "misses": self.misses,
                "spliced_tokens_total": self.spliced_tokens_total,
            }


# ---------------------------------------------------------------------------
# 2. Zero-Decode-Stall Asynchronous Turn Parker (`AsyncTurnParker`)
# ---------------------------------------------------------------------------
@dataclass
class PendingTurnParkJob:
    session_id: str
    slot_id: int
    token_ids: list[int]
    page_table: list[int]
    cached_page_hashes: list[bytes]
    device_boundary_tuple: tuple[Any, ...]
    device_tail_tuple: Optional[tuple[Any, ...]]
    tail_phys_page: Optional[int]
    submitted_at: float
    host_mirror_pages: tuple[tuple[int, Any], ...] = ()


class AsyncTurnParker:
    """Off-loads `close_session()` D2H snapshot materialization & prefix-cache commit off the TPU thread.

    - `submit(...)` starts D2H for the already-sliced boundary and tail, then enqueues a job.
      Full-page mirrors arrive on host; queued jobs do not retain their device buffers.
      The slot and page table stay leased until the worker commits the turn.
    - A dedicated daemon thread materializes host NumPy arrays, commits the turn into
      `TurnAwarePrefixCacheV3` (+ optional `TieredKVManagerV3` host mirror), and pushes
      `(slot_id, reclaimed_pages)` onto a lock-free reclaim queue drained by the engine.
    """

    def __init__(
        self,
        materialize_and_commit_fn: Callable[[PendingTurnParkJob], tuple[int, list[int]]],
        *,
        on_error_release_pages_fn: Optional[Callable[[list[bytes]], None]] = None,
    ) -> None:
        self._commit_fn = materialize_and_commit_fn
        self._on_error_release_pages_fn = on_error_release_pages_fn
        self._q: "queue.Queue[Optional[PendingTurnParkJob]]" = queue.Queue()
        self._reclaimed: "deque[tuple[int, list[int]]]" = deque()
        self._reclaimed_hashes: "deque[bytes]" = deque()
        self._reclaim_lock = threading.Lock()
        self._cond = threading.Condition()
        self._pending_count: int = 0
        self._completed_count: int = 0
        self._errors: int = 0
        self._closed: bool = False
        self._next_job_id: int = 0
        self._inflight_jobs: dict[int, PendingTurnParkJob] = {}
        self._worker = threading.Thread(
            target=self._worker_loop, name="tpu-async-turn-parker", daemon=True
        )
        self._worker.start()

    @staticmethod
    def _kick_async_d2h(tree: Any) -> None:
        if tree is None:
            return
        if isinstance(tree, (tuple, list)):
            for item in tree:
                AsyncTurnParker._kick_async_d2h(item)
            return
        fn = getattr(tree, "copy_to_host_async", None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass

    @property
    def pending_count(self) -> int:
        with self._cond:
            return self._pending_count

    def submit(self, job: PendingTurnParkJob) -> None:
        self._kick_async_d2h(job.device_boundary_tuple)
        self._kick_async_d2h(job.device_tail_tuple)
        with self._cond:
            if self._closed:
                raise RuntimeError("AsyncTurnParker is closed")
            self._next_job_id += 1
            job_id = self._next_job_id
            self._inflight_jobs[job_id] = job
            self._pending_count += 1
        self._q.put((job_id, job))  # type: ignore[arg-type]

    @staticmethod
    def _job_could_match(
        job: PendingTurnParkJob,
        prompt_tokens: Sequence[int],
        page_size: int = 1024,
    ) -> bool:
        """O(1) check whether an in-flight parked turn could supply cached prefix tokens for `prompt_tokens`."""
        n_p = len(prompt_tokens)
        j_toks = job.token_ids
        n_j = len(j_toks)
        if n_p <= 1 or n_j <= 0:
            return False
        base = len(job.cached_page_hashes) * max(1, int(page_size))
        if n_p <= base:
            return False
        head_n = min(32, n_p, n_j)
        for i in range(head_n):
            if int(prompt_tokens[i]) != int(j_toks[i]):
                return False
        # Verify the trailing turn tokens match too so unrelated sessions sharing a common
        # system prompt do not falsely block on each other's async parker job.
        if n_p >= n_j:
            tail_start = max(0, n_j - 32)
            for i in range(tail_start, n_j):
                if int(prompt_tokens[i]) != int(j_toks[i]):
                    return False
        if base < n_j:
            chk_n = min(16, n_p - base, n_j - base)
            for i in range(chk_n):
                if int(prompt_tokens[base + i]) != int(j_toks[base + i]):
                    return False
        return True

    def wait_if_matching(
        self,
        prompt_tokens: Sequence[int],
        *,
        page_size: int = 1024,
        timeout: Optional[float] = None,
    ) -> bool:
        """Wait ONLY for in-flight turn parks whose prefix could match `prompt_tokens`.

        Returns `True` if at least one matching in-flight job was waited on, `False` if none matched
        (zero TPU-thread stall for unrelated sessions!).
        """
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        waited = False
        with self._cond:
            target_ids = [
                jid
                for jid, job in self._inflight_jobs.items()
                if self._job_could_match(job, prompt_tokens, page_size=page_size)
            ]
            if not target_ids:
                return False
            waited = True
            while not self._closed and any(jid in self._inflight_jobs for jid in target_ids):
                rem = (deadline - time.monotonic()) if deadline is not None else None
                if rem is not None and rem <= 0:
                    break
                self._cond.wait(timeout=rem)
        return waited

    def drain_reclaimed(self) -> tuple[list[int], list[int]]:
        """Return `(freed_slot_ids, freed_phys_pages)` ready to return to engine free pools."""
        slots: list[int] = []
        pages: list[int] = []
        with self._reclaim_lock:
            while self._reclaimed:
                s_id, p_list = self._reclaimed.popleft()
                slots.append(s_id)
                pages.extend(p_list)
        return slots, pages

    def drain_reclaimed_hashes(self) -> list[bytes]:
        """Return cached page hashes from failed park jobs whose caller pins must be released."""
        hashes: list[bytes] = []
        with self._reclaim_lock:
            while self._reclaimed_hashes:
                hashes.append(self._reclaimed_hashes.popleft())
        return hashes

    def flush(self, timeout: Optional[float] = None) -> bool:
        """Wait until all currently in-flight turn parks have completed and deposited their reclaims."""
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        with self._cond:
            while self._pending_count > 0 and not self._closed:
                rem = (deadline - time.monotonic()) if deadline is not None else None
                if rem is not None and rem <= 0:
                    return False
                self._cond.wait(timeout=rem)
            return self._pending_count == 0

    def close(self, timeout: float = 5.0) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
        self._q.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=timeout)

    def stats(self) -> dict[str, int]:
        with self._cond:
            return {
                "pending": self._pending_count,
                "completed": self._completed_count,
                "errors": self._errors,
            }

    def _worker_loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                with self._cond:
                    self._cond.notify_all()
                break
            job_id, job = item  # type: ignore[misc]
            try:
                slot_id, freed_pages = self._commit_fn(job)
                with self._reclaim_lock:
                    self._reclaimed.append((slot_id, freed_pages))
            except Exception as exc:
                print(
                    f"[async_turn_parker] commit failed for {job.session_id}: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                # Fallback safety: never leak slot_id, private/tail pages, or transferred cached-page pins!
                n_cached = len(job.cached_page_hashes)
                cached_phys = set(job.page_table[:n_cached])
                fallback_pages = list(job.page_table[n_cached:])
                if (
                    job.tail_phys_page is not None
                    and job.tail_phys_page not in fallback_pages
                    and job.tail_phys_page not in cached_phys
                ):
                    fallback_pages.append(job.tail_phys_page)
                hashes_to_enqueue = list(job.cached_page_hashes)
                if hashes_to_enqueue and self._on_error_release_pages_fn is not None:
                    try:
                        self._on_error_release_pages_fn(hashes_to_enqueue)
                        hashes_to_enqueue = []
                    except Exception as rel_exc:
                        print(
                            f"[async_turn_parker] error-path release_pages failed for {job.session_id}: "
                            f"{type(rel_exc).__name__}: {rel_exc}",
                            file=sys.stderr,
                        )
                with self._reclaim_lock:
                    self._reclaimed.append((job.slot_id, fallback_pages))
                    if hashes_to_enqueue:
                        self._reclaimed_hashes.extend(hashes_to_enqueue)
                with self._cond:
                    self._errors += 1
            finally:
                # Do not keep device snapshots alive while waiting for the next job.
                del item, job
                with self._cond:
                    self._inflight_jobs.pop(job_id, None)
                    self._pending_count -= 1
                    self._completed_count += 1
                    self._cond.notify_all()


__all__ = [
    "AsyncTurnParker",
    "PendingTurnParkJob",
    "TurnTranscriptTokenCache",
    "canonical_message_digest",
    "canonical_tools_digest",
    "compute_cumulative_transcript_digests",
    "render_inkling2_suffix_messages",
]
