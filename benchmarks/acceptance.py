"""Evidence from the real Claude Code client and an isolated serving process.

This module never sends a transcript to a server. Only Claude Code may resume a
dedicated history explicitly selected by its owner.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any
from uuid import UUID

from torad_tpu.observability.flight import STREAM_DETAIL_FIELDS, sanitize_Correlation_id


MIN_INPUT_TOKENS = 200_000


def approved_history(project_dir: Path, session: UUID) -> int:
    """Read local provenance and the last turn's measured size, never generate history."""
    path = project_dir / f"{session}.jsonl"
    if path.is_symlink() or not path.is_file():
        raise ValueError("approved session is not a local transcript of this checkout")
    # One assistant message can be split over several transcript records.
    usages: dict[str, dict[str, int]] = {}
    last = ""
    has_tool_result = False
    reads: set[str] = set()
    with path.open(encoding="utf-8") as transcript:
        for line in transcript:
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("subtype") == "compact_boundary":
                usages.clear()
                last = ""
                reads.clear()
                has_tool_result = False
            message = entry.get("message")
            if not isinstance(message, dict):
                continue
            mid = str(message.get("id") or "")
            if mid.startswith("msg_replay_"):
                raise ValueError("generated replay histories are not eligible")
            if entry.get("sessionId") != str(session) or entry.get("isSidechain"):
                continue
            content = message.get("content")
            for block in content if isinstance(content, list) else ():
                if not isinstance(block, dict):
                    continue
                if entry.get("type") == "assistant" and block.get("type") == "tool_use" and block.get("id"):
                    reads.add(block["id"])
                if (entry.get("type") == "user" and block.get("type") == "tool_result"
                        and block.get("tool_use_id") in reads and not block.get("is_error") and block.get("content")):
                    has_tool_result = True
            if entry.get("type") != "assistant" or not mid:
                continue
            last = mid
            totals = usages.setdefault(mid, {})
            usage = message.get("usage") or {}
            for key in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                totals[key] = max(totals.get(key, 0), int(usage.get(key) or 0))
    tokens = sum(usages.get(last, {}).values())
    if not has_tool_result or tokens < MIN_INPUT_TOKENS:
        raise ValueError("approved session lacks completed tool work or a measured long-context turn")
    return tokens


@dataclass(frozen=True)
class Deployment:
    build: str
    model: str
    manifest_sha256: str
    tokenizer_sha256: str
    kv_mode: str
    draft_depth: int
    batch_depths: Mapping[int, int]
    temperature: float = 1.0
    top_p: float = 1.0

    def verify(self, metrics: Mapping[str, Any]) -> str:
        """Check the live deployment before launch and again around the measurement window."""
        identity = metrics.get("deployment") or {}
        expected = {
            "build_sha": self.build,
            "model_id": self.model,
            "manifest_sha256": self.manifest_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "kv_mode": self.kv_mode,
            "draft_depth": self.draft_depth,
            "batch_depths": {str(b): k for b, k in self.batch_depths.items()},
            "num_chips": 4,
            "platform": "tpu",
            # libtpu identifies v5p as "TPU v5"; v5e is "TPU v5 lite".
            "device_kinds": ["TPU v5"] * 4,
            "auth_required": True,
            "dspark_enabled": True,
            "stochastic_dspark": True,
        }
        for key, value in expected.items():
            if identity.get(key) != value:
                raise ValueError(f"missing or mismatched deployment field: {key}")
        digests = (self.build, self.manifest_sha256, self.tokenizer_sha256)
        if not all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest in digests):
            raise ValueError("expected full build, checkpoint manifest and tokenizer SHA-256 values")
        if identity.get("min_message_input_tokens") != MIN_INPUT_TOKENS:
            raise ValueError("the isolated server must enforce the 200,000-token floor before inference")
        if int(metrics.get("max_context", 0)) <= MIN_INPUT_TOKENS:
            raise ValueError("server context window is too small")
        instance = identity.get("instance")
        if not isinstance(instance, str) or not instance:
            raise ValueError("missing serving process identity")
        return instance


def measured_decode(
    before: Mapping[str, Any], after: Mapping[str, Any], depths: Mapping[int, int],
) -> dict[str, Any]:
    """Subtract cumulative counts, not averages. Count real rows, never padded slots."""
    initial = before["dspark_by_batch"]
    final = after["dspark_by_batch"]
    if not initial.keys() <= final.keys():
        raise ValueError("lost DSpark telemetry during run")
    peak = rows = emitted = accepted = overlapping = 0
    measured = {}
    for bucket, snapshot in final.items():
        old = initial.get(bucket, {})
        counts = {
            key: int(snapshot[key]) - int(old.get(key, 0))
            for key in ("steps", "accepted_tokens", "emitted_tokens")
        }
        if min(counts.values()) < 0:
            raise ValueError("DSpark counters reset during run")
        if not counts["steps"]:
            if any(counts.values()):
                raise ValueError("inconsistent DSpark counters")
            continue
        k = int(snapshot["draft_k"])
        if depths.get(int(bucket)) != k:
            raise ValueError(f"unexpected executed depth in padded bucket {bucket}")
        old_hist = old.get("occupied_rows", {})
        hist = snapshot["occupied_rows"]
        if not old_hist.keys() <= hist.keys():
            raise ValueError("lost occupancy counters")
        occupancy = {int(n): int(v) - int(old_hist.get(n, 0)) for n, v in hist.items()}
        if (sum(occupancy.values()) != counts["steps"]
                or any(v < 0 or not 1 <= n <= int(bucket) for n, v in occupancy.items())):
            raise ValueError("inconsistent step occupancy")
        live = sum(n * v for n, v in occupancy.items())
        if live != counts["emitted_tokens"] - counts["accepted_tokens"] or counts["accepted_tokens"] > live * k:
            raise ValueError("DSpark row totals disagree with emitted tokens")
        peak = max(peak, max(n for n, v in occupancy.items() if v))
        overlapping += sum(v for n, v in occupancy.items() if n > 1)
        rows += live
        emitted += counts["emitted_tokens"]
        accepted += counts["accepted_tokens"]
        measured[bucket] = {**counts, "draft_k": k, "occupied_rows": {n: v for n, v in occupancy.items() if v}}
    if not rows or rows != int(after["dspark_steps"]) - int(before["dspark_steps"]):
        raise ValueError("no attributable DSpark rows or incomplete counters")
    return {
        "achieved_concurrency": peak,
        "overlapping_steps": overlapping,
        "accepted_per_row": accepted / rows,
        "emitted_per_row": emitted / rows,
        "buckets": measured,
    }

def stream_rates(
    lanes: Sequence[Sequence[Mapping[str, Any]]], timings: Sequence[Mapping[str, Any]],
) -> list[list[dict[str, float | int]]] | None:
    """Join scheduler times to verified client messages in lane order, without exporting IDs."""
    by_tag = {row["tag"]: row for row in timings}
    # The bounded flight recorder can roll over. Never summarize only the surviving calls.
    if not lanes or len(by_tag) != len(timings) or len(timings) != sum(map(len, lanes)):
        return None
    result: list[list[dict[str, float | int]]] = []
    for lane in lanes:
        calls: list[dict[str, float | int]] = []
        for usage in lane:
            tag = sanitize_Correlation_id(usage["message_id"].removeprefix("msg_"))
            row = by_tag.pop(tag, None)
            tokens = usage["output_tokens"]
            if row is None or tokens != row["completion_tokens"] or tokens <= 0:
                return None
            ms = float(row["decoding_ms"])
            if not math.isfinite(ms) or ms < 0:
                return None
            call = {key: row[key] for key in STREAM_DETAIL_FIELDS if key in row}
            call.update(output_tokens=tokens, decoding_ms=ms,
                        temperature=float(row["temperature"]), top_p=float(row["top_p"]))
            if tokens > 1:
                if not ms:
                    return None
                call["tok_s"] = round((tokens - 1) * 1000.0 / ms, 3)
            calls.append(call)
        if not any("tok_s" in call for call in calls):
            return None
        result.append(calls)
    return result


def verify_window(
    deployment: Deployment,
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    lanes: Sequence[Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Attribute the actual device occupancy to the measured client requests only."""
    if deployment.verify(before) != deployment.verify(after):
        raise ValueError("the target serving process changed during measurement")
    if any(s[key] != 0 for s in (before, after)
           for key in ("inflight_requests", "pending_requests", "active_decode_sessions", "prefilling_sessions")):
        raise ValueError("the endpoint was not idle at both measurement boundaries")
    if not lanes or not all(lanes):
        raise ValueError("missing live client usage")
    ids = [item["message_id"] for lane in lanes for item in lane]
    if len(set(ids)) != len(ids) or not all(mid.startswith("msg_chatcmpl-") for mid in ids):
        raise ValueError("missing or duplicated server message IDs")
    start, end = before["message_window"], after["message_window"]
    if start["scheduler_busy"] or end["scheduler_busy"]:
        raise ValueError("scheduler work crossed the measurement boundary")
    if end["short_rejections"] != start["short_rejections"]:
        raise ValueError("a request was rejected below the input floor")
    if end["count"] - start["count"] != len(ids) or after["total_requests"] - before["total_requests"] != len(ids):
        raise ValueError("traffic outside the measured clients or incomplete requests")
    digest = int(start["digest"], 16)
    for mid in ids:
        digest ^= int.from_bytes(hashlib.sha256(mid.encode()).digest(), "big")
    if digest != int(end["digest"], 16):
        raise ValueError("completed message IDs differ from the selected Claude Code sessions")
    evidence = measured_decode(before, after, deployment.batch_depths)
    if evidence["achieved_concurrency"] > len(lanes):
        raise ValueError("more occupied rows than measured clients")
    return evidence
