"""Local Anthropic Messages request pairs: public source reads or operator-supplied captures."""
from __future__ import annotations

from bisect import bisect_right
import hashlib
import json
from pathlib import Path
import sysconfig


def stdlib_chunks():
    # Use published library modules, not the user's checkout, home, installed packages or sessions.
    root = Path(sysconfig.get_path("stdlib"))
    chunks = []
    for package in ("asyncio", "concurrent", "email", "http", "unittest", "urllib",
                    "xml", "logging", "multiprocessing", "importlib"):
        for path in sorted((root / package).rglob("*.py")):
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            for first in range(0, len(lines), 64):
                chunks.append((str(path.relative_to(root)) + f":{first+1}",
                               "".join(lines[first:first + 64])))
    return chunks


def load_pair(path):
    """Accept explicit, sanitized request *bodies*, never account logs or headers."""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    a, b = obj["cold"], obj["followup"]
    prev, nxt = a["messages"], b["messages"]
    if not isinstance(prev, list) or not prev or not isinstance(nxt, list) or len(nxt) <= len(prev) or nxt[:len(prev)] != prev:
        raise ValueError("followup must extend the cold request's message history")
    return a, b


def captured_workloads(paths, token_floors, count_tokens):
    """Assign each unpadded cold request to its highest reached floor; never fill missing lanes."""
    floors = sorted(set(token_floors or [0]))
    groups = {n: [] for n in floors}
    seen = set()
    for path in paths:
        cold, _ = load_pair(path)
        index = bisect_right(floors, count_tokens(cold)) - 1 if floors != [0] else 0
        if index < 0:
            continue
        # Request IDs, output budgets, or copies of the same file do not make independent histories.
        history = [cold.get("system"), cold.get("tools"), cold["messages"]]
        digest = hashlib.sha256(json.dumps(history, sort_keys=True, ensure_ascii=False,
                                           separators=(",", ":")).encode()).digest()
        if digest in seen:
            raise ValueError("duplicate cold history in capture matrix")
        seen.add(digest)
        groups[floors[index]].append(path)
    return [(f"captured-code-{n}" if n else "local-captures",
             lambda lane, files=files: load_pair(files[lane]), len(files))
            for n, files in groups.items()]


def _read_turn(i, chunk):
    where, content = chunk
    tid = f"toolu_read_{i}"
    return [
        {"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": "Read",
                                           "input": {"location": where}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid, "content": content}]},
    ]


def source_pair(target, lane, chunks, count):
    """Keep complete tool calls/results. Size using the production renderer + tokenizer."""
    if not chunks:
        raise ValueError("no standard-library source available; supply a sanitized request pair")
    start = lane * 47 % len(chunks)
    ordered = chunks[start:] + chunks[:start]
    body = {
        "system": f"You are reviewing Python source in workspace {lane}. Cite the files you read.",
        "tools": [{"name": "Read", "description": "Read source at a file and line.",
                   "input_schema": {"type": "object", "properties": {"location": {"type": "string"}},
                                    "required": ["location"]}}],
        "messages": [{"role": "user", "content": "Review these modules. Explain one failure mode and propose a regression test."}],
    }
    def history(n):
        return {**body, "messages": body["messages"] + [
            msg for i, chunk in enumerate(ordered[:n]) for msg in _read_turn(i, chunk)
        ]}

    # Bracket in whole reads, then choose the shortest complete history above the token floor.
    hi = min(len(ordered) - 1, max(1, target // 700))
    lo = 0
    while count(history(hi)) < target:
        if hi >= len(ordered) - 1:
            raise ValueError(f"public-source corpus cannot supply {target} tokens without repetition")
        lo, hi = hi, min(len(ordered) - 1, max(hi + 1, hi * 2))
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if count(history(mid)) < target:
            lo = mid
        else:
            hi = mid
    cold = history(hi)
    follow = {**cold, "messages": cold["messages"] + _read_turn(hi, ordered[hi])}
    return cold, follow
