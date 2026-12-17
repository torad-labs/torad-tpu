"""Offline public corpus helpers for source chunks and archived input validation."""
from __future__ import annotations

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
