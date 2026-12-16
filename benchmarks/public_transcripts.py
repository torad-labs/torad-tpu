"""Read pinned public Hugging Face trajectories as data, never as executable session files."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

from benchmarks.acceptance import MIN_INPUT_TOKENS

MANIFEST_DIR = Path(__file__).resolve().parents[1] / "scripts/claude_code_replay_inputs"
CACHE = Path.home() / ".cache/torad-replay-inputs"
CORPORA = (("MANIFEST.json", "cc-pairs-20261204"),
           ("SUPPLEMENT_MANIFEST.json", "cc-pairs-20261204-supplement"))
# Leave room for the native system prompt, tool definitions, real file reads and follow-ups.
MAX_ATTACHMENT_TOKENS = 300_000
_ESCAPES = {ord(char): "\\u%04x" % ord(char) for char in "@<>"}


@dataclass(frozen=True)
class PublicTranscript:
    text: str = field(repr=False)
    tokens: int
    provenance: dict[str, Any]


def _attachment(messages: list[dict[str, Any]], tokenizer: Any) -> tuple[str, int] | None:
    """Take one contiguous transcript prefix, stopping only after a complete tool exchange."""
    # One compact JSON array. Escape terminal controls, file mentions and markup.
    lines = [
        json.dumps(message, ensure_ascii=True, separators=(",", ":"))
        .translate(_ESCAPES)
        for message in messages
    ]
    cuts = [
        i for i, msg in enumerate(messages, 1)
        if msg["role"] == "user" and isinstance(msg["content"], list)
        and any(block.get("type") == "tool_result" for block in msg["content"])
    ]
    if not cuts:
        return None
    # The prefix is normally already in range. Only oversized traces need a search.
    lo, hi = 0, len(cuts)
    best = None
    while lo < hi:
        mid = hi - 1 if lo == 0 and hi == len(cuts) else (lo + hi) // 2
        text = "[" + ",".join(lines[:cuts[mid]]) + "]"
        size = len(tokenizer.encode(text, add_special_tokens=False).ids)
        if size > MAX_ATTACHMENT_TOKENS:
            hi = mid
        else:
            if size >= MIN_INPUT_TOKENS:
                best = (text, size)
            lo = mid + 1
    return best


def public_transcripts(root: Path, count: int, tokenizer_sha256: str) -> list[PublicTranscript]:
    """Select distinct, integrity-checked tasks. No network, login, model or user history."""
    from tokenizers import Tokenizer

    tokenizer_bytes = (root / "tokenizer.json").read_bytes()
    if hashlib.sha256(tokenizer_bytes).hexdigest() != tokenizer_sha256:
        raise ValueError("public input tokenizer does not match the intended deployment")
    tokenizer = Tokenizer.from_buffer(tokenizer_bytes)
    selected: list[PublicTranscript] = []
    tasks: set[str] = set()
    for filename, folder in CORPORA:
        manifest = json.loads((MANIFEST_DIR / filename).read_bytes())
        source = manifest["sources"]["nvidia"]
        for pair in manifest["pairs"]:
            if pair["source"] != "nvidia" or pair["instance_id"] in tasks:
                continue
            path = root / folder / pair["file"]
            if not path.is_file():
                continue
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != pair["sha256"]:
                raise ValueError("cached public trajectory differs from the pinned Hugging Face selection")
            # The archived pair repeats the prefix. Never include both copies or the
            # original system instructions or tool declarations in the new client.
            attachment = _attachment(json.loads(raw)["cold"]["messages"], tokenizer)
            if attachment is None:
                continue
            text, tokens = attachment
            scan = subprocess.run(
                ["gitleaks", "stdin", "--no-banner", "--redact", "--exit-code", "42"],
                input=text.encode(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            if scan.returncode == 42:
                continue
            if scan.returncode:
                raise ValueError("public transcript secret scan could not complete")
            tasks.add(pair["instance_id"])
            selected.append(PublicTranscript(text, tokens, {
                "dataset": source["repo"], "revision": source["revision"], "license": source["license"],
                "citation": source["citation"], "trajectory_id": pair["trajectory_id"],
                "instance_id": pair["instance_id"], "repo_license": pair["repo_license"],
                "pair_sha256": pair["sha256"], "attachment_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "attachment_tokens": tokens, "messages": len(json.loads(text)),
            }))
            if len(selected) == count:
                return selected
    raise ValueError(f"only {len(selected)} of {count} distinct screened long public trajectories available")
