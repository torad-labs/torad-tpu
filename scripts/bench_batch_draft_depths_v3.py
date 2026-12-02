#!/usr/bin/env python3
"""Silicon Benchmark Sweep for Batch-Adaptive DSpark Draft Depths K(B) on TPU v5p-8.

Sweeps `B in (1, 2, 4, 8, 12, 16, 32)` x `draft_depth K in (2, 3, 4, 5, 7)` directly against
`V3PagedEngine` (`LiveTPUv3Engine`) with real Inkling 2 Small GGUF/sharded weights + Tuned DSpark
at representative context lengths (`32K` and `128K`), measuring:
  1. Exact on-device `step_ms` (mean / p50 / p95),
  2. Empirical `accepted_tok_per_step` and implied per-token acceptance `alpha` on authentic
     multi-turn Claude Code sessions (`tool_declare` + system + multi-turn `user` / `assistant`
     `<|content_thinking|>` + `<|content_invoke_tool_json|>` `Read`/`Edit` + `<|message_tool|>`
     results + final `<|message_user|><|content_text|>...<|end_message|>`),
  3. `per_slot_tok_s`, `total_box_tok_s`, and empirically optimal `optimal_K(B)` using exact
     geometric-mean cross-context goodput,
  4. Synthetic acceptance-rate sensitivity (`alpha in (0.45, 0.55, 0.65, 0.72, 0.80, 0.90)`)
     applied to the measured silicon `step_ms(B, K)` curve,

and writes both a structured JSON artifact and a clean Markdown report with the locked
`batch_draft_depths` dictionary.

Usage on TPU v5p-8 box:
  python3 scripts/bench_batch_draft_depths_v3.py \
    --out-json reports/bench_batch_draft_depths_v3.json \
    --out-md reports/bench_batch_draft_depths_v3.md

Offline / CI dry-run (writes to `*.dryrun.{json,md}` by default, never clobbering silicon results):
  python3 scripts/bench_batch_draft_depths_v3.py --dry-run
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.inkling2_small.serving.spec_depth_autotuner import TPUv5pSpecCostModelV3
from models.inkling2_small.serving.warmup_planner import DECODE_BATCH_BUCKETS, decode_batch_bucket

DEFAULT_BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 32)
DEFAULT_DRAFT_DEPTHS: tuple[int, ...] = (2, 3, 4, 5, 7)
DEFAULT_CONTEXT_LENGTHS: tuple[int, ...] = (32_768, 131_072)
DEFAULT_ALPHA_SENSITIVITY: tuple[float, ...] = (0.45, 0.55, 0.65, 0.72, 0.80, 0.90)
PAGE_SIZE_V3: int = 1024


@dataclass(frozen=True)
class SweepCellResult:
    context_tokens: int
    batch_size: int
    draft_depth: int
    verify_q: int
    step_ms: float
    step_p50_ms: float
    step_p95_ms: float
    accepted_tok_per_step: float
    implied_alpha: float
    per_slot_tok_s: float
    total_box_tok_s: float
    shared_prefix_tokens: int
    measured_steps: int
    optimal_K: int = 0
    is_optimal: bool = False


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(float(x) for x in values)
    if len(s) == 1:
        return s[0]
    pos = max(0.0, min(1.0, float(q))) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def plan_kv_prefix_sharing(
    *,
    context_tokens: int,
    max_batch_size: int,
    global_kv_pages: int,
    max_draft_depth: int = 7,
    measured_steps: int = 20,
    page_size: int = PAGE_SIZE_V3,
) -> tuple[int, int]:
    """Compute `(shared_prefix_tokens, unique_suffix_tokens)` so `max_batch_size` slots fit in HBM3."""
    if context_tokens < page_size * 2:
        return 0, context_tokens
    decode_headroom_tokens = (max_draft_depth + 1) * (measured_steps + 6) + page_size
    suffix_pages_extra = math.ceil(decode_headroom_tokens / page_size) + 1
    usable_pages = max(64, int(global_kv_pages) - 48)
    total_ctx_pages = context_tokens // page_size

    min_shared_pages = min(16, max(0, total_ctx_pages - 8))
    if max_batch_size <= 1:
        shared_pages = 0
    else:
        numerator = max_batch_size * (total_ctx_pages + suffix_pages_extra) - usable_pages
        needed_shared = math.ceil(numerator / (max_batch_size - 1)) if numerator > 0 else 0
        shared_pages = max(min_shared_pages, needed_shared)
        shared_pages = min(shared_pages, max(0, total_ctx_pages - 4))

    shared_tokens = shared_pages * page_size
    unique_tokens = max(page_size, context_tokens - shared_tokens)
    return shared_tokens, unique_tokens


CLAUDE_CODE_BENCH_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Reads a file from the local filesystem with 1-indexed line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "The absolute path to the file to read"},
                    "limit": {"type": "integer", "description": "The number of lines to read"},
                    "offset": {"type": "integer", "description": "The line number to start reading from"},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Edit",
            "description": "Performs exact string replacements in files after reading them.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "The absolute path to the file to modify"},
                    "new_string": {"type": "string", "description": "The text to replace it with"},
                    "old_string": {"type": "string", "description": "The text to replace"},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Writes a file to the local filesystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "The content to write to the file"},
                    "file_path": {"type": "string", "description": "The absolute path to the file to write"},
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Grep",
            "description": "Fast regex search tool built on ripgrep.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File or directory to search in"},
                    "pattern": {"type": "string", "description": "The regular expression pattern to search for"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Glob",
            "description": "Fast file pattern matching tool.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The directory to search in"},
                    "pattern": {"type": "string", "description": "The glob pattern to match files against"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Executes a bash command in a persistent shell session.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The command to execute"},
                    "description": {"type": "string", "description": "Clear, concise description of the command"},
                },
                "required": ["command"],
            },
        },
    },
)


@dataclass(frozen=True)
class _RepoCodeSlice:
    rel_path: str
    abs_path: str
    start_line: int
    line_count: int
    numbered_text: str
    symbols: tuple[str, ...]
    edit_old: str
    edit_new: str
    edit_snippet: str


def _extract_slice_symbols_and_edit(
    rel_path: str,
    start_line: int,
    chunk_lines: Sequence[str],
) -> tuple[tuple[str, ...], str, str, str]:
    symbols: list[str] = []
    target_idx = 0
    for idx, ln in enumerate(chunk_lines):
        stripped = ln.strip()
        if stripped.startswith(("def ", "async def ", "class ")):
            sym = stripped.split("(", 1)[0].split(":", 1)[0].strip()
            if len(symbols) < 4:
                symbols.append(sym)
            if target_idx == 0 and idx + 2 < len(chunk_lines):
                target_idx = idx
    if target_idx == 0:
        for idx, ln in enumerate(chunk_lines[:-2]):
            if ln.strip() and not ln.lstrip().startswith("#"):
                target_idx = idx
                break

    window_old = list(chunk_lines[target_idx : min(len(chunk_lines), target_idx + 3)])
    if not window_old:
        window_old = [chunk_lines[0]] if chunk_lines else ["pass\n"]
    indent_len = len(window_old[0]) - len(window_old[0].lstrip(" "))
    indent = " " * indent_len
    anchor_sym = symbols[0] if symbols else Path(rel_path).stem
    note_line = f"{indent}# [v5p-8 K(B) audit: verified {anchor_sym} invariants]\n"
    window_new = [note_line, *window_old]
    old_str = "".join(window_old).rstrip("\n")
    new_str = "".join(window_new).rstrip("\n")
    ctx_lo = max(0, target_idx - 1)
    ctx_hi = min(len(chunk_lines), target_idx + 4)
    updated_lines = list(chunk_lines[ctx_lo:target_idx]) + window_new + list(chunk_lines[target_idx + len(window_old) : ctx_hi])
    snippet = "".join(
        f"{start_line + ctx_lo + off:6d}→{uln}" for off, uln in enumerate(updated_lines)
    )
    return tuple(symbols), old_str, new_str, snippet


def _collect_nonrepeating_repo_slices(
    repo_root: Path = REPO_ROOT,
    *,
    lines_per_slice: int = 200,
) -> list[_RepoCodeSlice]:
    """Gather real `torad-tpu` Python source slices with zero synthetic repetition and zero raw `<|` tags."""
    priority_files = (
        "models/inkling2_small/serving/engine.py",
        "models/inkling2_small/serving/scheduler.py",
        "models/inkling2_small/serving/http_app.py",
        "models/inkling2_small/kernels/moe_w4a8.py",
        "models/inkling2_small/kernels/attention.py",
        "models/inkling2_small/loader/sharded_checkpoint.py",
        "models/inkling2_small/serving/admission.py",
        "models/inkling2_small/serving/tiered_kv_manager.py",
        "models/inkling2_small/serving/session_parking.py",
        "models/inkling2_small/serving/async_decode_pipeline.py",
        "models/inkling2_small/serving/nvme_kv_tier.py",
        "models/inkling2_small/serving/disagg_kv_handoff.py",
        "models/inkling2_small/kernels/flash_swa_prefill.py",
        "models/inkling2_small/kernels/fused_ops.py",
        "models/inkling2_small/kernels/fwht_kv.py",
        "models/inkling2_small/kernels/inplace_kv_router.py",
    )
    candidate_paths: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for rel in priority_files:
        p = (repo_root / rel).resolve()
        if p.is_file() and p not in seen:
            seen.add(p)
            candidate_paths.append((rel, p))

    for sub_dir in ("models/inkling2_small", "scripts"):
        pkg_dir = repo_root / sub_dir
        if not pkg_dir.is_dir():
            continue
        for p in sorted(pkg_dir.rglob("*.py")):
            rp = p.resolve()
            if rp in seen or "__pycache__" in p.parts:
                continue
            seen.add(rp)
            candidate_paths.append((str(p.relative_to(repo_root)), p))

    slices: list[_RepoCodeSlice] = []
    for rel_s, p in candidate_paths:
        raw_text = p.read_text(encoding="utf-8", errors="replace")
        # Skip files containing literal `<|` control-token strings (e.g. `chat_format.py`) so code
        # bodies never inject premature `<|end_message|>` or `<|content_model_end_sampling|>` tokens.
        if "<|" in raw_text:
            continue
        file_lines = raw_text.splitlines(keepends=True)
        if not file_lines:
            continue
        abs_s = str(repo_root / rel_s)
        for start_idx in range(0, len(file_lines), lines_per_slice):
            chunk = file_lines[start_idx : start_idx + lines_per_slice]
            if len(chunk) < 8:
                continue
            start_ln = start_idx + 1
            numbered = "".join(f"{start_ln + off:6d}→{ln}" for off, ln in enumerate(chunk))
            syms, edit_old, edit_new, edit_snip = _extract_slice_symbols_and_edit(rel_s, start_ln, chunk)
            slices.append(
                _RepoCodeSlice(
                    rel_path=rel_s,
                    abs_path=abs_s,
                    start_line=start_ln,
                    line_count=len(chunk),
                    numbered_text=numbered,
                    symbols=syms,
                    edit_old=edit_old,
                    edit_new=edit_new,
                    edit_snippet=edit_snip,
                )
            )
    if not slices:
        raise RuntimeError(f"No clean Python source files found under {repo_root}")
    return slices


def _make_read_turn_messages(sl: _RepoCodeSlice, call_id: str, *, body_override: str | None = None) -> list[dict[str, Any]]:
    sym_desc = ", ".join(sl.symbols[:3]) if sl.symbols else Path(sl.rel_path).name
    return [
        {
            "role": "assistant",
            "reasoning_content": (
                f"Let me read `{sl.rel_path}` around lines {sl.start_line}..{sl.start_line + sl.line_count - 1} "
                f"to verify `{sym_desc}`, batch-bucket padding, and KV page invariants before making edits."
            ),
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": {
                            "file_path": sl.abs_path,
                            "limit": sl.line_count,
                            "offset": sl.start_line,
                        },
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": "Read",
            "content": sl.numbered_text if body_override is None else body_override,
        },
    ]


def _make_edit_turn_messages(sl: _RepoCodeSlice, call_id: str, *, slot_label: str = "") -> list[dict[str, Any]]:
    sym_desc = sl.symbols[0] if sl.symbols else Path(sl.rel_path).name
    tag_prefix = f"[{slot_label}] " if slot_label else ""
    new_str = (
        sl.edit_new.replace("K(B) audit:", f"K(B) audit {slot_label}:", 1)
        if slot_label
        else sl.edit_new
    )
    snip = (
        sl.edit_snippet.replace("K(B) audit:", f"K(B) audit {slot_label}:", 1)
        if slot_label
        else sl.edit_snippet
    )
    return [
        {
            "role": "assistant",
            "reasoning_content": (
                f"{tag_prefix}Having inspected `{sl.rel_path}`, I can record the verified `{sym_desc}` "
                f"invariant directly at line {sl.start_line} with `Edit` while preserving exact behavior."
            ),
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "Edit",
                        "arguments": {
                            "file_path": sl.abs_path,
                            "new_string": new_str,
                            "old_string": sl.edit_old,
                        },
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": "Edit",
            "content": (
                f"The file {sl.abs_path} has been updated. Here's the result of running `cat -n` "
                f"on a snippet of the edited file:\n{snip}"
            ),
        },
    ]


def build_real_prompt_token_sequences(
    tokenizer: Any,
    *,
    context_tokens: int,
    num_slots: int,
    shared_prefix_tokens: int,
    repo_root: Path = REPO_ROOT,
) -> list[list[int]]:
    """Build `num_slots` authentic multi-turn Claude Code session prompts (`K3`).

    Every prompt is rendered 1:1 with `render_inkling2_prompt(..., tools=CLAUDE_CODE_BENCH_TOOLS,
    reasoning_effort="high")`, containing:
      - `<|message_system|>tool_declare<|content_xml|>[Read, Edit, Write, Grep, Glob, Bash]<|end_message|>`
      - Claude Code system instructions + `<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>`
      - Authentic multi-turn `user` / `assistant` `<|content_thinking|>` + `<|content_invoke_tool_json|>`
        (`Read` and `Edit` calls) + `<|message_tool|>` results over non-repeating `torad-tpu` modules
      - Final `user` turn strictly inside `<|message_user|><|content_text|>...<|end_message|>`
    """
    from models.inkling2_small.serving.chat_format import (
        END_MESSAGE,
        _format_thinking_effort,
        render_inkling2_prompt,
    )

    def _enc(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False).ids)

    slices = _collect_nonrepeating_repo_slices(repo_root)
    slice_body_ids: list[list[int]] = [_enc(sl.numbered_text) for sl in slices]
    total_corpus_tokens = sum(len(ids) for ids in slice_body_ids)
    end_msg_ids = _enc(END_MESSAGE)
    effort_header_str = _format_thinking_effort("high")

    def _render_continuation_str(cont_msgs: Sequence[dict[str, Any]]) -> str:
        rendered = render_inkling2_prompt(cont_msgs, tools=None, reasoning_effort="high")
        if not rendered.startswith(effort_header_str):
            raise RuntimeError("Continuation render missing expected thinking-effort prefix")
        return rendered[len(effort_header_str) :]

    system_and_turn0: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are Claude Code, Anthropic's official CLI for Claude, working in "
                f"{repo_root} on Linux. Use `Read`, `Grep`, and `Glob` to inspect source files "
                "before modifying code with `Edit` or `Write`. Preserve existing invariants, "
                "cite exact `file:line` locations, and reason carefully through TPU v5p-8 "
                "concurrency, KV-cache refcounting, and W4A8 MoE kernel performance."
            ),
        },
        {
            "role": "user",
            "content": (
                "Audit the TPU v5p-8 v3 paged serving engine and Tuned DSpark speculative decode "
                "pipeline in `models/inkling2_small/`. Inspect `engine.py`, `scheduler.py`, "
                "`moe_w4a8.py`, and `attention.py` using `Read`, annotate key `K(B)` invariants "
                "with `Edit`, and prepare a concrete batch-draft-depth scaling analysis."
            ),
        },
    ]
    base_header_str = render_inkling2_prompt(
        system_and_turn0, tools=CLAUDE_CODE_BENCH_TOOLS, reasoning_effort="high"
    )
    base_header_ids = _enc(base_header_str)

    if total_corpus_tokens + len(base_header_ids) < context_tokens:
        raise ValueError(
            f"Real repository corpus ({total_corpus_tokens:,} code tokens) is shorter than "
            f"requested non-repeating context_tokens={context_tokens:,}"
        )

    # Reserve enough tokens in every slot's unique suffix for a complete multi-turn Edit +
    # assistant/user follow-up + Read + penultimate assistant + final `<|message_user|>` turn.
    min_unique_turn_budget = 900
    if context_tokens < len(base_header_ids) + min_unique_turn_budget:
        raise ValueError(
            f"context_tokens={context_tokens} < minimum multi-turn Claude Code session length "
            f"{len(base_header_ids) + min_unique_turn_budget}"
        )

    shared_placeholder = "__TORAD_CC_SHARED_READ_BODY__"
    probe_shared_tail = render_inkling2_prompt(
        [*system_and_turn0, *_make_read_turn_messages(slices[0], "call_sh_probe", body_override=shared_placeholder)],
        tools=CLAUDE_CODE_BENCH_TOOLS,
        reasoning_effort="high",
    )
    sh_probe_open, sh_probe_close = probe_shared_tail.split(shared_placeholder, 1)
    min_exact_shared = len(_enc(sh_probe_open)) + len(_enc(sh_probe_close)) + 64

    use_structured_shared = (
        shared_prefix_tokens >= min_exact_shared
        and (context_tokens - shared_prefix_tokens) >= min_unique_turn_budget
    )

    shared_slice_cursor = 0
    if use_structured_shared:
        shared_msgs: list[dict[str, Any]] = list(system_and_turn0)
        shared_ids_cur = list(base_header_ids)
        step_sh = 0
        while shared_slice_cursor + 2 < len(slices):
            cand_sl = slices[shared_slice_cursor]
            cand_msgs: list[dict[str, Any]] = list(
                _make_read_turn_messages(cand_sl, f"call_sh_read_{step_sh:03d}")
            )
            if step_sh % 3 == 1:
                cand_msgs.extend(_make_edit_turn_messages(cand_sl, f"call_sh_edit_{step_sh:03d}"))
                cand_msgs.extend(
                    [
                        {
                            "role": "assistant",
                            "reasoning_content": (
                                f"Verified `{cand_sl.rel_path}` lines {cand_sl.start_line}.."
                                f"{cand_sl.start_line + cand_sl.line_count - 1} and recorded the invariant note."
                            ),
                            "content": (
                                f"Updated `{cand_sl.rel_path}` and confirmed its KV/batch-bucket contract. "
                                "Proceeding to the next serving module."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                "Good — keep tracing the next serving and kernel modules with `Read` and "
                                "capture any concrete `K(B)` dispatch or KV page-table constraints."
                            ),
                        },
                    ]
                )
            cand_ids = _enc(_render_continuation_str(cand_msgs))
            next_sl = slices[shared_slice_cursor + 1]
            tail_tmpl = _render_continuation_str(
                _make_read_turn_messages(
                    next_sl, f"call_sh_tail_{step_sh:03d}", body_override=shared_placeholder
                )
            )
            t_open_s, t_close_s = tail_tmpl.split(shared_placeholder, 1)
            tail_overhead = len(_enc(t_open_s)) + len(_enc(t_close_s))
            # Stop adding full turns once the remaining shared budget fits cleanly in the tail Read block
            if len(shared_ids_cur) + len(cand_ids) + tail_overhead + 128 > shared_prefix_tokens:
                break
            shared_msgs.extend(cand_msgs)
            shared_ids_cur.extend(cand_ids)
            shared_slice_cursor += 1
            step_sh += 1

        tail_sl = slices[shared_slice_cursor]
        tail_tmpl_str = _render_continuation_str(
            _make_read_turn_messages(tail_sl, "call_sh_tail_final", body_override=shared_placeholder)
        )
        t_open_str, t_close_str = tail_tmpl_str.split(shared_placeholder, 1)
        t_open_ids = _enc(t_open_str)
        t_close_ids = _enc(t_close_str)
        needed_sh_body = shared_prefix_tokens - len(shared_ids_cur) - len(t_open_ids) - len(t_close_ids)
        if needed_sh_body < 16:
            raise RuntimeError(f"Unexpected negative/tiny shared body budget: {needed_sh_body}")

        sh_pool: list[int] = []
        while len(sh_pool) < needed_sh_body and shared_slice_cursor < len(slices):
            sh_pool.extend(slice_body_ids[shared_slice_cursor])
            shared_slice_cursor += 1
        if len(sh_pool) < needed_sh_body:
            raise ValueError("Insufficient non-repeating repository tokens for shared prefix")
        shared_ids = shared_ids_cur + t_open_ids + sh_pool[:needed_sh_body] + t_close_ids
        assert len(shared_ids) == shared_prefix_tokens
        assert shared_ids[-len(end_msg_ids) :] == end_msg_ids
        shared_ends_on_tool_read = True
    else:
        shared_ids = list(base_header_ids)
        shared_ends_on_tool_read = False

    rem_Pool_slices = slices[shared_slice_cursor:]
    rem_Pool_ids = slice_body_ids[shared_slice_cursor:]
    if len(rem_Pool_slices) < max(4, num_slots + 2):
        raise ValueError(
            f"Not enough remaining unique repo slices ({len(rem_Pool_slices)}) after shared prefix "
            f"for {num_slots} distinct slots"
        )

    unique_budget = context_tokens - len(shared_ids)
    user_body_placeholder = "__TORAD_CC_FINAL_USER_EXCERPT__"
    read_body_placeholder = "__TORAD_CC_SLOT_READ_BODY__"

    prompts: list[list[int]] = []
    stride = max(1, (len(rem_Pool_slices) - 3) // max(1, num_slots))

    for slot_i in range(num_slots):
        slot_label = f"slot-{slot_i:02d}"
        base_idx = (slot_i * stride) % len(rem_Pool_slices)

        def _slot_slice(offset: int) -> tuple[_RepoCodeSlice, list[int]]:
            if offset >= len(rem_Pool_slices):
                raise ValueError(
                    f"Non-repeating repository corpus exhausted while building slot {slot_i} "
                    f"(needed >{offset} slices)"
                )
            idx = (base_idx + offset) % len(rem_Pool_slices)
            return rem_Pool_slices[idx], rem_Pool_ids[idx]

        sl0, _ = _slot_slice(0)
        sl1, _ = _slot_slice(1)

        # Start unique suffix immediately with a slot-distinct tool turn (`Edit` when continuing from
        # shared `Read`, or `Read` + `Edit` when starting right after `user_turn0`) so page 0 of every
        # slot's unique suffix diverges immediately!
        lead_msgs: list[dict[str, Any]] = []
        if not shared_ends_on_tool_read:
            lead_msgs.extend(
                _make_read_turn_messages(
                    sl0,
                    f"call_u{slot_i:02d}_r0",
                    body_override="\n".join(sl0.numbered_text.splitlines()[:40]) + "\n",
                )
            )
        lead_msgs.extend(_make_edit_turn_messages(sl0, f"call_u{slot_i:02d}_e0", slot_label=slot_label))

        # Build the closing penultimate assistant reply + final `<|message_user|>` frame
        closing_msgs: list[dict[str, Any]] = [
            {
                "role": "assistant",
                "reasoning_content": (
                    f"[{slot_label}] Synthesizing the `Read` and `Edit` findings on `{sl0.rel_path}` "
                    f"and `{sl1.rel_path}` before the final `K(B)` roofline comparison."
                ),
                "content": (
                    f"Recorded the `{sl0.rel_path}` invariant update ({slot_label}) and mapped the "
                    f"decode batch buckets against `{sl1.rel_path}`. Ready for the final `K(B)` derivation."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"[{slot_label}] Cross-check your `Read` and `Edit` findings above against this "
                    f"code section from `{sl1.rel_path}`:\n\n"
                    f"{user_body_placeholder}\n\n"
                    "Now derive why optimal DSpark `draft_depth` `K(B)` steps down from `B=1..4` to "
                    "`B=8..32` on TPU v5p-8 (384 W4A8 MoE experts, top-8 routing, ICI all-reduce), "
                    "and give concrete recommendations with `file:line` citations."
                ),
            },
        ]
        closing_tmpl_str = _render_continuation_str(closing_msgs)
        c_open_str, c_close_str = closing_tmpl_str.split(user_body_placeholder, 1)
        c_open_ids = _enc(c_open_str)
        c_close_ids = _enc(c_close_str)
        if not c_close_ids or c_close_ids[-len(end_msg_ids) :] != end_msg_ids:
            raise RuntimeError("Final user message does not terminate on <|end_message|>")

        lead_ids = _enc(_render_continuation_str(lead_msgs))
        middle_ids: list[int] = []
        slice_off = 2

        # Add authentic intermediate user follow-up + multi-turn Read/Edit steps when budget permits,
        # leaving a realistic ~300..900 token final user turn so DSpark's 4096-token window sees
        # rich `<|content_thinking|>`, `Read`, `Edit`, `<|message_tool|>`, and `<|message_user|>` turns!
        followup_pair: list[dict[str, Any]] = [
            {
                "role": "assistant",
                "reasoning_content": f"[{slot_label}] Summarizing `{sl0.rel_path}` edit before continuing.",
                "content": f"Applied the `{sl0.rel_path}` check ({slot_label}). Which module should I inspect next?",
            },
            {
                "role": "user",
                "content": (
                    f"Continue in `{sl1.rel_path}` and neighboring modules ({slot_label}): use `Read` "
                    "and `Edit` to trace verify width `B*(K+1)` and KV page-table capacity."
                ),
            },
        ]
        followup_ids = _enc(_render_continuation_str(followup_pair))
        sized_read_tmpl = _render_continuation_str(
            _make_read_turn_messages(sl1, f"call_u{slot_i:02d}_rtail", body_override=read_body_placeholder)
        )
        sr_open_s, sr_close_s = sized_read_tmpl.split(read_body_placeholder, 1)
        sr_open_ids = _enc(sr_open_s)
        sr_close_ids = _enc(sr_close_s)

        min_with_sized_read = (
            len(lead_ids)
            + len(followup_ids)
            + len(sr_open_ids)
            + len(sr_close_ids)
            + len(c_open_ids)
            + len(c_close_ids)
            + 192
        )
        if unique_budget >= min_with_sized_read:
            middle_ids.extend(followup_ids)
            while True:
                sl_cur, _ = _slot_slice(slice_off)
                extra_msgs = list(
                    _make_read_turn_messages(sl_cur, f"call_u{slot_i:02d}_r{slice_off:03d}")
                )
                if slice_off % 3 == 0:
                    extra_msgs.extend(
                        _make_edit_turn_messages(
                            sl_cur, f"call_u{slot_i:02d}_e{slice_off:03d}", slot_label=slot_label
                        )
                    )
                extra_ids = _enc(_render_continuation_str(extra_msgs))
                projected = (
                    len(lead_ids)
                    + len(middle_ids)
                    + len(extra_ids)
                    + len(sr_open_ids)
                    + len(sr_close_ids)
                    + len(c_open_ids)
                    + len(c_close_ids)
                    + 512
                )
                if (
                    projected > unique_budget
                    or slice_off > 64
                    or slice_off + 3 >= len(rem_Pool_slices)
                ):
                    break
                middle_ids.extend(extra_ids)
                slice_off += 1

            rem_for_read_and_user = (
                unique_budget
                - len(lead_ids)
                - len(middle_ids)
                - len(sr_open_ids)
                - len(sr_close_ids)
                - len(c_open_ids)
                - len(c_close_ids)
            )
            target_user_body = min(480, max(64, rem_for_read_and_user // 4))
            target_read_body = rem_for_read_and_user - target_user_body

            read_pool: list[int] = []
            while len(read_pool) < target_read_body:
                _, s_ids = _slot_slice(slice_off)
                read_pool.extend(s_ids)
                slice_off += 1
            middle_ids.extend(sr_open_ids + read_pool[:target_read_body] + sr_close_ids)

        needed_user_body = (
            unique_budget - len(lead_ids) - len(middle_ids) - len(c_open_ids) - len(c_close_ids)
        )
        if needed_user_body < 16:
            raise RuntimeError(
                f"Insufficient token room ({needed_user_body}) for final user excerpt at context_tokens={context_tokens}"
            )
        user_pool: list[int] = []
        while len(user_pool) < needed_user_body:
            _, s_ids = _slot_slice(slice_off)
            user_pool.extend(s_ids)
            slice_off += 1

        seq = (
            shared_ids
            + lead_ids
            + middle_ids
            + c_open_ids
            + user_pool[:needed_user_body]
            + c_close_ids
        )
        assert len(seq) == context_tokens, f"Expected {context_tokens}, got {len(seq)}"
        assert seq[-len(end_msg_ids) :] == end_msg_ids, "Prompt must terminate cleanly with <|end_message|>"
        prompts.append(seq)

    return prompts


def reset_engine_between_contexts(engine: Any) -> int:
    """Close all benchmark sessions and force-clear pinned & parked prefix-cache pages (`K1`)."""
    for sid in list(getattr(engine, "sessions", {}).keys()):
        engine.close_session(sid, commit_turn=False)
    if hasattr(engine, "_drain_async_reclaims"):
        engine._drain_async_reclaims()

    reclaimed: list[int] = []
    pc = getattr(engine, "prefix_cache", None)
    if pc is not None:
        reclaimed.extend(pc.clear(force=True))
    sp = getattr(engine, "session_parking", None)
    if sp is not None and sp is not pc and hasattr(sp, "clear"):
        reclaimed.extend(sp.clear(force=True))

    if reclaimed and hasattr(engine, "_free_pages"):
        existing = set(engine._free_pages)
        for p in reclaimed:
            if p not in existing:
                engine._free_pages.append(p)
                existing.add(p)
    return len(reclaimed)


def set_engine_draft_depth_inplace(
    engine: Any,
    draft_k: int,
    compiled_stash: dict[int, tuple[dict[Any, Callable], dict[Any, Any]]],
) -> None:
    """Switch scalar `draft_depth` on `V3PagedEngine` with `_batch_draft_depths={}` (`K2`)."""
    k = int(draft_k)
    if k < 0 or k > 15:
        raise ValueError(f"draft_depth must be in [0, 15], got {k}")
    prev_k = int(getattr(engine, "draft_depth", -1))
    if prev_k >= 0 and hasattr(engine, "_fused_dspark_fns") and hasattr(engine, "_fused_dspark_compiled"):
        compiled_stash[prev_k] = (engine._fused_dspark_fns, engine._fused_dspark_compiled)

    engine.draft_depth = k
    engine._verify_q = (k + 1) if k > 0 else 1
    engine._dspark_meta_c_base = 4 + 2 * engine._verify_q
    engine._dspark_meta_hdr = engine._dspark_meta_c_base + 5
    # Clear `_batch_draft_depths` so `engine.draft_k_for_batch(b_pad)` resolves to exact `k` across all B=1..32!
    if hasattr(engine, "_batch_draft_depths"):
        engine._batch_draft_depths = {}
    if hasattr(engine, "draft_arbitrator") and engine.draft_arbitrator is not None and k > 0:
        if hasattr(engine.draft_arbitrator, "max_draft_depth"):
            engine.draft_arbitrator.max_draft_depth = k

    if hasattr(engine, "_fused_dspark_fns") and hasattr(engine, "_fused_dspark_compiled"):
        fns, comp = compiled_stash.get(k, ({}, {}))
        engine._fused_dspark_fns = fns
        engine._fused_dspark_compiled = comp


def resolve_effective_engine_k(engine: Any, batch_size: int, requested_k: int) -> tuple[int, int]:
    """Read back the actual `(effective_k, effective_verify_q)` executed by `engine` for `batch_size` (`K2`)."""
    if int(requested_k) == 0:
        return 0, 1
    buckets = getattr(engine, "BATCH_BUCKETS", DECODE_BATCH_BUCKETS)
    b_pad = decode_batch_bucket(batch_size, buckets)
    if hasattr(engine, "draft_k_for_batch"):
        eff_k = int(engine.draft_k_for_batch(b_pad))
    else:
        eff_k = int(getattr(engine, "draft_depth", requested_k))
    eff_q = int(engine.verify_q_for_batch(b_pad)) if hasattr(engine, "verify_q_for_batch") else (eff_k + 1)
    if eff_k != int(requested_k):
        raise RuntimeError(
            f"Engine effective draft_k={eff_k} != requested K={requested_k} at B={batch_size} (b_pad={b_pad}); "
            f"_batch_draft_depths={getattr(engine, '_batch_draft_depths', None)}"
        )
    return eff_k, eff_q


def compute_optimal_k_and_sensitivity(
    raw_cells: Sequence[SweepCellResult],
    *,
    alphas: Sequence[float] = DEFAULT_ALPHA_SENSITIVITY,
) -> tuple[list[SweepCellResult], dict[str, dict[str, int]], list[dict[str, Any]]]:
    """Annotate each `(context, B, K)` cell with `optimal_K` and compute `alpha` sensitivity tables."""
    grouped: dict[tuple[int, int], list[SweepCellResult]] = {}
    for cell in raw_cells:
        grouped.setdefault((cell.context_tokens, cell.batch_size), []).append(cell)

    annotated: list[SweepCellResult] = []
    optimal_by_ctx: dict[str, dict[str, int]] = {}
    sensitivity_rows: list[dict[str, Any]] = []

    for (ctx, b_size), group in sorted(grouped.items()):
        best = max(group, key=lambda c: c.total_box_tok_s)
        ctx_key = f"{ctx // 1024}k"
        optimal_by_ctx.setdefault(ctx_key, {})[str(b_size)] = best.draft_depth
        for c in sorted(group, key=lambda x: x.draft_depth):
            annotated.append(
                SweepCellResult(
                    **{
                        **asdict(c),
                        "optimal_K": best.draft_depth,
                        "is_optimal": c.draft_depth == best.draft_depth,
                    }
                )
            )
        for alpha in alphas:
            best_alpha_k = 0
            best_alpha_box_tps = -1.0
            best_alpha_slot_tps = 0.0
            best_alpha_etok = 0.0
            best_alpha_ms = 0.0
            for c in group:
                etok = (
                    1.0
                    if c.draft_depth == 0
                    else TPUv5pSpecCostModelV3.expected_tokens_chain(float(alpha), c.draft_depth)
                )
                slot_tps = etok * 1000.0 / max(1e-6, c.step_ms)
                box_tps = b_size * slot_tps
                if box_tps > best_alpha_box_tps:
                    best_alpha_box_tps = box_tps
                    best_alpha_slot_tps = slot_tps
                    best_alpha_k = c.draft_depth
                    best_alpha_etok = etok
                    best_alpha_ms = c.step_ms
            sensitivity_rows.append(
                {
                    "context_tokens": ctx,
                    "batch_size": b_size,
                    "alpha": round(float(alpha), 3),
                    "optimal_K": best_alpha_k,
                    "step_ms": round(best_alpha_ms, 2),
                    "expected_tok_per_step": round(best_alpha_etok, 3),
                    "per_slot_tok_s": round(best_alpha_slot_tps, 1),
                    "total_box_tok_s": round(best_alpha_box_tps, 1),
                }
            )

    return annotated, optimal_by_ctx, sensitivity_rows


def _geometric_mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return math.exp(sum(math.log(max(float(v), 1e-9)) for v in values) / len(values))


def derive_recommended_batch_draft_depths(
    annotated_cells: Sequence[SweepCellResult],
) -> dict[int, int]:
    """Derive one unified `batch_draft_depths` map maximizing exact geometric-mean goodput across contexts (`K5`)."""
    by_b_k: dict[int, dict[int, list[float]]] = {}
    for c in annotated_cells:
        if c.draft_depth <= 0:
            continue
        by_b_k.setdefault(c.batch_size, {}).setdefault(c.draft_depth, []).append(c.total_box_tok_s)

    recommended: dict[int, int] = {}
    for b_size in sorted(by_b_k.keys()):
        best_k = max(
            by_b_k[b_size].items(),
            key=lambda kv: _geometric_mean(kv[1]),
        )[0]
        recommended[b_size] = int(best_k)
    return recommended


def resolve_output_paths(
    *,
    dry_run: bool,
    out_json: str | None,
    out_md: str | None,
    reports_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Resolve output paths so `--dry-run` defaults to `*.dryrun.{json,md}` and never clobbers silicon files (`K4`)."""
    base_dir = reports_dir or (REPO_ROOT / "reports")
    stem = "bench_batch_draft_depths_v3.dryrun" if dry_run else "bench_batch_draft_depths_v3"
    json_path = Path(out_json) if out_json else (base_dir / f"{stem}.json")
    md_path = Path(out_md) if out_md else (base_dir / f"{stem}.md")
    return json_path, md_path


def run_dry_run_sweep(
    *,
    batch_sizes: Sequence[int],
    draft_depths: Sequence[int],
    contexts: Sequence[int],
    empirical_alpha: float = 0.75,
    measured_steps: int = 20,
) -> list[SweepCellResult]:
    """Generate a deterministic roofline preview calibrated to Dec 2 (`18b3e5a`) v5p-8 timings (no TPU required)."""
    raw: list[SweepCellResult] = []
    for ctx in contexts:
        shared_toks, _ = plan_kv_prefix_sharing(
            context_tokens=ctx,
            max_batch_size=max(batch_sizes),
            global_kv_pages=2048,
            max_draft_depth=max(draft_depths),
            measured_steps=measured_steps,
        )
        ctx_pages = ctx / 1024.0
        for b in batch_sizes:
            for k in draft_depths:
                q = (k + 1) if k > 0 else 1
                active_tok = b * q
                base_dispatch_ms = 5.6 + 0.14 * k
                moe_tile_ici_ms = 0.42 * active_tok + 0.0018 * (active_tok**1.35)
                far_kv_ms = (0.008 + 0.0014 * b) * ctx_pages
                step_ms = base_dispatch_ms + moe_tile_ici_ms + far_kv_ms
                etok = (
                    1.0
                    if k == 0
                    else TPUv5pSpecCostModelV3.expected_tokens_chain(empirical_alpha, k)
                )
                slot_tps = etok * 1000.0 / step_ms
                raw.append(
                    SweepCellResult(
                        context_tokens=ctx,
                        batch_size=b,
                        draft_depth=k,
                        verify_q=q,
                        step_ms=round(step_ms, 2),
                        step_p50_ms=round(step_ms, 2),
                        step_p95_ms=round(step_ms * 1.03, 2),
                        accepted_tok_per_step=round(etok, 3),
                        implied_alpha=round(empirical_alpha if k > 0 else 0.0, 4),
                        per_slot_tok_s=round(slot_tps, 1),
                        total_box_tok_s=round(b * slot_tps, 1),
                        shared_prefix_tokens=shared_toks,
                        measured_steps=measured_steps,
                    )
                )
    return raw


def run_silicon_sweep(args: argparse.Namespace) -> tuple[list[SweepCellResult], dict[str, Any]]:
    """Run the full `(context, B, K)` benchmark directly on 4-chip TPU v5p-8 against `V3PagedEngine`."""
    from models.inkling2_small.serving.prefill_ici import ensure_v5p_libtpu_flags

    ensure_v5p_libtpu_flags()

    import jax
    import jax.numpy as jnp
    from tokenizers import Tokenizer
    from models.inkling2_small.loader.gguf_stream_loader import (
        ABLITERATED_MAIN_GGUF_URL,
        TOKENIZER_JSON_URL,
        TUNED_DSPARK_GGUF_URL,
        download_file_parallel,
        load_tuned_dspark_v3,
        stream_load_inkling2_v3,
    )
    from models.inkling2_small.loader.sharded_checkpoint import (
        is_sharded_checkpoint_source,
        load_sharded_checkpoint,
        maybe_restore_compile_cache_from_checkpoint,
    )
    from models.inkling2_small.serving.engine import LiveTPUv3Engine as V3PagedEngine
    from models.inkling2_small.serving.scheduler import (
        recommend_global_kv_pages,
        resolve_stop_token_ids,
    )

    cache_dir_raw = (args.compile_cache_dir or "").strip()
    if cache_dir_raw and cache_dir_raw.lower() != "none":
        cpath = Path(cache_dir_raw).expanduser()
        cpath.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(cpath))
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    devs = jax.devices()
    if len(devs) != 4 or any(d.platform != "tpu" for d in devs):
        raise RuntimeError(f"Expected 4 TPU v5p chips, found {devs}")

    weights_dir = Path(os.environ.get("TORAD_TPU_WEIGHTS_DIR", str(Path.home() / "weights"))).expanduser()
    weights_dir.mkdir(parents=True, exist_ok=True)

    ckpt_src = (args.checkpoint_url or "").strip() or None
    if ckpt_src is None and args.model and is_sharded_checkpoint_source(args.model):
        ckpt_src = args.model
    main_src = args.model or ABLITERATED_MAIN_GGUF_URL
    dspark_src = args.dspark or TUNED_DSPARK_GGUF_URL
    tok_src = args.tokenizer or TOKENIZER_JSON_URL

    t_load0 = time.perf_counter()
    if ckpt_src is not None:
        if cache_dir_raw and cache_dir_raw.lower() != "none":
            maybe_restore_compile_cache_from_checkpoint(ckpt_src, Path(cache_dir_raw).expanduser())
        weights, dspark_w, ckpt_tok_path, _ = load_sharded_checkpoint(
            ckpt_src,
            load_dspark=True,
            tokenizer_dst=(weights_dir / "tokenizer.json"),
        )
        if dspark_w is None:
            dspark_w = load_tuned_dspark_v3(dspark_src, cache_path=weights_dir / "dspark_tuned.gguf")
        tok_path = ckpt_tok_path or download_file_parallel(tok_src, weights_dir / "tokenizer.json", max_workers=8)
    else:
        tok_path = download_file_parallel(tok_src, weights_dir / "tokenizer.json", max_workers=8)
        weights = stream_load_inkling2_v3(main_src)
        dspark_w = load_tuned_dspark_v3(dspark_src, cache_path=weights_dir / "dspark_tuned.gguf")
    if dspark_w is None:
        raise RuntimeError("Tuned DSpark weights are required to sweep draft_depth K(B)")
    tokenizer = Tokenizer.from_file(str(tok_path))
    load_s = time.perf_counter() - t_load0

    max_b = max(args.batch_sizes)
    max_ctx = max(max(args.contexts) + 8192, args.max_context)
    kv_dt = jnp.int4 if args.kv_mode in ("int4", "hybrid_int4") else jnp.int8
    kv_pages = (
        args.global_kv_pages
        if args.global_kv_pages > 0
        else recommend_global_kv_pages(
            devs,
            max_slots=max_b,
            has_dspark=True,
            kv_dtype_bytes=(0.5 if args.kv_mode in ("int4", "hybrid_int4") else 1.0),
            fallback_pages=1280,
            include_hybrid_near_ring=(args.kv_mode == "hybrid_int4"),
        )
    )

    max_k = max(args.draft_depths)
    # Pass `batch_draft_depths={}` (`K2`) so per-batch caps never override the swept scalar `draft_depth`!
    engine = V3PagedEngine(
        weights,
        dspark_weights=dspark_w,
        max_context=max_ctx,
        max_slots=max(32, max_b),
        global_kv_pages=kv_pages,
        global_kv_dtype=kv_dt,
        global_kv_mode=args.kv_mode,
        draft_depth=max(1, max_k),
        batch_draft_depths={},
        idle_offload_ttl_s=None,
        host_kv_budget_bytes=0,
        async_prefix_snapshots=False,
        async_turn_parking=False,
        stop_token_ids=tuple(sorted(resolve_stop_token_ids(tokenizer))),
    )

    compiled_stash: dict[int, tuple[dict[Any, Callable], dict[Any, Any]]] = {}
    raw_cells: list[SweepCellResult] = []

    for ctx in args.contexts:
        shared_toks, unique_toks = plan_kv_prefix_sharing(
            context_tokens=ctx,
            max_batch_size=max_b,
            global_kv_pages=engine.global_kv_pages,
            max_draft_depth=max_k,
            measured_steps=args.steps + args.warmup_steps,
        )
        print(
            f"\n=== Preparing context={ctx:,} tokens (shared_prefix={shared_toks:,}, "
            f"unique_suffix={unique_toks:,}, max_B={max_b}) ===",
            flush=True,
        )
        prompts = build_real_prompt_token_sequences(
            tokenizer,
            context_tokens=ctx,
            num_slots=max_b,
            shared_prefix_tokens=shared_toks,
        )

        # Force-clear sessions, parked turns, and benchmark-owned named prefix pins (`K1`)
        reset_engine_between_contexts(engine)

        if shared_toks >= PAGE_SIZE_V3:
            engine.pin_system_prompt_tokens(prompts[0][:shared_toks], name=f"bench_shared_{ctx}")

        set_engine_draft_depth_inplace(engine, max(1, max_k), compiled_stash)
        slot_sids = [f"bench-ctx{ctx}-slot{i:02d}" for i in range(max_b)]
        base_anchors: list[int] = []
        t_pf0 = time.perf_counter()
        for i, sid in enumerate(slot_sids):
            tok0 = engine.prefill(
                sid,
                prompts[i],
                temperature=args.temperature,
                top_p=args.top_p,
            )
            base_anchors.append(int(tok0))
        engine.wait_until_idle()
        print(
            f"[ctx={ctx:,}] Prefilled {max_b} slots in {time.perf_counter() - t_pf0:.1f}s "
            f"(free_pages={len(engine._free_pages)}/{engine.global_kv_pages})",
            flush=True,
        )

        saved_states: dict[str, tuple[list[int], list[int], int, Any, int]] = {}
        for sid in slot_sids:
            s = engine.sessions[sid]
            slot_snap = engine._capture_slot_boundary(s.slot_id, boundary_tokens=len(s.token_ids))
            saved_states[sid] = (
                list(s.token_ids),
                list(s.page_table),
                int(s.dspark_pos),
                slot_snap,
                len(s.cached_page_hashes),
            )

        def _restore_active_subset(active_sids: Sequence[str]) -> None:
            for sid in active_sids:
                s = engine.sessions[sid]
                orig_toks, orig_pt, orig_dpos, snap, orig_nhashes = saved_states[sid]
                if len(s.page_table) > len(orig_pt):
                    extra_pages = s.page_table[len(orig_pt) :]
                    engine._free_pages.extend(extra_pages)
                    s.page_table = list(orig_pt)
                if len(s.cached_page_hashes) > orig_nhashes:
                    s.cached_page_hashes = s.cached_page_hashes[:orig_nhashes]
                s.token_ids = list(orig_toks)
                s.dspark_pos = orig_dpos
                s.pld_index = None
                engine._restore_slot_boundary(s.slot_id, snap)
            engine.wait_until_idle()

        depths_to_run = ([0] if args.include_plain else []) + list(args.draft_depths)
        for k in depths_to_run:
            set_engine_draft_depth_inplace(engine, k, compiled_stash)
            for b in args.batch_sizes:
                eff_k, eff_q = resolve_effective_engine_k(engine, b, k)
                active_sids = slot_sids[:b]
                _restore_active_subset(active_sids)
                anchors = list(base_anchors[:b])
                temps = [float(args.temperature)] * b
                tps = [float(args.top_p)] * b

                for _ in range(args.warmup_steps):
                    if eff_k == 0:
                        out_plain = engine.decode_step_plain(
                            active_sids, anchors, temperatures=temps, top_ps=tps, top_p=args.top_p
                        )
                        anchors = [int(t) for t in out_plain]
                    else:
                        out_ds = engine.decode_step_dspark(
                            active_sids, anchors, temperatures=temps, top_ps=tps, top_p=args.top_p
                        )
                        anchors = [int(seq[-1]) for seq in out_ds]
                engine.wait_until_idle()

                _restore_active_subset(active_sids)
                anchors = list(base_anchors[:b])
                step_latencies_ms: list[float] = []
                total_emitted = 0

                for _ in range(args.steps):
                    t_s0 = time.perf_counter()
                    if eff_k == 0:
                        out_plain = engine.decode_step_plain(
                            active_sids, anchors, temperatures=temps, top_ps=tps, top_p=args.top_p
                        )
                        engine.wait_until_idle()
                        dt_ms = (time.perf_counter() - t_s0) * 1000.0
                        anchors = [int(t) for t in out_plain]
                        total_emitted += b
                    else:
                        out_ds = engine.decode_step_dspark(
                            active_sids, anchors, temperatures=temps, top_ps=tps, top_p=args.top_p
                        )
                        engine.wait_until_idle()
                        dt_ms = (time.perf_counter() - t_s0) * 1000.0
                        anchors = [int(seq[-1]) for seq in out_ds]
                        total_emitted += sum(len(seq) for seq in out_ds)
                    step_latencies_ms.append(dt_ms)

                mean_ms = sum(step_latencies_ms) / max(1, len(step_latencies_ms))
                p50_ms = _percentile(step_latencies_ms, 0.50)
                p95_ms = _percentile(step_latencies_ms, 0.95)
                acc_per_step = total_emitted / max(1, b * args.steps)
                imp_alpha = (
                    TPUv5pSpecCostModelV3.implied_alpha_chain(acc_per_step, eff_k)
                    if eff_k > 0
                    else 0.0
                )
                slot_tok_s = acc_per_step * 1000.0 / max(1e-6, mean_ms)
                box_tok_s = b * slot_tok_s
                cell = SweepCellResult(
                    context_tokens=ctx,
                    batch_size=b,
                    draft_depth=eff_k,
                    verify_q=eff_q,
                    step_ms=round(mean_ms, 2),
                    step_p50_ms=round(p50_ms, 2),
                    step_p95_ms=round(p95_ms, 2),
                    accepted_tok_per_step=round(acc_per_step, 3),
                    implied_alpha=round(imp_alpha, 4),
                    per_slot_tok_s=round(slot_tok_s, 1),
                    total_box_tok_s=round(box_tok_s, 1),
                    shared_prefix_tokens=shared_toks,
                    measured_steps=args.steps,
                )
                raw_cells.append(cell)
                print(
                    f"  [ctx={ctx // 1024:3d}K B={b:2d} K={eff_k}] step={mean_ms:6.2f}ms (p50={p50_ms:6.2f}ms) "
                    f"E[tok]={acc_per_step:4.2f} (alpha={imp_alpha:.3f}) "
                    f"slot={slot_tok_s:5.1f} tok/s | BOX={box_tok_s:7.1f} tok/s",
                    flush=True,
                )

    reset_engine_between_contexts(engine)
    runtime_meta = {
        "mode": "silicon_tpu_v5p",
        "jax_version": jax.__version__,
        "devices": [d.device_kind for d in engine.devices],
        "num_chips": engine.num_chips,
        "kv_mode": engine.global_kv_mode,
        "global_kv_pages": engine.global_kv_pages,
        "max_context": engine.max_context,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "weights_load_s": round(load_s, 2),
    }
    return raw_cells, runtime_meta


def format_bench_markdown(report: dict[str, Any]) -> str:
    """Format the `(B, K)` sweep, optimal `batch_draft_depths`, and `alpha` sensitivity into Markdown."""
    meta = report["runtime"]
    rec_map = report["recommended_batch_draft_depths"]
    lines = [
        f"# TPU v5p-8 `V3PagedEngine` Batch Draft Depth `K(B)` Sweep (`{meta['mode']}`)",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Runtime: `{json.dumps(meta, sort_keys=True)}`",
        f"- Cross-context objective: `geometric_mean(total_box_tok_s)`",
        f"- Recommended `BATCH_DRAFT_DEPTHS`: `{rec_map}`",
        "",
        "## Empirically Optimal `K(B)` Summary",
        "",
        "| Context | Batch `B` | `optimal_K` (`Q=K+1`) | `step_ms` | `accepted_tok_per_step` | `implied_alpha` | `per_slot_tok_s` | `total_box_tok_s` |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cells = [SweepCellResult(**c) for c in report["cells"]]
    for c in cells:
        if c.is_optimal:
            lines.append(
                f"| `{c.context_tokens // 1024}K` | `{c.batch_size}` | **`{c.draft_depth}`** (`Q={c.verify_q}`) | "
                f"`{c.step_ms:.2f} ms` | `{c.accepted_tok_per_step:.3f}` | `{c.implied_alpha:.3f}` | "
                f"`{c.per_slot_tok_s:.1f}` | **`{c.total_box_tok_s:.1f}`** |"
            )

    lines.extend(
        [
            "",
            "## Full `(Context, B, K)` Sweep Table",
            "",
            "| Context | `B` | `K` | `step_ms` (p50 / p95) | `accepted_tok_per_step` | `per_slot_tok_s` | `total_box_tok_s` | `optimal_K` |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c in cells:
        opt_mark = f"**`{c.optimal_K}` ★**" if c.is_optimal else f"`{c.optimal_K}`"
        lines.append(
            f"| `{c.context_tokens // 1024}K` | `{c.batch_size}` | `{c.draft_depth}` | "
            f"`{c.step_ms:.2f}` (`{c.step_p50_ms:.2f}` / `{c.step_p95_ms:.2f}`) | "
            f"`{c.accepted_tok_per_step:.3f}` | `{c.per_slot_tok_s:.1f}` | "
            f"`{c.total_box_tok_s:.1f}` | {opt_mark} |"
        )

    lines.extend(
        [
            "",
            "## Acceptance-Rate (`alpha`) Sensitivity Matrix",
            "",
            "| Context | `B` | "
            + " | ".join(f"`alpha={a:.2f}` (`K*`, tok/s)" for a in report["alpha_grid"])
            + " |",
            "|---:|---:|" + "|".join("---:" for _ in report["alpha_grid"]) + "|",
        ]
    )
    sens_by_cb: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in report["alpha_sensitivity"]:
        sens_by_cb.setdefault((int(row["context_tokens"]), int(row["batch_size"])), []).append(row)
    for (ctx, b), srows in sorted(sens_by_cb.items()):
        srows_sorted = sorted(srows, key=lambda r: float(r["alpha"]))
        cols = " | ".join(
            f"`K={r['optimal_K']}` (`{r['total_box_tok_s']:.0f}`)" for r in srows_sorted
        )
        lines.append(f"| `{ctx // 1024}K` | `{b}` | {cols} |")

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Sweep B x draft_depth K(B) on TPU v5p-8 V3PagedEngine at 32K & 128K context."
    )
    ap.add_argument("--model", default=os.environ.get("TORAD_TPU_MODEL"), help="Main GGUF or sharded checkpoint URL/path")
    ap.add_argument("--checkpoint-url", default=os.environ.get("TORAD_TPU_CHECKPOINT_URL"), help="Optional pre-sharded 4-chip checkpoint prefix")
    ap.add_argument("--dspark", default=os.environ.get("TORAD_TPU_DSPARK"), help="Tuned DSpark GGUF URL/path")
    ap.add_argument("--tokenizer", default=os.environ.get("TORAD_TPU_TOKENIZER"), help="tokenizer.json URL/path")
    ap.add_argument("--compile-cache-dir", default=os.environ.get("TORAD_TPU_COMPILE_CACHE_DIR", str(Path.home() / ".cache" / "torad-tpu-jax-cache")))
    ap.add_argument("--kv-mode", choices=("int8", "int4", "hybrid_int4"), default="int8")
    ap.add_argument("--global-kv-pages", type=int, default=0, help="0 = auto-size from free TPU HBM3")
    ap.add_argument("--max-context", type=int, default=327_680)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=list(DEFAULT_BATCH_SIZES))
    ap.add_argument("--draft-depths", type=int, nargs="+", default=list(DEFAULT_DRAFT_DEPTHS))
    ap.add_argument("--contexts", type=int, nargs="+", default=list(DEFAULT_CONTEXT_LENGTHS))
    ap.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHA_SENSITIVITY))
    ap.add_argument("--include-plain", action="store_true", help="Also measure K=0 (plain Q=1) reference row")
    ap.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature for real decode acceptance (default: 1.0)")
    ap.add_argument("--top-p", type=float, default=0.95, help="Nucleus top-p for real decode acceptance (default: 0.95)")
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true", help="Run offline roofline preview without TPU hardware")
    ap.add_argument("--out-json", default=None, help="Output JSON path (defaults to *.dryrun.json under --dry-run)")
    ap.add_argument("--out-md", default=None, help="Output Markdown path (defaults to *.dryrun.md under --dry-run)")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if any(b <= 0 for b in args.batch_sizes):
        raise ValueError(f"--batch-sizes must be positive, got {args.batch_sizes}")
    if any(k < 1 or k > 15 for k in args.draft_depths):
        raise ValueError(f"--draft-depths must be in [1, 15], got {args.draft_depths}")
    if any(c < 2048 for c in args.contexts):
        raise ValueError(f"--contexts must be >= 2048, got {args.contexts}")

    if args.dry_run:
        raw_cells = run_dry_run_sweep(
            batch_sizes=args.batch_sizes,
            draft_depths=([0] + list(args.draft_depths)) if args.include_plain else args.draft_depths,
            contexts=args.contexts,
            measured_steps=args.steps,
        )
        runtime_meta: dict[str, Any] = {
            "mode": "dry_run_roofline_preview",
            "cost_model": "Dec2_v5p8_calibrated_roofline",
            "temperature": args.temperature,
            "top_p": args.top_p,
        }
    else:
        raw_cells, runtime_meta = run_silicon_sweep(args)

    annotated, optimal_by_ctx, sensitivity_rows = compute_optimal_k_and_sensitivity(
        raw_cells, alphas=args.alphas
    )
    recommended_map = derive_recommended_batch_draft_depths(annotated)

    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime": runtime_meta,
        "objective": "geometric_mean",
        "batch_sizes": list(args.batch_sizes),
        "draft_depths": list(args.draft_depths),
        "contexts": list(args.contexts),
        "alpha_grid": [round(float(a), 3) for a in args.alphas],
        "optimal_K_by_context": optimal_by_ctx,
        "recommended_batch_draft_depths": {str(k): v for k, v in recommended_map.items()},
        "cells": [asdict(c) for c in annotated],
        "alpha_sensitivity": sensitivity_rows,
    }
    md = format_bench_markdown(report)

    out_json, out_md = resolve_output_paths(
        dry_run=bool(args.dry_run), out_json=args.out_json, out_md=args.out_md
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Saved JSON -> {out_json}\nSaved Markdown -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
