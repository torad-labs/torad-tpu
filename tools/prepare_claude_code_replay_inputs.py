#!/usr/bin/env python3
"""Prepare replay inputs (cold + next-turn Anthropic Messages bodies) from public CC BY 4.0 agent corpora.

Why: the long-context serving benchmark needs real coding-agent histories at roughly 200K / 280K / 380K
rendered tokens, one pair per independent original task, with nothing padded, duplicated, invented or joined.
What it does: downloads pinned public parquet shards (data only), converts each trajectory to the Messages
shape, cuts it at a real tool-result turn whose production-rendered token count first reaches a tier floor,
and writes {"cold": body, "followup": body} where followup is the same history plus the trajectory's own
next assistant turn and its tool results (the shape benchmarks/claude_code_workload.py::load_pair expects).

Safety: corpus bytes are only ever parsed as parquet/JSON, never executed, and no tool action is run. Run it
as `python -I`. Reasoning, patches, and everything outside system/tools/messages are dropped. Candidates
whose task text looks security/credential flavoured, or whose included text carries credential-shaped
strings, are excluded whole (never redacted: a redacted history would no longer be the real one).

    prepare_claude_code_replay_inputs.py fetch  --raw-dir NEW_DIR --source nebius:... --source nvidia:... --tokenizer
    prepare_claude_code_replay_inputs.py build  --raw-dir DIR --tokenizer FILE --out-dir NEW_DIR
    prepare_claude_code_replay_inputs.py verify --out-dir DIR --tokenizer FILE
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

TIERS = (200_000, 280_000, 380_000)
DEFAULT_PER_TIER = 23
DEFAULT_WINDOW = 0.04  # cold count must land in [floor, floor * (1 + window)): "naturally around", never padded
PRESCREEN_MIN_BYTES_PER_TOKEN = 2.0  # prescreen only: a row smaller than floor*2 bytes cannot reach the floor
ADVERTISED_CONTEXT = 294_912  # production defaults (CLAUDE.md): only used to flag pairs the default server cannot take
MAX_CONTEXT = 327_680
ELIGIBLE_SCAFFOLDS = ("open-swe-claudecode", "claude-code", "swelike-py", "swelike", "codex")

TOKENIZER_URL = "https://huggingface.co/thinkingmachines/Inkling-2-Small/resolve/main/tokenizer.json"
TOKENIZER_SHA256 = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"

CORPORA = {
    "nebius": {
        "repo": "nebius/SWE-rebench-leaderboard-trajectories",
        "revision": "ed7fa382d5a6bbdd1524a0fde184f76fc88982e8",
        "prefix": "data/",
        "license": "CC-BY-4.0",
        "citation": "Badertdinov and Golubev, Interpreting Coding Agents Through Their Behavioral Trajectories "
                    "(arXiv 2611.17440); nebius/SWE-rebench-leaderboard-trajectories",
    },
    "nvidia": {
        "repo": "nvidia/Open-SWE-Traces",
        "revision": "4fa4c2ae9afc6b397bc50391d43450c79993c138",
        "prefix": "data/claudecode/",
        "license": "CC-BY-4.0",
        "citation": "Ahmad, Ludwig, Majumdar, Ginsburg, OPEN-SWE-TRACES (Findings of EMNLP 2026); "
                    "nvidia/Open-SWE-Traces",
    },
}

SECURITY_TASK = re.compile(
    r"\b(exploit\w*|vulnerab\w*|CVE-\d{4}|security|insecure|malicious|malware|backdoor|phishing|ransomware|"
    r"injection|xss|csrf|ssrf|rce|privilege escalation|auth(?:entication)? bypass|credential\w*|password\w*|"
    r"passwd|secret\w*|api[ _-]?keys?|private keys?|jwt|oauth\w*|brute[ -]?force|sandbox escape|pentest\w*)\b",
    re.I)
SECRET_SHAPES = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{30,}|"
    r"github_pat_[A-Za-z0-9_]{30,}|\bxox[baprs]-[A-Za-z0-9-]{10,}|\bsk-[A-Za-z0-9_-]{20,}|\bhf_[A-Za-z0-9]{30,}|"
    r"AIza[0-9A-Za-z_-]{35}|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|"
    r"[Bb]earer [A-Za-z0-9._~+/=-]{24,}|"
    r"\b(?:password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)\b\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']",
    re.I)


class Reject(Exception):
    """A trajectory that cannot become an honest Messages history; the reason is counted, never hidden."""


# --------------------------------------------------------------------------------------------- conversion

def _json_obj(value, reason):
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value) if value.strip() else {}
        except json.JSONDecodeError:
            raise Reject(reason) from None
        if isinstance(parsed, dict):
            return parsed
    raise Reject(reason)


class _History:
    """Builds alternating user/assistant Messages, merging parallel tool results into one user turn."""

    def __init__(self):
        self.messages = []
        self.pending = []  # tool_use ids still waiting for a result, in call order
        self.ids = set()
        self._assistant = None  # the assistant turn still collecting text/calls
        self._results = None  # the user turn still collecting tool results

    def user_text(self, text):
        if self.pending or (self.messages and self.messages[-1]["role"] == "user"):
            raise Reject("user_turn_out_of_order")
        if not isinstance(text, str) or not text:
            raise Reject("empty_user_turn")
        self.messages.append({"role": "user", "content": text})
        self._assistant = self._results = None

    def assistant(self, text, calls, new_turn=False):
        """calls: [(id, name, input_dict)]. Consecutive events of one turn share one assistant message."""
        if new_turn:
            self._assistant = None
        if self._assistant is None:
            if self.pending or not self.messages or self.messages[-1]["role"] != "user":
                raise Reject("assistant_turn_out_of_order")
            self._assistant = {"role": "assistant", "content": []}
            self.messages.append(self._assistant)
        blocks = self._assistant["content"]
        if text:
            if any(b["type"] == "tool_use" for b in blocks):
                raise Reject("text_after_tool_use")
            blocks.append({"type": "text", "text": text})
        for cid, name, args in calls:
            if not cid or not name or cid in self.ids:
                raise Reject("bad_or_duplicate_tool_use")
            blocks.append({"type": "tool_use", "id": cid, "name": name, "input": args})
            self.pending.append(cid)
            self.ids.add(cid)
        self._results = None

    def tool_result(self, cid, content, is_error=False):
        """cid None means positional (the source gave no id)."""
        if not self.pending:
            raise Reject("tool_result_without_call")
        if cid is None:
            cid = self.pending[0]
        if cid not in self.pending:
            raise Reject("tool_result_id_mismatch")
        if not isinstance(content, str):
            raise Reject("non_text_tool_result")
        self.pending.remove(cid)
        block = {"type": "tool_result", "tool_use_id": cid, "content": content}
        if is_error:
            block["is_error"] = True
        if self._results is None:
            self._results = {"role": "user", "content": []}
            self.messages.append(self._results)
            self._assistant = None
        self._results["content"].append(block)

    def finish(self):
        """Keep the longest prefix in which every assistant call has its result in the next user turn."""
        msgs = self.messages
        for i, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            used = sorted(b["id"] for b in m["content"] if b["type"] == "tool_use")
            nxt = msgs[i + 1] if i + 1 < len(msgs) else None
            got = sorted(b["tool_use_id"] for b in nxt["content"]) if nxt and isinstance(nxt["content"], list) else []
            if used and used != got:
                return msgs[:i]
        return msgs


def convert_open_swe(row):
    """nvidia/Open-SWE-Traces claudecode row -> (system, tools, messages, extra). Reasoning is dropped."""
    raw = row["messages"]
    if not raw:
        raise Reject("no_messages")
    system, start = None, 0
    if raw[0]["role"] == "system":
        system, start = (raw[0]["content"] or None), 1
    tools = []
    for item in row["tools"] or []:
        tool = _json_obj(item, "bad_tool_declaration")
        if not tool.get("name") or not isinstance(tool.get("input_schema"), dict):
            raise Reject("bad_tool_declaration")
        tools.append(tool)
    if not tools:
        raise Reject("no_tools")
    history = _History()
    for m in raw[start:]:
        role = m["role"]
        if role == "user":
            history.user_text(m["content"])
        elif role == "assistant":
            calls = [(tc["id"], tc["function"]["name"], _json_obj(tc["function"]["arguments"], "bad_tool_arguments"))
                     for tc in (m.get("tool_calls") or [])]
            if not m.get("content") and not calls:
                raise Reject("empty_assistant_turn")
            history.assistant(m.get("content") or "", calls, new_turn=True)
        elif role == "tool":
            history.tool_result(None, m["content"] if m["content"] is not None else "")
        else:
            raise Reject("unknown_role")
    return system, tools, history.finish(), {"truncated_ids": set()}


def _event_text(event):
    """The recorded result text. An empty successful result is genuinely empty; a failure keeps its normalized
    error payload verbatim; a structured (non-string) result is serialized as the JSON that was recorded."""
    for key in ("content", "error"):
        value = event.get(key)
        if value is not None:
            return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    return "" if event.get("status") in (None, "success") else None


def convert_nebius(row):
    """nebius trajectory (schema 1.1.0) -> (system, tools, messages, extra). No tool declarations exist in the
    source, so none are emitted; reasoning ('assistant_analysis') and non-message events are dropped."""
    traj = json.loads(row["trajectory"])
    prompts = traj.get("prompts") or []
    system = next((p["content"] for p in prompts if p["role"] == "system" and p["content"]), None)
    users = [p["content"] for p in prompts if p["role"] == "user"]
    if len(users) != 1 or not users[0]:
        raise Reject("no_single_task_prompt")
    history = _History()
    history.user_text(users[0])
    truncated = set()
    for e in traj["events"]:
        kind = e.get("type")
        if kind == "assistant_message":
            history.assistant(e.get("content") or "", [])
        elif kind == "tool_call":
            history.assistant("", [(e.get("tool_call_id"), e.get("tool"), _json_obj(e.get("input"), "bad_tool_arguments"))])
        elif kind == "tool_result":
            text = _event_text(e)
            if text is None:
                raise Reject("tool_result_without_content")
            if e.get("truncated") or e.get("status") == "truncated":
                truncated.add(e.get("tool_call_id"))
            history.tool_result(e.get("tool_call_id"), text, is_error=e.get("status") == "error")
        elif kind == "agent_step":
            raise Reject("unsupported_scaffold_events")
        # prompt, assistant_analysis (reasoning), final_message, file_change, plan_update, background_task,
        # attempt_start/end are not part of the request history.
    tool_names = sorted({b["name"] for m in history.messages if m["role"] == "assistant" for b in m["content"]
                         if b["type"] == "tool_use"})
    return system, None, history.finish(), {"truncated_ids": truncated, "tool_names": tool_names}


def cut_points(messages):
    """Indices j where messages[:j+1] ends on a user turn and messages[j+1:j+3] is the real, complete next turn."""
    out = []
    for j in range(len(messages) - 2):
        a, b, c = messages[j], messages[j + 1], messages[j + 2]
        if a["role"] != "user" or b["role"] != "assistant" or c["role"] != "user":
            continue
        used = [x["id"] for x in b["content"] if x["type"] == "tool_use"]
        got = [x["tool_use_id"] for x in c["content"] if isinstance(c["content"], list) and x["type"] == "tool_result"]
        if used and sorted(used) == sorted(got):
            out.append(j)
    return out


def body_for(system, tools, messages):
    body = {}
    if system:
        body["system"] = system
    if tools:
        body["tools"] = tools
    body["messages"] = messages
    return body


def screen_task(task_text, *names):
    return SECURITY_TASK.search(" ".join((task_text or "", *names))) is not None


def _strings(value):
    """Every string in a nested body, decoded (a regex over JSON text would see escaped quotes)."""
    stack = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            yield v
        elif isinstance(v, dict):
            stack.extend(v.values())
        elif isinstance(v, list):
            stack.extend(v)


def screen_secrets(*bodies):
    return any(SECRET_SHAPES.search(text) for body in bodies for text in _strings(body))


# --------------------------------------------------------------------------------------------- selection

def first_true(pred, n, guess):
    """Smallest i in [0, n) with pred(i), for monotone pred with pred(n-1) true; galloping from `guess`."""
    guess = min(max(guess, 0), n - 1)
    if pred(guess):
        hi, step = guess, 1
        while True:
            lo = hi - step
            if lo < 0:
                lo = -1
                break
            if not pred(lo):
                break
            hi, step = lo, step * 2
    else:
        lo, step = guess, 1
        while True:
            hi = lo + step
            if hi >= n - 1:
                hi = n - 1
                break
            if pred(hi):
                break
            lo, step = hi, step * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid
    return hi


def find_cut(system, tools, messages, cuts, floor, count, window):
    """Earliest real cut whose exact cold count >= floor. Returns dict or None when the history cannot (or
    would overshoot the window)."""
    sizes = [len(json.dumps(m, ensure_ascii=False)) for m in messages]
    cum = [0]
    for s in sizes:
        cum.append(cum[-1] + s)
    memo = {}

    def cold_count(i):
        if i not in memo:
            memo[i] = count(body_for(system, tools, messages[:cuts[i] + 1]))
        return memo[i]

    last = len(cuts) - 1
    if cold_count(last) < floor:
        return None
    ratio = cold_count(last) / max(cum[cuts[last] + 1], 1)
    guess = next((i for i, j in enumerate(cuts) if cum[j + 1] * ratio >= floor), last)
    i = first_true(lambda k: cold_count(k) >= floor, len(cuts), guess)
    n = cold_count(i)
    if n >= floor * (1 + window):
        return {"overshoot": n}
    j = cuts[i]
    follow = body_for(system, tools, messages[:j + 3])
    return {"cut": j, "cold": body_for(system, tools, messages[:j + 1]), "followup": follow,
            "cold_tokens": n, "followup_tokens": count(follow)}


def select(candidates, tiers, per_tier):
    """candidates: dicts with instance_id, repo, trajectory_id, cuts{tier: found}. One pair per task, tiers
    filled rarest-first, distinct repos before repeated ones, deterministic order (hash of trajectory_id)."""
    used_tasks, chosen = set(), {t: [] for t in tiers}
    for tier in sorted(tiers, reverse=True):
        pool = sorted((c for c in candidates if tier in c["cuts"]),
                      key=lambda c: hashlib.sha256(c["trajectory_id"].encode()).hexdigest())
        for allow_repeat_repo in (False, True):
            repos = {c["repo"] for t in tiers for c in chosen[t]}
            for c in pool:
                if len(chosen[tier]) >= per_tier:
                    break
                if c["instance_id"] in used_tasks or (c["repo"] in repos and not allow_repeat_repo):
                    continue
                chosen[tier].append(c)
                used_tasks.add(c["instance_id"])
                repos.add(c["repo"])
    return chosen


# --------------------------------------------------------------------------------------------- fetch

def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source_url(spec):
    corpus, _, rel = spec.partition(":")
    info = CORPORA.get(corpus)
    path = f"data/{rel}" if corpus == "nebius" else f"data/claudecode/{rel}"
    if info is None or not rel or ".." in rel or not path.endswith(".parquet") or not path.startswith(info["prefix"]):
        raise SystemExit(f"refusing source {spec!r}: only pinned parquet shards of {sorted(CORPORA)} are fetched")
    url = f"https://huggingface.co/datasets/{info['repo']}/resolve/{info['revision']}/{path}"
    return corpus, url, f"{corpus}__{rel.replace('/', '__')}"


def download(url, dest, max_bytes):
    req = urllib.request.Request(url, headers={"User-Agent": "torad-replay-input-preparer/1"})
    part = Path(str(dest) + ".part")
    total = 0
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        for block in iter(lambda: r.read(1 << 20), b""):
            total += len(block)
            if total > max_bytes:
                part.unlink()
                raise SystemExit(f"{url} exceeds --max-bytes-per-file {max_bytes}; refusing bulk download")
            f.write(block)
    part.rename(dest)
    return total


NEBIUS_ALL = ([f"nebius:python_spring2026/train-{i:05d}-of-00037.parquet" for i in range(37)] +
              [f"nebius:multilingual_2026_07/train-{i:05d}-of-00009.parquet" for i in range(9)])


def cmd_fetch(args):
    raw = Path(args.raw_dir)
    if raw.exists() and any(raw.iterdir()):
        raise SystemExit(f"--raw-dir {raw} must be new or empty")
    raw.mkdir(parents=True, exist_ok=True)
    log = []
    budget = args.max_total_bytes
    for spec in (NEBIUS_ALL if args.nebius_all else []) + args.source:
        corpus, url, name = source_url(spec)
        n = download(url, raw / name, min(args.max_bytes_per_file, budget))
        budget -= n
        log.append({"source": spec, "url": url, "file": name, "bytes": n, "sha256": _sha256_file(raw / name),
                    "revision": CORPORA[corpus]["revision"]})
        print(json.dumps(log[-1]), flush=True)
    if args.tokenizer:
        dest = raw / "tokenizer.json"
        download(TOKENIZER_URL, dest, 64 << 20)
        if _sha256_file(dest) != TOKENIZER_SHA256:
            dest.unlink()
            raise SystemExit("tokenizer.json does not match the pinned Inkling-2-Small sha256")
        log.append({"source": "tokenizer", "url": TOKENIZER_URL, "file": "tokenizer.json", "sha256": TOKENIZER_SHA256})
    if args.log:
        Path(args.log).write_text(json.dumps(log, indent=1))


# --------------------------------------------------------------------------------------------- build

def make_counter(tokenizer_path):
    """The consumer's own count: scripts/serve.py count_tokens (Anthropic -> OpenAI messages -> renderer -> tokenizer)."""
    sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT)]
    from tokenizers import Tokenizer
    from torad_tpu.models.inkling2_small.chat import render_inkling2_prompt
    from torad_tpu.api.media import _anthropic_to_openai_messages
    tok = Tokenizer.from_file(str(tokenizer_path))
    if _sha256_file(tokenizer_path) != TOKENIZER_SHA256:
        raise SystemExit("tokenizer.json is not the pinned Inkling-2-Small tokenizer")

    def count(body):
        msgs, tools, effort = _anthropic_to_openai_messages(body)
        prompt = render_inkling2_prompt(msgs, tools=tools, reasoning_effort=effort)
        return len(tok.encode(prompt, add_special_tokens=False).ids)
    return count


def iter_rows(path, min_bytes):
    """Yield (source, shard, row_index, meta, payload) for rows big enough to possibly reach the lowest floor."""
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    name = Path(path).name
    if name.startswith("nebius__"):
        table = pq.ParquetFile(path).read(columns=[
            "trajectory_id", "instance_id", "repo", "programming_language", "scaffold", "model", "trajectory"])
        size = pc.binary_length(table["trajectory"]).to_numpy(zero_copy_only=False)
        keep = np.nonzero(size >= min_bytes)[0]
        meta_cols = ("trajectory_id", "instance_id", "repo", "programming_language", "scaffold", "model")
        for i in keep:
            sub = table.slice(int(i), 1).to_pylist()[0]
            yield "nebius", name, int(i), {k: sub[k] for k in meta_cols}, sub
        return
    table = pq.ParquetFile(path).read(columns=[
        "instance_id", "repo", "license", "language", "trajectory_id", "messages", "tools"])
    messages = table["messages"]
    flat = pc.list_flatten(messages)
    parent = pc.list_parent_indices(messages).to_numpy()
    size = np.zeros(table.num_rows, dtype=np.int64)
    n = pc.fill_null(pc.binary_length(pc.struct_field(flat, "content")), 0).to_numpy(zero_copy_only=False)
    np.add.at(size, parent, n)
    keep = np.nonzero(size >= min_bytes)[0]
    for i in keep:
        sub = table.slice(int(i), 1).to_pylist()[0]
        meta = {k: sub[k] for k in ("trajectory_id", "instance_id", "repo", "license", "language")}
        meta["scaffold"] = "open-swe-claudecode"
        meta["model"] = "qwen38-flash-next" if "flash_next" in name else "qwen38-27b"
        yield "nvidia", name, int(i), meta, sub


def scan(raw_dir, count, tiers, window, stats):
    candidates = []
    min_bytes = int(min(tiers) * PRESCREEN_MIN_BYTES_PER_TOKEN)
    for path in sorted(Path(raw_dir).glob("*.parquet")):
        for source, shard, idx, meta, payload in iter_rows(path, min_bytes):
            stats["prescreened_in"] += 1
            try:
                if source == "nebius":
                    system, tools, messages, extra = convert_nebius(payload)
                else:
                    system, tools, messages, extra = convert_open_swe(payload)
            except Reject as r:
                stats["rejected"][f"convert:{r}:{meta['scaffold']}"] += 1
                continue
            task_text = messages[0]["content"] if messages and isinstance(messages[0]["content"], str) else ""
            cuts = cut_points(messages)
            if not cuts:
                stats["rejected"]["convert:no_cut_points"] += 1
                continue
            reach = count(body_for(system, tools, messages[:cuts[-1] + 1]))
            stats["reach"].append({"scaffold": meta["scaffold"], "model": meta["model"], "instance_id": meta["instance_id"],
                                   "shard": shard, "max_cold_tokens": reach,
                                   "eligible_scaffold": meta["scaffold"] in ELIGIBLE_SCAFFOLDS})
            if reach < min(tiers):
                stats["rejected"]["too_short"] += 1
                continue
            if meta["scaffold"] not in ELIGIBLE_SCAFFOLDS:
                stats["rejected"]["scaffold_not_eligible:" + meta["scaffold"]] += 1
                continue
            if screen_task(task_text, meta["repo"], meta["instance_id"]):
                stats["rejected"]["security_or_credential_task"] += 1
                continue
            found = {}
            for tier in tiers:
                hit = find_cut(system, tools, messages, cuts, tier, count, window)
                if hit is None:
                    continue
                if "overshoot" in hit:
                    stats["rejected"][f"overshoot_window:{tier}"] += 1
                    continue
                if screen_secrets(hit["followup"]):
                    stats["rejected"][f"credential_shaped_text:{tier}"] += 1
                    continue
                found[tier] = hit
            if found:
                candidates.append({**meta, "source": source, "shard": shard, "row": idx, "cuts": found, **extra,
                                   "messages_total": len(messages)})
    return candidates


def git_state():
    def run(*a):
        return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    return {"head": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def cmd_build(args):
    raw, out = Path(args.raw_dir), Path(args.out_dir)
    tokenizer = Path(args.tokenizer or raw / "tokenizer.json")
    out.mkdir(parents=True, exist_ok=False)
    count = make_counter(tokenizer)
    tiers = tuple(args.tiers)
    stats = {"prescreened_in": 0, "rejected": Counter(), "reach": []}
    candidates = scan(raw, count, tiers, args.window, stats)
    chosen = select(candidates, tiers, args.per_tier)
    pairs = []
    for tier in tiers:
        for lane, c in enumerate(chosen[tier]):
            hit = c["cuts"][tier]
            name = f"t{tier}-lane{lane:02d}.json"
            (out / "pairs").mkdir(exist_ok=True)
            data = json.dumps({"cold": hit["cold"], "followup": hit["followup"]}, ensure_ascii=False,
                              separators=(",", ":")).encode("utf-8")
            (out / "pairs" / name).write_bytes(data)
            msgs = hit["cold"]["messages"]
            ids = c.get("truncated_ids") or set()
            results = lambda ms: [b for m in ms if isinstance(m["content"], list) for b in m["content"]
                                  if b["type"] == "tool_result"]
            pairs.append({
                "file": f"pairs/{name}", "tier_floor": tier, "lane": lane, "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "cold_tokens": hit["cold_tokens"], "followup_tokens": hit["followup_tokens"],
                "cold_messages": len(msgs), "followup_messages": len(hit["followup"]["messages"]),
                "cut_message_index": hit["cut"], "trajectory_messages_total": c["messages_total"],
                "source": c["source"], "shard": c["shard"], "row": c["row"], "trajectory_id": c["trajectory_id"],
                "instance_id": c["instance_id"], "repo": c["repo"], "language": c.get("language") or c.get("programming_language"),
                "repo_license": c.get("license"), "scaffold": c["scaffold"], "model": c["model"],
                "followup_exceeds_advertised_context": hit["followup_tokens"] > ADVERTISED_CONTEXT,
                "followup_exceeds_max_context": hit["followup_tokens"] > MAX_CONTEXT,
                "has_tool_declarations": "tools" in hit["cold"], "has_system": "system" in hit["cold"],
                "tool_names": c.get("tool_names") or sorted(t["name"] for t in hit["cold"].get("tools", [])),
                "tool_results_in_cold": len(results(msgs)),
                "source_truncated_tool_results_in_cold": sum(b["tool_use_id"] in ids for b in results(msgs)),
                "think_tag_mentions_in_followup": json.dumps(hit["followup"], ensure_ascii=False).count("<think>"),
            })
    manifest = build_manifest(args, tiers, stats, pairs, raw, tokenizer)
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    (out / "ATTRIBUTION.md").write_text(attribution(manifest))
    (out / "pair-paths.txt").write_text("".join(f"{p['file']}\n" for p in pairs))  # relative to out-dir
    print(json.dumps(manifest["attained"], indent=1))
    cmd_verify(argparse.Namespace(out_dir=str(out), tokenizer=str(tokenizer)), count=count)


def build_manifest(args, tiers, stats, pairs, raw, tokenizer):
    attained = {}
    for tier in tiers:
        rows = [p for p in pairs if p["tier_floor"] == tier]
        toks = [p["cold_tokens"] for p in rows]
        attained[str(tier)] = {
            "requested": args.per_tier, "attained": len(rows), "gap": args.per_tier - len(rows),
            "cold_tokens_min": min(toks, default=None), "cold_tokens_max": max(toks, default=None),
            "followup_tokens_max": max((p["followup_tokens"] for p in rows), default=None),
            "distinct_tasks": len({p["instance_id"] for p in rows}), "distinct_repos": len({p["repo"] for p in rows})}
    best = Counter()
    for r in stats["reach"]:
        for t in tiers:
            if r["max_cold_tokens"] >= t and r["eligible_scaffold"]:
                best[t] += 1
    return {
        "purpose": "replay inputs for 8- and 23-way long-context Messages benchmarks; lanes 0-7 of each tier serve 8-way",
        "generated_with": {"script": "tools/prepare_claude_code_replay_inputs.py",
                           "script_sha256": _sha256_file(Path(__file__)), "git": git_state(),
                           "tiers": list(tiers), "per_tier": args.per_tier, "window": args.window,
                           "eligible_scaffolds": list(ELIGIBLE_SCAFFOLDS),
                           "token_count": "scripts/serve.py count_tokens: _anthropic_to_openai_messages -> "
                                          "render_inkling2_prompt -> Inkling-2-Small tokenizer (add_special_tokens=False)",
                           "tokenizer_sha256": TOKENIZER_SHA256},
        "sources": {k: {kk: CORPORA[k][kk] for kk in ("repo", "revision", "license", "citation")} for k in CORPORA},
        "fetch_log": json.loads(Path(args.fetch_log).read_text()) if getattr(args, "fetch_log", None) else None,
        "raw_files": [{"file": p.name, "bytes": p.stat().st_size, "sha256": _sha256_file(p)}
                      for p in sorted(Path(raw).glob("*.parquet"))],
        "attained": attained,
        "scan": {"rows_prescreened_in": stats["prescreened_in"], "rejected": dict(stats["rejected"]),
                 "eligible_rows_whose_full_history_reaches_floor": {str(t): best[t] for t in tiers},
                 "longest_histories": sorted(stats["reach"], key=lambda r: -r["max_cold_tokens"])[:25]},
        "fidelity": FIDELITY,
        "pairs": pairs,
    }


FIDELITY = [
    "Replay, not the exact original wire: each cold body is a real prefix of one real trajectory, converted to the "
    "Anthropic Messages shape, and re-rendered with this repo's Inkling renderer/tokenizer (not the source model's).",
    "Filtering/truncation: a history is cut at a real tool-result turn (the earliest one reaching the tier floor); "
    "everything after it is dropped. The followup is that history plus the trajectory's own next assistant turn and "
    "its tool results. Nothing is padded, duplicated, invented or concatenated.",
    "Dropped from the source: reasoning/thinking text, patches, evaluation metadata, non-message events. Parallel "
    "tool results are merged into one user turn (Messages shape); Open-SWE tool results are matched to calls by position "
    "because the source has no tool_call_id on tool messages.",
    "Open-SWE-Traces (nvidia) bodies carry the source's real system text and tool declarations, which are the Claude "
    "Agent SDK harness's small set (Bash/Edit/Read), not the full hidden production Claude Code prompt/tool set.",
    "nebius bodies carry no tool declarations (the corpus has none) and a system prompt only where the source records "
    "one (swelike: exact rendered; claude-code: only the appended CLI text). Tool results over 64 KB were already "
    "head/tail-truncated by the source. Failed tool calls use the source's normalized error text.",
    "Models that produced the source trajectories are not Claude; assistant text/tool choices are theirs.",
]


def attribution(m):
    lines = ["# Attribution", "",
             "These replay inputs are derived from public datasets licensed CC BY 4.0 "
             "(https://creativecommons.org/licenses/by/4.0/).", ""]
    for key, s in m["sources"].items():
        used = sorted({p["shard"] for p in m["pairs"] if p["source"] == key})
        lines += [f"- {s['repo']} @ {s['revision']}: {s['citation']}. Shards used: {', '.join(used) or 'none'}."]
    lines += ["", "Changes made (CC BY 4.0 section 3(a)(1)(B)): trajectories were converted to the Anthropic Messages "
              "request shape, reasoning text was removed, histories were cut at a tool-result turn, and tool results were "
              "merged per turn. The underlying repositories keep their own licenses (see `repo_license` and the source "
              "dataset notices). No endorsement by the dataset authors is implied.", "", "Fidelity notes:"]
    lines += [f"- {x}" for x in m["fidelity"]]
    return "\n".join(lines) + "\n"


def cmd_verify(args, count=None):
    """Re-read what was written and check it the way the consumer will."""
    sys.path.insert(0, str(REPO_ROOT))
    from benchmarks.claude_code_workload import load_pair
    out = Path(args.out_dir)
    manifest = json.loads((out / "MANIFEST.json").read_text())
    count = count or make_counter(Path(args.tokenizer))
    tiers = sorted(int(t) for t in manifest["attained"])
    seen_tasks, seen_hist = set(), set()
    for p in manifest["pairs"]:
        path = out / p["file"]
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == p["sha256"], p["file"]
        cold, follow = load_pair(path)
        n = count(cold)
        assert n == p["cold_tokens"] and count(follow) == p["followup_tokens"], p["file"]
        floor = p["tier_floor"]
        top = [t for t in tiers if t <= n][-1]
        assert top == floor, f"{p['file']}: {n} tokens bins to {top}, not {floor}"
        assert p["instance_id"] not in seen_tasks, "task reused"
        seen_tasks.add(p["instance_id"])
        h = hashlib.sha256(json.dumps([cold.get("system"), cold.get("tools"), cold["messages"]], sort_keys=True,
                                      ensure_ascii=False, separators=(",", ":")).encode()).digest()
        assert h not in seen_hist, "duplicate cold history"
        seen_hist.add(h)
        assert cold["messages"][-1]["role"] == "user" and follow["messages"][-1]["role"] == "user"
        assert len(follow["messages"]) == len(cold["messages"]) + 2
    print(f"verified {len(manifest['pairs'])} pairs: counts, tier binning, consumer load_pair, unique tasks/histories")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--raw-dir", required=True, help="must be new or empty")
    f.add_argument("--source", action="append", default=[], metavar="nebius:python_spring2026/train-00003-of-00037.parquet "
                   "| nvidia:qwen38_flash_next/swe-rebench-v2/train-00005-of-00008.parquet")
    f.add_argument("--nebius-all", action="store_true", help="every shard of both nebius configs (~0.7 GB in total)")
    f.add_argument("--tokenizer", action="store_true", help="also fetch the pinned Inkling-2-Small tokenizer.json")
    f.add_argument("--max-bytes-per-file", type=int, default=400_000_000)
    f.add_argument("--max-total-bytes", type=int, default=1_500_000_000)
    f.add_argument("--log")
    b = sub.add_parser("build")
    b.add_argument("--raw-dir", required=True)
    b.add_argument("--out-dir", required=True, help="must not exist")
    b.add_argument("--tokenizer")
    b.add_argument("--fetch-log", help="the --log written by fetch; embedded in the manifest")
    b.add_argument("--tiers", type=int, nargs="+", default=list(TIERS))
    b.add_argument("--per-tier", type=int, default=DEFAULT_PER_TIER)
    b.add_argument("--window", type=float, default=DEFAULT_WINDOW)
    v = sub.add_parser("verify")
    v.add_argument("--out-dir", required=True)
    v.add_argument("--tokenizer", required=True)
    args = p.parse_args(argv)
    {"fetch": cmd_fetch, "build": cmd_build, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    main()
