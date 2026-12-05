#!/usr/bin/env python3
"""Supplement for the replay inputs: more 280K / 380K pairs from Open-SWE-Traces without downloading whole shards.

Why: the first 36 pairs (scripts/claude_code_replay_inputs/MANIFEST.json) are reserved and immutable. The 280K and
380K tiers are short, and the only source with more long histories is the Open-SWE-Traces claude-code split, whose
shards are one 300 MB row group each. This script reads each shard's parquet footer and its tiny message-role column
over HTTP range requests, keeps only the shards and rows that can reach a tier, and range-reads just the columns a
replay needs (never the reasoning text, patches or metadata). Nothing outside the pinned public dataset is read, and
nothing is synthesized: whatever this cannot reach is reported as a gap.

    survey   list the claude-code shards, read footers + role columns, write survey.json (a few MB of transfer)
    extract  range-read the chosen shards' needed columns, keep only candidate rows, write a raw parquet per shard
    build    cut pairs from the raw rows (same cutter, counter and screens as the first run), excluding every task and
             cold history already in the reserved set; write pairs + MANIFEST.json under a new directory
Run as `python -I` (corpus bytes are only parsed, never executed).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from scripts import prepare_claude_code_replay_inputs as prep  # noqa: E402  (trusted repo code, same cutter/counter)

CORPUS = prep.CORPORA["nvidia"]
API_TREE = (f"https://huggingface.co/api/datasets/{CORPUS['repo']}/tree/{CORPUS['revision']}/data/claudecode"
            "?recursive=true")
MAX_CONTEXT = 442_368  # limits for labelling this supplement (the coordinator's values)
ADVERTISED_CONTEXT = 409_600
READ_COLUMNS = ["instance_id", "repo", "license", "language", "trajectory_id", "messages", "tools"]
# Leaves of `messages` a replay needs; reasoning_content (about 40% of the bytes) is never requested.
MESSAGE_LEAVES = ["messages.list.element.role", "messages.list.element.content",
                  "messages.list.element.tool_calls.list.element.function.arguments",
                  "messages.list.element.tool_calls.list.element.function.name",
                  "messages.list.element.tool_calls.list.element.id",
                  "messages.list.element.tool_calls.list.element.type"]


class RangeFile(io.RawIOBase):
    """Read-only seekable view of a public HTTPS file through Range requests; counts every byte transferred."""

    BLOCK = 256 * 1024

    def __init__(self, url, max_bytes):
        self.url, self.max_bytes, self.pos, self.transferred = url, max_bytes, 0, 0
        self._block = (0, b"")
        first = self._get(0, 1)
        self.size = int(self._total)

    def _get(self, start, end):
        if self.transferred + (end - start) > self.max_bytes:
            raise SystemExit(f"byte budget {self.max_bytes} would be exceeded reading {self.url}")
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}",
                                                        "User-Agent": "torad-replay-input-preparer/1"})
        with urllib.request.urlopen(req, timeout=120) as r:
            if r.status != 206:
                raise SystemExit(f"{self.url}: server ignored Range (status {r.status})")
            self._total = r.headers["Content-Range"].rsplit("/", 1)[1]
            data = r.read()
        self.transferred += len(data)
        return data

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        start, length = self.pos, end - self.pos
        b0, blob = self._block
        if b0 <= start and end <= b0 + len(blob):
            data = blob[start - b0:end - b0]
        elif length < self.BLOCK:  # small reads (footers, page headers) ride on one block
            stop = min(self.size, start + self.BLOCK)
            blob = self._get(start, stop)
            self._block = (start, blob)
            data = blob[:length]
        else:
            data = self._get(start, end)
        self.pos = end
        return data

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)


def list_shards():
    with urllib.request.urlopen(urllib.request.Request(API_TREE, headers={"User-Agent": "torad-replay-input-preparer/1"}),
                                timeout=60) as r:
        tree = json.load(r)
    return sorted((x["path"], x["size"]) for x in tree if x["type"] == "file" and x["path"].endswith(".parquet"))


def shard_url(path):
    return f"https://huggingface.co/datasets/{CORPUS['repo']}/resolve/{CORPUS['revision']}/{path}"


def message_counts(pf):
    """Messages per row from the role column alone (dictionary-encoded, tens of KB)."""
    import pyarrow.compute as pc
    table = pf.read(columns=["messages.list.element.role"])
    return pc.list_value_length(table["messages"]).to_numpy()


def cmd_survey(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    import pyarrow.parquet as pq
    thresholds = (150, 200, 300, 400, 500, 600)
    rows, total = [], 0
    for path, size in list_shards():
        rf = RangeFile(shard_url(path), args.max_bytes_per_shard)
        pf = pq.ParquetFile(rf)
        md = pf.metadata
        rg = md.row_group(0)
        cols = {rg.column(i).path_in_schema: rg.column(i) for i in range(rg.num_columns)}
        counts = message_counts(pf)
        total += rf.transferred
        rows.append({
            "path": path, "file_bytes": size, "rows": md.num_rows, "row_groups": md.num_row_groups,
            "content_compressed": cols["messages.list.element.content"].total_compressed_size,
            "content_uncompressed": cols["messages.list.element.content"].total_uncompressed_size,
            "has_offset_index": bool(cols["messages.list.element.content"].has_offset_index),
            "messages_total": int(counts.sum()), "messages_max": int(counts.max()),
            "rows_with_messages_at_least": {str(t): int((counts >= t).sum()) for t in thresholds},
            "survey_bytes": rf.transferred})
        print(json.dumps(rows[-1]), flush=True)
    (out / "survey.json").write_text(json.dumps({"corpus": CORPUS["repo"], "revision": CORPUS["revision"],
                                                 "survey_bytes_total": total, "shards": rows}, indent=1))
    print("survey transferred", total, "bytes for", len(rows), "shards")


ALREADY_SCANNED = {  # shards the first run read whole; their qualifying rows are either reserved or rejected
    "data/claudecode/qwen38_flash_next/swe-rebench-v2/train-00005-of-00008.parquet",
    "data/claudecode/qwen38_flash_next/scale-swe/train-00000-of-00007.parquet",
    "data/claudecode/qwen38_27b/swe-rebench-v2/train-00000-of-00008.parquet"}


def raw_name(path):
    return "nvidia__" + path[len("data/claudecode/"):].replace("/", "__")


def rank_shards(survey, skip, n):
    """Cheapest-first by expected long rows: rows with >=400 (and >=500) messages per compressed byte read."""
    def score(s):
        r = s["rows_with_messages_at_least"]
        return (r["400"] + 2 * r["500"]) / s["content_compressed"]
    pool = [s for s in survey["shards"] if s["path"] not in skip]
    return [s["path"] for s in sorted(pool, key=score, reverse=True)[:n]]


def cmd_extract(args):
    import numpy as np
    import pyarrow.parquet as pq
    raw = Path(args.raw_dir)
    logfile = Path(str(raw) + ".extract-log.json")
    if raw.exists() and any(raw.iterdir()) and not args.append:
        raise SystemExit(f"--raw-dir {raw} must be new or empty (or pass --append to add shards to this extraction)")
    raw.mkdir(parents=True, exist_ok=True)
    earlier = json.loads(logfile.read_text()) if args.append and logfile.exists() else []
    survey = json.loads(Path(args.survey).read_text())
    done = {x["path"] for x in earlier}
    paths = list(args.shard) or rank_shards(survey, ALREADY_SCANNED | set(args.skip) | done, args.auto)
    budget, log = args.max_total_bytes, []
    for path in paths:
        if path in ALREADY_SCANNED or not path.startswith(CORPUS["prefix"]) or ".." in path:
            raise SystemExit(f"refusing {path}")
        rf = RangeFile(shard_url(path), min(args.max_bytes_per_shard, budget))
        pf = pq.ParquetFile(rf)
        counts = message_counts(pf)
        keep = np.nonzero(counts >= args.min_messages)[0]
        table = pf.read(columns=[c for c in READ_COLUMNS if c != "messages"] + MESSAGE_LEAVES)
        sub = table.take(keep)
        out = raw / raw_name(path)
        pq.write_table(sub, out, compression="zstd")
        budget -= rf.transferred
        log.append({"path": path, "rows": int(table.num_rows), "rows_kept": int(len(keep)),
                    "min_messages": args.min_messages, "bytes_transferred": rf.transferred,
                    "file": out.name, "kept_file_bytes": out.stat().st_size,
                    "kept_file_sha256": prep._sha256_file(out)})
        print(json.dumps(log[-1]), flush=True)
    logfile.write_text(json.dumps(earlier + log, indent=1))
    print("transferred", sum(x["bytes_transferred"] for x in log), "bytes for", len(log), "shards;",
          "total so far", sum(x["bytes_transferred"] for x in earlier + log))


# --------------------------------------------------------------------------------------------- build

def history_digest(body):
    return hashlib.sha256(json.dumps([body.get("system"), body.get("tools"), body["messages"]], sort_keys=True,
                                     ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def select_staged(candidates, stages, reserved_repos):
    """stages: [(tier, how_many)] filled in order. One pair per task. Tasks of repos not yet used come first, then
    repos used once, and only then repos already used twice or more (counting the reserved set), so one project
    never dominates a tier when others are available."""
    used, per_repo, chosen = set(), Counter(reserved_repos), []
    for tier, want in stages:
        # rows that also reach a higher tier are kept for it when others can fill this stage
        pool = sorted((c for c in candidates if tier in c["cuts"]),
                      key=lambda c: (sum(t > tier for t in c["cuts"]),
                                     hashlib.sha256(c["trajectory_id"].encode()).hexdigest()))
        got = 0
        for limit in (0, 1, 10 ** 9):
            for c in pool:
                if got >= want:
                    break
                if c["instance_id"] in used or per_repo[c["repo"]] > limit:
                    continue
                chosen.append((tier, c))
                used.add(c["instance_id"])
                per_repo[c["repo"]] += 1
                got += 1
    return chosen


def cmd_build(args):
    reserved_dir = Path(args.reserved_dir)
    reserved = json.loads((reserved_dir / "MANIFEST.json").read_text())
    reserved_tasks = {p["instance_id"] for p in reserved["pairs"]}
    reserved_hist = set()
    for p in reserved["pairs"]:
        reserved_hist.add(history_digest(json.loads((reserved_dir / p["file"]).read_text())["cold"]))
    raw, out = Path(args.raw_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    tiers = (280_000, 380_000)
    count = prep.make_counter(Path(args.tokenizer))
    stats = {"prescreened_in": 0, "rejected": Counter(), "reach": []}
    cands = prep.scan(raw, count, tiers, args.window, stats)
    cands = [c for c in cands if c["instance_id"] not in reserved_tasks]
    have = Counter(p["tier_floor"] for p in reserved["pairs"])
    # coordinator order: six more 380K (to 8 lanes), twelve 280K (to 23), then the rest of 380K (to 23)
    stages = [(380_000, 8 - have[380_000]), (280_000, 23 - have[280_000]), (380_000, 23 - 8)]
    picks = select_staged(cands, stages, [p["repo"] for p in reserved["pairs"]])
    lanes, pairs = dict(have), []
    (out / "pairs").mkdir()
    for tier, c in picks:
        hit = c["cuts"][tier]
        if history_digest(hit["cold"]) in reserved_hist:
            raise SystemExit("cold history already reserved")
        lane = lanes[tier]
        lanes[tier] += 1
        name = f"t{tier}-lane{lane:02d}.json"
        data = json.dumps({"cold": hit["cold"], "followup": hit["followup"]}, ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8")
        (out / "pairs" / name).write_bytes(data)
        msgs = hit["cold"]["messages"]
        pairs.append({
            "file": f"pairs/{name}", "tier_floor": tier, "lane": lane, "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "cold_tokens": hit["cold_tokens"],
            "followup_tokens": hit["followup_tokens"], "cold_messages": len(msgs),
            "followup_messages": len(hit["followup"]["messages"]), "cut_message_index": hit["cut"],
            "trajectory_messages_total": c["messages_total"], "source": c["source"], "shard": c["shard"],
            "row": c["row"], "trajectory_id": c["trajectory_id"], "instance_id": c["instance_id"], "repo": c["repo"],
            "language": c.get("language"), "repo_license": c.get("license"), "scaffold": c["scaffold"],
            "model": c["model"], "has_tool_declarations": True, "has_system": "system" in hit["cold"],
            "tool_names": sorted(t["name"] for t in hit["cold"].get("tools", [])),
            "followup_exceeds_advertised_context": hit["followup_tokens"] > ADVERTISED_CONTEXT,
            "followup_exceeds_max_context": hit["followup_tokens"] > MAX_CONTEXT})
    repo_use = Counter([p["repo"] for p in reserved["pairs"]] + [p["repo"] for p in pairs])
    extract_log = Path(str(raw) + ".extract-log.json")
    attained = {}
    for tier in tiers:
        rows = [p for p in pairs if p["tier_floor"] == tier]
        toks = [p["cold_tokens"] for p in rows]
        attained[str(tier)] = {
            "reserved_lanes": have[tier], "supplement_lanes": len(rows), "lanes_after_merge": have[tier] + len(rows),
            "target_lanes": 23, "gap_after_merge": 23 - have[tier] - len(rows),
            "lanes_needed_for_8_way": max(0, 8 - have[tier] - len(rows)),
            "cold_tokens_min": min(toks, default=None), "cold_tokens_max": max(toks, default=None)}
    manifest = {
        "purpose": "supplement to the reserved 36 pairs; lane numbers continue the reserved ones, nothing is renamed",
        "limits": {"max_context": MAX_CONTEXT, "advertised_context": ADVERTISED_CONTEXT},
        "reserved_set": {"manifest_sha256": prep._sha256_file(reserved_dir / "MANIFEST.json"),
                         "pairs": len(reserved["pairs"]),
                         "relabelled_with_these_limits": {p["file"]: {
                             "followup_tokens": p["followup_tokens"],
                             "exceeds_advertised": p["followup_tokens"] > ADVERTISED_CONTEXT,
                             "exceeds_max": p["followup_tokens"] > MAX_CONTEXT} for p in reserved["pairs"]}},
        "generated_with": {"script": "scripts/prepare_claude_code_replay_supplement.py",
                           "script_sha256": prep._sha256_file(Path(__file__)),
                           "preparer_sha256": prep._sha256_file(Path(prep.__file__)), "window": args.window,
                           "tokenizer_sha256": prep.TOKENIZER_SHA256,
                           "token_count": "same as the reserved run (serve.py count_tokens)"},
        "sources": {"nvidia": {k: CORPUS[k] for k in ("repo", "revision", "license", "citation")}},
        "extract_log": json.loads(extract_log.read_text()) if extract_log.exists() else None,
        "attained": attained,
        "merged_set": {"pairs": len(reserved["pairs"]) + len(pairs), "distinct_tasks": len(reserved_tasks) + len(pairs),
                       "distinct_repos": len(repo_use), "most_pairs_from_one_repo": max(repo_use.values())},
        "scan": {"rows_prescreened_in": stats["prescreened_in"], "rejected": dict(stats["rejected"]),
                 "eligible_rows_reaching_floor": {str(t): sum(1 for r in stats["reach"] if r["max_cold_tokens"] >= t)
                                                  for t in tiers},
                 "candidate_tasks_after_excluding_reserved": {str(t): sum(1 for c in cands if t in c["cuts"])
                                                              for t in tiers}},
        "fidelity": prep.FIDELITY, "pairs": pairs}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    (out / "ATTRIBUTION.md").write_text(prep.attribution(manifest))
    (out / "pair-paths.txt").write_text("".join(f"{p['file']}\n" for p in pairs))
    print(json.dumps(attained, indent=1))
    verify_supplement(out, reserved_dir, count)


def verify_supplement(out, reserved_dir, count):
    reserved = json.loads((Path(reserved_dir) / "MANIFEST.json").read_text())
    manifest = json.loads((out / "MANIFEST.json").read_text())
    r_tasks = {p["instance_id"] for p in reserved["pairs"]}
    r_hist = {history_digest(json.loads((Path(reserved_dir) / p["file"]).read_text())["cold"]) for p in reserved["pairs"]}
    r_files = {Path(p["file"]).name for p in reserved["pairs"]}
    for p in manifest["pairs"]:
        cold = json.loads((out / p["file"]).read_text())["cold"]
        assert p["instance_id"] not in r_tasks and history_digest(cold) not in r_hist, p["file"]
        assert Path(p["file"]).name not in r_files, p["file"]
    prep.cmd_verify(argparse.Namespace(out_dir=str(out), tokenizer=None), count=count)
    print("supplement disjoint from the reserved set (task ids, cold histories, file names)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("survey")
    s.add_argument("--out", required=True, help="new directory")
    s.add_argument("--max-bytes-per-shard", type=int, default=16_000_000)
    e = sub.add_parser("extract")
    e.add_argument("--survey", required=True)
    e.add_argument("--raw-dir", required=True, help="new or empty")
    e.add_argument("--shard", action="append", default=[], help="data/claudecode/... path (default: --auto best)")
    e.add_argument("--skip", action="append", default=[], help="shards already extracted")
    e.add_argument("--append", action="store_true", help="add shards to an earlier extraction in the same raw dir")
    e.add_argument("--auto", type=int, default=4)
    e.add_argument("--min-messages", type=int, default=200)
    e.add_argument("--max-bytes-per-shard", type=int, default=220_000_000)
    e.add_argument("--max-total-bytes", type=int, default=1_000_000_000)
    b = sub.add_parser("build")
    b.add_argument("--raw-dir", required=True)
    b.add_argument("--tokenizer", required=True)
    b.add_argument("--reserved-dir", required=True, help="the first run's output dir (manifest + pairs, read only)")
    b.add_argument("--out-dir", required=True, help="must not exist")
    b.add_argument("--window", type=float, default=prep.DEFAULT_WINDOW)
    args = p.parse_args(argv)
    {"survey": cmd_survey, "extract": cmd_extract, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
