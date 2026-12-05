"""Count reusable full KV pages across compaction guards; public data is read, never executed.

Run with python -I <this file> <directory of the pinned Parquet shards and tokenizer.json>.
Requires the replay preparer's dependencies and the baseline commit in the local Git repo.
Only the compaction instruction is synthetic. No summaries or TPU timings are generated.
"""
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tokenizers import Tokenizer
import pyarrow.parquet as pq
from scripts import prepare_claude_code_replay_inputs as corpus
from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
from models.inkling2_small.serving.chat_format import render_inkling2_prompt
from models.inkling2_small.serving.compaction_guard import (
    DEFAULT_COMPACTION_OUTPUT_RESERVE, fit_compaction_messages_to_budget,
)
from models.inkling2_small.serving.http_app import _anthropic_to_openai_messages

BASE = "3300688646b56881838f821ea5bab54ffc33381b"
GUARD = "models/inkling2_small/serving/compaction_guard.py"
MAX_CONTEXT = 442_368
BUDGET = MAX_CONTEXT - DEFAULT_COMPACTION_OUTPUT_RESERVE
INSTRUCTION = {"role": "user", "content": "Your task is to create a detailed summary of this conversation."}


def source_row(path, index, columns):
    pf = pq.ParquetFile(path)
    for group in range(pf.num_row_groups):
        size = pf.metadata.row_group(group).num_rows
        if index >= size:
            index -= size
            continue
        for batch in pf.iter_batches(batch_size=32, row_groups=[group], columns=columns):
            if index < len(batch):
                return batch.slice(index, 1).to_pylist()[0]
            index -= len(batch)
    raise IndexError("pinned row not found")


def main(raw):
    manifest = json.loads((ROOT / "scripts/claude_code_replay_inputs/MANIFEST.json").read_bytes())
    tk_file = raw / "tokenizer.json"
    if hashlib.sha256(tk_file.read_bytes()).hexdigest() != corpus.TOKENIZER_SHA256:
        raise ValueError("tokenizer digest differs from replay manifest")
    tk = Tokenizer.from_file(str(tk_file))
    with tempfile.TemporaryDirectory() as tmp:
        baseline = Path(tmp) / "baseline_guard.py"
        baseline.write_bytes(subprocess.check_output(["git", "show", BASE + ":" + GUARD], cwd=ROOT))
        before = runpy.run_path(str(baseline))["fit_compaction_messages_to_budget"]
    rows = []
    for entry in manifest["pairs"]:
        if entry["tier_floor"] != 380_000:
            continue
        nebius = entry["source"] == "nebius"
        obj = source_row(raw / entry["shard"], entry["row"],
                         ["trajectory", "instance_id"] if nebius else ["messages", "tools", "instance_id"])
        if obj["instance_id"] != entry["instance_id"]:
            raise ValueError("row identity differs from manifest")
        conv = corpus.convert_nebius if nebius else corpus.convert_open_swe
        system, tools, messages, _ = conv(obj)
        # Use only genuine completed tool groups, never grow a prompt by repeating or padding.
        cuts = [i for i in corpus.cut_points(messages) if i >= entry["cut_message_index"]]
        def normalized(i):
            return _anthropic_to_openai_messages(corpus.body_for(system, tools, messages[:i + 1]))
        def encode(ms, decls, effort):
            return tk.encode(render_inkling2_prompt(ms, tools=decls, reasoning_effort=effort),
                             add_special_tokens=False).ids
        def length(i):
            ms, decls, effort = normalized(i)
            return len(encode([*ms, INSTRUCTION], decls, effort))
        index = bisect_right(cuts, BUDGET, key=length)
        row = {"source_pair": entry["file"], "source_row": entry["row"]}
        if index == len(cuts):
            rows.append({**row, "skipped": "trajectory never crossed the reserve"})
            continue
        end = cuts[index]
        ms, decls, effort = normalized(end)
        if corpus.screen_secrets(ms):
            rows.append({**row, "skipped": "screened out"})
            continue
        def enc(turns):
            return encode(turns, decls, effort)
        prior = enc(ms)
        if len(prior) > MAX_CONTEXT:
            rows.append({**row, "skipped": "prior turn would not fit physical context"})
            continue
        row.update(cut_message_index=end, prior_input_tokens=len(prior))
        for label, guard in [("baseline", before), ("candidate", fit_compaction_messages_to_budget)]:
            result = guard([*ms, INSTRUCTION], encode_fn=enc, max_context=MAX_CONTEXT)
            if not result.is_compaction or not result.trimmed_messages or len(result.prompt_tokens) > BUDGET:
                raise ValueError("guard failed to produce an in-budget compaction")
            common = next((i for i, (a, b) in enumerate(zip(prior, result.prompt_tokens)) if a != b),
                          min(len(prior), len(result.prompt_tokens)))
            pages = common // BLOCKSPEC_PAGE_SIZE * BLOCKSPEC_PAGE_SIZE
            row["original_compaction_tokens"] = result.original_tokens
            row[label] = {"trimmed_messages": result.trimmed_messages, "fitted_tokens": len(result.prompt_tokens),
                          "common_tokens": common, "reusable_full_page_tokens_if_parked": pages,
                          "remaining_tokens_if_parked": len(result.prompt_tokens) - pages}
        rows.append(row)
    print(json.dumps({"baseline_commit": BASE, "max_context": MAX_CONTEXT, "input_budget": BUDGET,
                      "page_tokens": BLOCKSPEC_PAGE_SIZE, "rows": rows}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
