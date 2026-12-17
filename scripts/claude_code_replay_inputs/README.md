# Historical HTTP replay inputs (not Claude Code acceptance)

These archived HTTP bodies are not a benchmark to run. The
[real Claude Code workflow](../../CONTRIBUTING.md#long-context-claude-code-acceptance)
can use the pinned NVIDIA entries as quoted public input in a fresh native client.
It selects only a contiguous prefix of recorded messages, not the old HTTP request,
tools, system prompt, or repeated follow-up. Historical token counts are not live evidence.

`tools/prepare_claude_code_replay_inputs.py` builds `{"cold": body, "followup": body}` files for
`benchmarks/claude_code_workload.py::load_pair`. Each file is one independent public
coding task: `cold` is a real prefix of its trajectory ending on a tool-result turn, and `followup` is that prefix
plus the trajectory's own next assistant turn and its tool results. No history is padded, duplicated, or spliced
to another task. The wire-format conversions are listed below. `MANIFEST.json` has the provenance and the counts actually attained;
`ATTRIBUTION.md` has the CC BY 4.0 notices. The pairs themselves are not checked in (about 53 MB, disposable).

## Attained (run of 2026-12-04, window = floor to floor+4%)

| tier floor | asked | attained | cold tokens | notes |
|---|---|---|---|---|
| 200000 | 23 | 23 | 200052-205111 | 23 distinct tasks, 23 distinct repos |
| 280000 | 23 | 11 | 280015-283217 | gap 12 |
| 380000 | 23 | 2 | 380044-391009 | gap 21; both fit the measured 442368-token deployment, not the original manifest’s 327680-token reference |

Why the gaps: the 46 nebius shards (the whole dataset) and 3 of about 60 Open-SWE-Traces claude-code shards
were scanned (1.55 GB raw). Of 4057 rows big enough to matter, 110 reach 200K, 21 reach 280K and 3 reach 380K,
and each task may be used once. More 280K/380K pairs only come from scanning more Open-SWE shards (about 300 MB
each, roughly two pairs at 280K or above per shard); that was not done to stay clear of bulk downloading.

## Reproduce

```sh
# on a Mac, via on-mac; raw dir must be new or empty; python -I because the data is untrusted
RAW=/tmp/torad-replay-raw-NEW
python3 -I tools/prepare_claude_code_replay_inputs.py fetch --raw-dir $RAW --log $RAW.fetch-log.json --tokenizer \
  --nebius-all \
  --source nvidia:qwen38_flash_next/swe-rebench-v2/train-00005-of-00008.parquet \
  --source nvidia:qwen38_flash_next/scale-swe/train-00000-of-00007.parquet \
  --source nvidia:qwen38_27b/swe-rebench-v2/train-00000-of-00008.parquet
uv run --no-project --python 3.12 --with fastapi --with httpx --with jax --with numpy --with Pillow \
  --with pypdfium2 --with pyyaml --with scipy --with "tokenizers>=0.20,<1.0" --with ml-dtypes --with pyarrow \
  python -I tools/prepare_claude_code_replay_inputs.py build --raw-dir $RAW --tokenizer $RAW/tokenizer.json \
  --fetch-log $RAW.fetch-log.json --out-dir /tmp/torad-replay-pairs-NEW
```

The build counts tokens with the same function as `scripts/serve.py` (`_anthropic_to_openai_messages`,
`render_inkling2_prompt`, the pinned Inkling-2-Small tokenizer) and re-verifies every written pair through
`load_pair` and the consumer's floor binning. A second build from the same raw files wrote byte-identical pairs.
`generated_with.git` in the manifest is the throwaway snapshot commit `on-mac` makes, not a branch commit; use
`script_sha256`.

## What is not the exact original wire

- Replay: a real prefix of one trajectory, converted to the Messages shape, rendered and counted with this repo's
  Inkling renderer and tokenizer (not the source model's), cut at the earliest tool-result turn at or above the floor.
- Dropped: reasoning/thinking, patches, evaluation metadata, non-message events. Parallel tool results are merged into
  one user turn.
- Open-SWE-Traces pairs (nvidia, Qwen models) carry the source's real system text and tool declarations, which are the
  small Claude Agent SDK set (Bash, Edit, Read), not the hidden production Claude Code prompt and tools.
- nebius pairs (swelike, swelike-py and codex scaffolds; no nebius claude-code CLI run was selected) carry no
  tool declarations because the corpus has none, and a system prompt only where one is recorded. Their tool results
  over 64 KB were already head/tail-truncated by the source (counted per pair in the manifest), and failed calls
  carry the corpus's normalized error text. Cursor and Junie runs are excluded (structured protocol results).
- Excluded whole, never redacted: tasks that look security or credential related (14) and histories containing
  credential-shaped strings (2); trajectories whose tool calls cannot be matched to results (nebius rows with
  malformed calls) are rejected, not repaired.

## Supplement (2026-12-04): more 280K / 380K lanes, reserved set untouched

`tools/prepare_claude_code_replay_supplement.py` adds pairs without renaming or changing any reserved one.
Lane numbers continue the reserved ones (`t280000-lane11..22`, `t380000-lane02..09`); no task id, cold history or file
name is shared with the reserved 36 (checked in the build). Limits used for labelling: max_context 442368, advertised
409600; no pair exceeds either (largest follow-up 384331 in the supplement, 391308 across both sets).

| tier | reserved | supplement | merged lanes | still missing for 23 |
|---|---|---|---|---|
| 280000 | 11 | 12 | 23 | 0 |
| 380000 | 2 | 8 | 10 | 13 (8-way is covered) |

How the rows were selected (evidence in `SUPPLEMENT_SURVEY.json`, `SUPPLEMENT_MANIFEST.json`):
- The source cannot select rows directly. All 57 claude-code shards are a single 300 MB row group with no page index,
  there is no per-row length column, and the dataset viewer refuses row reads ("Scan size limit exceeded ... Parquet
  files contain a page index to enable random access ... otherwise use smaller row-group sizes").
- What can be read cheaply is each shard's footer and message-role column (0.33 MB per shard, 18.7 MB for all 57).
  Message count ranks shards by how many 400+ message rows they hold per byte; the needed columns of the best shards
  were then range-read (never reasoning text, patches or metadata) and only rows with 200+ messages were kept.
- 14 shards, 1.84 GB transferred (a whole-shard download would have been about 3.9 GB); 3006 candidate rows kept.
  Marginal yield fell as the best shards ran out: 4 shards gave 5 of the 380K lanes, the next 5 gave 2 more, the last
  5 gave 1. Filling 13 more 380K lanes would cost several GB more, so it was not attempted.
- 56 merged pairs are 56 distinct tasks in 44 repos, but one repo (jackdewinter/pymarkdown) supplies 8 of them
  (distinct issues, same project) because the qualifying tasks ran out; fresh repos were always preferred first.
- Same fidelity notes as above; every supplement pair is Open-SWE-Traces (Qwen models, the small Bash/Edit/Read tool
  set). All Open-SWE pairs begin with the same tool declarations, so lanes share that leading prefix, as real harness
  requests would.

```sh
RAW=/tmp/torad-replay-supp-raw-NEW   # new directory
python3 -I tools/prepare_claude_code_replay_supplement.py survey --out /tmp/torad-replay-supp-survey-NEW
python3 -I tools/prepare_claude_code_replay_supplement.py extract --survey /tmp/torad-replay-supp-survey-NEW/survey.json --raw-dir $RAW --auto 4
# repeat with --append --auto 5 twice, then build with the same uv environment as above:
python -I tools/prepare_claude_code_replay_supplement.py build --raw-dir $RAW --tokenizer TOKENIZER.json \
  --reserved-dir RESERVED_DIR --out-dir /tmp/torad-replay-supp-pairs-NEW
```
