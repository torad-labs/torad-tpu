# Attribution

These replay inputs are derived from public datasets licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

- nvidia/Open-SWE-Traces @ 4fa4c2ae9afc6b397bc50391d43450c79993c138: Ahmad, Ludwig, Majumdar, Ginsburg, OPEN-SWE-TRACES (Findings of EMNLP 2026); nvidia/Open-SWE-Traces. Shards used: nvidia__qwen38_27b__scale-swe__train-00001-of-00007.parquet, nvidia__qwen38_27b__scale-swe__train-00002-of-00007.parquet, nvidia__qwen38_27b__scale-swe__train-00003-of-00007.parquet, nvidia__qwen38_27b__scale-swe__train-00005-of-00007.parquet, nvidia__qwen38_27b__swe-rebench-v2__train-00002-of-00008.parquet, nvidia__qwen38_27b__swe-rebench-v2__train-00004-of-00008.parquet, nvidia__qwen38_27b__swe-rebench-v2__train-00005-of-00008.parquet, nvidia__qwen38_flash_next__scale-swe__train-00003-of-00007.parquet, nvidia__qwen38_flash_next__scale-swe__train-00004-of-00007.parquet.

Changes made (CC BY 4.0 section 3(a)(1)(B)): trajectories were converted to the Anthropic Messages request shape, reasoning text was removed, histories were cut at a tool-result turn, and tool results were merged per turn. The underlying repositories keep their own licenses (see `repo_license` and the source dataset notices). No endorsement by the dataset authors is implied.

Fidelity notes:
- Replay, not the exact original wire: each cold body is a real prefix of one real trajectory, converted to the Anthropic Messages shape, and re-rendered with this repo's Inkling renderer/tokenizer (not the source model's).
- Filtering/truncation: a history is cut at a real tool-result turn (the earliest one reaching the tier floor); everything after it is dropped. The followup is that history plus the trajectory's own next assistant turn and its tool results. Nothing is padded, duplicated, invented or concatenated.
- Dropped from the source: reasoning/thinking text, patches, evaluation metadata, non-message events. Parallel tool results are merged into one user turn (Messages shape); Open-SWE tool results are matched to calls by position because the source has no tool_call_id on tool messages.
- Open-SWE-Traces (nvidia) bodies carry the source's real system text and tool declarations, which are the Claude Agent SDK harness's small set (Bash/Edit/Read), not the full hidden production Claude Code prompt/tool set.
- nebius bodies carry no tool declarations (the corpus has none) and a system prompt only where the source records one (swelike: exact rendered; claude-code: only the appended CLI text). Tool results over 64 KB were already head/tail-truncated by the source. Failed tool calls use the source's normalized error text.
- Models that produced the source trajectories are not Claude; assistant text/tool choices are theirs.
