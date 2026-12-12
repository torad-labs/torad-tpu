"""Unit tests for `--mode soak16` in `benchmarks/replay_work_load_seatd.py` and `benchmarks/bench_batch_draft_depths_v3.py`."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any

import pytest

from torad_tpu.models.inkling2_small.chat import render_inkling2_prompt
from torad_tpu.cache.prefix.pages import compute_page_hashes
from torad_tpu.scheduler.policy.queue import StarvationFreeQoSAdmissionQueueV3
from torad_tpu.engine.sessions.parking import TurnAwarePrefixCacheV3
from torad_tpu.observability.slo import RollingSLORecorderV3
from torad_tpu.config.speculation import (
    DEFAULT_BATCH_DRAFT_DEPTHS,
    parse_batch_draft_depths,
    resolve_draft_k_for_batch,
)
from benchmarks import bench_batch_draft_depths_v3 as bdd
from benchmarks import replay_work_load_seatd as rw


@dataclass
class _EncodedIds:
    ids: list[int]


class _DeterministicInklingTokenizer:
    """Reversible special-token-aware tokenizer stub for $0 CPU verification of Inkling 2 framing."""

    _SPECIAL_TOKENS: tuple[str, ...] = (
        "<|message_system|>",
        "<|message_user|>",
        "<|message_model|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_image|>",
        "<|content_thinking|>",
        "<|content_xml|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|endoftext|>",
    )
    _SPLIT_RE = re.compile(
        "("
        + "|".join(re.escape(tok) for tok in _SPECIAL_TOKENS)
        + r"|\s+|[A-Za-z0-9_]+|.)"
    )

    def __init__(self) -> None:
        self._str_to_id: dict[str, int] = {}
        self._id_to_str: dict[int, str] = {}
        for idx, tok in enumerate(self._SPECIAL_TOKENS, start=200_000):
            self._str_to_id[tok] = idx
            self._id_to_str[idx] = tok
        self._next_id = 10

    def encode(self, text: str, add_special_tokens: bool = False) -> _EncodedIds:
        del add_special_tokens
        ids: list[int] = []
        for piece in self._SPLIT_RE.findall(text):
            tid = self._str_to_id.get(piece)
            if tid is None:
                tid = self._next_id
                self._next_id += 1
                self._str_to_id[piece] = tid
                self._id_to_str[tid] = piece
            ids.append(tid)
        return _EncodedIds(ids)

    def decode(self, ids: list[int]) -> str:
        return "".join(self._id_to_str[i] for i in ids)


def test_bench_prompts_are_authentic_multiturn_claude_code_sessions() -> None:
    """Verify `K3` + Marcos's requirement: authentic multi-turn Claude Code sessions (`tool_declare`, `Read`, `Edit`, `<|content_thinking|>`, final `<|message_user|>`)."""
    tok = _DeterministicInklingTokenizer()

    # Case 1: 8-slot shared-prefix multi-turn Claude Code sweep
    prompts_shared = bdd.build_real_prompt_token_sequences(
        tok,
        context_tokens=6_144,
        num_slots=8,
        shared_prefix_tokens=2_048,
        repo_root=bdd.REPO_ROOT,
    )
    assert len(prompts_shared) == 8
    first_unique_page_hashes: set[bytes] = set()

    for slot_i, seq in enumerate(prompts_shared):
        assert len(seq) == 6_144
        assert seq[:2_048] == prompts_shared[0][:2_048]
        # Page immediately after shared_prefix_tokens must diverge per slot
        page_hashes = compute_page_hashes(seq[:3_072], page_size=1_024)
        assert len(page_hashes) == 3
        first_unique_page_hashes.add(page_hashes[2])

        decoded = tok.decode(seq)
        assert decoded.startswith("<|message_system|>tool_declare<|content_xml|>[")
        for tool_name in ('"name":"Read"', '"name":"Edit"', '"name":"Write"', '"name":"Grep"', '"name":"Glob"', '"name":"Bash"'):
            assert tool_name in decoded
        assert "<|message_system|><|content_text|>You are Claude Code" in decoded
        assert "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>" in decoded
        assert decoded.count("<|message_user|><|content_text|>") >= 2
        assert decoded.count("<|message_model|><|content_thinking|>") >= 3
        assert '<|message_model|>Read<|content_invoke_tool_json|>{"name":"Read","args":{' in decoded
        assert "<|message_tool|>Read<|content_text|>" in decoded
        assert '<|message_model|>Edit<|content_invoke_tool_json|>{"name":"Edit","args":{' in decoded
        assert "<|message_tool|>Edit<|content_text|>The file " in decoded
        for forbidden in ("lorem ipsum", "synthetic_pad", "token_filler"):
            assert forbidden not in decoded.lower()

        # Final turn MUST be a user turn ending cleanly at <|end_message|> with zero trailing tokens
        assert decoded.endswith("<|end_message|>")
        last_sampling_idx = decoded.rfind("<|content_model_end_sampling|>")
        last_user_idx = decoded.rfind("<|message_user|><|content_text|>")
        assert last_sampling_idx != -1 and last_user_idx > last_sampling_idx
        final_user_segment = decoded[last_user_idx:]
        assert final_user_segment.count("<|end_message|>") == 1
        assert f"[slot-{slot_i:02d}]" in final_user_segment

        # DSpark's 4096-token context window must observe thinking + Read/Edit tool calls + final user turn
        dspark_tail = tok.decode(seq[-4_096:])
        assert "<|content_thinking|>" in dspark_tail
        assert "<|content_invoke_tool_json|>" in dspark_tail
        assert "<|message_tool|>" in dspark_tail
        assert "<|message_user|><|content_text|>" in dspark_tail

    assert len(first_unique_page_hashes) == 8

    # Case 2: B=1 unshared (`shared_prefix_tokens=0`) still emits full multi-turn Read + Edit session
    prompts_b1 = bdd.build_real_prompt_token_sequences(
        tok,
        context_tokens=3_072,
        num_slots=1,
        shared_prefix_tokens=0,
        repo_root=bdd.REPO_ROOT,
    )
    assert len(prompts_b1) == 1 and len(prompts_b1[0]) == 3_072
    dec_b1 = tok.decode(prompts_b1[0])
    assert '<|message_model|>Read<|content_invoke_tool_json|>' in dec_b1
    assert '<|message_model|>Edit<|content_invoke_tool_json|>' in dec_b1
    assert dec_b1.endswith("<|end_message|>")

    # Case 3: Production 32-slot `32K` (32,768) and `128K` (131,072) sweeps build cleanly with exact shared prefixes
    for ctx_prod in (32_768, 131_072):
        sh_prod, _ = bdd.plan_kv_prefix_sharing(
            context_tokens=ctx_prod, max_batch_size=32, global_kv_pages=1280, max_draft_depth=7
        )
        seqs_prod = bdd.build_real_prompt_token_sequences(
            tok,
            context_tokens=ctx_prod,
            num_slots=32,
            shared_prefix_tokens=sh_prod,
            repo_root=bdd.REPO_ROOT,
        )
        assert len(seqs_prod) == 32
        assert all(len(s) == ctx_prod and s[:sh_prod] == seqs_prod[0][:sh_prod] for s in seqs_prod)


def test_bench_k1_reset_pinned_pages_k2_effective_k_k4_dryrun_paths_k5_geomean(tmp_path: Path) -> None:
    """Verify `K1` force-clear of pinned prefixes, `K2` unclamped `effective_k == requested_k`, `K4` `.dryrun` paths, and `K5` geometric mean."""
    # K1: TurnAwarePrefixCacheV3 raises on `clear(force=False)` when a benchmark prefix is pinned,
    # whereas `reset_engine_between_contexts` unpins & reclaims all pages into `_free_pages`.
    pc = TurnAwarePrefixCacheV3(page_size=1_024)
    pinned_toks = list(range(10, 2_058))  # 2 full 1024-token pages
    hashes = pc.compute_page_hashes(pinned_toks)
    pc.insert_or_pin_page(None, hashes[0], 101)
    pc.insert_or_pin_page(hashes[0], hashes[1], 102)
    pc.pin_prefix(pinned_toks, name="bench_shared_32768")
    pc.release_pages(hashes)  # mirrors `close_session(pin_sid)` leaving only the permanent named pin!

    with pytest.raises(RuntimeError, match="pinned"):
        pc.clear(force=False)

    class _MockEngineK1K2:
        BATCH_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32)

        def __init__(self, batch_draft_depths: dict[int, int] | None) -> None:
            self.sessions = {"bench-s0": object(), "bench-s1": object()}
            self.closed: list[tuple[str, bool]] = []
            self.prefix_cache = pc
            self._free_pages = [100]
            self.dspark_weights = object()
            self.draft_depth = 7
            self._verify_q = 8
            self._batch_draft_depths = parse_batch_draft_depths(batch_draft_depths, max_draft_depth=7)
            self._fused_dspark_fns: dict[Any, Any] = {("k7",): lambda: None}
            self._fused_dspark_compiled: dict[Any, Any] = {("k7",): "exec7"}

        def close_session(self, sid: str, commit_turn: bool = True) -> None:
            self.sessions.pop(sid, None)
            self.closed.append((sid, commit_turn))

        def draft_k_for_batch(self, batch_size: int) -> int:
            return resolve_draft_k_for_batch(
                batch_size, max_draft_depth=self.draft_depth, batch_draft_depths=self._batch_draft_depths
            )

        def verify_q_for_batch(self, batch_size: int) -> int:
            dk = self.draft_k_for_batch(batch_size)
            return (dk + 1) if dk > 0 else 1

    # Default non-empty `DEFAULT_BATCH_DRAFT_DEPTHS` clamps B=32,K=7 -> 4; `resolve_effective_engine_k` MUST reject!
    clamped_eng = _MockEngineK1K2(DEFAULT_BATCH_DRAFT_DEPTHS)
    with pytest.raises(RuntimeError, match="effective draft_k=4 != requested K=7"):
        bdd.resolve_effective_engine_k(clamped_eng, 32, 7)

    # K1 reset reclaims both pinned pages (101, 102) cleanly
    reclaimed_n = bdd.reset_engine_between_contexts(clamped_eng)
    assert reclaimed_n == 2
    assert clamped_eng.sessions == {}
    assert set(clamped_eng._free_pages) == {100, 101, 102}
    assert pc.stats()["pinned_prefixes"] == 0

    # K2: Engine constructed with `batch_draft_depths={}` + `set_engine_draft_depth_inplace` runs exact K at all B=1..32
    unclamped_eng = _MockEngineK1K2({})
    stash: dict[int, tuple[dict[Any, Any], dict[Any, Any]]] = {}
    for k in (2, 3, 4, 5, 7):
        bdd.set_engine_draft_depth_inplace(unclamped_eng, k, stash)
        assert unclamped_eng._batch_draft_depths == {}
        for b in (1, 2, 4, 8, 12, 16, 32):
            eff_k, eff_q = bdd.resolve_effective_engine_k(unclamped_eng, b, k)
            assert (eff_k, eff_q) == (k, k + 1)
    # Switching back to K=7 restores K=7's stashed compiled dict instead of cross-contaminating K=5's
    bdd.set_engine_draft_depth_inplace(unclamped_eng, 7, stash)
    assert unclamped_eng._fused_dspark_compiled == {("k7",): "exec7"}

    # K4: Default `--dry-run` paths never clobber real silicon report paths
    dry_json, dry_md = bdd.resolve_output_paths(dry_run=True, out_json=None, out_md=None, reports_dir=tmp_path)
    sil_json, sil_md = bdd.resolve_output_paths(dry_run=False, out_json=None, out_md=None, reports_dir=tmp_path)
    assert dry_json.name == "bench_batch_draft_depths_v3.dryrun.json"
    assert dry_md.name == "bench_batch_draft_depths_v3.dryrun.md"
    assert sil_json.name == "bench_batch_draft_depths_v3.json"
    assert sil_md.name == "bench_batch_draft_depths_v3.md"
    assert dry_json != sil_json and dry_md != sil_md

    # K5: Exact geometric mean (`exp(mean(log(x)))`) selects balanced [500, 500] (geomean=500)
    # over skewed [1000, 100] (arith=550, geomean=316.23)
    cells_k5 = [
        bdd.SweepCellResult(32_768, 8, 5, 6, 20.0, 20.0, 21.0, 2.5, 0.7, 125.0, 1000.0, 16_384, 20),
        bdd.SweepCellResult(131_072, 8, 5, 6, 80.0, 80.0, 82.0, 1.0, 0.4, 12.5, 100.0, 98_304, 20),
        bdd.SweepCellResult(32_768, 8, 3, 4, 32.0, 32.0, 33.0, 2.0, 0.7, 62.5, 500.0, 16_384, 20),
        bdd.SweepCellResult(131_072, 8, 3, 4, 32.0, 32.0, 33.0, 2.0, 0.7, 62.5, 500.0, 98_304, 20),
    ]
    rec_k5 = bdd.derive_recommended_batch_draft_depths(cells_k5)
    assert rec_k5[8] == 3


def test_real_cold_fork_session_builder_exact_sizing_zero_filler_and_zero_page_overlap(tmp_path: Path) -> None:
    """Verify `S1` & `S8`: 115K-200K cold-fork JSONL uses real torad-tpu files, exact token counter sizing, zero BLAKE2b surrogate, and 0% conversation page overlap."""
    tok = _DeterministicInklingTokenizer()

    def _exact_counter(messages: list[dict[str, Any]]) -> int:
        # Render into real Inkling 2 chat format and count exact tokens
        flat_msgs = []
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, list):
                parts = []
                for blk in content:
                    if isinstance(blk, dict):
                        if blk.get("type") == "thinking":
                            parts.append(str(blk.get("thinking", "")))
                        elif blk.get("type") == "tool_use":
                            parts.append(json.dumps(blk.get("input", {})))
                        elif blk.get("type") == "tool_result":
                            parts.append(str(blk.get("content", "")))
                        elif blk.get("type") == "text":
                            parts.append(str(blk.get("text", "")))
                content = "\n".join(parts)
            flat_msgs.append({"role": m["role"], "content": str(content)})
        rendered = render_inkling2_prompt(flat_msgs, reasoning_effort="high")
        return len(tok.encode(rendered, add_special_tokens=False).ids)

    tpath_a = tmp_path / "fork_a.jsonl"
    tpath_b = tmp_path / "fork_b.jsonl"
    sid_a = "11111111-aaaa-4444-bbbb-111111111111"
    sid_b = "22222222-aaaa-4444-bbbb-222222222222"

    meta_a = rw.build_real_cold_fork_session_jsonl(
        tpath_a,
        session_id=sid_a,
        cwd=tmp_path / "clone_a",
        repo_root=rw.REPO_ROOT,
        model_id=rw.DEFAULT_SPLICE_MODEL,
        target_cold_tokens=130_000,
        run_nonce="nonce-alpha-0001",
        lane_index=0,
        rotation_index=0,
        count_tokens_fn=_exact_counter,
    )
    meta_b = rw.build_real_cold_fork_session_jsonl(
        tpath_b,
        session_id=sid_b,
        cwd=tmp_path / "clone_a",
        repo_root=rw.REPO_ROOT,
        model_id=rw.DEFAULT_SPLICE_MODEL,
        target_cold_tokens=130_000,
        run_nonce="nonce-bravo-0002",
        lane_index=0,
        rotation_index=0,
        count_tokens_fn=_exact_counter,
    )

    assert meta_a["exact_tokens_counted"] is True
    assert meta_b["exact_tokens_counted"] is True
    assert 125_000 <= meta_a["estimated_tokens"] <= 135_000
    assert 125_000 <= meta_b["estimated_tokens"] <= 135_000

    # S8: Surrogate BLAKE2b / regex word-hash machinery must be completely absent
    assert "blake2b_1280_page_hashes" not in meta_a
    assert not hasattr(rw, "_TOKEN_SPLIT_RE")
    assert not hasattr(rw, "SOAK16_PAGE_SIZE")

    expected_core_files = {
        "src/torad_tpu/engine/executor.py",
        "src/torad_tpu/scheduler/loop.py",
        "src/torad_tpu/api/app.py",
        "src/torad_tpu/models/inkling2_small/loader/sharded_checkpoint.py",
        "src/torad_tpu/kernels/moe/w4a8.py",
        "src/torad_tpu/kernels/attention/dispatch.py",
    }
    assert expected_core_files.issubset(set(meta_a["files_included"]))

    raw_a = tpath_a.read_text(encoding="utf-8")
    for forbidden in ("lorem ipsum", "synthetic_pad", "token_filler", "asyncio/base_events.py"):
        assert forbidden not in raw_a.lower()
    assert "LiveTPUv3Engine" in raw_a

    records_a = [json.loads(ln) for ln in raw_a.splitlines()]
    records_b = [json.loads(ln) for ln in tpath_b.read_text(encoding="utf-8").splitlines()]
    assert records_a[0]["type"] == "user"
    assert "nonce-alpha-0001" in records_a[0]["message"]["content"]
    assert records_a[-1]["type"] == "assistant"
    assert records_a[-1]["message"]["stop_reason"] == "end_turn"
    assert rw._count_completed_assistant_turns(tpath_a) == 0

    first_tool_result = next(
        blk["content"]
        for rec in records_a
        if rec["type"] == "user" and isinstance(rec["message"].get("content"), list)
        for blk in rec["message"]["content"]
        if blk.get("type") == "tool_result"
    )
    assert "cold-fork-nonce: nonce-alpha-0001" in first_tool_result.splitlines()[0]

    # Verify production 1024-token chained SHA-256 page hashes (`prefix_cache.compute_page_hashes`)
    # have 0% overlap across conversation pages once the shared system prefix ends!
    sys_msg = {"role": "system", "content": "Shared Claude Code system prompt. " * 180}
    sys_only_ids = tok.encode(render_inkling2_prompt([sys_msg], reasoning_effort="high")).ids
    sys_full_pages = len(sys_only_ids) // 1024
    assert sys_full_pages >= 1

    def _encode_fork_with_sys(recs: list[dict[str, Any]]) -> list[int]:
        msgs = [sys_msg]
        for r in recs[:12]:
            m = r["message"]
            c = m.get("content", "")
            txt = c if isinstance(c, str) else json.dumps(c)
            msgs.append({"role": m["role"], "content": txt})
        return tok.encode(render_inkling2_prompt(msgs, reasoning_effort="high")).ids

    full_ids_a = _encode_fork_with_sys(records_a)
    full_ids_b = _encode_fork_with_sys(records_b)
    sha_a = compute_page_hashes(full_ids_a, page_size=1024)
    sha_b = compute_page_hashes(full_ids_b, page_size=1024)
    assert sha_a[:sys_full_pages] == sha_b[:sys_full_pages]
    conv_pages_a = sha_a[sys_full_pages:]
    conv_pages_b = sha_b[sys_full_pages:]
    assert len(conv_pages_a) >= 10 and len(conv_pages_b) >= 10
    assert set(conv_pages_a).isdisjoint(set(conv_pages_b))


def test_soak16_lane_specs_prompts_and_seatd_only_commands(tmp_path: Path) -> None:
    """Verify exact 10 active + 6 cold-fork lane composition (`[120K, 184K]` history), real multi-turn prompts, and zero `claude -p`."""
    specs = rw.build_lane_specs("soak16", seat_prefix="soak-test", concurrency=16)
    assert len(specs) == 16

    roles = [s.role for s in specs]
    assert roles.count("soak_pagesedit") == 2
    assert roles.count("soak_longwrite") == 2
    assert roles.count("soak_explore") == 1
    assert roles.count("soak_review") == 1
    assert roles.count("soak_compaction") == 1
    assert roles.count("soak_subagents") == 1
    assert roles.count("soak_multimodal") == 2
    assert roles.count("soak_cold_fork") == 6

    cold_specs = [s for s in specs if s.role == "soak_cold_fork"]
    assert all(115_000 <= s.seeded_history_tokens <= 190_000 for s in cold_specs)
    assert all(s.warmup_needed is False for s in specs)

    clone_info = {
        "clone_dir": tmp_path / "clone",
        "png_canary": "V5PIMG-11223344",
        "pdf_canary": "V5PPDF-55667788",
        "png_path": tmp_path / "clone/docs/assets/tpu_v3_serving_architecture.png",
        "pdf_path": tmp_path / "clone/docs/assets/tpu_v3_batch_scaling_report.pdf",
    }

    for spec in specs:
        is_cold = spec.role == "soak_cold_fork"
        d_cmd, l_cmd = rw.build_seatd_commands(
            spec,
            work_dir=clone_info["clone_dir"],
            model_selector=rw.DEFAULT_SPLICE_MODEL,
            session_id="aaaaaaaa-bbbb-4444-cccc-dddddddddddd",
            work_label="soak16-test",
            effort="high",
            resume_seeded=is_cold,
            allowed_tools=rw.SOAK16_ALLOWED_TOOLS,
            disallowed_tools=rw.SOAK16_DISALLOWED_TOOLS,
        )
        # Strictly seatd commands in `--permission-mode auto` — NEVER headless `claude -p`, `codex exec`, or `acceptEdits`!
        assert d_cmd[0] == "seatd" and d_cmd[1] == "declare"
        assert "-p" not in d_cmd and "codex" not in " ".join(d_cmd)
        assert "--effort" in d_cmd and "high" in d_cmd
        pm_idx = d_cmd.index("--permission-mode")
        assert d_cmd[pm_idx + 1] == "auto"
        assert "acceptEdits" not in d_cmd
        assert "Edit" in rw.SOAK16_ALLOWED_TOOLS and "Agent" in rw.SOAK16_ALLOWED_TOOLS
        if is_cold:
            assert l_cmd[:3] == ["seatd", "resume", spec.seat_name]
        else:
            assert l_cmd[:3] == ["seatd", "start", spec.seat_name]

    pe_spec = next(s for s in specs if s.role == "soak_pagesedit")
    p0 = rw.soak16_prompt_for_turn(pe_spec, 0, clone_info, lane_index=0)
    p3 = rw.soak16_prompt_for_turn(pe_spec, 3, clone_info, lane_index=0)
    assert "Write" in p0 and "Read" in p0
    assert "Step 4/10" in p3 and "Edit" in p3 and "Read" in p3

    cmp_spec = next(s for s in specs if s.role == "soak_compaction")
    assert rw.soak16_prompt_for_turn(cmp_spec, 0, clone_info).startswith("Read each of these")
    assert rw.soak16_prompt_for_turn(cmp_spec, 6, clone_info).startswith("/compact ")

    sub_spec = next(s for s in specs if s.role == "soak_subagents")
    sub_p0 = rw.soak16_prompt_for_turn(sub_spec, 0, clone_info)
    assert "three subagents in parallel" in sub_p0
    for rel in ("scheduler/loop.py", "scheduler/admission.py", "cache/transcript/continuity.py"):
        assert f"src/torad_tpu/{rel}" in sub_p0
        assert (rw.REPO_ROOT / "src/torad_tpu" / rel).is_file()

    # Multimodal prompt MUST ask for both canaries WITHOUT leaking their secret values!
    mm_spec = next(s for s in specs if s.role == "soak_multimodal")
    mm_p0 = rw.soak16_prompt_for_turn(mm_spec, 0, clone_info)
    mm_p1 = rw.soak16_prompt_for_turn(mm_spec, 1, clone_info)
    assert ".png" in mm_p0 and ".pdf" in mm_p0 and "config/speculation.py" in mm_p0
    assert "VISUAL CANARY" in mm_p0 and "PDF CANARY" in mm_p0
    assert "11223344" not in mm_p0 and "55667788" not in mm_p0
    assert "11223344" not in mm_p1 and "55667788" not in mm_p1


def test_multimodal_png_and_multipage_pdf_pixel_only_canaries(tmp_path: Path) -> None:
    """Verify `S7`: PNG and 3-page PDF embed independent per-run pixel-only canaries absent from extracted text."""
    png_canary = "V5PIMG-CAFE1234"
    pdf_canary = "V5PPDF-BEEF5678"
    png_path = rw.write_soak16_architecture_png(tmp_path / "arch.png", visual_canary=png_canary)
    pdf_path = rw.write_soak16_technical_pdf(tmp_path / "report.pdf", document_canary=pdf_canary)

    png_bytes = png_path.read_bytes()
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert png_bytes[12:16] == b"IHDR"
    w, h = struct.unpack(">II", png_bytes[16:24])
    assert (w, h) == (1200, 760)
    assert b"IDAT" in png_bytes and png_bytes.endswith(b"IEND\xaeB`\x82")
    assert png_canary.encode("ascii") not in png_bytes  # compressed pixel scanlines only

    pdf_bytes = pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-1.4\n")
    assert b"/Type /Pages" in pdf_bytes and b"/Count 3" in pdf_bytes
    assert pdf_bytes.count(b"/Type /Page ") == 3
    assert b"BLOCKSPEC_PAGE_SIZE = 1024" in pdf_bytes
    assert b"dspark_by_batch" in pdf_bytes
    assert b"live_compile_stalls == 0" in pdf_bytes
    # Canary MUST be rendered as `re f` vector pixel rectangles, NEVER as raw PDF text!
    assert pdf_canary.encode("ascii") not in pdf_bytes
    assert b"BEEF5678" not in pdf_bytes
    assert b"re f" in pdf_bytes
    assert pdf_bytes.endswith(b"%%EOF\n")

    try:
        from PIL import Image

        with Image.open(png_path) as img:
            assert img.size == (1200, 760)
            assert img.mode == "RGB"
            # Verify crimson visual canary glyph pixels inside the bottom banner (y=692..715)
            banner_rgb = img.crop((60, 685, 650, 725)).convert("RGB").tobytes()
            crimson_px = sum(
                1
                for idx in range(0, len(banner_rgb), 3)
                if banner_rgb[idx] > 160 and banner_rgb[idx + 1] < 50 and banner_rgb[idx + 2] < 50
            )
            assert crimson_px > 200
    except ImportError:
        pass

    try:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(str(pdf_path))
        assert len(doc) == 3
        p1_txt = doc[0].get_textpage().get_text_range()
        p2_txt = doc[1].get_textpage().get_text_range()
        p3_txt = doc[2].get_textpage().get_text_range()
        assert "BLOCKSPEC_PAGE_SIZE = 1024" in p1_txt
        assert "dspark_by_batch" in p2_txt
        assert "live_compile_stalls == 0" in p3_txt
        # Text-only extraction on all 3 pages MUST NOT contain the PDF pixel canary!
        for txt in (p1_txt, p2_txt, p3_txt):
            assert "BEEF5678" not in txt and "V5PPDF" not in txt

        # Rasterizing Page 3 via PDFium renders the crimson vector canary glyphs onto the bitmap!
        bmp = doc[2].render(scale=150.0 / 72.0)
        pil_p3 = bmp.to_pil()
        bmp.close()
        doc.close()
        w3, h3 = pil_p3.size
        p3_rgb = (
            pil_p3.crop((int(w3 * 0.08), int(h3 * 0.70), int(w3 * 0.92), int(h3 * 0.88)))
            .convert("RGB")
            .tobytes()
        )
        p3_crimson_px = sum(
            1
            for idx in range(0, len(p3_rgb), 3)
            if p3_rgb[idx] > 150 and p3_rgb[idx + 1] < 60 and p3_rgb[idx + 2] < 60
        )
        assert p3_crimson_px > 150
    except ImportError:
        pass


def test_pool_cancelable_waits_for_in_flight_workers_on_exception() -> None:
    """Verify `S5`: `_run_pool_cancelable` sets `cancel_event` and waits for worker threads before returning."""
    cancel_ev = threading.Event()
    worker_entered = threading.Event()
    worker_finished = False

    def _worker(idx: int) -> None:
        nonlocal worker_finished
        if idx == 0:
            worker_entered.set()
            # Simulate an in-flight `seatd declare` finishing slightly after sibling raises
            time.sleep(0.08)
            worker_finished = True
            return
        worker_entered.wait(timeout=2.0)
        raise KeyboardInterrupt("simulated user Ctrl-C")

    with pytest.raises(KeyboardInterrupt):
        rw._run_pool_cancelable(2, _worker, [0, 1], cancel_ev)

    assert cancel_ev.is_set() is True
    assert worker_finished is True


def _build_real_slo_and_queue_telemetry(
    *,
    queue_wait_s: float = 3.8,
    heavy_cold_ttft_ms: float = 34_000.0,
    warm_p95_ttft_ms: float = 2_100.0,
    warm_p99_ttft_ms: float = 5_400.0,
    tpot_ms: float = 22.0,
    max_itl_ms: float = 320.0,
    prior_pops: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Produce real `/metrics['qos_admission_queue']` and `/metrics['slo']` dicts from actual server classes (`S2`, `S3`)."""
    now_box = [1_000.0]
    q = StarvationFreeQoSAdmissionQueueV3(clock=lambda: now_box[0])
    for p_idx in range(prior_pops):
        q.enqueue(f"t-prev-{p_idx}", "tenant-a", qos_tier="interactive", uncached_tokens=1_024)
        q.pop_next()
    q.enqueue("t-live", "tenant-a", qos_tier="interactive", uncached_tokens=2_048)
    now_box[0] += queue_wait_s
    q_stats = q.stats()

    rec = RollingSLORecorderV3(window_s=300.0, clock=lambda: now_box[0])
    # Record 6 heavy 140K-uncached cold forks (with 16K cached system prefix -> `cached_tokens > 0`!)
    for i in range(6):
        rec.record_request(
            tenant_id="soak-cold",
            ttft_ms=min(heavy_cold_ttft_ms, 18_000.0 + i * 2_500.0) if i < 5 else heavy_cold_ttft_ms,
            tpot_ms=tpot_ms,
            max_itl_ms=max_itl_ms,
            prompt_tokens=156_000,
            cached_tokens=16_000,  # 140K uncached -> enters `heavy_cold_ttft_ms` & `cold_100k_ttft_ms`, NOT `warm_ttft_ms`!
            completion_tokens=450,
            now=now_box[0],
        )
    # Record 100 warm (<4K uncached) multi-turn requests
    for i in range(100):
        if i >= 98:
            w_ttft = warm_p99_ttft_ms
        elif i >= 94:
            w_ttft = warm_p95_ttft_ms
        else:
            w_ttft = 650.0
        rec.record_request(
            tenant_id="soak-active",
            ttft_ms=w_ttft,
            tpot_ms=tpot_ms,
            max_itl_ms=max_itl_ms,
            prompt_tokens=68_000,
            cached_tokens=66_500,  # 1.5K uncached (<4096) -> `warm_ttft_ms`
            completion_tokens=320,
            now=now_box[0],
        )
    return q_stats, rec.snapshot(now=now_box[0])


def _healthy_soak16_fixture() -> dict[str, Any]:
    q_stats_mid, slo_snap = _build_real_slo_and_queue_telemetry(prior_pops=4)
    q_stats_end, _ = _build_real_slo_and_queue_telemetry(prior_pops=9)
    start_m = {
        "boot_id": "boot-1",
        "total_prefill_tokens": 1_000_000,
        "total_decode_tokens": 100_000,
        "active_decode_sessions": 12,
        "prefilling_sessions": 2,
        "dspark_steps": 1_000,
        "warmup_auditor": {"unexpected_compile_misses": 0},
    }
    mid_m = {
        "boot_id": "boot-1",
        "total_prefill_tokens": 2_200_000,
        "total_decode_tokens": 104_200,  # +4200 tok in 5s = 840 tok/s at 12 active decode slots!
        "active_decode_sessions": 12,
        "prefilling_sessions": 2,
        "pending_requests": 1,
        "inflight_requests": 14,
        "dspark_avg_accepted_per_step": 2.95,
        "warmup_auditor": {"unexpected_compile_misses": 0},
        "qos_admission_queue": q_stats_mid,
        "slo": slo_snap,
    }
    end_m = {
        **copy.deepcopy(mid_m),
        "qos_admission_queue": q_stats_end,
        "total_prefill_tokens": 3_400_000,
        "total_decode_tokens": 108_500,  # +4300 tok in next 5s = 860 tok/s -> sustained 850 tok/s over 10s!
        "dspark_by_batch": {
            "1": {"draft_depth": 7, "steps": 120, "avg_accepted": 3.52},
            "8": {"draft_depth": 3, "steps": 340, "avg_accepted": 2.81},
            "16": {"draft_depth": 3, "steps": 510, "avg_accepted": 2.46},
        },
    }
    m_samples = [
        rw.MetricsSample(ts=105.0, elapsed_s=5.0, scrape_ms=22.0, health_ok=True, health_status=200, metrics=mid_m, metrics_ok=True, health_ms=14.0),
        rw.MetricsSample(ts=110.0, elapsed_s=10.0, scrape_ms=25.0, health_ok=True, health_status=200, metrics=end_m, metrics_ok=True, health_ms=16.0),
    ]
    h_samples = [
        rw.HealthPollSample(
            ts=100.0 + i * 0.5,
            elapsed_s=i * 0.5,
            latency_ms=18.0 + (i % 5) * 4.0,
            status_code=200,
            ok=True,
            active_decode_sessions=12,
            prefilling_sessions=2,
            pending_requests=1,
            inflight_requests=15,
        )
        for i in range(21)
    ]
    lanes = [
        rw.LaneResult(
            "pagesedit-1",
            "soak-pagesedit-1",
            "soak_pagesedit",
            "sid-pe1",
            "/tmp/pe1.jsonl",
            0,
            storm_turns=[
                rw.TurnMetric(0, "soak16", 100.0, 104.5, 4_500.0, True, 900),
                rw.TurnMetric(1, "soak16", 105.0, 109.5, 4_500.0, True, 950),
            ],
            transcript_usage=[
                {"input_tokens": 600, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 16_000, "output_tokens": 900},
                {"input_tokens": 800, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 17_500, "output_tokens": 900},
            ],
            read_tool_calls=4,
            edit_or_write_calls=3,
            thinking_blocks_observed=4,
            total_uncached_input_tokens=1_400,
            total_output_tokens=1_800,
        ),
        rw.LaneResult(
            "compaction-1",
            "soak-compaction-1",
            "soak_compaction",
            "sid-cmp1",
            "/tmp/cmp1.jsonl",
            0,
            storm_turns=[
                rw.TurnMetric(0, "soak16", 100.2, 106.0, 5_800.0, True, 800),
                rw.TurnMetric(1, "soak16", 106.2, 109.8, 3_600.0, True, 700),
            ],
            read_tool_calls=6,
            compact_boundaries=1,
            compact_pre_tokens=82_000,
            max_prompt_tokens=82_000,
            thinking_blocks_observed=3,
            total_uncached_input_tokens=24_000,
            total_output_tokens=1_100,
        ),
        rw.LaneResult(
            "subagents-1",
            "soak-subagents-1",
            "soak_subagents",
            "sid-sub1",
            "/tmp/sub1.jsonl",
            0,
            storm_turns=[rw.TurnMetric(0, "soak16", 100.4, 109.2, 8_800.0, True, 1_200)],
            subagent_calls=3,
            thinking_blocks_observed=2,
            total_uncached_input_tokens=8_000,
            total_output_tokens=950,
        ),
        rw.LaneResult(
            "multimodal-1",
            "soak-mm-1",
            "soak_multimodal",
            "sid-mm1",
            "/tmp/mm1.jsonl",
            0,
            storm_turns=[rw.TurnMetric(0, "soak16", 100.5, 109.0, 8_500.0, True, 1_100)],
            read_tool_calls=4,
            png_read_calls=1,
            pdf_read_calls=1,
            thinking_blocks_observed=2,
            expected_png_canary="V5PIMG-AA11BB22",
            expected_pdf_canary="V5PPDF-CC33DD44",
            assistant_reply_corpus="Verified VISUAL CANARY: V5PIMG-AA11BB22 and PDF CANARY: V5PPDF-CC33DD44 against engine.py.",
            total_uncached_input_tokens=6_000,
            total_output_tokens=1_200,
        ),
        rw.LaneResult(
            "multimodal-2",
            "soak-mm-2",
            "soak_multimodal",
            "sid-mm2",
            "/tmp/mm2.jsonl",
            0,
            storm_turns=[rw.TurnMetric(0, "soak16", 100.8, 109.5, 8_700.0, True, 1_050)],
            read_tool_calls=4,
            png_read_calls=1,
            pdf_read_calls=1,
            thinking_blocks_observed=2,
            expected_png_canary="V5PIMG-EE55FF66",
            expected_pdf_canary="V5PPDF-77889900",
            assistant_reply_corpus="Quoted VISUAL CANARY: V5PIMG-EE55FF66 and PDF CANARY: V5PPDF-77889900 cleanly.",
            total_uncached_input_tokens=6_000,
            total_output_tokens=1_150,
        ),
        rw.LaneResult(
            "cold-fork-1",
            "soak-cold-1",
            "soak_cold_fork",
            "sid-cf1",
            "/tmp/cf1.jsonl",
            142_000,
            storm_turns=[
                rw.TurnMetric(0, "cold_rot0", 101.0, 107.0, 6_000.0, True, 800),
                rw.TurnMetric(1, "cold_rot0", 107.2, 109.8, 2_600.0, True, 700),
            ],
            thinking_blocks_observed=2,
            max_uncached_prompt_tokens=142_000,
            total_uncached_input_tokens=143_200,
            total_output_tokens=1_100,
            cold_rotations=[
                rw.ColdRotationRecord(
                    rotation_idx=0,
                    session_id="sid-cf1",
                    transcript_path="/tmp/cf1.jsonl",
                    run_nonce="nonce-1",
                    seeded_cold_tokens_est=142_000,
                    turn1_prompt_tokens=158_000,
                    turn1_cached_tokens=16_000,  # Matches protocol header -> 0 cached conversation tokens!
                    turn1_uncached_tokens=142_000,
                    turn1_wall_ms=31_000.0,
                    followup_turns_ok=1,
                    measured_protocol_overhead_tokens=16_000,
                )
            ],
        ),
    ]
    return {
        "start_metrics": start_m,
        "end_metrics": end_m,
        "metrics_samples": m_samples,
        "health_samples": h_samples,
        "freeze_incidents": [],
        "http_5xx_count": 0,
        "lane_results": lanes,
        "soak_elapsed_s": 10.0,
        "soak_start_ts": 100.0,
        "target_concurrency": 16,
    }


def test_soak16_gates_with_real_slo_and_queue_producers_and_all_regressions() -> None:
    """Verify Gates 1–7 against real `RollingSLORecorderV3` + `StarvationFreeQoSAdmissionQueueV3` snapshots (`S1`–`S7`)."""
    fx = _healthy_soak16_fixture()
    # Notice `cached_ttft_ms` in the real SLO snapshot contains the 34,000ms heavy cold forks (because their
    # 16K system prefix was cached!), yet `warm_ttft_ms` (<4K uncached) is unaffected (`S2`!)
    assert fx["end_metrics"]["slo"]["cached_ttft_ms"]["max"] == pytest.approx(34_000.0)
    assert fx["end_metrics"]["slo"]["warm_ttft_ms"]["p95"] < 4_000.0

    sc = rw.evaluate_soak16_gates(**fx)
    assert sc["overall_pass"] is True, [c for c in sc["checks"] if not c["ok"]]
    assert sc["sustained_decode_tok_s_at_ge10"] == pytest.approx(850.0)
    assert sc["diagnostic_peak_decode_tok_s_at_ge10"] == pytest.approx(860.0)
    assert sc["pending_max_age_s"] == pytest.approx(3.8)
    md = rw.format_soak16_markdown_report(sc, fx["lane_results"])
    assert "Soak16 Real Claude Code Replay Report (`PASS`)" in md
    assert "`dspark_by_batch`" in md and '"draft_depth": 3' in md

    # Gate 1 regression: HTTP 502 or server restart (counter rollback)
    fx_502 = copy.deepcopy(fx)
    fx_502["http_5xx_count"] = 1
    assert not next(c for c in rw.evaluate_soak16_gates(**fx_502)["checks"] if c["name"] == "gate1_zero_failures_5xx_restarts")["ok"]

    fx_restart = copy.deepcopy(fx)
    fx_restart["end_metrics"]["total_decode_tokens"] = 500
    sc_restart = rw.evaluate_soak16_gates(**fx_restart)
    assert sc_restart["server_restarts"] >= 1
    assert not next(c for c in sc_restart["checks"] if c["name"] == "gate1_zero_failures_5xx_restarts")["ok"]

    # Gate 2 regression: 12-second HTTP /health freeze!
    fx_freeze = copy.deepcopy(fx)
    fx_freeze["health_samples"][5].latency_ms = 12_100.0
    fx_freeze["freeze_incidents"] = [
        rw.FreezeIncident(ts=102.5, elapsed_s=2.5, endpoint="/health", latency_ms=12_100.0, status_code=200)
    ]
    assert not next(c for c in rw.evaluate_soak16_gates(**fx_freeze)["checks"] if c["name"] == "gate2_freeze_catcher_health_latency")["ok"]

    # Gate 3 regression: live cold XLA compile stall during serving!
    fx_compile = copy.deepcopy(fx)
    fx_compile["end_metrics"]["warmup_auditor"]["unexpected_compile_misses"] = 2
    assert not next(c for c in rw.evaluate_soak16_gates(**fx_compile)["checks"] if c["name"] == "gate3_zero_live_compile_stalls")["ok"]

    # Gate 4 / S3 regression: real `max_current_wait_ms` >= 15s (even while `prefilling_sessions > 0`), or fabricated key!
    fx_qwait = copy.deepcopy(fx)
    q_bad, slo_ok = _build_real_slo_and_queue_telemetry(queue_wait_s=16.5)
    fx_qwait["metrics_samples"][0].metrics["qos_admission_queue"] = q_bad
    fx_qwait["end_metrics"]["qos_admission_queue"] = q_bad
    assert not next(c for c in rw.evaluate_soak16_gates(**fx_qwait)["checks"] if c["name"] == "gate4_cold_prefill_and_warm_ttft_bounded")["ok"]

    fx_fake_qkey = copy.deepcopy(fx)
    for m_d in (fx_fake_qkey["metrics_samples"][0].metrics, fx_fake_qkey["metrics_samples"][1].metrics, fx_fake_qkey["end_metrics"]):
        m_d["qos_admission_queue"] = {"max_pending_age_s": 1.0}  # nonexistent key must NOT pass!
    assert not next(c for c in rw.evaluate_soak16_gates(**fx_fake_qkey)["checks"] if c["name"] == "gate4_cold_prefill_and_warm_ttft_bounded")["ok"]

    # Gate 4 / S2 regression: heavy cold prefill >= 60s OR warm (<4K uncached) p99 >= 10s
    fx_starve = copy.deepcopy(fx)
    _, slo_starve = _build_real_slo_and_queue_telemetry(heavy_cold_ttft_ms=666_000.0)
    fx_starve["end_metrics"]["slo"] = slo_starve
    assert not next(c for c in rw.evaluate_soak16_gates(**fx_starve)["checks"] if c["name"] == "gate4_cold_prefill_and_warm_ttft_bounded")["ok"]

    fx_warm_p95_slow = copy.deepcopy(fx)
    _, slo_warm_p95 = _build_real_slo_and_queue_telemetry(warm_p95_ttft_ms=6_800.0)
    fx_warm_p95_slow["end_metrics"]["slo"] = slo_warm_p95
    assert not next(c for c in rw.evaluate_soak16_gates(**fx_warm_p95_slow)["checks"] if c["name"] == "gate4_cold_prefill_and_warm_ttft_bounded")["ok"]

    fx_warm_slow = copy.deepcopy(fx)
    _, slo_warm_slow = _build_real_slo_and_queue_telemetry(warm_p99_ttft_ms=14_500.0)
    fx_warm_slow["end_metrics"]["slo"] = slo_warm_slow
    assert not next(c for c in rw.evaluate_soak16_gates(**fx_warm_slow)["checks"] if c["name"] == "gate4_cold_prefill_and_warm_ttft_bounded")["ok"]

    # Gate 4 / S1 regression: cold fork outside [115K, 200K] (both <115K and >200K) OR nonzero conversation cache reuse!
    for bad_uncached in (108_000, 203_000):
        fx_oob = copy.deepcopy(fx)
        fx_oob["lane_results"][-1].cold_rotations[0].turn1_uncached_tokens = bad_uncached
        assert not next(c for c in rw.evaluate_soak16_gates(**fx_oob)["checks"] if c["name"] == "gate4_cold_prefill_and_warm_ttft_bounded")["ok"]

    fx_conv_cached = copy.deepcopy(fx)
    fx_conv_cached["lane_results"][-1].cold_rotations[0].turn1_cached_tokens = 16_512  # +512 cached conv tokens -> FAIL!
    assert not next(c for c in rw.evaluate_soak16_gates(**fx_conv_cached)["checks"] if c["name"] == "gate4_cold_prefill_and_warm_ttft_bounded")["ok"]

    # Gate 5 / S4 regression: (a) single transient 5s high-batch burst followed by slow decode MUST FAIL;
    # (b) single transient 5s burst followed by low occupancy MUST FAIL!
    fx_burst_then_slow = copy.deepcopy(fx)
    fx_burst_then_slow["metrics_samples"][0].metrics["total_decode_tokens"] = 104_500  # 900 tok/s peak in first 5s
    fx_burst_then_slow["metrics_samples"][1].metrics["total_decode_tokens"] = 106_500  # 400 tok/s in second 5s -> sustained 650 < 750!
    fx_burst_then_slow["end_metrics"]["total_decode_tokens"] = 106_500
    sc_burst_slow = rw.evaluate_soak16_gates(**fx_burst_then_slow)
    assert sc_burst_slow["diagnostic_peak_decode_tok_s_at_ge10"] == pytest.approx(900.0)
    assert sc_burst_slow["sustained_decode_tok_s_at_ge10"] == pytest.approx(650.0)
    assert not next(c for c in sc_burst_slow["checks"] if c["name"] == "gate5_aggregate_box_decode_scaling")["ok"]

    fx_single_burst = copy.deepcopy(fx)
    fx_single_burst["metrics_samples"][1].metrics["active_decode_sessions"] = 4
    fx_single_burst["end_metrics"]["active_decode_sessions"] = 4
    assert not next(c for c in rw.evaluate_soak16_gates(**fx_single_burst)["checks"] if c["name"] == "gate5_aggregate_box_decode_scaling")["ok"]

    # Gate 6 / S7 regression: generic repo words without exact PNG & PDF per-run canaries MUST FAIL!
    fx_mm_generic = copy.deepcopy(fx)
    fx_mm_generic["lane_results"][3].assistant_reply_corpus = (
        "Read both files: BLOCKSPEC_PAGE_SIZE=1024, 1280 pages, dspark, hbm3, ddr5, nvme, prefill."
    )
    assert not next(c for c in rw.evaluate_soak16_gates(**fx_mm_generic)["checks"] if c["name"] == "gate6_multimodal_png_and_pdf_grounded")["ok"]

    # Gate 7 / S6 regression: missing `--effort high` thinking blocks or missing subagent/compaction/follow-up turns MUST FAIL!
    fx_no_think = copy.deepcopy(fx)
    fx_no_think["lane_results"][0].thinking_blocks_observed = 0
    assert not next(c for c in rw.evaluate_soak16_gates(**fx_no_think)["checks"] if c["name"] == "gate7_workload_and_reasoning_fidelity")["ok"]

    fx_no_followup = copy.deepcopy(fx)
    fx_no_followup["lane_results"][-1].cold_rotations[0].followup_turns_ok = 0
    assert not next(c for c in rw.evaluate_soak16_gates(**fx_no_followup)["checks"] if c["name"] == "gate7_workload_and_reasoning_fidelity")["ok"]


def test_soak16_dry_run_and_bench_batch_draft_depths_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_soak = rw.main(["--mode", "soak16", "--soak-minutes", "20", "--concurrency", "16", "--dry-run"])
    assert rc_soak == 0
    dry_out = capsys.readouterr().out
    assert "--permission-mode auto" in dry_out
    assert "acceptEdits" not in dry_out

    out_json = tmp_path / "bench_kb.json"
    out_md = tmp_path / "bench_kb.md"
    rc_bench = bdd.main(
        [
            "--dry-run",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc_bench == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["objective"] == "geometric_mean"
    assert payload["batch_sizes"] == [1, 2, 4, 8, 12, 16, 32]
    assert payload["draft_depths"] == [2, 3, 4, 5, 7]
    assert payload["contexts"] == [32768, 131072]
    assert len(payload["cells"]) == 7 * 5 * 2

    rec = {int(k): int(v) for k, v in payload["recommended_batch_draft_depths"].items()}
    assert rec[1] > rec[32]
    shared_128k, unique_128k = bdd.plan_kv_prefix_sharing(
        context_tokens=131_072, max_batch_size=32, global_kv_pages=1280, max_draft_depth=7
    )
    assert shared_128k + unique_128k == 131_072
    total_phys_pages = (shared_128k // 1024) + 32 * (unique_128k // 1024)
    assert total_phys_pages < 1280
    md_text = out_md.read_text(encoding="utf-8")
    assert "Empirically Optimal `K(B)` Summary" in md_text
    assert "Acceptance-Rate (`alpha`) Sensitivity Matrix" in md_text
