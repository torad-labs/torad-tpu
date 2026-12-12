#!/usr/bin/env python3
"""Real-Silicon 400K Benchmark & 4-Gate Parity Eval on Cloud TPU v5p-8.

Evaluates three arms on the real 594B-parameter Inkling 2 Small + Tuned DSpark checkpoint:
  - Arm 0 (Baseline):  Production `W4A8 + int8 KV`
  - Arm 1 (`k8v4_for`): Production `W4A8 + K=INT8, V=FoR+FWHT-INT4`
  - Arm 2 (Combined):  Calibrated `Mixed W3/W4 MoE (E_hot=64, boundary=0,1,46,47)` + `k8v4_for KV`

Real-world scenarios tested up to ~400K context:
  1. Teacher-forced full-vocab distribution parity (`D_KL`, Top-1, Top-5, logit cosine, ΔPPL %)
     on unrepeated real Python stdlib + repository Claude-Code tool-call trajectories at
     `4K, 32K, 128K, 256K, 393K` tokens.
  2. Multi-depth verbatim needle retrieval (5 realistic code/config secrets at 10/30/50/75/95%
     depths) inside `128K`, `256K`, and `390K` real-code sessions.
  3. Real coding review generations + DSpark speculative acceptance canary (`α`) and real
     decode/prefill throughput (`tok/s`) at `32K`, `128K`, and `390K`.
  4. Real TPU v5p-8 HBM3 footprint measurement (`memory_stats()`) + verified 400K concurrent
     session capacity allocation test.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT)]


_NEEDLE_LINE_RE = re.compile(
    r"^\s*(?:[-*•]|\d+[.)])?\s*(?:\*\*|`)?(?P<key>[A-Z][A-Z0-9_]+)(?:\*\*|`)?\s*[:=]\s*"
    r"(?:\*\*|`)?(?P<val>[^\s`,;*]+)(?:\*\*|`)?\.?\s*$"
)

_BENCH_CODE_FILES: tuple[str, ...] = (
    "benchmarks/bench_real_world_k8v4_w3w4_tpu.py",
    "benchmarks/eval_k8v4_w3w4_parity.py",
    "tools/convert_mixed_w3w4_moe.py",
    "src/torad_tpu/engine/executor.py",
    "src/torad_tpu/kernels/quantization/calibration.py",
    "src/torad_tpu/kernels/moe/mixed.py",
    "src/torad_tpu/kernels/moe/bitplane.py",
    "src/torad_tpu/kernels/quantization/kv.py",
    "src/torad_tpu/kernels/attention/paged.py",
    "src/torad_tpu/kernels/primitives/router.py",
)


def extract_final_answer_text(decoded_text: str) -> str:
    """Strip Inkling thinking/reasoning preamble so needle scoring inspects only the final answer."""
    text = str(decoded_text)
    if "<|content_text|>" in text:
        text = text.rsplit("<|content_text|>", 1)[-1]
    elif "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    elif "<|content_thinking|>" in text or "<think>" in text:
        # Unclosed thinking block with no final answer emitted -> nothing to score
        return ""
    for stop_tag in ("<|content_model_end_sampling|>", "<|end_message|>", "<|endoftext|>"):
        if stop_tag in text:
            text = text.split(stop_tag, 1)[0]
    return text


def score_needle_bindings(
    decoded_text: str,
    kv_pairs: Sequence[tuple[str, str]],
) -> dict[str, bool]:
    """Score exact line-level `KEY = VALUE` bindings in the final answer (rejects thinking leaks & duplicates)."""
    answer_text = extract_final_answer_text(decoded_text)
    bound_values: dict[str, set[str]] = {}
    for line in answer_text.splitlines():
        m = _NEEDLE_LINE_RE.match(line)
        if m is not None:
            bound_values.setdefault(m.group("key"), set()).add(m.group("val"))
    return {
        key: (bound_values.get(key) == {val})
        for key, val in kv_pairs
    }


def compare_needle_results(
    base_needles: dict[str, Any],
    cand_needles: dict[str, Any],
    *,
    min_needle_parity: float = 1.0,
) -> dict[str, Any]:
    """Compare needle retrieval per depth; zero-baseline depths are uninformative, never 1.0 parity."""
    depths = sorted(set(base_needles.keys()) | set(cand_needles.keys()), key=lambda s: int(s))
    per_depth: dict[str, Any] = {}
    informative_parities: list[float] = []
    all_informative_passed = True
    uninformative_depths: list[str] = []

    for d_key in depths:
        b = base_needles[d_key]
        c = cand_needles[d_key]
        b_hits = int(b["score"])
        c_hits = int(c["score"])
        total = int(b["total"])
        b_map = b.get("hits") if isinstance(b.get("hits"), dict) else None
        c_map = c.get("hits") if isinstance(c.get("hits"), dict) else None
        if b_hits <= 0:
            uninformative_depths.append(d_key)
            all_informative_passed = False
            per_depth[d_key] = {
                "base_hits": b_hits,
                "cand_hits": c_hits,
                "total": total,
                "status": "uninformative_zero_baseline",
                "parity": None,
                "passed": False,
            }
        else:
            # Check individual key retention: losing a 95%-depth key cannot be masked by gaining a 10%-depth key!
            if b_map is not None and c_map is not None:
                base_keys = [k for k, ok in b_map.items() if ok]
                retained = sum(1 for k in base_keys if bool(c_map.get(k, False)))
                lost_keys = [k for k in base_keys if not bool(c_map.get(k, False))]
                parity = float(retained / float(max(1, len(base_keys))))
            else:
                lost_keys = []
                parity = float(min(1.0, c_hits / float(b_hits)))
            ok = parity >= float(min_needle_parity)
            informative_parities.append(parity)
            if not ok:
                all_informative_passed = False
            per_depth[d_key] = {
                "base_hits": b_hits,
                "cand_hits": c_hits,
                "total": total,
                "lost_keys": lost_keys,
                "status": "informative",
                "parity": parity,
                "passed": ok,
            }

    if not informative_parities or uninformative_depths:
        overall_parity: float | None = float(min(informative_parities)) if informative_parities else None
        all_passed = False
        status = "uninformative_zero_baseline" if not informative_parities else "partially_uninformative"
    else:
        overall_parity = float(min(informative_parities))
        all_passed = bool(all_informative_passed)
        status = "informative"

    return {
        "status": status,
        "per_depth": per_depth,
        "uninformative_depths": uninformative_depths,
        "overall_needle_parity": overall_parity,
        "all_needle_depths_passed": all_passed,
        "needle_hits_base": float(sum(int(base_needles[d]["score"]) for d in depths)),
        "needle_hits_cand": float(sum(int(cand_needles[d]["score"]) for d in depths)),
        "needle_total": float(sum(int(base_needles[d]["total"]) for d in depths)),
    }


def compute_run_cache_fingerprint(
    *,
    ckpt_uri: str,
    ckpt_manifest_bytes: bytes,
    expert_permutation_sha256: str,
    config: dict[str, Any],
    parity_prompts: dict[int, Sequence[int]],
    needle_prompts: dict[int, tuple[Sequence[int], Sequence[tuple[str, str]]]],
    coding_prompts: dict[int, Sequence[int]],
    batch_decode_prompts: dict[str, Any] | None = None,
    code_files: Sequence[str] = _BENCH_CODE_FILES,
    repo_root: Path = REPO_ROOT,
) -> str:
    """Bind cache identity to weights manifest, working-tree code bytes, config, and exact prompt tokens."""
    h = hashlib.sha256()
    h.update(b"torad-bench-cache-v2:")
    h.update(ckpt_uri.encode("utf-8"))
    h.update(b"\x00")
    h.update(ckpt_manifest_bytes)
    h.update(b"\x00")
    h.update(str(expert_permutation_sha256).encode("utf-8"))
    h.update(b"\x00")
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        git_head = "unknown"
    h.update(git_head.encode("utf-8"))
    h.update(b"\x00")
    for rel in code_files:
        p = repo_root / rel
        h.update(rel.encode("utf-8"))
        h.update(b":")
        if p.is_file():
            h.update(hashlib.sha256(p.read_bytes()).digest())
        else:
            h.update(b"MISSING")
        h.update(b"\x00")
    h.update(json.dumps(config, sort_keys=True).encode("utf-8"))
    h.update(b"\x00")
    for d in sorted(parity_prompts):
        h.update(f"p:{d}:".encode("utf-8"))
        h.update(np.asarray(parity_prompts[d], dtype="<i4").tobytes())
    for d in sorted(needle_prompts):
        toks_n, pairs_n = needle_prompts[d]
        h.update(f"n:{d}:".encode("utf-8"))
        h.update(np.asarray(toks_n, dtype="<i4").tobytes())
        h.update(json.dumps(list(pairs_n), sort_keys=True).encode("utf-8"))
    for d in sorted(coding_prompts):
        h.update(f"c:{d}:".encode("utf-8"))
        h.update(np.asarray(coding_prompts[d], dtype="<i4").tobytes())
    if batch_decode_prompts:
        for k_bd in sorted(batch_decode_prompts):
            entry = batch_decode_prompts[k_bd]
            h.update(f"bd:{k_bd}:".encode("utf-8"))
            h.update(json.dumps(entry.get("prefix_lens", [])).encode("utf-8"))
            h.update(str(entry.get("shared_prefix_pages", 0)).encode("utf-8"))
            for seq_bd in entry.get("sequences", []):
                h.update(np.asarray(seq_bd, dtype="<i4").tobytes())
    return h.hexdigest()[:24]


# ---------------------------------------------------------------------------
# 1. Real-World Unrepeated Coding / Tool-Use Corpus up to 400K+ Tokens
# ---------------------------------------------------------------------------
# Source roots that feed the code corpus. A frozen `--corpus-git-ref` may predate the `src/` layout,
# so each ref contributes whichever of these roots it actually has (`models`/`scripts` before it,
# `src`/`tools`/`benchmarks` after).
_CORPUS_ROOTS: tuple[str, ...] = ("models", "scripts", "src", "tools", "benchmarks")


def build_real_code_chunks(*, git_ref: str | None = None) -> list[tuple[str, str]]:
    """Collect real, unrepeated 64-line code chunks from Python stdlib + torad-tpu repo."""
    from benchmarks.claude_code_workload import stdlib_chunks

    chunks: list[tuple[str, str]] = list(stdlib_chunks())
    if git_ref:
        import io
        import tarfile

        in_ref = subprocess.check_output(
            ["git", "ls-tree", "--name-only", git_ref], cwd=str(REPO_ROOT), text=True,
        ).split()
        roots = [root for root in _CORPUS_ROOTS if root in in_ref]
        raw_tar = subprocess.check_output(
            ["git", "archive", "--format=tar", git_ref, *roots],
            cwd=str(REPO_ROOT),
        )
        by_rel: dict[str, str] = {}
        with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.endswith(".py"):
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        by_rel[member.name] = fobj.read().decode("utf-8", errors="ignore")
        for root in roots:
            for rel in sorted(k for k in by_rel if k.startswith(f"{root}/")):
                lines = by_rel[rel].splitlines(keepends=True)
                for first in range(0, len(lines), 64):
                    chunks.append((f"repo/{rel}:{first + 1}", "".join(lines[first : first + 64])))
        return chunks

    # Supplement with torad-tpu repository source files so we comfortably exceed 450K unique tokens
    for root_dir in (REPO_ROOT / root for root in _CORPUS_ROOTS):
        if not root_dir.is_dir():
            continue
        for path in sorted(root_dir.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            try:
                lines = path.read_text(encoding="utf-8", errors="ignore").splitlines(keepends=True)
            except OSError:
                continue
            rel = str(path.relative_to(REPO_ROOT))
            for first in range(0, len(lines), 64):
                chunks.append((f"repo/{rel}:{first + 1}", "".join(lines[first : first + 64])))
    return chunks


def _render_tool_history(
    tokenizer: Any,
    chunks: list[tuple[str, str]],
    target_tokens: int,
    *,
    start_offset: int = 0,
    needle_injections: dict[int, str] | None = None,
    final_user_question: str = (
        "Identify the most critical edge case or concurrency bug in the modules read above "
        "and sketch a concise regression test."
    ),
) -> list[int]:
    """Render an unrepeated Claude-Code-shaped multi-turn tool-read session at `~target_tokens`."""
    from torad_tpu.models.inkling2_small.chat import render_inkling2_prompt

    ordered = chunks[start_offset:] + chunks[:start_offset]

    def _encode_turn_block(i: int, where: str, content: str, extra_note: str | None = None) -> str:
        note = f"\n# NOTE: {extra_note}\n" if extra_note else ""
        return (
            f"### Read({where})\n"
            f"```python\n{content}{note}```\n"
        )

    # Pre-estimate tokens per chunk with fast batch tokenization to hit target_tokens cleanly
    header_sys = (
        "You are an expert systems engineer reviewing Python code in a multi-file repository. "
        "Answer accurately and cite exact file names, identifiers, and constants verbatim."
    )
    user_intro = "Review the following repository files read via tool calls:\n\n"

    # Build turns incrementally in batches until we reach target_tokens
    parts: list[str] = [user_intro]
    tok_count = len(tokenizer.encode(header_sys + user_intro, add_special_tokens=False).ids)
    used_chunks: list[tuple[str, str]] = []
    idx = 0
    while tok_count < max(512, target_tokens - 256) and idx < len(ordered):
        where, content = ordered[idx]
        blk = _encode_turn_block(idx, where, content)
        n_t = len(tokenizer.encode(blk, add_special_tokens=False).ids)
        if tok_count + n_t > target_tokens - 128 and len(used_chunks) > 0:
            break
        used_chunks.append((where, content))
        parts.append(blk)
        tok_count += n_t
        idx += 1

    # Optionally inject verbatim needles at requested fractional depths (by chunk index)
    if needle_injections:
        n_u = len(used_chunks)
        for pct_key, needle_text in sorted(needle_injections.items()):
            c_idx = max(0, min(n_u - 1, int(round((pct_key / 100.0) * (n_u - 1)))))
            where, content = used_chunks[c_idx]
            parts[1 + c_idx] = _encode_turn_block(c_idx, where, content, extra_note=needle_text)

    # Group into realistic multi-turn assistant/user messages (16 reads per turn)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": header_sys},
    ]
    stride = 16
    body_blocks = parts[1:]
    for t0 in range(0, len(body_blocks), stride):
        slice_txt = "".join(body_blocks[t0 : t0 + stride])
        messages.append({"role": "user", "content": (user_intro if t0 == 0 else "") + slice_txt})
        if t0 + stride < len(body_blocks):
            messages.append({
                "role": "assistant",
                "content": f"Read batch {t0 // stride + 1} ({min(stride, len(body_blocks) - t0)} modules). Continuing inspection.",
            })
    messages.append({"role": "user", "content": final_user_question})

    rendered = render_inkling2_prompt(messages, reasoning_effort="none")
    toks = list(tokenizer.encode(rendered, add_special_tokens=False).ids)
    return toks


def build_needle_scenario(
    tokenizer: Any,
    chunks: list[tuple[str, str]],
    target_tokens: int,
    seed: int,
) -> tuple[list[int], list[tuple[str, str]]]:
    """Build a multi-depth 5-needle verbatim retrieval prompt at `target_tokens` inside real Python code."""
    rng = np.random.default_rng(seed)
    tag = f"{int(rng.integers(1000, 9999))}"
    needles = [
        (10, "ALPHA_UUID", f"torad-uuid-{tag}-7f3a9c"),
        (30, "BETA_BUILD_SHA", f"build-sha-{tag}-e4b81d"),
        (50, "GAMMA_PORT_CODE", f"port-{int(rng.integers(20000, 59999))}-rev{tag}"),
        (75, "DELTA_ERR_TOKEN", f"ERR_RING_{tag}_X9Q"),
        (95, "EPSILON_VERSION", f"v9.{int(rng.integers(10, 99))}.{tag}-rc2"),
    ]
    injections = {
        pct: f"CONFIG_RECORD {key} = {val}" for pct, key, val in needles
    }
    question = (
        "List the exact verbatim values of all five CONFIG_RECORD entries found in the files above "
        "(ALPHA_UUID, BETA_BUILD_SHA, GAMMA_PORT_CODE, DELTA_ERR_TOKEN, EPSILON_VERSION). "
        "Output one `KEY = VALUE` per line with no extra commentary."
    )
    toks = _render_tool_history(
        tokenizer,
        chunks,
        target_tokens,
        start_offset=(seed * 31) % max(1, len(chunks)),
        needle_injections=injections,
        final_user_question=question,
    )
    return toks, [(k, v) for _, k, v in needles]


# ---------------------------------------------------------------------------
# 2. Fast Tail-Logit Teacher-Forced Evaluator (handles up to 400K in ~20s!)
# ---------------------------------------------------------------------------
def collect_tail_teacher_forced_logits_tpu(
    engine: Any,
    seq: Sequence[int],
    *,
    eval_tail_tokens: int = 512,
    prefill_chunk: int = 2048,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Prefill prefix `seq[:-eval_tail_tokens]` fast (`logits_mode='none'`), then collect exact
    full-vocab FP32 logits on the trailing `eval_tail_tokens` tokens (attending to full context!).

    Returns `(logits (eval_tail_tokens, V), target_ids (eval_tail_tokens,), prefill_tok_per_s)`.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    from torad_tpu.kernels.attention.dispatch import BLOCKSPEC_PAGE_SIZE
    from torad_tpu.kernels.moe.w4a8 import choose_moe_max_tiles
    from torad_tpu.models.inkling2_small.forward import _target_forward_core
    from torad_tpu.models.inkling2_small.config import N_LAYERS_PER_ATTN_RES_BLOCK, NUM_EXPERTS_PER_TOK

    seq_list = [int(t) for t in seq]
    inp_len = len(seq_list) - 1
    tail = min(int(eval_tail_tokens), inp_len)
    prefix_len = inp_len - tail

    w = engine.weights
    num_blocks = engine.num_layers // N_LAYERS_PER_ATTN_RES_BLOCK
    v_unpad = int(w.unpadded_vocab_size)
    pb = int(engine.PAGE_BUCKETS[0])

    cache = getattr(engine, "_parity_fn_cache", None)
    if cache is None:
        cache = {}
        engine._parity_fn_cache = cache

    def _get_fn(q_len: int, want_logits: bool):
        key = (q_len, want_logits, engine.global_kv_mode, type(w.moe).__name__)
        if key in cache:
            return cache[key]
        max_tiles = choose_moe_max_tiles(q_len, NUM_EXPERTS_PER_TOK, engine.experts_per_chip)
        n_splits = min(16, max(1, pb))

        def _body(
            token_embd, token_embd_norm, output_res_query, output_norm,
            lm_head_i8, lm_head_sc, swa_w, glob_w, moe_w, gkv, slots,
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens,
            write_phys_pages, write_page_offs, valid_tok_mask, n_valid_tokens,
        ):
            v_loc = int(token_embd.shape[1])
            new_gkv, new_slots, _, _, _, _, _, _, _, _, _, logits_loc = _target_forward_core(
                token_embd[0], token_embd_norm[0], output_res_query[0], output_norm[0],
                lm_head_i8[0], lm_head_sc[0],
                jax.tree.map(lambda a: a[0], swa_w),
                jax.tree.map(lambda a: a[0], glob_w),
                jax.tree.map(lambda a: a[0], moe_w),
                jax.tree.map(lambda a: a[0], gkv),
                jax.tree.map(lambda a: a[0], slots),
                tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens,
                write_phys_pages, write_page_offs,
                num_blocks=num_blocks,
                num_layers=engine.num_layers,
                v_loc=v_loc,
                group_size=int(w.group_size),
                log_scale_floor=int(w.log_scale_floor),
                log_scale_alpha=float(w.log_scale_alpha),
                situ_beta=float(w.situ_beta),
                situ_linear_beta=float(w.situ_linear_beta),
                qk_clip=float(w.qk_clip),
                rel_clip_thr=float(w.rel_clip),
                route_scale=float(w.route_scale),
                final_logit_softcapping=float(w.final_logit_softcapping),
                unpadded_vocab_size=v_unpad,
                moe_max_tiles=max_tiles,
                is_prefill=True,
                global_num_splits=n_splits,
                compute_greedy=False,
                compute_topk=False,
                logits_mode=("all" if want_logits else "none"),
                return_logits_loc=want_logits,
                compute_taps=False,
                update_conv_slots=True,
                update_swa_slots=True,
                valid_tok_mask=valid_tok_mask,
                n_valid_tokens=n_valid_tokens,
            )
            if want_logits:
                assert logits_loc is not None
                return (
                    jax.tree.map(lambda a: a[None, ...], new_gkv),
                    jax.tree.map(lambda a: a[None, ...], new_slots),
                    logits_loc[None, ...],
                )
            return (
                jax.tree.map(lambda a: a[None, ...], new_gkv),
                jax.tree.map(lambda a: a[None, ...], new_slots),
            )

        in_specs = (P("tp"),) * 11 + (P(),) * 10
        out_specs = (P("tp"), P("tp"), P("tp")) if want_logits else (P("tp"), P("tp"))
        fn = jax.jit(
            jax.shard_map(_body, mesh=engine.mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False),
            donate_argnums=(9, 10),
        )
        cache[key] = fn
        return fn

    n_pages_need = (len(seq_list) + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
    slot_id = engine._free_slots.pop()
    pages = [engine._free_pages.pop() for _ in range(n_pages_need)]
    engine.slots = engine._reset_slot_fn(engine.slots, jnp.int32(slot_id))
    bt_np = np.zeros((1, pb), dtype=np.int32)
    bt_np[0, :n_pages_need] = np.asarray(pages, dtype=np.int32)
    bt_dev = jax.device_put(bt_np, engine._sharding_rep)
    slot_dev = jax.device_put(np.asarray([slot_id], dtype=np.int32), engine._sharding_rep)
    vb_dev = jax.device_put(np.asarray([True], dtype=np.bool_), engine._sharding_rep)

    def _run_chunk(pos: int, take: int, pad_q: int, want_logits: bool):
        tok_np = np.zeros((1, pad_q), dtype=np.int32)
        tok_np[0, :take] = np.asarray(seq_list[pos : pos + take], dtype=np.int32)
        qpos_np = np.arange(pos, pos + pad_q, dtype=np.int32)[None, :]
        vtok_np = (np.arange(pad_q, dtype=np.int32) < take)[None, :]
        abs_idx = pos + np.arange(pad_q, dtype=np.int32)
        page_idx = np.clip(abs_idx // BLOCKSPEC_PAGE_SIZE, 0, n_pages_need - 1)
        w_phys = np.where(np.arange(pad_q) < take, np.asarray(pages, dtype=np.int32)[page_idx], 0)[None, :]
        w_off = np.where(np.arange(pad_q) < take, abs_idx % BLOCKSPEC_PAGE_SIZE, 0)[None, :]
        fn = _get_fn(pad_q, want_logits)
        res = fn(
            *engine._w_common,
            engine.gkv,
            engine.slots,
            jax.device_put(tok_np, engine._sharding_rep),
            jax.device_put(qpos_np, engine._sharding_rep),
            slot_dev,
            vb_dev,
            bt_dev,
            jax.device_put(np.asarray([pos + take], dtype=np.int32), engine._sharding_rep),
            jax.device_put(w_phys, engine._sharding_rep),
            jax.device_put(w_off, engine._sharding_rep),
            jax.device_put(vtok_np, engine._sharding_rep),
            jax.device_put(np.asarray([take], dtype=np.int32), engine._sharding_rep),
        )
        if want_logits:
            engine.gkv, engine.slots, lg_sharded = res
            lg_np = np.asarray(lg_sharded, dtype=np.float32)[:, 0, :take, :]
            return np.transpose(lg_np, (1, 0, 2)).reshape(take, -1)[:, :v_unpad]
        engine.gkv, engine.slots = res
        return None

    try:
        # 1. Fast prefix prefill (2048-token chunks, logits_mode="none")
        t_pf0 = time.perf_counter()
        pos = 0
        while pos < prefix_len:
            take = min(int(prefill_chunk), prefix_len - pos)
            pad_q = int(prefill_chunk) if take >= 1024 else (1024 if take > 512 else 512)
            _run_chunk(pos, take, pad_q, want_logits=False)
            pos += take
        if prefix_len > 0:
            jax.block_until_ready(engine.gkv.k_pages)
        pf_s = max(1e-6, time.perf_counter() - t_pf0)
        pf_tps = prefix_len / pf_s if prefix_len > 0 else 0.0

        # 2. Exact full-vocab teacher-forced tail chunk (`tail <= 512`)
        lg_tail = _run_chunk(prefix_len, tail, 512, want_logits=True)
        assert lg_tail is not None
        tgt_tail = np.asarray(seq_list[prefix_len + 1 : prefix_len + 1 + tail], dtype=np.int64)
        return lg_tail, tgt_tail, float(pf_tps)
    finally:
        engine._free_pages.extend(pages)
        engine._free_slots.append(slot_id)


def collect_batch_decode_parity_tpu(
    engine: Any,
    sequences: Sequence[Sequence[int]],
    *,
    prefix_lens: Sequence[int],
    decode_tokens: int = 12,
    shared_prefix_pages: int = 0,
    tag: str = "batch_decode",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compare deployed `B >= 2` production batch decode logits on identical tokens and page boundaries.

    Prefills each sequence with prefix caching enabled (sharing physical pages when
    `shared_prefix_pages > 0`), then steps `B` sequences together through `_target_forward_core`
    with `is_prefill=False, q_len=1` across decode-opened page boundaries, plus runs batched
    `decode_step_dspark` to verify multi-sequence speculative verify.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    from torad_tpu.kernels.attention.dispatch import BLOCKSPEC_PAGE_SIZE
    from torad_tpu.kernels.moe.w4a8 import choose_moe_max_tiles
    from torad_tpu.models.inkling2_small.forward import _target_forward_core
    from torad_tpu.models.inkling2_small.config import N_LAYERS_PER_ATTN_RES_BLOCK, NUM_EXPERTS_PER_TOK

    bsz = len(sequences)
    if bsz < 2:
        raise ValueError(f"Batch decode parity requires B >= 2, got {bsz}")
    if len(prefix_lens) != bsz:
        raise ValueError(f"prefix_lens length {len(prefix_lens)} != B={bsz}")

    seqs = [[int(t) for t in s] for s in sequences]
    p_lens = [int(pl) for pl in prefix_lens]
    for b in range(bsz):
        if len(seqs[b]) < p_lens[b] + int(decode_tokens) + 1:
            raise ValueError(
                f"Sequence {b} length {len(seqs[b])} < prefix_len ({p_lens[b]}) + decode_tokens ({decode_tokens}) + 1"
            )

    w = engine.weights
    num_blocks = engine.num_layers // N_LAYERS_PER_ATTN_RES_BLOCK
    v_unpad = int(w.unpadded_vocab_size)
    pb = int(engine.PAGE_BUCKETS[0])
    use_shared = int(shared_prefix_pages) > 0

    cache = getattr(engine, "_bdec_parity_fn_cache", None)
    if cache is None:
        cache = {}
        engine._bdec_parity_fn_cache = cache

    fn_key = (bsz, pb, use_shared, engine.global_kv_mode, type(w.moe).__name__)
    if fn_key not in cache:
        max_tiles = choose_moe_max_tiles(bsz, NUM_EXPERTS_PER_TOK, engine.experts_per_chip)
        n_splits = min(16, max(1, pb))

        def _body(
            token_embd, token_embd_norm, output_res_query, output_norm,
            lm_head_i8, lm_head_sc, swa_w, glob_w, moe_w, gkv, slots,
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens,
            write_phys_pages, write_page_offs, shared_pages_arr,
        ):
            v_loc = int(token_embd.shape[1])
            new_gkv, new_slots, _, _, _, _, _, _, _, _, _, logits_loc = _target_forward_core(
                token_embd[0], token_embd_norm[0], output_res_query[0], output_norm[0],
                lm_head_i8[0], lm_head_sc[0],
                jax.tree.map(lambda a: a[0], swa_w),
                jax.tree.map(lambda a: a[0], glob_w),
                jax.tree.map(lambda a: a[0], moe_w),
                jax.tree.map(lambda a: a[0], gkv),
                jax.tree.map(lambda a: a[0], slots),
                tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens,
                write_phys_pages, write_page_offs,
                num_blocks=num_blocks,
                num_layers=engine.num_layers,
                v_loc=v_loc,
                group_size=int(w.group_size),
                log_scale_floor=int(w.log_scale_floor),
                log_scale_alpha=float(w.log_scale_alpha),
                situ_beta=float(w.situ_beta),
                situ_linear_beta=float(w.situ_linear_beta),
                qk_clip=float(w.qk_clip),
                rel_clip_thr=float(w.rel_clip),
                route_scale=float(w.route_scale),
                final_logit_softcapping=float(w.final_logit_softcapping),
                unpadded_vocab_size=v_unpad,
                moe_max_tiles=max_tiles,
                is_prefill=False,
                global_num_splits=n_splits,
                compute_greedy=False,
                compute_topk=False,
                logits_mode="all",
                return_logits_loc=True,
                compute_taps=False,
                update_conv_slots=True,
                update_swa_slots=True,
                shared_prefix_pages=(shared_pages_arr if use_shared else 0),
            )
            assert logits_loc is not None
            return (
                jax.tree.map(lambda a: a[None, ...], new_gkv),
                jax.tree.map(lambda a: a[None, ...], new_slots),
                logits_loc[None, ...],
            )

        in_specs = (P("tp"),) * 11 + (P(),) * 9
        cache[fn_key] = jax.jit(
            jax.shard_map(
                _body,
                mesh=engine.mesh,
                in_specs=in_specs,
                out_specs=(P("tp"), P("tp"), P("tp")),
                check_vma=False,
            ),
            donate_argnums=(9, 10),
        )
    step_fn = cache[fn_key]

    sids = [f"__{tag}_{b}" for b in range(bsz)]
    logits_steps: list[np.ndarray] = []
    target_steps: list[np.ndarray] = []
    crossed_boundary = False
    actual_shared_pages = 0
    dspark_batch_mean_em = 0.0

    try:
        if use_shared:
            # Seed the exact shared prefix into TurnAwarePrefixCacheV3 so every session in the batch
            # deterministically hits and shares all `shared_prefix_pages` physical Far pages.
            seed_sid = f"__{tag}_seed"
            seed_len = int(shared_prefix_pages) * BLOCKSPEC_PAGE_SIZE
            _ = engine.prefill(seed_sid, seqs[0][:seed_len], temperature=0.0)
            engine.close_session(seed_sid, commit_turn=True)
            parker = getattr(engine, "_async_turn_parker", None)
            if parker is not None and parker.pending_count > 0:
                parker.flush()
        for b in range(bsz):
            _ = engine.prefill(sids[b], seqs[b][: p_lens[b]], temperature=0.0)
        sessions = [engine.sessions[sid] for sid in sids]
        if use_shared:
            min_pages = min(len(s.page_table) for s in sessions)
            for p_i in range(min_pages):
                if len({sessions[b].page_table[p_i] for b in range(bsz)}) == 1:
                    actual_shared_pages += 1
                else:
                    break
            if actual_shared_pages < int(shared_prefix_pages):
                raise RuntimeError(
                    f"Shared-prefix batch decode ({tag}) only shared {actual_shared_pages} pages, "
                    f"expected >= {shared_prefix_pages}"
                )
        init_pages = [len(s.page_table) for s in sessions]

        for step_t in range(int(decode_tokens)):
            tok_np = np.zeros((bsz, 1), dtype=np.int32)
            qpos_np = np.zeros((bsz, 1), dtype=np.int32)
            slot_np = np.zeros((bsz,), dtype=np.int32)
            vb_np = np.ones((bsz,), dtype=np.bool_)
            bt_np = np.zeros((bsz, pb), dtype=np.int32)
            sl_np = np.zeros((bsz,), dtype=np.int32)
            w_phys_np = np.zeros((bsz, 1), dtype=np.int32)
            w_off_np = np.zeros((bsz, 1), dtype=np.int32)
            tgt_step = np.zeros((bsz,), dtype=np.int64)

            for b, sess in enumerate(sessions):
                pos_b = p_lens[b] + step_t
                engine.ensure_pages(sess, pos_b + 1)
                tok_np[b, 0] = seqs[b][pos_b]
                qpos_np[b, 0] = pos_b
                slot_np[b] = sess.slot_id
                bt_np[b, : len(sess.page_table)] = np.asarray(sess.page_table, dtype=np.int32)
                sl_np[b] = pos_b + 1
                w_phys_np[b, 0] = sess.page_table[pos_b // BLOCKSPEC_PAGE_SIZE]
                w_off_np[b, 0] = pos_b % BLOCKSPEC_PAGE_SIZE
                if w_off_np[b, 0] == 0:
                    crossed_boundary = True
                tgt_step[b] = seqs[b][pos_b + 1]

            engine.gkv, engine.slots, lg_sharded = step_fn(
                *engine._w_common,
                engine.gkv,
                engine.slots,
                jax.device_put(tok_np, engine._sharding_rep),
                jax.device_put(qpos_np, engine._sharding_rep),
                jax.device_put(slot_np, engine._sharding_rep),
                jax.device_put(vb_np, engine._sharding_rep),
                jax.device_put(bt_np, engine._sharding_rep),
                jax.device_put(sl_np, engine._sharding_rep),
                jax.device_put(w_phys_np, engine._sharding_rep),
                jax.device_put(w_off_np, engine._sharding_rep),
                jax.device_put(np.int32(actual_shared_pages if use_shared else 0), engine._sharding_rep),
            )
            # lg_sharded: (C, B, 1, V_loc) -> (B, V_unpad)
            lg_np = np.asarray(lg_sharded, dtype=np.float32)[:, :, 0, :]
            lg_full = np.transpose(lg_np, (1, 0, 2)).reshape(bsz, -1)[:, :v_unpad]
            logits_steps.append(lg_full)
            target_steps.append(tgt_step)
            for b, sess in enumerate(sessions):
                sess.token_ids.append(int(tok_np[b, 0]))

        final_pages = [len(s.page_table) for s in sessions]
        if any(fp > ip for fp, ip in zip(final_pages, init_pages)):
            crossed_boundary = True

        # Also exercise batched DSpark speculative verify at B >= 2 on deployed engine!
        if engine.dspark_weights is not None:
            last_t = [seqs[b][p_lens[b] + int(decode_tokens)] for b in range(bsz)]
            em_tot = 0
            for _ in range(2):
                em_b = engine.decode_step_dspark(sids, last_t, temperatures=[0.0] * bsz)
                em_tot += sum(len(x) for x in em_b)
                last_t = [int(x[-1]) for x in em_b]
            dspark_batch_mean_em = em_tot / float(2 * bsz)
    finally:
        for sid in sids:
            if sid in engine.sessions:
                engine.close_session(sid, commit_turn=False)

    return (
        np.concatenate(logits_steps, axis=0),
        np.concatenate(target_steps, axis=0),
        {
            "batch_size": bsz,
            "decode_tokens_per_seq": int(decode_tokens),
            "shared_prefix_pages_requested": int(shared_prefix_pages),
            "shared_prefix_pages_actual": int(actual_shared_pages),
            "crossed_page_boundary": bool(crossed_boundary),
            "dspark_batch_mean_emitted": round(dspark_batch_mean_em, 3),
        },
    )


def run_budgeted_generation_v3(
    engine: Any,
    sid: str,
    first_tok: int,
    *,
    max_tokens: int,
    stop_token_ids: set[int],
) -> tuple[list[int], str, int, float]:
    """Generate up to `max_tokens` tokens with exact EOS stop/truncation and no premature step cap (#12)."""
    import jax

    gen_toks: list[int] = []
    stop_reason = "length"
    t0 = int(first_tok)
    if t0 in stop_token_ids:
        return [], "eos", 0, 0.0
    gen_toks.append(t0)
    steps = 0
    tok = t0
    jax.block_until_ready(engine.gkv.k_pages)
    t_dec = time.perf_counter()
    while len(gen_toks) < int(max_tokens):
        em = engine.decode_step_dspark([sid], [tok], temperatures=[0.0])[0]
        steps += 1
        for x in em:
            xi = int(x)
            if xi in stop_token_ids:
                stop_reason = "eos"
                break
            gen_toks.append(xi)
            if len(gen_toks) >= int(max_tokens):
                stop_reason = "length"
                break
        if stop_reason == "eos" or len(gen_toks) >= int(max_tokens):
            break
        tok = int(em[-1])
    jax.block_until_ready(engine.gkv.k_pages)
    dec_elapsed = max(1e-6, time.perf_counter() - t_dec)
    return gen_toks, stop_reason, steps, dec_elapsed


# ---------------------------------------------------------------------------
# 3. Real MoE Calibration Stats Collector & Fast TPU Mixed W3/W4 Converter
# ---------------------------------------------------------------------------
def collect_real_moe_calibration_tpu(
    engine: Any,
    calib_tokens: Sequence[int],
    *,
    chunk_size: int = 512,
    max_tokens: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect exact real `(L, E)` routing counts, `(L, D, D)` input Hessians, and `(L, C, I_loc, I_loc)` shard-local down Hessians."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    from torad_tpu.kernels.attention.dispatch import BLOCKSPEC_PAGE_SIZE
    from torad_tpu.kernels.moe.w4a8 import choose_moe_max_tiles
    from torad_tpu.models.inkling2_small.forward import _target_forward_core
    from torad_tpu.models.inkling2_small.config import HIDDEN_SIZE, N_LAYERS_PER_ATTN_RES_BLOCK, NUM_EXPERTS_PER_TOK

    seq = [int(t) for t in calib_tokens[:max_tokens]]
    n_tot = (len(seq) // chunk_size) * chunk_size
    seq = seq[:n_tot]
    if n_tot < chunk_size:
        raise ValueError(f"Need at least {chunk_size} calibration tokens, got {len(calib_tokens)}")

    w = engine.weights
    num_blocks = engine.num_layers // N_LAYERS_PER_ATTN_RES_BLOCK
    v_unpad = int(w.unpadded_vocab_size)
    pb = int(engine.PAGE_BUCKETS[0])
    max_tiles = choose_moe_max_tiles(chunk_size, NUM_EXPERTS_PER_TOK, engine.experts_per_chip)
    n_splits = min(16, max(1, pb))

    def _body(
        token_embd, token_embd_norm, output_res_query, output_norm,
        lm_head_i8, lm_head_sc, swa_w, glob_w, moe_w, gkv, slots,
        tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens,
        write_phys_pages, write_page_offs, valid_tok_mask, n_valid_tokens,
    ):
        v_loc = int(token_embd.shape[1])
        out = _target_forward_core(
            token_embd[0], token_embd_norm[0], output_res_query[0], output_norm[0],
            lm_head_i8[0], lm_head_sc[0],
            jax.tree.map(lambda a: a[0], swa_w),
            jax.tree.map(lambda a: a[0], glob_w),
            jax.tree.map(lambda a: a[0], moe_w),
            jax.tree.map(lambda a: a[0], gkv),
            jax.tree.map(lambda a: a[0], slots),
            tok_ids, q_positions, slot_ids, valid_batch, block_tables, seq_lens,
            write_phys_pages, write_page_offs,
            num_blocks=num_blocks,
            num_layers=engine.num_layers,
            v_loc=v_loc,
            group_size=int(w.group_size),
            log_scale_floor=int(w.log_scale_floor),
            log_scale_alpha=float(w.log_scale_alpha),
            situ_beta=float(w.situ_beta),
            situ_linear_beta=float(w.situ_linear_beta),
            qk_clip=float(w.qk_clip),
            rel_clip_thr=float(w.rel_clip),
            route_scale=float(w.route_scale),
            final_logit_softcapping=float(w.final_logit_softcapping),
            unpadded_vocab_size=v_unpad,
            moe_max_tiles=max_tiles,
            is_prefill=True,
            global_num_splits=n_splits,
            compute_greedy=False,
            compute_topk=False,
            logits_mode="none",
            return_logits_loc=False,
            compute_taps=False,
            update_conv_slots=True,
            update_swa_slots=True,
            valid_tok_mask=valid_tok_mask,
            n_valid_tokens=n_valid_tokens,
            collect_moe_calib=True,
        )
        new_gkv, new_slots = out[0], out[1]
        all_x_48, all_rc_48, all_hm_48 = out[12], out[13], out[14]
        return (
            jax.tree.map(lambda a: a[None, ...], new_gkv),
            jax.tree.map(lambda a: a[None, ...], new_slots),
            all_x_48[None, ...],
            all_rc_48[None, ...],
            all_hm_48[None, ...],
        )

    in_specs = (P("tp"),) * 11 + (P(),) * 10
    calib_fn = jax.jit(
        jax.shard_map(
            _body,
            mesh=engine.mesh,
            in_specs=in_specs,
            out_specs=(P("tp"), P("tp"), P("tp"), P("tp"), P("tp")),
            check_vma=False,
        ),
        donate_argnums=(9, 10),
    )

    @jax.jit
    def _xtx_layer(x_bf16):
        xf = x_bf16.astype(jnp.float32)
        return jnp.einsum("td,te->de", xf, xf, preferred_element_type=jnp.float32)

    n_pages_need = (n_tot + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
    slot_id = engine._free_slots.pop()
    pages = [engine._free_pages.pop() for _ in range(n_pages_need)]
    engine.slots = engine._reset_slot_fn(engine.slots, jnp.int32(slot_id))
    bt_np = np.zeros((1, pb), dtype=np.int32)
    bt_np[0, :n_pages_need] = np.asarray(pages, dtype=np.int32)
    bt_dev = jax.device_put(bt_np, engine._sharding_rep)
    slot_dev = jax.device_put(np.asarray([slot_id], dtype=np.int32), engine._sharding_rep)
    vb_dev = jax.device_put(np.asarray([True], dtype=np.bool_), engine._sharding_rep)

    num_layers = engine.num_layers
    num_chips = int(engine.num_chips)
    n_experts = int(w.swa.router_bias.shape[-1])
    i_loc = int(w.moe.w_dn_i4.shape[3]) if hasattr(w.moe, "w_dn_i4") else 1
    counts_acc = np.zeros((num_layers, n_experts), dtype=np.float64)
    hessians_acc = np.zeros((num_layers, HIDDEN_SIZE, HIDDEN_SIZE), dtype=np.float32)
    hessians_mid_acc = np.zeros((num_layers, num_chips, i_loc, i_loc), dtype=np.float32)
    n_mid_chunks = 0

    try:
        for pos in range(0, n_tot, chunk_size):
            tok_np = np.asarray(seq[pos : pos + chunk_size], dtype=np.int32)[None, :]
            qpos_np = np.arange(pos, pos + chunk_size, dtype=np.int32)[None, :]
            vtok_np = np.ones((1, chunk_size), dtype=np.bool_)
            abs_idx = pos + np.arange(chunk_size, dtype=np.int32)
            w_phys = np.asarray(pages, dtype=np.int32)[abs_idx // BLOCKSPEC_PAGE_SIZE][None, :]
            w_off = (abs_idx % BLOCKSPEC_PAGE_SIZE)[None, :]
            engine.gkv, engine.slots, x_shd, rc_shd, hm_shd = calib_fn(
                *engine._w_common,
                engine.gkv,
                engine.slots,
                jax.device_put(tok_np, engine._sharding_rep),
                jax.device_put(qpos_np, engine._sharding_rep),
                slot_dev,
                vb_dev,
                bt_dev,
                jax.device_put(np.asarray([pos + chunk_size], dtype=np.int32), engine._sharding_rep),
                jax.device_put(w_phys, engine._sharding_rep),
                jax.device_put(w_off, engine._sharding_rep),
                jax.device_put(vtok_np, engine._sharding_rep),
                jax.device_put(np.asarray([chunk_size], dtype=np.int32), engine._sharding_rep),
            )
            # Take chip 0 for replicated routing counts & layer inputs
            rc_0 = np.asarray(rc_shd.addressable_shards[0].data[0], dtype=np.float64)
            counts_acc += rc_0
            x_0 = x_shd.addressable_shards[0].data[0]
            for l in range(num_layers):
                hessians_acc[l] += np.asarray(_xtx_layer(x_0[l]), dtype=np.float32)
            # Take ALL chips' shard-local down-projection intermediate Grams (#19)
            hm_shards = _ordered_shards(hm_shd, num_chips)
            for c_idx, sh in enumerate(hm_shards):
                hm_c = np.asarray(sh.data[0], dtype=np.float32)
                if hm_c.shape == (num_layers, i_loc, i_loc):
                    hessians_mid_acc[:, c_idx] += hm_c
            n_mid_chunks += 1
            del x_shd, rc_shd, hm_shd
    finally:
        engine._free_pages.extend(pages)
        engine._free_slots.append(slot_id)

    hessians_acc /= float(max(1, n_tot))
    mid_denom = float(max(1, n_mid_chunks * min(chunk_size, 64) * NUM_EXPERTS_PER_TOK))
    hessians_mid_acc /= mid_denom
    return counts_acc, hessians_acc, hessians_mid_acc


def _pack_i4_jax(arr_i4: Any) -> Any:
    """Pack signed int4 array (last dim even) into exact 0.5 B/elem uint8 on TPU."""
    import jax
    import jax.numpy as jnp

    u = jax.lax.bitcast_convert_type(arr_i4.astype(jnp.int8), jnp.uint8) & jnp.uint8(0x0F)
    u2 = u.reshape(*arr_i4.shape[:-1], int(arr_i4.shape[-1]) // 2, 2)
    return (u2[..., 0] | (u2[..., 1] << jnp.uint8(4))).astype(jnp.uint8)


def _unpack_i4_jax(packed_u8: Any) -> Any:
    """Unpack uint8 nibble pairs back to exact signed int4 (last dim * 2) on TPU."""
    import jax.numpy as jnp

    lo = (packed_u8 & jnp.uint8(0x0F)).astype(jnp.int8)
    lo = jnp.where(lo >= jnp.int8(8), lo - jnp.int8(16), lo)
    hi = ((packed_u8 >> jnp.uint8(4)) & jnp.uint8(0x0F)).astype(jnp.int8)
    hi = jnp.where(hi >= jnp.int8(8), hi - jnp.int8(16), hi)
    return jnp.stack([lo, hi], axis=-1).reshape(*packed_u8.shape[:-1], int(packed_u8.shape[-1]) * 2).astype(jnp.int4)


def convert_w4_to_mixed_w3w4_on_tpu_fast(
    weights: Any,
    routing_counts: np.ndarray,
    hessians_in: np.ndarray,
    *,
    hessians_mid: np.ndarray | None = None,
    e_hot: int = 64,
    boundary_layers: Sequence[int] = (0, 1, 46, 47),
    damp_ratio: float = 0.01,
    e_batch: int = 64,
) -> tuple[Any, dict[str, Any]]:
    """4-chip parallel 1-layer dynamic-slice conversion of 594B W4A8 -> Mixed W3/W4 on TPU (~60s!).

    Uses `lax.dynamic_slice_in_dim(..., axis=1)` (+0.95 GiB/chip temp HBM3) inside 4-chip `shard_map`
    so all 4 TPU v5p chips slice, nibble-pack hot/boundary banks, and W3-quantize cold banks in parallel
    with shard-local down-projection GPTQ Hessians when `hessians_mid` `(L, C, I_loc, I_loc)` is supplied.
    """
    from concurrent.futures import ThreadPoolExecutor
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from torad_tpu.kernels.moe.mixed import (
        MixedW3W4TP4ExpertWeights,
        W3A8TP4ColdExpertWeights,
        plan_hot_cold_expert_permutation,
        precompute_gptq_block64_schur_np,
        quantize_w3_bank_jax,
    )
    from torad_tpu.kernels.moe.w4a8 import W4A8TP4ExpertWeights
    from torad_tpu.kernels.moe.placement import (
        compute_expert_permutation_sha256,
    )
    from tools.convert_mixed_w3w4_moe import permute_inkling2_routers_v3

    t0 = time.perf_counter()
    moe = weights.moe
    assert isinstance(moe, W4A8TP4ExpertWeights)
    num_chips, num_layers, num_experts, k_dim, n_gu = (int(d) for d in moe.w_gu_i4.shape)
    i_loc = int(moe.w_dn_i4.shape[3])
    d_dim = int(moe.w_dn_i4.shape[4])
    gu_sc_w4_rows = int(moe.w_gu_sc.shape[3])
    dn_sc_w4_rows = int(moe.w_dn_sc.shape[3])
    g_w4 = int(weights.group_size)
    n_g_gu = k_dim // g_w4
    n_g_dn = i_loc // g_w4
    e_cold = num_experts - int(e_hot)
    gu_sc_w3_rows = ((k_dim // 64 + 7) // 8) * 8
    dn_sc_w3_rows = ((i_loc // 64 + 7) // 8) * 8

    devs = list(jax.devices()[:num_chips])
    mesh = Mesh(np.array(devs), ("tp",))
    sh_tp = NamedSharding(mesh, P("tp"))
    sh_rep = NamedSharding(mesh, P())

    b_set = {int(l) for l in boundary_layers if 0 <= int(l) < num_layers}
    b_layers = [l for l in range(num_layers) if l in b_set]
    m_layers = [l for l in range(num_layers) if l not in b_set]
    n_mid = len(m_layers)
    n_bnd = len(b_layers)

    layer_is_boundary = np.zeros((num_layers,), dtype=np.bool_)
    layer_bank_idx = np.zeros((num_layers,), dtype=np.int32)
    perms = np.broadcast_to(np.arange(num_experts, dtype=np.int32)[None, :], (num_layers, num_experts)).copy()
    hot_coverages: list[float] = []

    for i_b, l in enumerate(b_layers):
        layer_is_boundary[l] = True
        layer_bank_idx[l] = i_b
    for i_m, l in enumerate(m_layers):
        layer_is_boundary[l] = False
        layer_bank_idx[l] = i_m
        p_l, cov_l = plan_hot_cold_expert_permutation(routing_counts[l], e_hot=e_hot)
        perms[l] = p_l
        hot_coverages.append(cov_l)

    t_ch0 = time.perf_counter()
    print(f"[w3w4_conv] Precomputing {n_mid} layer Block-64 Cholesky Schur matrices (mean hot coverage={np.mean(hot_coverages):.3f})...", flush=True)
    has_down_gptq = (
        hessians_mid is not None
        and np.asarray(hessians_mid).shape == (num_layers, num_chips, i_loc, i_loc)
    )
    if hessians_mid is not None and not has_down_gptq:
        raise ValueError(
            f"Expected shard-local hessians_mid shape {(num_layers, num_chips, i_loc, i_loc)}, "
            f"got {np.asarray(hessians_mid).shape}"
        )
    with ThreadPoolExecutor(max_workers=min(32, max(1, n_mid))) as pool:
        schur_futs = {
            l: pool.submit(precompute_gptq_block64_schur_np, hessians_in[l], damp_ratio=damp_ratio)
            for l in m_layers
        }
        schur_mid_futs = (
            {
                (l, c): pool.submit(precompute_gptq_block64_schur_np, hessians_mid[l, c], damp_ratio=damp_ratio)
                for l in m_layers
                for c in range(num_chips)
            }
            if has_down_gptq
            else {}
        )
        schur_by_layer = {l: fut.result() for l, fut in schur_futs.items()}
        schur_mid_by_layer = (
            {
                l: np.stack([schur_mid_futs[(l, c)].result() for c in range(num_chips)], axis=0)
                for l in m_layers
            }
            if has_down_gptq
            else {}
        )
    print(
        f"[w3w4_conv] Cholesky precompute done in {time.perf_counter() - t_ch0:.1f}s "
        f"(down_gptq_calibrated={has_down_gptq})",
        flush=True,
    )

    @jax.jit
    def _unpack_one_dev(pk_u8):
        return _unpack_i4_jax(pk_u8)

    def _upload_sharded(per_chip_np: list[np.ndarray], dtype: Any) -> jax.Array:
        arrs = []
        for c in range(num_chips):
            with jax.default_device(devs[c]):
                arrs.append(jax.device_put(jnp.asarray(per_chip_np[c][None, ...], dtype=dtype), devs[c]))
        shape = (num_chips,) + tuple(int(d) for d in per_chip_np[0].shape)
        return jax.make_array_from_single_device_arrays(shape, sh_tp, arrs)

    def _upload_i4_from_packed(per_chip_pk: list[np.ndarray]) -> jax.Array:
        arrs = []
        for c in range(num_chips):
            with jax.default_device(devs[c]):
                pk_dev = jax.device_put(jnp.asarray(per_chip_pk[c][None, ...], dtype=jnp.uint8), devs[c])
                u_i4 = _unpack_one_dev(pk_dev)
                jax.block_until_ready(u_i4)
                pk_dev.delete()
                arrs.append(u_i4)
        s0 = per_chip_pk[0].shape
        shape = (num_chips,) + tuple(int(d) for d in s0[:-1]) + (int(s0[-1]) * 2,)
        return jax.make_array_from_single_device_arrays(shape, sh_tp, arrs)

    def _pull_sharded_to_host(arr: jax.Array) -> list[np.ndarray]:
        sh = _ordered_shards(arr, num_chips)
        out = [np.array(s.data[0], copy=True) for s in sh]
        arr.delete()
        return out

    # 4-chip parallel 1-layer slice + nibble pack (boundary / hot) and W3 quantization (cold)!
    @jax.jit
    def _slice_pack_layer_tp4(w_i4_5d, w_sc_5d, layer_i):
        def _chip(wi, ws, li):
            w_l = jax.lax.dynamic_slice_in_dim(wi[0], li, 1, axis=0)[0]
            s_l = jax.lax.dynamic_slice_in_dim(ws[0], li, 1, axis=0)[0]
            return _pack_i4_jax(w_l)[None, ...], s_l[None, ...]

        return jax.shard_map(
            _chip, mesh=mesh, in_specs=(P("tp"), P("tp"), P()), out_specs=(P("tp"), P("tp")), check_vma=False
        )(w_i4_5d, w_sc_5d, layer_i)

    @jax.jit
    def _slice_layer_raw_tp4(w_i4_5d, w_sc_5d, layer_i):
        def _chip(wi, ws, li):
            w_l = jax.lax.dynamic_slice_in_dim(wi[0], li, 1, axis=0)[0]
            s_l = jax.lax.dynamic_slice_in_dim(ws[0], li, 1, axis=0)[0]
            return w_l[None, ...], s_l[None, ...]

        return jax.shard_map(
            _chip, mesh=mesh, in_specs=(P("tp"), P("tp"), P()), out_specs=(P("tp"), P("tp")), check_vma=False
        )(w_i4_5d, w_sc_5d, layer_i)

    @jax.jit
    def _extract_hot_pack_tp4(w_l_4d, s_l_4d, hot_ids_1d):
        def _chip(wl, sl, hids):
            wh = wl[0][hids]
            sh = sl[0][hids]
            return _pack_i4_jax(wh)[None, ...], sh[None, ...]

        return jax.shard_map(
            _chip, mesh=mesh, in_specs=(P("tp"), P("tp"), P()), out_specs=(P("tp"), P("tp")), check_vma=False
        )(w_l_4d, s_l_4d, hot_ids_1d)

    @jax.jit
    def _quant_gu_slice_tp4(w_l_4d, s_l_4d, cold_ids_b, schur_m):
        def _chip(wl, sl, cids, sm):
            gu_i4 = wl[0][cids]
            gu_sc = sl[0][cids]
            eb = int(gu_i4.shape[0])
            w_f32 = (
                gu_i4.astype(jnp.float32).reshape(eb, n_g_gu, g_w4, n_gu)
                * gu_sc[:, :n_g_gu, None, :].astype(jnp.float32)
            ).reshape(eb, k_dim, n_gu)
            u8, sc = quantize_w3_bank_jax(w_f32, schur_mats=sm)
            return u8[None, ...], sc[None, ...]

        return jax.shard_map(
            _chip, mesh=mesh, in_specs=(P("tp"), P("tp"), P(), P()), out_specs=(P("tp"), P("tp")), check_vma=False
        )(w_l_4d, s_l_4d, cold_ids_b, schur_m)

    @jax.jit
    def _quant_dn_slice_tp4(w_l_4d, s_l_4d, cold_ids_b, schur_mid_tp):
        def _chip(wl, sl, cids, sm):
            dn_i4 = wl[0][cids]
            dn_sc = sl[0][cids]
            eb = int(dn_i4.shape[0])
            w_f32 = (
                dn_i4.astype(jnp.float32).reshape(eb, n_g_dn, g_w4, d_dim)
                * dn_sc[:, :n_g_dn, None, :].astype(jnp.float32)
            ).reshape(eb, i_loc, d_dim)
            u8, sc = quantize_w3_bank_jax(w_f32, schur_mats=(sm[0] if has_down_gptq else None))
            return u8[None, ...], sc[None, ...]

        return jax.shard_map(
            _chip, mesh=mesh, in_specs=(P("tp"), P("tp"), P(), P("tp")), out_specs=(P("tp"), P("tp")), check_vma=False
        )(w_l_4d, s_l_4d, cold_ids_b, schur_mid_tp)

    sc_np_dtype = np.asarray(moe.w_gu_sc.addressable_shards[0].data[0, 0, 0, :1, :1]).dtype

    # ---------------- PHASE A: Gate+Up (`w_gu`) — 4-chip parallel on TPU ----------------
    print("[w3w4_conv] Phase A: 4-chip parallel dynamic-slice w_gu -> Mixed W3/W4...", flush=True)
    b_gu_i4_pk = [np.empty((n_bnd, num_experts, k_dim, n_gu // 2), dtype=np.uint8) for _ in range(num_chips)]
    b_gu_sc_h = [np.empty((n_bnd, num_experts, gu_sc_w4_rows, n_gu), dtype=sc_np_dtype) for _ in range(num_chips)]
    for i_b, l in enumerate(b_layers):
        pk_dev, sc_dev = _slice_pack_layer_tp4(moe.w_gu_i4, moe.w_gu_sc, jax.device_put(jnp.int32(l), sh_rep))
        pk_h = _pull_sharded_to_host(pk_dev)
        sc_h = _pull_sharded_to_host(sc_dev)
        for c in range(num_chips):
            b_gu_i4_pk[c][i_b] = pk_h[c]
            b_gu_sc_h[c][i_b] = sc_h[c]

    hot_gu_i4_pk = [np.empty((n_mid, e_hot, k_dim, n_gu // 2), dtype=np.uint8) for _ in range(num_chips)]
    hot_gu_sc_h = [np.empty((n_mid, e_hot, gu_sc_w4_rows, n_gu), dtype=sc_np_dtype) for _ in range(num_chips)]
    cold_gu_u8_h = [np.empty((n_mid, e_cold, 3 * k_dim // 8, n_gu), dtype=np.uint8) for _ in range(num_chips)]
    cold_gu_sc_h = [np.empty((n_mid, e_cold, gu_sc_w3_rows, n_gu), dtype=sc_np_dtype) for _ in range(num_chips)]

    for m_i, l in enumerate(m_layers):
        t_l = time.perf_counter()
        w_l, s_l = _slice_layer_raw_tp4(moe.w_gu_i4, moe.w_gu_sc, jax.device_put(jnp.int32(l), sh_rep))
        hot_ids_d = jax.device_put(jnp.asarray(perms[l][:e_hot], dtype=jnp.int32), sh_rep)
        h_pk_d, h_sc_d = _extract_hot_pack_tp4(w_l, s_l, hot_ids_d)
        h_pk_h = _pull_sharded_to_host(h_pk_d)
        h_sc_h = _pull_sharded_to_host(h_sc_d)
        for c in range(num_chips):
            hot_gu_i4_pk[c][m_i] = h_pk_h[c]
            hot_gu_sc_h[c][m_i] = h_sc_h[c]

        cold_ids = perms[l][e_hot:]
        schur_d = jax.device_put(schur_by_layer[l], sh_rep)
        for eb0 in range(0, e_cold, e_batch):
            eb1 = min(e_cold, eb0 + e_batch)
            cids_d = jax.device_put(jnp.asarray(cold_ids[eb0:eb1], dtype=jnp.int32), sh_rep)
            c_u8_d, c_sc_d = _quant_gu_slice_tp4(w_l, s_l, cids_d, schur_d)
            c_u8_h = _pull_sharded_to_host(c_u8_d)
            c_sc_h = _pull_sharded_to_host(c_sc_d)
            for c in range(num_chips):
                cold_gu_u8_h[c][m_i, eb0:eb1] = c_u8_h[c]
                cold_gu_sc_h[c][m_i, eb0:eb1] = c_sc_h[c]
            cids_d.delete()
        hot_ids_d.delete()
        schur_d.delete()
        w_l.delete()
        s_l.delete()
        if (m_i + 1) % 8 == 0 or (m_i + 1) == n_mid:
            print(f"[w3w4_conv] Phase A w_gu layer {l} ({m_i + 1}/{n_mid}) done in {time.perf_counter() - t_l:.2f}s", flush=True)

    del schur_by_layer
    moe.w_gu_i4.delete()
    moe.w_gu_sc.delete()
    gc.collect()
    u_a, lim_a = _chip0_hbm_gib()
    print(f"[w3w4_conv] Phase A freed W4 w_gu -> chip0 HBM3: {u_a:.2f} / {lim_a:.2f} GiB", flush=True)

    hot_gu_i4_dev = _upload_i4_from_packed(hot_gu_i4_pk)
    del hot_gu_i4_pk
    b_gu_i4_dev = _upload_i4_from_packed(b_gu_i4_pk)
    del b_gu_i4_pk
    cold_gu_u8_dev = _upload_sharded(cold_gu_u8_h, jnp.uint8)
    del cold_gu_u8_h
    b_gu_sc_dev = _upload_sharded(b_gu_sc_h, jnp.bfloat16)
    hot_gu_sc_dev = _upload_sharded(hot_gu_sc_h, jnp.bfloat16)
    cold_gu_sc_dev = _upload_sharded(cold_gu_sc_h, jnp.bfloat16)
    del b_gu_sc_h, hot_gu_sc_h, cold_gu_sc_h
    gc.collect()
    u_a2, _ = _chip0_hbm_gib()
    print(f"[w3w4_conv] Phase A uploaded Mixed w_gu -> chip0 HBM3: {u_a2:.2f} / {lim_a:.2f} GiB", flush=True)

    # ---------------- PHASE B: Down (`w_dn`) — 4-chip parallel on TPU ----------------
    print("[w3w4_conv] Phase B: 4-chip parallel dynamic-slice w_dn -> Mixed W3/W4...", flush=True)
    b_dn_i4_pk = [np.empty((n_bnd, num_experts, i_loc, d_dim // 2), dtype=np.uint8) for _ in range(num_chips)]
    b_dn_sc_h = [np.empty((n_bnd, num_experts, dn_sc_w4_rows, d_dim), dtype=sc_np_dtype) for _ in range(num_chips)]
    for i_b, l in enumerate(b_layers):
        pk_dev, sc_dev = _slice_pack_layer_tp4(moe.w_dn_i4, moe.w_dn_sc, jax.device_put(jnp.int32(l), sh_rep))
        pk_h = _pull_sharded_to_host(pk_dev)
        sc_h = _pull_sharded_to_host(sc_dev)
        for c in range(num_chips):
            b_dn_i4_pk[c][i_b] = pk_h[c]
            b_dn_sc_h[c][i_b] = sc_h[c]

    hot_dn_i4_pk = [np.empty((n_mid, e_hot, i_loc, d_dim // 2), dtype=np.uint8) for _ in range(num_chips)]
    hot_dn_sc_h = [np.empty((n_mid, e_hot, dn_sc_w4_rows, d_dim), dtype=sc_np_dtype) for _ in range(num_chips)]
    cold_dn_u8_h = [np.empty((n_mid, e_cold, 3 * i_loc // 8, d_dim), dtype=np.uint8) for _ in range(num_chips)]
    cold_dn_sc_h = [np.empty((n_mid, e_cold, dn_sc_w3_rows, d_dim), dtype=sc_np_dtype) for _ in range(num_chips)]

    for m_i, l in enumerate(m_layers):
        t_l = time.perf_counter()
        w_l, s_l = _slice_layer_raw_tp4(moe.w_dn_i4, moe.w_dn_sc, jax.device_put(jnp.int32(l), sh_rep))
        hot_ids_d = jax.device_put(jnp.asarray(perms[l][:e_hot], dtype=jnp.int32), sh_rep)
        h_pk_d, h_sc_d = _extract_hot_pack_tp4(w_l, s_l, hot_ids_d)
        h_pk_h = _pull_sharded_to_host(h_pk_d)
        h_sc_h = _pull_sharded_to_host(h_sc_d)
        for c in range(num_chips):
            hot_dn_i4_pk[c][m_i] = h_pk_h[c]
            hot_dn_sc_h[c][m_i] = h_sc_h[c]

        cold_ids = perms[l][e_hot:]
        schur_mid_d = (
            jax.device_put(schur_mid_by_layer[l], sh_tp)
            if has_down_gptq
            else jax.device_put(np.zeros((num_chips, 1), dtype=np.float32), sh_tp)
        )
        for eb0 in range(0, e_cold, e_batch):
            eb1 = min(e_cold, eb0 + e_batch)
            cids_d = jax.device_put(jnp.asarray(cold_ids[eb0:eb1], dtype=jnp.int32), sh_rep)
            c_u8_d, c_sc_d = _quant_dn_slice_tp4(w_l, s_l, cids_d, schur_mid_d)
            c_u8_h = _pull_sharded_to_host(c_u8_d)
            c_sc_h = _pull_sharded_to_host(c_sc_d)
            for c in range(num_chips):
                cold_dn_u8_h[c][m_i, eb0:eb1] = c_u8_h[c]
                cold_dn_sc_h[c][m_i, eb0:eb1] = c_sc_h[c]
            cids_d.delete()
        schur_mid_d.delete()
        hot_ids_d.delete()
        w_l.delete()
        s_l.delete()
        if (m_i + 1) % 8 == 0 or (m_i + 1) == n_mid:
            print(f"[w3w4_conv] Phase B w_dn layer {l} ({m_i + 1}/{n_mid}) done in {time.perf_counter() - t_l:.2f}s", flush=True)

    moe.w_dn_i4.delete()
    moe.w_dn_sc.delete()
    del moe
    gc.collect()
    u_b, _ = _chip0_hbm_gib()
    print(f"[w3w4_conv] Phase B freed W4 w_dn -> chip0 HBM3: {u_b:.2f} / {lim_a:.2f} GiB", flush=True)

    hot_dn_i4_dev = _upload_i4_from_packed(hot_dn_i4_pk)
    del hot_dn_i4_pk
    b_dn_i4_dev = _upload_i4_from_packed(b_dn_i4_pk)
    del b_dn_i4_pk
    cold_dn_u8_dev = _upload_sharded(cold_dn_u8_h, jnp.uint8)
    del cold_dn_u8_h
    b_dn_sc_dev = _upload_sharded(b_dn_sc_h, jnp.bfloat16)
    hot_dn_sc_dev = _upload_sharded(hot_dn_sc_h, jnp.bfloat16)
    cold_dn_sc_dev = _upload_sharded(cold_dn_sc_h, jnp.bfloat16)
    del b_dn_sc_h, hot_dn_sc_h, cold_dn_sc_h
    gc.collect()

    mixed_moe = MixedW3W4TP4ExpertWeights(
        w4_boundary=W4A8TP4ExpertWeights(
            w_gu_i4=b_gu_i4_dev,
            w_gu_sc=b_gu_sc_dev,
            w_dn_i4=b_dn_i4_dev,
            w_dn_sc=b_dn_sc_dev,
        ),
        w4_hot=W4A8TP4ExpertWeights(
            w_gu_i4=hot_gu_i4_dev,
            w_gu_sc=hot_gu_sc_dev,
            w_dn_i4=hot_dn_i4_dev,
            w_dn_sc=hot_dn_sc_dev,
        ),
        w3_cold=W3A8TP4ColdExpertWeights(
            w_gu_u8=cold_gu_u8_dev,
            w_gu_sc=cold_gu_sc_dev,
            w_dn_u8=cold_dn_u8_dev,
            w_dn_sc=cold_dn_sc_dev,
        ),
        layer_is_boundary=_upload_sharded([layer_is_boundary] * num_chips, jnp.bool_),
        layer_bank_idx=_upload_sharded([layer_bank_idx] * num_chips, jnp.int32),
    )

    perm_sha = compute_expert_permutation_sha256(perms)
    permuted = permute_inkling2_routers_v3(weights, perms, sharding=sh_tp)
    out_weights = permuted._replace(moe=mixed_moe, expert_permutation_sha256=perm_sha)
    elapsed_s = time.perf_counter() - t0
    return out_weights, {
        "e_hot": int(e_hot),
        "boundary_layers": b_layers,
        "mean_hot_route_coverage": float(np.mean(hot_coverages)),
        "min_hot_route_coverage": float(np.min(hot_coverages)),
        "max_hot_route_coverage": float(np.max(hot_coverages)),
        "expert_permutation_sha256": perm_sha,
        "gate_up_gptq_calibrated": True,
        "down_gptq_calibrated": bool(has_down_gptq),
        "calibration_mode": (
            "full_gate_up_and_down_gptq" if has_down_gptq else "gate_up_only_gptq_down_uncalibrated"
        ),
        "convert_elapsed_s": round(elapsed_s, 1),
    }


def _ordered_shards(arr: Any, num_chips: int) -> list[Any]:
    by_idx = {}
    for s in arr.addressable_shards:
        idx0 = s.index[0]
        c = int(idx0.start or 0) if isinstance(idx0, slice) else int(idx0)
        by_idx[c] = s
    return [by_idx[c] for c in range(num_chips)]


def _chip0_hbm_gib() -> tuple[float, float]:
    import jax

    st = jax.devices()[0].memory_stats() or {}
    return st.get("bytes_in_use", 0) / (1024**3), st.get("bytes_limit", 0) / (1024**3)


# ---------------------------------------------------------------------------
# 4. Arm Runner (Warmup + Parity Depths + Batch Decode + Needles + DSpark)
# ---------------------------------------------------------------------------
def _warmup_arm_shapes(
    eng: Any,
    sample_seq: Sequence[int],
    *,
    eval_tail_tokens: int,
    shared_prefix_pages: int = 2,
) -> float:
    """Compile and warm identical prefill, eval-tail, B=1 DSpark, and B=2 batch-decode shapes (#29)."""
    import jax

    t0 = time.perf_counter()
    # Warm prefill + eval-tail parity executables
    w_len = min(len(sample_seq), max(2560, int(eval_tail_tokens) + 2048))
    _ = collect_tail_teacher_forced_logits_tpu(eng, sample_seq[:w_len], eval_tail_tokens=eval_tail_tokens)
    # Warm single-session prefill + DSpark decode
    w_sid = "__warmup_b1"
    w_tok = eng.prefill(w_sid, list(sample_seq[:1024]), temperature=0.0)
    if eng.dspark_weights is not None:
        _ = eng.decode_step_dspark([w_sid], [int(w_tok)], temperatures=[0.0])
    eng.close_session(w_sid, commit_turn=False)
    # Warm B=2 shared & independent batch-decode executables
    w_bd_len = min(len(sample_seq), max(2064, shared_prefix_pages * 1024 + 24))
    w_pref = w_bd_len - 8
    _ = collect_batch_decode_parity_tpu(
        eng,
        [sample_seq[:w_bd_len], sample_seq[:w_bd_len]],
        prefix_lens=[w_pref, w_pref],
        decode_tokens=2,
        shared_prefix_pages=0,
        tag="warmup_indep",
    )
    _ = collect_batch_decode_parity_tpu(
        eng,
        [sample_seq[:w_bd_len], sample_seq[:w_bd_len]],
        prefix_lens=[w_pref, w_pref],
        decode_tokens=2,
        shared_prefix_pages=shared_prefix_pages,
        tag="warmup_shared",
    )
    if eng.prefix_cache is not None:
        eng.clear_idle_prefix_cache()
    jax.block_until_ready(eng.gkv.k_pages)
    return float(time.perf_counter() - t0)


def _shutdown_engine_release_hbm(eng: Any) -> None:
    """Close and join LiveTPUv3Engine background workers and release KV/slot HBM buffers cleanly.

    Prevents `_async_turn_parker` / `_async_snapshotter` bound-method cycles from pinning prior-arm
    W4 weights in TPU HBM3 across arms.
    """
    import jax

    for attr in ("_async_turn_parker", "_async_snapshotter"):
        worker = getattr(eng, attr, None)
        if worker is not None:
            for m_name in ("close", "stop", "shutdown"):
                fn = getattr(worker, m_name, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
                    break
            try:
                setattr(eng, attr, None)
            except Exception:
                pass
    for attr in ("_parity_fn_cache", "_w_common"):
        if hasattr(eng, attr):
            try:
                setattr(eng, attr, {} if attr == "_parity_fn_cache" else ())
            except Exception:
                pass
    for attr in ("gkv", "slots"):
        buf = getattr(eng, attr, None)
        if buf is not None:
            jax.tree.map(lambda a: a.delete() if hasattr(a, "delete") else None, buf)
            try:
                setattr(eng, attr, None)
            except Exception:
                pass
    try:
        eng.weights = None
    except Exception:
        pass
    gc.collect()


def run_arm_eval(
    arm_name: str,
    weights: Any,
    dspark_w: Any,
    tokenizer: Any,
    *,
    kv_mode: str,
    parity_prompts: dict[int, list[int]],
    needle_prompts: dict[int, tuple[list[int], list[tuple[str, str]]]],
    coding_prompts: dict[int, list[int]],
    batch_decode_prompts: dict[str, dict[str, Any]],
    eval_tail_tokens: int = 512,
    needle_max_tokens: int = 160,
    dspark_steps: int = 32,
    collect_calib: bool = False,
) -> dict[str, Any]:
    import jax
    from torad_tpu.engine.executor import LiveTPUv3Engine
    from torad_tpu.scheduler.loop import resolve_stop_token_ids

    print(f"\n==================== ARM: {arm_name} (kv_mode={kv_mode}) ====================", flush=True)
    hbm_w_used, hbm_lim = _chip0_hbm_gib()
    print(f"[{arm_name}] Pre-engine HBM3 chip0: {hbm_w_used:.2f} / {hbm_lim:.2f} GiB", flush=True)

    max_prompt_len = max(
        [len(p) for p in parity_prompts.values()]
        + [len(p) for p, _ in needle_prompts.values()]
        + [len(p) for p in coding_prompts.values()]
        + [len(s) for spec in batch_decode_prompts.values() for s in spec["sequences"]]
    )
    max_ctx = ((max_prompt_len + 2048) // 1024) * 1024
    need_pages = max((max_ctx // 1024) + 32, 64)
    stop_ids = set(resolve_stop_token_ids(tokenizer))

    from contextlib import ExitStack

    eng = LiveTPUv3Engine(
        weights,
        dspark_weights=dspark_w,
        max_context=max_ctx,
        max_slots=4,
        global_kv_pages=need_pages,
        global_kv_mode=kv_mode,
        stop_token_ids=tuple(sorted(stop_ids)),
        enable_prefix_cache=True,
    )
    with ExitStack() as _eng_guard:
        _eng_guard.callback(_shutdown_engine_release_hbm, eng)
        hbm_eng_used, _ = _chip0_hbm_gib()
        print(f"[{arm_name}] Post-engine HBM3 chip0 ({need_pages} pages, max_ctx={max_ctx}): {hbm_eng_used:.2f} / {hbm_lim:.2f} GiB", flush=True)
        return _run_arm_eval_body(
            eng, arm_name, kv_mode, tokenizer, stop_ids,
            parity_prompts, needle_prompts, coding_prompts, batch_decode_prompts,
            eval_tail_tokens=eval_tail_tokens, needle_max_tokens=needle_max_tokens,
            dspark_steps=dspark_steps, collect_calib=collect_calib,
            hbm_w_used=hbm_w_used, hbm_lim=hbm_lim,
        )


def _run_arm_eval_body(
    eng: Any,
    arm_name: str,
    kv_mode: str,
    tokenizer: Any,
    stop_ids: set[int],
    parity_prompts: dict[int, list[int]],
    needle_prompts: dict[int, tuple[list[int], list[tuple[str, str]]]],
    coding_prompts: dict[int, list[int]],
    batch_decode_prompts: dict[str, dict[str, Any]],
    *,
    eval_tail_tokens: int,
    needle_max_tokens: int,
    dspark_steps: int,
    collect_calib: bool,
    hbm_w_used: float,
    hbm_lim: float,
) -> dict[str, Any]:
    import jax

    # 0) Explicit untimed warmup of every executable shape before steady-state timing (#29)
    sample_seq = parity_prompts[max(parity_prompts.keys())]
    warmup_s = _warmup_arm_shapes(eng, sample_seq, eval_tail_tokens=eval_tail_tokens)
    print(f"[{arm_name}] Warmup/compile completed separately in {warmup_s:.1f}s", flush=True)

    # 1) Teacher-forced full-vocab tail logits across ALL context depths up to ~393K
    depth_logits: dict[int, np.ndarray] = {}
    depth_targets: dict[int, np.ndarray] = {}
    depth_pf_tps: dict[int, float] = {}
    for depth, seq in sorted(parity_prompts.items()):
        jax.block_until_ready(eng.gkv.k_pages)
        t0 = time.perf_counter()
        lg, tgt, pf_tps = collect_tail_teacher_forced_logits_tpu(
            eng, seq, eval_tail_tokens=eval_tail_tokens
        )
        jax.block_until_ready(eng.gkv.k_pages)
        depth_logits[depth] = lg
        depth_targets[depth] = tgt
        depth_pf_tps[depth] = pf_tps
        print(
            f"[{arm_name}] Parity depth={len(seq):,} tok (tail={len(tgt)}): "
            f"prefill={pf_tps:,.0f} tok/s, elapsed={time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    # 1b) Production B >= 2 batch-decode parity (shared prefix >= 9 Far pages + independent prefix,
    #     both crossing a 1024-token page boundary during deployed decode with prefix caching ON, #10/#8)
    batch_decode_logits: dict[str, np.ndarray] = {}
    batch_decode_targets: dict[str, np.ndarray] = {}
    batch_decode_meta: dict[str, Any] = {}
    for bd_name, spec in sorted(batch_decode_prompts.items()):
        if eng.prefix_cache is not None:
            eng.clear_idle_prefix_cache()
        lg_bd, tgt_bd, meta_bd = collect_batch_decode_parity_tpu(
            eng,
            spec["sequences"],
            prefix_lens=spec["prefix_lens"],
            decode_tokens=int(spec["decode_tokens"]),
            shared_prefix_pages=int(spec["shared_prefix_pages"]),
            tag=bd_name,
        )
        batch_decode_logits[bd_name] = lg_bd
        batch_decode_targets[bd_name] = tgt_bd
        batch_decode_meta[bd_name] = meta_bd
        print(
            f"[{arm_name}] Batch-decode parity ({bd_name}): B={meta_bd['batch_size']}, "
            f"shared_pages={meta_bd['shared_prefix_pages_actual']}, "
            f"crossed_boundary={meta_bd['crossed_page_boundary']}, "
            f"dspark_em={meta_bd['dspark_batch_mean_emitted']}",
            flush=True,
        )
    if eng.prefix_cache is not None:
        eng.clear_idle_prefix_cache()

    # 2) Multi-depth verbatim 5-needle retrieval with equal token budget, EOS stop & exact KEY=VAL bindings (#12/#13)
    needle_results: dict[str, Any] = {}
    for depth, (seq, kv_pairs) in sorted(needle_prompts.items()):
        sid = f"needle_{depth}"
        if eng.prefix_cache is not None:
            eng.clear_idle_prefix_cache()
        jax.block_until_ready(eng.gkv.k_pages)
        t_pf = time.perf_counter()
        tok = eng.prefill(sid, list(seq), temperature=0.0)
        jax.block_until_ready(eng.gkv.k_pages)
        pf_elapsed = max(1e-6, time.perf_counter() - t_pf)

        gen_toks, stop_reason, steps, dec_elapsed = run_budgeted_generation_v3(
            eng, sid, int(tok), max_tokens=int(needle_max_tokens), stop_token_ids=stop_ids
        )
        eng.close_session(sid, commit_turn=False)

        # Preserve channel markers (<|content_thinking|>, <|content_text|>, <|content_model_end_sampling|>)
        decoded = tokenizer.decode(gen_toks, skip_special_tokens=False)
        hits = score_needle_bindings(decoded, kv_pairs)
        score = sum(1 for ok in hits.values() if ok)
        n_gen = max(0, len(gen_toks) - 1)
        mean_em = n_gen / float(max(1, steps))
        dec_tps = n_gen / max(1e-6, dec_elapsed)
        needle_results[str(depth)] = {
            "prompt_tokens": len(seq),
            "token_budget": int(needle_max_tokens),
            "generated_tokens": len(gen_toks),
            "steps": int(steps),
            "stop_reason": stop_reason,
            "hit_eos": stop_reason == "eos",
            "token_ids": [int(t) for t in gen_toks],
            "decoded_text": decoded,
            "hits": hits,
            "score": score,
            "total": len(kv_pairs),
            "accuracy": score / float(max(1, len(kv_pairs))),
            "prefill_s": round(pf_elapsed, 2),
            "prefill_tok_s": round(len(seq) / pf_elapsed, 1),
            "decode_tok_s": round(dec_tps, 1),
            "dspark_mean_emitted": round(mean_em, 3),
        }
        print(
            f"[{arm_name}] Needle depth={len(seq):,} tok: {score}/{len(kv_pairs)} exact KEY=VAL hits "
            f"(toks={len(gen_toks)}/{needle_max_tokens}, stop={stop_reason}), "
            f"prefill={len(seq)/pf_elapsed:,.0f} tok/s, decode={dec_tps:.1f} tok/s (em={mean_em:.2f})",
            flush=True,
        )

    # 3) Real coding review generations + DSpark acceptance canary (α) at 32K, 128K, 390K
    dspark_results: dict[str, Any] = {}
    all_emitted = 0
    all_steps = 0
    for depth, seq in sorted(coding_prompts.items()):
        sid = f"code_{depth}"
        if eng.prefix_cache is not None:
            eng.clear_idle_prefix_cache()
        jax.block_until_ready(eng.gkv.k_pages)
        t_pf = time.perf_counter()
        tok = eng.prefill(sid, list(seq), temperature=0.0)
        jax.block_until_ready(eng.gkv.k_pages)
        pf_s = max(1e-6, time.perf_counter() - t_pf)
        gen_toks = [int(tok)]
        t_dec = time.perf_counter()
        for _ in range(int(dspark_steps)):
            em = eng.decode_step_dspark([sid], [tok], temperatures=[0.0])[0]
            gen_toks.extend(int(x) for x in em)
            tok = int(em[-1])
        jax.block_until_ready(eng.gkv.k_pages)
        dec_s = max(1e-6, time.perf_counter() - t_dec)
        eng.close_session(sid, commit_turn=False)

        n_gen = len(gen_toks) - 1
        mean_em = n_gen / float(max(1, dspark_steps))
        draft_k = max(1, int(getattr(eng, "draft_depth", 7) or 7))
        alpha = max(0.0, min(1.0, (mean_em - 1.0) / float(draft_k)))
        all_emitted += n_gen
        all_steps += int(dspark_steps)
        dspark_results[str(depth)] = {
            "prompt_tokens": len(seq),
            "generated_tokens": n_gen,
            "steps": int(dspark_steps),
            "mean_emitted": round(mean_em, 3),
            "alpha": round(alpha, 4),
            "prefill_tok_s": round(len(seq) / pf_s, 1),
            "decode_tok_s": round(n_gen / dec_s, 1),
            "sample_text": tokenizer.decode(gen_toks)[:300],
        }
        print(
            f"[{arm_name}] Coding+DSpark depth={len(seq):,} tok: α={alpha:.3f} (em={mean_em:.2f}), "
            f"decode={n_gen / dec_s:.1f} tok/s",
            flush=True,
        )

    calib_out = None
    if collect_calib:
        cal_src = parity_prompts[max(parity_prompts.keys())]
        t_cal = time.perf_counter()
        print(f"[{arm_name}] Collecting real MoE routing counts, input Hessians & shard-local down Hessians...", flush=True)
        counts_48, hess_48, hess_mid_48 = collect_real_moe_calibration_tpu(
            eng, cal_src, chunk_size=512, max_tokens=4096
        )
        print(f"[{arm_name}] Calibration stats collected in {time.perf_counter() - t_cal:.1f}s", flush=True)
        calib_out = (counts_48, hess_48, hess_mid_48)

    draft_k_all = max(1, int(getattr(eng, "draft_depth", 7) or 7))
    overall_em = all_emitted / float(max(1, all_steps))
    overall_alpha = max(0.0, min(1.0, (overall_em - 1.0) / float(draft_k_all)))

    return {
        "arm_name": arm_name,
        "kv_mode": kv_mode,
        "warmup_elapsed_s": round(warmup_s, 2),
        "pre_engine_hbm_gib_chip0": round(hbm_w_used, 3),
        "hbm_limit_gib_chip0": round(hbm_lim, 3),
        "depth_logits": depth_logits,
        "depth_targets": depth_targets,
        "depth_prefill_tok_s": depth_pf_tps,
        "batch_decode_logits": batch_decode_logits,
        "batch_decode_targets": batch_decode_targets,
        "batch_decode_meta": batch_decode_meta,
        "needles": needle_results,
        "coding_dspark": dspark_results,
        "overall_dspark_alpha": round(overall_alpha, 4),
        "overall_dspark_mean_emitted": round(overall_em, 3),
        "calib": calib_out,
    }


def score_candidate_arms(
    arm_base: dict[str, Any],
    cand: dict[str, Any],
    *,
    p_depths: Sequence[int],
    profile: str,
) -> dict[str, Any]:
    """Score candidate vs baseline across every prefill depth, B>=2 batch decode, per-depth needles, and DSpark."""
    from benchmarks.eval_k8v4_w3w4_parity import (
        GATE_PROFILES,
        compute_logit_parity_metrics,
        evaluate_parity_gate,
    )

    per_depth: dict[str, Any] = {}
    per_depth_verdicts: dict[str, Any] = {}
    all_b_lg, all_c_lg, all_tgt = [], [], []
    for d in sorted(p_depths):
        b_lg = arm_base["depth_logits"][d]
        c_lg = cand["depth_logits"][d]
        b_tgt = np.asarray(arm_base["depth_targets"][d], dtype=np.int64)
        c_tgt = np.asarray(cand["depth_targets"][d], dtype=np.int64)
        if not np.array_equal(b_tgt, c_tgt):
            raise ValueError(
                f"Target token IDs mismatch at parity depth {d}: refusing to score unrelated arms"
            )
        dm = compute_logit_parity_metrics(b_lg, c_lg, target_ids=b_tgt)
        per_depth[str(d)] = dm
        per_depth_verdicts[str(d)] = evaluate_parity_gate(dm, profile=profile, require_complete=False)
        all_b_lg.append(b_lg)
        all_c_lg.append(c_lg)
        all_tgt.append(b_tgt)

    # Batch-decode parity (shared prefix + independent prefix, B >= 2)
    batch_decode_scores: dict[str, Any] = {}
    batch_decode_verdicts: dict[str, Any] = {}
    base_bd = arm_base.get("batch_decode_logits", {})
    cand_bd = cand.get("batch_decode_logits", {})
    for bd_name in sorted(base_bd):
        if bd_name not in cand_bd:
            raise ValueError(f"Candidate missing required batch-decode arm {bd_name!r}")
        b_t = np.asarray(arm_base["batch_decode_targets"][bd_name], dtype=np.int64)
        c_t = np.asarray(cand["batch_decode_targets"][bd_name], dtype=np.int64)
        if not np.array_equal(b_t, c_t):
            raise ValueError(f"Target token IDs mismatch in batch-decode {bd_name!r}")
        bd_m = compute_logit_parity_metrics(base_bd[bd_name], cand_bd[bd_name], target_ids=b_t)
        bd_m["meta_base"] = arm_base.get("batch_decode_meta", {}).get(bd_name, {})
        bd_m["meta_cand"] = cand.get("batch_decode_meta", {}).get(bd_name, {})
        batch_decode_scores[bd_name] = bd_m
        batch_decode_verdicts[bd_name] = evaluate_parity_gate(
            bd_m, profile=profile, require_complete=False
        )

    overall = compute_logit_parity_metrics(
        np.concatenate(all_b_lg, axis=0),
        np.concatenate(all_c_lg, axis=0),
        target_ids=np.concatenate(all_tgt, axis=0),
    )
    thr = GATE_PROFILES[profile]
    needle_cmp = compare_needle_results(
        arm_base["needles"], cand["needles"], min_needle_parity=thr.min_needle_parity
    )
    overall["needle_hits_base"] = needle_cmp["needle_hits_base"]
    overall["needle_hits_cand"] = needle_cmp["needle_hits_cand"]
    overall["needle_total"] = needle_cmp["needle_total"]
    overall["needle_status"] = needle_cmp["status"]
    overall["needle_parity"] = needle_cmp["overall_needle_parity"]
    overall["dspark_alpha_base"] = float(arm_base["overall_dspark_alpha"])
    overall["dspark_alpha_cand"] = float(cand["overall_dspark_alpha"])
    overall["dspark_alpha_drop"] = float(arm_base["overall_dspark_alpha"] - cand["overall_dspark_alpha"])

    verdict = evaluate_parity_gate(overall, profile=profile, require_complete=True)
    all_depths_pass = all(bool(v.get("passed", False)) for v in per_depth_verdicts.values())
    all_bd_pass = (
        len(batch_decode_verdicts) > 0
        and all(bool(v.get("passed", False)) for v in batch_decode_verdicts.values())
    )
    all_needle_depths_pass = bool(needle_cmp["all_needle_depths_passed"])
    verdict["all_depths_passed"] = all_depths_pass
    verdict["all_batch_decode_passed"] = all_bd_pass
    verdict["all_needle_depths_passed"] = all_needle_depths_pass
    verdict["passed_strict"] = (
        bool(verdict.get("passed", False))
        and all_depths_pass
        and all_bd_pass
        and all_needle_depths_pass
    )
    return {
        "per_depth": per_depth,
        "per_depth_verdicts": per_depth_verdicts,
        "batch_decode": batch_decode_scores,
        "batch_decode_verdicts": batch_decode_verdicts,
        "needle_comparison": needle_cmp,
        "overall": overall,
        "verdict": verdict,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Real-silicon 400K benchmark & parity eval on TPU v5p-8.")
    ap.add_argument("--ckpt", type=str, required=True, help="GCS or local torad-tpu-sharded-v1 W4A8 baseline checkpoint URI.")
    ap.add_argument(
        "--cptq-ckpt",
        type=str,
        default="",
        help=(
            "Optional pre-exported 200K-400K CPTQ Mixed W3/W4 torad-tpu-sharded-v1 checkpoint URI. "
            "When provided, Arm 2 loads this CPTQ checkpoint directly instead of running 4K in-memory conversion."
        ),
    )
    ap.add_argument("--e-hot", type=int, default=64, help="Hot W4 experts kept per middle layer (default: 64).")
    ap.add_argument("--boundary-layers", type=str, default="0,1,46,47")
    ap.add_argument("--parity-depths", type=str, default="4096,32768,131072,262144,393216")
    ap.add_argument("--needle-depths", type=str, default="131072,262144,390000")
    ap.add_argument("--coding-depths", type=str, default="32768,131072,390000")
    ap.add_argument("--eval-tail-tokens", type=int, default=512)
    ap.add_argument("--needle-max-tokens", type=int, default=512, help="Uniform EOS-aware token budget per needle prompt across arms (#12).")
    ap.add_argument("--batch-decode-tokens", type=int, default=12, help="Teacher-forced B>=2 batch decode steps crossing a page boundary (#10).")
    ap.add_argument("--dspark-steps", type=int, default=32)
    ap.add_argument("--concurrent-sessions", type=int, default=20, help="Concurrent distinct 409,600-token sessions for live decode check (#14).")
    ap.add_argument("--out-json", type=str, default="/tmp/real_world_k8v4_w3w4_report.json")
    ap.add_argument("--cache-dir", type=str, default="/tmp/bench_cache_400k")
    ap.add_argument(
        "--gcs-cache-uri",
        type=str,
        default="",
        help="Optional gs:// prefix to persist completed arm caches across Spot preemptions.",
    )
    ap.add_argument(
        "--corpus-git-ref",
        type=str,
        default="",
        help="Optional git ref (e.g. ab16261) to freeze repository prompt chunks across kernel optimizations.",
    )
    ap.add_argument(
        "--baseline-cache-sig",
        type=str,
        default="",
        help="Optional explicit cache_sig to reuse cached arm0/arm1 teacher logits (verified against exact prompt targets).",
    )
    args = ap.parse_args(argv)

    from torad_tpu.config.platform import ensure_v5p_libtpu_flags
    ensure_v5p_libtpu_flags()

    from tokenizers import Tokenizer

    from torad_tpu.models.inkling2_small.loader.gguf_stream_loader import download_file_parallel
    from torad_tpu.models.inkling2_small.loader.sharded_checkpoint import (
        MANIFEST_FILENAME,
        _gcs_upload_bytes,
        _read_small_object,
        load_sharded_checkpoint,
    )
    from torad_tpu.config.context import DEFAULT_PHYSICAL_MAX_CONTEXT
    from torad_tpu.scheduler.loop import compute_v3_hbm_kv_budget
    import jax

    from torad_tpu.kernels.moe.w4a8 import W4A8TP4ExpertWeights

    t_start = time.perf_counter()
    print(f"[bench] JAX devices ({len(jax.devices())}): {jax.devices()}", flush=True)
    run_tmp_dir = Path(tempfile.mkdtemp(prefix="torad_bench_tok_"))
    tok_local = run_tmp_dir / "base_tokenizer.json"
    base_manifest_bytes = _read_small_object(args.ckpt, MANIFEST_FILENAME)
    base_manifest_doc = json.loads(base_manifest_bytes.decode("utf-8"))
    base_perm_sha = str(base_manifest_doc.get("expert_permutation_sha256") or "identity")
    tok_local.write_bytes(_read_small_object(args.ckpt, "tokenizer.json"))
    tokenizer = Tokenizer.from_file(str(tok_local))
    weights_w4: Any = None
    dspark_w: Any = None

    def _ensure_w4_loaded() -> tuple[Any, Any]:
        nonlocal weights_w4, dspark_w
        if weights_w4 is None:
            weights_w4, dspark_w, tok_path, load_rep = load_sharded_checkpoint(
                args.ckpt, load_dspark=True, tokenizer_dst=tok_local
            )
            if not isinstance(weights_w4.moe, W4A8TP4ExpertWeights):
                raise ValueError(
                    f"Baseline --ckpt {args.ckpt!r} loaded {type(weights_w4.moe).__name__}, expected W4A8TP4ExpertWeights."
                )
            if dspark_w is None:
                raise ValueError(f"Baseline --ckpt {args.ckpt!r} is missing bundled Tuned DSpark weights.")
            assert tok_path is not None and tok_path.is_file(), "tokenizer.json missing from checkpoint!"
            print(f"[bench] Loaded baseline W4 checkpoint in {load_rep.elapsed_seconds:.1f}s ({load_rep.throughput_mb_s:.0f} MB/s)", flush=True)
        return weights_w4, dspark_w

    # Build real unrepeated coding/tool-use benchmarks up to ~400K!
    chunks = build_real_code_chunks(git_ref=(args.corpus_git_ref.strip() or None))
    print(f"[bench] Loaded {len(chunks):,} real code chunks (stdlib + torad-tpu repo)", flush=True)

    p_depths = [int(x) for x in args.parity_depths.split(",") if x.strip()]
    n_depths = [int(x) for x in args.needle_depths.split(",") if x.strip()]
    c_depths = [int(x) for x in args.coding_depths.split(",") if x.strip()]

    parity_prompts = {
        d: _render_tool_history(tokenizer, chunks, d, start_offset=(i * 97) % len(chunks))
        for i, d in enumerate(p_depths)
    }
    needle_prompts = {
        d: build_needle_scenario(tokenizer, chunks, d, seed=800 + i)
        for i, d in enumerate(n_depths)
    }
    coding_prompts = {
        d: _render_tool_history(
            tokenizer,
            chunks,
            d,
            start_offset=((i + 10) * 131) % len(chunks),
            final_user_question=(
                "Write a thorough technical review of the last 3 modules read above: "
                "highlight one subtle bug or race condition, explain its root cause, and write a clean pytest."
            ),
        )
        for i, d in enumerate(c_depths)
    }

    # Build B=2 batch-decode parity prompts (shared >= 9 complete Far pages + independent prefixes,
    # both positioned 4 tokens before a 1024-token page boundary so deployed decode opens a new page, #10/#4).
    bd_toks = int(args.batch_decode_tokens)
    corpus_long = parity_prompts[max(parity_prompts.keys())]
    shared_pgs = 9
    shared_len = shared_pgs * 1024
    # Prefix ends at 10*1024 + 1020 -> 9 shared Far pages + 1 private Far/Near page + 1020 tail (crosses boundary on step 4!)
    sh_p_len = (shared_pgs + 1) * 1024 + 1020
    need_sh = sh_p_len + bd_toks + 1
    if len(corpus_long) < need_sh + 4096:
        corpus_long = _render_tool_history(tokenizer, chunks, need_sh + 8192, start_offset=3)
    while len(corpus_long) < need_sh:
        corpus_long = corpus_long + corpus_long
    sh_prefix = corpus_long[:shared_len]
    priv_a = corpus_long[shared_len : shared_len + (need_sh - shared_len)]
    priv_need = need_sh - shared_len
    priv_b_src = _render_tool_history(tokenizer, chunks, priv_need + 4096, start_offset=211)
    while len(priv_b_src) < priv_need:
        priv_b_src = priv_b_src + priv_b_src
    priv_b = priv_b_src[:priv_need]

    indep_p_len = 3 * 1024 + 1020  # 3 full pages + 1020 tail -> crosses page boundary on step 4!
    need_in = indep_p_len + bd_toks + 1
    indep_a_src = _render_tool_history(tokenizer, chunks, need_in + 4096, start_offset=41)
    while len(indep_a_src) < need_in:
        indep_a_src = indep_a_src + indep_a_src
    indep_a = indep_a_src[:need_in]
    indep_b_src = _render_tool_history(tokenizer, chunks, need_in + 4096, start_offset=317)
    while len(indep_b_src) < need_in:
        indep_b_src = indep_b_src + indep_b_src
    indep_b = indep_b_src[:need_in]

    batch_decode_prompts: dict[str, dict[str, Any]] = {
        "shared_prefix_b2": {
            "sequences": [sh_prefix + priv_a, sh_prefix + priv_b],
            "prefix_lens": [sh_p_len, sh_p_len],
            "decode_tokens": bd_toks,
            "shared_prefix_pages": shared_pgs,
        },
        "independent_prefix_b2": {
            "sequences": [indep_a, indep_b],
            "prefix_lens": [indep_p_len, indep_p_len],
            "decode_tokens": bd_toks,
            "shared_prefix_pages": 0,
        },
    }

    print(
        "[bench] Prompt lengths built: "
        f"parity={ {k: len(v) for k, v in parity_prompts.items()} }, "
        f"needle={ {k: len(v[0]) for k, v in needle_prompts.items()} }, "
        f"coding={ {k: len(v) for k, v in coding_prompts.items()} }, "
        f"batch_decode={ {k: v['prefix_lens'] for k, v in batch_decode_prompts.items()} }",
        flush=True,
    )

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Bind arm caches to weights manifest, working-tree code bytes, config, and exact prompt tokens (#11)
    cache_sig = compute_run_cache_fingerprint(
        ckpt_uri=args.ckpt,
        ckpt_manifest_bytes=base_manifest_bytes,
        expert_permutation_sha256=base_perm_sha,
        config={
            "eval_tail_tokens": int(args.eval_tail_tokens),
            "needle_max_tokens": int(args.needle_max_tokens),
            "batch_decode_tokens": int(args.batch_decode_tokens),
            "dspark_steps": int(args.dspark_steps),
            "parity_depths": p_depths,
            "needle_depths": n_depths,
            "coding_depths": c_depths,
        },
        parity_prompts=parity_prompts,
        needle_prompts=needle_prompts,
        coding_prompts=coding_prompts,
        batch_decode_prompts=batch_decode_prompts,
    )

    gcs_cache_prefix = str(args.gcs_cache_uri or "").rstrip("/")

    def _save_arm_cache(tag: str, arm_d: dict[str, Any], budget_d: dict[str, Any], *, sig: str = cache_sig) -> None:
        meta = {
            k: v
            for k, v in arm_d.items()
            if k not in ("depth_logits", "depth_targets", "batch_decode_logits", "batch_decode_targets", "calib")
        }
        meta["cache_sig"] = sig
        meta["budget"] = {
            k: (int(v) if isinstance(v, (int, np.integer)) else float(v) if isinstance(v, (float, np.floating)) else v)
            for k, v in budget_d.items()
        }
        jf = cache_dir / f"{tag}_{sig}.json"
        nf = cache_dir / f"{tag}_{sig}.npz"
        jf.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        arrs: dict[str, Any] = {}
        for d_k, arr in arm_d["depth_logits"].items():
            arrs[f"lg_{d_k}"] = arr
        for d_k, arr in arm_d["depth_targets"].items():
            arrs[f"tg_{d_k}"] = arr
        for bd_k, arr in arm_d.get("batch_decode_logits", {}).items():
            arrs[f"bdlg_{bd_k}"] = arr
        for bd_k, arr in arm_d.get("batch_decode_targets", {}).items():
            arrs[f"bdtg_{bd_k}"] = arr
        if arm_d.get("calib") is not None:
            arrs["calib_rc"] = arm_d["calib"][0]
            arrs["calib_hess"] = arm_d["calib"][1]
            arrs["calib_hess_mid"] = arm_d["calib"][2]
        np.savez(nf, **arrs)
        if gcs_cache_prefix.startswith("gs://"):
            try:
                t_up = time.perf_counter()
                _gcs_upload_bytes(f"{gcs_cache_prefix}/{nf.name}", nf.read_bytes())
                _gcs_upload_bytes(
                    f"{gcs_cache_prefix}/{jf.name}",
                    jf.read_bytes(),
                    content_type="application/json",
                )
                print(
                    f"[bench] Persisted {tag} cache to {gcs_cache_prefix}/ in {time.perf_counter() - t_up:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                print(f"[bench] WARN: failed to upload {tag} cache to GCS: {exc}", flush=True)

    def _load_arm_cache(tag: str, *, sig: str = cache_sig) -> tuple[dict[str, Any], dict[str, Any]] | None:
        jf = cache_dir / f"{tag}_{sig}.json"
        nf = cache_dir / f"{tag}_{sig}.npz"
        if not (jf.is_file() and nf.is_file()) and gcs_cache_prefix.startswith("gs://"):
            try:
                raw_j = _read_small_object(gcs_cache_prefix, jf.name, timeout_s=30.0)
                download_file_parallel(f"{gcs_cache_prefix}/{nf.name}", nf)
                jf.write_bytes(raw_j)
                print(f"[bench] Restored {tag} cache from {gcs_cache_prefix}/", flush=True)
            except Exception:
                return None
        if not (jf.is_file() and nf.is_file()):
            return None
        meta = json.loads(jf.read_text(encoding="utf-8"))
        if meta.get("cache_sig") != sig:
            return None
        budget_d = meta.pop("budget")
        with np.load(nf) as z:
            meta["depth_logits"] = {int(k[3:]): z[k] for k in z.files if k.startswith("lg_")}
            meta["depth_targets"] = {int(k[3:]): z[k] for k in z.files if k.startswith("tg_")}
            meta["batch_decode_logits"] = {k[5:]: z[k] for k in z.files if k.startswith("bdlg_")}
            meta["batch_decode_targets"] = {k[5:]: z[k] for k in z.files if k.startswith("bdtg_")}
            if "calib_rc" in z.files and "calib_hess" in z.files and "calib_hess_mid" in z.files:
                meta["calib"] = (z["calib_rc"], z["calib_hess"], z["calib_hess_mid"])
            else:
                meta["calib"] = None
        if set(meta["depth_logits"].keys()) != set(p_depths) or set(meta["batch_decode_logits"].keys()) != set(batch_decode_prompts.keys()):
            return None
        for d_chk in p_depths:
            expected_tgt = np.asarray(parity_prompts[d_chk][-int(args.eval_tail_tokens):], dtype=np.int32)
            if not np.array_equal(np.asarray(meta["depth_targets"][d_chk], dtype=np.int32), expected_tgt):
                print(f"[bench] WARN: cached {tag} target tokens mismatch at depth {d_chk}; ignoring cache.", flush=True)
                return None
        return meta, budget_d

    base_sig = args.baseline_cache_sig.strip() or cache_sig

    # ---- ARM 0: Baseline (W4A8 + int8 KV) ----
    need_calib = not bool(args.cptq_ckpt)
    cached0 = _load_arm_cache("arm0", sig=base_sig)
    if cached0 is not None and (not need_calib or cached0[0].get("calib") is not None):
        arm0, arm0_budget = cached0
        print(f"[bench] Loaded cached ARM 0 (baseline_w4_int8, sig={base_sig}) with verified prompt targets!", flush=True)
    else:
        w4_loaded, ds_loaded = _ensure_w4_loaded()
        arm0 = run_arm_eval(
            "baseline_w4_int8",
            w4_loaded,
            ds_loaded,
            tokenizer,
            kv_mode="int8",
            parity_prompts=parity_prompts,
            needle_prompts=needle_prompts,
            coding_prompts=coding_prompts,
            batch_decode_prompts=batch_decode_prompts,
            eval_tail_tokens=args.eval_tail_tokens,
            needle_max_tokens=args.needle_max_tokens,
            dspark_steps=args.dspark_steps,
            collect_calib=(not bool(args.cptq_ckpt)),
        )
        arm0_budget = compute_v3_hbm_kv_budget(jax.devices(), max_slots=32, has_dspark=True, kv_dtype_bytes=1.0)
        _save_arm_cache("arm0", arm0, arm0_budget)
    routing_counts, hessians_in, hessians_mid = (
        arm0["calib"] if arm0.get("calib") is not None else (None, None, None)
    )

    # ---- ARM 1: k8v4_for ONLY (W4A8 + K=INT8, V=FoR+FWHT-INT4) ----
    # Always bind Arm 1 to current working-tree `cache_sig` (never `base_sig`) so kernel changes in `k8v4_for` are never masked by stale cache.
    cached1 = _load_arm_cache("arm1", sig=cache_sig)
    if cached1 is not None:
        arm1, arm1_budget = cached1
        print(f"[bench] Loaded cached ARM 1 (k8v4_for_only, sig={base_sig}) with verified prompt targets!", flush=True)
    else:
        w4_loaded, ds_loaded = _ensure_w4_loaded()
        arm1 = run_arm_eval(
            "k8v4_for_only",
            w4_loaded,
            ds_loaded,
            tokenizer,
            kv_mode="k8v4_for",
            parity_prompts=parity_prompts,
            needle_prompts=needle_prompts,
            coding_prompts=coding_prompts,
            batch_decode_prompts=batch_decode_prompts,
            eval_tail_tokens=args.eval_tail_tokens,
            needle_max_tokens=args.needle_max_tokens,
            dspark_steps=args.dspark_steps,
            collect_calib=False,
        )
        arm1_budget = compute_v3_hbm_kv_budget(
            jax.devices(), max_slots=32, has_dspark=True, k_dtype_bytes=1.0, v_dtype_bytes=0.5, include_v_means_rot=True
        )
        _save_arm_cache("arm1", arm1, arm1_budget)

    score_arm1 = score_candidate_arms(arm0, arm1, p_depths=p_depths, profile="k8v4_only")
    print("\n================ EARLY ARM 1 (k8v4_for_only) PARITY ================", flush=True)
    print(json.dumps(score_arm1, indent=2), flush=True)

    # ---- Load pre-exported 200K-400K CPTQ Mixed W3/W4 checkpoint OR convert in-memory ----
    if args.cptq_ckpt:
        from torad_tpu.kernels.moe.mixed import MixedW3W4TP4ExpertWeights

        # Explicitly free all baseline W4 device buffers BEFORE loading the candidate checkpoint!
        if weights_w4 is not None:
            jax.tree.map(lambda a: a.delete() if hasattr(a, "delete") else None, weights_w4)
        del weights_w4, hessians_in, hessians_mid
        gc.collect()
        t_ld_c = time.perf_counter()
        base_tok_sha = hashlib.sha256(tok_local.read_bytes()).hexdigest()
        cand_manifest_bytes = _read_small_object(args.cptq_ckpt, MANIFEST_FILENAME)
        cand_manifest_doc = json.loads(cand_manifest_bytes.decode("utf-8"))
        tok_cand_local = run_tmp_dir / "cand_tokenizer.json"
        weights_mixed, dspark_w_c, tok_cand_path, load_rep_c = load_sharded_checkpoint(
            args.cptq_ckpt, load_dspark=True, tokenizer_dst=tok_cand_local
        )
        if not isinstance(weights_mixed.moe, MixedW3W4TP4ExpertWeights):
            raise ValueError(
                f"--cptq-ckpt {args.cptq_ckpt!r} loaded {type(weights_mixed.moe).__name__}, "
                "expected MixedW3W4TP4ExpertWeights (refusing to evaluate a W4 checkpoint as the combined candidate)."
            )
        if dspark_w_c is None:
            raise ValueError(
                f"--cptq-ckpt {args.cptq_ckpt!r} is missing bundled Tuned DSpark weights "
                "(refusing to silently fall back to the baseline drafter)."
            )
        if tok_cand_path is None or not tok_cand_path.is_file():
            raise ValueError(f"--cptq-ckpt {args.cptq_ckpt!r} is missing bundled tokenizer.json.")
        cand_tok_sha = hashlib.sha256(tok_cand_path.read_bytes()).hexdigest()
        if cand_tok_sha != base_tok_sha:
            raise ValueError(
                f"Candidate tokenizer.json SHA256 ({cand_tok_sha[:16]}) != baseline ({base_tok_sha[:16]})."
            )
        dspark_w = dspark_w_c
        conv_meta = {
            "mode": "preexported_200k_400k_cptq_ckpt",
            "cptq_ckpt": args.cptq_ckpt,
            "cand_manifest_sha256": hashlib.sha256(cand_manifest_bytes).hexdigest(),
            "tokenizer_sha256": cand_tok_sha,
            "load_elapsed_s": round(time.perf_counter() - t_ld_c, 1),
            "load_throughput_mb_s": round(load_rep_c.throughput_mb_s, 1),
            "expert_permutation_sha256": getattr(weights_mixed, "expert_permutation_sha256", None),
            "calibration_summary": cand_manifest_doc.get("calibration_summary"),
        }
    else:
        w4_loaded, _ = _ensure_w4_loaded()
        b_layers = tuple(int(x) for x in args.boundary_layers.split(",") if x.strip())
        weights_mixed, conv_meta = convert_w4_to_mixed_w3w4_on_tpu_fast(
            w4_loaded,
            routing_counts,
            hessians_in,
            hessians_mid=hessians_mid,
            e_hot=args.e_hot,
            boundary_layers=b_layers,
        )
        del w4_loaded, weights_w4, hessians_in, hessians_mid
        gc.collect()

    arm2_budget = compute_v3_hbm_kv_budget(
        jax.devices(), max_slots=32, has_dspark=True, k_dtype_bytes=1.0, v_dtype_bytes=0.5, include_v_means_rot=True
    )
    hbm_after_w3, hbm_lim = _chip0_hbm_gib()
    print(
        f"[bench] REAL SILICON HBM3 AFTER MIXED W3/W4: {hbm_after_w3:.2f} / {hbm_lim:.2f} GiB/chip "
        f"(saved {arm0['pre_engine_hbm_gib_chip0'] - hbm_after_w3:.2f} GiB/chip = "
        f"{4.0 * (arm0['pre_engine_hbm_gib_chip0'] - hbm_after_w3):.2f} GiB across 4 chips; "
        f"recommended k8v4_for pages={arm2_budget['recommended_pages']})",
        flush=True,
    )

    # ---- ARM 2: Combined (Mixed W3/W4 + k8v4_for KV) ----
    arm2_sig = (
        f"{cache_sig}_{str(conv_meta.get('cand_manifest_sha256', 'inmem'))[:12]}"
        f"_{str(conv_meta.get('expert_permutation_sha256', 'id'))[:12]}"
    )
    cached2 = _load_arm_cache("arm2", sig=arm2_sig)
    if cached2 is not None:
        arm2, arm2_budget = cached2
        print("[bench] Loaded cached ARM 2 (combined_mixed_w3w4_k8v4_for) from cache!", flush=True)
    else:
        arm2 = run_arm_eval(
            "combined_mixed_w3w4_k8v4_for",
            weights_mixed,
            dspark_w,
            tokenizer,
            kv_mode="k8v4_for",
            parity_prompts=parity_prompts,
            needle_prompts=needle_prompts,
            coding_prompts=coding_prompts,
            batch_decode_prompts=batch_decode_prompts,
            eval_tail_tokens=args.eval_tail_tokens,
            needle_max_tokens=args.needle_max_tokens,
            dspark_steps=args.dspark_steps,
            collect_calib=False,
        )
        _save_arm_cache("arm2", arm2, arm2_budget, sig=arm2_sig)

    # ---- Verify REAL concurrent 409,600-token resident admission + cross-page-boundary decode (#14) ----
    from torad_tpu.engine.executor import LiveTPUv3Engine

    cap_pages = int(arm2_budget["recommended_pages"])
    # Never silently clamp requested concurrent_sessions down (17 sessions crossing page 401 need >= 6,817 pages!)
    n_conc_target = int(args.concurrent_sessions)
    t_cap = time.perf_counter()
    eng_cap = LiveTPUv3Engine(
        weights_mixed,
        dspark_weights=dspark_w,
        max_context=DEFAULT_PHYSICAL_MAX_CONTEXT,  # 442,368 production headroom
        max_slots=32,
        global_kv_pages=cap_pages,
        global_kv_mode="k8v4_for",
        enable_prefix_cache=False,
    )
    hbm_cap_used, _ = _chip0_hbm_gib()

    # Build a >=409,600-token source corpus and admit `n_conc_target` DISTINCT 409,600-token sessions
    # simultaneously (zero shared pages), then verify EVERY session crosses page 401 with distinct pages!
    full_400k_len = 409_600
    corpus_400k = _render_tool_history(tokenizer, chunks, full_400k_len + 4096, start_offset=0)
    while len(corpus_400k) < full_400k_len + 4096:
        corpus_400k = corpus_400k + corpus_400k
    conc_sids = [f"conc400k_{i}" for i in range(n_conc_target)]
    conc_last_toks: list[int] = []
    admitted_400k = 0
    cap_err: str | None = None
    pages_after_cross = 0
    all_finite_toks = True
    all_sessions_crossed_401 = False
    all_pages_disjoint_after = False
    min_session_emitted = 0
    cdec_s = 1e-6
    conc_emitted = 0
    per_sess_emitted = [0 for _ in range(n_conc_target)]
    try:
        if cap_pages < n_conc_target * 401:
            raise RuntimeError(
                f"Insufficient KV pages ({cap_pages}) for {n_conc_target} distinct 409,600-token sessions "
                f"crossing page 401 (need >= {n_conc_target * 401})."
            )
        for i, sid in enumerate(conc_sids):
            off = (i * 197) % max(1, len(corpus_400k) - full_400k_len)
            seq_i = list(corpus_400k[off : off + full_400k_len])
            seq_i[0] = (seq_i[0] + i + 1) % max(2, int(weights_mixed.unpadded_vocab_size))
            t_last = eng_cap.prefill(sid, seq_i, temperature=0.0)
            conc_last_toks.append(int(t_last))
            admitted_400k += 1
        all_phys_before = [p for sid in conc_sids for p in eng_cap.sessions[sid].page_table]
        if len(all_phys_before) != len(set(all_phys_before)):
            raise RuntimeError("Concurrent 409,600-token sessions did not hold disjoint physical pages before decode")
        jax.block_until_ready(eng_cap.gkv.k_pages)
        em_w = eng_cap.decode_step_dspark(conc_sids, conc_last_toks, temperatures=[0.0] * n_conc_target)
        jax.block_until_ready(eng_cap.gkv.k_pages)
        conc_last_toks = [int(x[-1]) for x in em_w]
        if any(t < 0 or t >= int(weights_mixed.unpadded_vocab_size) for t in conc_last_toks):
            all_finite_toks = False
        t_cdec = time.perf_counter()
        for _ in range(8):
            em_b = eng_cap.decode_step_dspark(conc_sids, conc_last_toks, temperatures=[0.0] * n_conc_target)
            for s_i, x in enumerate(em_b):
                per_sess_emitted[s_i] += len(x)
            conc_emitted += sum(len(x) for x in em_b)
            conc_last_toks = [int(x[-1]) for x in em_b]
            if any(t < 0 or t >= int(weights_mixed.unpadded_vocab_size) for t in conc_last_toks):
                all_finite_toks = False
        jax.block_until_ready(eng_cap.gkv.k_pages)
        cdec_s = max(1e-6, time.perf_counter() - t_cdec)
        all_phys_after = [p for sid in conc_sids for p in eng_cap.sessions[sid].page_table]
        pages_after_cross = len(all_phys_after)
        all_pages_disjoint_after = len(all_phys_after) == len(set(all_phys_after))
        all_sessions_crossed_401 = all(
            len(eng_cap.sessions[sid].page_table) >= 401 and int(eng_cap.sessions[sid].seq_len) > full_400k_len
            for sid in conc_sids
        )
        min_session_emitted = min(per_sess_emitted) if per_sess_emitted else 0
    except Exception as exc:
        cap_err = f"{type(exc).__name__}: {exc}"
    finally:
        for sid in conc_sids:
            if sid in eng_cap.sessions:
                eng_cap.close_session(sid, commit_turn=False)
        _shutdown_engine_release_hbm(eng_cap)

    cap_ok = (
        cap_err is None
        and admitted_400k == n_conc_target
        and all_sessions_crossed_401
        and all_pages_disjoint_after
        and min_session_emitted >= 8
        and all_finite_toks
    )
    cap_verify = {
        "allocated_pages": cap_pages,
        "max_context_configured": DEFAULT_PHYSICAL_MAX_CONTEXT,
        "simultaneous_unique_400k_sessions_verified": admitted_400k if cap_ok else 0,
        "target_concurrent_400k_sessions": n_conc_target,
        "pages_resident_after_crossing": int(pages_after_cross),
        "live_concurrent_decode_total_tok_s": round(conc_emitted / cdec_s, 1),
        "live_concurrent_decode_per_session_tok_s": round((conc_emitted / cdec_s) / float(max(1, n_conc_target)), 1),
        "live_concurrent_400k_decode_ok": bool(cap_ok),
        "error": cap_err,
        "hbm_used_gib_chip0": round(hbm_cap_used, 2),
        "hbm_limit_gib_chip0": round(hbm_lim, 2),
        "headroom_gib_chip0": round(hbm_lim - hbm_cap_used, 2),
        "alloc_ok": cap_err is None,
        "alloc_s": round(time.perf_counter() - t_cap, 2),
    }
    print(f"[bench] FULL-CAPACITY 400K HBM3 + LIVE CONCURRENT DECODE VERIFIED: {cap_verify}", flush=True)
    del eng_cap
    gc.collect()

    # ---- Score Arm 2 against Arm 0 Baseline ----
    score_arm2 = score_candidate_arms(arm0, arm2, p_depths=p_depths, profile="combined")

    def _strip_logits(arm: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in arm.items()
            if k not in ("depth_logits", "depth_targets", "batch_decode_logits", "batch_decode_targets", "calib")
        }

    report = {
        "ckpt": args.ckpt,
        "cache_sig": cache_sig,
        "elapsed_total_s": round(time.perf_counter() - t_start, 1),
        "conversion": conv_meta,
        "hbm_budgets": {
            "baseline_w4_int8": {
                "pre_engine_hbm_gib_chip0": arm0["pre_engine_hbm_gib_chip0"],
                "recommended_pages": int(arm0_budget["recommended_pages"]),
                "concurrent_400k_sessions_page_bound": int(arm0_budget["recommended_pages"]) // 401,
            },
            "k8v4_for_only": {
                "pre_engine_hbm_gib_chip0": arm1["pre_engine_hbm_gib_chip0"],
                "recommended_pages": int(arm1_budget["recommended_pages"]),
                "concurrent_400k_sessions_page_bound": int(arm1_budget["recommended_pages"]) // 401,
            },
            "combined_mixed_w3w4_k8v4_for": {
                "pre_engine_hbm_gib_chip0": arm2["pre_engine_hbm_gib_chip0"],
                "hbm_saved_gib_chip0": round(arm0["pre_engine_hbm_gib_chip0"] - arm2["pre_engine_hbm_gib_chip0"], 3),
                "hbm_saved_gib_4chips": round(4.0 * (arm0["pre_engine_hbm_gib_chip0"] - arm2["pre_engine_hbm_gib_chip0"]), 3),
                "recommended_pages": int(arm2_budget["recommended_pages"]),
                "concurrent_400k_sessions_verified": cap_verify["simultaneous_unique_400k_sessions_verified"],
                "full_capacity_alloc_verify": cap_verify,
            },
        },
        "arms": {
            "baseline_w4_int8": _strip_logits(arm0),
            "k8v4_for_only": _strip_logits(arm1),
            "combined_mixed_w3w4_k8v4_for": _strip_logits(arm2),
        },
        "parity_scores": {
            "k8v4_for_only": score_arm1,
            "combined_mixed_w3w4_k8v4_for": score_arm2,
        },
    }

    text = json.dumps(report, indent=2)
    Path(args.out_json).write_text(text + "\n", encoding="utf-8")
    print("\n================ FINAL PARITY GATE SUMMARY ================", flush=True)
    print(json.dumps({
        "hbm_budgets": report["hbm_budgets"],
        "k8v4_for_only_overall": score_arm1["overall"],
        "k8v4_for_only_verdict": score_arm1["verdict"],
        "combined_overall": score_arm2["overall"],
        "combined_verdict": score_arm2["verdict"],
    }, indent=2), flush=True)
    all_passed = (
        bool(score_arm1["verdict"].get("passed_strict", False))
        and bool(score_arm2["verdict"].get("passed_strict", False))
        and bool(cap_verify.get("live_concurrent_400k_decode_ok", False))
    )
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
