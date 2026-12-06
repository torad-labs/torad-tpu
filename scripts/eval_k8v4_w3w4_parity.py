#!/usr/bin/env python3
"""Falsifiable Quality & Parity Eval Gate for `k8v4_for` KV and Mixed `W3/W4` MoE.

Measures candidate serving configs (`k8v4_for` alone, `Mixed W3/W4` alone, or both combined)
against the production `W4 + int8 KV` baseline across four hard gates:

  1. **Distribution Fidelity (teacher-forced full-vocab logits)**:
     - Mean KL divergence `D_KL(P_base || P_cand)` (nats)
     - Next-token Top-1 agreement & Top-5 overlap
     - Per-position logit cosine similarity
     - Cross-entropy Perplexity delta (`ΔPPL %`)
  2. **Long-Context Exact Retrieval (Multi-Depth Needle-in-a-Haystack)**:
     - Verifies verbatim recall parity against baseline across configurable depths
       (e.g. `4K, 32K, 128K, 256K, 350K` on TPU).
  3. **DSpark Speculative Acceptance Canary (`α`)**:
     - Measures mean accepted draft tokens/step on identical prompts; any meaningful
       target-distribution drift drops DSpark acceptance immediately.
  4. **Explicit Pass/Fail Verdict (`--profile k8v4_only | combined`)**:
     - Returns exit code `0` iff every active gate clears its threshold, else `1` with
       every failing check named explicitly.

Usage:
  - Offline `$0` 4-device CPU harness smoke test:
      XLA_FLAGS=--xla_force_host_platform_device_count=4 python3 scripts/eval_k8v4_w3w4_parity.py --synthetic-smoke
  - Real TPU v5p-8 parity gate:
      python3 scripts/eval_k8v4_w3w4_parity.py \\
        --base-ckpt gs://.../inkling2-w4 \\
        --cand-ckpt gs://.../inkling2-mixed-w3w4 \\
        --base-kv-mode int8 \\
        --cand-kv-mode k8v4_for \\
        --profile combined \\
        --prompts-jsonl eval_prompts.jsonl \\
        --out-json parity_gate_report.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Iterator, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# 1. Exact Distribution Parity Math & Hard Gate Thresholds
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ParityGateThresholds:
    profile: str
    max_kl_div: float
    min_top1_match: float
    min_logit_cosine: float
    max_ppl_delta_pct: float
    min_needle_parity: float = 1.0
    max_dspark_alpha_drop: float = 0.02


GATE_PROFILES: dict[str, ParityGateThresholds] = {
    "k8v4_only": ParityGateThresholds(
        profile="k8v4_only",
        max_kl_div=0.005,
        min_top1_match=0.98,
        min_logit_cosine=0.999,
        max_ppl_delta_pct=0.3,
        min_needle_parity=1.0,
        max_dspark_alpha_drop=0.01,
    ),
    "combined": ParityGateThresholds(
        profile="combined",
        max_kl_div=0.02,
        min_top1_match=0.93,
        min_logit_cosine=0.995,
        max_ppl_delta_pct=1.5,
        min_needle_parity=1.0,
        max_dspark_alpha_drop=0.02,
    ),
}


def _log_softmax_f64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x_max = np.max(x, axis=-1, keepdims=True)
    shifted = x - x_max
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


class LogitParityAccumulator:
    """Streaming FP64 distribution parity reducer with O(sub_batch * V) host memory."""

    def __init__(self, *, sub_batch: int = 64) -> None:
        self.sub_batch = max(1, int(sub_batch))
        self.n_positions: int = 0
        self.kl_sum: float = 0.0
        self._kl_chunks: list[np.ndarray] = []
        self.top1_matches: int = 0
        self.top5_overlap_sum: float = 0.0
        self.cos_sum: float = 0.0
        self.cos_min: float = float("inf")
        self.max_abs_diff: float = 0.0
        self.n_targets: int = 0
        self.nll_base_sum: float = 0.0
        self.nll_cand_sum: float = 0.0

    def update(
        self,
        base_logits: np.ndarray,
        cand_logits: np.ndarray,
        *,
        target_ids: np.ndarray | None = None,
        base_target_ids: np.ndarray | None = None,
        cand_target_ids: np.ndarray | None = None,
    ) -> "LogitParityAccumulator":
        if base_target_ids is not None and cand_target_ids is not None:
            bt = np.asarray(base_target_ids, dtype=np.int64).reshape(-1)
            ct = np.asarray(cand_target_ids, dtype=np.int64).reshape(-1)
            if not np.array_equal(bt, ct):
                raise ValueError("Target token IDs mismatch between baseline and candidate chunks")
            if target_ids is None:
                target_ids = bt
        b_all = np.asarray(base_logits)
        c_all = np.asarray(cand_logits)
        if b_all.shape != c_all.shape or b_all.ndim != 2 or b_all.shape[0] == 0:
            raise ValueError(
                f"Expected matching non-empty 2D (N, V) logits, got {b_all.shape} vs {c_all.shape}"
            )
        tgt_all: np.ndarray | None = None
        if target_ids is not None:
            tgt_all = np.asarray(target_ids, dtype=np.int64).reshape(-1)
            if tgt_all.shape[0] != b_all.shape[0]:
                raise ValueError(f"target_ids length {tgt_all.shape[0]} != N={b_all.shape[0]}")

        n_rows, vocab = b_all.shape
        k_ov = min(5, vocab)
        for s0 in range(0, n_rows, self.sub_batch):
            s1 = min(n_rows, s0 + self.sub_batch)
            b = np.asarray(b_all[s0:s1], dtype=np.float64)
            c = np.asarray(c_all[s0:s1], dtype=np.float64)
            if not (np.all(np.isfinite(b)) and np.all(np.isfinite(c))):
                raise ValueError("Non-finite logits encountered during parity evaluation")

            log_p = _log_softmax_f64(b)
            log_q = _log_softmax_f64(c)
            p = np.exp(log_p)
            kl_per_pos = np.maximum(0.0, np.sum(p * (log_p - log_q), axis=-1))
            self.kl_sum += float(np.sum(kl_per_pos))
            self._kl_chunks.append(kl_per_pos.astype(np.float64, copy=False))

            top1_b = np.argmax(b, axis=-1)
            top1_c = np.argmax(c, axis=-1)
            self.top1_matches += int(np.sum(top1_b == top1_c))

            top5_b = np.argpartition(-b, k_ov - 1, axis=-1)[:, :k_ov]
            top5_c = np.argpartition(-c, k_ov - 1, axis=-1)[:, :k_ov]
            for i in range(b.shape[0]):
                self.top5_overlap_sum += len(set(top5_b[i].tolist()) & set(top5_c[i].tolist())) / float(k_ov)

            b_norm = np.linalg.norm(b, axis=-1)
            c_norm = np.linalg.norm(c, axis=-1)
            cos_per_pos = np.sum(b * c, axis=-1) / np.maximum(b_norm * c_norm, 1e-12)
            self.cos_sum += float(np.sum(cos_per_pos))
            self.cos_min = min(self.cos_min, float(np.min(cos_per_pos)))
            self.max_abs_diff = max(self.max_abs_diff, float(np.max(np.abs(b - c))))
            self.n_positions += int(b.shape[0])

            if tgt_all is not None:
                tgt = tgt_all[s0:s1]
                rows = np.arange(b.shape[0])
                self.nll_base_sum += float(np.sum(-log_p[rows, tgt]))
                self.nll_cand_sum += float(np.sum(-log_q[rows, tgt]))
                self.n_targets += int(b.shape[0])
        return self

    def finalize(self) -> dict[str, float]:
        if self.n_positions <= 0:
            raise ValueError("Cannot finalize LogitParityAccumulator with zero positions")
        kl_all = np.concatenate(self._kl_chunks, axis=0) if self._kl_chunks else np.zeros((1,), dtype=np.float64)
        n = float(self.n_positions)
        out: dict[str, float] = {
            "n_positions": n,
            "kl_div": float(self.kl_sum / n),
            "kl_div_p95": float(np.percentile(kl_all, 95)),
            "top1_match": float(self.top1_matches / n),
            "top5_overlap": float(self.top5_overlap_sum / n),
            "logit_cosine": float(self.cos_sum / n),
            "logit_cosine_min": float(self.cos_min),
            "max_abs_logit_diff": float(self.max_abs_diff),
        }
        if self.n_targets > 0:
            mean_nll_b = self.nll_base_sum / float(self.n_targets)
            mean_nll_c = self.nll_cand_sum / float(self.n_targets)
            ppl_b = float(np.exp(min(mean_nll_b, 80.0)))
            ppl_c = float(np.exp(min(mean_nll_c, 80.0)))
            out["ppl_base"] = ppl_b
            out["ppl_cand"] = ppl_c
            out["ppl_delta_pct"] = float(((ppl_c - ppl_b) / max(ppl_b, 1e-12)) * 100.0)
        return out


def compute_logit_parity_metrics(
    base_logits: np.ndarray,
    cand_logits: np.ndarray,
    *,
    target_ids: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact FP64 distribution parity metrics between `(N, V)` base and candidate logits."""
    return LogitParityAccumulator().update(base_logits, cand_logits, target_ids=target_ids).finalize()


def evaluate_parity_gate(
    metrics: dict[str, Any],
    *,
    profile: str = "combined",
    thresholds: ParityGateThresholds | None = None,
    require_complete: bool = True,
) -> dict[str, Any]:
    """Apply hard pass/fail thresholds to parity metrics and return structured verdict.

    When `require_complete=True` (default), missing retrieval (`needle_parity`), draft-acceptance
    (`dspark_alpha_drop`), or perplexity (`ppl_delta_pct`) measurements fail the gate rather than
    silently passing on logit metrics alone.
    """
    thr = thresholds if thresholds is not None else GATE_PROFILES[profile]
    failures: list[str] = []
    missing_checks: list[str] = []
    checks: dict[str, dict[str, Any]] = {}

    def _check_le(name: str, val: float, limit: float) -> None:
        ok = bool(np.isfinite(val) and val <= limit)
        checks[name] = {"value": val, "limit": f"<= {limit}", "passed": ok}
        if not ok:
            failures.append(f"{name}={val:.6f} exceeds limit {limit}")

    def _check_ge(name: str, val: float, limit: float) -> None:
        ok = bool(np.isfinite(val) and val >= limit)
        checks[name] = {"value": val, "limit": f">= {limit}", "passed": ok}
        if not ok:
            failures.append(f"{name}={val:.6f} below limit {limit}")

    def _record_missing(name: str, limit_str: str) -> None:
        missing_checks.append(name)
        checks[name] = {"value": None, "limit": limit_str, "passed": False, "missing": True}
        if require_complete:
            failures.append(f"{name} missing (required for complete {thr.profile} verdict)")

    _check_le("kl_div", float(metrics["kl_div"]), thr.max_kl_div)
    _check_ge("top1_match", float(metrics["top1_match"]), thr.min_top1_match)
    _check_ge("logit_cosine", float(metrics["logit_cosine"]), thr.min_logit_cosine)

    if metrics.get("ppl_delta_pct") is not None:
        _check_le("ppl_delta_pct", float(metrics["ppl_delta_pct"]), thr.max_ppl_delta_pct)
    else:
        _record_missing("ppl_delta_pct", f"<= {thr.max_ppl_delta_pct}")

    if metrics.get("needle_parity") is not None:
        _check_ge("needle_parity", float(metrics["needle_parity"]), thr.min_needle_parity)
    else:
        _record_missing("needle_parity", f">= {thr.min_needle_parity}")

    if metrics.get("dspark_alpha_drop") is not None:
        _check_le("dspark_alpha_drop", float(metrics["dspark_alpha_drop"]), thr.max_dspark_alpha_drop)
    else:
        _record_missing("dspark_alpha_drop", f"<= {thr.max_dspark_alpha_drop}")

    complete = len(missing_checks) == 0
    return {
        "passed": len(failures) == 0,
        "complete": complete,
        "evaluation_scope": "complete" if complete else "partial_logits_only",
        "missing_checks": missing_checks,
        "profile": thr.profile,
        "thresholds": asdict(thr),
        "checks": checks,
        "failures": failures,
    }


def validate_profile_candidate_config(
    *,
    profile: str,
    base_ckpt: str,
    cand_ckpt: str | None,
    cand_kv_mode: str,
    cand_weights: Any | None = None,
) -> None:
    """Ensure the candidate configuration actually exercises what `profile` claims to gate."""
    from models.inkling2_small.kernels.moe_mixed_w3w4 import MixedW3W4TP4ExpertWeights

    if profile == "combined":
        if not cand_ckpt:
            raise ValueError(
                "Profile 'combined' requires an explicit Mixed W3/W4 --cand-ckpt (refusing to fall back to W4 --base-ckpt)"
            )
        if cand_kv_mode != "k8v4_for":
            raise ValueError(
                f"Profile 'combined' requires --cand-kv-mode=k8v4_for, got {cand_kv_mode!r}"
            )
        if cand_weights is not None and not isinstance(cand_weights.moe, MixedW3W4TP4ExpertWeights):
            raise ValueError(
                f"Profile 'combined' requires MixedW3W4TP4ExpertWeights candidate checkpoint, "
                f"got {type(cand_weights.moe).__name__} from {cand_ckpt!r}"
            )
    elif profile == "k8v4_only":
        if cand_kv_mode != "k8v4_for":
            raise ValueError(
                f"Profile 'k8v4_only' requires --cand-kv-mode=k8v4_for, got {cand_kv_mode!r}"
            )


# ---------------------------------------------------------------------------
# 2. LiveTPUv3Engine Teacher-Forced Full-Vocab Logit & DSpark Canary Runners
# ---------------------------------------------------------------------------
def iter_teacher_forced_logit_chunks_v3(
    engine: Any,
    sequences: Sequence[Sequence[int]],
    *,
    chunk_size: int = 1024,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Stream teacher-forced `(seq_idx, start_pos, logits_chunk_f32, targets_i64)` without holding all chunks in RAM."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
    from models.inkling2_small.kernels.moe_w4a8 import choose_moe_max_tiles
    from models.inkling2_small.serving.engine import _target_forward_core
    from models.inkling2_small.spec import N_LAYERS_PER_ATTN_RES_BLOCK, NUM_EXPERTS_PER_TOK

    w = engine.weights
    num_blocks = engine.num_layers // N_LAYERS_PER_ATTN_RES_BLOCK
    v_unpad = int(w.unpadded_vocab_size)
    pb = int(engine.PAGE_BUCKETS[0])

    fn_cache: dict[int, Any] = {}

    def _get_eval_fn(q_len: int):
        if q_len in fn_cache:
            return fn_cache[q_len]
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
                logits_mode="all",
                return_logits_loc=True,
                compute_taps=False,
                update_conv_slots=True,
                update_swa_slots=True,
                valid_tok_mask=valid_tok_mask,
                n_valid_tokens=n_valid_tokens,
            )
            assert logits_loc is not None
            return (
                jax.tree.map(lambda a: a[None, ...], new_gkv),
                jax.tree.map(lambda a: a[None, ...], new_slots),
                logits_loc[None, ...],
            )

        in_specs = (P("tp"),) * 11 + (P(),) * 10
        fn = jax.jit(
            jax.shard_map(
                _body,
                mesh=engine.mesh,
                in_specs=in_specs,
                out_specs=(P("tp"), P("tp"), P("tp")),
                check_vma=False,
            ),
            donate_argnums=(9, 10),
        )
        fn_cache[q_len] = fn
        return fn

    for s_idx, raw_seq in enumerate(sequences):
        seq = [int(t) for t in raw_seq]
        if len(seq) < 2:
            continue
        n_pages_need = (len(seq) + BLOCKSPEC_PAGE_SIZE - 1) // BLOCKSPEC_PAGE_SIZE
        slot_id = engine._free_slots.pop()
        pages = [engine._free_pages.pop() for _ in range(n_pages_need)]
        engine.slots = engine._reset_slot_fn(engine.slots, jnp.int32(slot_id))
        if engine.gkv.near_ring_pos is not None and engine._reset_gkv_near_slot_fn is not None:
            engine.gkv = engine._reset_gkv_near_slot_fn(engine.gkv, jnp.int32(slot_id))

        bt_np = np.zeros((1, pb), dtype=np.int32)
        bt_np[0, :n_pages_need] = np.asarray(pages, dtype=np.int32)

        try:
            pos = 0
            inp_len = len(seq) - 1  # predict seq[1..L-1] from seq[0..L-2]
            while pos < inp_len:
                take = min(int(chunk_size), inp_len - pos)
                pad_q = int(chunk_size) if take >= int(chunk_size) else max(16, 1 << (take - 1).bit_length())
                pad_q = min(pad_q, int(chunk_size))
                if pad_q < take:
                    pad_q = take

                tok_np = np.zeros((1, pad_q), dtype=np.int32)
                tok_np[0, :take] = np.asarray(seq[pos : pos + take], dtype=np.int32)
                qpos_np = np.arange(pos, pos + pad_q, dtype=np.int32)[None, :]
                vtok_np = (np.arange(pad_q, dtype=np.int32) < take)[None, :]
                w_phys = np.zeros((1, pad_q), dtype=np.int32)
                w_off = np.zeros((1, pad_q), dtype=np.int32)
                for j in range(take):
                    abs_p = pos + j
                    w_phys[0, j] = pages[abs_p // BLOCKSPEC_PAGE_SIZE]
                    w_off[0, j] = abs_p % BLOCKSPEC_PAGE_SIZE

                eval_fn = _get_eval_fn(pad_q)
                engine.gkv, engine.slots, logits_sharded = eval_fn(
                    *engine._w_common,
                    engine.gkv,
                    engine.slots,
                    jax.device_put(tok_np, engine._sharding_rep),
                    jax.device_put(qpos_np, engine._sharding_rep),
                    jax.device_put(np.asarray([slot_id], dtype=np.int32), engine._sharding_rep),
                    jax.device_put(np.asarray([True], dtype=np.bool_), engine._sharding_rep),
                    jax.device_put(bt_np, engine._sharding_rep),
                    jax.device_put(np.asarray([pos + take], dtype=np.int32), engine._sharding_rep),
                    jax.device_put(w_phys, engine._sharding_rep),
                    jax.device_put(w_off, engine._sharding_rep),
                    jax.device_put(vtok_np, engine._sharding_rep),
                    jax.device_put(np.asarray([take], dtype=np.int32), engine._sharding_rep),
                )
                # logits_sharded: (C, 1, pad_q, V_loc) -> (take, V_unpad)
                lg_np = np.asarray(logits_sharded, dtype=np.float32)[:, 0, :take, :]
                lg_full = np.transpose(lg_np, (1, 0, 2)).reshape(take, -1)[:, :v_unpad]
                tgt_chunk = np.asarray(seq[pos + 1 : pos + 1 + take], dtype=np.int64)
                yield s_idx, pos, lg_full, tgt_chunk
                pos += take
        finally:
            engine._free_pages.extend(pages)
            engine._free_slots.append(slot_id)


def collect_teacher_forced_logits_v3(
    engine: Any,
    sequences: Sequence[Sequence[int]],
    *,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Run teacher-forced chunked prefill through `LiveTPUv3Engine` and collect `(N, V)` logits.

    For large contexts, prefer `iter_teacher_forced_logit_chunks_v3` + `LogitParityAccumulator` to
    keep host RAM O(chunk_size * V).
    """
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    for _s_idx, _pos, lg_chunk, tgt_chunk in iter_teacher_forced_logit_chunks_v3(
        engine, sequences, chunk_size=chunk_size
    ):
        all_logits.append(lg_chunk)
        all_targets.append(tgt_chunk)
    return np.concatenate(all_logits, axis=0), np.concatenate(all_targets, axis=0)


def measure_dspark_acceptance_v3(
    engine: Any,
    prompts: Sequence[Sequence[int]],
    *,
    decode_steps: int = 8,
) -> dict[str, float]:
    """Measure mean DSpark speculative accepted tokens/step (`α`) on greedy prompts."""
    if engine.dspark_weights is None:
        return {"mean_emitted": 0.0, "alpha": 0.0, "steps": 0.0}

    total_emitted = 0
    total_steps = 0
    for i, p in enumerate(prompts):
        sid = f"__dspark_canary_{i}"
        tok = engine.prefill(sid, list(p), temperature=0.0)
        try:
            for _ in range(int(decode_steps)):
                em = engine.decode_step_dspark([sid], [tok], temperatures=[0.0])[0]
                total_emitted += len(em)
                total_steps += 1
                tok = int(em[-1])
        finally:
            engine.close_session(sid)

    mean_em = total_emitted / float(max(1, total_steps))
    draft_depth = max(1, int(getattr(engine, "draft_depth", 7) or 7))
    alpha = max(0.0, min(1.0, (mean_em - 1.0) / float(draft_depth)))
    return {
        "mean_emitted": float(mean_em),
        "alpha": float(alpha),
        "steps": float(total_steps),
    }


def build_tiny_4chip_tp4_v3_bundle(
    *,
    seed: int = 71,
    num_blocks: int = 1,
    e_total: int = 12,
    i_loc: int = 192,
    group_size: int = 96,
    vocab: int = 512,
    with_dspark: bool = False,
) -> tuple[Any, Any]:
    """Build deterministic 4-chip sharded TP=4 `Inkling2WeightsV3` (+ optional `TunedDSparkWeightsV3`).

    Uses `i_loc=192, group_size=96` (divisible by BOTH `W4_GROUP_SIZE=96` and `W3_GROUP_SIZE=64`!)
    so `W4A8TP4ExpertWeights` and `MixedW3W4TP4ExpertWeights` execute the exact production geometry.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from models.inkling2_small.kernels.moe_w4a8 import W4A8TP4ExpertWeights, pad_w4a8_scales_to_8
    from models.inkling2_small.loader.gguf_stream_loader import (
        Inkling2WeightsV3,
        StackedGlobalDenseV3,
        StackedSWADenseV3,
        TunedDSparkWeightsV3,
    )
    from models.inkling2_small.spec import HIDDEN_SIZE

    devs = jax.devices()
    if len(devs) < 4:
        raise RuntimeError("Requires 4 JAX devices (e.g. XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    devs = devs[:4]
    mesh = Mesh(np.array(devs), ("tp",))
    sh = NamedSharding(mesh, P("tp"))
    rng = np.random.default_rng(seed)

    n_chips = 4
    d_model = HIDDEN_SIZE  # 4608
    n_swa = num_blocks * 5
    n_glob = num_blocks
    num_layers = num_blocks * 6
    v_loc = vocab // n_chips

    def _put(arr, dtype):
        return jax.device_put(jnp.asarray(arr, dtype=dtype), sh)

    def _rep(shape, scale=0.02):
        base = rng.normal(0, scale, (1,) + shape)
        return np.broadcast_to(base, (n_chips,) + shape).copy()

    has_res = np.tile(np.array([False, True, True, True, True] * num_blocks), (n_chips, 1))
    swa_w = StackedSWADenseV3(
        has_attn_res=_put(has_res, jnp.bool_),
        attn_res_query=_put(_rep((n_swa, 1, d_model)), jnp.float32),
        attn_norm=_put(np.ones((n_chips, n_swa, d_model)), jnp.float32),
        ffn_res_query=_put(_rep((n_swa, d_model)), jnp.float32),
        ffn_norm=_put(np.ones((n_chips, n_swa, d_model)), jnp.float32),
        w_qkvgr_i8=_put(rng.integers(-30, 30, (n_chips, n_swa, d_model, 3776)), jnp.int8),
        w_qkvgr_sc=_put(np.full((n_chips, n_swa, 3776), 1e-3), jnp.bfloat16),
        w_o_i8=_put(rng.integers(-30, 30, (n_chips, n_swa, 1536, d_model)), jnp.int8),
        w_o_sc=_put(np.full((n_chips, n_swa, d_model), 1e-3), jnp.bfloat16),
        w_sink=_put(rng.normal(0, 0.01, (n_chips, n_swa, d_model, 12)), jnp.bfloat16),
        q_clip=_put(np.ones((n_chips, n_swa, 12, 128)), jnp.float32),
        rel_clip=_put(np.ones((n_chips, n_swa, 12, 16)), jnp.float32),
        rel_bias=_put(rng.normal(0, 0.02, (n_chips, n_swa, 1024, 16)), jnp.bfloat16),
        k_conv=_put(rng.normal(0, 0.05, (n_chips, n_swa, 256, 4)), jnp.float32),
        v_conv=_put(rng.normal(0, 0.05, (n_chips, n_swa, 256, 4)), jnp.float32),
        attn_post_conv=_put(_rep((n_swa, d_model, 4), 0.05), jnp.float32),
        ffn_post_conv=_put(_rep((n_swa, d_model, 4), 0.05), jnp.float32),
        router_w=_put(_rep((n_swa, d_model, e_total), 0.02), jnp.bfloat16),
        router_bias=_put(np.zeros((n_chips, n_swa, e_total)), jnp.float32),
    )

    glob_w = StackedGlobalDenseV3(
        attn_res_query=_put(_rep((n_glob, 3, d_model)), jnp.float32),
        attn_q_norm=_put(np.ones((n_chips, n_glob, d_model)), jnp.float32),
        attn_k_norm=_put(np.ones((n_chips, n_glob, d_model)), jnp.float32),
        attn_v_norm=_put(np.ones((n_chips, n_glob, d_model)), jnp.float32),
        ffn_res_query=_put(_rep((n_glob, d_model)), jnp.float32),
        ffn_norm=_put(np.ones((n_chips, n_glob, d_model)), jnp.float32),
        w_qgr_i8=_put(rng.integers(-30, 30, (n_chips, n_glob, d_model, 3264)), jnp.int8),
        w_qgr_sc=_put(np.full((n_chips, n_glob, 3264), 1e-3), jnp.bfloat16),
        w_k_i8=_put(rng.integers(-30, 30, (n_chips, n_glob, d_model, 256)), jnp.int8),
        w_k_sc=_put(np.full((n_chips, n_glob, 256), 1e-3), jnp.bfloat16),
        w_v_i8=_put(rng.integers(-30, 30, (n_chips, n_glob, d_model, 256)), jnp.int8),
        w_v_sc=_put(np.full((n_chips, n_glob, 256), 1e-3), jnp.bfloat16),
        w_o_i8=_put(rng.integers(-30, 30, (n_chips, n_glob, 1536, d_model)), jnp.int8),
        w_o_sc=_put(np.full((n_chips, n_glob, d_model), 1e-3), jnp.bfloat16),
        w_sink=_put(rng.normal(0, 0.01, (n_chips, n_glob, d_model, 12)), jnp.bfloat16),
        q_clip=_put(np.ones((n_chips, n_glob, 12, 128)), jnp.float32),
        rel_clip=_put(np.ones((n_chips, n_glob, 12, 16)), jnp.float32),
        rel_bias=_put(rng.normal(0, 0.02, (n_chips, n_glob, 1024, 16)), jnp.bfloat16),
        k_conv=_put(rng.normal(0, 0.05, (n_chips, n_glob, 256, 4)), jnp.float32),
        v_conv=_put(rng.normal(0, 0.05, (n_chips, n_glob, 256, 4)), jnp.float32),
        k_conv_proj=_put(_rep((n_glob, d_model, 8), 0.02), jnp.bfloat16),
        v_conv_proj=_put(_rep((n_glob, d_model, 8), 0.02), jnp.bfloat16),
        attn_post_conv=_put(_rep((n_glob, d_model, 4), 0.05), jnp.float32),
        ffn_post_conv=_put(_rep((n_glob, d_model, 4), 0.05), jnp.float32),
        router_w=_put(_rep((n_glob, d_model, e_total), 0.02), jnp.bfloat16),
        router_bias=_put(np.zeros((n_chips, n_glob, e_total)), jnp.float32),
    )

    gu_sc_raw = np.full((n_chips, num_layers, e_total, d_model // group_size, 2 * i_loc), 2e-3, dtype=np.float32)
    dn_sc_raw = np.full((n_chips, num_layers, e_total, i_loc // group_size, d_model), 2e-3, dtype=np.float32)
    moe_w = W4A8TP4ExpertWeights(
        w_gu_i4=_put(rng.integers(-6, 7, (n_chips, num_layers, e_total, d_model, 2 * i_loc)), jnp.int4),
        w_gu_sc=jax.device_put(pad_w4a8_scales_to_8(jnp.asarray(gu_sc_raw, dtype=jnp.bfloat16)), sh),
        w_dn_i4=_put(rng.integers(-6, 7, (n_chips, num_layers, e_total, i_loc, d_model)), jnp.int4),
        w_dn_sc=jax.device_put(pad_w4a8_scales_to_8(jnp.asarray(dn_sc_raw, dtype=jnp.bfloat16)), sh),
    )

    weights = Inkling2WeightsV3(
        token_embd=_put(rng.normal(0, 0.2, (n_chips, v_loc, d_model)), jnp.bfloat16),
        token_embd_norm=_put(_rep((d_model,), 1.0), jnp.float32),
        output_res_query=_put(_rep((d_model,), 0.02), jnp.float32),
        output_norm=_put(np.ones((n_chips, d_model)), jnp.float32),
        lm_head_i8=_put(rng.integers(-30, 30, (n_chips, d_model, v_loc)), jnp.int8),
        lm_head_sc=_put(np.full((n_chips, v_loc), 2e-3), jnp.bfloat16),
        swa=swa_w,
        glob=glob_w,
        moe=moe_w,
        group_size=group_size,
        log_scale_floor=128000,
        log_scale_alpha=0.1,
        situ_beta=2.0,
        situ_linear_beta=4.0,
        qk_clip=22.6274,
        rel_clip=8.0,
        route_scale=8.0,
        final_logit_softcapping=30.0,
        unpadded_vocab_size=vocab - 5,
    )

    dspark_w = None
    if with_dspark:
        dspark_w = TunedDSparkWeightsV3(
            fuse_alpha=_put(_rep((6, 8), 0.125), jnp.float32),
            dflare_norm=_put(np.ones((n_chips, 5, d_model)), jnp.float32),
            attn_norm=_put(np.ones((n_chips, 5, d_model)), jnp.float32),
            ffn_norm=_put(np.ones((n_chips, 5, d_model)), jnp.float32),
            q_norm=_put(np.ones((n_chips, 5, 128)), jnp.float32),
            k_norm=_put(np.ones((n_chips, 5, 128)), jnp.float32),
            k_ctx_norm=_put(np.ones((n_chips, 5, 128)), jnp.float32),
            w_qkv_i8=_put(rng.integers(-30, 30, (n_chips, 5, d_model, 2048)), jnp.int8),
            w_qkv_sc=_put(np.full((n_chips, 5, 2048), 1e-3), jnp.bfloat16),
            w_kv_ctx_i8=_put(rng.integers(-30, 30, (n_chips, 5, d_model, 512)), jnp.int8),
            w_kv_ctx_sc=_put(np.full((n_chips, 5, 512), 1e-3), jnp.bfloat16),
            w_o_i8=_put(rng.integers(-30, 30, (n_chips, 5, 1536, d_model)), jnp.int8),
            w_o_sc=_put(np.full((n_chips, 5, d_model), 1e-3), jnp.bfloat16),
            w_gate_up_i8=_put(rng.integers(-30, 30, (n_chips, 5, d_model, 512)), jnp.int8),
            w_gate_up_sc=_put(np.full((n_chips, 5, 512), 1e-3), jnp.bfloat16),
            w_down_i8=_put(rng.integers(-30, 30, (n_chips, 5, 256, d_model)), jnp.int8),
            w_down_sc=_put(np.full((n_chips, 5, d_model), 1e-3), jnp.bfloat16),
            dspark_norm=_put(np.ones((n_chips, d_model)), jnp.float32),
            output_norm=_put(np.ones((n_chips, d_model)), jnp.float32),
            mask_embd=_put(_rep((d_model,), 0.1), jnp.bfloat16),
            markov_w1=_put(_rep((vocab, 256), 0.05), jnp.bfloat16),
            joint_proj_step_w=_put(_rep((512, 768), 0.02), jnp.bfloat16),
            joint_proj_ctx_w=_put(_rep((d_model * 2, 768), 0.02), jnp.bfloat16),
            joint_proj_b=_put(np.zeros((n_chips, 768)), jnp.float32),
            fold_w=_put(rng.normal(0, 0.02, (n_chips, 256, v_loc)), jnp.bfloat16),
            fold_b=_put(np.zeros((n_chips, v_loc)), jnp.float32),
            rope_freq_base=1_000_000.0,
            final_logit_softcapping=30.0,
            unpadded_vocab_size=vocab - 5,
        )

    return weights, dspark_w


def run_synthetic_smoke(
    *,
    profile: str = "combined",
    e_hot: int = 4,
    num_blocks: int = 1,
    num_experts: int = 8,
    seq_len: int = 1080,
) -> dict[str, Any]:
    """End-to-end `$0` 4-device CPU parity harness smoke test (`W4 + int8` vs `Mixed W3/W4 + k8v4_for`)."""
    import gc

    from models.inkling2_small.kernels.attention import BLOCKSPEC_PAGE_SIZE
    from models.inkling2_small.serving.engine import LiveTPUv3Engine
    from scripts.convert_mixed_w3w4_moe import convert_inkling2_weights_to_mixed_w3w4

    t0 = time.perf_counter()
    num_layers = num_blocks * 6
    weights_base, _ = build_tiny_4chip_tp4_v3_bundle(
        seed=71,
        num_blocks=num_blocks,
        e_total=num_experts,
        i_loc=64,
        group_size=64,
    )
    rng = np.random.default_rng(72)
    routing_counts = rng.zipf(1.5, size=(num_layers, num_experts)).astype(np.float64)
    weights_cand, _, perm_sha = convert_inkling2_weights_to_mixed_w3w4(
        weights_base,
        e_hot=e_hot,
        boundary_layers=(0, num_layers - 1),
        routing_counts=routing_counts,
    )

    prompt = [int(x) for x in rng.integers(1, int(weights_base.unpadded_vocab_size), size=(seq_len,))]
    eng_base = LiveTPUv3Engine(
        weights_base,
        dspark_weights=None,
        max_context=max(2048, seq_len + 128),
        max_slots=2,
        global_kv_pages=4,
        global_kv_mode="int8",
        enable_prefix_cache=False,
    )
    base_lg, tgt = collect_teacher_forced_logits_v3(eng_base, [prompt], chunk_size=64)
    del eng_base, weights_base
    gc.collect()

    eng_cand = LiveTPUv3Engine(
        weights_cand,
        dspark_weights=None,
        max_context=max(2048, seq_len + 128),
        max_slots=2,
        global_kv_pages=4,
        global_kv_mode="k8v4_for",
        enable_prefix_cache=False,
    )
    cand_lg, _ = collect_teacher_forced_logits_v3(eng_cand, [prompt], chunk_size=64)
    del eng_cand, weights_cand
    gc.collect()

    metrics = compute_logit_parity_metrics(base_lg, cand_lg, target_ids=tgt)
    verdict = evaluate_parity_gate(metrics, profile=profile, require_complete=False)
    return {
        "mode": "synthetic_smoke",
        "num_layers": num_layers,
        "num_experts": num_experts,
        "e_hot": e_hot,
        "seq_len": seq_len,
        "expert_permutation_sha256": perm_sha,
        "metrics": metrics,
        "verdict": verdict,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Parity eval gate for k8v4_for KV & Mixed W3/W4 MoE.")
    ap.add_argument("--base-ckpt", type=str, default=None, help="Baseline torad-tpu-sharded-v1 checkpoint path/URI.")
    ap.add_argument("--cand-ckpt", type=str, default=None, help="Candidate torad-tpu-sharded-v1 checkpoint path/URI (defaults to --base-ckpt).")
    ap.add_argument("--base-kv-mode", type=str, default="int8", choices=["int8", "int4", "hybrid_int4", "k8v4_for"])
    ap.add_argument("--cand-kv-mode", type=str, default="k8v4_for", choices=["int8", "int4", "hybrid_int4", "k8v4_for"])
    ap.add_argument("--profile", type=str, default="combined", choices=sorted(GATE_PROFILES.keys()))
    ap.add_argument("--prompts-jsonl", type=str, default=None, help="JSONL file with {'token_ids': [...]} entries.")
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--max-context", type=int, default=32768)
    ap.add_argument("--global-kv-pages", type=int, default=64)
    ap.add_argument("--dspark-steps", type=int, default=8, help="DSpark canary decode steps per prompt (0 to skip).")
    ap.add_argument(
        "--allow-partial-logits-only",
        action="store_true",
        help="Allow an explicitly labeled partial logits-only verdict when retrieval/DSpark checks are omitted.",
    )
    ap.add_argument("--synthetic-smoke", action="store_true", help="Run $0 4-device CPU smoke test of the eval harness.")
    ap.add_argument("--out-json", type=str, default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.synthetic_smoke:
        report = run_synthetic_smoke(profile=args.profile)
        text = json.dumps(report, indent=2)
        print(text)
        if args.out_json:
            Path(args.out_json).write_text(text + "\n", encoding="utf-8")
        return 0

    if not args.base_ckpt:
        raise SystemExit("Pass --base-ckpt <path_or_gs> (or --synthetic-smoke for $0 CPU harness check).")

    from models.inkling2_small.loader.sharded_checkpoint import load_sharded_checkpoint
    from models.inkling2_small.serving.engine import LiveTPUv3Engine

    try:
        validate_profile_candidate_config(
            profile=args.profile,
            base_ckpt=args.base_ckpt,
            cand_ckpt=args.cand_ckpt,
            cand_kv_mode=args.cand_kv_mode,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    cand_ckpt = args.cand_ckpt or args.base_ckpt

    prompts: list[list[int]] = []
    if args.prompts_jsonl:
        for line in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                prompts.append([int(t) for t in obj["token_ids"]])
    if not prompts:
        raise SystemExit("Provide --prompts-jsonl with at least one {'token_ids': [...]} sequence.")

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="torad_parity_chunks_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        chunk_meta: list[tuple[int, int, Path, Path]] = []

        base_w, base_ds, _, _ = load_sharded_checkpoint(args.base_ckpt, load_dspark=(args.dspark_steps > 0))
        eng_base = LiveTPUv3Engine(
            base_w,
            dspark_weights=base_ds,
            max_context=args.max_context,
            max_slots=4,
            global_kv_pages=args.global_kv_pages,
            global_kv_mode=args.base_kv_mode,
            enable_prefix_cache=False,
        )
        for ch_idx, (s_idx, pos, lg_chunk, tgt_chunk) in enumerate(
            iter_teacher_forced_logit_chunks_v3(eng_base, prompts, chunk_size=args.chunk_size)
        ):
            lg_path = tmp_dir / f"base_lg_{ch_idx:06d}.npy"
            tg_path = tmp_dir / f"base_tg_{ch_idx:06d}.npy"
            np.save(lg_path, lg_chunk)
            np.save(tg_path, tgt_chunk)
            chunk_meta.append((s_idx, pos, lg_path, tg_path))
            del lg_chunk, tgt_chunk
        base_ds_m = (
            measure_dspark_acceptance_v3(eng_base, prompts[:4], decode_steps=args.dspark_steps)
            if (args.dspark_steps > 0 and base_ds is not None)
            else None
        )
        del eng_base, base_w, base_ds
        gc.collect()

        cand_w, cand_ds, _, _ = load_sharded_checkpoint(cand_ckpt, load_dspark=(args.dspark_steps > 0))
        validate_profile_candidate_config(
            profile=args.profile,
            base_ckpt=args.base_ckpt,
            cand_ckpt=cand_ckpt,
            cand_kv_mode=args.cand_kv_mode,
            cand_weights=cand_w,
        )
        eng_cand = LiveTPUv3Engine(
            cand_w,
            dspark_weights=cand_ds,
            max_context=args.max_context,
            max_slots=4,
            global_kv_pages=args.global_kv_pages,
            global_kv_mode=args.cand_kv_mode,
            enable_prefix_cache=False,
        )
        acc = LogitParityAccumulator()
        cand_chunks_seen = 0
        for ch_idx, (s_idx, pos, cand_lg_chunk, cand_tgt_chunk) in enumerate(
            iter_teacher_forced_logit_chunks_v3(eng_cand, prompts, chunk_size=args.chunk_size)
        ):
            if ch_idx >= len(chunk_meta):
                raise RuntimeError("Candidate produced more logit chunks than baseline")
            exp_s_idx, exp_pos, lg_path, tg_path = chunk_meta[ch_idx]
            if (s_idx, pos) != (exp_s_idx, exp_pos):
                raise RuntimeError(
                    f"Aligned chunk mismatch at {ch_idx}: base=({exp_s_idx},{exp_pos}) vs cand=({s_idx},{pos})"
                )
            base_lg_chunk = np.load(lg_path)
            base_tgt_chunk = np.load(tg_path)
            acc.update(
                base_lg_chunk,
                cand_lg_chunk,
                base_target_ids=base_tgt_chunk,
                cand_target_ids=cand_tgt_chunk,
            )
            del base_lg_chunk, base_tgt_chunk, cand_lg_chunk, cand_tgt_chunk
            lg_path.unlink(missing_ok=True)
            tg_path.unlink(missing_ok=True)
            cand_chunks_seen += 1
        if cand_chunks_seen != len(chunk_meta):
            raise RuntimeError(f"Chunk count mismatch: base={len(chunk_meta)} vs cand={cand_chunks_seen}")
        cand_ds_m = (
            measure_dspark_acceptance_v3(eng_cand, prompts[:4], decode_steps=args.dspark_steps)
            if (args.dspark_steps > 0 and cand_ds is not None)
            else None
        )
        del eng_cand, cand_w, cand_ds
        gc.collect()

    metrics = acc.finalize()
    if base_ds_m is not None and cand_ds_m is not None:
        metrics["dspark_alpha_base"] = base_ds_m["alpha"]
        metrics["dspark_alpha_cand"] = cand_ds_m["alpha"]
        metrics["dspark_alpha_drop"] = float(base_ds_m["alpha"] - cand_ds_m["alpha"])

    verdict = evaluate_parity_gate(
        metrics,
        profile=args.profile,
        require_complete=(not args.allow_partial_logits_only),
    )
    report = {
        "mode": "parity_gate",
        "base_ckpt": args.base_ckpt,
        "cand_ckpt": cand_ckpt,
        "base_kv_mode": args.base_kv_mode,
        "cand_kv_mode": args.cand_kv_mode,
        "num_prompts": len(prompts),
        "metrics": metrics,
        "verdict": verdict,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.out_json:
        Path(args.out_json).write_text(text + "\n", encoding="utf-8")
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
