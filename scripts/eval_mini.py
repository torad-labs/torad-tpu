"""Export Small's rendered matrix once; replay a pair on Mini or compare full logits offline.

Each turn scores its final 256 IDs. Row i follows input ids[-257+i] and predicts
ids[-256+i]. A scored turn needs 200,256 IDs; greedy replay needs 200,000.
No generated tokens enter either teacher-forced history. With --visits on
both hosts, compare reports per-visit aggregates and each top-1 miss's
zero-based visit trajectory. First hidden difference means exact inequality,
not a significance threshold; first route difference ignores expert order.
"""

import argparse
from bisect import bisect_right
import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from benchmarks.claude_code_workload import load_pair, stdlib_chunks
from benchmarks.eval_k8v4_w3w4_parity import compute_logit_parity_metrics
from scripts.bench_mini import benchmark, ids_digest, shared_prefix, time_pair
from scripts.mini_native_reference import (
    OWNERS,
    ROWS,
    VISITS,
    VOCAB,
    read_visits,
    visit_metadata,
)
from tools.prepare_claude_code_replay_inputs import TIERS as CAPTURE_LENGTHS


def captured_workloads(paths, token_floors, count_tokens):
    """Assign each unpadded cold request to its highest reached floor; never fill missing lanes."""
    floors = sorted(set(token_floors or [0]))
    groups = {n: [] for n in floors}
    seen = set()
    for path in paths:
        cold, _ = load_pair(path)
        index = bisect_right(floors, count_tokens(cold)) - 1 if floors != [0] else 0
        if index < 0:
            continue
        history = [cold.get("system"), cold.get("tools"), cold["messages"]]
        digest = hashlib.sha256(
            json.dumps(history, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        ).digest()
        if digest in seen:
            raise ValueError("duplicate cold history in capture matrix")
        seen.add(digest)
        groups[floors[index]].append(path)
    return [
        (f"captured-code-{n}" if n else "local-captures", lambda lane, files=files: load_pair(files[lane]), len(files))
        for n, files in groups.items()
    ]


def _read_turn(i, chunk):
    where, content = chunk
    tid = f"toolu_read_{i}"
    return [
        {"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": "Read", "input": {"location": where}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid, "content": content}]},
    ]


def source_pair(target, lane, chunks, count):
    """Build an offline numerical parity prompt pair from stdlib chunks sized via the serving renderer."""
    if not chunks:
        raise ValueError("no standard-library source available; supply a sanitized request pair")
    start = lane * 47 % len(chunks)
    ordered = chunks[start:] + chunks[:start]
    body = {
        "system": f"You are reviewing Python source in workspace {lane}. Cite the files you read.",
        "tools": [{"name": "Read", "description": "Read source at a file and line.",
                   "input_schema": {"type": "object", "properties": {"location": {"type": "string"}},
                                    "required": ["location"]}}],
        "messages": [{"role": "user", "content": "Review these modules. Explain one failure mode and propose a regression test."}],
    }

    def history(n):
        return {**body, "messages": body["messages"] + [
            msg for i, chunk in enumerate(ordered[:n]) for msg in _read_turn(i, chunk)
        ]}

    hi = min(len(ordered) - 1, max(1, target // 700))
    lo = 0
    while count(history(hi)) < target:
        if hi >= len(ordered) - 1:
            raise ValueError(f"public-source corpus cannot supply {target} tokens without repetition")
        lo, hi = hi, min(len(ordered) - 1, max(hi + 1, hi * 2))
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if count(history(mid)) < target:
            lo = mid
        else:
            hi = mid
    cold = history(hi)
    follow = {**cold, "messages": cold["messages"] + _read_turn(hi, ordered[hi])}
    return cold, follow

DEFAULT_LENGTHS = (250_000, 291_000)
DEFAULT_OUTPUT_TOKENS = 256
MIN_CONTEXT = min(CAPTURE_LENGTHS)


def _context_floor(value):
    n = int(value)
    if n < MIN_CONTEXT:
        raise argparse.ArgumentTypeError(f"session pairs start at {MIN_CONTEXT:,} input tokens")
    return n


def add_workload_arguments(parser):
    parser.add_argument("--bench-lengths", type=_context_floor, nargs="+", metavar="MIN_TOKENS",
                        help=f"Rendered floors: captures {CAPTURE_LENGTHS}, public-source matrix {DEFAULT_LENGTHS}.")
    parser.add_argument("--bench-traces", type=Path, nargs="+", metavar="PAIR.json",
                        help="Sanitized Messages cold/followup pairs; no padding or duplicated sessions.")
    parser.add_argument("--bench-output-tokens", type=int, default=DEFAULT_OUTPUT_TOKENS,
                        help="Maximum new tokens per request, subject to the request's own limit and EOS.")


def request_ids(body, tokenizer):
    """Use the serving renderer for both sizing and offline logit-parity export."""
    from torad_tpu.models.inkling2_small.chat import render_inkling2_prompt
    from torad_tpu.api.media import _anthropic_to_openai_messages

    messages, tools, effort = _anthropic_to_openai_messages(body)
    prompt = render_inkling2_prompt(messages, tools=tools, reasoning_effort=effort)
    return tokenizer.encode(prompt, add_special_tokens=False).ids


def output_budget(body, limit):
    return min(body.get("max_tokens", limit), limit)


def matrix_workloads(args, tokenizer):
    """Long-context token-ID pair selection for offline numerical logit-parity scoring."""
    def count(body):
        return len(request_ids(body, tokenizer))

    if args.bench_traces:
        workloads = captured_workloads(args.bench_traces, args.bench_lengths or CAPTURE_LENGTHS, count)
    else:
        chunks = stdlib_chunks()
        workloads = [(f"stdlib-code-{n}", lambda lane, n=n: source_pair(n, lane, chunks, count), None)
                     for n in (args.bench_lengths or DEFAULT_LENGTHS)]
    return workloads, count

STEPS = ROWS
HF_CHUNK = 1024
TURNS = ("cold", "followup")


def _check_ids(ids, targets=0):
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= VOCAB):
        raise ValueError(f"Expected a full vector of integer ids in [0, {VOCAB})")
    if len(ids) - targets < MIN_CONTEXT:
        raise ValueError(f"Need at least {MIN_CONTEXT:,} context tokens before the first prediction")


@dataclass
class ReplayPair:
    name: str
    cold: list[int]
    followup: list[int]
    budgets: tuple[int, int]

    def __post_init__(self):
        if len(self.budgets) != 2 or any(type(n) is not int or n < 1 for n in self.budgets):
            raise ValueError("Expected two positive integer output budgets")
        for ids in (self.cold, self.followup):
            _check_ids(np.asarray(ids))

    def save(self, path):
        np.savez(path, cold=np.asarray(self.cold, "<i4"), followup=np.asarray(self.followup, "<i4"),
                 budgets=np.asarray(self.budgets, "<i8"))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            cold, followup = data["cold"], data["followup"]
            if any(ids.dtype != np.dtype("<i4") or ids.ndim != 1 for ids in (cold, followup)):
                raise ValueError("Expected 1-D int32 cold and followup ids")
            budgets = tuple(data["budgets"].tolist()) if "budgets" in data else (DEFAULT_OUTPUT_TOKENS,) * 2
        return cls(path.stem, cold.tolist(), followup.tolist(), budgets)


def replay_pairs(args, tokenizer):
    """Public lane zero, or each explicit capture in Small's rendered tier order."""
    workloads, _ = matrix_workloads(args, tokenizer)
    for label, get, available in workloads:
        for lane in range(1 if available is None else available):
            cold, followup = get(lane)
            budgets = tuple(output_budget(body, args.bench_output_tokens) for body in (cold, followup))
            name = label if not lane else f"{label}-lane{lane:02}"
            yield ReplayPair(name, request_ids(cold, tokenizer), request_ids(followup, tokenizer), budgets)


def _check_logits(logits):
    if logits.shape != (STEPS, VOCAB) or logits.dtype.kind != "f":
        raise ValueError(f"Expected full floating logits [{STEPS}, {VOCAB}], got {logits.shape} {logits.dtype}")


def _visits(ref, port, offsets, ids, logits, candidate):
    """Reduce one visit at a time; keep full curves only for actual misses."""
    x, routes = ref
    y, other_routes = port
    overlap = None
    if routes is not None and other_routes is not None:
        # HF top_k is unsorted. Each side already has eight distinct experts.
        overlap = (routes[..., :, None] == other_routes[..., None, :]).any(-1).mean(-1)

    cosine = np.empty((len(VISITS), STEPS), np.float64)
    relative = np.empty_like(cosine)
    visits = []
    for i, (owner, p) in enumerate(VISITS):
        a, b = x[i].astype(np.float64), y[i].astype(np.float64)
        norm = np.linalg.norm(a, axis=-1)
        cosine[i] = (a * b).sum(-1) / (norm * np.linalg.norm(b, axis=-1))
        relative[i] = np.linalg.norm(a - b, axis=-1) / norm
        row = {"visit": i, "owner": owner, "pass": p, "cosine": float(cosine[i].mean()),
               "worst_cosine": float(cosine[i].min()), "worst_offset": int(cosine[i].argmin())}
        if overlap is not None:
            row.update(router_overlap=float(overlap[i].mean()), same_set=float((overlap[i] == 1).mean()))
        visits.append(row)

    def first(mask):
        return int(mask.argmax()) if mask.any() else None

    def probability(scores, token):
        scores = scores.astype(np.float64)
        weights = np.exp(scores - scores.max())
        return float(weights[token] / weights.sum())

    misses = []
    for offset in offsets:
        token = int(logits[offset].argmax())
        miss = {
            "offset": offset, "predictor_position": len(ids) - STEPS - 1 + offset,
            "target_id": int(ids[-STEPS + offset]), "reference_id": token,
            "candidate_id": int(candidate[offset].argmax()),
            "reference_top1_prob": probability(logits[offset], token),
            "candidate_prob_for_reference": probability(candidate[offset], token),
            "first_hidden_difference": first((x[:, offset] != y[:, offset]).any(-1)),
            "cosine_by_visit": cosine[:, offset].tolist(),
            "relative_l2_by_visit": relative[:, offset].tolist(),
        }
        if overlap is not None:
            miss.update(first_route_difference=first(overlap[:, offset] < 1),
                        router_overlap_by_visit=overlap[:, offset].tolist())
        misses.append(miss)
    return visits, misses


def compare(ref, port, *, expected_ids=None):
    """Reference first: exact FP64 distribution metrics over the unpadded vocabulary."""
    ids, candidate_ids = ref["ids"], port["ids"]
    _check_ids(ids, STEPS)
    _check_ids(candidate_ids, STEPS)
    if not np.array_equal(ids, candidate_ids) or (expected_ids is not None and not np.array_equal(ids, expected_ids)):
        raise ValueError("Misaligned ids")
    ref_trace, port_trace = read_visits(ref, len(ids)), read_visits(port, len(ids))
    base, candidate = ref["logits"], port["logits"]
    _check_logits(base)
    _check_logits(candidate)
    result = compute_logit_parity_metrics(base, candidate, target_ids=ids[-STEPS:])
    result.update(
        turn_tokens=len(ids), context_tokens=len(ids) - STEPS, ids_sha256=ids_digest(ids),
        top1_mismatch_offsets=np.flatnonzero(base.argmax(1) != candidate.argmax(1)).tolist(),
    )
    if ref_trace is not None and port_trace is not None:
        result["visits"], result["mismatch_visits"] = _visits(
            ref_trace, port_trace, result["top1_mismatch_offsets"], ids, base, candidate,
        )
    return result


def compare_pair(pair, reference, candidate):
    def metadata(path):
        path = path / "capture.json"
        return json.loads(path.read_text()) if path.exists() else {}

    left, right = metadata(reference), metadata(candidate)
    report = {"reference": left.get("kind", "external"), "candidate": right.get("kind", "external")}
    for side, meta in (("reference", left), ("candidate", right)):
        if "variant" in meta:
            report[f"{side}_variant"] = meta["variant"]
    for turn in TURNS:
        ids = getattr(pair, turn)
        expected = {
            "turn_tokens": len(ids), "context_tokens": len(ids) - STEPS, "ids_sha256": ids_digest(ids),
            "scored_tokens": STEPS, "predictor_start": len(ids) - STEPS - 1, "predictor_stop": len(ids) - 1,
        }
        with (np.load(reference / f"{turn}.npz", allow_pickle=False) as ref,
              np.load(candidate / f"{turn}.npz", allow_pickle=False) as port):
            for data, meta in ((ref, left), (port, right)):
                declared = meta.get(turn, {})
                expected["visits"] = len(VISITS) if "hidden" in data.files else 0
                for key, value in expected.items():
                    if key in declared and declared[key] != value:
                        raise ValueError(f"Misaligned {turn} capture metadata: {key}")
            report[turn] = compare(ref, port, expected_ids=ids)
    return report


def _write_report(path, report):
    text = json.dumps(report, indent=2, allow_nan=False)
    if path is not None:
        path.write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)


def capture(pair, out, runner, shared, *, snapshot=None):
    """Fork before either scored window, including its first predictor token."""
    if snapshot is None:
        snapshot = runner.start(pair.cold[:shared], max(len(pair.cold), len(pair.followup)) - 1)
    report = dict(runner.meta)
    for turn in TURNS:
        ids = getattr(pair, turn)
        # Mini histories are immutable. HF's cache mutates, including convolution state.
        cache = runner.fork(snapshot) if turn == "cold" else snapshot
        prefix = len(ids) - STEPS - 1
        try:
            arrays = runner.score(cache, ids[shared:prefix], ids[prefix:-1])
        finally:
            if hasattr(runner, "free") and cache is not snapshot:
                runner.free(cache)
        _check_logits(arrays["logits"])
        if runner.visits:
            arrays.update(visit_metadata(len(ids)))
            read_visits(arrays, len(ids))
        np.savez(out / f"{turn}.npz", ids=np.asarray(ids, "<i4"), **arrays)
        del arrays
        report[turn] = {
            "turn_tokens": len(ids), "context_tokens": len(ids) - STEPS,
            "reused_tokens": 0 if turn == "cold" else shared,
            "scored_tokens": STEPS, "generated_tokens": 0, "ids_sha256": ids_digest(ids),
        }
        if runner.visits:
            report[turn].update(visits=len(VISITS), predictor_start=prefix, predictor_stop=len(ids) - 1)
        _write_report(out / "capture.json", report)


def load_mini(source, on_visit=None, *, shared_attention=False, tp4=False, kv_mode="bf16"):
    if tp4:
        from torad_tpu.config.platform import ensure_v5p_libtpu_flags

        ensure_v5p_libtpu_flags()
    import jax
    from jax.sharding import Mesh

    from torad_tpu.models.inkling2_mini.inference import MiniModel
    from torad_tpu.models.inkling2_mini.loader import MiniCheckpoint

    checkpoint = MiniCheckpoint(source)
    if tp4:
        from torad_tpu.models.inkling2_mini.serving import (
            MINI_PRIMARY_PREFILL_CHUNK,
            recommend_mini_global_kv_pages,
        )
        from torad_tpu.models.inkling2_mini.spec import PAGE_SIZE
        from torad_tpu.models.inkling2_mini.tp4_engine import MiniTP4Engine, MiniTP4ModelAdapter

        devices = jax.devices("tpu")
        if len(devices) < 4:
            raise RuntimeError(f"--tp4 requires 4 TPU chips, found {len(devices)}")
        mesh = Mesh(np.asarray(devices[:4]), ("tp",))
        weights = checkpoint.load_tp4(mesh)
        num_phys_pages = recommend_mini_global_kv_pages(
            devices[:4],
            max_slots=8,
            has_dspark=False,
            kv_mode=kv_mode,
            fallback_pages=1280,
        )
        max_pages_per_seq = max(448, min(num_phys_pages, 442_368 // PAGE_SIZE))
        engine = MiniTP4Engine(
            mesh,
            weights,
            max_slots=8,
            num_phys_pages=num_phys_pages,
            max_pages_per_seq=max_pages_per_seq,
            kv_mode=kv_mode,
        )
        warmup_s = engine.warmup(prefill_chunk=MINI_PRIMARY_PREFILL_CHUNK, include_scoring_logits=True)
        model = MiniTP4ModelAdapter(engine)
        weight_bytes = int(sum(int(w.nbytes) for w in jax.tree_util.tree_leaves(weights)))
        meta = {
            "kind": "mini-tp4-ep4-checkpoint",
            "variant": f"tp4-ep4-fused-48visit-small-attn-{kv_mode}",
            "jax": jax.__version__, "chip": devices[0].device_kind,
            "chips_used": 4, "weight_bytes": weight_bytes, "kv_mode": kv_mode,
            "num_phys_pages": num_phys_pages, "max_pages_per_seq": max_pages_per_seq,
            "warmup_s": warmup_s,
        }
        return model, meta, checkpoint.index.config["eos_token_id"]

    device = jax.devices("tpu")[0]
    weights = checkpoint.load(device=device)
    model = MiniModel(checkpoint.config, weights, expert_mode="checkpoint", on_visit=on_visit,
                      shared_attention=shared_attention)
    meta = {
        "kind": "mini-checkpoint-shared-attention" if shared_attention else "mini-checkpoint",
        "jax": jax.__version__, "chip": device.device_kind,
        "chips_used": 1, "weight_bytes": sum(w.nbytes for w in weights.values()),
    }
    if shared_attention:
        from torad_tpu.models.inkling2_mini.shared_attention import PAGE

        meta["variant"] = f"small-bf16-page{PAGE}-nvfp4-pallas-group128-w13-w2"
    return model, meta, checkpoint.index.config["eos_token_id"]


class Candidate:
    def __init__(self, source, visits, *, shared_attention=False, tp4=False, kv_mode="bf16"):
        if tp4 and visits:
            raise ValueError("--visits tracing is not supported with --tp4 single-step fused execution")
        self.visits = visits
        self.tp4 = tp4
        self.taps = []
        self.model, self.meta, self.eos = load_mini(
            source, shared_attention=shared_attention, tp4=tp4, kv_mode=kv_mode,
        )

    @cached_property
    def predictor(self):
        """Only the scored rows need a JIT that returns routes. Never alter the timed model."""
        if not self.visits:
            return self.model
        from torad_tpu.models.inkling2_mini.inference import MiniModel

        # MiniModel takes ownership of its weight mapping. Share only immutable JAX buffers.
        return MiniModel(deepcopy(self.model.config), self.model.weights.copy(), expert_mode="checkpoint",
                         on_visit=self.record, shared_attention=self.model.shared_attention)

    def record(self, owner, hidden, routes):
        self.taps.append((owner, hidden, routes))

    def start(self, ids, capacity):
        return self.model.prefill(ids, self.model.init_cache(capacity))[1]

    def fork(self, cache):
        if hasattr(self.model, "fork_cache"):
            return self.model.fork_cache(cache)
        return cache

    def free(self, cache):
        if hasattr(self.model, "free_cache"):
            self.model.free_cache(cache)

    def score(self, cache, tail, predictors):
        if tail:
            _, cache = self.model.prefill(tail, cache)
        logits = np.empty((STEPS, VOCAB), dtype=np.float32)
        hidden, routes = [], []
        for row, token in enumerate(predictors):
            scores, cache = self.predictor.prefill([token], cache)
            if scores.shape != (VOCAB,):
                raise ValueError(f"Expected {VOCAB} candidate logits, got {scores.shape}")
            logits[row] = np.asarray(scores)
            if self.visits:
                if [owner for owner, _, _ in self.taps] != OWNERS:
                    raise ValueError("Unexpected candidate visit order")
                # MiniModel._visit returns the residual after the MLP short conv,
                # before the next AttnRes read. Each predictor is a singleton.
                hidden.append(np.stack([np.asarray(h, np.float32).squeeze(0) for _, h, _ in self.taps]))
                routes.append(np.stack([np.asarray(r).squeeze(0) for _, _, r in self.taps]))
                self.taps.clear()

        arrays = {"logits": logits}
        if self.visits:
            arrays.update(hidden=np.stack(hidden, axis=1), routes=np.stack(routes, axis=1))
        return arrays


class HFReference:
    """Optional Transformers BF16 comparison, not native GPU checkpoint arithmetic."""

    def __init__(self, source, visits):
        import torch
        import transformers
        from transformers import Inkling2LoopForConditionalGeneration

        model, info = Inkling2LoopForConditionalGeneration.from_pretrained(
            source, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager",
            experts_implementation="eager", output_loading_info=True,
        )
        for kind in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if info.get(kind):
                raise ValueError(f"Reference load {kind}: {str(info[kind])[:450]}")
        self.model = model.eval()
        self.visits = visits
        self.meta = {
            "kind": "transformers-bf16-not-native", "transformers": transformers.__version__,
            "torch": str(torch.__version__), "dtype": str(model.dtype), "device": str(model.device),
            "attention": "eager", "experts": "eager", "prefill_chunk": HF_CHUNK,
        }

    fork = staticmethod(deepcopy)

    def _advance(self, ids, cache):
        import torch
        from transformers.cache_utils import DynamicCache

        start = 0 if cache is None else cache.get_seq_length(0)
        for offset in range(0, len(ids), HF_CHUNK):
            chunk = ids[offset:offset + HF_CHUNK]
            cache = self.model(input_ids=torch.tensor([chunk]), cache=cache, use_cache=True,
                               logits_to_keep=1).cache
            if not isinstance(cache, DynamicCache) or len(cache.layers) != len(OWNERS):
                raise ValueError("Expected a 48-visit HF DynamicCache")
            end = start + offset + len(chunk)
            if any(cache.get_seq_length(i) != end for i in range(len(OWNERS))):
                raise ValueError(f"Misaligned HF cache at {end}")
        return cache

    def start(self, ids, capacity):
        return self._advance(ids, None)

    def score(self, cache, tail, predictors):
        import torch

        cache = self._advance(tail, cache)
        hidden, routes, handles = [], [], []

        def record(owner, target):
            def hook(_module, _args, result):
                data = result[2] if target is routes else result
                data = data.reshape(-1, data.shape[-1]).detach()
                target.append((owner, (data.int() if target is routes else data.float()).cpu().numpy().copy()))
            return hook

        try:
            if self.visits:
                for owner, layer in enumerate(self.model.model.language_model.layers):
                    handles.append(layer.register_forward_hook(record(owner, hidden)))
                    handles.append(layer.mlp.gate.register_forward_hook(record(owner, routes)))
            result = self.model(input_ids=torch.tensor([predictors]), cache=cache, use_cache=True,
                                logits_to_keep=STEPS)
        finally:
            for handle in handles:
                handle.remove()

        arrays = {"logits": result.logits[0].float().cpu().numpy()}
        if self.visits:
            if any([owner for owner, _ in taps] != OWNERS for taps in (hidden, routes)):
                raise ValueError("Unexpected HF visit order")
            arrays.update(hidden=np.stack([x for _, x in hidden]),
                          routes=np.stack([x for _, x in routes]))
        return arrays


def export(args):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    exported = []
    for pair in replay_pairs(args, tokenizer):
        path = args.out / f"{pair.name}.npz"
        pair.save(path)
        exported.append({
            "path": str(path), "cold": len(pair.cold), "followup": len(pair.followup),
            "budgets": pair.budgets,
        })
    if not exported:
        raise ValueError("No replay pairs met the requested floors")
    _write_report(None, exported)


def stop_ids(source, eos):
    from tokenizers import Tokenizer

    from torad_tpu.models.inkling2_small.chat import (
        END_SAMPLING,
        ENDOFTEXT,
    )

    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    stops = set(eos if isinstance(eos, list) else [eos])
    stops.update(tokenizer.token_to_id(t) for t in (END_SAMPLING, ENDOFTEXT))
    return stops


def run_benchmark(args, pair):
    model, report, eos = load_mini(
        args.source, shared_attention=args.shared_attention, tp4=args.tp4, kv_mode=args.kv_mode,
    )
    stops = stop_ids(args.source, eos)
    def publish(label, sample):
        report[label] = sample
        _write_report(args.out / "benchmark.json", report)

    for label, sample in benchmark(model, pair.cold, pair.followup, pair.budgets,
                                   stop_ids=stops, warm=args.warm, on_cold=publish):
        publish(label, sample)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    render = stages.add_parser("export", help="Render one <workload>.npz per pair from Small's matrix")
    render.add_argument("source", type=Path, help="Local snapshot containing tokenizer.json")
    render.add_argument("out", type=Path, help="Output directory")
    add_workload_arguments(render)
    for stage, description in (
        ("candidate", "Capture checkpoint-mode Mini on one TPU"),
        ("reference", "Capture Transformers BF16 on CPU (not native GPU)"),
        ("benchmark", "Time greedy Mini from fresh and reused context"),
    ):
        cmd = stages.add_parser(stage, help=description, description=description)
        cmd.add_argument("source", type=Path, help="Local Mini checkpoint")
        cmd.add_argument("pair", type=Path, help="Exported input pair .npz")
        cmd.add_argument("out", type=Path, help="Output directory")
        if stage in ("candidate", "benchmark"):
            cmd.add_argument("--shared-attention", action="store_true",
                             help="Use Small BF16 attention, 1024-row pages and grouped NVFP4 W13/W2 Pallas")
            cmd.add_argument("--tp4", action="store_true",
                             help="Run 4-chip TP=4/EP=4 fused Mini engine sharing Small's Pallas kernels")
            cmd.add_argument("--kv-mode", choices=("bf16", "int8"), default="bf16",
                             help="KV cache precision for --tp4 (bf16 for exact parity, int8 for high concurrency)")
        if stage == "benchmark":
            cmd.add_argument("--warm", action="store_true", help="Repeat once with a new empty cache")
        else:
            cmd.add_argument("--visits", action="store_true", help="Include late hidden states and routed IDs")
            if stage == "candidate":
                cmd.add_argument("--time-generation", action="store_true",
                                 help="Time untraced greedy turns, then score from the same prefix (also with --visits)")
    offline = stages.add_parser("compare", help="Compare both turns offline; no weights or Transformers")
    offline.add_argument("pair", type=Path, help="Exported input pair .npz")
    offline.add_argument("reference", type=Path, help="Reference directory with cold.npz and followup.npz")
    offline.add_argument("candidate", type=Path, help="Candidate directory with cold.npz and followup.npz")
    offline.add_argument("--out", type=Path, help="Also write the JSON report to this file")
    args = parser.parse_args(argv)

    if args.stage == "export":
        args.out.mkdir(parents=True, exist_ok=True)
        return export(args)
    pair = ReplayPair.load(args.pair)
    if args.stage == "compare":
        return _write_report(args.out, compare_pair(pair, args.reference, args.candidate))

    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "benchmark":
        return run_benchmark(args, pair)

    shared = shared_prefix(pair.cold, pair.followup, targets=STEPS)
    if args.stage == "reference":
        import torch

        with torch.inference_mode():
            capture(pair, args.out, HFReference(args.source, args.visits), shared)
    else:
        runner = Candidate(
            args.source, args.visits, shared_attention=args.shared_attention,
            tp4=args.tp4, kv_mode=args.kv_mode,
        )
        snapshot = None
        if args.time_generation:
            def publish(timing):
                _write_report(args.out / "benchmark.json", {**runner.meta, "first": timing})

            stops = stop_ids(args.source, runner.eos)
            timing, snapshot = time_pair(runner.model, pair.cold, pair.followup, pair.budgets,
                                         stops, shared, on_cold=publish)
            publish(timing)
        capture(pair, args.out, runner, shared, snapshot=snapshot)


if __name__ == "__main__":
    main()
