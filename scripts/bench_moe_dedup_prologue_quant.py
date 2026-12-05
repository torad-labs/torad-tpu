#!/usr/bin/env python3
"""On-device parity + timing of the prologue-quantized TP=4 W4A8 MoE candidate against the default kernel.

Compares `w4a8_moe_tp4_dedup_in_vmem_pallas(...)` (default, XLA-quantized) with
`w4a8_moe_tp4_dedup_in_vmem_pallas(..., prologue_quant=True)` (candidate from MaxKernel `run_d5023984`)
on one TPU chip at the real Inkling 2 TP=4 shapes (`K=4608, I_loc=576, D=4608, E=384, G=96`, 4D weights).

Stages, in order; the first failure exits non-zero and nothing after it is reported as a result:
  0. Quantizer parity on the chip: the in-kernel prologue quantizer against the jitted public
     `dynamic_quantize_activations_i8`, on tie-rich bf16 data. Codes and scales must be identical.
  1. Per `(T, routing)` case: both programs are traced and executed, the dispatch is checked (the
     candidate must be traced for `T <= 128` and must not be for the boundary `T > 128`), outputs must be
     finite, shaped alike, equal within `--rtol/--atol`, and exactly zero on rows with no valid route.
  2. Timing, only for cases that passed: per-call time with a host sync on every call (what one MoE call
     costs end to end) and batched time (`--batch` calls queued back to back, then every output synced,
     divided by the batch), alternating the two programs each round so clock or thermal drift hits both.

It needs a TPU backend and does not acquire one itself: run it only when the chip is free. With
`--smoke-cpu` it uses tiny dims under Pallas interpret mode to exercise the harness; that run says nothing
about the kernels' speed or compile behavior on a chip.

Example:
    python scripts/bench_moe_dedup_prologue_quant.py --tokens 64 96 128 129 --out /tmp/moe_pq.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402

from models.inkling2_small.kernels import moe_w4a8 as moe_mod  # noqa: E402
from models.inkling2_small.kernels.moe_w4a8 import (  # noqa: E402
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8TP4ExpertWeights,
    dynamic_quantize_activations_i8,
    w4a8_moe_tp4_dedup_in_vmem_pallas,
)

REAL_DIMS = dict(n_experts=384, k_dim=4608, i_loc=576, d_dim=4608, n_layers=2)
SMOKE_DIMS = dict(n_experts=24, k_dim=384, i_loc=192, d_dim=256, n_layers=2)
K_TOP = 8
ROUTING_CASES = ("zipf", "masked_tail", "masked_blocks", "all_masked")


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------
def make_weights(dims: dict[str, int], seed: int) -> W4A8TP4ExpertWeights:
    """Random int4 weights and bf16 group scales generated directly on the device."""
    n_l, n_e, k, i_loc, d = (dims[k_] for k_ in ("n_layers", "n_experts", "k_dim", "i_loc", "d_dim"))
    g = W4A8_DEFAULT_GROUP_SIZE
    gu_rows = ((k // g + 7) // 8) * 8
    dn_rows = ((i_loc // g + 7) // 8) * 8
    keys = jax.random.split(jax.random.PRNGKey(seed), 4)

    def _i4(key, shape):
        return jax.random.randint(key, shape, -8, 8, dtype=jnp.int8).astype(jnp.int4)

    def _sc(key, shape):
        return jax.random.uniform(key, shape, jnp.float32, 0.005, 0.02).astype(jnp.bfloat16)

    w = W4A8TP4ExpertWeights(
        w_gu_i4=_i4(keys[0], (n_l, n_e, k, 2 * i_loc)),
        w_gu_sc=_sc(keys[1], (n_l, n_e, gu_rows, 2 * i_loc)),
        w_dn_i4=_i4(keys[2], (n_l, n_e, i_loc, d)),
        w_dn_sc=_sc(keys[3], (n_l, n_e, dn_rows, d)),
    )
    jax.block_until_ready(w)
    return w


def zipf_routing(rng: np.random.Generator, n_tok: int, n_experts: int, alpha: float = 0.5):
    """Top-8 distinct experts per token drawn from a Zipf(`alpha`) popularity over experts."""
    p = 1.0 / np.arange(1, n_experts + 1, dtype=np.float64) ** alpha
    p /= p.sum()
    ids = np.stack([rng.choice(n_experts, size=K_TOP, replace=False, p=p) for _ in range(n_tok)]).astype(np.int32)
    ids = rng.permutation(n_experts).astype(np.int32)[ids]  # decouple popularity from expert index
    raw = rng.uniform(0.05, 1.0, (n_tok, K_TOP))
    rw = (raw / raw.sum(axis=1, keepdims=True) * K_TOP).astype(np.float32)
    return ids, rw


def make_case(rng: np.random.Generator, dims: dict[str, int], n_tok: int, routing: str):
    ids, rw = zipf_routing(rng, n_tok, dims["n_experts"])
    x = rng.normal(0.0, 0.4, (n_tok, dims["k_dim"])).astype(np.float32)
    masked: list[int] = []
    if routing == "masked_tail":  # verify slots 62:64 style padding
        masked = [n_tok - 2, n_tok - 1]
    elif routing == "masked_blocks":  # whole 8-row output blocks 1 and 2, plus one more token
        masked = list(range(8, min(24, n_tok))) + ([n_tok - 7] if n_tok > 30 else [])
    elif routing == "all_masked":
        masked = list(range(n_tok))
    for t in masked:
        ids[t], rw[t], x[t] = -1, 0.0, 0.0
    return (
        jnp.asarray(x, dtype=jnp.bfloat16),
        jnp.asarray(ids),
        jnp.asarray(rw),
        sorted(set(masked)),
    )


# ---------------------------------------------------------------------------------------------
# Stage 0: quantizer parity
# ---------------------------------------------------------------------------------------------
def quantizer_parity(interpret_ctx, configs) -> dict[str, Any]:
    results = []
    for g_blk, k_dim, q_bn in configs:
        rng = np.random.default_rng(100 + g_blk)
        x = rng.normal(0.0, 0.4, (g_blk, k_dim)).astype(np.float32)
        x[3] = 0.0
        x[g_blk - 5 :] = 0.0
        x[7, 11] *= 40.0
        for r in range(g_blk):
            if r == 3 or r >= g_blk - 5:
                continue
            am = float(jnp.asarray(np.abs(x[r]).max(), dtype=jnp.bfloat16))
            for j, frac in enumerate((0.5, 0.25, 0.75, 0.125)):
                x[r, (13 * j + r) % k_dim] = am * frac * (1 if (r + j) % 2 == 0 else -1)
        xb = jnp.asarray(x, dtype=jnp.bfloat16)
        want_i8, want_sc = (np.asarray(a) for a in jax.jit(dynamic_quantize_activations_i8)(xb))

        def _kernel(xr, oi8, osc, _g=g_blk, _k=k_dim, _q=q_bn):
            moe_mod._tp4_quantize_prologue_vmem(xr, oi8, osc, bm=8, g_blk=_g, q_bn=_q, n_q_chunks=_k // _q)

        with interpret_ctx():
            got_i8, got_sc = pl.pallas_call(
                _kernel,
                out_shape=[
                    jax.ShapeDtypeStruct((g_blk, k_dim), jnp.int8),
                    jax.ShapeDtypeStruct((8, 128), jnp.float32),
                ],
            )(xb)
        got_i8, got_sc = np.asarray(got_i8), np.asarray(got_sc)
        code_mismatch = int((got_i8 != want_i8).sum())
        sc_mismatch = int(sum((got_sc[r, :g_blk] != want_sc.astype(np.float32)).sum() for r in range(8)))
        pad_ok = bool(np.all(got_sc[:, g_blk:] == 0.0))
        results.append(
            dict(g_blk=g_blk, code_mismatch=code_mismatch, scale_mismatch=sc_mismatch, pad_lanes_zero=pad_ok)
        )
    ok = all(r["code_mismatch"] == 0 and r["scale_mismatch"] == 0 and r["pad_lanes_zero"] for r in results)
    return dict(ok=ok, cases=results)


# ---------------------------------------------------------------------------------------------
# Stage 1/2: parity and timing
# ---------------------------------------------------------------------------------------------
def build_programs(weights: W4A8TP4ExpertWeights):
    """Return `(old_fn, new_fn)`; each `fn(x, ids, rw, layer_idx)` is jitted."""

    def _mk(flag: bool):
        @jax.jit
        def _f(x, ids, rw, layer_idx, w):
            return w4a8_moe_tp4_dedup_in_vmem_pallas(
                x, ids, rw, w, layer_idx=layer_idx, prologue_quant=flag
            )

        # As in serving, multi-gigabyte weights are device parameters, not HLO constants.
        return lambda x, ids, rw, li: _f(x, ids, rw, li, weights)

    return _mk(False), _mk(True)


def candidate_traced(weights: W4A8TP4ExpertWeights, call_args, flag: bool) -> bool:
    """Whether tracing the public function with `prologue_quant=flag` reaches the candidate kernel."""
    calls = []
    real = moe_mod._w4a8_moe_tp4_dedup_in_vmem_prologue_quant_pallas

    def _spy(*a, **kw):
        calls.append(1)
        return real(*a, **kw)

    moe_mod._w4a8_moe_tp4_dedup_in_vmem_prologue_quant_pallas = _spy
    try:
        jax.eval_shape(
            lambda x, ids, rw, li: w4a8_moe_tp4_dedup_in_vmem_pallas(
                x, ids, rw, weights, layer_idx=li, prologue_quant=flag
            ),
            *call_args,
        )
    finally:
        moe_mod._w4a8_moe_tp4_dedup_in_vmem_prologue_quant_pallas = real
    return bool(calls)


def check_parity(old: np.ndarray, new: np.ndarray, masked: list[int], rtol: float, atol: float) -> dict[str, Any]:
    problems: list[str] = []
    if old.shape != new.shape:
        problems.append(f"shape {old.shape} vs {new.shape}")
        return dict(ok=False, problems=problems)
    if not (np.isfinite(old).all() and np.isfinite(new).all()):
        problems.append("non-finite output")
    diff = np.abs(new - old)
    bad = diff > (atol + rtol * np.abs(old))
    if bad.any():
        r, c = np.argwhere(bad)[0]
        problems.append(f"{int(bad.sum())} elements outside rtol={rtol} atol={atol}; first at {(int(r), int(c))}")
    if masked:
        if np.any(new[masked] != 0.0):
            problems.append("candidate output is non-zero on a row with no valid route")
        if np.any(old[masked] != 0.0):
            problems.append("default output is non-zero on a row with no valid route")
    scale = float(np.abs(old).max()) or 1.0
    return dict(
        ok=not problems,
        problems=problems,
        max_abs_diff=float(diff.max()),
        mean_abs_diff=float(diff.mean()),
        max_abs_old=scale,
        n_diff_elements=int((diff > 0).sum()),
        n_elements=int(diff.size),
    )


def time_pair(old_fn, new_fn, args, *, warmup: int, rounds: int, batch: int) -> dict[str, Any]:
    for fn in (old_fn, new_fn):
        for _ in range(warmup):
            jax.block_until_ready(fn(*args))

    per_call = {"old": [], "new": []}
    batched = {"old": [], "new": []}
    for r in range(rounds):
        order = (("old", old_fn), ("new", new_fn)) if r % 2 == 0 else (("new", new_fn), ("old", old_fn))
        for name, fn in order:
            t0 = time.perf_counter()
            jax.block_until_ready(fn(*args))
            per_call[name].append((time.perf_counter() - t0) * 1e3)
            t0 = time.perf_counter()
            outs = [fn(*args) for _ in range(batch)]
            jax.block_until_ready(outs)
            batched[name].append((time.perf_counter() - t0) * 1e3 / batch)
            # Pull a value to the host so the batch cannot be skipped as unused work.
            _ = float(jnp.sum(outs[-1].astype(jnp.float32)))

    def _stats(v: list[float]) -> dict[str, float]:
        return dict(median_ms=statistics.median(v), min_ms=min(v), p90_ms=float(np.percentile(v, 90)))

    out = {}
    for label, d in (("per_call_synced", per_call), ("batched", batched)):
        o, n = _stats(d["old"]), _stats(d["new"])
        out[label] = dict(old=o, new=n, median_speedup=o["median_ms"] / n["median_ms"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, nargs="+", default=[64, 96, 128, 129])
    ap.add_argument("--routing", nargs="+", default=list(ROUTING_CASES), choices=ROUTING_CASES)
    ap.add_argument("--rtol", type=float, default=1e-2)
    ap.add_argument("--atol", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=50, help="alternating timing rounds per case")
    ap.add_argument("--batch", type=int, default=20, help="calls queued back to back per batched sample")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=None, help="write the full result as JSON")
    ap.add_argument("--smoke-cpu", action="store_true", help="tiny dims under Pallas interpret mode (harness check only)")
    args = ap.parse_args()

    backend = jax.default_backend()
    if args.smoke_cpu:
        dims = SMOKE_DIMS
        q_configs = ((64, 768, 768), (96, 768, 384))
        interpret_ctx = lambda: pltpu.force_tpu_interpret_mode(  # noqa: E731
            pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
        )
        args.warmup, args.rounds, args.batch = 1, 2, 2
        if args.tokens == [64, 96, 128, 129]:
            args.tokens = [24, 40]
    else:
        if backend != "tpu":
            print(f"refusing to run: backend is {backend!r}, not a TPU (use --smoke-cpu for a harness check)", file=sys.stderr)
            return 2
        dims = REAL_DIMS
        q_configs = ((64, 4608, 768), (96, 4608, 768), (128, 4608, 768))
        interpret_ctx = contextlib.nullcontext

    if args.smoke_cpu:
        print("SMOKE MODE: interpret-mode CPU run; parity logic is exercised, the timings below mean nothing.")

    report: dict[str, Any] = dict(
        backend=backend,
        device=str(jax.devices()[0]),
        jax=jax.__version__,
        dims=dims,
        smoke=args.smoke_cpu,
        rtol=args.rtol,
        atol=args.atol,
    )

    q = quantizer_parity(interpret_ctx, q_configs)
    report["quantizer_parity"] = q
    print("stage 0 quantizer parity:", "OK" if q["ok"] else "MISMATCH", json.dumps(q["cases"]))
    if not q["ok"]:
        return _finish(report, args, 1)

    weights = make_weights(dims, args.seed)
    old_fn, new_fn = build_programs(weights)
    rng = np.random.default_rng(args.seed)
    report["cases"] = []
    failed = False
    for n_tok in args.tokens:
        for routing in args.routing:
            if routing == "masked_blocks" and n_tok < 24:
                continue
            x, ids, rw, masked = make_case(rng, dims, n_tok, routing)
            call_args = (x, ids, rw, jnp.int32(1))
            case = dict(n_tok=n_tok, routing=routing)

            expect_candidate = n_tok <= moe_mod._DEDUP_PROLOGUE_QUANT_MAX_TOKENS
            case["candidate_reached_by_default"] = candidate_traced(weights, call_args, False)
            case["candidate_reached_by_opt_in"] = candidate_traced(weights, call_args, True)
            dispatch_ok = (not case["candidate_reached_by_default"]) and (
                case["candidate_reached_by_opt_in"] == expect_candidate
            )
            case["dispatch_ok"] = dispatch_ok
            with interpret_ctx():
                out_old = np.asarray(old_fn(*call_args), dtype=np.float32)
                out_new = np.asarray(new_fn(*call_args), dtype=np.float32)
            par = check_parity(out_old, out_new, masked, args.rtol, args.atol)
            if not expect_candidate and not np.array_equal(out_old, out_new):
                par["ok"] = False
                par.setdefault("problems", []).append("boundary T>128 must run the same kernel but outputs differ")
            case["parity"] = par
            case["ok"] = bool(dispatch_ok and par["ok"])
            print(
                f"T={n_tok:>3} {routing:<13} dispatch={'ok' if dispatch_ok else 'WRONG'} "
                f"parity={'ok' if par['ok'] else 'REJECT'} "
                f"max|d|={par.get('max_abs_diff', float('nan')):.3e} "
                f"({par.get('n_diff_elements', 0)}/{par.get('n_elements', 0)} differ)"
                + ("" if par["ok"] else f" {par['problems']}")
            )
            if case["ok"] and routing != "all_masked":
                with interpret_ctx():
                    case["timing"] = time_pair(
                        old_fn, new_fn, call_args, warmup=args.warmup, rounds=args.rounds, batch=args.batch
                    )
                t = case["timing"]
                print(
                    f"        per-call synced median {t['per_call_synced']['old']['median_ms']:.4f} -> "
                    f"{t['per_call_synced']['new']['median_ms']:.4f} ms "
                    f"({t['per_call_synced']['median_speedup']:.3f}x); batched "
                    f"{t['batched']['old']['median_ms']:.4f} -> {t['batched']['new']['median_ms']:.4f} ms "
                    f"({t['batched']['median_speedup']:.3f}x)"
                )
            failed |= not case["ok"]
            report["cases"].append(case)
    return _finish(report, args, 1 if failed else 0)


def _finish(report: dict[str, Any], args, code: int) -> int:
    report["ok"] = code == 0
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))
        print("wrote", args.out)
    print("RESULT:", "PASS" if code == 0 else "FAIL (candidate rejected)")
    return code


if __name__ == "__main__":
    sys.exit(main())
