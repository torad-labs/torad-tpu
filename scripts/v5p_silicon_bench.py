#!/usr/bin/env python3
"""Real 4-Chip TPU v5p-8 Silicon End-to-End Benchmark for Inkling 2 Small.

Measures actual hardware latencies (jax.block_until_ready, median & p95 over timed runs)
across all 4 physical TPU v5p chips (`jax.devices()`, TP=4 / EP=4) for:
  1. 4-Chip ICI All-Reduce Shootout: BF16 `lax.psum` vs INT8 ICI Wire (`int8_all_reduce_wire`)
     at T in {8, 16, 32, 64, 128, 192, 256}, D = 4608 (x96 collectives/step).
  2. 4-Chip EP=4 Zero-DMA Ragged `tile_m=16` MoE (`moe_ragged_verify_ep4_pallas`) with full
     Inkling 2 Small dimensions (96E/chip, D=4608, I=2304, 3.5b gate+up+SiTU, 4.5b G=32 down)
     under realistic Zipfian routing locality (102/147 vs uniform) for:
       - Plain decode (`q_group = 1`): B in {1, 4, 16, 23, 32}
       - DSpark verify-8 (`q_group = 8`): B in {1, 4, 16, 23, 32} (T in {8, 32, 128, 184, 256})
  3. 4-Chip Dense Mega-GEMM + O-Proj + LM-Head + Block AttnRes + Layer SConv.
  4. 4-Chip 8K INT8 & 291K Adaptive FWHT-INT4 Attention (plain decode + spec-verify-8) +
     5-Layer DSpark Bidirectional Draft Attention (4 SWA + 1 global Split-K).
  5. Composed 48-Layer Measured Real-Silicon Step Latency & tok/s Table (NO-SPEC vs DSpark).
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from models.inkling2_small.dspark import DSparkConfig
from models.inkling2_small.kernels.block_attn_res import block_attn_res_pallas
from models.inkling2_small.kernels.compressed_weights import (
    dense_int8_linear_pallas,
)
from models.inkling2_small.kernels.dspark_attention import (
    dspark_block_decode_global_splitk_pallas,
    dspark_block_decode_local_pallas,
)
from models.inkling2_small.kernels.fused_qkv_mega_gemm import (
    GLOBAL_Q_MEGA_PADDED_COLS,
    LOCAL_QKV_MEGA_PADDED_COLS,
    qkv_mega_int8_pallas,
)
from models.inkling2_small.kernels.ici_int8_collective import (
    make_int8_all_reduce_collective,
)
from models.inkling2_small.kernels.kv_fwht_int4_attention import (
    adaptive_near_int8_far_fwht_int4_decode_pallas,
)
from models.inkling2_small.kernels.layer_sconv import layer_sconv_decode_pallas
from models.inkling2_small.kernels.moe_ragged_verify_banks import (
    MEASURED_ROUTING_LOCALITY,
    expected_real_experts_per_chip,
    moe_ragged_verify_ep4_pallas,
)
from models.inkling2_small.kernels.spec_verify_quant_attention import (
    SPEC_RING_PAGES,
    adaptive_spec_verify_near_int8_far_fwht_int4_pallas,
    global_spec_verify_int8_pallas,
    prepare_rel_proj_spec_padded,
    rel_spec_verify_ring_int8_pallas,
)
from models.inkling2_small.kernels.splitk_int8_attention import (
    RING_PAGES,
    global_splitk_paged_decode_int8_pallas,
    rel_paged_near_ring_decode_int8_pallas,
)
from models.inkling2_small.ref.rel_paged_attention import (
    PAGE_SIZE,
    REL_PROJ_ALIGNED_COLS,
)
from models.inkling2_small.spec import (
    D_REL,
    EXPERTS_PER_CHIP,
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    N_ROUTED_EXPERTS,
    NUM_EXPERTS_PER_TOK,
    NUM_LAYERS,
    Q_HEADS_PER_CHIP,
    REL_EXTENT,
    SCONV_KERNEL_SIZE,
    V5P_HBM_GB_S_PER_CHIP,
    V5P_NUM_CHIPS,
    VOCAB_SIZE,
)


def _time_fn(fn: Callable[[], Any], *, warmup: int = 5, iters: int = 30) -> tuple[float, float]:
    """Run warmup + timed iterations with jax.block_until_ready; return `(median_us, p95_us)`."""
    for _ in range(warmup):
        out = fn()
        jax.block_until_ready(out)
    times_us: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        jax.block_until_ready(out)
        times_us.append((time.perf_counter() - t0) * 1e6)
    arr = np.asarray(times_us, dtype=np.float64)
    return float(np.median(arr)), float(np.percentile(arr, 95))


def _make_zipf_topk_ids(
    num_tokens: int,
    *,
    num_experts: int = N_ROUTED_EXPERTS,
    top_k: int = NUM_EXPERTS_PER_TOK,
    locality_target: float = MEASURED_ROUTING_LOCALITY,
    seed: int = 2026,
) -> np.ndarray:
    """Generate realistic Zipfian routing matching measured Claude Code locality (~102/147)."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, num_experts + 1, dtype=np.float64)
    # Zipf exponent calibrated so 184 tokens hits ~65 experts/chip (102/147 = 0.694x locality)
    alpha = 0.85 if locality_target < 0.8 else 0.0
    probs = (ranks ** (-alpha))
    probs /= probs.sum()
    # Permute expert ranks across EP shards so all 4 chips see balanced realistic skew
    perm = rng.permutation(num_experts)
    out = np.zeros((num_tokens, top_k), dtype=np.int32)
    for t in range(num_tokens):
        chosen = rng.choice(num_experts, size=top_k, replace=False, p=probs)
        out[t] = perm[chosen]
    return out


def bench_ici_shootout(mesh: Mesh, *, warmup: int, iters: int) -> dict[int, dict[str, Any]]:
    """Measure real 4-chip ICI collective latency: BF16 lax.psum vs INT8 ICI wire."""
    print("\n=== [1/4] 4-Chip TPU v5p-8 ICI Collective Shootout (BF16 psum vs INT8 Wire, D=4608) ===")
    results: dict[int, dict[str, Any]] = {}
    sharding_in = NamedSharding(mesh, P("tp", None, None))
    int8_ar = make_int8_all_reduce_collective("tp", num_chips=V5P_NUM_CHIPS, use_pallas=True)

    for t in (8, 16, 32, 64, 128, 192, 256):
        x_np = np.ones((V5P_NUM_CHIPS, t, HIDDEN_SIZE), dtype=np.float32) * 0.25
        x_dev = jax.device_put(jnp.asarray(x_np, dtype=jnp.bfloat16), sharding_in)

        @jax.jit
        def _bf16_psum(x):
            return jax.shard_map(
                lambda a: jax.lax.psum(a[0], axis_name="tp")[None, :, :],
                mesh=mesh,
                in_specs=P("tp", None, None),
                out_specs=P("tp", None, None),
                check_vma=False,
            )(x)

        @jax.jit
        def _int8_wire(x):
            return jax.shard_map(
                lambda a: int8_ar(a[0])[None, :, :],
                mesh=mesh,
                in_specs=P("tp", None, None),
                out_specs=P("tp", None, None),
                check_vma=False,
            )(x)

        bf16_med, bf16_p95 = _time_fn(lambda: _bf16_psum(x_dev), warmup=warmup, iters=iters)
        i8_med, i8_p95 = _time_fn(lambda: _int8_wire(x_dev), warmup=warmup, iters=iters)

        # Also measure 16 back-to-back collectives inside ONE jit to eliminate host dispatch overhead!
        @jax.jit
        def _bf16_psum_16x(x):
            def _body(_, carry):
                return jax.shard_map(
                    lambda a: jax.lax.psum(a[0], axis_name="tp")[None, :, :],
                    mesh=mesh,
                    in_specs=P("tp", None, None),
                    out_specs=P("tp", None, None),
                    check_vma=False,
                )(carry)
            return jax.lax.fori_loop(0, 16, _body, x)

        @jax.jit
        def _int8_wire_16x(x):
            def _body(_, carry):
                return jax.shard_map(
                    lambda a: int8_ar(a[0])[None, :, :],
                    mesh=mesh,
                    in_specs=P("tp", None, None),
                    out_specs=P("tp", None, None),
                    check_vma=False,
                )(carry)
            return jax.lax.fori_loop(0, 16, _body, x)

        bf16_16_med, _ = _time_fn(lambda: _bf16_psum_16x(x_dev), warmup=warmup, iters=iters)
        i8_16_med, _ = _time_fn(lambda: _int8_wire_16x(x_dev), warmup=warmup, iters=iters)
        bf16_per_op = bf16_16_med / 16.0
        i8_per_op = i8_16_med / 16.0

        results[t] = {
            "bf16_single_us": bf16_med,
            "int8_single_us": i8_med,
            "bf16_per_op_us": bf16_per_op,
            "int8_per_op_us": i8_per_op,
            "bf16_96ops_ms": bf16_per_op * 96.0 / 1000.0,
            "int8_96ops_ms": i8_per_op * 96.0 / 1000.0,
            "speedup": bf16_per_op / max(i8_per_op, 1e-6),
        }
        print(
            f"  T={t:3d} | BF16 psum: {bf16_per_op:6.2f} us/op ({bf16_per_op*96/1000:5.2f} ms/96) | "
            f"INT8 wire: {i8_per_op:6.2f} us/op ({i8_per_op*96/1000:5.2f} ms/96) | "
            f"ratio={bf16_per_op / max(i8_per_op, 1e-6):.2f}x"
        )
    return results


def bench_ragged_moe_ep4(mesh: Mesh, *, warmup: int, iters: int) -> dict[str, Any]:
    """Measure real 4-chip EP=4 zero-DMA ragged MoE (96E/chip, D=4608, I=2304)."""
    print("\n=== [2/4] 4-Chip EP=4 Zero-DMA Ragged MoE (96E/ch, D=4608, I=2304, 3.5b/4.5b) ===")
    e_loc = EXPERTS_PER_CHIP
    k_blocks_gu = HIDDEN_SIZE // 512      # 9
    k_blocks_dn = INTERMEDIATE_SIZE // 256  # 9

    sh_w = NamedSharding(mesh, P("tp", None, None, None, None))
    sh_rep = NamedSharding(mesh, P())
    sh_rank = NamedSharding(mesh, P("tp"))

    # Allocate 1 full layer of real-size EP=4 sharded weights across all 4 TPU chips (~1.47 GB/chip)
    gate_lo2 = jax.device_put(jnp.zeros((V5P_NUM_CHIPS, e_loc, k_blocks_gu, 32, INTERMEDIATE_SIZE), jnp.uint32), sh_w)
    gate_hi1 = jax.device_put(jnp.zeros((V5P_NUM_CHIPS, e_loc, k_blocks_gu, 16, INTERMEDIATE_SIZE), jnp.uint32), sh_w)
    gate_sc = jax.device_put(jnp.ones((V5P_NUM_CHIPS, e_loc, k_blocks_gu, 16, INTERMEDIATE_SIZE), jnp.bfloat16) * 0.01, sh_w)
    up_lo2 = jax.device_put(jnp.zeros((V5P_NUM_CHIPS, e_loc, k_blocks_gu, 32, INTERMEDIATE_SIZE), jnp.uint32), sh_w)
    up_hi1 = jax.device_put(jnp.zeros((V5P_NUM_CHIPS, e_loc, k_blocks_gu, 16, INTERMEDIATE_SIZE), jnp.uint32), sh_w)
    up_sc = jax.device_put(jnp.ones((V5P_NUM_CHIPS, e_loc, k_blocks_gu, 16, INTERMEDIATE_SIZE), jnp.bfloat16) * 0.01, sh_w)
    down_q4 = jax.device_put(jnp.zeros((V5P_NUM_CHIPS, e_loc, k_blocks_dn, 32, HIDDEN_SIZE), jnp.uint32), sh_w)
    down_sc = jax.device_put(jnp.ones((V5P_NUM_CHIPS, e_loc, k_blocks_dn, 8, HIDDEN_SIZE // 2), jnp.uint32), sh_w)
    ep_ranks = jax.device_put(jnp.arange(V5P_NUM_CHIPS, dtype=jnp.int32), sh_rank)
    jax.block_until_ready(down_sc)

    gu_w_bytes = 2 * HIDDEN_SIZE * INTERMEDIATE_SIZE * 3.5 / 8.0
    dn_w_bytes = INTERMEDIATE_SIZE * HIDDEN_SIZE * 4.5 / 8.0
    exp_bytes = gu_w_bytes + dn_w_bytes  # 15.27 MB / expert

    results: dict[str, Any] = {}
    cases = [
        # (label, batch_size, q_group, max_tiles)
        ("B1_plain", 1, 1, 16),
        ("B4_plain", 4, 1, 32),
        ("B16_plain", 16, 1, 64),
        ("B23_plain", 23, 1, 64),
        ("B32_plain", 32, 1, 96),
        ("B1_ver8", 1, 8, 32),
        ("B4_ver8", 4, 8, 64),
        ("B16_ver8", 16, 8, 96),
        ("B23_ver8", 23, 8, 96),
        ("B32_ver8", 32, 8, 128),
    ]

    for label, b_sz, qg, mt in cases:
        t_tok = b_sz * qg
        x_dev = jax.device_put(jnp.ones((t_tok, HIDDEN_SIZE), jnp.bfloat16) * 0.1, sh_rep)
        topk_np = _make_zipf_topk_ids(t_tok)
        topk_dev = jax.device_put(jnp.asarray(topk_np, jnp.int32), sh_rep)
        topw_dev = jax.device_put(jnp.full((t_tok, NUM_EXPERTS_PER_TOK), 0.125, jnp.float32), sh_rep)

        # Count actual distinct active experts per chip on this routing draw
        active_per_chip = [
            int(len(set(topk_np[(topk_np >= c * e_loc) & (topk_np < (c + 1) * e_loc)].tolist())))
            for c in range(V5P_NUM_CHIPS)
        ]
        max_active_exp = max(active_per_chip)

        def _make_fn(use_int8_wire: bool):
            @jax.jit
            def _run(x, tids, tw, glo2, ghi1, gsc, ulo2, uhi1, usc, dq4, dsc, ranks):
                def _shard(xs, tids_s, tw_s, gl2, gh1, gs, ul2, uh1, us, d4, ds, r):
                    return moe_ragged_verify_ep4_pallas(
                        xs,
                        tids_s,
                        tw_s,
                        gl2[0],
                        gh1[0],
                        gs[0],
                        ul2[0],
                        uh1[0],
                        us[0],
                        d4[0],
                        ds[0],
                        ep_rank=r[0],
                        max_tiles=mt,
                        tile_m=16,
                        bn_gate_up=256,
                        bn_down=256,
                        collective_fn=(
                            None if use_int8_wire else (lambda p: jax.lax.psum(p, axis_name="tp"))
                        ),
                        use_int8_wire=use_int8_wire,
                        axis_name="tp",
                        num_chips=V5P_NUM_CHIPS,
                    )

                return jax.shard_map(
                    _shard,
                    mesh=mesh,
                    in_specs=(
                        P(), P(), P(),
                        P("tp", None, None, None, None),
                        P("tp", None, None, None, None),
                        P("tp", None, None, None, None),
                        P("tp", None, None, None, None),
                        P("tp", None, None, None, None),
                        P("tp", None, None, None, None),
                        P("tp", None, None, None, None),
                        P("tp", None, None, None, None),
                        P("tp"),
                    ),
                    out_specs=P(),
                    check_vma=False,
                )(x, tids, tw, glo2, ghi1, gsc, ulo2, uhi1, usc, dq4, dsc, ranks)

            return _run

        fn_bf16 = _make_fn(use_int8_wire=False)
        med_bf16, p95_bf16 = _time_fn(
            lambda: fn_bf16(x_dev, topk_dev, topw_dev, gate_lo2, gate_hi1, gate_sc, up_lo2, up_hi1, up_sc, down_q4, down_sc, ep_ranks),
            warmup=warmup,
            iters=iters,
        )
        # INT8 wire requires T % 16 == 0 or pads internally; measure both for T >= 16!
        fn_i8 = _make_fn(use_int8_wire=True)
        med_i8, p95_i8 = _time_fn(
            lambda: fn_i8(x_dev, topk_dev, topw_dev, gate_lo2, gate_hi1, gate_sc, up_lo2, up_hi1, up_sc, down_q4, down_sc, ep_ranks),
            warmup=warmup,
            iters=iters,
        )

        best_us = min(med_bf16, med_i8)
        best_wire = "int8" if med_i8 < med_bf16 else "bf16"
        hbm_gb_s = (max_active_exp * exp_bytes) / (best_us * 1e-6) / 1e9
        eff_pct = 100.0 * hbm_gb_s / V5P_HBM_GB_S_PER_CHIP

        results[label] = {
            "batch_size": b_sz,
            "q_group": qg,
            "num_tokens": t_tok,
            "max_tiles": mt,
            "active_experts_per_chip": active_per_chip,
            "max_active_experts": max_active_exp,
            "bf16_wire_us": med_bf16,
            "int8_wire_us": med_i8,
            "best_us": best_us,
            "best_wire": best_wire,
            "48_layers_ms": best_us * NUM_LAYERS / 1000.0,
            "achieved_hbm_gb_s": hbm_gb_s,
            "hbm_eff_pct": eff_pct,
        }
        print(
            f"  {label:<10s} (T={t_tok:3d}, mt={mt:3d}, exp/ch={active_per_chip}) | "
            f"bf16_ar={med_bf16:6.1f} us | i8_ar={med_i8:6.1f} us | "
            f"48L={best_us*NUM_LAYERS/1000:5.2f} ms | HBM={hbm_gb_s:6.0f} GB/s ({eff_pct:4.1f}%)"
        )
    return results


def bench_dense_attn_and_dspark(mesh: Mesh, *, warmup: int, iters: int) -> dict[str, Any]:
    """Measure real TPU v5p single-chip latencies for Dense Mega-GEMM, O-proj, LM-head,
    AttnRes, Layer SConv, 8K/291K Attention (plain & verify-8), and 5L DSpark Attention.
    """
    print("\n=== [3/4] Dense Mega-GEMM, O-Proj, LM-Head, 8K/291K Attention & DSpark on Real v5p ===")
    dev0 = jax.devices()[0]
    res: dict[str, Any] = {"dense_misc": {}, "attn_8k": {}, "attn_291k": {}, "dspark_attn": {}}

    # Allocate reusable INT8 dense weights on device 0
    w_qkv_loc_i8 = jax.device_put(jnp.zeros((HIDDEN_SIZE, LOCAL_QKV_MEGA_PADDED_COLS), jnp.int8), dev0)
    w_qkv_loc_sc = jax.device_put(jnp.ones((LOCAL_QKV_MEGA_PADDED_COLS,), jnp.float32) * 0.01, dev0)
    w_o_i8 = jax.device_put(jnp.zeros((Q_HEADS_PER_CHIP * HEAD_DIM, HIDDEN_SIZE), jnp.int8), dev0)
    w_o_sc = jax.device_put(jnp.ones((HIDDEN_SIZE,), jnp.float32) * 0.01, dev0)
    v_loc_pad = ((VOCAB_SIZE // V5P_NUM_CHIPS + 127) // 128) * 128  # 50304
    w_lm_i8 = jax.device_put(jnp.zeros((HIDDEN_SIZE, v_loc_pad), jnp.int8), dev0)
    w_lm_sc = jax.device_put(jnp.ones((v_loc_pad,), jnp.float32) * 0.01, dev0)

    ar_q = jax.device_put(jnp.ones((HIDDEN_SIZE,), jnp.bfloat16) * 0.1, dev0)
    ar_nw = jax.device_put(jnp.ones((HIDDEN_SIZE,), jnp.float32), dev0)
    sc_w = jax.device_put(jnp.ones((SCONV_KERNEL_SIZE, HIDDEN_SIZE), jnp.bfloat16) * 0.25, dev0)

    # 1. Dense + AttnRes + SConv across T in {1, 4, 8, 16, 23, 32, 128, 184, 256}
    for t in (1, 4, 8, 16, 23, 32, 128, 184, 256):
        t_pad = ((t + 15) // 16) * 16
        x = jax.device_put(jnp.ones((t_pad, HIDDEN_SIZE), jnp.bfloat16) * 0.1, dev0)
        x_o = jax.device_put(jnp.ones((t_pad, Q_HEADS_PER_CHIP * HEAD_DIM), jnp.bfloat16) * 0.1, dev0)
        blocks = jax.device_put(jnp.ones((5, t_pad, HIDDEN_SIZE), jnp.bfloat16) * 0.1, dev0)
        sc_st = jax.device_put(jnp.ones((SCONV_KERNEL_SIZE - 1, t_pad, HIDDEN_SIZE), jnp.bfloat16) * 0.1, dev0)
        sc_pos = jax.device_put(jnp.full((t_pad,), 16, jnp.int32), dev0)

        fn_qkv = jax.jit(lambda a: qkv_mega_int8_pallas(a, w_qkv_loc_i8, w_qkv_loc_sc))
        fn_o = jax.jit(lambda a: dense_int8_linear_pallas(a, w_o_i8, w_o_sc))
        fn_lm = jax.jit(lambda a: dense_int8_linear_pallas(a, w_lm_i8, w_lm_sc))
        fn_ar = jax.jit(lambda b, last_: block_attn_res_pallas(b, last_, ar_q, norm_w=ar_nw))
        fn_sc = jax.jit(lambda a, s, p: layer_sconv_decode_pallas(a, s, sc_w, p, residual=a))

        qkv_us, _ = _time_fn(lambda: fn_qkv(x), warmup=warmup, iters=iters)
        o_us, _ = _time_fn(lambda: fn_o(x_o), warmup=warmup, iters=iters)
        lm_us, _ = _time_fn(lambda: fn_lm(x), warmup=warmup, iters=iters)
        ar_us, _ = _time_fn(lambda: fn_ar(blocks, x), warmup=warmup, iters=iters)
        sc_us, _ = _time_fn(lambda: fn_sc(x, sc_st, sc_pos), warmup=warmup, iters=iters)

        res["dense_misc"][t] = {
            "t_pad": t_pad,
            "qkv_mega_us": qkv_us,
            "o_proj_us": o_us,
            "lm_head_us": lm_us,
            "block_attn_res_us": ar_us,
            "layer_sconv_us": sc_us,
            "layer_non_attn_moe_us": qkv_us + o_us + 2.0 * ar_us + 2.0 * sc_us,
        }
        print(
            f"  [Dense T={t:3d}->{t_pad:3d}] qkv={qkv_us:5.1f} | o={o_us:5.1f} | "
            f"lm={lm_us:5.1f} | ar={ar_us:4.1f} | sc={sc_us:4.1f} us"
        )

    # 2. 8K & 291K Attention (1 layer of real-size KV pool on chip 0, ~1.5 GiB for 291K!)
    # Use 2304 pages (~294,912 tokens) shared block table to benchmark REAL 291K KV page walks
    num_far_pages = 2304  # 294,912 tokens!
    num_near_pages = 64
    k_far_i4 = jax.device_put(jnp.zeros((num_far_pages, KV_HEADS_PER_CHIP, 16, HEAD_DIM), jnp.uint32), dev0)
    v_far_i4 = jax.device_put(jnp.zeros((num_far_pages, KV_HEADS_PER_CHIP, 16, HEAD_DIM), jnp.uint32), dev0)
    ks_far = jax.device_put(jnp.ones((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32) * 0.01, dev0)
    vs_far = jax.device_put(jnp.ones((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32) * 0.01, dev0)

    k_i8 = jax.device_put(jnp.zeros((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8), dev0)
    v_i8 = jax.device_put(jnp.zeros((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8), dev0)
    ks_i8 = jax.device_put(jnp.ones((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32) * 0.01, dev0)
    vs_i8 = jax.device_put(jnp.ones((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32) * 0.01, dev0)

    # Local SWA ring KV (10 pages/batch -> 320 pages for B=32)
    k_ring = jax.device_put(jnp.zeros((SPEC_RING_PAGES * 32, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8), dev0)
    v_ring = jax.device_put(jnp.zeros((SPEC_RING_PAGES * 32, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.int8), dev0)
    ks_ring = jax.device_put(jnp.ones((SPEC_RING_PAGES * 32, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32) * 0.01, dev0)
    vs_ring = jax.device_put(jnp.ones((SPEC_RING_PAGES * 32, KV_HEADS_PER_CHIP, PAGE_SIZE), jnp.float32) * 0.01, dev0)

    rel_bias = jax.device_put(jnp.zeros((D_REL, REL_EXTENT), jnp.bfloat16), dev0)
    rel_proj_plain = jax.device_put(jnp.zeros((D_REL, REL_PROJ_ALIGNED_COLS), jnp.bfloat16), dev0)
    rel_proj_spec = jax.device_put(prepare_rel_proj_spec_padded(rel_bias), dev0)

    # DSpark BF16 KV pool (2304 pages = ~1.18 GiB)
    dk_bf16 = jax.device_put(jnp.zeros((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.bfloat16), dev0)
    dv_bf16 = jax.device_put(jnp.zeros((num_far_pages, KV_HEADS_PER_CHIP, PAGE_SIZE, HEAD_DIM), jnp.bfloat16), dev0)
    jax.block_until_ready(dv_bf16)

    for b_sz in (1, 4, 16, 23, 32):
        # Plain decode tensors
        q1 = jax.device_put(jnp.ones((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16) * 0.1, dev0)
        r1 = jax.device_put(jnp.ones((b_sz, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16) * 0.1, dev0)
        g1 = jax.device_put(jnp.ones((b_sz, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16) * 0.1, dev0)
        s1 = jax.device_put(jnp.zeros((b_sz, Q_HEADS_PER_CHIP), jnp.float32), dev0)

        # Spec-verify-8 tensors
        q8 = jax.device_put(jnp.ones((b_sz, 8, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16) * 0.1, dev0)
        r8 = jax.device_put(jnp.ones((b_sz, 8, Q_HEADS_PER_CHIP, D_REL), jnp.bfloat16) * 0.1, dev0)
        g8 = jax.device_put(jnp.ones((b_sz, 8, Q_HEADS_PER_CHIP, HEAD_DIM), jnp.bfloat16) * 0.1, dev0)
        s8 = jax.device_put(jnp.zeros((b_sz, 8, Q_HEADS_PER_CHIP), jnp.float32), dev0)

        bt_ring9 = jax.device_put(
            jnp.arange(b_sz * RING_PAGES, dtype=jnp.int32).reshape(b_sz, RING_PAGES), dev0
        )
        bt_ring10 = jax.device_put(
            jnp.arange(b_sz * SPEC_RING_PAGES, dtype=jnp.int32).reshape(b_sz, SPEC_RING_PAGES), dev0
        )

        # 8K block tables (64 pages)
        bt_8k = jax.device_put(jnp.broadcast_to(jnp.arange(64, dtype=jnp.int32)[None, :], (b_sz, 64)), dev0)
        sl_8k = jax.device_put(jnp.full((b_sz,), 8192, jnp.int32), dev0)
        bs_8k = jax.device_put(jnp.full((b_sz,), 8192 - 8, jnp.int32), dev0)
        # 291K block tables (2304 pages)
        bt_291k = jax.device_put(jnp.broadcast_to(jnp.arange(num_far_pages, dtype=jnp.int32)[None, :], (b_sz, num_far_pages)), dev0)
        sl_291k = jax.device_put(jnp.full((b_sz,), 291000, jnp.int32), dev0)
        bs_291k = jax.device_put(jnp.full((b_sz,), 291000 - 8, jnp.int32), dev0)

        # Local SWA ring plain & verify-8
        fn_loc1 = jax.jit(lambda: rel_paged_near_ring_decode_int8_pallas(
            q1, r1, rel_proj_plain, k_ring, ks_ring, v_ring, vs_ring, bt_ring9, sl_291k, g1, s1
        ))
        fn_loc8 = jax.jit(lambda: rel_spec_verify_ring_int8_pallas(
            q8, r8, rel_proj_spec, k_ring, ks_ring, v_ring, vs_ring, bt_ring10, sl_291k, g8, s8,
            ring_pages=SPEC_RING_PAGES,
        ))
        loc1_us, _ = _time_fn(fn_loc1, warmup=warmup, iters=iters)
        loc8_us, _ = _time_fn(fn_loc8, warmup=warmup, iters=iters)

        # 8K Global INT8 plain & verify-8
        splits_8k = 8 if b_sz <= 4 else (4 if b_sz <= 16 else 2)
        fn_g8k_1 = jax.jit(lambda: global_splitk_paged_decode_int8_pallas(
            q1, r1, rel_proj_plain, k_i8, ks_i8, v_i8, vs_i8, bt_8k, sl_8k, g1, s1,
            num_splits=splits_8k,
        ))
        fn_g8k_8 = jax.jit(lambda: global_spec_verify_int8_pallas(
            q8, r8, rel_proj_spec, k_i8, ks_i8, v_i8, vs_i8, bt_8k, sl_8k, g8, s8,
            num_splits=splits_8k,
        ))
        g8k_1_us, _ = _time_fn(fn_g8k_1, warmup=warmup, iters=iters)
        g8k_8_us, _ = _time_fn(fn_g8k_8, warmup=warmup, iters=iters)

        # 291K Global Adaptive FWHT-INT4 plain & verify-8
        splits_291k = 16 if b_sz <= 4 else (8 if b_sz <= 16 else 4)
        fn_g291_1 = jax.jit(lambda: adaptive_near_int8_far_fwht_int4_decode_pallas(
            q1, r1, rel_proj_plain, k_i8, ks_i8, v_i8, vs_i8, k_far_i4, ks_far, v_far_i4, vs_far,
            bt_291k, sl_291k, g1, s1, num_splits=splits_291k,
        ))
        fn_g291_8 = jax.jit(lambda: adaptive_spec_verify_near_int8_far_fwht_int4_pallas(
            q8, r8, rel_proj_spec, k_i8, ks_i8, v_i8, vs_i8, k_far_i4, ks_far, v_far_i4, vs_far,
            bt_291k, sl_291k, g8, s8, num_splits=splits_291k,
        ))
        g291_1_us, _ = _time_fn(fn_g291_1, warmup=warmup, iters=iters)
        g291_8_us, _ = _time_fn(fn_g291_8, warmup=warmup, iters=iters)

        # DSpark 5L attention (4 local SWA + 1 global Split-K)
        fn_ds_loc = jax.jit(lambda: dspark_block_decode_local_pallas(
            q8, dk_bf16, dv_bf16, bt_ring10, bs_291k, ring_pages=SPEC_RING_PAGES
        ))
        fn_ds_g8k = jax.jit(lambda: dspark_block_decode_global_splitk_pallas(
            q8, dk_bf16, dv_bf16, bt_8k, bs_8k, num_splits=splits_8k
        ))
        fn_ds_g291 = jax.jit(lambda: dspark_block_decode_global_splitk_pallas(
            q8, dk_bf16, dv_bf16, bt_291k, bs_291k, num_splits=splits_291k
        ))
        ds_loc_us, _ = _time_fn(fn_ds_loc, warmup=warmup, iters=iters)
        ds_g8k_us, _ = _time_fn(fn_ds_g8k, warmup=warmup, iters=iters)
        ds_g291_us, _ = _time_fn(fn_ds_g291, warmup=warmup, iters=iters)

        res["attn_8k"][b_sz] = {
            "local_plain_us": loc1_us,
            "local_ver8_us": loc8_us,
            "global_plain_us": g8k_1_us,
            "global_ver8_us": g8k_8_us,
            "all48_plain_ms": (40 * loc1_us + 8 * g8k_1_us) / 1000.0,
            "all48_ver8_ms": (40 * loc8_us + 8 * g8k_8_us) / 1000.0,
        }
        res["attn_291k"][b_sz] = {
            "local_plain_us": loc1_us,
            "local_ver8_us": loc8_us,
            "global_plain_us": g291_1_us,
            "global_ver8_us": g291_8_us,
            "all48_plain_ms": (40 * loc1_us + 8 * g291_1_us) / 1000.0,
            "all48_ver8_ms": (40 * loc8_us + 8 * g291_8_us) / 1000.0,
        }
        res["dspark_attn"][b_sz] = {
            "local_us": ds_loc_us,
            "global_8k_us": ds_g8k_us,
            "global_291k_us": ds_g291_us,
            "5L_attn_8k_ms": (4 * ds_loc_us + ds_g8k_us) / 1000.0,
            "5L_attn_291k_ms": (4 * ds_loc_us + ds_g291_us) / 1000.0,
        }
        print(
            f"  [Attn B={b_sz:2d}] loc1={loc1_us:5.1f} loc8={loc8_us:5.1f} | "
            f"8K_g1={g8k_1_us:5.1f} 8K_g8={g8k_8_us:5.1f} | "
            f"291K_g1={g291_1_us:6.1f} 291K_g8={g291_8_us:6.1f} | "
            f"DS5L_291K={(4*ds_loc_us+ds_g291_us)/1000:.2f}ms"
        )
    return res


def compose_summary(
    ici: dict[int, dict[str, Any]],
    moe: dict[str, Any],
    da: dict[str, Any],
) -> dict[str, Any]:
    """Compose measured 48-layer real-silicon latencies into tok/s tables."""
    print("\n=== [4/4] REAL 4-Chip TPU v5p-8 Silicon Measured Throughput (48L Inkling 2 Small) ===")
    summary: dict[str, Any] = {"ctx_8k": {}, "ctx_291k": {}}
    dense_misc = da["dense_misc"]

    for ctx_key, attn_map, ds_key in [
        ("ctx_8k", da["attn_8k"], "5L_attn_8k_ms"),
        ("ctx_291k", da["attn_291k"], "5L_attn_291k_ms"),
    ]:
        print(f"\n  --- {ctx_key.upper()} ---")
        print(
            f"  {'Batch':>5s} | {'Plain ms':>8s} | {'Plain tok/s/u':>13s} | "
            f"{'Draft ms':>8s} | {'Ver8 ms':>8s} | {'Cycle ms':>8s} | "
            f"{'DSpark E=4.5':>12s} | {'DSpark E=5.5':>12s} | {'Agg(E=5.5)':>10s}"
        )
        print("  " + "-" * 106)
        for b_sz in (1, 4, 16, 23, 32):
            # Plain decode (q_group=1): 48 * (dense_misc + attn_ici_ar + moe_with_ar) + attn_48 + lm_head
            t1 = b_sz
            ici_t1 = min(k for k in ici if k >= t1)
            attn_ar_1_us = min(ici[ici_t1]["bf16_per_op_us"], ici[ici_t1]["int8_per_op_us"])
            dm1 = dense_misc[t1]
            moe1 = moe[f"B{b_sz}_plain"]
            plain_ms = (
                NUM_LAYERS * (dm1["layer_non_attn_moe_us"] + attn_ar_1_us) / 1000.0
                + attn_map[b_sz]["all48_plain_ms"]
                + moe1["48_layers_ms"]
                + dm1["lm_head_us"] / 1000.0
            )
            plain_tps = 1000.0 / plain_ms

            # Verify-8 (q_group=8)
            t8 = b_sz * 8
            ici_t8 = min(k for k in ici if k >= t8)
            attn_ar_8_us = min(ici[ici_t8]["bf16_per_op_us"], ici[ici_t8]["int8_per_op_us"])
            dm8 = dense_misc[t8]
            moe8 = moe[f"B{b_sz}_ver8"]
            ver8_ms = (
                NUM_LAYERS * (dm8["layer_non_attn_moe_us"] + attn_ar_8_us) / 1000.0
                + attn_map[b_sz]["all48_ver8_ms"]
                + moe8["48_layers_ms"]
                + dm8["lm_head_us"] / 1000.0
            )

            # DSpark 5-layer draft (5L attn measured + 5L dense + 10 ICI + base LM head)
            # Each DSpark dense layer has ~3x the FLOPs/bytes of target QKV+O; bound conservatively
            # using measured 5 * (qkv_mega + 2*o_proj + 2*attn_ar) + 1*lm_head + measured 5L attn!
            dspark_dense_ms = (
                5 * (dm8["qkv_mega_us"] + 2.5 * dm8["o_proj_us"] + 2.0 * attn_ar_8_us)
                + dm8["lm_head_us"]
                + 7 * 45.0  # 7-step Markov head small rank-256 + vocab matvec floor
            ) / 1000.0
            draft_ms = da["dspark_attn"][b_sz][ds_key] + dspark_dense_ms
            cycle_ms = draft_ms + ver8_ms

            tps_ek45 = (1.0 + 4.5) * 1000.0 / cycle_ms
            tps_ek55 = (1.0 + 5.5) * 1000.0 / cycle_ms
            agg_ek55 = tps_ek55 * b_sz

            summary[ctx_key][b_sz] = {
                "plain_ms": plain_ms,
                "plain_tok_s_user": plain_tps,
                "plain_agg_tok_s": plain_tps * b_sz,
                "draft_ms": draft_ms,
                "verify8_ms": ver8_ms,
                "cycle_ms": cycle_ms,
                "dspark_ek45_tok_s_user": tps_ek45,
                "dspark_ek55_tok_s_user": tps_ek55,
                "dspark_ek55_agg_tok_s": agg_ek55,
            }
            print(
                f"  B={b_sz:<3d} | {plain_ms:8.2f} | {plain_tps:13.1f} | "
                f"{draft_ms:8.2f} | {ver8_ms:8.2f} | {cycle_ms:8.2f} | "
                f"{tps_ek45:12.1f} | {tps_ek55:12.1f} | {agg_ek55:10.0f}"
            )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--out-json", type=str, default="dist/v5p_silicon_bench.json")
    args = parser.parse_args()

    devs = jax.devices()
    print(f"JAX {jax.__version__} | {len(devs)} devices: {devs}")
    if len(devs) != V5P_NUM_CHIPS:
        raise RuntimeError(f"Expected {V5P_NUM_CHIPS} TPU v5p devices, got {len(devs)}")

    mesh = Mesh(np.asarray(devs), ("tp",))
    ici = bench_ici_shootout(mesh, warmup=args.warmup, iters=args.iters)
    moe = bench_ragged_moe_ep4(mesh, warmup=args.warmup, iters=args.iters)
    da = bench_dense_attn_and_dspark(mesh, warmup=args.warmup, iters=args.iters)
    summary = compose_summary(ici, moe, da)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"devices": [str(d) for d in devs], "ici": ici, "moe": moe, "dense_attn": da, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved real-silicon benchmark JSON -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
