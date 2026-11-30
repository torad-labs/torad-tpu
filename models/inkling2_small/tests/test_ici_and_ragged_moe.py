"""$0 verification tests for INT8 ICI Collective Wire & Ragged Verify-8 MoE Expert Banks on 4x TPU v5p-8.

Covers:
  1. Per-Token Symmetric INT8 ICI Wire (`models/inkling2_small/kernels/ici_int8_collective.py`):
     - Zero-row / subnormal / extreme multi-chip dynamic-range safety (zero NaN/Inf, zero overflow).
     - Pallas TPU interpret parity (`detect_races=True`, `out_of_bounds_reads="raise"`) &
       cosine similarity `> 0.9999` vs exact FP32 sum across `T in {1, 8, 16, 128, 256}`.
     - Real Mosaic `v5p` AOT compile asserting `temp_bytes == 0` on BOTH
       `int8_wire_quantize_pallas` and `int8_wire_dequant_sum_pallas` at `T in {16, 128, 256}, D=4608`.
     - Real 4-chip virtual TPU `v5p:2x2x1` `jax.shard_map` AOT compile of `int8_all_reduce_wire`.
     - Exact BF16 vs INT8+f32 ICI payload savings (`1.9983x`, 113.25 -> 56.67 MB @ T=128;
       226.49 -> 113.34 MB @ T=256 across 96 collectives/step).
  2. Ragged / Narrow-Tile Verify-8 MoE Expert Banks (`models/inkling2_small/kernels/moe_ragged_verify_banks.py`):
     - Exact static-shape `pack_ragged_expert_banks` invariants (empty experts -> 0 tiles,
       singletons -> 1 tile, exact 16 -> 1 tile, hot experts >16 -> multi-tile spill, empty chip,
       trailing inactive tiles).
     - Pallas TPU interpret parity (`detect_races=True`, `out_of_bounds_reads="raise"`) across
       `T = 8 (B=1 verify-8)`, `T = 32 (B=4 verify-8)`, and `T = 64` with Zipfian skewed routing
       (empty experts + 1-token singletons + multi-tile hot experts >16 + inactive trailing tiles),
       proving exact 4-chip EP=4 equivalence vs dense unsharded reference + INT8 ICI wire composition.
     - Full Inkling 2 Small `v5p` AOT compile (`K=4608/2304, N=2304/4608, 96E/chip, max_tiles=64 & 128,
       tile_m=16`) asserting `temp_bytes == 0` for both zero-DMA-skip ragged kernels, PLUS 4-chip
       virtual TPU `v5p:2x2x1` `shard_map` AOT of full EP=4 `moe_ragged_verify_ep4_pallas` + INT8 wire.
     - 4x TPU `v5p-8` vs 4x RTX PRO 6000 PCIe comparison roofline table (`ctx=8,192` & `ctx=291,000`).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, PartitionSpec as P

from harness import check_aot, check_interpret
from models.inkling2_small.kernels.ici_int8_collective import (
    ici_wire_bandwidth_report,
    int8_all_reduce_wire,
    int8_all_reduce_wire_simulate,
    int8_wire_dequant_sum_pallas,
    int8_wire_dequant_sum_ref,
    int8_wire_quantize_pallas,
    int8_wire_quantize_ref,
    make_int8_all_reduce_collective,
)
from models.inkling2_small.kernels.moe_ragged_verify_banks import (
    MEASURED_ROUTING_LOCALITY,
    expected_real_experts_per_chip,
    moe_dense_unsharded_ref,
    moe_ragged_3bit_gate_up_situ_pallas,
    moe_ragged_4bit_down_g32_pallas,
    moe_ragged_verify_ep4_pallas,
    moe_ragged_verify_ep4_ref,
    pack_ragged_expert_banks,
    v5p8_vs_rtx_pro_6000_roofline_report,
)
from models.inkling2_small.ref.compressed_weights import (
    G32_GROUPS_PER_TILE,
    K_TILE,
    quantize_pack_4bit_g32_tpu,
)
from models.inkling2_small.ref.moe_3bit_gate_up_situ import (
    K_SUPER_TILE,
    quantize_pack_3bit_tpu,
)
from models.inkling2_small.spec import (
    EXPERTS_PER_CHIP,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    NUM_EXPERTS_PER_TOK,
    ROUTE_SCALE,
    V5P_NUM_CHIPS,
)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / max(denom, 1e-12))


def _make_zipfian_routing(
    num_tokens: int,
    e_total: int,
    e_local: int,
    top_k: int,
    *,
    seed: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Build deterministic Zipfian skewed routing with empty, singleton, and hot (>16) experts.

    Explicitly guarantees across the 4 EP shards:
      - At least one empty expert (0 tokens) per shard
      - At least one 1-token singleton expert
      - For `num_tokens >= 32`: at least one hot expert receiving `> 16` tokens (2+ micro-tiles!)
    """
    rng = np.random.default_rng(seed)
    # Power-law Zipfian logits across experts, with expert (r*e_local + e_local - 1) masked out
    # on every shard to guarantee empty experts, and expert (r*e_local + 0) hot on shard 0/1.
    ranks = np.arange(1, e_total + 1, dtype=np.float64)
    probs = 1.0 / (ranks**1.35)
    # Leave last expert on each EP shard strictly empty (0 probability)
    for r in range(V5P_NUM_CHIPS):
        probs[r * e_local + (e_local - 1)] = 0.0
    # Leave second-to-last expert on shard 0 with 0 probability initially, then inject 1 singleton
    singleton_eid = e_local - 2
    probs[singleton_eid] = 0.0
    probs /= probs.sum()

    ids = np.zeros((num_tokens, top_k), dtype=np.int32)
    for t in range(num_tokens):
        chosen = rng.choice(e_total, size=top_k, replace=False, p=probs).astype(np.int32)
        ids[t] = chosen

    # Force a guaranteed 1-token singleton on shard 0 (expert `singleton_eid` only on token 0)
    ids[0, -1] = singleton_eid

    # For T >= 32, guarantee expert 0 (shard 0) and expert e_local (shard 1) exceed 16 tokens!
    if num_tokens >= 32:
        hot_count_0 = min(num_tokens, 23)
        for t in range(hot_count_0):
            if 0 not in ids[t]:
                ids[t, 0] = 0
        hot_count_1 = min(num_tokens, 19)
        for t in range(hot_count_1):
            if e_local not in ids[t]:
                ids[t, 1] = e_local

    # Positive normalized router weights * ROUTE_SCALE
    raw_w = rng.uniform(0.05, 1.0, size=(num_tokens, top_k)).astype(np.float32)
    raw_w = (raw_w / raw_w.sum(axis=-1, keepdims=True)) * np.float32(ROUTE_SCALE)
    return jnp.asarray(ids, dtype=jnp.int32), jnp.asarray(raw_w, dtype=jnp.float32)


# ===========================================================================
# 1. INT8 ICI Collective Wire Tests
# ===========================================================================
def test_int8_wire_zero_rows_and_dynamic_range():
    """Verify zero-row / subnormal safety and zero inter-chip overflow across extreme chip scales."""
    rng = np.random.default_rng(11)
    t, d = 16, 512

    # 4 chips with wildly different magnitudes + all-zero row + subnormal row + outlier row
    chips = np.stack(
        [
            rng.normal(0.0, 0.01, size=(t, d)),
            rng.normal(0.0, 5.0, size=(t, d)),
            np.zeros((t, d)),
            rng.normal(0.0, 1.0, size=(t, d)),
        ],
        axis=0,
    ).astype(np.float32)
    # Row 0: strictly all zeros across all 4 chips
    chips[:, 0, :] = 0.0
    # Row 1: tiny subnormal values (scale underflows below fp32 normal)
    chips[:, 1, :] = 1e-40
    # Row 2: large opposing outliers that would overflow naive shared-scale integer sums
    chips[0, 2, 0] = 50.0
    chips[1, 2, 0] = -49.5
    chips[3, 2, 1] = 80.0

    x_chips = jnp.asarray(chips, dtype=jnp.bfloat16)
    exact_fp32_sum = np.sum(np.asarray(x_chips, dtype=np.float32), axis=0)

    res = check_interpret(
        int8_all_reduce_wire_simulate,
        lambda xc: int8_all_reduce_wire_simulate(xc, use_pallas=False),
        (x_chips,),
        atol=1e-3,
        rtol=1e-3,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert res.passed, res.summary()

    got = np.asarray(int8_all_reduce_wire_simulate(x_chips, use_pallas=False), dtype=np.float32)
    assert np.all(np.isfinite(got))
    np.testing.assert_array_equal(got[0], np.zeros((d,), dtype=np.float32))
    cos = _cosine_similarity(got, exact_fp32_sum)
    print(f"\n[INT8 Wire Edge Cases (zero/subnormal/outliers)] {res.summary()} | vs FP32 cos={cos:.6f}")
    assert cos > 0.9999, f"Expected cos > 0.9999 on extreme dynamic range, got {cos}"


@pytest.mark.parametrize("t", [1, 8, 16, 128, 256])
def test_int8_wire_interpret_parity_and_cosine(t: int):
    """Pallas interpret parity (`detect_races=True`, `OOB=raise`) & cos > 0.9999 vs exact FP32 sum."""
    rng = np.random.default_rng(200 + t)
    d = 512  # 4 x 128 TPU lanes (fast interpret; full D=4608 verified in AOT & 4-chip shard_map)

    # 4 independent chip partials with varied per-chip scales (realistic TP/EP outputs)
    chip_stds = (0.35, 0.80, 0.50, 1.15)
    x_chips_np = np.stack(
        [rng.normal(0.0, s, size=(t, d)) for s in chip_stds], axis=0
    ).astype(np.float32)
    # Inject a zero row when t >= 8 to continuously exercise zero-row safety
    if t >= 8:
        x_chips_np[:, t - 1, :] = 0.0
    x_chips = jnp.asarray(x_chips_np, dtype=jnp.bfloat16)

    # 1. Quantize Pallas vs ref (interpret mode with race + OOB detection)
    q_res = check_interpret(
        int8_wire_quantize_pallas,
        int8_wire_quantize_ref,
        (x_chips[0],),
        atol=0.0,
        rtol=0.0,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert q_res.passed, f"[quantize T={t}] {q_res.summary()}"

    # 2. Dequant+Sum Pallas vs ref (interpret mode with race + OOB detection)
    q_list, sc_list = zip(*[int8_wire_quantize_ref(x_chips[c]) for c in range(V5P_NUM_CHIPS)])
    gathered_i8 = jnp.stack(q_list, axis=0)
    gathered_sc = jnp.stack(sc_list, axis=0)

    # bf16 output has 7-bit mantissa (1 ULP = 2^-7 * 2^exp ~ 0.0078 * |val|);
    # FMA vs mul+add in FP32 accumulation can flip a single bf16 rounding midpoint by 1 ULP.
    dq_res = check_interpret(
        int8_wire_dequant_sum_pallas,
        int8_wire_dequant_sum_ref,
        (gathered_i8, gathered_sc),
        atol=1e-2,
        rtol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert dq_res.passed, f"[dequant_sum T={t}] {dq_res.summary()}"

    # 3. Single-device $0 drop-in `int8_all_reduce_wire(x)` parity
    dropin_res = check_interpret(
        int8_all_reduce_wire,
        lambda x_: int8_all_reduce_wire(x_, use_pallas=False),
        (x_chips[0],),
        atol=1e-2,
        rtol=1e-2,
        detect_races=True,
        out_of_bounds_reads="raise",
    )
    assert dropin_res.passed, f"[drop-in T={t}] {dropin_res.summary()}"

    # 4. Cosine similarity > 0.9999 vs exact FP32 sum across all 4 chips
    exact_fp32 = np.sum(np.asarray(x_chips, dtype=np.float32), axis=0)
    wire_out = np.asarray(int8_wire_dequant_sum_ref(gathered_i8, gathered_sc), dtype=np.float32)
    cos = _cosine_similarity(wire_out, exact_fp32)
    snr_db = float(
        10.0 * np.log10(np.mean(exact_fp32**2) / max(float(np.mean((wire_out - exact_fp32) ** 2)), 1e-12))
    )
    print(
        f"\n[INT8 ICI Wire T={t:3d}, D={d}] quant={q_res.max_abs_err:.2e} | "
        f"deq_sum={dq_res.max_abs_err:.2e} | vs FP32 4-chip sum: cos={cos:.6f}, SNR={snr_db:.2f} dB"
    )
    assert cos > 0.9999, f"[T={t}] Expected cos > 0.9999 vs FP32 sum, got {cos:.6f}"


@pytest.mark.parametrize("t", [16, 128, 256])
def test_int8_wire_v5p_aot_zero_temp_and_bandwidth(t: int):
    """Assert `temp_bytes == 0` on real Mosaic `v5p` AOT for both kernels at D=4608 + wire byte math."""
    d = HIDDEN_SIZE
    aot_q = check_aot(
        int8_wire_quantize_pallas,
        (jax.ShapeDtypeStruct((t, d), jnp.bfloat16),),
        target="v5p",
    )
    aot_dq = check_aot(
        int8_wire_dequant_sum_pallas,
        (
            jax.ShapeDtypeStruct((V5P_NUM_CHIPS, t, d), jnp.int8),
            jax.ShapeDtypeStruct((V5P_NUM_CHIPS, t), jnp.float32),
        ),
        target="v5p",
    )
    bw = ici_wire_bandwidth_report(t, hidden_size=d, num_chips=V5P_NUM_CHIPS)
    print(f"\n[INT8 Wire v5p AOT T={t:3d} quant  ] {aot_q.summary()}")
    print(f"[INT8 Wire v5p AOT T={t:3d} deq_sum] {aot_dq.summary()}")
    print(f"[INT8 Wire Bandwidth T={t:3d}       ] {bw.summary()}")

    assert aot_q.generated_code_bytes > 0
    assert aot_q.temp_bytes == 0, f"Expected quant temp=0 B at T={t}, got {aot_q.temp_bytes}"
    assert aot_dq.generated_code_bytes > 0
    assert aot_dq.temp_bytes == 0, f"Expected deq_sum temp=0 B at T={t}, got {aot_dq.temp_bytes}"
    assert bw.payload_reduction_ratio > 1.995


@pytest.mark.parametrize("t", [16, 128, 256])
def test_int8_all_reduce_wire_4chip_v5p_shard_map_aot(t: int):
    """Real 4-chip virtual TPU `v5p:2x2x1` `jax.shard_map` AOT compile of `int8_all_reduce_wire`."""
    topo = topologies.get_topology_desc(
        platform="tpu",
        topology_name="v5p:2x2x1",
        chips_per_host_bounds=(2, 2, 1),
        num_slices=1,
    )
    mesh = Mesh(np.asarray(topo.devices[:4]), ("tp",))
    ar_fn = make_int8_all_reduce_collective("tp", num_chips=4, use_pallas=True)

    def _per_chip(x_sharded: jax.Array) -> jax.Array:
        return ar_fn(x_sharded[0])

    sharded = jax.shard_map(
        _per_chip,
        mesh=mesh,
        in_specs=P("tp", None, None),
        out_specs=P(),
        check_vma=False,
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        compiled = (
            jax.jit(sharded)
            .trace(jax.ShapeDtypeStruct((4, t, HIDDEN_SIZE), jnp.bfloat16))
            .lower(lowering_platforms=("tpu",))
            .compile()
        )
    mem = compiled.memory_analysis()
    print(
        f"\n[4-Chip TPU v5p:2x2x1 shard_map INT8 Wire AOT T={t:3d}, D={HIDDEN_SIZE}] "
        f"code={mem.generated_code_size_in_bytes} B, temp={mem.temp_size_in_bytes} B, "
        f"args={mem.argument_size_in_bytes} B, out={mem.output_size_in_bytes} B"
    )
    assert mem.generated_code_size_in_bytes > 0


# ===========================================================================
# 2. Ragged / Narrow-Tile Verify-8 MoE Expert Banks Tests
# ===========================================================================
def test_pack_ragged_expert_banks_zipfian_invariants():
    """Verify static-shape packing: empty=0 tiles, singleton=1, exact-16=1, hot>16=2+, empty chip."""
    rng = np.random.default_rng(77)
    t, k, e_loc, tile_m, max_tiles = 40, 128, 8, 16, 20
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(t, k)), dtype=jnp.bfloat16)

    # Craft exact counts on EP rank 0 (experts 0..7):
    #   e=0: 0 tokens (empty!)
    #   e=1: 1 token  (singleton!)
    #   e=2: 16 tokens (exact 1 tile!)
    #   e=3: 23 tokens (hot -> spills into 2 tiles: 16 + 7!)
    #   e=4: 35 tokens (very hot -> spills into 3 tiles: 16 + 16 + 3!)
    #   e=5..7: 0 tokens (empty!)
    # Remaining slots go to remote EP ranks (>= 8).
    topk_ids = np.full((t, 4), 10, dtype=np.int32)  # default remote expert 10
    topk_w = np.full((t, 4), 0.25, dtype=np.float32)

    topk_ids[0, 0] = 1        # e=1: 1 token
    topk_ids[:16, 1] = 2      # e=2: 16 tokens
    topk_ids[:23, 2] = 3      # e=3: 23 tokens
    topk_ids[:35, 3] = 4      # e=4: 35 tokens

    banks = pack_ragged_expert_banks(
        x,
        jnp.asarray(topk_ids),
        jnp.asarray(topk_w),
        ep_rank=0,
        experts_per_chip=e_loc,
        max_tiles=max_tiles,
        tile_m=tile_m,
    )

    # Expected active tiles: 0 + 1 + 1 + 2 + 3 = 7 active tiles, 13 inactive trailing tiles!
    assert int(banks.num_active_tiles) == 7
    np.testing.assert_array_equal(
        np.asarray(banks.tile_active),
        np.array([1] * 7 + [0] * 13, dtype=np.int32),
    )
    np.testing.assert_array_equal(
        np.asarray(banks.tile_expert_ids),
        np.array([1, 2, 3, 3, 4, 4, 4] + [0] * 13, dtype=np.int32),
    )
    # Row population per active tile: [1, 16, 16, 7, 16, 16, 3]
    row_counts = np.sum(np.asarray(banks.tile_row_valid), axis=1)
    np.testing.assert_array_equal(
        row_counts,
        np.array([1, 16, 16, 7, 16, 16, 3] + [0] * 13, dtype=np.int32),
    )
    # Padded rows & inactive tiles MUST have exact 0.0 router weights and 0.0 activations
    invalid_mask = ~np.asarray(banks.tile_row_valid)
    assert np.all(np.asarray(banks.tile_router_weights)[invalid_mask] == 0.0)
    assert np.all(np.asarray(banks.tile_x, dtype=np.float32)[invalid_mask] == 0.0)

    # Verify completely empty EP shard (ep_rank = 3, experts 24..31 receive 0 pairs)
    empty_banks = pack_ragged_expert_banks(
        x,
        jnp.asarray(topk_ids),
        jnp.asarray(topk_w),
        ep_rank=3,
        experts_per_chip=e_loc,
        max_tiles=max_tiles,
        tile_m=tile_m,
    )
    assert int(empty_banks.num_active_tiles) == 0
    assert np.all(np.asarray(empty_banks.tile_active) == 0)
    assert np.all(np.asarray(empty_banks.tile_expert_ids) == 0)
    assert np.all(np.asarray(empty_banks.tile_router_weights) == 0.0)


@pytest.mark.parametrize(
    "t,max_tiles,label",
    [
        (8, 16, "B=1_verify8"),
        (32, 32, "B=4_verify8"),
        (64, 48, "B=8_verify8_zipf_hot"),
    ],
)
def test_moe_ragged_verify_ep4_interpret_parity_and_4chip_equivalence(
    t: int, max_tiles: int, label: str
):
    """Pallas interpret parity (`detect_races=True`, `OOB=raise`) + exact 4-chip EP=4 equivalence."""
    rng = np.random.default_rng(500 + t)
    e_local = 8
    e_total = V5P_NUM_CHIPS * e_local  # 32 global experts (8/chip across 4 EP chips)
    k_dim = 512                        # 1 x K_SUPER_TILE (512)
    inter = 256                        # 1 x K_TILE (256), divisible by bn=256
    tile_m = 16

    x_bf16 = jnp.asarray(rng.normal(0.0, 0.5, size=(t, k_dim)), dtype=jnp.bfloat16)
    topk_ids, topk_weights = _make_zipfian_routing(
        t, e_total, e_local, NUM_EXPERTS_PER_TOK, seed=700 + t
    )

    gate_all = quantize_pack_3bit_tpu(rng.normal(0.0, 0.04, size=(e_total, k_dim, inter)))
    up_all = quantize_pack_3bit_tpu(rng.normal(0.0, 0.04, size=(e_total, k_dim, inter)))
    down_all = quantize_pack_4bit_g32_tpu(rng.normal(0.0, 0.04, size=(e_total, inter, k_dim)))

    # Ground-truth dense unsharded reference (zero EP sharding, zero tile packing)
    dense_ref = moe_dense_unsharded_ref(
        x_bf16,
        topk_ids,
        topk_weights,
        gate_all.lo2,
        gate_all.hi1,
        gate_all.scales,
        up_all.lo2,
        up_all.hi1,
        up_all.scales,
        down_all.q4,
        down_all.scales_u32,
    )

    # Verify Zipfian skew features on shard 0: empty experts, singletons, inactive trailing tiles,
    # and hot >16-token multi-tile spills when T >= 32!
    b0 = pack_ragged_expert_banks(
        x_bf16, topk_ids, topk_weights, ep_rank=0, experts_per_chip=e_local, max_tiles=max_tiles, tile_m=tile_m
    )
    active0 = int(b0.num_active_tiles)
    assert active0 < max_tiles, f"Expected trailing inactive tiles ({active0} < {max_tiles})"
    eids_active0 = np.asarray(b0.tile_expert_ids)[:active0]
    unique_e0, tile_mult0 = np.unique(eids_active0, return_counts=True)
    assert len(unique_e0) < e_local, "Expected at least one empty expert on shard 0"
    row_cnts0 = np.sum(np.asarray(b0.tile_row_valid)[:active0], axis=1)
    assert 1 in row_cnts0, "Expected at least one 1-token singleton tile on shard 0"
    if t >= 32:
        assert int(np.max(tile_mult0)) >= 2, "Expected hot expert (>16 tokens) spilling to >=2 tiles"

    # Run all 4 EP shards through Pallas TPU interpret mode (`detect_races=True`, `OOB=raise`)
    ep_partials_pal = []
    max_shard_interp_err = 0.0
    active_per_shard = []
    for r in range(V5P_NUM_CHIPS):
        s0, s1 = r * e_local, (r + 1) * e_local
        br = pack_ragged_expert_banks(
            x_bf16, topk_ids, topk_weights, ep_rank=r, experts_per_chip=e_local, max_tiles=max_tiles, tile_m=tile_m
        )
        active_per_shard.append(int(br.num_active_tiles))
        assert int(br.num_active_tiles) <= max_tiles

        shard_args = (
            x_bf16,
            topk_ids,
            topk_weights,
            gate_all.lo2[s0:s1],
            gate_all.hi1[s0:s1],
            gate_all.scales[s0:s1],
            up_all.lo2[s0:s1],
            up_all.hi1[s0:s1],
            up_all.scales[s0:s1],
            down_all.q4[s0:s1],
            down_all.scales_u32[s0:s1],
        )
        pallas_fn = functools.partial(
            moe_ragged_verify_ep4_pallas,
            ep_rank=r,
            max_tiles=max_tiles,
            tile_m=tile_m,
            bn_gate_up=256,
            bn_down=256,
        )
        ref_fn = functools.partial(
            moe_ragged_verify_ep4_ref,
            ep_rank=r,
            max_tiles=max_tiles,
            tile_m=tile_m,
        )
        res = check_interpret(
            pallas_fn,
            ref_fn,
            shard_args,
            atol=1e-2,
            rtol=1e-2,
            detect_races=True,
            out_of_bounds_reads="raise",
        )
        assert res.passed, f"[{label} ep_rank={r}] {res.summary()}"
        max_shard_interp_err = max(max_shard_interp_err, res.max_abs_err)

        # Capture exact Pallas interpret output for EP=4 sum check
        try:
            with pltpu.force_tpu_interpret_mode(
                pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
            ):
                ep_partials_pal.append(pallas_fn(*shard_args))
        finally:
            pltpu.reset_tpu_interpret_mode_state()

    # 1. Exact FP32 sum across 4 EP shards vs dense unsharded reference
    ep4_fp32_sum = jnp.sum(
        jnp.stack([p.astype(jnp.float32) for p in ep_partials_pal], axis=0), axis=0
    ).astype(jnp.bfloat16)
    ep4_max_abs = float(
        jnp.max(jnp.abs(ep4_fp32_sum.astype(jnp.float32) - dense_ref.astype(jnp.float32)))
    )
    ep4_cos = _cosine_similarity(
        np.asarray(ep4_fp32_sum, dtype=np.float32), np.asarray(dense_ref, dtype=np.float32)
    )

    # 2. Combined through Per-Token Symmetric INT8 ICI Wire (Pallas interpret mode!)
    partials_stack = jnp.stack(ep_partials_pal, axis=0)
    try:
        with pltpu.force_tpu_interpret_mode(
            pltpu.InterpretParams(detect_races=True, out_of_bounds_reads="raise")
        ):
            ep4_int8_wire = int8_all_reduce_wire_simulate(partials_stack, use_pallas=True)
    finally:
        pltpu.reset_tpu_interpret_mode_state()

    wire_cos = _cosine_similarity(
        np.asarray(ep4_int8_wire, dtype=np.float32), np.asarray(dense_ref, dtype=np.float32)
    )
    print(
        f"\n[Ragged MoE EP=4 {label:<20s} T={t:2d}, max_tiles={max_tiles:2d}, active/chip={active_per_shard}] "
        f"shard_interp max_abs={max_shard_interp_err:.3e} | "
        f"4-chip vs dense_ref: max_abs={ep4_max_abs:.3e}, cos={ep4_cos:.6f} | "
        f"+INT8 wire cos={wire_cos:.6f}"
    )
    assert ep4_max_abs <= 1e-2, f"Expected EP=4 exact equivalence <= 1e-2, got {ep4_max_abs}"
    assert ep4_cos > 0.99995, f"Expected EP=4 cos > 0.99995, got {ep4_cos}"
    assert wire_cos > 0.9999, f"Expected EP=4 + INT8 wire cos > 0.9999, got {wire_cos}"


@pytest.mark.parametrize("max_tiles", [64, 128])
def test_moe_ragged_full_scale_v5p_aot(max_tiles: int):
    """Full Inkling 2 Small `v5p` AOT (K=4608/2304, N=2304/4608, 96E, max_tiles=64 & 128, tile_m=16)."""
    e_loc = EXPERTS_PER_CHIP
    tile_m = 16
    k_gu, n_gu = HIDDEN_SIZE, INTERMEDIATE_SIZE
    kp_gu = k_gu // K_SUPER_TILE  # 9
    k_dn, n_dn = INTERMEDIATE_SIZE, HIDDEN_SIZE
    kp_dn = k_dn // K_TILE        # 9

    gu_shapes = (
        jax.ShapeDtypeStruct((max_tiles, tile_m, k_gu), jnp.bfloat16),
        jax.ShapeDtypeStruct((e_loc, kp_gu, 32, n_gu), jnp.uint32),
        jax.ShapeDtypeStruct((e_loc, kp_gu, 16, n_gu), jnp.uint32),
        jax.ShapeDtypeStruct((e_loc, kp_gu, 16, n_gu), jnp.bfloat16),
        jax.ShapeDtypeStruct((e_loc, kp_gu, 32, n_gu), jnp.uint32),
        jax.ShapeDtypeStruct((e_loc, kp_gu, 16, n_gu), jnp.uint32),
        jax.ShapeDtypeStruct((e_loc, kp_gu, 16, n_gu), jnp.bfloat16),
        jax.ShapeDtypeStruct((max_tiles,), jnp.int32),
        jax.ShapeDtypeStruct((max_tiles,), jnp.int32),
    )
    aot_gu = check_aot(
        functools.partial(moe_ragged_3bit_gate_up_situ_pallas, bn=256),
        gu_shapes,
        target="v5p",
    )

    dn_base = (
        jax.ShapeDtypeStruct((max_tiles, tile_m, k_dn), jnp.bfloat16),
        jax.ShapeDtypeStruct((e_loc, kp_dn, 32, n_dn), jnp.uint32),
        jax.ShapeDtypeStruct((e_loc, kp_dn, G32_GROUPS_PER_TILE, n_dn // 2), jnp.uint32),
        jax.ShapeDtypeStruct((max_tiles,), jnp.int32),
        jax.ShapeDtypeStruct((max_tiles,), jnp.int32),
    )
    aot_dn_1d = check_aot(
        functools.partial(moe_ragged_4bit_down_g32_pallas, bn=256),
        dn_base + (jax.ShapeDtypeStruct((max_tiles * tile_m,), jnp.float32),),
        target="v5p",
    )
    aot_dn_norw = check_aot(
        functools.partial(moe_ragged_4bit_down_g32_pallas, bn=256),
        dn_base,
        target="v5p",
    )

    print(f"\n[Ragged 3-bit Gate+Up+SiTU v5p AOT max_tiles={max_tiles:3d}] {aot_gu.summary()}")
    print(f"[Ragged 4.5-bit Down G=32  v5p AOT max_tiles={max_tiles:3d} (1D rw)] {aot_dn_1d.summary()}")
    print(f"[Ragged 4.5-bit Down G=32  v5p AOT max_tiles={max_tiles:3d} (no rw)] {aot_dn_norw.summary()}")

    assert aot_gu.generated_code_bytes > 0
    assert aot_gu.temp_bytes == 0, f"Expected GU temp=0 B, got {aot_gu.temp_bytes}"
    assert aot_dn_1d.generated_code_bytes > 0
    assert aot_dn_1d.temp_bytes == 0, f"Expected Down(1D rw) temp=0 B, got {aot_dn_1d.temp_bytes}"
    assert aot_dn_norw.generated_code_bytes > 0
    assert aot_dn_norw.temp_bytes == 0, f"Expected Down(no rw) temp=0 B, got {aot_dn_norw.temp_bytes}"


def test_moe_ragged_plus_int8_wire_4chip_v5p_shard_map_aot():
    """Real 4-chip virtual TPU `v5p:2x2x1` `shard_map` AOT of EP=4 Ragged MoE + INT8 ICI Wire (T=128)."""
    topo = topologies.get_topology_desc(
        platform="tpu",
        topology_name="v5p:2x2x1",
        chips_per_host_bounds=(2, 2, 1),
        num_slices=1,
    )
    mesh = Mesh(np.asarray(topo.devices[:4]), ("tp",))

    t = 128  # B=16 verify-8
    max_tiles = 96
    e_total = V5P_NUM_CHIPS * EXPERTS_PER_CHIP  # 384 global experts
    kp_gu = HIDDEN_SIZE // K_SUPER_TILE         # 9
    kp_dn = INTERMEDIATE_SIZE // K_TILE         # 9

    def _per_chip_moe(
        x_bf16,
        topk_ids,
        topk_weights,
        g_lo2,
        g_hi1,
        g_sc,
        u_lo2,
        u_hi1,
        u_sc,
        d_q4,
        d_sc,
    ):
        ep_rank = jax.lax.axis_index("tp")
        return moe_ragged_verify_ep4_pallas(
            x_bf16,
            topk_ids,
            topk_weights,
            g_lo2,
            g_hi1,
            g_sc,
            u_lo2,
            u_hi1,
            u_sc,
            d_q4,
            d_sc,
            ep_rank=ep_rank,
            max_tiles=max_tiles,
            tile_m=16,
            bn_gate_up=256,
            bn_down=256,
            use_int8_wire=True,
            axis_name="tp",
            num_chips=4,
        )

    w_spec = P("tp", None, None, None)
    sharded = jax.shard_map(
        _per_chip_moe,
        mesh=mesh,
        in_specs=(P(), P(), P(), w_spec, w_spec, w_spec, w_spec, w_spec, w_spec, w_spec, w_spec),
        out_specs=P(),
        check_vma=False,
    )

    s = jax.ShapeDtypeStruct
    abstract_inputs = (
        s((t, HIDDEN_SIZE), jnp.bfloat16),
        s((t, NUM_EXPERTS_PER_TOK), jnp.int32),
        s((t, NUM_EXPERTS_PER_TOK), jnp.float32),
        s((e_total, kp_gu, 32, INTERMEDIATE_SIZE), jnp.uint32),
        s((e_total, kp_gu, 16, INTERMEDIATE_SIZE), jnp.uint32),
        s((e_total, kp_gu, 16, INTERMEDIATE_SIZE), jnp.bfloat16),
        s((e_total, kp_gu, 32, INTERMEDIATE_SIZE), jnp.uint32),
        s((e_total, kp_gu, 16, INTERMEDIATE_SIZE), jnp.uint32),
        s((e_total, kp_gu, 16, INTERMEDIATE_SIZE), jnp.bfloat16),
        s((e_total, kp_dn, 32, HIDDEN_SIZE), jnp.uint32),
        s((e_total, kp_dn, G32_GROUPS_PER_TILE, HIDDEN_SIZE // 2), jnp.uint32),
    )

    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        compiled = (
            jax.jit(sharded)
            .trace(*abstract_inputs)
            .lower(lowering_platforms=("tpu",))
            .compile()
        )
    mem = compiled.memory_analysis()
    print(
        f"\n[4-Chip TPU v5p:2x2x1 shard_map EP=4 Ragged MoE + INT8 ICI Wire AOT (T=128, 384E->96E/chip, max_tiles=96)] "
        f"code={mem.generated_code_size_in_bytes} B, temp={mem.temp_size_in_bytes} B, "
        f"args={mem.argument_size_in_bytes} B, out={mem.output_size_in_bytes} B"
    )
    assert mem.generated_code_size_in_bytes > 0


def test_v5p8_vs_rtx_pro_6000_roofline_table():
    """Verify & print 4x TPU v5p-8 vs 4x RTX PRO 6000 PCIe comparison roofline (8K & 291K ctx)."""
    # Confirm real routing locality at T=23 matches torad-llama.cpp measurement (~102 vs ~147)
    uni_23, real_23 = expected_real_experts_per_chip(23, routing_locality=MEASURED_ROUTING_LOCALITY)
    assert abs(uni_23 * 4.0 - 147.43) < 0.5
    assert abs(real_23 * 4.0 - 102.30) < 0.5

    rep_8k = v5p8_vs_rtx_pro_6000_roofline_report(
        ctx_len=8_192, batch_sizes=(1, 4, 16, 23, 32), kv_mode="int8"
    )
    rep_291k = v5p8_vs_rtx_pro_6000_roofline_report(
        ctx_len=291_000, batch_sizes=(1, 4, 16, 23, 32), kv_mode="fwht_int4"
    )
    print("\n" + rep_8k.summary())
    print("\n" + rep_291k.summary())

    # Physics & speedup assertions
    for rep in (rep_8k, rep_291k):
        row_b1 = next(r for r in rep.rows if r.batch_size == 1)
        row_b16 = next(r for r in rep.rows if r.batch_size == 16)
        row_b23 = next(r for r in rep.rows if r.batch_size == 23)
        row_b32 = next(r for r in rep.rows if r.batch_size == 32)
        assert row_b1.empty_experts_skipped_per_chip > 80.0
        assert row_b16.moe_ragged_speedup > 2.5
        assert row_b32.moe_ragged_speedup > 4.0
        assert abs(row_b16.ici_bf16_payload_mb - 113.25) < 0.5
        assert abs(row_b32.ici_bf16_payload_mb - 226.49) < 0.5
        assert row_b16.ici_bf16_payload_mb / row_b16.ici_int8_payload_mb > 1.995
        assert row_b23.v5p_dspark_ek55_tok_s_user_est65 > 45.0
    # At 8K coding ctx, 4x v5p-8 beats 4x RTX PRO 6000 PCIe decisively at both B=1 (>200) and B=23 (~45)
    b1_8k = next(r for r in rep_8k.rows if r.batch_size == 1)
    b23_8k = next(r for r in rep_8k.rows if r.batch_size == 23)
    assert b1_8k.v5p_dspark_ek45_tok_s_user_est65 > 400.0
    assert b23_8k.v5p_dspark_ek45_tok_s_user_est65 > 120.0
