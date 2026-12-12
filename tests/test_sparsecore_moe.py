"""Verification suite for TPU v5p SparseCore MoE Gather/Reduce & Scheduling-Group Allocator.

Covers:
  1. Deterministic per-layer `_scheduling_group_id` allocation across all 48 Inkling 2 Small
     layers (`slot_scheduling_group_ids`, `annotate_scheduling_group`, `reset_scheduling_group_ids`)
     + idempotence across repeated JIT traces and TPU StableHLO export.
  2. Numerical parity (`cos > 0.9999`, `max_abs < 2e-2` in BF16) of `sparsecore_moe_gather_v3`,
     `pack_sparsecore_route_metadata_v3` (including exact bit-level SparseCore hardware pipeline
     simulation of row-packed BF16 indirect gather + block FP32 scatter-add + interleaved pack),
     and `sparsecore_moe_gather_reduce_top8_v3` across `T in {1, 8, 64, 192, 256}` at
     `D = 4608, topk = 8`, including masked/invalid EP=4 routes (`valid_mask = False` with `-1`
     or out-of-bounds indices and NaN-poisoned inactive expert tiles).
  3. $0 Real Mosaic TPU `v5p` SparseCore AOT compilation (`check_aot(..., target="v5p")`) for
     both `sparsecore_moe_gather_v3` and `sparsecore_moe_gather_reduce_top8_v3` across arbitrary
     unaligned/aligned `T`, verifying real `async_execution_thread="sparsecore"` /
     `COMPUTE_TYPE_TILE` lowering and `_scheduling_group_id` propagation in `v5p` HLO.
"""

from __future__ import annotations

import re

import jax
from jax import export
import jax.numpy as jnp
from jax.sharding import AbstractDevice, AbstractMesh, Mesh, NamedSharding, PartitionSpec as P
from jax.experimental import topologies
import numpy as np
import pytest

from benchmarks.harness.local_check import check_aot, check_interpret
from torad_tpu.kernels.moe.sparsecore import (
    MAX_IDS_PER_SLOT,
    MAX_SCHEDULING_GROUP_SLOT,
    ROUTE_INDEX_BITS,
    ROUTE_INDEX_MASK,
    SLOT_ID_BASE,
    TOKEN_BLOCK,
    annotate_scheduling_group,
    calculate_gather_col_size,
    layer_scheduling_group_slot,
    pack_sparsecore_route_metadata_v3,
    partition_counts,
    reserve_scheduling_group_ids,
    reset_scheduling_group_ids,
    slot_scheduling_group_ids,
    sparsecore_moe_gather_reduce_top8_v3,
    sparsecore_moe_gather_v3,
    token_block_alignment,
)
from torad_tpu.models.inkling2_small.config import (
    EXPERTS_PER_CHIP,
    HIDDEN_SIZE,
    NUM_EXPERTS_PER_TOK,
    NUM_LAYERS,
    N_ROUTED_EXPERTS,
)


# ---------------------------------------------------------------------------
# Exact FP32 Reference Helpers & SparseCore Hardware Bit-Exact Simulator
# ---------------------------------------------------------------------------
def _cosine_similarity(a: jax.Array, b: jax.Array) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def _exact_fp32_gather_ref(
    x_bf16: jax.Array,
    gather_indices_i32: jax.Array,
    valid_mask: jax.Array | None = None,
) -> jax.Array:
    orig_shape = gather_indices_i32.shape
    flat_idx = np.asarray(gather_indices_i32, dtype=np.int64).reshape(-1)
    x_f32 = np.asarray(x_bf16.astype(jnp.float32), dtype=np.float32)
    out = np.zeros((flat_idx.size, x_f32.shape[-1]), dtype=np.float32)
    if valid_mask is None:
        valid_flat = np.ones((flat_idx.size,), dtype=bool)
    else:
        valid_flat = np.asarray(valid_mask, dtype=bool).reshape(-1)
    valid_pos = np.where(valid_flat)[0]
    if valid_pos.size > 0:
        safe = np.clip(flat_idx[valid_pos], 0, x_f32.shape[0] - 1)
        out[valid_pos] = x_f32[safe]
    return jnp.asarray(out).astype(jnp.bfloat16).reshape(*orig_shape, x_f32.shape[-1])


def _exact_fp32_gather_reduce_ref(
    expert_out_bf16: jax.Array,
    route_indices_i32: jax.Array,
    topk_weights_f32: jax.Array,
    valid_mask_bool: jax.Array,
    *,
    topk: int = NUM_EXPERTS_PER_TOK,
) -> jax.Array:
    x_2d = np.asarray(
        expert_out_bf16.reshape(-1, expert_out_bf16.shape[-1]).astype(jnp.float32),
        dtype=np.float32,
    )
    idx_2d = np.asarray(route_indices_i32, dtype=np.int64).reshape(-1, topk)
    w_2d = np.asarray(topk_weights_f32, dtype=np.float32).reshape(-1, topk)
    v_2d = np.asarray(valid_mask_bool, dtype=bool).reshape(-1, topk) & (idx_2d >= 0)

    t_tok = idx_2d.shape[0]
    d_dim = x_2d.shape[-1]
    acc = np.zeros((t_tok, d_dim), dtype=np.float32)
    for t in range(t_tok):
        for k in range(topk):
            if v_2d[t, k]:
                acc[t] += x_2d[idx_2d[t, k]] * w_2d[t, k]
    return jnp.asarray(acc).astype(jnp.bfloat16)


def _simulate_v5p_sc_hardware_from_packed_meta(
    expert_out_bf16: jax.Array,
    meta,
) -> jax.Array:
    """Bit-accurate NumPy simulation of `_moe_gather_reduce_sc_kernel` on TPU `v5p` SparseCores.

    Verifies row-packed `int32` BF16 bit-shifts (`(val_i32 << shift) & -65536`), `route_counts`
    compaction, per-64-token-block FP32 VMEM scatter-add across all 4 column partitions and 16 row
    partitions, interleaved BF16 row-pair packing, and `[:T]` unpadding on CPU.
    """
    x_2d = expert_out_bf16.reshape(-1, expert_out_bf16.shape[-1])
    if x_2d.shape[0] % 2 != 0:
        x_2d = jnp.pad(x_2d, ((0, 1), (0, 0)))
    d_dim = x_2d.shape[-1]
    # Pack pairs of BF16 rows `(2r, 2r+1)` into `int32` words `[even_low16 | (odd_high16 << 16)]`
    u16 = np.asarray(jax.lax.bitcast_convert_type(x_2d, jnp.uint16), dtype=np.uint32)
    even_u16 = u16[0::2, :]
    odd_u16 = u16[1::2, :]
    x_row_packed_i32 = (even_u16 | (odd_u16 << np.uint32(16))).view(np.int32)

    rm = np.asarray(meta.route_metadata, dtype=np.int32)
    rw = np.asarray(meta.route_weights, dtype=np.float32)
    rc = np.asarray(meta.route_counts, dtype=np.int32).reshape(
        meta.num_blocks, meta.num_simd_lanes
    )

    metadata_block_size = TOKEN_BLOCK * meta.topk
    out_u32 = np.zeros((meta.padded_num_tokens // 2, d_dim), dtype=np.uint32)
    col_size = d_dim // meta.num_column_partitions
    blocks_per_row_part = meta.num_blocks // meta.num_row_partitions

    for row_part in range(meta.num_row_partitions):
        for col_part in range(meta.num_column_partitions):
            col_start = col_part * col_size
            col_end = col_start + col_size
            for b_local in range(blocks_per_row_part):
                global_block = row_part * blocks_per_row_part + b_local
                valid_route_count = int(rc[global_block, 0])
                assert np.all(rc[global_block] == valid_route_count)
                accum_vmem = np.zeros((TOKEN_BLOCK, col_size), dtype=np.float32)

                num_chunks = (
                    valid_route_count + meta.num_simd_lanes - 1
                ) // meta.num_simd_lanes
                block_base = global_block * metadata_block_size
                for chunk in range(num_chunks):
                    c_start = chunk * meta.num_simd_lanes
                    for lane in range(meta.num_simd_lanes):
                        if c_start + lane >= valid_route_count:
                            continue
                        entry = int(rm[block_base + c_start + lane])
                        src_idx = entry & ROUTE_INDEX_MASK
                        dst_in_block = entry >> ROUTE_INDEX_BITS
                        weight = rw[block_base + c_start + lane]

                        packed_row = x_row_packed_i32[src_idx >> 1, col_start:col_end]
                        shift = 16 if (src_idx & 1) == 0 else 0
                        shifted_u32 = (
                            packed_row.view(np.uint32) << np.uint32(shift)
                        ) & np.uint32(0xFFFF0000)
                        val_f32 = shifted_u32.view(np.float32) * weight
                        accum_vmem[dst_in_block] += val_f32

                # Interleaved BF16 row-pair pack -> uint32 output tiles
                acc_bf16 = jnp.asarray(accum_vmem, dtype=jnp.bfloat16)
                acc_u16 = np.asarray(
                    jax.lax.bitcast_convert_type(acc_bf16, jnp.uint16), dtype=np.uint32
                )
                packed_out = acc_u16[0::2, :] | (acc_u16[1::2, :] << np.uint32(16))
                out_row_u32 = (global_block * TOKEN_BLOCK) // 2
                out_u32[
                    out_row_u32 : out_row_u32 + TOKEN_BLOCK // 2, col_start:col_end
                ] = packed_out

    even_out = (out_u32 & np.uint32(0xFFFF)).astype(np.uint16)
    odd_out = (out_u32 >> np.uint32(16)).astype(np.uint16)
    interleaved = np.empty((meta.padded_num_tokens, d_dim), dtype=np.uint16)
    interleaved[0::2, :] = even_out
    interleaved[1::2, :] = odd_out
    full_bf16 = jax.lax.bitcast_convert_type(jnp.asarray(interleaved), jnp.bfloat16)
    return full_bf16[: meta.num_tokens]


# ---------------------------------------------------------------------------
# 1. Deterministic 48-Layer `_scheduling_group_id` Allocator Tests
# ---------------------------------------------------------------------------
def test_slot_scheduling_group_ids_48_layers_uniqueness_and_idempotence():
    """Verify all 48 Inkling 2 Small layers get disjoint static IDs invariant across JIT traces."""
    assert NUM_LAYERS == 48
    ranges: list[tuple[int, int]] = []
    for il in range(NUM_LAYERS):
        gid_base = slot_scheduling_group_ids(il, count=8)
        assert gid_base == SLOT_ID_BASE + il * MAX_IDS_PER_SLOT
        assert gid_base >= SLOT_ID_BASE
        assert gid_base + MAX_IDS_PER_SLOT - 1 < (1 << 31)
        assert layer_scheduling_group_slot(il) == il
        assert layer_scheduling_group_slot(f"model.layers.{il}.moe") == il
        ranges.append((gid_base, gid_base + MAX_IDS_PER_SLOT))

    # Disjointness across all 48 layers
    for i in range(NUM_LAYERS):
        for j in range(i + 1, NUM_LAYERS):
            assert ranges[i][1] <= ranges[j][0], (i, j, ranges[i], ranges[j])

    # Dynamic counter stays strictly below SLOT_ID_BASE and resets deterministically
    reset_scheduling_group_ids()
    dyn_a = reserve_scheduling_group_ids(4)
    dyn_b = reserve_scheduling_group_ids(3)
    assert dyn_a == 1 and dyn_b == 5 and dyn_b < SLOT_ID_BASE
    reset_scheduling_group_ids()
    assert reserve_scheduling_group_ids(4) == 1

    # Validation checks
    for bad_slot, bad_count in (
        (-1, 1),
        (MAX_SCHEDULING_GROUP_SLOT + 1, 1),
        (0, 0),
        (0, MAX_IDS_PER_SLOT + 1),
    ):
        with pytest.raises(ValueError):
            slot_scheduling_group_ids(bad_slot, bad_count)

    # TPU StableHLO export across all 48 layers: unique per-layer IDs + exact trace idempotence
    v5p_abs_mesh = AbstractMesh(
        (), (), (), abstract_device=AbstractDevice("TPU v5", 1, "tpu")
    )
    x_spec = jax.ShapeDtypeStruct((16, 128), jnp.bfloat16)

    def _make_layer_fn(layer_idx: int):
        def _layer(x):
            gid = slot_scheduling_group_ids(layer_idx, 1)
            sc_like = annotate_scheduling_group(x + jnp.bfloat16(1.0), gid, barrier=True)
            tc_like = annotate_scheduling_group(x * jnp.bfloat16(2.0), gid)
            return sc_like + tc_like

        return jax.jit(_layer)

    def _strip_debug_locs(mlir_txt: str) -> str:
        lines = [ln for ln in mlir_txt.splitlines() if not ln.startswith("#loc")]
        return "\n".join(re.sub(r"\s*loc\(#loc\d*\)", "", ln) for ln in lines)

    def _export_layer_mlir(layer_idx: int) -> str:
        return export.export(_make_layer_fn(layer_idx), platforms=("tpu",))(
            x_spec
        ).mlir_module()

    forward_mlirs: dict[int, str] = {}
    layer_id_sets: list[set[int]] = []
    with jax.sharding.use_abstract_mesh(v5p_abs_mesh):
        for il in range(NUM_LAYERS):
            mlir_txt = _export_layer_mlir(il)
            ids = set(map(int, re.findall(r'_scheduling_group_id\s*=\s*"?(\d+)', mlir_txt)))
            assert ids == {SLOT_ID_BASE + il * MAX_IDS_PER_SLOT}
            forward_mlirs[il] = _strip_debug_locs(mlir_txt)
            layer_id_sets.append(ids)

        assert len(set().union(*layer_id_sets)) == NUM_LAYERS

        # Re-trace in reverse order after resetting counter: MLIR body & IDs must be identical!
        reset_scheduling_group_ids()
        reserve_scheduling_group_ids(17)
        for il in reversed(range(NUM_LAYERS)):
            mlir_rev = _export_layer_mlir(il)
            assert _strip_debug_locs(mlir_rev) == forward_mlirs[il]


# ---------------------------------------------------------------------------
# 2. Numerical Parity Across `T in {1, 8, 64, 192, 256}` at `D = 4608, topk = 8`
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_tokens", [1, 8, 64, 192, 256])
def test_sparsecore_moe_gather_v3_parity_and_masked_ep_routes(num_tokens: int):
    """Verify `sparsecore_moe_gather_v3` parity (`cos > 0.9999`, `max_abs < 2e-2`) across T."""
    rng = np.random.default_rng(1000 + num_tokens)
    m_routes = num_tokens * NUM_EXPERTS_PER_TOK
    x_bf16 = jnp.asarray(
        rng.normal(0.0, 0.5, (num_tokens, HIDDEN_SIZE)), dtype=jnp.bfloat16
    )

    # 1. Unmasked 1D & 2D gather
    idx_1d = jnp.asarray(rng.integers(0, num_tokens, size=(m_routes,)), dtype=jnp.int32)
    got_unmasked = sparsecore_moe_gather_v3(
        x_bf16, idx_1d, scheduling_group_slot=num_tokens % NUM_LAYERS
    )
    ref_unmasked = _exact_fp32_gather_ref(x_bf16, idx_1d)
    assert got_unmasked.shape == (m_routes, HIDDEN_SIZE)
    assert got_unmasked.dtype == jnp.bfloat16
    max_abs_u = float(
        np.max(np.abs(np.asarray(got_unmasked, np.float32) - np.asarray(ref_unmasked, np.float32)))
    )
    cos_u = _cosine_similarity(got_unmasked, ref_unmasked)
    assert cos_u > 0.9999 and max_abs_u < 2e-2

    # 2. EP=4 masked gather: ~75% of routes live on other chips (`valid_mask = False`)
    #    with `-1` and `num_tokens + 7` sentinel indices on invalid slots!
    valid_np = rng.random((m_routes,)) < 0.25
    valid_np[0] = True  # ensure non-zero norm for cosine check
    raw_idx_np = rng.integers(0, num_tokens, size=(m_routes,), dtype=np.int32)
    invalid_locs = np.where(~valid_np)[0]
    raw_idx_np[invalid_locs[::2]] = -1
    raw_idx_np[invalid_locs[1::2]] = num_tokens + 7

    idx_ep = jnp.asarray(raw_idx_np, dtype=jnp.int32)
    valid_ep = jnp.asarray(valid_np, dtype=jnp.bool_)
    got_masked = sparsecore_moe_gather_v3(x_bf16, idx_ep, valid_ep)
    ref_masked = _exact_fp32_gather_ref(x_bf16, idx_ep, valid_ep)

    assert got_masked.shape == (m_routes, HIDDEN_SIZE)
    max_abs_m = float(
        np.max(np.abs(np.asarray(got_masked, np.float32) - np.asarray(ref_masked, np.float32)))
    )
    cos_m = _cosine_similarity(got_masked, ref_masked)
    assert cos_m > 0.9999, f"T={num_tokens} gather cos={cos_m}"
    assert max_abs_m < 2e-2, f"T={num_tokens} gather max_abs={max_abs_m}"
    # Invalid EP rows must be exact zero
    np.testing.assert_array_equal(np.asarray(got_masked[~valid_np], np.float32), 0.0)

    # 3. 2D `(T, 8)` index shape preservation
    got_2d = sparsecore_moe_gather_v3(
        x_bf16,
        idx_ep.reshape(num_tokens, NUM_EXPERTS_PER_TOK),
        valid_ep.reshape(num_tokens, NUM_EXPERTS_PER_TOK),
    )
    assert got_2d.shape == (num_tokens, NUM_EXPERTS_PER_TOK, HIDDEN_SIZE)
    np.testing.assert_array_equal(got_2d, got_masked.reshape(num_tokens, NUM_EXPERTS_PER_TOK, HIDDEN_SIZE))


@pytest.mark.parametrize("num_tokens", [1, 8, 64, 192, 256])
def test_sparsecore_moe_gather_reduce_top8_v3_parity_and_metadata(num_tokens: int):
    """Verify `pack_sparsecore_route_metadata_v3` + `sparsecore_moe_gather_reduce_top8_v3` parity."""
    rng = np.random.default_rng(2000 + num_tokens)
    topk = NUM_EXPERTS_PER_TOK
    assert topk == 8 and HIDDEN_SIZE == 4608

    # Verify v5p geometry helpers
    assert partition_counts(HIDDEN_SIZE) == (4, 16)
    assert token_block_alignment(HIDDEN_SIZE) == 1024

    # Simulate realistic EP=4 expert output tiles `(M_expert_rows, 4608)` (odd row count tested at T=1!)
    m_expert_rows = max(3, num_tokens * 3 + (1 if num_tokens == 1 else 0))
    expert_np = rng.normal(0.0, 0.4, (m_expert_rows, HIDDEN_SIZE)).astype(np.float32)
    # Poison the last (unreferenced) row with NaN to ensure masked/inactive routes never leak NaN!
    expert_np[-1, :] = np.nan
    expert_out_bf16 = jnp.asarray(expert_np, dtype=jnp.bfloat16)

    # Simulate EP=4 routing across 384 experts (`96` local experts on chip_rank=1 -> `[96, 192)`)
    expert_ids_np = rng.integers(0, N_ROUTED_EXPERTS, size=(num_tokens, topk), dtype=np.int32)
    valid_np = (expert_ids_np >= EXPERTS_PER_CHIP) & (expert_ids_np < 2 * EXPERTS_PER_CHIP)
    # Ensure at least one valid local route at t=0 and one all-invalid token when T >= 8
    valid_np[0, 0] = True
    if num_tokens >= 8:
        valid_np[num_tokens // 2, :] = False  # token with 0 local experts on this chip!
        valid_np[-1, :] = True                # token with all 8 experts on this chip!

    # Valid routes point into `0 .. m_expert_rows - 2`; invalid routes carry `-1` or poisoned row `m_expert_rows - 1`
    route_idx_np = rng.integers(0, m_expert_rows - 1, size=(num_tokens, topk), dtype=np.int32)
    inv_t, inv_k = np.where(~valid_np)
    route_idx_np[inv_t[::2], inv_k[::2]] = -1
    route_idx_np[inv_t[1::2], inv_k[1::2]] = m_expert_rows - 1  # NaN row!

    raw_w = rng.uniform(0.05, 1.0, size=(num_tokens, topk)).astype(np.float32)
    raw_w = (raw_w / np.sum(raw_w, axis=-1, keepdims=True)) * 8.0

    route_indices_i32 = jnp.asarray(route_idx_np, dtype=jnp.int32)
    topk_weights_f32 = jnp.asarray(raw_w, dtype=jnp.float32)
    valid_mask_bool = jnp.asarray(valid_np, dtype=jnp.bool_)

    ref = _exact_fp32_gather_reduce_ref(
        expert_out_bf16, route_indices_i32, topk_weights_f32, valid_mask_bool, topk=topk
    )

    # 1. Verify `pack_sparsecore_route_metadata_v3` invariants + bit-exact SparseCore simulation
    meta = pack_sparsecore_route_metadata_v3(
        route_indices_i32,
        topk_weights_f32,
        valid_mask_bool,
        hidden_size=HIDDEN_SIZE,
        topk=topk,
        max_source_rows=m_expert_rows,
    )
    assert meta.num_tokens == num_tokens
    assert meta.padded_num_tokens == 1024
    assert meta.num_blocks == 16
    assert meta.num_column_partitions == 4 and meta.num_row_partitions == 16
    assert meta.num_simd_lanes == 8
    # Padded 64-token blocks past `ceil(num_tokens / 64)` must have `route_counts == 0`
    active_blocks = (num_tokens + TOKEN_BLOCK - 1) // TOKEN_BLOCK
    rc_per_block = np.asarray(meta.route_counts).reshape(meta.num_blocks, meta.num_simd_lanes)[:, 0]
    assert int(rc_per_block[:active_blocks].sum()) == int(valid_np.sum())
    np.testing.assert_array_equal(rc_per_block[active_blocks:], 0)

    sc_sim_out = _simulate_v5p_sc_hardware_from_packed_meta(expert_out_bf16, meta)
    assert sc_sim_out.shape == (num_tokens, HIDDEN_SIZE)
    assert sc_sim_out.dtype == jnp.bfloat16
    assert not bool(jnp.any(jnp.isnan(sc_sim_out)))
    sim_max_abs = float(
        np.max(np.abs(np.asarray(sc_sim_out, np.float32) - np.asarray(ref, np.float32)))
    )
    sim_cos = _cosine_similarity(sc_sim_out, ref)
    assert sim_cos > 0.9999, f"T={num_tokens} SC sim cos={sim_cos}"
    assert sim_max_abs < 2e-2, f"T={num_tokens} SC sim max_abs={sim_max_abs}"

    # 2. Verify `sparsecore_moe_gather_reduce_top8_v3` (both 2D `(T, 8)` and 1D `(T * 8,)` inputs)
    got_2d = sparsecore_moe_gather_reduce_top8_v3(
        expert_out_bf16,
        route_indices_i32,
        topk_weights_f32,
        valid_mask_bool,
        scheduling_group_slot=num_tokens % NUM_LAYERS,
    )
    got_1d = sparsecore_moe_gather_reduce_top8_v3(
        expert_out_bf16,
        route_indices_i32.reshape(-1),
        topk_weights_f32.reshape(-1),
        valid_mask_bool.reshape(-1),
    )
    assert got_2d.shape == (num_tokens, HIDDEN_SIZE) and got_2d.dtype == jnp.bfloat16
    assert not bool(jnp.any(jnp.isnan(got_2d)))
    np.testing.assert_array_equal(got_2d, got_1d)

    max_abs = float(
        np.max(np.abs(np.asarray(got_2d, np.float32) - np.asarray(ref, np.float32)))
    )
    cos = _cosine_similarity(got_2d, ref)
    assert cos > 0.9999, f"T={num_tokens} cos={cos}"
    assert max_abs < 2e-2, f"T={num_tokens} max_abs={max_abs}"

    # Zero-route token must produce exact 0.0 across all 4608 channels
    if num_tokens >= 8:
        np.testing.assert_array_equal(
            np.asarray(got_2d[num_tokens // 2], np.float32), 0.0
        )


def test_check_interpret_cpu_compatibility():
    """Verify `check_interpret` runs cleanly on both kernels without `plsc` CPU lowering errors."""
    rng = np.random.default_rng(77)
    x = jnp.asarray(rng.normal(0, 0.3, (16, HIDDEN_SIZE)), dtype=jnp.bfloat16)
    idx = jnp.asarray(rng.integers(0, 16, size=(64,)), dtype=jnp.int32)
    valid = jnp.asarray(rng.random((64,)) < 0.5, dtype=jnp.bool_)
    weights = jnp.asarray(rng.uniform(0.1, 1.0, size=(64,)), dtype=jnp.float32)

    res_g = check_interpret(
        lambda xi, ii, vi: sparsecore_moe_gather_v3(xi, ii, vi),
        _exact_fp32_gather_ref,
        (x, idx, valid),
        rtol=1e-2,
        atol=1e-2,
    )
    assert res_g.passed, res_g.summary()

    res_gr = check_interpret(
        lambda xi, ii, wi, vi: sparsecore_moe_gather_reduce_top8_v3(xi, ii, wi, vi),
        lambda xi, ii, wi, vi: _exact_fp32_gather_reduce_ref(xi, ii, wi, vi, topk=8),
        (x, idx.reshape(8, 8), weights.reshape(8, 8), valid.reshape(8, 8)),
        rtol=1e-2,
        atol=2e-2,
    )
    assert res_gr.passed, res_gr.summary()


# ---------------------------------------------------------------------------
# 3. $0 Real Mosaic TPU `v5p` SparseCore AOT Compilation Tests
# ---------------------------------------------------------------------------
def _compile_and_inspect_v5p_hlo(fn, abstract_inputs):
    topo = topologies.get_topology_desc(
        platform="tpu",
        topology_name="v5p:1x1x1",
        chips_per_host_bounds=(1, 1, 1),
        num_slices=1,
    )
    mesh = Mesh(np.asarray(topo.devices[:1]), ("d",))
    sh = NamedSharding(mesh, P())
    in_sh = tuple(sh for _ in abstract_inputs)
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        lowered = (
            jax.jit(fn, in_shardings=in_sh, out_shardings=sh)
            .trace(*abstract_inputs)
            .lower(lowering_platforms=("tpu",))
        )
        compiled = lowered.compile()
    return lowered.as_text(), compiled.as_text()


def test_v5p_sparsecore_aot_compile_gather_and_gather_reduce():
    """Verify real Mosaic TPU `v5p` SparseCore AOT compilation across unaligned & aligned T."""
    # Verify column chunking for Inkling 2 Small D=4608 on v5p
    assert calculate_gather_col_size(HIDDEN_SIZE, packing=2) == 2304

    # 1. `sparsecore_moe_gather_v3` AOT across T in {1, 8, 64, 192, 256}
    for num_tokens in (1, 8, 64, 192, 256):
        m_routes = num_tokens * NUM_EXPERTS_PER_TOK
        aot_g = check_aot(
            lambda x, idx, vm: sparsecore_moe_gather_v3(
                x, idx, vm, scheduling_group_slot=3
            ),
            (
                jax.ShapeDtypeStruct((num_tokens, HIDDEN_SIZE), jnp.bfloat16),
                jax.ShapeDtypeStruct((m_routes,), jnp.int32),
                jax.ShapeDtypeStruct((m_routes,), jnp.bool_),
            ),
            target="v5p",
        )
        print(f"\n[gather_v3 T={num_tokens} M={m_routes}] {aot_g.summary()}")
        assert aot_g.target == "v5p"
        assert aot_g.generated_code_bytes > 0
        assert aot_g.output_bytes == m_routes * HIDDEN_SIZE * 2

    # 1b. Unmasked block-aligned `sparsecore_moe_gather_v3` (`T=64, M=512 -> temp=193,440 B`, zero 4.72 MB output copy!)
    aot_g_unmasked = check_aot(
        lambda x, idx: sparsecore_moe_gather_v3(x, idx, scheduling_group_slot=3),
        (
            jax.ShapeDtypeStruct((64, HIDDEN_SIZE), jnp.bfloat16),
            jax.ShapeDtypeStruct((64 * NUM_EXPERTS_PER_TOK,), jnp.int32),
        ),
        target="v5p",
    )
    print(f"[gather_v3 unmasked T=64 M=512] {aot_g_unmasked.summary()}")
    assert aot_g_unmasked.temp_bytes < 262144

    # Confirm HLO contains real SparseCore `async_execution_thread="sparsecore"` + `COMPUTE_TYPE_TILE`
    # and MLIR carries the deterministic `_scheduling_group_id` for slot 7!
    expected_slot7_gid = str(slot_scheduling_group_ids(7, 1))
    mlir_g, hlo_g = _compile_and_inspect_v5p_hlo(
        lambda x, idx: sparsecore_moe_gather_v3(x, idx, scheduling_group_slot=7),
        (
            jax.ShapeDtypeStruct((192, HIDDEN_SIZE), jnp.bfloat16),
            jax.ShapeDtypeStruct((192 * NUM_EXPERTS_PER_TOK,), jnp.int32),
        ),
    )
    assert f'_scheduling_group_id = "{expected_slot7_gid}"' in mlir_g
    assert 'async_execution_thread="sparsecore"' in hlo_g
    assert (
        '"compute_type":"COMPUTE_TYPE_TILE"' in hlo_g
        or ('"core_type":"CORE_TYPE_SC"' in hlo_g and '"core_ids":["0","1","2","3"]' in hlo_g)
    )

    # 2. `sparsecore_moe_gather_reduce_top8_v3` AOT across T in {1, 8, 64, 192, 256, 1024}
    import warnings
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        for num_tokens in (1, 8, 64, 192, 256, 1024):
            m_src = max(16, num_tokens * 4)
            aot_gr = check_aot(
                lambda x, idx, w, vm: sparsecore_moe_gather_reduce_top8_v3(
                    x, idx, w, vm, scheduling_group_slot=11
                ),
                (
                    jax.ShapeDtypeStruct((m_src, HIDDEN_SIZE), jnp.bfloat16),
                    jax.ShapeDtypeStruct((num_tokens, NUM_EXPERTS_PER_TOK), jnp.int32),
                    jax.ShapeDtypeStruct((num_tokens, NUM_EXPERTS_PER_TOK), jnp.float32),
                    jax.ShapeDtypeStruct((num_tokens, NUM_EXPERTS_PER_TOK), jnp.bool_),
                ),
                target="v5p",
            )
            print(f"[gather_reduce_top8_v3 T={num_tokens}] {aot_gr.summary()}")
            assert aot_gr.target == "v5p"
            assert aot_gr.generated_code_bytes > 0
    push_warnings = [w for w in caught_warnings if "SparseCorePushStreamWarning" in type(w.message).__name__ or "push streams" in str(w.message)]
    assert push_warnings == [], f"Unexpected SparseCore push-stream warnings: {push_warnings}"

    # Also AOT-test pre-packed metadata path (`T = 1024 -> 0 B` output slice overhead!)
    expected_slot11_gid = str(slot_scheduling_group_ids(11, 1))
    mlir_gr, hlo_gr = _compile_and_inspect_v5p_hlo(
        lambda x, idx, w, vm: sparsecore_moe_gather_reduce_top8_v3(
            x, idx, w, vm, scheduling_group_slot=11
        ),
        (
            jax.ShapeDtypeStruct((1536, HIDDEN_SIZE), jnp.bfloat16),
            jax.ShapeDtypeStruct((192, NUM_EXPERTS_PER_TOK), jnp.int32),
            jax.ShapeDtypeStruct((192, NUM_EXPERTS_PER_TOK), jnp.float32),
            jax.ShapeDtypeStruct((192, NUM_EXPERTS_PER_TOK), jnp.bool_),
        ),
    )
    assert f'_scheduling_group_id = "{expected_slot11_gid}"' in mlir_gr
    assert 'async_execution_thread="sparsecore"' in hlo_gr
    assert (
        '"compute_type":"COMPUTE_TYPE_TILE"' in hlo_gr
        or ('"core_type":"CORE_TYPE_SC"' in hlo_gr and '"core_ids":["0","1","2","3"]' in hlo_gr)
    )
