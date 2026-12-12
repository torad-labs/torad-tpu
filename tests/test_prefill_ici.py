"""Unit tests for `prefill planning, masked operations, and collective flags` (CPU-only, fast & light)."""

from __future__ import annotations

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
from jax.experimental import topologies
from jax.sharding import Mesh, PartitionSpec as P
import numpy as np
import pytest

from torad_tpu.kernels.attention.dispatch import (
    NEG_INF,
    chunked_prefill_attention_v3,
    global_paged_attention_v3,
    quantize_kv_tokens,
    swa_ring_attention_v3,
)
from torad_tpu.kernels.moe.w4a8 import (
    choose_moe_max_tiles,
    dynamic_quantize_activations_i8,
    pack_ep_ragged_tiles,
)
from torad_tpu.models.inkling2_small.numerics import _short_conv_1d
from torad_tpu.config.platform import (
    DEFAULT_V5P_XLA_PRESET,
    LIBTPU_INIT_ARGS_ENV_VAR,
    V5P_LHS_ASYNC_COLLECTIVE_FLAGS,
    V5P_LIBTPU_PRESETS,
    V5P_PRODUCTION_LIBTPU_FLAGS,
    XLA_PRESET_ENV_VAR,
    ensure_v5p_libtpu_flags,
)
from torad_tpu.cache.paging.chunks import (
    PADDED_PREFILL_BUCKETS,
    PaddedPrefillBatch,
    build_padded_prefill_batch,
    plan_all_prefill_chunks,
    plan_next_prefill_chunk,
)
from torad_tpu.kernels.collectives.gather import all_gather_f32_i32_tp, all_gather_mixed_f32_i32_tp
from torad_tpu.kernels.primitives.prefill import (
    dspark_swa_ring_valid_mask,
    extract_last_valid_hidden,
    extract_trailing_conv_state,
    mask_padded_moe_tokens,
    scatter_global_kv_masked,
    scatter_swa_ring_masked,
)


# ---------------------------------------------------------------------------
# 1. Production `LIBTPU_INIT_ARGS` Bootstrap Tests
# ---------------------------------------------------------------------------
def test_ensure_v5p_libtpu_flags_presets_and_precedence():
    expected_flags = (
        "--xla_tpu_enable_latency_hiding_scheduler=true",
        "--xla_tpu_enable_async_collective_fusion=true",
        "--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true",
        "--xla_tpu_enable_async_collective_fusion_multiple_steps=true",
        "--xla_enable_async_all_reduce=true",
        "--xla_tpu_megacore_fusion_allow_ags=true",
        "--xla_tpu_enable_data_parallel_all_reduce_opt=true",
    )
    for flag in expected_flags:
        assert flag in V5P_PRODUCTION_LIBTPU_FLAGS
    assert "--xla_tpu_scoped_vmem_limit_kib" not in V5P_PRODUCTION_LIBTPU_FLAGS

    # Default preset ("lhs_async_v5p") on empty env
    env: dict[str, str] = {}
    out = ensure_v5p_libtpu_flags(env)
    assert out == V5P_PRODUCTION_LIBTPU_FLAGS
    assert env[LIBTPU_INIT_ARGS_ENV_VAR] == V5P_PRODUCTION_LIBTPU_FLAGS
    assert DEFAULT_V5P_XLA_PRESET == "lhs_async_v5p"

    # Existing non-empty LIBTPU_INIT_ARGS is respected unless overwrite=True
    custom = "--xla_tpu_scoped_vmem_limit_kib=32768"
    env_custom = {LIBTPU_INIT_ARGS_ENV_VAR: custom, XLA_PRESET_ENV_VAR: "vmem_48m"}
    assert ensure_v5p_libtpu_flags(env_custom) == custom
    assert env_custom[LIBTPU_INIT_ARGS_ENV_VAR] == custom

    # overwrite=True replaces existing LIBTPU_INIT_ARGS
    overwritten = ensure_v5p_libtpu_flags(env_custom, overwrite=True)
    assert overwritten == V5P_LIBTPU_PRESETS["vmem_48m"]
    assert "--xla_tpu_scoped_vmem_limit_kib=49152" in env_custom[LIBTPU_INIT_ARGS_ENV_VAR]

    # Whitespace-only LIBTPU_INIT_ARGS is treated as unset
    env_ws = {LIBTPU_INIT_ARGS_ENV_VAR: "   "}
    assert ensure_v5p_libtpu_flags(env_ws) == V5P_PRODUCTION_LIBTPU_FLAGS

    # Preset selection via TORAD_TPU_XLA_PRESET and explicit `preset` override
    env_lhs = {XLA_PRESET_ENV_VAR: "lhs_async_collectives"}
    assert ensure_v5p_libtpu_flags(env_lhs) == V5P_LHS_ASYNC_COLLECTIVE_FLAGS
    assert ensure_v5p_libtpu_flags({}, preset="vmem_48m") == V5P_LIBTPU_PRESETS["vmem_48m"]

    # Baseline preset leaves LIBTPU_INIT_ARGS empty / cleared on overwrite
    env_base = {LIBTPU_INIT_ARGS_ENV_VAR: custom}
    assert ensure_v5p_libtpu_flags(env_base, preset="baseline", overwrite=True) == ""
    assert LIBTPU_INIT_ARGS_ENV_VAR not in env_base

    with pytest.raises(ValueError, match="Unknown TPU XLA preset"):
        ensure_v5p_libtpu_flags({}, preset="nonexistent_preset")


def test_ensure_v5p_libtpu_flags_is_stdlib_only_before_jax_import():
    """Verify `platform.py` is stdlib-only and sets `LIBTPU_INIT_ARGS` before XLA backend init."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    mod_path = os.path.join(repo_root, "torad_tpu", "config", "platform.py")

    # 1) Direct module load proves `platform.py` itself imports zero `jax` / `jaxlib` / `numpy`.
    code_direct = (
        "import importlib.util, os, sys; "
        "os.environ.pop('LIBTPU_INIT_ARGS', None); "
        f"spec = importlib.util.spec_from_file_location('prefill_ici', {mod_path!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "sys.modules['prefill_ici'] = mod; "
        "spec.loader.exec_module(mod); "
        "flags = mod.ensure_v5p_libtpu_flags(); "
        "assert flags == mod.V5P_PRODUCTION_LIBTPU_FLAGS; "
        "assert os.environ['LIBTPU_INIT_ARGS'] == mod.V5P_PRODUCTION_LIBTPU_FLAGS; "
        "assert 'jax' not in sys.modules; "
        "assert 'jaxlib' not in sys.modules; "
        "assert 'numpy' not in sys.modules"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc1 = subprocess.run([sys.executable, "-c", code_direct], env=env, capture_output=True, text=True, check=False)
    assert proc1.returncode == 0, f"Direct load failed:\nSTDOUT: {proc1.stdout}\nSTDERR: {proc1.stderr}"

    # 2) Package import (`torad_tpu.config.platform`) sets `LIBTPU_INIT_ARGS`
    #    strictly before XLA/libtpu backends initialize (`backends_are_initialized() == False`).
    code_pkg = (
        "import os; "
        "os.environ.pop('LIBTPU_INIT_ARGS', None); "
        "from torad_tpu.config.platform import ensure_v5p_libtpu_flags, V5P_PRODUCTION_LIBTPU_FLAGS; "
        "flags = ensure_v5p_libtpu_flags(); "
        "assert flags == V5P_PRODUCTION_LIBTPU_FLAGS; "
        "assert os.environ['LIBTPU_INIT_ARGS'] == V5P_PRODUCTION_LIBTPU_FLAGS; "
        "import jax._src.xla_bridge as xb; "
        "assert not xb.backends_are_initialized()"
    )
    proc2 = subprocess.run([sys.executable, "-c", code_pkg], env=env, capture_output=True, text=True, check=False)
    assert proc2.returncode == 0, f"Package import failed:\nSTDOUT: {proc2.stdout}\nSTDERR: {proc2.stderr}"


# ---------------------------------------------------------------------------
# 2. Single-Collective Bitcast `(float32, int32)` TP `all_gather` Tests
# ---------------------------------------------------------------------------
def _assert_f32_bit_exact(got: jax.Array, ref: jax.Array) -> None:
    """Assert IEEE-754 bit-pattern equality (distinguishes -0.0 from +0.0, subnormals, +/-inf)."""
    got_u32 = np.asarray(jax.lax.bitcast_convert_type(got, jnp.uint32))
    ref_u32 = np.asarray(jax.lax.bitcast_convert_type(ref, jnp.uint32))
    np.testing.assert_array_equal(got_u32, ref_u32)


def test_all_gather_f32_i32_and_mixed_bit_exact_parity():
    """Verify bit-exact parity across negative floats, -0.0, -inf, subnormals, 0, and large vocab IDs."""
    # 4 simulated TP shards with extreme IEEE-754 & int32 edge values
    f0 = jnp.array(
        [
            [0.0, -0.0, float("-inf"), float("inf")],
            [NEG_INF, -1e-40, 1e-40, -123.456789],
            [30.0, -29.999998, 1e-7, -1e-7],
            [3.4028235e38, -3.4028235e38, 1.1754944e-38, -0.0],
        ],
        dtype=jnp.float32,
    )
    f1 = jnp.array(
        [
            [1.0, 0.25, 0.0, 1e-12],
            [0.99999994, -0.0, float("-inf"), 42.5],
            [-9999.5, 1e-30, 0.125, 0.875],
            [0.0, 1.0, 2.0, 3.0],
        ],
        dtype=jnp.float32,
    )
    f2 = -f0 * jnp.float32(0.5)
    i0 = jnp.array(
        [
            [0, 1, 50_303, 201_215],
            [-1, -2_147_483_648, 2_147_483_647, 199_999],
            [100_000, 150_912, 201_214, 0],
            [42, -42, 65_536, 131_072],
        ],
        dtype=jnp.int32,
    )
    i1 = jnp.array(
        [
            [201_215, 0, 17, 199_888],
            [7, 8, 9, 10],
            [-2_147_483_648, 2_147_483_647, -1, 0],
            [50_304, 100_608, 150_912, 201_215],
        ],
        dtype=jnp.int32,
    )

    # 1) Pair helper across both tiled=False and tiled=True, and multiple axes (using 2D per-shard `(2, 4)`)
    f0_2d = f0.reshape(4, 2, 2)
    i0_2d = i0.reshape(4, 2, 2)
    for tiled in (False, True):
        axes = (-1, 0, -2) if tiled else (-1, 0, 1, -2)
        for axis in axes:
            fn_got = jax.jit(
                jax.vmap(
                    lambda a, b: all_gather_f32_i32_tp(a, b, axis_name="tp", axis=axis, tiled=tiled),
                    axis_name="tp",
                )
            )
            fn_ref = jax.jit(
                jax.vmap(
                    lambda a, b: (
                        jax.lax.all_gather(a, axis_name="tp", axis=axis, tiled=tiled),
                        jax.lax.all_gather(b, axis_name="tp", axis=axis, tiled=tiled),
                    ),
                    axis_name="tp",
                )
            )
            got_f, got_i = fn_got(f0_2d, i0_2d)
            ref_f, ref_i = fn_ref(f0_2d, i0_2d)
            assert got_f.dtype == jnp.float32 and got_i.dtype == jnp.int32
            assert got_f.shape == ref_f.shape and got_i.shape == ref_i.shape
            _assert_f32_bit_exact(got_f, ref_f)
            np.testing.assert_array_equal(np.asarray(got_i), np.asarray(ref_i))

    # 2) Mixed (3 f32, 2 i32) matching `_sharded_softmax_and_gumbel_sample` (greedy_tok=None)
    fn_mix = jax.jit(
        jax.vmap(
            lambda a, b, c, x, y: all_gather_mixed_f32_i32_tp(
                [a, b, c], [x, y], axis_name="tp", axis=-1, tiled=False
            ),
            axis_name="tp",
        )
    )
    (gf0, gf1, gf2), (gi0, gi1) = fn_mix(f0, f1, f2, i0, i1)
    for got_f, src_f in ((gf0, f0), (gf1, f1), (gf2, f2)):
        ref_f = jax.vmap(lambda z: jax.lax.all_gather(z, axis_name="tp", axis=-1), axis_name="tp")(src_f)
        _assert_f32_bit_exact(got_f, ref_f)
    for got_i, src_i in ((gi0, i0), (gi1, i1)):
        ref_i = jax.vmap(lambda z: jax.lax.all_gather(z, axis_name="tp", axis=-1), axis_name="tp")(src_i)
        np.testing.assert_array_equal(np.asarray(got_i), np.asarray(ref_i))

    # 3) 3D top-64 candidate shape `(B=2, Q=8, K=64)` tiled=True matching `_target_forward_core`
    rng = np.random.default_rng(7)
    tv_loc = jnp.asarray(rng.normal(0.0, 4.0, (4, 2, 8, 64)), dtype=jnp.float32)
    ti_loc = jnp.asarray(rng.integers(0, 201_216, (4, 2, 8, 64)), dtype=jnp.int32)
    got_tv, got_ti = jax.jit(
        jax.vmap(
            lambda v, idx: all_gather_f32_i32_tp(v, idx, axis_name="tp", axis=-1, tiled=True),
            axis_name="tp",
        )
    )(tv_loc, ti_loc)
    ref_tv = jax.vmap(
        lambda v: jax.lax.all_gather(v, axis_name="tp", axis=-1, tiled=True), axis_name="tp"
    )(tv_loc)
    ref_ti = jax.vmap(
        lambda idx: jax.lax.all_gather(idx, axis_name="tp", axis=-1, tiled=True), axis_name="tp"
    )(ti_loc)
    assert got_tv.shape == (4, 2, 8, 256)
    _assert_f32_bit_exact(got_tv, ref_tv)
    np.testing.assert_array_equal(np.asarray(got_ti), np.asarray(ref_ti))

    # 4) Validation guards
    with pytest.raises(TypeError, match="float32"):
        all_gather_mixed_f32_i32_tp([f0.astype(jnp.bfloat16)], [i0])
    with pytest.raises(TypeError, match="int32"):
        all_gather_mixed_f32_i32_tp([f0], [i0.astype(jnp.int16)])
    with pytest.raises(ValueError, match="shape"):
        all_gather_mixed_f32_i32_tp([f0], [i0[:, :2]])


def test_all_gather_mixed_emits_single_collective_in_4chip_v5p_hlo():
    """Verify virtual 4-chip `v5p:2x2x1` `shard_map` lowers `(3 f32 + 2 i32)` to ONE `all_gather`."""
    try:
        topo = topologies.get_topology_desc(
            platform="tpu",
            topology_name="v5p:2x2x1",
            chips_per_host_bounds=(2, 2, 1),
            num_slices=1,
        )
    except RuntimeError as exc:
        if "TPU" in str(exc) or "not installed" in str(exc):
            pytest.skip(str(exc))
        raise
    mesh = Mesh(np.asarray(topo.devices[:4]), ("tp",))

    def _per_chip(f_a, f_b, f_c, i_a, i_b):
        (ga, gb, gc), (gia, gib) = all_gather_mixed_f32_i32_tp(
            [f_a[0], f_b[0], f_c[0]],
            [i_a[0], i_b[0]],
            axis_name="tp",
            axis=-1,
            tiled=False,
        )
        return ga + gb + gc, gia + gib

    sharded = jax.shard_map(
        _per_chip,
        mesh=mesh,
        in_specs=(P("tp"), P("tp"), P("tp"), P("tp"), P("tp")),
        out_specs=(P(), P()),
        check_vma=False,
    )
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh):
        lowered = jax.jit(sharded).trace(
            jax.ShapeDtypeStruct((4, 16), jnp.float32),
            jax.ShapeDtypeStruct((4, 16), jnp.float32),
            jax.ShapeDtypeStruct((4, 16), jnp.float32),
            jax.ShapeDtypeStruct((4, 16), jnp.int32),
            jax.ShapeDtypeStruct((4, 16), jnp.int32),
        ).lower()
        hlo_txt = lowered.as_text()

    ag_ops = [
        ln for ln in hlo_txt.splitlines()
        if "stablehlo.all_gather" in ln or "all-gather(" in ln
    ]
    assert len(ag_ops) == 1, f"Expected exactly 1 all_gather op in StableHLO, found {len(ag_ops)}:\n{hlo_txt}"


# ---------------------------------------------------------------------------
# 3. Single-Pass Padded Chunked Prefill Planner & Batch Builder Tests
# ---------------------------------------------------------------------------
def test_plan_next_prefill_chunk_counts_and_page_boundaries():
    # Single-pass tails (previously 16 and 7 full 48-layer passes!)
    assert plan_all_prefill_chunks(0, 511) == [(511, 512)]
    assert plan_all_prefill_chunks(0, 45) == [(45, 64)]
    assert plan_all_prefill_chunks(0, 1023) == [(1023, 1024)]
    assert plan_all_prefill_chunks(0, 1) == [(1, 16)]

    # 2500 tokens: 2 steps (`2048` 2-page step + `452 -> 512` padded tail)
    steps_2500 = plan_all_prefill_chunks(0, 2500)
    assert len(steps_2500) == 2
    assert steps_2500 == [(2048, 2048), (452, 512)]

    # 1500 tokens: preserves `1024` boundary for V3PagePrefixCache when aligned, or 1 step when unaligned
    assert plan_all_prefill_chunks(0, 1500, align_to_page_boundary=True) == [(1024, 1024), (476, 512)]
    assert plan_all_prefill_chunks(0, 1500, align_to_page_boundary=False) == [(1500, 2048)]

    # Unaligned start (`pos = 300`) snaps onto `1024`, then `2048`, then `2500`
    steps_unaligned = plan_all_prefill_chunks(300, 2500, align_to_page_boundary=True)
    assert steps_unaligned == [(724, 1024), (1024, 1024), (452, 512)]

    # Exhaustive invariant sweep across lengths and starting offsets
    interesting_totals = list(range(1, 4200, 37)) + [
        15, 16, 17, 63, 64, 65, 255, 256, 257, 511, 512, 513,
        1023, 1024, 1025, 2047, 2048, 2049, 2500, 3071, 3072, 3073, 4095, 4096, 4097,
    ]
    for total in interesting_totals:
        for start in (0, min(137, total - 1)):
            steps = plan_all_prefill_chunks(start, total, align_to_page_boundary=True)
            cur = start
            visited_positions: set[int] = {cur}
            for nv, pc in steps:
                assert 1 <= nv <= pc
                assert pc in PADDED_PREFILL_BUCKETS
                nxt = cur + nv
                # No step may jump across a `k * 1024` boundary and land on a non-page-aligned offset!
                if (cur // 1024) != (nxt // 1024) and nxt < total:
                    assert nxt % 1024 == 0, f"Straddled 1024 boundary: start={start}, total={total}, {cur}->{nxt}"
                cur = nxt
                visited_positions.add(cur)
            assert cur == total
            # Final full-page boundary (used by V3PagePrefixCache snapshot) is ALWAYS visited!
            last_full_end = ((total - 1) // 1024) * 1024
            if last_full_end > start:
                assert last_full_end in visited_positions


def test_build_padded_prefill_batch_and_zero_moe_expert_activation():
    # Edge case: `pos = 1000, n_valid = 24, padded_chunk = 64` with ONLY 1 page in `page_table`!
    prompt = list(range(10, 10 + 1024))
    batch = build_padded_prefill_batch(prompt, pos=1000, n_valid=24, padded_chunk=64, page_table=[7])
    assert isinstance(batch, PaddedPrefillBatch)
    tok_ids, q_positions, valid_tok_mask, n_valid_arr, seq_lens, write_phys, write_offs = batch

    assert tok_ids.shape == (1, 64) and tok_ids.dtype == np.int32
    assert np.array_equal(tok_ids[0, :24], np.arange(1010, 1034, dtype=np.int32))
    assert np.all(tok_ids[0, 24:] == 0)
    assert np.array_equal(q_positions, np.arange(1000, 1064, dtype=np.int32)[None, :])
    assert np.array_equal(valid_tok_mask, (np.arange(64) < 24)[None, :])
    assert np.array_equal(n_valid_arr, np.array([24], dtype=np.int32))
    assert np.array_equal(seq_lens, np.array([1024], dtype=np.int32))
    assert np.all(write_phys == 7)
    assert np.array_equal(write_offs[0, :24], np.arange(1000, 1024, dtype=np.int32))

    # Prove padded tokens `j >= n_valid` activate ZERO MoE expert tiles in `pack_ep_ragged_tiles`!
    rng = np.random.default_rng(123)
    n_valid, padded_chunk, d_dim = 45, 64, 128
    x_ffn = jnp.asarray(rng.normal(0.0, 1.0, (1, padded_chunk, d_dim)), dtype=jnp.bfloat16)
    valid_batch = jnp.array([True], dtype=jnp.bool_)
    v_mask = jnp.asarray((np.arange(padded_chunk) < n_valid)[None, :])

    x_masked, valid_tok_flat = mask_padded_moe_tokens(x_ffn, valid_batch, v_mask)
    np.testing.assert_array_equal(np.asarray(x_masked[0, n_valid:]), np.zeros((19, d_dim), dtype=np.float32))

    topk_ids = jnp.asarray(rng.integers(0, 96, (padded_chunk, 8)), dtype=jnp.int32)
    raw_w = jnp.asarray(rng.uniform(0.05, 0.5, (padded_chunk, 8)), dtype=jnp.float32)
    topk_w = jnp.where(valid_tok_flat[:, None], raw_w, 0.0)

    max_tiles = choose_moe_max_tiles(padded_chunk, 8, 96)
    x_i8, x_sc = dynamic_quantize_activations_i8(x_masked.reshape(padded_chunk, d_dim))
    _, _, tile_rw, _, tile_tok_idx, tile_valid = pack_ep_ragged_tiles(
        x_i8, x_sc, topk_ids, topk_w, chip_rank=0, experts_per_chip=96, max_tiles=max_tiles
    )
    active_tok_indices = np.asarray(tile_tok_idx)[np.asarray(tile_valid)]
    assert active_tok_indices.size == n_valid * 8
    assert np.all(active_tok_indices < n_valid), f"Padded token routed to MoE: {active_tok_indices}"
    np.testing.assert_array_equal(np.asarray(tile_rw)[~np.asarray(tile_valid)], 0.0)


# ---------------------------------------------------------------------------
# 4. Bit-for-Bit Parity: ShortConv, SWA Ring, & Causal Attention vs Q=1 Sequential Steps
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("use_dyn_taps", [False, True])
@pytest.mark.parametrize("n_valid,padded_chunk", [(1, 16), (45, 64), (511, 512)])
def test_padded_short_conv_and_trailing_state_bit_exact_vs_q1(
    use_dyn_taps: bool, n_valid: int, padded_chunk: int
):
    rng = np.random.default_rng(1000 + n_valid + int(use_dyn_taps))
    h_kv, hd = 2, 16
    chans = h_kv * hd
    past0 = jnp.asarray(rng.normal(0.0, 0.5, (1, 3, chans)), dtype=jnp.bfloat16)
    w_static = jnp.asarray(rng.normal(0.0, 0.3, (chans, 4)), dtype=jnp.float32)

    x_real = jnp.asarray(rng.normal(0.0, 0.7, (1, n_valid, chans)), dtype=jnp.bfloat16)
    # Fill padded tail `[n_valid : padded_chunk]` with wild noise to prove zero leakage!
    x_noise = jnp.asarray(rng.normal(0.0, 50.0, (1, padded_chunk - n_valid, chans)), dtype=jnp.bfloat16)
    x_pad = jnp.concatenate([x_real, x_noise], axis=1)

    if use_dyn_taps:
        dt_real = jnp.asarray(rng.normal(0.0, 0.4, (1, n_valid, h_kv, 4)), dtype=jnp.bfloat16)
        dt_noise = jnp.asarray(rng.normal(0.0, 20.0, (1, padded_chunk - n_valid, h_kv, 4)), dtype=jnp.bfloat16)
        dt_pad = jnp.concatenate([dt_real, dt_noise], axis=1)
    else:
        dt_real = None
        dt_pad = None

    # 1) Single padded pass
    out_pad, win_pad = _short_conv_1d(x_pad, past0, w_static, dt_pad)
    trailing_pad = extract_trailing_conv_state(win_pad, jnp.array([n_valid], dtype=jnp.int32))
    last_hid_pad = extract_last_valid_hidden(out_pad, jnp.array([n_valid], dtype=jnp.int32))

    # Also verify 4D stacked `(L=4, B=1, 3+Q, C)` slice in `extract_trailing_conv_state`
    win_4d = jnp.stack([win_pad, win_pad * jnp.bfloat16(2.0), -win_pad, win_pad + jnp.bfloat16(1.0)], axis=0)
    trailing_4d = extract_trailing_conv_state(win_4d, jnp.array([n_valid], dtype=jnp.int32))
    assert trailing_4d.shape == (4, 1, 3, chans)
    np.testing.assert_array_equal(np.asarray(trailing_4d[0]), np.asarray(trailing_pad))

    # 2) Sequential Q=1 ground truth
    cur_past = past0
    q1_outs = []
    for t in range(n_valid):
        dt_t = dt_real[:, t : t + 1] if dt_real is not None else None
        y_t, w_t = _short_conv_1d(x_real[:, t : t + 1], cur_past, w_static, dt_t)
        cur_past = w_t[:, 1:4, :]
        q1_outs.append(y_t)
    out_seq = jnp.concatenate(q1_outs, axis=1)

    np.testing.assert_array_equal(np.asarray(out_pad[:, :n_valid, :]), np.asarray(out_seq))
    np.testing.assert_array_equal(np.asarray(trailing_pad), np.asarray(cur_past))
    np.testing.assert_array_equal(np.asarray(last_hid_pad), np.asarray(out_seq[:, -1:, :]))


def test_extract_trailing_conv_and_last_hidden_batched():
    """Verify per-row `jax.vmap` dynamic slicing when `B > 1` with distinct `n_valid` per row."""
    rng = np.random.default_rng(42)
    layers, bsz, q_len, chans = 3, 4, 16, 8
    win = jnp.asarray(rng.normal(0.0, 1.0, (layers, bsz, 3 + q_len, chans)), dtype=jnp.bfloat16)
    hid = jnp.asarray(rng.normal(0.0, 1.0, (layers, bsz, q_len, chans)), dtype=jnp.bfloat16)
    n_valid = jnp.array([1, 5, 11, 16], dtype=jnp.int32)

    got_conv = extract_trailing_conv_state(win, n_valid)
    got_last = extract_last_valid_hidden(hid, n_valid)
    assert got_conv.shape == (layers, bsz, 3, chans)
    assert got_last.shape == (layers, bsz, 1, chans)
    for b, nv in enumerate([1, 5, 11, 16]):
        np.testing.assert_array_equal(np.asarray(got_conv[:, b]), np.asarray(win[:, b, nv : nv + 3]))
        np.testing.assert_array_equal(np.asarray(got_last[:, b]), np.asarray(hid[:, b, nv - 1 : nv]))


@pytest.mark.parametrize(
    "start_pos,n_valid,padded_chunk",
    [
        (0, 45, 64),
        (700, 511, 512),     # Wraps across 1024 SWA ring boundary (`700 .. 1210`)
        (0, 600, 2048),      # `padded_chunk = 2048` with `n_valid < 1024` (preserves prior ring slots!)
        (200, 1500, 2048),   # `padded_chunk = 2048` with `n_valid = 1500` (scatters trailing 1024 `[676..1699]`)
        (0, 2048, 2048),     # `padded_chunk = 2048` with `n_valid = 2048` (scatters `[1024..2047]`)
    ],
)
def test_padded_swa_and_global_prefill_parity_vs_sequential_q1(
    start_pos: int, n_valid: int, padded_chunk: int
):
    """Verify bit-exact SWA ring, Global KV pages, ShortConv state, & attention parity up to Q=2048."""
    rng = np.random.default_rng(5000 + start_pos + n_valid + padded_chunk)
    h_q, h_kv, head_dim, d_rel = 12, 2, 32, 16
    chans_kv = h_kv * head_dim
    ring_size = 1024
    page_size = 1024
    n_swa_layers = 2
    n_glob_layers = 2
    max_slots = 2
    slot_id = 1

    total_len = start_pos + n_valid
    num_pages = (total_len + page_size - 1) // page_size + 1
    page_table = list(range(num_pages - 1, -1, -1))[: (total_len + page_size - 1) // page_size]

    # Seed realistic prior history `[0 .. start_pos)` identically in both SWA ring & Global KV pages
    swa_kr0 = jnp.zeros((n_swa_layers, max_slots, h_kv, ring_size, head_dim), dtype=jnp.int8)
    swa_vr0 = jnp.zeros((n_swa_layers, max_slots, h_kv, ring_size, head_dim), dtype=jnp.int8)
    swa_ks0 = jnp.ones((n_swa_layers, max_slots, h_kv, ring_size), dtype=jnp.bfloat16)
    swa_vs0 = jnp.ones((n_swa_layers, max_slots, h_kv, ring_size), dtype=jnp.bfloat16)
    swa_rp0 = jnp.full((max_slots, ring_size), -1, dtype=jnp.int32)

    g_kp0 = jnp.zeros((n_glob_layers, num_pages, h_kv, page_size, head_dim), dtype=jnp.int8)
    g_vp0 = jnp.zeros((n_glob_layers, num_pages, h_kv, page_size, head_dim), dtype=jnp.int8)
    g_ks0 = jnp.ones((n_glob_layers, num_pages, h_kv, 8, page_size), dtype=jnp.bfloat16)
    g_vs0 = jnp.ones((n_glob_layers, num_pages, h_kv, 8, page_size), dtype=jnp.bfloat16)

    if start_pos > 0:
        hist_k = jnp.asarray(rng.normal(0.0, 0.6, (n_swa_layers, 1, start_pos, h_kv, head_dim)), dtype=jnp.bfloat16)
        hist_v = jnp.asarray(rng.normal(0.0, 0.6, (n_swa_layers, 1, start_pos, h_kv, head_dim)), dtype=jnp.bfloat16)
        hkq, hksc, hvq, hvsc = quantize_kv_tokens(hist_k, hist_v, dtype=jnp.int8)
        hist_pos = jnp.arange(start_pos, dtype=jnp.int32)[None, :]
        hist_mask = jnp.ones((1, start_pos), dtype=jnp.bool_)
        swa_kr0, swa_vr0, swa_ks0, swa_vs0, swa_rp0 = scatter_swa_ring_masked(
            swa_kr0, swa_vr0, swa_ks0, swa_vs0, swa_rp0,
            hkq.transpose(0, 1, 3, 2, 4),
            hvq.transpose(0, 1, 3, 2, 4),
            hksc.transpose(0, 1, 3, 2),
            hvsc.transpose(0, 1, 3, 2),
            jnp.array([slot_id], dtype=jnp.int32),
            hist_pos,
            hist_mask,
            ring_size=ring_size,
        )
        gk_h = jnp.asarray(rng.normal(0.0, 0.6, (n_glob_layers, start_pos, h_kv, head_dim)), dtype=jnp.bfloat16)
        gv_h = jnp.asarray(rng.normal(0.0, 0.6, (n_glob_layers, start_pos, h_kv, head_dim)), dtype=jnp.bfloat16)
        gkq_h, gksc_h, gvq_h, gvsc_h = quantize_kv_tokens(gk_h, gv_h, dtype=jnp.int8)
        h_phys = jnp.asarray([page_table[p // page_size] for p in range(start_pos)], dtype=jnp.int32)[None, :]
        h_offs = jnp.asarray([p % page_size for p in range(start_pos)], dtype=jnp.int32)[None, :]
        g_kp0, g_vp0, g_ks0, g_vs0 = scatter_global_kv_masked(
            g_kp0, g_vp0, g_ks0, g_vs0, gkq_h, gvq_h, gksc_h, gvsc_h, h_phys, h_offs, hist_mask
        )

    # Real token projections `[0 .. n_valid)` + two distinct random fills on padded tail `[n_valid .. padded_chunk)`
    k_in_real = jnp.asarray(rng.normal(0.0, 0.5, (1, n_valid, chans_kv)), dtype=jnp.bfloat16)
    v_in_real = jnp.asarray(rng.normal(0.0, 0.5, (1, n_valid, chans_kv)), dtype=jnp.bfloat16)
    q_real = jnp.asarray(rng.normal(0.0, 0.5, (1, n_valid, h_q, head_dim)), dtype=jnp.bfloat16)
    r_real = jnp.asarray(rng.normal(0.0, 0.5, (1, n_valid, h_q, d_rel)), dtype=jnp.bfloat16)
    sinks_real = jnp.asarray(rng.normal(-1.0, 0.5, (1, n_valid, h_q)), dtype=jnp.bfloat16)
    rel_bias_w = jnp.asarray(rng.normal(0.0, 0.2, (1024, d_rel)), dtype=jnp.bfloat16)
    w_k_conv = jnp.asarray(rng.normal(0.0, 0.25, (chans_kv, 4)), dtype=jnp.float32)
    w_v_conv = jnp.asarray(rng.normal(0.0, 0.25, (chans_kv, 4)), dtype=jnp.float32)
    past_k0 = jnp.asarray(rng.normal(0.0, 0.5, (1, 3, chans_kv)), dtype=jnp.bfloat16)
    past_v0 = jnp.asarray(rng.normal(0.0, 0.5, (1, 3, chans_kv)), dtype=jnp.bfloat16)

    pad_len = padded_chunk - n_valid

    def _run_single_padded_pass(noise_seed: int):
        nrng = np.random.default_rng(noise_seed)
        if pad_len > 0:
            k_in_p = jnp.concatenate(
                [k_in_real, jnp.asarray(nrng.normal(0, 30.0, (1, pad_len, chans_kv)), dtype=jnp.bfloat16)], axis=1
            )
            v_in_p = jnp.concatenate(
                [v_in_real, jnp.asarray(nrng.normal(0, 30.0, (1, pad_len, chans_kv)), dtype=jnp.bfloat16)], axis=1
            )
            q_p = jnp.concatenate(
                [q_real, jnp.asarray(nrng.normal(0, 30.0, (1, pad_len, h_q, head_dim)), dtype=jnp.bfloat16)], axis=1
            )
            r_p = jnp.concatenate(
                [r_real, jnp.asarray(nrng.normal(0, 30.0, (1, pad_len, h_q, d_rel)), dtype=jnp.bfloat16)], axis=1
            )
            sinks_p = jnp.concatenate(
                [sinks_real, jnp.asarray(nrng.normal(0, 10.0, (1, pad_len, h_q)), dtype=jnp.bfloat16)], axis=1
            )
        else:
            k_in_p, v_in_p, q_p, r_p, sinks_p = k_in_real, v_in_real, q_real, r_real, sinks_real

        batch = build_padded_prefill_batch(
            list(range(total_len)),
            pos=start_pos,
            n_valid=n_valid,
            padded_chunk=padded_chunk,
            page_table=page_table,
            page_size=page_size,
        )
        qpos_j = jnp.asarray(batch.q_positions)
        vmask_j = jnp.asarray(batch.valid_tok_mask)
        nv_j = jnp.asarray(batch.n_valid_arr)

        k_c, k_win = _short_conv_1d(k_in_p, past_k0, w_k_conv, None)
        v_c, v_win = _short_conv_1d(v_in_p, past_v0, w_v_conv, None)
        next_pk = extract_trailing_conv_state(k_win, nv_j)
        next_pv = extract_trailing_conv_state(v_win, nv_j)

        k_h = k_c.reshape(1, padded_chunk, h_kv, head_dim)
        v_h = v_c.reshape(1, padded_chunk, h_kv, head_dim)
        kq, ksc, vq, vsc = quantize_kv_tokens(k_h, v_h, dtype=jnp.int8)
        k_new_q = kq.astype(jnp.bfloat16) * ksc.astype(jnp.bfloat16)[..., None]
        v_new_q = vq.astype(jnp.bfloat16) * vsc.astype(jnp.bfloat16)[..., None]

        swa_out = swa_ring_attention_v3(
            q_p, r_p, sinks_p, rel_bias_w,
            swa_kr0[0, slot_id : slot_id + 1],
            swa_vr0[0, slot_id : slot_id + 1],
            swa_ks0[0, slot_id : slot_id + 1],
            swa_vs0[0, slot_id : slot_id + 1],
            swa_rp0[slot_id : slot_id + 1],
            qpos_j,
            k_new=k_new_q,
            v_new=v_new_q,
        )
        glob_out = chunked_prefill_attention_v3(
            q_p[0], r_p[0], sinks_p[0], rel_bias_w,
            k_new_q[0], v_new_q[0],
            g_kp0, g_vp0, g_ks0, g_vs0,
            jnp.asarray(page_table, dtype=jnp.int32),
            qpos_j[0, 0],
            is_swa=False,
            layer_idx=0,
            use_pallas=False,
        )[None, ...]

        kq_40 = jnp.broadcast_to(kq.transpose(0, 2, 1, 3)[None, ...], (n_swa_layers, 1, h_kv, padded_chunk, head_dim))
        vq_40 = jnp.broadcast_to(vq.transpose(0, 2, 1, 3)[None, ...], (n_swa_layers, 1, h_kv, padded_chunk, head_dim))
        ks_40 = jnp.broadcast_to(ksc.transpose(0, 2, 1)[None, ...], (n_swa_layers, 1, h_kv, padded_chunk))
        vs_40 = jnp.broadcast_to(vsc.transpose(0, 2, 1)[None, ...], (n_swa_layers, 1, h_kv, padded_chunk))
        n_kr, n_vr, n_ks, n_vs, n_rp = scatter_swa_ring_masked(
            swa_kr0, swa_vr0, swa_ks0, swa_vs0, swa_rp0,
            kq_40, vq_40, ks_40, vs_40,
            jnp.array([slot_id], dtype=jnp.int32),
            qpos_j,
            vmask_j,
            ring_size=ring_size,
        )

        gkq_all = jnp.broadcast_to(kq, (n_glob_layers, padded_chunk, h_kv, head_dim))
        gvq_all = jnp.broadcast_to(vq, (n_glob_layers, padded_chunk, h_kv, head_dim))
        gksc_all = jnp.broadcast_to(ksc, (n_glob_layers, padded_chunk, h_kv))
        gvsc_all = jnp.broadcast_to(vsc, (n_glob_layers, padded_chunk, h_kv))
        n_gkp, n_gvp, n_gks, n_gvs = scatter_global_kv_masked(
            g_kp0, g_vp0, g_ks0, g_vs0,
            gkq_all, gvq_all, gksc_all, gvsc_all,
            jnp.asarray(batch.write_phys),
            jnp.asarray(batch.write_offs),
            vmask_j,
        )
        return (
            swa_out[:, :n_valid],
            glob_out[:, :n_valid],
            next_pk,
            next_pv,
            (n_kr, n_vr, n_ks, n_vs, n_rp),
            (n_gkp, n_gvp, n_gks, n_gvs),
        )

    swa_a, glob_a, pk_a, pv_a, swa_state_a, glob_state_a = _run_single_padded_pass(9001)
    swa_b, glob_b, pk_b, pv_b, swa_state_b, glob_state_b = _run_single_padded_pass(9002)

    # 1) ZERO leakage from padded tail (`j >= n_valid`): two completely different random tail fills
    #    produce BIT-FOR-BIT IDENTICAL outputs and states!
    np.testing.assert_array_equal(np.asarray(swa_a), np.asarray(swa_b))
    np.testing.assert_array_equal(np.asarray(glob_a), np.asarray(glob_b))
    np.testing.assert_array_equal(np.asarray(pk_a), np.asarray(pk_b))
    np.testing.assert_array_equal(np.asarray(pv_a), np.asarray(pv_b))
    for ta, tb in zip(swa_state_a, swa_state_b):
        np.testing.assert_array_equal(np.asarray(ta), np.asarray(tb))
    for ta, tb in zip(glob_state_a, glob_state_b):
        np.testing.assert_array_equal(np.asarray(ta), np.asarray(tb))

    # 2) Compare against sequential Q=1 steps (1 token at a time!)
    @jax.jit
    def _q1_step(carry, step_in):
        pk, pv, kr, vr, ks, vs, rp, gkp, gvp, gks, gvs = carry
        t_pos, wp_t, wo_t, ki_t, vi_t, q_t, r_t, s_t = step_in

        kc_t, kw_t = _short_conv_1d(ki_t[None, None, :], pk, w_k_conv, None)
        vc_t, vw_t = _short_conv_1d(vi_t[None, None, :], pv, w_v_conv, None)
        pk_next = kw_t[:, 1:4, :]
        pv_next = vw_t[:, 1:4, :]

        kh_t = kc_t.reshape(1, 1, h_kv, head_dim)
        vh_t = vc_t.reshape(1, 1, h_kv, head_dim)
        kq_t, ksc_t, vq_t, vsc_t = quantize_kv_tokens(kh_t, vh_t, dtype=jnp.int8)
        kn_q = kq_t.astype(jnp.bfloat16) * ksc_t.astype(jnp.bfloat16)[..., None]
        vn_q = vq_t.astype(jnp.bfloat16) * vsc_t.astype(jnp.bfloat16)[..., None]

        qpos_1 = t_pos.reshape(1, 1)
        swa_y = swa_ring_attention_v3(
            q_t[None, None], r_t[None, None], s_t[None, None], rel_bias_w,
            kr[0, slot_id : slot_id + 1],
            vr[0, slot_id : slot_id + 1],
            ks[0, slot_id : slot_id + 1],
            vs[0, slot_id : slot_id + 1],
            rp[slot_id : slot_id + 1],
            qpos_1,
            k_new=kn_q,
            v_new=vn_q,
        )[0, 0]

        glob_y = global_paged_attention_v3(
            q_t[None, None], r_t[None, None], s_t[None, None], rel_bias_w,
            gkp, gvp, gks, gvs,
            jnp.asarray(page_table, dtype=jnp.int32)[None, :],
            qpos_1,
            (t_pos + 1).reshape(1),
            k_new=kn_q,
            v_new=vn_q,
            layer_idx=0,
            use_pallas=False,
        )[0, 0]

        kq_s = jnp.broadcast_to(kq_t.transpose(0, 2, 1, 3)[None, ...], (n_swa_layers, 1, h_kv, 1, head_dim))
        vq_s = jnp.broadcast_to(vq_t.transpose(0, 2, 1, 3)[None, ...], (n_swa_layers, 1, h_kv, 1, head_dim))
        ks_s = jnp.broadcast_to(ksc_t.transpose(0, 2, 1)[None, ...], (n_swa_layers, 1, h_kv, 1))
        vs_s = jnp.broadcast_to(vsc_t.transpose(0, 2, 1)[None, ...], (n_swa_layers, 1, h_kv, 1))
        kr, vr, ks, vs, rp = scatter_swa_ring_masked(
            kr, vr, ks, vs, rp,
            kq_s, vq_s, ks_s, vs_s,
            jnp.array([slot_id], dtype=jnp.int32),
            qpos_1,
            jnp.ones((1, 1), dtype=jnp.bool_),
            ring_size=ring_size,
        )
        gkp, gvp, gks, gvs = scatter_global_kv_masked(
            gkp, gvp, gks, gvs,
            jnp.broadcast_to(kq_t, (n_glob_layers, 1, h_kv, head_dim)),
            jnp.broadcast_to(vq_t, (n_glob_layers, 1, h_kv, head_dim)),
            jnp.broadcast_to(ksc_t, (n_glob_layers, 1, h_kv)),
            jnp.broadcast_to(vsc_t, (n_glob_layers, 1, h_kv)),
            wp_t.reshape(1, 1),
            wo_t.reshape(1, 1),
            jnp.ones((1, 1), dtype=jnp.bool_),
        )
        return (pk_next, pv_next, kr, vr, ks, vs, rp, gkp, gvp, gks, gvs), (swa_y, glob_y)

    t_positions = jnp.arange(start_pos, start_pos + n_valid, dtype=jnp.int32)
    wp_seq = jnp.asarray([page_table[p // page_size] for p in range(start_pos, start_pos + n_valid)], dtype=jnp.int32)
    wo_seq = jnp.asarray([p % page_size for p in range(start_pos, start_pos + n_valid)], dtype=jnp.int32)

    final_carry, (swa_seq, glob_seq) = jax.lax.scan(
        _q1_step,
        (past_k0, past_v0, swa_kr0, swa_vr0, swa_ks0, swa_vs0, swa_rp0, g_kp0, g_vp0, g_ks0, g_vs0),
        (t_positions, wp_seq, wo_seq, k_in_real[0], v_in_real[0], q_real[0], r_real[0], sinks_real[0]),
    )
    pk_seq, pv_seq, kr_seq, vr_seq, ks_seq, vs_seq, rp_seq, gkp_seq, gvp_seq, gks_seq, gvs_seq = final_carry

    # EVERY recurrent state tensor (ShortConv trailing 3, SWA 1024-slot ring, Global KV pages, untouched slot 0)
    # is 100% BIT-FOR-BIT IDENTICAL to `n_valid` sequential 1-token steps!
    np.testing.assert_array_equal(np.asarray(pk_a), np.asarray(pk_seq))
    np.testing.assert_array_equal(np.asarray(pv_a), np.asarray(pv_seq))
    np.testing.assert_array_equal(np.asarray(swa_state_a[0]), np.asarray(kr_seq))
    np.testing.assert_array_equal(np.asarray(swa_state_a[1]), np.asarray(vr_seq))
    np.testing.assert_array_equal(np.asarray(swa_state_a[2]), np.asarray(ks_seq))
    np.testing.assert_array_equal(np.asarray(swa_state_a[3]), np.asarray(vs_seq))
    np.testing.assert_array_equal(np.asarray(swa_state_a[4]), np.asarray(rp_seq))
    np.testing.assert_array_equal(np.asarray(glob_state_a[0]), np.asarray(gkp_seq))
    np.testing.assert_array_equal(np.asarray(glob_state_a[1]), np.asarray(gvp_seq))
    np.testing.assert_array_equal(np.asarray(glob_state_a[2]), np.asarray(gks_seq))
    np.testing.assert_array_equal(np.asarray(glob_state_a[3]), np.asarray(gvs_seq))

    # Subsequent Q=1 decode step at `pos = start_pos + n_valid` reading the scattered SWA & Global KV
    # caches is BIT-FOR-BIT IDENTICAL between the padded chunk path and sequential Q=1 path!
    q_dec = jnp.asarray(rng.normal(0.0, 0.5, (1, 1, h_q, head_dim)), dtype=jnp.bfloat16)
    r_dec = jnp.asarray(rng.normal(0.0, 0.5, (1, 1, h_q, d_rel)), dtype=jnp.bfloat16)
    s_dec = jnp.asarray(rng.normal(-1.0, 0.5, (1, 1, h_q)), dtype=jnp.bfloat16)
    kn_dec = jnp.asarray(rng.normal(0.0, 0.5, (1, 1, h_kv, head_dim)), dtype=jnp.bfloat16)
    vn_dec = jnp.asarray(rng.normal(0.0, 0.5, (1, 1, h_kv, head_dim)), dtype=jnp.bfloat16)
    dec_pos = jnp.array([[start_pos + n_valid]], dtype=jnp.int32)

    swa_dec_pad = swa_ring_attention_v3(
        q_dec, r_dec, s_dec, rel_bias_w,
        swa_state_a[0][0, slot_id : slot_id + 1],
        swa_state_a[1][0, slot_id : slot_id + 1],
        swa_state_a[2][0, slot_id : slot_id + 1],
        swa_state_a[3][0, slot_id : slot_id + 1],
        swa_state_a[4][slot_id : slot_id + 1],
        dec_pos,
        k_new=kn_dec,
        v_new=vn_dec,
    )
    swa_dec_seq = swa_ring_attention_v3(
        q_dec, r_dec, s_dec, rel_bias_w,
        kr_seq[0, slot_id : slot_id + 1],
        vr_seq[0, slot_id : slot_id + 1],
        ks_seq[0, slot_id : slot_id + 1],
        vs_seq[0, slot_id : slot_id + 1],
        rp_seq[slot_id : slot_id + 1],
        dec_pos,
        k_new=kn_dec,
        v_new=vn_dec,
    )
    np.testing.assert_array_equal(np.asarray(swa_dec_pad), np.asarray(swa_dec_seq))

    # In-chunk attention outputs match Q=1 sequential attention outputs within BF16 rounding (<= 1 bf16 ULP)
    np.testing.assert_allclose(
        np.asarray(swa_a[0], dtype=np.float32),
        np.asarray(swa_seq, dtype=np.float32),
        atol=1.6e-2,
        rtol=1.6e-2,
    )
    np.testing.assert_allclose(
        np.asarray(glob_a[0], dtype=np.float32),
        np.asarray(glob_seq, dtype=np.float32),
        atol=1.6e-2,
        rtol=1.6e-2,
    )


def test_scatter_swa_ring_masked_inactive_slot_collision_safety_and_dspark_mask():
    """Verify inactive batch rows with dummy `slot_id=0` NEVER clobber active `slot_id=0`."""
    ring_size = 16
    kr = jnp.zeros((2, 2, 2, ring_size, 8), dtype=jnp.int8)
    vr = jnp.zeros((2, 2, 2, ring_size, 8), dtype=jnp.int8)
    ks = jnp.zeros((2, 2, 2, ring_size), dtype=jnp.bfloat16)
    vs = jnp.zeros((2, 2, 2, ring_size), dtype=jnp.bfloat16)
    rp = jnp.full((2, ring_size), -1, dtype=jnp.int32)

    # Batch size 2: row 0 is active on slot 0, row 1 is inactive (`valid=False`) ALSO pointing to dummy slot 0!
    kq = jnp.stack([jnp.full((2, 2, 4, 8), 11, dtype=jnp.int8), jnp.full((2, 2, 4, 8), 99, dtype=jnp.int8)], axis=1)
    vq = jnp.stack([jnp.full((2, 2, 4, 8), 22, dtype=jnp.int8), jnp.full((2, 2, 4, 8), 88, dtype=jnp.int8)], axis=1)
    ksc = jnp.ones((2, 2, 2, 4), dtype=jnp.bfloat16)
    vsc = jnp.ones((2, 2, 2, 4), dtype=jnp.bfloat16)
    slot_ids = jnp.array([0, 0], dtype=jnp.int32)
    q_pos = jnp.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=jnp.int32)
    valid_mask = jnp.array([[True, True, True, False], [False, False, False, False]], dtype=jnp.bool_)

    n_kr, _, _, _, n_rp = scatter_swa_ring_masked(
        kr, vr, ks, vs, rp, kq, vq, ksc, vsc, slot_ids, q_pos, valid_mask, ring_size=ring_size
    )
    np.testing.assert_array_equal(np.asarray(n_rp[0, :4]), np.array([0, 1, 2, -1], dtype=np.int32))
    np.testing.assert_array_equal(np.asarray(n_kr[0, 0, 0, :3, 0]), np.array([11, 11, 11], dtype=np.int8))
    np.testing.assert_array_equal(np.asarray(n_kr[0, 0, 0, 3, 0]), np.int8(0))

    # Verify `dspark_swa_ring_valid_mask` keeps only trailing 1024 valid entries on `Q=2048`
    m_1500 = jnp.asarray((np.arange(2048) < 1500)[None, :])
    dm = np.asarray(dspark_swa_ring_valid_mask(m_1500, ring_size=1024))
    assert dm.shape == (1, 2048)
    assert not np.any(dm[0, :476])
    assert np.all(dm[0, 476:1500])
    assert not np.any(dm[0, 1500:])
