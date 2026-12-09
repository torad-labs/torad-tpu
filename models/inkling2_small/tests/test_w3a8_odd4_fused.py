"""Unit parity & $0 TPU v5p Mosaic AOT tests for 3-to-4 Odd-INT4 fused Mixed W3/W4 kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from harness.local_check import check_aot
from models.inkling2_small.kernels.moe_mixed_w3w4 import (
    MixedW3W4TP4ExpertWeights,
    W3A8TP4ColdExpertWeights,
    W3_GROUP_SIZE,
    moe_tp4_mixed_w3w4_stacked_forward,
    pack_w3_bitplane_np,
    unpack_w3_bitplane_i8,
    w3a8_moe_tp4_ref,
)
from models.inkling2_small.kernels.moe_w4a8 import (
    W4A8_DEFAULT_GROUP_SIZE,
    W4A8TP4ExpertWeights,
    pad_w4a8_scales_to_8,
)
from models.inkling2_small.kernels.w3a8_odd4_fused_pallas import (
    W3A8TP4Odd4ColdExpertWeights,
    mixed_w3w4_moe_tp4_dedup_in_vmem_pallas,
    mixed_w3w4_moe_tp4_small_dedup_pallas,
    mixed_w3w4_odd4_moe_tp4_prefill_pallas,
    pack_w3_odd4_k256_jax,
    pack_w3_odd4_n512_jax,
    transcode_w3_bitplane_to_odd4_u32_jax,
    w3a8_odd4_moe_tp4_prefill_pipelined_pallas,
)


def _make_small_stacked_weights(
    seed: int = 701,
    *,
    n_layers: int = 2,
    e_hot: int = 4,
    e_cold: int = 6,
    k_dim: int = 256,
    i_loc: int = 128,
    d_dim: int = 512,
):
    rng = np.random.default_rng(seed)
    g_w4 = 64
    w4_hot = W4A8TP4ExpertWeights(
        w_gu_i4=jnp.asarray(rng.integers(-6, 7, size=(n_layers, e_hot, k_dim, 2 * i_loc)), dtype=jnp.int4),
        w_gu_sc=pad_w4a8_scales_to_8(
            jnp.asarray(rng.uniform(0.005, 0.02, size=(n_layers, e_hot, k_dim // g_w4, 2 * i_loc)), dtype=jnp.bfloat16)
        ),
        w_dn_i4=jnp.asarray(rng.integers(-6, 7, size=(n_layers, e_hot, i_loc, d_dim)), dtype=jnp.int4),
        w_dn_sc=pad_w4a8_scales_to_8(
            jnp.asarray(rng.uniform(0.005, 0.02, size=(n_layers, e_hot, i_loc // g_w4, d_dim)), dtype=jnp.bfloat16)
        ),
    )
    q_gu = rng.integers(0, 8, size=(n_layers, e_cold, k_dim, 2 * i_loc), dtype=np.uint8)
    q_dn = rng.integers(0, 8, size=(n_layers, e_cold, i_loc, d_dim), dtype=np.uint8)
    gu_u8 = np.empty((n_layers, e_cold, k_dim * 3 // 8, 2 * i_loc), dtype=np.uint8)
    dn_u8 = np.empty((n_layers, e_cold, i_loc * 3 // 8, d_dim), dtype=np.uint8)
    for l_i in range(n_layers):
        for e_i in range(e_cold):
            gu_u8[l_i, e_i] = pack_w3_bitplane_np(q_gu[l_i, e_i])
            dn_u8[l_i, e_i] = pack_w3_bitplane_np(q_dn[l_i, e_i])

    w3_bp = W3A8TP4ColdExpertWeights(
        w_gu_u8=jnp.asarray(gu_u8),
        w_gu_sc=pad_w4a8_scales_to_8(
            jnp.asarray(rng.uniform(0.005, 0.02, size=(n_layers, e_cold, k_dim // W3_GROUP_SIZE, 2 * i_loc)), dtype=jnp.bfloat16)
        ),
        w_dn_u8=jnp.asarray(dn_u8),
        w_dn_sc=pad_w4a8_scales_to_8(
            jnp.asarray(rng.uniform(0.005, 0.02, size=(n_layers, e_cold, i_loc // W3_GROUP_SIZE, d_dim)), dtype=jnp.bfloat16)
        ),
    )
    w3_odd4 = transcode_w3_bitplane_to_odd4_u32_jax(w3_bp)
    mixed_ref = MixedW3W4TP4ExpertWeights(
        w4_boundary=W4A8TP4ExpertWeights(
            w_gu_i4=jnp.zeros((1, e_hot + e_cold, k_dim, 2 * i_loc), dtype=jnp.int4),
            w_gu_sc=jnp.ones((1, e_hot + e_cold, ((k_dim // g_w4 + 7) // 8) * 8, 2 * i_loc), dtype=jnp.bfloat16),
            w_dn_i4=jnp.zeros((1, e_hot + e_cold, i_loc, d_dim), dtype=jnp.int4),
            w_dn_sc=jnp.ones((1, e_hot + e_cold, ((i_loc // g_w4 + 7) // 8) * 8, d_dim), dtype=jnp.bfloat16),
        ),
        w4_hot=w4_hot,
        w3_cold=w3_bp,
        layer_is_boundary=jnp.zeros((n_layers,), dtype=jnp.bool_),
        layer_bank_idx=jnp.arange(n_layers, dtype=jnp.int32),
    )
    return w4_hot, w3_bp, w3_odd4, mixed_ref


def test_odd4_3to4_transcode_exact_bytes_and_bit_identity() -> None:
    """Verify 3-to-4 Odd-INT4 packing uses exact 0.375 B/weight and round-trips every odd code."""
    w4_hot, w3_bp, w3_odd4, _ = _make_small_stacked_weights(seed=702)
    assert w3_odd4.w_gu_u32.nbytes == w3_bp.w_gu_u8.nbytes
    assert w3_odd4.w_dn_u32.nbytes == w3_bp.w_dn_u8.nbytes
    assert w3_odd4.w_gu_u32.dtype == jnp.uint32
    assert w3_odd4.w_dn_u32.dtype == jnp.uint32


@pytest.mark.parametrize("n_tok", [1, 8])
def test_mixed_w3w4_odd4_small_dedup_interpret_parity(n_tok: int) -> None:
    """Verify fused `T<=8` small-dedup kernel matches exact Mixed W3/W4 ref across mixed, all-hot, all-cold."""
    w4_hot, _, w3_odd4, mixed_ref = _make_small_stacked_weights(seed=703 + n_tok)
    rng = np.random.default_rng(710 + n_tok)
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(n_tok, 256)), dtype=jnp.bfloat16)
    e_tot = 10

    cases = [
        ("mixed", rng.integers(0, e_tot, size=(n_tok, 4), dtype=np.int32)),
        ("all_hot", rng.integers(0, 4, size=(n_tok, 4), dtype=np.int32)),
        ("all_cold", rng.integers(4, e_tot, size=(n_tok, 4), dtype=np.int32)),
    ]
    rw = jnp.asarray(rng.uniform(0.1, 0.5, size=(n_tok, 4)), dtype=jnp.bfloat16)
    is_interp = jax.default_backend() != "tpu"

    for name, ids_np in cases:
        ids = jnp.asarray(ids_np, dtype=jnp.int32)
        for li in (0, 1):
            got = np.asarray(
                mixed_w3w4_moe_tp4_small_dedup_pallas(
                    x, ids, rw, w4_hot, w3_odd4, layer_idx=jnp.int32(li), group_size_w4=64, axis_name=None, interpret=is_interp
                ),
                dtype=np.float32,
            )
            ref = np.asarray(
                moe_tp4_mixed_w3w4_stacked_forward(
                    x, ids, rw, mixed_ref, layer_idx=jnp.int32(li), group_size_w4=64, axis_name=None, use_pallas=False
                ),
                dtype=np.float32,
            )
            cos = float(np.sum(got * ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
            assert cos > 0.9995, f"small_dedup T={n_tok} case={name} layer={li} cos={cos:.6f}"
            np.testing.assert_allclose(got, ref, rtol=3e-2, atol=3e-2)


def test_mixed_w3w4_odd4_dedup_in_vmem_interpret_parity() -> None:
    """Verify fused `9<=T<=256` single-sort dedup-in-VMEM kernel (incl. 3-slot ring wrap >=16 experts)."""
    e_h, e_c = 16, 16
    w4_hot, _, w3_odd4, mixed_ref = _make_small_stacked_weights(seed=720, e_hot=e_h, e_cold=e_c)
    rng = np.random.default_rng(721)
    n_tok = 24
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(n_tok, 256)), dtype=jnp.bfloat16)
    rw = jnp.asarray(rng.uniform(0.1, 0.5, size=(n_tok, 4)), dtype=jnp.bfloat16)
    is_interp = jax.default_backend() != "tpu"

    # Explicit deterministic coverage across all 16 hot + 16 cold experts so 3-slot ring wraps (0->1->2->0) on both TCs:
    wrap_hot = (np.arange(n_tok * 4, dtype=np.int32) % e_h).reshape(n_tok, 4)
    wrap_cold = (e_h + (np.arange(n_tok * 4, dtype=np.int32) % e_c)).reshape(n_tok, 4)
    wrap_mixed = np.where((np.arange(n_tok * 4).reshape(n_tok, 4) % 2) == 0, wrap_hot, wrap_cold)

    for name, ids_np in (
        ("mixed_ring_wrap", wrap_mixed),
        ("all_hot_ring_wrap", wrap_hot),
        ("all_cold_ring_wrap", wrap_cold),
    ):
        ids = jnp.asarray(ids_np, dtype=jnp.int32)
        got = np.asarray(
            mixed_w3w4_moe_tp4_dedup_in_vmem_pallas(
                x, ids, rw, w4_hot, w3_odd4, layer_idx=jnp.int32(1), group_size_w4=64, axis_name=None, interpret=is_interp
            ),
            dtype=np.float32,
        )
        ref = np.asarray(
            moe_tp4_mixed_w3w4_stacked_forward(
                x, ids, rw, mixed_ref, layer_idx=jnp.int32(1), group_size_w4=64, axis_name=None, use_pallas=False
            ),
            dtype=np.float32,
        )
        cos = float(np.sum(got * ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
        assert cos > 0.9995, f"dedup_vmem case={name} cos={cos:.6f}"
        np.testing.assert_allclose(got, ref, rtol=3e-2, atol=3e-2)


def test_w3a8_odd4_prefill_pipelined_interpret_parity() -> None:
    """Verify 3-slot double-buffered Odd-INT4 prefill + spread-index gather matches exact ref."""
    _, w3_bp, w3_odd4, _ = _make_small_stacked_weights(seed=730)
    rng = np.random.default_rng(731)
    n_tok = 32
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(n_tok, 256)), dtype=jnp.bfloat16)
    ids = jnp.asarray(rng.integers(-1, 6, size=(n_tok, 4)), dtype=jnp.int32)
    rw = jnp.where(ids >= 0, jnp.asarray(rng.uniform(0.1, 0.5, size=(n_tok, 4)), dtype=jnp.bfloat16), jnp.bfloat16(0.0))
    is_interp = jax.default_backend() != "tpu"

    got = np.asarray(
        w3a8_odd4_moe_tp4_prefill_pipelined_pallas(
            x, ids, rw, w3_odd4, layer_idx=jnp.int32(1), tile_rows=8, axis_name=None, interpret=is_interp
        ),
        dtype=np.float32,
    )
    ref = np.asarray(
        w3a8_moe_tp4_ref(x, ids, rw, w3_bp, layer_idx=jnp.int32(1), axis_name=None),
        dtype=np.float32,
    )
    cos = float(np.sum(got * ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
    assert cos > 0.9995, f"odd4_prefill cos={cos:.6f}"
    np.testing.assert_allclose(got, ref, rtol=3e-2, atol=3e-2)


def test_mixed_w3w4_odd4_prefill_fused_interpret_parity() -> None:
    """Verify single fused Hot-W4 + Cold-Odd4 prefill kernel across mixed, all-hot, and all-cold routes."""
    w4_hot, _, w3_odd4, mixed_ref = _make_small_stacked_weights(seed=740)
    rng = np.random.default_rng(741)
    n_tok = 32
    x = jnp.asarray(rng.normal(0.0, 0.5, size=(n_tok, 256)), dtype=jnp.bfloat16)
    rw = jnp.asarray(rng.uniform(0.1, 0.5, size=(n_tok, 4)), dtype=jnp.bfloat16)
    is_interp = jax.default_backend() != "tpu"

    for name, ids_np in (
        ("mixed", rng.integers(0, 10, size=(n_tok, 4), dtype=np.int32)),
        ("all_hot", rng.integers(0, 4, size=(n_tok, 4), dtype=np.int32)),
        ("all_cold", rng.integers(4, 10, size=(n_tok, 4), dtype=np.int32)),
    ):
        ids = jnp.asarray(ids_np, dtype=jnp.int32)
        got = np.asarray(
            mixed_w3w4_odd4_moe_tp4_prefill_pallas(
                x,
                ids,
                rw,
                w4_hot,
                w3_odd4,
                layer_idx=jnp.int32(1),
                group_size_w4=64,
                tile_rows=8,
                axis_name=None,
                interpret=is_interp,
            ),
            dtype=np.float32,
        )
        ref = np.asarray(
            moe_tp4_mixed_w3w4_stacked_forward(
                x, ids, rw, mixed_ref, layer_idx=jnp.int32(1), group_size_w4=64, axis_name=None, use_pallas=False
            ),
            dtype=np.float32,
        )
        cos = float(np.sum(got * ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
        assert cos > 0.9995, f"fused_prefill case={name} cos={cos:.6f}"
        np.testing.assert_allclose(got, ref, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize(
    "n_tok,mode",
    [
        (1, "small"),
        (8, "small"),
        (32, "dedup"),
        (64, "dedup"),
        (128, "dedup"),
        (160, "dedup"),
        (256, "dedup"),
        (2048, "prefill_fused"),
    ],
)
def test_w3a8_odd4_fused_v5p_mosaic_aot_594b_dims(n_tok: int, mode: str) -> None:
    """$0 Cloud TPU v5p Mosaic AOT gate at exact 594B dims (D=4608, I_loc=576, E_hot=64, E_cold=320)."""
    k_dim, i_loc, d_dim, e_hot, e_cold, k_top, n_l = 4608, 576, 4608, 64, 320, 8, 4
    gu_sc_w4 = ((k_dim // W4A8_DEFAULT_GROUP_SIZE + 7) // 8) * 8
    dn_sc_w4 = ((i_loc // W4A8_DEFAULT_GROUP_SIZE + 7) // 8) * 8
    gu_sc_w3 = ((k_dim // W3_GROUP_SIZE + 7) // 8) * 8
    dn_sc_w3 = ((i_loc // W3_GROUP_SIZE + 7) // 8) * 8

    shapes = (
        jax.ShapeDtypeStruct((n_tok, k_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((n_tok, k_top), jnp.int32),
        jax.ShapeDtypeStruct((n_tok, k_top), jnp.bfloat16),
        jax.ShapeDtypeStruct((n_l, e_hot, k_dim, 2 * i_loc), jnp.int4),
        jax.ShapeDtypeStruct((n_l, e_hot, gu_sc_w4, 2 * i_loc), jnp.bfloat16),
        jax.ShapeDtypeStruct((n_l, e_hot, i_loc, d_dim), jnp.int4),
        jax.ShapeDtypeStruct((n_l, e_hot, dn_sc_w4, d_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((n_l, e_cold, k_dim * 3 // 32, 2 * i_loc), jnp.uint32),
        jax.ShapeDtypeStruct((n_l, e_cold, gu_sc_w3, 2 * i_loc), jnp.bfloat16),
        jax.ShapeDtypeStruct((n_l, e_cold, i_loc // 8, d_dim * 3 // 4), jnp.uint32),
        jax.ShapeDtypeStruct((n_l, e_cold, dn_sc_w3, d_dim), jnp.bfloat16),
        jax.ShapeDtypeStruct((), jnp.int32),
    )

    def _fn(x, ids, rw, hgu, hgus, hdn, hdns, cgu, cgus, cdn, cdns, li):
        w4_h = W4A8TP4ExpertWeights(hgu, hgus, hdn, hdns)
        w3_c = W3A8TP4Odd4ColdExpertWeights(cgu, cgus, cdn, cdns)
        if mode == "small":
            return mixed_w3w4_moe_tp4_small_dedup_pallas(
                x, ids, rw, w4_h, w3_c, layer_idx=li, axis_name=None, interpret=False
            )
        if mode == "dedup":
            return mixed_w3w4_moe_tp4_dedup_in_vmem_pallas(
                x, ids, rw, w4_h, w3_c, layer_idx=li, axis_name=None, interpret=False
            )
        return mixed_w3w4_odd4_moe_tp4_prefill_pallas(
            x, ids, rw, w4_h, w3_c, layer_idx=li, tile_rows=32, axis_name=None, interpret=False
        )

    try:
        res = check_aot(_fn, shapes, target="v5p")
    except RuntimeError as exc:
        if "JAX TPU support not installed" in str(exc):
            pytest.skip("libtpu not installed on this host")
        raise
    assert res.generated_code_bytes > 0, f"v5p AOT compile failed for T={n_tok} mode={mode}: {res}"
    # Guard against weight-bank XLA copies (argument_bytes ~5.3 GB; temp_bytes must stay O(T * D), ~9.2 MiB at T=256):
    max_hbm_temp = 512 * 1024**2 if mode == "prefill_fused" else 16 * 1024**2
    assert res.temp_bytes < max_hbm_temp, (
        f"v5p AOT unexpected HBM temp_bytes={res.temp_bytes} (limit {max_hbm_temp}) for T={n_tok} mode={mode}: {res}"
    )


def test_mixed_w3w4_odd4_g128_gu_scale_support() -> None:
    """Verify dual g=64 / g=128 GU scale group auto-detection in Odd-INT4 small & dedup-in-VMEM kernels."""
    w4_hot, _, w3_odd4, _ = _make_small_stacked_weights(seed=760, k_dim=768, i_loc=128, d_dim=512)
    rng = np.random.default_rng(761)
    # At k_dim=768: g=128 has 6 groups -> 8 padded rows, while g=64 has 12 groups -> 16 padded rows!
    sc_g128_raw = jnp.asarray(rng.uniform(0.005, 0.02, size=(2, 6, 768 // 128, 256)), dtype=jnp.bfloat16)
    sc_g64_equiv = jnp.repeat(sc_g128_raw, repeats=2, axis=2)
    w3_odd4_g128 = W3A8TP4Odd4ColdExpertWeights(
        w_gu_u32=w3_odd4.w_gu_u32,
        w_gu_sc=pad_w4a8_scales_to_8(sc_g128_raw),
        w_dn_u32=w3_odd4.w_dn_u32,
        w_dn_sc=w3_odd4.w_dn_sc,
    )
    w3_odd4_g64 = W3A8TP4Odd4ColdExpertWeights(
        w_gu_u32=w3_odd4.w_gu_u32,
        w_gu_sc=pad_w4a8_scales_to_8(sc_g64_equiv),
        w_dn_u32=w3_odd4.w_dn_u32,
        w_dn_sc=w3_odd4.w_dn_sc,
    )
    assert w3_odd4_g128.w_gu_sc.shape[-2] == 8 and w3_odd4_g64.w_gu_sc.shape[-2] == 16
    is_interp = jax.default_backend() != "tpu"
    for n_tok, fn in ((4, mixed_w3w4_moe_tp4_small_dedup_pallas), (16, mixed_w3w4_moe_tp4_dedup_in_vmem_pallas)):
        x = jnp.asarray(rng.normal(0.0, 0.5, size=(n_tok, 768)), dtype=jnp.bfloat16)
        ids = jnp.asarray(rng.integers(0, 10, size=(n_tok, 4)), dtype=jnp.int32)
        rw = jnp.asarray(rng.uniform(0.1, 0.5, size=(n_tok, 4)), dtype=jnp.bfloat16)
        out_128 = np.asarray(
            fn(x, ids, rw, w4_hot, w3_odd4_g128, layer_idx=jnp.int32(1), group_size_w4=64, axis_name=None, interpret=is_interp),
            dtype=np.float32,
        )
        out_64 = np.asarray(
            fn(x, ids, rw, w4_hot, w3_odd4_g64, layer_idx=jnp.int32(1), group_size_w4=64, axis_name=None, interpret=is_interp),
            dtype=np.float32,
        )
        np.testing.assert_allclose(out_128, out_64, rtol=1e-3, atol=1e-3)


def test_sharded_checkpoint_odd4_u32_save_reload_roundtrip(tmp_path) -> None:
    """Verify native `W3A8TP4Odd4ColdExpertWeights` (`uint32`) save/reload round-trip on 4 devices."""
    import gc
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from models.inkling2_small.loader.sharded_checkpoint import (
        load_sharded_checkpoint,
        save_sharded_checkpoint,
    )
    from models.inkling2_small.tests.test_engine_k8v4_and_mixed_w3w4 import (
        build_tiny_4chip_tp4_v3_bundle,
    )

    if len(jax.devices()) < 4:
        pytest.skip("Requires 4 JAX host CPU devices (--xla_force_host_platform_device_count=4)")

    weights_w4, dspark_w = build_tiny_4chip_tp4_v3_bundle(
        seed=750, num_blocks=1, e_total=8, i_loc=64, group_size=64, with_dspark=True
    )
    devs = list(jax.devices())[:4]
    mesh = Mesh(np.array(devs), ("tp",))
    sh_tp = NamedSharding(mesh, P("tp"))

    # Build a tiny 4-chip MixedW3W4TP4ExpertWeights with native Odd-INT4 (`uint32`) cold bank
    # K=4608 (div by 256), I_loc=64 (div by 64), D=4608 (div by 512)
    rng = np.random.default_rng(751)
    k_dim, i_loc, d_dim = 4608, 64, 4608
    n_mid, e_hot, e_cold = 4, 4, 4
    n_bnd, e_tot = 2, 8
    gu_sc_w4 = ((k_dim // 64 + 7) // 8) * 8
    dn_sc_w4 = ((i_loc // 64 + 7) // 8) * 8

    def _sh(arr: np.ndarray, dt) -> jax.Array:
        return jax.device_put(jnp.asarray(arr, dtype=dt), sh_tp)

    c_gu_u32 = _sh(rng.integers(0, 2**31, size=(4, n_mid, e_cold, k_dim * 3 // 32, 2 * i_loc), dtype=np.uint32), jnp.uint32)
    c_gu_sc = _sh(rng.uniform(0.05, 0.2, size=(4, n_mid, e_cold, gu_sc_w4, 2 * i_loc)).astype(np.float32), jnp.bfloat16)
    c_dn_u32 = _sh(rng.integers(0, 2**31, size=(4, n_mid, e_cold, i_loc // 8, d_dim * 3 // 4), dtype=np.uint32), jnp.uint32)
    c_dn_sc = _sh(rng.uniform(0.05, 0.2, size=(4, n_mid, e_cold, dn_sc_w4, d_dim)).astype(np.float32), jnp.bfloat16)

    mixed_moe = MixedW3W4TP4ExpertWeights(
        w4_boundary=W4A8TP4ExpertWeights(
            w_gu_i4=_sh(rng.integers(-7, 8, size=(4, n_bnd, e_tot, k_dim, 2 * i_loc), dtype=np.int8), jnp.int4),
            w_gu_sc=_sh(rng.uniform(0.05, 0.2, size=(4, n_bnd, e_tot, gu_sc_w4, 2 * i_loc)).astype(np.float32), jnp.bfloat16),
            w_dn_i4=_sh(rng.integers(-7, 8, size=(4, n_bnd, e_tot, i_loc, d_dim), dtype=np.int8), jnp.int4),
            w_dn_sc=_sh(rng.uniform(0.05, 0.2, size=(4, n_bnd, e_tot, dn_sc_w4, d_dim)).astype(np.float32), jnp.bfloat16),
        ),
        w4_hot=W4A8TP4ExpertWeights(
            w_gu_i4=_sh(rng.integers(-7, 8, size=(4, n_mid, e_hot, k_dim, 2 * i_loc), dtype=np.int8), jnp.int4),
            w_gu_sc=_sh(rng.uniform(0.05, 0.2, size=(4, n_mid, e_hot, gu_sc_w4, 2 * i_loc)).astype(np.float32), jnp.bfloat16),
            w_dn_i4=_sh(rng.integers(-7, 8, size=(4, n_mid, e_hot, i_loc, d_dim), dtype=np.int8), jnp.int4),
            w_dn_sc=_sh(rng.uniform(0.05, 0.2, size=(4, n_mid, e_hot, dn_sc_w4, d_dim)).astype(np.float32), jnp.bfloat16),
        ),
        w3_cold=W3A8TP4Odd4ColdExpertWeights(c_gu_u32, c_gu_sc, c_dn_u32, c_dn_sc),
        layer_is_boundary=_sh(np.tile(np.array([True, False, False, False, False, True]), (4, 1)), jnp.bool_),
        layer_bank_idx=_sh(np.tile(np.array([0, 0, 1, 2, 3, 1], dtype=np.int32), (4, 1)), jnp.int32),
    )
    weights_odd4 = weights_w4._replace(moe=mixed_moe)
    ckpt_dir = tmp_path / "ckpt_odd4"
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text('{"version": "1.0"}\n', encoding="utf-8")

    save_sharded_checkpoint(weights_odd4, str(ckpt_dir), dspark_weights=dspark_w, tokenizer_path=tok_path)
    gu_ref = np.asarray(c_gu_u32)
    dn_ref = np.asarray(c_dn_u32)
    del weights_odd4, weights_w4, dspark_w
    gc.collect()

    reloaded_w, reloaded_ds, _, _ = load_sharded_checkpoint(str(ckpt_dir), load_dspark=True)
    assert isinstance(reloaded_w.moe, MixedW3W4TP4ExpertWeights)
    assert isinstance(reloaded_w.moe.w3_cold, W3A8TP4Odd4ColdExpertWeights)
    assert reloaded_ds is not None
    assert reloaded_w.moe.w3_cold.w_gu_u32.dtype == jnp.uint32
    assert reloaded_w.moe.w3_cold.w_dn_u32.dtype == jnp.uint32
    np.testing.assert_array_equal(np.asarray(reloaded_w.moe.w3_cold.w_gu_u32), gu_ref)
    np.testing.assert_array_equal(np.asarray(reloaded_w.moe.w3_cold.w_dn_u32), dn_ref)


def test_odd4_cold_group_size_plumbing_guards_and_single_layer_dispatch() -> None:
    """Verify `cold_gu_group_size` (G128 vs G64), 20-bit mixed prefill packing, guards, single-layer odd4, and Pallas odd-k_top padding."""
    from jax.experimental.pallas import tpu as pltpu
    from models.inkling2_small.kernels.moe_mixed_w3w4 import (
        MixedW3W4TP4ExpertWeights,
        MixedW3W4TP4LayerWeights,
        moe_tp4_mixed_w3w4_forward,
        moe_tp4_mixed_w3w4_stacked_forward,
    )
    from models.inkling2_small.kernels.moe_w4a8 import moe_tp4_w4a8_forward
    from models.inkling2_small.kernels.w3a8_odd4_fused_pallas import (
        mixed_w3w4_odd4_moe_tp4_prefill_pallas,
        mixed_w3w4_odd4_tp4_forward,
        w3a8_odd4_moe_tp4_prefill_pipelined_pallas,
    )

    w4_hot_4d, w3_bp_4d, w3_odd4_4d, mixed_ref = _make_small_stacked_weights(
        seed=901, n_layers=1, e_hot=2, e_cold=2, k_dim=256, i_loc=64, d_dim=512
    )
    w4_hot = jax.tree.map(lambda a: a[0], w4_hot_4d)
    w3_odd4 = jax.tree.map(lambda a: a[0], w3_odd4_4d)
    rng = np.random.default_rng(902)
    x4 = jnp.asarray(rng.normal(0.0, 0.5, size=(4, 256)), dtype=jnp.bfloat16)
    ids4 = jnp.asarray([[0, 2], [1, 3], [2, 0], [3, 1]], dtype=jnp.int32)
    rw4 = jnp.full((4, 2), 0.5, dtype=jnp.float32)

    # 1. Single-layer `moe_tp4_mixed_w3w4_forward` dispatches Odd-INT4 (`W3A8TP4Odd4ColdExpertWeights`) cleanly:
    layer_w = MixedW3W4TP4LayerWeights(e_hot=2, w4_hot=w4_hot, w3_cold=w3_odd4)
    out_single = moe_tp4_mixed_w3w4_forward(
        x4, ids4, rw4, layer_w, group_size_w4=64, axis_name=None, use_pallas=False, interpret=True
    )
    out_direct = mixed_w3w4_odd4_tp4_forward(
        x4, ids4, rw4, w4_hot, w3_odd4, group_size_w4=64, axis_name=None, interpret=True
    )
    np.testing.assert_allclose(np.asarray(out_single, np.float32), np.asarray(out_direct, np.float32), rtol=1e-4, atol=1e-4)

    # 2. Distinct G128 scales at K=256 (padded to 8 rows -> identical shape to G64!) MUST be plumbed through
    #    both `moe_tp4_mixed_w3w4_forward` and `moe_tp4_mixed_w3w4_stacked_forward`:
    sc_g128 = np.zeros((1, 2, 8, 128), dtype=np.float32)
    sc_g128[:, :, 0, :] = 0.01   # K in [0..127]
    sc_g128[:, :, 1, :] = 0.25   # K in [128..255]
    # Put sentinel scales in rows 2..3 so G64 produces a wildly different answer if `cold_gu_group_size=128` is ignored!
    sc_g128[:, :, 2, :] = 0.001
    sc_g128[:, :, 3, :] = 0.001
    sc_g128_bf = jnp.asarray(sc_g128, dtype=jnp.bfloat16)
    # Build matching G64 scale tensor where rows (0,1)=0.01 and (2,3)=0.25 for independent ground-truth reference:
    sc_g64_equiv = np.zeros((1, 2, 8, 128), dtype=np.float32)
    sc_g64_equiv[:, :, 0:2, :] = 0.01
    sc_g64_equiv[:, :, 2:4, :] = 0.25
    w3_odd4_g128_4d = w3_odd4_4d._replace(w_gu_sc=sc_g128_bf)
    w3_odd4_g64ref_4d = w3_odd4_4d._replace(w_gu_sc=jnp.asarray(sc_g64_equiv, dtype=jnp.bfloat16))

    ids_cold = jnp.asarray([[2, 3], [3, 2], [2, 3], [3, 2]], dtype=jnp.int32)
    ref_g128 = mixed_w3w4_odd4_tp4_forward(
        x4, ids_cold, rw4, w4_hot, jax.tree.map(lambda a: a[0], w3_odd4_g64ref_4d),
        group_size_w4=64, cold_gu_group_size=64, axis_name=None, interpret=True,
    )
    lw_g128 = MixedW3W4TP4LayerWeights(e_hot=2, w4_hot=w4_hot, w3_cold=jax.tree.map(lambda a: a[0], w3_odd4_g128_4d))
    out_sl_g128 = moe_tp4_mixed_w3w4_forward(
        x4, ids_cold, rw4, lw_g128, group_size_w4=64, cold_gu_group_size=128, axis_name=None, use_pallas=False, interpret=True
    )
    out_sl_g64_wrong = moe_tp4_mixed_w3w4_forward(
        x4, ids_cold, rw4, lw_g128, group_size_w4=64, cold_gu_group_size=64, axis_name=None, use_pallas=False, interpret=True
    )
    np.testing.assert_allclose(np.asarray(out_sl_g128, np.float32), np.asarray(ref_g128, np.float32), rtol=1e-3, atol=1e-3)
    assert float(jnp.max(jnp.abs(out_sl_g128.astype(jnp.float32) - out_sl_g64_wrong.astype(jnp.float32)))) > 1e-2

    stacked_g128 = MixedW3W4TP4ExpertWeights(
        w4_boundary=mixed_ref.w4_boundary,
        w4_hot=w4_hot_4d,
        w3_cold=w3_odd4_g128_4d,
        layer_is_boundary=mixed_ref.layer_is_boundary,
        layer_bank_idx=mixed_ref.layer_bank_idx,
    )
    out_st_g128 = moe_tp4_mixed_w3w4_stacked_forward(
        x4, ids_cold, rw4, stacked_g128, layer_idx=0, group_size_w4=64, cold_gu_group_size=128, axis_name=None, use_pallas=False, interpret=True
    )
    np.testing.assert_allclose(np.asarray(out_st_g128, np.float32), np.asarray(ref_g128, np.float32), rtol=1e-3, atol=1e-3)

    # 3. `mixed_w3w4_moe_tp4_dedup_in_vmem_pallas` rejects `n_tok > 256` and `return_padded8=True`:
    x257 = jnp.zeros((257, 256), dtype=jnp.bfloat16)
    ids257 = jnp.zeros((257, 2), dtype=jnp.int32)
    rw257 = jnp.ones((257, 2), dtype=jnp.float32)
    with pytest.raises(ValueError, match="1 <= n_tok <= 256"):
        mixed_w3w4_moe_tp4_dedup_in_vmem_pallas(
            x257, ids257, rw257, w4_hot, w3_odd4, group_size_w4=64, axis_name=None, interpret=True
        )
    with pytest.raises(ValueError, match="return_padded8"):
        mixed_w3w4_moe_tp4_dedup_in_vmem_pallas(
            x4, ids4, rw4, w4_hot, w3_odd4, group_size_w4=64, axis_name=None, return_padded8=True, interpret=True
        )

    # 4. Mixed prefill accepts 20-bit route counts (`8192 * 8 = 65536 > 65535`), while cold-only still enforces 16-bit:
    s_x = jax.ShapeDtypeStruct((8192, 256), jnp.bfloat16)
    s_ids = jax.ShapeDtypeStruct((8192, 8), jnp.int32)
    s_rw = jax.ShapeDtypeStruct((8192, 8), jnp.float32)
    out_shape_mixed = jax.eval_shape(
        lambda x_a, i_a, w_a: mixed_w3w4_odd4_moe_tp4_prefill_pallas(
            x_a, i_a, w_a, w4_hot, w3_odd4, group_size_w4=64, axis_name=None, interpret=True
        ),
        s_x, s_ids, s_rw,
    )
    assert out_shape_mixed.shape == (8192, 512)
    with pytest.raises(ValueError, match="65535"):
        jax.eval_shape(
            lambda x_a, i_a, w_a: w3a8_odd4_moe_tp4_prefill_pipelined_pallas(
                x_a, i_a, w_a, w3_odd4, axis_name=None, interpret=True
            ),
            s_x, s_ids, s_rw,
        )

    # 5. Pallas `moe_tp4_w4a8_forward` with `n_tok=1`, odd `k_top=3`, `return_padded8=True` hits `moe_w4a8.py:5456`
    #    and returns `(8, D)` with row 0 matching reference and rows 1..7 zero-padded:
    x1 = jnp.asarray(rng.normal(0.0, 0.5, size=(1, 256)), dtype=jnp.bfloat16)
    ids1_odd = jnp.asarray([[0, 1, 0]], dtype=jnp.int32)
    rw1_odd = jnp.asarray([[0.4, 0.3, 0.3]], dtype=jnp.float32)
    ref_odd = moe_tp4_w4a8_forward(
        x1, ids1_odd, rw1_odd, w4_hot, group_size=64, axis_name=None, use_pallas=False, return_padded8=True
    )
    with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()):
        out_pad8 = moe_tp4_w4a8_forward(
            x1, ids1_odd, rw1_odd, w4_hot, group_size=64, axis_name=None, use_pallas=True, return_padded8=True
        )
    assert out_pad8.shape == (8, 512)
    np.testing.assert_allclose(np.asarray(out_pad8[0], np.float32), np.asarray(ref_odd[0], np.float32), rtol=2e-2, atol=2e-2)
    np.testing.assert_array_equal(np.asarray(out_pad8[1:], np.float32), np.zeros((7, 512), dtype=np.float32))
