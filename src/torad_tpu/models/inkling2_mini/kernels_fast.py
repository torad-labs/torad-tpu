"""High-throughput TPU v5p-8 Pallas kernels for Inkling 2 Mini (decode & prefill).

Closes the 4-6x latency gap vs Inkling 2 Small on 4-chip Cloud TPU v5p-8 while
preserving Mini's exact official checkpoint weight values and native NVFP4/MXFP8
activation arithmetic (zero weight requantization):

  1. `bf16_dense_pallas_v3`: Dual-TC pipelined BF16xBF16->FP32 stacked/2D dense
     linear for `1 <= M <= 128` (eliminates XLA's 409 GB/s M=1..128 stacked-weight
     cliff across QKV, O, loop controllers, and 3-layer DSpark).
  2. `mini_router_pallas`: Single VMEM Pallas kernel for Mini's `E=128, topk=8`
     router (`x @ w + sigmoid + bias + 8-pass sort-free top-8 + exact log-sigmoid
     softmax normalization`).
  3. Exact fast activation quant-dequant (`quantize_dequantize_nvfp4_bf16`,
     `quantize_dequantize_mxfp8_bf16`) and Mosaic-native in-VMEM variants using
     `pltpu.roll` XOR-butterfly block reductions + exact IEEE-754 E4M3FN rounding.
  4. Dual-TC fused EP=4 MoE on packed native `int4` NVFP4 and
     `float8_e4m3fn` MXFP8 expert weights unpacked in VMEM (`mini_ep4_fused_small_moe_pallas`
     for `1 <= n_tok <= 8` with zero-sort SMEM dedup, fused prologue activation quantization
     hidden under `w13(e0)` DMA, and 5-stage async DMA; `mini_ep4_fused_batched_moe_pallas`
     for `n_tok > 8` with expert-pinned tiles, VMEM weight reuse, and a separate
     slot-ordered DMA combine) + fused native rank-64 VMEM loop controllers (`mini_ctrl_qkv_norm_pallas`,
     `mini_ctrl_mlp_norm_pallas`).
  5. `mini_swa_fused_m1_pallas` (`B=1, Q=1`) & `mini_swa_fused_q8_pallas` (`Q=2..8`):
     `g_ratio=3` (`H_q=6, H_kv=2`) Dual-TC VMEM-fused SWA prologue + direct 5D ring
     DMA + ring/causal attention + fused sigmoid gate.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.models.inkling2_mini.activation import (
    _blocks,
    _e2m1_level,
    _e2m1_magnitude,
    _product_bits,
    _scaled_magnitude,
)
from torad_tpu.models.inkling2_mini.spec import (
    D_REL,
    HEAD_DIM,
    HIDDEN_SIZE,
    INTERMEDIATE_SIZE,
    KV_HEADS_PER_CHIP,
    LOCAL_KV_DIM,
    LOCAL_Q_DIM,
    MLP_GATE_SOFTCAP,
    MLP_UP_SOFTCAP,
    NUM_EXPERTS_PER_TOK,
    Q_HEADS_PER_CHIP,
    QK_L2_CLIP_THRESHOLD,
    REL_L2_CLIP_THRESHOLD,
    RMS_NORM_EPS,
    ROUTE_SCALE,
)

LOG2E: float = 1.4426950408889634
NEG_INF: float = -1e30
ROUTER_CLAMP_NEG: float = -3.0e38
TPU_SUBLANES: int = 8
TPU_LANES: int = 128

# 128-lane-aligned per-chip local/global QKVGR+Sink packed widths
MINI_LOCAL_QKVGRS_COLS: int = 2176   # [q(768), gate(768), r(96)+sink(6)+pad(26)=128, k(256), v(256)]
MINI_GLOBAL_QRGS_COLS: int = 1664    # [q(768), gate(768), r(96)+sink(6)+pad(26)=128]
MINI_GLOBAL_KV_DYN_COLS: int = 384   # [kv(256), dyn(8), pad(120)]
MINI_CTRL_RANK_PAD: int = 128        # pad rank 64 -> 128 for native MXU lanes


def _is_tpu_interpret_active() -> bool:
    try:
        from jax._src import config as jax_config

        return jax_config.pallas_tpu_interpret_mode_context_manager.value is not None
    except (AttributeError, ImportError):
        return False


def _should_use_pallas(use_pallas: bool | None) -> bool:
    if use_pallas is not None:
        return bool(use_pallas)
    if jax.default_backend() == "tpu":
        return True
    try:
        ad = jax.sharding.get_abstract_mesh().abstract_device
        if ad is not None and "TPU" in str(getattr(ad, "device_kind", "")).upper():
            return True
    except (AttributeError, RuntimeError):
        return _is_tpu_interpret_active()
    return _is_tpu_interpret_active()


def _mosaic_cparams(
    dimension_semantics: tuple[str, ...],
    *,
    vmem_limit_bytes: int | None = None,
) -> pltpu.CompilerParams:
    is_interp = _is_tpu_interpret_active()
    kw: dict[str, Any] = {
        "dimension_semantics": dimension_semantics,
        "disable_bounds_checks": (not is_interp),
    }
    if vmem_limit_bytes is not None and not is_interp:
        kw["vmem_limit_bytes"] = int(vmem_limit_bytes)
    try:
        return pltpu.CompilerParams(**kw)
    except TypeError:
        return pltpu.CompilerParams(dimension_semantics=dimension_semantics)


def _round_bf16(x: jax.Array) -> jax.Array:
    return x.astype(jnp.bfloat16)


# ---------------------------------------------------------------------------
# 1. Dual-TC BF16 Pallas Dense Linear (Kills 409 GB/s M=1..128 XLA Cliff)
# ---------------------------------------------------------------------------
def _select_bf16_dense_tiles(k_dim: int, n_dim: int, n_start: int = 0) -> tuple[int, int]:
    """Select Dual-TC-friendly `(bk, bn)` tiles (both multiples of 128) within VMEM."""
    # Prefer `nn = n_dim // bn` even (both TCs busy), `n_start % bn == 0`, and `bk * bn * 2 <= 6 MiB`.
    bn = 128
    for cand_bn in (1152, 1024, 768, 640, 512, 384, 256, 128):
        if n_dim % cand_bn == 0 and n_start % cand_bn == 0:
            nn = n_dim // cand_bn
            if nn >= 2 or n_dim == cand_bn:
                bn = cand_bn
                break
    bk = 128
    for cand_bk in (1152, 768, 512, 384, 256, 128):
        if k_dim % cand_bk == 0 and (cand_bk * bn * 2) <= 6 * 1024 * 1024:
            bk = cand_bk
            break
    return bk, bn


def bf16_dense_pallas_v3(
    x: jax.Array,
    w_kn: jax.Array,  # (L, K, N_total) or (K, N_total) bf16
    *,
    layer_idx: jax.Array | int | None = None,
    n_start: int = 0,
    n_len: int | None = None,
    controlled_qkv: bool = False,
    out_dtype: jnp.dtype = jnp.bfloat16,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Dual-TC Pallas BF16xBF16->FP32 dense linear for `1 <= M <= 128` with direct `layer_idx` DMA.

    Supports zero-copy column slicing via `(n_start, n_len)` (multiples of 128) so controlled visits
    can project Q/K/V directly from stacked `(L, K, 2176)` weights without HBM slice copies.
    With controlled_qkv, each output tile selects its own Q, K or V input from (3, M, K);
    the output is already contiguous in the local SWA kernel's packed order.
    Exact parity with `lax.dot_general(x.bf16, w.bf16, preferred_element_type=f32)` (zero quantization).
    Delegates `M > 128` (compute-bound prefill), non-128 shapes, and CPU backends directly to XLA.
    """
    is_3d = w_kn.ndim == 3
    if is_3d and layer_idx is None:
        raise ValueError("layer_idx must be provided when w_kn is 3D (L, K, N)")
    if controlled_qkv and (
        x.ndim != 3 or x.shape[0] != 3 or w_kn.shape[-1] != MINI_LOCAL_QKVGRS_COLS
        or n_start != 0 or n_len is not None
    ):
        raise ValueError("Controlled local projection requires (3, M, K) inputs and full packed weights")
    lead_shape = x.shape[1:-1] if controlled_qkv else x.shape[:-1]
    k_dim = int(x.shape[-1])
    n_total = int(w_kn.shape[-1])
    n_off = int(n_start)
    n_dim = (n_total - n_off) if n_len is None else int(n_len)
    if n_off < 0 or n_dim <= 0 or n_off + n_dim > n_total:
        raise ValueError(f"Invalid column slice n_start={n_off}, n_len={n_dim} for N={n_total}")
    m_orig = math.prod(lead_shape)
    eff_pallas = _should_use_pallas(use_pallas)

    if (
        (not eff_pallas)
        or m_orig == 0
        or m_orig > 128
        or k_dim < 128
        or n_dim < 128
        or (k_dim % 128 != 0)
        or (n_dim % 128 != 0)
        or (n_off % 128 != 0)
        or (n_total % 128 != 0)
    ):
        if controlled_qkv:
            # Keep wide prefill on the same three XLA dots as the reference.
            cuts = (0, MINI_GLOBAL_QRGS_COLS, MINI_GLOBAL_QRGS_COLS + LOCAL_KV_DIM, n_dim)
            return jnp.concatenate([
                bf16_dense_pallas_v3(
                    x[i], w_kn, layer_idx=layer_idx, n_start=lo, n_len=hi - lo,
                    out_dtype=out_dtype, use_pallas=False,
                )
                for i, (lo, hi) in enumerate(pairwise(cuts))
            ], axis=-1)
        w2d = w_kn[layer_idx] if is_3d else w_kn
        if n_off != 0 or n_dim != n_total:
            w2d = w2d[:, n_off : n_off + n_dim]
        acc = lax.dot_general(
            x.astype(jnp.bfloat16),
            w2d.astype(jnp.bfloat16),
            (((x.ndim - 1,), (0,)), ((), ())),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
        return acc if out_dtype == jnp.float32 else _round_bf16(acc)

    bm = ((m_orig + 7) // 8) * 8
    pad_m = bm - m_orig
    bk, bn = _select_bf16_dense_tiles(k_dim, n_dim, n_off)
    if controlled_qkv:
        # Columns 0..12 use Q (including gate, relative and sink), 13..14
        # use K and 15..16 use V. Select at DMA time, not per MXU element.
        bn = TPU_LANES
        q_tiles = MINI_GLOBAL_QRGS_COLS // bn
        kv_tiles = LOCAL_KV_DIM // bn

        def stream(ni, ki, ls):
            src = jnp.where(ni < q_tiles, 0, jnp.where(ni < q_tiles + kv_tiles, 1, 2))
            return src, 0, 0

        x_p = x.astype(jnp.bfloat16)
        if pad_m:
            x_p = jnp.pad(x_p, ((0, 0), (0, pad_m), (0, 0)))
        x_spec = pl.BlockSpec((None, bm, k_dim), stream)
    else:
        x_2d = x.reshape(m_orig, k_dim).astype(jnp.bfloat16)
        x_p = jnp.pad(x_2d, ((0, pad_m), (0, 0))) if pad_m > 0 else x_2d
        x_spec = pl.BlockSpec((bm, k_dim), lambda ni, ki, ls: (0, 0))
    nk = k_dim // bk
    nn = n_dim // bn
    n_blk_start = n_off // bn
    l_arr = jnp.asarray([0 if layer_idx is None else layer_idx], dtype=jnp.int32)

    def _kfn(l_s, x_ref, w_ref, o_ref, acc_scr):
        ki = pl.program_id(1)

        @pl.when(ki == 0)
        def _zero():
            acc_scr[...] = jnp.zeros((bm, bn), dtype=jnp.float32)

        xk = x_ref[:, pl.ds(ki * bk, bk)]
        wt = w_ref[0] if is_3d else w_ref[...]
        acc_scr[...] = acc_scr[...] + lax.dot(
            xk, wt, precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32
        )

        @pl.when(ki == nk - 1)
        def _store():
            val = acc_scr[...]
            o_ref[...] = val if out_dtype == jnp.float32 else val.astype(out_dtype)

    w_spec = (
        pl.BlockSpec((1, bk, bn), lambda ni, ki, ls: (ls[0], ki, n_blk_start + ni))
        if is_3d
        else pl.BlockSpec((bk, bn), lambda ni, ki, ls: (ki, n_blk_start + ni))
    )
    out_bytes = 4 if out_dtype == jnp.float32 else 2
    cost_est = pl.CostEstimate(
        flops=2 * bm * k_dim * n_dim,
        transcendentals=0,
        bytes_accessed=(bm * k_dim * 2 * (3 if controlled_qkv else 1)) + (k_dim * n_dim * 2) + (bm * n_dim * out_bytes),
    )
    y_pad = pl.pallas_call(
        _kfn,
        out_shape=jax.ShapeDtypeStruct((bm, n_dim), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(nn, nk),
            in_specs=[x_spec, w_spec],
            out_specs=pl.BlockSpec((bm, bn), lambda ni, ki, ls: (0, ni)),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        ),
        compiler_params=_mosaic_cparams(("parallel", "arbitrary"), vmem_limit_bytes=48 * 1024 * 1024),
        cost_estimate=cost_est,
    )(l_arr, x_p, w_kn.astype(jnp.bfloat16))
    y_2d = y_pad[:m_orig] if pad_m > 0 else y_pad
    return y_2d.reshape(lead_shape + (n_dim,))


def mini_global_qkv_dense_pallas(
    qkv_in: jax.Array,      # (3, M, 2304) bf16
    w_qrg: jax.Array,       # (L, 2304, 1664) bf16
    w_kwd: jax.Array,       # (L, 2304, 384) bf16
    w_vwd: jax.Array,       # (L, 2304, 384) bf16
    *,
    layer_idx: jax.Array | int,
    use_pallas: bool | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Single Dual-TC double-buffered Pallas call for Global Q/R/Gate/Sink + K/dyn + V/dyn (`1 <= M <= 128`).

    Replaces 3 separate `bf16_dense_pallas_v3` launches and 3 `(8, 2304)` input slice/squeezes per
    global visit (16 fewer Pallas launches + 8 fewer squeeze fusions across the 8 global visits).
    """
    m_orig = int(qkv_in.shape[1])
    k_dim = int(qkv_in.shape[2])
    eff_pallas = _should_use_pallas(use_pallas)
    if (not eff_pallas) or m_orig == 0 or m_orig > 128 or k_dim != HIDDEN_SIZE:
        qrg_s = bf16_dense_pallas_v3(qkv_in[0], w_qrg, layer_idx=layer_idx, out_dtype=jnp.bfloat16, use_pallas=use_pallas)
        k_wd = bf16_dense_pallas_v3(qkv_in[1], w_kwd, layer_idx=layer_idx, out_dtype=jnp.bfloat16, use_pallas=use_pallas)
        v_wd = bf16_dense_pallas_v3(qkv_in[2], w_vwd, layer_idx=layer_idx, out_dtype=jnp.bfloat16, use_pallas=use_pallas)
        return qrg_s, k_wd, v_wd

    bm = ((m_orig + 7) // 8) * 8
    pad_m = bm - m_orig
    x_p = jnp.pad(qkv_in.astype(jnp.bfloat16), ((0, 0), (0, pad_m), (0, 0))) if pad_m > 0 else qkv_in.astype(jnp.bfloat16)
    q_tiles = MINI_GLOBAL_QRGS_COLS // TPU_LANES     # 13
    kv_tiles = MINI_GLOBAL_KV_DYN_COLS // TPU_LANES  # 3
    total_tiles = q_tiles + 2 * kv_tiles             # 19
    bk = 768  # 2304 / 768 = 3
    nk = k_dim // bk
    l_arr = jnp.asarray([layer_idx], dtype=jnp.int32)

    def _kfn(l_s, x_ref, wq_hbm, wk_hbm, wv_hbm, oq_hbm, ok_hbm, ov_hbm, w_buf, o_buf, sem):
        ni = pl.program_id(0)
        l = l_s[0]
        is_q = ni < jnp.int32(q_tiles)
        is_k = (~is_q) & (ni < jnp.int32(q_tiles + kv_tiles))
        is_v = ni >= jnp.int32(q_tiles + kv_tiles)
        c_q = ni * jnp.int32(TPU_LANES)
        c_k = (ni - jnp.int32(q_tiles)) * jnp.int32(TPU_LANES)
        c_v = (ni - jnp.int32(q_tiles + kv_tiles)) * jnp.int32(TPU_LANES)

        def _start_w(sl: int, ki: int):
            k0 = ki * bk

            @pl.when(is_q)
            def _sq():
                pltpu.make_async_copy(wq_hbm.at[l, pl.ds(k0, bk), pl.ds(c_q, TPU_LANES)], w_buf.at[sl], sem.at[sl]).start()

            @pl.when(is_k)
            def _sk():
                pltpu.make_async_copy(wk_hbm.at[l, pl.ds(k0, bk), pl.ds(c_k, TPU_LANES)], w_buf.at[sl], sem.at[sl]).start()

            @pl.when(is_v)
            def _sv():
                pltpu.make_async_copy(wv_hbm.at[l, pl.ds(k0, bk), pl.ds(c_v, TPU_LANES)], w_buf.at[sl], sem.at[sl]).start()

        def _wait_w(sl: int, ki: int):
            k0 = ki * bk

            @pl.when(is_q)
            def _wq():
                pltpu.make_async_copy(wq_hbm.at[l, pl.ds(k0, bk), pl.ds(c_q, TPU_LANES)], w_buf.at[sl], sem.at[sl]).wait()

            @pl.when(is_k)
            def _wk():
                pltpu.make_async_copy(wk_hbm.at[l, pl.ds(k0, bk), pl.ds(c_k, TPU_LANES)], w_buf.at[sl], sem.at[sl]).wait()

            @pl.when(is_v)
            def _wv():
                pltpu.make_async_copy(wv_hbm.at[l, pl.ds(k0, bk), pl.ds(c_v, TPU_LANES)], w_buf.at[sl], sem.at[sl]).wait()

        _start_w(0, 0)
        acc = jnp.zeros((bm, TPU_LANES), dtype=jnp.float32)
        for ki in range(nk):
            sl = ki & 1
            if ki + 1 < nk:
                _start_w(1 - sl, ki + 1)
            _wait_w(sl, ki)
            xk = x_ref[:, pl.ds(ki * bk, bk)]
            acc = acc + lax.dot(xk, w_buf[sl], precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)

        o_buf[...] = acc.astype(jnp.bfloat16)

        @pl.when(is_q)
        def _oq():
            cp = pltpu.make_async_copy(o_buf, oq_hbm.at[:, pl.ds(c_q, TPU_LANES)], sem.at[2])
            cp.start()
            cp.wait()

        @pl.when(is_k)
        def _ok():
            cp = pltpu.make_async_copy(o_buf, ok_hbm.at[:, pl.ds(c_k, TPU_LANES)], sem.at[2])
            cp.start()
            cp.wait()

        @pl.when(is_v)
        def _ov():
            cp = pltpu.make_async_copy(o_buf, ov_hbm.at[:, pl.ds(c_v, TPU_LANES)], sem.at[2])
            cp.start()
            cp.wait()

    def _x_idx(ni, ls):
        return jnp.where(ni < q_tiles, 0, jnp.where(ni < q_tiles + kv_tiles, 1, 2)), 0, 0

    qrg_p, kwd_p, vwd_p = pl.pallas_call(
        _kfn,
        name="mini_global_qkv_dense",
        out_shape=[
            jax.ShapeDtypeStruct((bm, MINI_GLOBAL_QRGS_COLS), jnp.bfloat16),
            jax.ShapeDtypeStruct((bm, MINI_GLOBAL_KV_DYN_COLS), jnp.bfloat16),
            jax.ShapeDtypeStruct((bm, MINI_GLOBAL_KV_DYN_COLS), jnp.bfloat16),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(total_tiles,),
            in_specs=[
                pl.BlockSpec((None, bm, k_dim), _x_idx),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            scratch_shapes=[
                pltpu.VMEM((2, bk, TPU_LANES), jnp.bfloat16),
                pltpu.VMEM((bm, TPU_LANES), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((3,)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=32 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=2 * bm * k_dim * (MINI_GLOBAL_QRGS_COLS + 2 * MINI_GLOBAL_KV_DYN_COLS),
            transcendentals=0,
            bytes_accessed=3 * bm * k_dim * 2 + k_dim * (MINI_GLOBAL_QRGS_COLS + 2 * MINI_GLOBAL_KV_DYN_COLS) * 2,
        ),
    )(l_arr, x_p, w_qrg.astype(jnp.bfloat16), w_kwd.astype(jnp.bfloat16), w_vwd.astype(jnp.bfloat16))
    if pad_m > 0:
        return qrg_p[:m_orig], kwd_p[:m_orig], vwd_p[:m_orig]
    return qrg_p, kwd_p, vwd_p


def bf16_dense_nk_pallas(
    x: jax.Array,      # (..., K) bf16
    w_nk: jax.Array,   # (N, K) bf16 (e.g. vocab-sharded unembed (50256, 2304))
    *,
    out_dtype: jnp.dtype = jnp.float32,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Dual-TC double-buffered Pallas BF16 `(M, K) @ (N, K).T` for `1 <= M <= 128`.

    Eliminates slow unaligned XLA `convolution` lowering on Mini's `50256 x 2304` unembed and DSpark
    `base_logits` (`50256 = 98 * 512 + 80`) by streaming double-buffered `(512, 1152)` tiles across
    both TensorCores (`nk=2` vs `9`) with 100% DMA/MXU overlap and zero full-matrix padding copy.
    """
    lead_shape = x.shape[:-1]
    k_dim = int(x.shape[-1])
    n_dim = int(w_nk.shape[0])
    m_orig = math.prod(lead_shape)
    eff_pallas = _should_use_pallas(use_pallas)
    if (
        (not eff_pallas)
        or m_orig == 0
        or m_orig > 128
        or k_dim < 128
        or n_dim < 128
        or (k_dim % 128 != 0)
        or (int(w_nk.shape[1]) != k_dim)
    ):
        acc = lax.dot_general(
            x.astype(jnp.bfloat16),
            w_nk.astype(jnp.bfloat16),
            (((x.ndim - 1,), (1,)), ((), ())),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
        return acc if out_dtype == jnp.float32 else _round_bf16(acc)

    bm = ((m_orig + 7) // 8) * 8
    pad_m = bm - m_orig
    x_2d = x.reshape(m_orig, k_dim).astype(jnp.bfloat16)
    x_p = jnp.pad(x_2d, ((0, pad_m), (0, 0))) if pad_m > 0 else x_2d

    bn = 512 if (n_dim >= 512 and (n_dim % 512 == 0 or (n_dim % 512) % 8 == 0)) else 128
    n_rem = n_dim % bn
    if n_rem != 0 and (n_rem % 8 != 0):
        acc = lax.dot_general(
            x.astype(jnp.bfloat16),
            w_nk.astype(jnp.bfloat16),
            (((x.ndim - 1,), (1,)), ((), ())),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
        return acc if out_dtype == jnp.float32 else _round_bf16(acc)

    bk = 128
    for cand_bk in (1152, 768, 512, 384, 256, 128):
        if k_dim % cand_bk == 0 and (bn * cand_bk * 2 * 2) <= 8 * 1024 * 1024:
            bk = cand_bk
            break

    n_full = n_dim // bn
    n_pad = n_full * bn + (bn if n_rem > 0 else 0)
    nn = n_pad // bn
    nk = k_dim // bk
    n_cores = 2 if nn >= 2 else 1
    nn0 = (nn + 1) // 2 if n_cores == 2 else nn

    def _kfn(x_ref, w_hbm, o_hbm, w_buf, o_buf, acc_scr, sem):
        tc = pl.program_id(0)
        ni_start = jnp.where(tc == 0, jnp.int32(0), jnp.int32(nn0))
        my_nn = jnp.where(tc == 0, jnp.int32(nn0), jnp.int32(nn - nn0))
        total_steps = my_nn * jnp.int32(nk)

        def _start_w(sl, ni_val, ki_val):
            n0 = ni_val * jnp.int32(bn)
            k0 = ki_val * jnp.int32(bk)
            if n_rem == 0:
                pltpu.make_async_copy(
                    w_hbm.at[pl.ds(n0, bn), pl.ds(k0, bk)],
                    w_buf.at[sl],
                    sem.at[sl],
                ).start()
            else:
                is_tail = ni_val == jnp.int32(nn - 1)

                @pl.when(~is_tail)
                def _full():
                    pltpu.make_async_copy(
                        w_hbm.at[pl.ds(n0, bn), pl.ds(k0, bk)],
                        w_buf.at[sl],
                        sem.at[sl],
                    ).start()

                @pl.when(is_tail)
                def _tail():
                    w_buf[sl] = jnp.zeros((bn, bk), dtype=jnp.bfloat16)
                    pltpu.make_async_copy(
                        w_hbm.at[pl.ds(n0, n_rem), pl.ds(k0, bk)],
                        w_buf.at[sl, pl.ds(0, n_rem), :],
                        sem.at[sl],
                    ).start()

        def _wait_w(sl, ni_val, ki_val):
            n0 = ni_val * jnp.int32(bn)
            k0 = ki_val * jnp.int32(bk)
            if n_rem == 0:
                pltpu.make_async_copy(
                    w_hbm.at[pl.ds(n0, bn), pl.ds(k0, bk)],
                    w_buf.at[sl],
                    sem.at[sl],
                ).wait()
            else:
                is_tail = ni_val == jnp.int32(nn - 1)

                @pl.when(~is_tail)
                def _full():
                    pltpu.make_async_copy(
                        w_hbm.at[pl.ds(n0, bn), pl.ds(k0, bk)],
                        w_buf.at[sl],
                        sem.at[sl],
                    ).wait()

                @pl.when(is_tail)
                def _tail():
                    pltpu.make_async_copy(
                        w_hbm.at[pl.ds(n0, n_rem), pl.ds(k0, bk)],
                        w_buf.at[sl, pl.ds(0, n_rem), :],
                        sem.at[sl],
                    ).wait()

        def _o_copy(o_sl, ni_val):
            return pltpu.make_async_copy(
                o_buf.at[o_sl],
                o_hbm.at[:, pl.ds(ni_val * jnp.int32(bn), bn)],
                sem.at[2 + o_sl],
            )

        @pl.when(my_nn > jnp.int32(0))
        def _run():
            _start_w(jnp.int32(0), ni_start, jnp.int32(0))

            def _step(st, _):
                sl = st & jnp.int32(1)
                nsl = jnp.int32(1) - sl
                loc_ni = st // jnp.int32(nk)
                ni_val = ni_start + loc_ni
                ki_val = st - loc_ni * jnp.int32(nk)

                @pl.when(st + jnp.int32(1) < total_steps)
                def _prefetch_next():
                    nst = st + jnp.int32(1)
                    nloc = nst // jnp.int32(nk)
                    _start_w(nsl, ni_start + nloc, nst - nloc * jnp.int32(nk))

                @pl.when(ki_val == jnp.int32(0))
                def _zero():
                    acc_scr[...] = jnp.zeros((bm, bn), dtype=jnp.float32)

                _wait_w(sl, ni_val, ki_val)
                xk = x_ref[:, pl.ds(ki_val * jnp.int32(bk), bk)]
                acc_scr[...] = acc_scr[...] + lax.dot_general(
                    xk,
                    w_buf[sl],
                    (((1,), (1,)), ((), ())),
                    precision=lax.Precision.DEFAULT,
                    preferred_element_type=jnp.float32,
                )

                @pl.when(ki_val == jnp.int32(nk - 1))
                def _store():
                    o_sl = loc_ni & jnp.int32(1)

                    @pl.when(loc_ni >= jnp.int32(2))
                    def _wait_prev_o():
                        _o_copy(o_sl, ni_val - jnp.int32(2)).wait()

                    val = acc_scr[...]
                    o_buf[o_sl] = val if out_dtype == jnp.float32 else val.astype(out_dtype)
                    _o_copy(o_sl, ni_val).start()

            lax.fori_loop(0, total_steps, _step, None)
            last_loc = my_nn - jnp.int32(1)
            _o_copy(last_loc & jnp.int32(1), ni_start + last_loc).wait()

            @pl.when(my_nn >= jnp.int32(2))
            def _drain_prev_o():
                prev_loc = my_nn - jnp.int32(2)
                _o_copy(prev_loc & jnp.int32(1), ni_start + prev_loc).wait()

    out_bytes = 4 if out_dtype == jnp.float32 else 2
    y_pad = pl.pallas_call(
        _kfn,
        name="mini_bf16_dense_nk",
        out_shape=jax.ShapeDtypeStruct((bm, n_pad), out_dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(n_cores,),
            in_specs=[
                pl.BlockSpec((bm, k_dim), lambda tc: (0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((2, bn, bk), jnp.bfloat16),
                pltpu.VMEM((2, bm, bn), out_dtype),
                pltpu.VMEM((bm, bn), jnp.float32),
                pltpu.SemaphoreType.DMA((4,)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=48 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=2 * bm * k_dim * n_dim,
            transcendentals=0,
            bytes_accessed=bm * k_dim * 2 + n_dim * k_dim * 2 + bm * n_dim * out_bytes,
        ),
    )(x_p, w_nk.astype(jnp.bfloat16))
    y_2d = y_pad[:m_orig, :n_dim]
    return y_2d.reshape(lead_shape + (n_dim,))


def mini_dspark_markov_greedy_pallas(
    latent: jax.Array,         # (B, R) bf16, R=256
    step_base: jax.Array,      # (B, V_loc) bf16
    fold_weight: jax.Array,    # (R, V_loc) bf16
    fold_bias_8: jax.Array,    # (8, V_loc) bf16 (broadcast once outside K-step loop)
    *,
    valid_limit: jax.Array,    # () int32: number of valid local vocab cols on this chip
    cap: float,
    use_pallas: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Dual-TC double-buffered Pallas Markov greedy step (`(B, R) @ (R, V_loc)` + bias + base + softcap + argmax).

    Eliminates 7x slow XLA `M=1..128` `(256, 50256)` projections AND 7x full-vocab `(B, 50256)` HBM
    round-trips per DSpark step while remaining bit-exact with the reference softcap + argmax.
    Returns `(local_max_val (B,) f32, local_argmax_idx (B,) i32)`.
    """
    bsz, r_dim = int(latent.shape[0]), int(latent.shape[1])
    v_loc = int(fold_weight.shape[1])
    eff_pallas = _should_use_pallas(use_pallas)
    bn = 512
    nn = v_loc // bn
    n_aligned = nn * bn
    n_rem = v_loc - n_aligned
    if (
        (not eff_pallas)
        or bsz == 0
        or bsz > 128
        or r_dim < 128
        or (r_dim % 128 != 0)
        or nn < 2
    ):
        delta = (
            lax.dot_general(
                latent.astype(jnp.bfloat16),
                fold_weight.astype(jnp.bfloat16),
                (((1,), (0,)), ((), ())),
                precision=lax.Precision.DEFAULT,
                preferred_element_type=jnp.float32,
            )
            + fold_bias_8[0].astype(jnp.float32)[None, :]
        )
        summed = (step_base.astype(jnp.float32) + delta).astype(jnp.bfloat16).astype(jnp.float32)
        logits = (jnp.float32(cap) * jnp.tanh(summed / jnp.float32(cap))).astype(jnp.bfloat16)
        valid_v = jnp.arange(v_loc, dtype=jnp.int32)[None, :] < valid_limit
        masked = jnp.where(valid_v, logits.astype(jnp.float32), jnp.float32(-jnp.inf))
        return jnp.max(masked, axis=-1), jnp.argmax(masked, axis=-1).astype(jnp.int32)

    bm = ((bsz + 7) // 8) * 8
    pad_b = bm - bsz
    lat_p = jnp.pad(latent.astype(jnp.bfloat16), ((0, pad_b), (0, 0))) if pad_b > 0 else latent.astype(jnp.bfloat16)
    base_p = jnp.pad(step_base.astype(jnp.bfloat16), ((0, pad_b), (0, 0))) if pad_b > 0 else step_base.astype(jnp.bfloat16)
    lim_s = jnp.asarray([valid_limit], dtype=jnp.int32)
    nn0 = (nn + 1) // 2
    cap_f32 = float(cap)
    inv_cap_f32 = float(1.0 / cap)

    def _kfn(
        lim_ref,
        lat_ref,
        base_hbm,
        w_hbm,
        bias_hbm,
        out_v_ref,
        out_i_ref,
        w_buf,
        base_buf,
        bias_buf,
        best_v,
        best_i,
        sem,
    ):
        tc = pl.program_id(0)
        ni_start = jnp.where(tc == 0, jnp.int32(0), jnp.int32(nn0))
        my_nn = jnp.where(tc == 0, jnp.int32(nn0), jnp.int32(nn - nn0))
        v_lim = lim_ref[0]
        lane_iota = lax.broadcasted_iota(jnp.int32, (bm, 128), 1)
        neg_inf = jnp.float32(-jnp.inf)

        def _start_tile(sl, ni_val):
            c0 = ni_val * jnp.int32(bn)
            pltpu.make_async_copy(w_hbm.at[:, pl.ds(c0, bn)], w_buf.at[sl], sem.at[sl]).start()
            pltpu.make_async_copy(base_hbm.at[:, pl.ds(c0, bn)], base_buf.at[sl], sem.at[2 + sl]).start()
            pltpu.make_async_copy(bias_hbm.at[:, pl.ds(c0, bn)], bias_buf.at[sl], sem.at[4 + sl]).start()

        def _wait_tile(sl, ni_val):
            c0 = ni_val * jnp.int32(bn)
            pltpu.make_async_copy(w_hbm.at[:, pl.ds(c0, bn)], w_buf.at[sl], sem.at[sl]).wait()
            pltpu.make_async_copy(base_hbm.at[:, pl.ds(c0, bn)], base_buf.at[sl], sem.at[2 + sl]).wait()
            pltpu.make_async_copy(bias_hbm.at[:, pl.ds(c0, bn)], bias_buf.at[sl], sem.at[4 + sl]).wait()

        best_v[...] = jnp.full((bm, 128), neg_inf, dtype=jnp.float32)
        best_i[...] = jnp.zeros((bm, 128), dtype=jnp.int32)
        lat_tile = lat_ref[...]

        @pl.when(my_nn > jnp.int32(0))
        def _run():
            _start_tile(jnp.int32(0), ni_start)

            def _step(st, _):
                sl = st & jnp.int32(1)
                nsl = jnp.int32(1) - sl
                ni_val = ni_start + st
                c0 = ni_val * jnp.int32(bn)

                @pl.when(st + jnp.int32(1) < my_nn)
                def _pf_next():
                    _start_tile(nsl, ni_val + jnp.int32(1))

                _wait_tile(sl, ni_val)
                delta = lax.dot(
                    lat_tile,
                    w_buf[sl],
                    precision=lax.Precision.DEFAULT,
                    preferred_element_type=jnp.float32,
                )
                bias_row = bias_buf[sl][0:1, :].astype(jnp.float32)
                summed = (base_buf[sl].astype(jnp.float32) + delta + bias_row).astype(jnp.bfloat16).astype(jnp.float32)
                logits = (jnp.float32(cap_f32) * jnp.tanh(summed * jnp.float32(inv_cap_f32))).astype(jnp.bfloat16).astype(jnp.float32)

                bv = best_v[...]
                bi = best_i[...]
                for s in range(bn // 128):
                    col_idx = c0 + jnp.int32(s * 128) + lane_iota
                    v_s = jnp.where(col_idx < v_lim, logits[:, s * 128 : (s + 1) * 128], neg_inf)
                    better = v_s > bv
                    bv = jnp.where(better, v_s, bv)
                    bi = jnp.where(better, col_idx, bi)
                best_v[...] = bv
                best_i[...] = bi

            lax.fori_loop(0, my_nn, _step, None)

        bv_end = best_v[...]
        bi_end = best_i[...]
        rmax = jnp.max(bv_end, axis=1, keepdims=True)
        # Preserve exact lowest-index tie-breaking matching jnp.argmax.
        ridx = jnp.min(jnp.where(bv_end == rmax, bi_end, jnp.int32(0x7FFFFFFF)), axis=1, keepdims=True)
        out_v_ref[0] = jnp.broadcast_to(rmax, (bm, 128))
        out_i_ref[0] = jnp.broadcast_to(ridx, (bm, 128))

    out_v_2tc, out_i_2tc = pl.pallas_call(
        _kfn,
        name="mini_dspark_markov_greedy",
        out_shape=[
            jax.ShapeDtypeStruct((2, bm, 128), jnp.float32),
            jax.ShapeDtypeStruct((2, bm, 128), jnp.int32),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(2,),
            in_specs=[
                pl.BlockSpec((bm, r_dim), lambda tc, l: (0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=[
                pl.BlockSpec((1, bm, 128), lambda tc, l: (tc, 0, 0)),
                pl.BlockSpec((1, bm, 128), lambda tc, l: (tc, 0, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((2, r_dim, bn), jnp.bfloat16),
                pltpu.VMEM((2, bm, bn), jnp.bfloat16),
                pltpu.VMEM((2, 8, bn), jnp.bfloat16),
                pltpu.VMEM((bm, 128), jnp.float32),
                pltpu.VMEM((bm, 128), jnp.int32),
                pltpu.SemaphoreType.DMA((6,)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=32 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=2 * bm * r_dim * n_aligned + 6 * bm * n_aligned,
            transcendentals=bm * n_aligned,
            bytes_accessed=r_dim * n_aligned * 2 + (bm + 1) * n_aligned * 2,
        ),
    )(lim_s, lat_p, base_p, fold_weight.astype(jnp.bfloat16), fold_bias_8.astype(jnp.bfloat16))

    v0 = out_v_2tc[0, :bsz, 0]
    i0 = out_i_2tc[0, :bsz, 0]
    v1 = out_v_2tc[1, :bsz, 0]
    i1 = out_i_2tc[1, :bsz, 0]
    pick1 = v1 > v0
    mv = jnp.where(pick1, v1, v0)
    mi = jnp.where(pick1, i1, i0)

    if n_rem > 0:
        delta_t = (
            lax.dot_general(
                latent.astype(jnp.bfloat16),
                fold_weight[:, n_aligned:].astype(jnp.bfloat16),
                (((1,), (0,)), ((), ())),
                precision=lax.Precision.DEFAULT,
                preferred_element_type=jnp.float32,
            )
            + fold_bias_8[0, n_aligned:].astype(jnp.float32)[None, :]
        )
        sum_t = (step_base[:, n_aligned:].astype(jnp.float32) + delta_t).astype(jnp.bfloat16).astype(jnp.float32)
        log_t = (jnp.float32(cap_f32) * jnp.tanh(sum_t * jnp.float32(inv_cap_f32))).astype(jnp.bfloat16)
        cols_t = jnp.int32(n_aligned) + jnp.arange(n_rem, dtype=jnp.int32)[None, :]
        mask_t = jnp.where(cols_t < valid_limit, log_t.astype(jnp.float32), jnp.float32(-jnp.inf))
        vt = jnp.max(mask_t, axis=-1)
        it = jnp.int32(n_aligned) + jnp.argmax(mask_t, axis=-1).astype(jnp.int32)
        pick_t = vt > mv
        mv = jnp.where(pick_t, vt, mv)
        mi = jnp.where(pick_t, it, mi)
    return mv, mi


def mini_dspark_markov_logits_pallas(
    latent: jax.Array,         # (B, R) bf16, R=256
    step_base: jax.Array,      # (B, V_loc) bf16
    fold_weight: jax.Array,    # (R, V_loc) bf16
    fold_bias_8: jax.Array,    # (8, V_loc) bf16
    *,
    valid_limit: jax.Array,    # () int32
    cap: float,
    neg_inf: float = -1e30,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Dual-TC double-buffered Pallas Markov logit step for stochastic mode -> `(B, V_loc)` f32 masked logits."""
    bsz, r_dim = int(latent.shape[0]), int(latent.shape[1])
    v_loc = int(fold_weight.shape[1])
    eff_pallas = _should_use_pallas(use_pallas)
    bn = 512
    nn = v_loc // bn
    n_aligned = nn * bn
    n_rem = v_loc - n_aligned
    if (
        (not eff_pallas)
        or bsz == 0
        or bsz > 128
        or r_dim < 128
        or (r_dim % 128 != 0)
        or nn < 2
    ):
        delta = (
            lax.dot_general(
                latent.astype(jnp.bfloat16),
                fold_weight.astype(jnp.bfloat16),
                (((1,), (0,)), ((), ())),
                precision=lax.Precision.DEFAULT,
                preferred_element_type=jnp.float32,
            )
            + fold_bias_8[0].astype(jnp.float32)[None, :]
        )
        summed = (step_base.astype(jnp.float32) + delta).astype(jnp.bfloat16).astype(jnp.float32)
        logits = (jnp.float32(cap) * jnp.tanh(summed / jnp.float32(cap))).astype(jnp.bfloat16)
        valid_v = jnp.arange(v_loc, dtype=jnp.int32)[None, :] < valid_limit
        return jnp.where(valid_v, logits.astype(jnp.float32), jnp.float32(neg_inf))

    bm = ((bsz + 7) // 8) * 8
    pad_b = bm - bsz
    lat_p = jnp.pad(latent.astype(jnp.bfloat16), ((0, pad_b), (0, 0))) if pad_b > 0 else latent.astype(jnp.bfloat16)
    base_p = jnp.pad(step_base.astype(jnp.bfloat16), ((0, pad_b), (0, 0))) if pad_b > 0 else step_base.astype(jnp.bfloat16)
    lim_s = jnp.asarray([valid_limit], dtype=jnp.int32)
    nn0 = (nn + 1) // 2
    cap_f32 = float(cap)
    inv_cap_f32 = float(1.0 / cap)
    neg_inf_f32 = float(neg_inf)

    def _kfn(
        lim_ref,
        lat_ref,
        base_hbm,
        w_hbm,
        bias_hbm,
        out_hbm,
        w_buf,
        base_buf,
        bias_buf,
        o_buf,
        sem,
    ):
        tc = pl.program_id(0)
        ni_start = jnp.where(tc == 0, jnp.int32(0), jnp.int32(nn0))
        my_nn = jnp.where(tc == 0, jnp.int32(nn0), jnp.int32(nn - nn0))
        v_lim = lim_ref[0]
        col_iota = lax.broadcasted_iota(jnp.int32, (bm, bn), 1)

        def _start_tile(sl, ni_val):
            c0 = ni_val * jnp.int32(bn)
            pltpu.make_async_copy(w_hbm.at[:, pl.ds(c0, bn)], w_buf.at[sl], sem.at[sl]).start()
            pltpu.make_async_copy(base_hbm.at[:, pl.ds(c0, bn)], base_buf.at[sl], sem.at[2 + sl]).start()
            pltpu.make_async_copy(bias_hbm.at[:, pl.ds(c0, bn)], bias_buf.at[sl], sem.at[4 + sl]).start()

        def _wait_tile(sl, ni_val):
            c0 = ni_val * jnp.int32(bn)
            pltpu.make_async_copy(w_hbm.at[:, pl.ds(c0, bn)], w_buf.at[sl], sem.at[sl]).wait()
            pltpu.make_async_copy(base_hbm.at[:, pl.ds(c0, bn)], base_buf.at[sl], sem.at[2 + sl]).wait()
            pltpu.make_async_copy(bias_hbm.at[:, pl.ds(c0, bn)], bias_buf.at[sl], sem.at[4 + sl]).wait()

        def _o_copy(sl, ni_val):
            return pltpu.make_async_copy(
                o_buf.at[sl],
                out_hbm.at[:, pl.ds(ni_val * jnp.int32(bn), bn)],
                sem.at[6 + sl],
            )

        lat_tile = lat_ref[...]

        @pl.when(my_nn > jnp.int32(0))
        def _run():
            _start_tile(jnp.int32(0), ni_start)

            def _step(st, _):
                sl = st & jnp.int32(1)
                nsl = jnp.int32(1) - sl
                ni_val = ni_start + st
                c0 = ni_val * jnp.int32(bn)

                @pl.when(st + jnp.int32(1) < my_nn)
                def _pf_next():
                    _start_tile(nsl, ni_val + jnp.int32(1))

                @pl.when(st >= jnp.int32(2))
                def _wait_prev_o():
                    _o_copy(sl, ni_val - jnp.int32(2)).wait()

                _wait_tile(sl, ni_val)
                delta = lax.dot(
                    lat_tile,
                    w_buf[sl],
                    precision=lax.Precision.DEFAULT,
                    preferred_element_type=jnp.float32,
                )
                bias_row = bias_buf[sl][0:1, :].astype(jnp.float32)
                summed = (base_buf[sl].astype(jnp.float32) + delta + bias_row).astype(jnp.bfloat16).astype(jnp.float32)
                logits = (jnp.float32(cap_f32) * jnp.tanh(summed * jnp.float32(inv_cap_f32))).astype(jnp.bfloat16).astype(jnp.float32)
                o_buf[sl] = jnp.where((c0 + col_iota) < v_lim, logits, jnp.float32(neg_inf_f32))
                _o_copy(sl, ni_val).start()

            lax.fori_loop(0, my_nn, _step, None)
            last_st = my_nn - jnp.int32(1)
            _o_copy(last_st & jnp.int32(1), ni_start + last_st).wait()

            @pl.when(my_nn >= jnp.int32(2))
            def _drain_prev_o():
                prev_st = my_nn - jnp.int32(2)
                _o_copy(prev_st & jnp.int32(1), ni_start + prev_st).wait()

    head = pl.pallas_call(
        _kfn,
        name="mini_dspark_markov_logits",
        out_shape=jax.ShapeDtypeStruct((bm, n_aligned), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(2,),
            in_specs=[
                pl.BlockSpec((bm, r_dim), lambda tc, l: (0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((2, r_dim, bn), jnp.bfloat16),
                pltpu.VMEM((2, bm, bn), jnp.bfloat16),
                pltpu.VMEM((2, 8, bn), jnp.bfloat16),
                pltpu.VMEM((2, bm, bn), jnp.float32),
                pltpu.SemaphoreType.DMA((8,)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=32 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=2 * bm * r_dim * n_aligned + 6 * bm * n_aligned,
            transcendentals=bm * n_aligned,
            bytes_accessed=r_dim * n_aligned * 2 + (bm + 1) * n_aligned * 2 + bm * n_aligned * 4,
        ),
    )(lim_s, lat_p, base_p, fold_weight.astype(jnp.bfloat16), fold_bias_8.astype(jnp.bfloat16))[:bsz]

    if n_rem == 0:
        return head
    delta_t = (
        lax.dot_general(
            latent.astype(jnp.bfloat16),
            fold_weight[:, n_aligned:].astype(jnp.bfloat16),
            (((1,), (0,)), ((), ())),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
        + fold_bias_8[0, n_aligned:].astype(jnp.float32)[None, :]
    )
    sum_t = (step_base[:, n_aligned:].astype(jnp.float32) + delta_t).astype(jnp.bfloat16).astype(jnp.float32)
    log_t = (jnp.float32(cap_f32) * jnp.tanh(sum_t * jnp.float32(inv_cap_f32))).astype(jnp.bfloat16)
    cols_t = jnp.int32(n_aligned) + jnp.arange(n_rem, dtype=jnp.int32)[None, :]
    tail = jnp.where(cols_t < valid_limit, log_t.astype(jnp.float32), jnp.float32(neg_inf_f32))
    return jnp.concatenate([head, tail], axis=-1)


def dspark_swiglu_pallas(
    x: jax.Array,
    gate_up: jax.Array,  # (layers, 2304, 4608), per chip: [gate | up]
    *,
    layer_idx: int,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Project both DSpark FFN halves and apply SwiGLU before writing back to HBM."""
    rows = math.prod(x.shape[:-1])
    k = x.shape[-1]
    n = gate_up.shape[-1] // 2
    if gate_up.ndim != 3 or gate_up.shape[-1] % 2 or gate_up.shape[1] != k:
        raise ValueError("Expected stacked DSpark weights with equal gate and up halves")
    if not (_should_use_pallas(use_pallas) and 0 < rows <= 128 and k == n == HIDDEN_SIZE):
        gu = bf16_dense_pallas_v3(x, gate_up, layer_idx=layer_idx, use_pallas=use_pallas)
        return (jax.nn.silu(gu[..., :n].astype(jnp.float32)) * gu[..., n:].astype(jnp.float32)).astype(jnp.bfloat16)

    # Same two K reductions as the unfused BF16 dense path. Six independent
    # 384-column pairs give three tiles per TensorCore, no weight repacking.
    bm = pl.cdiv(rows, 8) * 8
    bk, bn = 1152, 384
    nk, nn = k // bk, n // bn
    x_2d = x.reshape(rows, k).astype(jnp.bfloat16)
    if rows != bm:
        x_2d = jnp.pad(x_2d, ((0, bm - rows), (0, 0)))

    def kernel(x_ref, gate_ref, up_ref, out_ref, g_acc, u_acc):
        ki = pl.program_id(1)

        @pl.when(ki == 0)
        def init():
            g_acc[...] = jnp.zeros((bm, bn), jnp.float32)
            u_acc[...] = jnp.zeros((bm, bn), jnp.float32)

        xk = x_ref[:, pl.ds(ki * bk, bk)]
        g_acc[...] += lax.dot(xk, gate_ref[...], precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)
        u_acc[...] += lax.dot(xk, up_ref[...], precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)

        @pl.when(ki == nk - 1)
        def store():
            # Keep the BF16 projection boundary before evaluating SiLU in FP32.
            gate = g_acc[...].astype(jnp.bfloat16).astype(jnp.float32)
            up = u_acc[...].astype(jnp.bfloat16).astype(jnp.float32)
            out_ref[...] = (jax.nn.silu(gate) * up).astype(jnp.bfloat16)

    # The two weight refs address disjoint columns of the same shard.
    y = pl.pallas_call(
        kernel,
        name="mini_dspark_gate_up_swiglu",
        out_shape=jax.ShapeDtypeStruct((bm, n), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(nn, nk),
            in_specs=[
                pl.BlockSpec((bm, k), lambda ni, ki: (0, 0)),
                pl.BlockSpec((None, bk, bn), lambda ni, ki: (layer_idx, ki, ni)),
                pl.BlockSpec((None, bk, bn), lambda ni, ki: (layer_idx, ki, ni + nn)),
            ],
            out_specs=pl.BlockSpec((bm, bn), lambda ni, ki: (0, ni)),
            scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32) for _ in range(2)],
        ),
        compiler_params=_mosaic_cparams(("parallel", "arbitrary"), vmem_limit_bytes=48 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=4 * bm * k * n + 2 * bm * n,
            transcendentals=bm * n,
            bytes_accessed=2 * (bm * k + 2 * k * n + bm * n),
        ),
    )(x_2d, gate_up, gate_up)
    return y[:rows].reshape(*x.shape[:-1], n)


# ---------------------------------------------------------------------------
# 2. VMEM-Fused Mini Router (`E=128`, `topk=8`, Exact Log-Sigmoid Softmax)
# ---------------------------------------------------------------------------
def mini_router_jax(
    x: jax.Array,          # (T, 2304) bf16
    router_w_kn: jax.Array,  # (L, 2304, 128) or (2304, 128) bf16
    router_b: jax.Array,   # (L, 128) or (128,) f32
    *,
    layer_idx: jax.Array | int | None = None,
    valid_tok: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Exact pure-JAX reference for Mini's `E=128, topk=8` log-sigmoid router."""
    w2d = router_w_kn[layer_idx] if router_w_kn.ndim == 3 else router_w_kn
    b1d = router_b[layer_idx] if router_b.ndim == 2 else router_b
    logits = lax.dot_general(
        x.astype(jnp.bfloat16),
        w2d.astype(jnp.bfloat16),
        (((1,), (0,)), ((), ())),
        precision=lax.Precision.DEFAULT,
        preferred_element_type=jnp.float32,
    )
    scores = jax.nn.sigmoid(logits)
    sel = scores + b1d.astype(jnp.float32)[None, :]
    sel = jnp.where(sel > ROUTER_CLAMP_NEG, sel, jnp.float32(ROUTER_CLAMP_NEG))
    _, ids = lax.top_k(sel, NUM_EXPERTS_PER_TOK)
    selected = jnp.take_along_axis(logits, ids, axis=-1)
    logp = jnp.minimum(selected, jnp.float32(0.0)) - jnp.log1p(jnp.exp(-jnp.abs(selected)))
    peak = jnp.max(logp, axis=-1, keepdims=True)
    shifted = jnp.exp(logp - peak)
    a, b0, c, d, e, f, g, h = jnp.split(shifted, 8, axis=-1)
    total = ((a + c) + (b0 + d)) + ((e + g) + (f + h))
    weights = jnp.exp(logp - (peak + jnp.log(total))) * jnp.float32(ROUTE_SCALE)
    if valid_tok is not None:
        v = valid_tok.astype(jnp.bool_)[:, None]
        ids = jnp.where(v, ids, jnp.int32(-1))
        weights = jnp.where(v, weights, jnp.float32(0.0))
    return ids.astype(jnp.int32), weights.astype(jnp.float32)


def mini_router_pallas(
    x: jax.Array,            # (T, 2304) bf16
    router_w_kn: jax.Array,  # (L, 2304, 128) bf16
    router_b: jax.Array,     # (L, 128) f32
    *,
    layer_idx: jax.Array | int,
    valid_tok: jax.Array | None = None,
    use_pallas: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Single VMEM Pallas kernel for Mini's `E=128, topk=8` router (eliminates K-group & bitonic sort)."""
    t_orig, k_dim = int(x.shape[0]), int(x.shape[1])
    if t_orig == 0:
        return jnp.empty((0, NUM_EXPERTS_PER_TOK), dtype=jnp.int32), jnp.empty((0, NUM_EXPERTS_PER_TOK), dtype=jnp.float32)
    if (not _should_use_pallas(use_pallas)) or k_dim % 128 != 0 or int(router_w_kn.shape[-1]) != 128:
        return mini_router_jax(x, router_w_kn, router_b, layer_idx=layer_idx, valid_tok=valid_tok)

    if t_orig <= 8:
        block_t = 8
    elif t_orig <= 32:
        block_t = 16
    elif t_orig <= 256:
        block_t = 64
    else:
        block_t = 128
    n_grid = pl.cdiv(t_orig, block_t)
    t_pad = n_grid * block_t
    pad_t = t_pad - t_orig
    x_in = jnp.pad(x.astype(jnp.bfloat16), ((0, pad_t), (0, 0))) if pad_t > 0 else x.astype(jnp.bfloat16)

    if valid_tok is not None:
        v_i32 = valid_tok.astype(jnp.int32)
        v_pad = jnp.pad(v_i32, (0, pad_t), constant_values=0) if pad_t > 0 else v_i32
    else:
        v_pad = (jnp.arange(t_pad, dtype=jnp.int32) < t_orig).astype(jnp.int32)

    l_arr = jnp.asarray([layer_idx], dtype=jnp.int32)
    b_8 = jnp.broadcast_to(router_b[:, None, :].astype(jnp.float32), (router_b.shape[0], 8, 128))

    def _kfn(l_s, v_s, x_ref, w_ref, b_ref, ids_ref, w_out_ref):
        pid = pl.program_id(0)
        row_v_i32 = jnp.stack([v_s[pid * block_t + r] for r in range(block_t)], axis=0)
        row_valid = row_v_i32 != 0

        logits = lax.dot(
            x_ref[...],
            w_ref[0],
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )  # (block_t, 128) f32
        probs = jax.nn.sigmoid(logits)
        b_row = jnp.broadcast_to(b_ref[0, 0:1, :], (block_t, 128))
        sel = probs + b_row
        sel = jnp.where(sel > jnp.float32(ROUTER_CLAMP_NEG), sel, jnp.float32(ROUTER_CLAMP_NEG))

        iota = lax.broadcasted_iota(jnp.int32, (block_t, 128), 1)
        masked_val = jnp.finfo(jnp.float32).min
        sel_logits: list[jax.Array] = []
        sel_ids: list[jax.Array] = []
        for _ in range(NUM_EXPERTS_PER_TOK):
            m = jnp.max(sel, axis=1, keepdims=True)
            idx = jnp.min(jnp.where(sel == m, iota, jnp.int32(127)), axis=1)  # (block_t,)
            hit = iota == idx[:, None]
            l_j = jnp.sum(jnp.where(hit, logits, jnp.float32(0.0)), axis=1)
            sel_ids.append(idx)
            sel_logits.append(l_j)
            sel = jnp.where(hit, masked_val, sel)

        # Mini's exact log-sigmoid softmax normalization in FP32
        logps = [
            jnp.minimum(lj, jnp.float32(0.0)) - jnp.log1p(jnp.exp(-jnp.abs(lj)))
            for lj in sel_logits
        ]
        peak = logps[0]
        for j in range(1, NUM_EXPERTS_PER_TOK):
            peak = jnp.maximum(peak, logps[j])
        shifted = [jnp.exp(lp - peak) for lp in logps]
        total = ((shifted[0] + shifted[2]) + (shifted[1] + shifted[3])) + (
            (shifted[4] + shifted[6]) + (shifted[5] + shifted[7])
        )
        log_denom = peak + jnp.log(total)
        scale_f32 = jnp.float32(ROUTE_SCALE)
        for j in range(NUM_EXPERTS_PER_TOK):
            ids_j = jnp.where(row_valid, sel_ids[j], jnp.int32(-1))
            w_j = jnp.where(row_valid, jnp.exp(logps[j] - log_denom) * scale_f32, jnp.float32(0.0))
            ids_ref[:, j] = ids_j
            w_out_ref[:, j] = w_j

    ids_pad, w_pad = pl.pallas_call(
        _kfn,
        out_shape=[
            jax.ShapeDtypeStruct((t_pad, NUM_EXPERTS_PER_TOK), jnp.int32),
            jax.ShapeDtypeStruct((t_pad, NUM_EXPERTS_PER_TOK), jnp.float32),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(n_grid,),
            in_specs=[
                pl.BlockSpec((block_t, k_dim), lambda p, ls, vs: (p, 0)),
                pl.BlockSpec((1, k_dim, 128), lambda p, ls, vs: (ls[0], 0, 0)),
                pl.BlockSpec((1, 8, 128), lambda p, ls, vs: (ls[0], 0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((block_t, NUM_EXPERTS_PER_TOK), lambda p, ls, vs: (p, 0)),
                pl.BlockSpec((block_t, NUM_EXPERTS_PER_TOK), lambda p, ls, vs: (p, 0)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=pl.CostEstimate(
            flops=2 * t_pad * k_dim * 128,
            transcendentals=t_pad * (128 + 24),
            bytes_accessed=t_pad * k_dim * 2 + k_dim * 128 * 2 + t_pad * 64,
        ),
    )(l_arr, v_pad, x_in, router_w_kn.astype(jnp.bfloat16), b_8)
    if pad_t > 0:
        return ids_pad[:t_orig], w_pad[:t_orig]
    return ids_pad, w_pad


# ---------------------------------------------------------------------------
# 3. Bit-Exact Fast NVFP4 / MXFP8 Activation Quant-Dequant (XLA & In-VMEM)
# ---------------------------------------------------------------------------
def _round_e4m3fn_nonneg_f32(s: jax.Array) -> jax.Array:
    """Bit-exact `jnp.minimum(s, 448.0).astype(float8_e4m3fn).astype(f32)` for s >= 0 (zero f8 op)."""
    sc = jnp.minimum(jnp.maximum(s, jnp.float32(0.0)), jnp.float32(448.0))
    bits = lax.bitcast_convert_type(sc, jnp.int32)
    rne_bias = jnp.int32(0x7FFFF) + ((bits >> 20) & jnp.int32(1))
    norm_f32 = lax.bitcast_convert_type((bits + rne_bias) & jnp.int32(~0xFFFFF), jnp.float32)
    sub_f32 = jnp.rint(sc * jnp.float32(512.0)) * jnp.float32(2.0**-9)
    return jnp.where(sc < jnp.float32(2.0**-6), sub_f32, norm_f32)


def quantize_dequantize_nvfp4_bf16(x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact Four-Over-Six NVFP4 activation quant-dequant -> `(x_bf16, outer_amax, outer_denom)`.

    Bit-identical to `q = quantize_nvfp4(x); (_nvfp4_decode_act(q.codes, q.scale_bits), q.outer_amax, q.outer_denominator)`
    while completely eliminating nibble packing and bit-unpacking.
    """
    blocks = _blocks(x, 16)
    bits = jnp.abs(blocks).view(jnp.int32)
    row_bits = jnp.max(bits, axis=(-2, -1))[..., None]
    denominator = jnp.float32(1536.0)
    lift = row_bits.view(jnp.float32) < (1536.0 * 2.0**-117)
    shift = jnp.where(lift, 126, 0)
    magnitude = _scaled_magnitude(bits, shift[..., None])
    peaks = jnp.max(magnitude, axis=-1)
    amax = jnp.max(peaks, axis=-1, keepdims=True)
    cap = jnp.finfo(jnp.float32).max * jnp.where(lift, 2.0**-126, 1.0)

    def round_tiny(value, lifted):
        return jnp.where(lifted, jnp.rint(value * (1 << 23)) * 2.0**-23, value)

    encode = jnp.minimum(denominator / amax, cap)
    decode = round_tiny(1.0 / encode, lift)
    outer = round_tiny(amax * jnp.float32(1.0 / 1536.0), lift)

    def candidate(reciprocal: float):
        scale = peaks * (encode * jnp.float32(reciprocal))
        sf = _round_e4m3fn_nonneg_f32(scale)
        step = round_tiny(sf * decode, lift)
        inverse = jnp.minimum(1.0 / step, cap)
        scaled = magnitude * inverse[..., None]
        tiny_zero = (bits < (1 << 23)) & (sf[..., None] == 0.0)
        scaled = jnp.where(tiny_zero, bits * (float(jnp.finfo(jnp.float32).max) * 2.0**-149), scaled)
        q = _e2m1_magnitude(scaled)
        lvl = _e2m1_level(q)
        prod_sf = lvl * sf[..., None]
        reconstructed = round_tiny(prod_sf * outer[..., None], lift[..., None])
        error = jnp.abs(reconstructed - magnitude)
        for _ in range(4):
            error = error[..., ::2] + error[..., 1::2]
        return error[..., 0], prod_sf

    err6, val6 = candidate(1.0 / 6.0)
    err4, val4 = candidate(1.0 / 4.0)
    use4 = err4 < err6
    abs_val = jnp.where(use4[..., None], val4, val6)
    sign_f = jnp.where(jnp.signbit(blocks), jnp.float32(-1.0), jnp.float32(1.0))
    decoded = _round_bf16(abs_val * sign_f).reshape(*blocks.shape[:-2], blocks.shape[-2] * 16)
    return decoded, row_bits.view(jnp.float32).reshape(*blocks.shape[:-2]), denominator


def quantize_dequantize_mxfp8_bf16(x: jax.Array) -> jax.Array:
    """Exact UE8M0 MXFP8 activation quant-dequant -> `x_bf16` (zero uint8 pack/unpack)."""
    blocks = _blocks(x, 32)
    bits = jnp.abs(blocks).view(jnp.int32)
    peaks = jnp.max(bits, axis=-1)
    raw = _product_bits(peaks, jnp.float32(1.0 / 448.0))
    exponent = (raw + 0x7FFFFF) >> 23
    scale = jnp.where(raw <= 0x400000, 0, exponent)
    magnitude = _scaled_magnitude(bits, 127 - scale[..., None])
    val_f32 = _round_e4m3fn_nonneg_f32(magnitude)
    # Reconstruct exact BF16 value * 2^(scale - 127)
    val_scaled = jnp.ldexp(val_f32, scale[..., None] - 127)
    sign_f = jnp.where(jnp.signbit(blocks), jnp.float32(-1.0), jnp.float32(1.0))
    return _round_bf16(val_scaled * sign_f).reshape(*blocks.shape[:-2], blocks.shape[-2] * 32)


def _block16_reduce_vmem(x: jax.Array, op) -> jax.Array:
    """Mosaic-native exact 16-lane group reduction on `(TR, 128)` VREGs via 4-step `pltpu.roll` butterfly."""
    lane = lax.broadcasted_iota(jnp.int32, x.shape, 1)
    y = x
    for s in (1, 2, 4, 8):
        partner = jnp.where((lane & s) == 0, pltpu.roll(y, 128 - s, axis=1), pltpu.roll(y, s, axis=1))
        y = op(y, partner)
    return y


def _block32_reduce_vmem(x: jax.Array, op) -> jax.Array:
    """Mosaic-native exact 32-lane group reduction on `(TR, 128)` VREGs via 5-step `pltpu.roll` butterfly."""
    lane = lax.broadcasted_iota(jnp.int32, x.shape, 1)
    y = x
    for s in (1, 2, 4, 8, 16):
        partner = jnp.where((lane & s) == 0, pltpu.roll(y, 128 - s, axis=1), pltpu.roll(y, s, axis=1))
        y = op(y, partner)
    return y


def _vmem_nvfp4_chunk128(
    mag: jax.Array,        # (TR, 128) f32 nonnegative (abs of bf16 input)
    is_neg: jax.Array,     # (TR, 128) bool signbit
    encode: jax.Array,     # (TR, 1) f32 (1536 / row_amax, or 0 for zero rows)
    decode: jax.Array,     # (TR, 1) f32 (1 / encode)
    outer: jax.Array,      # (TR, 1) f32 (row_amax / 1536)
) -> jax.Array:
    """Exact Four-Over-Six NVFP4 quant-dequant on one `(TR, 128)` VMEM chunk -> `(TR, 128)` bf16."""
    flt_max = jnp.float32(jnp.finfo(jnp.float32).max)
    peaks = _block16_reduce_vmem(mag, jnp.maximum)  # (TR, 128) f32

    def _cand(recip: float):
        scale = peaks * (encode * jnp.float32(recip))
        sf = _round_e4m3fn_nonneg_f32(scale)
        step = sf * decode
        inv = jnp.where(step > jnp.float32(0.0), jnp.minimum(jnp.float32(1.0) / jnp.maximum(step, jnp.float32(1e-38)), flt_max), flt_max)
        sc = mag * inv
        q = (
            (sc > jnp.float32(0.25)).astype(jnp.int32)
            + (sc >= jnp.float32(0.75)).astype(jnp.int32)
            + (sc > jnp.float32(1.25)).astype(jnp.int32)
            + (sc >= jnp.float32(1.75)).astype(jnp.int32)
            + (sc > jnp.float32(2.5)).astype(jnp.int32)
            + (sc >= jnp.float32(3.5)).astype(jnp.int32)
            + (sc > jnp.float32(5.0)).astype(jnp.int32)
        )
        qf = q.astype(jnp.float32)
        lvl = jnp.where(q == 7, jnp.float32(6.0), jnp.maximum(qf * jnp.float32(0.5), qf - jnp.float32(2.0)))
        prod_sf = lvl * sf
        recon = prod_sf * outer
        err = _block16_reduce_vmem(jnp.abs(recon - mag), jnp.add)
        return err, prod_sf

    err6, val6 = _cand(1.0 / 6.0)
    err4, val4 = _cand(1.0 / 4.0)
    abs_val = jnp.where(err4 < err6, val4, val6)
    signed = jnp.where(is_neg, -abs_val, abs_val)
    return signed.astype(jnp.bfloat16)


def _vmem_mxfp8_chunk128(
    mag: jax.Array,     # (TR, 128) f32 nonnegative
    is_neg: jax.Array,  # (TR, 128) bool
) -> jax.Array:
    """Exact UE8M0 MXFP8 quant-dequant on one `(TR, 128)` VMEM chunk -> `(TR, 128)` bf16."""
    peaks = _block32_reduce_vmem(mag, jnp.maximum)  # (TR, 128) f32
    raw = lax.bitcast_convert_type(peaks * jnp.float32(1.0 / 448.0), jnp.int32)
    exp = (raw + jnp.int32(0x7FFFFF)) >> 23
    scale = jnp.where(raw <= jnp.int32(0x400000), jnp.int32(0), jnp.minimum(exp, jnp.int32(254)))
    # Power-of-two scale multiplier `2^(scale - 127)` and its inverse `2^(127 - scale)` in FP32.
    inv_exp = jnp.clip(jnp.int32(254) - scale, jnp.int32(1), jnp.int32(254))
    inv_mul = lax.bitcast_convert_type(inv_exp << 23, jnp.float32)
    fwd_mul = jnp.where(
        scale == 0,
        jnp.float32(2.0**-127),
        lax.bitcast_convert_type(scale << 23, jnp.float32),
    )
    scaled_mag = jnp.where(scale == 0, mag * jnp.float32(2.0**127), mag * inv_mul)
    val_f32 = _round_e4m3fn_nonneg_f32(scaled_mag) * fwd_mul
    return jnp.where(is_neg, -val_f32, val_f32).astype(jnp.bfloat16)


def _vmem_quantize_x_w13(
    x_vmem,  # VMEM (TR, 2304) bf16 (modified in-place -> exact NVFP4/MXFP8 decoded bf16)
    *,
    is_nvfp4: bool,
) -> jax.Array:
    """In-VMEM exact W13 activation quant-dequant on `(TR, 2304) bf16` -> returns `row_amax (TR, 1)`."""
    tr = int(x_vmem.shape[0])
    if is_nvfp4:
        row_amax = jnp.zeros((tr, 1), dtype=jnp.float32)
        for c in range(HIDDEN_SIZE // 128):  # 18 chunks of 128
            c0 = c * 128
            xf = x_vmem[:, pl.ds(c0, 128)].astype(jnp.float32)
            row_amax = jnp.maximum(row_amax, jnp.max(jnp.abs(xf), axis=1, keepdims=True))
        flt_max = jnp.float32(jnp.finfo(jnp.float32).max)
        nz = row_amax > jnp.float32(0.0)
        safe_amax = jnp.where(nz, row_amax, jnp.float32(1.0))
        encode = jnp.where(nz, jnp.minimum(jnp.float32(1536.0) / safe_amax, flt_max), jnp.float32(0.0))
        decode = jnp.where(nz, jnp.float32(1.0) / jnp.maximum(encode, jnp.float32(1e-38)), jnp.float32(0.0))
        outer = row_amax * jnp.float32(1.0 / 1536.0)
        for c in range(HIDDEN_SIZE // 128):
            c0 = c * 128
            xf = x_vmem[:, pl.ds(c0, 128)].astype(jnp.float32)
            x_vmem[:, pl.ds(c0, 128)] = _vmem_nvfp4_chunk128(
                jnp.abs(xf), xf < jnp.float32(0.0), encode, decode, outer
            )
        return row_amax

    for c in range(HIDDEN_SIZE // 128):
        c0 = c * 128
        xf = x_vmem[:, pl.ds(c0, 128)].astype(jnp.float32)
        x_vmem[:, pl.ds(c0, 128)] = _vmem_mxfp8_chunk128(jnp.abs(xf), xf < jnp.float32(0.0))
    return jnp.ones((tr, 1), dtype=jnp.float32)


def _vmem_accum_nvfp4_col_chunk(
    x_ref,          # VMEM (BM, K) bf16
    w_i4_ref,       # VMEM (K, N) int4 (raw 4-bit E2M1 nibble)
    w_sc_ref,       # VMEM (K // 16, N) bf16 (exact 64.0 * signed E4M3FN scale)
    *,
    bm: int,
    k_dim: int,
    n_off: int,
    bn: int = 384,
) -> jax.Array:
    """Spill-free 128-K MXU accumulate over packed NVFP4 `(K, bn)` via hardware E4M3FN unpack -> `(BM, bn)` f32."""
    acc = jnp.zeros((bm, bn), dtype=jnp.float32)
    for k_blk in range(k_dim // 128):
        k0 = k_blk * 128
        g0 = k_blk * 8
        xk = x_ref[:, pl.ds(k0, 128)]
        sc_8 = w_sc_ref[pl.ds(g0, 8), pl.ds(n_off, bn)].astype(jnp.float32)
        # Bit-exact E2M1 -> E4M3FN hardware identity: `(q_u8 << 2) & 0x9C` maps all 16 E2M1
        # nibbles (including subnormal ±0.0, ±0.5) to exact `E2M1 * 2^-6` in `float8_e4m3fn`.
        # `w_sc` folds the exact `2^+6 = 64.0` power-of-2 factor -> 1.8x fewer v5p VPU ops!
        q_u8 = lax.bitcast_convert_type(
            w_i4_ref[pl.ds(k0, 128), pl.ds(n_off, bn)].astype(jnp.int8), jnp.uint8
        )
        e2m1_fp8 = lax.bitcast_convert_type(
            (q_u8 << jnp.uint8(2)) & jnp.uint8(0x9C), jnp.float8_e4m3fn
        )
        parts = []
        for g2 in range(4):
            f32_32 = e2m1_fp8[g2 * 32 : (g2 + 1) * 32, :].astype(jnp.float32)
            parts.append((f32_32[:16, :] * sc_8[g2 * 2 : g2 * 2 + 1, :]).astype(jnp.bfloat16))
            parts.append((f32_32[16:, :] * sc_8[g2 * 2 + 1 : g2 * 2 + 2, :]).astype(jnp.bfloat16))
        acc = acc + lax.dot(
            xk,
            jnp.concatenate(parts, axis=0),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
    return acc


def _vmem_accum_mxfp8_col_chunk(
    x_ref,          # VMEM (BM, K) bf16
    w_fp8_ref,      # VMEM (K, N) float8_e4m3fn
    w_sc_ref,       # VMEM (G_pad8, N) bf16 (UE8M0 2^(s-127))
    *,
    bm: int,
    k_dim: int,
    n_off: int,
    bn: int = 384,
) -> jax.Array:
    """Spill-free 128-K MXU accumulate over packed MXFP8 `(K, bn)` -> `(BM, bn)` f32."""
    acc = jnp.zeros((bm, bn), dtype=jnp.float32)
    n_256 = k_dim // 256
    for b in range(n_256):
        sc_8 = w_sc_ref[pl.ds(b * 8, 8), pl.ds(n_off, bn)].astype(jnp.float32)
        for sub in range(2):
            k0 = b * 256 + sub * 128
            xk = x_ref[:, pl.ds(k0, 128)]
            w_fp8 = w_fp8_ref[pl.ds(k0, 128), pl.ds(n_off, bn)]
            parts = [
                (w_fp8[g * 32 : (g + 1) * 32, :].astype(jnp.float32) * sc_8[sub * 4 + g : sub * 4 + g + 1, :]).astype(jnp.bfloat16)
                for g in range(4)
            ]
            acc = acc + lax.dot(
                xk,
                jnp.concatenate(parts, axis=0),
                precision=lax.Precision.DEFAULT,
                preferred_element_type=jnp.float32,
            )
    if k_dim % 256 != 0:
        sc_8 = w_sc_ref[pl.ds(n_256 * 8, 8), pl.ds(n_off, bn)].astype(jnp.float32)
        k0 = n_256 * 256
        xk = x_ref[:, pl.ds(k0, 128)]
        w_fp8 = w_fp8_ref[pl.ds(k0, 128), pl.ds(n_off, bn)]
        parts = [
            (w_fp8[g * 32 : (g + 1) * 32, :].astype(jnp.float32) * sc_8[g : g + 1, :]).astype(jnp.bfloat16)
            for g in range(4)
        ]
        acc = acc + lax.dot(
            xk,
            jnp.concatenate(parts, axis=0),
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )
    return acc


def _vmem_w13_swiglu_quant_w2(
    x_ref,          # VMEM (BM, 2304) bf16 (pre-quantized+decoded W13 input)
    w13_q_ref,      # VMEM (2304, 2304) int4 or float8_e4m3fn ([gate(1152), up(1152)])
    w13_sc_ref,     # VMEM (144 or 72, 2304) bf16
    alpha13: jax.Array,  # (BM, 1) f32 (ones for MXFP8)
    rw_col: jax.Array,   # (BM, 1) f32 (0 for unrouted/padded rows)
    act_out_vmem,        # VMEM scratch (BM, 1152) bf16
    *,
    bm: int,
    is_nvfp4: bool,
    gate_softcap: float = MLP_GATE_SOFTCAP,
    up_softcap: float = MLP_UP_SOFTCAP,
) -> jax.Array:
    """Inline 3x384-col packed W13 + capped SwiGLU * rw + in-VMEM W2 activation quant -> `row_amax (BM, 1)`."""
    g_cap = jnp.float32(gate_softcap)
    inv_g_cap = jnp.float32(1.0 / gate_softcap)
    u_cap = jnp.float32(up_softcap)
    inv_u_cap = jnp.float32(1.0 / up_softcap)
    accum_fn = _vmem_accum_nvfp4_col_chunk if is_nvfp4 else _vmem_accum_mxfp8_col_chunk

    # Pass 1: compute inline Gate & Up -> capped SwiGLU * rw -> BF16 into `act_out_vmem`.
    # `bn=128` keeps peak VREGs <= 19 (< 32 TPU v5p VREGs) so the inner NVFP4/MXFP8 unpack never spills.
    bn = 128
    row_amax = jnp.zeros((bm, 1), dtype=jnp.float32)
    for c in range(INTERMEDIATE_SIZE // bn):
        c0 = c * bn
        g_acc = accum_fn(x_ref, w13_q_ref, w13_sc_ref, bm=bm, k_dim=HIDDEN_SIZE, n_off=c0, bn=bn)
        u_acc = accum_fn(
            x_ref, w13_q_ref, w13_sc_ref, bm=bm, k_dim=HIDDEN_SIZE, n_off=INTERMEDIATE_SIZE + c0, bn=bn
        )
        if is_nvfp4:
            g_raw = (g_acc * alpha13).astype(jnp.bfloat16).astype(jnp.float32)
            u_raw = (u_acc * alpha13).astype(jnp.bfloat16).astype(jnp.float32)
        else:
            g_raw = g_acc.astype(jnp.bfloat16).astype(jnp.float32)
            u_raw = u_acc.astype(jnp.bfloat16).astype(jnp.float32)
        act_c = (g_cap * jnp.tanh(g_raw * inv_g_cap) * jax.nn.sigmoid(g_raw)) * (
            u_cap * jnp.tanh(u_raw * inv_u_cap)
        )
        w_bf16 = jnp.where(rw_col != jnp.float32(0.0), act_c * rw_col, jnp.float32(0.0)).astype(jnp.bfloat16)
        act_out_vmem[:, pl.ds(c0, bn)] = w_bf16
        if is_nvfp4:
            row_amax = jnp.maximum(row_amax, jnp.max(jnp.abs(w_bf16.astype(jnp.float32)), axis=1, keepdims=True))

    # Pass 2: exact in-VMEM activation quantization + dequantization back into `act_out_vmem`.
    if is_nvfp4:
        flt_max = jnp.float32(jnp.finfo(jnp.float32).max)
        nz = row_amax > jnp.float32(0.0)
        safe_amax = jnp.where(nz, row_amax, jnp.float32(1.0))
        encode = jnp.where(nz, jnp.minimum(jnp.float32(1536.0) / safe_amax, flt_max), jnp.float32(0.0))
        decode = jnp.where(nz, jnp.float32(1.0) / jnp.maximum(encode, jnp.float32(1e-38)), jnp.float32(0.0))
        outer = row_amax * jnp.float32(1.0 / 1536.0)
        for c in range(INTERMEDIATE_SIZE // 128):
            c0 = c * 128
            wf = act_out_vmem[:, pl.ds(c0, 128)].astype(jnp.float32)
            act_out_vmem[:, pl.ds(c0, 128)] = _vmem_nvfp4_chunk128(
                jnp.abs(wf), wf < jnp.float32(0.0), encode, decode, outer
            )
        return row_amax

    for c in range(INTERMEDIATE_SIZE // 128):
        c0 = c * 128
        wf = act_out_vmem[:, pl.ds(c0, 128)].astype(jnp.float32)
        act_out_vmem[:, pl.ds(c0, 128)] = _vmem_mxfp8_chunk128(jnp.abs(wf), wf < jnp.float32(0.0))
    return jnp.ones((bm, 1), dtype=jnp.float32)


# ---------------------------------------------------------------------------
# 4A. Zero-Sort Single-Kernel Dual-TC Packed EP=4 MoE for Decode (`1 <= n_tok <= 8`)
# ---------------------------------------------------------------------------
def mini_ep4_fused_small_moe_pallas(
    x_bf16: jax.Array,       # (T, 2304) or pre-padded (8, 2304) RAW bf16 (quantized in prologue!)
    topk_ids: jax.Array,     # (T, 8) int32 (1 <= T <= 8)
    topk_weights: jax.Array, # (T, 8) f32
    w13_q: jax.Array,        # (L, E_loc, 2304, 2304) int4 (NVFP4) or float8_e4m3fn (MXFP8)
    w13_sc: jax.Array,       # (L, E_loc, 144 or 72, 2304) bf16
    w2_q: jax.Array,         # (L, E_loc, 1152, 2304) int4 (NVFP4) or float8_e4m3fn (MXFP8)
    w2_sc: jax.Array,        # (L, E_loc, 72 or 40, 2304) bf16
    w13_amax: jax.Array,     # (L, E_loc) f32 (ones for MXFP8)
    w13_denom: jax.Array,    # (L,) f32 (ones for MXFP8)
    w2_amax: jax.Array,      # (L, E_loc) f32 (ones for MXFP8)
    w2_denom: jax.Array,     # (L,) f32 (ones for MXFP8)
    *,
    layer_idx: jax.Array | int,
    chip_rank: jax.Array | int,
    is_nvfp4: bool,
    gate_softcap: float = MLP_GATE_SOFTCAP,
    up_softcap: float = MLP_UP_SOFTCAP,
    return_padded8: bool = False,
    recip_pair: jax.Array | None = None,
) -> jax.Array:
    """Zero-sort Dual-TC single-kernel packed EP=4 MoE for `1 <= n_tok <= 8` -> `(T or 8, 2304)` f32.

    Adapts Small's `w4a16_moe_tp4_small_dedup_pallas` + `w4a8_moe_tp4_dedup_in_vmem_pallas` design:
      - Streams exact native `int4` NVFP4 (`4.97 MiB/expert`, 3.21x smaller than BF16) or native
        `float8_e4m3fn` MXFP8 (`8.47 MiB/expert`, 1.88x smaller) weights from HBM -> VMEM.
      - Starts expert 0's `w13` DMA BEFORE quantizing `x_vmem` in the prologue, completely hiding
        W13 activation quantization under HBM3 transfer (eliminates 48 external XLA quant launches).
      - Uses 5-stage `w13(e0) -> w2(cur) -> w13(nxt)` async DMA pipeline (only `7.9 MiB/TC` NVFP4
        / `13.5 MiB/TC` MXFP8 VMEM) and inline `bn=384` column-split unpack (zero VREG spills).
    """
    n_tok = int(topk_ids.shape[0])
    k_top = int(topk_ids.shape[1])
    e_loc = int(w13_q.shape[1])
    w13_sc_rows = int(w13_sc.shape[2])
    w2_sc_rows = int(w2_sc.shape[2])
    q_dtype = w13_q.dtype
    if not (1 <= n_tok <= 8):
        raise ValueError(f"Expected 1 <= n_tok <= 8, got {n_tok}")

    if int(x_bf16.shape[0]) == 8:
        x8 = x_bf16.astype(jnp.bfloat16)
    else:
        pad_t = 8 - int(x_bf16.shape[0])
        x8 = jnp.pad(x_bf16.astype(jnp.bfloat16), ((0, pad_t), (0, 0))) if pad_t > 0 else x_bf16.astype(jnp.bfloat16)

    layer_i = jnp.asarray(layer_idx, dtype=jnp.int32)
    rank_i = jnp.asarray(chip_rank, dtype=jnp.int32)
    ids_flat = topk_ids.astype(jnp.int32).reshape(-1)
    rw_flat = topk_weights.astype(jnp.float32).reshape(-1)
    n_routes = n_tok * k_top

    w13_amax_l = w13_amax[layer_i].astype(jnp.float32)  # (E_loc,)
    w2_amax_l = w2_amax[layer_i].astype(jnp.float32)    # (E_loc,)
    if is_nvfp4:
        recip13 = jnp.float32(1.0) / (jnp.float32(1536.0) * w13_denom[layer_i].astype(jnp.float32))
        recip2 = jnp.float32(1.0) / (jnp.float32(1536.0) * w2_denom[layer_i].astype(jnp.float32))
    else:
        recip13 = jnp.float32(1.0)
        recip2 = jnp.float32(1.0)
    meta_i32 = jnp.stack([layer_i, rank_i], axis=0)
    recip_f32 = jnp.stack([recip13, recip2], axis=0)
    accum_fn = _vmem_accum_nvfp4_col_chunk if is_nvfp4 else _vmem_accum_mxfp8_col_chunk
    peer_core = 0 if _is_tpu_interpret_active() else 1

    def _kfn(
        meta_s,       # (2,) i32: [layer_i, chip_rank]
        recip_s,      # (2,) f32: [recip13, recip2]
        ids_s,        # (n_routes,) i32
        rw_s,         # (n_routes,) f32
        w13a_s,       # (E_loc,) f32
        w2a_s,        # (E_loc,) f32
        x_hbm,        # (8, 2304) bf16 (RAW unquantized!)
        w13_q_hbm,    # (L, E_loc, 2304, 2304) int4 or float8_e4m3fn
        w13_sc_hbm,   # (L, E_loc, G13, 2304) bf16
        w2_q_hbm,     # (L, E_loc, 1152, 2304) int4 or float8_e4m3fn
        w2_sc_hbm,    # (L, E_loc, G2, 2304) bf16
        out_hbm,      # (8, 2304) f32 (in-kernel Dual-TC sum; eliminates external XLA add fusion)
        # VMEM scratch
        x_vmem,       # (8, 2304) bf16
        w13_q_buf,    # (2, 2304, 2304) int4 or float8_e4m3fn
        w13_sc_buf,   # (2, G13, 2304) bf16
        w2_q_buf,     # (1152, 2304) int4 or float8_e4m3fn (1-slot: started Stage 1, waited Stage 4!)
        w2_sc_buf,    # (G2, 2304) bf16
        act_vmem,     # (8, 1152) bf16
        y_acc_vmem,   # (8, 2304) f32
        peer_vmem,    # (8, 2304) f32
        # SMEM scratch
        e_to_slot,    # (E_loc,) i32
        slot_e,       # (E_loc,) i32
        slot_rw,      # (E_loc * 8,) f32
        n_uniq_smem,  # (1,) i32
        sem,          # DMA semaphores: [0]=x/out, [1,2]=w13_q, [3,4]=w13_sc, [5]=w2_q, [6]=w2_sc
        bsem,         # Inter-TC barrier semaphore
    ):
        tc = pl.program_id(0)
        layer = meta_s[0]
        exp_lo = meta_s[1] * jnp.int32(e_loc)
        r13_sc = recip_s[0]
        r2_sc = recip_s[1]

        rx = pltpu.make_async_copy(x_hbm, x_vmem, sem.at[0])
        rx.start()

        y_acc_vmem[...] = jnp.zeros((8, HIDDEN_SIZE), dtype=jnp.float32)
        n_uniq_smem[0] = jnp.int32(0)

        def _init_map(i, _):
            e_to_slot[i] = jnp.int32(-1)
        lax.fori_loop(0, e_loc, _init_map, None)

        def _scan_route(r, _):
            e = ids_s[r] - exp_lo
            w = rw_s[r]
            ok = (w != jnp.float32(0.0)) & (e >= jnp.int32(0)) & (e < jnp.int32(e_loc))

            @pl.when(ok)
            def _add():
                s0 = e_to_slot[e]
                is_new = s0 < jnp.int32(0)

                @pl.when(is_new)
                def _alloc_slot():
                    ns = n_uniq_smem[0]
                    e_to_slot[e] = ns
                    slot_e[ns] = e
                    n_uniq_smem[0] = ns + jnp.int32(1)
                    base = ns * jnp.int32(8)
                    for t in range(8):
                        slot_rw[base + t] = jnp.float32(0.0)

                s = e_to_slot[e]
                tok = r // jnp.int32(k_top)
                slot_rw[s * jnp.int32(8) + tok] = w

        lax.fori_loop(0, n_routes, _scan_route, None)
        rx.wait()

        n_uniq = n_uniq_smem[0]
        my_n = jnp.where(n_uniq > tc, (n_uniq - tc + jnp.int32(1)) // jnp.int32(2), jnp.int32(0))

        def _start_w13(sl, eid):
            pltpu.make_async_copy(w13_q_hbm.at[layer, eid], w13_q_buf.at[sl], sem.at[1 + sl]).start()
            pltpu.make_async_copy(w13_sc_hbm.at[layer, eid], w13_sc_buf.at[sl], sem.at[3 + sl]).start()

        def _wait_w13(sl, eid):
            pltpu.make_async_copy(w13_q_hbm.at[layer, eid], w13_q_buf.at[sl], sem.at[1 + sl]).wait()
            pltpu.make_async_copy(w13_sc_hbm.at[layer, eid], w13_sc_buf.at[sl], sem.at[3 + sl]).wait()

        def _start_w2(eid):
            pltpu.make_async_copy(w2_q_hbm.at[layer, eid], w2_q_buf, sem.at[5]).start()
            pltpu.make_async_copy(w2_sc_hbm.at[layer, eid], w2_sc_buf, sem.at[6]).start()

        def _wait_w2(eid):
            pltpu.make_async_copy(w2_q_hbm.at[layer, eid], w2_q_buf, sem.at[5]).wait()
            pltpu.make_async_copy(w2_sc_hbm.at[layer, eid], w2_sc_buf, sem.at[6]).wait()

        @pl.when(my_n > jnp.int32(0))
        def _run_experts():
            # Stage 0: kick off expert 0 W13 DMA BEFORE prologue quantization so VPU work hides under HBM3!
            _start_w13(jnp.int32(0), slot_e[tc])
            xa_col = _vmem_quantize_x_w13(x_vmem, is_nvfp4=is_nvfp4)  # (8, 1) f32

            def _step(st, _):
                cur_slot = st & jnp.int32(1)
                nxt_slot = jnp.int32(1) - cur_slot
                s_idx = tc + st * jnp.int32(2)
                cur_e = slot_e[s_idx]
                has_nxt = (st + jnp.int32(1)) < my_n

                # Stage 1: start cur_e W2 DMA BEFORE waiting cur_e W13 (overlaps W2 load with W13 + SwiGLU!).
                _start_w2(cur_e)

                # Stage 2: wait cur_e W13 -> inline 3x384 Gate+Up SwiGLU + W2 activation quant.
                _wait_w13(cur_slot, cur_e)
                if is_nvfp4:
                    alpha13 = (xa_col * w13a_s[cur_e]) * r13_sc
                else:
                    alpha13 = jnp.ones((8, 1), dtype=jnp.float32)
                rw_base = s_idx * jnp.int32(8)
                rw_col = jnp.stack([slot_rw[rw_base + t] for t in range(8)], axis=0)[:, None]
                act_amax = _vmem_w13_swiglu_quant_w2(
                    x_vmem,
                    w13_q_buf.at[cur_slot],
                    w13_sc_buf.at[cur_slot],
                    alpha13,
                    rw_col,
                    act_vmem,
                    bm=8,
                    is_nvfp4=is_nvfp4,
                    gate_softcap=gate_softcap,
                    up_softcap=up_softcap,
                )

                # Stage 3: prefetch nxt_e W13 into nxt_slot BEFORE waiting cur_e W2!
                @pl.when(has_nxt)
                def _pf_next_w13():
                    _start_w13(nxt_slot, slot_e[s_idx + jnp.int32(2)])

                # Stage 4: wait cur_e W2 -> inline 6x384 W2 unpack + MXU dot + FP32 accumulate.
                _wait_w2(cur_e)
                alpha2 = (act_amax * w2a_s[cur_e]) * r2_sc if is_nvfp4 else jnp.ones((8, 1), dtype=jnp.float32)
                for c in range(HIDDEN_SIZE // 384):  # 6 chunks of 384
                    c0 = c * 384
                    w2_c = accum_fn(act_vmem, w2_q_buf, w2_sc_buf, bm=8, k_dim=INTERMEDIATE_SIZE, n_off=c0, bn=384)
                    if is_nvfp4:
                        y_c = (w2_c * alpha2).astype(jnp.bfloat16).astype(jnp.float32)
                    else:
                        y_c = w2_c.astype(jnp.bfloat16).astype(jnp.float32)
                    y_acc_vmem[:, pl.ds(c0, 384)] = y_acc_vmem[:, pl.ds(c0, 384)] + y_c

            lax.fori_loop(0, my_n, _step, None)

        @pl.when(tc == jnp.int32(0))
        def _tc0_write():
            wo = pltpu.make_async_copy(y_acc_vmem, out_hbm, sem.at[0])
            wo.start()
            wo.wait()
            pl.semaphore_signal(bsem, 1, core_index=peer_core)

        @pl.when(tc == jnp.int32(1))
        def _tc1_reduce():
            pl.semaphore_wait(bsem, 1)
            rp = pltpu.make_async_copy(out_hbm, peer_vmem, sem.at[0])
            rp.start()
            rp.wait()
            y_acc_vmem[...] = y_acc_vmem[...] + peer_vmem[...]
            wo = pltpu.make_async_copy(y_acc_vmem, out_hbm, sem.at[0])
            wo.start()
            wo.wait()

    b_elem = 0.5 if is_nvfp4 else 1.0
    expert_bytes = int(
        (HIDDEN_SIZE * 2 * INTERMEDIATE_SIZE + INTERMEDIATE_SIZE * HIDDEN_SIZE) * b_elem
        + (w13_sc_rows * 2 * INTERMEDIATE_SIZE + w2_sc_rows * HIDDEN_SIZE) * 2
    )
    y_sum = pl.pallas_call(
        _kfn,
        out_shape=jax.ShapeDtypeStruct((8, HIDDEN_SIZE), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            grid=(2,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((8, HIDDEN_SIZE), jnp.bfloat16),
                pltpu.VMEM((2, HIDDEN_SIZE, 2 * INTERMEDIATE_SIZE), q_dtype),
                pltpu.VMEM((2, w13_sc_rows, 2 * INTERMEDIATE_SIZE), jnp.bfloat16),
                pltpu.VMEM((INTERMEDIATE_SIZE, HIDDEN_SIZE), q_dtype),
                pltpu.VMEM((w2_sc_rows, HIDDEN_SIZE), jnp.bfloat16),
                pltpu.VMEM((8, INTERMEDIATE_SIZE), jnp.bfloat16),
                pltpu.VMEM((8, HIDDEN_SIZE), jnp.float32),
                pltpu.VMEM((8, HIDDEN_SIZE), jnp.float32),
                pltpu.SMEM((e_loc,), jnp.int32),
                pltpu.SMEM((e_loc,), jnp.int32),
                pltpu.SMEM((e_loc * 8,), jnp.float32),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.SemaphoreType.DMA((7,)),
                pltpu.SemaphoreType.REGULAR,
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=48 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=2 * 8 * min(e_loc, n_routes) * (HIDDEN_SIZE * 2 * INTERMEDIATE_SIZE + INTERMEDIATE_SIZE * HIDDEN_SIZE),
            transcendentals=8 * min(e_loc, n_routes) * INTERMEDIATE_SIZE,
            bytes_accessed=min(e_loc, n_routes) * expert_bytes,
        ),
    )(
        meta_i32,
        recip_f32,
        ids_flat,
        rw_flat,
        w13_amax_l,
        w2_amax_l,
        x8,
        w13_q,
        w13_sc,
        w2_q,
        w2_sc,
    )
    return y_sum if (return_padded8 or n_tok == 8) else y_sum[:n_tok]


def mini_ep4_fused_router_small_moe_pallas(
    x_bf16: jax.Array,       # (T, 2304) or pre-padded (8, 2304) RAW bf16
    router_w: jax.Array,     # (24, 2304, 128) bf16
    router_b_8: jax.Array,   # (24, 8, 128) f32 (pre-broadcasted once per step!)
    valid_tok_8: jax.Array,  # (8,) int32 (1 for valid token row, 0 for pad)
    w13_q: jax.Array,        # (L, E_loc, 2304, 2304) int4 (NVFP4) or float8_e4m3fn (MXFP8)
    w13_sc: jax.Array,       # (L, E_loc, 144 or 72, 2304) bf16
    w2_q: jax.Array,         # (L, E_loc, 1152, 2304) int4 (NVFP4) or float8_e4m3fn (MXFP8)
    w2_sc: jax.Array,        # (L, E_loc, 72 or 40, 2304) bf16
    w13_amax: jax.Array,     # (L, E_loc) f32
    w13_denom: jax.Array,    # (L,) f32
    w2_amax: jax.Array,      # (L, E_loc) f32
    w2_denom: jax.Array,     # (L,) f32
    *,
    router_layer_idx: jax.Array | int,
    moe_layer_idx: jax.Array | int,
    chip_rank: jax.Array | int,
    is_nvfp4: bool,
    n_tok: int,
    gate_softcap: float = MLP_GATE_SOFTCAP,
    up_softcap: float = MLP_UP_SOFTCAP,
    return_padded8: bool = False,
    recip_pair: jax.Array | None = None,
) -> jax.Array:
    """Fused Router + Zero-Sort Dual-TC Packed EP=4 MoE for `1 <= n_tok <= 8` -> `(T or 8, 2304)` f32.

    Eliminates 48 standalone `mini_router_pallas` launches, 48 HBM re-reads of `x_bf16`, and 96 HBM
    round-trips of `(ids, rw)` per decode step while matching `mini_router_pallas + mini_ep4_fused_small_moe_pallas`
    bit-for-bit.
    """
    e_loc = int(w13_q.shape[1])
    w13_sc_rows = int(w13_sc.shape[2])
    w2_sc_rows = int(w2_sc.shape[2])
    q_dtype = w13_q.dtype
    if not (1 <= n_tok <= 8):
        raise ValueError(f"Expected 1 <= n_tok <= 8, got {n_tok}")

    if int(x_bf16.shape[0]) == 8:
        x8 = x_bf16.astype(jnp.bfloat16)
    else:
        pad_t = 8 - int(x_bf16.shape[0])
        x8 = jnp.pad(x_bf16.astype(jnp.bfloat16), ((0, pad_t), (0, 0))) if pad_t > 0 else x_bf16.astype(jnp.bfloat16)

    r_layer_i = jnp.asarray(router_layer_idx, dtype=jnp.int32)
    m_layer_i = jnp.asarray(moe_layer_idx, dtype=jnp.int32)
    rank_i = jnp.asarray(chip_rank, dtype=jnp.int32)

    w13_amax_l = w13_amax[m_layer_i].astype(jnp.float32)
    w2_amax_l = w2_amax[m_layer_i].astype(jnp.float32)
    meta_i32 = jnp.stack([r_layer_i, m_layer_i, rank_i], axis=0)
    if recip_pair is not None:
        recip_f32 = recip_pair.astype(jnp.float32)
    elif is_nvfp4:
        recip13 = jnp.float32(1.0) / (jnp.float32(1536.0) * w13_denom[m_layer_i].astype(jnp.float32))
        recip2 = jnp.float32(1.0) / (jnp.float32(1536.0) * w2_denom[m_layer_i].astype(jnp.float32))
        recip_f32 = jnp.stack([recip13, recip2], axis=0)
    else:
        recip_f32 = jnp.ones((2,), dtype=jnp.float32)
    accum_fn = _vmem_accum_nvfp4_col_chunk if is_nvfp4 else _vmem_accum_mxfp8_col_chunk
    peer_core = 0 if _is_tpu_interpret_active() else 1

    def _kfn(
        meta_s,       # (3,) i32: [router_layer, moe_layer, chip_rank]
        recip_s,      # (2,) f32: [recip13, recip2]
        v_s,          # (8,) i32: valid_tok_8
        w13a_s,       # (E_loc,) f32
        w2a_s,        # (E_loc,) f32
        x_hbm,        # (8, 2304) bf16
        rw_mat_hbm,   # (24, 2304, 128) bf16
        rb_hbm,       # (24, 8, 128) f32
        w13_q_hbm,    # (L, E_loc, 2304, 2304)
        w13_sc_hbm,   # (L, E_loc, G13, 2304)
        w2_q_hbm,     # (L, E_loc, 1152, 2304)
        w2_sc_hbm,    # (L, E_loc, G2, 2304)
        out_hbm,      # (8, 2304) f32 (in-kernel Dual-TC sum; eliminates 48 XLA add fusions)
        # VMEM scratch
        x_vmem,       # (8, 2304) bf16
        rw_mat_vmem,  # (2304, 128) bf16
        rb_vmem,      # (8, 128) f32
        ids_vmem,     # (8, 128) i32 (cols 0..7 hold top-8 expert IDs)
        rw_vmem,      # (8, 128) f32 (cols 0..7 hold top-8 weights)
        w13_q_buf,    # (2, 2304, 2304)
        w13_sc_buf,   # (2, G13, 2304)
        w2_q_buf,     # (1152, 2304)
        w2_sc_buf,    # (G2, 2304)
        act_vmem,     # (8, 1152) bf16
        y_acc_vmem,   # (8, 2304) f32
        peer_vmem,    # (8, 2304) f32
        # SMEM scratch
        ids_smem,     # (8, 128) i32
        rw_smem,      # (8, 128) f32
        e_to_slot,    # (E_loc,) i32
        slot_e,       # (E_loc,) i32
        slot_rw,      # (E_loc * 8,) f32
        n_uniq_smem,  # (1,) i32
        sem,          # DMA semaphores: [0]=x/out, [1,2]=w13_q/router, [3,4]=w13_sc, [5]=w2_q, [6]=w2_sc
        bsem,         # Inter-TC barrier semaphore
    ):
        tc = pl.program_id(0)
        r_layer = meta_s[0]
        layer = meta_s[1]
        exp_lo = meta_s[2] * jnp.int32(e_loc)
        r13_sc = recip_s[0]
        r2_sc = recip_s[1]

        # Overlap x + router_w + router_b async DMAs with scratch init.
        rx = pltpu.make_async_copy(x_hbm, x_vmem, sem.at[0])
        rrw = pltpu.make_async_copy(rw_mat_hbm.at[r_layer], rw_mat_vmem, sem.at[1])
        rrb = pltpu.make_async_copy(rb_hbm.at[r_layer], rb_vmem, sem.at[2])
        rx.start()
        rrw.start()
        rrb.start()

        y_acc_vmem[...] = jnp.zeros((8, HIDDEN_SIZE), dtype=jnp.float32)
        n_uniq_smem[0] = jnp.int32(0)

        def _init_map(i, _):
            e_to_slot[i] = jnp.int32(-1)
        lax.fori_loop(0, e_loc, _init_map, None)

        rx.wait()
        rrw.wait()
        rrb.wait()

        # In-VMEM Mini E=128 top-8 router (bit-exact with `mini_router_pallas`).
        row_valid = jnp.stack([v_s[r] for r in range(8)], axis=0) != 0
        logits = lax.dot(
            x_vmem[...],
            rw_mat_vmem[...],
            precision=lax.Precision.DEFAULT,
            preferred_element_type=jnp.float32,
        )  # (8, 128) f32
        probs = jax.nn.sigmoid(logits)
        sel = probs + rb_vmem[...]
        sel = jnp.where(sel > jnp.float32(ROUTER_CLAMP_NEG), sel, jnp.float32(ROUTER_CLAMP_NEG))

        iota = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        masked_val = jnp.finfo(jnp.float32).min
        sel_logits: list[jax.Array] = []
        sel_ids: list[jax.Array] = []
        for _ in range(NUM_EXPERTS_PER_TOK):
            m = jnp.max(sel, axis=1, keepdims=True)
            idx = jnp.min(jnp.where(sel == m, iota, jnp.int32(127)), axis=1)
            hit = iota == idx[:, None]
            l_j = jnp.sum(jnp.where(hit, logits, jnp.float32(0.0)), axis=1)
            sel_ids.append(idx)
            sel_logits.append(l_j)
            sel = jnp.where(hit, masked_val, sel)

        logps = [
            jnp.minimum(lj, jnp.float32(0.0)) - jnp.log1p(jnp.exp(-jnp.abs(lj)))
            for lj in sel_logits
        ]
        peak = logps[0]
        for j in range(1, NUM_EXPERTS_PER_TOK):
            peak = jnp.maximum(peak, logps[j])
        shifted = [jnp.exp(lp - peak) for lp in logps]
        total = ((shifted[0] + shifted[2]) + (shifted[1] + shifted[3])) + (
            (shifted[4] + shifted[6]) + (shifted[5] + shifted[7])
        )
        log_denom = peak + jnp.log(total)
        scale_f32 = jnp.float32(ROUTE_SCALE)
        for j in range(NUM_EXPERTS_PER_TOK):
            ids_vmem[:, j] = jnp.where(row_valid, sel_ids[j], jnp.int32(-1))
            rw_vmem[:, j] = jnp.where(row_valid, jnp.exp(logps[j] - log_denom) * scale_f32, jnp.float32(0.0))

        # Copy 4 KiB router outputs VMEM -> SMEM so scalar dedup loop needs no 128-lane VMEM alignment.
        c_ids = pltpu.make_async_copy(ids_vmem, ids_smem, sem.at[1])
        c_rw = pltpu.make_async_copy(rw_vmem, rw_smem, sem.at[2])
        c_ids.start()
        c_rw.start()
        c_ids.wait()
        c_rw.wait()

        # Deduplicate local experts straight in SMEM.
        def _scan_tok(t, _):
            def _scan_k(j, _):
                e = ids_smem[t, j] - exp_lo
                w = rw_smem[t, j]
                ok = (w != jnp.float32(0.0)) & (e >= jnp.int32(0)) & (e < jnp.int32(e_loc))

                @pl.when(ok)
                def _add():
                    s0 = e_to_slot[e]
                    is_new = s0 < jnp.int32(0)

                    @pl.when(is_new)
                    def _alloc_slot():
                        ns = n_uniq_smem[0]
                        e_to_slot[e] = ns
                        slot_e[ns] = e
                        n_uniq_smem[0] = ns + jnp.int32(1)
                        base = ns * jnp.int32(8)
                        for r in range(8):
                            slot_rw[base + r] = jnp.float32(0.0)

                    s = e_to_slot[e]
                    slot_rw[s * jnp.int32(8) + t] = w

            lax.fori_loop(0, NUM_EXPERTS_PER_TOK, _scan_k, None)

        lax.fori_loop(0, n_tok, _scan_tok, None)

        n_uniq = n_uniq_smem[0]
        my_n = jnp.where(n_uniq > tc, (n_uniq - tc + jnp.int32(1)) // jnp.int32(2), jnp.int32(0))

        def _start_w13(sl, eid):
            pltpu.make_async_copy(w13_q_hbm.at[layer, eid], w13_q_buf.at[sl], sem.at[1 + sl]).start()
            pltpu.make_async_copy(w13_sc_hbm.at[layer, eid], w13_sc_buf.at[sl], sem.at[3 + sl]).start()

        def _wait_w13(sl, eid):
            pltpu.make_async_copy(w13_q_hbm.at[layer, eid], w13_q_buf.at[sl], sem.at[1 + sl]).wait()
            pltpu.make_async_copy(w13_sc_hbm.at[layer, eid], w13_sc_buf.at[sl], sem.at[3 + sl]).wait()

        def _start_w2(eid):
            pltpu.make_async_copy(w2_q_hbm.at[layer, eid], w2_q_buf, sem.at[5]).start()
            pltpu.make_async_copy(w2_sc_hbm.at[layer, eid], w2_sc_buf, sem.at[6]).start()

        def _wait_w2(eid):
            pltpu.make_async_copy(w2_q_hbm.at[layer, eid], w2_q_buf, sem.at[5]).wait()
            pltpu.make_async_copy(w2_sc_hbm.at[layer, eid], w2_sc_buf, sem.at[6]).wait()

        @pl.when(my_n > jnp.int32(0))
        def _run_experts():
            _start_w13(jnp.int32(0), slot_e[tc])
            xa_col = _vmem_quantize_x_w13(x_vmem, is_nvfp4=is_nvfp4)

            def _step(st, _):
                cur_slot = st & jnp.int32(1)
                nxt_slot = jnp.int32(1) - cur_slot
                s_idx = tc + st * jnp.int32(2)
                cur_e = slot_e[s_idx]
                has_nxt = (st + jnp.int32(1)) < my_n

                _start_w2(cur_e)
                _wait_w13(cur_slot, cur_e)
                if is_nvfp4:
                    alpha13 = (xa_col * w13a_s[cur_e]) * r13_sc
                else:
                    alpha13 = jnp.ones((8, 1), dtype=jnp.float32)
                rw_base = s_idx * jnp.int32(8)
                rw_col = jnp.stack([slot_rw[rw_base + t] for t in range(8)], axis=0)[:, None]
                act_amax = _vmem_w13_swiglu_quant_w2(
                    x_vmem,
                    w13_q_buf.at[cur_slot],
                    w13_sc_buf.at[cur_slot],
                    alpha13,
                    rw_col,
                    act_vmem,
                    bm=8,
                    is_nvfp4=is_nvfp4,
                    gate_softcap=gate_softcap,
                    up_softcap=up_softcap,
                )

                @pl.when(has_nxt)
                def _pf_next_w13():
                    _start_w13(nxt_slot, slot_e[s_idx + jnp.int32(2)])

                _wait_w2(cur_e)
                alpha2 = (act_amax * w2a_s[cur_e]) * r2_sc if is_nvfp4 else jnp.ones((8, 1), dtype=jnp.float32)
                for c in range(HIDDEN_SIZE // 128):
                    c0 = c * 128
                    w2_c = accum_fn(act_vmem, w2_q_buf, w2_sc_buf, bm=8, k_dim=INTERMEDIATE_SIZE, n_off=c0, bn=128)
                    if is_nvfp4:
                        y_c = (w2_c * alpha2).astype(jnp.bfloat16).astype(jnp.float32)
                    else:
                        y_c = w2_c.astype(jnp.bfloat16).astype(jnp.float32)
                    y_acc_vmem[:, pl.ds(c0, 128)] = y_acc_vmem[:, pl.ds(c0, 128)] + y_c

            lax.fori_loop(0, my_n, _step, None)

        @pl.when(tc == jnp.int32(0))
        def _tc0_write():
            wo = pltpu.make_async_copy(y_acc_vmem, out_hbm, sem.at[0])
            wo.start()
            wo.wait()
            pl.semaphore_signal(bsem, 1, core_index=peer_core)

        @pl.when(tc == jnp.int32(1))
        def _tc1_reduce():
            pl.semaphore_wait(bsem, 1)
            rp = pltpu.make_async_copy(out_hbm, peer_vmem, sem.at[0])
            rp.start()
            rp.wait()
            y_acc_vmem[...] = y_acc_vmem[...] + peer_vmem[...]
            wo = pltpu.make_async_copy(y_acc_vmem, out_hbm, sem.at[0])
            wo.start()
            wo.wait()

    b_elem = 0.5 if is_nvfp4 else 1.0
    expert_bytes = int(
        (HIDDEN_SIZE * 2 * INTERMEDIATE_SIZE + INTERMEDIATE_SIZE * HIDDEN_SIZE) * b_elem
        + (w13_sc_rows * 2 * INTERMEDIATE_SIZE + w2_sc_rows * HIDDEN_SIZE) * 2
    )
    # Use expected distinct local experts touched per chip for accurate XLA cost/LHS scheduling
    # instead of worst-case 32/32 (`32 * (1 - (1 - 8/128)^n_tok)`).
    exp_touched = max(1, int(round(e_loc * (1.0 - (1.0 - NUM_EXPERTS_PER_TOK / 128.0) ** n_tok))))
    y_sum = pl.pallas_call(
        _kfn,
        name=f"mini_router_moe_{'nvfp4' if is_nvfp4 else 'mxfp8'}",
        out_shape=jax.ShapeDtypeStruct((8, HIDDEN_SIZE), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(2,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((8, HIDDEN_SIZE), jnp.bfloat16),
                pltpu.VMEM((HIDDEN_SIZE, 128), jnp.bfloat16),
                pltpu.VMEM((8, 128), jnp.float32),
                pltpu.VMEM((8, 128), jnp.int32),
                pltpu.VMEM((8, 128), jnp.float32),
                pltpu.VMEM((2, HIDDEN_SIZE, 2 * INTERMEDIATE_SIZE), q_dtype),
                pltpu.VMEM((2, w13_sc_rows, 2 * INTERMEDIATE_SIZE), jnp.bfloat16),
                pltpu.VMEM((INTERMEDIATE_SIZE, HIDDEN_SIZE), q_dtype),
                pltpu.VMEM((w2_sc_rows, HIDDEN_SIZE), jnp.bfloat16),
                pltpu.VMEM((8, INTERMEDIATE_SIZE), jnp.bfloat16),
                pltpu.VMEM((8, HIDDEN_SIZE), jnp.float32),
                pltpu.VMEM((8, HIDDEN_SIZE), jnp.float32),
                pltpu.SMEM((8, 128), jnp.int32),
                pltpu.SMEM((8, 128), jnp.float32),
                pltpu.SMEM((e_loc,), jnp.int32),
                pltpu.SMEM((e_loc,), jnp.int32),
                pltpu.SMEM((e_loc * 8,), jnp.float32),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.SemaphoreType.DMA((7,)),
                pltpu.SemaphoreType.REGULAR,
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=48 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=2 * 8 * exp_touched * (HIDDEN_SIZE * 2 * INTERMEDIATE_SIZE + INTERMEDIATE_SIZE * HIDDEN_SIZE)
            + 2 * 8 * HIDDEN_SIZE * 128,
            transcendentals=8 * exp_touched * INTERMEDIATE_SIZE + 8 * 152,
            bytes_accessed=exp_touched * expert_bytes + HIDDEN_SIZE * 128 * 2,
        ),
    )(
        meta_i32,
        recip_f32,
        valid_tok_8.astype(jnp.int32),
        w13_amax_l,
        w2_amax_l,
        x8,
        router_w.astype(jnp.bfloat16),
        router_b_8,
        w13_q,
        w13_sc,
        w2_q,
        w2_sc,
    )
    return y_sum if (return_padded8 or n_tok == 8) else y_sum[:n_tok]


# ---------------------------------------------------------------------------
# 4B. Dual-TC Fused EP=4 MoE for Batched Decode & Prefill (`n_tok > 8`)
# ---------------------------------------------------------------------------
class DualTCPackedTiles(NamedTuple):
    x_rows: jax.Array         # (T, 2, 1152) bf16: one DMA-aligned row per token
    route_tok: jax.Array      # (T*K,) int32, in expert then router-slot order
    route_amax: jax.Array     # (T*K + TR - 1,) f32; padded for full-width scalar reads
    route_rw: jax.Array       # (T*K + TR - 1,) f32
    u_eid: jax.Array          # (E_loc,) int32 active expert ids
    u_start: jax.Array        # (E_loc,) int32 first assignment per active expert
    u_size: jax.Array         # (E_loc,) int32 assignment count, including the partial tile
    n_runs: jax.Array         # () int32 number of active experts
    tok_slot_idx: jax.Array   # (T, K) int32 compact output row, -1 for masked/nonlocal

    @property
    def tok_slot_valid(self):
        return self.tok_slot_idx >= 0


def choose_fused_tile_rows(n_tokens: int) -> int:
    if n_tokens <= 8:
        return 8
    if n_tokens <= 128:
        return 16
    if n_tokens <= 512:
        return 32
    if n_tokens <= 1024:
        return 64
    return 128


def pack_dual_tc_ep4_tiles(
    x_bf16: jax.Array,
    x_amax: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    *,
    chip_rank: jax.Array | int,
    e_loc: int,
    tile_rows: int,
) -> DualTCPackedTiles:
    """Sort only route metadata. Tile boundaries are private to the expert kernel.

    One sorted position identifies both the input token and its weighted W2 output.
    The output pool therefore needs at most T*K rows even if every slot is local.
    """
    n_tok, k_top = topk_ids.shape
    n_assign = n_tok * k_top
    flat_exp = topk_ids.reshape(-1).astype(jnp.int32)
    flat_rw = topk_weights.reshape(-1).astype(jnp.float32)
    rel = flat_exp - jnp.asarray(chip_rank, jnp.int32) * e_loc
    is_local = (flat_rw != 0) & (rel >= 0) & (rel < e_loc)
    eff_e = jnp.where(is_local, rel, e_loc)

    # Including the original slot makes every key distinct, even on duplicate routes.
    shift = (n_assign - 1).bit_length()
    route_iota = jnp.arange(n_assign, dtype=jnp.int32)
    sorted_key, sorted_rw = lax.sort_key_val(
        (eff_e << shift) | route_iota, flat_rw, is_stable=False,
    )
    sorted_e = sorted_key >> shift
    sorted_ridx = sorted_key & ((1 << shift) - 1)
    sorted_tok = sorted_ridx // k_top
    counts = jnp.zeros((e_loc,), jnp.int32).at[sorted_e].add(1, mode="drop")
    starts = jnp.cumsum(counts) - counts
    active = counts > 0
    n_runs = jnp.sum(active, dtype=jnp.int32)
    u_eid = jnp.nonzero(active, size=e_loc, fill_value=0)[0]
    inverse = jnp.empty_like(route_iota).at[sorted_ridx].set(
        jnp.where(sorted_e < e_loc, route_iota, -1), unique_indices=True,
    )
    return DualTCPackedTiles(
        x_rows=x_bf16.reshape(n_tok, 2, HIDDEN_SIZE // 2),
        route_tok=sorted_tok,
        route_amax=jnp.pad(x_amax[sorted_tok], (0, tile_rows - 1)),
        route_rw=jnp.pad(sorted_rw, (0, tile_rows - 1)),
        u_eid=u_eid,
        u_start=starts[u_eid],
        u_size=counts[u_eid],
        n_runs=n_runs,
        tok_slot_idx=inverse.reshape(n_tok, k_top),
    )


def _wait_rows(src, dst, sem, count):
    # DMA semaphores count bytes. All rows here have the same unpadded (2, 1152)
    # layout, so one wait drains exactly the row copies issued on this semaphore.
    rows = pl.ds(0, count)
    pltpu.make_async_copy(src.at[rows], dst.at[rows], sem).wait()


def _combine_ep4_rows(y_rows: jax.Array, inverse: jax.Array) -> jax.Array:
    """Read only local rows into a short VMEM window and add in router order."""
    n_tok, k_top = inverse.shape
    block = 16
    n_blocks = (n_tok + block - 1) // block
    slots = jnp.pad(inverse, ((0, n_blocks * block - n_tok), (0, 0)), constant_values=-1)

    def _combine(idx_s, src, out, buf, sem):
        base = pl.program_id(0) * (block * k_top)
        buf[...] = jnp.zeros(buf.shape, jnp.bfloat16)

        def _load(i, count):
            row = idx_s[base + i]

            @pl.when(row >= 0)
            def _copy():
                pltpu.make_async_copy(src.at[row], buf.at[i], sem).start()

            return count + (row >= 0).astype(jnp.int32)

        count = lax.fori_loop(0, block * k_top, _load, jnp.int32(0))

        @pl.when(count > 0)
        def _wait():
            _wait_rows(src, buf, sem, count)

        routes = buf[...].reshape(block, k_top, HIDDEN_SIZE)
        acc = jnp.zeros((block, HIDDEN_SIZE), dtype=jnp.float32)
        for k in range(k_top):
            acc = acc + routes[:, k, :].astype(jnp.float32)
        out[...] = acc

    y = pl.pallas_call(
        _combine,
        out_shape=jax.ShapeDtypeStruct((n_blocks * block, HIDDEN_SIZE), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(n_blocks,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec((block, HIDDEN_SIZE), lambda i, *_: (i, 0)),
            scratch_shapes=[
                pltpu.VMEM((block * k_top, 2, HIDDEN_SIZE // 2), jnp.bfloat16),
                pltpu.SemaphoreType.DMA,
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",)),
    )(slots.reshape(-1), y_rows)
    return y[:n_tok]


def mini_ep4_fused_batched_moe_pallas(
    x_bf16: jax.Array,       # (T, 2304) bf16 (pre-quantized+decoded W13 input)
    x_amax: jax.Array,       # (T,) f32
    x_denom: jax.Array,      # () f32
    topk_ids: jax.Array,     # (T, 8) int32
    topk_weights: jax.Array, # (T, 8) f32
    w13_q: jax.Array,        # (L, E_loc, 2304, 2304) int4 (NVFP4) or float8_e4m3fn (MXFP8)
    w13_sc: jax.Array,       # (L, E_loc, 144 or 72, 2304) bf16
    w2_q: jax.Array,         # (L, E_loc, 1152, 2304) int4 (NVFP4) or float8_e4m3fn (MXFP8)
    w2_sc: jax.Array,        # (L, E_loc, 72 or 40, 2304) bf16
    w13_amax: jax.Array,     # (L, E_loc) f32
    w13_denom: jax.Array,    # (L,) f32
    w2_amax: jax.Array,      # (L, E_loc) f32
    w2_denom: jax.Array,     # (L,) f32
    *,
    layer_idx: jax.Array | int,
    chip_rank: jax.Array | int,
    is_nvfp4: bool,
    tile_rows: int | None = None,
    gate_softcap: float = MLP_GATE_SOFTCAP,
    up_softcap: float = MLP_UP_SOFTCAP,
) -> jax.Array:
    """Dual-TC expert-pinned EP=4 MoE. Keep the local sum in FP32 through psum."""
    n_tok = int(x_bf16.shape[0])
    e_loc = int(w13_q.shape[1])
    w13_sc_rows = int(w13_sc.shape[2])
    w2_sc_rows = int(w2_sc.shape[2])
    q_dtype = w13_q.dtype
    tr = choose_fused_tile_rows(n_tok) if tile_rows is None else int(tile_rows)

    packed = pack_dual_tc_ep4_tiles(
        x_bf16, x_amax, topk_ids, topk_weights,
        chip_rank=chip_rank, e_loc=e_loc, tile_rows=tr,
    )
    n_assign = topk_ids.size
    layer_i = jnp.asarray(layer_idx, dtype=jnp.int32)
    w13_amax_l = w13_amax[layer_i].astype(jnp.float32)  # (E_loc,)
    w2_amax_l = w2_amax[layer_i].astype(jnp.float32)    # (E_loc,)
    if is_nvfp4:
        recip13 = jnp.float32(1.0) / (jnp.asarray(x_denom, jnp.float32) * w13_denom[layer_i].astype(jnp.float32))
        recip2 = jnp.float32(1.0) / (jnp.float32(1536.0) * w2_denom[layer_i].astype(jnp.float32))
    else:
        recip13 = jnp.float32(1.0)
        recip2 = jnp.float32(1.0)

    meta_i32 = jnp.concatenate(
        [packed.u_eid, packed.u_start, packed.u_size, jnp.stack([layer_i, packed.n_runs])],
    )
    recip_f32 = jnp.stack([recip13, recip2], axis=0)
    accum_fn = _vmem_accum_nvfp4_col_chunk if is_nvfp4 else _vmem_accum_mxfp8_col_chunk
    w2_bn = 128 if tr >= 128 else 384

    def _kfn(
        meta_s,       # (3 * E_loc + 2,) i32: [u_eid, u_start, u_size, layer, n_runs]
        recip_s,      # (2,) f32: [recip13, recip2]
        w13a_s,       # (E_loc,) f32
        w2a_s,        # (E_loc,) f32
        tok_s,        # sorted token ids
        amax_s,       # sorted row maxima
        rw_s,         # sorted route weights
        x_hbm,        # (T, 2, 1152) bf16
        w13_q_hbm,    # (L, E_loc, 2304, 2304) int4 or float8_e4m3fn
        w13_sc_hbm,   # (L, E_loc, G13, 2304) bf16
        w2_q_hbm,     # (L, E_loc, 1152, 2304) int4 or float8_e4m3fn
        w2_sc_hbm,    # (L, E_loc, G2, 2304) bf16
        out_hbm,      # (T*K, 2, 1152) bf16, only local rows written
        x_buf,        # (2, TR, 2, 1152) bf16
        tile,         # (TR, 2304) bf16; W13 input then W2 output
        w13_q_buf,    # (2, 2304, 2304) int4 or float8_e4m3fn
        w13_sc_buf,   # (2, G13, 2304) bf16
        w2_q_buf,     # (2, 1152, 2304) int4 or float8_e4m3fn
        w2_sc_buf,    # (2, G2, 2304) bf16
        act_vmem,     # (TR, 1152) bf16
        out_buf,      # (2, TR, 2, 1152) bf16
        sem,          # [0:2] x, [2:4] w13_q, [4:6] w13_sc, [6:8] w2_q, [8:10] w2_sc, [10:12] out
    ):
        tc = pl.program_id(0)
        layer = meta_s[3 * e_loc]
        total_runs = meta_s[3 * e_loc + 1]
        my_steps = (total_runs + jnp.int32(1) - tc) >> jnp.int32(1)
        r13_sc = recip_s[0]
        r2_sc = recip_s[1]

        def _start_x(sl, start, size):
            # A 2x1152 BF16 row has no sublane padding, unlike 1x2304.
            @pl.when(size < tr)
            def _clear_tail():
                x_buf[sl] = jnp.zeros((tr, 2, HIDDEN_SIZE // 2), jnp.bfloat16)

            def _load(i, _):
                token = tok_s[start + i]
                pltpu.make_async_copy(x_hbm.at[token], x_buf.at[sl, i], sem.at[sl]).start()

            lax.fori_loop(0, size, _load, None)

        def _start_w13(sl, eid):
            pltpu.make_async_copy(w13_q_hbm.at[layer, eid], w13_q_buf.at[sl], sem.at[2 + sl]).start()
            pltpu.make_async_copy(w13_sc_hbm.at[layer, eid], w13_sc_buf.at[sl], sem.at[4 + sl]).start()

        def _wait_w13(sl, eid):
            pltpu.make_async_copy(w13_q_hbm.at[layer, eid], w13_q_buf.at[sl], sem.at[2 + sl]).wait()
            pltpu.make_async_copy(w13_sc_hbm.at[layer, eid], w13_sc_buf.at[sl], sem.at[4 + sl]).wait()

        def _start_w2(sl, eid):
            pltpu.make_async_copy(w2_q_hbm.at[layer, eid], w2_q_buf.at[sl], sem.at[6 + sl]).start()
            pltpu.make_async_copy(w2_sc_hbm.at[layer, eid], w2_sc_buf.at[sl], sem.at[8 + sl]).start()

        def _wait_w2(sl, eid):
            pltpu.make_async_copy(w2_q_hbm.at[layer, eid], w2_q_buf.at[sl], sem.at[6 + sl]).wait()
            pltpu.make_async_copy(w2_sc_hbm.at[layer, eid], w2_sc_buf.at[sl], sem.at[8 + sl]).wait()

        @pl.when(my_steps > jnp.int32(0))
        def _run():
            e0 = meta_s[tc]
            _start_w13(jnp.int32(0), e0)
            _start_w2(jnp.int32(0), e0)

            def _expert_step(st, _):
                ws = st & jnp.int32(1)
                nws = jnp.int32(1) - ws
                r_idx = (st << jnp.int32(1)) + tc
                cur_e = meta_s[r_idx]
                start = meta_s[e_loc + r_idx]
                size = meta_s[2 * e_loc + r_idx]
                cnt = (size + tr - 1) // tr

                def _rows(k):
                    return jnp.minimum(size - k * tr, tr)

                def _out_copy(k):
                    sl = k & 1
                    rows = _rows(k)
                    return pltpu.make_async_copy(
                        out_buf.at[sl, pl.ds(0, rows)],
                        out_hbm.at[pl.ds(start + k * tr, rows)],
                        sem.at[10 + sl],
                    )

                # Overlap next expert's weight DMAs across this entire expert's tiles!
                @pl.when(st + jnp.int32(1) < my_steps)
                def _pf_next_e():
                    nxt_e = meta_s[((st + jnp.int32(1)) << jnp.int32(1)) + tc]
                    _start_w13(nws, nxt_e)
                    _start_w2(nws, nxt_e)

                _start_x(jnp.int32(0), start, _rows(0))
                _wait_w13(ws, cur_e)

                def _tile_step(k, _):
                    ts = k & 1
                    base = start + k * tr

                    @pl.when(k + 1 < cnt)
                    def _pf_next_t():
                        _start_x(1 - ts, base + tr, _rows(k + 1))

                    # Tail lanes past this expert never leave VMEM.
                    rw_col = jnp.stack([rw_s[base + i] for i in range(tr)])[:, None]
                    if is_nvfp4:
                        xa_col = jnp.stack([amax_s[base + i] for i in range(tr)])[:, None]
                        alpha13 = (xa_col * w13a_s[cur_e]) * r13_sc
                    else:
                        alpha13 = jnp.ones((tr, 1), dtype=jnp.float32)
                    _wait_rows(x_hbm, x_buf.at[ts], sem.at[ts], _rows(k))
                    tile[...] = x_buf[ts].reshape(tr, HIDDEN_SIZE)
                    act_amax = _vmem_w13_swiglu_quant_w2(
                        tile,
                        w13_q_buf.at[ws],
                        w13_sc_buf.at[ws],
                        alpha13,
                        rw_col,
                        act_vmem,
                        bm=tr,
                        is_nvfp4=is_nvfp4,
                        gate_softcap=gate_softcap,
                        up_softcap=up_softcap,
                    )

                    @pl.when(k == jnp.int32(0))
                    def _wait_w2_once():
                        _wait_w2(ws, cur_e)

                    @pl.when(k >= jnp.int32(2))
                    def _wait_prev_out():
                        _out_copy(k - 2).wait()

                    alpha2 = (act_amax * w2a_s[cur_e]) * r2_sc if is_nvfp4 else jnp.ones((tr, 1), dtype=jnp.float32)
                    for c in range(HIDDEN_SIZE // w2_bn):
                        c0 = c * w2_bn
                        w2_c = accum_fn(
                            act_vmem, w2_q_buf.at[ws], w2_sc_buf.at[ws],
                            bm=tr, k_dim=INTERMEDIATE_SIZE, n_off=c0, bn=w2_bn,
                        )
                        tile[:, pl.ds(c0, w2_bn)] = (
                            (w2_c * alpha2).astype(jnp.bfloat16) if is_nvfp4 else w2_c.astype(jnp.bfloat16)
                        )

                    out_buf[ts] = tile[...].reshape(tr, 2, HIDDEN_SIZE // 2)
                    _out_copy(k).start()

                lax.fori_loop(0, cnt, _tile_step, None)
                _out_copy(cnt - 1).wait()

                @pl.when(cnt >= 2)
                def _drain_prev():
                    _out_copy(cnt - 2).wait()

            lax.fori_loop(0, my_steps, _expert_step, None)

    b_elem = 0.5 if is_nvfp4 else 1.0
    expert_bytes = int(
        (HIDDEN_SIZE * 2 * INTERMEDIATE_SIZE + INTERMEDIATE_SIZE * HIDDEN_SIZE) * b_elem
        + (w13_sc_rows * 2 * INTERMEDIATE_SIZE + w2_sc_rows * HIDDEN_SIZE) * 2
    )
    row_shape = (2, HIDDEN_SIZE // 2)
    y_rows = pl.pallas_call(
        _kfn,
        out_shape=jax.ShapeDtypeStruct((n_assign, *row_shape), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=7,
            grid=(2,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 5,
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((2, tr, *row_shape), jnp.bfloat16),
                pltpu.VMEM((tr, HIDDEN_SIZE), jnp.bfloat16),
                pltpu.VMEM((2, HIDDEN_SIZE, 2 * INTERMEDIATE_SIZE), q_dtype),
                pltpu.VMEM((2, w13_sc_rows, 2 * INTERMEDIATE_SIZE), jnp.bfloat16),
                pltpu.VMEM((2, INTERMEDIATE_SIZE, HIDDEN_SIZE), q_dtype),
                pltpu.VMEM((2, w2_sc_rows, HIDDEN_SIZE), jnp.bfloat16),
                pltpu.VMEM((tr, INTERMEDIATE_SIZE), jnp.bfloat16),
                pltpu.VMEM((2, tr, *row_shape), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((12,)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=48 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=2 * n_tok * 2 * (HIDDEN_SIZE * 2 * INTERMEDIATE_SIZE + INTERMEDIATE_SIZE * HIDDEN_SIZE),
            transcendentals=n_tok * 2 * INTERMEDIATE_SIZE,
            bytes_accessed=min(e_loc, n_tok * 2) * expert_bytes,
        ),
    )(
        meta_i32,
        recip_f32,
        w13_amax_l,
        w2_amax_l,
        packed.route_tok,
        packed.route_amax,
        packed.route_rw,
        packed.x_rows,
        w13_q,
        w13_sc,
        w2_q,
        w2_sc,
    )

    return _combine_ep4_rows(y_rows, packed.tok_slot_idx)


# ---------------------------------------------------------------------------
# 4C. Fused Native Rank-64 Loop Controller Kernels (Zero Pad Waste, 2x Less HBM)
# ---------------------------------------------------------------------------
def _ctrl_single_jax(
    dest: jax.Array,         # (T, 2304) f32 or bf16
    message: jax.Array,      # (T, 2304) f32 or bf16
    down_4608_64: jax.Array, # (4608, 64) bf16
    gf_64_4608: jax.Array,   # (64, 4608) bf16
    norm_w: jax.Array,       # (2304,) bf16
) -> jax.Array:
    """Exact pure-JAX reference for one native rank-64 loop controller stream + fused RMSNorm."""
    x = dest.astype(jnp.float32)
    m = message.astype(jnp.float32)
    eps = jnp.float32(RMS_NORM_EPS)
    x_rms = x * lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    m_rms = m * lax.rsqrt(jnp.mean(m * m, axis=-1, keepdims=True) + eps)
    inp = _round_bf16(jnp.concatenate([x_rms, m_rms], axis=-1))  # (T, 4608) bf16
    h = _round_bf16(
        lax.dot_general(
            inp, down_4608_64.astype(jnp.bfloat16), (((1,), (0,)), ((), ())),
            precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32,
        )
    )  # (T, 64) bf16
    gf = lax.dot_general(
        h, gf_64_4608.astype(jnp.bfloat16), (((1,), (0,)), ((), ())),
        precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32,
    )  # (T, 4608) f32
    gain = jnp.tanh(gf[:, :HIDDEN_SIZE])
    forget = jnp.tanh(gf[:, HIDDEN_SIZE:])
    z = (jnp.float32(1.0) - forget) * x + gain * m
    z_rms = z * lax.rsqrt(jnp.mean(z * z, axis=-1, keepdims=True) + eps)
    return _round_bf16(z_rms * norm_w.astype(jnp.bfloat16))


def _vmem_ctrl_run_stream(
    dest_2d,     # VMEM (bm, 2304) f32
    msg_2d,      # VMEM (bm, 2304) f32
    down_pair,   # VMEM (4608, 128) bf16
    gf_w,        # VMEM (64, 4608) bf16
    nw_2d,       # VMEM (1, 2304) f32
    out_2d,      # VMEM (bm, 2304) bf16
    z_scr,       # VMEM (bt, 2304) f32
    *,
    bm: int,
    bt: int,
    use_hi_64,
):
    """Run one rank-64 controller stream + fused RMSNorm in VMEM in `bt`-row tiles (zero VREG spills)."""
    inv_d = jnp.float32(1.0 / HIDDEN_SIZE)
    eps = jnp.float32(RMS_NORM_EPS)
    col_lt64 = lax.broadcasted_iota(jnp.int32, (bt, 128), 1) < 64
    for tb in range(bm // bt):
        t0 = tb * bt
        x_t = dest_2d[pl.ds(t0, bt), :]
        m_t = msg_2d[pl.ds(t0, bt), :]
        x_rms = (x_t * lax.rsqrt(jnp.sum(x_t * x_t, axis=-1, keepdims=True) * inv_d + eps)).astype(jnp.bfloat16)
        m_rms = (m_t * lax.rsqrt(jnp.sum(m_t * m_t, axis=-1, keepdims=True) * inv_d + eps)).astype(jnp.bfloat16)

        h_128 = lax.dot(
            x_rms, down_pair[pl.ds(0, HIDDEN_SIZE), :],
            precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32,
        ) + lax.dot(
            m_rms, down_pair[pl.ds(HIDDEN_SIZE, HIDDEN_SIZE), :],
            precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32,
        )
        h_sel = jnp.where(use_hi_64, pltpu.roll(h_128, 64, axis=1), h_128)
        # Keep full 128 lanes (lanes 64..127 zeroed) for native 128x128 MXU dot while gf_w stays 64 rows in HBM.
        h_mask_bf16 = jnp.where(col_lt64, h_sel, jnp.float32(0.0)).astype(jnp.bfloat16)

        sum_sq = jnp.zeros((bt, 1), dtype=jnp.float32)
        for c in range(HIDDEN_SIZE // 768):  # 3 chunks of 768
            c0 = c * 768
            gf_g_128 = jnp.pad(gf_w[:, pl.ds(c0, 768)], ((0, 64), (0, 0)))
            gf_f_128 = jnp.pad(gf_w[:, pl.ds(HIDDEN_SIZE + c0, 768)], ((0, 64), (0, 0)))
            g_l = lax.dot(
                h_mask_bf16, gf_g_128,
                precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32,
            )
            f_l = lax.dot(
                h_mask_bf16, gf_f_128,
                precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32,
            )
            x_c = dest_2d[pl.ds(t0, bt), pl.ds(c0, 768)]
            m_c = msg_2d[pl.ds(t0, bt), pl.ds(c0, 768)]
            z_c = (jnp.float32(1.0) - jnp.tanh(f_l)) * x_c + jnp.tanh(g_l) * m_c
            z_scr[:, pl.ds(c0, 768)] = z_c
            sum_sq = sum_sq + jnp.sum(z_c * z_c, axis=-1, keepdims=True)

        z_rstd = lax.rsqrt(sum_sq * inv_d + eps)
        for c in range(HIDDEN_SIZE // 768):
            c0 = c * 768
            z_c = z_scr[:, pl.ds(c0, 768)]
            nw_c = nw_2d[:, pl.ds(c0, 768)].astype(jnp.float32)
            out_2d[pl.ds(t0, bt), pl.ds(c0, 768)] = (z_c * z_rstd * nw_c).astype(jnp.bfloat16)


def mini_ctrl_qkv_norm_pallas(
    dest_qkv: jax.Array,     # (3, T, 2304) f32 or bf16
    msg_qkv: jax.Array,      # (3, T, 2304) f32 or bf16
    down_pairs: jax.Array,   # (12, 2, 4608, 128) bf16
    gain_forget: jax.Array,  # (12, 4, 64, 4608) bf16
    norm_w_qkv: jax.Array,   # (3, 2304) bf16
    *,
    core_idx: jax.Array | int,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Fused native rank-64 Q/K/V loop controller + RMSNorm -> `(3, T, 2304)` bf16.

    Collapses 6 `bf16_dense_pallas_v3` launches + 12 XLA RMSNorm/concat/tanh launches into ONE
    VMEM-fused Pallas call for `1 <= T <= 128` with zero rank padding (2x smaller controller HBM).
    """
    t_orig = int(dest_qkv.shape[1])
    if (not _should_use_pallas(use_pallas)) or t_orig == 0 or t_orig > 128:
        dp0 = down_pairs[core_idx, 0]
        dp1 = down_pairs[core_idx, 1]
        gf_l = gain_forget[core_idx]
        return jnp.stack(
            [
                _ctrl_single_jax(dest_qkv[0], msg_qkv[0], dp0[:, :64], gf_l[0], norm_w_qkv[0]),
                _ctrl_single_jax(dest_qkv[1], msg_qkv[1], dp0[:, 64:], gf_l[1], norm_w_qkv[1]),
                _ctrl_single_jax(dest_qkv[2], msg_qkv[2], dp1[:, :64], gf_l[2], norm_w_qkv[2]),
            ],
            axis=0,
        )

    bm = ((t_orig + 7) // 8) * 8
    bt = 8 if bm <= 8 else 16
    if bm % bt != 0:
        bm = ((bm + bt - 1) // bt) * bt
    pad_t = bm - t_orig
    d_in = jnp.pad(dest_qkv.astype(jnp.float32), ((0, 0), (0, pad_t), (0, 0))) if pad_t else dest_qkv.astype(jnp.float32)
    m_in = jnp.pad(msg_qkv.astype(jnp.float32), ((0, 0), (0, pad_t), (0, 0))) if pad_t else msg_qkv.astype(jnp.float32)
    nw_f32 = norm_w_qkv.astype(jnp.float32)[:, None, :]  # (3, 1, 2304) so (None, 1, 2304) BlockSpec matches as1==bs1==1
    c_arr = jnp.asarray([core_idx], dtype=jnp.int32)

    def _kfn(c_s, d_ref, m_ref, dp_ref, gf_ref, nw_ref, o_ref, z_scr):
        s = pl.program_id(0)
        _vmem_ctrl_run_stream(
            d_ref,
            m_ref,
            dp_ref,
            gf_ref,
            nw_ref,
            o_ref,
            z_scr,
            bm=bm,
            bt=bt,
            use_hi_64=(s & jnp.int32(1)) != jnp.int32(0),
        )

    out_pad = pl.pallas_call(
        _kfn,
        out_shape=jax.ShapeDtypeStruct((3, bm, HIDDEN_SIZE), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(3,),
            in_specs=[
                pl.BlockSpec((None, bm, HIDDEN_SIZE), lambda s, cs: (s, 0, 0)),
                pl.BlockSpec((None, bm, HIDDEN_SIZE), lambda s, cs: (s, 0, 0)),
                pl.BlockSpec((None, None, 2 * HIDDEN_SIZE, 128), lambda s, cs: (cs[0], s // 2, 0, 0)),
                pl.BlockSpec((None, None, 64, 2 * HIDDEN_SIZE), lambda s, cs: (cs[0], s, 0, 0)),
                pl.BlockSpec((None, 1, HIDDEN_SIZE), lambda s, cs: (s, 0, 0)),
            ],
            out_specs=pl.BlockSpec((None, bm, HIDDEN_SIZE), lambda s, cs: (s, 0, 0)),
            scratch_shapes=[pltpu.VMEM((bt, HIDDEN_SIZE), jnp.float32)],
        ),
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=32 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=3 * 2 * bm * (2 * HIDDEN_SIZE * 128 + 64 * 2 * HIDDEN_SIZE),
            transcendentals=3 * bm * 2 * HIDDEN_SIZE,
            bytes_accessed=3 * (2 * HIDDEN_SIZE * 128 * 2 + 64 * 2 * HIDDEN_SIZE * 2),
        ),
    )(c_arr, d_in, m_in, down_pairs.astype(jnp.bfloat16), gain_forget.astype(jnp.bfloat16), nw_f32)
    return out_pad[:, :t_orig, :] if pad_t else out_pad


def mini_ctrl_mlp_norm_pallas(
    dest_mlp: jax.Array,     # (T, 2304) f32 or bf16
    msg_mlp: jax.Array,      # (T, 2304) f32 or bf16
    down_pairs: jax.Array,   # (12, 2, 4608, 128) bf16 (uses pair 1, cols 64..127)
    gain_forget: jax.Array,  # (12, 4, 64, 4608) bf16 (uses stream 3)
    norm_w: jax.Array,       # (2304,) bf16
    *,
    core_idx: jax.Array | int,
    use_pallas: bool | None = None,
) -> jax.Array:
    """Fused native rank-64 MLP loop controller + RMSNorm -> `(T, 2304)` bf16."""
    t_orig = int(dest_mlp.shape[0])
    if (not _should_use_pallas(use_pallas)) or t_orig == 0 or t_orig > 128:
        return _ctrl_single_jax(
            dest_mlp, msg_mlp, down_pairs[core_idx, 1, :, 64:], gain_forget[core_idx, 3], norm_w
        )

    bm = ((t_orig + 7) // 8) * 8
    bt = 8 if bm <= 8 else 16
    if bm % bt != 0:
        bm = ((bm + bt - 1) // bt) * bt
    pad_t = bm - t_orig
    d_in = jnp.pad(dest_mlp.astype(jnp.float32), ((0, pad_t), (0, 0))) if pad_t else dest_mlp.astype(jnp.float32)
    m_in = jnp.pad(msg_mlp.astype(jnp.float32), ((0, pad_t), (0, 0))) if pad_t else msg_mlp.astype(jnp.float32)
    nw_f32 = norm_w.astype(jnp.float32)[None, :]  # (1, 2304)
    c_arr = jnp.asarray([core_idx], dtype=jnp.int32)

    def _kfn(c_s, d_ref, m_ref, dp_ref, gf_ref, nw_ref, o_ref, z_scr):
        _vmem_ctrl_run_stream(
            d_ref,
            m_ref,
            dp_ref,
            gf_ref,
            nw_ref,
            o_ref,
            z_scr,
            bm=bm,
            bt=bt,
            use_hi_64=jnp.bool_(True),
        )

    out_pad = pl.pallas_call(
        _kfn,
        out_shape=jax.ShapeDtypeStruct((bm, HIDDEN_SIZE), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((bm, HIDDEN_SIZE), lambda i, cs: (0, 0)),
                pl.BlockSpec((bm, HIDDEN_SIZE), lambda i, cs: (0, 0)),
                pl.BlockSpec((None, None, 2 * HIDDEN_SIZE, 128), lambda i, cs: (cs[0], 1, 0, 0)),
                pl.BlockSpec((None, None, 64, 2 * HIDDEN_SIZE), lambda i, cs: (cs[0], 3, 0, 0)),
                pl.BlockSpec((1, HIDDEN_SIZE), lambda i, cs: (0, 0)),
            ],
            out_specs=pl.BlockSpec((bm, HIDDEN_SIZE), lambda i, cs: (0, 0)),
            scratch_shapes=[pltpu.VMEM((bt, HIDDEN_SIZE), jnp.float32)],
        ),
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=32 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=2 * bm * (2 * HIDDEN_SIZE * 128 + 64 * 2 * HIDDEN_SIZE),
            transcendentals=bm * 2 * HIDDEN_SIZE,
            bytes_accessed=2 * HIDDEN_SIZE * 128 * 2 + 64 * 2 * HIDDEN_SIZE * 2,
        ),
    )(c_arr, d_in, m_in, down_pairs.astype(jnp.bfloat16), gain_forget.astype(jnp.bfloat16), nw_f32)
    return out_pad[:t_orig, :] if pad_t else out_pad


# ---------------------------------------------------------------------------
# 5. Dual-TC VMEM-Fused SWA Decode Kernels (`g_ratio=3`, `2176`-col QKVGR+Sink)
# ---------------------------------------------------------------------------
def mini_swa_fused_m1_pallas(
    qkvgr_raw: jax.Array,      # (8, 2176) bf16: [q(768), gate(768), r(96)+sink(6)+pad(26), k(256), v(256)]
    ck_b_8: jax.Array,         # (L_all, 8, 256) bf16 hoisted past_k (rows 0..2 valid)
    cv_b_8: jax.Array,         # (L_all, 8, 256) bf16 hoisted past_v (rows 0..2 valid)
    k_conv_all: jax.Array,     # (L_phys_loc, 8, 256) f32 static K ShortConv weights (rows 0..3)
    v_conv_all: jax.Array,     # (L_phys_loc, 8, 256) f32 static V ShortConv weights (rows 0..3)
    q_clip_8: jax.Array,       # (L_phys_loc, 2, 8, 128) f32 hoisted padded Q clip (rows 0..2 valid)
    rel_clip_8: jax.Array,     # (L_phys_loc, 2, 8, 128) f32 hoisted padded Rel clip (rows 0..2, cols 0..15)
    rel_bias_rev_t: jax.Array, # (L_phys_loc, 16, 1024) bf16 reversed-transposed relative bias
    k_ring: jax.Array,         # (L_swa_visit, S, 2, 1024, 128) int8 read-only SWA K ring
    v_ring: jax.Array,         # (L_swa_visit, S, 2, 1024, 128) int8 read-only SWA V ring
    ks_slot_8: jax.Array,      # (L_swa_visit, 2, 8, 1024) bf16 hoisted slot K scales
    vs_slot_8: jax.Array,      # (L_swa_visit, 2, 8, 1024) bf16 hoisted slot V scales
    valid_f32: jax.Array,      # (8, 1024) f32 hoisted ring validity mask
    q_positions: jax.Array,    # (1, 1) int32
    *,
    swa_idx: jax.Array | int,
    layer_idx: jax.Array | int,
    slot_id: jax.Array | int,
    loc_idx: jax.Array | int | None = None,
    qk_clip: float = QK_L2_CLIP_THRESHOLD,
    rel_clip_thr: float = REL_L2_CLIP_THRESHOLD,
    rms_norm_eps: float = RMS_NORM_EPS,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Dual-TC VMEM-fused SWA M=1 kernel for Mini (`H_q=6, H_kv=2, g_ratio=3`).

    Eliminates 40x XLA 5D ring gathers, K/V ShortConvs, Q/K/R L2-clips, V RMSNorms,
    INT8 KV quantizations, and relative-bias transposes in ONE Dual-TC Pallas call.
    Uses separate `loc_idx` (physical local layer 0..19) for weights and `swa_idx`
    (chronological SWA visit 0..39) for KV rings/scales.
    """
    h_kv = KV_HEADS_PER_CHIP  # 2
    g_ratio = Q_HEADS_PER_CHIP // h_kv  # 3
    head_dim = HEAD_DIM       # 128
    d_rel = D_REL             # 16
    w_len = int(k_ring.shape[-2])
    scale_log2 = float((1.0 / math.sqrt(head_dim)) * LOG2E)
    qp0 = q_positions[0, 0]

    swa_arr = jnp.asarray([swa_idx], dtype=jnp.int32)
    loc_arr = jnp.asarray([swa_idx if loc_idx is None else loc_idx], dtype=jnp.int32)
    il_arr = jnp.asarray([layer_idx], dtype=jnp.int32)
    sl_arr = jnp.asarray([slot_id], dtype=jnp.int32)
    sh_arr = jnp.asarray([(qp0 + 1) % w_len], dtype=jnp.int32)

    def _kfn(
        sw_s, loc_s, il_s, sl_s, sh_s,
        qkvgr_ref, ck_ref, cv_ref, kc_ref, vc_ref, qclip_ref, rclip_ref, rbw_ref,
        kr_ref, vr_ref, ks_ref, vs_ref, vf_ref,
        gated_ref, kq_ref, vq_ref, kvsc_ref, kwin_ref, vwin_ref,
    ):
        h = pl.program_id(0)
        row_iota = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        col_iota = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        row0_m = row_iota == 0
        col_lt16 = col_iota < 16
        col0_m = col_iota == 0
        z = jnp.zeros((8, 128), dtype=jnp.float32)

        # 1. Extract Q (3x128) and Gate (3x128) for head-group `h` into rows 0..2 of (8, 128)
        q_f32 = z
        g_f32 = z
        for i in range(g_ratio):
            qt = jnp.where(
                h == 0,
                qkvgr_ref[:, pl.ds(i * 128, 128)],
                qkvgr_ref[:, pl.ds(384 + i * 128, 128)],
            )
            qt0 = jnp.where(row0_m, qt.astype(jnp.float32), z)
            q_f32 = q_f32 + (qt0 if i == 0 else pltpu.roll(qt0, i, axis=0))

            gt = jnp.where(
                h == 0,
                qkvgr_ref[:, pl.ds(768 + i * 128, 128)],
                qkvgr_ref[:, pl.ds(1152 + i * 128, 128)],
            )
            gt0 = jnp.where(row0_m, gt.astype(jnp.float32), z)
            g_f32 = g_f32 + (gt0 if i == 0 else pltpu.roll(gt0, i, axis=0))

        q_y = q_f32 * qclip_ref[...].astype(jnp.float32)
        q_norm = jnp.sqrt(jnp.sum(q_y * q_y, axis=-1, keepdims=True)) + jnp.float32(1e-6)
        q_t = (q_y * jnp.minimum(jnp.float32(qk_clip) / q_norm, jnp.float32(1.0))).astype(jnp.bfloat16)

        # 2. Extract R (3x16) and Sinks (3) from single 128-col tile `[1536:1664]`
        # Layout: cols 0..47 = R(h=0), cols 48..95 = R(h=1), cols 96..98 = sink(h=0), cols 99..101 = sink(h=1)
        rs_row0 = jnp.where(row0_m, qkvgr_ref[:, pl.ds(1536, 128)].astype(jnp.float32), z)
        r_f32 = z
        for i in range(g_ratio):
            sh0 = (128 - i * 16) % 128
            sh1 = (128 - (48 + i * 16)) % 128
            r_h0 = rs_row0 if sh0 == 0 else pltpu.roll(rs_row0, sh0, axis=1)
            r_h1 = pltpu.roll(rs_row0, sh1, axis=1)
            ri = jnp.where(col_lt16, jnp.where(h == 0, r_h0, r_h1), z)
            r_f32 = r_f32 + (ri if i == 0 else pltpu.roll(ri, i, axis=0))

        r_y = r_f32 * rclip_ref[...].astype(jnp.float32)
        r_norm = jnp.sqrt(jnp.sum(r_y * r_y, axis=-1, keepdims=True)) + jnp.float32(1e-6)
        r_t_128 = (r_y * jnp.minimum(jnp.float32(rel_clip_thr) / r_norm, jnp.float32(1.0))).astype(jnp.bfloat16)

        sk_col0 = z
        for i in range(g_ratio):
            sh0 = (128 - (96 + i)) % 128
            sh1 = (128 - (99 + i)) % 128
            si = jnp.where(col0_m, jnp.where(h == 0, pltpu.roll(rs_row0, sh0, axis=1), pltpu.roll(rs_row0, sh1, axis=1)), z)
            sk_col0 = sk_col0 + (si if i == 0 else pltpu.roll(si, i, axis=0))
        sk_v = jnp.sum(sk_col0, axis=-1, keepdims=True) * jnp.float32(LOG2E)  # (8, 1)

        inv_sqrt5 = jnp.float32(1.0 / math.sqrt(5.0))
        # 3. K ShortConv + L2-clip + INT8 quant (exact BF16 `k_h_bf16` for self-attn)
        kp_raw = jnp.where(
            row0_m,
            jnp.where(h == 0, qkvgr_ref[:, pl.ds(1664, 128)], qkvgr_ref[:, pl.ds(1792, 128)]).astype(jnp.float32),
            z,
        )
        pk = ck_ref[...].astype(jnp.float32)
        kw = kc_ref[...].astype(jnp.float32)
        k_win4 = jnp.where(row_iota < 3, pk, jnp.where(row_iota == 3, pltpu.roll(kp_raw, 3, axis=0), z))
        k_conv_sum = jnp.sum(jnp.where(row_iota < 4, k_win4 * kw, z), axis=0, keepdims=True)
        k_c_1 = (jnp.sum(kp_raw, axis=0, keepdims=True) + k_conv_sum) * inv_sqrt5
        k_c_8 = jnp.broadcast_to(k_c_1, (8, 128)).astype(jnp.bfloat16).astype(jnp.float32)
        k_norm = jnp.sqrt(jnp.sum(k_c_8 * k_c_8, axis=-1, keepdims=True)) + jnp.float32(1e-6)
        k_h_bf16 = (k_c_8 * jnp.minimum(jnp.float32(qk_clip) / k_norm, jnp.float32(1.0))).astype(jnp.bfloat16)
        k_h_f32 = k_h_bf16.astype(jnp.float32)
        k_sc_bf16 = jnp.maximum(jnp.max(jnp.abs(k_h_f32), axis=-1, keepdims=True) / jnp.float32(127.0), jnp.float32(1e-12)).astype(jnp.bfloat16)
        k_q_i8 = jnp.clip(jnp.rint(k_h_f32 / k_sc_bf16.astype(jnp.float32)), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
        k_q_f32 = (k_q_i8.astype(jnp.bfloat16) * k_sc_bf16).astype(jnp.bfloat16).astype(jnp.float32)

        # 4. V ShortConv + RMSNorm + INT8 quant (dequantized INT8 `v_q_f32` matches cached ring for exact Q=1/Q=8 parity)
        vp_raw = jnp.where(
            row0_m,
            jnp.where(h == 0, qkvgr_ref[:, pl.ds(1920, 128)], qkvgr_ref[:, pl.ds(2048, 128)]).astype(jnp.float32),
            z,
        )
        pv = cv_ref[...].astype(jnp.float32)
        vw = vc_ref[...].astype(jnp.float32)
        v_win4 = jnp.where(row_iota < 3, pv, jnp.where(row_iota == 3, pltpu.roll(vp_raw, 3, axis=0), z))
        v_conv_sum = jnp.sum(jnp.where(row_iota < 4, v_win4 * vw, z), axis=0, keepdims=True)
        v_c_1 = (jnp.sum(vp_raw, axis=0, keepdims=True) + v_conv_sum) * inv_sqrt5
        v_c_8 = jnp.broadcast_to(v_c_1, (8, 128)).astype(jnp.bfloat16).astype(jnp.float32)
        v_inv = lax.rsqrt(jnp.mean(v_c_8 * v_c_8, axis=-1, keepdims=True) + jnp.float32(rms_norm_eps))
        v_h_bf16 = (v_c_8 * v_inv).astype(jnp.bfloat16)
        v_h_f32 = v_h_bf16.astype(jnp.float32)
        v_sc_bf16 = jnp.maximum(jnp.max(jnp.abs(v_h_f32), axis=-1, keepdims=True) / jnp.float32(127.0), jnp.float32(1e-12)).astype(jnp.bfloat16)
        v_q_i8 = jnp.clip(jnp.rint(v_h_f32 / v_sc_bf16.astype(jnp.float32)), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
        v_q_f32 = (v_q_i8.astype(jnp.bfloat16) * v_sc_bf16).astype(jnp.bfloat16).astype(jnp.float32)

        kq_ref[0] = k_q_i8
        vq_ref[0] = v_q_i8
        kvsc_ref[0] = jnp.where(col0_m, k_sc_bf16, v_sc_bf16)
        kwin_ref[...] = jnp.where(row_iota < 3, pltpu.roll(k_win4, 7, axis=0), z).astype(jnp.bfloat16)
        vwin_ref[...] = jnp.where(row_iota < 3, pltpu.roll(v_win4, 7, axis=0), z).astype(jnp.bfloat16)

        # 5. SWA Ring Attention + VMEM pltpu.roll rel_bias + fused sigmoid(gate)
        k_t = kr_ref[0].astype(jnp.bfloat16)
        v_t = vr_ref[0].astype(jnp.bfloat16)
        ks_t = ks_ref[0:1, :].astype(jnp.float32) * jnp.float32(scale_log2)
        vf_t = vf_ref[0:1, :]
        vs_t = jnp.where(vf_t > 0.5, vs_ref[0:1, :].astype(jnp.float32), jnp.float32(0.0))

        rbw_128 = jnp.pad(rbw_ref[...], ((0, 128 - d_rel), (0, 0)))
        rb_rev_scores = lax.dot_general(
            r_t_128, rbw_128, dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ) * jnp.float32(LOG2E)
        rb_self = rb_rev_scores[:, w_len - 1 : w_len]
        rb_ring = pltpu.roll(rb_rev_scores, shift=sh_s[0], axis=1)

        logits2 = lax.dot_general(
            q_t, k_t, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ) * ks_t + rb_ring
        logits2 = jnp.where(vf_t > 0.5, logits2, jnp.float32(NEG_INF))

        lg_s = jnp.sum(q_t.astype(jnp.float32) * k_q_f32, axis=-1, keepdims=True) * jnp.float32(scale_log2) + rb_self
        m_all = jnp.maximum(jnp.maximum(jnp.max(logits2, axis=-1, keepdims=True), lg_s), sk_v)
        p_r = jnp.where(vf_t > 0.5, jnp.exp2(logits2 - m_all), jnp.float32(0.0))
        p_s = jnp.exp2(lg_s - m_all)
        p_sk = jnp.exp2(sk_v - m_all)
        l_all = jnp.sum(p_r, axis=-1, keepdims=True) + p_s + p_sk

        p_vs = (p_r * vs_t).astype(jnp.bfloat16)
        acc = lax.dot_general(
            p_vs, v_t, dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ) + p_s * v_q_f32
        out_f32 = (acc / jnp.maximum(l_all, jnp.float32(1e-12))) * jax.nn.sigmoid(g_f32)

        for i in range(g_ratio):
            ri = out_f32 if i == 0 else pltpu.roll(out_f32, 8 - i, axis=0)
            gated_ref[:, pl.ds(i * 128, 128)] = jnp.where(row0_m, ri, z).astype(jnp.bfloat16)

    return pl.pallas_call(
        _kfn,
        out_shape=[
            jax.ShapeDtypeStruct((8, LOCAL_Q_DIM), jnp.bfloat16),
            jax.ShapeDtypeStruct((h_kv, 8, head_dim), jnp.int8),
            jax.ShapeDtypeStruct((h_kv, 8, head_dim), jnp.int8),
            jax.ShapeDtypeStruct((h_kv, 8, head_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, 256), jnp.bfloat16),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(h_kv,),
            in_specs=[
                pl.BlockSpec((8, MINI_LOCAL_QKVGRS_COLS), lambda h, *_: (0, 0)),
                pl.BlockSpec((None, 8, head_dim), lambda h, sw, loc, il, sl, sh: (il[0], 0, h)),
                pl.BlockSpec((None, 8, head_dim), lambda h, sw, loc, il, sl, sh: (il[0], 0, h)),
                pl.BlockSpec((None, 8, head_dim), lambda h, sw, loc, il, sl, sh: (loc[0], 0, h)),
                pl.BlockSpec((None, 8, head_dim), lambda h, sw, loc, il, sl, sh: (loc[0], 0, h)),
                pl.BlockSpec((None, None, 8, head_dim), lambda h, sw, loc, il, sl, sh: (loc[0], h, 0, 0)),
                pl.BlockSpec((None, None, 8, head_dim), lambda h, sw, loc, il, sl, sh: (loc[0], h, 0, 0)),
                pl.BlockSpec((None, d_rel, w_len), lambda h, sw, loc, il, sl, sh: (loc[0], 0, 0)),
                pl.BlockSpec((None, None, 1, w_len, head_dim), lambda h, sw, loc, il, sl, sh: (sw[0], sl[0], h, 0, 0)),
                pl.BlockSpec((None, None, 1, w_len, head_dim), lambda h, sw, loc, il, sl, sh: (sw[0], sl[0], h, 0, 0)),
                pl.BlockSpec((None, None, 8, w_len), lambda h, sw, loc, il, sl, sh: (sw[0], h, 0, 0)),
                pl.BlockSpec((None, None, 8, w_len), lambda h, sw, loc, il, sl, sh: (sw[0], h, 0, 0)),
                pl.BlockSpec((8, w_len), lambda h, *_: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((8, g_ratio * head_dim), lambda h, *_: (0, h)),
                pl.BlockSpec((1, 8, head_dim), lambda h, *_: (h, 0, 0)),
                pl.BlockSpec((1, 8, head_dim), lambda h, *_: (h, 0, 0)),
                pl.BlockSpec((1, 8, head_dim), lambda h, *_: (h, 0, 0)),
                pl.BlockSpec((8, head_dim), lambda h, *_: (0, h)),
                pl.BlockSpec((8, head_dim), lambda h, *_: (0, h)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=pl.CostEstimate(
            flops=int(h_kv * 8 * w_len * (4 * head_dim + 2 * d_rel)),
            transcendentals=int(h_kv * 8 * w_len),
            bytes_accessed=int(h_kv * (2 * w_len * head_dim + 2 * w_len * 2) + d_rel * w_len * 2 + 8 * MINI_LOCAL_QKVGRS_COLS * 2),
        ),
    )(
        swa_arr, loc_arr, il_arr, sl_arr, sh_arr,
        qkvgr_raw.astype(jnp.bfloat16), ck_b_8, cv_b_8, k_conv_all, v_conv_all,
        q_clip_8, rel_clip_8, rel_bias_rev_t,
        k_ring, v_ring, ks_slot_8, vs_slot_8, valid_f32,
    )


def mini_swa_fused_q8_pallas(
    qkvgrs: jax.Array,             # (B, 2..8, 2176) bf16
    past_k_all: jax.Array,         # (L_all, B, 8, 256) bf16
    past_v_all: jax.Array,         # (L_all, B, 8, 256) bf16
    k_conv_all: jax.Array,         # (L_phys_loc, 8, 256) f32
    v_conv_all: jax.Array,         # (L_phys_loc, 8, 256) f32
    q_clip_all: jax.Array,         # (L_phys_loc, 2, 8, 128) f32
    rel_clip_all: jax.Array,       # (L_phys_loc, 2, 8, 128) f32
    rel_bias_rev_t_all: jax.Array, # (L_phys_loc, 16, 1024) bf16
    swa_kr_ro: jax.Array,          # (L_swa_visit, S, 2, 1024, 128) int8
    swa_vr_ro: jax.Array,          # (L_swa_visit, S, 2, 1024, 128) int8
    swa_ks_ro: jax.Array,          # (L_swa_visit, B, 2, 8, 1024) bf16
    swa_vs_ro: jax.Array,          # (L_swa_visit, B, 2, 8, 1024) bf16
    valid_8_bf16: jax.Array,       # (B, 8, 1024) bf16
    slot_ids: jax.Array,           # (B,) int32
    qp0_mod_w: jax.Array,          # (B,) int32
    *,
    swa_idx: jax.Array | int,
    layer_idx: jax.Array | int,
    loc_idx: jax.Array | int | None = None,
    wo_all: jax.Array | None = None,
    return_raw_kvsc: bool = False,
    qk_clip: float = QK_L2_CLIP_THRESHOLD,
    rel_clip_thr: float = REL_L2_CLIP_THRESHOLD,
    rms_norm_eps: float = RMS_NORM_EPS,
):
    """Dual-TC VMEM-fused SWA Verify (`2 <= Q <= 8`, `B >= 1`) for Mini (`H_q=6, H_kv=2, g_ratio=3`).

    When `wo_all` (`(L_phys_loc, 768, 2304) bf16`) is supplied, fuses the local `W_o` output projection
    directly into the same Dual-TC VMEM kernel (overlapping `wo` DMA with SWA KV ring DMA) and returns
    `(wo_partial (B, Q, 2304) f32, kq, vq, ks, vs)` instead of `(gated (B, Q, 768) bf16, ...)`.
    """
    fuse_wo = wo_all is not None
    bsz, q_len = int(qkvgrs.shape[0]), int(qkvgrs.shape[1])
    pad_q = 8 - q_len
    h_kv = KV_HEADS_PER_CHIP  # 2
    g_ratio = Q_HEADS_PER_CHIP // h_kv  # 3
    q_rows = g_ratio * 8  # 24 = 3 * 8 exact TPU sublanes!
    head_dim = HEAD_DIM   # 128
    d_rel = D_REL         # 16
    w_len = int(swa_kr_ro.shape[-2])

    qkvgrs_in = jnp.pad(qkvgrs.astype(jnp.bfloat16), ((0, 0), (0, pad_q), (0, 0))) if pad_q > 0 else qkvgrs.astype(jnp.bfloat16)
    valid_in = valid_8_bf16.astype(jnp.bfloat16)
    if int(valid_in.shape[1]) < 8:
        valid_in = jnp.pad(valid_in, ((0, 0), (0, 8 - int(valid_in.shape[1])), (0, 0)))

    swa_arr = jnp.asarray([swa_idx], dtype=jnp.int32)
    loc_arr = jnp.asarray([swa_idx if loc_idx is None else loc_idx], dtype=jnp.int32)
    il_arr = jnp.asarray([layer_idx], dtype=jnp.int32)
    slot_ids_i32 = jnp.asarray(slot_ids, dtype=jnp.int32).reshape(bsz)
    qp0_i32 = jnp.asarray(qp0_mod_w, dtype=jnp.int32).reshape(bsz)

    scale_log2 = float((1.0 / math.sqrt(head_dim)) * LOG2E)
    neg_inf_log2 = float(NEG_INF * LOG2E)
    inv_sqrt5_f32 = float(1.0 / math.sqrt(5.0))
    w_mask_i32 = int(w_len - 1)
    reduce_wo_in_kernel = fuse_wo and (bsz == 1)
    peer_core = 0 if _is_tpu_interpret_active() else 1

    def _kfn(
        sw_s, loc_s, il_s, sl_s, qp0_s,
        qkvgr_ref, pk_ref, pv_ref, kc_ref, vc_ref, qclip_ref, rclip_ref, rbw_ref,
        kr_ref, vr_ref, ks_ref, vs_ref, val_ref,
        *tail_refs,
    ):
        if reduce_wo_in_kernel:
            wo_ref, out0_ref, kq_ref, vq_ref, kvsc_ref, wo_vmem, peer_vmem, dma_sem, bsem = tail_refs
            b = jnp.int32(0)
            h = pl.program_id(0)
        elif fuse_wo:
            wo_ref, out0_ref, kq_ref, vq_ref, kvsc_ref = tail_refs
            wo_vmem = peer_vmem = dma_sem = bsem = None
            b = pl.program_id(0)
            h = pl.program_id(1)
        else:
            wo_ref = wo_vmem = peer_vmem = dma_sem = bsem = None
            out0_ref, kq_ref, vq_ref, kvsc_ref = tail_refs
            b = pl.program_id(0)
            h = pl.program_id(1)
        sh0 = (qp0_s[b] + jnp.int32(1)) & jnp.int32(w_mask_i32)

        row_iota = lax.broadcasted_iota(jnp.int32, (8, head_dim), 0)
        col_iota = lax.broadcasted_iota(jnp.int32, (8, head_dim), 1)
        col_lt16 = col_iota < d_rel
        col0_m = col_iota == 0
        z = jnp.zeros((8, head_dim), dtype=jnp.float32)

        # 1. Extract Q (3 heads x 8 tokens x 128) & apply q_clip
        qc_8 = qclip_ref[...].astype(jnp.float32)
        q_tiles = []
        for g in range(g_ratio):
            qg_raw = jnp.where(
                h == 0,
                qkvgr_ref[0, :, pl.ds(g * head_dim, head_dim)],
                qkvgr_ref[0, :, pl.ds(384 + g * head_dim, head_dim)],
            ).astype(jnp.float32)
            qc_g = jnp.sum(jnp.where(row_iota == g, qc_8, z), axis=0, keepdims=True)
            qy_g = qg_raw * qc_g
            qn_g = jnp.sqrt(jnp.sum(qy_g * qy_g, axis=-1, keepdims=True)) + jnp.float32(1e-6)
            q_tiles.append((qy_g * jnp.minimum(jnp.float32(qk_clip) / qn_g, jnp.float32(1.0))).astype(jnp.bfloat16))
        q_tile = jnp.concatenate(q_tiles, axis=0)  # (24, 128) bf16

        # 2. Extract R (3 heads x 8 x 16) and Sinks (3 heads x 8) from `[1536:1664]`
        rs_raw = qkvgr_ref[0, :, pl.ds(1536, head_dim)].astype(jnp.float32)  # (8, 128)
        rc_8 = rclip_ref[...].astype(jnp.float32)
        r_tiles = []
        for g in range(g_ratio):
            sh0_r = (head_dim - g * d_rel) % head_dim
            sh1_r = (head_dim - (48 + g * d_rel)) % head_dim
            r_h0 = rs_raw if sh0_r == 0 else pltpu.roll(rs_raw, sh0_r, axis=1)
            r_h1 = pltpu.roll(rs_raw, sh1_r, axis=1)
            rg_raw = jnp.where(col_lt16, jnp.where(h == 0, r_h0, r_h1), z)
            rc_g = jnp.sum(jnp.where(row_iota == g, rc_8, z), axis=0, keepdims=True)
            ry_g = rg_raw * rc_g
            rn_g = jnp.sqrt(jnp.sum(ry_g * ry_g, axis=-1, keepdims=True)) + jnp.float32(1e-6)
            r_tiles.append((ry_g * jnp.minimum(jnp.float32(rel_clip_thr) / rn_g, jnp.float32(1.0))).astype(jnp.bfloat16))
        r_tile_128 = jnp.concatenate(r_tiles, axis=0)  # (24, 128) bf16

        s_sel = jnp.where(h == 0, pltpu.roll(rs_raw, 128 - 96, axis=1), pltpu.roll(rs_raw, 128 - 99, axis=1))
        sk_tiles = [
            jnp.broadcast_to(jnp.sum(jnp.where(col_iota == g, s_sel, z), axis=-1, keepdims=True), (8, head_dim))
            for g in range(g_ratio)
        ]
        sk2 = jnp.concatenate(sk_tiles, axis=0)[:, 0:1] * jnp.float32(LOG2E)  # (24, 1)

        # 3. 4-tap causal K ShortConv + L2-clip + INT8 quant
        inv_sqrt5 = jnp.float32(inv_sqrt5_f32)
        kp_raw = jnp.where(
            h == 0,
            qkvgr_ref[0, :, pl.ds(1664, head_dim)],
            qkvgr_ref[0, :, pl.ds(1792, head_dim)],
        ).astype(jnp.float32)
        pk_raw = pk_ref[...].astype(jnp.float32)
        kw = kc_ref[...].astype(jnp.float32)
        kw0 = jnp.sum(jnp.where(row_iota == 0, kw, z), axis=0, keepdims=True)
        kw1 = jnp.sum(jnp.where(row_iota == 1, kw, z), axis=0, keepdims=True)
        kw2 = jnp.sum(jnp.where(row_iota == 2, kw, z), axis=0, keepdims=True)
        kw3 = jnp.sum(jnp.where(row_iota == 3, kw, z), axis=0, keepdims=True)
        k_tap0 = jnp.where(row_iota >= 3, pltpu.roll(kp_raw, 3, axis=0), pk_raw)
        k_tap1 = jnp.where(row_iota >= 2, pltpu.roll(kp_raw, 2, axis=0), pltpu.roll(pk_raw, 7, axis=0))
        k_tap2 = jnp.where(row_iota >= 1, pltpu.roll(kp_raw, 1, axis=0), pltpu.roll(pk_raw, 6, axis=0))
        k_c = ((kp_raw + (k_tap0 * kw0 + k_tap1 * kw1 + k_tap2 * kw2 + kp_raw * kw3)) * inv_sqrt5).astype(jnp.bfloat16).astype(jnp.float32)
        k_norm = jnp.sqrt(jnp.sum(k_c * k_c, axis=-1, keepdims=True)) + jnp.float32(1e-6)
        kn_bf16 = (k_c * jnp.minimum(jnp.float32(qk_clip) / k_norm, jnp.float32(1.0))).astype(jnp.bfloat16)
        k_h = kn_bf16.astype(jnp.float32)
        k_sc_bf16 = jnp.maximum(jnp.max(jnp.abs(k_h), axis=-1, keepdims=True) / jnp.float32(127.0), jnp.float32(1e-12)).astype(jnp.bfloat16)
        k_q_i8 = jnp.clip(jnp.rint(k_h / k_sc_bf16.astype(jnp.float32)), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
        kn_q_bf16 = (k_q_i8.astype(jnp.bfloat16) * k_sc_bf16).astype(jnp.bfloat16)

        # 4. 4-tap causal V ShortConv + RMSNorm + INT8 quant
        vp_raw = jnp.where(
            h == 0,
            qkvgr_ref[0, :, pl.ds(1920, head_dim)],
            qkvgr_ref[0, :, pl.ds(2048, head_dim)],
        ).astype(jnp.float32)
        pv_raw = pv_ref[...].astype(jnp.float32)
        vw = vc_ref[...].astype(jnp.float32)
        vw0 = jnp.sum(jnp.where(row_iota == 0, vw, z), axis=0, keepdims=True)
        vw1 = jnp.sum(jnp.where(row_iota == 1, vw, z), axis=0, keepdims=True)
        vw2 = jnp.sum(jnp.where(row_iota == 2, vw, z), axis=0, keepdims=True)
        vw3 = jnp.sum(jnp.where(row_iota == 3, vw, z), axis=0, keepdims=True)
        v_tap0 = jnp.where(row_iota >= 3, pltpu.roll(vp_raw, 3, axis=0), pv_raw)
        v_tap1 = jnp.where(row_iota >= 2, pltpu.roll(vp_raw, 2, axis=0), pltpu.roll(pv_raw, 7, axis=0))
        v_tap2 = jnp.where(row_iota >= 1, pltpu.roll(vp_raw, 1, axis=0), pltpu.roll(pv_raw, 6, axis=0))
        v_c = ((vp_raw + (v_tap0 * vw0 + v_tap1 * vw1 + v_tap2 * vw2 + vp_raw * vw3)) * inv_sqrt5).astype(jnp.bfloat16).astype(jnp.float32)
        v_inv = lax.rsqrt(jnp.mean(v_c * v_c, axis=-1, keepdims=True) + jnp.float32(rms_norm_eps))
        vn_bf16 = (v_c * v_inv).astype(jnp.bfloat16)
        v_h = vn_bf16.astype(jnp.float32)
        v_sc_bf16 = jnp.maximum(jnp.max(jnp.abs(v_h), axis=-1, keepdims=True) / jnp.float32(127.0), jnp.float32(1e-12)).astype(jnp.bfloat16)
        v_q_i8 = jnp.clip(jnp.rint(v_h / v_sc_bf16.astype(jnp.float32)), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
        vn_q_bf16 = (v_q_i8.astype(jnp.bfloat16) * v_sc_bf16).astype(jnp.bfloat16)

        kq_ref[0, 0] = k_q_i8
        vq_ref[0, 0] = v_q_i8
        kvsc_ref[0, 0] = jnp.where(col0_m, k_sc_bf16, v_sc_bf16)

        # 5. Relative bias projection -> prior-1024 ring + causal Q=8 self-attention
        rbw_128 = jnp.pad(rbw_ref[...], ((0, head_dim - d_rel), (0, 0)))
        rb_rev2 = lax.dot_general(
            r_tile_128, rbw_128, dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ) * jnp.float32(LOG2E)  # (24, 1024) f32

        rb_r = pltpu.roll(rb_rev2, sh0, axis=1)
        i_w = lax.broadcasted_iota(jnp.int32, (q_rows, w_len), 0) & 7
        for bit in (4, 2, 1):
            rb_r = jnp.where((i_w & bit) != 0, pltpu.roll(rb_r, bit, axis=1), rb_r)

        kr_bf16 = kr_ref[0].astype(jnp.bfloat16)
        vr_bf16 = vr_ref[0].astype(jnp.bfloat16)
        ks_row = ks_ref[0, 0:1, :].astype(jnp.float32) * jnp.float32(scale_log2)
        vs_row = vs_ref[0, 0:1, :].astype(jnp.float32)

        qk_r = lax.dot_general(
            q_tile, kr_bf16, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        val_r = jnp.tile(val_ref[0], (g_ratio, 1)) > jnp.bfloat16(0.5)
        lg2_r = jnp.where(val_r, qk_r * ks_row + rb_r, jnp.float32(neg_inf_log2))
        m2_r = jnp.max(lg2_r, axis=1, keepdims=True)
        m2_base = jnp.maximum(sk2, m2_r)
        p_r = jnp.where(val_r, jnp.exp2(lg2_r - m2_base), jnp.float32(0.0))
        l_base = jnp.exp2(sk2 - m2_base) + jnp.sum(p_r, axis=1, keepdims=True)
        acc_base = lax.dot_general(
            jnp.where(val_r, p_r * vs_row, jnp.float32(0.0)).astype(jnp.bfloat16),
            vr_bf16,
            dimension_numbers=(((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

        # Causal Q=8 self-attention with dequantized INT8 kn_q_bf16 / vn_q_bf16 (matches Small's exact Q=1/Q=8 parity)
        rb_s = pltpu.roll(rb_rev2[:, w_len - head_dim : w_len], 1, axis=1)
        i_s = lax.broadcasted_iota(jnp.int32, (q_rows, head_dim), 0) & 7
        k_s = lax.broadcasted_iota(jnp.int32, (q_rows, head_dim), 1)
        for bit in (4, 2, 1):
            rb_s = jnp.where((i_s & bit) != 0, pltpu.roll(rb_s, bit, axis=1), rb_s)

        kn_pad = jnp.pad(kn_q_bf16, ((0, head_dim - 8), (0, 0)))
        vn_pad = jnp.pad(vn_q_bf16, ((0, head_dim - 8), (0, 0)))
        qk_s = lax.dot_general(
            q_tile, kn_pad, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        val_s = (k_s < 8) & (k_s <= i_s)
        lg2_s = jnp.where(val_s, qk_s * jnp.float32(scale_log2) + rb_s, jnp.float32(neg_inf_log2))
        m2_s = jnp.max(lg2_s, axis=1, keepdims=True)
        m2_all = jnp.maximum(m2_base, m2_s)
        alpha = jnp.exp2(m2_base - m2_all)
        p_s = jnp.where(val_s, jnp.exp2(lg2_s - m2_all), jnp.float32(0.0))
        l_all = l_base * alpha + jnp.sum(p_s, axis=1, keepdims=True)
        pv_s = lax.dot_general(
            p_s.astype(jnp.bfloat16), vn_pad, dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        out_f32 = (acc_base * alpha + pv_s) / jnp.maximum(l_all, jnp.float32(1e-12))

        if fuse_wo:
            g_list = []
            for g in range(g_ratio):
                out_g = out_f32[g * 8 : (g + 1) * 8, :]
                gate_g = jnp.where(
                    h == 0,
                    qkvgr_ref[0, :, pl.ds(768 + g * head_dim, head_dim)],
                    qkvgr_ref[0, :, pl.ds(1152 + g * head_dim, head_dim)],
                ).astype(jnp.float32)
                g_list.append((out_g * jax.nn.sigmoid(gate_g)).astype(jnp.bfloat16))
            for c in range(HIDDEN_SIZE // 768):
                c0 = c * 768
                acc_c = lax.dot(
                    g_list[0],
                    wo_ref[pl.ds(0, head_dim), pl.ds(c0, 768)],
                    precision=lax.Precision.DEFAULT,
                    preferred_element_type=jnp.float32,
                )
                acc_c = acc_c + lax.dot(
                    g_list[1],
                    wo_ref[pl.ds(head_dim, head_dim), pl.ds(c0, 768)],
                    precision=lax.Precision.DEFAULT,
                    preferred_element_type=jnp.float32,
                )
                acc_c = acc_c + lax.dot(
                    g_list[2],
                    wo_ref[pl.ds(2 * head_dim, head_dim), pl.ds(c0, 768)],
                    precision=lax.Precision.DEFAULT,
                    preferred_element_type=jnp.float32,
                )
                if reduce_wo_in_kernel:
                    wo_vmem[:, pl.ds(c0, 768)] = acc_c
                else:
                    out0_ref[0, 0, :, pl.ds(c0, 768)] = acc_c
            if reduce_wo_in_kernel:
                @pl.when(h == jnp.int32(0))
                def _h0_write():
                    w = pltpu.make_async_copy(wo_vmem, out0_ref.at[0], dma_sem)
                    w.start()
                    w.wait()
                    pl.semaphore_signal(bsem, 1, core_index=peer_core)

                @pl.when(h == jnp.int32(1))
                def _h1_reduce():
                    pl.semaphore_wait(bsem, 1)
                    r = pltpu.make_async_copy(out0_ref.at[0], peer_vmem, dma_sem)
                    r.start()
                    r.wait()
                    wo_vmem[...] = wo_vmem[...] + peer_vmem[...]
                    w = pltpu.make_async_copy(wo_vmem, out0_ref.at[0], dma_sem)
                    w.start()
                    w.wait()
        else:
            for g in range(g_ratio):
                out_g = out_f32[g * 8 : (g + 1) * 8, :]
                gate_g = jnp.where(
                    h == 0,
                    qkvgr_ref[0, :, pl.ds(768 + g * head_dim, head_dim)],
                    qkvgr_ref[0, :, pl.ds(1152 + g * head_dim, head_dim)],
                ).astype(jnp.float32)
                gated_g = (out_g * jax.nn.sigmoid(gate_g)).astype(jnp.bfloat16)
                out0_ref[0, :, pl.ds(g * head_dim, head_dim)] = gated_g

    if reduce_wo_in_kernel:
        in_specs = [
            pl.BlockSpec((1, 8, MINI_LOCAL_QKVGRS_COLS), lambda h, *_: (0, 0, 0)),
            pl.BlockSpec((None, None, 8, head_dim), lambda h, sw, loc, il, sl, qp: (il[0], 0, 0, h)),
            pl.BlockSpec((None, None, 8, head_dim), lambda h, sw, loc, il, sl, qp: (il[0], 0, 0, h)),
            pl.BlockSpec((None, 8, head_dim), lambda h, sw, loc, il, sl, qp: (loc[0], 0, h)),
            pl.BlockSpec((None, 8, head_dim), lambda h, sw, loc, il, sl, qp: (loc[0], 0, h)),
            pl.BlockSpec((None, None, 8, head_dim), lambda h, sw, loc, il, sl, qp: (loc[0], h, 0, 0)),
            pl.BlockSpec((None, None, 8, head_dim), lambda h, sw, loc, il, sl, qp: (loc[0], h, 0, 0)),
            pl.BlockSpec((None, d_rel, w_len), lambda h, sw, loc, il, sl, qp: (loc[0], 0, 0)),
            pl.BlockSpec((None, None, 1, w_len, head_dim), lambda h, sw, loc, il, sl, qp: (sw[0], sl[0], h, 0, 0)),
            pl.BlockSpec((None, None, 1, w_len, head_dim), lambda h, sw, loc, il, sl, qp: (sw[0], sl[0], h, 0, 0)),
            pl.BlockSpec((None, None, 1, 8, w_len), lambda h, sw, loc, il, sl, qp: (sw[0], 0, h, 0, 0)),
            pl.BlockSpec((None, None, 1, 8, w_len), lambda h, sw, loc, il, sl, qp: (sw[0], 0, h, 0, 0)),
            pl.BlockSpec((1, 8, w_len), lambda h, *_: (0, 0, 0)),
            pl.BlockSpec((None, g_ratio * head_dim, HIDDEN_SIZE), lambda h, sw, loc, il, sl, qp: (loc[0], h, 0)),
        ]
        call_args = [
            swa_arr, loc_arr, il_arr, slot_ids_i32, qp0_i32,
            qkvgrs_in, past_k_all, past_v_all, k_conv_all, v_conv_all,
            q_clip_all, rel_clip_all, rel_bias_rev_t_all,
            swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro, valid_in,
            wo_all.astype(jnp.bfloat16),
        ]
        out0_shape = jax.ShapeDtypeStruct((1, 8, HIDDEN_SIZE), jnp.float32)
        out_specs = [
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec((1, 1, 8, head_dim), lambda h, *_: (0, h, 0, 0)),
            pl.BlockSpec((1, 1, 8, head_dim), lambda h, *_: (0, h, 0, 0)),
            pl.BlockSpec((1, 1, 8, head_dim), lambda h, *_: (0, h, 0, 0)),
        ]
        scratch_shapes = [
            pltpu.VMEM((8, HIDDEN_SIZE), jnp.float32),
            pltpu.VMEM((8, HIDDEN_SIZE), jnp.float32),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.REGULAR,
        ]
        grid_shape = (h_kv,)
        grid_sem = ("parallel",)
        wo_flops = bsz * h_kv * 2 * 8 * (g_ratio * head_dim) * HIDDEN_SIZE
        wo_bytes = h_kv * (g_ratio * head_dim) * HIDDEN_SIZE * 2
    else:
        in_specs = [
            pl.BlockSpec((1, 8, MINI_LOCAL_QKVGRS_COLS), lambda b, h, *_: (b, 0, 0)),
            pl.BlockSpec((None, None, 8, head_dim), lambda b, h, sw, loc, il, sl, qp: (il[0], b, 0, h)),
            pl.BlockSpec((None, None, 8, head_dim), lambda b, h, sw, loc, il, sl, qp: (il[0], b, 0, h)),
            pl.BlockSpec((None, 8, head_dim), lambda b, h, sw, loc, il, sl, qp: (loc[0], 0, h)),
            pl.BlockSpec((None, 8, head_dim), lambda b, h, sw, loc, il, sl, qp: (loc[0], 0, h)),
            pl.BlockSpec((None, None, 8, head_dim), lambda b, h, sw, loc, il, sl, qp: (loc[0], h, 0, 0)),
            pl.BlockSpec((None, None, 8, head_dim), lambda b, h, sw, loc, il, sl, qp: (loc[0], h, 0, 0)),
            pl.BlockSpec((None, d_rel, w_len), lambda b, h, sw, loc, il, sl, qp: (loc[0], 0, 0)),
            pl.BlockSpec((None, None, 1, w_len, head_dim), lambda b, h, sw, loc, il, sl, qp: (sw[0], sl[b], h, 0, 0)),
            pl.BlockSpec((None, None, 1, w_len, head_dim), lambda b, h, sw, loc, il, sl, qp: (sw[0], sl[b], h, 0, 0)),
            pl.BlockSpec((None, None, 1, 8, w_len), lambda b, h, sw, loc, il, sl, qp: (sw[0], b, h, 0, 0)),
            pl.BlockSpec((None, None, 1, 8, w_len), lambda b, h, sw, loc, il, sl, qp: (sw[0], b, h, 0, 0)),
            pl.BlockSpec((1, 8, w_len), lambda b, h, *_: (b, 0, 0)),
        ]
        call_args = [
            swa_arr, loc_arr, il_arr, slot_ids_i32, qp0_i32,
            qkvgrs_in, past_k_all, past_v_all, k_conv_all, v_conv_all,
            q_clip_all, rel_clip_all, rel_bias_rev_t_all,
            swa_kr_ro, swa_vr_ro, swa_ks_ro, swa_vs_ro, valid_in,
        ]
        if fuse_wo:
            in_specs.append(
                pl.BlockSpec((None, g_ratio * head_dim, HIDDEN_SIZE), lambda b, h, sw, loc, il, sl, qp: (loc[0], h, 0))
            )
            call_args.append(wo_all.astype(jnp.bfloat16))
            out0_shape = jax.ShapeDtypeStruct((bsz, h_kv, 8, HIDDEN_SIZE), jnp.float32)
            out0_spec = pl.BlockSpec((1, 1, 8, HIDDEN_SIZE), lambda b, h, *_: (b, h, 0, 0))
            wo_flops = bsz * h_kv * 2 * 8 * (g_ratio * head_dim) * HIDDEN_SIZE
            wo_bytes = h_kv * (g_ratio * head_dim) * HIDDEN_SIZE * 2
        else:
            out0_shape = jax.ShapeDtypeStruct((bsz, 8, LOCAL_Q_DIM), jnp.bfloat16)
            out0_spec = pl.BlockSpec((1, 8, g_ratio * head_dim), lambda b, h, *_: (b, 0, h))
            wo_flops = 0
            wo_bytes = 0
        out_specs = [
            out0_spec,
            pl.BlockSpec((1, 1, 8, head_dim), lambda b, h, *_: (b, h, 0, 0)),
            pl.BlockSpec((1, 1, 8, head_dim), lambda b, h, *_: (b, h, 0, 0)),
            pl.BlockSpec((1, 1, 8, head_dim), lambda b, h, *_: (b, h, 0, 0)),
        ]
        scratch_shapes = []
        grid_shape = (bsz, h_kv)
        grid_sem = ("parallel", "parallel")

    out0_raw, kq_8, vq_8, kvsc_8 = pl.pallas_call(
        _kfn,
        name="mini_swa_wo_q8" if fuse_wo else "mini_swa_q8",
        out_shape=[
            out0_shape,
            jax.ShapeDtypeStruct((bsz, h_kv, 8, head_dim), jnp.int8),
            jax.ShapeDtypeStruct((bsz, h_kv, 8, head_dim), jnp.int8),
            jax.ShapeDtypeStruct((bsz, h_kv, 8, head_dim), jnp.bfloat16),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=grid_shape,
            in_specs=in_specs,
            out_specs=out_specs,
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=_mosaic_cparams(grid_sem, vmem_limit_bytes=32 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=int(bsz * h_kv * q_rows * w_len * (4 * head_dim + 2 * d_rel) + wo_flops),
            transcendentals=int(bsz * h_kv * q_rows * w_len),
            bytes_accessed=int(bsz * h_kv * (2 * w_len * head_dim + 2 * w_len * 2) + d_rel * w_len * 2 + wo_bytes),
        ),
    )(*call_args)
    out0_8 = out0_raw if (reduce_wo_in_kernel or not fuse_wo) else (out0_raw[:, 0] + out0_raw[:, 1])
    if return_raw_kvsc:
        return (out0_8[:, :q_len, :] if pad_q > 0 else out0_8), kq_8, vq_8, kvsc_8
    ks_8 = kvsc_8[:, :, :, 0]
    vs_8 = kvsc_8[:, :, :, 1]
    if pad_q > 0:
        return (
            out0_8[:, :q_len, :],
            kq_8[:, :, :q_len, :],
            vq_8[:, :, :q_len, :],
            ks_8[:, :, :q_len],
            vs_8[:, :, :q_len],
        )
    return out0_8, kq_8, vq_8, ks_8, vs_8


__all__ = [
    "MINI_CTRL_RANK_PAD",
    "MINI_GLOBAL_KV_DYN_COLS",
    "MINI_GLOBAL_QRGS_COLS",
    "MINI_LOCAL_QKVGRS_COLS",
    "bf16_dense_nk_pallas",
    "bf16_dense_pallas_v3",
    "choose_fused_tile_rows",
    "dspark_swiglu_pallas",
    "mini_ctrl_mlp_norm_pallas",
    "mini_ctrl_qkv_norm_pallas",
    "mini_dspark_markov_greedy_pallas",
    "mini_dspark_markov_logits_pallas",
    "mini_global_qkv_dense_pallas",
    "mini_ep4_fused_batched_moe_pallas",
    "mini_ep4_fused_small_moe_pallas",
    "mini_router_jax",
    "mini_router_pallas",
    "mini_swa_fused_m1_pallas",
    "mini_swa_fused_q8_pallas",
    "pack_dual_tc_ep4_tiles",
    "quantize_dequantize_mxfp8_bf16",
    "quantize_dequantize_nvfp4_bf16",
]
