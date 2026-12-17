"""VMEM prologue & boundary fusions for Mini's decode visits (one 8-row tile)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.models.inkling2_mini.kernels_fast import _mosaic_cparams, _vmem_ctrl_run_stream
from torad_tpu.models.inkling2_mini.spec import (
    D_REL,
    HEAD_DIM,
    HIDDEN_SIZE as D,
    KV_HEADS_PER_CHIP,
    Q_HEADS_PER_CHIP,
    QK_L2_CLIP_THRESHOLD,
    REL_L2_CLIP_THRESHOLD,
    RMS_NORM_EPS,
    MiniControllerWeights,
)


def _score(x, query):
    return jnp.sum(x * query, axis=-1, keepdims=True) * jnp.float32(D**-0.5)


def _rms_f32(x_f32):
    var = jnp.sum(x_f32 * x_f32, axis=-1, keepdims=True) * jnp.float32(1.0 / D)
    return x_f32 * (jnp.float32(1.0) / jnp.sqrt(var + jnp.float32(RMS_NORM_EPS)))


def _vmem_post_conv_2d(x_ref, past_ref, w_ref, res_ref, *, add_residual: bool):
    """Exact 4-tap causal ShortConv + optional residual on `(8, D)` VMEM tile.

    Accepts FP32 `x_ref` straight from `lax.psum` (or BF16), rounding once to BF16
    so the TPU all-reduce stays FP32 with zero external `reduce_precision` fusion.
    """
    x_bf16 = x_ref[...].astype(jnp.bfloat16)
    xf = x_bf16.astype(jnp.float32)
    pf = past_ref[...].astype(jnp.float32)
    row_iota = lax.broadcasted_iota(jnp.int32, (8, D), 0)
    w0 = jnp.broadcast_to(w_ref[0:1, :].astype(jnp.float32), (8, D))
    w1 = jnp.broadcast_to(w_ref[1:2, :].astype(jnp.float32), (8, D))
    w2 = jnp.broadcast_to(w_ref[2:3, :].astype(jnp.float32), (8, D))
    w3 = jnp.broadcast_to(w_ref[3:4, :].astype(jnp.float32), (8, D))
    inv_s5 = jnp.float32(1.0 / math.sqrt(5.0))

    lag3 = jnp.where(row_iota < 3, pf, pltpu.roll(xf, 3, axis=0))
    acc = lag3 * w0
    lag2 = jnp.where(row_iota < 2, pltpu.roll(pf, 7, axis=0), pltpu.roll(xf, 2, axis=0))
    acc = acc + lag2 * w1
    lag1 = jnp.where(row_iota == 0, pltpu.roll(pf, 6, axis=0), pltpu.roll(xf, 1, axis=0))
    acc = acc + lag1 * w2
    acc = acc + xf * w3
    conv_bf16 = ((xf + acc) * inv_s5).astype(jnp.bfloat16)
    if add_residual:
        res_out = (res_ref[...].astype(jnp.float32) + conv_bf16.astype(jnp.float32)).astype(jnp.bfloat16)
    else:
        res_out = conv_bf16
    return res_out, x_bf16


def _mix_from_cur(blocks_ref, cur_bf16, query, count, *, compact: bool = False, override_idx: int = -1, override_val=None):
    cur = _rms_f32(cur_bf16.astype(jnp.float32))

    def block(i):
        if i == override_idx and override_val is not None:
            return override_val.astype(jnp.float32)
        if compact:
            row = blocks_ref[...].astype(jnp.float32)[i : i + 1]
            return jnp.where(lax.broadcasted_iota(jnp.int32, (8, D), 0) == 0, row, 0.0)
        return blocks_ref[i].astype(jnp.float32)

    if count == 0:
        return cur
    scores = [_score(block(i), query) for i in range(count)] + [_score(cur, query)]
    peak = scores[0]
    for score in scores[1:]:
        peak = jnp.maximum(peak, score)
    exps = [jnp.exp(score - peak) for score in scores]
    total = sum(exps[1:], exps[0])
    mixed = (exps[-1] / total) * cur
    for i in range(count):
        mixed = mixed + (exps[i] / total) * block(i)
    return mixed


def _mix(blocks_ref, cur_ref, query, count, compact):
    # Like Small's attn_res_mix_norm_v3, keep one logit column per state
    # instead of making a [T,5] tile. Mini's controller needs *FP32* cur
    # normalization and mix, not the BF16 boundary of an ordinary norm.
    return _mix_from_cur(blocks_ref, cur_ref[...], query, count, compact=compact)


def _pad8_2d(arr: jax.Array) -> tuple[jax.Array, int]:
    rows = int(arr.shape[0])
    if rows < 8:
        return jnp.pad(arr, ((0, 8 - rows), (0, 0))), rows
    return arr, rows


def post_conv_res_2d_pallas(
    res: jax.Array,         # (Q, D) bf16
    x_in: jax.Array,        # (Q, D) f32 (from lax.psum) or bf16
    past_all_8: jax.Array,  # (L_all, 8, D) bf16
    sconv_w_8: jax.Array,   # (L_w, 8, D) f32
    *,
    visit: int,
    phys_layer: int,
    add_residual: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Native 2D `(Q, D)` ShortConv + residual for `B=1` (`2 <= Q <= 8`) with zero `(1,8,D)` copies."""
    x_p, rows = _pad8_2d(x_in)
    res_p, _ = _pad8_2d(res.astype(jnp.bfloat16))
    meta = jnp.asarray([visit, phys_layer], dtype=jnp.int32)

    def kernel(meta_s, res_ref, x_ref, past_ref, w_ref, res_out_ref, raw_out_ref):
        res_out, x_bf16 = _vmem_post_conv_2d(x_ref, past_ref, w_ref, res_ref, add_residual=add_residual)
        res_out_ref[...] = res_out
        raw_out_ref[...] = x_bf16

    res_out, raw_out = pl.pallas_call(
        kernel,
        name="mini_post_conv_2d",
        out_shape=[
            jax.ShapeDtypeStruct((8, D), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, D), jnp.bfloat16),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((8, D), lambda i, m: (0, 0)),
                pl.BlockSpec((8, D), lambda i, m: (0, 0)),
                pl.BlockSpec((None, 8, D), lambda i, m: (m[0], 0, 0)),
                pl.BlockSpec((None, 8, D), lambda i, m: (m[1], 0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((8, D), lambda i, m: (0, 0)),
                pl.BlockSpec((8, D), lambda i, m: (0, 0)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=pl.CostEstimate(
            flops=8 * D * 10, transcendentals=0, bytes_accessed=8 * D * (4 + 2 + 2 + 4 + 4),
        ),
    )(meta, res_p, x_p, past_all_8, sconv_w_8)
    if rows < 8:
        return res_out[:rows], raw_out[:rows]
    return res_out, raw_out


def post_conv_norm_q8_pallas(
    res: jax.Array,         # (Q, D) bf16 (pre-attn cur_x or res_carry)
    x_in: jax.Array,        # (Q, D) f32 (from lax.psum) or bf16
    past_all_8: jax.Array,  # (L_all, 8, D) bf16
    sconv_w_8: jax.Array,   # (L_w, 8, D) f32
    blocks: jax.Array,      # (4, Q, D) bf16
    queries: jax.Array,     # (D,), (3, D), or stacked (L, 1, D) / (L, 3, 1, D) f32 when q_idx is set
    norm_w: jax.Array,      # (D,), (3, D), or stacked (L, 1, D) / (L, 3, 1, D) f32/bf16 when q_idx is set
    *,
    visit: int,
    phys_layer: int,
    count: int,
    add_residual: bool = True,
    is_block_start: bool = False,
    block_slot: int = 0,
    q_idx: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Fused `psum->bf16` + 4-tap ShortConv + Residual + Block AttnRes + RMSNorm (`B=1, 2<=Q<=8`).

    Eliminates 1 Pallas launch, 1 FP32->BF16 `reduce_precision` fusion, and 2-3 `(1,8,D)` HBM layout
    copies per boundary. When `is_block_start=True`, also computes `blk_val = round_bf16(rms(res))`
    in VMEM and uses it as block `block_slot` inside AttnRes. When `q_idx` is supplied, indexes
    stacked `(L, 1, D)` / `(L, 3, 1, D)` tables directly via BlockSpec with zero external slice/copy.
    """
    x_p, rows = _pad8_2d(x_in)
    res_p, _ = _pad8_2d(res.astype(jnp.bfloat16))
    blocks_p = jnp.pad(blocks, ((0, 0), (0, 8 - rows), (0, 0))) if rows < 8 else blocks
    if q_idx is not None:
        shared = queries.ndim == 3
        streams = 1 if shared else int(queries.shape[1])
        q_arg = queries
        nw_arg = norm_w
        q_spec = (
            pl.BlockSpec((None, 1, D), lambda i, m: (m[2], 0, 0))
            if shared
            else pl.BlockSpec((None, streams, 1, D), lambda i, m: (m[2], 0, 0, 0))
        )
        nw_spec = q_spec
        meta = jnp.asarray([visit, phys_layer, q_idx], dtype=jnp.int32)
    else:
        shared = queries.ndim == 1
        streams = 1 if shared else int(queries.shape[0])
        q_arg = queries.astype(jnp.float32).reshape(1, D) if shared else queries.astype(jnp.float32).reshape(streams, 1, D)
        nw_arg = (
            norm_w.astype(jnp.bfloat16).astype(jnp.float32).reshape(1, D)
            if shared
            else norm_w.astype(jnp.bfloat16).astype(jnp.float32).reshape(streams, 1, D)
        )
        q_spec = pl.BlockSpec((1, D), lambda i, m: (0, 0)) if shared else pl.BlockSpec((streams, 1, D), lambda i, m: (0, 0, 0))
        nw_spec = q_spec
        meta = jnp.asarray([visit, phys_layer], dtype=jnp.int32)

    def kernel(meta_s, res_ref, x_ref, past_ref, w_ref, blocks_ref, q_ref, nw_ref, *outs):
        if is_block_start:
            res_out_ref, raw_out_ref, norm_out_ref, blk_out_ref = outs
            blk_val = _rms_f32(res_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
            blk_out_ref[...] = blk_val
        else:
            res_out_ref, raw_out_ref, norm_out_ref = outs
            blk_val = None

        res_out, x_bf16 = _vmem_post_conv_2d(x_ref, past_ref, w_ref, res_ref, add_residual=add_residual)
        res_out_ref[...] = res_out
        raw_out_ref[...] = x_bf16

        ov_idx = block_slot if is_block_start else -1
        if shared:
            mixed = _mix_from_cur(
                blocks_ref, res_out, q_ref[...], count,
                compact=False, override_idx=ov_idx, override_val=blk_val,
            )
            norm_out_ref[...] = (_rms_f32(mixed) * nw_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
        else:
            for s in range(streams):
                mixed = _mix_from_cur(
                    blocks_ref, res_out, q_ref[s], count,
                    compact=False, override_idx=ov_idx, override_val=blk_val,
                )
                norm_out_ref[s] = (_rms_f32(mixed) * nw_ref[s].astype(jnp.float32)).astype(jnp.bfloat16)

    out_shapes = [
        jax.ShapeDtypeStruct((8, D), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, D), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, D) if shared else (streams, 8, D), jnp.bfloat16),
    ]
    out_specs = [
        pl.BlockSpec((8, D), lambda i, m: (0, 0)),
        pl.BlockSpec((8, D), lambda i, m: (0, 0)),
        pl.BlockSpec((8, D), lambda i, m: (0, 0)) if shared else pl.BlockSpec((streams, 8, D), lambda i, m: (0, 0, 0)),
    ]
    if is_block_start:
        out_shapes.append(jax.ShapeDtypeStruct((8, D), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((8, D), lambda i, m: (0, 0)))

    outs = pl.pallas_call(
        kernel,
        name=f"mini_post_conv_norm_s{streams}{'_bs' if is_block_start else ''}",
        out_shape=out_shapes,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((8, D), lambda i, m: (0, 0)),
                pl.BlockSpec((8, D), lambda i, m: (0, 0)),
                pl.BlockSpec((None, 8, D), lambda i, m: (m[0], 0, 0)),
                pl.BlockSpec((None, 8, D), lambda i, m: (m[1], 0, 0)),
                pl.BlockSpec(),
                q_spec,
                nw_spec,
            ],
            out_specs=out_specs,
        ),
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=32 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=8 * D * (12 + streams * (4 * (count + 2))),
            transcendentals=streams * 8 * (count + 2),
            bytes_accessed=8 * D * (4 + 2 + 2 + 4 + 2 * count + 2 * (2 + streams)),
        ),
    )(meta, res_p, x_p, past_all_8, sconv_w_8, blocks_p, q_arg, nw_arg)
    if rows < 8:
        res_out = outs[0][:rows]
        raw_out = outs[1][:rows]
        norm_out = outs[2][:rows] if shared else outs[2][:, :rows]
        blk_out = outs[3][:rows] if is_block_start else None
        return res_out, norm_out, raw_out, blk_out
    return outs[0], outs[2], outs[1], (outs[3] if is_block_start else None)


def post_conv_controlled_norm_q8_pallas(
    res: jax.Array,         # (Q, D) bf16
    x_in: jax.Array,        # (Q, D) f32 (from lax.psum) or bf16
    past_all_8: jax.Array,  # (L_all, 8, D) bf16
    sconv_w_8: jax.Array,   # (L_w, 8, D) f32
    blocks: jax.Array,      # (4, Q, D) bf16
    bank: jax.Array,        # (2, Q, D) bf16
    queries: jax.Array,     # (D,), (3, D), or stacked (L, 1, D) / (L, 3, 1, D) f32 when q_idx is set
    norm_w: jax.Array,      # (D,), (3, D), or stacked (L, 1, D) / (L, 3, 1, D) f32/bf16 when q_idx is set
    controllers: MiniControllerWeights,
    *,
    visit: int,
    phys_layer: int,
    core_idx: int,
    count: int,
    add_residual: bool = True,
    mlp: bool = False,
    is_block_start: bool = False,
    block_slot: int = 0,
    q_idx: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Fused `psum->bf16` + ShortConv + Residual + Controlled AttnRes + Norm (`B=1, 2<=Q<=8`)."""
    x_p, rows = _pad8_2d(x_in)
    res_p, _ = _pad8_2d(res.astype(jnp.bfloat16))
    blocks_p = jnp.pad(blocks, ((0, 0), (0, 8 - rows), (0, 0))) if rows < 8 else blocks
    bank_p = jnp.pad(bank, ((0, 0), (0, 8 - rows), (0, 0))) if rows < 8 else bank
    first, streams = (3, 1) if mlp else (0, 3)
    tile = (8, D)
    if q_idx is not None:
        shared = queries.ndim == 3
        q_arg = queries
        nw_arg = norm_w
        meta = jnp.asarray([visit, phys_layer, core_idx, q_idx], dtype=jnp.int32)
        q_spec = (
            pl.BlockSpec((None, 1, D), lambda i, m: (m[3], 0, 0))
            if shared
            else pl.BlockSpec((None, None, 1, D), lambda i, m: (m[3], i, 0, 0))
        )
        nw_spec = q_spec
    else:
        shared = queries.ndim == 1
        q_arg = queries.astype(jnp.float32).reshape(-1, 1, D)
        nw_arg = norm_w.astype(jnp.bfloat16).astype(jnp.float32).reshape(-1, 1, D)
        meta = jnp.asarray([visit, phys_layer, core_idx], dtype=jnp.int32)
        q_spec = pl.BlockSpec((None, 1, D), lambda i, m: (0 if shared else i, 0, 0))
        nw_spec = q_spec

    if streams == 1:
        def kernel_s1(
            meta_s, res_ref, x_ref, past_ref, w_ref, blocks_ref, bank_ref,
            q_ref, mq_ref, nw_ref, down_ref, gf_ref, *rest,
        ):
            if is_block_start:
                res_out_ref, raw_out_ref, out_ref, blk_out_ref, dest, msg, z = rest
                blk_val = _rms_f32(res_ref[...].astype(jnp.float32)).astype(jnp.bfloat16)
                blk_out_ref[...] = blk_val
            else:
                res_out_ref, raw_out_ref, out_ref, dest, msg, z = rest
                blk_val = None

            res_out, x_bf16 = _vmem_post_conv_2d(x_ref, past_ref, w_ref, res_ref, add_residual=add_residual)
            res_out_ref[...] = res_out
            raw_out_ref[...] = x_bf16

            ov_idx = block_slot if is_block_start else -1
            dest[...] = _mix_from_cur(
                blocks_ref, res_out, q_ref[...], count,
                compact=False, override_idx=ov_idx, override_val=blk_val,
            )
            b0 = bank_ref[0].astype(jnp.float32)
            b1 = bank_ref[1].astype(jnp.float32)
            mq = mq_ref[...]
            p = jax.nn.sigmoid(_score(b0, mq) - _score(b1, mq))
            msg[...] = p * b0 + (jnp.float32(1.0) - p) * b1
            _vmem_ctrl_run_stream(
                dest, msg, down_ref, gf_ref, nw_ref, out_ref, z,
                bm=8, bt=8, use_hi_64=(first & 1) != 0,
            )

        out_shapes = [
            jax.ShapeDtypeStruct((8, D), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, D), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, D), jnp.bfloat16),
        ]
        out_specs = [
            pl.BlockSpec((8, D), lambda i, m: (0, 0)),
            pl.BlockSpec((8, D), lambda i, m: (0, 0)),
            pl.BlockSpec((8, D), lambda i, m: (0, 0)),
        ]
        if is_block_start:
            out_shapes.append(jax.ShapeDtypeStruct((8, D), jnp.bfloat16))
            out_specs.append(pl.BlockSpec((8, D), lambda i, m: (0, 0)))

        projection_size = 2 * D * (128 + 64)
        outs = pl.pallas_call(
            kernel_s1,
            name=f"mini_post_conv_ctrl_mlp{'_bs' if is_block_start else ''}",
            out_shape=out_shapes,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(1,),
                in_specs=[
                    pl.BlockSpec((8, D), lambda i, m: (0, 0)),
                    pl.BlockSpec((8, D), lambda i, m: (0, 0)),
                    pl.BlockSpec((None, 8, D), lambda i, m: (m[0], 0, 0)),
                    pl.BlockSpec((None, 8, D), lambda i, m: (m[1], 0, 0)),
                    pl.BlockSpec(),
                    pl.BlockSpec(),
                    q_spec,
                    pl.BlockSpec((None, None, 1, D), lambda i, m: (m[2], first, 0, 0)),
                    nw_spec,
                    pl.BlockSpec((None, None, 2 * D, 128), lambda i, m: (m[2], first // 2, 0, 0)),
                    pl.BlockSpec((None, None, 64, 2 * D), lambda i, m: (m[2], first, 0, 0)),
                ],
                out_specs=out_specs,
                scratch_shapes=[pltpu.VMEM(tile, jnp.float32) for _ in range(3)],
            ),
            compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=32 * 1024 * 1024),
            cost_estimate=pl.CostEstimate(
                flops=2 * 8 * projection_size,
                transcendentals=8 * 2 * D,
                bytes_accessed=2 * projection_size,
            ),
        )(
            meta, res_p, x_p, past_all_8, sconv_w_8, blocks_p, bank_p,
            q_arg,
            controllers.msg_queries[:, :, None, :],
            nw_arg,
            controllers.down_pairs, controllers.gain_forget,
        )
        if rows < 8:
            res_out = outs[0][:rows]
            raw_out = outs[1][:rows]
            ctrl_out = outs[2][:rows]
            blk_out = outs[3][:rows] if is_block_start else None
            return res_out, ctrl_out, raw_out, blk_out
        return outs[0], outs[2], outs[1], (outs[3] if is_block_start else None)

    # streams == 3 (controlled QKV): keep Dual-TC parallel grid=(3,); stream 0 writes res_out & raw_out.
    def kernel_s3(
        meta_s, res_ref, x_ref, past_ref, w_ref, blocks_ref, bank_ref,
        q_ref, mq_ref, nw_ref, down_ref, gf_ref,
        res_hbm, raw_hbm, out_ref,
        dest, msg, z, res_vmem, raw_vmem, sem,
    ):
        res_out, x_bf16 = _vmem_post_conv_2d(x_ref, past_ref, w_ref, res_ref, add_residual=add_residual)
        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _emit_res():
            res_vmem[...] = res_out
            raw_vmem[...] = x_bf16
            c0 = pltpu.make_async_copy(res_vmem, res_hbm, sem.at[0])
            c1 = pltpu.make_async_copy(raw_vmem, raw_hbm, sem.at[1])
            c0.start()
            c1.start()
            c0.wait()
            c1.wait()

        dest[...] = _mix_from_cur(blocks_ref, res_out, q_ref[...], count, compact=False)
        b0 = bank_ref[0].astype(jnp.float32)
        b1 = bank_ref[1].astype(jnp.float32)
        mq = mq_ref[...]
        p = jax.nn.sigmoid(_score(b0, mq) - _score(b1, mq))
        msg[...] = p * b0 + (jnp.float32(1.0) - p) * b1
        stream = first + pid
        _vmem_ctrl_run_stream(
            dest, msg, down_ref, gf_ref, nw_ref, out_ref, z,
            bm=8, bt=8, use_hi_64=(stream & 1) != 0,
        )

    projection_size = 2 * D * (128 + 64)
    res_out, raw_out, ctrl_out = pl.pallas_call(
        kernel_s3,
        name="mini_post_conv_ctrl_qkv",
        out_shape=[
            jax.ShapeDtypeStruct((8, D), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, D), jnp.bfloat16),
            jax.ShapeDtypeStruct((streams, 8, D), jnp.bfloat16),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(streams,),
            in_specs=[
                pl.BlockSpec((8, D), lambda i, m: (0, 0)),
                pl.BlockSpec((8, D), lambda i, m: (0, 0)),
                pl.BlockSpec((None, 8, D), lambda i, m: (m[0], 0, 0)),
                pl.BlockSpec((None, 8, D), lambda i, m: (m[1], 0, 0)),
                pl.BlockSpec(),
                pl.BlockSpec(),
                q_spec,
                pl.BlockSpec((None, None, 1, D), lambda i, m: (m[2], first + i, 0, 0)),
                nw_spec,
                pl.BlockSpec((None, None, 2 * D, 128), lambda i, m: (m[2], (first + i) // 2, 0, 0)),
                pl.BlockSpec((None, None, 64, 2 * D), lambda i, m: (m[2], first + i, 0, 0)),
            ],
            out_specs=[
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec((None, 8, D), lambda i, m: (i, 0, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM(tile, jnp.float32),
                pltpu.VMEM(tile, jnp.float32),
                pltpu.VMEM(tile, jnp.float32),
                pltpu.VMEM(tile, jnp.bfloat16),
                pltpu.VMEM(tile, jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=32 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=streams * 2 * 8 * projection_size,
            transcendentals=streams * 8 * 2 * D,
            bytes_accessed=streams * 2 * projection_size,
        ),
    )(
        meta, res_p, x_p, past_all_8, sconv_w_8, blocks_p, bank_p,
        q_arg,
        controllers.msg_queries[:, :, None, :],
        nw_arg,
        controllers.down_pairs, controllers.gain_forget,
    )
    if rows < 8:
        return res_out[:rows], ctrl_out[:, :rows], raw_out[:rows], None
    return res_out, ctrl_out, raw_out, None


def controlled_norm_pallas(
    blocks: jax.Array,
    cur: jax.Array,
    bank: jax.Array,
    queries: jax.Array,
    norm: jax.Array,
    controllers: MiniControllerWeights,
    *,
    core_idx: int,
    count: int,
    mlp: bool = False,
) -> jax.Array:
    """Controlled QKV or MLP inputs for unrolled B=1. No FP32 HBM intermediates.

    Local QKV shares the destination query and norm; global QKV has three.
    The MLP stream reads the same previous-pass bank but sees the post-attention
    residual and the *updated* completed-block count.
    """
    compact = blocks.ndim == 2
    rows = cur.shape[0]
    if rows < 8:
        cur = jnp.pad(cur, ((0, 8 - rows), (0, 0)))
        blocks = jnp.pad(blocks, ((0, 0), (0, 8 - rows), (0, 0)))
        bank = jnp.pad(bank, ((0, 0), (0, 8 - rows), (0, 0)))

    first, streams = (3, 1) if mlp else (0, 3)
    shared = queries.ndim == 1
    tile = (8, D)

    def kernel(core, blocks_ref, cur_ref, bank_ref, q_ref, mq_ref, nw_ref,
               down_ref, gf_ref, out_ref, dest, msg, z):
        dest[...] = _mix(blocks_ref, cur_ref, q_ref[...], count, compact)

        b0 = bank_ref[0].astype(jnp.float32)
        b1 = bank_ref[1].astype(jnp.float32)
        mq = mq_ref[...]
        p = jax.nn.sigmoid(_score(b0, mq) - _score(b1, mq))
        msg[...] = p * b0 + (jnp.float32(1) - p) * b1

        stream = first + pl.program_id(0)
        _vmem_ctrl_run_stream(
            dest, msg, down_ref, gf_ref, nw_ref, out_ref, z,
            bm=8, bt=8, use_hi_64=(stream & 1) != 0,
        )

    row = pl.BlockSpec((None, 1, D), lambda i, c: (0 if shared else i, 0, 0))
    # Retain the dominant controller MXU and weight costs for XLA scheduling.
    projection_size = 2 * D * (128 + 64)
    out = pl.pallas_call(
        kernel,
        name="mini_controlled_mlp" if mlp else "mini_controlled_qkv",
        out_shape=jax.ShapeDtypeStruct((streams, 8, D), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(streams,),
            in_specs=[
                pl.BlockSpec(), pl.BlockSpec(), pl.BlockSpec(), row,
                pl.BlockSpec((None, None, 1, D), lambda i, c: (c[0], first + i, 0, 0)),
                row,
                pl.BlockSpec((None, None, 2 * D, 128), lambda i, c: (c[0], (first + i) // 2, 0, 0)),
                pl.BlockSpec((None, None, 64, 2 * D), lambda i, c: (c[0], first + i, 0, 0)),
            ],
            out_specs=pl.BlockSpec((None, 8, D), lambda i, c: (i, 0, 0)),
            scratch_shapes=[pltpu.VMEM(tile, jnp.float32) for _ in range(3)],
        ),
        compiler_params=_mosaic_cparams(("parallel",), vmem_limit_bytes=32 * 1024 * 1024),
        cost_estimate=pl.CostEstimate(
            flops=streams * 2 * 8 * projection_size,
            transcendentals=streams * 8 * 2 * D,
            bytes_accessed=streams * 2 * projection_size,
        ),
    )(
        jnp.asarray([core_idx], jnp.int32), blocks, cur, bank,
        queries.reshape(-1, 1, D), controllers.msg_queries[:, :, None, :],
        norm.astype(jnp.float32).reshape(-1, 1, D), controllers.down_pairs, controllers.gain_forget,
    )
    if rows < 8:
        return out[0, :rows] if mlp else out[:, :rows]
    return out[0] if mlp else out


def mini_global_qkv_prep_q8_pallas(
    qrg_s: jax.Array,           # (Q, 1664) bf16
    k_wd: jax.Array,            # (Q, 384) bf16
    v_wd: jax.Array,            # (Q, 384) bf16
    past_k_all: jax.Array,      # (48, 8, 256) bf16
    past_v_all: jax.Array,      # (48, 8, 256) bf16
    k_static_all_8: jax.Array,  # (4, 8, 256) f32 (rows 0..3 current-first)
    v_static_all_8: jax.Array,  # (4, 8, 256) f32 (rows 0..3 current-first)
    q_clip_all_8: jax.Array,    # (4, 8, 128) f32 (rows 0..5 valid)
    r_clip_all_8: jax.Array,    # (4, 8, 128) f32 (rows 0..5, cols 0..15 valid)
    tau_8: jax.Array,           # (8, 128) f32 (broadcast per-token tau_global)
    *,
    visit: int,
    glob_idx: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """VMEM-fused global Q/R/K/V prep for `B=1, 2 <= Q <= 8, int8` KV.

    Collapses dynamic 4-tap ShortConv on K/V, L2-clip + tau scaling on Q/R, L2-clip on K,
    RMSNorm on V, and symmetric INT8 KV quant + cache-matching BF16 dequant into ONE Pallas call
    (eliminates ~38 XLA fusions + ~15 copies per global visit across all 8 global visits).

    Returns `(q (1,Q,6,128) bf16, r (1,Q,6,16) bf16, k_attn (1,Q,2,128) bf16, v_attn (1,Q,2,128) bf16,
              kq (Q,2,128) i8, vq (Q,2,128) i8, ksc (Q,2) bf16, vsc (Q,2) bf16)`.
    """
    rows = int(qrg_s.shape[0])
    qrg_p = jnp.pad(qrg_s.astype(jnp.bfloat16), ((0, 8 - rows), (0, 0))) if rows < 8 else qrg_s.astype(jnp.bfloat16)
    kwd_p = jnp.pad(k_wd.astype(jnp.bfloat16), ((0, 8 - rows), (0, 0))) if rows < 8 else k_wd.astype(jnp.bfloat16)
    vwd_p = jnp.pad(v_wd.astype(jnp.bfloat16), ((0, 8 - rows), (0, 0))) if rows < 8 else v_wd.astype(jnp.bfloat16)
    meta = jnp.asarray([visit, glob_idx], dtype=jnp.int32)

    def kernel(
        meta_s,
        qrg_ref, kwd_ref, vwd_ref, pk_ref, pv_ref, kst_ref, vst_ref, qc_ref, rc_ref, tau_ref,
        q_out_ref, r_out_ref, ka_out_ref, va_out_ref, kq_out_ref, vq_out_ref, kvsc_out_ref,
    ):
        row_iota = lax.broadcasted_iota(jnp.int32, (8, HEAD_DIM), 0)
        col_iota = lax.broadcasted_iota(jnp.int32, (8, HEAD_DIM), 1)
        col_lt16 = col_iota < D_REL
        z = jnp.zeros((8, HEAD_DIM), dtype=jnp.float32)
        tau_tile = tau_ref[...]
        inv3 = jnp.float32(1.0 / 3.0)
        inv_hd = jnp.float32(1.0 / HEAD_DIM)
        eps = jnp.float32(RMS_NORM_EPS)
        qk_lim = jnp.float32(QK_L2_CLIP_THRESHOLD)
        rel_lim = jnp.float32(REL_L2_CLIP_THRESHOLD)

        # 1. Q (6 heads x 128): scale -> L2 clip -> bf16 -> tau -> bf16
        qc_8 = qc_ref[...]
        for g in range(Q_HEADS_PER_CHIP):
            qg = qrg_ref[:, pl.ds(g * HEAD_DIM, HEAD_DIM)].astype(jnp.float32)
            qc_g = jnp.sum(jnp.where(row_iota == g, qc_8, z), axis=0, keepdims=True)
            qy = qg * qc_g
            qn = jnp.sqrt(jnp.sum(qy * qy, axis=-1, keepdims=True))
            qc_bf16 = (qy * jnp.minimum(jnp.float32(1.0), qk_lim / (qn + jnp.float32(1e-6)))).astype(jnp.bfloat16)
            q_out_ref[:, pl.ds(g * HEAD_DIM, HEAD_DIM)] = (qc_bf16.astype(jnp.float32) * tau_tile).astype(jnp.bfloat16)

        # 2. R (6 heads x 16 packed into cols 0..95 of (8, 128)): scale -> L2 clip -> bf16 -> tau -> bf16
        rs_raw = qrg_ref[:, pl.ds(1536, HEAD_DIM)].astype(jnp.float32)
        rc_8 = rc_ref[...]
        r_packed = z
        for g in range(Q_HEADS_PER_CHIP):
            sh = (HEAD_DIM - g * D_REL) % HEAD_DIM
            rg_src = rs_raw if sh == 0 else pltpu.roll(rs_raw, sh, axis=1)
            rg_raw = jnp.where(col_lt16, rg_src, z)
            rc_g = jnp.sum(jnp.where(row_iota == g, rc_8, z), axis=0, keepdims=True)
            ry = rg_raw * rc_g
            rn = jnp.sqrt(jnp.sum(ry * ry, axis=-1, keepdims=True))
            rc_bf16 = (ry * jnp.minimum(jnp.float32(1.0), rel_lim / (rn + jnp.float32(1e-6)))).astype(jnp.bfloat16)
            rt_f32 = (rc_bf16.astype(jnp.float32) * tau_tile).astype(jnp.bfloat16).astype(jnp.float32)
            rt_sh = rt_f32 if g == 0 else pltpu.roll(rt_f32, g * D_REL, axis=1)
            in_slot = (col_iota >= g * D_REL) & (col_iota < (g + 1) * D_REL)
            r_packed = jnp.where(in_slot, rt_sh, r_packed)
        r_out_ref[...] = r_packed.astype(jnp.bfloat16)

        # 3. K & V (2 KV heads x 128): 4-tap dynamic ShortConv -> clip/RMS -> INT8 quant + BF16 dequant
        k_dyn_chunk = kwd_ref[:, pl.ds(256, HEAD_DIM)].astype(jnp.float32)
        v_dyn_chunk = vwd_ref[:, pl.ds(256, HEAD_DIM)].astype(jnp.float32)
        k_sc_f32 = []
        v_sc_f32 = []
        for h in range(KV_HEADS_PER_CHIP):
            c0 = h * HEAD_DIM
            # --- K ---
            xf = kwd_ref[:, pl.ds(c0, HEAD_DIM)].astype(jnp.float32)
            pf = pk_ref[:, pl.ds(c0, HEAD_DIM)].astype(jnp.float32)
            kst_h = kst_ref[:, pl.ds(c0, HEAD_DIM)]
            lag1 = jnp.where(row_iota == 0, pltpu.roll(pf, 6, axis=0), pltpu.roll(xf, 1, axis=0))
            lag2 = jnp.where(row_iota < 2, pltpu.roll(pf, 7, axis=0), pltpu.roll(xf, 2, axis=0))
            lag3 = jnp.where(row_iota < 3, pf, pltpu.roll(xf, 3, axis=0))
            lags = (xf, lag1, lag2, lag3)
            k_acc = xf
            for tap_i in range(4):
                sw_i = jnp.sum(jnp.where(row_iota == tap_i, kst_h, z), axis=0, keepdims=True)
                dw_i = jnp.sum(jnp.where(col_iota == (h * 4 + tap_i), k_dyn_chunk, z), axis=-1, keepdims=True)
                k_acc = k_acc + lags[tap_i] * (sw_i + dw_i)
            k_c = (k_acc * inv3).astype(jnp.bfloat16).astype(jnp.float32)
            k_n = jnp.sqrt(jnp.sum(k_c * k_c, axis=-1, keepdims=True))
            k_clip = (k_c * jnp.minimum(jnp.float32(1.0), qk_lim / (k_n + jnp.float32(1e-6)))).astype(jnp.bfloat16)
            k_h = k_clip.astype(jnp.float32)
            k_sc = jnp.maximum(jnp.max(jnp.abs(k_h), axis=-1, keepdims=True) / jnp.float32(127.0), jnp.float32(1e-12)).astype(jnp.bfloat16)
            k_q = jnp.clip(jnp.rint(k_h / k_sc.astype(jnp.float32)), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
            kq_out_ref[:, pl.ds(c0, HEAD_DIM)] = k_q
            ka_out_ref[:, pl.ds(c0, HEAD_DIM)] = (k_q.astype(jnp.bfloat16) * k_sc).astype(jnp.bfloat16)
            k_sc_f32.append(k_sc.astype(jnp.float32))

            # --- V ---
            vxf = vwd_ref[:, pl.ds(c0, HEAD_DIM)].astype(jnp.float32)
            vpf = pv_ref[:, pl.ds(c0, HEAD_DIM)].astype(jnp.float32)
            vst_h = vst_ref[:, pl.ds(c0, HEAD_DIM)]
            vlag1 = jnp.where(row_iota == 0, pltpu.roll(vpf, 6, axis=0), pltpu.roll(vxf, 1, axis=0))
            vlag2 = jnp.where(row_iota < 2, pltpu.roll(vpf, 7, axis=0), pltpu.roll(vxf, 2, axis=0))
            vlag3 = jnp.where(row_iota < 3, vpf, pltpu.roll(vxf, 3, axis=0))
            vlags = (vxf, vlag1, vlag2, vlag3)
            v_acc = vxf
            for tap_i in range(4):
                sw_i = jnp.sum(jnp.where(row_iota == tap_i, vst_h, z), axis=0, keepdims=True)
                dw_i = jnp.sum(jnp.where(col_iota == (h * 4 + tap_i), v_dyn_chunk, z), axis=-1, keepdims=True)
                v_acc = v_acc + vlags[tap_i] * (sw_i + dw_i)
            v_c = (v_acc * inv3).astype(jnp.bfloat16).astype(jnp.float32)
            v_var = jnp.sum(v_c * v_c, axis=-1, keepdims=True) * inv_hd + eps
            v_n = (v_c * (jnp.float32(1.0) / jnp.sqrt(v_var))).astype(jnp.bfloat16)
            v_h = v_n.astype(jnp.float32)
            v_sc = jnp.maximum(jnp.max(jnp.abs(v_h), axis=-1, keepdims=True) / jnp.float32(127.0), jnp.float32(1e-12)).astype(jnp.bfloat16)
            v_q = jnp.clip(jnp.rint(v_h / v_sc.astype(jnp.float32)), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
            vq_out_ref[:, pl.ds(c0, HEAD_DIM)] = v_q
            va_out_ref[:, pl.ds(c0, HEAD_DIM)] = (v_q.astype(jnp.bfloat16) * v_sc).astype(jnp.bfloat16)
            v_sc_f32.append(v_sc.astype(jnp.float32))

        kvsc_tile = jnp.where(col_iota == 0, k_sc_f32[0], z)
        kvsc_tile = jnp.where(col_iota == 1, k_sc_f32[1], kvsc_tile)
        kvsc_tile = jnp.where(col_iota == 2, v_sc_f32[0], kvsc_tile)
        kvsc_tile = jnp.where(col_iota == 3, v_sc_f32[1], kvsc_tile)
        kvsc_out_ref[...] = kvsc_tile.astype(jnp.bfloat16)

    q_8, r_8, ka_8, va_8, kq_8, vq_8, kvsc_8 = pl.pallas_call(
        kernel,
        name="mini_global_qkv_prep_q8",
        out_shape=[
            jax.ShapeDtypeStruct((8, Q_HEADS_PER_CHIP * HEAD_DIM), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, HEAD_DIM), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, KV_HEADS_PER_CHIP * HEAD_DIM), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, KV_HEADS_PER_CHIP * HEAD_DIM), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, KV_HEADS_PER_CHIP * HEAD_DIM), jnp.int8),
            jax.ShapeDtypeStruct((8, KV_HEADS_PER_CHIP * HEAD_DIM), jnp.int8),
            jax.ShapeDtypeStruct((8, HEAD_DIM), jnp.bfloat16),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((8, 1664), lambda i, m: (0, 0)),
                pl.BlockSpec((8, 384), lambda i, m: (0, 0)),
                pl.BlockSpec((8, 384), lambda i, m: (0, 0)),
                pl.BlockSpec((None, 8, 256), lambda i, m: (m[0], 0, 0)),
                pl.BlockSpec((None, 8, 256), lambda i, m: (m[0], 0, 0)),
                pl.BlockSpec((None, 8, 256), lambda i, m: (m[1], 0, 0)),
                pl.BlockSpec((None, 8, 256), lambda i, m: (m[1], 0, 0)),
                pl.BlockSpec((None, 8, 128), lambda i, m: (m[1], 0, 0)),
                pl.BlockSpec((None, 8, 128), lambda i, m: (m[1], 0, 0)),
                pl.BlockSpec((8, 128), lambda i, m: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((8, Q_HEADS_PER_CHIP * HEAD_DIM), lambda i, m: (0, 0)),
                pl.BlockSpec((8, HEAD_DIM), lambda i, m: (0, 0)),
                pl.BlockSpec((8, KV_HEADS_PER_CHIP * HEAD_DIM), lambda i, m: (0, 0)),
                pl.BlockSpec((8, KV_HEADS_PER_CHIP * HEAD_DIM), lambda i, m: (0, 0)),
                pl.BlockSpec((8, KV_HEADS_PER_CHIP * HEAD_DIM), lambda i, m: (0, 0)),
                pl.BlockSpec((8, KV_HEADS_PER_CHIP * HEAD_DIM), lambda i, m: (0, 0)),
                pl.BlockSpec((8, HEAD_DIM), lambda i, m: (0, 0)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=pl.CostEstimate(
            flops=8 * (6 * 128 * 6 + 6 * 16 * 6 + 2 * 256 * 16),
            transcendentals=8 * 16,
            bytes_accessed=8 * (1664 + 768 + 1536 + 768 + 128 + 512) * 2,
        ),
    )(meta, qrg_p, kwd_p, vwd_p, past_k_all, past_v_all, k_static_all_8, v_static_all_8, q_clip_all_8, r_clip_all_8, tau_8)
    if rows < 8:
        q_8, r_8, ka_8, va_8 = q_8[:rows], r_8[:rows], ka_8[:rows], va_8[:rows]
        kq_8, vq_8, kvsc_8 = kq_8[:rows], vq_8[:rows], kvsc_8[:rows]
    return (
        q_8.reshape(1, rows, Q_HEADS_PER_CHIP, HEAD_DIM),
        r_8[:, : Q_HEADS_PER_CHIP * D_REL].reshape(1, rows, Q_HEADS_PER_CHIP, D_REL),
        ka_8.reshape(1, rows, KV_HEADS_PER_CHIP, HEAD_DIM),
        va_8.reshape(1, rows, KV_HEADS_PER_CHIP, HEAD_DIM),
        kq_8.reshape(rows, KV_HEADS_PER_CHIP, HEAD_DIM),
        vq_8.reshape(rows, KV_HEADS_PER_CHIP, HEAD_DIM),
        kvsc_8[:, 0:2],
        kvsc_8[:, 2:4],
    )


def accepted_conv_pallas(
    past: jax.Array,
    new: tuple[jax.Array, ...],
    n_accepts: jax.Array,
) -> jax.Array:
    """Pick the 3 accepted taps and zero pad for Small's 4-row slot DMA.

    Accepts either 2D `(Q, C)` raw per-visit buffers (with 3D `past (visits, 8, C)`) — avoiding
    all `(1, Q, C)` layout copies — or legacy 3D `(1, Q, C)` buffers (with 4D `past`).
    """
    visits = len(new)
    is_2d = new[0].ndim == 2
    if is_2d:
        q, width = int(new[0].shape[0]), int(new[0].shape[1])
    else:
        _, q, width = int(new[0].shape[0]), int(new[0].shape[1]), int(new[0].shape[2])
    bc = 128

    def kernel(n_ref, past_ref, *refs):
        out = refs[-1]
        n = n_ref[0]
        rows = lax.broadcasted_iota(jnp.int32, (8, bc), 0)
        for i, raw in enumerate(refs[:-1]):
            # Output row r takes history[n+r]: old[n+r] or new[n+r-3].
            # Rotate on the 8 sublanes, then select (no arithmetic on taps).
            prev = pltpu.roll(past_ref[i].astype(jnp.float32), (8 - n) & 7, axis=0)
            values = jnp.pad(raw[...].astype(jnp.float32), ((0, 8 - q), (0, 0)))
            current = pltpu.roll(values, (11 - n) & 7, axis=0)
            lag = jnp.where(rows + n < 3, prev, current)
            out[i] = jnp.where(rows < 3, lag, 0.0)[:4].astype(jnp.bfloat16)

    past_spec = (
        pl.BlockSpec((visits, 8, bc), lambda col, n: (0, 0, col))
        if past.ndim == 3
        else pl.BlockSpec((visits, None, 8, bc), lambda col, n: (0, 0, 0, col))
    )
    raw_spec = (
        pl.BlockSpec((q, bc), lambda col, n: (0, col))
        if is_2d
        else pl.BlockSpec((None, q, bc), lambda col, n: (0, 0, col))
    )
    return pl.pallas_call(
        kernel,
        name="mini_accepted_conv",
        out_shape=jax.ShapeDtypeStruct((visits, 1, 4, width), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(width // bc,),
            in_specs=[past_spec, *[raw_spec] * visits],
            out_specs=pl.BlockSpec((visits, None, 4, bc), lambda col, n: (0, 0, 0, col)),
        ),
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=pl.CostEstimate(
            bytes_accessed=visits * (8 + q + 4) * width * 2, flops=0, transcendentals=0,
        ),
    )(n_accepts, past, *new)
