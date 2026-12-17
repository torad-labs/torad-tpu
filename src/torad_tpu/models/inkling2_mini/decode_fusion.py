"""VMEM prologue & boundary fusions for Mini's decode visits (one 8-row tile)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.models.inkling2_mini.kernels_fast import (
    LOG2E,
    NEG_INF,
    _mosaic_cparams,
    _vmem_ctrl_run_stream,
)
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
    return_raw_kv: bool = False,
):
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
    if return_raw_kv:
        if rows < 8:
            q_8, r_8, ka_8, va_8 = q_8[:rows], r_8[:rows], ka_8[:rows], va_8[:rows]
        return (
            q_8.reshape(1, rows, Q_HEADS_PER_CHIP, HEAD_DIM),
            r_8[:, : Q_HEADS_PER_CHIP * D_REL].reshape(1, rows, Q_HEADS_PER_CHIP, D_REL),
            ka_8.reshape(1, rows, KV_HEADS_PER_CHIP, HEAD_DIM),
            va_8.reshape(1, rows, KV_HEADS_PER_CHIP, HEAD_DIM),
            kq_8,
            vq_8,
            kvsc_8,
        )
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


def _interleave3_8x128_to_24x128(a0, a1, a2, row_iota, dtype):
    """Interleave 3 `(8, 128)` group-head tiles into `(24, 128)` in `(Q, g)` order in VMEM."""
    arrs = (a0, a1, a2)
    blocks = []
    for b in range(3):
        blk = jnp.zeros((8, HEAD_DIM), dtype=dtype)
        for r in range(8):
            gr = b * 8 + r
            t_src, g_src = gr // 3, gr % 3
            sh = (r - t_src) & 7
            src = arrs[g_src] if sh == 0 else pltpu.roll(arrs[g_src], sh, axis=0)
            blk = jnp.where(row_iota == r, src, blk)
        blocks.append(blk)
    return jnp.concatenate(blocks, axis=0)


def mini_global_qkv_prep_cs_q8_pallas(
    qrg_s: jax.Array,           # (Q, 1664) bf16
    k_wd: jax.Array,            # (Q, 384) bf16
    v_wd: jax.Array,            # (Q, 384) bf16
    past_k_all: jax.Array,      # (48, 8, 256) bf16
    past_v_all: jax.Array,      # (48, 8, 256) bf16
    k_static_all_8: jax.Array,  # (4, 8, 256) f32
    v_static_all_8: jax.Array,  # (4, 8, 256) f32
    q_clip_all_8: jax.Array,    # (4, 8, 128) f32
    r_clip_all_8: jax.Array,    # (4, 8, 128) f32
    tau_8: jax.Array,           # (8, 128) f32
    rel_bias_8_all: jax.Array,  # (4, 8, 128) bf16 (rows 0..7 of rel_proj_t padded to 128 cols)
    *,
    visit: int,
    glob_idx: int,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Dual-TC VMEM-fused global Q/R/K/V prep + causal `_current_and_sink` (`B=1, 2 <= Q <= 8`, consecutive positions).

    Outputs `((q_hb, r_hb, acc_cs, m_cs, l_cs), kq_8, vq_8, kvsc_2h)` directly in the exact `(H=2, 1, Q*3, 128)`
    layout consumed by `global_paged_attention_concurrent_v4(precomputed_hb_cs=...)` — eliminating ~12 XLA
    fusions and ~10 HBM layout copies per global visit (~96 fusions + ~80 copies across all 8 global visits).
    """
    rows = int(qrg_s.shape[0])
    qrg_p = jnp.pad(qrg_s.astype(jnp.bfloat16), ((0, 8 - rows), (0, 0))) if rows < 8 else qrg_s.astype(jnp.bfloat16)
    kwd_p = jnp.pad(k_wd.astype(jnp.bfloat16), ((0, 8 - rows), (0, 0))) if rows < 8 else k_wd.astype(jnp.bfloat16)
    vwd_p = jnp.pad(v_wd.astype(jnp.bfloat16), ((0, 8 - rows), (0, 0))) if rows < 8 else v_wd.astype(jnp.bfloat16)
    meta = jnp.asarray([visit, glob_idx], dtype=jnp.int32)
    scale_log2 = float((1.0 / math.sqrt(HEAD_DIM)) * LOG2E)
    g_ratio = Q_HEADS_PER_CHIP // KV_HEADS_PER_CHIP  # 3

    def kernel(
        meta_s,
        qrg_ref, kwd_ref, vwd_ref, pk_ref, pv_ref, kst_ref, vst_ref, qc_ref, rc_ref, tau_ref, rbw8_ref,
        qhb_out_ref, rhb_out_ref, acc_out_ref, m_out_ref, l_out_ref, kq_out_ref, vq_out_ref, kvsc_out_ref,
    ):
        h = pl.program_id(0)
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
        log2e_f32 = jnp.float32(LOG2E)
        sc_log2_f32 = jnp.float32(scale_log2)
        neg_inf_f32 = jnp.float32(NEG_INF)

        # 1. Dynamic 4-tap ShortConv + clip/RMS + INT8 quant + dequant for this KV head `h`.
        k_dyn_chunk = kwd_ref[:, pl.ds(256, HEAD_DIM)].astype(jnp.float32)
        v_dyn_chunk = vwd_ref[:, pl.ds(256, HEAD_DIM)].astype(jnp.float32)

        xf = jnp.where(h == 0, kwd_ref[:, pl.ds(0, HEAD_DIM)], kwd_ref[:, pl.ds(HEAD_DIM, HEAD_DIM)]).astype(jnp.float32)
        pf = pk_ref[...].astype(jnp.float32)
        kst_h = kst_ref[...]
        lag1 = jnp.where(row_iota == 0, pltpu.roll(pf, 6, axis=0), pltpu.roll(xf, 1, axis=0))
        lag2 = jnp.where(row_iota < 2, pltpu.roll(pf, 7, axis=0), pltpu.roll(xf, 2, axis=0))
        lag3 = jnp.where(row_iota < 3, pf, pltpu.roll(xf, 3, axis=0))
        k_acc = xf
        k_dyn_sel = jnp.where(h == 0, k_dyn_chunk, pltpu.roll(k_dyn_chunk, HEAD_DIM - 4, axis=1))
        for tap_i, lag_t in enumerate((xf, lag1, lag2, lag3)):
            sw_i = jnp.sum(jnp.where(row_iota == tap_i, kst_h, z), axis=0, keepdims=True)
            dw_i = jnp.sum(jnp.where(col_iota == tap_i, k_dyn_sel, z), axis=-1, keepdims=True)
            k_acc = k_acc + lag_t * (sw_i + dw_i)
        k_c = (k_acc * inv3).astype(jnp.bfloat16).astype(jnp.float32)
        k_n = jnp.sqrt(jnp.sum(k_c * k_c, axis=-1, keepdims=True))
        k_clip = (k_c * jnp.minimum(jnp.float32(1.0), qk_lim / (k_n + jnp.float32(1e-6)))).astype(jnp.bfloat16)
        k_h = k_clip.astype(jnp.float32)
        k_sc = jnp.maximum(jnp.max(jnp.abs(k_h), axis=-1, keepdims=True) / jnp.float32(127.0), jnp.float32(1e-12)).astype(jnp.bfloat16)
        k_q = jnp.clip(jnp.rint(k_h / k_sc.astype(jnp.float32)), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
        ka_h = (k_q.astype(jnp.bfloat16) * k_sc).astype(jnp.bfloat16)
        kq_out_ref[...] = k_q

        vxf = jnp.where(h == 0, vwd_ref[:, pl.ds(0, HEAD_DIM)], vwd_ref[:, pl.ds(HEAD_DIM, HEAD_DIM)]).astype(jnp.float32)
        vpf = pv_ref[...].astype(jnp.float32)
        vst_h = vst_ref[...]
        vlag1 = jnp.where(row_iota == 0, pltpu.roll(vpf, 6, axis=0), pltpu.roll(vxf, 1, axis=0))
        vlag2 = jnp.where(row_iota < 2, pltpu.roll(vpf, 7, axis=0), pltpu.roll(vxf, 2, axis=0))
        vlag3 = jnp.where(row_iota < 3, vpf, pltpu.roll(vxf, 3, axis=0))
        v_acc = vxf
        v_dyn_sel = jnp.where(h == 0, v_dyn_chunk, pltpu.roll(v_dyn_chunk, HEAD_DIM - 4, axis=1))
        for tap_i, vlag_t in enumerate((vxf, vlag1, vlag2, vlag3)):
            sw_i = jnp.sum(jnp.where(row_iota == tap_i, vst_h, z), axis=0, keepdims=True)
            dw_i = jnp.sum(jnp.where(col_iota == tap_i, v_dyn_sel, z), axis=-1, keepdims=True)
            v_acc = v_acc + vlag_t * (sw_i + dw_i)
        v_c = (v_acc * inv3).astype(jnp.bfloat16).astype(jnp.float32)
        v_var = jnp.sum(v_c * v_c, axis=-1, keepdims=True) * inv_hd + eps
        v_n = (v_c * (jnp.float32(1.0) / jnp.sqrt(v_var))).astype(jnp.bfloat16)
        v_h = v_n.astype(jnp.float32)
        v_sc = jnp.maximum(jnp.max(jnp.abs(v_h), axis=-1, keepdims=True) / jnp.float32(127.0), jnp.float32(1e-12)).astype(jnp.bfloat16)
        v_q = jnp.clip(jnp.rint(v_h / v_sc.astype(jnp.float32)), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
        va_h = (v_q.astype(jnp.bfloat16) * v_sc).astype(jnp.bfloat16)
        vq_out_ref[...] = v_q

        kvsc_tile = jnp.where(col_iota == 0, k_sc.astype(jnp.float32), jnp.where(col_iota == 1, v_sc.astype(jnp.float32), z))
        kvsc_out_ref[0] = kvsc_tile.astype(jnp.bfloat16)

        # 2. Q, R, Sinks + Causal `_current_and_sink` for the 3 group heads of KV head `h`.
        qc_8 = qc_ref[...]
        rc_8 = rc_ref[...]
        rs_raw = qrg_ref[:, pl.ds(1536, HEAD_DIM)].astype(jnp.float32)
        s_sel = jnp.where(h == 0, pltpu.roll(rs_raw, HEAD_DIM - 96, axis=1), pltpu.roll(rs_raw, HEAD_DIM - 99, axis=1))
        ka_pad = jnp.pad(ka_h, ((0, HEAD_DIM - 8), (0, 0)))
        va_pad = jnp.pad(va_h, ((0, HEAD_DIM - 8), (0, 0)))
        rbw_pad = jnp.pad(rbw8_ref[...], ((0, HEAD_DIM - 8), (0, 0)))
        ok_causal = (col_iota < rows) & (col_iota <= row_iota)

        q_tiles = []
        acc_tiles = []
        m_tiles = []
        l_tiles = []
        r_packed = z

        for g in range(g_ratio):
            qg = jnp.where(
                h == 0,
                qrg_ref[:, pl.ds(g * HEAD_DIM, HEAD_DIM)],
                qrg_ref[:, pl.ds((g_ratio + g) * HEAD_DIM, HEAD_DIM)],
            ).astype(jnp.float32)
            qh_row = jnp.where(h == 0, jnp.int32(g), jnp.int32(g_ratio + g))
            qc_g = jnp.sum(jnp.where(row_iota == qh_row, qc_8, z), axis=0, keepdims=True)
            qy = qg * qc_g
            qn = jnp.sqrt(jnp.sum(qy * qy, axis=-1, keepdims=True))
            qc_bf16 = (qy * jnp.minimum(jnp.float32(1.0), qk_lim / (qn + jnp.float32(1e-6)))).astype(jnp.bfloat16)
            q_bf16 = (qc_bf16.astype(jnp.float32) * tau_tile).astype(jnp.bfloat16)
            q_tiles.append(q_bf16)

            sh0_r = (HEAD_DIM - g * D_REL) % HEAD_DIM
            sh1_r = (HEAD_DIM - (g_ratio * D_REL + g * D_REL)) % HEAD_DIM
            r_h0 = rs_raw if sh0_r == 0 else pltpu.roll(rs_raw, sh0_r, axis=1)
            r_h1 = pltpu.roll(rs_raw, sh1_r, axis=1)
            rg_raw = jnp.where(col_lt16, jnp.where(h == 0, r_h0, r_h1), z)
            rc_g = jnp.sum(jnp.where(row_iota == qh_row, rc_8, z), axis=0, keepdims=True)
            ry = rg_raw * rc_g
            rn = jnp.sqrt(jnp.sum(ry * ry, axis=-1, keepdims=True))
            rc_bf16 = (ry * jnp.minimum(jnp.float32(1.0), rel_lim / (rn + jnp.float32(1e-6)))).astype(jnp.bfloat16)
            r_bf16 = (rc_bf16.astype(jnp.float32) * tau_tile).astype(jnp.bfloat16)
            rt_f32 = r_bf16.astype(jnp.float32)
            rt_sh = rt_f32 if g == 0 else pltpu.roll(rt_f32, g * D_REL, axis=1)
            in_slot = (col_iota >= g * D_REL) & (col_iota < (g + 1) * D_REL)
            r_packed = jnp.where(in_slot, rt_sh, r_packed)

            # Causal Q<=8 self-attention + sink (exact match with paged.py:_current_and_sink)
            qk_g = lax.dot_general(
                q_bf16, ka_pad, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32,
            )
            rb_d = lax.dot_general(
                r_bf16, rbw_pad, dimension_numbers=(((1,), (1,)), ((), ())), preferred_element_type=jnp.float32,
            )
            rb_k = z
            for d_val in range(rows):
                rb_col = jnp.sum(jnp.where(col_iota == d_val, rb_d, z), axis=-1, keepdims=True)
                rb_k = jnp.where((row_iota - col_iota) == d_val, rb_col, rb_k)

            lg = jnp.where(ok_causal, qk_g * sc_log2_f32 + rb_k * log2e_f32, neg_inf_f32)
            mc = jnp.max(lg, axis=-1, keepdims=True)
            p = jnp.where(ok_causal, jnp.exp2(lg - mc), jnp.float32(0.0))
            ac = lax.dot_general(
                p.astype(jnp.bfloat16), va_pad, dimension_numbers=(((1,), (0,)), ((), ())), preferred_element_type=jnp.float32,
            )
            sink_m = jnp.sum(jnp.where(col_iota == g, s_sel, z), axis=-1, keepdims=True) * log2e_f32
            m = jnp.maximum(mc, sink_m)
            wc = jnp.exp2(mc - m)
            acc_tiles.append(ac * wc)
            m_tiles.append(jnp.broadcast_to(m, (8, HEAD_DIM)))
            l_tiles.append(jnp.broadcast_to(jnp.sum(p, axis=-1, keepdims=True) * wc + jnp.exp2(sink_m - m), (8, HEAD_DIM)))

        rhb_out_ref[0] = r_packed.astype(jnp.bfloat16)
        qhb_out_ref[0, 0] = _interleave3_8x128_to_24x128(q_tiles[0], q_tiles[1], q_tiles[2], row_iota, jnp.bfloat16)
        acc_out_ref[0, 0] = _interleave3_8x128_to_24x128(acc_tiles[0], acc_tiles[1], acc_tiles[2], row_iota, jnp.float32)
        m_out_ref[0, 0] = _interleave3_8x128_to_24x128(m_tiles[0], m_tiles[1], m_tiles[2], row_iota, jnp.float32)
        l_out_ref[0, 0] = _interleave3_8x128_to_24x128(l_tiles[0], l_tiles[1], l_tiles[2], row_iota, jnp.float32)

    q_hb, r_pack, acc_cs, m_cs, l_cs, kq_8, vq_8, kvsc_2h = pl.pallas_call(
        kernel,
        name="mini_global_qkv_prep_cs_q8",
        out_shape=[
            jax.ShapeDtypeStruct((KV_HEADS_PER_CHIP, 1, g_ratio * 8, HEAD_DIM), jnp.bfloat16),
            jax.ShapeDtypeStruct((KV_HEADS_PER_CHIP, 8, HEAD_DIM), jnp.bfloat16),
            jax.ShapeDtypeStruct((KV_HEADS_PER_CHIP, 1, g_ratio * 8, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((KV_HEADS_PER_CHIP, 1, g_ratio * 8, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((KV_HEADS_PER_CHIP, 1, g_ratio * 8, HEAD_DIM), jnp.float32),
            jax.ShapeDtypeStruct((8, KV_HEADS_PER_CHIP * HEAD_DIM), jnp.int8),
            jax.ShapeDtypeStruct((8, KV_HEADS_PER_CHIP * HEAD_DIM), jnp.int8),
            jax.ShapeDtypeStruct((KV_HEADS_PER_CHIP, 8, HEAD_DIM), jnp.bfloat16),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(KV_HEADS_PER_CHIP,),
            in_specs=[
                pl.BlockSpec((8, 1664), lambda h, m: (0, 0)),
                pl.BlockSpec((8, 384), lambda h, m: (0, 0)),
                pl.BlockSpec((8, 384), lambda h, m: (0, 0)),
                pl.BlockSpec((None, 8, HEAD_DIM), lambda h, m: (m[0], 0, h)),
                pl.BlockSpec((None, 8, HEAD_DIM), lambda h, m: (m[0], 0, h)),
                pl.BlockSpec((None, 8, HEAD_DIM), lambda h, m: (m[1], 0, h)),
                pl.BlockSpec((None, 8, HEAD_DIM), lambda h, m: (m[1], 0, h)),
                pl.BlockSpec((None, 8, HEAD_DIM), lambda h, m: (m[1], 0, 0)),
                pl.BlockSpec((None, 8, HEAD_DIM), lambda h, m: (m[1], 0, 0)),
                pl.BlockSpec((8, HEAD_DIM), lambda h, m: (0, 0)),
                pl.BlockSpec((None, 8, HEAD_DIM), lambda h, m: (m[1], 0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((1, 1, g_ratio * 8, HEAD_DIM), lambda h, m: (h, 0, 0, 0)),
                pl.BlockSpec((1, 8, HEAD_DIM), lambda h, m: (h, 0, 0)),
                pl.BlockSpec((1, 1, g_ratio * 8, HEAD_DIM), lambda h, m: (h, 0, 0, 0)),
                pl.BlockSpec((1, 1, g_ratio * 8, HEAD_DIM), lambda h, m: (h, 0, 0, 0)),
                pl.BlockSpec((1, 1, g_ratio * 8, HEAD_DIM), lambda h, m: (h, 0, 0, 0)),
                pl.BlockSpec((8, HEAD_DIM), lambda h, m: (0, h)),
                pl.BlockSpec((8, HEAD_DIM), lambda h, m: (0, h)),
                pl.BlockSpec((1, 8, HEAD_DIM), lambda h, m: (h, 0, 0)),
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=pl.CostEstimate(
            flops=8 * (6 * 128 * 6 + 6 * 16 * 6 + 2 * 256 * 16 + 6 * 8 * 256),
            transcendentals=8 * 64,
            bytes_accessed=8 * (1664 + 768 + 1536 + 768 + 128 + 512) * 2,
        ),
    )(
        meta, qrg_p, kwd_p, vwd_p, past_k_all, past_v_all,
        k_static_all_8, v_static_all_8, q_clip_all_8, r_clip_all_8, tau_8, rel_bias_8_all,
    )
    if rows < 8:
        q_hb = q_hb[:, :, : rows * g_ratio, :]
        acc_cs = acc_cs[:, :, : rows * g_ratio, :]
        m_cs = m_cs[:, :, : rows * g_ratio, :]
        l_cs = l_cs[:, :, : rows * g_ratio, :]
    r_hb = r_pack[:, :rows, : g_ratio * D_REL].reshape(KV_HEADS_PER_CHIP, 1, rows, g_ratio, D_REL)
    return (q_hb, r_hb, acc_cs, m_cs, l_cs), kq_8, vq_8, kvsc_2h


def _deinterleave3_24x128_to_8x128(
    x24: jax.Array,
    row_iota: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Invert `_interleave3_8x128_to_24x128`: extract 3 `(8, 128)` tiles `[g=0, 1, 2]` in VMEM."""
    blks = (x24[0:8, :], x24[8:16, :], x24[16:24, :])
    z = jnp.zeros((8, HEAD_DIM), dtype=x24.dtype)
    outs = []
    for g in range(3):
        acc = z
        for t in range(8):
            idx = 3 * t + g
            src = blks[idx // 8]
            sh = (t - (idx % 8)) % 8
            shifted = src if sh == 0 else pltpu.roll(src, sh, axis=0)
            acc = jnp.where(row_iota == t, shifted, acc)
        outs.append(acc)
    return outs[0], outs[1], outs[2]


def mini_global_gate_wo_pallas(
    out_hb: jax.Array,   # (2, 1, 3 * Q, 128) f32 or bf16 (raw paged attn output)
    qrg_s: jax.Array,    # (Q, 1664) bf16 (gate sits at cols [768:1536])
    wo_all: jax.Array,   # (4, 768, 2304) bf16 (local TP shard of global W_o)
    *,
    glob_idx: jax.Array | int,
) -> jax.Array:
    """Dual-TC VMEM-fused Global `_output_hb` de-interleave + `sigmoid(gate)` + `W_o` + inter-TC sum.

    Eliminates 16 HBM layout copies (`f32[2,1,1,24,128]` / `f32[1,8,2,3,128]`), 16 XLA gate/cast
    fusions, and the standalone global `W_o` dense launch across all 8 global visits (`B=1, Q<=8`).
    """
    from torad_tpu.models.inkling2_mini.kernels_fast import _is_tpu_interpret_active

    g_ratio = Q_HEADS_PER_CHIP // KV_HEADS_PER_CHIP  # 3
    q_len = int(qrg_s.shape[0])
    pad_q = 8 - q_len
    if pad_q < 0:
        raise ValueError(f"mini_global_gate_wo_pallas expects Q <= 8, got {q_len}")

    out_in = (
        jnp.pad(out_hb, ((0, 0), (0, 0), (0, pad_q * g_ratio), (0, 0)))
        if pad_q > 0
        else out_hb
    )
    qrg_in = jnp.pad(qrg_s.astype(jnp.bfloat16), ((0, pad_q), (0, 0))) if pad_q > 0 else qrg_s.astype(jnp.bfloat16)
    g_arr = jnp.asarray([glob_idx], dtype=jnp.int32)
    peer_core = 0 if _is_tpu_interpret_active() else 1

    def _kfn(g_s, out_hb_ref, qrg_ref, wo_ref, out_hbm, wo_vmem, peer_vmem, dma_sem, bsem):
        h = pl.program_id(0)
        row_iota = lax.broadcasted_iota(jnp.int32, (8, HEAD_DIM), 0)
        # Match `_output_hb` exact arithmetic: BF16 round BEFORE FP32 sigmoid(gate) multiply.
        out_24_bf16 = out_hb_ref[0, 0].astype(jnp.bfloat16)
        o0, o1, o2 = _deinterleave3_24x128_to_8x128(out_24_bf16, row_iota)
        g_list = []
        for g, og in enumerate((o0, o1, o2)):
            gate_g = jnp.where(
                h == 0,
                qrg_ref[:, pl.ds(768 + g * HEAD_DIM, HEAD_DIM)],
                qrg_ref[:, pl.ds(1152 + g * HEAD_DIM, HEAD_DIM)],
            ).astype(jnp.float32)
            g_list.append((og.astype(jnp.float32) * jax.nn.sigmoid(gate_g)).astype(jnp.bfloat16))

        for c in range(D // 768):
            c0 = c * 768
            acc_c = lax.dot(
                g_list[0], wo_ref[pl.ds(0, HEAD_DIM), pl.ds(c0, 768)],
                precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32,
            )
            acc_c = acc_c + lax.dot(
                g_list[1], wo_ref[pl.ds(HEAD_DIM, HEAD_DIM), pl.ds(c0, 768)],
                precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32,
            )
            acc_c = acc_c + lax.dot(
                g_list[2], wo_ref[pl.ds(2 * HEAD_DIM, HEAD_DIM), pl.ds(c0, 768)],
                precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32,
            )
            wo_vmem[:, pl.ds(c0, 768)] = acc_c

        @pl.when(h == jnp.int32(0))
        def _h0_write():
            w = pltpu.make_async_copy(wo_vmem, out_hbm, dma_sem)
            w.start()
            w.wait()
            pl.semaphore_signal(bsem, 1, core_index=peer_core)

        @pl.when(h == jnp.int32(1))
        def _h1_reduce():
            pl.semaphore_wait(bsem, 1)
            r = pltpu.make_async_copy(out_hbm, peer_vmem, dma_sem)
            r.start()
            r.wait()
            wo_vmem[...] = wo_vmem[...] + peer_vmem[...]
            w = pltpu.make_async_copy(wo_vmem, out_hbm, dma_sem)
            w.start()
            w.wait()

    local_q_dim = Q_HEADS_PER_CHIP * HEAD_DIM
    out8 = pl.pallas_call(
        _kfn,
        name="mini_global_gate_wo",
        out_shape=jax.ShapeDtypeStruct((8, D), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(KV_HEADS_PER_CHIP,),
            in_specs=[
                pl.BlockSpec((1, 1, g_ratio * 8, HEAD_DIM), lambda h, g: (h, 0, 0, 0)),
                pl.BlockSpec((8, 1664), lambda h, g: (0, 0)),
                pl.BlockSpec((None, g_ratio * HEAD_DIM, D), lambda h, g: (g[0], h, 0)),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((8, D), jnp.float32),
                pltpu.VMEM((8, D), jnp.float32),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.REGULAR,
            ],
        ),
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=pl.CostEstimate(
            flops=2 * 8 * local_q_dim * D,
            transcendentals=8 * local_q_dim,
            bytes_accessed=local_q_dim * D * 2 + 8 * (1664 + local_q_dim * 2) * 2,
        ),
    )(g_arr, out_in, qrg_in, wo_all.astype(jnp.bfloat16))
    return out8[:q_len] if pad_q > 0 else out8


def accepted_conv_pallas(
    past: jax.Array,
    new: tuple[jax.Array, ...],
    n_accepts: jax.Array,
    *,
    col_offsets: tuple[int, ...] | None = None,
) -> jax.Array:
    """Pick the 3 accepted taps and zero pad for Small's 4-row slot DMA.

    Accepts either 2D `(Q, C)` raw per-visit buffers (with 3D `past (visits, 8, C)`) — avoiding
    all `(1, Q, C)` layout copies — or legacy 3D `(1, Q, C)` buffers (with 4D `past`).
    When `col_offsets` is supplied, each 2D producer may be wider than `past.shape[-1]` (e.g.
    packed local QKV `(8, 2176)` with offsets 1664/1920 or global `k_wd`/`v_wd` `(8, 384)` with
    offset 0), reading the exact 128-lane-aligned slice directly via BlockSpec with zero HBM slice.
    """
    visits = len(new)
    is_2d = new[0].ndim == 2
    width = int(past.shape[-1])
    q = int(new[0].shape[0]) if is_2d else int(new[0].shape[1])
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
    if col_offsets is not None:
        if not is_2d or len(col_offsets) != visits:
            raise ValueError("col_offsets requires 2D per-visit buffers matching len(new)")
        raw_specs = [
            pl.BlockSpec((q, bc), lambda col, n, cb=off // bc: (0, cb + col))
            for off in col_offsets
        ]
    else:
        raw_spec = (
            pl.BlockSpec((q, bc), lambda col, n: (0, col))
            if is_2d
            else pl.BlockSpec((None, q, bc), lambda col, n: (0, 0, col))
        )
        raw_specs = [raw_spec] * visits
    return pl.pallas_call(
        kernel,
        name="mini_accepted_conv",
        out_shape=jax.ShapeDtypeStruct((visits, 1, 4, width), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(width // bc,),
            in_specs=[past_spec, *raw_specs],
            out_specs=pl.BlockSpec((visits, None, 4, bc), lambda col, n: (0, 0, 0, col)),
        ),
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=pl.CostEstimate(
            bytes_accessed=visits * (8 + q + 4) * width * 2, flops=0, transcendentals=0,
        ),
    )(n_accepts, past, *new)


def _update_swa_ring_half_unstacked_b1_pallas(
    ring: jax.Array,                     # (L, S, 2, W, 128) int8
    src_tuple: tuple[jax.Array, ...],    # L x (1, 2, 8, 128) int8
    meta_t01: jax.Array,                 # (3,) int32: [slot, t0, t1] (-1 if unused)
    p01_bf16: jax.Array,                 # (2, 32, 128) bf16 one-hot scatter matrices (cols 0..7)
) -> jax.Array:
    """In-place Dual-TC zero-loop MXU one-hot SWA K-or-V ring updater (`L` unstacked buffers).

    Precomputes the at-most-2 unique 32-row destination tiles `(t0, t1)` and `(2, 32, 128)` one-hot
    matrices ONCE across all 40 layers, replacing 40 unrolled `fori_loop` DMA state machines with
    overlapped `src + dst` async DMAs and 1-cycle bit-exact `int8` MXU gathers (`P @ src`).
    """
    n_layers = len(src_tuple)
    h_kv = int(ring.shape[2])
    tr_dst = 32  # int8 sublane DMA tile height on TPU v5p

    def _kfn(meta_s, p01_hbm, _ring_in, *rest):
        src_refs = rest[:n_layers]
        ring_out = rest[n_layers]
        dst0_vmem = rest[n_layers + 1]
        dst1_vmem = rest[n_layers + 2]
        src_vmem = rest[n_layers + 3]
        p01_vmem = rest[n_layers + 4]
        sem = rest[n_layers + 5]
        tc = pl.program_id(0)
        slot = meta_s[0]
        t0 = meta_s[1]
        t1 = meta_s[2]
        has_t0 = t0 >= jnp.int32(0)
        has_t1 = t1 >= jnp.int32(0)

        @pl.when(has_t0)
        def _run():
            rp = pltpu.make_async_copy(p01_hbm, p01_vmem, sem.at[0])
            rp.start()
            rp.wait()
            p0 = p01_vmem[0]  # (32, 128) bf16
            p1 = p01_vmem[1]  # (32, 128) bf16
            hit0 = (jnp.sum(p0.astype(jnp.float32), axis=1, keepdims=True) > jnp.float32(0.5))[None, :, :]
            hit1 = (jnp.sum(p1.astype(jnp.float32), axis=1, keepdims=True) > jnp.float32(0.5))[None, :, :]
            tb0 = t0 * jnp.int32(tr_dst)
            tb1 = t1 * jnp.int32(tr_dst)

            def _do_layer(l_idx: int, src_hbm):
                r_src = pltpu.make_async_copy(src_hbm.at[0], src_vmem, sem.at[0])
                r_d0 = pltpu.make_async_copy(ring_out.at[l_idx, slot, :, pl.ds(tb0, tr_dst), :], dst0_vmem, sem.at[1])
                r_src.start()
                r_d0.start()

                @pl.when(has_t1)
                def _start_d1():
                    pltpu.make_async_copy(
                        ring_out.at[l_idx, slot, :, pl.ds(tb1, tr_dst), :], dst1_vmem, sem.at[2],
                    ).start()

                r_src.wait()
                s0 = jnp.pad(src_vmem[0].astype(jnp.bfloat16), ((0, HEAD_DIM - 8), (0, 0)))
                s1 = jnp.pad(src_vmem[1].astype(jnp.bfloat16), ((0, HEAD_DIM - 8), (0, 0)))

                r_d0.wait()
                u0_h0 = lax.dot(p0, s0, preferred_element_type=jnp.float32).astype(jnp.int32)
                u0_h1 = lax.dot(p0, s1, preferred_element_type=jnp.float32).astype(jnp.int32)
                u0 = jnp.stack([u0_h0, u0_h1], axis=0)
                dst0_vmem[...] = jnp.where(hit0, u0, dst0_vmem[...].astype(jnp.int32)).astype(jnp.int8)
                w_d0 = pltpu.make_async_copy(dst0_vmem, ring_out.at[l_idx, slot, :, pl.ds(tb0, tr_dst), :], sem.at[1])
                w_d0.start()

                @pl.when(has_t1)
                def _finish_d1():
                    pltpu.make_async_copy(
                        ring_out.at[l_idx, slot, :, pl.ds(tb1, tr_dst), :], dst1_vmem, sem.at[2],
                    ).wait()
                    u1_h0 = lax.dot(p1, s0, preferred_element_type=jnp.float32).astype(jnp.int32)
                    u1_h1 = lax.dot(p1, s1, preferred_element_type=jnp.float32).astype(jnp.int32)
                    u1 = jnp.stack([u1_h0, u1_h1], axis=0)
                    dst1_vmem[...] = jnp.where(hit1, u1, dst1_vmem[...].astype(jnp.int32)).astype(jnp.int8)
                    w_d1 = pltpu.make_async_copy(
                        dst1_vmem, ring_out.at[l_idx, slot, :, pl.ds(tb1, tr_dst), :], sem.at[2],
                    )
                    w_d1.start()
                    w_d1.wait()

                w_d0.wait()

            @pl.when(tc == jnp.int32(0))
            def _tc0():
                for l_idx in range(0, n_layers, 2):
                    _do_layer(l_idx, src_refs[l_idx])

            @pl.when(tc == jnp.int32(1))
            def _tc1():
                for l_idx in range(1, n_layers, 2):
                    _do_layer(l_idx, src_refs[l_idx])

    return pl.pallas_call(
        _kfn,
        name="mini_swa_scatter_kv_unstacked_b1",
        out_shape=jax.ShapeDtypeStruct(ring.shape, ring.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(2,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * (2 + n_layers),
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((h_kv, tr_dst, HEAD_DIM), ring.dtype),
                pltpu.VMEM((h_kv, tr_dst, HEAD_DIM), ring.dtype),
                pltpu.VMEM((h_kv, 8, HEAD_DIM), ring.dtype),
                pltpu.VMEM((2, tr_dst, HEAD_DIM), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((3,)),
            ],
        ),
        input_output_aliases={2: 0},
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=pl.CostEstimate(
            flops=0, transcendentals=0,
            bytes_accessed=n_layers * (2 * h_kv * tr_dst * HEAD_DIM + h_kv * 8 * HEAD_DIM),
        ),
    )(meta_t01, p01_bf16, ring, *src_tuple)


def _update_swa_scales_unstacked_b1_pallas(
    swa_k_sc: jax.Array,                 # (L, S, 2, W) bf16
    swa_v_sc: jax.Array,                 # (L, S, 2, W) bf16
    kvsc_tuple: tuple[jax.Array, ...],   # L x (1, 2, 8, 128) bf16 (col 0 = k_sc, col 1 = v_sc)
    meta_sc01: jax.Array,                # (3,) int32: [slot, sc0, sc1] (-1 if unused)
    s01_bf16: jax.Array,                 # (2, 8, 128) bf16 one-hot scatter masks
) -> tuple[jax.Array, jax.Array]:
    """In-place Dual-TC zero-loop SWA K/V scale updater reading L unstacked `(1, 2, 8, 128) bf16` tiles."""
    n_layers = len(kvsc_tuple)
    h_kv = int(swa_k_sc.shape[2])
    sc_lanes = 128

    def _kfn(meta_s, s01_hbm, _ks_in, _vs_in, *rest):
        src_refs = rest[:n_layers]
        ks_out = rest[n_layers]
        vs_out = rest[n_layers + 1]
        kst0_vmem = rest[n_layers + 2]
        vst0_vmem = rest[n_layers + 3]
        kst1_vmem = rest[n_layers + 4]
        vst1_vmem = rest[n_layers + 5]
        src_vmem = rest[n_layers + 6]
        s01_vmem = rest[n_layers + 7]
        sem = rest[n_layers + 8]
        tc = pl.program_id(0)
        slot = meta_s[0]
        sc0 = meta_s[1]
        sc1 = meta_s[2]
        has_sc0 = sc0 >= jnp.int32(0)
        has_sc1 = sc1 >= jnp.int32(0)

        @pl.when(has_sc0)
        def _run():
            rs = pltpu.make_async_copy(s01_hbm, s01_vmem, sem.at[0])
            rs.start()
            rs.wait()
            s0 = s01_vmem[0].astype(jnp.float32)  # (8, 128)
            s1 = s01_vmem[1].astype(jnp.float32)  # (8, 128)
            hit0 = (jnp.sum(s0, axis=0, keepdims=True) > jnp.float32(0.5))  # (1, 128)
            hit1 = (jnp.sum(s1, axis=0, keepdims=True) > jnp.float32(0.5))  # (1, 128)
            sb0 = sc0 * jnp.int32(sc_lanes)
            sb1 = sc1 * jnp.int32(sc_lanes)
            src_cols = lax.broadcasted_iota(jnp.int32, (h_kv, 8, HEAD_DIM), 2)

            def _do_layer(l_idx: int, src_hbm):
                r_src = pltpu.make_async_copy(src_hbm.at[0], src_vmem, sem.at[0])
                rk0 = pltpu.make_async_copy(ks_out.at[l_idx, slot, :, pl.ds(sb0, sc_lanes)], kst0_vmem, sem.at[1])
                rv0 = pltpu.make_async_copy(vs_out.at[l_idx, slot, :, pl.ds(sb0, sc_lanes)], vst0_vmem, sem.at[2])
                r_src.start()
                rk0.start()
                rv0.start()

                @pl.when(has_sc1)
                def _start_1():
                    pltpu.make_async_copy(ks_out.at[l_idx, slot, :, pl.ds(sb1, sc_lanes)], kst1_vmem, sem.at[3]).start()
                    pltpu.make_async_copy(vs_out.at[l_idx, slot, :, pl.ds(sb1, sc_lanes)], vst1_vmem, sem.at[4]).start()

                r_src.wait()
                src_f32 = src_vmem[...].astype(jnp.float32)
                k_sc_8 = jnp.sum(jnp.where(src_cols == 0, src_f32, jnp.float32(0.0)), axis=2, keepdims=True)  # (2, 8, 1)
                v_sc_8 = jnp.sum(jnp.where(src_cols == 1, src_f32, jnp.float32(0.0)), axis=2, keepdims=True)  # (2, 8, 1)

                rk0.wait()
                rv0.wait()
                k_u0 = jnp.sum(k_sc_8 * s0[None, :, :], axis=1).astype(swa_k_sc.dtype)
                v_u0 = jnp.sum(v_sc_8 * s0[None, :, :], axis=1).astype(swa_v_sc.dtype)
                kst0_vmem[...] = jnp.where(hit0, k_u0, kst0_vmem[...])
                vst0_vmem[...] = jnp.where(hit0, v_u0, vst0_vmem[...])
                wk0 = pltpu.make_async_copy(kst0_vmem, ks_out.at[l_idx, slot, :, pl.ds(sb0, sc_lanes)], sem.at[1])
                wv0 = pltpu.make_async_copy(vst0_vmem, vs_out.at[l_idx, slot, :, pl.ds(sb0, sc_lanes)], sem.at[2])
                wk0.start()
                wv0.start()

                @pl.when(has_sc1)
                def _finish_1():
                    pltpu.make_async_copy(ks_out.at[l_idx, slot, :, pl.ds(sb1, sc_lanes)], kst1_vmem, sem.at[3]).wait()
                    pltpu.make_async_copy(vs_out.at[l_idx, slot, :, pl.ds(sb1, sc_lanes)], vst1_vmem, sem.at[4]).wait()
                    k_u1 = jnp.sum(k_sc_8 * s1[None, :, :], axis=1).astype(swa_k_sc.dtype)
                    v_u1 = jnp.sum(v_sc_8 * s1[None, :, :], axis=1).astype(swa_v_sc.dtype)
                    kst1_vmem[...] = jnp.where(hit1, k_u1, kst1_vmem[...])
                    vst1_vmem[...] = jnp.where(hit1, v_u1, vst1_vmem[...])
                    wk1 = pltpu.make_async_copy(kst1_vmem, ks_out.at[l_idx, slot, :, pl.ds(sb1, sc_lanes)], sem.at[3])
                    wv1 = pltpu.make_async_copy(vst1_vmem, vs_out.at[l_idx, slot, :, pl.ds(sb1, sc_lanes)], sem.at[4])
                    wk1.start()
                    wv1.start()
                    wk1.wait()
                    wv1.wait()

                wk0.wait()
                wv0.wait()

            @pl.when(tc == jnp.int32(0))
            def _tc0():
                for l_idx in range(0, n_layers, 2):
                    _do_layer(l_idx, src_refs[l_idx])

            @pl.when(tc == jnp.int32(1))
            def _tc1():
                for l_idx in range(1, n_layers, 2):
                    _do_layer(l_idx, src_refs[l_idx])

    return pl.pallas_call(
        _kfn,
        name="mini_swa_scatter_sc_unstacked_b1",
        out_shape=[
            jax.ShapeDtypeStruct(swa_k_sc.shape, swa_k_sc.dtype),
            jax.ShapeDtypeStruct(swa_v_sc.shape, swa_v_sc.dtype),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(2,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * (3 + n_layers),
            out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 2,
            scratch_shapes=[
                pltpu.VMEM((h_kv, sc_lanes), swa_k_sc.dtype),
                pltpu.VMEM((h_kv, sc_lanes), swa_v_sc.dtype),
                pltpu.VMEM((h_kv, sc_lanes), swa_k_sc.dtype),
                pltpu.VMEM((h_kv, sc_lanes), swa_v_sc.dtype),
                pltpu.VMEM((h_kv, 8, HEAD_DIM), swa_k_sc.dtype),
                pltpu.VMEM((2, 8, HEAD_DIM), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((5,)),
            ],
        ),
        input_output_aliases={2: 0, 3: 1},
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=pl.CostEstimate(
            flops=0, transcendentals=0,
            bytes_accessed=n_layers * (4 * h_kv * sc_lanes * 2 + h_kv * 8 * HEAD_DIM * 2),
        ),
    )(meta_sc01, s01_bf16, swa_k_sc, swa_v_sc, *kvsc_tuple)


def update_swa_ring_unstacked_b1_pallas(
    swa_k_ring: jax.Array,               # (40, S, 2, W, 128) int8
    swa_v_ring: jax.Array,               # (40, S, 2, W, 128) int8
    swa_k_sc: jax.Array,                 # (40, S, 2, W) bf16
    swa_v_sc: jax.Array,                 # (40, S, 2, W) bf16
    swa_ring_pos: jax.Array,             # (S, W) int32
    kq_tuple: tuple[jax.Array, ...],     # 40 x (1, 2, 8, 128) int8
    vq_tuple: tuple[jax.Array, ...],     # 40 x (1, 2, 8, 128) int8
    kvsc_tuple: tuple[jax.Array, ...],   # 40 x (1, 2, 8, 128) bf16
    slot_ids: jax.Array,                 # (1,) int32
    q_positions: jax.Array,              # (1, Q) int32
    accept_mask: jax.Array,              # (1, Q) bool
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Unstacked `B=1, Q<=8` SWA ring scatter eliminating 196 XLA stack/slice fusions and 4x-8x RMWs."""
    from torad_tpu.kernels.primitives.router import _update_swa_ring_pos_pallas

    q_len = int(q_positions.shape[1])
    max_slots = int(swa_k_ring.shape[1])
    w_len = int(swa_k_ring.shape[3])
    pos_1d = q_positions[0].astype(jnp.int32)
    slot0 = slot_ids[0].astype(jnp.int32)
    slot_ok = (slot0 >= 0) & (slot0 < max_slots)
    v_1d = accept_mask[0].astype(jnp.bool_) & slot_ok & (pos_1d >= 0)
    safe_slot_0 = jnp.where(slot_ok, slot0, jnp.int32(0))
    safe_slot_1 = safe_slot_0.reshape(1)
    safe_ring = jnp.where(v_1d, pos_1d % jnp.int32(w_len), jnp.int32(0))
    pad_q = 8 - q_len
    ring_8 = jnp.pad(safe_ring, (0, pad_q)) if pad_q > 0 else safe_ring
    v8 = jnp.pad(v_1d, (0, pad_q), constant_values=False) if pad_q > 0 else v_1d

    # Precompute at-most-2 unique 32-row KV tiles & 128-col scale tiles ONCE for all 40 layers.
    has_any = jnp.any(v8)
    first_i = jnp.argmax(v8)
    kv_tids = ring_8 // jnp.int32(32)
    kv_in = ring_8 & jnp.int32(31)
    t0 = jnp.where(has_any, kv_tids[first_i], jnp.int32(-1))
    is_t1 = v8 & (kv_tids != t0)
    t1 = jnp.where(jnp.any(is_t1), kv_tids[jnp.argmax(is_t1)], jnp.int32(-1))
    meta_t01 = jnp.stack([safe_slot_0, t0, t1], axis=0)
    r32 = jnp.arange(32, dtype=jnp.int32)[:, None]
    m0 = v8[None, :] & (kv_tids[None, :] == t0) & (kv_in[None, :] == r32)
    m1 = v8[None, :] & (kv_tids[None, :] == t1) & (kv_in[None, :] == r32)
    p01_bf16 = jnp.pad(jnp.stack([m0, m1], axis=0).astype(jnp.bfloat16), ((0, 0), (0, 0), (0, HEAD_DIM - 8)))

    sc_tids = ring_8 // jnp.int32(128)
    sc_in = ring_8 & jnp.int32(127)
    sc0 = jnp.where(has_any, sc_tids[first_i], jnp.int32(-1))
    is_sc1 = v8 & (sc_tids != sc0)
    sc1 = jnp.where(jnp.any(is_sc1), sc_tids[jnp.argmax(is_sc1)], jnp.int32(-1))
    meta_sc01 = jnp.stack([safe_slot_0, sc0, sc1], axis=0)
    c128 = jnp.arange(128, dtype=jnp.int32)[None, :]
    s0 = v8[:, None] & (sc_tids[:, None] == sc0) & (sc_in[:, None] == c128)
    s1 = v8[:, None] & (sc_tids[:, None] == sc1) & (sc_in[:, None] == c128)
    s01_bf16 = jnp.stack([s0, s1], axis=0).astype(jnp.bfloat16)

    new_kr = _update_swa_ring_half_unstacked_b1_pallas(swa_k_ring, kq_tuple, meta_t01, p01_bf16)
    new_vr = _update_swa_ring_half_unstacked_b1_pallas(swa_v_ring, vq_tuple, meta_t01, p01_bf16)
    new_ks, new_vs = _update_swa_scales_unstacked_b1_pallas(swa_k_sc, swa_v_sc, kvsc_tuple, meta_sc01, s01_bf16)
    safe_slot_q = jnp.broadcast_to(safe_slot_1, (q_len,))
    new_rp = _update_swa_ring_pos_pallas(
        swa_ring_pos, safe_slot_q, safe_ring, pos_1d, v_1d.astype(jnp.int32),
    )
    return new_kr, new_vr, new_ks, new_vs, new_rp


def update_global_kv_pages_unstacked_b1_pallas(
    k_pages: jax.Array,                  # (8, P, 2, 1024, 128) int8
    v_pages: jax.Array,                  # (8, P, 2, 1024, 128) int8
    k_scales: jax.Array,                 # (8, P, 2, 8, 128) bf16
    v_scales: jax.Array,                 # (8, P, 2, 8, 128) bf16
    kq_tuple: tuple[jax.Array, ...],     # 8 x (8, 256) int8
    vq_tuple: tuple[jax.Array, ...],     # 8 x (8, 256) int8
    kvsc_tuple: tuple[jax.Array, ...],   # 8 x (8, 128) bf16 (cols 0,1=k_sc, 2,3=v_sc)
    phys_pages: jax.Array,               # (Q,) int32
    page_offs: jax.Array,                # (Q,) int32
    accept_mask: jax.Array,              # (Q,) bool
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Unstacked `B=1, Q<=8` Global paged KV scatter eliminating 36 stack/slice fusions and 16 copies."""
    n_layers = len(kq_tuple)
    num_pages = int(k_pages.shape[1])
    h_kv = int(k_pages.shape[2])
    page_size = int(k_pages.shape[3])
    q_len = int(phys_pages.shape[0])
    tr_dst = 32  # int8 sublane DMA tile height on TPU v5p
    sc_is_3d = kvsc_tuple[0].ndim == 3  # (2, 8, 128) when produced by Dual-TC prep_cs, else (8, 128)

    pp = phys_pages.astype(jnp.int32)
    po = page_offs.astype(jnp.int32)
    v_1d = accept_mask.astype(jnp.bool_) & (pp >= 0) & (pp < num_pages) & (po >= 0) & (po < page_size)
    safe_pp = jnp.where(v_1d, pp, jnp.int32(0))
    safe_po = jnp.where(v_1d, po, jnp.int32(0))
    pad_q = 8 - q_len
    pp_8 = jnp.pad(safe_pp, (0, pad_q)) if pad_q > 0 else safe_pp
    po_8 = jnp.pad(safe_po, (0, pad_q)) if pad_q > 0 else safe_po
    val_8 = jnp.pad(v_1d.astype(jnp.int32), (0, pad_q)) if pad_q > 0 else v_1d.astype(jnp.int32)

    def _kfn(pp_s, po_s, val_s, _kp_in, _vp_in, _ks_in, _vs_in, *rest):
        kq_refs = rest[:n_layers]
        vq_refs = rest[n_layers : 2 * n_layers]
        kvsc_refs = rest[2 * n_layers : 3 * n_layers]
        base = 3 * n_layers
        kp_out = rest[base]
        vp_out = rest[base + 1]
        ks_out = rest[base + 2]
        vs_out = rest[base + 3]
        kt_vmem = rest[base + 4]
        vt_vmem = rest[base + 5]
        kst_vmem = rest[base + 6]
        vst_vmem = rest[base + 7]
        ksrc_vmem = rest[base + 8]
        vsrc_vmem = rest[base + 9]
        scsrc_vmem = rest[base + 10]
        cur_smem = rest[base + 11]
        sem = rest[base + 12]
        tc = pl.program_id(0)
        src_rows = lax.broadcasted_iota(jnp.int32, (h_kv, 8, HEAD_DIM), 1)
        dst_rows = lax.broadcasted_iota(jnp.int32, (h_kv, tr_dst, HEAD_DIM), 1)
        if sc_is_3d:
            sc_src_r = lax.broadcasted_iota(jnp.int32, (h_kv, 8, HEAD_DIM), 1)
            sc_src_c = lax.broadcasted_iota(jnp.int32, (h_kv, 8, HEAD_DIM), 2)
        else:
            sc_src_r = lax.broadcasted_iota(jnp.int32, (8, HEAD_DIM), 0)
            sc_src_c = lax.broadcasted_iota(jnp.int32, (8, HEAD_DIM), 1)
        sc_dst_r = lax.broadcasted_iota(jnp.int32, (h_kv, 8, HEAD_DIM), 1)
        sc_dst_c = lax.broadcasted_iota(jnp.int32, (h_kv, 8, HEAD_DIM), 2)

        def _do_layer(l_idx: int, kq_hbm, vq_hbm, kvsc_hbm):
            rk = pltpu.make_async_copy(kq_hbm, ksrc_vmem, sem.at[4])
            rv = pltpu.make_async_copy(vq_hbm, vsrc_vmem, sem.at[5])
            rs = pltpu.make_async_copy(kvsc_hbm, scsrc_vmem, sem.at[6])
            rk.start()
            rv.start()
            rs.start()
            # cur_smem: [0]=kv_pg, [1]=kv_t_base, [2]=sc_pg
            cur_smem[0] = jnp.int32(-1)
            cur_smem[1] = jnp.int32(-1)
            cur_smem[2] = jnp.int32(-1)
            rk.wait()
            rv.wait()
            rs.wait()

            ksrc_2h = jnp.stack(
                [ksrc_vmem[:, pl.ds(0, HEAD_DIM)], ksrc_vmem[:, pl.ds(HEAD_DIM, HEAD_DIM)]],
                axis=0,
            ).astype(jnp.int32)
            vsrc_2h = jnp.stack(
                [vsrc_vmem[:, pl.ds(0, HEAD_DIM)], vsrc_vmem[:, pl.ds(HEAD_DIM, HEAD_DIM)]],
                axis=0,
            ).astype(jnp.int32)
            sc_f32 = scsrc_vmem[...].astype(jnp.float32)

            def _tok_step(i, _):
                @pl.when(val_s[i] != jnp.int32(0))
                def _upd():
                    pg = pp_s[i]
                    off = po_s[i]
                    t_id = off // jnp.int32(tr_dst)
                    in_tile = off - t_id * jnp.int32(tr_dst)

                    prev_pg = cur_smem[0]
                    prev_tid = cur_smem[1]
                    sw_kv = (pg != prev_pg) | (t_id != prev_tid)

                    @pl.when(sw_kv & (prev_pg >= jnp.int32(0)))
                    def _flush_kv():
                        ptb = prev_tid * jnp.int32(tr_dst)
                        w1 = pltpu.make_async_copy(kt_vmem, kp_out.at[l_idx, prev_pg, :, pl.ds(ptb, tr_dst), :], sem.at[0])
                        w2 = pltpu.make_async_copy(vt_vmem, vp_out.at[l_idx, prev_pg, :, pl.ds(ptb, tr_dst), :], sem.at[1])
                        w1.start()
                        w2.start()
                        w1.wait()
                        w2.wait()

                    @pl.when(sw_kv)
                    def _load_kv():
                        tb = t_id * jnp.int32(tr_dst)
                        r1 = pltpu.make_async_copy(kp_out.at[l_idx, pg, :, pl.ds(tb, tr_dst), :], kt_vmem, sem.at[0])
                        r2 = pltpu.make_async_copy(vp_out.at[l_idx, pg, :, pl.ds(tb, tr_dst), :], vt_vmem, sem.at[1])
                        r1.start()
                        r2.start()
                        r1.wait()
                        r2.wait()
                        cur_smem[0] = pg
                        cur_smem[1] = t_id

                    prev_sc_pg = cur_smem[2]
                    sw_sc = pg != prev_sc_pg

                    @pl.when(sw_sc & (prev_sc_pg >= jnp.int32(0)))
                    def _flush_sc():
                        w3 = pltpu.make_async_copy(kst_vmem, ks_out.at[l_idx, prev_sc_pg], sem.at[2])
                        w4 = pltpu.make_async_copy(vst_vmem, vs_out.at[l_idx, prev_sc_pg], sem.at[3])
                        w3.start()
                        w4.start()
                        w3.wait()
                        w4.wait()

                    @pl.when(sw_sc)
                    def _load_sc():
                        r3 = pltpu.make_async_copy(ks_out.at[l_idx, pg], kst_vmem, sem.at[2])
                        r4 = pltpu.make_async_copy(vs_out.at[l_idx, pg], vst_vmem, sem.at[3])
                        r3.start()
                        r4.start()
                        r3.wait()
                        r4.wait()
                        cur_smem[2] = pg

                    k_row = jnp.sum(jnp.where(src_rows == i, ksrc_2h, jnp.int32(0)), axis=1, keepdims=True)
                    v_row = jnp.sum(jnp.where(src_rows == i, vsrc_2h, jnp.int32(0)), axis=1, keepdims=True)
                    kt_vmem[...] = jnp.where(dst_rows == in_tile, k_row, kt_vmem[...].astype(jnp.int32)).astype(jnp.int8)
                    vt_vmem[...] = jnp.where(dst_rows == in_tile, v_row, vt_vmem[...].astype(jnp.int32)).astype(jnp.int8)

                    if sc_is_3d:
                        ks_pick = jnp.sum(
                            jnp.where((sc_src_r == i) & (sc_src_c == 0), sc_f32, jnp.float32(0.0)),
                            axis=(1, 2),
                        )[:, None, None].astype(k_scales.dtype)
                        vs_pick = jnp.sum(
                            jnp.where((sc_src_r == i) & (sc_src_c == 1), sc_f32, jnp.float32(0.0)),
                            axis=(1, 2),
                        )[:, None, None].astype(v_scales.dtype)
                    else:
                        ks0 = jnp.sum(jnp.where((sc_src_r == i) & (sc_src_c == 0), sc_f32, jnp.float32(0.0)))
                        ks1 = jnp.sum(jnp.where((sc_src_r == i) & (sc_src_c == 1), sc_f32, jnp.float32(0.0)))
                        vs0 = jnp.sum(jnp.where((sc_src_r == i) & (sc_src_c == 2), sc_f32, jnp.float32(0.0)))
                        vs1 = jnp.sum(jnp.where((sc_src_r == i) & (sc_src_c == 3), sc_f32, jnp.float32(0.0)))
                        ks_pick = jnp.stack([ks0, ks1], axis=0)[:, None, None].astype(k_scales.dtype)
                        vs_pick = jnp.stack([vs0, vs1], axis=0)[:, None, None].astype(v_scales.dtype)
                    sc_r = off >> jnp.int32(7)
                    sc_c = off & jnp.int32(127)
                    sc_hit = (sc_dst_r == sc_r) & (sc_dst_c == sc_c)
                    kst_vmem[...] = jnp.where(sc_hit, ks_pick, kst_vmem[...])
                    vst_vmem[...] = jnp.where(sc_hit, vs_pick, vst_vmem[...])

            lax.fori_loop(0, q_len, _tok_step, None)
            last_pg = cur_smem[0]
            last_tid = cur_smem[1]

            @pl.when(last_pg >= jnp.int32(0))
            def _flush_kv_last():
                ltb = last_tid * jnp.int32(tr_dst)
                w1 = pltpu.make_async_copy(kt_vmem, kp_out.at[l_idx, last_pg, :, pl.ds(ltb, tr_dst), :], sem.at[0])
                w2 = pltpu.make_async_copy(vt_vmem, vp_out.at[l_idx, last_pg, :, pl.ds(ltb, tr_dst), :], sem.at[1])
                w1.start()
                w2.start()
                w1.wait()
                w2.wait()

            last_sc_pg = cur_smem[2]

            @pl.when(last_sc_pg >= jnp.int32(0))
            def _flush_sc_last():
                w3 = pltpu.make_async_copy(kst_vmem, ks_out.at[l_idx, last_sc_pg], sem.at[2])
                w4 = pltpu.make_async_copy(vst_vmem, vs_out.at[l_idx, last_sc_pg], sem.at[3])
                w3.start()
                w4.start()
                w3.wait()
                w4.wait()

        @pl.when(tc == jnp.int32(0))
        def _tc0():
            for l_idx in range(0, n_layers, 2):
                _do_layer(l_idx, kq_refs[l_idx], vq_refs[l_idx], kvsc_refs[l_idx])

        @pl.when(tc == jnp.int32(1))
        def _tc1():
            for l_idx in range(1, n_layers, 2):
                _do_layer(l_idx, kq_refs[l_idx], vq_refs[l_idx], kvsc_refs[l_idx])

    return pl.pallas_call(
        _kfn,
        name="mini_global_scatter_kv_unstacked_b1",
        out_shape=[
            jax.ShapeDtypeStruct(k_pages.shape, k_pages.dtype),
            jax.ShapeDtypeStruct(v_pages.shape, v_pages.dtype),
            jax.ShapeDtypeStruct(k_scales.shape, k_scales.dtype),
            jax.ShapeDtypeStruct(v_scales.shape, v_scales.dtype),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(2,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * (4 + 3 * n_layers),
            out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 4,
            scratch_shapes=[
                pltpu.VMEM((h_kv, tr_dst, HEAD_DIM), k_pages.dtype),
                pltpu.VMEM((h_kv, tr_dst, HEAD_DIM), v_pages.dtype),
                pltpu.VMEM((h_kv, 8, HEAD_DIM), k_scales.dtype),
                pltpu.VMEM((h_kv, 8, HEAD_DIM), v_scales.dtype),
                pltpu.VMEM((8, h_kv * HEAD_DIM), k_pages.dtype),
                pltpu.VMEM((8, h_kv * HEAD_DIM), v_pages.dtype),
                pltpu.VMEM((h_kv, 8, HEAD_DIM) if sc_is_3d else (8, HEAD_DIM), k_scales.dtype),
                pltpu.SMEM((3,), jnp.int32),
                pltpu.SemaphoreType.DMA((7,)),
            ],
        ),
        input_output_aliases={3: 0, 4: 1, 5: 2, 6: 3},
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=pl.CostEstimate(
            flops=0, transcendentals=0,
            bytes_accessed=n_layers * (4 * h_kv * tr_dst * HEAD_DIM + 4 * h_kv * 8 * HEAD_DIM * 2),
        ),
    )(pp_8, po_8, val_8, k_pages, v_pages, k_scales, v_scales, *kq_tuple, *vq_tuple, *kvsc_tuple)
