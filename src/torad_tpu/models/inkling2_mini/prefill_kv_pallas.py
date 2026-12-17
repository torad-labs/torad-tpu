"""Aliased in-place Pallas block-DMA prefill KV cache updaters for Inkling 2 Mini.

Replaces XLA `.at[...].set(..., mode="drop")` scatters in `_apply_prefill_kv_updates` for
`T > 16` prefill chunks (`T = 32..2048`), eliminating full-pool multi-GB HBM materializations
(5.85 GB/call -> ~30 MiB/call on `PREFILL_2048`).

Design invariants:
  - Inputs are passed in head-major `(L, H_kv, T, 128)` / `(L, H_kv, T)` layout so zero 3D
    `int8` VMEM transposes occur inside Mosaic.
  - Arbitrary non-aligned `start_pos` and partial `n_valid <= T` are handled via 32-row aligned
    `int8` DMAs (128-col aligned `bf16` scale DMAs) + in-VMEM barrel `pltpu.roll` shifts.
  - Interior 128-token tiles where all 128 rows are valid skip the destination HBM read
    entirely (write-only DMA); at most 2 boundary tiles per pool perform Read-Modify-Write.
  - `grid=(L,)` with `dimension_semantics=("parallel",)` spreads layers across both TPU v5p
    TensorCores with a single compact compiled body.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.models.inkling2_mini.spec import HEAD_DIM, PAGE_SIZE, SLIDING_WINDOW_SIZE

_BT = 128
_I8_ALIGN = 32
_I8_WIN = _BT + _I8_ALIGN  # 160 rows: 32-row aligned load covers any 128-row window
_SC_ALIGN = 128
_SC_WIN = _BT + _SC_ALIGN  # 256 cols: 128-col aligned load covers any 128-col window


def _mosaic_cparams(semantics: tuple[str, ...]) -> pltpu.CompilerParams:
    return pltpu.CompilerParams(dimension_semantics=semantics)


def _barrel_roll(x: jax.Array, shift: jax.Array, *, axis: int, max_bits: int, sign: int) -> jax.Array:
    """Dynamic `pltpu.roll` along `axis` by `sign * shift` (`0 <= shift < 2**max_bits`)."""
    n = int(x.shape[axis])
    for b in range(max_bits):
        step = 1 << b
        rot = (n - step) % n if sign < 0 else (step % n)
        x = jnp.where(
            (shift & jnp.int32(step)) != jnp.int32(0),
            pltpu.roll(x, rot, axis=axis),
            x,
        )
    return x


def _prefill_update_swa_ring_pos_pallas(
    swa_ring_pos: jax.Array,  # (S, W) int32
    meta_i32: jax.Array,      # (5,) int32: [safe_slot, start_pos, j_lo, count, r_lo]
) -> jax.Array:
    """In-place aliased updater for `(S, W)` SWA ring position metadata (`128`-col tiles)."""
    w_len = int(swa_ring_pos.shape[1])
    n_tiles = w_len // _BT

    def _kfn(meta_s, _rp_in, rp_out, tile_vmem, sem):
        slot = meta_s[0]
        start_pos = meta_s[1]
        j_lo = meta_s[2]
        count = meta_s[3]
        r_lo = meta_s[4]
        k_iota = lax.broadcasted_iota(jnp.int32, (1, _BT), 1)
        w_i32 = jnp.int32(w_len)
        bt_i32 = jnp.int32(_BT)

        @pl.when(count > jnp.int32(0))
        def _run():
            for b in range(n_tiles):
                r0_off = b * _BT
                r0 = jnp.int32(r0_off)
                d0 = (r0 - r_lo) % w_i32
                has_wrap = d0 > (w_i32 - bt_i32)
                tile_has_any = (d0 < count) | has_wrap

                @pl.when(tile_has_any)
                def _do_tile(r0_off=r0_off, d0=d0, has_wrap=has_wrap):
                    split = jnp.where(has_wrap, w_i32 - d0, bt_i32)
                    all_valid = jnp.where(has_wrap, count >= w_i32, (d0 + bt_i32) <= count)
                    delta = jnp.where(k_iota < split, d0 + k_iota, k_iota - split)
                    valid_k = delta < count
                    new_pos = start_pos + j_lo + delta

                    @pl.when(all_valid)
                    def _write_full():
                        tile_vmem[...] = new_pos

                    @pl.when(~all_valid)
                    def _rmw():
                        r = pltpu.make_async_copy(rp_out.at[pl.ds(slot, 1), pl.ds(r0_off, _BT)], tile_vmem, sem)
                        r.start()
                        r.wait()
                        tile_vmem[...] = jnp.where(valid_k, new_pos, tile_vmem[...])

                    w = pltpu.make_async_copy(tile_vmem, rp_out.at[pl.ds(slot, 1), pl.ds(r0_off, _BT)], sem)
                    w.start()
                    w.wait()

    return pl.pallas_call(
        _kfn,
        name="mini_prefill_swa_ring_pos",
        out_shape=jax.ShapeDtypeStruct(swa_ring_pos.shape, swa_ring_pos.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((1, _BT), jnp.int32),
                pltpu.SemaphoreType.DMA,
            ],
        ),
        input_output_aliases={1: 0},
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=pl.CostEstimate(flops=0, transcendentals=0, bytes_accessed=w_len * 8),
    )(meta_i32, swa_ring_pos)


def prefill_update_swa_ring_pallas(
    swa_k_ring: jax.Array,    # (L, S, 2, W, 128) int8
    swa_v_ring: jax.Array,    # (L, S, 2, W, 128) int8
    swa_k_sc: jax.Array,      # (L, S, 2, W) bf16
    swa_v_sc: jax.Array,      # (L, S, 2, W) bf16
    swa_ring_pos: jax.Array,  # (S, W) int32
    swa_k: jax.Array,         # (L, T, 2, 128) int8
    swa_v: jax.Array,         # (L, T, 2, 128) int8
    swa_ksc: jax.Array,       # (L, T, 2) bf16
    swa_vsc: jax.Array,       # (L, T, 2) bf16
    slot_id: jax.Array,       # () int32
    start_pos: jax.Array,     # () int32 (positions[0] for contiguous prefill)
    n_valid: jax.Array,       # () int32
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Aliased in-place Dual-TC Pallas SWA ring updater for contiguous prefill chunks (`T >= 1`)."""
    n_layers = int(swa_k_ring.shape[0])
    max_slots = int(swa_k_ring.shape[1])
    h_kv = int(swa_k_ring.shape[2])
    w_len = int(swa_k_ring.shape[3])
    t_len = int(swa_k.shape[1])
    if w_len != SLIDING_WINDOW_SIZE or w_len % _BT != 0:
        raise ValueError(f"Expected SWA ring width {SLIDING_WINDOW_SIZE}, got {w_len}")
    n_tiles = w_len // _BT

    slot_i = slot_id.astype(jnp.int32).reshape(())
    spos_i = start_pos.astype(jnp.int32).reshape(())
    slot_ok = (slot_i >= jnp.int32(0)) & (slot_i < jnp.int32(max_slots)) & (spos_i >= jnp.int32(0))
    safe_slot = jnp.where(slot_ok, slot_i, jnp.int32(0))
    nv = jnp.where(slot_ok, jnp.clip(n_valid.astype(jnp.int32).reshape(()), jnp.int32(0), jnp.int32(t_len)), jnp.int32(0))
    j_lo = jnp.maximum(jnp.int32(0), nv - jnp.int32(w_len))
    count = nv - j_lo
    r_lo = (spos_i + j_lo) % jnp.int32(w_len)
    meta_i32 = jnp.stack([safe_slot, spos_i, j_lo, count, r_lo], axis=0)

    # Head-major `(L, 2, T_pad, 128)` / `(L, 2, T_sc_pad)` so Mosaic never does a 3D int8 transpose.
    t_kv_pad = ((t_len - 1) // _I8_ALIGN) * _I8_ALIGN + _I8_WIN
    t_sc_pad = ((t_len - 1) // _SC_ALIGN) * _SC_ALIGN + _SC_WIN
    k_src = swa_k.transpose(0, 2, 1, 3)
    v_src = swa_v.transpose(0, 2, 1, 3)
    if t_kv_pad > t_len:
        k_src = jnp.pad(k_src, ((0, 0), (0, 0), (0, t_kv_pad - t_len), (0, 0)))
        v_src = jnp.pad(v_src, ((0, 0), (0, 0), (0, t_kv_pad - t_len), (0, 0)))
    ks_src = swa_ksc.transpose(0, 2, 1)
    vs_src = swa_vsc.transpose(0, 2, 1)
    if t_sc_pad > t_len:
        ks_src = jnp.pad(ks_src, ((0, 0), (0, 0), (0, t_sc_pad - t_len)))
        vs_src = jnp.pad(vs_src, ((0, 0), (0, 0), (0, t_sc_pad - t_len)))

    def _kfn(
        meta_s,
        k_src_hbm, v_src_hbm, ks_src_hbm, vs_src_hbm,
        _kr_in, _vr_in, _ks_in, _vs_in,
        kr_out, vr_out, ks_out, vs_out,
        k_win, v_win, ks_win, vs_win,
        k_dst, v_dst, ks_dst, vs_dst,
        sem,
    ):
        l_idx = pl.program_id(0)
        slot = meta_s[0]
        j_lo_s = meta_s[2]
        count_s = meta_s[3]
        r_lo_s = meta_s[4]
        w_i32 = jnp.int32(w_len)
        bt_i32 = jnp.int32(_BT)
        max_j = jnp.int32(t_len - 1)
        k_iota_kv = lax.broadcasted_iota(jnp.int32, (h_kv, _BT, HEAD_DIM), 1)
        k_iota_sc = lax.broadcasted_iota(jnp.int32, (h_kv, _BT), 1)

        def _load_kv_sc(j_start: jax.Array):
            j_c = jnp.clip(j_start, jnp.int32(0), max_j)
            a_kv = j_c // jnp.int32(_I8_ALIGN)
            rem_kv = j_c & jnp.int32(_I8_ALIGN - 1)
            a_sc = j_c // jnp.int32(_SC_ALIGN)
            rem_sc = j_c & jnp.int32(_SC_ALIGN - 1)

            c0 = pltpu.make_async_copy(k_src_hbm.at[l_idx, :, pl.ds(a_kv * jnp.int32(_I8_ALIGN), _I8_WIN), :], k_win, sem.at[0])
            c1 = pltpu.make_async_copy(v_src_hbm.at[l_idx, :, pl.ds(a_kv * jnp.int32(_I8_ALIGN), _I8_WIN), :], v_win, sem.at[1])
            c2 = pltpu.make_async_copy(ks_src_hbm.at[l_idx, :, pl.ds(a_sc * jnp.int32(_SC_ALIGN), _SC_WIN)], ks_win, sem.at[2])
            c3 = pltpu.make_async_copy(vs_src_hbm.at[l_idx, :, pl.ds(a_sc * jnp.int32(_SC_ALIGN), _SC_WIN)], vs_win, sem.at[3])
            c0.start()
            c1.start()
            c2.start()
            c3.start()
            c0.wait()
            c1.wait()
            c2.wait()
            c3.wait()

            k_128 = _barrel_roll(k_win[...].astype(jnp.int32), rem_kv, axis=1, max_bits=5, sign=-1)[:, :_BT, :]
            v_128 = _barrel_roll(v_win[...].astype(jnp.int32), rem_kv, axis=1, max_bits=5, sign=-1)[:, :_BT, :]
            ks_128 = _barrel_roll(ks_win[...].astype(jnp.float32), rem_sc, axis=1, max_bits=7, sign=-1)[:, :_BT]
            vs_128 = _barrel_roll(vs_win[...].astype(jnp.float32), rem_sc, axis=1, max_bits=7, sign=-1)[:, :_BT]
            return k_128, v_128, ks_128, vs_128

        @pl.when(count_s > jnp.int32(0))
        def _run():
            for b in range(n_tiles):
                r0_off = b * _BT
                r0 = jnp.int32(r0_off)
                d0 = (r0 - r_lo_s) % w_i32
                has_wrap = d0 > (w_i32 - bt_i32)
                tile_has_any = (d0 < count_s) | has_wrap

                @pl.when(tile_has_any)
                def _do_tile(r0_off=r0_off, d0=d0, has_wrap=has_wrap):
                    split = jnp.where(has_wrap, w_i32 - d0, bt_i32)
                    all_valid = jnp.where(has_wrap, count_s >= w_i32, (d0 + bt_i32) <= count_s)

                    # Left segment (`k < split`) from `j_lo + d0`.
                    k_hi, v_hi, ks_hi, vs_hi = _load_kv_sc(j_lo_s + d0)

                    # Wrap boundary tile (`has_wrap == True`, at most 1 of 8 tiles) also loads `j_lo`
                    # and rolls it right by `split` for `k >= split`.
                    def _merge_wrap(_):
                        k_lo, v_lo, ks_lo, vs_lo = _load_kv_sc(j_lo_s)
                        k_lo_s = _barrel_roll(k_lo, split, axis=1, max_bits=7, sign=1)
                        v_lo_s = _barrel_roll(v_lo, split, axis=1, max_bits=7, sign=1)
                        ks_lo_s = _barrel_roll(ks_lo, split, axis=1, max_bits=7, sign=1)
                        vs_lo_s = _barrel_roll(vs_lo, split, axis=1, max_bits=7, sign=1)
                        use_hi_kv = k_iota_kv < split
                        use_hi_sc = k_iota_sc < split
                        return (
                            jnp.where(use_hi_kv, k_hi, k_lo_s),
                            jnp.where(use_hi_kv, v_hi, v_lo_s),
                            jnp.where(use_hi_sc, ks_hi, ks_lo_s),
                            jnp.where(use_hi_sc, vs_hi, vs_lo_s),
                        )

                    k_new, v_new, ks_new, vs_new = lax.cond(
                        has_wrap,
                        _merge_wrap,
                        lambda _: (k_hi, v_hi, ks_hi, vs_hi),
                        operand=None,
                    )

                    @pl.when(all_valid)
                    def _set_full():
                        k_dst[...] = k_new.astype(swa_k_ring.dtype)
                        v_dst[...] = v_new.astype(swa_v_ring.dtype)
                        ks_dst[...] = ks_new.astype(swa_k_sc.dtype)
                        vs_dst[...] = vs_new.astype(swa_v_sc.dtype)

                    @pl.when(~all_valid)
                    def _rmw_dst():
                        r0_k = pltpu.make_async_copy(kr_out.at[l_idx, slot, :, pl.ds(r0_off, _BT), :], k_dst, sem.at[4])
                        r0_v = pltpu.make_async_copy(vr_out.at[l_idx, slot, :, pl.ds(r0_off, _BT), :], v_dst, sem.at[5])
                        r0_ks = pltpu.make_async_copy(ks_out.at[l_idx, slot, :, pl.ds(r0_off, _BT)], ks_dst, sem.at[6])
                        r0_vs = pltpu.make_async_copy(vs_out.at[l_idx, slot, :, pl.ds(r0_off, _BT)], vs_dst, sem.at[7])
                        r0_k.start()
                        r0_v.start()
                        r0_ks.start()
                        r0_vs.start()
                        r0_k.wait()
                        r0_v.wait()
                        r0_ks.wait()
                        r0_vs.wait()
                        delta_kv = jnp.where(k_iota_kv < split, d0 + k_iota_kv, k_iota_kv - split)
                        delta_sc = jnp.where(k_iota_sc < split, d0 + k_iota_sc, k_iota_sc - split)
                        v_mask_kv = delta_kv < count_s
                        v_mask_sc = delta_sc < count_s
                        k_dst[...] = jnp.where(v_mask_kv, k_new, k_dst[...].astype(jnp.int32)).astype(swa_k_ring.dtype)
                        v_dst[...] = jnp.where(v_mask_kv, v_new, v_dst[...].astype(jnp.int32)).astype(swa_v_ring.dtype)
                        ks_dst[...] = jnp.where(v_mask_sc, ks_new, ks_dst[...].astype(jnp.float32)).astype(swa_k_sc.dtype)
                        vs_dst[...] = jnp.where(v_mask_sc, vs_new, vs_dst[...].astype(jnp.float32)).astype(swa_v_sc.dtype)

                    w0_k = pltpu.make_async_copy(k_dst, kr_out.at[l_idx, slot, :, pl.ds(r0_off, _BT), :], sem.at[4])
                    w0_v = pltpu.make_async_copy(v_dst, vr_out.at[l_idx, slot, :, pl.ds(r0_off, _BT), :], sem.at[5])
                    w0_ks = pltpu.make_async_copy(ks_dst, ks_out.at[l_idx, slot, :, pl.ds(r0_off, _BT)], sem.at[6])
                    w0_vs = pltpu.make_async_copy(vs_dst, vs_out.at[l_idx, slot, :, pl.ds(r0_off, _BT)], sem.at[7])
                    w0_k.start()
                    w0_v.start()
                    w0_ks.start()
                    w0_vs.start()
                    w0_k.wait()
                    w0_v.wait()
                    w0_ks.wait()
                    w0_vs.wait()

    new_kr, new_vr, new_ks, new_vs = pl.pallas_call(
        _kfn,
        name="mini_prefill_swa_ring_update",
        out_shape=[
            jax.ShapeDtypeStruct(swa_k_ring.shape, swa_k_ring.dtype),
            jax.ShapeDtypeStruct(swa_v_ring.shape, swa_v_ring.dtype),
            jax.ShapeDtypeStruct(swa_k_sc.shape, swa_k_sc.dtype),
            jax.ShapeDtypeStruct(swa_v_sc.shape, swa_v_sc.dtype),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(n_layers,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 8,
            out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 4,
            scratch_shapes=[
                pltpu.VMEM((h_kv, _I8_WIN, HEAD_DIM), swa_k_ring.dtype),
                pltpu.VMEM((h_kv, _I8_WIN, HEAD_DIM), swa_v_ring.dtype),
                pltpu.VMEM((h_kv, _SC_WIN), swa_k_sc.dtype),
                pltpu.VMEM((h_kv, _SC_WIN), swa_v_sc.dtype),
                pltpu.VMEM((h_kv, _BT, HEAD_DIM), swa_k_ring.dtype),
                pltpu.VMEM((h_kv, _BT, HEAD_DIM), swa_v_ring.dtype),
                pltpu.VMEM((h_kv, _BT), swa_k_sc.dtype),
                pltpu.VMEM((h_kv, _BT), swa_v_sc.dtype),
                pltpu.SemaphoreType.DMA((8,)),
            ],
        ),
        input_output_aliases={5: 0, 6: 1, 7: 2, 8: 3},
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=pl.CostEstimate(
            flops=0,
            transcendentals=0,
            bytes_accessed=n_layers * 2 * h_kv * min(t_len, w_len) * (HEAD_DIM * 2 + 4),
        ),
    )(meta_i32, k_src, v_src, ks_src, vs_src, swa_k_ring, swa_v_ring, swa_k_sc, swa_v_sc)

    new_rp = _prefill_update_swa_ring_pos_pallas(swa_ring_pos, meta_i32)
    return new_kr, new_vr, new_ks, new_vs, new_rp


def prefill_update_global_kv_pages_pallas(
    k_pages: jax.Array,      # (L, P, 2, 1024, 128) int8
    v_pages: jax.Array,      # (L, P, 2, 1024, 128) int8
    k_scales: jax.Array,     # (L, P, 2, 8, 128) bf16
    v_scales: jax.Array,     # (L, P, 2, 8, 128) bf16
    glob_k: jax.Array,       # (L, T, 2, 128) int8
    glob_v: jax.Array,       # (L, T, 2, 128) int8
    glob_ksc: jax.Array,     # (L, T, 2) bf16
    glob_vsc: jax.Array,     # (L, T, 2) bf16
    block_table: jax.Array,  # (max_pages,) int32
    start_pos: jax.Array,    # () int32 (positions[0] for contiguous prefill)
    n_valid: jax.Array,      # () int32
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Aliased in-place Dual-TC Pallas Global paged KV updater for contiguous prefill (`T >= 1`)."""
    n_layers = int(k_pages.shape[0])
    num_pages = int(k_pages.shape[1])
    h_kv = int(k_pages.shape[2])
    page_size = int(k_pages.shape[3])
    t_len = int(glob_k.shape[1])
    max_pages = int(block_table.shape[0])
    if page_size != PAGE_SIZE or int(k_scales.shape[3]) != 8 or int(k_scales.shape[4]) != _BT:
        raise ValueError(f"Expected compact 1024-token global pages, got {k_pages.shape} / {k_scales.shape}")

    spos_i = start_pos.astype(jnp.int32).reshape(())
    ok_start = spos_i >= jnp.int32(0)
    nv = jnp.where(ok_start, jnp.clip(n_valid.astype(jnp.int32).reshape(()), jnp.int32(0), jnp.int32(t_len)), jnp.int32(0))
    safe_spos = jnp.where(ok_start, spos_i, jnp.int32(0))
    lp0 = safe_spos // jnp.int32(page_size)
    lp_end = jnp.where(nv > jnp.int32(0), (safe_spos + nv - jnp.int32(1)) // jnp.int32(page_size) + jnp.int32(1), lp0)
    n_pages_touched = lp_end - lp0
    meta_i32 = jnp.stack([safe_spos, nv, lp0, n_pages_touched], axis=0)
    bt_i32 = block_table.astype(jnp.int32)

    t_kv_pad = ((t_len - 1) // _I8_ALIGN) * _I8_ALIGN + _I8_WIN
    t_sc_pad = ((t_len - 1) // _SC_ALIGN) * _SC_ALIGN + _SC_WIN
    k_src = glob_k.transpose(0, 2, 1, 3)
    v_src = glob_v.transpose(0, 2, 1, 3)
    if t_kv_pad > t_len:
        k_src = jnp.pad(k_src, ((0, 0), (0, 0), (0, t_kv_pad - t_len), (0, 0)))
        v_src = jnp.pad(v_src, ((0, 0), (0, 0), (0, t_kv_pad - t_len), (0, 0)))
    ks_src = glob_ksc.transpose(0, 2, 1)
    vs_src = glob_vsc.transpose(0, 2, 1)
    if t_sc_pad > t_len:
        ks_src = jnp.pad(ks_src, ((0, 0), (0, 0), (0, t_sc_pad - t_len)))
        vs_src = jnp.pad(vs_src, ((0, 0), (0, 0), (0, t_sc_pad - t_len)))

    def _kfn(
        meta_s, bt_s,
        k_src_hbm, v_src_hbm, ks_src_hbm, vs_src_hbm,
        _kp_in, _vp_in, _ks_in, _vs_in,
        kp_out, vp_out, ks_out, vs_out,
        k_win, v_win, ks_win, vs_win,
        k_dst, v_dst, ks_pg, vs_pg,
        sem,
    ):
        l_idx = pl.program_id(0)
        spos = meta_s[0]
        nv_s = meta_s[1]
        lp0_s = meta_s[2]
        n_pg = meta_s[3]
        p_end = spos + nv_s
        max_j = jnp.int32(t_len - 1)
        k_iota_kv = lax.broadcasted_iota(jnp.int32, (h_kv, _BT, HEAD_DIM), 1)
        k_iota_sc = lax.broadcasted_iota(jnp.int32, (h_kv, _BT), 1)
        sc_rows = lax.broadcasted_iota(jnp.int32, (h_kv, 8, _BT), 1)

        def _load_kv_sc(j_start: jax.Array):
            j_c = jnp.clip(j_start, jnp.int32(0), max_j)
            a_kv = j_c // jnp.int32(_I8_ALIGN)
            rem_kv = j_c & jnp.int32(_I8_ALIGN - 1)
            a_sc = j_c // jnp.int32(_SC_ALIGN)
            rem_sc = j_c & jnp.int32(_SC_ALIGN - 1)

            c0 = pltpu.make_async_copy(k_src_hbm.at[l_idx, :, pl.ds(a_kv * jnp.int32(_I8_ALIGN), _I8_WIN), :], k_win, sem.at[0])
            c1 = pltpu.make_async_copy(v_src_hbm.at[l_idx, :, pl.ds(a_kv * jnp.int32(_I8_ALIGN), _I8_WIN), :], v_win, sem.at[1])
            c2 = pltpu.make_async_copy(ks_src_hbm.at[l_idx, :, pl.ds(a_sc * jnp.int32(_SC_ALIGN), _SC_WIN)], ks_win, sem.at[2])
            c3 = pltpu.make_async_copy(vs_src_hbm.at[l_idx, :, pl.ds(a_sc * jnp.int32(_SC_ALIGN), _SC_WIN)], vs_win, sem.at[3])
            c0.start()
            c1.start()
            c2.start()
            c3.start()
            c0.wait()
            c1.wait()
            c2.wait()
            c3.wait()

            k_128 = _barrel_roll(k_win[...].astype(jnp.int32), rem_kv, axis=1, max_bits=5, sign=-1)[:, :_BT, :]
            v_128 = _barrel_roll(v_win[...].astype(jnp.int32), rem_kv, axis=1, max_bits=5, sign=-1)[:, :_BT, :]
            ks_128 = _barrel_roll(ks_win[...].astype(jnp.float32), rem_sc, axis=1, max_bits=7, sign=-1)[:, :_BT]
            vs_128 = _barrel_roll(vs_win[...].astype(jnp.float32), rem_sc, axis=1, max_bits=7, sign=-1)[:, :_BT]
            return k_128, v_128, ks_128, vs_128

        def _page_step(pg_off, _):
            lp = lp0_s + pg_off
            lp_clamped = jnp.clip(lp, jnp.int32(0), jnp.int32(max_pages - 1))
            pg = bt_s[lp_clamped]
            page_ok = (pg >= jnp.int32(0)) & (pg < jnp.int32(num_pages))

            @pl.when(page_ok)
            def _do_page():
                p_page0 = lp * jnp.int32(page_size)
                page_all_valid = (p_page0 >= spos) & ((p_page0 + jnp.int32(page_size)) <= p_end)

                @pl.when(page_all_valid)
                def _zero_sc_pg():
                    ks_pg[...] = jnp.zeros((h_kv, 8, _BT), dtype=k_scales.dtype)
                    vs_pg[...] = jnp.zeros((h_kv, 8, _BT), dtype=v_scales.dtype)

                @pl.when(~page_all_valid)
                def _read_sc_pg():
                    rk = pltpu.make_async_copy(ks_out.at[l_idx, pg], ks_pg, sem.at[6])
                    rv = pltpu.make_async_copy(vs_out.at[l_idx, pg], vs_pg, sem.at[7])
                    rk.start()
                    rv.start()
                    rk.wait()
                    rv.wait()

                for b in range(8):
                    p_tile0 = p_page0 + jnp.int32(b * _BT)
                    tile_has_any = ((p_tile0 + jnp.int32(_BT)) > spos) & (p_tile0 < p_end)

                    @pl.when(tile_has_any)
                    def _do_tile(b=b, p_tile0=p_tile0):
                        tile_all_valid = (p_tile0 >= spos) & ((p_tile0 + jnp.int32(_BT)) <= p_end)
                        need_rshift = p_tile0 < spos
                        j_start = jnp.where(need_rshift, jnp.int32(0), p_tile0 - spos)
                        k_new, v_new, ks_new, vs_new = _load_kv_sc(j_start)
                        rshift = jnp.where(need_rshift, spos - p_tile0, jnp.int32(0))
                        k_new = _barrel_roll(k_new, rshift, axis=1, max_bits=7, sign=1)
                        v_new = _barrel_roll(v_new, rshift, axis=1, max_bits=7, sign=1)
                        ks_new = _barrel_roll(ks_new, rshift, axis=1, max_bits=7, sign=1)
                        vs_new = _barrel_roll(vs_new, rshift, axis=1, max_bits=7, sign=1)

                        @pl.when(tile_all_valid)
                        def _set_full_kv():
                            k_dst[...] = k_new.astype(k_pages.dtype)
                            v_dst[...] = v_new.astype(v_pages.dtype)

                        @pl.when(~tile_all_valid)
                        def _rmw_kv():
                            rk = pltpu.make_async_copy(kp_out.at[l_idx, pg, :, pl.ds(b * _BT, _BT), :], k_dst, sem.at[4])
                            rv = pltpu.make_async_copy(vp_out.at[l_idx, pg, :, pl.ds(b * _BT, _BT), :], v_dst, sem.at[5])
                            rk.start()
                            rv.start()
                            rk.wait()
                            rv.wait()
                            p_kv = p_tile0 + k_iota_kv
                            v_mask_kv = (p_kv >= spos) & (p_kv < p_end)
                            k_dst[...] = jnp.where(v_mask_kv, k_new, k_dst[...].astype(jnp.int32)).astype(k_pages.dtype)
                            v_dst[...] = jnp.where(v_mask_kv, v_new, v_dst[...].astype(jnp.int32)).astype(v_pages.dtype)

                        wk = pltpu.make_async_copy(k_dst, kp_out.at[l_idx, pg, :, pl.ds(b * _BT, _BT), :], sem.at[4])
                        wv = pltpu.make_async_copy(v_dst, vp_out.at[l_idx, pg, :, pl.ds(b * _BT, _BT), :], sem.at[5])
                        wk.start()
                        wv.start()
                        wk.wait()
                        wv.wait()

                        p_sc = p_tile0 + k_iota_sc
                        v_mask_sc = tile_all_valid | ((p_sc >= spos) & (p_sc < p_end))
                        row_hit = (sc_rows == jnp.int32(b)) & v_mask_sc[:, None, :]
                        ks_pg[...] = jnp.where(row_hit, ks_new[:, None, :], ks_pg[...].astype(jnp.float32)).astype(k_scales.dtype)
                        vs_pg[...] = jnp.where(row_hit, vs_new[:, None, :], vs_pg[...].astype(jnp.float32)).astype(v_scales.dtype)

                wks = pltpu.make_async_copy(ks_pg, ks_out.at[l_idx, pg], sem.at[6])
                wvs = pltpu.make_async_copy(vs_pg, vs_out.at[l_idx, pg], sem.at[7])
                wks.start()
                wvs.start()
                wks.wait()
                wvs.wait()

        lax.fori_loop(0, n_pg, _page_step, None)

    return pl.pallas_call(
        _kfn,
        name="mini_prefill_global_kv_update",
        out_shape=[
            jax.ShapeDtypeStruct(k_pages.shape, k_pages.dtype),
            jax.ShapeDtypeStruct(v_pages.shape, v_pages.dtype),
            jax.ShapeDtypeStruct(k_scales.shape, k_scales.dtype),
            jax.ShapeDtypeStruct(v_scales.shape, v_scales.dtype),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(n_layers,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 8,
            out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 4,
            scratch_shapes=[
                pltpu.VMEM((h_kv, _I8_WIN, HEAD_DIM), k_pages.dtype),
                pltpu.VMEM((h_kv, _I8_WIN, HEAD_DIM), v_pages.dtype),
                pltpu.VMEM((h_kv, _SC_WIN), k_scales.dtype),
                pltpu.VMEM((h_kv, _SC_WIN), v_scales.dtype),
                pltpu.VMEM((h_kv, _BT, HEAD_DIM), k_pages.dtype),
                pltpu.VMEM((h_kv, _BT, HEAD_DIM), v_pages.dtype),
                pltpu.VMEM((h_kv, 8, _BT), k_scales.dtype),
                pltpu.VMEM((h_kv, 8, _BT), v_scales.dtype),
                pltpu.SemaphoreType.DMA((8,)),
            ],
        ),
        input_output_aliases={6: 0, 7: 1, 8: 2, 9: 3},
        compiler_params=_mosaic_cparams(("parallel",)),
        cost_estimate=pl.CostEstimate(
            flops=0,
            transcendentals=0,
            bytes_accessed=n_layers * 2 * h_kv * t_len * (HEAD_DIM * 2 + 4),
        ),
    )(meta_i32, bt_i32, k_src, v_src, ks_src, vs_src, k_pages, v_pages, k_scales, v_scales)
