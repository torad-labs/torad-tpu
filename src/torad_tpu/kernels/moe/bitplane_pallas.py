# cython: annotation_typing=False
"""High-Throughput Dual-TC Pipelined/Deduped W3A8 MoE Pallas Kernels for Cloud TPU v5p-8.

Closes both speed gaps measured on live v5p-8 silicon against production `moe_w4a8.py`:
  - **Decode & Speculative Verify (`1 <= n_tok <= 256`)** — `w3a8_moe_tp4_dedup_in_vmem_pallas`:
      Mirrors `w4a8_moe_tp4_dedup_in_vmem_pallas` (`0.498 ms/layer` on v5p) with:
        1. Dual-TC `grid=(2,)` (`dimension_semantics=("parallel",)`) splitting deduplicated active
           cold experts evenly across both TensorCores.
        2. 4-Deep (`st + 2`) Dual-Slot Async HBM -> VMEM Weight DMA Pipeline (`_start_gu`/`_start_dn`
           + `_wait_gu`/`_wait_dn`), reading 25% LESS HBM3 weight traffic per cold expert than W4A8.
        3. Zero-loop vectorized single-key XLA CSR construction + native `bm=8` (`T<=128`) /
           `bm=16` (`T<=256`) sublane tiling + spill-free `256`-col K-streaming + direct
           `w_gus_ref[g : g + 1, :]` scale loads (eliminating all 72x `broadcasted_iota` masks).
        4. Branchless active-block 2-way BF16 split scatter into VMEM output accumulators.

  - **Large Chunked Prefill (`n_tok > 256`, e.g., `512..2048`)** — `w3a8_moe_tp4_prefill_pipelined_pallas`:
      Dual-TC `grid=(2,)` + 2-slot async HBM -> VMEM expert-run DMA pipeline (`st + 2`) over
      deduplicated expert runs (`fast_pack_tp4_tiles_with_inv`) with:
        1. Exact uncapped cold-tile budget `choose_w3_cold_max_tiles(n_tok, k_top, e_cold, tile_rows)`
           so legal `T = 2048` prefills NEVER silently drop cold expert routes (fixes Astra #1).
        2. All-hot fast skip (`my_runs == 0`) avoiding wasted weight DMAs & tile zero-writes
           (fixes Astra #25).
        3. Spill-free `256`-col K-streaming + direct `w_gus_ref[g : g + 1, :]` scale loads.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from torad_tpu.kernels.moe.w3_layout import (
    W3_GROUP_SIZE,
    W3_INV_SQRT_64,
    W3A8TP4ColdExpertWeights,
    _vmem_block_fwht_64_bf16,
    block_fwht_64_last,
    choose_w3_cold_max_tiles,
    get_h64_sign_bf16,
    unpack_w3_bitplane_block64_i8,
)
from torad_tpu.kernels.moe.w3_reference import w3a8_moe_tp4_ref
from torad_tpu.kernels.moe.w4a8_layout import (
    _choose_tp4_tile_rows,
    choose_moe_max_tiles,
    dynamic_quantize_activations_i8,
    fast_pack_tp4_tiles_with_inv,
)
from torad_tpu.kernels.moe.w4a8_pallas import (
    _fused_interpret_mesh_ctx,
    _is_tpu_interpret_mode,
    _tp4_quantize_vmem_i8,
    _tp4_situ_from_packed_gu,
)
from torad_tpu.kernels.moe.w4a8_reference import situ_activation
from torad_tpu.models.inkling2_small.config import MLP_GATE_SOFTCAP, MLP_UP_SOFTCAP


def _tp4_accum_gu_w3a8_streamed(
    sub_x_i8_vmem: Any,   # (bm, K) int8 in VMEM
    w_gu_u8_ref: Any,     # (3*K//8, two_i) uint8 in VMEM
    w_gus_ref: Any,       # (pad8(K//64), two_i) bf16 in VMEM
    *,
    bm: int,
    two_i: int,
    k_dim: int,
    x_gu_slice: int,
) -> jax.Array:
    """Spill-free W3A8 Gate+Up dot streaming `x_gu_slice` VMEM slices + direct scale loads."""
    acc_gu = jnp.zeros((bm, two_i), dtype=jnp.float32)
    n_slices = k_dim // x_gu_slice
    groups_per_slice = x_gu_slice // W3_GROUP_SIZE
    for s in range(n_slices):
        col_off = s * x_gu_slice
        x_slice = sub_x_i8_vmem[:, pl.ds(col_off, x_gu_slice)]
        for g_loc in range(groups_per_slice):
            g_glob = s * groups_per_slice + g_loc
            p_g = w_gu_u8_ref[pl.ds(g_glob * 24, 24), :]  # (24, two_i) uint8
            w_g = unpack_w3_bitplane_block64_i8(p_g)      # (64, two_i) int8
            d_gu = jax.lax.dot(
                x_slice[:, g_loc * W3_GROUP_SIZE : (g_loc + 1) * W3_GROUP_SIZE],
                w_g,
                preferred_element_type=jnp.int32,
            ).astype(jnp.float32)
            ws = w_gus_ref[g_glob : g_glob + 1, :].astype(jnp.float32)
            acc_gu = acc_gu + d_gu * ws
    return acc_gu


def _tp4_accum_dn_w3a8_chunk(
    hi8: jax.Array,       # (bm, I_loc) int8 in VREG
    w_dn_u8_ref: Any,     # (3*I_loc//8, D) uint8 in VMEM
    w_dns_ref: Any,       # (pad8(I_loc//64), D) bf16 in VMEM
    *,
    bm: int,
    col_start: int,
    col_width: int,
    n_groups_i: int,
) -> jax.Array:
    """Straight-line unrolled W3A8 Down projection for output slice `[col_start : col_start + col_width]`."""
    dn_acc = jnp.zeros((bm, col_width), dtype=jnp.float32)
    for g in range(n_groups_i):
        p_g = w_dn_u8_ref[pl.ds(g * 24, 24), pl.ds(col_start, col_width)]  # (24, col_width) uint8
        w_g = unpack_w3_bitplane_block64_i8(p_g)                           # (64, col_width) int8
        d_dn = jax.lax.dot(
            hi8[:, g * W3_GROUP_SIZE : (g + 1) * W3_GROUP_SIZE],
            w_g,
            preferred_element_type=jnp.int32,
        ).astype(jnp.float32)
        ws = w_dns_ref[g : g + 1, pl.ds(col_start, col_width)].astype(jnp.float32)
        dn_acc = dn_acc + d_dn * ws
    return dn_acc


# ---------------------------------------------------------------------------
# 1. Dual-TC 4-Deep Async-DMA Dedup-in-VMEM W3A8 Kernel (Decode & Verify: 1 <= T <= 256)
# ---------------------------------------------------------------------------
def w3a8_moe_tp4_dedup_in_vmem_pallas(
    x_bf16: jax.Array,               # (n_tok, K) bf16, 1 <= n_tok <= 256
    topk_ids: jax.Array,             # (n_tok, K_top) int32 (cold IDs [0..E_cold-1] or -1)
    topk_weights: jax.Array,         # (n_tok, K_top) f32/bf16
    weights: W3A8TP4ColdExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    interpret: bool = False,
) -> jax.Array:
    """Dual-TC 4-deep async-DMA deduplicated W3A8 TP=4 MoE kernel for `1 <= n_tok <= 256`."""
    is_4d = weights.w_gu_u8.ndim == 4
    w_gu_u8, w_gu_sc, w_dn_u8, w_dn_sc = weights
    e_cold = int(w_gu_u8.shape[1] if is_4d else w_gu_u8.shape[0])
    k_gu_packed = int(w_gu_u8.shape[-2])
    two_i = int(w_gu_u8.shape[-1])
    k_dn_packed = int(w_dn_u8.shape[-2])
    d_dim = int(w_dn_u8.shape[-1])
    k_dim = (k_gu_packed // 24) * W3_GROUP_SIZE
    i_loc = two_i // 2
    n_groups_i = i_loc // W3_GROUP_SIZE
    gu_sc_rows = int(w_gu_sc.shape[-2])
    dn_sc_rows = int(w_dn_sc.shape[-2])
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols

    n_tok = int(x_bf16.shape[0])
    if n_tok < 1 or n_tok > 256:
        raise ValueError(f"w3a8_moe_tp4_dedup_in_vmem_pallas expects 1 <= n_tok <= 256, got {n_tok}")
    k_top = int(topk_ids.shape[1])
    n_routes = n_tok * k_top
    if n_routes == 0 or e_cold == 0:
        return jnp.zeros((n_tok, d_dim), dtype=jnp.bfloat16)

    pallas_ok = (
        (k_dim % 128 == 0)
        and (k_gu_packed % 24 == 0)
        and (i_loc % W3_GROUP_SIZE == 0)
        and (k_dn_packed % 24 == 0)
        and (two_i % 128 == 0)
        and (d_dim % 128 == 0)
        and (tail_cols in (0, 64))
        and (gu_sc_rows % 8 == 0)
        and (dn_sc_rows % 8 == 0)
    )
    if not pallas_ok:
        return w3a8_moe_tp4_ref(
            x_bf16,
            topk_ids,
            topk_weights,
            weights,
            layer_idx=layer_idx,
            axis_name=axis_name,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )

    m_routes = max(1, n_routes)
    k_is_pow2 = (k_top & (k_top - 1)) == 0
    k_shift = k_top.bit_length() - 1

    if n_tok <= 128:
        bm, bm_shift, b_t, bt_shift = 8, 3, 8, 3
        t_pad = ((n_tok + 7) // 8) * 8
        n_t_blks = t_pad // 8
        g_blk0 = max(64, ((n_tok + 31) // 32) * 32)
        g_blk1 = 0
        g_pad = g_blk0
        n_g_blks = 1
    else:
        bm, bm_shift, b_t, bt_shift = 16, 4, 16, 4
        t_pad = ((n_tok + 15) // 16) * 16
        n_t_blks = t_pad // 16
        g_blk0 = 128
        g_blk1 = max(64, ((n_tok - 128 + 31) // 32) * 32)
        g_pad = 128 + g_blk1
        n_g_blks = 2

    # 1. Online Block-64 Hadamard rotation on token input + per-token INT8 quantization
    x_rot = block_fwht_64_last(x_bf16.astype(jnp.bfloat16), dtype=jnp.bfloat16)
    x_i8, x_sc = dynamic_quantize_activations_i8(x_rot)
    x_i8_pad = jnp.pad(x_i8, ((0, g_pad - n_tok), (0, 0))) if g_pad > n_tok else x_i8
    x_sc_f32 = x_sc.astype(jnp.float32)
    x_sc_pad = jnp.pad(x_sc_f32, (0, g_pad - n_tok)) if g_pad > n_tok else x_sc_f32

    # 2. Vectorized single-key XLA CSR construction (`sort_key = (flat_eid << 16) | route_idx`)
    raw_ids_flat = topk_ids.astype(jnp.int32).reshape(-1)
    raw_rw_flat = topk_weights.astype(jnp.float32).reshape(-1)
    valid_r = (
        (raw_ids_flat >= jnp.int32(0))
        & (raw_ids_flat < jnp.int32(e_cold))
        & (raw_rw_flat > jnp.float32(0.0))
    )
    flat_eid = jnp.where(valid_r, raw_ids_flat, jnp.int32(e_cold))
    flat_rw = jnp.where(valid_r, raw_rw_flat, jnp.float32(0.0))
    route_idx = jnp.arange(m_routes, dtype=jnp.int32)
    sort_key = (flat_eid << jnp.int32(16)) | route_idx

    sorted_key, sorted_rw = jax.lax.sort(
        [sort_key, flat_rw], dimension=0, is_stable=False, num_keys=1
    )
    sorted_eid = sorted_key >> jnp.int32(16)
    sorted_ridx = sorted_key & jnp.int32(0xFFFF)
    sorted_tok_raw = (
        (sorted_ridx >> jnp.int32(k_shift))
        if k_is_pow2
        else jax.lax.div(sorted_ridx, jnp.int32(k_top))
    )
    is_valid_s = sorted_eid < jnp.int32(e_cold)
    sorted_tok = jnp.where(is_valid_s, sorted_tok_raw, jnp.int32(-1))

    max_uniq = max(2, ((min(m_routes, e_cold) + 1) // 2) * 2)
    total_valid = jnp.sum(is_valid_s.astype(jnp.int32))
    is_new = is_valid_s & jnp.concatenate(
        [jnp.ones((1,), dtype=jnp.bool_), sorted_eid[1:] != sorted_eid[:-1]],
        axis=0,
    )
    u_pos = jnp.cumsum(is_new.astype(jnp.int32)) - jnp.int32(1)
    n_uniq = jnp.sum(is_new.astype(jnp.int32))

    exp_buf = (
        jnp.zeros((max_uniq + 1,), dtype=jnp.int32)
        .at[jnp.where(is_new, u_pos, jnp.int32(max_uniq))]
        .set(jnp.where(is_new, sorted_eid, jnp.int32(0)))
    )
    u_exp = exp_buf[:max_uniq]
    start_init = jnp.broadcast_to(total_valid, (max_uniq + 2,))
    start_buf = start_init.at[
        jnp.where(is_new, u_pos, jnp.int32(max_uniq + 1))
    ].set(route_idx)
    u_start = start_buf[:max_uniq]
    u_cnt = start_buf[1 : max_uniq + 1] - u_start

    eff_l = (
        jnp.int32(0)
        if layer_idx is None
        else jnp.asarray(layer_idx, dtype=jnp.int32).reshape(())
    )
    meta = jnp.stack([eff_l, n_uniq], axis=0)
    h64_bf16 = get_h64_sign_bf16()

    # 3. Spill-free tile widths matching TPU v5p 64-VREG register file
    if bm == 8:
        x_bn_candidates = [1536, 1152, 768, 512, 384, 256, 128]
        dn_candidates = [1152, 768, 512, 384, 256, 128]
    else:
        x_bn_candidates = [768, 512, 384, 256, 128]
        dn_candidates = [768, 1152, 512, 384, 256, 128]

    x_bn = next((c for c in x_bn_candidates if k_dim % c == 0), k_dim)
    n_x_chunks = k_dim // x_bn
    x_gu_slice = next((c for c in (256, 128) if k_dim % c == 0), k_dim)
    dn_sub = next((c for c in dn_candidates if d_dim % c == 0), d_dim)
    n_dn_sub = d_dim // dn_sub

    est_uniq = max(1, min(e_cold, m_routes))
    est_rows = max(est_uniq, (m_routes + bm - 1) // bm) * bm
    expert_bytes = (
        (k_gu_packed * two_i)
        + (gu_sc_rows * two_i * 2)
        + (k_dn_packed * d_dim)
        + (dn_sc_rows * d_dim * 2)
    )
    cost_est = pl.CostEstimate(
        flops=2 * est_rows * (g_pad * k_dim + k_dim * two_i + i_loc * d_dim + 2 * b_t * d_dim),
        transcendentals=3 * est_rows * i_loc,
        bytes_accessed=est_uniq * expert_bytes + (g_pad * k_dim) + (2 * t_pad * d_dim * 4),
    )

    is_interp = bool(interpret) or _is_tpu_interpret_mode(False)

    def _kfn_w3_dedup_in_vmem(
        u_exp_s,
        u_start_s,
        u_cnt_s,
        sorted_tok_s,
        sorted_rw_s,
        x_sc_s,
        meta_s,
        xr_i8,
        h64_ref,
        w_gu_hbm,
        w_gus_hbm,
        w_dn_hbm,
        w_dns_hbm,
        orf,
        gu_w_vmem,
        gu_s_vmem,
        dn_w_vmem,
        dn_s_vmem,
        sub_x_i8_vmem,
        y_hilo_vmem,
        acc_out_vmem,
        act_tb_s,
        sem_gu_w,
        sem_gu_s,
        sem_dn_w,
        sem_dn_s,
    ):
        tc = pl.program_id(0)
        l_idx = meta_s[0]
        n_uniq_v = meta_s[1]
        my_steps = (n_uniq_v + jnp.int32(1) - tc) >> jnp.int32(1)
        h64_v = h64_ref[...]

        def _gu_src(eid):
            if is_4d:
                return w_gu_hbm.at[l_idx, eid], w_gus_hbm.at[l_idx, eid]
            return w_gu_hbm.at[eid], w_gus_hbm.at[eid]

        def _dn_src(eid):
            if is_4d:
                return w_dn_hbm.at[l_idx, eid], w_dns_hbm.at[l_idx, eid]
            return w_dn_hbm.at[eid], w_dns_hbm.at[eid]

        def _start_gu(slot, eid):
            ws, ss = _gu_src(eid)
            pltpu.make_async_copy(ws, gu_w_vmem.at[slot], sem_gu_w.at[slot]).start()
            pltpu.make_async_copy(ss, gu_s_vmem.at[slot], sem_gu_s.at[slot]).start()

        def _wait_gu(slot, eid):
            ws, ss = _gu_src(eid)
            pltpu.make_async_copy(ws, gu_w_vmem.at[slot], sem_gu_w.at[slot]).wait()
            pltpu.make_async_copy(ss, gu_s_vmem.at[slot], sem_gu_s.at[slot]).wait()

        def _start_dn(slot, eid):
            ws, ss = _dn_src(eid)
            pltpu.make_async_copy(ws, dn_w_vmem.at[slot], sem_dn_w.at[slot]).start()
            pltpu.make_async_copy(ss, dn_s_vmem.at[slot], sem_dn_s.at[slot]).start()

        def _wait_dn(slot, eid):
            ws, ss = _dn_src(eid)
            pltpu.make_async_copy(ws, dn_w_vmem.at[slot], sem_dn_w.at[slot]).wait()
            pltpu.make_async_copy(ss, dn_s_vmem.at[slot], sem_dn_s.at[slot]).wait()

        @pl.when(my_steps > jnp.int32(0))
        def _run_active():
            eid0 = u_exp_s[tc]
            _start_gu(0, eid0)
            _start_dn(0, eid0)

            @pl.when(my_steps > jnp.int32(1))
            def _pref_step1():
                eid1 = u_exp_s[jnp.int32(2) + tc]
                _start_gu(1, eid1)
                _start_dn(1, eid1)

            def _zero_tb(tb, _):
                z_blk = jnp.zeros((b_t, dn_sub), dtype=jnp.float32)
                for sub in range(n_dn_sub):
                    acc_out_vmem[tb, :, pl.ds(sub * dn_sub, dn_sub)] = z_blk
                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_t_blks), _zero_tb, None)

            def _step_body(st, _):
                u_idx = st * jnp.int32(2) + tc
                eid = u_exp_s[u_idx]
                e_start = u_start_s[u_idx]
                e_cnt = u_cnt_s[u_idx]
                n_subtiles = jnp.maximum(
                    (e_cnt + jnp.int32(bm - 1)) >> jnp.int32(bm_shift),
                    jnp.int32(1),
                )
                sl = st & jnp.int32(1)
                has_next2 = (st + jnp.int32(2)) < my_steps
                next2_u = jnp.minimum(
                    (st + jnp.int32(2)) * jnp.int32(2) + tc,
                    jnp.int32(max_uniq - 1),
                )

                _wait_gu(sl, eid)

                def _subtile_body(sub_idx, _):
                    row_off = sub_idx << jnp.int32(bm_shift)
                    base = e_start + row_off
                    rem_cnt = e_cnt - row_off
                    is_last_sub = sub_idx == (n_subtiles - jnp.int32(1))

                    tok_list = []
                    rw_list = []
                    xsc_list = []
                    blk_mask = jnp.int32(0)
                    n_act_tb = jnp.int32(0)
                    for r in range(bm):
                        in_c = jnp.int32(r) < rem_cnt
                        r_idx = jnp.where(in_c, base + jnp.int32(r), jnp.int32(0))
                        tok_raw = sorted_tok_s[r_idx]
                        tok_valid = in_c & (tok_raw >= jnp.int32(0))
                        tok_r = jnp.where(tok_valid, tok_raw, jnp.int32(-1))
                        tok_safe = jnp.where(tok_valid, tok_raw, jnp.int32(0))
                        rw_r = jnp.where(tok_valid, sorted_rw_s[r_idx], jnp.float32(0.0))
                        xsc_r = jnp.where(tok_valid, x_sc_s[tok_safe], jnp.float32(0.0))

                        tb_r = tok_safe >> jnp.int32(bt_shift)
                        bit = jnp.where(tok_valid, jnp.int32(1) << tb_r, jnp.int32(0))
                        is_new_tb = tok_valid & ((blk_mask & bit) == jnp.int32(0))
                        dst_tb = jnp.where(is_new_tb, n_act_tb, jnp.int32(bm))
                        act_tb_s[dst_tb] = tb_r
                        n_act_tb = n_act_tb + jnp.where(is_new_tb, jnp.int32(1), jnp.int32(0))
                        blk_mask = blk_mask | bit

                        tok_list.append(tok_r)
                        rw_list.append(rw_r)
                        xsc_list.append(xsc_r)

                    tok_vec_1d = jnp.stack(tok_list, axis=0)
                    tok_col_2d = tok_vec_1d[:, None]
                    tok_vec_2x = jnp.stack(tok_list + tok_list, axis=0)
                    tok_row_2x = jnp.broadcast_to(tok_vec_2x[None, :], (b_t, 2 * bm))
                    row_xsc = jnp.stack(xsc_list, axis=0)[:, None]
                    row_rw = jnp.stack(rw_list, axis=0)[:, None]

                    # Gather `(bm, k_dim)` INT8 rows from `xr_i8` via INT8 MXU one-hot matmul
                    g_blk_0 = jnp.where(
                        tok_col_2d == jax.lax.broadcasted_iota(jnp.int32, (bm, g_blk0), 1),
                        jnp.int32(1),
                        jnp.int32(0),
                    ).astype(jnp.int8)
                    if n_g_blks == 2:
                        g_blk_1 = jnp.where(
                            tok_col_2d
                            == (jnp.int32(128) + jax.lax.broadcasted_iota(jnp.int32, (bm, g_blk1), 1)),
                            jnp.int32(1),
                            jnp.int32(0),
                        ).astype(jnp.int8)

                    for xc in range(n_x_chunks):
                        xc0 = xc * x_bn
                        if n_g_blks == 1:
                            acc_x = jax.lax.dot(
                                g_blk_0,
                                xr_i8[:, pl.ds(xc0, x_bn)],
                                preferred_element_type=jnp.int32,
                            )
                        else:
                            acc_x = jax.lax.dot(
                                g_blk_0,
                                xr_i8[pl.ds(0, 128), pl.ds(xc0, x_bn)],
                                preferred_element_type=jnp.int32,
                            ) + jax.lax.dot(
                                g_blk_1,
                                xr_i8[pl.ds(128, g_blk1), pl.ds(xc0, x_bn)],
                                preferred_element_type=jnp.int32,
                            )
                        sub_x_i8_vmem[:, pl.ds(xc0, x_bn)] = acc_x.astype(jnp.int8)

                    # Spill-free W3A8 Gate+Up streaming
                    acc_gu = _tp4_accum_gu_w3a8_streamed(
                        sub_x_i8_vmem,
                        gu_w_vmem.at[sl],
                        gu_s_vmem.at[sl],
                        bm=bm,
                        two_i=two_i,
                        k_dim=k_dim,
                        x_gu_slice=x_gu_slice,
                    )

                    hf = _tp4_situ_from_packed_gu(
                        acc_gu * row_xsc,
                        bm=bm,
                        main_cols=main_cols,
                        tail_cols=tail_cols,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                    )
                    # Release `gu_w_vmem.at[sl]` immediately to start `GU[st + 2]` HBM -> VMEM DMA
                    @pl.when(is_last_sub & has_next2)
                    def _pref_next2_gu():
                        _start_gu(sl, u_exp_s[next2_u])

                    hf_rot = _vmem_block_fwht_64_bf16(hf, h64_v, n_groups_i=n_groups_i)
                    hi8, hsc = _tp4_quantize_vmem_i8(hf_rot)
                    srw = hsc * row_rw

                    @pl.when(sub_idx == jnp.int32(0))
                    def _wait_dn_once():
                        _wait_dn(sl, eid)

                    for sub in range(n_dn_sub):
                        c0 = sub * dn_sub
                        y_sub = (
                            _tp4_accum_dn_w3a8_chunk(
                                hi8,
                                dn_w_vmem.at[sl],
                                dn_s_vmem.at[sl],
                                bm=bm,
                                col_start=c0,
                                col_width=dn_sub,
                                n_groups_i=n_groups_i,
                            )
                            * srw
                        )
                        y_hi = y_sub.astype(jnp.bfloat16)
                        y_lo = (y_sub - y_hi.astype(jnp.float32)).astype(jnp.bfloat16)
                        y_hilo_vmem[:, pl.ds(c0, dn_sub)] = jnp.concatenate([y_hi, y_lo], axis=0)

                    @pl.when(is_last_sub & has_next2)
                    def _pref_next2_dn():
                        _start_dn(sl, u_exp_s[next2_u])

                    # Fused 2-way BF16 split scatter in ONE MXU dot per `dn_sub` (matches moe_w4a8.py & avoids 8x8 i1 relayout!)
                    def _scatter_active_tb(act_i, _):
                        tb = act_tb_s[act_i]
                        t0 = tb << jnp.int32(bt_shift)
                        s_bf16_2x = jnp.where(
                            (t0 + jax.lax.broadcasted_iota(jnp.int32, (b_t, 2 * bm), 0)) == tok_row_2x,
                            jnp.float32(1.0),
                            jnp.float32(0.0),
                        ).astype(jnp.bfloat16)
                        for sub in range(n_dn_sub):
                            c0 = sub * dn_sub
                            delta = jax.lax.dot(
                                s_bf16_2x,
                                y_hilo_vmem[:, pl.ds(c0, dn_sub)],
                                preferred_element_type=jnp.float32,
                            )
                            acc_out_vmem[tb, :, pl.ds(c0, dn_sub)] = (
                                acc_out_vmem[tb, :, pl.ds(c0, dn_sub)] + delta
                            )
                        return None

                    jax.lax.fori_loop(jnp.int32(0), n_act_tb, _scatter_active_tb, None)
                    return None

                jax.lax.fori_loop(jnp.int32(0), n_subtiles, _subtile_body, None)
                return None

            jax.lax.fori_loop(jnp.int32(0), my_steps, _step_body, None)

            def _flush_tb(tb, _):
                for sub in range(n_dn_sub):
                    c0 = sub * dn_sub
                    orf[0, tb, :, pl.ds(c0, dn_sub)] = acc_out_vmem[tb, :, pl.ds(c0, dn_sub)]
                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_t_blks), _flush_tb, None)

        @pl.when(my_steps == jnp.int32(0))
        def _run_empty():
            def _empty_tb(tb, _):
                z_out = jnp.zeros((b_t, dn_sub), dtype=jnp.float32)
                for sub in range(n_dn_sub):
                    orf[0, tb, :, pl.ds(sub * dn_sub, dn_sub)] = z_out
                return None

            jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_t_blks), _empty_tb, None)

    cparams_kw: dict[str, Any] = {
        "dimension_semantics": ("parallel",),
        "disable_bounds_checks": (not is_interp),
    }
    if not is_interp:
        cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

    with _fused_interpret_mesh_ctx():
        y2_4d = pl.pallas_call(
            _kfn_w3_dedup_in_vmem,
            out_shape=jax.ShapeDtypeStruct((2, n_t_blks, b_t, d_dim), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=7,
                grid=(2,),
                in_specs=[
                    pl.BlockSpec((g_pad, k_dim), lambda tc, *_: (0, 0)),
                    pl.BlockSpec((64, 64), lambda tc, *_: (0, 0)),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec((1, n_t_blks, b_t, d_dim), lambda tc, *_: (tc, 0, 0, 0)),
                scratch_shapes=[
                    pltpu.VMEM((2, k_gu_packed, two_i), jnp.uint8),
                    pltpu.VMEM((2, gu_sc_rows, two_i), w_gu_sc.dtype),
                    pltpu.VMEM((2, k_dn_packed, d_dim), jnp.uint8),
                    pltpu.VMEM((2, dn_sc_rows, d_dim), w_dn_sc.dtype),
                    pltpu.VMEM((bm, k_dim), jnp.int8),
                    pltpu.VMEM((2 * bm, d_dim), jnp.bfloat16),
                    pltpu.VMEM((n_t_blks, b_t, d_dim), jnp.float32),
                    pltpu.SMEM((bm + 1,), jnp.int32),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(**cparams_kw),
            cost_estimate=cost_est,
            interpret=is_interp,
            name="inkling2_v5p_w3a8_dedup_in_vmem_tp4",
        )(
            u_exp,
            u_start,
            u_cnt,
            sorted_tok,
            sorted_rw,
            x_sc_pad,
            meta,
            x_i8_pad,
            h64_bf16,
            w_gu_u8,
            w_gu_sc,
            w_dn_u8,
            w_dn_sc,
        )

    y2 = y2_4d.reshape(2, t_pad, d_dim)
    y_out = (y2[0] + y2[1]).astype(jnp.bfloat16)[:n_tok]
    if axis_name is not None:
        return jax.lax.psum(y_out, axis_name=axis_name)
    return y_out


# ---------------------------------------------------------------------------
# 2. Dual-TC 2-Slot Async-DMA Pipelined W3A8 Prefill Kernel (n_tok > 256)
# ---------------------------------------------------------------------------
def w3a8_moe_tp4_prefill_pipelined_pallas(
    x_bf16: jax.Array,               # (n_tok, K) bf16
    topk_ids: jax.Array,             # (n_tok, K_top) int32 (cold IDs [0..E_cold-1] or -1)
    topk_weights: jax.Array,         # (n_tok, K_top) f32/bf16
    weights: W3A8TP4ColdExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    tile_rows: int = 32,
    max_tiles: int | None = None,
    axis_name: str | None = "tp",
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    interpret: bool = False,
) -> jax.Array:
    """Dual-TC async-DMA pipelined W3A8 TP=4 MoE prefill kernel with uncapped cold-tile budget.

    Fixes Astra #1 (uses exact worst-case `choose_w3_cold_max_tiles` so legal `T = 2048` prefills
    never drop cold expert tiles) and Astra #25 (skips all DMA/compute when zero cold routes exist),
    while pipelining `GU[run + 2]` and `DN[run + 2]` across both TensorCores with direct scale reads.
    """
    is_4d = weights.w_gu_u8.ndim == 4
    w_gu_u8, w_gu_sc, w_dn_u8, w_dn_sc = weights
    e_cold = int(w_gu_u8.shape[1] if is_4d else w_gu_u8.shape[0])
    k_gu_packed = int(w_gu_u8.shape[-2])
    two_i = int(w_gu_u8.shape[-1])
    k_dn_packed = int(w_dn_u8.shape[-2])
    d_dim = int(w_dn_u8.shape[-1])
    k_dim = (k_gu_packed // 24) * W3_GROUP_SIZE
    i_loc = two_i // 2
    n_groups_i = i_loc // W3_GROUP_SIZE
    gu_sc_rows = int(w_gu_sc.shape[-2])
    dn_sc_rows = int(w_dn_sc.shape[-2])
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols

    n_tok = int(x_bf16.shape[0])
    k_top = int(topk_ids.shape[1])
    if n_tok == 0 or k_top == 0 or e_cold == 0:
        return jnp.zeros((n_tok, d_dim), dtype=jnp.bfloat16)

    bm = max(8, ((int(tile_rows) + 7) // 8) * 8)
    # Exact safe cold tile capacity (never less than worst-case distribution for this `bm` & `e_cold`!)
    safe_min_tiles = choose_w3_cold_max_tiles(n_tok, k_top, e_cold, tile_rows=bm)
    eff_max_tiles = safe_min_tiles if max_tiles is None else max(int(max_tiles), safe_min_tiles)

    x_rot = block_fwht_64_last(x_bf16.astype(jnp.bfloat16), dtype=jnp.bfloat16)
    x_i8, x_sc = dynamic_quantize_activations_i8(x_rot)

    valid_cold = (topk_ids >= 0) & (topk_ids < e_cold)
    cold_ids = jnp.where(valid_cold, topk_ids.astype(jnp.int32), jnp.int32(-1))
    cold_w = jnp.where(valid_cold, topk_weights.astype(jnp.float32), jnp.float32(0.0))

    (
        tile_x_i8,
        tile_x_sc,
        tile_rw_f32,
        _tile_exp_ids,
        _n_tiles_arr,
        u_eid,
        u_t0,
        u_cnt,
        n_runs_arr,
        tok_slot_idx,
        tok_slot_valid,
    ) = fast_pack_tp4_tiles_with_inv(
        x_i8,
        x_sc,
        cold_ids,
        cold_w,
        n_experts=e_cold,
        max_tiles=eff_max_tiles,
        tile_rows=bm,
    )

    eff_l = (
        jnp.int32(0)
        if layer_idx is None
        else jnp.asarray(layer_idx, dtype=jnp.int32).reshape(())
    )
    meta = jnp.stack([eff_l, jnp.asarray(n_runs_arr, dtype=jnp.int32).reshape(())], axis=0)
    max_runs = int(u_eid.shape[0])
    h64_bf16 = get_h64_sign_bf16()
    tile_x_sc_v = jnp.broadcast_to(tile_x_sc.astype(jnp.float32)[:, :, None], (eff_max_tiles, bm, 128))
    tile_rw_v = jnp.broadcast_to(tile_rw_f32.astype(jnp.float32)[:, :, None], (eff_max_tiles, bm, 128))

    x_gu_slice = next((c for c in (256, 128) if k_dim % c == 0), k_dim)
    dn_sub = next((c for c in (768, 512, 384, 256, 128) if d_dim % c == 0), d_dim)
    n_dn_sub = d_dim // dn_sub

    is_interp = bool(interpret) or _is_tpu_interpret_mode(False)

    def _kfn_w3_prefill_pipelined(
        u_eid_s,
        u_t0_s,
        u_cnt_s,
        meta_s,
        h64_ref,
        tx_hbm,
        txsc_hbm,
        trw_hbm,
        w_gu_hbm,
        w_gus_hbm,
        w_dn_hbm,
        w_dns_hbm,
        out_hbm,
        gu_w_vmem,
        gu_s_vmem,
        dn_w_vmem,
        dn_s_vmem,
        tx_vmem,
        txsc_vmem,
        trw_vmem,
        tout_vmem,
        sem_gu_w,
        sem_gu_s,
        sem_dn_w,
        sem_dn_s,
        sem_tx,
        sem_txsc,
        sem_trw,
        sem_out,
    ):
        tc = pl.program_id(0)
        l_idx = meta_s[0]
        n_runs_v = meta_s[1]
        my_runs = (n_runs_v + jnp.int32(1) - tc) >> jnp.int32(1)
        h64_v = h64_ref[...]

        def _gu_src(eid):
            if is_4d:
                return w_gu_hbm.at[l_idx, eid], w_gus_hbm.at[l_idx, eid]
            return w_gu_hbm.at[eid], w_gus_hbm.at[eid]

        def _dn_src(eid):
            if is_4d:
                return w_dn_hbm.at[l_idx, eid], w_dns_hbm.at[l_idx, eid]
            return w_dn_hbm.at[eid], w_dns_hbm.at[eid]

        def _start_gu(slot, eid):
            ws, ss = _gu_src(eid)
            pltpu.make_async_copy(ws, gu_w_vmem.at[slot], sem_gu_w.at[slot]).start()
            pltpu.make_async_copy(ss, gu_s_vmem.at[slot], sem_gu_s.at[slot]).start()

        def _wait_gu(slot, eid):
            ws, ss = _gu_src(eid)
            pltpu.make_async_copy(ws, gu_w_vmem.at[slot], sem_gu_w.at[slot]).wait()
            pltpu.make_async_copy(ss, gu_s_vmem.at[slot], sem_gu_s.at[slot]).wait()

        def _start_dn(slot, eid):
            ws, ss = _dn_src(eid)
            pltpu.make_async_copy(ws, dn_w_vmem.at[slot], sem_dn_w.at[slot]).start()
            pltpu.make_async_copy(ss, dn_s_vmem.at[slot], sem_dn_s.at[slot]).start()

        def _wait_dn(slot, eid):
            ws, ss = _dn_src(eid)
            pltpu.make_async_copy(ws, dn_w_vmem.at[slot], sem_dn_w.at[slot]).wait()
            pltpu.make_async_copy(ss, dn_s_vmem.at[slot], sem_dn_s.at[slot]).wait()

        # All-hot fast skip: when `my_runs == 0`, perform ZERO HBM weight DMAs or tile writes!
        @pl.when(my_runs > jnp.int32(0))
        def _run_active_prefill():
            eid0 = u_eid_s[tc]
            _start_gu(0, eid0)
            _start_dn(0, eid0)

            @pl.when(my_runs > jnp.int32(1))
            def _pref1():
                eid1 = u_eid_s[jnp.int32(2) + tc]
                _start_gu(1, eid1)
                _start_dn(1, eid1)

            def _run_body(r_st, _):
                r_idx = r_st * jnp.int32(2) + tc
                eid = u_eid_s[r_idx]
                t0 = u_t0_s[r_idx]
                t_cnt = u_cnt_s[r_idx]
                sl = r_st & jnp.int32(1)
                has_next2 = (r_st + jnp.int32(2)) < my_runs
                next2_r = jnp.minimum((r_st + jnp.int32(2)) * jnp.int32(2) + tc, jnp.int32(max_runs - 1))

                _wait_gu(sl, eid)

                def _tile_body(ti, _):
                    t_glob = t0 + ti
                    is_last_t = ti == (t_cnt - jnp.int32(1))
                    # Load tile activations + row scales from HBM -> VMEM using dedicated DMA semaphores
                    c_tx = pltpu.make_async_copy(tx_hbm.at[t_glob], tx_vmem, sem_tx)
                    c_txsc = pltpu.make_async_copy(txsc_hbm.at[t_glob], txsc_vmem, sem_txsc)
                    c_trw = pltpu.make_async_copy(trw_hbm.at[t_glob], trw_vmem, sem_trw)
                    c_tx.start()
                    c_txsc.start()
                    c_trw.start()
                    c_tx.wait()
                    c_txsc.wait()
                    c_trw.wait()

                    row_xsc = txsc_vmem[:, :1]
                    row_rw = trw_vmem[:, :1]

                    acc_gu = _tp4_accum_gu_w3a8_streamed(
                        tx_vmem,
                        gu_w_vmem.at[sl],
                        gu_s_vmem.at[sl],
                        bm=bm,
                        two_i=two_i,
                        k_dim=k_dim,
                        x_gu_slice=x_gu_slice,
                    )
                    @pl.when(is_last_t & has_next2)
                    def _pref_gu2():
                        _start_gu(sl, u_eid_s[next2_r])

                    hf = _tp4_situ_from_packed_gu(
                        acc_gu * row_xsc,
                        bm=bm,
                        main_cols=main_cols,
                        tail_cols=tail_cols,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta,
                    )
                    hf_rot = _vmem_block_fwht_64_bf16(hf, h64_v, n_groups_i=n_groups_i)
                    hi8, hsc = _tp4_quantize_vmem_i8(hf_rot)
                    srw = hsc * row_rw

                    # Overlap DN[run] HBM DMA with GU[run] MXU + SiTU + FWHT compute!
                    @pl.when(ti == jnp.int32(0))
                    def _wait_dn_once():
                        _wait_dn(sl, eid)

                    for sub in range(n_dn_sub):
                        c0 = sub * dn_sub
                        y_sub = (
                            _tp4_accum_dn_w3a8_chunk(
                                hi8,
                                dn_w_vmem.at[sl],
                                dn_s_vmem.at[sl],
                                bm=bm,
                                col_start=c0,
                                col_width=dn_sub,
                                n_groups_i=n_groups_i,
                            )
                            * srw
                        )
                        tout_vmem[:, pl.ds(c0, dn_sub)] = y_sub.astype(jnp.bfloat16)

                    @pl.when(is_last_t & has_next2)
                    def _pref_dn2():
                        _start_dn(sl, u_eid_s[next2_r])

                    c_out = pltpu.make_async_copy(tout_vmem, out_hbm.at[t_glob], sem_out)
                    c_out.start()
                    c_out.wait()
                    return None

                jax.lax.fori_loop(jnp.int32(0), t_cnt, _tile_body, None)
                return None

            jax.lax.fori_loop(jnp.int32(0), my_runs, _run_body, None)

    cparams_kw: dict[str, Any] = {
        "dimension_semantics": ("parallel",),
        "disable_bounds_checks": (not is_interp),
    }
    if not is_interp:
        cparams_kw["vmem_limit_bytes"] = 48 * 1024 * 1024

    with _fused_interpret_mesh_ctx():
        tile_out = pl.pallas_call(
            _kfn_w3_prefill_pipelined,
            out_shape=jax.ShapeDtypeStruct((eff_max_tiles, bm, d_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=4,
                grid=(2,),
                in_specs=[
                    pl.BlockSpec((64, 64), lambda tc, *_: (0, 0)),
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
                    pltpu.VMEM((2, k_gu_packed, two_i), jnp.uint8),
                    pltpu.VMEM((2, gu_sc_rows, two_i), w_gu_sc.dtype),
                    pltpu.VMEM((2, k_dn_packed, d_dim), jnp.uint8),
                    pltpu.VMEM((2, dn_sc_rows, d_dim), w_dn_sc.dtype),
                    pltpu.VMEM((bm, k_dim), jnp.int8),
                    pltpu.VMEM((bm, 128), jnp.float32),
                    pltpu.VMEM((bm, 128), jnp.float32),
                    pltpu.VMEM((bm, d_dim), jnp.bfloat16),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.SemaphoreType.DMA,
                    pltpu.SemaphoreType.DMA,
                    pltpu.SemaphoreType.DMA,
                    pltpu.SemaphoreType.DMA,
                ],
            ),
            compiler_params=pltpu.CompilerParams(**cparams_kw),
            cost_estimate=pl.CostEstimate(
                flops=2 * eff_max_tiles * bm * (k_dim * two_i + i_loc * d_dim),
                transcendentals=3 * eff_max_tiles * bm * i_loc,
                bytes_accessed=(
                    min(e_cold, max_runs)
                    * (
                        k_gu_packed * two_i
                        + gu_sc_rows * two_i * 2
                        + k_dn_packed * d_dim
                        + dn_sc_rows * d_dim * 2
                    )
                    + eff_max_tiles * bm * (k_dim + 2 * d_dim)
                ),
            ),
            interpret=is_interp,
            name="inkling2_v5p_w3a8_prefill_pipelined_tp4",
        )(
            u_eid,
            u_t0,
            u_cnt,
            meta,
            h64_bf16,
            tile_x_i8,
            tile_x_sc_v,
            tile_rw_v,
            w_gu_u8,
            w_gu_sc,
            w_dn_u8,
            w_dn_sc,
        )

    # Guard inactive/garbage tile slots via `tok_slot_valid` (zero extra HBM zero-fill needed!)
    flat_out = tile_out.reshape(eff_max_tiles * bm, d_dim).astype(jnp.float32)
    safe_idx = jnp.where(tok_slot_valid, tok_slot_idx, jnp.int32(0))
    gathered = jnp.where(tok_slot_valid[:, :, None], flat_out[safe_idx], jnp.float32(0.0))
    out_loc = jnp.sum(gathered, axis=1).astype(jnp.bfloat16)
    if axis_name is not None:
        return jax.lax.psum(out_loc, axis_name=axis_name)
    return out_loc


def w3a8_moe_tp4_pallas(
    x: jax.Array,
    topk_ids: jax.Array,
    topk_weights: jax.Array,
    weights: W3A8TP4ColdExpertWeights,
    *,
    layer_idx: jax.Array | int | None = None,
    max_tiles: int | None = None,
    tile_rows: int | None = None,
    axis_name: str | None = None,
    situ_beta: float = MLP_GATE_SOFTCAP,
    situ_linear_beta: float = MLP_UP_SOFTCAP,
    interpret: bool = False,
) -> jax.Array:
    """TPU v5p Mosaic Pallas `W3A8` Block-64 Hadamard MoE kernel (`0.375 B/elem` bit-plane unpack).

    Executes fused Gate+Up (`W3 -> int8` bit-plane unpack -> `INT8xINT8->INT32` MXU) -> SiTU ->
    in-VMEM `H_64` block-Hadamard -> dynamic INT8 quant -> Down (`W3 -> int8` -> `INT8xINT8->INT32`
    MXU) -> router-weight scale across deduplicated cold-expert tiles.
    """
    is_4d = weights.w_gu_u8.ndim == 4
    if is_4d:
        li = jnp.asarray(0 if layer_idx is None else layer_idx, dtype=jnp.int32)
        w_gu_u8_3d = weights.w_gu_u8[li]
        w_gu_sc_3d = weights.w_gu_sc[li]
        w_dn_u8_3d = weights.w_dn_u8[li]
        w_dn_sc_3d = weights.w_dn_sc[li]
    else:
        w_gu_u8_3d = weights.w_gu_u8
        w_gu_sc_3d = weights.w_gu_sc
        w_dn_u8_3d = weights.w_dn_u8
        w_dn_sc_3d = weights.w_dn_sc

    n_tok, k_dim = int(x.shape[0]), int(x.shape[1])
    e_cold = int(w_gu_u8_3d.shape[0])
    n_gu = int(w_gu_u8_3d.shape[-1])
    i_loc = n_gu // 2
    d_dim = int(w_dn_u8_3d.shape[-1])
    n_g_gu = k_dim // W3_GROUP_SIZE
    n_g_dn = i_loc // W3_GROUP_SIZE
    main_cols = (i_loc // 128) * 128
    tail_cols = i_loc - main_cols
    bm = int(tile_rows) if tile_rows is not None else _choose_tp4_tile_rows(n_tok)
    if bm % 8 != 0:
        bm = ((bm + 7) // 8) * 8

    # 1. Determine active cold routes and worst-case tile capacity from cold tile height `bm` & `e_cold`
    k_top = int(topk_ids.shape[1])
    valid_cold = (topk_ids >= 0) & (topk_ids < e_cold) & (topk_weights.astype(jnp.float32) > 0.0)
    worst_tiles = choose_moe_max_tiles(n_tok, k_top, e_cold, tile_rows=bm)
    eff_max_tiles = worst_tiles if max_tiles is None else max(int(max_tiles), worst_tiles)

    def _run_cold_bank(_):
        # Online Block-64 Hadamard rotation on token input + per-token INT8 quantization
        x_rot = block_fwht_64_last(x, dtype=jnp.bfloat16)
        x_i8, x_sc = dynamic_quantize_activations_i8(x_rot)  # (T, K) int8, (T,) f32

        # Pack active cold-expert token tiles (masking out hot/invalid expert IDs)
        cold_ids = jnp.where(valid_cold, topk_ids, jnp.int32(-1))
        cold_w = jnp.where(valid_cold, topk_weights.astype(jnp.float32), jnp.float32(0.0))

        (
            tile_x_i8,
            tile_x_sc,
            tile_rw_f32,
            tile_exp_ids,
            n_tiles_arr,
            _u_eid,
            _u_t0,
            _u_cnt,
            _n_runs,
            tok_slot_idx,
            tok_slot_valid,
        ) = fast_pack_tp4_tiles_with_inv(
            x_i8,
            x_sc,
            cold_ids,
            cold_w,
            n_experts=e_cold,
            max_tiles=eff_max_tiles,
            tile_rows=bm,
        )

        h64_bf16 = get_h64_sign_bf16()
        bn_dn = 512 if (d_dim % 512 == 0) else (256 if (d_dim % 256 == 0) else 128)
        n_dn_chunks = d_dim // bn_dn
        k_gu_packed = n_g_gu * 24
        k_dn_packed = n_g_dn * 24
        gu_sc_rows = int(w_gu_sc_3d.shape[-2])
        dn_sc_rows = int(w_dn_sc_3d.shape[-2])

        tile_x_sc_vmem = jnp.broadcast_to(tile_x_sc.astype(jnp.float32)[:, :, None], (eff_max_tiles, bm, 128))
        tile_rw_vmem = jnp.broadcast_to(tile_rw_f32.astype(jnp.float32)[:, :, None], (eff_max_tiles, bm, 128))

        def _w3_moe_kernel(
            exp_smem,
            ntiles_smem,
            x_ref,        # (1, bm, K) int8
            xsc_ref,      # (1, bm, 128) f32
            rw_ref,       # (1, bm, 128) f32
            wgu_ref,      # (1, k_gu_packed, 2*I_loc) uint8
            wgusc_ref,    # (1, gu_sc_rows, 2*I_loc) bf16
            wdn_ref,      # (1, k_dn_packed, D) uint8
            wdnsc_ref,    # (1, dn_sc_rows, D) bf16
            h64_ref,      # (64, 64) bf16
            out_ref,      # (1, bm, D) bf16
        ):
            t = pl.program_id(0)
            n_active = ntiles_smem[0]

            @pl.when(t < n_active)
            def _run_tile():
                xsc_col = xsc_ref[0, :, :1]  # (bm, 1) f32
                rw_col = rw_ref[0, :, :1]    # (bm, 1) f32
                gu_acc = jnp.zeros((bm, n_gu), dtype=jnp.float32)

                # 1. Stream W3 Gate+Up across 64-row groups (bit-plane unpack -> INT8xINT8 MXU -> group scale)
                for g in range(n_g_gu):
                    x_g = x_ref[0, :, pl.ds(g * W3_GROUP_SIZE, W3_GROUP_SIZE)]  # (bm, 64) int8
                    p_g = wgu_ref[0, pl.ds(g * 24, 24), :]  # (24, 2*I_loc) uint8
                    w_g = unpack_w3_bitplane_block64_i8(p_g)  # (64, 2*I_loc) int8
                    dot_g = jax.lax.dot_general(
                        x_g,
                        w_g,
                        dimension_numbers=(((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.int32,
                    ).astype(jnp.float32)
                    sc_blk = wgusc_ref[0, pl.ds((g // 8) * 8, 8), :].astype(jnp.float32)
                    row_gu = jax.lax.broadcasted_iota(jnp.int32, (8, n_gu), 0)
                    sc_g = jnp.sum(jnp.where(row_gu == (g % 8), sc_blk, jnp.float32(0.0)), axis=0, keepdims=True)
                    gu_acc = gu_acc + dot_g * sc_g

                gu_acc = gu_acc * xsc_col

                # 2. Exact SiTU activation on packed TP4 Gate+Up columns
                if tail_cols == 0:
                    g_f32 = gu_acc[:, :i_loc]
                    u_f32 = gu_acc[:, i_loc:]
                else:
                    g_f32 = jnp.concatenate(
                        [gu_acc[:, :main_cols], gu_acc[:, 2 * main_cols : 2 * main_cols + tail_cols]],
                        axis=1,
                    )
                    u_f32 = jnp.concatenate(
                        [gu_acc[:, main_cols : 2 * main_cols], gu_acc[:, 2 * main_cols + tail_cols :]],
                        axis=1,
                    )
                mid_bf16 = situ_activation(g_f32, u_f32, beta=situ_beta, linear_beta=situ_linear_beta)

                # 3. In-VMEM Block-64 Hadamard rotation on `mid_bf16` (`I_loc = n_g_dn * 64`) + INT8 quant
                h64 = h64_ref[...]  # (64, 64) bf16
                rot_chunks = []
                for g in range(n_g_dn):
                    m_g = mid_bf16[:, g * W3_GROUP_SIZE : (g + 1) * W3_GROUP_SIZE]  # (bm, 64) bf16
                    r_g = (
                        jax.lax.dot_general(
                            m_g,
                            h64,
                            dimension_numbers=(((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        * jnp.float32(W3_INV_SQRT_64)
                    )
                    rot_chunks.append(r_g)
                mid_rot_f32 = jnp.concatenate(rot_chunks, axis=1)  # (bm, I_loc) f32
                mid_am = jnp.max(jnp.abs(mid_rot_f32), axis=1, keepdims=True)
                mid_sc = jnp.maximum(mid_am * jnp.float32(1.0 / 127.0), jnp.float32(1e-12))
                mid_i8 = jnp.clip(
                    jnp.rint(mid_rot_f32 / mid_sc), jnp.float32(-127.0), jnp.float32(127.0)
                ).astype(jnp.int8)

                # 4. Stream W3 Down across `D` column chunks (`bn_dn`) & `64`-row groups + router weight
                scale_row = mid_sc * rw_col  # (bm, 1) f32
                for ci in range(n_dn_chunks):
                    c0 = ci * bn_dn
                    dn_acc = jnp.zeros((bm, bn_dn), dtype=jnp.float32)
                    for g in range(n_g_dn):
                        m_g = mid_i8[:, g * W3_GROUP_SIZE : (g + 1) * W3_GROUP_SIZE]  # (bm, 64) int8
                        p_g = wdn_ref[0, pl.ds(g * 24, 24), pl.ds(c0, bn_dn)]  # (24, bn_dn) uint8
                        w_g = unpack_w3_bitplane_block64_i8(p_g)  # (64, bn_dn) int8
                        dot_g = jax.lax.dot_general(
                            m_g,
                            w_g,
                            dimension_numbers=(((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.int32,
                        ).astype(jnp.float32)
                        sc_row = wdnsc_ref[0, pl.ds((g // 8) * 8, 8), pl.ds(c0, bn_dn)].astype(jnp.float32)
                        row_i = jax.lax.broadcasted_iota(jnp.int32, (8, bn_dn), 0)
                        sc_g = jnp.sum(jnp.where(row_i == (g % 8), sc_row, jnp.float32(0.0)), axis=0, keepdims=True)
                        dn_acc = dn_acc + dot_g * sc_g
                    out_ref[0, :, pl.ds(c0, bn_dn)] = (dn_acc * scale_row).astype(jnp.bfloat16)

        eff_interp = bool(interpret) or _is_tpu_interpret_mode(False)
        safe_exp = jnp.clip(tile_exp_ids, 0, max(0, e_cold - 1)).astype(jnp.int32)
        n_act_grid = jnp.minimum(jnp.maximum(n_tiles_arr, jnp.int32(1)), jnp.int32(eff_max_tiles))
        ntiles_1 = n_act_grid.reshape((1,))

        in_specs = [
            pl.BlockSpec((1, bm, k_dim), lambda t, exp, nt: (t, 0, 0)),
            pl.BlockSpec((1, bm, 128), lambda t, exp, nt: (t, 0, 0)),
            pl.BlockSpec((1, bm, 128), lambda t, exp, nt: (t, 0, 0)),
            pl.BlockSpec((1, k_gu_packed, n_gu), lambda t, exp, nt: (exp[t], 0, 0)),
            pl.BlockSpec((1, gu_sc_rows, n_gu), lambda t, exp, nt: (exp[t], 0, 0)),
            pl.BlockSpec((1, k_dn_packed, d_dim), lambda t, exp, nt: (exp[t], 0, 0)),
            pl.BlockSpec((1, dn_sc_rows, d_dim), lambda t, exp, nt: (exp[t], 0, 0)),
            pl.BlockSpec((64, 64), lambda t, exp, nt: (0, 0)),
        ]
        out_spec = pl.BlockSpec((1, bm, d_dim), lambda t, exp, nt: (t, 0, 0))
        tile_out = pl.pallas_call(
            _w3_moe_kernel,
            out_shape=jax.ShapeDtypeStruct((eff_max_tiles, bm, d_dim), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(n_act_grid,),
                in_specs=in_specs,
                out_specs=out_spec,
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                disable_bounds_checks=(not eff_interp),
            ),
            interpret=eff_interp,
            name="inkling2_v5p_w3a8_hadamard_moe_tp4",
        )(
            safe_exp,
            ntiles_1,
            tile_x_i8,
            tile_x_sc_vmem,
            tile_rw_vmem,
            w_gu_u8_3d,
            w_gu_sc_3d,
            w_dn_u8_3d,
            w_dn_sc_3d,
            h64_bf16,
        )

        # Scatter-reduce active tile outputs back to `(T, D)` (keep invalid gathers inside initialized active tiles)
        flat_out = tile_out.reshape(eff_max_tiles * bm, d_dim).astype(jnp.float32)
        active_slots = jnp.maximum(n_act_grid * jnp.int32(bm), jnp.int32(1))
        safe_slot_idx = jnp.where(
            tok_slot_valid,
            tok_slot_idx,
            (jnp.arange(n_tok * k_top, dtype=jnp.int32).reshape(n_tok, k_top)) % active_slots,
        )
        gathered = jnp.where(tok_slot_valid[:, :, None], flat_out[safe_slot_idx], jnp.float32(0.0))
        return jnp.sum(gathered, axis=1).astype(jnp.bfloat16)

    out_loc = jax.lax.cond(
        jnp.any(valid_cold),
        _run_cold_bank,
        lambda _: jnp.zeros((n_tok, d_dim), dtype=jnp.bfloat16),
        None,
    )
    if axis_name is not None:
        return jax.lax.psum(out_loc, axis_name=axis_name)
    return out_loc
