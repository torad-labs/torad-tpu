# cython: annotation_typing=False
"""Two-stage exact paged GQA for TPU v5p.

Head-major layout is common to the independent current-step calculation, the
shared-prefix query sweep, and the persistent private/near sequence groups.
Page IDs, lengths, query positions, the common prefix count and the layer are
data, not specialization parameters. Softmax maxima are in log2 units.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

HEAD_DIM = 128
D_REL = 16
REL_EXTENT = 1024
SLIDING_WINDOW_SIZE = 1024
BLOCKSPEC_PAGE_SIZE = 1024
LOG2E = 1.4426950408889634
NEG_INF = -1e30

# Eight packed + eight unpacked pages cost 2.25 + 4.50 MiB. A 48-row
# physical subtile also allows the odd tail without padding to 96 rows.
_SH_STAGE_PAGES = 8
_SH_PAIR_96 = True
_SH_SUB_ROWS = 48
_SHARED_MAX_Q_ROWS = 1152
_FAR_SUB_PAGE_CHUNK = 256

# Leave room for two starts *before* the two current slots are consumed.
_PR_PREFETCH_DEPTH = 10
_PR_NUM_DMA_SLOTS = 1 << (_PR_PREFETCH_DEPTH + 1).bit_length()
_PR_DMA_SLOT_MASK = _PR_NUM_DMA_SLOTS - 1
_PR_SEQS_PER_GROUP = 24
_PR_CHUNK_512_MAX_Q_ROWS = 48
_PR_PIPELINED_MAX_Q_ROWS = 48
_PR_SEQ_MAX_Q_ROWS = 64
_NEAR_SUB_PAGE_CHUNK = 256
_FAR_SMEM_MAX_BT_BYTES = 524288


def _is_tpu_backend() -> bool:
    return jax.default_backend() == "tpu"


def _is_tpu_interpret_active() -> bool:
    ctx = getattr(jax.config, "pallas_tpu_interpret_mode_context_manager", None)
    if ctx is not None and getattr(ctx, "value", None) is not None:
        return True
    state = getattr(pltpu, "_INTERPRET_MODE_STATE", None)
    if state is not None and getattr(state, "params", None) is not None:
        return True
    return False


def _has_abstract_tpu_mesh() -> bool:
    mesh = jax.sharding.get_abstract_mesh()
    if mesh.abstract_device is None:
        return False
    kind = getattr(mesh.abstract_device, "device_kind", "")
    return "TPU" in str(kind).upper()


def _should_use_pallas(use_pallas: bool | None) -> bool:
    if use_pallas is not None:
        return bool(use_pallas)
    return _is_tpu_backend() or _has_abstract_tpu_mesh() or _is_tpu_interpret_active()


def global_num_far_pages_v3(q_pos_min: jax.Array, *, page_size: int = BLOCKSPEC_PAGE_SIZE) -> jax.Array:
    """Computes number of full logical Far pages strictly beyond `REL_EXTENT - 1` behind `q_pos_min`."""
    far_tok_limit = jnp.maximum(q_pos_min.astype(jnp.int32) - REL_EXTENT + 1, 0)  # Shape: (B,) int32
    return far_tok_limit // page_size  # Shape: (B,) int32


def _start_far_page_dma_5d(
    k_hbm,
    v_hbm,
    ks_hbm,
    vs_hbm,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    dma_sem,
    layer_idx_s: jax.Array,
    phys_page: jax.Array,
    h_idx: jax.Array,
    slot,  # ring index, or (near bank, page within bank)
    vm_hbm=None,
    vm_vmem=None,
) -> None:
    """Starts 4 (or 5 with FoR `v_means_rot`) async HBM -> VMEM copies sharing `dma_sem.at[slot]`."""
    hbm_idx = (layer_idx_s, phys_page, h_idx)
    # Transfer: HBM -> VMEM (128 KiB int8 K + 64-128 KiB V + 16 KiB bf16 ks + 16 KiB bf16 vs [+ 2 KiB vm])
    pltpu.make_async_copy(k_hbm.at[hbm_idx], k_vmem.at[slot], dma_sem.at[slot]).start()
    pltpu.make_async_copy(v_hbm.at[hbm_idx], v_vmem.at[slot], dma_sem.at[slot]).start()
    pltpu.make_async_copy(ks_hbm.at[hbm_idx], ks_vmem.at[slot], dma_sem.at[slot]).start()
    pltpu.make_async_copy(vs_hbm.at[hbm_idx], vs_vmem.at[slot], dma_sem.at[slot]).start()
    if vm_hbm is not None and vm_vmem is not None:
        pltpu.make_async_copy(vm_hbm.at[hbm_idx], vm_vmem.at[slot], dma_sem.at[slot]).start()


def _wait_far_page_dma_5d(
    k_hbm,
    v_hbm,
    ks_hbm,
    vs_hbm,
    k_vmem,
    v_vmem,
    ks_vmem,
    vs_vmem,
    dma_sem,
    layer_idx_s: jax.Array,
    phys_page: jax.Array,
    h_idx: jax.Array,
    slot,  # ring index, or (near bank, page within bank)
    vm_hbm=None,
    vm_vmem=None,
) -> None:
    """Waits for all 4 (or 5 with FoR `v_means_rot`) async HBM -> VMEM page copies in `slot`."""
    hbm_idx = (layer_idx_s, phys_page, h_idx)
    pltpu.make_async_copy(k_hbm.at[hbm_idx], k_vmem.at[slot], dma_sem.at[slot]).wait()
    pltpu.make_async_copy(v_hbm.at[hbm_idx], v_vmem.at[slot], dma_sem.at[slot]).wait()
    pltpu.make_async_copy(ks_hbm.at[hbm_idx], ks_vmem.at[slot], dma_sem.at[slot]).wait()
    pltpu.make_async_copy(vs_hbm.at[hbm_idx], vs_vmem.at[slot], dma_sem.at[slot]).wait()
    if vm_hbm is not None and vm_vmem is not None:
        pltpu.make_async_copy(vm_hbm.at[hbm_idx], vm_vmem.at[slot], dma_sem.at[slot]).wait()


def _unroll(n):
    """Build a straight-line sequence of literal slice offsets *outside* Pallas."""
    def add(previous, i):
        return lambda step, state: step(i, previous(step, state))
    return functools.reduce(add, range(n), lambda step, state: state)


def _qk(q, k):
    """(R, 128) bf16 x (C, 128) bf16 -> (R, C) fp32, VREG -> MXU."""
    return jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                               preferred_element_type=jnp.float32)


def _quantize_q_i8(q_bf16, scale_log2):
    """Per-row dynamic symmetric INT8 quantization of Q once per sequence/tile.

    Folds `scale_log2` into `q_sc_log2` so the inner QK loop needs zero extra scalar muls.
    """
    qf = q_bf16.astype(jnp.float32)
    am = jnp.max(jnp.abs(qf), axis=1, keepdims=True)
    qsc = jnp.where(am > 0.0, am * jnp.float32(1.0 / 127.0), jnp.float32(0.0))
    qinv = jnp.where(qsc > 0.0, jnp.float32(1.0) / jnp.maximum(qsc, jnp.float32(1e-12)), jnp.float32(0.0))
    q_i8 = jnp.clip(jnp.rint(qf * qinv), jnp.float32(-127.0), jnp.float32(127.0)).astype(jnp.int8)
    return q_i8, qsc * jnp.float32(scale_log2)


def _qk_i8(q_i8, k_i8):
    """(R, 128) int8 x (C, 128) int8 -> (R, C) int32, VREG -> 918-TOPS INT8 MXU."""
    return jax.lax.dot_general(q_i8, k_i8, (((1,), (1,)), ((), ())),
                               preferred_element_type=jnp.int32)


def _pv(p, v):
    """(R, C) bf16 x (C, 128) bf16 -> (R, 128) fp32, VREG -> MXU."""
    return jax.lax.dot_general(p, v, (((1,), (0,)), ((), ())),
                               preferred_element_type=jnp.float32)


def _empty_stats(rows):
    """Unnormalized numerator, log2 maximum, 128 lane-local masses in VREG."""
    zero = jnp.zeros((rows, HEAD_DIM), jnp.float32)
    return zero, jnp.full((rows, HEAD_DIM), NEG_INF, jnp.float32), zero


def _rescale(stats, lane_max):
    """One cross-lane max and one alpha per row for an entire 256/512 keys."""
    acc, m, l = stats  # Each (R, 128) fp32, Memory: VREG.
    cm = jnp.max(lane_max, axis=1, keepdims=True)  # (R, 1) fp32
    m_new = jnp.maximum(m, cm)  # (R, 128) replicated fp32
    alpha = jnp.exp2(m - m_new)
    # Rescale FIRST, so the old triple dies before materializing probabilities.
    return acc * alpha, m_new, l * alpha


def _sc_halves_256(sc_ref_2d, off: int) -> tuple[jax.Array, jax.Array]:
    """Load two `(1, 128)` fp32 scale halves for `[off : off + 256]` from `(8, 128)` or `(8, P)` VMEM."""
    if sc_ref_2d.shape[-1] == 128:
        full = sc_ref_2d[:, :].astype(jnp.float32)  # Single (8, 128) tile: VMEM -> 1 VREG
        r0 = off // 128
        return full[r0 : r0 + 1, :], full[r0 + 1 : r0 + 2, :]
    s = sc_ref_2d[0:1, off : off + 256].astype(jnp.float32)
    return s[:, :128], s[:, 128:]


def _sc_row_256(sc_ref_2d, off: int) -> jax.Array:
    """Load `(1, 256)` fp32 scales for `[off : off + 256]` from `(8, 128)` or `(8, P)` VMEM."""
    if sc_ref_2d.shape[-1] == 128:
        s0, s1 = _sc_halves_256(sc_ref_2d, off)
        return jnp.concatenate((s0, s1), axis=1)
    return sc_ref_2d[0:1, off : off + 256].astype(jnp.float32)


def _qk_far256(q, pool, slot, off, scale_log2):
    """Load a single aligned 256x128 RHS, even for a 512-token update."""
    k_ref, ks_ref = pool[0], pool[2]  # VMEM: (slots, P, D), scales (slots, 8, 128|P)
    sl = slice(off, off + 256)  # Static token interval within a valid page
    k = k_ref[slot, sl, :].astype(jnp.bfloat16)  # VMEM -> VREG (256, 128)
    raw = _qk(q, k)  # (R, 256) fp32
    ks = _sc_row_256(ks_ref.at[slot], off) * scale_log2  # (1, 256)
    return raw * ks


def _qk_far512(q, pool, slot, off, scale_log2):
    # No 512-row K (or V) ever needs to be live in VREG.
    return (_qk_far256(q, pool, slot, off, scale_log2),
            _qk_far256(q, pool, slot, off + 256, scale_log2))


def _qk_far256_i8(q_pair, pool, slot, off, scale_log2):
    """Native INT8xINT8->INT32 MXU QK (zero K int8->bf16 unpack; 1-cycle int4->int8 unpack)."""
    del scale_log2  # Already folded into qsc_log2 (or ks_f32_scr in Stage 1)
    q_i8, qsc = q_pair
    k_ref, ks_ref = pool[0], pool[2]
    sl = slice(off, off + 256)
    k = k_ref[slot, sl, :]
    if k.dtype == jnp.int4:
        k = k.astype(jnp.int8)
    raw = _qk_i8(q_i8, k).astype(jnp.float32)  # (R, 256) fp32
    ks = _sc_row_256(ks_ref.at[slot], off)
    return raw * (qsc * ks)


def _qk_far512_i8(q_pair, pool, slot, off, scale_log2):
    return (_qk_far256_i8(q_pair, pool, slot, off, scale_log2),
            _qk_far256_i8(q_pair, pool, slot, off + 256, scale_log2))


def _max_halves(lg):
    return jnp.maximum(lg[:, :128], lg[:, 128:])  # (R, 128) fp32


def _add_pv256(pool, slot, off, lg, stats):
    """Accumulate two lane groups sharing a maximum, with optional FoR `v_means_rot` FMA."""
    v_ref, vs_ref = pool[1], pool[3]
    acc, m, mass = stats  # (R, 128) fp32, VREG
    sl = slice(off, off + 256)
    p0 = jnp.exp2(lg[:, :128] - m)  # (R, 128) fp32, VREG
    p1 = jnp.exp2(lg[:, 128:] - m)
    p_sum = p0 + p1
    mass = mass + p_sum  # Keep the lane sum deferred until the final page.
    vs0, vs1 = _sc_halves_256(vs_ref.at[slot], off)
    p = jnp.concatenate(((p0 * vs0).astype(jnp.bfloat16),
                         (p1 * vs1).astype(jnp.bfloat16)), axis=1)
    v = v_ref[slot, sl, :].astype(jnp.bfloat16)  # VMEM -> VREG (256, 128)
    acc = acc + _pv(p, v)
    if len(pool) == 5:
        vm = pool[4][slot, 0:1, :].astype(jnp.float32)  # (1, 128) fp32
        acc = acc + jnp.sum(p_sum, axis=1, keepdims=True) * vm
    return acc, m, mass


def _finish_far256(pool, slot, off, lg, stats):
    return _add_pv256(pool, slot, off, lg, _rescale(stats, _max_halves(lg)))


def _finish_far512(pool, slot, off, logits, stats):
    lo, hi = logits  # Two (R, 256) fp32 matrices, not a 512-wide scale tile.
    lane_max = jnp.maximum(_max_halves(lo), _max_halves(hi))
    stats = _rescale(stats, lane_max)  # One update for *both* MXU halves
    stats = _add_pv256(pool, slot, off, lo, stats)
    return _add_pv256(pool, slot, off + 256, hi, stats)


def _make_page_stream(npages, chunk, pipeline, *, int8_qk: bool = False):
    """Host specialization. Only the physical slot numbers vary on device.

    Paired 96-row tiles reload Q for each QK; they do not retain next logits.
    At 48 rows (and at <=32 for 512 keys) queue the next QK before the current
    split-lane exponentials/PV. This avoids the wide FP32 max temporary that
    competes with acc/m/l in v5p's 64 VREGs.
    """
    if int8_qk:
        qk, finish = ((_qk_far512_i8, _finish_far512) if chunk == 512
                      else (_qk_far256_i8, _finish_far256))
    else:
        qk, finish = ((_qk_far512, _finish_far512) if chunk == 512
                      else (_qk_far256, _finish_far256))
    itinerary = tuple((p, off) for p in range(npages)
                      for off in range(0, BLOCKSPEC_PAGE_SIZE, chunk))
    if pipeline:
        advance_all = _unroll(len(itinerary) - 1)

        def run(load_q, pool, slots, stats, scale):
            first = qk(load_q(), pool, slots[0], 0, scale)  # (R, C) fp32
            def advance(i, carry):
                cur, state = carry
                page, off = itinerary[i]
                npg, noff = itinerary[i + 1]
                nxt = qk(load_q(), pool, slots[npg], noff, scale)
                return nxt, finish(pool, slots[page], off, cur, state)
            last, stats = advance_all(advance, (first, stats))
            page, off = itinerary[-1]
            return finish(pool, slots[page], off, last, stats)
    else:
        consume_all = _unroll(len(itinerary))

        def run(load_q, pool, slots, stats, scale):
            def consume(i, state):
                page, off = itinerary[i]
                lg = qk(load_q(), pool, slots[page], off, scale)
                return finish(pool, slots[page], off, lg, state)
            return consume_all(consume, stats)
    return run


# Built once, not a Python page loop in either kernel. "Full" runs 32 chunks
# between adjacent accesses to a sub-tile's VMEM accumulator in the default.
_SH_SLOTS = tuple(range(_SH_STAGE_PAGES))
_SH_UNROLL = _unroll(_SH_STAGE_PAGES)
_SH_FULL_PAIR = _make_page_stream(_SH_STAGE_PAGES, _FAR_SUB_PAGE_CHUNK, False)
_SH_FULL_SINGLE = _make_page_stream(_SH_STAGE_PAGES, _FAR_SUB_PAGE_CHUNK, True)
_SH_TWO_PAIR = _make_page_stream(2, _FAR_SUB_PAGE_CHUNK, False)
_SH_TWO_SINGLE = _make_page_stream(2, _FAR_SUB_PAGE_CHUNK, True)
_SH_ONE_PAIR = _make_page_stream(1, _FAR_SUB_PAGE_CHUNK, False)
_SH_ONE_SINGLE = _make_page_stream(1, _FAR_SUB_PAGE_CHUNK, True)
_PR_PROLOGUE = _unroll(_PR_PREFETCH_DEPTH)


def _stage_half(ring, stage, slot, off, scale_log2):
    """VMEM -> VREG -> VMEM: unpack once, then reuse for every Q tile."""
    kr, vr, ksr, vsr = ring
    k, v, ks, vs = stage
    sl = slice(off, off + 512)
    k[slot, sl, :] = kr[slot, sl, :].astype(jnp.bfloat16)  # (512, 128)
    v[slot, sl, :] = vr[slot, sl, :].astype(jnp.bfloat16)
    if ksr.shape[-1] == 128:
        if off == 0:
            ks[slot, :, :] = ksr[slot, :, :].astype(jnp.float32) * scale_log2  # (8, 128)
            vs[slot, :, :] = vsr[slot, :, :].astype(jnp.float32)
    else:
        ks[slot, :, sl] = ksr[slot, :, sl].astype(jnp.float32) * scale_log2  # (8, 512)
        vs[slot, :, sl] = vsr[slot, :, sl].astype(jnp.float32)


def _pair(ref, u):
    """VMEM -> VREG: concatenate two 6-sublane groups, no lane transpose."""
    return jnp.concatenate((ref[0, u, :, :], ref[0, u + 1, :, :]), axis=0)


def _store_sh(refs, u, state):
    """Three (48, 128) fp32 stores, VREG -> VMEM."""
    a, m, l = refs
    a[0, u, :, :], m[0, u, :, :], l[0, u, :, :] = state


def _sweep_subtiles(q_ref, refs, n_sub_local, run_pair, run_single):
    """One query sweep per staged block, including its partial-page-count tail."""
    a, m, l = refs  # (1, n_sub_local, 48, 128) fp32, Memory: VMEM
    paired = (n_sub_local // 2) * int(_SH_PAIR_96)
    @pl.when(paired > 0)
    def _pairs():
        def step(i, _):
            u = 2 * i  # u+1 < n_sub_local; neither tile includes a phantom row.
            state = _pair(a, u), _pair(m, u), _pair(l, u)  # (96, 128) each
            def save(result):
                ar, mr, lr = result
                _store_sh(refs, u, (ar[:48], mr[:48], lr[:48]))
                _store_sh(refs, u + 1, (ar[48:], mr[48:], lr[48:]))
            run_pair(lambda: _pair(q_ref, u), state, save)
        jax.lax.fori_loop(0, paired, step, None)

    @pl.when(2 * paired < n_sub_local)
    def _singles():
        def step(u, _):
            q_val = q_ref[0, u, :, :]  # (48, 128) bf16, VMEM -> VREG
            state = a[0, u, :, :], m[0, u, :, :], l[0, u, :, :]
            run_single(lambda: q_val, state, lambda new: _store_sh(refs, u, new))
        jax.lax.fori_loop(2 * paired, n_sub_local, step, None)


def _shared_tail(stage, rem, two, one, load_q, state, save):
    """Keep stats in VREG across all staged page pairs and the optional last page."""
    def pair(i, carry):
        return two(load_q, stage, (2 * i, 2 * i + 1), carry, 1.0)
    state = jax.lax.fori_loop(0, rem >> 1, pair, state)
    @pl.when((rem & 1) == 0)
    def _even():
        save(state)
    @pl.when((rem & 1) != 0)
    def _odd():
        save(one(load_q, stage, (rem - 1,), state, 1.0))


def _shared_prefix_far_body(
    bt_smem, meta_smem, q_ref, k_hbm, v_hbm, ks_hbm, vs_hbm,
    acc_out_ref, m_out_ref, l_out_ref, k_vmem, v_vmem, ks_vmem, vs_vmem,
    k_bf16_scr, v_bf16_scr, ks_f32_scr, vs_f32_scr, dma_sem, *,
    head_stride, n_sub_local, prefetch_slots, scale_log2,
    vm_hbm=None, vm_vmem=None, vm_f32_scr=None,
):
    """Stage 1. Grid (head or MQA row shard, 1). Exact BF16 (amortizes K unpack across all Q tiles)."""
    h = pl.program_id(0) * head_stride  # Scalar. MQA row shards use head zero.
    n_pages, layer = meta_smem[0], meta_smem[1]
    hbm = k_hbm, v_hbm, ks_hbm, vs_hbm
    ring = k_vmem, v_vmem, ks_vmem, vs_vmem
    stage = (
        (k_bf16_scr, v_bf16_scr, ks_f32_scr, vs_f32_scr, vm_f32_scr)
        if vm_f32_scr is not None
        else (k_bf16_scr, v_bf16_scr, ks_f32_scr, vs_f32_scr)
    )
    refs = acc_out_ref, m_out_ref, l_out_ref

    def start(s, slot):
        _start_far_page_dma_5d(*hbm, *ring, dma_sem, layer, bt_smem[0, s], h, slot,
                               vm_hbm=vm_hbm, vm_vmem=vm_vmem)

    def wait_unpack(s, slot):
        _wait_far_page_dma_5d(*hbm, *ring, dma_sem, layer, bt_smem[0, s], h, slot,
                              vm_hbm=vm_hbm, vm_vmem=vm_vmem)
        _stage_half(ring, stage[:4], slot, 0, scale_log2)
        _stage_half(ring, stage[:4], slot, 512, scale_log2)
        if vm_vmem is not None and vm_f32_scr is not None:
            vm_f32_scr[slot, :, :] = vm_vmem[slot, :, :].astype(jnp.float32)

    def prefetch(slot, _):
        @pl.when(slot < n_pages)
        def _start():
            start(slot, slot)
    prefetch_slots(prefetch, None)  # HBM -> VMEM. No literal SMEM index beyond F, even for F < 8.

    def init(u, _):
        _store_sh(refs, u, _empty_stats(_SH_SUB_ROWS))
    jax.lax.fori_loop(0, n_sub_local, init, None)

    blocks = n_pages // _SH_STAGE_PAGES
    rem = n_pages % _SH_STAGE_PAGES

    def full_block(i, _):
        base = i * _SH_STAGE_PAGES
        def refill(slot, _):
            wait_unpack(base + slot, slot)
            nxt = base + _SH_STAGE_PAGES + slot
            @pl.when(nxt < n_pages)
            def _next():
                start(nxt, slot)  # Reuse only after the whole page was unpacked.
        _SH_UNROLL(refill, None)
        def pair(load_q, state, save):
            save(_SH_FULL_PAIR(load_q, stage, _SH_SLOTS, state, 1.0))
        def single(load_q, state, save):
            save(_SH_FULL_SINGLE(load_q, stage, _SH_SLOTS, state, 1.0))
        _sweep_subtiles(q_ref, refs, n_sub_local, pair, single)
    jax.lax.fori_loop(0, blocks, full_block, None)

    @pl.when(rem > 0)
    def _tail():
        def unpack(slot, _):
            wait_unpack(blocks * _SH_STAGE_PAGES + slot, slot)
        jax.lax.fori_loop(0, rem, unpack, None)
        _sweep_subtiles(q_ref, refs, n_sub_local,
                        functools.partial(_shared_tail, stage, rem, _SH_TWO_PAIR, _SH_ONE_PAIR),
                        functools.partial(_shared_tail, stage, rem, _SH_TWO_SINGLE, _SH_ONE_SINGLE))

    def finalize(u, _):
        l = l_out_ref[0, u, :, :]  # (48, 128) lane masses, VMEM -> VREG
        l_out_ref[0, u, :, :] = jnp.broadcast_to(jnp.sum(l, axis=1, keepdims=True), l.shape)
    jax.lax.fori_loop(0, n_sub_local, finalize, None)
    # VMEM -> HBM BlockSpec writeback. With no pages the initial triple is intact.


def shared_prefix_far_kernel(
    bt_smem, meta_smem, q_ref, k_hbm, v_hbm, ks_hbm, vs_hbm,
    acc_out_ref, m_out_ref, l_out_ref, k_vmem, v_vmem, ks_vmem, vs_vmem,
    k_bf16_scr, v_bf16_scr, ks_f32_scr, vs_f32_scr, dma_sem, *,
    head_stride, n_sub_local, prefetch_slots, scale_log2,
):
    _shared_prefix_far_body(
        bt_smem, meta_smem, q_ref, k_hbm, v_hbm, ks_hbm, vs_hbm,
        acc_out_ref, m_out_ref, l_out_ref, k_vmem, v_vmem, ks_vmem, vs_vmem,
        k_bf16_scr, v_bf16_scr, ks_f32_scr, vs_f32_scr, dma_sem,
        head_stride=head_stride, n_sub_local=n_sub_local,
        prefetch_slots=prefetch_slots, scale_log2=scale_log2,
    )


def shared_prefix_far_kernel_for(
    bt_smem, meta_smem, q_ref, k_hbm, v_hbm, ks_hbm, vs_hbm, vm_hbm,
    acc_out_ref, m_out_ref, l_out_ref, k_vmem, v_vmem, ks_vmem, vs_vmem, vm_vmem,
    k_bf16_scr, v_bf16_scr, ks_f32_scr, vs_f32_scr, vm_f32_scr, dma_sem, *,
    head_stride, n_sub_local, prefetch_slots, scale_log2,
):
    _shared_prefix_far_body(
        bt_smem, meta_smem, q_ref, k_hbm, v_hbm, ks_hbm, vs_hbm,
        acc_out_ref, m_out_ref, l_out_ref, k_vmem, v_vmem, ks_vmem, vs_vmem,
        k_bf16_scr, v_bf16_scr, ks_f32_scr, vs_f32_scr, dma_sem,
        head_stride=head_stride, n_sub_local=n_sub_local,
        prefetch_slots=prefetch_slots, scale_log2=scale_log2,
        vm_hbm=vm_hbm, vm_vmem=vm_vmem, vm_f32_scr=vm_f32_scr,
    )


def _write_stats(refs, state):
    """Phase boundary: three (R, 128) fp32 spills, VREG -> VMEM."""
    a, m, l = refs
    a[...], m[...], l[...] = state


def _read_stats(refs):
    a, m, l = refs
    return a[...], m[...], l[...]  # (R, 128) fp32 x3, VMEM -> VREG


def _sum_lanes(l):
    return jnp.broadcast_to(jnp.sum(l, axis=1, keepdims=True), l.shape)


def _build_k_rel_T(rbw_ref, k_rel_T_scr, q_pos_smem, b, near_k_start, emit_q):
    """Assemble one 16x2048 weight panel per actual query position in VMEM.

    rbw_ref has 2048 zero columns, W[::-1].T, then 4096 zero columns.
    Column 3071-(q_position-key_position) is W[distance] inside the window,
    zero outside it. Clamping the START keeps either all-zero extreme exact.
    """
    def place(qi, _):
        d0 = q_pos_smem[b, qi] - near_k_start  # SMEM -> scalar register
        u = jnp.clip(3071 - d0, 0, 3072)
        base = (u >> 7) * 128  # 0 <= base <= 3072; base+4096 <= 7168.
        aligned = rbw_ref[:, pl.ds(base, 4096)]  # (16, 4096) bf16, VMEM -> VREG
        shifted = pltpu.roll(aligned, shift=(4096 - (u & 127)) & 4095, axis=1)
        # The first 2048 columns do not wrap across the right edge of aligned.
        k_rel_T_scr[qi * D_REL:(qi + 1) * D_REL, :] = shifted[:, :2048]
    emit_q(place, None)  # Q static stores at multiples of 16, VREG -> VMEM.


def _near_chunk(ci, bank, near, k_rel_T_scr, q, r_blk, qp_lim, near_k_start,
                state, scale_log2):
    """One literal 256-token Near interval (exact BF16), with optional FoR `v_means_rot`."""
    k_ref, v_ref, ks_ref, vs_ref = near[:4]
    page, sub = divmod(ci, 4)  # Python literals in the emitted instructions.
    sl = slice(sub * 256, (sub + 1) * 256)
    rb_sl = slice(ci * 256, (ci + 1) * 256)
    k = k_ref[bank, page, sl, :].astype(jnp.bfloat16)  # (256, 128), VMEM -> VREG
    raw = _qk(q, k)  # (R, 256) fp32, MXU
    rel = jax.lax.dot_general(
        r_blk, k_rel_T_scr[:, rb_sl], (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )  # (R,128) x (128,256) -> (R,256) fp32, MXU
    rel = rel * LOG2E
    pos0 = near_k_start + ci * 256 + jnp.arange(128, dtype=jnp.int32)[None, :]
    ok0, ok1 = pos0 < qp_lim, pos0 + 128 < qp_lim  # (R, 128) bool x2
    ks0_raw, ks1_raw = _sc_halves_256(ks_ref.at[bank, page], sub * 256)
    # Mask *before* products, not just after exp2. In particular 0 * NaN is NaN.
    ks0 = jnp.where(ok0, ks0_raw, 0.0) * scale_log2
    ks1 = jnp.where(ok1, ks1_raw, 0.0) * scale_log2
    lg0 = jnp.where(ok0, raw[:, :128] * ks0 + rel[:, :128], NEG_INF)
    lg1 = jnp.where(ok1, raw[:, 128:] * ks1 + rel[:, 128:], NEG_INF)
    acc, m, mass = _rescale(state, jnp.maximum(lg0, lg1))
    # Finite sentinel and explicit zero probabilities also handle all-masked rows.
    p0 = jnp.where(ok0, jnp.exp2(lg0 - m), 0.0)
    p1 = jnp.where(ok1, jnp.exp2(lg1 - m), 0.0)
    p_sum = p0 + p1
    vs0_raw, vs1_raw = _sc_halves_256(vs_ref.at[bank, page], sub * 256)
    p = jnp.concatenate((
        (p0 * jnp.where(ok0, vs0_raw, 0.0)).astype(jnp.bfloat16),
        (p1 * jnp.where(ok1, vs1_raw, 0.0)).astype(jnp.bfloat16),
    ), axis=1)  # (R, 256) bf16
    v = v_ref[bank, page, sl, :].astype(jnp.bfloat16)  # (256, 128)
    acc = acc + _pv(p, v)
    if len(near) == 5:
        vm = near[4][bank, page, 0:1, :].astype(jnp.float32)  # (1, 128) fp32
        acc = acc + jnp.sum(p_sum, axis=1, keepdims=True) * vm
    return acc, m, mass + p_sum


def _fused_priv_far_and_near_body(
    far_bt_smem, seq_meta_smem, q_pos_smem,
    q_ref, acc_init_ref, m_init_ref, l_init_ref, r_blk_ref, rbw_ref, qp_lim_ref,
    k_hbm, v_hbm, ks_hbm, vs_hbm, out_ref,
    k_vmem, v_vmem, ks_vmem, vs_vmem,
    near_k_vmem, near_v_vmem, near_ks_vmem, near_vs_vmem,
    k_rel_T_scr, acc_pr_scr, m_pr_scr, l_pr_scr, acc_nr_scr, m_nr_scr, l_nr_scr,
    far_sem, near_sem, *, head_axis, group_axis, seqs, q_pad, q_tokens, emit_q,
    scale_log2, one_page, two_pages, int8_qk: bool = False,
    vm_hbm=None, vm_vmem=None, near_vm_vmem=None,
):
    """Stage 2. Each (head, group) grid program owns S consecutive sequences."""
    h = pl.program_id(head_axis)
    first_b = pl.program_id(group_axis) * seqs  # Index into this launch's SMEM rows
    hbm = k_hbm, v_hbm, ks_hbm, vs_hbm
    ring_dma = k_vmem, v_vmem, ks_vmem, vs_vmem
    near_dma = near_k_vmem, near_v_vmem, near_ks_vmem, near_vs_vmem
    ring = (*ring_dma, vm_vmem) if vm_vmem is not None else ring_dma
    near = (*near_dma, near_vm_vmem) if near_vm_vmem is not None else near_dma
    pr_scr = acc_pr_scr, m_pr_scr, l_pr_scr
    nr_scr = acc_nr_scr, m_nr_scr, l_nr_scr

    # Inactive 16-row panels must be finite zeros: the MXU contracts ALL 128
    # columns, even if only Q*16 of r_blk's columns can be nonzero.
    @pl.when(q_tokens < 8)
    def _clear_unused():
        k_rel_T_scr[q_tokens * D_REL:, :] = jnp.zeros(((8 - q_tokens) * D_REL, 2048),
                                                      jnp.bfloat16)

    def far_copy(op, b, start_col, layer, s):
        # nfar <= F-start_col. Every caller supplies 0 <= s < nfar.
        phys = far_bt_smem[b, start_col + s]  # SMEM -> scalar register
        op(*hbm, *ring_dma, far_sem, layer, phys, h, s & _PR_DMA_SLOT_MASK,
           vm_hbm=vm_hbm, vm_vmem=vm_vmem)

    def prologue(sb):
        b = first_b + sb
        nfar, count = seq_meta_smem[b, 0], seq_meta_smem[b, 5]
        layer, start_col = seq_meta_smem[b, 6], seq_meta_smem[b, 7]
        bank = sb & 1
        def prefetch(s, _):
            @pl.when(s < nfar)
            def _issue():
                far_copy(_start_far_page_dma_5d, b, start_col, layer, s)
        _PR_PROLOGUE(prefetch, None)
        @pl.when(count > 0)
        def _start0():
            _start_far_page_dma_5d(*hbm, *near_dma, near_sem, layer,
                                   seq_meta_smem[b, 1], h, (bank, 0),
                                   vm_hbm=vm_hbm, vm_vmem=near_vm_vmem)
        @pl.when(count > 4)
        def _start1():
            _start_far_page_dma_5d(*hbm, *near_dma, near_sem, layer,
                                   seq_meta_smem[b, 2], h, (bank, 1),
                                   vm_hbm=vm_hbm, vm_vmem=near_vm_vmem)

    prologue(jnp.int32(0))  # First sequence only; later starts overlap the preceding Near.
    def sequence(sb, _):
        b, bank = first_b + sb, sb & 1
        nfar, count = seq_meta_smem[b, 0], seq_meta_smem[b, 5]
        near_k_start = seq_meta_smem[b, 3]
        layer, start_col = seq_meta_smem[b, 6], seq_meta_smem[b, 7]
        q = q_ref[0, 0, sb, :, :]  # (R,128) bf16, VMEM -> VREG
        q_arg = _quantize_q_i8(q, scale_log2) if int8_qk else q

        def start(s):
            far_copy(_start_far_page_dma_5d, b, start_col, layer, s)
        def wait(s):
            far_copy(_wait_far_page_dma_5d, b, start_col, layer, s)
        def consume_two(s, state):
            wait(s)
            wait(s + 1)
            slots = s & _PR_DMA_SLOT_MASK, (s + 1) & _PR_DMA_SLOT_MASK
            return two_pages(lambda: q_arg, ring, slots, state, scale_log2)
        def consume_one(s, state):
            wait(s)
            return one_page(lambda: q_arg, ring, (s & _PR_DMA_SLOT_MASK,), state, scale_log2)

        n_steady = jnp.maximum(nfar - _PR_PREFETCH_DEPTH, 0)
        n_pairs = n_steady >> 1
        def steady_pair(i, state):
            s = 2 * i
            start(s + _PR_PREFETCH_DEPTH)
            start(s + _PR_PREFETCH_DEPTH + 1)
            return consume_two(s, state)
        def steady_single(s, state):
            start(s + _PR_PREFETCH_DEPTH)
            return consume_one(s, state)
        state = jax.lax.fori_loop(0, n_pairs, steady_pair, _empty_stats(q_pad))
        state = jax.lax.fori_loop(2 * n_pairs, n_steady, steady_single, state)

        n_drain = nfar - n_steady
        def drain_pair(i, state):
            return consume_two(n_steady + 2 * i, state)
        state = jax.lax.fori_loop(0, n_drain >> 1, drain_pair, state)
        def spill_pr(c):
            a, m, l = c
            _write_stats(pr_scr, (a, m, _sum_lanes(l)))
        @pl.when((n_drain & 1) != 0)
        def _odd_drain():
            spill_pr(consume_one(nfar - 1, state))
        @pl.when((n_drain & 1) == 0)
        def _even_drain():
            spill_pr(state)

        @pl.when(sb + 1 < seqs)
        def _next_sequence():
            prologue(sb + 1)  # HBM -> VMEM while this sequence computes Near + merge

        def chunk(ci, state):
            return _near_chunk(ci, bank, near, k_rel_T_scr,
                               q_ref[0, 0, sb, :, :],
                               r_blk_ref[0, 0, sb, :, :], qp_lim_ref[0, 0, sb, :, :],
                               near_k_start, state, scale_log2)

        @pl.when(count == 0)
        def _no_near():
            _write_stats(nr_scr, _empty_stats(q_pad))
        @pl.when(count > 0)
        def _page0():
            _build_k_rel_T(rbw_ref, k_rel_T_scr, q_pos_smem, b, near_k_start, emit_q)
            _wait_far_page_dma_5d(*hbm, *near_dma, near_sem, layer,
                                  seq_meta_smem[b, 1], h, (bank, 0),
                                  vm_hbm=vm_hbm, vm_vmem=near_vm_vmem)
            c = chunk(0, _empty_stats(q_pad))
            c = chunk(1, c)
            c = chunk(2, c)
            _write_stats(nr_scr, chunk(3, c))
        @pl.when(count > 4)
        def _page1():
            _wait_far_page_dma_5d(*hbm, *near_dma, near_sem, layer,
                                  seq_meta_smem[b, 2], h, (bank, 1),
                                  vm_hbm=vm_hbm, vm_vmem=near_vm_vmem)
            _write_stats(nr_scr, chunk(4, _read_stats(nr_scr)))
        def optional_chunk(ci):
            @pl.when(count > ci)
            def _part():
                _write_stats(nr_scr, chunk(ci, _read_stats(nr_scr)))
        optional_chunk(5)
        optional_chunk(6)
        optional_chunk(7)

        m0 = m_init_ref[0, 0, sb, :, :]
        mp, mn = m_pr_scr[...], m_nr_scr[...]
        m_all = jnp.maximum(jnp.maximum(m0, mp), mn)  # (R,128) fp32
        w0, wp, wn = jnp.exp2(m0 - m_all), jnp.exp2(mp - m_all), jnp.exp2(mn - m_all)
        l_all = (l_init_ref[0, 0, sb, :, :] * w0 + l_pr_scr[...] * wp
                 + _sum_lanes(l_nr_scr[...]) * wn)
        acc_all = acc_init_ref[0, 0, sb, :, :] * w0 + acc_pr_scr[...] * wp + acc_nr_scr[...] * wn
        out_ref[0, 0, sb, :, :] = (acc_all / jnp.maximum(l_all, 1e-12)).astype(jnp.bfloat16)
    jax.lax.fori_loop(0, seqs, sequence, None)


def fused_priv_far_and_near_kernel(
    far_bt_smem, seq_meta_smem, q_pos_smem,
    q_ref, acc_init_ref, m_init_ref, l_init_ref, r_blk_ref, rbw_ref, qp_lim_ref,
    k_hbm, v_hbm, ks_hbm, vs_hbm, out_ref,
    k_vmem, v_vmem, ks_vmem, vs_vmem,
    near_k_vmem, near_v_vmem, near_ks_vmem, near_vs_vmem,
    k_rel_T_scr, acc_pr_scr, m_pr_scr, l_pr_scr, acc_nr_scr, m_nr_scr, l_nr_scr,
    far_sem, near_sem, *, head_axis, group_axis, seqs, q_pad, q_tokens, emit_q,
    scale_log2, one_page, two_pages, int8_qk: bool = False,
):
    _fused_priv_far_and_near_body(
        far_bt_smem, seq_meta_smem, q_pos_smem,
        q_ref, acc_init_ref, m_init_ref, l_init_ref, r_blk_ref, rbw_ref, qp_lim_ref,
        k_hbm, v_hbm, ks_hbm, vs_hbm, out_ref,
        k_vmem, v_vmem, ks_vmem, vs_vmem,
        near_k_vmem, near_v_vmem, near_ks_vmem, near_vs_vmem,
        k_rel_T_scr, acc_pr_scr, m_pr_scr, l_pr_scr, acc_nr_scr, m_nr_scr, l_nr_scr,
        far_sem, near_sem, head_axis=head_axis, group_axis=group_axis, seqs=seqs,
        q_pad=q_pad, q_tokens=q_tokens, emit_q=emit_q, scale_log2=scale_log2,
        one_page=one_page, two_pages=two_pages, int8_qk=int8_qk,
    )


def fused_priv_far_and_near_kernel_for(
    far_bt_smem, seq_meta_smem, q_pos_smem,
    q_ref, acc_init_ref, m_init_ref, l_init_ref, r_blk_ref, rbw_ref, qp_lim_ref,
    k_hbm, v_hbm, ks_hbm, vs_hbm, vm_hbm, out_ref,
    k_vmem, v_vmem, ks_vmem, vs_vmem, vm_vmem,
    near_k_vmem, near_v_vmem, near_ks_vmem, near_vs_vmem, near_vm_vmem,
    k_rel_T_scr, acc_pr_scr, m_pr_scr, l_pr_scr, acc_nr_scr, m_nr_scr, l_nr_scr,
    far_sem, near_sem, *, head_axis, group_axis, seqs, q_pad, q_tokens, emit_q,
    scale_log2, one_page, two_pages, int8_qk: bool = False,
):
    _fused_priv_far_and_near_body(
        far_bt_smem, seq_meta_smem, q_pos_smem,
        q_ref, acc_init_ref, m_init_ref, l_init_ref, r_blk_ref, rbw_ref, qp_lim_ref,
        k_hbm, v_hbm, ks_hbm, vs_hbm, out_ref,
        k_vmem, v_vmem, ks_vmem, vs_vmem,
        near_k_vmem, near_v_vmem, near_ks_vmem, near_vs_vmem,
        k_rel_T_scr, acc_pr_scr, m_pr_scr, l_pr_scr, acc_nr_scr, m_nr_scr, l_nr_scr,
        far_sem, near_sem, head_axis=head_axis, group_axis=group_axis, seqs=seqs,
        q_pad=q_pad, q_tokens=q_tokens, emit_q=emit_q, scale_log2=scale_log2,
        one_page=one_page, two_pages=two_pages, int8_qk=int8_qk,
        vm_hbm=vm_hbm, vm_vmem=vm_vmem, near_vm_vmem=near_vm_vmem,
    )


def _kv_elem_bytes(kv_dtype: jnp.dtype) -> int:
    bits = jnp.iinfo(kv_dtype).bits if jnp.issubdtype(kv_dtype, jnp.integer) else jnp.finfo(kv_dtype).bits
    return max(1, int(bits) // 8)


def _build_shared_far_cost_estimate(
    h_kv: int,
    q_aligned: int,
    head_dim: int,
    page_size: int,
    est_pages: int,
    kv_dtype: jnp.dtype,
    scale_tile_elems: int | None = None,
) -> pl.CostEstimate:
    """Estimate the independent shared-prefix call for the XLA scheduler."""
    elem_b = _kv_elem_bytes(kv_dtype)
    kv_page_b = page_size * head_dim * elem_b
    sc_elems = (8 * page_size) if scale_tile_elems is None else int(scale_tile_elems)
    flops = int(h_kv * est_pages * (4 * q_aligned * page_size * head_dim + 6 * q_aligned * page_size))
    trans = int(h_kv * est_pages * (q_aligned * page_size + q_aligned))
    bytes_acc = int(
        h_kv * est_pages * (2 * kv_page_b + 2 * sc_elems * 2)
        + h_kv * q_aligned * head_dim * 2
        + h_kv * q_aligned * (head_dim + 256) * 4
    )
    return pl.CostEstimate(flops=flops, transcendentals=trans, bytes_accessed=bytes_acc)


def _build_fused_stage2_cost_estimate(
    bsz, h_kv, q_pad, head_dim, page_size, est_priv_pages, kv_dtype, sc_bytes_per_tok: int = 4
):
    """Scheduling estimate, not a page count: both kernels use SMEM counts."""
    rows = bsz * h_kv * q_pad
    tokens = (est_priv_pages + 2) * page_size
    flops = rows * (tokens * (4 * head_dim + 6) + 2 * head_dim * 2 * page_size)
    kv_bytes = bsz * h_kv * tokens * (2 * head_dim * _kv_elem_bytes(kv_dtype) + sc_bytes_per_tok)
    io_bytes = rows * head_dim * (3 * 2 + 4 * 4) + 16 * 7168 * 2
    return pl.CostEstimate(flops=flops, transcendentals=rows * (tokens + 4),
                           bytes_accessed=kv_bytes + io_bytes)


def _ring_scratch(prefix, pools):
    """Static on-chip page buffers. Never allocate scratch from an SMEM length."""
    k, v, ks, vs = pools[:4]
    pd = (*prefix, BLOCKSPEC_PAGE_SIZE, HEAD_DIM)
    sp = (*prefix, *ks.shape[-2:])
    base = (pltpu.VMEM(pd, k.dtype), pltpu.VMEM(pd, v.dtype),
            pltpu.VMEM(sp, ks.dtype), pltpu.VMEM(sp, vs.dtype))
    if len(pools) == 5:
        vm = pools[4]
        return (*base, pltpu.VMEM((*prefix, 8, HEAD_DIM), vm.dtype))
    return base


def _launch_shared_prefix_chunk(q_stacked, pools, bt_1, meta_1, *, scale_log2, est_pages):
    """HBM (H,M,D) query slab. Split rows, not the page stream, for MQA."""
    has_vm = len(pools) == 5
    h_kv, rows, d = q_stacked.shape
    n_sub = (rows + _SH_SUB_ROWS - 1) // _SH_SUB_ROWS
    mqa_2core = h_kv == 1 and n_sub >= 2
    grid_g0 = 2 if mqa_2core else h_kv
    n_sub_local = (n_sub + 1) // 2 if mqa_2core else n_sub
    n_aligned = (2 if mqa_2core else 1) * n_sub_local * _SH_SUB_ROWS
    q_in = jnp.pad(q_stacked, ((0, 0), (0, n_aligned - rows), (0, 0)))
    shape = (grid_g0, n_sub_local, _SH_SUB_ROWS, d)
    q_4d = q_in.reshape(shape)  # HBM: contiguous stacked rows, no head transpose
    tile = pl.BlockSpec((1, n_sub_local, _SH_SUB_ROWS, d), lambda g0, *_: (g0, 0, 0, 0),
                        memory_space=pltpu.MemorySpace.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    ps = (_SH_STAGE_PAGES, BLOCKSPEC_PAGE_SIZE, d)
    sc_tile_2d = tuple(int(x) for x in pools[2].shape[-2:])
    ss = (_SH_STAGE_PAGES, *sc_tile_2d)
    scratch = (*_ring_scratch((_SH_STAGE_PAGES,), pools),
               pltpu.VMEM(ps, jnp.bfloat16), pltpu.VMEM(ps, jnp.bfloat16),
               pltpu.VMEM(ss, jnp.float32), pltpu.VMEM(ss, jnp.float32),
               *((pltpu.VMEM((_SH_STAGE_PAGES, 8, d), jnp.float32),) if has_vm else ()),
               pltpu.SemaphoreType.DMA((_SH_STAGE_PAGES,)))
    out = jax.ShapeDtypeStruct(shape, jnp.float32)
    kfn = shared_prefix_far_kernel_for if has_vm else shared_prefix_far_kernel
    in_specs = [tile] + [hbm] * len(pools)
    a, m, l = pl.pallas_call(
        functools.partial(kfn, head_stride=int(not mqa_2core),
                          n_sub_local=n_sub_local, prefetch_slots=_unroll(min(_SH_STAGE_PAGES, bt_1.shape[1])),
                          scale_log2=scale_log2),
        out_shape=(out, out, out),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2, grid=(grid_g0, 1), in_specs=in_specs,
            out_specs=(tile, tile, tile), scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            disable_bounds_checks=(not _is_tpu_interpret_active()),
        ),
        cost_estimate=_build_shared_far_cost_estimate(
            h_kv, n_aligned, d, BLOCKSPEC_PAGE_SIZE, est_pages, pools[0].dtype,
            scale_tile_elems=sc_tile_2d[0] * sc_tile_2d[1]),
        name="inkling2_v5p_shared_prefix_far_for" if has_vm else "inkling2_v5p_shared_prefix_far",
    )(bt_1, meta_1, q_4d, *pools)
    # Keep m/l replicated; avoid a strided HBM column extract just to broadcast
    # them again. The inter-stage merge is elementwise on this same H-major view.
    return tuple(x.reshape(h_kv, n_aligned, d)[:, :rows, :] for x in (a, m, l))


def _shared_prefix_far_pallas(q_hb, pools, shared_bt, n_shared, layer_i, *, scale_log2, est_pages):
    h, b, qr, d = q_hb.shape
    stacked = q_hb.reshape(h, b * qr, d)  # HBM view: 720 or 384 rows for the two cases
    meta = jnp.stack((n_shared, layer_i, jnp.int32(0), jnp.int32(0)))  # (4,) -> SMEM
    chunks = [
        _launch_shared_prefix_chunk(stacked[:, s:s + _SHARED_MAX_Q_ROWS, :], pools,
                                    shared_bt[None, :], meta, scale_log2=scale_log2,
                                    est_pages=est_pages)
        for s in range(0, b * qr, _SHARED_MAX_Q_ROWS)
    ]
    return tuple(jnp.concatenate(xs, axis=1).reshape(h, b, qr, d) for xs in zip(*chunks))


def _fused_priv_far_and_near_single_qtile(
    q_hb, acc_init, m_init_log2, l_init, r_blk, rbw_pad_rev_T, qp_lim, q_pos,
    far_bt, seq_meta, pools, *, scale_log2, int8_qk: bool = False,
):
    """Launch on one <=8-token query slice. Subdivide B if needed for SMEM."""
    h, b, qr, d = q_hb.shape
    q_pad = ((qr + 7) // 8) * 8
    q_tokens = q_pos.shape[1]
    f = far_bt.shape[1]
    max_b = max(1, _FAR_SMEM_MAX_BT_BYTES // (4 * (f + 16)))
    max_s = min(_PR_SEQS_PER_GROUP, 24 if q_pad > 48 else 32, max_b)
    seqs = min((b + 1) // 2 if h == 1 and b >= 2 else b, max_s)
    chunk_b = max_b // seqs * seqs  # Includes padding: G*S SMEM rows must fit.
    if b > chunk_b:
        parts = []
        for s in range(0, b, chunk_b):
            sl = slice(s, min(s + chunk_b, b))
            parts.append(_fused_priv_far_and_near_single_qtile(
                q_hb[:, sl], acc_init[:, sl], m_init_log2[:, sl], l_init[:, sl],
                r_blk[:, sl], rbw_pad_rev_T, qp_lim[sl], q_pos[sl], far_bt[sl],
                seq_meta[sl], pools, scale_log2=scale_log2, int8_qk=int8_qk))
        return jnp.concatenate(parts, axis=1)

    groups = (b + seqs - 1) // seqs
    b_pad = groups * seqs
    def group(x, fill=0):
        # (Hx,B,qr,128) -> (Hx,G,S,R,128). Zeros for dummy queries/rows.
        pad = ((0, 0), (0, b_pad - b), (0, q_pad - qr), (0, 0))
        return jnp.pad(x, pad, constant_values=fill).reshape(x.shape[0], groups, seqs, q_pad, d)

    # HBM -> SMEM via PrefetchScalarGridSpec. Dummy rows have no Far/near work.
    far_bt_smem = jnp.pad(far_bt, ((0, b_pad - b), (0, 0)))
    seq_meta_smem = jnp.pad(seq_meta, ((0, b_pad - b), (0, 0)))
    q_pos_smem = jnp.pad(q_pos, ((0, b_pad - b), (0, 8 - q_tokens)))
    lim = jnp.broadcast_to(qp_lim[None, :, :, None], (1, b, qr, d))  # head-independent
    head_major = h % 2 == 0
    head_axis, group_axis = (0, 1) if head_major else (1, 0)
    grid = (h, groups) if head_major else (groups, h)
    def tile_idx(i, j, *_):
        xy = (i, j)
        return xy[head_axis], xy[group_axis], 0, 0, 0
    def lim_idx(i, j, *_):
        return 0, (i, j)[group_axis], 0, 0, 0

    block = (1, 1, seqs, q_pad, d)
    tile = pl.BlockSpec(block, tile_idx, memory_space=pltpu.MemorySpace.VMEM)
    lim_tile = pl.BlockSpec(block, lim_idx, memory_space=pltpu.MemorySpace.VMEM)
    weight_tile = pl.BlockSpec((D_REL, 7168), lambda *_: (0, 0),
                               memory_space=pltpu.MemorySpace.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    scratch = (*_ring_scratch((_PR_NUM_DMA_SLOTS,), pools),
               *_ring_scratch((2, 2), pools), pltpu.VMEM((128, 2048), jnp.bfloat16),
               *(pltpu.VMEM((q_pad, d), jnp.float32) for _ in range(6)),
               pltpu.SemaphoreType.DMA((_PR_NUM_DMA_SLOTS,)), pltpu.SemaphoreType.DMA((2, 2)))
    # INT8-QK: 256-token chunks avoid VREG spills for q_pad <= 32 (1.18-1.23x vs BF16, 1.35-1.41x vs f7d4773);
    # for q_pad == 48 (Q=6..8), 512-token chunks halve VPU exp2/rescale passes while beating BF16 by 1.04-1.06x.
    width = (
        (_FAR_SUB_PAGE_CHUNK if q_pad <= 32 else 512)
        if (int8_qk and q_pad <= _PR_CHUNK_512_MAX_Q_ROWS)
        else (512 if q_pad <= _PR_CHUNK_512_MAX_Q_ROWS else _FAR_SUB_PAGE_CHUNK)
    )
    pipeline = q_pad <= _PR_PIPELINED_MAX_Q_ROWS
    has_vm = len(pools) == 5
    kfn = fused_priv_far_and_near_kernel_for if has_vm else fused_priv_far_and_near_kernel
    in_specs = [tile, tile, tile, tile, tile, weight_tile, lim_tile] + [hbm] * len(pools)
    k_name = "inkling2_v5p_fused_priv_far_and_near"
    if int8_qk:
        k_name += "_i8qk"
    if has_vm:
        k_name += "_for"
    out_shape = (h, groups, seqs, q_pad, d)
    out = pl.pallas_call(
        functools.partial(kfn,
                          head_axis=head_axis, group_axis=group_axis, seqs=seqs, q_pad=q_pad,
                          q_tokens=q_tokens, emit_q=_unroll(q_tokens), scale_log2=scale_log2,
                          one_page=_make_page_stream(1, width, pipeline, int8_qk=int8_qk),
                          two_pages=_make_page_stream(2, width, pipeline, int8_qk=int8_qk),
                          int8_qk=int8_qk),
        out_shape=jax.ShapeDtypeStruct(out_shape, jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3, grid=grid,
            in_specs=in_specs,
            out_specs=tile, scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel"),
            disable_bounds_checks=(not _is_tpu_interpret_active()),
        ),
        cost_estimate=_build_fused_stage2_cost_estimate(
            b, h, q_pad, d, BLOCKSPEC_PAGE_SIZE, max(1, f // 2), pools[0].dtype,
            sc_bytes_per_tok=(4 if int(pools[2].shape[-1]) == 128 else 32)),
        name=k_name,
    )(far_bt_smem, seq_meta_smem, q_pos_smem, group(q_hb), group(acc_init),
      group(m_init_log2, NEG_INF), group(l_init), group(r_blk), rbw_pad_rev_T,
      group(lim), *pools)
    return out.reshape(h, b_pad, q_pad, d)[:, :b, :qr, :]  # HBM bf16, no group/tile padding


def _fused_priv_far_and_near_pallas(
    q_hb, acc_init, m_init_log2, l_init, r_hb, rbw_pad_rev_T, qp_lim,
    q_positions, far_bt, seq_meta, pools, *, scale_log2, int8_qk: bool = False,
):
    h, b, q_len, ratio, _ = r_hb.shape
    q_step = (q_len if q_len <= 8 and q_len * ratio <= _PR_SEQ_MAX_Q_ROWS
              else max(1, min(8, _PR_PIPELINED_MAX_Q_ROWS // ratio)))
    out = []
    for first in range(0, q_len, q_step):
        end = min(first + q_step, q_len)
        # Each relative query row uses only its own group of 16 MXU K-columns.
        eye_q = jnp.eye(end - first, 8, dtype=jnp.bfloat16)  # (Qt,8)
        r_blk = (r_hb[:, :, first:end, :, None, :] * eye_q[None, None, :, None, :, None]
                 ).reshape(h, b, (end - first) * ratio, 128)
        sl = slice(first * ratio, end * ratio)
        out.append(_fused_priv_far_and_near_single_qtile(
            q_hb[:, :, sl], acc_init[:, :, sl], m_init_log2[:, :, sl], l_init[:, :, sl],
            r_blk, rbw_pad_rev_T, qp_lim[:, sl], q_positions[:, first:end],
            far_bt, seq_meta, pools, scale_log2=scale_log2, int8_qk=int8_qk))
    return jnp.concatenate(out, axis=2)


def _compute_rel_bias_fast(r_hb, rel_bias_w, q_positions, k_positions):
    """Exact position gather, including for Q=8 with gaps. No window-slicing loop."""
    h, b, q_len, ratio, _ = r_hb.shape
    extent = min(REL_EXTENT, rel_bias_w.shape[0])
    w = jnp.pad(rel_bias_w[:extent].astype(jnp.bfloat16), ((0, 1), (0, 0)))
    dist = q_positions[:, :, None] - k_positions[:, None, :]  # (B,Q,K) i32
    idx = jnp.where((k_positions[:, None, :] >= 0) & (dist >= 0) & (dist < extent),
                    dist, extent)
    # Last row is a true zero vector for out-of-window distances, not a clipped
    # copy of W[1023]. The hot current-step gather has only B*Q*Q vectors.
    vec = w[idx]  # (B,Q,K,16) bf16
    rb = jnp.einsum("hbqgr,bqkr->hbqgk", r_hb, vec, preferred_element_type=jnp.float32)
    return rb.reshape(h, b, q_len * ratio, k_positions.shape[1])


def _current_and_sink(q_hb, r_hb, sinks, rel_bias_w, q_positions, k_new, v_new, scale_log2):
    """Current KV and sink triple, independent of the shared-prefix custom call."""
    h, b, q_len, ratio, _ = r_hb.shape
    shape = (h, b, q_len * ratio)
    sink_m = (sinks.astype(jnp.float32).reshape(b, q_len, h, ratio)
              .transpose(2, 0, 1, 3).reshape(shape) * LOG2E)
    if k_new is None or v_new is None:
        return jnp.zeros_like(q_hb, dtype=jnp.float32), sink_m, jnp.ones_like(sink_m)
    kc = k_new.astype(jnp.bfloat16).transpose(2, 0, 1, 3)  # (H,B,Q,128)
    vc = v_new.astype(jnp.bfloat16).transpose(2, 0, 1, 3)
    rb = _compute_rel_bias_fast(r_hb, rel_bias_w, q_positions, q_positions)
    lg = (jnp.einsum("hbqd,hbkd->hbqk", q_hb, kc, preferred_element_type=jnp.float32)
          * scale_log2 + rb * LOG2E)  # (H,B,Q*g,Q) fp32
    pos_g = jnp.repeat(q_positions, ratio, axis=1)
    ok = pos_g[:, :, None] >= q_positions[:, None, :]  # (B,Q*g,Q)
    lg = jnp.where(ok[None], lg, NEG_INF)
    mc = jnp.max(lg, axis=-1)
    p = jnp.where(ok[None], jnp.exp2(lg - mc[..., None]), 0.0)
    ac = jnp.einsum("hbqk,hbkd->hbqd", p.astype(jnp.bfloat16), vc,
                    preferred_element_type=jnp.float32)
    m = jnp.maximum(mc, sink_m)
    wc = jnp.exp2(mc - m)
    return ac * wc[..., None], m, jnp.sum(p, axis=-1) * wc + jnp.exp2(sink_m - m)


def _head_table(block_tables, h):
    """(B,F) shared across heads, or already (B,H,F)."""
    if block_tables.ndim == 2:
        b, f = block_tables.shape
        return jnp.broadcast_to(block_tables[:, None, :], (b, h, f))
    return block_tables


def _flat_page_scales_3d(sc_4d: jax.Array, page_size: int) -> jax.Array:
    """Normalize `(num_pages, H_kv, 8, 128)` or `(num_pages, H_kv, 8, P)` into `(num_pages, H_kv, P)`."""
    if int(sc_4d.shape[-2]) > 1 and int(sc_4d.shape[-2]) * int(sc_4d.shape[-1]) == page_size:
        return sc_4d.reshape(*sc_4d.shape[:-2], page_size)
    return sc_4d[..., 0, :]


def _singleton_far(q_h, pools, bt, counts, scale_log2, v_means_4d=None, *, skip_zero_pages: bool = False):
    """No-while XLA path for a single query sequence and KV head.

    Reduce independent per-page triples in parallel. Inactive logical entries
    select a live ID, then contribute zero mass; an empty stream reads no page.
    """
    _, _, rows, d = q_h.shape
    kp, vp, ksc_raw, vsc_raw = pools[:4]
    page_size = int(kp.shape[-2])
    ksc = _flat_page_scales_3d(ksc_raw, page_size)
    vsc = _flat_page_scales_3d(vsc_raw, page_size)
    def empty(_):
        return (jnp.zeros((1, 1, rows, d), jnp.float32),
                jnp.full((1, 1, rows), NEG_INF, jnp.float32),
                jnp.zeros((1, 1, rows), jnp.float32))
    def reduce_pages(_):
        live = jnp.arange(bt.shape[-1]) < counts[0]  # (F,) bool
        if skip_zero_pages:
            live = live & (bt[0, 0] > 0)
        ids = jnp.where(live, bt[0, 0], bt[0, 0, 0])
        k = kp[ids, 0].astype(jnp.bfloat16)  # (F,P,D)
        ks = jnp.where(live[:, None], ksc[ids, 0, :].astype(jnp.float32), 0.0)
        score = (jnp.einsum("rd,fpd->frp", q_h[0, 0], k, preferred_element_type=jnp.float32)
                 * (ks[:, None, :] * scale_log2))
        maximum = jnp.where(live[:, None], jnp.max(score, axis=2), NEG_INF)
        prob = jnp.where(live[:, None, None],
                         jnp.exp2(jnp.where(live[:, None, None], score, NEG_INF)
                                  - maximum[..., None]), 0.0)
        vs = jnp.where(live[:, None], vsc[ids, 0, :].astype(jnp.float32), 0.0)
        a = jnp.einsum("frp,fpd->frd", (prob * vs[:, None, :]).astype(jnp.bfloat16),
                       vp[ids, 0].astype(jnp.bfloat16), preferred_element_type=jnp.float32)
        p_mass = jnp.sum(prob, axis=2)  # (F, rows)
        if v_means_4d is not None:
            vm = jnp.where(live[:, None], v_means_4d[ids, 0, 0, :].astype(jnp.float32), 0.0)  # (F, D)
            a = a + p_mass[..., None] * vm[:, None, :]
        m = jnp.max(maximum, axis=0)
        w = jnp.where(live[:, None], jnp.exp2(maximum - m[None, :]), jnp.float32(0.0))  # (F,rows) fp32
        return (jnp.sum(a * w[..., None], axis=0)[None, None], m[None, None],
                jnp.sum(p_mass * w, axis=0)[None, None])
    has_live = (counts[0] > 0) & (jnp.any((jnp.arange(bt.shape[-1]) < counts[0]) & (bt[0, 0] > 0)) if skip_zero_pages else jnp.bool_(True))
    return jax.lax.cond(has_live, reduce_pages, empty, None)


def _far_pages_xla_ref(
    q_h: jax.Array,
    k_pages_4d: jax.Array,
    v_pages_4d: jax.Array,
    k_scales_4d: jax.Array,
    v_scales_4d: jax.Array,
    block_tables: jax.Array,
    num_far_pages: jax.Array,
    *,
    scale_log2: float,
    v_means_4d: jax.Array | None = None,
    skip_zero_pages: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact pure-JAX reference for Far paged attention returning `(acc, m_log2, l)`."""
    bsz, h_kv, q_grp, head_dim = q_h.shape
    max_pages = int(block_tables.shape[-1])
    if max_pages == 0:
        return (jnp.zeros(q_h.shape, jnp.float32),
                jnp.full(q_h.shape[:-1], NEG_INF, jnp.float32),
                jnp.zeros(q_h.shape[:-1], jnp.float32))
    bt = jnp.clip(_head_table(block_tables.astype(jnp.int32), h_kv), 0, k_pages_4d.shape[0] - 1)
    heads = jnp.arange(h_kv, dtype=jnp.int32)
    nfar_i32 = jnp.clip(num_far_pages.astype(jnp.int32), 0, max_pages)
    active_pages = jnp.max(nfar_i32)
    q_bf16 = q_h.astype(jnp.bfloat16)
    page_size = int(k_pages_4d.shape[-2])

    if bsz == 1 and h_kv == 1:
        return _singleton_far(q_bf16, (k_pages_4d, v_pages_4d, k_scales_4d, v_scales_4d),
                              bt, nfar_i32, scale_log2, v_means_4d=v_means_4d, skip_zero_pages=skip_zero_pages)

    ks_3d = _flat_page_scales_3d(k_scales_4d, page_size)
    vs_3d = _flat_page_scales_3d(v_scales_4d, page_size)

    def _one_seq(q_b, bt_b, nfar_b):
        def _page_step(p_idx, carry):
            acc_prev, m_prev, l_prev = carry

            def _do_page(c):
                a_p, m_p, l_p = c
                live = p_idx < nfar_b
                col = jnp.minimum(p_idx, jnp.maximum(nfar_b - 1, 0))
                phys = bt_b[:, col]  # (H,) bounded physical IDs, one per head
                live_h = (live & (phys > 0)) if skip_zero_pages else jnp.broadcast_to(live, (h_kv,))
                kp = k_pages_4d[phys, heads].astype(jnp.bfloat16)
                ks = jnp.where(live_h[:, None], ks_3d[phys, heads, :].astype(jnp.float32), 0.0) * scale_log2
                lg = jnp.einsum("hqd,hpd->hqp", q_b, kp, preferred_element_type=jnp.float32) * ks[:, None, :]
                lg = jnp.where(live_h[:, None, None], lg, jnp.float32(NEG_INF))
                m_c = jnp.max(lg, axis=-1)
                m_new = jnp.maximum(m_p, m_c)
                alpha = jnp.where(m_p > jnp.float32(-1e29), jnp.exp2(m_p - m_new), jnp.float32(0.0))
                probs = jnp.where(live_h[:, None, None], jnp.exp2(lg - m_new[:, :, None]), jnp.float32(0.0))
                p_mass = jnp.sum(probs, axis=-1)  # (H, q_grp)
                vs = jnp.where(live_h[:, None], vs_3d[phys, heads, :].astype(jnp.float32), 0.0)
                p_vs = (probs * vs[:, None, :]).astype(jnp.bfloat16)
                vp = v_pages_4d[phys, heads].astype(jnp.bfloat16)
                pv = jnp.einsum("hqp,hpd->hqd", p_vs, vp, preferred_element_type=jnp.float32)
                if v_means_4d is not None:
                    vm = jnp.where(live_h[:, None], v_means_4d[phys, heads, 0, :].astype(jnp.float32), 0.0)  # (H, D)
                    pv = pv + p_mass[:, :, None] * vm[:, None, :]
                return a_p * alpha[:, :, None] + pv, m_new, l_p * alpha + p_mass

            return jax.lax.cond(p_idx < nfar_b, _do_page, lambda c: c, (acc_prev, m_prev, l_prev))

        init = (
            jnp.zeros((h_kv, q_grp, head_dim), dtype=jnp.float32),
            jnp.full((h_kv, q_grp), jnp.float32(NEG_INF), dtype=jnp.float32),
            jnp.zeros((h_kv, q_grp), dtype=jnp.float32),
        )
        return jax.lax.fori_loop(jnp.int32(0), active_pages, _page_step, init)

    return jax.vmap(_one_seq)(q_bf16, bt, nfar_i32)


def _output_hb(out_hb, q_len, ratio, gate):
    """Return (B,Q,Hq,D) bf16; the bf16 rounding *before* the FP32 gate matters."""
    h, b, _, d = out_hb.shape
    out = (out_hb.reshape(h, b, q_len, ratio, d).transpose(1, 2, 0, 3, 4)
           .reshape(b, q_len, h * ratio, d).astype(jnp.bfloat16))
    if gate is not None:
        flat = out.reshape(b, q_len, h * ratio * d).astype(jnp.float32)
        out = (flat * jax.nn.sigmoid(gate.astype(jnp.float32))).astype(jnp.bfloat16).reshape(out.shape)
    return out


def _global_paged_attention_v3_xla_fallback(
    q: jax.Array,
    r: jax.Array,
    sinks: jax.Array,
    rel_bias_w: jax.Array,
    k_pages_5d: jax.Array,
    v_pages_5d: jax.Array,
    k_scales_5d: jax.Array,
    v_scales_5d: jax.Array,
    block_tables: jax.Array,
    q_positions: jax.Array,
    seq_lens: jax.Array,
    *,
    k_new: jax.Array | None,
    v_new: jax.Array | None,
    layer_idx: jax.Array | int | None,
    gate: jax.Array | None,
    q_unrotated: jax.Array | None,
    near_k_ring: jax.Array | None,
    near_v_ring: jax.Array | None,
    near_k_sc: jax.Array | None,
    near_v_sc: jax.Array | None,
    near_ring_pos: jax.Array | None,
    far_block_tables: jax.Array | None,
    v_means_rot_5d: jax.Array | None = None,
    v_is_fwht_rotated: bool = False,
    v_new_is_fwht_rotated: bool = False,
) -> jax.Array:
    """Pure-JAX fallback for CPU execution or specialized ring/unrotated modes."""
    if v_new_is_fwht_rotated and not v_is_fwht_rotated:
        raise ValueError(
            "v_new_is_fwht_rotated=True requires v_is_fwht_rotated=True so current-step V "
            "and cached V pages live in the same Hadamard basis"
        )
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = int(k_pages_5d.shape[2])
    page_size = int(k_pages_5d.shape[3])
    max_pages = int(block_tables.shape[-1])
    g_ratio = h_q // h_kv
    q_grp = q_len * g_ratio
    scale = 1.0 / math.sqrt(head_dim)
    scale_log2 = float(scale * LOG2E)

    li = jnp.clip(jnp.asarray(0 if layer_idx is None else layer_idx, dtype=jnp.int32), 0, k_pages_5d.shape[0] - 1)
    kp_4d = k_pages_5d[li]
    vp_4d = v_pages_5d[li]
    ks_4d = k_scales_5d[li]
    vs_4d = v_scales_5d[li]
    vm_4d = v_means_rot_5d[li] if v_means_rot_5d is not None else None

    q_h = q.reshape(bsz, q_len, h_kv, g_ratio, head_dim).transpose(0, 2, 1, 3, 4).reshape(bsz, h_kv, q_grp, head_dim)
    q_pos_min = jnp.min(q_positions, axis=1).astype(jnp.int32)
    num_far_pages = global_num_far_pages_v3(q_pos_min, page_size=page_size)
    far_bt = block_tables if far_block_tables is None else far_block_tables
    far_count = (
        jnp.minimum(
            jnp.minimum(num_far_pages, int(far_bt.shape[-1])),
            jnp.sum(far_bt > 0, axis=-1).astype(jnp.int32),
        )
        if (far_block_tables is not None and far_bt.ndim == 2)
        else num_far_pages
    )

    acc_far, m_far_log2, l_far = _far_pages_xla_ref(
        q_h, kp_4d, vp_4d, ks_4d, vs_4d, far_bt, far_count, scale_log2=scale_log2,
        v_means_4d=vm_4d, skip_zero_pages=(far_block_tables is not None),
    )

    if q_unrotated is not None:
        q_h = q_unrotated.reshape(bsz, q_len, h_kv, g_ratio, head_dim).transpose(0, 2, 1, 3, 4).reshape(
            bsz, h_kv, q_grp, head_dim
        )

    near_k_start = num_far_pages * page_size
    q_pos_g = jnp.repeat(q_positions, g_ratio, axis=1)
    prior_limit_1d = q_pos_min if (k_new is not None and v_new is not None) else seq_lens
    k_pos = near_k_start[:, None] + jnp.arange(2 * page_size, dtype=jnp.int32)[None, :]
    dist = q_pos_g[:, :, None] - k_pos[:, None, :]
    near_key_ok = (k_pos < prior_limit_1d[:, None]) & (k_pos <= jnp.max(q_positions, axis=1)[:, None])

    if near_k_ring is not None:
        assert near_v_ring is not None and near_k_sc is not None and near_v_sc is not None
        slot_u = jnp.mod(k_pos, 2 * page_size)
        kn_bf16 = jnp.take_along_axis(near_k_ring, slot_u[:, None, :, None], axis=2).astype(jnp.bfloat16)
        vn_bf16 = jnp.take_along_axis(near_v_ring, slot_u[:, None, :, None], axis=2).astype(jnp.bfloat16)
        ks_f32 = jnp.take_along_axis(near_k_sc, slot_u[:, None, :], axis=2).astype(jnp.float32)
        vs_f32 = jnp.take_along_axis(near_v_sc, slot_u[:, None, :], axis=2).astype(jnp.float32)
        if near_ring_pos is not None:
            near_key_ok = near_key_ok & (jnp.take_along_axis(near_ring_pos, slot_u, axis=1) == k_pos)
    else:
        # The logical columns are saturated independently of the physical pool.
        # The advanced head index also supports an explicitly per-head table.
        cols = jnp.minimum(num_far_pages[:, None] + jnp.arange(2)[None, :], max_pages - 1)
        pids = jnp.take_along_axis(_head_table(block_tables, h_kv), cols[:, None, :], axis=2)
        pids = jnp.clip(pids.astype(jnp.int32), 0, kp_4d.shape[0] - 1)  # (B,H,2)
        hi = jnp.arange(h_kv)[None, :, None]
        kv_shape = (bsz, h_kv, 2 * page_size, head_dim)
        sc_shape = kv_shape[:-1]
        kn_bf16 = kp_4d[pids, hi].reshape(kv_shape).astype(jnp.bfloat16)
        vn_bf16 = vp_4d[pids, hi].reshape(kv_shape).astype(jnp.bfloat16)
        ks_3d_fb = _flat_page_scales_3d(ks_4d, page_size)
        vs_3d_fb = _flat_page_scales_3d(vs_4d, page_size)
        ks_f32 = ks_3d_fb[pids, hi, :].reshape(sc_shape).astype(jnp.float32)
        vs_f32 = vs_3d_fb[pids, hi, :].reshape(sc_shape).astype(jnp.float32)

    valid_near = near_key_ok[:, None, :] & (dist >= 0)
    ks_safe = jnp.where(valid_near[:, None, :, :], ks_f32[:, :, None, :], 0.0)
    vs_safe = jnp.where(valid_near[:, None, :, :], vs_f32[:, :, None, :], 0.0)
    r_hb = r.astype(jnp.bfloat16).reshape(bsz, q_len, h_kv, g_ratio, r.shape[-1]).transpose(2, 0, 1, 3, 4)
    rb = _compute_rel_bias_fast(r_hb, rel_bias_w, q_positions, k_pos).transpose(1, 0, 2, 3) * LOG2E
    near_lg_log2 = (
        jnp.einsum("bhqd,bhkd->bhqk", q_h.astype(jnp.bfloat16), kn_bf16, preferred_element_type=jnp.float32)
        * (ks_safe * scale_log2)
        + rb
    )
    near_lg_log2 = jnp.where(valid_near[:, None, :, :], near_lg_log2, jnp.float32(NEG_INF))
    m_near_log2 = jnp.max(near_lg_log2, axis=-1)
    m_near_safe = jnp.where(m_near_log2 > jnp.float32(-1e29), m_near_log2, jnp.float32(0.0))
    p_near = jnp.where(
        valid_near[:, None, :, :],
        jnp.exp2(near_lg_log2 - m_near_safe[:, :, :, None]),
        jnp.float32(0.0),
    )
    l_near = jnp.sum(p_near, axis=-1)
    acc_near = jnp.einsum(
        "bhqk,bhkd->bhqd",
        (p_near * vs_safe).astype(jnp.bfloat16),
        vn_bf16,
        preferred_element_type=jnp.float32,
    )
    if vm_4d is not None and near_k_ring is None:
        vm_near = vm_4d[pids, hi, 0, :].astype(jnp.float32)  # (B, H, 2, D)
        p_near_m0 = jnp.sum(p_near[:, :, :, :page_size], axis=-1)[..., None]  # (B, H, Q*g, 1)
        p_near_m1 = jnp.sum(p_near[:, :, :, page_size:], axis=-1)[..., None]
        acc_near = (
            acc_near
            + p_near_m0 * vm_near[:, :, 0:1, :]
            + p_near_m1 * vm_near[:, :, 1:2, :]
        )

    # Ring/unrotated and non-TPU modes still use genuine Far/Near/current/sink
    # statistics. Current and Near use the possibly unrotated Q; Far did not.
    ac, mc, lc = _current_and_sink(q_h.astype(jnp.bfloat16).transpose(1, 0, 2, 3),
                                    r_hb, sinks, rel_bias_w, q_positions,
                                    k_new, v_new, scale_log2)
    if v_is_fwht_rotated and not v_new_is_fwht_rotated:
        from models.inkling2_small.kernels.fwht_kv import fwht_rotate_128
        ac = fwht_rotate_128(ac, dtype=jnp.float32)
    mf, mn = m_far_log2.transpose(1, 0, 2), m_near_log2.transpose(1, 0, 2)
    m = jnp.maximum(jnp.maximum(mc, mf), mn)
    wc, wf, wn = jnp.exp2(mc - m), jnp.exp2(mf - m), jnp.exp2(mn - m)
    l = lc * wc + l_far.transpose(1, 0, 2) * wf + l_near.transpose(1, 0, 2) * wn
    a = (ac * wc[..., None] + acc_far.transpose(1, 0, 2, 3) * wf[..., None]
         + acc_near.transpose(1, 0, 2, 3) * wn[..., None])
    out_hb = (a / jnp.maximum(l[..., None], 1e-12)).astype(jnp.bfloat16)
    if v_is_fwht_rotated:
        from models.inkling2_small.kernels.fwht_kv import fwht_rotate_128
        out_hb = fwht_rotate_128(out_hb, dtype=jnp.bfloat16)
    return _output_hb(out_hb, q_len, g_ratio, gate)


def global_paged_attention_concurrent_v4(
    q: jax.Array,
    r: jax.Array,
    sinks: jax.Array,
    rel_bias_w: jax.Array,
    k_pages: jax.Array,
    v_pages: jax.Array,
    k_scales: jax.Array,
    v_scales: jax.Array,
    block_tables: jax.Array,
    q_positions: jax.Array,
    seq_lens: jax.Array,
    *,
    k_new: jax.Array | None = None,
    v_new: jax.Array | None = None,
    layer_idx: jax.Array | int | None = None,
    num_splits: int = 16,
    shared_prefix_pages: int | jax.Array = 0,
    use_pallas: bool | None = None,
    gate: jax.Array | None = None,
    q_unrotated: jax.Array | None = None,
    unrotate_far_acc_fwht: bool = False,
    near_k_ring: jax.Array | None = None,
    near_v_ring: jax.Array | None = None,
    near_k_sc: jax.Array | None = None,
    near_v_sc: jax.Array | None = None,
    near_ring_pos: jax.Array | None = None,
    far_block_tables: jax.Array | None = None,
    use_int8_qk: bool = True,
    v_means_rot: jax.Array | None = None,
    v_is_fwht_rotated: bool = False,
    v_new_is_fwht_rotated: bool = False,
) -> jax.Array:
    """Orchestrates Stage 1 Shared-Prefix Far, XLA Pre-Merge, Stage 2 Fused Private+Near, and Gate."""
    del num_splits  # Superseded by Megacore-balanced single-pass Pallas schedule (`num_splits = 1`)
    if unrotate_far_acc_fwht:
        raise NotImplementedError("unrotate_far_acc_fwht is not enabled in standalone global_paged_attention_v3")

    # Normalize 4D KV pools `(num_phys, H_kv, P, D)` to 5D `(1, num_phys, H_kv, P, D)` via zero-copy view
    if k_pages.ndim == 4:
        k_pages_5d = k_pages[None, ...]
        v_pages_5d = v_pages[None, ...]
        k_scales_5d = k_scales[None, ...]
        v_scales_5d = v_scales[None, ...]
        v_means_5d = v_means_rot[None, ...] if (v_means_rot is not None and v_means_rot.ndim == 4) else v_means_rot
        eff_layer_idx: jax.Array | int = 0
    else:
        if layer_idx is None:
            raise ValueError("layer_idx must be provided when k_pages is 5D (L, num_pages, H_kv, P, D)")
        k_pages_5d = k_pages
        v_pages_5d = v_pages
        k_scales_5d = k_scales
        v_scales_5d = v_scales
        v_means_5d = v_means_rot
        eff_layer_idx = layer_idx

    bsz, q_len, h_q, head_dim = q.shape
    num_layers = int(k_pages_5d.shape[0])
    num_phys = int(k_pages_5d.shape[1])
    h_kv = int(k_pages_5d.shape[2])
    page_size = int(k_pages_5d.shape[3])
    max_pages = int(block_tables.shape[-1])
    g_ratio = h_q // h_kv
    q_grp = q_len * g_ratio
    scale = 1.0 / math.sqrt(head_dim)
    scale_log2 = float(scale * LOG2E)

    far_bt = block_tables if far_block_tables is None else far_block_tables
    far_max_pages = far_bt.shape[-1]
    pools = (
        (k_pages_5d, v_pages_5d, k_scales_5d, v_scales_5d, v_means_5d)
        if v_means_5d is not None
        else (k_pages_5d, v_pages_5d, k_scales_5d, v_scales_5d)
    )
    vm_ok = (v_means_5d is None) or (v_means_5d.ndim == 5 and v_means_5d.shape[-2:] == (8, head_dim))
    sc_shape_ok = (
        k_scales_5d.shape[-2:] in ((8, page_size), (8, 128))
        and v_scales_5d.shape[-2:] == k_scales_5d.shape[-2:]
    )
    can_use_two_stage_pallas = (
        _should_use_pallas(use_pallas) and near_k_ring is None and q_unrotated is None and vm_ok
        and page_size == BLOCKSPEC_PAGE_SIZE and head_dim == HEAD_DIM
        and sc_shape_ok
        and rel_bias_w.shape == (REL_EXTENT, D_REL) and r.shape[-1] == D_REL
        and far_bt.ndim == 2 and block_tables.ndim == 2 and far_max_pages > 0
        and (far_max_pages + 16) * 4 <= _FAR_SMEM_MAX_BT_BYTES
        and g_ratio <= _PR_SEQ_MAX_Q_ROWS and not (bsz == 1 and h_kv == 1)
    )
    if v_new_is_fwht_rotated and not v_is_fwht_rotated:
        raise ValueError(
            "v_new_is_fwht_rotated=True requires v_is_fwht_rotated=True so current-step V "
            "and cached V pages live in the same Hadamard basis"
        )
    if not can_use_two_stage_pallas:
        return _global_paged_attention_v3_xla_fallback(
            q, r, sinks, rel_bias_w, k_pages_5d, v_pages_5d, k_scales_5d, v_scales_5d,
            block_tables, q_positions, seq_lens,
            k_new=k_new, v_new=v_new, layer_idx=eff_layer_idx, gate=gate,
            q_unrotated=q_unrotated, near_k_ring=near_k_ring, near_v_ring=near_v_ring,
            near_k_sc=near_k_sc, near_v_sc=near_v_sc, near_ring_pos=near_ring_pos,
            far_block_tables=far_block_tables, v_means_rot_5d=v_means_5d,
            v_is_fwht_rotated=bool(v_is_fwht_rotated),
            v_new_is_fwht_rotated=bool(v_new_is_fwht_rotated))

    # Only entry Q transpose. Stage 1 stacks B*Q*g rows with a reshape; Stage 2
    # just groups B. r_hb retains Q and g separately to form the 8x16 diagonal.
    q_hb = (q.astype(jnp.bfloat16).reshape(bsz, q_len, h_kv, g_ratio, head_dim)
            .transpose(2, 0, 1, 3, 4).reshape(h_kv, bsz, q_grp, head_dim))
    r_hb = (r.astype(jnp.bfloat16).reshape(bsz, q_len, h_kv, g_ratio, D_REL)
            .transpose(2, 0, 1, 3, 4))  # (H,B,Q,g,16) bf16
    q_positions = q_positions.astype(jnp.int32)
    q_min = jnp.min(q_positions, axis=1)  # (B,) i32
    num_far_pages = global_num_far_pages_v3(q_min, page_size=page_size)
    far_count = jnp.minimum(num_far_pages, far_max_pages)
    if far_block_tables is not None:
        far_count = jnp.minimum(far_count, jnp.sum(far_bt > 0, axis=-1).astype(jnp.int32))
    has_far = far_count > 0
    layer_i = jnp.clip(jnp.asarray(eff_layer_idx, jnp.int32), 0, num_layers - 1)
    far_bt_clamped = jnp.clip(far_bt.astype(jnp.int32), 0, num_phys - 1)  # (B,F) -> SMEM

    eff_int8_qk = bool(use_int8_qk) and (k_pages_5d.dtype in (jnp.int8, jnp.int4))

    # Independent XLA branch: the current-step PV must not depend on shared m.
    acc_cs, m_cs, l_cs = _current_and_sink(q_hb, r_hb, sinks, rel_bias_w, q_positions,
                                            k_new, v_new, scale_log2)
    if v_is_fwht_rotated and not v_new_is_fwht_rotated:
        from models.inkling2_small.kernels.fwht_kv import fwht_rotate_128
        acc_cs = fwht_rotate_128(acc_cs, dtype=jnp.float32)
    use_shared_prefix = (bsz >= 2 and not
                         (isinstance(shared_prefix_pages, int) and shared_prefix_pages <= 0))
    if use_shared_prefix:
        min_positive = jnp.min(jnp.where(has_far, far_count, far_max_pages))
        n_shared = jnp.where(jnp.any(has_far),
                             jnp.clip(jnp.asarray(shared_prefix_pages, jnp.int32), 0, min_positive), 0)
        shared_bt = far_bt_clamped[jnp.argmax(has_far)]  # First row WITH Far, not necessarily row 0
        est_sh = (int(shared_prefix_pages) if isinstance(shared_prefix_pages, int)
                  else min(128, far_max_pages))
        # Stage 1 amortizes K->bf16 unpack across all B*Q*g stacked rows so BF16 MXU is faster (3.20 vs 4.15ms).
        acc_sh, m_sh, l_sh = _shared_prefix_far_pallas(
            q_hb, pools, shared_bt, n_shared, layer_i, scale_log2=scale_log2, est_pages=max(1, est_sh))
        active = has_far[None, :, None, None]  # (1,B,1,1) bool
        m_sh = jnp.where(active, m_sh, NEG_INF)
        m_init_log2 = jnp.maximum(m_sh, m_cs[..., None])
        ws, wc = jnp.exp2(m_sh - m_init_log2), jnp.exp2(m_cs[..., None] - m_init_log2)
        acc_init = jnp.where(active, acc_sh, 0.0) * ws + acc_cs * wc
        l_init = jnp.where(active, l_sh, 0.0) * ws + l_cs[..., None] * wc
    else:
        n_shared = jnp.int32(0)
        acc_init = acc_cs
        m_init_log2 = jnp.broadcast_to(m_cs[..., None], acc_cs.shape)
        l_init = jnp.broadcast_to(l_cs[..., None], acc_cs.shape)
    # All three init tensors are now (H,B,Q*g,128) fp32, Memory: HBM.

    page_start = jnp.where(has_far, n_shared, 0)  # (B,) i32
    priv_nfar = jnp.clip(far_count - page_start, 0, far_max_pages - page_start)
    near_start = num_far_pages * page_size  # Absolute key position of p0, not a physical ID
    prior = (q_min if k_new is not None and v_new is not None else seq_lens).astype(jnp.int32)
    qp_lim = jnp.minimum(prior[:, None], jnp.repeat(q_positions, g_ratio, axis=1) + 1)
    near_end = jnp.minimum(prior, jnp.max(q_positions, axis=1) + 1)
    n_chunks = jnp.clip((near_end - near_start + _NEAR_SUB_PAGE_CHUNK - 1) // _NEAR_SUB_PAGE_CHUNK, 0, 8)

    rows = jnp.arange(bsz, dtype=jnp.int32)
    p0_col = jnp.minimum(num_far_pages, max_pages - 1)
    p1_col = jnp.minimum(num_far_pages + 1, max_pages - 1)
    near_p0 = jnp.clip(block_tables[rows, p0_col].astype(jnp.int32), 0, num_phys - 1)
    near_p1 = jnp.clip(block_tables[rows, p1_col].astype(jnp.int32), 0, num_phys - 1)
    seq_meta = jnp.stack((priv_nfar, near_p0, near_p1, near_start, prior, n_chunks,
                          jnp.broadcast_to(layer_i, (bsz,)), page_start), axis=1)  # (B,8) i32
    rbw_pad_rev_T = jnp.pad(rel_bias_w.astype(jnp.bfloat16)[::-1].T, ((0, 0), (2048, 4096)))
    out_hb = _fused_priv_far_and_near_pallas(
        q_hb, acc_init, m_init_log2, l_init, r_hb, rbw_pad_rev_T, qp_lim,
        q_positions, far_bt_clamped, seq_meta, pools, scale_log2=scale_log2,
        int8_qk=eff_int8_qk)
    if v_is_fwht_rotated:
        from models.inkling2_small.kernels.fwht_kv import fwht_rotate_128
        out_hb = fwht_rotate_128(out_hb, dtype=jnp.bfloat16)
    return _output_hb(out_hb, q_len, g_ratio, gate)

__all__ = [
    'global_paged_attention_concurrent_v4',
    '_compute_rel_bias_fast',
]
