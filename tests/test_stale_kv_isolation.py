"""No attention kernel's output may depend on what is stored at a KV position no query reads.

Pool pages are recycled and SWA / Near ring slots are reset only through `ring_pos`, so an invalid
position still holds a previous session's K/V and scales. The softmax weight there is 0, but
`0 * NaN == NaN` once the V scale (or bf16 V) multiplies it, so one NaN left by an earlier session
would poison every later session that lands on the page or slot.

Each test runs one kernel twice on identical valid data: once with finite garbage at every invalid
position, once with NaN scales (NaN K/V where K/V are bf16) and different garbage there. Both outputs
must be finite and bit-identical. Invalid positions cover: a recycled page's tail past the sequence,
pages no row owns, ring slots reset to `ring_pos == -1`, slots outside every query's window, and
rolled-back drafts at `ring_pos >= q0` whose live value arrives through `k_new`.
"""

from __future__ import annotations

import contextlib

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu
import numpy as np
import pytest

from torad_tpu.kernels.attention.swa_decode import swa_fused_m1_pallas_v3
from torad_tpu.kernels.attention.dispatch import (
    BLOCKSPEC_PAGE_SIZE,
    chunked_prefill_attention_v3,
    global_num_far_pages_v3,
    global_paged_attention_v3,
    swa_ring_attention_v3,
    swa_ring_m1_pallas_v3,
)
from torad_tpu.kernels.attention.sliding_window import (
    build_swa_q8_ring_mask_v3,
    swa_fused_q8_pallas_v3,
    swa_ring_verify_flash_pallas_v3,
)
from torad_tpu.kernels.primitives.fused import dspark_two_way_attn_v3, quantize_dspark_ctx_kv_i8
from torad_tpu.kernels.quantization.kv import _local_causal_rel_sink_attention

H_Q, H_KV, HD, D_REL = 12, 2, 128, 16
P = BLOCKSPEC_PAGE_SIZE
W = 1024
QK_CLIP = 22.627416997969522
REL_CLIP_THR = 8.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _bf16(rng: np.random.Generator, shape, std: float) -> jax.Array:
    return jnp.asarray(rng.normal(0.0, std, shape), dtype=jnp.bfloat16)


def _queries(rng: np.random.Generator, bsz: int, q_len: int):
    return (
        _bf16(rng, (bsz, q_len, H_Q, HD), 0.3),
        _bf16(rng, (bsz, q_len, H_Q, D_REL), 0.2),
        _bf16(rng, (bsz, q_len, H_Q), 0.4),
    )


def _i8(rng: np.random.Generator, shape) -> np.ndarray:
    return rng.integers(-90, 91, size=shape, dtype=np.int8)


def _scales(rng: np.random.Generator, shape) -> np.ndarray:
    return rng.uniform(0.004, 0.02, size=shape).astype(np.float32)


def _other_i8(rng: np.random.Generator, x: np.ndarray, stale: np.ndarray) -> jax.Array:
    """A different session's int8 payload at the stale positions."""
    return jnp.asarray(np.where(stale, rng.integers(-127, 128, size=x.shape, dtype=np.int8), x))


def _nan_at(x, stale: np.ndarray, dtype=jnp.bfloat16) -> jax.Array:
    return jnp.asarray(np.where(stale, np.float32(np.nan), np.asarray(x, dtype=np.float32)), dtype=dtype)


def _assert_isolated(clean, poisoned) -> None:
    for c, p in zip(jax.tree.leaves(clean), jax.tree.leaves(poisoned), strict=True):
        c32 = np.asarray(jnp.asarray(c).astype(jnp.float32))
        p32 = np.asarray(jnp.asarray(p).astype(jnp.float32))
        assert np.isfinite(c32).all(), "clean run is not finite"
        assert np.isfinite(p32).all(), "stale NaN at an invalid position reached the output"
        np.testing.assert_array_equal(p32, c32)


@contextlib.contextmanager
def _tpu_interpret():
    try:
        with pltpu.force_tpu_interpret_mode(pltpu.InterpretParams(out_of_bounds_reads="raise")):
            yield
    finally:
        pltpu.reset_tpu_interpret_mode_state()


def _paged_pool(rng, num_phys, block_tables, live_to, *, live_from=None, layers=None):
    """`(clean, poisoned)` int8 page pools; a token is live iff `live_from[b] <= pos < live_to[b]`."""
    live = np.zeros((num_phys, P), dtype=bool)
    for b, bt_row in enumerate(block_tables):
        lo = 0 if live_from is None else int(live_from[b])
        for j, phys in enumerate(bt_row):
            if phys > 0:
                pos = j * P + np.arange(P)
                live[phys] |= (pos >= lo) & (pos < int(live_to[b]))
    lead = () if layers is None else (layers,)
    k = _i8(rng, lead + (num_phys, H_KV, P, HD))
    v = _i8(rng, lead + (num_phys, H_KV, P, HD))
    ks = np.broadcast_to(_scales(rng, lead + (num_phys, H_KV, 1, P)), lead + (num_phys, H_KV, 8, P))
    vs = np.broadcast_to(_scales(rng, lead + (num_phys, H_KV, 1, P)), lead + (num_phys, H_KV, 8, P))
    stale_kv = ~live[:, None, :, None]
    stale_sc = ~live[:, None, None, :]
    clean = (jnp.asarray(k), jnp.asarray(v), jnp.asarray(ks, jnp.bfloat16), jnp.asarray(vs, jnp.bfloat16))
    poisoned = (
        _other_i8(rng, k, stale_kv),
        _other_i8(rng, v, stale_kv),
        _nan_at(ks, stale_sc),
        _nan_at(vs, stale_sc),
    )
    return clean, poisoned


def _ring_positions(ends, keep_from, size: int, drafts: int = 3) -> np.ndarray:
    """`ring_pos` after writing positions `[0, end)` (the latest `size` kept), then rolled-back drafts
    at `end, end + 1, ...` wherever their slot held nothing a query still reads (`< keep_from`)."""
    rp = np.full((len(ends), size), -1, dtype=np.int32)
    for b, end in enumerate(ends):
        end = int(end)
        for p in range(max(0, end - size), end):
            rp[b, p % size] = p
        for p in range(end, end + drafts):
            if rp[b, p % size] < 0 or rp[b, p % size] < int(keep_from[b]):
                rp[b, p % size] = p
    return rp


def _ring_kv(rng, live: np.ndarray):
    """`(clean, poisoned)` `(k, v, k_sc, v_sc)` for a `(B, H_kv, S, D)` int8 ring with `live` `(B, S)`."""
    bsz, size = live.shape
    k = _i8(rng, (bsz, H_KV, size, HD))
    v = _i8(rng, (bsz, H_KV, size, HD))
    ks = _scales(rng, (bsz, H_KV, size))
    vs = _scales(rng, (bsz, H_KV, size))
    stale_kv = ~live[:, None, :, None]
    stale_sc = ~live[:, None, :]
    clean = (jnp.asarray(k), jnp.asarray(v), jnp.asarray(ks, jnp.bfloat16), jnp.asarray(vs, jnp.bfloat16))
    poisoned = (_other_i8(rng, k, stale_kv), _other_i8(rng, v, stale_kv), _nan_at(ks, stale_sc), _nan_at(vs, stale_sc))
    return clean, poisoned


def _swa_ring_case(rng, q0, q_len: int, *, with_k_new: bool):
    """SWA ring of `B = len(q0)` rows; live slots are the ones some query of the step reads."""
    q0 = np.asarray(q0, dtype=np.int32)
    q_pos = q0[:, None] + np.arange(q_len, dtype=np.int32)[None, :]
    end = q0 if with_k_new else q_pos[:, -1] + 1  # without k_new the step's own tokens are in the ring
    rp = _ring_positions(end, q0 - W + 1, W)
    live = (rp >= 0) & (rp > q0[:, None] - W) & (rp < end[:, None])
    clean, poisoned = _ring_kv(rng, live)
    return q_pos, rp, clean, poisoned


# ---------------------------------------------------------------------------
# Global layers: paged Near tail (XLA + sub-page Pallas), hybrid Near ring, chunked prefill
# ---------------------------------------------------------------------------
_SEQ_LENS = np.array([2600, 1500], dtype=np.int32)          # Near tails end mid-page in both rows
_BLOCK_TABLES = np.array([[1, 2, 3, 0, 0], [4, 5, 0, 0, 0]], dtype=np.int32)  # pages 0, 6, 7: no owner


@pytest.mark.parametrize("q_len, with_k_new", [(1, False), (1, True), (8, True)])
def test_global_paged_near_tail_ignores_stale_page_positions(q_len: int, with_k_new: bool):
    rng = np.random.default_rng(100 + q_len + 10 * int(with_k_new))
    q_pos = _SEQ_LENS[:, None] - q_len + np.arange(q_len, dtype=np.int32)[None, :]
    prior_limit = q_pos[:, 0] if with_k_new else _SEQ_LENS
    clean, poisoned = _paged_pool(rng, 8, _BLOCK_TABLES, prior_limit)
    q, r, sinks = _queries(rng, 2, q_len)
    rel_w = _bf16(rng, (W, D_REL), 0.1)
    k_new = _bf16(rng, (2, q_len, H_KV, HD), 0.3) if with_k_new else None
    v_new = _bf16(rng, (2, q_len, H_KV, HD), 0.3) if with_k_new else None

    def run(pool):
        return global_paged_attention_v3(
            q, r, sinks, rel_w, *pool,
            jnp.asarray(_BLOCK_TABLES), jnp.asarray(q_pos), jnp.asarray(_SEQ_LENS),
            k_new=k_new, v_new=v_new, num_splits=4, use_pallas=False,
        )

    _assert_isolated(run(clean), run(poisoned))


def test_global_near_subpage_pallas_ignores_stale_page_tail():
    """`Q=1` 5D-pool decode takes the 128-token sub-page Pallas Near kernel; its last chunk overhangs."""
    rng = np.random.default_rng(111)
    q_pos = _SEQ_LENS[:, None] - 1
    clean, poisoned = _paged_pool(rng, 8, _BLOCK_TABLES, q_pos[:, 0], layers=2)
    q, r, sinks = _queries(rng, 2, 1)
    rel_w = _bf16(rng, (W, D_REL), 0.1)
    k_new = _bf16(rng, (2, 1, H_KV, HD), 0.3)
    v_new = _bf16(rng, (2, 1, H_KV, HD), 0.3)

    def run(pool):
        with _tpu_interpret():
            return global_paged_attention_v3(
                q, r, sinks, rel_w, *pool,
                jnp.asarray(_BLOCK_TABLES), jnp.asarray(q_pos), jnp.asarray(_SEQ_LENS),
                k_new=k_new, v_new=v_new, layer_idx=jnp.int32(1), num_splits=4, use_pallas=True,
            )

    _assert_isolated(run(clean), run(poisoned))


@pytest.mark.parametrize("q_len", [1, 8])
def test_global_near_ring_ignores_stale_ring_slots(q_len: int):
    rng = np.random.default_rng(120 + q_len)
    q_pos = _SEQ_LENS[:, None] - q_len + np.arange(q_len, dtype=np.int32)[None, :]
    q_min = q_pos[:, 0]
    near_start = np.asarray(global_num_far_pages_v3(jnp.asarray(q_min))) * P
    # Hybrid mode reads only the Far pages from the pool; everything from the Near start on is stale.
    pool_clean, pool_poisoned = _paged_pool(rng, 8, _BLOCK_TABLES, near_start)
    rp = _ring_positions(q_min, near_start, 2 * P)
    live = (rp >= near_start[:, None]) & (rp < q_min[:, None])
    ring_clean, ring_poisoned = _ring_kv(rng, live)
    q, r, sinks = _queries(rng, 2, q_len)
    rel_w = _bf16(rng, (W, D_REL), 0.1)
    k_new = _bf16(rng, (2, q_len, H_KV, HD), 0.3)
    v_new = _bf16(rng, (2, q_len, H_KV, HD), 0.3)

    def run(pool, ring):
        nkr, nvr, nks, nvs = ring
        return global_paged_attention_v3(
            q, r, sinks, rel_w, *pool,
            jnp.asarray(_BLOCK_TABLES), jnp.asarray(q_pos), jnp.asarray(q_pos[:, -1] + 1),
            k_new=k_new, v_new=v_new, num_splits=4, use_pallas=False,
            near_k_ring=nkr, near_v_ring=nvr, near_k_sc=nks, near_v_sc=nvs, near_ring_pos=jnp.asarray(rp),
        )

    _assert_isolated(run(pool_clean, ring_clean), run(pool_poisoned, ring_poisoned))


@pytest.mark.parametrize("is_swa", [False, True])
@pytest.mark.parametrize("q_len", [16, 256])
def test_chunked_prefill_prior_pages_ignore_stale_page_positions(is_swa: bool, q_len: int):
    rng = np.random.default_rng(130 + q_len + int(is_swa))
    start = 2600
    bt = np.array([[1, 2, 3]], dtype=np.int32)
    live_from = [start - W + 1] if is_swa else None  # SWA: older slots are outside every window
    clean, poisoned = _paged_pool(rng, 6, bt, [start], live_from=live_from)
    q, r, sinks = (x[0] for x in _queries(rng, 1, q_len))
    rel_w = _bf16(rng, (W, D_REL), 0.1)
    k_chunk = _bf16(rng, (q_len, H_KV, HD), 0.3)
    v_chunk = _bf16(rng, (q_len, H_KV, HD), 0.3)

    def run(pool):
        return chunked_prefill_attention_v3(
            q, r, sinks, rel_w, k_chunk, v_chunk, *pool, jnp.asarray(bt[0]), start,
            is_swa=is_swa, sliding_window=W, use_pallas=False,
        )

    _assert_isolated(run(clean), run(poisoned))


@pytest.mark.parametrize("q_len", [16, 256])
def test_chunked_prefill_near_ring_ignores_stale_ring_slots(q_len: int):
    rng = np.random.default_rng(140 + q_len)
    start = 2600
    near_start = int(global_num_far_pages_v3(jnp.int32(start))) * P
    bt = np.array([[1, 2, 3]], dtype=np.int32)
    pool_clean, pool_poisoned = _paged_pool(rng, 6, bt, [near_start])
    rp = _ring_positions([start], [near_start], 2 * P)
    live = (rp >= near_start) & (rp < start)
    ring_clean, ring_poisoned = _ring_kv(rng, live)
    q, r, sinks = (x[0] for x in _queries(rng, 1, q_len))
    rel_w = _bf16(rng, (W, D_REL), 0.1)
    k_chunk = _bf16(rng, (q_len, H_KV, HD), 0.3)
    v_chunk = _bf16(rng, (q_len, H_KV, HD), 0.3)

    def run(pool, ring):
        nkr, nvr, nks, nvs = ring
        return chunked_prefill_attention_v3(
            q, r, sinks, rel_w, k_chunk, v_chunk, *pool, jnp.asarray(bt[0]), start,
            is_swa=False, sliding_window=W, use_pallas=False,
            near_k_ring=nkr, near_v_ring=nvr, near_k_sc=nks, near_v_sc=nvs, near_ring_pos=jnp.asarray(rp),
        )

    _assert_isolated(run(pool_clean, ring_clean), run(pool_poisoned, ring_poisoned))


# ---------------------------------------------------------------------------
# SWA layers: XLA direct / tiled ring, Pallas m1, Flash verify q8 / q1, fused q8 / m1
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("with_k_new", [True, False])
@pytest.mark.parametrize("q_len", [8, 256])
def test_swa_ring_xla_paths_ignore_stale_ring_slots(q_len: int, with_k_new: bool):
    rng = np.random.default_rng(200 + q_len + int(with_k_new))
    q_pos, rp, clean, poisoned = _swa_ring_case(rng, [1500, 300], q_len, with_k_new=with_k_new)
    q, r, sinks = _queries(rng, 2, q_len)
    rel_w = _bf16(rng, (W, D_REL), 0.1)
    k_new = _bf16(rng, (2, q_len, H_KV, HD), 0.3) if with_k_new else None
    v_new = _bf16(rng, (2, q_len, H_KV, HD), 0.3) if with_k_new else None

    def run(ring):
        return swa_ring_attention_v3(
            q, r, sinks, rel_w, *ring, jnp.asarray(rp), jnp.asarray(q_pos),
            k_new=k_new, v_new=v_new, sliding_window=W,
        )

    _assert_isolated(run(clean), run(poisoned))


@pytest.mark.parametrize("q0", [300, 1500])
def test_swa_ring_m1_pallas_ignores_stale_ring_slots(q0: int):
    rng = np.random.default_rng(210 + q0)
    q_pos, rp, clean, poisoned = _swa_ring_case(rng, [q0], 1, with_k_new=True)
    q, r, sinks = _queries(rng, 1, 1)
    rel_w = _bf16(rng, (W, D_REL), 0.1)
    k_new = _bf16(rng, (1, 1, H_KV, HD), 0.3)
    v_new = _bf16(rng, (1, 1, H_KV, HD), 0.3)

    def run(ring):
        with _tpu_interpret():
            return swa_ring_m1_pallas_v3(
                q, r, sinks, rel_w, *ring, jnp.asarray(rp), jnp.asarray(q_pos),
                k_new=k_new, v_new=v_new, sliding_window=W,
            )

    _assert_isolated(run(clean), run(poisoned))


@pytest.mark.parametrize("q_len", [8, 1])
def test_swa_verify_flash_ignores_stale_ring_slots(q_len: int):
    """Rolled-back drafts at `q0 + j` must not be read by later verify offsets (`k_new` holds them)."""
    rng = np.random.default_rng(220 + q_len)
    q_pos, rp, clean, poisoned = _swa_ring_case(rng, [1500, 300], q_len, with_k_new=True)
    assert (rp[1] >= 300).sum() == 3  # the short row really carries drafts at q0 .. q0 + 2
    q, r, sinks = _queries(rng, 2, q_len)
    rel_w = _bf16(rng, (W, D_REL), 0.1)
    k_new = _bf16(rng, (2, q_len, H_KV, HD), 0.3)
    v_new = _bf16(rng, (2, q_len, H_KV, HD), 0.3)

    def run(ring):
        return swa_ring_verify_flash_pallas_v3(
            q, r, sinks, rel_w, *ring, jnp.asarray(rp), jnp.asarray(q_pos),
            k_new=k_new, v_new=v_new, sliding_window=W, interpret=True,
        )

    _assert_isolated(run(clean), run(poisoned))


def _fused_swa_weights(rng, n_swa: int, n_all: int, rows: tuple[int, ...]):
    """Prologue inputs shared by the fused SWA kernels (padded `8`-row layouts)."""
    qkvgrs = rng.normal(0.0, 2.2, rows + (3840,)).astype(np.float32)
    qkvgrs[..., 3776:3788] = rng.normal(0.0, 0.5, rows + (12,))   # sink hi
    qkvgrs[..., 3788:3800] = rng.normal(0.0, 0.05, rows + (12,))  # sink lo
    qkvgrs[..., 3800:] = 0.0
    past_shape = (n_all,) + rows[:-1] + (3, 256)
    pad_past = ((0, 0),) * (len(past_shape) - 2) + ((0, 5), (0, 0))
    past_k = jnp.pad(_bf16(rng, past_shape, 1.5), pad_past)
    past_v = jnp.pad(_bf16(rng, past_shape, 1.5), pad_past)
    k_conv = jnp.pad(jnp.asarray(rng.normal(0.0, 0.25, (n_swa, 4, 256)), jnp.float32), ((0, 0), (0, 4), (0, 0)))
    v_conv = jnp.pad(jnp.asarray(rng.normal(0.0, 0.25, (n_swa, 4, 256)), jnp.float32), ((0, 0), (0, 4), (0, 0)))
    q_clip = jnp.pad(
        jnp.asarray(rng.uniform(0.5, 2.5, (n_swa, H_KV, 6, HD)), jnp.float32), ((0, 0), (0, 0), (0, 2), (0, 0))
    )
    rel_clip = jnp.pad(
        jnp.asarray(rng.uniform(0.5, 2.5, (n_swa, H_KV, 6, D_REL)), jnp.float32),
        ((0, 0), (0, 0), (0, 2), (0, HD - D_REL)),
    )
    rel_bias_rev_t = jnp.swapaxes(_bf16(rng, (n_swa, W, D_REL), 0.15)[:, ::-1, :], 1, 2)
    return jnp.asarray(qkvgrs, jnp.bfloat16), past_k, past_v, k_conv, v_conv, q_clip, rel_clip, rel_bias_rev_t


def _slot_rings(rng, n_swa: int, max_slots: int, slot_live: np.ndarray):
    """5D `(L_swa, S, H_kv, W, D)` rings + `(L_swa, S, H_kv, W)` scales; `slot_live` is `(S, W)`."""
    k = _i8(rng, (n_swa, max_slots, H_KV, W, HD))
    v = _i8(rng, (n_swa, max_slots, H_KV, W, HD))
    ks = _scales(rng, (n_swa, max_slots, H_KV, W))
    vs = _scales(rng, (n_swa, max_slots, H_KV, W))
    stale_kv = ~slot_live[:, None, :, None]
    stale_sc = ~slot_live[:, None, :]
    clean = (jnp.asarray(k), jnp.asarray(v), jnp.asarray(ks, jnp.bfloat16), jnp.asarray(vs, jnp.bfloat16))
    poisoned = (_other_i8(rng, k, stale_kv), _other_i8(rng, v, stale_kv), _nan_at(ks, stale_sc), _nan_at(vs, stale_sc))
    return clean, poisoned


def test_swa_fused_q8_ignores_stale_ring_slots():
    rng = np.random.default_rng(230)
    n_swa, n_all, max_slots, swa_idx, layer_idx = 2, 3, 3, 1, 2
    q0 = np.array([1500, 300], dtype=np.int32)
    slot_ids = np.array([2, 0], dtype=np.int32)  # slot 1 belongs to nobody: all of it is stale
    q_pos = q0[:, None] + np.arange(8, dtype=np.int32)[None, :]
    rp_rows = _ring_positions(q0, q0 - W + 1, W)
    rp_all = np.full((max_slots, W), -1, dtype=np.int32)
    slot_live = np.zeros((max_slots, W), dtype=bool)
    for b, s in enumerate(slot_ids):
        rp_all[s] = rp_rows[b]
        slot_live[s] = (rp_rows[b] >= 0) & (rp_rows[b] > q0[b] - W) & (rp_rows[b] < q0[b])
    clean, poisoned = _slot_rings(rng, n_swa, max_slots, slot_live)
    qkvgrs, past_k, past_v, k_conv, v_conv, q_clip, rel_clip, rbt = _fused_swa_weights(rng, n_swa, n_all, (2, 8))
    valid_8, qp0_mod_w = build_swa_q8_ring_mask_v3(
        jnp.asarray(rp_all), jnp.asarray(q_pos), slot_ids=jnp.asarray(slot_ids)
    )

    def run(rings):
        kr, vr, ks, vs = rings
        # The engine hoists the batch rows' scales once for all SWA layers (`engine.py`).
        ks_b8 = jnp.broadcast_to(ks[:, slot_ids, :, None, :], (n_swa, 2, H_KV, 8, W))
        vs_b8 = jnp.broadcast_to(vs[:, slot_ids, :, None, :], (n_swa, 2, H_KV, 8, W))
        return swa_fused_q8_pallas_v3(
            qkvgrs, past_k, past_v, k_conv, v_conv, q_clip, rel_clip, rbt,
            kr, vr, ks_b8, vs_b8, valid_8, jnp.asarray(slot_ids), qp0_mod_w,
            swa_idx=swa_idx, layer_idx=layer_idx, qk_clip=QK_CLIP, rel_clip_thr=REL_CLIP_THR,
            ks_indexed_by_slot=False, interpret=True,
        )

    _assert_isolated(run(clean), run(poisoned))


@pytest.mark.parametrize("q0", [300, 1500])
def test_swa_fused_m1_ignores_stale_ring_slots(q0: int):
    rng = np.random.default_rng(240 + q0)
    n_swa, n_all, max_slots, swa_idx, layer_idx, slot_id = 2, 3, 2, 1, 2, 1
    rp = _ring_positions([q0], [q0 - W + 1], W)[0]
    slot_live = np.zeros((max_slots, W), dtype=bool)  # slot 0 belongs to nobody: all of it is stale
    slot_live[slot_id] = (rp >= 0) & (rp > q0 - W) & (rp < q0)
    clean, poisoned = _slot_rings(rng, n_swa, max_slots, slot_live)
    qkvgr, past_k, past_v, k_conv, v_conv, q_clip, rel_clip, rbt = _fused_swa_weights(rng, n_swa, n_all, (8,))
    # The engine hoists the mask and this slot's scales once for all SWA layers (`engine.py`).
    valid_f32 = jnp.broadcast_to(
        jnp.asarray((rp >= 0) & (rp < q0) & (q0 - rp < W), jnp.float32)[None, :], (8, W)
    )

    def run(rings):
        kr, vr, ks, vs = rings
        ks_slot_8 = jnp.broadcast_to(ks[:, slot_id, :, None, :], (n_swa, H_KV, 8, W))
        vs_slot_8 = jnp.broadcast_to(vs[:, slot_id, :, None, :], (n_swa, H_KV, 8, W))
        with _tpu_interpret():
            return swa_fused_m1_pallas_v3(
                qkvgr, past_k, past_v, k_conv, v_conv, q_clip, rel_clip, rbt,
                kr, vr, ks_slot_8, vs_slot_8, valid_f32, jnp.asarray([[q0]], jnp.int32),
                swa_idx=swa_idx, layer_idx=layer_idx, slot_id=slot_id,
                qk_clip=QK_CLIP, rel_clip_thr=REL_CLIP_THR,
            )

    _assert_isolated(run(clean), run(poisoned))


# ---------------------------------------------------------------------------
# DSpark drafter context and the FWHT mixed-batch local attention
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("int8_ctx", [False, True])
def test_dspark_ctx_attention_ignores_stale_ctx_slots(int8_ctx: bool):
    rng = np.random.default_rng(300 + int(int8_ctx))
    bsz, block, ctx_len = 2, 8, 256
    q = _bf16(rng, (bsz, block, H_Q, HD), 0.5)
    k_blk = _bf16(rng, (bsz, block, H_KV, HD), 0.5)
    v_blk = _bf16(rng, (bsz, block, H_KV, HD), 0.5)
    k_ctx = _bf16(rng, (bsz, H_KV, ctx_len, HD), 0.5)
    v_ctx = _bf16(rng, (bsz, H_KV, ctx_len, HD), 0.5)
    valid = rng.random((bsz, ctx_len)) < 0.6
    valid[1, 96:] = False  # a short session on a slot a longer one used before
    ctx_valid = jnp.asarray(valid)
    stale_kv = ~valid[:, None, :, None]
    stale_sc = ~valid[:, None, :]

    if int8_ctx:
        k_i8, k_sc, v_i8, v_sc = quantize_dspark_ctx_kv_i8(k_ctx, v_ctx)
        clean = (k_i8, v_i8, k_sc, v_sc)
        poisoned = (
            _other_i8(rng, np.asarray(k_i8), stale_kv),
            _other_i8(rng, np.asarray(v_i8), stale_kv),
            _nan_at(k_sc, stale_sc),
            _nan_at(v_sc, stale_sc),
        )

        def run(ctx):
            kc, vc, ks, vs = ctx
            return dspark_two_way_attn_v3(q, k_blk, v_blk, kc, vc, ctx_valid, k_ctx_sc=ks, v_ctx_sc=vs)
    else:
        clean = (k_ctx, v_ctx)
        poisoned = (_nan_at(k_ctx, stale_kv), _nan_at(v_ctx, stale_kv))

        def run(ctx):
            return dspark_two_way_attn_v3(q, k_blk, v_blk, *ctx, ctx_valid)

    _assert_isolated(run(clean), run(poisoned))


def test_fwht_local_attention_ignores_stale_prior_slots():
    rng = np.random.default_rng(310)
    bsz, q_len, w_prior = 2, 8, 64
    q0 = np.array([1100, 64], dtype=np.int32)
    q_pos = q0[:, None] + np.arange(q_len, dtype=np.int32)[None, :]
    prior_pos = np.stack([np.arange(1100 - w_prior, 1100), np.arange(w_prior)]).astype(np.int32)
    prior_pos[0, 5:7] = -1          # reset slots
    prior_pos[0, 7] = 1100 - 1030   # outside every query's window
    prior_pos[1, 32:] = -1
    live = (prior_pos >= 0) & (prior_pos <= q_pos[:, -1:]) & (q0[:, None] - prior_pos < W)
    stale = ~live[:, None, :, None]
    k_prior = _bf16(rng, (bsz, H_KV, w_prior, HD), 0.3)
    v_prior = _bf16(rng, (bsz, H_KV, w_prior, HD), 0.3)
    q, r, sinks = _queries(rng, bsz, q_len)
    rel_w = _bf16(rng, (W, D_REL), 0.1)
    k_new = _bf16(rng, (bsz, q_len, H_KV, HD), 0.3)
    v_new = _bf16(rng, (bsz, q_len, H_KV, HD), 0.3)

    def run(kv):
        return _local_causal_rel_sink_attention(
            q, r, sinks, rel_w, *kv, jnp.asarray(prior_pos), k_new, v_new, jnp.asarray(q_pos)
        )

    _assert_isolated(run((k_prior, v_prior)), run((_nan_at(k_prior, stale), _nan_at(v_prior, stale))))
