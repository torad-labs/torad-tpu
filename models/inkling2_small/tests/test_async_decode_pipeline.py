"""Comprehensive unit & simulation tests for Wave D-1 `async_decode_pipeline.py`.

Covers:
  1. Bit-exact parity of `advance_plain_meta_on_device` and `advance_dspark_meta_on_device`
     against host NumPy `meta` construction (`engine.py` layout) across:
       - `B in (1, 2, 4, 8)` (full and padded batches),
       - `use_shared_prefix=True` and `False`,
       - `draft_depth in (1, 4, 7, 15)` (`verify_q in (2, 5, 8, 16)`),
       - page-boundary crossings (`1018 -> 1025`, `1018 -> 1021`, `1023 -> 1024`, `2046 -> 2052`),
       - variable `n_accepts` (`1..verify_q` + out-of-range clipping),
       - 32-bit LCG `rng_seed` progression and multi-step JIT chains.
  2. Exhaustive `can_pipeline_step` / `check_pipeline_eligibility` invariant enforcement
     (batch/order/mode/regime identity, cancel/`async_stopped`/finished, `prefill_due`,
     page headroom, `max_context` headroom, and `max_tokens` budget headroom).
  3. Full double-buffered multi-step simulation of `AsyncDecodePipelineController`:
       - 100% token-exact & history-exact parity vs synchronous decode over 20 steps (`B=1`, `B=4`,
         Plain and DSpark with stochastic RNG seed coupling & page-boundary crossings),
       - strict pipeline overlap proof (`dispatch(t+1)` occurs BEFORE `materialize(t)`),
       - EOS overshoot suppression (`B=1` and `B=4`: zero leaked tokens, deferred `commit_turn=False`
         close preserving completed full pages, uninterrupted continuation of surviving rows),
       - automatic lookahead disable on `remaining_max_tokens <= step_max_tokens`, `prefill_due`,
         `max_context` boundary, cancellation, and `async_stopped`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from models.inkling2_small.serving.async_decode_pipeline import (
    DEFAULT_PAGE_SIZE,
    PLAIN_META_HDR,
    AsyncDecodePipelineController,
    DeferredSessionClose,
    InFlightDecodeHandle,
    MaterializedDecodeStep,
    PipelineBatchSignature,
    advance_dspark_meta_on_device,
    advance_plain_meta_on_device,
    advance_rng_seed_lcg,
    advance_rng_seed_lcg_int,
    can_pipeline_step,
    check_pipeline_eligibility,
    dspark_meta_layout,
    make_batch_signature,
)


# ---------------------------------------------------------------------------
# Host NumPy reference builders matching `engine.py` lines 5195-5237 & 5363-5408
# ---------------------------------------------------------------------------
@dataclass
class _SimSession:
    session_id: str
    slot_id: int
    token_ids: list[int]
    page_table: list[int]
    dspark_pos: int = 0


@dataclass
class _SimReq:
    max_tokens: int
    cancelled: threading.Event = field(default_factory=threading.Event)


@dataclass
class _SimActive:
    session_id: str
    req: _SimReq
    tpu_emitted_tokens: int = 0
    async_stopped: bool = False
    finished: bool = False


def _build_host_plain_meta(
    sessions: Sequence[_SimSession],
    input_tokens: Sequence[int],
    *,
    b_pad: int,
    pb: int,
    temps: Sequence[float],
    top_ps: Sequence[float],
    rng_seed: int,
    shared_p: int = 0,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> np.ndarray:
    """Exact mirror of `LiveTPUv3Engine.decode_step_plain` meta construction."""
    n_act = len(sessions)
    meta = np.zeros((b_pad, PLAIN_META_HDR + pb), dtype=np.int32)
    meta[:, 4] = 1
    one_bits = int(np.float32(1.0).view(np.int32))
    meta[:, 8] = one_bits

    for i in range(n_act):
        s = sessions[i]
        p = len(s.token_ids)
        meta[i, 0] = int(input_tokens[i])
        meta[i, 1] = p
        meta[i, 2] = s.slot_id
        meta[i, 3] = 1
        meta[i, 4] = p + 1
        meta[i, 5] = s.page_table[min(p // page_size, pb - 1)]
        meta[i, 6] = p % page_size
        meta[i, 7] = int(np.float32(temps[i]).view(np.int32))
        meta[i, 8] = int(np.float32(top_ps[i]).view(np.int32))
        n_pt = min(len(s.page_table), pb)
        if n_pt:
            meta[i, PLAIN_META_HDR : PLAIN_META_HDR + n_pt] = s.page_table[:n_pt]

    if shared_p > 0 and b_pad > n_act:
        pad_pos = (shared_p + 1) * page_size
        for i in range(n_act, b_pad):
            meta[i, PLAIN_META_HDR : PLAIN_META_HDR + shared_p] = meta[
                0, PLAIN_META_HDR : PLAIN_META_HDR + shared_p
            ]
            meta[i, 1] = pad_pos
            meta[i, 4] = pad_pos + 1

    meta[0, 9] = int(np.uint32(rng_seed).view(np.int32))
    meta[0, 10] = int(shared_p)
    return meta


def _build_host_dspark_meta(
    sessions: Sequence[_SimSession],
    anchor_tokens: Sequence[int],
    *,
    verify_q: int,
    b_pad: int,
    pb: int,
    temps: Sequence[float],
    top_ps: Sequence[float],
    rng_seed: int,
    min_survival: float = 0.15,
    shared_p: int = 0,
    page_size: int = DEFAULT_PAGE_SIZE,
) -> np.ndarray:
    """Exact mirror of `LiveTPUv3Engine.decode_step_dspark` meta construction."""
    c_base, meta_hdr = dspark_meta_layout(verify_q)
    n_act = len(sessions)
    meta = np.zeros((b_pad, meta_hdr + pb), dtype=np.int32)
    meta[:, c_base + 1] = int(np.float32(1.0).view(np.int32))

    for i in range(n_act):
        s = sessions[i]
        p0 = len(s.token_ids)
        meta[i, 0] = int(anchor_tokens[i])
        meta[i, 1] = p0
        meta[i, 2] = s.slot_id
        meta[i, 3] = 1
        for j in range(verify_q):
            pj = p0 + j
            meta[i, 4 + j] = s.page_table[min(pj // page_size, pb - 1)]
            meta[i, 4 + verify_q + j] = pj % page_size
        meta[i, c_base + 0] = int(np.float32(temps[i]).view(np.int32))
        meta[i, c_base + 1] = int(np.float32(top_ps[i]).view(np.int32))
        n_pt = min(len(s.page_table), pb)
        if n_pt:
            meta[i, meta_hdr : meta_hdr + n_pt] = s.page_table[:n_pt]

    if shared_p > 0 and b_pad > n_act:
        pad_pos = (shared_p + 1) * page_size
        for i in range(n_act, b_pad):
            meta[i, meta_hdr : meta_hdr + shared_p] = meta[
                0, meta_hdr : meta_hdr + shared_p
            ]
            meta[i, 1] = pad_pos

    meta[0, c_base + 2] = int(np.uint32(rng_seed).view(np.int32))
    meta[0, c_base + 3] = int(np.float32(min_survival).view(np.int32))
    meta[0, c_base + 4] = int(shared_p)
    return meta


def _make_sessions(
    lengths: Sequence[int],
    *,
    num_pages: int = 8,
    shared_prefix_pages: int = 0,
) -> list[_SimSession]:
    out: list[_SimSession] = []
    next_priv = 100
    for idx, sl in enumerate(lengths):
        pt: list[int] = []
        for p in range(num_pages):
            if p < shared_prefix_pages:
                pt.append(10 + p)
            else:
                pt.append(next_priv)
                next_priv += 1
        out.append(
            _SimSession(
                session_id=f"s{idx}",
                slot_id=idx + 1,
                token_ids=list(range(1000 * idx + 1, 1000 * idx + 1 + sl)),
                page_table=pt,
                dspark_pos=sl,
            )
        )
    return out


# ---------------------------------------------------------------------------
# 1. Pure-JAX On-Device Metadata Advancer Parity Tests
# ---------------------------------------------------------------------------
class TestRngSeedLcg:
    def test_lcg_bit_exact_and_non_negative(self) -> None:
        jit_lcg = jax.jit(advance_rng_seed_lcg)
        seeds = [0, 1, 42, 123456789, 0x7FFFFFFF, -1, -987654321, 0x40000000]
        for s in seeds:
            cur_host = s
            cur_dev = jnp.int32(s)
            seen: set[int] = set()
            for _ in range(32):
                cur_host = advance_rng_seed_lcg_int(cur_host)
                cur_dev = jit_lcg(cur_dev)
                val = int(np.asarray(cur_dev))
                assert val == cur_host
                assert 0 <= val <= 0x7FFFFFFF
                seen.add(val)
            assert len(seen) == 32


class TestAdvancePlainMetaOnDevice:
    @pytest.mark.parametrize("b_pad", [1, 2, 4, 8])
    @pytest.mark.parametrize("use_shared_prefix", [False, True])
    def test_bit_exact_parity_batches_and_padding(
        self, b_pad: int, use_shared_prefix: bool
    ) -> None:
        jit_adv = jax.jit(
            advance_plain_meta_on_device,
            static_argnames=("page_size", "meta_hdr"),
        )
        n_act = b_pad if b_pad == 1 else max(1, b_pad - (1 if b_pad <= 2 else 2))
        shared_p = 2 if (use_shared_prefix and n_act >= 1) else 0
        pb = 8

        # Include page-boundary positions (1023 -> 1024, 2047 -> 2048, 3071 -> 3072)
        base_lens = [3100, 1023, 2047, 4095, 500, 3071, 4096, 1022]
        if use_shared_prefix:
            base_lens = [3100, 3071, 4095, 3500, 3072, 4096, 3200, 3300]
        sessions = _make_sessions(
            base_lens[:n_act], num_pages=pb, shared_prefix_pages=shared_p
        )
        in_toks = [100 + i for i in range(n_act)]
        temps = [0.0 if i % 2 == 0 else 0.7 for i in range(n_act)]
        top_ps = [1.0 if i % 2 == 0 else 0.92 for i in range(n_act)]
        seed0 = 314159265

        meta0 = _build_host_plain_meta(
            sessions,
            in_toks,
            b_pad=b_pad,
            pb=pb,
            temps=temps,
            top_ps=top_ps,
            rng_seed=seed0,
            shared_p=shared_p,
        )
        next_toks_pad = np.zeros((b_pad,), dtype=np.int32)
        for i in range(n_act):
            next_toks_pad[i] = 5000 + i
        for i in range(n_act, b_pad):
            # Poison padded rows to prove they are ignored completely!
            next_toks_pad[i] = 999999

        meta1_dev = np.asarray(
            jit_adv(jnp.asarray(meta0), jnp.asarray(next_toks_pad), page_size=1024, meta_hdr=11)
        )

        # Advance host sessions and rebuild host NumPy meta from scratch
        for i, s in enumerate(sessions):
            s.token_ids.append(in_toks[i])
        seed1 = advance_rng_seed_lcg_int(seed0)
        meta1_host = _build_host_plain_meta(
            sessions,
            [int(next_toks_pad[i]) for i in range(n_act)],
            b_pad=b_pad,
            pb=pb,
            temps=temps,
            top_ps=top_ps,
            rng_seed=seed1,
            shared_p=shared_p,
        )

        assert meta1_dev.dtype == np.int32
        assert meta1_dev.shape == meta1_host.shape
        np.testing.assert_array_equal(meta1_dev, meta1_host)

        # Explicitly verify padded rows (including shared_prefix pad_pos) were untouched
        if b_pad > n_act:
            np.testing.assert_array_equal(meta1_dev[n_act:], meta0[n_act:])

    def test_plain_page_boundary_crossings_chained(self) -> None:
        jit_adv = jax.jit(advance_plain_meta_on_device, static_argnames=("page_size", "meta_hdr"))
        pb = 6
        # Cross 1023 -> 1024 and 2047 -> 2048 over chained steps
        sessions = _make_sessions([1022, 2046], num_pages=pb)
        in_toks = [11, 22]
        temps = [0.8, 0.8]
        top_ps = [1.0, 1.0]
        seed = 7777

        meta_dev = jnp.asarray(
            _build_host_plain_meta(
                sessions, in_toks, b_pad=4, pb=pb, temps=temps, top_ps=top_ps, rng_seed=seed
            )
        )
        for step in range(6):
            next_t = np.array([200 + step, 300 + step, 77777, 88888], dtype=np.int32)
            meta_dev = jit_adv(meta_dev, jnp.asarray(next_t), page_size=1024, meta_hdr=11)

            for i, s in enumerate(sessions):
                s.token_ids.append(in_toks[i])
            in_toks = [int(next_t[0]), int(next_t[1])]
            seed = advance_rng_seed_lcg_int(seed)
            meta_host = _build_host_plain_meta(
                sessions, in_toks, b_pad=4, pb=pb, temps=temps, top_ps=top_ps, rng_seed=seed
            )
            np.testing.assert_array_equal(np.asarray(meta_dev), meta_host)

        # Confirm page crossings landed on logical page 1 (pos 1028) and logical page 2 (pos 2052)
        m_np = np.asarray(meta_dev)
        assert int(m_np[0, 1]) == 1028
        assert int(m_np[0, 5]) == sessions[0].page_table[1]
        assert int(m_np[0, 6]) == 4
        assert int(m_np[1, 1]) == 2052
        assert int(m_np[1, 5]) == sessions[1].page_table[2]
        assert int(m_np[1, 6]) == 4

    def test_plain_validation_errors(self) -> None:
        meta = jnp.zeros((2, 15), dtype=jnp.int32)
        toks = jnp.zeros((2,), dtype=jnp.int32)
        with pytest.raises(ValueError, match="page_size"):
            advance_plain_meta_on_device(meta, toks, page_size=0)
        with pytest.raises(ValueError, match="meta_hdr"):
            advance_plain_meta_on_device(meta, toks, meta_hdr=10)
        with pytest.raises(ValueError, match="next_tokens"):
            advance_plain_meta_on_device(meta, jnp.zeros((3,), dtype=jnp.int32))
        with pytest.raises(ValueError, match="exceed meta_hdr"):
            advance_plain_meta_on_device(jnp.zeros((2, 11), dtype=jnp.int32), toks)


class TestAdvanceDSparkMetaOnDevice:
    @pytest.mark.parametrize("draft_depth", [1, 4, 7, 15])
    @pytest.mark.parametrize("b_pad", [1, 2, 4, 8])
    @pytest.mark.parametrize("use_shared_prefix", [False, True])
    def test_bit_exact_parity_all_depths_batches_and_padding(
        self, draft_depth: int, b_pad: int, use_shared_prefix: bool
    ) -> None:
        verify_q = draft_depth + 1
        c_base, meta_hdr = dspark_meta_layout(verify_q)
        assert c_base == 4 + 2 * verify_q
        assert meta_hdr == c_base + 5

        jit_adv = jax.jit(
            advance_dspark_meta_on_device,
            static_argnames=("verify_q", "page_size"),
        )

        n_act = b_pad if b_pad == 1 else max(1, b_pad - (1 if b_pad <= 2 else 2))
        shared_p = 2 if use_shared_prefix else 0
        pb = 8

        # Cover key page boundaries: 1018 -> 1025, 1023 -> 1024, 2046 -> 2052, etc.
        lens_pool = (
            [3066, 3071, 4094, 3072, 3500, 4090, 3100, 3200]
            if use_shared_prefix
            else [1018, 1023, 2046, 512, 1020, 2040, 3070, 0]
        )
        sessions = _make_sessions(
            lens_pool[:n_act], num_pages=pb, shared_prefix_pages=shared_p
        )
        anchors = [700 + i for i in range(n_act)]
        temps = [1.0 if i % 2 == 0 else 0.6 for i in range(n_act)]
        top_ps = [1.0 if i % 2 == 0 else 0.95 for i in range(n_act)]
        seed0 = 271828182
        min_surv = 0.25

        meta0 = _build_host_dspark_meta(
            sessions,
            anchors,
            verify_q=verify_q,
            b_pad=b_pad,
            pb=pb,
            temps=temps,
            top_ps=top_ps,
            rng_seed=seed0,
            min_survival=min_surv,
            shared_p=shared_p,
        )

        # Build distinct emitted tokens & varied `n_accepts` across 1..verify_q
        emitted = np.zeros((b_pad, verify_q), dtype=np.int32)
        n_accepts = np.ones((b_pad,), dtype=np.int32)
        for i in range(b_pad):
            for j in range(verify_q):
                emitted[i, j] = 10_000 + i * 100 + j
            # Exercise 1, verify_q, and interior values across rows
            n_accepts[i] = ((i * 3) % verify_q) + 1
        # Poison padded rows' n_accepts & emitted to prove padded rows stay untouched
        for i in range(n_act, b_pad):
            n_accepts[i] = verify_q
            emitted[i, :] = 888888

        meta1_dev = np.asarray(
            jit_adv(
                jnp.asarray(meta0),
                jnp.asarray(emitted),
                jnp.asarray(n_accepts),
                verify_q=verify_q,
                page_size=1024,
            )
        )

        # Replicate host update from `engine.py` lines 5435-5444 and rebuild host meta
        next_anchors: list[int] = []
        for i, s in enumerate(sessions):
            n_acc = int(n_accepts[i])
            row_emitted = [int(emitted[i, j]) for j in range(n_acc)]
            s.token_ids.append(anchors[i])
            if n_acc > 1:
                s.token_ids.extend(row_emitted[:-1])
            next_anchors.append(row_emitted[-1])

        seed1 = advance_rng_seed_lcg_int(seed0)
        meta1_host = _build_host_dspark_meta(
            sessions,
            next_anchors,
            verify_q=verify_q,
            b_pad=b_pad,
            pb=pb,
            temps=temps,
            top_ps=top_ps,
            rng_seed=seed1,
            min_survival=min_surv,
            shared_p=shared_p,
        )

        assert meta1_dev.dtype == np.int32
        assert meta1_dev.shape == meta1_host.shape
        np.testing.assert_array_equal(meta1_dev, meta1_host)

        # Padded rows must be bit-identical to step 0
        if b_pad > n_act:
            np.testing.assert_array_equal(meta1_dev[n_act:], meta0[n_act:])

    @pytest.mark.parametrize(
        "p0,n_acc,expected_p0_next",
        [
            (1018, 7, 1025),
            (1018, 3, 1021),  # straddles page 0 (1021..1023) & page 1 (1024..1028)!
            (1023, 1, 1024),
            (2046, 6, 2052),
            (2046, 1, 2047),  # straddles page 1 (2047) & page 2 (2048..2054)!
        ],
    )
    def test_dspark_exact_page_boundary_crossings(
        self, p0: int, n_acc: int, expected_p0_next: int
    ) -> None:
        verify_q = 8
        c_base, _ = dspark_meta_layout(verify_q)
        pb = 6
        sessions = _make_sessions([p0], num_pages=pb)
        meta0 = _build_host_dspark_meta(
            sessions,
            [42],
            verify_q=verify_q,
            b_pad=1,
            pb=pb,
            temps=[0.8],
            top_ps=[1.0],
            rng_seed=12345,
        )
        emitted = np.arange(500, 500 + verify_q, dtype=np.int32)[None, :]
        n_accepts = np.array([n_acc], dtype=np.int32)

        meta1 = np.asarray(
            advance_dspark_meta_on_device(
                jnp.asarray(meta0),
                jnp.asarray(emitted),
                jnp.asarray(n_accepts),
                verify_q=verify_q,
                page_size=1024,
            )
        )
        assert int(meta1[0, 0]) == 500 + n_acc - 1
        assert int(meta1[0, 1]) == expected_p0_next
        for j in range(verify_q):
            pj = expected_p0_next + j
            assert int(meta1[0, 4 + j]) == sessions[0].page_table[pj // 1024]
            assert int(meta1[0, 4 + verify_q + j]) == pj % 1024
        assert int(meta1[0, c_base + 2]) == advance_rng_seed_lcg_int(12345)

    def test_dspark_n_accepts_sweep_and_clipping(self) -> None:
        verify_q = 8
        pb = 4
        for raw_n in (0, 1, 2, 3, 4, 5, 6, 7, 8, 12):
            clamped = max(1, min(raw_n, verify_q))
            sessions = _make_sessions([1019], num_pages=pb)
            meta0 = _build_host_dspark_meta(
                sessions,
                [99],
                verify_q=verify_q,
                b_pad=1,
                pb=pb,
                temps=[0.0],
                top_ps=[1.0],
                rng_seed=7,
            )
            emitted = np.array([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=np.int32)
            meta1 = np.asarray(
                advance_dspark_meta_on_device(
                    jnp.asarray(meta0),
                    jnp.asarray(emitted),
                    jnp.asarray([raw_n], dtype=jnp.int32),
                    verify_q=verify_q,
                    page_size=1024,
                )
            )
            assert int(meta1[0, 0]) == int(emitted[0, clamped - 1])
            assert int(meta1[0, 1]) == 1019 + clamped

    def test_dspark_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="verify_q"):
            dspark_meta_layout(1)
        with pytest.raises(ValueError, match="verify_q"):
            dspark_meta_layout(17)
        meta = jnp.zeros((2, 30), dtype=jnp.int32)
        em = jnp.zeros((2, 8), dtype=jnp.int32)
        na = jnp.ones((2,), dtype=jnp.int32)
        with pytest.raises(ValueError, match="emitted"):
            advance_dspark_meta_on_device(meta, jnp.zeros((2, 7), dtype=jnp.int32), na, verify_q=8)
        with pytest.raises(ValueError, match="n_accepts"):
            advance_dspark_meta_on_device(meta, em, jnp.ones((3,), dtype=jnp.int32), verify_q=8)
        with pytest.raises(ValueError, match="exceed meta_hdr"):
            advance_dspark_meta_on_device(jnp.zeros((2, 25), dtype=jnp.int32), em, na, verify_q=8)

    @pytest.mark.parametrize("draft_depth", [1, 4, 7, 15])
    def test_dspark_multi_step_chained_jit_parity(self, draft_depth: int) -> None:
        verify_q = draft_depth + 1
        pb = 8
        jit_adv = jax.jit(
            advance_dspark_meta_on_device,
            static_argnames=("verify_q", "page_size"),
        )
        sessions = _make_sessions([1016, 2042], num_pages=pb)
        anchors = [101, 202]
        temps = [0.9, 0.4]
        top_ps = [1.0, 0.95]
        seed = 135792468

        meta_dev = jnp.asarray(
            _build_host_dspark_meta(
                sessions,
                anchors,
                verify_q=verify_q,
                b_pad=4,
                pb=pb,
                temps=temps,
                top_ps=top_ps,
                rng_seed=seed,
            )
        )
        for step in range(10):
            emitted = np.zeros((4, verify_q), dtype=np.int32)
            for i in range(4):
                for j in range(verify_q):
                    emitted[i, j] = 20_000 + step * 500 + i * 30 + j
            n_acc = np.array(
                [((step + 0) % verify_q) + 1, ((step * 2 + 1) % verify_q) + 1, verify_q, 1],
                dtype=np.int32,
            )
            meta_dev = jit_adv(
                meta_dev,
                jnp.asarray(emitted),
                jnp.asarray(n_acc),
                verify_q=verify_q,
                page_size=1024,
            )
            next_anc: list[int] = []
            for i, s in enumerate(sessions):
                k = int(n_acc[i])
                row = [int(emitted[i, j]) for j in range(k)]
                s.token_ids.append(anchors[i])
                if k > 1:
                    s.token_ids.extend(row[:-1])
                next_anc.append(row[-1])
            anchors = next_anc
            seed = advance_rng_seed_lcg_int(seed)
            meta_host = _build_host_dspark_meta(
                sessions,
                anchors,
                verify_q=verify_q,
                b_pad=4,
                pb=pb,
                temps=temps,
                top_ps=top_ps,
                rng_seed=seed,
            )
            np.testing.assert_array_equal(np.asarray(meta_dev), meta_host)

    def test_production_pb288_inside_shard_map(self) -> None:
        """Verify both advancers trace & execute inside `jax.jit(jax.shard_map(...))` at `pb=288`."""
        from jax.sharding import Mesh, PartitionSpec as P

        mesh = Mesh(np.array(jax.devices()[:1]), axis_names=("tp",))
        pb = 288
        verify_q = 8
        # Cross page 286 -> 287 (near 294,912 full context!)
        p_near_end = 286 * 1024 + 1020
        sessions_p = _make_sessions([p_near_end], num_pages=pb)
        meta_p0 = _build_host_plain_meta(
            sessions_p, [77], b_pad=1, pb=pb, temps=[1.0], top_ps=[1.0], rng_seed=999
        )
        sessions_d = _make_sessions([p_near_end], num_pages=pb)
        meta_d0 = _build_host_dspark_meta(
            sessions_d, [77], verify_q=verify_q, b_pad=1, pb=pb, temps=[1.0], top_ps=[1.0], rng_seed=999
        )

        rep = P()
        plain_sharded = jax.jit(
            jax.shard_map(
                lambda m, nt: advance_plain_meta_on_device(m, nt, page_size=1024, meta_hdr=PLAIN_META_HDR),
                mesh=mesh,
                in_specs=(rep, rep),
                out_specs=rep,
                check_vma=False,
            )
        )
        dspark_sharded = jax.jit(
            jax.shard_map(
                lambda m, em, na: advance_dspark_meta_on_device(m, em, na, verify_q=verify_q, page_size=1024),
                mesh=mesh,
                in_specs=(rep, rep, rep),
                out_specs=rep,
                check_vma=False,
            )
        )

        mp1 = np.asarray(plain_sharded(jnp.asarray(meta_p0), jnp.asarray([88], dtype=jnp.int32)))
        assert mp1.shape == (1, PLAIN_META_HDR + pb)
        assert int(mp1[0, 0]) == 88
        assert int(mp1[0, 1]) == p_near_end + 1
        assert int(mp1[0, 5]) == sessions_p[0].page_table[(p_near_end + 1) // 1024]

        em = jnp.arange(10, 10 + verify_q, dtype=jnp.int32)[None, :]
        md1 = np.asarray(dspark_sharded(jnp.asarray(meta_d0), em, jnp.asarray([6], dtype=jnp.int32)))
        c_base, meta_hdr = dspark_meta_layout(verify_q)
        assert md1.shape == (1, meta_hdr + pb)
        assert int(md1[0, 0]) == 15
        assert int(md1[0, 1]) == p_near_end + 6  # crossed into logical page 287!
        assert int(md1[0, 4]) == sessions_d[0].page_table[287]
        assert int(md1[0, 4 + verify_q]) == (p_near_end + 6) % 1024
        assert int(md1[0, c_base + 2]) == advance_rng_seed_lcg_int(999)


# ---------------------------------------------------------------------------
# 2. Eligibility Predicate Invariant Tests
# ---------------------------------------------------------------------------
class TestCanPipelineStepInvariants:
    def _base_kwargs(self) -> dict[str, Any]:
        sessions = _make_sessions([100, 200], num_pages=2)
        acts = [
            _SimActive("s0", _SimReq(max_tokens=64), tpu_emitted_tokens=10),
            _SimActive("s1", _SimReq(max_tokens=64), tpu_emitted_tokens=10),
        ]
        prev_sig = make_batch_signature(
            mode="dspark",
            session_ids=["s0", "s1"],
            temperatures=[0.8, 0.8],
            top_ps=[1.0, 1.0],
            shared_p=0,
            b_pad=2,
            pb=4,
            verify_q=8,
        )
        return dict(
            mode="dspark",
            session_ids=["s0", "s1"],
            sessions={s.session_id: s for s in sessions},
            active_decodes=acts,
            temperatures=[0.8, 0.8],
            top_ps=[1.0, 1.0],
            shared_p=0,
            b_pad=2,
            pb=4,
            step_max_tokens=8,
            max_context=4096,
            page_size=1024,
            prefill_due=False,
            prev_signature=prev_sig,
        )

    def test_baseline_eligible(self) -> None:
        kw = self._base_kwargs()
        assert can_pipeline_step(**kw) is True
        elig = check_pipeline_eligibility(**kw)
        assert elig.eligible is True
        assert elig.reason == "ok"

    def test_invariant1_session_order_mode_regime_changes(self) -> None:
        # Reordered sessions
        kw = self._base_kwargs()
        kw["session_ids"] = ["s1", "s0"]
        kw["active_decodes"] = list(reversed(kw["active_decodes"]))
        assert check_pipeline_eligibility(**kw).reason == "signature_mismatch"

        # Mode mismatch
        kw = self._base_kwargs()
        kw["mode"] = "plain"
        kw["step_max_tokens"] = 1
        assert check_pipeline_eligibility(**kw).reason == "signature_mismatch"

        # Temperature / top_p / shared_p / b_pad / pb mismatch
        for field_name, bad_val in (
            ("temperatures", [0.8, 0.5]),
            ("top_ps", [1.0, 0.9]),
            ("shared_p", 1),
            ("b_pad", 4),
            ("pb", 8),
            ("use_adaptive", True),
        ):
            kw = self._base_kwargs()
            kw[field_name] = bad_val
            elig = check_pipeline_eligibility(**kw)
            assert elig.eligible is False
            assert elig.reason == "signature_mismatch"

        # Duplicate session IDs rejected
        kw = self._base_kwargs()
        kw["prev_signature"] = None
        kw["session_ids"] = ["s0", "s0"]
        assert check_pipeline_eligibility(**kw).reason == "duplicate_session_id"

    def test_invariant2_cancelled_async_stopped_finished(self) -> None:
        kw = self._base_kwargs()
        kw["active_decodes"][1].req.cancelled.set()
        elig = check_pipeline_eligibility(**kw)
        assert elig.eligible is False
        assert elig.reason == "session_cancelled"
        assert elig.failing_session_id == "s1"

        kw = self._base_kwargs()
        kw["active_decodes"][0].async_stopped = True
        elig = check_pipeline_eligibility(**kw)
        assert elig.eligible is False
        assert elig.reason == "session_async_stopped"
        assert elig.failing_session_id == "s0"

        kw = self._base_kwargs()
        kw["active_decodes"][0].finished = True
        elig = check_pipeline_eligibility(**kw)
        assert elig.eligible is False
        assert elig.reason == "session_finished"

        kw = self._base_kwargs()
        kw["finished_after_inflight"] = frozenset({"s1"})
        elig = check_pipeline_eligibility(**kw)
        assert elig.eligible is False
        assert elig.reason == "session_finished_after_inflight"

    def test_invariant3_prefill_due(self) -> None:
        kw = self._base_kwargs()
        kw["prefill_due"] = True
        elig = check_pipeline_eligibility(**kw)
        assert elig.eligible is False
        assert elig.reason == "prefill_due"

    def test_invariant4_exact_page_context_and_max_tokens_boundaries(self) -> None:
        # Page headroom boundary: 2 pages * 1024 = 2048, 2 * 8 = 16 -> exact boundary 2032
        kw = self._base_kwargs()
        kw["sessions"]["s0"].token_ids = [1] * 2032
        assert can_pipeline_step(**kw) is True
        kw["sessions"]["s0"].token_ids = [1] * 2033
        elig = check_pipeline_eligibility(**kw)
        assert elig.eligible is False
        assert elig.reason == "insufficient_page_headroom"
        assert elig.failing_session_id == "s0"

        # Context headroom boundary: max_context=2048, pages=4 (plenty), 2*8=16 -> exact 2032
        kw = self._base_kwargs()
        kw["sessions"]["s1"].page_table = [10, 11, 12, 13]
        kw["max_context"] = 2048
        kw["sessions"]["s1"].token_ids = [1] * 2032
        assert can_pipeline_step(**kw) is True
        kw["sessions"]["s1"].token_ids = [1] * 2033
        elig = check_pipeline_eligibility(**kw)
        assert elig.eligible is False
        assert elig.reason == "insufficient_context_headroom"
        assert elig.failing_session_id == "s1"

        # max_tokens headroom boundary: enough output budget for both steps
        kw = self._base_kwargs()
        kw["active_decodes"][1].req.max_tokens = 20
        kw["active_decodes"][1].tpu_emitted_tokens = 4  # remaining = 16 (two 8-token steps)
        assert can_pipeline_step(**kw) is True
        kw["active_decodes"][1].tpu_emitted_tokens = 5  # remaining = 15 (one token short)
        elig = check_pipeline_eligibility(**kw)
        assert elig.eligible is False
        assert elig.reason == "insufficient_max_tokens_headroom"
        assert elig.failing_session_id == "s1"

        # pb narrower than len(page_table) is also respected
        kw = self._base_kwargs()
        kw["prev_signature"] = None
        kw["pb"] = 1
        kw["sessions"]["s0"].token_ids = [1] * 1009  # 1009 + 16 = 1025 > 1 * 1024
        assert check_pipeline_eligibility(**kw).reason == "insufficient_page_headroom"


# ---------------------------------------------------------------------------
# 3. Full Double-Buffered Multi-Step Simulation Harness & Tests
# ---------------------------------------------------------------------------
EOS_TOKEN_ID = 999_999


class _MockTPUDeviceSimulator:
    """Deterministic CPU JAX simulator of TPU Plain & DSpark steps with on-device meta advance.

    Computes deterministic token outputs as a pure function of `(tok/anchor, pos, slot_id,
    write_phys, write_offs, rng_seed)` so ANY divergence in on-device metadata progression,
    page-boundary addressing, or LCG RNG progression immediately changes emitted tokens!

    Also records an ordered `events` log (`("dispatch_init", k)`, `("dispatch_chained", k)`,
    `("materialize", k)`) to prove strict 1-step overlap!
    """

    def __init__(
        self,
        *,
        mode: str,
        verify_q: int = 8,
        page_size: int = DEFAULT_PAGE_SIZE,
        eos_at_pos: Optional[dict[int, int]] = None,  # slot_id -> pos where EOS is emitted
    ) -> None:
        self.mode = mode
        self.verify_q = verify_q if mode == "dspark" else 1
        self.page_size = page_size
        self.eos_at_pos = dict(eos_at_pos or {})
        self.events: list[tuple[str, int]] = []
        self.dispatch_seq: int = 0
        self.init_dispatches: int = 0
        self.chained_dispatches: int = 0

        if mode == "plain":
            self._adv_fn = jax.jit(
                advance_plain_meta_on_device,
                static_argnames=("page_size", "meta_hdr"),
            )
        else:
            self._adv_fn = jax.jit(
                advance_dspark_meta_on_device,
                static_argnames=("verify_q", "page_size"),
            )

    def _run_device_step(self, meta_j: jax.Array) -> tuple[jax.Array, Optional[jax.Array], jax.Array]:
        meta_np = np.asarray(meta_j, dtype=np.int32)
        b_pad = meta_np.shape[0]
        if self.mode == "plain":
            seed = int(meta_np[0, 9])
            out = np.zeros((b_pad,), dtype=np.int32)
            for i in range(b_pad):
                if meta_np[i, 3] == 0:
                    continue
                tok = int(meta_np[i, 0])
                pos = int(meta_np[i, 1])
                slot = int(meta_np[i, 2])
                wp = int(meta_np[i, 5])
                wo = int(meta_np[i, 6])
                if self.eos_at_pos.get(slot) == pos:
                    out[i] = EOS_TOKEN_ID
                else:
                    # Mix every dynamic meta field so any mismatch breaks parity immediately
                    h = ((tok * 131 + pos * 17 + wp * 31 + wo * 7 + slot * 53 + (seed & 0xFFFF)) % 50000) + 10
                    out[i] = int(h)
            out_j = jnp.asarray(out, dtype=jnp.int32)
            next_meta_j = self._adv_fn(meta_j, out_j, page_size=self.page_size, meta_hdr=PLAIN_META_HDR)
            return out_j, None, next_meta_j

        vq = self.verify_q
        c_base, _ = dspark_meta_layout(vq)
        seed = int(meta_np[0, c_base + 2])
        emitted = np.zeros((b_pad, vq), dtype=np.int32)
        n_accepts = np.ones((b_pad,), dtype=np.int32)
        for i in range(b_pad):
            if meta_np[i, 3] == 0:
                continue
            anc = int(meta_np[i, 0])
            p0 = int(meta_np[i, 1])
            slot = int(meta_np[i, 2])
            # Variable deterministic n_acc in 1..vq driven by pos, slot, and seed
            n_acc = ((p0 + slot * 3 + (seed & 0xFF)) % vq) + 1
            eos_pos = self.eos_at_pos.get(slot)
            for j in range(vq):
                wp = int(meta_np[i, 4 + j])
                wo = int(meta_np[i, 4 + vq + j])
                pj = p0 + j
                if eos_pos is not None and pj == eos_pos:
                    emitted[i, j] = EOS_TOKEN_ID
                    if j + 1 < n_acc:
                        n_acc = j + 1
                else:
                    h = ((anc * 131 + pj * 19 + wp * 29 + wo * 11 + slot * 47 + (seed & 0xFFFF)) % 50000) + 10
                    emitted[i, j] = int(h)
            n_accepts[i] = n_acc
        em_j = jnp.asarray(emitted, dtype=jnp.int32)
        na_j = jnp.asarray(n_accepts, dtype=jnp.int32)
        next_meta_j = self._adv_fn(meta_j, em_j, na_j, verify_q=vq, page_size=self.page_size)
        return em_j, na_j, next_meta_j

    def dispatch_initial(self, meta_np: np.ndarray) -> tuple[jax.Array, Optional[jax.Array], jax.Array]:
        self.dispatch_seq += 1
        self.init_dispatches += 1
        self.events.append(("dispatch_init", self.dispatch_seq))
        return self._run_device_step(jnp.asarray(meta_np, dtype=jnp.int32))

    def dispatch_chained(self, next_meta_j: jax.Array) -> tuple[jax.Array, Optional[jax.Array], jax.Array]:
        self.dispatch_seq += 1
        self.chained_dispatches += 1
        self.events.append(("dispatch_chained", self.dispatch_seq))
        return self._run_device_step(next_meta_j)

    def materialize_hook(self, handle: InFlightDecodeHandle) -> tuple[np.ndarray, Optional[np.ndarray]]:
        self.events.append(("materialize", handle.step_id))
        em_np = np.asarray(handle.emitted_dev, dtype=np.int32)
        na_np = None if handle.n_accepts_dev is None else np.asarray(handle.n_accepts_dev, dtype=np.int32)
        return em_np, na_np


def _run_synchronous_reference(
    *,
    mode: str,
    init_lens: Sequence[int],
    init_tokens: Sequence[int],
    n_steps: int,
    verify_q: int = 8,
    b_pad: int = 4,
    pb: int = 8,
    seed0: int = 424242,
    eos_at_pos: Optional[dict[int, int]] = None,
    max_tokens: int = 10_000,
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Run strictly synchronous host-rebuilt step-by-step decode for exact parity reference."""
    sim = _MockTPUDeviceSimulator(mode=mode, verify_q=verify_q, eos_at_pos=eos_at_pos)
    sessions = _make_sessions(init_lens, num_pages=pb)
    cur_in = {s.session_id: int(tok) for s, tok in zip(sessions, init_tokens)}
    emitted_by_sid: dict[str, list[int]] = {s.session_id: [] for s in sessions}
    active = list(sessions)
    seed = seed0

    for _ in range(n_steps):
        if not active:
            break
        temps = [0.8] * len(active)
        top_ps = [1.0] * len(active)
        in_list = [cur_in[s.session_id] for s in active]
        if mode == "plain":
            meta = _build_host_plain_meta(
                active, in_list, b_pad=b_pad, pb=pb, temps=temps, top_ps=top_ps, rng_seed=seed
            )
            em_j, _, _ = sim.dispatch_initial(meta)
            em_np = np.asarray(em_j, dtype=np.int32)
            seed = advance_rng_seed_lcg_int(seed)
            next_active: list[_SimSession] = []
            for i, s in enumerate(active):
                s.token_ids.append(in_list[i])
                tok = int(em_np[i])
                emitted_by_sid[s.session_id].append(tok)
                cur_in[s.session_id] = tok
                if tok != EOS_TOKEN_ID and len(emitted_by_sid[s.session_id]) < max_tokens:
                    next_active.append(s)
            active = next_active
        else:
            meta = _build_host_dspark_meta(
                active,
                in_list,
                verify_q=verify_q,
                b_pad=b_pad,
                pb=pb,
                temps=temps,
                top_ps=top_ps,
                rng_seed=seed,
            )
            em_j, na_j, _ = sim.dispatch_initial(meta)
            em_np = np.asarray(em_j, dtype=np.int32)
            na_np = np.asarray(na_j, dtype=np.int32)
            seed = advance_rng_seed_lcg_int(seed)
            next_active = []
            for i, s in enumerate(active):
                n_acc = int(na_np[i])
                toks = [int(em_np[i, j]) for j in range(n_acc)]
                s.token_ids.append(in_list[i])
                if n_acc > 1:
                    s.token_ids.extend(toks[:-1])
                s.dspark_pos = len(s.token_ids)
                hit_stop = False
                for t in toks:
                    emitted_by_sid[s.session_id].append(t)
                    if t == EOS_TOKEN_ID or len(emitted_by_sid[s.session_id]) >= max_tokens:
                        hit_stop = True
                        break
                cur_in[s.session_id] = toks[-1]
                if not hit_stop:
                    next_active.append(s)
            active = next_active

    histories = {s.session_id: list(s.token_ids) for s in sessions}
    return emitted_by_sid, histories


class TestAsyncDecodePipelineSimulation:
    @pytest.mark.parametrize("mode", ["plain", "dspark"])
    @pytest.mark.parametrize("batch_size", [1, 4])
    def test_20_step_exact_parity_and_strict_overlap(
        self, mode: str, batch_size: int
    ) -> None:
        verify_q = 8 if mode == "dspark" else 1
        n_steps = 20
        b_pad = batch_size
        pb = 8
        seed0 = 987654321
        # Choose starting lengths that force multiple 1024-token page-boundary crossings!
        init_lens = [1015 + i * 3 for i in range(batch_size)]
        init_toks = [500 + i for i in range(batch_size)]

        ref_emitted, ref_histories = _run_synchronous_reference(
            mode=mode,
            init_lens=init_lens,
            init_tokens=init_toks,
            n_steps=n_steps,
            verify_q=verify_q,
            b_pad=b_pad,
            pb=pb,
            seed0=seed0,
        )

        # Now run with AsyncDecodePipelineController!
        sim = _MockTPUDeviceSimulator(mode=mode, verify_q=verify_q)
        ctrl = AsyncDecodePipelineController(
            page_size=DEFAULT_PAGE_SIZE,
            default_materialize_fn=sim.materialize_hook,
        )
        sessions = _make_sessions(init_lens, num_pages=pb)
        sess_map = {s.session_id: s for s in sessions}
        acts = [
            _SimActive(s.session_id, _SimReq(max_tokens=10_000), tpu_emitted_tokens=0)
            for s in sessions
        ]
        cur_in = list(init_toks)
        emitted_by_sid: dict[str, list[int]] = {s.session_id: [] for s in sessions}
        sig = make_batch_signature(
            mode=mode,
            session_ids=[s.session_id for s in sessions],
            temperatures=[0.8] * batch_size,
            top_ps=[1.0] * batch_size,
            shared_p=0,
            b_pad=b_pad,
            pb=pb,
            verify_q=verify_q,
        )

        def _dispatch_init() -> tuple[jax.Array, Optional[jax.Array], jax.Array]:
            if mode == "plain":
                meta = _build_host_plain_meta(
                    sessions,
                    cur_in,
                    b_pad=b_pad,
                    pb=pb,
                    temps=sig.temperatures,
                    top_ps=sig.top_ps,
                    rng_seed=seed0,
                )
            else:
                meta = _build_host_dspark_meta(
                    sessions,
                    cur_in,
                    verify_q=verify_q,
                    b_pad=b_pad,
                    pb=pb,
                    temps=sig.temperatures,
                    top_ps=sig.top_ps,
                    rng_seed=seed0,
                )
            return sim.dispatch_initial(meta)

        for step_idx in range(n_steps):
            # Disable lookahead on the last requested step so exactly `n_steps` steps run
            is_last = step_idx == (n_steps - 1)
            res = ctrl.step_pipelined(
                sig,
                sessions=sess_map,
                active_decodes=acts,
                max_context=16_384,
                prefill_due=is_last,
                input_tokens=cur_in if not ctrl.has_in_flight else None,
                dispatch_initial_fn=_dispatch_init,
                dispatch_chained_fn=sim.dispatch_chained,
            )
            assert not res.suppressed_session_ids
            assert not res.deferred_closes
            for i, (sid, toks) in enumerate(zip(res.signature.session_ids, res.emitted_tokens)):
                s = sess_map[sid]
                s.token_ids.append(res.input_tokens[i])
                if len(toks) > 1:
                    s.token_ids.extend(toks[:-1])
                s.dspark_pos = len(s.token_ids)
                emitted_by_sid[sid].extend(toks)
                acts[i].tpu_emitted_tokens += len(toks)
                cur_in[i] = toks[-1]

        assert ctrl.has_in_flight is False
        assert ctrl.state == "idle"
        assert ctrl.flush() is None

        # 1. Exact bit-for-bit token and session history parity vs synchronous execution!
        assert emitted_by_sid == ref_emitted
        for sid, ref_hist in ref_histories.items():
            assert sess_map[sid].token_ids == ref_hist

        # 2. Prove ONLY 1 cold-start host->TPU meta transfer happened and 19 chained steps!
        assert sim.init_dispatches == 1
        assert sim.chained_dispatches == n_steps - 1

        # 3. STRICT OVERLAP PROOF: for every step `k` in `1..n_steps-1`,
        #    `dispatch(k+1)` MUST occur strictly BEFORE `materialize(k)`!
        pos_of = {ev: idx for idx, ev in enumerate(sim.events)}
        for k in range(1, n_steps):
            disp_next_idx = pos_of[("dispatch_chained", k + 1)]
            mat_cur_idx = pos_of[("materialize", k)]
            assert disp_next_idx < mat_cur_idx, (
                f"Expected dispatch({k + 1}) before materialize({k}), got events={sim.events}"
            )

        st = ctrl.stats()
        assert st["steps_materialized"] == n_steps
        assert st["steps_pipelined"] == n_steps
        assert st["lookahead_dispatches"] == n_steps - 1

    @pytest.mark.parametrize("mode", ["plain", "dspark"])
    def test_eos_overshoot_suppression_b1(self, mode: str) -> None:
        """B=1: EOS fires mid-stream while step t+1 is already in flight on TPU.

        Verifies:
          - ZERO tokens from step t+1 leak after EOS,
          - `sess.token_ids` is never polluted by step t+1,
          - `close_session_fn(sid, commit_turn=False)` is called ONLY after step t+1 finishes,
          - `DeferredSessionClose.completed_full_pages` accurately reports completed full pages.
        """
        verify_q = 8 if mode == "dspark" else 1
        pb = 4
        # Start at pos 1020 so we cross 1 full 1024-token page before hitting EOS at pos 1026!
        eos_pos = 1026
        sim = _MockTPUDeviceSimulator(mode=mode, verify_q=verify_q, eos_at_pos={1: eos_pos})
        closed_calls: list[tuple[str, bool]] = []

        def _close_cb(sid: str, *, commit_turn: bool = True) -> None:
            closed_calls.append((sid, commit_turn))

        ctrl = AsyncDecodePipelineController(
            page_size=DEFAULT_PAGE_SIZE,
            close_session_fn=_close_cb,
            default_materialize_fn=sim.materialize_hook,
        )
        sessions = _make_sessions([1020], num_pages=pb)
        sess = sessions[0]
        act = _SimActive("s0", _SimReq(max_tokens=100), tpu_emitted_tokens=0)
        cur_in = [77]
        client_tokens: list[int] = []
        sig = make_batch_signature(
            mode=mode,
            session_ids=["s0"],
            temperatures=[0.7],
            top_ps=[1.0],
            shared_p=0,
            b_pad=1,
            pb=pb,
            verify_q=verify_q,
        )

        def _dispatch_init() -> tuple[jax.Array, Optional[jax.Array], jax.Array]:
            if mode == "plain":
                meta = _build_host_plain_meta(
                    [sess], cur_in, b_pad=1, pb=pb, temps=[0.7], top_ps=[1.0], rng_seed=111
                )
            else:
                meta = _build_host_dspark_meta(
                    [sess], cur_in, verify_q=verify_q, b_pad=1, pb=pb, temps=[0.7], top_ps=[1.0], rng_seed=111
                )
            return sim.dispatch_initial(meta)

        eos_seen = False
        history_at_eos: list[int] = []
        for _ in range(25):
            res = ctrl.step_pipelined(
                sig,
                sessions={"s0": sess},
                active_decodes=[act],
                max_context=8192,
                input_tokens=cur_in if not ctrl.has_in_flight else None,
                dispatch_initial_fn=_dispatch_init,
                dispatch_chained_fn=sim.dispatch_chained,
            )
            toks = res.emitted_tokens[0]
            sess.token_ids.append(res.input_tokens[0])
            if len(toks) > 1:
                sess.token_ids.extend(toks[:-1])
            for t in toks:
                client_tokens.append(t)
                act.tpu_emitted_tokens += 1
                if t == EOS_TOKEN_ID:
                    eos_seen = True
                    history_at_eos = list(sess.token_ids)
                    break
            cur_in = [toks[-1]]
            if eos_seen:
                # Step t+1 was ALREADY dispatched in flight! Mark finished-after-inflight!
                assert ctrl.has_in_flight is True
                deferred = ctrl.mark_finished_after_inflight(
                    "s0",
                    reason="eos_overshoot",
                    committed_token_count=len(sess.token_ids),
                )
                assert deferred is True
                assert ctrl.state == "draining_overshoot"
                # Must NOT have closed yet while step t+1 is in flight on TPU!
                assert closed_calls == []
                break

        assert eos_seen is True
        assert client_tokens[-1] == EOS_TOKEN_ID
        assert client_tokens.count(EOS_TOKEN_ID) == 1

        # Drain in-flight step t+1 via flush()
        drained = ctrl.flush()
        assert drained is not None
        assert drained.emitted_tokens == ((),)
        assert drained.suppressed_session_ids == ("s0",)
        assert len(drained.deferred_closes) == 1
        dc = drained.deferred_closes[0]
        assert dc == DeferredSessionClose(
            session_id="s0",
            commit_turn=False,
            reason="eos_overshoot",
            committed_token_count=len(history_at_eos),
            completed_full_pages=1,  # crossed 1024-token page 0 cleanly!
        )
        # Session closed cleanly with commit_turn=False AFTER drain!
        assert closed_calls == [("s0", False)]
        # Zero post-EOS tokens leaked to client or session history!
        assert client_tokens[-1] == EOS_TOKEN_ID
        assert sess.token_ids == history_at_eos
        assert ctrl.has_in_flight is False
        assert ctrl.stats()["eos_overshoots_suppressed"] == 1

    def test_eos_overshoot_b4_preserves_surviving_sessions_and_resumes_pipeline(self) -> None:
        """B=4 DSpark: s2 hits EOS mid-stream while step t+1 is in flight.

        Verifies:
          - Step t+1 drains: s2's tokens are suppressed and s2 closes with `commit_turn=False`,
          - Surviving sessions s0, s1, s3 keep ALL of their step t+1 tokens intact,
          - On step t+2, batch [s0, s1, s3] resumes 1-step pipelining cleanly and matches
            synchronous output with ZERO dropped or leaked tokens!
        """
        verify_q = 8
        pb = 6
        # Only slot 3 (session s2) hits EOS at pos 512!
        sim = _MockTPUDeviceSimulator(mode="dspark", verify_q=verify_q, eos_at_pos={3: 512})
        closed_calls: list[tuple[str, bool]] = []
        ctrl = AsyncDecodePipelineController(
            page_size=DEFAULT_PAGE_SIZE,
            close_session_fn=lambda sid, *, commit_turn=True: closed_calls.append((sid, commit_turn)),
            default_materialize_fn=sim.materialize_hook,
        )
        sessions = _make_sessions([500, 500, 500, 500], num_pages=pb)
        sess_map = {s.session_id: s for s in sessions}
        acts_map = {
            s.session_id: _SimActive(s.session_id, _SimReq(max_tokens=200), tpu_emitted_tokens=0)
            for s in sessions
        }
        cur_in = {s.session_id: 200 + i for i, s in enumerate(sessions)}
        client_out: dict[str, list[int]] = {s.session_id: [] for s in sessions}
        active_sids = ["s0", "s1", "s2", "s3"]
        seed_ref = [55555]

        def _make_sig(sids: list[str]) -> PipelineBatchSignature:
            b_pad = 4 if len(sids) > 2 else len(sids)
            return make_batch_signature(
                mode="dspark",
                session_ids=sids,
                temperatures=[0.8] * len(sids),
                top_ps=[1.0] * len(sids),
                shared_p=0,
                b_pad=b_pad,
                pb=pb,
                verify_q=verify_q,
            )

        s2_eos_step = -1
        for step_idx in range(12):
            sig = _make_sig(active_sids)
            in_list = [cur_in[sid] for sid in active_sids]

            def _init_fn() -> tuple[jax.Array, Optional[jax.Array], jax.Array]:
                meta = _build_host_dspark_meta(
                    [sess_map[sid] for sid in active_sids],
                    in_list,
                    verify_q=verify_q,
                    b_pad=sig.b_pad,
                    pb=pb,
                    temps=sig.temperatures,
                    top_ps=sig.top_ps,
                    rng_seed=seed_ref[0],
                )
                seed_ref[0] = advance_rng_seed_lcg_int(seed_ref[0])
                return sim.dispatch_initial(meta)

            res = ctrl.step_pipelined(
                sig,
                sessions=sess_map,
                active_decodes=[acts_map[sid] for sid in active_sids],
                max_context=8192,
                prefill_due=(step_idx == 11),
                input_tokens=in_list if not ctrl.has_in_flight else None,
                dispatch_initial_fn=_init_fn,
                dispatch_chained_fn=sim.dispatch_chained,
            )

            newly_finished: list[str] = []
            for i, (sid, toks) in enumerate(zip(res.signature.session_ids, res.emitted_tokens)):
                if sid in res.suppressed_session_ids:
                    assert toks == ()
                    continue
                s = sess_map[sid]
                s.token_ids.append(res.input_tokens[i])
                if len(toks) > 1:
                    s.token_ids.extend(toks[:-1])
                for t in toks:
                    client_out[sid].append(t)
                    acts_map[sid].tpu_emitted_tokens += 1
                    if t == EOS_TOKEN_ID:
                        newly_finished.append(sid)
                        break
                cur_in[sid] = toks[-1]

            for fsid in newly_finished:
                s2_eos_step = step_idx
                assert ctrl.mark_finished_after_inflight(
                    fsid, committed_token_count=len(sess_map[fsid].token_ids)
                ) is True
                active_sids.remove(fsid)

        assert ctrl.flush() is None
        assert s2_eos_step >= 0
        # s2 closed once with commit_turn=False, emitted EOS cleanly with zero tokens after EOS
        assert closed_calls == [("s2", False)]
        assert client_out["s2"][-1] == EOS_TOKEN_ID
        assert client_out["s2"].count(EOS_TOKEN_ID) == 1
        # Surviving sessions continued receiving tokens across all 12 steps and re-entered pipelining!
        for sid in ("s0", "s1", "s3"):
            assert len(client_out[sid]) >= 20
            assert EOS_TOKEN_ID not in client_out[sid]
        # Verify surviving batch cold-started once after drain and chained subsequent steps
        assert sim.init_dispatches == 2
        assert ctrl.stats()["eos_overshoots_suppressed"] == 1

    def test_simultaneous_multi_eos_and_async_stopped_overshoot(self) -> None:
        """B=4 Plain: s1 & s3 hit EOS simultaneously while step t+1 is in flight,
        and later s0 triggers `async_stopped` mid-flight. Zero leaked tokens; exact closes."""
        pb = 4
        # Plain mode: slot 2 (s1) and slot 4 (s3) both hit EOS at pos 102!
        sim = _MockTPUDeviceSimulator(mode="plain", eos_at_pos={2: 102, 4: 102})
        closed_calls: list[tuple[str, bool]] = []
        ctrl = AsyncDecodePipelineController(
            page_size=DEFAULT_PAGE_SIZE,
            close_session_fn=lambda sid, *, commit_turn=True: closed_calls.append((sid, commit_turn)),
            default_materialize_fn=sim.materialize_hook,
        )
        sessions = _make_sessions([100, 100, 100, 100], num_pages=pb)
        sess_map = {s.session_id: s for s in sessions}
        acts_map = {
            s.session_id: _SimActive(s.session_id, _SimReq(max_tokens=100), tpu_emitted_tokens=0)
            for s in sessions
        }
        cur_in = {s.session_id: 300 + i for i, s in enumerate(sessions)}
        client_out: dict[str, list[int]] = {s.session_id: [] for s in sessions}
        active_sids = ["s0", "s1", "s2", "s3"]
        seed = 4242

        for step in range(8):
            sig = make_batch_signature(
                mode="plain",
                session_ids=active_sids,
                temperatures=[0.0] * len(active_sids),
                top_ps=[1.0] * len(active_sids),
                shared_p=0,
                b_pad=4 if len(active_sids) > 2 else len(active_sids),
                pb=pb,
            )
            in_list = [cur_in[sid] for sid in active_sids]

            def _init() -> tuple[jax.Array, Optional[jax.Array], jax.Array]:
                return sim.dispatch_initial(
                    _build_host_plain_meta(
                        [sess_map[sid] for sid in active_sids],
                        in_list,
                        b_pad=sig.b_pad,
                        pb=pb,
                        temps=sig.temperatures,
                        top_ps=sig.top_ps,
                        rng_seed=seed,
                    )
                )

            # Simulate detokenizer setting `async_stopped` on s0 mid-flight before step 6
            if step == 6 and "s0" in active_sids:
                acts_map["s0"].async_stopped = True
                assert ctrl.mark_finished_after_inflight("s0", reason="async_stopped") is True
                active_sids.remove("s0")

            res = ctrl.step_pipelined(
                sig,
                sessions=sess_map,
                active_decodes=[acts_map[sid] for sid in active_sids],
                max_context=4096,
                prefill_due=(step == 7),
                input_tokens=in_list if not ctrl.has_in_flight else None,
                dispatch_initial_fn=_init,
                dispatch_chained_fn=sim.dispatch_chained,
            )
            seed = advance_rng_seed_lcg_int(seed)

            for i, (sid, toks) in enumerate(zip(res.signature.session_ids, res.emitted_tokens)):
                if sid in res.suppressed_session_ids:
                    assert toks == ()
                    continue
                sess_map[sid].token_ids.append(res.input_tokens[i])
                tok = toks[0]
                client_out[sid].append(tok)
                acts_map[sid].tpu_emitted_tokens += 1
                cur_in[sid] = tok
                if tok == EOS_TOKEN_ID:
                    # Idempotent double-mark check!
                    assert ctrl.mark_finished_after_inflight(sid) is True
                    assert ctrl.mark_finished_after_inflight(sid) is True
                    active_sids.remove(sid)

        assert ctrl.flush() is None
        # s1 & s3 closed on simultaneous EOS overshoot drain, then s0 on async_stopped drain
        assert closed_calls == [("s1", False), ("s3", False), ("s0", False)]
        assert client_out["s1"][-1] == EOS_TOKEN_ID and len(client_out["s1"]) == 3
        assert client_out["s3"][-1] == EOS_TOKEN_ID and len(client_out["s3"]) == 3
        # s0 stopped before step 6 materialized -> received steps 0..5 (6 tokens), step 6 suppressed!
        assert len(client_out["s0"]) == 6
        # s2 survived every single step!
        assert len(client_out["s2"]) == 8
        assert ctrl.stats()["eos_overshoots_suppressed"] == 3

    def test_auto_disable_lookahead_at_max_tokens_boundary(self) -> None:
        """Plain & DSpark: when `remaining_max_tokens <= step_max_tokens`, lookahead disables
        cleanly on the final step so ZERO overshoot steps are ever dispatched on TPU!"""
        # Plain B=1, max_tokens=5: steps 0..3 pipeline lookahead (steps 1..4),
        # at step 4 remaining==1 <= 1 -> lookahead disabled, drains step 4, total dispatches == 5!
        sim = _MockTPUDeviceSimulator(mode="plain")
        ctrl = AsyncDecodePipelineController(default_materialize_fn=sim.materialize_hook)
        sess = _make_sessions([100], num_pages=2)[0]
        act = _SimActive("s0", _SimReq(max_tokens=5), tpu_emitted_tokens=0)
        cur_in = [42]
        emitted: list[int] = []
        sig = make_batch_signature(
            mode="plain",
            session_ids=["s0"],
            temperatures=[0.0],
            top_ps=[1.0],
            shared_p=0,
            b_pad=1,
            pb=2,
        )

        while act.tpu_emitted_tokens < act.req.max_tokens:
            res = ctrl.step_pipelined(
                sig,
                sessions={"s0": sess},
                active_decodes=[act],
                max_context=2048,
                input_tokens=cur_in if not ctrl.has_in_flight else None,
                dispatch_initial_fn=lambda: sim.dispatch_initial(
                    _build_host_plain_meta([sess], cur_in, b_pad=1, pb=2, temps=[0.0], top_ps=[1.0], rng_seed=1)
                ),
                dispatch_chained_fn=sim.dispatch_chained,
            )
            tok = res.emitted_tokens[0][0]
            sess.token_ids.append(res.input_tokens[0])
            emitted.append(tok)
            act.tpu_emitted_tokens += 1
            cur_in = [tok]

        assert len(emitted) == 5
        assert sim.dispatch_seq == 5  # ZERO overshoot steps dispatched!
        assert ctrl.has_in_flight is False
        assert ctrl.stats()["lookahead_disabled_reasons"]["insufficient_max_tokens_headroom"] == 1

        # DSpark B=1, verify_q=8, max_tokens=20: never dispatches past remaining <= 8!
        sim_d = _MockTPUDeviceSimulator(mode="dspark", verify_q=8)
        ctrl_d = AsyncDecodePipelineController(default_materialize_fn=sim_d.materialize_hook)
        sess_d = _make_sessions([100], num_pages=2)[0]
        act_d = _SimActive("s0", _SimReq(max_tokens=20), tpu_emitted_tokens=0)
        cur_d = [42]
        sig_d = make_batch_signature(
            mode="dspark",
            session_ids=["s0"],
            temperatures=[0.5],
            top_ps=[1.0],
            shared_p=0,
            b_pad=1,
            pb=2,
            verify_q=8,
        )
        emitted_d: list[int] = []
        while act_d.tpu_emitted_tokens < act_d.req.max_tokens:
            res = ctrl_d.step_pipelined(
                sig_d,
                sessions={"s0": sess_d},
                active_decodes=[act_d],
                max_context=2048,
                input_tokens=cur_d if not ctrl_d.has_in_flight else None,
                dispatch_initial_fn=lambda: sim_d.dispatch_initial(
                    _build_host_dspark_meta(
                        [sess_d], cur_d, verify_q=8, b_pad=1, pb=2, temps=[0.5], top_ps=[1.0], rng_seed=9
                    )
                ),
                dispatch_chained_fn=sim_d.dispatch_chained,
            )
            toks = res.emitted_tokens[0]
            sess_d.token_ids.append(res.input_tokens[0])
            if len(toks) > 1:
                sess_d.token_ids.extend(toks[:-1])
            for t in toks:
                emitted_d.append(t)
                act_d.tpu_emitted_tokens += 1
                if act_d.tpu_emitted_tokens >= act_d.req.max_tokens:
                    break
            cur_d = [toks[-1]]

        assert len(emitted_d) == 20
        assert ctrl_d.has_in_flight is False
        assert ctrl_d.stats()["lookahead_disabled_reasons"]["insufficient_max_tokens_headroom"] >= 1

    def test_auto_disable_on_prefill_due_context_limit_and_cancel(self) -> None:
        verify_q = 8
        pb = 4
        # 1. Prefill becomes due on step 2 -> drains cleanly, runs prefill, resumes pipelining!
        sim = _MockTPUDeviceSimulator(mode="dspark", verify_q=verify_q)
        ctrl = AsyncDecodePipelineController(default_materialize_fn=sim.materialize_hook)
        sess = _make_sessions([100], num_pages=pb)[0]
        act = _SimActive("s0", _SimReq(max_tokens=500), tpu_emitted_tokens=0)
        cur_in = [11]
        sig = make_batch_signature(
            mode="dspark",
            session_ids=["s0"],
            temperatures=[0.0],
            top_ps=[1.0],
            shared_p=0,
            b_pad=1,
            pb=pb,
            verify_q=verify_q,
        )

        def _init_fn() -> tuple[jax.Array, Optional[jax.Array], jax.Array]:
            return sim.dispatch_initial(
                _build_host_dspark_meta(
                    [sess], cur_in, verify_q=verify_q, b_pad=1, pb=pb, temps=[0.0], top_ps=[1.0], rng_seed=3
                )
            )

        for step in range(5):
            prefill_due = (step == 2)
            res = ctrl.step_pipelined(
                sig,
                sessions={"s0": sess},
                active_decodes=[act],
                max_context=4096,
                prefill_due=prefill_due,
                input_tokens=cur_in if not ctrl.has_in_flight else None,
                dispatch_initial_fn=_init_fn,
                dispatch_chained_fn=sim.dispatch_chained,
            )
            toks = res.emitted_tokens[0]
            sess.token_ids.append(res.input_tokens[0])
            if len(toks) > 1:
                sess.token_ids.extend(toks[:-1])
            act.tpu_emitted_tokens += len(toks)
            cur_in = [toks[-1]]
            if prefill_due:
                # Pipeline MUST be completely drained so prefill can run safely!
                assert ctrl.has_in_flight is False
            elif step < 4:
                assert ctrl.has_in_flight is True

        assert ctrl.stats()["lookahead_disabled_reasons"]["prefill_due"] == 1
        assert ctrl.flush() is not None
        assert ctrl.has_in_flight is False

        # 2. Crossing near `max_context` disables lookahead automatically!
        max_ctx = len(sess.token_ids) + 20  # within 2*8=16 after 1 step!
        res1 = ctrl.step_pipelined(
            sig,
            sessions={"s0": sess},
            active_decodes=[act],
            max_context=max_ctx,
            input_tokens=cur_in,
            dispatch_initial_fn=_init_fn,
            dispatch_chained_fn=sim.dispatch_chained,
        )
        assert ctrl.has_in_flight is True
        toks1 = res1.emitted_tokens[0]
        sess.token_ids.append(res1.input_tokens[0])
        if len(toks1) > 1:
            sess.token_ids.extend(toks1[:-1])
        act.tpu_emitted_tokens += len(toks1)
        cur_in = [toks1[-1]]
        # Push length so `len + 16 > max_ctx` and confirm lookahead disables cleanly
        sess.token_ids.extend([0] * max(0, max_ctx - 15 - len(sess.token_ids)))
        res2 = ctrl.step_pipelined(
            sig,
            sessions={"s0": sess},
            active_decodes=[act],
            max_context=max_ctx,
            dispatch_initial_fn=_init_fn,
            dispatch_chained_fn=sim.dispatch_chained,
        )
        assert res2.emitted_tokens[0]
        assert ctrl.has_in_flight is False
        assert ctrl.stats()["lookahead_disabled_reasons"]["insufficient_context_headroom"] == 1

        # 3. Client cancel mid-flight suppresses tokens and closes with commit_turn=False
        closed: list[tuple[str, bool]] = []
        ctrl_c = AsyncDecodePipelineController(
            close_session_fn=lambda sid, *, commit_turn=True: closed.append((sid, commit_turn)),
            default_materialize_fn=sim.materialize_hook,
        )
        sess_c = _make_sessions([100], num_pages=2)[0]
        act_c = _SimActive("s0", _SimReq(max_tokens=100), tpu_emitted_tokens=0)
        sig_c = make_batch_signature(
            mode="dspark",
            session_ids=["s0"],
            temperatures=[0.0],
            top_ps=[1.0],
            shared_p=0,
            b_pad=1,
            pb=2,
            verify_q=8,
        )
        ctrl_c.step_pipelined(
            sig_c,
            sessions={"s0": sess_c},
            active_decodes=[act_c],
            max_context=2048,
            input_tokens=[5],
            dispatch_initial_fn=lambda: sim.dispatch_initial(
                _build_host_dspark_meta(
                    [sess_c], [5], verify_q=8, b_pad=1, pb=2, temps=[0.0], top_ps=[1.0], rng_seed=5
                )
            ),
            dispatch_chained_fn=sim.dispatch_chained,
        )
        assert ctrl_c.has_in_flight is True
        act_c.req.cancelled.set()
        assert ctrl_c.mark_finished_after_inflight("s0", reason="cancelled") is True
        drained_c = ctrl_c.step_pipelined(
            sig_c,
            sessions={"s0": sess_c},
            active_decodes=[act_c],
            max_context=2048,
            dispatch_initial_fn=lambda: (_ for _ in ()).throw(AssertionError("should not cold-start")),
            dispatch_chained_fn=lambda _: (_ for _ in ()).throw(AssertionError("should not chain")),
        )
        assert drained_c.emitted_tokens == ((),)
        assert drained_c.suppressed_session_ids == ("s0",)
        assert closed == [("s0", False)]
        assert ctrl_c.has_in_flight is False

    def test_low_level_guards_and_error_handling(self) -> None:
        ctrl = AsyncDecodePipelineController()
        assert ctrl.flush() is None
        assert ctrl.mark_finished_after_inflight("missing") is False

        sig = make_batch_signature(
            mode="plain",
            session_ids=["s0"],
            temperatures=[0.0],
            top_ps=[1.0],
            shared_p=0,
            b_pad=1,
            pb=2,
        )
        h1 = ctrl.submit_initial(
            sig,
            jnp.array([123], dtype=jnp.int32),
            None,
            jnp.zeros((1, 13), dtype=jnp.int32),
            input_tokens=[10],
        )
        # Double submit_initial while in flight raises
        with pytest.raises(RuntimeError, match="still in flight"):
            ctrl.submit_initial(
                sig,
                jnp.array([124], dtype=jnp.int32),
                None,
                jnp.zeros((1, 13), dtype=jnp.int32),
                input_tokens=[11],
            )
        # Lookahead with plain 2-tuple shorthand `(next_tokens, next_meta)` works cleanly
        prev, nxt = ctrl.enqueue_lookahead(
            lambda prev_meta: (jnp.array([456], dtype=jnp.int32), prev_meta)
        )
        assert prev is h1
        assert nxt.input_tokens is None
        res1 = ctrl.materialize(prev)
        assert res1.emitted_tokens == ((123,),)
        # Chained handle's input_tokens was resolved automatically!
        assert nxt.input_tokens == (123,)
        # Double materialize raises
        with pytest.raises(RuntimeError, match="already materialized"):
            ctrl.materialize(prev)
        res2 = ctrl.flush()
        assert res2 is not None
        assert res2.input_tokens == (123,)
        assert res2.emitted_tokens == ((456,),)
        assert ctrl.has_in_flight is False

    def test_on_device_hit_stop_masks_valid_batch_and_allows_commit_turn(self) -> None:
        # 1. Plain advancer clears col 3 (valid_batch) ONLY for rows with hit_stop=True
        meta_p = jnp.zeros((2, 11 + 2), dtype=jnp.int32)
        meta_p = meta_p.at[:, 1].set(jnp.array([10, 20], dtype=jnp.int32))
        meta_p = meta_p.at[:, 3].set(jnp.array([1, 1], dtype=jnp.int32))
        meta_p = meta_p.at[:, 4].set(jnp.array([11, 21], dtype=jnp.int32))
        meta_p = meta_p.at[:, 11].set(jnp.array([5, 6], dtype=jnp.int32))
        nxt_p = advance_plain_meta_on_device(
            meta_p,
            jnp.array([99, 77], dtype=jnp.int32),
            hit_stop=jnp.array([True, False], dtype=jnp.bool_),
        )
        assert int(nxt_p[0, 3]) == 0
        assert int(nxt_p[0, 1]) == 10  # masked row untouched
        assert int(nxt_p[1, 3]) == 1
        assert int(nxt_p[1, 0]) == 77
        assert int(nxt_p[1, 1]) == 21

        # 2. DSpark advancer clears col 3 (valid_batch) ONLY for rows with hit_stop=True
        c_base, hdr = dspark_meta_layout(8)
        meta_d = jnp.zeros((2, hdr + 2), dtype=jnp.int32)
        meta_d = meta_d.at[:, 1].set(jnp.array([100, 200], dtype=jnp.int32))
        meta_d = meta_d.at[:, 3].set(jnp.array([1, 1], dtype=jnp.int32))
        meta_d = meta_d.at[:, hdr].set(jnp.array([7, 8], dtype=jnp.int32))
        emitted = jnp.array(
            [[10, 11, 999, 0, 0, 0, 0, 0], [20, 21, 22, 23, 0, 0, 0, 0]], dtype=jnp.int32
        )
        n_acc = jnp.array([3, 4], dtype=jnp.int32)
        nxt_d = advance_dspark_meta_on_device(
            meta_d,
            emitted,
            n_acc,
            verify_q=8,
            hit_stop=jnp.array([True, False], dtype=jnp.bool_),
        )
        assert int(nxt_d[0, 3]) == 0
        assert int(nxt_d[0, 1]) == 100  # masked row untouched
        assert int(nxt_d[1, 3]) == 1
        assert int(nxt_d[1, 0]) == 23
        assert int(nxt_d[1, 1]) == 204

        # 3. Controller passes commit_turn=True through to close_session_fn when explicitly set
        closed: list[tuple[str, bool]] = []
        ctrl = AsyncDecodePipelineController(
            close_session_fn=lambda sid, commit_turn=False: closed.append((sid, bool(commit_turn)))
        )
        sig = make_batch_signature(
            mode="dspark",
            session_ids=["s0", "s1"],
            temperatures=[1.0, 1.0],
            top_ps=[1.0, 1.0],
            shared_p=0,
            b_pad=2,
            pb=2,
            verify_q=8,
        )
        ctrl.submit_initial(
            sig,
            emitted,
            n_acc,
            nxt_d,
            input_tokens=[1, 2],
        )
        assert ctrl.mark_finished_after_inflight("s0", reason="eos_on_device_masked", commit_turn=True) is True
        assert ctrl.mark_finished_after_inflight("s1", reason="async_stopped", commit_turn=False) is True
        drained = ctrl.flush()
        assert drained is not None
        assert drained.emitted_tokens == ((), ())
        assert closed == [("s0", True), ("s1", False)]

