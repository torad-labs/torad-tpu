"""Tests for `compact_snapshot_and_autopin`.

Run (never on torad-server directly):
    on-box env JAX_PLATFORMS=cpu mise x uv@0.13.9 -- uv run --with pytest --with jax --with ml_dtypes --with numpy \
        pytest models/inkling2_small/tests/test_compact_snapshot_and_autopin.py -q
"""

from __future__ import annotations

import math
import threading
from concurrent.futures import ThreadPoolExecutor

import ml_dtypes
import numpy as np
import pytest

from models.inkling2_small.serving.chat_format import _format_thinking_effort, render_inkling2_prompt
from models.inkling2_small.serving.compact_snapshot_and_autopin import (
    AutoPinCandidate,
    AutoSystemPrefixDetectorV3,
    CompactBoundarySnapshotV3,
    build_prefix_text,
    compress_boundary_snapshot,
    decompress_boundary_snapshot,
)
from models.inkling2_small.serving.prefix_cache import BoundarySnapshot


# Distinct ring widths so each axis is unambiguously identifiable.
C = 2          # chips
L = 3          # layers
H = 2          # kv heads
D = 8          # head dim
SWA = 64       # swa ring width
NEAR = 128     # near ring width
SWA_CTX = 8    # dspark swa ctx
GLOB_CTX = 32  # dspark glob ctx
DL = 2         # dspark layers
HIDDEN = 16    # last_f_rnn hidden size


def _np(shape, dtype, seed=0):
    rng = np.random.default_rng(seed)
    if dtype is ml_dtypes.bfloat16:
        return rng.standard_normal(shape).astype(np.float32).astype(ml_dtypes.bfloat16)
    if np.issubdtype(dtype, np.integer):
        return rng.integers(-64, 64, size=shape).astype(dtype)
    return rng.standard_normal(shape).astype(dtype)


def zero_unoccupied(t, pos, width):
    """Zero out ring slots where pos < 0 (union across non-ring axes)."""
    pos_arr = np.asarray(pos)
    mask = pos_arr >= 0
    red = tuple(range(pos_arr.ndim - 1))
    occ = np.flatnonzero(mask.any(axis=red) if red else mask)
    out = np.zeros_like(t)
    r = None
    for ax in range(t.ndim - 1, -1, -1):
        if t.shape[ax] == width:
            r = ax
            break
    idx = [slice(None)] * t.ndim
    idx[r] = occ
    out[tuple(idx)] = np.take(t, occ, axis=r)
    return out

def make_swa_state(boundary=1536, hybrid=True, chip_axis=True, seed=0, size=None):
    """boundary drives occupancy: min(boundary, width) occupied ring slots."""
    sz = size or {}
    Cc, Ll, Hh, Dd = sz.get('C', C), sz.get('L', L), sz.get('H', H), sz.get('D', D)
    Ll_near = sz.get('L_NEAR', Ll)
    SWAw, NEARw = sz.get('SWA', SWA), sz.get('NEAR', NEAR)

    def mk(width, layers, heads, sd):
        occw = min(boundary, width)
        if chip_axis:
            k = _np((Cc, layers, heads, width, Dd), np.int8, sd)
            ksc = _np((Cc, layers, heads, width), ml_dtypes.bfloat16, sd + 1)
            pos = np.full((Cc, width), -1, dtype=np.int32)
            pos[:, :occw] = np.arange(occw, dtype=np.int32)[None, :]
        else:
            k = _np((layers, heads, width, Dd), np.int8, sd)
            ksc = _np((layers, heads, width), ml_dtypes.bfloat16, sd + 1)
            pos = np.full((width,), -1, dtype=np.int32)
            pos[:occw] = np.arange(occw, dtype=np.int32)
        v = _np(k.shape, np.int8, sd + 2)
        vsc = _np(ksc.shape, ml_dtypes.bfloat16, sd + 3)
        k = zero_unoccupied(k, pos, width)
        v = zero_unoccupied(v, pos, width)
        ksc = zero_unoccupied(ksc, pos, width)
        vsc = zero_unoccupied(vsc, pos, width)
        return (k, v, ksc, vsc, pos)

    swa = list(mk(SWAw, Ll, Hh, seed))
    if hybrid:
        swa += list(mk(NEARw, Ll_near, Hh, seed + 10))
    return tuple(swa)


def make_dspark(boundary=1536, chip_axis=True, seed=0, size=None):
    sz = size or {}
    Cc, Hh, Dd = sz.get('C', C), sz.get('H', H), sz.get('D', D)
    SWA_C = sz.get('SWA_CTX', SWA_CTX)
    GLOB_C = sz.get('GLOB', GLOB_CTX)
    DLm = sz.get('DL', DL)
    pos_swa_shape = (Cc, SWA_C) if chip_axis else (SWA_C,)
    pos_glob_shape = (Cc, GLOB_C) if chip_axis else (GLOB_C,)
    k_swa_shape = (Cc, DLm, Hh, SWA_C, Dd) if chip_axis else (DLm, Hh, SWA_C, Dd)
    k_glob_shape = (Cc, DLm, Hh, GLOB_C, Dd) if chip_axis else (DLm, Hh, GLOB_C, Dd)
    occ_swa = min(boundary, SWA_C)
    occ_glob = min(boundary, GLOB_C)
    pos_swa = np.full(pos_swa_shape, -1, dtype=np.int32)
    pos_glob = np.full(pos_glob_shape, -1, dtype=np.int32)
    if chip_axis:
        pos_swa[:, :occ_swa] = np.arange(occ_swa, dtype=np.int32)[None, :]
        pos_glob[:, :occ_glob] = np.arange(occ_glob, dtype=np.int32)[None, :]
    else:
        pos_swa[:occ_swa] = np.arange(occ_swa, dtype=np.int32)
        pos_glob[:occ_glob] = np.arange(occ_glob, dtype=np.int32)
    rnn_shape = (Cc, HIDDEN) if chip_axis else (HIDDEN,)
    sw = SWA_C
    gw = GLOB_C
    k_swa = zero_unoccupied(_np(k_swa_shape, ml_dtypes.bfloat16, seed + 1), pos_swa, sw)
    v_swa = zero_unoccupied(_np(k_swa_shape, ml_dtypes.bfloat16, seed + 2), pos_swa, sw)
    k_glob = zero_unoccupied(_np(k_glob_shape, ml_dtypes.bfloat16, seed + 3), pos_glob, gw)
    v_glob = zero_unoccupied(_np(k_glob_shape, ml_dtypes.bfloat16, seed + 4), pos_glob, gw)
    return (k_swa, v_swa, pos_swa, k_glob, v_glob, pos_glob,
            _np(rnn_shape, ml_dtypes.bfloat16, seed + 5))


def make_boundary_snapshot(boundary=1536, hybrid=True, chip=True, seed=0, size=None):
    sz = size or {}
    Cc = sz.get('C', C)
    swa = make_swa_state(boundary, hybrid=hybrid, chip_axis=chip, seed=seed, size=sz)
    conv_dim = sz.get('CONV_DIM', 16)
    conv_shape = ((Cc, 48, 3, conv_dim) if chip else (48, 3, conv_dim))
    conv = tuple(_np(conv_shape, ml_dtypes.bfloat16, seed + 100 + i) for i in range(4))
    dspark = make_dspark(boundary, chip_axis=chip, seed=seed, size=sz)
    return BoundarySnapshot(swa_state=swa, conv_state=conv, dspark_state=dspark, boundary_tokens=boundary)


def arrays_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype == ml_dtypes.bfloat16:
        return np.array_equal(a.view(np.uint16), b.view(np.uint16))
    return np.array_equal(a, b)


def assert_snapshots_equal(a: BoundarySnapshot, b: BoundarySnapshot):
    assert a.boundary_tokens == b.boundary_tokens
    assert len(a.swa_state) == len(b.swa_state)
    for x, y in zip(a.swa_state, b.swa_state):
        assert arrays_equal(x, y)
    for x, y in zip(a.conv_state, b.conv_state):
        assert arrays_equal(x, y)
    (a_k_swa, a_v_swa, a_pos_swa, a_k_glob, a_v_glob, a_pos_glob, a_rnn) = a.dspark_state
    (b_k_swa, b_v_swa, b_pos_swa, b_k_glob, b_v_glob, b_pos_glob, b_rnn) = b.dspark_state
    assert arrays_equal(a_pos_swa, b_pos_swa)
    assert arrays_equal(a_pos_glob, b_pos_glob)
    assert arrays_equal(a_rnn, b_rnn)
    # KV is quantized — compare via cosine similarity
    for name, x, y in [("k_swa", a_k_swa, b_k_swa), ("v_swa", a_v_swa, b_v_swa),
                       ("k_glob", a_k_glob, b_k_glob), ("v_glob", a_v_glob, b_v_glob)]:
        xa = np.asarray(x, dtype=np.float32).ravel()
        xb = np.asarray(y, dtype=np.float32).ravel()
        cos = float(np.dot(xa, xb) / (np.linalg.norm(xa) * np.linalg.norm(xb) + 1e-12))
        assert cos > 0.9999, f"{name} cosine {cos}"


# ---------------------------------------------------------------------------
# Boundary snapshot compaction round-trip
# ---------------------------------------------------------------------------


def test_boundary_roundtrip_bit_exact_5tuple():
    snap = make_boundary_snapshot(boundary=1536, hybrid=False)
    out = decompress_boundary_snapshot(compress_boundary_snapshot(snap))
    # swa/conv must be bit-exact; dspark swa/glob quantized
    for i, (x, y) in enumerate(zip(snap.swa_state, out.swa_state)):
        assert arrays_equal(x, y)
    for x, y in zip(snap.conv_state, out.conv_state):
        assert arrays_equal(x, y)
    assert out.boundary_tokens == 1536


def test_boundary_roundtrip_10tuple():
    snap = make_boundary_snapshot(boundary=1536, hybrid=True)
    out = decompress_boundary_snapshot(compress_boundary_snapshot(snap))
    for x, y in zip(snap.swa_state, out.swa_state):
        assert arrays_equal(x, y)
    assert len(out.swa_state) == 10


def test_unsqueezed_no_chip_axis_roundtrip():
    snap = make_boundary_snapshot(boundary=100, hybrid=True, chip=False)
    out = decompress_boundary_snapshot(compress_boundary_snapshot(snap))
    for x, y in zip(snap.swa_state, out.swa_state):
        assert arrays_equal(x, y)
    assert arrays_equal(out.conv_state[0], snap.conv_state[0])


def test_boundary_empty_rings():
    snap = make_boundary_snapshot(boundary=0, hybrid=True)
    out = decompress_boundary_snapshot(compress_boundary_snapshot(snap))
    for x, y in zip(snap.swa_state, out.swa_state):
        assert arrays_equal(x, y)


def test_boundary_full_rings():
    snap = make_boundary_snapshot(boundary=10**9, hybrid=True)
    out = decompress_boundary_snapshot(compress_boundary_snapshot(snap))
    for x, y in zip(snap.swa_state, out.swa_state):
        assert arrays_equal(x, y)


def test_near_ring_partial_occupancy_scatter():
    snap = make_boundary_snapshot(boundary=80, hybrid=True)
    out = decompress_boundary_snapshot(compress_boundary_snapshot(snap))
    # SWA=64 is full (min(80, 64)=64), NEAR=128 is partially occupied (80/128)
    for i in range(10):
        assert arrays_equal(snap.swa_state[i], out.swa_state[i])
    near_pos = out.swa_state[9]
    assert np.array_equal(np.unique(near_pos[near_pos >= 0]), np.arange(80))
    assert int((near_pos == -1).sum()) == C * (NEAR - 80)


def test_dspark_kv_cosine_and_positions():
    snap = make_boundary_snapshot(boundary=1536)
    out = decompress_boundary_snapshot(compress_boundary_snapshot(snap))
    (o_k, o_v, o_pos, o_kg, o_vg, o_gp, o_rnn) = out.dspark_state
    (i_k, i_v, i_pos, i_kg, i_vg, i_gp, i_rnn) = snap.dspark_state
    for name, a, b in [("k_swa", i_k, o_k), ("v_swa", i_v, o_v), ("k_glob", i_kg, o_kg), ("v_glob", i_vg, o_vg)]:
        xa = np.asarray(a, dtype=np.float32).ravel(); xb = np.asarray(b, dtype=np.float32).ravel()
        cos = float(np.dot(xa, xb) / (np.linalg.norm(xa) * np.linalg.norm(xb) + 1e-12))
        assert cos > 0.9999, f"{name} cosine {cos}"
    assert arrays_equal(o_pos, i_pos)
    assert arrays_equal(o_gp, i_gp)
    assert arrays_equal(o_rnn, i_rnn)


def test_dspark_zero_vector_scale_safe():
    state = make_dspark(boundary=16)
    k_swa = np.zeros_like(state[0])
    state = (k_swa,) + state[1:]
    snap = BoundarySnapshot(
        swa_state=make_swa_state(boundary=16, hybrid=False),
        conv_state=None,
        dspark_state=state,
        boundary_tokens=16,
    )
    out = decompress_boundary_snapshot(compress_boundary_snapshot(snap))
    assert np.isfinite(np.asarray(out.dspark_state[0], dtype=np.float32)).all()


def test_compress_idempotent():
    snap = make_boundary_snapshot(boundary=512)
    once = compress_boundary_snapshot(snap)
    twice = compress_boundary_snapshot(once)
    assert once is twice


def test_nbytes_and_boundary_tokens_exposed():
    snap = make_boundary_snapshot(boundary=512)
    compact = compress_boundary_snapshot(snap)
    assert compact.nbytes > 0
    assert compact.boundary_tokens == 512
    assert isinstance(compact.nbytes, int)


def test_invalid_swa_len_raises():
    snap = BoundarySnapshot(swa_state=(np.zeros((1,)),) * 6, boundary_tokens=1)
    with pytest.raises(ValueError):
        compress_boundary_snapshot(snap)


def test_compress_decompress_boundary_snapshot_fns():
    snap = make_boundary_snapshot(boundary=512)
    compact = compress_boundary_snapshot(snap)
    assert isinstance(compact, CompactBoundarySnapshotV3)
    back = decompress_boundary_snapshot(compact)
    assert isinstance(back, BoundarySnapshot)
    # passthrough of an already-BoundarySnapshot
    assert decompress_boundary_snapshot(back) is back


REALISTIC = {"C": 4, "L": 40, "L_NEAR": 8, "H": 2, "D": 128, "SWA": 1024, "NEAR": 2048,
             "SWA_CTX": 1024, "GLOB": 4096, "DL": 5, "CONV_DIM": 64}


def lossless_compact_nbytes(snap):
    """Bytes a lossless occupied-slot compaction must hold, counted from the snapshot itself.

    Every ring / dspark ctx slot with any `pos >= 0` is kept verbatim (plus a 2-byte `occ_idx`
    entry); everything else is dropped; conv state and `last_f_rnn` are kept whole. Nothing is
    requantized, so occupancy is the only source of savings.
    """
    def occupied(pos):
        pos = np.asarray(pos)
        return int((pos >= 0).any(axis=tuple(range(pos.ndim - 1))).sum()), pos.shape[-1]

    total = sum(np.asarray(x).nbytes for x in snap.conv_state)
    swa = snap.swa_state
    for g in range(0, len(swa), 5):
        group = swa[g:g + 5]
        occ, width = occupied(group[4])
        total += sum(np.asarray(x).nbytes for x in group) * occ // width + 2 * occ
    k_swa, v_swa, pos_swa, k_glob, v_glob, pos_glob, rnn = snap.dspark_state
    for arrays, pos in (((k_swa, v_swa, pos_swa), pos_swa), ((k_glob, v_glob, pos_glob), pos_glob)):
        occ, width = occupied(pos)
        # k/v carry the ctx axis at ndim-2 and pos at -1, so bytes scale by occ / width.
        total += sum(np.asarray(x).nbytes for x in arrays) * occ // width + 2 * occ
    return total + np.asarray(rnn).nbytes


# `compress_boundary_snapshot` is lossless (see test_bit_exact_*; dspark KV is no longer
# requantized to int8), so the ratio is set by ring occupancy alone: boundary 512 fills 1/2 of
# the SWA ring, 1/4 of the near ring, 1/2 of the dspark SWA ctx and 1/8 of the dspark global ctx.
# At 4096 every slot is occupied: nothing can be dropped and only the occ_idx table is added.
@pytest.mark.parametrize("boundary, min_ratio", [(512, 3.10), (1536, 1.37), (4096, 0.9999)])
def test_compression_ratio_follows_lossless_occupancy(boundary, min_ratio):
    snap = make_boundary_snapshot(boundary=boundary, hybrid=True, size=REALISTIC)
    compact = compress_boundary_snapshot(snap)
    assert compact.nbytes == lossless_compact_nbytes(snap)
    assert snap.nbytes / compact.nbytes >= min_ratio


def test_full_occupancy_overhead_is_only_the_occ_idx_table():
    snap = make_boundary_snapshot(boundary=4096, hybrid=True, size=REALISTIC)
    compact = compress_boundary_snapshot(snap)
    slots = 1024 + 2048 + 1024 + 4096  # swa ring, near ring, dspark swa ctx, dspark global ctx
    assert compact.nbytes - snap.nbytes == 2 * slots


def test_bit_exact_swa_and_conv_after_roundtrip():
    snap = make_boundary_snapshot(boundary=512, hybrid=True, seed=7)
    compact = compress_boundary_snapshot(snap)
    back = decompress_boundary_snapshot(compact)
    for a, b in zip(snap.swa_state, back.swa_state):
        assert arrays_equal(a, b)
    for a, b in zip(snap.conv_state, back.conv_state):
        assert arrays_equal(a, b)


# ---------------------------------------------------------------------------
# AutoSystemPrefixDetectorV3
# ---------------------------------------------------------------------------


class FakeTokenizer:
    """Character-level tokenizer good enough for prefix checks."""

    def encode(self, text):
        return [ord(c) for c in text]


def _mk_messages(system="You are a helpful assistant.", user="hi"):
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _mk_tools():
    return [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]


def test_prefix_exact_match_of_full_render():
    msgs = _mk_messages(system="S" * 200, user="hello")
    tools = _mk_tools()
    prefix = build_prefix_text(msgs, tools, reasoning_effort=0.9)
    full = render_inkling2_prompt(msgs, tools=tools, reasoning_effort=0.9)
    assert full.startswith(prefix)
    # prefix = tools + system + effort-marker, exactly
    assert prefix.endswith(_format_thinking_effort(0.9))


def test_detector_counts_occurrences_and_emits_once():
    det = AutoSystemPrefixDetectorV3(FakeTokenizer(), min_prefix_tokens=8, min_occurrences=3, max_auto_pins=8)
    msgs = _mk_messages(system="S" * 64 + "\n" + "x" * 64, user="hello")
    full = render_inkling2_prompt(msgs, tools=_mk_tools(), reasoning_effort=None)
    full_ids = FakeTokenizer().encode(full)
    cand = None
    for _ in range(3):
        cand = det.observe(msgs, tools=_mk_tools(), prompt_tokens=full_ids, reasoning_effort=None)
    assert cand is not None
    assert isinstance(cand, AutoPinCandidate)
    assert cand.occurrences == 3
    assert len(cand.token_ids) == len(FakeTokenizer().encode(build_prefix_text(msgs, _mk_tools(), None)))
    # not re-emitted until unmark
    assert det.observe(msgs, tools=_mk_tools(), prompt_tokens=full_ids, reasoning_effort=None) is None


def test_detector_token_ids_prefix_of_prompt():
    tok = FakeTokenizer()
    det = AutoSystemPrefixDetectorV3(tok, min_prefix_tokens=1, min_occurrences=1, max_auto_pins=4)
    msgs = _mk_messages(system="pre", user="hello")
    full_ids = tok.encode(render_inkling2_prompt(msgs, tools=_mk_tools(), reasoning_effort=None))
    cand = det.observe(msgs, tools=_mk_tools(), prompt_tokens=full_ids)
    assert cand is not None
    assert tuple(full_ids[: len(cand.token_ids)]) == tuple(cand.token_ids)


def test_detector_min_prefix_tokens():
    det = AutoSystemPrefixDetectorV3(FakeTokenizer(), min_prefix_tokens=10_000, min_occurrences=1)
    msgs = _mk_messages(system="short")
    assert det.observe(msgs, tools=_mk_tools()) is None


def test_detector_min_occurrences_threshold():
    det = AutoSystemPrefixDetectorV3(FakeTokenizer(), min_prefix_tokens=1, min_occurrences=3)
    msgs = _mk_messages(system="x" * 40)
    assert det.observe(msgs, tools=_mk_tools()) is None
    assert det.observe(msgs, tools=_mk_tools()) is None
    third = det.observe(msgs, tools=_mk_tools())
    assert third is not None and third.occurrences == 3


def test_detector_max_auto_pins():
    det = AutoSystemPrefixDetectorV3(FakeTokenizer(), min_prefix_tokens=1, min_occurrences=1, max_auto_pins=2)
    msgs = [_mk_messages(system=f"system-variant-{i}") for i in range(3)]
    out = [det.observe(m, tools=_mk_tools()) for m in msgs]
    assert out[0] is not None and out[1] is not None
    assert out[2] is None  # cap reached


def test_detector_unmark_allows_repin():
    det = AutoSystemPrefixDetectorV3(FakeTokenizer(), min_prefix_tokens=1, min_occurrences=2, max_auto_pins=1)
    msgs = _mk_messages(system="shared" + "x" * 100)
    det.observe(msgs, tools=_mk_tools())
    cand = det.observe(msgs, tools=_mk_tools())
    assert cand is not None
    assert det.observe(msgs, tools=_mk_tools()) is None
    det.unmark_pinned(cand.prefix_hash)
    again = det.observe(msgs, tools=_mk_tools())
    assert again is not None


def test_detector_distinct_leads_distinct_hashes():
    det = AutoSystemPrefixDetectorV3(FakeTokenizer(), min_prefix_tokens=1, min_occurrences=1)
    a = det.observe(_mk_messages(system="alpha"), tools=_mk_tools())
    b = det.observe(_mk_messages(system="beta"), tools=_mk_tools())
    assert a.prefix_hash != b.prefix_hash


def test_detector_concurrency():
    det = AutoSystemPrefixDetectorV3(FakeTokenizer(), min_prefix_tokens=1, min_occurrences=10, max_auto_pins=4)
    msgs = _mk_messages(system="shared" + "x" * 50)

    def work():
        return det.observe(msgs, tools=_mk_tools())

    with ThreadPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(lambda _: work(), range(30)))
    pinned = [r for r in results if r is not None]
    assert len(pinned) == 1
    assert pinned[0].occurrences == 10


def test_detector_no_tokenizer_uses_prompt_token_len():
    det = AutoSystemPrefixDetectorV3(min_prefix_tokens=10, min_occurrences=1)
    msgs = _mk_messages(system="y" * 40)
    cand = det.observe(msgs, tools=_mk_tools(), prefix_token_len=12)
    assert cand is not None and len(cand.token_ids) == 12
    det.unmark_pinned(cand.prefix_hash)
    # and with int prompt_tokens (int means "caller computed prefix length")
    cand2 = det.observe(msgs, tools=_mk_tools(), prompt_tokens=12, reasoning_effort=None)
    assert cand2 is not None


def test_detector_user_message_stops_prefix():
    det = AutoSystemPrefixDetectorV3(FakeTokenizer(), min_prefix_tokens=1, min_occurrences=1)
    msgs = [
        {"role": "user", "content": "first user message"},
        {"role": "system", "content": "later system — not part of prefix"},
    ]
    cand = det.observe(msgs, tools=None)
    assert cand is not None
    # prefix has no system messages; only effort marker
    assert b"not part of prefix" not in bytes(cand.token_ids)


def test_detector_reasoning_effort_changes_prefix():
    msgs = _mk_messages(system="sys")
    a = build_prefix_text(msgs, _mk_tools(), reasoning_effort=0.1)
    b = build_prefix_text(msgs, _mk_tools(), reasoning_effort=0.9)
    assert a != b


def test_detector_prompt_prefix_property_with_real_ids():
    tok = FakeTokenizer()
    det = AutoSystemPrefixDetectorV3(tok, min_prefix_tokens=1, min_occurrences=1)
    msgs = _mk_messages(system="sys\n" * 20, user="hello world")
    full_ids = tok.encode(render_inkling2_prompt(msgs, tools=_mk_tools(), reasoning_effort=0.9))
    cand = det.observe(msgs, tools=_mk_tools(), prompt_tokens=full_ids, reasoning_effort=0.9)
    assert tuple(full_ids[: len(cand.token_ids)]) == tuple(cand.token_ids)


def test_detector_huggingface_encoding_object_with_ids_attr():
    class HFEncoding:
        def __init__(self, ids):
            self.ids = ids

    class HFTokenizerStub:
        def encode(self, text, add_special_tokens=True):
            assert add_special_tokens is False
            return HFEncoding([ord(c) for c in text])

    tok = HFTokenizerStub()
    det = AutoSystemPrefixDetectorV3(tok, min_prefix_tokens=4, min_occurrences=2)
    msgs = _mk_messages(system="system instructions here", user="hi")
    full_ids = tok.encode(render_inkling2_prompt(msgs, tools=_mk_tools()), add_special_tokens=False).ids
    assert det.observe(msgs, tools=_mk_tools(), prompt_tokens=full_ids) is None
    cand = det.observe(msgs, tools=_mk_tools(), prompt_tokens=full_ids)
    assert cand is not None
    assert tuple(full_ids[: len(cand.token_ids)]) == cand.token_ids

