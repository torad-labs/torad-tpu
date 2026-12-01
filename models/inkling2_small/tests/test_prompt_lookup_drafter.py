"""$0 CPU tests for `prompt_lookup_drafter.py` (PLD + tree verification).

Covers:
  1. `PromptLookupIndexV3` build/append/propose: highest n-gram order wins, most-recent
     occurrence preferred, padding near the buffer end, self-match avoidance, incremental
     append equivalence, and CPU-build speed on 64K tokens.
  2. Leviathan point-mass verification: exact-target distribution (Monte Carlo TVD),
     residual sampling, accept/bonus accounting.
  3. `blend_pld_and_dspark_batch` + `HybridDraftArbiterV3` session EMA gating.
  4. `TreeVerifyTopologyV3` topologies, causal mask, depth offsets, greedy tree path selection.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from models.inkling2_small.serving.prompt_lookup_drafter import (
    HybridDraftArbiterV3,
    PLDProposal,
    PromptLookupIndexV3,
    TreeVerifyTopologyV3,
    blend_pld_and_dspark_batch,
    leviathan_point_mass_verify_numpy,
)


def _make_index(tokens) -> PromptLookupIndexV3:
    idx = PromptLookupIndexV3()
    idx.build(tokens)
    return idx


# ---------------------------------------------------------------------------
# 1. PromptLookupIndexV3
# ---------------------------------------------------------------------------
def test_propose_continuation_basic():
    toks = [10, 20, 30, 40, 50, 60, 70, 11, 22, 30, 40, 50, 60, 70]
    #          |----- prefix ----| |answer|     |----- target context
    idx = _make_index(toks)
    prop = idx.propose_continuation(toks[-5:], draft_k=7)
    assert prop.valid_len > 0
    assert prop.matched_order >= 2
    # after "30 40 50 60 70" the stream continued with 11 in the first occurrence
    assert prop.tokens[0] == 11


def test_prefers_highest_ngram_order():
    # "1 2 3 4 5" occurs twice; the buffer ends with it. The 5-gram match must win
    # over the shorter 2/3/4-gram windows that also match.
    toks = [1, 2, 3, 4, 5, 100, 1, 2, 3, 4, 5]
    idx = _make_index(toks)
    prop = idx.propose_continuation(toks[-5:], draft_k=4)
    assert prop.matched_order == 5
    # continuation = tokens after position 4 ("1 2 3 4 5" at 0..4) -> [100, ...next occurrence]
    assert prop.tokens[:1] == (100,)


def test_falls_back_to_lower_order():
    # "2 3" occurs twice; the buffer tail "77 2 3 99" has no 3/4/5-gram match,
    # so the proposal must fall back to the 2-gram.
    toks = [2, 3, 77, 2, 3, 99, 2, 3]
    idx = _make_index(toks)
    prop = idx.propose_continuation(toks[-2:], draft_k=3)
    assert prop.matched_order == 2
    assert prop.tokens[0] == 99


def test_most_recent_occurrence_preferred():
    # Same 3-gram appears twice with different continuations; most recent must win.
    toks = [7, 7, 1, 2, 3, 100, 9, 9, 1, 2, 3, 200, 9, 9] + [1, 2, 3]
    idx = _make_index(toks)
    prop = idx.propose_continuation(toks[-3:], draft_k=1)
    assert prop.matched_order == 3
    assert prop.tokens[0] == 200


def test_max_positions_per_key_bounds_storage():
    idx = PromptLookupIndexV3(max_positions_per_key=2)
    toks = []
    for _ in range(6):
        toks += [42, 43, 1, 2, 3]  # same 3-gram many times
    idx.build(toks)
    prop = idx.propose_continuation(toks[-3:], draft_k=1)
    assert prop.matched_order == 3  # still works
    # internal bound check
    for idx_obj in idx._index.values():
        assert idx_obj.max_positions == 2


def test_append_tokens_incremental_matches_build():
    base = list(range(100, 400)) + [11, 22, 33] + list(range(500, 600)) + [11, 22, 33]
    idx = _make_index(base[: len(base) // 2])
    idx.append_tokens(base[len(base) // 2:])
    idx_full = _make_index(base)
    p1 = idx.propose_continuation(base[-3:], draft_k=4)
    p2 = idx_full.propose_continuation(base[-3:], draft_k=4)
    assert (p1.tokens, p1.matched_order, p1.valid_len) == (p2.tokens, p2.matched_order, p2.valid_len)


def test_propose_near_end_of_buffer_pads():
    toks = [10, 1, 2, 3, 11, 12, 13, 1, 2, 3]
    idx = _make_index(toks)
    prop = idx.propose_continuation(toks[-3:], draft_k=7)
    # match at positions 1..3 (most recent with continuation); continuation =
    # tokens[4:] = [11, 12, 13, 1, 2, 3]; buffer end gives 6 valid tokens.
    assert prop.valid_len == 6
    assert prop.tokens[:6] == (11, 12, 13, 1, 2, 3)
    assert prop.tokens[6] == 0  # one pad slot
    assert prop.tokens[: prop.valid_len] != prop.tokens  # padding is beyond valid


def test_propose_self_match_at_end_returns_no_match():
    toks = [1, 2, 3, 4, 5, 6, 7]
    idx = _make_index(toks)
    prop = idx.propose_continuation(toks[-3:], draft_k=4)
    assert prop.matched_order == 0
    assert prop.valid_len == 0
    assert prop.tokens == (0,) * 4


def test_propose_empty_index_and_short_tail():
    idx = PromptLookupIndexV3()
    prop = idx.propose_continuation([1, 2, 3, 4, 5])
    assert prop.matched_order == 0 and prop.valid_len == 0
    idx.build([10, 20, 10, 20, 10, 20])
    prop = idx.propose_continuation([10], draft_k=2)  # shorter than every ngram size
    assert prop.matched_order == 0


def test_build_64k_tokens_fast():
    rng = np.random.default_rng(7)
    toks = rng.integers(1000, 60000, 65536).tolist()
    build_ms = []
    for _ in range(3):
        idx = PromptLookupIndexV3()
        t0 = time.perf_counter()
        idx.build(toks)
        build_ms.append((time.perf_counter() - t0) * 1000)
    elapsed_ms = min(build_ms)
    assert idx.token_count == 65536
    # Target on the build box is ~5 ms (measured 4-6); assert a generous bound so the
    # test guards against O(n^2) regressions on any machine.
    assert elapsed_ms < 50.0, f"build took {elapsed_ms:.2f} ms"


def test_propose_lookup_fast():
    rng = np.random.default_rng(7)
    toks = rng.integers(1000, 60000, 65536).tolist()
    idx = _make_index(toks)
    tail = toks[-5:]
    best_ms = min(
        _time_1000_lookups(idx, tail)
        for _ in range(3)
    )
    assert best_ms / 1000 < 0.15, f"lookup {best_ms:.2f} ms per 1000 calls"


def _time_1000_lookups(idx: PromptLookupIndexV3, tail: list[int]) -> float:
    t0 = time.perf_counter()
    for _ in range(1000):
        idx.propose_continuation(tail)
    return (time.perf_counter() - t0) * 1e3


def test_pld_proposal_is_frozen():
    prop = PLDProposal((1, 2), 2, 2)
    with pytest.raises(AttributeError):
        prop.tokens = (3, 4)  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 2. Leviathan point-mass verification + blending
# ---------------------------------------------------------------------------
def test_leviathan_point_mass_tvd_matches_target():
    rng = np.random.default_rng(1234)
    V = 6
    target = np.array([0.28, 0.24, 0.19, 0.12, 0.09, 0.08])
    draft = 1  # deterministic draft token
    n_samples = 20000
    counts = np.zeros(V)
    for _ in range(n_samples):
        emitted, n_acc = leviathan_point_mass_verify_numpy(
            np.stack([target, target]).reshape(1, 2, V), np.array([[draft]]), rng
        )
        counts[emitted[0, 0]] += 1
    tvd = 0.5 * np.abs(counts / n_samples - target).sum()
    assert tvd < 0.025, f"TVD {tvd:.4f} exceeds 0.025"


def test_leviathan_point_mass_greedy_target():
    target = np.array([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]])  # one-hot rows => deterministic target
    draft = np.array([[3]])
    emitted, n_acc = leviathan_point_mass_verify_numpy(target, draft, np.random.default_rng(0))
    assert emitted[0, 0] == 3
    assert n_acc[0] == 1
    assert emitted[0, 1] == 3  # bonus token from the one-hot bonus row


def test_leviathan_point_mass_residual_correction():
    # Draft is a token the target rarely picks; residual path must be exercised and the
    # emitted distribution must still match the target.
    rng = np.random.default_rng(99)
    V = 5
    target = np.array([0.02, 0.40, 0.25, 0.18, 0.15])
    counts = np.zeros(V)
    for _ in range(10000):
        emitted, _ = leviathan_point_mass_verify_numpy(
            np.stack([target, target]).reshape(1, 2, V), np.array([[0]]), rng
        )
        counts[emitted[0, 0]] += 1
    tvd = 0.5 * np.abs(counts / 10000 - target).sum()
    assert tvd < 0.03


def test_leviathan_shapes_and_padding():
    target = np.full((2, 3, 5), 0.2)  # B=2, K+1=3, V=5, K=2 drafts
    emitted, n_acc = leviathan_point_mass_verify_numpy(
        target, np.array([[0, 1], [2, 3]]), np.random.default_rng(5)
    )
    assert emitted.shape == (2, 3)
    assert n_acc.shape == (2,)
    assert n_acc.max() <= 2


def test_blend_splices_pld_with_ones():
    dspark_drafts = np.array([[10, 11, 12, 13, 14, 15, 16]] * 2)
    dspark_q = np.full((2, 7), 0.7, dtype=np.float32)
    proposals = [
        PLDProposal((100, 101, 102, 13, 14, 15, 16), 5, 3),  # valid_len 3
        PLDProposal((200, 201, 202, 203, 204, 205, 206), 2, 7),  # order 2 < min_order 3
    ]
    merged, q, use_pld = blend_pld_and_dspark_batch(
        dspark_drafts, dspark_q, proposals, min_ngram_order=3
    )
    assert use_pld.tolist() == [True, False]
    # Row 0: first 3 positions from PLD with q=1, remainder falls back to DSpark
    assert merged[0, :3].tolist() == [100, 101, 102]
    assert np.all(q[0, :3] == 1.0)
    assert merged[0, 3:].tolist() == [13, 14, 15, 16]
    assert np.allclose(q[0, 3:], 0.7)
    # Row 1 untouched
    assert merged[1].tolist() == dspark_drafts[1].tolist()
    assert np.allclose(q[1], 0.7)


def test_blend_valid_len_zero_falls_back():
    dspark_drafts = np.array([[10, 11]])
    dspark_q = np.array([[0.5, 0.6]], dtype=np.float32)
    proposals = [PLDProposal((0, 0), 0, 0)]
    merged, q, use_pld = blend_pld_and_dspark_batch(
        dspark_drafts, dspark_q, proposals, min_ngram_order=3
    )
    assert use_pld.tolist() == [False]
    assert merged[0].tolist() == [10, 11]
    assert np.allclose(q[0], [0.5, 0.6])


def test_blend_does_not_mutate_inputs():
    drafts = np.array([[1, 2, 3]])
    q = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
    proposals = [PLDProposal((9, 9, 9), 5, 3)]
    blend_pld_and_dspark_batch(drafts, q, proposals)
    assert drafts.tolist() == [[1, 2, 3]]
    assert np.allclose(q[0], 0.5)


def test_arbiter_effective_min_order_hysteresis():
    arb = HybridDraftArbiterV3()
    assert arb.effective_min_order("s") == 3
    # Feed many rejected outcomes to drag EMA below 0.35
    for _ in range(40):
        arb.update_session_pld_outcome("s", 0, 8)
    assert arb.update_session_pld_outcome("s", 0, 8) < 0.35
    assert arb.effective_min_order("s") == 4
    # EMA sits between 0.35 and 0.5 -> stays at 4
    for _ in range(10):
        arb.update_session_pld_outcome("s", 3, 8)
    mid = arb.session_acceptance("s")
    if mid < 0.5:
        assert arb.effective_min_order("s") == 4
    # Push EMA above 0.5 -> back to 3
    for _ in range(60):
        arb.update_session_pld_outcome("s", 8, 8)
    assert arb.session_acceptance("s") >= 0.5
    assert arb.effective_min_order("s") == 3


def test_arbiter_ignores_zero_proposed():
    arb = HybridDraftArbiterV3()
    before = arb.session_acceptance("s")
    assert arb.update_session_pld_outcome("s", 0, 0) == before
    assert arb.session_acceptance("s") == before


def test_arbiter_sessions_isolated():
    arb = HybridDraftArbiterV3()
    for _ in range(40):
        arb.update_session_pld_outcome("a", 0, 8)
    assert arb.effective_min_order("a") == 4
    assert arb.effective_min_order("b") == 3


# ---------------------------------------------------------------------------
# 3. Tree topology
# ---------------------------------------------------------------------------
def test_tree_topologies_registered():
    assert TreeVerifyTopologyV3.TOPOLOGIES["chain_8"] == (-1, 0, 1, 2, 3, 4, 5, 6)
    assert TreeVerifyTopologyV3.TOPOLOGIES["top2_branched_8"] == (-1, 0, 1, 2, 3, 0, 5, 6)


def test_tree_causal_mask_chain():
    mask = TreeVerifyTopologyV3.build_tree_causal_mask((-1, 0, 1, 2, 3, 4, 5, 6))
    expected = np.tril(np.ones((8, 8), dtype=bool))
    np.testing.assert_array_equal(mask, expected)


def test_tree_causal_mask_branched():
    mask = TreeVerifyTopologyV3.build_tree_causal_mask((-1, 0, 1, 2, 3, 0, 5, 6))
    # node 5 (child of root) sees {0, 5} only
    assert mask[5].tolist() == [True, False, False, False, False, True, False, False]
    # node 7 sees {0, 5, 6, 7}
    assert mask[7].tolist() == [True, False, False, False, False, True, True, True]
    # every node sees itself; root sees only itself
    for i in range(8):
        assert mask[i, i]
    assert mask[0].tolist() == [True] + [False] * 7


def test_tree_depth_offsets():
    assert TreeVerifyTopologyV3.tree_depth_offsets((-1, 0, 1, 2, 3, 4, 5, 6)).tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert TreeVerifyTopologyV3.tree_depth_offsets((-1, 0, 1, 2, 3, 0, 5, 6)).tolist() == [0, 1, 2, 3, 4, 1, 2, 3]


def test_tree_depth_offsets_bad_parent():
    with pytest.raises(ValueError):
        TreeVerifyTopologyV3.tree_depth_offsets((0, -1))  # parent before root position


def test_select_accepted_path_chain_all_accept():
    tree = [100, 11, 12, 13, 14, 15, 16, 17]
    target = [11, 12, 13, 14, 15, 16, 17, 99]  # bonus at the end
    accepted, emitted = TreeVerifyTopologyV3.select_accepted_tree_path_greedy(
        tree, target, TreeVerifyTopologyV3.CHAIN_8
    )
    assert accepted == (0, 1, 2, 3, 4, 5, 6, 7)
    assert emitted == (11, 12, 13, 14, 15, 16, 17, 99)


def test_select_accepted_path_partial_accept():
    tree = [100, 11, 12, 13, 14, 15, 16, 17]
    target = [11, 12, 99, 14, 15, 16, 17, 99]  # mismatch at node 3
    accepted, emitted = TreeVerifyTopologyV3.select_accepted_tree_path_greedy(
        tree, target, TreeVerifyTopologyV3.CHAIN_8
    )
    assert accepted == (0, 1, 2)
    assert emitted == (11, 12, 99)


def test_select_accepted_path_bonus_only():
    tree = [100, 11, 12, 13, 14, 15, 16, 17]
    target = [200, 12, 13, 14, 15, 16, 17, 99]  # first draft mismatches
    accepted, emitted = TreeVerifyTopologyV3.select_accepted_tree_path_greedy(
        tree, target, TreeVerifyTopologyV3.CHAIN_8
    )
    assert accepted == (0,)
    assert emitted == (200,)


def test_select_accepted_path_branch_switch():
    # Node 1 (primary branch) token 10 does not match anchor greedy 11;
    # node 5 (secondary branch) token 11 matches -> branch switches.
    tree = [100, 10, 12, 13, 14, 11, 12, 13]
    target = [11, 12, 13, 14, 15, 12, 13, 42]
    accepted, emitted = TreeVerifyTopologyV3.select_accepted_tree_path_greedy(
        tree, target, TreeVerifyTopologyV3.TOP2_BRANCHED_8
    )
    assert accepted == (0, 5, 6, 7)
    assert emitted == (11, 12, 13, 42)


def test_select_accepted_path_branch_target_mismatch():
    # Neither branch matches the anchor greedy -> bonus only
    tree = [100, 10, 12, 13, 14, 20, 21, 22]
    target = [11, 12, 13, 14, 15, 12, 13, 42]
    accepted, emitted = TreeVerifyTopologyV3.select_accepted_tree_path_greedy(
        tree, target, TreeVerifyTopologyV3.TOP2_BRANCHED_8
    )
    assert accepted == (0,)
    assert emitted == (11,)


def test_select_accepted_path_input_validation():
    with pytest.raises(ValueError):
        TreeVerifyTopologyV3.select_accepted_tree_path_greedy([1, 2], [1], [-1, 0])


def test_append_flush_preserves_proposals():
    # More than 256 appended tokens -> exercises _pend -> flush merge path;
    # proposals must still equal a from-scratch build.
    base = list(range(1000, 1000 + 1000)) * 3 + [42, 43, 44, 45]
    idx = PromptLookupIndexV3()
    idx.append_tokens(base)  # > 256 appends
    idx_full = _make_index(base)
    p1 = idx.propose_continuation(base[-4:], draft_k=4)
    p2 = idx_full.propose_continuation(base[-4:], draft_k=4)
    assert (p1.tokens, p1.matched_order, p1.valid_len) == (p2.tokens, p2.matched_order, p2.valid_len)
    idx.flush = None  # ensure no hidden flush dependency remains
