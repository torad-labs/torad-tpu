"""Unit tests for `batched_prefill_driver.py`."""

from __future__ import annotations

import numpy as np

from models.inkling2_small.serving.batched_prefill_driver import (
    COALESCED_BATCH_SIZE,
    build_multi_session_padded_prefill_batch,
    plan_session_prefill_slice,
    select_coalesced_prefill_group,
)


def test_select_coalesced_prefill_group_prioritizes_short_tool_returns():
    # Session A has a 4096-token cold prompt; Sessions B, C, D have 120..340-token tool-return suffixes!
    s_cold = plan_session_prefill_slice("cold", slot_id=1, pos=0, total=4096)
    s_t1 = plan_session_prefill_slice("t1", slot_id=2, pos=2048, total=2048 + 120)
    s_t2 = plan_session_prefill_slice("t2", slot_id=3, pos=3100, total=3100 + 240)
    s_t3 = plan_session_prefill_slice("t3", slot_id=4, pos=1500, total=1500 + 340)

    short, rest = select_coalesced_prefill_group([s_cold, s_t1, s_t2, s_t3])
    assert [s.session_id for s in short] == ["t1", "t2", "t3"]
    assert [s.session_id for s in rest] == ["cold"]
    assert all(s.completes_prompt for s in short)


def test_build_multi_session_padded_prefill_batch_invariants():
    s1 = plan_session_prefill_slice("s1", slot_id=2, pos=1024, total=1024 + 95)
    s2 = plan_session_prefill_slice("s2", slot_id=5, pos=2100, total=2100 + 180)

    toks = {
        "s1": list(range(10_000, 10_000 + 1024 + 95)),
        "s2": list(range(20_000, 20_000 + 2100 + 180)),
    }
    pts = {
        "s1": [7, 8],
        "s2": [11, 12, 13],
    }

    batch = build_multi_session_padded_prefill_batch(
        [s1, s2],
        toks,
        pts,
        page_bucket=4,
        b_pad=COALESCED_BATCH_SIZE,
    )
    assert batch.b_pad == 4
    assert batch.padded_chunk == 256
    assert batch.valid_batch.tolist() == [True, True, False, False]
    assert batch.slot_ids.tolist() == [2, 5, 0, 0]
    assert batch.n_valid_arr.tolist() == [95, 180, 1, 1]
    assert batch.seq_lens.tolist() == [1024 + 95, 2100 + 180, 1, 1]

    # Exact token slices and zeroed tails
    assert batch.tok_ids[0, :95].tolist() == toks["s1"][1024 : 1024 + 95]
    assert np.all(batch.tok_ids[0, 95:] == 0)
    assert np.all(batch.valid_tok_mask[0, :95]) and not np.any(batch.valid_tok_mask[0, 95:])
    assert not np.any(batch.valid_tok_mask[2:])

    # Monotonic 8-token group invariant for `_compute_rel_bias_fast` on ALL 4 rows (active & padded!)
    for row in range(4):
        diffs = np.diff(batch.q_positions[row])
        assert np.all(diffs == 1)

    # Physical page writes cross page boundary `2048` cleanly on `s2` (`2100..2280` -> page index 2 -> phys 13)
    assert np.all(batch.write_phys[0, :95] == 8)
    assert np.all(batch.write_phys[1, :180] == 13)
    assert batch.write_offs[1, 0] == 2100 % 1024
