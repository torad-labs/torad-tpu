"""Exercise KV page ownership and relocation without loading a TPU runtime."""

import random
import shutil
from itertools import groupby
from pathlib import Path

import pytest

from models.inkling2_small.serving import kv_fragmentation_defrag as defrag


@pytest.mark.parametrize(
    ("pages", "expected"),
    [((), 1.0), ((9,), 1.0), ((1, 2, 9, 10, 11), 0.75), ((3, 2, 1), 0.0)],
)
def test_contiguity_counts_only_forward_physical_neighbors(pages, expected):
    assert defrag.measure_page_table_contiguity(pages) == expected


def test_best_fit_preserves_larger_extent_and_keeps_page_zero_reserved():
    allocator = defrag.ContiguousRunKVAllocatorV3(16)
    assert allocator.allocate(16) == list(range(1, 17))
    assert allocator.fragmentation_metrics()["external_fragmentation_ratio"] == 0.0
    allocator.free([1, 2, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15])

    assert allocator.allocate(4) == [12, 13, 14, 15]
    assert allocator.allocate(6) == [5, 6, 7, 8, 9, 10]
    assert allocator.allocate(0) == []
    assert allocator.allocate(3) == [1, 2, 3]


def test_fragmented_allocation_uses_the_fewest_runs():
    allocator = defrag.ContiguousRunKVAllocatorV3(16)
    allocator.allocate(16)
    allocator.free([1, 2, 4, 5, 6, 8, 9, 10, 11, 12])
    pages = allocator.allocate(7)
    assert pages == [8, 9, 10, 11, 12, 4, 5]
    assert defrag.measure_page_table_contiguity(pages) == 5 / 6
    assert set(allocator.allocate(3)) == {1, 2, 6}


def test_free_coalesces_both_neighbors_and_reports_fragmentation():
    allocator = defrag.ContiguousRunKVAllocatorV3(12)
    allocator.allocate(12)
    allocator.free([7, 8, 9, 1, 2])
    assert allocator.fragmentation_metrics() == {
        "total_pages": 12, "free_pages": 5, "used_pages": 7,
        "num_free_runs": 2, "largest_free_run": 3,
        "external_fragmentation_ratio": 1.0 - 3 / 5,
    }
    allocator.free([6, 4, 5, 3])
    assert allocator.fragmentation_metrics()["num_free_runs"] == 1
    assert allocator.allocate(9) == list(range(1, 10))


@pytest.mark.parametrize("invalid", [[4, 0], [4, 9], [4, 4], [4, 2], [4, -1]])
def test_invalid_free_and_out_of_memory_do_not_change_ownership(invalid):
    allocator = defrag.ContiguousRunKVAllocatorV3(8)
    allocator.allocate(8)
    allocator.free([2, 7])
    before = allocator.fragmentation_metrics()

    with pytest.raises(ValueError):
        allocator.free(invalid)
    with pytest.raises(MemoryError):
        allocator.allocate(3)
    assert allocator.fragmentation_metrics() == before
    assert set(allocator.allocate(2)) == {2, 7}


def test_allocator_matches_free_page_model_through_churn():
    rng = random.Random(736)
    total = 48
    free = set(range(1, total + 1))
    used = set()
    allocator = defrag.ContiguousRunKVAllocatorV3(total)

    for _ in range(250):
        if used and rng.randrange(2):
            released = rng.sample(sorted(used), rng.randint(1, min(8, len(used))))
            allocator.free(released)
            free.update(released)
            used.difference_update(released)
        else:
            count = rng.randint(1, 13)
            if count > len(free):
                with pytest.raises(MemoryError):
                    allocator.allocate(count)
            else:
                runs = [
                    tuple(page for _, page in group)
                    for _, group in groupby(
                        enumerate(sorted(free)), key=lambda pair: pair[1] - pair[0]
                    )
                ]
                pages = allocator.allocate(count)
                assert len(pages) == len(set(pages)) == count
                assert free.issuperset(pages)
                fits = [run for run in runs if len(run) >= count]
                if fits:
                    assert tuple(pages) == min(fits, key=lambda run: (len(run), run))[:count]
                else:
                    run_count = 0
                    capacity = 0
                    for size in sorted(map(len, runs), reverse=True):
                        capacity += size
                        run_count += 1
                        if capacity >= count:
                            break
                    assert defrag.measure_page_table_contiguity(pages) == (
                        (count - run_count) / (count - 1)
                    )
                free.difference_update(pages)
                used.update(pages)
        assert allocator.free_count == len(free)


def test_full_relocation_preserves_payloads_hashes_and_allocator_ownership():
    allocator = defrag.ContiguousRunKVAllocatorV3(20)
    allocator.allocate(8)
    table = [2, 4, 6, 8]
    hashes = [b"a", b"b", b"c", b"d"]
    payloads = {page: (index, hashes[index]) for index, page in enumerate(table)}
    other_live = {1, 3, 5, 7}

    plan = defrag.IdleKVDefragPlannerV3().plan_chain_defrag(
        "session", table, allocator, page_hashes=hashes, min_chain_len=4,
    )

    assert plan.target_id == "session"
    assert plan.before_contiguity_ratio == 0.0
    assert plan.after_contiguity_ratio == 1.0
    assert table == [2, 4, 6, 8]
    assert len(plan.moves) == 4
    for move in plan.moves:
        assert move.dst_phys not in payloads.keys() | other_live | {0}
        original = payloads.pop(move.src_phys)
        assert original[1] == move.page_hash
        payloads[move.dst_phys] = original
    assert [payloads[p][0] for p in plan.updated_page_table] == [0, 1, 2, 3]
    assert allocator.free_count == 12
    assert set(allocator.allocate(12)) == (
        set(range(1, 21)) - other_live - set(plan.updated_page_table)
    )


@pytest.mark.parametrize(
    ("table", "free_pages", "expected"),
    [
        ((3, 10, 5), (4, 12), (3, 4, 5)),
        ((2, 10, 11), (6, 9, 12), (9, 10, 11)),
        ((2, 3, 10), (4, 6, 12), (2, 3, 4)),
    ],
)
def test_one_move_can_join_existing_neighbors(table, free_pages, expected):
    allocator = defrag.ContiguousRunKVAllocatorV3(12)
    allocator.allocate(12)
    allocator.free(free_pages)

    plan = defrag.IdleKVDefragPlannerV3().plan_chain_defrag(
        "session", table, allocator, min_chain_len=3, max_moves_per_tick=1,
    )

    assert plan.updated_page_table == expected
    assert plan.after_contiguity_ratio == 1.0
    assert len(plan.moves) == 1
    assert plan.moves[0].page_hash is None
    assert plan.moves[0].dst_phys in free_pages


def test_small_budget_repairs_a_fragmented_segment_without_moving_anchors():
    allocator = defrag.ContiguousRunKVAllocatorV3(18)
    allocator.allocate(18)
    allocator.free([2, 3, 7, 8])
    plan = defrag.IdleKVDefragPlannerV3().plan_chain_defrag(
        "session", (1, 12, 11, 4, 15, 16, 17), allocator,
        min_chain_len=7, max_moves_per_tick=2,
    )
    assert plan.moves == (
        defrag.PageRelocationMove(12, 2),
        defrag.PageRelocationMove(11, 3),
    )
    assert plan.updated_page_table == (1, 2, 3, 4, 15, 16, 17)
    assert plan.before_contiguity_ratio == 2 / 6
    assert plan.after_contiguity_ratio == 5 / 6
    assert set(allocator.allocate(4)) == {7, 8, 11, 12}


@pytest.mark.parametrize(
    ("table", "options", "spare"),
    [
        ((1, 3, 5, 7), {"min_chain_len": 5}, (15, 16)),
        ((1, 3, 5, 7), {"pinned_in_use_phys": {5}}, (15, 16)),
        ((1, 2, 3, 7), {"target_contiguity": 2 / 3}, (15, 16)),
        ((1, 3, 5, 7), {"max_moves_per_tick": 0}, (15, 16)),
        ((1, 3, 5, 7), {}, ()),
        ((1, 2, 3, 9, 10, 11), {"max_moves_per_tick": 2}, (15, 16)),
    ],
)
def test_skipped_or_non_improving_tick_leaves_allocator_unchanged(table, options, spare):
    allocator = defrag.ContiguousRunKVAllocatorV3(16)
    allocator.allocate(16)
    allocator.free(spare)
    before = allocator.fragmentation_metrics()

    plan = defrag.IdleKVDefragPlannerV3().plan_chain_defrag(
        "session", table, allocator, **({"min_chain_len": 4} | options),
    )

    assert plan.moves == ()
    assert plan.updated_page_table == table
    assert plan.before_contiguity_ratio == plan.after_contiguity_ratio
    assert allocator.fragmentation_metrics() == before
    assert set(allocator.allocate(len(spare))) == set(spare)


def test_cython_translates_with_release_directives(tmp_path):
    cython = pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = tmp_path / Path(defrag.__file__).name
    shutil.copyfile(defrag.__file__, source)
    cythonize(
        [str(source)],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
    )
    assert source.with_suffix(".c").stat().st_size > 0, cython.__version__
