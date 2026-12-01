"""Exercise Bloom digest interchange and peer selection with real page hashes."""

import base64
import hashlib
import json
import subprocess
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from models.inkling2_small.serving import multi_replica_kv_directory as directory
from models.inkling2_small.serving.multi_replica_kv_directory import (
    FleetKVPageDirectoryV3,
    PeerKVMatchCandidate,
    ReplicaKVDigestV3,
)


def _page(index):
    return hashlib.sha256(index.to_bytes(8, "little")).digest()


def _digest(replica, pages, *, epoch=1, at=100.0):
    return ReplicaKVDigestV3.from_page_hashes(
        replica, (_page(index) for index in pages), epoch=epoch, created_at=at,
    )


@pytest.mark.parametrize("size,limit", [(16_384, 0.02), (32_768, 0.01)])
def test_bloom_wire_limit_no_false_negatives_and_empirical_fpr(size, limit):
    digest = _digest("replica", range(size))
    parsed = ReplicaKVDigestV3.from_dict(json.loads(json.dumps(digest.to_dict())))
    assert digest == parsed
    assert parsed.page_count == size
    assert len(parsed.bitset_b64.encode("ascii")) <= 65_536
    assert all(parsed.might_contain(_page(index)) for index in range(size))
    measured_fpr = sum(parsed.might_contain(_page(index)) for index in range(size, size + 10_000)) / 10_000
    assert measured_fpr < limit, f"{size} pages measured FPR {measured_fpr:.4%}"


def test_bytes_and_hex_are_equivalent_and_estimator_stops_at_first_missing_page():
    present = [_page(index) for index in range(3)]
    digest = ReplicaKVDigestV3.from_page_hashes(
        "a", (present[0], present[0].hex().upper(), present[1].hex(), present[2]), target_fpr=1e-5,
    )
    assert digest.page_count == 3
    assert digest.might_contain(present[0].hex().upper())
    assert not digest.might_contain(_page(99))
    assert digest.estimate_prefix_match_depth([present[0], present[1].hex(), _page(99), present[2]]) == 2
    assert digest.estimate_prefix_match_depth([_page(99), present[0], present[1]]) == 0
    assert digest.estimate_prefix_match_depth([]) == 0


def test_empty_digest_never_claims_a_page_and_unattainable_size_fails():
    digest = ReplicaKVDigestV3.from_page_hashes("empty", ())
    assert digest.page_count == 0
    assert not digest.might_contain(_page(0))
    assert ReplicaKVDigestV3.from_dict(digest.to_dict()) == digest
    with pytest.raises(ValueError):
        ReplicaKVDigestV3.from_page_hashes("tiny", [_page(i) for i in range(100)], max_bytes=8)
    with pytest.raises(ValueError):
        digest.might_contain("not hex")


@pytest.mark.parametrize("delta", [
    {"replica_id": ""}, {"epoch": -1}, {"epoch": True}, {"page_count": -1},
    {"num_bits": 0}, {"num_bits": 10**12}, {"num_hashes": 0}, {"num_hashes": 10**5},
    {"tier_mask": ""}, {"created_at": float("nan")}, {"created_at": float("inf")},
    {"bitset_b64": "!!?"}, {"bitset_b64": "A" * 65_537},
])
def test_invalid_wire_payloads_fail_with_value_error(delta):
    payload = _digest("a", range(16)).to_dict()
    with pytest.raises(ValueError):
        ReplicaKVDigestV3.from_dict({**payload, **delta})


def test_compressed_digest_rejects_corruption_trailing_bytes_and_expansion_past_declared_size():
    payload = _digest("a", range(16)).to_dict()
    raw = base64.b64decode(payload["bitset_b64"])
    corrupt = raw[:-1] + bytes((raw[-1] ^ 1,))
    for data in (corrupt, raw + b"junk", raw[:-1], zlib.compress(b"\0" * 100_000)):
        candidate = {**payload, "bitset_b64": base64.b64encode(data).decode("ascii")}
        with pytest.raises(ValueError):
            ReplicaKVDigestV3.from_dict(candidate)
    with pytest.raises(ValueError):
        ReplicaKVDigestV3.from_dict({"replica_id": "a"})


def test_ranks_contiguous_prefix_then_total_then_age_then_replica_id():
    now = [100.0]
    fleet = FleetKVPageDirectoryV3(clock=lambda: now[0])
    for digest in (
        _digest("late", (1, 2, 4, 5), at=98), _digest("beta", (1, 2, 4, 5), at=99),
        _digest("alpha", (1, 2, 4, 5), at=99), _digest("sparse", (1, 2, 5), at=100),
        _digest("prefix", (1, 2, 3), at=97), _digest("tail", (2, 3, 4, 5), at=100),
    ):
        assert fleet.ingest_digest(digest)
    ranked = fleet.rank_donor_replicas([_page(i).hex() for i in range(1, 6)])
    assert ranked == [
        PeerKVMatchCandidate("prefix", 3, 3, 3, 1),
        PeerKVMatchCandidate("alpha", 2, 4, 1, 1),
        PeerKVMatchCandidate("beta", 2, 4, 1, 1),
        PeerKVMatchCandidate("late", 2, 4, 2, 1),
        PeerKVMatchCandidate("sparse", 2, 3, 0, 1),
    ]
    filtered = fleet.rank_donor_replicas([_page(i) for i in range(1, 6)],
                                        exclude_replicas=["alpha"], healthy_replicas=["alpha", "beta", "sparse"])
    assert [candidate.replica_id for candidate in filtered] == ["beta", "sparse"]
    assert [candidate.replica_id for candidate in fleet.rank_donor_replicas(
        [_page(i) for i in range(1, 6)], min_contiguous_pages=3,
    )] == ["prefix"]


def test_age_includes_time_since_creation_keeps_boundary_and_then_expires():
    now = [100.0]
    fleet = FleetKVPageDirectoryV3(clock=lambda: now[0], max_digest_age_s=30)
    assert fleet.ingest_digest(_digest("expired_on_arrival", [0], at=69))
    assert fleet.ingest_digest(_digest("boundary", [0], at=70))
    assert fleet.ingest_digest(_digest("fresh", [0], at=100))
    assert [candidate.replica_id for candidate in fleet.rank_donor_replicas([_page(0)])] == ["fresh", "boundary"]
    now[0] = 100.01
    assert [candidate.replica_id for candidate in fleet.rank_donor_replicas([_page(0)])] == ["fresh"]
    assert fleet.stats()["expired_replicas"] == 2


def test_peer_wall_clock_age_advances_using_receiver_monotonic_clock():
    wall = [1_800_000_000.0]
    local = [60.0]
    fleet = FleetKVPageDirectoryV3(
        clock=lambda: local[0], wall_clock=lambda: wall[0], max_digest_age_s=5,
    )
    fleet.ingest_digest(_digest("peer", [0], at=wall[0] - 2))
    first, = fleet.rank_donor_replicas([_page(0)])
    assert first.digest_age_s == 2
    wall[0] += 900  # NTP correction after ingestion must not drive eviction.
    local[0] += 3
    only, = fleet.rank_donor_replicas([_page(0)])
    assert only.digest_age_s == 5
    local[0] += 0.01
    assert fleet.rank_donor_replicas([_page(0)]) == []


def test_older_epochs_never_replace_current_and_removal_allows_replica_to_rejoin():
    fleet = FleetKVPageDirectoryV3(clock=lambda: 100)
    assert fleet.ingest_digest(_digest("peer", [0], epoch=3))
    assert not fleet.ingest_digest(_digest("peer", [1], epoch=2))
    assert fleet.rank_donor_replicas([_page(0)])[0].epoch == 3
    assert fleet.ingest_digest(_digest("peer", [1], epoch=3))
    assert fleet.rank_donor_replicas([_page(0)]) == []
    assert fleet.rank_donor_replicas([_page(1)])[0].epoch == 3
    assert fleet.remove_replica("peer")
    assert not fleet.remove_replica("peer")
    assert fleet.ingest_digest(_digest("peer", [1], epoch=1))
    assert fleet.rank_donor_replicas([_page(1)])[0].epoch == 1


def test_thread_safe_epoch_updates_keep_newest_digest():
    fleet = FleetKVPageDirectoryV3(clock=lambda: 100)
    sample = _digest("peer", [0])
    epochs = list(range(1, 200))[::-1]
    with ThreadPoolExecutor(max_workers=8) as workers:
        list(workers.map(lambda epoch: fleet.ingest_digest(replace(sample, epoch=epoch)), epochs))
    assert fleet.rank_donor_replicas([_page(0)])[0].epoch == 199
    assert fleet.stats()["replicas"] == 1


def test_cython_translates_with_binary_build_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "multi_replica_kv_directory.c"
    completed = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(directory.__file__)),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0


def test_equal_epoch_keeps_newer_digest_and_churn_evicts_oldest():
    from models.inkling2_small.serving.multi_replica_kv_directory import FleetKVPageDirectoryV3, ReplicaKVDigestV3

    directory = FleetKVPageDirectoryV3(clock=lambda: 100, max_replicas=2)
    def digest(replica, page, created):
        return ReplicaKVDigestV3.from_page_hashes(replica, [page], epoch=1, created_at=created)

    assert directory.ingest_digest(digest("a", b"a", 95))
    assert not directory.ingest_digest(digest("a", b"old", 94))
    assert directory.ingest_digest(digest("a", b"new", 96))
    assert directory.ingest_digest(digest("old", b"old", 60))
    assert directory.ingest_digest(digest("b", b"new", 99))
    assert {c.replica_id for c in directory.rank_donor_replicas([b"new"])} == {"a", "b"}
    assert directory.stats()["replicas"] == 2
    assert directory.stats()["replicas_evicted"] == 1
