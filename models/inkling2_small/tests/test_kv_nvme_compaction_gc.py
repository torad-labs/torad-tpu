"""Verify slab storage against real files and injected publication failures."""

import json
import os
from pathlib import Path
import shutil
import zlib

import pytest

from models.inkling2_small.serving import kv_nvme_compaction_gc as gc


def kvp(root, key, payload):
    path = root / key[:2] / (key + ".kvp")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def slab_index(root):
    return json.loads((root / "slabs" / "index.json").read_text())["pages"]


def test_sweep_only_removes_orphan_pages_and_stale_staging(tmp_path):
    root = tmp_path / "cache"
    live = kvp(root, "ab", b"live")
    orphan = kvp(root, "cd", b"orphan")
    staging = live.parent / ".pkc-staging.tmp"
    staging.write_bytes(b"old")
    tier_tmp = orphan.with_name("cd.kvp.tmp123.456")
    tier_tmp.write_bytes(b"older write")
    young = root / "index.json.tmp"
    young.write_bytes(b"new")
    boundary = root / "boundary.tmp"
    boundary.write_bytes(b"not older")
    unrelated = root / "unrelated.txt"
    unrelated.write_bytes(b"not cache data")
    outside = tmp_path / "outside.tmp"
    outside.write_bytes(b"must remain")
    link = root / "ab.tmp"
    link.symlink_to(outside)

    for path, stamp in ((staging, 1), (tier_tmp, 2), (young, 99), (boundary, 90)):
        os.utime(path, (stamp, stamp))
    compactor = gc.NVMeKVStorageCompactorV3(root, min_tmp_age_s=10, clock=lambda: 100)

    result = compactor.sweep_orphans({"AB"})

    assert result == gc.OrphanSweepResultV3(2, 1, len(b"oldolder writeorphan"))
    assert live.exists() and young.exists() and boundary.exists() and unrelated.exists()
    assert not staging.exists() and not tier_tmp.exists() and not orphan.exists()
    assert link.is_symlink() and outside.read_bytes() == b"must remain"
    assert compactor.sweep_orphans({"ab"}).bytes_reclaimed == 0


def test_compaction_preserves_order_payload_and_footer_index(tmp_path):
    compactor = gc.NVMeKVStorageCompactorV3(tmp_path, target_slab_bytes=4)
    blobs = {"bb": b"page-two", "aa": b"page-one", "cc": b"page-three"}
    paths = [(key, kvp(tmp_path, key, blob)) for key, blob in blobs.items()]
    selected, refs = compactor.compact_kvp_files_into_slab(paths)

    assert selected.slab_path.parent == tmp_path / "slabs"
    assert selected.slab_path.read_bytes().startswith(b"TKVPK3\x00\x01") == bool(gc.MAGIC_KVPACK)
    assert gc.MAGIC_KVPACK == b"TKVPK3\x00\x01"
    assert selected.packed_pages == selected.source_files_removed == 3
    assert selected.packed_bytes == sum(map(len, blobs.values()))
    assert not any(path.exists() for _, path in paths)
    assert list(refs) == list(blobs)
    assert [r.offset for r in refs.values()] == sorted(r.offset for r in refs.values())
    assert {key: compactor.read_slab_entry(ref) for key, ref in refs.items()} == blobs
    for key, ref in refs.items():
        assert ref.length == len(blobs[key]) and ref.crc32 == zlib.crc32(blobs[key])
        assert slab_index(tmp_path)[key] == {
            "slab_name": ref.slab_name, "offset": ref.offset, "length": ref.length, "crc32": ref.crc32,
        }


def test_noop_compaction_and_keep_sources(tmp_path):
    compactor = gc.NVMeKVStorageCompactorV3(tmp_path)
    assert compactor.compact_kvp_files_into_slab([]) == (
        gc.SlabCompactionResultV3(None, 0, 0, 0), {},
    )
    path = kvp(tmp_path, "ab", b"contents")
    result, refs = compactor.compact_kvp_files_into_slab(
        [("ab", path)], delete_sources_after_fsync=False
    )
    assert result.source_files_removed == 0
    assert compactor.read_slab_entry(refs["ab"]) == path.read_bytes() == b"contents"


def test_index_publish_failure_never_removes_page_sources(tmp_path, monkeypatch):
    compactor = gc.NVMeKVStorageCompactorV3(tmp_path)
    first = kvp(tmp_path, "aa", b"first")
    compactor.compact_kvp_files_into_slab([("aa", first)])
    original = slab_index(tmp_path).copy()
    source = kvp(tmp_path, "bb", b"second")
    replace = gc.os.replace

    def fail_index_publish(src, dst):
        if Path(dst).name == "index.json":
            raise OSError("injected index rename failure")
        return replace(src, dst)

    monkeypatch.setattr(gc.os, "replace", fail_index_publish)
    with pytest.raises(OSError, match="injected"):
        compactor.compact_kvp_files_into_slab([("bb", source)])
    assert source.read_bytes() == b"second"
    assert slab_index(tmp_path) == original


def test_missing_source_does_not_publish_a_partial_slab(tmp_path):
    compactor = gc.NVMeKVStorageCompactorV3(tmp_path)
    first = kvp(tmp_path, "aa", b"first")
    with pytest.raises(FileNotFoundError):
        compactor.compact_kvp_files_into_slab([("aa", first), ("bb", tmp_path / "bb.kvp")])
    assert first.read_bytes() == b"first"
    assert not list((tmp_path / "slabs").glob("*.kvpack"))
    assert not list((tmp_path / "slabs").glob("*.tmp"))


@pytest.mark.parametrize("truncate", [False, True])
def test_random_access_read_rejects_changed_or_truncated_payload(tmp_path, truncate):
    compactor = gc.NVMeKVStorageCompactorV3(tmp_path)
    path = kvp(tmp_path, "ab", b"abcde")
    result, refs = compactor.compact_kvp_files_into_slab([("ab", path)])
    ref = refs["ab"]
    with result.slab_path.open("r+b") as handle:
        if truncate:
            handle.truncate(ref.offset + ref.length - 1)
        else:
            handle.seek(ref.offset)
            handle.write(b"z")

    with pytest.raises(ValueError, match="truncated|CRC"):
        compactor.read_slab_entry(ref)


def test_dead_ratio_tracks_payload_bytes_and_uses_strict_threshold(tmp_path):
    compactor = gc.NVMeKVStorageCompactorV3(tmp_path)
    _, refs = compactor.compact_kvp_files_into_slab([
        ("aa", kvp(tmp_path, "aa", b"aaa")),
        ("bb", kvp(tmp_path, "bb", b"bbb")),
    ])
    assert compactor.reclaim_dead_slabs({"bb": refs["bb"]}, max_dead_ratio=0.5) == (
        [], {"bb": refs["bb"]},
    )

    removed, updated = compactor.reclaim_dead_slabs({"bb": refs["bb"]}, max_dead_ratio=0.49)

    assert removed == [refs["aa"].slab_name]
    assert updated["bb"].slab_name != refs["bb"].slab_name
    assert slab_index(tmp_path)["bb"]["slab_name"] == updated["bb"].slab_name
    assert compactor.read_slab_entry(updated["bb"]) == b"bbb"
    assert not (tmp_path / "slabs" / refs["bb"].slab_name).exists()


def test_reclaim_compacts_partial_slab_and_deletes_fully_dead_slab(tmp_path):
    compactor = gc.NVMeKVStorageCompactorV3(tmp_path)
    dead, _ = compactor.compact_kvp_files_into_slab([("aa", kvp(tmp_path, "aa", b"dead"))])
    partial, refs = compactor.compact_kvp_files_into_slab([
        ("bb", kvp(tmp_path, "bb", b"d" * 100)),
        ("cc", kvp(tmp_path, "cc", b"live")),
        ("dd", kvp(tmp_path, "dd", b"also live")),
    ])
    live, unchanged = compactor.compact_kvp_files_into_slab([("ee", kvp(tmp_path, "ee", b"keep"))])

    removed, updated = compactor.reclaim_dead_slabs(
        {"dd": refs["dd"], "cc": refs["cc"], **unchanged}
    )

    assert removed == sorted([dead.slab_path.name, partial.slab_path.name])
    assert not dead.slab_path.exists() and not partial.slab_path.exists() and live.slab_path.exists()
    assert updated["ee"] == unchanged["ee"]
    assert updated["cc"].slab_name == updated["dd"].slab_name
    assert updated["cc"].offset < updated["dd"].offset
    assert [compactor.read_slab_entry(updated[key]) for key in ("cc", "dd", "ee")] == [
        b"live", b"also live", b"keep",
    ]
    assert set(slab_index(tmp_path)) == {"cc", "dd", "ee"}


def test_reclaim_publish_failure_keeps_old_references_readable(tmp_path, monkeypatch):
    compactor = gc.NVMeKVStorageCompactorV3(tmp_path)
    slab, refs = compactor.compact_kvp_files_into_slab([
        ("aa", kvp(tmp_path, "aa", b"X" * 90)), ("bb", kvp(tmp_path, "bb", b"live")),
    ])
    replace = gc.os.replace

    def fail_index_publish(src, dst):
        if Path(dst).name == "index.json":
            raise OSError("injected failure")
        return replace(src, dst)

    monkeypatch.setattr(gc.os, "replace", fail_index_publish)
    with pytest.raises(OSError, match="injected failure"):
        compactor.reclaim_dead_slabs({"bb": refs["bb"]})
    assert slab.slab_path.exists() and compactor.read_slab_entry(refs["bb"]) == b"live"
    assert set(slab_index(tmp_path)) == {"aa", "bb"}


def test_reclaim_refuses_corrupt_live_payload_without_deleting_old_slab(tmp_path):
    compactor = gc.NVMeKVStorageCompactorV3(tmp_path)
    slab, refs = compactor.compact_kvp_files_into_slab([
        ("aa", kvp(tmp_path, "aa", b"orphan" * 20)), ("bb", kvp(tmp_path, "bb", b"live")),
    ])
    with slab.slab_path.open("r+b") as handle:
        handle.seek(refs["bb"].offset)
        handle.write(b"X")
    with pytest.raises(ValueError, match="CRC"):
        compactor.reclaim_dead_slabs({"bb": refs["bb"]})
    assert slab.slab_path.exists() and set(slab_index(tmp_path)) == {"aa", "bb"}


def test_maintenance_cannot_delete_or_read_via_external_paths(tmp_path):
    root = tmp_path / "cache"
    root.mkdir()
    outside = kvp(tmp_path, "ab", b"external")
    compactor = gc.NVMeKVStorageCompactorV3(root)
    with pytest.raises(ValueError, match="root"):
        compactor.compact_kvp_files_into_slab([("ab", outside)])
    assert outside.read_bytes() == b"external"
    with pytest.raises(ValueError, match="slab name"):
        compactor.read_slab_entry(gc.SlabEntryRef("../../ab/ab.kvp", 0, 8, 0))


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    from Cython.Build import cythonize

    source = tmp_path / Path(gc.__file__).name
    shutil.copyfile(gc.__file__, source)
    cythonize(
        [str(source)],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    assert source.with_suffix(".c").stat().st_size > 0
