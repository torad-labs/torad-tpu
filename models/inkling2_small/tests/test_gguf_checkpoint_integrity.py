"""Checkpoint preflight contracts using small stand-ins for real artifacts."""

import io
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from models.inkling2_small.serving import gguf_checkpoint_integrity as integrity
from models.inkling2_small.serving.gguf_checkpoint_integrity import (
    GGUFTensorEntry,
    ModelArtifactIntegrityAuditorV3,
    audit_scale_array_health,
    parse_gguf_header_and_tensor_table,
)


def _string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _gguf(tensors=(), metadata=(), *, version=3, alignment=32):
    prefix = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(metadata))
    for key, type_id, wire in metadata:
        prefix += _string(key) + struct.pack("<I", type_id) + wire
    for name, shape, type_id, offset in tensors:
        prefix += _string(name) + struct.pack("<I", len(shape))
        prefix += struct.pack(f"<{len(shape)}QIQ", *shape, type_id, offset)
    return prefix, (-len(prefix)) % alignment


class _HeaderOnly(io.BytesIO):
    """The caller knows the file size but cannot read padding or tensor payload."""

    def read(self, size=-1):
        assert 0 <= size <= len(self.getbuffer()) - self.tell()
        return super().read(size)


@pytest.mark.parametrize("version", [2, 3])
def test_parser_decodes_all_metadata_types_and_only_reads_the_header(version):
    cases = [
        (0, "B", 255), (1, "b", -127), (2, "H", 40000), (3, "h", -20000),
        (4, "I", 2000000), (5, "i", -200000), (6, "f", 1.25), (7, "?", True),
        (10, "Q", 2**48), (11, "q", -(2**40)), (12, "d", 2.25),
    ]
    metadata = [(f"kv.{i}", i, struct.pack("<" + fmt, value)) for i, fmt, value in cases]
    expected = {f"kv.{i}": value for i, _, value in cases}
    metadata += [
        ("general.alignment", 4, struct.pack("<I", 128)),
        ("name", 8, _string("é model")),
        ("nested", 9, struct.pack("<IQIQ", 9, 2, 4, 2) + struct.pack("<II", 9, 8)
         + struct.pack("<IQ", 8, 1) + _string("token")),
    ]
    expected.update({"general.alignment": 128, "name": "é model", "nested": [[9, 8], ["token"]]})
    tensors = [("blk.0.weight", (256, 2), 11, 0), ("token_embd.weight", (2,), 0, 256)]
    header, padding = _gguf(tensors, metadata, version=version, alignment=128)
    stream = _HeaderOnly(header)
    result = parse_gguf_header_and_tensor_table(stream, total_file_bytes=len(header) + padding + 264)
    assert result == (version, expected, tuple(GGUFTensorEntry(*item) for item in tensors), len(header) + padding)
    assert stream.tell() == len(header)


@pytest.mark.parametrize("wire", [
    b"",
    b"GGML" + b"\0" * 20,
    b"GGUF" + struct.pack("<IQQ", 1, 0, 0),
    b"GGUF" + struct.pack("<IQQ", 3, 2**64 - 1, 0),
    b"GGUF" + struct.pack("<IQQQ", 3, 0, 1, 2**64 - 1),
    b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + _string("x") + struct.pack("<I", 2**32 - 1),
    _gguf(metadata=[("array", 9, struct.pack("<IQ", 4, 2**64 - 1))])[0],
    _gguf(metadata=[("array", 9, struct.pack("<IQ", 9, 1) * 64)])[0],
    _gguf(metadata=[("invalid", 99, b"")])[0],
    _gguf(metadata=[("general.alignment", 4, struct.pack("<I", 0))])[0],
])
def test_bad_counts_and_lengths_fail_cleanly_without_an_unbounded_read(wire):
    with pytest.raises(ValueError):
        parse_gguf_header_and_tensor_table(io.BytesIO(wire))


def test_string_arrays_cross_buffer_boundaries_without_reading_a_later_section():
    values = ["", "a" * 25, "短", "b" * 170, "", "last"]
    strings = struct.pack("<IQ", 8, len(values)) + b"".join(map(_string, values))
    header, padding = _gguf(
        [("token_embd.weight", (8,), 0, 0)],
        [("strings", 9, strings), ("next", 4, struct.pack("<I", 29))],
    )
    _, metadata, _, offset = parse_gguf_header_and_tensor_table(
        _HeaderOnly(header), total_file_bytes=len(header) + padding + 32,
    )
    assert metadata == {"strings": values, "next": 29}
    assert offset == len(header) + padding


def test_parser_accepts_big_endian_gguf_v3():
    name = b"weight"
    header = b"GGUF" + struct.pack(">IQQQ", 3, 1, 0, len(name)) + name
    header += struct.pack(">IQIQ", 1, 8, 0, 32)
    assert parse_gguf_header_and_tensor_table(_HeaderOnly(header)) == (
        3, {}, (GGUFTensorEntry("weight", (8,), 0, 32),), 64,
    )


def test_every_truncated_prefix_of_the_tensor_table_is_rejected():
    header, _ = _gguf([("tok", (2, 3), 0, 0)], [("test", 8, _string("abc"))])
    for cut_at in range(len(header)):
        with pytest.raises(ValueError):
            parse_gguf_header_and_tensor_table(io.BytesIO(header[:cut_at]), total_file_bytes=cut_at)


def _write_model(path, tensors, *, size=120, layers=2, experts=384, head_dim=128):
    metadata = [
        ("inkling.block_count", 4, struct.pack("<I", layers)),
        ("inkling.expert_count", 4, struct.pack("<I", experts)),
        ("inkling.attention.key_length", 4, struct.pack("<I", head_dim)),
    ]
    header, padding = _gguf(tensors, metadata)
    with path.open("wb") as stream:
        stream.write(header + b"\0" * padding)
        stream.truncate(len(header) + padding + size)


_TENSORS = [
    ("blk.1.ffn_gate.weight", (2,), 0, 96),
    ("output_norm.weight", (2,), 1, 32),
    ("blk.0.ffn_gate.weight", (32,), 8, 64),
    ("token_embd.weight", (8,), 0, 0),
]


def test_model_audit_checks_unordered_tensor_intervals_using_block_geometry(tmp_path):
    path = tmp_path / "model.gguf"
    auditor = ModelArtifactIntegrityAuditorV3(expected_num_layers=2, expected_num_experts=384)
    _write_model(path, _TENSORS)
    overlap = auditor.audit_gguf_file(path)
    assert not overlap.passed
    assert any("overlap" in error for error in overlap.errors)

    tensors = [(*_TENSORS[0][:-1], 128), *_TENSORS[1:]]
    _write_model(path, tensors, size=136)
    report = auditor.audit_gguf_file(path)
    assert report.passed, report.errors
    assert (report.artifact_kind, report.gguf_version, report.tensor_count) == ("gguf", 3, 4)

    _write_model(path, tensors, size=135)
    truncated = auditor.audit_gguf_file(path)
    assert not truncated.passed
    assert any("bounds" in error for error in truncated.errors)


def test_model_audit_reports_core_layer_metadata_alignment_and_duplicate_failures(tmp_path):
    path = tmp_path / "model.gguf"
    tensors = [("blk.00.weight", (2,), 0, 1), ("token_embd.weight", (8,), 0, 32)] * 2
    _write_model(path, tensors, layers=3, experts=256, head_dim=64)
    report = ModelArtifactIntegrityAuditorV3(2, 384).audit_gguf_file(path)
    assert not report.passed
    for expected in ("output_norm.weight", "blk.0", "blk.1", "block_count", "expert_count",
                     "key_length", "aligned", "duplicate"):
        assert any(expected in error for error in report.errors), report.errors


def test_model_audit_reports_invalid_tensor_block_shape_and_missing_path(tmp_path):
    path = tmp_path / "model.gguf"
    auditor = ModelArtifactIntegrityAuditorV3(0, require_Core_tensors=())
    assert not auditor.audit_gguf_file(path).passed
    header, padding = _gguf([("quant", (16, 2), 8, 0)])
    path.write_bytes(header + b"\0" * padding + b"\0" * 34)
    report = auditor.audit_gguf_file(path)
    assert not report.passed
    assert any("quant" in issue for issue in report.errors)


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64", ">f4", "uint16", ">u2"])
def test_scale_health_distinguishes_nonfinite_negative_and_zero_scales(dtype):
    kind = np.dtype(dtype).kind
    if kind == "u":
        healthy, broken = [0x3FC0, 0, 0x8000], [0x7FC1, 0x7F80, 0xBF80]
    else:
        healthy, broken = [1.5, 0, -0.0], [np.nan, np.inf, -1.0]
    assert audit_scale_array_health("scale", np.array(healthy, dtype=dtype)) == []
    errors = audit_scale_array_health("scale", np.array(broken, dtype=dtype))
    for word in ("NaN", "Inf", "negative"):
        assert any(word in error and "scale" in error for error in errors)
    assert any("zero" in error for error in audit_scale_array_health("scale", np.zeros((2, 3), dtype=dtype)))
    assert audit_scale_array_health("scale", np.array([], dtype=dtype))


def test_manifest_directory_checks_real_bundle_and_chunk_files_and_loose_scales(tmp_path):
    chip = tmp_path / "chip0"
    chip.mkdir()
    (chip / "bundle.bin").write_bytes(b"test")
    (chip / "chunk.bin").write_bytes(b"example")
    scale = chip / "proj_sc.npy"
    np.save(scale, np.array([1.0, 0.25], dtype=np.float16))
    manifest = {
        "num_chips": 1,
        "bundle_files": [{"chip": 0, "path": "chip0/bundle.bin", "nbytes": 4}],
        "tensors": [
            {"name": "embd", "storage": "bundled"},
            {"name": "proj", "storage": "chunked",
             "chunks": [{"objects": [{"path": "chip0/chunk.bin", "nbytes": 7}]}]},
            {"name": "not_present", "present": False},
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    audit = ModelArtifactIntegrityAuditorV3().audit_sharded_pack_dir
    report = audit(tmp_path)
    assert report.passed and report.artifact_kind == "sharded_dir"
    assert report.tensor_count == 2

    np.save(scale, np.zeros(2, dtype=np.float32))
    assert audit(tmp_path, check_scales=False).passed
    assert any("zero" in error and "proj_sc.npy" in error for error in audit(tmp_path).errors)

    (chip / "bundle.bin").write_bytes(b"short")
    (chip / "chunk.bin").unlink()
    rejected = audit(tmp_path, check_scales=False)
    assert not rejected.passed
    assert any("bundle.bin" in error and "size" in error for error in rejected.errors)
    assert any("chunk.bin" in error and "missing" in error for error in rejected.errors)


def test_manifest_accepts_simple_shard_descriptors_but_rejects_paths_outside_pack(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    (tmp_path / "outside.npy").write_bytes(b"not input")
    np.savez(pack / "weights.npz", layer=np.ones(12))
    manifest = pack / "manifest.json"
    manifest.write_text(json.dumps({"shards": [{"path": "weights.npz", "size_bytes": (pack / "weights.npz").stat().st_size}]}))
    audit = ModelArtifactIntegrityAuditorV3().audit_sharded_pack_dir
    assert audit(pack).passed

    (pack / "link.npy").symlink_to(tmp_path / "outside.npy")
    manifest.write_text(json.dumps({"shards": ["../outside.npy", "link.npy"]}))
    rejected = audit(pack, check_scales=False)
    assert not rejected.passed
    for name in ("../outside.npy", "link.npy"):
        assert any(name in error and "outside" in error for error in rejected.errors)


def test_directory_only_requires_nonempty_shards_and_loads_numpy_scales_safely(tmp_path):
    audit = ModelArtifactIntegrityAuditorV3().audit_sharded_pack_dir
    assert not audit(tmp_path).passed
    assert not audit(tmp_path / "missing").passed
    np.savez(tmp_path / "weights.npz", layer=np.zeros(3))
    np.save(tmp_path / "layer_scale.npy", np.array([0x3F80], dtype=np.uint16))
    assert audit(tmp_path).passed
    np.save(tmp_path / "layer_scale.npy", np.array([object()], dtype=object))
    assert any("layer_scale.npy" in error for error in audit(tmp_path).errors)
    (tmp_path / "weights.npz").write_bytes(b"")
    assert any("empty" in error for error in audit(tmp_path, check_scales=False).errors)


def test_checkpoint_auditor_translates_with_the_binary_build_cython_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    output = tmp_path / "gguf_checkpoint_integrity.c"
    completed = subprocess.run([
        sys.executable, "-m", "cython", "-3",
        "-X", "annotation_typing=False,binding=True,embedsignature=False",
        "-o", str(output), str(Path(integrity.__file__)),
    ], capture_output=True, text=True)
    assert completed.returncode == 0, f"Cython {cython.__version__}:\n{completed.stderr}"
    assert output.stat().st_size > 0
