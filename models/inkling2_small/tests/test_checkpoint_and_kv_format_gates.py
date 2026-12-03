"""Gates for checkpoint digest, KV format descriptors, and bit-exact snapshots.

Covers:
  C1 - position-weighted weights digest + manifest layout/quantizer metadata
  C2/C5 - KV format descriptor (kv_mode / fwht_rotated / int4_codec / scale_layout)
          round-trip and cross-format refusal for NVMeKVTierV3 and TieredKVManagerV3
  C3 - bit-exact dspark_state through CompactBoundarySnapshotV3
  C7 - strict per-layer tensor accounting constants in the GGUF loader
"""

from __future__ import annotations

import json

import ml_dtypes
import numpy as np
import pytest

from models.inkling2_small.loader.gguf_stream_loader import (
    _GLOBAL_LAYER_TENSORS,
    _REQUIRED_LAYER_TENSORS,
    _SWA_LAYER_TENSORS,
)
from models.inkling2_small.loader.sharded_checkpoint import (
    LAYOUT_VERSION,
    MANIFEST_FILENAME,
    QUANTIZER_REVISION,
    compute_weights_digest,
)
from models.inkling2_small.tests.test_sharded_checkpoint import _make_synthetic_weights
from models.inkling2_small.serving.compact_snapshot_and_autopin import (
    CompactBoundarySnapshotV3,
    compress_boundary_snapshot,
    decompress_boundary_snapshot,
)
from models.inkling2_small.serving.nvme_kv_tier import NVMeKVTierV3
from models.inkling2_small.serving.prefix_cache import BoundarySnapshot
from models.inkling2_small.serving.tiered_kv_manager import (
    KV_FORMAT_FIELDS,
    KVPage,
    TieredKVManagerV3,
)


def _sw_weights():
    return _make_synthetic_weights(num_chips=4, moe_sharding="tp4", include_dspark=False)


class TestPositionWeightedDigest:
    def test_digest_is_order_sensitive(self):
        w, _ = _sw_weights()

        ref = compute_weights_digest(w, None)
        token_perm_perm = np.arange(w.token_embd.shape[-1] - 1, -1, -1, dtype=np.int64)
        swapped = w._replace(token_embd=w.token_embd[:, :, token_perm_perm])
        out = compute_weights_digest(swapped, None)
        assert out["leaves"]["main.token_embd"]["pos_digest"] != ref["leaves"]["main.token_embd"]["pos_digest"]
        # The order-insensitive sums are unchanged by the column reversal.
        assert out["leaves"]["main.token_embd"]["chip_stats"] == ref["leaves"]["main.token_embd"]["chip_stats"]

    def test_digest_detects_gate_up_swap(self):
        w, _ = _sw_weights()
        ref = compute_weights_digest(w, None)
        moe = w.moe
        # gate/up swap: exchange first and second halves of the interleaved gu axis
        i4 = np.asarray(moe.w_gu_i4)
        d = i4.reshape(i4.shape[:-1] + (2, i4.shape[-1] // 2))
        swapped = d[..., ::-1].reshape(i4.shape)
        import jax.numpy as jnp

        moe2 = type(moe)(
            w_gu_i4=jnp.asarray(swapped),
            w_gu_sc=moe.w_gu_sc,
            w_dn_i4=moe.w_dn_i4,
            w_dn_sc=moe.w_dn_sc,
        )
        w2 = w._replace(moe=moe2)
        out = compute_weights_digest(w2, None)
        assert out["leaves"]["main.moe.w_gu_i4"]["pos_digest"] != ref["leaves"]["main.moe.w_gu_i4"]["pos_digest"]

    def test_digest_records_layout_metadata(self):
        w, _ = _sw_weights()
        d = compute_weights_digest(w, None)
        assert d["layout_version"] == LAYOUT_VERSION
        assert d["quantizer_revision"] == QUANTIZER_REVISION
        assert d["digest_version"] == 2
        for leaf in d["leaves"].values():
            if leaf is not None:
                assert "pos_digest" in leaf


class TestManifestLayoutGates:
    def _write_manifest(self, tmp_path, **overrides):
        manifest = {
            "format_version": "torad-tpu-sharded-v1",
            "num_chips": 4,
            "moe_sharding": "tp4",
            "has_dspark": False,
            "has_tokenizer": False,
            "bundle_files": [{"chip": c, "path": f"chip{c}/bundle.bin", "nbytes": 1} for c in range(4)],
            "tensors": [],
            "main_scalars": {},
            "dspark_scalars": None,
        }
        manifest.update(overrides)
        (tmp_path / MANIFEST_FILENAME).write_text(json.dumps(manifest))
        return tmp_path

    def test_load_rejects_mismatched_layout_version(self, tmp_path):
        from models.inkling2_small.loader import sharded_checkpoint as sc

        self._write_manifest(tmp_path, layout_version="not-the-layout")
        with pytest.raises(ValueError, match="layout_version"):
            sc.load_sharded_checkpoint(str(tmp_path), load_dspark=False)

    def test_load_rejects_mismatched_quantizer_revision(self, tmp_path):
        from models.inkling2_small.loader import sharded_checkpoint as sc

        self._write_manifest(tmp_path, quantizer_revision="not-the-quantizer")
        with pytest.raises(ValueError, match="quantizer_revision"):
            sc.load_sharded_checkpoint(str(tmp_path), load_dspark=False)

    def test_legacy_manifest_without_optional_fields_passes_the_gate(self, tmp_path):
        from models.inkling2_small.loader import sharded_checkpoint as sc

        self._write_manifest(tmp_path, format_version="torad-tpu-sharded-v1")
        # No layout_version/quantizer_revision keys: legacy manifest must be accepted
        # (it will fail later in the loader for unrelated reasons given the empty tensor set,
        # which is fine — the format gate must not be what rejects it).
        try:
            sc.load_sharded_checkpoint(str(tmp_path), load_dspark=False)
        except Exception as exc:  # any failure must not be the format gate
            assert "layout_version" not in str(exc)
            assert "quantizer_revision" not in str(exc)


def _kv_page(kv_mode: str | None = None, fwht_rotated: bool | None = None) -> KVPage:
    shape = (1, 1, 1, 4, 4)
    rng = np.random.default_rng(0)
    return KVPage(
        k=rng.integers(-127, 127, size=shape, dtype=np.int8),
        v=rng.integers(-127, 127, size=shape, dtype=np.int8),
        k_scales=np.ones((1, 1, 1, 4), dtype=ml_dtypes.bfloat16),
        v_scales=np.ones((1, 1, 1, 4), dtype=ml_dtypes.bfloat16),
        kv_mode=kv_mode,
        fwht_rotated=fwht_rotated,
    )


class TestKVFormatDescriptor:
    def test_nvme_roundtrip_preserves_descriptor(self, tmp_path):
        with NVMeKVTierV3(tmp_path, kv_mode="hybrid_int4", fwht_rotated=True) as nvme:
            page = _kv_page("hybrid_int4", True)
            nvme.put_page(b"h" * 32, page)
            got = nvme.get_page(b"h" * 32)
            assert got is not None
            out_page, _, _ = got
            assert out_page.kv_mode == "hybrid_int4"
            assert out_page.fwht_rotated is True
            assert out_page.int4_codec == "nibble"
            assert out_page.scale_layout == "1x"

    def test_nvme_cross_mode_restore_refused(self, tmp_path):
        with NVMeKVTierV3(tmp_path, kv_mode="hybrid_int4", fwht_rotated=True) as writer:
            writer.put_page(b"h" * 32, _kv_page("hybrid_int4", True))
        # Restore into a store configured for plain int4: must refuse, not guess.
        with NVMeKVTierV3(tmp_path, kv_mode="int4", fwht_rotated=False) as reader:
            assert reader.get_page(b"h" * 32) is None
            assert reader.stats()["format_mismatches"] == 1
        # File must not be deleted just because the reader is misconfigured.
        assert len(list(tmp_path.rglob("*.kvp"))) == 1

    def test_nvme_legacy_header_without_descriptor_refused(self, tmp_path):
        with NVMeKVTierV3(tmp_path, kv_mode="hybrid_int4", fwht_rotated=True) as writer:
            writer.put_page(b"h" * 32, _kv_page("hybrid_int4", True))
        kvp = next(tmp_path.rglob("*.kvp"))
        blob = kvp.read_bytes()
        import json as _json

        (hlen,) = __import__("struct").unpack_from("<I", blob, 8)
        header = _json.loads(blob[12 : 12 + hlen])
        for f in KV_FORMAT_FIELDS:
            header.pop(f, None)
        # rewrite the file without descriptor fields, fixing crc
        import zlib
        hlen_bytes = _json.dumps(header, separators=(",", ":")).encode()
        body = blob[12:][hlen:]
        snap_len = header.get("snapshot_len", 0)
        body_bytes = body[: len(body) - 4]  # keep crc out
        rebuilt = blob[:8] + __import__("struct").pack("<I", len(hlen_bytes)) + hlen_bytes + body_bytes
        rebuilt += __import__("struct").pack("<I", zlib.crc32(rebuilt) & 0xFFFFFFFF)
        kvp.write_bytes(rebuilt)
        with NVMeKVTierV3(tmp_path, kv_mode="hybrid_int4", fwht_rotated=True) as reader:
            assert reader.get_page(b"h" * 32) is None

    def test_nvme_header_carries_descriptor(self, tmp_path):
        with NVMeKVTierV3(tmp_path) as nvme:
            nvme.put_page(b"h" * 32, _kv_page("int8", False))
        kvp = next(tmp_path.rglob("*.kvp"))
        blob = kvp.read_bytes()
        (hlen,) = __import__("struct").unpack_from("<I", blob, 8)
        header = json.loads(blob[12 : 12 + hlen])
        for f in KV_FORMAT_FIELDS:
            assert f in header
        assert header["kv_mode"] == "int8"
        assert header["wall_access_epoch_s"] > 0

    def test_tiered_manager_rejects_mismatched_page(self):
        manager = TieredKVManagerV3(kv_dtype="int8")
        bad = _kv_page("hybrid_int4", True)
        with pytest.raises(ValueError, match="kv_mode"):
            manager.insert_page(b"h" * 32, bad)

    def test_tiered_manager_stamps_default_descriptor(self):
        manager = TieredKVManagerV3(kv_dtype="int8")
        page = _kv_page()  # unstamped
        manager.insert_page(b"h" * 32, page)
        assert page.kv_mode == "int8"

    def test_tiered_manager_hybrid_int4_accepts_matching_page(self):
        manager = TieredKVManagerV3(kv_dtype="int8", kv_mode="hybrid_int4", fwht_rotated=True)
        page = _kv_page("hybrid_int4", True)
        manager.insert_page(b"h" * 32, page)
        assert page.kv_mode == "hybrid_int4"


class TestDSparkBitExact:
    def test_compact_roundtrip_is_bit_exact(self):
        rng = np.random.default_rng(7)

        def t(shape, dtype):
            if dtype == np.int32:
                return rng.integers(0, 1 << 20, size=shape).astype(np.int32)
            return rng.standard_normal(shape).astype(dtype)

        k_swa = np.zeros((2, 2, 2, 8, 4), dtype=ml_dtypes.bfloat16)
        v_swa = np.zeros_like(k_swa)
        pos_swa = np.full((2, 8), -1, dtype=np.int32)
        pos_swa[:, :5] = np.arange(5, dtype=np.int32)[None, :]
        k_swa[..., :5, :] = t((2, 2, 2, 5, 4), ml_dtypes.bfloat16)
        v_swa[..., :5, :] = t((2, 2, 2, 5, 4), ml_dtypes.bfloat16)
        last_f_rnn = t((2, 16), np.float32)
        dspark = (k_swa, v_swa, pos_swa, last_f_rnn)
        snap = BoundarySnapshot(swa_state=None, conv_state=None, dspark_state=dspark, boundary_tokens=5)
        out = decompress_boundary_snapshot(compress_boundary_snapshot(snap))
        o = out.dspark_state
        for i in range(3):
            assert np.array_equal(o[i], dspark[i]), f"dspark tensor {i} not bit-exact"
        assert np.array_equal(o[3], last_f_rnn)

    def test_legacy_7_tensor_dspark_roundtrip_bit_exact(self):
        rng = np.random.default_rng(11)

        def t(shape, dtype):
            return rng.standard_normal(shape).astype(dtype)

        k_swa = np.zeros((2, 2, 2, 8, 4), dtype=ml_dtypes.bfloat16)
        v_swa = np.zeros_like(k_swa)
        pos_swa = np.full((2, 8), -1, dtype=np.int32)
        pos_swa[:, :5] = np.arange(5, dtype=np.int32)[None, :]
        k_swa[..., :5, :] = t((2, 2, 2, 5, 4), ml_dtypes.bfloat16)
        v_swa[..., :5, :] = t((2, 2, 2, 5, 4), ml_dtypes.bfloat16)

        k_glob = np.zeros((2, 2, 2, 16, 4), dtype=ml_dtypes.bfloat16)
        v_glob = np.zeros_like(k_glob)
        pos_glob = np.full((2, 16), -1, dtype=np.int32)
        pos_glob[:, :5] = np.arange(5, dtype=np.int32)[None, :]
        k_glob[..., :5, :] = t((2, 2, 2, 5, 4), ml_dtypes.bfloat16)
        v_glob[..., :5, :] = t((2, 2, 2, 5, 4), ml_dtypes.bfloat16)
        last_f_rnn = t((2, 16), np.float32)
        dspark = (k_swa, v_swa, pos_swa, k_glob, v_glob, pos_glob, last_f_rnn)
        snap = BoundarySnapshot(swa_state=None, conv_state=None, dspark_state=dspark, boundary_tokens=5)
        out = decompress_boundary_snapshot(compress_boundary_snapshot(snap))
        o = out.dspark_state
        for i in range(7):
            assert np.array_equal(o[i], dspark[i]), f"dspark tensor {i} not bit-exact"


def test_gguf_layer_required_tables_cover_moe_attention():
    assert "ffn_gate_up_exps.weight" in _REQUIRED_LAYER_TENSORS
    assert "ffn_down_exps.weight" in _REQUIRED_LAYER_TENSORS
    assert "attn_output.weight" in _REQUIRED_LAYER_TENSORS
    assert "attn_norm.weight" in _SWA_LAYER_TENSORS
    assert "ffn_gate_inp.weight" in _REQUIRED_LAYER_TENSORS
    assert "attn_q_inp_norm.weight" in _GLOBAL_LAYER_TENSORS
