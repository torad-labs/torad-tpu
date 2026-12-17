"""An offline, reduced-width Mini checkpoint with the release's physical layer layout."""

import json
import struct

import jax
import ml_dtypes
import numpy as np
import pytest

from torad_tpu.models.inkling2_mini.loader import MiniCheckpoint


def _checkpoint(path, *, omit=None, bad_scale=False):
    text = {
        "model_type": "inkling2_loop_text",
        "hidden_size": 64,
        "intermediate_size": 32,
        "n_routed_experts": 2,
        "num_hidden_layers": 24,
        "loop_config": {
            "core_start": 6,
            "core_end": 18,
            "num_passes": 3,
            "gate_rank": 64,
            "is_varloop": False,
        },
    }
    (path / "config.json").write_text(
        json.dumps({"model_type": "inkling2_loop", "text_config": text})
    )
    nv = {
        "weight_transform": "nvfp4_nearest",
        "weight_scale_format": "amax_denominator",
        "output_dtype": "uint8",
        "weight_block_shape": [1, 16],
        "tensors": [],
    }
    # The official config says 32x32, but the stored scales are per row, per 32 inputs.
    mx = {
        "weight_transform": "mxfp8_nearest",
        "output_dtype": "float8_e4m3fn",
        "weight_block_shape": [32, 32],
        "tensors": [],
    }
    dense = {
        "weight_transform": "cast",
        "output_dtype": "bfloat16",
        "tensors": ["model.llm.layers.6.controllers.attn.down_weight"],
    }
    queries = {
        "weight_transform": "cast",
        "output_dtype": "float32",
        "tensors": ["model.llm.middle_cycle_cross_pass_queries"],
    }
    header, data = {}, bytearray()

    def add(name, dtype, array):
        if name == omit:
            return
        start = len(data)
        data.extend(array.tobytes())
        header[name] = {"dtype": dtype, "shape": array.shape, "data_offsets": [start, len(data)]}

    for layer in range(24):
        nvfp4 = layer < 20
        for part, width in (("w13", 64), ("w2", 32)):
            name = f"model.llm.layers.{layer}.mlp.experts.{part}_weight"
            (nv if nvfp4 else mx)["tensors"].append(name)
            codes = np.zeros((2, 64, width // 2 if nvfp4 else width), np.uint8)
            # Distinguish experts, gate/up row order, nibble order, and negative values.
            codes[1, 0::2] = 0xB2 if nvfp4 else 0x38
            codes[1, 1::2] = 0x74 if nvfp4 else 0xC0
            scales = np.full((2, 64, width // (16 if nvfp4 else 32)), 0x38 if nvfp4 else 127, np.uint8)
            scales[1, :, -1] = 0x40 if nvfp4 else 126
            if layer == 23 and part == "w13":
                codes[0, :2] = 0x30  # 0.5 stays finite even with a mistaken 2**128 multiplier.
                scales[0, :2] = [[0, 255], [254, 127]]
            add(name, "U8" if nvfp4 else "F8_E4M3", codes)
            if bad_scale and layer == 20:
                scales = scales[:, ::32]
            add(name + "_scale", "F8_E4M3" if nvfp4 else "U8", scales)
            if nvfp4:
                add(name + "_amax", "F32", np.array([1, 6], np.float32))
                add(name + "_outer_scale_denominator", "F32", np.array([4], np.float32))

    add(dense["tensors"][0], "BF16", np.full((64, 128), 1.5, ml_dtypes.bfloat16))
    add(queries["tensors"][0], "F32", np.full((24, 64), 1.0001, np.float32))
    add("model.visual.patch_embed.weight", "BF16", np.ones(16, ml_dtypes.bfloat16))
    groups = {"model": {"parameter_groups": [nv, mx, dense, queries]}}
    (path / "hf_quant_config.json").write_text(json.dumps(groups))
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    shard = "model-00001-of-00001.safetensors"
    (path / shard).write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(header, shard)}))
    return header, data


def test_device_load_preserves_all_text_planes_without_requantizing(tmp_path):
    header, data = _checkpoint(tmp_path)
    checkpoint = MiniCheckpoint(tmp_path)
    weights = checkpoint.load(device=jax.devices("cpu")[0])
    assert set(weights) == {k for k in header if k.startswith("model.llm.")}
    assert len(weights) == 20 * 8 + 4 * 4 + 2
    for name, tensor in weights.items():
        src = header[name]
        lo, hi = src["data_offsets"]
        assert isinstance(tensor, jax.Array)
        assert tensor.shape == src["shape"]
        assert np.asarray(tensor).tobytes() == data[lo:hi], name
    assert weights["model.llm.layers.6.controllers.attn.down_weight"].dtype == ml_dtypes.bfloat16
    assert weights["model.llm.middle_cycle_cross_pass_queries"].dtype == np.float32


def test_expert_slice_decodes_both_sides_of_the_precision_boundary(tmp_path):
    _checkpoint(tmp_path)
    checkpoint = MiniCheckpoint(tmp_path)
    nv = checkpoint.read_expert(layer=19, expert=1)
    assert nv.gate.shape == nv.up.shape == (32, 64)
    assert nv.down.shape == (64, 32)
    np.testing.assert_array_equal(nv.gate[0, [0, 1, 48, 49]], [1.5, -2.25, 3.0, -4.5])
    np.testing.assert_array_equal(nv.up[0, :2], [3.0, 9.0])
    np.testing.assert_array_equal(nv.down[1, -2:], [6.0, 18.0])
    mx = checkpoint.read_expert(layer=20, expert=1)
    np.testing.assert_array_equal(mx.gate[0, [0, 32]], [1.0, 0.5])
    np.testing.assert_array_equal(mx.up[0, [0, 32]], [-2.0, -1.0])
    np.testing.assert_array_equal(mx.down[:2, 0], [0.5, -1.0])
    assert not checkpoint.read_expert(layer=19, expert=0).gate.any()
    with pytest.raises(IndexError):
        checkpoint.read_expert(layer=0, expert=2)


def test_read_expert_mxfp8_valid_endpoints_and_reserved_scale(tmp_path):
    _checkpoint(tmp_path)
    mx = MiniCheckpoint(tmp_path).read_expert(layer=23, expert=0)
    np.testing.assert_array_equal(mx.gate[0, :32], 2.0**-128)
    np.testing.assert_array_equal(mx.up[0, :32], 2.0**126)
    np.testing.assert_array_equal(mx.up[0, 32:], 0.5)
    np.testing.assert_array_equal(mx.gate[0, 32:], np.nan)


@pytest.mark.parametrize("layer", [19, 20])
def test_routed_matrix_products_match_independent_expert_read(tmp_path, layer):
    from torad_tpu.models.inkling2_mini.inference import _expert_linear

    _checkpoint(tmp_path)
    checkpoint = MiniCheckpoint(tmp_path)
    prefix = f"model.llm.layers.{layer}."
    w = {k.removeprefix(prefix): v for k, v in checkpoint.load().items() if k.startswith(prefix)}
    gate, up, down = checkpoint.read_expert(layer, 1)
    x = np.arange(64, dtype=np.float32) % 5
    y = _expert_linear(x, w, "w13", 1)
    np.testing.assert_array_equal(y[::2], gate @ x)
    np.testing.assert_array_equal(y[1::2], up @ x)
    np.testing.assert_array_equal(_expert_linear(x[:32], w, "w2", 1), down @ x[:32])


@pytest.mark.parametrize("missing", [
    "model.llm.layers.19.mlp.experts.w13_weight_outer_scale_denominator",
    "model.llm.layers.20.mlp.experts.w2_weight_scale",
    "model.llm.layers.6.controllers.attn.down_weight",
])
def test_incomplete_checkpoint_identifies_missing_tensor(tmp_path, missing):
    _checkpoint(tmp_path, omit=missing)
    with pytest.raises(ValueError, match=missing):
        MiniCheckpoint(tmp_path)


def test_rejects_wrong_physical_scale_layout(tmp_path):
    _checkpoint(tmp_path, bad_scale=True)
    with pytest.raises(ValueError, match="w13_weight_scale"):
        MiniCheckpoint(tmp_path)
