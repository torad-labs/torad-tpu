"""Read the original Inkling 2 Mini text checkpoint, without a TPU requantization.

The device tree uses source names and source row order. U8 and F8_E4M3 planes
are bytes, not signed INT4 or rounded floating-point values. In particular w13
still alternates gate and up rows. Only the optional single-expert reference
reader expands any quantized values.
"""

from __future__ import annotations

from itertools import groupby
from math import prod
from pathlib import Path
from typing import NamedTuple

import jax
import ml_dtypes
import numpy as np

from torad_tpu.models.inkling2_small.loader.safetensors_stream_loader import (
    _E2M1_NP,
    _E4M3_NP,
    SafetensorsRepoIndex,
    SafetensorsTensorEntry,
    _fetch_tensor_batch,
    _read_src_bytes,
    parse_safetensors_repo_index,
)

OFFICIAL_SOURCE = "thinkingmachines/Inkling-2-Mini@ed40e7da625f594fc9c4990f5f66be24873c22d7"
_PREFIX = "model.llm."
_STORAGE = {"U8": np.uint8, "F8_E4M3": np.uint8, "BF16": ml_dtypes.bfloat16, "F32": np.float32}


class Expert(NamedTuple):
    gate: np.ndarray
    up: np.ndarray
    down: np.ndarray


def _expert_name(layer: int, projection: str) -> str:
    return f"{_PREFIX}layers.{layer}.mlp.experts.{projection}_weight"


def _text_inventory(repo: SafetensorsRepoIndex) -> dict[str, SafetensorsTensorEntry]:
    cfg = repo.config.get("text_config", {})
    loop = cfg.get("loop_config", {})
    if (cfg.get("model_type") != "inkling2_loop_text" or cfg.get("num_hidden_layers") != 24
            or (loop.get("core_start"), loop.get("core_end"), loop.get("num_passes")) != (6, 18, 3)
            or loop.get("is_varloop")):
        raise ValueError("Expected the fixed three-pass Inkling 2 Mini text checkpoint")

    tensors = {k: t for k, t in repo.tensors.items() if k.startswith(_PREFIX)}

    def require(name: str, dtype: str, shape: tuple[int, ...] | None = None) -> None:
        entry = tensors.get(name)
        if entry is None:
            raise ValueError(f"Missing Mini tensor: {name}")
        if entry.dtype != dtype or (shape is not None and entry.shape != shape):
            raise ValueError(f"{name}: expected {dtype} {shape}, got {entry.dtype} {entry.shape}")
        if prod(entry.shape) * np.dtype(_STORAGE[dtype]).itemsize != entry.nbytes:
            raise ValueError(f"{name}: byte length disagrees with tensor shape")

    # The quantization file also names the non-quantized tensors, including
    # the F32 cross-pass queries. The top-level BF16 setting is not a cast.
    for name, group in repo.quant_groups.items():
        if name.startswith(_PREFIX) and group["weight_transform"] == "cast":
            require(name, {"float32": "F32", "bfloat16": "BF16"}[group["output_dtype"]])

    experts = cfg["n_routed_experts"]
    d, i = cfg["hidden_size"], cfg["intermediate_size"]
    for layer in range(24):
        nv = layer < 20
        scheme = "nvfp4_nearest" if nv else "mxfp8_nearest"
        for projection, rows, cols in (("w13", 2 * i, d), ("w2", d, i)):
            name = _expert_name(layer, projection)
            group = repo.quant_groups.get(name, {})
            if group.get("weight_transform") != scheme:
                raise ValueError(f"{name}: expected {scheme} in hf_quant_config.json")
            require(name, "U8" if nv else "F8_E4M3", (experts, rows, cols // 2 if nv else cols))
            # MXFP8 declares a 32x32 block but ships an independent scale
            # for each row of 32 input channels. Use the physical plane.
            require(name + "_scale", "F8_E4M3" if nv else "U8", (experts, rows, cols // (16 if nv else 32)))
            if nv:
                if group.get("weight_scale_format") != "amax_denominator":
                    raise ValueError(f"{name}: expected NVFP4 amax_denominator scaling")
                require(name + "_amax", "F32", (experts,))
                require(name + "_outer_scale_denominator", "F32", (1,))
    return tensors


class MiniCheckpoint:
    """Open a pinned Hub release or a local directory. Opening reads metadata only."""

    def __init__(self, source: str | Path = OFFICIAL_SOURCE):
        self.index = parse_safetensors_repo_index(str(source))
        self.tensors = _text_inventory(self.index)
        self.config = self.index.config["text_config"]

    def load(self, device: jax.Device | None = None) -> dict[str, jax.Array]:
        """Stream all text weights onto one JAX device; do not load vision or MTP."""
        # Group nearby small tensors for range reads. A large bank is still
        # fetched just once, and transfer completes before the next batch.
        ordered = sorted(self.tensors.values(), key=lambda t: (t.shard_file, t.abs_offset))
        weights = {}
        for _, batch in groupby(ordered, key=lambda t: (t.shard_file, t.abs_offset // (64 << 20))):
            raw = _fetch_tensor_batch(self.index, [t.name for t in batch])
            for name, buf in raw.items():
                t = self.tensors[name]
                array = np.frombuffer(buf, dtype=_STORAGE[t.dtype]).reshape(t.shape)
                weights[name] = jax.device_put(array, device).block_until_ready()
        return weights

    def load_tp4(self, mesh: jax.sharding.Mesh):
        """Stream all text weights directly onto a 4-chip ('tp',) mesh (TP=4 attention/unembed, EP=4 MoE)."""
        from torad_tpu.models.inkling2_mini.sharding import load_mini_tp4_from_index

        return load_mini_tp4_from_index(self.index, self.tensors, mesh)

    def load_dspark_tp4(
        self,
        mesh: jax.sharding.Mesh,
        *,
        mtp_source: str | Path | None = None,
        unembed: np.ndarray | jax.Array | None = None,
        cache_path: Path | None = None,
    ):
        """Load official 3-layer `mtp.safetensors` DSpark drafter onto a 4-chip ('tp',) mesh."""
        from torad_tpu.models.inkling2_mini.dspark_mtp import (
            load_mini_dspark_tp4,
            resolve_mini_mtp_source,
        )

        src = resolve_mini_mtp_source(
            "auto" if mtp_source is None else mtp_source,
            base_source=self.index.base_source,
            is_url=self.index.is_url,
        )
        if unembed is None:
            t = self.tensors["model.llm.unembed.weight"]
            raw = _fetch_tensor_batch(self.index, [t.name])[t.name]
            unembed = np.frombuffer(raw, dtype=_STORAGE[t.dtype]).reshape(t.shape)
        return load_mini_dspark_tp4(src, unembed, mesh, cache_path=cache_path)

    def read_expert(self, layer: int, expert: int) -> Expert:
        """Read just one expert's byte ranges as a float32 reference, not a device load."""
        if not 0 <= layer < self.config["num_hidden_layers"] or not 0 <= expert < self.config["n_routed_experts"]:
            raise IndexError(f"Invalid layer {layer} or expert {expert}")

        def read(name: str) -> np.ndarray:
            t = self.tensors[name]
            # Outer denominators are shared across all experts of one bank.
            row = 0 if name.endswith("_outer_scale_denominator") else expert
            stride = t.nbytes // t.shape[0]
            data = _read_src_bytes(self.index.base_source, self.index.is_url, t.shard_file,
                                   t.abs_offset + row * stride, stride)
            return np.frombuffer(data, dtype=_STORAGE[t.dtype]).reshape(t.shape[1:])

        def decode(name: str) -> np.ndarray:
            codes, scales = read(name), read(name + "_scale")
            if self.tensors[name].dtype == "U8":
                # Source NVFP4 is low-even, unlike QGRE's high-even baked TQ4.
                values = np.empty((codes.shape[0], codes.shape[1] * 2), dtype=np.float32)
                values[:, 0::2] = _E2M1_NP[codes & 15]
                values[:, 1::2] = _E2M1_NP[codes >> 4]
                values.reshape(*scales.shape, 16)[:] *= _E4M3_NP[scales, None]
                values *= read(name + "_amax") / read(name + "_outer_scale_denominator")
            else:
                values = _E4M3_NP[codes]
                blocks = values.reshape(*scales.shape, 32)
                # UE8M0 reserves 0xff for NaN, not an exponent of +128.
                blocks *= scales.view(ml_dtypes.float8_e8m0fnu).astype(np.float32)[..., None]
            return values

        w13 = decode(_expert_name(layer, "w13"))
        return Expert(w13[0::2], w13[1::2], decode(_expert_name(layer, "w2")))
