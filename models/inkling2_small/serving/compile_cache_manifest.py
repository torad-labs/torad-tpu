"""Audit serving executable shapes without importing JAX or touching TPU buffers.

A manifest records which shapes were warmed, not the executables themselves. Restore
it alongside the persistent XLA cache from the same build.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
import zlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal


_MANIFEST_VERSION = 1
_ProgramKind = Literal["prefill", "prefill_commit", "plain_decode", "dspark_decode"]
_Tier = Literal["essential", "background", "ad_hoc"]


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _crc32(payload: dict[str, Any]) -> str:
    return f"{zlib.crc32(_canonical_json(payload)):08x}"


@dataclass(frozen=True)
class ABIEnvironmentSpec:
    jax_version: str
    num_chips: int
    global_kv_mode: str
    ici_wire_mode: str
    shard_post_conv: bool
    draft_depth: int
    max_pages_per_seq: int
    libtpu_flags_sha256: str

    def abi_digest(self) -> str:
        return _sha256(asdict(self))


@dataclass(frozen=True)
class XLAShapeDescriptor:
    program_kind: _ProgramKind
    batch_bucket: int
    q_len: int
    page_bucket: int
    logits_mode: str = "all"
    use_padded_prefill: bool = True
    stochastic_mode: str = "greedy"
    adaptive_verify: bool = False
    shared_prefix: bool = False
    tier: _Tier = "essential"

    def _mode_key(self) -> tuple:
        return (
            self.program_kind, self.logits_mode, self.use_padded_prefill,
            self.stochastic_mode, self.adaptive_verify, self.shared_prefix,
        )

    def _size_key(self) -> tuple[int, int, int]:
        return self.batch_bucket, self.q_len, self.page_bucket

    def _digest(self, abi_digest: str) -> str:
        # Tier is warmup scheduling metadata, not part of the executable ABI.
        return _sha256((abi_digest, self._mode_key(), self._size_key()))

    def shape_digest(self, abi: ABIEnvironmentSpec) -> str:
        return self._digest(abi.abi_digest())


def build_expected_serving_shape_matrix(
    abi: ABIEnvironmentSpec,
    *,
    prefill_chunks: Sequence[int] = (16, 64, 256, 512, 1024, 2048),
    batch_buckets: Sequence[int] = (1, 2, 4, 8, 12, 16, 24, 32),
    essential_batches: Sequence[int] = (1, 2, 4),
) -> tuple[XLAShapeDescriptor, ...]:
    """Describe the two planned warmup tiers, not every runtime mode combination.

    Match the engine's single page width, solo/coalesced prefill paths, and
    default speculative verification policy. Positive draft depth denotes
    DSpark here; pass an explicit matrix for other enabled-path policies.
    """
    batches = sorted(set(batch_buckets))
    essential = set(essential_batches)
    pages = abi.max_pages_per_seq
    has_draft = abi.draft_depth > 0
    shapes: list[XLAShapeDescriptor] = []

    def add_prefill(batch: int, q: int, tier: _Tier) -> None:
        shapes.append(XLAShapeDescriptor("prefill", batch, q, pages, logits_mode="last", tier=tier))
        if batch == 1 and q in (512, 2048):
            shapes.append(XLAShapeDescriptor("prefill", batch, q, pages, logits_mode="none", tier=tier))
        if has_draft:
            # The tap commit consumes a token mask, not a page table.
            shapes.append(XLAShapeDescriptor("prefill_commit", batch, q, 0, logits_mode="none", tier=tier))

    for q in sorted(set(prefill_chunks)):
        if 1 in batches:
            tier: _Tier = "essential" if 1 in essential and q in (256, 512, 2048) else "background"
            add_prefill(1, q, tier)
        # Coalesced prefill uses a static batch of four and only the short buckets.
        if 4 in batches and q in (256, 512):
            add_prefill(4, q, "background")

    kind: _ProgramKind = "dspark_decode" if has_draft else "plain_decode"
    for batch in batches:
        base = XLAShapeDescriptor(
            kind, batch, abi.draft_depth + 1 if has_draft else 1, pages,
            stochastic_mode="full_vocab", adaptive_verify=has_draft and batch >= 4,
            tier="essential" if batch in essential else "background",
        )
        shapes.append(base)
        secondary = replace(base, tier="background")
        if batch == 1:
            shapes.append(replace(secondary, stochastic_mode="greedy"))
            if has_draft:
                shapes.append(replace(base, program_kind="plain_decode", q_len=1))
        else:
            shapes.append(replace(secondary, shared_prefix=True))
        if batch == 1 or batch >= 8:
            shapes.append(replace(secondary, stochastic_mode="top_p"))

    return tuple(shapes)


@dataclass(frozen=True)
class ShapeDispatchCheck:
    is_warm: bool
    tier: str | None
    shape_digest: str
    fallback_suggestion: XLAShapeDescriptor | None


def _padding_cost(shape: XLAShapeDescriptor) -> tuple[int, int, int, int]:
    batch, q, pages = shape._size_key()
    return batch * q * max(1, pages), batch, q, pages


class WarmupCoverageAuditorV3:
    """Keep track of compiled shapes shared by background warmup and dispatch."""

    def __init__(
        self,
        abi: ABIEnvironmentSpec,
        expected_shapes: Sequence[XLAShapeDescriptor] | None = None,
    ):
        self._abi_digest = abi.abi_digest()
        if expected_shapes is None:
            expected_shapes = build_expected_serving_shape_matrix(abi)
        self._expected = {shape._digest(self._abi_digest): shape for shape in expected_shapes}
        self._warm: dict[str, tuple[XLAShapeDescriptor, float]] = {}
        self._warm_dispatch_hits = 0
        self._unexpected_compile_misses = 0
        self._fallback_rescues_suggested = 0
        self._lock = threading.Lock()

    def _classify(self, digest: str, shape: XLAShapeDescriptor) -> XLAShapeDescriptor:
        expected = self._expected.get(digest)
        return expected if expected is not None else replace(shape, tier="ad_hoc")

    def mark_warm(self, shape: XLAShapeDescriptor, *, compile_ms: float = 0.0) -> str:
        if not math.isfinite(compile_ms) or compile_ms < 0:
            raise ValueError("compile_ms must be finite and nonnegative")
        digest = shape._digest(self._abi_digest)
        classified = self._classify(digest, shape)
        with self._lock:
            previous = self._warm.get(digest)
            elapsed = compile_ms if previous is None else previous[1] + compile_ms
            self._warm[digest] = (classified, float(elapsed))
        return digest

    def check_before_dispatch(self, shape: XLAShapeDescriptor) -> ShapeDispatchCheck:
        digest = shape._digest(self._abi_digest)
        with self._lock:
            warm = self._warm.get(digest)
            if warm is not None:
                self._warm_dispatch_hits += 1
                return ShapeDispatchCheck(True, warm[0].tier, digest, None)

            self._unexpected_compile_misses += 1
            expected = self._expected.get(digest)
            mode = shape._mode_key()
            candidate = min(
                (
                    other for other, _ in self._warm.values()
                    if other._mode_key() == mode
                    and other.batch_bucket >= shape.batch_bucket
                    and other.q_len >= shape.q_len
                    and other.page_bucket >= shape.page_bucket
                ),
                key=_padding_cost,
                default=None,
            )
            if candidate is not None:
                self._fallback_rescues_suggested += 1
            return ShapeDispatchCheck(False, expected.tier if expected else None, digest, candidate)

    def coverage_report(self) -> dict[str, Any]:
        with self._lock:
            report: dict[str, Any] = {
                "warm_dispatch_hits": self._warm_dispatch_hits,
                "unexpected_compile_misses": self._unexpected_compile_misses,
                "fallback_rescues_suggested": self._fallback_rescues_suggested,
                "total_compile_ms": sum(ms for _, ms in self._warm.values()),
            }
            for tier in ("essential", "background"):
                keys = [digest for digest, shape in self._expected.items() if shape.tier == tier]
                warm = sum(digest in self._warm for digest in keys)
                report[f"{tier}_total"] = len(keys)
                report[f"{tier}_warm"] = warm
                report[f"{tier}_coverage_ratio"] = warm / len(keys) if keys else 1.0
            return report

    def save_manifest(self, path: Path | str) -> dict[str, Any]:
        target = Path(path)
        with self._lock:
            warm = sorted(self._warm.items())
        manifest = {
            "schema_version": _MANIFEST_VERSION,
            "abi_digest": self._abi_digest,
            "shapes": [
                {"shape_digest": digest, "shape": asdict(shape), "compile_ms": ms}
                for digest, (shape, ms) in warm
            ],
        }
        manifest["crc32"] = _crc32(manifest)
        contents = _canonical_json(manifest) + b"\n"
        temp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
                temp = Path(out.name)
                out.write(contents)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temp, target)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        return manifest

    def load_and_reconcile_manifest(self, path: Path | str) -> dict[str, Any]:
        """Restore new keys atomically in memory after validating the entire file."""
        report = {"crc_valid": False, "abi_matched": False, "restored_shapes": 0}
        try:
            manifest = json.loads(Path(path).read_bytes())
            if not isinstance(manifest, dict) or manifest.pop("crc32", None) != _crc32(manifest):
                return report
        except (OSError, ValueError, RecursionError):
            return report
        report["crc_valid"] = True
        report["abi_matched"] = manifest.get("abi_digest") == self._abi_digest
        if not report["abi_matched"] or manifest.get("schema_version") != _MANIFEST_VERSION:
            return report

        entries = manifest.get("shapes")
        if not isinstance(entries, list):
            return report
        restored = {}
        try:
            for entry in entries:
                digest = entry["shape_digest"]
                shape = XLAShapeDescriptor(**entry["shape"])
                ms = entry["compile_ms"]
                if (
                    not _valid_manifest_shape(shape)
                    or type(ms) not in (int, float) or not math.isfinite(ms) or ms < 0
                    or shape._digest(self._abi_digest) != digest or digest in restored
                ):
                    return report
                restored[digest] = (self._classify(digest, shape), float(ms))
        except (KeyError, TypeError, OverflowError):
            return report
        with self._lock:
            new = {digest: entry for digest, entry in restored.items() if digest not in self._warm}
            self._warm.update(new)
            report["restored_shapes"] = len(new)
        return report


def _valid_manifest_shape(shape: XLAShapeDescriptor) -> bool:
    return (
        shape.program_kind in ("prefill", "prefill_commit", "plain_decode", "dspark_decode")
        and type(shape.batch_bucket) is int and shape.batch_bucket > 0
        and type(shape.q_len) is int and shape.q_len > 0
        and type(shape.page_bucket) is int and shape.page_bucket >= 0
        and isinstance(shape.logits_mode, str) and isinstance(shape.stochastic_mode, str)
        and type(shape.use_padded_prefill) is bool
        and type(shape.adaptive_verify) is bool
        and type(shape.shared_prefix) is bool
        and shape.tier in ("essential", "background", "ad_hoc")
    )
