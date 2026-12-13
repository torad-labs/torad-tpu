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

from torad_tpu.cache.paging.chunks import DEFAULT_PAGE_SIZE, PADDED_PREFILL_BUCKETS
from torad_tpu.config.speculation import parse_batch_draft_depths, resolve_draft_k_for_batch
from torad_tpu.engine.compilation.shapes import (
    ESSENTIAL_DECODE_BUCKETS,
    WARMUP_DECODE_BUCKETS,
    build_tiered_warmup_plan,
)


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
    batch_draft_depths_spec: str = ""
    has_vision: bool = False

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
    has_vision: bool = False

    def _mode_key(self) -> tuple:
        base = (
            self.program_kind, self.logits_mode, self.use_padded_prefill,
            self.stochastic_mode, self.adaptive_verify, self.shared_prefix,
        )
        return base + ("vision",) if self.has_vision else base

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
    prefill_chunks: Sequence[int] = PADDED_PREFILL_BUCKETS,
    batch_buckets: Sequence[int] = WARMUP_DECODE_BUCKETS,
    essential_batches: Sequence[int] | None = None,
) -> tuple[XLAShapeDescriptor, ...]:
    """Describe the two planned warmup tiers, not every runtime mode combination.

    Match the engine's single page width, solo/coalesced prefill paths, and
    default speculative verification policy. Positive draft depth denotes
    DSpark here; pass an explicit matrix for other enabled-path policies.
    """
    pages = abi.max_pages_per_seq
    has_draft = abi.draft_depth > 0
    adaptive_table = (
        parse_batch_draft_depths(abi.batch_draft_depths_spec, max_draft_depth=abi.draft_depth)
        if (has_draft and abi.batch_draft_depths_spec)
        else None
    )
    eff_essential_batches = (
        tuple(essential_batches) if essential_batches is not None else ESSENTIAL_DECODE_BUCKETS
    )
    plan = build_tiered_warmup_plan(
        prefill_chunks=tuple(prefill_chunks),
        decode_batches=tuple(batch_buckets),
        essential_decode_batches=(tuple(essential_batches) if essential_batches is not None else None),
        max_context=pages * DEFAULT_PAGE_SIZE,
        include_vision=abi.has_vision,
    )
    shapes: list[XLAShapeDescriptor] = []
    commits: set[tuple[int, int]] = set()
    for tier, planned in (("essential", plan.essential), ("background", plan.secondary)):
        for prefill in planned.prefill:
            b, q = prefill.batch_size, prefill.q_len
            if b not in batch_buckets or q not in prefill_chunks:
                continue
            prefill_tier = tier if b in eff_essential_batches else "background"
            shapes.append(XLAShapeDescriptor(
                "prefill", b, q, pages, logits_mode=prefill.logits_mode,
                tier=prefill_tier, has_vision=prefill.has_vision,
            ))
            if has_draft and (b, q) not in commits:
                commits.add((b, q))
                shapes.append(XLAShapeDescriptor(
                    "prefill_commit", b, q, 0, logits_mode="none", tier=prefill_tier,
                ))
        for decode in planned.decode:
            if decode.plain and not has_draft:
                continue  # The full-vocab B=1 executable is already plain.
            fused = has_draft and not decode.plain
            if fused:
                dk_b = (
                    resolve_draft_k_for_batch(
                        decode.batch_size,
                        max_draft_depth=abi.draft_depth,
                        batch_draft_depths=adaptive_table,
                    )
                    if adaptive_table is not None
                    else abi.draft_depth
                )
                q_dec = dk_b + 1
            else:
                q_dec = 1
            shapes.append(XLAShapeDescriptor(
                "dspark_decode" if fused else "plain_decode", decode.batch_size,
                q_dec, pages,
                stochastic_mode=decode.stochastic_mode, adaptive_verify=False,
                shared_prefix=decode.shared_prefix, tier=tier,
            ))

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

    def record_live_lookup(self, *, hit: bool) -> None:
        """Count actual executable reuse and cold compilations independently of restored metadata."""
        with self._lock:
            if hit:
                self._warm_dispatch_hits += 1
            else:
                self._unexpected_compile_misses += 1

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
