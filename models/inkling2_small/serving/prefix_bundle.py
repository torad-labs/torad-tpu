"""Content-Addressed, SHA-256-Verified Persisted Shared-Prefix KV Bundle for Inkling 2 Small on TPU v5p-8.

Ported from `torad-llama.cpp/docs/torad/research/inkling-2-small/19-prefix-kv-artifact.md` onto
Inkling 2 Small's 4-chip TPU `v5p-8` serving stack (`KVSessionManager` + `RadixPrefixCache`).

Why this exists:
  In 291K Claude Code serving over a pinned repo/corpus prefix `[0, P)`, prefilling the shared
  prefix after a cold boot, spot preemption, or box restart dominates total serving time (14 of
  every 15 minutes measured on 4x RTX PRO 6000). Because only 8 of Inkling 2 Small's 48 layers
  are global attention (`[5, 11, 17, 23, 29, 35, 41, 47]`) while the other 40 are bounded
  sliding-window attention (`window = 1024`, zero relative bias beyond extent 1024), the entire
  reusable post-prefill state for `[0, P)` collapses to ~17% of naive full-KV storage:

Exact 4-Part Bundle Layout on Disk (`<bundle_dir>/`):
  - **Part G (`chip_{c}/part_g.safetensors`)**:
      ONLY the 8 global layers `[5, 11, 17, 23, 29, 35, 41, 47]` for `[0, P)`:
        * `kv_format == "int8"`:      `k_i8`, `v_i8`, `k_scales`, `v_scales` (`n_rot_k=0, n_rot_v=0`)
        * `kv_format == "fwht_int4"`: `k_i4`, `v_i4`, `k_scales`, `v_scales`
          (Walsh-Hadamard rotated-on-store with `hadamard_n_rot_k=128, hadamard_n_rot_v=128`).
  - **Part W (`chip_{c}/part_w.safetensors`)**:
      Fixed O(1) trailing `min(P, 1024)` SWA window (`SWA_RING_PAGES = 9` pages/layer) for all
      40 local SWA layers (~24.33 MB/chip regardless of `P`!).
  - **Part C (`chip_{c}/part_c.safetensors`)**:
      48 layers x 3-tap short-conv (`sconv`) tails (`k_sconv`, `v_sconv`, `attn_sconv`, `mlp_sconv`)
      in `bfloat16` (~2.80 MB/chip).
  - **Part M (`bundle_manifest.json`)**:
      `format_version`, `bundle_sha256`, `prefix_len` (`P`), `token_ids_sha256`, `model_revision`,
      `pack_recipe`, `tokenizer_sha256`, `template_sha256`, `kv_format`, rotation parameters
      (`n_rot_k`, `n_rot_v`, `hadamard_n_rot_k`, `hadamard_n_rot_v`, `rotated_on_store`),
      `num_chips`, geometry, clip thresholds, and per-part `sha256` + byte sizes.

Strict Pinning Rule (doc 19 §4):
  `load_prefix_bundle(..., expected_pin=BundlePin(...))` verifies EVERY pin AND every part's
  exact byte length and SHA-256 digest. Any mismatch or corruption raises `BundleMismatchError`
  or `BundleIntegrityError` loudly so the caller safely falls back to prefill — NEVER silently
  approximates.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as safetensors_save_file

try:
    import ml_dtypes

    _BF16_DTYPE = np.dtype(ml_dtypes.bfloat16)
except Exception:
    import jax.numpy as jnp

    _BF16_DTYPE = np.dtype(jnp.bfloat16)

from models.inkling2_small.ref.kv_fwht_int4_attention import _sylvester_hadamard_sign_np
from models.inkling2_small.ref.kv_int8_attention import (
    BF16_KV_BYTES_PER_HEAD_TOKEN,
    INT8_KV_BYTES_PER_HEAD_TOKEN,
)
from models.inkling2_small.serving.kv_session_manager import (
    DEFAULT_PCIE_GB_S_PER_CHIP,
    INT4_KV_BYTES_PER_HEAD_TOKEN,
    PAGE_SIZE,
    ROOT_PREFIX_HASH,
    SCONV_TAPS,
    SWA_RING_PAGES,
    ConvStateBundle,
    GlobalPageSnapshot,
    KVSession,
    KVSessionManager,
    LocalRingSnapshot,
    SessionStatus,
    dequantize_kv_int4_np,
    hash_full_blocks,
    quantize_kv_int4_np,
)
from models.inkling2_small.spec import (
    GLOBAL_LAYER_IDS,
    HEAD_DIM,
    HIDDEN_SIZE,
    KV_HEADS_PER_CHIP,
    LOCAL_LAYER_IDS,
    NUM_LAYERS,
    QK_L2_CLIP_THRESHOLD,
    REL_L2_CLIP_THRESHOLD,
    SLIDING_WINDOW_SIZE,
    V5P_NUM_CHIPS,
)

# ---------------------------------------------------------------------------
# Constants & Errors
# ---------------------------------------------------------------------------
BUNDLE_FORMAT_VERSION = "inkling2_prefix_bundle_v1"
MANIFEST_FILENAME = "bundle_manifest.json"
DEFAULT_FWHT_N_ROT = HEAD_DIM  # 128 (matches attn_prep_fwht<128> & Pallas H_128)
KVFormat = Literal["int8", "fwht_int4"]
SUPPORTED_KV_FORMATS: tuple[KVFormat, ...] = ("int8", "fwht_int4")

DEFAULT_NVME_GB_S_CLUSTER = 12.0  # Local NVMe SSD aggregate read bandwidth on v5p-8 host
DEFAULT_R2_GB_S_CLUSTER = 2.5     # 20 Gbps object-store (R2/GCS) sustained pull on v5p-8 VM


class BundleError(RuntimeError):
    """Base error for persisted shared-prefix KV bundle operations."""


class BundleMismatchError(BundleError):
    """Raised when a bundle's pins, format, token provenance, or geometry disagree.

    Callers should catch `BundleError` and fall back to prefill (NEVER silently approximate).
    """


class BundleIntegrityError(BundleError):
    """Raised when a bundle manifest or shard file is missing, truncated, corrupted, or malformed."""


# ---------------------------------------------------------------------------
# Exact Sylvester FWHT-INT4 NumPy Helpers (matching ref/kv_fwht_int4_attention.py)
# ---------------------------------------------------------------------------
def fwht_rotate_np(x: np.ndarray, *, n_rot: int = DEFAULT_FWHT_N_ROT) -> np.ndarray:
    """Apply exact orthogonal Sylvester Walsh-Hadamard transform along the last axis.

    Uses block size `n_rot` (must be a positive power of 2 dividing `x.shape[-1]`).
    Because `H` is symmetric and involutory (`H @ H == I`), applying `fwht_rotate_np`
    twice recovers `x` up to FP32 rounding.
    """
    arr = np.asarray(x, dtype=np.float32)
    d = arr.shape[-1]
    if n_rot <= 0 or (n_rot & (n_rot - 1)) != 0:
        raise ValueError(f"n_rot must be a positive power of 2, got {n_rot}")
    if d % n_rot != 0:
        raise ValueError(f"Last dim {d} must be divisible by n_rot={n_rot}")
    h = (_sylvester_hadamard_sign_np(n_rot) / math.sqrt(float(n_rot))).astype(np.float32)
    if n_rot == d:
        return arr @ h
    blocks = arr.reshape(*arr.shape[:-1], d // n_rot, n_rot)
    return (blocks @ h).reshape(arr.shape)


def quantize_kv_fwht_int4_np(
    k: np.ndarray,
    v: np.ndarray,
    *,
    n_rot_k: int = DEFAULT_FWHT_N_ROT,
    n_rot_v: int = DEFAULT_FWHT_N_ROT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rotate K/V with orthogonal FWHT (`n_rot_k`, `n_rot_v`) and pack symmetric INT4 nibbles."""
    k_rot = fwht_rotate_np(k, n_rot=n_rot_k) if n_rot_k > 0 else np.asarray(k, dtype=np.float32)
    v_rot = fwht_rotate_np(v, n_rot=n_rot_v) if n_rot_v > 0 else np.asarray(v, dtype=np.float32)
    return quantize_kv_int4_np(k_rot, v_rot)


def dequantize_kv_fwht_int4_np(
    k_i4: np.ndarray,
    k_scales: np.ndarray,
    v_i4: np.ndarray,
    v_scales: np.ndarray,
    *,
    n_rot_k: int = DEFAULT_FWHT_N_ROT,
    n_rot_v: int = DEFAULT_FWHT_N_ROT,
) -> tuple[np.ndarray, np.ndarray]:
    """Unpack INT4 K/V and apply inverse orthogonal FWHT (`H == H^-1`) back to FP32."""
    k_rot, v_rot = dequantize_kv_int4_np(k_i4, k_scales, v_i4, v_scales)
    k_f32 = fwht_rotate_np(k_rot, n_rot=n_rot_k) if n_rot_k > 0 else k_rot
    v_f32 = fwht_rotate_np(v_rot, n_rot=n_rot_v) if n_rot_v > 0 else v_rot
    return k_f32, v_f32


# ---------------------------------------------------------------------------
# Hashing & Pinning Structures (Doc 19 §4)
# ---------------------------------------------------------------------------
def hash_prefix_token_ids(token_ids: Sequence[int] | np.ndarray) -> str:
    """Compute canonical SHA-256 hex digest of the exact little-endian int32 token stream `[0, P)`."""
    arr = np.asarray(token_ids, dtype="<i4").reshape(-1)
    h = hashlib.sha256()
    h.update(f"inkling2_tokens_i32_v1:{arr.shape[0]}:".encode("ascii"))
    h.update(arr.tobytes(order="C"))
    return h.hexdigest()


def _sha256_file(path: Path) -> tuple[str, int]:
    """Stream-compute `(sha256_hex, byte_size)` for a file on disk."""
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _default_rotation_for_format(kv_format: KVFormat) -> tuple[int, int]:
    if kv_format == "fwht_int4":
        return DEFAULT_FWHT_N_ROT, DEFAULT_FWHT_N_ROT
    if kv_format == "int8":
        return 0, 0
    raise ValueError(f"Unsupported kv_format={kv_format!r}; expected one of {SUPPORTED_KV_FORMATS}")


@dataclass(frozen=True)
class BundlePin:
    """Strict provenance & engine pin verified before restoring any shared-prefix bundle (doc 19 §4).

    Every non-None field MUST match the bundle manifest identically or `BundleMismatchError` is
    raised loudly. In production, `model_revision`, `pack_recipe`, `tokenizer_sha256`,
    `template_sha256`, `kv_format`, `n_rot_k`, `n_rot_v`, and `token_ids_sha256` are all pinned.
    """

    model_revision: str
    pack_recipe: str
    tokenizer_sha256: str
    template_sha256: str
    kv_format: KVFormat
    n_rot_k: int | None = None
    n_rot_v: int | None = None
    token_ids_sha256: str | None = None
    num_chips: int | None = None
    format_version: str = BUNDLE_FORMAT_VERSION
    qk_l2_clip_threshold: float = QK_L2_CLIP_THRESHOLD
    rel_l2_clip_threshold: float = REL_L2_CLIP_THRESHOLD

    def __post_init__(self) -> None:
        if self.kv_format not in SUPPORTED_KV_FORMATS:
            raise ValueError(
                f"Unsupported kv_format={self.kv_format!r}; expected one of {SUPPORTED_KV_FORMATS}"
            )
        default_k, default_v = _default_rotation_for_format(self.kv_format)
        if self.n_rot_k is None:
            object.__setattr__(self, "n_rot_k", default_k)
        if self.n_rot_v is None:
            object.__setattr__(self, "n_rot_v", default_v)

    @property
    def resolved_n_rot_k(self) -> int:
        assert self.n_rot_k is not None
        return int(self.n_rot_k)

    @property
    def resolved_n_rot_v(self) -> int:
        assert self.n_rot_v is not None
        return int(self.n_rot_v)

    @property
    def rotated_on_store(self) -> bool:
        return self.resolved_n_rot_k > 0 or self.resolved_n_rot_v > 0


@dataclass(frozen=True)
class BundlePartEntry:
    """Manifest integrity record for a single `.safetensors` part file."""

    chip: int
    part: Literal["G", "W", "C"]
    relpath: str
    sha256: str
    nbytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "chip": int(self.chip),
            "part": self.part,
            "relpath": self.relpath,
            "sha256": self.sha256,
            "nbytes": int(self.nbytes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BundlePartEntry:
        try:
            part = data["part"]
            if part not in ("G", "W", "C"):
                raise ValueError(f"Invalid part tag {part!r}")
            return cls(
                chip=int(data["chip"]),
                part=part,
                relpath=str(data["relpath"]),
                sha256=str(data["sha256"]),
                nbytes=int(data["nbytes"]),
            )
        except Exception as exc:
            raise BundleIntegrityError(f"Malformed part entry in bundle manifest: {exc}") from exc


@dataclass(frozen=True)
class BundleManifest:
    """Part M (`bundle_manifest.json`): complete pinned metadata & SHA-256 index for a prefix bundle."""

    format_version: str
    bundle_sha256: str
    prefix_len: int
    num_full_pages: int
    has_partial_page: bool
    partial_tokens: int
    window_len: int
    swa_ring_pages: int
    page_size: int
    token_ids_sha256: str
    model_revision: str
    pack_recipe: str
    tokenizer_sha256: str
    template_sha256: str
    kv_format: KVFormat
    rotated_on_store: bool
    n_rot_k: int
    n_rot_v: int
    hadamard_n_rot_k: int
    hadamard_n_rot_v: int
    qk_l2_clip_threshold: float
    rel_l2_clip_threshold: float
    num_chips: int
    num_global_layers: int
    num_local_layers: int
    global_layer_ids: tuple[int, ...]
    local_layer_ids: tuple[int, ...]
    h_kv_per_chip: int
    head_dim: int
    hidden_size: int
    sconv_taps: int
    parts: tuple[BundlePartEntry, ...]
    total_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "bundle_sha256": self.bundle_sha256,
            "prefix_len": int(self.prefix_len),
            "num_full_pages": int(self.num_full_pages),
            "has_partial_page": bool(self.has_partial_page),
            "partial_tokens": int(self.partial_tokens),
            "window_len": int(self.window_len),
            "swa_ring_pages": int(self.swa_ring_pages),
            "page_size": int(self.page_size),
            "token_ids_sha256": self.token_ids_sha256,
            "model_revision": self.model_revision,
            "pack_recipe": self.pack_recipe,
            "tokenizer_sha256": self.tokenizer_sha256,
            "template_sha256": self.template_sha256,
            "kv_format": self.kv_format,
            "rotated_on_store": bool(self.rotated_on_store),
            "n_rot_k": int(self.n_rot_k),
            "n_rot_v": int(self.n_rot_v),
            "hadamard_n_rot_k": int(self.hadamard_n_rot_k),
            "hadamard_n_rot_v": int(self.hadamard_n_rot_v),
            "qk_l2_clip_threshold": float(self.qk_l2_clip_threshold),
            "rel_l2_clip_threshold": float(self.rel_l2_clip_threshold),
            "num_chips": int(self.num_chips),
            "num_global_layers": int(self.num_global_layers),
            "num_local_layers": int(self.num_local_layers),
            "global_layer_ids": list(self.global_layer_ids),
            "local_layer_ids": list(self.local_layer_ids),
            "h_kv_per_chip": int(self.h_kv_per_chip),
            "head_dim": int(self.head_dim),
            "hidden_size": int(self.hidden_size),
            "sconv_taps": int(self.sconv_taps),
            "parts": [p.to_dict() for p in self.parts],
            "total_bytes": int(self.total_bytes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BundleManifest:
        try:
            parts = tuple(BundlePartEntry.from_dict(p) for p in data["parts"])
            kv_fmt = data["kv_format"]
            if kv_fmt not in SUPPORTED_KV_FORMATS:
                raise BundleMismatchError(f"Unsupported kv_format={kv_fmt!r} in manifest")
            n_rot_k = int(data["n_rot_k"])
            n_rot_v = int(data["n_rot_v"])
            had_k = int(data.get("hadamard_n_rot_k", n_rot_k))
            had_v = int(data.get("hadamard_n_rot_v", n_rot_v))
            if had_k != n_rot_k or had_v != n_rot_v:
                raise BundleIntegrityError(
                    f"Inconsistent rotation fields in manifest: "
                    f"n_rot=({n_rot_k},{n_rot_v}) vs hadamard_n_rot=({had_k},{had_v})"
                )
            return cls(
                format_version=str(data["format_version"]),
                bundle_sha256=str(data["bundle_sha256"]),
                prefix_len=int(data["prefix_len"]),
                num_full_pages=int(data["num_full_pages"]),
                has_partial_page=bool(data["has_partial_page"]),
                partial_tokens=int(data["partial_tokens"]),
                window_len=int(data["window_len"]),
                swa_ring_pages=int(data["swa_ring_pages"]),
                page_size=int(data["page_size"]),
                token_ids_sha256=str(data["token_ids_sha256"]),
                model_revision=str(data["model_revision"]),
                pack_recipe=str(data["pack_recipe"]),
                tokenizer_sha256=str(data["tokenizer_sha256"]),
                template_sha256=str(data["template_sha256"]),
                kv_format=kv_fmt,
                rotated_on_store=bool(data["rotated_on_store"]),
                n_rot_k=n_rot_k,
                n_rot_v=n_rot_v,
                hadamard_n_rot_k=had_k,
                hadamard_n_rot_v=had_v,
                qk_l2_clip_threshold=float(data["qk_l2_clip_threshold"]),
                rel_l2_clip_threshold=float(data["rel_l2_clip_threshold"]),
                num_chips=int(data["num_chips"]),
                num_global_layers=int(data["num_global_layers"]),
                num_local_layers=int(data["num_local_layers"]),
                global_layer_ids=tuple(int(x) for x in data["global_layer_ids"]),
                local_layer_ids=tuple(int(x) for x in data["local_layer_ids"]),
                h_kv_per_chip=int(data["h_kv_per_chip"]),
                head_dim=int(data["head_dim"]),
                hidden_size=int(data["hidden_size"]),
                sconv_taps=int(data["sconv_taps"]),
                parts=parts,
                total_bytes=int(data["total_bytes"]),
            )
        except BundleError:
            raise
        except Exception as exc:
            raise BundleIntegrityError(f"Malformed bundle manifest: {exc}") from exc


def _compute_bundle_sha256(manifest_without_digest: dict[str, Any]) -> str:
    """Compute canonical content-addressed bundle SHA-256 over manifest identity and ordered parts."""
    payload = {k: v for k, v in manifest_without_digest.items() if k != "bundle_sha256"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


# ---------------------------------------------------------------------------
# Per-Chip State Containers
# ---------------------------------------------------------------------------
@dataclass
class ChipPrefixState:
    """Complete 3-tensor-part prefix state (Part G + Part W + Part C) for one TPU chip."""

    chip_id: int
    kv_format: KVFormat
    prefix_len: int
    # Part G: (L_glob, num_pages, H_kv, page_size, d_packed) + scales (L_glob, num_pages, H_kv, page_size)
    part_g_k: np.ndarray
    part_g_v: np.ndarray
    part_g_k_scales: np.ndarray
    part_g_v_scales: np.ndarray
    # Part W: (L_loc, SWA_RING_PAGES, H_kv, page_size, head_dim) int8 + f32 scales
    part_w_k: np.ndarray
    part_w_v: np.ndarray
    part_w_k_scales: np.ndarray
    part_w_v_scales: np.ndarray
    # Part C: 48-layer x 3-tap sconv tails in bf16
    conv_state: ConvStateBundle
    page_size: int = PAGE_SIZE

    @property
    def num_global_layers(self) -> int:
        return int(self.part_g_k.shape[0])

    @property
    def num_global_pages(self) -> int:
        return int(self.part_g_k.shape[1])

    @property
    def num_local_layers(self) -> int:
        return int(self.part_w_k.shape[0])

    @property
    def swa_ring_pages(self) -> int:
        return int(self.part_w_k.shape[1])

    @property
    def h_kv_per_chip(self) -> int:
        return int(self.part_g_k.shape[2])

    @property
    def head_dim(self) -> int:
        return int(self.part_w_k.shape[4])

    @property
    def hidden_size(self) -> int:
        return int(self.conv_state.attn_sconv_state.shape[-1])

    def to_local_ring_snapshot(self) -> LocalRingSnapshot:
        logical_bytes = int(
            self.part_w_k.nbytes
            + self.part_w_k_scales.nbytes
            + self.part_w_v.nbytes
            + self.part_w_v_scales.nbytes
        )
        return LocalRingSnapshot(
            k_data=np.ascontiguousarray(self.part_w_k.copy()),
            k_scales=np.ascontiguousarray(self.part_w_k_scales.copy()),
            v_data=np.ascontiguousarray(self.part_w_v.copy()),
            v_scales=np.ascontiguousarray(self.part_w_v_scales.copy()),
            logical_bytes=logical_bytes,
        )

    def global_page_snapshot(self, page_idx: int) -> GlobalPageSnapshot:
        k_d = np.ascontiguousarray(self.part_g_k[:, page_idx].copy())
        k_s = np.ascontiguousarray(self.part_g_k_scales[:, page_idx].copy())
        v_d = np.ascontiguousarray(self.part_g_v[:, page_idx].copy())
        v_s = np.ascontiguousarray(self.part_g_v_scales[:, page_idx].copy())
        return GlobalPageSnapshot(
            k_data=k_d,
            k_scales=k_s,
            v_data=v_d,
            v_scales=v_s,
            logical_bytes=int(k_d.nbytes + k_s.nbytes + v_d.nbytes + v_s.nbytes),
        )


@dataclass
class LoadedPrefixBundle:
    """Verified on-disk bundle loaded into host memory."""

    bundle_dir: Path
    manifest: BundleManifest
    chips: dict[int, ChipPrefixState]

    def chip(self, chip_id: int = 0) -> ChipPrefixState:
        return self.chips[chip_id]


@dataclass
class AttachedPrefixBundle:
    """Handle to a verified shared-prefix bundle installed into a `KVSessionManager`.

    Part G's full 128-token pages live once in `manager.prefix_cache` (`RadixPrefixCache`) with
    refcounts shared across every forked session. If `prefix_len % page_size != 0`, a single
    read-only CoW template partial page is shared across forked sessions via `_partial_page_refs`
    until a session appends its first private token. Part W and Part C seed templates are copied
    into each forked session in O(1) time with zero re-prefill and bit-exact (`0.0` diff) state.
    """

    manager: KVSessionManager
    manifest: BundleManifest
    chip_id: int
    token_ids: np.ndarray
    full_block_hashes: tuple[bytes, ...]
    installed_global_pages: tuple[int, ...]
    template_partial_page: int | None
    part_w_snapshot: LocalRingSnapshot
    part_c_conv_state: ConvStateBundle
    pinned_in_cache: bool = True
    detached: bool = False
    forked_sessions: list[str] = field(default_factory=list)

    def fork_session(self, session_id: str) -> KVSession:
        """Fork a new resident Claude Code session from this attached prefix bundle in O(1) time."""
        return fork_session_from_bundle(self.manager, self, session_id)


# ---------------------------------------------------------------------------
# Extraction from KVSessionManager
# ---------------------------------------------------------------------------
def extract_chip_prefix_state(
    manager: KVSessionManager,
    session_id: str,
    *,
    chip_id: int = 0,
    kv_format: KVFormat | None = None,
) -> tuple[ChipPrefixState, np.ndarray]:
    """Extract Part G + Part W + Part C cleanly from a resident `KVSessionManager` session.

    Deterministically sanitizes unused trailing slots past `prefix_len % page_size` on a partial
    page so bundle hashes are reproducible and never leak stale poison values.
    """
    manager.ensure_resident(session_id)
    sess = manager.sessions[session_id]
    pool = manager.pool
    if not pool.allocate_storage:
        raise BundleError("Cannot extract prefix bundle from a PagedKVPool with allocate_storage=False.")
    if sess.seq_len <= 0:
        raise BundleError(f"Session {session_id!r} has empty token_ids; cannot export prefix bundle.")
    assert sess.conv_state is not None
    assert (
        pool.global_k_cache is not None
        and pool.global_v_cache is not None
        and pool.global_k_scales is not None
        and pool.global_v_scales is not None
    )

    expected_fmt: KVFormat = "int8" if pool.global_kv_dtype == "int8" else "fwht_int4"
    if kv_format is not None and kv_format != expected_fmt:
        raise BundleMismatchError(
            f"Requested kv_format={kv_format!r} disagrees with PagedKVPool "
            f"global_kv_dtype={pool.global_kv_dtype!r} (expected {expected_fmt!r}); "
            "refusing to silently convert."
        )

    page_ids = manager.get_session_global_pages(session_id)
    g_k = np.ascontiguousarray(pool.global_k_cache[:, page_ids].copy())
    g_v = np.ascontiguousarray(pool.global_v_cache[:, page_ids].copy())
    g_ks = np.ascontiguousarray(pool.global_k_scales[:, page_ids].copy())
    g_vs = np.ascontiguousarray(pool.global_v_scales[:, page_ids].copy())

    rem = sess.seq_len % pool.page_size
    if rem != 0:
        # Sanitize unused trailing slots on the final partial page deterministically
        g_k[:, -1, :, rem:, :] = 0
        g_v[:, -1, :, rem:, :] = 0
        g_ks[:, -1, :, rem:] = np.float32(1.0)
        g_vs[:, -1, :, rem:] = np.float32(1.0)

    ring_snap = pool.read_local_ring(sess.swa_pages)
    assert (
        ring_snap.k_data is not None
        and ring_snap.v_data is not None
        and ring_snap.k_scales is not None
        and ring_snap.v_scales is not None
    )

    state = ChipPrefixState(
        chip_id=int(chip_id),
        kv_format=expected_fmt,
        prefix_len=int(sess.seq_len),
        part_g_k=g_k,
        part_g_v=g_v,
        part_g_k_scales=g_ks,
        part_g_v_scales=g_vs,
        part_w_k=ring_snap.k_data,
        part_w_v=ring_snap.v_data,
        part_w_k_scales=ring_snap.k_scales,
        part_w_v_scales=ring_snap.v_scales,
        conv_state=sess.conv_state.copy(),
        page_size=pool.page_size,
    )
    return state, sess.token_ids.copy()


# ---------------------------------------------------------------------------
# Save / Load / Verify
# ---------------------------------------------------------------------------
def _validate_chip_state_for_save(state: ChipPrefixState, pin: BundlePin) -> None:
    if state.kv_format != pin.kv_format:
        raise BundleMismatchError(
            f"Chip {state.chip_id} kv_format={state.kv_format!r} != pin.kv_format={pin.kv_format!r}"
        )
    if state.prefix_len <= 0:
        raise BundleError(f"prefix_len must be > 0, got {state.prefix_len}")
    expected_pages = math.ceil(state.prefix_len / state.page_size)
    if state.num_global_pages != expected_pages:
        raise BundleError(
            f"Chip {state.chip_id} Part G has {state.num_global_pages} pages, "
            f"expected ceil({state.prefix_len}/{state.page_size})={expected_pages}"
        )
    expected_g_dtype = np.int8 if pin.kv_format == "int8" else np.uint8
    expected_packed_dim = state.head_dim if pin.kv_format == "int8" else (state.head_dim // 2)
    expected_g_shape = (
        state.num_global_layers,
        expected_pages,
        state.h_kv_per_chip,
        state.page_size,
        expected_packed_dim,
    )
    expected_g_scale_shape = (
        state.num_global_layers,
        expected_pages,
        state.h_kv_per_chip,
        state.page_size,
    )
    if state.part_g_k.dtype != expected_g_dtype or state.part_g_v.dtype != expected_g_dtype:
        raise BundleError(
            f"Part G data dtype mismatch: got k={state.part_g_k.dtype}, v={state.part_g_v.dtype}, "
            f"expected {expected_g_dtype}"
        )
    if state.part_g_k.shape != expected_g_shape or state.part_g_v.shape != expected_g_shape:
        raise BundleError(
            f"Part G shape mismatch: got k={state.part_g_k.shape}, v={state.part_g_v.shape}, "
            f"expected {expected_g_shape}"
        )
    if (
        state.part_g_k_scales.shape != expected_g_scale_shape
        or state.part_g_v_scales.shape != expected_g_scale_shape
    ):
        raise BundleError("Part G scale tensor shape mismatch.")
    if state.part_w_k.dtype != np.int8 or state.part_w_v.dtype != np.int8:
        raise BundleError("Part W data tensors must be int8.")
    expected_w_shape = (
        state.num_local_layers,
        state.swa_ring_pages,
        state.h_kv_per_chip,
        state.page_size,
        state.head_dim,
    )
    if state.part_w_k.shape != expected_w_shape or state.part_w_v.shape != expected_w_shape:
        raise BundleError(f"Part W shape mismatch: expected {expected_w_shape}")
    total_layers = state.num_global_layers + state.num_local_layers
    if state.conv_state.conv_state_k.shape != (
        total_layers,
        SCONV_TAPS,
        state.h_kv_per_chip,
        state.head_dim,
    ):
        raise BundleError(
            f"Part C k_sconv shape mismatch: got {state.conv_state.conv_state_k.shape}"
        )


def save_prefix_bundle(
    bundle_dir: str | Path,
    *,
    pin: BundlePin,
    manager: KVSessionManager | None = None,
    managers: Sequence[KVSessionManager] | None = None,
    session_id: str | None = None,
    chip_states: Sequence[ChipPrefixState] | None = None,
    token_ids: Sequence[int] | np.ndarray | None = None,
    overwrite: bool = False,
) -> BundleManifest:
    """Save a content-addressed, SHA-256-verified 4-part Shared-Prefix KV Bundle to `bundle_dir`.

    Supply EITHER:
      - `manager` + `session_id` (1-chip bundle), OR
      - `managers` + `session_id` (multi-chip bundle, e.g. 4 chips for `v5p-8`), OR
      - `chip_states` + `token_ids` directly.
    """
    sources_given = sum(x is not None for x in (manager, managers, chip_states))
    if sources_given != 1:
        raise ValueError("Provide exactly one of `manager`, `managers`, or `chip_states`.")

    resolved_states: list[ChipPrefixState] = []
    resolved_tokens: np.ndarray | None = None

    if manager is not None:
        if session_id is None:
            raise ValueError("`session_id` is required when saving from `manager`.")
        st, toks = extract_chip_prefix_state(
            manager, session_id, chip_id=0, kv_format=pin.kv_format
        )
        resolved_states.append(st)
        resolved_tokens = toks
    elif managers is not None:
        if session_id is None:
            raise ValueError("`session_id` is required when saving from `managers`.")
        if not managers:
            raise ValueError("`managers` must be non-empty.")
        for c_idx, mgr in enumerate(managers):
            st, toks = extract_chip_prefix_state(
                mgr, session_id, chip_id=c_idx, kv_format=pin.kv_format
            )
            if resolved_tokens is None:
                resolved_tokens = toks
            elif not np.array_equal(resolved_tokens, toks):
                raise BundleMismatchError(
                    f"Chip {c_idx} token_ids disagree with chip 0 for session {session_id!r}."
                )
            resolved_states.append(st)
    else:
        assert chip_states is not None
        if not chip_states:
            raise ValueError("`chip_states` must be non-empty.")
        if token_ids is None:
            raise ValueError("`token_ids` is required when saving from `chip_states`.")
        resolved_states = list(chip_states)
        resolved_tokens = np.asarray(token_ids, dtype=np.int32).reshape(-1)

    assert resolved_tokens is not None
    if token_ids is not None:
        supplied = np.asarray(token_ids, dtype=np.int32).reshape(-1)
        if not np.array_equal(supplied, resolved_tokens):
            raise BundleMismatchError("Explicit `token_ids` disagrees with session token_ids.")

    prefix_len = int(resolved_tokens.shape[0])
    tok_sha256 = hash_prefix_token_ids(resolved_tokens)
    if pin.token_ids_sha256 is not None and pin.token_ids_sha256 != tok_sha256:
        raise BundleMismatchError(
            f"pin.token_ids_sha256={pin.token_ids_sha256!r} != computed {tok_sha256!r}"
        )
    if pin.num_chips is not None and pin.num_chips != len(resolved_states):
        raise BundleMismatchError(
            f"pin.num_chips={pin.num_chips} != provided chips={len(resolved_states)}"
        )

    # Validate consistent geometry across all chips
    ref = resolved_states[0]
    for idx, st in enumerate(resolved_states):
        if st.chip_id != idx:
            raise ValueError(f"Expected chip_id={idx}, got {st.chip_id}")
        if st.prefix_len != prefix_len:
            raise BundleMismatchError(
                f"Chip {idx} prefix_len={st.prefix_len} != len(token_ids)={prefix_len}"
            )
        _validate_chip_state_for_save(st, pin)
        if (
            st.num_global_layers != ref.num_global_layers
            or st.num_local_layers != ref.num_local_layers
            or st.h_kv_per_chip != ref.h_kv_per_chip
            or st.head_dim != ref.head_dim
            or st.hidden_size != ref.hidden_size
            or st.page_size != ref.page_size
            or st.swa_ring_pages != ref.swa_ring_pages
        ):
            raise BundleMismatchError(f"Chip {idx} geometry differs from chip 0.")

    out_dir = Path(bundle_dir)
    manifest_path = out_dir / MANIFEST_FILENAME
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(
            f"Prefix bundle already exists at {out_dir}; pass overwrite=True to replace."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    part_entries: list[BundlePartEntry] = []
    n_rot_k = pin.resolved_n_rot_k
    n_rot_v = pin.resolved_n_rot_v
    rotated_on_store = pin.rotated_on_store

    for st in resolved_states:
        chip_dir = out_dir / f"chip_{st.chip_id}"
        chip_dir.mkdir(parents=True, exist_ok=True)

        # ---- Part G: Global layers ONLY ----
        part_g_rel = f"chip_{st.chip_id}/part_g.safetensors"
        part_g_path = out_dir / part_g_rel
        if pin.kv_format == "int8":
            part_g_tensors = {
                "k_i8": np.ascontiguousarray(st.part_g_k, dtype=np.int8),
                "v_i8": np.ascontiguousarray(st.part_g_v, dtype=np.int8),
                "k_scales": np.ascontiguousarray(st.part_g_k_scales, dtype=np.float32),
                "v_scales": np.ascontiguousarray(st.part_g_v_scales, dtype=np.float32),
            }
        else:
            part_g_tensors = {
                "k_i4": np.ascontiguousarray(st.part_g_k, dtype=np.uint8),
                "v_i4": np.ascontiguousarray(st.part_g_v, dtype=np.uint8),
                "k_scales": np.ascontiguousarray(st.part_g_k_scales, dtype=np.float32),
                "v_scales": np.ascontiguousarray(st.part_g_v_scales, dtype=np.float32),
            }
        part_g_meta = {
            "format_version": pin.format_version,
            "part": "G",
            "chip": str(st.chip_id),
            "prefix_len": str(prefix_len),
            "kv_format": pin.kv_format,
            "rotated_on_store": "true" if rotated_on_store else "false",
            "hadamard_n_rot_k": str(n_rot_k),
            "hadamard_n_rot_v": str(n_rot_v),
        }
        safetensors_save_file(part_g_tensors, str(part_g_path), metadata=part_g_meta)
        g_sha, g_bytes = _sha256_file(part_g_path)
        part_entries.append(
            BundlePartEntry(chip=st.chip_id, part="G", relpath=part_g_rel, sha256=g_sha, nbytes=g_bytes)
        )

        # ---- Part W: Fixed O(1) trailing SWA window (9 pages/layer) ----
        part_w_rel = f"chip_{st.chip_id}/part_w.safetensors"
        part_w_path = out_dir / part_w_rel
        part_w_tensors = {
            "k_i8": np.ascontiguousarray(st.part_w_k, dtype=np.int8),
            "v_i8": np.ascontiguousarray(st.part_w_v, dtype=np.int8),
            "k_scales": np.ascontiguousarray(st.part_w_k_scales, dtype=np.float32),
            "v_scales": np.ascontiguousarray(st.part_w_v_scales, dtype=np.float32),
        }
        part_w_meta = {
            "format_version": pin.format_version,
            "part": "W",
            "chip": str(st.chip_id),
            "prefix_len": str(prefix_len),
            "window_len": str(min(prefix_len, SLIDING_WINDOW_SIZE)),
            "swa_ring_pages": str(st.swa_ring_pages),
        }
        safetensors_save_file(part_w_tensors, str(part_w_path), metadata=part_w_meta)
        w_sha, w_bytes = _sha256_file(part_w_path)
        part_entries.append(
            BundlePartEntry(chip=st.chip_id, part="W", relpath=part_w_rel, sha256=w_sha, nbytes=w_bytes)
        )

        # ---- Part C: 48 layers x 3-tap sconv tails ----
        part_c_rel = f"chip_{st.chip_id}/part_c.safetensors"
        part_c_path = out_dir / part_c_rel
        part_c_tensors = {
            "k_sconv": np.ascontiguousarray(st.conv_state.conv_state_k, dtype=_BF16_DTYPE),
            "v_sconv": np.ascontiguousarray(st.conv_state.conv_state_v, dtype=_BF16_DTYPE),
            "attn_sconv": np.ascontiguousarray(st.conv_state.attn_sconv_state, dtype=_BF16_DTYPE),
            "mlp_sconv": np.ascontiguousarray(st.conv_state.mlp_sconv_state, dtype=_BF16_DTYPE),
        }
        part_c_meta = {
            "format_version": pin.format_version,
            "part": "C",
            "chip": str(st.chip_id),
            "prefix_len": str(prefix_len),
            "sconv_taps": str(SCONV_TAPS),
        }
        safetensors_save_file(part_c_tensors, str(part_c_path), metadata=part_c_meta)
        c_sha, c_bytes = _sha256_file(part_c_path)
        part_entries.append(
            BundlePartEntry(chip=st.chip_id, part="C", relpath=part_c_rel, sha256=c_sha, nbytes=c_bytes)
        )

    global_ids = (
        GLOBAL_LAYER_IDS
        if ref.num_global_layers == len(GLOBAL_LAYER_IDS)
        else tuple(range(ref.num_global_layers))
    )
    local_ids = (
        LOCAL_LAYER_IDS
        if ref.num_local_layers == len(LOCAL_LAYER_IDS)
        else tuple(range(ref.num_local_layers))
    )
    num_full_pages = prefix_len // ref.page_size
    partial_tokens = prefix_len % ref.page_size
    total_bytes = sum(p.nbytes for p in part_entries)

    draft_dict: dict[str, Any] = {
        "format_version": pin.format_version,
        "bundle_sha256": "",
        "prefix_len": prefix_len,
        "num_full_pages": num_full_pages,
        "has_partial_page": partial_tokens > 0,
        "partial_tokens": partial_tokens,
        "window_len": min(prefix_len, SLIDING_WINDOW_SIZE),
        "swa_ring_pages": ref.swa_ring_pages,
        "page_size": ref.page_size,
        "token_ids_sha256": tok_sha256,
        "model_revision": pin.model_revision,
        "pack_recipe": pin.pack_recipe,
        "tokenizer_sha256": pin.tokenizer_sha256,
        "template_sha256": pin.template_sha256,
        "kv_format": pin.kv_format,
        "rotated_on_store": rotated_on_store,
        "n_rot_k": n_rot_k,
        "n_rot_v": n_rot_v,
        "hadamard_n_rot_k": n_rot_k,
        "hadamard_n_rot_v": n_rot_v,
        "qk_l2_clip_threshold": float(pin.qk_l2_clip_threshold),
        "rel_l2_clip_threshold": float(pin.rel_l2_clip_threshold),
        "num_chips": len(resolved_states),
        "num_global_layers": ref.num_global_layers,
        "num_local_layers": ref.num_local_layers,
        "global_layer_ids": list(global_ids),
        "local_layer_ids": list(local_ids),
        "h_kv_per_chip": ref.h_kv_per_chip,
        "head_dim": ref.head_dim,
        "hidden_size": ref.hidden_size,
        "sconv_taps": SCONV_TAPS,
        "parts": [p.to_dict() for p in part_entries],
        "total_bytes": total_bytes,
    }
    draft_dict["bundle_sha256"] = _compute_bundle_sha256(draft_dict)

    manifest = BundleManifest.from_dict(draft_dict)
    manifest_path.write_text(
        json.dumps(manifest.to_dict(), sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def _verify_manifest_against_pin(manifest: BundleManifest, expected_pin: BundlePin) -> None:
    """Strictly verify EVERY pin field in `expected_pin` against `manifest` (doc 19 §4)."""
    mismatches: list[str] = []

    if manifest.format_version != expected_pin.format_version:
        mismatches.append(
            f"format_version: bundle={manifest.format_version!r} != expected={expected_pin.format_version!r}"
        )
    if manifest.model_revision != expected_pin.model_revision:
        mismatches.append(
            f"model_revision: bundle={manifest.model_revision!r} != expected={expected_pin.model_revision!r}"
        )
    if manifest.pack_recipe != expected_pin.pack_recipe:
        mismatches.append(
            f"pack_recipe: bundle={manifest.pack_recipe!r} != expected={expected_pin.pack_recipe!r}"
        )
    if manifest.tokenizer_sha256 != expected_pin.tokenizer_sha256:
        mismatches.append(
            f"tokenizer_sha256: bundle={manifest.tokenizer_sha256!r} != expected={expected_pin.tokenizer_sha256!r}"
        )
    if manifest.template_sha256 != expected_pin.template_sha256:
        mismatches.append(
            f"template_sha256: bundle={manifest.template_sha256!r} != expected={expected_pin.template_sha256!r}"
        )
    if manifest.kv_format != expected_pin.kv_format:
        mismatches.append(
            f"kv_format: bundle={manifest.kv_format!r} != expected={expected_pin.kv_format!r}"
        )
    if manifest.n_rot_k != expected_pin.resolved_n_rot_k:
        mismatches.append(
            f"n_rot_k: bundle={manifest.n_rot_k} != expected={expected_pin.resolved_n_rot_k}"
        )
    if manifest.n_rot_v != expected_pin.resolved_n_rot_v:
        mismatches.append(
            f"n_rot_v: bundle={manifest.n_rot_v} != expected={expected_pin.resolved_n_rot_v}"
        )
    if manifest.rotated_on_store != expected_pin.rotated_on_store:
        mismatches.append(
            f"rotated_on_store: bundle={manifest.rotated_on_store} != expected={expected_pin.rotated_on_store}"
        )
    if (
        expected_pin.token_ids_sha256 is not None
        and manifest.token_ids_sha256 != expected_pin.token_ids_sha256
    ):
        mismatches.append(
            f"token_ids_sha256: bundle={manifest.token_ids_sha256!r} != expected={expected_pin.token_ids_sha256!r}"
        )
    if expected_pin.num_chips is not None and manifest.num_chips != expected_pin.num_chips:
        mismatches.append(
            f"num_chips: bundle={manifest.num_chips} != expected={expected_pin.num_chips}"
        )
    if not math.isclose(
        manifest.qk_l2_clip_threshold, expected_pin.qk_l2_clip_threshold, rel_tol=0.0, abs_tol=1e-9
    ):
        mismatches.append(
            f"qk_l2_clip_threshold: bundle={manifest.qk_l2_clip_threshold} != "
            f"expected={expected_pin.qk_l2_clip_threshold}"
        )
    if not math.isclose(
        manifest.rel_l2_clip_threshold, expected_pin.rel_l2_clip_threshold, rel_tol=0.0, abs_tol=1e-9
    ):
        mismatches.append(
            f"rel_l2_clip_threshold: bundle={manifest.rel_l2_clip_threshold} != "
            f"expected={expected_pin.rel_l2_clip_threshold}"
        )

    if mismatches:
        raise BundleMismatchError(
            "Prefix bundle pin mismatch (refusing to load; fall back to prefill): "
            + "; ".join(mismatches)
        )


def _load_safetensors_checked(
    path: Path, expected_keys: set[str]
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    try:
        with safe_open(str(path), framework="numpy") as f:
            metadata = dict(f.metadata() or {})
            actual_keys = set(f.keys())
            if actual_keys != expected_keys:
                raise BundleIntegrityError(
                    f"Tensor key mismatch in {path}: got {sorted(actual_keys)}, "
                    f"expected {sorted(expected_keys)}"
                )
            tensors = {k: f.get_tensor(k) for k in sorted(actual_keys)}
    except BundleError:
        raise
    except Exception as exc:
        raise BundleIntegrityError(f"Failed to parse safetensors file {path}: {exc}") from exc
    return tensors, metadata


def load_prefix_bundle(
    bundle_dir: str | Path,
    *,
    expected_pin: BundlePin,
    token_ids: Sequence[int] | np.ndarray | None = None,
    chip_ids: Sequence[int] | None = None,
    verify_all_parts: bool = True,
) -> LoadedPrefixBundle:
    """Load and cryptographically verify a persisted Shared-Prefix KV Bundle.

    Verifies:
      1. Manifest JSON validity and canonical `bundle_sha256`.
      2. EVERY pin in `expected_pin` (plus `token_ids` SHA-256 if passed) -> `BundleMismatchError`.
      3. Exact file size & SHA-256 digest of every part file -> `BundleIntegrityError`.
      4. Exact tensor keys, shapes, and dtypes for Part G, Part W, and Part C -> `BundleIntegrityError`.
    """
    bdir = Path(bundle_dir)
    manifest_path = bdir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise BundleIntegrityError(f"Missing bundle manifest: {manifest_path}")

    try:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BundleIntegrityError(f"Corrupted JSON in {manifest_path}: {exc}") from exc
    if not isinstance(raw_manifest, dict):
        raise BundleIntegrityError(f"Bundle manifest must be a JSON object: {manifest_path}")

    manifest = BundleManifest.from_dict(raw_manifest)

    # 1. Verify canonical content-addressed bundle digest
    recomputed_bundle_sha = _compute_bundle_sha256(manifest.to_dict())
    if manifest.bundle_sha256 != recomputed_bundle_sha:
        raise BundleIntegrityError(
            f"Bundle digest mismatch in {manifest_path}: "
            f"manifest={manifest.bundle_sha256!r} != recomputed={recomputed_bundle_sha!r}"
        )

    # 2. Strict pin verification (fails loudly with BundleMismatchError)
    _verify_manifest_against_pin(manifest, expected_pin)

    if token_ids is not None:
        tok_arr = np.asarray(token_ids, dtype=np.int32).reshape(-1)
        if int(tok_arr.shape[0]) != manifest.prefix_len:
            raise BundleMismatchError(
                f"prefix_len mismatch: token_ids has {tok_arr.shape[0]} tokens, "
                f"bundle has {manifest.prefix_len}"
            )
        computed_tok_sha = hash_prefix_token_ids(tok_arr)
        if computed_tok_sha != manifest.token_ids_sha256:
            raise BundleMismatchError(
                f"token_ids_sha256 mismatch: supplied token_ids={computed_tok_sha!r} != "
                f"bundle={manifest.token_ids_sha256!r}"
            )

    # 3. Verify complete 3-part-per-chip structure and SHA-256 + exact byte length of every part
    target_chips = (
        tuple(range(manifest.num_chips)) if chip_ids is None else tuple(int(c) for c in chip_ids)
    )
    for c in target_chips:
        if c < 0 or c >= manifest.num_chips:
            raise BundleMismatchError(
                f"Requested chip_id={c} out of range for bundle with num_chips={manifest.num_chips}"
            )

    parts_by_chip: dict[int, dict[str, BundlePartEntry]] = {}
    sum_bytes = 0
    for entry in manifest.parts:
        sum_bytes += entry.nbytes
        parts_by_chip.setdefault(entry.chip, {})[entry.part] = entry

    if sum_bytes != manifest.total_bytes:
        raise BundleIntegrityError(
            f"Manifest total_bytes={manifest.total_bytes} != sum(part.nbytes)={sum_bytes}"
        )

    for c in range(manifest.num_chips):
        if set(parts_by_chip.get(c, {}).keys()) != {"G", "W", "C"}:
            raise BundleIntegrityError(
                f"Incomplete parts for chip_{c}: found {sorted(parts_by_chip.get(c, {}).keys())}"
            )

    chips_to_verify = range(manifest.num_chips) if verify_all_parts else target_chips
    for c in chips_to_verify:
        for tag in ("G", "W", "C"):
            entry = parts_by_chip[c][tag]
            fpath = bdir / entry.relpath
            if not fpath.is_file():
                raise BundleIntegrityError(f"Missing bundle shard file: {fpath}")
            actual_size = fpath.stat().st_size
            if actual_size != entry.nbytes:
                raise BundleIntegrityError(
                    f"Size mismatch (truncated/corrupted) on {entry.relpath}: "
                    f"actual={actual_size} B != manifest={entry.nbytes} B"
                )
            actual_sha, _ = _sha256_file(fpath)
            if actual_sha != entry.sha256:
                raise BundleIntegrityError(
                    f"SHA-256 integrity mismatch on {entry.relpath}: "
                    f"actual={actual_sha!r} != manifest={entry.sha256!r}"
                )

    # 4. Load & validate tensor payloads for requested chips
    expected_pages = math.ceil(manifest.prefix_len / manifest.page_size)
    expected_g_packed = manifest.head_dim if manifest.kv_format == "int8" else (manifest.head_dim // 2)
    expected_g_dtype = np.int8 if manifest.kv_format == "int8" else np.uint8
    expected_g_shape = (
        manifest.num_global_layers,
        expected_pages,
        manifest.h_kv_per_chip,
        manifest.page_size,
        expected_g_packed,
    )
    expected_g_scale_shape = (
        manifest.num_global_layers,
        expected_pages,
        manifest.h_kv_per_chip,
        manifest.page_size,
    )
    expected_w_shape = (
        manifest.num_local_layers,
        manifest.swa_ring_pages,
        manifest.h_kv_per_chip,
        manifest.page_size,
        manifest.head_dim,
    )
    expected_w_scale_shape = (
        manifest.num_local_layers,
        manifest.swa_ring_pages,
        manifest.h_kv_per_chip,
        manifest.page_size,
    )
    total_layers = manifest.num_global_layers + manifest.num_local_layers
    expected_kv_conv_shape = (total_layers, manifest.sconv_taps, manifest.h_kv_per_chip, manifest.head_dim)
    expected_hid_conv_shape = (total_layers, manifest.sconv_taps, manifest.hidden_size)

    loaded_chips: dict[int, ChipPrefixState] = {}
    for c in target_chips:
        # Part G
        g_path = bdir / parts_by_chip[c]["G"].relpath
        if manifest.kv_format == "int8":
            g_t, g_meta = _load_safetensors_checked(g_path, {"k_i8", "v_i8", "k_scales", "v_scales"})
            g_k, g_v = g_t["k_i8"], g_t["v_i8"]
        else:
            g_t, g_meta = _load_safetensors_checked(g_path, {"k_i4", "v_i4", "k_scales", "v_scales"})
            g_k, g_v = g_t["k_i4"], g_t["v_i4"]
        if g_meta.get("kv_format") != manifest.kv_format:
            raise BundleIntegrityError(
                f"Part G metadata kv_format={g_meta.get('kv_format')!r} != manifest {manifest.kv_format!r}"
            )
        if g_meta.get("hadamard_n_rot_k") != str(manifest.hadamard_n_rot_k) or g_meta.get(
            "hadamard_n_rot_v"
        ) != str(manifest.hadamard_n_rot_v):
            raise BundleIntegrityError(
                f"Part G metadata rotation ({g_meta.get('hadamard_n_rot_k')}, "
                f"{g_meta.get('hadamard_n_rot_v')}) != manifest "
                f"({manifest.hadamard_n_rot_k}, {manifest.hadamard_n_rot_v})"
            )
        g_ks, g_vs = g_t["k_scales"], g_t["v_scales"]

        if g_k.dtype != expected_g_dtype or g_v.dtype != expected_g_dtype:
            raise BundleIntegrityError(f"Part G dtype mismatch in {g_path}")
        if g_k.shape != expected_g_shape or g_v.shape != expected_g_shape:
            raise BundleIntegrityError(
                f"Part G shape mismatch in {g_path}: got {g_k.shape}, expected {expected_g_shape}"
            )
        if (
            g_ks.dtype != np.float32
            or g_vs.dtype != np.float32
            or g_ks.shape != expected_g_scale_shape
            or g_vs.shape != expected_g_scale_shape
        ):
            raise BundleIntegrityError(f"Part G scale tensor mismatch in {g_path}")

        # Part W
        w_path = bdir / parts_by_chip[c]["W"].relpath
        w_t, _ = _load_safetensors_checked(w_path, {"k_i8", "v_i8", "k_scales", "v_scales"})
        w_k, w_v, w_ks, w_vs = w_t["k_i8"], w_t["v_i8"], w_t["k_scales"], w_t["v_scales"]
        if (
            w_k.dtype != np.int8
            or w_v.dtype != np.int8
            or w_k.shape != expected_w_shape
            or w_v.shape != expected_w_shape
            or w_ks.dtype != np.float32
            or w_vs.dtype != np.float32
            or w_ks.shape != expected_w_scale_shape
            or w_vs.shape != expected_w_scale_shape
        ):
            raise BundleIntegrityError(f"Part W tensor shape/dtype mismatch in {w_path}")

        # Part C
        c_path = bdir / parts_by_chip[c]["C"].relpath
        c_t, _ = _load_safetensors_checked(c_path, {"k_sconv", "v_sconv", "attn_sconv", "mlp_sconv"})
        k_sc = np.asarray(c_t["k_sconv"], dtype=_BF16_DTYPE)
        v_sc = np.asarray(c_t["v_sconv"], dtype=_BF16_DTYPE)
        a_sc = np.asarray(c_t["attn_sconv"], dtype=_BF16_DTYPE)
        m_sc = np.asarray(c_t["mlp_sconv"], dtype=_BF16_DTYPE)
        if (
            k_sc.shape != expected_kv_conv_shape
            or v_sc.shape != expected_kv_conv_shape
            or a_sc.shape != expected_hid_conv_shape
            or m_sc.shape != expected_hid_conv_shape
        ):
            raise BundleIntegrityError(f"Part C conv state shape mismatch in {c_path}")

        loaded_chips[c] = ChipPrefixState(
            chip_id=c,
            kv_format=manifest.kv_format,
            prefix_len=manifest.prefix_len,
            part_g_k=g_k,
            part_g_v=g_v,
            part_g_k_scales=g_ks,
            part_g_v_scales=g_vs,
            part_w_k=w_k,
            part_w_v=w_v,
            part_w_k_scales=w_ks,
            part_w_v_scales=w_vs,
            conv_state=ConvStateBundle(
                conv_state_k=k_sc,
                conv_state_v=v_sc,
                attn_sconv_state=a_sc,
                mlp_sconv_state=m_sc,
            ),
            page_size=manifest.page_size,
        )

    return LoadedPrefixBundle(bundle_dir=bdir, manifest=manifest, chips=loaded_chips)


# ---------------------------------------------------------------------------
# Direct Installation into KVSessionManager + O(1) Session Forking
# ---------------------------------------------------------------------------
def attach_bundle_to_session_manager(
    manager: KVSessionManager,
    bundle_dir: str | Path,
    *,
    token_ids: Sequence[int] | np.ndarray,
    expected_pin: BundlePin,
    chip_id: int = 0,
    pin_in_cache: bool = True,
) -> AttachedPrefixBundle:
    """Install a verified Shared-Prefix KV Bundle directly into `manager.prefix_cache`.

    - Installs Part G's full 128-token global pages ONCE into `manager.prefix_cache`
      (`RadixPrefixCache`) as content-addressed shared HBM3 pages (refcounted once across all
      forked sessions!).
    - If `prefix_len % page_size != 0`, allocates ONE read-only CoW template partial page held
      by the bundle (`_partial_page_refs` = 1) so every forked session shares it with zero extra
      global page allocations until its first private token triggers CoW.
    - Stores Part W (9-page SWA ring) + Part C (48-layer sconv) seed templates on the returned
      `AttachedPrefixBundle` AND on `manager._attached_prefix_bundles` so any new Claude Code
      session forks from the 291K prefix in O(1) time with zero re-prefill and bit-exact (`0.0`
      diff) state!
    """
    tok_arr = np.asarray(token_ids, dtype=np.int32).reshape(-1)
    loaded = load_prefix_bundle(
        bundle_dir,
        expected_pin=expected_pin,
        token_ids=tok_arr,
        chip_ids=(chip_id,),
        verify_all_parts=True,
    )
    manifest = loaded.manifest
    chip_state = loaded.chip(chip_id)
    pool = manager.pool

    # Verify geometry & KV format match target PagedKVPool exactly (no silent conversion)
    expected_pool_dtype = "int8" if manifest.kv_format == "int8" else "int4"
    if pool.global_kv_dtype != expected_pool_dtype:
        raise BundleMismatchError(
            f"Bundle kv_format={manifest.kv_format!r} requires pool.global_kv_dtype="
            f"{expected_pool_dtype!r}, got {pool.global_kv_dtype!r}"
        )
    if (
        pool.num_global_layers != manifest.num_global_layers
        or pool.num_local_layers != manifest.num_local_layers
        or pool.h_kv != manifest.h_kv_per_chip
        or pool.page_size != manifest.page_size
        or pool.head_dim != manifest.head_dim
        or manager.hidden_size != manifest.hidden_size
    ):
        raise BundleMismatchError(
            "Bundle geometry disagrees with target KVSessionManager / PagedKVPool."
        )

    full_hashes = hash_full_blocks(tok_arr, page_size=pool.page_size)
    assert len(full_hashes) == manifest.num_full_pages

    # Count how many full pages are NOT already present in RadixPrefixCache
    missing_depths = [
        depth for depth, h in enumerate(full_hashes) if h not in manager.prefix_cache.nodes
    ]
    need_global = len(missing_depths) + (1 if manifest.has_partial_page else 0)
    if need_global > 0:
        # Pin any already-cached prefix nodes first so eviction cannot touch them
        already_present = [h for h in full_hashes if h in manager.prefix_cache.nodes]
        for h in already_present:
            manager.prefix_cache.acquire_existing(h)
        try:
            manager._ensure_free_pages(need_global, 0)
            fresh_global = pool.alloc_global_pages(need_global)
        finally:
            for h in reversed(already_present):
                manager.prefix_cache.release_node(h)
    else:
        fresh_global = []

    alloc_cursor = 0
    installed_pages: list[int] = []
    for depth, h in enumerate(full_hashes):
        existing_node = manager.prefix_cache.nodes.get(h)
        if existing_node is not None:
            installed_pages.append(existing_node.phys_page)
        else:
            parent_h = ROOT_PREFIX_HASH if depth == 0 else full_hashes[depth - 1]
            pid = fresh_global[alloc_cursor]
            alloc_cursor += 1
            pool.write_global_page(pid, chip_state.global_page_snapshot(depth))
            manager.prefix_cache.insert_new(h, parent_h, depth, pid, refcount=0)
            installed_pages.append(pid)
        if pin_in_cache:
            manager._pinned_prefixes.add(h)

    template_partial_pid: int | None = None
    if manifest.has_partial_page:
        template_partial_pid = fresh_global[alloc_cursor]
        alloc_cursor += 1
        pool.write_global_page(
            template_partial_pid, chip_state.global_page_snapshot(manifest.num_full_pages)
        )
        # Bundle holds 1 CoW ref so any forked session sees refcount >= 2 and triggers CoW on write
        manager._register_partial_ref(template_partial_pid)

    assert alloc_cursor == len(fresh_global)

    attached = AttachedPrefixBundle(
        manager=manager,
        manifest=manifest,
        chip_id=chip_id,
        token_ids=tok_arr.copy(),
        full_block_hashes=tuple(full_hashes),
        installed_global_pages=tuple(installed_pages),
        template_partial_page=template_partial_pid,
        part_w_snapshot=chip_state.to_local_ring_snapshot(),
        part_c_conv_state=chip_state.conv_state.copy(),
        pinned_in_cache=pin_in_cache,
    )

    # Register seed templates on manager (non-invasive attribute, zero edits to kv_session_manager.py)
    registry: dict[str, AttachedPrefixBundle] = getattr(manager, "_attached_prefix_bundles", None)
    if registry is None:
        registry = {}
        setattr(manager, "_attached_prefix_bundles", registry)
    registry[manifest.bundle_sha256] = attached
    registry[manifest.token_ids_sha256] = attached
    return attached


def fork_session_from_bundle(
    manager: KVSessionManager,
    attached: AttachedPrefixBundle,
    session_id: str,
) -> KVSession:
    """Create a resident session from an attached prefix bundle in O(1) time (zero re-prefill).

    - Increments refcounts on all shared Part G pages in `manager.prefix_cache` (allocates 0
      global pages!).
    - Shares any trailing partial page lazily via CoW (`_partial_page_refs += 1`).
    - Allocates `SWA_RING_PAGES = 9` local pages seeded bit-identically from Part W.
    - Copies Part C `ConvStateBundle` bit-identically.
    """
    if attached.detached:
        raise BundleError("Cannot fork from a detached AttachedPrefixBundle.")
    if attached.manager is not manager:
        raise BundleMismatchError("AttachedPrefixBundle belongs to a different KVSessionManager.")
    if session_id in manager.sessions and manager.sessions[session_id].status != SessionStatus.CLOSED:
        raise ValueError(f"Session {session_id!r} already exists.")

    # Verify all Part G nodes are resident in prefix_cache before acquiring
    for h in attached.full_block_hashes:
        if h not in manager.prefix_cache.nodes:
            raise BundleError(
                f"Attached prefix block {h.hex()} was evicted from RadixPrefixCache; "
                "re-attach the bundle before forking."
            )

    # Acquire all Part G shared nodes FIRST so _ensure_free_pages cannot evict our own prefix!
    for h in attached.full_block_hashes:
        manager.prefix_cache.acquire_existing(h)

    try:
        manager._ensure_free_pages(0, SWA_RING_PAGES)
        swa_pages = manager.pool.alloc_local_pages(SWA_RING_PAGES)
    except Exception:
        for h in reversed(attached.full_block_hashes):
            manager.prefix_cache.release_node(h)
        raise

    manager.pool.write_local_ring(swa_pages, attached.part_w_snapshot)

    partial_pid = attached.template_partial_page
    if partial_pid is not None:
        manager._register_partial_ref(partial_pid)

    sess = KVSession(
        session_id=session_id,
        status=SessionStatus.ACTIVE,
        token_ids=attached.token_ids.copy(),
        full_block_hashes=list(attached.full_block_hashes),
        partial_page=partial_pid,
        swa_pages=swa_pages,
        conv_state=attached.part_c_conv_state.copy(),
        last_touched_step=manager._tick(),
    )
    manager.sessions[session_id] = sess
    manager._sync_pool_session_counts()
    attached.forked_sessions.append(session_id)
    return sess


def detach_bundle_from_session_manager(
    manager: KVSessionManager,
    attached: AttachedPrefixBundle,
    *,
    evict_unreferenced: bool = False,
) -> int:
    """Detach a bundle from `manager`, releasing its CoW partial template and cache pins.

    Returns the number of unreferenced global pages reclaimed if `evict_unreferenced=True`.
    """
    if attached.detached:
        return 0
    if attached.manager is not manager:
        raise BundleMismatchError("AttachedPrefixBundle belongs to a different KVSessionManager.")

    if attached.template_partial_page is not None:
        manager._release_partial_ref(attached.template_partial_page)
        attached.template_partial_page = None

    if attached.pinned_in_cache:
        for h in attached.full_block_hashes:
            manager._pinned_prefixes.discard(h)

    registry: dict[str, AttachedPrefixBundle] | None = getattr(
        manager, "_attached_prefix_bundles", None
    )
    if registry is not None:
        if registry.get(attached.manifest.bundle_sha256) is attached:
            registry.pop(attached.manifest.bundle_sha256, None)
        if registry.get(attached.manifest.token_ids_sha256) is attached:
            registry.pop(attached.manifest.token_ids_sha256, None)

    attached.detached = True
    if evict_unreferenced:
        return manager.evict_all_unreferenced_prefix_pages()
    return 0


# ---------------------------------------------------------------------------
# 291K Bundle Size & NVMe / R2 / PCIe Restore Latency Estimator
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BundleEstimate:
    """Exact per-chip & 4-chip cluster bundle size + NVMe/R2/PCIe restore latency estimate."""

    prefix_len: int
    kv_format: KVFormat
    num_chips: int
    num_global_pages: int
    part_g_bytes_per_chip: int
    part_w_bytes_per_chip: int
    part_c_bytes_per_chip: int
    total_bytes_per_chip: int
    total_bytes_cluster: int
    naive_bf16_full_kv_bytes_cluster: int
    naive_same_format_full_kv_bytes_cluster: int
    compression_vs_naive_bf16: float
    share_vs_naive_same_format: float
    nvme_read_ms: float
    pcie_h2d_ms: float
    pipelined_nvme_restore_ms: float
    sequential_nvme_restore_ms: float
    r2_download_ms: float
    r2_total_restore_ms: float

    def summary(self) -> str:
        return (
            f"Inkling 2 Small {self.prefix_len:,}-tok Prefix Bundle "
            f"(kv_format={self.kv_format}, {self.num_chips}x TPU v5p-8, "
            f"{self.num_global_pages} global pages):\n"
            f"  Per-chip: Part G={self.part_g_bytes_per_chip / 1e6:.2f} MB + "
            f"Part W={self.part_w_bytes_per_chip / 1e6:.2f} MB + "
            f"Part C={self.part_c_bytes_per_chip / 1e6:.2f} MB = "
            f"{self.total_bytes_per_chip / 1e6:.2f} MB ({self.total_bytes_per_chip / (1024**3):.3f} GiB)\n"
            f"  Cluster:  {self.total_bytes_cluster / 1e9:.3f} GB "
            f"({self.total_bytes_cluster / (1024**3):.3f} GiB) | "
            f"{self.compression_vs_naive_bf16:.1f}x smaller than naive 48-layer BF16 "
            f"({self.share_vs_naive_same_format * 100:.1f}% of naive {self.kv_format})\n"
            f"  Restore:  NVMe={self.nvme_read_ms:.1f} ms | PCIe H2D={self.pcie_h2d_ms:.1f} ms | "
            f"pipelined NVMe->HBM3={self.pipelined_nvme_restore_ms:.1f} ms | "
            f"R2 cold pull={self.r2_download_ms:.1f} ms (total {self.r2_total_restore_ms:.1f} ms)"
        )


def estimate_bundle_size_and_load_ms(
    prefix_len: int = 291_000,
    kv_format: KVFormat = "fwht_int4",
    *,
    num_chips: int = V5P_NUM_CHIPS,
    nvme_gb_s_cluster: float = DEFAULT_NVME_GB_S_CLUSTER,
    r2_gb_s_cluster: float = DEFAULT_R2_GB_S_CLUSTER,
    pcie_gb_s_per_chip: float = DEFAULT_PCIE_GB_S_PER_CHIP,
) -> BundleEstimate:
    """Compute exact per-chip & cluster bundle size + NVMe/R2/PCIe restore latency."""
    if prefix_len < 0:
        raise ValueError(f"prefix_len must be non-negative, got {prefix_len}")
    if kv_format not in SUPPORTED_KV_FORMATS:
        raise ValueError(
            f"Unsupported kv_format={kv_format!r}; expected one of {SUPPORTED_KV_FORMATS}"
        )
    if num_chips <= 0:
        raise ValueError(f"num_chips must be positive, got {num_chips}")
    if nvme_gb_s_cluster <= 0 or r2_gb_s_cluster <= 0 or pcie_gb_s_per_chip <= 0:
        raise ValueError("Bandwidth parameters must be strictly positive.")

    num_global = len(GLOBAL_LAYER_IDS)  # 8
    num_local = len(LOCAL_LAYER_IDS)    # 40
    num_pages = math.ceil(prefix_len / PAGE_SIZE) if prefix_len > 0 else 0
    padded_tokens = num_pages * PAGE_SIZE

    g_bytes_per_head_tok = (
        INT4_KV_BYTES_PER_HEAD_TOKEN if kv_format == "fwht_int4" else INT8_KV_BYTES_PER_HEAD_TOKEN
    )
    part_g_chip = num_global * KV_HEADS_PER_CHIP * padded_tokens * g_bytes_per_head_tok
    part_w_chip = (
        num_local * SWA_RING_PAGES * KV_HEADS_PER_CHIP * PAGE_SIZE * INT8_KV_BYTES_PER_HEAD_TOKEN
        if prefix_len > 0
        else 0
    )
    # 48 layers x 3 taps x (k_sconv + v_sconv + attn_sconv + mlp_sconv) in bf16 (2 B)
    part_c_chip = (
        NUM_LAYERS
        * SCONV_TAPS
        * (2 * KV_HEADS_PER_CHIP * HEAD_DIM * 2 + 2 * HIDDEN_SIZE * 2)
        if prefix_len > 0
        else 0
    )

    total_chip = part_g_chip + part_w_chip + part_c_chip
    total_cluster = total_chip * num_chips

    naive_bf16_cluster = (
        NUM_LAYERS * (KV_HEADS_PER_CHIP * num_chips) * padded_tokens * BF16_KV_BYTES_PER_HEAD_TOKEN
    )
    naive_same_cluster = (
        NUM_LAYERS * (KV_HEADS_PER_CHIP * num_chips) * padded_tokens * g_bytes_per_head_tok
    )

    comp_bf16 = (naive_bf16_cluster / total_cluster) if total_cluster > 0 else 1.0
    share_same = (total_cluster / naive_same_cluster) if naive_same_cluster > 0 else 0.0

    # Latency calculations (SI GB/s: 1e9 B/s -> ms)
    nvme_ms = (total_cluster / (nvme_gb_s_cluster * 1e9)) * 1e3
    pcie_ms = (total_chip / (pcie_gb_s_per_chip * 1e9)) * 1e3
    pipelined_ms = max(nvme_ms, pcie_ms)
    sequential_ms = nvme_ms + pcie_ms
    r2_ms = (total_cluster / (r2_gb_s_cluster * 1e9)) * 1e3
    r2_total_ms = max(r2_ms, pcie_ms)

    return BundleEstimate(
        prefix_len=prefix_len,
        kv_format=kv_format,
        num_chips=num_chips,
        num_global_pages=num_pages,
        part_g_bytes_per_chip=part_g_chip,
        part_w_bytes_per_chip=part_w_chip,
        part_c_bytes_per_chip=part_c_chip,
        total_bytes_per_chip=total_chip,
        total_bytes_cluster=total_cluster,
        naive_bf16_full_kv_bytes_cluster=naive_bf16_cluster,
        naive_same_format_full_kv_bytes_cluster=naive_same_cluster,
        compression_vs_naive_bf16=comp_bf16,
        share_vs_naive_same_format=share_same,
        nvme_read_ms=nvme_ms,
        pcie_h2d_ms=pcie_ms,
        pipelined_nvme_restore_ms=pipelined_ms,
        sequential_nvme_restore_ms=sequential_ms,
        r2_download_ms=r2_ms,
        r2_total_restore_ms=r2_total_ms,
    )


__all__ = [
    "AttachedPrefixBundle",
    "BUNDLE_FORMAT_VERSION",
    "BundleError",
    "BundleEstimate",
    "BundleIntegrityError",
    "BundleManifest",
    "BundleMismatchError",
    "BundlePartEntry",
    "BundlePin",
    "ChipPrefixState",
    "DEFAULT_FWHT_N_ROT",
    "DEFAULT_NVME_GB_S_CLUSTER",
    "DEFAULT_R2_GB_S_CLUSTER",
    "KVFormat",
    "LoadedPrefixBundle",
    "MANIFEST_FILENAME",
    "SUPPORTED_KV_FORMATS",
    "attach_bundle_to_session_manager",
    "dequantize_kv_fwht_int4_np",
    "detach_bundle_from_session_manager",
    "estimate_bundle_size_and_load_ms",
    "extract_chip_prefix_state",
    "fork_session_from_bundle",
    "fwht_rotate_np",
    "hash_prefix_token_ids",
    "load_prefix_bundle",
    "quantize_kv_fwht_int4_np",
    "save_prefix_bundle",
]
