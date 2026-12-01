"""Configurable `torad-tpu-serve` CLI & production FastAPI/Uvicorn server for Inkling 2 Small.

Serves OpenAI-compatible (`/v1/models`, `/v1/chat/completions` JSON + SSE) and Anthropic-compatible
(`/v1/messages` JSON + SSE) APIs plus `/health` and `/metrics` backed by `Inkling2ServingEngine`,
`KVSessionManager`, and `Inkling2Tokenizer`.

Key production features:
  - Zero hardcoded gateway IPs: defaults to `127.0.0.1:8090` and accepts `--host` / `TORAD_TPU_HOST`
    and `--port` / `TORAD_TPU_PORT` (e.g. `--host 172.17.0.1 --port 8090` behind a Docker gateway).
  - Configurable context length (`--max-context` / `TORAD_TPU_MAX_CONTEXT`, default 294,912).
  - Configurable shared system-prompt prefix (`--system-prefix-file` / `TORAD_TPU_SYSTEM_PREFIX_FILE`)
    prefilled once at startup and permanently pinned in `RadixPrefixCache` across all sessions, plus
    optional `--prefix-bundle` (`TORAD_TPU_PREFIX_BUNDLE`) for persisted 291K prefix bundles.
  - True active-only continuous batching (`ContinuousBatchingCoordinator`): a dedicated background
    scheduler coalesces all concurrent in-flight HTTP requests (streaming and non-streaming, OpenAI
    and Anthropic mixed) into the same `engine.step()` decode batch, while idle/paused sessions
    consume zero decode compute and zero attention bandwidth.
"""

import argparse
import asyncio
import contextlib
import hmac
import json
import math
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Literal, Mapping, Optional, Sequence, Tuple

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from models.inkling2_small.serving.engine import (
    ActiveRequest,
    EngineConfig,
    GenerationRequest,
    Inkling2ServingEngine,
    LocalMockRunner,
    ParsedAPIRequest,
    ServingAPIHandler,
    TPUv5pRunner,
    TPUv5pRunnerConfig,
    _canonical_json,
    _extract_output_blocks,
    _format_sse,
)
from models.inkling2_small.serving.kv_session_manager import (
    KVSessionManager,
    PAGE_SIZE,
    PagedKVPool,
    SWA_RING_PAGES,
)
from models.inkling2_small.serving.prefix_bundle import (
    MANIFEST_FILENAME as PREFIX_BUNDLE_MANIFEST_FILENAME,
    AttachedPrefixBundle,
    BundlePin,
    attach_bundle_to_session_manager,
    hash_prefix_token_ids,
)
from models.inkling2_small.serving.tokenizer_adapter import (
    Inkling2Tokenizer,
    extract_text_and_tool_calls,
)
from models.inkling2_small.spec import V5P_NUM_CHIPS

KV_MODES: Tuple[str, ...] = (
    "adaptive_fwht_int4",
    "adaptive_k8v4",
    "hybrid_int4",
    "int8",
    "int4",
    "bf16",
)
V2_MANIFEST_FORMAT = "inkling2_tpu_v5p_shards_v2"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8090
DEFAULT_MAX_CONTEXT = 294912  # 288 Ki tokens (291K+ capable)
DEFAULT_CHUNK_SIZE = 2048
DEFAULT_MAX_BATCH_SIZE = 32
DEFAULT_GLOBAL_KV_PAGES = 1280
DEFAULT_DRAFT_DEPTH = 7
DEFAULT_MODEL_ID = "inkling-2-small"


@dataclass(frozen=True)
class ServerConfig:
    """Resolved CLI + environment configuration for `torad-tpu-serve`."""

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    model: Optional[str] = None
    tokenizer: Optional[str] = None
    dspark: Optional[str] = None
    draft_depth: int = DEFAULT_DRAFT_DEPTH
    kv_mode: str = "adaptive_fwht_int4"
    max_context: int = DEFAULT_MAX_CONTEXT
    chunk_size: int = DEFAULT_CHUNK_SIZE
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
    global_kv_pages: int = DEFAULT_GLOBAL_KV_PAGES
    system_prefix_file: Optional[str] = None
    inject_system_prefix: bool = False
    prefix_bundle: Optional[str] = None
    api_key: Optional[str] = None
    exported_dir: Optional[str] = None
    mock: bool = False
    model_id: str = DEFAULT_MODEL_ID
    log_level: str = "info"
    idle_offload_ttl_s: float = 1800.0
    host_kv_gb: float = 128.0

    @property
    def runtime_mode(self) -> Literal["mock", "tpu_v5p"]:
        return "mock" if self.mock else "tpu_v5p"

    @property
    def is_direct_gguf_v3(self) -> bool:
        if self.mock or not self.model:
            return False
        m = self.model.strip().lower()
        return m.endswith(".gguf") or m.startswith(("http://", "https://", "gs://"))


def _env_bool(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw.strip())


def build_arg_parser(environ: Optional[Mapping[str, str]] = None) -> argparse.ArgumentParser:
    """Build the configurable CLI argument parser with `TORAD_TPU_*` env fallbacks."""
    env = os.environ if environ is None else environ
    default_host = env.get("TORAD_TPU_HOST") or DEFAULT_HOST
    default_port = _env_int(env, "TORAD_TPU_PORT", DEFAULT_PORT)
    default_model = env.get("TORAD_TPU_MODEL") or None
    default_tokenizer = env.get("TORAD_TPU_TOKENIZER") or None
    default_dspark = env.get("TORAD_TPU_DSPARK") or None
    default_draft_depth = _env_int(env, "TORAD_TPU_DRAFT_DEPTH", DEFAULT_DRAFT_DEPTH)
    default_kv_mode = env.get("TORAD_TPU_KV_MODE") or None
    default_max_context = _env_int(env, "TORAD_TPU_MAX_CONTEXT", DEFAULT_MAX_CONTEXT)
    default_chunk_size = _env_int(env, "TORAD_TPU_CHUNK_SIZE", DEFAULT_CHUNK_SIZE)
    default_max_batch = _env_int(env, "TORAD_TPU_MAX_BATCH_SIZE", DEFAULT_MAX_BATCH_SIZE)
    default_global_kv_pages = _env_int(env, "TORAD_TPU_GLOBAL_KV_PAGES", DEFAULT_GLOBAL_KV_PAGES)
    default_sys_prefix_file = env.get("TORAD_TPU_SYSTEM_PREFIX_FILE") or None
    default_inject_sys_prefix = _env_bool(env, "TORAD_TPU_INJECT_SYSTEM_PREFIX", False)
    default_prefix_bundle = env.get("TORAD_TPU_PREFIX_BUNDLE") or None
    default_api_key = env.get("TORAD_TPU_API_KEY") or None
    default_exported_dir = env.get("TORAD_TPU_EXPORTED_DIR") or None
    default_mock = _env_bool(env, "TORAD_TPU_MOCK", False)
    default_model_id = env.get("TORAD_TPU_MODEL_ID") or DEFAULT_MODEL_ID

    parser = argparse.ArgumentParser(
        prog="torad-tpu-serve",
        description=(
            "Inkling 2 Small continuous-batching HTTP server for 4-chip TPU v5p-8 "
            "(OpenAI /v1/chat/completions + Anthropic /v1/messages)."
        ),
    )
    parser.add_argument(
        "--host",
        default=default_host,
        help=f"Bind IP address (env TORAD_TPU_HOST, default {DEFAULT_HOST!r}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=default_port,
        help=f"Bind TCP port (env TORAD_TPU_PORT, default {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--model",
        default=default_model,
        help=(
            "Path or HTTPS URL to Inkling 2 Small .gguf (direct zero-disk TPU v3 boot) "
            "or path to packed 4-chip v2 safetensors shard directory (env TORAD_TPU_MODEL)."
        ),
    )
    parser.add_argument(
        "--tokenizer",
        default=default_tokenizer,
        help="Path or HTTPS URL to HuggingFace tokenizer.json (env TORAD_TPU_TOKENIZER).",
    )
    parser.add_argument(
        "--dspark",
        default=default_dspark,
        help="Optional path or HTTPS URL to Tuned DSpark .gguf (or mtp.safetensors) drafter weights (env TORAD_TPU_DSPARK).",
    )
    parser.add_argument(
        "--draft-depth",
        dest="draft_depth",
        type=int,
        default=default_draft_depth,
        help=f"DSpark speculative draft depth K in [0..15] (0 disables spec dec; env TORAD_TPU_DRAFT_DEPTH, default {DEFAULT_DRAFT_DEPTH}).",
    )
    parser.add_argument(
        "--kv-mode",
        dest="kv_mode",
        choices=KV_MODES,
        default=default_kv_mode,
        help="KV cache precision/layout mode (env TORAD_TPU_KV_MODE, default 'adaptive_fwht_int4').",
    )
    parser.add_argument(
        "--max-context",
        dest="max_context",
        type=int,
        default=default_max_context,
        help=f"Maximum context length in tokens (env TORAD_TPU_MAX_CONTEXT, default {DEFAULT_MAX_CONTEXT}).",
    )
    parser.add_argument(
        "--chunk-size",
        dest="chunk_size",
        type=int,
        default=default_chunk_size,
        help=f"Chunked prefill slice size (env TORAD_TPU_CHUNK_SIZE, default {DEFAULT_CHUNK_SIZE}).",
    )
    parser.add_argument(
        "--max-batch-size",
        dest="max_batch_size",
        type=int,
        default=default_max_batch,
        help=f"Max concurrent active decoding requests per step (env TORAD_TPU_MAX_BATCH_SIZE, default {DEFAULT_MAX_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--global-kv-pages",
        dest="global_kv_pages",
        type=int,
        default=default_global_kv_pages,
        help=f"1024-token global KV pages per chip in direct-GGUF v3 mode (env TORAD_TPU_GLOBAL_KV_PAGES, default {DEFAULT_GLOBAL_KV_PAGES}).",
    )
    parser.add_argument(
        "--system-prefix-file",
        dest="system_prefix_file",
        default=default_sys_prefix_file,
        help=(
            "Optional UTF-8 text file containing a shared system prompt prefix to prefill once at "
            "boot and permanently pin in RadixPrefixCache across all concurrent sessions "
            "(env TORAD_TPU_SYSTEM_PREFIX_FILE)."
        ),
    )
    parser.add_argument(
        "--inject-system-prefix",
        dest="inject_system_prefix",
        action="store_true",
        default=default_inject_sys_prefix,
        help=(
            "When --system-prefix-file is set, automatically prepend that shared system prompt to "
            "requests that omit a system prompt (env TORAD_TPU_INJECT_SYSTEM_PREFIX)."
        ),
    )
    parser.add_argument(
        "--prefix-bundle",
        dest="prefix_bundle",
        default=default_prefix_bundle,
        help=(
            "Optional persisted 291K prefix KV bundle path to warm-load at startup "
            "(env TORAD_TPU_PREFIX_BUNDLE)."
        ),
    )
    parser.add_argument(
        "--api-key",
        dest="api_key",
        default=default_api_key,
        help="Optional Bearer / x-api-key auth token (env TORAD_TPU_API_KEY).",
    )
    parser.add_argument(
        "--exported-dir",
        dest="exported_dir",
        default=default_exported_dir,
        help="Optional directory of pre-exported opaque .jexp TPU v5p binaries (env TORAD_TPU_EXPORTED_DIR).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=default_mock,
        help="Run with LocalMockRunner on CPU ($0 smoke testing without TPU hardware).",
    )
    parser.add_argument(
        "--model-id",
        dest="model_id",
        default=default_model_id,
        help=f"Public model ID returned by /v1/models and responses (default {DEFAULT_MODEL_ID!r}).",
    )
    parser.add_argument(
        "--log-level",
        dest="log_level",
        default=env.get("TORAD_TPU_LOG_LEVEL") or "info",
        choices=("critical", "error", "warning", "info", "debug"),
        help="Uvicorn log level (default 'info').",
    )
    parser.add_argument(
        "--idle-offload-ttl-seconds",
        dest="idle_offload_ttl_s",
        type=float,
        default=float(env.get("TORAD_TPU_IDLE_OFFLOAD_TTL_S") or 1800.0),
        help=(
            "Idle seconds in TPU HBM3 before automatically offloading context to Host DDR5 RAM "
            "(env TORAD_TPU_IDLE_OFFLOAD_TTL_S, default 1800 = 30 min; <=0 disables)."
        ),
    )
    parser.add_argument(
        "--host-kv-gb",
        dest="host_kv_gb",
        type=float,
        default=float(env.get("TORAD_TPU_HOST_KV_GB") or 128.0),
        help=(
            "Host DDR5 RAM budget in GiB for Tier-2 offloaded KV pages "
            "(env TORAD_TPU_HOST_KV_GB, default 128.0; 0 disables)."
        ),
    )
    return parser


def parse_server_args(
    argv: Optional[Sequence[str]] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> ServerConfig:
    """Parse CLI arguments + environment overrides into a validated `ServerConfig`."""
    parser = build_arg_parser(environ=environ)
    ns = parser.parse_args(list(argv) if argv is not None else None)
    if ns.port < 0 or ns.port > 65535:
        raise ValueError(f"--port must be in [0, 65535], got {ns.port}")
    if ns.max_context <= 0:
        raise ValueError(f"--max-context must be positive, got {ns.max_context}")
    if ns.chunk_size <= 0:
        raise ValueError(f"--chunk-size must be positive, got {ns.chunk_size}")
    if ns.max_batch_size <= 0:
        raise ValueError(f"--max-batch-size must be positive, got {ns.max_batch_size}")
    if ns.draft_depth < 0 or ns.draft_depth > 15:
        raise ValueError(f"--draft-depth must be in [0, 15], got {ns.draft_depth}")

    is_direct_v3 = (
        not bool(ns.mock)
        and bool(ns.model)
        and (
            str(ns.model).strip().lower().endswith(".gguf")
            or str(ns.model).strip().lower().startswith(("http://", "https://", "gs://"))
        )
    )
    resolved_kv_mode = ns.kv_mode
    if resolved_kv_mode is None:
        resolved_kv_mode = "int8" if is_direct_v3 else "adaptive_fwht_int4"
    elif is_direct_v3 and resolved_kv_mode not in ("int8", "int4", "hybrid_int4"):
        raise ValueError(
            f"Unsupported --kv-mode={resolved_kv_mode!r} for direct-GGUF v3 serving; "
            f"supported modes are ('int8', 'int4', 'hybrid_int4')."
        )

    return ServerConfig(
        host=str(ns.host),
        port=int(ns.port),
        model=ns.model,
        tokenizer=ns.tokenizer,
        dspark=ns.dspark,
        draft_depth=int(ns.draft_depth),
        kv_mode=str(resolved_kv_mode),
        max_context=int(ns.max_context),
        chunk_size=int(ns.chunk_size),
        max_batch_size=int(ns.max_batch_size),
        global_kv_pages=int(ns.global_kv_pages),
        system_prefix_file=ns.system_prefix_file,
        inject_system_prefix=bool(ns.inject_system_prefix),
        prefix_bundle=ns.prefix_bundle,
        api_key=ns.api_key if ns.api_key else None,
        exported_dir=ns.exported_dir,
        mock=bool(ns.mock),
        model_id=str(ns.model_id),
        log_level=str(ns.log_level),
        idle_offload_ttl_s=float(ns.idle_offload_ttl_s),
        host_kv_gb=float(ns.host_kv_gb),
    )


def load_v2_shard_manifest(
    model_dir: str | Path,
    *,
    expected_num_chips: Optional[int] = V5P_NUM_CHIPS,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Load and validate a packed 4-chip v2 safetensors shard directory at boot."""
    root = Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Model shard directory not found: {root}")
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Shard manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid manifest JSON in {manifest_path}: expected object.")

    fmt = manifest.get("format")
    if fmt != V2_MANIFEST_FORMAT:
        raise ValueError(
            f"Unsupported shard manifest format {fmt!r}; expected {V2_MANIFEST_FORMAT!r}."
        )

    num_chips = int(manifest.get("num_chips", -1))
    if num_chips <= 0:
        raise ValueError(f"Invalid num_chips={num_chips} in {manifest_path}")
    if expected_num_chips is not None and num_chips != expected_num_chips:
        raise ValueError(
            f"Shard manifest num_chips={num_chips} != expected {expected_num_chips}"
        )

    layers_packed = manifest.get("layers_packed")
    if not isinstance(layers_packed, list) or not layers_packed:
        raise ValueError(f"Shard manifest has empty or missing layers_packed in {manifest_path}")

    shards = manifest.get("shards")
    if not isinstance(shards, dict):
        raise ValueError(f"Shard manifest missing 'shards' map in {manifest_path}")

    for chip in range(num_chips):
        chip_key = f"chip_{chip}"
        if chip_key not in shards:
            raise ValueError(f"Shard manifest missing entry for {chip_key!r}")
        chip_entry = shards[chip_key]
        if not isinstance(chip_entry, dict):
            raise ValueError(f"Invalid shard entry for {chip_key!r}")

        if verify_files:
            globals_info = chip_entry.get("globals")
            if isinstance(globals_info, dict) and globals_info.get("path"):
                g_file = root / str(globals_info["path"])
                if not g_file.is_file() or g_file.stat().st_size == 0:
                    raise FileNotFoundError(f"Missing or empty global shard: {g_file}")

            layers_map = chip_entry.get("layers") or {}
            for layer_id in layers_packed:
                l_entry = layers_map.get(str(layer_id))
                if not isinstance(l_entry, dict) or not l_entry.get("path"):
                    raise ValueError(f"Missing layer {layer_id} shard entry for {chip_key}")
                l_file = root / str(l_entry["path"])
                if not l_file.is_file() or l_file.stat().st_size == 0:
                    raise FileNotFoundError(f"Missing or empty layer shard: {l_file}")

    return manifest


def load_exported_v5p_manifest(exported_dir: str | Path) -> dict[str, Any]:
    """Validate an `exported_v5p/` directory containing opaque `.jexp` TPU v5p blobs."""
    root = Path(exported_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Exported kernel directory not found: {root}")
    manifest_path = root / "export_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        kernels = manifest.get("kernels") or {}
        for kname, info in kernels.items():
            blob_path = root / str(info["file"])
            if not blob_path.is_file() or blob_path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing exported kernel blob for {kname!r}: {blob_path}")
        return manifest

    blobs = sorted(root.glob("*.jexp"))
    return {
        "target": "v5p",
        "kernels": {
            p.stem: {"file": p.name, "bytes": p.stat().st_size}
            for p in blobs
        },
    }


def _discover_default_exported_dir() -> Optional[Path]:
    """Check `<bundle_dir>/exported_v5p` or `<exe_dir>/exported_v5p` in a packaged binary bundle."""
    bundle_env = os.environ.get("TORAD_TPU_BUNDLE_DIR")
    if bundle_env:
        cand = Path(bundle_env) / "exported_v5p"
        if cand.is_dir() and any(cand.glob("*.jexp")):
            return cand
    try:
        cand = Path(sys.executable).resolve().parent / "exported_v5p"
        if cand.is_dir() and any(cand.glob("*.jexp")):
            return cand
    except Exception:
        pass
    return None


def warm_system_prefix_file(
    engine: Inkling2ServingEngine,
    tokenizer: Inkling2Tokenizer,
    prefix_file: str | Path,
) -> Tuple[str, dict[str, Any]]:
    """Read a shared system prompt file, format it canonically, prefill once, and pin its pages."""
    p = Path(prefix_file)
    if not p.is_file():
        raise FileNotFoundError(f"System prefix file not found: {p}")
    raw_text = p.read_text(encoding="utf-8")
    formatted = f"<|system|>\n{raw_text}\n<|/system|>\n"
    tok_ids = tokenizer.encode(formatted)
    info = engine.warm_and_pin_prefix(tok_ids)
    return raw_text, info


def attach_prefix_bundle_at_boot(
    engine: Inkling2ServingEngine,
    tokenizer: Inkling2Tokenizer,
    bundle_dir: str | Path,
    *,
    kv_mode: str,
    system_prefix_file: Optional[str | Path] = None,
) -> AttachedPrefixBundle:
    """Cryptographically verify and attach a persisted 4-part prefix KV bundle at server boot."""
    bdir = Path(bundle_dir)
    manifest_path = bdir / PREFIX_BUNDLE_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Prefix bundle manifest not found: {manifest_path}")
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if system_prefix_file is not None:
        raw_text = Path(system_prefix_file).read_text(encoding="utf-8")
        tok_ids = tokenizer.encode(f"<|system|>\n{raw_text}\n<|/system|>\n")
    else:
        tok_json = bdir / "prefix_tokens.json"
        if not tok_json.is_file():
            raise FileNotFoundError(
                f"Prefix bundle requires --system-prefix-file or {tok_json} containing token IDs."
            )
        tok_ids = [int(t) for t in json.loads(tok_json.read_text(encoding="utf-8"))]

    expected_kv_format: Literal["int8", "fwht_int4"] = (
        "fwht_int4" if kv_mode in ("adaptive_fwht_int4", "adaptive_k8v4") else "int8"
    )
    expected_pin = BundlePin(
        model_revision=str(raw_manifest.get("model_revision", "")),
        pack_recipe=str(raw_manifest.get("pack_recipe", "")),
        tokenizer_sha256=str(raw_manifest.get("tokenizer_sha256", "")),
        template_sha256=str(raw_manifest.get("template_sha256", "")),
        kv_format=expected_kv_format,
        token_ids_sha256=hash_prefix_token_ids(tok_ids),
    )
    attached = attach_bundle_to_session_manager(
        engine.kv_manager,
        bdir,
        token_ids=tok_ids,
        expected_pin=expected_pin,
        chip_id=0,
        pin_in_cache=True,
    )
    # Reflect attached bundle pages in engine prefix-cache metrics
    for h in attached.full_block_hashes:
        if h not in engine._pinned_system_prefix_hashes:
            engine._pinned_system_prefix_hashes.append(h)
    engine._pinned_system_prefix_tokens = (
        len(engine._pinned_system_prefix_hashes) * engine.kv_manager.pool.page_size
    )
    return attached


def build_serving_components(
    config: ServerConfig,
) -> Tuple[Inkling2ServingEngine, Inkling2Tokenizer, Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """Construct `(engine, tokenizer, shard_manifest, exported_manifest)` from `ServerConfig`."""
    tokenizer = Inkling2Tokenizer(config.tokenizer)

    global_kv_dtype: Literal["int8", "int4"] = (
        "int4" if config.kv_mode in ("adaptive_fwht_int4", "adaptive_k8v4") else "int8"
    )
    prefer_fwht = config.kv_mode in ("adaptive_fwht_int4", "adaptive_k8v4")

    exported_manifest: Optional[dict[str, Any]] = None
    exp_dir_raw = config.exported_dir
    if exp_dir_raw is None:
        auto_dir = _discover_default_exported_dir()
        if auto_dir is not None:
            exp_dir_raw = str(auto_dir)
    if exp_dir_raw is not None:
        os.environ["TORAD_TPU_EXPORTED_DIR"] = str(Path(exp_dir_raw).resolve())
        exported_manifest = load_exported_v5p_manifest(exp_dir_raw)

    shard_manifest: Optional[dict[str, Any]] = None

    if config.mock:
        if config.model is not None:
            shard_manifest = load_v2_shard_manifest(config.model)
        # Lightweight in-memory KV pool sized for fast $0 CPU smoke + concurrent batching tests
        pool = PagedKVPool(
            num_global_pages=128,
            num_local_pages=SWA_RING_PAGES * 16,
            num_global_layers=2,
            num_local_layers=2,
            h_kv=2,
            page_size=PAGE_SIZE,
            head_dim=128,
            global_kv_dtype=global_kv_dtype,
            allocate_storage=True,
        )
        kv_manager = KVSessionManager(pool, hidden_size=256)
        runner: Any = LocalMockRunner(tokenizer=tokenizer)
    else:
        if not config.model:
            raise ValueError(
                "TPU v5p serving mode requires --model (or TORAD_TPU_MODEL) pointing to "
                "packed 4-chip v2 safetensors shards, or pass --mock for CPU smoke mode."
            )
        shard_manifest = load_v2_shard_manifest(config.model)
        if config.dspark is not None and not Path(config.dspark).is_file():
            raise FileNotFoundError(f"DSpark weights file not found: {config.dspark}")

        max_pages = max(256, math.ceil(config.max_context / PAGE_SIZE))
        pool = PagedKVPool(
            num_global_pages=max_pages,
            num_local_pages=SWA_RING_PAGES * max(32, config.max_batch_size),
            global_kv_dtype=global_kv_dtype,
            allocate_storage=False,
        )
        kv_manager = KVSessionManager(pool)
        tpu_cfg = TPUv5pRunnerConfig(
            shard_dir=config.model,
            num_chips=int(shard_manifest["num_chips"]),
            global_kv_dtype=global_kv_dtype,
            use_dspark=config.dspark is not None,
            dspark_weights_path=config.dspark,
            chunk_size=config.chunk_size,
            vocab_size=tokenizer.vocab_size,
        )
        runner = TPUv5pRunner(tpu_cfg)
        runner.load_manifest()

    engine_cfg = EngineConfig(
        model_name=config.model_id,
        max_context=config.max_context,
        chunk_size=config.chunk_size,
        max_decode_batch_size=config.max_batch_size,
        prefer_adaptive_fwht_int4=prefer_fwht,
        enable_dspark=config.dspark is not None,
        eos_token_id=tokenizer.eos_token_id,
    )
    engine = Inkling2ServingEngine(
        kv_manager=kv_manager,
        runner=runner,
        tokenizer=tokenizer,
        config=engine_cfg,
    )

    if config.prefix_bundle:
        attach_prefix_bundle_at_boot(
            engine,
            tokenizer,
            config.prefix_bundle,
            kv_mode=config.kv_mode,
            system_prefix_file=config.system_prefix_file,
        )
    elif config.system_prefix_file:
        warm_system_prefix_file(engine, tokenizer, config.system_prefix_file)

    return engine, tokenizer, shard_manifest, exported_manifest


# ---------------------------------------------------------------------------
# True Active-Only Continuous-Batching HTTP Coordinator
# ---------------------------------------------------------------------------
class _ManagedRequest:
    """In-flight HTTP request tracked by `ContinuousBatchingCoordinator`."""

    __slots__ = ("parsed", "event_queue", "active_req", "emitted_count")

    def __init__(self, parsed: ParsedAPIRequest) -> None:
        self.parsed = parsed
        self.event_queue: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
        self.active_req: Optional[ActiveRequest] = None
        self.emitted_count: int = 0


class ContinuousBatchingCoordinator:
    """Dedicated single-writer background scheduler that coalesces concurrent HTTP requests.

    Unlike a naive lock around `handle_openai_chat_completions(...)` (which runs one HTTP request
    to completion before admitting the next), this coordinator:
      1. Lets HTTP handlers parse and submit requests concurrently without blocking on `step()`.
      2. Drains ALL newly arrived requests before every `engine.step()`, admitting them into the
         same continuous-batching scheduler tick.
      3. Steps ONLY currently active decoding/prefilling requests (paused/idle sessions never enter
         `_decode_active`, so throughput scales by active decodes, never by total open sessions).
      4. Streams incremental token deltas to each request's queue immediately after every step.
    """

    def __init__(
        self,
        engine: Inkling2ServingEngine,
        *,
        coalesce_window_ms: float = 0.0,
    ) -> None:
        self.engine = engine
        self.coalesce_window_s = max(0.0, float(coalesce_window_ms) / 1000.0)
        self._cond = threading.Condition()
        self._step_lock = threading.Lock()
        self._pending: list[_ManagedRequest] = []
        self._active: list[_ManagedRequest] = []
        self._stop_requested = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        with self._cond:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_requested = False
            self._thread = threading.Thread(
                target=self._run_loop,
                name="torad-tpu-continuous-batcher",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._cond:
            self._stop_requested = True
            self._cond.notify_all()
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        with self._cond:
            self._thread = None

    def submit(self, parsed: ParsedAPIRequest) -> _ManagedRequest:
        handle = _ManagedRequest(parsed)
        self.start()
        with self._cond:
            self._pending.append(handle)
            self._cond.notify()
        return handle

    def run_to_completion(self, parsed: ParsedAPIRequest) -> ActiveRequest:
        """Submit a non-streaming request into the live batcher and await its `ActiveRequest`."""
        handle = self.submit(parsed)
        while True:
            ev_type, ev_val = handle.event_queue.get()
            if ev_type == "error":
                raise ev_val
            if ev_type == "done":
                return ev_val

    def snapshot_health(self, api_handler: ServingAPIHandler) -> dict[str, Any]:
        with self._step_lock:
            return api_handler.handle_health()

    def snapshot_metrics(self, api_handler: ServingAPIHandler) -> dict[str, Any]:
        with self._step_lock:
            return api_handler.handle_metrics()

    def _run_loop(self) -> None:
        while True:
            with self._cond:
                while not self._stop_requested and not self._pending and not self._active:
                    self._cond.wait(timeout=0.25)
                if self._stop_requested and not self._pending and not self._active:
                    return
                # Optional tiny coalescing window when transitioning from idle -> active
                if self.coalesce_window_s > 0.0 and self._pending and not self._active:
                    self._cond.wait(timeout=self.coalesce_window_s)
                new_subs = self._pending
                self._pending = []

            # 1. Admit ALL newly arrived HTTP requests together before stepping
            for handle in new_subs:
                try:
                    with self._step_lock:
                        req = self.engine.submit_turn(
                            GenerationRequest(
                                session_id=handle.parsed.session_id,
                                token_ids=handle.parsed.token_ids,
                                max_tokens=handle.parsed.max_tokens,
                                temperature=handle.parsed.temperature,
                                stop_sequences=handle.parsed.stop_sequences,
                                cache_prefix_hint=handle.parsed.cache_prefix_hint,
                            )
                        )
                    handle.active_req = req
                    handle.event_queue.put(("started", req))
                    self._active.append(handle)
                except Exception as exc:
                    handle.event_queue.put(("error", exc))

            if not self._active:
                continue

            # 2. Execute ONE active-only continuous-batching step across all active requests
            try:
                with self._step_lock:
                    self.engine.step()
            except Exception as exc:
                for handle in self._active:
                    handle.event_queue.put(("error", exc))
                self._active.clear()
                continue

            # 3. Broadcast newly emitted tokens & completion events immediately
            still_active: list[_ManagedRequest] = []
            for handle in self._active:
                req = handle.active_req
                assert req is not None
                n_gen = len(req.generated_tokens)
                if n_gen > handle.emitted_count:
                    delta_toks = list(req.generated_tokens[handle.emitted_count : n_gen])
                    handle.emitted_count = n_gen
                    handle.event_queue.put(("tokens", delta_toks))
                if req.finished:
                    handle.event_queue.put(("done", req))
                else:
                    still_active.append(handle)
            self._active = still_active


# ---------------------------------------------------------------------------
# Response formatters (OpenAI & Anthropic JSON + SSE over `ContinuousBatchingCoordinator`)
# ---------------------------------------------------------------------------
def _format_openai_completion_json(
    req: ActiveRequest,
    parsed: ParsedAPIRequest,
    tokenizer: Inkling2Tokenizer,
) -> dict[str, Any]:
    raw_text = tokenizer.decode(req.generated_tokens)
    blocks, stop_reason = _extract_output_blocks(
        raw_text, req.finish_reason, req.matched_stop_sequence
    )
    text_parts = [b["text"] for b in blocks if b["type"] == "text" and b["text"]]
    tool_calls = [
        {
            "id": b["id"],
            "type": "function",
            "function": {"name": b["name"], "arguments": _canonical_json(b["input"])},
        }
        for b in blocks
        if b["type"] == "tool_use"
    ]
    if stop_reason == "tool_use":
        oai_finish = "tool_calls"
    elif stop_reason == "max_tokens":
        oai_finish = "length"
    else:
        oai_finish = "stop"

    msg_obj: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text_parts) if text_parts else (None if tool_calls else ""),
    }
    if tool_calls:
        msg_obj["tool_calls"] = tool_calls

    prompt_toks = req.prompt_tokens_total
    comp_toks = len(req.generated_tokens)
    result = {
        "id": f"chatcmpl-{req.request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": parsed.model,
        "choices": [
            {
                "index": 0,
                "message": msg_obj,
                "finish_reason": oai_finish,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "total_tokens": prompt_toks + comp_toks,
            "prompt_tokens_details": {
                "cached_tokens": req.cached_prefix_tokens,
            },
        },
    }
    return _enrich_openai_tool_calls(result)


def _format_anthropic_message_json(
    req: ActiveRequest,
    parsed: ParsedAPIRequest,
    tokenizer: Inkling2Tokenizer,
) -> dict[str, Any]:
    raw_text = tokenizer.decode(req.generated_tokens)
    blocks, stop_reason = _extract_output_blocks(
        raw_text, req.finish_reason, req.matched_stop_sequence
    )
    return {
        "id": f"msg_{req.request_id}",
        "type": "message",
        "role": "assistant",
        "model": parsed.model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": req.matched_stop_sequence,
        "usage": {
            "input_tokens": req.uncached_input_tokens,
            "cache_creation_input_tokens": req.cache_creation_tokens,
            "cache_read_input_tokens": req.cached_prefix_tokens,
            "output_tokens": len(req.generated_tokens),
        },
    }


def _check_api_key(request: Request, expected_api_key: Optional[str]) -> Optional[JSONResponse]:
    """Validate optional Bearer or `x-api-key` credential using constant-time comparison."""
    if not expected_api_key:
        return None
    presented: Optional[str] = None
    auth_hdr = request.headers.get("authorization")
    if auth_hdr:
        parts = auth_hdr.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            presented = parts[1].strip()
    if presented is None:
        x_key = request.headers.get("x-api-key")
        if x_key:
            presented = x_key.strip()

    if presented is None or not hmac.compare_digest(presented, expected_api_key):
        return JSONResponse(
            status_code=401,
            content={
                "error": {
                    "type": "authentication_error",
                    "message": "Invalid or missing API key.",
                }
            },
        )
    return None


def _enrich_openai_tool_calls(result: dict[str, Any]) -> dict[str, Any]:
    """Ensure OpenAI JSON tool_calls blocks (if emitted in content) are lifted into `tool_calls`."""
    choices = result.get("choices")
    if not isinstance(choices, list) or not choices:
        return result
    msg = choices[0].get("message")
    if not isinstance(msg, dict) or msg.get("tool_calls"):
        return result
    content = msg.get("content")
    if not isinstance(content, str) or not content:
        return result
    clean_text, parsed_calls = extract_text_and_tool_calls(content)
    if parsed_calls:
        msg["content"] = clean_text if clean_text else None
        msg["tool_calls"] = [
            {
                "id": c["id"],
                "type": "function",
                "function": c["function"],
            }
            for c in parsed_calls
        ]
        choices[0]["finish_reason"] = "tool_calls"
    return result


def create_fastapi_app(
    engine: Inkling2ServingEngine,
    tokenizer: Inkling2Tokenizer,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    kv_mode: str = "adaptive_fwht_int4",
    max_context: int = DEFAULT_MAX_CONTEXT,
    mode: Literal["tpu_v5p", "mock"] = "mock",
    api_key: Optional[str] = None,
    shard_manifest: Optional[dict[str, Any]] = None,
    exported_manifest: Optional[dict[str, Any]] = None,
    system_prefix_text: Optional[str] = None,
    inject_system_prefix: bool = False,
    coalesce_window_ms: float = 0.0,
) -> FastAPI:
    """Create the FastAPI application serving OpenAI + Anthropic endpoints over `engine`."""
    api_handler = ServingAPIHandler(engine)
    coordinator = ContinuousBatchingCoordinator(engine, coalesce_window_ms=coalesce_window_ms)

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        coordinator.start()
        try:
            yield
        finally:
            coordinator.stop()

    app = FastAPI(
        title="torad-tpu-serve (Inkling 2 Small)",
        version="2.0.0",
        docs_url=None,
        redoc_url=None,
        lifespan=_lifespan,
    )
    created_ts = int(time.time())
    exported_kernel_names = (
        sorted((exported_manifest.get("kernels") or {}).keys())
        if isinstance(exported_manifest, dict)
        else []
    )

    app.state.engine = engine
    app.state.tokenizer = tokenizer
    app.state.api_handler = api_handler
    app.state.coordinator = coordinator
    app.state.model_id = model_id
    app.state.kv_mode = kv_mode
    app.state.max_context = max_context
    app.state.mode = mode
    app.state.shard_manifest = shard_manifest
    app.state.exported_manifest = exported_manifest
    app.state.system_prefix_text = system_prefix_text
    app.state.inject_system_prefix = inject_system_prefix

    @app.get("/health")
    def health() -> dict[str, Any]:
        base = coordinator.snapshot_health(api_handler)
        met = coordinator.snapshot_metrics(api_handler)
        pc = met.get("prefix_cache") or {}
        return {
            **base,
            "status": "ok",
            "model": model_id,
            "kv_mode": kv_mode,
            "max_context": int(max_context),
            "mode": mode,
            "continuous_batching": True,
            "pinned_system_prefix_pages": int(pc.get("pinned_system_prefix_pages", 0)),
            "pinned_system_prefix_tokens": int(pc.get("pinned_system_prefix_tokens", 0)),
            "tokenizer_backend": tokenizer.backend,
            "exported_kernels": len(exported_kernel_names),
        }

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        data = coordinator.snapshot_metrics(api_handler)
        data["kv_mode"] = kv_mode
        data["max_context"] = int(max_context)
        data["mode"] = mode
        data["continuous_batching"] = True
        return data

    @app.get("/v1/models")
    def list_models(request: Request) -> JSONResponse:
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        return JSONResponse(
            content={
                "object": "list",
                "data": [
                    {
                        "id": model_id,
                        "object": "model",
                        "created": created_ts,
                        "owned_by": "torad-labs",
                        "max_context": int(max_context),
                        "kv_mode": kv_mode,
                        "mode": mode,
                    }
                ],
            }
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        try:
            payload = await request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": f"Invalid JSON: {exc}"}},
            )
        if not isinstance(payload, dict) or not payload.get("messages"):
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "invalid_request_error",
                        "message": "OpenAI /v1/chat/completions payload must include non-empty `messages`.",
                    }
                },
            )
        payload = dict(payload)
        payload.setdefault("model", model_id)
        if inject_system_prefix and system_prefix_text:
            msgs = list(payload["messages"])
            has_leading_sys = bool(
                msgs and str(msgs[0].get("role", "")) in ("system", "developer")
            )
            if not has_leading_sys:
                payload["messages"] = [
                    {"role": "system", "content": system_prefix_text},
                    *msgs,
                ]

        hdrs = dict(request.headers.items())
        try:
            parsed = api_handler.parse_openai_chat_request(payload, headers=hdrs)
            if len(parsed.token_ids) > int(max_context):
                raise ValueError(
                    f"Prompt length {len(parsed.token_ids)} exceeds configured max_context={int(max_context)}."
                )
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )

        if parsed.stream:
            handle = coordinator.submit(parsed)
            ev_type, ev_val = await asyncio.to_thread(handle.event_queue.get)
            if ev_type == "error":
                return JSONResponse(
                    status_code=400,
                    content={"error": {"type": "invalid_request_error", "message": str(ev_val)}},
                )
            req: ActiveRequest = ev_val

            async def _stream_oai() -> AsyncIterator[str]:
                cmpl_id = f"chatcmpl-{req.request_id}"
                created = int(time.time())
                yield "data: " + json.dumps(
                    {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": parsed.model,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                ) + "\n\n"

                done_req = req
                while True:
                    et, ev = await asyncio.to_thread(handle.event_queue.get)
                    if et == "tokens":
                        delta_text = tokenizer.decode(ev)
                        if delta_text:
                            yield "data: " + json.dumps(
                                {
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": parsed.model,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"content": delta_text},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                            ) + "\n\n"
                    elif et == "done":
                        done_req = ev
                        break
                    elif et == "error":
                        break

                oai_finish = "length" if done_req.finish_reason == "max_tokens" else "stop"
                prompt_toks = done_req.prompt_tokens_total
                comp_toks = len(done_req.generated_tokens)
                yield "data: " + json.dumps(
                    {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": parsed.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": oai_finish}],
                        "usage": {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": comp_toks,
                            "total_tokens": prompt_toks + comp_toks,
                            "prompt_tokens_details": {"cached_tokens": done_req.cached_prefix_tokens},
                        },
                    }
                ) + "\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                _stream_oai(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        try:
            done_req = await asyncio.to_thread(coordinator.run_to_completion, parsed)
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        return JSONResponse(content=_format_openai_completion_json(done_req, parsed, tokenizer))

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request) -> Any:
        auth_err = _check_api_key(request, api_key)
        if auth_err is not None:
            return auth_err
        try:
            payload = await request.json()
        except Exception as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": f"Invalid JSON: {exc}"}},
            )
        if not isinstance(payload, dict) or not payload.get("messages"):
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "type": "invalid_request_error",
                        "message": "Anthropic /v1/messages payload must include non-empty `messages`.",
                    }
                },
            )
        payload = dict(payload)
        payload.setdefault("model", model_id)
        if inject_system_prefix and system_prefix_text and not payload.get("system"):
            payload["system"] = system_prefix_text

        hdrs = dict(request.headers.items())
        try:
            parsed = api_handler.parse_anthropic_messages_request(payload, headers=hdrs)
            if len(parsed.token_ids) > int(max_context):
                raise ValueError(
                    f"Prompt length {len(parsed.token_ids)} exceeds configured max_context={int(max_context)}."
                )
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )

        if parsed.stream:
            handle = coordinator.submit(parsed)
            ev_type, ev_val = await asyncio.to_thread(handle.event_queue.get)
            if ev_type == "error":
                return JSONResponse(
                    status_code=400,
                    content={"error": {"type": "invalid_request_error", "message": str(ev_val)}},
                )
            req: ActiveRequest = ev_val

            async def _stream_anth() -> AsyncIterator[str]:
                msg_id = f"msg_{req.request_id}"
                yield _format_sse(
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": parsed.model,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {
                                "input_tokens": req.uncached_input_tokens,
                                "cache_creation_input_tokens": req.cache_creation_tokens,
                                "cache_read_input_tokens": req.cached_prefix_tokens,
                                "output_tokens": 0,
                            },
                        },
                    },
                )

                tag = "<tool_use>"
                text_block_open = False
                buffered_for_tool = False
                emitted_text = ""
                pending_buf = ""

                def _holdback_len(buf: str) -> int:
                    max_k = min(len(buf), len(tag) - 1)
                    for k in range(max_k, 0, -1):
                        if buf.endswith(tag[:k]):
                            return k
                    return 0

                done_req = req
                while True:
                    et, ev = await asyncio.to_thread(handle.event_queue.get)
                    if et == "tokens":
                        if not buffered_for_tool:
                            pending_buf += tokenizer.decode(ev)
                            tag_pos = pending_buf.find(tag)
                            if tag_pos != -1:
                                safe_text = pending_buf[:tag_pos]
                                pending_buf = pending_buf[tag_pos:]
                                buffered_for_tool = True
                            else:
                                hold = _holdback_len(pending_buf)
                                safe_text = pending_buf[: len(pending_buf) - hold] if hold else pending_buf
                                pending_buf = pending_buf[len(pending_buf) - hold :] if hold else ""

                            if safe_text:
                                if not text_block_open:
                                    yield _format_sse(
                                        "content_block_start",
                                        {
                                            "type": "content_block_start",
                                            "index": 0,
                                            "content_block": {"type": "text", "text": ""},
                                        },
                                    )
                                    text_block_open = True
                                emitted_text += safe_text
                                yield _format_sse(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": 0,
                                        "delta": {"type": "text_delta", "text": safe_text},
                                    },
                                )
                    elif et == "done":
                        done_req = ev
                        break
                    elif et == "error":
                        break

                full_text = tokenizer.decode(done_req.generated_tokens)
                blocks, stop_reason = _extract_output_blocks(
                    full_text, done_req.finish_reason, done_req.matched_stop_sequence
                )

                if not buffered_for_tool and len(blocks) == 1 and blocks[0]["type"] == "text":
                    target_text = blocks[0]["text"]
                    if not text_block_open:
                        yield _format_sse(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": {"type": "text", "text": ""},
                            },
                        )
                        text_block_open = True
                    if len(target_text) > len(emitted_text):
                        rem = target_text[len(emitted_text) :]
                        yield _format_sse(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": 0,
                                "delta": {"type": "text_delta", "text": rem},
                            },
                        )
                    yield _format_sse(
                        "content_block_stop",
                        {"type": "content_block_stop", "index": 0},
                    )
                else:
                    next_idx = 0
                    if text_block_open:
                        yield _format_sse(
                            "content_block_stop",
                            {"type": "content_block_stop", "index": 0},
                        )
                        next_idx = 1
                        if blocks and blocks[0]["type"] == "text" and blocks[0]["text"].startswith(emitted_text):
                            rem_prefix = blocks[0]["text"][len(emitted_text) :]
                            blocks = (
                                ([{"type": "text", "text": rem_prefix}] if rem_prefix else [])
                                + blocks[1:]
                            )
                    for block in blocks:
                        if block["type"] == "text":
                            yield _format_sse(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": next_idx,
                                    "content_block": {"type": "text", "text": ""},
                                },
                            )
                            if block["text"]:
                                yield _format_sse(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": next_idx,
                                        "delta": {"type": "text_delta", "text": block["text"]},
                                    },
                                )
                            yield _format_sse(
                                "content_block_stop",
                                {"type": "content_block_stop", "index": next_idx},
                            )
                        elif block["type"] == "tool_use":
                            yield _format_sse(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": next_idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": block["id"],
                                        "name": block["name"],
                                        "input": {},
                                    },
                                },
                            )
                            yield _format_sse(
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": next_idx,
                                    "delta": {
                                        "type": "input_json_delta",
                                        "partial_json": _canonical_json(block["input"]),
                                    },
                                },
                            )
                            yield _format_sse(
                                "content_block_stop",
                                {"type": "content_block_stop", "index": next_idx},
                            )
                        next_idx += 1

                yield _format_sse(
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": stop_reason,
                            "stop_sequence": done_req.matched_stop_sequence,
                        },
                        "usage": {"output_tokens": len(done_req.generated_tokens)},
                    },
                )
                yield _format_sse("message_stop", {"type": "message_stop"})

            return StreamingResponse(
                _stream_anth(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        try:
            done_req = await asyncio.to_thread(coordinator.run_to_completion, parsed)
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"type": "invalid_request_error", "message": str(exc)}},
            )
        return JSONResponse(content=_format_anthropic_message_json(done_req, parsed, tokenizer))

    return app


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI & native ELF launcher entrypoint for `torad-tpu-serve`."""
    from models.inkling2_small.serving.v3_prefill_and_ici import ensure_v5p_libtpu_flags

    ensure_v5p_libtpu_flags()
    import uvicorn

    config = parse_server_args(argv)
    if config.is_direct_gguf_v3:
        from models.inkling2_small.serving.v3_http_app import run_v3_gguf_server

        assert config.model is not None
        return run_v3_gguf_server(
            model_source=config.model,
            tokenizer_source=config.tokenizer,
            dspark_source=config.dspark,
            host=config.host,
            port=config.port,
            model_id=config.model_id,
            max_context=config.max_context,
            max_batch_size=config.max_batch_size,
            global_kv_pages=config.global_kv_pages,
            kv_mode=config.kv_mode,
            api_key=config.api_key,
            log_level=config.log_level,
            draft_depth=config.draft_depth,
            idle_offload_ttl_s=config.idle_offload_ttl_s,
            host_kv_gb=config.host_kv_gb,
            system_prefix_file=config.system_prefix_file,
        )

    system_prefix_text: Optional[str] = None
    if config.system_prefix_file:
        system_prefix_text = Path(config.system_prefix_file).read_text(encoding="utf-8")

    engine, tokenizer, shard_manifest, exported_manifest = build_serving_components(config)
    if (
        not config.mock
        and isinstance(engine.runner, TPUv5pRunner)
        and (engine.runner._prefill_fn is None or engine.runner._decode_fn is None)
    ):
        raise RuntimeError(
            "Packed v2 safetensors serving cannot start an HTTP listener without bound TPU "
            "`prefill_fn`/`decode_fn` callables on `TPUv5pRunner`. Pass a direct `.gguf` path "
            "or HTTPS URL to `--model` for live 4-chip TPU v5p-8 v3 serving, or `--mock` for CPU smoke mode."
        )
    app = create_fastapi_app(
        engine=engine,
        tokenizer=tokenizer,
        model_id=config.model_id,
        kv_mode=config.kv_mode,
        max_context=config.max_context,
        mode=config.runtime_mode,
        api_key=config.api_key,
        shard_manifest=shard_manifest,
        exported_manifest=exported_manifest,
        system_prefix_text=system_prefix_text,
        inject_system_prefix=config.inject_system_prefix,
    )
    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        log_level=config.log_level,
    )
    return 0


__all__ = [
    "ContinuousBatchingCoordinator",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_HOST",
    "DEFAULT_MAX_BATCH_SIZE",
    "DEFAULT_MAX_CONTEXT",
    "DEFAULT_MODEL_ID",
    "DEFAULT_PORT",
    "KV_MODES",
    "ServerConfig",
    "V2_MANIFEST_FORMAT",
    "attach_prefix_bundle_at_boot",
    "build_arg_parser",
    "build_serving_components",
    "create_fastapi_app",
    "load_exported_v5p_manifest",
    "load_v2_shard_manifest",
    "main",
    "parse_server_args",
    "warm_system_prefix_file",
]


if __name__ == "__main__":
    raise SystemExit(main())
