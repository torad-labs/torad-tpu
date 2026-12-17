# cython: annotation_typing=False
"""CLI entrypoint (`torad-tpu-serve`) for 4-chip Cloud TPU v5p-8 serving of Inkling 2 Small.

Serves OpenAI (`/v1/models`, `/v1/chat/completions` JSON + SSE) and Anthropic (`/v1/messages`
JSON + SSE) endpoints plus `/health` and `/metrics`, streaming GGUF weights directly from local
disk, HTTPS (e.g. Cloudflare R2 `packs.torad.ai`), or GCS (`gs://`) into TPU HBM3.
"""

from __future__ import annotations

import argparse
import os
import shutil
from typing import Callable, Mapping, Optional, Sequence

from torad_tpu import format_version_string
from torad_tpu.config.cache import (
    AUTO_KV_MIN_BATCH,
    AUTO_KV_MIN_CONTEXT,
    DEFAULT_COMPACT_SNAPSHOTS,
    DEFAULT_GLOBAL_KV_PAGES,
    DEFAULT_HICACHE_WRITE_THROUGH,
    DEFAULT_HOST_KV_GB,
    DEFAULT_IDLE_OFFLOAD_TTL_S,
    DEFAULT_KV_DISK_GB,
    DEFAULT_QUEST_MIN_CONTEXT_TOKENS,
    KV_MODES,
    KV_MODE_CLI_CHOICES,
    clamp_host_kv_gb_to_available_ram,
    resolve_kv_mode,
)
from torad_tpu.config.context import (
    DEFAULT_ADVERTISED_CONTEXT,
    DEFAULT_COMPACTION_HEADROOM,
    MIN_CONTEXT_FOR_HEADROOM,
)
from torad_tpu.config.engine import (
    DEFAULT_MAX_BATCH_SIZE,
    DEFAULT_MAX_CONTEXT,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
)
from torad_tpu.config.environment import env_int, env_text
from torad_tpu.config.server import (
    DEFAULT_HOST,
    DEFAULT_MODEL_ID,
    DEFAULT_PORT,
    LaunchEnvironment,
    ServerConfig,
)
from torad_tpu.config.speculation import DEFAULT_DRAFT_DEPTH, MAX_FUSED_DRAFT_DEPTH


class _ServerParser(argparse.ArgumentParser):
    """Resolve only the environment defaults still needed by the parsed flags."""

    def __init__(self, defaults: LaunchEnvironment, **kwargs):
        super().__init__(**kwargs)
        self._defaults_env = defaults

    def parse_known_args(self, args=None, namespace=None):
        ns, extra = super().parse_known_args(args, namespace)
        if ns.no_dspark:
            ns.draft_depth = 0
        elif ns.draft_depth is None:
            ns.draft_depth = env_int(self._defaults_env.env, "TORAD_TPU_DRAFT_DEPTH", DEFAULT_DRAFT_DEPTH)
        for name in ("compact_snapshots", "hicache_write_through", "disable_mmproj"):
            if getattr(ns, name) is None:
                setattr(ns, name, getattr(self._defaults_env, name))
        return ns, extra


def build_arg_parser(environ: Optional[Mapping[str, str]] = None) -> argparse.ArgumentParser:
    """Build the configurable CLI parser with `TORAD_TPU_*` environment fallbacks."""
    env = os.environ if environ is None else environ

    # argparse converts a string default with the option type only when no flag was supplied.
    defaults = LaunchEnvironment(env)
    parser = _ServerParser(
        defaults, prog="torad-tpu-serve",
        description=(
            "Inkling 2 Small continuous-batching HTTP server for 4-chip Cloud TPU v5p-8 "
            "(OpenAI /v1/chat/completions + Anthropic /v1/messages)."
        ),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {format_version_string()}",
    )
    parser.add_argument(
        "--host",
        default=env.get("TORAD_TPU_HOST") or DEFAULT_HOST,
        help=f"Bind IP address (env TORAD_TPU_HOST, default {DEFAULT_HOST!r}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=env_text(env, "TORAD_TPU_PORT") or DEFAULT_PORT,
        help=f"Bind TCP port (env TORAD_TPU_PORT, default {DEFAULT_PORT}).",
    )
    source = parser.add_mutually_exclusive_group()
    parser.set_defaults(checkpoint_from_env=env.get("TORAD_TPU_CHECKPOINT_URL"))
    source.add_argument("--checkpoint-url", help="Load a sharded checkpoint without probing its format.")
    source.add_argument(
        "--model", "--main-url",
        default=env.get("TORAD_TPU_MODEL") or None,
        help=(
            "Path, HTTPS URL, or gs:// URI to Inkling 2 Small .gguf weights or a pre-quantized "
            "4-chip sharded checkpoint prefix (env TORAD_TPU_MODEL)."
        ),
    )
    parser.add_argument(
        "--tokenizer", "--tokenizer-url",
        default=env.get("TORAD_TPU_TOKENIZER") or None,
        help="Path, HTTPS URL, or gs:// URI to tokenizer.json (env TORAD_TPU_TOKENIZER).",
    )
    parser.add_argument(
        "--dspark", "--dspark-url",
        default=env.get("TORAD_TPU_DSPARK") or None,
        help="Optional path, HTTPS URL, or gs:// URI to Tuned DSpark .gguf drafter (env TORAD_TPU_DSPARK).",
    )
    parser.add_argument(
        "--draft-depth",
        dest="draft_depth",
        type=int,
        default=None,
        help=(
            f"DSpark speculative draft depth K in [0..{MAX_FUSED_DRAFT_DEPTH}] (0 disables spec dec; "
            f"env TORAD_TPU_DRAFT_DEPTH, default {DEFAULT_DRAFT_DEPTH})."
        ),
    )
    parser.add_argument(
        "--kv-mode", "--kv-dtype",
        dest="kv_mode",
        default=env.get("TORAD_TPU_KV_MODE") or None,
        help=(
            f"Global KV cache precision/layout mode {KV_MODES} or 'auto' "
            f"(env TORAD_TPU_KV_MODE). At batch capacity >= {AUTO_KV_MIN_BATCH} and "
            f"context >= {AUTO_KV_MIN_CONTEXT}, omitted or auto selects k8v4_for for "
            "recognized mixed W3/W4 models. For other models at those sizes, omitted "
            "selects int8 and auto selects hybrid_int4. Below either threshold both select int8."
        ),
    )
    parser.add_argument(
        "--max-context",
        dest="max_context",
        type=int,
        default=env_text(env, "TORAD_TPU_MAX_CONTEXT") or DEFAULT_MAX_CONTEXT,
        help=(
            f"Physical maximum context window in tokens (env TORAD_TPU_MAX_CONTEXT, "
            f"default {DEFAULT_MAX_CONTEXT} = 432K with +32K compaction headroom above 400K)."
        ),
    )
    parser.add_argument(
        "--advertised-context",
        dest="advertised_context",
        type=int,
        default=env_text(env, "TORAD_TPU_ADVERTISED_CONTEXT") or 0,
        help=(
            "Context window advertised on /v1/models (env TORAD_TPU_ADVERTISED_CONTEXT). "
            f"Default 0 uses --max-context minus {DEFAULT_COMPACTION_HEADROOM} tokens at "
            f"{MIN_CONTEXT_FOR_HEADROOM} or above, otherwise the full window. "
            "Positive values are capped at --max-context."
        ),
    )
    parser.add_argument(
        "--max-batch-size",
        dest="max_batch_size",
        type=int,
        default=env_text(env, "TORAD_TPU_MAX_BATCH_SIZE") or DEFAULT_MAX_BATCH_SIZE,
        help=f"Max concurrent active decoding slots (env TORAD_TPU_MAX_BATCH_SIZE, default {DEFAULT_MAX_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--global-kv-pages",
        dest="global_kv_pages",
        type=int,
        default=env_text(env, "TORAD_TPU_GLOBAL_KV_PAGES") or ServerConfig.global_kv_pages,
        help=(
            "1024-token global KV pages per chip; 0 (default) auto-sizes from free TPU HBM3 "
            "(env TORAD_TPU_GLOBAL_KV_PAGES)."
        ),
    )
    parser.add_argument(
        "--system-prefix-file",
        dest="system_prefix_file",
        default=env.get("TORAD_TPU_SYSTEM_PREFIX_FILE") or None,
        help="Optional UTF-8 shared system prompt file to prefill & pin in HBM3 at startup.",
    )
    parser.add_argument(
        "--idle-offload-ttl-seconds",
        dest="idle_offload_ttl_s",
        type=float,
        default=env_text(env, "TORAD_TPU_IDLE_OFFLOAD_TTL_S") or DEFAULT_IDLE_OFFLOAD_TTL_S,
        help=(
            "Idle seconds in TPU HBM3 before automatically offloading context to Host DDR5 RAM "
            f"(env TORAD_TPU_IDLE_OFFLOAD_TTL_S, default {DEFAULT_IDLE_OFFLOAD_TTL_S:g}; <=0 disables)."
        ),
    )
    parser.add_argument(
        "--host-kv-gb",
        dest="host_kv_gb",
        type=float,
        default=env_text(env, "TORAD_TPU_HOST_KV_GB") or DEFAULT_HOST_KV_GB,
        help=(
            "Host DDR5 RAM budget in GiB for Tier-2 offloaded KV pages "
            f"(env TORAD_TPU_HOST_KV_GB, default {DEFAULT_HOST_KV_GB}, auto-clamped to available RAM; 0 disables)."
        ),
    )
    parser.add_argument(
        "--kv-disk-cache-dir",
        dest="kv_disk_cache_dir",
        default=env.get("TORAD_TPU_KV_DISK_CACHE_DIR") or None,
        help=(
            "Optional local NVMe directory for Tier-3 spilled KV pages & warm-restart manifest "
            "(env TORAD_TPU_KV_DISK_CACHE_DIR)."
        ),
    )
    parser.add_argument(
        "--kv-disk-gb",
        dest="kv_disk_gb",
        type=float,
        default=env_text(env, "TORAD_TPU_KV_DISK_GB") or DEFAULT_KV_DISK_GB,
        help=(
            f"Max disk budget in GiB for Tier-3 NVMe KV cache "
            f"(env TORAD_TPU_KV_DISK_GB, default {DEFAULT_KV_DISK_GB})."
        ),
    )
    parser.add_argument(
        "--quest-topk-pages",
        dest="quest_topk_pages",
        type=int,
        default=env_text(env, "TORAD_TPU_QUEST_TOPK_PAGES") or 0,
        help=(
            "Optional Quest sparse Far-KV top-K 1024-token pages per global layer during decode/verify "
            "(env TORAD_TPU_QUEST_TOPK_PAGES, default 0 = full dense Far-KV)."
        ),
    )
    parser.add_argument(
        "--quest-min-context-tokens",
        dest="quest_min_context_tokens",
        type=int,
        default=env_text(env, "TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS") or DEFAULT_QUEST_MIN_CONTEXT_TOKENS,
        help=(
            f"Minimum context length in tokens before HiSparse Quest sparse Far-KV activates "
            f"(dense below threshold; env TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS, "
            f"default {DEFAULT_QUEST_MIN_CONTEXT_TOKENS})."
        ),
    )
    parser.add_argument(
        "--compact-snapshots",
        dest="compact_snapshots",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Compress parked boundary snapshots on Host RAM (saves RAM at the cost of CPU "
            "decompression latency on warm turn resume; env TORAD_TPU_COMPACT_SNAPSHOTS, "
            f"default {DEFAULT_COMPACT_SNAPSHOTS})."
        ),
    )
    parser.add_argument(
        "--hicache-write-through",
        dest="hicache_write_through",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Asynchronously write-through committed KV pages into Tier-2 Host DDR5 HiCache "
            "so evicted sessions resume without cold prefill (env TORAD_TPU_HICACHE_WRITE_THROUGH, "
            f"default {DEFAULT_HICACHE_WRITE_THROUGH})."
        ),
    )
    parser.add_argument(
        "--export-checkpoint",
        dest="export_checkpoint",
        default=env.get("TORAD_TPU_EXPORT_CHECKPOINT") or None,
        help=(
            "Optional local directory or gs:// prefix to export post-tpu_quant 4-chip sharded "
            "weights + tokenizer + warm compile cache after loading from GGUF "
            "(env TORAD_TPU_EXPORT_CHECKPOINT)."
        ),
    )
    parser.add_argument(
        "--mmproj",
        dest="mmproj",
        default=defaults.mmproj,
        help=(
            "Optional path, HTTPS URL, or gs:// URI to Inkling2v mmproj .gguf vision weights "
            "(env TORAD_MMPROJ_PATH). Without an override, use the checkpoint projector "
            "if available, then the default hosted projector. --no-mmproj disables loading."
        ),
    )
    parser.add_argument(
        "--no-mmproj",
        dest="disable_mmproj",
        action="store_true",
        default=None,
        help="Disable loading Inkling2v vision projector weights (env TORAD_DISABLE_MMPROJ=1).",
    )
    parser.add_argument(
        "--batch-draft-depths",
        dest="batch_draft_depths",
        default=defaults.batch_draft_depths,
        help=(
            "Optional comma-separated batch_bucket:draft_k overrides, e.g. "
            "'1:7,2:7,4:7,8:3,16:3,32:2' (env TORAD_TPU_BATCH_DRAFT_DEPTHS)."
        ),
    )
    parser.add_argument(
        "--api-key",
        dest="api_key",
        default=env.get("TORAD_TPU_API_KEY") or None,
        help="Optional bearer / x-api-key required on /v1/* endpoints (env TORAD_TPU_API_KEY).",
    )
    parser.add_argument(
        "--model-id",
        dest="model_id",
        default=env.get("TORAD_TPU_MODEL_ID") or None,
        help=f"Public model ID returned by /v1/models and responses (default {DEFAULT_MODEL_ID!r}, or 'inkling-2-mini' for Mini).",
    )
    parser.add_argument(
        "--log-level",
        dest="log_level",
        default=env.get("TORAD_TPU_LOG_LEVEL") or "info",
        choices=("critical", "error", "warning", "info", "debug"),
        help="Uvicorn log level (default 'info').",
    )
    parser.add_argument("--no-dspark", action="store_true", help="Disable the drafter (equivalent to --draft-depth 0).")
    parser.add_argument("--default-temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--default-top-p", type=float, default=DEFAULT_TOP_P)
    parser.add_argument(
        "--compile-cache-dir", default=defaults.compile_cache_dir,
        help="Persistent JAX compilation cache directory; pass 'none' to disable.",
    )
    parser.add_argument("--verify-export", action="store_true",
                        help="Reload the exported GGUF checkpoint and verify weight digests before serving.")
    return parser


def parse_server_args(
    argv: Optional[Sequence[str]] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> ServerConfig:
    """Parse CLI arguments + environment overrides into a validated `ServerConfig`."""
    parser = build_arg_parser(environ=environ)
    ns = parser.parse_args(list(argv) if argv is not None else None)
    return server_config_from_args(ns)


def server_config_from_args(ns: argparse.Namespace) -> ServerConfig:
    """Resolve CLI defaults and explicit overrides before opening a model or TPU."""
    from torad_tpu.models.inkling2_mini.serving import MINI_DEFAULT_MODEL_ID, is_mini_model_source

    checkpoint = ns.checkpoint_url or (ns.checkpoint_from_env if not ns.model else None)
    model = checkpoint or ns.model
    depth = ns.draft_depth
    model_id = ns.model_id or (
        MINI_DEFAULT_MODEL_ID if is_mini_model_source(model) else DEFAULT_MODEL_ID
    )
    return ServerConfig(
        host=ns.host, port=ns.port, model=model, tokenizer=ns.tokenizer,
        sharded_checkpoint=bool(checkpoint),
        dspark=None if depth == 0 else ns.dspark, draft_depth=depth,
        kv_mode=ns.kv_mode,
        max_context=ns.max_context,
        advertised_context=ns.advertised_context,
        max_batch_size=ns.max_batch_size, global_kv_pages=ns.global_kv_pages,
        system_prefix_file=ns.system_prefix_file, api_key=ns.api_key or None,
        model_id=model_id, log_level=ns.log_level, idle_offload_ttl_s=ns.idle_offload_ttl_s,
        host_kv_gb=ns.host_kv_gb, kv_disk_cache_dir=ns.kv_disk_cache_dir or None,
        kv_disk_gb=ns.kv_disk_gb, quest_topk_pages=max(0, ns.quest_topk_pages),
        export_checkpoint=ns.export_checkpoint or None, verify_export=ns.verify_export,
        mmproj=ns.mmproj or None, disable_mmproj=ns.disable_mmproj,
        batch_draft_depths=ns.batch_draft_depths, compact_snapshots=ns.compact_snapshots,
        hicache_write_through=ns.hicache_write_through,
        quest_min_context_tokens=ns.quest_min_context_tokens,
        default_temperature=ns.default_temperature, default_top_p=ns.default_top_p,
        compile_cache_dir=ns.compile_cache_dir,
    )


def _resolve_multiprocessing_python(
    *,
    environ: Optional[Mapping[str, str]] = None,
    sys_executable: Optional[str] = None,
    is_frozen: Optional[bool] = None,
    which_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> Optional[str]:
    """Resolve a real Python interpreter for `multiprocessing.set_executable`.

    When launched via our standalone embedded ELF (`torad-tpu-serve`), `sys.executable`
    points to the ELF binary rather than Python, causing `multiprocessing.resource_tracker`
    to re-exec `torad-tpu-serve -B -I -c ...`. Checks `$VIRTUAL_ENV/bin/python3` (and
    `python`), then `sys.prefix` / `shutil.which("python3")` when frozen, or preserves
    `sys.executable` when already running under a real Python interpreter.
    """
    from pathlib import Path
    import sys

    env = os.environ if environ is None else environ
    exe = sys.executable if sys_executable is None else str(sys_executable)
    exe_name = Path(exe).name.lower() if exe else ""
    frozen = (
        bool(is_frozen)
        if is_frozen is not None
        else (bool(getattr(sys, "frozen", False)) or not exe_name.startswith(("python", "pypy")))
    )
    which = shutil.which if which_fn is None else which_fn

    venv_dir = (env.get("VIRTUAL_ENV") or "").strip()
    if venv_dir:
        for cand_name in ("python3", "python"):
            venv_py = Path(venv_dir) / "bin" / cand_name
            if venv_py.is_file():
                return str(venv_py)

    if not frozen and exe:
        return exe

    if sys_executable is None:
        for prefix_attr in ("prefix", "base_prefix"):
            pref = getattr(sys, prefix_attr, None)
            if pref:
                for cand_name in ("python3", "python"):
                    pref_py = Path(pref) / "bin" / cand_name
                    if pref_py.is_file():
                        return str(pref_py)

    for cand_name in ("python3", "python"):
        found = which(cand_name)
        if found:
            try:
                if exe and Path(found).resolve() == Path(exe).resolve():
                    continue
            except OSError:
                pass
            return str(found)

    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI & native ELF launcher entrypoint for `torad-tpu-serve`."""
    import multiprocessing
    import sys

    # When launched via our embedded ELF binary (`torad-tpu-serve`), `sys.executable` points to
    # the ELF binary rather than `python`, causing `multiprocessing.resource_tracker` to re-exec
    # `torad-tpu-serve -B -I -c ...`. Resolve a real Python interpreter even when VIRTUAL_ENV is unset.
    mp_py = _resolve_multiprocessing_python()
    if mp_py and mp_py != sys.executable:
        multiprocessing.set_executable(mp_py)

    eff_argv = list(sys.argv[1:]) if argv is None else list(argv)
    from torad_tpu.startup import run_server

    return run_server(parse_server_args(eff_argv))


__all__ = [
    "DEFAULT_ADVERTISED_CONTEXT",
    "DEFAULT_COMPACT_SNAPSHOTS",
    "DEFAULT_DRAFT_DEPTH",
    "DEFAULT_GLOBAL_KV_PAGES",
    "DEFAULT_HICACHE_WRITE_THROUGH",
    "DEFAULT_HOST",
    "DEFAULT_HOST_KV_GB",
    "DEFAULT_IDLE_OFFLOAD_TTL_S",
    "DEFAULT_MAX_BATCH_SIZE",
    "DEFAULT_MAX_CONTEXT",
    "DEFAULT_MODEL_ID",
    "DEFAULT_PORT",
    "DEFAULT_QUEST_MIN_CONTEXT_TOKENS",
    "KV_MODES",
    "KV_MODE_CLI_CHOICES",
    "ServerConfig",
    "build_arg_parser",
    "clamp_host_kv_gb_to_available_ram",
    "main",
    "parse_server_args",
    "resolve_kv_mode",
    "server_config_from_args",
]


if __name__ == "__main__":
    raise SystemExit(main())
