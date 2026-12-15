# cython: annotation_typing=False
"""Boot the same TPU runtime for the installed CLI, source launcher and benchmarks."""

from __future__ import annotations

import hashlib
import inspect
import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from .background_warmer import BackgroundShapeWarmer
from .config import DEFAULT_GLOBAL_KV_PAGES, ServerConfig, clamp_host_kv_gb_to_available_ram
from . import prefill_ici

if TYPE_CHECKING:
    from .warmup_planner import BenchmarkWarmupSpec, WarmupTier


WarmupMode = Literal["serve", "all", "none"]


@dataclass(frozen=True)
class ServingRuntime:
    config: ServerConfig
    engine: Any
    tokenizer: Any
    vision_encoder: Any
    warmer: BackgroundShapeWarmer
    warmup_report: dict[str, Any] | None = None


def _build_compile_cache_tag(
    *,
    max_context: int,
    kv_mode: str,
    draft_depth: int,
    max_batch_size: int,
    quest_topk_pages: int = 0,
    quest_min_context_tokens: int = 0,
    libtpu_init_args: Optional[str] = None,
) -> str:
    """Build a deterministic compile-cache tag covering static HLO shapes and XLA flags."""
    parts = [f"ctx{int(max_context)}", str(kv_mode), f"d{int(draft_depth)}", f"b{int(max_batch_size)}"]
    if int(quest_topk_pages) > 0:
        parts.append(f"q{int(quest_topk_pages)}")
        if quest_min_context_tokens:
            parts.append(f"min{quest_min_context_tokens}")
    raw_flags = (
        os.environ.get("LIBTPU_INIT_ARGS", "")
        if libtpu_init_args is None
        else str(libtpu_init_args)
    ).strip()
    if raw_flags:
        flags_sha8 = hashlib.sha256(raw_flags.encode("utf-8")).hexdigest()[:8]
        parts.append(f"f{flags_sha8}")
    return "-".join(parts)


def _load_startup_vision_encoder(
    mmproj_source: Optional[str],
    *,
    cache_dir: Path,
    mesh: Optional[Any] = None,
    expected_sha256: Optional[str] = None,
) -> Optional[Any]:
    """Load `Inkling2vWeights` + `Inkling2vEncoder` onto `mesh` ahead of HBM KV budget sizing."""
    from models.inkling2_small.loader.mmproj_loader import (
        load_inkling2v_weights,
        resolve_or_download_mmproj_gguf,
    )
    from models.inkling2_small.vision.inkling2v import Inkling2vEncoder

    mmproj_path = resolve_or_download_mmproj_gguf(
        mmproj_source,
        cache_dir=cache_dir,
        expected_sha256=expected_sha256,
    )
    v_weights = load_inkling2v_weights(mmproj_path, mesh=mesh)
    return Inkling2vEncoder(v_weights, mesh=mesh)



@contextmanager
def _compile_cache(directory: str) -> Iterator[Path | None]:
    import jax

    compile_cache_raw = directory.strip()
    compile_cache_path = None
    compile_cache_lock_fh = None
    if compile_cache_raw and compile_cache_raw.lower() != "none":
        base_cache_path = Path(compile_cache_raw).expanduser()
        base_cache_path.mkdir(parents=True, exist_ok=True)
        # Claim exclusive per-process ownership of the local JAX compile cache directory so a
        # second process on the same host can never write partial files concurrently with our
        # uploader; if another live process owns `base_cache_path`, isolate into a PID-scoped dir.
        compile_cache_path = base_cache_path
        if fcntl is not None:
            lock_path = base_cache_path.parent / f".{base_cache_path.name}.lock"
            fh = open(lock_path, "a+b")
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                compile_cache_lock_fh = fh
            except BlockingIOError:
                fh.close()
                compile_cache_path = base_cache_path.parent / f"{base_cache_path.name}.pid-{os.getpid()}"
                compile_cache_path.mkdir(parents=True, exist_ok=True)
                iso_fh = open(
                    compile_cache_path.parent / f".{compile_cache_path.name}.lock", "a+b"
                )
                fcntl.flock(iso_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                compile_cache_lock_fh = iso_fh
        jax.config.update("jax_compilation_cache_dir", str(compile_cache_path))
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    try:
        yield compile_cache_path
    finally:
        if compile_cache_lock_fh is not None:
            compile_cache_lock_fh.close()


def _load_model(
    config: ServerConfig, cache_dir: Path, compile_cache_path: Path | None, cache_tag: str,
    *, restored_cache_keys: set[str] | None = None,
):
    from tokenizers import Tokenizer

    from models.inkling2_small.loader.gguf_stream_loader import (
        TOKENIZER_JSON_URL,
        download_file_parallel,
        load_tuned_dspark_v3,
        stream_load_inkling2_v3,
    )
    from models.inkling2_small.loader.sharded_checkpoint import (
        compute_weights_digest,
        is_sharded_checkpoint_source,
        load_sharded_checkpoint,
        save_sharded_checkpoint,
    )

    model_source = config.model
    sharded_source = config.sharded_checkpoint or is_sharded_checkpoint_source(model_source)
    if sharded_source and config.verify_export:
        raise ValueError("--verify-export requires a GGUF input model")
    ckpt_tok_path = None
    if sharded_source:
        weights, dspark_w, ckpt_tok_path, _ = load_sharded_checkpoint(
            model_source,
            load_dspark=config.draft_depth > 0,
            tokenizer_dst=None if config.tokenizer else cache_dir / "tokenizer.json",
            compile_cache_dir=compile_cache_path,
            cache_tag=cache_tag,
            restored_cache_keys=restored_cache_keys,
        )

    tok_src = config.tokenizer or ckpt_tok_path or TOKENIZER_JSON_URL
    if str(tok_src).startswith(("http://", "https://", "gs://")):
        tok_path = download_file_parallel(str(tok_src), cache_dir / "tokenizer.json", max_workers=8)
    else:
        tok_path = Path(tok_src).expanduser()
    tokenizer = Tokenizer.from_file(str(tok_path))

    if not sharded_source:
        weights, dspark_w = stream_load_inkling2_v3(model_source), None

    if config.dspark and dspark_w is None and config.draft_depth > 0:
        dspark_w = load_tuned_dspark_v3(config.dspark, cache_path=cache_dir / "dspark_tuned.gguf")

    if config.export_checkpoint and not sharded_source:
        if config.verify_export:
            ref_digest = compute_weights_digest(weights, dspark_w)
        save_sharded_checkpoint(
            weights, config.export_checkpoint, dspark_weights=dspark_w, tokenizer_path=tok_path,
            source_main=model_source, source_dspark=config.dspark if dspark_w is not None else None,
        )
        if config.verify_export:
            import gc
            import jax

            for leaf in jax.tree_util.tree_leaves((weights, dspark_w)):
                if isinstance(leaf, jax.Array):
                    leaf.delete()
            del weights, dspark_w
            gc.collect()
            weights, dspark_w, _, _ = load_sharded_checkpoint(
                config.export_checkpoint, load_dspark=config.draft_depth > 0, verify_sha256=True,
            )
            if compute_weights_digest(weights, dspark_w) != ref_digest:
                raise RuntimeError("Exported checkpoint reload digest mismatch against GGUF-loaded weights!")
    return weights, dspark_w, tokenizer, sharded_source


def _make_engine(config: ServerConfig, cache_dir: Path, weights, dspark_w, tokenizer, sharded_source):
    import jax
    import jax.numpy as jnp
    from models.inkling2_small.loader.sharded_checkpoint import read_checkpoint_mmproj_spec
    from .engine import LiveTPUv3Engine
    from .scheduler import recommend_global_kv_pages, resolve_stop_token_ids
    from .warmup_planner import DEFAULT_BATCH_DRAFT_DEPTHS

    kv_mode = config.kv_mode
    global_kv_pages = config.global_kv_pages
    mmproj_source = config.mmproj
    mmproj_disabled = config.disable_mmproj
    vision_encoder = None
    if not mmproj_disabled and (
        mmproj_source is not None
        or bool(os.environ.get("TORAD_MMPROJ_PATH", "").strip())
        or weights is not None
    ):
        eff_mmproj_source = mmproj_source
        eff_mmproj_sha256: Optional[str] = None
        if (
            eff_mmproj_source is None
            and sharded_source
            and not any(
                (os.environ.get(k) or "").strip()
                for k in ("TORAD_MMPROJ_PATH", "TORAD_TPU_MMPROJ_URL", "TORAD_MMPROJ_URL")
            )
        ):
            ckpt_mm_src, ckpt_mm_sha = read_checkpoint_mmproj_spec(config.model)
            if ckpt_mm_src is not None:
                eff_mmproj_source = ckpt_mm_src
                eff_mmproj_sha256 = ckpt_mm_sha
        vision_encoder = _load_startup_vision_encoder(
            eff_mmproj_source,
            cache_dir=cache_dir,
            mesh=getattr(weights, "mesh", None),
            expected_sha256=eff_mmproj_sha256,
        )

    kv_dt = jnp.int4 if kv_mode in ("int4", "hybrid_int4") else jnp.int8
    if global_kv_pages <= 0:
        import gc
        gc.collect()
        global_kv_pages = recommend_global_kv_pages(
            jax.devices(),
            max_slots=config.max_batch_size,
            has_dspark=(dspark_w is not None),
            kv_dtype_bytes=(0.5 if kv_mode in ("int4", "hybrid_int4") else 1.0),
            k_dtype_bytes=(1.0 if kv_mode == "k8v4_for" else None),
            v_dtype_bytes=(0.5 if kv_mode == "k8v4_for" else None),
            include_v_means_rot=(kv_mode == "k8v4_for"),
            reserve_xla_gib=4.5,
            fallback_pages=DEFAULT_GLOBAL_KV_PAGES,
            include_hybrid_near_ring=(kv_mode == "hybrid_int4"),
        )

    host_kv_gb = clamp_host_kv_gb_to_available_ram(config.host_kv_gb)
    engine = LiveTPUv3Engine(
        weights,
        dspark_weights=dspark_w,
        max_context=config.max_context,
        max_slots=config.max_batch_size,
        global_kv_pages=global_kv_pages,
        global_kv_dtype=kv_dt,
        global_kv_mode=kv_mode,
        draft_depth=config.draft_depth,
        batch_draft_depths=(DEFAULT_BATCH_DRAFT_DEPTHS if config.batch_draft_depths is None
                            else config.batch_draft_depths),
        idle_offload_ttl_s=config.idle_offload_ttl_s if config.idle_offload_ttl_s > 0 else None,
        host_kv_budget_bytes=int(host_kv_gb * 1024**3),
        kv_disk_cache_dir=config.kv_disk_cache_dir,
        kv_disk_budget_bytes=max(1, int(config.kv_disk_gb * 1024**3)),
        stop_token_ids=tuple(sorted(resolve_stop_token_ids(tokenizer))),
        compact_snapshots=config.compact_snapshots,
        hicache_write_through=config.hicache_write_through,
        quest_top_k_pages=config.quest_topk_pages or None,
        quest_min_context_tokens=config.quest_min_context_tokens,
        vision_encoder=vision_encoder,
    )
    return engine, vision_encoder


def _warm_engine(
    config: ServerConfig, engine, vision_encoder, sharded_source: bool,
    compile_cache_path: Path | None, compile_cache_tag: str, *,
    mode: WarmupMode, warmup_spec: BenchmarkWarmupSpec | WarmupTier | None = None,
    initial_cache_entries: set[str] | None = None,
) -> BackgroundShapeWarmer:
    from models.inkling2_small.loader.sharded_checkpoint import (
        _runtime_compile_cache_fingerprint,
        upload_compile_cache_to_checkpoint,
    )

    warmup = engine.warmup_shapes
    try:
        warmup_params = inspect.signature(warmup).parameters
    except (TypeError, ValueError):
        warmup_params = {}
    keyword_params = {
        name
        for name, param in warmup_params.items()
        if param.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    }
    # Only stage engines that can compile without executing on live buffers.
    staged = (
        mode == "serve" and warmup_spec is None
        and os.environ.get("TORAD_TPU_STAGED_WARMUP", "1").strip() != "0"
        and {"tier", "run_dummy_exec"} <= keyword_params
    )

    def run_tier(tier: str):
        kwargs: dict[str, Any] = {}
        if "tier" in keyword_params:
            kwargs["tier"] = tier
        if "run_dummy_exec" in keyword_params:
            kwargs["run_dummy_exec"] = tier != "secondary"
        if "on_wave_done" in keyword_params:
            kwargs["on_wave_done"] = warmer.enqueue_cache_publish
        if warmup_spec is not None and "warmup_spec" in keyword_params:
            kwargs["warmup_spec"] = warmup_spec
        if tier == "secondary" and ("max_compile_workers" in keyword_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in warmup_params.values()
        )):
            workers = os.environ.get("TORAD_TPU_BG_WARMUP_WORKERS", "").strip()
            kwargs["max_compile_workers"] = max(1, int(workers)) if workers.isdigit() else 2
        return warmup(**kwargs)

    def foreground():
        report = run_tier("essential" if staged else "all")
        warmup_vis = getattr(vision_encoder, "warmup_buckets", None)
        if callable(warmup_vis) and (warmup_spec is None or getattr(warmup_spec, "include_vision", False)):
            warmup_vis((256, 1024, 4096))
        return report

    mirrors = os.environ.get("TORAD_TPU_COMPILE_CACHE_MIRRORS", "").split(",")
    destinations = tuple(dict.fromkeys(
        prefix.rstrip("/") or prefix
        for prefix in (
            config.model if sharded_source and config.model and config.model.startswith("gs://") else None,
            config.export_checkpoint,
            *(entry.strip() for entry in mirrors),
        )
        if prefix
    ))
    get_params = getattr(engine, "compile_cache_static_params", None)
    static_params: dict[str, Any] = get_params() if get_params is not None else {}
    quiesce = getattr(engine, "quiesce_compiles_for_cache_snapshot", None)

    def publish_destination(prefix: str, keys: list[str]) -> bool:
        assert compile_cache_path is not None
        res = upload_compile_cache_to_checkpoint(
            compile_cache_path, prefix, cache_tag=compile_cache_tag, only_keys=keys,
            snapshot_quiesce_ctx=quiesce, static_buffer_params=static_params,
        )
        if not isinstance(res, dict):
            return res is not False  # Legacy upload callbacks return None.
        if not res:
            return False  # Quiesce timed out; retain the outstanding keys.
        if "uploaded_keys" in res or "already_present_keys" in res:
            acknowledged = set(res.get("uploaded_keys", ())) | set(res.get("already_present_keys", ()))
            return acknowledged.issuperset(keys)
        return True

    warmer = BackgroundShapeWarmer(
        secondary_fn=(lambda: run_tier("secondary")) if staged else None,
        compile_cache_dir=compile_cache_path,
        initial_cache_entries=initial_cache_entries,
        destinations=destinations,
        publish_destination_fn=publish_destination,
        static_buffer_params=static_params,
        fingerprint=_runtime_compile_cache_fingerprint(),
    )
    try:
        warmer.warm_essential(foreground if mode != "none" else lambda: None)
    except BaseException:
        _finish_warmup(warmer)
        raise
    return warmer


def _finish_warmup(warmer: BackgroundShapeWarmer) -> None:
    try:
        if not warmer.flush_cache_publications(timeout_s=30.0):
            logging.getLogger(__name__).warning(
                "Compile-cache publication incomplete: %s", warmer.publication_status(),
            )
    finally:
        warmer.stop()


@contextmanager
def prepare_server(
    config: ServerConfig, *, warmup: WarmupMode = "serve",
    warmup_spec: BenchmarkWarmupSpec | WarmupTier | None = None,
) -> Iterator[ServingRuntime]:
    """Own the cache lock until serving or a source-only benchmark is finished."""
    if not config.model:
        raise ValueError("--model (or TORAD_TPU_MODEL) is required to start torad-tpu-serve.")
    prefill_ici.ensure_v5p_libtpu_flags()
    model_source = config.model
    if (
        model_source
        and not model_source.startswith(("http://", "https://", "gs://", "s3://"))
        and model_source.lower().endswith(".gguf")
        and Path(model_source).is_file()
        and os.environ.get("TORAD_TPU_PREBOOT_GGUF_AUDIT", "1") != "0"
    ):
        from models.inkling2_small.serving.gguf_checkpoint_integrity import (
            ModelArtifactIntegrityAuditorV3,
        )

        audit_rep = ModelArtifactIntegrityAuditorV3().audit_gguf_file(model_source)
        if not audit_rep.passed:
            raise ValueError(
                f"Pre-boot GGUF integrity audit failed for {model_source!r}: "
                + "; ".join(audit_rep.errors)
            )
    cache_dir = Path(os.environ.get("TORAD_TPU_WEIGHTS_DIR", str(Path.home() / "weights"))).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_tag = _build_compile_cache_tag(
        max_context=config.max_context, kv_mode=config.kv_mode, draft_depth=config.draft_depth,
        max_batch_size=config.max_batch_size, quest_topk_pages=config.quest_topk_pages,
        quest_min_context_tokens=config.quest_min_context_tokens,
    )
    from models.inkling2_small.loader.sharded_checkpoint import (
        snapshot_compile_cache_keys,
    )

    with _compile_cache(config.compile_cache_dir) as cache_path:
        pre_boot_cache_keys = set(snapshot_compile_cache_keys(cache_path)) if cache_path else set()
        restored_keys: set[str] = set()
        weights, dspark_w, tokenizer, sharded = _load_model(
            config, cache_dir, cache_path, cache_tag, restored_cache_keys=restored_keys,
        )
        engine, vision = _make_engine(config, cache_dir, weights, dspark_w, tokenizer, sharded)
        del weights, dspark_w
        warmer = _warm_engine(
            config, engine, vision, sharded, cache_path, cache_tag, mode=warmup,
            warmup_spec=warmup_spec, initial_cache_entries=pre_boot_cache_keys | restored_keys,
        )
        try:
            if config.system_prefix_file:
                from .chat_format import render_inkling2_prompt
                sys_txt = Path(config.system_prefix_file).read_text(encoding="utf-8")
                if sys_txt:
                    prompt = render_inkling2_prompt([{"role": "system", "content": sys_txt}])
                    tokens = list(tokenizer.encode(prompt, add_special_tokens=False).ids)
                    if tokens:
                        engine.pin_system_prompt_tokens(tokens, name="system")
            yield ServingRuntime(config, engine, tokenizer, vision, warmer, warmer.warmup_report())
        finally:
            # Benchmarks never start the HTTP worker and can compile even with --no-warmup.
            _finish_warmup(warmer)


def serve_http(runtime: ServingRuntime, *, boot_bench: dict[str, Any] | None = None) -> int:
    from .hang_watchdog import SchedulerHangWatchdogV3
    from .http_app import LiveTPUv3Scheduler, build_v3_app
    from .numerical_canary import NumericalCanaryConfig, NumericalCanaryV3
    import uvicorn

    config = runtime.config
    engine, tokenizer = runtime.engine, runtime.tokenizer
    canary_cfg = NumericalCanaryConfig.from_env()
    numerical_canary = None
    probe_fn = getattr(engine, "run_numerical_canary_probe", None)
    if canary_cfg.enabled and callable(probe_fn):
        numerical_canary = NumericalCanaryV3(probe_fn, tokenizer=tokenizer, config=canary_cfg)
        set_canary_hook = getattr(engine, "set_numerical_canary_hook", None)
        if callable(set_canary_hook):
            set_canary_hook(numerical_canary.record_live_nan)
        boot_res = numerical_canary.run_boot_probe()
        if not boot_res.ok:
            print(
                f"[torad-tpu-serve] Numerical canary boot failed ({boot_res.reason}): "
                f"{boot_res.detail}; serving unhealthy for replacement.",
                file=sys.stderr,
                flush=True,
            )
    elif not canary_cfg.enabled:
        numerical_canary = NumericalCanaryV3(tokenizer=tokenizer, config=canary_cfg)

    use_dspark = getattr(engine, "dspark_weights", None) is not None and config.draft_depth > 0
    scheduler = LiveTPUv3Scheduler(
        engine, tokenizer, use_dspark=use_dspark, max_batch_size=config.max_batch_size,
    )
    hang_watchdog = SchedulerHangWatchdogV3(scheduler)
    app = build_v3_app(
        scheduler, tokenizer,
        model_id=config.model_id, max_context=config.max_context,
        advertised_context=config.advertised_context, api_key=config.api_key,
        default_temperature=config.default_temperature, default_top_p=config.default_top_p,
        boot_bench=boot_bench, background_warmer=runtime.warmer,
        hang_watchdog=hang_watchdog, numerical_canary=numerical_canary,
        vision_encoder=runtime.vision_encoder,
    )
    print(
        f"[torad-tpu-serve] Listening on http://{config.host}:{config.port} "
        f"(model_id={config.model_id}, kv_mode={config.kv_mode}, dspark={use_dspark}, "
        f"draft_depth={config.draft_depth}, default_temp={config.default_temperature}, "
        f"default_top_p={config.default_top_p})", flush=True,
    )
    runtime.warmer.start()
    try:
        hang_watchdog.start()
        if numerical_canary is not None:
            numerical_canary.start()
        uvicorn.run(app, host=config.host, port=config.port, log_level=config.log_level)
    finally:
        if numerical_canary is not None:
            numerical_canary.stop()
        hang_watchdog.stop()
    return 0


def run_server(config: ServerConfig) -> int:
    with prepare_server(config) as runtime:
        return serve_http(runtime)
