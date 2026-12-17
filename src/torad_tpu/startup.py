# cython: annotation_typing=False
"""Boot the same TPU runtime for the installed CLI, source launcher and benchmarks."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import inspect
import logging
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any, Iterator, Literal, Optional

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from torad_tpu.engine.compilation.warmer import BackgroundShapeWarmer
from torad_tpu.config.cache import DEFAULT_GLOBAL_KV_PAGES, clamp_host_kv_gb_to_available_ram
from torad_tpu.config.http import HttpSettings, resolve_http_settings
from torad_tpu.config.speculation import (
    DEFAULT_BATCH_DRAFT_DEPTHS,
    format_batch_draft_depths_spec,
    parse_batch_draft_depths,
)
from torad_tpu.config.server import ServerConfig, StartupEnvironment
from torad_tpu.config import platform as prefill_ici
from torad_tpu.engine.interface import Engine

if TYPE_CHECKING:
    from tokenizers import Tokenizer
    from torad_tpu.models.inkling2_small.vision import Inkling2vEncoder

WarmupMode = Literal["serve", "all", "none"]


@dataclass(frozen=True)
class ServingRuntime:
    config: ServerConfig
    engine: Engine
    tokenizer: Tokenizer
    vision_encoder: Inkling2vEncoder | None
    warmer: BackgroundShapeWarmer
    http: HttpSettings
    manifest_sha256: str | None = None
    tokenizer_sha256: str | None = None


def _build_compile_cache_tag(
    *,
    max_context: int,
    kv_mode: str,
    draft_depth: int,
    max_batch_size: int,
    quest_topk_pages: int = 0,
    quest_min_context_tokens: int = 0,
    libtpu_init_args: Optional[str] = None,
    batch_draft_depths: Mapping[int, int] | None = None,
) -> str:
    """Build a deterministic compile-cache tag covering static HLO shapes and XLA flags."""
    parts = [f"ctx{int(max_context)}", kv_mode, f"d{int(draft_depth)}", f"b{int(max_batch_size)}"]
    if draft_depth > 0 and batch_draft_depths:
        default_depths = parse_batch_draft_depths(DEFAULT_BATCH_DRAFT_DEPTHS, max_draft_depth=draft_depth)
        if dict(batch_draft_depths) != default_depths:
            policy = format_batch_draft_depths_spec(batch_draft_depths)
            parts.append("k" + hashlib.sha256(policy.encode()).hexdigest()[:12])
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
    from torad_tpu.models.inkling2_small.loader.mmproj_loader import (
        load_inkling2v_weights,
        resolve_or_download_mmproj_gguf,
    )
    from torad_tpu.models.inkling2_small.vision import Inkling2vEncoder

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
    config: ServerConfig, model_source: str, cache_dir: Path, compile_cache_path: Path | None, cache_tag: str,
    *, verify_sha256: bool, record_digests: bool = False, compile_cache_mirrors: tuple[str, ...] = (),
    restored_cache_keys: set[str] | None = None,
):
    from torad_tpu.models.inkling2_mini.serving import (
        is_mini_model_source,
        load_mini_serving_components,
    )

    if is_mini_model_source(model_source):
        mesh_and_weights, dspark_w, tokenizer = load_mini_serving_components(
            config,
            cache_dir,
            compile_cache_path=compile_cache_path,
            cache_tag=cache_tag,
            restored_cache_keys=restored_cache_keys,
        )
        manifest_sha = mesh_and_weights[2] if len(mesh_and_weights) >= 4 else None
        tokenizer_sha = mesh_and_weights[3] if len(mesh_and_weights) >= 4 else None
        return mesh_and_weights, dspark_w, tokenizer, None, manifest_sha, tokenizer_sha

    from tokenizers import Tokenizer

    from torad_tpu.models.inkling2_small.loader.gguf_stream_loader import (
        TOKENIZER_JSON_URL,
        download_file_parallel,
        load_tuned_dspark_v3,
        stream_load_inkling2_v3,
    )
    from torad_tpu.models.inkling2_small.loader.sharded_checkpoint import (
        compute_weights_digest,
        is_sharded_checkpoint_source,
        load_sharded_checkpoint,
        maybe_restore_compile_cache_from_checkpoint,
        save_sharded_checkpoint,
    )

    # Carry the selected checkpoint location, not a flag that would require downstream
    # consumers to reinterpret the optional launch argument.
    sharded_source = model_source if config.sharded_checkpoint or is_sharded_checkpoint_source(model_source) else None
    if sharded_source and config.verify_export:
        raise ValueError("--verify-export requires a GGUF input model")
    if compile_cache_path is not None and compile_cache_mirrors:
        for mirror in compile_cache_mirrors:
            maybe_restore_compile_cache_from_checkpoint(
                mirror, compile_cache_path, cache_tag=cache_tag, restored_cache_keys=restored_cache_keys,
            )
    ckpt_tok_path = None
    load_report = None
    if sharded_source:
        weights, dspark_w, ckpt_tok_path, load_report = load_sharded_checkpoint(
            model_source,
            load_dspark=config.draft_depth > 0,
            verify_sha256=verify_sha256,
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
    tokenizer_sha = None
    if verify_sha256 or (record_digests and tok_path.is_file()):
        # Identify exactly the bytes consumed, including overrides and cached downloads.
        tokenizer_bytes = tok_path.read_bytes()
        tokenizer_sha = hashlib.sha256(tokenizer_bytes).hexdigest()
        if hasattr(Tokenizer, "from_buffer"):
            tokenizer = Tokenizer.from_buffer(tokenizer_bytes)
        else:
            tokenizer = Tokenizer.from_file(str(tok_path))
        del tokenizer_bytes
    else:
        tokenizer = Tokenizer.from_file(str(tok_path))

    if not sharded_source:
        weights, dspark_w = stream_load_inkling2_v3(model_source), None

    if config.dspark and dspark_w is None and config.draft_depth > 0:
        dspark_w = load_tuned_dspark_v3(config.dspark, cache_path=cache_dir / "dspark_tuned.gguf")
        # A target-only manifest cannot identify this combined deployment.
        # A verified export/reload below can establish a new joint manifest.
        load_report = None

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
            weights, dspark_w, _, load_report = load_sharded_checkpoint(
                config.export_checkpoint, load_dspark=config.draft_depth > 0, verify_sha256=True,
            )
            if compute_weights_digest(weights, dspark_w) != ref_digest:
                raise RuntimeError("Exported checkpoint reload digest mismatch against GGUF-loaded weights!")
    return weights, dspark_w, tokenizer, sharded_source, getattr(load_report, "manifest_sha256", None), tokenizer_sha


def _make_engine(
    config: ServerConfig, cache_dir: Path, weights, dspark_w, tokenizer, sharded_source: str | None,
):
    from torad_tpu.models.inkling2_mini.serving import (
        build_mini_serving_engine,
        is_mini_model_source,
    )

    if is_mini_model_source(config.model):
        return build_mini_serving_engine(config, weights, dspark_w, tokenizer), None

    import jax
    from torad_tpu.models.inkling2_small.loader.sharded_checkpoint import read_checkpoint_mmproj_spec
    from torad_tpu.engine.executor import LiveTPUv3Engine
    from torad_tpu.cache.paging.sizing import recommend_global_kv_pages
    from torad_tpu.scheduler.tokens import resolve_stop_token_ids

    kv_mode = config.kv_mode
    global_kv_pages = config.global_kv_pages
    env = StartupEnvironment(os.environ)
    mmproj_source = config.mmproj
    mmproj_disabled = config.disable_mmproj
    vision_encoder = None
    if not mmproj_disabled and (
        mmproj_source is not None
        or env.mmproj_path_set
        or weights is not None
    ):
        eff_mmproj_source = mmproj_source
        eff_mmproj_sha256: Optional[str] = None
        if eff_mmproj_source is None and sharded_source and not env.mmproj_source_set:
            ckpt_mm_src, ckpt_mm_sha = read_checkpoint_mmproj_spec(sharded_source)
            if ckpt_mm_src is not None:
                eff_mmproj_source = ckpt_mm_src
                eff_mmproj_sha256 = ckpt_mm_sha
        vision_encoder = _load_startup_vision_encoder(
            eff_mmproj_source,
            cache_dir=cache_dir,
            mesh=getattr(weights, "mesh", None),
            expected_sha256=eff_mmproj_sha256,
        )

    if global_kv_pages == 0:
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
            reserve_xla_gib=5.5,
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
        global_kv_mode=kv_mode,
        draft_depth=config.draft_depth,
        batch_draft_depths=config.effective_draft_depths,
        idle_offload_ttl_s=config.idle_offload_ttl_s,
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
    config: ServerConfig, engine: Engine, vision_encoder: Inkling2vEncoder | None, sharded_source: str | None,
    compile_cache_path: Path | None, compile_cache_tag: str, *,
    mode: WarmupMode, publish_to_sharded_source: bool = True, initial_cache_entries: set[str] | None = None,
) -> BackgroundShapeWarmer:
    """Warm in the foreground, then publish each finished wave of executables while later ones compile.

    `initial_cache_entries` were on disk before boot or restored from a checkpoint or mirror;
    only keys this process compiles are published, to every destination.
    """
    from torad_tpu.models.inkling2_small.loader.sharded_checkpoint import (
        _runtime_compile_cache_fingerprint,
        upload_compile_cache_to_checkpoint,
    )

    # The engine derives every reachable shape from its own capacity.
    warmup = engine.warmup_shapes
    try:
        warmup_params: Mapping[str, inspect.Parameter] = inspect.signature(warmup).parameters
    except (TypeError, ValueError):
        warmup_params = {}
    keyword_params = {
        name
        for name, param in warmup_params.items()
        if param.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    }
    # Only stage an engine that can compile secondary shapes without dummy execution
    # on live buffers. For the legacy signature, call once with its original arguments.
    env = StartupEnvironment(os.environ)
    staged = (
        mode == "serve"
        and env.staged_warmup
        and {"tier", "run_dummy_exec"} <= keyword_params
    )

    def run_tier(tier: str) -> object:
        kwargs: dict[str, Any] = {}
        if "tier" in keyword_params:
            kwargs["tier"] = tier
        if "run_dummy_exec" in keyword_params:
            kwargs["run_dummy_exec"] = tier != "secondary"
        if "on_wave_done" in keyword_params:
            kwargs["on_wave_done"] = warmer.secondary_wave_done if tier == "secondary" else warmer.enqueue_cache_publish
        if tier == "secondary":
            kwargs["max_compile_workers"] = env.background_warmup_workers
        return warmup(**kwargs)

    def foreground() -> object:
        report = run_tier("essential" if staged else "all")
        warmup_vis = getattr(vision_encoder, "warmup_buckets", None)
        if callable(warmup_vis):
            warmup_vis((256, 1024, 4096))
        return report

    destinations = tuple(dict.fromkeys(
        prefix.rstrip("/") or prefix
        for prefix in (
            sharded_source if publish_to_sharded_source and sharded_source and sharded_source.startswith("gs://") else None,
            config.export_checkpoint,
            *env.compile_cache_mirrors,
        )
        if prefix
    ))
    get_params = getattr(engine, "compile_cache_static_params", None)
    static_params: dict[str, Any] = get_params() if callable(get_params) else {}
    quiesce = getattr(engine, "quiesce_compiles_for_cache_snapshot", None)

    def publish_destination(prefix: str, keys: list[str]) -> bool:
        assert compile_cache_path is not None
        res = upload_compile_cache_to_checkpoint(
            compile_cache_path, prefix, cache_tag=compile_cache_tag, only_keys=keys,
            snapshot_quiesce_ctx=quiesce if callable(quiesce) else None, static_buffer_params=static_params,
        )
        if not isinstance(res, dict):
            return res is not False  # Legacy upload callbacks return None.
        if not res:
            return False  # The quiesce barrier timed out; retain the outstanding keys.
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
        fingerprint=_runtime_compile_cache_fingerprint() if destinations else None,
    )
    try:
        warmer.warm_essential(foreground if mode != "none" else lambda: None)
    except BaseException:
        _finish_warmup(warmer)
        raise
    return warmer


def _finish_warmup(warmer: BackgroundShapeWarmer) -> None:
    """Attempt every outstanding key once more, then join the compile and publish workers."""
    try:
        if not warmer.flush_cache_publications(timeout_s=30.0):
            logging.getLogger(__name__).warning(
                "Compile-cache publication incomplete: %s", warmer.publication_status(),
            )
    finally:
        warmer.stop()


@contextmanager
def prepare_server(config: ServerConfig, *, warmup: WarmupMode = "serve") -> Iterator[ServingRuntime]:
    """Hold the compile-cache lock through engine and warmer shutdown."""
    model_source = config.model
    if not model_source:
        raise ValueError("--model (or TORAD_TPU_MODEL) is required to start torad-tpu-serve.")
    prefill_ici.ensure_v5p_libtpu_flags()
    env = StartupEnvironment(os.environ)
    http = resolve_http_settings(os.environ, model_id=config.model_id, api_key=config.api_key)
    if (
        not model_source.startswith(("http://", "https://", "gs://", "s3://"))
        and model_source.lower().endswith(".gguf")
        and Path(model_source).is_file()
        and env.preboot_gguf_audit
    ):
        from torad_tpu.models.inkling2_small.loader.integrity import (
            ModelArtifactIntegrityAuditorV3,
        )

        audit_rep = ModelArtifactIntegrityAuditorV3().audit_gguf_file(model_source)
        if not audit_rep.passed:
            raise ValueError(
                f"Pre-boot GGUF integrity audit failed for {model_source!r}: "
                + "; ".join(audit_rep.errors)
            )
    cache_dir = env.weights_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    from torad_tpu.models.inkling2_mini.serving import is_mini_model_source

    cache_tag = _build_compile_cache_tag(
        max_context=config.max_context, kv_mode=str(config.kv_mode), draft_depth=config.draft_depth,
        max_batch_size=config.max_batch_size, quest_topk_pages=config.quest_topk_pages,
        batch_draft_depths=config.effective_draft_depths,
        quest_min_context_tokens=config.quest_min_context_tokens,
    )
    if is_mini_model_source(model_source):
        cache_tag = f"mini-{cache_tag}"
    from torad_tpu.models.inkling2_small.loader.sharded_checkpoint import snapshot_compile_cache_keys

    with _compile_cache(config.compile_cache_dir) as cache_path, ExitStack() as lifetime:
        pre_boot_cache_keys = set(snapshot_compile_cache_keys(cache_path)) if cache_path else set()
        restored_keys: set[str] = set()
        weights, dspark_w, tokenizer, sharded, manifest_sha, tokenizer_sha = _load_model(
            config, model_source, cache_dir, cache_path, cache_tag,
            verify_sha256=env.verify_checkpoint_sha256,
            record_digests=bool(http.min_message_input_tokens) or env.verify_checkpoint_sha256,
            compile_cache_mirrors=env.compile_cache_mirrors,
            restored_cache_keys=restored_keys,
        )
        engine, vision = _make_engine(config, cache_dir, weights, dspark_w, tokenizer, sharded)
        lifetime.callback(engine.close)
        del weights, dspark_w
        # Only production warmup publishes automatically to sharded_source; explicit mirrors always work.
        warmer = _warm_engine(
            config, engine, vision, sharded, cache_path, cache_tag, mode=warmup,
            publish_to_sharded_source=not bool(http.min_message_input_tokens),
            initial_cache_entries=pre_boot_cache_keys | restored_keys,
        )
        # Publish outstanding keys and join the workers before the engine closes and the lock is released.
        lifetime.callback(_finish_warmup, warmer)
        if config.system_prefix_file and not http.min_message_input_tokens:
            from torad_tpu.models.inkling2_small.chat import render_inkling2_prompt
            sys_txt = Path(config.system_prefix_file).read_text(encoding="utf-8")
            if sys_txt:
                prompt = render_inkling2_prompt([{"role": "system", "content": sys_txt}])
                tokens = list(tokenizer.encode(prompt, add_special_tokens=False).ids)
                if tokens:
                    engine.pin_system_prompt_tokens(tokens, name="system")
        yield ServingRuntime(config, engine, tokenizer, vision, warmer, http, manifest_sha, tokenizer_sha)


def serve_http(runtime: ServingRuntime, *, boot_bench: dict[str, Any] | None = None) -> int:
    from torad_tpu.engine.watchdog import SchedulerHangWatchdogV3
    from torad_tpu.api.app import build_v3_app
    from torad_tpu.scheduler.loop import AsyncLiveTPUv3Scheduler
    from torad_tpu.engine.canary import NumericalCanaryConfig, NumericalCanaryV3
    import uvicorn

    config = runtime.config
    engine, tokenizer = runtime.engine, runtime.tokenizer
    canary_cfg = NumericalCanaryConfig.from_env()
    numerical_canary = None
    probe_fn = getattr(engine, "run_numerical_canary_probe", None)
    if runtime.http.min_message_input_tokens:
        # Observe live numerical faults without injecting synthetic boot or idle prompts.
        numerical_canary = NumericalCanaryV3(prompt_tokens=(), config=NumericalCanaryConfig(interval_s=0))
    elif canary_cfg.enabled and callable(probe_fn):
        numerical_canary = NumericalCanaryV3(probe_fn, tokenizer=tokenizer, config=canary_cfg)
    elif not canary_cfg.enabled:
        numerical_canary = NumericalCanaryV3(tokenizer=tokenizer, config=canary_cfg)
    if numerical_canary is not None and numerical_canary.enabled:
        set_canary_hook = getattr(engine, "set_numerical_canary_hook", None)
        if callable(set_canary_hook):
            set_canary_hook(numerical_canary.record_live_nan)
    if not runtime.http.min_message_input_tokens and canary_cfg.enabled and callable(probe_fn) and numerical_canary is not None:
        boot_res = numerical_canary.run_boot_probe()
        if not boot_res.ok:
            print(
                f"[torad-tpu-serve] Numerical canary boot failed ({boot_res.reason}): "
                f"{boot_res.detail}; serving unhealthy for replacement.",
                file=sys.stderr,
                flush=True,
            )

    use_dspark = getattr(engine, "dspark_weights", None) is not None and config.draft_depth > 0
    scheduler = AsyncLiveTPUv3Scheduler(
        engine, tokenizer, use_dspark=use_dspark, max_batch_size=config.max_batch_size,
    )
    with ExitStack() as workers:
        workers.callback(scheduler.stop, timeout=30.0)
        hang_watchdog = SchedulerHangWatchdogV3(scheduler)
        app = build_v3_app(
            scheduler, tokenizer, owns_runtime=False,
            model_id=config.model_id, max_context=config.max_context,
            advertised_context=config.advertised_context, http_settings=runtime.http,
            default_temperature=config.default_temperature, default_top_p=config.default_top_p,
            boot_bench=boot_bench, background_warmer=runtime.warmer,
            manifest_sha256=runtime.manifest_sha256, tokenizer_sha256=runtime.tokenizer_sha256,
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
        uvicorn.run(app, host=config.host, port=config.port, log_level=config.log_level)
    return 0


def run_server(config: ServerConfig) -> int:
    with prepare_server(config) as runtime:
        return serve_http(runtime)
