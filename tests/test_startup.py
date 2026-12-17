"""The source launcher and installed command must start the same server."""

from __future__ import annotations

from torad_tpu.scheduler import loop as scheduler_loop
from dataclasses import replace
import os
from types import SimpleNamespace

import pytest

from torad_tpu import cli


@pytest.mark.parametrize(("name", "bad"), [
    ("TORAD_TPU_COMPACT_SNAPSHOTS", "maybe"),
    ("TORAD_TPU_HICACHE_WRITE_THROUGH", "maybe"),
    ("TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS", "-1"),
])
def test_direct_engine_rejects_invalid_cache_settings_before_allocating(monkeypatch, name, bad):
    from torad_tpu.engine.executor import LiveTPUv3Engine

    monkeypatch.setenv(name, bad)
    with pytest.raises(ValueError, match="(TORAD_TPU|quest-min-context)"):
        LiveTPUv3Engine(None)


@pytest.mark.parametrize(("name", "option", "field", "value"), [
    ("TORAD_TPU_COMPACT_SNAPSHOTS", "--no-compact-snapshots", "compact_snapshots", False),
    ("TORAD_TPU_HICACHE_WRITE_THROUGH", "--hicache-write-through", "hicache_write_through", True),
    ("TORAD_DISABLE_MMPROJ", "--no-mmproj", "disable_mmproj", True),
])
def test_explicit_boolean_options_ignore_only_the_overridden_default(name, option, field, value):
    env = {name: "malformed"}
    cfg = cli.parse_server_args([option], environ=env)
    assert getattr(cfg, field) is value
    with pytest.raises(ValueError, match=name):
        cli.parse_server_args([], environ=env)


def test_explicit_numeric_options_override_even_malformed_environment_defaults():
    env = {
        "TORAD_TPU_PORT": "bad-port", "TORAD_TPU_HOST_KV_GB": "bad-budget",
        "TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS": "bad-threshold",
    }
    cfg = cli.parse_server_args(
        ["--port", "9090", "--host-kv-gb=0", "--quest-min-context-tokens", "512"], environ=env,
    )
    assert (cfg.port, cfg.host_kv_gb, cfg.quest_min_context_tokens) == (9090, 0.0, 512)


def test_legacy_source_options_use_production_defaults():
    source = cli.parse_server_args(
        ["--checkpoint-url", "gs://test/model-odd4", "--kv-dtype", "k8v4_for",
         "--tokenizer-url", "tok.json", "--dspark-url", "draft.gguf"],
        environ={},
    )
    packaged = cli.parse_server_args(
        ["--model", "gs://test/model-odd4", "--tokenizer", "tok.json", "--dspark", "draft.gguf"],
        environ={},
    )
    assert source == replace(packaged, sharded_checkpoint=True)
    assert source.kv_mode == "k8v4_for"
    assert source.max_context == 442_368 and source.host_kv_gb == 224
    assert cli.parse_server_args(
        ["--main-url", "m.gguf", "--no-dspark"], environ={"TORAD_TPU_DRAFT_DEPTH": "7"},
    ).draft_depth == 0


def test_no_dspark_skips_the_disabled_drafters_environment_depth():
    cfg = cli.parse_server_args(["--no-dspark"], environ={"TORAD_TPU_DRAFT_DEPTH": "malformed"})
    assert cfg.draft_depth == 0 and cfg.dspark is None


def test_explicit_kv_dtype_beats_model_detection_and_environment():
    cfg = cli.parse_server_args(
        ["--checkpoint-url=gs://test/odd4", "--kv-dtype=int8"],
        environ={"TORAD_TPU_KV_MODE": "int4"},
    )
    assert cfg.kv_mode == "int8"


def test_batch_depths_have_one_effective_value_before_loading_weights():
    env = {"TORAD_TPU_BATCH_DRAFT_DEPTHS": "1:4,8:2", "TORAD_BATCH_DRAFT_DEPTHS": "1:3"}
    assert cli.parse_server_args([], environ=env).batch_draft_depths == {1: 4, 8: 2}
    cfg = cli.parse_server_args(["--draft-depth", "4", "--batch-draft-depths", "1:7,8:3"], environ=env)
    assert cfg.batch_draft_depths == {1: 4, 8: 3}
    for invalid in ("1", "0:4", "8:0", "8:16"):
        with pytest.raises(ValueError, match="batch-draft-depths"):
            cli.parse_server_args(["--batch-draft-depths", invalid], environ={})


@pytest.fixture
def boot(monkeypatch, tmp_path):
    """Use the real boot sequence, replacing device, disk/network I/O and server threads."""
    import jax
    import tokenizers
    import uvicorn
    from torad_tpu.models.inkling2_small.loader import sharded_checkpoint
    from torad_tpu.engine import executor as engine
    from torad_tpu.api import app as http_app

    events = []
    for name in ("TORAD_TPU_COMPACT_SNAPSHOTS", "TORAD_TPU_HICACHE_WRITE_THROUGH",
                 "TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS", "LIBTPU_INIT_ARGS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TORAD_TPU_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setenv("TORAD_TPU_COMPILE_CACHE_DIR", "none")
    monkeypatch.setenv("TORAD_TPU_STAGED_WARMUP", "1")
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="tpu")] * 4)
    monkeypatch.setattr(sharded_checkpoint, "is_sharded_checkpoint_source", lambda _: True)

    def load(source, **kwargs):
        events.append(("load", source, kwargs["load_dspark"], kwargs["cache_tag"]))
        return None, object() if kwargs["load_dspark"] else None, tmp_path / "tokenizer.json", {}

    monkeypatch.setattr(sharded_checkpoint, "load_sharded_checkpoint", load)
    monkeypatch.setattr(tokenizers, "Tokenizer", SimpleNamespace(
        from_file=lambda _: SimpleNamespace(get_vocab=lambda: {}),
    ))

    def device(_weights, **kwargs):
        events.append(("pages", kwargs["global_kv_pages"]))
        events.append(("engine", kwargs["global_kv_mode"], kwargs["max_context"],
                       kwargs["max_slots"], kwargs.get("batch_draft_depths")))

        events.append(("settings", kwargs["host_kv_budget_bytes"], kwargs["compact_snapshots"],
                       kwargs["hicache_write_through"], kwargs["quest_min_context_tokens"]))

        def warmup(*, tier, run_dummy_exec, **_kwargs):
            if tier != "secondary":
                events.append(("warmup", tier, run_dummy_exec))

        return SimpleNamespace(warmup_shapes=warmup, dspark_weights=kwargs["dspark_weights"],
                               close=lambda: events.append(("engine_closed",)))

    monkeypatch.setattr(engine, "LiveTPUv3Engine", device)
    monkeypatch.setattr(scheduler_loop, "AsyncLiveTPUv3Scheduler", lambda *a, **kw: SimpleNamespace(
        stop=lambda timeout: events.append(("scheduler_stopped", timeout)), **kw,
    ))
    monkeypatch.setattr(http_app, "build_v3_app", lambda sched, tok, **kw: (sched, kw))

    def listen(app, **kwargs):
        scheduler, options = app
        events.append(("listen", kwargs["port"], scheduler.use_dspark, options["default_temperature"],
                       options["default_top_p"], options["advertised_context"]))

    monkeypatch.setattr(uvicorn, "run", listen)
    return events


@pytest.mark.parametrize("mode", ["benchmark", "warmup_failure", "http"])
def test_engine_lifetime_tracks_its_owner_even_without_http(boot, monkeypatch, mode):
    from torad_tpu import startup

    config = cli.parse_server_args(["--model", "gs://test/weights", "--no-mmproj", "--global-kv-pages", "64"])
    if mode == "warmup_failure":
        def fail_warmup(*args, **kwargs):
            raise RuntimeError("failed to warm")
        monkeypatch.setattr(startup, "_warm_engine", fail_warmup)
        with pytest.raises(RuntimeError, match="failed to warm"), startup.prepare_server(config):
            pytest.fail("a failed engine must not escape startup")
    else:
        with startup.prepare_server(config, warmup="none") as runtime:
            if mode == "http":
                startup.serve_http(runtime)
                assert ("scheduler_stopped", 30.0) in boot
            assert ("engine_closed",) not in boot
    assert boot.count(("engine_closed",)) == 1
    assert boot[-1] == ("engine_closed",)


def test_source_and_packaged_launch_have_identical_effects(boot):
    from scripts import serve

    common = ["--port", "8123", "--no-mmproj", "--global-kv-pages", "64",
              "--default-temperature", "0.7", "--default-top-p", "0.9",
              "--batch-draft-depths", "1:7,8:3", "--host-kv-gb", "0"]
    model = "gs://test/model-odd4"
    assert serve.main(["--checkpoint-url", model, "--kv-dtype", "k8v4_for", "--no-bench", *common]) == 0
    source = list(boot)
    boot.clear()
    assert cli.main(["--model", model, "--kv-mode", "k8v4_for", *common]) == 0
    assert source == boot
    assert source[0][:3] == ("load", model, True)
    assert ("engine", "k8v4_for", 442_368, 32, {1: 7, 8: 3}) in source
    assert source.index(("warmup", "essential", True)) < source.index(
        ("listen", 8123, True, 0.7, 0.9, 409_600)
    )


def test_engine_receives_one_clamped_budget_and_cli_settings(boot, monkeypatch):
    from torad_tpu import startup

    budgets = []
    def clamp(gb):
        budgets.append(gb)
        return 88.5

    monkeypatch.setattr(startup, "clamp_host_kv_gb_to_available_ram", clamp)
    assert cli.main(["--model", "gs://test/ckpt", "--global-kv-pages", "64", "--no-mmproj",
                     "--no-hicache-write-through", "--quest-min-context-tokens", "81920",
                     "--no-dspark"]) == 0
    assert budgets == [224.0]
    assert ("settings", int(88.5 * 1024**3), True, False, 81920) in boot
    assert not {"TORAD_TPU_COMPACT_SNAPSHOTS", "TORAD_TPU_HICACHE_WRITE_THROUGH",
                "TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS"}.intersection(os.environ)
    assert boot[0][2] is False
    assert ("listen", 8090, False, 1.0, 1.0, 409_600) in boot


@pytest.mark.parametrize("option", ["--bench", "--bench-matrix", "--no-warmup"])
def test_server_cannot_start_a_synthetic_benchmark(boot, option):
    from scripts import serve

    with pytest.raises(SystemExit) as rejected:
        serve.main(["--model", "gs://test/odd4", option])
    assert rejected.value.code == 2
    assert not boot


def test_verify_export_round_trips_before_serving(boot, tmp_path, monkeypatch):
    from torad_tpu.models.inkling2_small.loader import gguf_stream_loader, sharded_checkpoint
    from scripts import serve

    saved = []
    monkeypatch.setattr(sharded_checkpoint, "is_sharded_checkpoint_source", lambda _: False)
    monkeypatch.setattr(gguf_stream_loader, "stream_load_inkling2_v3", lambda _: "weights")
    monkeypatch.setattr(sharded_checkpoint, "compute_weights_digest", lambda weights, _: weights)
    monkeypatch.setattr(sharded_checkpoint, "save_sharded_checkpoint",
                        lambda weights, path, **kw: saved.append((weights, path)))

    def reload(path, *, verify_sha256, load_dspark):
        assert verify_sha256 and not load_dspark
        assert saved == [("weights", path)]
        return "weights", None, None, {}

    monkeypatch.setattr(sharded_checkpoint, "load_sharded_checkpoint", reload)
    assert serve.main(["--main-url", "test.gguf", "--tokenizer-url", str(tmp_path / "tokenizer.json"),
                       "--no-dspark", "--no-mmproj", "--global-kv-pages", "64",
                       "--export-checkpoint", str(tmp_path / "checkpoint"), "--verify-export"]) == 0
    assert any(e[0] == "listen" for e in boot)


def test_explicit_page_budget_is_never_autosized(boot, monkeypatch):
    from torad_tpu.cache.paging import sizing
    from scripts import serve

    monkeypatch.setattr(sizing, "recommend_global_kv_pages", lambda *_a, **_kw: 4096)
    flags = ["--model", "gs://test/model", "--no-mmproj"]
    assert serve.main([*flags, "--global-kv-pages", "1280"]) == 0
    assert ("pages", 1280) in boot
    boot.clear()
    assert cli.main(flags) == 0
    assert ("pages", 4096) in boot


def test_explicit_checkpoint_skips_format_probe(boot, monkeypatch):
    from torad_tpu.models.inkling2_small.loader import sharded_checkpoint

    def unexpected_probe(_):
        pytest.fail("an explicit checkpoint must go directly to the checkpoint loader")

    monkeypatch.setattr(sharded_checkpoint, "is_sharded_checkpoint_source", unexpected_probe)
    model = "gs://test/checkpoint"
    flags = ["--no-mmproj", "--global-kv-pages", "64"]
    assert cli.main(["--checkpoint-url", model, *flags]) == 0
    monkeypatch.setenv("TORAD_TPU_CHECKPOINT_URL", model)
    assert cli.main(flags) == 0
    assert [e[1] for e in boot if e[0] == "load"] == [model, model]


def test_keyword_api_honors_vision_opt_out(boot, monkeypatch):
    from torad_tpu.api import app as http_app
    from torad_tpu import startup

    monkeypatch.setenv("TORAD_DISABLE_MMPROJ", "1")
    monkeypatch.setenv("TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS", "49152")
    monkeypatch.setattr(startup, "_load_startup_vision_encoder", lambda *a, **kw: pytest.fail("vision enabled"))
    assert http_app.run_v3_gguf_server(
        model_source="gs://test/model", tokenizer_source=None, dspark_source=None, host="localhost",
        port=8090, model_id="test", max_context=4096, max_batch_size=1, global_kv_pages=64,
        kv_mode="int8", api_key=None, log_level="info", mmproj_source="projector.gguf",
    ) == 0
    settings, = [e for e in boot if e[0] == "settings"]
    assert settings[-1] == cli.parse_server_args([]).quest_min_context_tokens == 49152


def test_compatibility_launch_reads_only_shared_defaults_and_honors_explicit_settings(monkeypatch):
    from torad_tpu import startup
    from torad_tpu.api.app import run_v3_gguf_server

    monkeypatch.setenv("TORAD_TPU_PORT", "not-a-port")
    monkeypatch.delenv("TORAD_MMPROJ_PATH", raising=False)
    monkeypatch.setenv("TORAD_TPU_MMPROJ", "projector.gguf")
    seen = []
    monkeypatch.setattr(startup, "run_server", lambda config: seen.append(config) or 0)
    run_v3_gguf_server(
        model_source="model.gguf", tokenizer_source=None, dspark_source=None, host="localhost",
        port=8090, model_id="test", max_context=4096, max_batch_size=1, global_kv_pages=64,
        kv_mode="int8", api_key=None, log_level="info",
    )
    assert seen[0].port == 8090
    assert seen[0].mmproj == "projector.gguf"


def test_invalid_tokenizer_fails_before_gguf_load(boot, monkeypatch):
    import tokenizers
    from torad_tpu.models.inkling2_small.loader import gguf_stream_loader, sharded_checkpoint

    def invalid(_):
        raise ValueError("invalid tokenizer")

    monkeypatch.setattr(sharded_checkpoint, "is_sharded_checkpoint_source", lambda _: False)
    monkeypatch.setattr(tokenizers, "Tokenizer", SimpleNamespace(from_file=invalid))
    monkeypatch.setattr(gguf_stream_loader, "stream_load_inkling2_v3", lambda _: pytest.fail("loaded weights"))
    with pytest.raises(ValueError, match="invalid tokenizer"):
        cli.main(["--model", "model.gguf", "--tokenizer", "bad.json"])


def test_blank_depth_override_preserves_production_depths():
    from torad_tpu.config.speculation import parse_batch_draft_depths

    cfg = cli.parse_server_args([], environ={"TORAD_TPU_BATCH_DRAFT_DEPTHS": "  "})
    assert cfg.batch_draft_depths is None or cfg.batch_draft_depths[32] == 4
    assert parse_batch_draft_depths("  ")[32] == 4
    assert parse_batch_draft_depths({}) == {}


@pytest.mark.parametrize("context", [4096, 327680, 442368])
def test_python_and_cli_resolve_the_same_execution_limits(context):
    from torad_tpu.config.server import ServerConfig

    model = "gs://test/model-odd4"
    table = {1: 7, 32: 2}
    config = ServerConfig(model=model, max_context=context, draft_depth=3, batch_draft_depths=table)
    table[1] = 1
    parsed = cli.parse_server_args(
        ["--model", model, "--max-context", str(context), "--draft-depth", "3",
         "--batch-draft-depths", "1:7,32:2"], environ={},
    )
    assert config == parsed
    assert config.advertised_context <= context
    assert config.batch_draft_depths == {1: 3, 32: 2}


@pytest.mark.parametrize("kwargs", [
    {"kv_mode": "unknown"}, {"advertised_context": -1},
    {"batch_draft_depths": {0: 4}}, {"global_kv_pages": -5},
])
def test_invalid_python_settings_fail_before_startup(kwargs):
    from torad_tpu.config.server import ServerConfig

    with pytest.raises(ValueError):
        ServerConfig(**kwargs)


def test_http_settings_resolve_once_with_argument_over_environment_and_hidden_secrets():
    from torad_tpu.config.http import DEFAULT_SSE_HEARTBEAT_S, resolve_http_settings

    env = {
        "TORAD_TPU_SSE_HEARTBEAT_S": "2.5", "TORAD_TPU_INTERNAL_ADMIN_KEY": "admin-secret",
        "TORAD_TPU_KV_HANDOFF_SECRET": "sign-secret", "TORAD_TPU_REPLICA_ID": "  ",
        "TORAD_TPU_DEDUP_BLOCKS": "1", "TORAD_TPU_ENFORCE_RATE_LIMITS": " 1 ",
        "TORAD_TPU_TURN_TOKEN_CACHE_MAX_TOKENS": "0", "TORAD_TPU_AUTOPIN_MAX_PINS": "2",
        "TORAD_TPU_BATCH_SPOOL_DIR": "/tmp/spool",
    }
    settings = resolve_http_settings(env, model_id="served", api_key="user-key")
    assert (settings.sse_heartbeat_s, settings.admin_api_key, settings.signing_secret) == (
        2.5, "admin-secret", "sign-secret")
    assert (settings.replica_id, settings.dedup_blocks, settings.enforce_rate_limits) == ("served", True, True)
    assert (settings.turn_token_cache_max_tokens, settings.autopin_max_pins, settings.autopin_min_tokens) == (1, 2, 512)
    assert settings.batch_spool_dir == "/tmp/spool"
    for secret in ("user-key", "admin-secret", "sign-secret"):
        assert secret not in repr(settings)

    explicit = resolve_http_settings(
        {**env, "TORAD_TPU_SSE_HEARTBEAT_S": "not-a-number"}, model_id="served",
        admin_api_key="", sse_heartbeat_s=1,
    )
    assert explicit.sse_heartbeat_s == 1.0 and explicit.admin_api_key == ""
    with pytest.raises(ValueError, match="TORAD_TPU_SSE_HEARTBEAT_S"):
        resolve_http_settings({"TORAD_TPU_SSE_HEARTBEAT_S": "not-a-number"}, model_id="served")
    with pytest.raises(ValueError, match="sse_heartbeat_s"):
        resolve_http_settings({"TORAD_TPU_SSE_HEARTBEAT_S": "0"}, model_id="served")
    with pytest.raises(ValueError, match="batch_poll_interval_s"):
        resolve_http_settings({}, model_id="served", batch_poll_interval_s=float("nan"))

    bare = resolve_http_settings({}, model_id="", api_key="user-key")
    assert bare.signing_secret == "user-key" and bare.replica_id == "replica-0"
    assert bare.sse_heartbeat_s == DEFAULT_SSE_HEARTBEAT_S and bare.turn_token_cache_max_tokens is None
    assert resolve_http_settings({}, model_id="m").signing_secret is None
    # One credential cannot hold two trust levels.
    assert resolve_http_settings(
        {"TORAD_TPU_INTERNAL_ADMIN_KEY": "same"}, model_id="m", api_key="same",
    ).admin_api_key is None


def test_environment_settings_are_parsed_only_when_asked_for():
    from torad_tpu.config.http import HttpEnvironment
    from torad_tpu.config.server import StartupEnvironment

    broken = {name: "x" for name in (
        "TORAD_TPU_SSE_HEARTBEAT_S", "TORAD_TPU_AUTOPIN_MIN_TOKENS", "TORAD_TPU_TURN_TOKEN_CACHE_MAX_TOKENS",
        "TORAD_TPU_QUEST_MIN_CONTEXT_TOKENS",
    )}
    assert HttpEnvironment(broken).dedup_blocks is False
    startup = StartupEnvironment({**broken, "TORAD_TPU_BG_WARMUP_WORKERS": "x"})
    assert startup.staged_warmup is True and startup.background_warmup_workers == 2
    with pytest.raises(ValueError, match="TORAD_TPU_AUTOPIN_MIN_TOKENS"):
        _ = HttpEnvironment(broken).autopin_min_tokens


def test_startup_environment_has_one_reading_of_projector_and_warmup_settings(tmp_path):
    from torad_tpu.config.server import StartupEnvironment

    empty = StartupEnvironment({})
    assert not empty.mmproj_path_set and not empty.mmproj_source_set and empty.mmproj is None
    assert empty.staged_warmup and empty.preboot_gguf_audit and empty.compile_cache_mirrors == ()
    assert empty.weights_dir.name == "weights"

    for name in ("TORAD_MMPROJ_PATH", "TORAD_TPU_MMPROJ_URL", "TORAD_MMPROJ_URL"):
        assert StartupEnvironment({name: "  "}).mmproj_source_set is False
        assert StartupEnvironment({name: "projector.gguf"}).mmproj_source_set is True
    assert StartupEnvironment({"TORAD_MMPROJ_PATH": "p.gguf"}).mmproj_path_set
    assert StartupEnvironment({"TORAD_TPU_MMPROJ": "p.gguf"}).mmproj == "p.gguf"
    assert not StartupEnvironment({"TORAD_TPU_MMPROJ_URL": "u"}).mmproj_path_set

    configured = StartupEnvironment({
        "TORAD_TPU_WEIGHTS_DIR": str(tmp_path), "TORAD_TPU_STAGED_WARMUP": " 0 ",
        "TORAD_TPU_PREBOOT_GGUF_AUDIT": "0", "TORAD_TPU_BG_WARMUP_WORKERS": "0",
        "TORAD_TPU_COMPILE_CACHE_MIRRORS": "gs://a, ,gs://b/",
    })
    assert configured.weights_dir == tmp_path
    assert not configured.staged_warmup and not configured.preboot_gguf_audit
    assert configured.background_warmup_workers == 1
    assert configured.compile_cache_mirrors == ("gs://a", "gs://b/")


def test_app_resolves_http_settings_at_build_and_keeps_programmatic_opt_outs(monkeypatch):
    from torad_tpu.api.anthropic.signatures import ThinkingBlockSignatureCodecV3
    from torad_tpu.api.app import build_v3_app
    from torad_tpu.scheduler.interface import SchedulerStatus

    class Scheduler:
        engine = SimpleNamespace(devices=[], max_slots=8, num_chips=4)
        use_dspark = False

        def status(self):
            return SchedulerStatus(alive=True, active=0, prefilling=0, pending=0)

        def stop(self):
            pass

    def build(**kwargs):
        return build_v3_app(Scheduler(), SimpleNamespace(get_vocab=dict), model_id="m",
                            max_context=4096, enable_preemption_watcher=False, **kwargs)

    def signature(app):
        return app.state.thinking_signature_codec.sign_thinking("t", model_id="m")

    expected = ThinkingBlockSignatureCodecV3(secret_key="handoff").sign_thinking("t", model_id="m")
    monkeypatch.setenv("TORAD_TPU_KV_HANDOFF_SECRET", "handoff")
    monkeypatch.setenv("TORAD_TPU_SSE_HEARTBEAT_S", "not-a-number")
    app = build(api_key="user-key", sse_heartbeat_s=3)
    assert signature(app) == expected and app.state.sse_heartbeat_s == 3.0

    monkeypatch.delenv("TORAD_TPU_KV_HANDOFF_SECRET")
    monkeypatch.setenv("TORAD_TPU_SSE_HEARTBEAT_S", "7")
    app = build(api_key="user-key")
    assert signature(app) == ThinkingBlockSignatureCodecV3(secret_key="user-key").sign_thinking("t", model_id="m")
    assert app.state.sse_heartbeat_s == 7.0

    monkeypatch.setenv("TORAD_TPU_SSE_HEARTBEAT_S", "inf")
    with pytest.raises(ValueError, match="sse_heartbeat_s"):
        build()


def test_default_batch_depths_keep_canonical_cache_tag_and_min_input_preserves_mirrors(boot, tmp_path, monkeypatch):
    from torad_tpu import startup
    from torad_tpu.config.speculation import DEFAULT_BATCH_DRAFT_DEPTHS

    canonical = startup._build_compile_cache_tag(
        max_context=442368, kv_mode="k8v4_for", draft_depth=7, max_batch_size=32, libtpu_init_args="",
    )
    with_defaults = startup._build_compile_cache_tag(
        max_context=442368, kv_mode="k8v4_for", draft_depth=7, max_batch_size=32, libtpu_init_args="",
        batch_draft_depths=DEFAULT_BATCH_DRAFT_DEPTHS,
    )
    with_custom = startup._build_compile_cache_tag(
        max_context=442368, kv_mode="k8v4_for", draft_depth=7, max_batch_size=32, libtpu_init_args="",
        batch_draft_depths={**DEFAULT_BATCH_DRAFT_DEPTHS, 32: 2},
    )
    assert with_defaults == canonical == "ctx442368-k8v4_for-d7-b32"
    assert with_custom != canonical and "-k" in with_custom

    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_bytes(b"{}")
    cache_dir = tmp_path / "jax_cache"
    cache_dir.mkdir()
    monkeypatch.setenv("TORAD_TPU_MIN_MESSAGE_INPUT_TOKENS", "200000")
    monkeypatch.setenv("TORAD_TPU_API_KEY", "test-isolated-key")
    monkeypatch.setenv("TORAD_TPU_COMPILE_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("TORAD_TPU_COMPILE_CACHE_MIRRORS", "gs://mirror-a/ckpt")

    from torad_tpu.models.inkling2_small.loader import sharded_checkpoint
    restored: list[str] = []
    uploaded: list[str] = []
    verify_flags: list[bool] = []
    monkeypatch.setattr(
        sharded_checkpoint, "maybe_restore_compile_cache_from_checkpoint",
        lambda prefix, *_a, **_kw: restored.append(prefix) or False,
    )
    monkeypatch.setattr(
        sharded_checkpoint, "upload_compile_cache_to_checkpoint",
        lambda _dir, prefix, **_kw: uploaded.append(prefix) or {"uploaded": 1},
    )
    orig_load = sharded_checkpoint.load_sharded_checkpoint

    def capture_load(source, **kwargs):
        verify_flags.append(bool(kwargs.get("verify_sha256")))
        res = orig_load(source, **kwargs)
        return res[0], res[1], tok_file, SimpleNamespace(manifest_sha256="manifest-digest")

    monkeypatch.setattr(sharded_checkpoint, "load_sharded_checkpoint", capture_load)
    config = cli.parse_server_args([
        "--model", "gs://prod-bucket/ckpt", "--no-mmproj", "--global-kv-pages", "64",
        "--compile-cache-dir", str(cache_dir),
    ])
    with startup.prepare_server(config, warmup="none") as runtime:
        (cache_dir / "compiled-entry").write_bytes(b"x")
        runtime.warmer.sync_completed_cache()
        assert runtime.manifest_sha256 == "manifest-digest"
        assert runtime.tokenizer_sha256 is not None
    assert verify_flags == [False]
    assert restored == ["gs://mirror-a/ckpt"]
    assert uploaded == ["gs://mirror-a/ckpt"]


@pytest.mark.parametrize("warmup", ["all", "none"])
def test_new_keys_publish_during_warmup_to_every_destination_and_flush_on_exit(boot, tmp_path, monkeypatch, warmup):
    from contextlib import nullcontext
    from threading import Event, get_ident

    from torad_tpu import startup
    from torad_tpu.models.inkling2_small.loader import sharded_checkpoint

    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "other-tag").touch()  # Compiled for another configuration; never published under this tag.
    primary, export, mirror = ("gs://bucket/" + suffix for suffix in ("ckpt", "export", "mirror"))
    config = replace(
        cli.parse_server_args(["--model", primary, "--no-mmproj"], environ={}),
        compile_cache_dir=str(cache), export_checkpoint=export,
    )
    monkeypatch.delenv("TORAD_TPU_MIN_MESSAGE_INPUT_TOKENS", raising=False)
    monkeypatch.setenv("TORAD_TPU_COMPILE_CACHE_MIRRORS", f" {mirror}/, {primary}, {export}/, {mirror}")
    main_thread = get_ident()
    uploads, vision_calls = [], []
    first, second = Event(), Event()
    params = {"global_kv_pages": 4096}
    fingerprint = {"jax_version": "test"}
    report = {"shapes": [], "cache_diagnostics": {"cache_hits": 1, "new_compilations": 2}}

    def load(config, model_source, cache_dir, cache_path, cache_tag, *, restored_cache_keys, **kwargs):
        assert cache_path == cache and kwargs["compile_cache_mirrors"] == (mirror + "/", primary, export + "/", mirror)
        (cache / "load").touch()
        (cache / "restored").touch()  # Already present at the checkpoint or mirror it came from.
        restored_cache_keys.add("restored")
        return None, None, None, primary, None, None

    def warm(*, tier, run_dummy_exec, on_wave_done):
        assert warmup == "all" and tier == "all" and run_dummy_exec
        (cache / "wave1").touch()
        on_wave_done()
        assert first.wait(10), "no publication during foreground compilation"
        (cache / "wave2").touch()
        on_wave_done()
        assert second.wait(10)
        return report

    def make(*args):
        (cache / "engine").touch()
        engine = SimpleNamespace(
            warmup_shapes=warm, compile_cache_static_params=lambda: params,
            quiesce_compiles_for_cache_snapshot=nullcontext, close=lambda: None,
        )
        return engine, SimpleNamespace(warmup_buckets=vision_calls.append)

    def upload(directory, prefix, *, cache_tag, only_keys, snapshot_quiesce_ctx, static_buffer_params):
        assert get_ident() != main_thread
        assert directory == cache and cache_tag.startswith("ctx")
        assert snapshot_quiesce_ctx is nullcontext and static_buffer_params == params
        uploads.append((prefix, only_keys))
        if prefix == mirror:
            if "wave1" in only_keys:
                first.set()
            if "wave2" in only_keys:
                second.set()
        return {"uploaded_keys": only_keys, "already_present_keys": []}

    monkeypatch.setattr(startup, "_load_model", load)
    monkeypatch.setattr(startup, "_make_engine", make)
    monkeypatch.setattr(sharded_checkpoint, "upload_compile_cache_to_checkpoint", upload)
    monkeypatch.setattr(sharded_checkpoint, "_runtime_compile_cache_fingerprint", lambda: fingerprint)
    with startup.prepare_server(config, warmup=warmup) as runtime:
        assert runtime.warmer.warmup_report() == (report if warmup == "all" else None)
        assert runtime.warmer.flush_cache_publications()
        status = runtime.warmer.publication_status()
        assert status["destinations"] == [primary, export, mirror]
        assert status["fingerprint"] == fingerprint
        assert status["static_buffer_params"] == params
        assert status["compilation_complete"]
        assert vision_calls == ([(256, 1024, 4096)] if warmup == "all" else [])
        (cache / "cell").touch()
        (cache / "cell-atime").touch()

    expected = [["engine", "load", "wave1"], ["wave2"]] if warmup == "all" else [["engine", "load"]]
    assert uploads == [
        (prefix, keys) for keys in [*expected, ["cell"]] for prefix in [primary, export, mirror]
    ]
    assert runtime.warmer.publication_status()["cache_publication_complete"]


def test_failed_warmup_still_publishes_finished_executables(tmp_path, monkeypatch):
    from torad_tpu import startup
    from torad_tpu.models.inkling2_small.loader import sharded_checkpoint

    uploads = []
    monkeypatch.delenv("TORAD_TPU_COMPILE_CACHE_MIRRORS", raising=False)
    config = cli.parse_server_args(["--model", "gs://test/model"], environ={})

    def fail(*, tier, run_dummy_exec, on_wave_done):
        (tmp_path / "completed").touch()
        raise RuntimeError("later shape failed")

    monkeypatch.setattr(
        sharded_checkpoint, "upload_compile_cache_to_checkpoint",
        lambda *args, **kw: uploads.append(kw["only_keys"]),
    )
    monkeypatch.setattr(sharded_checkpoint, "_runtime_compile_cache_fingerprint", dict)
    with pytest.raises(RuntimeError, match="later shape failed"):
        startup._warm_engine(
            config, SimpleNamespace(warmup_shapes=fail), None, "gs://test/model", tmp_path, "tag", mode="all",
        )
    assert uploads == [["completed"]]
