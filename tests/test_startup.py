"""The source launcher and installed command must start the same server."""

from __future__ import annotations

from torad_tpu.scheduler import loop as scheduler_loop
from dataclasses import replace
import os
from types import SimpleNamespace

import pytest

from torad_tpu import cli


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

        return SimpleNamespace(warmup_shapes=warmup, dspark_weights=kwargs["dspark_weights"])

    monkeypatch.setattr(engine, "LiveTPUv3Engine", device)
    monkeypatch.setattr(scheduler_loop, "AsyncLiveTPUv3Scheduler", lambda *a, **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(http_app, "build_v3_app", lambda sched, tok, **kw: (sched, kw))

    def listen(app, **kwargs):
        scheduler, options = app
        events.append(("listen", kwargs["port"], scheduler.use_dspark, options["default_temperature"],
                       options["default_top_p"], options["advertised_context"]))

    monkeypatch.setattr(uvicorn, "run", listen)
    return events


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


def test_source_benchmarks_use_shared_boot_and_matrix_does_not_listen(boot, monkeypatch):
    from scripts import serve

    seen = []
    from benchmarks import startup as experiments
    monkeypatch.setattr(experiments, "run_matrix", lambda runtime, args: seen.append(runtime.config.kv_mode) or 0)
    options = ["--model", "gs://test/odd4", "--no-mmproj", "--global-kv-pages", "64"]
    assert serve.main([*options, "--bench-matrix", "--no-warmup"]) == 0
    assert seen == ["k8v4_for"]
    assert not any(e[0] in ("warmup", "listen") for e in boot)
    assert serve.main([*options, "--bench-matrix"]) == 0
    assert ("warmup", "all", True) in boot
    assert not any(e[0] == "listen" for e in boot)
    monkeypatch.setattr(experiments, "run_startup_coherence_and_bench", lambda *a, **kw: seen.append("bench") or {})
    assert serve.main([*options, "--bench"]) == 0
    assert seen[-1] == "bench"
    assert any(e[0] == "listen" for e in boot)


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
    monkeypatch.setattr(startup, "_load_startup_vision_encoder", lambda *a, **kw: pytest.fail("vision enabled"))
    assert http_app.run_v3_gguf_server(
        model_source="gs://test/model", tokenizer_source=None, dspark_source=None, host="localhost",
        port=8090, model_id="test", max_context=4096, max_batch_size=1, global_kv_pages=64,
        kv_mode="int8", api_key=None, log_level="info", mmproj_source="projector.gguf",
    ) == 0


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
