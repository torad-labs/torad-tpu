"""Tests for Inkling 2 Small tokenizer adapter, configurable FastAPI server, and source-free ELF binary.

Covers:
  1. `Inkling2Tokenizer` (real Rust `tokenizers` BPE round-trip, fallback byte tokenizer,
     multi-turn byte- & token-identical chat prefix formatting, and `<tool_use>` / OpenAI
     `tool_calls` extraction).
  2. Configurable CLI flags + `TORAD_TPU_*` env vars (zero hardcoded gateway IPs) +
     v2 4-chip shard manifest validation.
  3. FastAPI server endpoints (`/health`, `/metrics`, `/v1/models`, `/v1/chat/completions`
     JSON + SSE, `/v1/messages` JSON + SSE) + Bearer / `x-api-key` auth guard (`401`/`200`).
  4. End-to-end Source-Free Linux x86_64 Binary Test (`scripts/build_binary.py --quick`):
       - Literally ZERO `.py` / `.c` / `.pyc` files in built bundle and `.tar.gz`
       - Valid stripped ELF 64-bit x86_64 headers on `torad-tpu-serve` and every `.so`
       - `jax.export.deserialize(...)` round-trip with `platforms == ('tpu',)` on every `.jexp`
       - Spawns actual compiled `./torad-tpu-serve` ELF binary from `cwd=/tmp` with
         `PYTHONPATH=""` and verifies live HTTP `/health`, `/metrics`, `/v1/models`,
         `/v1/chat/completions` (JSON + SSE), and `/v1/messages` (JSON + SSE).
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import jax.export as jexport
import pytest
from fastapi.testclient import TestClient

from models.inkling2_small.serving.engine import LocalMockRunner
from models.inkling2_small.serving.server_cli import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_HOST,
    DEFAULT_MAX_CONTEXT,
    DEFAULT_MODEL_ID,
    DEFAULT_PORT,
    ServerConfig,
    V2_MANIFEST_FORMAT,
    build_serving_components,
    create_fastapi_app,
    load_v2_shard_manifest,
    parse_server_args,
)
from models.inkling2_small.serving.tokenizer_adapter import (
    Inkling2Tokenizer,
    build_synthetic_bpe_tokenizer,
    extract_text_and_tool_calls,
    format_chat_prompt,
    parse_tool_calls,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
BUILD_BINARY_SCRIPT = REPO_ROOT / "scripts" / "build_binary.py"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _assert_elf64_x86_64(path: Path) -> None:
    header = path.read_bytes()[:20]
    assert len(header) == 20, f"Truncated binary: {path}"
    assert header[:4] == b"\x7fELF", f"Missing ELF magic in {path}"
    assert header[4] == 2, f"Expected 64-bit ELF in {path}, got class {header[4]}"
    assert int.from_bytes(header[18:20], "little") == 62, f"Expected x86_64 ELF in {path}"


def _http_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], bytes]:
    req_headers = dict(headers or {})
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), {k.lower(): v for k, v in exc.headers.items()}, exc.read()


# ---------------------------------------------------------------------------
# 1. Tokenizer Adapter Tests (Rust BPE + fallback + prefix stability + tools)
# ---------------------------------------------------------------------------
def test_rust_bpe_tokenizer_roundtrip_and_fallback(tmp_path: Path) -> None:
    tok_file = build_synthetic_bpe_tokenizer(tmp_path / "tokenizer.json", vocab_size=512)
    assert tok_file.is_file()

    tok = Inkling2Tokenizer(tok_file)
    assert tok.is_rust_backed is True
    assert tok.backend == "hf_tokenizers"
    assert tok.vocab_size >= 270
    assert tok.eos_token_id == 2

    sample = (
        "<|system|>\nYou are Inkling 2 Small.\n<|/system|>\n"
        "<|user|>\ndef fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n<|/user|>\n"
        "<|assistant|>\n"
    )
    ids = tok.encode(sample)
    assert len(ids) > 0
    assert all(isinstance(i, int) for i in ids)
    assert tok.decode(ids) == sample

    # Deterministic fallback byte tokenizer
    fb = Inkling2Tokenizer(None)
    assert fb.is_rust_backed is False
    assert fb.backend == "fallback_byte"
    a = "Hello Inkling 2! "
    b = "291K context UTF-8 café 🚀"
    assert fb.encode(a + b) == fb.encode(a) + fb.encode(b)
    assert fb.decode(fb.encode(a + b)) == a + b


def test_multiturn_chat_prompt_byte_and_token_prefix_determinism(tmp_path: Path) -> None:
    tok_file = build_synthetic_bpe_tokenizer(tmp_path / "tokenizer.json")
    tok = Inkling2Tokenizer(tok_file)

    system_blocks = [{"type": "text", "text": "You are Claude Code on TPU v5p.", "cache_control": {"type": "ephemeral"}}]
    tools_a = [
        {"name": "bash", "description": "Run shell", "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
    ]
    # Permuted dict key ordering + transient cache_control must yield identical bytes!
    tools_b = [
        {"cache_control": {"type": "ephemeral"}, "input_schema": {"properties": {"cmd": {"type": "string"}}, "type": "object"}, "description": "Run shell", "name": "bash"},
    ]

    turn1_msgs = [{"role": "user", "content": "Inspect server_cli.py"}]
    turn2_msgs = turn1_msgs + [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Running ls now."},
                {"type": "tool_use", "id": "toolu_01", "name": "bash", "input": {"cmd": "ls"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01", "content": "server_cli.py\n"},
            ],
        },
    ]

    p1_a = format_chat_prompt(turn1_msgs, system=system_blocks, tools=tools_a)
    p1_b = format_chat_prompt(turn1_msgs, system=system_blocks, tools=tools_b)
    assert p1_a == p1_b, "Canonical formatting must ignore dict key order and cache_control"

    p2 = format_chat_prompt(turn2_msgs, system=system_blocks, tools=tools_b)
    # Turn 1 prompt (including trailing `<|assistant|>\n`) must be a strict byte prefix of Turn 2!
    assert p2.startswith(p1_a)

    ids1 = tok.encode(p1_a)
    ids2 = tok.encode(p2)
    assert ids2[: len(ids1)] == ids1, "Rust BPE token IDs must stay prefix-identical across turns!"


def test_parse_tool_calls_anthropic_and_openai_formats() -> None:
    # 1. Inkling 2 / Anthropic `<tool_use>` with nested JSON
    anth_text = (
        "Let me check the files.\n"
        '<tool_use>{"id": "toolu_abc", "name": "bash", '
        '"input": {"cmd": "pytest -v", "env": {"MODE": "fast"}}}</tool_use>'
    )
    clean_a, calls_a = extract_text_and_tool_calls(anth_text)
    assert clean_a == "Let me check the files."
    assert len(calls_a) == 1
    assert calls_a[0]["id"] == "toolu_abc"
    assert calls_a[0]["name"] == "bash"
    assert calls_a[0]["input"] == {"cmd": "pytest -v", "env": {"MODE": "fast"}}
    assert calls_a[0]["function"]["name"] == "bash"
    assert json.loads(calls_a[0]["function"]["arguments"]) == {"cmd": "pytest -v", "env": {"MODE": "fast"}}

    # 2. OpenAI `tool_calls` JSON block (both fenced and raw)
    oai_text = (
        "Calling two tools:\n"
        "```json\n"
        '{"tool_calls": ['
        '{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\\"path\\": \\"a.py\\"}"}},'
        '{"id": "call_2", "type": "function", "function": {"name": "grep", "arguments": "{\\"q\\": \\"main\\"}"}}'
        "]}\n"
        "```"
    )
    calls_o = parse_tool_calls(oai_text)
    assert len(calls_o) == 2
    assert calls_o[0]["id"] == "call_1"
    assert calls_o[0]["name"] == "read_file"
    assert calls_o[0]["input"] == {"path": "a.py"}
    assert calls_o[1]["name"] == "grep"
    assert calls_o[1]["input"] == {"q": "main"}


# ---------------------------------------------------------------------------
# 2. Configurable CLI, Env Vars & Shard Manifest Validation Tests
# ---------------------------------------------------------------------------
def test_cli_defaults_env_vars_and_overrides() -> None:
    # Defaults: NEVER hardcode 172.17.0.1!
    cfg_default = parse_server_args([], environ={})
    assert cfg_default.host == DEFAULT_HOST == "127.0.0.1"
    assert cfg_default.port == DEFAULT_PORT == 8090
    assert cfg_default.kv_mode == "adaptive_fwht_int4"
    assert cfg_default.max_context == DEFAULT_MAX_CONTEXT == 294912
    assert cfg_default.chunk_size == DEFAULT_CHUNK_SIZE == 2048
    assert cfg_default.model_id == DEFAULT_MODEL_ID
    assert cfg_default.api_key is None
    assert cfg_default.mock is False

    # Env vars configure gateway bind IP, port, auth key, and mode cleanly
    env = {
        "TORAD_TPU_HOST": "172.17.0.1",
        "TORAD_TPU_PORT": "8099",
        "TORAD_TPU_KV_MODE": "int8",
        "TORAD_TPU_MAX_CONTEXT": "131072",
        "TORAD_TPU_CHUNK_SIZE": "1024",
        "TORAD_TPU_API_KEY": "env-secret-token",
        "TORAD_TPU_MOCK": "1",
        "TORAD_TPU_MODEL_ID": "inkling-2-custom",
    }
    cfg_env = parse_server_args([], environ=env)
    assert cfg_env.host == "172.17.0.1"
    assert cfg_env.port == 8099
    assert cfg_env.kv_mode == "int8"
    assert cfg_env.max_context == 131072
    assert cfg_env.chunk_size == 1024
    assert cfg_env.api_key == "env-secret-token"
    assert cfg_env.mock is True
    assert cfg_env.model_id == "inkling-2-custom"

    # Explicit CLI flags override env vars
    cfg_cli = parse_server_args(
        ["--host", "0.0.0.0", "--port", "9090", "--kv-mode", "adaptive_k8v4", "--api-key", "cli-key"],
        environ=env,
    )
    assert cfg_cli.host == "0.0.0.0"
    assert cfg_cli.port == 9090
    assert cfg_cli.kv_mode == "adaptive_k8v4"
    assert cfg_cli.api_key == "cli-key"


def test_load_v2_shard_manifest_validation(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards_v2"
    shards_map: dict[str, Any] = {}
    for c in range(4):
        cdir = shard_dir / f"chip_{c}"
        cdir.mkdir(parents=True)
        (cdir / "globals.safetensors").write_bytes(b"mock-safetensors-global")
        (cdir / "layer_00.safetensors").write_bytes(b"mock-safetensors-layer0")
        shards_map[f"chip_{c}"] = {
            "globals": {"path": f"chip_{c}/globals.safetensors"},
            "layers": {"0": {"path": f"chip_{c}/layer_00.safetensors"}},
        }
    manifest = {
        "format": V2_MANIFEST_FORMAT,
        "num_chips": 4,
        "layers_packed": [0],
        "shards": shards_map,
    }
    (shard_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    loaded = load_v2_shard_manifest(shard_dir)
    assert loaded["format"] == V2_MANIFEST_FORMAT
    assert loaded["num_chips"] == 4

    # Corrupt format -> ValueError
    bad_dir = tmp_path / "bad_shards"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text(json.dumps({"format": "legacy_v0", "num_chips": 4}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported shard manifest format"):
        load_v2_shard_manifest(bad_dir)


# ---------------------------------------------------------------------------
# 3. FastAPI Server Tests (Auth, Health, Metrics, Models, OpenAI & Anthropic JSON + SSE)
# ---------------------------------------------------------------------------
def test_fastapi_server_auth_and_all_endpoints(tmp_path: Path) -> None:
    tok_file = build_synthetic_bpe_tokenizer(tmp_path / "tokenizer.json")
    cfg = ServerConfig(
        host="127.0.0.1",
        port=0,
        tokenizer=str(tok_file),
        kv_mode="adaptive_fwht_int4",
        max_context=294912,
        chunk_size=2048,
        api_key="torad-test-secret",
        mock=True,
        model_id="inkling-2-small",
    )
    engine, tokenizer, shard_manifest, exported_manifest = build_serving_components(cfg)
    app = create_fastapi_app(
        engine,
        tokenizer,
        model_id=cfg.model_id,
        kv_mode=cfg.kv_mode,
        max_context=cfg.max_context,
        mode=cfg.runtime_mode,
        api_key=cfg.api_key,
        shard_manifest=shard_manifest,
        exported_manifest=exported_manifest,
    )
    client = TestClient(app)

    # 1. GET /health (open liveness probe)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    h_json = r_health.json()
    assert h_json["status"] == "ok"
    assert h_json["model"] == "inkling-2-small"
    assert h_json["kv_mode"] == "adaptive_fwht_int4"
    assert h_json["max_context"] == 294912
    assert h_json["mode"] == "mock"
    assert h_json["tokenizer_backend"] == "hf_tokenizers"

    # 2. Bearer / x-api-key rejection (401) & acceptance (200)
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert (
        client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]}).status_code
        == 401
    )
    assert (
        client.post("/v1/messages", json={"messages": [{"role": "user", "content": "hi"}]}).status_code
        == 401
    )

    auth_bearer = {"Authorization": "Bearer torad-test-secret"}
    auth_xkey = {"x-api-key": "torad-test-secret"}

    # 3. GET /v1/models
    r_models = client.get("/v1/models", headers=auth_bearer)
    assert r_models.status_code == 200
    m_json = r_models.json()
    assert m_json["object"] == "list"
    assert m_json["data"][0]["id"] == "inkling-2-small"

    # 4. POST /v1/chat/completions (JSON + scripted tool_use + SSE)
    assert isinstance(engine.runner, LocalMockRunner)
    engine.runner.queue_response_text("sess_oai_1", "Hello from Inkling 2 on TPU v5p!")
    r_oai = client.post(
        "/v1/chat/completions",
        headers={**auth_bearer, "X-Session-Id": "sess_oai_1"},
        json={
            "model": "inkling-2-small",
            "messages": [{"role": "user", "content": "Say hello"}],
            "max_tokens": 64,
        },
    )
    assert r_oai.status_code == 200
    oai_body = r_oai.json()
    assert oai_body["object"] == "chat.completion"
    assert oai_body["choices"][0]["message"]["content"] == "Hello from Inkling 2 on TPU v5p!"
    assert oai_body["usage"]["completion_tokens"] > 0

    # OpenAI SSE streaming
    engine.runner.queue_response_text("sess_oai_sse", "Streamed OpenAI tokens.")
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={**auth_bearer, "X-Session-Id": "sess_oai_sse"},
        json={
            "model": "inkling-2-small",
            "messages": [{"role": "user", "content": "Stream please"}],
            "max_tokens": 64,
            "stream": True,
        },
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        raw_sse = "".join(resp.iter_text())
    assert "data: [DONE]\n\n" in raw_sse
    data_lines = [ln[6:] for ln in raw_sse.splitlines() if ln.startswith("data: ") and ln != "data: [DONE]"]
    assert len(data_lines) >= 2
    collected = "".join(json.loads(dl)["choices"][0]["delta"].get("content", "") for dl in data_lines)
    assert collected == "Streamed OpenAI tokens."

    # 5. POST /v1/messages (Anthropic JSON + SSE with x-api-key)
    engine.runner.queue_response_text(
        "sess_anth_1",
        'Checking now. <tool_use>{"id": "toolu_99", "name": "bash", "input": {"cmd": "uname -m"}}</tool_use>',
    )
    r_anth = client.post(
        "/v1/messages",
        headers={**auth_xkey, "X-Session-Id": "sess_anth_1"},
        json={
            "model": "inkling-2-small",
            "system": "You are Inkling 2.",
            "messages": [{"role": "user", "content": "What arch is this?"}],
            "max_tokens": 128,
        },
    )
    assert r_anth.status_code == 200
    anth_body = r_anth.json()
    assert anth_body["type"] == "message"
    assert anth_body["stop_reason"] == "tool_use"
    assert any(b["type"] == "tool_use" and b["name"] == "bash" for b in anth_body["content"])

    # Anthropic SSE streaming
    engine.runner.queue_response_text("sess_anth_sse", "Anthropic SSE works cleanly.")
    with client.stream(
        "POST",
        "/v1/messages",
        headers={**auth_xkey, "X-Session-Id": "sess_anth_sse"},
        json={
            "model": "inkling-2-small",
            "messages": [{"role": "user", "content": "Stream anthropic"}],
            "max_tokens": 64,
            "stream": True,
        },
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        anth_sse = "".join(resp.iter_text())
    assert "event: message_start\n" in anth_sse
    assert "event: content_block_delta\n" in anth_sse
    assert "event: message_stop\n" in anth_sse

    # 6. GET /metrics reflects executed requests
    r_met = client.get("/metrics")
    assert r_met.status_code == 200
    met = r_met.json()
    assert met["model"] == "inkling-2-small"
    assert met["continuous_batching"] is True
    assert met["scheduler"]["total_decode_tokens"] > 0
    assert met["sessions"]["total"] >= 1


def test_configurable_max_context_system_prefix_and_prefix_bundle(tmp_path: Path) -> None:
    """Verify --max-context enforcement, --system-prefix-file sharing across OpenAI+Anthropic,
    and --prefix-bundle cryptographic warm attach + kv-mode mismatch rejection.
    """
    from models.inkling2_small.serving.prefix_bundle import (
        BundleMismatchError,
        BundlePin,
        save_prefix_bundle,
    )

    tok_file = build_synthetic_bpe_tokenizer(tmp_path / "tokenizer.json", vocab_size=512)
    # Build a >= 260-token shared system prompt so at least 2 full 128-token Radix blocks get pinned
    sys_prompt = "You are Inkling 2 Small running Claude Code on TPU v5p-8. " * 20
    sys_file = tmp_path / "shared_system_prompt.txt"
    sys_file.write_text(sys_prompt, encoding="utf-8")

    # 1. CLI + env parsing for new flags
    cfg_parsed = parse_server_args(
        [
            "--max-context",
            "16384",
            "--max-batch-size",
            "24",
            "--system-prefix-file",
            str(sys_file),
            "--inject-system-prefix",
            "--mock",
        ],
        environ={},
    )
    assert cfg_parsed.max_context == 16384
    assert cfg_parsed.max_batch_size == 24
    assert cfg_parsed.system_prefix_file == str(sys_file)
    assert cfg_parsed.inject_system_prefix is True

    # 2. Boot with --system-prefix-file + --inject-system-prefix + small --max-context=1024
    cfg = ServerConfig(
        host="127.0.0.1",
        port=0,
        tokenizer=str(tok_file),
        kv_mode="adaptive_fwht_int4",
        max_context=1024,
        chunk_size=256,
        max_batch_size=16,
        system_prefix_file=str(sys_file),
        inject_system_prefix=True,
        mock=True,
    )
    engine, tokenizer, shard_manifest, exported_manifest = build_serving_components(cfg)
    app = create_fastapi_app(
        engine,
        tokenizer,
        model_id=cfg.model_id,
        kv_mode=cfg.kv_mode,
        max_context=cfg.max_context,
        mode=cfg.runtime_mode,
        shard_manifest=shard_manifest,
        exported_manifest=exported_manifest,
        system_prefix_text=sys_prompt,
        inject_system_prefix=True,
    )

    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["pinned_system_prefix_pages"] >= 2
        assert health["pinned_system_prefix_tokens"] >= 256
        # Bootstrap session closed cleanly -> 0 open/paused sessions!
        assert health["active_sessions"] == 0
        assert health["paused_sessions"] == 0

        assert isinstance(engine.runner, LocalMockRunner)
        engine.runner.queue_response_text("sess_anth_shared", "Anthropic shared prefix hit!")
        engine.runner.queue_response_text("sess_oai_shared", "OpenAI shared prefix hit!")

        # Session A (Anthropic, explicit system prompt matching pinned file) -> 100% prefix hit!
        r_a = client.post(
            "/v1/messages",
            headers={"X-Session-Id": "sess_anth_shared"},
            json={
                "model": "inkling-2-small",
                "system": sys_prompt,
                "messages": [{"role": "user", "content": "Hello A"}],
                "max_tokens": 32,
            },
        )
        assert r_a.status_code == 200
        assert r_a.json()["usage"]["cache_read_input_tokens"] >= 256

        # Session B (OpenAI, omits system prompt -> auto-injected & hits SAME pinned KV pages!)
        r_b = client.post(
            "/v1/chat/completions",
            headers={"X-Session-Id": "sess_oai_shared"},
            json={
                "model": "inkling-2-small",
                "messages": [{"role": "user", "content": "Hello B"}],
                "max_tokens": 32,
            },
        )
        assert r_b.status_code == 200
        assert r_b.json()["usage"]["prompt_tokens_details"]["cached_tokens"] >= 256

        # Session C exceeding --max-context=1024 -> cleanly rejected with HTTP 400!
        r_too_long = client.post(
            "/v1/chat/completions",
            headers={"X-Session-Id": "sess_too_long"},
            json={
                "model": "inkling-2-small",
                "messages": [{"role": "user", "content": "overflow " * 600}],
                "max_tokens": 16,
            },
        )
        assert r_too_long.status_code == 400
        assert "max_context=1024" in r_too_long.json()["error"]["message"]

    # 3. Persisted --prefix-bundle warm attach (zero boot prefill) + strict kv_mode mismatch check!
    bundle_dir = tmp_path / "sys_prefix_bundle"
    formatted_sys = f"<|system|>\n{sys_prompt}\n<|/system|>\n"
    sys_toks = tokenizer.encode(formatted_sys)
    # Build a clean session holding just the system prefix and save its 4-part bundle
    src_cfg = ServerConfig(
        tokenizer=str(tok_file),
        kv_mode="adaptive_fwht_int4",
        max_context=1024,
        mock=True,
    )
    src_engine, src_tok, _, _ = build_serving_components(src_cfg)
    src_engine.kv_manager.create_session("bundle_src", [])
    src_sess = src_engine.kv_manager.sessions["bundle_src"]
    import numpy as np

    sys_arr = np.asarray(sys_toks, dtype=np.int32)
    pf_out = src_engine.runner.prefill_chunk(src_sess, sys_arr, 0, src_engine.kv_manager.pool)
    src_engine.kv_manager.append_tokens(
        "bundle_src",
        sys_arr,
        k_global=pf_out.k_global,
        v_global=pf_out.v_global,
        k_local=pf_out.k_local,
        v_local=pf_out.v_local,
    )
    src_sess.conv_state = pf_out.conv_state
    pin = BundlePin(
        model_revision="inkling2-small-test",
        pack_recipe="v2-4.5bpw-int8",
        tokenizer_sha256="tok-sha-test",
        template_sha256="tpl-sha-test",
        kv_format="fwht_int4",
    )
    save_prefix_bundle(
        bundle_dir,
        pin=pin,
        manager=src_engine.kv_manager,
        session_id="bundle_src",
        overwrite=True,
    )

    # Boot fresh server from --prefix-bundle + --system-prefix-file -> zero prefill at boot!
    bundle_cfg = ServerConfig(
        tokenizer=str(tok_file),
        kv_mode="adaptive_fwht_int4",
        max_context=1024,
        system_prefix_file=str(sys_file),
        prefix_bundle=str(bundle_dir),
        mock=True,
    )
    b_engine, b_tok, _, _ = build_serving_components(bundle_cfg)
    assert b_engine.metrics()["prefix_cache"]["pinned_system_prefix_pages"] >= 2
    assert b_engine.metrics()["prefix_cache"]["prefill_tokens_total"] == 0

    # Mismatched --kv-mode (int8 vs fwht_int4 bundle) MUST fail loudly!
    bad_cfg = ServerConfig(
        tokenizer=str(tok_file),
        kv_mode="int8",
        max_context=1024,
        system_prefix_file=str(sys_file),
        prefix_bundle=str(bundle_dir),
        mock=True,
    )
    with pytest.raises(BundleMismatchError):
        build_serving_components(bad_cfg)


def test_active_only_concurrent_http_continuous_batching(tmp_path: Path) -> None:
    """Prove concurrent HTTP requests truly coalesce into ONE active decode batch while
    idle/paused sessions consume ZERO decode slots (throughput scales by active decodes,
    NEVER divided by total open sessions!).
    """
    from concurrent.futures import ThreadPoolExecutor
    import uvicorn

    tok_file = build_synthetic_bpe_tokenizer(tmp_path / "tokenizer.json", vocab_size=512)
    cfg = ServerConfig(
        host="127.0.0.1",
        port=0,
        tokenizer=str(tok_file),
        kv_mode="adaptive_fwht_int4",
        max_context=4096,
        max_batch_size=16,
        mock=True,
    )
    engine, tokenizer, _, _ = build_serving_components(cfg)
    assert isinstance(engine.runner, LocalMockRunner)

    # Inject a tiny 15ms decode delay (simulating real TPU step time) so concurrent HTTP requests
    # arriving within the window reliably coalesce into the same active decode batch!
    orig_decode = engine.runner.decode_batch
    observed_batch_sizes: list[int] = []

    def _instrumented_decode(batch, kv_pool):
        observed_batch_sizes.append(len(batch.session_ids))
        time.sleep(0.015)
        return orig_decode(batch, kv_pool)

    engine.runner.decode_batch = _instrumented_decode  # type: ignore[method-assign]

    app = create_fastapi_app(
        engine,
        tokenizer,
        model_id=cfg.model_id,
        kv_mode=cfg.kv_mode,
        max_context=cfg.max_context,
        mode="mock",
        coalesce_window_ms=30.0,
    )

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                st, _, _ = _http_request(f"{base_url}/health", timeout=1.0)
                if st == 200:
                    break
            except Exception:
                time.sleep(0.05)

        # 1. Create 5 open sessions that finish their turn and become PAUSED (idle)
        for i in range(5):
            sid = f"idle_sess_{i}"
            engine.runner.queue_response_text(sid, f"Idle session {i} ready.")
            st, _, _ = _http_request(
                f"{base_url}/v1/chat/completions",
                method="POST",
                payload={
                    "model": "inkling-2-small",
                    "messages": [{"role": "user", "content": f"Init idle {i}"}],
                    "max_tokens": 16,
                },
                headers={"X-Session-Id": sid},
            )
            assert st == 200

        met_before = json.loads(_http_request(f"{base_url}/metrics")[2].decode("utf-8"))
        assert met_before["sessions"]["paused"] == 5
        assert met_before["sessions"]["active"] == 0
        observed_batch_sizes.clear()

        # 2. Fire 4 CONCURRENT HTTP requests (mix of OpenAI/Anthropic, JSON/SSE)
        active_sids = ["conc_oai_json", "conc_oai_sse", "conc_anth_json", "conc_anth_sse"]
        for sid in active_sids:
            engine.runner.queue_response_text(sid, "Concurrent continuous batching tokens " * 3)

        def _send(idx: int) -> int:
            sid = active_sids[idx]
            if idx == 0:
                st, _, _ = _http_request(
                    f"{base_url}/v1/chat/completions",
                    method="POST",
                    payload={"messages": [{"role": "user", "content": "Go 0"}], "max_tokens": 48},
                    headers={"X-Session-Id": sid},
                )
                return st
            if idx == 1:
                st, _, _ = _http_request(
                    f"{base_url}/v1/chat/completions",
                    method="POST",
                    payload={"messages": [{"role": "user", "content": "Go 1"}], "max_tokens": 48, "stream": True},
                    headers={"X-Session-Id": sid},
                )
                return st
            if idx == 2:
                st, _, _ = _http_request(
                    f"{base_url}/v1/messages",
                    method="POST",
                    payload={"messages": [{"role": "user", "content": "Go 2"}], "max_tokens": 48},
                    headers={"X-Session-Id": sid},
                )
                return st
            st, _, _ = _http_request(
                f"{base_url}/v1/messages",
                method="POST",
                payload={"messages": [{"role": "user", "content": "Go 3"}], "max_tokens": 48, "stream": True},
                headers={"X-Session-Id": sid},
            )
            return st

        with ThreadPoolExecutor(max_workers=4) as pool:
            statuses = list(pool.map(_send, range(4)))
        assert statuses == [200, 200, 200, 200]

        met_after = json.loads(_http_request(f"{base_url}/metrics")[2].decode("utf-8"))
        max_b = max(observed_batch_sizes)
        # Proves concurrent requests COALESCED into one decode batch (not serialized 1-by-1),
        # AND idle sessions NEVER entered decode (batch size <= 4, NOT 5 + 4 = 9)!
        assert max_b >= 2, f"Expected coalesced batch >= 2, observed {observed_batch_sizes}"
        assert max_b <= 4, f"Idle paused sessions leaked into decode batch! observed {observed_batch_sizes}"
        assert met_after["scheduler"]["max_active_decode_batch_size"] >= 2
        assert met_after["scheduler"]["coalesced_decode_steps"] >= 1
        assert met_after["sessions"]["paused"] == 9
    finally:
        server.should_exit = True
        srv_thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 4. End-to-End Source-Free Binary Build + Live ELF HTTP Subprocess Smoke Test
# ---------------------------------------------------------------------------
def test_end_to_end_source_free_binary_build_and_live_http(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    tok_file = build_synthetic_bpe_tokenizer(tmp_path / "tokenizer.json", vocab_size=512)

    # 1. Build source-free Linux x86_64 bundle via `scripts/build_binary.py --quick`
    build_res = subprocess.run(
        [
            sys.executable,
            str(BUILD_BINARY_SCRIPT),
            "--quick",
            "--out-dir",
            str(dist_dir),
            "--jobs",
            "2",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    print("\n" + build_res.stdout)

    bundle_dir = dist_dir / "torad-tpu-serve"
    launcher_bin = bundle_dir / "torad-tpu-serve"
    exported_dir = bundle_dir / "exported_v5p"
    tar_path = dist_dir / "torad-tpu-serve-linux-x86_64.tar.gz"
    sums_path = dist_dir / "SHA256SUMS"

    assert bundle_dir.is_dir()
    assert launcher_bin.is_file()
    assert exported_dir.is_dir()
    assert tar_path.is_file()
    assert sums_path.is_file()

    # 2. Assert literally ZERO `.py`, `.c`, `.pyc` files anywhere in the built bundle!
    py_files = list(bundle_dir.rglob("*.py"))
    c_files = list(bundle_dir.rglob("*.c"))
    pyc_files = list(bundle_dir.rglob("*.pyc"))
    assert py_files == [], f"Bundle leaked .py files: {py_files}"
    assert c_files == [], f"Bundle leaked .c files: {c_files}"
    assert pyc_files == [], f"Bundle leaked .pyc files: {pyc_files}"

    # Also verify zero `.py` files in the release tarball + matching SHA256SUMS!
    with tarfile.open(tar_path, "r:gz") as tf:
        tar_names = tf.getnames()
        assert not any(n.endswith((".py", ".c", ".pyc")) for n in tar_names)
        assert "torad-tpu-serve/torad-tpu-serve" in tar_names
    actual_tar_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    assert actual_tar_sha in sums_path.read_text(encoding="utf-8")

    # 3. Verify ELF 64-bit x86_64 headers on launcher + EVERY compiled `.so`
    _assert_elf64_x86_64(launcher_bin)
    so_files = sorted(bundle_dir.rglob("*.so"))
    assert len(so_files) >= 12
    for so_f in so_files:
        _assert_elf64_x86_64(so_f)

    # 4. Verify every `.jexp` TPU v5p blob deserializes via `jax.export.deserialize` with platforms=('tpu',)
    jexp_files = sorted(exported_dir.glob("*.jexp"))
    assert len(jexp_files) >= 2
    for jf in jexp_files:
        blob = jf.read_bytes()
        assert len(blob) > 100
        exp = jexport.deserialize(blob)
        assert tuple(exp.platforms) == ("tpu",), f"{jf.name} platforms={exp.platforms}"

    # 5. Spawn actual compiled `./torad-tpu-serve` ELF binary from `cwd=/tmp` with `PYTHONPATH=""`!
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    isolated_env = {
        "PATH": "/usr/bin:/bin",
        "HOME": os.environ.get("HOME", "/tmp"),
        "PYTHONPATH": "",
    }
    proc = subprocess.Popen(
        [
            str(launcher_bin),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--mock",
            "--tokenizer",
            str(tok_file),
            "--log-level",
            "warning",
        ],
        cwd="/tmp",
        env=isolated_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        # Wait for live HTTP readiness on /health
        deadline = time.monotonic() + 20.0
        health_data: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                pytest.fail(
                    f"torad-tpu-serve exited prematurely (rc={proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}"
                )
            try:
                status, _, raw = _http_request(f"{base_url}/health", timeout=2.0)
                if status == 200:
                    health_data = json.loads(raw.decode("utf-8"))
                    break
            except Exception:
                time.sleep(0.15)

        assert health_data is not None, "Timed out waiting for compiled torad-tpu-serve /health"
        assert health_data["status"] == "ok"
        assert health_data["mode"] == "mock"
        assert health_data["model"] == "inkling-2-small"
        assert health_data["max_context"] == 294912
        assert health_data["tokenizer_backend"] == "hf_tokenizers"
        assert health_data["exported_kernels"] >= 2

        # GET /v1/models
        st_m, _, raw_m = _http_request(f"{base_url}/v1/models")
        assert st_m == 200
        models_json = json.loads(raw_m.decode("utf-8"))
        assert models_json["object"] == "list"
        assert models_json["data"][0]["id"] == "inkling-2-small"

        # POST /v1/chat/completions (JSON)
        st_oai, _, raw_oai = _http_request(
            f"{base_url}/v1/chat/completions",
            method="POST",
            payload={
                "model": "inkling-2-small",
                "messages": [{"role": "user", "content": "Smoke test compiled ELF binary"}],
                "max_tokens": 64,
            },
            headers={"X-Session-Id": "elf_oai_json"},
        )
        assert st_oai == 200
        oai_json = json.loads(raw_oai.decode("utf-8"))
        assert oai_json["object"] == "chat.completion"
        assert len(oai_json["choices"][0]["message"]["content"]) > 0
        assert oai_json["usage"]["completion_tokens"] > 0

        # POST /v1/chat/completions (SSE streaming)
        st_sse, hdr_sse, raw_sse = _http_request(
            f"{base_url}/v1/chat/completions",
            method="POST",
            payload={
                "model": "inkling-2-small",
                "messages": [{"role": "user", "content": "Stream from ELF binary"}],
                "max_tokens": 64,
                "stream": True,
            },
            headers={"X-Session-Id": "elf_oai_sse"},
        )
        assert st_sse == 200
        assert "text/event-stream" in hdr_sse.get("content-type", "")
        sse_text = raw_sse.decode("utf-8")
        assert "data: [DONE]\n\n" in sse_text
        assert "chat.completion.chunk" in sse_text

        # POST /v1/messages (Anthropic JSON)
        st_anth, _, raw_anth = _http_request(
            f"{base_url}/v1/messages",
            method="POST",
            payload={
                "model": "inkling-2-small",
                "system": "You are Inkling 2 Small.",
                "messages": [{"role": "user", "content": "Hello via Anthropic API"}],
                "max_tokens": 64,
            },
            headers={"X-Session-Id": "elf_anth_json"},
        )
        assert st_anth == 200
        anth_json = json.loads(raw_anth.decode("utf-8"))
        assert anth_json["type"] == "message"
        assert anth_json["role"] == "assistant"
        assert len(anth_json["content"]) >= 1
        assert len(anth_json["content"][0]["text"]) > 0

        # POST /v1/messages (Anthropic SSE streaming)
        st_anth_sse, hdr_anth_sse, raw_anth_sse = _http_request(
            f"{base_url}/v1/messages",
            method="POST",
            payload={
                "model": "inkling-2-small",
                "messages": [{"role": "user", "content": "Stream Anthropic from ELF"}],
                "max_tokens": 64,
                "stream": True,
            },
            headers={"X-Session-Id": "elf_anth_sse"},
        )
        assert st_anth_sse == 200
        assert "text/event-stream" in hdr_anth_sse.get("content-type", "")
        anth_sse_text = raw_anth_sse.decode("utf-8")
        assert "event: message_start\n" in anth_sse_text
        assert "event: message_stop\n" in anth_sse_text

        # GET /metrics
        st_met, _, raw_met = _http_request(f"{base_url}/metrics")
        assert st_met == 200
        met_json = json.loads(raw_met.decode("utf-8"))
        assert met_json["scheduler"]["total_decode_tokens"] > 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
