"""Tests for the native `qgre.backend.v1` contract adapter in `torad-tpu`."""

from __future__ import annotations

from torad_tpu.scheduler.interface import SchedulerStatus
import asyncio
import json
import math
import queue
import threading
import time
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from torad_tpu.api.app import build_v3_app
from torad_tpu.api.qgre import (
    BACKEND_CONTRACT_VERSION,
    BackendFrameEmitter,
    ContractRequestRegistry,
    ContractValidationError,
    decode_fp8_pair,
    validate_cancel_command,
    validate_submit_command,
)


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> Any:
        ids = [((ord(ch) % 251) + 1) for ch in text] if text else [0]
        return SimpleNamespace(ids=ids)


class _FakeScheduler:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.submissions: list[dict[str, Any]] = []
        self._alive = True

    def status(self):
        return SchedulerStatus(alive=self._alive)

    def is_alive(self) -> bool:
        return self._alive

    def submit(
        self,
        prompt_tokens: list[int],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop_strings: Optional[list[str]] = None,
        loop: Any = None,
        cancelled: Optional[threading.Event] = None,
        tenant_id: str = "default",
        **kwargs: Any,
    ) -> tuple[str, Any]:
        out_q: queue.Queue[Any] = queue.Queue()
        req_id = f"sched-{len(self.submissions) + 1}"
        record = {
            "sched_req_id": req_id,
            "prompt_tokens": list(prompt_tokens),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stop_strings": list(stop_strings or []),
            "cancelled": cancelled,
            "tenant_id": tenant_id,
            "kwargs": dict(kwargs),
            "out_q": out_q,
        }
        self.submissions.append(record)
        self._handler(record)
        return req_id, out_q


def _parse_ndjson(raw: bytes) -> list[dict[str, Any]]:
    text = raw.decode("utf-8")
    assert text.endswith("\n"), f"NDJSON stream must end with LF, got {text!r}"
    frames = []
    for line in text.splitlines():
        if not line.strip():
            continue
        frames.append(json.loads(line))
    return frames


def _submit_payload(
    request_id: str = "0102030405060708",
    *,
    prompt: Optional[dict[str, Any]] = None,
    sampling: Optional[dict[str, Any]] = None,
    max_tokens: int = 64,
    stop: Optional[list[str]] = None,
    tools: Optional[list[dict[str, Any]]] = None,
    tool_choice: Any = None,
    thinking: Any = None,
    cache_prompt: bool = True,
    backend: str = "tpu",
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "model": "inkling2-small",
        "tenant": "acme",
        "prompt": prompt
        or {
            "kind": "chat",
            "messages": [{"role": "user", "content": "hello world"}],
        },
        "sampling": sampling
        if sampling is not None
        else {
            "temperature": {"code": 0x38, "scale": 127},  # 1.0
            "top_p": {"code": 0x38, "scale": 127},  # 1.0
            "top_k": 40,
            "seed": 42,
            "logprobs": False,
        },
        "max_tokens": max_tokens,
        "stop": stop if stop is not None else [],
        "session": "sess-1",
        "stream": True,
        "spec_decode": {"state": "unset"},
        "tools": tools if tools is not None else [],
        "cache_prompt": cache_prompt,
    }
    if tool_choice is not None:
        spec["tool_choice"] = tool_choice
    if thinking is not None:
        spec["thinking"] = thinking
    return {
        "contract_version": BACKEND_CONTRACT_VERSION,
        "command": "submit",
        "request_id": request_id,
        "backend": backend,
        "spec": spec,
    }


def test_fp8_pair_decode_matches_qgre_numeric_vocabulary() -> None:
    assert decode_fp8_pair({"code": 0x38, "scale": 127}, field_name="t") == 1.0
    assert decode_fp8_pair({"code": 0x30, "scale": 127}, field_name="t") == 0.5
    assert decode_fp8_pair({"code": 0x38, "scale": 87}, field_name="t") == pytest.approx(2.0**-40)
    signed_zero = decode_fp8_pair({"code": 0x80, "scale": 0}, field_name="t")
    assert signed_zero == 0.0 and math.copysign(1.0, signed_zero) == -1.0
    assert decode_fp8_pair("0.75", field_name="t") == pytest.approx(0.75)
    assert decode_fp8_pair(0.25, field_name="t") == pytest.approx(0.25)

    for bad in (
        {"code": 0x7F, "scale": 127},
        {"code": 0xFF, "scale": 127},
        {"code": 0x38, "scale": 0xFF},
        {"code": 0x7E, "scale": 254},  # overflows binary32
        {"code": -1, "scale": 127},
        {"code": True, "scale": 127},
        "NaN",
        float("inf"),
    ):
        with pytest.raises(ContractValidationError):
            decode_fp8_pair(bad, field_name="t")


def test_validation_rejects_bad_envelopes_and_wrong_typed_tool_calls() -> None:
    with pytest.raises(ContractValidationError):
        validate_submit_command(_submit_payload(backend="cuda"))
    with pytest.raises(ContractValidationError):
        validate_submit_command(_submit_payload(request_id="NOTHEX"))
    bad_tc = _submit_payload(
        prompt={
            "kind": "chat",
            "messages": [
                {"role": "assistant", "content": "", "tool_calls": "oops"},
            ],
        }
    )
    with pytest.raises(ContractValidationError):
        validate_submit_command(bad_tc)
    with pytest.raises(ContractValidationError):
        validate_cancel_command("0102030405060708", {"contract_version": "qgre.backend.v1", "command": "cancel", "request_id": "ffffffffffffffff"})


def test_frame_emitter_fsm_invariants() -> None:
    em = BackendFrameEmitter("0102030405060708")
    # Output before accept is rejected.
    assert em.output_text("early") is None
    assert em.complete(finish_reason="stop", prompt_tokens=1, completion_tokens=1) is None

    acc = json.loads(em.accept().decode("utf-8"))
    assert acc == {
        "contract_version": BACKEND_CONTRACT_VERSION,
        "frame": "accepted",
        "request_id": "0102030405060708",
        "backend": "tpu",
    }
    # Second accept ignored.
    assert em.accept() is None

    # Cancelled finish_reason inside complete() normalizes to canonical Cancelled terminal.
    term = json.loads(
        em.complete(finish_reason="cancelled", prompt_tokens=10, completion_tokens=2).decode("utf-8")
    )
    assert term["frame"] == "terminal"
    assert term["outcome"] == "cancelled"
    assert em.terminated
    # Post-terminal output or second terminal rejected.
    assert em.output_text("late") is None
    assert em.fail("internal", "late") is None

    # Inconsistent usage fails closed.
    em2 = BackendFrameEmitter("1111111111111111")
    em2.accept()
    bad_usage = json.loads(
        em2.complete(finish_reason="stop", prompt_tokens=10, cached_tokens=20, completion_tokens=1).decode("utf-8")
    )
    assert bad_usage["outcome"] == "failed"


def test_execute_streams_thinking_text_tools_stop_sequence_and_spec_decode() -> None:
    def handler(rec: dict[str, Any]) -> None:
        q = rec["out_q"]
        q.put({"reasoning": "let me think"})
        q.put({"content": "hello "})
        q.put(
            {
                "tool_call_deltas": [
                    {"index": 0, "id": "call_1", "function": {"name": "lookup", "arguments": "{\"q\":"}}
                ]
            }
        )
        q.put(
            {
                "tool_call_deltas": [
                    {"index": 0, "function": {"arguments": "1}"}}
                ]
            }
        )
        q.put(
            {
                "done": True,
                "finish_reason": "stop",
                "stop_sequence": "END",
                "prompt_tokens": 128,
                "cached_tokens": 64,
                "completion_tokens": 12,
                "spec_decode": {"drafted": 16, "accepted": 12},
            }
        )

    sched = _FakeScheduler(handler)
    app = build_v3_app(sched, _DummyTokenizer(), model_id="inkling2-small", max_context=4096)
    client = TestClient(app)

    resp = client.post(
        "/v1/qgre/execute",
        json=_submit_payload(
            request_id="0102030405060708",
            stop=["END"],
            tools=[{"name": "lookup", "description": "Look up", "input_schema": {"type": "object"}}],
            tool_choice="auto",
            thinking={"mode": "enabled", "budget_tokens": 512},
        ),
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/x-ndjson")
    assert resp.headers["cache-control"] == "no-cache"
    assert resp.headers["x-accel-buffering"] == "no"

    frames = _parse_ndjson(resp.content)
    assert frames[0] == {
        "contract_version": BACKEND_CONTRACT_VERSION,
        "frame": "accepted",
        "request_id": "0102030405060708",
        "backend": "tpu",
    }
    assert frames[1]["delta"] == {"kind": "thinking", "text": "let me think"}
    assert frames[2]["delta"] == {"kind": "text", "text": "hello "}
    assert frames[3]["delta"] == {
        "kind": "tool_call_start",
        "index": 0,
        "id": "call_1",
        "name": "lookup",
    }
    assert frames[4]["delta"] == {"kind": "tool_input_delta", "index": 0, "partial_json": '{"q":'}
    assert frames[5]["delta"] == {"kind": "tool_input_delta", "index": 0, "partial_json": "1}"}
    assert frames[6] == {
        "contract_version": BACKEND_CONTRACT_VERSION,
        "frame": "terminal",
        "outcome": "completed",
        "finish_reason": "stop_sequence",
        "stop_sequence": "END",
        "usage": {
            "prompt_tokens": 128,
            "cached_tokens": 64,
            "completion_tokens": 12,
            "spec_decode": {"drafted": 16, "accepted": 12},
        },
    }
    assert len(sched.submissions) == 1
    assert sched.submissions[0]["stop_strings"] == ["END"]
    assert sched.submissions[0]["temperature"] == 1.0
    assert sched.submissions[0]["top_p"] == 1.0
    assert app.state.qgre_contract_registry.active_count() == 0


def test_idempotent_cancel_before_registration_tombstone() -> None:
    sched = _FakeScheduler(lambda _rec: None)
    app = build_v3_app(sched, _DummyTokenizer(), model_id="inkling2-small", max_context=4096)
    client = TestClient(app)

    req_id = "deadbeef00000001"
    cancel_resp = client.post(
        f"/v1/qgre/cancel/{req_id}",
        json={
            "contract_version": BACKEND_CONTRACT_VERSION,
            "command": "cancel",
            "request_id": req_id,
            "reason": "client_disconnected",
        },
    )
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["active_signaled"] is False

    exec_resp = client.post("/v1/qgre/execute", json=_submit_payload(request_id=req_id))
    assert exec_resp.status_code == 200
    frames = _parse_ndjson(exec_resp.content)
    assert frames == [
        {
            "contract_version": BACKEND_CONTRACT_VERSION,
            "frame": "terminal",
            "outcome": "cancelled",
        }
    ]
    assert len(sched.submissions) == 0


def test_duplicate_active_request_id_rejected_and_midstream_cancel_works() -> None:
    import httpx

    started = threading.Event()
    release_bg = threading.Event()
    observed_cancel: list[bool] = []

    def handler(rec: dict[str, Any]) -> None:
        def _worker() -> None:
            rec["out_q"].put({"content": "part1"})
            started.set()
            release_bg.wait(timeout=5.0)
            observed_cancel.append(bool(rec["cancelled"].is_set()))
            if not rec["cancelled"].is_set():
                rec["out_q"].put(
                    {
                        "done": True,
                        "finish_reason": "stop",
                        "prompt_tokens": 8,
                        "cached_tokens": 0,
                        "completion_tokens": 1,
                    }
                )

        threading.Thread(target=_worker, daemon=True).start()

    sched = _FakeScheduler(handler)
    app = build_v3_app(sched, _DummyTokenizer(), model_id="inkling2-small", max_context=4096)
    req_id = "abcdef0123456789"

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            first_task = asyncio.create_task(
                client.post("/v1/qgre/execute", json=_submit_payload(request_id=req_id))
            )
            for _ in range(200):
                if started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert started.is_set()

            # Duplicate live request_id is rejected with 400 invalid_request without disturbing active stream.
            dup_resp = await client.post("/v1/qgre/execute", json=_submit_payload(request_id=req_id))
            assert dup_resp.status_code == 400
            dup_body = dup_resp.json()
            assert dup_body["outcome"] == "failed"
            assert dup_body["error"]["kind"] == "invalid_request"

            # Explicit cancel signals the live request's threading.Event and terminates cleanly as Cancelled.
            cancel_resp = await client.post(
                f"/v1/qgre/cancel/{req_id}",
                json={
                    "contract_version": BACKEND_CONTRACT_VERSION,
                    "command": "cancel",
                    "request_id": req_id,
                    "reason": "client_disconnected",
                },
            )
            assert cancel_resp.status_code == 200
            assert cancel_resp.json()["active_signaled"] is True
            release_bg.set()

            first_resp = await first_task
            assert first_resp.status_code == 200
            frames = _parse_ndjson(first_resp.content)
            assert frames[0]["frame"] == "accepted"
            assert frames[-1] == {
                "contract_version": BACKEND_CONTRACT_VERSION,
                "frame": "terminal",
                "outcome": "cancelled",
            }

    asyncio.run(_run())
    assert observed_cancel == [True]
    assert app.state.qgre_contract_registry.active_count() == 0


def test_premature_eof_and_scheduler_error_emit_failed_terminal() -> None:
    def eof_handler(rec: dict[str, Any]) -> None:
        rec["out_q"].put({"content": "partial"})
        rec["out_q"].put(None)

    app_eof = build_v3_app(_FakeScheduler(eof_handler), _DummyTokenizer(), model_id="inkling2-small", max_context=4096)
    resp = TestClient(app_eof).post("/v1/qgre/execute", json=_submit_payload(request_id="0000000000000011"))
    assert resp.status_code == 200
    frames = _parse_ndjson(resp.content)
    assert [f["frame"] for f in frames] == ["accepted", "output", "terminal"]
    assert frames[-1]["outcome"] == "failed"
    assert frames[-1]["error"]["kind"] == "internal"

    def err_handler(rec: dict[str, Any]) -> None:
        rec["out_q"].put({"error": "queue full", "http_status": 503, "error_code": "overloaded"})

    app_err = build_v3_app(_FakeScheduler(err_handler), _DummyTokenizer(), model_id="inkling2-small", max_context=4096)
    resp2 = TestClient(app_err).post("/v1/qgre/execute", json=_submit_payload(request_id="0000000000000012"))
    frames2 = _parse_ndjson(resp2.content)
    assert frames2[-1]["outcome"] == "failed"
    assert frames2[-1]["error"]["kind"] == "overloaded"


def test_api_key_auth_and_text_prompt_mode() -> None:
    def handler(rec: dict[str, Any]) -> None:
        rec["out_q"].put({"content": "world"})
        rec["out_q"].put(
            {
                "done": True,
                "finish_reason": "length",
                "prompt_tokens": len(rec["prompt_tokens"]),
                "cached_tokens": 0,
                "completion_tokens": 1,
            }
        )

    app = build_v3_app(
        _FakeScheduler(handler),
        _DummyTokenizer(),
        model_id="inkling2-small",
        max_context=4096,
        api_key="secret-tpu-key",
    )
    client = TestClient(app)

    unauth = client.post("/v1/qgre/execute", json=_submit_payload(request_id="0000000000000021"))
    assert unauth.status_code == 401
    assert unauth.json()["outcome"] == "failed"

    ok = client.post(
        "/v1/qgre/execute",
        headers={"Authorization": "Bearer secret-tpu-key"},
        json=_submit_payload(
            request_id="0000000000000022",
            prompt={"kind": "text", "text": "hello"},
        ),
    )
    assert ok.status_code == 200
    frames = _parse_ndjson(ok.content)
    assert frames[-1]["outcome"] == "completed"
    assert frames[-1]["finish_reason"] == "length"
    assert frames[-1]["usage"]["prompt_tokens"] == 5
