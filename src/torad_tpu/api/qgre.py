# cython: annotation_typing=False
"""Native `qgre.backend.v1` entrypoint-to-backend contract adapter for `torad-tpu`.

WHAT THIS IS:
    Thin FastAPI mount exposing `POST /v1/qgre/execute` (NDJSON `BackendFrame` stream)
    and `POST /v1/qgre/cancel/{request_id}` (idempotent cancel + tombstone registry),
    implementing the exact wire protocol specified in
    `qgre/deploy/serving/backend-contract-v1.md`.

LAWS & INVARIANTS:
    - Unidirectional flow: `BackendCommand` down (`Submit` / `Cancel`),
      `BackendFrame` up (`Accepted -> Output* -> exactly-one Terminal`).
    - Prompt rendering and tokenization run off the asyncio event loop via
      `asyncio.to_thread` (torad-tpu fast-path invariant).
    - Streaming responses set `Cache-Control: no-cache` and `X-Accel-Buffering: no`.
    - Cancel-before-registration is idempotent via a bounded TTL tombstone registry.
    - Cancellation only inhabits `Terminal(cancelled)` — never `Completed`.

WHO CALLS:
    `build_v3_app` in `src/torad_tpu/api/app.py`.

TESTS:
    `tests/test_qgre_backend_contract_v1.py`.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import struct
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Optional, Sequence, Tuple

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

BACKEND_CONTRACT_VERSION = "qgre.backend.v1"
BACKEND_KIND = "tpu"
DEFAULT_TOMBSTONE_TTL_S = 300.0
MAX_TOMBSTONES = 8192
MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024
_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_VALID_CANCEL_REASONS = frozenset(
    {"client_disconnected", "gateway_shutdown", "admission_aborted"}
)
_VALID_ROLES = frozenset({"system", "developer", "user", "assistant", "tool"})
_VALID_ERROR_KINDS = frozenset(
    {"overloaded", "invalid_request", "model_not_loaded", "device_lost", "internal"}
)
_VALID_FINISH_REASONS = frozenset(
    {"stop", "length", "tool_use", "content_filter", "stop_sequence"}
)


class ContractValidationError(ValueError):
    """Raised when a downstream `qgre.backend.v1` request violates the contract."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def decode_fp8_pair(value: Any, *, field_name: str) -> float:
    """Decode a `qgre.backend.v1` FP8 scalar pair `{code, scale}` or decimal fallback.

    Bit-exact match for `qgre_numeric_vocabulary::scalar::e4m3_silicon_seam::stored_pair_to_bits32`:
    - `code` is OCP E4M3 (`sign = code>>7`, `exp = (code>>3)&0xF`, `mant = code&7`).
      `code & 0x7F == 0x7F` is NaN and rejected.
    - `scale` is E8M0 (`2^(scale - 127)`). `scale == 0xFF` is NaN and rejected.
    - Product must fit in finite IEEE binary32.
    - JSON numbers or decimal strings are accepted as quantizing ingress per spec.
    """
    if isinstance(value, dict):
        code = value.get("code")
        scale = value.get("scale")
        if not _is_strict_int(code) or not 0 <= code <= 255:
            raise ContractValidationError(f"{field_name}.code must be u8 (0..=255)")
        if not _is_strict_int(scale) or not 0 <= scale <= 255:
            raise ContractValidationError(f"{field_name}.scale must be u8 (0..=255)")
        if (code & 0x7F) == 0x7F:
            raise ContractValidationError(f"{field_name}.code is OCP e4m3 NaN (0x7F)")
        if scale == 0xFF:
            raise ContractValidationError(f"{field_name}.scale is E8M0 NaN (0xFF)")
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 0:
            base = math.ldexp(mant / 8.0, -6)
        else:
            base = math.ldexp(1.0 + (mant / 8.0), exp - 7)
        val = math.copysign(math.ldexp(base, scale - 127), sign)
        try:
            packed = struct.pack("<f", val)
            (f32_val,) = struct.unpack("<f", packed)
        except OverflowError as exc:
            raise ContractValidationError(f"{field_name} overflows finite f32") from exc
        if not math.isfinite(f32_val):
            raise ContractValidationError(f"{field_name} is non-finite")
        return f32_val

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if not math.isfinite(fval):
            raise ContractValidationError(f"{field_name} must be finite")
        return fval

    if isinstance(value, str):
        try:
            fval = float(value.strip())
        except ValueError as exc:
            raise ContractValidationError(f"{field_name} is not a valid decimal") from exc
        if not math.isfinite(fval):
            raise ContractValidationError(f"{field_name} must be finite")
        return fval

    raise ContractValidationError(
        f"{field_name} must be a {{code, scale}} pair or finite decimal"
    )


def _validate_request_id(request_id: Any) -> str:
    if not isinstance(request_id, str) or not _HEX16_RE.match(request_id):
        raise ContractValidationError(
            "request_id must be a 16-character lowercase hexadecimal string"
        )
    return request_id


@dataclass(frozen=True)
class ValidatedSubmitRequest:
    request_id: str
    model: str
    tenant: str
    prompt_kind: str  # "chat" | "text"
    messages: list[dict[str, Any]]
    raw_text: Optional[str]
    temperature: float
    top_p: float
    top_k: Optional[int]
    seed: Optional[int]
    max_tokens: int
    stop_strings: list[str]
    session: Optional[str]
    tools: Optional[list[dict[str, Any]]]
    tool_choice: Any
    reasoning_effort: Optional[str]
    cache_prompt: bool


def _convert_chat_messages(raw_messages: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_messages, list):
        raise ContractValidationError("spec.prompt.messages must be an array")
    converted: list[dict[str, Any]] = []
    for idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            raise ContractValidationError(f"spec.prompt.messages[{idx}] must be an object")
        role = msg.get("role")
        if role not in _VALID_ROLES:
            raise ContractValidationError(
                f"spec.prompt.messages[{idx}].role must be one of {sorted(_VALID_ROLES)}"
            )
        content = msg.get("content")
        if not isinstance(content, str):
            raise ContractValidationError(
                f"spec.prompt.messages[{idx}].content must be a string"
            )
        out_msg: dict[str, Any] = {
            "role": "system" if role == "developer" else role,
            "content": content,
        }
        raw_tcs = msg.get("tool_calls")
        if raw_tcs is not None:
            if not isinstance(raw_tcs, list):
                raise ContractValidationError(
                    f"spec.prompt.messages[{idx}].tool_calls must be an array or null"
                )
            oai_tcs: list[dict[str, Any]] = []
            for tc_idx, tc in enumerate(raw_tcs):
                if not isinstance(tc, dict):
                    raise ContractValidationError(
                        f"spec.prompt.messages[{idx}].tool_calls[{tc_idx}] must be an object"
                    )
                tc_id = tc.get("id")
                tc_name = tc.get("name")
                tc_args = tc.get("arguments")
                if (
                    not isinstance(tc_id, str)
                    or not isinstance(tc_name, str)
                    or not isinstance(tc_args, str)
                ):
                    raise ContractValidationError(
                        f"spec.prompt.messages[{idx}].tool_calls[{tc_idx}] requires string id, name, arguments"
                    )
                oai_tcs.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": tc_name, "arguments": tc_args},
                    }
                )
            if oai_tcs:
                out_msg["tool_calls"] = oai_tcs
        tc_id_ref = msg.get("tool_call_id")
        if tc_id_ref is not None:
            if not isinstance(tc_id_ref, str):
                raise ContractValidationError(
                    f"spec.prompt.messages[{idx}].tool_call_id must be a string or null"
                )
            out_msg["tool_call_id"] = tc_id_ref
        converted.append(out_msg)
    return converted


def _convert_tools(raw_tools: Any) -> Optional[list[dict[str, Any]]]:
    if raw_tools is None:
        return None
    if not isinstance(raw_tools, list):
        raise ContractValidationError("spec.tools must be an array")
    if not raw_tools:
        return None
    out: list[dict[str, Any]] = []
    for idx, tool in enumerate(raw_tools):
        if not isinstance(tool, dict):
            raise ContractValidationError(f"spec.tools[{idx}] must be an object")
        name = tool.get("name")
        desc = tool.get("description", "")
        schema = tool.get("input_schema")
        if not isinstance(name, str) or not name:
            raise ContractValidationError(f"spec.tools[{idx}].name must be a non-empty string")
        if not isinstance(desc, str):
            raise ContractValidationError(f"spec.tools[{idx}].description must be a string")
        if not isinstance(schema, dict):
            raise ContractValidationError(f"spec.tools[{idx}].input_schema must be an object")
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": schema,
                },
            }
        )
    return out


def _convert_tool_choice(raw_choice: Any) -> Any:
    if raw_choice is None:
        return None
    if raw_choice in ("auto", "none"):
        return raw_choice
    if raw_choice == "any":
        return "required"
    if isinstance(raw_choice, dict) and isinstance(raw_choice.get("tool"), str) and raw_choice["tool"]:
        return {"type": "function", "function": {"name": raw_choice["tool"]}}
    raise ContractValidationError(
        "spec.tool_choice must be 'auto', 'any', 'none', or {'tool': '<name>'}"
    )


def _convert_thinking(raw_thinking: Any) -> Optional[str]:
    if raw_thinking is None:
        return None
    if not isinstance(raw_thinking, dict):
        raise ContractValidationError("spec.thinking must be an object or null")
    mode = raw_thinking.get("mode")
    if mode == "disabled":
        return "none"
    if mode in ("enabled", "adaptive"):
        return "high" if mode == "enabled" else "medium"
    raise ContractValidationError("spec.thinking.mode must be 'enabled', 'adaptive', or 'disabled'")


def validate_submit_command(
    body: Any,
    *,
    default_temperature: float = 0.0,
    default_top_p: float = 1.0,
) -> ValidatedSubmitRequest:
    """Validate and normalize a `BackendCommand::Submit` JSON payload."""
    if not isinstance(body, dict):
        raise ContractValidationError("request body must be a JSON object")
    if body.get("contract_version") != BACKEND_CONTRACT_VERSION:
        raise ContractValidationError(
            f"unsupported contract_version: expected {BACKEND_CONTRACT_VERSION!r}"
        )
    if body.get("command") != "submit":
        raise ContractValidationError("command must be 'submit'")
    request_id = _validate_request_id(body.get("request_id"))
    if body.get("backend") != BACKEND_KIND:
        raise ContractValidationError(
            f"backend mismatch: expected {BACKEND_KIND!r}, got {body.get('backend')!r}"
        )

    spec = body.get("spec")
    if not isinstance(spec, dict):
        raise ContractValidationError("spec must be a JSON object")

    model = spec.get("model")
    if not isinstance(model, str) or not model:
        raise ContractValidationError("spec.model must be a non-empty string")
    tenant = spec.get("tenant")
    if not isinstance(tenant, str) or not tenant:
        raise ContractValidationError("spec.tenant must be a non-empty string")

    prompt = spec.get("prompt")
    if not isinstance(prompt, dict):
        raise ContractValidationError("spec.prompt must be an object")
    prompt_kind = prompt.get("kind")
    messages: list[dict[str, Any]] = []
    raw_text: Optional[str] = None
    if prompt_kind == "chat":
        messages = _convert_chat_messages(prompt.get("messages"))
    elif prompt_kind == "text":
        text = prompt.get("text")
        if not isinstance(text, str):
            raise ContractValidationError("spec.prompt.text must be a string")
        raw_text = text
    else:
        raise ContractValidationError("spec.prompt.kind must be 'chat' or 'text'")

    sampling = spec.get("sampling")
    if sampling is None:
        sampling = {}
    if not isinstance(sampling, dict):
        raise ContractValidationError("spec.sampling must be an object")
    temperature = (
        decode_fp8_pair(sampling["temperature"], field_name="spec.sampling.temperature")
        if sampling.get("temperature") is not None
        else default_temperature
    )
    if temperature < 0.0:
        raise ContractValidationError("spec.sampling.temperature must be non-negative")
    top_p = (
        decode_fp8_pair(sampling["top_p"], field_name="spec.sampling.top_p")
        if sampling.get("top_p") is not None
        else default_top_p
    )
    if not (0.0 < top_p <= 1.0):
        raise ContractValidationError("spec.sampling.top_p must be in (0, 1]")
    raw_top_k = sampling.get("top_k")
    top_k: Optional[int] = None
    if raw_top_k is not None:
        if not _is_strict_int(raw_top_k) or not 0 <= raw_top_k <= 255:
            raise ContractValidationError("spec.sampling.top_k must be u8 (0..=255)")
        top_k = raw_top_k
    for pen_field in ("presence_penalty", "frequency_penalty"):
        if sampling.get(pen_field) is not None:
            decode_fp8_pair(sampling[pen_field], field_name=f"spec.sampling.{pen_field}")
    raw_seed = sampling.get("seed")
    seed: Optional[int] = None
    if raw_seed is not None:
        if not _is_strict_int(raw_seed) or raw_seed < 0:
            raise ContractValidationError("spec.sampling.seed must be a non-negative integer")
        seed = raw_seed

    raw_max = spec.get("max_tokens")
    if not _is_strict_int(raw_max) or raw_max < 1:
        raise ContractValidationError("spec.max_tokens must be a positive integer")

    raw_stop = spec.get("stop", [])
    if not isinstance(raw_stop, list) or any(not isinstance(s, str) for s in raw_stop):
        raise ContractValidationError("spec.stop must be an array of strings")

    session = spec.get("session")
    if session is not None and not isinstance(session, str):
        raise ContractValidationError("spec.session must be a string or null")

    tools = _convert_tools(spec.get("tools"))
    tool_choice = _convert_tool_choice(spec.get("tool_choice"))
    reasoning_effort = _convert_thinking(spec.get("thinking"))

    raw_spec_decode = spec.get("spec_decode")
    if raw_spec_decode is not None:
        if not isinstance(raw_spec_decode, dict):
            raise ContractValidationError("spec.spec_decode must be an object or null")
        sd_state = raw_spec_decode.get("state")
        if sd_state not in ("unset", "disabled", "enabled"):
            raise ContractValidationError(
                "spec.spec_decode.state must be 'unset', 'disabled', or 'enabled'"
            )

    cache_prompt = spec.get("cache_prompt", False)
    if not isinstance(cache_prompt, bool):
        raise ContractValidationError("spec.cache_prompt must be a boolean")

    return ValidatedSubmitRequest(
        request_id=request_id,
        model=model,
        tenant=tenant,
        prompt_kind=prompt_kind,
        messages=messages,
        raw_text=raw_text,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
        max_tokens=raw_max,
        stop_strings=list(raw_stop),
        session=session,
        tools=tools,
        tool_choice=tool_choice,
        reasoning_effort=reasoning_effort,
        cache_prompt=cache_prompt,
    )


def validate_cancel_command(path_request_id: str, body: Any) -> str:
    """Validate path + optional body for `POST /v1/qgre/cancel/{request_id}`."""
    request_id = _validate_request_id(path_request_id)
    if body is None:
        return request_id
    if not isinstance(body, dict):
        raise ContractValidationError("cancel body must be a JSON object")
    if body.get("contract_version") != BACKEND_CONTRACT_VERSION:
        raise ContractValidationError(
            f"unsupported contract_version: expected {BACKEND_CONTRACT_VERSION!r}"
        )
    if body.get("command") != "cancel":
        raise ContractValidationError("command must be 'cancel'")
    body_id = body.get("request_id")
    if body_id is not None and _validate_request_id(body_id) != request_id:
        raise ContractValidationError("cancel body request_id does not match path request_id")
    reason = body.get("reason")
    if reason is not None and reason not in _VALID_CANCEL_REASONS:
        raise ContractValidationError(
            f"cancel reason must be one of {sorted(_VALID_CANCEL_REASONS)}"
        )
    return request_id


class ContractRequestRegistry:
    """Tracks live `qgre.backend.v1` request cancel leases and cancel-before-execute tombstones."""

    def __init__(
        self,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
        tombstone_ttl_s: float = DEFAULT_TOMBSTONE_TTL_S,
        max_tombstones: int = MAX_TOMBSTONES,
    ) -> None:
        self._lock = threading.Lock()
        self._clock = clock_fn
        self._tombstone_ttl_s = max(1.0, float(tombstone_ttl_s))
        self._max_tombstones = max(1, int(max_tombstones))
        self._active: dict[str, threading.Event] = {}
        self._tombstones: OrderedDict[str, float] = OrderedDict()

    def _prune_tombstones_locked(self, now: float) -> None:
        cutoff = now - self._tombstone_ttl_s
        while self._tombstones:
            oldest_key, ts = next(iter(self._tombstones.items()))
            if ts > cutoff:
                break
            self._tombstones.pop(oldest_key, None)
        while len(self._tombstones) > self._max_tombstones:
            self._tombstones.popitem(last=False)

    def register(self, request_id: str) -> Tuple[str, Optional[threading.Event]]:
        """Register a new single-use request_id.

        Returns:
            ("ok", cancel_event) when newly registered.
            ("duplicate", None) when request_id is already active.
            ("tombstoned", None) when an idempotent cancel arrived before execute.
        """
        now = self._clock()
        with self._lock:
            self._prune_tombstones_locked(now)
            if request_id in self._active:
                return "duplicate", None
            if request_id in self._tombstones:
                return "tombstoned", None
            ev = threading.Event()
            self._active[request_id] = ev
            return "ok", ev

    def cancel(self, request_id: str) -> bool:
        """Idempotently cancel `request_id` and record a short-lived tombstone.

        Returns True if an active request was signaled immediately, False otherwise.
        """
        now = self._clock()
        with self._lock:
            self._prune_tombstones_locked(now)
            self._tombstones[request_id] = now
            self._tombstones.move_to_end(request_id)
            self._prune_tombstones_locked(now)
            ev = self._active.get(request_id)
            if ev is not None:
                ev.set()
                return True
            return False

    def release(self, request_id: str, cancel_event: threading.Event) -> None:
        """Release the active registration only if owned by `cancel_event`."""
        with self._lock:
            if self._active.get(request_id) is cancel_event:
                self._active.pop(request_id, None)

    def active_count(self) -> int:
        with self._lock:
            return len(self._active)


def _encode_ndjson_line(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def failed_frame_dict(kind: str, message: str) -> dict[str, Any]:
    eff_kind = kind if kind in _VALID_ERROR_KINDS else "internal"
    return {
        "contract_version": BACKEND_CONTRACT_VERSION,
        "frame": "terminal",
        "outcome": "failed",
        "error": {"kind": eff_kind, "message": str(message or eff_kind)},
    }


@dataclass
class BackendFrameEmitter:
    """Server-side unidirectional `qgre.backend.v1` frame state machine.

    Enforces `AwaitingAccept -> Streaming -> Terminated` so the server can never
    emit output before `Accepted`, emit `"cancelled"` inside `Completed`, emit
    inconsistent usage counts, or emit a second terminal frame.
    """

    request_id: str
    backend: str = BACKEND_KIND
    state: str = field(default="awaiting_accept", init=False)

    @property
    def terminated(self) -> bool:
        return self.state == "terminated"

    def accept(self) -> Optional[bytes]:
        if self.state != "awaiting_accept":
            return None
        self.state = "streaming"
        return _encode_ndjson_line(
            {
                "contract_version": BACKEND_CONTRACT_VERSION,
                "frame": "accepted",
                "request_id": self.request_id,
                "backend": self.backend,
            }
        )

    def output_text(self, text: str) -> Optional[bytes]:
        if self.state != "streaming" or not text:
            return None
        return _encode_ndjson_line(
            {
                "contract_version": BACKEND_CONTRACT_VERSION,
                "frame": "output",
                "delta": {"kind": "text", "text": text},
            }
        )

    def output_thinking(self, text: str) -> Optional[bytes]:
        if self.state != "streaming" or not text:
            return None
        return _encode_ndjson_line(
            {
                "contract_version": BACKEND_CONTRACT_VERSION,
                "frame": "output",
                "delta": {"kind": "thinking", "text": text},
            }
        )

    def output_tool_call_start(self, index: int, call_id: str, name: str) -> Optional[bytes]:
        if self.state != "streaming":
            return None
        if not 0 <= index <= 255:
            return None
        return _encode_ndjson_line(
            {
                "contract_version": BACKEND_CONTRACT_VERSION,
                "frame": "output",
                "delta": {
                    "kind": "tool_call_start",
                    "index": int(index),
                    "id": str(call_id),
                    "name": str(name),
                },
            }
        )

    def output_tool_input_delta(self, index: int, partial_json: str) -> Optional[bytes]:
        if self.state != "streaming" or not partial_json:
            return None
        if not 0 <= index <= 255:
            return None
        return _encode_ndjson_line(
            {
                "contract_version": BACKEND_CONTRACT_VERSION,
                "frame": "output",
                "delta": {
                    "kind": "tool_input_delta",
                    "index": int(index),
                    "partial_json": str(partial_json),
                },
            }
        )

    def complete(
        self,
        *,
        finish_reason: str,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        stop_sequence: Optional[str] = None,
        spec_decode: Optional[Tuple[int, int]] = None,
    ) -> Optional[bytes]:
        if self.state != "streaming":
            return None
        if finish_reason == "cancelled":
            return self.cancel()
        if finish_reason == "tool_calls":
            finish_reason = "tool_use"
        if stop_sequence and finish_reason in ("stop", "stop_sequence"):
            finish_reason = "stop_sequence"
        elif finish_reason == "stop_sequence" and not stop_sequence:
            finish_reason = "stop"
        if finish_reason not in _VALID_FINISH_REASONS:
            finish_reason = "stop"

        p_toks = int(prompt_tokens)
        comp_toks = int(completion_tokens)
        c_toks = int(cached_tokens)
        if p_toks < 0 or comp_toks < 0 or c_toks < 0 or c_toks > p_toks:
            return self.fail(
                "internal",
                f"inconsistent token usage: prompt={p_toks}, cached={c_toks}, completion={comp_toks}",
            )
        usage: dict[str, Any] = {
            "prompt_tokens": p_toks,
            "cached_tokens": c_toks,
            "completion_tokens": comp_toks,
        }
        if spec_decode is not None:
            drafted, accepted = int(spec_decode[0]), int(spec_decode[1])
            if drafted < 0 or accepted < 0 or accepted > drafted:
                return self.fail(
                    "internal",
                    f"inconsistent spec_decode usage: drafted={drafted}, accepted={accepted}",
                )
            usage["spec_decode"] = {"drafted": drafted, "accepted": accepted}

        frame: dict[str, Any] = {
            "contract_version": BACKEND_CONTRACT_VERSION,
            "frame": "terminal",
            "outcome": "completed",
            "finish_reason": finish_reason,
            "usage": usage,
        }
        if finish_reason == "stop_sequence":
            frame["stop_sequence"] = str(stop_sequence)

        self.state = "terminated"
        return _encode_ndjson_line(frame)

    def fail(self, kind: str, message: str) -> Optional[bytes]:
        if self.state == "terminated":
            return None
        self.state = "terminated"
        return _encode_ndjson_line(failed_frame_dict(kind, message))

    def cancel(self) -> Optional[bytes]:
        if self.state == "terminated":
            return None
        self.state = "terminated"
        return _encode_ndjson_line(
            {
                "contract_version": BACKEND_CONTRACT_VERSION,
                "frame": "terminal",
                "outcome": "cancelled",
            }
        )


def _extract_spec_decode(item: dict[str, Any]) -> Optional[Tuple[int, int]]:
    """Extract `(drafted, accepted)` if the scheduler reported per-request spec telemetry."""
    for source in (item, item.get("request_accounting")):
        if not isinstance(source, dict):
            continue
        sd = source.get("spec_decode")
        if isinstance(sd, dict) and _is_strict_int(sd.get("drafted")) and _is_strict_int(sd.get("accepted")):
            drafted = int(sd["drafted"])
            accepted = int(sd["accepted"])
            if 0 <= accepted <= drafted:
                return drafted, accepted
        drafted = source.get("spec_drafted_tokens", source.get("drafted_tokens"))
        accepted = source.get("spec_accepted_tokens", source.get("accepted_tokens"))
        if _is_strict_int(drafted) and _is_strict_int(accepted):
            if 0 <= int(accepted) <= int(drafted):
                return int(drafted), int(accepted)
    return None


def _classify_scheduler_error(item: dict[str, Any]) -> Tuple[str, str]:
    msg = str(item.get("error") or "scheduler error")
    status = item.get("http_status")
    code = str(item.get("error_code") or "").lower()
    if status in (429, 503) or "overload" in code or "queue_full" in code or "preempt" in code:
        return "overloaded", msg
    if status in (400, 422) or "invalid" in code or "context_length" in code:
        return "invalid_request", msg
    if status == 404 or "model_not_found" in code:
        return "model_not_loaded", msg
    if "device" in code or "watchdog" in code or "canary" in code or "stopped" in code:
        return "device_lost", msg
    return "internal", msg


def _error_json_response(status_code: int, kind: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=failed_frame_dict(kind, message))


def mount_qgre_backend_contract_v1(
    app: FastAPI,
    *,
    scheduler: Any,
    tokenizer: Any,
    model_id: str,
    max_context: int,
    api_key: Optional[str],
    check_api_key: Callable[[Request, Optional[str]], Optional[JSONResponse]],
    render_chat_fn: Callable[[list[dict[str, Any]], Any, Any], Tuple[list[dict[str, Any]], list[int], Any, Any]],
    aget_stream_item: Callable[[Any, asyncio.AbstractEventLoop], Any],
    scheduler_is_alive: Callable[[], bool],
    is_preempting: Callable[[], bool],
    is_canary_healthy: Callable[[], bool],
    submit_keywords: frozenset[str],
    submit_accepts_kwargs: bool,
    supports_request_seed: bool = False,
    heartbeat_s: float = 15.0,
    default_temperature: float = 0.0,
    default_top_p: float = 1.0,
    registry: Optional[ContractRequestRegistry] = None,
) -> ContractRequestRegistry:
    """Mount `/v1/qgre/execute` and `/v1/qgre/cancel/{request_id}` onto `app`."""
    req_registry = registry if registry is not None else ContractRequestRegistry()
    stream_headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "X-Torad-Seed-Supported": str(supports_request_seed).lower(),
    }

    @app.post("/v1/qgre/cancel/{request_id}")
    async def qgre_cancel(request_id: str, request: Request) -> Response:
        auth_err = check_api_key(request, api_key)
        if auth_err is not None:
            return _error_json_response(401, "invalid_request", "Invalid or missing API key.")
        raw_bytes = await request.body()
        if len(raw_bytes) > 65536:
            return _error_json_response(400, "invalid_request", "Cancel request body too large.")
        body: Any = None
        if raw_bytes.strip():
            try:
                body = json.loads(raw_bytes)
            except ValueError as exc:
                return _error_json_response(400, "invalid_request", f"Invalid JSON: {exc}")
        try:
            validated_id = validate_cancel_command(request_id, body)
        except ContractValidationError as exc:
            return _error_json_response(400, "invalid_request", str(exc))
        signaled = req_registry.cancel(validated_id)
        return JSONResponse(
            status_code=200,
            content={
                "contract_version": BACKEND_CONTRACT_VERSION,
                "status": "cancelled",
                "request_id": validated_id,
                "active_signaled": signaled,
            },
        )

    @app.post("/v1/qgre/execute")
    async def qgre_execute(request: Request) -> Response:
        auth_err = check_api_key(request, api_key)
        if auth_err is not None:
            return _error_json_response(401, "invalid_request", "Invalid or missing API key.")
        if is_preempting():
            return _error_json_response(
                503,
                "overloaded",
                "TPU node received Spot preemption notice and is draining.",
            )
        if not is_canary_healthy():
            return _error_json_response(
                503,
                "device_lost",
                "TPU node failed its numerical integrity check.",
            )
        if not scheduler_is_alive():
            return _error_json_response(503, "device_lost", "TPU scheduler is not running.")

        raw_bytes = await request.body()
        if len(raw_bytes) > MAX_REQUEST_BODY_BYTES:
            return _error_json_response(400, "invalid_request", "Request body exceeds 32 MiB limit.")
        try:
            raw_json = await asyncio.to_thread(json.loads, raw_bytes)
            cmd = validate_submit_command(
                raw_json,
                default_temperature=default_temperature,
                default_top_p=default_top_p,
            )
        except (ValueError, ContractValidationError) as exc:
            return _error_json_response(400, "invalid_request", str(exc))

        reg_state, cancel_event = req_registry.register(cmd.request_id)
        if reg_state == "duplicate":
            return _error_json_response(
                400,
                "invalid_request",
                f"duplicate active request_id: {cmd.request_id}",
            )
        if reg_state == "tombstoned":
            emitter = BackendFrameEmitter(cmd.request_id, BACKEND_KIND)
            cancelled_line = emitter.cancel() or b""
            return Response(
                content=cancelled_line,
                status_code=200,
                media_type="application/x-ndjson",
                headers=stream_headers,
            )
        assert cancel_event is not None

        def _encode_prompt_off_loop() -> Tuple[list[int], Sequence[Any], Optional[Tuple[bytes, ...]]]:
            if cmd.prompt_kind == "chat":
                _, p_tokens, plan, page_hashes = render_chat_fn(
                    cmd.messages, cmd.tools, cmd.reasoning_effort
                )
                vision_spans = getattr(plan, "vision_spans", ()) if plan is not None else ()
                return list(p_tokens), vision_spans, page_hashes
            assert cmd.raw_text is not None
            enc = tokenizer.encode(cmd.raw_text, add_special_tokens=False)
            raw_ids = enc.ids if hasattr(enc, "ids") else enc
            ids_list = raw_ids if type(raw_ids) is list else list(raw_ids)
            return (ids_list if ids_list else [0]), (), None

        try:
            prompt_tokens, vision_spans, page_hashes = await asyncio.to_thread(_encode_prompt_off_loop)
        except Exception as exc:
            req_registry.release(cmd.request_id, cancel_event)
            return _error_json_response(400, "invalid_request", str(exc) or type(exc).__name__)

        if cancel_event.is_set():
            req_registry.release(cmd.request_id, cancel_event)
            emitter = BackendFrameEmitter(cmd.request_id, BACKEND_KIND)
            return Response(
                content=emitter.cancel() or b"",
                status_code=200,
                media_type="application/x-ndjson",
                headers=stream_headers,
            )

        if len(prompt_tokens) >= max_context:
            req_registry.release(cmd.request_id, cancel_event)
            return _error_json_response(
                400,
                "invalid_request",
                f"prompt length {len(prompt_tokens)} exceeds max_context {max_context}",
            )

        eff_max_tokens = min(cmd.max_tokens, max(1, max_context - len(prompt_tokens)))
        loop = asyncio.get_running_loop()

        submit_opts: dict[str, Any] = {
            "max_tokens": eff_max_tokens,
            "temperature": cmd.temperature,
            "top_p": cmd.top_p,
            "stop_strings": cmd.stop_strings,
            "loop": loop,
            "cancelled": cancel_event,
            "tenant_id": cmd.tenant,
        }
        if cmd.top_k is not None and (submit_accepts_kwargs or "top_k" in submit_keywords):
            submit_opts["top_k"] = cmd.top_k
        if cmd.seed is not None and supports_request_seed:
            submit_opts["seed"] = cmd.seed
        if vision_spans and (submit_accepts_kwargs or "vision_spans" in submit_keywords):
            submit_opts["vision_spans"] = tuple(vision_spans)
        if page_hashes is not None and (
            submit_accepts_kwargs or "precomputed_page_hashes" in submit_keywords
        ):
            submit_opts["precomputed_page_hashes"] = page_hashes

        try:
            _sched_req_id, out_q = scheduler.submit(prompt_tokens, **submit_opts)
        except BufferError as exc:
            req_registry.release(cmd.request_id, cancel_event)
            return _error_json_response(503, "overloaded", str(exc) or "Admission queue is full.")
        except Exception as exc:
            req_registry.release(cmd.request_id, cancel_event)
            return _error_json_response(500, "internal", str(exc) or type(exc).__name__)

        emitter = BackendFrameEmitter(cmd.request_id, BACKEND_KIND)

        async def _ndjson_stream() -> AsyncIterator[bytes]:
            pending_get: Optional[asyncio.Task[Any]] = None
            open_tool_indices: set[int] = set()
            next_fallback_idx = 0
            last_emit_t = loop.time()
            try:
                if cancel_event.is_set():
                    term = emitter.cancel()
                    if term is not None:
                        yield term
                    return

                acc = emitter.accept()
                if acc is not None:
                    yield acc
                    last_emit_t = loop.time()

                while not emitter.terminated:
                    if cancel_event.is_set():
                        term = emitter.cancel()
                        if term is not None:
                            yield term
                        return

                    if pending_get is None:
                        pending_get = asyncio.ensure_future(aget_stream_item(out_q, loop))
                    done_set, _ = await asyncio.wait({pending_get}, timeout=min(0.25, heartbeat_s))
                    if not done_set:
                        if cancel_event.is_set():
                            term = emitter.cancel()
                            if term is not None:
                                yield term
                            return
                        if await request.is_disconnected():
                            cancel_event.set()
                            return
                        if not scheduler_is_alive():
                            term = emitter.fail("device_lost", "TPU scheduler stopped")
                            if term is not None:
                                yield term
                            return
                        now_t = loop.time()
                        if now_t - last_emit_t >= heartbeat_s:
                            yield b"\n"
                            last_emit_t = now_t
                        continue

                    item = pending_get.result()
                    pending_get = None
                    last_emit_t = loop.time()

                    if cancel_event.is_set():
                        term = emitter.cancel()
                        if term is not None:
                            yield term
                        return

                    if item is None:
                        term = emitter.fail(
                            "internal", "Generation ended without a terminal result."
                        )
                        if term is not None:
                            yield term
                        return

                    if isinstance(item, dict) and "error" in item:
                        err_kind, err_msg = _classify_scheduler_error(item)
                        term = emitter.fail(err_kind, err_msg)
                        if term is not None:
                            yield term
                        return

                    if not isinstance(item, dict):
                        term = emitter.fail("internal", "Scheduler emitted malformed item.")
                        if term is not None:
                            yield term
                        return

                    if item.get("done"):
                        finish_reason = str(item.get("finish_reason") or "stop")
                        stop_seq = item.get("stop_sequence")
                        if not isinstance(stop_seq, str) or not stop_seq:
                            stop_seq = None
                        raw_p = item.get("prompt_tokens")
                        raw_c = item.get("completion_tokens")
                        if not _is_strict_int(raw_p) or not _is_strict_int(raw_c):
                            term = emitter.fail(
                                "internal", "Scheduler omitted required token usage counters."
                            )
                        else:
                            term = emitter.complete(
                                finish_reason=finish_reason,
                                prompt_tokens=raw_p,
                                completion_tokens=raw_c,
                                cached_tokens=int(item.get("cached_tokens", 0) or 0),
                                stop_sequence=stop_seq,
                                spec_decode=_extract_spec_decode(item),
                            )
                        if term is not None:
                            yield term
                        return

                    reasoning = item.get("reasoning")
                    if isinstance(reasoning, str) and reasoning:
                        frame = emitter.output_thinking(reasoning)
                        if frame is not None:
                            yield frame

                    content = item.get("content")
                    if isinstance(content, str) and content:
                        frame = emitter.output_text(content)
                        if frame is not None:
                            yield frame

                    for tcd in item.get("tool_call_deltas") or ():
                        if not isinstance(tcd, dict):
                            continue
                        raw_idx = tcd.get("index", 0)
                        t_idx = int(raw_idx) if _is_strict_int(raw_idx) else 0
                        fn_d = tcd.get("function") if isinstance(tcd.get("function"), dict) else {}
                        if t_idx not in open_tool_indices:
                            open_tool_indices.add(t_idx)
                            next_fallback_idx = max(next_fallback_idx, t_idx + 1)
                            call_id = tcd.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                            call_name = fn_d.get("name") or ""
                            start_frame = emitter.output_tool_call_start(
                                t_idx, str(call_id), str(call_name)
                            )
                            if start_frame is not None:
                                yield start_frame
                        arg_piece = fn_d.get("arguments")
                        if isinstance(arg_piece, str) and arg_piece:
                            arg_frame = emitter.output_tool_input_delta(t_idx, arg_piece)
                            if arg_frame is not None:
                                yield arg_frame

                    for tc in item.get("tool_calls") or ():
                        if not isinstance(tc, dict):
                            continue
                        raw_idx = tc.get("index")
                        if _is_strict_int(raw_idx) and raw_idx in open_tool_indices:
                            continue
                        t_idx = int(raw_idx) if _is_strict_int(raw_idx) and raw_idx >= 0 else next_fallback_idx
                        next_fallback_idx = max(next_fallback_idx, t_idx + 1)
                        open_tool_indices.add(t_idx)
                        fn_d = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                        call_id = tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                        call_name = fn_d.get("name") or ""
                        start_frame = emitter.output_tool_call_start(
                            t_idx, str(call_id), str(call_name)
                        )
                        if start_frame is not None:
                            yield start_frame
                        arg_piece = fn_d.get("arguments")
                        if isinstance(arg_piece, str) and arg_piece:
                            arg_frame = emitter.output_tool_input_delta(t_idx, arg_piece)
                            if arg_frame is not None:
                                yield arg_frame
            except (asyncio.CancelledError, GeneratorExit):
                cancel_event.set()
                raise
            except Exception as exc:
                cancel_event.set()
                term = emitter.fail("internal", str(exc) or type(exc).__name__)
                if term is not None:
                    yield term
            finally:
                if not emitter.terminated:
                    cancel_event.set()
                if pending_get is not None and not pending_get.done():
                    pending_get.cancel()
                    if not hasattr(out_q, "aget") and hasattr(out_q, "put_nowait"):
                        try:
                            out_q.put_nowait(None)
                        except Exception:
                            pass
                req_registry.release(cmd.request_id, cancel_event)

        return StreamingResponse(
            _ndjson_stream(),
            status_code=200,
            media_type="application/x-ndjson",
            headers=stream_headers,
        )

    return req_registry


__all__ = [
    "BACKEND_CONTRACT_VERSION",
    "BACKEND_KIND",
    "BackendFrameEmitter",
    "ContractRequestRegistry",
    "ContractValidationError",
    "ValidatedSubmitRequest",
    "decode_fp8_pair",
    "failed_frame_dict",
    "mount_qgre_backend_contract_v1",
    "validate_cancel_command",
    "validate_submit_command",
]
