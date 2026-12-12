"""Failing-first tests for zero-freeze HTTP serving, np.int32 turn continuity, and multimodal APIs."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import gc
import hashlib
import json
import queue
import struct
import threading
import time
from types import SimpleNamespace
from typing import Any
import zlib

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest

from models.inkling2_small.serving.chat_format import END_SAMPLING
from models.inkling2_small.serving.http_app import build_v3_app
from models.inkling2_small.serving.scheduler import _AsyncOutQueue
from models.inkling2_small.serving.session_checkpoint_bundle import (
    CrossUpgradeWarmStateBundleV3,
)
from models.inkling2_small.serving.turn_continuity import (
    TurnTranscriptTokenCache,
    canonical_message_digest,
)


def _make_valid_png_bytes(rgb: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    """Build a spec-compliant 2x2 RGB PNG using only stdlib struct + zlib."""
    width, height = 2, 2
    row = b"\x00" + bytes(rgb) * width
    raw_scanlines = row * height

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_scanlines)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _make_valid_pdf_bytes(page_texts: tuple[str, ...] = ("Invoice Total: $4200",)) -> bytes:
    """Build a spec-compliant PDF 1.4 with exact xref byte offsets."""
    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font
    page_obj_ids = [4 + 2 * i for i in range(len(page_texts))]
    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_texts)} >>\nendobj\n".encode("ascii")
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )
    for i, txt in enumerate(page_texts):
        pid = 4 + 2 * i
        cid = pid + 1
        escaped = txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_body = f"BT /F1 14 Tf 36 720 Td ({escaped}) Tj ET".encode("latin-1")
        objects.append(
            f"{pid} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>\nendobj\n".encode("ascii")
        )
        objects.append(
            f"{cid} 0 obj\n<< /Length {len(stream_body)} >>\nstream\n".encode("ascii")
            + stream_body
            + b"\nendstream\nendobj\n"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


@dataclass(frozen=True)
class _FakeEncodedVisionPart:
    sha256_hex: str
    n_vis: int
    token_ids: tuple[int, ...]
    embeddings: np.ndarray


class _FakeVisionEncoder:
    """Deterministic duck-typed Inkling2vEncoder matching interface_contract.md §2."""

    def __init__(self, n_vis: int = 8) -> None:
        self.n_vis = n_vis
        self.calls: list[str] = []
        self.warmed_buckets: list[tuple[int, ...]] = []
        self._cache: dict[str, _FakeEncodedVisionPart] = {}

    def encode_image_bytes(self, image_bytes: bytes) -> _FakeEncodedVisionPart:
        if not image_bytes or len(image_bytes) < 8:
            raise ValueError("invalid image bytes")
        sha = hashlib.sha256(image_bytes).hexdigest()
        self.calls.append(sha)
        cached = self._cache.get(sha)
        if cached is not None:
            return cached
        raw_num = int(sha[:8], 16) % 1_000_000_000
        base_id = -2_000_000_000 + (raw_num * 16) % 1_500_000_000
        toks = tuple(base_id + i for i in range(self.n_vis))
        emb = np.full((self.n_vis, 4608), fill_value=float((raw_num % 17) + 1), dtype=np.float32)
        part = _FakeEncodedVisionPart(
            sha256_hex=sha,
            n_vis=self.n_vis,
            token_ids=toks,
            embeddings=emb,
        )
        self._cache[sha] = part
        return part

    def warmup_buckets(self, patch_buckets=(256, 1024, 4096)) -> None:
        self.warmed_buckets.append(tuple(patch_buckets))


class _SpecialToyTokenizer:
    SPECIALS = (
        "<|message_system|>",
        "<|message_user|>",
        "<|message_model|>",
        "<|message_tool|>",
        "<|content_text|>",
        "<|content_image|>",
        "<|content_thinking|>",
        "<|content_xml|>",
        "<|content_invoke_tool_json|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|endoftext|>",
    )

    def __init__(self, *, slow_chars_threshold: int = 0, slow_sleep_s: float = 0.0) -> None:
        self._spec_to_id = {s: 200_000 + i for i, s in enumerate(self.SPECIALS)}
        self._slow_threshold = slow_chars_threshold
        self._slow_sleep_s = slow_sleep_s

    @property
    def end_sampling_id(self) -> int:
        return self._spec_to_id[END_SAMPLING]

    def get_vocab(self) -> dict[str, int]:
        return dict(self._spec_to_id)

    def get_vocab_size(self) -> int:
        return 201_088

    def encode(self, text: str, add_special_tokens: bool = False) -> Any:
        del add_special_tokens
        if self._slow_threshold > 0 and len(text) >= self._slow_threshold:
            time.sleep(self._slow_sleep_s)
        out: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = None
            if text[i : i + 2] == "<|":
                for sp, sid in self._spec_to_id.items():
                    if text.startswith(sp, i):
                        matched = (sp, sid)
                        break
            if matched is not None:
                out.append(matched[1])
                i += len(matched[0])
            else:
                out.append((ord(text[i]) % 190_000) + 10)
                i += 1
        return SimpleNamespace(ids=out)


# ---------------------------------------------------------------------------
# 1. TurnTranscriptTokenCache np.int32 untracked storage + O(1) post-turn hash
# ---------------------------------------------------------------------------
def test_turn_cache_stores_untracked_np_int32_and_o1_post_turn_hashing(monkeypatch):
    tok = _SpecialToyTokenizer()
    cache = TurnTranscriptTokenCache()
    msgs = [
        {"role": "system", "content": "You are Inkling."},
        {"role": "user", "content": "Inspect lines 1..100 of http_app.py."},
    ]
    plan = cache.encode_with_continuity(tok, msgs, reasoning_effort="high")
    assert hasattr(plan, "last_message_digest")
    assert isinstance(plan.last_message_digest, bytes) and len(plan.last_message_digest) == 16
    assert list(plan.tokens) == list(plan)

    assert len(cache._entries) == 1
    entry = next(iter(cache._entries.values()))
    assert isinstance(entry.tokens, np.ndarray)
    assert entry.tokens.dtype == np.int32
    assert entry.tokens.flags.writeable is False
    assert gc.is_tracked(entry.tokens) is False

    # Spy on canonical_message_digest: post-turn recording with precomputed_input_digest
    # MUST hash ONLY assistant_message (1 call), never re-hashing historical `msgs`!
    import models.inkling2_small.serving.turn_continuity as tc_mod

    hashed_roles: list[str] = []
    orig_msg_digest = tc_mod.canonical_message_digest

    def spy_msg_digest(msg: dict[str, Any], **kwargs: Any) -> bytes:
        hashed_roles.append(str(msg.get("role")))
        return orig_msg_digest(msg, **kwargs)

    monkeypatch.setattr(tc_mod, "canonical_message_digest", spy_msg_digest)

    gen_raw = "<|message_model|><|content_text|>All clear.<|end_message|>"
    gen_ids = tok.encode(gen_raw).ids
    assistant_msg = {"role": "assistant", "content": "All clear."}

    out_digest = cache.record_completed_turn(
        msgs,
        assistant_msg,
        plan.tokens,
        gen_ids,
        tok.end_sampling_id,
        reasoning_effort="high",
        precomputed_input_digest=plan.last_message_digest,
    )
    assert hashed_roles == ["assistant"]
    completed_entry = cache._entries[out_digest]
    assert isinstance(completed_entry.tokens, np.ndarray)
    assert completed_entry.tokens.dtype == np.int32
    assert gc.is_tracked(completed_entry.tokens) is False

    monkeypatch.undo()

    # Turn 2 immediately hits Turn 1's completed-turn continuity entry!
    turn2_msgs = msgs + [assistant_msg, {"role": "user", "content": "Now run tests."}]
    hits_before = cache.hits
    plan2 = cache.encode_with_continuity(tok, turn2_msgs, reasoning_effort="high")
    assert cache.hits == hits_before + 1
    expected_prefix = list(plan.tokens) + list(gen_ids) + [tok.end_sampling_id]
    assert list(plan2[: len(expected_prefix)]) == expected_prefix

    # Warm-state checkpoint bundle exports and imports np.ndarray entries cleanly!
    raw_bundle = CrossUpgradeWarmStateBundleV3.export_bytes(turn_token_cache=cache)
    restored = TurnTranscriptTokenCache()
    summary = CrossUpgradeWarmStateBundleV3.import_bytes(raw_bundle, turn_token_cache=restored)
    assert summary.turn_entries_restored >= 2
    for rest_entry in restored._entries.values():
        assert isinstance(rest_entry.tokens, np.ndarray)
        assert rest_entry.tokens.dtype == np.int32
        assert gc.is_tracked(rest_entry.tokens) is False


def test_multimodal_canonical_digest_is_fast_and_preserves_tail_vision_spans():
    png_a = _make_valid_png_bytes((10, 20, 30))
    png_b = _make_valid_png_bytes((200, 50, 10))
    b64_a = base64.b64encode(png_a).decode("ascii")
    sha_a = hashlib.sha256(png_a).hexdigest()

    # Identical image via raw bytes vs data-URI base64 produces identical canonical digest
    m_bytes = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Compare"},
            {"type": "image_bytes", "bytes": png_a, "media_type": "image/png", "sha256": sha_a},
        ],
    }
    m_data_uri = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Compare"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_a}"}},
        ],
    }
    m_diff = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Compare"},
            {"type": "image_bytes", "bytes": png_b, "media_type": "image/png"},
        ],
    }
    assert canonical_message_digest(m_bytes) == canonical_message_digest(m_data_uri)
    assert canonical_message_digest(m_bytes) != canonical_message_digest(m_diff)

    # Turn 1 (< 1024 tokens, uncached tail page!) with image -> Turn 2 splice MUST keep Turn 1 vision_spans!
    tok = _SpecialToyTokenizer()
    venc = _FakeVisionEncoder(n_vis=6)
    cache = TurnTranscriptTokenCache()
    t1_msgs = [m_bytes]
    p1 = cache.encode_with_continuity(tok, t1_msgs, reasoning_effort="low", vision_encoder=venc)
    assert len(p1.vision_spans) == 1
    s0, e0, emb0 = p1.vision_spans[0]
    assert e0 - s0 == 6
    assert all(t < 0 for t in p1.tokens[s0:e0])
    assert emb0.shape == (6, 4608)

    gen_ids = tok.encode("<|message_model|><|content_text|>Looks blue.<|end_message|>").ids
    asst = {"role": "assistant", "content": "Looks blue."}
    cache.record_completed_turn(
        t1_msgs,
        asst,
        p1.tokens,
        gen_ids,
        tok.end_sampling_id,
        reasoning_effort="low",
        precomputed_input_digest=p1.last_message_digest,
        vision_spans=p1.vision_spans,
    )

    t2_msgs = t1_msgs + [asst, m_diff]
    p2 = cache.encode_with_continuity(tok, t2_msgs, reasoning_effort="low", vision_encoder=venc)
    assert cache.hits >= 1
    # Must contain BOTH Turn 1's vision span AND Turn 2's newly appended vision span!
    assert len(p2.vision_spans) == 2
    assert p2.vision_spans[0][:2] == (s0, e0)
    s1, e1, emb1 = p2.vision_spans[1]
    assert s1 > len(p1.tokens)
    assert e1 - s1 == 6
    assert all(t < 0 for t in p2.tokens[s1:e1])
    assert emb1.shape == (6, 4608)


# ---------------------------------------------------------------------------
# 2. Lock-free <5ms /health & off-loop /metrics with dspark_by_batch
# ---------------------------------------------------------------------------
@pytest.mark.anyio
async def test_health_is_lock_free_under_5ms_during_heavy_200k_request_and_metrics_off_loop():
    import tokenizers
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {
        "<unk>": 0,
        "alpha": 1,
        "beta": 2,
        "gamma": 3,
        "delta": 4,
        "<|message_system|>": 200000,
        "<|message_user|>": 200001,
        "<|message_model|>": 200002,
        "<|message_tool|>": 200003,
        "<|content_text|>": 200004,
        "<|content_thinking|>": 200005,
        "<|content_xml|>": 200006,
        "<|content_invoke_tool_json|>": 200007,
        "<|end_message|>": 200008,
        "<|content_model_end_sampling|>": 200009,
        "<|endoftext|>": 200010,
    }
    rust_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    rust_tok.pre_tokenizer = Whitespace()
    rust_tok.add_special_tokens([k for k in vocab if k.startswith("<|")])

    encode_windows: list[tuple[float, float]] = []
    phase_entered = threading.Event()

    class _RealWorkInstrumentedTokenizer:
        end_sampling_id = 200009

        def get_vocab_size(self) -> int:
            return 201_088

        def get_vocab(self) -> dict[str, int]:
            return dict(vocab)

        def token_to_id(self, tok_str: str) -> int | None:
            return vocab.get(tok_str)

        def encode_batch(self, sequences: list[str], add_special_tokens: bool = False):
            t_in = time.perf_counter()
            if sequences and max(len(s) for s in sequences) > 100_000:
                phase_entered.set()
                # Real GIL-holding Python JSON/string work + real GIL-releasing Rust batch tokenization
                _ = json.loads(json.dumps({"probe": sequences[0][:60_000], "n": len(sequences[0])}))
                res = rust_tok.encode_batch(sequences, add_special_tokens=add_special_tokens)
                t_out = time.perf_counter()
                encode_windows.append((t_in, t_out))
                return res
            return rust_tok.encode_batch(sequences, add_special_tokens=add_special_tokens)

        def encode(self, text: str, add_special_tokens: bool = False):
            return self.encode_batch([text], add_special_tokens=add_special_tokens)[0]

    tok = _RealWorkInstrumentedTokenizer()

    class _PoisonDevice:
        def memory_stats(self):
            time.sleep(2.0)
            raise AssertionError("GET /health must never call devices[0].memory_stats()!")

    def _stats_must_be_off_event_loop():
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        return {"enabled": True, "hits": 9}

    def _dspark_bucket_stats():
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        return {
            "1": {"draft_k": 7, "steps": 10, "accepted_tokens": 35, "emitted_tokens": 45, "mean_accepted": 3.5, "mean_emitted": 4.5, "mean_step_ms": 12.1},
            "8": {"draft_k": 3, "steps": 5, "accepted_tokens": 11, "emitted_tokens": 16, "mean_accepted": 2.2, "mean_emitted": 3.2, "mean_step_ms": 18.4},
        }

    engine = SimpleNamespace(
        num_chips=4,
        devices=[_PoisonDevice()],
        max_slots=16,
        global_kv_pages=1280,
        dspark_weights=object(),
        supports_stochastic_dspark=True,
        cached_chip0_hbm_gib=lambda: 61.25,
        prefix_cache_stats=_stats_must_be_off_event_loop,
        dspark_bucket_stats=_dspark_bucket_stats,
        dspark_steps=15,
        dspark_accepted_total=46,
    )

    def _submit(prompt_tokens, **kwargs):
        q = _AsyncOutQueue(loop=kwargs.get("loop"))
        q.put({"reasoning": "", "content": "done", "tool_calls": []})
        q.put(
            {
                "done": True,
                "finish_reason": "stop",
                "prompt_tokens": len(prompt_tokens),
                "cached_tokens": 0,
                "completion_tokens": 2,
                "generated_tokens_before_eos": [1, 2],
                "stopped_token_id": tok.end_sampling_id,
            }
        )
        q.put(None)
        return "req-heavy", q

    scheduler = SimpleNamespace(
        engine=engine,
        use_dspark=True,
        _active=[],
        _prefilling=[],
        _pending=[],
        _thread=SimpleNamespace(is_alive=lambda: True),
        submit=_submit,
    )
    app = build_v3_app(
        scheduler,
        tok,
        model_id="Inkling-2-Small",
        max_context=409_600,
        enable_preemption_watcher=False,
    )

    # Pre-encode a >1.2 MB JSON request body (~210K tokens) outside the event loop so httpx client
    # doesn't block our test loop before the server even receives bytes.
    huge_text = "alpha beta gamma delta " * 52_500
    raw_heavy_json = json.dumps(
        {
            "model": "Inkling-2-Small",
            "max_tokens": 16,
            "stream": True,
            "messages": [{"role": "user", "content": huge_text}],
        }
    ).encode("utf-8")
    assert len(raw_heavy_json) > 1_200_000

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Warm route once
        assert (await client.get("/health")).status_code == 200

        t_origin = time.perf_counter()
        interval_s = 0.003
        n_probes = 200
        deadlines = [t_origin + (k + 1) * interval_s for k in range(n_probes)]

        heavy_task = asyncio.create_task(
            client.post(
                "/v1/messages",
                content=raw_heavy_json,
                headers={"content-type": "application/json"},
            )
        )

        deadline_to_done_ms: list[float] = []
        handler_latencies_ms: list[float] = []
        probe_midpoints: list[float] = []

        for dl in deadlines:
            rem = dl - time.perf_counter()
            if rem > 0:
                await asyncio.sleep(rem)
            t_req = time.perf_counter()
            hr = await client.get("/health")
            t_done = time.perf_counter()
            assert hr.status_code == 200
            assert hr.json()["chip0_hbm_gib"] == 61.25
            handler_latencies_ms.append((t_done - t_req) * 1000.0)
            deadline_to_done_ms.append(max(0.0, (t_done - dl) * 1000.0))
            probe_midpoints.append(0.5 * (t_req + t_done))
            if heavy_task.done() and phase_entered.is_set() and len(probe_midpoints) >= 8:
                break

        heavy_resp = await heavy_task
        assert heavy_resp.status_code == 200
        assert phase_entered.is_set() and encode_windows, "Heavy request did not enter real tokenization"

        # Verify probes genuinely overlapped the active heavy tokenization window [enc_start, enc_end]
        enc_start = min(w[0] for w in encode_windows)
        enc_end = max(w[1] for w in encode_windows)
        overlapping = [
            (d_ms, h_ms)
            for p_ts, d_ms, h_ms in zip(probe_midpoints, deadline_to_done_ms, handler_latencies_ms)
            if enc_start <= p_ts <= enc_end
        ]
        assert len(overlapping) >= 2, (
            f"Expected >=2 probes during active tokenization [{enc_start}, {enc_end}], got {probe_midpoints}"
        )
        # Bound WORST-CASE deadline-to-completion (scheduling drift + handler) AND handler duration
        # across EVERY probe in the run (including JSON parse, TurnEncodingPlan, page_hashes, SSE, post-turn)!
        assert max(handler_latencies_ms) < 15.0, f"Handler latency spike: {handler_latencies_ms}"
        assert max(deadline_to_done_ms) < 35.0, (
            f"Event-loop scheduling freeze detected during 1.2MB request: deadline_to_done_ms={deadline_to_done_ms}"
        )

        mr = await client.get("/metrics")
        assert mr.status_code == 200
        m_json = mr.json()
        assert "dspark_by_batch" in m_json
        assert m_json["dspark_by_batch"]["1"]["draft_k"] == 7
        assert m_json["dspark_by_batch"]["8"]["draft_k"] == 3


# ---------------------------------------------------------------------------
# 3. Multimodal across /v1/messages, /v1/messages/count_tokens,
#    /v1/chat/completions, and /v1/responses + backward-compat scheduler
# ---------------------------------------------------------------------------
def test_multimodal_endpoints_images_pdfs_tool_results_and_page_hashes():
    tok = _SpecialToyTokenizer()
    venc = _FakeVisionEncoder(n_vis=8)
    png_bytes = _make_valid_png_bytes((240, 100, 40))
    png_b64 = base64.b64encode(png_bytes).decode("ascii")
    png_data_uri = f"data:image/png;base64,{png_b64}"

    pdf_bytes = _make_valid_pdf_bytes(("Invoice Total: $4200", "Page Two Summary"))
    pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")
    pdf_data_uri = f"data:application/pdf;base64,{pdf_b64}"

    submissions: list[tuple[list[int], dict[str, Any]]] = []

    def _submit(prompt_tokens: list[int], **kwargs: Any):
        submissions.append((list(prompt_tokens), dict(kwargs)))
        q = queue.Queue()
        q.put({"content": 'Verified <cite doc="1">Exact plain quote</cite> and $4200.'})
        q.put(
            {
                "done": True,
                "finish_reason": "stop",
                "prompt_tokens": len(prompt_tokens),
                "cached_tokens": 0,
                "completion_tokens": 6,
                "generated_tokens_before_eos": [55, 56],
                "stopped_token_id": tok.end_sampling_id,
            }
        )
        q.put(None)
        return f"req-{len(submissions)}", q

    scheduler = SimpleNamespace(
        engine=SimpleNamespace(
            num_chips=4,
            devices=[],
            max_slots=8,
            global_kv_pages=1280,
            dspark_weights=None,
            vision_encoder=venc,
        ),
        use_dspark=False,
        _active={},
        _prefilling={},
        _pending=[],
        _thread=SimpleNamespace(is_alive=lambda: True),
        submit=_submit,
    )
    app = build_v3_app(
        scheduler,
        tok,
        model_id="Inkling-2-Small",
        max_context=65_536,
        enable_preemption_watcher=False,
    )

    with TestClient(app) as client:
        # A) Anthropic /v1/messages + /v1/messages/count_tokens:
        #    Top-level image (base64 + data URI), PDF document, plain document with citations,
        #    AND tool_result containing BOTH image and PDF document (>1024 tokens for page hashes!)
        pad_text = "Context line. " * 90  # pushes prompt > 1024 tokens so precomputed_page_hashes >= 1 page
        anth_body = {
            "model": "Inkling-2-Small",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": pad_text},
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": png_b64},
                        },
                        {
                            "type": "image",
                            "source": {"type": "url", "url": png_data_uri},
                        },
                        {
                            "type": "document",
                            "title": "Invoice PDF",
                            "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64},
                        },
                        {
                            "type": "document",
                            "title": "Plain Spec",
                            "citations": {"enabled": True},
                            "source": {
                                "type": "text",
                                "media_type": "text/plain",
                                "data": "Header. Exact plain quote. Footer.",
                            },
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "toolu_1", "name": "inspect_doc", "input": {"p": 1}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [
                                {"type": "text", "text": "Tool captured screenshot + PDF:"},
                                {
                                    "type": "image",
                                    "source": {"type": "base64", "media_type": "image/png", "data": png_b64},
                                },
                                {
                                    "type": "document",
                                    "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64},
                                },
                            ],
                        }
                    ],
                },
            ],
        }

        ct_resp = client.post("/v1/messages/count_tokens", json=anth_body)
        assert ct_resp.status_code == 200, ct_resp.text
        counted_tokens = ct_resp.json()["input_tokens"]

        msg_resp = client.post("/v1/messages", json=anth_body)
        assert msg_resp.status_code == 200, msg_resp.text
        sub_toks, sub_kw = submissions[-1]
        assert len(sub_toks) == counted_tokens
        v_spans = sub_kw.get("vision_spans")
        assert v_spans is not None and len(v_spans) >= 5  # 2 user imgs + 2 PDF pages + 1 tool img + 2 tool PDF pages
        for s_idx, e_idx, emb in v_spans:
            assert e_idx - s_idx == 8
            assert emb.shape == (8, 4608)
            assert all(t < 0 for t in sub_toks[s_idx:e_idx])
        p_hashes = sub_kw.get("precomputed_page_hashes")
        assert p_hashes is not None and len(p_hashes) == len(sub_toks) // 1024
        # Plain text citations still verified accurately alongside PDF documents!
        cited_blocks = [b for b in msg_resp.json()["content"] if b.get("citations")]
        assert len(cited_blocks) == 1
        assert cited_blocks[0]["citations"][0]["cited_text"] == "Exact plain quote"
        assert cited_blocks[0]["citations"][0]["document_index"] == 1

        # B) OpenAI /v1/chat/completions: user image_url + file (PDF & text) + tool image_url
        chat_resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "Inkling-2-Small",
                "max_tokens": 32,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Review attached image and PDF:"},
                            {"type": "image_url", "image_url": {"url": png_data_uri}},
                            {
                                "type": "file",
                                "file": {"filename": "invoice.pdf", "file_data": pdf_data_uri},
                            },
                            {
                                "type": "file",
                                "file": {
                                    "filename": "note.txt",
                                    "file_data": "data:text/plain;base64,"
                                    + base64.b64encode(b"Plain file note").decode("ascii"),
                                },
                            },
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "snap", "arguments": "{}"},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": [
                            {"type": "text", "text": "Snap result"},
                            {"type": "image_url", "image_url": {"url": png_data_uri}},
                        ],
                    },
                ],
            },
        )
        assert chat_resp.status_code == 200, chat_resp.text
        chat_toks, chat_kw = submissions[-1]
        assert len(chat_kw.get("vision_spans") or ()) >= 3
        assert any(t < 0 for t in chat_toks)

        # C) OpenAI /v1/responses: input_image + input_file (PDF) + multimodal function_call_output
        resp1 = client.post(
            "/v1/responses",
            json={
                "model": "Inkling-2-Small",
                "input": [
                    {"type": "input_text", "text": "Analyze this image and file:"},
                    {"type": "input_image", "image_url": png_data_uri},
                    {"type": "input_file", "filename": "invoice.pdf", "file_data": pdf_data_uri},
                ],
            },
        )
        assert resp1.status_code == 200, resp1.text
        r1_toks, r1_kw = submissions[-1]
        assert len(r1_kw.get("vision_spans") or ()) >= 2
        assert any(t < 0 for t in r1_toks)
        resp1_id = resp1.json()["id"]

        resp2 = client.post(
            "/v1/responses",
            json={
                "model": "Inkling-2-Small",
                "previous_response_id": resp1_id,
                "input": [
                    {
                        "type": "function_call_output",
                        "call_id": "call_r1",
                        "output": [
                            {"type": "input_text", "text": "Rendered screenshot:"},
                            {"type": "input_image", "image_url": png_data_uri},
                        ],
                    }
                ],
            },
        )
        assert resp2.status_code == 200, resp2.text
        _, r2_kw = submissions[-1]
        assert len(r2_kw.get("vision_spans") or ()) >= 3


def test_legacy_scheduler_without_vision_kwargs_stays_compatible():
    tok = _SpecialToyTokenizer()
    venc = _FakeVisionEncoder(n_vis=4)
    png_b64 = base64.b64encode(_make_valid_png_bytes()).decode("ascii")

    class _StrictLegacyScheduler:
        engine = SimpleNamespace(num_chips=4, devices=[], vision_encoder=venc)
        use_dspark = False
        _active: list[Any] = []
        _prefilling: list[Any] = []
        _pending: list[Any] = []
        _thread = SimpleNamespace(is_alive=lambda: True)

        def submit(self, prompt_tokens, *, max_tokens, temperature, top_p, stop_strings=(), loop=None, cancelled=None, tenant_id="default"):
            q = queue.Queue()
            q.put({"content": "legacy-ok"})
            q.put({"done": True, "finish_reason": "stop", "prompt_tokens": len(prompt_tokens), "completion_tokens": 1})
            q.put(None)
            return "legacy-1", q

    app = build_v3_app(
        _StrictLegacyScheduler(),  # type: ignore[arg-type]
        tok,
        model_id="Inkling-2-Small",
        max_context=16_384,
        enable_preemption_watcher=False,
    )
    with TestClient(app) as client:
        res = client.post(
            "/v1/messages",
            json={
                "max_tokens": 16,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                        ],
                    }
                ],
            },
        )
        assert res.status_code == 200, res.text
        assert len(venc.calls) == 1


# ---------------------------------------------------------------------------
# 4. SSE mid-stream error block closure (S4) & startup --mmproj ordering
# ---------------------------------------------------------------------------
def test_anthropic_sse_closes_open_blocks_on_midstream_error_and_skips_corrupt_turn_cache():
    tok = _SpecialToyTokenizer()

    class _ErrMidStreamScheduler:
        engine = SimpleNamespace(num_chips=4, devices=[])
        use_dspark = False
        _active: list[Any] = []
        _prefilling: list[Any] = []
        _pending: list[Any] = []
        _thread = SimpleNamespace(is_alive=lambda: True)

        def submit(self, prompt_tokens, **kwargs):
            q = _AsyncOutQueue(loop=kwargs.get("loop"))
            q.put(
                {
                    "reasoning": "Starting thought...",
                    "content": "",
                    "tool_calls": [],
                    "tool_call_deltas": [
                        {
                            "index": 0,
                            "id": "call_trunc",
                            "type": "function",
                            "function": {"name": "edit_file", "arguments": '{"path": "x.py"'},
                        }
                    ],
                }
            )
            q.put({"error": "KV budget exhausted", "http_status": 503, "error_code": "kv_exhausted"})
            q.put(None)
            return "req-err", q

    app = build_v3_app(
        _ErrMidStreamScheduler(),  # type: ignore[arg-type]
        tok,
        model_id="Inkling-2-Small",
        max_context=16_384,
        enable_preemption_watcher=False,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/v1/messages",
            json={"max_tokens": 64, "stream": True, "messages": [{"role": "user", "content": "Edit x.py"}]},
        )
        assert resp.status_code == 200
        events = [line.split(": ", 1)[1] for line in resp.text.splitlines() if line.startswith("event: ")]
        # Every content_block_start MUST have a matching content_block_stop BEFORE the terminal error event!
        assert events.count("content_block_start") == events.count("content_block_stop") == 2
        assert events[-1] == "error"
        assert '"overloaded_error"' in resp.text
        # Aborted/truncated stream must NOT pollute turn_token_cache with a completed assistant turn
        m = client.get("/metrics").json()
        assert m["turn_token_cache"]["entries"] <= 1


def test_run_v3_gguf_server_loads_mmproj_before_kv_budget_and_passes_batch_draft_depths(monkeypatch, tmp_path):
    import jax
    import tokenizers
    from models.inkling2_small.loader import sharded_checkpoint
    from models.inkling2_small.serving import engine as engine_module
    from models.inkling2_small.serving import http_app as http_app_mod
    from models.inkling2_small.serving import prefill_ici

    from models.inkling2_small.serving import scheduler, startup

    events: list[tuple[str, Any]] = []
    fake_venc = _FakeVisionEncoder(n_vis=8)

    monkeypatch.setenv("TORAD_TPU_COMPILE_CACHE_DIR", "none")
    monkeypatch.setenv("TORAD_TPU_WEIGHTS_DIR", str(tmp_path / "weights"))
    monkeypatch.setattr(prefill_ici, "ensure_v5p_libtpu_flags", lambda: None)
    monkeypatch.setattr(jax, "devices", lambda: [SimpleNamespace(platform="cpu")])
    monkeypatch.setattr(sharded_checkpoint, "is_sharded_checkpoint_source", lambda _: True)
    monkeypatch.setattr(
        sharded_checkpoint,
        "load_sharded_checkpoint",
        lambda *_a, **_kw: (SimpleNamespace(tag="main_weights"), None, tmp_path / "tok.json", {}),
    )
    monkeypatch.setattr(
        tokenizers,
        "Tokenizer",
        SimpleNamespace(from_file=lambda _: _SpecialToyTokenizer()),
    )

    def _fake_load_mmproj(mmproj_source, **_kw):
        events.append(("load_mmproj", mmproj_source))
        return fake_venc

    monkeypatch.setattr(startup, "_load_startup_vision_encoder", _fake_load_mmproj)

    def _fake_recommend_kv_pages(*_a, **_kw):
        events.append(("recommend_kv_pages", None))
        return 640

    monkeypatch.setattr(scheduler, "recommend_global_kv_pages", _fake_recommend_kv_pages)

    def _fake_engine(*_args, **kwargs):
        events.append(("engine_init", (kwargs.get("batch_draft_depths"), kwargs.get("vision_encoder"))))
        return SimpleNamespace(
            num_chips=4,
            devices=[],
            warmup_shapes=lambda **_kw: events.append(("warmup_shapes", _kw.get("tier", "all"))),
        )

    monkeypatch.setattr(engine_module, "LiveTPUv3Engine", _fake_engine)
    monkeypatch.setattr(
        http_app_mod,
        "LiveTPUv3Scheduler",
        lambda engine, _tok, **_kw: SimpleNamespace(
            engine=engine,
            use_dspark=False,
            _active=[],
            _prefilling=[],
            _pending=[],
            _thread=SimpleNamespace(is_alive=lambda: True),
        ),
    )
    monkeypatch.setattr(http_app_mod, "_probe_gcp_preempted_metadata", lambda: None)
    monkeypatch.setitem(
        __import__("sys").modules,
        "uvicorn",
        SimpleNamespace(run=lambda _app, **_kw: events.append(("uvicorn", None))),
    )

    rc = http_app_mod.run_v3_gguf_server(
        model_source="gs://bucket/ckpt",
        tokenizer_source=None,
        dspark_source=None,
        host="127.0.0.1",
        port=8090,
        model_id="test-mm",
        max_context=16384,
        max_batch_size=16,
        global_kv_pages=0,
        kv_mode="int8",
        api_key=None,
        log_level="info",
        draft_depth=7,
        mmproj_source="https://packs.torad.ai/custom-mmproj.gguf",
        disable_mmproj=False,
        batch_draft_depths="1:7,2:7,4:7,8:3,16:3,32:2",
    )
    assert rc == 0
    names = [e[0] for e in events]
    assert names.index("load_mmproj") < names.index("recommend_kv_pages") < names.index("engine_init")
    bdd_got, venc_got = dict(events)["engine_init"]
    assert bdd_got == {1: 7, 2: 7, 4: 7, 8: 3, 16: 3, 32: 2}
    assert venc_got is fake_venc
    assert fake_venc.warmed_buckets == [(256, 1024, 4096)]


def test_cython_translates_all_owned_http_and_multimodal_modules(tmp_path):
    from pathlib import Path

    pytest.importorskip("Cython")
    from Cython.Compiler.Main import CompilationOptions, compile_single

    serving_dir = Path(__file__).resolve().parents[1] / "serving"
    modules = (
        "config.py",
        "startup.py",
        "http_app.py",
        "turn_continuity.py",
        "session_checkpoint_bundle.py",
        "protocol_message_canonicalizer.py",
        "openai_responses_stateful_bridge.py",
        "anthropic_document_citations_bridge.py",
        "anthropic_count_tokens_endpoint.py",
        "chat_format.py",
    )
    for mod_name in modules:
        src = serving_dir / mod_name
        out_c = tmp_path / f"{src.stem}.c"
        opts = CompilationOptions(
            language_level=3,
            output_file=str(out_c),
            compiler_directives={
                "annotation_typing": False,
                "binding": True,
                "embedsignature": False,
            },
        )
        res = compile_single(str(src), opts, full_module_name=f"models.inkling2_small.serving.{src.stem}")
        assert res.num_errors == 0, f"Cython translation failed for {mod_name}"
        assert out_c.is_file() and out_c.stat().st_size > 0


# ---------------------------------------------------------------------------
# 5. Cross-Review Round 3 Regression Suite (R3-1 through R3-7)
# ---------------------------------------------------------------------------
@pytest.mark.anyio
async def test_r3_1_and_r3_7_concurrent_real_pdfium_serialized_and_no_fake_1x1_fallback(monkeypatch):
    import io
    import uuid
    from PIL import Image
    import pypdfium2 as pdfium
    import models.inkling2_small.vision.inkling2v as inkling2v_mod
    from models.inkling2_small.serving.anthropic_document_citations_bridge import extract_pdf_parts_compat

    tok = _SpecialToyTokenizer()
    venc = _FakeVisionEncoder(n_vis=8)

    # Track real concurrency inside pypdfium2.PdfDocument across concurrent HTTP endpoints
    active_in_pdfium = 0
    max_in_pdfium = 0
    probe_lock = threading.Lock()
    real_pdf_doc = pdfium.PdfDocument

    def _instrumented_pdf_doc(*args, **kwargs):
        nonlocal active_in_pdfium, max_in_pdfium
        with probe_lock:
            active_in_pdfium += 1
            if active_in_pdfium > max_in_pdfium:
                max_in_pdfium = active_in_pdfium
        time.sleep(0.008)  # widen overlap window across worker threads
        real_inst = real_pdf_doc(*args, **kwargs)

        class _DocProxy:
            def __len__(self) -> int:
                return len(real_inst)

            def __getitem__(self, idx: int):
                return real_inst[idx]

            def close(self) -> None:
                nonlocal active_in_pdfium
                try:
                    real_inst.close()
                finally:
                    with probe_lock:
                        active_in_pdfium -= 1

        return _DocProxy()

    monkeypatch.setattr(pdfium, "PdfDocument", _instrumented_pdf_doc)

    def _submit(prompt_tokens, **kwargs):
        q = _AsyncOutQueue(loop=kwargs.get("loop"))
        q.put({"reasoning": "", "content": "ok", "tool_calls": []})
        q.put({"done": True, "finish_reason": "stop", "prompt_tokens": len(prompt_tokens), "cached_tokens": 0, "completion_tokens": 1})
        q.put(None)
        return f"req-{uuid.uuid4().hex[:6]}", q

    scheduler = SimpleNamespace(
        engine=SimpleNamespace(num_chips=4, devices=[], vision_encoder=venc),
        use_dspark=False,
        _active=[],
        _prefilling=[],
        _pending=[],
        _thread=SimpleNamespace(is_alive=lambda: True),
        submit=_submit,
    )
    app = build_v3_app(scheduler, tok, model_id="Inkling-2-Small", max_context=32_768, enable_preemption_watcher=False)

    pdfs_b64 = [
        base64.b64encode(_make_valid_pdf_bytes((f"Doc {i} Page 1", f"Doc {i} Page 2"))).decode("ascii")
        for i in range(4)
    ]

    # Verify real PDFium renders full-resolution page PNGs (never 1x1 fake pixels!)
    real_parts = extract_pdf_parts_compat(base64.b64decode(pdfs_b64[0]))
    img_parts = [p for p in real_parts if p["type"] == "image_bytes"]
    assert len(img_parts) == 2
    with Image.open(io.BytesIO(img_parts[0]["bytes"])) as im:
        assert im.width > 100 and im.height > 100

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resps = await asyncio.gather(
            client.post(
                "/v1/messages/count_tokens",
                json={
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": pdfs_b64[0]}}
                            ],
                        }
                    ]
                },
            ),
            client.post(
                "/v1/messages",
                json={
                    "max_tokens": 16,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": pdfs_b64[1]}}
                            ],
                        }
                    ],
                },
            ),
            client.post(
                "/v1/chat/completions",
                json={
                    "max_tokens": 16,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "file", "file": {"filename": "a.pdf", "file_data": f"data:application/pdf;base64,{pdfs_b64[2]}"}}
                            ],
                        }
                    ],
                },
            ),
            client.post(
                "/v1/responses",
                json={
                    "max_output_tokens": 16,
                    "input": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_file", "filename": "b.pdf", "file_data": f"data:application/pdf;base64,{pdfs_b64[3]}"}
                            ],
                        }
                    ],
                },
            ),
        )
        for r in resps:
            assert r.status_code == 200, r.text
        assert max_in_pdfium == 1, f"PDFium entered concurrently across threads: max_in_pdfium={max_in_pdfium}"

        # R3-7: When PDFium dependency is unavailable, must fail explicitly (HTTP 400), NEVER invent a 1x1 PNG!
        def _missing_deps(*_a, **_kw):
            raise ImportError("Simulated missing pypdfium2 wheel")

        monkeypatch.setattr(inkling2v_mod, "extract_pdf_multimodal_parts", _missing_deps)
        err_r = await client.post(
            "/v1/messages",
            json={
                "max_tokens": 16,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": pdfs_b64[0]}}
                        ],
                    }
                ],
            },
        )
        assert err_r.status_code == 400
        assert "unavailable" in err_r.text.lower() or "pdf" in err_r.text.lower()


def test_r3_2_ssrf_blocks_private_dns_and_redirect_hops_across_all_endpoints(monkeypatch):
    import http.client
    import io
    import socket
    import urllib.request
    import urllib.response
    import models.inkling2_small.serving.chat_format as cf_mod

    monkeypatch.delenv("TORAD_ALLOW_LOCAL_IMAGE_URLS", raising=False)
    png_bytes = _make_valid_png_bytes((20, 120, 220))
    dialed_urls: list[str] = []

    def _fake_getaddrinfo(host, port, type=0, *_a, **_kw):
        h = str(host).lower()
        if h == "public-cdn.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]
        if h == "public-redirect.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.36", port))]
        if h == "redirect-to-internal.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.35", port))]
        if h == "internal-rebind.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.24.0.9", port))]
        if h in ("127.0.0.1", "localhost"):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]
        if h == "169.254.169.254":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port))]
        raise socket.gaierror(f"unknown host {host}")

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)

    def _mk_urllib_resp(body_bytes: bytes, url: str, code: int, reason: str, raw_headers: dict[str, str]):
        hdrs = http.client.HTTPMessage()
        for k, v in raw_headers.items():
            hdrs[k] = v
        resp = urllib.response.addinfourl(io.BytesIO(body_bytes), hdrs, url, code)
        resp.msg = reason
        return resp

    class _ControlledRedirectTransport(urllib.request.HTTPHandler):
        def http_open(self, req: urllib.request.Request):
            url = req.full_url
            dialed_urls.append(url)
            if "redirect-to-internal.example" in url:
                # Simulate HTTP 302 redirect from public host to AWS/GCP metadata IP!
                return _mk_urllib_resp(
                    b"",
                    url,
                    302,
                    "Found",
                    {"Location": "http://169.254.169.254/latest/meta-data/"},
                )
            if "public-redirect.example" in url:
                return _mk_urllib_resp(
                    b"",
                    url,
                    302,
                    "Found",
                    {"Location": "http://public-cdn.example/ok.png"},
                )
            return _mk_urllib_resp(png_bytes, url, 200, "OK", {"Content-Type": "image/png"})

    monkeypatch.setattr(
        cf_mod,
        "_build_safe_media_opener",
        lambda: urllib.request.build_opener(_ControlledRedirectTransport(), cf_mod._SafeMediaRedirectHandler()),
    )

    tok = _SpecialToyTokenizer()
    venc = _FakeVisionEncoder(n_vis=8)

    def _submit(prompt_tokens, **kwargs):
        q = queue.Queue()
        q.put({"reasoning": "", "content": "ok", "tool_calls": []})
        q.put({"done": True, "finish_reason": "stop", "prompt_tokens": len(prompt_tokens), "cached_tokens": 0, "completion_tokens": 1})
        q.put(None)
        return "req-ssrf", q

    scheduler = SimpleNamespace(
        engine=SimpleNamespace(num_chips=4, devices=[], vision_encoder=venc),
        use_dspark=False,
        _active=[],
        _prefilling=[],
        _pending=[],
        _thread=SimpleNamespace(is_alive=lambda: True),
        submit=_submit,
    )
    app = build_v3_app(scheduler, tok, model_id="Inkling-2-Small", max_context=16_384, enable_preemption_watcher=False)

    blocked_urls = (
        "http://127.0.0.1:8080/secret.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://internal-rebind.example/chart.png",
        "http://redirect-to-internal.example/start.png",
    )
    with TestClient(app) as client:
        for bad_u in blocked_urls:
            # 1) /v1/messages user image
            r1 = client.post(
                "/v1/messages",
                json={"max_tokens": 16, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": bad_u}}]}]},
            )
            assert r1.status_code == 400, f"Expected 400 for {bad_u} on /v1/messages, got {r1.status_code}"

            # 2) /v1/messages tool_result image
            r2 = client.post(
                "/v1/messages",
                json={
                    "max_tokens": 16,
                    "messages": [
                        {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "f", "input": {}}]},
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": [{"type": "image", "source": {"type": "url", "url": bad_u}}]}]},
                    ],
                },
            )
            assert r2.status_code == 400

            # 3) /v1/messages/count_tokens (user + tool_result)
            r3 = client.post(
                "/v1/messages/count_tokens",
                json={"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": bad_u}}]}]},
            )
            assert r3.status_code == 400
            r3_tr = client.post(
                "/v1/messages/count_tokens",
                json={
                    "messages": [
                        {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "f", "input": {}}]},
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": [{"type": "image", "source": {"type": "url", "url": bad_u}}]}]},
                    ]
                },
            )
            assert r3_tr.status_code == 400

            # 4) /v1/chat/completions (user + tool)
            r4 = client.post(
                "/v1/chat/completions",
                json={"max_tokens": 16, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": bad_u}}]}]},
            )
            assert r4.status_code == 400
            r4_tr = client.post(
                "/v1/chat/completions",
                json={
                    "max_tokens": 16,
                    "messages": [
                        {"role": "assistant", "content": None, "tool_calls": [{"id": "c_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                        {"role": "tool", "tool_call_id": "c_1", "content": [{"type": "image_url", "image_url": {"url": bad_u}}]},
                    ],
                },
            )
            assert r4_tr.status_code == 400

            # 5) /v1/responses (input_image + multimodal function_call_output)
            r5 = client.post(
                "/v1/responses",
                json={"max_output_tokens": 16, "input": [{"role": "user", "content": [{"type": "input_image", "image_url": bad_u}]}]},
            )
            assert r5.status_code == 400
            r5_tr = client.post(
                "/v1/responses",
                json={
                    "max_output_tokens": 16,
                    "input": [
                        {"type": "function_call_output", "call_id": "c_r1", "output": [{"type": "input_image", "image_url": bad_u}]},
                    ],
                },
            )
            assert r5_tr.status_code == 400

        # Ensure metadata/loopback/rebind IP was NEVER dialed even after redirect!
        assert any("redirect-to-internal.example" in u for u in dialed_urls)
        assert not any("169.254.169.254" in u or "127.0.0.1" in u or "internal-rebind" in u for u in dialed_urls)

        # Direct public URL AND public-to-public 302 redirect both succeed cleanly!
        ok_r = client.post(
            "/v1/messages",
            json={"max_tokens": 16, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "http://public-cdn.example/ok.png"}}]}]},
        )
        assert ok_r.status_code == 200, ok_r.text

        hop_r = client.post(
            "/v1/messages",
            json={"max_tokens": 16, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "http://public-redirect.example/hop.png"}}]}]},
        )
        assert hop_r.status_code == 200, hop_r.text

        # Explicit opt-in TORAD_ALLOW_LOCAL_IMAGE_URLS=1 permits localhost when configured
        monkeypatch.setenv("TORAD_ALLOW_LOCAL_IMAGE_URLS", "1")
        opt_r = client.post(
            "/v1/messages",
            json={"max_tokens": 16, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "http://127.0.0.1:8080/local.png"}}]}]},
        )
        assert opt_r.status_code == 200, opt_r.text


def test_r3_3_compaction_binary_search_preserves_selected_plan_vision_spans_and_digest():
    tok = _SpecialToyTokenizer()
    venc = _FakeVisionEncoder(n_vis=8)
    png_b64 = base64.b64encode(_make_valid_png_bytes((90, 40, 200))).decode("ascii")

    captured: list[tuple[list[int], dict[str, Any]]] = []

    def _submit(prompt_tokens, **kwargs):
        captured.append((list(prompt_tokens), dict(kwargs)))
        q = queue.Queue()
        q.put({"reasoning": "", "content": "Compacted summary.", "tool_calls": []})
        q.put(
            {
                "done": True,
                "finish_reason": "stop",
                "prompt_tokens": len(prompt_tokens),
                "cached_tokens": 0,
                "completion_tokens": 3,
                "generated_tokens_before_eos": [55, 56, 57],
                "stopped_token_id": tok.end_sampling_id,
            }
        )
        q.put(None)
        return "req-compact", q

    scheduler = SimpleNamespace(
        engine=SimpleNamespace(num_chips=4, devices=[], vision_encoder=venc),
        use_dspark=False,
        _active=[],
        _prefilling=[],
        _pending=[],
        _thread=SimpleNamespace(is_alive=lambda: True),
        submit=_submit,
    )
    # max_context=2000 -> output_reserve is capped to max_context // 4 = 500, so target_budget = 1500 tokens.
    # The toy tokenizer is ~1 token per char. The screenshot sits in the OLDEST history, which stays
    # byte-identical because compaction trims the newest groups right before the compaction prompt.
    # Six ~350-token turns after it overflow the budget, so the binary search over the trailing
    # groups accepts a deep probe first and its LAST probe is a rejected shallower one.
    # Before R3-3 fix, `last_plan_box` held that rejected plan, discarding the accepted plan's
    # `vision_spans` & `last_message_digest`!
    app = build_v3_app(scheduler, tok, model_id="Inkling-2-Small", max_context=2000, enable_preemption_watcher=False)

    g_chunk = "A" * 340
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Keep this screenshot:"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
            ],
        },
        {"role": "assistant", "content": "Noted screenshot."},
        {"role": "user", "content": f"Group1 user {g_chunk}"},
        {"role": "assistant", "content": f"Group1 asst {g_chunk}"},
        {"role": "user", "content": f"Group2 user {g_chunk}"},
        {"role": "assistant", "content": f"Group2 asst {g_chunk}"},
        {"role": "user", "content": f"Group3 user {g_chunk}"},
        {"role": "assistant", "content": f"Group3 asst {g_chunk}"},
        {"role": "user", "content": "Final check before compact."},
        {"role": "assistant", "content": "Ready."},
        {
            "role": "user",
            "content": "Your task is to create a detailed summary of the conversation so far for context compaction.",
        },
    ]

    with TestClient(app) as client:
        resp = client.post("/v1/messages", json={"max_tokens": 64, "messages": messages})
        assert resp.status_code == 200, resp.text
        assert len(captured) == 1
        sub_toks, sub_kw = captured[0]
        assert len(sub_toks) <= 1500
        v_spans = sub_kw.get("vision_spans")
        assert v_spans is not None and len(v_spans) == 1, f"Lost vision_spans after compaction binary search: {v_spans}"
        s_i, e_i, emb_i = v_spans[0]
        assert e_i - s_i == 8
        assert all(t < 0 for t in sub_toks[s_i:e_i])
        assert emb_i.shape == (8, 4608)


def _compaction_budget_app(captured: list, *, max_context: int = 2000, prefix_cache: Any = None):
    tok = _SpecialToyTokenizer()

    def _submit(prompt_tokens, **kwargs):
        captured.append(list(prompt_tokens))
        q = queue.Queue()
        q.put({"reasoning": "", "content": "ok", "tool_calls": []})
        q.put(
            {
                "done": True,
                "finish_reason": "stop",
                "prompt_tokens": len(prompt_tokens),
                "cached_tokens": 0,
                "completion_tokens": 1,
                "generated_tokens_before_eos": [55],
                "stopped_token_id": tok.end_sampling_id,
            }
        )
        q.put(None)
        return "req-budget", q

    scheduler = SimpleNamespace(
        engine=SimpleNamespace(num_chips=4, devices=[], vision_encoder=None, prefix_cache=prefix_cache),
        use_dspark=False,
        _active=[],
        _prefilling=[],
        _pending=[],
        _thread=SimpleNamespace(is_alive=lambda: True),
        submit=_submit,
    )
    # Default max_context=2000 -> compaction budget = 2000 - 500 reserve = 1500 tokens (~1 token per char).
    return build_v3_app(
        scheduler, tok, model_id="Inkling-2-Small", max_context=max_context, enable_preemption_watcher=False
    )


def test_compaction_that_cannot_fit_budget_is_a_400_on_every_prompt_route_and_never_submitted():
    captured: list = []
    app = _compaction_budget_app(captured)
    prompt = "Your task is to create a detailed summary of the conversation so far. " + "z" * 1700
    with TestClient(app) as client:
        r_a = client.post("/v1/messages", json={"max_tokens": 64, "messages": [{"role": "user", "content": prompt}]})
        r_c = client.post(
            "/v1/chat/completions", json={"max_tokens": 64, "messages": [{"role": "user", "content": prompt}]}
        )
    assert r_a.status_code == 400, r_a.text
    assert "compaction prompt is too long" in r_a.text
    assert r_c.status_code == 400, r_c.text
    err = r_c.json()["error"]
    assert err["code"] == "context_length_exceeded"
    assert err["n_ctx"] == 2000 and err["n_prompt_tokens"] > 1500
    assert captured == []


def test_ordinary_over_budget_request_is_never_trimmed_by_the_compaction_guard():
    captured: list = []
    app = _compaction_budget_app(captured)
    ordinary = "Please review this log. " + "z" * 1700  # > 1500 budget, < 2000 context, no compaction marker
    with TestClient(app) as client:
        resp = client.post("/v1/messages", json={"max_tokens": 16, "messages": [{"role": "user", "content": ordinary}]})
    assert resp.status_code == 200, resp.text
    assert len(captured) == 1 and len(captured[0]) > 1500


class _WarmKvFake:
    """Read-only stand-in for the engine prefix cache: one parked session holding `warm` tokens."""

    def __init__(self) -> None:
        self.warm: list[int] = []

    def estimate_parked_match_tokens(self, prompt_tokens, *, precomputed_hashes=None) -> int:
        n = 0
        for a, b in zip(self.warm, prompt_tokens):
            if a != b:
                break
            n += 1
        return n


def _common_prefix(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _checkpointed_conversation_app(captured: list, kv: _WarmKvFake):
    app = _compaction_budget_app(captured, max_context=24_000, prefix_cache=kv)
    coord = app.state.proactive_compactor
    # Small-window knobs so a ~9K-char toy conversation is compressible.
    coord.soft_watermark_ratio = 0.2
    coord.min_compressible_groups = 2
    coord.keep_recent_groups = 2
    coord.min_tokens_to_save = 1
    coord.prewarm_worker_active = True
    turns = []
    for i in range(10):
        turns.append({"role": "user", "content": f"turn {i} user " + "u" * 400})
        turns.append({"role": "assistant", "content": f"turn {i} asst " + "a" * 400})
    return app, coord, turns


def test_explicit_compaction_with_proactive_checkpoint_reuses_warm_kv_prefix_over_v1_messages():
    captured: list = []
    kv = _WarmKvFake()
    app, coord, turns = _checkpointed_conversation_app(captured, kv)
    ordinary = [*turns, {"role": "user", "content": "keep going"}]
    compaction = [
        *ordinary,
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "Your task is to create a detailed summary of the conversation so far."},
    ]
    with TestClient(app) as client:
        # 1. Ordinary turn: prefills the whole conversation (the engine parks it) and queues a prewarm.
        r1 = client.post("/v1/messages", json={"max_tokens": 8, "messages": ordinary})
        assert r1.status_code == 200, r1.text
        warm_tokens = captured[-1]
        job = coord.pop_next_prewarm_job()
        assert job is not None
        assert coord.complete_prewarm_job(job.digest, "technical summary " * 5, summary_tokens=20) is not None

        # 2. The client now compacts. The engine holds the whole ordinary prompt warm.
        kv.warm = list(warm_tokens)
        r2 = client.post("/v1/messages", json={"max_tokens": 8, "messages": compaction})
        assert r2.status_code == 200, r2.text
        warm_submit = captured[-1]

        # 3. Same request with a cold engine: the checkpoint rewrite is the cheaper prefill.
        kv.warm = []
        r3 = client.post("/v1/messages", json={"max_tokens": 8, "messages": compaction})
        assert r3.status_code == 200, r3.text
        cold_submit = captured[-1]

    # Warm: the submitted prompt is the original conversation, so the whole cached prompt is reused.
    assert _common_prefix(warm_submit, warm_tokens) == len(warm_tokens)
    assert len(warm_submit) > len(warm_tokens)
    assert coord.stats()["compactions_accelerated"] == 1  # only the cold request was rewritten
    # Cold: rewritten to the checkpoint summary, far shorter than the original conversation.
    assert len(cold_submit) < len(warm_submit) // 2
    assert _common_prefix(cold_submit, warm_tokens) < 50


def test_r3_4_typed_canonical_digests_never_alias_literal_text_or_differing_embeddings():
    import ml_dtypes

    tok = _SpecialToyTokenizer()
    venc = _FakeVisionEncoder(n_vis=6)
    img_bytes = _make_valid_png_bytes((77, 88, 99))
    sha_hex = hashlib.sha256(img_bytes).hexdigest()

    img_msg = {"role": "user", "content": [{"type": "image_bytes", "bytes": img_bytes, "sha256": sha_hex}]}
    spoof_tags = [
        f"<|img:{sha_hex}|>",
        json.dumps([{"t": "image", "sha256": sha_hex, "nbytes": str(len(img_bytes))}]),
    ]

    for literal_str in spoof_tags:
        txt_msg = {"role": "user", "content": literal_str}
        assert canonical_message_digest(img_msg) != canonical_message_digest(txt_msg)

        # Insertion order 1: image cached first, then literal text queried
        cache1 = TurnTranscriptTokenCache()
        p_img = cache1.encode_with_continuity(tok, [img_msg], reasoning_effort="low", vision_encoder=venc)
        cache1.record_prefix_tokens(
            p_img.last_message_digest,  # type: ignore[arg-type]
            p_img.tokens,
            vision_spans=p_img.vision_spans,
        )
        p_txt = cache1.encode_with_continuity(tok, [txt_msg], reasoning_effort="low", vision_encoder=venc)
        assert p_txt.vision_spans == ()
        assert all(t >= 0 for t in p_txt.tokens)
        assert p_txt.tokens != p_img.tokens

        # Insertion order 2: literal text cached first, then image queried
        cache2 = TurnTranscriptTokenCache()
        p_txt2 = cache2.encode_with_continuity(tok, [txt_msg], reasoning_effort="low", vision_encoder=venc)
        cache2.record_prefix_tokens(
            p_txt2.last_message_digest,  # type: ignore[arg-type]
            p_txt2.tokens,
            vision_spans=(),
        )
        p_img2 = cache2.encode_with_continuity(tok, [img_msg], reasoning_effort="low", vision_encoder=venc)
        assert len(p_img2.vision_spans) == 1
        assert any(t < 0 for t in p_img2.tokens)

    # Pre-encoded images with identical token_ids but different embeddings must NOT collide!
    emb_a = np.ones((4, 4608), dtype=ml_dtypes.bfloat16)
    emb_b = np.full((4, 4608), 2.0, dtype=ml_dtypes.bfloat16)
    enc_msg_a = {"role": "user", "content": [{"type": "encoded_image", "token_ids": (-2000, -1999, -1998, -1997), "embeddings": emb_a}]}
    enc_msg_b = {"role": "user", "content": [{"type": "encoded_image", "token_ids": (-2000, -1999, -1998, -1997), "embeddings": emb_b}]}
    assert canonical_message_digest(enc_msg_a) != canonical_message_digest(enc_msg_b)


def test_r3_5_malformed_balanced_brace_tool_json_excluded_while_legitimate_raw_arg_cached():
    from models.inkling2_small.serving.chat_format import END_SAMPLING, Inkling2StreamParser

    tok = _SpecialToyTokenizer()
    bad_raw_envelopes = [
        # 1) Trailing comma inside balanced outer braces
        '<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"x":1,}}<|end_message|>',
        # 2) Invalid JSON escape inside balanced outer braces
        r'<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"x":"\q"}}<|end_message|>',
        # 3) Unterminated tool message (missing <|end_message|>) ending in a closing brace before END_SAMPLING
        '<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"x":1}}',
    ]

    for bad_env in bad_raw_envelopes:
        parser = Inkling2StreamParser()
        d = parser.feed(bad_env + END_SAMPLING)
        assert parser.had_invalid_tool_json is True, f"Expected invalid flag for {bad_env}"
        assert len(d.tool_calls) == 1
        assert d.tool_calls[0].get("_invalid_tool_json") is True
        # SSE delta must never expose internal `_invalid_tool_json`
        for td in d.tool_call_deltas:
            assert "_invalid_tool_json" not in td

    # End-to-end check on `/v1/chat/completions`:
    # - Turn with balanced-brace trailing-comma tool call must NOT record assistant turn in continuity cache,
    #   and public HTTP JSON must NOT leak `_invalid_tool_json`.
    # - Turn with a legitimate tool parameter named `"raw": "{unbalanced"` MUST record in continuity cache!
    next_stream_str = ['<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"x":1,}}<|end_message|>']

    def _submit(prompt_tokens, **kwargs):
        parser = Inkling2StreamParser()
        raw_gen = next_stream_str[0]
        gen_ids = tok.encode(raw_gen).ids
        parsed = parser.feed(raw_gen + END_SAMPLING)
        q = queue.Queue()
        q.put(
            {
                "reasoning": parsed.reasoning_delta,
                "content": parsed.content_delta,
                "tool_calls": parsed.tool_calls,
                "tool_call_deltas": parsed.tool_call_deltas,
            }
        )
        q.put(
            {
                "done": True,
                "finish_reason": "tool_calls",
                "prompt_tokens": len(prompt_tokens),
                "cached_tokens": 0,
                "completion_tokens": len(gen_ids) + 1,
                "generated_tokens_before_eos": gen_ids,
                "stopped_token_id": tok.end_sampling_id,
            }
        )
        q.put(None)
        return "req-tc", q

    scheduler = SimpleNamespace(
        engine=SimpleNamespace(num_chips=4, devices=[]),
        use_dspark=False,
        _active=[],
        _prefilling=[],
        _pending=[],
        _thread=SimpleNamespace(is_alive=lambda: True),
        submit=_submit,
    )
    app = build_v3_app(scheduler, tok, model_id="Inkling-2-Small", max_context=16_384, enable_preemption_watcher=False)
    tools_spec = [
        {
            "type": "function",
            "function": {
                "name": "f",
                "description": " Accepts raw snippet",
                "parameters": {"type": "object", "properties": {"raw": {"type": "string"}, "x": {"type": "integer"}}},
            },
        }
    ]
    with TestClient(app) as client:
        r_bad = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Call f"}], "tools": tools_spec},
        )
        assert r_bad.status_code == 200
        tc_out = r_bad.json()["choices"][0]["message"]["tool_calls"][0]
        assert "_invalid_tool_json" not in tc_out
        # Only input prompt prefix (at most 1 entry), NOT the malformed assistant turn!
        entries_after_bad = client.get("/metrics").json()["turn_token_cache"]["entries"]
        assert entries_after_bad == 1

        # Now emit a VALID tool call whose schema legitimately uses `"raw": "{unbalanced"`!
        next_stream_str[0] = '<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{"raw":"{unbalanced"}}<|end_message|>'
        r_good = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Call f raw"}], "tools": tools_spec},
        )
        assert r_good.status_code == 200
        # Follow-up turn echoing that legitimate `{"raw": "{unbalanced"}` tool call MUST hit turn_token_cache!
        hits_before = client.get("/metrics").json()["turn_token_cache"]["hits"]
        asst_good = r_good.json()["choices"][0]["message"]
        r_turn2 = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": "Call f raw"},
                    asst_good,
                    {"role": "tool", "tool_call_id": asst_good["tool_calls"][0]["id"], "content": "ok"},
                ],
                "tools": tools_spec,
            },
        )
        assert r_turn2.status_code == 200
        hits_after = client.get("/metrics").json()["turn_token_cache"]["hits"]
        assert hits_after > hits_before


def test_r3_6_count_tokens_matches_generation_prompt_for_adjacent_text_and_disabled_vision():
    tok = _SpecialToyTokenizer()
    png_b64 = base64.b64encode(_make_valid_png_bytes((15, 180, 95))).decode("ascii")

    for venc in (_FakeVisionEncoder(n_vis=8), None):
        submitted_Debug: list[list[int]] = []

        def _submit(prompt_tokens, **kwargs):
            submitted_Debug.append(list(prompt_tokens))
            q = queue.Queue()
            q.put({"reasoning": "", "content": "ok", "tool_calls": []})
            q.put({"done": True, "finish_reason": "stop", "prompt_tokens": len(prompt_tokens), "cached_tokens": 0, "completion_tokens": 1})
            q.put(None)
            return "req-parity", q

        scheduler = SimpleNamespace(
            engine=SimpleNamespace(num_chips=4, devices=[], vision_encoder=venc),
            use_dspark=False,
            _active=[],
            _prefilling=[],
            _pending=[],
            _thread=SimpleNamespace(is_alive=lambda: True),
            submit=_submit,
        )
        app = build_v3_app(scheduler, tok, model_id="Inkling-2-Small", max_context=32_768, enable_preemption_watcher=False)

        body = {
            "model": "Inkling-2-Small",
            "max_tokens": 32,
            "system": [{"type": "text", "text": "Sys block 1."}, {"type": "text", "text": "Sys block 2."}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "First adjacent line."},
                        {"type": "text", "text": "Second adjacent line."},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                        {"type": "text", "text": "Trailing text A."},
                        {"type": "text", "text": "Trailing text B."},
                        {
                            "type": "document",
                            "citations": {"enabled": True},
                            "source": {"type": "text", "media_type": "text/plain", "data": "Quotable body."},
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tu_adj", "name": "snap", "input": {"k": 1}}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_adj",
                            "content": [
                                {"type": "text", "text": "Tool line 1."},
                                {"type": "text", "text": "Tool line 2."},
                                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                            ],
                        }
                    ],
                },
            ],
        }
        with TestClient(app) as client:
            ct = client.post("/v1/messages/count_tokens", json=body)
            assert ct.status_code == 200, ct.text
            gen = client.post("/v1/messages", json=body)
            assert gen.status_code == 200, gen.text
            assert ct.json()["input_tokens"] == len(submitted_Debug[-1]), (
                f"Parity mismatch with vision_encoder={venc}: count={ct.json()['input_tokens']} vs gen={len(submitted_Debug[-1])}"
            )


def test_v3_v4_v7_v8_v9_vision_security_and_pytree_regressions(tmp_path):
    import io
    import jax
    import jax.numpy as jnp
    from PIL import Image
    from models.inkling2_small.vision.inkling2v import (
        DEFAULT_IMAGE_MAX_PIXELS,
        Inkling2vWeights,
        allocate_image_token_span,
        calc_size_preserved_ratio,
        extract_pdf_multimodal_parts,
    )

    # V3: Extreme aspect ratio aligned pixel cap (never exceeds 6,553,600 px / 16,384 patches)
    w_ext, h_ext = calc_size_preserved_ratio(1, 1_000_000)
    assert w_ext == 40 and h_ext == 163_840
    assert w_ext * h_ext <= DEFAULT_IMAGE_MAX_PIXELS
    assert (w_ext // 20) * (h_ext // 20) == 16_384

    # V4: Huge 14400x14400 pt PDF MediaBox bounds rasterization scale so bitmap <= 6.55M pixels!
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 14400 14400] /Contents 4 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Length 28 >>\nstream\n0.2 0.4 0.8 rg 0 0 100 100 re f\nendstream\nendobj\n",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offs = []
    for o in objs:
        offs.append(len(buf))
        buf.extend(o)
    xref = len(buf)
    buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offs:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))

    huge_parts = extract_pdf_multimodal_parts(bytes(buf), dpi=150)
    huge_imgs = [p for p in huge_parts if p["type"] == "image_bytes"]
    assert len(huge_imgs) == 1
    with Image.open(io.BytesIO(huge_imgs[0]["bytes"])) as im_huge:
        assert im_huge.width * im_huge.height <= DEFAULT_IMAGE_MAX_PIXELS + 8192
        assert im_huge.width <= 2562 and im_huge.height <= 2562

    # V7: 256-bit per-token derivation + external HTTP rejection of spoofed `encoded_image`
    sp = allocate_image_token_span(b"\xaa" * 32, 16)
    assert len(sp) == 16 and sp != list(range(sp[0], sp[0] + 16))

    tok = _SpecialToyTokenizer()
    venc = _FakeVisionEncoder(n_vis=8)
    def _forbid_submit(*_a, **_kw):
        raise AssertionError("scheduler.submit must never be reached for spoofed encoded_image")

    scheduler = SimpleNamespace(
        engine=SimpleNamespace(num_chips=4, devices=[], vision_encoder=venc),
        use_dspark=False,
        _active=[],
        _prefilling=[],
        _pending=[],
        _thread=SimpleNamespace(is_alive=lambda: True),
        submit=_forbid_submit,
    )
    app = build_v3_app(scheduler, tok, model_id="Inkling-2-Small", max_context=16_384, enable_preemption_watcher=False)
    spoof_part = {"type": "encoded_image", "token_ids": [-2000, -1999], "embeddings": [[0.0] * 4608, [0.0] * 4608]}
    with TestClient(app) as client:
        assert client.post("/v1/messages", json={"max_tokens": 8, "messages": [{"role": "user", "content": [spoof_part]}]}).status_code == 400
        assert client.post("/v1/messages/count_tokens", json={"messages": [{"role": "user", "content": [spoof_part]}]}).status_code == 400
        assert client.post("/v1/chat/completions", json={"max_tokens": 8, "messages": [{"role": "user", "content": [spoof_part]}]}).status_code == 400
        assert client.post("/v1/responses", json={"max_output_tokens": 8, "input": [{"role": "user", "content": [spoof_part]}]}).status_code == 400

    # V9: Comparing pytree structure of two distinct Inkling2vWeights instances with separate host np.ndarrays
    # must NEVER raise `ValueError: truth value of an array with more than one element is ambiguous`!
    def _mk_weights() -> Inkling2vWeights:
        z = jnp.zeros((4,), dtype=jnp.float32)
        return Inkling2vWeights(
            class_embd=z,
            class_position_embd=z,
            patch_embd_weight=z,
            position_embd_weight=z,
            position_embd_np=np.zeros((2, 2, 4), dtype=np.float32),
            pre_ln_weight=z,
            pre_ln_bias=z,
            mm_1_weight=z,
            mm_2_weight=z,
            ln1_weight=z,
            ln1_bias=z,
            attn_q_weight=z,
            attn_q_bias=z,
            attn_k_weight=z,
            attn_k_bias=z,
            attn_v_weight=z,
            attn_v_bias=z,
            attn_out_weight=z,
            attn_out_bias=z,
            ls1_weight=z,
            ln2_weight=z,
            ln2_bias=z,
            ffn_up_weight=z,
            ffn_up_bias=z,
            ffn_down_weight=z,
            ffn_down_bias=z,
            ls2_weight=z,
        )

    w1 = _mk_weights()
    w2 = _mk_weights()
    assert jax.tree_util.tree_structure(w1) == jax.tree_util.tree_structure(w2)


# ---------------------------------------------------------------------------
# 6. Inkling Review Regressions: P1-E, P2-14, P2-5, P1-B, P2-8, P2-9
# ---------------------------------------------------------------------------
@pytest.mark.anyio
async def test_p1_e_p2_14_p2_5_sse_heartbeat_headers_token_freshness_and_admission_timeout(monkeypatch):
    monkeypatch.delenv("TORAD_TPU_SSE_HEARTBEAT_S", raising=False)
    tok = _SpecialToyTokenizer()

    def _delayed_submit(prompt_tokens, **kwargs):
        q = _AsyncOutQueue(loop=kwargs.get("loop"))

        def _producer():
            time.sleep(0.045)
            q.put({"reasoning": "", "content": "pong", "tool_calls": []})
            q.put(
                {
                    "done": True,
                    "finish_reason": "stop",
                    "prompt_tokens": len(prompt_tokens),
                    "cached_tokens": 0,
                    "completion_tokens": 1,
                    "generated_tokens_before_eos": [77],
                    "stopped_token_id": tok.end_sampling_id,
                }
            )
            q.put(None)

        threading.Thread(target=_producer, daemon=True).start()
        return f"req-{int(time.monotonic() * 1e6)}", q

    scheduler = SimpleNamespace(
        engine=SimpleNamespace(num_chips=4, devices=[], cached_chip0_hbm_gib=lambda: 60.0),
        use_dspark=False,
        _active=[],
        _prefilling=[],
        _pending=[],
        _thread=SimpleNamespace(is_alive=lambda: True),
        submit=_delayed_submit,
    )

    # Verify default SSE heartbeat is 5.0s when neither env nor arg overrides it
    default_app = build_v3_app(
        scheduler,
        tok,
        model_id="Inkling-2-Small",
        max_context=16_384,
        enable_preemption_watcher=False,
    )
    assert default_app.state.sse_heartbeat_s == 5.0

    # Test 15ms SSE heartbeat, anti-buffering headers, and /health last_token_age_s across all 4 SSE routes
    fast_hb_app = build_v3_app(
        scheduler,
        tok,
        model_id="Inkling-2-Small",
        max_context=16_384,
        enable_preemption_watcher=False,
        sse_heartbeat_s=0.015,
    )
    transport = httpx.ASGITransport(app=fast_hb_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        h0 = (await client.get("/health")).json()
        assert h0["last_token_age_s"] is None

        sse_routes = (
            ("/v1/messages", {"max_tokens": 8, "stream": True, "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/chat/completions", {"max_tokens": 8, "stream": True, "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/completions", {"max_tokens": 8, "stream": True, "prompt": "hi"}),
            ("/v1/responses", {"max_output_tokens": 8, "stream": True, "input": "hi"}),
        )
        for path, payload in sse_routes:
            resp = await client.post(path, json=payload)
            assert resp.status_code == 200, f"{path}: {resp.text}"
            assert resp.headers.get("cache-control") == "no-cache"
            assert resp.headers.get("x-accel-buffering") == "no"
            assert ": keepalive" in resp.text, f"Expected SSE keepalive during delayed prefill on {path}"

        h1 = (await client.get("/health")).json()
        assert isinstance(h1["last_token_age_s"], (int, float))
        assert 0.0 <= h1["last_token_age_s"] < 5.0

        # P2-5: Stalled QoS admission queue honors finite request deadline (HTTP 504 instead of infinite wait)
        monkeypatch.setattr(fast_hb_app.state.qos_admission_queue, "pop_next", lambda: None)
        t0 = time.perf_counter()
        timeout_resp = await client.post(
            "/v1/chat/completions",
            json={"max_tokens": 8, "messages": [{"role": "user", "content": "bounded"}]},
            headers={"X-Torad-Remaining-Budget-Ms": "30"},
        )
        elapsed_s = time.perf_counter() - t0
        assert timeout_resp.status_code == 504
        assert elapsed_s < 1.0
        assert timeout_resp.json()["error"]["type"] == "timeout_error"


def test_p1_b_async_turn_parker_wait_if_matching_respects_20ms_timeout_s():
    from models.inkling2_small.serving.turn_continuity import AsyncTurnParker, PendingTurnParkJob

    entered = threading.Event()
    release = threading.Event()

    def _blocking_commit(job: PendingTurnParkJob) -> tuple[int, list[int]]:
        entered.set()
        release.wait(timeout=5.0)
        return job.slot_id, []

    parker = AsyncTurnParker(_blocking_commit)
    try:
        toks = list(range(1, 1500))
        job = PendingTurnParkJob(
            session_id="sess-park-1",
            slot_id=0,
            token_ids=toks,
            page_table=[0, 1],
            cached_page_hashes=[],
            device_boundary_tuple=(),
            device_tail_tuple=None,
            tail_phys_page=1,
            submitted_at=time.monotonic(),
        )
        parker.submit(job)
        assert entered.wait(timeout=2.0)

        # Busy park worker -> 20ms timeout returns False promptly without stalling caller
        t0 = time.perf_counter()
        completed_on_timeout = parker.wait_if_matching(toks + [2001, 2002], page_size=1024, timeout_s=0.020)
        dt = time.perf_counter() - t0
        assert completed_on_timeout is False
        assert 0.015 <= dt < 0.25

        # Release worker -> wait_if_matching returns True (or False if already drained before entry)
        def _release_soon():
            time.sleep(0.010)
            release.set()

        threading.Thread(target=_release_soon, daemon=True).start()
        completed_after_release = parker.wait_if_matching(toks + [2001, 2002], page_size=1024, timeout_s=1.0)
        assert completed_after_release is True
        assert parker.pending_count == 0
    finally:
        release.set()
        parker.close()


def test_p2_8_and_p2_9_int32_overflow_rejected_and_vision_embedding_budget_enforced():
    import ml_dtypes

    cache = TurnTranscriptTokenCache(max_total_tokens=10_000)

    # P2-8: Boundary signed int32 values [-2^31, 2^31 - 1] succeed cleanly
    cache.record_prefix_tokens(b"\x01" * 16, [-2_147_483_648, 0, 2_147_483_647])
    assert list(cache._entries[b"\x01" * 16].tokens.tolist()) == [-2_147_483_648, 0, 2_147_483_647]

    # P2-8: Out-of-int32 64-bit ints widen losslessly to np.int64 (NEVER silently wrap to negative!)
    for wide_val, expected_val in (
        ([2**31], 2**31),
        ([-2**31 - 1], -2**31 - 1),
        ([np.int64(2**31)], 2**31),
        (np.array([2**31], dtype=np.int64), 2**31),
        (np.array([3_000_000_000], dtype=np.uint32), 3_000_000_000),
    ):
        cache.record_prefix_tokens(b"\x03" * 16, wide_val)
        stored_arr = cache._entries[b"\x03" * 16].tokens
        assert stored_arr.dtype == np.int64
        assert list(stored_arr.tolist()) == [expected_val]

    # Non-ints and >int64 overflows MUST raise ValueError
    invalid_inputs: list[Any] = [
        [2**80],
        [np.uint64(2**63)],
        [True],
        [1.5],
    ]
    for bad in invalid_inputs:
        with pytest.raises(ValueError, match="token"):
            cache.record_prefix_tokens(b"\x02" * 16, bad)
    assert b"\x02" * 16 not in cache._entries

    with pytest.raises(ValueError, match="end_sampling_token_id"):
        cache.record_completed_turn(
            [{"role": "user", "content": "hi"}],
            {"role": "assistant", "content": "ok"},
            [10, 11],
            [12],
            2**31,
        )

    # P2-9: Vision span BF16 embedding bytes (emb.nbytes // 4) accounted on insert, replace, and LRU eviction
    vcache = TurnTranscriptTokenCache(max_total_tokens=10_000)
    # (2, 4608) bfloat16 = 18,432 bytes -> 4,608 int32-equivalent weight + 16 tokens = 4,624 weight per entry
    emb = np.ones((2, 4608), dtype=ml_dtypes.bfloat16)
    assert emb.nbytes // 4 == 4608

    k1, k2, k3, k_huge = b"\x11" * 16, b"\x22" * 16, b"\x33" * 16, b"\x44" * 16
    vcache.record_prefix_tokens(k1, list(range(16)), vision_spans=((0, 2, emb),))
    assert vcache.stats()["entries"] == 1
    assert vcache.stats()["total_tokens"] == 4624

    vcache.record_prefix_tokens(k2, list(range(16)), vision_spans=((0, 2, emb),))
    assert vcache.stats()["entries"] == 2
    assert vcache.stats()["total_tokens"] == 9248

    # 3rd entry pushes weight to 13,872 > 10,000 -> evicts k1 so total_tokens returns to 9,248 <= 10,000!
    vcache.record_prefix_tokens(k3, list(range(16)), vision_spans=((0, 2, emb),))
    assert vcache.stats()["entries"] == 2
    assert k1 not in vcache._entries and k2 in vcache._entries and k3 in vcache._entries
    assert vcache.stats()["total_tokens"] == 9248

    # Single entry exceeding max_total_tokens via vision_spans alone is rejected without evicting k2/k3
    huge_emb = np.ones((8, 4608), dtype=ml_dtypes.bfloat16)  # 73,728 bytes -> 18,432 > 10,000
    vcache.record_prefix_tokens(k_huge, [1, 2], vision_spans=((0, 2, huge_emb),))
    assert k_huge not in vcache._entries
    assert vcache.stats()["entries"] == 2
    assert vcache.stats()["total_tokens"] == 9248

