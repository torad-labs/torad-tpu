"""Rust-backed HuggingFace `tokenizers` adapter & deterministic chat prompt formatter for Inkling 2 Small.

Provides:
  1. `Inkling2Tokenizer`: wraps Rust-backed `tokenizers.Tokenizer.from_file(path)` for production
     TPU `v5p-8` serving and a lossless, strictly prefix-preserving UTF-8 byte fallback tokenizer
     for zero-cost `--mock` / unit tests.
  2. `format_chat_prompt(messages, *, system=None, tools=None)`: deterministic Inkling 2 chat
     prompt formatting that preserves **byte-identical prefixes** across multi-turn Claude Code
     conversations (required for 100% Radix prefix cache hits).
  3. `parse_tool_calls(text)` / `extract_text_and_tool_calls(text)`: cleanly extracts both
     `<tool_use>...</tool_use>` (Inkling 2 / Anthropic) and OpenAI `tool_calls` JSON blocks.
  4. `build_synthetic_bpe_tokenizer(path)`: creates a real, valid Rust `tokenizers` BPE
     `tokenizer.json` on disk for tests without downloading external weights.
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any, Sequence

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|endoftext|>",
    "<|system|>",
    "<|/system|>",
    "<|tools|>",
    "<|/tools|>",
    "<|user|>",
    "<|/user|>",
    "<|assistant|>",
    "<|/assistant|>",
    "<tool_use>",
    "</tool_use>",
    "<tool_result>",
    "</tool_result>",
)

_EOS_CANDIDATES: tuple[str, ...] = (
    "<|endoftext|>",
    "<|eot_id|>",
    "<|im_end|>",
    "</s>",
    "<eos>",
    "<|/assistant|>",
)
_BOS_CANDIDATES: tuple[str, ...] = ("<|bos|>", "<s>", "<bos>", "<|begin_of_text|>")
_PAD_CANDIDATES: tuple[str, ...] = ("<|pad|>", "<pad>")

_TAGGED_TOOL_RE = re.compile(
    r"<(tool_use|tool_call)>\s*(\{.*?\})\s*</\1>",
    re.DOTALL,
)
_FENCED_JSON_RE = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```",
    re.DOTALL,
)


def canonical_json(obj: Any) -> str:
    """Serialize `obj` deterministically (sorted keys, compact separators) for prefix stability."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _format_content_to_text(content: Any) -> str:
    """Deterministically serialize Anthropic/OpenAI message content blocks to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        btype = block.get("type", "text")
        if btype == "text":
            parts.append(str(block.get("text", "")))
        elif btype == "tool_use":
            payload = {
                "id": block.get("id", ""),
                "name": block.get("name", ""),
                "input": block.get("input", {}),
            }
            parts.append(f"<tool_use>{canonical_json(payload)}</tool_use>")
        elif btype == "tool_result":
            inner = block.get("content", "")
            if isinstance(inner, list):
                inner_text = "".join(
                    str(item.get("text", "")) if isinstance(item, dict) else str(item)
                    for item in inner
                )
            else:
                inner_text = str(inner)
            payload = {
                "tool_use_id": block.get("tool_use_id", ""),
                "is_error": bool(block.get("is_error", False)),
                "content": inner_text,
            }
            parts.append(f"<tool_result>{canonical_json(payload)}</tool_result>")
        else:
            clean_block = {k: v for k, v in block.items() if k != "cache_control"}
            parts.append(canonical_json(clean_block))
    return "".join(parts)


def format_chat_prompt(
    messages: Sequence[dict[str, Any]],
    *,
    system: Any = None,
    tools: Sequence[dict[str, Any]] | None = None,
    add_generation_prompt: bool = True,
) -> str:
    """Format an Inkling 2 chat conversation with **byte-identical prefixes** across turns.

    Layout matches `ServingAPIHandler` in `engine.py` 1:1:
      - Optional `<|system|>\\n...\\n<|/system|>\\n`
      - Optional `<|tools|>\\n{canonical_json(tool)}\\n...<|/tools|>\\n`
      - Each message `<|{role}|>\\n{body}\\n<|/{role}|>\\n`
      - Optional trailing `<|assistant|>\\n` generation cue

    Because every turn's assistant message begins with `<|assistant|>\\n`, Turn N's entire
    formatted prompt (including the trailing `<|assistant|>\\n`) is a byte-for-byte prefix
    of Turn N+1's formatted prompt, guaranteeing 100% Radix prefix cache hits!
    """
    chunks: list[str] = []

    if system is not None and system != "":
        sys_text = _format_content_to_text(system)
        if sys_text:
            chunks.append(f"<|system|>\n{sys_text}\n<|/system|>\n")

    if tools:
        chunks.append("<|tools|>\n")
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            clean_tool = {k: v for k, v in tool.items() if k != "cache_control"}
            chunks.append(canonical_json(clean_tool) + "\n")
        chunks.append("<|/tools|>\n")

    for msg in messages:
        role = str(msg.get("role", "user"))
        body_parts: list[str] = []

        content = msg.get("content")
        if content is not None:
            if role == "tool" and isinstance(content, str) and "tool_call_id" in msg:
                tr_payload = {
                    "tool_use_id": str(msg.get("tool_call_id", "")),
                    "is_error": bool(msg.get("is_error", False)),
                    "content": content,
                }
                body_parts.append(f"<tool_result>{canonical_json(tr_payload)}</tool_result>")
            else:
                body_parts.append(_format_content_to_text(content))

        tool_calls = msg.get("tool_calls") or []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", tc.get("input", {}))
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {"raw": raw_args}
            else:
                parsed_args = raw_args
            tc_payload = {
                "id": str(tc.get("id", "")),
                "name": str(fn.get("name", tc.get("name", ""))),
                "input": parsed_args if isinstance(parsed_args, dict) else {"value": parsed_args},
            }
            body_parts.append(f"<tool_use>{canonical_json(tc_payload)}</tool_use>")

        chunks.append(f"<|{role}|>\n{''.join(body_parts)}\n<|/{role}|>\n")

    if add_generation_prompt:
        chunks.append("<|assistant|>\n")

    return "".join(chunks)


def _normalize_tool_call(obj: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize an Anthropic `<tool_use>` or OpenAI `tool_calls` item into a canonical dict."""
    if not isinstance(obj, dict):
        return None

    fn_obj = obj.get("function")
    if isinstance(fn_obj, dict) and fn_obj.get("name"):
        name = str(fn_obj["name"])
        raw_args = fn_obj.get("arguments", {})
    elif obj.get("name"):
        name = str(obj["name"])
        raw_args = obj.get("input", obj.get("arguments", {}))
    else:
        return None

    if isinstance(raw_args, str):
        try:
            parsed_args = json.loads(raw_args)
        except json.JSONDecodeError:
            parsed_args = {"raw": raw_args}
    elif isinstance(raw_args, dict):
        parsed_args = raw_args
    else:
        parsed_args = {"value": raw_args}

    if not isinstance(parsed_args, dict):
        parsed_args = {"value": parsed_args}

    call_id = str(obj.get("id") or f"call_{uuid.uuid4().hex[:12]}")
    return {
        "id": call_id,
        "type": "function",
        "name": name,
        "input": parsed_args,
        "function": {
            "name": name,
            "arguments": canonical_json(parsed_args),
        },
    }


def extract_text_and_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Split generated text into `(clean_text, tool_calls)` across `<tool_use>` & OpenAI JSON blocks."""
    if not text:
        return "", []

    tool_calls: list[dict[str, Any]] = []
    spans_to_strip: list[tuple[int, int]] = []

    # 1. Extract `<tool_use>{...}</tool_use>` and `<tool_call>{...}</tool_call>` blocks
    for match in _TAGGED_TOOL_RE.finditer(text):
        try:
            parsed = json.loads(match.group(2))
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("tool_calls"), list):
            extracted_any = False
            for item in parsed["tool_calls"]:
                norm = _normalize_tool_call(item)
                if norm is not None:
                    tool_calls.append(norm)
                    extracted_any = True
            if extracted_any:
                spans_to_strip.append((match.start(), match.end()))
        else:
            norm = _normalize_tool_call(parsed)
            if norm is not None:
                tool_calls.append(norm)
                spans_to_strip.append((match.start(), match.end()))

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in spans_to_strip)

    # 2. Extract fenced ```json {"tool_calls": [...]} ``` blocks
    for match in _FENCED_JSON_RE.finditer(text):
        if _overlaps(match.start(), match.end()):
            continue
        try:
            parsed = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("tool_calls"), list):
            extracted_any = False
            for item in parsed["tool_calls"]:
                norm = _normalize_tool_call(item)
                if norm is not None:
                    tool_calls.append(norm)
                    extracted_any = True
            if extracted_any:
                spans_to_strip.append((match.start(), match.end()))

    # 3. Extract bare JSON `{"tool_calls": [...]}` objects using JSONDecoder.raw_decode
    decoder = json.JSONDecoder()
    pos = 0
    n = len(text)
    while pos < n:
        brace = text.find("{", pos)
        if brace == -1:
            break
        if _overlaps(brace, brace + 1):
            pos = brace + 1
            continue
        try:
            parsed, end_pos = decoder.raw_decode(text, brace)
        except json.JSONDecodeError:
            pos = brace + 1
            continue
        if (
            not _overlaps(brace, end_pos)
            and isinstance(parsed, dict)
            and isinstance(parsed.get("tool_calls"), list)
        ):
            extracted_any = False
            for item in parsed["tool_calls"]:
                norm = _normalize_tool_call(item)
                if norm is not None:
                    tool_calls.append(norm)
                    extracted_any = True
            if extracted_any:
                spans_to_strip.append((brace, end_pos))
        pos = max(end_pos, brace + 1)

    if not spans_to_strip:
        return text, tool_calls

    spans_to_strip.sort()
    kept: list[str] = []
    cursor = 0
    for s, e in spans_to_strip:
        if s > cursor:
            kept.append(text[cursor:s])
        cursor = max(cursor, e)
    if cursor < n:
        kept.append(text[cursor:])
    return "".join(kept).strip(), tool_calls


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Extract `<tool_use>` / `<tool_call>` / OpenAI `tool_calls` JSON blocks cleanly."""
    _, calls = extract_text_and_tool_calls(text)
    return calls


class Inkling2Tokenizer:
    """Inkling 2 tokenizer wrapping Rust HuggingFace `tokenizers` with a deterministic byte fallback.

    Satisfies `TokenizerProtocol` (`eos_token_id`, `vocab_size`, `encode`, `decode`).
    """

    PAD_TOKEN_ID = 0
    BOS_TOKEN_ID = 1
    EOS_TOKEN_ID = 2
    BYTE_OFFSET = 16

    def __init__(
        self,
        tokenizer_path: str | Path | None = None,
        *,
        vocab_size: int = 512,
        eos_token_id: int | None = None,
        bos_token_id: int | None = None,
        pad_token_id: int | None = None,
    ) -> None:
        self.tokenizer_path: Path | None = Path(tokenizer_path) if tokenizer_path is not None else None
        self._hf_tokenizer: Any = None

        if self.tokenizer_path is not None:
            if not self.tokenizer_path.is_file():
                raise FileNotFoundError(f"Tokenizer file not found: {self.tokenizer_path}")
            from tokenizers import Tokenizer as HFTokenizer

            hf_tok = HFTokenizer.from_file(str(self.tokenizer_path))
            self._hf_tokenizer = hf_tok
            self.backend = "hf_tokenizers"
            self.is_rust_backed = True
            self.vocab_size = int(hf_tok.get_vocab_size())
            self.eos_token_id = (
                int(eos_token_id)
                if eos_token_id is not None
                else self._resolve_special_id(hf_tok, _EOS_CANDIDATES, default=self.EOS_TOKEN_ID)
            )
            self.bos_token_id = (
                int(bos_token_id)
                if bos_token_id is not None
                else self._resolve_special_id(hf_tok, _BOS_CANDIDATES, default=self.BOS_TOKEN_ID)
            )
            self.pad_token_id = (
                int(pad_token_id)
                if pad_token_id is not None
                else self._resolve_special_id(hf_tok, _PAD_CANDIDATES, default=self.PAD_TOKEN_ID)
            )
        else:
            if vocab_size < self.BYTE_OFFSET + 256:
                raise ValueError(
                    f"Fallback vocab_size must be >= {self.BYTE_OFFSET + 256}, got {vocab_size}"
                )
            self.backend = "fallback_byte"
            self.is_rust_backed = False
            self.vocab_size = int(vocab_size)
            self.eos_token_id = int(eos_token_id if eos_token_id is not None else self.EOS_TOKEN_ID)
            self.bos_token_id = int(bos_token_id if bos_token_id is not None else self.BOS_TOKEN_ID)
            self.pad_token_id = int(pad_token_id if pad_token_id is not None else self.PAD_TOKEN_ID)

    @staticmethod
    def _resolve_special_id(hf_tok: Any, candidates: Sequence[str], *, default: int) -> int:
        for token in candidates:
            tid = hf_tok.token_to_id(token)
            if tid is not None:
                return int(tid)
        vocab_sz = int(hf_tok.get_vocab_size())
        return default if default < vocab_sz else max(0, vocab_sz - 1)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        """Encode `text` to token IDs without inserting implicit BOS/EOS boundary tokens."""
        if not text:
            return []
        if self._hf_tokenizer is not None:
            return list(self._hf_tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)
        return [self.BYTE_OFFSET + b for b in text.encode("utf-8")]

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        """Decode `token_ids` back into a UTF-8 string."""
        ids = [int(t) for t in token_ids]
        if not ids:
            return ""
        if self._hf_tokenizer is not None:
            return str(self._hf_tokenizer.decode(ids, skip_special_tokens=skip_special_tokens))
        byte_vals = [
            t - self.BYTE_OFFSET
            for t in ids
            if self.BYTE_OFFSET <= t < self.BYTE_OFFSET + 256
        ]
        return bytes(byte_vals).decode("utf-8", errors="replace")

    def format_chat_prompt(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        system: Any = None,
        tools: Sequence[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
    ) -> str:
        """Format chat messages into a prefix-stable Inkling 2 prompt string."""
        return format_chat_prompt(
            messages,
            system=system,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
        )

    def encode_chat_prompt(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        system: Any = None,
        tools: Sequence[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        """Format and encode chat messages in one step."""
        prompt = self.format_chat_prompt(
            messages,
            system=system,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
        )
        return self.encode(prompt, add_special_tokens=False)

    @staticmethod
    def parse_tool_calls(text: str) -> list[dict[str, Any]]:
        """Extract structured tool calls from assistant output."""
        return parse_tool_calls(text)


def build_synthetic_bpe_tokenizer(
    path: str | Path,
    *,
    vocab_size: int = 512,
    extra_corpus: Sequence[str] = (),
) -> Path:
    """Create a real, valid Rust `tokenizers.Tokenizer` ByteLevel BPE JSON file on disk.

    Includes the full ByteLevel byte alphabet (lossless UTF-8 round-trip for every input)
    plus Inkling 2's special chat/tool tokens and `use_regex=True` pre-tokenization so
    multi-turn chat prompts stay both byte-identical AND token-identical on shared prefixes.
    """
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers import decoders, models, pre_tokenizers, trainers

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tok = HFTokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=max(320, int(vocab_size)),
        min_frequency=1,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    base_corpus = [
        "You are Inkling 2 Small running on 4-chip TPU v5p-8 with Radix prefix caching.\n",
        "def solve(items: list[int]) -> int:\n    return sum(items)\n",
        '{"id": "call_1", "name": "bash", "input": {"command": "pytest -v"}}\n',
        "Hello world! Please inspect the repository and fix the failing unit test.\n",
        "OK[sess:t0:n128] Completed turn with cached prefix blocks.\n",
        "Anthropic /v1/messages and OpenAI /v1/chat/completions SSE streaming.\n",
    ]
    tok.train_from_iterator(base_corpus + list(extra_corpus), trainer=trainer)
    tok.save(str(out_path))
    return out_path


__all__ = [
    "Inkling2Tokenizer",
    "SPECIAL_TOKENS",
    "build_synthetic_bpe_tokenizer",
    "canonical_json",
    "extract_text_and_tool_calls",
    "format_chat_prompt",
    "parse_tool_calls",
]
