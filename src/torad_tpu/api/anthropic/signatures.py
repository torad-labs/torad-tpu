"""Authenticate locally generated Anthropic-format thinking blocks.

The signature attests this model ID, content-block index, and exact UTF-8 text.
It is not an upstream Anthropic signature or authorization to reuse tokens:
the serving adapter still owns transcript matching and tenant isolation.
"""

from __future__ import annotations

from base64 import urlsafe_b64encode
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import hmac
from operator import index
import secrets
from struct import Struct
from threading import Lock
from typing import Any


_VERSION = "tsig1"
_DOMAIN = b"tsig1\x00"
_U64 = Struct(">Q")
_MAX_INDEX = (1 << 64) - 1
_DIGEST_LENGTH = 43  # Canonical unpadded base64url of a 32-byte digest.
_MAX_SIGNATURE_LENGTH = len(_VERSION) + 3 + 32 + 20 + _DIGEST_LENGTH


@dataclass(frozen=True)
class VerifiedThinkingTurnSummary:
    all_verified: bool
    verified_blocks: int
    unsigned_blocks: int
    tampered_blocks: int
    redacted_blocks: int


class ThinkingBlockSignatureCodecV3:
    """Sign one key ID. Pass a persistent secret to verify across restarts."""

    def __init__(self, *, secret_key: bytes | str | None = None, key_id: str = "v1") -> None:
        if not isinstance(key_id, str) or not 1 <= len(key_id) <= 32 or not key_id.isascii() or not key_id.isalnum():
            raise ValueError("key_id must have 1 to 32 ASCII alphanumeric characters")
        if secret_key is None:
            secret_key = secrets.token_bytes(32)
        elif isinstance(secret_key, str):
            secret_key = secret_key.encode("utf-8")
        elif not isinstance(secret_key, bytes):
            raise TypeError("secret_key must be bytes or str")
        if not secret_key:
            raise ValueError("secret_key must not be empty")

        self._key_id = key_id
        self._key_id_bytes = key_id.encode("ascii")
        self._secret_key = secret_key
        self._lock = Lock()
        self._counts = dict.fromkeys(("signed_total", "verified_ok", "verified_failed", "tampered_dropped"), 0)

    @property
    def key_id(self) -> str:
        return self._key_id

    def _digest(self, thinking_text: str, model_id: str, block_index: int) -> str:
        mac = hmac.new(self._secret_key, _DOMAIN, digestmod="sha256")
        fields = (
            self._key_id_bytes,
            model_id.encode("utf-8"),
            _U64.pack(block_index),
            thinking_text.encode("utf-8"),
        )
        for field in fields:
            mac.update(_U64.pack(len(field)))
            mac.update(field)
        return urlsafe_b64encode(mac.digest()).decode("ascii").rstrip("=")

    def sign_thinking(self, thinking_text: str, *, model_id: str, block_index: int = 0) -> str:
        """Authenticate length-prefixed fields and embed the authenticated block index."""
        if not isinstance(thinking_text, str) or not isinstance(model_id, str):
            raise TypeError("thinking_text and model_id must be strings")
        block_index = index(block_index)
        if not 0 <= block_index <= _MAX_INDEX:
            raise ValueError("block_index must be an unsigned 64-bit index")
        digest = self._digest(thinking_text, model_id, block_index)
        signature = f"{_VERSION}.{self._key_id}.{block_index}.{digest}"
        with self._lock:
            self._counts["signed_total"] += 1
        return signature

    def _verify(
        self, thinking_text: str, signature: str, model_id: str, block_index: int | None
    ) -> bool:
        if not isinstance(thinking_text, str) or not isinstance(model_id, str):
            return False
        if not isinstance(signature, str) or len(signature) > _MAX_SIGNATURE_LENGTH or not signature.isascii():
            return False
        parts = signature.split(".")
        if len(parts) != 4:
            return False
        version, key_id, ordinal, encoded = parts
        if (
            version != _VERSION or key_id != self._key_id or len(encoded) != _DIGEST_LENGTH
            or not ordinal.isdigit() or len(ordinal) > 20
        ):
            return False
        embedded = int(ordinal)
        if embedded > _MAX_INDEX or str(embedded) != ordinal:
            return False
        try:
            if block_index is not None and index(block_index) != embedded:
                return False
            expected = self._digest(thinking_text, model_id, embedded)
        except (TypeError, ValueError, OverflowError):
            return False
        # Comparing the canonical encoding also rejects padding and alternate spellings.
        return hmac.compare_digest(expected, encoded)

    def verify_thinking(
        self, thinking_text: str, signature: str, *, model_id: str, block_index: int | None = None
    ) -> bool:
        """Verify the embedded index, or require an exact caller-supplied position."""
        valid = self._verify(thinking_text, signature, model_id, block_index)
        with self._lock:
            self._counts["verified_ok" if valid else "verified_failed"] += 1
        return valid

    @staticmethod
    def format_sse_signature_delta(index: int, signature: str) -> dict[str, Any]:
        return {
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "signature_delta", "signature": signature},
        }

    def attach_signature_to_block(
        self, block: Mapping[str, Any], *, model_id: str, block_index: int = 0
    ) -> dict[str, Any]:
        if block.get("type") != "thinking":
            raise ValueError("expected a thinking block")
        result = deepcopy(dict(block))
        result["signature"] = self.sign_thinking(
            str(result.get("thinking") or ""), model_id=model_id, block_index=block_index
        )
        return result

    def audit_messages_thinking_blocks(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        model_id: str,
        drop_tampered_thinking: bool = False,
    ) -> tuple[list[dict[str, Any]], VerifiedThinkingTurnSummary]:
        """Audit original wire indices before optionally removing unverified thinking.

        Redacted blocks are opaque and counted separately. A filtered transcript
        is a prompt view, not a new signed wire history with reassigned indices.
        """
        verified = unsigned = tampered = redacted = 0
        clean = []
        for message in messages:
            detached = deepcopy(dict(message))
            content = detached.get("content")
            if detached.get("role") == "assistant" and isinstance(content, (list, tuple)):
                kept = []
                for block_index, block in enumerate(content):
                    kind = block.get("type") if isinstance(block, Mapping) else None
                    keep = True
                    if kind == "thinking":
                        signature = block.get("signature")
                        if signature is None or signature == "":
                            unsigned += 1
                            keep = False
                        elif self.verify_thinking(
                            block.get("thinking"), signature, model_id=model_id, block_index=block_index
                        ):
                            verified += 1
                        else:
                            tampered += 1
                            keep = False
                    elif kind == "redacted_thinking":
                        redacted += 1
                    if drop_tampered_thinking and keep:
                        kept.append(block)
                if drop_tampered_thinking:
                    detached["content"] = kept
            clean.append(detached)

        if drop_tampered_thinking and (unsigned or tampered):
            with self._lock:
                self._counts["tampered_dropped"] += unsigned + tampered
        return clean, VerifiedThinkingTurnSummary(
            all_verified=not (unsigned or tampered),
            verified_blocks=verified,
            unsigned_blocks=unsigned,
            tampered_blocks=tampered,
            redacted_blocks=redacted,
        )

    def stats(self) -> dict[str, int]:
        """Snapshot counters; tampered_dropped includes unsigned blocks removed."""
        with self._lock:
            return self._counts.copy()
