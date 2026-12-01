"""Decode split UTF-8 pieces and repair surrogate units before SSE serialization."""

from __future__ import annotations

import codecs
import re
from dataclasses import dataclass


_UTF8_DECODER = codecs.getincrementaldecoder("utf-8")
_REPLACEMENT = "�"
_REPLACEMENT_BYTES = b"\xef\xbf\xbd"
_SURROGATES = re.compile(r"[\ud800-\udbff][\udc00-\udfff]|[\ud800-\udfff]")


@dataclass(frozen=True)
class UTF8StreamChunkResult:
    text: str
    pending_utf8_bytes: int
    pending_high_surrogate: bool
    repaired_surrogate_pairs: int
    replaced_malformed_units: int


def _heal(
    text: str,
    high: str,
    *,
    final: bool,
    decoded_bytes: bool = False,
) -> tuple[str, str, int, int]:
    if not high and (decoded_bytes or text.isascii() or _SURROGATES.search(text) is None):
        return text, "", 0, 0

    text = high + text if high else text
    held_high = ""
    if not final and text and 0xD800 <= ord(text[-1]) <= 0xDBFF:
        held_high, text = text[-1], text[:-1]

    pairs = malformed = 0

    def repair(match: re.Match[str]) -> str:
        nonlocal pairs, malformed
        units = match[0]
        if len(units) == 2:
            pairs += 1
            return chr(0x10000 + ((ord(units[0]) - 0xD800) << 10) + (ord(units[1]) - 0xDC00))
        malformed += 1
        return _REPLACEMENT

    repaired = _SURROGATES.sub(repair, text)
    return repaired, held_high, pairs, malformed


class StreamingUTF8AndSurrogateHealerV3:
    """Keep incomplete byte and surrogate state for one stream.

    Byte input is strict UTF-8 with replacement on errors: an encoded surrogate
    is invalid, not a source of UTF-16 units. Text pushes don't consume pending
    bytes; the shared surrogate state sees each chunk when it becomes text.
    """

    def __init__(self) -> None:
        self._decoder = _UTF8_DECODER(errors="replace")
        self._pending_bytes = b""
        self._pending_high = ""

    def _result(
        self, text: str, *, final: bool = False, decoded_bytes: bool = False, malformed_bytes: int = 0
    ) -> UTF8StreamChunkResult:
        output, self._pending_high, pairs, malformed_text = _heal(
            text, self._pending_high, final=final, decoded_bytes=decoded_bytes
        )
        return UTF8StreamChunkResult(
            output, len(self._pending_bytes), bool(self._pending_high),
            pairs, malformed_bytes + malformed_text,
        )

    def _decode(self, raw: bytes, *, final: bool = False) -> UTF8StreamChunkResult:
        before = self._pending_bytes
        text = self._decoder.decode(raw, final=final)
        self._pending_bytes = self._decoder.getstate()[0]
        malformed = text.count(_REPLACEMENT)
        if malformed:
            # EF starts a new scalar, so any complete EF BF BD in the input
            # survives as a genuine U+FFFD, even after a malformed byte prefix.
            # A pending incomplete suffix cannot contain that full spelling.
            malformed -= (before + raw).count(_REPLACEMENT_BYTES)
        return self._result(text, final=final, decoded_bytes=True, malformed_bytes=malformed)

    def push_bytes(self, raw_bytes: bytes | bytearray | memoryview) -> UTF8StreamChunkResult:
        if not isinstance(raw_bytes, (bytes, bytearray, memoryview)):
            raise TypeError("raw_bytes must be bytes, bytearray, or memoryview")
        return self._decode(bytes(raw_bytes))

    def push_text(self, text_delta: str) -> UTF8StreamChunkResult:
        if not isinstance(text_delta, str):
            raise TypeError("text_delta must be str")
        return self._result(text_delta)

    def flush_final(self) -> UTF8StreamChunkResult:
        """Replace a pending byte prefix and/or high surrogate, then reset."""
        return self._decode(b"", final=True)


def sanitize_utf8_text_strict(text: str) -> str:
    """Return scalar text, joining paired surrogates and replacing isolated ones."""
    if not isinstance(text, str):
        raise TypeError("text must be str")
    output, _, _, _ = _heal(text, "", final=True)
    return output
