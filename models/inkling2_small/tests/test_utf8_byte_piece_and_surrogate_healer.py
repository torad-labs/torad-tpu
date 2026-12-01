import codecs
import json
from pathlib import Path
import random
import shutil

import pytest

from models.inkling2_small.serving import utf8_byte_piece_and_surrogate_healer as utf8

Healer = utf8.StreamingUTF8AndSurrogateHealerV3
Chunk = utf8.UTF8StreamChunkResult


@pytest.mark.parametrize("char", ["😀", "終", "⌛", "é"])
def test_byte_at_a_time_holds_incomplete_scalar_without_replacing_it(char):
    decoder = Healer()
    raw = char.encode()
    for i, piece in enumerate(raw):
        expected = Chunk("", i + 1, False, 0, 0) if i < len(raw) - 1 else Chunk(char, 0, False, 0, 0)
        assert decoder.push_bytes(bytes([piece])) == expected
    assert decoder.flush_final() == Chunk("", 0, False, 0, 0)


def test_bytes_like_chunks_release_only_complete_characters():
    decoder = Healer()
    assert decoder.push_bytes(bytearray(b"left\xf0\x9f")) == Chunk("left", 2, False, 0, 0)
    assert decoder.push_bytes(memoryview(b"\x98\x80right\xe7")) == Chunk("😀right", 1, False, 0, 0)
    assert decoder.push_bytes(memoryview(b"\xb5\x82")) == Chunk("終", 0, False, 0, 0)


def test_malformed_utf8_counts_replacements_not_valid_replacement_characters():
    decoder = Healer()
    assert decoder.push_bytes(b"\xff\xc0\xaf\xef") == Chunk("�" * 3, 1, False, 0, 3)
    assert decoder.push_bytes(b"\xbf\xbd") == Chunk("�", 0, False, 0, 0)
    assert decoder.push_bytes(b"\xe2\x82") == Chunk("", 2, False, 0, 0)
    assert decoder.push_bytes(b"A") == Chunk("�A", 0, False, 0, 1)


def test_surrogate_pairs_join_across_text_chunks_and_empty_decodes():
    decoder = Healer()
    assert decoder.push_text("before \ud83d") == Chunk("before ", 0, True, 0, 0)
    assert decoder.push_bytes(b"") == Chunk("", 0, True, 0, 0)
    assert decoder.push_text("") == Chunk("", 0, True, 0, 0)
    units = chr(0xDE00) + " then " + chr(0xD834) + chr(0xDD1E)
    assert decoder.push_text(units) == Chunk("😀 then 𝄞", 0, False, 2, 0)
    assert decoder.flush_final() == Chunk("", 0, False, 0, 0)


def test_isolated_surrogates_are_counted_and_a_trailing_high_is_delayed():
    decoder = Healer()
    assert decoder.push_text("\udc00A\ud800B\udbff") == Chunk("�A�B", 0, True, 0, 2)
    units = "".join(map(chr, (0xD800, 0xDC00, 0xDBFF, 0xDFFF)))
    assert decoder.push_text(units) == Chunk(
        "�" + chr(0x10000) + chr(0x10FFFF), 0, False, 2, 1
    )


def test_utf8_never_accepts_surrogate_encodings_and_a_scalar_breaks_a_pending_high():
    decoder = Healer()
    assert decoder.push_text("\ud800") == Chunk("", 0, True, 0, 0)
    assert decoder.push_bytes(b"\xed\xb0\x80Z") == Chunk("�" * 4 + "Z", 0, False, 0, 4)


def test_text_push_reports_pending_bytes_without_consuming_them():
    decoder = Healer()
    assert decoder.push_bytes(b"\xf0\x9f") == Chunk("", 2, False, 0, 0)
    text = "already decoded café"
    output = decoder.push_text(text)
    assert output == Chunk(text, 2, False, 0, 0)
    assert output.text is text
    assert decoder.push_bytes(b"\x98\x80") == Chunk("😀", 0, False, 0, 0)


def test_flush_replaces_both_pending_units_and_resets_state():
    decoder = Healer()
    assert decoder.push_text("\ud800") == Chunk("", 0, True, 0, 0)
    assert decoder.push_bytes(b"\xe2\x82") == Chunk("", 2, True, 0, 0)
    assert decoder.flush_final() == Chunk("��", 0, False, 0, 2)
    assert decoder.flush_final() == Chunk("", 0, False, 0, 0)
    assert decoder.push_text("new\ud83d") == Chunk("new", 0, True, 0, 0)
    assert decoder.flush_final() == Chunk("�", 0, False, 0, 1)
    assert decoder.push_text("new byte stream") == Chunk("new byte stream", 0, False, 0, 0)


def test_strict_sanitizer_preserves_scalars_pairs_and_literal_escape_syntax():
    raw = "🧪" + chr(0xD83D) + chr(0xDE00) + "\udfff\ud800" + r"\uD800" + "\udbff"
    sanitized = utf8.sanitize_utf8_text_strict(raw)
    assert sanitized == "🧪😀��" + r"\uD800" + "�"
    assert json.loads(json.dumps({"delta": sanitized}, ensure_ascii=False).encode()) == {"delta": sanitized}
    valid = "no artifacts 日本語"
    assert utf8.sanitize_utf8_text_strict(valid) is valid


def test_mixed_valid_and_invalid_byte_streams_match_reference_error_handler():
    rng = random.Random(82)
    errors = []

    def record_error(exc):
        errors.append((exc.start, exc.end))
        return "�", exc.end

    codecs.register_error("test_w22_count_utf8_errors", record_error)
    atoms = (b"A", "�".encode(), "😀".encode(), b"\xff", b"\xe2\x82", b"\xbd")
    for _ in range(80):
        raw = b"".join(rng.choices(atoms, k=15)) + rng.randbytes(15)
        ref = codecs.getincrementaldecoder("utf-8")(errors="test_w22_count_utf8_errors")
        decoder = Healer()
        offset = 0
        while offset < len(raw):
            end = offset + rng.randrange(1, 7)
            chunk = raw[offset:end]
            errors.clear()
            expected = ref.decode(chunk)
            actual = decoder.push_bytes(chunk)
            assert actual == Chunk(expected, len(ref.getstate()[0]), False, 0, len(errors))
            actual.text.encode("utf-8")
            offset = end
        errors.clear()
        expected = ref.decode(b"", final=True)
        assert decoder.flush_final() == Chunk(expected, 0, False, 0, len(errors))


def test_cython_translates_unicode_healer_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(utf8.__file__).name
    shutil.copyfile(utf8.__file__, source)
    cythonize(
        [Extension("_utf8_byte_piece_and_surrogate_healer_test", [str(source)])],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    with source.with_suffix(".c").open() as translated:
        assert f"Generated by Cython {cython.__version__}" in translated.readline()
