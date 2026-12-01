import base64
from concurrent.futures import ThreadPoolExecutor
import hmac
from pathlib import Path
import shutil
import struct

import pytest

from models.inkling2_small.serving import sse_anthropic_thinking_signature_codec as thinking

Codec = thinking.ThinkingBlockSignatureCodecV3
Summary = thinking.VerifiedThinkingTurnSummary
TEST_KEY = b"unit test key, not for production"


def test_signature_has_canonical_framing_and_supports_embedded_index():
    codec = Codec(secret_key=TEST_KEY, key_id="roll42")
    text = "Review café\nthen measure."
    model = "model-v3"
    signature = codec.sign_thinking(text, model_id=model, block_index=3)
    fields = (b"roll42", model.encode(), struct.pack(">Q", 3), text.encode())
    payload = b"tsig1\x00" + b"".join(struct.pack(">Q", len(part)) + part for part in fields)
    encoded = base64.urlsafe_b64encode(hmac.digest(TEST_KEY, payload, "sha256")).decode().rstrip("=")
    assert signature == f"tsig1.roll42.3.{encoded}"
    assert codec.verify_thinking(text, signature, model_id=model)
    assert codec.verify_thinking(text, signature, model_id=model, block_index=3)
    assert not codec.verify_thinking(text, signature, model_id=model, block_index=0)
    assert codec.stats() == {
        "signed_total": 1, "verified_ok": 2, "verified_failed": 1, "tampered_dropped": 0,
    }


def test_tampering_model_text_key_and_key_id_invalidates_the_signature():
    codec = Codec(secret_key=TEST_KEY)
    token = codec.sign_thinking("steps\ncontinue", model_id="model")
    assert not codec.verify_thinking("steps", token, model_id="model")
    assert not codec.verify_thinking("steps\r\ncontinue", token, model_id="model")
    assert not codec.verify_thinking("steps\ncontinue", token, model_id="other")
    assert not Codec(secret_key=b"other key").verify_thinking("steps\ncontinue", token, model_id="model")
    rotated = Codec(secret_key=TEST_KEY, key_id="v2")
    assert not rotated.verify_thinking("steps\ncontinue", token, model_id="model")
    assert not rotated.verify_thinking("steps\ncontinue", token.replace(".v1.", ".v2."), model_id="model")


@pytest.mark.parametrize("secret", [b"", ""])
def test_empty_keys_are_rejected(secret):
    with pytest.raises(ValueError):
        Codec(secret_key=secret)


@pytest.mark.parametrize("key_id", ["", "punct.1", "ép", "a" * 33, "has space"])
def test_key_id_is_a_short_ascii_identifier(key_id):
    with pytest.raises(ValueError):
        Codec(secret_key=TEST_KEY, key_id=key_id)


def test_string_keys_are_utf8_and_default_keys_are_ephemeral():
    text_codec = Codec(secret_key="clé")
    bytes_codec = Codec(secret_key="clé".encode())
    signed = text_codec.sign_thinking("think", model_id="model")
    assert bytes_codec.verify_thinking("think", signed, model_id="model")
    first, second = Codec(), Codec()
    token = first.sign_thinking("think", model_id="model")
    assert first.verify_thinking("think", token, model_id="model")
    assert not second.verify_thinking("think", token, model_id="model")


def test_malformed_signatures_fail_closed_without_raising():
    codec = Codec(secret_key=TEST_KEY)
    good = codec.sign_thinking("think", model_id="model", block_index=2)
    version, kid, ordinal, digest = good.split(".")
    corrupted = (
        "", "not-a-token", ".".join((version, kid, "02", digest)),
        ".".join((version, kid, "-2", digest)),
        ".".join((version, kid, "18446744073709551616", digest)),
        ".".join((version, kid, ordinal, digest[:-1] + "é")),
        ".".join((version, kid, ordinal, digest + "=")),
        good + ".tail", good[:-1], "x" * 100_000, None, 7,
    )
    assert all(not codec.verify_thinking("think", token, model_id="model") for token in corrupted)
    assert not codec.verify_thinking("\ud800", good, model_id="model")
    assert codec.stats()["verified_failed"] == len(corrupted) + 1


def test_attach_and_emit_signature_delta_without_mutating_the_original_block():
    codec = Codec(secret_key=TEST_KEY)
    block = {"type": "thinking", "thinking": "a", "annotations": {"list": []}}
    signed = codec.attach_signature_to_block(block, model_id="model", block_index=4)
    assert codec.verify_thinking("a", signed["signature"], model_id="model", block_index=4)
    assert "signature" not in block
    signed["annotations"]["list"].append("detached")
    assert block["annotations"]["list"] == []
    assert codec.format_sse_signature_delta(4, signed["signature"]) == {
        "type": "content_block_delta", "index": 4,
        "delta": {"type": "signature_delta", "signature": signed["signature"]},
    }
    with pytest.raises(ValueError):
        codec.attach_signature_to_block({"type": "text", "text": "no"}, model_id="model")


def test_audit_counts_thinking_only_in_assistant_history_and_drops_unverified():
    codec = Codec(secret_key=TEST_KEY)
    model = "model"
    valid = codec.attach_signature_to_block({"type": "thinking", "thinking": "trusted"}, model_id=model)
    changed = codec.attach_signature_to_block(
        {"type": "thinking", "thinking": "old"}, model_id=model, block_index=2,
    )
    changed["thinking"] = "untrusted edit"
    unsigned = {"type": "thinking", "thinking": "old unsigned"}
    redacted = {"type": "redacted_thinking", "data": "opaque"}
    text = {"type": "text", "text": "keep this"}
    messages = [
        {"role": "user", "content": [{"type": "thinking", "thinking": "not assistant"}]},
        {"role": "assistant", "content": [valid, unsigned, changed, redacted, text]},
    ]
    kept, summary = codec.audit_messages_thinking_blocks(messages, model_id=model)
    assert kept == messages
    assert summary == Summary(False, 1, 1, 1, 1)
    assert codec.stats()["tampered_dropped"] == 0

    clean, summary = codec.audit_messages_thinking_blocks(messages, model_id=model, drop_tampered_thinking=True)
    assert summary == Summary(False, 1, 1, 1, 1)
    assert clean[0] == messages[0]
    assert clean[1]["content"] == [valid, redacted, text]
    clean[1]["content"][2]["text"] = "changed returned copy"
    assert len(messages[1]["content"]) == 5
    assert text["text"] == "keep this"
    assert codec.stats()["tampered_dropped"] == 2


def test_audit_binds_to_wire_block_position_not_thinking_ordinal():
    codec = Codec(secret_key=TEST_KEY)
    model = "model"
    text = {"type": "text", "text": "first"}
    signed = codec.attach_signature_to_block(
        {"type": "thinking", "thinking": "second"}, model_id=model, block_index=1,
    )
    assert codec.audit_messages_thinking_blocks(
        [{"role": "assistant", "content": [text, signed]}], model_id=model,
    )[1] == Summary(True, 1, 0, 0, 0)
    clean, summary = codec.audit_messages_thinking_blocks(
        [{"role": "assistant", "content": [signed, text]}], model_id=model, drop_tampered_thinking=True
    )
    assert clean[0]["content"] == [text]
    assert summary == Summary(False, 0, 0, 1, 0)


def test_concurrent_sign_and_verify_count_every_attempt():
    codec = Codec(secret_key=TEST_KEY)

    def roundtrip(i):
        text = f"thinking {i}"
        signed = codec.sign_thinking(text, model_id="model", block_index=i)
        return codec.verify_thinking(text, signed, model_id="model") and not codec.verify_thinking(
            text + " edit", signed, model_id="model",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(roundtrip, range(80)))
    assert codec.stats() == {"signed_total": 80, "verified_ok": 80, "verified_failed": 80, "tampered_dropped": 0}


def test_cython_translates_signature_codec_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(thinking.__file__).name
    shutil.copyfile(thinking.__file__, source)
    cythonize(
        [Extension("_sse_anthropic_thinking_signature_codec_test", [str(source)])],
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
