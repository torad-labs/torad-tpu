"""Portable checkpoint contracts against the actual serving caches."""

from pathlib import Path
import random
import shutil
import struct
from types import SimpleNamespace
import zlib

import pytest

from models.inkling2_small.serving import session_checkpoint_bundle as bundle_module
from models.inkling2_small.serving.compact_snapshot_and_autopin import AutoSystemPrefixDetectorV3
from models.inkling2_small.serving.repo_span_drafter import SharedRepoSpanCorpusV3
from models.inkling2_small.serving.session_checkpoint_bundle import (
    CrossUpgradeWarmStateBundleV3 as Bundle,
    WarmStateImportSummary,
)
from models.inkling2_small.serving.turn_continuity import TurnTranscriptTokenCache


def _learn_pin(detector, text, ids, occurrences=1):
    messages = [{"role": "system", "content": text}]
    for _ in range(occurrences):
        candidate = detector.observe(messages, prompt_tokens=ids, prefix_token_len=len(ids))
    # The detector returns a candidate only on the observation that marks it.
    return messages, candidate


@pytest.mark.parametrize("compress", [False, True])
def test_upgrade_restores_exact_turn_splices_pins_and_tenant_drafts(compress):
    pins = AutoSystemPrefixDetectorV3(min_prefix_tokens=1, min_occurrences=1)
    pin_ids = (701, 702, 703)
    system, pin = _learn_pin(pins, "SYNTHETIC_SYSTEM_PROMPT_PRIVATE", pin_ids)
    user = {"role": "user", "content": "SYNTHETIC_TRANSCRIPT_PRIVATE"}
    assistant = {"role": "assistant", "content": "the response"}
    turns = TurnTranscriptTokenCache()
    turns.record_completed_turn(system + [user], assistant, (21, 49), (121, 9), 199)
    expected_turn = [21, 49, 121, 9, 199]
    repo = SharedRepoSpanCorpusV3(chunk_size=16, overlap=4)
    repo.ingest_tokens("repo-a", list(range(1000, 1016)))
    repo.ingest_tokens("repo-b", list(range(1010, 1014)) + list(range(2020, 2027)))
    secret = b"SYNTHETIC_SIGNING_KEY"

    raw = Bundle.export_bytes(
        auto_pin_detector=pins, turn_token_cache=turns, repo_span_corpus=repo,
        hmac_secret=secret, compress=compress,
    )
    assert raw.startswith(b"TWSTB3\x00\x01")
    assert b"SYNTHETIC_SYSTEM_PROMPT_PRIVATE" not in raw
    assert b"SYNTHETIC_TRANSCRIPT_PRIVATE" not in raw
    assert secret not in raw

    fresh_pins = AutoSystemPrefixDetectorV3(min_prefix_tokens=1, min_occurrences=1)
    fresh_turns = TurnTranscriptTokenCache()
    fresh_repo = SharedRepoSpanCorpusV3(chunk_size=16, overlap=4)
    summary = Bundle.import_bytes(
        raw, auto_pin_detector=fresh_pins, turn_token_cache=fresh_turns,
        repo_span_corpus=fresh_repo, hmac_secret=secret,
    )
    assert summary == WarmStateImportSummary(1, 2, 2, 37, ((pin.name, pin_ids),))
    assert fresh_pins.occurrences[pin.prefix_hash] == 1
    assert fresh_pins.pinned == {pin.prefix_hash}
    assert fresh_pins.observe(system, prompt_tokens=pin_ids, prefix_token_len=len(pin_ids)) is None

    transcript = system + [user, assistant]
    assert fresh_turns.encode_with_continuity(None, transcript) == expected_turn

    class SuffixTokenizer:
        def encode(self, text, *, add_special_tokens):
            assert "follow-up" in text
            assert user["content"] not in text
            return SimpleNamespace(ids=[831, 832])

    extended = transcript + [{"role": "user", "content": "follow-up"}]
    assert fresh_turns.encode_with_continuity(SuffixTokenizer(), extended) == expected_turn + [831, 832]
    context = list(range(1010, 1014))
    assert list(fresh_repo.propose_continuation("repo-a", context, draft_k=2).tokens) == [1014, 1015]
    assert list(fresh_repo.propose_continuation("repo-b", context, draft_k=2).tokens) == [2020, 2021]
    assert fresh_repo.propose_continuation("unrelated", context, draft_k=2).valid_len == 0


def test_pin_export_ranks_occurrences_then_length_and_omits_length_only_observations():
    detector = AutoSystemPrefixDetectorV3(min_prefix_tokens=1, min_occurrences=1)
    _, longest = _learn_pin(detector, "long", (4, 9, 5, 3))
    _, popular = _learn_pin(detector, "popular", (10, 11))
    _, short = _learn_pin(detector, "short", (3,))
    detector.observe([{"role": "system", "content": "popular"}], prompt_tokens=(10, 11), prefix_token_len=2)
    detector.observe([{"role": "system", "content": "length-only"}], prompt_tokens=100)
    raw = Bundle.export_bytes(auto_pin_detector=detector, max_pins=2)
    assert Bundle.import_bytes(raw).replay_pin_queue == (
        (popular.name, popular.token_ids), (longest.name, longest.token_ids),
    )
    raw = Bundle.export_bytes(auto_pin_detector=detector)
    assert [name for name, _ in Bundle.import_bytes(raw).replay_pin_queue] == [
        popular.name, longest.name, short.name,
    ]


def test_export_uses_recent_live_entries_and_preserves_span_at_capacity():
    now = [0.0]
    turns = TurnTranscriptTokenCache(ttl_s=5, clock=lambda: now[0])
    turns.record_prefix_tokens(b"a" * 16, (10,))
    now[0] = 6.0
    turns.record_prefix_tokens(b"b" * 16, (20,))
    turns.record_prefix_tokens(b"c" * 16, (30,))
    repo = SharedRepoSpanCorpusV3(chunk_size=16, overlap=6)
    repo.ingest_tokens("repo", list(range(1000, 1028)))
    # Touch the first full chunk, making it the newest span despite its position.
    assert repo.propose_continuation("repo", list(range(1000, 1004))).valid_len > 0
    dest = SharedRepoSpanCorpusV3(chunk_size=16, overlap=6, max_chunks_per_tenant=1)
    raw = Bundle.export_bytes(
        turn_token_cache=turns, repo_span_corpus=repo, max_turn_entries=1,
        max_spans_per_tenant=1,
    )
    restored = TurnTranscriptTokenCache()
    summary = Bundle.import_bytes(raw, turn_token_cache=restored, repo_span_corpus=dest)
    assert summary == WarmStateImportSummary(0, 1, 1, 17, ())
    assert list(restored._entries) == [b"c" * 16]
    assert dest.stats()["total_chunks"] == 1
    assert dest.propose_continuation("repo", list(range(1000, 1004))).valid_len > 0
    assert dest.propose_continuation("repo", list(range(1020, 1024))).valid_len == 0
    now[0] = 12.0
    raw = Bundle.export_bytes(turn_token_cache=turns)
    assert Bundle.import_bytes(raw, turn_token_cache=restored).turn_entries_restored == 0


def test_mismatched_or_missing_hmac_is_rejected():
    signed = Bundle.export_bytes(hmac_secret=b"right")
    unsigned = Bundle.export_bytes()
    tampered = bytearray(signed)
    tampered[-33] ^= 1
    for raw, secret in (
        (signed, b"wrong"), (signed, None), (unsigned, b"right"),
        (bytes(tampered), b"right"),
    ):
        with pytest.raises(PermissionError):
            Bundle.import_bytes(raw, hmac_secret=secret)


# The fixed-width big-endian frame has magic, flags, body length, and body CRC.
_FRAME = struct.Struct(">8sBQI")


@pytest.mark.parametrize("compress", [False, True])
def test_import_checks_size_and_complete_frame(compress):
    turns = TurnTranscriptTokenCache()
    turns.record_prefix_tokens(b"a" * 16, (42,) * 4096)
    raw = Bundle.export_bytes(turn_token_cache=turns, compress=compress)
    _, _, size, _ = _FRAME.unpack_from(raw)
    assert Bundle.import_bytes(raw, max_uncompressed_bytes=size).replay_pin_queue == ()
    with pytest.raises(ValueError, match="size|limit"):
        Bundle.import_bytes(raw, max_uncompressed_bytes=size - 1)
    for invalid in (b"BADMAGIC" + raw[8:], raw[:-1], raw + b"extra"):
        with pytest.raises(ValueError):
            Bundle.import_bytes(invalid)
    if compress:
        # A false declaration must not allow inflation past the declared size.
        magic, flags, _, crc = _FRAME.unpack_from(raw)
        invalid = _FRAME.pack(magic, flags, 500, crc) + raw[_FRAME.size:]
        with pytest.raises(ValueError):
            Bundle.import_bytes(invalid, max_uncompressed_bytes=500)


def test_crc_and_token_bounds_are_checked_before_touching_targets():
    turns = TurnTranscriptTokenCache()
    turns.record_prefix_tokens(b"a" * 16, (100,))
    turns.record_prefix_tokens(b"b" * 16, (200,))
    raw = Bundle.export_bytes(turn_token_cache=turns, compress=False)
    magic, flags, size, _ = _FRAME.unpack_from(raw)

    for bad_value in (2**31, 2**32 - 1):
        body = raw[_FRAME.size:-4] + struct.pack(">I", bad_value)
        invalid = _FRAME.pack(magic, flags, size, zlib.crc32(body)) + body
        target = TurnTranscriptTokenCache()
        with pytest.raises(ValueError, match="token"):
            Bundle.import_bytes(invalid, turn_token_cache=target)
        assert target.stats()["entries"] == 0

    damaged = raw[:-1] + bytes([raw[-1] ^ 1])
    with pytest.raises(ValueError, match="CRC"):
        Bundle.import_bytes(damaged)
    for bad_token in (-1, 2**31):
        turns.record_prefix_tokens(b"b" * 16, (bad_token,))
        with pytest.raises(ValueError, match="token"):
            Bundle.export_bytes(turn_token_cache=turns)


def test_token_ids_round_trip_over_full_31_bit_range():
    rng = random.Random(0)
    samples = [
        (0, 2**31 - 1, *(rng.randrange(2**31) for _ in range(n)))
        for n in range(10)
    ]
    source = TurnTranscriptTokenCache()
    for i, tokens in enumerate(samples):
        source.record_prefix_tokens(i.to_bytes(16, "big"), tokens)
    for compress in (False, True):
        raw = Bundle.export_bytes(turn_token_cache=source, compress=compress)
        target = TurnTranscriptTokenCache()
        summary = Bundle.import_bytes(raw, turn_token_cache=target)
        assert summary.total_tokens_restored == sum(map(len, samples))
        assert [tuple(tokens.tolist()) for tokens, _ in target._entries.values()] == samples
        assert raw == Bundle.export_bytes(turn_token_cache=target, compress=compress)


def test_save_atomically_replaces_file_and_load_checks_policy(tmp_path, monkeypatch):
    path = tmp_path / "warm-state.bin"
    Bundle.save_file(str(path), hmac_secret=b"old")
    old = path.read_bytes()

    def fail_replace(*args):
        raise OSError("replace failed")

    with monkeypatch.context() as patch:
        patch.setattr(bundle_module.os, "replace", fail_replace)
        with pytest.raises(OSError, match="replace failed"):
            Bundle.save_file(path, hmac_secret=b"new")

    assert path.read_bytes() == old
    assert list(tmp_path.iterdir()) == [path]
    Bundle.save_file(path, hmac_secret=b"new")
    assert Bundle.load_file(path, hmac_secret=b"new") == WarmStateImportSummary(0, 0, 0, 0, ())
    with pytest.raises(PermissionError):
        Bundle.load_file(path, hmac_secret=b"old")


def test_translates_with_project_cython_directives(tmp_path):
    pytest.importorskip("Cython", minversion="3.3.2")
    pytest.importorskip("setuptools")
    from Cython.Build import cythonize

    source = tmp_path / Path(bundle_module.__file__).name
    shutil.copyfile(bundle_module.__file__, source)
    cythonize(
        [str(source)],
        compiler_directives={
            "language_level": "3",
            "annotation_typing": False,
            "binding": True,
            "embedsignature": False,
        },
        nthreads=1,
        quiet=True,
    )
    assert source.with_suffix(".c").stat().st_size > 0
