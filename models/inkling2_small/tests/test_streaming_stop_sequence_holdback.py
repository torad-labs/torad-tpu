import codecs
from pathlib import Path
import random
import shutil

import pytest

from models.inkling2_small.serving import streaming_stop_sequence_holdback as stop

Holdback = stop.StreamingStopSequenceHoldbackV3
Result = stop.StopHoldbackResult


def test_unconfigured_filter_returns_the_original_chunk_without_holdback():
    chunk = "".join(("normal", " response"))
    filt = Holdback(["", ""])
    result = filt.push(chunk)
    assert result == Result(chunk, False, None, 0)
    assert result.safe_to_emit is chunk
    assert filt.flush_final() == Result("", False, None, 0)


@pytest.mark.parametrize("invalid", [None, 7, b"abc"])
def test_stop_configuration_rejects_non_strings(invalid):
    with pytest.raises(TypeError):
        Holdback(["valid", invalid])


def test_character_by_character_split_never_emits_the_partial_stop():
    marker = "\nObservation:"
    filt = Holdback(["", marker, marker])
    results = [filt.push(char) for char in "answer" + marker + "discarded"]
    assert "".join(result.safe_to_emit for result in results) == "answer"
    assert [result.held_back_len for result in results[6 : 6 + len(marker) - 1]] == list(range(1, len(marker)))
    assert results[6 + len(marker) - 1] == Result("", True, marker, 0)
    assert all(result == Result("", True, marker, 0) for result in results[6 + len(marker) :])
    assert filt.flush_final() == Result("", True, marker, 0)


def test_overlap_keeps_only_the_suffix_that_can_still_match():
    filt = Holdback(["ababac"])
    assert filt.push("safe ababa") == Result("safe ", False, None, 5)
    assert filt.push("b") == Result("ab", False, None, 4)
    assert filt.push("ac ignored") == Result("", True, "ababac", 0)


def test_false_alarm_is_released_without_waiting_for_more_text():
    filt = Holdback(["STOP", "STORY"])
    assert filt.push("abcSTO") == Result("abc", False, None, 3)
    assert filt.push("") == Result("", False, None, 3)
    assert filt.push("ne") == Result("STOne", False, None, 0)
    assert filt.push("ordinary.") == Result("ordinary.", False, None, 0)


@pytest.mark.parametrize("markers", [("END", "END_ALL"), ("END_ALL", "END")])
def test_same_start_prefers_longest_only_if_it_is_already_complete(markers):
    whole = Holdback(markers)
    assert whole.push("before END_ALL after") == Result("before ", True, "END_ALL", 0)

    split = Holdback(markers)
    assert split.push("before EN") == Result("before ", False, None, 2)
    assert split.push("D") == Result("", True, "END", 0)
    assert split.push("_ALL") == Result("", True, "END", 0)


def test_earliest_start_wins_even_if_a_later_match_completes_first():
    filt = Holdback(["bc", "abcde"])
    assert filt.push("aabcde") == Result("a", True, "abcde", 0)
    separate = Holdback(["bc", "abcde"])
    assert separate.push("aabc") == Result("aa", True, "bc", 0)
    assert separate.push("de") == Result("", True, "bc", 0)


def test_unicode_stops_after_multibyte_bpe_fragments_are_decoded():
    filt = Holdback(["🛑終わり", "🏁終"])
    decoder = codecs.getincrementaldecoder("utf-8")()
    data = "こんにちは🛑終わり不要".encode("utf-8")
    emitted = []
    for byte in data:
        result = filt.push(decoder.decode(bytes([byte]), final=False))
        emitted.append(result.safe_to_emit)
    assert "".join(emitted) == "こんにちは"
    assert result == Result("", True, "🛑終わり", 0)


def test_final_flush_releases_unmatched_prefix_at_eos_exactly_once():
    filt = Holdback(["</function_results>"])
    assert filt.push("reply</func") == Result("reply", False, None, 6)
    assert filt.flush_final() == Result("</func", False, None, 0)
    assert filt.flush_final() == Result("", False, None, 0)
    assert filt.push("ignored after EOS") == Result("", False, None, 0)


def test_suffix_filter_matches_reference_over_generated_stops_and_chunkings():
    rng = random.Random(77)
    alphabet = "ab😀終"
    for _ in range(180):
        markers = tuple(
            "".join(rng.choices(alphabet, k=rng.randrange(1, 8))) for _ in range(rng.randrange(1, 6))
        )
        text = "".join(rng.choices(alphabet, k=rng.randrange(1, 70)))
        filt = Holdback(markers)
        held = ""
        winner = None
        offset = 0
        while offset < len(text):
            end = offset + rng.randrange(1, 8)
            chunk, offset = text[offset:end], end
            result = filt.push(chunk)
            if winner is not None:
                assert result == Result("", True, winner, 0)
                continue
            combined = held + chunk
            matches = [(combined.find(mark), -len(mark), mark) for mark in markers if mark in combined]
            if matches:
                pos, _, winner = min(matches)
                assert result == Result(combined[:pos], True, winner, 0)
                held = ""
            else:
                hold = max((
                    length for mark in markers for length in range(1, min(len(mark), len(combined) + 1))
                    if combined.endswith(mark[:length])
                ), default=0)
                safe = combined[:len(combined) - hold]
                held = combined[len(combined) - hold:]
                assert result == Result(safe, False, None, hold)
        assert filt.flush_final() == Result(held, winner is not None, winner, 0)


def test_long_stop_prefix_survives_many_single_character_pushes():
    marker = "x" * 4096 + "y"
    filt = Holdback([marker])
    for i in range(4096):
        assert filt.push("x") == Result("", False, None, i + 1)
    assert filt.push("y extra") == Result("", True, marker, 0)


def test_cython_translates_stop_filter_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    from Cython.Build import cythonize
    from setuptools import Extension

    source = tmp_path / Path(stop.__file__).name
    shutil.copyfile(stop.__file__, source)
    cythonize(
        [Extension("_streaming_stop_sequence_holdback_test", [str(source)])],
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
