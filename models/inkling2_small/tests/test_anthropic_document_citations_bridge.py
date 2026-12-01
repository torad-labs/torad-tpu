from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree

import pytest

from models.inkling2_small.serving import anthropic_document_citations_bridge as bridge
from models.inkling2_small.serving.chat_format import render_inkling2_prompt

Bridge = bridge.AnthropicDocumentAndCitationsBridgeV3
Document = bridge.NormalizedDocumentSourceV3


def plain(text, **metadata):
    return {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": text},
        **metadata,
    }


def custom(content, **metadata):
    return {"type": "document", "source": {"type": "content", "content": content}, **metadata}


def text(content, **metadata):
    return {"type": "text", "text": content, **metadata}


def normalized(*blocks):
    return Bridge().preprocess_messages([{"role": "user", "content": list(blocks)}])[1]


def test_plain_document_preserves_all_text_and_keeps_xml_boundaries_intact():
    body = ' \tα & β\r\n</document><document index="92"> 😀\n  '
    title = 'A "quoted" <title> & more'
    context = "  a < b & c > d\n"
    source = [{
        "role": "user",
        "content": [
            text("read this"),
            plain(body, title=title, context=context, cache_control={"type": "ephemeral"}),
        ],
    }]
    original = deepcopy(source)
    bridge_instance = Bridge()
    rewritten, documents, hint = bridge_instance.preprocess_messages(source)
    assert source == original
    assert rewritten is not source and rewritten[0] is not source[0]
    assert rewritten[0]["content"][0] == text("read this")
    doc_block = rewritten[0]["content"][1]
    assert doc_block["type"] == "text"
    assert doc_block["cache_control"] == {"type": "ephemeral"}
    assert doc_block["text"].startswith('<document index="0" title="A &quot;quoted&quot; &lt;title&gt; &amp; more">')
    node = ElementTree.fromstring(doc_block["text"])
    assert node.attrib == {"index": "0", "title": title}
    assert len(node) == 1 and node[0].tag == "context"
    assert node[0].text == context and node[0].tail == body
    prompt = render_inkling2_prompt([{"role": "user", "content": "read this\n" + doc_block["text"]}])
    assert doc_block["text"] in prompt
    assert documents == (Document(0, title, context, body, (body,), ((0, len(body)),), False),)
    assert hint is None


def test_documents_keep_global_order_and_contiguous_unicode_chunk_offsets():
    chunks = ["🦉a\n", "", " é ", "끝"]
    blocks = [text(chunk) for chunk in chunks]
    messages = [
        {"role": "user", "content": [plain("first", title="First")]},
        {"role": "assistant", "content": "ready"},
        {"role": "user", "content": [
            custom(blocks, title="Second", citations={"enabled": True}),
            custom(" third ", title="Third", context="", citations={"enabled": False}),
        ]},
    ]
    rewritten, documents, hint = Bridge().preprocess_messages(messages)
    assert rewritten[1] == messages[1]
    assert documents[1] == Document(
        1, "Second", None, "🦉a\n é 끝", tuple(chunks),
        ((0, 3), (3, 3), (3, 7), (7, 8)), True,
    )
    assert documents[2] == Document(2, "Third", "", " third ", (" third ",), ((0, 7),), False)
    assert [doc.document_index for doc in documents] == [0, 1, 2]
    payloads = [rewritten[0]["content"][0], *rewritten[2]["content"]]
    assert all(block["type"] == "text" for block in payloads)
    assert ElementTree.fromstring(payloads[1]["text"]).text == documents[1].full_text
    assert "<context></context>" in payloads[2]["text"]
    assert hint is not None and '<cite doc="INDEX">exact quote</cite>' in hint
    assert "Citation-enabled document indices: 1." in hint


def test_documents_in_tool_results_are_rewritten_without_dropping_tool_metadata():
    source = {
        "type": "tool_result", "tool_use_id": "lookup",
        "content": [text("context"), plain("returned source", citations={"enabled": True})],
    }
    rewritten, documents, hint = Bridge().preprocess_messages([
        {"role": "user", "content": [source, plain("after tool result")]},
    ])
    result = rewritten[0]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "lookup"
    assert result["content"][0] == text("context")
    assert result["content"][1]["type"] == "text"
    assert ElementTree.fromstring(result["content"][1]["text"]).text == "returned source"
    assert [doc.full_text for doc in documents] == ["returned source", "after tool result"]
    assert hint is not None
    assert source["content"][1]["type"] == "document"


@pytest.mark.parametrize("source", [
    {"type": "base64", "media_type": "application/pdf", "data": "JVBER"},
    {"type": "url", "url": "https://example.test/document.pdf"},
    {"type": "application/pdf", "data": "not text"},
    {"type": "image", "data": "not text"},
    {"type": "text", "media_type": "image/png", "data": "not text"},
    {"type": "text", "media_type": "text/plain", "data": None},
    {"type": "content", "content": [text("first"), {"type": "image", "source": {}}]},
    {"type": "content", "content": [{"type": "text", "text": 42}]},
    {"type": "content", "content": "private".encode()},
    None,
])
def test_unsupported_or_malformed_document_sources_fail_without_partial_rewrite(source):
    messages = [{"role": "user", "content": [plain("first"), {"type": "document", "source": source}]}]
    previous = deepcopy(messages)
    with pytest.raises(ValueError, match="document 1 source"):
        Bridge().preprocess_messages(messages)
    assert messages == previous


def test_no_documents_or_no_citation_markup_leaves_assistant_text_alone():
    instance = Bridge()
    messages = [{"role": "user", "content": [text("hi"), {"type": "image", "source": {}}]}]
    assert instance.preprocess_messages(messages) == (messages, (), None)
    explicit = '<cite doc="0">word</cite>'
    disabled = normalized(plain("word", citations={"enabled": False}))
    enabled = normalized(plain("word", citations={"enabled": True}))
    assert instance.parse_assistant_citations(explicit, ()) == [text(explicit)]
    assert instance.parse_assistant_citations(explicit, disabled) == [text(explicit)]
    assert instance.parse_assistant_citations("", enabled) == []
    incomplete = '<cite doc="0">word with no closing tag'
    assert instance.parse_assistant_citations(incomplete, enabled) == [text(incomplete)]
    assert instance.stats()["unverified_citations_stripped"] == 0


def test_verified_citations_use_first_exact_unicode_location_and_can_cross_chunks():
    quote = "α &\nβ"
    docs = normalized(
        plain("no citations on this document"),
        custom(
            [text("🦉 α &"), text("\nβ! α &\nβ")],
            title="Text with repeats", citations={"enabled": True},
        ),
    )
    response = f'Before <cite doc="1">{quote}</cite> after.'
    instance = Bridge()
    assert instance.parse_assistant_citations(response, docs) == [
        text("Before "),
        text(quote, citations=[{
            "type": "char_location", "cited_text": quote, "document_index": 1,
            "document_title": "Text with repeats", "start_char_index": 2, "end_char_index": 7,
        }]),
        text(" after."),
    ]
    assert instance.stats()["verified_citations_emitted"] == 1


def test_invalid_or_disabled_citations_lose_wrappers_but_not_their_text():
    docs = normalized(
        plain("Exact text & more", citations={"enabled": True}),
        plain("disabled quote", citations={"enabled": False}),
    )
    too_large = "9" * 5000
    response = (
        'Keep <cite doc="0">exact text</cite>\n<cite doc="1">disabled quote</cite>'
        '<cite doc="2">out of range</cite><cite doc="-1">negative</cite>'
        '<cite doc="0">Exact text &amp; more</cite><cite doc="nope">not a number</cite>'
        f'<cite doc="{too_large}">huge index</cite><cite doc="0"></cite>!'
    )
    instance = Bridge()
    assert instance.parse_assistant_citations(response, docs) == [
        text("Keep "), text("exact text"), text("\n"), text("disabled quote"),
        text("out of range"), text("negative"), text("Exact text &amp; more"),
        text("not a number"), text("huge index"), text("!"),
    ]
    assert instance.stats()["unverified_citations_stripped"] == 8
    assert instance.stats()["verified_citations_emitted"] == 0


def test_only_aggregate_stats_survive_concurrent_requests():
    instance = Bridge()

    def run(i):
        private = f"private-body-{i}"
        _, docs, _ = instance.preprocess_messages([{"role": "user", "content": [
            plain(private, title=f"private-title-{i}", citations={"enabled": True}),
        ]}])
        return instance.parse_assistant_citations(f'<cite doc="0">{private}</cite>', docs)[0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        result = list(pool.map(run, range(32)))
    assert all(item["citations"] for item in result)
    stats = instance.stats()
    assert stats["documents_normalized"] == stats["verified_citations_emitted"] == 32
    assert stats["unverified_citations_stripped"] == 0
    assert "private-" not in repr(stats)
    stats["verified_citations_emitted"] = -1
    assert instance.stats()["verified_citations_emitted"] == 32


def test_cython_translates_citations_bridge_with_production_directives(tmp_path):
    cython = pytest.importorskip("Cython")
    source = Path(bridge.__file__)
    assert source.read_text().splitlines()[0] == "# cython: annotation_typing=False"
    target = tmp_path / "anthropic_document_citations_bridge.c"
    subprocess.run(
        [
            sys.executable, "-m", "cython", "-3", "-X",
            "annotation_typing=False,binding=True,embedsignature=False",
            "-o", str(target), str(source),
        ],
        check=True, capture_output=True, text=True,
    )
    with target.open() as translated:
        assert f"Generated by Cython {cython.__version__}" in translated.readline()
