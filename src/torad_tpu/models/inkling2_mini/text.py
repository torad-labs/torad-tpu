"""Plain-text requests using the official Mini tokenizer and Inkling 2 chat protocol."""

from tokenizers import Tokenizer

from torad_tpu.models.inkling2_mini.inference import MiniModel
from torad_tpu.models.inkling2_mini.loader import MiniCheckpoint
from torad_tpu.models.inkling2_small.loader.safetensors_stream_loader import _read_src_bytes
from torad_tpu.models.inkling2_small.chat import (
    ENDOFTEXT,
    Inkling2StreamParser,
    render_inkling2_prompt,
)


def load_tokenizer(checkpoint: MiniCheckpoint) -> Tokenizer:
    source = checkpoint.index
    data = _read_src_bytes(source.base_source, source.is_url, "tokenizer.json")
    return Tokenizer.from_str(data.decode("utf-8"))


def generate_text(
    model: MiniModel,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    max_new_tokens: int,
    eos_token_id: int,
) -> str:
    rendered = render_inkling2_prompt([{"role": "user", "content": prompt}], reasoning_effort="none")
    ids = tokenizer.encode(rendered, add_special_tokens=False).ids
    end_of_text = tokenizer.token_to_id(ENDOFTEXT)
    output = []
    for token in model.generate(ids, max_new_tokens=max_new_tokens, eos_token_id=eos_token_id):
        if token == end_of_text:
            break
        output.append(token)
    parser = Inkling2StreamParser()
    delta = parser.feed(tokenizer.decode(output, skip_special_tokens=False))
    return delta.content_delta + parser.flush().content_delta
