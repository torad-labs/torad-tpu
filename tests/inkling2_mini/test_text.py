"""Exercise the prompt and response protocol without requiring a network."""

from io import StringIO
from types import SimpleNamespace

from tokenizers import Tokenizer, decoders, models

from torad_tpu.models.inkling2_mini import __main__ as cli
from torad_tpu.models.inkling2_mini.text import generate_text


def test_long_session_from_stdin_uses_checkpoint_with_shared_attention(monkeypatch, capsys):
    # Exercise the CLI, not inference. The input exceeds Linux's per-argument limit.
    history = "".join(f"File {i}: change {i * 7}\n" for i in range(80_000))
    monkeypatch.setattr("sys.stdin", StringIO(history))
    monkeypatch.setattr("sys.argv", ["mini", "-", "--shared-attention"])
    checkpoint = SimpleNamespace(config={}, index=SimpleNamespace(config={"eos_token_id": 7}), load=dict)
    monkeypatch.setattr(cli, "MiniCheckpoint", lambda source: checkpoint)
    monkeypatch.setattr(cli, "load_tokenizer", lambda checkpoint: None)
    monkeypatch.setattr(cli, "MiniModel", lambda config, weights, **options: options)

    def answer(model, tokenizer, prompt, **kwargs):
        assert prompt == history
        assert model["expert_mode"] == "checkpoint" and model["shared_attention"]
        return "Reviewed"

    monkeypatch.setattr(cli, "generate_text", answer)
    cli.main()
    assert capsys.readouterr().out == "Reviewed\n"


def test_chat_uses_effort_zero_and_returns_just_visible_text():
    prompt = ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
              "<|message_user|><|content_text|>Hi<|end_message|>")
    tokens = [
        prompt, "<|message_model|>", "<|content_thinking|>", "internal",
        "<|end_message|>", "<|content_text|>", "Hello", "<|content_model_end_sampling|>",
    ]
    tokenizer = Tokenizer(models.WordLevel({s: i for i, s in enumerate(tokens)}))
    tokenizer.add_special_tokens(["<|endoftext|>"])
    tokenizer.decoder = decoders.Fuse()
    tokenizer.add_special_tokens([tokens[i] for i in (1, 2, 7)])

    class Target:
        def generate(self, token_ids, *, max_new_tokens, eos_token_id):
            assert token_ids == [0]
            assert max_new_tokens == 20 and eos_token_id == 7
            yield from (1, 2, 3, 4, 1, 5, 6, 4, tokenizer.token_to_id("<|endoftext|>"))
            raise AssertionError("Decoder advanced beyond the release's second stop token")

    assert generate_text(Target(), tokenizer, "Hi", max_new_tokens=20, eos_token_id=7).strip() == "Hello"
