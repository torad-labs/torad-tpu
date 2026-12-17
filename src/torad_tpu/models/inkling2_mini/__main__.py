"""Run a single greedy Inkling 2 Mini text request."""

import argparse
import sys
from contextlib import redirect_stdout

from torad_tpu.models.inkling2_mini.inference import MiniModel
from torad_tpu.models.inkling2_mini.loader import OFFICIAL_SOURCE, MiniCheckpoint
from torad_tpu.models.inkling2_mini.text import generate_text, load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m torad_tpu.models.inkling2_mini", description=__doc__)
    parser.add_argument("prompt", help="Plain text for one user turn, or - to read stdin")
    parser.add_argument("--checkpoint", action="store_true", help="Use the checkpoint's expert activation recipe")
    parser.add_argument("--shared-attention", action="store_true",
                        help="Use Small's TPU attention with BF16 KV (implies --checkpoint)")
    parser.add_argument("--tp4", action="store_true",
                        help="Run 4-chip TP=4/EP=4 fused Mini engine sharing Small's Pallas kernels")
    parser.add_argument("--kv-mode", choices=("bf16", "int8"), default="bf16",
                        help="KV cache precision for --tp4 (default: bf16)")
    parser.add_argument("--source", default=OFFICIAL_SOURCE, help="Local snapshot or Hugging Face repo@revision")
    parser.add_argument("--max-new-tokens", type=int, default=384, help="Generation budget including reasoning and protocol tokens (default: 384)")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    prompt = sys.stdin.read() if args.prompt == "-" else args.prompt
    # Keep the shared loader's download progress out of the answer.
    with redirect_stdout(sys.stderr):
        checkpoint = MiniCheckpoint(args.source)
        tokenizer = load_tokenizer(checkpoint)
        if args.tp4:
            from torad_tpu.config.platform import ensure_v5p_libtpu_flags

            ensure_v5p_libtpu_flags()
            import jax
            import numpy as np
            from jax.sharding import Mesh

            from torad_tpu.models.inkling2_mini.tp4_engine import (
                MiniTP4Engine,
                MiniTP4ModelAdapter,
            )

            devices = jax.devices()
            if len(devices) < 4:
                parser.error(f"--tp4 requires 4 JAX devices, found {len(devices)}")
            mesh = Mesh(np.asarray(devices[:4]), ("tp",))
            weights = checkpoint.load_tp4(mesh)
            model = MiniTP4ModelAdapter(MiniTP4Engine(mesh, weights, max_slots=4, kv_mode=args.kv_mode))
        else:
            model = MiniModel(
                checkpoint.config, checkpoint.load(),
                expert_mode="checkpoint" if args.checkpoint or args.shared_attention else "transformers",
                shared_attention=args.shared_attention,
            )
    answer = generate_text(model, tokenizer, prompt, max_new_tokens=args.max_new_tokens,
                           eos_token_id=checkpoint.index.config["eos_token_id"])
    if not answer.strip():
        parser.exit(1, "Mini generated no visible text. Try a larger --max-new-tokens budget.\n")
    print(answer)


if __name__ == "__main__":
    main()
