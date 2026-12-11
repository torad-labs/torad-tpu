#!/usr/bin/env python3
"""Stream OpenAI `/v1/chat/completions` (`reasoning_content`, `content`, and `tool_calls`) from `torad-tpu-serve`."""

from __future__ import annotations

import argparse
import json
import os
import sys

import httpx


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8090"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "local-tpu"))
    ap.add_argument("--model", default="Inkling-2-Small")
    ap.add_argument(
        "--prompt",
        default="Check the current HBM usage on chip 0 using the get_tpu_telemetry tool, then summarize.",
    )
    args = ap.parse_args()

    url = args.base_url.rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"

    payload = {
        "model": args.model,
        "stream": True,
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": 512,
        "messages": [{"role": "user", "content": args.prompt}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_tpu_telemetry",
                    "description": "Read HBM3 usage and active KV pages for a TPU chip.",
                    "parameters": {
                        "type": "object",
                        "properties": {"chip_id": {"type": "integer", "description": "Chip index (0..3)"}},
                        "required": ["chip_id"],
                    },
                },
            }
        ],
    }

    headers = {"Authorization": f"Bearer {args.api_key}", "Content-Type": "application/json"}
    in_reasoning = False
    tool_calls: dict[int, dict[str, str]] = {}

    with httpx.Client(timeout=120.0) as client:
        with client.stream("POST", f"{url}/chat/completions", headers=headers, json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}

                rc = delta.get("reasoning_content")
                if rc:
                    if not in_reasoning:
                        sys.stdout.write("[thinking] ")
                        in_reasoning = True
                    sys.stdout.write(rc)
                    sys.stdout.flush()

                txt = delta.get("content")
                if txt:
                    if in_reasoning:
                        sys.stdout.write("\n\n[answer] ")
                        in_reasoning = False
                    sys.stdout.write(txt)
                    sys.stdout.flush()

                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    fn = tc.get("function") or {}
                    slot = tool_calls.setdefault(idx, {"name": "", "arguments": ""})
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]

    sys.stdout.write("\n")
    if tool_calls:
        print("\n[tool_calls]", json.dumps(list(tool_calls.values()), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
