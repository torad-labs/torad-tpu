#!/usr/bin/env python3
"""Stream Anthropic `/v1/messages` (`thinking` + `text`, with optional image or PDF attachment) from `torad-tpu-serve`."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path
import sys
from typing import Any

import httpx


def _build_file_block(path: Path) -> dict[str, Any]:
    raw_b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    mime, _ = mimetypes.guess_type(path.name)
    if path.suffix.lower() == ".pdf" or mime == "application/pdf":
        return {
            "type": "document",
            "source": {"type": "base64", "media_type": "application/pdf", "data": raw_b64},
        }
    media_type = mime if mime in ("image/png", "image/jpeg", "image/webp", "image/gif") else "image/png"
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": raw_b64},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default=os.environ.get("ANTHROPIC_BASE_URL", "http://127.0.0.1:8090"))
    ap.add_argument("--api-key", default=os.environ.get("ANTHROPIC_API_KEY", "local-tpu"))
    ap.add_argument("--model", default="Inkling-2-Small")
    ap.add_argument("--file", type=Path, default=None, help="Optional PNG/JPEG/WEBP image or PDF document")
    ap.add_argument("--prompt", default="Explain in two sentences why TPU v5p uses 2D/3D torus ICI links.")
    args = ap.parse_args()

    content: list[dict[str, Any]] = []
    if args.file is not None:
        content.append(_build_file_block(args.file))
    content.append({"type": "text", "text": args.prompt})

    payload = {
        "model": args.model,
        "max_tokens": 512,
        "temperature": 1.0,
        "top_p": 1.0,
        "stream": True,
        "thinking": {"type": "enabled", "budget_tokens": 256},
        "messages": [{"role": "user", "content": content}],
    }
    headers = {
        "x-api-key": args.api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }

    url = f"{args.base_url.rstrip('/')}/v1/messages"
    with httpx.Client(timeout=120.0) as client:
        with client.stream("POST", url, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                event = json.loads(line[6:])
                etype = event.get("type")
                if etype == "content_block_start":
                    btype = (event.get("content_block") or {}).get("type")
                    if btype == "thinking":
                        sys.stdout.write("[thinking] ")
                    elif btype == "text":
                        sys.stdout.write("\n[text] ")
                    sys.stdout.flush()
                elif etype == "content_block_delta":
                    delta = event.get("delta") or {}
                    txt = delta.get("thinking") or delta.get("text") or ""
                    if txt:
                        sys.stdout.write(txt)
                        sys.stdout.flush()

    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
