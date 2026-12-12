#!/usr/bin/env python3
"""CLI to stream-quantize Inkling 2 Small Safetensors to 4-chip TPU v5p-8 W4A8 (`torad-tpu-sharded-v1`)
and optionally mirror across regional GCS buckets via zero-egress `rewriteTo`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from torad_tpu.models.inkling2_small.loader.gguf_stream_loader import TUNED_DSPARK_GGUF_URL
from torad_tpu.models.inkling2_small.loader.mmproj_loader import (
    ABLITERATED_MMPROJ_GGUF_URL,
    OFFICIAL_MMPROJ_GGUF_URL,
)
from torad_tpu.models.inkling2_small.loader.safetensors_stream_loader import (
    OFFICIAL_MXFP8_HF_REPO,
    OFFICIAL_MXFP8_HF_REVISION,
    UNCENSORED_HF_REPO,
    UNCENSORED_HF_REVISION,
    gcs_mirror_prefix_server_side,
    stream_convert_safetensors_to_sharded_checkpoint,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stock",
        action="store_true",
        help=(
            "Convert the official non-abliterated Inkling 2 Small MXFP8 release "
            f"({OFFICIAL_MXFP8_HF_REPO}@{OFFICIAL_MXFP8_HF_REVISION[:10]}) with its native "
            "stock mtp.safetensors DSpark drafter and stock F16 vision projector."
        ),
    )
    p.add_argument(
        "--source",
        default=None,
        help="HF repo@rev, https:// URL, gs:// prefix, or local safetensors directory",
    )
    p.add_argument(
        "--dest",
        required=True,
        help="Destination checkpoint prefix (gs://bucket/prefix or local directory)",
    )
    p.add_argument(
        "--mirror-dest",
        action="append",
        default=[],
        help="Additional gs://bucket/prefix targets to server-side mirror after primary upload",
    )
    p.add_argument(
        "--dspark-url",
        default=None,
        help="DSpark GGUF/safetensors path or URL, or 'auto' to load <source>/mtp.safetensors",
    )
    p.add_argument("--no-dspark", action="store_true")
    p.add_argument("--mmproj-url", default=None)
    p.add_argument("--no-mmproj", action="store_true")
    p.add_argument("--num-chips", type=int, default=4)
    p.add_argument("--group-size", type=int, default=96)
    p.add_argument("--num-layers-limit", type=int, default=None)
    p.add_argument("--exp-batch", type=int, default=32)
    p.add_argument("--http-workers", type=int, default=32)
    p.add_argument("--upload-workers", type=int, default=24)
    args = p.parse_args(argv)

    if args.stock:
        if args.source is None:
            args.source = f"{OFFICIAL_MXFP8_HF_REPO}@{OFFICIAL_MXFP8_HF_REVISION}"
        if args.dspark_url is None:
            args.dspark_url = "auto"
        if args.mmproj_url is None:
            args.mmproj_url = OFFICIAL_MMPROJ_GGUF_URL
    else:
        if args.source is None:
            args.source = f"{UNCENSORED_HF_REPO}@{UNCENSORED_HF_REVISION}"
        if args.dspark_url is None:
            args.dspark_url = TUNED_DSPARK_GGUF_URL
        if args.mmproj_url is None:
            args.mmproj_url = ABLITERATED_MMPROJ_GGUF_URL
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    stream_convert_safetensors_to_sharded_checkpoint(
        source=args.source,
        dest_prefix=args.dest,
        dspark_source=None if args.no_dspark else args.dspark_url,
        mmproj_source=None if args.no_mmproj else args.mmproj_url,
        num_chips=args.num_chips,
        group_size=args.group_size,
        num_layers_limit=args.num_layers_limit,
        exp_batch=args.exp_batch,
        max_http_workers=args.http_workers,
        max_upload_workers=args.upload_workers,
    )

    if args.mirror_dest:
        gcs_mirror_prefix_server_side(args.dest, list(args.mirror_dest), max_workers=32)


if __name__ == "__main__":
    main()
