#!/usr/bin/env python3
"""CLI to stream-quantize Inkling 2 Small Safetensors to 4-chip TPU v5p-8 W4A8 (`torad-tpu-sharded-v1`)
and optionally mirror across regional GCS buckets via zero-egress `rewriteTo`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.inkling2_small.loader.gguf_stream_loader import TUNED_DSPARK_GGUF_URL
from models.inkling2_small.loader.mmproj_loader import ABLITERATED_MMPROJ_GGUF_URL
from models.inkling2_small.loader.safetensors_stream_loader import (
    UNCENSORED_HF_REPO,
    UNCENSORED_HF_REVISION,
    gcs_mirror_prefix_server_side,
    stream_convert_safetensors_to_sharded_checkpoint,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        default=f"{UNCENSORED_HF_REPO}@{UNCENSORED_HF_REVISION}",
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
    p.add_argument("--dspark-url", default=TUNED_DSPARK_GGUF_URL)
    p.add_argument("--no-dspark", action="store_true")
    p.add_argument("--mmproj-url", default=ABLITERATED_MMPROJ_GGUF_URL)
    p.add_argument("--no-mmproj", action="store_true")
    p.add_argument("--num-chips", type=int, default=4)
    p.add_argument("--group-size", type=int, default=96)
    p.add_argument("--num-layers-limit", type=int, default=None)
    p.add_argument("--exp-batch", type=int, default=32)
    p.add_argument("--http-workers", type=int, default=32)
    p.add_argument("--upload-workers", type=int, default=24)
    args = p.parse_args()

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
