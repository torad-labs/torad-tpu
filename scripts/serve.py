#!/usr/bin/env python3
"""Start the production server from the checkout; benchmarks run outside the server."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT)]

from torad_tpu import cli


def main(argv: list[str] | None = None) -> int:
    # Older deployment scripts explicitly opted out of the retired startup benchmark.
    parser = cli.build_arg_parser()
    parser.add_argument("--no-bench", action="store_true", help=argparse.SUPPRESS)
    from torad_tpu.startup import run_server

    return run_server(cli.server_config_from_args(parser.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
