#!/usr/bin/env python3
"""Stream-mirror quantized TPU `W4A8` and 4-bit GPU `NVFP4` Uncensored Inkling 2 Small into R2 `qgre-models`.

Runs on a trusted host (`on-mac` or `torad-server`) using `rclone` / keyring `qgre-models-r2` S3
multipart uploads with bounded memory and full resume/idempotency (`manifest.json` uploaded last).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.inkling2_small.loader.safetensors_stream_loader import (
    NVFP4_GPTQ_HF_REPO,
    NVFP4_GPTQ_HF_REVISION,
    UNCENSORED_HF_REPO,
    UNCENSORED_HF_REVISION,
    _fetch_tensor_batch,
    parse_safetensors_repo_index,
)

DEFAULT_R2_REMOTE_BUCKET = "rig-r2:qgre-models"
DEFAULT_MODEL_SUBPATH = "models/inkling2/inkling-2-small/uncensored-71d34fecf8"


def _rclone_existing_sizes(r2_prefix: str) -> dict[str, int]:
    res = subprocess.run(
        ["rclone", "lsjson", "--s3-no-check-bucket", "--recursive", "--files-only", r2_prefix],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return {}
    return {str(it["Path"]): int(it["Size"]) for it in json.loads(res.stdout)}


def _rclone_rcat(r2_dest: str, data: bytes | bytearray | memoryview) -> None:
    subprocess.run(
        [
            "rclone",
            "rcat",
            "--s3-no-check-bucket",
            "--s3-chunk-size",
            "64M",
            "--s3-upload-concurrency",
            "8",
            r2_dest,
        ],
        input=bytes(data) if isinstance(data, memoryview) else data,
        check=True,
    )


def _rclone_copyurl(url: str, r2_dest: str) -> None:
    subprocess.run(
        [
            "rclone",
            "copyurl",
            "--s3-no-check-bucket",
            "--s3-chunk-size",
            "64M",
            "--s3-upload-concurrency",
            "8",
            "--header-upload",
            "User-Agent: torad-tpu/1.0",
            url,
            r2_dest,
        ],
        check=True,
    )


def mirror_nvfp4_4bit_to_r2(r2_bucket: str = DEFAULT_R2_REMOTE_BUCKET) -> None:
    """Build & stream all-48L 4-bit `NVFP4` Uncensored (`71d34fecf8`) safetensors into `qgre-models`."""
    dst_root = f"{r2_bucket.rstrip('/')}/{DEFAULT_MODEL_SUBPATH}/safetensors-nvfp4-4bit"
    existing = _rclone_existing_sizes(dst_root)
    print(f"[r2_nvfp4] Target {dst_root} (already has {len(existing)} files)", flush=True)

    unc_base = f"https://huggingface.co/{UNCENSORED_HF_REPO}/resolve/{UNCENSORED_HF_REVISION}"
    nv_base = f"https://huggingface.co/{NVFP4_GPTQ_HF_REPO}/resolve/{NVFP4_GPTQ_HF_REVISION}"

    unc_idx = parse_safetensors_repo_index(f"{UNCENSORED_HF_REPO}@{UNCENSORED_HF_REVISION}")
    nv_idx = parse_safetensors_repo_index(f"{NVFP4_GPTQ_HF_REPO}@{NVFP4_GPTQ_HF_REVISION}")

    # 1. Small config & index files (use NVFP4's hf_quant_config.json & model.safetensors.index.json!)
    small_from_unc = ["config.json", "chat_template.jinja", "tokenizer.json", "processor_config.json", "MANIFEST.json"]
    small_from_nv = ["hf_quant_config.json", "model.safetensors.index.json"]
    for fn in small_from_unc:
        if fn not in existing:
            raw = urllib.request.urlopen(
                urllib.request.Request(f"{unc_base}/{fn}", headers={"User-Agent": "torad-tpu/1.0"}), timeout=30
            ).read()
            _rclone_rcat(f"{dst_root}/{fn}", raw)
    for fn in small_from_nv:
        if fn not in existing:
            raw = urllib.request.urlopen(
                urllib.request.Request(f"{nv_base}/{fn}", headers={"User-Agent": "torad-tpu/1.0"}), timeout=30
            ).read()
            _rclone_rcat(f"{dst_root}/{fn}", raw)

    # 2. Stream mtp.safetensors directly from uncensored repo
    mtp_info = json.loads(
        urllib.request.urlopen(
            urllib.request.Request(
                f"https://huggingface.co/api/models/{UNCENSORED_HF_REPO}?blobs=true",
                headers={"User-Agent": "torad-tpu/1.0"},
            ),
            timeout=30,
        ).read()
    )
    unc_sizes = {s["rfilename"]: int(s["size"]) for s in mtp_info["siblings"]}
    nv_info = json.loads(
        urllib.request.urlopen(
            urllib.request.Request(
                f"https://huggingface.co/api/models/{NVFP4_GPTQ_HF_REPO}?blobs=true",
                headers={"User-Agent": "torad-tpu/1.0"},
            ),
            timeout=30,
        ).read()
    )
    nv_sizes = {s["rfilename"]: int(s["size"]) for s in nv_info["siblings"]}

    if existing.get("mtp.safetensors") != unc_sizes["mtp.safetensors"]:
        print("[r2_nvfp4] Streaming mtp.safetensors -> R2...", flush=True)
        _rclone_copyurl(f"{unc_base}/mtp.safetensors", f"{dst_root}/mtp.safetensors")

    # Identify all 192 edited Q/K/V/O tensor names
    edited_qkvo = {
        f"model.llm.layers.{l}.attn.{proj}.weight"
        for l in range(48)
        for proj in ("wq_du", "wk_dv", "wv_dv", "wo_ud")
    }

    for shard_i in range(1, 25):
        sfile = f"model-{shard_i:05d}-of-00024.safetensors"
        t_s = time.perf_counter()
        # Shards 1..14, 23, 24 are already NVFP4 + uncensored Q/K/V/O in benthecarman/Inkling-2-Small-uncensored!
        if shard_i <= 14 or shard_i >= 23:
            exp_sz = unc_sizes[sfile]
            if existing.get(sfile) == exp_sz:
                print(f"[r2_nvfp4] Skip {sfile} (already {exp_sz} B)", flush=True)
                continue
            print(f"[r2_nvfp4] Streaming {sfile} ({exp_sz / 1e9:.2f} GB, direct uncensored NVFP4)...", flush=True)
            _rclone_copyurl(f"{unc_base}/{sfile}", f"{dst_root}/{sfile}")
            print(f"[r2_nvfp4] Done {sfile} in {time.perf_counter() - t_s:.1f}s", flush=True)
        else:
            # Shards 15..22 (~7.08-14.16 GB each): GPTQ NVFP4 L40-47 base + splice uncensored BF16 Q/K/V/O!
            exp_sz = nv_sizes[sfile]
            if existing.get(sfile) == exp_sz:
                print(f"[r2_nvfp4] Skip {sfile} (already {exp_sz} B)", flush=True)
                continue
            print(f"[r2_nvfp4] Fetching & splicing {sfile} ({exp_sz / 1e9:.2f} GB, GPTQ NVFP4 + uncensored Q/K/V/O)...", flush=True)
            from models.inkling2_small.loader.gguf_stream_loader import fetch_bytes_parallel

            shard_buf = fetch_bytes_parallel(f"{nv_base}/{sfile}", True, 0, exp_sz, max_workers=16)
            to_splice = [k for k, e in nv_idx.tensors.items() if e.shard_file == sfile and k in edited_qkvo]
            if to_splice:
                unc_bytes_map = _fetch_tensor_batch(unc_idx, to_splice, max_workers=8, verify_manifest=True)
                for k in to_splice:
                    nv_ent = nv_idx.tensors[k]
                    unc_ent = unc_idx.tensors[k]
                    if nv_ent.dtype != "BF16" or unc_ent.dtype != "BF16" or nv_ent.nbytes != unc_ent.nbytes:
                        raise RuntimeError(f"Incompatible splice tensor {k}: {nv_ent} vs {unc_ent}")
                    shard_buf[nv_ent.abs_offset : nv_ent.abs_offset + nv_ent.nbytes] = unc_bytes_map[k]
            _rclone_rcat(f"{dst_root}/{sfile}", shard_buf)
            del shard_buf
            print(
                f"[r2_nvfp4] Spliced ({len(to_splice)} Q/K/V/O tensors) & uploaded {sfile} in {time.perf_counter() - t_s:.1f}s",
                flush=True,
            )


def _manifest_sha_map(manifest_obj: dict[str, Any]) -> dict[str, str]:
    shas: dict[str, str] = {}

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            path = node.get("path")
            sha = node.get("sha256")
            if isinstance(path, str) and isinstance(sha, str) and sha:
                shas[path] = sha
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)

    _walk(manifest_obj)
    return shas


def _rclone_remote_manifest_shas(dst_root: str) -> dict[str, str]:
    res = subprocess.run(
        ["rclone", "cat", "--s3-no-check-bucket", f"{dst_root}/manifest.json"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return {}
    try:
        return _manifest_sha_map(json.loads(res.stdout))
    except Exception:
        return {}


def mirror_local_or_http_tpu_ckpt_to_r2(
    src_prefix: str,
    r2_bucket: str = DEFAULT_R2_REMOTE_BUCKET,
    *,
    workers: int = 4,
) -> None:
    """Mirror a `torad-tpu-sharded-v1` directory or HTTP/signed manifest source into `qgre-models`."""
    dst_root = f"{r2_bucket.rstrip('/')}/{DEFAULT_MODEL_SUBPATH}/tpu-v5p-w4a8"
    existing = _rclone_existing_sizes(dst_root)
    remote_shas = _rclone_remote_manifest_shas(dst_root)
    p = Path(src_prefix)
    if p.is_dir():
        local_shas: dict[str, str] = {}
        man_path = p / "manifest.json"
        if man_path.is_file():
            local_shas = _manifest_sha_map(json.loads(man_path.read_text(encoding="utf-8")))
        files = sorted(
            [f.relative_to(p).as_posix() for f in p.rglob("*") if f.is_file()],
            key=lambda rel: (1 if rel == "manifest.json" else 0, rel),
        )
        non_man = [rel for rel in files if rel != "manifest.json"]

        def _up_local(rel: str) -> None:
            fp = p / rel
            sz = fp.stat().st_size
            if (
                rel != "manifest.json"
                and existing.get(rel) == sz
                and rel in local_shas
                and remote_shas.get(rel) == local_shas[rel]
            ):
                return
            subprocess.run(
                ["rclone", "copyto", "--s3-no-check-bucket", "--s3-chunk-size", "64M", str(fp), f"{dst_root}/{rel}"],
                check=True,
            )
            print(f"[r2_tpu] Uploaded {rel} ({sz / 1e6:.1f} MB)", flush=True)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_up_local, r) for r in non_man]
            for f in as_completed(futs):
                f.result()
        if "manifest.json" in files:
            _up_local("manifest.json")
        return
    raise ValueError(f"Expected local directory for mirror_local_or_http_tpu_ckpt_to_r2, got {src_prefix!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("nvfp4", "tpu-dir"), required=True)
    ap.add_argument("--r2-bucket", default=DEFAULT_R2_REMOTE_BUCKET)
    ap.add_argument("--src-dir", default="")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.mode == "nvfp4":
        mirror_nvfp4_4bit_to_r2(args.r2_bucket)
    else:
        mirror_local_or_http_tpu_ckpt_to_r2(args.src_dir, args.r2_bucket, workers=args.workers)


if __name__ == "__main__":
    main()
