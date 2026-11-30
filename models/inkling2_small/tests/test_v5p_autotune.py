"""$0 verification & full Mosaic TPU v5p AOT pruning tests for Inkling 2 Small autotuner.

Covers:
  1. `tuned_block_sizes`: `TunedKernelEntry` validation, `SEARCH_SPACES` & `XLA_FLAG_PRESETS`
     completeness, nearest-bucket lookup (`get_tuned_config`), and atomic JSON persistence
     (`save_tuned_table` / `load_tuned_table`).
  2. `scripts/v5p_autotune.py` CLI: `--list-spaces` and `--dry-run-aot` subprocess exit code 0
     with pruned-candidates JSON manifest verification (executed before in-process libtpu init
     so the child subprocess never contends with the parent pytest process on `/tmp/libtpu_lockfile`).
  3. Real `$0` Mosaic TPU `v5p` AOT pruning across ALL 10 hot Inkling 2 Small kernel search spaces
     (`moe_3bit_gate_up_situ`, `moe_4bit_down_g32`, `dense_int8_linear`, `block_attn_res`,
     `splitk_int8_attention` @ 291K, `kv_fwht_int4_attention` @ 291K,
     `shared_prefix_int8_attention` @ 291K, `spec_verify_quant_attention` @ 291K,
     `chunked_prefill_int8_attention` @ 291K, and `dspark_attention` @ 291K), asserting real
     Mosaic code/temp metrics on every valid candidate and printing the complete pruned matrix.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from models.inkling2_small.kernels.tuned_block_sizes import (
    CTX_291K_ALIGNED,
    DEFAULT_V5P_CONFIGS,
    PREFIX_262K,
    RECOMMENDED_V5P_LIBTPU_ARGS,
    SEARCH_SPACES,
    TunedKernelEntry,
    VALID_TUNING_SOURCES,
    XLA_FLAG_PRESETS,
    XLA_FLAG_PRESET_DESCRIPTIONS,
    count_search_candidates,
    estimate_live_sweep_seconds,
    get_tuned_config,
    load_tuned_table,
    resolve_kernel_names,
    save_tuned_table,
)
from scripts.build_binary import (
    DEFAULT_V5P_LIBTPU_INIT_ARGS,
    _collect_module_targets,
    build_native_launcher,
)
from scripts.v5p_autotune import AOTCandidateResult, run_aot_pruning

REPO_ROOT = Path(__file__).resolve().parents[3]
AUTOTUNE_SCRIPT = REPO_ROOT / "scripts/v5p_autotune.py"

EXPECTED_V2_KERNELS = (
    "moe_3bit_gate_up_situ",
    "moe_4bit_down_g32",
    "dense_int8_linear",
    "block_attn_res",
    "splitk_int8_attention",
    "kv_fwht_int4_attention",
    "shared_prefix_int8_attention",
    "spec_verify_quant_attention",
    "chunked_prefill_int8_attention",
    "dspark_attention",
)

EXPECTED_V3_KERNELS = (
    "w4a8_moe_gate_up_situ",
    "w4a8_moe_down_rw",
    "blockspec_far_splitk_v3",
)

EXPECTED_KERNELS = EXPECTED_V2_KERNELS + EXPECTED_V3_KERNELS

# Accumulates AOT results across all 13 kernel spaces to print a final consolidated matrix
_ALL_AOT_RESULTS: dict[str, list[AOTCandidateResult]] = {}


# ---------------------------------------------------------------------------
# 1. Search Space, XLA Flag Presets, Nearest-Bucket Lookup & JSON Round-Trip
# ---------------------------------------------------------------------------
def test_search_spaces_and_xla_presets_completeness():
    """Verify all 13 (10 v2 + 3 live v3) kernel search spaces and 6 XLA flag presets."""
    assert set(SEARCH_SPACES.keys()) == set(EXPECTED_KERNELS)

    # Exact hyperparameter axes per kernel (v2 + v3)
    assert SEARCH_SPACES["moe_3bit_gate_up_situ"]["axes"] == {
        "bn": (128, 256, 512),
        "m_bucket": (16, 32, 64),
    }
    assert SEARCH_SPACES["moe_4bit_down_g32"]["axes"] == {
        "bn": (256, 512),
        "m_bucket": (16, 32, 64),
    }
    assert SEARCH_SPACES["dense_int8_linear"]["axes"] == {
        "proj": ("q_gate", "o_proj", "lm_head"),
        "bn": (128, 256, 512),
        "bk": (256, 512),
        "bm": (16, 32),
    }
    assert SEARCH_SPACES["block_attn_res"]["axes"] == {"bt": (16, 32)}
    assert SEARCH_SPACES["splitk_int8_attention"]["axes"] == {
        "batch_size": (1, 4, 16),
        "num_splits": (1, 2, 4, 8, 16, 32),
    }
    assert SEARCH_SPACES["kv_fwht_int4_attention"]["axes"] == {
        "kv_mode": ("fwht_int4", "k8v4"),
        "batch_size": (1, 4, 16),
        "num_splits": (1, 2, 4, 8, 16, 32),
    }
    assert SEARCH_SPACES["shared_prefix_int8_attention"]["axes"] == {
        "batch_size": (16, 32),
        "batch_tile": (8, 16, 32),
    }
    assert SEARCH_SPACES["spec_verify_quant_attention"]["axes"] == {
        "kv_mode": ("int8", "fwht_int4", "k8v4"),
        "q_group": (4, 8),
        "num_splits": (1, 2, 4, 8, 16),
    }
    assert SEARCH_SPACES["chunked_prefill_int8_attention"]["axes"] == {
        "chunk_size": (512, 1024, 2048, 4096),
        "is_local": (False, True),
    }
    assert SEARCH_SPACES["dspark_attention"]["axes"] == {
        "layer_type": ("global", "local"),
        "batch_size": (1, 16),
        "num_splits": (1, 2, 4, 8, 16),
        "ring_pages": (10, 16),
    }
    assert SEARCH_SPACES["w4a8_moe_gate_up_situ"]["axes"] == {
        "bk": (768, 1536),
        "bn": (1152, 2304),
        "s_tiles": (8, 32, 64),
    }
    assert SEARCH_SPACES["w4a8_moe_down_rw"]["axes"] == {
        "bk": (768, 1152),
        "bn": (1152, 2304, 4608),
        "s_tiles": (8, 32, 64),
    }
    assert SEARCH_SPACES["blockspec_far_splitk_v3"]["axes"] == {
        "num_splits": (4, 8, 16),
        "batch_size": (1, 8, 24),
        "q_pad": (8, 48),
    }

    # Alias resolution and candidate counting
    assert resolve_kernel_names(["moe_3bit", "moe_4bit_g32", "dspark"]) == (
        "moe_3bit_gate_up_situ",
        "moe_4bit_down_g32",
        "dspark_attention",
    )
    assert resolve_kernel_names(["w4a8_gate_up", "w4a8_down", "blockspec_splitk"]) == (
        "w4a8_moe_gate_up_situ",
        "w4a8_moe_down_rw",
        "blockspec_far_splitk_v3",
    )
    assert count_search_candidates(EXPECTED_V2_KERNELS) == 165
    assert count_search_candidates(EXPECTED_V3_KERNELS) == 48
    total = count_search_candidates()
    assert total == 213
    est_s = estimate_live_sweep_seconds()
    assert 300.0 <= est_s <= 700.0

    # XLA_FLAG_PRESETS completeness and required flags
    assert set(XLA_FLAG_PRESETS.keys()) == {
        "baseline",
        "lhs_async_collectives",
        "megacore_aggressive",
        "vmem_48m",
        "vmem_60m",
        "megacore_vmem60m",
    }
    assert set(XLA_FLAG_PRESET_DESCRIPTIONS.keys()) == set(XLA_FLAG_PRESETS.keys())
    assert XLA_FLAG_PRESETS["baseline"] == ""
    assert "--xla_tpu_enable_latency_hiding_scheduler=true" in XLA_FLAG_PRESETS["lhs_async_collectives"]
    assert "--xla_tpu_enable_async_collective_fusion=true" in XLA_FLAG_PRESETS["lhs_async_collectives"]
    assert (
        "--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true"
        in XLA_FLAG_PRESETS["lhs_async_collectives"]
    )
    assert (
        "--xla_tpu_enable_async_collective_fusion_multiple_steps=true"
        in XLA_FLAG_PRESETS["lhs_async_collectives"]
    )
    assert "--xla_tpu_megacore_fusion_allow_ags=true" in XLA_FLAG_PRESETS["megacore_aggressive"]
    assert (
        "--xla_tpu_enable_data_parallel_all_reduce_opt=true"
        in XLA_FLAG_PRESETS["megacore_aggressive"]
    )
    assert "--xla_tpu_scoped_vmem_limit_kib=49152" in XLA_FLAG_PRESETS["vmem_48m"]
    assert "--xla_tpu_scoped_vmem_limit_kib=61440" in XLA_FLAG_PRESETS["vmem_60m"]
    assert XLA_FLAG_PRESETS["megacore_vmem60m"] == RECOMMENDED_V5P_LIBTPU_ARGS
    assert DEFAULT_V5P_LIBTPU_INIT_ARGS == RECOMMENDED_V5P_LIBTPU_ARGS
    for flag in (
        "--xla_tpu_enable_latency_hiding_scheduler=true",
        "--xla_tpu_enable_async_collective_fusion=true",
        "--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true",
        "--xla_tpu_enable_async_collective_fusion_multiple_steps=true",
        "--xla_tpu_megacore_fusion_allow_ags=true",
        "--xla_tpu_enable_data_parallel_all_reduce_opt=true",
        "--xla_tpu_scoped_vmem_limit_kib=61440",
    ):
        assert flag in RECOMMENDED_V5P_LIBTPU_ARGS


def test_nearest_bucket_lookup_and_validation():
    """Verify exact & nearest-bucket lookup, measured priority, variants, and validation."""
    # Every canonical kernel has a default v5p entry
    for kernel in EXPECTED_KERNELS:
        entry = get_tuned_config(kernel, batch_size=16, ctx_len=291_000, tpu_version="v5p")
        assert entry.tpu_version == "v5p"
        assert entry.source in VALID_TUNING_SOURCES
        assert isinstance(entry.params, dict) and entry.params

    # v3 W4A8 MoE & BlockSpec nearest-bucket lookup
    e_gu_64 = get_tuned_config("w4a8_moe_gate_up_situ", batch_size=64)
    assert e_gu_64.batch_bucket == 64 and e_gu_64.params["bn"] == 2304
    e_dn_64 = get_tuned_config("w4a8_moe_down_rw", batch_size=64)
    assert e_dn_64.batch_bucket == 64 and e_dn_64.params["bn"] == 4608
    e_bs_1 = get_tuned_config("blockspec_far_splitk_v3:qpad48", batch_size=1, ctx_len=291_000)
    assert e_bs_1.batch_bucket == 1 and e_bs_1.params["num_splits"] == 16
    e_bs_24 = get_tuned_config("blockspec_far_splitk_v3:qpad8", batch_size=24, ctx_len=291_000)
    assert e_bs_24.batch_bucket == 24 and e_bs_24.params["num_splits"] == 4

    # Nearest-bucket batch interpolation for splitk_int8_attention (buckets: B=1, 4, 16)
    e_b1 = get_tuned_config("splitk_int8_attention", batch_size=1, ctx_len=291_000)
    assert e_b1.batch_bucket == 1 and e_b1.params["num_splits"] == 32
    e_b3 = get_tuned_config("splitk_int8_attention", batch_size=3, ctx_len=291_000)
    assert e_b3.batch_bucket == 4 and e_b3.params["num_splits"] == 8
    e_b12 = get_tuned_config("splitk_int8_attention", batch_size=12, ctx_len=291_000)
    assert e_b12.batch_bucket == 16 and e_b12.params["num_splits"] == 2

    # Nearest-bucket M interpolation for context-independent MoE (ctx_bucket=0, M=16/32/64)
    e_m24 = get_tuned_config("moe_3bit_gate_up_situ", batch_size=24, ctx_len=4096)
    assert e_m24.batch_bucket == 32 and e_m24.params["bn"] == 256
    e_m50 = get_tuned_config("moe_4bit_down_g32", batch_size=50, ctx_len=291_000)
    assert e_m50.batch_bucket == 64 and e_m50.params["bn"] == 512

    # Variant lookup (LM head requires bn=128 because 50304 % 256 != 0)
    e_lm = get_tuned_config("dense_int8_linear:lm_head", batch_size=32)
    assert e_lm.params["bn"] == 128

    # Nearest-bucket ctx interpolation + measured priority tie-break on custom table
    custom_table = [
        TunedKernelEntry(
            kernel="splitk_int8_attention",
            tpu_version="v5p",
            batch_bucket=16,
            ctx_bucket=4096,
            params={"num_splits": 1},
            median_us=120.0,
            source="v5p_measured",
        ),
        TunedKernelEntry(
            kernel="splitk_int8_attention",
            tpu_version="v5p",
            batch_bucket=16,
            ctx_bucket=CTX_291K_ALIGNED,
            params={"num_splits": 2},
            source="analytical_default",
        ),
        TunedKernelEntry(
            kernel="splitk_int8_attention",
            tpu_version="v5p",
            batch_bucket=16,
            ctx_bucket=CTX_291K_ALIGNED,
            params={"num_splits": 4},
            median_us=980.5,
            p95_us=1005.2,
            achieved_gb_s=2410.0,
            roofline_pct=87.2,
            source="v5p_measured",
        ),
    ]
    short_pick = get_tuned_config(
        "splitk_int8_attention", batch_size=16, ctx_len=6000, table=custom_table
    )
    assert short_pick.ctx_bucket == 4096 and short_pick.params["num_splits"] == 1

    long_pick = get_tuned_config(
        "splitk_int8_attention", batch_size=16, ctx_len=291_000, table=custom_table
    )
    assert long_pick.ctx_bucket == CTX_291K_ALIGNED
    assert long_pick.source == "v5p_measured"
    assert long_pick.params["num_splits"] == 4

    # Error handling
    with pytest.raises(ValueError):
        TunedKernelEntry("k", "v5p", 16, 0, {}, source="invalid_src")
    with pytest.raises(KeyError):
        get_tuned_config("nonexistent_kernel", table=DEFAULT_V5P_CONFIGS)
    with pytest.raises(KeyError):
        get_tuned_config("moe_3bit_gate_up_situ", tpu_version="v7x", table=DEFAULT_V5P_CONFIGS)


def test_atomic_json_save_load_roundtrip(tmp_path: Path):
    """Verify atomic JSON persistence preserves all TunedKernelEntry fields cleanly."""
    measured = TunedKernelEntry(
        kernel="moe_3bit_gate_up_situ",
        tpu_version="v5p",
        batch_bucket=32,
        ctx_bucket=0,
        params={"bn": 256, "m_bucket": 32},
        median_us=142.35,
        p95_us=148.90,
        achieved_gb_s=2380.4,
        roofline_pct=86.1,
        source="v5p_measured",
    )
    pruned_entry = TunedKernelEntry(
        kernel="shared_prefix_int8_attention",
        tpu_version="v5p",
        batch_bucket=16,
        ctx_bucket=PREFIX_262K,
        params={"batch_tile": 16},
        source="aot_pruned",
    )
    table = list(DEFAULT_V5P_CONFIGS) + [measured, pruned_entry]
    dest = tmp_path / "subdir" / "tuned_block_sizes.json"

    written = save_tuned_table(table, dest, metadata={"run_id": "unit_test"})
    assert written == dest and dest.exists()
    # Confirm atomic replace left zero stray temp files
    assert [p.name for p in dest.parent.iterdir()] == ["tuned_block_sizes.json"]

    loaded = load_tuned_table(dest)
    assert len(loaded) == len(table)
    assert loaded[-2] == measured
    assert loaded[-1] == pruned_entry

    # Loaded table plugs directly into get_tuned_config and prefers measured entry on tie
    best = get_tuned_config("moe_3bit_gate_up_situ", batch_size=32, table=loaded)
    assert best == measured


# ---------------------------------------------------------------------------
# 2. Binary Launcher XLA Flags & CLI Subprocess Tests (Run BEFORE in-process libtpu init!)
# ---------------------------------------------------------------------------
def test_build_binary_launcher_xla_flags_and_optional_v3_targets(tmp_path: Path):
    """Verify C launcher bakes default LIBTPU_INIT_ARGS cleanly and _collect_module_targets
    conditionally includes v3_fused_ops / v3_prefill_and_ici / v3_async_scheduler.
    """
    # 1. Conditional _collect_module_targets check on synthetic repo tree
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "models/inkling2_small/kernels").mkdir(parents=True)
    (fake_repo / "models/inkling2_small/serving").mkdir(parents=True)

    without_opt = {t.dotted_name for t in _collect_module_targets(fake_repo, quick=True)}
    assert "models.inkling2_small.kernels.v3_fused_ops" not in without_opt
    assert "models.inkling2_small.serving.v3_prefill_and_ici" not in without_opt
    assert "models.inkling2_small.serving.v3_async_scheduler" not in without_opt

    for rel in (
        "models/inkling2_small/kernels/v3_fused_ops.py",
        "models/inkling2_small/serving/v3_prefill_and_ici.py",
        "models/inkling2_small/serving/v3_async_scheduler.py",
    ):
        (fake_repo / rel).write_text('"""stub"""\n', encoding="utf-8")

    with_opt = {t.dotted_name for t in _collect_module_targets(fake_repo, quick=True)}
    assert "models.inkling2_small.kernels.v3_fused_ops" in with_opt
    assert "models.inkling2_small.serving.v3_prefill_and_ici" in with_opt
    assert "models.inkling2_small.serving.v3_async_scheduler" in with_opt

    # 2. Compile native ELF C launcher and verify LIBTPU_INIT_ARGS env behavior
    bundle_dir = tmp_path / "bundle"
    stub_pkg = bundle_dir / "lib_so" / "models" / "inkling2_small" / "serving"
    stub_pkg.mkdir(parents=True)
    (bundle_dir / "lib_so" / "models" / "__init__.py").write_text("", encoding="utf-8")
    (bundle_dir / "lib_so" / "models" / "inkling2_small" / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "server_cli.py").write_text(
        "import json, os\n"
        "def main(argv):\n"
        "    print(json.dumps({'libtpu': os.environ.get('LIBTPU_INIT_ARGS')}))\n"
        "    return 0\n",
        encoding="utf-8",
    )
    launcher = build_native_launcher(bundle_dir)

    base_env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    # (a) Default -> sets RECOMMENDED_V5P_LIBTPU_ARGS
    r_def = subprocess.run([str(launcher)], env=base_env, capture_output=True, text=True, check=True)
    assert json.loads(r_def.stdout.strip())["libtpu"] == RECOMMENDED_V5P_LIBTPU_ARGS

    # (b) User-supplied LIBTPU_INIT_ARGS -> respected (overwrite=0)
    r_usr = subprocess.run(
        [str(launcher)],
        env={**base_env, "LIBTPU_INIT_ARGS": "--xla_custom_user_flag=true"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(r_usr.stdout.strip())["libtpu"] == "--xla_custom_user_flag=true"

    # (c) TORAD_TPU_DISABLE_DEFAULT_XLA_FLAGS=1 -> skips setting default flags
    r_off = subprocess.run(
        [str(launcher)],
        env={**base_env, "TORAD_TPU_DISABLE_DEFAULT_XLA_FLAGS": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(r_off.stdout.strip())["libtpu"] is None


def test_cli_list_spaces_and_dry_run_aot(tmp_path: Path):
    """Verify scripts/v5p_autotune.py --list-spaces and --dry-run-aot exit 0 cleanly."""
    # 1. --list-spaces
    proc_list = subprocess.run(
        [sys.executable, str(AUTOTUNE_SCRIPT), "--list-spaces"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_list.returncode == 0, f"stderr:\n{proc_list.stderr}\nstdout:\n{proc_list.stdout}"
    for k in EXPECTED_KERNELS:
        assert k in proc_list.stdout
    for preset in XLA_FLAG_PRESETS:
        assert preset in proc_list.stdout
    assert "213 candidates" in proc_list.stdout

    # 2. --dry-run-aot on 3 v2 + 3 v3 kernels + --out-json manifest
    out_manifest = tmp_path / "pruned_manifest.json"
    env = os.environ.copy()
    env.setdefault("JAX_PLATFORMS", "cpu")
    proc_aot = subprocess.run(
        [
            sys.executable,
            str(AUTOTUNE_SCRIPT),
            "--dry-run-aot",
            "--kernels",
            "moe_3bit_gate_up_situ,w4a8_moe_gate_up_situ,w4a8_moe_down_rw,blockspec_far_splitk_v3",
            "--out-json",
            str(out_manifest),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_aot.returncode == 0, f"stderr:\n{proc_aot.stderr}\nstdout:\n{proc_aot.stdout}"
    assert out_manifest.exists()
    manifest = json.loads(out_manifest.read_text(encoding="utf-8"))
    assert manifest["target"] == "v5p"
    assert manifest["summary"]["total_candidates"] == 9 + 12 + 18 + 18
    assert manifest["summary"]["valid_candidates"] == 6 + 12 + 9 + 18
    assert manifest["summary"]["pruned_candidates"] == 3 + 9
    print("\n[CLI --dry-run-aot] " + json.dumps(manifest["summary"]))


# ---------------------------------------------------------------------------
# 3. Full $0 Mosaic TPU v5p AOT Pruning Across ALL 13 Search Spaces
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kernel", EXPECTED_KERNELS)
def test_real_mosaic_v5p_aot_pruning_search_space(kernel: str):
    """Compile every candidate in each search space via real Mosaic TPU v5p AOT ($0 local)."""
    results = run_aot_pruning([kernel], target="v5p", verbose=True)
    _ALL_AOT_RESULTS[kernel] = results

    expected_total = len(SEARCH_SPACES[kernel]["candidates"])
    assert len(results) == expected_total

    valid = [r for r in results if r.valid]
    pruned = [r for r in results if not r.valid]
    assert len(valid) > 0, f"Zero valid candidates for {kernel}!"

    for r in valid:
        assert r.code_bytes is not None and r.code_bytes > 0
        assert r.temp_bytes is not None and r.temp_bytes >= 0
        assert r.argument_bytes is not None and r.argument_bytes > 0
        assert r.roofline_us > 0.0
        assert r.error is None

    for r in pruned:
        assert r.code_bytes is None
        assert r.error is not None and len(r.error) > 0

    # Verify known structural prunes & v3 temp_bytes==0 winners are cleanly verified at $0
    if kernel == "moe_3bit_gate_up_situ":
        pruned_bns = {r.params["bn"] for r in pruned}
        assert 512 in pruned_bns, "Expected bn=512 to be pruned for N=2304"
        assert len(valid) == 6 and len(pruned) == 3
    elif kernel == "dense_int8_linear":
        pruned_lm = [r for r in pruned if r.params["proj"] == "lm_head"]
        assert len(pruned_lm) == 8, "Expected bn in (256, 512) pruned on lm_head N=50304"
        assert len(valid) == 28 and len(pruned) == 8
    elif kernel == "shared_prefix_int8_attention":
        pruned_bts = {r.params["batch_tile"] for r in pruned}
        assert pruned_bts == {32}, "Expected batch_tile=32 pruned (max supported is 16)"
        assert len(valid) == 4 and len(pruned) == 2
    elif kernel == "block_attn_res":
        assert len(valid) == 2 and len(pruned) == 0
    elif kernel == "w4a8_moe_gate_up_situ":
        assert len(valid) == 12 and len(pruned) == 0
        zero_temp = [r for r in valid if r.temp_bytes == 0]
        assert len(zero_temp) >= 4, "Expected temp_bytes == 0 on s_tiles=8 W4A8 Gate+Up+SiTU"
    elif kernel == "w4a8_moe_down_rw":
        pruned_bks = {r.params["bk"] for r in pruned}
        assert pruned_bks == {1152}, "Expected bk=1152 pruned ((1152 // 96) % 8 != 0)"
        assert len(valid) == 9 and len(pruned) == 9
        zero_temp = [r for r in valid if r.temp_bytes == 0]
        assert len(zero_temp) >= 3, "Expected temp_bytes == 0 on s_tiles=8 W4A8 Down+RW"
    elif kernel == "blockspec_far_splitk_v3":
        assert len(valid) == 18 and len(pruned) == 0


def test_zz_print_complete_aot_pruned_matrix():
    """Print consolidated $0 Mosaic TPU v5p pruned candidate matrix across all 13 spaces."""
    if len(_ALL_AOT_RESULTS) < len(EXPECTED_KERNELS):
        pytest.skip("Consolidated matrix prints when full test module is executed")

    total_all = 0
    total_valid = 0
    total_pruned = 0
    valid_by_kernel: dict[str, int] = {}

    print("\n" + "=" * 96)
    print("COMPLETE $0 MOSAIC TPU v5p AOT PRUNED CANDIDATE MATRIX (ALL 13 INKLING 2 SMALL SPACES)")
    print("=" * 96)
    for k in EXPECTED_KERNELS:
        res_list = _ALL_AOT_RESULTS[k]
        v_list = [r for r in res_list if r.valid]
        p_list = [r for r in res_list if not r.valid]
        valid_by_kernel[k] = len(v_list)
        total_all += len(res_list)
        total_valid += len(v_list)
        total_pruned += len(p_list)
        code_min = min(r.code_bytes for r in v_list if r.code_bytes is not None)
        code_max = max(r.code_bytes for r in v_list if r.code_bytes is not None)
        temp_max = max(r.temp_bytes for r in v_list if r.temp_bytes is not None)
        roof_min = min(r.roofline_us for r in v_list)
        roof_max = max(r.roofline_us for r in v_list)
        print(
            f"  {k:<32s} | valid={len(v_list):2d}/{len(res_list):<2d} (pruned={len(p_list):2d}) | "
            f"code={code_min:>6d}..{code_max:<7d} B | max_temp={temp_max:>8d} B | "
            f"roof={roof_min:6.1f}..{roof_max:<8.1f} us"
        )
        for pr in p_list:
            print(f"      [PRUNED] {pr.variant_key} B={pr.batch_bucket} {pr.params} -> {pr.error}")

    est_stage2_s = estimate_live_sweep_seconds(EXPECTED_KERNELS, valid_counts=valid_by_kernel)
    est_stage3_s = len(XLA_FLAG_PRESETS) * 20.0
    print("-" * 96)
    print(
        f"  TOTAL: {total_valid}/{total_all} AOT-VALID, {total_pruned} PRUNED @ $0 | "
        f"Est live v5p-8 sweep: Stage 2 ~{est_stage2_s / 60.0:.1f} min + "
        f"Stage 3 XLA ~{est_stage3_s / 60.0:.1f} min = {(est_stage2_s + est_stage3_s) / 60.0:.1f} min"
    )
    print("=" * 96)

    assert total_all == 213
    assert total_valid > 0
    assert total_pruned >= 22
