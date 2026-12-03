# M2: 100K-Context TPU v5p XProf Operating-Point Summary

Measured on 4-chip Cloud TPU `v5p-8` (`rig-tpu-b965a8f2`, `us-central1-a`) via [profile_m2_100k_xprof.py](file:///home/marcos/Documents/dev/infra/torad-tpu/scripts/profile_m2_100k_xprof.py) (`25` timed iterations + `5` XProf trace steps per regime).

## 1. Regime 1 — `B=1` Verify-8 (`q_len=8`) at `100K` Context (`start_pos=99,716`, `nfar=97`)
- **KV traffic (`int8` + aligned scales, `97` far pages)**: `57.21 MB` per chip (`589.8 KB/page`).
- **Standalone `blockspec_far_splitk_pallas`**:
  - `num_splits=1` (`1` TC / `H_kv=2` fills both Megacore TensorCores): **`99.32 µs` on-device median** (`270.3 µs` host-dispatched, `1.024 µs/page`, **`576 GB/s`** achieved).
  - `num_splits=16` (dual-TC split-K): **`119.70 µs` on-device median** (`282.3 µs` host-dispatched, `1.234 µs/page`, `478 GB/s`). Because `H_kv = 2` already assigns one KV head to each of the two TPU v5p Megacore TensorCores at `B=1`, `num_splits=1` avoids split-K reduction overhead at `100K` while higher split counts amortize when `H_kv == 1` or `nfar > 160`.
- **Full `global_paged_attention_v3` (`far + current page + RoPE + gate`)**: **`343.4 µs` median** (`2.75 ms` across all `8` global layers per verify-8 step — `< 6%` of a `~48 ms` `B=1` fused verify-8 step, confirming multi-expert W4A8 MoE weight streaming dominates `B=1` decode).

## 2. Regime 2 — `B=12` Verify-8 (`T=96`) Mixed `nfar` (`[0, 12, 0, 45, 97, 8, 64, 0, 31, 97, 4, 50]`)
- **Active far pages**: `408` live pages vs `1,164` (`12 × 97`) uniform-max pages (`35.05%` live ratio, including `3` `nfar=0` padded slots).
- **Per-split live-page async DMA (`S5` / `K3`) vs uniform `max=97`**:
  - **Mixed `nfar`**: **`555.76 µs` on-device median** (`719.9 µs` host-dispatched).
  - **Uniform `nfar=97`**: **`1,157.78 µs` on-device median** (`1,326.9 µs` host-dispatched).
  - **Measured K3 speedup on mixed `nfar`**: **`2.08×` on-device (`1.84×` end-to-end)**, saving `0.60 ms` per global layer (`4.82 ms` across `8` global layers per step).

## 3. Regime 3 — `Q=2048` Chunked Prefill at `100K` Context (`start_pos=99,716`, `nfar=96`)
- **`n_valid_tokens=2048` (`24/24` query groups active)**: **`5,440.2 µs` (`5.44 ms`) on-device median** (`5.62 ms` host-dispatched) per global layer (`43.5 ms` across `8` global layers).
- **`n_valid_tokens=636` (`8/24` query groups active, `K2` padding skip)**: **`3,647.8 µs` (`3.65 ms`) on-device median** (`3.82 ms` host-dispatched) per global layer (`29.2 ms` across `8` global layers).
- **Measured K2 savings at `n_valid=636`**: **`1.49×` faster** (`-1.79 ms` per global layer = **`-14.34 ms` saved per tail prefill chunk** across `8` global layers, matching the plan's `14.5 ms` analytical estimate).
