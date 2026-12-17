# Long-context Claude Code (FAIL)

Sessions: 1. Minimum required input per request: 200,000 tokens.
Source: [NVIDIA Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces), CC BY 4.0. Each fresh client received one quoted public transcript prefix; see the JSON report for attribution and revision.
Server decode per API stream: median 346.15, peak 420.92 tok/s (4 calls, excluding prefill and queue time).
Aggregate server decode: 247.1 tok/s across the whole run (includes prefill and tool waits). Client display rate: not verified.
Completed prompt tokens: 1,060,371, including 1,033,216 reused.
Requested clients: 1. Peak occupied decode rows: 1. TTFT p50: 899.1 ms.
DSpark drafts accepted per row: 2.344920688491394. Tokens including anchor per row: 3.344920688491394.

## Checks

- **[PASS] `telemetry_valid`**: `start=True end=True valid_samples=42 failed_scrapes=0 slo_populated=True d_tok=+19822/+27155` (target: valid start/end + >=1 storm sample + 0 failed scrapes + populated SLO)
- **[PASS] `health_always_200`**: `0 drops (46 polls)` (target: 0 drops)
- **[PASS] `watchdog_and_canary_healthy`**: `wd=True canary=True nans=0` (target: all true, 0 nans)
- **[FAIL] `metrics_scrape_nonblocking`**: `p99=1062.6 ms` (target: < 500 ms (work blocked >3000 ms))
- **[PASS] `workload_fidelity_verified`**: `all lane prompt targets, Read tool calls, and prefix cache hits verified` (target: every lane hits intended token scale & Read tool calls)
- **[PASS] `cold_starvation_eliminated`**: `cold_max=0 ms` (target: < 25,000 ms)
- **[PASS] `measured_decode_overlap`**: `requested=1, peak occupied=1, overlapping steps=0` (target: one real decode row, or at least two measured clients emitting in the same step)
- **[PASS] `server_traffic_correlated`**: `routing=ok; srv d_dec=19,822 vs seat_out=19,826; srv input=1,060,371 vs seat_input=1,060,371; srv d_req=4 vs seat_calls=4` (target: Completed client message IDs, server requests, logical input and output agree)
- **[PASS] `overall_ttft_p95_bounded`**: `peak_p95=1203 ms, end_p95=1202 ms` (target: < 25,000 ms)
- **[PASS] `decode_max_itl_no_20s_stall`**: `peak_p95=25 ms, peak_max=25 ms, end_p95=25 ms` (target: < 3,000 ms)
- **[PASS] `no_heavy_deferral_spinloop`**: `+0` (target: < 200)
- **[PASS] `dspark_active`**: `rows=+5926, emitted/row=3.34` (target: >= 2.0 tokens/row including anchor)
- **[PASS] `zero_failed_claude_turns`**: `0 failed turns, 0 seat errors, 2 tool calls` (target: 0 failed)
- **[PASS] `per_stream_decode_verified`**: `matched` (target: all calls matched and at least one timed decode per client)
- **[PASS] `effective_sampling`**: `temperature, top_p: [(1.0, 1.0)]` (target: [(1.0, 1.0)])

## Per-Seat Results

- **`mini-cc-c1-r1-022142-1`** (`coding`, minimum input `257,113` tok, max_prompt `272,851`): `2/2` storm turns ok, wall ms=[36022.8, 43172.6], completed reads by turn=[1, 1], api_calls=4
  - Server decode by API call: 420.92 tok/s (194 tokens), 276.98 tok/s (8504 tokens), 401.33 tok/s (114 tokens), 290.96 tok/s (11014 tokens)
