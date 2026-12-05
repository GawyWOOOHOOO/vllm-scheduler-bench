# Tuned-stock load sweep

Protocol: `tuned-stock-load-sweep-v2`. The complete fresh calibration matrix contains 8 candidates per family and 96 measured cases. Held-out evidence contains 3 arms × 3 repeats, totaling 108 cases. These counts are derived from the frozen protocol and validated files.

Calibration-only selection is recomputed from every candidate, mix and offered load. Held-out requests never participate in selection. The native configured default is a reference; the causal patch comparison uses exactly the tuned stock knobs and old engine version.

| Role | Arm | Batch tokens | Sequence cap | Chunked prefill |
| --- | --- | ---: | ---: | --- |
| stock configured default | stock-default | 2048 | 256 | False |
| tuned stock | stock-tuned | 1024 | 64 | True |
| deployment patch / patch at stock knobs | patch-tuned | 1024 | 64 | True |

## Held-out causal comparison

Means below are over three measurements of the same finite window. Brackets show the full observed range; they are not confidence intervals. Throughput denominators include response draining. TTFT includes dispatch lateness. ITL measures SSE-event spacing, not GPU kernel or individual-token latency.

| Mix | Offered RPS | Stock goodput [min,max] | Patch goodput [min,max] | Goodput comparison | Patch−stock p95 TTFT ms | Patch−stock p95 SSE ITL ms |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| decode-heavy | 4 | 3.518 [3.513,3.527] | 3.341 [2.976,3.529] | stock; ranges overlap | +1.68 | -0.19 |
| decode-heavy | 8 | 6.157 [6.140,6.174] | 6.173 [6.153,6.185] | patch; ranges overlap | -0.56 | -0.04 |
| decode-heavy | 16 | 7.193 [2.373,9.676] | 9.679 [9.646,9.708] | patch; ranges overlap | -41.08 | +0.71 |
| decode-heavy | 32 | 12.910 [12.788,13.087] | 13.066 [13.020,13.090] | patch; ranges overlap | +3.18 | +0.05 |
| decode-heavy | 64 | 15.675 [15.477,15.877] | 15.901 [15.803,15.974] | patch; ranges overlap | -2.08 | -0.70 |
| decode-heavy | 128 | 17.439 [17.280,17.589] | 17.286 [17.166,17.363] | stock; ranges overlap | +75.49 | -0.29 |
| prefill-heavy | 4 | 3.900 [3.897,3.903] | 3.898 [3.895,3.900] | stock; ranges overlap | +17.33 | -9.90 |
| prefill-heavy | 8 | 7.487 [7.479,7.492] | 7.482 [7.477,7.487] | stock; ranges overlap | +21.23 | +4.16 |
| prefill-heavy | 16 | 13.787 [13.766,13.812] | 13.777 [13.774,13.780] | stock; ranges overlap | +65.78 | -6.63 |
| prefill-heavy | 32 | 14.329 [7.731,18.440] | 10.287 [9.513,10.682] | stock; ranges overlap | +211.03 | -7.24 |
| prefill-heavy | 64 | 8.643 [7.976,9.005] | 6.921 [6.883,6.960] | stock; ranges disjoint | +313.24 | -8.26 |
| prefill-heavy | 128 | 4.558 [1.610,7.556] | 5.148 [4.049,6.154] | patch; ranges overlap | +296.58 | -6.21 |

Across 12 offered-load/mix cells, observed mean causal goodput favors patch in 5, stock in 7, and ties in 0. These counts describe this frozen matrix; the latency columns retain tradeoffs. Held-out request failures: 0.

## Deployment and reference tradeoffs

Every count below compares an arm with tuned stock across the same load/mix cells. Higher/lower means are descriptive; no significance or independent-workload claim is made. Per-cell deltas and observed-range overlap are retained in paired_comparisons.

| Arm role | Goodput higher / lower / tied | p95 TTFT lower / higher / tied | p95 SSE ITL lower / higher / tied | Output TPS higher / lower / tied |
| --- | ---: | ---: | ---: | ---: |
| stock configured default | 1 / 11 / 0 | 4 / 8 / 0 | 6 / 6 / 0 | 2 / 10 / 0 |
| deployment patch / patch at stock knobs | 5 / 7 / 0 | 3 / 9 / 0 | 9 / 3 / 0 | 5 / 7 / 0 |

Goodput fulfillment requires an exact-budget success, TTFT ≤ 1,000 ms and every observed SSE interval ≤ 100 ms. Successful-request p95 SSE ITL can hide a failing request's maximum interval; per-request-max ITL, all failures and cohort denominators remain in results.json.

All load curves and deployment/reference arms are retained in load_cells and individual case summaries. When the independently tuned patch chooses different knobs, its deployment curve is separate from the patch-at-stock causal curve. A newer engine reference, when present, passed compatibility smoke and inherits stock's knobs; it is not independently tuned or a causal engine-version comparison.

Prometheus deltas and time-weighted queue gauges are validated against raw snapshots/samples. Scrapes are non-atomic, cadence can slip, and all-prefill/iteration histograms cannot isolate this patch's new-prefill throttle activation. The experiment does not infer a GPU kernel mechanism from those aggregates. Resource snapshots do not prove continuous exclusivity on a shared host.

Compact request outcomes, exact manifests and sampled telemetry are in request-traces.json.gz; source files have SHA-256 fingerprints in results.json. Raw URLs, commands, paths, PIDs, UUIDs and error text are excluded from exported evidence.
