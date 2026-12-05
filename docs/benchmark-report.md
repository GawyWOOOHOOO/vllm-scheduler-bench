# Adaptive prefill admission benchmark

Measured held-out results; static cap selected exclusively from the separate training windows.

Pinned vLLM `v0.8.5.post1` (`3015d5634e74d59704e2b39bab0dbe2e6f86a38a`), model `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca`, FP16, one GPU.
Selected static cap: **512 tokens**. Each held-out case has 2 repetitions per arm; the second repetition reverses arm order.

TTFT objective: 1000 ms; every observed inter-token interval objective: 100 ms. Fulfillment requires successful completion of the full output budget and both objectives. Failures remain in the denominator. TTFT includes client dispatch lateness.

Reported p95 values are means of per-run p95 values; ITL samples are pooled across successful requests within each run. Throughput columns average the individual run rates. Request-max ITL first takes each successful request's largest observed interval, then its p95 within each run; this exposes stalls hidden by pooled event p95. These are not percentiles over combined repetitions.

| Case | Arm | Fulfilled / requests | Failures | Mean p95 TTFT ms | Mean p95 ITL ms | Mean p95 request-max ITL ms | Output tok/s | Fulfilled req/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| steady | adaptive | 96/96 | 0 | 201.09 | 55.91 | 77.99 | 968.41 | 15.13 |
| steady | adaptive-no-aging | 96/96 | 0 | 161.71 | 54.62 | 75.37 | 1013.45 | 15.84 |
| steady | chunked-default | 96/96 | 0 | 115.66 | 58.87 | 75.79 | 948.74 | 14.82 |
| steady | native-default | 4/96 | 0 | 128.59 | 27.36 | 1183.58 | 975.46 | 0.66 |
| steady | static-512 | 96/96 | 0 | 125.39 | 42.53 | 63.93 | 1012.86 | 15.83 |
| bursty | adaptive | 96/96 | 0 | 424.96 | 56.82 | 76.85 | 966.97 | 15.11 |
| bursty | adaptive-no-aging | 96/96 | 0 | 399.56 | 56.04 | 77.49 | 1038.41 | 16.23 |
| bursty | chunked-default | 96/96 | 0 | 244.82 | 56.02 | 89.15 | 1036.95 | 16.20 |
| bursty | native-default | 21/96 | 0 | 241.16 | 33.88 | 277.29 | 1072.33 | 3.64 |
| bursty | static-512 | 96/96 | 0 | 255.58 | 56.86 | 79.37 | 1100.78 | 17.20 |
| long-prefill | adaptive | 51/96 | 0 | 612.80 | 79.63 | 96.81 | 825.84 | 7.22 |
| long-prefill | adaptive-no-aging | 96/96 | 0 | 579.03 | 79.54 | 83.52 | 870.43 | 13.60 |
| long-prefill | chunked-default | 10/96 | 0 | 387.26 | 95.43 | 108.40 | 871.38 | 1.42 |
| long-prefill | native-default | 4/96 | 0 | 282.87 | 28.49 | 1190.85 | 925.34 | 0.60 |
| long-prefill | static-512 | 96/96 | 0 | 450.95 | 76.63 | 84.43 | 886.74 | 13.86 |
| azure | adaptive | 0/96 | 0 | 2296.88 | 97.68 | 111.16 | 647.80 | 0.00 |
| azure | adaptive-no-aging | 36/96 | 0 | 2446.23 | 78.25 | 86.32 | 647.02 | 3.50 |
| azure | chunked-default | 4/96 | 0 | 2257.42 | 98.19 | 111.62 | 628.21 | 0.38 |
| azure | native-default | 0/96 | 0 | 2180.49 | 35.64 | 1711.76 | 632.82 | 0.00 |
| azure | static-512 | 38/96 | 0 | 2410.16 | 78.57 | 88.21 | 620.62 | 3.54 |

## Short and long cohorts

Long prompts have at least 512 input tokens after clipping; all others are short.

| Case | Arm | Cohort | Fulfilled / requests | Failures | Mean p95 TTFT ms | Mean p95 ITL ms |
|---|---|---|---:|---:|---:|---:|
| steady | adaptive | short | 76/76 | 0 | 198.29 | 56.07 |
| steady | adaptive | long | 20/20 | 0 | 217.49 | 52.43 |
| steady | adaptive-no-aging | short | 76/76 | 0 | 160.76 | 54.64 |
| steady | adaptive-no-aging | long | 20/20 | 0 | 181.68 | 54.57 |
| steady | chunked-default | short | 76/76 | 0 | 96.71 | 58.91 |
| steady | chunked-default | long | 20/20 | 0 | 121.77 | 58.73 |
| steady | native-default | short | 2/76 | 0 | 115.89 | 27.32 |
| steady | native-default | long | 2/20 | 0 | 139.29 | 27.40 |
| steady | static-512 | short | 76/76 | 0 | 91.88 | 42.54 |
| steady | static-512 | long | 20/20 | 0 | 134.07 | 42.12 |
| bursty | adaptive | short | 76/76 | 0 | 407.98 | 56.82 |
| bursty | adaptive | long | 20/20 | 0 | 463.00 | 56.76 |
| bursty | adaptive-no-aging | short | 76/76 | 0 | 346.39 | 56.12 |
| bursty | adaptive-no-aging | long | 20/20 | 0 | 417.63 | 55.37 |
| bursty | chunked-default | short | 76/76 | 0 | 227.56 | 56.01 |
| bursty | chunked-default | long | 20/20 | 0 | 244.56 | 57.60 |
| bursty | native-default | short | 19/76 | 0 | 240.07 | 33.89 |
| bursty | native-default | long | 2/20 | 0 | 236.69 | 33.80 |
| bursty | static-512 | short | 76/76 | 0 | 245.85 | 56.87 |
| bursty | static-512 | long | 20/20 | 0 | 268.03 | 54.92 |
| long-prefill | adaptive | short | 21/42 | 0 | 552.04 | 79.65 |
| long-prefill | adaptive | long | 30/54 | 0 | 650.14 | 79.58 |
| long-prefill | adaptive-no-aging | short | 42/42 | 0 | 529.51 | 79.56 |
| long-prefill | adaptive-no-aging | long | 54/54 | 0 | 625.79 | 79.52 |
| long-prefill | chunked-default | short | 2/42 | 0 | 320.39 | 95.88 |
| long-prefill | chunked-default | long | 8/54 | 0 | 404.42 | 94.37 |
| long-prefill | native-default | short | 0/42 | 0 | 242.89 | 28.84 |
| long-prefill | native-default | long | 4/54 | 0 | 291.36 | 28.15 |
| long-prefill | static-512 | short | 42/42 | 0 | 417.55 | 76.96 |
| long-prefill | static-512 | long | 54/54 | 0 | 486.28 | 76.18 |
| azure | adaptive | short | 0/18 | 0 | 2278.94 | 100.14 |
| azure | adaptive | long | 0/78 | 0 | 2277.22 | 96.31 |
| azure | adaptive-no-aging | short | 8/18 | 0 | 2437.11 | 79.50 |
| azure | adaptive-no-aging | long | 28/78 | 0 | 2401.00 | 78.01 |
| azure | chunked-default | short | 1/18 | 0 | 2216.30 | 98.93 |
| azure | chunked-default | long | 3/78 | 0 | 2260.53 | 97.29 |
| azure | native-default | short | 0/18 | 0 | 2177.52 | 86.33 |
| azure | native-default | long | 0/78 | 0 | 2125.54 | 34.31 |
| azure | static-512 | short | 10/18 | 0 | 2356.01 | 80.27 |
| azure | static-512 | long | 28/78 | 0 | 2431.97 | 78.49 |

## Settings where a baseline wins

- steady (overall): native-default wins on mean_run_p95_ttft_ms: 128.59 versus adaptive 201.09.
- steady (overall): native-default wins on mean_run_p95_itl_ms: 27.36 versus adaptive 55.91.
- steady (overall): native-default wins on mean_output_tokens_per_s: 975.46 versus adaptive 968.41.
- steady (overall): chunked-default wins on mean_run_p95_ttft_ms: 115.66 versus adaptive 201.09.
- steady (overall): static-512 wins on mean_run_p95_ttft_ms: 125.39 versus adaptive 201.09.
- steady (overall): static-512 wins on mean_run_p95_itl_ms: 42.53 versus adaptive 55.91.
- steady (overall): static-512 wins on mean_output_tokens_per_s: 1012.86 versus adaptive 968.41.
- steady (short): native-default wins on mean_run_p95_ttft_ms: 115.89 versus adaptive 198.29.
- steady (short): native-default wins on mean_run_p95_itl_ms: 27.32 versus adaptive 56.07.
- steady (short): native-default wins on mean_output_tokens_per_s: 772.24 versus adaptive 766.66.
- steady (short): chunked-default wins on mean_run_p95_ttft_ms: 96.71 versus adaptive 198.29.
- steady (short): static-512 wins on mean_run_p95_ttft_ms: 91.88 versus adaptive 198.29.
- steady (short): static-512 wins on mean_run_p95_itl_ms: 42.54 versus adaptive 56.07.
- steady (short): static-512 wins on mean_output_tokens_per_s: 801.85 versus adaptive 766.66.
- steady (long): native-default wins on mean_run_p95_ttft_ms: 139.29 versus adaptive 217.49.
- steady (long): native-default wins on mean_run_p95_itl_ms: 27.40 versus adaptive 52.43.
- steady (long): native-default wins on mean_output_tokens_per_s: 203.22 versus adaptive 201.75.
- steady (long): chunked-default wins on mean_run_p95_ttft_ms: 121.77 versus adaptive 217.49.
- steady (long): static-512 wins on mean_run_p95_ttft_ms: 134.07 versus adaptive 217.49.
- steady (long): static-512 wins on mean_run_p95_itl_ms: 42.12 versus adaptive 52.43.
- steady (long): static-512 wins on mean_output_tokens_per_s: 211.01 versus adaptive 201.75.
- bursty (overall): native-default wins on mean_run_p95_ttft_ms: 241.16 versus adaptive 424.96.
- bursty (overall): native-default wins on mean_run_p95_itl_ms: 33.88 versus adaptive 56.82.
- bursty (overall): native-default wins on mean_output_tokens_per_s: 1072.33 versus adaptive 966.97.
- bursty (overall): chunked-default wins on mean_run_p95_ttft_ms: 244.82 versus adaptive 424.96.
- bursty (overall): chunked-default wins on mean_run_p95_itl_ms: 56.02 versus adaptive 56.82.
- bursty (overall): chunked-default wins on mean_output_tokens_per_s: 1036.95 versus adaptive 966.97.
- bursty (overall): static-512 wins on mean_run_p95_ttft_ms: 255.58 versus adaptive 424.96.
- bursty (overall): static-512 wins on mean_output_tokens_per_s: 1100.78 versus adaptive 966.97.
- bursty (short): native-default wins on mean_run_p95_ttft_ms: 240.07 versus adaptive 407.98.
- bursty (short): native-default wins on mean_run_p95_itl_ms: 33.89 versus adaptive 56.82.
- bursty (short): native-default wins on mean_output_tokens_per_s: 848.93 versus adaptive 765.52.
- bursty (short): chunked-default wins on mean_run_p95_ttft_ms: 227.56 versus adaptive 407.98.
- bursty (short): chunked-default wins on mean_run_p95_itl_ms: 56.01 versus adaptive 56.82.
- bursty (short): chunked-default wins on mean_output_tokens_per_s: 820.92 versus adaptive 765.52.
- bursty (short): static-512 wins on mean_run_p95_ttft_ms: 245.85 versus adaptive 407.98.
- bursty (short): static-512 wins on mean_output_tokens_per_s: 871.45 versus adaptive 765.52.
- bursty (long): native-default wins on mean_run_p95_ttft_ms: 236.69 versus adaptive 463.00.
- bursty (long): native-default wins on mean_run_p95_itl_ms: 33.80 versus adaptive 56.76.
- bursty (long): native-default wins on mean_output_tokens_per_s: 223.40 versus adaptive 201.45.
- bursty (long): chunked-default wins on mean_run_p95_ttft_ms: 244.56 versus adaptive 463.00.
- bursty (long): chunked-default wins on mean_output_tokens_per_s: 216.03 versus adaptive 201.45.
- bursty (long): static-512 wins on mean_run_p95_ttft_ms: 268.03 versus adaptive 463.00.
- bursty (long): static-512 wins on mean_run_p95_itl_ms: 54.92 versus adaptive 56.76.
- bursty (long): static-512 wins on mean_output_tokens_per_s: 229.33 versus adaptive 201.45.
- long-prefill (overall): native-default wins on mean_run_p95_ttft_ms: 282.87 versus adaptive 612.80.
- long-prefill (overall): native-default wins on mean_run_p95_itl_ms: 28.49 versus adaptive 79.63.
- long-prefill (overall): native-default wins on mean_output_tokens_per_s: 925.34 versus adaptive 825.84.
- long-prefill (overall): chunked-default wins on mean_run_p95_ttft_ms: 387.26 versus adaptive 612.80.
- long-prefill (overall): chunked-default wins on mean_output_tokens_per_s: 871.38 versus adaptive 825.84.
- long-prefill (overall): static-512 wins on fulfilled_fraction: 1.00 versus adaptive 0.53.
- long-prefill (overall): static-512 wins on mean_run_p95_ttft_ms: 450.95 versus adaptive 612.80.
- long-prefill (overall): static-512 wins on mean_run_p95_itl_ms: 76.63 versus adaptive 79.63.
- long-prefill (overall): static-512 wins on mean_output_tokens_per_s: 886.74 versus adaptive 825.84.
- long-prefill (short): native-default wins on mean_run_p95_ttft_ms: 242.89 versus adaptive 552.04.
- long-prefill (short): native-default wins on mean_run_p95_itl_ms: 28.84 versus adaptive 79.65.
- long-prefill (short): native-default wins on mean_output_tokens_per_s: 404.84 versus adaptive 361.30.
- long-prefill (short): chunked-default wins on mean_run_p95_ttft_ms: 320.39 versus adaptive 552.04.
- long-prefill (short): chunked-default wins on mean_output_tokens_per_s: 381.23 versus adaptive 361.30.
- long-prefill (short): static-512 wins on fulfilled_fraction: 1.00 versus adaptive 0.50.
- long-prefill (short): static-512 wins on mean_run_p95_ttft_ms: 417.55 versus adaptive 552.04.
- long-prefill (short): static-512 wins on mean_run_p95_itl_ms: 76.96 versus adaptive 79.65.
- long-prefill (short): static-512 wins on mean_output_tokens_per_s: 387.95 versus adaptive 361.30.
- long-prefill (long): native-default wins on mean_run_p95_ttft_ms: 291.36 versus adaptive 650.14.
- long-prefill (long): native-default wins on mean_run_p95_itl_ms: 28.15 versus adaptive 79.58.
- long-prefill (long): native-default wins on mean_output_tokens_per_s: 520.50 versus adaptive 464.53.
- long-prefill (long): chunked-default wins on mean_run_p95_ttft_ms: 404.42 versus adaptive 650.14.
- long-prefill (long): chunked-default wins on mean_output_tokens_per_s: 490.15 versus adaptive 464.53.
- long-prefill (long): static-512 wins on fulfilled_fraction: 1.00 versus adaptive 0.56.
- long-prefill (long): static-512 wins on mean_run_p95_ttft_ms: 486.28 versus adaptive 650.14.
- long-prefill (long): static-512 wins on mean_run_p95_itl_ms: 76.18 versus adaptive 79.58.
- long-prefill (long): static-512 wins on mean_output_tokens_per_s: 498.79 versus adaptive 464.53.
- azure (overall): native-default wins on mean_run_p95_ttft_ms: 2180.49 versus adaptive 2296.88.
- azure (overall): native-default wins on mean_run_p95_itl_ms: 35.64 versus adaptive 97.68.
- azure (overall): chunked-default wins on fulfilled_fraction: 0.04 versus adaptive 0.00.
- azure (overall): chunked-default wins on mean_run_p95_ttft_ms: 2257.42 versus adaptive 2296.88.
- azure (overall): static-512 wins on fulfilled_fraction: 0.40 versus adaptive 0.00.
- azure (overall): static-512 wins on mean_run_p95_itl_ms: 78.57 versus adaptive 97.68.
- azure (short): native-default wins on mean_run_p95_ttft_ms: 2177.52 versus adaptive 2278.94.
- azure (short): native-default wins on mean_run_p95_itl_ms: 86.33 versus adaptive 100.14.
- azure (short): chunked-default wins on fulfilled_fraction: 0.06 versus adaptive 0.00.
- azure (short): chunked-default wins on mean_run_p95_ttft_ms: 2216.30 versus adaptive 2278.94.
- azure (short): chunked-default wins on mean_run_p95_itl_ms: 98.93 versus adaptive 100.14.
- azure (short): static-512 wins on fulfilled_fraction: 0.56 versus adaptive 0.00.
- azure (short): static-512 wins on mean_run_p95_itl_ms: 80.27 versus adaptive 100.14.
- azure (long): native-default wins on mean_run_p95_ttft_ms: 2125.54 versus adaptive 2277.22.
- azure (long): native-default wins on mean_run_p95_itl_ms: 34.31 versus adaptive 96.31.
- azure (long): chunked-default wins on fulfilled_fraction: 0.04 versus adaptive 0.00.
- azure (long): chunked-default wins on mean_run_p95_ttft_ms: 2260.53 versus adaptive 2277.22.
- azure (long): static-512 wins on fulfilled_fraction: 0.36 versus adaptive 0.00.
- azure (long): static-512 wins on mean_run_p95_itl_ms: 78.49 versus adaptive 96.31.

## Provenance and limitations

Exact configuration, train/test runtime versions, selected GPU model, VRAM and driver, scheduler/policy checksums, manifest hashes, static training scores, cohort counts, and every individual held-out repeat are preserved in [results.json](results.json).
Model weight checksums are recorded at `models/c1899de289a04d12100db370d81485cdf75e47ca/snapshot-sha256.json` in the isolated execution directory; model revision is pinned above.

Reproduce using the commands in the repository README. Azure data: [Azure LLM inference trace 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md), CC-BY; cite Stojkovic et al., *DynamoLLM: Designing LLM Inference Clusters for Performance and Energy Efficiency*, HPCA 2025.

- Two repetitions are exploratory; no statistical significance or production generalization is claimed.
- Prompts are synthetic token IDs. Azure provides arrival timestamps and token lengths, not prompt content; lengths are clipped and time is scaled as configured.
- ITL is upstream SSE event timing, which may differ from per-token timing when events coalesce.
- The aging safeguard relaxes the new-prefill cap after waiting; resource availability prevents a strict end-to-end wait guarantee.
