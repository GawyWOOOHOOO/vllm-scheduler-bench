# Validation interpretation

The fixed 512-token admission cap did **not increase target attainment** on this second checkpoint. All 384 measured requests fulfilled both targets and completed exact output budgets, with zero errors, across both arms and two new workloads. The earlier Qwen3 study's static-cap result does not establish a general improvement across model/workload combinations.

The protocol and workload hashes were frozen in commit `804b58f` before collecting results. The checkpoint was SmolLM2-360M-Instruct revision `a10cc1512eabd3dde888204e902eca88bddb4951`, using the pinned vLLM implementation of `LlamaForCausalLM`. It loaded successfully on one RTX 2080 Ti; no fallback was used. Parameters, thresholds, or workloads were not tuned after seeing second-model measurements. The fixed 512-token cap was inherited from the original training selection. Both arms enabled chunked prefill, with the default mode preserving stock scheduling behavior.

| Case | Fixed-cap difference versus stock |
|---|---|
| Light interactive traffic | Mean per-run p95 TTFT increased from 58.69 to 70.52 ms (+20.2%); p95 ITL was essentially unchanged at 24.29 versus 24.07 ms. Output throughput was 291.50 versus 291.20 tokens/s. |
| Decode-heavy bursts | Mean per-run p95 ITL decreased from 42.34 to 35.15 ms (−17.0%), while p95 TTFT increased from 242.30 to 270.88 ms (+11.8%). Output throughput was 1,690.48 versus 1,683.40 tokens/s. |

Each arm/workload cell contains 96 requests: two matched 48-request repetitions. Arm order and workload order were reversed in the second repetition. There were 384 measured requests and a further 384 full-workload warmup requests; warmups are excluded from the metrics. No additional policy or load iterations were run. Both short and long cohorts reached 100% fulfillment; the compact results retain their separate latency metrics and individual repeats.

The light workload sends eight requests/s, with 75% short prompts and 32/64-token output budgets. The burst workload uses four groups of 12 requests, 2 ms intra-burst spacing, groups 0.30 s apart, 50% long prompts, and 128-token output budgets. Prompts are newly seeded synthetic vocabulary-token sequences, not production questions or a quality evaluation. Both unchanged objectives must hold per request: TTFT ≤ 1,000 ms, including dispatch lateness, and every observed stream interval ≤ 100 ms. Reported p95s average two per-run percentiles; they are not percentiles over combined repetitions. SSE-event spacing is an approximation to token timing.

All eight post-run snapshots contained exactly one selected-device compute process, matching the engine launched for that arm. No selected-GPU contention was observed at those checks. This does not establish continuous device exclusivity or CPU/I/O isolation on a shared host. The selected device had 11,264 MiB VRAM and driver 545.23.08; software versions and model/source checksums are in the sanitized results. The runner stopped its server after each arm; the final selected-GPU check showed 2 MiB allocated and 0% utilization.

The deployment implication is workload-specific: this pass provides no attainment benefit that would justify enabling the cap as a general default. It does show a burst ITL/TTFT tradeoff for a latency budget decision. Two repetitions and a small second model do not establish statistical significance or production performance. Higher pressure might change the outcome, but it was not tested in this frozen pass.

See [the metric table and reproduction commands](validation-report.md), [compact evidence](validation-results.json), and the repository's `configs/validation-v1.json` for the full protocol. The original `v0.1.0` report, results, model configuration, and scheduler patch remain unchanged.
