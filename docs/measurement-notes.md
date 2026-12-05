# Findings from the first measured release

Measured on December 4, 2026. The adaptive admission cap with a 500 ms aging threshold did **not** outperform the tuned static cap on held-out objective attainment. Keep the static cap as the simpler choice for this measured configuration; these results do not establish a universal scheduling recommendation.

| Held-out arm | Fulfilled / requests | Attainment | Failures |
|---|---:|---:|---:|
| Native V0 default | 29/384 | 7.6% | 0 |
| Upstream chunked prefill | 206/384 | 53.6% | 0 |
| Training-selected static cap, 512 tokens | 326/384 | 84.9% | 0 |
| Adaptive cap with aging | 243/384 | 63.3% | 0 |
| Adaptive cap without aging | 324/384 | 84.4% | 0 |

Each arm replays the same 192 held-out requests twice, with reversed arm order on the second pass. Training used 24 runs / 1,152 requests; held-out evaluation used 40 runs / 1,920 requests. All **3,072 measured requests** completed their exact output budgets. Training-only static selection chose 512 after it tied 256 at 166/192 fulfilled requests and won the predeclared TTFT tie-break. The adaptive settings were fixed before measurement.

The static cap's observed advantage over aged adaptive is 83/384 requests, or 21.6 percentage points. Its long-prefill case fulfilled 96/96 requests versus 51/96 for aged adaptive, with mean per-run p95 TTFT 451 ms versus 613 ms. Across cases, short-cohort fulfillment was 204/212 versus 173/212; long-cohort fulfillment was 122/172 versus 70/172. See the [full benchmark report](benchmark-report.md) for per-case latency, throughput, cohort outcomes, and every baseline win; [results.json](results.json) preserves individual repeats and reproducibility hashes.

## What the safeguard changed

Aging removes this policy's new-prefill throttle once the oldest waiting prompt reaches 500 ms. It does not reserve KV capacity or sequence slots, cap existing partial-prefill work, or guarantee end-to-end admission time. CPU integration tests execute the patched upstream scheduling method and verify threshold behavior, restored budgets, cache-block rounding, and an aging-disabled ablation.

In the dense Azure case, aged adaptive fulfilled **0/96**, versus **36/96** without aging and **38/96** for static. Disabling aging reduced mean per-run p95 observed ITL from 97.7 ms to 78.3 ms, while increasing p95 TTFT from 2,297 ms to 2,446 ms. This is an observed latency tradeoff, not evidence that removing safeguards is generally safe. No request starved to the 180 s client timeout in these finite workloads; sustained-load starvation remains untested.

The long-prefill aged result varied from 3/48 to 48/48 across repetitions, while its aging-disabled counterpart reached 48/48 both times. Two repetitions cannot establish statistical significance or distinguish all scheduler, client, thermal, and shared-host effects. The largest per-run p95 client dispatch lag was 85.8 ms; TTFT includes that lateness and raw results retain dispatch measurements. The 100 ms maximum-interval objective makes occasional stalls consequential. Pooled event p95 alone hides these stalls: native default had comparatively low pooled p95 ITL but poor request fulfillment.

## Runtime, contention, and setup checks

The selected device was one NVIDIA GeForce RTX 2080 Ti with 11,264 MiB VRAM and driver 545.23.08. The executed software was Python 3.10.12, vLLM 0.8.5.post1 from the official CUDA 12.1 wheel, Torch 2.6.0+cu124 reporting CUDA 12.4, XFormers 0.0.29.post2, and Transformers 4.51.3. CUDA initialization, model loading, native scheduling, chunked scheduling, and the patched policy all ran successfully on this combination. The [measured dependency lock](../configs/requirements-measured.txt) pins the complete Python environment.

All 64 captured post-run compute-process snapshots showed exactly one process on the selected GPU, matching the engine started for that arm. The runner checked available GPU memory before each arm. These snapshots do not prove continuous exclusivity or CPU/I/O isolation on a shared host. There was no selected-GPU contention observed at the recorded checks. The server was stopped after evaluation; the final selected-device check showed 2 MiB allocated and 0% utilization. Raw machine/process snapshots remain private and ignored; tracked exports omit hostnames, user paths, PIDs, UUIDs, and other workloads.

Initial setup encountered missing `ensurepip` and Python development headers. Pip was bootstrapped into a project environment; matching Ubuntu Python headers were extracted locally without installing a system package. A chunked warmup attempt returned four invalid streams before the headers were available. That setup attempt and its earlier native runs were retained separately as preflight evidence, and the entire final matrix was rerun. Warmup/setup failures are separate from the zero failures in the final measured matrix. A private local-disk environment avoided slow shared-filesystem installation.

The pinned upstream `benchmark_serving.py` also completed two separate eight-request smoke runs, one per phase, with eight successes each. These were tooling checks, not comparative policy evidence, and are excluded from the 3,072-request total. Warmups are also excluded.

## Interpretation limits and next experiment

Azure supplies arrival timestamps and token lengths, without prompt text. This study uses deterministic synthetic vocabulary-token prompts, clips lengths at 1,536 input and 128 output tokens, and scales arrivals by 0.1. The Azure windows contain only 48 requests each: train rows `[0,48)`, test rows `[256,304)`. Their replay spans are approximately 0.192 s and 0.208 s. Clipping affected 19 training inputs and 24 test inputs, plus 9 training outputs and 17 test outputs. The trace checksum and exact counts are in the compact results artifact. This is a small-model stress study, not a reproduction of Azure production service performance or prompt quality.

The policy throttles only waiting-prefill admission. Once admitted, partial prefills retain upstream scheduling. The simple decode-count signal and abrupt aging release can therefore fail to control later prefill interference. That is a plausible explanation to investigate, not a mechanism proven by these measurements. A separate future study should instrument admission-cap activation and kernel timing, use a reserved device/host with more repetitions and longer disjoint windows, and compare a gradual aging allowance. It should preserve these negative results and select new parameters on training data only.
