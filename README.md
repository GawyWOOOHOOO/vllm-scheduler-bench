# vLLM prefill scheduling benchmark

This study tests a prefill admission cap against tuned stock vLLM. The experiment uses Qwen3-0.6B in FP16 on one RTX 2080 Ti, with the same vLLM V0 revision and execution settings in both arms.

## Tuned-stock result

Stock and patched vLLM each received the same eight-configuration search on separate calibration traffic. Both chose a 1,024-token batch budget and a 64-sequence cap with chunked prefill. The experiment measured **9,984 request executions**, including **6,912 held-out executions** across two workload mixes and six offered request rates.

**Tuned stock is the better choice for this setup.** Observed goodput ranges overlapped in 11 of 12 workload and load combinations. At 64 offered requests/s in the prefill-heavy workload, the cap reduced goodput from **8.64 to 6.92 requests/s** while adding **313 ms** to p95 time to first token and shortening gaps between streamed events. Goodput counts requests that meet both latency targets. The experiment used finite replay windows with three repetitions per condition.

[Findings and reproduction commands](docs/load-sweep-v2/findings.md) · [Protocol](docs/load-sweep-v2/protocol.md) · [Held-out results](docs/load-sweep-v2/measured/report.md) · [Compact measurements](docs/load-sweep-v2/measured/results.json)

![Prefill-heavy load curves](docs/load-sweep-v2/measured/load-curves-prefill-heavy.png)

## Earlier pilot and scheduler patch

The [initial pilot](docs/measurement-notes.md) compared static and adaptive prefill caps with a fixed stock configuration. The patch limits how many uncached tokens from waiting prompts enter a scheduling step. Already-admitted partial prefills and decoding retain upstream scheduling. The [policy details](scheduler_policy/README.md) describe the cap and aging rule, and the [patch](patches/v0.8.5.post1-new-prefill.patch) shows the implementation. See also the [separate compatibility diagnostics](docs/load-sweep-v1/compatibility.md).

## CPU validation

Python 3.10+ and Git are sufficient; no GPU libraries are required.

```bash
mkdir -p work
git clone --depth 1 --branch v0.8.5.post1 https://github.com/vllm-project/vllm.git work/vllm
test "$(git -C work/vllm rev-parse HEAD)" = 3015d5634e74d59704e2b39bab0dbe2e6f86a38a
python3 -m unittest discover -s tests -v
python3 scripts/apply_patch.py work/vllm --check
```

Fetch upstream before testing: integration tests compile the actual patched scheduler method with stubbed resource management; they skip without the pinned source. Tests cover default/static/adaptive admission, aging and its ablation, budget preservation, cache-block rounding, patch integrity, exact replay budgets, failures, objectives, and short/long cohorts. They do not substitute for an end-to-end GPU experiment.

## GPU reproduction

Use a new project-specific directory on a Linux x86_64 GPU host. Copy this repository there. Do not reuse an existing experiment environment. The setup script creates a local virtual environment and installs the official CUDA 12.1 vLLM wheel. On Ubuntu 22.04 with Python 3.10, it also extracts missing development headers into `runtime-headers/` for Triton; it does not install a system package. The measured host used a private project environment on local disk, linked from the project directory, to avoid slow shared-filesystem installation. Its Torch dependency may carry a different CUDA minor runtime; runtime versions and actual compatibility are recorded by the experiment. Driver-reported CUDA is a capability indicator, not the installed runtime.

```bash
bash scripts/bootstrap_remote.sh
venv/bin/python scripts/fetch_model.py
mkdir -p data
curl -fL https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv -o data/azure-conv.csv
venv/bin/python scripts/run_experiment.py --gpu 0 --phase train --azure data/azure-conv.csv
# Inspect training results and selection.json before beginning held-out evaluation.
venv/bin/python scripts/run_experiment.py --gpu 0 --phase test --azure data/azure-conv.csv
venv/bin/python scripts/summarize_results.py --results work/results --config configs/experiment.json --output-dir docs
```

Use `--resume` after interruption to skip complete arms with matching manifests and runtime. The report generator refuses incomplete matrices, checks paired manifests and training-only selection, and records hashes of the raw evidence.

The runner binds only `127.0.0.1:18091`, checks GPU memory before each arm, holds a project GPU lock, starts one server at a time, and stops its server on completion or errors. A project lock does not coordinate unrelated users: respect lab allocations and inspect `nvidia-smi` first. All data, environments, caches, weights, and raw results stay outside version control. Retain the small runtime lockfile and report for reproducibility.

## Experiment contract

[configs/experiment.json](configs/experiment.json) fixes the design before measurement:

- Same pinned weights, FP16 precision, seed, context 2,048, batch token budget 2,048, sequence cap 64, eager execution, and GPU for every arm. Prefix caching is disabled.
- Baselines: native V0 default scheduling; upstream chunked prefill without this throttle; static new-prefill caps 128, 256, and 512 tuned on training only. The selected static cap maximizes training fulfillment, breaking ties by aggregate p95 TTFT.
- Adaptive parameters are fixed before training. Held-out evaluation includes aging disabled as an ablation. Two test repetitions reverse arm order on the second pass.
- Synthetic steady, bursty, and long-prefill scenarios use separate deterministic train/test seeds. Azure train rows `[0,48)` and test rows `[256,304)` are disjoint. Original relative arrival offsets are scaled by 0.1 for this small model. Input/output lengths are clipped at 1,536/128; every clipped request retains original lengths in the manifest.
- Each arm receives identical manifest contents and exact input token IDs/output budgets. `ignore_eos` forces the output length. Prompts are synthetic vocabulary tokens, not natural language tasks.
- Objectives fixed in advance: TTFT ≤ 1,000 ms and every observed stream ITL ≤ 100 ms for a request to count as fulfilled. Failed, timed-out, and wrong-budget requests stay in the fulfillment denominator.

The harness imports the pinned upstream `benchmarks/backend_request_func.py` OpenAI completion stream function. It replaces upstream arrival sampling with exact manifest offsets, preserving failure outcomes and per-request timing. The upstream `benchmark_serving.py` is also run as a separate smoke/throughput check; its generated traffic is not used to select the policy.

Metrics: p95 TTFT (including client dispatch lateness), p95 observed ITL pooled over successful response events, p95 per-request maximum ITL, fulfilled/total requests, failures, output tokens/s, requests/s, fulfilled requests/s, and latency, fulfillment, failures, and token totals by short/long cohort. Percentiles use linear interpolation and successful exact-budget requests. SSE event timing may differ from individual token timing if transport coalesces events; this is not a GPU kernel latency measurement. Full manifests, raw per-request measurements, runtime metadata, and hashes accompany private raw results under `work/results/`. The tracked report exports selected GPU model, memory, driver, software/configuration checksums, and measurements; it excludes hostnames, user paths, PIDs, GPU UUIDs, and other lab workloads.

## Data and scope

[Azure's 2024 LLM inference trace](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md) supplies invocation timestamps, context lengths, and generated lengths. It contains no prompt text. This project synthesizes prompts and adapts lengths and timing to one small GPU; it does not reproduce Azure service performance or assess output quality. Data attribution: Jovan Stojkovic et al., *DynamoLLM: Designing LLM Inference Clusters for Performance and Energy Efficiency*, HPCA 2025; data licensed CC BY by its publisher.

[Versioned GPU installation documentation](https://docs.vllm.ai/en/v0.8.5.post1/getting_started/installation/gpu.html) and [current serving benchmark reference](https://docs.vllm.ai/en/stable/cli/bench/serve/) provide background. This release uses the pinned source's benchmark script and flags, rather than assuming the modern `vllm bench serve` CLI exists in the older version.

The measured report retains baseline wins and inconclusive results. A small single-GPU study cannot establish general gains across architectures, model sizes, production traces, or heavy resource contention.

## Frozen second-model validation

A bounded follow-up used pinned **SmolLM2-360M-Instruct** (`LlamaForCausalLM`) with two newly frozen workload mixes and two matched repetitions. The inherited 512-token cap and stock chunked prefill both fulfilled **192/192 requests per arm**, with zero errors. The cap lowered burst p95 ITL from **42.34 to 35.15 ms** while raising p95 TTFT from **242.30 to 270.88 ms**. Light-traffic TTFT also increased. This is a measured latency tradeoff, with no target-attainment gain on this pass.

See the [frozen protocol](configs/validation-v1.json), [validation report](docs/validation-v1/validation-report.md), and [interpretation and limits](docs/validation-v1/interpretation.md). Prior-release artifacts remain unchanged. From an already configured GPU project directory:

```bash
venv/bin/python scripts/run_validation.py fetch
venv/bin/python scripts/run_validation.py run --gpu 0 --results work/validation-reproduction
venv/bin/python scripts/run_validation.py report --results work/validation-reproduction --output work/validation-reproduction-report
```

The runner refuses an existing result directory to preserve evidence. At that checkpoint, the CPU suite had 32 tests, including frozen-workload checks and validation of paired reports, all-error outcomes, cohort identity, timing values, GPU identity, and sanitized exports.

The public history uses reviewed release snapshots. Source revisions in the reports record the local measurement history.
