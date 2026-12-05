# Compatibility checks and version scope

Checked December5,2026 on RTX2080Ti(SM7.5), driver545.23.08, Linux/Python3.10.
These checks precede the frozen calibration/held-out matrix. They are not policy
comparisons and are excluded from the load curves.

The new pristine v0.8.5.post1+cu121 environment passes8/8 exact-budget requests
(128 output tokens) after a separate8-request warmup. The smoke has p95TTFT72.6ms
and p95 observed SSE spacing51.1ms; metrics settle and the selected device returns
idle. The source is pristine upstream, rather than patched bytes in default mode.

The practical newer candidate v0.9.2+cu118 uses official hash-pinned artifacts,
Torch2.7.0+cu118, XFormers0.0.30 and Triton3.3.0. It starts and loads the same
pinned model in V0, FP16, XFormers, with chunked prefill enabled and prefix caching
disabled. Its first warmup fails8/8 requests with zero reported output tokens.
The engine aborts compilation in `vllm/attention/ops/prefix_prefill.py`:

```text
Unsupported conversion from f16 to f16
LLVM ERROR: Unsupported rounding mode for conversion.
ConvertTritonGPUToLLVM; PassManager::run failed
```

This observed failure matches [Triton issue6698](https://github.com/triton-lang/triton/issues/6698)
and [vLLM issue17639](https://github.com/vllm-project/vllm/issues/17639), which
describe RTX2080Ti/Qwen3 failures after the Torch2.7/Triton3.3 upgrade. A related
[Triton fix7585](https://github.com/triton-lang/triton/pull/7585) merged on July22,
2025; this experiment does not assume that an arbitrary newer dependency mix
contains it. Torch's exact Triton dependency is not overridden for a benchmark
reference. The failed warmup and full compiler log are retained privately; the
public compact record retains counters, diagnostics and the log checksum.

Disabling both chunking and prefix caching can avoid this specific path: pinned
v0.9.2's [metadata construction](https://github.com/vllm-project/vllm/blob/a5dd03c1ebc5e4f56f3c9d3dc0436e9c582c978f/vllm/attention/backends/utils.py#L182)
and [XFormers dispatch](https://github.com/vllm-project/vllm/blob/a5dd03c1ebc5e4f56f3c9d3dc0436e9c582c978f/vllm/attention/backends/xformers.py#L568)
then select the native XFormers prefill route. A separate diagnostic subsequently
verified this route:8 warmup plus8 measured requests all completed exact budgets;
the measured requests produced128 tokens with zero request failures. Only2/8 met
the frozen latency targets, so this is functional compatibility, not an SLO win.
The [native diagnostic record](newer-native-diagnostic.json) preserves its
configuration, outcomes and metrics. This changes scheduler mode and uses
batch2048/seq64 rather than the selected1024/64 chunked control, so it cannot
substitute for the same-flags newer reference or isolate an engine-version gain.

There is no blanket claim that Turing or newer vLLM is unsupported. Current
v0.34.0 still lists SM7.5 in its
[release build architecture list](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/.buildkite/release-pipeline.yaml#L9).
Its [package metadata](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/pyproject.toml#L32)
requires Python≥3.11, and its
[published release](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)
uses CUDA13. NVIDIA's
[CUDA compatibility table](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)
requires driver≥580 for CUDA13, beyond this host's driver545. That packaging
constraint was established from metadata; v0.34 was not installed or runtime-tested.

V0 was [removed in v0.11.0](https://github.com/vllm-project/vllm/releases/tag/v0.11.0).
The primary causal result is therefore explicitly a pinned V0/Turing study.
It does not establish performance on current V1, Hopper/Blackwell, alternative
attention backends or a patched newer engine. The frozen protocol includes a
newer curve only after a successful matching smoke; the failed candidate is not
silently converted into a benchmark reference.

The exact resolved newer diagnostic environment is frozen in
[`requirements-newer-measured.txt`](../../configs/requirements-newer-measured.txt);
`bootstrap_load_sweep.sh newer` installs that measured lock. The smaller
`requirements-newer-cu118.txt` preserves the original wheel-selection inputs.
