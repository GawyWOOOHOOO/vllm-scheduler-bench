The implementation tested here is copied into `vllm/core/prefill_policy.py` by
`patches/v0.8.5.post1-new-prefill.patch`. The integration test verifies these
copies match byte for byte, applies the patch to pristine upstream source, and
executes the actual patched scheduler method with CPU stubs.

The cap is an **aggregate uncached token budget for newly admitted waiting
prefills per scheduler iteration**, after upstream running and swapped work.
Existing partial prefills keep the upstream budget and priority. Decode pressure
is the number of decode sequence groups actually scheduled in this iteration;
the benchmark uses one sequence per request. It is not measured GPU time.

Environment variables are read at scheduler initialization:

| Variable (prefix `VLLM_NEW_PREFILL_`) | Default | Meaning |
|---|---:|---|
| `MODE` | `default` | `default`, `static`, or `adaptive` |
| `STATIC_TOKENS` | 256 | Static new-prefill token cap |
| `MAX_TOKENS` | 1024 | Adaptive cap with no scheduled decodes |
| `MIN_TOKENS` | 64 | Adaptive cap floor |
| `TOKENS_PER_DECODE` | 32 | Subtracted from max per scheduled decode group |
| `MAX_WAIT_MS` | 500 | Adaptive aging threshold; 0 disables aging |

Adaptive cap is `max(MIN_TOKENS, MAX_TOKENS - decodes * TOKENS_PER_DECODE)`,
bounded by the upstream remaining token budget. Once the oldest waiting request
reaches `MAX_WAIT_MS`, adaptive mode permits the entire remaining upstream token
budget. This is a bounded throttle duration, **not a bound on request waiting
time**: KV capacity, sequence slots, partial-prefill limits, and upstream ordering
can still postpone admission. Static mode has no aging. Upstream handles prefix
cache block rounding; initialization rejects a configured cap floor smaller
than one block when prefix caching is enabled. Active modes require single-step
chunked prefill; the default mode preserves upstream behavior.

Use `MAX_WAIT_MS=0` for the adaptive aging ablation. This implementation uses
wall-clock arrival timestamps because the pinned V0 scheduler also compares
`metrics.arrival_time` to `time.time()` in `_passed_delay`.
