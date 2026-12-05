# What changes after stock is tuned

The fixed512 new-prefill cap does **not demonstrate a general SLO-goodput gain
over tuned stock** in this study. Both families independently select batch1024,
sequence cap64 and chunked prefill. Their descriptive pooled held-out goodput is
7.442 versus7.404 qualified requests/s. Stock has higher mean goodput in7 of12
load/mix cells, patch in5;11 cells have overlapping observed ranges. These are
three repeated finite windows, not significance tests.

The main concrete regression is prefill-heavy traffic at64 offered requests/s:
stock produces8.643 qualified requests/s versus6.921 for cap512, a **19.93%
reduction**. Each of stock's three observations exceeds each cap observation.
The cap lowers observed SSE spacing while increasing TTFT and queueing. This is
a tradeoff, not evidence for replacing the simpler tuned-stock configuration.

## The comparison that matters

The primary engine is pristine vLLM v0.8.5.post1+cu121, exact source commit
`3015d5634e74d59704e2b39bab0dbe2e6f86a38a`. The causal pair uses the same model
revision, FP16, GPU0, batch1024,seq64, chunked prefill, eager XFormers, disabled
prefix caching and identical request manifests. Only the reviewed scheduler
patch and its policy module differ. Complete dependency fingerprints and all
other vLLM package source/binary files match, excluding generated Python
bytecode caches.

The eight-candidate calibration grid covers batch256/512/1024/2048 × seq16/64
for both families. It uses separate seed1701 and32-request windows; held-out
seed2903 uses64-request windows. There are96 fresh calibration cases and108
held-out cases: **9,984 measured requests, zero request failures and798,720
successful output tokens**. Each family selects one global configuration across
both mixes and calibration rates. This is bounded grid tuning, not a claim of
globally optimal stock parameters at every held-out load or window length.

The [selection and all calibration file hashes](frozen-selection.json) were
[recorded before held-out runs](selection.md). The initial six-candidate pilot
was preserved and excluded; the added1024 midpoint wins both final searches.
No held-out outcome changed knobs, SLOs, counts, seeds, loads or measured code.

| Held-out arm,36 windows each | Qualified / total | Qualified fraction | Pooled qualified requests/s |
| --- | ---: | ---: | ---: |
| Configured native stock reference | 836/2304 | 36.28% | 3.119 |
| Tuned pristine stock | 1969/2304 | 85.46% | 7.442 |
| Cap512 at identical tuned knobs | 1971/2304 | 85.55% | 7.404 |

Pooling mixes and offered rates is descriptive only; per-load curves are the
primary evidence. Native-to-tuned improvement reflects built-in configuration.
The cap's two additional qualified requests across2304 do not establish a
throughput gain: its total replay time is longer, and variability is material.

## Full load curves and retained mixed results

![Decode-heavy load curves](measured/load-curves-decode-heavy.png)

![Prefill-heavy load curves](measured/load-curves-prefill-heavy.png)

Every curve retains all three repeats. Error bars span the observed minimum and
maximum of repeated identical windows, not confidence intervals. Throughput and
goodput include draining the finite queue. At128RPS the64 requests arrive over
about0.49 seconds; at4RPS they span15.75 seconds. These windows are not sustained
steady-state capacity measurements. Native stock is a configured reference,
not the tuned baseline.

Decode-heavy differences are mostly small or variable. The apparent cap win at
16RPS is influenced by one retained stock replay with only16/64 qualified
requests and312ms p95 per-request maximum SSE spacing; the other two stock
replays qualify64/64. Its cause was not profiled, so it cannot be attributed to
the admission cap. It is retained rather than rerun or removed.

For prefill-heavy32RPS, mean goodput favors stock14.329 versus10.287, with
overlapping ranges. At128RPS, the cap's mean5.148 exceeds stock4.558, also with
overlapping ranges. The corresponding cap TTFT is higher. Those corners do not
support a universal improvement claim.

## Mechanism check:64RPS prefill-heavy

| Metric, mean over three repeats unless noted | Tuned stock | Cap512 |
| --- | ---: | ---: |
| SLO goodput | 8.643 req/s | 6.921 req/s |
| Observed goodput range | 7.976–9.005 | 6.883–6.960 |
| Qualified requests, pooled | 90/192 | 78/192 |
| p95 TTFT | 1770ms | 2083ms |
| p95 SSE-event spacing | 64.81ms | 56.54ms |
| Successful output throughput | 589.81 tokens/s | 545.13 tokens/s |
| Time-weighted sampled waiting requests | 17.23 | 19.16 |
| Reported iteration observations, per replay | 84 | 97 |
| Reported prompt+generation tokens, per replay | 53,248 | 53,248 |
| Mean reported tokens per iteration | 633.90 | 548.95 |

The recorded reduction in per-iteration work and SSE spacing accompanies more
iteration observations and greater queueing. This supports an admission/latency
tradeoff. It does not establish a GPU-kernel mechanism. The total-token histogram
includes continuing partial prefills and decode work; the policy only limits
new waiting-prefill admission. Iterations above512 tokens still occur under
cap512, so512 is not an upper bound on total iteration work.

Queue/iteration/prefill/decode counter deltas and all sampled gauges are retained
in [compact results](measured/results.json) and
[request/metric traces](measured/request-traces.json.gz). Counter resets,
identity changes and mismatched outputs are rejected. Actual sample timing and
coverage are retained; the minimum observed gauge coverage is96.57%, with zero
failed scrapes. Scrapes are non-atomic and nominal100ms cadence can slip.

## Runtime, resource budget and correctness

One RTX2080Ti11GB (11,264MiB), driver545.23.08; Python3.10.12, Torch2.6.0+cu124
(runtime CUDA12.4), XFormers0.0.29.post2, Triton3.2.0, Transformers4.51.3. The
wheel's cu121 tag is not treated as the runtime CUDA version. Both causal arms
use the same complete recorded stack and pinned Qwen3-0.6B weights.

Requested GPU memory fraction is0.65; the largest before/after boundary sample
is7,971MiB. This is not a continuous memory-peak measurement or a hard memory-cap
claim. All before/after GPU checks observe one owned compute process and no
foreign process. Project locks do not reserve hardware against unrelated users;
CPU/storage/thermal isolation is not established on the shared machine.

The final matrix sums1336.52 seconds of measured replay time. Its wall span from
protocol creation through the final case write is2791.93 seconds (46.53minutes),
including model loads, warmups, selection gaps and orchestration. Warmup traffic
is excluded from performance statistics:1024 calibration and1152 held-out
warmup requests. The separate2304-request six-grid pilot and compatibility
diagnostics are outside final-matrix counts. These numbers are not pure GPU-active
time or paid-compute costs.

The [execution audit](execution-audit.json) checks all25 server-block logs for
FP16 and eager execution. The logs retain `enable_prefix_caching=None`; in this
pinned V0 source that falsy value selects the naive block allocator at
`core/block_manager.py:95`, so prefix caching is disabled. Raw values and source
semantics are recorded rather than rewriting None as an observed literal False.
The final cleanup check records GPU0 at2MiB/0%, zero compute processes and a free
loopback port18093.

All77 CPU tests pass, including the32 prior tests and new source/environment,
process-group cleanup, real venv isolation, metric parsing, complete-grid
selection, report corruption and full eight-candidate fixture checks. The strict
exporter validates all204 measured cases against exact generated traffic and
recomputed metrics. An independent audit also recomputed all204 summaries from
compressed traces and confirmed source/dependency hashes and privacy checks.

## Compatibility boundary

[Compatibility evidence](../load-sweep-v1/compatibility.md) records a real
v0.9.2+cu118/Torch2.7/Triton3.3 chunked-prefill LLVM failure on this SM7.5 GPU,
matching documented upstream issues. A separate unmodified newer native-prefill
diagnostic then completed8/8 exact budgets, but only2/8 met latency targets.
That changes scheduler mode and is outside the frozen curves. There is no blanket
claim that newer vLLM or Turing is unsupported. Current official CUDA13/Python≥3.11
packaging exceeds this host's driver/Python constraints; current V1 was not tested.
V0 was removed upstream in v0.11, so this result stays scoped to the pinned V0
engine, model and tested finite synthetic windows.

## Reproduce

Use a **new copy** on an authorized Linux x86_64/Python3.10 GPU allocation; leave
prior environments untouched. The new environment names and downloaded source
are ignored by Git.

```bash
bash scripts/bootstrap_load_sweep.sh primary
stock-env/bin/python scripts/fetch_model.py
stock-env/bin/python scripts/run_load_sweep.py smoke --results work/compat-reproduction --gpu 0
stock-env/bin/python scripts/run_load_sweep.py calibrate --results work/sweep-reproduction --gpu 0
stock-env/bin/python scripts/run_load_sweep.py select --results work/sweep-reproduction --gpu 0
# Inspect and preserve selection.json before this step.
stock-env/bin/python scripts/run_load_sweep.py heldout --results work/sweep-reproduction --gpu 0
python3 -m venv work/load-report-env
work/load-report-env/bin/python -m pip install -r configs/requirements-load-report.txt
work/load-report-env/bin/python scripts/report_load_sweep.py \
  --results work/sweep-reproduction --output work/sweep-reproduction-report
```

Use `--resume` only to validate and retain complete cases under the identical
protocol/source/dependency fingerprints; incomplete cases are rerun after full
warmup. The [protocol](protocol.md), [frozen selection](selection.md),
[all per-load rows](measured/report.md), SVG/PNG figures, raw compact traces and
source/runtime hashes provide the audit trail. Earlier release artifacts remain
unchanged. No production-scale, modern-V1, multi-GPU or CUDA-kernel result is claimed.
