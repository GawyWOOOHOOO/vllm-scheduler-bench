# Frozen tuned-stock load-sweep protocol v2

Protocol v2 fixed December 5, 2026, before its fresh calibration and any held-out comparisons. The v1 six-candidate pilot remains intact. This amendment adds the 1,024-token midpoint to both families so the primary stock knob covers every power of two from256 through2048. No held-out outcomes informed the change; only the new full eight-candidate matrix chooses the final knobs.
[Machine-readable design](../../configs/load-sweep-v2.json) is authoritative.
Compatibility smoke traffic is separate from calibration and held-out traffic.
Earlier releases, selections and measured results are preserved.

## Question and causal control

Does an explicit new-prefill admission cap improve SLO-constrained goodput after
the unmodified engine is tuned? The primary revision is vLLM v0.8.5.post1,
commit `3015d5634e74d59704e2b39bab0dbe2e6f86a38a`, on one authorized idle RTX
2080 Ti. Pristine installed scheduler bytes must match upstream SHA-256
`ad1d442f23103658dfcf0666b6e34ec0f9972185be8012d2f9ac4b73347f5a1c`.

The primary stock and patch environments use the same pinned dependency lock.
The runner compares their complete installed-package fingerprints, Python,
Torch/CUDA versions and all vLLM package source/binary files except the two
reviewed patch files and generated Python bytecode caches. It independently reconstructs the expected patched scheduler from the
pristine source and reviewed patch. The patch uses fixed cap512 inherited from
the earlier calibration; this experiment does not retune its cap on held-out
data. Earlier MODE=default arms executed patched scheduler bytes and remain
historical configured controls; the new stock arm uses genuinely pristine code.

Both primary families use pinned Qwen3-0.6B revision
`c1899de289a04d12100db370d81485cdf75e47ca`, FP16, model context2,048, eager V0,
XFormers, GPU memory fraction0.65, seed0 and prefix caching disabled. Model file
hashes are checked against the downloaded snapshot. Only the declared scheduler
knobs and patch differ. No private prompt text or external trace is used here.

## Equal-budget calibration

Each family receives the same eight configurations:

| Built-in knob | Values |
| --- | --- |
| max_num_batched_tokens | 256,512,1024,2048 |
| max_num_seqs | 16,64 |

Chunked prefill is enabled in both families. Other built-in prefill controls
retain pinned-version defaults. At budgets256/512, cap512 can be redundant;
these scientifically useful null candidates remain in the search.

Calibration uses seed1701,32 requests per replay, both mixes and offered rates
4,16,64 requests/s. There are48 measured cells per family,96 total. Candidate
order is shuffled deterministically; stock/patch first alternates by candidate.
Each family selects the largest `sum(fulfilled)/sum(elapsed)` across its six
load/mix replays, then lower mean per-run p95 TTFT, smaller token budget and
smaller sequence cap. Errors remain in denominators. Incomplete/duplicate
matrices are rejected; an all-zero-goodput family fails closed. A single noisy
calibration measurement per cell can select imperfect knobs; held-out data never
changes the selection.

## Held-out controls and traffic

Always include configured native stock reference, tuned stock and independently
tuned patch. If tuned stock and patch choose different knobs, add **patch at the
stock winner's identical knobs**. This is the causal patch pair. Independently
tuned best-versus-best is a deployment comparison. The native reference inherits
V0's batch2048,seq256,chunked-prefill-off defaults while retaining the common
research model/context/precision/eager settings; it is not called a tuned
baseline.

If its separate smoke succeeds, add v0.9.2 CUDA11.8 V0 as a configured newer
reference at the selected stock knobs. It is not independently tuned and does
not isolate an engine-version effect. No older patched/newer stock comparison
will be described as a causal patch result.

Held-out seed2903 differs from calibration. Each replay has64 requests with exact
uniform arrivals `i/offered_RPS`. Offered rates are **4,8,16,32,64,128 requests/s**.
Prompt seeds, request IDs, cohort order and token budgets stay identical across
rates, arms and repeats; only arrivals scale with RPS. Three matched repeats
shuffle/reverse/rotate arm order; load order ascends, reverses and uses a fixed
seeded permutation. Each mix has exact cohort counts, then a seeded shuffle.

| Mix | Short cohort | Long cohort |
| --- | --- | --- |
| decode-heavy | 75%:64 input,128 output tokens | 25%:512 input,128 output |
| prefill-heavy | 50%:64 input,32 output tokens | 50%:1536 input,32 output |

Prompts are deterministic vocabulary IDs in[1000,10000); ignore_eos forces each
response budget. This does not measure answer quality. Each server block first
warms the full phase request count at its highest offered RPS for both mixes;
all warmup requests must complete their exact budgets. Warmups, loading and
between-replay waits are excluded from client elapsed throughput.

## Frozen metrics and finite-window boundaries

A request fulfills only when it succeeds with the exact output budget, TTFT
including client dispatch lag is at most **1,000 ms**, and **every observed SSE
interval is at most100 ms**. Errors, timeouts, drops and budget mismatches remain
in the denominator. The timeout is60 seconds. ITL means upstream SSE-event
spacing, not a direct GPU token or kernel timing. Successful-request/event p95s
use linear interpolation; per-request maximum ITL and failures remain visible.

Goodput is fulfilled requests divided by actual replay elapsed time, including
draining all responses. Report fulfillment, p95 TTFT/SSE ITL, output tokens/s,
dispatch lag, queue metrics and short/long cohorts for every load. These are
finite windows: at128RPS,64 requests arrive over roughly0.49 seconds; at4RPS they
span15.75 seconds. They are not sustained steady-state capacity estimates.
Repeated identical windows are repeated measurements, not independent workloads.
Show individual runs and mean±range over three repeats; do not claim significance.

## Mechanism and resource checks

Whitelisted Prometheus gauges/counters/histograms are scraped at nominal100 ms
cadence, retaining actual offsets, scrape duration and failures. Take settled
snapshots after warmup and measured responses; require zero running/waiting
queues plus stable completion counters before another replay. Reject counter
resets or identity changes. Histogram deltas expose queue/prefill/decode time,
total iteration tokens and preemptions. Prompt counts include continuing partial
prefills; iteration counts include prompt and decode work. They cannot isolate
new-prefill cap activation. Missing observations stay distinct from zero.

Servers bind127.0.0.1 only, disable inherited Prometheus multiprocess directories,
use separate project caches, and run under owned process groups. Idle memory,
utilization and compute-process checks precede each block. Sampled before/after
resource checks reject foreign GPU processes. Project locks do not reserve
hardware against unrelated users, and checks cannot prove continuous exclusivity
or CPU/storage/thermal isolation. Cleanup stops only owned process groups.

Commands, dependency/setup instructions and computed findings will accompany the
validated complete matrix. No held-out results are available when this protocol
is frozen. Source hashes, raw compact traces and immutable calibration selection
are required before any positive claim.
