# Second-model validation

Model: `HuggingFaceTB/SmolLM2-360M-Instruct` revision `a10cc1512eabd3dde888204e902eca88bddb4951`; LlamaForCausalLM, FP16. Protocol frozen before measurement; no test tuning. Prior release unchanged.

Each cell averages two per-run p95s or rates. Targets: TTFT ≤ 1000 ms and every observed stream ITL ≤ 100 ms. Errors and wrong output budgets remain in the fulfillment denominator. ITL is upstream SSE-event spacing.

| Workload | Arm | Requests | Fulfilled | Errors | Mean p95 TTFT ms | Mean p95 ITL ms | Output tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| interactive-light | chunked-default | 96 | 96 (100.0%) | 0 (0.0%) | 58.69 | 24.29 | 291.50 |
| interactive-light | static-512 | 96 | 96 (100.0%) | 0 (0.0%) | 70.52 | 24.07 | 291.20 |
| decode-heavy-burst | chunked-default | 96 | 96 (100.0%) | 0 (0.0%) | 242.30 | 42.34 | 1690.48 |
| decode-heavy-burst | static-512 | 96 | 96 (100.0%) | 0 (0.0%) | 270.88 | 35.15 | 1683.40 |

Counts, short/long cohort outcomes, individual repeats, model/runtime hashes and sampled contention checks are in [validation-results.json](validation-results.json). Warmup traffic is excluded. Full workload warmups ran for each arm before its measured cases. Two repetitions on one shared host are exploratory; no statistical significance or production generalization is claimed. Prompts are synthetic token IDs; this does not measure answer quality.

Reproduce from a configured GPU project directory:

```bash
venv/bin/python scripts/run_validation.py fetch
venv/bin/python scripts/run_validation.py run --gpu 0
venv/bin/python scripts/run_validation.py report
```
