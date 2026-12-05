# Frozen calibration selection

Recorded before any held-out run. All96 fresh calibration cells completed:
eight configurations per family, two mixes, three offered rates and32 requests
per cell. Calibration contains3,072 requests and no request errors.

Both families select **max_num_batched_tokens=1024, max_num_seqs=64**, with chunked
prefill enabled. The patch retains its predeclared cap512. Stock scores
192/192 fulfilled requests over30.962 seconds (6.201 fulfilled requests/s pooled
across its six calibration cells); patch scores188/192 over31.090 seconds
(6.047 requests/s). These are calibration measurements, not held-out claims.

The native configured stock reference remains batch2048,seq256,chunking off.
There are three distinct held-out arms. Since both tuning winners coincide,
`patch-tuned` is also `causal_patch`; an additional identical patch-at-stock run
would duplicate the same configuration and is omitted.

The unchanged held-out protocol has three repeats, two mixes and six offered
rates, producing108 measured cases and6,912 requests. No held-out result can
change these knobs or SLO rules.

- Protocol object SHA-256: `0bbe1f8270683e091d6704833aacf930d03f527b462f714d7a787e644a3fc856`
- Selection object SHA-256: `cf5899c1f5ab712dea4376ad80c6123f1c11d83c272508db29bc02c83c53a60e`
- Selection file SHA-256: `e3f7c55e4c021a85e3ed730b0a7411fa7d5128bdbf07a4a1e0095c0be9f81dda`

[Full scores and96 input file hashes](frozen-selection.json) make this selection
recomputable. The v1 six-candidate pilot is preserved separately and is not
pooled into this selection. The newer chunked-prefill compatibility candidate
failed warmup and is not a load-curve reference.
