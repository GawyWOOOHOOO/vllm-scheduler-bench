"""Failures stay in the fulfillment denominator; percentile samples are successes only."""
import math


def percentile(values, quantile=0.95):
    if not values:
        return None
    ordered = sorted(values)
    offset = (len(ordered) - 1) * quantile
    lo, hi = math.floor(offset), math.ceil(offset)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (offset - lo)


def summarize(run):
    objectives = run["manifest"]["objectives"]
    def group(rows):
        successful = [r for r in rows if r["success"]]
        fulfilled = [r for r in successful if r["ttft_s"] * 1000 <= objectives["ttft_ms"]
                     and max(r["itl_s"], default=0) * 1000 <= objectives["max_itl_ms"]]
        return dict(requests=len(rows), succeeded=len(successful), failures=len(rows) - len(successful),
                    fulfilled=len(fulfilled), fulfilled_fraction=len(fulfilled) / len(rows) if rows else None,
                    p95_ttft_ms=percentile([r["ttft_s"] * 1000 for r in successful]),
                    p95_itl_ms=percentile([v * 1000 for r in successful for v in r["itl_s"]]),
                    p95_request_max_itl_ms=percentile([max(r["itl_s"], default=0) * 1000 for r in successful]),
                    p95_dispatch_lag_ms=percentile([r.get("dispatch_lag_s", 0) * 1000 for r in rows]),
                    output_tokens=sum(r.get("output_tokens", 0) for r in successful))
    overall = group(run["requests"])
    elapsed = run.get("elapsed_s", 0)
    overall.update(elapsed_s=elapsed,
                   requests_per_s=overall["succeeded"] / elapsed if elapsed > 0 else None,
                   output_tokens_per_s=overall["output_tokens"] / elapsed if elapsed > 0 else None,
                   fulfilled_requests_per_s=overall["fulfilled"] / elapsed if elapsed > 0 else None)
    return dict(objectives=objectives, manifest_sha256=run["manifest_sha256"], overall=overall,
                cohorts={cohort: group([r for r in run["requests"] if r["cohort"] == cohort])
                         for cohort in ["short", "long"]},
                metric_notes="TTFT includes dispatch lateness against intended arrival. ITL is upstream SSE-event timing; coalesced events can differ from token timing. Fulfillment requires exact output budget and every observed ITL within target.")
