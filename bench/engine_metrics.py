"""Strict, label-free telemetry for the pinned vLLM V0 Prometheus logger.

Sources: vllm/engine/metrics.py and llm_engine.py at
3015d5634e74d59704e2b39bab0dbe2e6f86a38a. The latter supplies model_name
from ModelConfig.served_model_name. No label values or response text are emitted.
A scrape is a non-atomic observation; histogram deltas are aggregate engine
observations, never per-request attribution or GPU kernel timings.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

GAUGES = (
    "vllm:num_requests_running", "vllm:num_requests_waiting",
    "vllm:gpu_cache_usage_perc",
)
COUNTERS = (
    "vllm:prompt_tokens_total", "vllm:generation_tokens_total",
    "vllm:num_preemptions_total",
)
HISTOGRAMS = (
    "vllm:iteration_tokens_total", "vllm:request_queue_time_seconds",
    "vllm:request_prefill_time_seconds", "vllm:request_decode_time_seconds",
)
_HIST_SERIES = {name + suffix: (name, suffix[1:])
                for name in HISTOGRAMS for suffix in ("_bucket", "_sum", "_count")}
_ALLOWED = set(GAUGES + COUNTERS) | set(_HIST_SERIES)
_NAME = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*")
_SAMPLE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+([^\s]+)(?:\s+[^\s]+)?\s*$')
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*("(?:\\[\\"n]|[^"\\])*?")')


class MetricsError(ValueError):
    """Sanitized metric contract failure; never includes source text/labels."""


def _labels(raw):
    labels, pos = {}, 0
    if raw is None:
        return labels
    while pos < len(raw):
        match = _LABEL.match(raw, pos)
        if not match or match[1] in labels:
            raise MetricsError("malformed or duplicate labels")
        labels[match[1]] = json.loads(match[2])
        pos = match.end()
        if pos == len(raw):
            break
        comma = re.match(r"\s*,\s*", raw[pos:])
        if not comma:
            raise MetricsError("malformed label separator")
        pos += comma.end()
        if pos == len(raw):
            raise MetricsError("trailing label separator")
    return labels


def _number(raw):
    try:
        value = float(raw)
    except (ValueError, TypeError):
        raise MetricsError("invalid numeric value") from None
    if not math.isfinite(value) or value < 0:
        raise MetricsError("nonfinite or negative metric")
    return value


def _hist_valid(hist):
    if set(hist) != {"buckets", "sum", "count"} or not hist["buckets"]:
        raise MetricsError("missing histogram components")
    buckets = hist["buckets"]
    if "+Inf" not in buckets or buckets["+Inf"] != hist["count"]:
        raise MetricsError("histogram infinity/count mismatch")
    _number(hist["sum"])
    _number(hist["count"])
    for bound in buckets:
        if bound != "+Inf":
            _number(bound)
    previous = -1
    for bound in sorted(buckets, key=float):
        count = _number(buckets[bound])
        if count < previous:
            raise MetricsError("nonmonotonic cumulative histogram")
        previous = count


def parse(text: str, expected_model: str | None = None) -> dict:
    """Parse whitelisted series without aggregating unknown model/worker labels.

    A single consistent identity (all labels except histogram ``le``) is required.
    ``expected_model`` checks model_name exactly; other models are an error, not
    silently filtered. Partial snapshots can be parsed, but delta/scrape require
    all configured metrics. Malformed partial histograms always fail.
    """
    result = {"gauges": {}, "counters": {}, "histograms": {}}
    identity = None
    seen = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name_match = _NAME.match(line)
        if name_match is None or name_match[0] not in _ALLOWED:
            continue
        match = _SAMPLE.fullmatch(line)
        if match is None:
            raise MetricsError("malformed whitelisted metric")
        name, raw_labels, raw_value = match.groups()
        labels = _labels(raw_labels)
        if "model_name" not in labels:
            raise MetricsError("missing model identity")
        if expected_model is not None and labels["model_name"] != expected_model:
            raise MetricsError("unexpected model identity")
        bound = labels.pop("le", None)
        if name in _HIST_SERIES and _HIST_SERIES[name][1] == "bucket":
            if bound is None:
                raise MetricsError("bucket missing le")
            if bound != "+Inf":
                _number(bound)
        elif bound is not None:
            raise MetricsError("unexpected le label")
        current = tuple(sorted(labels.items()))
        if identity is not None and current != identity:
            raise MetricsError("ambiguous model or worker identity")
        identity = current
        key = (name, bound)
        if key in seen:
            raise MetricsError("duplicate metric series")
        seen.add(key)
        value = _number(raw_value)
        if name in GAUGES:
            result["gauges"][name] = value
        elif name in COUNTERS:
            result["counters"][name] = value
        else:
            hist_name, component = _HIST_SERIES[name]
            hist = result["histograms"].setdefault(hist_name, {"buckets": {}})
            if component == "bucket":
                # Distinct spellings of the same finite bound are ambiguous.
                if any(float(b) == float(bound) for b in hist["buckets"]):
                    raise MetricsError("duplicate histogram bound")
                hist["buckets"][bound] = value
            else:
                hist[component] = value
    if identity is None:
        raise MetricsError("no whitelisted engine metrics")
    for hist in result["histograms"].values():
        _hist_valid(hist)
    result["identity_sha256"] = hashlib.sha256(
        json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
    return result


def _complete(snapshot):
    for section, names in (("gauges", GAUGES), ("counters", COUNTERS), ("histograms", HISTOGRAMS)):
        if set(snapshot.get(section, {})) != set(names):
            raise MetricsError("missing required engine metrics")
    if not snapshot.get("identity_sha256"):
        raise MetricsError("missing identity fingerprint")
    for value in snapshot["gauges"].values():
        _number(value)
    for value in snapshot["counters"].values():
        _number(value)
    for hist in snapshot["histograms"].values():
        _hist_valid(hist)


def delta(before: dict, after: dict) -> dict:
    """Return cumulative counter/histogram differences; fail closed on resets."""
    _complete(before)
    _complete(after)
    if before["identity_sha256"] != after["identity_sha256"]:
        raise MetricsError("engine identity changed")

    def difference(a, b):
        value = _number(b) - _number(a)
        if value < 0:
            raise MetricsError("counter or histogram reset")
        return value

    result = {"counters": {}, "histograms": {}}
    for name in COUNTERS:
        result["counters"][name] = difference(before["counters"][name], after["counters"][name])
    for name in HISTOGRAMS:
        a, b = before["histograms"][name], after["histograms"][name]
        if set(a["buckets"]) != set(b["buckets"]):
            raise MetricsError("histogram boundaries changed")
        hist = {"sum": difference(a["sum"], b["sum"]),
                "count": difference(a["count"], b["count"]),
                "buckets": {le: difference(a["buckets"][le], b["buckets"][le]) for le in a["buckets"]}}
        _hist_valid(hist)
        result["histograms"][name] = hist
    return result


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise MetricsError("metrics redirect refused")


def scrape(url: str, expected_model: str | None = None, timeout_s: float = 2) -> dict:
    """Fetch only a loopback HTTP endpoint; proxy and redirects are disabled."""
    target = urlsplit(url)
    if target.scheme != "http" or target.hostname not in ("127.0.0.1", "::1", "localhost") or target.username or target.password:
        raise MetricsError("loopback HTTP metrics URL required")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("positive finite timeout required")
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    with opener.open(url, timeout=timeout_s) as response:
        body = response.read(4 * 1024 * 1024 + 1)
    if len(body) > 4 * 1024 * 1024:
        raise MetricsError("metrics response exceeds bound")
    result = parse(body.decode("utf-8"), expected_model)
    _complete(result)
    return result


async def sample(url: str, stop: asyncio.Event, interval_s: float = .1,
                 timeout_s: float = 2, expected_model: str | None = None) -> list[dict]:
    """Scrape asynchronously until stop; failed observations remain in the trace.

    Offsets use monotonic completion time relative to this sampler's start.
    Scrapes never overlap. Slow scrapes skip missed ticks instead of queuing work;
    ``interval_s=.1`` requests 100 ms cadence, not guaranteed 100 ms resolution.
    Exceptions are recorded by class only so paths/URLs/labels cannot leak.
    """
    if not math.isfinite(interval_s) or interval_s <= 0:
        raise ValueError("positive finite interval required")
    records, start = [], time.monotonic()
    while not stop.is_set():
        scrape_start = time.monotonic()
        record = {"started_offset_s": scrape_start - start}
        try:
            record["metrics"] = await asyncio.to_thread(scrape, url, expected_model, timeout_s)
        except Exception as exc:
            record["error"] = type(exc).__name__
        done = time.monotonic()
        record.update(offset_s=done - start, elapsed_s=done - scrape_start)
        records.append(record)
        delay = max(0, interval_s - (done - scrape_start))
        try:
            await asyncio.wait_for(stop.wait(), timeout=delay)
        except asyncio.TimeoutError:
            pass
    return records


def gauge_stats(records: list[dict], end_offset_s: float | None = None) -> dict:
    """Left-hold, time-weighted gauge means over observed successful intervals.

    A failed scrape invalidates its following interval; gaps are never filled
    with zero. No value is inferred before the first scrape. Last value extends
    only to an explicitly supplied end_offset_s. Coverage exposes these limits.
    """
    previous = -1
    for record in records:
        offset = _number(record["offset_s"])
        if offset < previous:
            raise MetricsError("nonmonotonic scrape offsets")
        previous = offset
    end = (records[-1]["offset_s"] if records else 0) if end_offset_s is None else _number(end_offset_s)
    if records and end < records[-1]["offset_s"]:
        raise MetricsError("end precedes last scrape")
    areas = {name: 0.0 for name in GAUGES}
    observed = 0.0
    identity = None
    for i, record in enumerate(records):
        next_offset = records[i + 1]["offset_s"] if i + 1 < len(records) else end
        duration = next_offset - record["offset_s"]
        if "metrics" not in record:
            continue
        snapshot = record["metrics"]
        _complete(snapshot)
        if identity is not None and identity != snapshot["identity_sha256"]:
            raise MetricsError("engine identity changed within gauge observations")
        identity = snapshot["identity_sha256"]
        observed += duration
        for name in GAUGES:
            areas[name] += snapshot["gauges"][name] * duration
    return {"time_weighted_mean": {name: area / observed if observed else None for name, area in areas.items()},
            "observed_s": observed, "window_s": end,
            "coverage_fraction": observed / end if end else None,
            "successful_scrapes": sum("metrics" in r for r in records),
            "failed_scrapes": sum("metrics" not in r for r in records)}
