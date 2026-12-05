#!/usr/bin/env python3
"""Validate a complete measured matrix before writing the local benchmark report."""
import argparse
from collections import defaultdict
import json
import hashlib
import math
import re
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.metrics import summarize
from bench.workload import digest

SCENARIOS = ("steady", "bursty", "long-prefill", "azure")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def scenario(run):
    manifest = run["manifest"]
    return manifest.get("scenario", "azure" if manifest["source"].startswith("Azure") else "unknown")


def validate_matrix(results, config):
    results = Path(results)
    selection = read(results / "selection.json")
    cap = selection["static_tokens"]
    require(cap in config["static_candidates"], "selected cap is outside preregistered candidates")
    require(selection["criterion"] == config["selection"], "selection criterion changed")
    require(selection["adaptive"] == config["adaptive"], "adaptive settings changed after selection")
    runtimes = {split: read(results / f"{split}-runtime.json") for split in ("train", "test")}
    for split, runtime in runtimes.items():
        require(runtime["config"] == config, f"{split} runtime config differs")
        for field in ("vllm", "torch", "torch_cuda", "scheduler_sha256", "policy_sha256", "initial_gpu_state"):
            require(bool(runtime.get(field)), f"missing runtime provenance {field}")
    for field in ("vllm", "torch", "torch_cuda", "scheduler_sha256", "policy_sha256", "gpu", "initial_gpu_state"):
        # GPU occupancy/utilization may differ; UUID must match.
        left, right = runtimes["train"][field], runtimes["test"][field]
        if field == "initial_gpu_state":
            left, right = left.split(",")[0], right.split(",")[0]
        require(left == right, f"train/test runtime mismatch: {field}")
    arms = {
        "train": ["native-default", "chunked-default"] + [f"static-{c}" for c in config["static_candidates"]] + ["adaptive"],
        "test": ["native-default", "chunked-default", f"static-{cap}", "adaptive", "adaptive-no-aging"],
    }
    indexed = {}
    hashes = {}
    manifests = {}
    backend_hashes = set()
    for path in sorted(results.glob("*.json")):
        run = read(path)
        if "manifest" not in run or "experiment" not in run:
            continue
        split = run["manifest"]["split"]
        case = scenario(run)
        experiment = run["experiment"]
        key = (split, experiment["arm"], experiment["repeat"], case)
        require(split in arms and case in SCENARIOS, f"unexpected measured case {key}")
        require(key not in indexed, f"duplicate measured run {key}")
        require(experiment["arm"] in arms[split], f"unexpected arm {key}")
        require(isinstance(experiment["repeat"], int), "repeat must be an integer")
        require(run["model"] == config["model"], f"model mismatch {key}")
        require(run["manifest"]["objectives"] == config["objectives"], f"objectives mismatch {key}")
        require(run["elapsed_s"] > 0 and math.isfinite(run["elapsed_s"]), f"invalid elapsed time {key}")
        require(bool(run.get("upstream_backend_sha256")), f"missing upstream measurement backend {key}")
        backend_hashes.add(run["upstream_backend_sha256"])
        require(bool(experiment.get("command")) and bool(experiment.get("gpu_after")), f"missing execution provenance {key}")
        actual_hash = digest(run["manifest"])
        require(run["manifest_sha256"] == actual_hash, f"manifest checksum mismatch {key}")
        manifest_key = (split, case)
        require(manifest_key not in hashes or hashes[manifest_key] == actual_hash, f"unpaired manifest {key}")
        hashes[manifest_key], manifests[manifest_key] = actual_hash, run["manifest"]
        expected = run["manifest"]["requests"]
        expected_count = config["azure"]["count"] if case == "azure" else config["synthetic"]["count"]
        require(len(expected) == expected_count, f"manifest count differs from configuration {key}")
        require([r["id"] for r in run["requests"]] == [r["id"] for r in expected], f"missing/reordered request outcomes {key}")
        for request, target in zip(run["requests"], expected):
            require(request["cohort"] == target["cohort"], f"cohort changed {key}")
            require(not request["success"] or request["output_tokens"] == target["output_tokens"], f"unfulfilled output budget marked success {key}")
            require(math.isfinite(request["ttft_s"]) and request["ttft_s"] >= 0, f"invalid TTFT {key}")
            require(all(math.isfinite(v) and v >= 0 for v in request["itl_s"]), f"invalid ITL {key}")
        run["summary"] = summarize(run)
        indexed[key] = run
    expected_keys = {(split, arm, repeat, case) for split in arms for arm in arms[split]
                     for repeat in range(1 if split == "train" else config["test_repetitions"])
                     for case in SCENARIOS}
    missing, extra = expected_keys - indexed.keys(), indexed.keys() - expected_keys
    require(not missing and not extra, f"incomplete matrix: missing={sorted(missing)}, unexpected={sorted(extra)}")
    require(len(backend_hashes) == 1, "measurement backend changed across runs")
    for case in SCENARIOS:
        require(hashes[("train", case)] != hashes[("test", case)], f"train/test manifests reused: {case}")
    train_azure, test_azure = manifests[("train", "azure")], manifests[("test", "azure")]
    require(train_azure["source_sha256"] == test_azure["source_sha256"], "Azure source changed")
    require(not ({r["source_row"] for r in train_azure["requests"]} &
                 {r["source_row"] for r in test_azure["requests"]}), "Azure training and test windows overlap")
    scores = []
    for candidate in config["static_candidates"]:
        training = [indexed[("train", f"static-{candidate}", 0, case)] for case in SCENARIOS]
        scores.append((sum(r["summary"]["overall"]["fulfilled"] for r in training),
                       -sum(r["summary"]["overall"]["p95_ttft_ms"] or float("inf") for r in training), candidate))
    require(max(scores)[2] == cap, "static cap selection does not match training-only scores")
    require(selection["scores"] == [list(s) for s in scores], "recorded training scores differ from raw runs")
    return indexed, runtimes, selection, hashes


def aggregate(runs, cohort="overall"):
    groups = [r["summary"]["overall"] if cohort == "overall" else r["summary"]["cohorts"][cohort] for r in runs]
    def mean(field):
        values = [g[field] for g in groups if g[field] is not None]
        return statistics.mean(values) if values else None
    requests = sum(g["requests"] for g in groups)
    fulfilled = sum(g["fulfilled"] for g in groups)
    return dict(runs=len(runs), requests=requests, succeeded=sum(g["succeeded"] for g in groups),
                failures=sum(g["failures"] for g in groups), fulfilled=fulfilled,
                fulfilled_fraction=fulfilled / requests if requests else None,
                mean_run_p95_ttft_ms=mean("p95_ttft_ms"), mean_run_p95_itl_ms=mean("p95_itl_ms"),
                mean_run_p95_request_max_itl_ms=mean("p95_request_max_itl_ms"),
                mean_requests_per_s=statistics.mean(g["succeeded"] / r["elapsed_s"] for g, r in zip(groups, runs)),
                mean_output_tokens_per_s=statistics.mean(g["output_tokens"] / r["elapsed_s"] for g, r in zip(groups, runs)),
                mean_fulfilled_requests_per_s=statistics.mean(g["fulfilled"] / r["elapsed_s"] for g, r in zip(groups, runs)))


def sanitized_runtime(runtime):
    """Publish only selected-device metadata; keep machine/process snapshots private."""
    fields = ("vllm", "torch", "torch_cuda", "scheduler_sha256", "policy_sha256", "gpu")
    result = {key: runtime[key] for key in fields}
    require(isinstance(result["gpu"], int), "GPU index must be an integer")
    for key in ("vllm", "torch", "torch_cuda"):
        require(isinstance(result[key], str) and re.fullmatch(r"[0-9][0-9A-Za-z.+_-]*", result[key]),
                f"invalid public runtime version {key}")
    weights = runtime.get("model_sha256", {})
    require(bool(weights), "missing model weight checksums")
    for name, checksum in weights.items():
        require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", name), "weight checksum names must be basenames")
        require(isinstance(checksum, str) and re.fullmatch(r"[a-fA-F0-9]{64}", checksum), "invalid model weight checksum")
    result["model_sha256"] = dict(weights)
    hardware = runtime.get("hardware", {})
    require(all(key in hardware for key in ("name", "memory_total_mib", "driver_version")),
            "missing selected-GPU hardware metadata")
    require(isinstance(hardware["memory_total_mib"], int) and hardware["memory_total_mib"] > 0,
            "selected GPU memory must be a positive integer MiB")
    require(isinstance(hardware["name"], str) and re.fullmatch(r"[A-Za-z0-9 ()_.+-]+", hardware["name"]),
            "invalid GPU model name")
    require(isinstance(hardware["driver_version"], str) and re.fullmatch(r"[0-9.]+", hardware["driver_version"]),
            "invalid GPU driver version")
    result["hardware"] = {key: hardware[key] for key in ("name", "memory_total_mib", "driver_version")}
    return result


def build(results, config):
    indexed, runtimes, selection, hashes = validate_matrix(results, config)
    public_runtimes = {split: sanitized_runtime(value) for split, value in runtimes.items()}
    require(public_runtimes["train"]["model_sha256"] == public_runtimes["test"]["model_sha256"],
            "train/test model weight checksums changed")
    require(public_runtimes["train"]["hardware"] == public_runtimes["test"]["hardware"],
            "train/test selected GPU hardware changed")
    grouped = defaultdict(list)
    repeats = []
    for (split, arm, repeat, case), run in sorted(indexed.items()):
        if split != "test":
            continue
        grouped[(case, arm)].append(run)
        repeats.append(dict(scenario=case, arm=arm, repeat=repeat, **run["summary"]["overall"]))
    cases = {}
    wins = []
    for case in SCENARIOS:
        cases[case] = {arm: {cohort: aggregate(runs, cohort) for cohort in ("overall", "short", "long")}
                       for (name, arm), runs in grouped.items() if name == case}
        for cohort in ("overall", "short", "long"):
            adaptive = cases[case]["adaptive"][cohort]
            for arm in ("native-default", "chunked-default", f"static-{selection['static_tokens']}"):
                baseline = cases[case][arm][cohort]
                for metric, higher in (("fulfilled_fraction", True), ("mean_run_p95_ttft_ms", False),
                                       ("mean_run_p95_itl_ms", False), ("mean_output_tokens_per_s", True)):
                    a, b = adaptive[metric], baseline[metric]
                    if a is not None and b is not None and (b > a if higher else b < a):
                        wins.append(dict(scenario=case, cohort=cohort, baseline=arm, metric=metric,
                                         baseline_value=b, adaptive_value=a))
    raw_hashes = {}
    for path in sorted(Path(results).glob("*.json")):
        value = read(path)
        if "experiment" in value and "manifest" in value or path.name in {"selection.json", "train-runtime.json", "test-runtime.json"}:
            raw_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    trace_provenance = {}
    for split in ("train", "test"):
        trace = indexed[(split, "adaptive", 0, "azure")]["manifest"]
        rows = trace["requests"]
        trace_provenance[split] = dict(source_sha256=trace["source_sha256"],
                                      start_row=min(r["source_row"] for r in rows),
                                      stop_row_exclusive=max(r["source_row"] for r in rows) + 1,
                                      requests=len(rows), time_scale=trace.get("time_scale", config["azure"]["time_scale"]),
                                      max_input=trace.get("max_input", config["azure"]["max_input"]),
                                      max_output=trace.get("max_output", config["azure"]["max_output"]),
                                      input_clipped_requests=sum(bool(r.get("input_clipped", False)) for r in rows),
                                      output_clipped_requests=sum(bool(r.get("output_clipped", False)) for r in rows))
    return dict(schema=1, status="measured-complete", config=config, runtime=public_runtimes,
                source_files_sha256=raw_hashes, trace_provenance=trace_provenance,
                selection={key: selection[key] for key in ("static_tokens", "criterion", "adaptive", "scores")}, manifest_sha256={f"{s}/{c}": h for (s, c), h in hashes.items()},
                model_weights_reference=f"models/{config['model_revision']}/snapshot-sha256.json",
                scenarios=cases, individual_test_runs=repeats, baseline_wins=wins,
                limitations=["Two repetitions are exploratory; no statistical significance or production generalization is claimed.",
                             "Prompts are synthetic token IDs. Azure provides arrival timestamps and token lengths, not prompt content; lengths are clipped and time is scaled as configured.",
                             "ITL is upstream SSE event timing, which may differ from per-token timing when events coalesce.",
                             "The aging safeguard relaxes the new-prefill cap after waiting; resource availability prevents a strict end-to-end wait guarantee."])


def fmt(value):
    return "n/a" if value is None else f"{value:.2f}"


def markdown(report):
    c = report["config"]
    lines = ["# Adaptive prefill admission benchmark", "", "Measured held-out results; static cap selected exclusively from the separate training windows.", "",
             f"Pinned vLLM `{c['upstream_tag']}` (`{c['upstream_commit']}`), model `{c['model']}` revision `{c['model_revision']}`, FP16, one GPU.",
             f"Selected static cap: **{report['selection']['static_tokens']} tokens**. Each held-out case has {c['test_repetitions']} repetitions per arm; the second repetition reverses arm order.",
             "", "TTFT objective: 1000 ms; every observed inter-token interval objective: 100 ms. Fulfillment requires successful completion of the full output budget and both objectives. Failures remain in the denominator. TTFT includes client dispatch lateness.",
             "", "Reported p95 values are means of per-run p95 values; ITL samples are pooled across successful requests within each run. Throughput columns average the individual run rates. Request-max ITL first takes each successful request's largest observed interval, then its p95 within each run; this exposes stalls hidden by pooled event p95. These are not percentiles over combined repetitions.", "",
             "| Case | Arm | Fulfilled / requests | Failures | Mean p95 TTFT ms | Mean p95 ITL ms | Mean p95 request-max ITL ms | Output tok/s | Fulfilled req/s |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for case, arms in report["scenarios"].items():
        for arm, groups in arms.items():
            g = groups["overall"]
            lines.append(f"| {case} | {arm} | {g['fulfilled']}/{g['requests']} | {g['failures']} | {fmt(g['mean_run_p95_ttft_ms'])} | {fmt(g['mean_run_p95_itl_ms'])} | {fmt(g['mean_run_p95_request_max_itl_ms'])} | {fmt(g['mean_output_tokens_per_s'])} | {fmt(g['mean_fulfilled_requests_per_s'])} |")
    lines += ["", "## Short and long cohorts", "", "Long prompts have at least 512 input tokens after clipping; all others are short.", "",
              "| Case | Arm | Cohort | Fulfilled / requests | Failures | Mean p95 TTFT ms | Mean p95 ITL ms |",
              "|---|---|---|---:|---:|---:|---:|"]
    for case, arms in report["scenarios"].items():
        for arm, groups in arms.items():
            for cohort in ("short", "long"):
                g = groups[cohort]
                lines.append(f"| {case} | {arm} | {cohort} | {g['fulfilled']}/{g['requests']} | {g['failures']} | {fmt(g['mean_run_p95_ttft_ms'])} | {fmt(g['mean_run_p95_itl_ms'])} |")
    lines += ["", "## Settings where a baseline wins", ""]
    if report["baseline_wins"]:
        lines += [f"- {w['scenario']} ({w['cohort']}): {w['baseline']} wins on {w['metric']}: {fmt(w['baseline_value'])} versus adaptive {fmt(w['adaptive_value'])}." for w in report["baseline_wins"]]
    else:
        lines.append("No measured baseline exceeds adaptive on fulfillment, p95 TTFT, p95 ITL, or output throughput in these held-out cases.")
    lines += ["", "## Provenance and limitations", "",
              "Exact configuration, train/test runtime versions, selected GPU model, VRAM and driver, scheduler/policy checksums, manifest hashes, static training scores, cohort counts, and every individual held-out repeat are preserved in [results.json](results.json).",
              f"Model weight checksums are recorded at `{report['model_weights_reference']}` in the isolated execution directory; model revision is pinned above.",
              "", "Reproduce using the commands in the repository README. Azure data: [Azure LLM inference trace 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md), CC-BY; cite Stojkovic et al., *DynamoLLM: Designing LLM Inference Clusters for Performance and Energy Efficiency*, HPCA 2025.", ""]
    lines += ["- " + line for line in report["limitations"]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "work/results")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs")
    args = parser.parse_args()
    report = build(args.results, read(args.config))
    # Serialize before touching deliverables, so validation/JSON errors leave no partial report.
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    text = markdown(report)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(payload)
    (args.output_dir / "benchmark-report.md").write_text(text)
    print(f"Validated complete matrix; wrote {args.output_dir / 'benchmark-report.md'}")


if __name__ == "__main__":
    main()
