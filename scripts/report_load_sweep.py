#!/usr/bin/env python3
"""Validate the frozen load sweep before exporting evidence and static curves.

No GPU calls are made. Matplotlib is imported only by plot_curves(). Three
repeated finite windows provide descriptive mean/range, not confidence intervals.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import engine_metrics
from bench.load_sweep import candidate_grid, manifest as make_manifest, select_candidate
from bench.metrics import summarize
from bench.workload import digest, synthetic

SOURCE_FILES = {"bench/load_sweep.py", "bench/load_server.py", "bench/engine_metrics.py", "bench/replay.py",
                "bench/metrics.py", "scripts/run_load_sweep.py", "patches/v0.8.5.post1-new-prefill.patch"}
DEFAULT_CONFIG = ROOT / "configs/load-sweep-v2.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def finite(value):
    if isinstance(value, dict):
        for item in value.values():
            finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            finite(item)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        require(math.isfinite(value), "nonfinite evidence")


def equal(a, b):
    if isinstance(b, dict):
        return isinstance(a, dict) and a.keys() == b.keys() and all(equal(a[k], v) for k, v in b.items())
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        return isinstance(a, (int, float)) and not isinstance(a, bool) and math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10)
    return a == b


def checksum(value, label):
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), f"invalid {label} SHA-256")
    return value


def read(root, relative, hashes):
    path = root / relative
    require(path.is_file(), f"incomplete matrix: missing {relative}")
    raw = path.read_bytes()
    hashes[relative] = sha(raw)
    value = json.loads(raw)
    finite(value)
    return value


def candidate(value):
    require(isinstance(value, dict), "candidate must be an object")
    require(set(value) <= {"candidate_id", "max_num_batched_tokens", "max_num_seqs", "chunked_prefill"}, "unexpected candidate fields")
    result = {k: value[k] for k in ("candidate_id", "max_num_batched_tokens", "max_num_seqs")}
    require(isinstance(result["candidate_id"], str) and re.fullmatch(r"[a-z0-9-]+", result["candidate_id"]), "invalid candidate ID")
    for field in ("max_num_batched_tokens", "max_num_seqs"):
        require(type(result[field]) is int and result[field] > 0, "invalid candidate knobs")
    return result


def resource(value):
    result = {key: value[key] for key in ("memory_used_mib", "utilization_percent", "compute_process_count")}
    require(all(type(v) is int and v >= 0 for v in result.values()), "invalid resource snapshot")
    require(result["utilization_percent"] <= 100, "invalid GPU utilization")
    if "hardware" in value:
        result["hardware"] = hardware(value["hardware"])
    if "owned_compute_processes" in value or "foreign_compute_processes" in value:
        for key in ("owned_compute_processes", "foreign_compute_processes"):
            require(type(value[key]) is int and value[key] >= 0, "invalid process resource counts")
            result[key] = value[key]
        require(result["foreign_compute_processes"] == 0, "foreign selected-GPU compute process observed")
    return result


def hardware(value):
    result = {key: value[key] for key in ("name", "memory_total_mib", "driver_version")}
    require(isinstance(result["name"], str) and re.fullmatch(r"[A-Za-z0-9 ()_.+-]+", result["name"]), "invalid public GPU name")
    require(type(result["memory_total_mib"]) is int and result["memory_total_mib"] > 0, "invalid GPU memory")
    require(isinstance(result["driver_version"], str) and re.fullmatch(r"[0-9.]+", result["driver_version"]), "invalid driver version")
    return result


def versions(value):
    require(isinstance(value, dict) and value, "missing package versions")
    result = {}
    for name, version in value.items():
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", name), "invalid package name")
        require(version is None or isinstance(version, str) and re.fullmatch(r"[0-9][0-9A-Za-z.+_-]*", version), "invalid public package version")
        result[name] = version
    return result


def model_hashes(value):
    require(isinstance(value, dict) and value, "missing model file hashes")
    for name, value_hash in value.items():
        require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", name), "model checksum names must be basenames")
        checksum(value_hash, "model file")
    return dict(value)


def validate_runtime(value, cfg, knobs, family, chunked, patch_sha):
    require(value["family"] == family, "runtime family mismatch")
    result = {key: value[key] for key in ("python", "vllm", "torch", "torch_cuda")}
    versions(result)
    result["packages"] = versions(value["packages"])
    require(set(result["packages"]) == {"vllm", "torch", "transformers", "xformers", "numpy", "triton", "tokenizers"},
            "runtime package probe fields differ")
    require(result["packages"].get("vllm") == result["vllm"], "runtime package/version mismatch")
    scheduler = checksum(value["scheduler_sha256"], "scheduler")
    policy_hash = value["policy_sha256"]
    policy_present = value["policy_module_present"]
    require(type(policy_present) is bool, "invalid policy module marker")
    pristine = cfg["upstream_pristine_scheduler_sha256"]
    if family in ("stock", "patch"):
        require(re.fullmatch(r"0\.8\.5\.post1(?:\+cu121)?", result["vllm"]), "wrong old vLLM version")
    else:
        require(re.fullmatch(r"0\.9\.2(?:\+[^\s]+)?", result["vllm"]), "wrong newer vLLM version")
    if family == "patch":
        require(scheduler == patch_sha and scheduler != pristine, "patched scheduler source mismatch")
        expected_policy = sha((ROOT / "scheduler_policy/prefill_policy.py").read_bytes())
        require(policy_present and policy_hash == expected_policy, "patch policy source mismatch")
    else:
        require(not policy_present and policy_hash is None, "policy module leaked into pristine engine")
        if family == "stock":
            require(scheduler == pristine, "stock scheduler is not pinned pristine source")
    expected = {"model": cfg["model"], "model_revision": cfg["model_revision"],
                "served_model_name": cfg["served_model_name"], "dtype": cfg["dtype"],
                "max_model_len": cfg["max_model_len"], "max_num_batched_tokens": knobs["max_num_batched_tokens"],
                "max_num_seqs": knobs["max_num_seqs"], "gpu_memory_utilization": cfg["gpu_memory_utilization"],
                "seed": cfg["seed"], "chunked_prefill": chunked, "prefix_caching": False,
                "enforce_eager": True, "attention_backend": cfg["execution"]["attention_backend"]}
    require(value["config"] == expected, "runtime execution flags/knobs differ from protocol")
    require(all(type(value["config"][key]) is bool for key in ("chunked_prefill", "prefix_caching", "enforce_eager")),
            "runtime execution flags must be booleans")
    result.update(scheduler_sha256=scheduler, policy_sha256=policy_hash, policy_module_present=policy_present,
                  family=family, hardware=hardware(value["hardware"]), config=expected,
                  initial_resources=resource(value["initial_resources"]))
    return result


def dependency_fingerprints(value):
    require(isinstance(value, dict) and set(value) == {"stock", "patch"}, "missing matched dependency fingerprints")
    require(value["stock"] == value["patch"], "stock/patch full dependency environments differ")
    result = {}
    for family, entry in value.items():
        require(set(entry) == {"python", "torch", "torch_cuda", "vllm_unmodified_tree_sha256", "packages"},
                "unexpected dependency fingerprint fields")
        versions({key: entry[key] for key in ("python", "torch", "torch_cuda")})
        tree_hash = checksum(entry["vllm_unmodified_tree_sha256"], "unmodified vLLM tree")
        packages = versions(entry["packages"])
        result[family] = {"python": entry["python"], "torch": entry["torch"], "torch_cuda": entry["torch_cuda"],
                          "vllm_unmodified_tree_sha256": tree_hash, "packages": packages}
    return result


def error_category(text, success=False):
    if success:
        return None
    lower = str(text).lower()
    if "budget mismatch" in lower:
        return "output_budget_mismatch"
    if "timeout" in lower or "timed out" in lower:
        return "timeout"
    if "connect" in lower or "network" in lower:
        return "connection_error"
    return "request_error"


def validate_outcomes(run, expected_manifest):
    require(digest(run["manifest"]) == digest(expected_manifest), "generated manifest differs from frozen workload")
    require(run["manifest_sha256"] == digest(expected_manifest), "manifest hash mismatch")
    expected = expected_manifest["requests"]
    rows = run["requests"]
    require(len(rows) == len(expected) and [r["id"] for r in rows] == [r["id"] for r in expected], "missing/duplicate/reordered request outcomes")
    elapsed = run["elapsed_s"]
    require(isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool) and elapsed > 0, "invalid finite-window elapsed time")
    require(elapsed >= expected[-1]["arrival_s"], "elapsed time excludes offered arrival window")
    clean = []
    for row, target in zip(rows, expected):
        require(type(row["success"]) is bool, "request success must be boolean")
        require(row["cohort"] == target["cohort"] and row["input_tokens"] == target["input_tokens"]
                and equal(row["arrival_s"], target["arrival_s"]), "request identity/length/cohort changed")
        require(type(row["output_tokens"]) is int and row["output_tokens"] >= 0, "invalid output token count")
        require(not row["success"] or row["output_tokens"] == target["output_tokens"], "wrong token budget marked successful")
        require(isinstance(row["itl_s"], list), "ITL evidence must be a list")
        for field in ("ttft_s", "dispatch_lag_s"):
            require(isinstance(row[field], (int, float)) and not isinstance(row[field], bool) and row[field] >= 0, "invalid request timing")
        require(all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 for v in row["itl_s"]), "invalid SSE interval")
        if "latency_s" in row:
            require(isinstance(row["latency_s"], (int, float)) and not isinstance(row["latency_s"], bool)
                    and row["latency_s"] >= 0, "invalid request latency")
        item = {k: row[k] for k in ("id", "cohort", "arrival_s", "input_tokens", "output_tokens", "success", "ttft_s", "dispatch_lag_s", "itl_s")}
        if "latency_s" in row:
            item["latency_s"] = row["latency_s"]
        item["error_category"] = error_category(row.get("error", ""), row["success"])
        clean.append(item)
    computed = summarize(run)
    require(equal(run["summary"], computed), "summary differs from recomputed request metrics")
    return computed, clean


def validate_metrics(exp):
    for snapshot in (exp["metrics_before"], exp["metrics_after"]):
        checksum(snapshot["identity_sha256"], "engine identity")
    computed_delta = engine_metrics.delta(exp["metrics_before"], exp["metrics_after"])
    require(equal(exp["metrics_delta"], computed_delta), "Prometheus delta differs from snapshots")
    require(type(exp["metrics_settled"]) is bool and exp["metrics_settled"], "engine metrics did not settle")
    end = exp["metrics_end_offset_s"]
    computed_gauges = engine_metrics.gauge_stats(exp["metrics_samples"], end_offset_s=end)
    require(equal(exp["gauge_stats"], computed_gauges), "gauge statistics differ from sampled trace")
    records = []
    for record in exp["metrics_samples"]:
        item = {k: record[k] for k in ("started_offset_s", "offset_s", "elapsed_s")}
        if "metrics" in record:
            # delta against self checks all required whitelisted components.
            snapshot = record["metrics"]
            checksum(snapshot["identity_sha256"], "sampled engine identity")
            engine_metrics.delta(snapshot, snapshot)
            item["metrics"] = {k: snapshot[k] for k in ("gauges", "counters", "histograms", "identity_sha256")}
        else:
            item["error_category"] = "scrape_error"
        records.append(item)
    return computed_delta, computed_gauges, records


def expected_arms(selection, cfg):
    stock = candidate(selection["calibration"]["stock"]["selected"])
    patch = candidate(selection["calibration"]["patch"]["selected"])
    arms = [{"arm_id": "stock-default", "family": "stock", "candidate": candidate(cfg["default_reference"]), "chunked_prefill": False},
            {"arm_id": "stock-tuned", "family": "stock", "candidate": stock, "chunked_prefill": True},
            {"arm_id": "patch-tuned", "family": "patch", "candidate": patch, "chunked_prefill": True}]
    causal = "patch-tuned"
    if patch != stock:
        causal = "patch-at-stock"
        arms.append({"arm_id": causal, "family": "patch", "candidate": stock, "chunked_prefill": True})
    roles = {"default_reference": "stock-default", "tuned_stock": "stock-tuned", "tuned_patch": "patch-tuned", "causal_patch": causal}
    if selection.get("newer_compatibility_sha256") is not None:
        arms.append({"arm_id": "newer-reference", "family": "newer", "candidate": stock, "chunked_prefill": True})
        roles["newer_reference"] = "newer-reference"
    return arms, roles


def validate_matrix(root, expected_config=None):
    root = Path(root)
    hashes = {}
    wrapper = read(root, "protocol.json", hashes)
    cfg = wrapper["config"]
    if expected_config is None:
        expected_config = json.loads(DEFAULT_CONFIG.read_text())
    require(digest(cfg) == digest(expected_config), "protocol differs from frozen configuration")
    protocol_sha = digest(cfg)
    require(wrapper["protocol_sha256"] == protocol_sha, "protocol checksum mismatch")
    patch_sha = checksum(wrapper["provenance"]["expected_patch_scheduler_sha256"], "expected patched scheduler")
    provenance = wrapper["provenance"]
    dependencies = dependency_fingerprints(provenance["dependencies"])
    require(provenance["policy_sha256"] == sha((ROOT / "scheduler_policy/prefill_policy.py").read_bytes()), "protocol policy source mismatch")
    checksum(provenance["upstream_backend_sha256"], "protocol measurement client")
    source_files = provenance["source_sha256"]
    require(isinstance(source_files, dict) and set(source_files) == SOURCE_FILES, "incomplete source file provenance")
    for name, source_hash in source_files.items():
        require(isinstance(name, str) and re.fullmatch(r"(?:bench|scripts|patches)/[A-Za-z0-9_.-]+", name), "invalid public source file name")
        require(checksum(source_hash, "source file") == sha((ROOT / name).read_bytes()), "source file changed since protocol freeze")
    selection = read(root, "selection.json", hashes)
    require(selection["protocol_sha256"] == protocol_sha, "selection protocol mismatch")
    selection_sha = digest(selection)
    grid = candidate_grid(cfg)
    if "candidate_count" in cfg:
        require(type(cfg["candidate_count"]) is int and cfg["candidate_count"] == len(grid), "declared candidate count differs from grid")
    plays = [(mix, rate) for mix in cfg["mixes"] for rate in cfg["phases"]["calibration"]["rps"]]
    expected_paths, cases, traces = set(), [], {}
    calibration_rows = {family: [] for family in ("stock", "patch")}
    backend_hashes, client_python, physical, weights, old_signature, patch_sources = set(), set(), set(), set(), set(), set()

    def case(phase, block_id, arm_id, family, knobs, repeat, chunked, mix, rate):
        relative = f"{phase}/{block_id}/{mix}-rps{rate:g}.json"
        require(relative not in expected_paths, "duplicate configured case")
        expected_paths.add(relative)
        run = read(root, relative, hashes)
        expected_manifest = make_manifest(cfg, phase, mix, rate)
        summary, requests = validate_outcomes(run, expected_manifest)
        require(run["model"] == cfg["served_model_name"], "served model alias mismatch")
        checksum(run["upstream_backend_sha256"], "measurement client")
        require(run["upstream_backend_sha256"] == provenance["upstream_backend_sha256"], "measurement client differs from protocol source")
        backend_hashes.add(run["upstream_backend_sha256"])
        versions({"python": run["python"]})
        client_python.add(run["python"])
        exp = run["experiment"]
        expected_metadata = {"phase": phase, "block_id": block_id, "arm_id": arm_id, "family": family, "repeat": repeat,
                             "protocol_sha256": protocol_sha, "selection_sha256": selection_sha if phase == "heldout" else None}
        require(all(exp.get(k) == v for k, v in expected_metadata.items()), "case execution/selection metadata mismatch")
        require(candidate(exp["candidate"]) == knobs, "case candidate differs from declared arm")
        require(exp["chunked_prefill"] is chunked, "case chunked-prefill label mismatch")
        require(type(exp["gpu"]) is int and exp["gpu"] >= 0, "missing selected physical GPU")
        runtime = validate_runtime(exp["server_runtime"], cfg, knobs, family, chunked, patch_sha)
        if family in ("stock", "patch"):
            expected_environment = dependencies[family]
            require(all(runtime[key] == expected_environment[key] for key in ("python", "torch", "torch_cuda")),
                    "runtime differs from matched dependency fingerprint")
            require(all(version == expected_environment["packages"].get(name) for name, version in runtime["packages"].items()),
                    "runtime package version differs from matched dependency fingerprint")
        hardware_sha = digest({"gpu": exp["gpu"], "hardware": runtime["hardware"]})
        physical.add(hardware_sha)
        model_files = model_hashes(exp["model_sha256"])
        weights.add(digest(model_files))
        if family != "newer":
            old_signature.add(digest({k: runtime[k] for k in ("python", "packages", "vllm", "torch", "torch_cuda", "hardware")}))
        if family == "patch":
            patch_sources.add((runtime["scheduler_sha256"], runtime["policy_sha256"]))
        metric_delta, gauges, metrics_samples = validate_metrics(exp)
        require(exp["metrics_end_offset_s"] >= run["elapsed_s"], "metrics window excludes measured request interval")
        before, after = resource(exp["resources_before"]), resource(exp["resources_after"])
        compact = {"phase": phase, "block_id": block_id, "arm_id": arm_id, "family": family, "candidate": knobs,
                   "chunked_prefill": chunked, "repeat": repeat, "mix": mix, "rps": rate,
                   "source_sha256": hashes[relative], "manifest_sha256": run["manifest_sha256"],
                   "elapsed_s": run["elapsed_s"], "summary": summary, "gpu": exp["gpu"],
                   "server_runtime": runtime, "model_sha256": model_files,
                   "metrics_delta": metric_delta, "gauge_stats": gauges,
                   "resources_before": before, "resources_after": after,
                   "error_counts": dict(Counter(r["error_category"] for r in requests if r["error_category"]))}
        cases.append(compact)
        traces[relative] = {"manifest": expected_manifest, "manifest_sha256": run["manifest_sha256"],
                            "requests": requests, "metrics_samples": metrics_samples,
                            "metrics_end_offset_s": exp["metrics_end_offset_s"]}
        if phase == "calibration":
            calibration_rows[family].append({"phase": phase, "candidate_id": knobs["candidate_id"], "mix": mix,
                                             "rps": rate, "elapsed_s": run["elapsed_s"], "summary": summary})

    for knobs in grid:
        for family in ("stock", "patch"):
            block = family + "-" + knobs["candidate_id"]
            for mix, rate in plays:
                case("calibration", block, family, family, knobs, 0, True, mix, rate)
    for family in ("stock", "patch"):
        computed = select_candidate(calibration_rows[family], grid, plays)
        require(equal(selection["calibration"][family], computed), "selection differs from calibration-only recomputation")
    expected_inputs = {p: hashes[p] for p in sorted(expected_paths)}
    require(selection["input_sha256"] == expected_inputs, "selection calibration input hashes differ")
    arms, roles = expected_arms(selection, cfg)
    require(selection["roles"] == roles, "selection roles differ from causal/deployment contract")
    actual_arms = selection["arms"]
    require(len(actual_arms) == len(arms) and len({a["arm_id"] for a in actual_arms}) == len(arms), "duplicate/missing held-out arms")
    normalized_arms = [{"arm_id": a["arm_id"], "family": a["family"], "candidate": candidate(a["candidate"]),
                        "chunked_prefill": a["chunked_prefill"]} for a in actual_arms]
    require(sorted(normalized_arms, key=lambda a: a["arm_id"]) == sorted(arms, key=lambda a: a["arm_id"]), "held-out arms differ from selected knobs")
    compatibility_public = None
    if selection.get("newer_compatibility_sha256") is not None:
        compatibility = read(root, "newer-compatibility.json", hashes)
        require(hashes["newer-compatibility.json"] == selection["newer_compatibility_sha256"], "newer compatibility evidence hash mismatch")
        require(compatibility["compatible"] is True and compatibility["protocol_sha256"] == protocol_sha, "newer compatibility smoke did not pass")
        require(len(compatibility["requests"]) == 8 and all(r["success"] is True and r["output_tokens"] == 16 for r in compatibility["requests"]), "newer smoke requests incomplete")
        smoke_summary = compatibility["summary"]
        smoke_manifest = synthetic("long-prefill", "train", count=8, seed=5, interval=.05, output_tokens=16)
        smoke_run = {"manifest": smoke_manifest, "manifest_sha256": compatibility["manifest_sha256"],
                     "elapsed_s": smoke_summary["overall"]["elapsed_s"], "requests": compatibility["requests"], "summary": smoke_summary}
        verified_smoke_summary, clean_smoke_requests = validate_outcomes(smoke_run, smoke_manifest)
        checksum(compatibility["manifest_sha256"], "newer smoke manifest")
        require(digest(model_hashes(compatibility["model_sha256"])) in weights, "newer smoke used different weights")
        smoke_knobs = {"candidate_id": "compatibility-only", "max_num_batched_tokens": 2048, "max_num_seqs": 64}
        smoke_runtime = validate_runtime(compatibility["runtime"], cfg, smoke_knobs, "newer", True, patch_sha)
        require(compatibility["upstream_backend_sha256"] == provenance["upstream_backend_sha256"], "newer smoke changed client backend")
        smoke_delta, smoke_gauges, smoke_samples = validate_metrics(compatibility["mechanism"])
        compatibility_public = {"source_sha256": hashes["newer-compatibility.json"], "compatible": True,
                                "summary": verified_smoke_summary, "runtime": smoke_runtime,
                                "manifest_sha256": compatibility["manifest_sha256"], "model_sha256": compatibility["model_sha256"],
                                "metrics_delta": smoke_delta, "gauge_stats": smoke_gauges}
        traces["newer-compatibility.json"] = {"manifest": smoke_manifest, "manifest_sha256": compatibility["manifest_sha256"],
                                              "requests": clean_smoke_requests, "metrics_samples": smoke_samples,
                                              "metrics_end_offset_s": compatibility["mechanism"]["metrics_end_offset_s"]}
    for repeat in range(cfg["heldout_repeats"]):
        for arm in arms:
            block = f"r{repeat}-" + arm["arm_id"]
            for mix in cfg["mixes"]:
                for rate in cfg["phases"]["heldout"]["rps"]:
                    case("heldout", block, arm["arm_id"], arm["family"], arm["candidate"], repeat, arm["chunked_prefill"], mix, rate)
    actual_paths = {str(p.relative_to(root)) for phase in ("calibration", "heldout") for p in (root / phase).rglob("*.json")}
    require(actual_paths == expected_paths, "extra/duplicate measured case files")
    require(len(backend_hashes) == 1 and len(client_python) == 1, "measurement client changed across engine versions")
    require(len(physical) == 1, "selected physical GPU/hardware changed")
    require(len(weights) == 1, "model file hashes changed")
    require(len(old_signature) == 1, "paired old engine packages/runtime changed")
    require(len(patch_sources) == 1, "patch source changed across cases")
    public = {"schema": 1, "protocol": cfg, "protocol_sha256": protocol_sha,
              "matrix_shape": {"candidates_per_family": len(grid), "calibration_families": len(calibration_rows),
                               "calibration_cases": sum(row["phase"] == "calibration" for row in cases),
                               "heldout_arms": len(arms), "heldout_repeats": cfg["heldout_repeats"],
                               "heldout_cases": sum(row["phase"] == "heldout" for row in cases)},
              "source_provenance": {"expected_patch_scheduler_sha256": patch_sha,
                                    "policy_sha256": next(iter(patch_sources))[1],
                                    "source_sha256": dict(source_files), "dependencies": dependencies},
              "selection": selection, "selection_sha256": selection_sha,
              "newer_compatibility": compatibility_public,
              "upstream_backend_sha256": next(iter(backend_hashes)), "client_python": next(iter(client_python)),
              "cases": cases, "source_files_sha256": hashes}
    return public, traces


def ranges(data):
    groups = defaultdict(list)
    for row in data["cases"]:
        if row["phase"] == "heldout":
            groups[(row["arm_id"], row["mix"], row["rps"])].append(row)
    result = []
    for (arm, mix, rate), rows in sorted(groups.items()):
        require(len(rows) == data["protocol"]["heldout_repeats"], "incomplete repeated load cell")
        measures = {}
        for field in ("fulfilled_requests_per_s", "p95_ttft_ms", "p95_itl_ms", "output_tokens_per_s", "p95_request_max_itl_ms"):
            values = [r["summary"]["overall"][field] for r in rows if r["summary"]["overall"][field] is not None]
            measures[field] = {"mean": statistics.mean(values) if values else None,
                               "min": min(values) if values else None, "max": max(values) if values else None,
                               "observations": len(values)}
        result.append({"arm_id": arm, "mix": mix, "rps": rate, "repeats": len(rows), "metrics": measures,
                       "requests": sum(r["summary"]["overall"]["requests"] for r in rows),
                       "failures": sum(r["summary"]["overall"]["failures"] for r in rows),
                       "fulfilled": sum(r["summary"]["overall"]["fulfilled"] for r in rows)})
    return result


def role_labels(data):
    labels = {"default_reference": "stock configured default", "tuned_stock": "tuned stock",
              "tuned_patch": "deployment patch", "causal_patch": "patch at stock knobs", "newer_reference": "newer reference (not tuned)"}
    by_arm = defaultdict(list)
    for role, arm in data["selection"]["roles"].items():
        by_arm[arm].append(labels[role])
    return {arm: " / ".join(names) for arm, names in by_arm.items()}


def paired_comparisons(data):
    """All arm comparisons are descriptive and use the same fixed load cells."""
    baseline = data["selection"]["roles"]["tuned_stock"]
    cells = {(row["arm_id"], row["mix"], row["rps"]): row for row in data["load_cells"]}
    result = []
    for row in data["load_cells"]:
        if row["arm_id"] == baseline:
            continue
        stock = cells[(baseline, row["mix"], row["rps"])]
        metrics = {}
        for field, values in row["metrics"].items():
            base = stock["metrics"][field]
            metrics[field] = {"arm_minus_tuned_stock_mean": None if values["mean"] is None or base["mean"] is None else values["mean"] - base["mean"],
                              "observed_ranges_overlap": None if values["mean"] is None or base["mean"] is None else base["min"] <= values["max"] and values["min"] <= base["max"]}
        result.append({"arm_id": row["arm_id"], "baseline_arm_id": baseline, "mix": row["mix"], "rps": row["rps"], "metrics": metrics})
    return result


def plot_curves(data, output):
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'work/matplotlib'))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = role_labels(data)
    palette = (("#6b7280", "^", "--"), ("#0072b2", "o", "-"),
               ("#d55e00", "s", "-"), ("#009e73", "D", ":"), ("#9467bd", "v", "--"))
    metrics = (("fulfilled_requests_per_s", "Fulfilled requests / s", None),
               ("p95_ttft_ms", "Mean per-window p95 TTFT (ms)", data["protocol"]["objectives"]["ttft_ms"]),
               ("p95_itl_ms", "Mean per-window p95 SSE-event ITL (ms)", data["protocol"]["objectives"]["max_itl_ms"]),
               ("output_tokens_per_s", "Successful output tokens / s", None))
    for mix in data["protocol"]["mixes"]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), constrained_layout=True)
        for ax, (field, title, threshold) in zip(axes.flat, metrics):
            observed_max = 0.0
            for index, spec in enumerate(data['selection']['arms']):
                arm = spec['arm_id']
                label = labels[arm]
                if (arm == data['selection']['roles']['tuned_patch'] ==
                        data['selection']['roles']['causal_patch']):
                    label = f"cap{data['protocol']['static_tokens']} (stock knobs)"
                rows = sorted((r for r in data["load_cells"] if r["mix"] == mix and r["arm_id"] == arm), key=lambda r: r["rps"])
                x, y, lo, hi = [], [], [], []
                for row in rows:
                    values = row["metrics"][field]
                    x.append(row["rps"])
                    if values["mean"] is None:
                        y.append(float("nan")); lo.append(0); hi.append(0)
                    else:
                        y.append(values["mean"]); lo.append(values["mean"] - values["min"]); hi.append(values["max"] - values["mean"])
                        observed_max = max(observed_max, values['max'])
                color, marker, linestyle = palette[index % len(palette)]
                ax.errorbar(x, y, yerr=[lo, hi], marker=marker, linestyle=linestyle,
                            color=color, capsize=3, linewidth=1.4, label=label)
            threshold_above_view = threshold is not None and 0 < observed_max < threshold / 2
            if threshold is not None and not threshold_above_view:
                ax.axhline(threshold, color="#777777", linestyle="--", linewidth=.9, label="objective threshold")
            ax.set_xscale("log", base=2)
            rates = data["protocol"]["phases"]["heldout"]["rps"]
            ax.set_xticks(rates, [str(rate) for rate in rates])
            ax.set_xlabel("Offered requests / s")
            ax.set_ylabel(title)
            ax.grid(alpha=.2)
            ax.set_ylim(bottom=0)
            if threshold_above_view:
                ax.set_ylim(0, max(1, observed_max * 1.15))
                ax.text(.98, .97, f"SLO {threshold:g} ms (above view)", transform=ax.transAxes,
                        ha='right', va='top', fontsize=8, color='#555555')
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.suptitle(mix + ": finite-window load sweep\nMean and full range of 3 repeated identical windows; drain included", fontsize=12)
        fig.legend(handles, names, loc="outside lower center", ncol=2, fontsize=8)
        for suffix in ("png", "svg"):
            fig.savefig(Path(output) / f"load-curves-{mix}.{suffix}", dpi=160)
        plt.close(fig)


def markdown(data):
    labels = role_labels(data)
    roles = data["selection"]["roles"]
    indexed = {(r["arm_id"], r["mix"], r["rps"]): r for r in data["load_cells"]}
    shape = data["matrix_shape"]
    lines = ["# Tuned-stock load sweep", "", f"Protocol: `{data['protocol']['protocol_name']}`. The complete fresh calibration matrix contains {shape['candidates_per_family']} candidates per family and {shape['calibration_cases']} measured cases. Held-out evidence contains {shape['heldout_arms']} arms × {shape['heldout_repeats']} repeats, totaling {shape['heldout_cases']} cases. These counts are derived from the frozen protocol and validated files.", "", "Calibration-only selection is recomputed from every candidate, mix and offered load. Held-out requests never participate in selection. The native configured default is a reference; the causal patch comparison uses exactly the tuned stock knobs and old engine version.", "", "| Role | Arm | Batch tokens | Sequence cap | Chunked prefill |", "| --- | --- | ---: | ---: | --- |"]
    for arm in data["selection"]["arms"]:
        knobs = arm["candidate"]
        lines.append(f"| {labels[arm['arm_id']]} | {arm['arm_id']} | {knobs['max_num_batched_tokens']} | {knobs['max_num_seqs']} | {arm['chunked_prefill']} |")
    lines += ["", "## Held-out causal comparison", "", "Means below are over three measurements of the same finite window. Brackets show the full observed range; they are not confidence intervals. Throughput denominators include response draining. TTFT includes dispatch lateness. ITL measures SSE-event spacing, not GPU kernel or individual-token latency.", "", "| Mix | Offered RPS | Stock goodput [min,max] | Patch goodput [min,max] | Goodput comparison | Patch−stock p95 TTFT ms | Patch−stock p95 SSE ITL ms |", "| --- | ---: | ---: | ---: | --- | ---: | ---: |"]
    comparisons = []
    for mix in data["protocol"]["mixes"]:
        for rate in data["protocol"]["phases"]["heldout"]["rps"]:
            stock, patch = [indexed[(roles[role], mix, rate)] for role in ("tuned_stock", "causal_patch")]
            a, b = [row["metrics"]["fulfilled_requests_per_s"] for row in (stock, patch)]
            winner = "patch" if b["mean"] > a["mean"] else "stock" if a["mean"] > b["mean"] else "tie"
            overlaps = a["min"] <= b["max"] and b["min"] <= a["max"]
            def difference(field):
                x, y = stock["metrics"][field]["mean"], patch["metrics"][field]["mean"]
                return "n/a" if x is None or y is None else f"{y-x:+.2f}"
            comparisons.append(winner)
            lines.append(f"| {mix} | {rate} | {a['mean']:.3f} [{a['min']:.3f},{a['max']:.3f}] | {b['mean']:.3f} [{b['min']:.3f},{b['max']:.3f}] | {winner}; ranges {'overlap' if overlaps else 'disjoint'} | {difference('p95_ttft_ms')} | {difference('p95_itl_ms')} |")
    counts = Counter(comparisons)
    failures = sum(r["summary"]["overall"]["failures"] for r in data["cases"] if r["phase"] == "heldout")
    lines += ["", f"Across {len(comparisons)} offered-load/mix cells, observed mean causal goodput favors patch in {counts['patch']}, stock in {counts['stock']}, and ties in {counts['tie']}. These counts describe this frozen matrix; the latency columns retain tradeoffs. Held-out request failures: {failures}.", "", "## Deployment and reference tradeoffs", "", "Every count below compares an arm with tuned stock across the same load/mix cells. Higher/lower means are descriptive; no significance or independent-workload claim is made. Per-cell deltas and observed-range overlap are retained in paired_comparisons.", "", "| Arm role | Goodput higher / lower / tied | p95 TTFT lower / higher / tied | p95 SSE ITL lower / higher / tied | Output TPS higher / lower / tied |", "| --- | ---: | ---: | ---: | ---: |"]
    for arm, label in labels.items():
        rows = [row for row in data["paired_comparisons"] if row["arm_id"] == arm]
        if not rows:
            continue
        def count(field, lower=False):
            deltas = [row["metrics"][field]["arm_minus_tuned_stock_mean"] for row in rows]
            values = [d for d in deltas if d is not None]
            better = sum(d < 0 if lower else d > 0 for d in values)
            worse = sum(d > 0 if lower else d < 0 for d in values)
            tied = sum(d == 0 for d in values)
            suffix = f" ({len(deltas)-len(values)} unavailable)" if len(values) != len(deltas) else ""
            return f"{better} / {worse} / {tied}" + suffix
        lines.append(f"| {label} | {count('fulfilled_requests_per_s')} | {count('p95_ttft_ms', True)} | {count('p95_itl_ms', True)} | {count('output_tokens_per_s')} |")
    lines += ["", "Goodput fulfillment requires an exact-budget success, TTFT ≤ 1,000 ms and every observed SSE interval ≤ 100 ms. Successful-request p95 SSE ITL can hide a failing request's maximum interval; per-request-max ITL, all failures and cohort denominators remain in results.json.", "", "All load curves and deployment/reference arms are retained in load_cells and individual case summaries. When the independently tuned patch chooses different knobs, its deployment curve is separate from the patch-at-stock causal curve. A newer engine reference, when present, passed compatibility smoke and inherits stock's knobs; it is not independently tuned or a causal engine-version comparison.", "", "Prometheus deltas and time-weighted queue gauges are validated against raw snapshots/samples. Scrapes are non-atomic, cadence can slip, and all-prefill/iteration histograms cannot isolate this patch's new-prefill throttle activation. The experiment does not infer a GPU kernel mechanism from those aggregates. Resource snapshots do not prove continuous exclusivity on a shared host.", "", "Compact request outcomes, exact manifests and sampled telemetry are in request-traces.json.gz; source files have SHA-256 fingerprints in results.json. Raw URLs, commands, paths, PIDs, UUIDs and error text are excluded from exported evidence.", ""]
    return "\n".join(lines)


def build(results, output, expected_config=None, skip_plots=False):
    output = Path(output)
    require(not output.exists(), "output exists; choose a fresh report directory")
    data, traces = validate_matrix(results, expected_config)
    data["load_cells"] = ranges(data)
    data["paired_comparisons"] = paired_comparisons(data)
    finite(data)
    public_json = json.dumps(data, sort_keys=True, indent=2, allow_nan=False)
    # Every potentially free-form source section is projected onto allowlists.
    require(not any(marker in public_json for marker in ("http://", "https://", "/Users/", "/home/", "/tmp/", "file://", "gpu_uuid", '"pid"', '"command"')), "private source metadata in export")
    trace_bytes = json.dumps(traces, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    compressed = gzip.compress(trace_bytes, mtime=0)
    data["request_traces_sha256"] = sha(compressed)
    output.mkdir(parents=True)
    (output / "request-traces.json.gz").write_bytes(compressed)
    (output / "results.json").write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    (output / "report.md").write_text(markdown(data))
    if not skip_plots:
        plot_curves(data, output)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()
    build(args.results, args.output, json.loads(Path(args.config).read_text()), args.skip_plots)


if __name__ == "__main__":
    main()
