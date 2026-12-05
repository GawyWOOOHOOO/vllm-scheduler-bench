"""Synthetic validation fixtures; these are never performance evidence."""
from copy import deepcopy
import gzip
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from bench import engine_metrics
from bench.load_sweep import candidate_grid, manifest, select_candidate
from bench.metrics import summarize
from bench.workload import digest, synthetic

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("load_sweep_report", ROOT / "scripts/report_load_sweep.py")
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def metric_snapshot(step):
    return {"identity_sha256": "9" * 64,
            "gauges": {name: float(step) for name in engine_metrics.GAUGES},
            "counters": {name: float(step * 10) for name in engine_metrics.COUNTERS},
            "histograms": {name: {"buckets": {"1.0": float(step), "+Inf": float(step)},
                                  "sum": float(step), "count": float(step)} for name in engine_metrics.HISTOGRAMS}}


def mechanisms(elapsed=1):
    before, after = metric_snapshot(0), metric_snapshot(1)
    samples = [{"started_offset_s": 0., "offset_s": .01, "elapsed_s": .01, "metrics": before},
               {"started_offset_s": elapsed-.01, "offset_s": elapsed, "elapsed_s": .01, "metrics": after}]
    return {"metrics_before": before, "metrics_after": after, "metrics_delta": engine_metrics.delta(before, after),
            "metrics_samples": samples, "metrics_end_offset_s": elapsed, "gauge_stats": engine_metrics.gauge_stats(samples, elapsed),
            "metrics_settled": True, "sampling_origin": "own sampler clock"}


def runtime(cfg, knobs, family, chunked, patch_sha):
    newer = family == "newer"
    version = "0.9.2+cu118" if newer else "0.8.5.post1+cu121"
    value = {"python": "3.10.12", "vllm": version, "torch": "2.6.0+cu118", "torch_cuda": "11.8",
             "packages": {"vllm": version, "torch": "2.6.0+cu118", "transformers": "4.51.3", "xformers": "0.0.29.post2",
                          "numpy": "1.26.4", "triton": "3.2.0", "tokenizers": "0.21.4"},
             "scheduler_sha256": patch_sha if family == "patch" else "e"*64 if newer else cfg["upstream_pristine_scheduler_sha256"],
             "policy_sha256": report.sha((ROOT / "scheduler_policy/prefill_policy.py").read_bytes()) if family == "patch" else None,
             "policy_module_present": family == "patch", "family": family,
             "hardware": {"name": "NVIDIA GeForce RTX 2080 Ti", "memory_total_mib": 11264, "driver_version": "545.23.08"},
             "initial_resources": {"memory_used_mib": 2, "utilization_percent": 0, "compute_process_count": 0},
             "config": {"model": cfg["model"], "model_revision": cfg["model_revision"], "served_model_name": cfg["served_model_name"],
                        "dtype": cfg["dtype"], "max_model_len": cfg["max_model_len"], "max_num_batched_tokens": knobs["max_num_batched_tokens"],
                        "max_num_seqs": knobs["max_num_seqs"], "gpu_memory_utilization": cfg["gpu_memory_utilization"], "seed": cfg["seed"],
                        "chunked_prefill": chunked, "prefix_caching": False, "enforce_eager": True, "attention_backend": "XFORMERS"}}
    return value


def measured(workload, cfg, elapsed):
    requests = [{"id": r["id"], "cohort": r["cohort"], "arrival_s": r["arrival_s"],
                 "dispatch_lag_s": .001, "success": True, "error": "", "ttft_s": .1,
                 "itl_s": [.01] * (r["output_tokens"]-1), "latency_s": .2,
                 "output_tokens": r["output_tokens"], "input_tokens": r["input_tokens"]} for r in workload["requests"]]
    value = {"schema": 1, "manifest": workload, "manifest_sha256": digest(workload),
             "model": cfg["served_model_name"], "url": "http://127.0.0.1:18093/v1/completions",
             "upstream_backend_sha256": "c"*64, "python": "3.10.12", "elapsed_s": elapsed, "requests": requests}
    value["summary"] = summarize(value)
    return value


def fixture(root, newer=False, protocol_version=1, full_matrix=False):
    cfg = json.loads((ROOT / f"configs/load-sweep-v{protocol_version}.json").read_text())
    if not full_matrix:
        cfg["candidate_grid"] = {"max_num_batched_tokens": [256, 512], "max_num_seqs": [16]}
        if "candidate_count" in cfg:
            cfg["candidate_count"] = 2
        for phase in cfg["phases"].values():
            phase.update(count=4, rps=[4, 16])
    source_names = ["bench/load_sweep.py", "bench/load_server.py", "bench/engine_metrics.py", "bench/replay.py",
                    "bench/metrics.py", "scripts/run_load_sweep.py", "patches/v0.8.5.post1-new-prefill.patch"]
    patch_sha = "b" * 64
    provenance = {"expected_patch_scheduler_sha256": patch_sha, "policy_sha256": report.sha((ROOT / "scheduler_policy/prefill_policy.py").read_bytes()),
                  "upstream_backend_sha256": "c"*64, "source_sha256": {name: report.sha((ROOT/name).read_bytes()) for name in source_names}}
    probe = runtime(cfg, candidate_grid(cfg)[0], "stock", True, patch_sha)
    environment = {key: probe[key] for key in ("python", "torch", "torch_cuda", "packages")}
    environment["vllm_unmodified_tree_sha256"] = "f"*64
    provenance["dependencies"] = {"stock": deepcopy(environment), "patch": deepcopy(environment)}
    write(root / "protocol.json", {"config": cfg, "protocol_sha256": digest(cfg), "provenance": provenance})
    grid = candidate_grid(cfg)
    calibration, hashes = {"stock": [], "patch": []}, {}
    weights = {"model.safetensors": "a"*64}

    def one(phase, block, arm, family, knobs, repeat, chunked, mix, rate, selection_hash=None):
        elapsed = 1.0
        if phase == "calibration":
            elapsed = 1.0 if (family == "stock") == (knobs["max_num_batched_tokens"] == 256) else 2.0
        workload = manifest(cfg, phase, mix, rate)
        elapsed += workload["requests"][-1]["arrival_s"]
        value = measured(workload, cfg, elapsed)
        resources = {"memory_used_mib": 5000, "utilization_percent": 0, "compute_process_count": 1,
                     "owned_compute_processes": 1, "foreign_compute_processes": 0}
        value["experiment"] = {"phase": phase, "block_id": block, "arm_id": arm, "family": family,
                               "candidate": knobs, "repeat": repeat, "chunked_prefill": chunked,
                               "protocol_sha256": digest(cfg), "selection_sha256": selection_hash,
                               "model_sha256": weights, "gpu": 0, "server_runtime": runtime(cfg, knobs, family, chunked, patch_sha),
                               "resources_before": resources, "resources_after": resources, **mechanisms(elapsed)}
        relative = f"{phase}/{block}/{mix}-rps{rate}.json"
        write(root / relative, value)
        if phase == "calibration":
            hashes[relative] = report.sha((root / relative).read_bytes())
            calibration[family].append({"phase": phase, "candidate_id": knobs["candidate_id"], "mix": mix,
                                        "rps": rate, "elapsed_s": elapsed, "summary": value["summary"]})

    plays = [(mix, rate) for mix in cfg["mixes"] for rate in cfg["phases"]["calibration"]["rps"]]
    for knobs in grid:
        for family in ("stock", "patch"):
            block = family + "-" + knobs["candidate_id"]
            for mix, rate in plays:
                one("calibration", block, family, family, knobs, 0, True, mix, rate)
    selection = {"protocol_sha256": digest(cfg), "calibration": {family: select_candidate(rows, grid, plays) for family, rows in calibration.items()},
                 "input_sha256": hashes, "newer_compatibility_sha256": None}
    if newer:
        workload = synthetic("long-prefill", "train", count=8, seed=5, interval=.05, output_tokens=16)
        smoke = measured(workload, cfg, 1)
        knobs = {"candidate_id": "compatibility-only", "max_num_batched_tokens": 2048, "max_num_seqs": 64}
        compat = {"compatible": True, "protocol_sha256": digest(cfg), "manifest_sha256": smoke["manifest_sha256"],
                  "runtime": runtime(cfg, knobs, "newer", True, patch_sha), "summary": smoke["summary"], "requests": smoke["requests"],
                  "model_sha256": weights, "upstream_backend_sha256": "c"*64, "mechanism": mechanisms(1)}
        write(root / "newer-compatibility.json", compat)
        selection["newer_compatibility_sha256"] = report.sha((root / "newer-compatibility.json").read_bytes())
    selection["arms"], selection["roles"] = report.expected_arms(selection, cfg)
    write(root / "selection.json", selection)
    for repeat in range(cfg["heldout_repeats"]):
        for arm in selection["arms"]:
            for mix in cfg["mixes"]:
                for rate in cfg["phases"]["heldout"]["rps"]:
                    one("heldout", f"r{repeat}-{arm['arm_id']}", arm["arm_id"], arm["family"], arm["candidate"], repeat,
                        arm["chunked_prefill"], mix, rate, digest(selection))
    return cfg


class LoadSweepReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "results"
        self.output = Path(self.temp.name) / "report"
        self.cfg = fixture(self.root)

    def path(self, prefix="heldout/r0-stock-tuned"):
        return sorted((self.root / prefix).glob("*.json"))[0]

    def change(self, path, change):
        value = json.loads(path.read_text())
        change(value)
        write(path, value)

    def build(self):
        return report.build(self.root, self.output, self.cfg, skip_plots=True)

    def test_complete_matrix_and_distinct_causal_deployment_roles(self):
        data = self.build()
        self.assertEqual(len(data["cases"]), 64)
        self.assertEqual(data["selection"]["roles"]["causal_patch"], "patch-at-stock")
        self.assertEqual(data["selection"]["roles"]["tuned_patch"], "patch-tuned")
        self.assertEqual(len(data["load_cells"]), 16)
        self.assertTrue(all(c["metrics"]["fulfilled_requests_per_s"]["observations"] == 3 for c in data["load_cells"]))
        raw = gzip.decompress((self.output / "request-traces.json.gz").read_bytes()).decode()
        self.assertIn('"manifest"', raw)
        self.assertNotIn("http://", raw)
        self.assertNotIn("http://", (self.output / "results.json").read_text())
        with self.assertRaisesRegex(ValueError, "output exists"):
            self.build()

    def test_missing_and_extra_cases_fail_closed(self):
        path = self.path()
        saved = path.read_bytes()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "incomplete matrix"):
            self.build()
        self.assertFalse(self.output.exists())
        path.write_bytes(saved)
        (path.parent / "duplicate.json").write_bytes(saved)
        with self.assertRaisesRegex(ValueError, "extra/duplicate"):
            self.build()

    def test_manifest_and_summary_recomputed(self):
        path = self.path()
        saved = path.read_bytes()
        def bad_manifest(value):
            value["manifest"]["requests"][0]["prompt_seed"] += 1
            value["manifest_sha256"] = digest(value["manifest"])
        self.change(path, bad_manifest)
        with self.assertRaisesRegex(ValueError, "frozen workload"):
            self.build()
        path.write_bytes(saved)
        self.change(path, lambda v: v["summary"]["cohorts"]["short"].update(p95_itl_ms=99))
        with self.assertRaisesRegex(ValueError, "recomputed request metrics"):
            self.build()

    def test_failure_denominators_and_private_errors_preserved_safely(self):
        path = self.path()
        def failure(value):
            value["requests"][0].update(success=False, error="TimeoutError /home/secret http://private PID 123")
            value["summary"] = summarize(value)
            value["experiment"]["server_runtime"].update(hostname="secret-host", command="/home/secret/run", pid=123)
        self.change(path, failure)
        data = self.build()
        row = next(c for c in data["cases"] if c["source_sha256"] == report.sha(path.read_bytes()))
        self.assertEqual(row["summary"]["overall"]["requests"], 4)
        self.assertEqual(row["summary"]["overall"]["failures"], 1)
        self.assertEqual(row["error_counts"], {"timeout": 1})
        serialized = (self.output / "results.json").read_text() + gzip.decompress((self.output / "request-traces.json.gz").read_bytes()).decode()
        for private in ("/home/secret", "secret-host", "http://private", "PID 123"):
            self.assertNotIn(private, serialized)

    def test_calibration_selection_and_input_hashes_recomputed(self):
        path = self.root / "selection.json"
        self.change(path, lambda value: value["calibration"]["stock"]["scores"][0].update(goodput_requests_per_s=999))
        with self.assertRaisesRegex(ValueError, "calibration-only recomputation"):
            self.build()

    def test_gpu_and_backend_are_constant_across_all_blocks(self):
        path = self.path("heldout/r2-patch-tuned")
        saved = path.read_bytes()
        self.change(path, lambda value: value["experiment"].update(gpu=1))
        with self.assertRaisesRegex(ValueError, "physical GPU/hardware changed"):
            self.build()
        path.write_bytes(saved)
        self.change(path, lambda value: value.update(upstream_backend_sha256="d"*64))
        with self.assertRaisesRegex(ValueError, "measurement client differs"):
            self.build()

    def test_scheduler_policy_and_knobs_are_verified(self):
        path = self.path()
        saved = path.read_bytes()
        self.change(path, lambda value: value["experiment"]["server_runtime"].update(policy_module_present=True, policy_sha256="d"*64))
        with self.assertRaisesRegex(ValueError, "policy module leaked"):
            self.build()
        path.write_bytes(saved)
        self.change(path, lambda value: value["experiment"]["server_runtime"]["config"].update(max_num_seqs=999))
        with self.assertRaisesRegex(ValueError, "execution flags/knobs"):
            self.build()

    def test_prometheus_delta_gauges_and_nonfinite_rejected(self):
        path = self.path()
        saved = path.read_bytes()
        self.change(path, lambda value: value["experiment"]["metrics_delta"]["counters"].update({engine_metrics.COUNTERS[0]: 999}))
        with self.assertRaisesRegex(ValueError, "delta differs"):
            self.build()
        path.write_bytes(saved)
        self.change(path, lambda value: value["experiment"]["gauge_stats"].update(coverage_fraction=.9))
        with self.assertRaisesRegex(ValueError, "gauge statistics differ"):
            self.build()
        path.write_bytes(saved)
        self.change(path, lambda value: value["requests"][0].update(ttft_s=float("nan")))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.build()

    def test_newer_reference_requires_actual_compatibility_evidence(self):
        other = Path(self.temp.name) / "newer"
        config = fixture(other, newer=True)
        data = report.build(other, self.output, config, skip_plots=True)
        self.assertEqual(data["selection"]["roles"]["newer_reference"], "newer-reference")
        compat = other / "newer-compatibility.json"
        self.change(compat, lambda value: value.update(compatible=False))
        with self.assertRaisesRegex(ValueError, "compatibility evidence hash mismatch"):
            report.validate_matrix(other, config)

    def test_full_environment_fingerprints_and_build_suffix_are_verified(self):
        wrapper = self.root / "protocol.json"
        saved = wrapper.read_bytes()
        self.change(wrapper, lambda value: value["provenance"]["dependencies"]["patch"]["packages"].update(aiohttp="99.0"))
        with self.assertRaisesRegex(ValueError, "full dependency environments differ"):
            self.build()
        wrapper.write_bytes(saved)
        path = self.path()
        saved_case = path.read_bytes()
        self.change(path, lambda value: value["experiment"]["server_runtime"]["packages"].update(numpy="99.0"))
        with self.assertRaisesRegex(ValueError, "package version differs from matched"):
            self.build()
        path.write_bytes(saved_case)
        def invalid_version(value):
            value["experiment"]["server_runtime"]["vllm"] = "0.8.5.post1+unreviewed"
            value["experiment"]["server_runtime"]["packages"]["vllm"] = "0.8.5.post1+unreviewed"
        self.change(path, invalid_version)
        with self.assertRaisesRegex(ValueError, "wrong old vLLM version"):
            self.build()

    def test_complete_eight_candidate_v2_matrix_uses_only_fresh_evidence(self):
        other = Path(self.temp.name) / "v2-results"
        config = fixture(other, protocol_version=2, full_matrix=True)
        # Exercise the production v2 default, including every rate, count, seed,
        # candidate and held-out repeat. These fixture values are not GPU results.
        data = report.build(other, self.output, skip_plots=True)
        self.assertEqual(config, json.loads((ROOT / "configs/load-sweep-v2.json").read_text()))
        self.assertEqual(data["matrix_shape"], {"candidates_per_family": 8, "calibration_families": 2,
                                              "calibration_cases": 96, "heldout_arms": 4,
                                              "heldout_repeats": 3, "heldout_cases": 144})
        self.assertEqual(len(data["cases"]), 240)
        self.assertEqual(len(data["selection"]["input_sha256"]), 96)
        for family in ("stock", "patch"):
            result = data["selection"]["calibration"][family]
            self.assertEqual(len(result["scores"]), 8)
            self.assertEqual(result["calibration_rows"], 48)
        self.assertEqual(sum(c["summary"]["overall"]["requests"] for c in data["cases"] if c["phase"] == "calibration"), 3072)
        self.assertEqual(sum(c["summary"]["overall"]["requests"] for c in data["cases"] if c["phase"] == "heldout"), 9216)
        text = (self.output / "report.md").read_text()
        self.assertIn("tuned-stock-load-sweep-v2", text)
        self.assertIn("8 candidates per family and 96 measured cases", text)
        # A case carrying the earlier protocol fingerprint cannot replace a
        # required v2 midpoint case, even though the workload grid is otherwise
        # generated from the current manifest contract.
        midpoint = next((other / "calibration").glob("stock-batch-1024-seqs-16/*.json"))
        value = json.loads(midpoint.read_text())
        value["experiment"]["protocol_sha256"] = digest(self.cfg)
        write(midpoint, value)
        with self.assertRaisesRegex(ValueError, "execution/selection metadata mismatch"):
            report.validate_matrix(other)


if __name__ == "__main__":
    unittest.main()
