import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from bench.workload import digest, synthetic

SPEC = importlib.util.spec_from_file_location("report_builder", Path(__file__).resolve().parents[1] / "scripts/summarize_results.py")
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)
ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.write_text(json.dumps(value))


def fixture(root):
    config = json.loads((ROOT / "configs/experiment.json").read_text())
    config["synthetic"]["count"] = config["azure"]["count"] = 2
    runtime = dict(config=config, gpu=0, initial_gpu_state="GPU-unit-test, 2 MiB, 0 %", vllm="0.8.5.post1",
                   torch="2.6.0", torch_cuda="12.1", scheduler_sha256="scheduler-test", policy_sha256="policy-test",
                   model_sha256={"model.safetensors": "a" * 64},
                   hardware=dict(name="NVIDIA GeForce RTX 2080 Ti", memory_total_mib=11264, driver_version="545.23.08"))
    for split in ("train", "test"):
        write(root / f"{split}-runtime.json", runtime)
        arms = ["native-default", "chunked-default", "static-128", "static-256", "static-512", "adaptive"] if split == "train" else ["native-default", "chunked-default", "static-256", "adaptive", "adaptive-no-aging"]
        for arm in arms:
            for repeat in range(1 if split == "train" else 2):
                for case in report.SCENARIOS:
                    manifest = synthetic(case if case != "azure" else "steady", split, 2)
                    if case == "azure":
                        manifest.pop("scenario")
                        manifest["source"] = "Azure LLM inference trace 2024"
                        manifest["source_sha256"] = "trace-unit-test"
                        for i, row in enumerate(manifest["requests"]):
                            row["source_row"] = i + (0 if split == "train" else 256)
                            row["input_clipped"] = i == 0
                            row["output_clipped"] = i == 1
                    ttft = {"static-128": .4, "static-256": .2, "static-512": .3, "native-default": .1}.get(arm, .2)
                    run = dict(manifest=manifest, manifest_sha256=digest(manifest), model=config["model"],
                               elapsed_s=2.0, upstream_backend_sha256="backend-unit-test",
                               experiment=dict(arm=arm, repeat=repeat, command=["unit-test-fixture"], gpu_after="GPU-unit-test"),
                               requests=[dict(id=r["id"], cohort=r["cohort"], success=True, ttft_s=ttft,
                                              itl_s=[.01], output_tokens=r["output_tokens"]) for r in manifest["requests"]])
                    write(root / f"{split}-{arm}-r{repeat}-{case}.json", run)
    selection = dict(static_tokens=256, criterion=config["selection"], adaptive=config["adaptive"],
                     scores=[[8, -1600.0, 128], [8, -800.0, 256], [8, -1200.0, 512]])
    write(root / "selection.json", selection)
    return config


class ReportTests(unittest.TestCase):
    def test_complete_matrix_recomputed_and_baseline_wins_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            result = report.build(root, config)
            self.assertEqual(result["status"], "measured-complete")
            self.assertEqual(len(result["individual_test_runs"]), 40)
            self.assertEqual(result["trace_provenance"]["train"]["input_clipped_requests"], 1)
            self.assertEqual(result["trace_provenance"]["test"]["output_clipped_requests"], 1)
            self.assertEqual(result["trace_provenance"]["train"]["start_row"], 0)
            self.assertEqual(result["trace_provenance"]["test"]["stop_row_exclusive"], 258)
            self.assertEqual(result["trace_provenance"]["train"]["source_sha256"], "trace-unit-test")
            self.assertEqual(len(result["source_files_sha256"]), 67)
            self.assertEqual(len(result["source_files_sha256"]["selection.json"]), 64)
            self.assertEqual(result["scenarios"]["steady"]["adaptive"]["overall"]["requests"], 4)
            self.assertTrue(any(w["baseline"] == "native-default" and w["metric"] == "mean_run_p95_ttft_ms" for w in result["baseline_wins"]))
            self.assertEqual(result["scenarios"]["steady"]["adaptive"]["overall"]["mean_run_p95_request_max_itl_ms"], 10.0)
            self.assertIn("Mean p95 request-max ITL ms", report.markdown(result))
            self.assertIn("Short and long cohorts", report.markdown(result))
            json.dumps(result, allow_nan=False)

    def test_private_machine_fields_never_exported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            for split in ("train", "test"):
                path = root / f"{split}-runtime.json"
                runtime = json.loads(path.read_text())
                runtime.update(hostname="private-machine.example", user_path="/home/private-user/project",
                               pid=987654, nvidia_smi="other-workload PID 987654 /home/private-user",
                               pip_freeze="package @ file:///home/private-user", initial_gpu_state="GPU-private-uuid, 2 MiB, 0 %")
                runtime["hardware"]["all_devices"] = "other-private-workload"
                write(path, runtime)
            result = report.build(root, config)
            serialized = json.dumps(result) + report.markdown(result)
            for private in ("private-machine", "private-user", "987654", "GPU-private-uuid", "other-private-workload",
                            "nvidia_smi", "pip_freeze", "initial_gpu_state"):
                self.assertNotIn(private, serialized)
            self.assertEqual(set(result["runtime"]["train"]),
                             {"vllm", "torch", "torch_cuda", "scheduler_sha256", "policy_sha256", "gpu", "model_sha256", "hardware"})

    def test_private_weight_paths_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            for split in ("train", "test"):
                path = root / f"{split}-runtime.json"
                runtime = json.loads(path.read_text())
                runtime["model_sha256"] = {"/home/private-user/model.safetensors": "a" * 64}
                write(path, runtime)
            with self.assertRaisesRegex(ValueError, "basenames"):
                report.build(root, config)

    def test_partial_matrix_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            (root / "test-adaptive-r1-azure.json").unlink()
            with self.assertRaisesRegex(ValueError, "incomplete matrix"):
                report.build(root, config)
            self.assertFalse((root / "benchmark-report.md").exists())

    def test_selection_must_match_training_and_not_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            path = root / "train-static-128-r0-steady.json"
            run = json.loads(path.read_text())
            # Make the selected candidate lose a request in training.
            for case in report.SCENARIOS:
                path = root / f"train-static-256-r0-{case}.json"
                run = json.loads(path.read_text())
                run["requests"][0]["success"] = False
                write(path, run)
            with self.assertRaisesRegex(ValueError, "training-only scores"):
                report.build(root, config)

    def test_unpaired_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            path = root / "test-adaptive-r0-steady.json"
            run = json.loads(path.read_text())
            run["manifest"]["requests"][0]["prompt_seed"] += 1
            run["manifest_sha256"] = digest(run["manifest"])
            write(path, run)
            with self.assertRaisesRegex(ValueError, "unpaired manifest"):
                report.build(root, config)

    def test_overlapping_trace_windows_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            for path in root.glob("test-*-azure.json"):
                run = json.loads(path.read_text())
                for i, row in enumerate(run["manifest"]["requests"]):
                    row["source_row"] = i
                run["manifest_sha256"] = digest(run["manifest"])
                write(path, run)
            with self.assertRaisesRegex(ValueError, "windows overlap"):
                report.build(root, config)

    def test_changed_runtime_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = fixture(root)
            path = root / "test-runtime.json"
            value = json.loads(path.read_text())
            value["torch"] = "changed"
            write(path, value)
            with self.assertRaisesRegex(ValueError, "runtime mismatch"):
                report.build(root, config)


if __name__ == "__main__":
    unittest.main()
