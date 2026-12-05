import asyncio
import csv
import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from bench.metrics import percentile, summarize
from bench.replay import replay
from bench.workload import azure, digest, synthetic, token_ids, validate


class WorkloadTests(unittest.TestCase):
    def test_determinism_split_and_cohorts(self):
        train = synthetic("steady", "train", 60)
        self.assertEqual(train, synthetic("steady", "train", 60))
        self.assertNotEqual(digest(train), digest(synthetic("steady", "test", 60)))
        self.assertEqual({r["cohort"] for r in train["requests"]}, {"short", "long"})
        row = train["requests"][0]
        self.assertEqual(len(token_ids(row)), row["input_tokens"])
        self.assertEqual(token_ids(row), token_ids(row))
        validate(train)

    def test_burst_preserves_count_and_shrinks_local_spacing(self):
        steady = synthetic("steady", "test", 24)
        burst = synthetic("bursty", "test", 24)
        self.assertEqual([r["input_tokens"] for r in steady["requests"]],
                         [r["input_tokens"] for r in burst["requests"]])
        self.assertLess(burst["requests"][1]["arrival_s"], steady["requests"][1]["arrival_s"])
        self.assertEqual(burst["requests"][12]["arrival_s"], steady["requests"][12]["arrival_s"])

    def test_azure_window_clipping_and_disjoint_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.csv"
            path.write_text("TIMESTAMP,ContextTokens,GeneratedTokens\n"
                            "2024-05-10T00:00:00Z,64,10\n"
                            "2024-05-10T00:00:02Z,2048,256\n"
                            "2024-05-10T00:00:03Z,80,20\n"
                            "2024-05-10T00:00:05Z,96,20\n")
            train = azure(path, "train", 0, 2, time_scale=0.5)
            test = azure(path, "test", 2, 2, time_scale=0.5)
            self.assertFalse({r["source_row"] for r in train["requests"]} &
                             {r["source_row"] for r in test["requests"]})
            clipped = train["requests"][1]
            self.assertEqual(clipped["arrival_s"], 1.0)
            self.assertEqual(clipped["input_tokens"], 1536)
            self.assertEqual(clipped["output_tokens"], 128)
            self.assertTrue(clipped["input_clipped"] and clipped["output_clipped"])
            self.assertEqual(clipped["original_input_tokens"], 2048)
            with self.assertRaises(ValueError):
                azure(path, "test", 2, 3)

    def test_invalid_arrival_and_duplicate_rejected(self):
        manifest = synthetic("steady", "train", 2)
        manifest["requests"][1]["id"] = manifest["requests"][0]["id"]
        with self.assertRaises(ValueError):
            validate(manifest)


class MetricTests(unittest.TestCase):
    def test_failures_in_denominator_and_tail_gap_fails_objective(self):
        manifest = synthetic("steady", "train", 4)
        rows = [dict(success=True, cohort="short", ttft_s=0.4, itl_s=[0.01, 0.03], output_tokens=3),
                dict(success=True, cohort="long", ttft_s=0.5, itl_s=[0.2, 0.01], output_tokens=3),
                dict(success=True, cohort="long", ttft_s=1.1, itl_s=[0.01], output_tokens=2),
                dict(success=False, cohort="short", ttft_s=0, itl_s=[], output_tokens=0)]
        result = summarize(dict(manifest=manifest, manifest_sha256=digest(manifest), requests=rows))
        self.assertEqual(result["overall"]["fulfilled_fraction"], 0.25)
        self.assertEqual(result["overall"]["failures"], 1)
        self.assertEqual(result["cohorts"]["long"]["fulfilled"], 0)
        self.assertAlmostEqual(result["overall"]["p95_ttft_ms"], 1040)
        self.assertIsNone(percentile([]))
        self.assertEqual(percentile([7]), 7)

    def test_throughput_uses_elapsed_and_successful_exact_budgets(self):
        manifest = synthetic("steady", "train", 3)
        rows = [dict(success=True, cohort="short", ttft_s=0.2, itl_s=[0.02], output_tokens=64),
                dict(success=True, cohort="long", ttft_s=1.2, itl_s=[0.02], output_tokens=32),
                dict(success=False, cohort="short", ttft_s=0, itl_s=[], output_tokens=12)]
        run = dict(manifest=manifest, manifest_sha256=digest(manifest), requests=rows, elapsed_s=2.0)
        overall = summarize(run)["overall"]
        self.assertEqual(overall["requests_per_s"], 1.0)
        self.assertEqual(overall["output_tokens_per_s"], 48.0)
        self.assertEqual(overall["fulfilled_requests_per_s"], 0.5)
        run["elapsed_s"] = 0
        self.assertIsNone(summarize(run)["overall"]["requests_per_s"])


@dataclasses.dataclass
class FakeInput:
    prompt: list
    api_url: str
    prompt_len: int
    output_len: int
    model: str
    ignore_eos: bool
    extra_body: dict


@dataclasses.dataclass
class FakeOutput:
    success: bool = True
    output_tokens: int = 64
    error: str = ""
    ttft: float = 0.01
    itl: list = dataclasses.field(default_factory=lambda: [0.02])
    latency: float = 0.03


class ReplayTests(unittest.TestCase):
    def test_exact_budgets_and_arrival_order_with_upstream_interface(self):
        manifest = synthetic("bursty", "test", 3, interval=0.01)
        observed = []
        async def fake(args):
            observed.append(args)
            return FakeOutput(output_tokens=args.output_len)
        run = asyncio.run(replay(manifest, "unused", "http://127.0.0.1:18091/v1/completions",
                                 "test", request_func=fake, input_cls=FakeInput))
        self.assertEqual(run["summary"]["overall"]["succeeded"], 3)
        for args, row in zip(observed, manifest["requests"]):
            self.assertEqual(args.prompt, token_ids(row))
            self.assertEqual(args.prompt_len, len(args.prompt))
            self.assertTrue(args.ignore_eos)
        self.assertEqual(run["manifest_sha256"], digest(manifest))

    def test_budget_mismatch_and_exception_are_failures(self):
        manifest = synthetic("steady", "train", 2, interval=0.001)
        calls = []
        async def fake(args):
            calls.append(args)
            if len(calls) == 1:
                return FakeOutput(output_tokens=4)
            raise RuntimeError("injected transport error")
        run = asyncio.run(replay(manifest, "unused", "http://localhost:18091/v1/completions",
                                 "test", request_func=fake, input_cls=FakeInput))
        self.assertEqual(run["summary"]["overall"]["failures"], 2)
        self.assertIn("output budget mismatch", run["requests"][0]["error"])
        self.assertIn("injected transport error", run["requests"][1]["error"])
        json.dumps(run, allow_nan=False)

    def test_nonloopback_refused(self):
        with self.assertRaises(ValueError):
            asyncio.run(replay(synthetic("steady", "test", 1), "unused", "http://0.0.0.0:8000", "test"))


if __name__ == "__main__":
    unittest.main()
