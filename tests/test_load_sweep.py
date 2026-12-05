import copy
import json
import unittest

from bench.load_sweep import candidate_grid, manifest, select_candidate
from bench.workload import token_ids, validate


def config():
    return {"candidate_grid": {"max_num_batched_tokens": [2048, 256, 512], "max_num_seqs": [64, 16]},
            "phases": {"calibration": {"seed": 1701, "count": 32}, "heldout": {"seed": 2903, "count": 64}},
            "mixes": {
                "decode-heavy": {"cohorts": {"short": {"fraction": .75, "input_tokens": 64, "output_tokens": 128},
                                              "long": {"fraction": .25, "input_tokens": 512, "output_tokens": 128}}},
                "prefill-heavy": {"cohorts": {"short": {"fraction": .5, "input_tokens": 64, "output_tokens": 32},
                                               "long": {"fraction": .5, "input_tokens": 1536, "output_tokens": 32}}}},
            "max_model_len": 2048, "objectives": {"ttft_ms": 1000, "max_itl_ms": 100}}


def selection_fixture():
    grid = candidate_grid(config())[:2]
    plays = [(mix, rate) for mix in ("decode-heavy", "prefill-heavy") for rate in (4, 16, 64)]
    rows = [{"candidate_id": c["candidate_id"], "mix": mix, "rps": rate, "elapsed_s": 2.,
             "summary": {"overall": {"requests": 32, "succeeded": 31, "failures": 1,
                                      "fulfilled": 24, "fulfilled_fraction": .75,
                                      "p95_ttft_ms": 300., "elapsed_s": 2.}}}
            for c in grid for mix, rate in plays]
    return rows, grid, plays


class LoadSweepTests(unittest.TestCase):
    def test_grid_cartesian_sorted_no_mutation(self):
        cfg = config()
        original = copy.deepcopy(cfg)
        grid = candidate_grid(cfg)
        self.assertEqual(len(grid), 6)
        self.assertEqual(grid[0], {"candidate_id": "batch-256-seqs-16", "max_num_batched_tokens": 256, "max_num_seqs": 16})
        self.assertEqual(cfg, original)
        cfg["candidate_grid"]["max_num_seqs"].append(16)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            candidate_grid(cfg)

    def test_uniform_rates_reuse_exact_prompts_order_and_budgets(self):
        for phase in ("calibration", "heldout"):
            for mix in config()["mixes"]:
                slow = manifest(config(), phase, mix, 4)
                fast = manifest(config(), phase, mix, 128)
                validate(slow)
                for i, (a, b) in enumerate(zip(slow["requests"], fast["requests"])):
                    self.assertEqual(a["arrival_s"], i / 4)
                    self.assertEqual(b["arrival_s"], i / 128)
                    self.assertEqual({k: v for k, v in a.items() if k != "arrival_s"},
                                     {k: v for k, v in b.items() if k != "arrival_s"})
                    self.assertEqual(token_ids(a), token_ids(b))
                self.assertEqual(slow, manifest(config(), phase, mix, 4))

    def test_exact_cohort_counts_and_disjoint_phase_identity(self):
        cfg = config()
        for phase, expected in (("calibration", 8), ("heldout", 16)):
            m = manifest(cfg, phase, "decode-heavy", 16)
            self.assertEqual(sum(r["cohort"] == "long" for r in m["requests"]), expected)
            self.assertTrue(all(r["output_tokens"] == 128 for r in m["requests"]))
        a = manifest(cfg, "calibration", "prefill-heavy", 4)
        b = manifest(cfg, "heldout", "prefill-heavy", 4)
        self.assertFalse({r["id"] for r in a["requests"]} & {r["id"] for r in b["requests"]})
        self.assertFalse({r["prompt_seed"] for r in a["requests"]} & {r["prompt_seed"] for r in b["requests"]})
        self.assertTrue(all(r["input_tokens"] + r["output_tokens"] <= 2048 for r in b["requests"]))

    def test_invalid_manifest_inputs(self):
        for rate in (0, -1, float("inf"), float("nan"), True):
            with self.assertRaises(ValueError):
                manifest(config(), "calibration", "decode-heavy", rate)
        cfg = config()
        cfg["phases"]["heldout"]["seed"] = 1701
        with self.assertRaisesRegex(ValueError, "seeds must differ"):
            manifest(cfg, "heldout", "decode-heavy", 4)
        cfg = config()
        cfg["phases"]["calibration"]["count"] = 3
        with self.assertRaisesRegex(ValueError, "exact cohort"):
            manifest(cfg, "calibration", "decode-heavy", 4)
        cfg = config()
        cfg["mixes"]["decode-heavy"]["cohorts"]["long"]["input_tokens"] = 2048
        with self.assertRaisesRegex(ValueError, "context budget"):
            manifest(cfg, "calibration", "decode-heavy", 4)

    def test_selection_ties_and_errors_retained(self):
        rows, grid, plays = selection_fixture()
        result = select_candidate(rows, grid, plays)
        self.assertEqual(result["selected"], grid[0])
        self.assertEqual(result["calibration_rows"], 12)
        self.assertTrue(result["has_errors"])
        self.assertEqual(result["scores"][0]["requests"], 192)
        self.assertEqual(result["scores"][0]["failures"], 6)
        self.assertEqual(result["scores"][0]["goodput_requests_per_s"], 12)
        json.dumps(result, allow_nan=False)

    def test_selection_aggregate_rate_not_mean_per_play_rate(self):
        rows, grid, plays = selection_fixture()
        # First candidate wins five fast plays, but has one huge slow play.
        # Aggregate goodput must lose to the consistently fast second candidate.
        rows[0]["elapsed_s"] = rows[0]["summary"]["overall"]["elapsed_s"] = 100
        selected = select_candidate(rows, grid, plays)["selected"]
        self.assertEqual(selected, grid[1])

    def test_ttft_tie_break(self):
        rows, grid, plays = selection_fixture()
        rows[-1]["summary"]["overall"]["p95_ttft_ms"] = 100
        self.assertEqual(select_candidate(rows, grid, plays)["selected"], grid[1])

    def test_incomplete_duplicate_unexpected_and_heldout_rejected(self):
        rows, grid, plays = selection_fixture()
        for bad in (rows[:-1], rows + [copy.deepcopy(rows[0])]):
            with self.assertRaises(ValueError):
                select_candidate(bad, grid, plays)
        rows[0]["phase"] = "heldout"
        with self.assertRaisesRegex(ValueError, "calibration rows only"):
            select_candidate(rows, grid, plays)
        rows[0]["phase"] = "calibration"
        rows[0]["candidate_id"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unexpected"):
            select_candidate(rows, grid, plays)

    def test_all_error_candidate_eligible_with_zero_score(self):
        rows, grid, plays = selection_fixture()
        for row in rows[:6]:
            row["summary"]["overall"].update(succeeded=0, failures=32, fulfilled=0,
                                              fulfilled_fraction=0, p95_ttft_ms=None)
        result = select_candidate(rows, grid, plays)
        self.assertEqual(result["selected"], grid[1])
        self.assertEqual(result["scores"][1]["goodput_requests_per_s"], 0)
        self.assertIsNone(result["scores"][1]["mean_p95_ttft_ms"])
        json.dumps(result, allow_nan=False)
        for row in rows[6:]:
            row["summary"]["overall"].update(succeeded=0, failures=32, fulfilled=0,
                                              fulfilled_fraction=0, p95_ttft_ms=None)
        with self.assertRaisesRegex(ValueError, "zero calibration goodput"):
            select_candidate(rows, grid, plays)

    def test_invalid_metrics_and_denominators(self):
        for field, value in (("requests", 0), ("failures", 0), ("fulfilled", 32),
                             ("fulfilled_fraction", .5), ("p95_ttft_ms", float("nan")),
                             ("p95_itl_ms", float("inf")), ("elapsed_s", 3)):
            rows, grid, plays = selection_fixture()
            rows[0]["summary"]["overall"][field] = value
            with self.assertRaises(ValueError, msg=field):
                select_candidate(rows, grid, plays)
        rows, grid, plays = selection_fixture()
        rows[0]["summary"]["overall"].update(requests=64, failures=33, fulfilled_fraction=24/64)
        with self.assertRaisesRegex(ValueError, "unmatched request"):
            select_candidate(rows, grid, plays)


if __name__ == "__main__":
    unittest.main()
