"""CPU checks of policy and the actual patched upstream scheduling method."""
import ast
from collections import deque
from dataclasses import replace
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

from scheduler_policy.prefill_policy import NewPrefillPolicy
from scripts.apply_patch import apply

ROOT = Path(__file__).resolve().parents[1]


class PolicyTests(unittest.TestCase):
    def test_pressure_monotonic_and_bounds(self):
        policy = NewPrefillPolicy(mode="adaptive", max_wait_ms=0)
        caps = [policy.cap(1024, decodes, 10000) for decodes in range(100)]
        self.assertEqual(caps, sorted(caps, reverse=True))
        self.assertEqual(caps[0], 1024)
        self.assertEqual(caps[-1], 64)
        for available in (0, 1, 63, 256, 1024):
            for decodes in (0, 4, 40):
                self.assertLessEqual(policy.cap(available, decodes, 0), available)
                self.assertGreaterEqual(policy.cap(available, decodes, 0), 0)

    def test_aging_threshold_and_ablation(self):
        policy = NewPrefillPolicy(mode="adaptive")
        self.assertEqual(policy.cap(900, 30, 499.999), 64)
        self.assertEqual(policy.cap(900, 30, 500), 900)
        self.assertEqual(replace(policy, max_wait_ms=0).cap(900, 30, 99999), 64)

    def test_default_and_static(self):
        self.assertEqual(NewPrefillPolicy().cap(1024, 99, 0), 1024)
        policy = NewPrefillPolicy(mode="static", static_tokens=128)
        self.assertEqual(policy.cap(1024, 99, 99999), 128)
        self.assertEqual(policy.cap(64, 99, 0), 64)

    def test_environment_and_invalid_configs(self):
        self.assertEqual(NewPrefillPolicy.from_env({}), NewPrefillPolicy())
        self.assertEqual(NewPrefillPolicy.from_env({
            "VLLM_NEW_PREFILL_MODE": "static",
            "VLLM_NEW_PREFILL_STATIC_TOKENS": "512"}).static_tokens, 512)
        for values in ({"mode": "typo"}, {"static_tokens": 0},
                       {"min_tokens": 2048}, {"tokens_per_decode": -1},
                       {"max_wait_ms": -1}, {"max_wait_ms": float("nan")}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                NewPrefillPolicy(**values)


class Budget:
    def __init__(self, token_budget, max_num_seqs):
        self.token_budget = token_budget
        self.max_num_seqs = max_num_seqs
        self.num_batched_tokens = 0
        self.num_cached_tokens = 0
        self.num_curr_seqs = 0

    def remaining_token_budget(self):
        return self.token_budget - self.num_batched_tokens


def empty():
    return NS(seq_groups=[], ignored_seq_groups=[], num_lookahead_slots=0,
              decode_seq_groups=[], prefill_seq_groups=[], blocks_to_copy=[],
              blocks_to_swap_in=[], blocks_to_swap_out=[], preempted=[],
              swapped_out=[], infeasible_seq_groups=[])


class PatchedSchedulerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        candidates = [ROOT / "work/vllm/vllm/core/scheduler.py", ROOT / "work/scheduler.py"]
        source = next((p for p in candidates if p.is_file()), None)
        if source is None:
            raise unittest.SkipTest("fetch pinned upstream into work/vllm to test patch integration")
        cls.temp = tempfile.TemporaryDirectory()
        upstream = Path(cls.temp.name)
        target = upstream / "vllm/core/scheduler.py"
        target.parent.mkdir(parents=True)
        target.write_bytes(source.read_bytes())
        apply(upstream, check=True)
        apply(upstream)
        cls.assertion_policy = upstream / "vllm/core/prefill_policy.py"
        tree = ast.parse(target.read_text())
        scheduler = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
        method = next(n for n in scheduler.body if isinstance(n, ast.FunctionDef)
                      and n.name == "_schedule_chunked_prefill")
        # Compile the actual upstream method, with only its dependencies stubbed.
        method.returns = None
        module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
        cls.clock = NS(time=lambda: 100.0)
        namespace = {"SchedulingBudget": Budget, "Set": set, "time": cls.clock,
                     "SchedulerPrefillOutputs": NS(create_empty=empty),
                     "SchedulerSwappedInOutputs": NS(create_empty=empty),
                     "PartialPrefillMetadata": NS(from_queues=lambda **kw: None),
                     "SchedulerOutputs": lambda **kw: NS(**kw)}
        exec(compile(module, str(target), "exec"), namespace)
        cls.method = staticmethod(namespace[method.name])
        chunk = next(n for n in scheduler.body if isinstance(n, ast.FunctionDef)
                     and n.name == "_chunk_new_tokens_to_schedule")
        chunk.decorator_list = []
        chunk.returns = None
        for argument in chunk.args.args:
            argument.annotation = None
        chunk_module = ast.fix_missing_locations(ast.Module(body=[chunk], type_ignores=[]))
        exec(compile(chunk_module, str(target), "exec"), namespace)
        cls.chunk = staticmethod(namespace[chunk.name])

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "temp"):
            cls.temp.cleanup()

    def make_scheduler(self, policy, age_ms=0, fail=False):
        scheduler = NS(scheduler_config=NS(max_num_batched_tokens=1024,
                                           max_num_seqs=64, is_multi_step=False),
                       running=[], waiting=deque([NS(metrics=NS(arrival_time=100-age_ms/1000))]),
                       swapped=deque(), new_prefill_policy=policy)
        captured = {}

        def running(budget, *args, **kwargs):
            captured["budget"] = budget
            budget.num_batched_tokens = 32
            result = empty()
            result.decode_seq_groups = [NS(seq_group=i) for i in range(32)]
            return result

        def prefills(budget, *args, **kwargs):
            captured["new_tokens"] = budget.remaining_token_budget()
            if fail:
                raise RuntimeError("allocation failed")
            budget.num_batched_tokens += budget.remaining_token_budget()
            return empty()

        scheduler._schedule_running = running
        scheduler._schedule_swapped = lambda *args: empty()
        scheduler._schedule_prefills = prefills
        scheduler._order_finishing_prefills_first = lambda groups: []
        return scheduler, captured

    def test_patch_policy_matches_tested_source(self):
        self.assertEqual(self.assertion_policy.read_bytes(),
                         (ROOT / "scheduler_policy/prefill_policy.py").read_bytes())

    def test_actual_scheduler_default_static_adaptive_and_aging(self):
        for policy, age, expected in [
            (NewPrefillPolicy(), 0, 992),
            (NewPrefillPolicy(mode="static", static_tokens=256), 0, 256),
            (NewPrefillPolicy(mode="adaptive"), 0, 64),
            (NewPrefillPolicy(mode="adaptive"), 501, 992),
            (NewPrefillPolicy(mode="adaptive", max_wait_ms=0), 501, 64),
        ]:
            with self.subTest(policy=policy, age=age):
                scheduler, captured = self.make_scheduler(policy, age)
                output = self.method(scheduler)
                self.assertEqual(captured["new_tokens"], expected)
                self.assertEqual(captured["budget"].token_budget, 1024)
                self.assertEqual(output.num_batched_tokens, expected + 32)
                self.assertEqual(len(output.scheduled_seq_groups), 32)

    def test_upstream_chunking_respects_cap_and_cache_block_rounding(self):
        config = NS(is_multi_step=False)
        budget = Budget(token_budget=102, max_num_seqs=64)
        budget.num_batched_tokens = 32
        # 70 tokens remain: upstream rounds to 64 when prefix caching is on.
        for prefix_cache, expected in ((False, 70), (True, 64)):
            cache = NS(enable_prefix_caching=prefix_cache, block_size=16)
            self.assertEqual(self.chunk(config, cache, budget, 4096, 1000,
                                        [0, 1024], NS(schedulable_prefills=1)),
                             expected)

    def test_budget_restored_on_upstream_exception(self):
        scheduler, captured = self.make_scheduler(NewPrefillPolicy(mode="adaptive"), fail=True)
        with self.assertRaisesRegex(RuntimeError, "allocation failed"):
            self.method(scheduler)
        self.assertEqual(captured["budget"].token_budget, 1024)

    def test_tampered_source_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            apply(Path(self.temp.name))


if __name__ == "__main__":
    unittest.main()
