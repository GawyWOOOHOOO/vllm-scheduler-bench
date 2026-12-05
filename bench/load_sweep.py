"""Frozen uniform-arrival load sweeps and calibration-only knob selection.

No GPU service is simulated here. The runner measures each replay and supplies
complete summaries. Failures remain in denominators and in selection evidence.
"""

from fractions import Fraction
import hashlib
import math
import random

from .workload import validate


def _positive_int(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _rate(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("RPS must be finite and positive")
    return float(value)


def candidate_grid(config):
    """Cartesian product in ascending deterministic order; reject duplicate knobs."""
    grid = config["candidate_grid"]
    batches, sequences = grid["max_num_batched_tokens"], grid["max_num_seqs"]
    for name, values in (("max_num_batched_tokens", batches), ("max_num_seqs", sequences)):
        if not values:
            raise ValueError(f"empty {name} grid")
        for value in values:
            _positive_int(value, name)
        if len(set(values)) != len(values):
            raise ValueError(f"duplicate {name} grid entry")
    return [{"candidate_id": f"batch-{batch}-seqs-{seq}",
             "max_num_batched_tokens": batch, "max_num_seqs": seq}
            for batch in sorted(batches) for seq in sorted(sequences)]


def manifest(config, phase, mix, rps):
    """Exact cohort counts, then fixed shuffle; only arrival times vary with RPS.

    Counts must realize each declared fraction exactly. Prompt seeds, request IDs,
    and length/cohort ordering depend on phase and mix, never rate, arm, or repeat.
    Calibration and held-out must use distinct configured seeds.
    """
    rate = _rate(rps)
    phases = config["phases"]
    if phase not in {"calibration", "heldout"} or phase not in phases:
        raise ValueError("unknown phase")
    if set(phases) != {"calibration", "heldout"}:
        raise ValueError("configure calibration and heldout phases only")
    if any(type(p["seed"]) is not int for p in phases.values()):
        raise ValueError("phase seeds must be integers")
    if phases["calibration"]["seed"] == phases["heldout"]["seed"]:
        raise ValueError("calibration and heldout seeds must differ")
    count = _positive_int(phases[phase]["count"], "request count")
    context = _positive_int(config.get("max_model_len", 2048), "context")
    if context > 2048:
        raise ValueError("this protocol limits context to 2048")
    cohorts = config["mixes"][mix]["cohorts"]
    if set(cohorts) != {"short", "long"}:
        raise ValueError("mix must define short and long cohorts")
    fractions = {name: Fraction(str(spec["fraction"])) for name, spec in cohorts.items()}
    if any(v <= 0 for v in fractions.values()) or sum(fractions.values()) != 1:
        raise ValueError("cohort fractions must be positive and sum to one")
    population = []
    for name in ("short", "long"):
        spec = cohorts[name]
        n = fractions[name] * count
        if n.denominator != 1:
            raise ValueError("request count cannot realize exact cohort fractions")
        inp = _positive_int(spec["input_tokens"], "input tokens")
        out = _positive_int(spec["output_tokens"], "output tokens")
        if inp + out > context:
            raise ValueError("request exceeds context budget")
        population.extend([(name, inp, out)] * int(n))
    seed = phases[phase]["seed"]
    # Stable across Python processes; built-in hash() is intentionally not used.
    mix_salt = int.from_bytes(hashlib.sha256(mix.encode()).digest()[:8], "big")
    rng = random.Random(seed + mix_salt)
    rng.shuffle(population)
    requests = [{"id": f"{phase}-{mix}-{i}", "arrival_s": i / rate,
                 "input_tokens": inp, "output_tokens": out, "cohort": cohort,
                 "prompt_seed": rng.randrange(2**32), "source_row": None}
                for i, (cohort, inp, out) in enumerate(population)]
    if not math.isfinite(1 / rate) or any(not math.isfinite(r["arrival_s"]) for r in requests):
        raise ValueError("RPS produces nonfinite arrival schedule")
    objectives = config.get("objectives", {"ttft_ms": 1000.0, "max_itl_ms": 100.0})
    _finite_tree(objectives)
    result = {"schema": 1, "source": "synthetic", "scenario": mix, "split": phase,
              "seed": seed, "offered_rps": rate, "interval_s": 1 / rate,
              "arrival_process": "fixed uniform open loop; arrival_s=i/rps",
              "objectives": dict(objectives), "max_model_len": context,
              "prompt_method": "deterministic synthetic token IDs in [1000,10000)",
              "requests": requests}
    validate(result)
    return result


def _finite_tree(value):
    if isinstance(value, dict):
        for item in value.values():
            _finite_tree(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _finite_tree(item)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value):
            raise ValueError("nonfinite metric")


def select_candidate(rows, expected_grid, expected_play_keys):
    """Validate the full calibration matrix and maximize aggregate goodput.

    Each play key is a (mix, rps) pair. Each row has candidate_id, mix, rps,
    elapsed_s, and summary (native bench.metrics summary or its overall object).
    Summary request counts must agree across candidates for each play. The runner
    must also verify those counts against the frozen manifest. This function has
    no access to held-out measurements and rejects rows marked as held-out.
    """
    grid = [dict(c) for c in expected_grid]
    if not grid or len({c["candidate_id"] for c in grid}) != len(grid):
        raise ValueError("empty or duplicate candidate grid")
    candidates = {c["candidate_id"]: c for c in grid}
    knobs = set()
    for c in grid:
        knob = (_positive_int(c["max_num_batched_tokens"], "batch tokens"),
                _positive_int(c["max_num_seqs"], "sequence cap"))
        if knob in knobs:
            raise ValueError("duplicate candidate knob pair")
        knobs.add(knob)
    plays = [(str(mix), _rate(rps)) for mix, rps in expected_play_keys]
    if not plays or len(set(plays)) != len(plays):
        raise ValueError("empty or duplicate expected play keys")
    expected = {(cid, mix, rate) for cid in candidates for mix, rate in plays}
    seen, by_candidate, denominators = set(), {cid: [] for cid in candidates}, {}
    for row in rows:
        if row.get("phase", "calibration") != "calibration":
            raise ValueError("selection accepts calibration rows only")
        key = (row["candidate_id"], str(row["mix"]), _rate(row["rps"]))
        if key not in expected or key in seen:
            raise ValueError("unexpected or duplicate calibration row")
        seen.add(key)
        summary = row["summary"].get("overall", row["summary"])
        _finite_tree(summary)
        elapsed = row["elapsed_s"]
        if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)) or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("elapsed_s must be finite and positive")
        n = _positive_int(summary["requests"], "summary requests")
        for field in ("succeeded", "failures", "fulfilled"):
            if type(summary[field]) is not int or not 0 <= summary[field] <= n:
                raise ValueError(f"invalid {field} count")
        if summary["succeeded"] + summary["failures"] != n or summary["fulfilled"] > summary["succeeded"]:
            raise ValueError("invalid failure/fulfillment denominator")
        if "fulfilled_fraction" in summary and not math.isclose(summary["fulfilled_fraction"], summary["fulfilled"] / n, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("fulfilled fraction disagrees with counts")
        if "elapsed_s" in summary and not math.isclose(summary["elapsed_s"], elapsed, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("summary elapsed_s mismatch")
        ttft = summary["p95_ttft_ms"]
        if summary["succeeded"] == 0:
            if ttft is not None:
                raise ValueError("all-error play must have null p95 TTFT")
        elif isinstance(ttft, bool) or not isinstance(ttft, (int, float)) or not math.isfinite(ttft) or ttft < 0:
            raise ValueError("successful play requires finite nonnegative p95 TTFT")
        play = key[1:]
        if play in denominators and denominators[play] != n:
            raise ValueError("unmatched request denominators across candidates")
        denominators[play] = n
        by_candidate[key[0]].append((summary, elapsed))
    if seen != expected:
        raise ValueError("incomplete calibration matrix")
    scores = []
    for cid, measurements in by_candidate.items():
        fulfilled = sum(s["fulfilled"] for s, _ in measurements)
        elapsed = sum(e for _, e in measurements)
        ttfts = [s["p95_ttft_ms"] for s, _ in measurements if s["p95_ttft_ms"] is not None]
        failures = sum(s["failures"] for s, _ in measurements)
        scores.append({**candidates[cid], "fulfilled": fulfilled, "elapsed_s": elapsed,
                       "requests": sum(s["requests"] for s, _ in measurements),
                       "failures": failures, "has_errors": failures > 0,
                       "goodput_requests_per_s": fulfilled / elapsed,
                       "mean_p95_ttft_ms": sum(ttfts) / len(ttfts) if ttfts else None,
                       "p95_ttft_play_observations": len(ttfts)})
    _finite_tree(scores)
    scores.sort(key=lambda s: (-s["goodput_requests_per_s"],
                               s["mean_p95_ttft_ms"] if s["mean_p95_ttft_ms"] is not None else math.inf,
                               s["max_num_batched_tokens"], s["max_num_seqs"], s["candidate_id"]))
    if scores[0]["fulfilled"] == 0:
        raise ValueError("all candidates have zero calibration goodput; no selection")
    return {"selected": dict(candidates[scores[0]["candidate_id"]]), "scores": scores,
            "criterion": "max sum fulfilled / sum elapsed_s; ties lower mean observed p95 TTFT, then smaller batch/sequence caps",
            "calibration_rows": len(seen), "plays_per_candidate": len(plays),
            "has_errors": any(s["has_errors"] for s in scores)}
