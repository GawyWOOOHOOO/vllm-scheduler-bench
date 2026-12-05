"""Small reproducible manifests. Synthetic token IDs are never real Azure prompts."""
import csv
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def token_ids(request):
    rng = random.Random(request["prompt_seed"])
    # Public Qwen3 vocabulary IDs; avoid control and special tokens.
    return [rng.randrange(1000, 10000) for _ in range(request["input_tokens"])]


def synthetic(scenario, split, count=48, seed=17, interval=0.03, output_tokens=64):
    if scenario not in {"steady", "bursty", "long-prefill"} or split not in {"train", "test"}:
        raise ValueError("unknown scenario or split")
    if count < 1 or interval <= 0 or output_tokens < 2:
        raise ValueError("count/interval must be positive, output_tokens >= 2")
    rng = random.Random(seed + (0 if split == "train" else 1000003))
    requests = []
    for i in range(count):
        long = rng.random() < (0.5 if scenario == "long-prefill" else 0.25)
        length = rng.choice([1024, 1536]) if long else rng.choice([64, 128, 192])
        arrival = (i // 12) * interval * 12 + (i % 12) * interval * 0.08 if scenario == "bursty" else i * interval
        requests.append(dict(id=f"{split}-{i}", arrival_s=arrival, input_tokens=length,
                             output_tokens=output_tokens, cohort="long" if long else "short",
                             prompt_seed=rng.randrange(2**32), source_row=None))
    return dict(schema=1, source="synthetic", scenario=scenario, split=split, seed=seed,
                interval_s=interval, objectives={"ttft_ms": 1000.0, "max_itl_ms": 100.0},
                prompt_method="deterministic synthetic token IDs in [1000,10000)", requests=requests)


def timestamp(value):
    try:
        return float(value)
    except ValueError:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()


def azure(path, split, start_row, count, seed=17, max_input=1536, max_output=128, time_scale=1.0):
    if start_row < 0 or count < 1 or max_input < 1 or max_output < 2 or time_scale <= 0:
        raise ValueError("invalid window, token caps, or time scale")
    selected = []
    with open(path, newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if i < start_row:
                continue
            if len(selected) >= count:
                break
            selected.append((i, row))
    if len(selected) != count:
        raise ValueError("trace does not contain requested complete window")
    origin = timestamp(selected[0][1]["TIMESTAMP"])
    requests = []
    rng = random.Random(seed)
    previous = -1.0
    for i, row in selected:
        arrival = (timestamp(row["TIMESTAMP"]) - origin) * time_scale
        if arrival < previous:
            raise ValueError("trace window must be ordered by timestamp")
        previous = arrival
        original_input, original_output = int(row["ContextTokens"]), int(row["GeneratedTokens"])
        if original_input < 1 or original_output < 1:
            raise ValueError("trace lengths must be positive")
        inp, out = min(original_input, max_input), min(original_output, max_output)
        requests.append(dict(id=f"azure-{i}", arrival_s=arrival, input_tokens=inp, output_tokens=out,
                             cohort="long" if inp >= 512 else "short", prompt_seed=rng.randrange(2**32),
                             source_row=i, original_input_tokens=original_input,
                             original_output_tokens=original_output, input_clipped=inp != original_input,
                             output_clipped=out != original_output))
    with open(path, "rb") as stream:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
        source_hash = hasher.hexdigest()
    return dict(schema=1, source="Azure LLM inference trace 2024", source_sha256=source_hash,
                split=split, source_window={"start_row": start_row, "stop_row_exclusive": start_row + count},
                time_scale=time_scale, max_input=max_input, max_output=max_output,
                objectives={"ttft_ms": 1000.0, "max_itl_ms": 100.0},
                prompt_method="deterministic synthetic token IDs; source has no prompt text", requests=requests)


def validate(manifest):
    if manifest["schema"] != 1 or not manifest["requests"]:
        raise ValueError("unsupported or empty manifest")
    ids = set()
    previous = -1.0
    for row in manifest["requests"]:
        if row["id"] in ids or row["arrival_s"] < previous or row["arrival_s"] < 0:
            raise ValueError("duplicate ID or nonmonotonic arrival")
        if row["input_tokens"] < 1 or row["output_tokens"] < 1 or row["cohort"] not in {"short", "long"}:
            raise ValueError("invalid request budget/cohort")
        previous = row["arrival_s"]
        ids.add(row["id"])
    if manifest["objectives"]["ttft_ms"] <= 0 or manifest["objectives"]["max_itl_ms"] <= 0:
        raise ValueError("objectives must be positive")


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
