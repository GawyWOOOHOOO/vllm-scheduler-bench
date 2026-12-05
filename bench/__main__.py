import argparse
import asyncio
import json
from pathlib import Path

from .metrics import summarize
from .workload import azure, save, synthetic, validate


def main():
    parser = argparse.ArgumentParser(description="Deterministic vLLM scheduler experiment harness")
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("--scenario", choices=["steady", "bursty", "long-prefill"], required=True)
    generate.add_argument("--split", choices=["train", "test"], required=True)
    generate.add_argument("--count", type=int, default=48)
    generate.add_argument("--seed", type=int, default=17)
    generate.add_argument("--interval", type=float, default=0.03)
    generate.add_argument("--output-tokens", type=int, default=64)
    generate.add_argument("--output", required=True)
    trace = sub.add_parser("azure")
    trace.add_argument("--csv", required=True)
    trace.add_argument("--split", choices=["train", "test"], required=True)
    trace.add_argument("--start-row", type=int, required=True)
    trace.add_argument("--count", type=int, required=True)
    trace.add_argument("--seed", type=int, default=17)
    trace.add_argument("--max-input", type=int, default=1536)
    trace.add_argument("--max-output", type=int, default=128)
    trace.add_argument("--time-scale", type=float, default=1.0)
    trace.add_argument("--output", required=True)
    replay = sub.add_parser("replay")
    replay.add_argument("--manifest", required=True)
    replay.add_argument("--upstream", required=True)
    replay.add_argument("--url", required=True)
    replay.add_argument("--model", default="Qwen/Qwen3-0.6B")
    replay.add_argument("--timeout", type=float, default=180)
    replay.add_argument("--output", required=True)
    summary = sub.add_parser("summarize")
    summary.add_argument("--input", required=True)
    summary.add_argument("--output")
    args = parser.parse_args()
    if args.command == "generate":
        value = synthetic(args.scenario, args.split, args.count, args.seed, args.interval, args.output_tokens)
        validate(value)
    elif args.command == "azure":
        value = azure(args.csv, args.split, args.start_row, args.count, args.seed,
                      args.max_input, args.max_output, args.time_scale)
        validate(value)
    elif args.command == "replay":
        from .replay import replay
        manifest = json.loads(Path(args.manifest).read_text())
        value = asyncio.run(replay(manifest, args.upstream, args.url, args.model, args.timeout))
    else:
        value = summarize(json.loads(Path(args.input).read_text()))
    if args.output:
        save(args.output, value)
    if args.command in {"summarize", "replay"}:
        print(json.dumps(value.get("summary", value), indent=2))


if __name__ == "__main__":
    main()
