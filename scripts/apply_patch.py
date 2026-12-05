#!/usr/bin/env python3
"""Apply the reviewed Python-only patch to a pristine pinned source/install."""
import argparse
import hashlib
from pathlib import Path
import subprocess

SCHEDULER_SHA256 = "ad1d442f23103658dfcf0666b6e34ec0f9972185be8012d2f9ac4b73347f5a1c"
ROOT = Path(__file__).resolve().parents[1]


def apply(upstream: Path, check: bool = False) -> None:
    scheduler = upstream / "vllm/core/scheduler.py"
    digest = hashlib.sha256(scheduler.read_bytes()).hexdigest()
    if digest != SCHEDULER_SHA256:
        raise ValueError("scheduler source does not match pristine v0.8.5.post1; "
                         "refusing to patch (already patched or wrong revision)")
    patch = ROOT / "patches/v0.8.5.post1-new-prefill.patch"
    command = ["git", "apply", "--check" if check else "--verbose", str(patch)]
    subprocess.run(command, cwd=upstream.resolve(), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path,
                        help="directory containing vllm/core/scheduler.py")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    apply(args.upstream, args.check)
