"""Reuse pinned upstream OpenAI streaming measurements with exact trace arrival offsets."""
import asyncio
import dataclasses
import importlib.util
import platform
import sys
import time
from pathlib import Path

from .metrics import summarize
from .workload import digest, token_ids, validate


def load_backend(upstream):
    path = Path(upstream).resolve() / "benchmarks/backend_request_func.py"
    spec = importlib.util.spec_from_file_location("scheduler_bench_upstream_backend", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, path


async def replay(manifest, upstream, url, model, timeout=180, request_func=None, input_cls=None):
    validate(manifest)
    if not url.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise ValueError("benchmark URL must be loopback-only")
    backend_hash = None
    if request_func is None:
        backend, path = load_backend(upstream)
        request_func, input_cls = backend.async_request_openai_completions, backend.RequestFuncInput
        import hashlib
        backend_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    prepared = [(row, token_ids(row)) for row in manifest["requests"]]
    start = time.perf_counter()
    async def send(row, prompt):
        await asyncio.sleep(max(0, start + row["arrival_s"] - time.perf_counter()))
        dispatched = time.perf_counter()
        lag = max(0, dispatched - start - row["arrival_s"])
        args = input_cls(prompt=prompt, api_url=url, prompt_len=row["input_tokens"],
                         output_len=row["output_tokens"], model=model, ignore_eos=True,
                         extra_body={"seed": 0, "skip_special_tokens": False})
        try:
            output = await asyncio.wait_for(request_func(args), timeout=timeout)
            result = dataclasses.asdict(output)
            success = bool(result["success"] and result["output_tokens"] == row["output_tokens"])
            error = result.get("error", "")
            if result["success"] and not success:
                error = f"output budget mismatch: expected {row['output_tokens']}, got {result['output_tokens']}"
            return dict(id=row["id"], cohort=row["cohort"], arrival_s=row["arrival_s"],
                        dispatch_lag_s=lag, success=success, error=error,
                        ttft_s=result["ttft"] + lag, itl_s=result["itl"],
                        latency_s=result["latency"], output_tokens=result["output_tokens"],
                        input_tokens=row["input_tokens"])
        except Exception as exc:
            return dict(id=row["id"], cohort=row["cohort"], arrival_s=row["arrival_s"],
                        dispatch_lag_s=lag, success=False, error=f"{type(exc).__name__}: {exc}",
                        ttft_s=0, itl_s=[], output_tokens=0, input_tokens=row["input_tokens"])
    rows = await asyncio.gather(*(send(row, prompt) for row, prompt in prepared))
    run = dict(schema=1, manifest=manifest, manifest_sha256=digest(manifest), model=model, url=url,
               upstream_backend_sha256=backend_hash, python=platform.python_version(),
               elapsed_s=time.perf_counter() - start, requests=rows)
    run["summary"] = summarize(run)
    return run
