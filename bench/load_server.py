"""Isolated loopback vLLM server lifecycle for the frozen load sweep.

The project lock coordinates only this repository's runners. It does not reserve
a lab GPU: callers must already have permission to use the selected device.
Runtime exports deliberately omit commands, host paths, PIDs, and GPU UUIDs.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request


_RUNTIME_PROBE = r'''
import hashlib, importlib.metadata, importlib.util, json, pathlib, sys
import torch
spec = importlib.util.find_spec("vllm")
if spec is None or spec.origin is None:
    raise RuntimeError("vllm package is unavailable")
root = pathlib.Path(spec.origin).parent
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
packages = {}
for package in ("vllm", "torch", "transformers", "xformers", "numpy", "triton", "tokenizers"):
    try:
        packages[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        packages[package] = None
print(json.dumps(dict(python=sys.version.split()[0], packages=packages,
    vllm=packages["vllm"], torch=torch.__version__, torch_cuda=torch.version.cuda,
    scheduler_sha256=sha(root / "core/scheduler.py"),
    policy_sha256=sha(root / "core/prefill_policy.py"),
    policy_module_present=(root / "core/prefill_policy.py").exists())))
'''


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Server:
    """Start one owned process session, verify its model, and clean up its group."""

    STARTUP_TIMEOUT = 240.0
    GPU_SETTLE_SECONDS = 10.0
    STOP_GRACE_SECONDS = 5.0
    POLL_SECONDS = 0.25

    def __init__(self, engine_python: Path, root: Path, model_path: Path,
                 protocol: dict, candidate: dict, family: str, gpu: int,
                 log_path: Path, chunked: bool = True):
        if family not in {"stock", "patch", "newer"}:
            raise ValueError("family must be stock, patch, or newer")
        if type(gpu) is not int or gpu < 0:
            raise ValueError("gpu must be a nonnegative physical device index")
        if type(chunked) is not bool:
            raise ValueError("chunked must be a boolean")
        # A venv interpreter is commonly a symlink to the system executable.
        # Preserve that lexical path so Python discovers the venv's pyvenv.cfg.
        self.engine_python = Path(engine_python).absolute()
        self.root = Path(root).resolve()
        self.model_path = Path(model_path).resolve()
        self.protocol = dict(protocol)
        self.candidate = dict(candidate)
        self.family, self.gpu, self.chunked = family, gpu, chunked
        self.log_path = Path(log_path)
        self.port = _positive_int(protocol.get("port", 18093), "port")
        if self.port > 65535:
            raise ValueError("port exceeds 65535")
        self.batch = _positive_int(candidate.get("max_num_batched_tokens", candidate.get("batch")), "batch")
        self.maxseq = _positive_int(candidate.get("max_num_seqs", candidate.get("maxseq")), "maxseq")
        self.context = _positive_int(protocol.get("max_model_len", 2048), "max_model_len")
        self.seed = protocol.get("seed", 0)
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.dtype = protocol.get("dtype", "half")
        if self.dtype != "half":
            raise ValueError("load sweep requires half precision")
        self.memory_fraction = protocol.get("gpu_memory_utilization", 0.65)
        if (isinstance(self.memory_fraction, bool) or
                not isinstance(self.memory_fraction, (int, float)) or
                not math.isfinite(self.memory_fraction) or not 0 < self.memory_fraction < 1):
            raise ValueError("gpu_memory_utilization must be finite and in (0, 1)")
        self.served_model_name = protocol.get("served_model_name", "load-sweep-qwen3")
        if not isinstance(self.served_model_name, str) or not self.served_model_name:
            raise ValueError("served_model_name must be a nonempty string")
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._http = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        self.runtime = {}
        self._proc = None
        self._pgid = None
        self._lock = None
        self._log = None
        self._started = False

    def command(self):
        command = [str(self.engine_python), "-m", "vllm.entrypoints.openai.api_server",
                   "--model", str(self.model_path), "--served-model-name", self.served_model_name,
                   "--dtype", self.dtype, "--max-model-len", str(self.context),
                   "--max-num-batched-tokens", str(self.batch), "--max-num-seqs", str(self.maxseq),
                   "--gpu-memory-utilization", str(self.memory_fraction), "--host", "127.0.0.1",
                   "--port", str(self.port), "--seed", str(self.seed), "--enforce-eager",
                   "--disable-log-requests"]
        # Prefix caching is false by default for these V0 versions. Do not pass
        # a modern negated flag that older versions do not understand.
        if self.chunked:
            command.append("--enable-chunked-prefill")
        return command

    def environment(self):
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("VLLM_NEW_PREFILL_")}
        # V0 initializes a fresh metrics directory for its own process family.
        # Reusing an inherited directory can aggregate stale, unrelated counters.
        env.pop("PROMETHEUS_MULTIPROC_DIR", None)
        cache = self.root / "cache" / self.family
        headers = self.root / "runtime-headers/usr/include"
        env.update(CUDA_VISIBLE_DEVICES=str(self.gpu), VLLM_USE_V1="0",
                   VLLM_ATTENTION_BACKEND="XFORMERS", TOKENIZERS_PARALLELISM="false",
                   OMP_NUM_THREADS="1", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1",
                   HF_HUB_DISABLE_TELEMETRY="1", HF_HOME=str(cache / "huggingface"),
                   VLLM_CACHE_ROOT=str(cache / "vllm"), TRITON_CACHE_DIR=str(cache / "triton"),
                   TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"),
                   CPATH=f"{headers / 'python3.10'}:{headers}" +
                   (":" + env["CPATH"] if env.get("CPATH") else ""))
        if self.family == "patch":
            tokens = _positive_int(self.protocol.get("static_tokens", 512), "static_tokens")
            env.update(VLLM_NEW_PREFILL_MODE="static", VLLM_NEW_PREFILL_STATIC_TOKENS=str(tokens))
        return env

    def _probe_runtime(self):
        result = subprocess.run([str(self.engine_python), "-c", _RUNTIME_PROBE],
                                cwd=self.root, env=self.environment(), capture_output=True,
                                text=True, timeout=60)
        if result.returncode:
            raise RuntimeError("engine runtime probe failed; verify the isolated environment")
        try:
            runtime = json.loads(result.stdout.strip())
        except (ValueError, TypeError) as error:
            raise RuntimeError("engine runtime probe did not return JSON") from error
        required = {"python", "packages", "vllm", "torch", "torch_cuda", "scheduler_sha256",
                    "policy_sha256", "policy_module_present"}
        if not isinstance(runtime, dict) or set(runtime) != required:
            raise RuntimeError("engine runtime probe returned an unexpected schema")
        version = runtime["vllm"]
        if not isinstance(version, str):
            raise RuntimeError("vllm version is unavailable")
        if self.family == "newer":
            if not re.fullmatch(r"0\.9\.2(?:\+[^\s]+)?", version):
                raise RuntimeError("newer family requires vllm 0.9.2")
        else:
            if not re.fullmatch(r"0\.8\.5\.post1(?:\+cu121)?", version):
                raise RuntimeError("stock and patch require pinned vllm 0.8.5.post1 or 0.8.5.post1+cu121")
            pristine = self.protocol.get("upstream_pristine_scheduler_sha256")
            if not isinstance(pristine, str) or not re.fullmatch(r"[0-9a-f]{64}", pristine):
                raise ValueError("protocol must pin upstream_pristine_scheduler_sha256")
            if self.family == "stock":
                if (runtime["scheduler_sha256"] != pristine or runtime["policy_module_present"] or
                        runtime["policy_sha256"] is not None):
                    raise RuntimeError("stock scheduler is modified or a policy module is installed")
            elif (not isinstance(runtime["scheduler_sha256"], str) or
                  not re.fullmatch(r"[0-9a-f]{64}", runtime["scheduler_sha256"]) or
                  runtime["scheduler_sha256"] == pristine or not runtime["policy_module_present"] or
                  not isinstance(runtime["policy_sha256"], str) or
                  not re.fullmatch(r"[0-9a-f]{64}", runtime["policy_sha256"])):
                raise RuntimeError("patch family requires a modified scheduler and policy module")
        return runtime

    def _gpu_snapshot(self):
        result = subprocess.run(
            ["nvidia-smi", "-i", str(self.gpu),
             "--query-gpu=memory.used,utilization.gpu,name,memory.total,driver_version",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        if result.returncode:
            raise RuntimeError("cannot inspect the selected GPU")
        rows = result.stdout.strip().splitlines()
        if len(rows) != 1:
            raise RuntimeError("selected GPU inspection must return exactly one device")
        fields = [value.strip() for value in rows[0].split(",")]
        try:
            if len(fields) != 5:
                raise ValueError("wrong field count")
            memory, utilization, total = int(fields[0]), int(fields[1]), int(fields[3])
            if memory < 0 or not 0 <= utilization <= 100 or total <= 0:
                raise ValueError("invalid GPU values")
        except ValueError as error:
            raise RuntimeError("selected GPU returned invalid resource values") from error
        processes = subprocess.run(
            ["nvidia-smi", "-i", str(self.gpu), "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5)
        if processes.returncode:
            raise RuntimeError("cannot inspect selected GPU compute processes")
        lines = [line.strip() for line in processes.stdout.splitlines() if line.strip()]
        if lines == ["No running processes found"]:
            lines = []
        if any(not line.isdigit() for line in lines):
            raise RuntimeError("selected GPU process inspection returned an unknown value")
        return {"memory_used_mib": memory, "utilization_percent": utilization,
                "compute_process_count": len(lines),
                "hardware": {"name": fields[2], "memory_total_mib": total, "driver_version": fields[4]}}

    def _wait_gpu_idle(self):
        deadline = time.monotonic() + self.GPU_SETTLE_SECONDS
        while True:
            snapshot = self._gpu_snapshot()
            if (snapshot["compute_process_count"] == 0 and snapshot["memory_used_mib"] <= 128 and
                    snapshot["utilization_percent"] == 0):
                return snapshot
            if time.monotonic() >= deadline:
                raise RuntimeError("selected GPU did not become idle within the bounded settle interval")
            time.sleep(min(self.POLL_SECONDS, max(0, deadline - time.monotonic())))

    def _check_port(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reservation:
            reservation.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                reservation.bind(("127.0.0.1", self.port))
            except OSError as error:
                raise RuntimeError("loopback server port is already occupied") from error

    def _get_json(self, path):
        with self._http.open(self.base_url + path, timeout=2) as response:
            if response.status != 200:
                raise RuntimeError("server returned a non-success status")
            return json.load(response)

    def _wait_ready(self):
        deadline = time.monotonic() + self.STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError("owned vllm server exited before readiness; inspect its private log")
            try:
                with self._http.open(self.base_url + "/health", timeout=2) as response:
                    healthy = response.status == 200
                if healthy:
                    models = self._get_json("/v1/models")
                    entries = models.get("data", []) if isinstance(models, dict) else []
                    ids = [entry.get("id") for entry in entries if isinstance(entry, dict)]
                    if ids != [self.served_model_name]:
                        raise RuntimeError("served model alias differs from the frozen protocol")
                    if self._proc.poll() is not None:
                        raise RuntimeError("owned vllm server exited during readiness")
                    return
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                pass
            time.sleep(self.POLL_SECONDS)
        raise TimeoutError("owned vllm server startup timed out")

    def start(self):
        if self._started or self._proc is not None or self._lock is not None:
            raise RuntimeError("Server is already started")
        if not self.root.is_dir() or not self.model_path.is_dir() or not self.engine_python.is_file():
            raise ValueError("engine executable, project directory, and model directory must exist")
        try:
            self._lock = (self.root / f"gpu-{self.gpu}.lock").open("a+")
            try:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("selected GPU is locked by another project runner") from error
            self._check_port()
            runtime = self._probe_runtime()
            idle = self._wait_gpu_idle()
            self.runtime = dict(runtime, family=self.family, hardware=idle["hardware"],
                                initial_resources={key: value for key, value in idle.items() if key != "hardware"},
                                config={"model": self.protocol.get("model"),
                                        "model_revision": self.protocol.get("model_revision"),
                                        "served_model_name": self.served_model_name, "dtype": self.dtype,
                                        "max_model_len": self.context, "max_num_batched_tokens": self.batch,
                                        "max_num_seqs": self.maxseq, "gpu_memory_utilization": self.memory_fraction,
                                        "seed": self.seed, "chunked_prefill": self.chunked,
                                        "prefix_caching": False, "enforce_eager": True,
                                        "attention_backend": "XFORMERS"})
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = self.log_path.open("w")
            self._proc = subprocess.Popen(self.command(), env=self.environment(), cwd=self.root,
                                          stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)
            self._pgid = self._proc.pid
            self._wait_ready()
            self._started = True
            return self
        except BaseException:
            self.stop()
            raise

    @staticmethod
    def _group_exists(pgid):
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            # Darwin can return EPERM for a just-terminated, unreaped group
            # leader. Treat it as present so stop() polls/reaps and continues.
            return True

    def stop(self):
        """Terminate the entire owned group, even when its leader has exited."""
        try:
            if self._pgid is not None:
                try:
                    os.killpg(self._pgid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                deadline = time.monotonic() + self.STOP_GRACE_SECONDS
                while self._group_exists(self._pgid) and time.monotonic() < deadline:
                    if self._proc is not None:
                        self._proc.poll()  # reap the group leader when possible
                    time.sleep(min(self.POLL_SECONDS, max(0, deadline - time.monotonic())))
                if self._group_exists(self._pgid):
                    try:
                        os.killpg(self._pgid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            if self._proc is not None:
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5)
        finally:
            self._started = False
            self._pgid = None
            self._proc = None
            if self._log is not None:
                self._log.close()
                self._log = None
            if self._lock is not None:
                self._lock.close()
                self._lock = None

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, traceback):
        self.stop()
        return False
