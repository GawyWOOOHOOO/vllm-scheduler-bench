import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from bench.load_server import Server


PRISTINE = "a" * 64


def runtime(family="stock"):
    return {"python": "3.10.12", "packages": {"vllm": "0.8.5.post1"},
            "vllm": "0.8.5.post1" if family != "newer" else "0.9.2+cu118",
            "torch": "2.6.0+cu124", "torch_cuda": "12.4",
            "scheduler_sha256": PRISTINE if family == "stock" else "b" * 64,
            "policy_sha256": "c" * 64 if family == "patch" else None,
            "policy_module_present": family == "patch"}


IDLE = {"memory_used_mib": 2, "utilization_percent": 0, "compute_process_count": 0,
        "hardware": {"name": "RTX 2080 Ti", "memory_total_mib": 11264, "driver_version": "545.23.08"}}


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.protocol = {"port": self.port, "model": "public/model", "model_revision": "d" * 40,
                         "upstream_pristine_scheduler_sha256": PRISTINE}

    def tearDown(self):
        self.temp.cleanup()

    def server(self, family="stock", **kwargs):
        return Server(Path(sys.executable), self.root, self.model, self.protocol,
                      {"max_num_batched_tokens": 2048, "max_num_seqs": 64}, family, 2,
                      self.root / "private-server.log", **kwargs)

    def test_command_and_family_environment_isolation(self):
        inherited = {"VLLM_NEW_PREFILL_MODE": "adaptive", "VLLM_NEW_PREFILL_OTHER": "leak",
                     "CPATH": "/existing/includes", "CUDA_VISIBLE_DEVICES": "0,1",
                     "PROMETHEUS_MULTIPROC_DIR": "/inherited/shared-metrics"}
        with patch.dict(os.environ, inherited):
            for family in ("stock", "patch", "newer"):
                server = self.server(family)
                command, env = server.command(), server.environment()
                self.assertEqual(command[0], str(Path(sys.executable).absolute()))
                self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
                self.assertEqual(command[command.index("--served-model-name") + 1], "load-sweep-qwen3")
                self.assertIn("--enforce-eager", command)
                self.assertIn("--enable-chunked-prefill", command)
                self.assertNotIn("--enable-prefix-caching", command)
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2")
                self.assertEqual(env["VLLM_USE_V1"], "0")
                self.assertEqual(env["VLLM_ATTENTION_BACKEND"], "XFORMERS")
                self.assertEqual(env["OMP_NUM_THREADS"], "1")
                self.assertEqual(env["TOKENIZERS_PARALLELISM"], "false")
                self.assertNotIn("PROMETHEUS_MULTIPROC_DIR", env)
                self.assertIn(f"cache/{family}/", env["HF_HOME"])
                self.assertIn("runtime-headers/usr/include/python3.10", env["CPATH"])
                self.assertTrue(env["CPATH"].endswith(":/existing/includes"))
                policy = {key: value for key, value in env.items() if key.startswith("VLLM_NEW_PREFILL_")}
                self.assertEqual(policy, {"VLLM_NEW_PREFILL_MODE": "static", "VLLM_NEW_PREFILL_STATIC_TOKENS": "512"}
                                 if family == "patch" else {})
        self.assertNotIn("--enable-chunked-prefill", self.server(chunked=False).command())

    def test_real_venv_interpreter_keeps_its_own_prefix(self):
        import venv
        environment = self.root / "isolated-venv"
        venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
        executable = environment / "bin/python"
        server = Server(executable, self.root, self.model, self.protocol,
                        {"max_num_batched_tokens": 2048, "max_num_seqs": 64},
                        "stock", 2, self.root / "private-server.log")
        self.assertEqual(server.engine_python, executable.absolute())
        actual = subprocess.check_output(
            [str(server.engine_python), "-c", "import sys; print(sys.prefix)"], text=True
        ).strip()
        self.assertEqual(Path(actual).resolve(), environment.resolve())

    def probe(self, server, data):
        result = subprocess.CompletedProcess([], 0, json.dumps(data), "")
        with patch("bench.load_server.subprocess.run", return_value=result) as run:
            output = server._probe_runtime()
        command = run.call_args.args[0]
        self.assertEqual(command[:2], [str(server.engine_python), "-c"])
        self.assertNotIn("torch.cuda.", command[2])
        return output

    def test_runtime_accepts_distinct_sources_and_newer_version(self):
        for family in ("stock", "patch", "newer"):
            self.assertEqual(self.probe(self.server(family), runtime(family)), runtime(family))
        # The newer compatibility arm intentionally does not require old source.
        newer = runtime("newer")
        newer["scheduler_sha256"] = None
        self.assertEqual(self.probe(self.server("newer"), newer), newer)

    def test_old_runtime_accepts_only_pinned_version_variants(self):
        for family in ("stock", "patch"):
            for version in ("0.8.5.post1", "0.8.5.post1+cu121"):
                with self.subTest(family=family, version=version):
                    data = runtime(family)
                    data["vllm"] = version
                    data["packages"]["vllm"] = version
                    actual = self.probe(self.server(family), data)
                    self.assertEqual(actual["vllm"], version)
                    self.assertEqual(actual["packages"]["vllm"], version)
            for version in ("0.8.5.post1+cu124", "0.8.5.post1+custom", "0.8.5.post1+cu121.extra",
                            "0.8.5.post1+cu121\n", "0.8.5.post10", "0.8.5"):
                with self.subTest(family=family, version=version):
                    data = runtime(family)
                    data["vllm"] = version
                    with self.assertRaises(RuntimeError):
                        self.probe(self.server(family), data)

    def test_runtime_rejects_modified_stock_missing_patch_and_wrong_versions(self):
        cases = []
        modified_stock = runtime()
        modified_stock["scheduler_sha256"] = "b" * 64
        cases.append(("stock", modified_stock))
        contaminated_stock = runtime()
        contaminated_stock["policy_module_present"] = True
        cases.append(("stock", contaminated_stock))
        missing_patch = runtime("patch")
        missing_patch["policy_sha256"] = None
        cases.append(("patch", missing_patch))
        pristine_patch = runtime("patch")
        pristine_patch["scheduler_sha256"] = PRISTINE
        cases.append(("patch", pristine_patch))
        wrong_version = runtime("newer")
        wrong_version["vllm"] = "0.9.20"
        cases.append(("newer", wrong_version))
        for family, data in cases:
            with self.subTest(family=family, data=data):
                with self.assertRaises(RuntimeError):
                    self.probe(self.server(family), data)

    def test_runtime_rejects_unpinned_pristine_source(self):
        self.protocol.pop("upstream_pristine_scheduler_sha256")
        with self.assertRaises(ValueError):
            self.probe(self.server(), runtime())

    def test_gpu_queries_selected_device_and_rejects_unknown_resources(self):
        replies = [subprocess.CompletedProcess([], 0, "2, 0, RTX 2080 Ti, 11264, 545.23.08\n", ""),
                   subprocess.CompletedProcess([], 0, "\n", "")]
        with patch("bench.load_server.subprocess.run", side_effect=replies) as run:
            self.assertEqual(self.server()._gpu_snapshot(), IDLE)
        for call in run.call_args_list:
            self.assertEqual(call.args[0][1:3], ["-i", "2"])
        for output in ("[N/A], 0, device, 11264, driver", "2, 0, device, 11264, driver\n3, 0, other, 11264, driver"):
            with patch("bench.load_server.subprocess.run", return_value=subprocess.CompletedProcess([], 0, output, "")):
                with self.assertRaises(RuntimeError):
                    self.server()._gpu_snapshot()

    def test_gpu_busy_rejects_process_memory_and_utilization(self):
        for key, value in (("compute_process_count", 1), ("memory_used_mib", 129), ("utilization_percent", 1)):
            server = self.server()
            server.GPU_SETTLE_SECONDS = 0
            with patch.object(server, "_gpu_snapshot", return_value=dict(IDLE, **{key: value})):
                with self.assertRaises(RuntimeError):
                    server._wait_gpu_idle()

    def test_occupied_loopback_port_is_rejected(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", self.port))
            occupied.listen()
            with self.assertRaises(RuntimeError):
                self.server()._check_port()

    def test_model_alias_verification_and_owned_server_exit(self):
        server = self.server()
        server._proc = Mock()
        server._proc.poll.return_value = None
        healthy = Mock()
        healthy.__enter__ = Mock(return_value=Mock(status=200))
        healthy.__exit__ = Mock(return_value=False)
        with patch.object(server._http, "open", return_value=healthy):
            with patch.object(server, "_get_json", return_value={"data": [{"id": "wrong"}]}):
                with self.assertRaisesRegex(RuntimeError, "alias"):
                    server._wait_ready()
            with patch.object(server, "_get_json", return_value={"data": [{"id": "load-sweep-qwen3"}]}):
                server._wait_ready()
        server._proc.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "exited"):
            server._wait_ready()

    def test_start_failure_releases_lock_without_spawning(self):
        server = self.server()
        with patch.object(server, "_wait_gpu_idle", return_value=IDLE):
            with patch.object(server, "_probe_runtime", side_effect=RuntimeError("bad source")):
                with patch("bench.load_server.subprocess.Popen") as popen:
                    with self.assertRaisesRegex(RuntimeError, "bad source"):
                        server.start()
                    popen.assert_not_called()
        self.assertIsNone(server._lock)
        # A second independent open can acquire the same project lock.
        import fcntl
        with (self.root / "gpu-2.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_real_owned_process_is_cleaned_up_on_context_exception(self):
        server = self.server()
        server.STOP_GRACE_SECONDS = 0.2
        server.POLL_SECONDS = 0.01
        with patch.object(server, "_wait_gpu_idle", return_value=IDLE), \
                patch.object(server, "_probe_runtime", return_value=runtime()), \
                patch.object(server, "command", return_value=[sys.executable, "-c", "import time; time.sleep(60)"]), \
                patch.object(server, "_wait_ready"):
            with self.assertRaisesRegex(ValueError, "caller failure"):
                with server:
                    proc = server._proc
                    pgid = server._pgid
                    self.assertEqual(os.getpgid(proc.pid), proc.pid)
                    self.assertEqual(server.runtime["initial_resources"]["compute_process_count"], 0)
                    exported = json.dumps(server.runtime)
                    self.assertNotIn(str(self.root), exported)
                    self.assertNotIn("pid", exported.lower())
                    self.assertNotIn("uuid", exported.lower())
                    self.assertNotIn("command", exported)
                    raise ValueError("caller failure")
        self.assertIsNotNone(proc.returncode)
        self.assertFalse(server._group_exists(pgid))
        self.assertIsNone(server._lock)
        server.stop()  # idempotent cleanup

    @unittest.skipUnless(os.name == "posix", "process groups require POSIX")
    def test_real_descendant_is_killed_after_group_leader_exits(self):
        server = self.server()
        server.STOP_GRACE_SECONDS = 0.1
        server.POLL_SECONDS = 0.01
        marker = self.root / "child-ready"
        child_script = (
            "import signal,time,pathlib; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
            f"pathlib.Path({str(marker)!r}).write_text('ready'); time.sleep(60)"
        )
        parent_script = (
            "import subprocess,sys,time,pathlib; "
            f"child=subprocess.Popen([sys.executable,'-c',{child_script!r}]); "
            f"marker=pathlib.Path({str(marker)!r}); "
            "deadline=time.monotonic()+3\n"
            "while not marker.exists() and time.monotonic()<deadline: time.sleep(.01)\n"
            "sys.exit(0 if marker.exists() else 1)"
        )
        proc = subprocess.Popen([sys.executable, "-c", parent_script], start_new_session=True)
        server._proc, server._pgid = proc, proc.pid
        try:
            self.assertEqual(proc.wait(timeout=5), 0)
            self.assertTrue(server._group_exists(proc.pid))
            with patch("bench.load_server.os.killpg", wraps=os.killpg) as killpg:
                server.stop()
                killpg.assert_any_call(proc.pid, signal.SIGTERM)
                killpg.assert_any_call(proc.pid, signal.SIGKILL)
            # Linux can briefly retain the killed orphan as a zombie; it is no
            # longer running. Inspect only the owned process group's state.
            states = subprocess.check_output(["ps", "-axo", "pgid=,stat="], text=True)
            owned = [row.split()[1] for row in states.splitlines()
                     if len(row.split()) == 2 and row.split()[0] == str(proc.pid)]
            deadline = time.monotonic() + 2
            while any(not state.startswith("Z") for state in owned) and time.monotonic() < deadline:
                time.sleep(.01)
                states = subprocess.check_output(["ps", "-axo", "pgid=,stat="], text=True)
                owned = [row.split()[1] for row in states.splitlines()
                         if len(row.split()) == 2 and row.split()[0] == str(proc.pid)]
            self.assertTrue(all(state.startswith("Z") for state in owned), owned)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
