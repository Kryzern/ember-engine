"""Linux port of the Ember-Glimmer launcher and build scripts. No GPU needed:
python3 -m unittest discover -s tests -p "test_*.py" -v
"""
import base64
import contextlib
import http.client
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import ember_glimmer_serve as serve  # noqa: E402

FAKE_WORKER = Path(__file__).with_name("fake_glimmer_worker.py")
POSIX = os.name == "posix"
SPECIALS = {"<|begin_of_text|>": 200000, "<|end_of_text|>": 200001, "<|start|>": 200005, "<|message|>": 200006,
            "<|eom|>": 200007, "<|eot|>": 200008}


def write_tokenizer(path: Path) -> None:
    """Byte-level vocabulary (one id per byte) plus Glimmer's special tokens."""
    b2u = serve._bytes_to_unicode()
    tj = {"model": {"vocab": {b2u[b]: b for b in range(256)}, "merges": []},
          "added_tokens": [{"id": i, "content": c, "special": True} for c, i in SPECIALS.items()]}
    path.write_text(json.dumps(tj), encoding="utf-8")


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def pid_alive(pid: int) -> bool:
    """False once the process is gone (a zombie already reaped by Popen.wait counts as gone)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


with quiet():
    _tmp_tok = Path(tempfile.mkdtemp()) / "tokenizer.json"
    write_tokenizer(_tmp_tok)
    TOK = serve.GlimmerBpeTokenizer(str(_tmp_tok))


def enc(text: str) -> list[int]:
    return TOK.encode_with_specials(text)


REPLY_OK = enc(" to=self<|message|>The user wants READY.<|eom|><|start|>assistant to=user<|message|>READY")


# --------------------------------------------------------------------------------------------------------------------
class WorkerResolutionTest(unittest.TestCase):
    def test_binary_name_per_platform(self):
        self.assertEqual(serve.worker_binary_name("linux"), "glimmer_worker")
        self.assertEqual(serve.worker_binary_name("darwin"), "glimmer_worker")
        self.assertEqual(serve.worker_binary_name("win32"), "glimmer_worker.exe")

    def test_default_worker_search_order(self):
        with tempfile.TemporaryDirectory() as d:
            for platform, name in (("linux", "glimmer_worker"), ("win32", "glimmer_worker.exe")):
                # nothing built: point at the build output the user is told to create
                self.assertEqual(serve._default_worker(d, platform), os.path.join(d, "build", name))
                os.makedirs(os.path.join(d, "build"), exist_ok=True)
                Path(d, "build", name).write_text("")
                self.assertEqual(serve._default_worker(d, platform), os.path.join(d, "build", name))
                Path(d, name).write_text("")  # release layout wins
                self.assertEqual(serve._default_worker(d, platform), os.path.join(d, name))

    def test_repo_root_falls_back_to_src_glimmer_build(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "src", "glimmer"))
            self.assertEqual(serve._default_worker(d, "linux"),
                             os.path.join(d, "src", "glimmer", "build", "glimmer_worker"))

    def test_windows_ignores_linux_binary_and_vice_versa(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "glimmer_worker").write_text("")
            self.assertNotEqual(serve._default_worker(d, "win32"), os.path.join(d, "glimmer_worker"))
            Path(d, "glimmer_worker.exe").write_text("")
            self.assertEqual(serve._default_worker(d, "linux"), os.path.join(d, "glimmer_worker"))

    def test_check_worker_path(self):
        with tempfile.TemporaryDirectory() as d:
            missing = os.path.join(d, "glimmer_worker")
            self.assertIn("not found", serve.check_worker_path(missing))
            Path(missing).write_text("")
            if POSIX:
                self.assertIn("not executable", serve.check_worker_path(missing))
                os.chmod(missing, 0o755)
            self.assertIsNone(serve.check_worker_path(missing))


# --------------------------------------------------------------------------------------------------------------------
@unittest.skipUnless(POSIX, "fake worker is a POSIX script")
class WorkerTestCase(unittest.TestCase):
    """Runs the real GlimmerWorkerBridge against tests/fake_glimmer_worker.py."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        stderr = mock.patch.object(sys, "stderr", io.StringIO())  # the bridge mirrors the worker's stderr
        stderr.start()
        self.addCleanup(stderr.stop)
        self.worker = self.dir / "glimmer_worker"
        self.worker.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_WORKER}" "$@"\n')
        self.worker.chmod(0o755)
        self.log = self.dir / "cmds.log"

    def bridge(self, mode="ok", replies=None, old_done=False, delay=0.0, max_ctx=4096, **kwargs):
        plan = self.dir / "plan.json"
        plan.write_text(json.dumps({"mode": mode, "replies": replies or [{"ids": [1, 2, 3], "stop": "eos"}],
                                    "old_done": old_done, "delay": delay}))
        env = mock.patch.dict(os.environ, FAKE_WORKER_PLAN=str(plan), FAKE_WORKER_LOG=str(self.log),
                              EMBER_LAZY_LOAD="0")
        env.start()
        self.addCleanup(env.stop)
        with quiet():
            b = serve.GlimmerWorkerBridge(str(self.worker), str(self.dir), max_ctx, **kwargs)
        self.addCleanup(b.close, 0.5)
        return b

    def gen(self, b, ids, n, *samp):
        with quiet():
            return list(b.generate_stream(ids, n, *samp))

    def logged(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []


class BridgeProcessTest(WorkerTestCase):
    def test_generation_and_greedy_command(self):
        b = self.bridge()
        self.assertEqual(self.gen(b, [9, 8], 5, 0.0, 1.0, 1, 1.0, 0.0), [1, 2, 3])
        self.assertEqual(b.last_stop, "eos")
        self.assertEqual(self.logged()[0], "GENX 5 0.0000 1.0000 1 1.0000 0.0000 9 8")
        self.assertTrue(any("Engine READY" in l for l in b.stderr_tail))

    def test_length_stop_is_reported(self):
        b = self.bridge(replies=[{"ids": list(range(10)), "stop": "eos"}])
        self.assertEqual(len(self.gen(b, [1], 4)), 4)
        self.assertEqual(b.last_stop, "length")

    def test_worker_without_stop_field(self):
        b = self.bridge(replies=[{"ids": [4, 5], "stop": "eos"}], old_done=True)
        self.assertEqual(self.gen(b, [1], 10), [4, 5])
        self.assertIsNone(b.last_stop)

    def test_malformed_t_line_raises_valueerror_and_worker_survives(self):
        b = self.bridge(mode="malformed_t")
        pid = b.proc.pid
        with self.assertRaises(ValueError):
            self.gen(b, [1], 10)
        self.assertEqual(b.proc.pid, pid)  # not reaped/killed for a parse error
        self.assertTrue(b.ready)
        self.assertEqual(self.gen(b, [1], 10), [1, 2, 3])

    def test_malformed_done_line_raises_valueerror_and_worker_survives(self):
        b = self.bridge(mode="malformed_done")
        pid = b.proc.pid
        with self.assertRaises(ValueError):
            self.gen(b, [1], 10)
        self.assertEqual(b.proc.pid, pid)
        self.assertTrue(b.ready)
        self.assertEqual(self.gen(b, [1], 10), [1, 2, 3])

    def test_missing_binary(self):
        self.worker.unlink()
        with self.assertRaises(serve.WorkerError) as cm:
            self.bridge()
        self.assertIn("cannot start worker", str(cm.exception))

    def test_error_before_ready_carries_rc_and_stderr(self):
        with self.assertRaises(serve.WorkerError) as cm:
            self.bridge(mode="die_before_ready")
        self.assertEqual(cm.exception.returncode, 3)
        self.assertIn("no kernel image", str(cm.exception))

    def test_death_during_generation_raises_then_respawns(self):
        b = self.bridge(mode="die_mid")
        with self.assertRaises(serve.WorkerError) as cm:
            self.gen(b, [1], 10)
        self.assertEqual(cm.exception.returncode, 1)
        self.assertIn("illegal memory access", str(cm.exception))
        self.assertIn("exited during generation after 2 tokens", str(cm.exception))
        first_pid = b.proc.pid
        with quiet():
            b.ensure_alive()
        self.assertNotEqual(b.proc.pid, first_pid)

    def test_rejected_prompt_raises(self):
        b = self.bridge()
        with self.assertRaises(serve.WorkerError) as cm:
            self.gen(b, list(range(5000)), 10)
        self.assertIn("rejected", str(cm.exception))

    def test_cuda_error_raises_and_restarts_the_worker(self):
        b = self.bridge(mode="cuda_error")
        first = b.proc
        with self.assertRaises(serve.WorkerError) as cm:
            self.gen(b, [1], 10)
        self.assertIn("unspecified launch failure", str(cm.exception))
        self.assertIsNotNone(first.poll())
        self.assertFalse(pid_alive(first.pid))

    def test_close_quit(self):
        b = self.bridge()
        pid = b.proc.pid
        self.assertEqual(b.close(timeout=5), 0)
        self.assertEqual(b.exit_method, "quit")
        self.assertFalse(pid_alive(pid))
        self.assertEqual(b.close(), 0)  # idempotent

    def test_close_escalates_to_terminate_then_kill(self):
        for mode, method in (("ignore_quit", "terminate"), ("ignore_term", "kill")):
            b = self.bridge(mode=mode)
            pid = b.proc.pid
            b.close(timeout=0.5)
            self.assertEqual(b.exit_method, method)
            self.assertFalse(pid_alive(pid), mode)


class CancelTest(WorkerTestCase):
    """CANCEL (v2.2.1): the bridge stops a running generation and stays in sync with the worker."""

    SLOW = [{"ids": list(range(100, 300)), "stop": "eos"}, {"ids": [7], "stop": "eos"}]

    def test_early_consumer_exit_cancels(self):
        b = self.bridge(replies=self.SLOW, delay=0.02)
        t0 = time.monotonic()
        with quiet():
            for i, _ in enumerate(b.generate_stream([1], 1000)):
                if i == 2:
                    break
        self.assertLess(time.monotonic() - t0, 3.0)  # 200 tokens at 20 ms would take 4 s
        self.assertIn("CANCEL", self.logged())
        done = [l for l in self.logged() if l.startswith("#done")]
        self.assertEqual(done[-1].split()[2], "cancel")
        self.assertEqual(self.gen(b, [1], 10), [7])  # next request reads its own tokens

    def test_client_gone_cancels(self):
        b = self.bridge(replies=self.SLOW, delay=0.02)
        seen = []
        with quiet(), self.assertRaises(ConnectionAbortedError):
            for t in b.generate_stream([1], 1000, 1.0, 0.95, 64, 1.0, 0.0, lambda: len(seen) >= 3):
                seen.append(t)
        self.assertIn("CANCEL", self.logged())
        self.assertEqual(self.gen(b, [1], 10), [7])

    def test_late_cancel_does_not_stop_the_next_request(self):
        b = self.bridge(replies=[{"ids": [1, 2, 3], "stop": "eos"}])
        self.gen(b, [1], 10)
        b.proc.stdin.write("CANCEL\n")
        b.proc.stdin.flush()
        self.assertEqual(self.gen(b, [1], 10), [1, 2, 3])
        self.assertEqual(b.last_stop, "eos")

    def test_close_cancels_a_running_generation(self):
        b = self.bridge(replies=self.SLOW, delay=0.05)
        b.proc.stdin.write("GENX 1000 1.0 0.95 64 1.0 0.0 1\n")
        b.proc.stdin.flush()
        time.sleep(0.2)
        self.assertEqual(b.close(timeout=5), 0)
        self.assertEqual(b.exit_method, "quit")
        self.assertEqual([l for l in self.logged() if l.startswith("#done")][-1].split()[2], "cancel")


# --------------------------------------------------------------------------------------------------------------------
class HttpTest(WorkerTestCase):
    """The OpenAI endpoint on top of the real bridge: worker failures become HTTP errors, not hangs or tracebacks."""

    def serve(self, **plan):
        b = self.bridge(**plan)
        srv = serve.ThreadedHTTPServer(("127.0.0.1", 0), serve.make_handler(TOK, b, "test-model"))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv.server_address[1]

    def post(self, port, body: dict):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        self.addCleanup(conn.close)
        with quiet():
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = conn.getresponse()
            return r.status, r.read().decode()

    MSG = [{"role": "user", "content": "Say READY"}]

    def test_completion(self):
        port = self.serve(replies=[{"ids": REPLY_OK + enc("<|eot|>"), "stop": "eos"}])
        status, body = self.post(port, {"messages": self.MSG, "max_tokens": 200})
        self.assertEqual(status, 200, body)
        choice = json.loads(body)["choices"][0]
        self.assertEqual(choice["message"]["content"], "READY")
        self.assertEqual(choice["finish_reason"], "stop")

    def test_worker_crash_returns_500_with_stderr(self):
        port = self.serve(mode="die_mid", replies=[{"ids": REPLY_OK}])
        status, body = self.post(port, {"messages": self.MSG, "max_tokens": 200})
        self.assertEqual(status, 500)
        err = json.loads(body)["error"]
        self.assertEqual(err["type"], "worker_error")
        self.assertIn("illegal memory access", err["message"])

    def test_worker_crash_during_stream_is_reported_in_band(self):
        port = self.serve(mode="die_mid", replies=[{"ids": REPLY_OK}])
        status, body = self.post(port, {"messages": self.MSG, "max_tokens": 200, "stream": True})
        self.assertEqual(status, 200)
        self.assertIn('"type": "worker_error"', body)
        self.assertTrue(body.rstrip().endswith("data: [DONE]"), body[-200:])

    def test_prompt_too_long_is_still_400(self):
        port = self.serve(max_ctx=64)
        status, body = self.post(port, {"messages": self.MSG})
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"]["code"], "context_length_exceeded")


# --------------------------------------------------------------------------------------------------------------------
class LazyConfigTest(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(serve.parse_lazy_config({}), (True, 600))

    def test_legacy_and_zero(self):
        self.assertEqual(serve.parse_lazy_config({"EMBER_LAZY_LOAD": "0"}), (False, 600))
        self.assertEqual(serve.parse_lazy_config({"EMBER_IDLE_UNLOAD_SECONDS": "0"}), (True, 0))

    def test_invalid(self):
        for env in ({"EMBER_LAZY_LOAD": "maybe"}, {"EMBER_IDLE_UNLOAD_SECONDS": "-1"},
                    {"EMBER_IDLE_UNLOAD_SECONDS": "soon"}):
            with self.assertRaises(ValueError, msg=str(env)):
                serve.parse_lazy_config(env)

    def test_init_parses_only_missing_args(self):
        # Explicit lazy_load: a bogus EMBER_LAZY_LOAD env must not be read;
        # idle still comes from its env var.
        with mock.patch.dict(os.environ, {"EMBER_LAZY_LOAD": "bogus",
                                          "EMBER_IDLE_UNLOAD_SECONDS": "42"}), quiet():
            b = serve.GlimmerWorkerBridge("nonexistent", ".", 1024,
                                          lazy_load=True, idle_unload_seconds=None)
        self.assertTrue(b.lazy_load)
        self.assertEqual(b.idle_unload_seconds, 42)
        self.assertIsNone(b.proc)
        # Explicit idle_unload_seconds: a bogus EMBER_IDLE_UNLOAD_SECONDS env
        # must not be read; lazy still comes from its env var.
        with mock.patch.dict(os.environ, {"EMBER_LAZY_LOAD": "1",
                                          "EMBER_IDLE_UNLOAD_SECONDS": "soon"}), quiet():
            b = serve.GlimmerWorkerBridge("nonexistent", ".", 1024,
                                          lazy_load=None, idle_unload_seconds=600)
        self.assertTrue(b.lazy_load)
        self.assertEqual(b.idle_unload_seconds, 600)
        self.assertIsNone(b.proc)
        # Both explicit: neither env var is read at all.
        with mock.patch.dict(os.environ, {"EMBER_LAZY_LOAD": "bogus",
                                          "EMBER_IDLE_UNLOAD_SECONDS": "soon"}), quiet():
            b = serve.GlimmerWorkerBridge("nonexistent", ".", 1024,
                                          lazy_load=True, idle_unload_seconds=7)
        self.assertTrue(b.lazy_load)
        self.assertEqual(b.idle_unload_seconds, 7)


@unittest.skipUnless(POSIX, "fake worker is a POSIX script")
class LazyIdleTest(WorkerTestCase):
    def test_lazy_start_and_first_request(self):
        b = self.bridge(lazy_load=True, idle_unload_seconds=600)
        self.assertIsNone(b.proc)
        self.assertFalse(b.ready)
        self.assertEqual(self.gen(b, [1], 5, 0.0, 1.0, 1, 1.0, 0.0), [1, 2, 3])
        self.assertTrue(b.ready)
        pid = b.proc.pid
        self.assertEqual(self.gen(b, [1], 5, 0.0, 1.0, 1, 1.0, 0.0), [1, 2, 3])
        self.assertEqual(b.proc.pid, pid)  # warm request reuses the worker

    def test_idle_unload_then_reload(self):
        b = self.bridge(lazy_load=True, idle_unload_seconds=1)
        self.gen(b, [1], 5, 0.0, 1.0, 1, 1.0, 0.0)
        first_pid = b.proc.pid
        with quiet():
            b.start_watchdog()
        try:
            deadline = time.monotonic() + 10
            while b.proc is not None and time.monotonic() < deadline:
                time.sleep(0.1)
            self.assertIsNone(b.proc)
            self.assertFalse(b.ready)
            self.assertFalse(pid_alive(first_pid))
        finally:
            with quiet():
                b.stop_watchdog()
        self.assertEqual(self.gen(b, [1], 5, 0.0, 1.0, 1, 1.0, 0.0), [1, 2, 3])
        self.assertNotEqual(b.proc.pid, first_pid)

    def test_disabled_unload_starts_no_watchdog(self):
        b = self.bridge(lazy_load=True, idle_unload_seconds=0)
        with quiet():
            b.start_watchdog()
        self.assertIsNone(b._watchdog_thread)

    def test_long_generation_not_unloaded(self):
        b = self.bridge(lazy_load=True, idle_unload_seconds=1, delay=0.15,
                        replies=[{"ids": list(range(20)), "stop": "eos"}])
        with quiet():
            b.start_watchdog()
        try:
            self.assertEqual(len(self.gen(b, [1], 20, 0.0, 1.0, 1, 1.0, 0.0)), 20)
            self.assertIsNotNone(b.proc)
            self.assertTrue(b.ready)
        finally:
            with quiet():
                b.stop_watchdog()

    def test_close_after_idle_unload_is_idempotent(self):
        b = self.bridge(lazy_load=True, idle_unload_seconds=600)
        self.assertIsNone(b.close())  # never loaded
        self.gen(b, [1], 5, 0.0, 1.0, 1, 1.0, 0.0)
        self.assertEqual(b.close(timeout=5), 0)
        self.assertIsNone(b.proc)
        self.assertEqual(b.close(), 0)

    def test_close_during_generate_stream(self):
        b = self.bridge(lazy_load=True, idle_unload_seconds=600, delay=0.05,
                        replies=[{"ids": list(range(20)), "stop": "eos"}])
        results, errors = [], []

        def run():
            try:
                for tok in b.generate_stream([1], 1000):
                    results.append(tok)
            except BaseException as e:  # noqa: BLE001 - asserted below
                errors.append(e)

        t = threading.Thread(target=run)
        t.start()
        deadline = time.monotonic() + 5
        while len(results) < 3 and t.is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertGreaterEqual(len(results), 3, "generation never got going")
        pid = b.proc.pid
        self.assertEqual(b.close(timeout=5), 0)
        t.join(5)
        self.assertFalse(t.is_alive())
        # No AttributeError from dereferencing a proc that close() cleared;
        # the stream either ends via DONE/cancel or raises WorkerError.
        self.assertFalse(any(isinstance(e, AttributeError) for e in errors), errors)
        self.assertTrue(all(isinstance(e, serve.WorkerError) for e in errors), errors)
        self.assertIsNone(b.proc)
        self.assertFalse(b.ready)
        self.assertFalse(pid_alive(pid))
        # Next request relaunches a fresh worker.
        self.assertEqual(self.gen(b, [1], 5, 0.0, 1.0, 1, 1.0, 0.0), [0, 1, 2, 3, 4])

    def test_concurrent_first_requests_single_worker(self):
        b = self.bridge(lazy_load=True, idle_unload_seconds=600, delay=0.02)
        launches = []
        orig_launch = b._launch

        def counting_launch():
            launches.append(1)
            return orig_launch()

        b._launch = counting_launch  # ensure_alive() calls self._launch()
        results, errors = [None] * 4, []

        def run(idx):
            try:
                results[idx] = list(b.generate_stream([1], 10))
            except BaseException as e:  # noqa: BLE001 - asserted below
                errors.append(e)

        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        first_pid = None
        deadline = time.monotonic() + 5
        while first_pid is None and time.monotonic() < deadline:
            if b.proc is not None:
                first_pid = b.proc.pid
            time.sleep(0.01)
        for t in threads:
            t.join(10)
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertEqual(errors, [])
        self.assertEqual(results, [[1, 2, 3]] * 4)
        self.assertEqual(len(launches), 1, "concurrent first requests launched more than one worker")
        self.assertIsNotNone(first_pid)
        self.assertIsNotNone(b.proc)
        self.assertEqual(b.proc.pid, first_pid)

    def test_launch_failure_then_retry(self):
        b = self.bridge(lazy_load=True, idle_unload_seconds=600, mode="die_before_ready")
        with self.assertRaises(serve.WorkerError) as cm:
            self.gen(b, [1], 5)
        self.assertEqual(cm.exception.returncode, 3)
        self.assertFalse(b.ready)
        dead_pid = b.proc.pid if b.proc is not None else None
        (self.dir / "plan.json").write_text(json.dumps(
            {"mode": "ok", "replies": [{"ids": [1, 2, 3], "stop": "eos"}],
             "old_done": False, "delay": 0.0}))
        self.assertEqual(self.gen(b, [1], 5, 0.0, 1.0, 1, 1.0, 0.0), [1, 2, 3])
        self.assertTrue(b.ready)
        if dead_pid is not None:
            self.assertNotEqual(b.proc.pid, dead_pid)

    @unittest.skipUnless(serve._PILImage is not None and serve._np is not None,
                         "needs pillow and numpy")
    def test_encode_and_clear_images_under_lazy(self):
        b = self.bridge(lazy_load=True, idle_unload_seconds=600)
        self.assertIsNone(b.proc)
        with quiet():
            b.clear_images()  # first use launches the worker
        self.assertTrue(b.ready)
        pid = b.proc.pid
        img = serve._PILImage.new("RGB", (28, 28), color=(10, 20, 30))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        with quiet():
            n_tok = b.encode_image_url(url)
        self.assertEqual(n_tok, 7)  # fake worker's IMG_OK stub
        self.assertEqual(b.proc.pid, pid)
        with quiet():
            b.clear_images()
        self.assertEqual(b.proc.pid, pid)
        self.assertIn("CLEAR_IMGS", self.logged())
        self.assertTrue(any(l.startswith("IMG ") for l in self.logged()))

    def test_concurrent_close_single_flight(self):
        b = self.bridge(mode="ignore_quit")
        pid = b.proc.pid
        rcs = []

        def run():
            rcs.append(b.close(timeout=0.5))

        threads = [threading.Thread(target=run) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertEqual(len(rcs), 2)
        self.assertEqual(rcs[0], rcs[1])  # second caller waited and got the first rc
        self.assertIsNotNone(rcs[0])
        self.assertEqual(b.exit_method, "terminate")
        self.assertIsNone(b.proc)
        self.assertFalse(b.ready)
        self.assertFalse(pid_alive(pid))
        self.assertEqual(b.close(), rcs[0])


# --------------------------------------------------------------------------------------------------------------------
class BuildScriptsTest(unittest.TestCase):
    SH = REPO / "src" / "glimmer" / "build_glimmer.sh"
    CMD = REPO / "src" / "glimmer" / "build_glimmer.cmd"

    def test_launcher_copies_in_sync(self):
        self.assertEqual((REPO / "ember_glimmer_serve.py").read_bytes(),
                         (REPO / "src" / "glimmer" / "ember_glimmer_serve.py").read_bytes())

    def test_windows_build_preserved(self):
        text = self.CMD.read_text()
        for needle in ("arch=compute_89,code=sm_89", "arch=compute_120a,code=sm_120a", "/Zc:preprocessor",
                       "glimmer_worker.exe", "-std=c++20"):
            self.assertIn(needle, text)

    @unittest.skipUnless(POSIX and shutil.which("bash"), "needs bash")
    def test_linux_script_is_valid_and_executable(self):
        subprocess.run(["bash", "-n", str(self.SH)], check=True)
        self.assertTrue(self.SH.stat().st_mode & stat.S_IXUSR)

    def fake_toolchain(self, release="12.4", gpus=None):
        """nvcc/g++/cuobjdump stand-ins. `gpus`: nvidia-smi compute_cap lines, or "fail" for a broken driver."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        tools = d / "bin"
        tools.mkdir()
        (tools / "nvcc").write_text(
            "#!/bin/sh\n"
            f'if [ "$1" = "--version" ]; then echo "Cuda compilation tools, release {release}, V{release}.1"; exit 0; fi\n'
            f'echo "$@" > "{d}/nvcc_args"\n'
            'while [ $# -gt 0 ]; do if [ "$1" = "-o" ]; then shift; : > "$1"; chmod +x "$1"; fi; shift; done\n')
        (tools / "g++").write_text('#!/bin/sh\necho "g++ (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0"\n')
        (tools / "cuobjdump").write_text(
            '#!/bin/sh\necho "ELF file    1: glimmer_worker.1.sm_86.cubin"\n'
            'echo "ELF file    2: glimmer_worker.2.sm_89.cubin"\n'
            'echo "ELF file    3: glimmer_worker.3.sm_120a.cubin"\n')
        if gpus == "fail":
            (tools / "nvidia-smi").write_text('#!/bin/sh\necho "NVIDIA-SMI has failed" >&2\nexit 9\n')
        elif gpus is not None:
            (tools / "nvidia-smi").write_text("#!/bin/sh\n" + "".join(f'echo "{g}"\n' for g in gpus))
        for f in tools.iterdir():
            f.chmod(0o755)
        src = d / "glimmer"
        src.mkdir()
        shutil.copy2(self.SH, src / "build_glimmer.sh")
        (src / "glimmer_worker.cu").write_text("int main() { return 0; }\n")
        return d, tools, src

    def run_build(self, tools, src, **env):
        e = {"PATH": f"{tools}:/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"), **env}
        return subprocess.run(["bash", str(src / "build_glimmer.sh")], capture_output=True, text=True, env=e)

    @unittest.skipUnless(POSIX and shutil.which("bash"), "needs bash")
    def test_default_targets_sm_89(self):
        d, tools, src = self.fake_toolchain()
        r = self.run_build(tools, src)
        self.assertEqual(r.returncode, 0, r.stderr)
        args = (d / "nvcc_args").read_text().split()
        self.assertIn("arch=compute_89,code=sm_89", args)
        self.assertEqual(args.count("-gencode"), 1)
        self.assertEqual(args[args.index("-o") + 1], str(src / "build" / "glimmer_worker"))
        self.assertIn("-std=c++20", args)
        self.assertIn("-lpthread", args)  # std::thread in src/worker/command_reader.hpp
        self.assertIn("release 12.4", r.stdout)
        self.assertIn("g++ (Ubuntu 11.4.0", r.stdout)
        self.assertIn("BUILD OK", r.stdout)

    @unittest.skipUnless(POSIX and shutil.which("bash"), "needs bash")
    def test_arch_override_and_errors(self):
        d, tools, src = self.fake_toolchain()
        r = self.run_build(tools, src, EMBER_CUDA_ARCH="86,sm_89+ptx")
        self.assertEqual(r.returncode, 0, r.stderr)
        args = (d / "nvcc_args").read_text()
        for g in ("arch=compute_86,code=sm_86", "arch=compute_89,code=sm_89", "arch=compute_89,code=compute_89"):
            self.assertIn(g, args)
        for arch, msg in (("75", "need sm_80"), ("89;12x", "invalid entry"), ("120a", "needs CUDA 12.8")):
            r = self.run_build(tools, src, EMBER_CUDA_ARCH=arch)
            self.assertNotEqual(r.returncode, 0, arch)
            self.assertIn(msg, r.stderr, arch)

    @unittest.skipUnless(POSIX and shutil.which("bash"), "needs bash")
    def test_blackwell_with_cuda_12_8(self):
        d, tools, src = self.fake_toolchain(release="12.8")
        r = self.run_build(tools, src, EMBER_CUDA_ARCH="120a")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("arch=compute_120a,code=sm_120a", (d / "nvcc_args").read_text())

    @unittest.skipUnless(POSIX and shutil.which("bash"), "needs bash")
    def test_auto_arch_detection(self):
        for release, gpus, want in (("12.4", ["8.6", "8.9", "8.6"], ["86", "89"]),
                                    ("12.8", ["12.0"], ["120a"]),
                                    ("12.4", "fail", ["89"])):
            d, tools, src = self.fake_toolchain(release=release, gpus=gpus)
            r = self.run_build(tools, src, EMBER_CUDA_ARCH="auto")
            self.assertEqual(r.returncode, 0, r.stderr)
            args = (d / "nvcc_args").read_text().split()
            self.assertEqual([a for a in args if a.startswith("arch=")],
                             [f"arch=compute_{a},code=sm_{a}" for a in want], gpus)
        self.assertIn("nvidia-smi", r.stdout)  # the fallback says why it picked 89

    @unittest.skipUnless(POSIX and shutil.which("bash"), "needs bash")
    def test_missing_cubin_and_missing_nvcc_fail_clearly(self):
        d, tools, src = self.fake_toolchain()
        r = self.run_build(tools, src, EMBER_CUDA_ARCH="80")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no sm_80 cubin", r.stderr)
        # An explicit NVCC skips the PATH / CUDA_HOME / /usr/local/cuda lookup, so a real toolkit can't satisfy it.
        r = self.run_build(tools, src, NVCC=str(d / "none" / "nvcc"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("nvcc not found", r.stderr)

    @unittest.skipUnless(POSIX and shutil.which("bash"), "needs bash")
    def test_old_cuda_rejected(self):
        _, tools, src = self.fake_toolchain(release="11.8")
        r = self.run_build(tools, src)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("CUDA 11.8 is too old", r.stderr)

    def test_worker_source_cuda12_guards(self):
        cu = (REPO / "src" / "glimmer" / "glimmer_worker.cu").read_text()
        self.assertIn("cudaGraphInstantiate(&ex, g, 0ull)", cu)  # CUDA 12+ signature
        self.assertIn('stop=%s', cu)                       # DONE carries the stop reason the launcher reads
        self.assertIn('if (commands.cancelled()) { stop_reason = "cancel"; break; }', cu)  # CANCEL of v2.2.1 kept
        self.assertEqual(cu.count("commands.cancelled()"), 2)  # both the DFlash-2 and the plain decode loop

    def test_command_reader_is_portable(self):
        """The stdin thread added for CANCEL builds with g++ / nvcc on Linux: standard C++ only."""
        hpp = (REPO / "src" / "worker" / "command_reader.hpp").read_text()
        self.assertIn("std::thread", hpp)
        for win_only in ("windows.h", "_beginthread", "HANDLE", "WINAPI", "<io.h>"):
            self.assertNotIn(win_only, hpp)
        for name in ("glimmer_kernels.cuh",):
            src = (REPO / "src" / "glimmer" / name).read_text()
            # every inline PTX helper that needs sm_80 is guarded for older device passes
            self.assertEqual(src.count("cp.async."), 3)
            self.assertGreaterEqual(src.count("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800"), 5)


if __name__ == "__main__":
    unittest.main()
