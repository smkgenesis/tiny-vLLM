"""Thin synchronous NDJSON bridge to the tiny-vLLM live subprocess."""
import json
import os
import selectors
import subprocess
import time


class LiveTransport:
    def __init__(self, executable, protocol_log, transaction_bytes=4096,
                 max_outstanding=1, max_backend_cycles=10_000_000,
                 response_timeout=30.0, backend_delay_ms=0, serial_reference=False,
                 transaction_log=None, rtl_output=None):
        self.log = open(protocol_log, "w", encoding="utf-8")
        self.stderr_log = open(str(protocol_log) + ".stderr", "w", encoding="utf-8")
        command = ([str(executable)] if isinstance(executable, (str, bytes))
                   else [str(argument) for argument in executable])
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=self.stderr_log,
                                        text=True, bufsize=1)
        self.settings = {"transaction_bytes": transaction_bytes,
                         "max_outstanding": max_outstanding,
                         "max_backend_cycles": max_backend_cycles,
                         "backend_delay_ms": backend_delay_ms}
        if transaction_log:
            self.settings["transaction_log"] = str(transaction_log)
        if rtl_output:
            self.settings["rtl_output"] = str(rtl_output)
        self.response_timeout = response_timeout
        self.serial_reference = serial_reference
        self.closed = False
        self.failed = False
        self.phase = "NEW"
        self.pending_iteration = None
        self._response_buffer = ""
        self.bytes_sent = 0
        self.bytes_received = 0
        self.pid = self.process.pid
        self._record("process", {"type": "SPAWN", "pid": self.pid}, "")

    def _record(self, direction, event, raw):
        self.log.write(json.dumps({"monotonic_ns": time.monotonic_ns(), "direction": direction,
                                   "bytes": len(raw.encode()), "event": event}, sort_keys=True) + "\n")
        self.log.flush()

    def _send(self, event):
        if self.closed or self.failed or self.process.poll() is not None:
            self.failed = True
            raise RuntimeError("tiny-vLLM live transport is not healthy")
        raw = json.dumps(event, separators=(",", ":")) + "\n"
        try:
            self.process.stdin.write(raw)
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            self.failed = True
            raise RuntimeError("tiny-vLLM live subprocess terminated") from error
        self.bytes_sent += len(raw.encode())
        self._record("python_to_cpp", event, raw)

    def _receive(self, expected):
        ready = selectors.DefaultSelector()
        try:
            ready.register(self.process.stdout, selectors.EVENT_READ)
            deadline = time.monotonic() + self.response_timeout
            while "\n" not in self._response_buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not ready.select(remaining):
                    self.failed = True
                    raise RuntimeError(f"tiny-vLLM response deadline exceeded ({self.response_timeout}s)")
                chunk = os.read(self.process.stdout.fileno(), 4096)
                if not chunk:
                    self.failed = True
                    raise RuntimeError("tiny-vLLM live subprocess terminated")
                self._response_buffer += chunk.decode()
                if len(self._response_buffer) > 1_000_000:
                    self.failed = True
                    raise RuntimeError("tiny-vLLM protocol response is too large")
        finally:
            ready.close()
        raw, self._response_buffer = self._response_buffer.split("\n", 1)
        raw += "\n"
        self.bytes_received += len(raw.encode())
        try:
            event = json.loads(raw)
        except json.JSONDecodeError as error:
            self.failed = True
            raise RuntimeError(f"invalid tiny-vLLM protocol response: {raw!r}") from error
        self._record("cpp_to_python", event, raw)
        if event.get("type") == "ERROR":
            self.failed = True
            raise RuntimeError(f"tiny-vLLM live error: {event.get('status')}: {event.get('message')}")
        if event.get("type") != expected:
            self.failed = True
            raise RuntimeError(f"expected {expected}, received {event.get('type')}")
        return event

    def start(self, session):
        if self.phase != "NEW":
            self.failed = True
            raise RuntimeError("duplicate SESSION")
        self._send({**session, **self.settings})
        self._receive("READY")
        self.phase = "READY"

    def mark(self, name, iteration):
        self._record("python", {"type": name, "iteration": iteration}, "")

    def submit_plan(self, plan):
        if self.phase != "READY":
            self.failed = True
            raise RuntimeError("tiny-vLLM transport requires COMMITTED before PLAN")
        if not isinstance(plan.get("iteration"), int) or plan["iteration"] < 0:
            self.failed = True
            raise RuntimeError("invalid PLAN iteration")
        self._send(plan)
        self.pending_iteration = plan["iteration"]
        self.phase = "PLAN_SENT"

    def wait_backend_done(self, iteration):
        if self.phase != "PLAN_SENT" or self.pending_iteration != iteration:
            self.failed = True
            raise RuntimeError("tiny-vLLM backend completion iteration mismatch")
        response = self._receive("BACKEND_DONE")
        if response.get("iteration") != iteration or response.get("outstanding") != 0:
            self.failed = True
            raise RuntimeError("invalid BACKEND_DONE response")
        for key in ("generated", "accepted", "completed", "transactions"):
            if not isinstance(response.get(key), int) or response[key] < 0:
                self.failed = True
                raise RuntimeError("incomplete BACKEND_DONE response")
        if not (response["generated"] == response["accepted"] == response["completed"] == response["transactions"]):
            self.failed = True
            raise RuntimeError("inconsistent BACKEND_DONE transaction counters")
        self.pending_iteration = None
        self.phase = "BACKEND_DONE"
        return response

    def plan(self, plan):  # Step 05 serial reference path.
        self.submit_plan(plan)
        return self.wait_backend_done(plan["iteration"])

    def result(self, result):
        if self.phase != "BACKEND_DONE" or self.pending_iteration is not None:
            self.failed = True
            raise RuntimeError("RESULT before verified BACKEND_DONE")
        message = {"type": "RESULT", "iteration": result["iteration"],
                   "completions": result["released"]}
        response = self._receive_after_send(message, "COMMITTED")
        if response.get("iteration") != result["iteration"]:
            self.failed = True
            raise RuntimeError("invalid COMMITTED response")
        self.phase = "READY"
        return response

    def _receive_after_send(self, event, expected):
        self._send(event)
        return self._receive(expected)

    def close(self):
        if self.closed:
            return
        success = False
        try:
            if self.failed or self.phase != "READY" or self.process.poll() is not None:
                raise RuntimeError("tiny-vLLM live subprocess was not healthy at CLOSE")
            if self.pending_iteration is not None:
                raise RuntimeError("tiny-vLLM backend completion is pending at CLOSE")
            self._send({"type": "CLOSE"})
            self._receive("CLOSED")
            self.process.wait(timeout=self.response_timeout)
            if self.process.returncode != 0:
                raise RuntimeError(f"tiny-vLLM live subprocess exited {self.process.returncode}")
            success = True
        finally:
            self._cleanup()
        if not success:
            raise RuntimeError("tiny-vLLM live subprocess did not close cleanly")

    def abort(self):
        if self.closed:
            return
        self._cleanup()

    def _cleanup(self):
        self.closed = True
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        for stream in (self.process.stdin, self.process.stdout):
            if stream:
                try:
                    stream.close()
                except (BrokenPipeError, OSError):
                    pass
        self.log.close()
        self.stderr_log.close()
