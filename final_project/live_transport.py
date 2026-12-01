"""Thin synchronous NDJSON bridge to the tiny-vLLM live subprocess."""
import json
import subprocess
import time


class LiveTransport:
    def __init__(self, executable, protocol_log, transaction_bytes=4096,
                 max_outstanding=1, max_backend_cycles=10_000_000):
        self.log = open(protocol_log, "w", encoding="utf-8")
        self.process = subprocess.Popen([str(executable)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, bufsize=1)
        self.settings = {"transaction_bytes": transaction_bytes,
                         "max_outstanding": max_outstanding,
                         "max_backend_cycles": max_backend_cycles}
        self.closed = False
        self.bytes_sent = 0
        self.bytes_received = 0
        self.pid = self.process.pid
        self._record("process", {"type": "SPAWN", "pid": self.pid}, "")

    def _record(self, direction, event, raw):
        self.log.write(json.dumps({"monotonic_ns": time.monotonic_ns(), "direction": direction,
                                   "bytes": len(raw.encode()), "event": event}, sort_keys=True) + "\n")
        self.log.flush()

    def _send(self, event):
        if self.closed:
            raise RuntimeError("tiny-vLLM live transport is closed")
        raw = json.dumps(event, separators=(",", ":")) + "\n"
        try:
            self.process.stdin.write(raw)
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise RuntimeError("tiny-vLLM live subprocess terminated") from error
        self.bytes_sent += len(raw.encode())
        self._record("python_to_cpp", event, raw)

    def _receive(self, expected):
        raw = self.process.stdout.readline()
        if not raw:
            stderr = self.process.stderr.read()
            raise RuntimeError(f"tiny-vLLM live subprocess terminated: {stderr.strip()}")
        self.bytes_received += len(raw.encode())
        try:
            event = json.loads(raw)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"invalid tiny-vLLM protocol response: {raw!r}") from error
        self._record("cpp_to_python", event, raw)
        if event.get("type") == "ERROR":
            raise RuntimeError(f"tiny-vLLM live error: {event.get('status')}: {event.get('message')}")
        if event.get("type") != expected:
            raise RuntimeError(f"expected {expected}, received {event.get('type')}")
        return event

    def start(self, session):
        self._send({**session, **self.settings})
        self._receive("READY")

    def plan(self, plan):
        response = self._receive_after_send(plan, "BACKEND_DONE")
        if response["iteration"] != plan["iteration"] or response["outstanding"] != 0:
            raise RuntimeError("invalid BACKEND_DONE response")
        return response

    def result(self, result):
        message = {"type": "RESULT", "iteration": result["iteration"],
                   "completions": result["released"]}
        response = self._receive_after_send(message, "COMMITTED")
        if response["iteration"] != result["iteration"]:
            raise RuntimeError("invalid COMMITTED response")
        return response

    def _receive_after_send(self, event, expected):
        self._send(event)
        return self._receive(expected)

    def close(self):
        if self.closed:
            return
        try:
            if self.process.poll() is None:
                try:
                    self._send({"type": "CLOSE"})
                    self._receive("CLOSED")
                    self.process.wait(timeout=5)
                    if self.process.returncode:
                        raise RuntimeError(f"tiny-vLLM live subprocess exited {self.process.returncode}")
                except RuntimeError:
                    if self.process.poll() is None:
                        raise
        finally:
            self.closed = True
            if self.process.poll() is None:
                self.process.terminate()
                self.process.wait(timeout=5)
            for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
                if stream:
                    try:
                        stream.close()
                    except BrokenPipeError:
                        pass
            self.log.close()
