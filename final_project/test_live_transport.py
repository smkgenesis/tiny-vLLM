"""Small transport-level failure check, independent of vLLM/GPU execution."""
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from live_transport import LiveTransport


class TransportTest(unittest.TestCase):
    def test_unexpected_subprocess_termination(self):
        with tempfile.TemporaryDirectory() as temporary:
            transport = LiveTransport("/bin/true", pathlib.Path(temporary) / "protocol.ndjson")
            with self.assertRaisesRegex(RuntimeError, "terminated"):
                transport.start({"type": "SESSION"})
            with self.assertRaisesRegex(RuntimeError, "not healthy"):
                transport.close()

    def test_response_deadline_marks_transport_failed(self):
        with tempfile.TemporaryDirectory() as temporary:
            transport = LiveTransport(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                pathlib.Path(temporary) / "protocol.ndjson", response_timeout=0.01)
            with self.assertRaisesRegex(RuntimeError, "deadline"):
                transport.start({"type": "SESSION"})
            self.assertTrue(transport.failed)
            transport.abort()


if __name__ == "__main__":
    unittest.main()
