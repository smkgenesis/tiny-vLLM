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
            transport.close()


if __name__ == "__main__":
    unittest.main()
