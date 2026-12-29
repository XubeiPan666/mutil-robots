import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from r1_gpt6.robofactory.recovery import recovering, TransportFailure


@patch("r1_gpt6.robofactory.recovery.time.sleep")
class RecoveryTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.events, self.pending = [], []
        owner = self

        class Fake:
            def __init__(self, *args, **kwargs):
                owner.events.append("open")
                self.rpc = SimpleNamespace(total=None, limits=None,
                                           process=SimpleNamespace(poll=lambda: 0))

            def review_content(self, *payload):
                owner.events.append(payload)
                result = owner.pending.pop(0)
                if isinstance(result, Exception):
                    raise result
                self.rpc.total = {"totalTokens": result}
                return result

            def close(self):
                owner.events.append("close")

        self.r = recovering(Fake)(Path(root.name), 600, factory=None, instructions="original")
        self.full = ("review", {"current": b"rgb"}, {"type": "object"})

    def test_closes_first_and_accounts_across_processes(self, sleep):
        self.pending.extend([12, RuntimeError("Codex review failed: Bad Request"), 7])
        self.r.review_content(*self.full)
        self.assertEqual(self.r.review_content(*self.full), 7)
        self.assertEqual(self.events, ["open", self.full, self.full, "close", "open", self.full])
        self.assertEqual(self.r.rpc.total["totalTokens"], 19)
        sleep.assert_called_once()

    def test_timeout_on_correction_replays_observation(self, sleep):
        self.pending.extend([1, TimeoutError("turn event"), 2])
        self.r.review_content(*self.full)
        self.r.review_content("invalid", {}, {})
        self.assertEqual(self.events[-1], self.full)

    def test_exhaustion(self, sleep):
        self.pending.extend([EOFError()] * 3)
        with self.assertRaises(TransportFailure):
            self.r.review_content(*self.full)
        self.assertEqual(self.events.count("close"), 3)
        self.assertEqual(sleep.call_count, 2)

    def test_no_retry_of_auth_or_policy_errors(self, sleep):
        for message in ("Codex review failed: 429", "unexpected response", "usage_limit"):
            self.pending.append(RuntimeError(message))
            with self.assertRaisesRegex(RuntimeError, message):
                self.r.review_content(*self.full)
        sleep.assert_not_called()

    def test_no_retry_if_old_process_alive(self, sleep):
        self.pending.extend([1, TimeoutError("RPC")])
        self.r.review_content(*self.full)
        self.r.client.rpc.process.poll = lambda: None
        with self.assertRaisesRegex(TransportFailure, "still running"):
            self.r.review_content(*self.full)
        self.assertEqual(self.events.count("open"), 1)


if __name__ == "__main__":
    unittest.main()
