"""Synthetic checks for the small semantic-record validator."""
import unittest

from validate_semantics import validate


def records():
    return [
        {"type": "SESSION", "block_size": 16},
        {"type": "PLAN", "iteration": 0, "requests": [{
            "request_id": "r", "scheduled_tokens": 3, "token_range": [0, 3],
            "block_table": [[7]],
        }]},
        {"type": "RESULT", "iteration": 0, "requests": [{
            "request_id": "r", "generated_token_ids": [1],
            "generated_tokens_total": 1, "finished": True,
        }]},
    ]


class ValidatorTest(unittest.TestCase):
    def test_valid(self): self.assertEqual(validate(records()), [])

    def test_missing_result(self): self.assertIn("PLAN/RESULT mismatch", validate(records()[:-1]))

    def test_duplicate_iteration(self):
        bad = records() + [records()[1]]
        self.assertIn("duplicate PLAN 0", validate(bad))

    def test_bad_range(self):
        bad = records(); bad[1]["requests"][0]["token_range"] = [0, 2]
        self.assertTrue(any("invalid range" in error for error in validate(bad)))

    def test_inconsistent_generated_count(self):
        bad = records(); bad[2]["requests"][0]["generated_tokens_total"] = 0
        self.assertIn("inconsistent generated count", validate(bad))

    def test_insufficient_blocks(self):
        bad = records(); bad[1]["requests"][0]["token_range"] = [0, 17]
        bad[1]["requests"][0]["scheduled_tokens"] = 17
        self.assertTrue(any("insufficient block table" in error for error in validate(bad)))

    def test_finished_request_scheduled(self):
        bad = records() + [{"type": "PLAN", "iteration": 1, "requests": records()[1]["requests"]},
                           {"type": "RESULT", "iteration": 1, "requests": []}]
        self.assertIn("scheduled finished request", validate(bad))


if __name__ == "__main__":
    unittest.main()
