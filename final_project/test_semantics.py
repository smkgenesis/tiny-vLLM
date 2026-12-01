"""Synthetic negative checks for the supported semantic-record contract."""
import copy
import unittest

from validate_semantics import validate


def records():
    plan = {"type": "PLAN", "iteration": 0, "requests": [{
        "request_id": "r", "computed_tokens_before": 0,
        "generated_tokens_before": 0, "scheduled_tokens": 3,
        "token_range": [0, 3], "block_table": [[7]],
    }]}
    result = {"type": "RESULT", "iteration": 0, "requests": [{
        "request_id": "r", "computed_tokens_after": 3,
        "generated_tokens_total": 1, "generated_token_ids": [1],
        "finished": True, "block_table": None,
    }], "released": [{"request_id": "r", "block_table": [[7]],
                         "terminal_state": {"computed_tokens": 3,
                                            "generated_tokens": 1,
                                            "finished": True, "source": "free_hook"}}]}
    return [{"type": "SESSION", "block_size": 16}, plan,
            {"type": "MODEL_EXECUTE_BEGIN", "iteration": 0},
            {"type": "MODEL_EXECUTE_COMPLETE", "iteration": 0}, result]


class ValidatorTest(unittest.TestCase):
    def bad(self): return copy.deepcopy(records())
    def test_valid(self): self.assertEqual(validate(records()), [])
    def test_missing_result(self): self.assertIn("incomplete iteration", validate(self.bad()[:-1]))
    def test_duplicate_session(self):
        bad = self.bad(); bad.append({"type": "SESSION", "block_size": 16})
        self.assertIn("stream must contain exactly one SESSION", validate(bad))
    def test_bad_range(self):
        bad = self.bad(); bad[1]["requests"][0]["token_range"] = [0, 2]
        self.assertTrue(any("invalid range" in error for error in validate(bad)))
    def test_cumulative_count_100(self):
        bad = self.bad(); bad[-1]["requests"][0]["generated_tokens_total"] = 100
        self.assertIn("inconsistent generated count", validate(bad))
    def test_reordered_events(self):
        bad = self.bad(); bad[2], bad[3] = bad[3], bad[2]
        self.assertTrue(any("unexpected event order" in error for error in validate(bad)))

    def test_duplicate_complete(self):
        bad = self.bad(); bad.insert(4, copy.deepcopy(bad[3]))
        self.assertTrue(any("unexpected event order" in error for error in validate(bad)))
    def test_duplicate_block_owner(self):
        bad = self.bad(); duplicate = copy.deepcopy(bad[1]["requests"][0]); duplicate["request_id"] = "other"
        bad[1]["requests"].append(duplicate)
        self.assertIn("duplicate block ownership", validate(bad))
    def test_incorrect_release(self):
        bad = self.bad(); bad[-1]["released"][0]["block_table"] = [[8]]
        self.assertIn("incorrect release", validate(bad))

    def test_duplicate_block_inside_table(self):
        bad = self.bad(); bad[1]["requests"][0]["block_table"] = [[7, 7]]
        self.assertTrue(any("invalid block table" in error for error in validate(bad)))

    def test_terminal_count_mismatch(self):
        bad = self.bad(); bad[-1]["released"][0]["terminal_state"]["generated_tokens"] = 2
        self.assertIn("inconsistent terminal state", validate(bad))
    def test_mismatched_request_identity(self):
        bad = self.bad(); bad[-1]["requests"][0]["request_id"] = "other"
        self.assertIn("mismatched request identities", validate(bad))
    def test_finished_request_scheduled(self):
        bad = self.bad(); next_plan = copy.deepcopy(bad[1]); next_plan["iteration"] = 1
        next_begin = {"type": "MODEL_EXECUTE_BEGIN", "iteration": 1}
        next_end = {"type": "MODEL_EXECUTE_COMPLETE", "iteration": 1}
        next_result = {"type": "RESULT", "iteration": 1, "requests": [], "released": []}
        bad.extend([next_plan, next_begin, next_end, next_result])
        self.assertIn("scheduled finished request", validate(bad))


if __name__ == "__main__":
    unittest.main()
