"""CPU-only contract tests for the vLLM-free completion-join policy."""
import unittest

from semantic_adapter import ExecutionCoordinator


class FakeTransport:
    def __init__(self, events):
        self.events = events
        self.failed = False

    def submit_plan(self, plan):
        self.events.append(("PLAN", plan["iteration"]))

    def wait_backend_done(self, iteration):
        self.events.append(("BACKEND_DONE", iteration))
        return {"iteration": iteration}

    def result(self, result):
        self.events.append(("COMMITTED", result["iteration"]))
        return {"iteration": result["iteration"]}


class CoordinatorTest(unittest.TestCase):
    def test_join_orders_plan_model_update_and_commit(self):
        events = []
        coordinator = ExecutionCoordinator(FakeTransport(events))
        coordinator.submit_plan({"iteration": 0})
        events.append(("MODEL_EXECUTE", 0))
        coordinator.join_backend(0)
        events.append(("NATIVE_UPDATE", 0))
        coordinator.commit_result({"iteration": 0, "released": []})
        coordinator.submit_plan({"iteration": 1})
        self.assertEqual(events, [("PLAN", 0), ("MODEL_EXECUTE", 0), ("BACKEND_DONE", 0),
                                  ("NATIVE_UPDATE", 0), ("COMMITTED", 0), ("PLAN", 1)])

    def test_next_plan_is_rejected_before_commit(self):
        coordinator = ExecutionCoordinator(FakeTransport([]))
        coordinator.submit_plan({"iteration": 0})
        with self.assertRaisesRegex(RuntimeError, "COMMITTED"):
            coordinator.submit_plan({"iteration": 1})

    def test_result_is_rejected_before_backend_join(self):
        coordinator = ExecutionCoordinator(FakeTransport([]))
        coordinator.submit_plan({"iteration": 0})
        with self.assertRaisesRegex(RuntimeError, "backend join"):
            coordinator.commit_result({"iteration": 0, "released": []})

    def test_wrong_iteration_is_rejected(self):
        coordinator = ExecutionCoordinator(FakeTransport([]))
        coordinator.submit_plan({"iteration": 0})
        with self.assertRaisesRegex(RuntimeError, "iteration mismatch"):
            coordinator.join_backend(1)


if __name__ == "__main__":
    unittest.main()
