# Live synchronization protocol

`tiny-vllm-live` is one persistent stdin/stdout subprocess. Both directions
use one JSON object per line. JSON input is parsed by the existing yaml-cpp
dependency; the protocol smoke test verifies this path directly.

| Direction | Message | Meaning |
| --- | --- | --- |
| Python → C++ | `SESSION` | One model/cache geometry and TraceBackend limits. |
| C++ → Python | `READY` | `ExternalSession` exists. |
| Python → C++ | `PLAN` | Current scheduler iteration and one cache-group block tables. |
| C++ → Python | `BACKEND_DONE` | All transactions for that PLAN completed; per-iteration deltas and zero outstanding count. |
| Python → C++ | `RESULT` | Actual vLLM release records after model execution/state update. |
| C++ → Python | `COMMITTED` | Result lifecycle applied and the next PLAN is allowed. |
| Python → C++ | `CLOSE` | Live session is finished. |
| C++ → Python | `CLOSED` | No active block ownership remains. |
| C++ → Python | `ERROR` | Terminal protocol/backend failure; process exits nonzero. |

`ExternalSession` has only two live phases: ready and awaiting RESULT. PLAN is
rejected while a RESULT is pending; RESULT is rejected unless it matches the
completed PLAN iteration. The Python transport additionally enforces
`READY → PLAN_SENT → BACKEND_DONE → READY`, so it cannot submit another PLAN
before COMMITTED. A failed operation marks the session terminally failed,
rather than attempting rollback. `CLOSE` rejects active ownership.

The Python observer sends PLAN immediately after `Scheduler.schedule()` and
then enters `model_executor.execute_model()` without receiving the pending
`BACKEND_DONE`.  After native host-side model completion is observed, it waits
for `BACKEND_DONE`, applies the native scheduler update, sends RESULT, and
waits for COMMITTED.  The observer rejects another scheduler call while the
previous iteration is uncommitted. This is a completion join, not a claim about
hardware-level overlap; it transfers no numerical tensors.

Python applies a bounded response deadline. stderr is written to a diagnostic
sidecar file rather than an unread pipe. A normal close requires CLOSED and a
zero subprocess exit status; failure cleanup terminates and reaps the child
without converting the original error into a successful close.

The deadline covers the complete newline-terminated response, including a
child that writes only a partial NDJSON line. Python and C++ protocol timing
uses Linux `CLOCK_MONOTONIC` host timestamps; these are not GPU timing records.
