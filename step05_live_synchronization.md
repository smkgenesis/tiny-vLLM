# STEP 05 — Live Synchronization Interface

## Result

PASS for the supported Qwen2.5-0.5B BF16 V1 in-process configuration. A
single persistent `tiny-vllm-live` C++ subprocess now consumes authoritative
vLLM PLAN records and applies RESULT-side release records through the existing
`ExternalSession`. It uses the existing `AccessCursor`, `TransactionDriver`,
and `TraceBackend`; no scheduler, allocator, transaction generator, JSON
library, RPC framework, or tensor transfer was added.

The initial connection is intentionally synchronous: PLAN is sent before the
corresponding GPU model execution, Python waits for `BACKEND_DONE`, then vLLM
executes numerically. RESULT is sent after vLLM state update and receives
`COMMITTED` before the next scheduler iteration. This proves the live
connection and ordering, not overlapped execution or STEP 06 feedback
causality.

## Interface correction

Commit `0ac0ad0` separates the persistent C++ operations:

```cpp
session.execute_iteration(iteration, plans); // completion barrier
session.apply_result(iteration, completions); // authoritative release
```

`ExternalSession` rejects a PLAN before the preceding RESULT, stale/out of
order RESULTs, changed prompt boundaries, duplicate/conflicting ownership, and
later work for finished requests. Any exception makes the session terminally
failed; it rejects all subsequent operations. No rollback mechanism was added.
`close()` requires no pending result or active ownership. The legacy
recorded-plan wrapper still uses the same session but applies empty RESULTs and
does not claim a clean live-session close.

## Protocol and implementation

The protocol is documented in `final_project/live_protocol.md`. `tiny-vllm-live`
parses NDJSON with the existing yaml-cpp dependency (verified by
`tests/live_cli.py`) and writes only NDJSON responses to stdout. Diagnostics are
not interleaved with protocol responses. `live_transport.py` uses only Python
standard-library `subprocess`, `json`, and monotonic timestamps.

The subprocess PID, both message directions, exact encoded byte counts, and
host timestamps are retained in `final_project/results/live_*_protocol.ndjson`.
For the final E1 run the process PID was 41398; it sent 2,707 bytes and
received 1,037 bytes (3,744 total). These are protocol observations, not a
formal overhead result.

## Actual GPU experiments

All runs used the local Qwen/Qwen2.5-0.5B-Instruct revision
`7ae557604adf67be50417f59c2c2f167def9a775`, vLLM revision
`f0457fcf261115a926b1b7525cb9b965055908e2`, BF16/`cache_dtype=auto`, one
KV-cache group, prefix caching/speculative decoding/async scheduling disabled,
and the host GB10 GPU context. The backend is TraceBackend.

| Live record | Iterations | Write bytes | Read bytes | Protocol bytes | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| E1 single | 6 | 98,304 | 368,640 | 3,744 | PASS |
| E2 chunked prefill | 5 | 1,019,904 | 2,027,520 | 3,341 | PASS |
| E3 multiple requests | 6 | 479,232 | 2,027,520 | 4,283 | PASS |
| E4 boundary | 6 | 663,552 | 1,413,120 | 3,965 | PASS |
| E5 transparency | 6 | E1 geometry | E1 geometry | 3,744 | PASS |

`validate_semantics.py` passed for E1–E5. The independent oracle passed for
E1–E4; their C++ values equal the table exactly. The protocol logs and semantic
logs independently show `BACKEND_DONE` before every matching
`MODEL_EXECUTE_BEGIN` (6/5/6/6/6 iterations respectively), with zero
outstanding transactions in every BACKEND_DONE.

E5 used identical greedy native and live configurations. Both produced token
IDs `[264, 6233, 1992, 13, 1084, 374]` and finish reason `length`.

## Tests and reproduction

```bash
cmake --build /home/smkgenesis/final_project/tiny-build \
  --target tiny-vllm-live tiny-vllm-trace tiny-vllm-external-session-smoke
/home/smkgenesis/final_project/tiny-build/tiny-vllm-external-session-smoke
python3 tests/live_cli.py /home/smkgenesis/final_project/tiny-build/tiny-vllm-live
python3 -m unittest final_project/test_live_transport.py
python3 tests/external_cli.py /home/smkgenesis/final_project/tiny-build/tiny-vllm-trace \
  examples/basic.yaml examples/external_small.yaml
python3 tests/trace_cli.py /home/smkgenesis/final_project/tiny-build/tiny-vllm-trace \
  examples/basic.yaml
```

For a live GPU run, add `--live-executable <tiny-vllm-live>` and
`--protocol-log <file>` to the existing `run_semantic_experiment.py` command;
the committed result files are exact examples.

## Size and dependency accounting

Relative to reviewed Step 04, the separate PLAN/RESULT correction commit adds
37 net production lines (`core.hpp`/`core.cpp`) and 11 net test lines. The live
connection commit adds 288 net production/build lines (148-line C++ entry
point, 104-line Python transport, and narrow observer/runner/session changes),
90 net test lines, and 160 documentation/report lines. The committed
machine-readable experimental artifacts total about 100 KiB. The only runtime
dependencies are the existing yaml-cpp and Python standard library.

`tests/live_cli.py` covers normal lifecycle, malformed input, RESULT before
BACKEND_DONE, wrong/duplicate iteration, missing RESULT before PLAN, close with
active ownership, and TraceBackend timeout. `test_live_transport.py` covers
unexpected subprocess termination. `external_session.cpp` covers terminal
failed-session reuse, prompt-boundary stability, ownership conflict, same
session reuse, and timeout.

## Gates

| Gate | Status |
| --- | --- |
| G1 PLAN/RESULT split | PASS |
| G2 failed session cannot continue | PASS |
| G3 one persistent C++ subprocess | PASS |
| G4 PLAN before native model execution | PASS |
| G5 backend completion per iteration | PASS |
| G6 RESULT after backend completion | PASS |
| G7 live E1 analytical equivalence | PASS |
| G8 live E2/E3 | PASS |
| G9 deterministic output transparency | PASS |
| G10 protocol failure handling | PASS |
| G11 regressions preserved | PASS |
| G12 minimal dependencies/abstractions | PASS |
| G13 GitHub review submission | pending commit/push/PR |

## Scope and remaining blockers

There is no IPC network/shared-memory path, no custom online scheduler, no
physical GPU DRAM reconstruction, and no RTL claim. Catch2 and Verilator remain
blocked by the previously recorded missing user-local dependencies/administrator
package access. The NCCL teardown warning emitted by vLLM after each in-process
experiment is an environment/runtime warning; all requested process results and
logs completed successfully.
