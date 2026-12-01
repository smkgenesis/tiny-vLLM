# STEP 06 — Completion Feedback Loop

## Scope and workflow

All prior course-project history was fast-forwarded into `main` from Step 05
without rewriting commits.  The original tiny-vLLM baseline remains
`96776f6d0d7763e10bf83fe7cec360192b00aa36`; the predecessor reviewed Step 05
commit is `f74905798658291bd4623e31b2345d6af675d3ee`.

Step 06 implementation commits on `main` are
`b720e9390eaba4bd614d7ce263cc0764ecc0cebd` (lifecycle hardening) and
`999d6797f8fe9b635ce5ff45830c3a77706d54c8` (completion join and records).

This step keeps one Python vLLM driver, one persistent `tiny-vllm-live`
subprocess, the existing `ExternalSession`, `TransactionDriver`, and
TraceBackend.  It adds no dependency, scheduler, allocator, tensor transfer,
or thread pool.

## Completion join

For iteration `k`, the observer now performs:

```
Scheduler.schedule -> submit PLAN -> model execute -> observe model complete
-> receive BACKEND_DONE -> scheduler update -> submit RESULT -> COMMITTED
```

The existing observer rejects another scheduler call while the previous RESULT
is outstanding.  Thus the next PLAN is admitted only after both host-observed
model completion and backend completion, followed by COMMITTED.  A `--serial-live`
option retains the Step 05 ordering as a reference mode.

The host timestamps prove protocol order only. They are not a claim of
hardware-kernel overlap.

## Transport and lifecycle corrections

- `LiveTransport` uses a Linux `selectors` deadline for every response and
  writes child stderr to a sidecar diagnostic file instead of an unread pipe.
- A successful close requires `CLOSED` plus a zero child exit code. Failure
  cleanup terminates/reaps the child while preserving the original error.
- `ExternalSession` rejects calls after `close()`, retains terminal failure
  behavior, and erases a completed request's computed frontier while retaining
  its finished identity.
- `BACKEND_DONE` reports generated, accepted, completed, transaction, byte,
  virtual-cycle, and zero-outstanding counters. The transport checks equality
  of generated/accepted/completed before accepting the response.

## Actual GB10 experiments

Model: local `Qwen/Qwen2.5-0.5B-Instruct`, revision
`7ae557604adf67be50417f59c2c2f167def9a775`; vLLM source revision
`f0457fcf261115a926b1b7525cb9b965055908e2`; BF16, `cache_dtype=auto`,
in-process V1, eager, prefix caching/speculation/async scheduling disabled,
TraceBackend.

| Record | Iterations | Write bytes | Read bytes | Total bytes | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| `join_e1_final` | 6 | 98,304 | 368,640 | 466,944 | PASS |
| `join_e5_chunked` | 5 | 1,019,904 | 2,027,520 | 3,047,424 | PASS |
| `join_e5_multi` | 6 | 479,232 | 2,027,520 | 2,506,752 | PASS |

Each successful protocol record has exactly matching PLAN, model-begin,
model-complete, BACKEND_DONE, RESULT, and COMMITTED events, followed by
CLOSED.  For every successful run, the next scheduler timestamp is after the
preceding COMMITTED timestamp.

E1 naturally demonstrated backend-first completion for all six iterations:
the C++ backend completion timestamps precede model completion.  `join_e3_delay5`
uses the test-only `DelayedTraceBackend` with a 5 ms availability delay for
each real TraceBackend completion. It demonstrated model-first completion in
all six iterations. Python then waited approximately 0.21 s, 0.91 s, 1.00 s,
1.00 s, 0.99 s, and 1.00 s respectively before BACKEND_DONE receipt. Virtual
backend cycles and E1's logical bytes remained unchanged.

The zero-delay and delayed runs produced the same greedy token IDs
`[264, 6233, 1992, 13, 1084, 374]` and finish reason `length`.

`join_e6_timeout` sets `max_backend_cycles=1`. The live subprocess reports a
backend timeout after iteration 0. Its semantic log contains only PLAN,
MODEL_EXECUTE_BEGIN, and MODEL_EXECUTE_COMPLETE; its protocol log has exactly
one SCHEDULER_ENTRY and an ERROR, with no RESULT, COMMITTED, or next schedule.
Already-started numerical work is not claimed to be cancelled.

## Validation and regression commands

```bash
cmake --build /home/smkgenesis/final_project/tiny-build \
  --target tiny-vllm-live tiny-vllm-trace tiny-vllm-external-session-smoke --parallel 4
/home/smkgenesis/final_project/tiny-build/tiny-vllm-external-session-smoke
python3 tests/live_cli.py /home/smkgenesis/final_project/tiny-build/tiny-vllm-live
python3 -m unittest -v final_project/test_live_transport.py
python3 tests/trace_cli.py /home/smkgenesis/final_project/tiny-build/tiny-vllm-trace examples/basic.yaml
python3 tests/external_cli.py /home/smkgenesis/final_project/tiny-build/tiny-vllm-trace \
  examples/basic.yaml examples/external_small.yaml
cd final_project && python3 -m unittest -v test_semantics.py
python3 final_project/validate_semantics.py final_project/results/join_e1_final.ndjson
python3 final_project/analytical_oracle.py --input final_project/results/join_e1_final.ndjson
```

All listed commands passed. The standalone trace check retained its reference
4 steps, 18 transactions, 56 write bytes, and 104 read bytes.

`run_model_in_the_loop.py` is the final runnable entry point; it is a minimal
wrapper around the one existing runner and accepts prompt, supported backend,
machine-readable logs, delay, and timeout controls.

## RTL and Catch2

RTL remains **BLOCKED**. A focused user-local Verilator build avoided the
previous `help2man` documentation target by invoking `make verilator_exe`, but
failed compiling Verilator itself because `FlexLexer.h` is absent. No system
package or simulator source was changed. Catch2 is likewise not available in
the configured user-local dependency prefix. TraceBackend validation continued
independently; no RTL execution is claimed.

## Gates

| Gate | Status |
| --- | --- |
| G1 single-main workflow | PASS |
| G2 bounded IPC and reliable shutdown | PASS |
| G3 joined model/backend execution | PASS |
| G4 no next iteration before join and COMMITTED | PASS |
| G5 backend-first ordering | PASS |
| G6 model-first ordering | PASS |
| G7 controlled delay effect | PASS |
| G8 deterministic output transparency | PASS |
| G9 analytical workload consistency | PASS |
| G10 failure prevents subsequent scheduling | PASS |
| G11 runnable final Python entry point | PASS |
| G12 existing available regressions | PASS |
| G13 minimal implementation/dependencies | PASS |
| G14 GitHub main submission | PASS |

## Source delta

Production delta from the Step 05 reviewed commit is **+247/-93 lines**:
`ExternalSession` lifecycle, C++ live timing/delay support, and the Python
transport/observer/runner plus a 7-line entry point. Test delta is **+16/-2
lines** (a deadline case and a post-close session check). Documentation is
kept separate. The only new abstraction is `DelayedTraceBackend`, a test-only
decorator that delays availability of genuine TraceBackend completions rather
than replacing memory transactions with sleep.
