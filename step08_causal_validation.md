# STEP 08 — Causal Validation

Date: 2026-12-01.  Baseline: `96776f6d0d7763e10bf83fe7cec360192b00aa36`.

## Scope and claim

This experiment validates a serving-level completion dependency, not physical GPU
DRAM traffic.  The vLLM engine remains the numerical executor and authoritative
scheduler; tiny-vLLM consumes CPU-side plans and controls admission of the next
native iteration through its completion and lifecycle acknowledgement.

All runs use the local `Qwen/Qwen2.5-0.5B-Instruct` snapshot
`7ae557604adf67be50417f59c2c2f167def9a775`, BF16, `cache_dtype=auto`, V1
in-process synchronous scheduling, greedy decoding, no prefix caching, no
speculative decoding, and one GPU.

## Step 07 accounting corrections

- `output_transparency` is now `PASS`, `FAIL`, or `NOT_TESTED`; a missing
  baseline is never counted as a pass.
- `summarize_validation.py` checks every iteration's independently-derived
  read/write bytes, transaction equality, protocol closure, lifecycle,
  completion order, and tested transparency.  It exits nonzero on any failure.
- Prompt accounting registers each request once on its first PLAN.  The prior
  boundary case is therefore 50 prompt tokens (29 + 21), rather than 29.
- Two focused raw transaction logs and SHA-256 values are retained for
  reproducibility:
  - `focused_single_transactions.ndjson`: `3967f0baa9b4d9d4f6fdac669107a50caec3a38bf181db559ec1a653c22b3eea`
  - `focused_multi_transactions.ndjson`: `6319747f0ce8c7a7d4fc788d616aa54fe9c8f5f95baa28c61e2e3bc57fdd2eae`
- RTL explicitly rejects a nonzero `backend_delay_ms`; controlled latency is a
  TraceBackend-only intervention.

## Modes

- **Native / observer-only:** manually driven vLLM, with no backend gating.
- **Non-gating replay:** observer-only PLAN/RESULT records are replayed into a
  delayed TraceBackend only after model execution ends.  It is deliberately
  non-concurrent and is not an online open-loop system.
- **Closed loop:** PLAN is submitted, numerical model execution proceeds,
  backend completion is awaited, RESULT is applied, COMMITTED is received, and
  only then may the next scheduler entry occur.

The native/observer transparency reference produced the same six token IDs
`[264, 6233, 1992, 13, 1084, 374]` and finish reason `length`.  The focused
native-versus-joined comparison also passed with that exact token sequence.

## Repeated controlled latency results

Five independent closed-loop runs were collected for each delay.  The table uses
25 steady-state decode samples per delay (five decode iterations per run); it
excludes prefill.  Times are host `CLOCK_MONOTONIC` observations, not GPU kernel
times.  The configured delay is per completed transaction.

| Delay / transaction | Median backend wall | Median post-model wait | Median scheduler-to-COMMITTED |
| --- | ---: | ---: | ---: |
| 0 ms | 0.051 ms | 0.043 ms | 8.809 ms |
| 1 ms | 202.551 ms | 194.931 ms | 203.278 ms |
| 5 ms | 1005.316 ms | 993.818 ms | 1005.987 ms |

Every successful repetition generated the same tokens, completed 1,056
transactions, and produced 98,304 logical write bytes plus 368,640 logical read
bytes.  In the joined mode on this host the model completed first in all 90
recorded iterations, including the zero-delay samples; this is reported rather
than reclassified as backend-first.  The retained serial-reference execution
provides an explicit backend-first ordering control.  Both paths preserve the
same logical workload.

The non-gating recorded replay at 5 ms/transaction took 5,652,511,202 ns for
six iterations, but began only after the observer-only model had already
finished.  It therefore cannot delay model progression, unlike the closed loop.

## Causal and failure evidence

- Each joined iteration records PLAN before model execution, waits for
  `BACKEND_DONE` after host-observed model completion, sends RESULT, receives
  COMMITTED, then admits the next scheduler entry.
- A Trace delay changes the completion barrier without changing token IDs,
  byte totals, or transaction counts.
- The RTL live run has 1,056 frontend accepts, 1,056 RTL request handshakes,
  1,056 completion handshakes, 5,280 simulated cycles, and final
  staging/inflight/queue counts of 0/0/0.  It matches the trace workload
  (98,304 write bytes, 368,640 read bytes, six iterations).
- With RTL `max_backend_cycles=1`, iteration 0 reports `ERROR` after model
  execution; it produces neither RESULT/COMMITTED nor scheduler entry 1.
  Numerical work already started is not claimed to be cancelled.

## Validation and regressions

- Focused independent address validation: single 1,056 transactions, multi
  2,112 transactions; both PASS.
- Strict semantic/protocol summary: focused single and multi both PASS.
- RTL CTest: 21/21 PASS.
- Python semantic and transport tests: 17/17 PASS.
- Original trace smoke: 4 serving steps, 18 transactions, 56 write bytes,
  104 read bytes.

## Reproduction

The committed raw inputs and summaries are under `final_project/results/step08/`.
The principal commands are:

```bash
python final_project/run_model_in_the_loop.py ... --case single \
  --live-executable /home/smkgenesis/final_project/tiny-build/tiny-vllm-live \
  --backend-delay-ms 0|1|5
python final_project/analyze_causal.py --run ... \
  --output final_project/results/step08/causal_trace_summary.json
python final_project/validate_transactions.py --semantic-log ... \
  --transaction-log ... --output ...
ctest --test-dir /home/smkgenesis/final_project/tiny-rtl-build --output-on-failure
```

## Implementation size

Production integration changes are 19 added and 2 removed lines: 3 C++ lines
reject unsupported RTL delay injection, and 16 added / 2 removed Python lines
record timing and correct transparency status.  Experiment/validation code adds
183 lines (`analyze_causal.py`, `run_non_gating_control.py`, and the strict
summary changes).  Documentation adds 131 lines.  No dependency or abstraction
was added: the non-gating runner merely reuses `LiveTransport`; the analysis
script reads the existing NDJSON records with the Python standard library.

## Gates

| Gate | Status |
| --- | --- |
| G1 accounting corrections | PASS |
| G2 backend-first and model-first evidence | PASS (serial reference / joined delay) |
| G3 controlled delay effect | PASS |
| G4 non-gating comparison, qualified | PASS |
| G5 five repetitions and variation | PASS |
| G6 logical workload consistency | PASS |
| G7 deterministic output consistency | PASS |
| G8 failure blocks later scheduling | PASS |
| G9 RTL completion dependency | PASS |
| G10 Trace and RTL regressions | PASS |
| G11 minimal implementation/dependencies | PASS (standard library only) |
| G12 reproducible committed records | PASS |

RTL readiness: PASS for Verilator simulation; this is not FPGA execution.
Actual vLLM allocator block reuse remains not observed in these Step 08 runs.
