# STEP 07 — Semantic Validation

## Scope

Validation target: fidelity to the defined tiny-vLLM serving-level logical KV
workload abstraction, **not** physical GPU DRAM traffic. All model runs use
local `Qwen/Qwen2.5-0.5B-Instruct` revision
`7ae557604adf67be50417f59c2c2f167def9a775`, BF16/cache `auto`, pinned vLLM
`f0457fcf261115a926b1b7525cb9b965055908e2`, in-process V1, eager, no prefix
caching, no speculative decoding, and no async scheduling.

## Transport corrections

- `_receive()` now accumulates raw stdout with `os.read` under one absolute
  deadline until a full newline-terminated NDJSON record exists. A subprocess
  that emits only a partial JSON response is a negative test.
- The transport explicitly enforces `NEW → READY → PLAN_SENT → BACKEND_DONE →
  READY`; a second PLAN before COMMITTED, bad counters, malformed responses,
  and any error terminally fail the transport.
- Successful `BACKEND_DONE` requires non-negative integer counters satisfying
  `generated = accepted = completed = transactions` and zero outstanding.
- Shared cleanup preserves the original failure while terminating/reaping the
  child. Normal close still requires CLOSED and exit status zero.
- Python `time.monotonic_ns()` reports `clock_gettime(CLOCK_MONOTONIC)` on this
  host; C++ now calls `clock_gettime(CLOCK_MONOTONIC)` directly. These
  timestamps share a Linux host clock domain, but are not GPU-kernel timings.

## Validation matrix

`final_project/results/step07_validation_summary.json` is the machine-readable
seven-row summary. All rows passed semantic lifecycle, completion ordering,
analytical byte equality, and output-transparency checks.

| Workload | Requests / iterations | Generated tokens | Finish | Write / read bytes |
| --- | ---: | ---: | --- | ---: |
| single Trace | 1 / 6 | 6 | length | 98,304 / 368,640 |
| chunked prefill Trace | 1 / 5 | 3 | length | 1,019,904 / 2,027,520 |
| multiple requests Trace | 2 / 6 | 8 | length / length | 479,232 / 2,027,520 |
| boundary + sequential admission Trace | 2 / 6 | 6 | length / length | 663,552 / 1,413,120 |
| actual EOS Trace | 1 / 5 | 5 | stop | 368,640 / 1,400,832 |
| transparency Trace | 1 / 6 | 6 | length | 98,304 / 368,640 |
| single RTL | 1 / 6 | 6 | length | 98,304 / 368,640 |

For the focused single and multiple-request records, existing C++ Sink events
were captured only for those runs. `validate_transactions.py` independently
derives addresses, transaction splitting, direction, layer, and byte coverage
from SESSION/PLAN geometry, then compares them against completed C++ events.
It passed 1,056/1,056 transactions for single request and 2,112/2,112 for the
multiple-request workload, including per-iteration/per-request byte coverage.

The actual EOS workload used a deterministic Qwen chat-formatted prompt. It
generated token IDs `[9707, 13, 14215, 13, 151645]` and finished with native
reason `stop`; it is not a fabricated terminal record. Length termination is
covered by the other six-token workloads.

The plain manually-driven native, observer-only, and joined Trace runs all
produced `[264, 6233, 1992, 13, 1084, 374]` with finish reason `length`. This
is deterministic-output transparency for this tested configuration, not a
claim about high-level API equivalence in general.

## Lifecycle and completion evidence

The validator checks authoritative PLAN/RESULT pairs, continuous computed and
generated frontiers, block-table coverage, unique ownership, release records,
and zero unreleased ownership at clean completion. Protocol summaries verify
PLAN before model execution, model completion before RESULT, BACKEND_DONE before
RESULT, COMMITTED after RESULT, and every following scheduler entry after the
preceding COMMITTED.

The earlier Step 06 timeout record remains a failure-control check: it has one
PLAN/model execution and ERROR, with no RESULT, COMMITTED, or next scheduler
entry. The system does not claim cancellation of numerical work already
started before that failure.

## Actual block reuse

**Not observed in native vLLM.** The boundary request used runtime blocks
`[1, 2]`; after release, the sequential second request received `[3, 4]`.
The existing same-session synthetic C++ reuse test remains PASS, but it is
reported separately and is not substituted for runtime reuse evidence.

## RTL recovery and live result

The user-local recovery used Verilator 5.020 already present in the workspace
and the `FlexLexer.h` shipped by pinned Flex 2.6.4 source. Configuring
Verilator with that header include path and building `verilator_exe` avoided
the optional `help2man` documentation target. Pinned Catch2 3.7.1 was built
and installed under `/home/smkgenesis/final_project/deps/prefix`.

With `VERILATOR_ROOT` set to the user-local source tree, the RTL CMake build
and all 21 CTest cases passed, including `rtl_cli`. A minimal
`tiny-vllm-live-rtl` executable reuses the same live protocol and
`ExternalSession`; it only selects the existing `RtlBackend`. Its Qwen E1 run
completed 1,056 logical transactions, emitted RTL handshake/cycle records,
matched Trace logical bytes, and produced the same token sequence. No FPGA
execution or physical GPU memory correspondence is claimed.

RTL live runs declare a bounded `rtl_pool_blocks` arena for the external sparse
block identity range; an out-of-range block is rejected by the existing RTL
backend. This is neither a second allocator nor an inference of GPU addresses.

## Reproduction

```bash
cmake --build /home/smkgenesis/final_project/tiny-build \
  --target tiny-vllm-live tiny-vllm-trace tiny-vllm-external-session-smoke --parallel 4
python3 -m unittest -v final_project/test_live_transport.py
python3 tests/live_cli.py /home/smkgenesis/final_project/tiny-build/tiny-vllm-live
python3 tests/trace_cli.py /home/smkgenesis/final_project/tiny-build/tiny-vllm-trace examples/basic.yaml
python3 tests/external_cli.py /home/smkgenesis/final_project/tiny-build/tiny-vllm-trace examples/basic.yaml examples/external_small.yaml
python3 final_project/validate_transactions.py \
  --semantic-log final_project/results/step07_multi.ndjson \
  --transaction-log final_project/results/step07_multi_transactions.ndjson
ctest --test-dir /home/smkgenesis/final_project/tiny-rtl-build --output-on-failure
```

The original trace reference remains 4 steps, 18 transactions, 56 write bytes,
and 104 read bytes.

## Gates

| Gate | Status |
| --- | --- |
| G1 complete-response IPC deadline | PASS |
| G2 strict transport lifecycle | PASS |
| G3 token progression validation | PASS — 7 workloads / 40 iterations / 9 requests |
| G4 KV lifecycle validation | PASS — native reuse separately unobserved |
| G5 per-iteration workload oracle | PASS |
| G6 per-request workload oracle | PASS — focused single and multi records |
| G7 focused transaction address validation | PASS — 3,168 completed transactions total |
| G8 completion dependency validation | PASS |
| G9 deterministic output transparency | PASS for tested greedy workload |
| G10 EOS and length termination coverage | PASS |
| G11 multiple-request and chunked-prefill coverage | PASS |
| G12 existing regressions preserved | PASS — Trace checks plus 21/21 RTL CTest |
| G13 minimal implementation/dependencies | PASS |
| G14 reproducible results on main | pending push |

RTL readiness: **PASS** for user-local Verilator build, standalone RTL tests,
and one live RTL E1 integration. FPGA readiness is not evaluated.

## Change accounting

Production delta is **+133/-45 lines** (transport correctness, optional focused
Sink logging, shared clock timestamps, and compile-time RTL live selection).
Test delta is **+24/-0 lines**; validation/orchestration scripts are **159
lines** and are separate from production. No serving feature, scheduler,
allocator, or transaction generator was added. The exact main commit is
recorded with the submission commit.
