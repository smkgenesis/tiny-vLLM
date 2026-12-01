# STEP 04 — Online tiny-vLLM Execution Engine

## Result

The trace executable now accepts `--external-plans FILE`. Its plan source is
external, but every memory request still flows through the existing internal
`StepPlan`, `AccessCursor`, `TransactionDriver`, `Backend`, and completion
barrier. Standalone `run()` is unchanged in behaviour and still uses the same
cursor and driver. No scheduler, KV allocator, JSON library, IPC layer, or
third-party dependency was added.

The public external interface is `ExternalSession::execute_iteration()`,
`ExternalPlan`, and `ExternalCompletion`. `ExternalSession` retains one
`TransactionDriver`, backend reference, transaction ID sequence, cumulative
`Stats`, computed-token frontier, active block ownership ledger, and finished
request set. It accepts one serving iteration at a time and returns only after
its transactions complete. `run_external()` remains a thin recorded-plan
compatibility wrapper over that same session; it does not own a second engine.

`ExternalCompletion` is the RESULT-side contract: a completed request supplies
its exact released block table after that iteration's memory work completes.
The session then drops the request's validation ownership and rejects any
later work for its ID. It does not predict output lengths, allocate blocks, or
infer request completion. An external plan carries iteration, stable request
ID, prompt boundary, token range, and sparse abstract block table. It does not
carry generated token IDs, future arrivals, output lengths, or a host array
indexed by block ID.

## Step 03 corrections

Commit `656c0c5e84f680bc3298bc5df6fdc411ff40ab7d` restricts the observer to
the verified `cache_dtype=auto`/BF16 two-byte case and rejects other cache
dtypes. The validator now enforces exactly PLAN → BEGIN → COMPLETE → RESULT,
including duplicate BEGIN/COMPLETE rejection, duplicated/negative block-ID
rejection, terminal-count checks, release consistency, and active mapping
stability. Its 13 synthetic checks and a fresh GPU E1 observation passed.

## Recorded-plan experiments

`convert_recorded_plans.py` converts the committed Step 03 NDJSON PLAN records
to the small YAML input; it uses only Python's standard library. Its geometry
configuration no longer includes a fake standalone request: common geometry
validation is separate from standalone workload validation. The separate
`analytical_oracle.py` independently computes the specified logical bytes.

| Record | Computed tokens | Write bytes | Decode read bytes | C++ result |
| --- | ---: | ---: | ---: | --- |
| E1 single | 8 | 98,304 | 368,640 | PASS |
| E2 chunked | 83 | 1,019,904 | 2,027,520 | PASS |
| E3 multi | 39 | 479,232 | 2,027,520 | PASS |
| E4 boundary | 54 | 663,552 | 1,413,120 | PASS |

E1 uses 24 layers, 2 KV heads, head dimension 64, and BF16: 12,288 logical KV
bytes per token. The C++ total is therefore 466,944 bytes, exactly matching
the independent oracle. Prefill ranges generate writes only; one-token decode
ranges generate writes plus scans through `end`. Mixed ranges and multi-token
decode fail explicitly.

## Validation

`tests/external_cli.py` compares the standalone basic workload against the
equivalent external plan. It matches read/write bytes, transaction count,
completed transaction phase/layer/address/size/direction sequence, backend
cycles, and serving steps. It also checks invalid range, insufficient table,
duplicate block, and mixed-range failures. The original `tests/trace_cli.py`
still passes with 4 steps, 18 transactions, 56 write bytes, and 104 read
bytes.

Sparse vLLM block IDs are consumed directly in address arithmetic and never
used as host allocation indices. Within one session active mappings must be
prefix-stable and a block may have only one active request owner. The focused
`tiny-vllm-external-session-smoke` test makes three separate
`execute_iteration()` calls, completes A with an explicit `{A, [0]}` release,
then schedules B using block 0 in the same session. It verifies cumulative
monotonic transaction IDs, equal A/B abstract addresses for block 0, ownership
conflict rejection, finished/progression rejection, and external-path backend
timeout rejection. Actual E4 allocator reuse remains not observed.

## Gates

| Gate | Status |
| --- | --- |
| G1 remaining observer/validator corrections | PASS |
| G2 shared external execution machinery | PASS |
| G3 persistent backend, counters and transaction IDs across iteration calls | PASS |
| G4 E1 analytical totals | PASS |
| G5 E2/E3 recorded plans | PASS |
| G6 block boundary and same-session synthetic release/reuse | PASS — actual vLLM allocator reuse remains unobserved |
| G7 standalone equivalence | PASS |
| G8 available trace regression | PASS |
| G9 invalid input, ownership/progression and external completion timeout failure | PASS |
| G10 no duplicate scheduler/allocator/generator | PASS |
| G11 minimal dependencies | PASS |
| G12 GitHub submission | pending correction commit/push |

Catch2 and Verilator remain BLOCKED by the previously recorded missing user-local
dependencies/administrator package access. No RTL result is claimed.
