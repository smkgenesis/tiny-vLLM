# STEP 04 — Online tiny-vLLM Execution Engine

## Result

The trace executable now accepts `--external-plans FILE`. Its plan source is
external, but every memory request still flows through the existing internal
`StepPlan`, `AccessCursor`, `TransactionDriver`, `Backend`, and completion
barrier. Standalone `run()` is unchanged in behaviour and still uses the same
cursor and driver. No scheduler, KV allocator, JSON library, IPC layer, or
third-party dependency was added.

The narrow public interface is `ExternalPlan`, `load_external_plans()`, and
`run_external()`. An external plan carries iteration, stable request ID,
prompt boundary, token range, and sparse abstract block table. It does not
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
to the small YAML input; it uses only Python's standard library. The separate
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
used as host allocation indices. Within one external sequence active mappings
must be prefix-stable. A synthetic reuse is represented by separate completed
external sequences reusing the same abstract block ID; this preserves the same
logical address without claiming a vLLM allocator observation. Actual E4
reuse remains not observed.

## Gates

| Gate | Status |
| --- | --- |
| G1 remaining observer/validator corrections | PASS |
| G2 shared external execution machinery | PASS |
| G3 persistent backend across iterations | PASS |
| G4 E1 analytical totals | PASS |
| G5 E2/E3 recorded plans | PASS |
| G6 block boundary and synthetic address reuse | PARTIAL — actual allocator reuse not observed |
| G7 standalone equivalence | PASS |
| G8 available trace regression | PASS |
| G9 invalid input/completion failure | PASS (plus prior backend timeout test) |
| G10 no duplicate scheduler/allocator/generator | PASS |
| G11 minimal dependencies | PASS |
| G12 GitHub submission | pending push/PR |

Catch2 and Verilator remain BLOCKED by the previously recorded missing user-local
dependencies/administrator package access. No RTL result is claimed.
