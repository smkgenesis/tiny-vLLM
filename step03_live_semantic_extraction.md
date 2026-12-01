# STEP 03 — Live Semantic Extraction

## Scope and environment

The implementation is a runtime observer for pinned vLLM
`f0457fcf261115a926b1b7525cb9b965055908e2`, exercised on GB10 with
Qwen/Qwen2.5-0.5B-Instruct local revision
`7ae557604adf67be50417f59c2c2f167def9a775`. It forces V1 in-process mode,
BF16, eager execution, TP=1, prefix caching off, speculative decoding off,
and asynchronous scheduling off. The observed attention backend was
FlashAttention 2. No vLLM source file was modified.

## Implementation

`final_project/semantic_adapter.py` wraps the existing `Scheduler.schedule`,
`model_executor.execute_model`, `Scheduler.update_from_output`, and the
authoritative KV-cache-manager `free` method. It emits one SESSION record and
the PLAN/RESULT contract in NDJSON. `MODEL_EXECUTE_COMPLETE` is placed at
`update_from_output` entry, which follows `future.result()` in the pinned
`EngineCore.step`; it is a host completion observation, not a GPU timing
measurement. No model weights, numerical KV tensors, or hidden states are
read or copied.

The adapter uses SchedulerOutput's immutable per-request pre-schedule counts,
not a copied scheduler or allocator. This is the only new production
abstraction; it uses Python's standard library exclusively.

## Results

All logs are in `final_project/results/` and validate with
`validate_semantics.py`.

| Experiment | Observation | Result |
| --- | --- | --- |
| E1 single | prefill output plus five decode iterations, then release | PASS |
| E2 chunked prefill | ranges [0,32), [32,64), [64,81) | PASS |
| E3 multi | two distinct request IDs; short request releases first | PASS |
| E4 boundary/lifecycle | 16-token blocks; [0,29) used blocks 1,2 and was released | PASS |
| E4 reuse | subsequent [0,21) received blocks 3,4 after 1,2 release | NOT OBSERVED (honest) |
| E5 transparency | baseline and observed IDs `[264,6233,1992,13,1084,374]`, finish `length` | PASS |

The strengthened validator's thirteen synthetic cases pass. They include the
previous normal/missing-result/range/finished-request cases plus a cumulative
generated count of 100, reordered execution events, duplicate block ownership,
incorrect release, mismatched request identity, and duplicate SESSION.

## Independent-review corrections

The SESSION record now separates `kv_cache_dtype_config: "auto"` from the
runtime effective `kv_cache_dtype: "bfloat16"` and records
`kv_element_bytes: 2`, read from the pinned runtime model dtype rather than a
model-specific literal. It also records the local checkpoint revision.

The observer now rejects non-Inproc, async, prefix-cache, speculative,
encoder-decoder, or non-single-group configurations. It rejects shared KV
blocks and release outside the current supported iteration. Its free hook
captures terminal computed/generated counts before the authoritative removal;
RESULT labels every count as direct request state or `free_hook` state.

The validator now checks stream order, all four per-iteration event types,
request identity correspondence, frontiers, exact cumulative token arithmetic,
block ownership/coverage/release, completion, and end-of-stream leaks.
It additionally enforces the exact PLAN → BEGIN → COMPLETE → RESULT phase
order, including duplicate BEGIN/COMPLETE rejection, and rejects duplicated or
negative block IDs, terminal-state inconsistencies, and changed active tables.
The observer explicitly limits this prototype to `cache_dtype=auto` with a
BF16 two-byte model dtype; other KV-cache dtypes fail rather than being
misreported.

## STEP 02 corrections and unresolved dependency work

The checked-in driver now forces `VLLM_ENABLE_V1_MULTIPROCESSING=0` before
vLLM import. The recorded same-config, greedy, eight-token plain and
2.000542456-second-paused runs match exactly and both finish by `length`.
This establishes controlled in-process loop equivalence, but it is not a
comparison to the high-level `LLM.generate` interface; that interface did not
provide an identical proven configuration in the audited setup. G2 is thus
PARTIAL rather than overclaimed PASS.

RTL remains BLOCKED: the available Verilator source build stopped at missing
`help2man`, and system package installation requires unavailable administrator
authorization. Catch2 is likewise absent and apt cannot acquire the package
database lock as an unprivileged user. Neither issue changes trace or GPU
metadata results.

## Gates

| Gate | Status |
| --- | --- |
| G1 STEP 02 GitHub review submission | BLOCKED — local commits exist; configured `gh` token is invalid |
| G2 controlled native output equivalence | PARTIAL |
| G3 actual GPU instrumented inference | PASS |
| G4 PLAN/RESULT pairing | PASS |
| G5 single request | PASS |
| G6 chunked prefill | PASS |
| G7 multiple requests | PASS |
| G8 KV boundary/lifecycle | PASS — reuse not observed |
| G9 instrumentation transparency | PASS |
| G10 validator tests | PASS (7/7) |
| G11 minimal implementation/dependencies | PASS |
| G12 STEP 03 GitHub review submission | BLOCKED — authentication |

## Git review state

`model-in-the-loop` remains at the reference commit. The local Step 02 branch
is `mitl/step-02` at `3059615bf33a2b9565258de2b005823a30ad2dee`; its prior
commit is `b279d8a58eaab7f74213038d5703eed33684dfd6`. The local Step 03 branch
is `mitl/step-03` at the commit recorded with this report. A push was attempted
and failed with `could not read Username`; `gh auth status` reports that the
configured `smkgenesis` token is invalid. Therefore neither branch has a PR
URL yet, and no merge was attempted. Re-authentication is the only missing
authority for the requested `mitl/step-02 → model-in-the-loop` and
`mitl/step-03 → mitl/step-02` review submissions.

## Reproduction

Use the host-context virtual environment, set `MODEL` to the local Qwen
snapshot path, then run:

```bash
for ITEM in single:e1_single chunked:e2_chunked multi:e3_multi boundary:e4_boundary transparency:e5_transparency; do
  CASE=${ITEM%%:*}; NAME=${ITEM##*:}
  <vllm-venv>/bin/python tiny-vLLM/final_project/run_semantic_experiment.py \
    --model "$MODEL" --case "$CASE" \
    --log tiny-vLLM/final_project/results/$NAME.ndjson \
    --summary tiny-vLLM/final_project/results/$NAME.json \
    --vllm-revision f0457fcf261115a926b1b7525cb9b965055908e2
done
cd tiny-vLLM/final_project && python3 -m unittest -v test_semantics.py
```

Validate each resulting log with `python3 validate_semantics.py <log>`.

## Size accounting

Step 03 now contains 400 production Python lines (observer, runner, validator)
and 63 test lines. The independent-review correction adds 127 production and
13 test lines, solely for explicit guards, terminal-state provenance, and the
validation ledger. The schema plus report contain 174 documentation/report
lines. The five JSON/NDJSON result pairs remain small reproducibility
artifacts.
They are retained as small reproducibility artifacts; no build products,
models, virtual environments, third-party sources, or large raw logs are
tracked.

No files were deleted. New source: the observer, runner, validator, and seven
unit-test cases. New dependencies: none. Result artifacts are small NDJSON and
JSON summaries only. The design follows Occam's Razor by observing the four
native boundaries instead of creating a scheduler, cache allocator, C++
service, IPC protocol, or vLLM patch.
