# Frozen-System LLM Serving Memory Characterization

## Scope and revisions

This final case study uses the original thought-experiment baseline
`96776f6d0d7763e10bf83fe7cec360192b00aa36` and the frozen production
candidate `47882e982b8b23b648b3bb9c8c43ced1f35d0293`.  A source-path diff
from that candidate to the final experimental evidence revision found no
changes under `include/`, `src/`, `adapters/`, `rtl/`, or `CMakeLists.txt`.
The campaign therefore adds experiment runners, raw records, analyses, and
documentation only.

The scope is conventional decoder-only, single-GPU, synchronous vLLM V1
execution with one KV-cache group, BF16 KV cache, no prefix caching, no
speculation, and no preemption.  Logical traffic is a serving-derived model:
it is not physical GPU DRAM traffic.  In particular, modeled prefill reads are
intentionally omitted.

## Executed evidence

Nine BF16 checkpoints have native-execution evidence: Qwen2.5 0.5B, 1.5B,
3B, 7B, 14B, and 32B; Llama 3.2 1B and 3B; and Llama 3.1 8B.  The
supervisor-approved 70B/72B exclusions are not failures.

The fresh large-model joined-Trace runs are recorded in
`final_project/results/step11g/exp01_model_scaling/`.

| Model | KV geometry | Joined iterations | Transactions | Logical write/read bytes | Output transparency |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen2.5-14B | 48 layers, 8 KV heads, dim 128 | 8 | 60,672 | 26,738,688 / 183,042,048 | PASS |
| Qwen2.5-32B | 64 layers, 8 KV heads, dim 128 | 8 | 80,896 | 35,651,584 / 244,056,064 | PASS |

Both runs had eight matching `PLAN`/`BACKEND_DONE`/`RESULT`/`COMMITTED`
cycles, zero outstanding transactions at every completion barrier, and a
terminal `CLOSED`.  The joined and native runs produced the same eight token
IDs and `length` finish reason.  This validates the existing joined path for
these large checkpoints; it does not turn the short single-request workload
into evidence for every serving condition.

## Experimental findings

### Serving-derived workload

The context/generation evidence reaches 8,193 actual Qwen0.5 token IDs and
256 generated tokens.  The concurrency experiment reaches 16 simultaneous
requests, and the token-budget sweep covers 32 through 2,048.  These records
show that the same aggregate logical traffic can be distributed very
differently between prefill bursts and growing decode reads.  Under the stated
model, geometry controls KV bytes per computed token; parameter count alone
does not.

The selected 16-way memory record contains 34,272 completed logical
transactions.  Its derived address/reuse summaries are mean gap 256.85 pages,
mean page reuse distance 367.99 transactions, and a maximum R/W run length of
1,358 transactions.  These characterize the model's logical address space,
not physical pages, banks, or row-buffer locality.

### RTL sensitivity

The frozen standalone RTL sweep compares a single engine with existing split
read/write engines.  At fixed workload/configuration, split-engine completion
span reduction was 0% at concurrency 1, 27.12% at 2, 5.51% at 4, 2.63% at 8,
and 3.10% at 16.  With the selected mixed workload, raising the driver
outstanding limit from 1 to 8 increased split-engine reduction from 0% to
17.88%; it was 16.28% at 32.  Transaction size also matters: 64-byte segments
gave 1.62% reduction and 4,096-byte segments 17.88%.

The conclusion is conditional: extra R/W organization is useful only when the
frozen serving-derived workload and driver expose complementary ready work. It
is not an equal-area comparison or a physical accelerator-performance claim.

### Bottleneck provenance

The controlled fixed-population sweep holds total requests, lengths, geometry,
token budget, transaction size, and RTL configuration fixed while varying only
the active limit.  R/W overlap changes from 0 cycles at active=1 to 135,408 at
2, 137,764 at 4, then declines to 27,683 at 16; outstanding-limit waits rise
from 17,280 to 306,493.  A FIFO-depth sweep finds backend staging pressure
below depth 16, then a driver outstanding-limit bottleneck.

This is evidence about the composition of the frozen workload abstraction,
driver, and RTL—not a discovery that real LLM memory systems universally have
the same bottleneck.  `BOTTLENECK_ATTRIBUTION.md` records the layer-by-layer
provenance and threats to validity.

## Fidelity and design feedback

The original standalone comparison remains conditional on independently set
request descriptions, logical arrivals, and (where necessary) observed output
lengths; it never consumes native PLANs or block IDs.  It supports the tested
computed-token progression, chunked-prefill, progressive-allocation, and
matched small mixed-workload semantics.  It does not establish independent
native admission-policy prediction under arbitrary resource pressure.

`DESIGN_FEEDBACK.md` therefore retains token progression, chunking,
progressive allocation, and the logical write/decode-read model within this
domain; it refines reservation-versus-allocation reporting and the explicit
prefill-read omission; and it marks allocator reuse and native capacity
equivalence as INVESTIGATE.  Stronger AccessCursor phase ordering, single
offered-descriptor behavior, and global completion barriers are documented as
conservative modeling constraints that can distort modeled memory-level
parallelism.  Finding a minimum sufficient dependency representation is
future work, not a change in this frozen project.

## Verification and reproducibility

On the final evidence revision, current CTest ran **22/22 PASS** from
`/home/smkgenesis/final_project/tiny-rtl-build`.  The independent verifier ran
in evidence mode and reported C01–C07 PASS plus all 14 deliberate mutation
detections.  Evidence verification checks retained records; it is not a claim
that those historical GPU executions were rerun by the verifier.

Representative commands:

```bash
ctest --test-dir /home/smkgenesis/final_project/tiny-rtl-build --output-on-failure
/home/smkgenesis/nvidia-workbench/temporal-adaptive-precision-scheduling/.venv/bin/python verification/verify.py --all
python3 final_project/validate_semantics.py final_project/results/step11g/exp01_model_scaling/qwen32_joined_trace/semantic.ndjson
python3 final_project/step11g_analyze.py
```

Raw records, plot-ready data, figures, and sweep summaries reside in
`final_project/results/step11g/`.  The final artifact manifest is the tracked
repository tree plus this revision history; model weights and credentials are
not committed.

## Completion gate assessment

| Gate | Status | Basis |
| --- | --- | --- |
| G01–G03 reporting corrections, freeze, capability audit | PASS | frozen-source diff; retained capability/evidence records |
| G04–G05 model scaling and paired family coverage | PASS | nine native checkpoints; cross-family local evidence |
| G06 context/generation scaling | PASS | 8,193-token / 256-token Qwen0.5 records |
| G07 concurrency and batching | PASS | active limits through 16; mixed/staggered evidence |
| G08 serving-technique sensitivity | PASS | token-budget 32–2,048 and workload compositions |
| G09 memory-access characterization | PASS | selected raw transaction record, summaries, figures |
| G10 RTL sensitivity | PASS | single/split, concurrency, outstanding, transaction-size, and FIFO sweeps |
| G11 live completion | PASS | joined Trace/RTL retained evidence; fresh 14B/32B joined Trace |
| G12 independent standalone comparison extension | PARTIAL | robust conditional small-case comparison; not an unconstrained native-policy predictor |
| G13–G14 discrepancy analysis and design feedback | PASS | attribution report and `DESIGN_FEEDBACK.md` |
| G15 regression | PASS | current CTest 22/22; evidence verifier C01–C07 + 14 mutations |
| G16 reproducible evidence on main | PASS | committed records, scripts, figures, and reports |

The appropriate outcome is a codebase freeze for this experimental instrument,
not a claim of universal serving or physical-memory fidelity.
