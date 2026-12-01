# Step 11 — Empirical Abstraction Fidelity Case Study and Freeze Preparation

## Decision

The production architecture was not expanded.  Step 11 adds only thin
experiment/summary scripts and reproducible evidence.  The original
thought-experiment baseline is `96776f6d0d7763e10bf83fe7cec360192b00aa36`; the
pre-Step-11 production candidate is
`47882e982b8b23b648b3bb9c8c43ced1f35d0293`.

This is a serving-abstraction case study.  vLLM is authoritative for observed
serving behavior.  The resulting reads/writes are logical KV workload values,
not observed GPU DRAM transactions.

## Paths and comparison discipline

| Path | Role | Inputs it may use |
| --- | --- | --- |
| A: original standalone | Independent prediction | Request lengths, logical arrivals, geometry, explicit simulator limits.  Never native PLANs or block IDs. |
| B: native observer | Serving reference | Actual vLLM scheduler and lifecycle state, no backend gating. |
| C: joined Model-in-the-Loop | Execution-derived workload | Actual PLAN/RESULT with Trace or RTL completion feedback. |

Where native output length is supplied to Path A, the comparison is labelled
**conditional on observed lengths**.  It therefore tests scheduling, logical
allocation, and workload consequences—not numerical token/EOS prediction.

## Step 11-A readiness

- Original baseline was built in detached source at the baseline SHA.
- Original standalone basic smoke: **4 steps, 18 transactions, 56 write B,
  104 read B**.
- Fresh Qwen2.5-0.5B native/observer and joined-Trace runs both completed with
  identical deterministic tokens and finish reason (`stop`).
- Final current-source regression: CTest **22/22**; Python semantic,
  transport, and coordinator tests **21/21**; retained-evidence contract
  verifier **PASS** with all C01–C07 and 14 mutation checks.

The first Python invocation used the wrong working directory and failed only
to import `validate_semantics`; it was rerun from `final_project` and passed.

## Step 11-B independent fidelity

The compact, machine-readable comparison is
[`final_project/results/step11/summary.json`](final_project/results/step11/summary.json).
All 15 retained/fresh conditional comparison entries have exact scheduled
token intervals, iteration count, logical writes, and logical decode reads.

| Condition | Evidence | Result |
| --- | --- | --- |
| Single request | B01 | exact schedule and traffic match |
| Chunked prefill / restricted 32-token budget | B02 | exact match |
| KV block boundary | B03 | exact match |
| Two concurrent requests | B04–B06 | exact match; reservation differs |
| Sequential release/reuse | B10 | exact match in serving/workload metrics |
| Staggered admission | fresh B07 | 18 matched plan entries; second arrival at native step 2 |
| 64-token context / 32-token generation | fresh C06 | 32 matched plan entries |
| Fresh joined Trace | fresh B11 | 25 matched plan entries; semantic validator PASS |

The substantive discrepancy is capacity accounting, not traffic scheduling:
in the concurrent case native and standalone allocated peaks are both
589,824 B, while standalone whole-request reservation peaks at 786,432 B.
Native vLLM has no exposed equivalent reservation quantity in this observer,
so no claim of equality is made for reservation.

## Step 11-C multi-scale evidence

Five previously executed checkpoints spanning Qwen2.5 and Llama 3.2 are
rechecked with independent baseline replay under the same conditional rule.

| Checkpoint | Layers | KV heads | Head dim | logical KV B/token | write B | decode-read B | schedule match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen2.5-0.5B | 24 | 2 | 64 | 12,288 | 98,304 | 368,640 | exact |
| Qwen2.5-1.5B | 28 | 2 | 128 | 28,672 | 229,376 | 860,160 | exact |
| Qwen2.5-3B | 36 | 2 | 128 | 36,864 | 294,912 | 1,105,920 | exact |
| Llama-3.2-1B | 16 | 8 | 64 | 32,768 | 294,912 | 1,146,880 | exact |
| Llama-3.2-3B | 28 | 8 | 128 | 114,688 | 1,032,192 | 4,014,080 | exact |

The result supports geometry-aware workload accounting: parameter count alone
does not determine KV workload.  It does **not** claim physical traffic
scaling.  Retained Step 09 evidence also includes live RTL executions for
Qwen2.5-0.5B and Llama-3.2-1B; their logical workload contracts and clean
closure were PASS.

## Unsupported or deliberately bounded cases

- Native `max_num_seqs` is fixed to two in the verified configuration;
  4/8-way concurrency is **UNSUPPORTED**, not inferred.
- An equivalent native KV-capacity-pressure knob is unavailable in this
  runner; B09 is **NOT EVALUATED**.
- 1024-token context is outside the configured 256-token model limit.
- Prefix caching, speculation, preemption, multi-GPU serving, physical GPU
  memory reconstruction, and calibrated timing are outside scope.

## Step 11-D feedback

The actionable classifications are in [DESIGN_FEEDBACK.md](DESIGN_FEEDBACK.md).
The main outcome is to retain token progression, chunking, and progressive
allocation, while refining the report-level separation of reserved, allocated,
and valid KV occupancy.  No refinement is implemented in this step.

## Artifacts and reproduction

Main evidence: `final_project/results/step11/`.

```bash
# build original baseline in detached source
cmake -S /tmp/tiny-vllm-step11-baseline -B /tmp/tiny-vllm-step11-build -G Ninja \
  -DCMAKE_MAKE_PROGRAM=/home/smkgenesis/nvidia-workbench/temporal-adaptive-precision-scheduling/.venv/bin/ninja \
  -DCMAKE_PREFIX_PATH=/home/smkgenesis/final_project/deps/prefix
cmake --build /tmp/tiny-vllm-step11-build --target tiny-vllm-trace --parallel 4

# regenerate a conditional comparison
python3 final_project/step11_fidelity.py --baseline-executable /tmp/tiny-vllm-step11-build/tiny-vllm-trace \
  --output final_project/results/step11/fidelity --case B01_single \
  final_project/results/step08_5_final/single.ndjson 256

# final regression gate
cmake --build /home/smkgenesis/final_project/tiny-rtl-build --parallel 4
ctest --test-dir /home/smkgenesis/final_project/tiny-rtl-build --output-on-failure
(cd final_project && /home/smkgenesis/nvidia-workbench/temporal-adaptive-precision-scheduling/.venv/bin/python -m unittest test_semantics test_live_transport test_coordinator)
/home/smkgenesis/nvidia-workbench/temporal-adaptive-precision-scheduling/.venv/bin/python verification/verify.py --all
```

Environment evidence records vLLM `f0457fcf261115a926b1b7525cb9b965055908e2`.
Checkpoint revisions are retained in `step09/summary.json` and Step 11
summary.  Regenerated large baseline transaction CSVs are intentionally not
committed; conditional YAML configs, event streams, summaries, and comparison
JSONs are retained, while focused transaction records remain in prior Step 08
evidence.

## Completion gates

| Gate | Status | Evidence |
| --- | --- | --- |
| G01 baseline preserved | PASS | detached baseline smoke |
| G02 independent simulation/native observation | PASS | A/B/C paths and retained records |
| G03 matched conditions documented | PASS | conditional comparison configs |
| G04 small case study | PASS | B01–B08/B10 supported subset |
| G05 multi-model comparison | PASS | 5 checkpoints, 2 families |
| G06 context/generation scale | PARTIAL | 3–64 token contexts and 6–32 generated tokens; not 1024/64 generation |
| G07 concurrency/mixed workloads | PARTIAL | 1–2 active requests; >2 unsupported |
| G08 logical workload differences analyzed | PASS | geometry and reservation analyses |
| G09 representative RTL observations | PASS | retained Qwen0.5/Llama1 RTL evidence |
| G10 design feedback | PASS | DESIGN_FEEDBACK.md |
| G11 regression/verification | PASS | 22 CTest, 21 Python, C01–C07 + 14 mutations |
| G12 reproducible artifacts on main | PASS | this Step 11 artifact set |

## Freeze recommendation

**Ready for supervisor evidence review and codebase freeze.**  The production
implementation stayed unchanged.  The only additions are 297 lines of
experiment/summary Python (no external dependencies), 43 lines of design
feedback, 154 lines of report, and compact results.
No new production LOC or dependencies were introduced.
