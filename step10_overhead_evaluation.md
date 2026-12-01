# STEP 10 — Overhead Evaluation

Reference (frozen Step 09) commit: `fef1b01bb81416a71c7f1b3bdb96760de8f91478`.

## Scope and method

This step added no production execution feature.  `final_project/run_overhead_evaluation.py`
only reuses `make_engine`, `run`, `SemanticObserver`, and `LiveTransport`; it times the
existing paths after engine initialization.  Each mode used one warm-up request followed
by five measured requests in a fresh process, which prevents CUDA allocator residue from
one mode contaminating the next.  Host measurements use `CLOCK_MONOTONIC`; they are not
GPU kernel timings.

Modes are:

| Mode | Meaning |
| --- | --- |
| Native | Manually driven vLLM with no observer or backend. |
| Observer-only | vLLM plus semantic observation, without backend gating. |
| Joined Trace | Observer, persistent C++ TraceBackend subprocess, and completion barrier. |
| Joined RTL | Observer, persistent C++ Verilator RTL subprocess, and completion barrier. |

All runs used BF16, V1 in-process synchronous scheduling, eager execution, disabled
prefix caching/speculation, greedy sampling, and zero artificial backend delay.  Model
load/initialization is excluded.

## Principal repeated measurements

Five measured repetitions per entry; values are median host request duration.  Variation
is the full min--max range divided by the median.

| Model / workload | Native | Observer-only | Joined Trace | Joined RTL |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B / short, 12 tokens | 92.63 ms | 97.42 ms (+5.2%) | 91.45 ms (-1.3%) | 100.09 ms (+8.1%) |
| Qwen2.5-3B / short, 12 tokens | 468.67 ms | 546.34 ms (+16.6%) | 468.38 ms (-0.1%) | not measured |
| Llama-3.2-3B / short, 12 tokens | 458.62 ms | 517.22 ms (+12.8%) | 509.28 ms (+11.0%) | not measured |
| Llama-3.2-1B / short, 12 tokens | 199.12 ms | not measured | not measured | 195.31 ms (-1.9%) |

The corresponding observed ranges were 4.99--18.00% of each median.  Consequently the
small negative differences are measurement variation, not speedup claims.  The data do
show that the joined Trace path remained within the observed host variation for the two
Qwen principal measurements, while Llama-3.2-3B had an approximately 11% host-observed
joined cost in this configuration.

## Additional Qwen workload measurements

| Workload | Native | Observer-only | Joined Trace |
| --- | ---: | ---: | ---: |
| Instruction-following, 16 tokens | 113.78 ms | 112.09 ms (-1.5%) | 126.00 ms (+10.7%) |
| Longer-context, 16 tokens | 109.73 ms | 116.36 ms (+6.0%) | 125.74 ms (+14.6%) |

Again, negative observer-only deltas are not interpreted as speedups.  They demonstrate
the need to report repeated host-level variation rather than a single timing.

## Backend observations and correctness

Each compared Native/Observer/Trace/RTL result produced exactly matching token IDs and
finish reasons for its five paired repetitions.  The independently computed logical byte
totals from PLAN records match the accumulated `BACKEND_DONE` values.  Examples include:

| Backend run (six requests including warm-up) | Write bytes | Read bytes | Transactions | Simulated cycles |
| --- | ---: | ---: | ---: | ---: |
| Qwen 0.5B short Trace | 1,032,192 | 7,299,072 | 13,248 | 13,248 |
| Qwen 0.5B short RTL | 1,032,192 | 7,299,072 | 13,248 | 66,240 |
| Llama 1B short RTL | 2,949,120 | 21,626,880 | 35,328 | 176,640 |
| Llama 3B short Trace | 10,321,920 | 75,694,080 | 61,824 | 61,824 |

RTL backend wall time across six Qwen 0.5B requests was 50.77 ms, versus 4.58 ms for
Trace.  These values reflect host RTL simulation work and completion joining, not GPU
DRAM latency or FPGA performance.  `rtl_summary.csv` retains compact handshake/drain
evidence; large reproducible cycle and handshake CSVs were intentionally omitted.

## Validation and regression gate

- All new semantic logs: `validate_semantics.py` passed.
- Independent PLAN-byte oracle: matched every new Trace/RTL aggregate listed in
  `final_project/results/step10/summary.json`.
- RTL-enabled CTest: **22/22 passed**.
- Direct semantic/coordinator Python tests: **17/17 passed**.
- Independent verifier (`verification/verify.py --all`): **PASS**; retained C01--C07
  evidence, 14 negative mutations, current 22 CTests, and 8 verifier-run Python tests.

An initial direct Python invocation from the repository root failed to import local test
modules; the same tests were rerun from `final_project/` and passed.  This was an
invocation-path error, not a code regression.

## Artifacts and reproduction

Raw repetition records, semantic NDJSON, protocol NDJSON, and compact RTL summaries are
under `final_project/results/step10/`.  `summary.json` is the compact comparison table.

```bash
PY=/home/smkgenesis/nvidia-workbench/temporal-adaptive-precision-scheduling/.venv/bin/python
ROOT=/home/smkgenesis/tiny-vLLM
$PY "$ROOT/final_project/run_overhead_evaluation.py" \
  --model qwen_0_5b /path/to/Qwen2.5-0.5B-Instruct \
  --workload short 'The sky is' 12 --modes native observer trace \
  --trace-executable /home/smkgenesis/final_project/tiny-rtl-build/tiny-vllm-live \
  --output "$ROOT/final_project/results/step10/example" \
  --vllm-revision f0457fcf261115a926b1b7525cb9b965055908e2 \
  --warmup 1 --repetitions 5
python3 "$ROOT/final_project/summarize_overhead.py" \
  --root "$ROOT/final_project/results/step10" \
  --output "$ROOT/final_project/results/step10/summary.json"
```

## Limits

- This is a small, single-GPU, eager, synchronous configuration; it is not a throughput
  benchmark or a physical-memory performance model.
- The observed mode differences are not perfectly additive because execution paths and
  subprocess interaction differ.
- RTL was repeated for Qwen 0.5B and Llama 1B only; larger RTL runs were deliberately
  excluded to keep simulation tractable.
- Time-to-first-token is not reported because no extra GPU synchronization/callback was
  introduced merely for timing.

## Code accounting

Production C++/Python execution code changed: **0 lines**.  Added experiment code:
`run_overhead_evaluation.py` and `summarize_overhead.py` (224 Python lines total).
No dependencies or production abstractions were added.
