# Codebase Freeze

## Frozen production

- Original thought-experiment baseline:
  `96776f6d0d7763e10bf83fe7cec360192b00aa36`
- Approved frozen production candidate:
  `47882e982b8b23b648b3bb9c8c43ced1f35d0293`
- Final pre-freeze raw-evidence revision:
  `881b46d4fdd6368addbd5c60d541e45231909b0e`

The production-path diff from the approved candidate through the final evidence
revision is empty for `include/`, `src/`, `adapters/`, `rtl/`, and
`CMakeLists.txt`.  The final campaign adds no production LOC.  It adds tracked
experiment evidence, scripts, and documentation only.

## Supported domain

Decoder-only, single-GPU, in-process V1 vLLM serving; synchronous native
scheduling; one BF16 KV-cache group; no prefix caching, speculation,
preemption, multi-GPU execution, physical GPU-memory interception, or FPGA
execution.  The backend workload is a logical KV access abstraction; prefill
reads are intentionally excluded.

## Final evidence envelope

- Nine actual BF16 checkpoint executions from 0.5B through 32B.
- Fresh joined Trace evidence for Qwen2.5-14B and Qwen2.5-32B.
- Largest observed prompt: 8,193 token IDs.
- Largest observed generated length: 256 tokens.
- Largest validated active concurrency: 16 requests.
- RTL: existing single/split R/W, outstanding 1–32, transaction sizes
  64–4,096 bytes, queue-depth, and workload-composition records.
- Regression at final evidence revision: CTest 22/22 PASS; retained-evidence
  contracts C01–C07 and 14 verifier-mutation checks PASS.

## Deferred work

No claim is made about physical GPU DRAM fidelity, calibrated hardware timing,
or the minimum sufficient transaction dependency model.  The stronger ordering
in the workload cursor/driver can affect modeled memory-level parallelism; see
`final_project/results/final-study/BOTTLENECK_ATTRIBUTION.md`.

Future work may investigate alternative dependency representations, native
resource-policy equivalence, physical memory validation, and hardware
design-selection fidelity.  None is implemented in this freeze.

## Reproduction

Use the commands in [the research findings](docs/research-findings.md) and the
per-experiment scripts under `final_project/`.  Do not treat model weights,
environment-local absolute paths, or retained logs as portable binaries.
