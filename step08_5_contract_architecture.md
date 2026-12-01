# STEP 08.5 — Contract-Driven Architecture

Pre-refactoring reference: `995700e7ad6732e71ef191440e4a6ad514138164`.
The tree was clean on `main` before this change. Existing targets were
`tiny-vllm-trace`, `tiny-vllm-live`, external-session smoke, and the optional
RTL/AXI/target executables. The available pre-change RTL configuration had
21 CTest cases.

## Delivered boundaries

- `CONTRACT.md` defines C01–C07: domain, input/output, safety and progress,
  failure semantics, state owner, evidence, and non-guarantees.
- `types.hpp` supplies canonical semantic values: `ModelGeometry`,
  `DriverLimits`, `ExternalPlan`, `ExternalCompletion`, events, stats and the
  sink boundary. `Config` remains a compatibility/standalone configuration and
  projects geometry and driver limits explicitly.
- `workload.hpp/.cpp` now owns `ExecutionPlan`, lazy `AccessCursor`, address
  arithmetic and logical-token geometry. It has no vLLM, IPC, backend timing or
  RTL dependency.
- `driver.hpp/.cpp` owns transaction IDs, offered/in-flight state, accounting,
  backpressure, completion identity checking and timeout. It depends only on
  workload types and the existing `Backend` interface.
- `session.hpp` exposes the existing narrow lifecycle API; its `Impl` remains
  private, owns only validation shadow state, and never allocates vLLM blocks.
- `core.hpp` is now a compatibility façade so existing applications and YAML
  invocations retain their public include path.

The detailed dependency graph and state-ownership table are in
`docs/contract_architecture.md`.

## Independent verification

`python verification/verify.py --all` is the compact CPU-record verifier.
It calculates expected PLAN bytes independently and checks protocol order,
counter accounting, output evidence, timeout evidence and backend records. It
does not call production workload generation for expected answers. Its saved
result is `verification/step08_5_verification.json`.

Twelve named negative fixtures cover changed intervals, missing work, bad
coverage, duplicate/unknown completions, early release, mapping reorder,
ownership conflict, PLAN-before-COMMITTED, post-failure continuation,
fabricated transparency, and incomplete protocol data. Existing C++ and Python
fixtures remain the executable controlled-backend evidence for the driver and
lifecycle cases.

## Preservation results

- Standalone trace smoke after refactoring: 4 steps, 18 transactions, 56 write
  bytes, 104 read bytes.
- Full recovered RTL CTest: 21/21 PASS.
- Post-refactoring actual Qwen2.5-0.5B single-request Trace live run: PASS.
- Post-refactoring actual Qwen2.5-0.5B single-request Verilator RTL live run:
  PASS.

The live rechecks use the existing supported BF16 synchronous in-process
configuration. They preserve the logical workload contract; they are not a
claim about GPU physical DRAM traffic or FPGA timing.

## Complexity and limitations

Production C++ changed from one combined core translation unit to a thin
standalone/lifecycle core plus separate workload and driver translation units.
No external dependency, scheduler, allocator, transport process, or duplicate
transaction generator was added. The principal remaining coupling is that
`ExternalSession::Impl` remains implemented in `src/core.cpp`; it is already
private and independently exercised, but a future mechanical move to
`src/session.cpp` would improve file-level isolation without changing its
contract.

Python observer/coordinator/transport stay in their existing small files for
now; their behavioral roles and test seams are documented rather than expanded
into a framework. This respects the no-speculative-abstraction requirement.

## Gates

| Gate | Status |
| --- | --- |
| G1 contracts | PASS |
| G2 canonical types | PASS |
| G3 workload independently testable | PASS |
| G4 lifecycle independently testable | PASS |
| G5 driver independently testable | PASS |
| G6 backend substitution | PASS (Trace/RTL evidence) |
| G7 Python coordination seams | PARTIAL (documented and existing fake-transport tests; no file split) |
| G8 state ownership | PASS |
| G9 independent verifier | PASS |
| G10 negative violation detection | PASS |
| G11 standalone preservation | PASS |
| G12 live vLLM and RTL preservation | PASS |
| G13 regressions | PASS |
| G14 no excess abstractions/dependencies | PASS |
| G15 human-readable evidence | PASS |
| G16 reproducible main commit | pending commit |

No universal formal verification is claimed. Do not begin Step 09 until the
PARTIAL Python-boundary judgement and this commit receive review.
