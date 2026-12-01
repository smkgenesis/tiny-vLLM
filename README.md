# tiny-vLLM

**A lightweight, serving-aware workload frontend for early-stage LLM accelerator RTL evaluation.**

Build your RTL. tiny-vLLM provides the serving workload.

If you currently test an accelerator with fixed or manually constructed memory requests, tiny-vLLM provides the serving context: prompt/output lengths, concurrent requests, prefill/decode dependencies, and paged KV-cache lifetime.

```text
Workload YAML
     ↓
Serving frontend — Scheduler + Paged KV
     ↓
Memory requests
     ↓
Backend adapter → Your RTL
     ↑                │
     └── completion ──┘ → frontend progress
```

**tiny-vLLM is not an inference engine.** It does not execute Transformer kernels or predict GPU latency. It generates memory requests from simplified serving semantics and drives RTL through actual acceptance and completion events.

## Why tiny-vLLM?

You should not need to write an LLM scheduler and KV allocator to exercise a memory-facing RTL block. The frontend handles these tasks, holds requests through backpressure, and waits for completion before dependent reads, step commits, or KV release.

RTL timing changes submission and completion timing. Logical arrival steps and scheduling policy remain fixed; this is not a model of wall-clock arrivals or adaptive serving.

## Live vLLM integration

The optional Model-in-the-Loop path observes native vLLM V1 serving plans,
sends each plan to one persistent C++ process, and joins numerical-model and
logical-backend completion before lifecycle commit.  It supports the documented
single-GPU decoder-only BF16 KV-cache domain; it does not transfer KV tensors
or measure physical GPU DRAM traffic.  See the
[integration guide](final_project/README.md) and [research findings](docs/research-findings.md).

## Quick start

Use Ubuntu 24.04 or WSL2 Ubuntu. Install the [build dependencies](docs/installation.md) first. The preset uses an ASCII build path under `$HOME/.cache`.

**1. Get and build:**

```bash
git clone https://github.com/smkgenesis/tiny-vLLM.git
cd tiny-vLLM
cmake --preset release
cmake --build --preset release
```

**2. Run a reference target:**

```bash
"$HOME/.cache/tiny-vllm/release/tiny-vllm-rtl" \
  --config examples/basic.yaml --rtl-config examples/rtl.yaml --output results/basic
python3 tools/check_rtl_run.py results/basic
```

Expected: **4 serving steps, 18 completed memory requests, 56 write bytes, 104 read bytes, 65-cycle completion span**. Always choose a new output directory; failed runs are also preserved.

**3. Inspect:** the console reports the main counters. Open `summary.csv` for workload totals, `transactions.csv` for per-request traffic, and `rtl_summary.csv` for RTL timing. [Continue to the CSV and waveform tutorial](docs/bring-your-own-rtl.md).

## Bring your own RTL

Implement the request/completion ports in [`rtl/template/tiny_vllm_target.sv`](rtl/template/tiny_vllm_target.sv). The generic Verilator adapter does not require C++ changes or reference-engine instrumentation.

```bash
"$HOME/.cache/tiny-vllm/release/tiny-vllm-target" \
  --config examples/concurrent.yaml --output results/template --waveform
python3 tools/check_target_run.py results/template
```

This runs the bundled interface example. **It acknowledges descriptors; it is not a memory or accelerator implementation.** [Copy it, connect your DUT, and rebuild](docs/bring-your-own-rtl.md).

## Workloads and results

Start with `basic.yaml`, `concurrent.yaml`, or `kv_pressure.yaml`. Synthetic profiles `short_chat.yaml`, `mixed_chat.yaml`, and `long_context.yaml` offer larger length mixes. They are not collected traces or calibrated device workloads. [Edit a workload](docs/workload-model.md).

The first metrics to inspect are **completion span, accepted/completed memory requests, queue occupancy, read/write overlap, and request stalls**. Queue/engine metrics exist only for targets that expose them; the standard wrapper does not invent these values. [Definitions and advanced metrics](docs/metrics.md).

## Reference RTL targets

Two small targets support learning and regression testing:

| Target | CLI selection | Structure |
|---|---|---|
| Single-engine | `--rtl single` | Shared FIFO and one fixed-cost engine |
| Split read/write | `--rtl split-rw` | Separate read/write FIFOs and engines |

They are descriptor services, not complete accelerators. For external-memory integration validation, the project also includes an unmodified AXI RAM target with real readback checks; see [validation](docs/validation.md).

## Case study

When does serving concurrency expose read/write overlap to independent RTL engines?

- One serving request exposes no read/write overlap under this access policy.
- Concurrent requests can expose independence; limiting outstanding memory requests to one removes the gain.
- More serving concurrency does not guarantee more overlap.

> In the mixed C8 case, single/split completion spans are **4,119 / 3,756 cycles**. Total waiting capacity is matched, but split adds an engine. This is not an equal-area or GPU speedup claim.

[All 11 pairs, controls, waveforms, and limitations](docs/case-study.md).

## Scope and validation

| Models | Does not model |
|---|---|
| Logical request arrivals and prompt/output lengths | Real-time arrivals or end-to-end inference latency |
| Prefill/decode progression and active-request limits | Transformer compute, CUDA, or GPU execution |
| Paged KV allocation, dependencies, and release | Full vLLM behavior, prefix caching, or preemption |
| Memory requests, backpressure, and actual completion | Real DRAM timing, area, power, or numeric KV values |

The retained final RTL build configuration runs **22 CTest cases** covering the
core, reference RTL, external-session, and CLI contracts. Optional targets
depend on the locally available toolchain. [`tools/reproduce.py`](docs/validation.md#reproduce-everything)
performs fresh builds, tests, integration checks, and study reproduction.

## Documentation

Read in this order: [overview and glossary](docs/overview.md) → [workload model](docs/workload-model.md) → [backend contract](docs/backend-interface.md) → [validation](docs/validation.md) → [research findings](docs/research-findings.md) → [design feedback](docs/design-feedback.md). The behavioral specification is in [CONTRACT.md](CONTRACT.md); the frozen study boundary is in [FREEZE.md](FREEZE.md); AI assistance is disclosed in [AI_USAGE.md](AI_USAGE.md).

MIT licensed; see [LICENSE](LICENSE). Vendored AXI RTL retains its own [copyright and MIT notice](rtl/vendor/verilog-axi/COPYING).
