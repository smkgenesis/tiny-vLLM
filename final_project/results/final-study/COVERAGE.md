# Experimental Coverage

The research campaign did not change the production paths under `include/`,
`src/`, `adapters/`, `rtl/`, or `CMakeLists.txt` relative to the approved
production freeze recorded in `FREEZE.md`.

## Model and serving coverage

- Native BF16 execution: Qwen2.5 0.5B, 1.5B, 3B, 7B, 14B, and 32B; Llama
  3.2 1B and 3B; Llama 3.1 8B.
- Joined Trace: Qwen 7B, Qwen 14B, Qwen 32B, and Llama 3.1 8B.
- Context observation: 8,193 token IDs.
- Generation observation: 256 tokens.
- Active concurrency observation: 16 requests.
- Token-budget sweep: 32–2,048.

Qwen2.5 72B and Llama 3.1 70B are outside the final, precision-consistent
model matrix; they are neither failed executions nor geometry-only stand-ins.

## Retained negative result

The initial 32B run at GPU-memory utilization 0.50 could not reserve KV-cache
blocks. The BF16 checkpoint then executed natively and through joined Trace at
0.80 utilization. This is a runner-resource configuration result, not a model
or semantic incompatibility.

## RTL coverage

The retained standalone RTL evidence compares single and split read/write
engines across concurrency 1–16, outstanding capacity 1–32, transaction sizes
64–4,096 bytes, queue depth, and prefill/decode/mixed composition. The
bottleneck-attribution control holds workload size fixed while varying active
request capacity.
