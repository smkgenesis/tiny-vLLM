# Qwen 14B and 32B joined-Trace validation

This record distinguishes fresh joined execution from the earlier native-only
preflight results.  Both experiments used the existing persistent C++ Trace
backend, `load_format=safetensors`, BF16 weights, BF16 KV cache, one active
request, a 128-token target context, and deterministic generation limited to
eight output tokens.  No production source was changed.

| Checkpoint | Native / joined output | Geometry `(layers, KV heads, head dim)` | Serving iterations | Transactions | Write bytes | Read bytes | Closure |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen2.5-14B-Instruct | identical: eight `2266` tokens, `length` | `(48, 8, 128)` | 8 | 60,672 | 26,738,688 | 183,042,048 | `CLOSED` |
| Qwen2.5-32B-Instruct | identical: eight `2266` tokens, `length` | `(64, 8, 128)` | 8 | 80,896 | 35,651,584 | 244,056,064 | `CLOSED` |

For every `BACKEND_DONE` event in both protocol records,
`generated == accepted == completed == transactions`, `outstanding == 0`, and
the event carries the corresponding iteration ID `0` through `7`.  Each record
contains one `SESSION`, one `READY`, eight each of `PLAN`,
`MODEL_EXECUTE_BEGIN`, `MODEL_EXECUTE_COMPLETE`, `BACKEND_DONE`, `RESULT`, and
`COMMITTED`, followed by `CLOSE` and `CLOSED`.

The semantic validators passed for both corresponding `semantic.ndjson` files.
These are serving-level logical workload and completion-lifecycle observations,
not measurements of physical GPU DRAM traffic or accelerator latency.

Raw evidence:

- `qwen14_joined_trace/{semantic.ndjson,protocol.ndjson,summary.json}`
- `qwen32_joined_trace/{semantic.ndjson,protocol.ndjson,summary.json}`
