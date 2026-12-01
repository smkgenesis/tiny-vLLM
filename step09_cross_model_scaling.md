# STEP 08.5 finalization and STEP 09 — Cross-model execution

## Scope and architecture freeze

The architecture is frozen at the five behavioral modules documented in
`CONTRACT.md`: plan source, session/lifecycle, workload semantics, completion
driver, and backend. No scheduler, allocator, transaction generator, RPC
framework, or model-specific production path was added.

The final lightweight correction is `bab2d0885f6f5f4f245f0e86c13eafc40e192901`.
It removes the last misleading verifier behavior by using the same C06
transparency function for normal evidence and mutations, checks full
`GENERATED -> ACCEPTED -> COMPLETED` identities/descriptors/order, records
evidence provenance separately from verifier revision, and rebuilds before
runtime CTest verification.

No further production simplification was safe: the reviewed boundaries each
have an active responsibility. The only new Step 09 code is the read-only
result summarizer; it does not participate in inference or workload generation.

## Minimum regression gate

- Rebuilt current RTL configuration and ran CTest: **22 / 22 passed**.
- CPU-only transport and coordinator tests: **8 / 8 passed**.
- Independent contract evidence verification: C01--C07 passed against retained
  raw records; the verifier exercised **14** deliberate negative mutations.
- Fresh Qwen2.5-0.5B joined Trace execution: semantic stream PASS and CLOSED.
- Fresh Qwen2.5-0.5B joined RTL execution: 1,056 accepted/request/completion
  handshakes and clean drain.
- Fresh Qwen2.5-0.5B Trace timeout: exit code 1 with backend ERROR; no RESULT,
  COMMITTED, or subsequent scheduler entry after the affected PLAN.

## Local checkpoints used

All successful runs use local BF16 safetensors checkpoints, BF16 effective KV
cache (`cache_dtype=auto`), V1 in-process synchronous scheduling, one KV-cache
group, no prefix caching, and no speculative decoding.

| Checkpoint | Revision | Geometry L / KV heads / head dim | KV bytes/token |
| --- | --- | ---: | ---: |
| Qwen2.5-0.5B-Instruct | `7ae5576` | 24 / 2 / 64 | 12,288 |
| Qwen2.5-1.5B-Instruct | `989aa79` | 28 / 2 / 128 | 28,672 |
| Qwen2.5-3B-Instruct | `aa8e725` | 36 / 2 / 128 | 36,864 |
| Llama-3.2-1B-Instruct | `5a8abab` | 16 / 8 / 64 | 32,768 |
| Llama-3.2-3B-Instruct | `006f5dc` | 28 / 8 / 128 | 114,688 |

## Fresh Trace results

All four primary transparency comparisons used identical per-model prompts,
greedy sampling, and generation limits for native and joined execution. Each
completed six serving iterations, produced equal token IDs and finish reasons,
had exact analytical/backend logical-byte agreement, passed the semantic
validator, and closed cleanly.

| Model | Write bytes | Decode-read bytes | Transactions | Transparency |
| --- | ---: | ---: | ---: | --- |
| Qwen2.5-1.5B | 229,376 | 860,160 | 1,232 | PASS |
| Qwen2.5-3B | 294,912 | 1,105,920 | 1,584 | PASS |
| Llama-3.2-1B | 294,912 | 1,146,880 | 2,816 | PASS |
| Llama-3.2-3B | 1,032,192 | 4,014,080 | 4,928 | PASS |

The different workload sizes follow runtime KV geometry, not parameter count:
the 1B Llama's eight KV heads yield more logical KV bytes per token than the
larger Qwen 1.5B and 3B GQA models. These are serving-level logical workload
bytes, not measured GPU DRAM traffic.

## Fresh live RTL results

| Model | Requests / completions | RTL simulated cycles | Logical bytes | Closure |
| --- | ---: | ---: | ---: | --- |
| Qwen2.5-0.5B | 1,056 / 1,056 | 5,280 | 466,944 | PASS |
| Llama-3.2-1B | 2,816 / 2,816 | 14,080 | 1,441,792 | PASS |

`rtl_summary.csv` records `ok` and zero final staging/inflight/queue state for
both experiments. RTL cycles are simulated backend cycles, not GPU or FPGA
wall-clock performance.

## Evidence and reproduction

- Machine-readable summary: `final_project/results/step09/summary.json`.
- Raw semantic/protocol/result records: `final_project/results/step09/`.
- Qwen 0.5B Trace record from the same current source: 
  `final_project/results/step08_5_final/`.
- Summarize: `python3 final_project/summarize_step09.py --help`.
- Verify/build: `python3 verification/verify.py --all --build-dir BUILD_DIR`.

## Scope limits

Qwen 7B and Llama 3.1 8B are locally present but were not required to meet the
primary four-checkpoint/two-family goal, and 14B/32B/70B/72B were not downloaded
or attempted. No claim is made for those checkpoints. Chunked-prefill and
multi-request fresh Qwen records are retained; boundary/EOS were not rerun in
this final lightweight gate because the instruction explicitly avoids replaying
every historical experiment. Their earlier retained evidence remains distinct
from the fresh Step 09 records.

## Gates

| Gate | Status |
| --- | --- |
| G1 essential corrections | PASS |
| G2 no architectural expansion | PASS |
| G3 regressions | PASS |
| G4 two model families | PASS |
| G5 four checkpoints | PASS (five Trace checkpoints) |
| G6 at least one >=3B | PASS |
| G7 independent workload agreement | PASS for summarized runs |
| G8 deterministic transparency | PASS for four native/joined comparisons |
| G9 completion dependency | PASS (fresh timeout plus joined protocol records) |
| G10 representative RTL | PASS |
| G11 model-specific production logic | PASS (none added) |
| G12 reproducible evidence committed | PASS |
