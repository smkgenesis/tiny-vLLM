# Evidence-Based Design Feedback

This document records the final case-study feedback.  It concerns the
serving-level abstraction and its logical KV workload model, not physical GPU
DRAM traffic or calibrated accelerator timing.

## Scope

Reference baseline: `96776f6d0d7763e10bf83fe7cec360192b00aa36`.

Reference execution environment: Qwen2.5 and Llama 3.2 checkpoints executed
through the supported synchronous, single-GPU, BF16, no-prefix-cache,
no-speculation domain.  The original simulator received request lengths and
logical arrivals, but never native PLAN records or native block IDs.  Where
observed generated lengths are used, the result is explicitly conditional on
those observed lengths.

| Assumption | Classification | Evidence and consequence | Future action |
| --- | --- | --- | --- |
| Computed-token progression, including the final-token convention | MAINTAIN | Fifteen conditional comparisons matched every scheduled interval, iteration count, and logical read/write total. | Keep `P + O - 1` semantics within the supported autoregressive domain. |
| Running-request priority and FCFS admission | MAINTAIN | Single, chunked, mixed, and staggered-arrival cases matched under matched arrival and output-length conditions. | Keep as the default small-model policy; native policy prediction beyond the conditional comparison domain remains untested. |
| Chunked prefill | MAINTAIN | The 80-token, 32-token-budget retained case matched native segmentation and logical traffic. | Preserve as a first-class scheduling condition. |
| Progressive block allocation | MAINTAIN | Actual and standalone peak *allocated* logical bytes matched in all compared cases, including concurrent requests. | Keep progressive logical allocation. |
| Whole-request KV reservation | REFINE | For the two-request case, actual and standalone peak allocated bytes were both 589,824 B, but standalone reserved 786,432 B.  Native vLLM reservation is not exposed as an equivalent observable. | Separate reserved capacity from allocated/valid occupancy in future reports; do not treat them as interchangeable. |
| Block reuse policy | INVESTIGATE | Sequential admission/release was observed and compared, but native physical block IDs are abstract identities and one short workload cannot characterize allocator policy. | Add a bounded native allocator study only if the supported observer exposes enough lifecycle detail. |
| Mixed prefill/decode execution | MAINTAIN | The two-request conditional fidelity case preserved schedule and logical traffic; separate native serving observations reached 16 active requests. | Retain the current logical treatment; do not treat 16-way observation as an independent standalone-policy validation. |
| Native KV-capacity pressure | INVESTIGATE | No equivalent authoritative native capacity knob was available in the pinned runner. | Do not compare synthetic pool exhaustion with vLLM capacity without a matched configuration. |
| Logical KV writes and decode reads | MAINTAIN | All compared cases had zero differences in the defined logical byte model; cross-model geometry produced the expected distinct workloads. | Continue to label these bytes as logical model quantities, not physical traffic. |
| Prefill reads omitted from the workload model | REFINE | This is an intentional abstraction, not independently validated in the final case study. | State the omission prominently; evaluate only if a future study needs attention-read fidelity. |
| Transaction interleaving and completion dependency | MAINTAIN | Existing joined Trace/RTL evidence and final 22-test regression retained the driver/backend contract. | Preserve the current completion barrier; avoid treating RTL cycles as GPU time. |
| Numerical output transparency | MAINTAIN | Fresh native/joined Trace runs for Qwen 14B and 32B produced identical eight-token sequences and `length` finish reasons, in addition to the earlier Qwen evidence. | Retain deterministic transparency checks for future changes. |
| Strong cursor/driver ordering constraints | REFINE | The final attribution sweep identifies phase-drain, one-offered-descriptor, and outstanding-limit effects on modeled R/W overlap and split-engine sensitivity. | Keep the conservative dependency model in this frozen study; future work should determine a minimum sufficient representation before treating the resulting parallelism as physical. |

## Boundaries and uncertainty

The evidence does not validate physical GPU memory accesses, FPGA performance,
prefix sharing, speculative decoding, preemption, multi-GPU serving, or
independent standalone-policy fidelity above two concurrent requests.  Native
serving observations reached sixteen active requests, but those observations
do not establish standalone-policy fidelity at that concurrency.  Agreement
conditional on observed output lengths validates the serving mechanics and
logical consequences; it does not make the standalone simulator a
numerical-token or EOS predictor.

No proposed refinement is implemented here.  The objective is to preserve a
clear experimental baseline for a future tiny-vLLM revision.
