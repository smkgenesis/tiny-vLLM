# Bottleneck Attribution and Threats to Validity

This note separates observed serving facts from the frozen logical workload,
driver, and RTL model.  It is not evidence of physical GPU-memory behavior.

## Directly observed versus modeled

The semantic observer establishes actual vLLM PLAN/RESULT progression.  It
does **not** establish physical KV transaction order, DRAM locality, or the
minimum legal overlap between the write of a token and reads for attention.
The common logical model intentionally omits prefill reads.

`AccessCursor::next()` makes a modeled phase transition only after
`pending_ == 0`.  In decode it emits all writes for the current layer before
the corresponding read phase, and advances to the next layer only after the
read phase drains.  Therefore zero single-cursor R/W overlap is a structural
consequence of the frozen dependency model, not an empirical universal LLM
claim.  Multiple cursors may still supply opposite-direction work in parallel.

`TransactionDriver::execute()` keeps one `offered` descriptor.  If that
descriptor cannot be submitted it does not choose a different ready cursor.
Round-robin chooses cursor order after acceptance.  Both are driver-policy
constraints; the current experiment does not prove that native vLLM or a
physical memory controller would make the same choices.

## Controlled active-request attribution

`exp06_hardware_sensitivity/bottleneck_attribution/summary.json` fixes 16
requests, request lengths, geometry, pool, token budget, transaction size,
outstanding limit (8), and dual-R/W RTL configuration.  Only
`max_active_requests` changes.

| Active limit | Transactions | Span cycles | R/W overlap cycles | Outstanding-limit waits | Queue-full cycles |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 167,424 | 550,655 | 0 | 17,280 | 0 |
| 2 | 167,424 | 367,375 | 135,408 | 134,448 | 0 |
| 4 | 167,424 | 366,231 | 137,764 | 193,824 | 0 |
| 8 | 167,424 | 421,365 | 81,034 | 252,342 | 0 |
| 16 | 167,424 | 474,652 | 27,683 | 306,493 | 0 |

The equal transaction/byte workload rules out a workload-size explanation.
The increase and subsequent decrease in overlap is an interaction between the
frozen request-admission/scheduling model and the driver's outstanding limit.
It must not be described as an independently observed property of real LLM
memory parallelism.  Active=1 overlap zero is consistent with the cursor phase
barrier; active 2--4 create complementary work from distinct cursors.

## RTL queue attribution

`exp06_hardware_sensitivity/queue_attribution/summary.json` fixes the mixed
workload, dual-R/W organization, service cost, and driver limits, varying only
existing RTL FIFO depth.

| FIFO depth | Span cycles | Overlap cycles | RTL request-stall cycles | Dominant driver wait |
| ---: | ---: | ---: | ---: | --- |
| 2 | 92,226 | 15,428 | 52,387 | backend staging |
| 4 | 91,294 | 16,025 | 48,196 | backend staging |
| 8 | 88,910 | 18,280 | 37,721 | backend staging |
| 16 | 85,946 | 18,736 | 0 | outstanding limit |
| 32 | 85,946 | 18,736 | 0 | outstanding limit |

The frozen dual-R/W RTL rejects FIFO depth 1; it supports even total depths
2--64.  At depth 16, peak queue occupancy is 7 and depth 32 brings no further
improvement.  Thus this workload is queue-limited below depth 16 and becomes
driver-limited at/above depth 16.  This is a valid result for the modeled
driver plus RTL composition, not a calibrated accelerator design claim.

## Provenance classifications

| Finding | Provenance |
| --- | --- |
| Actual request/token PLAN progression | Directly observed serving behavior |
| Omitted prefill reads | Assumed workload semantics |
| Single-cursor write-to-read/layer drain | Assumed workload dependency |
| One offered descriptor and head-of-line behavior | Transaction-driver constraint |
| FIFO 2--8 staging stalls | RTL resource constraint |
| High-concurrency overlap decline | Interaction: scheduling + phase model + outstanding policy |
| Physical transaction ordering/locality | Unresolved; not measured |

## Consequence

The current hardware sensitivity results support conditional statements of the
form “under this serving-derived logical workload, frozen driver, and RTL
configuration.”  They do not support the stronger claim that all observed
bottlenecks are inherent to LLM serving.  Resolving the remaining uncertainty
requires independent lower-level execution evidence or an explicitly separate
alternative-dependency ablation; neither is added to frozen production here.
