# tiny-vLLM behavioral contracts

This document specifies observable behavior for the supported decoder-only,
no-prefix-sharing configuration. It is not a claim of universal formal proof.
`verification/verify.py` reports the tested domain and evidence for each
contract.

## C01 — execution-plan preservation

- **Input/output:** an authoritative `ExternalPlan` is admitted as the same
  iteration ID, request ID, prompt boundary, half-open token interval, and
  ordered abstract block table; the output is the corresponding logical work.
- **Preconditions:** nonempty request ID, contiguous iteration and computed
  frontier, sufficient unique block table, supported prefill or one-token
  decode range.
- **Postconditions:** no synthetic scheduling or allocation decision is made.
- **Safety/progress:** invalid, reordered, conflicting, or finished work is
  rejected; a valid plan progresses when its backend completes.
- **Owner/evidence:** `ExternalSession` owns validation shadow state;
  `SemanticObserver` owns native observation. `external_session` tests and
  recorded-plan checks are evidence.
- **Non-guarantees:** vLLM block IDs are abstract workload identities, not GPU
  physical addresses; unsupported cache sharing/preemption fails explicitly.

## C02 — token progression

- **Input/output:** standalone request descriptions or authoritative token
  intervals advance only contiguous computed frontiers.
- **Postconditions:** final sampled output is not treated as a further KV
  computation; finished requests receive no later plan.
- **Safety/progress/failure:** stale ranges and changed prompt boundaries are
  terminal session failures. Valid requests progress at a backend barrier.
- **Owner/evidence:** standalone `RequestState` or external-session frontier;
  core, semantic, and focused protocol tests.

## C03 — logical memory workload

- **Input/output:** geometry plus a supported plan lazily yields aligned
  `MemoryRequest`s. Per computed token, KV bytes are
  `2 * layers * kv_heads * head_dim * element_bytes`.
- **Postconditions:** writes cover `[begin,end)`; one-token decode reads cover
  `[0,end)`; prefill reads are intentionally omitted.
- **Safety/progress/failure:** requests do not cross abstract page or transaction
  boundaries; overflow and malformed ranges fail.
- **Owner/evidence:** `AccessCursor`; independently enumerated C++ tests and
  `verification/oracle.py`. No physical GPU DRAM fidelity is guaranteed.

## C04 — KV ownership and lifecycle

- **Input/output:** active request-to-block mappings are validated and RESULT
  releases exactly the observed ordered mapping.
- **Safety:** active block ownership is unique in the supported no-sharing
  domain; mappings cannot silently shrink, reorder, or move; release precedes
  neither backend completion nor request finish.
- **Progress/failure:** only RESULT commits lifecycle state; conflict, early
  release, or close with ownership is terminal.
- **Owner/evidence:** `ExternalSession` owns only a validation shadow; vLLM
  remains authoritative. External session smoke and semantic records provide
  evidence.

## C05 — transaction and completion dependency

- **Input/output:** the driver offers lazy requests to `Backend`; accepted IDs
  may complete in any valid order.
- **Safety:** completed ⊆ accepted ⊆ generated; at most one completion per
  accepted ID; outstanding = accepted - completed; successful iteration drains
  all work exactly once.
- **Progress/failure:** immediate, delayed, backpressured and reordered valid
  completions are supported. Unknown, duplicate, missing completion or timeout
  fails the iteration/session.
- **Owner/evidence:** `TransactionDriver` owns IDs/in-flight state; backend owns
  accepted request completion. Core/RTL tests and timeout records are evidence.

## C06 — numerical output transparency

- **Input/output:** the coordinator does not alter model inputs, sampling, or
  numerical tensors.
- **Postcondition:** for an actually compared deterministic workload, complete
  token IDs and finish reasons match native execution.
- **Failure/non-guarantee:** absent baselines are `NOT_TESTED`, never PASS;
  this is not a general numerical-equivalence claim.
- **Owner/evidence:** vLLM is authoritative; the retained focused transparency
  record is evidence.

## C07 — failure propagation

- **Input/output:** transport/backend/session failure produces `ERROR` and a
  terminal transport/session state.
- **Safety:** no `BACKEND_DONE`, RESULT commit, or next scheduler admission is
  allowed after that failed iteration.
- **Non-guarantee:** already-started GPU numerical work is not cancelled.
- **Owner/evidence:** transport owns wire/process failure; session owns C++
  terminal state; Trace/RTL timeout records and negative tests are evidence.

## Contract limits

The contracts cover the tested conventional decoder-only configuration only.
They do not promise prefix caching, speculative decoding, preemption,
multi-GPU scheduling, physical GPU addresses, calibrated hardware timing, or
FPGA execution.
