# STEP 08.5 verification correction

This correction replaces the original aggregate verifier's hard-coded success
records with executable checks. It does not re-label retained Step 08 evidence
as a new current GPU run.

## Commits

- `cefafa17d9221dd54fb31913d7684ef88b9d7891`: cursor ownership and a
  vLLM-free coordination-policy boundary.
- `389c9ecab4fc6a03b7b9a3e8c0940d9f67e0a4d1`: evidence-driven contract
  verifier and negative tests.

## Verification modes

`python3 verification/verify.py --evidence` recomputes checks from retained
raw Step 08 records. It explicitly identifies those checks as historical
evidence and never claims to execute the current GPU binary.

`python3 verification/verify.py --runtime --build-dir BUILD_DIR` runs the
current CTest suite against the caller-provided build directory. It does not
guess a machine-specific path. `--all --build-dir BUILD_DIR` runs both modes.

## Actual evidence checks

- C01 compares semantic and protocol PLAN identities, prompt boundaries,
  token ranges, and ordered block tables.
- C02 invokes the semantic-stream validator.
- C03 invokes the independent address validator, recomputes per-iteration
  bytes, and checks transaction-log checksums.
- C04 runs a read-only ownership/release ledger which permits only ordered
  block-table extension.
- C05 checks complete protocol order, transaction-ID correspondence, counters,
  zero outstanding work, and no scheduler entry before COMMITTED.
- C06 compares retained native and joined token IDs and finish reasons; an
  absent baseline is `NOT_TESTED`.
- C07 locates the actual timeout ERROR and rejects later RESULT, COMMITTED,
  scheduler admission, or successful closure.

## Verifier validation

The verifier first confirms each unmodified fixture passes, then mutates it and
runs the same actual validator. The committed output records detected failures
for all twelve required cases: changed interval, missing transaction, incorrect
address, duplicate and unknown completion identities, premature release,
ordered-mapping permutation, conflicting ownership, PLAN before COMMITTED,
continued execution after ERROR, missing baseline, and a real partial NDJSON
response through `LiveTransport`.

## Runtime results

The current RTL build completed 22/22 CTest tests, including the new direct
`external_session_contract` lifecycle smoke test. CPU-only Python transport and
coordinator tests completed 8/8. GPU execution is represented only by the
retained evidence paths in this correction; it was not re-run here.
