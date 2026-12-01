# Model-in-the-Loop prototype

`native_step_control.py` is the Step 02 reproducible manual, synchronous
vLLM driver. Step 03 adds a runtime-only observer, a small runner, and a
standard-library validator. `semantic_adapter.py` wraps the already selected
V1 scheduler/executor calls; it introduces no scheduler, allocator, or vLLM
source patch.

Step 06 keeps that one NDJSON subprocess but turns the iteration into a
completion join: SESSION/READY, then PLAN submission, native model execution,
BACKEND_DONE reception, RESULT/COMMITTED, and finally CLOSE/CLOSED. The next
native scheduling iteration is rejected until COMMITTED. No tensor is
transferred, and submission ordering alone is not a hardware-overlap claim.

Run GPU commands in the DGX host context, because the ordinary agent sandbox
does not expose `/dev/nvidia*`.

Run the validator with `python3 final_project/validate_semantics.py <log>` and
its synthetic checks with `cd final_project && python3 -m unittest -v
test_semantics.py`.

Step 07 adds `--backend trace|rtl` to `run_model_in_the_loop.py`. Trace uses
`--live-executable`; the user-local RTL build uses `--backend rtl`,
`--rtl-live-executable`, and `--rtl-output`. Both use the same PLAN/RESULT
protocol and ExternalSession; RTL only changes the existing backend.
