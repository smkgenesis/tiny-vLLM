# Model-in-the-Loop prototype

`native_step_control.py` is the Step 02 reproducible manual, synchronous
vLLM driver. Step 03 adds a runtime-only observer, a small runner, and a
standard-library validator. `semantic_adapter.py` wraps the already selected
V1 scheduler/executor calls; it introduces no scheduler, allocator, or vLLM
source patch.

Step 05 optionally adds `live_transport.py`: one synchronous NDJSON subprocess
connection to `tiny-vllm-live`. The actual sequence is SESSION/READY, then for
each vLLM iteration PLAN/BACKEND_DONE followed by RESULT/COMMITTED, and finally
CLOSE/CLOSED. PLAN is sent after native scheduling but before model execution;
the initial implementation deliberately serializes the logical TraceBackend
completion before GPU model execution. No tensor is transferred.

Run GPU commands in the DGX host context, because the ordinary agent sandbox
does not expose `/dev/nvidia*`.

Run the validator with `python3 final_project/validate_semantics.py <log>` and
its synthetic checks with `cd final_project && python3 -m unittest -v
test_semantics.py`.
