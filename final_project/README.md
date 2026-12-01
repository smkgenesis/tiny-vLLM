# Model-in-the-Loop prototype

`native_step_control.py` is the Step 02 reproducible manual, synchronous
vLLM driver. Step 03 adds a runtime-only observer, a small runner, and a
standard-library validator. `semantic_adapter.py` wraps the already selected
V1 scheduler/executor calls; it introduces no scheduler, allocator, transport,
or vLLM source patch.

Run GPU commands in the DGX host context, because the ordinary agent sandbox
does not expose `/dev/nvidia*`.

Run the validator with `python3 final_project/validate_semantics.py <log>` and
its synthetic checks with `cd final_project && python3 -m unittest -v
test_semantics.py`.
