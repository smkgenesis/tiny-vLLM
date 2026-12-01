# Model-in-the-Loop

`semantic_adapter.py` observes the selected in-process vLLM V1 runtime; it
does not implement another scheduler or allocator. `live_transport.py` keeps
one NDJSON C++ subprocess. A joined iteration is
`SESSION/READY → PLAN → native model execution → BACKEND_DONE → RESULT/COMMITTED`.
The next native scheduling iteration cannot begin before `COMMITTED`.

`run_model_in_the_loop.py` is the runnable entry point. It accepts the Trace
or existing RTL backend while preserving the same PLAN/RESULT protocol and
`ExternalSession`. No tensor is transferred; this is serving-level completion
coupling, not physical GPU-memory replacement.

Validate a semantic record with:

```bash
python3 final_project/validate_semantics.py <semantic.ndjson>
python3 -m unittest final_project.test_semantics final_project.test_live_transport final_project.test_coordinator
```
