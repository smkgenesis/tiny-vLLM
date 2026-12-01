# Step 02 reproducibility summary

The driver uses the pinned vLLM V1 in-process client with synchronous
`LLMEngine.step()` calls, BF16 weights, eager execution, one tensor-parallel
rank, prefix caching disabled, and asynchronous scheduling disabled.

For the prompt `The sky is`, both an uninterrupted eight-step loop and a loop
paused for 2.000542456 seconds after iteration 1 produced the same greedy
token IDs:

`[6303, 13, 4710, 785, 12884, 374, 6303, 13]`

Both ended with `length`. The recorded configuration had
`async_scheduling=false` and `enable_multiprocessing=false`; this corrects the
earlier unlike-for-like high-level baseline comparison. The host-context GPU
run used Qwen2.5-0.5B-Instruct revision `7ae557604adf67be50417f59c2c2f167def9a775`.

`native_step_control.py` is the concise reproducer. It must run in the DGX
host context because the ordinary sandbox does not expose NVIDIA device nodes.
