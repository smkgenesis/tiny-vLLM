# Model-in-the-Loop prototype

`native_step_control.py` is the Step 02 reproducible manual, synchronous
vLLM driver. Step 03 adds the minimal semantic observer and validator here.

Run GPU commands in the DGX host context, because the ordinary agent sandbox
does not expose `/dev/nvidia*`.
