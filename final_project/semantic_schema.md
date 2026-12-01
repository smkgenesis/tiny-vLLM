# Semantic metadata schema

The NDJSON stream starts with one `SESSION` record. It records schema version,
logical model identity and checkpoint revision, pinned vLLM revision, attention
geometry, configured and effective KV dtype, effective KV element bytes,
runtime block size, and the supported single decoder-only KV-cache layout.

Each engine iteration then emits, in order: `PLAN`, `MODEL_EXECUTE_BEGIN`,
`MODEL_EXECUTE_COMPLETE`, and `RESULT`. The complete event is a host-side
observation immediately before `Scheduler.update_from_output`; in the pinned
`EngineCore.step`, that is after `future.result()`. It is not a separately
measured GPU-kernel timestamp.

`PLAN.requests[]` contains the authoritative request ID, prompt length,
computed and generated counts before scheduling, scheduled count, half-open
`token_range`, and scheduler-owned KV block table. The pre-schedule computed
count is read from `SchedulerOutput` rather than the mutable request after
`Scheduler.schedule` advances it.

`RESULT.requests[]` contains accepted token IDs from `EngineCoreOutputs`,
computed count, cumulative generated count, their direct observation source,
finished state/reason, and a block table when the request still exists. The
free hook records `RESULT.released[].terminal_state` immediately before the
authoritative KV-cache manager removes it. No terminal count is inferred and
no tensors are serialized or copied.

Supported configuration: V1 `InprocClient`, decoder-only Qwen2.5, one cache
group, prefix caching/speculative decoding/asynchronous scheduling disabled.
Other layouts/features are out of scope and must not be interpreted using this
schema.
