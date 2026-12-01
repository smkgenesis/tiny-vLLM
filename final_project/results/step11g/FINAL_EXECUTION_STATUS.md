# STEP 11g Final Campaign Status

This file distinguishes attempted/executed experiments from acquisition work;
it is not a claim that all targets have completed.

## Frozen implementation

- Original baseline: `96776f6d0d7763e10bf83fe7cec360192b00aa36`
- Production freeze candidate: `47882e982b8b23b648b3bb9c8c43ced1f35d0293`
- Current experiment revision at campaign start: `a6e1d23099039c8444b1c6fdf8a9d6a221b86a60`
- Bottleneck-attribution evidence: `9244eb8de9e8692d3944f1396e6ef2ebe49af6bd`
- Production source changes during STEP 11g: none.

## Completed fresh evidence

- Qwen 0.5B: observed context at least 8,193 token IDs, generation length
  256, active concurrency 4/8/16, and token-budget sweep 32--2048.
- Qwen 7B and Llama 3.1 8B: joined Trace executions.
- Qwen 14B: native BF16 preflight and joined Trace execution completed with
  the official safetensors loader, 128-token target context, and 8 generated
  tokens.  The initial auto-loader attempt is retained as a reproducible
  failure record; it saw only seven of eight shards and left final-layer
  weights unloaded.
- Qwen 32B: native BF16 preflight and joined Trace execution completed with
  the official safetensors loader, 128-token target context, and 8 generated
  tokens.  At 0.80 GPU-memory utilization, the engine reported 33.34 GiB
  available for KV cache and 136,560 KV-cache tokens in the native preflight.
- Existing local-model evidence: Qwen 0.5/1.5/3/7B and Llama 1/3/8B.
- Frozen RTL: Single versus dual-R/W, concurrency 1--16, outstanding 1--32,
  transaction size 64--4096, workload composition sweep.
- Controlled bottleneck attribution: fixed 16-request population with active
  limit only varying 1--16; FIFO depth 2--32 sweep.

## Final model-scaling scope

Supervisor-approved final matrix: nine BF16-weight/BF16-KV-cache checkpoints:

- Qwen2.5-Instruct: 0.5B, 1.5B, 3B, 7B, 14B, 32B.
- Llama: 3.2 1B, 3.2 3B, and 3.1 8B.

Qwen2.5 72B GPTQ-Int4 and Llama 3.1 70B bitsandbytes 4-bit are
**supervisor-approved scope exclusions**, not failed experiments.  Any partial
cache data and download processes were removed on 2026-12-02; they will not be
downloaded, converted, configured, or executed.  The exclusion avoids a
weight-precision confounder and does not reduce any other experiment family.

## Acquisition/execution status

Both large targets are locally complete and have retained actual preflight
records.  The initial 32B configuration at 0.50 GPU-memory utilization is
retained as a negative resource-setting record; the 0.80 rerun succeeded.

| Target | Representation | Current status |
| --- | --- | ---: |
| Qwen2.5-14B-Instruct | official BF16 | native + joined Trace PASS (`load_format=safetensors`) |
| Qwen2.5-32B-Instruct | official BF16 | native + joined Trace PASS at 0.80 utilization (`load_format=safetensors`) |

The first 32B condition is retained as a runner memory-configuration limit,
not as a checkpoint or semantic incompatibility.  It was not silently replaced
by geometry-only analysis: the recorded 0.80 rerun executed the model and the
joined Trace path.

## Final report checklist

The final synthesis will contain the seven experiment families, model inventory
and snapshots, execution/blocked matrix, direct-versus-derived quantity labels,
the bottleneck-attribution threat to validity, reproducible commands, and
evidence-based design feedback.  It will not introduce another dependency model
or modify production code.
