#!/usr/bin/env python3
"""Experiment-only native/joined serving runner with explicit submissions.

It configures existing vLLM/tiny-vLLM APIs; no production behavior is changed.
The request JSON contains ``id``, ``prompt``, ``max_tokens``, and
``submit_after`` (the externally defined number of completed serving calls
before submission).
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from vllm import LLMEngine, SamplingParams
from vllm.engine.arg_utils import EngineArgs

from semantic_adapter import SemanticObserver
from live_transport import LiveTransport


def engine_for(args):
    options = EngineArgs(
        model=args.model, tokenizer=args.model, dtype="bfloat16",
        load_format=args.load_format,
        max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization, enforce_eager=True,
        enable_prefix_caching=False, tensor_parallel_size=1,
        pipeline_parallel_size=1, async_scheduling=False, disable_log_stats=True,
    )
    return LLMEngine.from_engine_args(options, enable_multiprocessing=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True); p.add_argument("--requests")
    p.add_argument("--log", required=True); p.add_argument("--summary", required=True)
    p.add_argument("--submissions", required=True); p.add_argument("--vllm-revision", required=True)
    p.add_argument("--max-model-len", type=int, required=True)
    p.add_argument("--max-num-seqs", type=int, required=True)
    p.add_argument("--max-num-batched-tokens", type=int, required=True)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    p.add_argument("--load-format", choices=("auto", "safetensors"), default="auto")
    p.add_argument("--live-executable"); p.add_argument("--protocol-log")
    p.add_argument("--transaction-bytes", type=int, default=4096)
    p.add_argument("--max-outstanding", type=int, default=1)
    p.add_argument("--max-backend-cycles", type=int, default=10_000_000)
    p.add_argument("--backend-delay-ms", type=int, default=0)
    p.add_argument("--response-timeout", type=float, default=30.0)
    p.add_argument("--auto-context-tokens", type=int)
    p.add_argument("--auto-generation-tokens", type=int)
    p.add_argument("--auto-concurrency", type=int, default=1)
    p.add_argument("--auto-stagger", type=int, default=0)
    args = p.parse_args()
    automatic = args.auto_context_tokens is not None or args.auto_generation_tokens is not None
    if automatic:
        if args.requests or args.auto_context_tokens is None or args.auto_generation_tokens is None:
            p.error("automatic workload needs context/generation values and no --requests")
        if args.auto_context_tokens < 1 or args.auto_generation_tokens < 1 or args.auto_concurrency < 1:
            p.error("automatic workload dimensions must be positive")
        rows = [{"id": f"r{i}", "prompt": "context " * args.auto_context_tokens,
                 "max_tokens": args.auto_generation_tokens,
                 "submit_after": i * args.auto_stagger}
                for i in range(args.auto_concurrency)]
    elif args.requests:
        rows = json.loads(Path(args.requests).read_text())
    else:
        p.error("provide --requests or automatic workload dimensions")
    if bool(args.live_executable) != bool(args.protocol_log):
        p.error("--live-executable and --protocol-log must be supplied together")
    if not rows or any({"id", "prompt", "max_tokens", "submit_after"} - set(row) for row in rows):
        p.error("each request needs id, prompt, max_tokens, submit_after")
    if len({row["id"] for row in rows}) != len(rows): p.error("request ids must be unique")
    pending = sorted(rows, key=lambda row: (row["submit_after"], row["id"]))
    engine, transport = engine_for(args), None
    submitted, tokens, reasons, steps = [], {}, {}, 0
    try:
        if args.live_executable:
            transport = LiveTransport(args.live_executable, args.protocol_log,
                                      transaction_bytes=args.transaction_bytes,
                                      max_outstanding=args.max_outstanding,
                                      max_backend_cycles=args.max_backend_cycles,
                                      backend_delay_ms=args.backend_delay_ms,
                                      response_timeout=args.response_timeout)
        with Path(args.log).open("w") as stream:
            SemanticObserver(engine, stream, args.model, args.vllm_revision, transport)
            while pending or engine.has_unfinished_requests():
                while pending and pending[0]["submit_after"] == steps:
                    row = pending.pop(0)
                    engine.add_request(row["id"], row["prompt"], SamplingParams(
                        temperature=0.0, top_p=1.0, max_tokens=row["max_tokens"]))
                    submitted.append({"request_id": row["id"], "submit_after": steps,
                                      "monotonic_ns": time.monotonic_ns()})
                if not engine.has_unfinished_requests():
                    raise RuntimeError("no active request at the next required submission boundary")
                for output in engine.step():
                    choice = output.outputs[0]
                    tokens[output.request_id] = list(choice.token_ids)
                    reasons[output.request_id] = choice.finish_reason
                steps += 1
                if pending and pending[0]["submit_after"] < steps:
                    raise RuntimeError("missed requested submission boundary")
        if transport: transport.close()
    except Exception:
        if transport: transport.abort()
        raise
    finally:
        engine.engine_core.shutdown()
    Path(args.submissions).write_text(json.dumps(submitted, indent=2) + "\n")
    Path(args.summary).write_text(json.dumps({
        "serving_steps": steps, "submitted": submitted, "token_ids": tokens,
        "finish_reasons": reasons, "runner": {
            "max_model_len": args.max_model_len, "max_num_seqs": args.max_num_seqs,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "backend_delay_ms": args.backend_delay_ms,
        }, "joined": bool(transport),
    }, indent=2) + "\n")


if __name__ == "__main__": main()
