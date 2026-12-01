#!/usr/bin/env python3
"""Run one small, synchronous vLLM semantic-observation experiment."""
import argparse
import json
import os
import time
from pathlib import Path

# This must precede vLLM imports: the observer requires InprocClient.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from vllm import LLMEngine, SamplingParams
from vllm.engine.arg_utils import EngineArgs

from semantic_adapter import SemanticObserver
from live_transport import LiveTransport


def make_engine(model, batch_tokens):
    args = EngineArgs(
        model=model, tokenizer=model, dtype="bfloat16", max_model_len=256,
        max_num_seqs=2, max_num_batched_tokens=batch_tokens,
        gpu_memory_utilization=0.35, enforce_eager=True, enable_prefix_caching=False,
        tensor_parallel_size=1, pipeline_parallel_size=1, async_scheduling=False,
        disable_log_stats=True,
    )
    return LLMEngine.from_engine_args(args, enable_multiprocessing=False)


def workload(case):
    if case == "single":
        return [("one", "The sky is", 6)]
    if case == "chunked":
        return [("chunk", "word " * 80, 3)]
    if case == "multi":
        return [("short", "One plus one is", 2),
                ("long", "Explain briefly: " + "memory " * 24, 6)]
    if case == "boundary":
        return [("boundary", "token " * 28, 4)]
    raise ValueError(case)


def run(engine, requests):
    params = {request_id: SamplingParams(temperature=0.0, top_p=1.0, max_tokens=limit)
              for request_id, _, limit in requests}
    for request_id, prompt, _ in requests:
        engine.add_request(request_id, prompt, params[request_id])
    tokens, reasons = {}, {}
    while engine.has_unfinished_requests():
        for output in engine.step():
            choice = output.outputs[0]
            tokens[output.request_id] = list(choice.token_ids)
            reasons[output.request_id] = choice.finish_reason
    return {"token_ids": tokens, "finish_reasons": reasons}


def combine(first, second):
    return {"token_ids": first["token_ids"] | second["token_ids"],
            "finish_reasons": first["finish_reasons"] | second["finish_reasons"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--case", choices=["single", "chunked", "multi", "boundary", "transparency"], required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--vllm-revision", required=True)
    parser.add_argument("--live-executable")
    parser.add_argument("--backend", choices=["trace", "rtl"], default="trace")
    parser.add_argument("--rtl-live-executable")
    parser.add_argument("--rtl-output")
    parser.add_argument("--rtl-pool-blocks", type=int, default=256)
    parser.add_argument("--protocol-log")
    parser.add_argument("--transaction-bytes", type=int, default=4096)
    parser.add_argument("--max-backend-cycles", type=int, default=10_000_000)
    parser.add_argument("--backend-delay-ms", type=int, default=0)
    parser.add_argument("--response-timeout", type=float, default=30.0)
    parser.add_argument("--serial-live", action="store_true",
                        help="Step 05 reference ordering: wait for backend before model execution")
    parser.add_argument("--transaction-log",
                        help="optional small focused C++ transaction NDJSON log")
    parser.add_argument("--prompt")
    parser.add_argument("--max-tokens", type=int, default=6)
    args = parser.parse_args()
    if args.backend == "rtl":
        if args.live_executable or not args.rtl_live_executable or not args.rtl_output:
            parser.error("--backend rtl requires --rtl-live-executable and --rtl-output, not --live-executable")
        args.live_executable = args.rtl_live_executable
        if args.backend_delay_ms:
            parser.error("--backend-delay-ms is unsupported with --backend rtl")
    if bool(args.live_executable) != bool(args.protocol_log):
        parser.error("--live-executable and --protocol-log must be used together")
    requests = ([("prompt", args.prompt, args.max_tokens)] if args.prompt else
                workload("single" if args.case == "transparency" else args.case))
    batch_tokens = 32 if args.case == "chunked" else 256
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    if args.case == "transparency":
        plain = make_engine(args.model, batch_tokens)
        try:
            native_start_ns = time.monotonic_ns()
            baseline = run(plain, requests)
            native_end_ns = time.monotonic_ns()
        finally:
            plain.engine_core.shutdown()
    else:
        baseline = None
        native_start_ns = native_end_ns = None
    engine = make_engine(args.model, batch_tokens)
    transport = None
    try:
        with log.open("w") as stream:
            if args.live_executable:
                transport = LiveTransport(args.live_executable, args.protocol_log,
                                          transaction_bytes=args.transaction_bytes,
                                          max_backend_cycles=args.max_backend_cycles,
                                          backend_delay_ms=args.backend_delay_ms,
                                          response_timeout=args.response_timeout,
                                          serial_reference=args.serial_live,
                                          transaction_log=args.transaction_log,
                                          rtl_output=args.rtl_output)
                if args.backend == "rtl":
                    transport.settings["rtl_pool_blocks"] = args.rtl_pool_blocks
            SemanticObserver(engine, stream, args.model, args.vllm_revision, transport)
            observed_start_ns = time.monotonic_ns()
            observed = run(engine, requests)
            observed_end_ns = time.monotonic_ns()
            if args.case == "boundary":
                # Submit only after the first request is fully released so the
                # native allocator, not this program, decides whether to reuse.
                observed = combine(observed, run(engine, [("reuse", "again " * 20, 2)]))
        if transport:
            transport.close()
    except Exception:
        if transport:
            transport.abort()
        raise
    finally:
        engine.engine_core.shutdown()
    transparency = ("NOT_TESTED" if baseline is None else
                    "PASS" if baseline == observed else "FAIL")
    result = {"case": args.case, "requests": [row[0] for row in requests],
              "baseline": baseline, "observed": observed,
              "output_transparency": transparency,
              "transparent": transparency == "PASS",
              "observed_run_ns": observed_end_ns - observed_start_ns}
    if native_start_ns is not None:
        result["native_run_ns"] = native_end_ns - native_start_ns
    if transport:
        result["transport"] = {"pid": transport.pid, "bytes_sent": transport.bytes_sent,
                               "bytes_received": transport.bytes_received, "backend": args.backend}
    Path(args.summary).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(1 if transparency == "FAIL" else 0)


if __name__ == "__main__":
    main()
