#!/usr/bin/env python3
"""Small Step 10 timing harness built from the existing execution path.

It intentionally owns experiment repetition only.  Native execution, semantic
observation, joined coordination, and the C++ backends remain the existing
implementations used by the project entry point.
"""
import argparse
import json
import time
from pathlib import Path

from live_transport import LiveTransport
from run_semantic_experiment import make_engine, run
from semantic_adapter import SemanticObserver


def read_ndjson(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def protocol_metrics(path):
    events = read_ndjson(path)
    by_iteration = {}
    for row in events:
        event = row.get("event", {})
        iteration = event.get("iteration")
        if isinstance(iteration, int):
            by_iteration.setdefault(iteration, {})[event.get("type")] = row
    backend_ns = post_model_wait_ns = transactions = writes = reads = cycles = 0
    for marks in by_iteration.values():
        done = marks.get("BACKEND_DONE", {}).get("event", {})
        if done:
            backend_ns += done.get("backend_complete_ns", 0) - done.get("backend_start_ns", 0)
            transactions += done.get("completed", 0)
            writes += done.get("write_bytes", 0)
            reads += done.get("read_bytes", 0)
            cycles += done.get("backend_cycles", 0)
        model = marks.get("MODEL_EXECUTE_COMPLETE")
        backend = marks.get("BACKEND_DONE")
        if model and backend:
            post_model_wait_ns += max(0, backend["monotonic_ns"] - model["monotonic_ns"])
    return {"backend_wall_ns": backend_ns, "post_model_wait_ns": post_model_wait_ns,
            "transactions": transactions, "write_bytes": writes, "read_bytes": reads,
            "backend_cycles": cycles, "protocol_bytes": sum(row.get("bytes", 0) for row in events)}


def semantic_metrics(path, request_id):
    records = read_ndjson(path)
    geometry = next((row for row in records if row.get("type") == "SESSION"), {})
    results = [row for row in records if row.get("type") == "RESULT"
               and any(item["request_id"] == request_id for item in row["requests"])]
    first_result = results[0]["monotonic_ns"] if results else None
    return geometry, first_result


def run_mode(args, name, model, workload, mode, output):
    label, prompt, limit = workload
    semantic_log = output / f"{name}_{label}_{mode}.ndjson"
    protocol_log = output / f"{name}_{label}_{mode}_protocol.ndjson"
    engine = make_engine(model, 256)
    transport = None
    stream = None
    observer = None
    samples = []
    try:
        if mode != "native":
            stream = semantic_log.open("w", encoding="utf-8")
            if mode in ("trace", "rtl"):
                executable = args.trace_executable if mode == "trace" else args.rtl_executable
                transport = LiveTransport(executable, protocol_log,
                                          response_timeout=args.response_timeout,
                                          rtl_output=str(output / f"{name}_{label}_rtl_artifacts")
                                          if mode == "rtl" else None)
                if mode == "rtl":
                    transport.settings["rtl_pool_blocks"] = args.rtl_pool_blocks
            observer = SemanticObserver(engine, stream, model, args.vllm_revision, transport)
        for index in range(args.warmup + args.repetitions):
            request_id = f"{name}-{label}-{mode}-{index}"
            start = time.monotonic_ns()
            result = run(engine, [(request_id, prompt, limit)])
            end = time.monotonic_ns()
            if index >= args.warmup:
                geometry, first_result = semantic_metrics(semantic_log, request_id) if observer else ({}, None)
                samples.append({"repetition": index - args.warmup, "duration_ns": end - start,
                                "first_token_host_ns": (None if first_result is None else first_result - start),
                                "token_ids": result["token_ids"][request_id],
                                "finish_reason": result["finish_reasons"][request_id],
                                "generated_tokens": len(result["token_ids"][request_id]),
                                "geometry": geometry})
        if transport:
            transport.close()
    except Exception:
        if transport:
            transport.abort()
        raise
    finally:
        if stream:
            stream.close()
        engine.engine_core.shutdown()
    metrics = protocol_metrics(protocol_log) if transport else {}
    return {"mode": mode, "model": name, "workload": label, "prompt": prompt,
            "max_tokens": limit, "samples": samples, "semantic_log": str(semantic_log) if observer else None,
            "protocol_log": str(protocol_log) if transport else None, "protocol_metrics": metrics}


def median(values):
    values = sorted(values)
    return values[len(values) // 2] if len(values) % 2 else (values[len(values)//2 - 1] + values[len(values)//2]) / 2


def summarize(rows):
    summary = []
    by_key = {(row["model"], row["workload"], row["mode"]): row for row in rows}
    for row in rows:
        durations = [sample["duration_ns"] for sample in row["samples"]]
        native = by_key.get((row["model"], row["workload"], "native"))
        native_median = median([sample["duration_ns"] for sample in native["samples"]]) if native else None
        output_match = None
        if native:
            output_match = all(a["token_ids"] == b["token_ids"] and a["finish_reason"] == b["finish_reason"]
                               for a, b in zip(native["samples"], row["samples"]))
        summary.append({"model": row["model"], "workload": row["workload"], "mode": row["mode"],
                        "repetitions": len(durations), "median_ns": median(durations),
                        "min_ns": min(durations), "max_ns": max(durations),
                        "relative_to_native_percent": (None if native_median is None else
                            100 * (median(durations) - native_median) / native_median),
                        "output_transparency": "PASS" if output_match else ("NOT_TESTED" if output_match is None else "FAIL"),
                        "generated_tokens": row["samples"][0]["generated_tokens"],
                        "geometry": row["samples"][0]["geometry"],
                        **row["protocol_metrics"]})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", nargs=2, action="append", metavar=("NAME", "PATH"), required=True)
    parser.add_argument("--workload", nargs=3, action="append", metavar=("NAME", "PROMPT", "MAX_TOKENS"), required=True)
    parser.add_argument("--modes", nargs="+", choices=("native", "observer", "trace", "rtl"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--vllm-revision", required=True)
    parser.add_argument("--trace-executable")
    parser.add_argument("--rtl-executable")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--response-timeout", type=float, default=60.0)
    parser.add_argument("--rtl-pool-blocks", type=int, default=256)
    args = parser.parse_args()
    if any(mode == "trace" for mode in args.modes) and not args.trace_executable:
        parser.error("--trace-executable is required for trace mode")
    if any(mode == "rtl" for mode in args.modes) and not args.rtl_executable:
        parser.error("--rtl-executable is required for rtl mode")
    if args.repetitions < 1 or args.warmup < 0:
        parser.error("invalid repetition count")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    workloads = [(name, prompt, int(limit)) for name, prompt, limit in args.workload]
    rows = [run_mode(args, name, model, workload, mode, output)
            for name, model in args.model for workload in workloads for mode in args.modes]
    result = {"schema_version": 1, "clock": "CLOCK_MONOTONIC host observations; not GPU kernel timings",
              "warmup": args.warmup, "repetitions": args.repetitions, "rows": rows,
              "summary": summarize(rows)}
    (output / "raw_measurements.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps(result["summary"], indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
