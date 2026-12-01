#!/usr/bin/env python3
"""Create one compact, machine-readable Step 07 validation summary."""
import argparse
import json
from pathlib import Path

from validate_semantics import validate


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def logical_bytes(events):
    session = next(event for event in events if event["type"] == "SESSION")
    per_token = 2 * session["num_attention_layers"] * session["num_kv_heads"] * session["head_dim"] * session["kv_element_bytes"]
    write = read = 0
    for event in events:
        if event["type"] != "PLAN":
            continue
        for request in event["requests"]:
            begin, end = request["token_range"]
            write += per_token * (end - begin)
            if begin >= request["prompt_tokens"]:
                read += per_token * end
    return write, read


def summarize(name, semantic_path, protocol_path, summary_path):
    semantic, protocol = load(semantic_path), load(protocol_path)
    errors = validate(semantic)
    write, read = logical_bytes(semantic)
    done = [row["event"] for row in protocol if row["event"].get("type") == "BACKEND_DONE"]
    generated = sum(row["generated"] for row in done)
    completed = sum(row["completed"] for row in done)
    plans = [row for row in semantic if row["type"] == "PLAN"]
    requests = {request["request_id"] for plan in plans for request in plan["requests"]}
    result = json.loads(Path(summary_path).read_text())
    marks = [(row["event"].get("type"), row["event"].get("iteration"), row["monotonic_ns"])
             for row in protocol]
    by_iteration = {}
    for kind, iteration, stamp in marks:
        if iteration is not None:
            by_iteration.setdefault(iteration, {})[kind] = stamp
    completion_order = all({"PLAN", "MODEL_EXECUTE_BEGIN", "MODEL_EXECUTE_COMPLETE",
                            "BACKEND_DONE", "RESULT", "COMMITTED"}.issubset(row)
                           and row["PLAN"] < row["MODEL_EXECUTE_BEGIN"] < row["MODEL_EXECUTE_COMPLETE"]
                           < row["BACKEND_DONE"] < row["RESULT"] < row["COMMITTED"]
                           for row in by_iteration.values())
    committed = [stamp for kind, _, stamp in marks if kind == "COMMITTED"]
    schedulers = [stamp for kind, _, stamp in marks if kind == "SCHEDULER_ENTRY"]
    completion_order &= all(next_schedule > commit
                            for commit, next_schedule in zip(committed, schedulers[1:]))
    return {"workload": name, "backend": result.get("transport", {}).get("backend", "trace"), "iterations": len(plans),
            "requests": len(requests), "prompt_tokens": sum(request["prompt_tokens"] for request in plans[0]["requests"]),
            "generated_tokens": sum(len(tokens) for tokens in result["observed"]["token_ids"].values()),
            "finish_reasons": result["observed"]["finish_reasons"],
            "analytical_write_bytes": write, "observed_write_bytes": sum(row["write_bytes"] for row in done),
            "analytical_read_bytes": read, "observed_read_bytes": sum(row["read_bytes"] for row in done),
            "generated_transactions": generated, "completed_transactions": completed,
            "lifecycle_valid": not errors, "completion_order_valid": completion_order,
            "output_transparent": result["transparent"], "unsupported": []}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", action="append", nargs=4, metavar=("NAME", "SEMANTIC", "PROTOCOL", "SUMMARY"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [summarize(*case) for case in args.case]
    Path(args.output).write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps({"rows": len(rows), "status": "PASS" if all(row["lifecycle_valid"] for row in rows) else "FAIL"}))
