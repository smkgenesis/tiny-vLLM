#!/usr/bin/env python3
"""Independently summarize supported live semantic-validation records."""
import argparse
import json
from pathlib import Path

from validate_semantics import validate


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def expected_bytes(events):
    session = next(event for event in events if event["type"] == "SESSION")
    per_token = 2 * session["num_attention_layers"] * session["num_kv_heads"] * session["head_dim"] * session["kv_element_bytes"]
    expected = {}
    for event in events:
        if event["type"] != "PLAN":
            continue
        write = read = 0
        for request in event["requests"]:
            begin, end = request["token_range"]
            write += per_token * (end - begin)
            if begin >= request["prompt_tokens"]:
                read += per_token * end
        expected[event["iteration"]] = {"write_bytes": write, "read_bytes": read}
    return expected


def summarize(name, semantic_path, protocol_path, summary_path):
    semantic, protocol = load(semantic_path), load(protocol_path)
    errors = validate(semantic)
    plans = [row for row in semantic if row["type"] == "PLAN"]
    expected = expected_bytes(semantic)
    result = json.loads(Path(summary_path).read_text())
    markers, done = {}, {}
    for row in protocol:
        event, stamp = row["event"], row["monotonic_ns"]
        kind, iteration = event.get("type"), event.get("iteration")
        if iteration is not None:
            markers.setdefault(iteration, {}).setdefault(kind, []).append(stamp)
        if kind == "BACKEND_DONE":
            done.setdefault(iteration, []).append(event)
    plan_ids = [plan["iteration"] for plan in plans]
    byte_valid = transaction_valid = completion_order = len(plan_ids) == len(set(plan_ids))
    for index, iteration in enumerate(plan_ids):
        phase = markers.get(iteration, {})
        required = ("PLAN", "MODEL_EXECUTE_BEGIN", "MODEL_EXECUTE_COMPLETE", "BACKEND_DONE", "RESULT", "COMMITTED")
        if any(len(phase.get(kind, [])) != 1 for kind in required):
            completion_order = False
            byte_valid = transaction_valid = False
            continue
        stamps = [phase[kind][0] for kind in required]
        completion_order &= all(first < second for first, second in zip(stamps, stamps[1:]))
        if index + 1 < len(plan_ids):
            next_schedule = markers.get(plan_ids[index + 1], {}).get("SCHEDULER_ENTRY", [])
            completion_order &= len(next_schedule) == 1 and stamps[-1] < next_schedule[0]
        records = done.get(iteration, [])
        if len(records) != 1:
            byte_valid = transaction_valid = False
            continue
        observed = records[0]
        byte_valid &= (observed.get("write_bytes") == expected[iteration]["write_bytes"]
                       and observed.get("read_bytes") == expected[iteration]["read_bytes"])
        counters = [observed.get(key) for key in ("generated", "accepted", "completed", "transactions")]
        transaction_valid &= (all(isinstance(value, int) and value >= 0 for value in counters)
                              and len(set(counters)) == 1 and observed.get("outstanding") == 0)
    requests = {}
    for plan in plans:
        for request in plan["requests"]:
            requests.setdefault(request["request_id"], request["prompt_tokens"])
    closed = [row for row in protocol if row["event"].get("type") == "CLOSED"]
    protocol_closed = len(closed) == 1 and not any(row["event"].get("type") == "ERROR" for row in protocol)
    transparency = result.get("output_transparency", "NOT_TESTED")
    checks = {"lifecycle_valid": not errors, "completion_order_valid": completion_order,
              "per_iteration_bytes_valid": byte_valid, "transaction_accounting_valid": transaction_valid,
              "protocol_closed": protocol_closed,
              "output_transparency_valid": transparency in ("PASS", "NOT_TESTED")}
    write = sum(row["write_bytes"] for row in expected.values())
    read = sum(row["read_bytes"] for row in expected.values())
    return {"workload": name, "backend": result.get("transport", {}).get("backend", "trace"), "iterations": len(plans),
            "requests": len(requests), "prompt_tokens": sum(requests.values()),
            "generated_tokens": sum(len(tokens) for tokens in result["observed"]["token_ids"].values()),
            "finish_reasons": result["observed"]["finish_reasons"],
            "analytical_write_bytes": write, "observed_write_bytes": sum(row[0].get("write_bytes", 0) for row in done.values() if len(row) == 1),
            "analytical_read_bytes": read, "observed_read_bytes": sum(row[0].get("read_bytes", 0) for row in done.values() if len(row) == 1),
            "output_transparency": transparency, "semantic_errors": errors, **checks,
            "status": "PASS" if all(checks.values()) else "FAIL", "unsupported": []}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", action="append", nargs=4, metavar=("NAME", "SEMANTIC", "PROTOCOL", "SUMMARY"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [summarize(*case) for case in args.case]
    Path(args.output).write_text(json.dumps(rows, indent=2) + "\n")
    passed = all(row["status"] == "PASS" for row in rows)
    print(json.dumps({"rows": len(rows), "status": "PASS" if passed else "FAIL"}))
    raise SystemExit(0 if passed else 1)
