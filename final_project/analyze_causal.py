#!/usr/bin/env python3
"""Summarize raw joined-protocol timing without treating it as GPU kernel timing."""
import argparse
import json
import statistics
from pathlib import Path


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def one_run(name, delay, path):
    events = load(path)
    by_iteration = {}
    for row in events:
        event = row["event"]
        iteration = event.get("iteration")
        if iteration is not None:
            by_iteration.setdefault(iteration, {})[event["type"]] = (row["monotonic_ns"], event)
    rows = []
    for iteration in sorted(by_iteration):
        marks = by_iteration[iteration]
        required = ("SCHEDULER_ENTRY", "PLAN", "MODEL_EXECUTE_BEGIN", "MODEL_EXECUTE_COMPLETE",
                    "BACKEND_DONE", "RESULT", "COMMITTED")
        if not all(kind in marks for kind in required):
            raise ValueError(f"{path}: iteration {iteration} missing protocol marker")
        scheduler, _ = marks["SCHEDULER_ENTRY"]
        model_begin, _ = marks["MODEL_EXECUTE_BEGIN"]
        model_done, _ = marks["MODEL_EXECUTE_COMPLETE"]
        backend_received, backend = marks["BACKEND_DONE"]
        committed, _ = marks["COMMITTED"]
        rows.append({"iteration": iteration, "model_host_ns": model_done - model_begin,
                     "backend_wall_ns": backend["backend_complete_ns"] - backend["backend_start_ns"],
                     "post_model_wait_ns": max(0, backend_received - model_done),
                     "commit_ns": committed - marks["RESULT"][0],
                     "scheduler_to_commit_ns": committed - scheduler,
                     "backend_first": backend_received <= model_done,
                     "model_first": model_done < backend_received,
                     "transactions": backend["transactions"],
                     "write_bytes": backend["write_bytes"], "read_bytes": backend["read_bytes"]})
    return {"name": name, "delay_ms": delay, "protocol": str(path), "iterations": rows}


def stats(values):
    return {"median_ns": int(statistics.median(values)), "min_ns": min(values), "max_ns": max(values),
            "stdev_ns": round(statistics.stdev(values), 1) if len(values) > 1 else 0.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", nargs=3, metavar=("NAME", "DELAY_MS", "PROTOCOL"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    runs = [one_run(name, int(delay), path) for name, delay, path in args.run]
    aggregates = {}
    for delay in sorted({run["delay_ms"] for run in runs}):
        # Exclude prefill (iteration 0) from steady-state decode statistics.
        rows = [row for run in runs if run["delay_ms"] == delay for row in run["iterations"] if row["iteration"] > 0]
        aggregates[str(delay)] = {key: stats([row[key] for row in rows])
                                  for key in ("backend_wall_ns", "post_model_wait_ns", "scheduler_to_commit_ns")}
        aggregates[str(delay)]["samples"] = len(rows)
    output = {"clock": "CLOCK_MONOTONIC host timestamps; not GPU kernel timings", "runs": runs,
              "steady_decode_aggregates": aggregates}
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"runs": len(runs), "groups": len(aggregates)}, sort_keys=True))


if __name__ == "__main__":
    main()
