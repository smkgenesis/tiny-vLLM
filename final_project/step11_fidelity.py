#!/usr/bin/env python3
"""Compare original standalone scheduling with retained actual serving records.

The standalone input is deliberately limited to request lengths, logical
arrivals, geometry, and explicit simulator limits.  It never consumes PLAN
token ranges or vLLM block IDs.
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def yaml_text(value, indent=0):
    lines = []
    for key, item in value.items():
        prefix = " " * indent + key + ":"
        if isinstance(item, dict):
            lines.append(prefix); lines.extend(yaml_text(item, indent + 2))
        elif isinstance(item, list):
            lines.append(prefix)
            for row in item:
                for number, (key, value) in enumerate(row.items()):
                    marker = "- " if number == 0 else "  "
                    lines.append(" " * (indent + 2) + marker + key + ": " + json.dumps(value))
        else:
            lines.append(prefix + " " + json.dumps(item))
    return lines


def expected(events):
    session = next(row for row in events if row["type"] == "SESSION")
    token_bytes = (2 * session["num_attention_layers"] * session["num_kv_heads"] *
                   session["head_dim"] * session["kv_element_bytes"])
    writes = reads = 0
    for row in events:
        if row["type"] != "PLAN": continue
        for request in row["requests"]:
            begin, end = request["token_range"]
            writes += token_bytes * (end - begin)
            if begin >= request["prompt_tokens"]: reads += token_bytes * end
    return token_bytes, writes, reads


def actual_requests(events):
    requests = {}
    for row in events:
        if row["type"] != "PLAN": continue
        for plan in row["requests"]:
            request = requests.setdefault(plan["request_id"], {
                "id": plan["request_id"], "arrival_step": row["iteration"],
                "prompt_tokens": plan["prompt_tokens"], "output_tokens": 0})
    for row in events:
        if row["type"] != "RESULT": continue
        for result in row["requests"]:
            if result["request_id"] in requests:
                requests[result["request_id"]]["output_tokens"] = max(
                    requests[result["request_id"]]["output_tokens"], result["generated_tokens_total"])
    first = min(row["arrival_step"] for row in requests.values())
    for row in requests.values(): row["arrival_step"] -= first
    return list(requests.values())


def scheduled_actual(events):
    return [dict(step=row["iteration"], request_id=request["request_id"],
                 begin=request["token_range"][0], end=request["token_range"][1])
            for row in events if row["type"] == "PLAN" for request in row["requests"]]


def actual_occupancy(events):
    """Derive observed block occupancy; vLLM reservation is intentionally absent."""
    session = next(row for row in events if row["type"] == "SESSION")
    block_bytes = (session["block_size"] * 2 * session["num_attention_layers"] *
                   session["num_kv_heads"] * session["head_dim"] * session["kv_element_bytes"])
    peak_blocks = 0
    for row in events:
        if row["type"] == "PLAN":
            blocks = {(group, block) for request in row["requests"]
                      for group, table in enumerate(request["block_table"]) for block in table}
            peak_blocks = max(peak_blocks, len(blocks))
    frontier, peak_valid_tokens, released = {}, 0, []
    for row in events:
        if row["type"] != "RESULT": continue
        for request in row["requests"]:
            frontier[request["request_id"]] = request["computed_tokens_after"]
            peak_valid_tokens = max(peak_valid_tokens, sum(frontier.values()))
            if request["finished"]: frontier.pop(request["request_id"], None)
        released.extend((row["iteration"], item["request_id"], item["block_table"])
                        for item in row["released"])
    return {"observed_peak_allocated_bytes": peak_blocks * block_bytes,
            "observed_peak_valid_bytes": peak_valid_tokens * block_bytes // session["block_size"],
            "reservation_bytes": "UNAVAILABLE: native vLLM does not expose tiny-vLLM whole-request reservation",
            "release_events": released}


def scheduled_baseline(path):
    with Path(path).open() as stream:
        return [dict(step=int(row["step"]), request_id=row["request_id"],
                     begin=int(row["token_begin"]), end=int(row["token_end"]))
                for row in csv.DictReader(stream) if row["event"] == "scheduled"]


def run_case(name, semantic, executable, output, budget):
    events = load(semantic); session = next(row for row in events if row["type"] == "SESSION")
    requests = actual_requests(events)
    block = session["block_size"]
    # Deliberately sufficient pool: this isolates independent scheduling/
    # chunking; native allocator capacity is not represented as equivalent.
    pool = sum((r["prompt_tokens"] + r["output_tokens"] - 1 + block - 1) // block for r in requests)
    config = {"model": {"num_layers": session["num_attention_layers"], "kv_heads": session["num_kv_heads"],
                         "head_dim": session["head_dim"], "dtype_bytes": session["kv_element_bytes"]},
              "scheduler": {"max_tokens_per_step": budget, "prefill_chunk_tokens": budget,
                            "max_active_requests": max(1, len(requests))},
              "kv_cache": {"block_tokens": block, "pool_blocks": max(1, pool)},
              "driver": {"transaction_bytes": 4096, "max_outstanding": 1, "max_backend_cycles": 10000000},
              "requests": requests}
    folder = output / name; folder.mkdir(parents=True, exist_ok=False)
    config_path = folder / "conditional_baseline.yaml"
    config_path.write_text("\n".join(yaml_text(config)) + "\n")
    proc = subprocess.run([str(executable), "--config", str(config_path), "--output", str(folder / "baseline")],
                          capture_output=True, text=True, timeout=60)
    if proc.returncode: raise RuntimeError(f"{name}: baseline failed: {proc.stderr}")
    with (folder / "baseline" / "summary.csv").open() as stream: baseline = next(csv.DictReader(stream))
    a_token, a_write, a_read = expected(events)
    a_schedule, b_schedule = scheduled_actual(events), scheduled_baseline(folder / "baseline" / "events.csv")
    # Exact schedule equality is intentionally strict; differing plan source
    # behavior remains visible rather than being normalized away.
    equal = a_schedule == b_schedule
    occupancy = actual_occupancy(events)
    result = {"case": name, "semantic_source": str(semantic), "conditional_on_observed_lengths": True,
              "matched_inputs": {"requests": requests, "geometry": config["model"], "block_tokens": block,
                                 "token_budget": budget, "baseline_pool_blocks": pool},
              "actual": {"iterations": len({r["step"] for r in a_schedule}), "scheduled": a_schedule,
                         "write_bytes": a_write, "read_bytes": a_read, "token_bytes": a_token, **occupancy},
              "baseline": {"iterations": int(baseline["serving_steps"]), "scheduled": b_schedule,
                           "write_bytes": int(baseline["completed_write_bytes"]),
                           "read_bytes": int(baseline["completed_read_bytes"]),
                           "peak_allocated_bytes": int(baseline["peak_allocated_bytes"]),
                           "peak_reserved_bytes": int(baseline["peak_reserved_bytes"])},
              "comparison": {"exact_schedule_match": equal,
                             "iteration_difference": int(baseline["serving_steps"]) - len({r["step"] for r in a_schedule}),
                             "write_difference": int(baseline["completed_write_bytes"]) - a_write,
                             "read_difference": int(baseline["completed_read_bytes"]) - a_read,
                             "actual_schedule_entries": len(a_schedule), "baseline_schedule_entries": len(b_schedule)}}
    (folder / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-executable", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--case", action="append", nargs=3, metavar=("NAME", "SEMANTIC", "BUDGET"), required=True)
    args = parser.parse_args(); output = Path(args.output); output.mkdir(parents=True, exist_ok=False)
    rows = [run_case(name, Path(path), args.baseline_executable, output, int(budget))
            for name, path, budget in args.case]
    (output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps({"cases": len(rows), "exact_schedule_matches": sum(r["comparison"]["exact_schedule_match"] for r in rows)}, indent=2))


if __name__ == "__main__": main()
