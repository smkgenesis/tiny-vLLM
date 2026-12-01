#!/usr/bin/env python3
"""Compact, read-only Step 09 evidence summary; no production code import."""
import argparse
import json
from pathlib import Path

from validate_semantics import validate


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def bytes_for(session, plan):
    token = (2 * session["num_attention_layers"] * session["num_kv_heads"] *
             session["head_dim"] * session["kv_element_bytes"])
    write = sum((request["token_range"][1] - request["token_range"][0]) * token
                for request in plan["requests"])
    read = sum(request["token_range"][1] * token for request in plan["requests"]
               if request["token_range"][0] >= request["prompt_tokens"])
    return write, read


def summarize(name, semantic_path, protocol_path, result_path):
    semantic, protocol, result = rows(semantic_path), rows(protocol_path), json.loads(Path(result_path).read_text())
    session = next(item for item in semantic if item["type"] == "SESSION")
    plans = [item for item in semantic if item["type"] == "PLAN"]
    done = [item["event"] for item in protocol if item.get("event", {}).get("type") == "BACKEND_DONE"]
    write, read = map(sum, zip(*(bytes_for(session, plan) for plan in plans))) if plans else (0, 0)
    observed_write = sum(item["write_bytes"] for item in done)
    observed_read = sum(item["read_bytes"] for item in done)
    closed = [item.get("event", {}).get("type") for item in protocol].count("CLOSED") == 1
    return {
        "name": name, "model_id": session["model_id"], "checkpoint_revision": session["checkpoint_revision"],
        "architecture": session.get("architecture", "runtime config not recorded"),
        "layers": session["num_attention_layers"], "kv_heads": session["num_kv_heads"],
        "head_dim": session["head_dim"], "kv_dtype": session["kv_cache_dtype"],
        "kv_bytes_per_token": 2 * session["num_attention_layers"] * session["num_kv_heads"] * session["head_dim"] * session["kv_element_bytes"],
        "iterations": len(plans), "requests": len({request["request_id"] for plan in plans for request in plan["requests"]}),
        "analytical_write_bytes": write, "observed_write_bytes": observed_write,
        "analytical_read_bytes": read, "observed_read_bytes": observed_read,
        "transactions": sum(item["transactions"] for item in done),
        "semantic_status": "PASS" if not validate(semantic) else "FAIL",
        "workload_status": "PASS" if (write, read) == (observed_write, observed_read) else "FAIL",
        "output_transparency": result.get("output_transparency", "NOT_TESTED"),
        "closure": "PASS" if closed else "FAIL", "backend": result.get("transport", {}).get("backend"),
        "observed_run_ns": result.get("observed_run_ns"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", action="append", nargs=4, metavar=("NAME", "SEMANTIC", "PROTOCOL", "SUMMARY"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = [summarize(*case) for case in args.case]
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
