#!/usr/bin/env python3
"""Convert Step 03 NDJSON PLAN records into the small Step 04 YAML input."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--plans", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--transaction-bytes", type=int, default=4096)
    args = parser.parse_args()
    records = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line]
    session = next(row for row in records if row["type"] == "SESSION")
    if session["cache_layout"] != "single decoder-only KV cache group; prefix caching disabled":
        raise ValueError("unsupported cache layout")
    plans = []
    for event in records:
        if event["type"] != "PLAN":
            continue
        for request in event["requests"]:
            if len(request["block_table"]) != 1:
                raise ValueError("only one KV-cache group is supported")
            plans.append({"iteration": event["iteration"], "request_id": request["request_id"],
                          "prompt_tokens": request["prompt_tokens"],
                          "token_begin": request["token_range"][0], "token_end": request["token_range"][1],
                          "block_table": request["block_table"][0]})
    def scalar(value): return str(value)
    lines = ["plans:"]
    for plan in plans:
        lines.extend([f"  - iteration: {plan['iteration']}", f"    request_id: {plan['request_id']}",
                      f"    prompt_tokens: {plan['prompt_tokens']}", f"    token_begin: {plan['token_begin']}",
                      f"    token_end: {plan['token_end']}",
                      "    block_table: [" + ", ".join(map(scalar, plan["block_table"])) + "]"])
    Path(args.plans).write_text("\n".join(lines) + "\n")
    geometry = f"""model:
  num_layers: {session['num_attention_layers']}
  kv_heads: {session['num_kv_heads']}
  head_dim: {session['head_dim']}
  dtype_bytes: {session['kv_element_bytes']}
scheduler:
  max_tokens_per_step: 1
  prefill_chunk_tokens: 1
  max_active_requests: 1
kv_cache:
  block_tokens: {session['block_size']}
  pool_blocks: 1
driver:
  transaction_bytes: {args.transaction_bytes}
  max_outstanding: 1
  max_backend_cycles: 10000000
requests:
  - id: geometry-only
    arrival_step: 0
    prompt_tokens: 1
    output_tokens: 1
"""
    Path(args.config).write_text(geometry)


if __name__ == "__main__":
    main()
