#!/usr/bin/env python3
"""Independent logical-byte oracle for supported recorded PLAN events."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line]
    session = next(row for row in rows if row["type"] == "SESSION")
    token_bytes = 2 * session["num_attention_layers"] * session["num_kv_heads"] * session["head_dim"] * session["kv_element_bytes"]
    writes = reads = computed = 0
    for event in rows:
        if event["type"] != "PLAN": continue
        for plan in event["requests"]:
            begin, end, prompt = *plan["token_range"], plan["prompt_tokens"]
            if begin < prompt < end or (begin >= prompt and end - begin != 1):
                raise ValueError("unsupported mixed or multi-token decode range")
            writes += token_bytes * (end - begin)
            computed += end - begin
            if begin >= prompt: reads += token_bytes * end
    print(json.dumps({"token_bytes": token_bytes, "write_bytes": writes,
                      "read_bytes": reads, "total_bytes": writes + reads,
                      "computed_tokens": computed}, sort_keys=True))


if __name__ == "__main__":
    main()
