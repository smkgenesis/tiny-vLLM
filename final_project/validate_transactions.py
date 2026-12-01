#!/usr/bin/env python3
"""Independent address/coverage check for a small live transaction log."""
import argparse
import collections
import json
from pathlib import Path


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def expected_requests(session, plan, transaction_bytes):
    block_tokens = session["block_size"]
    layers = session["num_attention_layers"]
    heads = session["num_kv_heads"]
    head_dim = session["head_dim"]
    element_bytes = session["kv_element_bytes"]
    page = 2 * heads * block_tokens * head_dim * element_bytes
    for request in plan["requests"]:
        begin, end = request["token_range"]
        ranges = [(begin, end, True)]
        if begin >= request["prompt_tokens"]:
            if end - begin != 1:
                raise ValueError("multi-token decode is unsupported")
            ranges.append((0, end, False))
        for layer in range(layers):
            for first, last, write in ranges:
                for kv in range(2):
                    for head in range(heads):
                        token = first
                        while token < last:
                            offset = token % block_tokens
                            count = min(last - token, block_tokens - offset)
                            block = request["block_table"][0][token // block_tokens]
                            address = (((((block * layers + layer) * 2 + kv) * heads + head)
                                        * block_tokens + offset) * head_dim * element_bytes)
                            remaining = count * head_dim * element_bytes
                            token += count
                            while remaining:
                                size = min(remaining, transaction_bytes - address % transaction_bytes,
                                           page - address % page)
                                yield {"iteration": plan["iteration"],
                                       "request_id": request["request_id"], "layer": layer,
                                       "address": address, "bytes": size, "write": write}
                                address += size
                                remaining -= size


def key(row):
    return tuple(row[name] for name in ("iteration", "request_id", "layer", "address", "bytes", "write"))


def validate(semantic_log, transaction_log, transaction_bytes=4096):
    semantic = records(semantic_log)
    session = next(row for row in semantic if row["type"] == "SESSION")
    expected = [row for plan in semantic if plan["type"] == "PLAN"
                for row in expected_requests(session, plan, transaction_bytes)]
    transactions = records(transaction_log)
    actions = collections.Counter(row["action"] for row in transactions)
    actual = [row for row in transactions if row["action"] == "completed"]
    errors = []
    if not actions["generated"] == actions["accepted"] == actions["completed"]:
        errors.append("generated/accepted/completed transaction counts differ")
    if collections.Counter(map(key, expected)) != collections.Counter(map(key, actual)):
        errors.append("transaction address, size, direction, layer, or request coverage differs")
    def grouped(rows):
        total = collections.Counter()
        for row in rows:
            total[(row["iteration"], row["request_id"], row["write"])] += row["bytes"]
        return total
    if grouped(expected) != grouped(actual):
        errors.append("per-iteration/request byte coverage differs")
    return errors, {"expected_transactions": len(expected), "completed_transactions": len(actual),
                    "per_iteration_request_bytes": {"%s/%s/%s" % key: value
                                                    for key, value in sorted(grouped(actual).items())}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--semantic-log", required=True)
    parser.add_argument("--transaction-log", required=True)
    parser.add_argument("--transaction-bytes", type=int, default=4096)
    parser.add_argument("--output")
    args = parser.parse_args()
    errors, summary = validate(args.semantic_log, args.transaction_log, args.transaction_bytes)
    output = {"status": "PASS" if not errors else "FAIL", "errors": errors, **summary}
    if args.output:
        Path(args.output).write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, sort_keys=True))
    raise SystemExit(bool(errors))
