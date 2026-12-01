"""Minimal NDJSON semantic validator; no vLLM dependency."""
import json


def load(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate(events):
    errors, plans, results, finished = [], {}, {}, set()
    session = next((row for row in events if row.get("type") == "SESSION"), None)
    if not session:
        return ["missing SESSION"]
    block_size = session["block_size"]
    for event in events:
        if event.get("type") == "PLAN":
            key = event["iteration"]
            if key in plans: errors.append(f"duplicate PLAN {key}")
            plans[key] = event
            for request in event["requests"]:
                if request["request_id"] in finished: errors.append("scheduled finished request")
                begin, end = request["token_range"]
                if end - begin != request["scheduled_tokens"] or end <= begin:
                    errors.append(f"invalid range {request['request_id']}")
                required = (end + block_size - 1) // block_size
                if not request["block_table"] or len(request["block_table"][0]) < required:
                    errors.append(f"insufficient block table {request['request_id']}")
        elif event.get("type") == "RESULT":
            key = event["iteration"]
            if key in results: errors.append(f"duplicate RESULT {key}")
            results[key] = event
            if key not in plans: errors.append(f"RESULT without PLAN {key}")
            for request in event["requests"]:
                if request["generated_tokens_total"] < len(request["generated_token_ids"]):
                    errors.append("inconsistent generated count")
                if request["finished"]: finished.add(request["request_id"])
    if set(plans) != set(results): errors.append("PLAN/RESULT mismatch")
    if plans and sorted(plans) != list(range(min(plans), max(plans) + 1)):
        errors.append("non-monotonic iteration IDs")
    return errors


if __name__ == "__main__":
    import sys
    errors = validate(load(sys.argv[1]))
    print("PASS" if not errors else "FAIL: " + "; ".join(errors))
    raise SystemExit(bool(errors))
