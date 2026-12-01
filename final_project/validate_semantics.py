"""Small, dependency-free validator for the supported semantic stream."""
import json


def load(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def blocks(table):
    seen = set()
    for group, group_blocks in enumerate(table):
        for block in group_blocks:
            if not isinstance(block, int) or block < 0 or (group, block) in seen:
                return None
            seen.add((group, block))
    return seen


def validate(events):
    errors, phase, expected = [], "SESSION", 0
    plans, requests, owners, finished = {}, {}, {}, set()
    if not events or events[0].get("type") != "SESSION":
        return ["stream must start with SESSION"]
    if sum(event.get("type") == "SESSION" for event in events) != 1:
        return ["stream must contain exactly one SESSION"]
    block_size = events[0].get("block_size", 0)
    if not isinstance(block_size, int) or block_size <= 0:
        return ["invalid SESSION block size"]
    for event in events[1:]:
        kind, iteration = event.get("type"), event.get("iteration")
        if kind == "PLAN" and phase == "SESSION" and iteration == expected:
            plans = {row["request_id"]: row for row in event["requests"]}
            if len(plans) != len(event["requests"]): errors.append("duplicate request in PLAN")
            for request_id, row in plans.items():
                begin, end = row["token_range"]
                table = blocks(row["block_table"])
                prior = requests.get(request_id)
                if request_id in finished: errors.append("scheduled finished request")
                if begin < 0 or end <= begin or begin != row["computed_tokens_before"] or end - begin != row["scheduled_tokens"]:
                    errors.append(f"invalid range {request_id}")
                if prior is None and begin != 0: errors.append(f"nonzero initial frontier {request_id}")
                if prior and (prior["computed"] != begin or prior["generated"] != row["generated_tokens_before"]):
                    errors.append(f"discontinuous request frontier {request_id}")
                if table is None or not row["block_table"] or len(row["block_table"][0]) < (end + block_size - 1) // block_size:
                    errors.append(f"invalid block table {request_id}")
                    requests.setdefault(request_id, {})["blocks"] = set()
                    continue
                if prior and not prior["blocks"].issubset(table): errors.append("changed active block mapping")
                for block in table:
                    if block in owners and owners[block] != request_id: errors.append("duplicate block ownership")
                    owners[block] = request_id
                requests.setdefault(request_id, {})["blocks"] = table
            phase = "PLAN"
        elif kind == "MODEL_EXECUTE_BEGIN" and phase == "PLAN" and iteration == expected:
            phase = "BEGIN"
        elif kind == "MODEL_EXECUTE_COMPLETE" and phase == "BEGIN" and iteration == expected:
            phase = "COMPLETE"
        elif kind == "RESULT" and phase == "COMPLETE" and iteration == expected:
            result = {row["request_id"]: row for row in event["requests"]}
            if set(plans) != set(result) or len(result) != len(event["requests"]): errors.append("mismatched request identities")
            released = {row["request_id"]: row for row in event["released"]}
            if len(released) != len(event["released"]): errors.append("duplicate release")
            for request_id, planned in plans.items():
                row = result.get(request_id)
                if row is None: continue
                if row["computed_tokens_after"] != planned["token_range"][1]: errors.append(f"inconsistent computed frontier {request_id}")
                if row["generated_tokens_total"] != planned["generated_tokens_before"] + len(row["generated_token_ids"]): errors.append("inconsistent generated count")
                if row["finished"] != (request_id in released): errors.append("missing or contradictory release")
                if row["finished"]:
                    terminal = released.get(request_id, {}).get("terminal_state", {})
                    if terminal.get("source") != "free_hook" or terminal.get("computed_tokens") != row["computed_tokens_after"] or terminal.get("generated_tokens") != row["generated_tokens_total"] or not terminal.get("finished"):
                        errors.append("inconsistent terminal state")
                    table = blocks(released.get(request_id, {}).get("block_table", []))
                    if table != requests[request_id]["blocks"]: errors.append("incorrect release")
                    for block in table or (): owners.pop(block, None)
                    finished.add(request_id)
                elif blocks(row.get("block_table") or []) != requests[request_id]["blocks"]:
                    errors.append("unexpected active block table")
                requests[request_id].update(computed=row["computed_tokens_after"], generated=row["generated_tokens_total"])
            phase, expected = "SESSION", expected + 1
        else:
            errors.append(f"unexpected event order {kind}")
    if phase != "SESSION": errors.append("incomplete iteration")
    if owners: errors.append("leaked logical block ownership")
    if any(request_id not in finished for request_id in requests): errors.append("unfinished request at end of stream")
    return errors


if __name__ == "__main__":
    import sys
    errors = validate(load(sys.argv[1]))
    print("PASS" if not errors else "FAIL: " + "; ".join(errors))
    raise SystemExit(bool(errors))
