"""Small, dependency-free validator for the supported semantic stream."""
import json


def load(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def blocks(table):
    return {(group, block) for group, group_blocks in enumerate(table)
            for block in group_blocks}


def validate(events):
    errors, state, expected_iteration = [], None, 0
    requests, owners, finished = {}, {}, set()
    sessions = [event for event in events if event.get("type") == "SESSION"]
    if len(sessions) != 1 or not events or events[0] is not sessions[0]:
        return ["stream must start with exactly one SESSION"]
    block_size = sessions[0]["block_size"]
    for event in events[1:]:
        kind, iteration = event.get("type"), event.get("iteration")
        if kind == "SESSION":
            errors.append("duplicate SESSION")
        elif kind == "PLAN":
            if state is not None or iteration != expected_iteration:
                errors.append("unexpected PLAN ordering")
            state = {row["request_id"]: row for row in event["requests"]}
            if len(state) != len(event["requests"]):
                errors.append("duplicate request in PLAN")
            for request_id, row in state.items():
                begin, end = row["token_range"]
                if request_id in finished:
                    errors.append("scheduled finished request")
                if row["computed_tokens_before"] != begin or end - begin != row["scheduled_tokens"] or end <= begin:
                    errors.append(f"invalid range {request_id}")
                prior = requests.get(request_id)
                if prior is None and begin != 0:
                    errors.append(f"nonzero initial frontier {request_id}")
                if prior and (prior["computed"] != begin or prior["generated"] != row["generated_tokens_before"]):
                    errors.append(f"discontinuous request frontier {request_id}")
                required = (end + block_size - 1) // block_size
                table = row["block_table"]
                if not table or len(table[0]) < required:
                    errors.append(f"insufficient block table {request_id}")
                for block in blocks(table):
                    if block in owners and owners[block] != request_id:
                        errors.append("duplicate block ownership")
                    owners[block] = request_id
        elif kind == "MODEL_EXECUTE_BEGIN":
            if state is None or iteration != expected_iteration:
                errors.append("unexpected MODEL_EXECUTE_BEGIN")
            elif state is not None:
                state = {"plan": state, "begun": True}
        elif kind == "MODEL_EXECUTE_COMPLETE":
            if not isinstance(state, dict) or "plan" not in state or not state.get("begun") or iteration != expected_iteration:
                errors.append("unexpected MODEL_EXECUTE_COMPLETE")
            else:
                state["complete"] = True
        elif kind == "RESULT":
            if not isinstance(state, dict) or "plan" not in state or not state.get("complete") or iteration != expected_iteration:
                errors.append("unexpected RESULT")
                continue
            plan, result = state["plan"], {row["request_id"]: row for row in event["requests"]}
            if set(plan) != set(result) or len(result) != len(event["requests"]):
                errors.append("mismatched request identities")
            for request_id, planned in plan.items():
                row = result.get(request_id)
                if row is None:
                    continue
                if row["computed_tokens_after"] != planned["token_range"][1]:
                    errors.append(f"inconsistent computed frontier {request_id}")
                if row["generated_tokens_total"] != planned["generated_tokens_before"] + len(row["generated_token_ids"]):
                    errors.append("inconsistent generated count")
                if not row["finished"] and row.get("block_table") != planned["block_table"]:
                    errors.append("unexpected active block table")
                requests[request_id] = {"computed": row["computed_tokens_after"],
                                        "generated": row["generated_tokens_total"]}
                if row["finished"]:
                    finished.add(request_id)
            for release in event["released"]:
                request_id, released = release["request_id"], blocks(release["block_table"])
                row = result.get(request_id)
                if row is None or not row["finished"] or release["terminal_state"]["source"] != "free_hook":
                    errors.append("incorrect release")
                    continue
                owned = {block for block, owner in owners.items() if owner == request_id}
                if released != owned:
                    errors.append("incorrect release")
                for block in released:
                    owners.pop(block, None)
            state = None
            expected_iteration += 1
        else:
            errors.append(f"unexpected event {kind}")
    if state is not None:
        errors.append("incomplete iteration")
    if owners:
        errors.append("leaked logical block ownership")
    if requests and any(request_id not in finished for request_id in requests):
        errors.append("unfinished request at end of stream")
    return errors


if __name__ == "__main__":
    import sys
    errors = validate(load(sys.argv[1]))
    print("PASS" if not errors else "FAIL: " + "; ".join(errors))
    raise SystemExit(bool(errors))
