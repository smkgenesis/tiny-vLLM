"""Independent, deliberately small reference checks for retained live records.

Nothing in this module imports the production C++ transaction generator. It is
therefore suitable for checking evidence emitted by a different revision.
"""
from collections import Counter


def expected_plan_bytes(session, plan):
    token_bytes = (2 * session["num_attention_layers"] * session["num_kv_heads"]
                   * session["head_dim"] * session["kv_element_bytes"])
    write = read = 0
    for request in plan["requests"]:
        begin, end = request["token_range"]
        write += (end - begin) * token_bytes
        if begin >= request["prompt_tokens"]:
            read += end * token_bytes
    return write, read


def protocol_iterations(rows):
    values = {}
    for row in rows:
        event = row.get("event", {})
        if isinstance(event.get("iteration"), int):
            values.setdefault(event["iteration"], []).append(event)
    return values


def check_protocol_order(rows):
    """Check joined protocol order and cross-iteration admission."""
    failures, phases = [], protocol_iterations(rows)
    expected = ["SCHEDULER_ENTRY", "PLAN", "MODEL_EXECUTE_BEGIN",
                "MODEL_EXECUTE_COMPLETE", "BACKEND_DONE", "RESULT", "COMMITTED"]
    if not phases:
        return ["protocol contains no iterations"]
    for iteration, events in phases.items():
        names = [event.get("type") for event in events]
        if names != expected:
            failures.append(f"iteration {iteration} protocol order is {names}, expected {expected}")
    committed = {}
    for row in rows:
        timestamp, event = row.get("monotonic_ns"), row.get("event", {})
        if event.get("type") == "COMMITTED":
            committed[event.get("iteration")] = timestamp
        if event.get("type") == "SCHEDULER_ENTRY" and event.get("iteration", 0) > 0:
            previous = event["iteration"] - 1
            if previous not in committed or timestamp < committed[previous]:
                failures.append(f"iteration {event['iteration']} admitted before {previous} committed")
    return failures


def _plan_key(row):
    return (row["request_id"], row["prompt_tokens"], tuple(row["token_range"]),
            tuple(tuple(group) for group in row["block_table"]))


def check_plan_preservation(semantic_rows, protocol_rows):
    """Compare authoritative PLAN records to the exact PLAN sent over IPC."""
    semantic, protocol, failures = {}, {}, []
    for row in semantic_rows:
        if row.get("type") == "PLAN":
            key = row.get("iteration")
            if key in semantic:
                failures.append(f"duplicate semantic PLAN {key}")
            semantic[key] = row
    for row in protocol_rows:
        event = row.get("event", {})
        if event.get("type") == "PLAN":
            key = event.get("iteration")
            if key in protocol:
                failures.append(f"duplicate protocol PLAN {key}")
            protocol[key] = event
    if set(semantic) != set(protocol):
        return failures + ["semantic/protocol PLAN iteration sets differ"]
    if not semantic:
        return failures + ["no PLAN records"]
    for iteration in sorted(semantic):
        left, right = semantic[iteration], protocol[iteration]
        if [_plan_key(value) for value in left.get("requests", [])] != [_plan_key(value) for value in right.get("requests", [])]:
            failures.append(f"PLAN {iteration} request, range, prompt boundary, or ordered blocks changed")
    return failures


def check_lifecycle(rows):
    """Read-only ownership ledger for the supported no-sharing evidence scope."""
    owners, mappings, finished, plans, errors = {}, {}, set(), {}, []
    for row in rows:
        if row.get("type") == "PLAN":
            plans = {item["request_id"]: item for item in row.get("requests", [])}
            if len(plans) != len(row.get("requests", [])):
                errors.append("duplicate request in PLAN")
            for request_id, plan in plans.items():
                table = tuple(tuple(group) for group in plan.get("block_table", []))
                flat = [(group, block) for group, values in enumerate(table) for block in values]
                if request_id in finished:
                    errors.append(f"finished request {request_id} scheduled")
                if len(flat) != len(set(flat)):
                    errors.append(f"duplicate block in {request_id} mapping")
                # A vLLM request may append blocks as it grows, but existing
                # logical positions must remain ordered and unchanged.
                if request_id in mappings and (len(table) != len(mappings[request_id]) or any(
                        table[group][:len(previous)] != previous
                        for group, previous in enumerate(mappings[request_id]))):
                    errors.append(f"active mapping reordered or changed for {request_id}")
                for block in flat:
                    if block in owners and owners[block] != request_id:
                        errors.append(f"conflicting owner for block {block}")
                    owners[block] = request_id
                mappings[request_id] = table
        elif row.get("type") == "RESULT":
            results = {item["request_id"]: item for item in row.get("requests", [])}
            if set(results) != set(plans):
                errors.append("RESULT request identities differ from PLAN")
            releases = {item["request_id"]: item for item in row.get("released", [])}
            if len(releases) != len(row.get("released", [])):
                errors.append("duplicate release")
            for request_id, item in releases.items():
                result = results.get(request_id, {})
                if not result.get("finished"):
                    errors.append(f"premature release of active request {request_id}")
                table = tuple(tuple(group) for group in item.get("block_table", []))
                if table != mappings.get(request_id):
                    errors.append(f"incorrect release mapping for {request_id}")
                for group, values in enumerate(table):
                    for block in values:
                        if owners.get((group, block)) != request_id:
                            errors.append(f"release of unowned block {(group, block)}")
                        owners.pop((group, block), None)
                mappings.pop(request_id, None)
                finished.add(request_id)
    if owners:
        errors.append("logical block ownership leaked")
    return errors


def check_failure_propagation(rows):
    events = [row.get("event", {}) for row in rows]
    failures = [index for index, event in enumerate(events) if event.get("type") == "ERROR"]
    if len(failures) != 1:
        return ["expected exactly one ERROR event"]
    index = failures[0]
    plans = [event for event in events[:index] if event.get("type") == "PLAN"]
    if not plans:
        return ["ERROR has no admitted PLAN"]
    later = [event.get("type") for event in events[index + 1:]]
    prohibited = {"RESULT", "COMMITTED", "SCHEDULER_ENTRY", "CLOSED"}
    if prohibited.intersection(later):
        return [f"failure of iteration {plans[-1].get('iteration')} continued with {later}"]
    return []


def transaction_identity_errors(rows):
    values = {name: [] for name in ("generated", "accepted", "completed")}
    for row in rows:
        action = row.get("action")
        if action in values:
            # Transaction logs are deliberately wire-format records, not the
            # in-process MemoryRequest object used by the C++ driver.
            values[action].append(row.get("transaction_id"))
    errors = []
    for action, identities in values.items():
        if None in identities or len(identities) != len(set(identities)):
            errors.append(f"{action} identities are missing or duplicate")
    if not errors and not (set(values["generated"]) == set(values["accepted"]) == set(values["completed"])):
        errors.append("generated, accepted, and completed identity sets differ")
    if not values["generated"]:
        errors.append("transaction stream is empty")
    return errors


def duplicate_completion(counter):
    return [identity for identity, count in Counter(counter).items() if count != 1]
