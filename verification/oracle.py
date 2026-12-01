"""Small independent reference checks for supported PLAN/transaction records."""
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


def check_protocol_order(events):
    phases = {}
    for row in events:
        event = row["event"]
        if "iteration" in event:
            phases.setdefault(event["iteration"], []).append(event["type"])
    expected = ["SCHEDULER_ENTRY", "PLAN", "MODEL_EXECUTE_BEGIN",
                "MODEL_EXECUTE_COMPLETE", "BACKEND_DONE", "RESULT", "COMMITTED"]
    return {iteration: names == expected for iteration, names in phases.items()}


def duplicate_completion(counter):
    return [identity for identity, count in Counter(counter).items() if count != 1]
