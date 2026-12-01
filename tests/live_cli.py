"""Focused NDJSON protocol checks for the persistent tiny-vLLM live process."""
import json
import pathlib
import subprocess
import sys


def session(limit=100):
    return {"type": "SESSION", "num_attention_layers": 1, "num_kv_heads": 1,
            "head_dim": 1, "kv_element_bytes": 2, "block_size": 4,
            "transaction_bytes": 16, "max_outstanding": 1, "max_backend_cycles": limit}


def plan(iteration=0):
    return {"type": "PLAN", "iteration": iteration, "requests": [{"request_id": "A",
            "prompt_tokens": 1, "token_range": [0, 1], "block_table": [[0]]}]}


def run(executable, messages, code):
    process = subprocess.run([str(executable)], input="".join(json.dumps(row) + "\n" for row in messages),
                             capture_output=True, text=True, timeout=10)
    assert process.returncode == code, (process.stdout, process.stderr)
    return [json.loads(line) for line in process.stdout.splitlines()]


def main():
    executable = pathlib.Path(sys.argv[1])
    complete = {"type": "RESULT", "iteration": 0,
                "completions": [{"request_id": "A", "block_table": [[0]]}]}
    normal = run(executable, [session(), plan(), complete, {"type": "CLOSE"}], 0)
    assert [row["type"] for row in normal] == ["READY", "BACKEND_DONE", "COMMITTED", "CLOSED"]
    assert normal[1]["outstanding"] == 0
    failures = [
        [session(), complete],
        [session(), plan(1)],
        [session(), plan(), plan(1)],
        [session(), plan(), {"type": "RESULT", "iteration": 0, "completions": []}, {"type": "CLOSE"}],
        [session(1), plan()],
        [{"type": "PLAN"}],
    ]
    for case in failures:
        output = run(executable, case, 3)
        assert output[-1]["type"] == "ERROR", output
    print("live protocol: normal lifecycle, ordering, close, malformed input and timeout failures passed")


if __name__ == "__main__":
    main()
