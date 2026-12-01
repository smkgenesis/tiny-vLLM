#!/usr/bin/env python3
"""Replay observed plans after inference: an explicitly non-gating control."""
import argparse
import json
import time
from pathlib import Path

from live_transport import LiveTransport


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--semantic-log", required=True)
    parser.add_argument("--live-executable", required=True)
    parser.add_argument("--protocol-log", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--backend-delay-ms", type=int, default=0)
    parser.add_argument("--transaction-bytes", type=int, default=4096)
    parser.add_argument("--max-backend-cycles", type=int, default=10_000_000)
    args = parser.parse_args()
    source = records(args.semantic_log)
    session = next(event for event in source if event["type"] == "SESSION")
    plans = [event for event in source if event["type"] == "PLAN"]
    results = {event["iteration"]: event for event in source if event["type"] == "RESULT"}
    start = time.monotonic_ns()
    transport = LiveTransport(args.live_executable, args.protocol_log,
                              transaction_bytes=args.transaction_bytes,
                              max_backend_cycles=args.max_backend_cycles,
                              backend_delay_ms=args.backend_delay_ms)
    try:
        transport.start(session)
        for plan in plans:
            transport.submit_plan(plan)
            transport.wait_backend_done(plan["iteration"])
            transport.result(results[plan["iteration"]])
        transport.close()
    except Exception:
        transport.abort()
        raise
    end = time.monotonic_ns()
    result = {"mode": "non_gating_recorded_replay", "model_completed_before_backend": True,
              "iterations": len(plans), "backend_delay_ms": args.backend_delay_ms,
              "backend_replay_ns": end - start, "bytes_sent": transport.bytes_sent,
              "bytes_received": transport.bytes_received}
    Path(args.summary).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
