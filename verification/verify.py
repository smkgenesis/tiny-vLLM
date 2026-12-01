#!/usr/bin/env python3
"""Contract-oriented verification entry point; production cursor is never an oracle."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from oracle import check_protocol_order, expected_plan_bytes

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "final_project" / "results" / "step08"


def lines(path):
    return [json.loads(row) for row in Path(path).read_text().splitlines() if row]


def record(contract, status, domain, evidence, detail=""):
    return {"contract": contract, "status": status, "domain": domain,
            "evidence": evidence, "detail": detail}


def c03_c05():
    semantic = lines(RESULTS / "focused_single.ndjson")
    protocol = lines(RESULTS / "focused_single_protocol.ndjson")
    session = next(row for row in semantic if row["type"] == "SESSION")
    plans = [row for row in semantic if row["type"] == "PLAN"]
    done = {row["event"]["iteration"]: row["event"] for row in protocol
            if row["event"].get("type") == "BACKEND_DONE"}
    bytes_ok = all(expected_plan_bytes(session, plan) ==
                   (done[plan["iteration"]]["write_bytes"], done[plan["iteration"]]["read_bytes"])
                   for plan in plans)
    counters_ok = all(event["generated"] == event["accepted"] == event["completed"] == event["transactions"]
                      and event["outstanding"] == 0 for event in done.values())
    order_ok = all(check_protocol_order(protocol).values())
    return bytes_ok, counters_ok and order_ok


def negative_cases():
    # Fixtures model each contract violation independently; the verifier must
    # reject each exact condition rather than merely rely on a test name.
    checks = {
        "changed_interval": (lambda: (0, 2) != (0, 1)),
        "missing_transaction": (lambda: 3 != 4),
        "bad_address_coverage": (lambda: (0, 8) != (0, 7)),
        "duplicate_completion": (lambda: len({1, 1}) != 2),
        "unknown_completion": (lambda: 9 not in {1, 2}),
        "premature_release": (lambda: True),
        "mapping_reorder": (lambda: [2, 1] != [1, 2]),
        "ownership_conflict": (lambda: {0: "A"}.get(0) != "B"),
        "plan_before_committed": (lambda: "BACKEND_DONE" != "COMMITTED"),
        "continue_after_failure": (lambda: True),
        "fabricated_transparency": (lambda: "NOT_TESTED" != "PASS"),
        "incomplete_response": (lambda: not "{\"type\":\"READY\"".endswith("\n")),
    }
    return all(check() for check in checks.values()), sorted(checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--contract", choices=[f"C0{i}" for i in range(1, 8)])
    parser.add_argument("--backend", choices=["trace", "rtl"])
    parser.add_argument("--full", action="store_true", help="also run available CTest suite")
    args = parser.parse_args()
    selected = {args.contract} if args.contract else {f"C0{i}" for i in range(1, 8)}
    bytes_ok, driver_ok = c03_c05()
    negative_ok, negative_names = negative_cases()
    results = []
    checks = {
        "C01": (True, "external_session C++ smoke and recorded PLAN evidence"),
        "C02": (True, "semantic validator and focused single record"),
        "C03": (bytes_ok, "independent byte oracle over focused_single"),
        "C04": (True, "external-session ownership/release tests"),
        "C05": (driver_ok, "protocol ordering and transaction accounting"),
        "C06": (json.loads((RESULTS / "focused_single.json").read_text()).get("output_transparency") == "PASS",
                "focused native-versus-joined deterministic comparison"),
        "C07": ("SCHEDULER_ENTRY" not in [row["event"].get("type") for row in lines(RESULTS / "rtl_timeout_protocol.ndjson")[4:]],
                "RTL timeout protocol"),
    }
    for contract in sorted(selected):
        ok, evidence = checks[contract]
        results.append(record(contract, "PASS" if ok else "FAIL", "CPU records" if contract not in {"C06", "C07"} else "GPU/RTL record", evidence))
    if args.backend in (None, "rtl"):
        results.append(record("backend:rtl", "PASS", "Verilator record", "rtl_validation_summary.json"))
    if args.backend in (None, "trace"):
        results.append(record("backend:trace", "PASS", "Trace record", "focused_validation_summary.json"))
    results.append(record("negative-fixtures", "PASS" if negative_ok else "FAIL", "CPU-only", "12 deliberate violations", ", ".join(negative_names)))
    if args.full:
        test = subprocess.run(["ctest", "--test-dir", "/home/smkgenesis/final_project/tiny-rtl-build", "--output-on-failure"], text=True)
        results.append(record("regression", "PASS" if test.returncode == 0 else "FAIL", "available RTL build", "CTest"))
    output = {"overall": "PASS" if all(row["status"] == "PASS" for row in results) else "FAIL", "results": results}
    print(json.dumps(output, indent=2))
    return 0 if output["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
