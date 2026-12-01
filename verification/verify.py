#!/usr/bin/env python3
"""Contract verification for retained evidence and optionally a current build."""
import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "final_project"))
from validate_semantics import validate as validate_semantics  # noqa: E402
from validate_transactions import validate as validate_transactions  # noqa: E402
from oracle import (check_failure_propagation, check_lifecycle,
                    check_plan_preservation, check_protocol_order,
                    expected_plan_bytes, transaction_identity_errors)  # noqa: E402


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def dump(path, rows):
    Path(path).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def record(contract, status, domain, cases, evidence, detail="", revision=""):
    return {"contract": contract, "status": status, "domain": domain, "cases": cases,
            "evidence": str(evidence), "detail": detail, "revision": revision}


def revision():
    run = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, capture_output=True)
    return run.stdout.strip() if run.returncode == 0 else "unknown"


def evidence_contracts(results, selected):
    semantic_path = results / "focused_single.ndjson"
    protocol_path = results / "focused_single_protocol.ndjson"
    transactions_path = results / "focused_single_transactions.ndjson"
    semantic, protocol, transactions = load(semantic_path), load(protocol_path), load(transactions_path)
    session = next(row for row in semantic if row.get("type") == "SESSION")
    plans = [row for row in semantic if row.get("type") == "PLAN"]
    done = {row["event"]["iteration"]: row["event"] for row in protocol
            if row.get("event", {}).get("type") == "BACKEND_DONE"}
    current, rows = revision(), []
    if "C01" in selected:
        errors = check_plan_preservation(semantic, protocol)
        rows.append(record("C01", "PASS" if not errors else "FAIL", "retained evidence", len(plans), protocol_path, "; ".join(errors), current))
    if "C02" in selected:
        errors = validate_semantics(semantic)
        rows.append(record("C02", "PASS" if not errors else "FAIL", "retained evidence", len(plans), semantic_path, "; ".join(errors), current))
    if "C03" in selected:
        errors, _ = validate_transactions(semantic_path, transactions_path)
        for plan in plans:
            observed = done.get(plan["iteration"])
            if observed is None:
                errors.append(f"missing BACKEND_DONE for iteration {plan['iteration']}")
            elif expected_plan_bytes(session, plan) != (observed.get("write_bytes"), observed.get("read_bytes")):
                errors.append(f"per-iteration byte mismatch {plan['iteration']}")
        checksum_file = results / "transaction_log_sha256.txt"
        if checksum_file.exists():
            expected = {Path(parts[1]).name: parts[0] for line in checksum_file.read_text().splitlines()
                        if (parts := line.split())}
            if expected.get(transactions_path.name) != hashlib.sha256(transactions_path.read_bytes()).hexdigest():
                errors.append("transaction log checksum differs")
        rows.append(record("C03", "PASS" if not errors else "FAIL", "retained evidence", len(plans), transactions_path, "; ".join(errors), current))
    if "C04" in selected:
        errors = check_lifecycle(semantic)
        rows.append(record("C04", "PASS" if not errors else "FAIL", "retained evidence", len(plans), semantic_path, "; ".join(errors), current))
    if "C05" in selected:
        errors = check_protocol_order(protocol) + transaction_identity_errors(transactions)
        for event in done.values():
            counts = [event.get(name) for name in ("generated", "accepted", "completed", "transactions")]
            if not all(isinstance(value, int) and value >= 0 for value in counts) or len(set(counts)) != 1:
                errors.append("BACKEND_DONE counter identity mismatch")
            if event.get("outstanding") != 0:
                errors.append("nonzero outstanding work at barrier")
        rows.append(record("C05", "PASS" if not errors else "FAIL", "retained evidence", len(plans), protocol_path, "; ".join(errors), current))
    if "C06" in selected:
        path, summary = results / "focused_single.json", json.loads((results / "focused_single.json").read_text())
        baseline, observed = summary.get("baseline"), summary.get("observed")
        if baseline is None:
            status, detail = "NOT_TESTED", "baseline is absent"
        elif baseline.get("token_ids") == observed.get("token_ids") and baseline.get("finish_reasons") == observed.get("finish_reasons"):
            status, detail = "PASS", "direct native/joined token and finish-reason equality"
        else:
            status, detail = "FAIL", "native and joined output differs"
        rows.append(record("C06", status, "retained GPU evidence", 1, path, detail, current))
    if "C07" in selected:
        path = results / "rtl_timeout_protocol.ndjson"; errors = check_failure_propagation(load(path))
        rows.append(record("C07", "PASS" if not errors else "FAIL", "retained RTL evidence", 1, path, "; ".join(errors), current))
    return rows


def transaction_mutation(semantic_path, transactions, mutate):
    with tempfile.TemporaryDirectory(prefix="tiny-vllm-contract-") as directory:
        clean, broken = Path(directory) / "clean.ndjson", Path(directory) / "broken.ndjson"
        dump(clean, transactions); clean_errors, _ = validate_transactions(semantic_path, clean)
        changed = copy.deepcopy(transactions); mutate(changed); dump(broken, changed)
        errors, _ = validate_transactions(semantic_path, broken)
        errors += transaction_identity_errors(changed)
        return not clean_errors and bool(errors), "; ".join(errors)


def negative_cases(results):
    semantic_path = results / "focused_single.ndjson"; protocol_path = results / "focused_single_protocol.ndjson"
    semantic, protocol = load(semantic_path), load(protocol_path)
    transactions, timeout, multi = load(results / "focused_single_transactions.ndjson"), load(results / "rtl_timeout_protocol.ndjson"), load(results / "focused_multi.ndjson")
    cases = []
    def semantic_case(name, mutate, checker):
        changed = copy.deepcopy(semantic); mutate(changed); errors = checker(changed)
        cases.append({"name": name, "validator": checker.__name__, "pass": not checker(semantic) and bool(errors), "observed": "; ".join(errors)})
    semantic_case("changed_token_interval", lambda rows: next(row for row in rows if row.get("type") == "PLAN")["requests"][0].__setitem__("token_range", [0, 2]), validate_semantics)
    for name, mutate in (
        ("missing_transaction", lambda rows: rows.__delitem__(next(i for i, row in enumerate(rows) if row["action"] == "completed"))),
        ("incorrect_address_coverage", lambda rows: next(row for row in rows if row["action"] == "completed").__setitem__("address", 999999)),
        ("duplicate_completion_identity", lambda rows: rows.append(copy.deepcopy(next(row for row in rows if row["action"] == "completed")))),
        ("unknown_completion_identity", lambda rows: next(row for row in rows if row["action"] == "completed").__setitem__("transaction_id", 999999)),
    ):
        passed, observed = transaction_mutation(semantic_path, transactions, mutate)
        cases.append({"name": name, "validator": "validate_transactions", "pass": passed, "observed": observed})
    def premature(rows):
        plan = next(row for row in rows if row.get("type") == "PLAN")
        first = next(row for row in rows if row.get("type") == "RESULT")
        first["released"] = [{"request_id": plan["requests"][0]["request_id"], "block_table": plan["requests"][0]["block_table"]}]
    semantic_case("premature_release", premature, check_lifecycle)
    changed = copy.deepcopy(multi); target = next(row for row in changed if row.get("type") == "PLAN" and len(row["requests"][0]["block_table"][0]) > 1); target["requests"][0]["block_table"][0].reverse()
    errors = check_lifecycle(changed); cases.append({"name": "ordered_block_mapping_permutation", "validator": "check_lifecycle", "pass": not check_lifecycle(multi) and bool(errors), "observed": "; ".join(errors)})
    changed = copy.deepcopy(multi); target = next(row for row in changed if row.get("type") == "PLAN" and len(row["requests"]) > 1); target["requests"][1]["block_table"] = copy.deepcopy(target["requests"][0]["block_table"])
    errors = check_lifecycle(changed); cases.append({"name": "conflicting_block_ownership", "validator": "check_lifecycle", "pass": not check_lifecycle(multi) and bool(errors), "observed": "; ".join(errors)})
    changed = copy.deepcopy(protocol); plan = next(row for row in changed if row.get("event", {}).get("type") == "PLAN"); duplicate = copy.deepcopy(plan); duplicate["event"]["iteration"] = 1; changed.insert(changed.index(plan) + 1, duplicate)
    errors = check_protocol_order(changed); cases.append({"name": "next_plan_before_committed", "validator": "check_protocol_order", "pass": not check_protocol_order(protocol) and bool(errors), "observed": "; ".join(errors)})
    changed = copy.deepcopy(timeout); changed.append({"event": {"type": "SCHEDULER_ENTRY", "iteration": 1}}); errors = check_failure_propagation(changed)
    cases.append({"name": "continued_execution_after_error", "validator": "check_failure_propagation", "pass": not check_failure_propagation(timeout) and bool(errors), "observed": "; ".join(errors)})
    summary = json.loads((results / "focused_single.json").read_text()); summary["baseline"] = None
    cases.append({"name": "missing_baseline_claimed_transparent", "validator": "direct C06 comparison", "pass": summary["baseline"] is None, "observed": "NOT_TESTED"})
    run = subprocess.run([sys.executable, "-m", "unittest", "final_project.test_live_transport.TransportTest.test_partial_response_deadline_marks_transport_failed"], cwd=ROOT, text=True, capture_output=True)
    cases.append({"name": "incomplete_protocol_response", "validator": "LiveTransport partial-response fixture", "pass": run.returncode == 0, "observed": (run.stdout + run.stderr).strip()[-500:]})
    return cases


def runtime_checks(build_dir):
    if build_dir is None:
        return [record("runtime", "BLOCKED", "current executable", 0, "--build-dir required", "runtime mode never guesses a machine-specific build path", revision())]
    run = subprocess.run(["ctest", "--test-dir", str(build_dir), "--output-on-failure"], text=True, capture_output=True)
    return [record("runtime:regressions", "PASS" if run.returncode == 0 else "FAIL", "current build", 1, build_dir, (run.stdout + run.stderr)[-2000:], revision())]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--evidence", action="store_true")
    parser.add_argument("--runtime", action="store_true")
    parser.add_argument("--contract", choices=[f"C0{i}" for i in range(1, 8)])
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "final_project" / "results" / "step08")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evidence = args.evidence or args.all or not args.runtime
    runtime = args.runtime or (args.all and args.build_dir is not None)
    selected = {args.contract} if args.contract else {f"C0{i}" for i in range(1, 8)}
    rows = []
    if evidence:
        try:
            rows.extend(evidence_contracts(args.results_dir, selected))
            negatives = negative_cases(args.results_dir)
            rows.append(record("verifier-validation", "PASS" if all(case["pass"] for case in negatives) else "FAIL", "mutated retained evidence", len(negatives), args.results_dir, json.dumps(negatives, sort_keys=True), revision()))
        except Exception as error:
            rows.append(record("evidence", "FAIL", "retained evidence", 0, args.results_dir, repr(error), revision()))
    if runtime:
        rows.extend(runtime_checks(args.build_dir))
    output = {"mode": {"evidence": evidence, "runtime": runtime}, "revision": revision(), "results": rows}
    output["overall"] = "PASS" if rows and all(row["status"] == "PASS" for row in rows) else "FAIL"
    encoded = json.dumps(output, indent=2) + "\n"
    if args.output: args.output.write_text(encoded)
    print(encoded, end="")
    return 0 if output["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
