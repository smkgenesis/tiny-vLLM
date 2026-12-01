#!/usr/bin/env python3
"""Contract verification for retained evidence and optionally a current build."""
import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "final_project"))
from validate_semantics import validate as validate_semantics  # noqa: E402
from validate_transactions import validate as validate_transactions  # noqa: E402
from oracle import (check_failure_propagation, check_lifecycle,
                    check_plan_preservation, check_protocol_order,
                    check_transparency, expected_plan_bytes,
                    transaction_dependency_errors, transaction_identity_errors)  # noqa: E402


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def dump(path, rows):
    Path(path).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def record(contract, status, domain, cases, evidence, detail="", revision="", evidence_revision=None,
           executable_revision=None):
    return {"contract": contract, "status": status, "domain": domain, "cases": cases,
            "evidence": str(evidence), "detail": detail, "verifier_revision": revision,
            "evidence_producing_revision": evidence_revision,
            "executable_revision": executable_revision}


def revision():
    run = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, capture_output=True)
    return run.stdout.strip() if run.returncode == 0 else "unknown"


def evidence_revision(session):
    # Step 08 did not embed the tiny-vLLM source SHA in its session record.
    # Keep that absence visible; vLLM's separately pinned revision is useful
    # provenance but is not a substitute for the project source revision.
    return {"tiny_vllm": "NOT_RECORDED", "vllm": session.get("vllm_revision")}


def protocol_boundaries(protocol):
    kinds = [row.get("event", {}).get("type") for row in protocol]
    errors = []
    if kinds.count("SESSION") != 1 or kinds.count("READY") != 1:
        errors.append("missing or duplicate SESSION/READY boundary")
    if kinds.count("CLOSE") != 1 or kinds.count("CLOSED") != 1:
        errors.append("missing or duplicate CLOSE/CLOSED boundary")
    if not errors and not (kinds.index("SESSION") < kinds.index("READY") < kinds.index("CLOSE") < kinds.index("CLOSED")):
        errors.append("invalid protocol boundary order")
    return errors


def evidence_contracts(results, selected):
    semantic_path = results / "focused_single.ndjson"
    protocol_path = results / "focused_single_protocol.ndjson"
    transactions_path = results / "focused_single_transactions.ndjson"
    semantic, protocol, transactions = load(semantic_path), load(protocol_path), load(transactions_path)
    session = next(row for row in semantic if row.get("type") == "SESSION")
    plans = [row for row in semantic if row.get("type") == "PLAN"]
    done = {row["event"]["iteration"]: row["event"] for row in protocol
            if row.get("event", {}).get("type") == "BACKEND_DONE"}
    current, rows, produced = revision(), [], evidence_revision(session)
    if "C01" in selected:
        errors = check_plan_preservation(semantic, protocol)
        errors += protocol_boundaries(protocol)
        rows.append(record("C01", "PASS" if not errors else "FAIL", "retained evidence", len(plans), protocol_path, "; ".join(errors), current, produced))
    if "C02" in selected:
        errors = validate_semantics(semantic)
        rows.append(record("C02", "PASS" if not errors else "FAIL", "retained evidence", len(plans), semantic_path, "; ".join(errors), current, produced))
    if "C03" in selected:
        errors, _ = validate_transactions(semantic_path, transactions_path)
        for plan in plans:
            observed = done.get(plan["iteration"])
            if observed is None:
                errors.append(f"missing BACKEND_DONE for iteration {plan['iteration']}")
            elif expected_plan_bytes(session, plan) != (observed.get("write_bytes"), observed.get("read_bytes")):
                errors.append(f"per-iteration byte mismatch {plan['iteration']}")
        checksum_file = results / "transaction_log_sha256.txt"
        if not checksum_file.exists():
            errors.append("required transaction checksum manifest is missing")
        else:
            expected = {Path(parts[1]).name: parts[0] for line in checksum_file.read_text().splitlines()
                        if (parts := line.split())}
            if expected.get(transactions_path.name) != hashlib.sha256(transactions_path.read_bytes()).hexdigest():
                errors.append("transaction log checksum differs")
        rows.append(record("C03", "PASS" if not errors else "FAIL", "retained evidence", len(plans), transactions_path, "; ".join(errors), current, produced))
    if "C04" in selected:
        errors = check_lifecycle(semantic)
        rows.append(record("C04", "PASS" if not errors else "FAIL", "retained evidence", len(plans), semantic_path, "; ".join(errors), current, produced))
    if "C05" in selected:
        errors = (check_protocol_order(protocol) + transaction_identity_errors(transactions) +
                  transaction_dependency_errors(transactions))
        for event in done.values():
            counts = [event.get(name) for name in ("generated", "accepted", "completed", "transactions")]
            if not all(isinstance(value, int) and value >= 0 for value in counts) or len(set(counts)) != 1:
                errors.append("BACKEND_DONE counter identity mismatch")
            if event.get("outstanding") != 0:
                errors.append("nonzero outstanding work at barrier")
        rows.append(record("C05", "PASS" if not errors else "FAIL", "retained evidence", len(plans), protocol_path, "; ".join(errors), current, produced))
    if "C06" in selected:
        path, summary = results / "focused_single.json", json.loads((results / "focused_single.json").read_text())
        status, detail = check_transparency(summary)
        rows.append(record("C06", status, "retained GPU evidence", 1, path, detail, current, produced))
    if "C07" in selected:
        path = results / "rtl_timeout_protocol.ndjson"; errors = check_failure_propagation(load(path))
        rows.append(record("C07", "PASS" if not errors else "FAIL", "retained RTL evidence", 1, path, "; ".join(errors), current, produced))
    return rows


def transaction_mutation(semantic_path, transactions, mutate):
    with tempfile.TemporaryDirectory(prefix="tiny-vllm-contract-") as directory:
        clean, broken = Path(directory) / "clean.ndjson", Path(directory) / "broken.ndjson"
        dump(clean, transactions); clean_errors, _ = validate_transactions(semantic_path, clean)
        changed = copy.deepcopy(transactions); mutate(changed); dump(broken, changed)
        errors, _ = validate_transactions(semantic_path, broken)
        identity_errors = transaction_identity_errors(changed)
        errors += identity_errors
        if not identity_errors:
            errors += transaction_dependency_errors(changed)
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
        ("completion_before_acceptance", lambda rows: rows.insert(0, rows.pop(next(i for i, row in enumerate(rows) if row["action"] == "completed")))),
        ("inconsistent_transaction_descriptor", lambda rows: next(row for row in rows if row["action"] == "accepted").__setitem__("layer", 99)),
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
    summary = json.loads((results / "focused_single.json").read_text())
    normal_status, _ = check_transparency(summary)
    altered = copy.deepcopy(summary); altered["observed"]["token_ids"]["one"][0] += 1
    different_status, _ = check_transparency(altered)
    absent = copy.deepcopy(summary); absent["baseline"] = None; absent.pop("output_transparency", None)
    absent_status, _ = check_transparency(absent)
    fabricated = copy.deepcopy(absent); fabricated["output_transparency"] = "PASS"
    fabricated_status, observed = check_transparency(fabricated)
    cases.append({"name": "transparency_normal_different_missing_and_fabricated", "validator": "check_transparency",
                  "pass": (normal_status == "PASS" and different_status == "FAIL" and
                           absent_status == "NOT_TESTED" and fabricated_status == "FAIL"),
                  "observed": observed})
    run = subprocess.run([sys.executable, "-m", "unittest", "final_project.test_live_transport.TransportTest.test_partial_response_deadline_marks_transport_failed"], cwd=ROOT, text=True, capture_output=True)
    cases.append({"name": "incomplete_protocol_response", "validator": "LiveTransport partial-response fixture", "pass": run.returncode == 0, "observed": (run.stdout + run.stderr).strip()[-500:]})
    return cases


def runtime_checks(build_dir):
    if build_dir is None:
        return [record("runtime", "BLOCKED", "current executable", 0, "--build-dir required", "runtime mode never guesses a machine-specific build path", revision())]
    cache = build_dir / "CMakeCache.txt"
    if not cache.exists() or f"CMAKE_HOME_DIRECTORY:INTERNAL={ROOT}" not in cache.read_text(errors="replace"):
        return [record("runtime", "FAIL", "current executable", 0, build_dir,
                       "build directory is absent or belongs to another source tree", revision())]
    configure = subprocess.run(["cmake", "-S", str(ROOT), "-B", str(build_dir)], text=True, capture_output=True)
    build = subprocess.run(["cmake", "--build", str(build_dir), "--parallel", "4"], text=True, capture_output=True)
    run = subprocess.run(["ctest", "--test-dir", str(build_dir), "--output-on-failure"], text=True, capture_output=True)
    text = run.stdout + run.stderr
    match = re.search(r"out of (\d+)", text)
    count = int(match.group(1)) if match else 0
    status = "PASS" if configure.returncode == build.returncode == run.returncode == 0 and count else "FAIL"
    python = subprocess.run([sys.executable, "-m", "unittest", "final_project.test_live_transport", "final_project.test_coordinator"], cwd=ROOT, text=True, capture_output=True)
    python_match = re.search(r"Ran (\d+) tests", python.stdout + python.stderr)
    python_count = int(python_match.group(1)) if python_match else 0
    return [record("runtime:ctest", status, "rebuilt current source", count, build_dir, text[-2000:], revision(), executable_revision=revision()),
            record("runtime:python", "PASS" if python.returncode == 0 and python_count else "FAIL", "current CPU-only tests", python_count,
                   ROOT / "final_project", (python.stdout + python.stderr)[-1000:], revision(), executable_revision=revision())]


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
