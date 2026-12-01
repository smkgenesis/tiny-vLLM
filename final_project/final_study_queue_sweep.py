#!/usr/bin/env python3
"""Experiment-only FIFO-depth attribution for the frozen dual-R/W RTL target."""
import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path


def first(path):
    with path.open() as f:
        return next(csv.DictReader(f))


def counts(path):
    with path.open() as f:
        return dict(Counter(row["reason"] for row in csv.DictReader(f)))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--rtl", required=True); p.add_argument("--output", required=True)
    a = p.parse_args(); root = Path(a.output); root.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).parent / "results" / "final-study" / "exp06_hardware_sensitivity" / "sweep" / "composition_mixed" / "workload.json"
    workload = json.loads(source.read_text())
    rows = []
    # The frozen dual-R/W RTL explicitly accepts even total depths 2..64.
    for depth in (2, 4, 8, 16, 32):
        case = root / f"fifo_{depth}"; case.mkdir(); config = case / "rtl.yaml"
        config.write_text(f"fifo_depth: {depth}\nservice_cycles: 3\ninitial_request_pause_cycles: 0\narchitecture: dual-rw\ntrace_waveform: 0\n")
        workload_path = case / "workload.json"; workload_path.write_text(json.dumps(workload, indent=2) + "\n")
        done = subprocess.run([a.rtl, "--config", str(workload_path), "--rtl-config", str(config), "--output", str(case / "run")], capture_output=True, text=True, timeout=300)
        if done.returncode: raise RuntimeError(f"fifo {depth}: {done.stderr[-1500:]}")
        run = case / "run"; common, rtl = first(run / "summary.csv"), first(run / "rtl_summary.csv")
        rows.append({"fifo_depth": depth, "transactions": int(common["completed_transactions"]),
                     "completion_span_cycles": int(rtl["completion_span_cycles"]),
                     "overlap_cycles": int(rtl["overlap_cycles"]), "peak_queue": int(rtl["peak_queue_count"]),
                     "request_stall_cycles": int(rtl["request_stall_cycles"]), "driver_wait_reasons": counts(run / "driver_waits.csv")})
    (root / "summary.json").write_text(json.dumps({"fixed_workload": "composition_mixed", "results": rows}, indent=2) + "\n")


if __name__ == "__main__": main()
