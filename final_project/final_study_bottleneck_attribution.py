#!/usr/bin/env python3
"""Experiment-only provenance sweep over frozen standalone/RTL controls.

The total request population and every request's geometry, prompt, output,
transaction size, token budget, pool size, and RTL configuration are fixed.
Only max_active_requests changes.  This separates an admission/concurrency
control from a workload-size change; it does not claim physical-GPU fidelity.
"""
import argparse
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path


GEOMETRY = {"num_layers": 24, "kv_heads": 2, "head_dim": 64, "dtype_bytes": 2}


def first_row(path):
    with path.open() as stream:
        return next(csv.DictReader(stream))


def reason_counts(path):
    with path.open() as stream:
        return dict(Counter(row["reason"] for row in csv.DictReader(stream)))


def cycle_counts(path):
    stats = Counter()
    with path.open() as stream:
        for row in csv.DictReader(stream):
            stats["cycles"] += 1
            stats["read_busy"] += row["read_busy"] == "1"
            stats["write_busy"] += row["write_busy"] == "1"
            stats["both_busy"] += row["read_busy"] == "1" and row["write_busy"] == "1"
            stats["queue_full"] += int(row["queue_count"]) >= 16
    return dict(stats)


def config(active):
    requests = [{"id": f"r{i}", "arrival_step": 0, "prompt_tokens": 16,
                 "output_tokens": 32} for i in range(16)]
    blocks = sum((item["prompt_tokens"] + item["output_tokens"] - 1 + 15) // 16
                 for item in requests)
    return {
        "model": GEOMETRY,
        "scheduler": {"max_tokens_per_step": 256, "prefill_chunk_tokens": 256,
                      "max_active_requests": active},
        "kv_cache": {"block_tokens": 16, "pool_blocks": blocks},
        "driver": {"transaction_bytes": 4096, "max_outstanding": 8,
                   "max_backend_cycles": 100000000},
        "requests": requests,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rtl", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    rtl_config = root / "dual-rw.yaml"
    rtl_config.write_text("fifo_depth: 16\nservice_cycles: 3\ninitial_request_pause_cycles: 0\narchitecture: dual-rw\ntrace_waveform: 0\n")
    rows = []
    for active in (1, 2, 4, 8, 16):
        directory = root / f"active_{active}"
        directory.mkdir()
        workload = directory / "workload.json"
        workload.write_text(json.dumps(config(active), indent=2) + "\n")
        completed = subprocess.run([args.rtl, "--config", str(workload), "--rtl-config",
                                    str(rtl_config), "--output", str(directory / "run")],
                                   capture_output=True, text=True, timeout=300)
        if completed.returncode:
            raise RuntimeError(f"active={active}: {completed.stderr[-1500:]}")
        run = directory / "run"
        common, rtl = first_row(run / "summary.csv"), first_row(run / "rtl_summary.csv")
        rows.append({
            "active_limit": active,
            "total_requests": 16,
            "completed_transactions": int(common["completed_transactions"]),
            "read_bytes": int(common["completed_read_bytes"]),
            "write_bytes": int(common["completed_write_bytes"]),
            "backend_cycles": int(common["backend_cycles"]),
            "completion_span_cycles": int(rtl["completion_span_cycles"]),
            "overlap_cycles": int(rtl["overlap_cycles"]),
            "read_only_cycles": int(rtl["read_only_cycles"]),
            "write_only_cycles": int(rtl["write_only_cycles"]),
            "idle_cycles": int(rtl["idle_cycles"]),
            "peak_queue": int(rtl["peak_queue_count"]),
            "request_stall_cycles": int(rtl["request_stall_cycles"]),
            "driver_wait_reasons": reason_counts(run / "driver_waits.csv"),
            "rtl_cycle_observations": cycle_counts(run / "rtl_cycles.csv"),
        })
    (root / "summary.json").write_text(json.dumps({
        "purpose": "Fixed 16-request population; vary active-request limit only.",
        "dependency_model": "Frozen AccessCursor phase barriers and one-offered driver apply.",
        "results": rows,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
