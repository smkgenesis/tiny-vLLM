#!/usr/bin/env python3
"""Run frozen standalone RTL one-factor sensitivity sweeps.

Workloads use Qwen2.5-0.5B's observed KV geometry but are explicitly
standalone, predetermined serving workloads.  They exercise existing CLI
configuration knobs only.
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path


GEOMETRY = {"num_layers": 24, "kv_heads": 2, "head_dim": 64, "dtype_bytes": 2}


def workload(name, concurrency=2, budget=256, transaction=4096, outstanding=8):
    if name == "prefill": pairs = [(128, 8)]
    elif name == "decode": pairs = [(16, 64)]
    elif name == "mixed": pairs = [(16, 32), (64, 8), (8, 48), (128, 4)]
    else: pairs = [(16, 32)] * concurrency
    if name != "mixed": pairs = pairs * concurrency
    requests = [{"id": f"r{i}", "arrival_step": 0, "prompt_tokens": p, "output_tokens": o}
                for i, (p, o) in enumerate(pairs)]
    needed = sum((p + o - 1 + 15) // 16 for p, o in pairs)
    return {"model": GEOMETRY,
            "scheduler": {"max_tokens_per_step": budget, "prefill_chunk_tokens": budget,
                          "max_active_requests": len(requests)},
            "kv_cache": {"block_tokens": 16, "pool_blocks": max(needed, 1)},
            "driver": {"transaction_bytes": transaction, "max_outstanding": outstanding,
                       "max_backend_cycles": 100000000}, "requests": requests}


def row(path):
    with path.open() as f: return next(csv.DictReader(f))


def run(exe, root, name, config, architecture):
    directory = root / name / architecture
    directory.parent.mkdir(parents=True, exist_ok=True)
    config_path = directory.parent / "workload.json"
    if not config_path.exists(): config_path.write_text(json.dumps(config, indent=2) + "\n")
    rtl_path = directory.parent / f"{architecture}.yaml"
    if not rtl_path.exists(): rtl_path.write_text(
        f"fifo_depth: 16\nservice_cycles: 3\ninitial_request_pause_cycles: 0\narchitecture: {architecture}\ntrace_waveform: 0\n")
    completed = subprocess.run([str(exe), "--config", str(config_path), "--rtl-config", str(rtl_path),
                                "--output", str(directory)], capture_output=True, text=True, timeout=180)
    if completed.returncode:
        raise RuntimeError(f"{name}/{architecture}: {completed.stderr[-1000:]}")
    common, rtl = row(directory / "summary.csv"), row(directory / "rtl_summary.csv")
    return {"case": name, "architecture": architecture, "output": str(directory),
            "transactions": int(common["completed_transactions"]),
            "read_bytes": int(common["completed_read_bytes"]), "write_bytes": int(common["completed_write_bytes"]),
            "backend_cycles": int(common["backend_cycles"]),
            "completion_span_cycles": int(rtl["completion_span_cycles"]),
            "overlap_cycles": int(rtl["overlap_cycles"]),
            "read_only_cycles": int(rtl["read_only_cycles"]), "write_only_cycles": int(rtl["write_only_cycles"]),
            "idle_cycles": int(rtl["idle_cycles"]), "peak_queue": int(rtl["peak_queue_count"]),
            "request_stall_cycles": int(rtl["request_stall_cycles"]),
            "read_requests": int(rtl["read_requests"]), "write_requests": int(rtl["write_requests"])}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--rtl", required=True); p.add_argument("--output", required=True)
    args = p.parse_args(); root = Path(args.output); root.mkdir(parents=True, exist_ok=False)
    cases = []
    for c in (1, 2, 4, 8, 16): cases.append((f"concurrency_{c}", workload("uniform", concurrency=c)))
    for o in (1, 2, 4, 8, 16, 32): cases.append((f"outstanding_{o}", workload("mixed", outstanding=o)))
    for t in (64, 256, 1024, 4096): cases.append((f"transaction_{t}", workload("mixed", transaction=t)))
    for name in ("prefill", "decode", "mixed"): cases.append((f"composition_{name}", workload(name)))
    results = []
    for name, config in cases:
        for architecture in ("single", "dual-rw"):
            results.append(run(args.rtl, root, name, config, architecture))
    grouped = {}
    for item in results: grouped.setdefault(item["case"], {})[item["architecture"]] = item
    for values in grouped.values():
        single, dual = values["single"], values["dual-rw"]
        single["split_cycle_reduction_percent"] = 100 * (single["completion_span_cycles"] - dual["completion_span_cycles"]) / single["completion_span_cycles"]
        dual["split_cycle_reduction_percent"] = single["split_cycle_reduction_percent"]
    (root / "summary.json").write_text(json.dumps({"geometry": GEOMETRY, "results": results}, indent=2) + "\n")


if __name__ == "__main__": main()
