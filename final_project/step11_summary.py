#!/usr/bin/env python3
"""Create compact, machine-readable Step 11 case-study evidence."""
import argparse
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def compact(rows):
    return [{
        "case": row["case"],
        "semantic_source": row["semantic_source"],
        "conditional_on_observed_lengths": row["conditional_on_observed_lengths"],
        "requests": row["matched_inputs"]["requests"],
        "geometry": row["matched_inputs"]["geometry"],
        "actual_iterations": row["actual"]["iterations"],
        "baseline_iterations": row["baseline"]["iterations"],
        "exact_schedule_match": row["comparison"]["exact_schedule_match"],
        "actual_write_bytes": row["actual"]["write_bytes"],
        "baseline_write_bytes": row["baseline"]["write_bytes"],
        "actual_read_bytes": row["actual"]["read_bytes"],
        "baseline_read_bytes": row["baseline"]["read_bytes"],
        "actual_peak_allocated_bytes": row["actual"]["observed_peak_allocated_bytes"],
        "baseline_peak_allocated_bytes": row["baseline"]["peak_allocated_bytes"],
        "baseline_peak_reserved_bytes": row["baseline"]["peak_reserved_bytes"],
    } for row in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    root = Path(args.results)
    fidelity = compact(read_json(root / "fidelity" / "summary.json"))
    fidelity += compact(read_json(root / "model_scale" / "summary.json"))
    fidelity += compact(read_json(root / "fresh" / "fidelity" / "summary.json"))
    fidelity += compact(read_json(root / "fresh" / "staggered_fidelity" / "summary.json"))
    fidelity += compact(read_json(root / "fresh" / "context64_fidelity" / "summary.json"))
    step09 = read_json(root.parent / "step09" / "summary.json")
    fresh_native = read_json(root / "fresh" / "qwen05_native_observer.json")
    fresh_joined = read_json(root / "fresh" / "qwen05_joined_trace.json")
    report = {
        "baseline_revision": args.baseline,
        "production_candidate_revision": args.candidate,
        "scope": "serving abstraction and logical workload fidelity; not physical GPU DRAM fidelity",
        "conditional_fidelity_cases": fidelity,
        "cross_model_execution_derived_from_step09": step09,
        "fresh_output_transparency": {
            "native_observer": fresh_native["output_transparency"],
            "joined_trace": fresh_joined["output_transparency"],
            "native_tokens_equal_joined": fresh_native["observed"] == fresh_joined["observed"],
        },
        "unsupported_or_not_equivalent": {
            "native_kv_capacity_constraint": "NOT_EVALUATED: no equivalent authoritative vLLM capacity control in the supported runner",
            "concurrency_above_two": "UNSUPPORTED: supported vLLM configuration fixes max_num_seqs=2",
            "physical_gpu_memory_traffic": "OUT_OF_SCOPE: logical workload abstraction only",
        },
    }
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
