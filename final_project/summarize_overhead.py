#!/usr/bin/env python3
"""Summarize independently launched Step 10 measurement runs."""
import argparse
import json
from pathlib import Path


def median(values):
    values = sorted(values)
    return values[len(values) // 2] if len(values) % 2 else (values[len(values)//2 - 1] + values[len(values)//2]) / 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = []
    for path in sorted(Path(args.root).glob("**/raw_measurements.json")):
        data = json.loads(path.read_text())
        for row in data["rows"]:
            row["raw_measurement_path"] = str(path)
            rows.append(row)
    grouped = {(row["model"], row["workload"], row["mode"]): row for row in rows}
    table = []
    for key, row in sorted(grouped.items()):
        samples = row["samples"]
        durations = [sample["duration_ns"] for sample in samples]
        native = grouped.get((row["model"], row["workload"], "native"))
        native_samples = native["samples"] if native else None
        matching = (native_samples is not None and len(native_samples) == len(samples) and
                    all(a["token_ids"] == b["token_ids"] and a["finish_reason"] == b["finish_reason"]
                        for a, b in zip(native_samples, samples)))
        native_median = median([sample["duration_ns"] for sample in native_samples]) if native_samples else None
        table.append({"model": row["model"], "workload": row["workload"], "mode": row["mode"],
                      "repetitions": len(samples), "median_ns": median(durations),
                      "min_ns": min(durations), "max_ns": max(durations),
                      "variation_range_percent": 100 * (max(durations) - min(durations)) / median(durations),
                      "relative_to_native_percent": None if native_median is None else
                          100 * (median(durations) - native_median) / native_median,
                      "output_transparency": "PASS" if matching else
                          ("NOT_TESTED" if native_samples is None else "FAIL"),
                      "generated_tokens": samples[0]["generated_tokens"],
                      "geometry": samples[0]["geometry"],
                      **row.get("protocol_metrics", {}),
                      "raw_measurement_path": row["raw_measurement_path"]})
    result = {"clock": "CLOCK_MONOTONIC host observations; not GPU kernel timings", "rows": table}
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
