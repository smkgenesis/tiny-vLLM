#!/usr/bin/env python3
"""Read-only final experiment analysis and dependency-free SVG figure generation."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).parent / "results" / "final-study"


def records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def svg(path, width, height, body, title):
    Path(path).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><style>text{{font:12px sans-serif}}.s{{stroke:#334155;stroke-width:1;fill:none}}.b{{fill:#2563eb}}.o{{fill:#f97316}}</style><text x="20" y="20">{title}</text>{body}</svg>')


def bars(path, title, pairs, color="#2563eb"):
    w, h, left, bottom = 900, 420, 60, 370; maximum = max((v for _, v in pairs), default=1) or 1
    body = '<line class="s" x1="50" y1="370" x2="880" y2="370"/>'
    step = 800 / max(1, len(pairs))
    for i, (name, value) in enumerate(pairs):
        bh = 300 * value / maximum; x = left + i * step + 8
        body += f'<rect x="{x:.1f}" y="{bottom-bh:.1f}" width="{max(4,step-16):.1f}" height="{bh:.1f}" fill="{color}"/><text x="{x:.1f}" y="390">{name}</text><text x="{x:.1f}" y="{bottom-bh-4:.1f}">{value:.0f}</text>'
    svg(path, w, h, body, title)


def runs(values):
    result, last, count = [], None, 0
    for value in values:
        if value == last: count += 1
        else:
            if count: result.append(count)
            last, count = value, 1
    if count: result.append(count)
    return result


def semantic_traffic(path):
    event = records(path); session = next(row for row in event if row["type"] == "SESSION")
    k = 2 * session["num_attention_layers"] * session["num_kv_heads"] * session["head_dim"] * session["kv_element_bytes"]
    total, heat, active = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), []
    owners = {}
    for row in event:
        if row["type"] == "PLAN":
            for request in row["requests"]:
                begin, end = request["token_range"]; write = k * (end - begin)
                read = k * end if begin >= request["prompt_tokens"] else 0
                total[request["request_id"]][0] += write; total[request["request_id"]][1] += read
                heat[(row["iteration"], request["request_id"])][0] += write; heat[(row["iteration"], request["request_id"])][1] += read
                owners[request["request_id"]] = request["block_table"]
        if row["type"] == "RESULT":
            for released in row.get("released", []): owners.pop(released["request_id"], None)
            active.append((row["iteration"], len(owners), sum(len(g) for table in owners.values() for g in table)))
    return {"kv_bytes_per_token": k, "per_request": dict(total), "heat": dict(heat), "active": active}


def transaction_characterization(path):
    completed = []
    with Path(path).open() as f:
        for row in csv.DictReader(f):
            if row["event"] == "completed": completed.append(row)
    directions = [row["write"] == "1" for row in completed]
    direction_runs = runs(directions)
    pages, last, reuse = [], {}, []
    for index, row in enumerate(completed):
        page = int(row["address"]) // 4096; pages.append(page)
        if page in last: reuse.append(index - last[page])
        last[page] = index
    gaps = [abs(pages[i] - pages[i - 1]) for i in range(1, len(pages))]
    by_step = defaultdict(lambda: [0, 0])
    for row in completed:
        by_step[int(row["step"])][row["write"] != "1"] += int(row["bytes"])
    return {"completed_transactions": len(completed), "write_runs": runs([x for x in directions]),
            "direction_run_lengths": direction_runs, "pages": pages, "gaps": gaps, "reuse_distances": reuse,
            "per_iteration": dict(by_step), "sample": completed[::max(1, len(completed)//1000)]}


def main():
    figures = ROOT / "figures"; figures.mkdir(parents=True, exist_ok=True)
    hardware = json.loads((ROOT / "exp06_hardware_sensitivity" / "sweep" / "summary.json").read_text())["results"]
    groups = defaultdict(dict)
    for row in hardware: groups[row["case"]][row["architecture"]] = row
    reduction = [(name, values["single"]["split_cycle_reduction_percent"])
                 for name, values in groups.items()]
    bars(figures / "rtl_split_reduction.svg", "Split R/W cycle reduction (%)", reduction, "#059669")
    bars(figures / "rtl_overlap_cycles.svg", "Dual-R/W overlap cycles", [(n, v["dual-rw"]["overlap_cycles"]) for n, v in groups.items()], "#7c3aed")
    tx_path = ROOT / "exp06_hardware_sensitivity" / "sweep" / "composition_mixed" / "dual-rw" / "transactions.csv"
    chars = transaction_characterization(tx_path)
    sample = chars["sample"]; max_addr = max(int(x["address"]) for x in sample) or 1
    body = ''.join(f'<circle cx="{60+780*i/max(1,len(sample)-1):.1f}" cy="{370-320*int(x["address"])/max_addr:.1f}" r="1.8" fill="{"#f97316" if x["write"]=="1" else "#2563eb"}"/>' for i, x in enumerate(sample))
    svg(figures / "logical_address_order.svg", 900, 420, body, "Logical address versus completion order (orange=write, blue=read)")
    bars(figures / "rw_run_lengths.svg", "Read/write run-length histogram", sorted(Counter(chars["direction_run_lengths"]).items())[:20], "#dc2626")
    bars(figures / "page_reuse_distance.svg", "Logical 4KiB-page reuse-distance histogram", sorted(Counter(chars["reuse_distances"]).items())[:20], "#0284c7")
    bars(figures / "iteration_traffic.svg", "Mixed workload completed traffic per serving iteration", [(str(k), sum(v)) for k, v in sorted(chars["per_iteration"].items())], "#9333ea")
    semantic = semantic_traffic(ROOT / "exp03_concurrency" / "qwen05_concurrency16.ndjson")
    requests = sorted(semantic["per_request"]); iters = sorted({key[0] for key in semantic["heat"]})
    cell = 700 / max(1, len(iters)); body = ''
    maximum = max(sum(v) for v in semantic["heat"].values()) or 1
    for y, request in enumerate(requests):
        for x, iteration in enumerate(iters):
            value = sum(semantic["heat"].get((iteration, request), [0, 0])); shade = int(255 - 180 * value / maximum)
            body += f'<rect x="{100+x*cell:.1f}" y="{45+y*18}" width="{cell-1:.1f}" height="17" fill="rgb(37,{shade},235)"/>'
        body += f'<text x="5" y="{58+y*18}">{request}</text>'
    svg(figures / "iteration_request_heatmap.svg", 900, max(420, 70+len(requests)*18), body, "Iteration × request logical traffic: Qwen0.5B, 16 submissions")
    # Existing standalone events provide a logical occupancy/lifecycle timeline.
    event_path = ROOT / "exp06_hardware_sensitivity" / "sweep" / "composition_mixed" / "dual-rw" / "events.csv"
    events = list(csv.DictReader(event_path.open())); points = [(int(x["step"]), int(x["allocated_bytes"]), int(x["valid_kv_bytes"])) for x in events if x["event"] in ("committed", "released")]
    maximum = max((max(a,b) for _,a,b in points), default=1); body = ''
    for color, index in (("#2563eb",1),("#f97316",2)):
        coords = ' '.join(f'{60+780*i/max(1,len(points)-1):.1f},{370-300*p[index]/maximum:.1f}' for i,p in enumerate(points))
        body += f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>'
    svg(figures / "kv_occupancy_timeline.svg", 900, 420, body, "Standalone mixed workload KV occupancy (blue=allocated, orange=valid)")
    (ROOT / "exp05_memory_characterization" / "memory_characterization.json").write_text(json.dumps(chars, indent=2) + "\n")
    summary = {
        "hardware": hardware,
        "memory": {
            "completed_transactions": chars["completed_transactions"],
            "mean_gap_pages": sum(chars["gaps"]) / max(1, len(chars["gaps"])),
            "mean_reuse_distance": sum(chars["reuse_distances"]) / max(1, len(chars["reuse_distances"])),
            "max_run": max(chars["direction_run_lengths"]),
        },
        "semantic_16way": {
            "kv_bytes_per_token": semantic["kv_bytes_per_token"],
            "per_request": semantic["per_request"],
            "heat": {f"{iteration}:{request}": values
                     for (iteration, request), values in semantic["heat"].items()},
            "active": semantic["active"],
        },
    }
    (ROOT / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__": main()
