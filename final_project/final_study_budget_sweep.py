#!/usr/bin/env python3
"""Run the required actual-vLLM token-budget sweep through the frozen runner."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(); p.add_argument("--model", required=True); p.add_argument("--output", required=True)
    p.add_argument("--vllm-revision", required=True); args = p.parse_args()
    root = Path(args.output); root.mkdir(parents=True, exist_ok=False)
    runner = Path(__file__).with_name("final_study_live.py")
    for budget in (32, 64, 128, 256, 512, 1024, 2048):
        stem = root / f"budget_{budget}"
        command = [sys.executable, str(runner), "--model", args.model,
                   "--auto-context-tokens", "128", "--auto-generation-tokens", "16", "--auto-concurrency", "2",
                   "--max-model-len", "256", "--max-num-seqs", "2", "--max-num-batched-tokens", str(budget),
                   "--gpu-memory-utilization", "0.5", "--log", str(stem.with_suffix(".ndjson")),
                   "--summary", str(stem.with_suffix(".json")), "--submissions", str(root / f"budget_{budget}_submissions.json"),
                   "--vllm-revision", args.vllm_revision]
        result = subprocess.run(command, text=True, capture_output=True)
        (root / f"budget_{budget}.log").write_text(result.stdout + result.stderr)
        if result.returncode: raise SystemExit(result.returncode)


if __name__ == "__main__": main()
