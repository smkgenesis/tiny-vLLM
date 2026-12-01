#!/usr/bin/env python3
"""Manual, synchronous vLLM V1 iteration driver for Model-in-the-Loop."""
import argparse
import json
import os
import time
from pathlib import Path

# Keep the manually driven V1 engine in process.
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from vllm import LLMEngine, SamplingParams
from vllm.engine.arg_utils import EngineArgs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--pause", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--prompts", nargs="+", default=["Say hello in one short sentence."])
    args = parser.parse_args()
    engine_args = EngineArgs(
        model=args.model, tokenizer=args.model, dtype="bfloat16", max_model_len=512,
        max_num_seqs=len(args.prompts), max_num_batched_tokens=512,
        gpu_memory_utilization=0.35, enforce_eager=True,
        enable_prefix_caching=False, tensor_parallel_size=1,
        pipeline_parallel_size=1, async_scheduling=False, disable_log_stats=True,
    )
    engine = LLMEngine.from_engine_args(engine_args, enable_multiprocessing=False)
    params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens)
    for index, prompt in enumerate(args.prompts):
        engine.add_request(f"req-{index}", prompt, params)
    previous = {f"req-{index}": [] for index in range(len(args.prompts))}
    records = []
    try:
        iteration = 0
        while engine.has_unfinished_requests():
            start = time.monotonic_ns()
            outputs = engine.step()
            end = time.monotonic_ns()
            row = {"iteration": iteration, "start_ns": start, "end_ns": end,
                   "outputs": []}
            for output in outputs:
                choice = output.outputs[0] if output.outputs else None
                cumulative = list(choice.token_ids) if choice else []
                old = previous[output.request_id]
                row["outputs"].append({
                    "request_id": output.request_id,
                    "new_token_ids": cumulative[len(old):],
                    "cumulative_token_ids": cumulative,
                    "finish_reason": choice.finish_reason if choice else None,
                    "finished": output.finished,
                })
                previous[output.request_id] = cumulative
            records.append(row)
            print(json.dumps(row), flush=True)
            iteration += 1
            if engine.has_unfinished_requests() and args.pause:
                time.sleep(args.pause)
    finally:
        engine.engine_core.shutdown()
    Path(args.log).write_text(json.dumps({"model": args.model, "iterations": records}, indent=2))


if __name__ == "__main__":
    main()
