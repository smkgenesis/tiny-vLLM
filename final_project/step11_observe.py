#!/usr/bin/env python3
"""Small Step 11 native-observation runner for cases not in prior records."""
import argparse
import json
import os
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from vllm import SamplingParams

from run_semantic_experiment import make_engine
from semantic_adapter import SemanticObserver


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--vllm-revision", required=True)
    parser.add_argument("--first-prompt", required=True)
    parser.add_argument("--second-prompt", required=True)
    parser.add_argument("--first-max-tokens", type=int, default=12)
    parser.add_argument("--second-max-tokens", type=int, default=6)
    parser.add_argument("--admit-second-after", type=int, required=True,
                        help="native serving iterations completed before second admission")
    parser.add_argument("--batch-tokens", type=int, default=256)
    args = parser.parse_args()

    engine = make_engine(args.model, args.batch_tokens)
    params = {
        "first": SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.first_max_tokens),
        "second": SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.second_max_tokens),
    }
    tokens, reasons, second_added = {}, {}, False
    try:
        with Path(args.log).open("w") as stream:
            SemanticObserver(engine, stream, args.model, args.vllm_revision)
            engine.add_request("first", args.first_prompt, params["first"])
            steps = 0
            while engine.has_unfinished_requests():
                for output in engine.step():
                    choice = output.outputs[0]
                    tokens[output.request_id] = list(choice.token_ids)
                    reasons[output.request_id] = choice.finish_reason
                steps += 1
                if not second_added and steps == args.admit_second_after:
                    engine.add_request("second", args.second_prompt, params["second"])
                    second_added = True
        if not second_added:
            raise RuntimeError("second request was never admitted")
    finally:
        engine.engine_core.shutdown()
    Path(args.summary).write_text(json.dumps({
        "steps": steps, "token_ids": tokens, "finish_reasons": reasons,
        "admit_second_after": args.admit_second_after,
        "batch_tokens": args.batch_tokens,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
