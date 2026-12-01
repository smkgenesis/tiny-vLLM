"""Small, runtime-only observer for the pinned vLLM V1 synchronous path.

It observes existing scheduler/executor calls. It neither owns requests nor
touches model/KV tensors.
"""
import json
import time
from pathlib import Path


class ExecutionCoordinator:
    """Small, vLLM-free owner of the joined transport phase.

    The observer supplies authoritative native events; this class never
    schedules work or interprets KV state.  It is deliberately testable with
    fake native callbacks and a fake transport.
    """
    def __init__(self, transport):
        self.transport = transport
        self.phase = "READY"
        self.iteration = None

    def submit_plan(self, plan):
        if self.phase != "READY":
            raise RuntimeError("coordinator requires COMMITTED before PLAN")
        self.transport.submit_plan(plan)
        self.iteration = plan["iteration"]
        self.phase = "PLAN_SENT"

    def join_backend(self, iteration):
        if self.phase != "PLAN_SENT" or self.iteration != iteration:
            raise RuntimeError("coordinator backend completion iteration mismatch")
        response = self.transport.wait_backend_done(iteration)
        self.phase = "BACKEND_DONE"
        return response

    def commit_result(self, result):
        if self.phase != "BACKEND_DONE" or self.iteration != result["iteration"]:
            raise RuntimeError("coordinator RESULT before backend join")
        response = self.transport.result(result)
        self.phase, self.iteration = "READY", None
        return response


class SemanticObserver:
    schema_version = 1

    def __init__(self, engine, stream, model_id, vllm_revision, transport=None):
        self.engine = engine
        self.core = engine.engine_core.engine_core
        self.scheduler = self.core.scheduler
        self.stream = stream
        self.iteration = 0
        self.current = None
        self.block_owner = {}
        self.transport = transport
        self.coordinator = ExecutionCoordinator(transport) if transport else None
        self._guard_configuration()
        self._emit_session(model_id, vllm_revision)
        self._wrap()

    def emit(self, event):
        event["schema_version"] = self.schema_version
        event["monotonic_ns"] = time.monotonic_ns()
        self.stream.write(json.dumps(event, sort_keys=True) + "\n")
        self.stream.flush()

    def _emit_session(self, model_id, revision):
        config = self.engine.vllm_config
        model = config.model_config.hf_config
        dtype = config.model_config.dtype
        effective_dtype = str(dtype).removeprefix("torch.")
        checkpoint = Path(model_id)
        event = {
            "type": "SESSION", "model_id": model_id, "vllm_revision": revision,
            "checkpoint_revision": (checkpoint.name
                                    if checkpoint.parent.name == "snapshots" else None),
            "num_attention_layers": model.num_hidden_layers,
            "num_kv_heads": model.num_key_value_heads,
            "head_dim": getattr(model, "head_dim", model.hidden_size // model.num_attention_heads),
            "kv_cache_dtype_config": str(config.cache_config.cache_dtype),
            "kv_cache_dtype": effective_dtype,
            "kv_element_bytes": dtype.itemsize,
            "block_size": self.scheduler.block_size,
            "cache_layout": "single decoder-only KV cache group; prefix caching disabled",
        }
        self.emit(event)
        if self.transport:
            self.transport.start(event)

    def _guard_configuration(self):
        config = self.engine.vllm_config
        model = config.model_config.hf_config
        failures = []
        if type(self.engine.engine_core).__name__ != "InprocClient":
            failures.append("requires V1 InprocClient")
        if self.core.async_scheduling or self.core.batch_queue is not None:
            failures.append("asynchronous scheduling is unsupported")
        if config.cache_config.enable_prefix_caching:
            failures.append("prefix caching is unsupported")
        if config.speculative_config is not None or self.scheduler.num_lookahead_tokens:
            failures.append("speculative decoding is unsupported")
        if (config.cache_config.cache_dtype != "auto"
                or str(config.model_config.dtype) != "torch.bfloat16"
                or config.model_config.dtype.itemsize != 2):
            failures.append("requires verified auto/BF16 KV-cache dtype")
        if getattr(model, "is_encoder_decoder", False):
            failures.append("encoder-decoder models are unsupported")
        if self.scheduler.kv_cache_manager.num_kv_cache_groups != 1:
            failures.append("requires exactly one KV-cache group")
        if failures:
            raise RuntimeError("SemanticObserver unsupported configuration: " + "; ".join(failures))

    def _blocks(self, request_id):
        return [list(group) for group in self.scheduler.kv_cache_manager.get_block_ids(request_id)]

    def _request(self, request_id, scheduled):
        request = self.scheduler.requests[request_id]
        begin = self.current_before[request_id]
        return {
            "request_id": request_id,
            "prompt_tokens": request.num_prompt_tokens,
            "computed_tokens_before": begin,
            "generated_tokens_before": len(request.output_token_ids),
            "scheduled_tokens": scheduled,
            "token_range": [begin, begin + scheduled],
            "block_table": self._blocks(request_id),
        }

    @staticmethod
    def _flat_blocks(table):
        return {(group, block) for group, blocks in enumerate(table) for block in blocks}

    def _claim_blocks(self, request_id, table):
        for block in self._flat_blocks(table):
            owner = self.block_owner.get(block)
            if owner is not None and owner != request_id:
                raise RuntimeError(f"SemanticObserver unsupported shared KV block {block}")
            self.block_owner[block] = request_id

    @staticmethod
    def _scheduled_before(output):
        before = {entry.req_id: entry.num_computed_tokens
                  for entry in output.scheduled_new_reqs}
        before.update(zip(output.scheduled_cached_reqs.req_ids,
                          output.scheduled_cached_reqs.num_computed_tokens))
        return before

    @staticmethod
    def _engine_outputs(outputs):
        return {row.request_id: row
                for group in outputs.values() for row in group.outputs}

    def _wrap(self):
        schedule = self.scheduler.schedule
        execute = self.core.model_executor.execute_model
        update = self.scheduler.update_from_output
        free = self.scheduler.kv_cache_manager.free

        def observed_schedule():
            if self.current is not None:
                raise RuntimeError("SemanticObserver schedule before prior RESULT")
            if self.transport:
                self.transport.mark("SCHEDULER_ENTRY", self.iteration)
            output = schedule()
            self.current_before = self._scheduled_before(output)
            self.current = {"iteration": self.iteration, "requests": [
                self._request(request_id, count)
                for request_id, count in output.num_scheduled_tokens.items()
            ], "released": []}
            for request in self.current["requests"]:
                self._claim_blocks(request["request_id"], request["block_table"])
            event = {"type": "PLAN", **self.current}
            self.emit(event)
            if self.transport:
                self.coordinator.submit_plan(event)
                if self.transport.serial_reference:
                    self.coordinator.join_backend(self.iteration)
            return output

        def observed_execute(output, *args, **kwargs):
            self.emit({"type": "MODEL_EXECUTE_BEGIN", "iteration": self.iteration})
            if self.transport:
                self.transport.mark("MODEL_EXECUTE_BEGIN", self.iteration)
            return execute(output, *args, **kwargs)

        def observed_free(request):
            if self.current is None:
                raise RuntimeError("SemanticObserver release outside an iteration")
            planned = {row["request_id"] for row in self.current["requests"]}
            if request.request_id not in planned:
                raise RuntimeError("SemanticObserver unsupported release timing")
            table = self._blocks(request.request_id)
            self.current["released"].append({
                "request_id": request.request_id, "block_table": table,
                "terminal_state": {"computed_tokens": request.num_computed_tokens,
                                   "generated_tokens": len(request.output_token_ids),
                                   "finished": request.is_finished(), "source": "free_hook"},
            })
            for block in self._flat_blocks(table):
                if self.block_owner.get(block) != request.request_id:
                    raise RuntimeError("SemanticObserver release of unowned KV block")
                del self.block_owner[block]
            return free(request)

        def observed_update(output, model_output):
            # EngineCore calls this only after future.result(): host-side model
            # completion is observed without a new CUDA synchronization.
            self.emit({"type": "MODEL_EXECUTE_COMPLETE", "iteration": self.iteration})
            if self.transport:
                self.transport.mark("MODEL_EXECUTE_COMPLETE", self.iteration)
                if not self.transport.serial_reference:
                    self.coordinator.join_backend(self.iteration)
            result = update(output, model_output)
            accepted = self._engine_outputs(result)
            planned = {row["request_id"]: row for row in self.current["requests"]}
            rows = []
            for request_id in output.num_scheduled_tokens:
                request = self.scheduler.requests.get(request_id)
                core_output = accepted.get(request_id)
                generated = list(core_output.new_token_ids) if core_output else []
                terminal = next((item["terminal_state"] for item in self.current["released"]
                                 if item["request_id"] == request_id), None)
                if request is None and terminal is None:
                    raise RuntimeError("SemanticObserver lost terminal request state")
                rows.append({"request_id": request_id, "generated_token_ids": generated,
                             "computed_tokens_after": (request.num_computed_tokens if request
                                                       else terminal["computed_tokens"]),
                             "computed_tokens_source": "request" if request else terminal["source"],
                             "generated_tokens_total": (len(request.output_token_ids) if request
                                                        else terminal["generated_tokens"]),
                             "generated_tokens_source": "request" if request else terminal["source"],
                             "finished": bool(core_output and core_output.finished),
                             "finish_reason": (str(core_output.finish_reason)
                                               if core_output and core_output.finish_reason else None),
                             "block_table": self._blocks(request_id) if request else None})
            event = {"type": "RESULT", "iteration": self.iteration,
                     "requests": rows, "released": self.current["released"]}
            self.emit(event)
            if self.transport:
                self.coordinator.commit_result(event)
            self.iteration += 1
            self.current = None
            return result

        self.scheduler.schedule = observed_schedule
        self.core.model_executor.execute_model = observed_execute
        self.scheduler.kv_cache_manager.free = observed_free
        self.scheduler.update_from_output = observed_update
