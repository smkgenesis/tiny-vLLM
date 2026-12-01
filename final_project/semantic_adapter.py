"""Small, runtime-only observer for the pinned vLLM V1 synchronous path.

It observes existing scheduler/executor calls. It neither owns requests nor
touches model/KV tensors.
"""
import json
import time


class SemanticObserver:
    schema_version = 1

    def __init__(self, engine, stream, model_id, vllm_revision):
        self.engine = engine
        self.core = engine.engine_core.engine_core
        self.scheduler = self.core.scheduler
        self.stream = stream
        self.iteration = 0
        self.current = None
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
        self.emit({
            "type": "SESSION", "model_id": model_id, "vllm_revision": revision,
            "num_attention_layers": model.num_hidden_layers,
            "num_kv_heads": model.num_key_value_heads,
            "head_dim": getattr(model, "head_dim", model.hidden_size // model.num_attention_heads),
            "kv_cache_dtype": str(config.cache_config.cache_dtype),
            "block_size": self.scheduler.block_size,
            "cache_layout": "single decoder-only KV cache group; prefix caching disabled",
        })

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
            output = schedule()
            self.current_before = self._scheduled_before(output)
            self.current = {"iteration": self.iteration, "requests": [
                self._request(request_id, count)
                for request_id, count in output.num_scheduled_tokens.items()
            ], "released": []}
            self.emit({"type": "PLAN", **self.current})
            return output

        def observed_execute(output, *args, **kwargs):
            self.emit({"type": "MODEL_EXECUTE_BEGIN", "iteration": self.iteration})
            return execute(output, *args, **kwargs)

        def observed_free(request):
            self.current["released"].append({"request_id": request.request_id,
                                               "block_table": self._blocks(request.request_id)})
            return free(request)

        def observed_update(output, model_output):
            # EngineCore calls this only after future.result(): host-side model
            # completion is observed without a new CUDA synchronization.
            self.emit({"type": "MODEL_EXECUTE_COMPLETE", "iteration": self.iteration})
            result = update(output, model_output)
            accepted = self._engine_outputs(result)
            planned = {row["request_id"]: row for row in self.current["requests"]}
            rows = []
            for request_id in output.num_scheduled_tokens:
                request = self.scheduler.requests.get(request_id)
                core_output = accepted.get(request_id)
                generated = list(core_output.new_token_ids) if core_output else []
                rows.append({"request_id": request_id, "generated_token_ids": generated,
                             "computed_tokens_after": (request.num_computed_tokens if request
                                                       else planned[request_id]["token_range"][1]),
                             "generated_tokens_total": (len(request.output_token_ids) if request
                                                        else planned[request_id]["generated_tokens_before"] + len(generated)),
                             "finished": bool(core_output and core_output.finished),
                             "finish_reason": (str(core_output.finish_reason)
                                               if core_output and core_output.finish_reason else None),
                             "block_table": self._blocks(request_id) if request else None})
            self.emit({"type": "RESULT", "iteration": self.iteration,
                       "requests": rows, "released": self.current["released"]})
            self.iteration += 1
            return result

        self.scheduler.schedule = observed_schedule
        self.core.model_executor.execute_model = observed_execute
        self.scheduler.kv_cache_manager.free = observed_free
        self.scheduler.update_from_output = observed_update
