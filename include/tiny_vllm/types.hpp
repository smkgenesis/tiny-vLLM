#pragma once
#include "tiny_vllm/backend.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tiny_vllm {
struct Error : std::runtime_error {
    std::string status;
    Error(std::string kind, const std::string& message) : std::runtime_error(message), status(std::move(kind)) {}
};
struct Request { std::string id; U64 arrival_step{}, prompt_tokens{}, output_tokens{}; };
struct ModelGeometry { U64 num_layers{}, kv_heads{}, head_dim{}, dtype_bytes{}, block_tokens{}; };
struct DriverLimits { U64 transaction_bytes{}, max_outstanding{}, max_backend_cycles{10000000}; };
struct Config {
    U64 num_layers{}, kv_heads{}, head_dim{}, dtype_bytes{};
    U64 max_tokens_per_step{}, prefill_chunk_tokens{}, max_active_requests{};
    U64 block_tokens{}, pool_blocks{}, transaction_bytes{}, max_outstanding{};
    U64 max_backend_cycles{10000000}; std::vector<Request> requests;
    ModelGeometry geometry() const { return {num_layers, kv_heads, head_dim, dtype_bytes, block_tokens}; }
    DriverLimits driver_limits() const { return {transaction_bytes, max_outstanding, max_backend_cycles}; }
};
struct ExternalPlan { U64 iteration{}, prompt_tokens{}, token_begin{}, token_end{}; std::string request_id; std::vector<U64> block_table; };
struct ExternalCompletion { std::string request_id; std::vector<U64> released_blocks; };
struct Stats {
    U64 generated{}, accepted{}, completed{}, read_bytes{}, write_bytes{};
    U64 allocated_bytes{}, reserved_bytes{}, valid_kv_bytes{};
    U64 peak_allocated_bytes{}, peak_reserved_bytes{}, peak_valid_kv_bytes{};
    U64 outstanding{}, peak_outstanding{}, backend_cycles{}, serving_steps{};
    U64 admission_step{}, completion_step{}, outputs{}, computed_tokens{};
    U64 admitted_requests{}, completed_requests{}, active_requests{}, peak_active_requests{};
};
struct Event { std::string kind; U64 step{}, token_begin{}, token_end{}; Stats state; std::string request_id, reason; U64 request_computed{}, request_outputs{}; std::vector<U64> block_table; };
struct TransactionEvent { std::string action; U64 cycle{}, step{}, layer{}; bool prefill{}; MemoryRequest request; std::string request_id; };
class Sink { public: virtual ~Sink() = default; virtual void event(const Event&) = 0; virtual void transaction(const TransactionEvent&) = 0; virtual void driver_wait(U64, const std::string&) {} };
}
