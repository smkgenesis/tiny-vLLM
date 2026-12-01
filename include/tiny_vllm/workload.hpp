#pragma once
#include "tiny_vllm/types.hpp"
#include <optional>
#include <span>
#include <string_view>

namespace tiny_vllm {
struct ExecutionPlan { std::size_t owner{}; std::string_view request_id; U64 step{}, begin{}, end{}, frontier{}; bool prefill{}; std::span<const U64> blocks; };
U64 logical_kv_token_bytes(const ModelGeometry&);
class AccessCursor {
    ModelGeometry geometry_; DriverLimits limits_; const ExecutionPlan& plan_;
    U64 kv_{}, head_{}, token_{}, address_{}, remaining_{}, layer_{}, pending_{};
    bool write_{true}, done_{}, exhausted_{};
    U64 begin() const; void reset_range();
public:
    AccessCursor(ModelGeometry, DriverLimits, const ExecutionPlan&);
    U64 layer() const { return layer_; }
    bool done() const { return done_; }
    void accepted() { ++pending_; }
    void completed();
    std::optional<MemoryRequest> next();
};
}
