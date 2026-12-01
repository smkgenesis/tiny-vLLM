#include "tiny_vllm/workload.hpp"

#include <algorithm>
#include <limits>

namespace tiny_vllm {
namespace {
U64 checked_add(U64 a, U64 b) {
    if (b > std::numeric_limits<U64>::max() - a) throw Error("protocol_error", "Counter overflow");
    return a + b;
}
U64 checked_mul(U64 a, U64 b) {
    if (a && b > std::numeric_limits<U64>::max() / a) throw Error("protocol_error", "Address arithmetic overflow");
    return a * b;
}
}
U64 logical_kv_token_bytes(const ModelGeometry& g) {
    return checked_mul(checked_mul(checked_mul(2, g.num_layers), g.kv_heads), checked_mul(g.head_dim, g.dtype_bytes));
}
AccessCursor::AccessCursor(ModelGeometry geometry, DriverLimits limits, const ExecutionPlan& plan)
    : geometry_(geometry), limits_(limits), plan_(plan), token_(plan.begin) {}
U64 AccessCursor::begin() const { return write_ ? plan_.begin : 0; }
void AccessCursor::reset_range() { kv_ = head_ = 0; token_ = begin(); remaining_ = 0; exhausted_ = false; }
void AccessCursor::completed() {
    if (!pending_) throw Error("protocol_error", "Completion without cursor request");
    --pending_;
}
std::optional<MemoryRequest> AccessCursor::next() {
    while (!done_) {
        if (exhausted_) {
            if (pending_) return std::nullopt;
            if (write_ && !plan_.prefill) write_ = false;
            else { write_ = true; ++layer_; }
            if (layer_ == geometry_.num_layers) { done_ = true; return std::nullopt; }
            reset_range();
        }
        if (!remaining_) {
            if (token_ == plan_.end) { token_ = begin(); if (++head_ == geometry_.kv_heads) { head_ = 0; ++kv_; } }
            if (kv_ == 2) { exhausted_ = true; continue; }
            const auto offset = token_ % geometry_.block_tokens;
            const auto count = std::min(plan_.end - token_, geometry_.block_tokens - offset);
            const auto physical = plan_.blocks[token_ / geometry_.block_tokens];
            address_ = ((((physical * geometry_.num_layers + layer_) * 2 + kv_) * geometry_.kv_heads + head_)
                        * geometry_.block_tokens + offset) * geometry_.head_dim * geometry_.dtype_bytes;
            remaining_ = count * geometry_.head_dim * geometry_.dtype_bytes; token_ += count;
        }
        const U64 page = 2 * geometry_.kv_heads * geometry_.block_tokens * geometry_.head_dim * geometry_.dtype_bytes;
        const auto bytes = std::min({remaining_, limits_.transaction_bytes - address_ % limits_.transaction_bytes,
                                     page - address_ % page});
        MemoryRequest result{0, address_, bytes, write_}; address_ = checked_add(address_, bytes); remaining_ -= bytes;
        return result;
    }
    return std::nullopt;
}
}
