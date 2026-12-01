#include "tiny_vllm/core.hpp"

#include <iostream>
#include <vector>

using namespace tiny_vllm;

namespace {
struct NullSink final : Sink {
    std::vector<U64> completed_ids;
    std::vector<std::pair<std::string, U64>> completed_addresses;
    void event(const Event&) override {}
    void transaction(const TransactionEvent& event) override {
        if (event.action == "completed") {
            completed_ids.push_back(event.request.id);
            completed_addresses.emplace_back(event.request_id, event.request.address);
        }
    }
};
Config config() {
    Config c;
    c.num_layers = c.kv_heads = c.head_dim = 1;
    c.dtype_bytes = 2; c.max_tokens_per_step = c.prefill_chunk_tokens = c.max_active_requests = 1;
    c.block_tokens = 4; c.pool_blocks = 1; c.transaction_bytes = 16;
    c.max_outstanding = 1; c.max_backend_cycles = 1000;
    return c;
}
ExternalPlan plan(U64 iteration, std::string id, U64 prompt, U64 begin, U64 end, U64 block) {
    return {iteration, prompt, begin, end, std::move(id), {block}};
}
bool rejects_conflicting_owner() {
    auto c = config(); TraceBackend backend; NullSink sink; Stats stats;
    ExternalSession session(c, backend, sink, stats);
    try {
        session.execute_iteration(0, {plan(0, "A", 1, 0, 1, 0), plan(0, "B", 1, 0, 1, 0)});
    } catch (const Error&) {
        try { session.execute_iteration(0, {plan(0, "A", 1, 0, 1, 0)}); }
        catch (const Error&) { return true; }
    }
    return false;
}
bool rejects_bad_progression() {
    auto c = config(); TraceBackend backend; NullSink sink; Stats stats;
    ExternalSession session(c, backend, sink, stats);
    try { session.execute_iteration(1, {plan(1, "A", 1, 0, 1, 0)}); }
    catch (const Error&) { return true; }
    return false;
}
bool rejects_changed_prompt_boundary() {
    auto c = config(); TraceBackend backend; NullSink sink; Stats stats;
    ExternalSession session(c, backend, sink, stats);
    try {
        session.execute_iteration(0, {plan(0, "A", 2, 0, 2, 0)});
        session.apply_result(0, {});
        session.execute_iteration(1, {plan(1, "A", 3, 2, 3, 0)});
    } catch (const Error&) { return true; }
    return false;
}
class StuckBackend final : public Backend {
public:
    bool try_submit(const MemoryRequest&) override { return true; }
    void tick() override {}
    std::optional<U64> poll_completion() override { return std::nullopt; }
};
bool rejects_timeout() {
    auto c = config(); c.max_backend_cycles = 1; StuckBackend backend; NullSink sink; Stats stats;
    ExternalSession session(c, backend, sink, stats);
    try { session.execute_iteration(0, {plan(0, "A", 1, 0, 1, 0)}); }
    catch (const Error& error) {
        if (error.status != "timeout") return false;
        try { session.execute_iteration(0, {plan(0, "A", 1, 0, 1, 0)}); }
        catch (const Error&) { return true; }
    }
    return false;
}
}

int main() {
    auto c = config(); TraceBackend backend; NullSink sink; Stats stats;
    ExternalSession session(c, backend, sink, stats);
    session.execute_iteration(0, {plan(0, "A", 2, 0, 2, 0)});
    const auto after_first = stats.generated;
    session.apply_result(0, {});
    session.execute_iteration(1, {plan(1, "A", 2, 2, 3, 0)});
    session.apply_result(1, {{"A", {0}}});
    session.execute_iteration(2, {plan(2, "B", 1, 0, 1, 0)});
    session.apply_result(2, {{"B", {0}}});
    session.close();
    bool closed_rejects = false;
    try { session.execute_iteration(3, {plan(3, "C", 1, 0, 1, 0)}); }
    catch (const Error&) { closed_rejects = true; }
    bool reused_address = false;
    for (const auto& [first_id, first_address] : sink.completed_addresses)
        for (const auto& [second_id, second_address] : sink.completed_addresses)
            reused_address |= first_id == "A" && second_id == "B" && first_address == second_address;
    bool stable_ids = !sink.completed_ids.empty();
    for (U64 index = 0; index < sink.completed_ids.size(); ++index)
        stable_ids &= sink.completed_ids[index] == index + 1;
    if (after_first == 0 || stats.generated <= after_first || stats.generated != stats.completed
        || stats.completed_requests != 2 || stats.active_requests != 0 || stats.valid_kv_bytes != 0
        || sink.completed_ids.size() != stats.completed || !stable_ids || !reused_address || !closed_rejects || !rejects_conflicting_owner()
        || !rejects_bad_progression() || !rejects_changed_prompt_boundary() || !rejects_timeout()) {
        std::cerr << "external persistent-session invariant failed\n";
        return 1;
    }
    std::cout << "persistent external session: iteration calls, cumulative transaction ids, same-session block reuse, ownership, progression and timeout passed\n";
}
