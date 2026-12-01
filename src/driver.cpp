#include "tiny_vllm/driver.hpp"

#include <algorithm>
#include <limits>
#include <map>

namespace tiny_vllm {
namespace {
U64 plus(U64 a, U64 b) { if (b > std::numeric_limits<U64>::max() - a) throw Error("protocol_error", "Counter overflow"); return a + b; }
}
TransactionDriver::TransactionDriver(ModelGeometry geometry, DriverLimits limits, Backend& backend, Sink& sink, Stats& stats)
    : geometry_(geometry), limits_(limits), backend_(backend), sink_(sink), stats_(stats) {}
void TransactionDriver::execute(const std::vector<ExecutionPlan>& plans) {
    std::vector<AccessCursor> cursors; cursors.reserve(plans.size());
    for (const auto& plan : plans) cursors.emplace_back(geometry_, limits_, plan);
    struct InFlight { TransactionEvent event; std::size_t cursor; };
    std::map<U64, InFlight> pending; std::optional<InFlight> offered; std::size_t round_robin = 0;
    auto collect = [&] {
        while (const auto id = backend_.poll_completion()) {
            const auto found = pending.find(*id);
            if (found == pending.end()) throw Error("protocol_error", "Unknown or duplicate completion id " + std::to_string(*id));
            auto event = found->second.event; cursors[found->second.cursor].completed(); pending.erase(found);
            event.action = "completed"; event.cycle = stats_.backend_cycles; stats_.completed = plus(stats_.completed, 1);
            auto& bytes = event.request.write ? stats_.write_bytes : stats_.read_bytes; bytes = plus(bytes, event.request.bytes);
            stats_.outstanding = pending.size(); sink_.transaction(event);
        }
    };
    while (true) {
        collect();
        if (!offered) for (std::size_t i = 0; i < cursors.size(); ++i) {
            const auto index = (round_robin + i) % cursors.size(); auto request = cursors[index].next(); if (!request) continue;
            request->id = stats_.generated = plus(stats_.generated, 1); const auto& plan = plans[index];
            offered = InFlight{{"generated", stats_.backend_cycles, plan.step, cursors[index].layer(), plan.prefill, *request,
                                std::string(plan.request_id)}, index}; sink_.transaction(offered->event); break;
        }
        if (!offered && pending.empty() && std::all_of(cursors.begin(), cursors.end(), [](const auto& cursor) { return cursor.done(); })) break;
        if (stats_.backend_cycles >= limits_.max_backend_cycles) throw Error("timeout", "max_backend_cycles reached before completion");
        const bool limit_wait = offered && pending.size() >= limits_.max_outstanding;
        const bool accepted = offered && !limit_wait && backend_.try_submit(offered->event.request);
        if (offered && !accepted) sink_.driver_wait(stats_.backend_cycles, limit_wait ? "outstanding_limit" : "backend_staging");
        if (accepted) {
            auto item = *offered; item.event.action = "accepted"; item.event.cycle = stats_.backend_cycles;
            cursors[item.cursor].accepted(); pending.emplace(item.event.request.id, item); stats_.accepted = plus(stats_.accepted, 1);
            stats_.outstanding = pending.size(); stats_.peak_outstanding = std::max(stats_.peak_outstanding, stats_.outstanding);
            sink_.transaction(item.event); round_robin = (item.cursor + 1) % cursors.size(); offered.reset(); collect();
        }
        backend_.tick(); ++stats_.backend_cycles;
    }
}
}
