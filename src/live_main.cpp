#include "tiny_vllm/core.hpp"
#ifdef TINY_VLLM_LIVE_RTL
#include "tiny_vllm/rtl_backend.hpp"
#endif

#include <charconv>
#include <chrono>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string_view>
#include <thread>
#include <time.h>
#include <yaml-cpp/yaml.h>

namespace {
using namespace tiny_vllm;

std::string quote(const std::string& text) {
    std::string result{"\""};
    for (const char c : text) {
        if (c == '"' || c == '\\') result += '\\';
        if (c == '\n') result += "\\n";
        else result += c;
    }
    return result + '"';
}
void reply(const std::string& type, const std::string& extra = "") {
    std::cout << "{\"type\":" << quote(type);
    if (!extra.empty()) std::cout << ',' << extra;
    std::cout << "}\n" << std::flush;
}
[[noreturn]] void protocol_error(const std::string& text) { throw Error("protocol_error", text); }
U64 monotonic_ns() {
    timespec stamp{};
    if (clock_gettime(CLOCK_MONOTONIC, &stamp) != 0)
        throw Error("protocol_error", "clock_gettime(CLOCK_MONOTONIC) failed");
    return U64(stamp.tv_sec) * 1000000000ULL + U64(stamp.tv_nsec);
}
U64 scalar_number(const YAML::Node& value, const char* key) {
    if (!value || !value.IsScalar()) protocol_error(std::string("Missing integer field: ") + key);
    const auto text = value.Scalar();
    U64 result{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), result);
    if (error != std::errc{} || end != text.data() + text.size())
        protocol_error(std::string("Invalid integer field: ") + key);
    return result;
}
U64 number(const YAML::Node& node, const char* key) { return scalar_number(node[key], key); }
U64 optional_number(const YAML::Node& node, const char* key, U64 fallback = 0) {
    return node[key] ? number(node, key) : fallback;
}
std::string text(const YAML::Node& node, const char* key) {
    const auto value = node[key];
    if (!value || !value.IsScalar()) protocol_error(std::string("Missing string field: ") + key);
    return value.Scalar();
}
std::vector<U64> table(const YAML::Node& node) {
    // The observer's one supported cache group is represented as [[block...]].
    if (!node.IsSequence() || node.size() != 1 || !node[0].IsSequence())
        protocol_error("Requires exactly one external KV block-table group");
    std::vector<U64> result;
    for (const auto& block : node[0]) result.push_back(scalar_number(block, "block_table entry"));
    return result;
}
Config session_config(const YAML::Node& message) {
    Config c;
    c.num_layers = number(message, "num_attention_layers");
    c.kv_heads = number(message, "num_kv_heads");
    c.head_dim = number(message, "head_dim");
    c.dtype_bytes = number(message, "kv_element_bytes");
    c.block_tokens = number(message, "block_size");
    c.transaction_bytes = number(message, "transaction_bytes");
    c.max_outstanding = number(message, "max_outstanding");
    c.max_backend_cycles = number(message, "max_backend_cycles");
    c.max_tokens_per_step = c.prefill_chunk_tokens = c.max_active_requests = 1;
#ifdef TINY_VLLM_LIVE_RTL
    c.pool_blocks = optional_number(message, "rtl_pool_blocks", 1);
#else
    c.pool_blocks = 1;
#endif
    validate_geometry(c);
    return c;
}
std::string optional_text(const YAML::Node& node, const char* key) {
    return node[key] ? text(node, key) : "";
}
std::vector<ExternalPlan> plans(const YAML::Node& message) {
    const auto iteration = number(message, "iteration");
    const auto rows = message["requests"];
    if (!rows || !rows.IsSequence() || rows.size() == 0) protocol_error("PLAN requires requests");
    std::vector<ExternalPlan> result;
    for (const auto& row : rows) {
        const auto range = row["token_range"];
        if (!range || !range.IsSequence() || range.size() != 2) protocol_error("PLAN token_range must have two entries");
        result.push_back({iteration, number(row, "prompt_tokens"), scalar_number(range[0], "token_range"),
                          scalar_number(range[1], "token_range"), text(row, "request_id"), table(row["block_table"])});
    }
    return result;
}
std::vector<ExternalCompletion> completions(const YAML::Node& message) {
    const auto rows = message["completions"];
    if (!rows || !rows.IsSequence()) protocol_error("RESULT requires completions");
    std::vector<ExternalCompletion> result;
    for (const auto& row : rows)
        result.push_back({text(row, "request_id"), table(row["block_table"])});
    return result;
}
struct ProtocolSink final : Sink {
    std::ofstream transactions;
    explicit ProtocolSink(const std::string& transaction_log) {
        if (!transaction_log.empty()) {
            transactions.open(transaction_log);
            if (!transactions) protocol_error("Cannot open transaction log");
        }
    }
    void event(const Event&) override {}
    void transaction(const TransactionEvent& event) override {
        if (!transactions) return;
        transactions << "{\"action\":" << quote(event.action)
                     << ",\"request_id\":" << quote(event.request_id)
                     << ",\"iteration\":" << event.step
                     << ",\"layer\":" << event.layer
                     << ",\"address\":" << event.request.address
                     << ",\"bytes\":" << event.request.bytes
                     << ",\"write\":" << (event.request.write ? "true" : "false")
                     << ",\"transaction_id\":" << event.request.id << "}\n";
    }
};
class DelayedTraceBackend final : public Backend {
    TraceBackend trace_;
    std::chrono::milliseconds delay_;
    std::deque<std::pair<U64, std::chrono::steady_clock::time_point>> delayed_;
public:
    explicit DelayedTraceBackend(U64 delay_ms) : delay_(delay_ms) {}
    bool try_submit(const MemoryRequest& request) override { return trace_.try_submit(request); }
    void tick() override {
        trace_.tick();
        while (const auto id = trace_.poll_completion())
            delayed_.emplace_back(*id, std::chrono::steady_clock::now() + delay_);
        if (!delayed_.empty() && delay_.count() > 0) {
            const auto now = std::chrono::steady_clock::now();
            if (delayed_.front().second > now)
                std::this_thread::sleep_until(delayed_.front().second);
        }
    }
    std::optional<U64> poll_completion() override {
        if (delayed_.empty() || delayed_.front().second > std::chrono::steady_clock::now())
            return std::nullopt;
        const auto id = delayed_.front().first;
        delayed_.pop_front();
        return id;
    }
};
}

int main() {
    std::unique_ptr<Config> config;
    std::unique_ptr<Backend> backend;
    std::unique_ptr<ProtocolSink> sink;
    std::unique_ptr<Stats> stats;
    std::unique_ptr<ExternalSession> session;
    std::string line;
    U64 iteration{};
    bool have_iteration = false;
    while (std::getline(std::cin, line)) {
        try {
            const auto message = YAML::Load(line); // JSON is accepted by yaml-cpp.
            const auto type = text(message, "type");
            if (type == "SESSION") {
                if (session) protocol_error("Duplicate SESSION");
                config = std::make_unique<Config>(session_config(message));
#ifdef TINY_VLLM_LIVE_RTL
                if (optional_number(message, "backend_delay_ms") != 0) {
                    protocol_error("RTL live backend does not support backend_delay_ms");
                }
                const auto output = optional_text(message, "rtl_output");
                if (output.empty()) protocol_error("RTL live SESSION requires rtl_output");
                std::filesystem::create_directories(output);
                backend = std::make_unique<RtlBackend>(*config, RtlConfig{}, output);
#else
                const auto delay_ms = optional_number(message, "backend_delay_ms");
                backend = std::make_unique<DelayedTraceBackend>(delay_ms);
#endif
                sink = std::make_unique<ProtocolSink>(optional_text(message, "transaction_log"));
                stats = std::make_unique<Stats>();
                session = std::make_unique<ExternalSession>(*config, *backend, *sink, *stats);
                reply("READY");
            } else if (type == "PLAN") {
                if (!session) protocol_error("PLAN before SESSION");
                iteration = number(message, "iteration");
                const auto before = *stats;
                const auto backend_start = monotonic_ns();
                session->execute_iteration(iteration, plans(message));
                const auto backend_complete = monotonic_ns();
                have_iteration = true;
                reply("BACKEND_DONE", "\"iteration\":" + std::to_string(iteration)
                      + ",\"read_bytes\":" + std::to_string(stats->read_bytes - before.read_bytes)
                      + ",\"write_bytes\":" + std::to_string(stats->write_bytes - before.write_bytes)
                      + ",\"generated\":" + std::to_string(stats->generated - before.generated)
                      + ",\"accepted\":" + std::to_string(stats->accepted - before.accepted)
                      + ",\"completed\":" + std::to_string(stats->completed - before.completed)
                      + ",\"transactions\":" + std::to_string(stats->completed - before.completed)
                      + ",\"backend_cycles\":" + std::to_string(stats->backend_cycles - before.backend_cycles)
                      + ",\"outstanding\":" + std::to_string(stats->outstanding)
                      + ",\"backend_start_ns\":" + std::to_string(backend_start)
                      + ",\"backend_complete_ns\":" + std::to_string(backend_complete));
            } else if (type == "RESULT") {
                if (!session || !have_iteration) protocol_error("RESULT before BACKEND_DONE");
                const auto result_iteration = number(message, "iteration");
                session->apply_result(result_iteration, completions(message));
                have_iteration = false;
                reply("COMMITTED", "\"iteration\":" + std::to_string(result_iteration));
            } else if (type == "CLOSE") {
                if (!session) protocol_error("CLOSE before SESSION");
                session->close();
#ifdef TINY_VLLM_LIVE_RTL
                auto& rtl = static_cast<RtlBackend&>(*backend);
                rtl.verify_drained();
                rtl.finish("ok");
#endif
                reply("CLOSED");
                return 0;
            } else {
                protocol_error("Unknown protocol message: " + type);
            }
        } catch (const Error& error) {
            reply("ERROR", "\"status\":" + quote(error.status) + ",\"message\":" + quote(error.what())
                  + (have_iteration ? ",\"iteration\":" + std::to_string(iteration) : ""));
            return 3;
        } catch (const std::exception& error) {
            reply("ERROR", "\"status\":\"protocol_error\",\"message\":" + quote(error.what()));
            return 3;
        }
    }
    return session ? 3 : 0;
}
