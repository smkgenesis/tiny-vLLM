#include "tiny_vllm/core.hpp"

#include <charconv>
#include <iostream>
#include <memory>
#include <string_view>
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
    c.max_tokens_per_step = c.prefill_chunk_tokens = c.max_active_requests = c.pool_blocks = 1;
    validate_geometry(c);
    return c;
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
    void event(const Event&) override {}
    void transaction(const TransactionEvent&) override {}
};
}

int main() {
    std::unique_ptr<Config> config;
    std::unique_ptr<TraceBackend> backend;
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
                backend = std::make_unique<TraceBackend>();
                sink = std::make_unique<ProtocolSink>();
                stats = std::make_unique<Stats>();
                session = std::make_unique<ExternalSession>(*config, *backend, *sink, *stats);
                reply("READY");
            } else if (type == "PLAN") {
                if (!session) protocol_error("PLAN before SESSION");
                iteration = number(message, "iteration");
                const auto before = *stats;
                session->execute_iteration(iteration, plans(message));
                have_iteration = true;
                reply("BACKEND_DONE", "\"iteration\":" + std::to_string(iteration)
                      + ",\"read_bytes\":" + std::to_string(stats->read_bytes - before.read_bytes)
                      + ",\"write_bytes\":" + std::to_string(stats->write_bytes - before.write_bytes)
                      + ",\"transactions\":" + std::to_string(stats->completed - before.completed)
                      + ",\"backend_cycles\":" + std::to_string(stats->backend_cycles - before.backend_cycles)
                      + ",\"outstanding\":" + std::to_string(stats->outstanding));
            } else if (type == "RESULT") {
                if (!session || !have_iteration) protocol_error("RESULT before BACKEND_DONE");
                const auto result_iteration = number(message, "iteration");
                session->apply_result(result_iteration, completions(message));
                have_iteration = false;
                reply("COMMITTED", "\"iteration\":" + std::to_string(result_iteration));
            } else if (type == "CLOSE") {
                if (!session) protocol_error("CLOSE before SESSION");
                session->close();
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
