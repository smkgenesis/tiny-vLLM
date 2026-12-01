#pragma once
#include "tiny_vllm/backend.hpp"

#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tiny_vllm {

struct Error : std::runtime_error {
    std::string status;
    Error(std::string kind, const std::string& message)
        : std::runtime_error(message), status(std::move(kind)) {}
};

struct Request {
    std::string id;
    U64 arrival_step{}, prompt_tokens{}, output_tokens{};
};

struct Config {
    U64 num_layers{}, kv_heads{}, head_dim{}, dtype_bytes{};
    U64 max_tokens_per_step{}, prefill_chunk_tokens{}, max_active_requests{};
    U64 block_tokens{}, pool_blocks{}, transaction_bytes{}, max_outstanding{};
    U64 max_backend_cycles{10000000};
    std::vector<Request> requests;
};

// A plan supplied by the authoritative external scheduler. block_table uses
// sparse abstract identities; it is not a host allocation request.
struct ExternalPlan {
    U64 iteration{}, prompt_tokens{}, token_begin{}, token_end{};
    std::string request_id;
    std::vector<U64> block_table;
};

// Authoritative RESULT-side lifecycle information.  A completion releases the
// listed abstract block identities only after that iteration's backend work
// has completed.
struct ExternalCompletion {
    std::string request_id;
    std::vector<U64> released_blocks;
};

Config load_config(const std::string& path);
std::vector<ExternalPlan> load_external_plans(const std::string& path);
std::string resolved_yaml(const Config& config);
void validate(const Config& config);
void validate_geometry(const Config& config);

// A one-entry backend with completion on the next virtual cycle.
class TraceBackend final : public Backend {
    std::optional<U64> pending_;
    std::deque<U64> completed_;
public:
    bool try_submit(const MemoryRequest& request) override;
    void tick() override;
    std::optional<U64> poll_completion() override;
};

struct Stats {
    U64 generated{}, accepted{}, completed{}, read_bytes{}, write_bytes{};
    U64 allocated_bytes{}, reserved_bytes{}, valid_kv_bytes{};
    U64 peak_allocated_bytes{}, peak_reserved_bytes{}, peak_valid_kv_bytes{};
    U64 outstanding{}, peak_outstanding{}, backend_cycles{}, serving_steps{};
    U64 admission_step{}, completion_step{}, outputs{}, computed_tokens{};
    U64 admitted_requests{}, completed_requests{}, active_requests{}, peak_active_requests{};
};

struct Event {
    std::string kind;
    U64 step{}, token_begin{}, token_end{};
    Stats state; // Whole-run counters and live global occupancy.
    std::string request_id, reason;
    U64 request_computed{}, request_outputs{}; // This request only.
    std::vector<U64> block_table;
};

struct TransactionEvent {
    std::string action;
    U64 cycle{}, step{}, layer{};
    bool prefill{};
    MemoryRequest request;
    std::string request_id;
};

class Sink {
public:
    virtual ~Sink() = default;
    virtual void event(const Event&) = 0;
    virtual void transaction(const TransactionEvent&) = 0;
    virtual void driver_wait(U64, const std::string&) {}
};

// Statistics remain available on failure; only a normal return means all
// requests completed and their resources were released.
void run(const Config&, Backend&, Sink&, Stats&);

// Small persistent state for externally scheduled work. It validates only
// externally observed progression and ownership; it does not schedule or
// allocate blocks. execute_iteration is a completion barrier; apply_result
// applies the authoritative lifecycle only after that barrier.
class ExternalSession {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    ExternalSession(const Config&, Backend&, Sink&, Stats&);
    ~ExternalSession();
    ExternalSession(ExternalSession&&) noexcept;
    ExternalSession& operator=(ExternalSession&&) noexcept;
    ExternalSession(const ExternalSession&) = delete;
    ExternalSession& operator=(const ExternalSession&) = delete;
    void execute_iteration(U64 iteration, const std::vector<ExternalPlan>&);
    void apply_result(U64 iteration, const std::vector<ExternalCompletion>&);
    void close();
};

// Recorded-plan compatibility wrapper over ExternalSession.  It deliberately
// applies empty lifecycle records because legacy STEP 04 plan files contain
// PLAN records only; it therefore cannot claim a closed live session.
void run_external(const Config&, const std::vector<ExternalPlan>&, Backend&, Sink&, Stats&);
}
