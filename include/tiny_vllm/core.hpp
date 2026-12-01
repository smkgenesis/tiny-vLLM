#pragma once
// Compatibility façade for the original public include path.
#include "tiny_vllm/session.hpp"

#include <deque>
#include <optional>

namespace tiny_vllm {
Config load_config(const std::string& path);
std::vector<ExternalPlan> load_external_plans(const std::string& path);
std::string resolved_yaml(const Config&);
void validate(const Config&); void validate_geometry(const Config&);

class TraceBackend final : public Backend {
    std::optional<U64> pending_; std::deque<U64> completed_;
public:
    bool try_submit(const MemoryRequest&) override;
    void tick() override;
    std::optional<U64> poll_completion() override;
};

void run(const Config&, Backend&, Sink&, Stats&);
void run_external(const Config&, const std::vector<ExternalPlan>&, Backend&, Sink&, Stats&);
}
