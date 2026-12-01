#pragma once
#include "tiny_vllm/driver.hpp"

namespace tiny_vllm {
class ExternalSession {
    struct Impl; std::unique_ptr<Impl> impl_;
public:
    ExternalSession(const Config&, Backend&, Sink&, Stats&); ~ExternalSession();
    ExternalSession(ExternalSession&&) noexcept; ExternalSession& operator=(ExternalSession&&) noexcept;
    ExternalSession(const ExternalSession&) = delete; ExternalSession& operator=(const ExternalSession&) = delete;
    void execute_iteration(U64, const std::vector<ExternalPlan>&); void apply_result(U64, const std::vector<ExternalCompletion>&); void close();
};
}
