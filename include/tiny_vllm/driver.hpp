#pragma once
#include "tiny_vllm/workload.hpp"

namespace tiny_vllm {
class TransactionDriver {
    ModelGeometry geometry_; DriverLimits limits_; Backend& backend_; Sink& sink_; Stats& stats_;
public:
    TransactionDriver(ModelGeometry, DriverLimits, Backend&, Sink&, Stats&);
    void execute(const std::vector<ExecutionPlan>&);
};
}
