// coproc_proto — Co-Processor #2: <math>/<cas> exact calculator + symbolic CAS.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_MATH_COPROC_HPP
#define COPROC_MATH_COPROC_HPP

#include <coproc/bus.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace coproc {

namespace math {
class MathEnvStore;
}

struct MathConfig {
  size_t max_ast_depth = 64;
  size_t max_ast_nodes = 2048;
  size_t max_poly_degree = 64;
  size_t max_bigint_bits = 4096;
  size_t max_input_bytes = 4096;
  size_t max_output_bytes = 8192;
  uint64_t deterministic_budget = 2'000'000;
  std::chrono::milliseconds timeout{2000};
  std::string tag = "math";
  bool allow_cas_alias = true; // also answers to <cas>
};

class MathCoprocessor final : public ICoprocessor {
public:
  explicit MathCoprocessor(MathConfig cfg = {});
  ~MathCoprocessor() override;

  std::string tag() const override { return cfg_.tag; }
  PermissionClass permission() const override {
    return PermissionClass::PureOfflineDeterministic;
  }
  CoProcessorLimits limits() const override {
    CoProcessorLimits l;
    l.max_input_bytes = cfg_.max_input_bytes;
    l.max_output_bytes = cfg_.max_output_bytes;
    l.deterministic_budget = cfg_.deterministic_budget;
    l.timeout = cfg_.timeout;
    return l;
  }

  CoResult execute(const CoRequest& req, CancelFlag& cancel_flag) override;

  const MathConfig& config() const noexcept { return cfg_; }

  static bool is_supported_tag(std::string_view tag, bool allow_cas_alias);

private:
  MathConfig cfg_;
  std::unique_ptr<math::MathEnvStore> env_store_;
};

} // namespace coproc

#endif // COPROC_MATH_COPROC_HPP