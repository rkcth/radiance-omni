// coproc_proto — Co-Processor #3: <text> deterministic text/JSON/regex tools.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_TEXT_COPROC_HPP
#define COPROC_TEXT_COPROC_HPP

#include <coproc/bus.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace coproc {

struct TextConfig {
  size_t max_input_bytes = 65536;
  size_t max_output_bytes = 8192;
  size_t max_json_depth = 64;
  size_t max_regex_states = 512;
  uint64_t deterministic_budget = 2'000'000;
  std::chrono::milliseconds timeout{500};
  std::string tag = "text";
};

class TextCoprocessor final : public ICoprocessor {
public:
  explicit TextCoprocessor(TextConfig cfg = {});
  ~TextCoprocessor() override = default;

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

  const TextConfig& config() const noexcept { return cfg_; }

private:
  TextConfig cfg_;
};

} // namespace coproc

#endif // COPROC_TEXT_COPROC_HPP