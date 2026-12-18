// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — Co-Processor #4: <verify> offline deterministic static code,
// JSON Schema, propositional logic, and unified diff verifier.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_VERIFY_COPROC_HPP
#define COPROC_VERIFY_COPROC_HPP

#include <coproc/bus.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace coproc {

struct VerifyConfig {
  size_t max_input_bytes = 65536;
  size_t max_output_bytes = 8192;
  size_t max_json_depth = 64;
  size_t max_logic_vars = 16;
  size_t max_diagnostics = 12;
  uint64_t deterministic_budget = 2'000'000;
  std::chrono::milliseconds timeout{500};
  std::string tag = "verify";
};

class VerifyCoprocessor final : public ICoprocessor {
public:
  explicit VerifyCoprocessor(VerifyConfig cfg = {});
  ~VerifyCoprocessor() override = default;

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
  bool allows_raw_body() const noexcept override { return true; }

  CoResult execute(const CoRequest& req, CancelFlag& cancel_flag) override;

  const VerifyConfig& config() const noexcept { return cfg_; }

private:
  VerifyConfig cfg_;
};

/* OMNI-ONLY (Q1a): Fast synchronous tree-sitter syntax-only check for silent-pass PostDraft hook.
 * Returns true iff `lang` is a supported tree-sitter language AND syntax/AST errors were found
 * (writing a compact diagnostic string to `*err_out`). Returns false on clean `syntax_ok`
 * or unsupported/unknown language (0 tokens injected, 0 false-OK anchoring). */
bool verify_treesitter_syntax_only(std::string_view lang,
                                   std::string_view code,
                                   std::string* err_out,
                                   size_t max_diagnostics = 8,
                                   size_t max_output_bytes = 2048);

} // namespace coproc

#endif // COPROC_VERIFY_COPROC_HPP
