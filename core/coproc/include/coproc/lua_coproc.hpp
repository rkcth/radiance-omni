// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — Co-Processor #7: <lua> air-gapped pure sandboxed Lua 5.4.7 VM
// for deterministic sub-millisecond hypothesis micro-testing inside <think>.
// Zero filesystem, zero OS, zero network, zero bytecode loading, hard RAM + op caps.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_LUA_COPROC_HPP
#define COPROC_LUA_COPROC_HPP

#include <coproc/bus.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace coproc {

struct LuaConfig {
  size_t max_input_bytes = 32768;
  size_t max_output_bytes = 8192;
  size_t max_memory_bytes = 4 * 1024 * 1024; // hard 4 MiB per-call allocator ceiling
  uint64_t deterministic_budget = 2'000'000; // hard VM instruction cap (~10ms max; 0 = wall timeout only)
  std::chrono::milliseconds timeout{200};    // hard wall deadline
  std::string tag = "lua";
  bool omni_sandbox_mode = false;            // OMNI-ONLY: isolated prelude + chunk + structured error status
};

class LuaCoprocessor final : public ICoprocessor {
public:
  explicit LuaCoprocessor(LuaConfig cfg = {});
  ~LuaCoprocessor() override = default;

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

  const LuaConfig& config() const noexcept { return cfg_; }

private:
  LuaConfig cfg_;
};

} // namespace coproc

#endif // COPROC_LUA_COPROC_HPP
