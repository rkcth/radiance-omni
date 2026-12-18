// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — Co-Processor #8: <music> deterministic symbolic music engine
// (chords, scales, intervals, keys, transposition, SATB voice-leading, MusicXML 4.0
// & ABC notation rhythmic/structural validation, summary, and abc2mxml conversion).
// Zero external dependencies, sub-millisecond pure offline deterministic C++.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_MUSIC_COPROC_HPP
#define COPROC_MUSIC_COPROC_HPP

#include <coproc/bus.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace coproc {

struct MusicConfig {
  size_t max_input_bytes = 65536;
  size_t max_output_bytes = 12288;
  uint64_t deterministic_budget = 1'000'000;
  std::chrono::milliseconds timeout{150};
  std::string tag = "music";
};

class MusicCoprocessor final : public ICoprocessor {
public:
  explicit MusicCoprocessor(MusicConfig cfg = {});
  ~MusicCoprocessor() override = default;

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
  // MusicXML contains XML angle-bracket tags; raw body prevents nested-tag rejection.
  bool allows_raw_body() const noexcept override { return true; }

  CoResult execute(const CoRequest& req, CancelFlag& cancel_flag) override;

  const MusicConfig& config() const noexcept { return cfg_; }

private:
  MusicConfig cfg_;
};

} // namespace coproc

#endif // COPROC_MUSIC_COPROC_HPP
