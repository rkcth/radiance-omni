/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * cos_bus_abi_v1.cpp — Implementation of frozen cos_bus_abi_v1 envelope formatter,
 * injection-safe escaping, per-turn resource ledger, cancellation-safe generation IDs,
 * and cloneable CoprocSession (C++20 + C ABI).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <coproc/cos_bus_abi_v1.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace {

constexpr CosTagSpec kV1Tags[COS_TAG_COUNT] = {
    {COS_TAG_KB,     "kb",     "<kb>",     "</kb>",     "kb_out",     "</kb_out>"},
    {COS_TAG_MATH,   "math",   "<math>",   "</math>",   "math_out",   "</math_out>"},
    {COS_TAG_VERIFY, "verify", "<verify>", "</verify>", "verify_out", "</verify_out>"},
    {COS_TAG_LUA,    "lua",    "<lua>",    "</lua>",    "lua_out",    "</lua_out>"},
    {COS_TAG_SYM,    "sym",    "<sym>",    "</sym>",    "sym_out",    "</sym_out>"},
    {COS_TAG_TEXT,   "text",   "<text>",   "</text>",   "text_out",   "</text_out>"},
    {COS_TAG_MUSIC,  "music",  "<music>",  "</music>",  "music_out",  "</music_out>"},
};

inline char ascii_lower_ch(char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
}

bool starts_with_ci(std::string_view hay, size_t pos, std::string_view needle) noexcept {
  if (pos + needle.size() > hay.size()) return false;
  for (size_t i = 0; i < needle.size(); ++i) {
    if (ascii_lower_ch(hay[pos + i]) != ascii_lower_ch(needle[i])) return false;
  }
  return true;
}

bool is_tag_ident_char(char c) noexcept {
  unsigned char uc = static_cast<unsigned char>(c);
  return (uc >= 'a' && uc <= 'z') || (uc >= 'A' && uc <= 'Z') ||
         (uc >= '0' && uc <= '9') || c == '_' || c == '-';
}

bool is_tag_delim(char c) noexcept {
  return c == '>' || c == '/' || c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

// Returns true if `<` at raw[pos] opens a potentially dangerous tool, think, emit,
// or observation-envelope tag (`</*_out>`, `<kb>`, `</kb>`, `</think>`, `<emit`, etc.).
bool is_dangerous_angle_tag(std::string_view raw, size_t pos) noexcept {
  if (pos >= raw.size() || raw[pos] != '<') return false;
  size_t i = pos + 1;
  while (i < raw.size() && (raw[i] == ' ' || raw[i] == '\t')) ++i;
  if (i < raw.size() && raw[i] == '/') {
    ++i;
    while (i < raw.size() && (raw[i] == ' ' || raw[i] == '\t')) ++i;
  }
  const size_t name_start = i;
  while (i < raw.size() && is_tag_ident_char(raw[i])) ++i;
  const size_t name_len = i - name_start;
  if (name_len == 0) return false;
  // Require tag boundary (or end-of-string to neutralize truncated tag fragments too).
  if (i < raw.size() && !is_tag_delim(raw[i])) return false;

  std::string lower_name;
  lower_name.reserve(name_len);
  for (size_t k = 0; k < name_len; ++k) {
    lower_name.push_back(ascii_lower_ch(raw[name_start + k]));
  }
  // Any `*_out` observation envelope tag (open or close).
  if (lower_name.size() >= 4 &&
      lower_name.compare(lower_name.size() - 4, 4, "_out") == 0) {
    return true;
  }
  static constexpr std::string_view kReserved[] = {
      "kb", "math", "cas", "verify", "lua", "sym", "text", "music",
      "store", "recall", "py", "think", "emit", "coproc-result", "coproc_result",
  };
  for (std::string_view r : kReserved) {
    if (lower_name == r) return true;
  }
  return false;
}

// UTF-8 safe prefix length <= max_bytes that also avoids slicing an `&lt;` or `&#91;` entity.
size_t safe_truncate_pos(std::string_view s, size_t max_bytes) noexcept {
  if (s.size() <= max_bytes) return s.size();
  size_t cut = max_bytes;
  // Step back over UTF-8 continuation bytes (10xxxxxx).
  while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0u) == 0x80u) {
    --cut;
  }
  // Do not split an XML/HTML numeric/named entity introduced by escaping (up to 6 bytes).
  size_t scan_back = cut > 6 ? cut - 6 : 0;
  for (size_t k = cut; k > scan_back; --k) {
    if (s[k - 1] == '&') {
      // Check if there is a ';' before cut; if not, back up before '&'.
      bool closed = false;
      for (size_t m = k; m < cut; ++m) {
        if (s[m] == ';') {
          closed = true;
          break;
        }
      }
      if (!closed) cut = k - 1;
      break;
    }
  }
  return cut;
}

char* dup_cstr(const std::string& s) {
  char* p = static_cast<char*>(std::malloc(s.size() + 1));
  if (!p) return nullptr;
  if (!s.empty()) std::memcpy(p, s.data(), s.size());
  p[s.size()] = '\0';
  return p;
}

std::string trim_ascii_copy(std::string_view s) {
  size_t b = 0;
  size_t e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

} // namespace

// ---------------------------------------------------------------------------
// C ABI tag & enum helpers
// ---------------------------------------------------------------------------

extern "C" {

const CosTagSpec* cos_v1_tag_table(size_t* out_count) {
  if (out_count) *out_count = COS_TAG_COUNT;
  return kV1Tags;
}

CosTagId cos_tag_from_name(const char* name) {
  if (!name || !*name) return COS_TAG_UNKNOWN;
  for (size_t i = 0; i < COS_TAG_COUNT; ++i) {
    if (std::strcmp(name, kV1Tags[i].tag_name) == 0) {
      return kV1Tags[i].id;
    }
  }
  return COS_TAG_UNKNOWN;
}

const char* cos_tag_name(CosTagId id) {
  if (static_cast<size_t>(id) < COS_TAG_COUNT) {
    return kV1Tags[static_cast<size_t>(id)].tag_name;
  }
  return "unknown";
}

const char* cos_obs_tag_name(CosTagId id) {
  if (static_cast<size_t>(id) < COS_TAG_COUNT) {
    return kV1Tags[static_cast<size_t>(id)].obs_tag_name;
  }
  return "coproc_out";
}

int cos_is_v1_abi_tag(const char* name) {
  return cos_tag_from_name(name) != COS_TAG_UNKNOWN ? 1 : 0;
}

const char* cos_status_str(CosStatus status) {
  switch (status) {
    case COS_STATUS_OK:          return "OK";
    case COS_STATUS_ERR:         return "ERR";
    case COS_STATUS_PARTIAL:     return "PARTIAL";
    case COS_STATUS_EMPTY:       return "EMPTY";
    case COS_STATUS_TIMEOUT:     return "TIMEOUT";
    case COS_STATUS_UNSUPPORTED: return "UNSUPPORTED";
  }
  return "ERR";
}

const char* cos_code_str(CosCode code) {
  switch (code) {
    case COS_CODE_EXACT:                return "EXACT";
    case COS_CODE_APPROX:               return "APPROX";
    case COS_CODE_UNKNOWN:              return "UNKNOWN";
    case COS_CODE_INSUFFICIENT_CONTEXT: return "INSUFFICIENT_CONTEXT";
    case COS_CODE_SYNTAX_DIAG:          return "SYNTAX_DIAG";
    case COS_CODE_BUDGET_EXCEEDED:      return "BUDGET_EXCEEDED";
    case COS_CODE_DUPLICATE_CALL:       return "DUPLICATE_CALL";
    case COS_CODE_STALE_GEN:            return "STALE_GEN";
    case COS_CODE_INVALID_QUERY:        return "INVALID_QUERY";
  }
  return "UNKNOWN";
}

const char* cos_severity_str(CosSeverity severity) {
  switch (severity) {
    case COS_SEVERITY_INFO:  return "INFO";
    case COS_SEVERITY_WARN:  return "WARN";
    case COS_SEVERITY_ERROR: return "ERROR";
  }
  return "ERROR";
}

CosLedgerConfigC cos_ledger_config_default(void) {
  CosLedgerConfigC c{};
  c.struct_size = static_cast<uint32_t>(sizeof(CosLedgerConfigC));
  c.abi_version = COS_BUS_ABI_VERSION;
  c.max_calls = COS_LEDGER_DEFAULT_MAX_CALLS;
  c.max_obs_tokens = COS_LEDGER_DEFAULT_MAX_OBS_TOKENS;
  c.max_exec_ms = COS_LEDGER_DEFAULT_MAX_EXEC_MS;
  c.reserved_final_ctx = COS_LEDGER_DEFAULT_RESERVED_FINAL_CTX;
  c.duplicate_breaker = 1;
  return c;
}

CosEnvelopeOptionsC cos_envelope_options_default(void) {
  CosEnvelopeOptionsC c{};
  c.struct_size = static_cast<uint32_t>(sizeof(CosEnvelopeOptionsC));
  c.abi_version = COS_BUS_ABI_VERSION;
  c.max_payload_bytes = COS_ENVELOPE_DEFAULT_MAX_BYTES;
  c.max_payload_tokens = COS_ENVELOPE_DEFAULT_MAX_TOKENS;
  c.mark_truncated_partial = 1;
  return c;
}

} // extern "C"

// ---------------------------------------------------------------------------
// C++20 cos_bus_abi_v1 implementation
// ---------------------------------------------------------------------------

namespace coproc {

CosEnvelopeOptions CosEnvelopeOptions::from_c(const CosEnvelopeOptionsC* c) noexcept {
  CosEnvelopeOptions o;
  if (!c) return o;
  if (c->max_payload_bytes > 0) o.max_payload_bytes = c->max_payload_bytes;
  if (c->max_payload_tokens > 0) o.max_payload_tokens = c->max_payload_tokens;
  o.mark_truncated_partial = (c->mark_truncated_partial != 0);
  return o;
}

CosLedgerConfig CosLedgerConfig::from_c(const CosLedgerConfigC* c) noexcept {
  CosLedgerConfig o;
  if (!c) return o;
  o.max_calls = c->max_calls;
  o.max_obs_tokens = c->max_obs_tokens;
  o.max_exec_ms = c->max_exec_ms;
  o.reserved_final_ctx = c->reserved_final_ctx;
  o.duplicate_breaker = (c->duplicate_breaker != 0);
  return o;
}

uint32_t cos_estimate_tokens(std::string_view s) noexcept {
  if (s.empty()) return 0;
  return static_cast<uint32_t>((s.size() + 3u) / 4u);
}

void cos_status_from_error(ErrorCode err,
                           CosStatus& out_status,
                           CosCode& out_code,
                           CosSeverity& out_severity) noexcept {
  switch (err) {
    case ErrorCode::Ok:
      out_status = COS_STATUS_OK;
      out_code = COS_CODE_EXACT;
      out_severity = COS_SEVERITY_INFO;
      return;
    case ErrorCode::Timeout:
      out_status = COS_STATUS_TIMEOUT;
      out_code = COS_CODE_BUDGET_EXCEEDED;
      out_severity = COS_SEVERITY_WARN;
      return;
    case ErrorCode::BudgetExhausted:
      out_status = COS_STATUS_ERR;
      out_code = COS_CODE_BUDGET_EXCEEDED;
      out_severity = COS_SEVERITY_WARN;
      return;
    case ErrorCode::LimitExceeded:
      out_status = COS_STATUS_ERR;
      out_code = COS_CODE_BUDGET_EXCEEDED;
      out_severity = COS_SEVERITY_WARN;
      return;
    case ErrorCode::InvalidQuery:
      out_status = COS_STATUS_ERR;
      out_code = COS_CODE_INVALID_QUERY;
      out_severity = COS_SEVERITY_ERROR;
      return;
    case ErrorCode::Cancelled:
      out_status = COS_STATUS_ERR;
      out_code = COS_CODE_STALE_GEN;
      out_severity = COS_SEVERITY_WARN;
      return;
    case ErrorCode::Denied:
      out_status = COS_STATUS_UNSUPPORTED;
      out_code = COS_CODE_UNKNOWN;
      out_severity = COS_SEVERITY_ERROR;
      return;
    case ErrorCode::Internal:
      out_status = COS_STATUS_ERR;
      out_code = COS_CODE_UNKNOWN;
      out_severity = COS_SEVERITY_ERROR;
      return;
  }
  out_status = COS_STATUS_ERR;
  out_code = COS_CODE_UNKNOWN;
  out_severity = COS_SEVERITY_ERROR;
}

CosEnvelopeMeta cos_meta_from_outcome(std::string_view tag, const CallOutcome& out) {
  CosEnvelopeMeta m;
  m.call_id = out.call_id;
  m.tag.assign(tag);
  if (out.has_cos_meta && out.error == ErrorCode::Ok) {
    m.status = static_cast<CosStatus>(out.cos_status);
    m.code = static_cast<CosCode>(out.cos_code);
    m.severity = static_cast<CosSeverity>(out.cos_severity);
    m.hits = out.cos_hits;
    m.pack = out.cos_pack;
  } else {
    cos_status_from_error(out.error, m.status, m.code, m.severity);
    if (out.has_cos_meta) {
      m.hits = out.cos_hits;
      m.pack = out.cos_pack;
    }
  }
  return m;
}

std::string cos_escape_payload(std::string_view raw) {
  std::string out;
  out.reserve(raw.size() + 16);
  for (size_t i = 0; i < raw.size(); ++i) {
    unsigned char uc = static_cast<unsigned char>(raw[i]);
    if (uc == '\r') {
      if (i + 1 < raw.size() && raw[i + 1] == '\n') continue;
      out.push_back('\n');
      continue;
    }
    if ((uc < 0x20u && uc != '\n' && uc != '\t') || uc == 0x7Fu) {
      continue; // strip control bytes including NUL
    }
    if (raw[i] == '<' && is_dangerous_angle_tag(raw, i)) {
      out += "&lt;";
      continue;
    }
    if (raw[i] == '[' &&
        (starts_with_ci(raw, i, "[coproc_result") ||
         starts_with_ci(raw, i, "[/coproc_result") ||
         starts_with_ci(raw, i, "[coproc_err:"))) {
      out += "&#91;";
      continue;
    }
    out.push_back(raw[i]);
  }
  return out;
}

std::string cos_escape_attr(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  for (char c : raw) {
    unsigned char uc = static_cast<unsigned char>(c);
    if (uc < 0x20u || uc == 0x7Fu) continue;
    const bool safe = (uc >= 'a' && uc <= 'z') || (uc >= 'A' && uc <= 'Z') ||
                      (uc >= '0' && uc <= '9') || c == '@' || c == '.' ||
                      c == '_' || c == '-' || c == ':' || c == '/' || c == '+';
    out.push_back(safe ? c : '_');
    if (out.size() >= 128) break;
  }
  return out;
}

CosFormattedEnvelope cos_format_observation_envelope(
    const CosEnvelopeMeta& meta,
    std::string_view raw_payload,
    const CosEnvelopeOptions& opts) {
  CosFormattedEnvelope res;
  res.status = meta.status;
  res.code = meta.code;
  res.severity = meta.severity;
  res.truncated = meta.truncated;

  // Determine observation tag name strictly from v1 table when known, else safe fallback.
  std::string obs_tag;
  const CosTagId tid = cos_tag_from_name(meta.tag.c_str());
  if (tid != COS_TAG_UNKNOWN) {
    obs_tag = cos_obs_tag_name(tid);
  } else if (is_valid_tag_name(meta.tag)) {
    obs_tag = meta.tag + "_out";
  } else {
    obs_tag = "coproc_out";
  }

  std::string body = cos_escape_payload(raw_payload);

  // Enforce per-call byte and token truncation caps cleanly.
  size_t cap_bytes = opts.max_payload_bytes;
  if (opts.max_payload_tokens > 0) {
    const size_t tok_bytes = opts.max_payload_tokens * 4u;
    if (cap_bytes == 0 || tok_bytes < cap_bytes) cap_bytes = tok_bytes;
  }
  static constexpr std::string_view kTruncMarker = "...[truncated]";
  if (cap_bytes > 0 && body.size() > cap_bytes) {
    res.truncated = true;
    if (opts.mark_truncated_partial && res.status == COS_STATUS_OK) {
      res.status = COS_STATUS_PARTIAL;
    }
    if (cap_bytes > kTruncMarker.size()) {
      const size_t cut = safe_truncate_pos(body, cap_bytes - kTruncMarker.size());
      body.resize(cut);
      body.append(kTruncMarker);
    } else {
      body.resize(safe_truncate_pos(body, cap_bytes));
    }
  }

  // Deterministic 1-line header in canonical attribute order:
  //   call_id, status, code, severity [, hits] [, pack] [, truncated]
  std::string env;
  env.reserve(body.size() + 160);
  env.push_back('<');
  env += obs_tag;
  env += " call_id=\"";
  env += std::to_string(meta.call_id);
  env += "\" status=\"";
  env += cos_status_str(res.status);
  env += "\" code=\"";
  env += cos_code_str(res.code);
  env += "\" severity=\"";
  env += cos_severity_str(res.severity);
  env.push_back('"');
  if (meta.hits >= 0) {
    env += " hits=\"";
    env += std::to_string(meta.hits);
    env.push_back('"');
  }
  if (!meta.pack.empty()) {
    const std::string safe_pack = cos_escape_attr(meta.pack);
    if (!safe_pack.empty()) {
      env += " pack=\"";
      env += safe_pack;
      env.push_back('"');
    }
  }
  if (res.truncated) {
    env += " truncated=\"true\"";
  }
  env.push_back('>');
  env += body;
  env += "</";
  env += obs_tag;
  env.push_back('>');

  res.body = std::move(body);
  res.est_tokens = cos_estimate_tokens(env);
  res.text = std::move(env);
  return res;
}

// ---------------------------------------------------------------------------
// CosTurnLedger
// ---------------------------------------------------------------------------

CosTurnLedger::CosTurnLedger(CosLedgerConfig cfg) : cfg_(cfg) {}

CosTurnLedger::CosTurnLedger(const CosTurnLedger& other) {
  std::lock_guard<std::mutex> lk(other.mu_);
  cfg_ = other.cfg_;
  current_gen_id_ = other.current_gen_id_;
  next_call_id_ = other.next_call_id_;
  calls_used_ = other.calls_used_;
  in_flight_ = 0; // Cloned session starts with zero borrowed in-flight tasks.
  obs_tokens_used_ = other.obs_tokens_used_;
  exec_ms_used_ = other.exec_ms_used_;
  seen_calls_ = other.seen_calls_;
}

CosTurnLedger& CosTurnLedger::operator=(const CosTurnLedger& other) {
  if (this == &other) return *this;
  std::scoped_lock lk(mu_, other.mu_);
  cfg_ = other.cfg_;
  current_gen_id_ = other.current_gen_id_;
  next_call_id_ = other.next_call_id_;
  calls_used_ = other.calls_used_;
  in_flight_ = 0;
  obs_tokens_used_ = other.obs_tokens_used_;
  exec_ms_used_ = other.exec_ms_used_;
  seen_calls_ = other.seen_calls_;
  return *this;
}

uint64_t CosTurnLedger::current_gen() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return current_gen_id_;
}

uint64_t CosTurnLedger::next_call_id() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return next_call_id_;
}

uint64_t CosTurnLedger::reset_turn() {
  std::lock_guard<std::mutex> lk(mu_);
  ++current_gen_id_;
  if (current_gen_id_ == 0) ++current_gen_id_;
  calls_used_ = 0;
  in_flight_ = 0;
  obs_tokens_used_ = 0;
  exec_ms_used_ = 0;
  seen_calls_.clear();
  return current_gen_id_;
}

uint64_t CosTurnLedger::invalidate_generation() {
  std::lock_guard<std::mutex> lk(mu_);
  ++current_gen_id_;
  if (current_gen_id_ == 0) ++current_gen_id_;
  in_flight_ = 0;
  return current_gen_id_;
}

uint32_t CosTurnLedger::available_obs_tokens(uint32_t remaining_ctx_tokens) const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  if (remaining_ctx_tokens <= cfg_.reserved_final_ctx) return 0;
  const uint32_t ctx_room = remaining_ctx_tokens - cfg_.reserved_final_ctx;
  if (obs_tokens_used_ >= cfg_.max_obs_tokens) return 0;
  const uint32_t turn_room = cfg_.max_obs_tokens - obs_tokens_used_;
  return std::min(ctx_room, turn_room);
}

CosAdmitResult CosTurnLedger::try_admit(std::string_view tag,
                                        std::string_view canonical_query,
                                        uint32_t remaining_ctx_tokens,
                                        uint64_t expected_gen_id) {
  std::lock_guard<std::mutex> lk(mu_);
  CosAdmitResult r;
  r.gen_id = current_gen_id_;
  r.call_id = next_call_id_++;
  if (r.call_id == 0) r.call_id = next_call_id_++;

  if (expected_gen_id != 0 && expected_gen_id != current_gen_id_) {
    r.admitted = false;
    r.status = COS_STATUS_ERR;
    r.code = COS_CODE_STALE_GEN;
    r.severity = COS_SEVERITY_WARN;
    return r;
  }

  // Reserve final-answer context strictly.
  if (remaining_ctx_tokens < cfg_.reserved_final_ctx) {
    r.admitted = false;
    r.status = COS_STATUS_ERR;
    r.code = COS_CODE_BUDGET_EXCEEDED;
    r.severity = COS_SEVERITY_WARN;
    return r;
  }

  // Per-turn call count, observation token, and wall execution time caps.
  if (calls_used_ + in_flight_ >= cfg_.max_calls ||
      obs_tokens_used_ >= cfg_.max_obs_tokens ||
      exec_ms_used_ >= cfg_.max_exec_ms) {
    r.admitted = false;
    r.status = COS_STATUS_ERR;
    r.code = COS_CODE_BUDGET_EXCEEDED;
    r.severity = COS_SEVERITY_WARN;
    return r;
  }

  // Duplicate-identical-call loop breaker.
  std::string key;
  key.reserve(tag.size() + 1 + canonical_query.size());
  key.append(tag);
  key.push_back('\0');
  key.append(canonical_query);
  if (cfg_.duplicate_breaker && seen_calls_.count(key) > 0) {
    r.admitted = false;
    r.status = COS_STATUS_ERR;
    r.code = COS_CODE_DUPLICATE_CALL;
    r.severity = COS_SEVERITY_WARN;
    return r;
  }

  if (cfg_.duplicate_breaker) {
    seen_calls_.insert(std::move(key));
  }
  ++in_flight_;
  r.admitted = true;
  r.status = COS_STATUS_OK;
  r.code = COS_CODE_EXACT;
  r.severity = COS_SEVERITY_INFO;
  return r;
}

CosCommitResult CosTurnLedger::commit_if_gen(uint64_t gen_id,
                                             uint32_t obs_tokens,
                                             uint64_t exec_ms,
                                             uint32_t remaining_ctx_tokens) {
  std::lock_guard<std::mutex> lk(mu_);
  CosCommitResult r;
  // Atomic cancellation-safe generation guard: late completions from canceled/recycled
  // slots MUST NOT mutate any session or ledger state!
  if (gen_id != current_gen_id_) {
    r.committed = false;
    r.status = COS_STATUS_ERR;
    r.code = COS_CODE_STALE_GEN;
    r.severity = COS_SEVERITY_WARN;
    return r;
  }
  if (in_flight_ > 0) --in_flight_;

  if (calls_used_ >= cfg_.max_calls) {
    r.committed = false;
    r.status = COS_STATUS_ERR;
    r.code = COS_CODE_BUDGET_EXCEEDED;
    r.severity = COS_SEVERITY_WARN;
    return r;
  }
  if (remaining_ctx_tokens < cfg_.reserved_final_ctx ||
      obs_tokens > (remaining_ctx_tokens - cfg_.reserved_final_ctx) ||
      obs_tokens > (cfg_.max_obs_tokens - obs_tokens_used_)) {
    r.committed = false;
    r.status = COS_STATUS_ERR;
    r.code = COS_CODE_BUDGET_EXCEEDED;
    r.severity = COS_SEVERITY_WARN;
    return r;
  }
  if (exec_ms > (cfg_.max_exec_ms - exec_ms_used_)) {
    r.committed = false;
    r.status = COS_STATUS_TIMEOUT;
    r.code = COS_CODE_BUDGET_EXCEEDED;
    r.severity = COS_SEVERITY_WARN;
    return r;
  }

  ++calls_used_;
  obs_tokens_used_ += obs_tokens;
  exec_ms_used_ += exec_ms;
  r.committed = true;
  r.status = COS_STATUS_OK;
  r.code = COS_CODE_EXACT;
  r.severity = COS_SEVERITY_INFO;
  return r;
}

void CosTurnLedger::release_inflight_if_gen(uint64_t gen_id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (gen_id == current_gen_id_ && in_flight_ > 0) {
    --in_flight_;
  }
}

CosLedgerStatsC CosTurnLedger::stats() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  CosLedgerStatsC s{};
  s.struct_size = static_cast<uint32_t>(sizeof(CosLedgerStatsC));
  s.abi_version = COS_BUS_ABI_VERSION;
  s.current_gen_id = current_gen_id_;
  s.next_call_id = next_call_id_;
  s.calls_used = calls_used_;
  s.obs_tokens_used = obs_tokens_used_;
  s.exec_ms_used = exec_ms_used_;
  s.unique_calls_seen = static_cast<uint32_t>(seen_calls_.size());
  return s;
}

// ---------------------------------------------------------------------------
// Cloneable CoprocSession
// ---------------------------------------------------------------------------

static std::atomic<uint64_t> g_next_session_uid{1};

CoprocSession::CoprocSession(CoprocBus& bus,
                             std::string tenant,
                             CosTurnLedger ledger,
                             CosEnvelopeOptions env_opts,
                             std::vector<std::string> skillpacks,
                             std::vector<InlineFile> inline_files,
                             bool inline_files_truncated)
    : bus_(bus),
      session_uid_(g_next_session_uid.fetch_add(1, std::memory_order_relaxed)),
      tenant_(std::move(tenant)),
      ledger_(std::move(ledger)),
      env_opts_(env_opts),
      mounted_skillpacks_(std::move(skillpacks)),
      inline_files_(std::move(inline_files)),
      inline_files_truncated_(inline_files_truncated) {}

std::unique_ptr<CoprocSession> CoprocSession::create_session(
    CoprocBus& bus,
    std::string tenant,
    CosLedgerConfig ledger_cfg,
    CosEnvelopeOptions env_opts,
    std::vector<std::string> skillpacks) {
  if (tenant.empty()) tenant = "default";
  return std::unique_ptr<CoprocSession>(
      new CoprocSession(bus, std::move(tenant), CosTurnLedger(ledger_cfg), env_opts,
                        std::move(skillpacks)));
}

std::unique_ptr<CoprocSession> CoprocSession::clone_session() const {
  return std::unique_ptr<CoprocSession>(
      new CoprocSession(bus_, tenant_, ledger_, env_opts_, mounted_skillpacks_,
                        inline_files_, inline_files_truncated_));
}

uint64_t CoprocSession::reset_turn() {
  return ledger_.reset_turn();
}

uint64_t CoprocSession::invalidate_generation() {
  return ledger_.invalidate_generation();
}

uint64_t CoprocSession::current_gen() const noexcept {
  return ledger_.current_gen();
}

CosCommitResult CoprocSession::commit_if_gen(uint64_t gen_id,
                                             uint32_t obs_tokens,
                                             uint64_t exec_ms,
                                             uint32_t remaining_ctx_tokens) {
  return ledger_.commit_if_gen(gen_id, obs_tokens, exec_ms, remaining_ctx_tokens);
}

CosExecResult CoprocSession::exec(const CosExecRequest& req, CancelFlag* external_cancel) {
  CosExecResult out;
  out.tag_id = cos_tag_from_name(req.tag.c_str());

  // Frozen v1 ABI tag gate.
  if (out.tag_id == COS_TAG_UNKNOWN) {
    out.gen_id = ledger_.current_gen();
    out.status = COS_STATUS_UNSUPPORTED;
    out.code = COS_CODE_UNKNOWN;
    out.severity = COS_SEVERITY_ERROR;
    CosEnvelopeMeta m;
    m.call_id = 0;
    m.tag = req.tag;
    m.status = out.status;
    m.code = out.code;
    m.severity = out.severity;
    auto env = cos_format_observation_envelope(m, "UNSUPPORTED_TAG", env_opts_);
    out.envelope = std::move(env.text);
    out.obs_tokens = env.est_tokens;
    return out;
  }

  const std::string canonical_q = trim_ascii_copy(req.query);
  if (canonical_q.empty()) {
    out.gen_id = ledger_.current_gen();
    out.status = COS_STATUS_ERR;
    out.code = COS_CODE_INVALID_QUERY;
    out.severity = COS_SEVERITY_ERROR;
    CosEnvelopeMeta m;
    m.call_id = 0;
    m.tag = req.tag;
    m.status = out.status;
    m.code = out.code;
    m.severity = out.severity;
    auto env = cos_format_observation_envelope(m, "EMPTY_QUERY", env_opts_);
    out.envelope = std::move(env.text);
    out.obs_tokens = env.est_tokens;
    return out;
  }

  auto cp = bus_.get(req.tag);
  if (!cp) {
    out.gen_id = ledger_.current_gen();
    out.status = COS_STATUS_UNSUPPORTED;
    out.code = COS_CODE_UNKNOWN;
    out.severity = COS_SEVERITY_ERROR;
    CosEnvelopeMeta m;
    m.call_id = 0;
    m.tag = req.tag;
    m.status = out.status;
    m.code = out.code;
    m.severity = out.severity;
    auto env = cos_format_observation_envelope(m, "TAG_NOT_REGISTERED", env_opts_);
    out.envelope = std::move(env.text);
    out.obs_tokens = env.est_tokens;
    return out;
  }

  // Ledger admission (calls, obs_tokens, exec_ms, reserved_final_ctx, duplicate breaker, gen check).
  const CosAdmitResult admit = ledger_.try_admit(
      req.tag, canonical_q, req.remaining_ctx_tokens, req.expected_gen_id);
  out.call_id = admit.call_id;
  out.gen_id = admit.gen_id;
  if (!admit.admitted) {
    out.status = admit.status;
    out.code = admit.code;
    out.severity = admit.severity;
    CosEnvelopeMeta m;
    m.call_id = out.call_id;
    m.tag = req.tag;
    m.status = out.status;
    m.code = out.code;
    m.severity = out.severity;
    const char* msg = (out.code == COS_CODE_DUPLICATE_CALL)
                          ? "DUPLICATE_CALL: identical query already executed this turn"
                          : (out.code == COS_CODE_STALE_GEN)
                                ? "STALE_GEN: generation superseded"
                                : "BUDGET_EXCEEDED: per-turn resource limit reached";
    auto env = cos_format_observation_envelope(m, msg, env_opts_);
    out.envelope = std::move(env.text);
    out.obs_tokens = env.est_tokens;
    return out;
  }

  // Execute coprocessor.
  CoRequest creq;
  creq.tag = req.tag;
  creq.query = canonical_q;
  creq.tenant = tenant_;
  creq.engine_version = req.tag + "-v1";
  creq.snapshot_gen = req.snapshot_gen;
  creq.deterministic_budget = cp->limits().deterministic_budget;
  creq.skillpacks = mounted_skillpacks_;
  creq.session_id = tenant_ + "#" + std::to_string(session_uid_) + "#" + std::to_string(admit.gen_id);
  creq.inline_files = inline_files_;
  creq.inline_files_truncated = inline_files_truncated_;

  CancelFlag local_cancel{false};
  CancelFlag& cancel = external_cancel ? *external_cancel : local_cancel;

  const auto t0 = Clock::now();
  CoResult cr = cp->execute(creq, cancel);
  const auto elapsed =
      std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
  out.exec_ms = elapsed > 0 ? static_cast<uint64_t>(elapsed) : 0u;

  CosEnvelopeMeta meta;
  meta.call_id = out.call_id;
  meta.tag = req.tag;
  if (cr.has_cos_meta && cr.error == ErrorCode::Ok) {
    meta.status = static_cast<CosStatus>(cr.cos_status);
    meta.code = static_cast<CosCode>(cr.cos_code);
    meta.severity = static_cast<CosSeverity>(cr.cos_severity);
    meta.hits = cr.cos_hits;
    meta.pack = cr.cos_pack;
  } else {
    cos_status_from_error(cr.error, meta.status, meta.code, meta.severity);
    if (cr.has_cos_meta) {
      meta.hits = cr.cos_hits;
      meta.pack = cr.cos_pack;
    }
  }

  // Bound envelope size to remaining turn + context observation headroom.
  CosEnvelopeOptions eff_opts = env_opts_;
  const uint32_t room_toks = ledger_.available_obs_tokens(req.remaining_ctx_tokens);
  if (room_toks > 0 && (eff_opts.max_payload_tokens == 0 || room_toks < eff_opts.max_payload_tokens)) {
    // Leave small overhead (~32 tokens) for XML envelope header/footer.
    eff_opts.max_payload_tokens = room_toks > 32 ? (room_toks - 32) : 1;
  }

  std::string raw_body = (cr.error == ErrorCode::Ok)
                             ? cr.payload
                             : std::string(to_string(cr.error));
  CosFormattedEnvelope env = cos_format_observation_envelope(meta, raw_body, eff_opts);

  // Atomically commit to ledger guarded by monotonic request_gen_id.
  const CosCommitResult commit = ledger_.commit_if_gen(
      out.gen_id, env.est_tokens, out.exec_ms, req.remaining_ctx_tokens);
  if (!commit.committed) {
    out.committed = false;
    out.status = commit.status;
    out.code = commit.code;
    out.severity = commit.severity;
    out.payload.clear();
    CosEnvelopeMeta err_meta;
    err_meta.call_id = out.call_id;
    err_meta.tag = req.tag;
    err_meta.status = commit.status;
    err_meta.code = commit.code;
    err_meta.severity = commit.severity;
    const char* emsg = (commit.code == COS_CODE_STALE_GEN)
                           ? "STALE_GEN: async completion discarded"
                           : "BUDGET_EXCEEDED: observation exceeds remaining turn budget";
    auto err_env = cos_format_observation_envelope(err_meta, emsg, env_opts_);
    out.envelope = std::move(err_env.text);
    out.obs_tokens = err_env.est_tokens;
    return out;
  }

  out.committed = true;
  out.status = env.status;
  out.code = env.code;
  out.severity = env.severity;
  out.hits = meta.hits;
  out.pack = meta.pack;
  out.truncated = env.truncated;
  out.obs_tokens = env.est_tokens;
  out.envelope = std::move(env.text);
  if (cr.error == ErrorCode::Ok) {
    out.payload = std::move(cr.payload);
  }
  return out;
}

} // namespace coproc

// ---------------------------------------------------------------------------
// C ABI CoprocSession bridge
// ---------------------------------------------------------------------------

struct CosSessionHandle {
  std::unique_ptr<coproc::CoprocSession> impl;
};

extern "C" {

CosSessionHandle* cos_session_create(void* bus_opaque,
                                     const char* tenant,
                                     const CosLedgerConfigC* ledger_cfg,
                                     const CosEnvelopeOptionsC* env_opts) {
  if (!bus_opaque) return nullptr;
  auto* bus = static_cast<coproc::CoprocBus*>(bus_opaque);
  auto handle = std::make_unique<CosSessionHandle>();
  handle->impl = coproc::CoprocSession::create_session(
      *bus,
      tenant ? std::string(tenant) : std::string("default"),
      coproc::CosLedgerConfig::from_c(ledger_cfg),
      coproc::CosEnvelopeOptions::from_c(env_opts));
  return handle.release();
}

CosSessionHandle* cos_session_clone(const CosSessionHandle* src) {
  if (!src || !src->impl) return nullptr;
  auto handle = std::make_unique<CosSessionHandle>();
  handle->impl = src->impl->clone_session();
  return handle.release();
}

void cos_session_destroy(CosSessionHandle* session) {
  delete session;
}

uint64_t cos_session_reset_turn(CosSessionHandle* session) {
  if (!session || !session->impl) return 0;
  return session->impl->reset_turn();
}

uint64_t cos_session_current_gen(const CosSessionHandle* session) {
  if (!session || !session->impl) return 0;
  return session->impl->current_gen();
}

CosCode cos_session_commit_if_gen(CosSessionHandle* session,
                                  uint64_t gen_id,
                                  const CosCommitDeltaC* delta,
                                  CosStatus* out_status,
                                  CosSeverity* out_severity) {
  if (!session || !session->impl || !delta) {
    if (out_status) *out_status = COS_STATUS_ERR;
    if (out_severity) *out_severity = COS_SEVERITY_ERROR;
    return COS_CODE_INVALID_QUERY;
  }
  const auto res = session->impl->commit_if_gen(
      gen_id, delta->obs_tokens, delta->exec_ms, delta->remaining_ctx_tokens);
  if (out_status) *out_status = res.status;
  if (out_severity) *out_severity = res.severity;
  return res.code;
}

int cos_session_exec(CosSessionHandle* session,
                     const CosExecRequestC* req,
                     CosExecResponseC* out_resp) {
  if (!session || !session->impl || !req || !out_resp) return -1;
  std::memset(out_resp, 0, sizeof(*out_resp));
  out_resp->struct_size = static_cast<uint32_t>(sizeof(CosExecResponseC));
  out_resp->abi_version = COS_BUS_ABI_VERSION;
  out_resp->hits = -1;

  coproc::CosExecRequest creq;
  if (req->tag) creq.tag = req->tag;
  if (req->query) {
    creq.query.assign(req->query, req->query_len ? req->query_len : std::strlen(req->query));
  }
  creq.remaining_ctx_tokens = req->remaining_ctx_tokens;
  creq.expected_gen_id = req->expected_gen_id;

  const auto r = session->impl->exec(creq);
  out_resp->call_id = r.call_id;
  out_resp->gen_id = r.gen_id;
  out_resp->tag_id = r.tag_id;
  out_resp->status = r.status;
  out_resp->code = r.code;
  out_resp->severity = r.severity;
  out_resp->obs_tokens = r.obs_tokens;
  out_resp->exec_ms = r.exec_ms;
  out_resp->hits = r.hits;
  out_resp->truncated = r.truncated ? 1u : 0u;
  out_resp->committed = r.committed ? 1u : 0u;
  out_resp->envelope = dup_cstr(r.envelope);
  out_resp->envelope_len = out_resp->envelope ? r.envelope.size() : 0u;
  out_resp->payload = dup_cstr(r.payload);
  out_resp->payload_len = out_resp->payload ? r.payload.size() : 0u;
  return (r.status == COS_STATUS_OK || r.status == COS_STATUS_PARTIAL ||
          r.status == COS_STATUS_EMPTY) ? 0 : -1;
}

void cos_session_stats(const CosSessionHandle* session, CosLedgerStatsC* out_stats) {
  if (!out_stats) return;
  if (!session || !session->impl) {
    std::memset(out_stats, 0, sizeof(*out_stats));
    return;
  }
  *out_stats = session->impl->stats();
}

void cos_exec_response_free(CosExecResponseC* resp) {
  if (!resp) return;
  std::free(resp->envelope);
  std::free(resp->payload);
  resp->envelope = nullptr;
  resp->envelope_len = 0;
  resp->payload = nullptr;
  resp->payload_len = 0;
}

} // extern "C"
