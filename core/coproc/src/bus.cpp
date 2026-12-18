// coproc_proto — CoprocBus implementation.
// SPDX-License-Identifier: Apache-2.0
#include <coproc/bus.hpp>

#include <algorithm>
#include <cctype>

namespace coproc {
namespace {

size_t remaining(size_t cap, size_t used) {
  return used >= cap ? 0 : cap - used;
}

} // namespace

CoprocBus::CoprocBus(SchedulerConfig cfg) : cfg_(cfg) {
  if (cfg_.max_outstanding_per_stream != 1) {
    // Hard invariant: exactly one outstanding call per stream.
    cfg_.max_outstanding_per_stream = 1;
  }
  if (cfg_.max_streams == 0) cfg_.max_streams = 1;
  if (cfg_.max_recent_queries_per_tag == 0) cfg_.max_recent_queries_per_tag = 1;
  cfg_.allow_nested_triggers = false;
}

CoprocBus::~CoprocBus() {
  // Stop async executor fallback before any bus members are destroyed.
  if (lifetime_) {
    std::lock_guard<std::mutex> lk(lifetime_->mu);
    lifetime_->alive = false;
  }
}

bool CoprocBus::register_coprocessor(std::shared_ptr<ICoprocessor> cp) {
  if (!cp) return false;
  const std::string name = cp->tag();
  if (!is_valid_tag_name(name)) return false;
  std::lock_guard<std::mutex> lk(mu_);
  if (cops_.count(name)) return false;
  cops_.emplace(name, std::move(cp));
  return true;
}

bool CoprocBus::set_tag_policy(const std::string& tag, TagPolicy policy) {
  if (!is_valid_tag_name(tag)) return false;
  std::lock_guard<std::mutex> lk(mu_);
  policies_[tag] = policy;
  return true;
}

std::optional<TagPolicy> CoprocBus::tag_policy(const std::string& tag) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = policies_.find(tag);
  if (it == policies_.end()) return std::nullopt;
  return it->second; // immutable value; never a pointer into the locked map
}

void CoprocBus::set_checkpoint_hooks(ICheckpointHooks* hooks) {
  std::lock_guard<std::mutex> lk(hooks_mu_);
  hooks_ = hooks;
}

void CoprocBus::notify_call_start(const CallInfo& info) {
  std::lock_guard<std::mutex> lk(hooks_mu_);
  if (hooks_) hooks_->on_call_start(info);
}

void CoprocBus::fire_rollback(const CallInfo& info, const CallOutcome& outcome) {
  std::lock_guard<std::mutex> lk(hooks_mu_);
  if (hooks_) hooks_->on_trigger_rollback_and_inject(info, outcome);
}

void CoprocBus::notify_call_abort(const std::string& stream_id,
                                  const std::string& tag) {
  std::lock_guard<std::mutex> lk(hooks_mu_);
  if (hooks_) hooks_->on_call_abort(stream_id, tag);
}

void CoprocBus::fire_emit_rollback(const std::string& stream_id,
                                   const std::string& handle,
                                   const std::string& payload) {
  std::lock_guard<std::mutex> lk(hooks_mu_);
  if (hooks_) hooks_->on_emit_rollback_and_inject(stream_id, handle, payload);
}

void CoprocBus::touch_stream_locked(
    std::unordered_map<std::string, StreamState>::iterator it) {
  stream_lru_.erase(it->second.lru_it);
  stream_lru_.push_front(it->first);
  it->second.lru_it = stream_lru_.begin();
}

bool CoprocBus::evict_idle_stream_locked() {
  for (auto it = stream_lru_.rbegin(); it != stream_lru_.rend(); ++it) {
    auto sit = streams_.find(*it);
    if (sit == streams_.end()) continue;
    if (sit->second.outstanding) continue;
    stream_lru_.erase(sit->second.lru_it);
    streams_.erase(sit);
    return true;
  }
  return false;
}

CoprocBus::StreamState* CoprocBus::ensure_stream_locked(
    const std::string& stream_id) {
  auto it = streams_.find(stream_id);
  if (it != streams_.end()) {
    touch_stream_locked(it);
    return &it->second;
  }
  while (streams_.size() >= cfg_.max_streams) {
    if (!evict_idle_stream_locked()) return nullptr;
  }
  auto [inserted, ok] = streams_.emplace(stream_id, StreamState{});
  (void)ok;
  stream_lru_.push_front(stream_id);
  inserted->second.lru_it = stream_lru_.begin();
  return &inserted->second;
}

bool CoprocBus::begin_turn(const std::string& stream_id,
                           const std::string& tenant) {
  std::lock_guard<std::mutex> lk(mu_);
  StreamState* s = ensure_stream_locked(stream_id);
  if (!s) return false;
  if (!s->tenant.empty() && s->tenant != tenant) {
    return false; // bound stream requires exact tenant match (no empty wildcard)
  }
  if (s->outstanding) return false;
  if (s->tenant.empty() && !tenant.empty()) s->tenant = tenant;
  s->calls = 0;
  s->injected_bytes = 0;
  s->tags.clear();
  return true;
}

bool CoprocBus::close_stream(const std::string& stream_id,
                             const std::string& tenant) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = streams_.find(stream_id);
  if (it == streams_.end()) return false;
  if (!it->second.tenant.empty() && it->second.tenant != tenant) {
    return false; // bound stream requires exact tenant match (no empty wildcard)
  }
  if (it->second.outstanding) return false;
  stream_lru_.erase(it->second.lru_it);
  streams_.erase(it);
  return true;
}

size_t CoprocBus::stream_count() const {
  std::lock_guard<std::mutex> lk(mu_);
  return streams_.size();
}

uint64_t CoprocBus::allocate_call_id() {
  std::lock_guard<std::mutex> lk(mu_);
  uint64_t id = next_call_id_++;
  if (id == 0) id = next_call_id_++;
  return id;
}

const TagPolicy& CoprocBus::policy_for_locked(const std::string& tag) const {
  static const TagPolicy kDefault{};
  auto it = policies_.find(tag);
  return it == policies_.end() ? kDefault : it->second;
}

bool CoprocBus::try_begin_call(const std::string& stream_id, const CallInfo& info,
                               ErrorCode& why) {
  std::lock_guard<std::mutex> lk(mu_);
  StreamState* sp = ensure_stream_locked(stream_id);
  if (!sp) {
    why = ErrorCode::BudgetExhausted;
    return false;
  }
  StreamState& s = *sp;
  if (!s.tenant.empty() && s.tenant != info.tenant) {
    why = ErrorCode::Denied;
    return false;
  }
  if (s.tenant.empty() && !info.tenant.empty()) {
    s.tenant = info.tenant;
  }
  if (s.outstanding) {
    why = ErrorCode::Denied;
    return false;
  }
  if (!is_valid_tag_name(info.tag)) {
    why = ErrorCode::Denied;
    return false;
  }
  const TagPolicy& pol = policy_for_locked(info.tag);
  if (!pol.enabled) {
    why = ErrorCode::Denied;
    return false;
  }
  // Per-stream aggregate call/byte budget.
  if (s.calls >= cfg_.max_calls_per_turn ||
      s.injected_bytes >= cfg_.max_injected_bytes_per_turn) {
    why = ErrorCode::BudgetExhausted;
    return false;
  }
  // Independent per-tag budget within the same stream. Only materialize the
  // tag entry after all admission checks pass, so denied random tags cannot
  // grow the stream's map.
  auto existing = s.tags.find(info.tag);
  static const TagBudget kEmptyTagBudget{};
  const TagBudget& current = existing == s.tags.end() ? kEmptyTagBudget
                                                      : existing->second;
  if (current.calls >= pol.max_calls_per_turn ||
      current.injected_bytes >= pol.max_injected_bytes_per_turn) {
    why = ErrorCode::BudgetExhausted;
    return false;
  }
  if (pol.duplicate_cooldown_calls > 0 && !current.recent_queries.empty()) {
    const size_t window = std::min(pol.duplicate_cooldown_calls,
                                   current.recent_queries.size());
    for (size_t i = current.recent_queries.size() - window;
         i < current.recent_queries.size(); ++i) {
      if (current.recent_queries[i] == info.canonical_query) {
        why = ErrorCode::BudgetExhausted;
        return false;
      }
    }
  }
  TagBudget& tb = s.tags[info.tag];
  s.outstanding = true;
  s.outstanding_id = info.call_id;
  s.outstanding_tag = info.tag;
  ++s.calls; // admission charges the aggregate call budget
  ++tb.calls; // ...and the tag-local call budget
  tb.recent_queries.push_back(info.canonical_query);
  if (tb.recent_queries.size() > cfg_.max_recent_queries_per_tag) {
    tb.recent_queries.erase(tb.recent_queries.begin());
  }
  why = ErrorCode::Ok;
  return true;
}

CallOutcome CoprocBus::complete_call(const std::string& stream_id,
                                     const CallInfo& info, CoResult result,
                                     size_t injected_bytes, bool fire_hook) {
  CallOutcome out;
  out.call_id = info.call_id;
  out.error = result.error;
  out.has_cos_meta = result.has_cos_meta;
  out.cos_status = result.cos_status;
  out.cos_code = result.cos_code;
  out.cos_severity = result.cos_severity;
  out.cos_hits = result.cos_hits;
  out.cos_pack = std::move(result.cos_pack);
  if (result.error == ErrorCode::Ok) {
    out.payload = std::move(result.payload);
  }
  const size_t charge = (injected_bytes == static_cast<size_t>(-1))
                            ? out.payload.size()
                            : injected_bytes;
  bool matched = false;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) {
      out.error = ErrorCode::Denied;
      out.payload.clear();
    } else {
      StreamState& s = it->second;
      if ((!s.tenant.empty() && s.tenant != info.tenant) ||
          !s.outstanding || s.outstanding_id != info.call_id ||
          s.outstanding_tag != info.tag) {
        // Unmatched or cross-tenant completion: fail closed without disturbing live call.
        out.error = ErrorCode::Denied;
        out.payload.clear();
      } else {
        matched = true;
        s.outstanding = false;
        s.outstanding_id = 0;
        s.outstanding_tag.clear();
        if (out.error == ErrorCode::Ok) {
          const TagPolicy& pol = policy_for_locked(info.tag);
          auto tag_it = s.tags.find(info.tag);
          if (tag_it == s.tags.end()) {
            out.error = ErrorCode::Denied;
            out.payload.clear();
          } else {
            const size_t tag_used = tag_it->second.injected_bytes;
            if (charge > remaining(cfg_.max_injected_bytes_per_turn,
                                   s.injected_bytes) ||
                charge > remaining(pol.max_injected_bytes_per_turn, tag_used)) {
              out.error = ErrorCode::BudgetExhausted;
              out.payload.clear();
            } else {
              s.injected_bytes += charge;
              tag_it->second.injected_bytes += charge;
            }
          }
        }
      }
    }
  }
  if (out.error != ErrorCode::Ok) out.payload.clear(); // never partial output
  if (fire_hook && matched) fire_rollback(info, out);
  return out;
}

void CoprocBus::abort_call(const std::string& stream_id, uint64_t call_id,
                           const std::string& tenant) {
  std::string tag;
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = streams_.find(stream_id);
    if (it == streams_.end()) return;
    if (!it->second.tenant.empty() && it->second.tenant != tenant) return;
    if (it->second.outstanding && it->second.outstanding_id == call_id) {
      tag = it->second.outstanding_tag;
      it->second.outstanding = false;
      it->second.outstanding_id = 0;
      it->second.outstanding_tag.clear();
    } else {
      return;
    }
  }
  notify_call_abort(stream_id, tag);
}

bool CoprocBus::has_outstanding(const std::string& stream_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = streams_.find(stream_id);
  return it != streams_.end() && it->second.outstanding;
}

size_t CoprocBus::calls_this_turn(const std::string& stream_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = streams_.find(stream_id);
  return it == streams_.end() ? 0 : it->second.calls;
}

size_t CoprocBus::injected_bytes_this_turn(const std::string& stream_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = streams_.find(stream_id);
  return it == streams_.end() ? 0 : it->second.injected_bytes;
}

size_t CoprocBus::tag_calls_this_turn(const std::string& stream_id,
                                      const std::string& tag) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = streams_.find(stream_id);
  if (it == streams_.end()) return 0;
  auto tag_it = it->second.tags.find(tag);
  return tag_it == it->second.tags.end() ? 0 : tag_it->second.calls;
}

size_t CoprocBus::tag_injected_bytes_this_turn(
    const std::string& stream_id, const std::string& tag) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = streams_.find(stream_id);
  if (it == streams_.end()) return 0;
  auto tag_it = it->second.tags.find(tag);
  return tag_it == it->second.tags.end() ? 0 : tag_it->second.injected_bytes;
}

std::shared_ptr<ICoprocessor> CoprocBus::get(const std::string& tag) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = cops_.find(tag);
  return it == cops_.end() ? nullptr : it->second;
}

bool is_valid_tag_name(std::string_view name) {
  if (name.empty() || name.size() > 32) return false;
  for (char c : name) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    if (!ok) return false;
  }
  return true;
}

bool is_valid_query_body(std::string_view body, size_t max_bytes) {
  if (body.empty() || body.size() > max_bytes) return false;
  for (unsigned char c : body) {
    if (c == '<' || c == '>') return false;
    if (c < 0x20 && c != '\t' && c != '\n' && c != '\r') return false;
    if (c == 0x7f) return false;
  }
  return true;
}

bool is_valid_query_body_raw(std::string_view body, size_t max_bytes) {
  if (body.empty() || body.size() > max_bytes) return false;
  for (unsigned char c : body) {
    if (c < 0x20 && c != '\t' && c != '\n' && c != '\r') return false;
    if (c == 0x7f) return false;
  }
  return true;
}

std::string canonical_result_record(const CallInfo& info, const CallOutcome& out) {
  std::string rec = "<coproc-result tag=\"" + info.tag + "\" call=\"" +
                    std::to_string(info.call_id) + "\" error=\"" +
                    std::string(to_string(out.error)) + "\"";
  if (out.error == ErrorCode::Ok) {
    rec += " handle=\"" + out.handle + "\"";
  }
  rec += ">";
  if (out.error == ErrorCode::Ok) rec += out.payload;
  rec += "</coproc-result>";
  return rec;
}

} // namespace coproc