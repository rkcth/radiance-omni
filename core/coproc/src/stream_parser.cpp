// coproc_proto — origin-tagged streaming parser implementation.
// SPDX-License-Identifier: Apache-2.0
#include <coproc/stream_parser.hpp>

#include <coproc/worker_pool.hpp>

#include <algorithm>

namespace coproc {
namespace {

constexpr std::string_view kThinkOpen = "<think>";
constexpr std::string_view kThinkClose = "</think>";
constexpr std::string_view kEmitOpen = "<emit ";
constexpr std::string_view kEmitClose = "/>";
constexpr size_t kMaxConstructNameBytes = 64;
constexpr size_t kMaxEmitBodyBytes = 64;

bool starts_with(std::string_view s, std::string_view p) {
  return s.size() >= p.size() && s.substr(0, p.size()) == p;
}

bool is_name_char(char c) {
  return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
}

bool tag_enabled(const ParserConfig& cfg, std::string_view tag) {
  return std::find(cfg.enabled_tags.begin(), cfg.enabled_tags.end(), tag) !=
         cfg.enabled_tags.end();
}

std::string trim_ascii(std::string_view s) {
  size_t b = 0, e = s.size();
  while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' ||
                   s[e - 1] == '\n'))
    --e;
  return std::string(s.substr(b, e - b));
}

// Returns true if `tail` is a strict prefix of `marker`.
bool is_partial_marker(std::string_view tail, std::string_view marker) {
  return tail.size() < marker.size() && marker.substr(0, tail.size()) == tail;
}

CoResult enforce_output_cap(CoResult r, size_t cap) {
  if (r.error == ErrorCode::Ok && r.payload.size() > cap) {
    return CoResult::fail(ErrorCode::LimitExceeded);
  }
  return r;
}

} // namespace

StreamParser::StreamParser(CoprocBus& bus, RegisterStore& regs,
                           std::shared_ptr<WorkerPool> workers, ParserConfig cfg)
    : bus_(bus), regs_(regs), workers_(std::move(workers)), cfg_(std::move(cfg)) {
  async_state_ = make_async_state({});
}

StreamParser::~StreamParser() {
  cancel_pending();
  std::lock_guard<std::mutex> lk(executor_mu_);
  if (async_state_) {
    async_state_->cancel->store(true, std::memory_order_release);
  }
  async_state_.reset();
}

std::shared_ptr<StreamParser::AsyncExecState> StreamParser::make_async_state(
    Executor exec) {
  auto state = std::make_shared<AsyncExecState>();
  state->executor = std::move(exec);
  state->bus = &bus_;
  state->bus_lifetime = bus_.lifetime_guard();
  return state;
}

void StreamParser::set_executor(Executor exec) {
  std::lock_guard<std::mutex> lk(executor_mu_);
  executor_ = std::move(exec);
  async_state_ = make_async_state(executor_);
}

void StreamParser::clear_executor() {
  std::lock_guard<std::mutex> lk(executor_mu_);
  executor_ = nullptr;
  async_state_ = make_async_state({});
}

void StreamParser::cancel_pending() {
  if (!pending_) return;
  if (workers_ && pending_->task_id != 0) {
    workers_->cancel(pending_->task_id);
    workers_->release(pending_->task_id);
  }
  if (pending_->info.call_id != 0) {
    bus_.abort_call(stream_id_, pending_->info.call_id, tenant_);
  }
  pending_.reset();
}

void StreamParser::reset_fsm_state() {
  think_depth_ = 0;
  mode_ = Mode::Text;
  buf_.clear();
  tag_name_.clear();
  tag_body_.clear();
  emit_body_.clear();
  close_name_.clear();
}

void StreamParser::set_stream(std::string stream_id, std::string tenant) {
  cancel_pending();
  if (!stream_id_.empty()) bus_.close_stream(stream_id_, tenant_);
  {
    std::lock_guard<std::mutex> lk(executor_mu_);
    if (async_state_) {
      async_state_->cancel->store(true, std::memory_order_release);
    }
    async_state_ = make_async_state(executor_);
  }
  stream_id_ = std::move(stream_id);
  tenant_ = std::move(tenant);
  reset_fsm_state();
  bus_.begin_turn(stream_id_, tenant_);
}

void StreamParser::reset_turn() {
  cancel_pending();
  reset_fsm_state();
  bus_.begin_turn(stream_id_, tenant_);
}

void StreamParser::reset_tag() {
  mode_ = think_depth_ > 0 ? Mode::Think : Mode::Text;
  buf_.clear();
  tag_name_.clear();
  tag_body_.clear();
  emit_body_.clear();
  close_name_.clear();
}

void StreamParser::emit_text(std::string_view s, std::vector<ParserEvent>& ev) {
  if (s.empty()) return;
  if (!ev.empty() && ev.back().kind == ParserEvent::Kind::Text) {
    ev.back().text.append(s);
  } else {
    ParserEvent e;
    e.kind = ParserEvent::Kind::Text;
    e.text.assign(s);
    ev.push_back(std::move(e));
  }
}

// Flushes a partially parsed control construct in exact source order.
void StreamParser::append_literal_construct(std::vector<ParserEvent>& ev) {
  if (mode_ == Mode::OpenName) {
    emit_text("<" + tag_name_, ev);
    emit_text(buf_, ev);
  } else if (mode_ == Mode::Body) {
    // buf_ is the trailing '<' (or close-marker prefix) that arrived after
    // tag_body_; preserve it after the body, never before it.
    emit_text("<" + tag_name_ + ">" + tag_body_, ev);
    emit_text(buf_, ev);
  } else if (mode_ == Mode::CloseName) {
    emit_text("<" + tag_name_ + ">" + tag_body_ + "</" + close_name_, ev);
    emit_text(buf_, ev);
  } else if (mode_ == Mode::Emit) {
    emit_text("<emit " + emit_body_, ev);
    emit_text(buf_, ev);
  } else {
    // Text/Think may hold a partial marker such as "<th".
    emit_text(buf_, ev);
  }
}

void StreamParser::abort_open_tag(std::string_view literal,
                                  std::vector<ParserEvent>& ev) {
  const std::string tag = tag_name_;
  append_literal_construct(ev);
  emit_text(literal, ev);
  reset_tag();
  if (!tag.empty()) {
    // The malformed open tag never reached dispatch, but its speculative
    // checkpoint/draft state still must be abandoned.
    bus_.notify_call_abort(stream_id_, tag);
  }
}

std::vector<ParserEvent> StreamParser::push(const Token& tok) {
  std::vector<ParserEvent> ev;

  // TRUST BOUNDARY: only ModelSampled bytes may form a trigger construct.
  // Any partial model-only construct is flushed as inert text when another
  // origin arrives, so a tool/user/engine token can never complete it.
  if (tok.origin != TokenOrigin::ModelSampled) {
    append_literal_construct(ev);
    buf_.clear();
    if (mode_ != Mode::Text && mode_ != Mode::Think) reset_tag();
    emit_text(tok.text, ev);
    return ev;
  }
  if (tok.text.empty()) return ev;

  std::string work;
  if (!buf_.empty()) {
    work = std::move(buf_);
    buf_.clear();
  }
  work.append(tok.text);

  size_t i = 0;
  while (i < work.size()) {
    const std::string_view rest(work.data() + i, work.size() - i);

    if (mode_ == Mode::Text) {
      const size_t lt = rest.find('<');
      if (lt == std::string_view::npos) {
        emit_text(rest, ev);
        i = work.size();
        continue;
      }
      emit_text(rest.substr(0, lt), ev);
      i += lt;
      const std::string_view tail(work.data() + i, work.size() - i);
      if (is_partial_marker(tail, kThinkOpen) || is_partial_marker(tail, kEmitOpen)) {
        buf_.assign(tail);
        i = work.size();
        continue;
      }
      if (starts_with(tail, kThinkOpen)) {
        think_depth_ = 1;
        mode_ = Mode::Think;
        i += kThinkOpen.size();
        continue;
      }
      if (starts_with(tail, kEmitOpen)) {
        mode_ = Mode::Emit;
        emit_body_.clear();
        i += kEmitOpen.size();
        continue;
      }
      emit_text("<", ev);
      i += 1;
      continue;
    }

    if (mode_ == Mode::Think) {
      const size_t lt = rest.find('<');
      if (lt == std::string_view::npos) {
        emit_text(rest, ev);
        i = work.size();
        continue;
      }
      emit_text(rest.substr(0, lt), ev);
      i += lt;
      const std::string_view tail(work.data() + i, work.size() - i);

      if (is_partial_marker(tail, kThinkClose)) {
        buf_.assign(tail);
        i = work.size();
        continue;
      }
      if (starts_with(tail, kThinkClose)) {
        think_depth_ = 0;
        mode_ = Mode::Text;
        i += kThinkClose.size();
        continue;
      }
      if (starts_with(tail, kThinkOpen)) {
        // Nested think markers are visible text; they must not change the
        // single valid think scope (prevents premature scope exit).
        emit_text(kThinkOpen, ev);
        i += kThinkOpen.size();
        continue;
      }
      if (is_partial_marker(tail, kEmitOpen)) {
        buf_.assign(tail);
        i = work.size();
        continue;
      }
      if (starts_with(tail, kEmitOpen)) {
        mode_ = Mode::Emit;
        emit_body_.clear();
        i += kEmitOpen.size();
        continue;
      }
      if (tail.size() == 1) { // lone '<'; may continue next token
        buf_.assign(tail);
        i = work.size();
        continue;
      }
      if (tail.size() >= 2 && tail[0] == '<' && is_name_char(tail[1])) {
        tag_name_.clear();
        close_name_.clear();
        mode_ = Mode::OpenName;
        i += 1;
        continue;
      }
      emit_text("<", ev);
      i += 1;
      continue;
    }

    if (mode_ == Mode::OpenName) {
      size_t j = i;
      while (j < work.size() && is_name_char(work[j])) {
        tag_name_.push_back(work[j]);
        ++j;
        if (tag_name_.size() > kMaxConstructNameBytes) break;
      }
      if (j == work.size() && tag_name_.size() <= kMaxConstructNameBytes) {
        i = work.size();
        continue;
      }
      if (tag_name_.size() > 32) {
        // Overlong tag: preserve only the invalid prefix as inert text and
        // resume parsing from j so following tags in the same token still parse.
        emit_text("<" + tag_name_, ev);
        i = j;
        reset_tag();
        continue;
      }
      if (work[j] == '>' && is_valid_tag_name(tag_name_) &&
          tag_enabled(cfg_, tag_name_)) {
        i = j + 1;
        tag_body_.clear();
        mode_ = Mode::Body;
        continue;
      }
      if (work[j] == '>') {
        i = j + 1;
        emit_text("<" + tag_name_ + ">", ev);
        reset_tag();
        continue;
      }
      if (work[j] == '<') {
        emit_text("<" + tag_name_, ev);
        i = j;
        reset_tag();
        continue;
      }
      emit_text("<" + tag_name_ + work[j], ev);
      i = j + 1;
      reset_tag();
      continue;
    }

    if (mode_ == Mode::Body) {
      const size_t lt = rest.find('<');
      const std::string_view body_chunk =
          (lt == std::string_view::npos) ? rest : rest.substr(0, lt);
      if (body_chunk.size() > cfg_.max_tag_body_bytes ||
          tag_body_.size() > cfg_.max_tag_body_bytes - body_chunk.size()) {
        ParserEvent e;
        e.kind = ParserEvent::Kind::CallDone;
        e.tag = tag_name_;
        e.error = ErrorCode::LimitExceeded;
        e.outcome.error = ErrorCode::LimitExceeded;
        ev.push_back(std::move(e));
        reset_tag();
        i = (lt == std::string_view::npos) ? work.size() : i + lt;
        continue;
      }
      if (lt == std::string_view::npos) {
        tag_body_.append(body_chunk);
        i = work.size();
      } else {
        tag_body_.append(body_chunk);
        i += lt;
        const std::string_view tail(work.data() + i, work.size() - i);
        if (tail.size() == 1) {
          buf_.assign(tail);
          i = work.size();
          continue;
        }
        if (is_partial_marker(tail, kThinkClose)) {
          // The enclosing think may close in a later token. Buffer the marker
          // prefix now so it cannot be mistaken for </sym> on arrival.
          buf_.assign(tail);
          i = work.size();
          continue;
        }
        if (starts_with(tail, kThinkClose)) {
          // The open call tag was never closed. Abort it, expose its literal
          // bytes, and leave think scope with the close marker.
          abort_open_tag("", ev);
          think_depth_ = 0;
          mode_ = Mode::Text;
          i += kThinkClose.size();
          continue;
        }
        auto cp_cur = bus_.get(tag_name_);
        if (cp_cur && cp_cur->allows_raw_body()) {
          const std::string close_marker = "</" + tag_name_ + ">";
          if (starts_with(tail, close_marker)) {
            i += close_marker.size();
            dispatch_call(ev);
            reset_tag();
            continue;
          }
          if (is_partial_marker(tail, close_marker)) {
            buf_.assign(tail);
            i = work.size();
            continue;
          }
          if (tag_body_.size() >= cfg_.max_tag_body_bytes) {
            ParserEvent e;
            e.kind = ParserEvent::Kind::CallDone;
            e.tag = tag_name_;
            e.error = ErrorCode::LimitExceeded;
            e.outcome.error = ErrorCode::LimitExceeded;
            ev.push_back(std::move(e));
            reset_tag();
            continue;
          }
          tag_body_.push_back('<');
          i += 1;
          continue;
        }
        if (tail[1] != '/') {
          ParserEvent e;
          e.kind = ParserEvent::Kind::CallDone;
          e.tag = tag_name_;
          e.query = tag_body_;
          e.error = ErrorCode::InvalidQuery;
          e.outcome.error = ErrorCode::InvalidQuery;
          ev.push_back(std::move(e));
          reset_tag();
          i += 1;
          continue;
        }
        close_name_.clear();
        mode_ = Mode::CloseName;
        i += 2;
        continue;
      }
      continue;
    }

    if (mode_ == Mode::CloseName) {
      size_t j = i;
      while (j < work.size() && is_name_char(work[j])) {
        // Keep consuming input but never grow close_name_ past the hard cap.
        if (close_name_.size() < kMaxConstructNameBytes) {
          close_name_.push_back(work[j]);
        }
        ++j;
      }
      if (j == work.size()) {
        i = work.size();
        continue;
      }
      i = j;
      if (work[j] != '>' || close_name_ != tag_name_) {
        ParserEvent e;
        e.kind = ParserEvent::Kind::CallDone;
        e.tag = tag_name_;
        e.query = tag_body_;
        e.error = ErrorCode::InvalidQuery;
        e.outcome.error = ErrorCode::InvalidQuery;
        ev.push_back(std::move(e));
        reset_tag();
        if (work[j] != '<') i += 1;
        continue;
      }
      i += 1;
      dispatch_call(ev);
      reset_tag();
      continue;
    }

    if (mode_ == Mode::Emit) {
      // Search the concatenation of previously buffered body plus this token's
      // remainder so a split `/>` is always recognized.
      const std::string combined = emit_body_ + std::string(rest);
      const size_t close = combined.find(kEmitClose);
      const size_t lt = combined.find('<');
      if (lt != std::string::npos && (close == std::string::npos || lt < close)) {
        // Another tag/marker (e.g. `</think>`) began before `/>`: abort emit
        // as literal text and re-parse from `<`.
        const size_t old_body_size = emit_body_.size();
        emit_text("<emit " + combined.substr(0, lt), ev);
        i += lt > old_body_size ? lt - old_body_size : 0;
        reset_tag();
        continue;
      }
      if (close == std::string::npos) {
        emit_body_.append(rest);
        i = work.size();
        if (emit_body_.size() > kMaxEmitBodyBytes) {
          emit_text("<emit " + emit_body_, ev);
          reset_tag();
        }
        continue;
      }
      const size_t old_body_size = emit_body_.size();
      emit_body_.assign(combined.substr(0, close));
      const size_t marker_end = close + kEmitClose.size();
      // The marker may straddle the old/new boundary; consume only bytes from
      // this token's remainder and never underflow close - old_body_size.
      i += marker_end > old_body_size ? marker_end - old_body_size : 0;
      finish_emit(emit_body_, ev);
      continue;
    }

    // Unreachable, but never drop bytes.
    emit_text(rest.substr(0, 1), ev);
    i += 1;
  }
  return ev;
}

void StreamParser::finish_emit(const std::string& body,
                               std::vector<ParserEvent>& ev) {
  ParserEvent e;
  e.tag = "emit";
  const std::string handle = trim_ascii(body);
  if (!RegisterStore::is_valid_handle(handle)) {
    e.kind = ParserEvent::Kind::EmitDenied;
    e.error = ErrorCode::InvalidQuery;
    ev.push_back(std::move(e));
    reset_tag();
    return;
  }
  auto payload = regs_.resolve_emit(tenant_, handle);
  if (!payload) {
    e.kind = ParserEvent::Kind::EmitDenied;
    e.error = ErrorCode::Denied;
  } else {
    e.kind = ParserEvent::Kind::EmitResolved;
    e.text = *payload;
    // Terminal-only enforcement: emit is valid in the final answer text, and
    // the caller must roll back the control span and inject the exact bytes.
    bus_.fire_emit_rollback(stream_id_, handle, *payload);
  }
  ev.push_back(std::move(e));
  reset_tag();
}

CoResult StreamParser::run_request(const AsyncExecState& state,
                                   const CoRequest& req, CancelFlag& cancel) {
  if (state.cancel->load(std::memory_order_acquire) ||
      cancel.load(std::memory_order_acquire)) {
    return CoResult::fail(ErrorCode::Cancelled);
  }
  if (state.executor) return state.executor(req, cancel);
  std::shared_ptr<ICoprocessor> cp;
  {
    auto lifetime = state.bus_lifetime.lock();
    if (!lifetime) return CoResult::fail(ErrorCode::Cancelled);
    std::lock_guard<std::mutex> lk(lifetime->mu);
    if (!lifetime->alive || !state.bus) return CoResult::fail(ErrorCode::Cancelled);
    cp = state.bus->get(req.tag);
  }
  if (!cp) return CoResult::fail(ErrorCode::Denied);
  return cp->execute(req, cancel);
}

void StreamParser::dispatch_call(std::vector<ParserEvent>& ev) {
  const std::string name = tag_name_;
  const std::string body = tag_body_;

  auto cp = bus_.get(name);
  if (!cp) {
    ParserEvent done;
    done.kind = ParserEvent::Kind::CallDone;
    done.tag = name;
    done.query = body;
    done.error = ErrorCode::Denied;
    done.outcome.error = ErrorCode::Denied;
    ev.push_back(std::move(done));
    return;
  }
  const CoProcessorLimits lim = cp->limits();
  const size_t in_cap = std::min(cfg_.max_tag_body_bytes, lim.max_input_bytes);
  if (body.size() > in_cap) {
    ParserEvent done;
    done.kind = ParserEvent::Kind::CallDone;
    done.tag = name;
    done.query = body;
    done.error = ErrorCode::LimitExceeded;
    done.outcome.error = ErrorCode::LimitExceeded;
    ev.push_back(std::move(done));
    return;
  }
  const bool body_ok = cp->allows_raw_body()
                           ? is_valid_query_body_raw(body, in_cap)
                           : is_valid_query_body(body, in_cap);
  if (!body_ok) {
    ParserEvent done;
    done.kind = ParserEvent::Kind::CallDone;
    done.tag = name;
    done.query = body;
    done.error = ErrorCode::InvalidQuery;
    done.outcome.error = ErrorCode::InvalidQuery;
    ev.push_back(std::move(done));
    return;
  }

  CallInfo info;
  info.stream_id = stream_id_;
  info.tag = name;
  info.canonical_query = body;
  info.tenant = tenant_;
  info.snapshot_gen = snapshot_gen_;
  info.call_id = bus_.allocate_call_id();

  ErrorCode why = ErrorCode::Ok;
  if (!bus_.try_begin_call(stream_id_, info, why)) {
    ParserEvent done;
    done.kind = ParserEvent::Kind::CallDone;
    done.tag = name;
    done.query = body;
    done.error = why;
    done.outcome.error = why;
    ev.push_back(std::move(done));
    return;
  }

  bus_.notify_call_start(info);

  ParserEvent started;
  started.kind = ParserEvent::Kind::CallStarted;
  started.tag = name;
  started.query = body;
  started.outcome.call_id = info.call_id;
  ev.push_back(std::move(started));

  CoRequest req;
  req.tag = name;
  req.query = body;
  req.tenant = tenant_;
  req.engine_version = name + "-1";
  req.snapshot_gen = snapshot_gen_;
  req.deterministic_budget = lim.deterministic_budget;
  req.skillpacks = skillpacks_;
  req.session_id = stream_id_;
  req.inline_files = inline_files_;
  req.inline_files_truncated = inline_files_truncated_;

  if (workers_) {
    std::shared_ptr<AsyncExecState> state;
    {
      std::lock_guard<std::mutex> lk(executor_mu_);
      if (!async_state_) async_state_ = make_async_state(executor_);
      state = async_state_;
    }
    Pending p;
    p.info = info;
    p.req = req;
    p.task_id = workers_->submit(
        [state, req](CancelFlag& cancel) {
          return run_request(*state, req, cancel);
        },
        lim.timeout);
    if (p.task_id == 0) {
      bus_.abort_call(stream_id_, info.call_id, tenant_);
      ParserEvent done;
      done.kind = ParserEvent::Kind::CallDone;
      done.tag = name;
      done.query = body;
      done.error = ErrorCode::LimitExceeded;
      done.outcome.error = ErrorCode::LimitExceeded;
      ev.push_back(std::move(done));
      return;
    }
    pending_ = std::move(p);
    return;
  }

  std::shared_ptr<AsyncExecState> state;
  {
    std::lock_guard<std::mutex> lk(executor_mu_);
    if (!async_state_) async_state_ = make_async_state(executor_);
    state = async_state_;
  }
  CancelFlag cancel{false};
  CoResult result = enforce_output_cap(
      run_request(*state, req, cancel),
      std::min(cfg_.max_output_bytes, lim.max_output_bytes));
  // Charge bus budgets atomically BEFORE registering the payload, so a
  // BudgetExhausted outcome never writes into RegisterStore (zero TOCTOU).
  CallOutcome out = bus_.complete_call(stream_id_, info, std::move(result),
                                       static_cast<size_t>(-1), false);
  if (out.error == ErrorCode::Ok) {
    std::string handle = regs_.put(RegisterKey{tenant_, req.engine_version, name,
                                               req.query, req.snapshot_gen},
                                   out.payload);
    if (handle.empty()) {
      out.error = ErrorCode::LimitExceeded;
      out.payload.clear();
    } else {
      out.handle = std::move(handle);
    }
  }
  bus_.fire_rollback(info, out);
  ParserEvent done;
  done.kind = ParserEvent::Kind::CallDone;
  done.tag = name;
  done.query = body;
  done.outcome = out;
  done.error = out.error;
  ev.push_back(std::move(done));
}

std::optional<ParserEvent> StreamParser::poll() {
  if (!pending_ || !workers_) return std::nullopt;
  auto view = workers_->poll(pending_->task_id);
  if (!view) return std::nullopt;
  workers_->release(pending_->task_id);
  Pending p = std::move(*pending_);
  pending_.reset();

  CoResult res;
  res.error = view->timed_out ? ErrorCode::Timeout : view->error;
  res.payload = view->payload;
  const auto cp = bus_.get(p.info.tag);
  const size_t out_cap =
      cp ? std::min(cfg_.max_output_bytes, cp->limits().max_output_bytes)
         : cfg_.max_output_bytes;
  res = enforce_output_cap(std::move(res), out_cap);

  // Charge bus budgets atomically BEFORE registering the payload, so a
  // BudgetExhausted outcome never writes into RegisterStore (zero TOCTOU).
  CallOutcome out = bus_.complete_call(stream_id_, p.info, std::move(res),
                                       static_cast<size_t>(-1), false);
  if (out.error == ErrorCode::Ok) {
    std::string handle = regs_.put(RegisterKey{tenant_, p.req.engine_version,
                                               p.info.tag, p.req.query,
                                               p.req.snapshot_gen},
                                   out.payload);
    if (handle.empty()) {
      out.error = ErrorCode::LimitExceeded;
      out.payload.clear();
    } else {
      out.handle = std::move(handle);
    }
  }
  bus_.fire_rollback(p.info, out);
  ParserEvent done;
  done.kind = ParserEvent::Kind::CallDone;
  done.tag = p.info.tag;
  done.query = p.info.canonical_query;
  done.outcome = out;
  done.error = out.error;
  return done;
}

StreamParser::Snapshot StreamParser::checkpoint() const {
  Snapshot s;
  s.snapshot_gen = snapshot_gen_;
  s.stream_id = stream_id_;
  s.tenant = tenant_;
  s.mode = mode_;
  s.think_depth = think_depth_;
  s.buf = buf_;
  s.tag_name = tag_name_;
  s.tag_body = tag_body_;
  s.emit_body = emit_body_;
  s.close_name = close_name_;
  return s;
}

void StreamParser::restore(const Snapshot& s) {
  cancel_pending();
  snapshot_gen_ = s.snapshot_gen;
  stream_id_ = s.stream_id;
  tenant_ = s.tenant;
  mode_ = s.mode;
  think_depth_ = s.think_depth;
  buf_ = s.buf;
  tag_name_ = s.tag_name;
  tag_body_ = s.tag_body;
  emit_body_ = s.emit_body;
  close_name_ = s.close_name;
}

std::vector<ParserEvent> StreamParser::finish() {
  std::vector<ParserEvent> ev;
  append_literal_construct(ev);
  reset_tag();
  return ev;
}

} // namespace coproc
