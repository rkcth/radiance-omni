/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * verify_sqlite.cpp — Hardened :memory:-only SQLite 3.55.0 validator for <verify>.
 */
#include "verify_sqlite.hpp"

#include <coproc/cos_bus_abi_v1.h>
#include <sqlite3.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>
#include <vector>

namespace coproc::verify_detail {
namespace {

struct DbGuard {
  sqlite3* db = nullptr;
  ~DbGuard() {
    if (db) sqlite3_close_v2(db);
  }
};

struct StmtGuard {
  sqlite3_stmt* stmt = nullptr;
  ~StmtGuard() {
    if (stmt) sqlite3_finalize(stmt);
  }
};

struct ProgressCtx {
  text_detail::Exec* exec = nullptr;
  bool cancelled = false;
  bool timed_out = false;
  uint64_t ticks = 0;
  uint64_t max_ticks = 2000;
};

int progress_cb(void* arg) {
  auto* ctx = static_cast<ProgressCtx*>(arg);
  if (!ctx || !ctx->exec) return 0;
  ++ctx->ticks;
  if (ctx->exec->cancel && ctx->exec->cancel->load(std::memory_order_acquire)) {
    ctx->cancelled = true;
    return 1;
  }
  if (ctx->ticks > ctx->max_ticks) {
    ctx->timed_out = true;
    return 1;
  }
  if (ctx->exec->has_deadline && Clock::now() >= ctx->exec->deadline) {
    ctx->timed_out = true;
    return 1;
  }
  return 0;
}

bool ieq(const char* a, const char* b) {
  if (!a || !b) return false;
  while (*a && *b) {
    if (std::tolower(static_cast<unsigned char>(*a)) !=
        std::tolower(static_cast<unsigned char>(*b))) {
      return false;
    }
    ++a;
    ++b;
  }
  return *a == '\0' && *b == '\0';
}

struct AuthState {
  bool denied = false;
  std::string reason;
};

int strict_authorizer(void* user_data,
                      int action_code,
                      const char* arg1,
                      const char* arg2,
                      const char* /*db_name*/,
                      const char* /*trigger_name*/) {
  auto* st = static_cast<AuthState*>(user_data);
  auto deny = [&](const std::string& msg) {
    if (st && !st->denied) {
      st->denied = true;
      st->reason = msg;
    }
    return SQLITE_DENY;
  };

  switch (action_code) {
    case SQLITE_ATTACH:
    case SQLITE_DETACH:
      return deny("ATTACH/DETACH forbidden in :memory: sandbox");
    case SQLITE_PRAGMA: {
      // OMNI-ONLY (G4.3 / G42-BUG-3): Allow strictly harmless `PRAGMA foreign_keys`
      // (read or boolean toggle ON/OFF/1/0/true/false/yes/no) inside :memory: sandbox.
      // Still strictly block all file/extension/temp/attach/journal/cache/page PRAGMAs!
      if (arg1 && ieq(arg1, "foreign_keys") &&
          (!arg2 || *arg2 == '\0' || ieq(arg2, "on") || ieq(arg2, "off") ||
           ieq(arg2, "true") || ieq(arg2, "false") || ieq(arg2, "yes") ||
           ieq(arg2, "no") || ieq(arg2, "1") || ieq(arg2, "0"))) {
        return SQLITE_OK;
      }
      // Allow only strictly read-only introspection PRAGMAs (incl. FTS5 internal `data_version`).
      if (arg1 && (ieq(arg1, "table_info") || ieq(arg1, "table_xinfo") ||
                   ieq(arg1, "table_list") || ieq(arg1, "index_list") ||
                   ieq(arg1, "index_info") || ieq(arg1, "index_xinfo") ||
                   ieq(arg1, "foreign_key_list") || ieq(arg1, "foreign_key_check") ||
                   ieq(arg1, "integrity_check") || ieq(arg1, "quick_check") ||
                   ieq(arg1, "data_version") || ieq(arg1, "encoding")) &&
          (!arg2 || *arg2 == '\0')) {
        return SQLITE_OK;
      }
      return deny(std::string("PRAGMA '") + (arg1 ? arg1 : "") + "' forbidden in :memory: sandbox");
    }
    case SQLITE_FUNCTION: {
      if (arg2 && (ieq(arg2, "load_extension") || ieq(arg2, "fts3_tokenizer") ||
                   ieq(arg2, "sqlite_compileoption_get"))) {
        return deny(std::string("function '") + arg2 + "' forbidden in :memory: sandbox");
      }
      return SQLITE_OK;
    }
    default:
      return SQLITE_OK;
  }
}

std::string sanitize_cell(const unsigned char* txt, int len, size_t max_len = 80) {
  if (!txt || len <= 0) return "NULL";
  std::string out;
  const size_t n = std::min<size_t>(static_cast<size_t>(len), max_len);
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    unsigned char c = txt[i];
    if (c == '\n' || c == '\r' || c == '\t') out.push_back(' ');
    else if (c >= 0x20 && c < 0x7f) out.push_back(static_cast<char>(c));
    else out.push_back('?');
  }
  if (static_cast<size_t>(len) > max_len) out += "...";
  return out;
}

} // namespace

CoResult verify_sqlite_memory(std::string_view sql,
                              size_t max_output_bytes,
                              text_detail::Exec& exec) {
  DbGuard dg;
  const int open_rc = sqlite3_open_v2(
      ":memory:", &dg.db,
      SQLITE_OPEN_READWRITE | SQLITE_OPEN_MEMORY | SQLITE_OPEN_NOMUTEX, nullptr);
  if (open_rc != SQLITE_OK || !dg.db) {
    return CoResult::fail(ErrorCode::Internal);
  }

  // Hard memory & safety bounds BEFORE enabling the user-facing authorizer.
  sqlite3_limit(dg.db, SQLITE_LIMIT_LENGTH, 65536);
  sqlite3_limit(dg.db, SQLITE_LIMIT_SQL_LENGTH, 65536);
  sqlite3_limit(dg.db, SQLITE_LIMIT_COLUMN, 64);
  sqlite3_limit(dg.db, SQLITE_LIMIT_EXPR_DEPTH, 64);
  sqlite3_limit(dg.db, SQLITE_LIMIT_COMPOUND_SELECT, 16);
  sqlite3_limit(dg.db, SQLITE_LIMIT_VDBE_OP, 200000);
  sqlite3_limit(dg.db, SQLITE_LIMIT_ATTACHED, 0);

  char* errmsg = nullptr;
  sqlite3_exec(dg.db, "PRAGMA max_page_count = 1024; PRAGMA foreign_keys = ON;",
               nullptr, nullptr, &errmsg);
  if (errmsg) {
    sqlite3_free(errmsg);
    errmsg = nullptr;
  }

  AuthState auth;
  sqlite3_set_authorizer(dg.db, &strict_authorizer, &auth);

  ProgressCtx pctx;
  pctx.exec = &exec;
  sqlite3_progress_handler(dg.db, 500, &progress_cb, &pctx);

  const char* p = sql.data();
  const char* end = sql.data() + sql.size();
  size_t stmt_count = 0;
  size_t total_rows_emitted = 0;
  constexpr size_t kMaxRows = 24;
  bool rows_truncated = false;
  bool saw_schema_ddl = false;
  std::string rows_out;

  // Detect whether the SQL snippet defines its own schema (CREATE TABLE/VIEW/VIRTUAL TABLE).
  {
    std::string low;
    low.reserve(sql.size());
    for (unsigned char c : sql) low.push_back(static_cast<char>(std::tolower(c)));
    if (low.find("create table") != std::string::npos ||
        low.find("create temp table") != std::string::npos ||
        low.find("create temporary table") != std::string::npos ||
        low.find("create virtual table") != std::string::npos ||
        low.find("create view") != std::string::npos) {
      saw_schema_ddl = true;
    }
  }

  while (p < end) {
    while (p < end && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (p >= end) break;

    if (exec.cancel && exec.cancel->load(std::memory_order_acquire)) {
      return CoResult::fail(ErrorCode::Cancelled);
    }

    const char* tail = nullptr;
    StmtGuard sg;
    const int prep_rc = sqlite3_prepare_v2(
        dg.db, p, static_cast<int>(end - p), &sg.stmt, &tail);
    if (prep_rc != SQLITE_OK) {
      std::string err = sqlite3_errmsg(dg.db);
      /* OMNI-ONLY (G4.3): If a standalone schema-less query (no CREATE TABLE/VIEW in snippet)
       * passes SQLite's full SQL syntax parser and only fails table lookup (`no such table:`),
       * report syntax-OK with COS_CODE_INSUFFICIENT_CONTEXT (0% FP on review/fragment queries). */
      if (!auth.denied && !saw_schema_ddl && err.rfind("no such table:", 0) == 0) {
        std::string msg = "OK sql (syntax valid; external schema not provided: " + err + ")";
        if (msg.size() > max_output_bytes) msg.resize(max_output_bytes);
        CoResult res = CoResult::ok(std::move(msg));
        res.has_cos_meta = true;
        res.cos_status = COS_STATUS_OK;
        res.cos_code = COS_CODE_INSUFFICIENT_CONTEXT;
        res.cos_severity = COS_SEVERITY_INFO;
        return res;
      }
      std::string msg = "ERR sql: ";
      if (auth.denied && !auth.reason.empty()) {
        msg += auth.reason;
      } else {
        msg += err;
      }
      if (msg.size() > max_output_bytes) msg.resize(max_output_bytes);
      CoResult res = CoResult::ok(std::move(msg));
      res.has_cos_meta = true;
      res.cos_status = COS_STATUS_ERR;
      res.cos_code = auth.denied ? COS_CODE_INVALID_QUERY : COS_CODE_SYNTAX_DIAG;
      res.cos_severity = COS_SEVERITY_ERROR;
      return res;
    }

    if (!sg.stmt) {
      if (!tail || tail <= p) break;
      p = tail;
      continue;
    }

    ++stmt_count;
    const int ncols = sqlite3_column_count(sg.stmt);
    bool header_done = false;
    int step_rc = SQLITE_OK;
    while ((step_rc = sqlite3_step(sg.stmt)) == SQLITE_ROW) {
      if (total_rows_emitted >= kMaxRows) {
        rows_truncated = true;
        break;
      }
      if (!header_done && ncols > 0) {
        header_done = true;
        if (!rows_out.empty()) rows_out += " | ";
        for (int c = 0; c < ncols; ++c) {
          if (c > 0) rows_out.push_back(',');
          const char* cn = sqlite3_column_name(sg.stmt, c);
          rows_out += cn ? cn : ("col" + std::to_string(c));
        }
        rows_out += ": ";
      } else if (total_rows_emitted > 0) {
        rows_out += "; ";
      }
      for (int c = 0; c < ncols; ++c) {
        if (c > 0) rows_out.push_back(',');
        if (sqlite3_column_type(sg.stmt, c) == SQLITE_NULL) {
          rows_out += "NULL";
        } else {
          const unsigned char* txt = sqlite3_column_text(sg.stmt, c);
          const int len = sqlite3_column_bytes(sg.stmt, c);
          rows_out += sanitize_cell(txt, len);
        }
      }
      ++total_rows_emitted;
    }

    if (pctx.cancelled) return CoResult::fail(ErrorCode::Cancelled);
    if (pctx.timed_out) return CoResult::fail(ErrorCode::Timeout);

    if (step_rc != SQLITE_DONE && step_rc != SQLITE_ROW) {
      std::string err = sqlite3_errmsg(dg.db);
      std::string msg = "ERR sql (stmt " + std::to_string(stmt_count) + "): " + err;
      if (msg.size() > max_output_bytes) msg.resize(max_output_bytes);
      CoResult res = CoResult::ok(std::move(msg));
      res.has_cos_meta = true;
      res.cos_status = COS_STATUS_ERR;
      res.cos_code = COS_CODE_SYNTAX_DIAG;
      res.cos_severity = COS_SEVERITY_ERROR;
      return res;
    }

    if (!tail || tail <= p) break;
    p = tail;
  }

  if (stmt_count == 0) {
    CoResult res = CoResult::ok("ERR sql: no SQL statements found");
    res.has_cos_meta = true;
    res.cos_status = COS_STATUS_ERR;
    res.cos_code = COS_CODE_SYNTAX_DIAG;
    res.cos_severity = COS_SEVERITY_ERROR;
    return res;
  }

  std::string out = "OK sql (stmts=" + std::to_string(stmt_count) +
                    ", rows=" + std::to_string(total_rows_emitted) + ")";
  if (!rows_out.empty()) {
    out += " " + rows_out;
  }
  if (rows_truncated) {
    out += " [TRUNCATED]";
  }
  if (out.size() > max_output_bytes) {
    out.resize(max_output_bytes > 3 ? max_output_bytes - 3 : max_output_bytes);
    if (max_output_bytes > 3) out += "...";
    rows_truncated = true;
  }

  CoResult res = CoResult::ok(std::move(out));
  res.has_cos_meta = true;
  res.cos_status = rows_truncated ? COS_STATUS_PARTIAL : COS_STATUS_OK;
  res.cos_code = COS_CODE_EXACT;
  res.cos_severity = rows_truncated ? COS_SEVERITY_WARN : COS_SEVERITY_INFO;
  return res;
}

} // namespace coproc::verify_detail
