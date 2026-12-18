// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — <verify> dispatcher + JSON, JSON Schema, Logic SAT/Equiv, and Unified Diff verifiers.
// SPDX-License-Identifier: Apache-2.0
#include <coproc/verify_coproc.hpp>
#include <coproc/cos_bus_abi_v1.h>

#include "text_internal.hpp"
#include "text_json.hpp"
#include "ts_workbench.hpp"
#include "verify_internal.hpp"
#include "verify_musicxml.hpp"
#include "verify_sqlite.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace coproc {

namespace verify_detail {

std::string format_report(std::string_view lang, const VerifyReport& rep,
                          size_t max_output_bytes) {
  std::string out;
  auto append_capped = [&](std::string_view chunk) {
    if (out.size() >= max_output_bytes) return;
    const size_t avail = max_output_bytes - out.size();
    if (chunk.size() <= avail) {
      out.append(chunk);
    } else if (avail > 3) {
      out.append(chunk.substr(0, avail - 3));
      out.append("...");
    }
  };

  if (rep.errors.empty()) {
    auto json_escape = [](std::string_view s) {
      std::string esc;
      esc.reserve(s.size());
      for (char c : s) {
        if (c == '"' || c == '\\') {
          esc.push_back('\\');
          esc.push_back(c);
        } else if (c == '\n') {
          esc += "\\n";
        } else if (c == '\r') {
          esc += "\\r";
        } else if (c == '\t') {
          esc += "\\t";
        } else {
          esc.push_back(c);
        }
      }
      return esc;
    };
    append_capped("{\"status\": \"syntax_ok\", \"semantic_tests_run\": false, \"lang\": \"");
    append_capped(json_escape(lang));
    append_capped("\"");
    if (!rep.summary.empty()) {
      append_capped(", \"summary\": \"");
      append_capped(json_escape(rep.summary));
      append_capped("\"");
    }
    if (!rep.warnings.empty()) {
      append_capped(", \"warnings\": [");
      for (size_t i = 0; i < rep.warnings.size(); ++i) {
        if (i > 0) append_capped(", ");
        std::string item = "L" + std::to_string(rep.warnings[i].line) + ":C" +
                           std::to_string(rep.warnings[i].col) + " " +
                           rep.warnings[i].msg;
        append_capped("\"");
        append_capped(json_escape(item));
        append_capped("\"");
      }
      append_capped("]");
    }
    append_capped("}");
    return out;
  }

  append_capped("ERR ");
  append_capped(lang);
  append_capped(" (");
  append_capped(std::to_string(rep.errors.size()));
  append_capped(rep.errors.size() == 1 ? " error): " : " errors): ");
  for (size_t i = 0; i < rep.errors.size(); ++i) {
    if (i > 0) append_capped("; ");
    std::string item = "L" + std::to_string(rep.errors[i].line) + ":C" +
                       std::to_string(rep.errors[i].col) + " " +
                       rep.errors[i].msg;
    append_capped(item);
  }
  return out;
}

} // namespace verify_detail

namespace {

using text_detail::Exec;
using text_detail::JsonError;
using text_detail::JsonValue;
using text_detail::ascii_lower;
using text_detail::checkpoint;
using text_detail::is_ascii_alpha;
using text_detail::is_ascii_digit;
using text_detail::is_ascii_space;
using text_detail::json_parse;
using verify_detail::Diag;
using verify_detail::VerifyReport;
using verify_detail::add_diag;

std::string_view trim_sv(std::string_view s) noexcept {
  size_t b = 0, e = s.size();
  while (b < e && is_ascii_space(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && is_ascii_space(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::string to_lower_ascii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) out.push_back(static_cast<char>(ascii_lower(static_cast<unsigned char>(c))));
  return out;
}

// ========================================================================= JSON

std::string_view json_kind_name(JsonValue::Kind k) noexcept {
  switch (k) {
    case JsonValue::Kind::Null: return "null";
    case JsonValue::Kind::Bool: return "boolean";
    case JsonValue::Kind::Number: return "number";
    case JsonValue::Kind::String: return "string";
    case JsonValue::Kind::Array: return "array";
    case JsonValue::Kind::Object: return "object";
  }
  return "unknown";
}

CoResult run_json_verify(std::string_view payload, const VerifyConfig& cfg, Exec& exec) {
  JsonValue val;
  JsonError err = json_parse(payload, cfg.max_json_depth, exec, val);
  if (err.code != ErrorCode::Ok) return CoResult::fail(err.code);
  if (!err.ok) {
    std::string out = "ERR json: byte " + std::to_string(err.byte) + ": " + err.reason;
    if (out.size() > cfg.max_output_bytes) out.resize(cfg.max_output_bytes);
    return CoResult::ok(std::move(out));
  }
  return CoResult::ok("OK json (type=" + std::string(json_kind_name(val.kind)) + ")");
}

// ================================================================== JSON Schema

const JsonValue* find_member(const JsonValue& obj, std::string_view key) noexcept {
  if (obj.kind != JsonValue::Kind::Object) return nullptr;
  for (const auto& kv : obj.members) {
    if (kv.first == key) return &kv.second;
  }
  return nullptr;
}

bool parse_json_double(const JsonValue& v, double& out) noexcept {
  if (v.kind != JsonValue::Kind::Number || v.text.empty()) return false;
  char* endp = nullptr;
  out = std::strtod(v.text.c_str(), &endp);
  return endp != nullptr && *endp == '\0' && std::isfinite(out);
}

bool is_json_integer(const JsonValue& v) noexcept {
  double d = 0.0;
  if (!parse_json_double(v, d)) return false;
  return std::floor(d) == d;
}

bool json_equal(const JsonValue& a, const JsonValue& b, size_t depth, Exec& exec, ErrorCode& ec) {
  ec = checkpoint(exec, 1);
  if (ec != ErrorCode::Ok) return false;
  if (depth > 64) { ec = ErrorCode::LimitExceeded; return false; }
  if (a.kind != b.kind) return false;
  switch (a.kind) {
    case JsonValue::Kind::Null: return true;
    case JsonValue::Kind::Bool: return a.boolean == b.boolean;
    case JsonValue::Kind::String: return a.text == b.text;
    case JsonValue::Kind::Number: {
      double da = 0.0, db = 0.0;
      if (parse_json_double(a, da) && parse_json_double(b, db)) return da == db;
      return a.text == b.text;
    }
    case JsonValue::Kind::Array: {
      if (a.elements.size() != b.elements.size()) return false;
      for (size_t i = 0; i < a.elements.size(); ++i) {
        if (!json_equal(a.elements[i], b.elements[i], depth + 1, exec, ec)) return false;
        if (ec != ErrorCode::Ok) return false;
      }
      return true;
    }
    case JsonValue::Kind::Object: {
      if (a.members.size() != b.members.size()) return false;
      for (const auto& kv : a.members) {
        const JsonValue* bv = find_member(b, kv.first);
        if (!bv) return false;
        if (!json_equal(kv.second, *bv, depth + 1, exec, ec)) return false;
        if (ec != ErrorCode::Ok) return false;
      }
      return true;
    }
  }
  return false;
}

bool matches_schema_type(const JsonValue& inst, std::string_view ty) noexcept {
  if (ty == "null") return inst.kind == JsonValue::Kind::Null;
  if (ty == "boolean") return inst.kind == JsonValue::Kind::Bool;
  if (ty == "string") return inst.kind == JsonValue::Kind::String;
  if (ty == "array") return inst.kind == JsonValue::Kind::Array;
  if (ty == "object") return inst.kind == JsonValue::Kind::Object;
  if (ty == "number") return inst.kind == JsonValue::Kind::Number;
  if (ty == "integer") return is_json_integer(inst);
  return false;
}

size_t utf8_codepoint_len(std::string_view s) noexcept {
  size_t count = 0;
  for (unsigned char c : s) {
    if ((c & 0xC0u) != 0x80u) ++count;
  }
  return count;
}

ErrorCode validate_schema_node(const JsonValue& schema, const JsonValue& inst,
                               const std::string& path, size_t depth,
                               size_t max_diags, std::vector<std::string>& errs,
                               Exec& exec) {
  ErrorCode ec = checkpoint(exec, 1);
  if (ec != ErrorCode::Ok) return ec;
  if (depth > 64) return ErrorCode::LimitExceeded;
  if (schema.kind == JsonValue::Kind::Bool) {
    if (!schema.boolean && errs.size() < max_diags) {
      errs.push_back((path.empty() ? "/" : path) + ": schema is false");
    }
    return ErrorCode::Ok;
  }
  if (schema.kind != JsonValue::Kind::Object) return ErrorCode::InvalidQuery;

  const std::string pfx = path.empty() ? "/" : path;
  auto push_err = [&](std::string msg) {
    if (errs.size() < max_diags) errs.push_back(pfx + ": " + std::move(msg));
  };

  if (const JsonValue* tv = find_member(schema, "type")) {
    bool ok = false;
    if (tv->kind == JsonValue::Kind::String) {
      ok = matches_schema_type(inst, tv->text);
      if (!ok) {
        push_err("expected " + tv->text + ", got " + std::string(json_kind_name(inst.kind)));
      }
    } else if (tv->kind == JsonValue::Kind::Array) {
      std::string allowed;
      for (const auto& el : tv->elements) {
        if (el.kind == JsonValue::Kind::String) {
          if (!allowed.empty()) allowed += "|";
          allowed += el.text;
          if (matches_schema_type(inst, el.text)) ok = true;
        }
      }
      if (!ok) {
        push_err("expected " + allowed + ", got " + std::string(json_kind_name(inst.kind)));
      }
    }
  }

  if (const JsonValue* ev = find_member(schema, "enum")) {
    if (ev->kind == JsonValue::Kind::Array) {
      bool matched = false;
      for (const auto& cand : ev->elements) {
        ErrorCode eqc = ErrorCode::Ok;
        if (json_equal(inst, cand, depth + 1, exec, eqc)) {
          matched = true;
          break;
        }
        if (eqc != ErrorCode::Ok) return eqc;
      }
      if (!matched) push_err("value not in enum");
    }
  }

  if (inst.kind == JsonValue::Kind::Number) {
    double v = 0.0;
    if (parse_json_double(inst, v)) {
      double b = 0.0;
      if (const JsonValue* mn = find_member(schema, "minimum"); mn && parse_json_double(*mn, b)) {
        if (v < b) push_err("value " + inst.text + " < minimum " + mn->text);
      }
      if (const JsonValue* mx = find_member(schema, "maximum"); mx && parse_json_double(*mx, b)) {
        if (v > b) push_err("value " + inst.text + " > maximum " + mx->text);
      }
      if (const JsonValue* emn = find_member(schema, "exclusiveMinimum"); emn && parse_json_double(*emn, b)) {
        if (v <= b) push_err("value " + inst.text + " <= exclusiveMinimum " + emn->text);
      }
      if (const JsonValue* emx = find_member(schema, "exclusiveMaximum"); emx && parse_json_double(*emx, b)) {
        if (v >= b) push_err("value " + inst.text + " >= exclusiveMaximum " + emx->text);
      }
    }
  }

  if (inst.kind == JsonValue::Kind::String) {
    const size_t slen = utf8_codepoint_len(inst.text);
    double b = 0.0;
    if (const JsonValue* ml = find_member(schema, "minLength"); ml && parse_json_double(*ml, b)) {
      if (static_cast<double>(slen) < b) push_err("length " + std::to_string(slen) + " < minLength " + ml->text);
    }
    if (const JsonValue* xl = find_member(schema, "maxLength"); xl && parse_json_double(*xl, b)) {
      if (static_cast<double>(slen) > b) push_err("length " + std::to_string(slen) + " > maxLength " + xl->text);
    }
  }

  if (inst.kind == JsonValue::Kind::Array) {
    double b = 0.0;
    if (const JsonValue* mi = find_member(schema, "minItems"); mi && parse_json_double(*mi, b)) {
      if (static_cast<double>(inst.elements.size()) < b) {
        push_err("items " + std::to_string(inst.elements.size()) + " < minItems " + mi->text);
      }
    }
    if (const JsonValue* xi = find_member(schema, "maxItems"); xi && parse_json_double(*xi, b)) {
      if (static_cast<double>(inst.elements.size()) > b) {
        push_err("items " + std::to_string(inst.elements.size()) + " > maxItems " + xi->text);
      }
    }
    if (const JsonValue* items = find_member(schema, "items")) {
      if (items->kind == JsonValue::Kind::Object || items->kind == JsonValue::Kind::Bool) {
        for (size_t i = 0; i < inst.elements.size(); ++i) {
          ec = validate_schema_node(*items, inst.elements[i],
                                    path + "/" + std::to_string(i),
                                    depth + 1, max_diags, errs, exec);
          if (ec != ErrorCode::Ok) return ec;
        }
      }
    }
  }

  if (inst.kind == JsonValue::Kind::Object) {
    if (const JsonValue* req = find_member(schema, "required"); req && req->kind == JsonValue::Kind::Array) {
      for (const auto& rk : req->elements) {
        if (rk.kind == JsonValue::Kind::String && !find_member(inst, rk.text)) {
          push_err("missing required property '" + rk.text + "'");
        }
      }
    }
    const JsonValue* props = find_member(schema, "properties");
    const JsonValue* addl = find_member(schema, "additionalProperties");
    const bool forbid_addl = (addl && addl->kind == JsonValue::Kind::Bool && !addl->boolean);
    for (const auto& kv : inst.members) {
      const JsonValue* pschema = (props && props->kind == JsonValue::Kind::Object)
                                     ? find_member(*props, kv.first)
                                     : nullptr;
      if (pschema) {
        ec = validate_schema_node(*pschema, kv.second, path + "/" + kv.first,
                                  depth + 1, max_diags, errs, exec);
        if (ec != ErrorCode::Ok) return ec;
      } else if (forbid_addl) {
        push_err("additional property '" + kv.first + "' not allowed");
      } else if (addl && addl->kind == JsonValue::Kind::Object) {
        ec = validate_schema_node(*addl, kv.second, path + "/" + kv.first,
                                  depth + 1, max_diags, errs, exec);
        if (ec != ErrorCode::Ok) return ec;
      }
    }
  }
  return ErrorCode::Ok;
}

CoResult run_schema_verify(std::string_view payload, const VerifyConfig& cfg, Exec& exec) {
  // Split on a line containing only "---" (or "\n---\n")
  size_t sep_pos = std::string_view::npos;
  size_t sep_len = 0;
  size_t pos = 0;
  while (pos < payload.size()) {
    size_t nl = payload.find('\n', pos);
    size_t line_end = (nl == std::string_view::npos) ? payload.size() : nl;
    std::string_view line = trim_sv(payload.substr(pos, line_end - pos));
    if (line == "---") {
      sep_pos = pos;
      sep_len = (nl == std::string_view::npos) ? (payload.size() - pos) : (nl - pos + 1);
      break;
    }
    if (nl == std::string_view::npos) break;
    pos = nl + 1;
  }
  if (sep_pos == std::string_view::npos) return CoResult::fail(ErrorCode::InvalidQuery);

  std::string_view schema_sv = trim_sv(payload.substr(0, sep_pos));
  std::string_view inst_sv = trim_sv(payload.substr(sep_pos + sep_len));
  if (schema_sv.empty() || inst_sv.empty()) return CoResult::fail(ErrorCode::InvalidQuery);

  JsonValue schema_val, inst_val;
  JsonError se = json_parse(schema_sv, cfg.max_json_depth, exec, schema_val);
  if (se.code != ErrorCode::Ok) return CoResult::fail(se.code);
  if (!se.ok) {
    return CoResult::ok("ERR schema (1 error): invalid schema JSON at byte " +
                        std::to_string(se.byte) + ": " + se.reason);
  }
  JsonError ie = json_parse(inst_sv, cfg.max_json_depth, exec, inst_val);
  if (ie.code != ErrorCode::Ok) return CoResult::fail(ie.code);
  if (!ie.ok) {
    return CoResult::ok("ERR schema (1 error): invalid instance JSON at byte " +
                        std::to_string(ie.byte) + ": " + ie.reason);
  }

  std::vector<std::string> errs;
  ErrorCode ec = validate_schema_node(schema_val, inst_val, "", 0, cfg.max_diagnostics, errs, exec);
  if (ec != ErrorCode::Ok) return CoResult::fail(ec);
  if (errs.empty()) return CoResult::ok("OK schema");

  std::string out = "ERR schema (" + std::to_string(errs.size()) +
                    (errs.size() == 1 ? " error): " : " errors): ");
  for (size_t i = 0; i < errs.size(); ++i) {
    if (i > 0) out += "; ";
    if (out.size() + errs[i].size() + 3 > cfg.max_output_bytes) {
      out += "...";
      break;
    }
    out += errs[i];
  }
  return CoResult::ok(std::move(out));
}

// =========================================================== Propositional Logic

struct LogicNode {
  enum class Op : uint8_t { Const, Var, Not, And, Xor, Or, Impl, Iff };
  Op op = Op::Const;
  bool cval = false;
  uint32_t var_idx = 0;
  uint32_t lhs = 0;
  uint32_t rhs = 0;
};

struct LogicParser {
  std::string_view src;
  size_t pos = 0;
  size_t depth = 0;
  size_t max_vars = 16;
  Exec* exec = nullptr;
  ErrorCode err = ErrorCode::Ok;
  std::vector<std::string> vars;
  std::unordered_map<std::string, uint32_t> var_map;
  std::vector<LogicNode> nodes;

  void skip_ws() {
    while (pos < src.size() && is_ascii_space(static_cast<unsigned char>(src[pos]))) ++pos;
  }

  bool match_kw(std::string_view kw) {
    skip_ws();
    if (pos + kw.size() > src.size()) return false;
    for (size_t i = 0; i < kw.size(); ++i) {
      if (ascii_lower(static_cast<unsigned char>(src[pos + i])) !=
          ascii_lower(static_cast<unsigned char>(kw[i]))) return false;
    }
    if (pos + kw.size() < src.size()) {
      unsigned char next = static_cast<unsigned char>(src[pos + kw.size()]);
      if (is_ascii_alpha(next) || is_ascii_digit(next) || next == '_') return false;
    }
    pos += kw.size();
    return true;
  }

  bool match_sym(std::string_view sym) {
    skip_ws();
    if (pos + sym.size() <= src.size() && src.substr(pos, sym.size()) == sym) {
      pos += sym.size();
      return true;
    }
    return false;
  }

  uint32_t add_node(LogicNode n) {
    nodes.push_back(n);
    return static_cast<uint32_t>(nodes.size() - 1);
  }

  uint32_t parse_iff() {
    uint32_t left = parse_impl();
    if (err != ErrorCode::Ok) return 0;
    while (true) {
      if (match_sym("<->") || match_sym("==") || match_kw("iff")) {
        uint32_t right = parse_impl();
        if (err != ErrorCode::Ok) return 0;
        left = add_node(LogicNode{LogicNode::Op::Iff, false, 0, left, right});
      } else {
        break;
      }
    }
    return left;
  }

  uint32_t parse_impl() {
    uint32_t left = parse_or();
    if (err != ErrorCode::Ok) return 0;
    if (match_sym("->") || match_kw("implies")) {
      uint32_t right = parse_impl(); // right-associative
      if (err != ErrorCode::Ok) return 0;
      return add_node(LogicNode{LogicNode::Op::Impl, false, 0, left, right});
    }
    return left;
  }

  uint32_t parse_or() {
    uint32_t left = parse_xor();
    if (err != ErrorCode::Ok) return 0;
    while (true) {
      if (match_sym("||") || match_sym("|") || match_kw("or")) {
        uint32_t right = parse_xor();
        if (err != ErrorCode::Ok) return 0;
        left = add_node(LogicNode{LogicNode::Op::Or, false, 0, left, right});
      } else {
        break;
      }
    }
    return left;
  }

  uint32_t parse_xor() {
    uint32_t left = parse_and();
    if (err != ErrorCode::Ok) return 0;
    while (true) {
      if (match_sym("^") || match_kw("xor")) {
        uint32_t right = parse_and();
        if (err != ErrorCode::Ok) return 0;
        left = add_node(LogicNode{LogicNode::Op::Xor, false, 0, left, right});
      } else {
        break;
      }
    }
    return left;
  }

  uint32_t parse_and() {
    uint32_t left = parse_unary();
    if (err != ErrorCode::Ok) return 0;
    while (true) {
      if (match_sym("&&") || match_sym("&") || match_kw("and")) {
        uint32_t right = parse_unary();
        if (err != ErrorCode::Ok) return 0;
        left = add_node(LogicNode{LogicNode::Op::And, false, 0, left, right});
      } else {
        break;
      }
    }
    return left;
  }

  uint32_t parse_unary() {
    err = checkpoint(*exec, 1);
    if (err != ErrorCode::Ok) return 0;
    if (depth > 64) { err = ErrorCode::LimitExceeded; return 0; }
    if (match_sym("~") || match_sym("!") || match_kw("not")) {
      ++depth;
      uint32_t sub = parse_unary();
      --depth;
      if (err != ErrorCode::Ok) return 0;
      return add_node(LogicNode{LogicNode::Op::Not, false, 0, sub, 0});
    }
    return parse_primary();
  }

  uint32_t parse_primary() {
    skip_ws();
    if (pos >= src.size()) { err = ErrorCode::InvalidQuery; return 0; }
    if (src[pos] == '(') {
      ++pos;
      ++depth;
      if (depth > 64) { err = ErrorCode::LimitExceeded; return 0; }
      uint32_t e = parse_iff();
      --depth;
      if (err != ErrorCode::Ok) return 0;
      skip_ws();
      if (pos >= src.size() || src[pos] != ')') { err = ErrorCode::InvalidQuery; return 0; }
      ++pos;
      return e;
    }
    if (src[pos] == '1') {
      ++pos;
      return add_node(LogicNode{LogicNode::Op::Const, true, 0, 0, 0});
    }
    if (src[pos] == '0') {
      ++pos;
      return add_node(LogicNode{LogicNode::Op::Const, false, 0, 0, 0});
    }
    if (match_kw("true")) return add_node(LogicNode{LogicNode::Op::Const, true, 0, 0, 0});
    if (match_kw("false")) return add_node(LogicNode{LogicNode::Op::Const, false, 0, 0, 0});

    unsigned char c = static_cast<unsigned char>(src[pos]);
    if (is_ascii_alpha(c) || c == '_') {
      size_t start = pos++;
      while (pos < src.size()) {
        unsigned char nc = static_cast<unsigned char>(src[pos]);
        if (is_ascii_alpha(nc) || is_ascii_digit(nc) || nc == '_') ++pos;
        else break;
      }
      std::string name(src.substr(start, pos - start));
      auto it = var_map.find(name);
      uint32_t idx = 0;
      if (it == var_map.end()) {
        if (vars.size() >= max_vars) { err = ErrorCode::LimitExceeded; return 0; }
        idx = static_cast<uint32_t>(vars.size());
        vars.push_back(name);
        var_map.emplace(std::move(name), idx);
      } else {
        idx = it->second;
      }
      return add_node(LogicNode{LogicNode::Op::Var, false, idx, 0, 0});
    }
    err = ErrorCode::InvalidQuery;
    return 0;
  }

  bool eval(uint32_t idx, uint32_t mask) const noexcept {
    const LogicNode& n = nodes[idx];
    switch (n.op) {
      case LogicNode::Op::Const: return n.cval;
      case LogicNode::Op::Var:   return ((mask >> n.var_idx) & 1u) != 0u;
      case LogicNode::Op::Not:   return !eval(n.lhs, mask);
      case LogicNode::Op::And:   return eval(n.lhs, mask) && eval(n.rhs, mask);
      case LogicNode::Op::Xor:   return eval(n.lhs, mask) != eval(n.rhs, mask);
      case LogicNode::Op::Or:    return eval(n.lhs, mask) || eval(n.rhs, mask);
      case LogicNode::Op::Impl:  return !eval(n.lhs, mask) || eval(n.rhs, mask);
      case LogicNode::Op::Iff:   return eval(n.lhs, mask) == eval(n.rhs, mask);
    }
    return false;
  }
};

std::string format_assignment(const std::vector<std::string>& vars, uint32_t mask) {
  std::string s;
  for (size_t i = 0; i < vars.size(); ++i) {
    if (i > 0) s += ",";
    s += vars[i];
    s += ((mask >> i) & 1u) ? "=1" : "=0";
  }
  return s;
}

CoResult run_logic_verify(std::string_view payload, const VerifyConfig& cfg, Exec& exec) {
  payload = trim_sv(payload);
  size_t sp = 0;
  while (sp < payload.size() && !is_ascii_space(static_cast<unsigned char>(payload[sp]))) ++sp;
  std::string mode = to_lower_ascii(payload.substr(0, sp));
  std::string_view expr = trim_sv(payload.substr(sp));
  if (expr.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
  if (mode != "sat" && mode != "valid" && mode != "equiv") {
    return CoResult::fail(ErrorCode::InvalidQuery);
  }

  LogicParser lp;
  lp.src = expr;
  lp.max_vars = cfg.max_logic_vars;
  lp.exec = &exec;

  uint32_t root = lp.parse_iff();
  if (lp.err != ErrorCode::Ok) return CoResult::fail(lp.err);
  lp.skip_ws();
  if (lp.pos != lp.src.size()) return CoResult::fail(ErrorCode::InvalidQuery);
  if (mode == "equiv" && lp.nodes[root].op != LogicNode::Op::Iff) {
    return CoResult::fail(ErrorCode::InvalidQuery);
  }

  const uint32_t total = 1u << lp.vars.size();
  if (mode == "sat") {
    for (uint32_t m = 0; m < total; ++m) {
      if ((m & 63u) == 0u) {
        ErrorCode ec = checkpoint(exec, 64);
        if (ec != ErrorCode::Ok) return CoResult::fail(ec);
      }
      if (lp.eval(root, m)) {
        return CoResult::ok("SAT" + (lp.vars.empty() ? std::string() : " " + format_assignment(lp.vars, m)));
      }
    }
    return CoResult::ok("UNSAT");
  }

  // valid or equiv: every assignment must evaluate true
  for (uint32_t m = 0; m < total; ++m) {
    if ((m & 63u) == 0u) {
      ErrorCode ec = checkpoint(exec, 64);
      if (ec != ErrorCode::Ok) return CoResult::fail(ec);
    }
    if (!lp.eval(root, m)) {
      return CoResult::ok("COUNTEREXAMPLE" + (lp.vars.empty() ? std::string() : " " + format_assignment(lp.vars, m)));
    }
  }
  return CoResult::ok(mode == "equiv" ? "EQUIV" : "TAUTOLOGY");
}

// ================================================================= Unified Diff

bool parse_hunk_range(std::string_view tok, int64_t& start, int64_t& count) noexcept {
  if (tok.empty()) return false;
  size_t comma = tok.find(',');
  auto parse_u = [](std::string_view s, int64_t& out) -> bool {
    if (s.empty() || s.size() > 12) return false;
    int64_t v = 0;
    for (char c : s) {
      if (!is_ascii_digit(static_cast<unsigned char>(c))) return false;
      v = v * 10 + (c - '0');
    }
    out = v;
    return true;
  };
  if (comma == std::string_view::npos) {
    if (!parse_u(tok, start)) return false;
    count = 1;
    return true;
  }
  return parse_u(tok.substr(0, comma), start) && parse_u(tok.substr(comma + 1), count);
}

CoResult attach_diag_meta(CoResult res, const VerifyReport& rep,
                          CosCode code = COS_CODE_SYNTAX_DIAG) {
  if (res.error != ErrorCode::Ok) return res;
  res.has_cos_meta = true;
  res.cos_status = rep.errors.empty() ? COS_STATUS_OK : COS_STATUS_ERR;
  res.cos_code = static_cast<uint32_t>(code);
  res.cos_severity = !rep.errors.empty()
                         ? COS_SEVERITY_ERROR
                         : (!rep.warnings.empty() ? COS_SEVERITY_WARN : COS_SEVERITY_INFO);
  return res;
}

std::string strip_diff_path_prefix(std::string_view raw) {
  raw = trim_sv(raw);
  // Drop optional timestamp after tab
  size_t tab = raw.find('\t');
  if (tab != std::string_view::npos) raw = trim_sv(raw.substr(0, tab));
  if (raw.size() >= 2 && (raw.substr(0, 2) == "a/" || raw.substr(0, 2) == "b/")) {
    raw.remove_prefix(2);
  }
  return std::string(raw);
}

std::vector<std::string> split_lines_vec(std::string_view text) {
  std::vector<std::string> lines;
  size_t p = 0;
  while (p <= text.size()) {
    size_t nl = text.find('\n', p);
    if (nl == std::string_view::npos) {
      if (p < text.size()) {
        std::string_view ln = text.substr(p);
        if (!ln.empty() && ln.back() == '\r') ln.remove_suffix(1);
        lines.emplace_back(ln);
      }
      break;
    }
    std::string_view ln = text.substr(p, nl - p);
    if (!ln.empty() && ln.back() == '\r') ln.remove_suffix(1);
    lines.emplace_back(ln);
    p = nl + 1;
  }
  return lines;
}

struct ParsedHunk {
  int64_t old_start = 1;
  int64_t old_count = 0;
  int64_t new_start = 1;
  int64_t new_count = 0;
  size_t header_line = 1;
  std::vector<std::pair<char, std::string>> ops; // ' ', '-', '+'
};

CoResult run_diff_verify(std::string_view payload,
                         const CoRequest& req,
                         bool require_apply,
                         const VerifyConfig& cfg,
                         Exec& exec) {
  // Optional inline base snapshot format:
  //   --- BASE [path] ---
  //   <base file contents>
  //   --- DIFF ---
  //   <unified diff>
  std::string inline_base_content;
  std::string inline_base_path;
  bool has_inline_base = false;
  if (payload.rfind("--- BASE", 0) == 0) {
    size_t nl1 = payload.find('\n');
    size_t diff_sep = payload.find("\n--- DIFF ---", nl1 == std::string_view::npos ? 0 : nl1);
    if (nl1 != std::string_view::npos && diff_sep != std::string_view::npos) {
      std::string_view hdr = trim_sv(payload.substr(8, nl1 - 8));
      if (hdr.size() >= 3 && hdr.substr(hdr.size() - 3) == "---") {
        hdr = trim_sv(hdr.substr(0, hdr.size() - 3));
      }
      inline_base_path = std::string(hdr);
      inline_base_content = std::string(payload.substr(nl1 + 1, diff_sep - (nl1 + 1)));
      size_t after_sep = payload.find('\n', diff_sep + 1);
      payload = (after_sep == std::string_view::npos) ? std::string_view{} : payload.substr(after_sep + 1);
      has_inline_base = true;
    }
  }

  VerifyReport rep;
  std::vector<std::string_view> lines;
  size_t p = 0;
  while (p <= payload.size()) {
    size_t nl = payload.find('\n', p);
    if (nl == std::string_view::npos) {
      if (p < payload.size()) lines.push_back(payload.substr(p));
      break;
    }
    std::string_view ln = payload.substr(p, nl - p);
    if (!ln.empty() && ln.back() == '\r') ln.remove_suffix(1);
    lines.push_back(ln);
    p = nl + 1;
  }

  size_t hunks = 0;
  size_t total_add = 0, total_del = 0;
  bool in_hunk = false;
  size_t hunk_line = 0;
  int64_t exp_old = 0, exp_new = 0, got_old = 0, got_new = 0;
  std::string old_path, new_path;
  std::vector<ParsedHunk> parsed_hunks;

  auto close_hunk = [&]() {
    if (!in_hunk) return;
    if (got_old != exp_old || got_new != exp_new) {
      add_diag(rep.errors, cfg.max_diagnostics, hunk_line, 1,
               "hunk count mismatch: header -" + std::to_string(exp_old) +
               " +" + std::to_string(exp_new) + ", got -" + std::to_string(got_old) +
               " +" + std::to_string(got_new));
    }
    in_hunk = false;
  };

  for (size_t i = 0; i < lines.size(); ++i) {
    ErrorCode ec = checkpoint(exec, 1);
    if (ec != ErrorCode::Ok) return CoResult::fail(ec);
    const std::string_view ln = lines[i];
    const size_t lno = i + 1;

    if (ln.size() >= 2 && ln.substr(0, 2) == "@@") {
      close_hunk();
      size_t end_at = ln.find("@@", 2);
      if (end_at == std::string_view::npos) {
        add_diag(rep.errors, cfg.max_diagnostics, lno, 1, "malformed hunk header (missing closing @@)");
        continue;
      }
      std::string_view mid = trim_sv(ln.substr(2, end_at - 2));
      size_t sp = mid.find(' ');
      if (sp == std::string_view::npos) {
        add_diag(rep.errors, cfg.max_diagnostics, lno, 1, "malformed hunk range");
        continue;
      }
      std::string_view old_tok = trim_sv(mid.substr(0, sp));
      std::string_view new_tok = trim_sv(mid.substr(sp + 1));
      int64_t os = 0, oc = 0, ns = 0, nc = 0;
      if (old_tok.empty() || old_tok[0] != '-' || new_tok.empty() || new_tok[0] != '+' ||
          !parse_hunk_range(old_tok.substr(1), os, oc) ||
          !parse_hunk_range(new_tok.substr(1), ns, nc)) {
        add_diag(rep.errors, cfg.max_diagnostics, lno, 1, "invalid hunk range numbers");
        continue;
      }
      in_hunk = true;
      hunk_line = lno;
      exp_old = oc;
      exp_new = nc;
      got_old = 0;
      got_new = 0;
      ++hunks;
      ParsedHunk ph;
      ph.old_start = os;
      ph.old_count = oc;
      ph.new_start = ns;
      ph.new_count = nc;
      ph.header_line = lno;
      parsed_hunks.push_back(std::move(ph));
      continue;
    }

    if (ln.rfind("diff --git ", 0) == 0 || ln.rfind("--- ", 0) == 0 || ln.rfind("+++ ", 0) == 0) {
      if (in_hunk && (got_old == exp_old && got_new == exp_new)) {
        close_hunk();
      } else if (in_hunk && ln.rfind("diff --git ", 0) == 0) {
        close_hunk();
      }
      if (!in_hunk) {
        if (ln.rfind("--- ", 0) == 0 && old_path.empty()) {
          old_path = strip_diff_path_prefix(ln.substr(4));
        } else if (ln.rfind("+++ ", 0) == 0 && new_path.empty()) {
          new_path = strip_diff_path_prefix(ln.substr(4));
        }
        continue;
      }
    }

    if (!in_hunk) continue;
    if (ln.rfind("\\ No newline at end of file", 0) == 0) continue;
    if (ln.empty()) {
      if (got_old == exp_old && got_new == exp_new) {
        close_hunk();
      } else {
        ++got_old;
        ++got_new;
        if (!parsed_hunks.empty()) parsed_hunks.back().ops.emplace_back(' ', "");
      }
      continue;
    }
    if (ln[0] == ' ') {
      ++got_old;
      ++got_new;
      if (!parsed_hunks.empty()) parsed_hunks.back().ops.emplace_back(' ', std::string(ln.substr(1)));
    } else if (ln[0] == '-') {
      ++got_old;
      ++total_del;
      if (!parsed_hunks.empty()) parsed_hunks.back().ops.emplace_back('-', std::string(ln.substr(1)));
    } else if (ln[0] == '+') {
      ++got_new;
      ++total_add;
      if (!parsed_hunks.empty()) parsed_hunks.back().ops.emplace_back('+', std::string(ln.substr(1)));
    } else {
      add_diag(rep.errors, cfg.max_diagnostics, lno, 1,
               std::string("unexpected hunk line prefix '") + ln[0] + "'");
    }
  }
  close_hunk();
  if (hunks == 0 && rep.errors.empty()) {
    add_diag(rep.errors, cfg.max_diagnostics, 1, 1, "no unified diff hunks (@@) found");
  }

  // Locate a base file snapshot (inline `--- BASE ---` or request-scoped `req.inline_files`).
  const InlineFile* matched_file = nullptr;
  std::string target_path = !new_path.empty() ? new_path : (!old_path.empty() ? old_path : inline_base_path);
  if (!has_inline_base && !req.inline_files.empty()) {
    for (const auto& f : req.inline_files) {
      if (!target_path.empty() &&
          (f.path == target_path ||
           (f.path.size() > target_path.size() &&
            f.path[f.path.size() - target_path.size() - 1] == '/' &&
            f.path.compare(f.path.size() - target_path.size(), target_path.size(), target_path) == 0) ||
           (target_path.size() > f.path.size() &&
            target_path[target_path.size() - f.path.size() - 1] == '/' &&
            target_path.compare(target_path.size() - f.path.size(), f.path.size(), f.path) == 0))) {
        matched_file = &f;
        break;
      }
    }
    if (!matched_file && req.inline_files.size() == 1) {
      matched_file = &req.inline_files[0];
      if (target_path.empty()) target_path = matched_file->path;
    }
  }

  const bool have_base = has_inline_base || (matched_file != nullptr);
  if (require_apply && !have_base) {
    CoResult res = CoResult::ok(
        "ERR diff: missing base file snapshot for atomic patch apply (provide base in prompt or --- BASE ---)");
    res.has_cos_meta = true;
    res.cos_status = COS_STATUS_ERR;
    res.cos_code = COS_CODE_INSUFFICIENT_CONTEXT;
    res.cos_severity = COS_SEVERITY_ERROR;
    return res;
  }

  // If diff syntax is valid and we have a base snapshot, atomically apply in memory + tree-sitter re-parse!
  if (rep.errors.empty() && have_base) {
    const std::string_view base_src =
        has_inline_base ? std::string_view(inline_base_content) : std::string_view(matched_file->content);
    const std::vector<std::string> base_lines = split_lines_vec(base_src);
    std::vector<std::string> patched;
    patched.reserve(base_lines.size() + total_add);

    size_t src_idx = 0; // 0-based index into base_lines
    bool apply_ok = true;
    for (size_t hi = 0; hi < parsed_hunks.size() && apply_ok; ++hi) {
      const ParsedHunk& h = parsed_hunks[hi];
      const size_t target_idx = (h.old_start > 0) ? static_cast<size_t>(h.old_start - 1) : 0u;
      if (target_idx < src_idx || target_idx > base_lines.size()) {
        add_diag(rep.errors, cfg.max_diagnostics, h.header_line, 1,
                 "hunk " + std::to_string(hi + 1) + " start line " + std::to_string(h.old_start) +
                     " out of range for base (" + std::to_string(base_lines.size()) + " lines)");
        apply_ok = false;
        break;
      }
      while (src_idx < target_idx) {
        patched.push_back(base_lines[src_idx++]);
      }
      for (const auto& [op, text] : h.ops) {
        if (op == ' ') {
          if (src_idx >= base_lines.size() || base_lines[src_idx] != text) {
            add_diag(rep.errors, cfg.max_diagnostics, h.header_line, 1,
                     "hunk " + std::to_string(hi + 1) + " context mismatch at base line " +
                         std::to_string(src_idx + 1));
            apply_ok = false;
            break;
          }
          patched.push_back(base_lines[src_idx++]);
        } else if (op == '-') {
          if (src_idx >= base_lines.size() || base_lines[src_idx] != text) {
            add_diag(rep.errors, cfg.max_diagnostics, h.header_line, 1,
                     "hunk " + std::to_string(hi + 1) + " deletion mismatch at base line " +
                         std::to_string(src_idx + 1));
            apply_ok = false;
            break;
          }
          ++src_idx;
        } else if (op == '+') {
          patched.push_back(text);
        }
      }
    }
    if (apply_ok) {
      while (src_idx < base_lines.size()) patched.push_back(base_lines[src_idx++]);
      std::string patched_src;
      for (size_t k = 0; k < patched.size(); ++k) {
        if (k > 0) patched_src.push_back('\n');
        patched_src += patched[k];
      }
      ts_wb::TsLang tlang = ts_wb::lang_from_path(target_path);
      if (tlang == ts_wb::TsLang::Unknown && matched_file) {
        tlang = ts_wb::lang_from_name(matched_file->lang);
      }
      if (tlang != ts_wb::TsLang::Unknown) {
        VerifyReport reparse = ts_wb::verify_syntax(tlang, patched_src, cfg.max_diagnostics, exec);
        if (reparse.abort_code != ErrorCode::Ok) return CoResult::fail(reparse.abort_code);
        if (!reparse.errors.empty()) {
          for (auto& d : reparse.errors) {
            add_diag(rep.errors, cfg.max_diagnostics, d.line, d.col,
                     "patched " + std::string(ts_wb::lang_canonical(tlang)) + ": " + d.msg);
          }
        } else {
          rep.summary = "applied hunks=" + std::to_string(hunks) + ", +" +
                        std::to_string(total_add) + " -" + std::to_string(total_del) +
                        ", reparse=" + std::string(ts_wb::lang_canonical(tlang)) + " OK";
          return attach_diag_meta(
              CoResult::ok(verify_detail::format_report("diff", rep, cfg.max_output_bytes)),
              rep, COS_CODE_SYNTAX_DIAG);
        }
      } else {
        rep.summary = "applied hunks=" + std::to_string(hunks) + ", +" +
                      std::to_string(total_add) + " -" + std::to_string(total_del);
        return attach_diag_meta(
            CoResult::ok(verify_detail::format_report("diff", rep, cfg.max_output_bytes)),
            rep, COS_CODE_SYNTAX_DIAG);
      }
    }
  }

  rep.summary = "hunks=" + std::to_string(hunks) + ", +" + std::to_string(total_add) +
                " -" + std::to_string(total_del);
  return attach_diag_meta(
      CoResult::ok(verify_detail::format_report("diff", rep, cfg.max_output_bytes)),
      rep, COS_CODE_SYNTAX_DIAG);
}

} // namespace

VerifyCoprocessor::VerifyCoprocessor(VerifyConfig cfg) : cfg_(std::move(cfg)) {}

CoResult VerifyCoprocessor::execute(const CoRequest& req, CancelFlag& cancel_flag) {
  if (req.query.size() > cfg_.max_input_bytes) {
    return CoResult::fail(ErrorCode::LimitExceeded);
  }
  std::string_view q = trim_sv(req.query);
  if (q.empty()) return CoResult::fail(ErrorCode::InvalidQuery);

  size_t sp = 0;
  while (sp < q.size() && !is_ascii_space(static_cast<unsigned char>(q[sp]))) ++sp;
  std::string sub = to_lower_ascii(q.substr(0, sp));

  // Support optional `lang="xyz"` or `lang=xyz` directive on the first token.
  bool explicit_lang_attr = false;
  if (sub.rfind("lang=", 0) == 0 && sub.size() > 5) {
    std::string val = sub.substr(5);
    if (val.size() >= 2 &&
        ((val.front() == '"' && val.back() == '"') ||
         (val.front() == '\'' && val.back() == '\''))) {
      val = val.substr(1, val.size() - 2);
    }
    sub = std::move(val);
    explicit_lang_attr = true;
  }

  // Preserve leading indentation on first payload line (critical for Python!),
  // stripping only the delimiter space(s) or single newline after the subcommand.
  std::string_view rest = q.substr(sp);
  if (!rest.empty()) {
    if (rest[0] == '\r' && rest.size() > 1 && rest[1] == '\n') {
      rest.remove_prefix(2);
    } else if (rest[0] == '\n' || rest[0] == '\r') {
      rest.remove_prefix(1);
    } else {
      while (!rest.empty() && (rest[0] == ' ' || rest[0] == '\t')) rest.remove_prefix(1);
      if (!rest.empty() && rest[0] == '\r' && rest.size() > 1 && rest[1] == '\n') rest.remove_prefix(2);
      else if (!rest.empty() && (rest[0] == '\n' || rest[0] == '\r')) rest.remove_prefix(1);
    }
  }
  if (trim_sv(rest).empty()) return CoResult::fail(ErrorCode::InvalidQuery);

  Exec exec;
  exec.cancel = &cancel_flag;
  const uint64_t b = (req.deterministic_budget > 0 && req.deterministic_budget < cfg_.deterministic_budget)
                         ? req.deterministic_budget
                         : cfg_.deterministic_budget;
  if (b > 0) {
    exec.budget = b;
    exec.budget_limited = true;
  }
  if (cfg_.timeout.count() > 0) {
    exec.deadline = Clock::now() + cfg_.timeout;
    exec.has_deadline = true;
  }

  if (sub == "json") return run_json_verify(rest, cfg_, exec);
  if (sub == "schema") return run_schema_verify(rest, cfg_, exec);
  if (sub == "logic") return run_logic_verify(rest, cfg_, exec);
  if (sub == "sql" || sub == "sqlite" || sub == "sqlite3") {
    return verify_detail::verify_sqlite_memory(rest, cfg_.max_output_bytes, exec);
  }
  if (sub == "musicxml" || sub == "mxml" || sub == "xml") {
    const bool req_mxml = (sub == "musicxml" || sub == "mxml");
    VerifyReport rep = verify_detail::verify_musicxml(rest, req_mxml, cfg_.max_diagnostics, exec);
    if (rep.abort_code != ErrorCode::Ok) return CoResult::fail(rep.abort_code);
    return attach_diag_meta(
        CoResult::ok(verify_detail::format_report(req_mxml ? "musicxml" : "xml", rep, cfg_.max_output_bytes)),
        rep, COS_CODE_SYNTAX_DIAG);
  }
  if (sub == "diff" || sub == "patch") {
    bool require_apply = explicit_lang_attr || (sub == "patch");
    std::string_view diff_rest = rest;
    if (diff_rest.rfind("apply", 0) == 0 && diff_rest.size() > 5 &&
        is_ascii_space(static_cast<unsigned char>(diff_rest[5]))) {
      require_apply = true;
      diff_rest.remove_prefix(5);
      while (!diff_rest.empty() && (diff_rest[0] == ' ' || diff_rest[0] == '\t')) diff_rest.remove_prefix(1);
      if (!diff_rest.empty() && diff_rest[0] == '\r' && diff_rest.size() > 1 && diff_rest[1] == '\n') {
        diff_rest.remove_prefix(2);
      } else if (!diff_rest.empty() && (diff_rest[0] == '\n' || diff_rest[0] == '\r')) {
        diff_rest.remove_prefix(1);
      }
    }
    return run_diff_verify(diff_rest, req, require_apply, cfg_, exec);
  }

  // Languages with legacy semantic passes + tree-sitter syntax cross-check.
  if (sub == "py" || sub == "python" || sub == "python3") {
    VerifyReport rep = verify_detail::verify_python(rest, cfg_.max_diagnostics, exec);
    if (rep.abort_code != ErrorCode::Ok) return CoResult::fail(rep.abort_code);
    if (rep.errors.empty()) {
      VerifyReport ts_rep = ts_wb::verify_syntax(ts_wb::TsLang::Python, rest, cfg_.max_diagnostics, exec);
      if (ts_rep.abort_code != ErrorCode::Ok) return CoResult::fail(ts_rep.abort_code);
      if (!ts_rep.errors.empty()) rep.errors = std::move(ts_rep.errors);
    }
    return attach_diag_meta(
        CoResult::ok(verify_detail::format_report("py", rep, cfg_.max_output_bytes)),
        rep, COS_CODE_SYNTAX_DIAG);
  }
  if (sub == "cpp" || sub == "c" || sub == "c++" || sub == "cc" || sub == "cxx" ||
      sub == "cpp20" || sub == "cpp23" || sub == "c++20" || sub == "c++23") {
    VerifyReport rep = verify_detail::verify_cpp(rest, cfg_.max_diagnostics, exec);
    if (rep.abort_code != ErrorCode::Ok) return CoResult::fail(rep.abort_code);
    if (rep.errors.empty()) {
      const ts_wb::TsLang tlang = (sub == "c") ? ts_wb::TsLang::C : ts_wb::TsLang::Cpp;
      VerifyReport ts_rep = ts_wb::verify_syntax(tlang, rest, cfg_.max_diagnostics, exec);
      if (ts_rep.abort_code != ErrorCode::Ok) return CoResult::fail(ts_rep.abort_code);
      if (!ts_rep.errors.empty()) rep.errors = std::move(ts_rep.errors);
    }
    return attach_diag_meta(
        CoResult::ok(verify_detail::format_report(sub == "c" ? "c" : "cpp", rep, cfg_.max_output_bytes)),
        rep, COS_CODE_SYNTAX_DIAG);
  }
  if (sub == "js" || sub == "javascript" || sub == "jsx" ||
      sub == "ts" || sub == "typescript") {
    const bool is_ts = (sub == "ts" || sub == "typescript");
    VerifyReport rep = verify_detail::verify_js_ts(rest, is_ts, cfg_.max_diagnostics, exec);
    if (rep.abort_code != ErrorCode::Ok) return CoResult::fail(rep.abort_code);
    if (rep.errors.empty()) {
      const ts_wb::TsLang tlang = is_ts ? ts_wb::TsLang::TypeScript : ts_wb::TsLang::JavaScript;
      VerifyReport ts_rep = ts_wb::verify_syntax(tlang, rest, cfg_.max_diagnostics, exec);
      if (ts_rep.abort_code != ErrorCode::Ok) return CoResult::fail(ts_rep.abort_code);
      if (!ts_rep.errors.empty()) rep.errors = std::move(ts_rep.errors);
    }
    return attach_diag_meta(
        CoResult::ok(verify_detail::format_report(is_ts ? "ts" : "js", rep, cfg_.max_output_bytes)),
        rep, COS_CODE_SYNTAX_DIAG);
  }

  // All remaining vendored tree-sitter languages: rust, tsx, go, java, cs/csharp, lua.
  const ts_wb::TsLang tlang = ts_wb::lang_from_name(sub);
  if (tlang != ts_wb::TsLang::Unknown) {
    VerifyReport rep = ts_wb::verify_syntax(tlang, rest, cfg_.max_diagnostics, exec);
    if (rep.abort_code != ErrorCode::Ok) return CoResult::fail(rep.abort_code);
    return attach_diag_meta(
        CoResult::ok(verify_detail::format_report(
            ts_wb::lang_canonical(tlang), rep, cfg_.max_output_bytes)),
        rep, COS_CODE_SYNTAX_DIAG);
  }

  return CoResult::fail(ErrorCode::InvalidQuery);
}

bool verify_treesitter_syntax_only(std::string_view lang,
                                   std::string_view code,
                                   std::string* err_out,
                                   size_t max_diagnostics,
                                   size_t max_output_bytes) {
  if (err_out) err_out->clear();
  if (lang.empty() || code.empty() || code.size() > 65536u) return false;
  const ts_wb::TsLang tlang = ts_wb::lang_from_name(lang);
  if (tlang == ts_wb::TsLang::Unknown) return false;

  CancelFlag cancel{false};
  text_detail::Exec exec;
  exec.cancel = &cancel;
  exec.budget = 1'000'000;
  exec.budget_limited = true;
  exec.deadline = Clock::now() + std::chrono::milliseconds(50);
  exec.has_deadline = true;

  verify_detail::VerifyReport rep = ts_wb::verify_syntax(tlang, code, max_diagnostics, exec);
  if (rep.abort_code != ErrorCode::Ok || rep.errors.empty()) {
    return false;
  }
  if (err_out) {
    *err_out = verify_detail::format_report(ts_wb::lang_canonical(tlang), rep, max_output_bytes);
  }
  return true;
}

} // namespace coproc
