// coproc_proto — Co-Processor #3: <text> deterministic text/JSON/regex tools.
// SPDX-License-Identifier: Apache-2.0
#include <coproc/text_coproc.hpp>

#include "text_analysis.hpp"
#include "text_internal.hpp"
#include "text_json.hpp"
#include "text_regex.hpp"

#include <algorithm>
#include <new>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace coproc {
namespace {

using namespace text_detail;

bool parse_u64_local(std::string_view s, uint64_t& out) {
  if (s.empty()) return false;
  uint64_t v = 0;
  for (unsigned char c : s) {
    if (!is_ascii_digit(c)) return false;
    const unsigned digit = static_cast<unsigned>(c - '0');
    if (v > (UINT64_MAX - digit) / 10) return false;
    v = v * 10 + digit;
  }
  out = v;
  return true;
}

std::string_view trim_ascii_view(std::string_view s) {
  while (!s.empty() && is_ascii_space(static_cast<unsigned char>(s.front()))) {
    s.remove_prefix(1);
  }
  while (!s.empty() && is_ascii_space(static_cast<unsigned char>(s.back()))) {
    s.remove_suffix(1);
  }
  return s;
}

struct Query {
  std::string op;
  std::string args;
  std::string payload;
};

// Splits the canonical `op [args]\n---\npayload` form. A query with no
// newline is a command line with an empty payload.
ErrorCode split_query(std::string_view query, Query& out) {
  const size_t nl = query.find('\n');
  std::string_view head = query;
  std::string_view payload;
  if (nl != std::string_view::npos) {
    head = query.substr(0, nl);
    const std::string_view rest = query.substr(nl + 1);
    if (rest == "---") {
      payload = std::string_view{};
    } else if (rest.size() >= 4 && rest.substr(0, 4) == "---\n") {
      payload = rest.substr(4);
    } else if (rest.size() >= 5 && rest.substr(0, 5) == "---\r\n") {
      payload = rest.substr(5);
    } else {
      // Allow direct multiline `op [args]\npayload` form without requiring `---`.
      payload = rest;
    }
  }
  head = trim_ascii_view(head);
  const size_t space = head.find_first_of(" \t");
  if (space == std::string_view::npos) {
    out.op.assign(head);
  } else {
    out.op.assign(head.substr(0, space));
    out.args.assign(trim_ascii_view(head.substr(space + 1)));
  }
  out.payload.assign(payload);
  return ErrorCode::Ok;
}

bool decode_hex_digit(unsigned char c, unsigned& value) {
  if (c >= '0' && c <= '9') {
    value = static_cast<unsigned>(c - '0');
    return true;
  }
  if (c >= 'a' && c <= 'f') {
    value = static_cast<unsigned>(c - 'a' + 10);
    return true;
  }
  if (c >= 'A' && c <= 'F') {
    value = static_cast<unsigned>(c - 'A' + 10);
    return true;
  }
  return false;
}

// Parses a JSON-style quoted string starting at pos (which must point at the
// opening quote). Advances pos past the closing quote.
bool parse_quoted(std::string_view s, size_t& pos, std::string& out) {
  if (pos >= s.size() || s[pos] != '"') return false;
  ++pos;
  out.clear();
  while (pos < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[pos++]);
    if (c == '"') return true;
    if (c < 0x20) return false;
    if (c != '\\') {
      if (c < 0x80) {
        out.push_back(static_cast<char>(c));
      } else {
        uint32_t cp = 0;
        const size_t n = utf8_decode(s, pos - 1, cp);
        if (n == 0) return false;
        out.append(s, pos - 1, n);
        pos += n - 1;
      }
      continue;
    }
    if (pos >= s.size()) return false;
    const char esc = s[pos++];
    switch (esc) {
      case '"': out.push_back('"'); break;
      case '\\': out.push_back('\\'); break;
      case '/': out.push_back('/'); break;
      case 'b': out.push_back('\b'); break;
      case 'f': out.push_back('\f'); break;
      case 'n': out.push_back('\n'); break;
      case 'r': out.push_back('\r'); break;
      case 't': out.push_back('\t'); break;
      case 'u': {
        auto hex4 = [&](uint32_t& value) {
          if (s.size() - pos < 4) return false;
          value = 0;
          for (int i = 0; i < 4; ++i) {
            unsigned d = 0;
            if (!decode_hex_digit(static_cast<unsigned char>(s[pos +
                                                             static_cast<size_t>(i)]),
                                  d)) {
              return false;
            }
            value = (value << 4) | d;
          }
          pos += 4;
          return true;
        };
        uint32_t cp = 0;
        if (!hex4(cp)) return false;
        if (cp >= 0xD800 && cp <= 0xDBFF) {
          if (s.size() - pos < 6 || s[pos] != '\\' || s[pos + 1] != 'u') {
            return false;
          }
          pos += 2;
          uint32_t low = 0;
          if (!hex4(low) || low < 0xDC00 || low > 0xDFFF) return false;
          cp = 0x10000u + ((cp - 0xD800u) << 10) + (low - 0xDC00u);
        } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
          return false;
        }
        utf8_append(out, cp);
        break;
      }
      default:
        return false;
    }
  }
  return false;
}

bool parse_inline_call(std::string_view query, std::string& name,
                       std::string& first, std::string& second) {
  const size_t open = query.find('(');
  if (open == std::string_view::npos || query.back() != ')') return false;
  name.assign(trim_ascii_view(query.substr(0, open)));
  if (name != "count" && name != "count_ci" && name != "count_word" &&
      name != "count_word_ci") {
    return false;
  }
  size_t pos = open + 1;
  while (pos < query.size() &&
         is_ascii_space(static_cast<unsigned char>(query[pos]))) {
    ++pos;
  }
  if (!parse_quoted(query, pos, first)) return false;
  while (pos < query.size() &&
         is_ascii_space(static_cast<unsigned char>(query[pos]))) {
    ++pos;
  }
  if (pos >= query.size() || query[pos] != ',') return false;
  ++pos;
  while (pos < query.size() &&
         is_ascii_space(static_cast<unsigned char>(query[pos]))) {
    ++pos;
  }
  if (!parse_quoted(query, pos, second)) return false;
  while (pos < query.size() &&
         is_ascii_space(static_cast<unsigned char>(query[pos]))) {
    ++pos;
  }
  if (pos + 1 != query.size() || query[pos] != ')') return false;
  return true;
}

ErrorCode count_exact(std::string_view haystack, std::string_view needle,
                      Exec& exec, uint64_t& count) {
  count = 0;
  if (needle.empty()) return ErrorCode::Ok;
  size_t pos = 0;
  while (pos + needle.size() <= haystack.size()) {
    if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
    const size_t found = haystack.find(needle, pos);
    if (found == std::string_view::npos) break;
    ++count;
    pos = found + needle.size();
  }
  return ErrorCode::Ok;
}

ErrorCode count_exact_ci(std::string_view haystack, std::string_view needle,
                         Exec& exec, uint64_t& count) {
  count = 0;
  if (needle.empty()) return ErrorCode::Ok;
  size_t pos = 0;
  while (pos + needle.size() <= haystack.size()) {
    if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
    bool matched = false;
    for (size_t i = pos; i + needle.size() <= haystack.size(); ++i) {
      if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
      size_t j = 0;
      while (j < needle.size() &&
             ascii_lower(static_cast<unsigned char>(haystack[i + j])) ==
                 ascii_lower(static_cast<unsigned char>(needle[j]))) {
        ++j;
      }
      if (j == needle.size()) {
        ++count;
        pos = i + needle.size();
        matched = true;
        break;
      }
    }
    if (!matched) break;
  }
  return ErrorCode::Ok;
}

bool word_boundary_ok(std::string_view hay, size_t begin, size_t end) {
  const bool left =
      begin == 0 ||
      !is_ascii_word_byte(static_cast<unsigned char>(hay[begin - 1]));
  const bool right =
      end == hay.size() ||
      !is_ascii_word_byte(static_cast<unsigned char>(hay[end]));
  return left && right;
}

ErrorCode count_word_impl(std::string_view haystack,
                          std::string_view needle, bool case_insensitive,
                          Exec& exec, uint64_t& count) {
  count = 0;
  if (needle.empty()) return ErrorCode::Ok;
  size_t pos = 0;
  while (pos + needle.size() <= haystack.size()) {
    if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
    bool found = false;
    for (size_t i = pos; i + needle.size() <= haystack.size(); ++i) {
      if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
      if (!word_boundary_ok(haystack, i, i + needle.size())) continue;
      size_t j = 0;
      while (j < needle.size()) {
        const unsigned char a =
            static_cast<unsigned char>(haystack[i + j]);
        const unsigned char b = static_cast<unsigned char>(needle[j]);
        if (case_insensitive ? ascii_lower(a) != ascii_lower(b) : a != b) break;
        ++j;
      }
      if (j == needle.size()) {
        ++count;
        pos = i + needle.size();
        found = true;
        break;
      }
    }
    if (!found) break;
  }
  return ErrorCode::Ok;
}

void split_line_records(std::string_view payload, bool keep_trailing_empty,
                        std::vector<std::string_view>& lines,
                        bool& trailing_newline) {
  lines.clear();
  trailing_newline =
      !payload.empty() && payload.back() == '\n' && !keep_trailing_empty;
  const size_t end = trailing_newline ? payload.size() - 1 : payload.size();
  if (payload.empty()) return;
  size_t start = 0;
  while (start <= end) {
    const size_t nl = payload.find('\n', start);
    if (nl == std::string_view::npos || nl > end) {
      lines.push_back(payload.substr(start, end - start));
      break;
    }
    lines.push_back(payload.substr(start, nl - start));
    if (nl == end) break;
    start = nl + 1;
  }
}

void merge_sort_lines(std::vector<std::string_view>& lines,
                      std::vector<std::string_view>& scratch, size_t begin,
                      size_t end, Exec& exec, ErrorCode& error) {
  if (error != ErrorCode::Ok || end - begin <= 1) return;
  const size_t mid = begin + (end - begin) / 2;
  merge_sort_lines(lines, scratch, begin, mid, exec, error);
  merge_sort_lines(lines, scratch, mid, end, exec, error);
  if (error != ErrorCode::Ok) return;
  size_t left = begin;
  size_t right = mid;
  size_t out = begin;
  while (left < mid || right < end) {
    if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) {
      error = e;
      return;
    }
    if (left < mid && (right >= end || lines[left] <= lines[right])) {
      scratch[out++] = lines[left++];
    } else {
      scratch[out++] = lines[right++];
    }
  }
  for (size_t i = begin; i < end; ++i) lines[i] = scratch[i];
}

ErrorCode sort_lines_impl(std::vector<std::string_view>& lines, Exec& exec) {
  if (lines.size() < 2) return ErrorCode::Ok;
  std::vector<std::string_view> scratch(lines.size());
  ErrorCode error = ErrorCode::Ok;
  merge_sort_lines(lines, scratch, 0, lines.size(), exec, error);
  return error;
}

ErrorCode join_lines(std::vector<std::string_view>& lines, bool trailing_newline,
                     std::string& out) {
  out.clear();
  for (size_t i = 0; i < lines.size(); ++i) {
    if (i != 0) out.push_back('\n');
    out.append(lines[i]);
  }
  if (trailing_newline) out.push_back('\n');
  return ErrorCode::Ok;
}

void base64_encode_into(std::string_view input, Exec& exec, std::string& out) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  out.clear();
  size_t i = 0;
  while (i + 3 <= input.size()) {
    if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return;
    const uint32_t v =
        (static_cast<uint32_t>(static_cast<unsigned char>(input[i])) << 16) |
        (static_cast<uint32_t>(static_cast<unsigned char>(input[i + 1])) << 8) |
        static_cast<uint32_t>(static_cast<unsigned char>(input[i + 2]));
    out.push_back(kAlphabet[(v >> 18) & 63]);
    out.push_back(kAlphabet[(v >> 12) & 63]);
    out.push_back(kAlphabet[(v >> 6) & 63]);
    out.push_back(kAlphabet[v & 63]);
    i += 3;
  }
  const size_t remaining = input.size() - i;
  if (remaining == 1) {
    const uint32_t v =
        static_cast<uint32_t>(static_cast<unsigned char>(input[i])) << 16;
    out.push_back(kAlphabet[(v >> 18) & 63]);
    out.push_back(kAlphabet[(v >> 12) & 63]);
    out.append("==");
  } else if (remaining == 2) {
    const uint32_t v =
        (static_cast<uint32_t>(static_cast<unsigned char>(input[i])) << 16) |
        (static_cast<uint32_t>(static_cast<unsigned char>(input[i + 1])) << 8);
    out.push_back(kAlphabet[(v >> 18) & 63]);
    out.push_back(kAlphabet[(v >> 12) & 63]);
    out.push_back(kAlphabet[(v >> 6) & 63]);
    out.push_back('=');
  }
}

ErrorCode base64_decode(std::string_view input, Exec& exec, std::string& out) {
  if (input.size() % 4 != 0) return ErrorCode::InvalidQuery;
  auto decode_char = [](unsigned char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  out.clear();
  const size_t groups = input.size() / 4;
  for (size_t g = 0; g < groups; ++g) {
    if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
    const size_t base = g * 4;
    int v[4];
    for (int i = 0; i < 4; ++i) {
      const unsigned char c = static_cast<unsigned char>(input[base +
                                                             static_cast<size_t>(i)]);
      if (c == '=') {
        v[i] = -2;
      } else {
        v[i] = decode_char(c);
        if (v[i] < 0) return ErrorCode::InvalidQuery;
      }
    }
    const bool last = g + 1 == groups;
    if ((v[0] == -2 || v[1] == -2) || (v[2] == -2 && v[3] != -2) ||
        ((v[2] == -2 || v[3] == -2) && !last)) {
      return ErrorCode::InvalidQuery;
    }
    if (v[2] == -2) {
      if ((v[1] & 0x0F) != 0) return ErrorCode::InvalidQuery;
      out.push_back(static_cast<char>((v[0] << 2) | (v[1] >> 4)));
    } else if (v[3] == -2) {
      if ((v[2] & 0x03) != 0) return ErrorCode::InvalidQuery;
      out.push_back(static_cast<char>((v[0] << 2) | (v[1] >> 4)));
      out.push_back(static_cast<char>(((v[1] & 0x0F) << 4) | (v[2] >> 2)));
    } else {
      out.push_back(static_cast<char>((v[0] << 2) | (v[1] >> 4)));
      out.push_back(static_cast<char>(((v[1] & 0x0F) << 4) | (v[2] >> 2)));
      out.push_back(static_cast<char>(((v[2] & 0x03) << 6) | v[3]));
    }
  }
  return ErrorCode::Ok;
}

ErrorCode hex_encode(std::string_view input, Exec& exec, std::string& out) {
  static constexpr char kHex[] = "0123456789abcdef";
  out.clear();
  for (size_t i = 0; i < input.size(); ++i) {
    if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
    const unsigned char c = static_cast<unsigned char>(input[i]);
    out.push_back(kHex[c >> 4]);
    out.push_back(kHex[c & 0x0F]);
  }
  return ErrorCode::Ok;
}

ErrorCode hex_decode(std::string_view input, Exec& exec, std::string& out) {
  if (input.size() % 2 != 0) return ErrorCode::InvalidQuery;
  out.clear();
  for (size_t i = 0; i < input.size(); i += 2) {
    if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
    unsigned hi = 0;
    unsigned lo = 0;
    if (!decode_hex_digit(static_cast<unsigned char>(input[i]), hi) ||
        !decode_hex_digit(static_cast<unsigned char>(input[i + 1]), lo)) {
      return ErrorCode::InvalidQuery;
    }
    out.push_back(static_cast<char>((hi << 4) | lo));
  }
  return ErrorCode::Ok;
}

ErrorCode resolve_json_path(const JsonValue& root, std::string_view path,
                            const JsonValue*& out) {
  if (path.empty()) return ErrorCode::InvalidQuery;
  const JsonValue* current = &root;
  size_t start = 0;
  while (start <= path.size()) {
    const size_t dot = path.find('.', start);
    const std::string_view segment =
        (dot == std::string_view::npos) ? path.substr(start)
                                        : path.substr(start, dot - start);
    if (segment.empty()) return ErrorCode::InvalidQuery;
    if (current->kind == JsonValue::Kind::Object) {
      const JsonValue* next = nullptr;
      for (const auto& [key, value] : current->members) {
        if (key == segment) {
          next = &value;
          break;
        }
      }
      if (next == nullptr) return ErrorCode::InvalidQuery;
      current = next;
    } else if (current->kind == JsonValue::Kind::Array) {
      uint64_t index = 0;
      if (!parse_u64_local(segment, index)) return ErrorCode::InvalidQuery;
      if (index >= current->elements.size()) return ErrorCode::InvalidQuery;
      current = &current->elements[static_cast<size_t>(index)];
    } else {
      return ErrorCode::InvalidQuery;
    }
    if (dot == std::string_view::npos) break;
    start = dot + 1;
  }
  out = current;
  return ErrorCode::Ok;
}

ErrorCode command_regex(const std::string& args, std::string_view payload,
                        bool full_match, size_t max_states, Exec& exec,
                        std::string& out) {
  if (args.empty()) return ErrorCode::InvalidQuery;
  RegexProgram program;
  const ErrorCode compiled = regex_compile(args, max_states, program);
  if (compiled != ErrorCode::Ok) return compiled;
  size_t begin = 0;
  size_t end = 0;
  ErrorCode error = ErrorCode::Ok;
  const bool found =
      regex_find(program, payload, full_match, exec, begin, end, error);
  if (error != ErrorCode::Ok) return error;
  if (full_match) {
    out = found ? "MATCH" : "NO_MATCH";
  } else if (found) {
    out.assign(payload.substr(begin, end - begin));
  } else {
    out = "NO_MATCH";
  }
  return ErrorCode::Ok;
}

} // namespace

TextCoprocessor::TextCoprocessor(TextConfig cfg) : cfg_(std::move(cfg)) {}

CoResult TextCoprocessor::execute(const CoRequest& req,
                                  CancelFlag& cancel_flag) {
  if (cancel_flag.load(std::memory_order_relaxed)) {
    return CoResult::fail(ErrorCode::Cancelled);
  }
  if (!req.tag.empty() && req.tag != cfg_.tag) {
    return CoResult::fail(ErrorCode::Denied);
  }
  if (req.query.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
  if (req.query.size() > cfg_.max_input_bytes) {
    return CoResult::fail(ErrorCode::LimitExceeded);
  }
  for (unsigned char c : req.query) {
    if (c == '\0') return CoResult::fail(ErrorCode::InvalidQuery);
  }

  Exec exec;
  exec.cancel = &cancel_flag;
  exec.budget_limited = cfg_.deterministic_budget != 0;
  exec.budget = cfg_.deterministic_budget;
  if (req.deterministic_budget > 0 &&
      (exec.budget == 0 || req.deterministic_budget < exec.budget)) {
    exec.budget_limited = true;
    exec.budget = req.deterministic_budget;
  }
  exec.deadline = Clock::now() + cfg_.timeout;
  exec.has_deadline = true;

  try {
    uint64_t codepoints = 0;
    size_t bad_utf8 = 0;
    ErrorCode utf8_error = ErrorCode::Ok;
    if (!utf8_validate(req.query, codepoints, bad_utf8, &exec, &utf8_error)) {
      if (utf8_error != ErrorCode::Ok) {
        return CoResult::fail(utf8_error);
      }
      return CoResult::fail(ErrorCode::InvalidQuery);
    }

    std::string inline_name;
    std::string inline_first;
    std::string inline_second;
    const size_t lparen = req.query.find('(');
    const size_t first_ws = req.query.find_first_of(" \t");
    const bool inline_candidate =
        req.query.find('\n') == std::string::npos &&
        lparen != std::string::npos &&
        (first_ws == std::string::npos || lparen < first_ws);

    Query query;
    bool inline_used = false;
    std::string effective_payload;
    if (inline_candidate) {
      inline_used = true;
      if (!parse_inline_call(req.query, inline_name, inline_first,
                             inline_second)) {
        return CoResult::fail(ErrorCode::InvalidQuery);
      }
      // The inline form has no payload; the haystack is the first argument.
      if (const ErrorCode e = split_query(inline_name, query);
          e != ErrorCode::Ok) {
        return CoResult::fail(e);
      }
      effective_payload = inline_first;
      query.args = inline_second;
    } else {
      const ErrorCode e = split_query(req.query, query);
      if (e != ErrorCode::Ok) return CoResult::fail(e);
      effective_payload = query.payload;
    }

    std::string out;
    ErrorCode result = ErrorCode::Ok;

    if (query.op == "stats") {
      if (!query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      TextStats stats;
      result = analyze_text(effective_payload, exec, stats);
      if (result == ErrorCode::Ok) out = stats_line(stats);
    } else if (query.op == "count_words") {
      std::string_view text_to_count =
          effective_payload.empty() ? std::string_view(query.args)
                                    : std::string_view(effective_payload);
      TextStats stats;
      result = analyze_text(text_to_count, exec, stats);
      if (result == ErrorCode::Ok) out = std::to_string(stats.words);
    } else if (query.op == "count_char") {
      std::string_view needle = query.args;
      std::string_view haystack = effective_payload;
      if (haystack.empty()) {
        const size_t bar = needle.find('|');
        if (bar == std::string_view::npos) {
          return CoResult::fail(ErrorCode::InvalidQuery);
        }
        haystack = trim_ascii_view(needle.substr(bar + 1));
        needle = trim_ascii_view(needle.substr(0, bar));
      }
      if (needle.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      uint64_t n = 0;
      result = count_exact(haystack, needle, exec, n);
      if (result == ErrorCode::Ok) out = std::to_string(n);
    } else if (query.op == "count" || query.op == "count_ci" ||
               query.op == "count_word" || query.op == "count_word_ci") {
      if (query.args.empty() && !inline_used) {
        return CoResult::fail(ErrorCode::InvalidQuery);
      }
      const bool ci = query.op == "count_ci" || query.op == "count_word_ci";
      const bool word =
          query.op == "count_word" || query.op == "count_word_ci";
      uint64_t n = 0;
      if (word) {
        result = count_word_impl(effective_payload, query.args, ci, exec, n);
      } else if (ci) {
        result = count_exact_ci(effective_payload, query.args, exec, n);
      } else {
        result = count_exact(effective_payload, query.args, exec, n);
      }
      if (result == ErrorCode::Ok) out = std::to_string(n);
    } else if (query.op == "check") {
      if (query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      CheckSpec spec;
      result = parse_check_spec(query.args, exec, spec);
      if (result == ErrorCode::Ok) {
        if (spec.items.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
        result = run_check(spec, effective_payload, cfg_.max_json_depth, exec,
                           out);
      }
    } else if (query.op == "json_validate") {
      if (!query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      JsonValue value;
      const JsonError err =
          json_parse(effective_payload, cfg_.max_json_depth, exec, value);
      if (err.code != ErrorCode::Ok) return CoResult::fail(err.code);
      if (err.ok) {
        out = "VALID";
      } else {
        out = "INVALID at byte " + std::to_string(err.byte) + ": " + err.reason;
      }
    } else if (query.op == "json_keys") {
      if (!query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      JsonValue value;
      const JsonError err =
          json_parse(effective_payload, cfg_.max_json_depth, exec, value);
      if (err.code != ErrorCode::Ok) return CoResult::fail(err.code);
      if (!err.ok || value.kind != JsonValue::Kind::Object) {
        return CoResult::fail(ErrorCode::InvalidQuery);
      }
      out.clear();
      for (size_t i = 0; i < value.members.size(); ++i) {
        if (i != 0) out.push_back(',');
        out.append(value.members[i].first);
      }
    } else if (query.op == "json_get") {
      if (query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      JsonValue value;
      const JsonError err =
          json_parse(effective_payload, cfg_.max_json_depth, exec, value);
      if (err.code != ErrorCode::Ok) return CoResult::fail(err.code);
      if (!err.ok) return CoResult::fail(ErrorCode::InvalidQuery);
      const JsonValue* found = nullptr;
      result = resolve_json_path(value, query.args, found);
      if (result == ErrorCode::Ok) out = json_serialize(*found);
    } else if (query.op == "regex_match" || query.op == "regex_find") {
      if (query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      result = command_regex(query.args, effective_payload,
                             query.op == "regex_match", cfg_.max_regex_states,
                             exec, out);
    } else if (query.op == "sort_lines" || query.op == "unique_lines") {
      if (!query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      bool trailing = false;
      std::vector<std::string_view> lines;
      split_line_records(effective_payload, false, lines, trailing);
      if (query.op == "sort_lines") {
        result = sort_lines_impl(lines, exec);
        if (result != ErrorCode::Ok) return CoResult::fail(result);
      } else {
        std::set<std::string_view> seen;
        std::vector<std::string_view> unique;
        unique.reserve(lines.size());
        for (std::string_view line : lines) {
          if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) {
            return CoResult::fail(e);
          }
          if (seen.insert(line).second) unique.push_back(line);
        }
        lines = std::move(unique);
      }
      result = join_lines(lines, trailing, out);
    } else if (query.op == "reverse") {
      if (!query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      std::vector<uint32_t> cps;
      for (size_t i = 0; i < effective_payload.size();) {
        if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) {
          return CoResult::fail(e);
        }
        uint32_t cp = 0;
        const size_t n = utf8_decode(effective_payload, i, cp);
        if (n == 0) return CoResult::fail(ErrorCode::InvalidQuery);
        cps.push_back(cp);
        i += n;
      }
      out.clear();
      for (auto it = cps.rbegin(); it != cps.rend(); ++it) utf8_append(out, *it);
    } else if (query.op == "upper" || query.op == "lower") {
      if (!query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      out.assign(effective_payload);
      for (size_t i = 0; i < out.size(); ++i) {
        if ((i & 0x3FFu) == 0) {
          if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) {
            return CoResult::fail(e);
          }
        }
        unsigned char c = static_cast<unsigned char>(out[i]);
        if (query.op == "upper") {
          if (c >= 'a' && c <= 'z') c = static_cast<unsigned char>(c - 32);
        } else {
          if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c + 32);
        }
        out[i] = static_cast<char>(c);
      }
    } else if (query.op == "trim") {
      if (!query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      out.assign(trim_ascii_view(effective_payload));
    } else if (query.op == "b64_encode") {
      if (!query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      base64_encode_into(effective_payload, exec, out);
      if (exec.cancelled()) return CoResult::fail(ErrorCode::Cancelled);
      if (exec.past_deadline() || exec.budget_exhausted) {
        return CoResult::fail(ErrorCode::Timeout);
      }
    } else if (query.op == "b64_decode") {
      if (!query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      result = base64_decode(effective_payload, exec, out);
    } else if (query.op == "hex_encode") {
      if (!query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      result = hex_encode(effective_payload, exec, out);
    } else if (query.op == "hex_decode") {
      if (!query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      result = hex_decode(effective_payload, exec, out);
    } else if (query.op == "escape_json") {
      if (!query.args.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
      out.clear();
      result = json_escape_into_checked(out, effective_payload, exec);
    } else {
      return CoResult::fail(ErrorCode::InvalidQuery);
    }

    if (result != ErrorCode::Ok) return CoResult::fail(result);
    if (out.size() > cfg_.max_output_bytes) {
      return CoResult::fail(ErrorCode::LimitExceeded);
    }
    if (cancel_flag.load(std::memory_order_relaxed)) {
      return CoResult::fail(ErrorCode::Cancelled);
    }
    if (exec.past_deadline()) return CoResult::fail(ErrorCode::Timeout);
    return CoResult::ok(std::move(out));
  } catch (const std::bad_alloc&) {
    return CoResult::fail(ErrorCode::LimitExceeded);
  } catch (...) {
    return CoResult::fail(ErrorCode::Internal);
  }
}

} // namespace coproc