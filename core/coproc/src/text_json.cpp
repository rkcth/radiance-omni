// coproc_proto — strict bounded JSON parser for the <text> co-processor.
// SPDX-License-Identifier: Apache-2.0
#include "text_json.hpp"

namespace coproc {
namespace text_detail {
namespace {

JsonError fail_at(size_t byte, std::string reason) {
  JsonError e;
  e.ok = false;
  e.byte = byte;
  e.reason = std::move(reason);
  return e;
}

JsonError fail_exec(size_t byte, ErrorCode code) {
  JsonError e;
  e.ok = false;
  e.code = code;
  e.byte = byte;
  e.reason = code == ErrorCode::Cancelled ? "cancelled" : "budget exceeded";
  return e;
}

bool is_json_space(unsigned char c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

int hex_digit(unsigned char c) noexcept {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

class Parser {
public:
  Parser(std::string_view input, size_t max_depth, Exec& exec)
      : in_(input), max_depth_(max_depth == 0 ? 1 : max_depth), exec_(exec) {}

  JsonError run(JsonValue& out) {
    JsonError err = value(0, out);
    if (!err.ok) return err;
    skip_ws();
    if (pos_ != in_.size()) return fail_at(pos_, "trailing garbage");
    return {};
  }

private:
  std::string_view in_;
  size_t max_depth_;
  Exec& exec_;
  size_t pos_ = 0;

  void skip_ws() {
    while (pos_ < in_.size() &&
           is_json_space(static_cast<unsigned char>(in_[pos_]))) {
      ++pos_;
    }
  }

  bool consume_literal(std::string_view lit) {
    if (in_.size() - pos_ < lit.size()) return false;
    if (in_.substr(pos_, lit.size()) != lit) return false;
    pos_ += lit.size();
    return true;
  }

  // Container depth is the number of open arrays/objects, root == 1.
  JsonError value(size_t container_depth, JsonValue& out) {
    if (const ErrorCode e = checkpoint(exec_); e != ErrorCode::Ok) {
      return fail_exec(pos_, e);
    }
    if (pos_ >= in_.size()) return fail_at(pos_, "unexpected end of input");
    const unsigned char c = static_cast<unsigned char>(in_[pos_]);
    switch (c) {
      case 'n':
        if (!consume_literal("null")) return fail_at(pos_, "invalid literal");
        out = JsonValue{};
        return {};
      case 't':
        if (!consume_literal("true")) return fail_at(pos_, "invalid literal");
        out = JsonValue{};
        out.kind = JsonValue::Kind::Bool;
        out.boolean = true;
        return {};
      case 'f':
        if (!consume_literal("false")) return fail_at(pos_, "invalid literal");
        out = JsonValue{};
        out.kind = JsonValue::Kind::Bool;
        out.boolean = false;
        return {};
      case '"': {
        out = JsonValue{};
        out.kind = JsonValue::Kind::String;
        return string(out.text);
      }
      case '[':
        return array(container_depth, out);
      case '{':
        return object(container_depth, out);
      default:
        if (c == '-' || is_ascii_digit(c)) return number(out);
        if (c == ']' || c == '}') {
          return fail_at(pos_, "unexpected closing delimiter");
        }
        return fail_at(pos_, "unexpected character");
    }
  }

  JsonError string(std::string& out) {
    // Caller guarantees in_[pos_] == '"'.
    const size_t open = pos_;
    ++pos_;
    out.clear();
    while (pos_ < in_.size()) {
      if (const ErrorCode e = checkpoint(exec_); e != ErrorCode::Ok) {
        return fail_exec(open, e);
      }
      const unsigned char c = static_cast<unsigned char>(in_[pos_]);
      if (c == '"') {
        ++pos_;
        return {};
      }
      if (c < 0x20) return fail_at(pos_, "unescaped control character");
      if (c == '\\') {
        const size_t esc = pos_;
        ++pos_;
        if (pos_ >= in_.size()) return fail_at(esc, "unterminated escape");
        const char e = in_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t cp = 0;
            const size_t hex_at = pos_;
            if (!hex4(cp)) return fail_at(hex_at, "invalid \\u escape");
            if (cp >= 0xD800 && cp <= 0xDBFF) {
              // A high surrogate must be immediately followed by \uDC00..\uDFFF.
              if (in_.size() - pos_ < 6 || in_[pos_] != '\\' ||
                  in_[pos_ + 1] != 'u') {
                return fail_at(hex_at, "unpaired high surrogate");
              }
              uint32_t low = 0;
              const size_t low_at = pos_ + 2;
              pos_ += 2;
              if (!hex4(low)) return fail_at(low_at, "invalid \\u escape");
              if (low < 0xDC00 || low > 0xDFFF) {
                return fail_at(low_at, "invalid low surrogate");
              }
              cp = 0x10000u + ((cp - 0xD800u) << 10) + (low - 0xDC00u);
            } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
              return fail_at(hex_at, "unpaired low surrogate");
            }
            utf8_append(out, cp);
            break;
          }
          default:
            return fail_at(esc, "invalid escape");
        }
        continue;
      }
      if (c < 0x80) {
        out.push_back(static_cast<char>(c));
        ++pos_;
        continue;
      }
      uint32_t cp = 0;
      const size_t n = utf8_decode(in_, pos_, cp);
      if (n == 0) return fail_at(pos_, "invalid UTF-8");
      out.append(in_, pos_, n);
      pos_ += n;
    }
    return fail_at(open, "unterminated string");
  }

  bool hex4(uint32_t& value) {
    if (in_.size() - pos_ < 4) {
      pos_ = in_.size();
      return false;
    }
    value = 0;
    for (int i = 0; i < 4; ++i) {
      const int d = hex_digit(static_cast<unsigned char>(in_[pos_ + i]));
      if (d < 0) {
        pos_ += static_cast<size_t>(i);
        return false;
      }
      value = (value << 4) | static_cast<uint32_t>(d);
    }
    pos_ += 4;
    return true;
  }

  JsonError number(JsonValue& out) {
    const size_t start = pos_;
    if (in_[pos_] == '-') {
      ++pos_;
      if (pos_ >= in_.size()) return fail_at(start, "invalid number");
    }
    if (in_[pos_] == '0') {
      ++pos_;
      if (pos_ < in_.size() && is_ascii_digit(static_cast<unsigned char>(in_[pos_]))) {
        return fail_at(pos_, "leading zero in number");
      }
    } else if (in_[pos_] >= '1' && in_[pos_] <= '9') {
      while (pos_ < in_.size() &&
             is_ascii_digit(static_cast<unsigned char>(in_[pos_]))) {
        ++pos_;
      }
    } else {
      return fail_at(pos_, "invalid number");
    }
    if (pos_ < in_.size() && in_[pos_] == '.') {
      ++pos_;
      const size_t frac = pos_;
      while (pos_ < in_.size() &&
             is_ascii_digit(static_cast<unsigned char>(in_[pos_]))) {
        ++pos_;
      }
      if (pos_ == frac) return fail_at(pos_, "invalid number fraction");
    }
    if (pos_ < in_.size() && (in_[pos_] == 'e' || in_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < in_.size() && (in_[pos_] == '+' || in_[pos_] == '-')) ++pos_;
      const size_t exp = pos_;
      while (pos_ < in_.size() &&
             is_ascii_digit(static_cast<unsigned char>(in_[pos_]))) {
        ++pos_;
      }
      if (pos_ == exp) return fail_at(pos_, "invalid number exponent");
    }
    out = JsonValue{};
    out.kind = JsonValue::Kind::Number;
    out.text.assign(in_.substr(start, pos_ - start));
    return {};
  }

  JsonError array(size_t container_depth, JsonValue& out) {
    if (container_depth + 1 > max_depth_) {
      return fail_at(pos_, "maximum depth exceeded");
    }
    const size_t open = pos_;
    ++pos_;
    JsonValue arr;
    arr.kind = JsonValue::Kind::Array;
    skip_ws();
    if (pos_ < in_.size() && in_[pos_] == ']') {
      ++pos_;
      out = std::move(arr);
      return {};
    }
    for (;;) {
      skip_ws();
      if (pos_ >= in_.size()) return fail_at(open, "unterminated array");
      JsonValue element;
      JsonError err = value(container_depth + 1, element);
      if (!err.ok) return err;
      arr.elements.push_back(std::move(element));
      skip_ws();
      if (pos_ >= in_.size()) return fail_at(open, "unterminated array");
      if (in_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (in_[pos_] == ']') {
        ++pos_;
        out = std::move(arr);
        return {};
      }
      return fail_at(pos_, "expected ',' or ']'");
    }
  }

  JsonError object(size_t container_depth, JsonValue& out) {
    if (container_depth + 1 > max_depth_) {
      return fail_at(pos_, "maximum depth exceeded");
    }
    const size_t open = pos_;
    ++pos_;
    JsonValue obj;
    obj.kind = JsonValue::Kind::Object;
    skip_ws();
    if (pos_ < in_.size() && in_[pos_] == '}') {
      ++pos_;
      out = std::move(obj);
      return {};
    }
    for (;;) {
      skip_ws();
      if (pos_ >= in_.size()) return fail_at(open, "unterminated object");
      if (in_[pos_] != '"') return fail_at(pos_, "expected string key");
      std::string key;
      JsonError err = string(key);
      if (!err.ok) return err;
      skip_ws();
      if (pos_ >= in_.size() || in_[pos_] != ':') {
        return fail_at(pos_, "expected ':'");
      }
      ++pos_;
      skip_ws();
      JsonValue member;
      err = value(container_depth + 1, member);
      if (!err.ok) return err;
      obj.members.emplace_back(std::move(key), std::move(member));
      skip_ws();
      if (pos_ >= in_.size()) return fail_at(open, "unterminated object");
      if (in_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (in_[pos_] == '}') {
        ++pos_;
        out = std::move(obj);
        return {};
      }
      return fail_at(pos_, "expected ',' or '}'");
    }
  }
};

void serialize_into(std::string& out, const JsonValue& v) {
  switch (v.kind) {
    case JsonValue::Kind::Null:
      out.append("null");
      return;
    case JsonValue::Kind::Bool:
      out.append(v.boolean ? "true" : "false");
      return;
    case JsonValue::Kind::Number:
      out.append(v.text);
      return;
    case JsonValue::Kind::String:
      json_escape_into(out, v.text);
      return;
    case JsonValue::Kind::Array: {
      out.push_back('[');
      for (size_t i = 0; i < v.elements.size(); ++i) {
        if (i != 0) out.push_back(',');
        serialize_into(out, v.elements[i]);
      }
      out.push_back(']');
      return;
    }
    case JsonValue::Kind::Object: {
      out.push_back('{');
      for (size_t i = 0; i < v.members.size(); ++i) {
        if (i != 0) out.push_back(',');
        json_escape_into(out, v.members[i].first);
        out.push_back(':');
        serialize_into(out, v.members[i].second);
      }
      out.push_back('}');
      return;
    }
  }
}

} // namespace

JsonError json_parse(std::string_view input, size_t max_depth, Exec& exec,
                     JsonValue& out) {
  uint64_t codepoints = 0;
  size_t bad = 0;
  ErrorCode error = ErrorCode::Ok;
  if (!utf8_validate(input, codepoints, bad, &exec, &error)) {
    if (error != ErrorCode::Ok) return fail_exec(bad, error);
    return fail_at(bad, "invalid UTF-8");
  }
  Parser parser(input, max_depth, exec);
  return parser.run(out);
}

std::string json_serialize(const JsonValue& value) {
  std::string out;
  serialize_into(out, value);
  return out;
}

void json_escape_into(std::string& out, std::string_view utf8) {
  static constexpr char kHex[] = "0123456789abcdef";
  out.push_back('"');
  for (unsigned char c : utf8) {
    switch (c) {
      case '"': out.append("\\\""); break;
      case '\\': out.append("\\\\"); break;
      case '\b': out.append("\\b"); break;
      case '\f': out.append("\\f"); break;
      case '\n': out.append("\\n"); break;
      case '\r': out.append("\\r"); break;
      case '\t': out.append("\\t"); break;
      default:
        if (c < 0x20) {
          out.append("\\u00");
          out.push_back(kHex[(c >> 4) & 0x0F]);
          out.push_back(kHex[c & 0x0F]);
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out.push_back('"');
}

ErrorCode json_escape_into_checked(std::string& out, std::string_view utf8,
                                   Exec& exec) {
  static constexpr char kHex[] = "0123456789abcdef";
  out.push_back('"');
  size_t i = 0;
  for (unsigned char c : utf8) {
    if ((i++ & 0xFFu) == 0) {
      if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
    }
    switch (c) {
      case '"': out.append("\\\""); break;
      case '\\': out.append("\\\\"); break;
      case '\b': out.append("\\b"); break;
      case '\f': out.append("\\f"); break;
      case '\n': out.append("\\n"); break;
      case '\r': out.append("\\r"); break;
      case '\t': out.append("\\t"); break;
      default:
        if (c < 0x20) {
          out.append("\\u00");
          out.push_back(kHex[(c >> 4) & 0x0F]);
          out.push_back(kHex[c & 0x0F]);
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out.push_back('"');
  return ErrorCode::Ok;
}

bool is_json_number(std::string_view s) noexcept {
  size_t i = 0;
  const size_t n = s.size();
  if (i < n && s[i] == '-') ++i;
  if (i >= n) return false;
  if (s[i] == '0') {
    ++i;
    if (i < n && is_ascii_digit(static_cast<unsigned char>(s[i]))) return false;
  } else if (s[i] >= '1' && s[i] <= '9') {
    while (i < n && is_ascii_digit(static_cast<unsigned char>(s[i]))) ++i;
  } else {
    return false;
  }
  if (i < n && s[i] == '.') {
    ++i;
    const size_t frac = i;
    while (i < n && is_ascii_digit(static_cast<unsigned char>(s[i]))) ++i;
    if (i == frac) return false;
  }
  if (i < n && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
    const size_t exp = i;
    while (i < n && is_ascii_digit(static_cast<unsigned char>(s[i]))) ++i;
    if (i == exp) return false;
  }
  return i == n;
}

} // namespace text_detail
} // namespace coproc