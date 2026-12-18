// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — Co-Processor #7: <lua> air-gapped pure sandboxed Lua 5.4.7 VM.
// SPDX-License-Identifier: Apache-2.0
#include <coproc/lua_coproc.hpp>

extern "C" {
#include <lauxlib.h>
#include <lua.h>
#include <lualib.h>
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>

namespace coproc {
namespace {

constexpr int kHookStride = 1000;
constexpr char kCtxRegKey = 0;

struct SandboxCtx {
  size_t mem_used = 0;
  size_t mem_limit = 4 * 1024 * 1024;
  bool mem_exceeded = false;

  uint64_t ops_used = 0;
  uint64_t ops_limit = 2'000'000;
  Clock::time_point deadline{};
  bool has_deadline = false;
  CancelFlag* cancel = nullptr;
  ErrorCode abort_code = ErrorCode::Ok;

  size_t max_output_bytes = 8192;
  std::string print_buf;
  bool out_exceeded = false;
};

void* sandbox_alloc(void* ud, void* ptr, size_t osize, size_t nsize) {
  auto* ctx = static_cast<SandboxCtx*>(ud);
  const size_t old_bytes = (ptr != nullptr) ? osize : 0u;
  if (nsize == 0u) {
    if (ptr != nullptr) {
      if (ctx->mem_used >= old_bytes) ctx->mem_used -= old_bytes;
      else ctx->mem_used = 0;
      std::free(ptr);
    }
    return nullptr;
  }
  if (nsize > old_bytes) {
    const size_t delta = nsize - old_bytes;
    if (delta > ctx->mem_limit || ctx->mem_used > ctx->mem_limit - delta) {
      ctx->mem_exceeded = true;
      return nullptr;
    }
  }
  void* np = std::realloc(ptr, nsize);
  if (!np) {
    ctx->mem_exceeded = true;
    return nullptr;
  }
  if (nsize >= old_bytes) ctx->mem_used += (nsize - old_bytes);
  else if (ctx->mem_used >= (old_bytes - nsize)) ctx->mem_used -= (old_bytes - nsize);
  else ctx->mem_used = 0;
  return np;
}

SandboxCtx* get_ctx(lua_State* L) {
  lua_rawgetp(L, LUA_REGISTRYINDEX, &kCtxRegKey);
  auto* ctx = static_cast<SandboxCtx*>(lua_touserdata(L, -1));
  lua_pop(L, 1);
  return ctx;
}

void sandbox_hook(lua_State* L, lua_Debug* /*ar*/) {
  SandboxCtx* ctx = get_ctx(L);
  if (!ctx) return;

  if (ctx->abort_code != ErrorCode::Ok) {
    // Re-raise immediately so pcall() inside user code cannot swallow abort!
    luaL_error(L, "sandbox aborted");
    return;
  }

  ctx->ops_used += kHookStride;
  if (ctx->cancel && ctx->cancel->load(std::memory_order_relaxed)) {
    ctx->abort_code = ErrorCode::Cancelled;
  } else if (ctx->ops_limit > 0 && ctx->ops_used > ctx->ops_limit) {
    ctx->abort_code = ErrorCode::Timeout;
  } else if (ctx->has_deadline && Clock::now() >= ctx->deadline) {
    ctx->abort_code = ErrorCode::Timeout;
  } else if (ctx->mem_exceeded || ctx->out_exceeded) {
    ctx->abort_code = ErrorCode::LimitExceeded;
  }

  if (ctx->abort_code != ErrorCode::Ok) {
    // Tighten hook to every single instruction so nested pcall cannot escape
    lua_sethook(L, sandbox_hook, LUA_MASKCOUNT, 1);
    luaL_error(L, "sandbox limit");
  }
}

void format_lua_val(lua_State* L, int idx, std::string& out, size_t max_bytes,
                    int depth, std::unordered_set<const void*>& seen) {
  if (out.size() >= max_bytes) return;
  const int aidx = lua_absindex(L, idx);
  const int ty = lua_type(L, aidx);
  switch (ty) {
    case LUA_TNIL:
      out.append("nil");
      return;
    case LUA_TBOOLEAN:
      out.append(lua_toboolean(L, aidx) ? "true" : "false");
      return;
    case LUA_TNUMBER: {
      if (lua_isinteger(L, aidx)) {
        out.append(std::to_string(static_cast<long long>(lua_tointeger(L, aidx))));
      } else {
        size_t len = 0;
        lua_pushvalue(L, aidx);
        const char* s = lua_tolstring(L, -1, &len);
        if (s) out.append(s, std::min(len, max_bytes - out.size()));
        lua_pop(L, 1);
      }
      return;
    }
    case LUA_TSTRING: {
      size_t len = 0;
      const char* s = lua_tolstring(L, aidx, &len);
      if (s) out.append(s, std::min(len, max_bytes - out.size()));
      return;
    }
    case LUA_TTABLE: {
      if (depth >= 4) {
        out.append("{...}");
        return;
      }
      const void* ptr = lua_topointer(L, aidx);
      if (!seen.insert(ptr).second) {
        out.append("{<cycle>}");
        return;
      }
      out.push_back('{');
      // Check if pure 1..N sequence
      const lua_Integer n = luaL_len(L, aidx);
      size_t total_keys = 0;
      bool is_seq = true;
      lua_pushnil(L);
      while (lua_next(L, aidx) != 0) {
        ++total_keys;
        if (!lua_isinteger(L, -2)) {
          is_seq = false;
        } else {
          lua_Integer k = lua_tointeger(L, -2);
          if (k < 1 || k > n) is_seq = false;
        }
        lua_pop(L, 1);
        if (total_keys > 64) break;
      }
      if (is_seq && n > 0 && static_cast<size_t>(n) == total_keys) {
        const lua_Integer show = std::min<lua_Integer>(n, 64);
        for (lua_Integer i = 1; i <= show && out.size() < max_bytes; ++i) {
          if (i > 1) out.append(", ");
          lua_rawgeti(L, aidx, i);
          format_lua_val(L, -1, out, max_bytes, depth + 1, seen);
          lua_pop(L, 1);
        }
        if (n > show && out.size() + 5 < max_bytes) out.append(", ...");
      } else {
        size_t shown = 0;
        lua_pushnil(L);
        while (lua_next(L, aidx) != 0) {
          if (shown >= 32 || out.size() + 6 >= max_bytes) {
            out.append(", ...");
            lua_pop(L, 2);
            break;
          }
          if (shown > 0) out.append(", ");
          format_lua_val(L, -2, out, max_bytes, depth + 1, seen);
          out.push_back('=');
          format_lua_val(L, -1, out, max_bytes, depth + 1, seen);
          lua_pop(L, 1);
          ++shown;
        }
      }
      if (out.size() < max_bytes) out.push_back('}');
      seen.erase(ptr);
      return;
    }
    case LUA_TUSERDATA: {
      if (luaL_callmeta(L, aidx, "__tostring")) {
        size_t len = 0;
        const char* s = lua_tolstring(L, -1, &len);
        if (s) out.append(s, std::min(len, max_bytes - out.size()));
        lua_pop(L, 1);
        return;
      }
      out.append(lua_typename(L, ty));
      return;
    }
    default:
      out.append(lua_typename(L, ty));
      return;
  }
}

int sandbox_print(lua_State* L) {
  SandboxCtx* ctx = get_ctx(L);
  if (!ctx) return 0;
  const int n = lua_gettop(L);
  for (int i = 1; i <= n; ++i) {
    if (i > 1) {
      if (ctx->print_buf.size() + 1 > ctx->max_output_bytes) {
        ctx->out_exceeded = true;
        ctx->abort_code = ErrorCode::LimitExceeded;
        return luaL_error(L, "output limit exceeded");
      }
      ctx->print_buf.push_back('\t');
    }
    std::unordered_set<const void*> seen;
    std::string piece;
    format_lua_val(L, i, piece, ctx->max_output_bytes + 1, 0, seen);
    if (ctx->print_buf.size() + piece.size() > ctx->max_output_bytes) {
      ctx->out_exceeded = true;
      ctx->abort_code = ErrorCode::LimitExceeded;
      return luaL_error(L, "output limit exceeded");
    }
    ctx->print_buf.append(piece);
  }
  if (ctx->print_buf.size() + 1 > ctx->max_output_bytes) {
    ctx->out_exceeded = true;
    ctx->abort_code = ErrorCode::LimitExceeded;
    return luaL_error(L, "output limit exceeded");
  }
  ctx->print_buf.push_back('\n');
  return 0;
}

std::string_view trim_sv(std::string_view s) noexcept {
  size_t b = 0, e = s.size();
  while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
  return s.substr(b, e - b);
}

__extension__ using i128 = __int128;
__extension__ using u128 = unsigned __int128;

int64_t i64_gcd(int64_t a, int64_t b) noexcept {
  uint64_t ua = (a < 0) ? (0ull - static_cast<uint64_t>(a)) : static_cast<uint64_t>(a);
  uint64_t ub = (b < 0) ? (0ull - static_cast<uint64_t>(b)) : static_cast<uint64_t>(b);
  while (ub != 0ull) {
    uint64_t t = ua % ub;
    ua = ub;
    ub = t;
  }
  return static_cast<int64_t>(ua);
}

int64_t i64_modpow(int64_t base, int64_t exp, int64_t mod) noexcept {
  if (mod <= 0) return 0;
  if (mod == 1) return 0;
  i128 m = static_cast<i128>(mod);
  i128 b = static_cast<i128>(base) % m;
  if (b < 0) b += m;
  i128 res = 1;
  uint64_t e = static_cast<uint64_t>(exp);
  while (e > 0ull) {
    if (e & 1ull) res = (res * b) % m;
    b = (b * b) % m;
    e >>= 1u;
  }
  return static_cast<int64_t>(res);
}

int lua_helper_modpow(lua_State* L) {
  const lua_Integer base = luaL_checkinteger(L, 1);
  const lua_Integer exp  = luaL_checkinteger(L, 2);
  const lua_Integer mod  = luaL_checkinteger(L, 3);
  if (exp < 0) return luaL_error(L, "modpow requires non-negative exponent");
  if (mod <= 0) return luaL_error(L, "modpow requires positive modulus");
  lua_pushinteger(L, static_cast<lua_Integer>(i64_modpow(base, exp, mod)));
  return 1;
}

int lua_helper_pow(lua_State* L) {
  if (lua_gettop(L) >= 3 && !lua_isnil(L, 3)) {
    return lua_helper_modpow(L);
  }
  if (lua_isinteger(L, 1) && lua_isinteger(L, 2)) {
    const lua_Integer a = lua_tointeger(L, 1);
    const lua_Integer b = lua_tointeger(L, 2);
    if (b >= 0) {
      i128 res = 1;
      i128 cur = static_cast<i128>(a);
      uint64_t e = static_cast<uint64_t>(b);
      bool ok = true;
      constexpr i128 kMax = static_cast<i128>(std::numeric_limits<int64_t>::max());
      constexpr i128 kMin = static_cast<i128>(std::numeric_limits<int64_t>::min());
      while (e > 0ull) {
        if (e & 1ull) {
          res *= cur;
          if (res > kMax || res < kMin) { ok = false; break; }
        }
        e >>= 1u;
        if (e > 0ull) {
          cur *= cur;
          if (cur > kMax || cur < kMin) { ok = false; break; }
        }
      }
      if (ok) {
        lua_pushinteger(L, static_cast<lua_Integer>(res));
        return 1;
      }
    }
  }
  const lua_Number x = luaL_checknumber(L, 1);
  const lua_Number y = luaL_checknumber(L, 2);
  lua_pushnumber(L, std::pow(static_cast<double>(x), static_cast<double>(y)));
  return 1;
}

int lua_helper_gcd(lua_State* L) {
  const lua_Integer a = luaL_checkinteger(L, 1);
  const lua_Integer b = luaL_checkinteger(L, 2);
  lua_pushinteger(L, static_cast<lua_Integer>(i64_gcd(a, b)));
  return 1;
}

int lua_helper_lcm(lua_State* L) {
  const lua_Integer a = luaL_checkinteger(L, 1);
  const lua_Integer b = luaL_checkinteger(L, 2);
  if (a == 0 || b == 0) {
    lua_pushinteger(L, 0);
    return 1;
  }
  const int64_t g = i64_gcd(a, b);
  i128 ua = (a < 0) ? -static_cast<i128>(a) : static_cast<i128>(a);
  i128 ub = (b < 0) ? -static_cast<i128>(b) : static_cast<i128>(b);
  i128 val = (ua / g) * ub;
  if (val <= static_cast<i128>(std::numeric_limits<int64_t>::max())) {
    lua_pushinteger(L, static_cast<lua_Integer>(val));
  } else {
    lua_pushnumber(L, static_cast<lua_Number>(val));
  }
  return 1;
}

int lua_helper_choose(lua_State* L) {
  const lua_Integer n = luaL_checkinteger(L, 1);
  lua_Integer k = luaL_checkinteger(L, 2);
  if (n < 0 || k < 0 || k > n) {
    lua_pushinteger(L, 0);
    return 1;
  }
  if (k > n - k) k = n - k;
  if (k > 1000000) return luaL_error(L, "choose(n, k) k too large");
  i128 acc = 1;
  bool overflow = false;
  constexpr i128 kMax = static_cast<i128>(std::numeric_limits<int64_t>::max());
  for (lua_Integer i = 1; i <= k; ++i) {
    i128 num = static_cast<i128>(n - k + i);
    i128 g = static_cast<i128>(i64_gcd(static_cast<int64_t>(acc % i), static_cast<int64_t>(i)));
    i128 a1 = acc / g;
    i128 d1 = static_cast<i128>(i) / g;
    i128 next = a1 * (num / d1);
    if (next > kMax || next < 0) { overflow = true; break; }
    acc = next;
  }
  if (!overflow) {
    lua_pushinteger(L, static_cast<lua_Integer>(acc));
  } else {
    double dacc = 1.0;
    for (lua_Integer i = 1; i <= k; ++i) dacc = dacc * static_cast<double>(n - k + i) / static_cast<double>(i);
    lua_pushnumber(L, dacc);
  }
  return 1;
}

int lua_helper_factorial(lua_State* L) {
  const lua_Integer n = luaL_checkinteger(L, 1);
  if (n < 0) return luaL_error(L, "factorial requires n >= 0");
  if (n <= 20) {
    int64_t r = 1;
    for (lua_Integer i = 2; i <= n; ++i) r *= static_cast<int64_t>(i);
    lua_pushinteger(L, static_cast<lua_Integer>(r));
  } else {
    double r = 1.0;
    for (lua_Integer i = 2; i <= n && i <= 171; ++i) r *= static_cast<double>(i);
    lua_pushnumber(L, r);
  }
  return 1;
}

int lua_helper_isprime(lua_State* L) {
  const lua_Integer n = luaL_checkinteger(L, 1);
  if (n < 2) { lua_pushboolean(L, 0); return 1; }
  if (n == 2 || n == 3) { lua_pushboolean(L, 1); return 1; }
  if ((n & 1) == 0 || n % 3 == 0) { lua_pushboolean(L, 0); return 1; }
  // Deterministic Miller-Rabin for all signed 64-bit integers
  uint64_t un = static_cast<uint64_t>(n);
  uint64_t d = un - 1;
  int s = 0;
  while ((d & 1ull) == 0ull) { d >>= 1u; ++s; }
  static constexpr uint64_t kBases[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
  for (uint64_t a : kBases) {
    if (a >= un) break;
    i128 x = static_cast<i128>(i64_modpow(static_cast<int64_t>(a), static_cast<int64_t>(d), n));
    if (x == 1 || x == static_cast<i128>(un - 1)) continue;
    bool comp = true;
    for (int r = 1; r < s; ++r) {
      x = (x * x) % static_cast<i128>(un);
      if (x == static_cast<i128>(un - 1)) { comp = false; break; }
    }
    if (comp) { lua_pushboolean(L, 0); return 1; }
  }
  lua_pushboolean(L, 1);
  return 1;
}

/* ================================================================ i128 userdata */
constexpr const char* kI128Meta = "rad.i128";

std::string i128_to_string(i128 v) {
  if (v == 0) return "0";
  const bool neg = v < 0;
  u128 u = neg ? (static_cast<u128>(-(v + 1)) + 1u)
                            : static_cast<u128>(v);
  std::string s;
  while (u > 0) {
    s.push_back(static_cast<char>('0' + static_cast<int>(u % 10u)));
    u /= 10u;
  }
  if (neg) s.push_back('-');
  std::reverse(s.begin(), s.end());
  return s;
}

bool parse_i128_str(std::string_view sv, i128& out) noexcept {
  sv = trim_sv(sv);
  if (sv.empty()) return false;
  bool neg = false;
  if (sv.front() == '-') { neg = true; sv.remove_prefix(1); }
  else if (sv.front() == '+') { sv.remove_prefix(1); }
  if (sv.empty()) return false;
  int base = 10;
  if (sv.size() > 2 && sv[0] == '0' && (sv[1] == 'x' || sv[1] == 'X')) {
    base = 16; sv.remove_prefix(2);
  } else if (sv.size() > 2 && sv[0] == '0' && (sv[1] == 'b' || sv[1] == 'B')) {
    base = 2; sv.remove_prefix(2);
  }
  if (sv.empty()) return false;
  u128 acc = 0;
  const u128 max_pos = (static_cast<u128>(1) << 127) - 1u;
  const u128 max_neg = (static_cast<u128>(1) << 127);
  const u128 lim = neg ? max_neg : max_pos;
  for (char c : sv) {
    if (c == '_') continue;
    int d = -1;
    if (c >= '0' && c <= '9') d = c - '0';
    else if (c >= 'a' && c <= 'f') d = 10 + (c - 'a');
    else if (c >= 'A' && c <= 'F') d = 10 + (c - 'A');
    if (d < 0 || d >= base) return false;
    if (acc > (lim - static_cast<u128>(d)) / static_cast<u128>(base)) {
      return false;
    }
    acc = acc * static_cast<u128>(base) + static_cast<u128>(d);
  }
  if (neg) {
    out = (acc == max_neg) ? (-static_cast<i128>(max_pos) - 1) : -static_cast<i128>(acc);
  } else {
    out = static_cast<i128>(acc);
  }
  return true;
}

i128 check_i128_arg(lua_State* L, int idx) {
  if (auto* p = static_cast<i128*>(luaL_testudata(L, idx, kI128Meta))) return *p;
  if (lua_isinteger(L, idx)) return static_cast<i128>(lua_tointeger(L, idx));
  if (lua_type(L, idx) == LUA_TSTRING) {
    size_t len = 0;
    const char* s = lua_tolstring(L, idx, &len);
    i128 v = 0;
    if (s && parse_i128_str(std::string_view(s, len), v)) return v;
    luaL_error(L, "invalid i128 string");
  }
  if (lua_isnumber(L, idx)) {
    const double d = static_cast<double>(lua_tonumber(L, idx));
    if (!std::isfinite(d)) luaL_error(L, "non-finite i128 number");
    return static_cast<i128>(d);
  }
  luaL_argerror(L, idx, "expected i128, integer, or decimal string");
  return 0;
}

int push_i128(lua_State* L, i128 v) {
  auto* p = static_cast<i128*>(lua_newuserdatauv(L, sizeof(i128), 0));
  *p = v;
  luaL_setmetatable(L, kI128Meta);
  return 1;
}

int i128_new(lua_State* L) { return push_i128(L, check_i128_arg(L, 1)); }
int i128_call(lua_State* L) { return push_i128(L, check_i128_arg(L, 2)); }
int i128_add(lua_State* L) { return push_i128(L, check_i128_arg(L, 1) + check_i128_arg(L, 2)); }
int i128_sub(lua_State* L) { return push_i128(L, check_i128_arg(L, 1) - check_i128_arg(L, 2)); }
int i128_mul(lua_State* L) { return push_i128(L, check_i128_arg(L, 1) * check_i128_arg(L, 2)); }
int i128_idiv(lua_State* L) {
  const i128 a = check_i128_arg(L, 1), b = check_i128_arg(L, 2);
  if (b == 0) return luaL_error(L, "i128 division by zero");
  i128 q = a / b;
  i128 r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) q -= 1; /* Lua floor division semantics */
  return push_i128(L, q);
}
int i128_mod(lua_State* L) {
  const i128 a = check_i128_arg(L, 1), b = check_i128_arg(L, 2);
  if (b == 0) return luaL_error(L, "i128 modulo by zero");
  i128 r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return push_i128(L, r);
}
int i128_unm(lua_State* L) { return push_i128(L, -check_i128_arg(L, 1)); }
int i128_eq(lua_State* L) { lua_pushboolean(L, check_i128_arg(L, 1) == check_i128_arg(L, 2)); return 1; }
int i128_lt(lua_State* L) { lua_pushboolean(L, check_i128_arg(L, 1) < check_i128_arg(L, 2)); return 1; }
int i128_le(lua_State* L) { lua_pushboolean(L, check_i128_arg(L, 1) <= check_i128_arg(L, 2)); return 1; }
int i128_tostring(lua_State* L) {
  const std::string s = i128_to_string(check_i128_arg(L, 1));
  lua_pushlstring(L, s.data(), s.size());
  return 1;
}
int i128_tonumber(lua_State* L) {
  const i128 v = check_i128_arg(L, 1);
  if (v >= static_cast<i128>(std::numeric_limits<int64_t>::min()) &&
      v <= static_cast<i128>(std::numeric_limits<int64_t>::max())) {
    lua_pushinteger(L, static_cast<lua_Integer>(v));
  } else {
    lua_pushnumber(L, static_cast<lua_Number>(v));
  }
  return 1;
}
int i128_abs(lua_State* L) {
  const i128 v = check_i128_arg(L, 1);
  return push_i128(L, v < 0 ? -v : v);
}
int i128_gcd_fn(lua_State* L) {
  i128 a = check_i128_arg(L, 1), b = check_i128_arg(L, 2);
  u128 ua = a < 0 ? (static_cast<u128>(-(a + 1)) + 1u) : static_cast<u128>(a);
  u128 ub = b < 0 ? (static_cast<u128>(-(b + 1)) + 1u) : static_cast<u128>(b);
  while (ub != 0u) { auto t = ua % ub; ua = ub; ub = t; }
  return push_i128(L, static_cast<i128>(ua));
}
int i128_modpow_fn(lua_State* L) {
  i128 base = check_i128_arg(L, 1);
  i128 exp  = check_i128_arg(L, 2);
  i128 mod  = check_i128_arg(L, 3);
  if (exp < 0 || mod <= 0) return luaL_error(L, "i128.modpow requires exp >= 0 and mod > 0");
  if (mod == 1) return push_i128(L, 0);
  u128 m = static_cast<u128>(mod);
  i128 rem = base % mod;
  if (rem < 0) rem += mod;
  u128 b = static_cast<u128>(rem);
  u128 e = static_cast<u128>(exp);
  auto mulmod = [&](u128 x, u128 y) -> u128 {
    u128 r = 0;
    x %= m;
    while (y > 0) {
      if (y & 1u) { r = (r >= m - x) ? (r - (m - x)) : (r + x); }
      x = (x >= m - x) ? (x - (m - x)) : (x + x);
      y >>= 1u;
    }
    return r;
  };
  u128 res = 1;
  while (e > 0) {
    if (e & 1u) res = mulmod(res, b);
    b = mulmod(b, b);
    e >>= 1u;
  }
  return push_i128(L, static_cast<i128>(res));
}

void register_i128(lua_State* L) {
  luaL_newmetatable(L, kI128Meta);
  static const luaL_Reg kMeta[] = {
      {"__add", i128_add}, {"__sub", i128_sub}, {"__mul", i128_mul},
      {"__idiv", i128_idiv}, {"__div", i128_idiv}, {"__mod", i128_mod},
      {"__unm", i128_unm}, {"__eq", i128_eq}, {"__lt", i128_lt}, {"__le", i128_le},
      {"__tostring", i128_tostring}, {nullptr, nullptr},
  };
  luaL_setfuncs(L, kMeta, 0);
  lua_newtable(L);
  lua_pushcfunction(L, i128_tonumber);  lua_setfield(L, -2, "tonumber");
  lua_pushcfunction(L, i128_abs);       lua_setfield(L, -2, "abs");
  lua_pushcfunction(L, i128_tostring);  lua_setfield(L, -2, "tostring");
  lua_pushcfunction(L, i128_gcd_fn);    lua_setfield(L, -2, "gcd");
  lua_pushcfunction(L, i128_modpow_fn); lua_setfield(L, -2, "modpow");
  lua_setfield(L, -2, "__index");
  lua_pop(L, 1);

  lua_newtable(L);
  lua_pushcfunction(L, i128_new);       lua_setfield(L, -2, "new");
  lua_pushcfunction(L, i128_new);       lua_setfield(L, -2, "fromstr");
  lua_pushcfunction(L, i128_tonumber);  lua_setfield(L, -2, "tonumber");
  lua_pushcfunction(L, i128_abs);       lua_setfield(L, -2, "abs");
  lua_pushcfunction(L, i128_gcd_fn);    lua_setfield(L, -2, "gcd");
  lua_pushcfunction(L, i128_modpow_fn); lua_setfield(L, -2, "modpow");
  lua_newtable(L);
  lua_pushcfunction(L, i128_call); lua_setfield(L, -2, "__call");
  lua_setmetatable(L, -2);
  lua_setglobal(L, "i128");
}

/* Zero-footgun pure-Lua prelude: vec0, set, deque, heap, bit, memo, fmt.
 * All structures run strictly under sandbox_alloc (4 MiB) + instruction hook! */
constexpr const char* kZeroFootgunPrelude = R"LUA(
-- vec0: 0-based dynamic array
do
  local M = {}
  local mt = {
    __index = function(t, k)
      if type(k) == "number" and math.type(k) == "integer" then
        if k < 0 or k >= t._n then return nil end
        return t._d[k + 1]
      end
      return M[k]
    end,
    __newindex = function(t, k, v)
      if type(k) == "number" and math.type(k) == "integer" then
        if k < 0 then error("vec0 negative index: " .. tostring(k)) end
        t._d[k + 1] = v
        if k + 1 > t._n then t._n = k + 1 end
        return
      end
      rawset(t, k, v)
    end,
    __len = function(t) return t._n end,
    __tostring = function(t)
      local p = {}
      local lim = t._n < 64 and t._n or 64
      for i = 1, lim do p[i] = tostring(t._d[i]) end
      if t._n > lim then p[#p + 1] = "..." end
      return "[" .. table.concat(p, ", ") .. "]"
    end,
  }
  function M:len() return self._n end
  function M:push(v)
    self._n = self._n + 1
    self._d[self._n] = v
    return self
  end
  function M:pop()
    if self._n == 0 then return nil end
    local v = self._d[self._n]
    self._d[self._n] = nil
    self._n = self._n - 1
    return v
  end
  function M:slice(a, b)
    a = a or 0; b = b or self._n
    if a < 0 then a = 0 end
    if b > self._n then b = self._n end
    local d = {}
    for i = a, b - 1 do d[#d + 1] = self._d[i + 1] end
    return setmetatable({ _d = d, _n = #d }, mt)
  end
  function M:map(fn)
    local d = {}
    for i = 1, self._n do d[i] = fn(self._d[i], i - 1) end
    return setmetatable({ _d = d, _n = self._n }, mt)
  end
  function M:sort(cmp) table.sort(self._d, cmp); return self end
  function M:totable()
    local d = {}
    for i = 1, self._n do d[i] = self._d[i] end
    return d
  end
  function M:iter()
    local i = -1
    return function()
      i = i + 1
      if i < self._n then return i, self._d[i + 1] end
    end
  end
  local function vec0_from(tbl)
    local d = {}
    local n = #tbl
    for i = 1, n do d[i] = tbl[i] end
    return setmetatable({ _d = d, _n = n }, mt)
  end
  local function new_vec0(n, init)
    if type(n) == "table" then return vec0_from(n) end
    local d = {}
    n = n or 0
    if n > 100000 then error("vec0 size cap exceeded") end
    if init ~= nil then
      for i = 1, n do d[i] = init end
    end
    return setmetatable({ _d = d, _n = n }, mt)
  end
  vec0 = setmetatable({
    new = new_vec0,
    from = vec0_from,
  }, { __call = function(_, n, init) return new_vec0(n, init) end })
end

-- set: O(1) hash set
do
  local M = {}
  local mt = { __index = M, __len = function(s) return s._n end }
  function M:add(x)
    if x ~= nil and not self._m[x] then self._m[x] = true; self._n = self._n + 1 end
    return self
  end
  function M:del(x)
    if self._m[x] then self._m[x] = nil; self._n = self._n - 1 end
    return self
  end
  function M:has(x) return self._m[x] == true end
  function M:len() return self._n end
  function M:union(b)
    local r = set.new()
    for k in pairs(self._m) do r:add(k) end
    for k in pairs(b._m) do r:add(k) end
    return r
  end
  function M:inter(b)
    local r = set.new()
    for k in pairs(self._m) do if b._m[k] then r:add(k) end end
    return r
  end
  function M:diff(b)
    local r = set.new()
    for k in pairs(self._m) do if not b._m[k] then r:add(k) end end
    return r
  end
  function M:tolist()
    local t = {}
    for k in pairs(self._m) do t[#t + 1] = k end
    return t
  end
  local function new_set(tbl)
    local s = setmetatable({ _m = {}, _n = 0 }, mt)
    if tbl then for i = 1, #tbl do s:add(tbl[i]) end end
    return s
  end
  set = setmetatable({ new = new_set }, { __call = function(_, tbl) return new_set(tbl) end })
end

-- deque: O(1) double-ended queue
do
  local M = {}
  local mt = { __index = M, __len = function(q) return q._r - q._l + 1 end }
  function M:push_front(v) self._l = self._l - 1; self._d[self._l] = v; return self end
  function M:push_back(v)  self._r = self._r + 1; self._d[self._r] = v; return self end
  function M:pop_front()
    if self._l > self._r then return nil end
    local v = self._d[self._l]; self._d[self._l] = nil; self._l = self._l + 1; return v
  end
  function M:pop_back()
    if self._l > self._r then return nil end
    local v = self._d[self._r]; self._d[self._r] = nil; self._r = self._r - 1; return v
  end
  function M:peek_front() return self._l <= self._r and self._d[self._l] or nil end
  function M:peek_back()  return self._l <= self._r and self._d[self._r] or nil end
  function M:len() return self._r - self._l + 1 end
  function M:empty() return self._l > self._r end
  local function new_deque(tbl)
    local q = setmetatable({ _d = {}, _l = 1, _r = 0 }, mt)
    if tbl then for i = 1, #tbl do q:push_back(tbl[i]) end end
    return q
  end
  deque = setmetatable({ new = new_deque }, { __call = function(_, tbl) return new_deque(tbl) end })
end

-- heap: O(log N) binary min-heap (or custom comparator)
do
  local M = {}
  local mt = { __index = M, __len = function(h) return #h._d end }
  function M:push(v)
    local d, cmp = self._d, self._cmp
    local i = #d + 1
    d[i] = v
    while i > 1 do
      local p = i // 2
      if cmp(d[i], d[p]) then d[i], d[p] = d[p], d[i]; i = p else break end
    end
    return self
  end
  function M:pop()
    local d, cmp = self._d, self._cmp
    local n = #d
    if n == 0 then return nil end
    local top = d[1]
    d[1] = d[n]; d[n] = nil; n = n - 1
    local i = 1
    while true do
      local l, r, best = i * 2, i * 2 + 1, i
      if l <= n and cmp(d[l], d[best]) then best = l end
      if r <= n and cmp(d[r], d[best]) then best = r end
      if best == i then break end
      d[i], d[best] = d[best], d[i]; i = best
    end
    return top
  end
  function M:peek() return self._d[1] end
  function M:len() return #self._d end
  function M:empty() return #self._d == 0 end
  local function new_heap(cmp)
    return setmetatable({ _d = {}, _cmp = cmp or function(a, b) return a < b end }, mt)
  end
  heap = setmetatable({ new = new_heap }, { __call = function(_, cmp) return new_heap(cmp) end })
end

-- bit: clean 64-bit bitwise helpers
bit = {
  band = function(a, b) return a & b end,
  bor  = function(a, b) return a | b end,
  bxor = function(a, b) return a ~ b end,
  bnot = function(a) return ~a end,
  lshift = function(a, n) return a << n end,
  rshift = function(a, n) return a >> n end,
  arshift = function(a, n)
    if n <= 0 then return a end
    if a >= 0 then return a >> n end
    return (a >> n) | (~0 << (64 - n))
  end,
  popcount = function(x)
    local c = 0
    while x ~= 0 do x = x & (x - 1); c = c + 1 end
    return c
  end,
  clz = function(x)
    if x == 0 then return 64 end
    local c = 0
    for i = 63, 0, -1 do
      if (x & (1 << i)) ~= 0 then return c end
      c = c + 1
    end
    return 64
  end,
  ctz = function(x)
    if x == 0 then return 64 end
    local c = 0
    while (x & 1) == 0 do x = x >> 1; c = c + 1 end
    return c
  end,
  test  = function(a, b) return ((a >> b) & 1) ~= 0 end,
  set   = function(a, b) return a | (1 << b) end,
  clear = function(a, b) return a & ~(1 << b) end,
}

-- memo: memory-bounded memoizer (default cap 16384 entries)
function memo(fn, max_entries)
  local cap = max_entries or 16384
  local cache, count = {}, 0
  local NIL = {}
  return function(...)
    local n = select("#", ...)
    local key
    if n == 1 then
      local a = ...
      key = (a == nil) and NIL or a
    else
      local p = {}
      for i = 1, n do p[i] = tostring(select(i, ...)) end
      key = table.concat(p, "\31")
    end
    local hit = cache[key]
    if hit ~= nil then return hit == NIL and nil or hit end
    local res = fn(...)
    if count < cap then
      cache[key] = (res == nil) and NIL or res
      count = count + 1
    end
    return res
  end
end

-- fmt: formatting utilities
do
  local function repr_val(v, depth)
    depth = depth or 0
    local t = type(v)
    if t == "string" then return string.format("%q", v) end
    if t ~= "table" or depth >= 4 then return tostring(v) end
    local mt = getmetatable(v)
    if mt and mt.__tostring then return tostring(v) end
    local out = {}
    local n = #v
    if n > 0 then
      for i = 1, n do out[i] = repr_val(v[i], depth + 1) end
      return "{" .. table.concat(out, ", ") .. "}"
    end
    for k, val in pairs(v) do
      out[#out + 1] = tostring(k) .. "=" .. repr_val(val, depth + 1)
    end
    table.sort(out)
    return "{" .. table.concat(out, ", ") .. "}"
  end
  fmt = setmetatable({
    join = function(tbl, sep)
      local p = {}
      for i = 1, #tbl do p[i] = tostring(tbl[i]) end
      return table.concat(p, sep or ", ")
    end,
    kv = function(tbl, sep)
      local p = {}
      for k, v in pairs(tbl) do p[#p + 1] = tostring(k) .. "=" .. tostring(v) end
      table.sort(p)
      return table.concat(p, sep or ", ")
    end,
    repr = repr_val,
    hex = function(n) return string.format("0x%x", n) end,
    bin = function(n)
      if n == 0 then return "0b0" end
      local neg = n < 0
      if neg then n = -n end
      local b = {}
      while n > 0 do b[#b + 1] = (n & 1) == 1 and "1" or "0"; n = n >> 1 end
      local s = ""
      for i = #b, 1, -1 do s = s .. b[i] end
      return (neg and "-0b" or "0b") .. s
    end,
  }, { __call = function(_, pat, ...) return string.format(pat, ...) end })
end
)LUA";

void load_zero_footgun_prelude(lua_State* L) {
  register_i128(L);
  if (luaL_loadbufferx(L, kZeroFootgunPrelude, std::strlen(kZeroFootgunPrelude),
                       "=prelude", "t") == LUA_OK) {
    (void)lua_pcall(L, 0, 0, 0);
  } else {
    lua_pop(L, 1);
  }
}

void open_safe_libraries(lua_State* L) {
  // 1. Base library, then strip dangerous/non-deterministic globals
  luaL_requiref(L, "_G", luaopen_base, 1);
  lua_pop(L, 1);
  for (const char* forbidden : {"dofile", "loadfile", "load", "collectgarbage"}) {
    lua_pushnil(L);
    lua_setglobal(L, forbidden);
  }
  // Replace print with bounded in-memory capture
  lua_pushcfunction(L, sandbox_print);
  lua_setglobal(L, "print");

  // 2. Pure deterministic libraries ONLY (no io, no os, no package, no debug!)
  luaL_requiref(L, LUA_MATHLIBNAME, luaopen_math, 1);
  // Register exact integer/number-theory math helpers on both math.* and globals
  struct MathHelper { const char* name; lua_CFunction fn; };
  static constexpr MathHelper kHelpers[] = {
      {"pow", lua_helper_pow},
      {"modpow", lua_helper_modpow},
      {"gcd", lua_helper_gcd},
      {"lcm", lua_helper_lcm},
      {"choose", lua_helper_choose},
      {"comb", lua_helper_choose},
      {"factorial", lua_helper_factorial},
      {"isprime", lua_helper_isprime},
  };
  for (const auto& h : kHelpers) {
    lua_pushcfunction(L, h.fn);
    lua_setfield(L, -2, h.name);
    lua_pushcfunction(L, h.fn);
    lua_setglobal(L, h.name);
  }
  lua_pop(L, 1);

  luaL_requiref(L, LUA_TABLIBNAME, luaopen_table, 1);
  lua_pop(L, 1);

  luaL_requiref(L, LUA_UTF8LIBNAME, luaopen_utf8, 1);
  lua_pop(L, 1);

  luaL_requiref(L, LUA_STRLIBNAME, luaopen_string, 1);
  // Strip string.dump (bytecode serializer)
  lua_pushnil(L);
  lua_setfield(L, -2, "dump");
  lua_pop(L, 1);

  // Seed math.random deterministically for every call
  lua_getglobal(L, "math");
  lua_getfield(L, -1, "randomseed");
  lua_pushinteger(L, 0);
  lua_pushinteger(L, 0);
  lua_pcall(L, 2, 0, 0);
  lua_pop(L, 1);

  // OMNI-ONLY (Gate G4.0): Preload zero-footgun deterministic helpers
  // (i128, vec0, set, deque, heap, bit, memo, fmt).
  load_zero_footgun_prelude(L);
}

} // namespace

LuaCoprocessor::LuaCoprocessor(LuaConfig cfg) : cfg_(std::move(cfg)) {}

CoResult LuaCoprocessor::execute(const CoRequest& req, CancelFlag& cancel_flag) {
  if (cancel_flag.load(std::memory_order_relaxed)) return CoResult::fail(ErrorCode::Cancelled);
  if (req.query.size() > cfg_.max_input_bytes) return CoResult::fail(ErrorCode::LimitExceeded);

  std::string_view code = trim_sv(req.query);
  if (code.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
  // Reject binary Lua bytecode signature upfront (defense in depth alongside mode="t")
  if (static_cast<unsigned char>(code[0]) == 0x1bu) {
    return CoResult::fail(ErrorCode::InvalidQuery);
  }

  SandboxCtx ctx;
  ctx.mem_limit = cfg_.max_memory_bytes;
  ctx.ops_limit = (req.deterministic_budget > 0 && req.deterministic_budget < cfg_.deterministic_budget)
                      ? req.deterministic_budget
                      : cfg_.deterministic_budget;
  ctx.cancel = &cancel_flag;
  ctx.max_output_bytes = cfg_.max_output_bytes;
  if (cfg_.timeout.count() > 0) {
    ctx.deadline = Clock::now() + cfg_.timeout;
    ctx.has_deadline = true;
  }

  lua_State* L = lua_newstate(sandbox_alloc, &ctx);
  if (!L) return CoResult::fail(ErrorCode::Internal);

  struct StateGuard {
    lua_State* L;
    ~StateGuard() { lua_close(L); }
  } guard{L};

  lua_pushlightuserdata(L, &ctx);
  lua_rawsetp(L, LUA_REGISTRYINDEX, &kCtxRegKey);

  open_safe_libraries(L);
  if (ctx.mem_exceeded) return CoResult::fail(ErrorCode::LimitExceeded);

  // Try bare expression first (`return <code>`), falling back to full chunk (text-only mode "t")
  std::string expr_code = "return " + std::string(code);
  int load_rc = luaL_loadbufferx(L, expr_code.data(), expr_code.size(), "=lua", "t");
  if (load_rc != LUA_OK) {
    lua_pop(L, 1);
    load_rc = luaL_loadbufferx(L, code.data(), code.size(), "=lua", "t");
  }
  if (load_rc != LUA_OK) {
    if (ctx.mem_exceeded) return CoResult::fail(ErrorCode::LimitExceeded);
    const char* msg = lua_tostring(L, -1);
    std::string err_out = "ERR lua: " + std::string(msg ? msg : "syntax error");
    if (err_out.size() > cfg_.max_output_bytes) err_out.resize(cfg_.max_output_bytes);
    return CoResult::ok(std::move(err_out));
  }

  lua_sethook(L, sandbox_hook, LUA_MASKCOUNT, kHookStride);
  const int base_top = lua_gettop(L) - 1;
  const int call_rc = lua_pcall(L, 0, LUA_MULTRET, 0);

  // Always check terminal sandbox abort conditions FIRST (even if user pcall tried to swallow!)
  if (ctx.abort_code != ErrorCode::Ok) {
    return CoResult::fail(ctx.abort_code);
  }
  if (ctx.mem_exceeded || ctx.out_exceeded) {
    return CoResult::fail(ErrorCode::LimitExceeded);
  }
  if (call_rc != LUA_OK) {
    if (call_rc == LUA_ERRMEM) return CoResult::fail(ErrorCode::LimitExceeded);
    const char* msg = lua_tostring(L, -1);
    std::string err_out = "ERR lua: " + std::string(msg ? msg : "runtime error");
    if (err_out.size() > cfg_.max_output_bytes) err_out.resize(cfg_.max_output_bytes);
    return CoResult::ok(std::move(err_out));
  }

  // Combine captured print output + returned values
  std::string out = std::move(ctx.print_buf);
  const int nret = lua_gettop(L) - base_top;
  if (nret > 0) {
    std::string ret_str;
    for (int i = 1; i <= nret; ++i) {
      if (i > 1) ret_str.push_back('\t');
      std::unordered_set<const void*> seen;
      format_lua_val(L, base_top + i, ret_str, cfg_.max_output_bytes + 1, 0, seen);
    }
    if (out.size() + ret_str.size() > cfg_.max_output_bytes) {
      return CoResult::fail(ErrorCode::LimitExceeded);
    }
    out.append(ret_str);
  }
  // Trim single trailing newline for compact injection
  while (!out.empty() && out.back() == '\n') out.pop_back();
  if (out.empty()) out = "nil";
  if (out.size() > cfg_.max_output_bytes) return CoResult::fail(ErrorCode::LimitExceeded);
  return CoResult::ok(std::move(out));
}

} // namespace coproc
