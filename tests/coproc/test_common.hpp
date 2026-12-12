// coproc_proto — tiny zero-dependency test harness.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_TEST_COMMON_HPP
#define COPROC_TEST_COMMON_HPP

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace test {

using Fn = std::function<void()>;
struct Case {
  std::string name;
  Fn fn;
};
inline std::vector<Case>& registry() {
  static std::vector<Case> r;
  return r;
}
struct Register {
  Register(std::string n, Fn f) { registry().push_back({std::move(n), std::move(f)}); }
};

#define TEST(name)                                                        \
  static void test_##name();                                              \
  static ::test::Register reg_##name(#name, test_##name);                 \
  static void test_##name()

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, \
                   #cond);                                                \
      std::abort();                                                       \
    }                                                                     \
  } while (0)

#define CHECK_EQ(a, b)                                                    \
  do {                                                                    \
    auto _a = (a);                                                        \
    auto _b = (b);                                                        \
    if (!(_a == _b)) {                                                    \
      std::fprintf(stderr, "CHECK_EQ failed %s:%d: %s == %s\n", __FILE__, \
                   __LINE__, #a, #b);                                     \
      std::abort();                                                       \
    }                                                                     \
  } while (0)

inline int run_all() {
  int failed = 0;
  for (const auto& c : registry()) {
    try {
      c.fn();
      std::printf("  PASS %s\n", c.name.c_str());
    } catch (const std::exception& e) {
      ++failed;
      std::printf("  FAIL %s: %s\n", c.name.c_str(), e.what());
    } catch (...) {
      ++failed;
      std::printf("  FAIL %s: unknown exception\n", c.name.c_str());
    }
  }
  std::printf("%zu tests, %d failed\n", registry().size(), failed);
  return failed == 0 ? 0 : 1;
}

} // namespace test

#endif // COPROC_TEST_COMMON_HPP
