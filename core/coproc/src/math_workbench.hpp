/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * math_workbench.hpp — Gate G4.0 80/20 <math> Workbench extensions:
 *  - Per-turn bounded environment (variables `x := expr`, user functions & memoized recurrences
 *    `f(x) := expr`, TTL 60s, strict memory/entry caps)
 *  - Exact BigInt/BigRat evaluator with `if(cond, a, b)`, `evalf`, `sum`/`prod`/`count`
 *  - Number theory (`extgcd`, `modpow`, `modinv`, `isprime`, bounded `factor`, `comb`, `perm`)
 *  - Exact rational linear algebra (`rref`, `solve_lin`)
 *  - Basic stats (`mean`, `median`, `var`, `svar`, `std`, `sstd`)
 *  - Frozen cos_bus_abi_v1 metadata (`EXACT` / `APPROX` / `UNKNOWN`).
 */
#ifndef COPROC_MATH_WORKBENCH_HPP
#define COPROC_MATH_WORKBENCH_HPP

#include "math_bigint.hpp"
#include "math_cas.hpp"

#include <coproc/cos_bus_abi_v1.h>

#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace coproc::math {

struct UserFunc {
  std::vector<std::string> params;
  std::string body;
};

struct TurnEnv {
  Clock::time_point last_used{};
  std::unordered_map<std::string, BigRat> vars;
  std::unordered_map<std::string, UserFunc> funcs;
  std::unordered_map<std::string, BigRat> memo;
  static constexpr size_t kMaxVars = 64;
  static constexpr size_t kMaxFuncs = 32;
  static constexpr size_t kMaxMemo = 2048;
};

class MathEnvStore {
public:
  static constexpr size_t kMaxTurns = 64;
  static constexpr auto kTtl = std::chrono::seconds(60);

  TurnEnv load_copy(const std::string& key);
  void store_copy(const std::string& key, TurnEnv env);
  void reset(const std::string& key);

private:
  void evict_locked(Clock::time_point now);
  std::mutex mu_;
  std::unordered_map<std::string, TurnEnv> envs_;
};

struct WorkbenchOutcome {
  bool handled = false;
  std::string output;
  CosStatus status = COS_STATUS_OK;
  CosCode code = COS_CODE_EXACT;
  CosSeverity severity = COS_SEVERITY_INFO;
};

/// Evaluates workbench statements (assignments, `f(x) := ...`, `evalf`, `sum`/`prod`/`count`,
/// `extgcd`/`modpow`/`modinv`/`isprime`/`factor`/`comb`/`perm`, `rref`/`solve_lin`, stats,
/// and expressions referencing per-turn env vars/functions). Returns `handled=false` for
/// statements that should fall through to the existing CAS/numeric/unit evaluator.
WorkbenchOutcome eval_workbench_statement(std::string_view statement, TurnEnv& env);

/// Substitutes known numeric env variables into an expression string when falling through
/// to the existing CAS/numeric evaluator (respects identifier boundaries).
std::string substitute_env_vars(std::string_view expr, const TurnEnv& env);

} // namespace coproc::math

#endif // COPROC_MATH_WORKBENCH_HPP
