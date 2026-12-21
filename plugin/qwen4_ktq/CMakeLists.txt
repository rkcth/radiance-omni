# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
# Modified by Radiance Omni: integrated into radiance-omni monorepo test harness.
# plugins/qwen4_ktq/CMakeLists.txt -- Qwen4-Exp, Qwen4-MoE, and Qwen 4 dense KTQ multi-claim plugin (ABI 52).

rad_add_plugin(qwen4_ktq architectures
  SOURCES qwen4_ktq_plugin.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_arch_common
)

if(KTQ_BUILD_TESTS)
  add_executable(qwen4_ktq_test tests/qwen4_ktq_test.cpp)
  target_include_directories(qwen4_ktq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(qwen4_ktq_test PRIVATE ktq_arch_common ktq_test_headers)
  add_test(NAME qwen4_ktq_test COMMAND qwen4_ktq_test)
  set_tests_properties(qwen4_ktq_test PROPERTIES LABELS "host;unit;fast")

  add_executable(qwen4_ktq_claim_test
    tests/qwen4_ktq_claim_test.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../ktq_tests/oot_claim_stubs.cpp
  )
  set_target_properties(qwen4_ktq_claim_test PROPERTIES ENABLE_EXPORTS ON)
  target_link_libraries(qwen4_ktq_claim_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
  add_test(NAME qwen4_ktq_claim_test COMMAND qwen4_ktq_claim_test $<TARGET_FILE:qwen4_ktq>)
  set_tests_properties(qwen4_ktq_claim_test PROPERTIES LABELS "host;unit;fast")
endif()
