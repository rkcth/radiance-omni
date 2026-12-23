# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
# Modified by Radiance Omni: integrated into radiance-omni monorepo test harness.
# plugin/qwen35_ktq/CMakeLists.txt -- Qwen 3.5 / 3.6 / 3.8 dense and MoE KTQ multi-claim plugin (ABI 52).

rad_add_plugin(qwen35_ktq architectures
  SOURCES qwen35_ktq_plugin.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_arch_common
)

if(KTQ_BUILD_TESTS)
  add_executable(qwen35_ktq_test tests/qwen35_ktq_test.cpp)
  target_include_directories(qwen35_ktq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(qwen35_ktq_test PRIVATE ktq_arch_common ktq_test_headers)
  add_test(NAME qwen35_ktq_test COMMAND qwen35_ktq_test)
  set_tests_properties(qwen35_ktq_test PROPERTIES LABELS "host;unit;fast")

  add_executable(qwen35_ktq_claim_test
    tests/qwen35_ktq_claim_test.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../ktq_tests/oot_claim_stubs.cpp
  )
  set_target_properties(qwen35_ktq_claim_test PROPERTIES ENABLE_EXPORTS ON)
  target_link_libraries(qwen35_ktq_claim_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
  add_test(NAME qwen35_ktq_claim_test COMMAND qwen35_ktq_claim_test $<TARGET_FILE:qwen35_ktq>)
  set_tests_properties(qwen35_ktq_claim_test PROPERTIES LABELS "host;unit;fast")
endif()
