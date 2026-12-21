# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
# Modified by Radiance Omni: integrated into radiance-omni monorepo test harness.
# Build the NemoChonk (Mistral Large 5) KTQ architecture plugin (ABI 52).

rad_add_plugin(nemochonk_ktq architectures
  SOURCES nemochonk_ktq.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_arch_common
)

if(KTQ_BUILD_TESTS)
  add_executable(nemochonk_ktq_test
    tests/nemochonk_ktq_test.cpp
  )
  target_include_directories(nemochonk_ktq_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_link_libraries(nemochonk_ktq_test PRIVATE ktq_arch_common ktq_test_headers)
  add_test(NAME nemochonk_ktq_test COMMAND nemochonk_ktq_test)
  set_tests_properties(nemochonk_ktq_test PROPERTIES LABELS "host;unit;fast")

  add_executable(nemochonk_ktq_claim_test
    tests/nemochonk_ktq_claim_test.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../ktq_tests/oot_claim_stubs.cpp
  )
  set_target_properties(nemochonk_ktq_claim_test PROPERTIES ENABLE_EXPORTS ON)
  target_link_libraries(nemochonk_ktq_claim_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
  add_test(NAME nemochonk_ktq_claim_test COMMAND nemochonk_ktq_claim_test $<TARGET_FILE:nemochonk_ktq>)
  set_tests_properties(nemochonk_ktq_claim_test PROPERTIES LABELS "host;unit;fast")
endif()
