# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
# Modified by Radiance Omni: integrated into radiance-omni monorepo test harness.
# plugins/gemma4_ktq/CMakeLists.txt -- Gemma 4 dense and MoE KTQ architecture plugin (ABI 52).

rad_add_plugin(gemma4_ktq architectures
  SOURCES gemma4_ktq.cpp
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_arch_common
)

if(KTQ_BUILD_TESTS)
  add_executable(gemma4_ktq_test tests/gemma4_ktq_test.cpp)
  target_include_directories(gemma4_ktq_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(gemma4_ktq_test PRIVATE ktq_arch_common ktq_test_headers)
  add_test(NAME gemma4_ktq_test COMMAND gemma4_ktq_test)
  set_tests_properties(gemma4_ktq_test PROPERTIES LABELS "host;unit;fast")

  add_executable(gemma4_ktq_claim_test
    tests/gemma4_ktq_claim_test.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/../ktq_tests/oot_claim_stubs.cpp
  )
  set_target_properties(gemma4_ktq_claim_test PROPERTIES ENABLE_EXPORTS ON)
  target_link_libraries(gemma4_ktq_claim_test PRIVATE ktq_test_headers ${CMAKE_DL_LIBS})
  add_test(NAME gemma4_ktq_claim_test COMMAND gemma4_ktq_claim_test $<TARGET_FILE:gemma4_ktq>)
  set_tests_properties(gemma4_ktq_claim_test PROPERTIES LABELS "host;unit;fast")

  # Token-table parity test runs when ktqi host embed objects are built in the monorepo.
  if(TARGET ktq_embed_host)
    add_executable(gemma4_ktq_embed_test
      tests/gemma4_ktq_embed_test.cpp
      $<TARGET_OBJECTS:ktq_import_c>
    )
    target_include_directories(gemma4_ktq_embed_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(gemma4_ktq_embed_test PRIVATE -ffp-contract=off)
    target_link_libraries(gemma4_ktq_embed_test PRIVATE ktq_embed_host ktq_arch_common ${CMAKE_DL_LIBS} m)
    if(RADIANCE_HOME)
      set(_gemma4_ktq_ref_home "${RADIANCE_HOME}")
    else()
      set(_gemma4_ktq_ref_home "${RAD_PLUGIN_OUT}")
      if(TARGET libref)
        add_dependencies(gemma4_ktq_embed_test libref)
      endif()
    endif()
    add_test(NAME gemma4_ktq_embed_test COMMAND gemma4_ktq_embed_test)
    set_tests_properties(gemma4_ktq_embed_test PROPERTIES
      LABELS "host;unit;fast"
      SKIP_RETURN_CODE 77
      ENVIRONMENT "RADIANCE_HOME=${_gemma4_ktq_ref_home}"
    )
  endif()
endif()
