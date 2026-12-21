# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
# Modified by Radiance Omni: integrated into radiance-omni monorepo (namespaced GPU test targets and schema probe output dir).
# plugins/ktqi/CMakeLists.txt -- gfx12 kernel library and host tests for KTQ (ABI 52).

find_library(KTQI_LIBM m)
find_library(KTQI_DL dl)

set(KTQI_C_FLAGS -ffp-contract=off -Wall -Wextra)

# Host embedding gather objects exposed internally so embed parity tests do not reach across
# plugin directories with relative paths.
add_library(ktq_embed_host OBJECT
  embed_ktqi.cpp
  embed_tq.cpp
  embed_packed.cpp
)
set_target_properties(ktq_embed_host PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(ktq_embed_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(ktq_embed_host PRIVATE -ffp-contract=off)
target_link_libraries(ktq_embed_host PUBLIC ktq_import_headers Threads::Threads)

if(KTQ_BUILD_TESTS)
  add_executable(ktqi_plan_test
    tests/ktqi_plan_test.c
    $<TARGET_OBJECTS:ktq_import_c>
  )
  target_include_directories(ktqi_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(ktqi_plan_test PRIVATE -ffp-contract=off)
  target_link_libraries(ktqi_plan_test PRIVATE ktq_import_headers)
  if(KTQI_LIBM)
    target_link_libraries(ktqi_plan_test PRIVATE ${KTQI_LIBM})
  endif()
  add_test(NAME ktqi_plan_test COMMAND ktqi_plan_test)
  set_tests_properties(ktqi_plan_test PROPERTIES LABELS "host;unit;fast")

  add_executable(ktqi_plan_tab_test tests/ktqi_plan_tab_test.cpp)
  target_include_directories(ktqi_plan_tab_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(ktqi_plan_tab_test PRIVATE ktq_import_headers)
  add_test(NAME ktqi_plan_tab_test COMMAND ktqi_plan_tab_test)
  set_tests_properties(ktqi_plan_tab_test PROPERTIES LABELS "host;unit;fast")

  add_executable(ktqi_slot_test tests/ktqi_slot_test.cpp)
  target_include_directories(ktqi_slot_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME ktqi_slot_test COMMAND ktqi_slot_test)
  set_tests_properties(ktqi_slot_test PROPERTIES LABELS "host;unit;fast")

  add_executable(ktqi_twopass_host_test
    tests/ktqi_twopass_host_test.c
    tests/ktqi_twopass_ref.c
    nt.c rows.c rerank.c pin.c moe.c moe_ref.c
    $<TARGET_OBJECTS:ktq_embed_host>
    $<TARGET_OBJECTS:ktq_import_c>
  )
  target_include_directories(ktqi_twopass_host_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
  )
  target_compile_definitions(ktqi_twopass_host_test PRIVATE KTQI_NO_LIBR4D)
  target_compile_options(ktqi_twopass_host_test PRIVATE -ffp-contract=off)
  target_link_libraries(ktqi_twopass_host_test PRIVATE ktq_import_headers)
  if(KTQI_LIBM)
    target_link_libraries(ktqi_twopass_host_test PRIVATE ${KTQI_LIBM})
  endif()
  add_test(NAME ktqi_twopass_host_test COMMAND ktqi_twopass_host_test)
  set_tests_properties(ktqi_twopass_host_test PROPERTIES LABELS "host;unit;fast")

  add_executable(ktqi_rerank_host_test
    tests/ktqi_rerank_host_test.c
    rerank_ref.c
    $<TARGET_OBJECTS:ktq_import_c>
  )
  target_include_directories(ktqi_rerank_host_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(ktqi_rerank_host_test PRIVATE -ffp-contract=off)
  target_link_libraries(ktqi_rerank_host_test PRIVATE ktq_import_headers)
  if(KTQI_LIBM)
    target_link_libraries(ktqi_rerank_host_test PRIVATE ${KTQI_LIBM})
  endif()
  add_test(NAME ktqi_rerank_host_test COMMAND ktqi_rerank_host_test)
  set_tests_properties(ktqi_rerank_host_test PROPERTIES LABELS "host;unit;fast")

  add_executable(embed_ktqi_test
    tests/embed_ktqi_test.cpp
    embed_ktqi.cpp
    $<TARGET_OBJECTS:ktq_import_c>
  )
  target_include_directories(embed_ktqi_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(embed_ktqi_test PRIVATE -ffp-contract=off)
  target_link_libraries(embed_ktqi_test PRIVATE ktq_import_headers)
  if(KTQI_LIBM)
    target_link_libraries(embed_ktqi_test PRIVATE ${KTQI_LIBM})
  endif()
  add_test(NAME embed_ktqi_test COMMAND embed_ktqi_test)
  set_tests_properties(embed_ktqi_test PROPERTIES LABELS "host;unit;fast")

  add_executable(embed_packed_test
    tests/embed_packed_test.cpp
    embed_packed.cpp
    $<TARGET_OBJECTS:ktq_import_c>
  )
  target_include_directories(embed_packed_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(embed_packed_test PRIVATE -ffp-contract=off)
  target_link_libraries(embed_packed_test PRIVATE ktq_import_headers Threads::Threads)
  if(KTQI_LIBM)
    target_link_libraries(embed_packed_test PRIVATE ${KTQI_LIBM})
  endif()
  add_test(NAME embed_packed_test COMMAND embed_packed_test)
  set_tests_properties(embed_packed_test PROPERTIES LABELS "host;unit;fast")

  add_executable(ktqi_moe_host_test
    tests/ktqi_moe_host_test.cpp
    moe_ref.c
    $<TARGET_OBJECTS:ktq_import_c>
  )
  target_include_directories(ktqi_moe_host_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
  )
  target_compile_options(ktqi_moe_host_test PRIVATE -ffp-contract=off)
  target_link_libraries(ktqi_moe_host_test PRIVATE ktq_import_headers)
  if(KTQI_LIBM)
    target_link_libraries(ktqi_moe_host_test PRIVATE ${KTQI_LIBM})
  endif()
  add_test(NAME ktqi_moe_host_test COMMAND ktqi_moe_host_test)
  set_tests_properties(ktqi_moe_host_test PROPERTIES LABELS "host")

  add_executable(ktqi_moe_schema_test tests/ktqi_moe_schema_test.cpp)
  target_include_directories(ktqi_moe_schema_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(ktqi_moe_schema_test PRIVATE ktq_import_headers)
  add_test(NAME ktqi_moe_schema_test COMMAND ktqi_moe_schema_test)
  set_tests_properties(ktqi_moe_schema_test PROPERTIES LABELS "host;unit;fast")

  if(TARGET ktq_arch_common AND TARGET ktq_test_headers)
    add_executable(ktqi_moe_cohort_arch_test
      tests/ktqi_moe_cohort_arch_test.cpp
      $<TARGET_OBJECTS:ktq_import_c>
    )
    target_link_libraries(ktqi_moe_cohort_arch_test PRIVATE ktq_arch_common ktq_test_headers)
    if(KTQI_LIBM)
      target_link_libraries(ktqi_moe_cohort_arch_test PRIVATE ${KTQI_LIBM})
    endif()
    add_test(NAME ktqi_moe_cohort_arch_test COMMAND ktqi_moe_cohort_arch_test)
    set_tests_properties(ktqi_moe_cohort_arch_test PROPERTIES LABELS "host;unit;fast")

    add_executable(ktqi_nt_prep_arch_test
      tests/ktqi_nt_prep_arch_test.cpp
      $<TARGET_OBJECTS:ktq_import_c>
    )
    target_link_libraries(ktqi_nt_prep_arch_test PRIVATE ktq_arch_common ktq_test_headers)
    if(KTQI_LIBM)
      target_link_libraries(ktqi_nt_prep_arch_test PRIVATE ${KTQI_LIBM})
    endif()
    add_test(NAME ktqi_nt_prep_arch_test COMMAND ktqi_nt_prep_arch_test)
    set_tests_properties(ktqi_nt_prep_arch_test PROPERTIES LABELS "host;unit;fast")
  endif()

  add_library(ktqi_schema_probe MODULE
    tests/ktqi_schema_probe.c
    $<TARGET_OBJECTS:ktq_embed_host>
    $<TARGET_OBJECTS:ktq_import_c>
  )
  file(MAKE_DIRECTORY ${RAD_PLUGIN_OUT}/testkernels/ktqiprobe)
  set_target_properties(ktqi_schema_probe PROPERTIES
    PREFIX ""
    OUTPUT_NAME "ktqi_schema_probe"
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    LIBRARY_OUTPUT_DIRECTORY ${RAD_PLUGIN_OUT}/testkernels/ktqiprobe)
  target_include_directories(ktqi_schema_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(ktqi_schema_probe PRIVATE ktq_import_headers)
  if(KTQI_LIBM)
    target_link_libraries(ktqi_schema_probe PRIVATE ${KTQI_LIBM})
  endif()
endif()

if(KTQ_OOT_HIP)
  set(KTQI_TARGETS "${KTQ_OOT_GFX12_TARGETS}")
  set_source_files_properties(ktqi_a8_prep.hip PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  rad_add_plugin(ktqi kernels
    SOURCES
      rows.c nt.c rerank.c pin.c moe.c moe_ref.c
      $<TARGET_OBJECTS:ktq_embed_host>
      $<TARGET_OBJECTS:ktq_import_c>
    HIP_SOURCES
      ktqi_nt_mad_int.hip
      ktqi_nt_mad_frac.hip
      ktqi_moe_mad_int.hip
      ktqi_moe_mad_frac.hip
      ktqi_a8_prep.hip
      ktqi_a8_gemm.hip
      ktqi_rerank.hip
      embed_ktqi.hip
      embed_tq.hip
    INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
    LIBS ktq_import_headers Threads::Threads
    GPU_TARGETS ${KTQI_TARGETS}
  )
  set_target_properties(ktqi PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
  target_compile_options(ktqi PRIVATE $<$<COMPILE_LANGUAGE:C>:${KTQI_C_FLAGS}>)
  option(KTQI_ALIGN_PAGE "Start every ktqi device function on a 4 KB boundary" ON)
  if(KTQI_ALIGN_PAGE)
    target_compile_options(ktqi PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-falign-functions=4096>)
  endif()
  string(REPLACE ";" " " _ktqi_bt "${KTQI_TARGETS}")
  set(KTQI_BUILD_ID "" CACHE STRING "Build id reported by rad_plugin_info")
  set(_ktqi_id "${KTQI_BUILD_ID}")
  if(NOT _ktqi_id)
    execute_process(COMMAND git -C ${KTQ_OOT_ROOT} describe --always --dirty=+dirty --abbrev=12
                    OUTPUT_VARIABLE _ktqi_id OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  endif()
  if(NOT _ktqi_id)
    set(_ktqi_id "nogit")
  endif()
  target_compile_definitions(ktqi PRIVATE
    "KTQI_BUILD_TARGET=\"${_ktqi_bt}\""
    "KTQI_BUILD_ID=\"${_ktqi_id}\""
  )
  if(KTQI_LIBM)
    target_link_libraries(ktqi PRIVATE ${KTQI_LIBM})
  endif()
endif()

# Guard GPU test targets when building inside the monorepo without a physical card if needed;
# they still compile cleanly with HIP_ARCHITECTURES=KTQI_TARGETS.
if(KTQ_OOT_HIP AND KTQ_BUILD_TESTS)
  add_executable(ktqi_gpu_test tests/ktqi_gpu_test.hip pin.c $<TARGET_OBJECTS:ktq_import_c>)
  set_source_files_properties(tests/ktqi_gpu_test.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(ktqi_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(ktqi_gpu_test PRIVATE ktq_import_headers)

  add_executable(ktqi_test_twopass tests/test_twopass.hip tests/ktqi_twopass_ref.c pin.c $<TARGET_OBJECTS:ktq_import_c>)
  set_source_files_properties(tests/test_twopass.hip PROPERTIES LANGUAGE HIP)
  set_source_files_properties(tests/ktqi_twopass_ref.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  target_include_directories(ktqi_test_twopass PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tests)

  add_executable(ktqi_test_ks tests/test_ks.hip pin.c $<TARGET_OBJECTS:ktq_import_c>)
  set_source_files_properties(tests/test_ks.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(ktqi_test_ks PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(ktqi_test_r16 tests/test_r16.hip $<TARGET_OBJECTS:ktq_import_c>)
  set_source_files_properties(tests/test_r16.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(ktqi_test_r16 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(ktqi_test_aq tests/test_aq.hip tests/ktqi_twopass_ref.c $<TARGET_OBJECTS:ktq_import_c>)
  set_source_files_properties(tests/test_aq.hip PROPERTIES LANGUAGE HIP COMPILE_OPTIONS "-ffp-contract=off")
  set_source_files_properties(tests/ktqi_twopass_ref.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  target_include_directories(ktqi_test_aq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tests)

  add_executable(ktqi_test_rerank tests/test_rerank.hip rerank_ref.c $<TARGET_OBJECTS:ktq_import_c>)
  set_source_files_properties(tests/test_rerank.hip PROPERTIES LANGUAGE HIP)
  set_source_files_properties(rerank_ref.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  target_include_directories(ktqi_test_rerank PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(ktqi_test_moe tests/test_moe.hip moe_ref.c $<TARGET_OBJECTS:ktq_import_c>)
  set_source_files_properties(tests/test_moe.hip PROPERTIES LANGUAGE HIP)
  set_source_files_properties(moe_ref.c PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  target_include_directories(ktqi_test_moe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/tests)

  add_executable(ktqi_bench_twopass tests/bench_twopass.hip ktqi_a8_prep.hip ktqi_a8_gemm.hip pin.c)
  set_source_files_properties(tests/bench_twopass.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(ktqi_bench_twopass PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  rad_hipify(ktqi_bench_twopass ${KTQI_TARGETS})

  add_executable(embed_ktqi_gpu_test
    tests/embed_ktqi_gpu_test.hip
    embed_ktqi.hip embed_tq.hip
    $<TARGET_OBJECTS:ktq_embed_host>
    $<TARGET_OBJECTS:ktq_import_c>
  )
  set_source_files_properties(tests/embed_ktqi_gpu_test.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(embed_ktqi_gpu_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

  foreach(t ktqi_gpu_test ktqi_test_twopass ktqi_test_ks ktqi_test_r16 ktqi_test_aq ktqi_test_rerank ktqi_test_moe ktqi_bench_twopass embed_ktqi_gpu_test)
    target_link_libraries(${t} PRIVATE ktq_import_headers)
    if(KTQI_DL)
      target_link_libraries(${t} PRIVATE ${KTQI_DL})
    endif()
    if(KTQI_LIBM)
      target_link_libraries(${t} PRIVATE ${KTQI_LIBM})
    endif()
    set_target_properties(${t} PROPERTIES HIP_ARCHITECTURES "${KTQI_TARGETS}")
  endforeach()

  add_test(NAME ktqi_gpu_test COMMAND ktqi_gpu_test $<TARGET_FILE:ktqi>)
  set_tests_properties(ktqi_gpu_test PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 300)
  add_test(NAME ktqi_twopass COMMAND ktqi_test_twopass $<TARGET_FILE:ktqi>)
  set_tests_properties(ktqi_twopass PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 600)
  add_test(NAME ktqi_twopass_nofuse COMMAND ktqi_test_twopass $<TARGET_FILE:ktqi> --nofuse)
  set_tests_properties(ktqi_twopass_nofuse PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 600)
  add_test(NAME ktqi_ks COMMAND ktqi_test_ks $<TARGET_FILE:ktqi>)
  set_tests_properties(ktqi_ks PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 300)
  add_test(NAME ktqi_r16 COMMAND ktqi_test_r16 $<TARGET_FILE:ktqi>)
  set_tests_properties(ktqi_r16 PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 300)
  add_test(NAME ktqi_aq COMMAND ktqi_test_aq $<TARGET_FILE:ktqi>)
  set_tests_properties(ktqi_aq PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 300)
  add_test(NAME ktqi_rerank COMMAND ktqi_test_rerank $<TARGET_FILE:ktqi> --quick)
  set_tests_properties(ktqi_rerank PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 900)
  add_test(NAME ktqi_moe COMMAND ktqi_test_moe $<TARGET_FILE:ktqi>)
  set_tests_properties(ktqi_moe PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 900)
  add_test(NAME embed_ktqi_gpu_test COMMAND embed_ktqi_gpu_test --check-only)
  set_tests_properties(embed_ktqi_gpu_test PROPERTIES LABELS "gpu" RESOURCE_LOCK card TIMEOUT 180)
endif()
