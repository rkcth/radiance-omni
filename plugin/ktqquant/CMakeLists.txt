# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 keptn42
# plugins/ktquant/CMakeLists.txt -- KTQ quantizer importer plugin (host only, ABI 52).

find_library(KTQQUANT_LIBM m)
find_package(Threads REQUIRED)

rad_add_plugin(ktqquant quantizers
  SOURCES
    ktq_quant.cpp
    ktq_src.cpp
    $<TARGET_OBJECTS:ktq_import_c>
  INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}
  LIBS ktq_import_headers Threads::Threads
)
target_compile_options(ktqquant PRIVATE -ffp-contract=off)
if(KTQQUANT_LIBM)
  target_link_libraries(ktqquant PRIVATE ${KTQQUANT_LIBM})
endif()

if(KTQ_BUILD_TESTS)
  add_executable(ktqquant_test
    tests/ktqquant_test.cpp
    $<TARGET_OBJECTS:ktq_import_c>
  )
  target_include_directories(ktqquant_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_options(ktqquant_test PRIVATE -ffp-contract=off)
  target_link_libraries(ktqquant_test PRIVATE ktq_import_headers Threads::Threads ${CMAKE_DL_LIBS})
  if(KTQQUANT_LIBM)
    target_link_libraries(ktqquant_test PRIVATE ${KTQQUANT_LIBM})
  endif()
  add_test(NAME ktqquant_test COMMAND ktqquant_test $<TARGET_FILE:ktqquant>)
  set_tests_properties(ktqquant_test PROPERTIES LABELS "host;unit;fast")
endif()
