# libref -- every op in the conventional vocabulary, naively and generically (spec §17).
#
# Links radiance::abi and nothing else: abi/ is the whole plugin contract, so the plugin stays
# substitutable. Shared helpers (dtype conversions, parameter readers) come inline from the ABI
# headers.
# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S libref -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`); see cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libref LANGUAGES C CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

file(GLOB REF_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

# gemm_nt_ggml reads llama.cpp's blocks through libquant's one definition of them, compiled from
# its sources as the core compiles them (nothing is linked, so abi/ stays the whole contract). Out
# of tree, where libquant's sources are not beside libref, the row is simply absent.
set(REF_GGML_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../libquant)
if(EXISTS ${REF_GGML_DIR}/lq_ggml_planes.cpp)
  list(APPEND REF_SRC ${REF_GGML_DIR}/lq_ggml_planes.cpp ${REF_GGML_DIR}/lq_ggml_dequant.cpp
                      ${REF_GGML_DIR}/lq_ggml_tables.cpp)
  set(REF_HAVE_GGML ON)
endif()

# Phase 1 + Phase 2 KTQ / EXL3 CPU reference ops (dense, MoE, quantized embeddings, ktq_hpack).
set(REF_KTQ_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/ktqimport)
if(EXISTS ${REF_KTQ_DIR}/include/ktqi_abi.h AND EXISTS ${REF_KTQ_DIR}/common/ktqi_decode.c AND
   EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/ktqi/ktqi.h)
  list(APPEND REF_SRC
    ${REF_KTQ_DIR}/common/ktq_decode.c
    ${REF_KTQ_DIR}/common/ktqi_decode.c
    ${REF_KTQ_DIR}/common/ktq_hpack.c)
  set_source_files_properties(
    ${REF_KTQ_DIR}/common/ktq_decode.c
    ${REF_KTQ_DIR}/common/ktqi_decode.c
    ${REF_KTQ_DIR}/common/ktq_hpack.c
    PROPERTIES COMPILE_OPTIONS "-std=c99;-ffp-contract=off;-fno-fast-math")
  set(REF_HAVE_KTQI ON)
endif()

rad_add_plugin(libref kernels SOURCES ${REF_SRC})
if(REF_HAVE_GGML)
  target_compile_definitions(libref PRIVATE REF_HAVE_GGML=1)
  target_include_directories(libref PRIVATE ${REF_GGML_DIR})
endif()
if(REF_HAVE_KTQI)
  find_package(Threads REQUIRED)
  target_compile_definitions(libref PRIVATE REF_HAVE_KTQI=1)
  target_include_directories(libref PRIVATE
    ${REF_KTQ_DIR}/include
    ${REF_KTQ_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/ktqi)
  target_link_libraries(libref PRIVATE Threads::Threads)
endif()

# -ffp-contract=off is a correctness flag: rad-kbench compares kernels against this reference to a
# tolerance, so `a*b + c` must round twice and give the same result under any compiler
# (libref/ref_common.h).
target_compile_options(libref PRIVATE -ffp-contract=off)

# Optional OpenMP over the outer dimension only. One thread owns whole output elements and there is
# no reduction() clause, so results are bit-identical at any thread count.
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(libref PRIVATE OpenMP::OpenMP_CXX)
else()
  message(STATUS "libref: no OpenMP -- the reference will run single-threaded")
endif()
