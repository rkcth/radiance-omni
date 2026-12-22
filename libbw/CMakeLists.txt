# libbw -- NVIDIA Blackwell (sm_120) CUDA kernel plugin for Radiance.
#
# Targets BOTH workstation/server RTX PRO 6000 (96 GB, GB202) and consumer RTX 5070 Ti
# (16 GB GDDR7, GB203) via CMAKE_CUDA_ARCHITECTURES="120;120-virtual" (native sm_120 SASS +
# forward-compatible PTX).
#
# Pure host declaration sources (bw_plugin.cpp, bw_rows.cpp, bw_shapes.cpp) compile without
# CUDA so schema verification (`rad-schemas`, `ops_doc_check.sh`) works on CPU-only hosts too.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libbw LANGUAGES C CXX CUDA)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
  set(RAD_CUDA_FOUND ON)
endif()

set(BW_HOST_SRCS
  bw_plugin.cpp
  bw_rows.cpp
  bw_shapes.cpp
  bw_iqr_layout.cpp
  bw_ktqi_layout.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/ktqimport/common/ktq_hpack.c
)
set_source_files_properties(
  ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/ktqimport/common/ktq_hpack.c
  PROPERTIES COMPILE_OPTIONS "-std=c99;-ffp-contract=off;-fno-fast-math")

set(BW_KTQ_INCLUDES
  ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/ktqimport/include
  ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/ktqimport/common
  ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/ktqi
)

set(BW_KTQ_ORACLE_SRCS
  ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/ktqimport/common/ktq_decode.c
  ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/ktqimport/common/ktqi_decode.c
  ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/ktqimport/common/ktq_hpack.c
)
set_source_files_properties(${BW_KTQ_ORACLE_SRCS} PROPERTIES
  COMPILE_OPTIONS "-std=c99;-ffp-contract=off;-fno-fast-math")

set(BW_CUDA_SRCS
  bw_norm.cu
  bw_elem.cu
  bw_rope_kv.cu
  bw_attn.cu
  bw_gemm.cu
  bw_gemm_q.cu
  bw_gemm_fp4.cu
  bw_iqr.cu
  bw_ktqi.cu
  bw_ktqi_moe.cu
  bw_quant_act.cu
  bw_fp8_quant.cu
  bw_dflash.cu
  bw_sample.cu
  bw_hc.cu
  bw_mhc.cu
  bw_gdn.cu
  bw_moe.cu
  bw_moe_fp4.cu
  bw_ple_vision.cu
  bw_mla_qsa.cu
  bw_sparse_kv.cu
  bw_ar.cu
  bw_lora.cu
  bw_spechub.cu
  bw_ml5.cu
  bw_sdsa.cu
)

if(RAD_CUDA_FOUND)
  find_package(CUDAToolkit REQUIRED)
  find_package(Threads REQUIRED)

  # Default to sm_120 native SASS + sm_120 virtual PTX for RTX PRO 6000 & RTX 5070 Ti.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "120;120-virtual")
  endif()

  add_library(libbw MODULE ${BW_HOST_SRCS} ${BW_CUDA_SRCS})
  target_link_libraries(libbw PRIVATE radiance::abi CUDA::cudart CUDA::cublasLt Threads::Threads)
  target_compile_definitions(libbw PRIVATE RAD_HAVE_CUDA=1)
  target_include_directories(libbw PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/spechub ${BW_KTQ_INCLUDES})
  set_target_properties(libbw PROPERTIES
    PREFIX ""
    OUTPUT_NAME "libbw"
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION OFF
    LIBRARY_OUTPUT_DIRECTORY ${RAD_PLUGIN_OUT}/kernels)
  # Preserve Radiance's cross-rank determinism policy (--fmad=false, IEEE-754 div/sqrt/ftz);
  # hot GEMM/quant loops use explicit fmaf() where FMA is desired.
  target_compile_options(libbw PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--expt-extended-lambda;--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true>)
  # Pin strict IEEE FP64/FP32 non-contraction explicitly on bw_spechub.cu (bit-exact traversal).
  set_source_files_properties(bw_spechub.cu PROPERTIES
    COMPILE_OPTIONS "--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true")

  install(TARGETS libbw LIBRARY DESTINATION ${CMAKE_INSTALL_DATADIR}/radiance/kernels)

  # Parity selftest comparing libbw directly against libref on live Blackwell hardware.
  add_executable(bw_selftest bw_selftest.cpp ${BW_KTQ_ORACLE_SRCS})
  target_link_libraries(bw_selftest PRIVATE radiance::abi CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS})
  target_compile_definitions(bw_selftest PRIVATE RAD_HAVE_CUDA=1)
  target_include_directories(bw_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/spechub ${BW_KTQ_INCLUDES})
  set_target_properties(bw_selftest PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  add_dependencies(bw_selftest libbw)
  if(TARGET libref)
    add_dependencies(bw_selftest libref)
  endif()
  install(TARGETS bw_selftest RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
else()
  # Host-only schema probe plugin (never installed into kernels/, lives in testkernels/ so
  # tests/kernel_schema_sync.sh and tools/ops_doc_check.sh verify 0 schema disagreements on CPU).
  if(RAD_BUILD_TESTS)
    find_package(Threads REQUIRED)
    add_library(bw_schema_probe MODULE ${BW_HOST_SRCS} bw_stubs.cpp)
    target_link_libraries(bw_schema_probe PRIVATE radiance::abi Threads::Threads)
    target_include_directories(bw_schema_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/spechub ${BW_KTQ_INCLUDES})
    file(MAKE_DIRECTORY ${RAD_PLUGIN_OUT}/testkernels/bwprobe)
    set_target_properties(bw_schema_probe PROPERTIES
      PREFIX ""
      OUTPUT_NAME "bw_schema_probe"
      LIBRARY_OUTPUT_DIRECTORY ${RAD_PLUGIN_OUT}/testkernels/bwprobe)

    # Also build bw_selftest in CPU-only mode so `--cpu-dry-run` validates every libref call,
    # buffer size, and expected-value assertion locally without a GPU.
    add_executable(bw_selftest bw_selftest.cpp ${BW_KTQ_ORACLE_SRCS})
    target_link_libraries(bw_selftest PRIVATE radiance::abi Threads::Threads ${CMAKE_DL_LIBS})
    target_include_directories(bw_selftest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/spechub ${BW_KTQ_INCLUDES})
    set_target_properties(bw_selftest PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    add_dependencies(bw_selftest bw_schema_probe libref)
  endif()
endif()
