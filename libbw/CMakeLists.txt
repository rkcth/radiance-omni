# libbw -- NVIDIA Ada Lovelace (sm_89) & Blackwell (sm_120) unified CUDA kernel plugin for Radiance.
#
# Targets Ada Lovelace (RTX 4090 / 4080 / 4070 Ti Super / L40S, sm_89) AND Blackwell
# (RTX 5060 Ti / 5070 Ti / 5080 / 5090 / RTX PRO 6000, sm_120) via deterministic
# CMAKE_CUDA_ARCHITECTURES="89-real;120-real;120-virtual" (CMake >= 3.23) or "89;120".
#
# Note: If -DRAD_BW_ENABLE_SM120A_MXF4=1 is enabled, set
# CMAKE_CUDA_ARCHITECTURES="89-real;120a-real;120-virtual" (never 120a-virtual, which nvcc
# rejects for arch-accelerated MMA).
#
# Pure host declaration sources (bw_plugin.cpp, bw_rows.cpp, bw_shapes.cpp) compile without
# CUDA so schema verification (`rad-schemas`, `ops_doc_check.sh`) works on CPU-only hosts too.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  # Enable C/CXX first, call find_package(radiance) so RAD_CUDA_ARCHITECTURES / CMAKE_CUDA_ARCHITECTURES
  # are inherited BEFORE enable_language(CUDA) can default CMAKE_CUDA_ARCHITECTURES to sm_52!
  project(libbw LANGUAGES C CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR NOT CMAKE_CUDA_ARCHITECTURES)
    if(DEFINED RAD_CUDA_ARCHITECTURES AND RAD_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES "${RAD_CUDA_ARCHITECTURES}" CACHE STRING
          "CUDA target architectures inherited from radiance SDK" FORCE)
    endif()
  endif()
  if(WIN32 AND COMMAND rad_win_enable_cuda)
    rad_win_enable_cuda()
  else()
    enable_language(CUDA)
  endif()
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
  PROPERTIES COMPILE_OPTIONS "$<$<NOT:$<C_COMPILER_ID:MSVC>>:-std=c99;-ffp-contract=off;-fno-fast-math>")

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
  COMPILE_OPTIONS "$<$<NOT:$<C_COMPILER_ID:MSVC>>:-std=c99;-ffp-contract=off;-fno-fast-math>")

set(BW_CUDA_SRCS
  bw_arch_caps.cu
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
  bw_kv_resolve.cu
  bw_ar.cu
  bw_lora.cu
  bw_spechub.cu
  bw_ml5.cu
  bw_sdsa.cu
  bw_audio_gram.cu
  bw_prokv.cu
)

if(RAD_CUDA_FOUND)
  find_package(CUDAToolkit REQUIRED)
  find_package(Threads REQUIRED)

  # Default to sm_89 + sm_120 native SASS + compute_120 virtual PTX (CMake >= 3.23) or 89;120.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR NOT CMAKE_CUDA_ARCHITECTURES)
    set(_bw_cmp0104 "")
    if(POLICY CMP0104)
      cmake_policy(GET CMP0104 _bw_cmp0104)
    endif()
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.23" AND _bw_cmp0104 STREQUAL "NEW")
      set(CMAKE_CUDA_ARCHITECTURES "89-real;120-real;120-virtual")
    else()
      set(CMAKE_CUDA_ARCHITECTURES "89;120")
    endif()
  endif()

  # Pass a single boolean integer macro RAD_BW_HAS_SM120_PTX=1 ONLY when the resolved
  # CMAKE_CUDA_ARCHITECTURES list embeds compute_120+ PTX (never "120-real" / "120a-real" alone).
  rad_cuda_has_sm120_ptx(_bw_has_sm120_ptx "${CMAKE_CUDA_ARCHITECTURES}")

  if(WIN32)
    add_library(libbw SHARED ${BW_HOST_SRCS} ${BW_CUDA_SRCS})
  else()
    add_library(libbw MODULE ${BW_HOST_SRCS} ${BW_CUDA_SRCS})
  endif()
  target_link_libraries(libbw PRIVATE radiance::abi CUDA::cudart CUDA::cublasLt Threads::Threads)
  target_compile_definitions(libbw PRIVATE
    RAD_HAVE_CUDA=1
    RAD_BW_HAS_SM120_PTX=${_bw_has_sm120_ptx})
  target_include_directories(libbw PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/spechub ${BW_KTQ_INCLUDES})
  set_target_properties(libbw PROPERTIES
    PREFIX ""
    OUTPUT_NAME "libbw"
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION OFF
    LIBRARY_OUTPUT_DIRECTORY ${RAD_PLUGIN_OUT}/kernels)
  if(WIN32)
    rad_win_plugin(libbw kernels)
  endif()
  # Preserve Radiance's cross-rank determinism policy (--fmad=false, IEEE-754 div/sqrt/ftz);
  # hot GEMM/quant loops use explicit fmaf() where FMA is desired.
  target_compile_options(libbw PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--expt-extended-lambda;--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true>)
  # Pin strict IEEE FP64/FP32 non-contraction explicitly on bw_spechub.cu (bit-exact traversal).
  set_source_files_properties(bw_spechub.cu PROPERTIES
    COMPILE_OPTIONS "--fmad=false;--ftz=false;--prec-div=true;--prec-sqrt=true")

  if(WIN32)
    install(FILES $<TARGET_FILE:libbw> DESTINATION ${CMAKE_INSTALL_DATADIR}/radiance/kernels)
  else()
    install(TARGETS libbw LIBRARY DESTINATION ${CMAKE_INSTALL_DATADIR}/radiance/kernels)
  endif()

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
    if(WIN32)
      add_library(bw_schema_probe SHARED ${BW_HOST_SRCS} bw_stubs.cpp)
    else()
      add_library(bw_schema_probe MODULE ${BW_HOST_SRCS} bw_stubs.cpp)
    endif()
    target_link_libraries(bw_schema_probe PRIVATE radiance::abi Threads::Threads)
    target_include_directories(bw_schema_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../plugin/spechub ${BW_KTQ_INCLUDES})
    file(MAKE_DIRECTORY ${RAD_PLUGIN_OUT}/testkernels/bwprobe)
    set_target_properties(bw_schema_probe PROPERTIES
      PREFIX ""
      OUTPUT_NAME "bw_schema_probe"
      LIBRARY_OUTPUT_DIRECTORY ${RAD_PLUGIN_OUT}/testkernels/bwprobe)
    if(WIN32)
      rad_win_plugin(bw_schema_probe testkernels/bwprobe)
    endif()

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
