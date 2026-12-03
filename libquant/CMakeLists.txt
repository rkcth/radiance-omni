# libquant -- the built-in quantisers (spec §4.5). Host C++, and trellis GPTQ's card path where
# radiance has a device build (HIP or CUDA).
#
# Links rad_abi and nothing else, like every plugin (beside the HIP/CUDA runtime for the card path):
# abi/rad_quant.h is the whole contract, which keeps it substitutable by a third-party quantiser.
# Built in radiance's tree, or standalone against an installed radiance
# (`cmake -S libquant -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`); see cmake/RadAddPlugin.cmake.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(libquant LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
  if(RAD_HIP_FOUND)
    enable_language(HIP)
    rad_hip_rule_fixes()
  elseif(RAD_CUDA_FOUND)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
  endif()
endif()

file(GLOB LQ_SRC CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)

# GPTQ over a trellis grid and the GGML IQ2/IQ3 pack on the card (lq_gpu.h and lq_ggml_gpu.h)
# where radiance has a device build; the host-only build answers --gpus with RAD_E_UNSUPPORTED
# (lq_gpu.cpp) and lq_ggml.cpp keeps its host loop.
set(LQ_HIP_SRC "")
set(LQ_CUDA_SRC "")
if(RAD_HIP_FOUND)
  set(LQ_HIP_SRC ${CMAKE_CURRENT_SOURCE_DIR}/lq_tcq_gpu.hip
                 ${CMAKE_CURRENT_SOURCE_DIR}/lq_ggml_gpu.hip)
elseif(RAD_CUDA_FOUND)
  set(LQ_CUDA_SRC ${CMAKE_CURRENT_SOURCE_DIR}/lq_tcq_gpu.cu
                  ${CMAKE_CURRENT_SOURCE_DIR}/lq_ggml_gpu.cu)
endif()

rad_add_plugin(libquant quantizers SOURCES ${LQ_SRC} HIP_SOURCES ${LQ_HIP_SRC}
               CUDA_SOURCES ${LQ_CUDA_SRC}
               INCLUDES ${CMAKE_CURRENT_SOURCE_DIR})
if(LQ_HIP_SRC OR LQ_CUDA_SRC)
  target_compile_definitions(libquant PRIVATE LQ_CARD=1)
endif()
if(LQ_CUDA_SRC)
  # Emit per-kernel register and local-memory spill stats in build logs to catch sm_120 spills.
  target_compile_options(libquant PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--resource-usage>)
endif()

# -ffp-contract=off: quantiser output is a stored file, so two builds must produce the same bytes. A
# compiler-chosen FMA can move a value on a rounding boundary into the next code. The GGML card
# kernel also needs no fast-math: it must use the host's sqrt/divide/bit rounds. CUDA device units
# get --fmad=false --ftz=false --prec-div=true --prec-sqrt=true via rad_cudafy().
target_compile_options(libquant PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off;-fno-fast-math>
  $<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=off;-fno-fast-math>)

# Optional OpenMP over rows (GPTQ and round-to-nearest over large tables are long serial loops).
# Rows are independent, so the result does not depend on the thread count.
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  target_link_libraries(libquant PRIVATE OpenMP::OpenMP_CXX)
else()
  message(STATUS "libquant: no OpenMP -- quantisers will run single-threaded")
endif()

# GPTQ's Hessian factorisations through LAPACK where OpenBLAS is installed (lq_gptq.cpp): the
# built-in loops are single-threaded and take hours on a 21504-wide down projection.
find_library(LQ_OPENBLAS openblas)
if(LQ_OPENBLAS)
  message(STATUS "libquant: OpenBLAS LAPACK ON (${LQ_OPENBLAS})")
  target_compile_definitions(libquant PRIVATE RAD_LQ_LAPACK=1)
  target_link_libraries(libquant PRIVATE ${LQ_OPENBLAS})
endif()
