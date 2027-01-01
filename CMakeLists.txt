cmake_minimum_required(VERSION 3.21)
# VERSION is the server release that /version reports. The plugin ABI version is separate and is
# read from abi/rad_abi.h below.
project(radiance VERSION 3.4.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT WIN32)
  include(CheckPIESupported)
  check_pie_supported(OUTPUT_VARIABLE RAD_PIE_OUT LANGUAGES C CXX)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# A cache STRING, not option(): option() is boolean, so AUTO would collapse to OFF and skip
# detection.
set(RAD_WITH_HIP "AUTO" CACHE STRING "ON | OFF | AUTO -- build the HIP backend and device kernels")
set_property(CACHE RAD_WITH_HIP PROPERTY STRINGS ON OFF AUTO)
set(RAD_WITH_CUDA "AUTO" CACHE STRING "ON | OFF | AUTO -- build the CUDA backend and Ada (sm_89) + Blackwell (sm_120) kernels")
set_property(CACHE RAD_WITH_CUDA PROPERTY STRINGS ON OFF AUTO)
option(RADIANCE_CUDA "Alias for RAD_WITH_CUDA=ON" OFF)
if(RADIANCE_CUDA)
  set(RAD_WITH_CUDA "ON")
endif()
set(RAD_WITH_FFMPEG "AUTO" CACHE STRING
    "ON | OFF | AUTO -- decode image, video and audio parts with libavformat/libavcodec/libswscale/libswresample")
set_property(CACHE RAD_WITH_FFMPEG PROPERTY STRINGS ON OFF AUTO)
option(RAD_BUILD_TESTS "Build the test suite"                            ON)
option(RAD_OMNI_ONLY   "Enable radiance-omni-only features (OMNI-ONLY -- DO NOT UPSTREAM)" ON)
option(RAD_ENABLE_KV_ROLLBACK_TEST_HOOK "Compile the test-only device KV rollback observer" OFF)
option(RAD_ASAN        "Build host code with AddressSanitizer and UBSan"  OFF)
option(RAD_TSAN        "Build host code with ThreadSanitizer"             OFF)
# LLVM 24's VOPD pairing is not repeatable unless patched (docker/llvm-vopd-pairing.patch); when
# OFF, pairing is disabled on LLVM 24. See rad_hip_repeatable in cmake/RadAddPlugin.cmake.
option(RAD_HIP_VOPD_REPEATABLE "The HIP compiler's VOPD pairing is repeatable (the image's LLVM 24 is)" OFF)
# Default is to embed the path of the build-time ROCm directory as an RPATH in all executables,
# so it can be found at runtime even if it's in a non-standard location (e.g., /opt/rocm). This
# is unnecessary when using a system ROCm installation, and some packaging systems (Fedora)
# reject it.
option(RAD_HIP_RPATH   "Embed the ROCm runtime path in all executables"   ON)

if(RAD_OMNI_ONLY)
  # OMNI-ONLY — DO NOT UPSTREAM: exposes Radiance Omni smart auto-defaults and opt-out switches.
  # Setting -DRAD_OMNI_ONLY=OFF builds 100% stock upstream behavior without modifying abi/.
  add_compile_definitions(RAD_OMNI_ONLY=1)
endif()

if(WIN32)
  include(${CMAKE_CURRENT_SOURCE_DIR}/win/cmake/RadWindows.cmake)
endif()

# ---------------------------------------------------------------- HIP detection
# RAD_GPU_TARGETS lists the offload architectures device kernels are compiled for. Which cards the
# engine serves is decided by the installed kernel plugins, not here (spec §18). Unset means
# enumerate this machine's devices with the ROCm toolchain.
#
# A kernel library covering only some architectures narrows the list with rad_plugin_gpu_targets()
# and skips itself when the intersection is empty (libr4d is RDNA4-only).
#
# Without ROCm the host backend is built, a supported configuration that exercises everything
# except device kernels.
set(RAD_HIP_FOUND OFF)
if(NOT RAD_WITH_HIP STREQUAL "OFF")
  find_program(RAD_HIPCC hipcc
    HINTS /opt/rocm/bin /opt/rocm/llvm/bin "${ROCM_PATH}" ENV ROCM_PATH ENV HIP_PATH
    PATH_SUFFIXES bin llvm/bin lib/llvm/bin)
  if(RAD_HIPCC)
    execute_process(COMMAND ${RAD_HIPCC} --version OUTPUT_VARIABLE RAD_HIPCC_VER ERROR_QUIET)
    set(RAD_HIP_FOUND ON)
  elseif(RAD_WITH_HIP STREQUAL "ON")
    message(FATAL_ERROR "RAD_WITH_HIP=ON but hipcc was not found.")
  endif()
endif()

if(RAD_HIP_FOUND AND NOT DEFINED RAD_GPU_TARGETS)
  # amdgpu-arch / offload-arch print one architecture per visible device, integrated graphics
  # included. Plugins filter the list to what they serve.
  find_program(RAD_ARCH_TOOL NAMES amdgpu-arch offload-arch
               HINTS /opt/rocm/bin /opt/rocm/llvm/bin "${ROCM_PATH}" ENV ROCM_PATH ENV HIP_PATH
               PATH_SUFFIXES bin llvm/bin lib/llvm/bin)
  if(RAD_ARCH_TOOL)
    execute_process(COMMAND ${RAD_ARCH_TOOL} OUTPUT_VARIABLE RAD_ARCH_OUT
                    RESULT_VARIABLE RAD_ARCH_RC ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(RAD_ARCH_RC EQUAL 0)
      string(REPLACE "\n" ";" RAD_ARCH_OUT "${RAD_ARCH_OUT}")
      list(FILTER RAD_ARCH_OUT INCLUDE REGEX "^gfx")
      list(REMOVE_DUPLICATES RAD_ARCH_OUT)
      set(RAD_GPU_TARGETS ${RAD_ARCH_OUT})
    endif()
  endif()
  if(NOT RAD_GPU_TARGETS)
    # No card attached: do not guess an architecture. Decline the device build and say how to
    # request one.
    set(RAD_HIP_FOUND OFF)
    message(WARNING
      "radiance: hipcc was found but no AMD GPU could be enumerated, so this build has no device "
      "kernels. To cross-compile them anyway, name the architectures: -DRAD_GPU_TARGETS=gfx1201 "
      "(semicolon-separated for several).")
  endif()
endif()

if(RAD_HIP_FOUND)
  message(STATUS "radiance: HIP backend ON, targets ${RAD_GPU_TARGETS}")
elseif(RAD_WITH_HIP STREQUAL "OFF")
  message(STATUS "radiance: HIP backend OFF by request -- host backend only")
elseif(NOT RAD_HIPCC)
  message(WARNING
    "radiance: HIP backend OFF -- hipcc was not found, so this build has no device kernels.\n"
    "  Expected on a machine without ROCm, wrong on one with cards. Looked in /opt/rocm/bin, "
    "/opt/rocm/llvm/bin and $ROCM_PATH.")
endif()

# ---------------------------------------------------------------- CUDA detection (Ada sm_89 + Blackwell sm_120)
# Supports Ada Lovelace (RTX 40-series / L40S, sm_89) AND Blackwell (RTX 50-series / RTX PRO 6000,
# sm_120) in one unified fatbin via deterministic CMake >= 3.23 target selection:
# "89-real;120-real;120-virtual" (native sm_89 SASS + native sm_120 SASS + compute_120 PTX),
# falling back cleanly to "89;120" on older CMake.
set(RAD_CUDA_FOUND OFF)
if(NOT RAD_WITH_CUDA STREQUAL "OFF")
  find_program(RAD_NVCC nvcc HINTS /usr/local/cuda/bin ENV CUDA_HOME ENV CUDA_PATH PATH_SUFFIXES bin)
  if(RAD_NVCC)
    if(WIN32 AND (NOT DEFINED CMAKE_CUDA_HOST_COMPILER OR NOT CMAKE_CUDA_HOST_COMPILER))
      # On Windows, nvcc requires MSVC cl.exe as its host compiler; Clang targeting
      # x86_64-pc-windows-msvc shares the exact same MSVC C++ ABI and /MD UCRT runtime.
      find_program(_rad_msvc_cl cl)
      if(_rad_msvc_cl)
        set(CMAKE_CUDA_HOST_COMPILER "${_rad_msvc_cl}" CACHE FILEPATH
            "CUDA host compiler (MSVC cl.exe)" FORCE)
        message(STATUS "radiance(win): using CUDA host compiler ${CMAKE_CUDA_HOST_COMPILER}")
      endif()
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR NOT CMAKE_CUDA_ARCHITECTURES)
      set(_rad_cmp0104 "")
      if(POLICY CMP0104)
        cmake_policy(GET CMP0104 _rad_cmp0104)
      endif()
      if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.23" AND _rad_cmp0104 STREQUAL "NEW")
        set(CMAKE_CUDA_ARCHITECTURES "89-real;120-real;120-virtual" CACHE STRING
            "CUDA target architectures (Ada sm_89 SASS + Blackwell sm_120 SASS + compute_120 PTX)" FORCE)
      else()
        set(CMAKE_CUDA_ARCHITECTURES "89;120" CACHE STRING
            "CUDA target architectures (Ada sm_89 + Blackwell sm_120)" FORCE)
      endif()
    endif()
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
      if(WIN32)
        rad_win_enable_cuda()
      else()
        enable_language(CUDA)
      endif()
      if(RAD_WITH_CUDA STREQUAL "ON")
        find_package(CUDAToolkit REQUIRED)
      else()
        find_package(CUDAToolkit QUIET)
      endif()
      if(CUDAToolkit_FOUND)
        set(RAD_CUDA_FOUND ON)
        message(STATUS "radiance: CUDA backend ON, architectures '${CMAKE_CUDA_ARCHITECTURES}' (${CMAKE_CUDA_COMPILER})")
      else()
        message(STATUS "radiance: CUDA compiler found but CUDAToolkit missing -- CUDA backend OFF")
      endif()
    elseif(RAD_WITH_CUDA STREQUAL "ON")
      message(FATAL_ERROR "RAD_WITH_CUDA=ON but CMake could not enable the CUDA compiler.")
    endif()
  elseif(RAD_WITH_CUDA STREQUAL "ON")
    message(FATAL_ERROR "RAD_WITH_CUDA=ON (or RADIANCE_CUDA=ON) but nvcc was not found.")
  endif()
endif()

# ASan + UBSan for host code only. AMD's amdgcn ASan needs xnack+ for its page-fault-based shadow,
# and RDNA has no xnack, so the generator expressions keep the flags off HIP. Device kernels rely on
# rad-kbench's red zones instead: a poisoned margin around every operand and scratch allocation,
# checked after the launch, which catches out-of-bounds writes.
#
# TSan, likewise host code only, for the threaded host paths (scheduler, server, stager, tokenizer
# cache). libgomp is not instrumented, so tests run it with one thread (tests/CMakeLists.txt).
if(RAD_ASAN AND RAD_TSAN)
  message(FATAL_ERROR "RAD_ASAN and RAD_TSAN cannot be combined; use a build directory for each.")
endif()
if(RAD_ASAN)
  # -fdata-sections gives each global its own aligned section, avoiding a Clang 22 ASan+UBSan
  # codegen bug that emits a global's label before .p2align in shared .rodata and aborts in
  # __asan_register_globals.
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>
                      $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>
                      $<$<COMPILE_LANGUAGE:CXX>:-fno-sanitize-recover=all>
                      $<$<COMPILE_LANGUAGE:CXX>:-fdata-sections>)
  add_link_options(-fsanitize=address,undefined)
endif()
if(RAD_TSAN)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-fsanitize=thread>
                      $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>)
  add_link_options(-fsanitize=thread)
endif()

add_compile_options(
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wextra>
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Wno-missing-field-initializers>)

# Host-only compiler and linker hardening (never passed to HIP or CUDA device translation units).
if(NOT WIN32)
include(CheckCCompilerFlag)
include(CheckCXXCompilerFlag)
include(CheckCSourceCompiles)
include(CheckCXXSourceCompiles)
foreach(_flag IN ITEMS
    -fstack-protector-strong
    -fstack-clash-protection
    -ftrivial-auto-var-init=zero
    -Wformat
    -Wformat-security)
  string(MAKE_C_IDENTIFIER "RAD_FLAG${_flag}" _var)
  check_c_compiler_flag("${_flag}" "${_var}_C")
  if(${_var}_C)
    add_compile_options($<$<COMPILE_LANGUAGE:C>:${_flag}>)
  endif()
  check_cxx_compiler_flag("${_flag}" "${_var}_CXX")
  if(${_var}_CXX)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:${_flag}>)
  endif()
endforeach()
if(NOT RAD_ASAN AND NOT RAD_TSAN)
  set(_rad_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
  set(CMAKE_REQUIRED_FLAGS "-O2 -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=3 -Werror")
  check_c_source_compiles("#include <string.h>\nint main(void){char b[4];memcpy(b,\"hi\",3);return b[0];}" RAD_FORTIFY3_C)
  check_cxx_source_compiles("#include <string.h>\nint main(void){char b[4];memcpy(b,\"hi\",3);return b[0];}" RAD_FORTIFY3_CXX)
  set(CMAKE_REQUIRED_FLAGS "${_rad_saved_req_flags}")
  if(RAD_FORTIFY3_C)
    add_compile_options(
      $<$<AND:$<COMPILE_LANGUAGE:C>,$<NOT:$<CONFIG:Debug>>>:-U_FORTIFY_SOURCE>
      $<$<AND:$<COMPILE_LANGUAGE:C>,$<NOT:$<CONFIG:Debug>>>:-D_FORTIFY_SOURCE=3>)
  else()
    add_compile_options(
      $<$<AND:$<COMPILE_LANGUAGE:C>,$<NOT:$<CONFIG:Debug>>>:-U_FORTIFY_SOURCE>
      $<$<AND:$<COMPILE_LANGUAGE:C>,$<NOT:$<CONFIG:Debug>>>:-D_FORTIFY_SOURCE=2>)
  endif()
  if(RAD_FORTIFY3_CXX)
    add_compile_options(
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-U_FORTIFY_SOURCE>
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-D_FORTIFY_SOURCE=3>)
  else()
    add_compile_options(
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-U_FORTIFY_SOURCE>
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-D_FORTIFY_SOURCE=2>)
  endif()
endif()

# A GNU build-id on every binary: rad-kbench names its reference cache by the build-ids of a kernel
# library and what it links, and caches nothing for a library that has none. GCC and most distros'
# clang pass --build-id by default; a clang configured without ENABLE_LINKER_BUILD_ID does not.
include(CheckLinkerFlag)
check_linker_flag(CXX "-Wl,--build-id=sha1" RAD_LINKER_BUILD_ID)
if(RAD_LINKER_BUILD_ID)
  add_link_options(-Wl,--build-id=sha1)
endif()
# Use LINKER: prefix so CMake translates cleanly to -Wl,-z,... for C/CXX/HIP and -Xlinker=-z,... for CUDA.
foreach(_lopt IN ITEMS -z,relro -z,now -z,noexecstack)
  string(MAKE_C_IDENTIFIER "RAD_LFLAG_${_lopt}" _lvar)
  check_linker_flag(CXX "LINKER:${_lopt}" "${_lvar}")
  if(${_lvar})
    add_link_options("LINKER:${_lopt}")
  endif()
endforeach()
endif()

# Before the ABI: its INSTALL_INTERFACE path uses CMAKE_INSTALL_INCLUDEDIR, which would otherwise
# expand to nothing and silently export the wrong include directory.
include(GNUInstallDirs)

# ---------------------------------------------------------------- the ABI
# Header-only, and the only thing plugins compile against.
add_library(rad_abi INTERFACE)
# Plugins link radiance::abi: an ALIAS here, an imported target when installed, so rad_add_plugin
# (cmake/RadAddPlugin.cmake) needs one body for both.
add_library(radiance::abi ALIAS rad_abi)
set_target_properties(rad_abi PROPERTIES EXPORT_NAME abi)
# CMAKE_INSTALL_FULL_DATADIR, not a literal "share", so it follows the plugin install destination.
set(RAD_DEFAULT_HOME "${CMAKE_INSTALL_FULL_DATADIR}/radiance" CACHE STRING "default $RADIANCE_HOME")
target_include_directories(rad_abi INTERFACE
  # abi/ plus kernelcommon/mguard/ (extension op wire/schema headers installed alongside abi/),
  # not the repo root, so a plugin sees only the installed SDK headers, never core/ or arch/.
  # Generator expressions because the target is exported, and install(EXPORT) rejects a source
  # path. Plugins write `#include "rad_abi.h"` and `#include "mguard_wire.h"` both in-tree and
  # installed.
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/abi>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/kernelcommon/mguard>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/kernelcommon/npack>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/radiance>)
target_compile_definitions(rad_abi INTERFACE RAD_DEFAULT_HOME="${RAD_DEFAULT_HOME}")
if(RAD_OMNI_ONLY)
  # OMNI-ONLY — DO NOT UPSTREAM: propagate RAD_OMNI_ONLY=1 to installed/out-of-tree SDK consumers
  # so plugins built via find_package(radiance) see the exact same abi/ dtype & helper definitions.
  target_compile_definitions(rad_abi INTERFACE RAD_OMNI_ONLY=1)
endif()

if(RAD_HIP_FOUND)
  target_compile_definitions(rad_abi INTERFACE RAD_HAVE_HIP=1)
  # Host translation units such as core/device/hip.cpp use the ordinary C++ compiler and need the
  # HIP headers explicitly.
  #
  # SYSTEM: hipcc already has this directory as a system include. A plain -I would take precedence
  # and make ROCm headers warn in every plugin (rad_abi is an INTERFACE dependency of all of them).
  #
  # BUILD_INTERFACE only: the path is this machine's. The installed package config finds the
  # headers on the consumer's machine (cmake/radiance-config.cmake.in).
  get_filename_component(RAD_ROCM_BIN "${RAD_HIPCC}" DIRECTORY)
  get_filename_component(RAD_ROCM_ROOT "${RAD_ROCM_BIN}" DIRECTORY)
  if(EXISTS "${RAD_ROCM_ROOT}/include/hip/hip_runtime.h")
    set(RAD_ROCM_INCLUDE "${RAD_ROCM_ROOT}/include")
  elseif(EXISTS "/opt/rocm/include/hip/hip_runtime.h")
    set(RAD_ROCM_INCLUDE "/opt/rocm/include")
  endif()
  if(RAD_ROCM_INCLUDE)
    target_include_directories(rad_abi SYSTEM INTERFACE $<BUILD_INTERFACE:${RAD_ROCM_INCLUDE}>)
  else()
    message(FATAL_ERROR
      "hipcc is at ${RAD_HIPCC} but hip/hip_runtime.h is not under ${RAD_ROCM_ROOT}/include "
      "or /opt/rocm/include. Set ROCM_PATH.")
  endif()
  target_compile_definitions(rad_abi INTERFACE __HIP_PLATFORM_AMD__=1)
endif()

if(RAD_CUDA_FOUND)
  target_compile_definitions(rad_abi INTERFACE RAD_HAVE_CUDA=1)
endif()

set(RAD_PLUGIN_OUT ${CMAKE_BINARY_DIR}/radiance_home)
file(MAKE_DIRECTORY ${RAD_PLUGIN_OUT}/kernels ${RAD_PLUGIN_OUT}/architectures)

# Recorded kernel fixtures, copied into the build's $RADIANCE_HOME (where rad-kbench looks; an
# installed prefix has no source tree). data/kernels.rkb lets rad-kbench run with no model: it holds
# geometries, input seeds and libref's answers reduced to a norm and a sample. Re-record with a 27B
# IQ8R container that carries its DFlash2 drafter:
#
#   rad-kbench -m <model.rad> --max-cases 1 --record data/kernels.rkb
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/data/kernels.rkb)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/data/kernels.rkb
                 ${RAD_PLUGIN_OUT}/kernels.rkb COPYONLY)
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/data/kernels.rkb
          DESTINATION ${CMAKE_INSTALL_DATADIR}/radiance)
endif()

# A recording covers one container's geometries, and no single model declares the whole vocabulary.
# The 27B is dense with a DFlash2 drafter and gqa 6; the 35B-A3B IQ8R container is routed
# (moe_gemm_q, the fused router, moe_gather, scale_rows) with an MTP head and gqa 8. Re-record with
#
#   rad-kbench -m <model.rad> --max-cases 1 --record data/kernels_moe.rkb
#
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/data/kernels_moe.rkb)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/data/kernels_moe.rkb
                 ${RAD_PLUGIN_OUT}/kernels_moe.rkb COPYONLY)
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/data/kernels_moe.rkb
          DESTINATION ${CMAKE_INSTALL_DATADIR}/radiance)
endif()
# The published refusal-direction vector for qwen4exp, copied into the built home's vectors/ so a
# Flash-Next container offers the switch with nothing for an operator to install: core/cvec.cpp looks
# for <home>/vectors/<arch>-control-vector.gguf after the sidecar paths. The file is Cudecnik's,
# unchanged (huggingface.co/Cudecnik/Qwen3.8-Flash-Next-refusal-projection; the gguf is sha256
# ef0724c5b79297e4..., the json d4a3dd842506a6fb..., and that is what the measurements in
# docs/GUIDE.md 4.10 were made with). Refresh with:
#
#   huggingface-cli download Cudecnik/Qwen3.8-Flash-Next-refusal-projection \
#     Qwen3.8-Flash-Next-refusal-projection.{gguf,json}
#
# The directions are derived from Qwen3.8-Flash-Next's weights and stay under the Qwen Community
# License 1.0 (data/vectors/LICENSE.qwen-community-1.0.txt, NOTICE); radiance's Apache-2.0 grant
# covers the code that reads them, never the file. It ships loaded only when the deployment asks
# (--control-vector), and the request default is off, because what it removes is a safety behaviour.
# Inkling2's vector ships the same way, and is the one measured in docs/GUIDE.md 4.10 for that
# arch: grenforcer's published directions (huggingface.co/grenforcer/Kintsugi-Inkling-2-Mini-control-vector,
# the `refusal-inkling2-late` pack), stored unit-normalised and remapped from their visit view
# (direction.30..47 -> physical layers 6..23, which is what 2.3's loader validates against the
# physical count). gguf sha256 9d83085565cffb9f..., json dc0cf696597f7636.... No license is stated
# at the source as of shipping; the directions are derived from Kintsugi's Inkling-2-Mini, and
# radiance's Apache-2.0 grant covers the reader, not the file. Measured greedy on the shipped
# iq4r container, 50 harmful / 50 harmless, substitution counted as refusal: harmful delivered
# 49/50 (stock 0/50), harmless 47/50 (stock 43/50); within-boot KL mean 0.42, median 0.007. It
# ships loaded only when the deployment asks, and the request default is off.
file(MAKE_DIRECTORY ${RAD_PLUGIN_OUT}/vectors)
foreach(rrad_vector qwen3.8-flash-next-qwen4exp-2560-48-control-vector.gguf
                    qwen3.8-flash-next-qwen4exp-2560-48-control-vector.json
                    qwen4-35b-a3b-qwen4exp-2048-40-control-vector.gguf
                    qwen4-35b-a3b-qwen4exp-2048-40-control-vector.json
                    inkling-2-mini-inkling2-2304-24-control-vector.gguf
                    inkling-2-mini-inkling2-2304-24-control-vector.json)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/data/vectors/${rrad_vector}
                 ${RAD_PLUGIN_OUT}/vectors/${rrad_vector} COPYONLY)
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/data/vectors/${rrad_vector}
          DESTINATION ${CMAKE_INSTALL_DATADIR}/radiance/vectors)
endforeach()
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/data/vectors/LICENSE.qwen-community-1.0.txt
        DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME qwen-community.LICENSE)

if(RAD_OMNI_ONLY)
  # OMNI-ONLY — DO NOT UPSTREAM: Bundled Qwen4-35B-A3B Cognitive SoftShield (auto-discovered
  # when CAST .hats + omni-defaults are active) and Multilingual Guard v2b (opt-in --multilingual-guard auto).
  foreach(rrad_omni_vec qwen4_cognitive_softshield_v1.bin
                        qwen4_multilingual_guard_v2b_real.bin)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/data/vectors/${rrad_omni_vec})
      configure_file(${CMAKE_CURRENT_SOURCE_DIR}/data/vectors/${rrad_omni_vec}
                     ${RAD_PLUGIN_OUT}/vectors/${rrad_omni_vec} COPYONLY)
      install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/data/vectors/${rrad_omni_vec}
              DESTINATION ${CMAKE_INSTALL_DATADIR}/radiance/vectors)
    endif()
  endforeach()

  # OMNI-ONLY — DO NOT UPSTREAM: Bundled 5-domain-bundle offline KB (compiled from 85 primary-source
  # packs into 11 clean bundle/link files: 38,406 docs, 84,814 edges) + 87 lightweight .skillpack
  # catalogs & bundle_manifest.json stored as a compact ~10.2 MiB tarball and unpacked automatically
  # into build/radiance_home and ${CMAKE_INSTALL_DATADIR}/radiance/{coproc_kb,skillpacks}.
  set(RAD_OMNI_KB_TAR "${CMAKE_CURRENT_SOURCE_DIR}/data/coproc_kb/omni_kb_bundle.tar.gz")
  if(EXISTS "${RAD_OMNI_KB_TAR}")
    set(RAD_OMNI_KB_STAMP "${RAD_PLUGIN_OUT}/.omni_kb_bundle.stamp")
    add_custom_command(
      OUTPUT "${RAD_OMNI_KB_STAMP}"
      COMMAND ${CMAKE_COMMAND} -E make_directory "${RAD_PLUGIN_OUT}"
      COMMAND ${CMAKE_COMMAND} -E tar xzf "${RAD_OMNI_KB_TAR}"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              "${CMAKE_CURRENT_SOURCE_DIR}/data/coproc_kb/PROVENANCE_LICENSES.md"
              "${RAD_PLUGIN_OUT}/coproc_kb/PROVENANCE_LICENSES.md"
      COMMAND ${CMAKE_COMMAND} -E touch "${RAD_OMNI_KB_STAMP}"
      WORKING_DIRECTORY "${RAD_PLUGIN_OUT}"
      DEPENDS "${RAD_OMNI_KB_TAR}" "${CMAKE_CURRENT_SOURCE_DIR}/data/coproc_kb/PROVENANCE_LICENSES.md"
      COMMENT "Unpacking Radiance Omni offline KB + skillpacks bundle into radiance_home"
    )
    add_custom_target(rad_omni_kb_unpack ALL DEPENDS "${RAD_OMNI_KB_STAMP}")

    install(CODE "
      if(IS_ABSOLUTE \"${CMAKE_INSTALL_DATADIR}\")
        set(_rad_kb_dst \"\$ENV{DESTDIR}${CMAKE_INSTALL_DATADIR}/radiance\")
      else()
        set(_rad_kb_dst \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_DATADIR}/radiance\")
      endif()
      file(MAKE_DIRECTORY \"\${_rad_kb_dst}\")
      message(STATUS \"Unpacking Radiance Omni offline KB + skillpacks into: \${_rad_kb_dst}\")
      file(ARCHIVE_EXTRACT INPUT \"${RAD_OMNI_KB_TAR}\" DESTINATION \"\${_rad_kb_dst}\")
    ")
    install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/data/coproc_kb/PROVENANCE_LICENSES.md
            DESTINATION ${CMAKE_INSTALL_DATADIR}/radiance/coproc_kb)
    install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/data/coproc_kb/PROVENANCE_LICENSES.md
            DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party
            RENAME coproc_kb.PROVENANCE_LICENSES.md)
  endif()

  # OMNI-ONLY — DO NOT UPSTREAM: Pure-stdlib MCP server & OpenAI tool proxy + zero-flag launchers.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tools/radiance_coproc_mcp/mcp_server.py)
    install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/tools/radiance_coproc_mcp
            DESTINATION ${CMAKE_INSTALL_DATADIR}/radiance
            PATTERN "__pycache__" EXCLUDE
            PATTERN "*.pyc" EXCLUDE)
    install(PROGRAMS ${CMAKE_CURRENT_SOURCE_DIR}/tools/radiance-coproc-mcp
                     ${CMAKE_CURRENT_SOURCE_DIR}/tools/radiance-omni-proxy
            DESTINATION ${CMAKE_INSTALL_BINDIR})
    if(WIN32)
      install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/scripts/radiance-omni
                    ${CMAKE_CURRENT_SOURCE_DIR}/win/bin/radiance-omni.cmd
                    ${CMAKE_CURRENT_SOURCE_DIR}/win/bin/radiance-omni-proxy.cmd
              DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
  endif()
endif()

# The downloader behind a model source naming a repo, `model: <owner/name>` (core/hf_model.cpp).
# The engine looks in <bin>/../libexec/radiance/, so the build tree mirrors that layout.
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/scripts/hfget.sh
               ${CMAKE_BINARY_DIR}/libexec/radiance/hfget.sh COPYONLY)
install(PROGRAMS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/hfget.sh
        DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/radiance)
if(WIN32)
  configure_file(${CMAKE_CURRENT_SOURCE_DIR}/win/libexec/hfget.ps1
                 ${CMAKE_BINARY_DIR}/libexec/radiance/hfget.ps1 COPYONLY)
  install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/win/libexec/hfget.ps1
          DESTINATION ${CMAKE_INSTALL_LIBEXECDIR}/radiance)
endif()

# rad-export (a finetune to a .rad with the stock model's recipe) runs on the host, beside the
# trainer. It is installed with the tools so the image hands it out
# (`docker run --entrypoint busybox <image> cat /opt/radiance/bin/rad-export`), though the image
# has no Python to run it.
install(PROGRAMS ${CMAKE_CURRENT_SOURCE_DIR}/tools/rad-export
        DESTINATION ${CMAKE_INSTALL_BINDIR})

# rad_add_plugin() and rad_hipify(), shared with the installed package config. The variables it
# expects are all set above.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/RadAddPlugin.cmake)

if(RAD_HIP_FOUND)
  string(TOUPPER "${CMAKE_BUILD_TYPE}" RAD_CFG_UPPER)
  # The HIP language (CMake >= 3.21): device sources are LANGUAGE HIP and everything else stays on
  # the C++ compiler. Do not set CMAKE_CXX_COMPILER to hipcc; after project() it is silently
  # ignored. CMake refuses hipcc as CMAKE_HIP_COMPILER, so this is ROCm's clang++. ROCm 7.2 /
  # LLVM 22 requires a global address space for __builtin_amdgcn_global_load_tr_b128_v8i16, hence
  # the cast in libr4d/r4d_common.h.
  enable_language(HIP)
  rad_hip_rule_fixes()

  # Device optimisation level for every config. Depending on its version, CMake leaves
  # CMAKE_HIP_FLAGS_<CONFIG> empty (device code at -O0 with asserts) or, from CMake 4.4, pre-fills
  # the host-style '-O2 -g -DNDEBUG'. At -O0 decode reads weights at ~7 GB/s on a ~640 GB/s card.
  # -O3 for kernels; no -g on the device, where it slows compiles and inhibits scheduling.
  #
  # The assignment is unconditional (FORCE) because a guard cannot tell a toolchain default from an
  # operator's choice. Override by name with RAD_HIP_FLAGS_<CONFIG>.
  foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    if(cfg STREQUAL "DEBUG")
      set(lvl "-O0 -g")
    elseif(cfg STREQUAL "MINSIZEREL")
      set(lvl "-Os -DNDEBUG")
    else()
      set(lvl "-O3 -DNDEBUG")
    endif()
    if(RAD_HIP_FLAGS_${cfg})
      set(lvl "${RAD_HIP_FLAGS_${cfg}}")
      message(STATUS "radiance: HIP ${cfg} flags overridden by RAD_HIP_FLAGS_${cfg}: '${lvl}'")
    endif()
    set(CMAKE_HIP_FLAGS_${cfg} "${lvl}" CACHE STRING "HIP flags for ${cfg}" FORCE)
  endforeach()
  message(STATUS "radiance: HIP ${CMAKE_BUILD_TYPE} flags '${CMAKE_HIP_FLAGS_${RAD_CFG_UPPER}}'")

  find_library(RAD_HIP_RUNTIME amdhip64
    HINTS /opt/rocm/lib "${RAD_ROCM_ROOT}/lib" "${ROCM_PATH}/lib" ENV ROCM_PATH ENV HIP_PATH
    PATH_SUFFIXES lib lib64)
  if(NOT RAD_HIP_RUNTIME)
    message(FATAL_ERROR "RAD_HIP_FOUND=ON but amdhip64 library was not found under ${RAD_ROCM_ROOT}/lib.")
  endif()
  # The AQL backend writes packets into HSA queues itself (core/device/aql.cpp, Linux only).
  if(NOT WIN32)
    find_library(RAD_HSA_RUNTIME hsa-runtime64 HINTS /opt/rocm/lib ENV ROCM_PATH)
  endif()
endif()

find_package(Threads REQUIRED)

# ---------------------------------------------------------------- media decoding
# Image, video and audio request parts are decoded by libavformat/libavcodec and converted by
# libswscale/libswresample (core/mm/media.cpp). Without them the engine serves text and refuses media
# parts. Tri-state like HIP, so a machine with the libraries does not silently build without them.
set(RAD_FFMPEG_FOUND OFF)
if(NOT RAD_WITH_FFMPEG STREQUAL "OFF")
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(RAD_FFMPEG QUIET IMPORTED_TARGET libavformat libavcodec libavutil libswscale
                      libswresample)
  endif()
  if(RAD_FFMPEG_FOUND)
    message(STATUS "radiance: media decoding via libavformat ${RAD_FFMPEG_libavformat_VERSION}")
  elseif(RAD_WITH_FFMPEG STREQUAL "ON")
    message(FATAL_ERROR "RAD_WITH_FFMPEG=ON but libavformat/libavcodec/libavutil/libswscale/libswresample were not found.")
  else()
    message(STATUS "radiance: no libavformat -- image, video and audio input will be refused")
  endif()
endif()

# ---------------------------------------------------------------- PDF documents
# A PDF in a chat message (core/server/documents.h) is read by tools/rad-pdf, a process of its own
# built on pdfium; the engine itself links none of it. -DRAD_PDFIUM_DIR names a pdfium build with
# include/fpdfview.h and lib/libpdfium.so, such as github.com/bblanchon/pdfium-binaries' plain
# (no V8, no XFA) build. Without it rad-pdf is not built and PDF parts are refused.
set(RAD_PDFIUM_DIR "" CACHE PATH "a pdfium build (include/, lib/libpdfium.so) for rad-pdf")
set(RAD_PDFIUM_FOUND OFF)
if(RAD_PDFIUM_DIR)
  find_path(RAD_PDFIUM_INCLUDE fpdfview.h PATHS ${RAD_PDFIUM_DIR}/include NO_DEFAULT_PATH)
  find_library(RAD_PDFIUM_LIB pdfium PATHS ${RAD_PDFIUM_DIR}/lib NO_DEFAULT_PATH)
  if(RAD_PDFIUM_INCLUDE AND RAD_PDFIUM_LIB)
    set(RAD_PDFIUM_FOUND ON)
    message(STATUS "radiance: PDF documents via pdfium in ${RAD_PDFIUM_DIR}")
  else()
    message(FATAL_ERROR "RAD_PDFIUM_DIR=${RAD_PDFIUM_DIR} holds no include/fpdfview.h and lib/libpdfium.so")
  endif()
else()
  message(STATUS "radiance: no RAD_PDFIUM_DIR -- PDF document parts will be refused")
endif()

add_subdirectory(vendor)
add_subdirectory(core)
# Kernel plugins, one root directory each. Each holds its kernels, row table and layouts and links
# only rad_abi, exactly like a plugin written out of tree.
add_subdirectory(libref)
# libquant: the built-in quantisers, the third plugin kind (spec §4.5). Host C++, built everywhere:
# rad-convert drives it and the oracle decodes through it.
add_subdirectory(libquant)
if(RAD_HIP_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libgeneric/CMakeLists.txt)
  add_subdirectory(libgeneric)
endif()
if(RAD_HIP_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libr4d/CMakeLists.txt)
  add_subdirectory(libr4d)
endif()
# libr3d: the RDNA3 kernel library, same shape as libr4d and same guard -- device code needs a HIP
# toolchain. It declares itself for `^gfx11` and returns without a target when the build's
# RAD_GPU_TARGETS holds no RDNA3, so a gfx12-only build of this tree does not produce it, and
# declines every machine without a gfx11 card (rad_plugin_open). A card with no kernel library of
# its own refuses device-only ops (docs/PLUGIN.md §10).
if(RAD_HIP_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libr3d/CMakeLists.txt)
  add_subdirectory(libr3d)
endif()
# libhalo: the Strix Halo (gfx1151) kernel library, built only when RAD_GPU_TARGETS names gfx1151.
# On a gfx1151 it is preferred over libr3d, which also serves the chip: with no --kernels list the
# loader takes libraries in file-name order (libhalo.so ahead of libr3d.so), the first library with
# a row for an op supplies it, and libhalo declines every machine without a gfx1151
# (rad_plugin_open), so other RDNA3 cards get libr3d alone.
if(RAD_HIP_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libhalo/CMakeLists.txt)
  add_subdirectory(libhalo)
endif()
# libr2d: the RDNA2 (gfx103x, `gfx10-3-generic`) kernel library, built only when RAD_GPU_TARGETS
# names an RDNA2 target. RDNA2 has no matrix cores, so its rows are wave32 VALU kernels; every
# hardware-neutral op is libgeneric's, which the loader ranks right behind this library.
if(RAD_HIP_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libr2d/CMakeLists.txt)
  add_subdirectory(libr2d)
endif()
# libv20: Vega 20 / MI60 (gfx906, wave64) kernel library, built only when RAD_GPU_TARGETS names gfx906.
if(RAD_HIP_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libv20/CMakeLists.txt)
  add_subdirectory(libv20)
endif()
# libcdna: the AMD CDNA (gfx908, Instinct MI100) Wave64 kernel library.
if(RAD_HIP_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libcdna/CMakeLists.txt)
  add_subdirectory(libcdna)
endif()
# libbw: NVIDIA Ada (sm_89) + Blackwell (sm_120) CUDA kernel plugin.
# On CUDA builds produces radiance_home/kernels/libbw.{so,dll} + bw_selftest; on Linux CPU test
# builds produces testkernels/bw_schema_probe.so so schema sync is verified on every host.
if((NOT WIN32 OR RAD_CUDA_FOUND) AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/libbw/CMakeLists.txt)
  add_subdirectory(libbw)
endif()
# libavx: the production host kernels (x86 SIMD, dispatched by CPU feature), built on every x86-64.
# Not optional: host-placed ops need a kernel other than the oracle (rad_gate_reference_kernels
# refuses libref), and a table too large for the card, such as the n-gram embedding's gather, runs
# on the host every step. Also builds standalone without ROCm (`cmake -S libavx -B build-avx`).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  add_subdirectory(libavx)
endif()
add_subdirectory(arch)
# spechub: the linear-MTP coupling kernels (--draft-coupling). Built by default; without the flag
# no op resolves to its rows.
add_subdirectory(plugin/spechub)
# glm: GLM-5.3-Flash's own fused kernels, ops only glm5next issues where a library declares them.
add_subdirectory(plugin/glm)
# EXL3-V3 & KTQ (keptn42/radiance-ktq, Phase 1 Dense MVP + Phase 2 MoE + Qwen 3.5/3.8):
# - plugin/exl3i: legacy EXL3-V3 kernel library (preserved for schema tests).
# - plugin/ktqimport & plugin/ktq_arch: shared KTQ wire format, C99 oracle (-ffp-contract=off -fno-fast-math),
#   and architecture helpers.
# - plugin/ktqi: gfx1201 HIP kernel library (ktqi.so) + host schema probe (ktqi_schema_probe.so) + host tests.
# - plugin/ktqquant: KTQ/EXL3i/ktq_hpack quantizer importer (supersedes exl3quant, supports both ktqi & exl3i).
# - plugin/gemma4_ktq: Gemma 4 dense/MoE KTQ+EXL3 architecture plugin with Omni HATS/CAST v3+ wiring
#   (supersedes gemma4_exl3, claims both (gemma4, ktq) and (gemma4, exl3)).
# - plugin/museglimmer_ktq: Muse Glimmer 1.0/1.5 dense KTQ+EXL3 architecture plugin with Omni HATS/CAST v3+ wiring
#   and shared multi-channel ATEM chat format (claims (museglimmer, ktq) and (museglimmer, exl3)).
# - plugin/qwen35_ktq: Qwen 3.5/3.6/3.8 dense + MoE KTQ+EXL3 architecture plugin with Omni HATS/CAST v3+ wiring
#   (supersedes qwen35_exl3 & qwen35moe_exl3, claims (qwen35|qwen35moe, ktq|exl3)).
# - plugin/qwen4_ktq & plugin/nemochonk_ktq: Phase 2 MoE KTQ+EXL3 architecture plugins with Omni HATS/CAST v3+.
set(RADIANCE_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/abi ${CMAKE_BINARY_DIR}/rad_include)

if(RAD_BUILD_TESTS)
  enable_testing()
endif()
set(KTQ_BUILD_TESTS ${RAD_BUILD_TESTS})
set(KTQ_OOT_ROOT ${CMAKE_CURRENT_SOURCE_DIR})
set(KTQ_OOT_HIP OFF)
set(KTQ_OOT_GFX12_TARGETS "")
if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(KTQ_OOT_GFX12_TARGETS "^gfx12")
  if(KTQ_OOT_GFX12_TARGETS)
    set(KTQ_OOT_HIP ON)
  endif()
endif()

add_library(ktq_import_headers INTERFACE)
target_include_directories(ktq_import_headers INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/plugin/ktqimport/include
  ${CMAKE_CURRENT_SOURCE_DIR}/plugin/ktqimport/common
)
target_link_libraries(ktq_import_headers INTERFACE radiance::abi)

add_library(ktq_import_c OBJECT
  ${CMAKE_CURRENT_SOURCE_DIR}/plugin/ktqimport/common/ktq_decode.c
  ${CMAKE_CURRENT_SOURCE_DIR}/plugin/ktqimport/common/ktqi_decode.c
  ${CMAKE_CURRENT_SOURCE_DIR}/plugin/ktqimport/common/ktq_hpack.c
)
set_target_properties(ktq_import_c PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  C_STANDARD 99
  C_STANDARD_REQUIRED ON
)
target_compile_options(ktq_import_c PRIVATE -ffp-contract=off -fno-fast-math -Wall -Wextra)
target_link_libraries(ktq_import_c PUBLIC ktq_import_headers)

add_library(ktq_arch_common INTERFACE)
target_include_directories(ktq_arch_common INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/plugin/ktq_arch
  ${RADIANCE_INCLUDE_DIR}
)
target_link_libraries(ktq_arch_common INTERFACE ktq_import_headers Threads::Threads)

add_library(ktq_test_headers INTERFACE)
target_include_directories(ktq_test_headers INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/plugin/ktq_tests
  ${RADIANCE_INCLUDE_DIR}
)
target_link_libraries(ktq_test_headers INTERFACE radiance::abi)

# Clean up superseded exl3 plugin binaries from existing build trees so they cannot shadow
# gemma4_ktq.so, qwen35_ktq.so, or ktqquant.so (loader refuses duplicate exl3/exl3i claims).
file(REMOVE
  "${RAD_PLUGIN_OUT}/architectures/gemma4_exl3.so"
  "${RAD_PLUGIN_OUT}/architectures/qwen35_exl3.so"
  "${RAD_PLUGIN_OUT}/architectures/qwen35moe_exl3.so"
  "${RAD_PLUGIN_OUT}/quantizers/exl3quant.so"
)

add_subdirectory(plugin/exl3i)
add_subdirectory(plugin/ktqi)
add_subdirectory(plugin/ktqquant)
add_subdirectory(plugin/gemma4_ktq)
add_subdirectory(plugin/museglimmer_ktq)
add_subdirectory(plugin/qwen35_ktq)
add_subdirectory(plugin/qwen4_ktq)
add_subdirectory(plugin/nemochonk_ktq)
add_subdirectory(tools)
if(RAD_BUILD_TESTS)
  add_subdirectory(tests)
endif()
if(WIN32)
  rad_windows_finalize()
endif()

# ---------------------------------------------------------------- the installed package
# Install-only rules for `find_package(radiance)`; they do not affect the build tree.
#
# (a) The ABI headers, which include only each other and C standard headers. arch/common/ is
# installed by arch/CMakeLists.txt. Under include/radiance/ to avoid clashes in shared prefixes such
# as /usr; the include spelling is unchanged because the target's include path is radiance/ itself.
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/abi/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/radiance
        COMPONENT sdk
        FILES_MATCHING PATTERN "*.h")
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/kernelcommon/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/radiance/kernelcommon
        COMPONENT sdk
        FILES_MATCHING PATTERN "*.h")
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/kernelcommon/mguard/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/radiance
        COMPONENT sdk
        FILES_MATCHING PATTERN "*.h")
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/kernelcommon/npack/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/radiance
        COMPONENT sdk
        FILES_MATCHING PATTERN "*.h")

# (b) The ABI target as radiance::abi. It carries the include path, RAD_DEFAULT_HOME and RAD_HAVE_HIP,
# the flags a plugin must be compiled with to load in this engine.
install(TARGETS rad_abi EXPORT radianceTargets COMPONENT sdk)
install(EXPORT radianceTargets
        NAMESPACE radiance::
        FILE radianceTargets.cmake
        COMPONENT sdk
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/radiance)

# (c) The package config. Its version is the ABI version, read from the header: the loader requires
# an exact RAD_ABI_VERSION match (core/plugin/loader.cpp), which SameMajorVersion with the ABI as
# the major expresses to CMake.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/abi/rad_abi.h" RAD_ABI_VERSION_LINE
     REGEX "^#define[ \t]+RAD_ABI_VERSION[ \t]")
string(REGEX MATCH "[0-9]+" RAD_ABI_VERSION "${RAD_ABI_VERSION_LINE}")
if(NOT RAD_ABI_VERSION)
  message(FATAL_ERROR
    "could not read RAD_ABI_VERSION out of abi/rad_abi.h; the package config cannot state the "
    "plugin compatibility it is built for without it.")
endif()

include(CMakePackageConfigHelpers)

# PATH_VARS, so the config resolves these relative to where the package is found, which keeps
# staged (DESTDIR) and relocated installs working.
set(RAD_HOME_RELDIR "${CMAKE_INSTALL_DATADIR}/radiance")
set(RAD_INCLUDE_RELDIR "${CMAKE_INSTALL_INCLUDEDIR}/radiance")
configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/radiance-config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/radiance-config.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/radiance
  PATH_VARS RAD_INCLUDE_RELDIR RAD_HOME_RELDIR)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/radiance-config-version.cmake
  VERSION ${RAD_ABI_VERSION}.0.0
  COMPATIBILITY SameMajorVersion)

install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/radiance-config.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/radiance-config-version.cmake
        # The config includes this exact file, so there is one copy for both builds.
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/RadAddPlugin.cmake
        COMPONENT sdk
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/radiance)

# (d) License and notices. Apache-2.0 and the bundled components' licenses require them to travel
# with every copy, including images built from the install.
install(FILES LICENSE NOTICE DESTINATION ${CMAKE_INSTALL_DOCDIR})
install(FILES LICENSES/MIT-exllamav3.txt
        DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME exllamav3.LICENSE)
install(FILES LICENSES/NOTICE-radiance-ktq
        DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME radiance-ktq.NOTICE)
install(CODE "
  set(_rad_pref \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}\")
  file(REMOVE
    \"\${_rad_pref}/${CMAKE_INSTALL_DATADIR}/radiance/architectures/gemma4_exl3.so\"
    \"\${_rad_pref}/${CMAKE_INSTALL_DATADIR}/radiance/architectures/qwen35_exl3.so\"
    \"\${_rad_pref}/${CMAKE_INSTALL_DATADIR}/radiance/architectures/qwen35moe_exl3.so\"
    \"\${_rad_pref}/${CMAKE_INSTALL_DATADIR}/radiance/quantizers/exl3quant.so\")
")
install(FILES vendor/llama/LICENSE
        DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME llama.cpp.LICENSE)
install(FILES vendor/yyjson/LICENSE
        DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME yyjson.LICENSE)
install(FILES vendor/cpp-httplib/LICENSE
        DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME cpp-httplib.LICENSE)
install(FILES core/server/adapters/LICENSE.lfm
        DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME liquidai-d1.LICENSE)
install(FILES dashboard/THIRD-PARTY-LICENSES.txt
        DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME dashboard.LICENSES)
if(RAD_OMNI_ONLY)
  install(FILES vendor/lua/LICENSE
          DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME lua-5.4.7.LICENSE)
  install(FILES vendor/tree-sitter/LICENSE
          DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME tree-sitter.LICENSE)
  install(FILES vendor/tree-sitter/lib/src/unicode/LICENSE
          DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party RENAME tree-sitter-icu.LICENSE)
  foreach(rrad_ts_lang c c_sharp cpp go java javascript python rust typescript)
    install(FILES vendor/tree-sitter-grammars/${rrad_ts_lang}/LICENSE
            DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party
            RENAME tree-sitter-${rrad_ts_lang}.LICENSE)
  endforeach()
  install(FILES vendor/tree-sitter-grammars/lua/LICENSE.md
          DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party
          RENAME tree-sitter-lua.LICENSE)
endif()
