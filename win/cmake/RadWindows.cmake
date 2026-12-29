# RadWindows.cmake -- Native Windows 11 x64 CMake support for radiance-omni.
#
# Provides:
#   - Force-included `rad_win_prelude.h` (64-bit `off_t`, zero `#define stat` macro pollution)
#   - Static `rad_win_compat` library (`win/compat/src/*.cpp` + `win/os/sysinfo_win32.cpp`)
#   - Zero-ABI-change `.def` export generation from `abi/*.h` + `kernelcommon/npack/npack_runtime_view.h`
#   - Virtual import library `radiance_host.lib` (`radiance::host_imports`) for `/DELAYLOAD` plugins
#   - `binmode.obj`, `/STACK:8388608`, UTF-8 / longPathAware manifest embedding, `libomp.dll`,
#     and app-local MSVC VC++ Redistributable CRT DLL staging (`Microsoft.VC14*.CRT\*.dll`)
#
# Adapted from Apache-2.0 patterns in `adamczhang/Brilliance` and `matthewhale/radiance-2.10.1-windows`.

if(NOT WIN32)
  return()
endif()

include_guard(GLOBAL)
include(GNUInstallDirs)

# Never discover or link runner-local OpenSSL (e.g., libcrypto-3-x64.dll) on Windows;
# core/format/crypto_hash.h provides self-contained FIPS 180-4 SHA-256 with zero external DLLs.
set(CMAKE_DISABLE_FIND_PACKAGE_OpenSSL ON CACHE BOOL
    "Disable external OpenSSL discovery on Windows to avoid unstaged libcrypto DLL dependencies" FORCE)
option(RAD_WIN_STAGE_MSVC_CRT
    "Stage app-local MSVC VC++ Redistributable CRT DLLs beside Windows binaries" ON)

set(RAD_WIN_DIR             "${CMAKE_CURRENT_LIST_DIR}/.." CACHE INTERNAL "")
set(RAD_WIN_COMPAT_INC      "${RAD_WIN_DIR}/compat/include" CACHE INTERNAL "")
set(RAD_WIN_PRELUDE         "${RAD_WIN_COMPAT_INC}/rad_win_prelude.h" CACHE INTERNAL "")
set(RAD_WIN_MANIFEST        "${RAD_WIN_DIR}/radiance.manifest" CACHE INTERNAL "")
set(RAD_WIN_DELAYLOAD_HOOK  "${CMAKE_CURRENT_LIST_DIR}/rad_delayload_hook.cpp" CACHE INTERNAL "")

include("${CMAKE_CURRENT_LIST_DIR}/RadWindowsPlugin.cmake")

# Global Windows compile flags, strictly language-gated to C/CXX/HIP so nvcc (-ccbin cl.exe)
# in PR 2 never receives GNU-only flags.
add_compile_definitions(
  WIN32_LEAN_AND_MEAN
  NOMINMAX
  _USE_MATH_DEFINES
  _CRT_SECURE_NO_WARNINGS
  _CRT_NONSTDC_NO_DEPRECATE
  _WIN32_WINNT=0x0A00)

# Use shared UCRT (/MD) consistently across C, CXX, HIP, and CUDA (nvcc -ccbin cl.exe).
if(NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL" CACHE STRING "" FORCE)
endif()

# Force-include rad_win_prelude.h strictly on C/CXX/HIP so nvcc (-ccbin cl.exe) never sees GNU flags.
add_compile_options(
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-include>
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:${RAD_WIN_PRELUDE}>)

# Keep compatibility headers ahead of UCRT system headers (as SYSTEM so zero warnings leak),
# strictly language-gated to C/CXX/HIP so nvcc (-ccbin cl.exe) never sees POSIX shims with #include_next.
include_directories(BEFORE SYSTEM "$<$<COMPILE_LANGUAGE:C,CXX,HIP>:${RAD_WIN_COMPAT_INC}>")

# ------------------------------------------------------------------ rad_win_compat library
add_library(rad_win_compat STATIC
  "${RAD_WIN_DIR}/compat/src/compat_mman.cpp"
  "${RAD_WIN_DIR}/compat/src/compat_misc.cpp"
  "${RAD_WIN_DIR}/compat/src/compat_dl.cpp"
  "${RAD_WIN_DIR}/compat/src/compat_spawn.cpp"
  "${RAD_WIN_DIR}/os/sysinfo_win32.cpp")
add_library(radiance::win_compat ALIAS rad_win_compat)
set_target_properties(rad_win_compat PROPERTIES
  EXPORT_NAME win_compat
  POSITION_INDEPENDENT_CODE ON)
target_include_directories(rad_win_compat SYSTEM PUBLIC
  $<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:C,CXX,HIP>:${RAD_WIN_COMPAT_INC}>>
  $<INSTALL_INTERFACE:$<$<COMPILE_LANGUAGE:C,CXX,HIP>:$<INSTALL_PREFIX>/${CMAKE_INSTALL_INCLUDEDIR}/radiance/win_compat>>)
target_include_directories(rad_win_compat PUBLIC
  $<BUILD_INTERFACE:${RAD_WIN_DIR}/os>)
# Force-include prelude and compat headers for out-of-tree plugin consumers via INTERFACE properties.
target_compile_definitions(rad_win_compat INTERFACE
  WIN32_LEAN_AND_MEAN NOMINMAX _USE_MATH_DEFINES
  _CRT_SECURE_NO_WARNINGS _CRT_NONSTDC_NO_DEPRECATE _WIN32_WINNT=0x0A00)
target_compile_options(rad_win_compat INTERFACE
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-D_DLL>
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-D_MT>
  $<$<AND:$<COMPILE_LANGUAGE:C,CXX,HIP>,$<CONFIG:Debug>>:-D_DEBUG>
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Xclang>
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:$<IF:$<CONFIG:Debug>,--dependent-lib=msvcrtd,--dependent-lib=msvcrt>>
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:-include>
  $<$<COMPILE_LANGUAGE:C,CXX,HIP>:$<BUILD_INTERFACE:${RAD_WIN_PRELUDE}>$<INSTALL_INTERFACE:$<INSTALL_PREFIX>/${CMAKE_INSTALL_INCLUDEDIR}/radiance/win_compat/rad_win_prelude.h>>)
target_link_libraries(rad_win_compat PUBLIC
  ws2_32
  synchronization
  mincore
  psapi
  advapi32)
if(RAD_WIN_BUILTINS_LIB)
  # BUILD_INTERFACE only: installed SDK consumers resolve compiler-rt via rad_win_find_builtins().
  target_link_libraries(rad_win_compat PUBLIC $<BUILD_INTERFACE:${RAD_WIN_BUILTINS_LIB}>)
endif()

# ------------------------------------------------------------------ Host ABI .def & virtual .lib
# Parse multi-line C declarations from the host-implemented ABI headers without changing abi/*.h.
function(_rad_win_extract_host_exports out_var)
  set(_headers
    "${CMAKE_SOURCE_DIR}/abi/rad_builder.h"
    "${CMAKE_SOURCE_DIR}/abi/rad_runtime.h"
    "${CMAKE_SOURCE_DIR}/abi/rad_device.h"
    "${CMAKE_SOURCE_DIR}/kernelcommon/npack/npack_runtime_view.h")

  string(ASCII 1 _rad_sentinel)
  set(_all_syms "")
  foreach(_hdr IN LISTS _headers)
    if(NOT EXISTS "${_hdr}")
      message(FATAL_ERROR "RadWindows: missing ABI header ${_hdr}")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_hdr}")
    file(READ "${_hdr}" _txt)
    # 1. Strip /* ... */ block comments (using sentinel so non-greedy matching is exact in CMake).
    string(REPLACE "${_rad_sentinel}" "" _txt "${_txt}")
    string(REPLACE "*/" "${_rad_sentinel}" _txt "${_txt}")
    string(REGEX REPLACE "/\\*[^${_rad_sentinel}]*${_rad_sentinel}" " " _txt "${_txt}")
    # 2. Strip // line comments.
    string(REGEX REPLACE "//[^\n]*" "" _txt "${_txt}")
    # 3. Join line continuations and drop preprocessor lines (#...).
    string(REGEX REPLACE "\\\\\r?\n" " " _txt "${_txt}")
    string(REGEX REPLACE "(^|\n)[ \t]*#[^\n]*" "\n" _txt "${_txt}")
    # 4. Unwrap `extern "C" {` so declarations inside stay visible.
    string(REGEX REPLACE "extern[ \t]+\"C\"[ \t]*\\{" " " _txt "${_txt}")
    # 5. Strip struct/enum/static-inline bodies `{ ... }` iteratively (up to 6 nesting levels).
    foreach(_iter RANGE 1 6)
      string(REGEX REPLACE "\\{[^{}]*\\}" ";" _txt "${_txt}")
    endforeach()
    # 6. Split statements by ';' (preserving safe list splitting by escaping existing semicolons?
    #    No: ';' IS the statement terminator, so CMake's list foreach walks each statement directly!).
    foreach(_stmt IN LISTS _txt)
      string(REGEX REPLACE "[ \t\r\n]+" " " _s "${_stmt}")
      string(STRIP "${_s}" _s)
      if(NOT _s)
        continue()
      endif()
      # Skip typedefs and static inline declarations.
      if(_s MATCHES "(^| )typedef( |$)" OR _s MATCHES "(^| )static( |$)")
        continue()
      endif()
      # Match a C function prototype ending in `rad_xxx(...)` or `omni_xxx(...)`.
      if(_s MATCHES "((rad|omni)_[A-Za-z0-9_]+)[ ]*\\([^()]*\\)$")
        set(_sym "${CMAKE_MATCH_1}")
        # Skip plugin-side entry points (implemented by plugins, not host).
        if(_sym MATCHES "^(rad_arch_|rad_plugin_|rad_kernel_|rad_quant_)")
          continue()
        endif()
        list(APPEND _all_syms "${_sym}")
      endif()
    endforeach()
  endforeach()

  list(REMOVE_DUPLICATES _all_syms)
  list(SORT _all_syms)
  list(LENGTH _all_syms _count)
  if(_count LESS 100)
    message(FATAL_ERROR
      "RadWindows: ABI export extraction found only ${_count} symbols (expected >= 100). "
      "Check abi/*.h parser in win/cmake/RadWindows.cmake.")
  endif()
  message(STATUS "radiance(win): extracted ${_count} host C ABI exports for .def / /DELAYLOAD")
  set(${out_var} "${_all_syms}" PARENT_SCOPE)
endfunction()

_rad_win_extract_host_exports(RAD_WIN_HOST_EXPORTS)

set(RAD_WIN_GEN_DIR      "${CMAKE_BINARY_DIR}/win_gen" CACHE INTERNAL "")
set(RAD_WIN_EXE_DEF      "${RAD_WIN_GEN_DIR}/radiance_host_exe.def" CACHE INTERNAL "")
set(RAD_WIN_IMPLIB_DEF   "${RAD_WIN_GEN_DIR}/radiance_host_implib.def" CACHE INTERNAL "")
set(RAD_WIN_HOST_LIB     "${RAD_WIN_GEN_DIR}/radiance_host.lib" CACHE INTERNAL "")
file(MAKE_DIRECTORY "${RAD_WIN_GEN_DIR}")

set(_exe_def_body "EXPORTS\n")
set(_imp_def_body "LIBRARY radiance_host.dll\nEXPORTS\n")
foreach(_sym IN LISTS RAD_WIN_HOST_EXPORTS)
  string(APPEND _exe_def_body "  ${_sym}\n")
  string(APPEND _imp_def_body "  ${_sym}\n")
endforeach()
file(CONFIGURE OUTPUT "${RAD_WIN_EXE_DEF}" CONTENT "${_exe_def_body}" @ONLY)
file(CONFIGURE OUTPUT "${RAD_WIN_IMPLIB_DEF}" CONTENT "${_imp_def_body}" @ONLY)

# Generate the virtual import library `radiance_host.lib` at configure time so every plugin
# target can link `radiance::host_imports` directly with zero race conditions.
get_filename_component(_rad_cc_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
find_program(RAD_WIN_LIB_TOOL
  NAMES llvm-lib lld-link lib
  HINTS "${_rad_cc_dir}")
if(NOT RAD_WIN_LIB_TOOL)
  message(FATAL_ERROR "RadWindows: could not find llvm-lib, lld-link, or lib.exe to build radiance_host.lib")
endif()

if(NOT EXISTS "${RAD_WIN_HOST_LIB}" OR "${RAD_WIN_IMPLIB_DEF}" IS_NEWER_THAN "${RAD_WIN_HOST_LIB}")
  get_filename_component(_rad_lib_tool_name "${RAD_WIN_LIB_TOOL}" NAME_WE)
  if(_rad_lib_tool_name STREQUAL "lld-link")
    set(_rad_lib_cmd "${RAD_WIN_LIB_TOOL}" "/lib" "/def:${RAD_WIN_IMPLIB_DEF}" "/machine:x64" "/out:${RAD_WIN_HOST_LIB}")
  else()
    set(_rad_lib_cmd "${RAD_WIN_LIB_TOOL}" "/def:${RAD_WIN_IMPLIB_DEF}" "/machine:x64" "/out:${RAD_WIN_HOST_LIB}")
  endif()
  execute_process(
    COMMAND ${_rad_lib_cmd}
    RESULT_VARIABLE _rad_lib_rc
    OUTPUT_VARIABLE _rad_lib_out
    ERROR_VARIABLE  _rad_lib_err)
  if(NOT _rad_lib_rc EQUAL 0 OR NOT EXISTS "${RAD_WIN_HOST_LIB}")
    message(FATAL_ERROR
      "RadWindows: failed to generate ${RAD_WIN_HOST_LIB} via ${_rad_lib_cmd} (rc=${_rad_lib_rc}):\n"
      "${_rad_lib_out}\n${_rad_lib_err}")
  endif()
endif()

add_library(rad_win_host_imports INTERFACE)
add_library(radiance::host_imports ALIAS rad_win_host_imports)
set_target_properties(rad_win_host_imports PROPERTIES EXPORT_NAME host_imports)
target_link_libraries(rad_win_host_imports INTERFACE
  $<BUILD_INTERFACE:${RAD_WIN_HOST_LIB}>
  $<INSTALL_INTERFACE:$<INSTALL_PREFIX>/${CMAKE_INSTALL_LIBDIR}/radiance_host.lib>)

# Find binmode.obj (sets default CRT file open mode to binary O_BINARY so stdio never corrupts
# CRLF/Ctrl-Z bytes in templates, binary pipes, or model files).
set(RAD_WIN_BINMODE_OBJ "" CACHE FILEPATH "Optional binmode.obj for binary stdio default")
if(NOT RAD_WIN_BINMODE_OBJ)
  find_file(_rad_binmode NAMES binmode.obj
    HINTS ENV LIB "$ENV{VCToolsInstallDir}/lib/x64")
  if(_rad_binmode)
    set(RAD_WIN_BINMODE_OBJ "${_rad_binmode}" CACHE FILEPATH "" FORCE)
    message(STATUS "radiance(win): using binmode.obj at ${RAD_WIN_BINMODE_OBJ}")
  endif()
endif()

# Export the host C ABI from an executable target (so plugins loaded by it resolve `/DELAYLOAD`
# imports cleanly).
function(rad_win_host_exports tgt)
  if(NOT WIN32 OR NOT TARGET ${tgt})
    return()
  endif()
  get_target_property(_applied ${tgt} _RAD_WIN_EXPORTS_APPLIED)
  if(_applied)
    return()
  endif()
  set_target_properties(${tgt} PROPERTIES _RAD_WIN_EXPORTS_APPLIED TRUE)
  target_link_options(${tgt} PRIVATE "LINKER:/DEF:${RAD_WIN_EXE_DEF}")
endfunction()

# Collect all targets recursively under a directory.
function(_rad_win_collect_targets dir out_var)
  set(_res "")
  get_property(_tgts DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
  list(APPEND _res ${_tgts})
  get_property(_subs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
  foreach(_sub IN LISTS _subs)
    _rad_win_collect_targets("${_sub}" _sub_tgts)
    list(APPEND _res ${_sub_tgts})
  endforeach()
  set(${out_var} "${_res}" PARENT_SCOPE)
endfunction()

# Recursively check whether `tgt` links `rad_core` (directly or transitively).
function(_rad_win_links_core_rec tgt visited_var out_var)
  set(_visited "${${visited_var}}")
  if("${tgt}" IN_LIST _visited)
    set(${out_var} FALSE PARENT_SCOPE)
    return()
  endif()
  list(APPEND _visited "${tgt}")
  set(${visited_var} "${_visited}" PARENT_SCOPE)

  set(_all_libs "")
  get_target_property(_ll ${tgt} LINK_LIBRARIES)
  if(_ll)
    list(APPEND _all_libs ${_ll})
  endif()
  get_target_property(_ill ${tgt} INTERFACE_LINK_LIBRARIES)
  if(_ill)
    list(APPEND _all_libs ${_ill})
  endif()
  foreach(_l IN LISTS _all_libs)
    if(_l STREQUAL "rad_core" OR _l MATCHES "WHOLE_ARCHIVE,rad_core" OR _l STREQUAL "rad_tool_shared")
      set(${out_var} TRUE PARENT_SCOPE)
      return()
    endif()
    if(TARGET "${_l}")
      _rad_win_links_core_rec("${_l}" _visited _sub_found)
      set(${visited_var} "${_visited}" PARENT_SCOPE)
      if(_sub_found)
        set(${out_var} TRUE PARENT_SCOPE)
        return()
      endif()
    endif()
  endforeach()
  set(${out_var} FALSE PARENT_SCOPE)
endfunction()

function(_rad_win_links_core tgt out_var)
  set(_visited "")
  _rad_win_links_core_rec("${tgt}" _visited _found)
  set(${out_var} "${_found}" PARENT_SCOPE)
endfunction()

# Sort MSVC CRT candidate directories by extracted Redist/MSVC/<version> (and VC14x tag)
# in natural descending order, rather than full filesystem path (where VS 2022's "2022"
# would otherwise outrank VS 18's "18", or "Professional" would outrank "Enterprise").
function(_rad_win_sort_crt_by_version in_list out_var)
  set(_keyed "")
  foreach(_p IN LISTS ${in_list})
    set(_ver "0.0.0")
    set(_vctag "0")
    if(_p MATCHES "[Rr]edist/MSVC/([^/]+)/")
      set(_ver "${CMAKE_MATCH_1}")
    endif()
    if(_p MATCHES "Microsoft\\.VC([0-9]+)\\.CRT")
      set(_vctag "${CMAKE_MATCH_1}")
    endif()
    list(APPEND _keyed "${_ver}|${_vctag}|${_p}")
  endforeach()
  if(_keyed)
    list(REMOVE_DUPLICATES _keyed)
    list(SORT _keyed COMPARE NATURAL ORDER DESCENDING)
  endif()
  set(_sorted "")
  foreach(_entry IN LISTS _keyed)
    string(REGEX REPLACE "^[^|]*\\|[^|]*\\|" "" _path "${_entry}")
    list(APPEND _sorted "${_path}")
  endforeach()
  set(${out_var} "${_sorted}" PARENT_SCOPE)
endfunction()

# Finalize all Windows targets after all subdirectories are configured:
#   - Executables: 8 MiB stack (`/STACK:8388608`), `binmode.obj`, UTF-8/long-path manifest,
#     `rad_win_compat`, and `/DEF:radiance_host_exe.def` when `ENABLE_EXPORTS ON` + links `rad_core`.
#   - Stage `libomp.dll` into `bin/` and `tests/` (never inside `radiance_home/kernels/` so the
#     plugin loader does not attempt to load `libomp.dll` as a Radiance kernel plugin).
function(rad_windows_finalize)
  if(NOT WIN32)
    return()
  endif()
  if(TARGET rad_vendor_httplib)
    set_property(TARGET rad_vendor_httplib APPEND PROPERTY INTERFACE_LINK_LIBRARIES ws2_32 mincore)
  endif()
  _rad_win_collect_targets("${CMAKE_SOURCE_DIR}" _all_targets)
  foreach(_t IN LISTS _all_targets)
    get_target_property(_type ${_t} TYPE)
    if(_type STREQUAL "EXECUTABLE")
      set_property(TARGET ${_t} APPEND PROPERTY LINK_LIBRARIES radiance::win_compat)
      target_link_options(${_t} PRIVATE
        "LINKER:/STACK:8388608"
        "LINKER:/MANIFEST:EMBED"
        "LINKER:/MANIFESTINPUT:${RAD_WIN_MANIFEST}")
      if(RAD_WIN_BINMODE_OBJ)
        set_property(TARGET ${_t} APPEND PROPERTY LINK_LIBRARIES "${RAD_WIN_BINMODE_OBJ}")
      endif()
      get_target_property(_exp ${_t} ENABLE_EXPORTS)
      if(_exp)
        _rad_win_links_core(${_t} _has_core)
        if(_has_core)
          rad_win_host_exports(${_t})
        endif()
      endif()
    endif()
  endforeach()

  if(RAD_WIN_LIBOMP_DLL AND EXISTS "${RAD_WIN_LIBOMP_DLL}")
    set(_rad_omp_stage_dirs "${CMAKE_BINARY_DIR}/bin")
    if(RAD_BUILD_TESTS)
      list(APPEND _rad_omp_stage_dirs "${CMAKE_BINARY_DIR}/tests")
    endif()
    foreach(_stage_dir IN LISTS _rad_omp_stage_dirs)
      file(MAKE_DIRECTORY "${_stage_dir}")
      configure_file("${RAD_WIN_LIBOMP_DLL}" "${_stage_dir}/libomp.dll" COPYONLY)
    endforeach()
    install(FILES "${RAD_WIN_LIBOMP_DLL}" DESTINATION "${CMAKE_INSTALL_BINDIR}")
  endif()

  # Stage Microsoft App-Local VC++ Redistributable CRT DLLs (explicitly redistributable per
  # Microsoft Visual Studio REDIST.txt) beside radiance.exe so fresh Windows 11 machines with
  # zero VC++ Redistributable installed can run radiance.exe out of the box.
  # Never stage into radiance_home/kernels/ (the plugin loader scans that directory).
  if(RAD_WIN_STAGE_MSVC_CRT)
    set(RAD_WIN_MSVC_CRT_DIR "" CACHE PATH
        "Optional directory containing x64 MSVC app-local CRT redistributable DLLs (Microsoft.VC14*.CRT)")
    set(_rad_msvc_crt_candidates "")
    if(RAD_WIN_MSVC_CRT_DIR)
      file(TO_CMAKE_PATH "${RAD_WIN_MSVC_CRT_DIR}" _rad_user_crt)
      string(REGEX REPLACE "/+$" "" _rad_user_crt "${_rad_user_crt}")
      list(APPEND _rad_msvc_crt_candidates "${_rad_user_crt}")
    else()
      # Tier 1: Active toolset's official VCToolsRedistDir (set by vcvarsall.bat / ilammy/msvc-dev-cmd).
      if(DEFINED ENV{VCToolsRedistDir} AND NOT "$ENV{VCToolsRedistDir}" STREQUAL "")
        file(TO_CMAKE_PATH "$ENV{VCToolsRedistDir}" _rad_vcr)
        string(REGEX REPLACE "/+$" "" _rad_vcr "${_rad_vcr}")
        file(GLOB _rad_vcr_hits
          "${_rad_vcr}/x64/Microsoft.VC14*.CRT"
          "${_rad_vcr}/Microsoft.VC14*.CRT")
        if(_rad_vcr_hits)
          _rad_win_sort_crt_by_version(_rad_vcr_hits _rad_vcr_sorted)
          list(APPEND _rad_msvc_crt_candidates ${_rad_vcr_sorted})
        endif()
      endif()

      # Tier 2: Active VS / VC installation (VCINSTALLDIR / VSINSTALLDIR) — kept strictly ahead
      # of generic Program Files fallback roots so active VS 18 is never shadowed by VS 2022.
      set(_rad_active_vs_hits "")
      if(DEFINED ENV{VCINSTALLDIR} AND NOT "$ENV{VCINSTALLDIR}" STREQUAL "")
        file(TO_CMAKE_PATH "$ENV{VCINSTALLDIR}" _rad_vci)
        string(REGEX REPLACE "/+$" "" _rad_vci "${_rad_vci}")
        file(GLOB _hits "${_rad_vci}/Redist/MSVC/*/x64/Microsoft.VC14*.CRT")
        if(_hits)
          list(APPEND _rad_active_vs_hits ${_hits})
        endif()
      endif()
      if(DEFINED ENV{VSINSTALLDIR} AND NOT "$ENV{VSINSTALLDIR}" STREQUAL "")
        file(TO_CMAKE_PATH "$ENV{VSINSTALLDIR}" _rad_vsi)
        string(REGEX REPLACE "/+$" "" _rad_vsi "${_rad_vsi}")
        file(GLOB _hits "${_rad_vsi}/VC/Redist/MSVC/*/x64/Microsoft.VC14*.CRT")
        if(_hits)
          list(APPEND _rad_active_vs_hits ${_hits})
        endif()
      endif()
      if(_rad_active_vs_hits)
        _rad_win_sort_crt_by_version(_rad_active_vs_hits _rad_active_vs_sorted)
        list(APPEND _rad_msvc_crt_candidates ${_rad_active_vs_sorted})
      endif()

      # Tier 3: Standard Visual Studio installation roots (sorted by MSVC redist version, not VS year).
      set(_rad_pf_roots "C:/Program Files" "C:/Program Files (x86)")
      if(DEFINED ENV{ProgramFiles} AND NOT "$ENV{ProgramFiles}" STREQUAL "")
        file(TO_CMAKE_PATH "$ENV{ProgramFiles}" _rad_pf)
        string(REGEX REPLACE "/+$" "" _rad_pf "${_rad_pf}")
        list(APPEND _rad_pf_roots "${_rad_pf}")
      endif()
      set(_rad_pf86_env "ProgramFiles(x86)")
      if(DEFINED "ENV{${_rad_pf86_env}}" AND NOT "$ENV{${_rad_pf86_env}}" STREQUAL "")
        file(TO_CMAKE_PATH "$ENV{${_rad_pf86_env}}" _rad_pf86)
        string(REGEX REPLACE "/+$" "" _rad_pf86 "${_rad_pf86}")
        list(APPEND _rad_pf_roots "${_rad_pf86}")
      endif()
      list(REMOVE_DUPLICATES _rad_pf_roots)
      set(_rad_fallback_hits "")
      foreach(_pf IN LISTS _rad_pf_roots)
        file(GLOB _hits "${_pf}/Microsoft Visual Studio/*/*/VC/Redist/MSVC/*/x64/Microsoft.VC14*.CRT")
        if(_hits)
          list(APPEND _rad_fallback_hits ${_hits})
        endif()
      endforeach()
      if(_rad_fallback_hits)
        _rad_win_sort_crt_by_version(_rad_fallback_hits _rad_fallback_sorted)
        list(APPEND _rad_msvc_crt_candidates ${_rad_fallback_sorted})
      endif()
    endif()

    set(_rad_msvc_crt_required
      vcruntime140.dll
      vcruntime140_1.dll
      msvcp140.dll
      msvcp140_1.dll
      concrt140.dll)
    set(_rad_msvc_crt_dir "")
    foreach(_cand IN LISTS _rad_msvc_crt_candidates)
      if(NOT IS_DIRECTORY "${_cand}")
        continue()
      endif()
      string(TOLOWER "${_cand}" _cand_lower)
      if(_cand_lower MATCHES "(^|/)(debug_nonredist|onecore|spectre|x86|arm|arm64)(/|$)")
        continue()
      endif()
      set(_cand_ok TRUE)
      foreach(_req_dll IN LISTS _rad_msvc_crt_required)
        if(NOT EXISTS "${_cand}/${_req_dll}")
          set(_cand_ok FALSE)
          break()
        endif()
      endforeach()
      if(_cand_ok)
        set(_rad_msvc_crt_dir "${_cand}")
        break()
      endif()
    endforeach()

    if(NOT _rad_msvc_crt_dir)
      message(FATAL_ERROR
        "RadWindows: could not locate x64 MSVC app-local CRT redistributable directory "
        "(Redist/MSVC/*/x64/Microsoft.VC14*.CRT containing vcruntime140.dll, "
        "vcruntime140_1.dll, msvcp140.dll, msvcp140_1.dll, concrt140.dll). "
        "Initialize the MSVC x64 developer environment (VCToolsRedistDir), pass "
        "-DRAD_WIN_MSVC_CRT_DIR=<path>, or set -DRAD_WIN_STAGE_MSVC_CRT=OFF.")
    endif()

    file(GLOB _rad_msvc_crt_dlls "${_rad_msvc_crt_dir}/*.dll")
    list(SORT _rad_msvc_crt_dlls)
    set(_rad_crt_stage_dirs "${CMAKE_BINARY_DIR}/bin")
    if(RAD_BUILD_TESTS)
      list(APPEND _rad_crt_stage_dirs "${CMAKE_BINARY_DIR}/tests")
    endif()
    set(_rad_staged_crt_names "")
    foreach(_src_dll IN LISTS _rad_msvc_crt_dlls)
      get_filename_component(_dll "${_src_dll}" NAME)
      string(TOLOWER "${_dll}" _dll_lower)
      # Defense-in-depth: never stage non-redistributable debug CRT DLLs
      # (vcruntime140d.dll, vcruntime140_1d.dll, msvcp140d_atomic_wait.dll, ucrtbased.dll, etc.).
      if(_dll_lower MATCHES "^(vcruntime|msvcp|concrt|vcomp|vccorlib)[0-9]+(d(_[0-9a-z_]+)?|_[0-9a-z_]+d)\\.dll$"
         OR _dll_lower STREQUAL "ucrtbased.dll")
        continue()
      endif()
      foreach(_stage_dir IN LISTS _rad_crt_stage_dirs)
        file(MAKE_DIRECTORY "${_stage_dir}")
        file(COPY_FILE "${_src_dll}" "${_stage_dir}/${_dll}" ONLY_IF_DIFFERENT)
      endforeach()
      install(FILES "${_src_dll}" DESTINATION "${CMAKE_INSTALL_BINDIR}")
      list(APPEND _rad_staged_crt_names "${_dll}")
    endforeach()
    string(JOIN ", " _rad_crt_list_str ${_rad_staged_crt_names})
    message(STATUS "radiance(win): staging MSVC app-local CRT DLLs from ${_rad_msvc_crt_dir}: ${_rad_crt_list_str}")
  endif()

  # Stage AMD ROCm runtime DLLs beside radiance.exe so Windows loads the exact SDK runtime
  # instead of a stale System32\amdhip64_7.dll from an older Adrenalin driver package.
  # Never stage into radiance_home/kernels/ (the plugin loader scans that directory).
  set(_rad_rocm_root "${RAD_ROCM_ROOT}")
  if(NOT _rad_rocm_root AND DEFINED ROCM_PATH AND ROCM_PATH)
    set(_rad_rocm_root "${ROCM_PATH}")
  endif()
  if(RAD_HIP_FOUND AND _rad_rocm_root AND EXISTS "${_rad_rocm_root}/bin")
    file(GLOB _rad_rocm_dll_paths
      "${_rad_rocm_root}/bin/amdhip64*.dll"
      "${_rad_rocm_root}/bin/amd_comgr*.dll"
      "${_rad_rocm_root}/bin/rocm_kpack*.dll")
    list(SORT _rad_rocm_dll_paths)
    foreach(_src_dll IN LISTS _rad_rocm_dll_paths)
      get_filename_component(_dll "${_src_dll}" NAME)
      foreach(_stage_dir "${CMAKE_BINARY_DIR}/bin" "${CMAKE_BINARY_DIR}/tests")
        file(MAKE_DIRECTORY "${_stage_dir}")
        file(COPY_FILE "${_src_dll}" "${_stage_dir}/${_dll}" ONLY_IF_DIFFERENT)
      endforeach()
      install(FILES "${_src_dll}" DESTINATION "${CMAKE_INSTALL_BINDIR}")
      message(STATUS "radiance(win): staging ROCm runtime DLL ${_dll}")
    endforeach()
    if(EXISTS "${_rad_rocm_root}/share/doc/amd_comgr/LICENSE.txt")
      install(FILES "${_rad_rocm_root}/share/doc/amd_comgr/LICENSE.txt"
              DESTINATION "${CMAKE_INSTALL_DOCDIR}/third_party"
              RENAME amd_comgr.LICENSE.txt)
    endif()
    if(EXISTS "${_rad_rocm_root}/share/doc/hipcc/LICENSE.txt")
      install(FILES "${_rad_rocm_root}/share/doc/hipcc/LICENSE.txt"
              DESTINATION "${CMAKE_INSTALL_DOCDIR}/third_party"
              RENAME rocm_hipcc.LICENSE.txt)
    endif()
  endif()

  # Stage NVIDIA CUDA EULA Attachment A redistributable runtime DLLs beside radiance.exe /
  # bw_selftest.exe (never inside radiance_home/kernels/ so the plugin loader never tries to
  # load them as Radiance plugins).
  if(RAD_CUDA_FOUND)
    set(_rad_cuda_maj "12")
    if(DEFINED CUDAToolkit_VERSION_MAJOR AND CUDAToolkit_VERSION_MAJOR)
      set(_rad_cuda_maj "${CUDAToolkit_VERSION_MAJOR}")
    endif()
    set(_rad_cuda_dll_hints "")
    set(_rad_cuda_root_hints "")
    if(DEFINED CUDAToolkit_BIN_DIR AND CUDAToolkit_BIN_DIR)
      list(APPEND _rad_cuda_dll_hints "${CUDAToolkit_BIN_DIR}")
      get_filename_component(_rad_cuda_bin_parent "${CUDAToolkit_BIN_DIR}" DIRECTORY)
      list(APPEND _rad_cuda_root_hints "${_rad_cuda_bin_parent}")
    endif()
    if(DEFINED CUDAToolkit_TARGET_DIR AND CUDAToolkit_TARGET_DIR)
      list(APPEND _rad_cuda_dll_hints "${CUDAToolkit_TARGET_DIR}/bin" "${CUDAToolkit_TARGET_DIR}/bin/x64")
      list(APPEND _rad_cuda_root_hints "${CUDAToolkit_TARGET_DIR}")
    endif()
    if(DEFINED CUDAToolkit_ROOT AND CUDAToolkit_ROOT)
      list(APPEND _rad_cuda_dll_hints "${CUDAToolkit_ROOT}/bin" "${CUDAToolkit_ROOT}/bin/x64")
      list(APPEND _rad_cuda_root_hints "${CUDAToolkit_ROOT}")
    endif()
    if(DEFINED ENV{CUDA_PATH} AND NOT "$ENV{CUDA_PATH}" STREQUAL "")
      list(APPEND _rad_cuda_dll_hints "$ENV{CUDA_PATH}/bin" "$ENV{CUDA_PATH}/bin/x64")
      list(APPEND _rad_cuda_root_hints "$ENV{CUDA_PATH}")
    endif()
    if(DEFINED ENV{CUDA_HOME} AND NOT "$ENV{CUDA_HOME}" STREQUAL "")
      list(APPEND _rad_cuda_dll_hints "$ENV{CUDA_HOME}/bin" "$ENV{CUDA_HOME}/bin/x64")
      list(APPEND _rad_cuda_root_hints "$ENV{CUDA_HOME}")
    endif()
    set(_rad_cuda_stage_dirs "${CMAKE_BINARY_DIR}/bin")
    if(RAD_BUILD_TESTS)
      list(APPEND _rad_cuda_stage_dirs "${CMAKE_BINARY_DIR}/tests")
    endif()
    foreach(_cuda_dll IN ITEMS
        "cudart64_${_rad_cuda_maj}.dll"
        "cublasLt64_${_rad_cuda_maj}.dll"
        "cublas64_${_rad_cuda_maj}.dll")
      string(MAKE_C_IDENTIFIER "RAD_WIN_CUDA_DLL_${_cuda_dll}" _dll_var)
      unset(${_dll_var} CACHE)
      find_file(${_dll_var} NAMES "${_cuda_dll}" HINTS ${_rad_cuda_dll_hints} NO_DEFAULT_PATH)
      if(${_dll_var} AND EXISTS "${${_dll_var}}")
        message(STATUS "radiance(win): staging CUDA runtime DLL ${${_dll_var}}")
        foreach(_stage_dir IN LISTS _rad_cuda_stage_dirs)
          file(MAKE_DIRECTORY "${_stage_dir}")
          configure_file("${${_dll_var}}" "${_stage_dir}/${_cuda_dll}" COPYONLY)
        endforeach()
        install(FILES "${${_dll_var}}" DESTINATION "${CMAKE_INSTALL_BINDIR}")
      else()
        message(FATAL_ERROR
          "RadWindows: RAD_CUDA_FOUND is ON but required CUDA redistributable '${_cuda_dll}' "
          "was not found in: ${_rad_cuda_dll_hints}")
      endif()
    endforeach()

    # Install NVIDIA CUDA Toolkit EULA notice when present in the toolkit root (strictly NO_DEFAULT_PATH).
    unset(_rad_cuda_eula CACHE)
    find_file(_rad_cuda_eula NAMES EULA.txt HINTS ${_rad_cuda_root_hints} NO_DEFAULT_PATH)
    if(_rad_cuda_eula AND EXISTS "${_rad_cuda_eula}")
      install(FILES "${_rad_cuda_eula}"
              DESTINATION "${CMAKE_INSTALL_DOCDIR}/third_party"
              RENAME NVIDIA_CUDA_EULA.txt)
    endif()
  endif()
endfunction()

# Install SDK pieces for Windows out-of-tree plugins (`find_package(radiance)`).
install(TARGETS rad_win_compat rad_win_host_imports EXPORT radianceTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        COMPONENT sdk)
install(FILES "${RAD_WIN_HOST_LIB}"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        COMPONENT sdk)
install(DIRECTORY "${RAD_WIN_COMPAT_INC}/"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/radiance/win_compat"
        COMPONENT sdk
        FILES_MATCHING PATTERN "*.h")
install(FILES
        "${CMAKE_CURRENT_LIST_DIR}/RadWindowsPlugin.cmake"
        "${RAD_WIN_DELAYLOAD_HOOK}"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/radiance"
        COMPONENT sdk)
