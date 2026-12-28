#!/bin/sh
# OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
#
# audit_tarball_elf.sh -- Hardened ELF, DT_RUNPATH, GLIBC ceiling, dlopen, and sandbox audit
# for relocatable native Linux Radiance Omni tarballs (.tar.zst).
#
# Usage:
#   sh scripts/audit_tarball_elf.sh <bundle.tar.zst> --backend <cuda12|rocm> [--max-mib 300]

set -eu
LC_ALL=C
export LC_ALL
ulimit -c 0 2>/dev/null || true

for tool in objdump readelf ldd zstd tar python3 awk readlink; do
  command -v "$tool" >/dev/null 2>&1 || {
    printf 'audit_tarball_elf: required tool not found: %s\n' "$tool" >&2
    exit 1
  }
done

TARBALL=""
BACKEND=""
MAX_MIB="300"
GLIBC_MAX="2.35"

usage() {
  cat <<'EOF'
Usage: audit_tarball_elf.sh <bundle.tar.zst> --backend <cuda12|rocm> [--max-mib 300] [--glibc-max 2.35]
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --backend=*) BACKEND="${1#--backend=}"; shift ;;
    --max-mib) MAX_MIB="$2"; shift 2 ;;
    --max-mib=*) MAX_MIB="${1#--max-mib=}"; shift ;;
    --glibc-max) GLIBC_MAX="$2"; shift 2 ;;
    --glibc-max=*) GLIBC_MAX="${1#--glibc-max=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) printf 'audit_tarball_elf: unknown option: %s\n' "$1" >&2; exit 2 ;;
    *) TARBALL="$1"; shift ;;
  esac
done

if [ -z "$TARBALL" ] || [ ! -f "$TARBALL" ]; then
  printf 'audit_tarball_elf: tarball not found: %s\n' "$TARBALL" >&2
  exit 2
fi
case "$BACKEND" in
  cuda12|rocm) ;;
  *) printf 'audit_tarball_elf: --backend must be cuda12 or rocm\n' >&2; exit 2 ;;
esac

# 0. Check archive size budget.
SIZE_BYTES="$(wc -c < "$TARBALL" | tr -d ' ')"
MAX_BYTES="$((MAX_MIB * 1024 * 1024))"
printf '[audit] Archive: %s (%s bytes, limit %s MiB)\n' "$TARBALL" "$SIZE_BYTES" "$MAX_MIB"
if [ "$SIZE_BYTES" -gt "$MAX_BYTES" ]; then
  printf '[FAIL] Archive size %s B exceeds cap %s B (%s MiB)\n' "$SIZE_BYTES" "$MAX_BYTES" "$MAX_MIB" >&2
  exit 1
fi

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/reloc_audit_$$.XXXXXX")"
cleanup() { rm -rf -- "$TMP_ROOT"; }
trap cleanup EXIT

# Extract into randomized relocated directory with RADIANCE_HOME unset.
tar -I 'zstd -d' -xf "$TARBALL" -C "$TMP_ROOT"
TOP_COUNT="$(find "$TMP_ROOT" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')"
if [ "$TOP_COUNT" -ne 1 ]; then
  printf '[FAIL] Expected exactly 1 top-level directory in tarball, found %s\n' "$TOP_COUNT" >&2
  exit 1
fi
PREFIX="$(find "$TMP_ROOT" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
if [ -z "$PREFIX" ] || [ ! -d "$PREFIX" ]; then
  printf '[FAIL] Top-level archive entry is not a directory\n' >&2
  exit 1
fi
PREFIX="$(readlink -f "$PREFIX")"
printf '[audit] Relocated prefix: %s\n' "$PREFIX"

# Collect all ELF files inside PREFIX.
ELF_LIST="${TMP_ROOT}/elves.txt"
find "$PREFIX" -type f | while IFS= read -r f; do
  if [ "$(od -An -tx1 -N4 "$f" 2>/dev/null | tr -d ' \n')" = "7f454c46" ]; then
    printf '%s\n' "$f"
  fi
done | sort > "$ELF_LIST"

ELF_COUNT="$(wc -l < "$ELF_LIST" | tr -d ' ')"
if [ "$ELF_COUNT" -eq 0 ]; then
  printf '[FAIL] No ELF binaries found in %s\n' "$PREFIX" >&2
  exit 1
fi
printf '[audit] Auditing %s ELF files...\n' "$ELF_COUNT"

# 1. GLIBC symbol ceiling check (<= 2.35).
GLIBC_FAIL=0
while IFS= read -r elf; do
  if ! OBJDUMP_OUT="$(objdump -T "$elf" 2>&1)"; then
    printf '[FAIL] objdump -T failed on %s: %s\n' "$elf" "$OBJDUMP_OUT" >&2
    GLIBC_FAIL=1
    continue
  fi
  VERS="$(printf '%s\n' "$OBJDUMP_OUT" | grep -oE 'GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?' | sed 's/^GLIBC_//' | sort -u || true)"
  for v in $VERS; do
    HIGHER="$(printf '%s\n%s\n' "$GLIBC_MAX" "$v" | sort -V | tail -n 1)"
    if [ "$HIGHER" != "$GLIBC_MAX" ]; then
      printf '[FAIL] %s requires GLIBC_%s (> %s)\n' "$elf" "$v" "$GLIBC_MAX" >&2
      GLIBC_FAIL=1
    fi
  done
done < "$ELF_LIST"
[ "$GLIBC_FAIL" -eq 0 ] || exit 1
printf '[PASS] GLIBC symbol ceiling <= %s\n' "$GLIBC_MAX"

# 2. Strict DT_RUNPATH whitelist check (ZERO legacy DT_RPATH, EVERY component must be $ORIGIN-relative
#    and stay strictly inside the relocated bundle prefix).
RPATH_FAIL=0
while IFS= read -r elf; do
  if ! DYN="$(readelf -d "$elf" 2>&1)"; then
    printf '[FAIL] readelf -d failed on %s: %s\n' "$elf" "$DYN" >&2
    RPATH_FAIL=1
    continue
  fi
  if printf '%s\n' "$DYN" | grep -q '(RPATH)'; then
    printf '[FAIL] %s has forbidden legacy DT_RPATH (must use DT_RUNPATH)\n' "$elf" >&2
    RPATH_FAIL=1
  fi
  RUNPATH_VAL="$(printf '%s\n' "$DYN" | sed -n 's/.*(RUNPATH).*\[//p' | sed 's/\].*$//' | head -n 1)"
  if [ -z "$RUNPATH_VAL" ]; then
    printf '[FAIL] %s is missing DT_RUNPATH\n' "$elf" >&2
    RPATH_FAIL=1
    continue
  fi
  # Validate every colon-separated DT_RUNPATH component via strict $ORIGIN whitelist.
  OLD_IFS="$IFS"
  IFS=":"
  for comp in $RUNPATH_VAL; do
    case "$comp" in
      '$ORIGIN'|'$ORIGIN/'*)
        ;;
      *)
        printf '[FAIL] %s has non-$ORIGIN DT_RUNPATH component "%s" (full: %s)\n' "$elf" "$comp" "$RUNPATH_VAL" >&2
        RPATH_FAIL=1
        ;;
    esac
  done
  IFS="$OLD_IFS"
  case "$elf" in
    "${PREFIX}/bin/"*)
      if [ "$RUNPATH_VAL" != '$ORIGIN/../lib' ]; then
        printf '[FAIL] %s expected DT_RUNPATH $ORIGIN/../lib, got "%s"\n' "$elf" "$RUNPATH_VAL" >&2
        RPATH_FAIL=1
      fi
      ;;
    "${PREFIX}/lib/"*)
      if [ "$RUNPATH_VAL" != '$ORIGIN' ]; then
        printf '[FAIL] %s expected DT_RUNPATH $ORIGIN, got "%s"\n' "$elf" "$RUNPATH_VAL" >&2
        RPATH_FAIL=1
      fi
      ;;
    "${PREFIX}/share/radiance/"*/*.so)
      if [ "$RUNPATH_VAL" != '$ORIGIN/../../../lib' ]; then
        printf '[FAIL] %s expected DT_RUNPATH $ORIGIN/../../../lib, got "%s"\n' "$elf" "$RUNPATH_VAL" >&2
        RPATH_FAIL=1
      fi
      ;;
  esac
done < "$ELF_LIST"
[ "$RPATH_FAIL" -eq 0 ] || exit 1
printf '[PASS] Strict $ORIGIN-only DT_RUNPATH verification\n'

# 2b. Verify all non-linker shared libraries in the bundle are non-executable
#     (preventing Debian lintian E: shared-library-is-executable). Fail closed on find errors.
if ! EXEC_SOS="$(find -H "$PREFIX" -type f \( -name '*.so' -o -name '*.so.*' \) \
    ! -name 'ld-linux*' ! -name 'ld-*.so*' ! -name 'ld.so*' \
    \( -perm -100 -o -perm -010 -o -perm -001 \))"; then
  printf '[FAIL] find failed while auditing shared library permissions under %s\n' "$PREFIX" >&2
  exit 1
fi
if [ -n "$EXEC_SOS" ]; then
  EXEC_SOS="$(printf '%s\n' "$EXEC_SOS" | sort)"
  printf '[FAIL] Executable shared libraries found under %s (must be non-executable, e.g. 0644):\n%s\n' "$PREFIX" "$EXEC_SOS" >&2
  exit 1
fi
printf '[PASS] Non-linker shared libraries are non-executable\n'

# 3. Host-boundary closure check via ldd with empty LD_LIBRARY_PATH.
is_host_allowlisted() {
  case "$1" in
    ld-linux-x86-64.so.2|libc.so.6|libm.so.6|libpthread.so.0|libdl.so.2|librt.so.1|libresolv.so.2|libutil.so.1|libcuda.so.1)
      return 0 ;;
    *)
      return 1 ;;
  esac
}

LDD_FAIL=0
while IFS= read -r elf; do
  if ! OUT="$(LD_LIBRARY_PATH="" ldd "$elf" 2>&1)"; then
    printf '[FAIL] ldd failed on %s: %s\n' "$elf" "$OUT" >&2
    LDD_FAIL=1
    continue
  fi
  printf '%s\n' "$OUT" | while IFS= read -r line; do
    case "$line" in
      *"not found"*)
        LIBNAME="$(printf '%s' "$line" | awk '{print $1}')"
        if [ "$BACKEND" = "cuda12" ] && [ "$LIBNAME" = "libcuda.so.1" ]; then
          continue
        fi
        printf '[FAIL] %s: unresolved dependency: %s\n' "$elf" "$line" >&2
        exit 1
        ;;
      *" => /"*)
        LIBNAME="$(printf '%s' "$line" | awk '{print $1}')"
        LIBPATH="$(printf '%s' "$line" | awk '{print $3}')"
        REAL_LIBPATH="$(readlink -f "$LIBPATH" 2>/dev/null || printf '%s' "$LIBPATH")"
        case "$REAL_LIBPATH" in
          "${PREFIX}/lib/"*) ;;
          *)
            if ! is_host_allowlisted "$(basename "$LIBNAME")"; then
              printf '[FAIL] %s resolves %s from host %s (resolved: %s; not bundled & not allowlisted)\n' "$elf" "$LIBNAME" "$LIBPATH" "$REAL_LIBPATH" >&2
              exit 1
            fi
            ;;
        esac
        ;;
    esac
  done || LDD_FAIL=1
done < "$ELF_LIST"
[ "$LDD_FAIL" -eq 0 ] || exit 1
printf '[PASS] Host-boundary closure check\n'

# 3b. Require backend-critical payloads exist in the bundle.
if [ "$BACKEND" = "cuda12" ]; then
  test -f "${PREFIX}/share/radiance/kernels/libbw.so" || {
    printf '[FAIL] cuda12 bundle missing share/radiance/kernels/libbw.so\n' >&2; exit 1; }
  test -f "${PREFIX}/lib/libcublasLt.so.12" || {
    printf '[FAIL] cuda12 Strategy 2 bundle missing lib/libcublasLt.so.12\n' >&2; exit 1; }
  printf '[PASS] Backend-critical CUDA payloads present (libbw.so + libcublasLt.so.12)\n'
elif [ "$BACKEND" = "rocm" ]; then
  if [ ! -f "${PREFIX}/share/radiance/kernels/libr4d.so" ] && [ ! -f "${PREFIX}/share/radiance/kernels/libr3d.so" ]; then
    printf '[FAIL] rocm bundle missing kernel plugin (libr4d.so or libr3d.so)\n' >&2; exit 1
  fi
  COMGR_FOUND="$(ls "${PREFIX}/lib"/libamd_comgr.so.* 2>/dev/null | head -n 1 || true)"
  if [ -z "$COMGR_FOUND" ]; then
    printf '[FAIL] rocm bundle missing lib/libamd_comgr.so.*\n' >&2; exit 1
  fi
  printf '[PASS] Backend-critical ROCm payloads present (libr4d/libr3d + libamd_comgr)\n'
fi

# 4. cos_exec_cli isolation + live Lua eval smoke test.
if [ -x "${PREFIX}/bin/cos_exec_cli" ]; then
  NEEDED="$(readelf -d "${PREFIX}/bin/cos_exec_cli" | grep '(NEEDED)' || true)"
  if printf '%s\n' "$NEEDED" | grep -qE 'libamdhip64|libhsa-runtime64|libcudart|libcublasLt|libgomp|libavformat|libavcodec'; then
    printf '[FAIL] cos_exec_cli links forbidden GPU/OpenMP/FFmpeg library:\n%s\n' "$NEEDED" >&2
    exit 1
  fi
  env -u RADIANCE_HOME LD_LIBRARY_PATH="" "${PREFIX}/bin/cos_exec_cli" --help >/dev/null
  LUA_OUT="$(printf 'EXEC lua\treturn 6*7\n' | env -u RADIANCE_HOME LD_LIBRARY_PATH="" "${PREFIX}/bin/cos_exec_cli" --no-kb)"
  if ! printf '%s\n' "$LUA_OUT" | grep -q '42'; then
    printf '[FAIL] cos_exec_cli live Lua eval did not return 42 (got: %s)\n' "$LUA_OUT" >&2
    exit 1
  fi
  printf '[PASS] cos_exec_cli DT_NEEDED isolation & live Lua eval (6*7=42)\n'
fi

# 5. Relocated binary execution & auto-discovery without RADIANCE_HOME.
env -u RADIANCE_HOME LD_LIBRARY_PATH="" "${PREFIX}/bin/radiance" --help >/dev/null
env -u RADIANCE_HOME LD_LIBRARY_PATH="" "${PREFIX}/bin/rad-info" --help >/dev/null
env -u RADIANCE_HOME LD_LIBRARY_PATH="" "${PREFIX}/bin/omni-pack" --help >/dev/null
rc=0
env -u RADIANCE_HOME LD_LIBRARY_PATH="" "${PREFIX}/bin/omni-cvec" >/dev/null 2>&1 || rc=$?
if [ "$rc" -ne 2 ]; then
  printf '[FAIL] omni-cvec with no args exited %s (expected 2)\n' "$rc" >&2
  exit 1
fi
test -d "${PREFIX}/share/radiance/coproc_kb/en"
test -f "${PREFIX}/share/radiance/skillpacks/bundle_manifest.json"
test -f "${PREFIX}/share/radiance/omni_manifest.json"
test -f "${PREFIX}/share/doc/ffmpeg/COPYING.LGPLv2.1"
test -f "${PREFIX}/TARBALL_META.json"
printf '[PASS] Relocated binary & asset auto-discovery checks\n'

# 6. Python ctypes.CDLL(..., RTLD_NOW) plugin & FFmpeg chain dlopen check.
if command -v python3 >/dev/null 2>&1; then
  env -u RADIANCE_HOME LD_LIBRARY_PATH="" python3 - "$PREFIX" "$BACKEND" <<'PYEOF'
import ctypes, glob, os, sys
prefix, backend = sys.argv[1], sys.argv[2]
rtld_now = getattr(os, "RTLD_NOW", 2)
targets = []
targets.extend(sorted(glob.glob(os.path.join(prefix, "lib", "libavformat.so*"))))
targets.extend(sorted(glob.glob(os.path.join(prefix, "share", "radiance", "kernels", "libavx.so"))))
targets.extend(sorted(glob.glob(os.path.join(prefix, "share", "radiance", "kernels", "libref.so"))))
targets.extend(sorted(glob.glob(os.path.join(prefix, "share", "radiance", "quantizers", "*.so"))))
if backend == "rocm":
    targets.extend(sorted(glob.glob(os.path.join(prefix, "lib", "libamd_comgr.so.*"))))
    for kp in ("libr4d.so", "libr3d.so", "libhalo.so"):
        targets.extend(sorted(glob.glob(os.path.join(prefix, "share", "radiance", "kernels", kp))))
seen = set()
for t in targets:
    real = os.path.realpath(t)
    if real in seen or not os.path.isfile(real):
        continue
    seen.add(real)
    ctypes.CDLL(real, mode=rtld_now)
print(f"[PASS] ctypes.CDLL(RTLD_NOW) loaded {len(seen)} shared libraries cleanly")
PYEOF
fi

# 7. Hostile LD_LIBRARY_PATH smoke test via wrapper AND direct native C++ binaries (with sanitized env).
if [ -x "${PREFIX}/bin/radiance-omni" ]; then
  HOSTILE_LIB="${TMP_ROOT}/hostile_lib"
  mkdir -p "$HOSTILE_LIB"
  printf 'not an elf' > "${HOSTILE_LIB}/libstdc++.so.6"
  env -u RADIANCE_HOME LD_LIBRARY_PATH="$HOSTILE_LIB" "${PREFIX}/bin/radiance-omni" --version >/dev/null
  # Verify sanitized wrapper env launches real C++ binaries (radiance + omni-cvec) cleanly despite hostile parent LD_LIBRARY_PATH!
  env -u RADIANCE_HOME LD_LIBRARY_PATH="$HOSTILE_LIB" python3 - "${PREFIX}/bin/radiance-omni" "${PREFIX}/bin/radiance" "${PREFIX}/bin/omni-cvec" <<'PYEOF'
import importlib.machinery, importlib.util, subprocess, sys
cli_path, rad_bin, cvec_bin = sys.argv[1:4]
loader = importlib.machinery.SourceFileLoader("ro_audit", cli_path)
spec = importlib.util.spec_from_loader("ro_audit", loader)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
loader.exec_module(mod)
env = mod._build_native_env(rad_bin)
assert "LD_LIBRARY_PATH" not in env
subprocess.run([rad_bin, "--help"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
r = subprocess.run([cvec_bin], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
assert r.returncode == 2, f"omni-cvec exited {r.returncode}"
PYEOF
  printf '[PASS] Hostile LD_LIBRARY_PATH wrapper + real C++ binary (radiance & omni-cvec) check\n'
fi

printf '[audit] ALL CHECKS PASSED for %s\n' "$TARBALL"
