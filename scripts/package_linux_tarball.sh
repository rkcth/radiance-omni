#!/bin/sh
# OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
#
# package_linux_tarball.sh -- Assemble a deterministic, relocatable native Linux `.tar.zst`
# bundle for Radiance Omni (NVIDIA CUDA 12 Strategy 2 with bundled libcublasLt.so.12, or AMD ROCm).
#
# Usage:
#   sh scripts/package_linux_tarball.sh \
#     --stage-dir /stage/opt/radiance \
#     --repo-root /src \
#     --backend <cuda12|rocm> \
#     --version 3.2.0 \
#     --arch-targets "89-real;120-real;120-virtual" \
#     --out-dir /dist

set -eu
LC_ALL=C
export LC_ALL
ulimit -c 0 2>/dev/null || true

STAGE_DIR=""
REPO_ROOT=""
BACKEND=""
VERSION=""
ARCH_TARGETS=""
OUT_DIR=""
FFMPEG_DIR="/opt/ffmpeg"
ROCM_DIR="/opt/rocm"
CUDA_LIB_DIR="/usr/local/cuda/lib64"
GLIBC_MAX="2.35"

usage() {
  cat <<'EOF'
Usage: package_linux_tarball.sh --stage-dir DIR --repo-root DIR --backend <cuda12|rocm> \
                                --version X.Y.Z --out-dir DIR [--arch-targets STR]
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --stage-dir) STAGE_DIR="$2"; shift 2 ;;
    --repo-root) REPO_ROOT="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    --arch-targets) ARCH_TARGETS="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --ffmpeg-dir) FFMPEG_DIR="$2"; shift 2 ;;
    --rocm-dir) ROCM_DIR="$2"; shift 2 ;;
    --cuda-lib-dir) CUDA_LIB_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'package_linux_tarball: unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

[ -d "$STAGE_DIR" ] || { printf 'package_linux_tarball: missing --stage-dir: %s\n' "$STAGE_DIR" >&2; exit 2; }
[ -d "$REPO_ROOT" ] || { printf 'package_linux_tarball: missing --repo-root: %s\n' "$REPO_ROOT" >&2; exit 2; }
[ -n "$VERSION" ] || { printf 'package_linux_tarball: --version is required\n' >&2; exit 2; }
[ -n "$OUT_DIR" ] || { printf 'package_linux_tarball: --out-dir is required\n' >&2; exit 2; }
case "$BACKEND" in
  cuda12|rocm) ;;
  *) printf 'package_linux_tarball: --backend must be cuda12 or rocm\n' >&2; exit 2 ;;
esac

# Check required toolchain upfront (avoid silent pipeline failures).
for tool in patchelf zstd ldd awk readelf objdump strip python3; do
  command -v "$tool" >/dev/null 2>&1 || {
    printf 'package_linux_tarball: required tool not found: %s\n' "$tool" >&2
    exit 1
  }
done
PATCHELF_VER="$(patchelf --version | awk '{print $2}' | head -n 1)"
HIGHER_PE="$(printf '0.18.0\n%s\n' "$PATCHELF_VER" | sort -V | tail -n 1)"
if [ "$HIGHER_PE" != "$PATCHELF_VER" ]; then
  printf 'package_linux_tarball: patchelf >= 0.18.0 required (found %s)\n' "$PATCHELF_VER" >&2
  exit 1
fi

BUNDLE_NAME="radiance-omni-v${VERSION}-linux-x86_64-${BACKEND}"
TOP_NAME="radiance-omni-v${VERSION}-${BACKEND}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pkg_tarball_$$.XXXXXX")"
cleanup() { rm -rf -- "$WORK_DIR"; }
trap cleanup EXIT

PREFIX="${WORK_DIR}/${TOP_NAME}"
mkdir -p "${PREFIX}/bin" "${PREFIX}/lib" "${PREFIX}/libexec/radiance" \
         "${PREFIX}/share/radiance" "${PREFIX}/share/doc/ffmpeg" "${PREFIX}/share/doc/third_party"

# 1. Copy core binaries & smart CLI wrapper.
for b in radiance cos_exec_cli omni-cvec omni-pack rad-graft-dflash2 rad-info rad-convert rad-schemas rad-tokcheck rad-yaml; do
  if [ -f "${STAGE_DIR}/bin/${b}" ]; then
    cp -L "${STAGE_DIR}/bin/${b}" "${PREFIX}/bin/${b}"
    chmod 0755 "${PREFIX}/bin/${b}"
  fi
done
if [ "$BACKEND" = "cuda12" ] && [ -f "${STAGE_DIR}/bin/bw_selftest" ]; then
  cp -L "${STAGE_DIR}/bin/bw_selftest" "${PREFIX}/bin/bw_selftest"
  chmod 0755 "${PREFIX}/bin/bw_selftest"
fi
cp "${REPO_ROOT}/scripts/radiance-omni" "${PREFIX}/bin/radiance-omni"
chmod 0755 "${PREFIX}/bin/radiance-omni"

# 2. Copy libexec/radiance/hfget.sh.
if [ -f "${STAGE_DIR}/libexec/radiance/hfget.sh" ]; then
  cp -L "${STAGE_DIR}/libexec/radiance/hfget.sh" "${PREFIX}/libexec/radiance/hfget.sh"
elif [ -f "${REPO_ROOT}/scripts/hfget.sh" ]; then
  cp -L "${REPO_ROOT}/scripts/hfget.sh" "${PREFIX}/libexec/radiance/hfget.sh"
fi
chmod 0755 "${PREFIX}/libexec/radiance/hfget.sh"

# 3. Copy share/radiance (plugins, offline KB, skillpacks, vectors, recipes, model catalog).
cp -a "${STAGE_DIR}/share/radiance/." "${PREFIX}/share/radiance/"
rm -f "${PREFIX}/share/radiance/kernels/glm.so" "${PREFIX}/share/radiance/kernels/spechub.so" \
      "${PREFIX}/share/radiance/.host-tests-passed"
if [ -d "${REPO_ROOT}/data/recipes" ]; then
  mkdir -p "${PREFIX}/share/radiance/recipes"
  cp "${REPO_ROOT}/data/recipes/"*.recipe "${PREFIX}/share/radiance/recipes/" 2>/dev/null || true
fi
# Model catalog snapshot ONLY (NEVER contains self-referential tarball checksums).
cp "${REPO_ROOT}/docs/omni_manifest.json" "${PREFIX}/share/radiance/omni_manifest.json"

# 4. Copy FFmpeg & third-party licenses.
if [ -d "${FFMPEG_DIR}/share/doc/ffmpeg" ]; then
  cp -a "${FFMPEG_DIR}/share/doc/ffmpeg/." "${PREFIX}/share/doc/ffmpeg/"
fi
if [ -d "${STAGE_DIR}/share/doc/radiance/third_party" ]; then
  cp -a "${STAGE_DIR}/share/doc/radiance/third_party/." "${PREFIX}/share/doc/third_party/"
elif [ -d "${STAGE_DIR}/share/doc/third_party" ]; then
  cp -a "${STAGE_DIR}/share/doc/third_party/." "${PREFIX}/share/doc/third_party/"
fi
cp "${REPO_ROOT}/LICENSE" "${REPO_ROOT}/NOTICE" "${PREFIX}/share/doc/" 2>/dev/null || true

# 5. Discover complete recursive ldd closure across all ELFs (+ backend dlopen targets).
is_host_allowlisted() {
  case "$1" in
    ld-linux-x86-64.so.2|ld-linux-aarch64.so.1|libc.so.6|libm.so.6|libpthread.so.0|libdl.so.2|librt.so.1|libresolv.so.2|libutil.so.1|libcuda.so.1)
      return 0 ;;
    *)
      return 1 ;;
  esac
}

SEED_LIST="${WORK_DIR}/seeds.txt"
find "${PREFIX}/bin" "${PREFIX}/share/radiance" -type f | while IFS= read -r f; do
  if [ "$(od -An -tx1 -N4 "$f" 2>/dev/null | tr -d ' \n')" = "7f454c46" ]; then
    printf '%s\n' "$f"
  fi
done > "$SEED_LIST"

if [ "$BACKEND" = "rocm" ]; then
  COMGR="$(ls "${ROCM_DIR}/lib"/libamd_comgr.so.[0-9] 2>/dev/null | head -n 1 || true)"
  if [ -z "$COMGR" ] || [ ! -f "$COMGR" ]; then
    printf 'package_linux_tarball: required ROCm runtime library libamd_comgr.so.* not found in %s/lib\n' "$ROCM_DIR" >&2
    exit 1
  fi
  printf '%s\n' "$COMGR" >> "$SEED_LIST"
  if [ -f /usr/share/libdrm/amdgpu.ids ]; then
    mkdir -p "${PREFIX}/share/libdrm"
    cp -L /usr/share/libdrm/amdgpu.ids "${PREFIX}/share/libdrm/amdgpu.ids"
  fi
fi

# Recursive BFS over ldd output to gather full transitive dependency closure.
SEEN_LIBS="${WORK_DIR}/seen_libs.txt"
QUEUE="${WORK_DIR}/queue.txt"
NEXT_QUEUE="${WORK_DIR}/next_queue.txt"
: > "$SEEN_LIBS"
cp "$SEED_LIST" "$QUEUE"

SEARCH_PATH="${FFMPEG_DIR}/lib"
[ -d "${ROCM_DIR}/lib" ] && SEARCH_PATH="${SEARCH_PATH}:${ROCM_DIR}/lib"
[ -d "${CUDA_LIB_DIR}" ] && SEARCH_PATH="${SEARCH_PATH}:${CUDA_LIB_DIR}"
for ob_dir in /usr/lib/*/openblas-pthread /usr/lib/*/openblas-openmp /usr/lib/*/openblas-serial; do
  [ -d "$ob_dir" ] && SEARCH_PATH="${SEARCH_PATH}:${ob_dir}"
done

LDD_OUT="${WORK_DIR}/ldd_item.txt"
while [ -s "$QUEUE" ]; do
  : > "$NEXT_QUEUE"
  while IFS= read -r item; do
    if ! LD_LIBRARY_PATH="${SEARCH_PATH}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ldd "$item" > "$LDD_OUT" 2>&1; then
      printf 'package_linux_tarball: ldd failed on %s:\n' "$item" >&2
      cat "$LDD_OUT" >&2
      exit 1
    fi
    while IFS= read -r line; do
      case "$line" in
        *"not found"*)
          miss="$(printf '%s' "$line" | awk '{print $1}')"
          if [ "$BACKEND" = "cuda12" ] && [ "$miss" = "libcuda.so.1" ]; then
            continue
          fi
          printf 'package_linux_tarball: unresolved dependency in %s: %s\n' "$item" "$line" >&2
          exit 1
          ;;
        *" => /"*)
          soname="$(printf '%s' "$line" | awk '{print $1}')"
          libpath="$(printf '%s' "$line" | awk '{print $3}')"
          base="$(basename "$soname")"
          if is_host_allowlisted "$base"; then
            continue
          fi
          # Always ensure SONAME alias exists in PREFIX/lib even if libpath was already seen.
          if [ ! -e "${PREFIX}/lib/${base}" ]; then
            cp -L "$libpath" "${PREFIX}/lib/${base}"
          fi
          if ! grep -Fxq "$libpath" "$SEEN_LIBS"; then
            printf '%s\n' "$libpath" >> "$SEEN_LIBS"
            printf '%s\n' "$libpath" >> "$NEXT_QUEUE"
          fi
          ;;
      esac
    done < "$LDD_OUT"
  done < "$QUEUE"
  mv "$NEXT_QUEUE" "$QUEUE"
done

# Ensure backend-critical payloads exist (fail closed if CUDA/ROCm runtime or kernels are missing).
if [ "$BACKEND" = "cuda12" ]; then
  if [ ! -f "${PREFIX}/share/radiance/kernels/libbw.so" ]; then
    printf 'package_linux_tarball: missing required CUDA kernel plugin share/radiance/kernels/libbw.so\n' >&2
    exit 1
  fi
  if [ ! -f "${PREFIX}/lib/libcublasLt.so.12" ]; then
    CUBLAS_LT="${CUDA_LIB_DIR}/libcublasLt.so.12"
    if [ -f "$CUBLAS_LT" ]; then
      cp -L "$CUBLAS_LT" "${PREFIX}/lib/libcublasLt.so.12"
    else
      printf 'package_linux_tarball: Strategy 2 requires libcublasLt.so.12 (not found in %s)\n' "$CUDA_LIB_DIR" >&2
      exit 1
    fi
  fi
elif [ "$BACKEND" = "rocm" ]; then
  if [ ! -f "${PREFIX}/share/radiance/kernels/libr4d.so" ] && [ ! -f "${PREFIX}/share/radiance/kernels/libr3d.so" ]; then
    printf 'package_linux_tarball: missing required ROCm kernel plugin (libr4d.so or libr3d.so)\n' >&2
    exit 1
  fi
  cp -L "$COMGR" "${PREFIX}/lib/$(basename "$COMGR")"
fi

# Verify libquant.so's OpenBLAS runtime dependency is bundled when linked with RAD_LQ_LAPACK.
if [ -f "${PREFIX}/share/radiance/quantizers/libquant.so" ]; then
  dyn_quant="$(readelf -d "${PREFIX}/share/radiance/quantizers/libquant.so" 2>/dev/null || true)"
  case "$dyn_quant" in
    *"(NEEDED)"*"[libopenblas.so.0]"*)
      if [ ! -f "${PREFIX}/lib/libopenblas.so.0" ]; then
        printf 'package_linux_tarball: libquant.so requires libopenblas.so.0 but it was not bundled in %s/lib\n' "$PREFIX" >&2
        exit 1
      fi
      ;;
  esac
fi

# Generate third-party license closure for every bundled .so if docker/licenses.sh is usable.
if [ -x "${REPO_ROOT}/docker/licenses.sh" ] && command -v dpkg-query >/dev/null 2>&1; then
  BUNDLED_PATHS="$(tr '\n' ' ' < "$SEEN_LIBS")"
  if [ -n "$BUNDLED_PATHS" ]; then
    # shellcheck disable=SC2086
    sh "${REPO_ROOT}/docker/licenses.sh" "${WORK_DIR}/licroot" $BUNDLED_PATHS 2>/dev/null || true
    if [ -d "${WORK_DIR}/licroot/usr/share/doc" ]; then
      cp -a "${WORK_DIR}/licroot/usr/share/doc/." "${PREFIX}/share/doc/third_party/" 2>/dev/null || true
    fi
  fi
fi

# 6. Strip all ELF binaries & shared objects, then apply consistent DT_RUNPATH (NO --force-rpath!).
find "${PREFIX}" -type f | while IFS= read -r f; do
  if [ "$(od -An -tx1 -N4 "$f" 2>/dev/null | tr -d ' \n')" = "7f454c46" ]; then
    strip --strip-unneeded "$f" 2>/dev/null || true
  fi
done

for f in "${PREFIX}/bin/"*; do
  [ -f "$f" ] || continue
  if [ "$(od -An -tx1 -N4 "$f" 2>/dev/null | tr -d ' \n')" = "7f454c46" ]; then
    patchelf --set-rpath '$ORIGIN/../lib' "$f"
  fi
done
for f in "${PREFIX}/lib/"*; do
  [ -f "$f" ] || continue
  if [ "$(od -An -tx1 -N4 "$f" 2>/dev/null | tr -d ' \n')" = "7f454c46" ]; then
    patchelf --set-rpath '$ORIGIN' "$f"
  fi
done
for f in "${PREFIX}/share/radiance/"*/*.so; do
  [ -f "$f" ] || continue
  patchelf --set-rpath '$ORIGIN/../../../lib' "$f"
done

# Verify complete self-contained ldd resolution across bin/, lib/, and share/radiance/
# (including share/radiance/quantizers/libquant.so -> libopenblas.so.0) with empty
# LD_LIBRARY_PATH after RUNPATH rewriting. Filter to dynamically-linked ELFs (DT_NEEDED)
# so non-dynamic ELFs (e.g. .hsaco/.co device objects) are skipped, and reject any
# non-allowlisted dependency that resolves to a host path outside ${PREFIX}/lib.
PREFIX_LIB_REAL="$(readlink -f "${PREFIX}/lib")"
VERIFY_LIST="${WORK_DIR}/verify_elfs.txt"
find "${PREFIX}/bin" "${PREFIX}/lib" "${PREFIX}/share/radiance" -type f > "$VERIFY_LIST"
while IFS= read -r f; do
  dyn_hdr="$(readelf -d "$f" 2>/dev/null || true)"
  case "$dyn_hdr" in
    *"(NEEDED)"*) ;;
    *) continue ;;
  esac
  if ! env -u LD_LIBRARY_PATH ldd "$f" > "$LDD_OUT" 2>&1; then
    printf 'package_linux_tarball: post-patchelf ldd failed on %s:\n' "$f" >&2
    cat "$LDD_OUT" >&2
    exit 1
  fi
  while IFS= read -r line; do
    case "$line" in
      *"not found"*)
        miss="$(printf '%s' "$line" | awk '{print $1}')"
        if [ "$BACKEND" = "cuda12" ] && [ "$miss" = "libcuda.so.1" ]; then
          continue
        fi
        printf 'package_linux_tarball: post-patchelf unresolved dependency in %s: %s\n' "$f" "$line" >&2
        exit 1
        ;;
      *" => /"*)
        soname="$(printf '%s' "$line" | awk '{print $1}')"
        libpath="$(printf '%s' "$line" | awk '{print $3}')"
        base="$(basename "$soname")"
        if is_host_allowlisted "$base"; then
          continue
        fi
        real_lib="$(readlink -f "$libpath" 2>/dev/null || printf '%s' "$libpath")"
        case "$real_lib" in
          "${PREFIX_LIB_REAL}/"*) ;;
          *)
            printf 'package_linux_tarball: post-patchelf host leak in %s: %s -> %s (expected under %s)\n' \
              "$f" "$soname" "$real_lib" "$PREFIX_LIB_REAL" >&2
            exit 1
            ;;
        esac
        ;;
      *)
        first="$(printf '%s' "$line" | awk '{print $1}')"
        case "$first" in
          /*)
            base="$(basename "$first")"
            if is_host_allowlisted "$base"; then
              continue
            fi
            real_lib="$(readlink -f "$first" 2>/dev/null || printf '%s' "$first")"
            case "$real_lib" in
              "${PREFIX_LIB_REAL}/"*) ;;
              *)
                printf 'package_linux_tarball: post-patchelf absolute host dependency in %s: %s -> %s (expected under %s)\n' \
                  "$f" "$first" "$real_lib" "$PREFIX_LIB_REAL" >&2
                exit 1
                ;;
            esac
            ;;
        esac
        ;;
    esac
  done < "$LDD_OUT"
done < "$VERIFY_LIST"

# 7. Normalize permissions & emit TARBALL_META.json.
chmod -R u+rwX,go+rX,go-w "$PREFIX"
# Strip execute bits from all bundled non-linker shared libraries (e.g. FFmpeg installs *.so.* as
# 0755, which triggers Debian lintian E: shared-library-is-executable). Preserves symlinks via
# -type f and skips dynamic linkers (ld-linux*, ld-*.so*, ld.so*).
find -H "$PREFIX" -type f \( -name '*.so' -o -name '*.so.*' \) \
  ! -name 'ld-linux*' ! -name 'ld-*.so*' ! -name 'ld.so*' \
  -exec chmod 0644 -- {} +
python3 - "$PREFIX" "$VERSION" "$BACKEND" "$GLIBC_MAX" "$ARCH_TARGETS" <<'PYEOF'
import hashlib, json, os, sys
prefix, ver, backend, glibc_max, arches = sys.argv[1:6]
files_sha = {}
for root, _, files in os.walk(prefix):
    for fn in sorted(files):
        full = os.path.join(root, fn)
        rel = os.path.relpath(full, prefix)
        if rel == "TARBALL_META.json":
            continue
        h = hashlib.sha256()
        with open(full, "rb") as fp:
            for chunk in iter(lambda: fp.read(1 << 20), b""):
                h.update(chunk)
        files_sha[rel] = h.hexdigest()
meta = {
    "version": ver,
    "backend": backend,
    "glibc_max": glibc_max,
    "arch_targets": [a for a in arches.split(";") if a],
    "files_sha256": files_sha,
}
with open(os.path.join(prefix, "TARBALL_META.json"), "w", encoding="utf-8") as fp:
    json.dump(meta, fp, indent=2, sort_keys=True)
    fp.write("\n")
PYEOF

# 8. Deterministic .tar.zst archive & SHA256SUMS.txt entry.
mkdir -p "$OUT_DIR"
OUT_TAR="${OUT_DIR}/${BUNDLE_NAME}.tar.zst"
tar --sort=name \
    --mtime='UTC 2026-01-01' \
    --owner=0 --group=0 --numeric-owner \
    --no-xattrs --no-acls --no-selinux \
    -C "$WORK_DIR" \
    -I 'zstd -19 -T1' \
    -cf "$OUT_TAR" \
    "$TOP_NAME"

# Also copy staged tree if caller wants to feed package_linux_deb.sh directly.
if [ -n "${RAD_EXPORT_STAGE_DIR:-}" ]; then
  rm -rf -- "$RAD_EXPORT_STAGE_DIR"
  mkdir -p "$(dirname "$RAD_EXPORT_STAGE_DIR")"
  cp -a "$PREFIX" "$RAD_EXPORT_STAGE_DIR"
fi

(cd "$OUT_DIR" && sha256sum "${BUNDLE_NAME}.tar.zst" > "${BUNDLE_NAME}.tar.zst.sha256")
printf 'package_linux_tarball: built %s (%s bytes)\n' "$OUT_TAR" "$(wc -c < "$OUT_TAR" | tr -d ' ')"
