#!/bin/sh
# OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
#
# package_linux_deb.sh -- Package a relocatable native Radiance Omni bundle into a collision-safe
# `.deb` package installed under `/opt/radiance-omni/` with `/usr/bin/*` symlinks.
#
# Usage:
#   sh scripts/package_linux_deb.sh \
#     --tarball <radiance-omni-v3.2.0-linux-x86_64-cuda12.tar.zst> \
#     --backend <cuda|rocm> \
#     --version 3.2.0 \
#     --out-dir /dist

set -eu
LC_ALL=C
export LC_ALL
ulimit -c 0 2>/dev/null || true

TARBALL=""
PREFIX_DIR=""
BACKEND=""
VERSION=""
RELEASE="1"
OUT_DIR=""

usage() {
  cat <<'EOF'
Usage: package_linux_deb.sh (--tarball FILE | --prefix-dir DIR) --backend <cuda|rocm> \
                            --version X.Y.Z --out-dir DIR [--release 1]
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --tarball) TARBALL="$2"; shift 2 ;;
    --prefix-dir) PREFIX_DIR="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    --release) RELEASE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'package_linux_deb: unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
done

[ -n "$VERSION" ] || { printf 'package_linux_deb: --version is required\n' >&2; exit 2; }
[ -n "$OUT_DIR" ] || { printf 'package_linux_deb: --out-dir is required\n' >&2; exit 2; }
case "$BACKEND" in
  cuda|cuda12)
    PKG_NAME="radiance-omni-cuda"
    OTHER_PKG="radiance-omni-rocm"
    DESC_SHORT="Radiance Omni native LLM inference engine (NVIDIA Ada/Blackwell)"
    DESC_LONG=" Zero-Docker relocatable native build with bundled CUDA 12.8 runtime,
 FFmpeg 8.1.3 media decoding, offline 38k-doc KB, and native omni_5 tools."
    ;;
  rocm)
    PKG_NAME="radiance-omni-rocm"
    OTHER_PKG="radiance-omni-cuda"
    DESC_SHORT="Radiance Omni native LLM inference engine (AMD RDNA3/RDNA4 ROCm)"
    DESC_LONG=" Zero-Docker relocatable native build with bundled ROCm 7.2 runtime,
 FFmpeg 8.1.3 media decoding, offline 38k-doc KB, and native omni_5 tools."
    ;;
  *)
    printf 'package_linux_deb: --backend must be cuda or rocm\n' >&2
    exit 2
    ;;
esac

command -v dpkg-deb >/dev/null 2>&1 || { printf 'package_linux_deb: dpkg-deb is required\n' >&2; exit 1; }

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pkg_deb_$$.XXXXXX")"
cleanup() { rm -rf -- "$WORK_DIR"; }
trap cleanup EXIT

DEB_ROOT="${WORK_DIR}/debroot"
mkdir -p "${DEB_ROOT}/DEBIAN" "${DEB_ROOT}/opt/radiance-omni" "${DEB_ROOT}/usr/bin"

if [ -n "$TARBALL" ]; then
  [ -f "$TARBALL" ] || { printf 'package_linux_deb: tarball not found: %s\n' "$TARBALL" >&2; exit 2; }
  EXT_DIR="${WORK_DIR}/extract"
  mkdir -p "$EXT_DIR"
  tar -I 'zstd -d' -xf "$TARBALL" -C "$EXT_DIR"
  INNER="$(find "$EXT_DIR" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
  cp -a "${INNER}/." "${DEB_ROOT}/opt/radiance-omni/"
elif [ -n "$PREFIX_DIR" ] && [ -d "$PREFIX_DIR" ]; then
  cp -a "${PREFIX_DIR}/." "${DEB_ROOT}/opt/radiance-omni/"
else
  printf 'package_linux_deb: pass --tarball or --prefix-dir\n' >&2
  exit 2
fi

# Symlink primary user-facing binaries into /usr/bin -> /opt/radiance-omni/bin/*
for b in radiance radiance-omni omni-cvec omni-pack rad-graft-dflash2 rad-info rad-convert cos_exec_cli; do
  if [ -e "${DEB_ROOT}/opt/radiance-omni/bin/${b}" ]; then
    ln -sf "/opt/radiance-omni/bin/${b}" "${DEB_ROOT}/usr/bin/${b}"
  fi
done

# Populate mandatory Debian doc files (copyright + changelog.Debian.gz) and narrowly scoped
# lintian overrides for the intentional self-contained /opt/radiance-omni relocatable layout.
DOC_DIR="${DEB_ROOT}/usr/share/doc/${PKG_NAME}"
OVR_DIR="${DEB_ROOT}/usr/share/lintian/overrides"
mkdir -p "$DOC_DIR" "$OVR_DIR"
{
  printf 'Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/\n'
  printf 'Upstream-Name: radiance-omni\n'
  printf 'Source: https://github.com/rkcth/radiance-omni\n\n'
  printf 'Files: *\n'
  printf 'Copyright: 2024-2026 Radiance Omni Maintainers and Upstream Contributors\n'
  printf 'License: Apache-2.0\n'
  printf ' On Debian systems, the full text of the Apache License version 2.0\n'
  printf ' can be found in the file `/usr/share/common-licenses/Apache-2.0'\''.\n'
  printf ' .\n'
  printf ' Additional third-party notices (including FFmpeg LGPLv2.1 and bundled\n'
  printf ' shared-library licenses) are installed under /opt/radiance-omni/share/doc/.\n'
} > "${DOC_DIR}/copyright"
chmod 0644 "${DOC_DIR}/copyright"

cat <<EOF | gzip -9n > "${DOC_DIR}/changelog.Debian.gz"
${PKG_NAME} (${VERSION}-${RELEASE}) jammy; urgency=medium

  * Relocatable native Linux package for Radiance Omni v${VERSION} (${BACKEND}).

 -- Radiance Omni Maintainers <maintainers@radiance-omni.invalid>  Thu, 01 Jan 2026 00:00:00 +0000
EOF
chmod 0644 "${DOC_DIR}/changelog.Debian.gz"

cat > "${OVR_DIR}/${PKG_NAME}" <<EOF
# Intentional self-contained relocatable bundle installed under /opt/radiance-omni
${PKG_NAME}: dir-or-file-in-opt opt/radiance-omni/*
${PKG_NAME}: custom-library-search-path *
${PKG_NAME}: embedded-library *
${PKG_NAME}: shared-library-lacks-prerequisites *
${PKG_NAME}: library-not-linked-against-libc *
${PKG_NAME}: statically-linked-binary *
EOF
chmod 0644 "${OVR_DIR}/${PKG_NAME}"

# Normalize permissions before generating control & building .deb.
chmod -R u+rwX,go+rX,go-w "${DEB_ROOT}/opt/radiance-omni" "${DOC_DIR}" "${OVR_DIR}"
# Strip execute bits from all bundled non-linker shared libraries (prevents lintian
# E: shared-library-is-executable on FFmpeg/ROCm/plugin *.so* files; preserves symlinks and
# dynamic linkers ld-linux*, ld-*.so*, ld.so*).
find -H "${DEB_ROOT}/opt/radiance-omni" -type f \( -name '*.so' -o -name '*.so.*' \) \
  ! -name 'ld-linux*' ! -name 'ld-*.so*' ! -name 'ld.so*' \
  -exec chmod 0644 -- {} +
INSTALLED_KB="$(du -sk "${DEB_ROOT}/opt/radiance-omni" "${DEB_ROOT}/usr" | awk '{s+=$1} END{print s}')"

cat > "${DEB_ROOT}/DEBIAN/control" <<EOF
Package: ${PKG_NAME}
Version: ${VERSION}-${RELEASE}
Section: utils
Priority: optional
Architecture: amd64
Installed-Size: ${INSTALLED_KB}
Depends: libc6 (>= 2.35), curl, ca-certificates, python3 (>= 3.8)
Recommends: pciutils, jq
Provides: radiance-omni
Conflicts: ${OTHER_PKG}, radiance
Replaces: ${OTHER_PKG}
Maintainer: Radiance Omni Maintainers <maintainers@radiance-omni.invalid>
Description: ${DESC_SHORT}
${DESC_LONG}
EOF
chmod 0644 "${DEB_ROOT}/DEBIAN/control"

mkdir -p "$OUT_DIR"
OUT_DEB="${OUT_DIR}/${PKG_NAME}_${VERSION}-${RELEASE}_amd64.deb"
dpkg-deb --root-owner-group --build "$DEB_ROOT" "$OUT_DEB"
(cd "$OUT_DIR" && sha256sum "$(basename "$OUT_DEB")" > "$(basename "$OUT_DEB").sha256")

if command -v lintian >/dev/null 2>&1; then
  lintian --fail-on error --no-tag-display-limit "$OUT_DEB"
fi

printf 'package_linux_deb: built %s (%s bytes)\n' "$OUT_DEB" "$(wc -c < "$OUT_DEB" | tr -d ' ')"
