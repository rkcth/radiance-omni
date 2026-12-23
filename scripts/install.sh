#!/bin/sh
# OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
#
# Thin POSIX wrapper delegating to the root install.sh so both
# `sh scripts/install.sh` and `curl .../scripts/install.sh | sh` work identically.

set -eu

SCRIPT_DIR=""
case "${0:-}" in
  *install.sh)
    if [ -f "$0" ]; then
      SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
    fi
    ;;
esac

if [ -n "$SCRIPT_DIR" ] && [ -f "${SCRIPT_DIR}/../install.sh" ]; then
  exec sh "${SCRIPT_DIR}/../install.sh" "$@"
fi

REPO="${RADIANCE_OMNI_REPO:-rkcth/radiance-omni}"
VERSION="${RADIANCE_OMNI_VERSION:-main}"
case "$REPO" in
  */*) ;;
  *)
    printf 'scripts/install.sh: invalid RADIANCE_OMNI_REPO: %s\n' "$REPO" >&2
    exit 1
    ;;
esac
case "$REPO" in
  /*|*..*|*[!A-Za-z0-9._/-]*)
    printf 'scripts/install.sh: unsafe RADIANCE_OMNI_REPO: %s\n' "$REPO" >&2
    exit 1
    ;;
esac
case "$VERSION" in
  /*|*..*|*[!A-Za-z0-9._/-]*)
    printf 'scripts/install.sh: unsafe RADIANCE_OMNI_VERSION: %s\n' "$VERSION" >&2
    exit 1
    ;;
esac

TMP_INST="$(mktemp "${TMPDIR:-/tmp}/radiance-omni-root-install.XXXXXX")"
cleanup() {
  rm -f -- "$TMP_INST"
}
trap cleanup EXIT
trap 'cleanup; trap - INT; kill -INT $$' INT
trap 'cleanup; trap - TERM; kill -TERM $$' TERM
curl -fsSL --proto '=https' --proto-redir '=https' --tlsv1.2 --connect-timeout 15 --max-time 60 \
  -o "$TMP_INST" -- "https://raw.githubusercontent.com/${REPO}/${VERSION}/install.sh"
sh "$TMP_INST" "$@"
