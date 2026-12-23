#!/bin/sh
# OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
#
# Zero-friction Linux installer for the `radiance-omni` CLI.
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh -s -- --version v3.1.1
#   sh install.sh --from-dir /path/to/checkout
#   sh install.sh --uninstall
#
# Installs `~/.local/bin/radiance-omni` (configurable via RADIANCE_OMNI_BIN_DIR or --bin-dir)
# with zero sudo and never modifies system files behind your back.

set -eu

REPO="${RADIANCE_OMNI_REPO:-rkcth/radiance-omni}"
VERSION="${RADIANCE_OMNI_VERSION:-main}"
BIN_DIR="${RADIANCE_OMNI_BIN_DIR:-}"
FROM_DIR=""
UNINSTALL=0
RUN_DOCTOR=1

usage() {
  cat <<'EOF'
Radiance Omni Linux CLI Installer

Usage:
  install.sh [options]

Options:
  --version <ref>     Git tag, branch, or commit ref to install from (default: main)
  --bin-dir <dir>     Destination bin directory (default: ~/.local/bin or $RADIANCE_OMNI_BIN_DIR)
  --from-dir <path>   Install offline from a local checkout/directory (testing & air-gapped use)
  --uninstall         Remove the installed radiance-omni CLI and cached manifest (keeps models)
  --no-doctor         Skip the post-install `radiance-omni doctor --brief` check
  -h, --help          Show this help message
EOF
}

say() {
  printf '%s\n' "$*"
}

err() {
  printf 'radiance-omni install: error: %s\n' "$*" >&2
}

validate_ref() {
  ref="$1"
  if [ -z "$ref" ]; then
    err "--version cannot be empty"
    exit 1
  fi
  case "$ref" in
    /*|*..*|*[!A-Za-z0-9._/-]*)
      err "unsafe --version ref: $ref"
      exit 1
      ;;
  esac
}

validate_repo() {
  r="$1"
  case "$r" in
    */*)
      ;;
    *)
      err "invalid RADIANCE_OMNI_REPO (expected owner/repo): $r"
      exit 1
      ;;
  esac
  case "$r" in
    /*|*..*|*[!A-Za-z0-9._/-]*)
      err "unsafe RADIANCE_OMNI_REPO: $r"
      exit 1
      ;;
  esac
}

normalize_dir() {
  d="$1"
  case "$d" in
    "~"|"~/"*)
      if [ -z "${HOME:-}" ]; then
        err "HOME is not set; pass an explicit absolute --bin-dir"
        exit 1
      fi
      if [ "$d" = "~" ]; then
        d="$HOME"
      else
        d="${HOME}/${d#\~/}"
      fi
      ;;
  esac
  while [ "$d" != "/" ]; do
    case "$d" in
      */) d="${d%/}" ;;
      *) break ;;
    esac
  done
  printf '%s' "$d"
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || { err "--version requires a value"; exit 1; }
      [ -n "$2" ] || { err "--version cannot be empty"; exit 1; }
      VERSION="$2"
      shift 2
      ;;
    --version=*)
      VERSION="${1#--version=}"
      [ -n "$VERSION" ] || { err "--version cannot be empty"; exit 1; }
      shift
      ;;
    --bin-dir)
      [ "$#" -ge 2 ] || { err "--bin-dir requires a value"; exit 1; }
      [ -n "$2" ] || { err "--bin-dir cannot be empty"; exit 1; }
      BIN_DIR="$2"
      shift 2
      ;;
    --bin-dir=*)
      BIN_DIR="${1#--bin-dir=}"
      [ -n "$BIN_DIR" ] || { err "--bin-dir cannot be empty"; exit 1; }
      shift
      ;;
    --from-dir)
      [ "$#" -ge 2 ] || { err "--from-dir requires a value"; exit 1; }
      [ -n "$2" ] || { err "--from-dir cannot be empty"; exit 1; }
      FROM_DIR="$2"
      shift 2
      ;;
    --from-dir=*)
      FROM_DIR="${1#--from-dir=}"
      [ -n "$FROM_DIR" ] || { err "--from-dir cannot be empty"; exit 1; }
      shift
      ;;
    --uninstall)
      UNINSTALL=1
      shift
      ;;
    --no-doctor)
      RUN_DOCTOR=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      err "unknown option: $1"
      usage >&2
      exit 1
      ;;
  esac
done

if [ -z "$BIN_DIR" ]; then
  if [ -z "${HOME:-}" ]; then
    err "HOME is unset and neither --bin-dir nor RADIANCE_OMNI_BIN_DIR was provided"
    exit 1
  fi
  BIN_DIR="${HOME}/.local/bin"
fi
BIN_DIR="$(normalize_dir "$BIN_DIR")"

if [ -n "${XDG_CACHE_HOME:-}" ]; then
  CACHE_BASE="$(normalize_dir "${XDG_CACHE_HOME}")/radiance-omni"
elif [ -n "${HOME:-}" ]; then
  CACHE_BASE="$(normalize_dir "${HOME}")/.cache/radiance-omni"
else
  CACHE_BASE="${TMPDIR:-/tmp}/radiance-omni-cache-$(id -u)"
fi

TARGET_BIN="${BIN_DIR}/radiance-omni"
MANIFEST_CACHE="${CACHE_BASE}/omni_manifest.json"

if [ "$UNINSTALL" -eq 1 ]; then
  removed=0
  if [ -e "$TARGET_BIN" ] || [ -L "$TARGET_BIN" ]; then
    rm -f -- "$TARGET_BIN"
    say "Removed ${TARGET_BIN}"
    removed=1
  fi
  if [ -f "$MANIFEST_CACHE" ]; then
    rm -f -- "$MANIFEST_CACHE"
    say "Removed cached manifest ${MANIFEST_CACHE}"
    removed=1
  fi
  if [ "$removed" -eq 0 ]; then
    say "Nothing to uninstall in ${BIN_DIR}."
  else
    say "Uninstall complete. Downloaded .omni models in ${CACHE_BASE}/models were preserved."
  fi
  exit 0
fi

# Verify Python 3 is available (radiance-omni CLI uses pure Python 3 stdlib, zero pip deps).
if ! command -v python3 >/dev/null 2>&1; then
  err "python3 is required to run radiance-omni (uses Python 3 stdlib only, zero pip packages)."
  err "Install python3 using your distro package manager (e.g. 'sudo apt install -y python3') and re-run."
  exit 1
fi

mkdir -p -- "$BIN_DIR"
mkdir -p -- "$CACHE_BASE"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/radiance-omni-install.XXXXXX")"
STAGE_CLI=""
STAGE_MANIFEST=""
cleanup() {
  rm -rf -- "$TMP_DIR"
  if [ -n "$STAGE_CLI" ]; then
    rm -f -- "$STAGE_CLI"
  fi
  if [ -n "$STAGE_MANIFEST" ]; then
    rm -f -- "$STAGE_MANIFEST"
  fi
}
trap cleanup EXIT
trap 'cleanup; trap - INT; kill -INT $$' INT
trap 'cleanup; trap - TERM; kill -TERM $$' TERM

TMP_CLI="${TMP_DIR}/radiance-omni"
TMP_MANIFEST="${TMP_DIR}/omni_manifest.json"

if [ -n "$FROM_DIR" ]; then
  if [ -f "${FROM_DIR}/scripts/radiance-omni" ]; then
    SRC_CLI="${FROM_DIR}/scripts/radiance-omni"
  elif [ -f "${FROM_DIR}/radiance-omni" ]; then
    SRC_CLI="${FROM_DIR}/radiance-omni"
  else
    err "could not find scripts/radiance-omni or radiance-omni in ${FROM_DIR}"
    exit 1
  fi
  cp -- "$SRC_CLI" "$TMP_CLI"
  if [ -f "${FROM_DIR}/docs/omni_manifest.json" ]; then
    cp -- "${FROM_DIR}/docs/omni_manifest.json" "$TMP_MANIFEST"
  elif [ -f "${FROM_DIR}/omni_manifest.json" ]; then
    cp -- "${FROM_DIR}/omni_manifest.json" "$TMP_MANIFEST"
  fi
  say "Installing radiance-omni from local directory: ${FROM_DIR}"
else
  validate_repo "$REPO"
  validate_ref "$VERSION"
  if ! command -v curl >/dev/null 2>&1; then
    err "curl is required for online installation (install curl or use --from-dir)."
    exit 1
  fi
  RAW_BASE="https://raw.githubusercontent.com/${REPO}/${VERSION}"
  CLI_URL="${RAW_BASE}/scripts/radiance-omni"
  MANIFEST_URL="${RAW_BASE}/docs/omni_manifest.json"

  say "Downloading radiance-omni (${VERSION}) from ${CLI_URL} ..."
  if ! curl -fsSL --proto '=https' --proto-redir '=https' --tlsv1.2 --connect-timeout 15 --max-time 60 -o "$TMP_CLI" -- "$CLI_URL"; then
    err "failed to download ${CLI_URL}"
    exit 1
  fi

  # Best-effort cache of omni_manifest.json (CLI also has an embedded manifest).
  curl -fsSL --proto '=https' --proto-redir '=https' --tlsv1.2 --connect-timeout 10 --max-time 30 -o "$TMP_MANIFEST" -- "$MANIFEST_URL" 2>/dev/null || rm -f -- "$TMP_MANIFEST"
fi

# Verify downloaded CLI is non-empty, starts with a python3 shebang, and compiles cleanly.
if [ ! -s "$TMP_CLI" ]; then
  err "downloaded radiance-omni CLI is empty"
  exit 1
fi

FIRST_LINE="$(head -n 1 -- "$TMP_CLI" || true)"
case "$FIRST_LINE" in
  '#!'*python3*)
    ;;
  *)
    err "downloaded file does not look like a valid Python 3 CLI script"
    exit 1
    ;;
esac

if [ -n "${RADIANCE_OMNI_CLI_SHA256:-}" ]; then
  if ! command -v sha256sum >/dev/null 2>&1; then
    err "RADIANCE_OMNI_CLI_SHA256 is set but sha256sum is not installed"
    exit 1
  fi
  EXPECTED_SHA="$(printf '%s' "$RADIANCE_OMNI_CLI_SHA256" | tr '[:upper:]' '[:lower:]')"
  ACTUAL_SHA="$(sha256sum -- "$TMP_CLI" | awk '{print $1}' | tr '[:upper:]' '[:lower:]')"
  if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
    err "SHA-256 mismatch: expected ${EXPECTED_SHA}, got ${ACTUAL_SHA}"
    exit 1
  fi
fi

if ! python3 -c 'import py_compile, sys; py_compile.compile(sys.argv[1], doraise=True)' "$TMP_CLI" 2>/dev/null; then
  err "syntax verification failed for downloaded radiance-omni CLI"
  exit 1
fi

STAGE_CLI="$(mktemp "${BIN_DIR}/.radiance-omni.tmp.XXXXXX")"
cp -- "$TMP_CLI" "$STAGE_CLI"
chmod 0755 -- "$STAGE_CLI"
mv -f -- "$STAGE_CLI" "$TARGET_BIN"
STAGE_CLI=""

if [ -s "$TMP_MANIFEST" ]; then
  if python3 -c 'import json, sys; d = json.load(open(sys.argv[1], encoding="utf-8")); assert isinstance(d, dict) and type(d.get("schema_version")) is int and d.get("schema_version") == 1' "$TMP_MANIFEST" 2>/dev/null; then
    STAGE_MANIFEST="$(mktemp "${CACHE_BASE}/.omni_manifest.tmp.XXXXXX")"
    cp -- "$TMP_MANIFEST" "$STAGE_MANIFEST"
    mv -f -- "$STAGE_MANIFEST" "$MANIFEST_CACHE"
    STAGE_MANIFEST=""
  fi
fi

say "Installed radiance-omni to ${TARGET_BIN}"

# Print a clean PATH snippet only if BIN_DIR is not already on PATH.
case ":${PATH:-}:" in
  *":${BIN_DIR}:"*)
    ;;
  *)
    say ""
    say "Note: ${BIN_DIR} is not currently on your PATH. Add it to your shell profile:"
    say "  export PATH=\"${BIN_DIR}:\$PATH\""
    say ""
    say "Or run once for your current shell:"
    say "  export PATH=\"${BIN_DIR}:\$PATH\" && radiance-omni list"
    ;;
esac

if [ "$RUN_DOCTOR" -eq 1 ]; then
  say ""
  "$TARGET_BIN" doctor --brief || true
fi

say ""
say "Next steps:"
say "  radiance-omni doctor         # full hardware & Docker readiness report"
say "  radiance-omni list           # browse available .omni models & VRAM tiers"
say "  radiance-omni run qwen3.8-27b --dry-run"
