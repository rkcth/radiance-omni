#!/bin/sh
# OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
#
# Zero-friction Linux installer for Radiance Omni (CLI + optional zero-Docker native tarball).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh -s -- --native --version v3.4.0
#   sh install.sh --tarball /path/to/radiance-omni-v3.4.0-linux-x86_64-cuda12.tar.zst --sha256 <hex>
#   sh install.sh --rollback
#   sh install.sh --from-dir /path/to/checkout
#   sh install.sh --uninstall
#
# Installs `~/.local/bin/radiance-omni` (and native bundle into `~/.local/share/radiance-omni/`
# with atomic `current` symlink swap) with zero sudo and never modifies system files.

set -eu
ulimit -c 0 2>/dev/null || true

REPO="${RADIANCE_OMNI_REPO:-rkcth/radiance-omni}"
VERSION="${RADIANCE_OMNI_VERSION:-main}"
BIN_DIR="${RADIANCE_OMNI_BIN_DIR:-}"
DATA_DIR="${RADIANCE_OMNI_DATA_DIR:-}"
FROM_DIR=""
TARBALL_SRC=""
TARBALL_SHA256="${RADIANCE_OMNI_TARBALL_SHA256:-}"
BACKEND="auto"
NATIVE_MODE=0
ALLOW_UNVERIFIED=0
PURGE_DATA_DIR=0
ROLLBACK=0
STAGE_ONLY=0
ACTIVATE_STAGED=0
FORCE=0
UNINSTALL=0
RUN_DOCTOR=1
MANAGED_BINS="radiance radiance-omni omni-cvec omni-pack rad-graft-dflash2 rad-info rad-convert cos_exec_cli"

usage() {
  cat <<'EOF'
Radiance Omni Linux Installer (CLI + Zero-Docker Native Bundle)

Usage:
  install.sh [options]

Options:
  --native                Install relocatable zero-Docker native `.tar.zst` bundle from GitHub Release
  --tarball <path|url>    Install a specific native `.tar.zst` tarball (local file or HTTPS URL)
  --sha256 <64-hex>       Expected SHA-256 for --tarball (required for remote HTTPS --tarball)
  --allow-unverified      Allow installing a remote HTTPS --tarball without --sha256 (unsafe)
  --backend <kind>        Native backend: auto, cuda12, rocm (default: auto)
  --version <ref>         Git tag, branch, or commit ref (default: main)
  --bin-dir <dir>         Destination bin directory (default: ~/.local/bin or $RADIANCE_OMNI_BIN_DIR)
  --data-dir <dir>        Native install root (default: ~/.local/share/radiance-omni)
  --from-dir <path>       Install CLI offline from a local checkout/directory
  --stage                 Stage verified native tarball into `releases/<ver>` + `current.next` without swapping `current`
  --activate-staged       Atomically promote staged `current.next` -> `current` (recording `previous` for rollback)
  --rollback              Atomically roll back native `current` symlink to `previous`
  --force                 Allow overwriting non-managed user binaries in --bin-dir
  --uninstall             Remove managed binaries/symlinks and cached manifest (keeps models)
  --purge-data-dir        With --uninstall, also remove an unmarked --data-dir
  --no-doctor             Skip the post-install `radiance-omni doctor --brief` check
  -h, --help              Show this help message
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
    */*) ;;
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
        err "HOME is not set; pass an explicit absolute directory"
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

check_host_glibc() {
  if command -v ldd >/dev/null 2>&1; then
    GLIBC_VER="$(ldd --version 2>/dev/null | head -n 1 | grep -oE '[0-9]+\.[0-9]+$' || true)"
    if [ -n "$GLIBC_VER" ]; then
      HIGHER="$(printf '2.35\n%s\n' "$GLIBC_VER" | sort -V | tail -n 1)"
      if [ "$HIGHER" != "$GLIBC_VER" ]; then
        err "native Linux bundle requires glibc >= 2.35 (detected glibc ${GLIBC_VER}). Use Docker mode instead."
        exit 1
      fi
    fi
  fi
}

detect_native_backend() {
  if [ "$BACKEND" != "auto" ]; then
    case "$BACKEND" in
      cuda|cuda12) printf 'cuda12' ;;
      rocm|amd)    printf 'rocm' ;;
      *) err "unsupported --backend: $BACKEND (expected auto, cuda12, or rocm)"; exit 1 ;;
    esac
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    printf 'cuda12'
    return
  fi
  if [ -e /dev/kfd ]; then
    printf 'rocm'
    return
  fi
  err "could not auto-detect NVIDIA or AMD GPU for --native; pass --backend cuda12 or --backend rocm"
  exit 1
}

validate_sha256_hex() {
  h="$1"
  case "$h" in
    *[!0-9A-Fa-f]*|"")
      err "invalid --sha256 value (must be 64 hex characters): $h"
      exit 1
      ;;
  esac
  if [ "${#h}" -ne 64 ]; then
    err "invalid --sha256 length (expected 64 hex characters, got ${#h})"
    exit 1
  fi
}

validate_install_ver_name() {
  v="$1"
  case "$v" in
    ""|"."|".."|"current"|"previous"|"current.next"|"releases"|*/*|*[!A-Za-z0-9._-]*)
      err "unsafe or reserved bundle version name: '${v}'"
      exit 1
      ;;
    [A-Za-z0-9]*) ;;
    *)
      err "bundle version name must start with alphanumeric character: '${v}'"
      exit 1
      ;;
  esac
}

is_safe_managed_rel_gen() {
  g="$1"
  case "$g" in
    releases/*)
      sub="${g#releases/}"
      case "$sub" in
        ""|"."|".."|"current"|"previous"|"current.next"|"releases"|*/*|*[!A-Za-z0-9._-]*) return 1 ;;
        [A-Za-z0-9]*) return 0 ;;
        *) return 1 ;;
      esac
      ;;
    ""|"."|".."|"current"|"previous"|"current.next"|"releases"|*/*|*[!A-Za-z0-9._-]*)
      return 1
      ;;
    [A-Za-z0-9]*)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

verify_safe_data_subpath() {
  rel="$1"
  is_safe_managed_rel_gen "$rel" || return 1
  case "$rel" in
    releases/*)
      [ ! -L "${DATA_DIR}/releases" ] || return 1
      ;;
  esac
  cand="${DATA_DIR}/${rel}"
  [ ! -L "$cand" ] && [ -d "$cand" ] || return 1
  base_real="$(cd -- "$DATA_DIR" 2>/dev/null && pwd -P)" || return 1
  cand_real="$(cd -- "$cand" 2>/dev/null && pwd -P)" || return 1
  case "$cand_real" in
    "${base_real}/"*) return 0 ;;
    *) return 1 ;;
  esac
}

verify_extracted_bundle_tree() {
  inner="$1"
  inner_real="$(cd -- "$inner" 2>/dev/null && pwd -P)" || return 1
  # Reject symlinked bin/ directory
  if [ -L "${inner}/bin" ]; then
    err "refusing symlinked bin/ directory in tarball"
    return 1
  fi
  # Reject any special device or FIFO node inside the extracted bundle
  bad_node="$(find "$inner" \( -type b -o -type c -o -type p \) -print -quit 2>/dev/null || true)"
  if [ -n "$bad_node" ]; then
    err "refusing special device/FIFO node in tarball: ${bad_node}"
    return 1
  fi
  # Every managed entrypoint must be a regular non-symlink file
  for b in $MANAGED_BINS; do
    bp="${inner}/bin/${b}"
    if [ -L "$bp" ]; then
      err "refusing symlinked managed binary in tarball: bin/${b}"
      return 1
    fi
  done
  # Every symlink inside the bundle must stay strictly within $inner (zero globbing / word-splitting!)
  if ! find "$inner" -type l -exec sh -c '
    inner_real="$1"
    shift
    for sym in "$@"; do
      sym_parent="$(dirname -- "$sym")"
      sym_target="$(readlink -- "$sym" 2>/dev/null || true)"
      case "$sym_target" in
        /*|"")
          printf "radiance-omni install: error: refusing escaping symlink in tarball: %s -> %s\n" "$sym" "$sym_target" >&2
          exit 1
          ;;
      esac
      resolved="$(readlink -m -- "${sym_parent}/${sym_target}" 2>/dev/null || true)"
      case "$resolved" in
        "${inner_real}"|"${inner_real}/"*) ;;
        *)
          printf "radiance-omni install: error: refusing escaping symlink in tarball: %s -> %s\n" "$sym" "$sym_target" >&2
          exit 1
          ;;
      esac
    done
  ' sh "$inner_real" {} +; then
    return 1
  fi
  return 0
}

is_managed_bin_target() {
  bname="$1"
  dst="$2"
  if [ -L "$dst" ]; then
    link_target="$(readlink "$dst" 2>/dev/null || true)"
    case "$link_target" in
      "${DATA_DIR}/"*) return 0 ;;
      *) return 1 ;;
    esac
  elif [ -f "$dst" ] && [ "$bname" = "radiance-omni" ]; then
    # Recognize prior standalone CLI installs of radiance-omni as installer-managed.
    if head -n 15 -- "$dst" 2>/dev/null | grep -q "OMNI-ONLY"; then
      return 0
    fi
    return 1
  elif [ -e "$dst" ]; then
    return 1
  fi
  return 0
}

preflight_link_bins() {
  stage_root="$1"
  for b in $MANAGED_BINS; do
    [ -x "${stage_root}/bin/${b}" ] || continue
    dst="${BIN_DIR}/${b}"
    if [ -L "$dst" ] || [ -e "$dst" ]; then
      if ! is_managed_bin_target "$b" "$dst"; then
        if [ "$FORCE" -ne 1 ]; then
          err "refusing to overwrite existing non-managed file/symlink ${dst} (pass --force to override)"
          exit 1
        fi
      fi
    fi
  done
}

safe_link_bin() {
  bname="$1"
  src="$2"
  dst="$3"
  if [ -L "$dst" ] || [ -e "$dst" ]; then
    if ! is_managed_bin_target "$bname" "$dst" && [ "$FORCE" -ne 1 ]; then
      err "refusing to clobber existing user binary ${dst} (pass --force to override)"
      exit 1
    fi
  fi
  tmp_link="${dst}.tmp.$$"
  rm -f -- "$tmp_link"
  ln -s "$src" "$tmp_link"
  mv -Tf -- "$tmp_link" "$dst"
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --native)
      NATIVE_MODE=1
      shift
      ;;
    --tarball)
      [ "$#" -ge 2 ] || { err "--tarball requires a value"; exit 1; }
      TARBALL_SRC="$2"
      NATIVE_MODE=1
      shift 2
      ;;
    --tarball=*)
      TARBALL_SRC="${1#--tarball=}"
      NATIVE_MODE=1
      shift
      ;;
    --sha256)
      [ "$#" -ge 2 ] || { err "--sha256 requires a value"; exit 1; }
      TARBALL_SHA256="$2"
      shift 2
      ;;
    --sha256=*)
      TARBALL_SHA256="${1#--sha256=}"
      shift
      ;;
    --backend)
      [ "$#" -ge 2 ] || { err "--backend requires a value"; exit 1; }
      BACKEND="$2"
      shift 2
      ;;
    --backend=*)
      BACKEND="${1#--backend=}"
      shift
      ;;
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
    --data-dir)
      [ "$#" -ge 2 ] || { err "--data-dir requires a value"; exit 1; }
      [ -n "$2" ] || { err "--data-dir cannot be empty"; exit 1; }
      DATA_DIR="$2"
      shift 2
      ;;
    --data-dir=*)
      DATA_DIR="${1#--data-dir=}"
      [ -n "$DATA_DIR" ] || { err "--data-dir cannot be empty"; exit 1; }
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
    --allow-unverified)
      ALLOW_UNVERIFIED=1
      shift
      ;;
    --purge-data-dir)
      PURGE_DATA_DIR=1
      shift
      ;;
    --stage)
      STAGE_ONLY=1
      NATIVE_MODE=1
      shift
      ;;
    --activate-staged)
      ACTIVATE_STAGED=1
      shift
      ;;
    --rollback)
      ROLLBACK=1
      shift
      ;;
    --force)
      FORCE=1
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

ACTION_COUNT=$((STAGE_ONLY + ACTIVATE_STAGED + ROLLBACK + UNINSTALL))
if [ "$ACTION_COUNT" -gt 1 ]; then
  err "options --stage, --activate-staged, --rollback, and --uninstall are mutually exclusive"
  exit 1
fi

if [ -z "$BIN_DIR" ]; then
  if [ -z "${HOME:-}" ]; then
    err "HOME is unset and neither --bin-dir nor RADIANCE_OMNI_BIN_DIR was provided"
    exit 1
  fi
  BIN_DIR="${HOME}/.local/bin"
fi
BIN_DIR="$(normalize_dir "$BIN_DIR")"

if [ -z "$DATA_DIR" ]; then
  if [ -n "${XDG_DATA_HOME:-}" ]; then
    DATA_DIR="$(normalize_dir "${XDG_DATA_HOME}")/radiance-omni"
  elif [ -n "${HOME:-}" ]; then
    OPT_LOCAL="$(normalize_dir "${HOME}")/.local/opt/radiance-omni"
    XDG_LOCAL="$(normalize_dir "${HOME}")/.local/share/radiance-omni"
    if [ -d "$OPT_LOCAL" ] && [ ! -d "$XDG_LOCAL" ]; then
      DATA_DIR="$OPT_LOCAL"
    else
      DATA_DIR="$XDG_LOCAL"
    fi
  else
    DATA_DIR="${TMPDIR:-/tmp}/radiance-omni-data-$(id -u)"
  fi
else
  DATA_DIR="$(normalize_dir "$DATA_DIR")"
fi

if [ -n "${XDG_CACHE_HOME:-}" ]; then
  CACHE_BASE="$(normalize_dir "${XDG_CACHE_HOME}")/radiance-omni"
elif [ -n "${HOME:-}" ]; then
  CACHE_BASE="$(normalize_dir "${HOME}")/.cache/radiance-omni"
else
  CACHE_BASE="${TMPDIR:-/tmp}/radiance-omni-cache-$(id -u)"
fi

TARGET_BIN="${BIN_DIR}/radiance-omni"
MANIFEST_CACHE="${CACHE_BASE}/omni_manifest.json"
MANIFEST_V2_CACHE="${CACHE_BASE}/manifest.json"
UPDATE_STATE_CACHE="${CACHE_BASE}/update_state.json"

# ------------------------------------------------------------------ --activate-staged
if [ "$ACTIVATE_STAGED" -eq 1 ]; then
  if [ ! -L "${DATA_DIR}/current.next" ]; then
    err "no staged native update found at ${DATA_DIR}/current.next"
    exit 1
  fi
  NEXT_TARGET="$(readlink "${DATA_DIR}/current.next")"
  if ! verify_safe_data_subpath "$NEXT_TARGET"; then
    err "unsafe or escaping staged symlink target: '${NEXT_TARGET}'"
    exit 1
  fi
  if [ -L "${DATA_DIR}/${NEXT_TARGET}/bin" ] || [ -L "${DATA_DIR}/${NEXT_TARGET}/bin/radiance" ] || [ ! -f "${DATA_DIR}/${NEXT_TARGET}/bin/radiance" ] || [ ! -x "${DATA_DIR}/${NEXT_TARGET}/bin/radiance" ]; then
    err "staged target '${NEXT_TARGET}' does not contain regular executable bin/radiance"
    exit 1
  fi
  mkdir -p -- "$BIN_DIR"
  preflight_link_bins "${DATA_DIR}/${NEXT_TARGET}"
  OLD_CURRENT=""
  if [ -L "${DATA_DIR}/current" ]; then
    OLD_CURRENT="$(readlink "${DATA_DIR}/current" || true)"
  fi
  if [ -n "$OLD_CURRENT" ] && [ "$OLD_CURRENT" != "$NEXT_TARGET" ] && verify_safe_data_subpath "$OLD_CURRENT"; then
    TMP_PREV="${DATA_DIR}/.previous.tmp.$$"
    rm -f -- "$TMP_PREV"
    ln -s "$OLD_CURRENT" "$TMP_PREV"
    mv -Tf -- "$TMP_PREV" "${DATA_DIR}/previous"
  fi
  TMP_CUR="${DATA_DIR}/.current.tmp.$$"
  rm -f -- "$TMP_CUR"
  ln -s "$NEXT_TARGET" "$TMP_CUR"
  mv -Tf -- "$TMP_CUR" "${DATA_DIR}/current"
  rm -f -- "${DATA_DIR}/current.next"
  for b in $MANAGED_BINS; do
    if [ ! -L "${DATA_DIR}/current/bin/${b}" ] && [ -x "${DATA_DIR}/current/bin/${b}" ]; then
      safe_link_bin "$b" "${DATA_DIR}/current/bin/${b}" "${BIN_DIR}/${b}"
    fi
  done
  MANAGED_MARKER="${DATA_DIR}/.radiance-omni-managed"
  if [ -f "$MANAGED_MARKER" ]; then
    CUR_NOW="$(readlink "${DATA_DIR}/current" 2>/dev/null || true)"
    PREV_NOW="$(readlink "${DATA_DIR}/previous" 2>/dev/null || true)"
    TMP_MARKER="${DATA_DIR}/.radiance-omni-managed.tmp.$$"
    printf 'managed-by=radiance-omni-installer\n' > "$TMP_MARKER"
    while IFS= read -r mline; do
      case "$mline" in
        gen=*)
          bn="${mline#gen=}"
          if ! is_safe_managed_rel_gen "$bn"; then
            continue
          fi
          if [ "$bn" = "$CUR_NOW" ] || [ "$bn" = "$PREV_NOW" ]; then
            printf 'gen=%s\n' "$bn" >> "$TMP_MARKER"
          elif verify_safe_data_subpath "$bn"; then
            rm -rf -- "${DATA_DIR}/${bn}"
          fi
          ;;
      esac
    done < "$MANAGED_MARKER"
    mv -f -- "$TMP_MARKER" "$MANAGED_MARKER"
  fi
  say "Activated staged native bundle: ${DATA_DIR}/current -> ${NEXT_TARGET}"
  exit 0
fi

# ------------------------------------------------------------------ --rollback
if [ "$ROLLBACK" -eq 1 ]; then
  if [ ! -L "${DATA_DIR}/previous" ]; then
    err "no previous native installation found at ${DATA_DIR}/previous"
    exit 1
  fi
  PREV_TARGET="$(readlink "${DATA_DIR}/previous")"
  if ! verify_safe_data_subpath "$PREV_TARGET"; then
    err "unsafe or missing rollback target: '${PREV_TARGET}'"
    exit 1
  fi
  if [ -L "${DATA_DIR}/${PREV_TARGET}/bin" ] || [ -L "${DATA_DIR}/${PREV_TARGET}/bin/radiance" ] || [ ! -f "${DATA_DIR}/${PREV_TARGET}/bin/radiance" ] || [ ! -x "${DATA_DIR}/${PREV_TARGET}/bin/radiance" ]; then
    err "rollback target '${PREV_TARGET}' does not contain regular executable bin/radiance"
    exit 1
  fi
  OLD_CURRENT=""
  if [ -L "${DATA_DIR}/current" ]; then
    OLD_CURRENT="$(readlink "${DATA_DIR}/current" || true)"
  fi
  TMP_CUR="${DATA_DIR}/.current.rollback.$$"
  rm -f -- "$TMP_CUR"
  ln -s "$PREV_TARGET" "$TMP_CUR"
  mv -Tf -- "$TMP_CUR" "${DATA_DIR}/current"
  if [ -n "$OLD_CURRENT" ] && [ "$OLD_CURRENT" != "$PREV_TARGET" ] && verify_safe_data_subpath "$OLD_CURRENT"; then
    TMP_PREV="${DATA_DIR}/.previous.rollback.$$"
    rm -f -- "$TMP_PREV"
    ln -s "$OLD_CURRENT" "$TMP_PREV"
    mv -Tf -- "$TMP_PREV" "${DATA_DIR}/previous"
  fi
  [ -L "${DATA_DIR}/current.next" ] && rm -f -- "${DATA_DIR}/current.next"
  # Best-effort: clear staged_version & record rolled_back_from in update_state.json (creating it if absent) so rollback stays sticky.
  if command -v python3 >/dev/null 2>&1; then
    python3 - "$UPDATE_STATE_CACHE" "$DATA_DIR" "${OLD_CURRENT:-}" "${PREV_TARGET}" <<'PY' 2>/dev/null || true
import json, os, re, sys
from pathlib import Path

spath, data_dir, old_rel, prev_rel = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
def read_ver(d: Path) -> str:
    vf = d / "VERSION"
    if vf.is_file():
        lines = [l.strip() for l in vf.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        if lines:
            return lines[0].lstrip("vV")
    m = re.search(r"v?(\d+\.\d+\.\d+)", d.name)
    return m.group(1) if m else ""

try:
    st = {}
    if spath.is_file():
        loaded = json.loads(spath.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            st = loaded
    st.pop("staged_version", None)
    st.pop("staged_target", None)
    st.pop("staged_sha256", None)
    pv = read_ver(data_dir / prev_rel) if prev_rel else ""
    ov = read_ver(data_dir / old_rel) if old_rel else ""
    if pv:
        st["installed_engine_semver"] = pv
    if ov and ov != pv:
        st["rolled_back_from"] = ov
    spath.parent.mkdir(parents=True, exist_ok=True)
    tmp = spath.parent / f".update_state.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, spath)
except Exception:
    pass
PY
  fi
  say "Rolled back ${DATA_DIR}/current -> ${PREV_TARGET}"
  exit 0
fi

# ------------------------------------------------------------------ --uninstall
if [ "$UNINSTALL" -eq 1 ]; then
  removed=0
  for b in $MANAGED_BINS; do
    p="${BIN_DIR}/${b}"
    if [ -L "$p" ]; then
      lt="$(readlink "$p" 2>/dev/null || true)"
      case "$lt" in
        "${DATA_DIR}/"*)
          rm -f -- "$p"
          say "Removed ${p}"
          removed=1
          ;;
      esac
    elif [ "$b" = "radiance-omni" ] && [ -f "$p" ]; then
      if head -n 15 -- "$p" 2>/dev/null | grep -q "OMNI-ONLY" || [ "$FORCE" -eq 1 ]; then
        rm -f -- "$p"
        say "Removed ${p}"
        removed=1
      else
        err "skipping ${p}: does not appear to be a managed radiance-omni CLI (pass --force to remove)"
      fi
    fi
  done
  MANAGED_MARKER="${DATA_DIR}/.radiance-omni-managed"
  if [ -d "$DATA_DIR" ]; then
    if [ -f "$MANAGED_MARKER" ]; then
      # Remove ONLY managed symlinks and generation directories explicitly recorded in the manifest!
      for sym in current previous current.next; do
        [ -L "${DATA_DIR}/${sym}" ] && rm -f -- "${DATA_DIR}/${sym}"
      done
      while IFS= read -r mline; do
        case "$mline" in
          gen=*)
            gname="${mline#gen=}"
            if verify_safe_data_subpath "$gname"; then
              rm -rf -- "${DATA_DIR}/${gname}"
            fi
            ;;
        esac
      done < "$MANAGED_MARKER"
      [ ! -L "${DATA_DIR}/releases" ] && rmdir -- "${DATA_DIR}/releases" 2>/dev/null || true
      rm -f -- "$MANAGED_MARKER"
      rmdir -- "$DATA_DIR" 2>/dev/null || true
      say "Removed managed native bundle files from ${DATA_DIR}"
      removed=1
    elif [ "$PURGE_DATA_DIR" -eq 1 ]; then
      rm -rf -- "$DATA_DIR"
      say "Purged ${DATA_DIR} (--purge-data-dir)"
      removed=1
    else
      say "Note: leaving ${DATA_DIR} untouched (not marked as installer-managed; pass --purge-data-dir to force)."
    fi
  fi
  for cf in "$MANIFEST_CACHE" "$MANIFEST_V2_CACHE" "$UPDATE_STATE_CACHE"; do
    if [ -f "$cf" ]; then
      rm -f -- "$cf"
      say "Removed cached file ${cf}"
      removed=1
    fi
  done
  if [ "$removed" -eq 0 ]; then
    say "Nothing to uninstall in ${BIN_DIR}."
  else
    say "Uninstall complete. Downloaded .omni models in ${CACHE_BASE}/models were preserved."
  fi
  exit 0
fi

# ------------------------------------------------------------------ Native Tarball Mode
if [ "$NATIVE_MODE" -eq 1 ]; then
  ARCH="$(uname -m)"
  if [ "$ARCH" != "x86_64" ]; then
    err "native Linux tarball requires x86_64 (detected ${ARCH})"
    exit 1
  fi
  check_host_glibc

  if command -v zstd >/dev/null 2>&1; then
    ZSTD_DECOMP="zstd -d"
  elif command -v unzstd >/dev/null 2>&1; then
    ZSTD_DECOMP="unzstd"
  else
    err "zstd is required to extract native .tar.zst bundles."
    err "Install zstd (e.g. 'sudo apt install -y zstd') and re-run, or omit --native to use Docker mode."
    exit 1
  fi

  mkdir -p -- "$BIN_DIR" "$DATA_DIR" "$CACHE_BASE"
  TMP_NATIVE="$(mktemp -d "${TMPDIR:-/tmp}/radiance-omni-native.XXXXXX")"
  STAGE_DIR=""
  cleanup_native() {
    rm -rf -- "$TMP_NATIVE"
    if [ -n "$STAGE_DIR" ] && [ -d "$STAGE_DIR" ]; then
      rm -rf -- "$STAGE_DIR"
    fi
  }
  trap cleanup_native EXIT
  trap 'cleanup_native; trap - INT; kill -INT $$' INT
  trap 'cleanup_native; trap - TERM; kill -TERM $$' TERM

  ARCHIVE_LOCAL="${TMP_NATIVE}/bundle.tar.zst"
  EXPECTED_SHA="$TARBALL_SHA256"
  if [ -n "$EXPECTED_SHA" ]; then
    validate_sha256_hex "$EXPECTED_SHA"
  fi

  if [ -n "$TARBALL_SRC" ]; then
    case "$TARBALL_SRC" in
      https://*)
        if [ -z "$EXPECTED_SHA" ]; then
          if [ "$ALLOW_UNVERIFIED" -ne 1 ]; then
            err "refusing to install unverified remote tarball ${TARBALL_SRC} without --sha256 <64-hex> (or explicit --allow-unverified)"
            exit 1
          fi
          say "WARNING: installing remote tarball without --sha256 verification (--allow-unverified)!"
        fi
        command -v curl >/dev/null 2>&1 || { err "curl is required to download ${TARBALL_SRC}"; exit 1; }
        say "Downloading native bundle from ${TARBALL_SRC} ..."
        curl --disable -fsSL --proto '=https' --proto-redir '=https' --tlsv1.2 \
          --connect-timeout 15 -o "$ARCHIVE_LOCAL" -- "$TARBALL_SRC"
        ;;
      http://*)
        err "refusing insecure http:// tarball URL; use https:// with --sha256"
        exit 1
        ;;
      *)
        [ -f "$TARBALL_SRC" ] || { err "tarball not found: ${TARBALL_SRC}"; exit 1; }
        cp -- "$TARBALL_SRC" "$ARCHIVE_LOCAL"
        ;;
    esac
  else
    validate_repo "$REPO"
    validate_ref "$VERSION"
    if [ "$VERSION" = "main" ]; then
      err "--native requires a pinned release tag (e.g. --version v3.4.0) or --tarball <file>"
      exit 1
    fi
    command -v curl >/dev/null 2>&1 || { err "curl is required for online native installation"; exit 1; }
    EFF_BACKEND="$(detect_native_backend)"
    TAG_VER="${VERSION#v}"
    ASSET_NAME="radiance-omni-v${TAG_VER}-linux-x86_64-${EFF_BACKEND}.tar.zst"
    REL_BASE="https://github.com/${REPO}/releases/download/${VERSION}"
    SUMS_LOCAL="${TMP_NATIVE}/SHA256SUMS.txt"

    say "Fetching ${REL_BASE}/SHA256SUMS.txt ..."
    curl --disable -fsSL --proto '=https' --proto-redir '=https' --tlsv1.2 \
      --connect-timeout 15 --max-time 60 -o "$SUMS_LOCAL" -- "${REL_BASE}/SHA256SUMS.txt"
    EXPECTED_SHA="$(awk -v f="$ASSET_NAME" '$2 == f || $2 == ("*" f) {print $1; exit}' "$SUMS_LOCAL")"
    if [ -z "$EXPECTED_SHA" ]; then
      err "asset ${ASSET_NAME} not found in release SHA256SUMS.txt"
      exit 1
    fi
    validate_sha256_hex "$EXPECTED_SHA"
    say "Downloading ${ASSET_NAME} ..."
    curl --disable -fsSL --proto '=https' --proto-redir '=https' --tlsv1.2 \
      --connect-timeout 15 -o "$ARCHIVE_LOCAL" -- "${REL_BASE}/${ASSET_NAME}"
  fi

  if [ -n "$EXPECTED_SHA" ]; then
    command -v sha256sum >/dev/null 2>&1 || { err "sha256sum is required for integrity verification"; exit 1; }
    EXP_LOW="$(printf '%s' "$EXPECTED_SHA" | tr '[:upper:]' '[:lower:]')"
    ACT_LOW="$(sha256sum -- "$ARCHIVE_LOCAL" | awk '{print $1}' | tr '[:upper:]' '[:lower:]')"
    if [ "$ACT_LOW" != "$EXP_LOW" ]; then
      err "tarball SHA-256 mismatch: expected ${EXP_LOW}, got ${ACT_LOW}"
      exit 1
    fi
    say "Verified tarball SHA-256 (${ACT_LOW})"
  fi

  # Atomic extraction into private sibling stage dir inside DATA_DIR (same filesystem for atomic mv).
  STAGE_DIR="$(mktemp -d "${DATA_DIR}/.stage.$$.XXXXXX")"
  tar --no-same-owner --no-same-permissions -I "$ZSTD_DECOMP" -xf "$ARCHIVE_LOCAL" -C "$STAGE_DIR"

  TOP_ALL_COUNT="$(find "$STAGE_DIR" -mindepth 1 -maxdepth 1 | wc -l | tr -d ' ')"
  TOP_DIR_COUNT="$(find "$STAGE_DIR" -mindepth 1 -maxdepth 1 -type d ! -type l | wc -l | tr -d ' ')"
  if [ "$TOP_ALL_COUNT" -ne 1 ] || [ "$TOP_DIR_COUNT" -ne 1 ]; then
    err "expected exactly 1 top-level directory inside tarball (no sibling files/symlinks), found ${TOP_ALL_COUNT} entries (${TOP_DIR_COUNT} dirs)"
    exit 1
  fi
  INNER_DIR="$(find "$STAGE_DIR" -mindepth 1 -maxdepth 1 -type d ! -type l | head -n 1)"
  INNER_NAME="$(basename "$INNER_DIR")"
  case "$INNER_NAME" in
    radiance-omni-*)
      INSTALL_VER_NAME="${INNER_NAME#radiance-omni-}"
      ;;
    *)
      err "unexpected top-level directory name in tarball: ${INNER_NAME}"
      exit 1
      ;;
  esac
  validate_install_ver_name "$INSTALL_VER_NAME"
  verify_extracted_bundle_tree "$INNER_DIR" || exit 1

  # Pre-flight validate ALL BIN_DIR destinations BEFORE mutating DATA_DIR/current!
  preflight_link_bins "$INNER_DIR"

  # Pre-activation smoke checks inside staging directory BEFORE swapping `current`.
  if [ -L "${INNER_DIR}/bin/radiance" ] || [ ! -f "${INNER_DIR}/bin/radiance" ] || [ ! -x "${INNER_DIR}/bin/radiance" ]; then
    err "staged bundle missing regular executable bin/radiance"
    exit 1
  fi
  env -u RADIANCE_HOME LD_LIBRARY_PATH="" "${INNER_DIR}/bin/radiance" --help >/dev/null
  if [ -x "${INNER_DIR}/bin/rad-info" ]; then
    env -u RADIANCE_HOME LD_LIBRARY_PATH="" "${INNER_DIR}/bin/rad-info" --help >/dev/null
  fi
  if [ -x "${INNER_DIR}/bin/cos_exec_cli" ]; then
    env -u RADIANCE_HOME LD_LIBRARY_PATH="" "${INNER_DIR}/bin/cos_exec_cli" --help >/dev/null
  fi

  # Use an immutable unique generation directory on same-version reinstall so `current` NEVER dangles.
  OLD_CURRENT=""
  if [ -L "${DATA_DIR}/current" ]; then
    OLD_CURRENT="$(readlink "${DATA_DIR}/current" || true)"
  fi
  if [ "$STAGE_ONLY" -eq 1 ]; then
    if [ -L "${DATA_DIR}/releases" ]; then
      err "refusing to stage through symlinked ${DATA_DIR}/releases"
      exit 1
    fi
    mkdir -p -- "${DATA_DIR}/releases"
    TARGET_REL_NAME="releases/${INSTALL_VER_NAME}"
    if [ -e "${DATA_DIR}/${TARGET_REL_NAME}" ] || [ -L "${DATA_DIR}/${TARGET_REL_NAME}" ]; then
      TARGET_REL_NAME="releases/${INSTALL_VER_NAME}.gen.$$"
    fi
  else
    TARGET_REL_NAME="$INSTALL_VER_NAME"
    if [ -e "${DATA_DIR}/${TARGET_REL_NAME}" ] || [ -L "${DATA_DIR}/${TARGET_REL_NAME}" ]; then
      TARGET_REL_NAME="${INSTALL_VER_NAME}.gen.$$"
    fi
  fi
  DEST_VER_DIR="${DATA_DIR}/${TARGET_REL_NAME}"
  mv -- "$INNER_DIR" "$DEST_VER_DIR"
  rm -rf -- "$STAGE_DIR"
  STAGE_DIR=""

  # Record exact installer-owned generation directory names in .radiance-omni-managed so neither
  # post-install pruning nor --uninstall ever touches pre-existing user/manual directories!
  MANAGED_MARKER="${DATA_DIR}/.radiance-omni-managed"
  if [ ! -f "$MANAGED_MARKER" ]; then
    printf 'managed-by=radiance-omni-installer\n' > "$MANAGED_MARKER"
  fi
  if ! grep -Fxq "gen=${TARGET_REL_NAME}" "$MANAGED_MARKER" 2>/dev/null; then
    printf 'gen=%s\n' "$TARGET_REL_NAME" >> "$MANAGED_MARKER"
  fi

  if [ "$STAGE_ONLY" -eq 1 ]; then
    TMP_NEXT="${DATA_DIR}/.current.next.tmp.$$"
    rm -f -- "$TMP_NEXT"
    ln -s "$TARGET_REL_NAME" "$TMP_NEXT"
    mv -Tf -- "$TMP_NEXT" "${DATA_DIR}/current.next"
    say "Staged native Radiance Omni bundle to ${DEST_VER_DIR}"
    say "Pending symlink: ${DATA_DIR}/current.next -> ${TARGET_REL_NAME} (activates on next launch or --activate-staged)"
    exit 0
  fi

  # Record previous version for instant --rollback (whenever a prior current existed).
  if [ -n "$OLD_CURRENT" ] && [ "$OLD_CURRENT" != "$TARGET_REL_NAME" ]; then
    TMP_PREV="${DATA_DIR}/.previous.tmp.$$"
    rm -f -- "$TMP_PREV"
    ln -s "$OLD_CURRENT" "$TMP_PREV"
    mv -Tf -- "$TMP_PREV" "${DATA_DIR}/previous"
  fi

  # Atomic `current` symlink swap via temp symlink + mv -Tf.
  TMP_CUR="${DATA_DIR}/.current.tmp.$$"
  rm -f -- "$TMP_CUR"
  ln -s "$TARGET_REL_NAME" "$TMP_CUR"
  mv -Tf -- "$TMP_CUR" "${DATA_DIR}/current"
  # Clear any older pending `current.next` so an explicit install is never silently downgraded on next launch.
  [ -L "${DATA_DIR}/current.next" ] && rm -f -- "${DATA_DIR}/current.next"

  # Link ALL managed user-facing entrypoints into BIN_DIR (parity with .deb /usr/bin/*).
  for b in $MANAGED_BINS; do
    if [ -x "${DATA_DIR}/current/bin/${b}" ]; then
      safe_link_bin "$b" "${DATA_DIR}/current/bin/${b}" "${BIN_DIR}/${b}"
    fi
  done

  # Clean up obsolete installer-owned generations beyond {current, previous, current.next} and compact marker.
  CUR_NOW="$(readlink "${DATA_DIR}/current" 2>/dev/null || true)"
  PREV_NOW="$(readlink "${DATA_DIR}/previous" 2>/dev/null || true)"
  NEXT_NOW="$(readlink "${DATA_DIR}/current.next" 2>/dev/null || true)"
  TMP_MARKER="${DATA_DIR}/.radiance-omni-managed.tmp.$$"
  printf 'managed-by=radiance-omni-installer\n' > "$TMP_MARKER"
  while IFS= read -r mline; do
    case "$mline" in
      gen=*)
        bn="${mline#gen=}"
        if ! is_safe_managed_rel_gen "$bn"; then
          continue
        fi
        if [ "$bn" = "$CUR_NOW" ] || [ "$bn" = "$PREV_NOW" ] || [ "$bn" = "$NEXT_NOW" ]; then
          printf 'gen=%s\n' "$bn" >> "$TMP_MARKER"
        elif verify_safe_data_subpath "$bn"; then
          rm -rf -- "${DATA_DIR}/${bn}"
        fi
        ;;
    esac
  done < "$MANAGED_MARKER"
  mv -f -- "$TMP_MARKER" "$MANAGED_MARKER"

  say "Installed native Radiance Omni bundle to ${DEST_VER_DIR}"
  say "Active symlink: ${DATA_DIR}/current -> ${TARGET_REL_NAME}"

  case ":${PATH:-}:" in
    *":${BIN_DIR}:"*) ;;
    *)
      say ""
      say "Note: ${BIN_DIR} is not currently on your PATH. Add it to your shell profile:"
      say "  export PATH=\"${BIN_DIR}:\$PATH\""
      ;;
  esac

  if [ "$RUN_DOCTOR" -eq 1 ] && [ -x "${BIN_DIR}/radiance-omni" ]; then
    say ""
    "${BIN_DIR}/radiance-omni" doctor --brief || true
  fi
  exit 0
fi

# ------------------------------------------------------------------ Standard CLI Install Mode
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
  if ! curl --disable -fsSL --proto '=https' --proto-redir '=https' --tlsv1.2 --connect-timeout 15 --max-time 60 -o "$TMP_CLI" -- "$CLI_URL"; then
    err "failed to download ${CLI_URL}"
    exit 1
  fi

  # Best-effort cache of omni_manifest.json (CLI also has an embedded manifest).
  curl --disable -fsSL --proto '=https' --proto-redir '=https' --tlsv1.2 --connect-timeout 10 --max-time 30 -o "$TMP_MANIFEST" -- "$MANIFEST_URL" 2>/dev/null || rm -f -- "$TMP_MANIFEST"
fi

# Verify downloaded CLI is non-empty, starts with a python3 shebang, and compiles cleanly.
if [ ! -s "$TMP_CLI" ]; then
  err "downloaded radiance-omni CLI is empty"
  exit 1
fi

FIRST_LINE="$(head -n 1 -- "$TMP_CLI" || true)"
case "$FIRST_LINE" in
  '#!'*python3*) ;;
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
    STAGE_MANIFEST="$(mktemp "${CACHE_BASE}/.manifest.tmp.XXXXXX")"
    cp -- "$TMP_MANIFEST" "$STAGE_MANIFEST"
    mv -f -- "$STAGE_MANIFEST" "$MANIFEST_V2_CACHE"
    STAGE_MANIFEST=""
  fi
fi

say "Installed radiance-omni to ${TARGET_BIN}"

# Print a clean PATH snippet only if BIN_DIR is not already on PATH.
case ":${PATH:-}:" in
  *":${BIN_DIR}:"*) ;;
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
say "  radiance-omni doctor         # full hardware & runtime readiness report"
say "  radiance-omni list           # browse available .omni models & VRAM tiers"
say "  radiance-omni run qwen3.8-27b --dry-run"
