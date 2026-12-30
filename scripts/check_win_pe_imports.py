#!/usr/bin/env python3
"""check_win_pe_imports.py -- Clean-Windows-11 PE import & staging dependency guard.

Audits every PE binary (`*.exe` and `*.dll`) in `--bin-dir` (and optionally plugin
`*.dll` files under `--plugin-dir`) using a self-contained pure-Python mmap-backed
PE32/PE32+ Import Directory parser. Fails CI if any binary:
  - targets the wrong CPU architecture (default: x64 / AMD64 `0x8664` + PE32+ `0x20B`), OR
  - has a direct (non-delayload) import on an unstaged external DLL not inbox on a fresh
    Windows 11 x64 installation (e.g., missing `vcruntime140.dll`, `msvcp140.dll`,
    `libomp.dll`, `cudart64_12.dll`), OR
  - directly or delay-imports a forbidden DLL (`libcrypto*.dll`, `libssl*.dll`, debug CRTs
    such as `vcruntime140d.dll`, `vcruntime140_1d.dll`, `msvcp140d_atomic_wait.dll`,
    `vccorlib140d.dll`, `ucrtbased.dll`), OR
  - directly imports `nvcuda.dll` or virtual `radiance_host.dll`, OR
  - leaks any staged runtime DLL into `<plugin-dir>/kernels/`.

IMPORTANT: Never trusts the CI runner's `C:\\Windows\\System32` directory, because
GitHub Actions runners pre-install VC++ Redistributables and OpenSSL that do NOT exist
on a fresh Windows 11 machine. Instead uses an explicit inbox Windows 11 OS DLL +
Windows API-set allowlist.
"""

from __future__ import annotations

import argparse
import mmap
import re
import struct
import sys
from pathlib import Path
from typing import Iterable, List, Sequence, Set, Tuple


IMAGE_FILE_MACHINE_I386 = 0x014C
IMAGE_FILE_MACHINE_AMD64 = 0x8664
IMAGE_FILE_MACHINE_ARM64 = 0xAA64

MACHINE_NAMES = {
    IMAGE_FILE_MACHINE_I386: "x86 (0x014c)",
    IMAGE_FILE_MACHINE_AMD64: "x64 (0x8664)",
    IMAGE_FILE_MACHINE_ARM64: "arm64 (0xaa64)",
}

# True inbox Windows 11 x64 OS DLLs present on every clean Windows 11 installation
# with zero VC++ Redistributable, Visual Studio, CUDA, ROCm, or OpenSSL installed.
INBOX_WIN11_DLLS: Set[str] = {
    "advapi32.dll",
    "avrt.dll",
    "bcrypt.dll",
    "bcryptprimitives.dll",
    "cabinet.dll",
    "cfgmgr32.dll",
    "combase.dll",
    "comctl32.dll",
    "comdlg32.dll",
    "credui.dll",
    "crypt32.dll",
    "cryptbase.dll",
    "d2d1.dll",
    "d3d11.dll",
    "d3d12.dll",
    "dbghelp.dll",
    "dnsapi.dll",
    "dwmapi.dll",
    "dwrite.dll",
    "dxcore.dll",
    "dxgi.dll",
    "gdi32.dll",
    "gdiplus.dll",
    "glu32.dll",
    "imagehlp.dll",
    "imm32.dll",
    "iphlpapi.dll",
    "kernel32.dll",
    "kernelbase.dll",
    "mpr.dll",
    "msi.dll",
    "msimg32.dll",
    "msvcrt.dll",
    "mswsock.dll",
    "ncrypt.dll",
    "netapi32.dll",
    "normaliz.dll",
    "ntdll.dll",
    "ole32.dll",
    "oleaut32.dll",
    "opengl32.dll",
    "pdh.dll",
    "powrprof.dll",
    "propsys.dll",
    "psapi.dll",
    "rpcrt4.dll",
    "sechost.dll",
    "secur32.dll",
    "setupapi.dll",
    "shcore.dll",
    "shell32.dll",
    "shlwapi.dll",
    "sspicli.dll",
    "ucrtbase.dll",
    "user32.dll",
    "userenv.dll",
    "usp10.dll",
    "uxtheme.dll",
    "version.dll",
    "wevtapi.dll",
    "winhttp.dll",
    "wininet.dll",
    "winmm.dll",
    "winspool.drv",
    "wintrust.dll",
    "wldap32.dll",
    "ws2_32.dll",
    "wtsapi32.dll",
}

# Standard inbox Windows 10/11 API-set contracts (UCRT + Core + Security + Eventing + SHCore).
API_SET_RE = re.compile(
    r"^api-ms-win-(crt|core|security|eventing|shcore|devices|downlevel)-[a-z0-9._-]+\.dll$"
)

# Matches all non-redistributable MSVC debug CRT names:
#   vcruntime140d.dll, vcruntime140_1d.dll, vcruntime140_threadsd.dll,
#   msvcp140d.dll, msvcp140_1d.dll, msvcp140_2d.dll, msvcp140d_atomic_wait.dll,
#   msvcp140_atomic_waitd.dll, msvcp140d_codecvt_ids.dll, concrt140d.dll,
#   vcomp140d.dll, vccorlib140d.dll
# Does NOT match release names (vcruntime140_1.dll, vcruntime140_threads.dll,
# msvcp140_atomic_wait.dll, msvcp140_codecvt_ids.dll, vccorlib140.dll).
DEBUG_CRT_RE = re.compile(
    r"^(vcruntime|msvcp|concrt|vcomp|vccorlib)[0-9]+(d(_[a-z0-9_]+)?|_[a-z0-9_]+d)\.dll$"
)

# Forbidden in direct imports, delay-load imports, AND staged bin/ / plugin directories.
FORBIDDEN_ALWAYS_RES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^libcrypto.*\.dll$"), "external OpenSSL libcrypto DLL is forbidden on Windows"),
    (re.compile(r"^libssl.*\.dll$"), "external OpenSSL libssl DLL is forbidden on Windows"),
    (DEBUG_CRT_RE, "non-redistributable MSVC debug CRT DLL is forbidden"),
    (re.compile(r"^ucrtbased\.dll$"), "non-redistributable debug UCRT DLL is forbidden"),
)

# Additional DLLs forbidden specifically as direct imports (nvcuda must load dynamically;
# radiance_host.dll must only be /DELAYLOADed by plugins).
FORBIDDEN_DIRECT_EXTRA_RES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"^nvcuda\.dll$"),
        "direct nvcuda.dll import breaks driver-free hosts (must load dynamically)",
    ),
    (
        re.compile(r"^radiance_host\.dll$"),
        "virtual radiance_host.dll must be /DELAYLOAD, never a direct import",
    ),
)

# Additional DLLs that must never be staged as files inside bin/ or plugin dirs.
FORBIDDEN_STAGED_EXTRA_RES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^nvcuda\.dll$"), "GPU driver DLL nvcuda.dll must never be bundled"),
    (re.compile(r"^radiance_host\.dll$"), "virtual radiance_host.dll must never be staged as a file"),
)

MAX_DESCRIPTORS = 65536


class PEParseError(ValueError):
    """Raised when a PE binary is malformed or cannot be parsed."""


def _rva_to_offset_and_limit(
    rva: int, sections: Sequence[Tuple[int, int, int, int]], file_len: int
) -> Tuple[int, int] | None:
    """Map an RVA to `(file_offset, section_raw_end)` within file bounds."""
    for vaddr, vsize, raw_ptr, raw_size in sections:
        span = max(vsize, raw_size)
        if vaddr <= rva < vaddr + span:
            delta = rva - vaddr
            sec_end = min(raw_ptr + raw_size, file_len)
            off = raw_ptr + delta
            if delta < raw_size and off < sec_end:
                return off, sec_end
            return None
    return None


def _read_cstr(
    data: bytes | mmap.mmap, rva: int, sections: Sequence[Tuple[int, int, int, int]]
) -> str:
    mapped = _rva_to_offset_and_limit(rva, sections, len(data))
    if mapped is None:
        raise PEParseError(f"RVA 0x{rva:x} does not map to file data")
    off, sec_end = mapped
    limit = min(sec_end, off + 512)
    end = data.find(b"\x00", off, limit)
    if end == -1:
        raise PEParseError(f"unterminated DLL name string at file offset 0x{off:x}")
    if end == off:
        raise PEParseError(f"empty DLL name string at file offset 0x{off:x}")
    raw = data[off:end]
    try:
        return raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise PEParseError(f"non-ASCII DLL name at file offset 0x{off:x}: {raw!r}") from exc


def parse_pe_info(path: Path) -> Tuple[int, int, List[str], List[str]]:
    """Return `(machine, opt_magic, direct_dlls, delay_dlls)` for a PE32/PE32+ image."""
    size = path.stat().st_size
    if size < 64:
        raise PEParseError(f"{path}: file too small ({size} bytes) for PE header")

    with path.open("rb") as fh:
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if data[:2] != b"MZ":
                raise PEParseError(f"{path}: missing MZ header")

            pe_off = struct.unpack_from("<I", data, 0x3C)[0]
            if pe_off + 24 > size or data[pe_off : pe_off + 4] != b"PE\x00\x00":
                raise PEParseError(f"{path}: missing PE signature at 0x{pe_off:x}")

            machine, num_sections, _, _, _, opt_size, _ = struct.unpack_from(
                "<HHIIIHH", data, pe_off + 4
            )
            opt_off = pe_off + 24
            if opt_size < 2 or opt_off + opt_size > size:
                raise PEParseError(f"{path}: invalid OptionalHeader size {opt_size}")

            magic = struct.unpack_from("<H", data, opt_off)[0]
            if magic == 0x20B:  # PE32+
                if opt_size < 112:
                    raise PEParseError(
                        f"{path}: truncated PE32+ OptionalHeader ({opt_size} bytes)"
                    )
                image_base = struct.unpack_from("<Q", data, opt_off + 24)[0]
                num_rva_off = opt_off + 108
                dd_off = opt_off + 112
            elif magic == 0x10B:  # PE32
                if opt_size < 96:
                    raise PEParseError(
                        f"{path}: truncated PE32 OptionalHeader ({opt_size} bytes)"
                    )
                image_base = struct.unpack_from("<I", data, opt_off + 28)[0]
                num_rva_off = opt_off + 92
                dd_off = opt_off + 96
            else:
                raise PEParseError(f"{path}: unsupported OptionalHeader magic 0x{magic:04x}")

            num_rva = struct.unpack_from("<I", data, num_rva_off)[0]
            max_dd = (opt_off + opt_size - dd_off) // 8
            num_rva = min(num_rva, max_dd)

            sec_off = opt_off + opt_size
            if sec_off + num_sections * 40 > size:
                raise PEParseError(f"{path}: section table exceeds file size")

            sections: List[Tuple[int, int, int, int]] = []
            for i in range(num_sections):
                entry = sec_off + i * 40
                vsize, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, entry + 8)
                sections.append((vaddr, vsize, raw_ptr, raw_size))

            direct: List[str] = []
            if num_rva > 1:
                imp_rva, _imp_size = struct.unpack_from("<II", data, dd_off + 8)
                if imp_rva != 0:
                    mapped = _rva_to_offset_and_limit(imp_rva, sections, size)
                    if mapped is None:
                        raise PEParseError(f"{path}: import directory RVA 0x{imp_rva:x} unmapped")
                    pos, sec_end = mapped
                    for _ in range(MAX_DESCRIPTORS):
                        if pos + 20 > sec_end:
                            raise PEParseError(f"{path}: import descriptor table truncated")
                        oft, ts, fc, name_rva, ft = struct.unpack_from("<IIIII", data, pos)
                        if (oft | ts | fc | name_rva | ft) == 0:
                            break
                        if name_rva != 0:
                            direct.append(_read_cstr(data, name_rva, sections))
                        pos += 20
                    else:
                        raise PEParseError(
                            f"{path}: import descriptor table exceeded {MAX_DESCRIPTORS} entries without terminator"
                        )

            delay: List[str] = []
            if num_rva > 13:
                d_rva, _d_size = struct.unpack_from("<II", data, dd_off + 13 * 8)
                if d_rva != 0:
                    mapped = _rva_to_offset_and_limit(d_rva, sections, size)
                    if mapped is None:
                        raise PEParseError(
                            f"{path}: delay-import directory RVA 0x{d_rva:x} unmapped"
                        )
                    pos, sec_end = mapped
                    for _ in range(MAX_DESCRIPTORS):
                        if pos + 32 > sec_end:
                            raise PEParseError(f"{path}: delay-import descriptor table truncated")
                        attrs, name_val, hmod, iat, int_rva, biat, uiat, ts = struct.unpack_from(
                            "<IIIIIIII", data, pos
                        )
                        if (attrs | name_val | hmod | iat | int_rva | biat | uiat | ts) == 0:
                            break
                        if name_val != 0:
                            if attrs & 1:
                                nrva = name_val
                            elif magic == 0x20B:
                                raise PEParseError(
                                    f"{path}: PE32+ delay-import descriptor missing dlattrRva (attrs=0x{attrs:x})"
                                )
                            else:
                                nrva = name_val - image_base
                                if nrva < 0:
                                    raise PEParseError(
                                        f"{path}: negative PE32 delay-import DLL name RVA ({nrva})"
                                    )
                            delay.append(_read_cstr(data, nrva, sections))
                        pos += 32
                    else:
                        raise PEParseError(
                            f"{path}: delay-import descriptor table exceeded {MAX_DESCRIPTORS} entries without terminator"
                        )

            return machine, magic, direct, delay


def parse_pe_imports(path: Path) -> Tuple[List[str], List[str]]:
    """Convenience wrapper returning `(direct_dlls, delay_dlls)`."""
    _, _, direct, delay = parse_pe_info(path)
    return direct, delay


def is_inbox_win11_dll(dll_name: str) -> bool:
    low = dll_name.lower()
    return low in INBOX_WIN11_DLLS or bool(API_SET_RE.match(low))


def forbidden_direct_reason(dll_name: str) -> str | None:
    low = dll_name.lower()
    for pat, reason in FORBIDDEN_ALWAYS_RES + FORBIDDEN_DIRECT_EXTRA_RES:
        if pat.match(low):
            return reason
    return None


def forbidden_delay_reason(dll_name: str) -> str | None:
    low = dll_name.lower()
    for pat, reason in FORBIDDEN_ALWAYS_RES:
        if pat.match(low):
            return reason
    return None


def forbidden_staged_reason(dll_name: str) -> str | None:
    low = dll_name.lower()
    for pat, reason in FORBIDDEN_ALWAYS_RES + FORBIDDEN_STAGED_EXTRA_RES:
        if pat.match(low):
            return reason
    return None


def _rel_label(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base.parent).as_posix()
    except ValueError:
        return path.name


def audit_windows_bundle(
    bin_dir: Path,
    plugin_dirs: Sequence[Path] = (),
    required_dlls: Sequence[str] = (),
    extra_allowed_os_dlls: Iterable[str] = (),
    expected_arch: str = "x64",
) -> Tuple[List[str], dict]:
    """Audit all PEs in `bin_dir` and `plugin_dirs`. Returns `(errors, stats)`."""
    errors: List[str] = []
    extra_os = {d.lower() for d in extra_allowed_os_dlls}

    if not bin_dir.is_dir():
        return [f"bin directory does not exist: {bin_dir}"], {}

    bin_exes = sorted(p for p in bin_dir.iterdir() if p.is_file() and p.suffix.lower() == ".exe")
    bin_dlls = sorted(p for p in bin_dir.iterdir() if p.is_file() and p.suffix.lower() == ".dll")
    if not bin_exes:
        errors.append(f"no .exe files found in --bin-dir: {bin_dir}")

    staged_dlls: Set[str] = {p.name.lower() for p in bin_dlls}
    for p in bin_dlls:
        reason = forbidden_staged_reason(p.name)
        if reason:
            errors.append(f"staged {_rel_label(p, bin_dir)}: {reason}")

    for req in required_dlls:
        if req.lower() not in staged_dlls:
            errors.append(f"missing required staged runtime DLL in {bin_dir}: {req}")

    plugin_entries: List[Tuple[Path, Path]] = []
    for pdir in plugin_dirs:
        if not pdir.is_dir():
            errors.append(f"plugin directory does not exist: {pdir}")
            continue
        found_in_pdir = sorted(
            p for p in pdir.rglob("*") if p.is_file() and p.suffix.lower() == ".dll"
        )
        if not found_in_pdir:
            errors.append(f"no plugin .dll files found under --plugin-dir: {pdir}")
        for dll in found_in_pdir:
            plugin_entries.append((dll, pdir))
            reason = forbidden_staged_reason(dll.name)
            if reason:
                errors.append(f"plugin {_rel_label(dll, pdir)}: {reason}")

        kernels_dir = pdir / "kernels"
        if kernels_dir.is_dir():
            kernel_files = sorted(
                p for p in kernels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".dll"
            )
            forbidden_in_kernels = staged_dlls | {r.lower() for r in required_dlls}
            for kf in kernel_files:
                if kf.name.lower() in forbidden_in_kernels:
                    errors.append(
                        f"runtime DLL leaked into {kernels_dir}: {kf.name} "
                        "(must stay in bin/, never kernels/)"
                    )

    os_dlls_seen: Set[str] = set()
    staged_refs_seen: Set[str] = set()
    delay_refs_seen: Set[str] = set()

    all_pes: List[Tuple[Path, Path]] = (
        [(p, bin_dir) for p in bin_exes]
        + [(p, bin_dir) for p in bin_dlls]
        + plugin_entries
    )
    for pe_path, base_dir in all_pes:
        label = _rel_label(pe_path, base_dir)
        try:
            machine, magic, direct, delay = parse_pe_info(pe_path)
        except PEParseError as exc:
            errors.append(f"PE parse failed for {label}: {exc}")
            continue

        if expected_arch == "x64":
            if machine != IMAGE_FILE_MACHINE_AMD64 or magic != 0x20B:
                got = MACHINE_NAMES.get(machine, f"0x{machine:04x}")
                errors.append(
                    f"{label}: expected x64 PE32+ (0x8664/0x020b), got machine={got} magic=0x{magic:04x}"
                )

        for d in delay:
            dlow = d.lower()
            delay_refs_seen.add(dlow)
            reason = forbidden_delay_reason(dlow)
            if reason:
                errors.append(f"{label} --delayload--> {d}: {reason}")

        for dll in direct:
            low = dll.lower()
            reason = forbidden_direct_reason(low)
            if reason:
                errors.append(f"{label} -> {dll}: {reason}")
                continue
            if low in staged_dlls:
                staged_refs_seen.add(low)
            elif is_inbox_win11_dll(low) or low in extra_os:
                os_dlls_seen.add(low)
            else:
                errors.append(
                    f"{label} -> {dll}: unstaged non-System32 DLL "
                    f"(not in {bin_dir} and not on clean-Windows-11 inbox allowlist)"
                )

    stats = {
        "bin_exes": len(bin_exes),
        "bin_dlls": len(bin_dlls),
        "plugin_dlls": len(plugin_entries),
        "staged_dlls": sorted(staged_dlls),
        "staged_refs_seen": sorted(staged_refs_seen),
        "os_dlls_seen": sorted(os_dlls_seen),
        "delay_refs_seen": sorted(delay_refs_seen),
    }
    return errors, stats


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify every Windows PE binary in bin/ and plugin dirs has zero unstaged non-OS DLL imports."
    )
    parser.add_argument(
        "--bin-dir",
        type=Path,
        required=True,
        help="Directory containing radiance.exe and staged runtime DLLs",
    )
    parser.add_argument(
        "--plugin-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional plugin root directory (e.g. build/radiance_home or share/radiance) to audit recursively",
    )
    parser.add_argument(
        "--require-dll",
        nargs="+",
        action="extend",
        default=[],
        help="Runtime DLL filename(s) that must be staged in --bin-dir (and absent from kernels/)",
    )
    parser.add_argument(
        "--allow-os-dll",
        nargs="+",
        action="extend",
        default=[],
        help="Optional extra inbox OS DLL name(s) to allow",
    )
    parser.add_argument(
        "--arch",
        choices=("x64", "any"),
        default="x64",
        help="Required PE CPU architecture (default: x64)",
    )
    args = parser.parse_args(argv)

    errors, stats = audit_windows_bundle(
        bin_dir=args.bin_dir,
        plugin_dirs=args.plugin_dir,
        required_dlls=args.require_dll,
        extra_allowed_os_dlls=args.allow_os_dll,
        expected_arch=args.arch,
    )

    if stats:
        print(
            f"Audited {stats['bin_exes']} bin/*.exe, {stats['bin_dlls']} bin/*.dll, "
            f"{stats['plugin_dlls']} plugin *.dll"
        )
        print(f"  Staged DLLs in bin/ ({len(stats['staged_dlls'])}): {', '.join(stats['staged_dlls'])}")
        print(
            f"  Direct staged DLL imports ({len(stats['staged_refs_seen'])}): "
            f"{', '.join(stats['staged_refs_seen'])}"
        )
        print(
            f"  Direct inbox Win11 OS DLL imports ({len(stats['os_dlls_seen'])}): "
            f"{', '.join(stats['os_dlls_seen'])}"
        )
        if stats["delay_refs_seen"]:
            print(
                f"  Delay-load DLL imports ({len(stats['delay_refs_seen'])}): "
                f"{', '.join(stats['delay_refs_seen'])}"
            )

    if errors:
        print(f"\nFAIL: check_win_pe_imports found {len(errors)} violation(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("OK: check_win_pe_imports passed (0 unstaged or forbidden DLL imports).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
