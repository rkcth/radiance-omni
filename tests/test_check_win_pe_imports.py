#!/usr/bin/env python3
"""Unit tests for scripts/check_win_pe_imports.py using synthetic PE32/PE32+ binaries."""

from __future__ import annotations

import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_win_pe_imports.py"
_SPEC = importlib.util.spec_from_file_location("check_win_pe_imports", SCRIPT_PATH)
assert _SPEC and _SPEC.loader
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def build_synthetic_pe(
    direct_dlls: Sequence[str] = (),
    delay_dlls: Sequence[str] = (),
    *,
    machine: int = mod.IMAGE_FILE_MACHINE_AMD64,
    pe32_plus: bool = True,
    delay_use_rva: bool = True,
    multi_section: bool = False,
) -> bytes:
    """Construct a minimal valid PE32/PE32+ image with real .rdata import/delay-import tables."""
    image_base = 0x140000000 if pe32_plus else 0x00400000
    text_rva = 0x1000
    text_raw = 0x200
    text_size = 0x200 if multi_section else 0
    rdata_rva = 0x2000 if multi_section else 0x1000
    rdata_raw = text_raw + text_size

    imp_off = 0
    imp_count = len(direct_dlls)
    imp_size = (imp_count + 1) * 20 if imp_count else 0

    delay_off = imp_size
    delay_count = len(delay_dlls)
    delay_size = (delay_count + 1) * 32 if delay_count else 0

    str_cursor = delay_off + delay_size
    str_blob = bytearray()
    direct_name_rvas = []
    for name in direct_dlls:
        direct_name_rvas.append(rdata_rva + str_cursor + len(str_blob))
        str_blob.extend(name.encode("ascii") + b"\x00")

    delay_name_rvas = []
    for name in delay_dlls:
        delay_name_rvas.append(rdata_rva + str_cursor + len(str_blob))
        str_blob.extend(name.encode("ascii") + b"\x00")

    rdata = bytearray()
    if imp_count:
        for nrva in direct_name_rvas:
            rdata.extend(struct.pack("<IIIII", 0, 0, 0, nrva, 0))
        rdata.extend(b"\x00" * 20)
    if delay_count:
        attrs = 1 if delay_use_rva else 0
        for nrva in delay_name_rvas:
            val = nrva if delay_use_rva else (image_base + nrva) & 0xFFFFFFFF
            rdata.extend(struct.pack("<IIIIIIII", attrs, val, 0, 0, 0, 0, 0, 0))
        rdata.extend(b"\x00" * 32)
    rdata.extend(str_blob)

    raw_size = max(0x200, ((len(rdata) + 0x1FF) // 0x200) * 0x200)
    rdata_padded = bytes(rdata).ljust(raw_size, b"\x00")

    pe_off = 0x80
    hdr = bytearray(text_raw)
    hdr[0:2] = b"MZ"
    struct.pack_into("<I", hdr, 0x3C, pe_off)

    num_sections = 2 if multi_section else 1
    opt_size = 240 if pe32_plus else 224
    hdr[pe_off : pe_off + 4] = b"PE\x00\x00"
    struct.pack_into("<HHIIIHH", hdr, pe_off + 4, machine, num_sections, 0, 0, 0, opt_size, 0x0022)

    opt_off = pe_off + 24
    if pe32_plus:
        struct.pack_into("<H", hdr, opt_off, 0x20B)
        struct.pack_into("<Q", hdr, opt_off + 24, image_base)
        struct.pack_into("<I", hdr, opt_off + 108, 16)
        dd_off = opt_off + 112
    else:
        struct.pack_into("<H", hdr, opt_off, 0x10B)
        struct.pack_into("<I", hdr, opt_off + 28, image_base)
        struct.pack_into("<I", hdr, opt_off + 92, 16)
        dd_off = opt_off + 96

    if imp_count:
        struct.pack_into("<II", hdr, dd_off + 1 * 8, rdata_rva + imp_off, imp_size)
    if delay_count:
        struct.pack_into("<II", hdr, dd_off + 13 * 8, rdata_rva + delay_off, delay_size)

    sec_off = opt_off + opt_size
    if multi_section:
        hdr[sec_off : sec_off + 8] = b".text\x00\x00\x00"
        struct.pack_into("<IIII", hdr, sec_off + 8, text_size, text_rva, text_size, text_raw)
        sec_off += 40
    hdr[sec_off : sec_off + 8] = b".rdata\x00\x00"
    struct.pack_into("<IIII", hdr, sec_off + 8, len(rdata), rdata_rva, raw_size, rdata_raw)

    body = (b"\x90" * text_size) + rdata_padded
    return bytes(hdr) + body


class TestCheckWinPEImports(unittest.TestCase):
    def test_clean_bundle_with_multi_section_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            kernels_dir = root / "radiance_home" / "kernels"
            bin_dir.mkdir(parents=True)
            kernels_dir.mkdir(parents=True)

            (bin_dir / "radiance.exe").write_bytes(
                build_synthetic_pe(
                    direct_dlls=[
                        "KERNEL32.dll",
                        "WS2_32.dll",
                        "CRYPTBASE.dll",
                        "api-ms-win-crt-runtime-l1-1-0.dll",
                        "api-ms-win-core-synch-l1-2-0.dll",
                        "VCRUNTIME140.dll",
                        "VCRUNTIME140_1.dll",
                        "vcruntime140_threads.dll",
                        "MSVCP140.dll",
                        "msvcp140_atomic_wait.dll",
                        "msvcp140_codecvt_ids.dll",
                        "vccorlib140.dll",
                        "libomp.dll",
                    ],
                    multi_section=True,
                )
            )
            for crt in (
                "vcruntime140.dll",
                "vcruntime140_1.dll",
                "vcruntime140_threads.dll",
                "msvcp140.dll",
                "msvcp140_1.dll",
                "msvcp140_atomic_wait.dll",
                "msvcp140_codecvt_ids.dll",
                "vccorlib140.dll",
                "concrt140.dll",
            ):
                (bin_dir / crt).write_bytes(build_synthetic_pe(direct_dlls=["KERNEL32.dll"]))
            (bin_dir / "libomp.dll").write_bytes(
                build_synthetic_pe(direct_dlls=["KERNEL32.dll", "VCRUNTIME140.dll"])
            )
            (kernels_dir / "libavx.dll").write_bytes(
                build_synthetic_pe(
                    direct_dlls=["KERNEL32.dll", "VCRUNTIME140.dll", "libomp.dll"],
                    delay_dlls=["radiance_host.dll"],
                    multi_section=True,
                )
            )

            errors, stats = mod.audit_windows_bundle(
                bin_dir=bin_dir,
                plugin_dirs=[root / "radiance_home"],
                required_dlls=[
                    "libomp.dll",
                    "vcruntime140.dll",
                    "vcruntime140_1.dll",
                    "msvcp140.dll",
                    "msvcp140_1.dll",
                    "concrt140.dll",
                ],
            )
            self.assertEqual(errors, [])
            self.assertEqual(stats["bin_exes"], 1)
            self.assertEqual(stats["bin_dlls"], 10)
            self.assertEqual(stats["plugin_dlls"], 1)
            self.assertIn("radiance_host.dll", stats["delay_refs_seen"])

    def test_catches_missing_vcruntime_and_libcrypto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "bin"
            bin_dir.mkdir()
            (bin_dir / "radiance.exe").write_bytes(
                build_synthetic_pe(
                    direct_dlls=[
                        "KERNEL32.dll",
                        "VCRUNTIME140.dll",
                        "libcrypto-3-x64.dll",
                    ]
                )
            )
            errors, _ = mod.audit_windows_bundle(bin_dir=bin_dir)
            joined = "\n".join(errors)
            self.assertIn("VCRUNTIME140.dll", joined)
            self.assertIn("libcrypto-3-x64.dll", joined)

    def test_forbids_all_debug_crt_variants_and_delayload_libcrypto(self) -> None:
        debug_dlls = [
            "vcruntime140d.dll",
            "vcruntime140_1d.dll",
            "vcruntime140_threadsd.dll",
            "msvcp140d.dll",
            "msvcp140_1d.dll",
            "msvcp140d_atomic_wait.dll",
            "msvcp140_atomic_waitd.dll",
            "msvcp140d_codecvt_ids.dll",
            "concrt140d.dll",
            "vcomp140d.dll",
            "vccorlib140d.dll",
            "ucrtbased.dll",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "bin"
            bin_dir.mkdir()
            (bin_dir / "radiance.exe").write_bytes(
                build_synthetic_pe(
                    direct_dlls=["KERNEL32.dll"] + debug_dlls,
                    delay_dlls=["libcrypto-3-x64.dll"],
                )
            )
            for dll in debug_dlls + ["libcrypto-3-x64.dll"]:
                (bin_dir / dll).write_bytes(build_synthetic_pe())

            errors, _ = mod.audit_windows_bundle(bin_dir=bin_dir)
            joined = "\n".join(errors)
            for dll in debug_dlls:
                self.assertIn(dll, joined, f"missed debug CRT {dll}")
            self.assertIn("--delayload--> libcrypto-3-x64.dll", joined)

    def test_catches_arch_mismatch_arm64_and_x86(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "bin"
            bin_dir.mkdir()
            (bin_dir / "radiance.exe").write_bytes(
                build_synthetic_pe(direct_dlls=["KERNEL32.dll", "vcruntime140.dll", "msvcp140.dll"])
            )
            (bin_dir / "vcruntime140.dll").write_bytes(
                build_synthetic_pe(
                    direct_dlls=["KERNEL32.dll"],
                    machine=mod.IMAGE_FILE_MACHINE_ARM64,
                    pe32_plus=True,
                )
            )
            (bin_dir / "msvcp140.dll").write_bytes(
                build_synthetic_pe(
                    direct_dlls=["KERNEL32.dll"],
                    machine=mod.IMAGE_FILE_MACHINE_I386,
                    pe32_plus=False,
                )
            )
            errors, _ = mod.audit_windows_bundle(bin_dir=bin_dir)
            joined = "\n".join(errors)
            self.assertIn("arm64 (0xaa64)", joined)
            self.assertIn("x86 (0x014c)", joined)

    def test_pe32_va_delay_import_and_pe64_bad_delay_attrs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p32 = Path(tmp) / "x86.dll"
            p32.write_bytes(
                build_synthetic_pe(
                    direct_dlls=["KERNEL32.dll"],
                    delay_dlls=["ADVAPI32.dll"],
                    machine=mod.IMAGE_FILE_MACHINE_I386,
                    pe32_plus=False,
                    delay_use_rva=False,
                )
            )
            machine, magic, direct, delay = mod.parse_pe_info(p32)
            self.assertEqual(machine, mod.IMAGE_FILE_MACHINE_I386)
            self.assertEqual(magic, 0x10B)
            self.assertEqual(direct, ["KERNEL32.dll"])
            self.assertEqual(delay, ["ADVAPI32.dll"])

            p64_bad = Path(tmp) / "bad64.dll"
            p64_bad.write_bytes(
                build_synthetic_pe(
                    direct_dlls=["KERNEL32.dll"],
                    delay_dlls=["ADVAPI32.dll"],
                    pe32_plus=True,
                    delay_use_rva=False,
                )
            )
            with self.assertRaises(mod.PEParseError):
                mod.parse_pe_info(p64_bad)

    def test_catches_direct_radiance_host_and_nvcuda_and_transitive_dep(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            kernels_dir = root / "radiance_home" / "kernels"
            bin_dir.mkdir(parents=True)
            kernels_dir.mkdir(parents=True)

            (bin_dir / "radiance.exe").write_bytes(
                build_synthetic_pe(direct_dlls=["KERNEL32.dll", "helper.dll"])
            )
            (bin_dir / "helper.dll").write_bytes(
                build_synthetic_pe(direct_dlls=["KERNEL32.dll", "missing_transitive.dll"])
            )
            (kernels_dir / "libbw.dll").write_bytes(
                build_synthetic_pe(direct_dlls=["radiance_host.dll", "nvcuda.dll"])
            )
            errors, _ = mod.audit_windows_bundle(
                bin_dir=bin_dir, plugin_dirs=[root / "radiance_home"]
            )
            joined = "\n".join(errors)
            self.assertIn("missing_transitive.dll", joined)
            self.assertIn("radiance_host.dll", joined)
            self.assertIn("nvcuda.dll", joined)

    def test_catches_any_staged_runtime_dll_leaked_into_kernels_and_empty_plugin_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bin_dir = root / "bin"
            kernels_dir = root / "radiance_home" / "kernels"
            empty_plugins = root / "empty_plugins"
            bin_dir.mkdir(parents=True)
            kernels_dir.mkdir(parents=True)
            empty_plugins.mkdir(parents=True)
            (bin_dir / "radiance.exe").write_bytes(build_synthetic_pe(direct_dlls=["KERNEL32.dll"]))
            # Non-required staged CRT DLL leaked into kernels/
            (bin_dir / "vccorlib140.dll").write_bytes(build_synthetic_pe(direct_dlls=["KERNEL32.dll"]))
            (kernels_dir / "vccorlib140.dll").write_bytes(build_synthetic_pe(direct_dlls=["KERNEL32.dll"]))
            errors, _ = mod.audit_windows_bundle(
                bin_dir=bin_dir,
                plugin_dirs=[root / "radiance_home", empty_plugins],
            )
            joined = "\n".join(errors)
            self.assertIn("leaked into", joined)
            self.assertIn("no plugin .dll files found", joined)

    def test_catches_corrupt_pe_and_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = Path(tmp) / "bin"
            bin_dir.mkdir()
            (bin_dir / "radiance.exe").write_bytes(b"NOT_A_PE_BINARY")
            self.assertEqual(mod.main(["--bin-dir", str(bin_dir)]), 1)

            (bin_dir / "radiance.exe").write_bytes(
                build_synthetic_pe(direct_dlls=["KERNEL32.dll", "custom_os.dll"])
            )
            self.assertEqual(mod.main(["--bin-dir", str(bin_dir)]), 1)
            self.assertEqual(
                mod.main(["--bin-dir", str(bin_dir), "--allow-os-dll", "custom_os.dll"]), 0
            )


if __name__ == "__main__":
    unittest.main()
