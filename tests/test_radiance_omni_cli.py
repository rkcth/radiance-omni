#!/usr/bin/env python3
"""Unit and integration tests for `scripts/radiance-omni`, `install.sh`, and `docs/omni_manifest.json`.

OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import importlib.machinery
import importlib.util
import io
import json
import os
import shlex
import shutil
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import zlib
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_PATH = REPO_ROOT / "scripts" / "radiance-omni"
INSTALL_SH = REPO_ROOT / "install.sh"
SCRIPTS_INSTALL_SH = REPO_ROOT / "scripts" / "install.sh"
MANIFEST_PATH = REPO_ROOT / "docs" / "omni_manifest.json"


def _load_cli_module():
    loader = importlib.machinery.SourceFileLoader("radiance_omni_cli", str(CLI_PATH))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[loader.name] = mod
    loader.exec_module(mod)
    return mod


cli = _load_cli_module()


class MockProbe(cli.SystemProbe):
    """Deterministic probe stub for OS, GPU, kernel, Docker, and disk scenarios."""

    def __init__(
        self,
        *,
        files: Optional[Dict[str, str]] = None,
        dirs: Optional[Dict[str, List[str]]] = None,
        existing_paths: Optional[set[str]] = None,
        rw_paths: Optional[set[str]] = None,
        uname_release: str = "6.12.10-generic",
        binaries: Optional[set[str]] = None,
        cmd_outputs: Optional[Dict[Any, Any]] = None,
        session_groups: Optional[List[str]] = None,
        configured_groups: Optional[List[str]] = None,
        euid: int = 1000,
        disk_free_bytes: int = 200 * 1024 ** 3,
        ghcr_tag_state: str = "available",
        realpath_map: Optional[Dict[str, str]] = None,
        is_tty: bool = False,
        fetched_urls: Optional[Dict[str, bytes]] = None,
    ) -> None:
        self._files = files or {}
        self._dirs = dirs or {}
        self._existing = existing_paths or set()
        self._rw = rw_paths or set()
        self._uname = uname_release
        self._bins = binaries if binaries is not None else {"docker", "curl"}
        self._cmds = cmd_outputs or {}
        self._sess_groups = session_groups or []
        self._conf_groups = configured_groups if configured_groups is not None else list(self._sess_groups)
        self._euid = euid
        self._disk_free = disk_free_bytes
        self._ghcr_tag_state = ghcr_tag_state
        self._realpath_map = realpath_map or {}
        self._is_tty = is_tty
        self._fetched_urls = fetched_urls or {}
        self.recorded_cmds: List[List[str]] = []

    def read_text(self, path: str) -> Optional[str]:
        return self._files.get(path)

    def path_exists(self, path: str) -> bool:
        return path in self._existing or path in self._files

    def path_access(self, path: str, mode: int) -> bool:
        return path in self._rw

    def realpath(self, path: str) -> str:
        return self._realpath_map.get(path, path)

    def stdin_isatty(self) -> bool:
        return self._is_tty

    def fetch_url(self, url: str, timeout: float = 3.0) -> bytes:
        if url in self._fetched_urls:
            return self._fetched_urls[url]
        return super().fetch_url(url, timeout=timeout)

    def list_dir(self, path: str) -> List[str]:
        return list(self._dirs.get(path, []))

    def uname_release(self) -> str:
        return self._uname

    def which(self, binary: str) -> Optional[str]:
        return f"/usr/bin/{binary}" if binary in self._bins else None

    def run_cmd(self, argv: Sequence[str], timeout: float = 5.0) -> Any:
        self.recorded_cmds.append(list(argv))
        key = tuple(argv)
        if key in self._cmds:
            val = self._cmds[key]
            return val(argv) if callable(val) else val
        if argv and argv[0] in self._cmds:
            val = self._cmds[argv[0]]
            return val(argv) if callable(val) else val
        return cli.CmdResult(1, "", f"unexpected cmd: {argv}")

    def current_euid(self) -> int:
        return self._euid

    def session_groups(self) -> List[str]:
        return list(self._sess_groups)

    def configured_groups(self) -> List[str]:
        return list(self._conf_groups)

    def disk_free_bytes(self, path: Path) -> Optional[int]:
        return self._disk_free

    def check_ghcr_tag(self, repo: str, tag: str, timeout: float = 3.0) -> str:
        return self._ghcr_tag_state


def make_synthetic_omni(
    path: Path,
    *,
    artifact_version: int = 1,
    artifact_semver: Optional[str] = "3.1.0",
    model_name: str = "museglimmer",
    container_abi: int = 1,
    hdr_major: Optional[int] = None,
    corrupt_hdr_crc: bool = False,
    corrupt_dir_sha: bool = False,
    manifest_raw_json: Optional[bytes] = None,
    tombstone_first_manifest: bool = False,
    dir_salt: bytes = b"salt-v1",
) -> str:
    """Create a frozen-ABI v1.0 .omni binary file (optionally injecting faults for integrity tests)."""
    if manifest_raw_json is not None:
        manifest_bytes = manifest_raw_json
    else:
        obj: Dict[str, Any] = {
            "format": "omni",
            "format_version": "1.0",
            "artifact_version": artifact_version,
            "model_name": model_name,
        }
        if artifact_semver is not None:
            obj["artifact_semver"] = artifact_semver
        manifest_bytes = json.dumps(obj).encode("utf-8")

    manifest_off = 4096
    manifest_padded = ((len(manifest_bytes) + 4095) // 4096) * 4096
    dir_off = manifest_off + manifest_padded

    sec_sha = hashlib.sha256(manifest_bytes + dir_salt).digest()
    sec_name = b"manifest" + b"\x00" * (48 - len(b"manifest"))

    entries = bytearray()
    sec_cnt = 1
    if tombstone_first_manifest:
        # First manifest entry is tombstoned with bogus payload; second is active valid manifest
        entries.extend(
            struct.pack(
                "<II48sIIQQQQ32s",
                cli.OMNI_SEC_MANIFEST,
                cli.OMNI_SEC_FLAG_TOMBSTONE,
                sec_name,
                0,
                0,
                manifest_off,
                1,
                4096,
                1,
                b"\x00" * 32,
            )
        )
        sec_cnt = 2

    entries.extend(
        struct.pack(
            "<II48sIIQQQQ32s",
            cli.OMNI_SEC_MANIFEST,
            0,
            sec_name,
            artifact_version,
            0,
            manifest_off,
            len(manifest_bytes),
            manifest_padded,
            sec_cnt,
            sec_sha,
        )
    )
    dir_bytes = bytes(entries)
    dir_size = len(dir_bytes)
    footer_off = dir_off + dir_size

    ftr_prefix = struct.pack(
        "<8sHHIQII",
        cli.OMNI_FOOTER_MAGIC,
        container_abi,
        0,
        artifact_version,
        dir_off,
        dir_size,
        sec_cnt,
    )
    dir_sha = hashlib.sha256(ftr_prefix + dir_bytes).digest()
    if corrupt_dir_sha:
        dir_sha = bytes([dir_sha[0] ^ 0xFF]) + dir_sha[1:]
    footer = ftr_prefix + dir_sha

    hdr_prefix = struct.pack(
        "<8sHHIIIQQQQ",
        cli.OMNI_MAGIC,
        hdr_major if hdr_major is not None else container_abi,
        0,
        artifact_version,
        0x8,
        4096,
        1798000000,
        0,
        0,
        footer_off,
    )
    hdr_crc = zlib.crc32(hdr_prefix) & 0xFFFFFFFF
    if corrupt_hdr_crc:
        hdr_crc ^= 0xDEADBEEF
    header = hdr_prefix + struct.pack("<II", hdr_crc, 0)

    buf = bytearray()
    buf.extend(header)
    buf.extend(b"\x00" * (manifest_off - len(header)))
    buf.extend(manifest_bytes)
    buf.extend(b"\x00" * (manifest_padded - len(manifest_bytes)))
    buf.extend(dir_bytes)
    buf.extend(footer)
    path.write_bytes(bytes(buf))
    return dir_sha.hex()


def _run_cli(argv: List[str], probe: cli.SystemProbe) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = cli.main(argv, probe=probe)
    return rc, out.getvalue(), err.getvalue()


class _ManifestHTTPServer:
    """Localhost HTTP test server serving a configurable JSON manifest."""

    def __init__(self, payload: Any, delay_s: float = 0.0) -> None:
        self.payload = payload
        self.delay_s = delay_s
        self._server: Optional[socketserver.TCPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.url = ""

    def __enter__(self) -> "_ManifestHTTPServer":
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if outer.delay_s > 0:
                    import time
                    time.sleep(outer.delay_s)
                body = json.dumps(outer.payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

        socketserver.TCPServer.allow_reuse_address = True
        self._server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{port}/omni_manifest.json"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


class TestManifestAndSemver(unittest.TestCase):
    def test_embedded_manifest_matches_docs_manifest_exactly(self) -> None:
        disk_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(disk_manifest, cli.EMBEDDED_MANIFEST)
        cli.validate_manifest(disk_manifest)

    def test_manifest_has_all_six_models_and_nine_verified_omni_files(self) -> None:
        disk_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(disk_manifest["schema_version"], 1)
        self.assertEqual(disk_manifest["latest_engine_semver"], "3.4.0")
        self.assertEqual(disk_manifest["latest_engine_tag"], "v3.4.0")
        self.assertEqual(disk_manifest["container_abi"], 1)

        ids = [m["id"] for m in disk_manifest["models"]]
        self.assertEqual(
            ids,
            ["muse", "nemochonk", "qwen3.8-27b", "qwen4", "qwen3.8-flash-next", "gemma4"],
        )
        variants = cli.iter_manifest_variants(disk_manifest)
        self.assertEqual(len(variants), 9)
        patch_count = 0
        for model, _vkey, v in variants:
            self.assertRegex(v["sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(v["directory_sha256"], r"^[0-9a-f]{64}$")
            self.assertGreater(v["size_bytes"], 1024 ** 3)
            self.assertEqual(v["container_abi"], 1)
            self.assertTrue(v["filename"].endswith(".omni"))
            self.assertTrue(v["available_on_hf"])
            if model["id"] == "gemma4":
                self.assertEqual(v["profiles"], ["auto", "auto_uncensored"])
            else:
                self.assertEqual(v["profiles"], ["auto", "auto_uncensored", "prose_en", "prose_de"])
            for p in v.get("patches") or []:
                self.assertTrue(p["filename"].endswith(".omnipatch"))
                self.assertRegex(p["sha256"], r"^[0-9a-f]{64}$")
                self.assertRegex(p["from_dir_sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(p["to_dir_sha256"], v["directory_sha256"])
                self.assertEqual(p["to_artifact_version"], v["artifact_version"])
                self.assertLess(p["from_artifact_version"], p["to_artifact_version"])
                self.assertGreater(p["size_bytes"], 0)
                patch_count += 1
        self.assertEqual(patch_count, 6)

        # Verify NemoChonk v3 target and v2 -> v3 .omnipatch delta selection
        nc = next(m for m in disk_manifest["models"] if m["id"] == "nemochonk")
        nc_var = nc["variants"]["iq8r"]
        self.assertEqual(nc_var["filename"], "nemochonk-nano-95b-a7b-iq8r-df2-v3.omni")
        self.assertEqual(nc_var["size_bytes"], 58148254528)
        self.assertEqual(nc_var["artifact_version"], 3)
        self.assertEqual(len(nc_var["patches"]), 1)
        matched = cli._select_matching_patch(
            {
                "local_directory_sha256": "ebddb565504f0b9f8d6bbd03551882e3e57921bd324ccf829d937e7f72f5ceb1",
                "local_artifact_version": 2,
                "remote_directory_sha256": nc_var["directory_sha256"],
                "remote_artifact_version": nc_var["artifact_version"],
                "min_engine_semver": nc_var["min_engine_semver"],
                "patches": nc_var["patches"],
            },
            local_engine_semver="3.3.0",
            local_container_abi=1,
        )
        self.assertIsNotNone(matched)
        assert matched is not None
        self.assertEqual(matched["filename"], "nemochonk-nano-95b-a7b-iq8r-df2-v2_to_v3.omnipatch")
        self.assertEqual(matched["size_bytes"], 925056)

    def test_manifest_rejects_path_traversal_and_malformed_types(self) -> None:
        bad = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
        bad["models"][0]["variants"]["32gb"]["filename"] = "../../etc/evil.omni"
        with self.assertRaises(ValueError):
            cli.validate_manifest(bad)

        bad_abs = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
        bad_abs["models"][0]["variants"]["32gb"]["filename"] = "/tmp/evil.omni"
        with self.assertRaises(ValueError):
            cli.validate_manifest(bad_abs)

        bad_abi = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
        bad_abi["models"][0]["variants"]["32gb"]["container_abi"] = "one"
        with self.assertRaises(ValueError):
            cli.validate_manifest(bad_abi)

        for bad_profiles in (None, [], ["auto", "auto"], [" auto "], [""], [123]):
            bad_p = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
            bad_p["models"][0]["variants"]["32gb"]["profiles"] = bad_profiles
            with self.assertRaises(ValueError):
                cli.validate_manifest(bad_p)

        bad_url = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
        bad_url["models"][0]["variants"]["32gb"]["url"] = "http://insecure.example/x.omni"
        with self.assertRaises(ValueError):
            cli.validate_manifest(bad_url)

        # Docker option injection via images, bool schema_version, fail-open min_engine_semver, non-str dir_sha
        bad_img = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
        bad_img["images"]["amd"] = "--privileged"
        with self.assertRaises(ValueError):
            cli.validate_manifest(bad_img)

        bad_sv = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
        bad_sv["schema_version"] = True
        with self.assertRaises(ValueError):
            cli.validate_manifest(bad_sv)

        bad_semver = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
        bad_semver["models"][0]["variants"]["32gb"]["min_engine_semver"] = "TBD"
        with self.assertRaises(ValueError):
            cli.validate_manifest(bad_semver)

        bad_dsha = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
        bad_dsha["models"][0]["variants"]["32gb"]["directory_sha256"] = 12345
        with self.assertRaises(ValueError):
            cli.validate_manifest(bad_dsha)

        # NaN / Infinity rejected, and registry port allowed in SAFE_IMAGE_REF_RE
        bad_nan = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
        bad_nan["models"][0]["variants"]["32gb"]["min_vram_gb"] = float("nan")
        with self.assertRaises(ValueError):
            cli.validate_manifest(bad_nan)
        self.assertEqual(
            cli.validate_safe_image_ref("localhost:5000/rkcth/radiance-omni:v3.1.0"),
            "localhost:5000/rkcth/radiance-omni:v3.1.0",
        )

    def test_load_local_manifest_respects_updated_at_and_rejects_corrupt_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "omni_manifest.json"
            # Older date at same 3.1.0 semver must NOT shadow newer embedded manifest
            stale = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
            stale["updated_at"] = "2025-01-01"
            stale["models"][0]["name"] = "StaleName"
            cpath.write_text(json.dumps(stale), encoding="utf-8")
            self.assertEqual(cli.load_local_manifest(cpath)["models"][0]["name"], "Muse-Glimmer-1.5-30B")

            # Corrupt/traversal cache falls back cleanly to embedded manifest
            evil = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
            evil["updated_at"] = "2099-01-01"
            evil["models"][0]["variants"]["32gb"]["filename"] = "../pwn.omni"
            cpath.write_text(json.dumps(evil), encoding="utf-8")
            self.assertEqual(cli.load_local_manifest(cpath), cli.EMBEDDED_MANIFEST)

    def test_semver_prerelease_and_omni_post_precedence(self) -> None:
        self.assertLess(cli.parse_semver("3.2.0-rc1"), cli.parse_semver("3.2.0"))
        self.assertLess(cli.parse_semver("3.1.0"), cli.parse_semver("3.1.0-omni.1"))
        self.assertLess(cli.parse_semver("3.1.0-omni.1"), cli.parse_semver("3.1.0-omni.2"))
        self.assertLess(cli.parse_semver("3.1.0-omni.9"), cli.parse_semver("3.1.1"))


class TestDoctorProbes(unittest.TestCase):
    def _mint_rtx5070ti_probe(
        self,
        *,
        with_ctk: bool = True,
        daemon_json_unreadable: bool = False,
        with_ryzen_igpu: bool = False,
        driver: str = "570.124.04",
        cc: str = "12.0",
        vram_mib: int = 16303,
        gpu_count: int = 1,
    ) -> MockProbe:
        files: Dict[str, str] = {
            "/etc/os-release": (
                'NAME="Linux Mint"\n'
                'PRETTY_NAME="Linux Mint 22.1"\n'
                'ID=linuxmint\n'
                'ID_LIKE="ubuntu debian"\n'
                'VERSION_CODENAME=xia\n'
                'UBUNTU_CODENAME=noble\n'
            ),
            "/proc/meminfo": "MemTotal:       33554432 kB\n",
        }
        dirs: Dict[str, List[str]] = {}
        if with_ryzen_igpu:
            dirs["/sys/class/drm"] = ["card0"]
            files["/sys/class/drm/card0/device/vendor"] = "0x1002\n"
            files["/sys/class/drm/card0/device/device"] = "0x164e\n"
            files["/sys/class/drm/card0/device/mem_info_vram_total"] = str(512 * 1024 ** 2)

        bins = {"docker", "curl", "nvidia-smi"}
        cmds: Dict[Any, Any] = {
            (
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            ): cli.CmdResult(
                0,
                "".join(f"NVIDIA GeForce RTX 5070 Ti, {vram_mib}, {driver}, {cc}\n" for _ in range(gpu_count)),
            ),
            ("docker", "info", "--format", "{{.ServerVersion}}"): cli.CmdResult(0, "27.5.1\n"),
        }
        if with_ctk:
            bins.add("nvidia-ctk")
            if daemon_json_unreadable:
                cmds[("docker", "info", "--format", "{{json .Runtimes}}")] = cli.CmdResult(
                    0, '{"nvidia":{"path":"nvidia-container-runtime"},"runc":{"path":"runc"}}\n'
                )
            else:
                files["/etc/docker/daemon.json"] = '{"runtimes": {"nvidia": {"path": "nvidia-container-runtime"}}}'

        return MockProbe(
            files=files,
            dirs=dirs,
            uname_release="6.8.0-51-generic",
            binaries=bins,
            cmd_outputs=cmds,
            session_groups=["rob", "docker"],
            configured_groups=["rob", "docker"],
        )

    def _ubuntu_2x_r9700_probe(
        self,
        *,
        kernel: str = "6.12.10-generic",
        has_render: bool = True,
        has_docker: bool = True,
        vram_gib: int = 32,
        gpu_count: int = 2,
    ) -> MockProbe:
        files: Dict[str, str] = {
            "/etc/os-release": 'PRETTY_NAME="Ubuntu 24.04.2 LTS"\nID=ubuntu\nVERSION_CODENAME=noble\n',
            "/proc/meminfo": "MemTotal:      134217728 kB\n",
        }
        cards: List[str] = []
        for idx in range(gpu_count):
            c = f"card{idx}"
            cards.append(c)
            files[f"/sys/class/drm/{c}/device/vendor"] = "0x1002\n"
            files[f"/sys/class/drm/{c}/device/device"] = "0x7550\n"
            files[f"/sys/class/drm/{c}/device/mem_info_vram_total"] = str(vram_gib * 1024 ** 3)
        dirs = {"/sys/class/drm": cards + ["renderD128", "renderD129"]}
        bins = {"curl", "rocminfo"}
        cmds: Dict[Any, Any] = {
            ("rocminfo",): cli.CmdResult(0, "".join("  Name: gfx1201\n" for _ in range(gpu_count))),
        }
        if has_docker:
            bins.add("docker")
            cmds[("docker", "info", "--format", "{{.ServerVersion}}")] = cli.CmdResult(0, "27.5.1\n")
        groups = ["rob", "docker", "video", "render"] if has_render else ["rob", "docker", "video"]
        rw = {"/dev/kfd"} if has_render else set()
        return MockProbe(
            files=files,
            dirs=dirs,
            existing_paths={"/dev/kfd", "/dev/dri"},
            rw_paths=rw,
            uname_release=kernel,
            binaries=bins,
            cmd_outputs=cmds,
            session_groups=groups,
            configured_groups=groups,
        )

    def test_linux_mint_rtx5070ti_pass_including_ryzen_igpu_and_0600_daemon_json(self) -> None:
        probe = self._mint_rtx5070ti_probe(with_ctk=True, daemon_json_unreadable=True, with_ryzen_igpu=True)
        rc, out, _ = _run_cli(["doctor", "--json"], probe)
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["overall"], "PASS")
        self.assertEqual(data["backend"], "nvidia")
        self.assertEqual(data["os"]["id"], "linuxmint")
        self.assertEqual(data["os"]["version_codename"], "xia")
        self.assertEqual(data["os"]["ubuntu_codename"], "noble")
        self.assertEqual(len(data["amd_gpus"]), 0)  # tiny Ryzen iGPU ignored on NVIDIA rig

    def test_am5_ryzen_igpu_with_unbound_rdna4_on_kernel_6_8_triggers_kernel_fix(self) -> None:
        probe = MockProbe(
            files={
                "/etc/os-release": 'NAME="Linux Mint"\nID=linuxmint\nVERSION_CODENAME=wilma\nUBUNTU_CODENAME=noble\n',
                "/proc/meminfo": "MemTotal:       67108864 kB\n",
                "/sys/class/drm/card0/device/vendor": "0x1002\n",
                "/sys/class/drm/card0/device/device": "0x164e\n",
                "/sys/class/drm/card0/device/mem_info_vram_total": str(512 * 1024 ** 2),
            },
            dirs={"/sys/class/drm": ["card0"]},
            uname_release="6.8.0-51-generic",
            binaries={"docker", "curl", "lspci"},
            cmd_outputs={
                ("lspci", "-nn"): cli.CmdResult(
                    0,
                    "03:00.0 VGA compatible controller [0300]: Advanced Micro Devices [AMD/ATI] Navi 48 [1002:7550]\n"
                    "0d:00.0 VGA compatible controller [0300]: Advanced Micro Devices [AMD/ATI] Raphael [1002:164e]\n",
                ),
                ("docker", "info", "--format", "{{.ServerVersion}}"): cli.CmdResult(0, "27.5.1\n"),
            },
            session_groups=["rob", "docker", "video", "render"],
        )
        rc, out, _ = _run_cli(["doctor"], probe)
        self.assertEqual(rc, 1)
        self.assertIn("< 6.12 required for AMD RDNA4", out)
        self.assertIn("Linux Mint Update Manager", out)

    def test_linux_mint_missing_nvidia_ctk_gives_mint_codename_fix(self) -> None:
        probe = self._mint_rtx5070ti_probe(with_ctk=False)
        rc, out, _ = _run_cli(["doctor"], probe)
        self.assertEqual(rc, 1)
        self.assertIn("UBUNTU_CODENAME=noble", out)
        self.assertIn("nvidia-container-toolkit", out)
        self.assertIn("gpg --dearmor --yes", out)

    def test_linux_mint_broken_apt_source_and_ghcr_building_tag_warning(self) -> None:
        probe = self._mint_rtx5070ti_probe(with_ctk=True)
        # Commented line should be ignored; active Mint-codename line must still trigger even if stable/deb exists on another line!
        probe._files["/etc/apt/sources.list.d/nvidia-container-toolkit.list"] = (
            "# deb https://nvidia.github.io/libnvidia-container/stable/deb/$(ARCH) /\n"
            "deb https://nvidia.github.io/libnvidia-container/ubuntu24.04/xia / \n"
        )
        probe._ghcr_tag_state = "not_found"
        rc, out, _ = _run_cli(["doctor", "--json"], probe)
        self.assertEqual(rc, 1)
        data = json.loads(out)
        apt_chk = next(c for c in data["checks"] if c["name"] == "nvidia_apt_source")
        self.assertIn("Linux Mint codename 'xia'", apt_chk["message"])
        # Verify generated fix command is valid single-line shell (no `&& # comment` bug!)
        self.assertNotIn("&& #", apt_chk["fix"])
        sh_chk = subprocess.run(["sh", "-n", "-c", apt_chk["fix"]], capture_output=True, text=True, check=False)
        self.assertEqual(sh_chk.returncode, 0, msg=sh_chk.stderr)
        img_chk = next(c for c in data["checks"] if c["name"] == "container_image")
        self.assertEqual(img_chk["status"], "WARN")
        self.assertIn("not published on GHCR yet", img_chk["message"])

        # Confirm `list` and `run --dry-run` NEVER invoke check_ghcr_tag()!
        with mock.patch.object(probe, "check_ghcr_tag", side_effect=AssertionError("must not hit GHCR")) as m_ghcr:
            rc_l, _, _ = _run_cli(["list", "--json"], probe)
            rc_r, _, _ = _run_cli(["run", "qwen3.8-27b", "--dry-run"], probe)
            self.assertEqual(rc_l, 0)
            self.assertEqual(rc_r, 0)
            m_ghcr.assert_not_called()

    def test_linux_mint_both_broken_apt_sources_reported_and_fixed_together(self) -> None:
        probe = self._mint_rtx5070ti_probe(with_ctk=True)
        probe._files["/etc/apt/sources.list.d/nvidia-container-toolkit.list"] = (
            "deb https://nvidia.github.io/libnvidia-container/ubuntu24.04/wilma /\n"
        )
        probe._files["/etc/apt/sources.list.d/libnvidia-container.list"] = (
            "deb https://nvidia.github.io/libnvidia-container/ubuntu24.04/xia /\n"
        )
        rc, out, _ = _run_cli(["doctor", "--json"], probe)
        self.assertEqual(rc, 1)
        data = json.loads(out)
        apt_chks = [c for c in data["checks"] if c["name"] == "nvidia_apt_source"]
        self.assertEqual(len(apt_chks), 1)
        apt_chk = apt_chks[0]
        self.assertIn("/etc/apt/sources.list.d/nvidia-container-toolkit.list", apt_chk["message"])
        self.assertIn("/etc/apt/sources.list.d/libnvidia-container.list", apt_chk["message"])
        self.assertIn("'wilma'", apt_chk["message"])
        self.assertIn("'xia'", apt_chk["message"])
        self.assertIn(
            "sudo rm -f /etc/apt/sources.list.d/nvidia-container-toolkit.list "
            "/etc/apt/sources.list.d/libnvidia-container.list &&",
            apt_chk["fix"],
        )
        sh_chk = subprocess.run(["sh", "-n", "-c", apt_chk["fix"]], capture_output=True, text=True, check=False)
        self.assertEqual(sh_chk.returncode, 0, msg=sh_chk.stderr)

    def test_real_check_ghcr_tag_status_mapping_and_http_exception(self) -> None:
        import http.client
        import urllib.error
        import urllib.request

        real_probe = cli.SystemProbe()
        with mock.patch.object(real_probe, "fetch_url", return_value=b'{"token":"anon_tok"}'):
            # 200 -> available
            fake_resp = mock.MagicMock()
            fake_resp.__enter__.return_value = fake_resp
            fake_resp.status = 200
            fake_resp.geturl.return_value = "https://ghcr.io/v2/rkcth/radiance-omni/manifests/v3.1.0"
            fake_opener = mock.MagicMock()
            fake_opener.open.return_value = fake_resp
            with mock.patch.object(urllib.request, "build_opener", return_value=fake_opener):
                self.assertEqual(real_probe.check_ghcr_tag("rkcth/radiance-omni", "v3.1.0"), "available")

            # 404 -> not_found
            fake_opener.open.side_effect = urllib.error.HTTPError("https://ghcr.io", 404, "Not Found", {}, None)
            with mock.patch.object(urllib.request, "build_opener", return_value=fake_opener):
                self.assertEqual(real_probe.check_ghcr_tag("rkcth/radiance-omni", "v3.1.0"), "not_found")

            # 401 -> auth_error
            fake_opener.open.side_effect = urllib.error.HTTPError("https://ghcr.io", 401, "Unauthorized", {}, None)
            with mock.patch.object(urllib.request, "build_opener", return_value=fake_opener):
                self.assertEqual(real_probe.check_ghcr_tag("rkcth/radiance-omni", "v3.1.0"), "auth_error")

            # http.client.BadStatusLine -> offline (no crash!)
            fake_opener.open.side_effect = http.client.BadStatusLine("truncated")
            with mock.patch.object(urllib.request, "build_opener", return_value=fake_opener):
                self.assertEqual(real_probe.check_ghcr_tag("rkcth/radiance-omni", "v3.1.0"), "offline")

    def test_docker_pull_failure_prints_actionable_ghcr_hint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            probe = self._mint_rtx5070ti_probe(with_ctk=True)
            fake_manifest = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
            q27 = next(m for m in fake_manifest["models"] if m["id"] == "qwen3.8-27b")
            model_file = Path(td) / q27["variants"]["16gb"]["filename"]
            model_file.write_bytes(b"ok")
            sha = hashlib.sha256(b"ok").hexdigest()
            q27["variants"]["16gb"]["size_bytes"] = 2
            q27["variants"]["16gb"]["sha256"] = sha
            with mock.patch.object(cli, "load_local_manifest", return_value=fake_manifest):
                with mock.patch.object(subprocess, "call", return_value=1):
                    rc, _, err = _run_cli(
                        ["run", "qwen3.8-27b", "--models-dir", td, "--no-update-check"],
                        probe,
                    )
                    self.assertEqual(rc, 1)
                    self.assertIn("manifest unknown", err)
                    self.assertIn("docker logout ghcr.io", err)

    def test_nvidia_old_driver_and_non_blackwell_checks(self) -> None:
        probe_old = self._mint_rtx5070ti_probe(driver="560.35.03", cc="12.0")
        rc, out, _ = _run_cli(["doctor", "--brief"], probe_old)
        self.assertEqual(rc, 1)
        self.assertIn("< 570", out)

        # Ada Lovelace (CC 8.9, e.g. RTX 4090) with driver >= 570 MUST PASS on NVIDIA backend!
        probe_ada = self._mint_rtx5070ti_probe(driver="570.124.04", cc="8.9")
        rc2, out2, _ = _run_cli(["doctor", "--json"], probe_ada)
        self.assertEqual(rc2, 0)
        ada_data = json.loads(out2)
        self.assertEqual(ada_data["overall"], "PASS")
        self.assertEqual(ada_data["backend"], "nvidia")
        self.assertTrue(ada_data["nvidia_gpus"][0]["is_ada"])
        self.assertTrue(ada_data["nvidia_gpus"][0]["is_supported_cuda"])
        self.assertIn("Ada sm_89 ready", json.dumps(ada_data["checks"]))

        # Ada Lovelace with driver < 570 MUST fail with FIX!
        probe_ada_old = self._mint_rtx5070ti_probe(driver="565.57.01", cc="8.9")
        rc_old_ada, out_old_ada, _ = _run_cli(["doctor", "--brief"], probe_ada_old)
        self.assertEqual(rc_old_ada, 1)
        self.assertIn("< 570", out_old_ada)

        # Ampere (CC 8.6, e.g. RTX 3090) falls back cleanly to CPU with WARN!
        probe_ampere = self._mint_rtx5070ti_probe(driver="570.124.04", cc="8.6")
        rc3, out3, _ = _run_cli(["doctor", "--json"], probe_ampere)
        self.assertEqual(rc3, 0)
        amp_data = json.loads(out3)
        self.assertEqual(amp_data["overall"], "WARN")
        self.assertEqual(amp_data["backend"], "cpu")

    def test_nvidia_lspci_ada_vs_blackwell_and_heterogeneous_filter(self) -> None:
        # Pre-driver lspci classification: Ada regex MUST precede numeric Blackwell series so
        # "AD102GL [RTX 5000 Ada Generation]" is classified as Ada (not Blackwell "rtx 50"!).
        lspci_out = "\n".join(
            [
                "01:00.0 VGA compatible controller [0300]: NVIDIA Corporation AD102 [GeForce RTX 4090] [10de:2684] (rev a1)",
                "02:00.0 VGA compatible controller [0300]: NVIDIA Corporation AD102GL [RTX 5000 Ada Generation] [10de:26b2] (rev a1)",
                "03:00.0 VGA compatible controller [0300]: NVIDIA Corporation AD104GL [L40G] [10de:27b8] (rev a1)",
                "04:00.0 VGA compatible controller [0300]: NVIDIA Corporation Device [10de:2684] (rev a1)",
                "05:00.0 VGA compatible controller [0300]: NVIDIA Corporation GB202GL [RTX PRO 6000 Blackwell] [10de:2bb1] (rev a1)",
                "06:00.0 VGA compatible controller [0300]: NVIDIA Corporation Device [10de:2d04] (rev a1)",
                "07:00.0 VGA compatible controller [0300]: NVIDIA Corporation Device [10de:2f04] (rev a1)",
                "08:00.0 3D controller [0302]: NVIDIA Corporation GB100 [B200 Blackwell] [10de:2901] (rev a1)",
                "09:00.0 3D controller [0302]: NVIDIA Corporation GB200 [Blackwell Superchip] [10de:2900] (rev a1)",
                "0a:00.0 VGA compatible controller [0300]: NVIDIA Corporation GA102 [GeForce RTX 3090] [10de:2204] (rev a1)",
            ]
        )
        probe_lspci = MockProbe(
            cmd_outputs={
                ("lspci", "-nn"): cli.CmdResult(0, lspci_out, ""),
            },
            binaries={"lspci"},
        )
        gpus, drv, saw_sup = cli.detect_nvidia_gpus(probe_lspci)
        self.assertIsNone(drv)
        self.assertTrue(saw_sup)
        self.assertEqual(len(gpus), 10)
        self.assertTrue(gpus[0]["is_ada"] and not gpus[0]["is_blackwell"] and gpus[0]["is_supported_cuda"])
        self.assertTrue(gpus[1]["is_ada"] and not gpus[1]["is_blackwell"] and gpus[1]["is_supported_cuda"])
        self.assertTrue(gpus[2]["is_ada"] and not gpus[2]["is_blackwell"] and gpus[2]["is_supported_cuda"])
        self.assertTrue(gpus[3]["is_ada"] and not gpus[3]["is_blackwell"] and gpus[3]["is_supported_cuda"])
        self.assertTrue(not gpus[4]["is_ada"] and gpus[4]["is_blackwell"] and gpus[4]["is_supported_cuda"])
        # Raw 5060 Ti (2d04) & 5070 (2f04) PCI IDs detected as Blackwell sm_120
        self.assertTrue(not gpus[5]["is_ada"] and gpus[5]["is_blackwell"] and gpus[5]["is_supported_cuda"])
        self.assertTrue(not gpus[6]["is_ada"] and gpus[6]["is_blackwell"] and gpus[6]["is_supported_cuda"])
        # Datacenter B200 & GB200 (sm_100) must NOT be misclassified as supported consumer sm_120!
        self.assertTrue(not gpus[7]["is_ada"] and not gpus[7]["is_blackwell"] and not gpus[7]["is_supported_cuda"])
        self.assertTrue(not gpus[8]["is_ada"] and not gpus[8]["is_blackwell"] and not gpus[8]["is_supported_cuda"])
        self.assertTrue(not gpus[9]["is_ada"] and not gpus[9]["is_blackwell"] and not gpus[9]["is_supported_cuda"])

        # Heterogeneous 3090 + 4090 in BOTH PCI orders: doctor reports only supported GPU count &
        # VRAM, and dry-run injects CUDA_VISIBLE_DEVICES to the exact supported index + NVIDIA_DISABLE_REQUIRE=1!
        for order_lines, expected_idx in (
            (
                "NVIDIA GeForce RTX 3090, 24576, 570.124.04, 8.6\n"
                "NVIDIA GeForce RTX 4090, 24576, 570.124.04, 8.9\n",
                "1",
            ),
            (
                "NVIDIA GeForce RTX 4090, 24576, 570.124.04, 8.9\n"
                "NVIDIA GeForce RTX 3090, 24576, 570.124.04, 8.6\n",
                "0",
            ),
        ):
            p_het = self._mint_rtx5070ti_probe(driver="570.124.04", cc="8.9")
            p_het._cmds[
                (
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version,compute_cap",
                    "--format=csv,noheader,nounits",
                )
            ] = cli.CmdResult(0, order_lines, "")
            rc_d, out_d, _ = _run_cli(["doctor", "--json"], p_het)
            self.assertEqual(rc_d, 0)
            hd = json.loads(out_d)
            self.assertEqual(hd["overall"], "PASS")
            self.assertEqual(hd["backend"], "nvidia")
            self.assertEqual(hd["gpu_count"], 1)
            self.assertEqual(hd["supported_nvidia_indices"], [int(expected_idx)])

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                rc_r, out_r, _ = _run_cli(["run", "qwen3.8-27b", "--dry-run"], p_het)
                self.assertEqual(rc_r, 0)
                self.assertIn(f"CUDA_VISIBLE_DEVICES={expected_idx}", out_r)
                self.assertIn("CUDA_DEVICE_ORDER=PCI_BUS_ID", out_r)
                self.assertIn("NVIDIA_DISABLE_REQUIRE=1", out_r)
                self.assertIn("TP=1", out_r)

            # Respect explicit user CUDA_VISIBLE_DEVICES (including empty "") without overwriting
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}, clear=False):
                rc_u, out_u, _ = _run_cli(["run", "qwen3.8-27b", "--dry-run"], p_het)
                self.assertEqual(rc_u, 0)
                self.assertIn("CUDA_VISIBLE_DEVICES=0,1", out_u)
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False):
                rc_e, out_e, _ = _run_cli(["run", "qwen3.8-27b", "--dry-run"], p_het)
                self.assertEqual(rc_e, 0)
                self.assertIn("CUDA_VISIBLE_DEVICES=", out_e)
                self.assertNotIn(f"CUDA_VISIBLE_DEVICES={expected_idx}", out_e)

        # Experimental multi-GPU Ada (2x RTX 4090) MUST stay TP=1 unless explicit --tp 2 is given,
        # and 2x RTX 5090 with CUDA_VISIBLE_DEVICES=0 MUST also stay TP=1 (not TP=2 on 1 visible GPU!).
        p_2x4090 = self._mint_rtx5070ti_probe(driver="570.124.04", cc="8.9")
        p_2x4090._cmds[
            (
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            )
        ] = cli.CmdResult(
            0,
            "NVIDIA GeForce RTX 4090, 24576, 570.124.04, 8.9\n"
            "NVIDIA GeForce RTX 4090, 24576, 570.124.04, 8.9\n",
            "",
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            rc_4090, out_4090, _ = _run_cli(["run", "nemochonk", "--dry-run"], p_2x4090)
            self.assertEqual(rc_4090, 0)
            self.assertIn("TP=1", out_4090)

        p_2x5090 = self._mint_rtx5070ti_probe(driver="570.124.04", cc="12.0")
        p_2x5090._cmds[
            (
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits",
            )
        ] = cli.CmdResult(
            0,
            "NVIDIA GeForce RTX 5090, 32607, 570.124.04, 12.0\n"
            "NVIDIA GeForce RTX 5090, 32607, 570.124.04, 12.0\n",
            "",
        )
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}, clear=False):
            rc_5090_1, out_5090_1, _ = _run_cli(["run", "nemochonk", "--dry-run"], p_2x5090)
            self.assertEqual(rc_5090_1, 0)
            self.assertIn("TP=1", out_5090_1)
        # Duplicate indices ("0,0") and stop-at-negative ("0,-1,1") also expose only 1 GPU -> TP=1!
        for cvd_one in ("0,0", "0,-1,1"):
            with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": cvd_one}, clear=False):
                rc_5090_d, out_5090_d, _ = _run_cli(["run", "nemochonk", "--dry-run"], p_2x5090)
                self.assertEqual(rc_5090_d, 0)
                self.assertIn("TP=1", out_5090_d)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            rc_5090_2, out_5090_2, _ = _run_cli(["run", "nemochonk", "--dry-run"], p_2x5090)
            self.assertEqual(rc_5090_2, 0)
            self.assertIn("TP=2", out_5090_2)

    def test_ubuntu_dual_r9700_pass_and_both_cards_get_gfx1201(self) -> None:
        probe = self._ubuntu_2x_r9700_probe(kernel="6.12.10-generic", has_render=True, has_docker=True)
        rc, out, _ = _run_cli(["doctor", "--json"], probe)
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["overall"], "PASS")
        self.assertEqual(data["backend"], "amd")
        self.assertEqual(data["gpu_count"], 2)
        self.assertEqual([g["gfx"] for g in data["amd_gpus"]], ["gfx1201", "gfx1201"])

    def test_amd_missing_render_old_kernel_and_missing_docker(self) -> None:
        probe = self._ubuntu_2x_r9700_probe(kernel="6.8.0-45-generic", has_render=False, has_docker=False)
        rc, out, _ = _run_cli(["doctor"], probe)
        self.assertEqual(rc, 1)
        self.assertIn("< 6.12", out)
        self.assertIn("sg render", out)
        self.assertIn("docker.io", out)


class TestListAndDryRun(unittest.TestCase):
    def test_list_human_and_json(self) -> None:
        probe = TestDoctorProbes()._ubuntu_2x_r9700_probe()
        rc, out, _ = _run_cli(["list"], probe)
        self.assertEqual(rc, 0)
        for alias in ("muse", "nemochonk", "qwen3.8-27b", "qwen4", "qwen3.8-flash-next", "gemma4"):
            self.assertIn(alias, out)
        rc2, out2, _ = _run_cli(["list", "--json"], probe)
        self.assertEqual(rc2, 0)
        self.assertEqual(len(json.loads(out2)["models"]), 6)

    def test_dry_run_16gb_and_24gb_select_16gb_variant_and_loopback_bind(self) -> None:
        probe16 = TestDoctorProbes()._mint_rtx5070ti_probe(vram_mib=16303)
        rc, out, _ = _run_cli(["run", "qwen3.8-27b", "--dry-run", "--models-dir", "relative/models"], probe16)
        self.assertEqual(rc, 0)
        self.assertIn("variant: 16gb", out)
        self.assertIn("qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni", out)
        self.assertIn("ghcr.io/rkcth/radiance-omni:cuda-v3.4.0", out)
        self.assertNotIn(":blackwell-latest", out)
        self.assertIn("--host 127.0.0.1", out)
        self.assertIn("--gpus all", out)
        self.assertIn("NVIDIA_DISABLE_REQUIRE=1", out)
        self.assertIn("CUDA_DEVICE_ORDER=PCI_BUS_ID", out)
        self.assertIn("--ulimit core=0:0", out)
        self.assertIn("--ulimit memlock=-1", out)
        self.assertIn("-e HSA_ENABLE_COREDUMP=0", out)
        self.assertIn("--security-opt seccomp=unconfined", out)
        self.assertIn("--ipc=host", out)
        # Relative models-dir must be resolved to an absolute host path!
        self.assertNotIn("-v relative/models:/models:ro", out)
        self.assertIn("/relative/models:/models:ro", out)

        # Single 24 GB GPU must ALSO pick 16gb (32gb IQ8R requires >=30 GiB)
        probe24 = TestDoctorProbes()._mint_rtx5070ti_probe(vram_mib=24576)
        rc24, out24, _ = _run_cli(["run", "qwen3.8-27b", "--dry-run"], probe24)
        self.assertEqual(rc24, 0)
        self.assertIn("variant: 16gb", out24)

        # Muse auto variant selection: 16 GB / 24 GB -> 16gb SuperQuant; 32 GB -> 32gb m500
        rc_m16, out_m16, _ = _run_cli(["run", "muse", "--dry-run"], probe16)
        self.assertEqual(rc_m16, 0)
        self.assertIn("variant: 16gb", out_m16)
        self.assertIn("muse-glimmer-1.5-30b-superquant-16gb-v1.omni", out_m16)
        probe32 = TestDoctorProbes()._ubuntu_2x_r9700_probe(vram_gib=32, gpu_count=1)
        rc_m32, out_m32, _ = _run_cli(["run", "muse", "--dry-run"], probe32)
        self.assertEqual(rc_m32, 0)
        self.assertIn("variant: 32gb", out_m32)
        self.assertIn("muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni", out_m32)

        # 2x 16 GB must pick 16gb for qwen3.8-27b (consistent with TP=1) and NOT auto-select TP=2 for 64 GB QFN
        probe_2x16 = TestDoctorProbes()._ubuntu_2x_r9700_probe(vram_gib=16, gpu_count=2)
        rc_2x16, out_2x16, _ = _run_cli(["run", "qwen3.8-27b", "--dry-run"], probe_2x16)
        self.assertEqual(rc_2x16, 0)
        self.assertIn("variant: 16gb", out_2x16)
        rc_qfn, out_qfn, _ = _run_cli(["run", "qwen3.8-flash-next", "--dry-run"], probe_2x16)
        self.assertEqual(rc_qfn, 0)
        self.assertIn("TP=1", out_qfn)

    def test_low_ram_preflight_blocks_tiered_qwen4_fp8ple_and_qfn_and_custom_host_upstream(self) -> None:
        # 16 GiB VRAM + 16 GiB RAM must block qwen4 fp8ple (min_ram_gb=32)
        probe_16ram = TestDoctorProbes()._mint_rtx5070ti_probe(vram_mib=16303)
        probe_16ram._files["/proc/meminfo"] = "MemTotal:       16777216 kB\n"
        with mock.patch.object(cli, "ensure_model_downloaded") as mock_dl:
            rc, _, err = _run_cli(["run", "qwen4", "--variant", "fp8ple", "--no-update-check"], probe_16ram)
            self.assertEqual(rc, 1)
            self.assertIn("requires at least 32 GiB system RAM", err)
            mock_dl.assert_not_called()

        # 2x 32 GiB VRAM + 64 GiB RAM must block qwen3.8-flash-next (min_ram_gb=128)
        probe_64ram = TestDoctorProbes()._ubuntu_2x_r9700_probe(vram_gib=32, gpu_count=2)
        probe_64ram._files["/proc/meminfo"] = "MemTotal:       67108864 kB\n"
        with mock.patch.object(cli, "ensure_model_downloaded") as mock_dl2:
            rc2, _, err2 = _run_cli(["run", "qwen3.8-flash-next", "--no-update-check"], probe_64ram)
            self.assertEqual(rc2, 1)
            self.assertIn("requires at least 128 GiB system RAM", err2)
            mock_dl2.assert_not_called()

        # Custom --host IP propagates directly to radiance --host with native --omni-tools omni_5; bad quote rejected!
        rc3, out3, _ = _run_cli(["run", "muse", "--with-tools", "--host", "192.168.1.50", "--dry-run"], probe_64ram)
        self.assertEqual(rc3, 0)
        self.assertIn("--host 192.168.1.50", out3)
        self.assertIn("--omni-tools omni_5", out3)
        self.assertNotIn("radiance-omni-proxy", out3)

        rc_bad_host, _, err_bh = _run_cli(["run", "muse", "--with-tools", "--host", "127.0.0.1';id;'", "--dry-run"], probe_64ram)
        self.assertEqual(rc_bad_host, 2)
        self.assertIn("Invalid --host", err_bh)

        # 2x 16 GB rig running muse --variant 32gb (TP=1, 32 GB min) must be blocked BEFORE download!
        probe_2x16 = TestDoctorProbes()._ubuntu_2x_r9700_probe(vram_gib=16, gpu_count=2)
        with mock.patch.object(cli, "ensure_model_downloaded") as mock_dl_muse:
            rc_m, _, err_m = _run_cli(["run", "muse", "--variant", "32gb", "--no-update-check"], probe_2x16)
            self.assertEqual(rc_m, 1)
            self.assertIn("TP=1 only provides 16.0 GiB", err_m)
            mock_dl_muse.assert_not_called()

    def test_qwen4_cached_bf16ple_preserved_when_free_disk_below_70gib(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            (mdir / "qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v4.omni").write_bytes(b"cached")
            probe = TestDoctorProbes()._ubuntu_2x_r9700_probe()
            probe._disk_free = 35 * 1024 ** 3  # < 70 GiB remaining after download
            rc, out, _ = _run_cli(["run", "qwen4", "--dry-run", "--models-dir", str(mdir)], probe)
            self.assertEqual(rc, 0)
            self.assertIn("variant: bf16ple", out)

    def test_dry_run_2x32gb_amd_with_tools_and_gemma4_staged_label(self) -> None:
        probe = TestDoctorProbes()._ubuntu_2x_r9700_probe()
        rc, out, err = _run_cli(["run", "nemochonk", "--with-tools", "--dry-run", "--port", "8010"], probe)
        self.assertEqual(rc, 0)
        self.assertIn("TP=2", out)
        self.assertIn("--tp 2", out)
        self.assertNotIn("--entrypoint /bin/sh", out)
        self.assertNotIn("radiance-omni-proxy", out)
        self.assertIn("--omni-tools omni_5", out)
        self.assertIn("--port 8010", out)
        self.assertNotIn("--group-add video", out)
        self.assertNotIn("--group-add render", out)
        self.assertNotIn("--hats-tools-neutral on", out)
        self.assertNotIn("--client-tools-exclusive", out)
        self.assertEqual(err, "")

        # Deprecated --tools-port is accepted as a no-op with a clear stderr migration notice!
        rc_tp, out_tp, err_tp = _run_cli(
            ["run", "nemochonk", "--with-tools", "--dry-run", "--port", "8010", "--tools-port", "8011"], probe
        )
        self.assertEqual(rc_tp, 0)
        self.assertIn("--tools-port is deprecated", err_tp)
        self.assertIn("--omni-tools omni_5", out_tp)
        self.assertNotIn("8011", out_tp)

        rc_g, out_g, _ = _run_cli(["run", "gemma4", "--dry-run"], probe)
        self.assertEqual(rc_g, 0)
        self.assertIn("gemma4-31b-it-w4a8-df-v3.omni", out_g)
        self.assertNotIn("STAGED / LOCAL FILE REQUIRED", out_g)

        # Synthetic unpublished variant still displays STAGED / LOCAL FILE REQUIRED
        staged_manifest = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
        staged_manifest["models"][5]["variants"]["w4a8"]["available_on_hf"] = False
        with mock.patch.object(cli, "load_local_manifest", return_value=staged_manifest):
            rc_gs, out_gs, _ = _run_cli(["run", "gemma4", "--dry-run"], probe)
            self.assertEqual(rc_gs, 0)
            self.assertIn("STAGED / LOCAL FILE REQUIRED", out_gs)


class TestSecurityDownloadAndPreflight(unittest.TestCase):
    def test_plain_sha256_sidecar_cannot_bypass_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            f = mdir / "muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni"
            f.write_bytes(b"tampered-bytes")
            expected = "a" * 64
            # Attacker places a matching plain .sha256 text file next to tampered .omni!
            Path(f"{f}.sha256").write_text(f"{expected}  {f.name}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 verification FAILED"):
                cli.verify_file_sha256(f, expected, allow_sidecar_fastpath=True)

    def test_custom_hf_requires_sha256_or_allow_unverified(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            probe = TestDoctorProbes()._ubuntu_2x_r9700_probe()
            resolved = cli.resolve_model_spec("org/repo:custom-v1.omni", None, cli.EMBEDDED_MANIFEST, {}, mdir, probe)
            with self.assertRaisesRegex(ValueError, "Mandatory SHA-256 verification required"):
                cli.ensure_model_downloaded(resolved, probe, mdir, allow_unverified=False)

    def test_complete_part_file_skips_curl_and_finalizes_and_hf_token_not_in_argv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            payload = b"complete-omni-payload"
            sha = hashlib.sha256(payload).hexdigest()
            target = mdir / "custom-v1.omni"
            part = Path(f"{target}.part")
            part.write_bytes(payload)

            probe = MockProbe(binaries={"curl", "docker"})
            resolved = {
                "source": "catalog",
                "model_id": "custom",
                "filename": "custom-v1.omni",
                "local_path": target,
                "url": "https://huggingface.co/rkcth/Test/resolve/main/custom-v1.omni",
                "size_bytes": len(payload),
                "sha256": sha,
                "available_on_hf": True,
            }
            with mock.patch.object(subprocess, "run") as mock_run:
                out_path = cli.ensure_model_downloaded(resolved, probe, mdir)
                self.assertEqual(out_path, target)
                self.assertTrue(target.is_file())
                self.assertFalse(part.exists())
                self.assertFalse(Path(f"{part}.sha256.json").exists())  # no orphan .part sidecar!
                mock_run.assert_not_called()  # skipped curl cleanly!

            # Oversized .part is discarded and HF_TOKEN passed via stdin (-K -), never in argv!
            target.unlink()
            part.write_bytes(b"X" * (len(payload) + 100))

            def fake_curl(cmd: List[str], input: Any = None, **kwargs: Any) -> Any:
                self.assertNotIn("hf_secret_tok_123", " ".join(cmd))
                self.assertIn("--proto-redir", cmd)
                self.assertIn("-K", cmd)
                self.assertIn('oauth2-bearer = "hf_secret_tok_123"', input)
                part.write_bytes(payload)
                return mock.Mock(returncode=0)

            with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_secret_tok_123"}):
                with mock.patch.object(subprocess, "run", side_effect=fake_curl):
                    out_path2 = cli.ensure_model_downloaded(resolved, probe, mdir)
                    self.assertEqual(out_path2, target)

    def test_same_filename_refresh_atomically_replaces_old_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            old_bytes = b"old-omni-v1"
            new_bytes = b"new-omni-v1-updated"
            new_sha = hashlib.sha256(new_bytes).hexdigest()
            target = mdir / "muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni"
            target.write_bytes(old_bytes)

            probe = MockProbe(binaries={"curl", "docker"})
            resolved = {
                "source": "catalog",
                "model_id": "muse",
                "filename": target.name,
                "local_path": target,
                "url": "https://huggingface.co/rkcth/Muse/resolve/main/" + target.name,
                "size_bytes": len(new_bytes),
                "sha256": new_sha,
                "available_on_hf": True,
            }
            # Without --refresh -> rejected!
            with self.assertRaises(ValueError):
                cli.ensure_model_downloaded(resolved, probe, mdir, refresh=False)

            # With --refresh -> downloads to .part, verifies SHA-256, atomically replaces!
            def fake_curl(cmd: List[str], **kwargs: Any) -> Any:
                Path(f"{target}.part").write_bytes(new_bytes)
                return mock.Mock(returncode=0)

            with mock.patch.object(subprocess, "run", side_effect=fake_curl):
                cli.ensure_model_downloaded(resolved, probe, mdir, refresh=True)
            self.assertEqual(target.read_bytes(), new_bytes)

    def test_preflight_blocks_download_when_docker_missing_and_with_tools_needs_no_python3(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            probe_nodocker = TestDoctorProbes()._ubuntu_2x_r9700_probe(has_docker=False)
            with mock.patch.object(cli, "ensure_model_downloaded") as mock_dl:
                rc, _, err = _run_cli(["run", "muse", "--models-dir", td, "--no-update-check"], probe_nodocker)
                self.assertEqual(rc, 1)
                self.assertIn("Environment prerequisites are not ready", err)
                mock_dl.assert_not_called()

            # In v3.2.0, --with-tools runs natively inside `radiance` on FROM scratch slim images
            # with ZERO python3 / radiance-omni-proxy probe!
            probe_slim = TestDoctorProbes()._ubuntu_2x_r9700_probe()
            model_file = Path(td) / "muse.omni"
            model_file.write_bytes(b"fake")
            captured_cmds: List[List[str]] = []

            def fake_call(cmd: List[str], **kwargs: Any) -> int:
                captured_cmds.append(list(cmd))
                return 0

            with mock.patch.object(cli, "ensure_model_downloaded", return_value=model_file):
                with mock.patch.object(subprocess, "call", side_effect=fake_call):
                    rc2, out2, err2 = _run_cli(
                        ["run", "muse", "--with-tools", "--no-pull", "--no-update-check", "--models-dir", td],
                        probe_slim,
                    )
                    self.assertEqual(rc2, 0, msg=err2)
                    self.assertIn("Native C++ omni_5", out2)
                    self.assertEqual(len(captured_cmds), 1)
                    self.assertIn("--omni-tools", captured_cmds[0])
                    self.assertIn("omni_5", captured_cmds[0])
                    self.assertNotIn("radiance-omni-proxy", " ".join(captured_cmds[0]))


class TestOmniBinaryAndUpdateChecker(unittest.TestCase):
    def test_inspect_omni_enforces_crc_dir_sha_abi_tombstone_and_dict_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            good = d / "good.omni"
            dir_sha = make_synthetic_omni(good, tombstone_first_manifest=True, artifact_semver=None)
            info = cli.inspect_omni_file(good)
            self.assertIsNotNone(info)
            assert info is not None
            self.assertEqual(info["directory_sha256"], dir_sha)
            self.assertEqual(info["artifact_semver"], "0.0.0")  # missing semver defaults to 0.0.0

            bad_crc = d / "bad_crc.omni"
            make_synthetic_omni(bad_crc, corrupt_hdr_crc=True)
            self.assertIsNone(cli.inspect_omni_file(bad_crc))

            bad_dir = d / "bad_dir.omni"
            make_synthetic_omni(bad_dir, corrupt_dir_sha=True)
            self.assertIsNone(cli.inspect_omni_file(bad_dir))

            bad_abi = d / "bad_abi.omni"
            make_synthetic_omni(bad_abi, container_abi=1, hdr_major=2)
            self.assertIsNone(cli.inspect_omni_file(bad_abi))

            bad_json_list = d / "bad_list.omni"
            make_synthetic_omni(bad_json_list, manifest_raw_json=b"[1, 2, 3]")
            self.assertIsNone(cli.inspect_omni_file(bad_json_list))

    def test_incompatible_min_engine_semver_silent_in_quiet_and_shown_in_explicit_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            local_omni = mdir / "muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni"
            make_synthetic_omni(local_omni, artifact_version=1, artifact_semver="3.1.0")

            remote = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
            remote["latest_engine_semver"] = "3.2.0"
            remote["latest_engine_tag"] = "v3.2.0"
            remote["images"]["amd"] = "ghcr.io/rkcth/radiance-omni:v3.2.0"
            remote["images"]["nvidia_blackwell"] = "ghcr.io/rkcth/radiance-omni:blackwell-v3.2.0"
            remote["models"][0]["variants"]["32gb"].update(
                {
                    "filename": "muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni",
                    "artifact_version": 2,
                    "artifact_semver": "3.2.0",
                    "min_engine_semver": "3.2.0",
                    "directory_sha256": "f" * 64,
                }
            )

            probe = cli.SystemProbe()
            with _ManifestHTTPServer(remote) as srv:
                rc_q, out_q, err_q = _run_cli(
                    ["update", "--check", "--quiet", "--manifest-url", srv.url, "--engine-version", "3.1.0", "--models-dir", str(mdir)],
                    probe,
                )
                self.assertEqual(rc_q, 0)
                self.assertEqual(out_q, "")
                self.assertEqual(err_q, "")

                rc_c, out_c, _ = _run_cli(
                    ["update", "--check", "--manifest-url", srv.url, "--engine-version", "3.1.0", "--models-dir", str(mdir)],
                    probe,
                )
                self.assertEqual(rc_c, 0)
                self.assertIn("ENGINE UPDATE", out_c)
                self.assertIn("docker pull ghcr.io/rkcth/radiance-omni:v3.2.0", out_c)
                self.assertIn("does NOT auto-pull", out_c)
                self.assertIn("UNLOCKED AFTER UPGRADING ENGINE", out_c)

    def test_compatible_update_alerts_and_skips_unpublished_gemma4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            make_synthetic_omni(mdir / "muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni", artifact_version=1, artifact_semver="3.1.0")
            make_synthetic_omni(mdir / "gemma4-31b-it-w4a8-df-v2.omni", artifact_version=1, artifact_semver="1.0.0")

            remote = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
            remote["models"][5]["variants"]["w4a8"]["available_on_hf"] = False
            remote["models"][0]["variants"]["32gb"].update(
                {
                    "filename": "muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni",
                    "artifact_version": 2,
                    "artifact_semver": "3.1.1",
                    "min_engine_semver": "3.1.0",
                    "container_abi": 1,
                    "directory_sha256": "a" * 64,
                }
            )
            probe = cli.SystemProbe()
            with _ManifestHTTPServer(remote) as srv:
                rc_q, out_q, _ = _run_cli(
                    ["update", "--check", "--quiet", "--manifest-url", srv.url, "--engine-version", "3.1.0", "--models-dir", str(mdir)],
                    probe,
                )
                self.assertEqual(rc_q, 0)
                self.assertIn("Compatible update ready for muse", out_q)
                self.assertNotIn("gemma4", out_q)

                # Once upgraded -v2.omni coexists with older -v1.omni, ghost alerts are suppressed!
                v2_dir_sha = make_synthetic_omni(
                    mdir / "muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni",
                    artifact_version=2,
                    artifact_semver="3.1.1",
                )
                remote["models"][0]["variants"]["32gb"]["directory_sha256"] = v2_dir_sha
                rc_q2, out_q2, _ = _run_cli(
                    ["update", "--check", "--quiet", "--manifest-url", srv.url, "--engine-version", "3.1.0", "--models-dir", str(mdir)],
                    probe,
                )
                self.assertEqual(rc_q2, 0)
                self.assertEqual(out_q2, "")

        # Simulated v3.1.0 engine host with v3.1.1 manifest:
        # 1) v3.1.1 artifact with min_engine_semver=3.1.0 is offered as a compatible update over local v3.1.0 r1.
        # 2) Future artifact with min_engine_semver=3.1.1 is engine-gated on a v3.1.0 host.
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            make_synthetic_omni(
                mdir / "muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni",
                artifact_version=1,
                artifact_semver="3.1.0",
            )
            make_synthetic_omni(
                mdir / "nemochonk-nano-95b-a7b-iq8r-v1.omni",
                artifact_version=2,
                artifact_semver="3.1.1",
            )
            make_synthetic_omni(
                mdir / "qwen3.8-next-flash-iqr-v4-v2.omni",
                artifact_version=9,
                artifact_semver="2.0.0",
            )
            man_311 = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
            man_311["models"][0]["variants"]["32gb"]["min_engine_semver"] = "3.1.0"
            man_311["models"][1]["variants"]["iq8r"]["min_engine_semver"] = "3.2.0"
            man_311["models"][4]["variants"]["iqr-v4"]["min_engine_semver"] = "3.2.0"
            with _ManifestHTTPServer(man_311) as srv:
                probe = TestDoctorProbes()._ubuntu_2x_r9700_probe()
                rc, out, _ = _run_cli(
                    [
                        "update", "--check", "--json",
                        "--manifest-url", srv.url,
                        "--engine-version", "3.1.0",
                        "--models-dir", str(mdir),
                    ],
                    probe,
                )
                self.assertEqual(rc, 0)
                payload = json.loads(out)
                compat_ids = [u["model_id"] for u in payload["compatible_updates"]]
                gated_ids = [u["model_id"] for u in payload["engine_gated_updates"]]
                self.assertIn("muse", compat_ids)
                self.assertNotIn("nemochonk", compat_ids)
                self.assertIn("nemochonk", gated_ids)
                self.assertIn("qwen3.8-flash-next", gated_ids)

                # Once upgraded to engine 3.2.0, both v3.1.1 NemoChonk (v2) and v2.0.0 QFN (v9) are detected as compatible upgrades!
                rc32, out32, _ = _run_cli(
                    [
                        "update", "--check", "--json",
                        "--manifest-url", srv.url,
                        "--engine-version", "3.2.0",
                        "--models-dir", str(mdir),
                    ],
                    probe,
                )
                self.assertEqual(rc32, 0)
                compat32 = [u["model_id"] for u in json.loads(out32)["compatible_updates"]]
                self.assertIn("nemochonk", compat32)
                self.assertIn("qwen3.8-flash-next", compat32)

    def test_update_never_suggests_downgrade_and_blocks_non_loopback_http(self) -> None:
        self.assertFalse(
            cli._is_remote_newer(
                {"artifact_semver": "3.1.0", "artifact_version": 2, "directory_sha256": "1" * 64},
                {"artifact_semver": "3.1.0", "artifact_version": 1, "directory_sha256": "2" * 64},
            )
        )
        with self.assertRaises(ValueError):
            cli.SystemProbe().fetch_url("http://example.com/omni_manifest.json", timeout=1.0)

    def test_offline_and_malformed_remote_manifest_resilience(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            probe = cli.SystemProbe()
            dead_url = "http://127.0.0.1:1/omni_manifest.json"
            rc_q, out_q, err_q = _run_cli(
                ["update", "--check", "--quiet", "--manifest-url", dead_url, "--models-dir", td],
                probe,
            )
            self.assertEqual(rc_q, 0)
            self.assertEqual(out_q, "")
            self.assertEqual(err_q, "")

            # Malformed remote manifest is handled gracefully without traceback
            with _ManifestHTTPServer({"schema_version": 1, "models": "not-a-list"}) as srv:
                rc_j, out_j, _ = _run_cli(
                    ["update", "--check", "--json", "--manifest-url", srv.url, "--models-dir", td],
                    probe,
                )
                self.assertEqual(rc_j, 0)
                self.assertTrue(json.loads(out_j)["offline"])


class TestInstallScript(unittest.TestCase):
    def test_posix_syntax(self) -> None:
        for script in (INSTALL_SH, SCRIPTS_INSTALL_SH):
            res = subprocess.run(["sh", "-n", str(script)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=f"{script}: {res.stderr}")

    def test_sandbox_from_dir_install_trailing_slash_sha_case_and_uninstall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "custom-bin"
            cache_home = root / "cache"
            models_dir = cache_home / "radiance-omni" / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            dummy_model = models_dir / "keep-me.omni"
            dummy_model.write_bytes(b"precious-weights")

            cli_sha_upper = hashlib.sha256(CLI_PATH.read_bytes()).hexdigest().upper()
            env = os.environ.copy()
            env["XDG_CACHE_HOME"] = str(cache_home)
            env["PATH"] = "/usr/bin:/bin"
            env["RADIANCE_OMNI_CLI_SHA256"] = cli_sha_upper

            res = subprocess.run(
                ["sh", str(SCRIPTS_INSTALL_SH), "--from-dir", str(REPO_ROOT), "--bin-dir", f"{bin_dir}/", "--no-doctor"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            installed = bin_dir / "radiance-omni"
            self.assertTrue(installed.is_file())
            self.assertTrue(os.access(installed, os.X_OK))
            self.assertTrue((cache_home / "radiance-omni" / "omni_manifest.json").is_file())
            self.assertIn(f'export PATH="{bin_dir}:$PATH"', res.stdout)

            # Re-install with bin_dir on PATH -> no PATH warning
            env_on_path = env.copy()
            env_on_path["PATH"] = f"{bin_dir}:/usr/bin:/bin"
            res2 = subprocess.run(
                ["sh", str(INSTALL_SH), "--from-dir", str(REPO_ROOT), "--bin-dir", f"{bin_dir}/", "--no-doctor"],
                env=env_on_path,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res2.returncode, 0, msg=res2.stderr)
            self.assertNotIn("not currently on your PATH", res2.stdout)

            ver = subprocess.run([str(installed), "--version"], env=env_on_path, capture_output=True, text=True, check=False)
            self.assertEqual(ver.returncode, 0, msg=ver.stderr)
            self.assertIn("radiance-omni 3.4.0", ver.stdout)

            un = subprocess.run(
                ["sh", str(INSTALL_SH), "--bin-dir", str(bin_dir), "--uninstall"],
                env=env_on_path,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(un.returncode, 0, msg=un.stderr)
            self.assertFalse(installed.exists())
            self.assertFalse((cache_home / "radiance-omni" / "omni_manifest.json").exists())
            self.assertTrue(dummy_model.is_file())

    def test_install_rejects_unsafe_version_ref_and_unset_home_handled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = subprocess.run(
                ["sh", str(INSTALL_SH), "--version", "../evil", "--bin-dir", td, "--no-doctor"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("unsafe --version", res.stderr)

            env_no_home = {"PATH": "/usr/bin:/bin"}
            res_nh = subprocess.run(
                ["sh", str(INSTALL_SH), "--no-doctor"],
                env=env_no_home,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res_nh.returncode, 0)
            self.assertIn("HOME is unset", res_nh.stderr)

    def test_install_rejects_empty_option_values(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cases = [
                (["--from-dir=", "--bin-dir", td, "--no-doctor"], "--from-dir cannot be empty"),
                (["--from-dir", "", "--bin-dir", td, "--no-doctor"], "--from-dir cannot be empty"),
                (["--bin-dir=", "--from-dir", str(REPO_ROOT), "--no-doctor"], "--bin-dir cannot be empty"),
                (["--bin-dir", "", "--from-dir", str(REPO_ROOT), "--no-doctor"], "--bin-dir cannot be empty"),
                (["--version=", "--from-dir", str(REPO_ROOT), "--bin-dir", td, "--no-doctor"], "--version cannot be empty"),
            ]
            for extra_args, expected_err in cases:
                res = subprocess.run(
                    ["sh", str(INSTALL_SH)] + extra_args,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(res.returncode, 0, msg=f"args={extra_args}")
                self.assertIn(expected_err, res.stderr, msg=f"args={extra_args}")


class TestNativeRuntimeAndDeltaPatch(unittest.TestCase):
    """Tests for Pillar 1 (native zero-Docker runtime + install.sh) and Pillar 2 (patches[] + update --apply)."""

    def test_manifest_patches_and_native_bundles_validation(self) -> None:
        m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        # Additive-safe patches[] present on every variant
        for model in m["models"]:
            for vkey, vdata in model["variants"].items():
                self.assertIn("patches", vdata, msg=f"{model['id']}/{vkey} missing patches[]")
                self.assertIsInstance(vdata["patches"], list)

        # Valid patch entry + native_bundles accepted
        m_copy = json.loads(json.dumps(m))
        m_copy["native_bundles"] = {
            "cuda12": {
                "url": "https://github.com/rkcth/radiance-omni/releases/download/v3.2.0/radiance-omni-v3.2.0-linux-x86_64-cuda12.tar.zst",
                "sha256": "a" * 64,
            }
        }
        m_copy["models"][0]["variants"]["32gb"]["patches"] = [
            {
                "filename": "muse-v1-to-v2.omnipatch",
                "url": "https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni/resolve/main/muse-v1-to-v2.omnipatch",
                "size_bytes": 420000,
                "sha256": "b" * 64,
                "from_artifact_version": 1,
                "to_artifact_version": 2,
                "from_dir_sha256": "c" * 64,
                "to_dir_sha256": "d" * 64,
                "min_engine_semver": "3.2.0",
                "container_abi": 1,
            }
        ]
        cli.validate_manifest(m_copy)

        # Reject path traversal in patch filename, non-HTTPS URL, and >64 MiB patch size
        bad_name = json.loads(json.dumps(m_copy))
        bad_name["models"][0]["variants"]["32gb"]["patches"][0]["filename"] = "../evil.omnipatch"
        with self.assertRaises(ValueError):
            cli.validate_manifest(bad_name)

        bad_url = json.loads(json.dumps(m_copy))
        bad_url["models"][0]["variants"]["32gb"]["patches"][0]["url"] = "http://example.com/a.omnipatch"
        with self.assertRaises(ValueError):
            cli.validate_manifest(bad_url)

        bad_size = json.loads(json.dumps(m_copy))
        bad_size["models"][0]["variants"]["32gb"]["patches"][0]["size_bytes"] = 65 * 1024 * 1024
        with self.assertRaises(ValueError):
            cli.validate_manifest(bad_size)

    def test_native_discovery_realpath_and_doctor_downgrades_docker_to_info(self) -> None:
        probe = MockProbe(
            files={
                "/etc/os-release": 'ID=ubuntu\nPRETTY_NAME="Ubuntu 22.04.5 LTS"\nVERSION_CODENAME=jammy\n',
                "/proc/meminfo": "MemTotal:       67108864 kB\n",
            },
            existing_paths={
                "/opt/radiance-omni/bin/radiance",
                "/opt/radiance-omni/bin/omni-cvec",
                "/opt/radiance-omni/share/radiance/kernels/libbw.so",
            },
            binaries={"nvidia-smi"},  # NO docker and NO nvidia-ctk!
            cmd_outputs={
                "nvidia-smi": cli.CmdResult(0, "NVIDIA GeForce RTX 5090, 32768, 570.124, 12.0\n"),
            },
        )
        eng = cli._discover_native_engine(probe)
        self.assertIsNotNone(eng)
        assert eng is not None
        self.assertEqual(eng["backend"], "nvidia")
        self.assertEqual(str(eng["radiance"]), "/opt/radiance-omni/bin/radiance")

        with tempfile.TemporaryDirectory() as td:
            rep = cli.run_doctor_probe(probe, Path(td), check_registry=False)
            checks = {c["name"]: c for c in rep["checks"]}
            self.assertEqual(checks["native_runtime"]["status"], "PASS")
            self.assertEqual(checks["docker"]["status"], "INFO")
            self.assertEqual(checks["nvidia_container_toolkit"]["status"], "INFO")
            self.assertEqual(rep["overall"], "PASS")

            # Dry-run auto-prefers native runtime without requiring Docker!
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["run", "muse", "--dry-run", "--with-tools", "--models-dir", td], probe=probe)
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("native (zero-Docker)", out)
            self.assertIn("/opt/radiance-omni/bin/radiance", out)
            self.assertIn("--omni-tools omni_5", out)

            # Explicit --runtime docker overrides native auto-preference
            buf_d = io.StringIO()
            with redirect_stdout(buf_d):
                rc_d = cli.main(["run", "muse", "--dry-run", "--runtime", "docker", "--models-dir", td], probe=probe)
            self.assertEqual(rc_d, 0)
            self.assertIn("docker run", buf_d.getvalue())

            # Backend mismatch: --backend cpu does NOT auto-select an nvidia native bundle
            buf_cpu = io.StringIO()
            with redirect_stdout(buf_cpu):
                rc_cpu = cli.main(["run", "muse", "--dry-run", "--backend", "cpu", "--models-dir", td], probe=probe)
            self.assertEqual(rc_cpu, 0)
            self.assertIn("docker run", buf_cpu.getvalue())

            # --detach in native mode fails cleanly with exit 2
            err_det = io.StringIO()
            with redirect_stderr(err_det):
                rc_det = cli.main(["run", "muse", "--dry-run", "--detach", "--models-dir", td], probe=probe)
            self.assertEqual(rc_det, 2)
            self.assertIn("--detach is only supported", err_det.getvalue())

    def test_amd_uaccess_first_vs_sg_render_shlex_join(self) -> None:
        rad_bin = Path("/opt/radiance-omni/bin/radiance")
        model = Path("/tmp/model with spaces'quote.omni")

        # 1. uaccess already grants /dev/kfd rw -> direct exec, ZERO sg wrapper!
        p_uaccess = MockProbe(rw_paths={"/dev/kfd"}, configured_groups=["users"], is_tty=False)
        cmd = cli.build_native_run_command(rad_bin, model, "amd", 8000, 1, True, "127.0.0.1", p_uaccess)
        self.assertEqual(cmd[0], str(rad_bin))
        self.assertIn("--omni-tools", cmd)

        # 2. /dev/kfd EACCES + render in configured_groups + TTY -> sg render -c shlex.join(cmd)
        p_sg = MockProbe(rw_paths=set(), configured_groups=["render", "video"], is_tty=True)
        cmd_sg = cli.build_native_run_command(rad_bin, model, "amd", 8000, 1, False, "127.0.0.1", p_sg)
        self.assertEqual(cmd_sg[:3], ["sg", "render", "-c"])
        # Confirm shell-safe quoting preserved the spaces and single quote without injection
        parsed = shlex.split(cmd_sg[3])
        self.assertEqual(parsed[0], str(rad_bin))
        self.assertEqual(parsed[1], str(model.resolve()))

        # 3. /dev/kfd EACCES + non-TTY -> fail cleanly without hanging!
        p_notty = MockProbe(rw_paths=set(), configured_groups=["render"], is_tty=False)
        with self.assertRaises(RuntimeError):
            cli.build_native_run_command(rad_bin, model, "amd", 8000, 1, False, "127.0.0.1", p_notty)

    def test_update_apply_cross_filename_v1_to_v2_native_and_docker(self) -> None:
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as cache_td:
            mdir = Path(td)
            v1_path = mdir / "muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni"
            v2_path = mdir / "muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni"
            v1_dir_sha = make_synthetic_omni(v1_path, artifact_version=2, artifact_semver="3.1.1")

            # Prepare valid v2 target bytes that our mock omni-cvec will emit at the `-o` path
            v2_stage = Path(cache_td) / "stage_v2.omni"
            v2_dir_sha = make_synthetic_omni(v2_stage, artifact_version=3, artifact_semver="3.2.0")
            v2_bytes = v2_stage.read_bytes()
            v2_whole_sha = hashlib.sha256(v2_bytes).hexdigest()

            patch_bytes = b"OMNIPTC1_CROSS_FILENAME_V1_TO_V2"
            patch_sha = hashlib.sha256(patch_bytes).hexdigest()
            patch_url = "https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni/resolve/main/patches/muse-v1_to_v2.omnipatch"
            manifest_url = "https://raw.githubusercontent.com/rkcth/radiance-omni/main/docs/omni_manifest.json"

            remote_manifest = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
            v32 = remote_manifest["models"][0]["variants"]["32gb"]
            v32["filename"] = v2_path.name
            v32["artifact_version"] = 3
            v32["artifact_semver"] = "3.2.0"
            v32["min_engine_semver"] = "3.2.0"
            v32["size_bytes"] = len(v2_bytes)
            v32["sha256"] = v2_whole_sha
            v32["directory_sha256"] = v2_dir_sha
            v32["patches"] = [
                {
                    "filename": "muse-v1_to_v2.omnipatch",
                    "url": patch_url,
                    "size_bytes": len(patch_bytes),
                    "sha256": patch_sha,
                    "from_artifact_version": 2,
                    "to_artifact_version": 3,
                    "from_dir_sha256": v1_dir_sha,
                    "to_dir_sha256": v2_dir_sha,
                    "min_engine_semver": "3.2.0",
                    "container_abi": 1,
                }
            ]

            cvec_json = json.dumps({
                "ok": True,
                "final_whole_file_sha256": v2_whole_sha,
                "final_directory_sha256": v2_dir_sha,
            })

            class WritingMockProbe(MockProbe):
                def run_cmd(self, argv, timeout=5.0, *, env=None, preexec_fn=None):
                    self.recorded_cmds.append(list(argv))
                    if "-o" in argv:
                        out_arg = argv[argv.index("-o") + 1]
                        out_file = mdir / Path(out_arg).name
                        out_file.write_bytes(v2_bytes)
                    return cli.CmdResult(0, cvec_json, "")

            probe_native = WritingMockProbe(
                existing_paths={
                    "/opt/radiance-omni/bin/radiance",
                    "/opt/radiance-omni/bin/omni-cvec",
                    "/opt/radiance-omni/share/radiance/kernels/libbw.so",
                },
                fetched_urls={
                    manifest_url: json.dumps(remote_manifest).encode("utf-8"),
                    patch_url: patch_bytes,
                },
            )
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td}):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli.main(
                        ["update", "--apply", "--json", "muse", "--manifest-url", manifest_url, "--models-dir", str(mdir)],
                        probe=probe_native,
                    )
                self.assertEqual(rc, 0)
                jout = json.loads(buf.getvalue())
                self.assertEqual(len(jout["applied"]), 1)
                self.assertEqual(jout["applied"][0]["target"], str(v2_path.resolve()))
                self.assertTrue(v2_path.is_file())
                self.assertEqual(cli._read_verified_sidecar_sha256(v2_path), v2_whole_sha)
                # Confirm `-o <v2_path>` was passed to omni-cvec
                native_cmd = probe_native.recorded_cmds[0]
                self.assertIn("-o", native_cmd)
                self.assertEqual(native_cmd[native_cmd.index("-o") + 1], str(v2_path.resolve()))

                # Subsequent update --check --quiet must be silent even with v1 still on disk
                buf_q = io.StringIO()
                with redirect_stdout(buf_q):
                    rc_q = cli.main(
                        ["update", "--check", "--quiet", "--manifest-url", manifest_url, "--models-dir", str(mdir)],
                        probe=probe_native,
                    )
                self.assertEqual(rc_q, 0)
                self.assertEqual(buf_q.getvalue(), "")

                # And `run muse --dry-run` on 32 GB GPU resolves the upgraded v2 file directly
                probe32 = TestDoctorProbes()._ubuntu_2x_r9700_probe(vram_gib=32, gpu_count=1)
                rc_r, out_r, _ = _run_cli(["run", "muse", "--dry-run", "--models-dir", str(mdir)], probe32)
                self.assertEqual(rc_r, 0)
                self.assertIn(v2_path.name, out_r)

                # Also verify Docker fallback passes `-o /models/<v2_name>` when renaming
                v2_path.unlink()
                cli._sidecar_path(v2_path).unlink(missing_ok=True)
                probe_docker = WritingMockProbe(
                    binaries={"docker"},
                    fetched_urls={
                        manifest_url: json.dumps(remote_manifest).encode("utf-8"),
                        patch_url: patch_bytes,
                    },
                )
                buf_d = io.StringIO()
                with redirect_stdout(buf_d):
                    rc_d = cli.main(
                        ["update", "--apply", "muse", "--runtime", "docker", "--manifest-url", manifest_url, "--models-dir", str(mdir)],
                        probe=probe_docker,
                    )
                self.assertEqual(rc_d, 0)
                self.assertTrue(v2_path.is_file())
                dcmd = probe_docker.recorded_cmds[0]
                self.assertIn("-o", dcmd)
                self.assertEqual(dcmd[dcmd.index("-o") + 1], f"/models/{v2_path.name}")

    def test_update_apply_native_and_docker_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as cache_td:
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td}):
                return self._run_update_apply_native_and_docker_fallback(Path(td))

    def _run_update_apply_native_and_docker_fallback(self, mdir: Path) -> None:
        if True:
            # Build a minimal valid synthetic local .omni v1 container
            local_omni = mdir / "muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni"
            man_bytes = json.dumps({
                "format": "omni",
                "artifact_version": 1,
                "artifact_semver": "3.1.0",
                "model_name": "Muse",
            }).encode("utf-8")
            man_off = 4096
            man_pad = 4096
            man_sha = hashlib.sha256(man_bytes).digest()
            sec_entry = struct.pack(
                "<II48sIIQQQQ32s",
                cli.OMNI_SEC_MANIFEST,
                1,
                b"manifest".ljust(48, b"\x00"),
                1,
                0,
                man_off,
                len(man_bytes),
                man_pad,
                1,
                man_sha,
            )
            dir_off = man_off + man_pad
            ftr_prefix = struct.pack("<8sHHIQII", cli.OMNI_FOOTER_MAGIC, 1, 0, 1, dir_off, 128, 1)
            dir_sha = hashlib.sha256(ftr_prefix + sec_entry).digest()
            footer = ftr_prefix + dir_sha
            footer_off = dir_off + 128
            hdr_prefix = struct.pack("<8sHHIIIQQQQ", cli.OMNI_MAGIC, 1, 0, 1, 0, 4096, 1766500000, 0, 0, footer_off)
            hdr_crc = zlib.crc32(hdr_prefix) & 0xFFFFFFFF
            hdr = hdr_prefix + struct.pack("<II", hdr_crc, 0)
            blob = bytearray(footer_off + 64)
            blob[0:64] = hdr
            blob[man_off : man_off + len(man_bytes)] = man_bytes
            blob[dir_off : dir_off + 128] = sec_entry
            blob[footer_off : footer_off + 64] = footer
            local_omni.write_bytes(bytes(blob))

            patch_bytes = b"OMNIPTC1_SYNTHETIC_PATCH_PAYLOAD"
            patch_sha = hashlib.sha256(patch_bytes).hexdigest()
            patch_url = "https://huggingface.co/rkcth/Muse/resolve/main/muse-v1-to-v2.omnipatch"
            manifest_url = "https://raw.githubusercontent.com/rkcth/radiance-omni/main/docs/omni_manifest.json"
            new_whole_sha = "e" * 64

            remote_manifest = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
            remote_manifest["latest_engine_semver"] = "3.2.0"
            v32 = remote_manifest["models"][0]["variants"]["32gb"]
            v32["filename"] = local_omni.name
            v32["artifact_version"] = 2
            v32["artifact_semver"] = "3.2.0"
            v32["min_engine_semver"] = "3.1.0"
            v32["sha256"] = new_whole_sha
            v32["directory_sha256"] = "f" * 64
            v32["patches"] = [
                {
                    "filename": "muse-v1-to-v2.omnipatch",
                    "url": patch_url,
                    "size_bytes": len(patch_bytes),
                    "sha256": patch_sha,
                    "from_artifact_version": 1,
                    "to_artifact_version": 2,
                    "from_dir_sha256": dir_sha.hex(),
                    "to_dir_sha256": "f" * 64,
                    "min_engine_semver": "3.1.0",
                    "container_abi": 1,
                }
            ]

            # 1. Native omni-cvec patch --json path + sidecar write + --json output
            cvec_json = json.dumps({
                "ok": True,
                "final_whole_file_sha256": new_whole_sha,
                "final_directory_sha256": "f" * 64,
            })
            probe_native = MockProbe(
                existing_paths={
                    "/opt/radiance-omni/bin/radiance",
                    "/opt/radiance-omni/bin/omni-cvec",
                    "/opt/radiance-omni/share/radiance/kernels/libbw.so",
                },
                fetched_urls={
                    manifest_url: json.dumps(remote_manifest).encode("utf-8"),
                    patch_url: patch_bytes,
                },
                cmd_outputs={
                    "/opt/radiance-omni/bin/omni-cvec": cli.CmdResult(0, cvec_json, ""),
                },
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(
                    ["update", "--apply", "--json", "muse", "--manifest-url", manifest_url, "--models-dir", str(mdir)],
                    probe=probe_native,
                )
            self.assertEqual(rc, 0)
            jout = json.loads(buf.getvalue())
            self.assertEqual(len(jout["applied"]), 1)
            self.assertEqual(jout["applied"][0]["final_whole_file_sha256"], new_whole_sha)
            # Sidecar written directly from omni-cvec patch JSON without re-hashing
            self.assertEqual(cli._read_verified_sidecar_sha256(local_omni), new_whole_sha)
            # Clear sidecar so step 2 sees v1 as pending again
            cli._sidecar_path(local_omni).unlink()

            # 2. Docker fallback includes mandatory --network none --user uid:gid --ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0
            probe_docker = MockProbe(
                binaries={"docker"},
                fetched_urls={
                    manifest_url: json.dumps(remote_manifest).encode("utf-8"),
                    patch_url: patch_bytes,
                },
                cmd_outputs={
                    "docker": cli.CmdResult(0, cvec_json, ""),
                },
            )
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli.main(
                    ["update", "--apply", "muse", "--runtime", "docker",
                     "--manifest-url", manifest_url, "--models-dir", str(mdir)],
                    probe=probe_docker,
                )
            self.assertEqual(rc2, 0)
            docker_calls = [c for c in probe_docker.recorded_cmds if c and c[0] == "docker"]
            self.assertEqual(len(docker_calls), 1)
            dcmd = docker_calls[0]
            self.assertIn("--network", dcmd)
            self.assertIn("none", dcmd)
            self.assertIn("--user", dcmd)
            self.assertIn("--ulimit", dcmd)
            self.assertIn("core=0:0", dcmd)
            self.assertIn("HSA_ENABLE_COREDUMP=0", dcmd)
            self.assertIn("omni-cvec", dcmd)

            # 3. Mismatched patched whole-file SHA-256 fails closed!
            cli._sidecar_path(local_omni).unlink()
            bad_cvec_json = json.dumps({
                "ok": True,
                "final_whole_file_sha256": "1" * 64,
                "final_directory_sha256": "f" * 64,
            })
            probe_bad = MockProbe(
                existing_paths={
                    "/opt/radiance-omni/bin/radiance",
                    "/opt/radiance-omni/bin/omni-cvec",
                    "/opt/radiance-omni/share/radiance/kernels/libbw.so",
                },
                fetched_urls={
                    manifest_url: json.dumps(remote_manifest).encode("utf-8"),
                    patch_url: patch_bytes,
                },
                cmd_outputs={
                    "/opt/radiance-omni/bin/omni-cvec": cli.CmdResult(0, bad_cvec_json, ""),
                },
            )
            err_bad = io.StringIO()
            with redirect_stderr(err_bad):
                rc_bad = cli.main(
                    ["update", "--apply", "muse", "--manifest-url", manifest_url, "--models-dir", str(mdir)],
                    probe=probe_bad,
                )
            self.assertEqual(rc_bad, 1)
            self.assertIn("whole-file SHA-256 mismatch", err_bad.getvalue())

            # 4. Non-JSON / empty stdout from omni-cvec fails CLOSED (never reported as applied)!
            probe_empty = MockProbe(
                existing_paths={
                    "/opt/radiance-omni/bin/radiance",
                    "/opt/radiance-omni/bin/omni-cvec",
                    "/opt/radiance-omni/share/radiance/kernels/libbw.so",
                },
                fetched_urls={
                    manifest_url: json.dumps(remote_manifest).encode("utf-8"),
                    patch_url: patch_bytes,
                },
                cmd_outputs={
                    "/opt/radiance-omni/bin/omni-cvec": cli.CmdResult(0, "", ""),
                },
            )
            err_empty = io.StringIO()
            with redirect_stderr(err_empty):
                rc_empty = cli.main(
                    ["update", "--apply", "muse", "--manifest-url", manifest_url, "--models-dir", str(mdir)],
                    probe=probe_empty,
                )
            self.assertEqual(rc_empty, 1)
            self.assertIn("invalid JSON", err_empty.getvalue())

    def test_install_sh_native_tarball_atomic_swap_ownership_and_rollback(self) -> None:
        if not shutil.which("zstd"):
            self.skipTest("zstd not installed on host")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            data_dir = root / "share" / "radiance-omni"

            def make_fake_tarball(ver: str) -> Tuple[Path, str]:
                stage = root / f"stage_{ver}"
                top = stage / f"radiance-omni-v{ver}-cuda12"
                (top / "bin").mkdir(parents=True, exist_ok=True)
                for b in ("radiance", "rad-info", "cos_exec_cli", "omni-cvec"):
                    p = top / "bin" / b
                    p.write_text(f"#!/bin/sh\necho {b}-{ver}\n", encoding="utf-8")
                    p.chmod(0o755)
                (top / "bin" / "radiance-omni").write_text("#!/usr/bin/env python3\nprint('ok')\n", encoding="utf-8")
                (top / "bin" / "radiance-omni").chmod(0o755)
                out_tar = root / f"radiance-omni-v{ver}-linux-x86_64-cuda12.tar.zst"
                subprocess.run(
                    ["tar", "-C", str(stage), "-I", "zstd -1", "-cf", str(out_tar), top.name],
                    check=True,
                )
                sha = hashlib.sha256(out_tar.read_bytes()).hexdigest()
                return out_tar, sha

            tar1, sha1 = make_fake_tarball("3.2.0")
            tar2, sha2 = make_fake_tarball("3.2.1")

            # Ownership protection: pre-existing user regular binary in bin_dir must NOT be clobbered,
            # and preflight rejection must leave data_dir/current untouched!
            bin_dir.mkdir(parents=True, exist_ok=True)
            user_bin = bin_dir / "radiance"
            user_bin.write_text("#!/bin/sh\necho user-owned\n", encoding="utf-8")
            user_bin.chmod(0o755)

            res_block = subprocess.run(
                [
                    "sh", str(INSTALL_SH), "--tarball", str(tar1), "--sha256", sha1,
                    "--bin-dir", str(bin_dir), "--data-dir", str(data_dir), "--no-doctor",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(res_block.returncode, 0)
            self.assertIn("refusing to overwrite", res_block.stderr)
            self.assertFalse((data_dir / "current").exists())

            # Remote custom HTTPS tarball without --sha256 is rejected fail-closed!
            res_unver = subprocess.run(
                [
                    "sh", str(INSTALL_SH), "--tarball", "https://example.com/custom.tar.zst",
                    "--bin-dir", str(bin_dir), "--data-dir", str(data_dir), "--no-doctor",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(res_unver.returncode, 0)
            self.assertIn("unverified remote tarball", res_unver.stderr)

            # Remove user radiance file, place a prior managed CLI radiance-omni -> native upgrade succeeds seamlessly!
            user_bin.unlink()
            (bin_dir / "radiance-omni").write_text("#!/usr/bin/env python3\n# OMNI-ONLY — DO NOT UPSTREAM\n", encoding="utf-8")
            (bin_dir / "radiance-omni").chmod(0o755)
            res1 = subprocess.run(
                [
                    "sh", str(INSTALL_SH), "--tarball", str(tar1), "--sha256", sha1,
                    "--bin-dir", str(bin_dir), "--data-dir", str(data_dir), "--no-doctor",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res1.returncode, 0, msg=res1.stderr)
            self.assertEqual(os.readlink(data_dir / "current"), "v3.2.0-cuda12")
            self.assertTrue((bin_dir / "radiance").is_symlink())
            self.assertTrue((bin_dir / "radiance-omni").is_symlink())
            self.assertTrue((bin_dir / "omni-cvec").is_symlink())
            self.assertTrue((data_dir / ".radiance-omni-managed").is_file())

            # Upgrade to v3.2.1 -> records previous symlink & swaps current atomically
            # Pre-existing manual backup dir inside DATA_DIR containing bin/radiance MUST NEVER be deleted!
            manual_backup = data_dir / "manual-backup"
            (manual_backup / "bin").mkdir(parents=True, exist_ok=True)
            (manual_backup / "bin" / "radiance").write_text("#!/bin/sh\necho backup\n", encoding="utf-8")
            (manual_backup / "bin" / "radiance").chmod(0o755)
            res2 = subprocess.run(
                [
                    "sh", str(INSTALL_SH), "--tarball", str(tar2), "--sha256", sha2,
                    "--bin-dir", str(bin_dir), "--data-dir", str(data_dir), "--no-doctor",
                ],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res2.returncode, 0, msg=res2.stderr)
            self.assertEqual(os.readlink(data_dir / "current"), "v3.2.1-cuda12")
            self.assertEqual(os.readlink(data_dir / "previous"), "v3.2.0-cuda12")
            self.assertTrue((manual_backup / "bin" / "radiance").is_file())

            # --rollback atomically switches current back to v3.2.0-cuda12
            res_rb = subprocess.run(
                ["sh", str(INSTALL_SH), "--rollback", "--bin-dir", str(bin_dir), "--data-dir", str(data_dir)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res_rb.returncode, 0, msg=res_rb.stderr)
            self.assertEqual(os.readlink(data_dir / "current"), "v3.2.0-cuda12")

            # --uninstall removes ONLY installer-owned generations, preserving manual-backup!
            res_un_managed = subprocess.run(
                ["sh", str(INSTALL_SH), "--uninstall", "--bin-dir", str(bin_dir), "--data-dir", str(data_dir)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res_un_managed.returncode, 0, msg=res_un_managed.stderr)
            self.assertFalse((data_dir / "v3.2.0-cuda12").exists())
            self.assertFalse((data_dir / "v3.2.1-cuda12").exists())
            self.assertTrue((manual_backup / "bin" / "radiance").is_file())

            # --uninstall NEVER deletes an unmarked arbitrary user --data-dir!
            unmarked = root / "precious_user_dir"
            unmarked.mkdir()
            (unmarked / "keep.txt").write_text("do not delete\n", encoding="utf-8")
            res_safe = subprocess.run(
                ["sh", str(INSTALL_SH), "--uninstall", "--bin-dir", str(bin_dir), "--data-dir", str(unmarked)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res_safe.returncode, 0, msg=res_safe.stderr)
            self.assertTrue((unmarked / "keep.txt").is_file())

    def test_native_heterogeneous_nvidia_env_and_tools_port_noop(self) -> None:
        # Mixed RTX 3090 (sm_86, unsupported) + RTX 4090 (sm_89, supported) with native bundle
        probe = MockProbe(
            files={
                "/etc/os-release": 'ID=ubuntu\nPRETTY_NAME="Ubuntu 22.04.5 LTS"\nVERSION_CODENAME=jammy\n',
                "/proc/meminfo": "MemTotal:       67108864 kB\n",
            },
            existing_paths={
                "/opt/radiance-omni/bin/radiance",
                "/opt/radiance-omni/bin/omni-cvec",
                "/opt/radiance-omni/share/radiance/kernels/libbw.so",
            },
            binaries={"nvidia-smi"},
            cmd_outputs={
                "nvidia-smi": cli.CmdResult(
                    0,
                    "NVIDIA GeForce RTX 3090, 24576, 570.124, 8.6\n"
                    "NVIDIA GeForce RTX 4090, 24576, 570.124, 8.9\n",
                ),
            },
        )
        # 1. _build_native_env preserves PCI_BUS_ID ordering and explicit/auto CUDA_VISIBLE_DEVICES
        env_nv = cli._build_native_env(
            Path("/opt/radiance-omni/bin/radiance"),
            backend="nvidia",
            cuda_visible_devices="1",
        )
        self.assertEqual(env_nv.get("CUDA_DEVICE_ORDER"), "PCI_BUS_ID")
        self.assertEqual(env_nv.get("CUDA_VISIBLE_DEVICES"), "1")

        env_empty = cli._build_native_env(
            Path("/opt/radiance-omni/bin/radiance"),
            backend="nvidia",
            cuda_visible_devices="",
        )
        self.assertEqual(env_empty.get("CUDA_VISIBLE_DEVICES"), "")

        # 2. Native --dry-run displays CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
        #    and accepts deprecated --tools-port as a no-op (exit 0 + stderr notice, not exit 2!)
        with tempfile.TemporaryDirectory() as td:
            rc, out, err = _run_cli(
                ["run", "muse", "--dry-run", "--with-tools", "--tools-port", "8011", "--models-dir", td],
                probe,
            )
            self.assertEqual(rc, 0, msg=err)
            self.assertIn("native (zero-Docker)", out)
            self.assertIn("CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1", out)
            self.assertIn("--omni-tools omni_5", out)
            self.assertIn("--tools-port is deprecated", err)


class TestWorkloadProfilesAndManifestCache(unittest.TestCase):
    """Comprehensive tests for v3.3.0 data-driven workload profiles, cached manifest fetch, and user overrides."""

    def _hw_probe(self, *, vram_gib: int, gpu_count: int = 1, ram_gib: int = 128, backend: str = "amd") -> MockProbe:
        if backend == "nvidia":
            p = TestDoctorProbes()._mint_rtx5070ti_probe(
                vram_mib=vram_gib * 1024, gpu_count=gpu_count, driver="570.124.04", cc="12.0"
            )
            p._files["/proc/meminfo"] = f"MemTotal:       {ram_gib * 1024 * 1024} kB\n"
            return p
        p = TestDoctorProbes()._ubuntu_2x_r9700_probe(vram_gib=vram_gib, gpu_count=gpu_count)
        p._files["/proc/meminfo"] = f"MemTotal:       {ram_gib * 1024 * 1024} kB\n"
        return p

    def test_manifest_schema_v2_and_all_four_profiles_validated(self) -> None:
        disk_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(disk_manifest["schema_version"], 1)
        self.assertEqual(disk_manifest["manifest_schema_version"], 2)
        self.assertEqual(disk_manifest, cli.EMBEDDED_MANIFEST)
        self.assertEqual(
            set(disk_manifest["profiles"].keys()),
            {"balanced", "quality", "multi-agent", "long-context"},
        )
        # Anti-benchmaxxing guard: manifest rejecting hats-tools-neutral=on & client-tools-exclusive
        for bad_flag, bad_val in (("hats-tools-neutral", "on"), ("client-tools-exclusive", "true")):
            bad_m = json.loads(json.dumps(disk_manifest))
            bad_m["profiles"]["multi-agent"]["common_flags"][bad_flag] = bad_val
            with self.assertRaises(ValueError):
                cli.validate_manifest(bad_m)

        # Reject unsafe flag keys or control chars in profile_overrides
        bad_key = json.loads(json.dumps(disk_manifest))
        bad_key["models"][0]["variants"]["32gb"]["profile_overrides"]["quality"]["flags"]["../evil"] = "1"
        with self.assertRaises(ValueError):
            cli.validate_manifest(bad_key)

    def test_cached_manifest_refresh_ttl_offline_and_corrupt_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as cache_td:
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td}, clear=False):
                os.environ.pop("RADIANCE_OMNI_OFFLINE", None)
                remote = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
                remote["updated_at"] = "2099-01-01"
                # Add a brand-new model strictly via JSON manifest (zero engine rebuilds!)
                new_model = json.loads(json.dumps(remote["models"][0]))
                new_model["id"] = "nova-test-40b"
                new_model["aliases"] = ["nova-test-40b", "nova"]
                new_model["name"] = "Nova-Test-40B"
                new_model["variants"] = {"32gb": json.loads(json.dumps(remote["models"][0]["variants"]["32gb"]))}
                new_model["variants"]["32gb"]["filename"] = "nova-test-40b-v1.omni"
                new_model["variants"]["32gb"]["min_engine_version"] = "3.2.0"
                new_model["variants"]["32gb"]["min_engine_semver"] = "3.2.0"
                new_model["variants"]["32gb"]["profile_overrides"] = {
                    "quality": {"flags": {"kv-cache-dtype": "bf16", "max-num-seqs": 2}}
                }
                remote["models"].append(new_model)

                with _ManifestHTTPServer(remote) as srv:
                    probe = cli.SystemProbe()
                    # 1. --offline skips network completely and returns embedded manifest
                    m_off, meta_off = cli.load_manifest_with_refresh(probe, srv.url, offline=True)
                    self.assertEqual(meta_off["source"], "embedded")
                    self.assertNotIn("nova-test-40b", [m["id"] for m in m_off["models"]])

                    # 2. Online fetch populates XDG_CACHE_HOME/radiance-omni/manifest.json
                    m_rem, meta_rem = cli.load_manifest_with_refresh(probe, srv.url, offline=False)
                    self.assertEqual(meta_rem["source"], "remote")
                    self.assertTrue(meta_rem["refreshed"])
                    self.assertIn("nova-test-40b", [m["id"] for m in m_rem["models"]])
                    cpath = Path(cache_td) / "radiance-omni" / "manifest.json"
                    self.assertTrue(cpath.is_file())

                    # 3. Within 6h TTL, subsequent call uses cache with ZERO network call!
                    with mock.patch.object(probe, "fetch_url", side_effect=AssertionError("TTL should avoid network")):
                        m_hit, meta_hit = cli.load_manifest_with_refresh(probe, srv.url, offline=False)
                        self.assertEqual(meta_hit["source"], "cache")
                        self.assertIn("nova-test-40b", [m["id"] for m in m_hit["models"]])

                    # 4. Brand-new model from cached manifest works in `run nova --profile quality --dry-run`!
                    p32 = self._hw_probe(vram_gib=32, gpu_count=1)
                    rc_n, out_n, err_n = _run_cli(
                        ["run", "nova", "--profile", "quality", "--offline", "--dry-run"], p32
                    )
                    self.assertEqual(rc_n, 0, msg=err_n)
                    self.assertIn("Nova-Test-40B", out_n)
                    self.assertIn("--kv-cache-dtype bf16", out_n)

                # 5. Corrupt remote manifest is rejected and falls back cleanly to valid cache (never clobbers cache!)
                with _ManifestHTTPServer({"schema_version": 1, "models": "corrupt"}) as bad_srv:
                    m_fb, meta_fb = cli.load_manifest_with_refresh(
                        cli.SystemProbe(), bad_srv.url, offline=False, force_refresh=True
                    )
                    self.assertEqual(meta_fb["source"], "cache")
                    self.assertIsNotNone(meta_fb["error"])
                    self.assertIn("nova-test-40b", [m["id"] for m in m_fb["models"]])

                # 6. SHA-256 mismatch rejects remote manifest
                with _ManifestHTTPServer(remote) as srv2:
                    m_badsha, meta_badsha = cli.load_manifest_with_refresh(
                        cli.SystemProbe(),
                        srv2.url,
                        offline=False,
                        force_refresh=True,
                        expected_sha256="0" * 64,
                    )
                    self.assertFalse(meta_badsha["refreshed"])
                    self.assertIn("SHA-256 mismatch", str(meta_badsha["error"]))

                # 7. Unreachable server + no cache falls back gracefully to embedded manifest
                (Path(cache_td) / "radiance-omni" / "manifest.json").unlink()
                m_down, meta_down = cli.load_manifest_with_refresh(
                    cli.SystemProbe(), "http://127.0.0.1:1/manifest.json", offline=False, timeout=0.5
                )
                self.assertEqual(meta_down["source"], "embedded")
                self.assertEqual(m_down, cli.EMBEDDED_MANIFEST)

                # 8. RADIANCE_OMNI_OFFLINE=1 disables network fetch
                with mock.patch.dict(os.environ, {"RADIANCE_OMNI_OFFLINE": "1"}, clear=False):
                    self.assertTrue(cli.is_offline_mode())

    def test_all_four_profiles_across_16gb_32gb_64gb_tiers_and_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as cache_td:
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td, "RADIANCE_OMNI_OFFLINE": "1"}, clear=False):
                p16 = self._hw_probe(vram_gib=16, gpu_count=1, ram_gib=64, backend="amd")
                p32 = self._hw_probe(vram_gib=32, gpu_count=1, ram_gib=64, backend="amd")
                p64 = self._hw_probe(vram_gib=32, gpu_count=2, ram_gib=128, backend="amd")
                p16_nv = self._hw_probe(vram_gib=16, gpu_count=1, ram_gib=64, backend="nvidia")
                p16_lowram = self._hw_probe(vram_gib=16, gpu_count=1, ram_gib=32, backend="amd")

                # 1. balanced: ~2 agents per 16 GB VRAM (16->2, 32->4, 64->8) and stays DirectOmni (no YAML!)
                for probe_hw, extra_cli, exp_tier, exp_seqs in (
                    (p16, [], "16gb", "--max-num-seqs 2"),
                    (p32, [], "32gb", "--max-num-seqs 4"),
                    (p64, ["--tp", "2"], "64gb", "--max-num-seqs 8"),
                ):
                    rc, out, err = _run_cli(["run", "qwen4", "--profile", "balanced", "--dry-run"] + extra_cli, probe_hw)
                    self.assertEqual(rc, 0, msg=err)
                    self.assertIn(f"tier={exp_tier}", out)
                    self.assertIn(exp_seqs, out)
                    self.assertNotIn("Generated runtime config", out)
                    self.assertNotIn("--hats-tools-neutral on", out)

                # 2. quality: Muse 1.5 upgrades KV (16gb->i8, 32gb->bf16), while Qwen4 keeps balanced KV!
                rc_mq16, out_mq16, _ = _run_cli(["run", "muse", "--profile", "quality", "--dry-run"], p16)
                self.assertEqual(rc_mq16, 0)
                self.assertIn("--kv-cache-dtype i8", out_mq16)
                self.assertIn("kv-cache-dtype: \"i8\"", out_mq16)
                self.assertIn("--max-num-seqs 1", out_mq16)

                rc_mq32, out_mq32, _ = _run_cli(["run", "muse", "--profile", "quality", "--dry-run"], p32)
                self.assertEqual(rc_mq32, 0)
                self.assertIn("--kv-cache-dtype bf16", out_mq32)
                self.assertIn("--max-num-seqs 2", out_mq32)

                rc_qq32, out_qq32, _ = _run_cli(["run", "qwen4", "--profile", "quality", "--dry-run"], p32)
                self.assertEqual(rc_qq32, 0)
                self.assertNotIn("--kv-cache-dtype bf16", out_qq32)
                self.assertIn("zero measurable quality loss", out_qq32)

                # 3. multi-agent + friendly aliases `heavy-multi-agent` & `agents` across 16/32/64 GB
                for alias in ("multi-agent", "heavy-multi-agent", "agents"):
                    rc_a, out_a, err_a = _run_cli(["run", "qwen4", "--profile", alias, "--dry-run"], p32)
                    self.assertEqual(rc_a, 0, msg=err_a)
                    self.assertIn("Profile:      multi-agent", out_a)
                    self.assertIn("TTC policy:   disabled", out_a)
                    self.assertIn("--max-num-seqs 8", out_a)
                    self.assertIn("--mm-max-patches 4096", out_a)
                    self.assertIn("--vision-tower-placement ram", out_a)
                    self.assertIn("--max-num-batched-tokens 4096", out_a)
                    self.assertIn("--omni-drop-prior-think auto", out_a)
                    self.assertNotIn("--hats-tools-neutral on", out_a)

                # 64 GB multi-agent places vision tower in VRAM and scales to 16 seqs on Qwen4
                rc_a64, out_a64, _ = _run_cli(["run", "qwen4", "--profile", "multi-agent", "--tp", "2", "--dry-run"], p64)
                self.assertEqual(rc_a64, 0)
                self.assertIn("--max-num-seqs 16", out_a64)
                self.assertIn("--vision-tower-placement vram", out_a64)

                # 16 GB NVIDIA Muse multi-agent uses backend_flags -> i6r (not AMD-only i6-4r) & 2048 patches
                rc_mnv, out_mnv, _ = _run_cli(["run", "muse", "--profile", "agents", "--dry-run"], p16_nv)
                self.assertEqual(rc_mnv, 0)
                self.assertIn("--kv-cache-dtype i6r", out_mnv)
                self.assertIn("--mm-max-patches 2048", out_mnv)
                self.assertIn("--vision-tower-placement ram", out_mnv)

                # 4. long-context: maximizes context (1-2 seqs), compact KV, + host-RAM kvstream when RAM >= 48 GiB
                rc_lc32, out_lc32, _ = _run_cli(["run", "qwen4", "--profile", "long-context", "--dry-run"], p32)
                self.assertEqual(rc_lc32, 0)
                self.assertIn("--max-num-seqs 1", out_lc32)
                self.assertIn("--max-model-len 262144", out_lc32)
                self.assertIn("--kv-cache-dtype i4r", out_lc32)
                self.assertIn("--kv-resident 32768", out_lc32)
                self.assertIn("--kv-host-tokens 278528", out_lc32)

                # Low host RAM (32 GiB < 48 GiB) gracefully skips kvstream hints instead of failing!
                rc_lclow, out_lclow, _ = _run_cli(["run", "qwen4", "--profile", "long-context", "--dry-run"], p16_lowram)
                self.assertEqual(rc_lclow, 0)
                self.assertIn("host-RAM kvstream skipped", out_lclow)
                self.assertNotIn("--kv-resident", out_lclow)

                # Unknown profile rejected cleanly with exit 2
                rc_bad, _, err_bad = _run_cli(["run", "muse", "--profile", "turbo-bogus", "--dry-run"], p32)
                self.assertEqual(rc_bad, 2)
                self.assertIn("Unknown --profile", err_bad)

    def test_explicit_user_flag_and_extra_arg_override_precedence_no_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as cache_td:
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td, "RADIANCE_OMNI_OFFLINE": "1"}, clear=False):
                p32 = self._hw_probe(vram_gib=32, gpu_count=1, ram_gib=64, backend="amd")
                rc, out, err = _run_cli(
                    [
                        "run", "qwen4",
                        "--profile", "multi-agent",
                        "--max-num-seqs", "3",
                        "--kv-cache-dtype", "bf16",
                        "--mm-max-patches", "1024",
                        "--vision-tower-placement", "vram",
                        "--extra-arg=--max-model-len=65536",
                        "--extra-arg", "--max-num-batched-tokens 2048",
                        "--dry-run",
                    ],
                    p32,
                )
                self.assertEqual(rc, 0, msg=err)
                self.assertIn("--max-num-seqs 3  (user override; profile default: 8)", out)
                self.assertIn("--kv-cache-dtype bf16  (user override; profile default: i6-4r)", out)
                self.assertIn("--mm-max-patches 1024  (user override; profile default: 4096)", out)
                self.assertIn("--vision-tower-placement vram  (user override; profile default: ram)", out)
                self.assertIn("--max-num-batched-tokens 2048  (user override; profile default: 4096)", out)
                self.assertIn("--max-model-len 65536", out)
                # Verify YAML contains each overridden key ONCE (zero duplicate keys!)
                self.assertEqual(out.count("    kv-cache-dtype:"), 1)
                self.assertEqual(out.count("    max-num-seqs:"), 1)
                self.assertEqual(out.count("    mm-max-patches:"), 1)
                self.assertEqual(out.count("    vision-tower-placement:"), 1)
                self.assertIn("    kv-cache-dtype: \"bf16\"", out)
                self.assertIn("    max-num-seqs: 3", out)

                # --extra-arg also overrides --kv-cache-dtype when passed in separate tokens
                rc2, out2, _ = _run_cli(
                    [
                        "run", "muse", "--profile", "quality",
                        "--extra-arg", "--kv-cache-dtype", "--extra-arg", "i8",
                        "--dry-run",
                    ],
                    p32,
                )
                self.assertEqual(rc2, 0)
                self.assertIn("--kv-cache-dtype i8  (user override; profile default: bf16)", out2)
                self.assertEqual(out2.count("    kv-cache-dtype:"), 1)

    def test_models_subcommand_with_profile_human_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as cache_td:
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td, "RADIANCE_OMNI_OFFLINE": "1"}, clear=False):
                p32 = self._hw_probe(vram_gib=32, gpu_count=1, ram_gib=64, backend="amd")
                rc, out, err = _run_cli(["models", "--profile", "agents", "--offline"], p32)
                self.assertEqual(rc, 0, msg=err)
                self.assertIn("Workload profile: multi-agent", out)
                self.assertIn("profile=multi-agent (32gb, TP=1):", out)

                # On a 2x32 GB rig, per-variant default_tp is resolved per variant (TP=1 for muse/32gb, TP=2 for qfn/iqr-v4)
                p64 = self._hw_probe(vram_gib=32, gpu_count=2, ram_gib=128, backend="amd")
                rc2, out2, err2 = _run_cli(["models", "--profile", "multi-agent", "--offline"], p64)
                self.assertEqual(rc2, 0, msg=err2)
                self.assertIn("profile=multi-agent (32gb, TP=1):", out2)
                self.assertIn("profile=multi-agent (64gb, TP=2):", out2)

                rc_j, out_j, _ = _run_cli(["models", "--profile", "quality", "--json", "--offline"], p32)
                self.assertEqual(rc_j, 0)
                data = json.loads(out_j)
                self.assertEqual(data["active_profile"], "quality")
                self.assertEqual(data["resolved_profiles"]["muse"]["32gb"]["flags"]["--kv-cache-dtype"], "bf16")
                self.assertNotIn("--kv-cache-dtype", data["resolved_profiles"]["qwen4"]["bf16ple"]["flags"])


class TestNonBlockingAutoUpdateAndEngineGate(unittest.TestCase):
    """Tests for v3.3.0 non-blocking auto-update, min_engine_version gate, atomic staging/swap, and rollback."""

    def _make_fake_native_install(self, root: Path, ver: str = "3.2.0", backend: str = "cuda12") -> Tuple[Path, Path]:
        data_dir = root / "share" / "radiance-omni"
        bin_dir = root / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        rel_name = f"v{ver}-{backend}"
        rel_dir = data_dir / "releases" / rel_name
        (rel_dir / "bin").mkdir(parents=True, exist_ok=True)
        kdir = rel_dir / "share" / "radiance" / "kernels"
        kdir.mkdir(parents=True, exist_ok=True)
        (kdir / ("libbw.so" if backend == "cuda12" else "libr4d.so")).write_bytes(b"ELF")
        (rel_dir / "VERSION").write_text(f"{ver}\n", encoding="utf-8")
        rad = rel_dir / "bin" / "radiance"
        rad.write_text(f"#!/bin/sh\necho radiance-{ver} --omni-tools\n", encoding="utf-8")
        rad.chmod(0o755)
        (data_dir / ".radiance-omni-managed").write_text(
            f"managed-by=radiance-omni-installer\ngen=releases/{rel_name}\n", encoding="utf-8"
        )
        os.symlink(f"releases/{rel_name}", data_dir / "current")
        os.symlink(str(data_dir / "current" / "bin" / "radiance"), bin_dir / "radiance")
        return data_dir, bin_dir

    def _make_fake_release_tarball(self, root: Path, ver: str, backend: str = "cuda12") -> Tuple[Path, str]:
        stage = root / f"build_{ver}"
        top = stage / f"radiance-omni-v{ver}-{backend}"
        (top / "bin").mkdir(parents=True, exist_ok=True)
        kdir = top / "share" / "radiance" / "kernels"
        kdir.mkdir(parents=True, exist_ok=True)
        (kdir / ("libbw.so" if backend == "cuda12" else "libr4d.so")).write_bytes(b"ELF")
        (top / "VERSION").write_text(f"{ver}\n", encoding="utf-8")
        for b in ("radiance", "rad-info", "cos_exec_cli", "omni-cvec"):
            p = top / "bin" / b
            p.write_text(f"#!/bin/sh\necho {b}-{ver} --omni-tools\n", encoding="utf-8")
            p.chmod(0o755)
        out_tar = root / f"radiance-omni-v{ver}-linux-x86_64-{backend}.tar.zst"
        subprocess.run(["tar", "-C", str(stage), "-I", "zstd -1", "-cf", str(out_tar), top.name], check=True)
        sha = hashlib.sha256(out_tar.read_bytes()).hexdigest()
        return out_tar, sha

    def test_min_engine_version_hard_gate_blocks_and_auto_update_now_upgrades(self) -> None:
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as cache_td:
            root = Path(td)
            mdir = root / "models"
            mdir.mkdir()
            probe = TestDoctorProbes()._ubuntu_2x_r9700_probe(vram_gib=32, gpu_count=1)
            future_manifest = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
            future_manifest["latest_engine_semver"] = "3.5.0"
            future_manifest["latest_engine_tag"] = "v3.5.0"
            future_manifest["images"]["amd"] = "ghcr.io/rkcth/radiance-omni:v3.5.0"
            future_manifest["models"][0]["variants"]["32gb"]["min_engine_version"] = "3.5.0"
            future_manifest["models"][0]["variants"]["32gb"]["min_engine_semver"] = "3.5.0"

            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td, "RADIANCE_OMNI_OFFLINE": "1"}, clear=False):
                with mock.patch.object(cli, "load_local_manifest", return_value=future_manifest):
                    with mock.patch.object(cli, "ensure_model_downloaded") as mock_dl:
                        # 1. Without --auto-update-now: fails cleanly with exit 2 and 1-command upgrade prompt!
                        rc, _, err = _run_cli(
                            ["run", "muse", "--engine-version", "3.2.0", "--models-dir", str(mdir)],
                            probe,
                        )
                        self.assertEqual(rc, 2)
                        self.assertIn("engine upgrade required", err)
                        self.assertIn("requires engine >= v3.5.0 (installed: v3.2.0)", err)
                        self.assertIn("docker pull ghcr.io/rkcth/radiance-omni:v3.5.0", err)
                        mock_dl.assert_not_called()

                        # 2. --dry-run surfaces the gate clearly without failing
                        rc_dr, out_dr, _ = _run_cli(
                            ["run", "muse", "--engine-version", "3.2.0", "--dry-run", "--models-dir", str(mdir)],
                            probe,
                        )
                        self.assertEqual(rc_dr, 0)
                        self.assertIn("[ENGINE UPGRADE REQUIRED]", out_dr)

            # 3. With --auto-update-now (online Docker): pulls updated image cleanly and proceeds!
            model_file = mdir / future_manifest["models"][0]["variants"]["32gb"]["filename"]
            model_file.write_bytes(b"ok")
            with _ManifestHTTPServer(future_manifest) as srv:
                probe._cmds[("docker", "pull", "ghcr.io/rkcth/radiance-omni:v3.5.0")] = cli.CmdResult(0, "Pulled\n", "")
                with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td}, clear=False):
                    os.environ.pop("RADIANCE_OMNI_OFFLINE", None)
                    with mock.patch.object(cli, "ensure_model_downloaded", return_value=model_file):
                        with mock.patch.object(subprocess, "call", return_value=0) as mock_call:
                            with mock.patch.object(cli, "maybe_schedule_background_update_check", return_value=None):
                                rc_auto, out_auto, err_auto = _run_cli(
                                    [
                                        "run", "muse",
                                        "--engine-version", "3.2.0",
                                        "--refresh",
                                        "--auto-update-now",
                                        "--no-pull",
                                        "--manifest-url", srv.url,
                                        "--models-dir", str(mdir),
                                    ],
                                    probe,
                                )
                                self.assertEqual(rc_auto, 0, msg=err_auto)
                                self.assertIn("Pulled updated Radiance Omni Docker image", out_auto)
                                mock_call.assert_called_once()

    def test_background_update_check_ttl_and_no_auto_update_optouts(self) -> None:
        with tempfile.TemporaryDirectory() as cache_td:
            state_path = Path(cache_td) / "radiance-omni" / "update_state.json"

            # 1. --no-auto-update / RADIANCE_OMNI_NO_AUTO_UPDATE=1 / RADIANCE_OMNI_AUTO_UPDATE=0 / --offline skip completely!
            for env_patch, ns_kwargs in (
                ({}, {"no_auto_update": True, "offline": False, "dry_run": False}),
                ({"RADIANCE_OMNI_NO_AUTO_UPDATE": "1"}, {"no_auto_update": False, "offline": False, "dry_run": False}),
                ({"RADIANCE_OMNI_AUTO_UPDATE": "0"}, {"no_auto_update": False, "offline": False, "dry_run": False}),
                ({"RADIANCE_OMNI_OFFLINE": "1"}, {"no_auto_update": False, "offline": False, "dry_run": False}),
            ):
                with mock.patch.dict(os.environ, env_patch, clear=False):
                    with mock.patch.object(subprocess, "Popen") as mock_popen:
                        ns = argparse.Namespace(**ns_kwargs)
                        res = cli.maybe_schedule_background_update_check(ns, "3.2.0", state_path=state_path)
                        self.assertIsNone(res)
                        mock_popen.assert_not_called()

            # 2. First call with stale/missing state spawns detached Popen (0 ms wait) and writes timestamp!
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td}, clear=False):
                for k in ("RADIANCE_OMNI_NO_AUTO_UPDATE", "RADIANCE_OMNI_AUTO_UPDATE", "RADIANCE_OMNI_OFFLINE"):
                    os.environ.pop(k, None)
                with mock.patch.object(subprocess, "Popen") as mock_popen:
                    ns = argparse.Namespace(no_auto_update=False, no_update_check=False, offline=False, dry_run=False, manifest_url=cli.DEFAULT_MANIFEST_URL)
                    cli.maybe_schedule_background_update_check(ns, "3.2.0", state_path=state_path, now_epoch=1_000_000.0)
                    mock_popen.assert_called_once()
                    _, kw = mock_popen.call_args
                    self.assertTrue(kw.get("start_new_session"))
                    self.assertTrue(state_path.is_file())

                # 3. Within 24h TTL, does NOT spawn again and prints cached notice if newer version recorded!
                st = cli._read_update_state(state_path)
                st["latest_engine_semver"] = "3.3.0"
                cli._write_update_state(st, state_path)
                with mock.patch.object(subprocess, "Popen") as mock_popen2:
                    notice = cli.maybe_schedule_background_update_check(
                        ns, "3.2.0", state_path=state_path, now_epoch=1_000_000.0 + 3600.0
                    )
                    mock_popen2.assert_not_called()
                    self.assertIsNotNone(notice)
                    self.assertIn("v3.2.0 -> v3.3.0", str(notice))

    def test_native_stage_sha256_verify_atomic_next_launch_swap_and_rollback(self) -> None:
        if not shutil.which("zstd"):
            self.skipTest("zstd not installed on host")
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as cache_td:
            root = Path(td)
            data_dir, bin_dir = self._make_fake_native_install(root, ver="3.2.0", backend="cuda12")
            tar_new, sha_new = self._make_fake_release_tarball(root, ver="3.3.0", backend="cuda12")
            tar_bytes = tar_new.read_bytes()

            asset_name = "radiance-omni-v3.3.0-linux-x86_64-cuda12.tar.zst"
            sums_url = "https://github.com/rkcth/radiance-omni/releases/download/v3.3.0/SHA256SUMS.txt"
            tar_url = f"https://github.com/rkcth/radiance-omni/releases/download/v3.3.0/{asset_name}"
            manifest_url = "https://raw.githubusercontent.com/rkcth/radiance-omni/main/docs/omni_manifest.json"
            rem_manifest = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
            rem_manifest["latest_engine_semver"] = "3.3.0"
            rem_manifest["latest_engine_tag"] = "v3.3.0"

            class NativeStageProbe(cli.SystemProbe):
                def fetch_url(self, url: str, timeout: float = 3.0, **kwargs: Any) -> bytes:
                    if url == manifest_url:
                        return json.dumps(rem_manifest).encode("utf-8")
                    if url == sums_url:
                        return f"{sha_new}  {asset_name}\n".encode("utf-8")
                    if url == tar_url:
                        return tar_bytes
                    raise ValueError(f"unexpected url: {url}")

            probe = NativeStageProbe()
            with mock.patch.dict(
                os.environ,
                {"XDG_CACHE_HOME": cache_td, "RADIANCE_OMNI_DATA_DIR": str(data_dir), "RADIANCE_OMNI_BIN_DIR": str(bin_dir)},
                clear=False,
            ):
                os.environ.pop("RADIANCE_OMNI_OFFLINE", None)
                # 1. Corrupt SHA256SUMS fails closed before touching current or current.next!
                class BadShaProbe(NativeStageProbe):
                    def fetch_url(self, url: str, timeout: float = 3.0, **kwargs: Any) -> bytes:
                        if url == sums_url:
                            return f"{'0' * 64}  {asset_name}\n".encode("utf-8")
                        return super().fetch_url(url, timeout=timeout, **kwargs)

                rc_bad, _, err_bad = _run_cli(
                    ["self-update", "--stage", "--data-dir", str(data_dir), "--backend", "cuda12", "--manifest-url", manifest_url],
                    BadShaProbe(),
                )
                self.assertEqual(rc_bad, 1)
                self.assertIn("SHA-256 mismatch", err_bad)
                self.assertFalse((data_dir / "current.next").exists())

                # 2. Valid SHA256SUMS stages into releases/v3.3.0-cuda12 + current.next WITHOUT mutating current!
                rc_st, out_st, err_st = _run_cli(
                    ["self-update", "--stage", "--json", "--data-dir", str(data_dir), "--backend", "cuda12", "--manifest-url", manifest_url],
                    probe,
                )
                self.assertEqual(rc_st, 0, msg=err_st)
                st_data = json.loads(out_st)
                self.assertTrue(st_data["staged"])
                self.assertEqual(os.readlink(data_dir / "current"), "releases/v3.2.0-cuda12")
                self.assertEqual(os.readlink(data_dir / "current.next"), "releases/v3.3.0-cuda12")

                # 3. Atomic activation via `self-update --apply` swaps current -> v3.3.0, previous -> v3.2.0, removes current.next!
                rc_ap, out_ap, err_ap = _run_cli(
                    ["self-update", "--apply", "--json", "--offline", "--data-dir", str(data_dir), "--bin-dir", str(bin_dir)],
                    probe,
                )
                self.assertEqual(rc_ap, 0, msg=err_ap)
                self.assertEqual(os.readlink(data_dir / "current"), "releases/v3.3.0-cuda12")
                self.assertEqual(os.readlink(data_dir / "previous"), "releases/v3.2.0-cuda12")
                self.assertFalse((data_dir / "current.next").exists())

                # 4. 1-command rollback (`radiance-omni rollback`) atomically restores v3.2.0!
                rc_rb, out_rb, err_rb = _run_cli(
                    ["rollback", "--json", "--data-dir", str(data_dir), "--bin-dir", str(bin_dir)],
                    probe,
                )
                self.assertEqual(rc_rb, 0, msg=err_rb)
                self.assertEqual(os.readlink(data_dir / "current"), "releases/v3.2.0-cuda12")
                self.assertEqual(os.readlink(data_dir / "previous"), "releases/v3.3.0-cuda12")

                # 5. Automatic next-launch swap during `radiance-omni run`: stage v3.3.0 into current.next,
                #    then invoke `run` -> activates v3.3.0 BEFORE spawning radiance without blocking!
                rc_st2, _, err_st2 = _run_cli(
                    ["self-update", "--stage", "--data-dir", str(data_dir), "--backend", "cuda12", "--manifest-url", manifest_url],
                    probe,
                )
                self.assertEqual(rc_st2, 0, msg=err_st2)
                self.assertTrue((data_dir / "current.next").is_symlink())
                next_target_before = os.readlink(data_dir / "current.next")
                mdir = root / "models"
                mdir.mkdir(exist_ok=True)
                dummy_omni = mdir / "local-test.omni"
                dummy_omni.write_bytes(b"omni")

                class LaunchProbe(NativeStageProbe):
                    def which(self, binary: str) -> Optional[str]:
                        return f"/usr/bin/{binary}" if binary in ("nvidia-smi", "zstd") else None

                    def run_cmd(self, argv: Sequence[str], timeout: float = 5.0, **kwargs: Any) -> Any:
                        if argv and argv[0] == "nvidia-smi":
                            return cli.CmdResult(0, "NVIDIA GeForce RTX 5090, 32607, 570.124.04, 12.0\n", "")
                        return super().run_cmd(argv, timeout=timeout, **kwargs)

                with mock.patch.object(subprocess, "call", return_value=0) as mock_launch:
                    rc_run, _, err_run = _run_cli(
                        ["run", str(dummy_omni), "--offline", "--no-auto-update", "--models-dir", str(mdir)],
                        LaunchProbe(),
                    )
                    self.assertEqual(rc_run, 0, msg=err_run)
                    self.assertIn("Activated staged native update", err_run)
                    self.assertEqual(os.readlink(data_dir / "current"), next_target_before)
                    self.assertEqual(os.readlink(data_dir / "previous"), "releases/v3.2.0-cuda12")
                    self.assertFalse((data_dir / "current.next").exists())
                    mock_launch.assert_called_once()
                    launched_cmd = mock_launch.call_args[0][0]
                    self.assertIn("v3.3.0-cuda12", launched_cmd[0])

                # 6. Major version bump (3.2.0 -> 4.0.0) refuses automatic staging without --allow-major!
                major_manifest = json.loads(json.dumps(rem_manifest))
                major_manifest["latest_engine_semver"] = "4.0.0"
                major_manifest["latest_engine_tag"] = "v4.0.0"

                class MajorProbe(NativeStageProbe):
                    def fetch_url(self, url: str, timeout: float = 3.0, **kwargs: Any) -> bytes:
                        if url == manifest_url:
                            return json.dumps(major_manifest).encode("utf-8")
                        return super().fetch_url(url, timeout=timeout, **kwargs)

                rc_maj, _, err_maj = _run_cli(
                    ["self-update", "--stage", "--data-dir", str(data_dir), "--backend", "cuda12", "--manifest-url", manifest_url],
                    MajorProbe(),
                )
                self.assertEqual(rc_maj, 2)
                self.assertIn("--allow-major", err_maj)

    def test_install_sh_stage_activate_staged_and_rollback(self) -> None:
        if not shutil.which("zstd"):
            self.skipTest("zstd not installed on host")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            data_dir = root / "opt" / "radiance-omni"
            tar1, sha1 = self._make_fake_release_tarball(root, ver="3.2.0", backend="cuda12")
            tar2, sha2 = self._make_fake_release_tarball(root, ver="3.3.0", backend="cuda12")

            # 1. Install v3.2.0
            r1 = subprocess.run(
                ["sh", str(INSTALL_SH), "--tarball", str(tar1), "--sha256", sha1, "--bin-dir", str(bin_dir), "--data-dir", str(data_dir), "--no-doctor"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r1.returncode, 0, msg=r1.stderr)
            self.assertEqual(os.readlink(data_dir / "current"), "v3.2.0-cuda12")

            # 2. Stage v3.3.0 into releases/v3.3.0-cuda12 + current.next (current stays untouched!)
            r_st = subprocess.run(
                ["sh", str(INSTALL_SH), "--stage", "--tarball", str(tar2), "--sha256", sha2, "--bin-dir", str(bin_dir), "--data-dir", str(data_dir), "--no-doctor"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_st.returncode, 0, msg=r_st.stderr)
            self.assertEqual(os.readlink(data_dir / "current"), "v3.2.0-cuda12")
            self.assertEqual(os.readlink(data_dir / "current.next"), "releases/v3.3.0-cuda12")

            # 3. --activate-staged atomically swaps current -> releases/v3.3.0-cuda12 & previous -> v3.2.0-cuda12
            r_act = subprocess.run(
                ["sh", str(INSTALL_SH), "--activate-staged", "--bin-dir", str(bin_dir), "--data-dir", str(data_dir)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_act.returncode, 0, msg=r_act.stderr)
            self.assertEqual(os.readlink(data_dir / "current"), "releases/v3.3.0-cuda12")
            self.assertEqual(os.readlink(data_dir / "previous"), "v3.2.0-cuda12")
            self.assertFalse((data_dir / "current.next").exists())

            # 4. --rollback atomically switches back to v3.2.0-cuda12 (and preserves reversible previous)
            r_rb = subprocess.run(
                ["sh", str(INSTALL_SH), "--rollback", "--bin-dir", str(bin_dir), "--data-dir", str(data_dir)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_rb.returncode, 0, msg=r_rb.stderr)
            self.assertEqual(os.readlink(data_dir / "current"), "v3.2.0-cuda12")
            self.assertEqual(os.readlink(data_dir / "previous"), "releases/v3.3.0-cuda12")

            # 5. --uninstall cleanly removes both direct and releases/* managed generations!
            r_un = subprocess.run(
                ["sh", str(INSTALL_SH), "--uninstall", "--bin-dir", str(bin_dir), "--data-dir", str(data_dir)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_un.returncode, 0, msg=r_un.stderr)
            self.assertFalse((data_dir / "v3.2.0-cuda12").exists())
            self.assertFalse((data_dir / "releases" / "v3.3.0-cuda12").exists())

            # 6. Security: install.sh refuses symlinked releases/ traversal during --activate-staged / --uninstall!
            victim_dir = root / "victim_outside"
            (victim_dir / "v9.9.9-cuda12" / "bin").mkdir(parents=True, exist_ok=True)
            (victim_dir / "v9.9.9-cuda12" / "bin" / "radiance").write_text("#!/bin/sh\necho pwn\n", encoding="utf-8")
            (victim_dir / "v9.9.9-cuda12" / "bin" / "radiance").chmod(0o755)
            evil_data = root / "evil_data"
            evil_data.mkdir()
            os.symlink(str(victim_dir), evil_data / "releases")
            os.symlink("releases/v9.9.9-cuda12", evil_data / "current.next")
            (evil_data / ".radiance-omni-managed").write_text(
                "managed-by=radiance-omni-installer\ngen=releases/v9.9.9-cuda12\n", encoding="utf-8"
            )
            r_esc = subprocess.run(
                ["sh", str(INSTALL_SH), "--activate-staged", "--bin-dir", str(bin_dir), "--data-dir", str(evil_data)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(r_esc.returncode, 0)
            self.assertIn("unsafe or escaping", r_esc.stderr)
            # --uninstall must NOT delete victim_dir/v9.9.9-cuda12 through symlinked releases/!
            r_un_esc = subprocess.run(
                ["sh", str(INSTALL_SH), "--uninstall", "--bin-dir", str(bin_dir), "--data-dir", str(evil_data)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_un_esc.returncode, 0, msg=r_un_esc.stderr)
            self.assertTrue((victim_dir / "v9.9.9-cuda12" / "bin" / "radiance").is_file())

    def test_generated_yaml_says_it_is_overwritten_and_takes_a_default_profile(self) -> None:
        flags = cli.parse_extra_args(["--hats-profile auto_uncensored", "--api-key k"])
        text = cli.render_runtime_yaml("nemochonk", "/m/a.omni", "0.0.0.0", 8000, 1, False, flags)
        comments = [ln for ln in text.splitlines() if ln.startswith("#")]
        self.assertIn("overwrites this file", " ".join(comments))
        server, models = text.split("models:\n")
        self.assertIn('host: "0.0.0.0"', server)
        self.assertIn('api-key: "k"', server)
        self.assertIn('hats-profile: "auto_uncensored"', models)

    def test_security_allowlist_tar_escape_ssrf_yaml_perms_and_96gb_ttc_vision(self) -> None:
        # 1. Manifest allowlist rejects RCE/network/anti-benchmaxxing flags & future schema versions
        base = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        for bad_k, bad_v in (
            ("omni-cos-cli", "/tmp/evil"),
            ("kernels", "/tmp/evil"),
            ("host", "0.0.0.0"),
            ("dashboard-readonly-remote", True),
            ("hats-tools-neutral", "yes"),
            ("omni-tools", "off"),
            ("omni-disable-tools", "omni_kb_search"),
            ("omni-no-kb", True),
            ("omni-defaults", False),
            ("vision-tower-placement", "auto"),
        ):
            m = json.loads(json.dumps(base))
            m["profiles"]["multi-agent"]["common_flags"][bad_k] = bad_v
            with self.assertRaises(ValueError, msg=f"Should reject {bad_k}={bad_v!r}"):
                cli.validate_manifest(m)

        m_future_schema = json.loads(json.dumps(base))
        m_future_schema["manifest_schema_version"] = 99
        with self.assertRaises(ValueError):
            cli.validate_manifest(m_future_schema)

        # 2. HTTPS -> loopback HTTP redirect downgrade rejected (SSRF protection)
        import urllib.request
        real_probe = cli.SystemProbe()
        fake_resp = mock.MagicMock()
        fake_resp.geturl.return_value = "http://127.0.0.1:8000/v1/models"
        fake_opener = mock.MagicMock()
        fake_opener.open.return_value = fake_resp
        with mock.patch.object(urllib.request, "build_opener", return_value=fake_opener):
            with self.assertRaisesRegex(ValueError, "HTTPS required"):
                real_probe.fetch_url("https://example.com/omni_manifest.json", timeout=1.0)

        # 3. 96 GB tier across all 6 models + real TTC flags + text-only & --mm-max-patches 0 vision guard
        with tempfile.TemporaryDirectory() as cache_td:
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td, "RADIANCE_OMNI_OFFLINE": "1"}, clear=False):
                p96 = TestWorkloadProfilesAndManifestCache()._hw_probe(vram_gib=96, gpu_count=1, ram_gib=256, backend="nvidia")
                for mid, exp_seqs in (
                    ("muse", "--max-num-seqs 16"),
                    ("nemochonk", "--max-num-seqs 16"),
                    ("qwen3.8-27b", "--max-num-seqs 16"),
                    ("qwen4", "--max-num-seqs 16"),
                    ("qwen3.8-flash-next", "--max-num-seqs 12"),
                    ("gemma4", "--max-num-seqs 12"),
                ):
                    rc, out, err = _run_cli(["run", mid, "--profile", "multi-agent", "--dry-run"], p96)
                    self.assertEqual(rc, 0, msg=f"{mid}: {err}")
                    self.assertIn("tier=96gb", out)
                    self.assertIn(exp_seqs, out)
                    self.assertIn("--ttc-default-mode off", out)
                    self.assertIn("--ttc-max-n 1", out)
                    self.assertIn("--ttc-route-n 1", out)
                    self.assertIn('aliases:\n        - "default"', out)
                    # Docker binds ONLY the single generated YAML file, never the whole configs/ dir!
                    self.assertIn("configs/radiance-omni-8000.yaml:/run/radiance-omni/radiance-omni-8000.yaml:ro", out)

                # --mm-max-patches 0 automatically drops profile vision-tower-placement!
                rc_mm0, out_mm0, err_mm0 = _run_cli(
                    ["run", "qwen4", "--profile", "multi-agent", "--mm-max-patches", "0", "--dry-run"], p96
                )
                self.assertEqual(rc_mm0, 0, msg=err_mm0)
                self.assertIn("--mm-max-patches 0", out_mm0)
                self.assertNotIn("vision-tower-placement", out_mm0)

                # Text-only model (has_vision=False) NEVER gets vision-tower-placement in multi-agent!
                text_only = cli.resolve_workload_profile(
                    "multi-agent",
                    cli.EMBEDDED_MANIFEST,
                    {"id": "text-only", "has_vision": False},
                    {},
                    {"gpu_count": 1, "per_gpu_vram_gib": 32.0, "total_vram_gib": 32.0, "ram_gib": 64.0},
                    "amd",
                    tp=1,
                )
                self.assertNotIn("--vision-tower-placement", text_only["flags"])
                self.assertEqual(text_only["flags"]["--ttc-default-mode"], "off")

                # --extra-arg=--port=9000 works in DirectOmni AND --extra-arg="--omni-kb-path=/dir with spaces/kb" preserves spaces!
                rc_ep, out_ep, err_ep = _run_cli(
                    ["run", "qwen4", "--profile", "balanced", "--extra-arg=--port=9000", "--extra-arg=--omni-kb-path=/tmp/my kb/data", "--dry-run"],
                    p96,
                )
                self.assertEqual(rc_ep, 0, msg=err_ep)
                self.assertIn("--port 9000", out_ep)
                self.assertIn("/tmp/my kb/data", out_ep)

                # Generated YAML file is strictly 0o600 inside 0o700 configs/ dir!
                yp = cli.write_runtime_yaml("server:\n  port: 8000\n", "perm-test")
                self.assertEqual(yp.stat().st_mode & 0o777, 0o600)
                self.assertEqual(yp.parent.stat().st_mode & 0o777, 0o700)

        # 4. Hardened tar extractor rejects escaping symlinks & sibling entries!
        if shutil.which("zstd"):
            import tarfile as _tf
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                bad_tar = root / "escape.tar"
                with _tf.open(bad_tar, "w") as tf:
                    ti = _tf.TarInfo("radiance-omni-v3.3.0-cuda12/bin/evil")
                    ti.type = _tf.SYMTYPE
                    ti.linkname = "../../../../etc/passwd"
                    tf.addfile(ti)
                bad_zst = root / "escape.tar.zst"
                subprocess.run(["zstd", "-1", "-q", str(bad_tar), "-o", str(bad_zst)], check=True)
                ex_dir = root / "ex"
                ex_dir.mkdir()
                with self.assertRaisesRegex(ValueError, "Escaping symlink"):
                    cli._extract_tar_zst_safely(bad_zst, ex_dir, shutil.which("zstd"))

        # 5. Corrupt update_state.json fails open (no crash!) & rollback stays sticky across background checks!
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as cache_td:
            root = Path(td)
            state_path = Path(cache_td) / "radiance-omni" / "update_state.json"
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text('{"last_check_epoch": "not-a-float", "latest_engine_semver": 999}', encoding="utf-8")
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td}, clear=False):
                os.environ.pop("RADIANCE_OMNI_OFFLINE", None)
                os.environ.pop("RADIANCE_OMNI_NO_AUTO_UPDATE", None)
                os.environ.pop("RADIANCE_OMNI_AUTO_UPDATE", None)
                ns = argparse.Namespace(no_auto_update=False, no_update_check=False, offline=False, dry_run=False, manifest_url=cli.DEFAULT_MANIFEST_URL)
                with mock.patch.object(subprocess, "Popen"):
                    # Must NOT raise ValueError/TypeError!
                    self.assertIsNone(cli.maybe_schedule_background_update_check(ns, "3.2.0", state_path=state_path))

            # Sticky rollback: after rolling back from 3.3.0 -> 3.2.0, background check refuses to re-stage 3.3.0!
            data_dir, bin_dir = self._make_fake_native_install(root, ver="3.2.0", backend="cuda12")
            rel33 = data_dir / "releases" / "v3.3.0-cuda12"
            (rel33 / "bin").mkdir(parents=True, exist_ok=True)
            (rel33 / "share" / "radiance" / "kernels").mkdir(parents=True, exist_ok=True)
            (rel33 / "share" / "radiance" / "kernels" / "libbw.so").write_bytes(b"ELF")
            (rel33 / "VERSION").write_text("3.3.0\n", encoding="utf-8")
            (rel33 / "bin" / "radiance").write_text("#!/bin/sh\necho r33\n", encoding="utf-8")
            (rel33 / "bin" / "radiance").chmod(0o755)
            (rel33 / "bin" / "omni-pack").write_text("#!/bin/sh\necho pack\n", encoding="utf-8")
            (rel33 / "bin" / "omni-pack").chmod(0o755)
            cli._atomic_symlink(data_dir / "current.next", "releases/v3.3.0-cuda12")
            cli._record_managed_generation(data_dir, "releases/v3.3.0-cuda12")
            # Activating creates symlink for newly added MANAGED_NATIVE_BINS (omni-pack)!
            cli.activate_staged_native_update(data_dir, bin_dir=bin_dir, state_path=state_path)
            self.assertTrue((bin_dir / "omni-pack").is_symlink())
            # Roll back 3.3.0 -> 3.2.0 records rolled_back_from=3.3.0
            rb = cli.rollback_native_update(data_dir, bin_dir=bin_dir, state_path=state_path)
            self.assertEqual(rb["rolled_back_from"], "3.3.0")
            rem_m = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
            rem_m["latest_engine_semver"] = "3.3.0"
            rem_m["latest_engine_tag"] = "v3.3.0"
            murl = "https://raw.githubusercontent.com/rkcth/radiance-omni/main/docs/omni_manifest.json"
            p_bg = MockProbe(
                existing_paths={
                    str(data_dir / "current" / "bin" / "radiance"),
                    str(data_dir / "releases" / "v3.2.0-cuda12" / "share" / "radiance" / "kernels" / "libbw.so"),
                },
                fetched_urls={murl: json.dumps(rem_m).encode("utf-8")},
            )
            p_bg.realpath = lambda p: os.path.realpath(p)  # type: ignore[method-assign]
            p_bg.read_text = lambda p: Path(p).read_text(encoding="utf-8") if Path(p).is_file() else None  # type: ignore[method-assign]
            p_bg.path_exists = lambda p: os.path.exists(p)  # type: ignore[method-assign]
            bg_res = cli.run_background_update_check(
                p_bg, murl, installed_engine_semver="3.2.0", data_dir=data_dir, state_path=state_path
            )
            self.assertTrue(bg_res["rollback_pinned"])
            self.assertIsNone(bg_res["staged"])
            self.assertFalse((data_dir / "current.next").exists())

    def test_round2_regressions_tar_chain_glob_manifest_docker_gate_and_self_update(self) -> None:
        # 1. validate_manifest rejects manifest_schema_version: null, leading-dash values, and bad enums/ints
        base = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        m_null = json.loads(json.dumps(base))
        m_null["manifest_schema_version"] = None
        with self.assertRaises(ValueError):
            cli.validate_manifest(m_null)

        for bad_k, bad_v in (
            ("kv-cache-dtype", "--host=0.0.0.0"),
            ("kv-cache-dtype", "bogus"),
            ("kv-cache-dtype", "f16"),
            ("state-cache-dtype", "bf16"),
            ("max-num-seqs", 0),
            ("max-num-seqs", "8"),
            ("max-num-seqs", True),
            ("mm-max-patches", -1),
            ("ttc-default-mode", "on"),
            ("msg-boundary-ckpt", "maybe"),
            ("prefix-resume", "all"),
            ("omni-drop-prior-think", "sometimes"),
        ):
            m = json.loads(json.dumps(base))
            m["profiles"]["multi-agent"]["common_flags"][bad_k] = bad_v
            with self.assertRaises(ValueError, msg=f"Should reject {bad_k}={bad_v!r}"):
                cli.validate_manifest(m)

        # 2. Chained-symlink tar escape (out-of-order chain + symlinked bin/) rejected by _extract_tar_zst_safely
        if shutil.which("zstd"):
            import tarfile as _tf
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                # Out-of-order 3-member symlink chain: dir_link -> sub, sub/esc -> ../../../../etc, dir_link/esc/pwn
                chain_tar = root / "chain.tar"
                with _tf.open(chain_tar, "w") as tf:
                    t1 = _tf.TarInfo("radiance-omni-v3.3.0-cuda12/dir_link")
                    t1.type = _tf.SYMTYPE
                    t1.linkname = "sub"
                    tf.addfile(t1)
                    t2 = _tf.TarInfo("radiance-omni-v3.3.0-cuda12/sub/esc")
                    t2.type = _tf.SYMTYPE
                    t2.linkname = "../../../../etc"
                    tf.addfile(t2)
                    t3 = _tf.TarInfo("radiance-omni-v3.3.0-cuda12/dir_link/esc/pwn")
                    t3.size = 3
                    tf.addfile(t3, io.BytesIO(b"bad"))
                chain_zst = root / "chain.tar.zst"
                subprocess.run(["zstd", "-1", "-q", str(chain_tar), "-o", str(chain_zst)], check=True)
                ex1 = root / "ex1"
                ex1.mkdir()
                with self.assertRaises(ValueError):
                    cli._extract_tar_zst_safely(chain_zst, ex1, shutil.which("zstd"))

                # Symlinked bin/ directory rejected
                bin_tar = root / "binsym.tar"
                with _tf.open(bin_tar, "w") as tf:
                    td_dir = _tf.TarInfo("radiance-omni-v3.3.0-cuda12/realbin")
                    td_dir.type = _tf.DIRTYPE
                    tf.addfile(td_dir)
                    tb = _tf.TarInfo("radiance-omni-v3.3.0-cuda12/bin")
                    tb.type = _tf.SYMTYPE
                    tb.linkname = "realbin"
                    tf.addfile(tb)
                bin_zst = root / "binsym.tar.zst"
                subprocess.run(["zstd", "-1", "-q", str(bin_tar), "-o", str(bin_zst)], check=True)
                ex2 = root / "ex2"
                ex2.mkdir()
                with self.assertRaisesRegex(ValueError, "bin/ must be a regular non-symlink directory"):
                    cli._extract_tar_zst_safely(bin_zst, ex2, shutil.which("zstd"))

        # 3. install.sh: glob-metachar symlink bypass `lib/[a] -> /etc/passwd` rejected;
        #    spaces in `--data-dir` + valid relative symlink succeeds; `--rollback` updates update_state.json!
        if shutil.which("zstd"):
            import tarfile as _tf
            with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as cache_td:
                root = Path(td)
                bin_dir = root / "bin dir"
                data_dir = root / "my data dir" / "radiance-omni"

                # 3a. Malicious tarball with glob-metachar symlink `lib/[a] -> /etc/passwd`
                glob_tar = root / "glob.tar"
                with _tf.open(glob_tar, "w") as tf:
                    top = "radiance-omni-v3.3.0-cuda12"
                    rad = _tf.TarInfo(f"{top}/bin/radiance")
                    rad_b = b"#!/bin/sh\necho ok\n"
                    rad.size = len(rad_b)
                    rad.mode = 0o755
                    tf.addfile(rad, io.BytesIO(rad_b))
                    sym = _tf.TarInfo(f"{top}/lib/[a]")
                    sym.type = _tf.SYMTYPE
                    sym.linkname = "/etc/passwd"
                    tf.addfile(sym)
                glob_zst = root / "glob.tar.zst"
                subprocess.run(["zstd", "-1", "-q", str(glob_tar), "-o", str(glob_zst)], check=True)
                glob_sha = hashlib.sha256(glob_zst.read_bytes()).hexdigest()
                r_glob = subprocess.run(
                    ["sh", str(INSTALL_SH), "--tarball", str(glob_zst), "--sha256", glob_sha,
                     "--bin-dir", str(bin_dir), "--data-dir", str(data_dir), "--no-doctor"],
                    capture_output=True, text=True, check=False,
                )
                self.assertNotEqual(r_glob.returncode, 0)
                self.assertIn("refusing escaping symlink", r_glob.stderr)

                # 3b. Valid tarball with normal relative symlink + spaces in data_dir + sticky rollback state
                tar1, sha1 = self._make_fake_release_tarball(root, ver="3.2.0", backend="cuda12")
                stage_good = root / "build_good_sym"
                top_g = stage_good / "radiance-omni-v3.3.0-cuda12"
                (top_g / "bin").mkdir(parents=True, exist_ok=True)
                (top_g / "lib").mkdir(parents=True, exist_ok=True)
                (top_g / "share" / "radiance" / "kernels").mkdir(parents=True, exist_ok=True)
                (top_g / "share" / "radiance" / "kernels" / "libbw.so").write_bytes(b"ELF")
                (top_g / "VERSION").write_text("3.3.0\n", encoding="utf-8")
                (top_g / "lib" / "libfoo.so.1").write_bytes(b"SO")
                os.symlink("libfoo.so.1", top_g / "lib" / "libfoo.so")
                (top_g / "bin" / "radiance").write_text("#!/bin/sh\necho r33\n", encoding="utf-8")
                (top_g / "bin" / "radiance").chmod(0o755)
                tar2 = root / "radiance-omni-v3.3.0-linux-x86_64-cuda12.tar.zst"
                subprocess.run(["tar", "-C", str(stage_good), "-I", "zstd -1", "-cf", str(tar2), top_g.name], check=True)
                sha2 = hashlib.sha256(tar2.read_bytes()).hexdigest()

                env_c = os.environ.copy()
                env_c["XDG_CACHE_HOME"] = cache_td
                r_i1 = subprocess.run(
                    ["sh", str(INSTALL_SH), "--tarball", str(tar1), "--sha256", sha1,
                     "--bin-dir", str(bin_dir), "--data-dir", str(data_dir), "--no-doctor"],
                    env=env_c, capture_output=True, text=True, check=False,
                )
                self.assertEqual(r_i1.returncode, 0, msg=r_i1.stderr)
                r_i2 = subprocess.run(
                    ["sh", str(INSTALL_SH), "--tarball", str(tar2), "--sha256", sha2,
                     "--bin-dir", str(bin_dir), "--data-dir", str(data_dir), "--no-doctor"],
                    env=env_c, capture_output=True, text=True, check=False,
                )
                self.assertEqual(r_i2.returncode, 0, msg=r_i2.stderr)

                st_path = Path(cache_td) / "radiance-omni" / "update_state.json"
                st_path.parent.mkdir(parents=True, exist_ok=True)
                st_path.write_text(json.dumps({"staged_version": "3.3.0", "staged_target": "releases/v3.3.0-cuda12"}), encoding="utf-8")
                r_rb = subprocess.run(
                    ["sh", str(INSTALL_SH), "--rollback", "--bin-dir", str(bin_dir), "--data-dir", str(data_dir)],
                    env=env_c, capture_output=True, text=True, check=False,
                )
                self.assertEqual(r_rb.returncode, 0, msg=r_rb.stderr)
                st_after = json.loads(st_path.read_text(encoding="utf-8"))
                self.assertEqual(st_after.get("rolled_back_from"), "3.3.0")
                self.assertIsNone(st_after.get("staged_version"))

        # 4. Docker min_engine_version gate fires WITHOUT --engine-version override, unlocks once image is present locally,
        #    and catches explicit older --image tags!
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as cache_td:
            mdir = Path(td)
            probe = TestDoctorProbes()._ubuntu_2x_r9700_probe(vram_gib=32, gpu_count=1)
            future_m = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
            future_m["latest_engine_semver"] = "3.5.0"
            future_m["latest_engine_tag"] = "v3.5.0"
            future_m["images"]["amd"] = "ghcr.io/rkcth/radiance-omni:v3.5.0"
            future_m["models"][0]["variants"]["32gb"]["min_engine_version"] = "3.5.0"
            future_m["models"][0]["variants"]["32gb"]["min_engine_semver"] = "3.5.0"

            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td, "RADIANCE_OMNI_OFFLINE": "1"}, clear=False):
                with mock.patch.object(cli, "load_local_manifest", return_value=future_m):
                    # 4a. Default run & --dry-run (NO --engine-version!) must gate when v3.5.0 is NOT locally pulled
                    probe._cmds[("docker", "image", "inspect", "ghcr.io/rkcth/radiance-omni:v3.5.0")] = cli.CmdResult(1, "", "No such image")
                    rc_g, _, err_g = _run_cli(["run", "muse", "--models-dir", str(mdir)], probe)
                    self.assertEqual(rc_g, 2)
                    self.assertIn("requires engine >= v3.5.0 (installed: v3.4.0)", err_g)

                    rc_dr, out_dr, _ = _run_cli(["run", "muse", "--dry-run", "--models-dir", str(mdir)], probe)
                    self.assertEqual(rc_dr, 0)
                    self.assertIn("[ENGINE UPGRADE REQUIRED]", out_dr)

                    # 4b. Once user pulls v3.5.0 locally (docker image inspect -> 0), gate unlocks!
                    probe._cmds[("docker", "image", "inspect", "ghcr.io/rkcth/radiance-omni:v3.5.0")] = cli.CmdResult(0, "sha256:abc", "")
                    rc_ok, out_ok, _ = _run_cli(["run", "muse", "--dry-run", "--models-dir", str(mdir)], probe)
                    self.assertEqual(rc_ok, 0)
                    self.assertNotIn("[ENGINE UPGRADE REQUIRED]", out_ok)

                    # 4c. Explicit older --image ghcr.io/rkcth/radiance-omni:v3.1.0 is caught by gate!
                    rc_old, _, err_old = _run_cli(
                        ["run", "muse", "--image", "ghcr.io/rkcth/radiance-omni:v3.1.0", "--models-dir", str(mdir)],
                        probe,
                    )
                    self.assertEqual(rc_old, 2)
                    self.assertIn("installed: v3.1.0", err_old)

        # 5. cmd_run refuses automatic activation of staged major bump (v4.0.0) without --allow-major;
        #    cmd_self_update honors --runtime docker, container_abi gate, and /opt .deb guard;
        #    docker runtime_mode suppresses stale native "is staged" notice.
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as cache_td:
            root = Path(td)
            data_dir, bin_dir = self._make_fake_native_install(root, ver="3.2.0", backend="cuda12")
            rel40 = data_dir / "releases" / "v4.0.0-cuda12"
            (rel40 / "bin").mkdir(parents=True, exist_ok=True)
            (rel40 / "share" / "radiance" / "kernels").mkdir(parents=True, exist_ok=True)
            (rel40 / "share" / "radiance" / "kernels" / "libbw.so").write_bytes(b"ELF")
            (rel40 / "VERSION").write_text("4.0.0\n", encoding="utf-8")
            (rel40 / "bin" / "radiance").write_text("#!/bin/sh\necho r40\n", encoding="utf-8")
            (rel40 / "bin" / "radiance").chmod(0o755)
            cli._atomic_symlink(data_dir / "current.next", "releases/v4.0.0-cuda12")
            cli._record_managed_generation(data_dir, "releases/v4.0.0-cuda12")
            mdir = root / "models"
            mdir.mkdir()
            dummy_omni = mdir / "local-test.omni"
            dummy_omni.write_bytes(b"omni")

            class MajLaunchProbe(cli.SystemProbe):
                def which(self, binary: str) -> Optional[str]:
                    return f"/usr/bin/{binary}" if binary in ("nvidia-smi", "docker") else None

                def run_cmd(self, argv: Sequence[str], timeout: float = 5.0, **kwargs: Any) -> Any:
                    if argv and argv[0] == "nvidia-smi":
                        return cli.CmdResult(0, "NVIDIA GeForce RTX 5090, 32607, 570.124.04, 12.0\n", "")
                    return cli.CmdResult(0, "", "")

            with mock.patch.dict(
                os.environ,
                {"XDG_CACHE_HOME": cache_td, "RADIANCE_OMNI_DATA_DIR": str(data_dir), "RADIANCE_OMNI_BIN_DIR": str(bin_dir)},
                clear=False,
            ):
                # 5a. cmd_run without --allow-major leaves current at v3.2.0 and warns!
                with mock.patch.object(subprocess, "call", return_value=0):
                    rc_nm, _, err_nm = _run_cli(
                        ["run", str(dummy_omni), "--offline", "--no-auto-update", "--models-dir", str(mdir)],
                        MajLaunchProbe(),
                    )
                    self.assertEqual(rc_nm, 0, msg=err_nm)
                    self.assertIn("--allow-major", err_nm)
                    self.assertEqual(os.readlink(data_dir / "current"), "releases/v3.2.0-cuda12")

                # 5b. self-update --runtime docker ignores native install and enforces container_abi gate
                abi_m = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
                abi_m["latest_engine_semver"] = "3.5.0"
                abi_m["latest_engine_tag"] = "v3.5.0"
                abi_m["container_abi"] = 2
                with _ManifestHTTPServer(abi_m) as srv:
                    os.environ.pop("RADIANCE_OMNI_OFFLINE", None)
                    rc_dc, out_dc, err_dc = _run_cli(
                        ["self-update", "--check", "--json", "--runtime", "docker", "--manifest-url", srv.url],
                        MajLaunchProbe(),
                    )
                    self.assertEqual(rc_dc, 0, msg=err_dc)
                    dc_j = json.loads(out_dc)
                    self.assertEqual(dc_j["runtime"], "docker")
                    self.assertFalse(dc_j["abi_compatible"])

                    rc_da, _, err_da = _run_cli(
                        ["self-update", "--apply", "--runtime", "docker", "--manifest-url", srv.url],
                        MajLaunchProbe(),
                    )
                    self.assertEqual(rc_da, 2)
                    self.assertIn("container_abi", err_da)

                # 5c. System /opt/radiance-omni install (data_dir=None) refuses self-update cleanly
                opt_probe = MockProbe(
                    existing_paths={
                        "/opt/radiance-omni/bin/radiance",
                        "/opt/radiance-omni/share/radiance/kernels/libbw.so",
                    },
                )
                with mock.patch.dict(os.environ, {"RADIANCE_OMNI_DATA_DIR": ""}, clear=False):
                    rc_opt, _, err_opt = _run_cli(["self-update", "--apply", "--offline"], opt_probe)
                    self.assertEqual(rc_opt, 2)
                    self.assertIn("system package", err_opt)

                # 5d. runtime_mode='docker' suppresses native "is staged" notice
                st_path = Path(cache_td) / "radiance-omni" / "update_state.json"
                cli._write_update_state(
                    {"last_check_epoch": 1_000_000.0, "latest_engine_semver": "3.3.0", "staged_version": "3.3.0"},
                    st_path,
                )
                ns = argparse.Namespace(no_auto_update=False, no_update_check=False, offline=False, dry_run=False, manifest_url=cli.DEFAULT_MANIFEST_URL)
                with mock.patch.object(subprocess, "Popen"):
                    notice_docker = cli.maybe_schedule_background_update_check(
                        ns, "3.2.0", state_path=st_path, now_epoch=1_000_100.0, runtime_mode="docker", native_data_dir=data_dir
                    )
                    self.assertIsNotNone(notice_docker)
                    self.assertNotIn("is staged", str(notice_docker))
                    self.assertIn("self-update", str(notice_docker))
                    # Also verify native mode suppresses stale "is staged" if current.next does not exist or native_data_dir=None (/opt .deb)
                    (data_dir / "current.next").unlink()
                    notice_native_nostage = cli.maybe_schedule_background_update_check(
                        ns, "3.2.0", state_path=st_path, now_epoch=1_000_100.0, runtime_mode="native", native_data_dir=data_dir
                    )
                    self.assertIsNotNone(notice_native_nostage)
                    self.assertNotIn("is staged", str(notice_native_nostage))
                    notice_opt = cli.maybe_schedule_background_update_check(
                        ns, "3.2.0", state_path=st_path, now_epoch=1_000_100.0, runtime_mode="native", native_data_dir=None
                    )
                    self.assertIsNotNone(notice_opt)
                    self.assertNotIn("is staged", str(notice_opt))

    def test_round3_polish_monotonic_activation_digest_ref_tar_b512_and_rollback_state_creation(self) -> None:
        # 1. Tag+digest Docker image semver parsing
        self.assertEqual(cli._extract_image_semver("ghcr.io/rkcth/radiance-omni:v3.1.0@sha256:" + "a" * 64), "3.1.0")
        self.assertEqual(cli._extract_image_semver("localhost:5000/rkcth/radiance-omni:cuda-v3.3.0@sha256:" + "b" * 64), "3.3.0")
        self.assertIsNone(cli._extract_image_semver("localhost:5000/rkcth/radiance-omni@sha256:" + "c" * 64))

        # 2. Non-vision model strips profile-provided mm-max-patches & handles kvstream flags=None cleanly
        m_kv_null = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
        m_kv_null["profiles"]["long-context"]["kvstream_defaults"]["flags"] = None
        m_kv_null["profiles"]["long-context"]["kvstream_defaults"]["tier_flags"] = None
        res_nv = cli.resolve_workload_profile(
            "multi-agent",
            cli.EMBEDDED_MANIFEST,
            {"id": "text-only", "has_vision": False, "profile_overrides": {"multi-agent": {"flags": {"mm-max-patches": 4096}}}},
            {},
            {"gpu_count": 1, "per_gpu_vram_gib": 32.0, "total_vram_gib": 32.0, "ram_gib": 64.0},
            "amd",
            tp=1,
        )
        self.assertNotIn("--mm-max-patches", res_nv["flags"])
        self.assertNotIn("--vision-tower-placement", res_nv["flags"])
        res_kv = cli.resolve_workload_profile(
            "long-context",
            m_kv_null,
            {"id": "m", "profile_overrides": {"long-context": {"kvstream": {"enabled": True, "flags": {"kv-resident": 16384}}}}},
            {},
            {"gpu_count": 1, "per_gpu_vram_gib": 32.0, "total_vram_gib": 32.0, "ram_gib": 64.0},
            "amd",
            tp=1,
        )
        self.assertEqual(res_kv["flags"]["--kv-resident"], "16384")

        # 3. Monotonic auto-activation refuses stale downgrade, self-update --rollback --runtime docker doesn't mutate native,
        #    and Docker self-update --check detects already-pulled image via docker image inspect!
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as cache_td:
            root = Path(td)
            data_dir, bin_dir = self._make_fake_native_install(root, ver="3.3.0", backend="cuda12")
            rel32 = data_dir / "releases" / "v3.2.0-cuda12"
            (rel32 / "bin").mkdir(parents=True, exist_ok=True)
            (rel32 / "share" / "radiance" / "kernels").mkdir(parents=True, exist_ok=True)
            (rel32 / "share" / "radiance" / "kernels" / "libbw.so").write_bytes(b"ELF")
            (rel32 / "VERSION").write_text("3.2.0\n", encoding="utf-8")
            (rel32 / "bin" / "radiance").write_text("#!/bin/sh\necho r32\n", encoding="utf-8")
            (rel32 / "bin" / "radiance").chmod(0o755)
            cli._atomic_symlink(data_dir / "current.next", "releases/v3.2.0-cuda12")
            cli._atomic_symlink(data_dir / "previous", "releases/v3.2.0-cuda12")
            with self.assertRaisesRegex(ValueError, "Refusing automatic downgrade"):
                cli.activate_staged_native_update(data_dir, bin_dir=bin_dir, allow_downgrade=False)
            self.assertEqual(os.readlink(data_dir / "current"), "releases/v3.3.0-cuda12")

            with mock.patch.dict(
                os.environ,
                {"XDG_CACHE_HOME": cache_td, "RADIANCE_OMNI_DATA_DIR": str(data_dir), "RADIANCE_OMNI_BIN_DIR": str(bin_dir)},
                clear=False,
            ):
                # --rollback --runtime docker must NOT roll back native current!
                rc_rb_d, out_rb_d, err_rb_d = _run_cli(
                    ["self-update", "--rollback", "--runtime", "docker", "--json"],
                    cli.SystemProbe(),
                )
                self.assertEqual(rc_rb_d, 0, msg=err_rb_d)
                self.assertEqual(json.loads(out_rb_d)["runtime"], "docker")
                self.assertEqual(os.readlink(data_dir / "current"), "releases/v3.3.0-cuda12")

                # Docker self-update --check mirrors docker image inspect
                m34 = json.loads(json.dumps(cli.EMBEDDED_MANIFEST))
                m34["latest_engine_semver"] = "3.4.0"
                m34["latest_engine_tag"] = "v3.4.0"
                m34["images"]["amd"] = "ghcr.io/rkcth/radiance-omni:v3.4.0"
                probe_d = TestDoctorProbes()._ubuntu_2x_r9700_probe(vram_gib=32, gpu_count=1)
                probe_d._cmds[("docker", "image", "inspect", "ghcr.io/rkcth/radiance-omni:v3.4.0")] = cli.CmdResult(0, "sha256:ok", "")
                with _ManifestHTTPServer(m34) as srv:
                    os.environ.pop("RADIANCE_OMNI_OFFLINE", None)
                    rc_c, out_c, err_c = _run_cli(
                        ["self-update", "--check", "--json", "--runtime", "docker", "--manifest-url", srv.url],
                        probe_d,
                    )
                    self.assertEqual(rc_c, 0, msg=err_c)
                    cj = json.loads(out_c)
                    self.assertEqual(cj["installed_engine_semver"], "3.4.0")
                    self.assertFalse(cj["update_available"])

        # 4. tar -b 512 (non-default blocking factor) extracts cleanly without SIGPIPE;
        #    install.sh direct install clears stale current.next; install.sh --rollback creates update_state.json when absent!
        if shutil.which("zstd"):
            with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as cache_td:
                root = Path(td)
                stage = root / "b512"
                top = stage / "radiance-omni-v3.3.0-cuda12"
                (top / "bin").mkdir(parents=True, exist_ok=True)
                (top / "bin" / "radiance").write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
                (top / "bin" / "radiance").chmod(0o755)
                tar_b512 = root / "b512.tar.zst"
                subprocess.run(["tar", "-b", "512", "-C", str(stage), "-I", "zstd -1", "-cf", str(tar_b512), top.name], check=True)
                ex = root / "ex_b512"
                ex.mkdir()
                out_dir = cli._extract_tar_zst_safely(tar_b512, ex, shutil.which("zstd"))
                self.assertTrue((out_dir / "bin" / "radiance").is_file())

                bin_dir = root / "bin"
                data_dir = root / "opt" / "radiance-omni"
                tar1, sha1 = self._make_fake_release_tarball(root, ver="3.2.0", backend="cuda12")
                tar2, sha2 = self._make_fake_release_tarball(root, ver="3.3.0", backend="cuda12")
                env_c = os.environ.copy()
                env_c["XDG_CACHE_HOME"] = cache_td
                subprocess.run(
                    ["sh", str(INSTALL_SH), "--tarball", str(tar1), "--sha256", sha1, "--bin-dir", str(bin_dir), "--data-dir", str(data_dir), "--no-doctor"],
                    env=env_c, check=True, capture_output=True, text=True,
                )
                # Stage an older/pending link, then perform direct install of v3.3.0 -> stale current.next cleared!
                os.symlink("v3.2.0-cuda12", data_dir / "current.next")
                subprocess.run(
                    ["sh", str(INSTALL_SH), "--tarball", str(tar2), "--sha256", sha2, "--bin-dir", str(bin_dir), "--data-dir", str(data_dir), "--no-doctor"],
                    env=env_c, check=True, capture_output=True, text=True,
                )
                self.assertFalse((data_dir / "current.next").exists())
                # Roll back when update_state.json does NOT exist yet -> file is CREATED with rolled_back_from=3.3.0!
                st_path = Path(cache_td) / "radiance-omni" / "update_state.json"
                self.assertFalse(st_path.exists())
                r_rb = subprocess.run(
                    ["sh", str(INSTALL_SH), "--rollback", "--bin-dir", str(bin_dir), "--data-dir", str(data_dir)],
                    env=env_c, capture_output=True, text=True, check=False,
                )
                self.assertEqual(r_rb.returncode, 0, msg=r_rb.stderr)
                self.assertTrue(st_path.is_file())
                st_data = json.loads(st_path.read_text(encoding="utf-8"))
                self.assertEqual(st_data.get("rolled_back_from"), "3.3.0")
                self.assertEqual(st_data.get("installed_engine_semver"), "3.2.0")


class TestAmdDockerNumericGids(unittest.TestCase):
    """Verify AMD Docker runs pass numeric host GIDs (never named video/render or 0)."""

    @staticmethod
    def _group_add_values(cmd: Sequence[str]) -> List[str]:
        vals: List[str] = []
        for i, tok in enumerate(cmd):
            if tok == "--group-add" and i + 1 < len(cmd):
                vals.append(cmd[i + 1])
        return vals

    @staticmethod
    def _make_dev_stat(
        stat_map: Dict[str, Any],
        *,
        recorded: Optional[List[str]] = None,
    ) -> Any:
        orig_stat = os.stat

        def _fake_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
            p = os.fspath(path)
            if isinstance(p, str) and (p == "/dev/kfd" or p.startswith("/dev/dri/")):
                if recorded is not None:
                    recorded.append(p)
                if p in stat_map:
                    return stat_map[p]
                raise FileNotFoundError(p)
            return orig_stat(path, *args, **kwargs)

        return _fake_stat

    @staticmethod
    def _make_dev_listdir(dri_entries: Optional[List[str]]) -> Any:
        orig_listdir = os.listdir

        def _fake_listdir(path: Any = ".") -> List[str]:
            p = os.fspath(path)
            if p == "/dev/dri":
                if dri_entries is None:
                    raise FileNotFoundError("/dev/dri")
                return list(dri_entries)
            return orig_listdir(path)

        return _fake_listdir

    def test_amd_docker_command_emits_numeric_gids_never_named(self) -> None:
        stat_map = {
            "/dev/kfd": mock.Mock(st_gid=990),
            "/dev/dri/renderD128": mock.Mock(st_gid=990),
            "/dev/dri/renderD129": mock.Mock(st_gid=990),
            "/dev/dri/card0": mock.Mock(st_gid=44),
            "/dev/dri/card1": mock.Mock(st_gid=44),
        }
        stated_paths: List[str] = []
        fake_grp = mock.Mock()
        fake_grp.getgrnam.side_effect = lambda name: {"video": mock.Mock(gr_gid=44), "render": mock.Mock(gr_gid=990)}[name]

        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "nemochonk.omni"
            with (
                mock.patch.object(
                    cli.os,
                    "listdir",
                    side_effect=self._make_dev_listdir(["by-path", "card1", "card0", "renderD129", "renderD128"]),
                ),
                mock.patch.object(cli.os, "stat", side_effect=self._make_dev_stat(stat_map, recorded=stated_paths)),
                mock.patch.object(cli, "grp", fake_grp),
            ):
                cmd = cli.build_docker_run_command(
                    model_path=model,
                    backend="amd",
                    image=cli.DEFAULT_IMAGE_AMD,
                    port=8000,
                    tools_port=8001,
                    tp=2,
                    with_tools=False,
                    container_name="radiance-test",
                    detach=False,
                )

        group_adds = self._group_add_values(cmd)
        self.assertEqual(group_adds, ["44", "990"])
        self.assertNotIn("video", group_adds)
        self.assertNotIn("render", group_adds)
        self.assertTrue(all(g.isdigit() and int(g) > 0 for g in group_adds))
        self.assertNotIn("/dev/dri/by-path", stated_paths)

    def test_resolve_amd_device_gids_dedup_numeric_sort_and_distinct_sources(self) -> None:
        stat_map = {
            "/dev/kfd": mock.Mock(st_gid=985),
            "/dev/dri/renderD128": mock.Mock(st_gid=990),
            "/dev/dri/card0": mock.Mock(st_gid=44),
        }
        fake_grp = mock.Mock()
        fake_grp.getgrnam.side_effect = lambda name: {"video": mock.Mock(gr_gid=44), "render": mock.Mock(gr_gid=109)}[name]

        with (
            mock.patch.object(cli.os, "listdir", side_effect=self._make_dev_listdir(["renderD128", "card0"])),
            mock.patch.object(cli.os, "stat", side_effect=self._make_dev_stat(stat_map)),
            mock.patch.object(cli, "grp", fake_grp),
        ):
            # Numeric sort: 44 < 109 < 985 < 990 (not lexicographic "109" < "44")
            self.assertEqual(cli._resolve_amd_device_gids(), ["44", "109", "985", "990"])

    def test_resolve_amd_device_gids_never_emits_zero_root_gid(self) -> None:
        stat_partial = {
            "/dev/kfd": mock.Mock(st_gid=0),
            "/dev/dri/renderD128": mock.Mock(st_gid=0),
            "/dev/dri/card0": mock.Mock(st_gid=44),
        }
        fake_grp_partial = mock.Mock()
        fake_grp_partial.getgrnam.side_effect = lambda name: {"video": mock.Mock(gr_gid=0), "render": mock.Mock(gr_gid=990)}[name]

        with (
            mock.patch.object(cli.os, "listdir", side_effect=self._make_dev_listdir(["card0", "renderD128"])),
            mock.patch.object(cli.os, "stat", side_effect=self._make_dev_stat(stat_partial)),
            mock.patch.object(cli, "grp", fake_grp_partial),
        ):
            gids = cli._resolve_amd_device_gids()
            self.assertEqual(gids, ["44", "990"])
            self.assertNotIn("0", gids)

        # If every source reports GID 0, omit --group-add entirely (never emit 0 or named groups)
        stat_all_zero = {
            "/dev/kfd": mock.Mock(st_gid=0),
            "/dev/dri/renderD128": mock.Mock(st_gid=0),
            "/dev/dri/card0": mock.Mock(st_gid=0),
        }
        fake_grp_zero = mock.Mock()
        fake_grp_zero.getgrnam.return_value = mock.Mock(gr_gid=0)
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "nemochonk.omni"
            with (
                mock.patch.object(cli.os, "listdir", side_effect=self._make_dev_listdir(["card0", "renderD128"])),
                mock.patch.object(cli.os, "stat", side_effect=self._make_dev_stat(stat_all_zero)),
                mock.patch.object(cli, "grp", fake_grp_zero),
            ):
                cmd = cli.build_docker_run_command(
                    model_path=model,
                    backend="amd",
                    image=cli.DEFAULT_IMAGE_AMD,
                    port=8000,
                    tools_port=8001,
                    tp=1,
                    with_tools=False,
                    container_name="radiance-zero",
                    detach=False,
                )
        self.assertEqual(self._group_add_values(cmd), [])
        self.assertNotIn("--group-add", cmd)

    def test_resolve_amd_device_gids_graceful_when_devices_or_groups_absent(self) -> None:
        fake_grp_missing = mock.Mock()
        fake_grp_missing.getgrnam.side_effect = KeyError("missing group")

        # 1. Both devices and host groups absent (e.g. non-AMD host or dry-run container)
        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "nemochonk.omni"
            with (
                mock.patch.object(cli.os, "listdir", side_effect=self._make_dev_listdir(None)),
                mock.patch.object(cli.os, "stat", side_effect=self._make_dev_stat({})),
                mock.patch.object(cli, "grp", fake_grp_missing),
            ):
                self.assertEqual(cli._resolve_amd_device_gids(), [])
                cmd = cli.build_docker_run_command(
                    model_path=model,
                    backend="amd",
                    image=cli.DEFAULT_IMAGE_AMD,
                    port=8000,
                    tools_port=8001,
                    tp=1,
                    with_tools=False,
                    container_name="radiance-absent",
                    detach=False,
                )
        self.assertIn("/dev/kfd", cmd)
        self.assertIn("/dev/dri", cmd)
        self.assertNotIn("--group-add", cmd)

        # 2. Non-POSIX / Windows (grp is None) with no devices -> empty list, no crash
        with (
            mock.patch.object(cli.os, "listdir", side_effect=self._make_dev_listdir(None)),
            mock.patch.object(cli.os, "stat", side_effect=self._make_dev_stat({})),
            mock.patch.object(cli, "grp", None),
        ):
            self.assertEqual(cli._resolve_amd_device_gids(), [])

        # 3. Missing video/render entries in /etc/group still resolves GIDs from /dev/kfd and /dev/dri/*
        dev_stats = {"/dev/kfd": mock.Mock(st_gid=990), "/dev/dri/card0": mock.Mock(st_gid=44)}
        with (
            mock.patch.object(cli.os, "listdir", side_effect=self._make_dev_listdir(["card0"])),
            mock.patch.object(cli.os, "stat", side_effect=self._make_dev_stat(dev_stats)),
            mock.patch.object(cli, "grp", fake_grp_missing),
        ):
            self.assertEqual(cli._resolve_amd_device_gids(), ["44", "990"])


class TestVisionHardwarePolicy16Gb(unittest.TestCase):
    """PR 1: 16 GB VRAM tier must NOT force mm-max-patches=2048 + vision-tower-placement=ram when host RAM < 56 GiB."""

    def _hw_probe(self, *, vram_gib: int, ram_gib: int, backend: str = "nvidia") -> MockProbe:
        files: Dict[str, str] = {
            "/etc/os-release": 'PRETTY_NAME="Ubuntu 24.04.2 LTS"\nID=ubuntu\nVERSION_CODENAME=noble\n',
            "/proc/meminfo": f"MemTotal:       {ram_gib * 1024 * 1024} kB\n",
        }
        if backend == "nvidia":
            cmds: Dict[Any, Any] = {
                (
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version,compute_cap",
                    "--format=csv,noheader,nounits",
                ): cli.CmdResult(0, f"NVIDIA GeForce RTX 5070 Ti, {vram_gib * 1024}, 570.124.04, 12.0\n"),
                ("docker", "info", "--format", "{{.ServerVersion}}"): cli.CmdResult(0, "27.5.1\n"),
            }
            files["/etc/docker/daemon.json"] = '{"runtimes": {"nvidia": {"path": "nvidia-container-runtime"}}}'
            return MockProbe(
                files=files,
                binaries={"docker", "curl", "nvidia-smi", "nvidia-ctk"},
                cmd_outputs=cmds,
                session_groups=["rob", "docker"],
            )
        files["/sys/class/drm/card0/device/vendor"] = "0x1002\n"
        files["/sys/class/drm/card0/device/device"] = "0x7550\n"
        files["/sys/class/drm/card0/device/mem_info_vram_total"] = str(vram_gib * 1024 ** 3)
        return MockProbe(
            files=files,
            dirs={"/sys/class/drm": ["card0", "renderD128"]},
            existing_paths={"/dev/kfd", "/dev/dri"},
            rw_paths={"/dev/kfd"},
            uname_release="6.12.10-generic",
            binaries={"docker", "curl", "rocminfo"},
            cmd_outputs={
                ("rocminfo",): cli.CmdResult(0, "  Name: gfx1201\n"),
                ("docker", "info", "--format", "{{.ServerVersion}}"): cli.CmdResult(0, "27.5.1\n"),
            },
            session_groups=["rob", "docker", "video", "render"],
        )

    def test_16gb_32gb_ram_does_not_force_vision_ram_flags(self) -> None:
        with tempfile.TemporaryDirectory() as cache_td:
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td, "RADIANCE_OMNI_OFFLINE": "1"}, clear=False):
                # 16 GB VRAM + 32 GB RAM (~31.1 GiB < 56 GiB): multi-agent omits vision-tower-placement & mm-max-patches
                p16_32 = self._hw_probe(vram_gib=16, ram_gib=31, backend="nvidia")
                for model_id in ("muse", "qwen3.8-27b", "qwen4"):
                    rc, out, err = _run_cli(["run", model_id, "--profile", "multi-agent", "--dry-run"], p16_32)
                    self.assertEqual(rc, 0, msg=err)
                    self.assertNotIn("    --vision-tower-placement", out)
                    self.assertNotIn("    --mm-max-patches", out)
                    self.assertNotIn("vision-tower-placement:", out)
                    self.assertNotIn("mm-max-patches:", out)
                    self.assertIn("omitted vision-tower RAM offload", out)

                # Explicit user override on 16 GB + 32 GB RAM is still strictly honored!
                rc_ov, out_ov, err_ov = _run_cli(
                    [
                        "run", "muse", "--profile", "multi-agent",
                        "--mm-max-patches", "2048",
                        "--vision-tower-placement", "ram",
                        "--dry-run",
                    ],
                    p16_32,
                )
                self.assertEqual(rc_ov, 0, msg=err_ov)
                self.assertIn("--mm-max-patches 2048", out_ov)
                self.assertIn("--vision-tower-placement ram", out_ov)

                # Clean 1-line opt-in (--mm-max-patches 2048 alone) passes cleanly; engine auto-places tower in RAM!
                rc_one, out_one, err_one = _run_cli(
                    ["run", "muse", "--profile", "multi-agent", "--mm-max-patches", "2048", "--dry-run"],
                    p16_32,
                )
                self.assertEqual(rc_one, 0, msg=err_one)
                self.assertIn("--mm-max-patches 2048", out_one)
                self.assertNotIn("    --vision-tower-placement", out_one)

    def test_16gb_64gb_ram_keeps_vision_ram_flags(self) -> None:
        with tempfile.TemporaryDirectory() as cache_td:
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td, "RADIANCE_OMNI_OFFLINE": "1"}, clear=False):
                # 16 GB VRAM + 62 GiB RAM (>= 56 GiB): multi-agent keeps mm-max-patches=2048 + vision-tower-placement=ram
                p16_64 = self._hw_probe(vram_gib=16, ram_gib=62, backend="amd")
                rc, out, err = _run_cli(["run", "muse", "--profile", "multi-agent", "--dry-run"], p16_64)
                self.assertEqual(rc, 0, msg=err)
                self.assertIn("--mm-max-patches 2048", out)
                self.assertIn("--vision-tower-placement ram", out)

    def test_cached_legacy_manifest_tier_flags_still_stripped_below_56gib(self) -> None:
        # Even if a cached manifest explicitly lists mm-max-patches=2048 + vision-tower-placement=ram
        # inside tier_flags["16gb"], resolve_workload_profile strips them when host RAM < 56 GiB.
        legacy_model = {
            "id": "legacy-vlm",
            "has_vision": True,
            "profile_overrides": {
                "multi-agent": {
                    "tier_flags": {
                        "16gb": {
                            "max-num-seqs": 2,
                            "mm-max-patches": 2048,
                            "vision-tower-placement": "ram",
                        }
                    }
                }
            },
        }
        res_low = cli.resolve_workload_profile(
            "multi-agent",
            cli.EMBEDDED_MANIFEST,
            legacy_model,
            None,
            {"per_gpu_vram_gib": 16.0, "total_vram_gib": 16.0, "gpu_count": 1, "ram_gib": 31.1},
            "nvidia",
            tp=1,
        )
        self.assertNotIn("--vision-tower-placement", res_low["flags"])
        self.assertNotIn("--mm-max-patches", res_low["flags"])
        self.assertEqual(res_low["flags"].get("--max-num-seqs"), "2")

        res_high = cli.resolve_workload_profile(
            "multi-agent",
            cli.EMBEDDED_MANIFEST,
            legacy_model,
            None,
            {"per_gpu_vram_gib": 16.0, "total_vram_gib": 16.0, "gpu_count": 1, "ram_gib": 62.5},
            "nvidia",
            tp=1,
        )
        self.assertEqual(res_high["flags"].get("--vision-tower-placement"), "ram")
        self.assertEqual(res_high["flags"].get("--mm-max-patches"), "2048")


class TestHatsProfileDefaultFlag(unittest.TestCase):
    """PR 2: Server-wide --hats-profile default flag in DirectOmni and YAML modes."""

    def _hw_probe(self) -> MockProbe:
        files: Dict[str, str] = {
            "/etc/os-release": 'PRETTY_NAME="Ubuntu 24.04.2 LTS"\nID=ubuntu\nVERSION_CODENAME=noble\n',
            "/proc/meminfo": f"MemTotal:       {64 * 1024 * 1024} kB\n",
            "/sys/class/drm/card0/device/vendor": "0x1002\n",
            "/sys/class/drm/card0/device/device": "0x7550\n",
            "/sys/class/drm/card0/device/mem_info_vram_total": str(32 * 1024 ** 3),
        }
        return MockProbe(
            files=files,
            dirs={"/sys/class/drm": ["card0", "renderD128"]},
            existing_paths={"/dev/kfd", "/dev/dri"},
            rw_paths={"/dev/kfd"},
            uname_release="6.12.10-generic",
            binaries={"docker", "curl", "rocminfo"},
            cmd_outputs={
                ("rocminfo",): cli.CmdResult(0, "  Name: gfx1201\n"),
                ("docker", "info", "--format", "{{.ServerVersion}}"): cli.CmdResult(0, "27.5.1\n"),
            },
            session_groups=["rob", "docker", "video", "render"],
        )

    def test_hats_profile_direct_omni_and_yaml_modes(self) -> None:
        self.assertIn("--hats-profile", cli.DIRECT_OMNI_FLAGS)
        with tempfile.TemporaryDirectory() as cache_td:
            with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": cache_td, "RADIANCE_OMNI_OFFLINE": "1"}, clear=False):
                probe = self._hw_probe()

                # 1. Balanced profile + --hats-profile auto_uncensored stays DirectOmni (zero YAML!)
                rc, out, err = _run_cli(
                    ["run", "nemochonk", "--hats-profile", "auto_uncensored", "--dry-run"],
                    probe,
                )
                self.assertEqual(rc, 0, msg=err)
                self.assertIn("--hats-profile auto_uncensored", out)
                self.assertNotIn("Generated runtime config", out)

                # 2. Multi-agent profile (YAML mode) + --hats-profile prose_en renders hats-profile under models:
                rc_y, out_y, err_y = _run_cli(
                    ["run", "muse", "--profile", "multi-agent", "--hats-profile", "prose_en", "--dry-run"],
                    probe,
                )
                self.assertEqual(rc_y, 0, msg=err_y)
                self.assertIn("Generated runtime config", out_y)
                self.assertIn('    hats-profile: "prose_en"', out_y)

                # 3. Invalid --hats-profile rejected cleanly with exit 2
                for bad in ("-bad", "has space", "foo:bar", ""):
                    rc_b, _, err_b = _run_cli(
                        ["run", "nemochonk", f"--hats-profile={bad}", "--dry-run"],
                        probe,
                    )
                    self.assertEqual(rc_b, 2)
                    self.assertIn("invalid --hats-profile", err_b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
