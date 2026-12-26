#!/usr/bin/env python3
"""Unit and integration tests for `scripts/radiance-omni`, `install.sh`, and `docs/omni_manifest.json`.

OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
"""

from __future__ import annotations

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
        self.assertEqual(disk_manifest["latest_engine_semver"], "3.2.0")
        self.assertEqual(disk_manifest["latest_engine_tag"], "v3.2.0")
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
        self.assertEqual(patch_count, 5)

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
        self.assertIn("ghcr.io/rkcth/radiance-omni:cuda-v3.2.0", out)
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
            self.assertIn("radiance-omni 3.2.0", ver.stdout)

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
