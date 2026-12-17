import asyncio
import base64
import importlib
import json
import os
import py_compile
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

PKG_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_DIR))

import radiance_client  # noqa: E402
from radiance_client import (  # noqa: E402
    API_KEY_ENV,
    API_KEY_ORIGINS_ENV,
    Client,
    RadianceError,
    audio_from_wav,
    auth_headers,
    caps_of,
    chat_text,
    check_auth_transport,
    check_resolved_host,
    image_tensor_from_png,
    png_from_image_tensor,
    proxy_target,
    read_bounded,
    resolve_api_key,
    shape_request,
    snap_size,
    validate_file_ext,
    validate_job_id,
    validate_server_url,
    video_request,
)

SEEN_HEADERS: list[dict] = []
RESPONSES: dict = {}


class _MockRadianceHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _dispatch(self):
        SEEN_HEADERS.append({k.lower(): v for k, v in self.headers.items()})
        path = self.path.split("?")[0]
        entry = RESPONSES.get(path, (200, "application/json", b'{"data": []}'))
        code, ctype, body = entry
        if isinstance(body, dict) or isinstance(body, list):
            raw = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            raw = body.encode("utf-8")
        else:
            raw = body
        self.send_response(code)
        if code in (301, 302, 307, 308):
            self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
        self.send_header("Content-Type", ctype)
        if entry[1] != "application/x-stream-no-cl":
            self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        if raw:
            self.wfile.write(raw)

    def do_GET(self):
        self._dispatch()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n:
            self.rfile.read(n)
        self._dispatch()

    def do_DELETE(self):
        self._dispatch()


class TestAuthAndHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), _MockRadianceHandler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        SEEN_HEADERS.clear()
        RESPONSES.clear()

    def test_no_auth_header_when_unset(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(API_KEY_ENV, None)
            RESPONSES["/v1/models"] = (200, "application/json", {"data": [{"id": "m1"}]})
            with Client(self.url) as c:
                cards = c.models()
            self.assertEqual([x["id"] for x in cards], ["m1"])
            self.assertNotIn("authorization", SEEN_HEADERS[0])
            self.assertEqual(auth_headers(), {})

    def test_explicit_api_key_sends_bearer_header(self):
        with mock.patch.dict(os.environ, {API_KEY_ENV: "env-token"}, clear=False):
            RESPONSES["/v1/models"] = (200, "application/json", {"data": [{"id": "m1"}]})
            with Client(self.url, api_key="explicit-token") as c:
                c.models()
            self.assertEqual(SEEN_HEADERS[0].get("authorization"), "Bearer explicit-token")

    def test_env_api_key_fallback_sends_bearer_header(self):
        with mock.patch.dict(os.environ, {API_KEY_ENV: "env-secret-123"}, clear=False):
            RESPONSES["/v1/models"] = (
                200,
                "application/json",
                {"data": [{"id": "qwen4", "capabilities": {"chat": True}}]},
            )
            with Client(self.url) as c:
                cards = c.models()
            self.assertEqual(SEEN_HEADERS[0].get("authorization"), "Bearer env-secret-123")
            self.assertEqual(caps_of(cards, "qwen4"), {"chat": True})

    def test_api_key_rejects_control_and_non_ascii_characters(self):
        for bad in ("abc\r\nX-Evil: 1", "tok\nen", "tok\x00en", "tok en", "caf\u00e9"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                resolve_api_key(bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                Client(self.url, api_key=bad)

    def test_env_api_key_is_bound_to_loopback_or_allowlisted_origins(self):
        with mock.patch.dict(os.environ, {API_KEY_ENV: "secret-env"}, clear=False):
            os.environ.pop(API_KEY_ORIGINS_ENV, None)
            # Loopback receives the env key by default.
            self.assertEqual(resolve_api_key("", server_url="http://127.0.0.1:8000"), "secret-env")
            self.assertEqual(resolve_api_key("", server_url="http://localhost:8000"), "secret-env")
            # Untrusted remote origins must NOT receive the env key!
            self.assertEqual(resolve_api_key("", server_url="https://attacker.example"), "")
            self.assertEqual(resolve_api_key("", server_url="http://192.168.1.50:8000"), "")
            # Explicit allowlist enables specific remote origins only.
            os.environ[API_KEY_ORIGINS_ENV] = "http://192.168.1.50:8000, https://rad.lan:8443"
            self.assertEqual(resolve_api_key("", server_url="http://192.168.1.50:8000/v1/models"),
                             "secret-env")
            self.assertEqual(resolve_api_key("", server_url="https://rad.lan:8443"), "secret-env")
            self.assertEqual(resolve_api_key("", server_url="https://attacker.example"), "")

    def test_redirect_refused_without_following(self):
        RESPONSES["/v1/models"] = (302, "text/plain", b"redirect")
        with Client(self.url, api_key="secret") as c:
            with self.assertRaises(RadianceError) as cm:
                c.models()
        self.assertEqual(cm.exception.status, 302)
        self.assertEqual(len(SEEN_HEADERS), 1)

    def test_invalid_json_200_raises_radiance_error(self):
        RESPONSES["/v1/models"] = (200, "text/html", b"<html>not json</html>")
        with Client(self.url) as c:
            with self.assertRaises(RadianceError) as cm:
                c.models()
        self.assertIn("invalid JSON", str(cm.exception))

    def test_malformed_models_payload_raises_radiance_error(self):
        for bad_body in (["not", "a", "dict"], {"data": "not-a-list"}):
            RESPONSES["/v1/models"] = (200, "application/json", bad_body)
            with Client(self.url) as c:
                with self.assertRaises(RadianceError):
                    c.models()

    def test_bounded_read_rejects_oversized_response(self):
        # Content-Length path
        RESPONSES["/v1/models"] = (200, "application/json", b'{"data": "' + b"A" * 2048 + b'"}')
        with Client(self.url) as c:
            with self.assertRaises(RadianceError) as cm:
                c.get_json("/v1/models", max_bytes=256)
        self.assertIn("limit", str(cm.exception))
        # Streamed (no Content-Length) path
        RESPONSES["/v1/stream"] = (200, "application/x-stream-no-cl", b"B" * 2048)
        with Client(self.url) as c:
            with self.assertRaises(RadianceError) as cm2:
                c.get_bytes("/v1/stream", max_bytes=256)
        self.assertIn("limit", str(cm2.exception))

    def test_server_url_validation_blocks_ssrf_vectors(self):
        bad_urls = [
            "http://user:s3cr3tpass@127.0.0.1:8000",
            "http://user:s3cr3tpass@127.0.0.1:8000/bad path",
            "http://127.0.0.1:8000/a/../b",
            "http://127.0.0.1:8000/a/%2e%2e/b",
            "http://127.0.0.1:8000/a/..\\b",
            "http://127.0.0.1:8000\\..\\admin",
            "http://127.0.0.1:abc",
            "http://127.0.0.1:99999",
            "http://169.254.169.254/latest/meta-data",
            "http://0.0.0.0:8000",
            "http://127.0.0.1:8000\r\nX-Injected: 1",
            "http://127.0.0.1:8000/path with space",
            "file:///etc/passwd",
            "gopher://127.0.0.1:8000",
            "http://127.0.0.1:8000?a=1",
            "http://127.0.0.1:8000#frag",
        ]
        for url in bad_urls:
            with self.assertRaises(ValueError, msg=url) as cm:
                validate_server_url(url)
            self.assertNotIn("s3cr3tpass", str(cm.exception))
            with self.assertRaises(ValueError, msg=url):
                proxy_target("models", url)
            with Client(url) as c:
                with self.assertRaises(RadianceError, msg=url):
                    c.get_json("/v1/models")

    def test_snap_size_is_o1_and_handles_negative_max_px(self):
        # Extreme aspect ratio must terminate in O(1), not O(W/mult).
        w, h = snap_size(10**9, 16, {"image_size_multiple": 16, "image_max_output_pixels": 1024 * 1024})
        self.assertEqual(w % 16, 0)
        self.assertEqual(h % 16, 0)
        self.assertLessEqual(w * h, 1024 * 1024)
        # Negative max_px must not raise complex TypeError.
        self.assertEqual(snap_size(512, 512, {"image_size_multiple": 16, "image_max_output_pixels": -1}),
                         (512, 512))

    def test_malformed_caps_and_chat_usage_and_poll_progress(self):
        self.assertEqual(caps_of([None, "bad", {"id": "m", "capabilities": [1, 2]}], "m"), {})
        self.assertIsNone(caps_of([None, {"id": "other"}], "m"))
        # Non-dict usage + list content parts in chat_text
        reply = {
            "choices": [{"finish_reason": "stop",
                         "message": {"content": [{"type": "text", "text": "hi "},
                                                 {"type": "text", "text": "there"}]}}],
            "usage": "not-a-dict",
        }
        self.assertEqual(chat_text(reply), "hi there")
        # Non-finite / bool progress in poll_job becomes None
        seen_prog = []
        with Client(self.url) as c:
            c.poll_job("/v1/videos/j", fetch=lambda: {"status": "completed", "progress": float("nan")},
                       timeout=1, interval=0.01, on_progress=lambda p, j: seen_prog.append(p))
            with self.assertRaises(ValueError):
                c.poll_job("/v1/videos/j", fetch=lambda: {"status": "completed"}, timeout=0)
        self.assertEqual(seen_prog, [None])

    def test_job_id_and_ext_validation_block_path_traversal(self):
        for bad_id in ("", ".", "..", "../admin", "a/b", "a\\b", "a?b=1", "id#frag", None, 123):
            with self.assertRaises(RadianceError, msg=repr(bad_id)):
                validate_job_id(bad_id)
        self.assertEqual(validate_job_id("vid_1234-abc:01"), "vid_1234-abc:01")

        for bad_ext in ("", "../evil", "glb/../../x", "a.b", "glb\x00png"):
            with self.assertRaises(ValueError, msg=repr(bad_ext)):
                validate_file_ext(bad_ext)
            if bad_ext:
                with self.assertRaises(ValueError, msg=repr(bad_ext)):
                    shape_request("m", b"\x89PNG", None, 0, 0, 0.0, bad_ext, {})
        self.assertEqual(validate_file_ext("GLB"), "glb")

    def test_corrupt_media_and_b64_and_decompression_bomb(self):
        with self.assertRaises(RadianceError):
            image_tensor_from_png(b"not a png")
        with self.assertRaises(RadianceError):
            audio_from_wav(b"not a wav")
        with self.assertRaises(RadianceError):
            Client.images_b64({"data": [{"b64_json": "!!!not-base64!!!"}]})
        with self.assertRaises(RadianceError):
            Client.images_b64("not-a-dict")
        # Oversized item count rejected by images_b64(max_items=...)
        item = {"b64_json": base64.b64encode(b"x").decode()}
        with self.assertRaises(RadianceError):
            Client.images_b64({"data": [item, item, item]}, max_items=2)
        # Decompression-bomb pixel ceiling enforced on a valid 4x4 PNG
        import numpy as np
        png = png_from_image_tensor(np.zeros((1, 4, 4, 3), dtype=np.float32))
        with mock.patch.object(radiance_client, "MAX_DECODED_PIXELS", 8):
            with self.assertRaises(RadianceError) as cm:
                image_tensor_from_png(png)
            self.assertIn("safety limit", str(cm.exception))

    def test_dns_metadata_block_and_auth_transport_and_deadline_and_video_conflict(self):
        # DNS hostname resolving to cloud metadata 169.254.169.254 must be blocked
        fake_addrinfo = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80))]
        with mock.patch("socket.getaddrinfo", return_value=fake_addrinfo):
            with self.assertRaises(RadianceError):
                check_resolved_host("http://metadata.internal")
        # Plaintext http:// Bearer auth to non-loopback is refused unless allowlisted
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(API_KEY_ORIGINS_ENV, None)
            os.environ.pop("RADIANCE_ALLOW_INSECURE_HTTP_AUTH", None)
            check_auth_transport("http://127.0.0.1:8000", True)  # loopback allowed
            check_auth_transport("https://remote.example:8443", True)  # HTTPS allowed
            with self.assertRaises(RadianceError):
                check_auth_transport("http://remote.example:8000", True)
            os.environ[API_KEY_ORIGINS_ENV] = "http://remote.example:8000"
            check_auth_transport("http://remote.example:8000", True)  # explicitly allowlisted
        # read_bounded enforces total deadline
        fake_resp = types.SimpleNamespace(
            headers={}, status_code=200, iter_content=lambda chunk_size=65536: iter([b"a", b"b"])
        )
        with self.assertRaises(TimeoutError):
            read_bounded(fake_resp, 1024, deadline=time.monotonic() - 1.0)
        # video_request rejects combining ref_image_* with first_frame/last_frame
        png = ("a.png", b"\x89PNG", "image/png")
        with self.assertRaises(ValueError):
            video_request("m", "p", "auto", 0, None, 0, "", 0, 0, "", "", {},
                          refs=[png], first_frame=png)

    def test_frontend_js_behavior(self):
        if not shutil.which("node"):
            self.skipTest("node not installed")
        res = subprocess.run(
            ["node", str(PKG_DIR / "tests" / "test_frontend.mjs")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(res.returncode, 0, f"node failed:\n{res.stdout}\n{res.stderr}")

    def test_timeout_must_be_positive(self):
        with self.assertRaises(ValueError):
            Client(self.url, timeout=0)
        with self.assertRaises(ValueError):
            Client(self.url, timeout=-5)

    def test_py_compile_all_python_files(self):
        py_files = sorted(PKG_DIR.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 10)
        for path in py_files:
            py_compile.compile(str(path), doraise=True)


class TestNodesHelpersMocked(unittest.TestCase):
    """Exercise nodes.py _save() and _proxy() without requiring ComfyUI or torch."""

    @classmethod
    def setUpClass(cls):
        cls._orig_modules = {}
        cls._tmpdir = tempfile.TemporaryDirectory()
        out_dir = cls._tmpdir.name

        # Minimal stubs for ComfyUI-only imports so nodes.py loads cleanly in pure Python.
        folder_paths = types.ModuleType("folder_paths")
        folder_paths.get_output_directory = lambda: out_dir
        folder_paths.get_save_image_path = lambda prefix, base, w, h: (
            os.path.join(base, "radiance"),
            "Radiance",
            1,
            "radiance",
            "Radiance",
        )

        class _FakeInput:
            def __init__(self, *a, **kw):
                self.args = a
                self.kwargs = kw

        class _FakeField:
            Input = _FakeInput
            Output = _FakeInput

        comfy_io = types.SimpleNamespace(
            ComfyNode=object,
            Schema=lambda **kw: kw,
            String=_FakeField,
            Combo=_FakeField,
            Int=_FakeField,
            Float=_FakeField,
            Image=_FakeField,
            Mask=_FakeField,
            Video=_FakeField,
            Audio=_FakeField,
            File3DAny=_FakeField,
            Hidden=types.SimpleNamespace(unique_id="uid"),
            FolderType=types.SimpleNamespace(output="output"),
            NodeOutput=lambda *a, **kw: (a, kw),
        )
        comfy_latest = types.ModuleType("comfy_api.latest")
        comfy_latest.Types = types.SimpleNamespace(File3D=lambda p: p)
        comfy_latest.io = comfy_io
        comfy_latest.ui = types.SimpleNamespace()
        comfy_input_impl = types.ModuleType("comfy_api.input_impl")
        comfy_input_impl.VideoFromFile = lambda p: p
        comfy_api = types.ModuleType("comfy_api")

        class _FakeResponse:
            def __init__(self, body=b"", status=200, content_type="application/json", headers=None):
                self.body = body
                self.status = status
                self.content_type = content_type
                self.headers = dict(headers or {})

        aiohttp_web = types.SimpleNamespace(
            Response=_FakeResponse,
            json_response=lambda data, status=200: _FakeResponse(
                json.dumps(data).encode("utf-8"), status, "application/json"
            ),
        )
        aiohttp_mod = types.ModuleType("aiohttp")
        aiohttp_mod.web = aiohttp_web
        server_mod = types.ModuleType("server")
        server_mod.PromptServer = None

        torch_mod = types.ModuleType("torch")
        torch_mod.cat = lambda xs, dim=0: xs

        stubs = {
            "folder_paths": folder_paths,
            "comfy_api": comfy_api,
            "comfy_api.latest": comfy_latest,
            "comfy_api.input_impl": comfy_input_impl,
            "aiohttp": aiohttp_mod,
            "server": server_mod,
            "torch": torch_mod,
        }
        for name, mod in stubs.items():
            cls._orig_modules[name] = sys.modules.get(name)
            sys.modules[name] = mod

        pkg_name = "_comfyui_radiance_testpkg"
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(PKG_DIR)]
        sys.modules[pkg_name] = pkg
        cls._orig_modules[pkg_name] = None

        cls.nodes = importlib.import_module(f"{pkg_name}.nodes")
        cls.srv = HTTPServer(("127.0.0.1", 0), _MockRadianceHandler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        for name, orig in cls._orig_modules.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig
        for k in list(sys.modules):
            if k.startswith("_comfyui_radiance_testpkg"):
                sys.modules.pop(k, None)
        cls._tmpdir.cleanup()

    def setUp(self):
        SEEN_HEADERS.clear()
        RESPONSES.clear()

    def test_save_blocks_path_traversal_ext(self):
        with self.assertRaises(ValueError):
            self.nodes._save(b"data", "../pwn")
        path, fname, sub = self.nodes._save(b"mesh", "glb")
        self.assertTrue(fname.endswith(".glb"))
        self.assertEqual(sub, "radiance")
        self.assertEqual(Path(path).read_bytes(), b"mesh")

    def test_proxy_injects_auth_header_blocks_csrf_and_redirects(self):
        RESPONSES["/v1/models"] = (200, "application/json", {"data": [{"id": "qwen4"}]})
        # Missing X-Radiance-Proxy header (e.g. drive-by <img> CSRF) -> 403
        csrf_req = types.SimpleNamespace(
            rel_url=types.SimpleNamespace(query={"server_url": self.url}),
            headers={},
        )
        res_csrf = asyncio.run(self.nodes._proxy("models", csrf_req))
        self.assertEqual(res_csrf.status, 403)
        self.assertEqual(len(SEEN_HEADERS), 0)

        # Cross-site Sec-Fetch-Site -> 403
        xsite_req = types.SimpleNamespace(
            rel_url=types.SimpleNamespace(query={"server_url": self.url}),
            headers={"X-Radiance-Proxy": "1", "Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(asyncio.run(self.nodes._proxy("models", xsite_req)).status, 403)

        # Valid same-origin proxy request with explicit key
        req = types.SimpleNamespace(
            rel_url=types.SimpleNamespace(query={"server_url": self.url}),
            headers={"X-Radiance-Proxy": "1", "X-Radiance-Api-Key": "proxy-secret"},
        )
        res = asyncio.run(self.nodes._proxy("models", req))
        self.assertEqual(res.status, 200)
        self.assertEqual(res.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(res.headers.get("Cache-Control"), "no-store")
        self.assertEqual(json.loads(res.body.decode("utf-8")), {"data": [{"id": "qwen4"}]})
        self.assertEqual(SEEN_HEADERS[0].get("authorization"), "Bearer proxy-secret")

        # Non-JSON HTML upstream response must NOT be relayed verbatim (SSRF mitigation) -> 502
        RESPONSES["/v1/models"] = (200, "text/html", b"<html>internal secret</html>")
        res_html = asyncio.run(self.nodes._proxy("models", req))
        self.assertEqual(res_html.status, 502)
        self.assertNotIn(b"internal secret", res_html.body)

        # Redirect must be blocked as 502
        RESPONSES["/v1/models"] = (302, "text/plain", b"nope")
        res_redir = asyncio.run(self.nodes._proxy("models", req))
        self.assertEqual(res_redir.status, 502)

        # Bad server_url returns 400
        bad_req = types.SimpleNamespace(
            rel_url=types.SimpleNamespace(query={"server_url": "file:///etc/passwd"}),
            headers={"X-Radiance-Proxy": "1"},
        )
        res_bad = asyncio.run(self.nodes._proxy("models", bad_req))
        self.assertEqual(res_bad.status, 400)

    def test_all_five_nodes_expose_api_key_input_after_timeout(self):
        for name, cls in self.nodes.NODE_CLASS_MAPPINGS.items():
            schema = cls.define_schema()
            input_names = [inp.args[0] for inp in schema["inputs"]]
            self.assertIn("api_key", input_names, f"{name} missing api_key input")
            self.assertEqual(
                input_names.index("api_key"),
                input_names.index("timeout") + 1,
                f"{name} must place api_key right after timeout to preserve widget order",
            )


if __name__ == "__main__":
    unittest.main()
