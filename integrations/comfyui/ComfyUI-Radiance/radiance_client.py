"""Radiance: ComfyUI nodes that call a radiance server, one node per modality, every model.

This module is the pure part: HTTP client, capability lookup, size law, request builders,
job-progress helpers and media converters. It imports without ComfyUI or torch, so it is
unit-tested anywhere. The ComfyUI node classes live in nodes.py. Model ids, edit support, size
laws and adapter lists come from the server itself (GET /v1/models, GET /v1/loras?model=ID), so
a model the server learns tomorrow works here without a node change.
"""
from __future__ import annotations

import base64
import binascii
import io
import ipaddress
import json
import math
import os
import re
import socket
import time
import wave
from urllib.parse import quote, unquote, urlsplit

import numpy as np
import requests
from PIL import Image, UnidentifiedImageError

LOG = "Radiance"
DEFAULT_TIMEOUT = 1800.0
MODELS_TIMEOUT = 10.0
MAX_SEED = 2**53 - 1  # the server reads a seed as a double: the largest exact integer
API_KEY_ENV = "RADIANCE_API_KEY"
API_KEY_ORIGINS_ENV = "RADIANCE_API_KEY_ORIGINS"
MAX_ERROR_BYTES = 64 * 1024
MAX_MODELS_BYTES = 4 * 1024 * 1024
MAX_JSON_BYTES = 256 * 1024 * 1024
MAX_MEDIA_BYTES = 1024 * 1024 * 1024
MAX_DECODED_PIXELS = 178_956_970  # Pillow default decompression-bomb ceiling
_SAFE_EXT_RE = re.compile(r"^[A-Za-z0-9]{1,16}$")
_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9._:@-]{1,128}$")
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class RadianceError(RuntimeError):
    """A radiance server refusal, with its message and field so the node can show them."""

    def __init__(self, msg, status=0, param=None):
        super().__init__(msg)
        self.status, self.param = status, param


# The only upstream paths the ComfyUI routes /radiance/models and /radiance/loras proxy.
PROXY_PATHS = {"models": "/v1/models", "loras": "/v1/loras"}


def _origin_of(url: str) -> tuple[str, str, int] | None:
    """Return canonical (scheme, lower_host, port) for an http(s) URL, or None if invalid."""
    try:
        parts = urlsplit(str(url or "").strip())
        if parts.scheme not in ("http", "https") or not parts.hostname:
            return None
        port = parts.port
    except ValueError:
        return None
    if port is None:
        port = 443 if parts.scheme == "https" else 80
    return (parts.scheme.lower(), parts.hostname.lower(), port)


def _env_key_allowed_for(server_url: str | None) -> bool:
    """True when the process-wide RADIANCE_API_KEY may be sent to `server_url`.
    Default-safe: loopback hosts always qualify; remote hosts require an explicit origin match in
    RADIANCE_API_KEY_ORIGINS (comma-separated http(s)://host[:port]). Prevents drive-by CSRF and
    untrusted shared workflows from exfiltrating the environment token."""
    if not server_url:
        return False
    target = _origin_of(server_url)
    if target is None:
        return False
    host = target[1]
    if host in _LOOPBACK_HOSTS:
        return True
    try:
        if ipaddress.ip_address(host).is_loopback:
            return True
    except ValueError:
        pass
    raw = os.environ.get(API_KEY_ORIGINS_ENV, "")
    for item in raw.split(","):
        item = item.strip()
        if item and _origin_of(item) == target:
            return True
    return False


def resolve_api_key(api_key=None, server_url: str | None = None) -> str:
    """Resolve an optional Bearer token: explicit input first, then RADIANCE_API_KEY env var
    (only when `server_url` is loopback or listed in RADIANCE_API_KEY_ORIGINS, or when no
    `server_url` is supplied). Returns "" when unset. Enforces printable ASCII (RFC 6750)."""
    key = str(api_key or "").strip()
    if not key:
        if server_url is None or _env_key_allowed_for(server_url):
            key = os.environ.get(API_KEY_ENV, "").strip()
    if any(ord(c) < 0x21 or ord(c) > 0x7E for c in key):
        raise ValueError("api_key must contain only printable ASCII characters without spaces")
    return key


def auth_headers(api_key=None, server_url: str | None = None) -> dict[str, str]:
    """Return {'Authorization': 'Bearer <key>'} when a key is configured, else {}."""
    key = resolve_api_key(api_key, server_url=server_url)
    return {"Authorization": f"Bearer {key}"} if key else {}


def validate_server_url(server_url) -> str:
    """Validate and normalize a plain http(s)://host[:port][/path] base URL without credentials,
    control characters, query/fragment, backslashes, link-local/metadata IPs, or path traversal."""
    base = str(server_url or "").strip().rstrip("/")
    if not base:
        raise ValueError("server_url is empty: give http://<host>:<port>")
    parts = urlsplit(base)
    if parts.username is not None or parts.password is not None:
        raise ValueError("server_url must not embed credentials; use api_key or RADIANCE_API_KEY")
    if any(ord(c) <= 0x20 or ord(c) == 0x7F for c in base):
        raise ValueError("server_url must not contain whitespace or control characters")
    if "\\" in base:
        raise ValueError("server_url must not contain backslashes")
    if parts.scheme not in ("http", "https") or not parts.netloc or not parts.hostname:
        raise ValueError(f"server_url must be http://<host>:<port> or https://..., not {base!r}")
    try:
        port = parts.port
    except ValueError:
        raise ValueError(f"server_url has an invalid port: {base!r}") from None
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"server_url port out of range: {port}")
    try:
        ip = ipaddress.ip_address(parts.hostname)
    except ValueError:
        ip = None
    if ip is not None and (ip.is_link_local or ip.is_unspecified or ip.is_multicast):
        raise ValueError(f"server_url host {parts.hostname!r} is not allowed")
    if "?" in base or "#" in base:
        raise ValueError(f"server_url must not carry a query or fragment: {base!r}")
    decoded_path = unquote(parts.path)
    if "\\" in decoded_path or ".." in decoded_path.split("/"):
        raise ValueError(f"server_url must not contain '..' path segments: {base!r}")
    return base


def validate_job_id(job_id) -> str:
    """Ensure a server-returned job id is a safe single path segment."""
    if (not isinstance(job_id, str)
            or not _SAFE_JOB_ID_RE.fullmatch(job_id)
            or job_id in (".", "..")
            or ".." in job_id):
        raise RadianceError(f"the server returned an invalid job id: {job_id!r}")
    return job_id


def validate_file_ext(ext) -> str:
    """Ensure an output file extension is plain alphanumeric with no path separators."""
    s = str(ext or "").strip().lower()
    if not _SAFE_EXT_RE.fullmatch(s):
        raise ValueError(f"invalid file extension: {ext!r}")
    return s


def check_resolved_host(url: str) -> None:
    """Resolve `url`'s hostname and reject link-local/metadata, unspecified, or multicast IPs
    (defense against DNS rebinding to cloud metadata such as 169.254.169.254 while preserving
    loopback and legitimate private-LAN Radiance hosts)."""
    parts = urlsplit(str(url or "").strip())
    host = parts.hostname
    if not host:
        raise RadianceError("server_url has no hostname")
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError as e:
        raise RadianceError(f"invalid port in server_url: {e}") from None
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return  # let requests surface the normal ConnectionError
    for _, _, _, _, sockaddr in infos:
        addr = sockaddr[0].split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if ip.is_link_local or ip.is_unspecified or ip.is_multicast:
            raise RadianceError(f"refusing connection to disallowed resolved address {addr!r}")


def check_auth_transport(url: str, has_auth: bool) -> None:
    """Refuse sending a Bearer token over plaintext http:// to non-loopback hosts unless that
    origin is explicitly allowlisted in RADIANCE_API_KEY_ORIGINS (or RADIANCE_ALLOW_INSECURE_HTTP_AUTH=1)."""
    if not has_auth:
        return
    origin = _origin_of(url)
    if origin is None or origin[0] == "https":
        return
    if os.environ.get("RADIANCE_ALLOW_INSECURE_HTTP_AUTH") == "1":
        return
    if _env_key_allowed_for(url):
        return
    raise RadianceError(
        "refusing to send Authorization header over plaintext http:// to a non-loopback host; "
        f"use https:// or explicitly allowlist the origin in {API_KEY_ORIGINS_ENV}"
    )


def read_bounded(response, max_bytes: int, label: str = "response",
                 deadline: float | None = None) -> bytes:
    """Read an HTTP response body up to `max_bytes`, aborting immediately if exceeded or if
    `deadline` (time.monotonic()) expires."""
    cl = response.headers.get("Content-Length")
    if cl is not None:
        try:
            expected = int(cl)
        except ValueError:
            expected = -1
        if expected > max_bytes:
            raise RadianceError(f"{label} is too large ({expected} bytes > {max_bytes} limit)",
                                status=getattr(response, "status_code", 0))
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_content(chunk_size=65536):
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError(f"{label} exceeded its total read deadline")
        if not chunk:
            continue
        total += len(chunk)
        if total > max_bytes:
            raise RadianceError(f"{label} exceeded the {max_bytes} byte limit",
                                status=getattr(response, "status_code", 0))
        chunks.append(chunk)
    return b"".join(chunks)


def proxy_target(kind, server_url, model=None) -> str:
    """The upstream URL for one of ComfyUI's list routes: `<server_url>/v1/models`, or
    `<server_url>/v1/loras?model=<model>`, which always names the model (a server with several
    refuses a bare /v1/loras). ValueError for an unknown kind, a missing model, or a server_url
    that is not a plain http(s)://host[:port][/path] address."""
    if kind not in PROXY_PATHS:
        raise ValueError(f"unknown list {kind!r}: only {', '.join(sorted(PROXY_PATHS))}")
    base = validate_server_url(server_url)
    url = base + PROXY_PATHS[kind]
    if kind == "loras":
        model = str(model or "").strip()
        if not model:
            raise ValueError("listing adapters needs a model")
        url += "?model=" + quote(model, safe="")
    return url


def caps_of(cards, model) -> dict | None:
    """The capabilities of `model` among the server's /v1/models cards ({} for a card that has
    none yet), or None when the server lists no such model."""
    for card in cards or ():
        if isinstance(card, dict) and card.get("id") == model:
            caps = card.get("capabilities")
            return dict(caps) if isinstance(caps, dict) else {}
    return None


# ---------------------------------------------------------------- size law

def parse_size(text: str) -> tuple[int, int]:
    """'WxH' in any casing/spacing."""
    parts = str(text or "").strip().lower().replace("*", "x").split("x")
    if len(parts) != 2:
        raise ValueError('size must be "WIDTHxHEIGHT", such as 1024x1024, or "auto"')
    try:
        w, h = int(parts[0]), int(parts[1])
    except ValueError:
        raise ValueError(f'"{text}" is not a size: give WIDTHxHEIGHT, such as 1024x1024') from None
    if w < 1 or h < 1:
        raise ValueError("each side must be at least 1 pixel")
    return w, h


def snap_size(w: int, h: int, caps: dict) -> tuple[int, int]:
    """The largest size at about the requested ratio inside the model's declared law (a
    multiple a side, an area cap). Sides below one grid step round up to it. (0, 0) passes
    through as 'auto'. The server re-validates; this only avoids a request it would refuse."""
    if not w or not h:
        return 0, 0
    mult = int(caps.get("image_size_multiple") or 0)
    max_px = int(caps.get("image_max_output_pixels") or 0)
    if mult > 1:
        w = max(mult, w // mult * mult)
        h = max(mult, h // mult * mult)
    if max_px > 0 and w * h > max_px:
        scale = (max_px / float(w * h)) ** 0.5
        w = max(1, int(w * scale))
        h = max(1, int(h * scale))
        if mult > 1:
            w = max(mult, w // mult * mult)
            h = max(mult, h // mult * mult)
        if mult > 1 and w * h > max_px:
            if w >= h and w > mult:
                w = max(mult, (max_px // h) // mult * mult)
            elif h > mult:
                h = max(mult, (max_px // w) // mult * mult)
            if w * h > max_px and w > mult:
                w = max(mult, (max_px // h) // mult * mult)
            if w * h > max_px and h > mult:
                h = max(mult, (max_px // w) // mult * mult)
    if max_px > 0 and w * h > max_px:
        raise ValueError(f"{w}x{h} needs {w * h} px, this model makes at most {max_px}")
    return w, h


# ---------------------------------------------------------------- request builders

def _seed(seed):
    """None or a negative value means 'let the server draw one'."""
    if seed is None:
        return None
    s = int(seed)
    if s < 0:
        return None
    if s > MAX_SEED:
        raise ValueError(f"seed must be at most {MAX_SEED}")
    return s


def _split_loras(text) -> list[str]:
    return [x.strip() for x in str(text or "").split(",") if x.strip()]


def _prompt(text, what="prompt") -> str:
    text = (text or "").strip()
    if not text:
        raise ValueError(f"the {what} is empty")
    return text


def _size_field(size, caps=None) -> str:
    """The request's `size`: "auto", or WIDTHxHEIGHT, snapped to the card's size law when
    `caps` is given."""
    size = str(size or "auto").strip()
    if size.lower() == "auto":
        return "auto"
    w, h = parse_size(size)
    if caps is not None:
        w, h = snap_size(w, h, caps)
    return f"{w}x{h}"


def image_request(model, prompt, size, n, seed, negative, cfg, steps, loras, caps,
                  refs=(), mask=None, output_format="", background=""):
    """(body, files, path) for one image job. `refs` is a list of (name, bytes, mime); empty
    means generation. Checks run only for capabilities the card declares, so a card with no
    capabilities yet passes straight to the server, which has the last word."""
    caps = caps or {}
    refs = list(refs or [])
    body = {"model": model, "prompt": _prompt(prompt), "size": _size_field(size, caps)}

    n = int(n or 1)
    limit = caps.get("image_max_batch")
    if limit and n > int(limit):
        raise ValueError(f"this model makes at most {limit} pictures a request")
    if n > 1:
        body["n"] = n

    s = _seed(seed)
    if s is not None:
        body["seed"] = s

    negative = (negative or "").strip()
    if negative:
        if caps.get("image_negative_prompt") is False:
            raise ValueError("this model takes no negative prompt: it is guidance-distilled")
        body["negative_prompt"] = negative
    if cfg and float(cfg) > 0:
        if not negative:
            raise ValueError("cfg/guidance needs a negative_prompt")
        body["true_cfg_scale"] = float(cfg)

    steps = int(steps or 0)
    fixed = caps.get("image_fixed_steps")
    if steps > 0:
        if fixed and steps != int(fixed):
            raise ValueError(f"this model always runs {fixed} steps: leave steps at 0")
        if not fixed:
            body["num_inference_steps"] = steps

    if output_format:
        if output_format not in ("png", "jpeg", "webp"):
            raise ValueError("output_format is png, jpeg or webp")
        body["output_format"] = output_format
    if background and background != "auto":
        if background == "transparent" and caps and not caps.get("image_transparent"):
            raise ValueError("this model cannot make a transparent background")
        body["background"] = background

    adapters = _split_loras(loras)
    if adapters:
        body["loras"] = adapters

    if mask is not None and not refs:
        raise ValueError("a mask needs image_1: it marks the area of that picture to repaint")
    if not refs:
        return body, None, "/v1/images/generations"
    if caps and not caps.get("image_edit"):
        raise ValueError(f"{model} does not support edits: use /v1/images/generations "
                         "or another model")
    max_refs = caps.get("image_max_ref_images")
    if max_refs is not None and len(refs) > int(max_refs):
        raise ValueError(f"this model takes at most {max_refs} reference pictures")
    if mask is not None and caps and not caps.get("image_edit_mask"):
        raise ValueError(f"{model} cannot repaint with a mask")
    field = "image" if len(refs) == 1 else "image[]"
    files = [(field, r) for r in refs]
    if mask is not None:
        files.append(("mask", mask))
    return body, files, "/v1/images/edits"


def video_request(model, prompt, size, seconds, seed, steps, sampler, shift, audio_shift,
                  loras, negative, caps, refs=(), task="", first_frame=None, last_frame=None):
    """(body, files, path) for one /v1/videos job. `refs` are (name, bytes, mime) pictures."""
    caps = caps or {}
    refs = list(refs or [])
    if refs and (first_frame is not None or last_frame is not None):
        raise ValueError("ref_image_* cannot be combined with first_frame or last_frame: "
                         "connect either reference images or keyframes")
    if task in ("", "auto", None):
        if refs:
            task = "ref2va"
        elif first_frame is not None and last_frame is not None:
            task = "fl2va"
        elif first_frame is not None:
            task = "i2va"
        elif last_frame is not None:
            task = "l2va"
        else:
            task = "t2va"
    body = {"model": model, "task": task, "prompt": _prompt(prompt), "size": _size_field(size)}
    if seconds and float(seconds) > 0:
        body["seconds"] = float(seconds)
    s = _seed(seed)
    if s is not None:
        body["seed"] = s
    if steps and int(steps) > 0:
        body["num_inference_steps"] = int(steps)
    if sampler:
        offered = caps.get("video_samplers") or []
        if offered and sampler not in offered:
            if len(offered) != 1:
                raise ValueError(f"sampler {sampler} is not offered by this model: "
                                 f"{', '.join(offered)}")
            sampler = offered[0]
        body["sampler"] = sampler
    if shift and float(shift) > 0 and (not caps or "video_shift" in caps):
        body["shift"] = float(shift)
    if audio_shift and float(audio_shift) > 0 and (not caps or "video_audio_shift" in caps):
        body["audio_shift"] = float(audio_shift)
    negative = (negative or "").strip()
    if negative:
        if caps and not caps.get("video_negative_prompt"):
            raise ValueError("this model takes no negative prompt: it is guidance-distilled")
        body["negative_prompt"] = negative
    adapters = _split_loras(loras)
    if adapters:
        body["loras"] = adapters

    files = []
    if first_frame is not None or last_frame is not None:
        if caps and not caps.get("video_keyframes"):
            raise ValueError(f"{model} cannot pin a first or last frame")
        if first_frame is not None:
            files.append(("first_frame", first_frame))
        if last_frame is not None:
            files.append(("last_frame", last_frame))
    if refs:
        if caps:
            limit = caps.get("video_max_ref_images")
            if not limit:
                raise ValueError(f"{model} takes no reference pictures")
            if len(refs) > int(limit):
                raise ValueError(f"{model} takes at most {limit} reference pictures")
        files += [(f"ref_image_{i + 1}", r) for i, r in enumerate(refs)]
    return body, (files or None), "/v1/videos"


def speech_request(model, input_text, voice, instructions, speed, duration, seed=None):
    """(body, path) for /v1/audio/speech. Only what is non-empty or not the default is sent:
    models with their own tempo refuse any speed but exactly 1."""
    body = {"model": model, "input": _prompt(input_text, "input"), "response_format": "wav"}
    if (voice or "").strip():
        body["voice"] = voice.strip()
    if (instructions or "").strip():
        body["instructions"] = instructions.strip()
    if speed and float(speed) != 1.0:
        body["speed"] = float(speed)
    if duration and float(duration) > 0:
        body["duration"] = float(duration)
    s = _seed(seed)
    if s is not None:
        body["seed"] = s
    return body, "/v1/audio/speech"


def chat_request(model, prompt, system, max_tokens, temperature):
    """(body, path) for /v1/chat/completions. A negative temperature means the model's own."""
    messages = []
    if (system or "").strip():
        messages.append({"role": "system", "content": system.strip()})
    messages.append({"role": "user", "content": _prompt(prompt)})
    body = {"model": model, "messages": messages}
    if max_tokens and int(max_tokens) > 0:
        body["max_tokens"] = int(max_tokens)
    if temperature is not None and float(temperature) >= 0:
        body["temperature"] = float(temperature)
    return body, "/v1/chat/completions"


def chat_text(reply) -> str:
    """The reply's text. A thinking model can spend all of max_tokens on its reasoning and
    stop with no answer; that is an error the user can fix, not an empty string."""
    try:
        choice = reply["choices"][0]
        message = choice["message"]
        raw_content = message.get("content")
    except (KeyError, IndexError, TypeError, AttributeError):
        raise RadianceError("the server returned no message") from None
    if isinstance(raw_content, list):
        text = "".join(
            p.get("text", "") for p in raw_content
            if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
    elif isinstance(raw_content, str):
        text = raw_content
    else:
        text = ""
    if not text and choice.get("finish_reason") == "length":
        usage = reply.get("usage")
        details = usage.get("completion_tokens_details") if isinstance(usage, dict) else None
        spent = details.get("reasoning_tokens") if isinstance(details, dict) else None
        on = "most likely on its reasoning"
        if spent:
            on += f" ({spent} reasoning tokens)"
        raise RadianceError(f"the model used all of max_tokens before answering, {on}: "
                            f"raise max_tokens")
    return text


def shape_request(model, image_png, seed, resolution, steps, guidance, ftype, caps):
    """(body, path) for one /generate shape job. `image_png` is the picture's PNG bytes; the
    server reads base64. Checks run only for capabilities the card declares, so a card with no
    capabilities yet passes straight to the server, which has the last word."""
    caps = caps or {}
    body = {"model": model, "image": base64.b64encode(image_png).decode("ascii")}
    s = _seed(seed)
    if s is not None:
        body["seed"] = s
    if steps and int(steps) > 0:
        st = int(steps)
        max_steps = caps.get("shape_max_steps")
        if max_steps and st > int(max_steps):
            raise ValueError(f"this model runs at most {max_steps} steps")
        body["num_inference_steps"] = st
    if resolution and int(resolution) > 0:
        r = int(resolution)
        rng = caps.get("shape_resolutions")
        if rng and not (int(rng[0]) <= r <= int(rng[1])):
            raise ValueError(f"octree_resolution must be {rng[0]}..{rng[1]} on this model")
        body["octree_resolution"] = r
    if guidance and float(guidance) > 0:
        body["guidance_scale"] = float(guidance)
    if ftype:
        ftype = validate_file_ext(ftype)
        offered = caps.get("shape_formats")
        if offered and ftype not in offered:
            raise ValueError(f"type {ftype!r} is not one this model writes: "
                             f"{', '.join(offered)}")
        body["type"] = ftype
    return body, "/generate"


# ---------------------------------------------------------------- HTTP client

class Client:
    """One server's HTTP face: JSON, multipart, bytes, and a job poller. No model, no VRAM."""

    def __init__(self, base_url, timeout=DEFAULT_TIMEOUT, api_key=None):
        self.base = (base_url or "").strip().rstrip("/")
        t = float(DEFAULT_TIMEOUT if timeout is None else timeout)
        if not math.isfinite(t) or t <= 0:
            raise ValueError("timeout must be positive")
        self.timeout = t
        self._api_key = resolve_api_key(api_key, server_url=self.base)
        self.sess = requests.Session()

    def close(self):
        self.sess.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _send_bytes(self, method, path, timeout=None, max_bytes=MAX_JSON_BYTES, **kw) -> bytes:
        if not self.base:
            raise RadianceError("server_url is empty: give http://<host>:<port>")
        try:
            base = validate_server_url(self.base)
        except ValueError as e:
            raise RadianceError(str(e)) from None
        if not isinstance(path, str) or not path.startswith("/") or any(
                ord(c) < 0x20 or ord(c) == 0x7F for c in path):
            raise RadianceError(f"invalid request path: {path!r}")
        req_timeout = float(timeout) if timeout is not None else self.timeout
        if not math.isfinite(req_timeout) or req_timeout <= 0:
            raise ValueError("timeout must be positive")
        headers = dict(kw.pop("headers", None) or {})
        lower_keys = {k.lower() for k in headers}
        if "accept-encoding" not in lower_keys:
            headers["Accept-Encoding"] = "identity"
        if self._api_key and "authorization" not in lower_keys:
            headers["Authorization"] = f"Bearer {self._api_key}"
        has_auth = "authorization" in {k.lower() for k in headers}
        check_auth_transport(base, has_auth)
        check_resolved_host(base)
        deadline = time.monotonic() + req_timeout
        r = None
        try:
            r = self.sess.request(method, base + path, timeout=req_timeout,
                                  headers=headers, allow_redirects=False,
                                  stream=True, **kw)
            if 300 <= r.status_code < 400:
                raise RadianceError(
                    f"the radiance server at {base} redirected {path} (HTTP {r.status_code}); "
                    "point server_url directly at the server", r.status_code)
            if r.status_code >= 400:
                self._raise_http_error(r)
            return read_bounded(r, max_bytes, label=f"{base}{path}", deadline=deadline)
        except requests.ConnectionError as e:
            raise RadianceError(f"cannot reach the radiance server at {base}: {e}") from e
        except requests.Timeout as e:
            raise TimeoutError(f"the radiance server at {base} did not answer {path} "
                               f"in {req_timeout:g} s") from e
        except requests.RequestException as e:
            raise RadianceError(f"request to {base}{path} failed: {e}") from e
        finally:
            if r is not None:
                r.close()

    @staticmethod
    def _raise_http_error(r):
        raw = bytearray()
        for chunk in r.iter_content(chunk_size=16384):
            if not chunk:
                continue
            rem = MAX_ERROR_BYTES - len(raw)
            if rem <= 0:
                break
            raw.extend(chunk[:rem])
            if len(raw) >= MAX_ERROR_BYTES:
                break
        text = raw.decode("utf-8", errors="replace")
        msg, param = text[:400], None
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict):
            msg, param = err.get("message") or msg, err.get("param")
        elif err:
            msg = str(err)
        raise RadianceError(msg or f"HTTP {r.status_code}", r.status_code, param)

    def _parse_json(self, raw: bytes, path: str):
        try:
            return json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError as e:
            raise RadianceError(f"the radiance server at {self.base} returned invalid JSON "
                                f"for {path}: {e}") from None

    def get_json(self, path, timeout=None, max_bytes=MAX_JSON_BYTES):
        return self._parse_json(
            self._send_bytes("GET", path, timeout=timeout, max_bytes=max_bytes), path)

    def get_bytes(self, path, timeout=None, max_bytes=MAX_MEDIA_BYTES):
        return self._send_bytes("GET", path, timeout=timeout, max_bytes=max_bytes)

    def post_json(self, path, body, max_bytes=MAX_JSON_BYTES):
        return self._parse_json(
            self._send_bytes("POST", path, max_bytes=max_bytes, json=body), path)

    def post_form(self, path, fields, files, max_bytes=MAX_JSON_BYTES):
        return self._parse_json(
            self._send_bytes("POST", path, max_bytes=max_bytes, data=fields, files=files), path)

    def post_json_bytes(self, path, body, max_bytes=MAX_MEDIA_BYTES):
        """POST JSON, return the raw body (speech answers with audio bytes)."""
        return self._send_bytes("POST", path, max_bytes=max_bytes, json=body)

    def delete(self, path):
        return self._send_bytes("DELETE", path, timeout=30, max_bytes=MAX_ERROR_BYTES)

    def models(self) -> list[dict]:
        payload = self.get_json("/v1/models", timeout=MODELS_TIMEOUT, max_bytes=MAX_MODELS_BYTES)
        if not isinstance(payload, dict):
            raise RadianceError("the server returned an invalid /v1/models response")
        data = payload.get("data")
        if data is None:
            return []
        if not isinstance(data, list):
            raise RadianceError("the server returned a non-list /v1/models data field")
        return list(data)

    @staticmethod
    def images_b64(reply, max_items: int | None = None) -> list[bytes]:
        if not isinstance(reply, dict):
            raise RadianceError("the server returned no picture")
        items = reply.get("data")
        if not isinstance(items, list):
            raise RadianceError("the server returned no picture")
        if max_items is not None and len(items) > max_items:
            raise RadianceError(
                f"the server returned {len(items)} picture(s), exceeding expected limit {max_items}")
        out = []
        for item in items:
            if isinstance(item, dict) and item.get("b64_json"):
                try:
                    out.append(base64.b64decode(item["b64_json"], validate=True))
                except (binascii.Error, ValueError, TypeError) as e:
                    raise RadianceError(f"the server returned invalid base64 image data: {e}") from None
        if not out:
            raise RadianceError("the server returned no picture")
        return out

    def poll_job(self, path, fetch=None, timeout=None, interval=3.0, on_progress=None):
        """Poll a {status, progress} job until it is done. `fetch` is injectable for tests;
        `on_progress(progress, job)` may raise to stop (the node cancels the job then)."""
        limit = self.timeout if timeout is None else float(timeout)
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("timeout must be positive")
        deadline = time.monotonic() + limit
        last_status = "unknown"
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0 and last_status != "unknown":
                raise TimeoutError(f"the job is still {last_status} after {int(limit)} s")
            job = fetch() if fetch else self.get_json(path, timeout=min(60.0, max(1.0, rem)),
                                                      max_bytes=MAX_MODELS_BYTES)
            if not isinstance(job, dict):
                raise RadianceError("the server returned a malformed job status")
            status = job.get("status")
            last_status = status or "unknown"
            prog = job.get("progress")
            valid_prog = (isinstance(prog, (int, float)) and not isinstance(prog, bool)
                          and math.isfinite(float(prog)))
            if on_progress:
                on_progress(float(prog) if valid_prog else None, job)
            if status == "completed":
                return job
            if status in ("failed", "cancelled"):
                err = job.get("error")
                msg = err.get("message", "") if isinstance(err, dict) else str(err or "")
                raise RadianceError(f"the job {status}: {msg or 'no reason given'}",
                                    param=job.get("err_code"))
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"the job is still {status} after {int(limit)} s")
            time.sleep(min(interval, rem))


# ---------------------------------------------------------------- job progress
# What the video node shows while it polls a job, and the order rule for numbered inputs.

def leading(items, prefix):
    """The number of connected inputs at the front of `items`; a gap is refused, since the
    input's number is the reference's number in the request."""
    n = 0
    while n < len(items) and items[n] is not None:
        n += 1
    for i in range(n, len(items)):
        if items[i] is not None:
            raise ValueError(f"{prefix}_{i + 1} is connected but {prefix}_{n + 1} is not: "
                             "fill the inputs in order")
    return n


def fmt_secs(s):
    """Whole seconds, or minutes and seconds from 90 s up."""
    s = int(max(0.0, float(s)) + 0.5)
    return f"{s}s" if s < 90 else f"{s // 60}m {s % 60:02d}s"


class Pace:
    """Seconds a step, measured from the job's steps_done between polls. A poll every 3 s sees a
    longer step as a single increment, so the time between two polls is not a step's time: the
    rate is taken over at least two steps, then smoothed so it follows a change of pace."""

    def __init__(self):
        self.t = None
        self.done = None
        self.sps = None

    def update(self, job, now):
        done = job.get("steps_done")
        if not isinstance(done, int):
            return self.sps
        if self.t is None:
            if done > 0:  # from the first finished step, so the encoders' time is not a step's
                self.t, self.done = now, done
        elif done - self.done >= 2:
            rate = (now - self.t) / (done - self.done)
            if rate > 0:
                self.sps = rate if self.sps is None else 0.4 * rate + 0.6 * self.sps
            self.t, self.done = now, done
        return self.sps


def progress_line(job, elapsed, sps):
    """The console line for a poll: progress, steps, pace, time left and time taken."""
    if job.get("status") == "queued":
        return f"queued, elapsed {fmt_secs(elapsed)}"
    p = job.get("progress")
    p = float(p) if isinstance(p, (int, float)) else 0.0
    parts = [f"{p:.0f}%"]
    done, total = job.get("steps_done"), job.get("steps_total")
    steps = isinstance(done, int) and isinstance(total, int) and total > 0
    if steps:
        parts.append(f"step {done}/{total}")
    if sps:
        parts.append(f"{sps:.1f} s/step")
    if steps and sps and 0 < done < total:
        parts.append(f"eta ~{fmt_secs((total - done) * sps)} and the decode")
    elif steps and done == total:
        parts.append("decoding")
    parts.append(f"elapsed {fmt_secs(elapsed)}")
    return ", ".join(parts)


# ---------------------------------------------------------------- media converters
# numpy + PIL only; a torch tensor is accepted on the way in and returned on the way out when
# torch is importable (inside ComfyUI it always is), so these run and are tested without torch.

def _as_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def _to_comfy(arr):
    """A float32 numpy array as a torch tensor when torch exists (ComfyUI), else unchanged."""
    try:
        import torch
    except ImportError:
        return arr
    return torch.from_numpy(np.ascontiguousarray(arr))


def png_from_image_tensor(image) -> bytes:
    """The first frame of a ComfyUI IMAGE [B, H, W, C] (0..1) as RGB PNG bytes."""
    arr = _as_numpy(image)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"expected an IMAGE [B, H, W, C], got shape {tuple(arr.shape)}")
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    arr = (np.clip(arr[..., :3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue()


def image_tensor_from_png(raw: bytes, max_pixels: int | None = None):
    """PNG/JPEG/WEBP bytes as a ComfyUI IMAGE [1, H, W, 3] float32 in 0..1. A transparent
    background is composited on white. Rejects images exceeding `max_pixels` before decoding."""
    limit = MAX_DECODED_PIXELS if max_pixels is None else max_pixels
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if limit <= 0 or im.width * im.height > limit:
                raise RadianceError(
                    f"image dimensions {im.width}x{im.height} exceed the "
                    f"{limit}-pixel safety limit")
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.getchannel("A"))
                rgb = bg
            else:
                rgb = im.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as e:
        raise RadianceError(f"the server returned unreadable image data: {e}") from None
    return _to_comfy(arr[None, ...])


def mask_png(mask, size=None) -> bytes:
    """A ComfyUI MASK ([B, H, W] or [H, W], 1 = repaint) as the PNG radiance reads: it repaints
    where the mask is transparent, so alpha = (1 - mask) * 255. `size` (w, h) resizes it to the
    reference picture, which the server requires."""
    arr = _as_numpy(mask)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"expected a MASK [B, H, W], got shape {tuple(arr.shape)}")
    alpha = ((1.0 - np.clip(arr, 0.0, 1.0)) * 255.0 + 0.5).astype(np.uint8)
    a = Image.fromarray(alpha, "L")
    if size and a.size != tuple(size):
        a = a.resize(tuple(size), Image.NEAREST)
    im = Image.new("RGBA", a.size, (255, 255, 255, 255))
    im.putalpha(a)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def rgba_png(image, mask=None) -> bytes:
    """The first frame of a ComfyUI IMAGE [B, H, W, C] (0..1) as an RGBA PNG for the shape
    routes. A fourth channel is the alpha; otherwise an optional MASK (1 = cut away, as
    LoadImage outputs it) becomes alpha = 1 - mask, resized to the picture when their sizes
    differ; with neither, the PNG is opaque."""
    arr = _as_numpy(image)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"expected an IMAGE [B, H, W, C] with 3 or 4 channels, "
                         f"got shape {tuple(arr.shape)}")
    rgb = (np.clip(arr[..., :3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if arr.shape[-1] == 4:
        alpha = (np.clip(arr[..., 3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    elif mask is not None:
        m = _as_numpy(mask)
        if m.ndim == 3:
            m = m[0]
        if m.ndim != 2:
            raise ValueError(f"expected a MASK [B, H, W], got shape {tuple(m.shape)}")
        alpha = ((1.0 - np.clip(m, 0.0, 1.0)) * 255.0 + 0.5).astype(np.uint8)
        if alpha.shape != (rgb.shape[0], rgb.shape[1]):
            a = Image.fromarray(alpha, "L").resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST)
            alpha = np.asarray(a)
    else:
        alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    im = Image.fromarray(rgb, "RGB").convert("RGBA")
    im.putalpha(Image.fromarray(alpha, "L"))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def audio_from_wav(raw: bytes) -> dict:
    """WAV bytes (8/16/32-bit PCM) as a ComfyUI AUDIO {'waveform': [1, C, N], 'sample_rate'}."""
    try:
        with wave.open(io.BytesIO(raw), "rb") as w:
            ch, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError, OSError) as e:
        raise RadianceError(f"the server returned unreadable WAV data: {e}") from None
    if ch < 1 or rate < 1:
        raise RadianceError(f"the server sent invalid WAV parameters (channels={ch}, rate={rate})")
    if width not in (1, 2, 4):
        raise RadianceError(f"the server sent {8 * width}-bit WAV, which this node cannot read")
    frame_bytes = ch * width
    if len(frames) % frame_bytes != 0:
        raise RadianceError("the server sent truncated WAV frame data")
    if width == 1:
        x = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        x = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    else:
        x = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    wf = x.reshape(-1, ch).T[None, ...]  # [1, C, N]
    return {"waveform": _to_comfy(np.ascontiguousarray(wf)), "sample_rate": rate}
