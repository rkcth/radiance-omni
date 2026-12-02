#!/usr/bin/env python3
"""Inspect or convert CAST / control-vector GGUF bundles between Radiance layouts.

Supports both:
  - Radiance CAST v3+ layout:
      router.mu [n_embd], router.w [n_embd, R], direction.<l> [n_embd, E] or [hc*n_embd, E]
  - Code-000 RadianceHy4Flash layout:
      controlvector.per_stream = 1
      router.mu [n_embd, hc], router.w [n_embd, hc*R], direction.<l> [n_embd, hc*E]

Usage:
  python3 scripts/convert_cast_bundle.py inspect path/to/bundle.gguf [--hc 4]
  python3 scripts/convert_cast_bundle.py to-code000 in.gguf out.gguf --hc 4
  python3 scripts/convert_cast_bundle.py to-flat in.gguf out.gguf --hc 4
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

GGUF_MAGIC = b"GGUF"
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

_SCALAR_FMTS = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}


def _read_u32(buf: bytes, off: int) -> tuple[int, int]:
    return struct.unpack_from("<I", buf, off)[0], off + 4


def _read_u64(buf: bytes, off: int) -> tuple[int, int]:
    return struct.unpack_from("<Q", buf, off)[0], off + 8


def _read_str(buf: bytes, off: int) -> tuple[str, int]:
    n, off = _read_u64(buf, off)
    return buf[off : off + n].decode("utf-8"), off + n


def _read_val(buf: bytes, off: int, vtype: int) -> tuple[Any, int]:
    if vtype == GGUF_TYPE_STRING:
        return _read_str(buf, off)
    if vtype == GGUF_TYPE_ARRAY:
        et, off = _read_u32(buf, off)
        cnt, off = _read_u64(buf, off)
        vals = []
        for _ in range(cnt):
            v, off = _read_val(buf, off, et)
            vals.append(v)
        return vals, off
    fmt, sz = _SCALAR_FMTS[vtype]
    return struct.unpack_from(fmt, buf, off)[0], off + sz


def read_gguf(path: Path) -> tuple[dict[str, tuple[int, Any]], list[dict[str, Any]], bytes]:
    raw = path.read_bytes()
    if raw[:4] != GGUF_MAGIC:
        raise ValueError(f"{path}: not a GGUF file")
    off = 4
    _ver, off = _read_u32(raw, off)
    n_tensors, off = _read_u64(raw, off)
    n_kv, off = _read_u64(raw, off)
    kvs: dict[str, tuple[int, Any]] = {}
    for _ in range(n_kv):
        k, off = _read_str(raw, off)
        vt, off = _read_u32(raw, off)
        v, off = _read_val(raw, off, vt)
        kvs[k] = (vt, v)
    alignment = int(kvs.get("general.alignment", (GGUF_TYPE_UINT32, 32))[1])
    tensors = []
    for _ in range(n_tensors):
        name, off = _read_str(raw, off)
        nd, off = _read_u32(raw, off)
        ne = []
        for _ in range(nd):
            d, off = _read_u64(raw, off)
            ne.append(d)
        gtype, off = _read_u32(raw, off)
        toff, off = _read_u64(raw, off)
        elem_sz = 4 if gtype == GGML_TYPE_F32 else (2 if gtype == GGML_TYPE_F16 else 0)
        n_el = 1
        for d in ne:
            n_el *= d
        tensors.append({"name": name, "ne": ne, "type": gtype, "offset": toff, "nbytes": n_el * elem_sz})
    data_start = (off + alignment - 1) // alignment * alignment
    return kvs, tensors, raw[data_start:]


def write_gguf(path: Path, kvs: dict[str, tuple[int, Any]], tensors: list[tuple[str, list[int], int, bytes]], alignment: int = 32) -> None:
    out = bytearray()
    out += GGUF_MAGIC
    out += struct.pack("<IQQ", 3, len(tensors), len(kvs))

    def put_str(s: str) -> None:
        b = s.encode("utf-8")
        out.extend(struct.pack("<Q", len(b)))
        out.extend(b)

    for k, (vt, v) in kvs.items():
        put_str(k)
        out.extend(struct.pack("<I", vt))
        if vt == GGUF_TYPE_STRING:
            put_str(str(v))
        elif vt in _SCALAR_FMTS:
            out.extend(struct.pack(_SCALAR_FMTS[vt][0], v))
        else:
            raise ValueError(f"Unsupported KV type {vt} for {k}")

    off = 0
    for name, ne, gtype, payload in tensors:
        put_str(name)
        out.extend(struct.pack("<I", len(ne)))
        for d in ne:
            out.extend(struct.pack("<Q", d))
        out.extend(struct.pack("<IQ", gtype, off))
        off += (len(payload) + alignment - 1) // alignment * alignment

    while len(out) % alignment:
        out.append(0)
    for _, _, _, payload in tensors:
        out.extend(payload)
        while len(out) % alignment:
            out.append(0)
    path.write_bytes(bytes(out))


def inspect_bundle(path: Path, hc: int) -> None:
    kvs, tensors, _ = read_gguf(path)
    sidecar = path.with_suffix(".json")
    meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    tmap = {t["name"]: t for t in tensors}
    print(f"File: {path}")
    print(f"  general.architecture     = {kvs.get('general.architecture', (None, None))[1]}")
    print(f"  controlvector.model_hint = {kvs.get('controlvector.model_hint', (None, None))[1]}")
    print(f"  controlvector.per_stream = {kvs.get('controlvector.per_stream', (None, None))[1]}")
    print(f"  sidecar mode             = {meta.get('mode', '<none>')}")
    if "router.mu" in tmap:
        print(f"  router.mu                = shape {tmap['router.mu']['ne']} type={tmap['router.mu']['type']}")
    if "router.w" in tmap:
        print(f"  router.w                 = shape {tmap['router.w']['ne']} type={tmap['router.w']['type']}")
    if "router.ood_basis" in tmap:
        print(f"  router.ood_basis         = shape {tmap['router.ood_basis']['ne']} type={tmap['router.ood_basis']['type']}")
    dirs = [t for t in tensors if t["name"].startswith("direction.")]
    print(f"  direction.* count        = {len(dirs)} (sample shape: {dirs[0]['ne'] if dirs else None})")
    if "router.mu" in tmap and "router.w" in tmap:
        mu_ne = tmap["router.mu"]["ne"]
        w_ne = tmap["router.w"]["ne"]
        if len(mu_ne) == 2 and mu_ne[1] == hc:
            rmode = f"code000 full-stream (n_embd={mu_ne[0]}, hc={hc})"
        elif len(mu_ne) == 1 and len(w_ne) == 2 and w_ne[0] == mu_ne[0]:
            rmode = f"stream-averaged or flat full-stream (width={mu_ne[0]}, routes={w_ne[1]})"
        else:
            rmode = f"custom (mu={mu_ne}, w={w_ne})"
        print(f"  detected router layout   = {rmode}")


def convert_bundle(src: Path, dst: Path, hc: int, target: str) -> None:
    kvs, tensors, data = read_gguf(src)
    sidecar = src.with_suffix(".json")
    meta = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    cast_cfg = meta.get("cast", {}) if isinstance(meta, dict) else {}
    R = int(cast_cfg.get("n_routes", 0))
    E = int(cast_cfg.get("n_experts", 0))
    new_kvs = {k: v for k, v in kvs.items() if k != "general.alignment"}
    new_kvs["general.alignment"] = (GGUF_TYPE_UINT32, 32)
    if target == "to-code000":
        new_kvs["controlvector.per_stream"] = (GGUF_TYPE_INT32, 1)

    out_tensors: list[tuple[str, list[int], int, bytes]] = []
    for t in tensors:
        name = t["name"]
        ne = list(t["ne"])
        gtype = t["type"]
        payload = data[t["offset"] : t["offset"] + t["nbytes"]]
        if target == "to-code000":
            if name.startswith("direction.") and E > 0 and len(ne) == 2 and ne[1] == E and ne[0] % hc == 0:
                ne = [ne[0] // hc, hc * E]
            elif name == "router.mu" and len(ne) == 1 and R > 0:
                # Expand stream-averaged [D] to full-stream [D, hc] by replicating mu across streams.
                n_embd = ne[0]
                ne = [n_embd, hc]
                payload = payload * hc
            elif name == "router.w" and len(ne) == 2 and R > 0 and ne[1] == R:
                # Replicate and scale by 1/hc so dot(h_full - mu_full, w_full) matches stream-mean up to L2 norm.
                n_embd = ne[0]
                vals = struct.unpack(f"<{n_embd * R}f", payload)
                inv_hc = 1.0 / float(hc)
                expanded = []
                for r in range(R):
                    row = [v * inv_hc for v in vals[r * n_embd : (r + 1) * n_embd]]
                    for _ in range(hc):
                        expanded.extend(row)
                ne = [n_embd, hc * R]
                payload = struct.pack(f"<{len(expanded)}f", *expanded)
        elif target == "to-flat":
            if name.startswith("direction.") and E > 0 and len(ne) == 2 and ne[1] == hc * E:
                ne = [ne[0] * hc, E]
            elif name == "router.mu" and len(ne) == 2 and ne[1] == hc:
                ne = [ne[0] * hc]
            elif name == "router.w" and R > 0 and len(ne) == 2 and ne[1] == hc * R:
                ne = [ne[0] * hc, R]
        out_tensors.append((name, ne, gtype, payload))

    write_gguf(dst, new_kvs, out_tensors)
    if sidecar.exists() and dst.with_suffix(".json") != sidecar:
        dst.with_suffix(".json").write_text(sidecar.read_text())
    print(f"Wrote {dst} ({len(out_tensors)} tensors, mode={target})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ins = sub.add_parser("inspect", help="Inspect a CAST/control-vector GGUF")
    p_ins.add_argument("src", type=Path)
    p_ins.add_argument("--hc", type=int, default=4)

    for cname in ("to-code000", "to-flat"):
        p_c = sub.add_parser(cname, help=f"Convert GGUF layout ({cname})")
        p_c.add_argument("src", type=Path)
        p_c.add_argument("dst", type=Path)
        p_c.add_argument("--hc", type=int, default=4)

    args = ap.parse_args()
    if args.cmd == "inspect":
        inspect_bundle(args.src, args.hc)
    else:
        convert_bundle(args.src, args.dst, args.hc, args.cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
