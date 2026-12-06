#!/usr/bin/env python3
"""pack_cognitive_softshield.py — Convert on-policy cognitive-state soft-shield .npz weights
(e.g. armB_onpolicy_l26_softshield.npz) into Radiance Omni's compact validated Q4CS0001 binary
format (~80 KiB: 64 KiB FP16 4-head weights + 16 KiB FP16 centering vector + 64 B header).

Binary layout (little-endian, strictly validated by core/cvec_softshield.cpp):
  Header (64 bytes, struct "<8s6I4fiI8s"):
    [0..7]   magic[8]          = b"Q4CS0001"
    [8..11]  version           = 1 (uint32)
    [12..15] flags             = uint32 bitmask:
                                   bit 0 (0x01): has_mu (mu[d_model] present)
                                   bit 1 (0x02): weight_f32 (0=FP16, 1=FP32)
                                   bit 2 (0x04): softmax (0=sigmoid, 1=softmax)
                                   bit 3 (0x08): smooth_ramp (0=binary Schmitt trigger, 1=smooth ramp)
                                   bits 4..31: MUST be 0
    [16..19] d_model           = uint32 in [1, 65536]
    [20..23] n_heads           = uint32 in [1, 16]
    [24..27] layer_idx         = uint32 in [1, 1023]
    [28..31] shield_head_mask  = uint32 non-zero bitmask within [0, n_heads)
    [32..35] ema_alpha         = float32 in (0.0, 1.0]
    [36..39] hyst_margin       = float32 in [0.0, 1.0)
    [40..43] tau_shield        = float32 in (0.0, 1.0]
    [44..47] combo_weight      = float32 in [0.0, 1.0]
    [48..51] comm_head_idx     = int32 (-1 or [0, n_heads); disjoint from shield_head_mask if combo_weight > 0)
    [52..55] eval_stride       = uint32 in [1, 64] (output token cadence; default 16 matches CHUNK_B=16)
    [56..63] reserved_pad[8]   = 8 zero bytes

  Payload (exact length, no trailing bytes):
    bias[n_heads]              : float32[n_heads]
    head_taus[n_heads]         : float32[n_heads]
    mu[d_model]                : fp16[d_model] (or fp32 if weight_f32) -- only if has_mu
    W[n_heads * d_model]       : fp16[n_heads * d_model] (or fp32 if weight_f32), row-major
"""
from __future__ import annotations

import argparse
import math
import pathlib
import struct

import numpy as np

MAGIC = b"Q4CS0001"
VERSION = 1
HEADER_FMT = "<8s6I4fiI8s"
HEADER_BYTES = struct.calcsize(HEADER_FMT)
assert HEADER_BYTES == 64

FLAG_HAS_MU = 1 << 0
FLAG_WEIGHT_F32 = 1 << 1
FLAG_SOFTMAX = 1 << 2
FLAG_SMOOTH_RAMP = 1 << 3


def _check_finite_array(name: str, arr: np.ndarray) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values")


def pack_softshield(
    npz_path: pathlib.Path,
    out_path: pathlib.Path,
    *,
    head_mode: str = "sigmoid",
    weight_dtype: str = "fp16",
    smooth_ramp: bool = False,
    combo_weight: float = 0.0,
    eval_stride: int = 16,
    layer_override: int | None = None,
    ema_alpha_override: float | None = None,
    hyst_margin_override: float | None = None,
    tau_override: float | None = None,
    shield_heads: str = "code_synthesis,tool_execution",
    comm_head: str = "communication",
) -> dict:
    if not (1 <= eval_stride <= 64):
        raise ValueError(f"eval_stride={eval_stride} out of range [1, 64]")

    with np.load(npz_path, allow_pickle=False) as d:
        layer_idx = int(layer_override if layer_override is not None else int(d["layer"]))
        if not (1 <= layer_idx <= 1023):
            raise ValueError(f"layer_idx={layer_idx} out of range [1, 1023]")

        heads = [str(h) for h in d["heads"].tolist()]
        n_heads = len(heads)
        if not (1 <= n_heads <= 16):
            raise ValueError(f"n_heads={n_heads} out of range [1, 16]")

        if head_mode == "sigmoid":
            W = np.asarray(d["W_sig"], dtype=np.float32)
            b = np.asarray(d["b_sig"], dtype=np.float32)
        elif head_mode == "softmax":
            W = np.asarray(d["W_sm"], dtype=np.float32)
            b = np.asarray(d["b_sm"], dtype=np.float32)
        else:
            raise ValueError(f"unsupported head_mode={head_mode!r}")

        if W.ndim != 2 or W.shape[0] != n_heads:
            raise ValueError(f"W shape {W.shape} incompatible with n_heads={n_heads}")
        d_model = int(W.shape[1])
        if not (1 <= d_model <= 65536):
            raise ValueError(f"d_model={d_model} out of range [1, 65536]")
        if b.shape != (n_heads,):
            raise ValueError(f"b shape {b.shape} != ({n_heads},)")

        has_mu = "mu" in d
        mu = np.asarray(d["mu"], dtype=np.float32) if has_mu else None
        if mu is not None and mu.shape != (d_model,):
            raise ValueError(f"mu shape {mu.shape} != ({d_model},)")

        taus = np.asarray(d["taus"], dtype=np.float32) if "taus" in d else np.full(n_heads, 0.5, dtype=np.float32)
        if taus.shape != (n_heads,):
            raise ValueError(f"taus shape {taus.shape} != ({n_heads},)")

        head_to_idx = {h: i for i, h in enumerate(heads)}
        shield_mask = 0
        for name in [s.strip() for s in shield_heads.split(",") if s.strip()]:
            if name not in head_to_idx:
                raise ValueError(f"shield head {name!r} not found in {heads}")
            shield_mask |= 1 << head_to_idx[name]
        if shield_mask == 0:
            raise ValueError("shield_head_mask must be non-zero")

        comm_idx = head_to_idx.get(comm_head, -1) if comm_head else -1

        combo_w = float(combo_weight)
        if not (math.isfinite(combo_w) and 0.0 <= combo_w <= 1.0):
            raise ValueError(f"combo_weight={combo_w} out of range [0, 1]")
        if combo_w > 0.0:
            if not (0 <= comm_idx < n_heads) or (shield_mask & (1 << comm_idx)):
                raise ValueError(
                    f"combo_weight={combo_w} requires valid comm_head_idx disjoint from shield_head_mask "
                    f"(got comm_idx={comm_idx}, shield_mask=0x{shield_mask:x})"
                )

        if tau_override is not None:
            tau_shield = float(tau_override)
        elif combo_w > 0.0 and "tau_combo" in d:
            tau_shield = float(d["tau_combo"])
        elif "tau_shield" in d:
            tau_shield = float(d["tau_shield"])
        else:
            tau_shield = 0.60

        ema_alpha = float(ema_alpha_override if ema_alpha_override is not None else float(d["ema_alpha"]))
        hyst_margin = float(hyst_margin_override if hyst_margin_override is not None else float(d["hyst_margin"]))

    if not (math.isfinite(ema_alpha) and 0.0 < ema_alpha <= 1.0):
        raise ValueError(f"ema_alpha={ema_alpha} out of range (0, 1]")
    if not (math.isfinite(hyst_margin) and 0.0 <= hyst_margin < 1.0):
        raise ValueError(f"hyst_margin={hyst_margin} out of range [0, 1)")
    if not (math.isfinite(tau_shield) and 0.0 < tau_shield <= 1.0):
        raise ValueError(f"tau_shield={tau_shield} out of range (0, 1]")

    _check_finite_array("W", W)
    _check_finite_array("b", b)
    _check_finite_array("taus", taus)
    if np.any((taus <= 0.0) | (taus > 1.0)):
        raise ValueError(f"taus must lie in (0, 1], got {taus}")
    if mu is not None:
        _check_finite_array("mu", mu)

    flags = 0
    if has_mu:
        flags |= FLAG_HAS_MU
    if weight_dtype == "fp32":
        flags |= FLAG_WEIGHT_F32
        w_out = W.astype("<f4", copy=False)
        mu_out = mu.astype("<f4", copy=False) if mu is not None else None
    elif weight_dtype == "fp16":
        w_out = W.astype("<f2")
        mu_out = mu.astype("<f2") if mu is not None else None
        _check_finite_array("W_fp16", w_out)
        if mu_out is not None:
            _check_finite_array("mu_fp16", mu_out)
    else:
        raise ValueError(f"unsupported weight_dtype={weight_dtype!r}")

    if head_mode == "softmax":
        flags |= FLAG_SOFTMAX
    if smooth_ramp:
        flags |= FLAG_SMOOTH_RAMP

    b_out = b.astype("<f4", copy=False)
    t_out = taus.astype("<f4", copy=False)

    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        flags,
        d_model,
        n_heads,
        layer_idx,
        shield_mask,
        ema_alpha,
        hyst_margin,
        tau_shield,
        combo_w,
        comm_idx,
        eval_stride,
        b"\x00" * 8,
    )

    chunks = [header, b_out.tobytes(order="C"), t_out.tobytes(order="C")]
    if mu_out is not None:
        chunks.append(mu_out.tobytes(order="C"))
    chunks.append(w_out.tobytes(order="C"))
    blob = b"".join(chunks)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)

    return {
        "out_path": str(out_path),
        "bytes": len(blob),
        "d_model": d_model,
        "n_heads": n_heads,
        "layer_idx": layer_idx,
        "flags": flags,
        "shield_head_mask": shield_mask,
        "comm_head_idx": comm_idx,
        "eval_stride": eval_stride,
        "ema_alpha": ema_alpha,
        "hyst_margin": hyst_margin,
        "tau_shield": tau_shield,
        "combo_weight": combo_w,
        "weight_dtype": weight_dtype,
        "head_mode": head_mode,
        "heads": heads,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack on-policy cognitive soft-shield .npz to Q4CS0001 .bin")
    ap.add_argument("input_npz", type=pathlib.Path)
    ap.add_argument("output_bin", type=pathlib.Path)
    ap.add_argument("--head-mode", choices=["sigmoid", "softmax"], default="sigmoid")
    ap.add_argument("--weight-dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--smooth-ramp", action="store_true")
    ap.add_argument("--combo-weight", type=float, default=0.0,
                    help="Weight on (1 - p_comm); default 0.0 (live-validated max(p_code, p_tool) at tau=0.60)")
    ap.add_argument("--eval-stride", type=int, default=16,
                    help="Output-token cadence for EMA updates in [1, 64] (default 16 matches live CHUNK_B=16)")
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--ema-alpha", type=float, default=None)
    ap.add_argument("--hyst-margin", type=float, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--shield-heads", type=str, default="code_synthesis,tool_execution")
    ap.add_argument("--comm-head", type=str, default="communication")
    args = ap.parse_args(argv)

    info = pack_softshield(
        args.input_npz,
        args.output_bin,
        head_mode=args.head_mode,
        weight_dtype=args.weight_dtype,
        smooth_ramp=args.smooth_ramp,
        combo_weight=args.combo_weight,
        eval_stride=args.eval_stride,
        layer_override=args.layer,
        ema_alpha_override=args.ema_alpha,
        hyst_margin_override=args.hyst_margin,
        tau_override=args.tau,
        shield_heads=args.shield_heads,
        comm_head=args.comm_head,
    )
    print(
        f"packed {info['out_path']} ({info['bytes']} bytes, {info['bytes']/1024:.2f} KiB): "
        f"L{info['layer_idx']} d={info['d_model']} heads={info['n_heads']} "
        f"mask=0x{info['shield_head_mask']:x} comm={info['comm_head_idx']} "
        f"stride={info['eval_stride']} tau={info['tau_shield']:.3f} combo={info['combo_weight']:.2f} "
        f"ema={info['ema_alpha']:.2f} hyst={info['hyst_margin']:.2f} "
        f"dtype={info['weight_dtype']} mode={info['head_mode']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
