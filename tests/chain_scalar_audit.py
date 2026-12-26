#!/usr/bin/env python3
"""chain_scalar_audit.py BUILD_DIR OUT_DIR [--check]

A chained wait ends with an acquire: the agent-scope fence for the vector caches and, unless the kernel's wait is the
variant that leaves it out, `s_dcache_inv` for the scalar data cache (libr4d/r4d_chain.h). A kernel may use that
variant only when nothing it reads behind the wait goes through a scalar load. This audit compiles every HIP unit that
holds a chained kernel to gfx1201 assembly with the build's own flags (compile_commands.json) and checks each chained
(`r4dchain`) kernel: behind the chain acquire (`global_inv` at device or system scope) and before `s_dcache_inv` on
that path, there must be no scalar load from a base other than a provably non-null kernel-argument segment pointer
(derived from `s[0:1]` in constant address space 4).

Uses trace-partitioned basic-block CFG dataflow on LLVM-generated gfx1201 assembly (a compiler-output CI regression
audit, not a formal verifier for arbitrary hand-crafted assembly):
  - 3-state per-path acquire tracking (`0` pre-acquire -> `1` unflushed after `global_inv` -> `2` flushed after
    `s_dcache_inv`). Catches missing `s_dcache_inv`, wrong-order `s_dcache_inv` (either before `global_inv` or after a
    scalar load), and asymmetric diamond paths where only one branch flushes. Because `libr4d/r4d_chain.h` places a
    single `r4d_chain_wait()` at kernel entry, post-wait internal `global_inv` fences strictly after a paired
    `s_dcache_inv` (`reachable_from_dc && !can_reach_dc`, e.g. multi-GPU peer-sync in `r4d_ar_*` and work-pool atomics
    in `r4d_hy4_qsa_work_pool_tail_bf16`) do not re-arm the chain-wait check.
  - Kernarg-pointer lattice (`_K` non-null kernarg, `_Z` literal zero, `_KZ` single-reg nullable kernarg,
    `(_KZ_PAIR, lo, hi)` correlated 64-bit nullable kernarg pair, `_IDX` LLVM-emitted 32-bit scaled struct-array index
    as in `r4d_moe_mxfp4.hip` / `r4d_router_sigmoid.hip`, `_B` unknown). Behind an unflushed acquire, `s_load_*`
    requires a strictly `_K` base and either a kernarg-bounded immediate (`0 <= imm <= max(kernarg_size+256, 0x400)`)
    or an `_IDX`/`_Z` SGPR offset; `s_add_*` preserves `_K` only for kernarg-bounded immediates or `_IDX`/`_Z` offsets;
    `s_buffer_load_*` is always flagged.
  - Guard refinement on `s_cmp_{eq,lg}_u{32,64} ..., 0` + `s_cbranch_scc*` (invalidated whenever any compared SGPR is
    overwritten; 64-bit nonzero guards promote only correlated `(_KZ_PAIR, lo, hi)` pairs, never mixed halves) and
    zero-mask dead-edge pruning on `s_and_b32 vcc_lo/exec_lo, ..., sR` / `s_and_saveexec_b32 ..., sR` (clobbered on all
    VCC/EXEC-writing ops including `v_add_co_*`, `v_sub_co_*`, `v_mad_co_*`, `v_cmp_*`, `v_cmpx*`), partitioned by
    backward-live mask registers.
  - `; implicit-def:` comments kill all listed SGPRs to unknown (`_B`).
  - LLVM PC-relative long-branch sequences (`s_getpc_b64` + `s_add_co_u32/s_add_co_ci_u32 (.LBB-.Lpost_getpc)` +
    `s_setpc_b64`) are resolved to exact `s_branch` edges; any genuinely indirect `s_setpc_b64` conservatively poisons
    every labeled block with unknown registers (`_B`).
  - `.amdhsa_kernel` HSA ABI descriptors determine the exact initial `kernarg_segment_ptr` SGPR pair (`s[0:1]`,
    `s[2:3]`, etc.) and `.amdhsa_kernarg_size`.

--list also lists the kernels that keep `s_dcache_inv`, with their post-acquire scalar-load counts (ignoring `s_dcache_inv`
       clearing, so sensitivity surveys still report which kernels rely on `s_dcache_inv`).
--check exits 1 when a kernel breaks that rule, or on compile failure / zero audited units."""
import collections, hashlib, json, sys, os, re, shlex, subprocess, concurrent.futures as cf


# Lattice states for each SGPR in kernarg-pointer tracking:
#   _K                : provably non-null kernarg-segment pointer (or bounded offset from it)
#   _Z                : literal 0 (null pointer / zero-mask sentinel)
#   _KZ               : single-register kernarg-or-zero (promoted only by 32-bit nonzero guard)
#   (_KZ_PAIR, lo, hi): correlated 64-bit (_K,_K)|(_Z,_Z) pair (promoted by 64-bit nonzero guard)
#   _IDX              : proven 32-bit-derived small scaled index (e.g. s_ashr_i32 + s_lshl_b64/b32)
#   _B                : bottom / unknown value (absent from env dict)
_K = 1
_Z = 2
_KZ = 3
_B = 4
_IDX = 5
_KZ_PAIR = 6

_MAX_PARTITIONS = 1
_MAX_GUARD_BUCKETS = 8

# 3-state per-path acquire lattice:
_ACQ_PRE = 0        # Before any device/system-scope global_inv on this path
_ACQ_UNFLUSHED = 1  # Behind global_inv, not yet flushed by s_dcache_inv on this path
_ACQ_FLUSHED = 2    # s_dcache_inv ran after global_inv on this path

# Pre-parsed IR opcodes for fast fixpoint evaluation
_OP_INV = 0
_OP_DC = 1
_OP_CLEAR = 2
_OP_LOAD = 3
_OP_MOV = 4
_OP_ADD = 5
_OP_CSEL = 6
_OP_KILL = 7
_OP_CMP_ZERO = 8      # (op, regs_tuple, is_eq)
_OP_SCC_CLOBBER = 9
_OP_VCC_AND = 10      # (op, src_regs_tuple)
_OP_VCC_CLOBBER = 11
_OP_EXEC_AND = 12     # (op, dst_regs_tuple, src_regs_tuple)
_OP_EXEC_CLOBBER = 13
_OP_SEXT32 = 14       # (op, dst_reg) -- s_ashr_i32 dst, src, 31
_OP_SHL32_IDX = 15    # (op, dst_reg) -- s_lshl_b32 dst, src, 1..4
_OP_SHL64_IDX = 16    # (op, dst_regs, src_regs) -- s_lshl_b64 dst, src, 1..4
_OP_NEG_IDX = 17      # (op, dst_regs, src_regs) -- s_sub_nc_u64 dst, 0, src
_OP_CALL = 18         # (op, raw_insn) -- out-of-line device call (s_swappc_b64 / s_call_b64)

_ADD_OPS = frozenset((
    "s_add_nc_u64", "s_add_u32", "s_add_co_u32", "s_add_nc_u32", "s_add_co_ci_u32", "s_addc_u32",
))
_ZERO_LITS = frozenset(("0", "0x0", "0x00"))
_IMM_RE = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+)$")
_LABEL_RE = re.compile(r"^(\.L[A-Za-z0-9_.$]+):")
_FUNC_RE = re.compile(r"^(_Z\S+):\s*; @")
_SREG_RANGE_RE = re.compile(r"^s\[(\d+):(\d+)\]$")
_SREG_ONE_RE = re.compile(r"^s(\d+)$")
_SGPR_COMMENT_RE = re.compile(r"sgpr(\d+)")
_LONG_BRANCH_RE = re.compile(r"\(\s*(\.L[A-Za-z0-9_.$]+)\s*-\s*\.L[A-Za-z0-9_.$]+\s*\)")


def sregs(t):
    """The scalar registers an operand names, () for anything else (v, exec, vcc, an immediate)."""
    if not t or t[0] != "s":
        return ()
    m = _SREG_RANGE_RE.match(t)
    if m:
        return tuple(range(int(m.group(1)), int(m.group(2)) + 1))
    m = _SREG_ONE_RE.match(t)
    return (int(m.group(1)),) if m else ()


def _parse_imm(tok):
    if not _IMM_RE.match(tok):
        return None
    try:
        return int(tok, 0)
    except ValueError:
        return None


def _small_shift_imm(tok):
    v = _parse_imm(tok)
    return v is not None and 1 <= v <= 4


def _is_kz_pair(v):
    return isinstance(v, tuple) and v[0] == _KZ_PAIR


def _is_kz_like(v):
    return v == _KZ or _is_kz_pair(v)


def _strip_comment(line):
    idx = line.find(";")
    return line if idx < 0 else line[:idx]


def _set_reg(env, r, val):
    """Set `env[r] = val` (or pop if `_B`), degrading any broken `_KZ_PAIR` partner to plain `_KZ`."""
    old = env.get(r)
    if _is_kz_pair(old):
        _, lo, hi = old
        other = hi if r == lo else lo
        if env.get(other) == old:
            env[other] = _KZ
    if val == _B:
        env.pop(r, None)
    else:
        env[r] = val


def _join_val(a, b):
    if a == b:
        return a
    if a == _B or b == _B:
        return _B
    if a in (_IDX, _Z) and b in (_IDX, _Z):
        return _IDX
    if a == _IDX or b == _IDX:
        return _B
    # Both in {_K, _Z, _KZ, _KZ_PAIR}
    return _KZ


def _join_env(envs):
    if len(envs) == 1:
        return dict(envs[0])
    out = {}
    first = envs[0]
    for r, v in first.items():
        for e in envs[1:]:
            ev = e.get(r)
            if ev is None:
                v = _B
                break
            v = _join_val(v, ev)
            if v == _B:
                break
        if v != _B:
            out[r] = v

    # Preserve correlated 64-bit (_K,_K)|(_Z,_Z) pairs when every input env agrees at pair granularity.
    for lo in list(out):
        if lo % 2 != 0:
            continue
        hi = lo + 1
        if out.get(lo) != _KZ or out.get(hi) != _KZ:
            continue
        pair_tag = (_KZ_PAIR, lo, hi)
        correlated = True
        for e in envs:
            a, b = e.get(lo, _B), e.get(hi, _B)
            if not ((a == _K and b == _K) or (a == _Z and b == _Z) or (a == pair_tag and b == pair_tag)):
                correlated = False
                break
        if correlated:
            out[lo] = pair_tag
            out[hi] = pair_tag
    return out


def _env_key(env):
    return frozenset(env.items())


def _src_state(is_zero, rs, env):
    if is_zero:
        return _Z
    if not rs:
        return _B
    v = env.get(rs[0], _B)
    if v == _B:
        return _B
    for r in rs[1:]:
        rv = env.get(r, _B)
        if rv == _B:
            return _B
        v = _join_val(v, rv)
        if v == _B:
            return _B
    return v


def _compile_insn(s):
    if s.startswith("global_inv") and ("SCOPE_DEV" in s or "SCOPE_SYS" in s):
        return [(_OP_INV,)]
    if s.startswith("s_dcache_inv"):
        return [(_OP_DC,)]

    parts = s.split(None, 1)
    op = parts[0]
    ops = tuple(o.strip() for o in parts[1].split(",")) if len(parts) > 1 else ()

    if op == "s_setpc_b64":
        return [(_OP_CLEAR,), (_OP_SCC_CLOBBER,), (_OP_VCC_CLOBBER,), (_OP_EXEC_CLOBBER,)]
    if op in ("s_swappc_b64", "s_call_b64"):
        return [(_OP_CALL, s), (_OP_SCC_CLOBBER,), (_OP_VCC_CLOBBER,), (_OP_EXEC_CLOBBER,)]

    out = []

    # Loads: require strictly `_K` base AND kernarg-bounded immediate or `_IDX`/`_Z` SGPR offset.
    # `s_buffer_load_*` and unrecognized 3rd operands fail closed (`off_imm = None`).
    if op.startswith(("s_load_", "s_buffer_load_")) and len(ops) >= 2:
        if op.startswith("s_buffer"):
            base = None
            off_imm = None
            off_regs = ()
        else:
            base = sregs(ops[1])
            off_imm = 0
            off_regs = ()
            if len(ops) >= 3:
                parts = ops[2].split()
                off_tok = parts[0] if parts else ""
                imm_v = _parse_imm(off_tok)
                if imm_v is not None:
                    off_imm = imm_v
                elif off_tok.startswith("offset:"):
                    off_imm = _parse_imm(off_tok[len("offset:"):])
                else:
                    off_regs = sregs(off_tok)
                    if not off_regs and off_tok != "null" and not off_tok.startswith(("th:", "scope:", "dlc", "glc", "slc")):
                        off_imm = None
                    else:
                        # Check trailing `offset:<imm>` modifier if present (e.g. `s2 offset:0x30`)
                        off_imm = 0
                        for tok in parts[1:]:
                            if tok.startswith("offset:"):
                                off_imm = _parse_imm(tok[len("offset:"):])
                                break
        out.append((_OP_LOAD, base, off_imm, off_regs, sregs(ops[0]), s))
        return out

    # Comparisons that set SCC against literal 0
    if op in ("s_cmp_eq_u64", "s_cmp_eq_u32", "s_cmp_eq_i32") and len(ops) >= 2:
        r0, r1 = sregs(ops[0]), sregs(ops[1])
        if r0 and ops[1] in _ZERO_LITS:
            out.append((_OP_CMP_ZERO, r0, True))
        elif r1 and ops[0] in _ZERO_LITS:
            out.append((_OP_CMP_ZERO, r1, True))
        else:
            out.append((_OP_SCC_CLOBBER,))
        return out
    if op in ("s_cmp_lg_u64", "s_cmp_lg_u32", "s_cmp_lg_i32") and len(ops) >= 2:
        r0, r1 = sregs(ops[0]), sregs(ops[1])
        if r0 and ops[1] in _ZERO_LITS:
            out.append((_OP_CMP_ZERO, r0, False))
        elif r1 and ops[0] in _ZERO_LITS:
            out.append((_OP_CMP_ZERO, r1, False))
        else:
            out.append((_OP_SCC_CLOBBER,))
        return out
    if op.startswith(("s_cmp", "s_bitcmp")):
        out.append((_OP_SCC_CLOBBER,))
        return out

    # Track exec_lo and vcc_lo masks for zero-mask dead-edge pruning
    if op == "s_and_saveexec_b32" and len(ops) >= 2:
        out.append((_OP_EXEC_AND, sregs(ops[0]), sregs(ops[1])))
        if ops[0] in ("vcc_lo", "vcc", "vcc_hi"):
            out.append((_OP_VCC_CLOBBER,))
        out.append((_OP_SCC_CLOBBER,))
        return out
    if op == "s_and_b32" and len(ops) >= 3:
        if ops[0] in ("vcc_lo", "vcc"):
            srcs = tuple(r for tok in ops[1:3] for r in sregs(tok))
            out.append((_OP_VCC_AND, srcs))
            out.append((_OP_SCC_CLOBBER,))
            return out
        if ops[0] in ("exec_lo", "exec"):
            srcs = tuple(r for tok in ops[1:3] for r in sregs(tok))
            out.append((_OP_EXEC_AND, (), srcs))
            out.append((_OP_SCC_CLOBBER,))
            return out
    # Conservatively clobber VCC on any instruction writing VCC (in any operand position, including
    # VOP3 carry-out `v_add_co_*`, `v_sub_co_*`, `v_mad_co_*`, `v_cmp_*`, `v_div_scale_*`), and
    # clobber EXEC on `v_cmpx*`, all other `*_saveexec_*` ops (e.g. `s_and_not1_saveexec_b32`), or
    # explicit writes to `exec`/`exec_lo`/`exec_hi`.
    if not op.startswith("s_cbranch"):
        if (op.startswith(("v_cmp_", "v_add_co", "v_sub_co", "v_mad_co", "v_div_scale")) or
                any(tok in ("vcc_lo", "vcc", "vcc_hi") for tok in ops)):
            out.append((_OP_VCC_CLOBBER,))
        if op.startswith("v_cmpx") or "saveexec" in op or (ops and ops[0] in ("exec_lo", "exec_hi", "exec")):
            out.append((_OP_EXEC_CLOBBER,))

    # VOP3B two-destination instructions write an arbitrary SGPR carry-out mask in ops[1].
    if (op.startswith(("v_add_co", "v_addc_co", "v_sub_co", "v_subrev_co", "v_subb_co",
                       "v_subbrev_co", "v_mad_co", "v_mad_u64", "v_mad_i64", "v_div_scale")) and
            len(ops) >= 2):
        carry_dst = sregs(ops[1])
        if carry_dst:
            out.append((_OP_KILL, carry_dst))

    # SALU ops that clobber SCC (including s_add_*, s_addk_*, s_not*, s_wqm*, s_quadmask*, explicit scc writes)
    if (op.startswith(("s_and", "s_or", "s_xor", "s_nand", "s_nor", "s_xnor", "s_not", "s_add_", "s_addk_",
                       "s_addc_", "s_sub", "s_bcnt", "s_ff", "s_flbit", "s_min", "s_max",
                       "s_lshl", "s_lshr", "s_ashr", "s_bfe", "s_bfm", "s_abs", "s_wqm", "s_quadmask")) or
            (ops and ops[0] == "scc")):
        out.append((_OP_SCC_CLOBBER,))

    # Register-writing SALU / VALU-to-SGPR ops
    if ops and not op.startswith(("s_wait", "s_cbranch", "s_branch", "s_delay", "s_clause", "s_nop",
                                  "s_barrier", "s_sleep", "s_endpgm")):
        d = sregs(ops[0])
        if d:
            if op in ("s_mov_b64", "s_mov_b32") and len(ops) >= 2:
                out.append((_OP_MOV, d, ops[1] in _ZERO_LITS, sregs(ops[1])))
            elif op in _ADD_OPS and len(ops) >= 3:
                out.append((_OP_ADD, d, _parse_imm(ops[1]), sregs(ops[1]), _parse_imm(ops[2]), sregs(ops[2])))
            elif op == "s_cselect_b32" and len(ops) >= 3:
                out.append((_OP_CSEL, d, ops[1] in _ZERO_LITS, sregs(ops[1]),
                            ops[2] in _ZERO_LITS, sregs(ops[2])))
            elif op == "s_ashr_i32" and len(ops) >= 3 and len(d) == 1 and ops[2] in ("31", "0x1f"):
                out.append((_OP_SEXT32, d[0]))
            elif op == "s_lshl_b32" and len(ops) >= 3 and len(d) == 1 and _small_shift_imm(ops[2]):
                out.append((_OP_SHL32_IDX, d[0]))
            elif op == "s_lshl_b64" and len(ops) >= 3 and len(d) == 2 and _small_shift_imm(ops[2]):
                out.append((_OP_SHL64_IDX, d, sregs(ops[1])))
            elif op == "s_sub_nc_u64" and len(ops) >= 3 and ops[1] in _ZERO_LITS:
                out.append((_OP_NEG_IDX, d, sregs(ops[2])))
            else:
                out.append((_OP_KILL, d))
    return out


def _run_block(ir, acq_in, env_in, karg_limit=4096, *, clear_on_dc=True, flagged=None, acq_block=True):
    acq = acq_in
    env = dict(env_in)
    scc_zero = None         # (regs_tuple, is_eq) or None
    vcc_zero = False
    exec_zero = False
    # Track 32-bit `s_cselect_b32` halves sharing an unmodified SCC to form correlated `_KZ_PAIR`s.
    # Maps dst_reg -> (src_is_k_first_branch_bool,) cleared on any SCC write.
    csel_kz_half = {}

    def write_reg(r, val):
        nonlocal scc_zero
        _set_reg(env, r, val)
        csel_kz_half.pop(r, None)
        if scc_zero is not None and r in scc_zero[0]:
            scc_zero = None

    for ins in ir:
        tag = ins[0]
        if tag == _OP_INV:
            if acq_block and (not clear_on_dc or acq == _ACQ_PRE):
                acq = _ACQ_UNFLUSHED
        elif tag == _OP_DC:
            if clear_on_dc and acq == _ACQ_UNFLUSHED:
                acq = _ACQ_FLUSHED
        elif tag == _OP_CLEAR:
            env.clear()
            csel_kz_half.clear()
            scc_zero = None
        elif tag == _OP_CALL:
            # Out-of-line device calls (`s_swappc_b64` / `s_call_b64`) behind an unflushed chain
            # acquire fail closed because non-`r4dchain` helper callees are not audited.
            if acq == _ACQ_UNFLUSHED and clear_on_dc and flagged is not None:
                flagged.append(ins[1])
            env.clear()
            csel_kz_half.clear()
            scc_zero = None
        elif tag == _OP_LOAD:
            _, base, off_imm, off_regs, dst, raw = ins
            if acq == _ACQ_UNFLUSHED:
                imm_ok = off_imm is not None and 0 <= off_imm <= karg_limit
                reg_ok = (not off_regs) or all(env.get(r, _B) in (_IDX, _Z) for r in off_regs)
                ok = bool(base) and imm_ok and reg_ok and all(env.get(r, _B) == _K for r in base)
                if not ok and flagged is not None:
                    flagged.append(raw)
            for r in dst:
                write_reg(r, _B)
        elif tag == _OP_MOV:
            _, dst, z, rs = ins
            if not z and len(dst) == 2 and len(rs) == 2 and rs[0] % 2 == 0 and rs[1] == rs[0] + 1:
                src_pair = (_KZ_PAIR, rs[0], rs[1])
                if env.get(rs[0]) == src_pair and env.get(rs[1]) == src_pair and dst[0] % 2 == 0 and dst[1] == dst[0] + 1:
                    dst_pair = (_KZ_PAIR, dst[0], dst[1])
                    write_reg(dst[0], dst_pair)
                    write_reg(dst[1], dst_pair)
                    continue
            val = _src_state(z, rs, env)
            if _is_kz_pair(val):
                val = _KZ
            for r in dst:
                write_reg(r, val)
        elif tag == _OP_ADD:
            _, dst, imm1, rs1, imm2, rs2 = ins
            # Preserve `_K` ONLY when one operand is strictly `_K` and the other is a
            # kernarg-bounded immediate (`0 <= imm <= karg_limit`) or a 32-bit scaled `_IDX`/`_Z`.
            s1 = (_IDX if 0 <= imm1 <= karg_limit else _B) if imm1 is not None else _src_state(False, rs1, env)
            s2 = (_IDX if 0 <= imm2 <= karg_limit else _B) if imm2 is not None else _src_state(False, rs2, env)
            if (s1 == _K and s2 in (_IDX, _Z)) or (s2 == _K and s1 in (_IDX, _Z)):
                val = _K
            else:
                val = _B
            for r in dst:
                write_reg(r, val)
        elif tag == _OP_CSEL:
            _, dst, z0, rs0, z1, rs1 = ins
            s0 = _src_state(z0, rs0, env)
            s1 = _src_state(z1, rs1, env)
            val = _join_val(s0, s1)
            for r in dst:
                write_reg(r, val)
            # Pair two adjacent 32-bit `s_cselect_b32` writes under the same unmodified SCC
            # selecting (_K, _Z) or (_Z, _K) with matching polarity into a correlated `_KZ_PAIR`.
            if len(dst) == 1 and val == _KZ and ((s0 == _K and s1 == _Z) or (s0 == _Z and s1 == _K)):
                pol = (s0 == _K)
                r = dst[0]
                partner = r + 1 if (r % 2 == 0) else r - 1
                if csel_kz_half.get(partner) == pol and env.get(partner) == _KZ:
                    lo, hi = (r, partner) if r < partner else (partner, r)
                    ptag = (_KZ_PAIR, lo, hi)
                    env[lo] = ptag
                    env[hi] = ptag
                    csel_kz_half.pop(partner, None)
                else:
                    csel_kz_half[r] = pol
        elif tag == _OP_SEXT32:
            write_reg(ins[1], _IDX)
        elif tag == _OP_SHL32_IDX:
            write_reg(ins[1], _IDX)
        elif tag == _OP_SHL64_IDX:
            _, dst, rs = ins
            # Proven 32-bit sign- or zero-extended 64-bit value shifted by 1..4 stays a small index.
            val = _IDX if (len(rs) == 2 and env.get(rs[1], _B) in (_IDX, _Z)) else _B
            for r in dst:
                write_reg(r, val)
        elif tag == _OP_NEG_IDX:
            _, dst, rs = ins
            st = _src_state(False, rs, env)
            val = _IDX if st in (_IDX, _Z) else _B
            for r in dst:
                write_reg(r, val)
        elif tag == _OP_KILL:
            for r in ins[1]:
                write_reg(r, _B)
        elif tag == _OP_CMP_ZERO:
            scc_zero = (ins[1], ins[2])
            csel_kz_half.clear()
        elif tag == _OP_SCC_CLOBBER:
            scc_zero = None
            csel_kz_half.clear()
        elif tag == _OP_VCC_AND:
            vcc_zero = any(env.get(r, _B) == _Z for r in ins[1])
        elif tag == _OP_VCC_CLOBBER:
            vcc_zero = False
        elif tag == _OP_EXEC_AND:
            _, dst, srcs = ins
            exec_zero = any(env.get(r, _B) == _Z for r in srcs)
            for r in dst:
                write_reg(r, _B)
        elif tag == _OP_EXEC_CLOBBER:
            exec_zero = False
    return acq, env, scc_zero, vcc_zero, exec_zero


def _refine_zero_guard(env, regs, expect_zero):
    """Refine `env` along a branch edge where `regs == 0` (expect_zero=True) or `regs != 0`.
    Returns refined dict, or None if the edge is provably infeasible."""
    states = [env.get(r, _B) for r in regs]
    if expect_zero:
        if any(st == _K for st in states):
            return None
        out = dict(env)
        for r in regs:
            _set_reg(out, r, _Z)
        return out
    else:
        if all(st == _Z for st in states):
            return None
        out = dict(env)
        if len(regs) == 1:
            if _is_kz_like(states[0]):
                _set_reg(out, regs[0], _K)
        elif len(regs) == 2:
            # On a 64-bit nonzero edge (`s[lo:hi] != 0`), promote ONLY a correlated `(_KZ_PAIR, lo, hi)`
            # where both halves are simultaneously `_K` or simultaneously `_Z`. Never promote mixed halves
            # (e.g. `s2=_K, s3=_KZ`), because `s[2:3] != 0` does not prove `s3 != 0`.
            ptag = (_KZ_PAIR, regs[0], regs[1])
            if states[0] == ptag and states[1] == ptag:
                out[regs[0]] = _K
                out[regs[1]] = _K
        return out


def _add_state(bucket, widened, b, acq, env, block_guard_regs):
    """Insert (acq, env) into block's guard-keyed bounded partition set. Returns True if changed."""
    ekey = _env_key(env)
    for st in bucket:
        if st[0] == acq and st[2] == ekey:
            return False

    # Partition ONLY by the mask registers tested in block `b` (0 regs for ~98% of blocks, 1 reg for
    # structurized `s_and_saveexec_b32` / `s_and_b32 vcc_lo` merges) so dead zero-mask states never
    # widen into live non-zero-mask states while keeping fixpoint convergence O(1) states per block.
    gregs = block_guard_regs[b]
    if not gregs or (b, acq, None) in widened:
        gsig = None
    else:
        gsig = frozenset(r for r in gregs if env.get(r) == _Z)
        distinct_gsigs = {st[1] for st in bucket if st[0] == acq}
        if gsig not in distinct_gsigs and len(distinct_gsigs) >= _MAX_GUARD_BUCKETS:
            widened.add((b, acq, None))
            same_acq = [st for st in bucket if st[0] == acq]
            merged = _join_env([st[3] for st in same_acq] + [env])
            mkey = _env_key(merged)
            bucket[:] = [st for st in bucket if st[0] != acq]
            bucket.append((acq, None, mkey, merged))
            return True

    same = [st for st in bucket if st[0] == acq and st[1] == gsig]
    if (b, acq, gsig) not in widened and len(same) < _MAX_PARTITIONS:
        bucket.append((acq, gsig, ekey, dict(env)))
        return True
    # Widen/merge all partitions with the same (acq, gsig) into one monotonically shrinking state.
    widened.add((b, acq, gsig))
    merged = _join_env([st[3] for st in same] + [env])
    mkey = _env_key(merged)
    if len(same) == 1 and same[0][2] == mkey:
        return False
    bucket[:] = [st for st in bucket if not (st[0] == acq and st[1] == gsig)]
    bucket.append((acq, gsig, mkey, merged))
    return True


def _compute_cfg_maps(blocks, terms, label_to_bb, block_dc):
    """Compute per-block CFG successors, backward-live mask registers, and blocks that can reach s_dcache_inv."""
    n = len(blocks)
    succs = [[] for _ in range(n)]
    preds = [[] for _ in range(n)]
    for b in range(n):
        t = terms[b]
        if t is None:
            if b + 1 < n:
                succs[b].append(b + 1)
        else:
            op, tgt = t
            if op.startswith("s_endpgm"):
                pass
            elif op == "s_branch":
                if tgt in label_to_bb:
                    succs[b].append(label_to_bb[tgt])
            elif op.startswith("s_cbranch"):
                if tgt in label_to_bb:
                    succs[b].append(label_to_bb[tgt])
                if b + 1 < n:
                    succs[b].append(b + 1)
        for s in succs[b]:
            preds[s].append(b)

    # Backward liveness of structurized CFG mask registers (_OP_EXEC_AND / _OP_VCC_AND).
    use = [set() for _ in range(n)]
    defn = [set() for _ in range(n)]
    clear_all = [False] * n
    for b in range(n):
        u = use[b]
        d = defn[b]
        for ins in blocks[b]:
            tag = ins[0]
            if tag == _OP_VCC_AND:
                for r in ins[1]:
                    if r not in d:
                        u.add(r)
            elif tag == _OP_EXEC_AND:
                for r in ins[2]:
                    if r not in d:
                        u.add(r)
                d.update(ins[1])
            elif tag == _OP_LOAD:
                d.update(ins[4])
            elif tag in (_OP_MOV, _OP_ADD, _OP_CSEL, _OP_KILL, _OP_SHL64_IDX, _OP_NEG_IDX):
                d.update(ins[1])
            elif tag in (_OP_SEXT32, _OP_SHL32_IDX):
                d.add(ins[1])
            elif tag in (_OP_CLEAR, _OP_CALL):
                clear_all[b] = True
                break

    live_in = [set(use[b]) for b in range(n)]
    wl = collections.deque(range(n))
    in_wl = set(wl)
    while wl:
        b = wl.popleft()
        in_wl.discard(b)
        out_set = set()
        for s in succs[b]:
            out_set.update(live_in[s])
        new_in = set(use[b]) if clear_all[b] else (use[b] | (out_set - defn[b]))
        if new_in != live_in[b]:
            live_in[b] = new_in
            for p in preds[b]:
                if p not in in_wl:
                    wl.append(p)
                    in_wl.add(p)

    # Blocks that can reach an `s_dcache_inv` along the CFG, and blocks strictly reachable AFTER an
    # `s_dcache_inv` block. Used to exclude post-wait internal peer-sync/work-pool `global_inv`
    # fences in `dc > 0` kernels WITHOUT hiding asymmetric diamond branches that skip `s_dcache_inv`.
    can_reach_dc = [False] * n
    q = collections.deque()
    for b in range(n):
        if block_dc[b]:
            can_reach_dc[b] = True
            q.append(b)
    while q:
        b = q.popleft()
        for p in preds[b]:
            if not can_reach_dc[p]:
                can_reach_dc[p] = True
                q.append(p)

    reachable_from_dc = [False] * n
    q2 = collections.deque()
    for b in range(n):
        if block_dc[b]:
            for s in succs[b]:
                if not reachable_from_dc[s]:
                    reachable_from_dc[s] = True
                    q2.append(s)
    while q2:
        b = q2.popleft()
        for s in succs[b]:
            if not reachable_from_dc[s]:
                reachable_from_dc[s] = True
                q2.append(s)

    return live_in, can_reach_dc, reachable_from_dc


def _run_dataflow(blocks, terms, label_to_bb, has_indirect, inv_total, live_mask, acq_blocks, karg_regs=(0, 1), karg_limit=4096, *, clear_on_dc=True):
    n = len(blocks)
    in_states = [[] for _ in range(n)]
    widened = set()
    wl = collections.deque()
    in_wl = set()

    def push(b, acq, env):
        if _add_state(in_states[b], widened, b, acq, env, live_mask):
            if b not in in_wl:
                wl.append(b)
                in_wl.add(b)

    init_env = {r: _K for r in karg_regs}
    push(0, _ACQ_PRE, init_env)
    if has_indirect:
        # Conservatively treat every labeled block as a possible indirect target with unknown env
        ind_acq = _ACQ_UNFLUSHED if inv_total > 0 else _ACQ_PRE
        for b in set(label_to_bb.values()):
            push(b, ind_acq, {})

    while wl:
        b = wl.popleft()
        in_wl.discard(b)
        t = terms[b]
        is_acq_blk = acq_blocks is None or acq_blocks[b]
        for acq_in, _, _, env_in in list(in_states[b]):
            out_acq, out_env, scc_zero, vcc_zero, exec_zero = _run_block(
                blocks[b], acq_in, env_in, karg_limit, clear_on_dc=clear_on_dc, acq_block=is_acq_blk
            )
            if t is None:
                if b + 1 < n:
                    push(b + 1, out_acq, out_env)
                continue
            op, tgt = t
            if op.startswith("s_endpgm"):
                continue
            if op == "s_branch":
                if tgt in label_to_bb:
                    push(label_to_bb[tgt], out_acq, out_env)
                continue
            if op.startswith("s_cbranch"):
                taken_env = out_env
                fall_env = out_env
                if op == "s_cbranch_scc1" and scc_zero is not None:
                    regs, is_eq = scc_zero
                    taken_env = _refine_zero_guard(out_env, regs, is_eq)
                    fall_env = _refine_zero_guard(out_env, regs, not is_eq)
                elif op == "s_cbranch_scc0" and scc_zero is not None:
                    regs, is_eq = scc_zero
                    taken_env = _refine_zero_guard(out_env, regs, not is_eq)
                    fall_env = _refine_zero_guard(out_env, regs, is_eq)
                elif op == "s_cbranch_vccnz" and vcc_zero:
                    taken_env = None
                elif op == "s_cbranch_vccz" and vcc_zero:
                    fall_env = None
                elif op == "s_cbranch_execz" and exec_zero:
                    fall_env = None
                elif op == "s_cbranch_execnz" and exec_zero:
                    taken_env = None

                if taken_env is not None and tgt in label_to_bb:
                    push(label_to_bb[tgt], out_acq, taken_env)
                if fall_env is not None and b + 1 < n:
                    push(b + 1, out_acq, fall_env)

    flagged = []
    seen_flagged = set()
    for b in range(n):
        if not in_states[b]:
            continue
        is_acq_blk = acq_blocks is None or acq_blocks[b]
        for acq_in, _, _, env_in in in_states[b]:
            blk_bad = []
            _run_block(blocks[b], acq_in, env_in, karg_limit, clear_on_dc=clear_on_dc, flagged=blk_bad, acq_block=is_acq_blk)
            for s in blk_bad:
                k = (b, s)
                if k not in seen_flagged:
                    seen_flagged.add(k)
                    flagged.append(s)
    return in_states, flagged


def _analyze_func(name, raw_lines, karg_regs=(0, 1), karg_limit=4096, *, compute_list_after=False):
    blocks = [[]]
    terms = [None]
    block_dc = [0]
    block_inv = [0]
    label_to_bb = {}
    has_indirect = False
    # Per-block tracker for LLVM's PC-relative long-branch relaxation:
    #   s_add_co_u32 sLo, sLo, (.Ltarget-.Lpost_getpc)&4294967295
    #   s_add_co_ci_u32 sHi, sHi, (.Ltarget-.Lpost_getpc)>>32
    #   s_setpc_b64 s[Lo:Hi]
    lb_lo = {}
    lb_hi = {}

    def start_new_block():
        blocks.append([])
        terms.append(None)
        block_dc.append(0)
        block_inv.append(0)
        lb_lo.clear()
        lb_hi.clear()

    for raw in raw_lines:
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped[0] == ";":
            # Model LLVM `implicit-def` conservatively as killing all listed SGPRs to unknown (_B).
            if "implicit-def:" in stripped:
                rs = tuple(int(m) for m in _SGPR_COMMENT_RE.findall(stripped))
                if rs:
                    blocks[-1].append((_OP_KILL, rs))
                    for r in rs:
                        lb_lo.pop(r, None)
                        lb_hi.pop(r, None)
            continue
        s = _strip_comment(stripped).strip()
        if not s:
            continue
        if s[0] == ".":
            lm = _LABEL_RE.match(s)
            if lm:
                lbl = lm.group(1)
                if lbl.startswith(".Lfunc_end"):
                    break
                if blocks[-1] or terms[-1] is not None or block_dc[-1] or block_inv[-1]:
                    start_new_block()
                label_to_bb[lbl] = len(blocks) - 1
            continue
        if s.startswith("s_dcache_inv"):
            block_dc[-1] += 1

        parts = s.split(None, 1)
        op = parts[0]
        ops = tuple(o.strip() for o in parts[1].split(",")) if len(parts) > 1 else ()

        # Resolve LLVM PC-relative long-branch relaxation directly to an exact s_branch edge.
        if op == "s_setpc_b64" and len(ops) >= 1:
            rs = sregs(ops[0])
            if len(rs) == 2 and rs[0] in lb_lo and lb_lo[rs[0]] == lb_hi.get(rs[1]):
                terms[-1] = ("s_branch", lb_lo[rs[0]])
                start_new_block()
                continue
            has_indirect = True
            blocks[-1].extend(((_OP_CLEAR,), (_OP_SCC_CLOBBER,), (_OP_VCC_CLOBBER,), (_OP_EXEC_CLOBBER,)))
            terms[-1] = ("s_endpgm", "")
            start_new_block()
            continue

        # Track long-branch address materialization inside the current block.
        if op == "s_add_co_u32" and len(ops) >= 3:
            d = sregs(ops[0])
            lm_lb = _LONG_BRANCH_RE.search(ops[2])
            if len(d) == 1 and lm_lb and sregs(ops[1]) == d:
                lb_lo[d[0]] = lm_lb.group(1)
            else:
                for r in d:
                    lb_lo.pop(r, None)
                    lb_hi.pop(r, None)
        elif op == "s_add_co_ci_u32" and len(ops) >= 3:
            d = sregs(ops[0])
            lm_lb = _LONG_BRANCH_RE.search(ops[2])
            if len(d) == 1 and lm_lb and sregs(ops[1]) == d:
                lb_hi[d[0]] = lm_lb.group(1)
            else:
                for r in d:
                    lb_lo.pop(r, None)
                    lb_hi.pop(r, None)
        elif ops:
            for r in sregs(ops[0]):
                lb_lo.pop(r, None)
                lb_hi.pop(r, None)

        insns = _compile_insn(s)
        for ins in insns:
            if ins[0] == _OP_INV:
                block_inv[-1] += 1
            blocks[-1].append(ins)

        if op == "s_branch" or op.startswith(("s_cbranch", "s_endpgm")):
            tgt = ops[0] if ops else ""
            terms[-1] = (op, tgt)
            start_new_block()

    inv_total = sum(block_inv)
    live_mask, can_reach_dc, reachable_from_dc = _compute_cfg_maps(blocks, terms, label_to_bb, block_dc)
    # Only exclude `global_inv` blocks that are strictly AFTER a paired `s_dcache_inv`
    # (`reachable_from_dc[b] and not can_reach_dc[b]`), which are post-wait internal peer-sync or
    # work-pool fences in `dc > 0` kernels. Asymmetric branches (`A: inv; dc` vs `B: inv`) have
    # `reachable_from_dc[B] == False` so `B`'s unflushed `global_inv` stays active and is caught!
    has_paired_inv = any(block_inv[b] and can_reach_dc[b] for b in range(len(blocks)))
    if sum(block_dc) > 0 and has_paired_inv:
        acq_blocks = [not (reachable_from_dc[b] and not can_reach_dc[b]) for b in range(len(blocks))]
    else:
        acq_blocks = None
    in_states, flagged = _run_dataflow(
        blocks, terms, label_to_bb, has_indirect, inv_total, live_mask, acq_blocks, karg_regs, karg_limit, clear_on_dc=True
    )
    dc_total = sum(block_dc[b] for b in range(len(blocks)) if in_states[b])

    # For kernels that keep s_dcache_inv, also count post-acquire scalar loads (without clearing on
    # s_dcache_inv) so `--list` sensitivity surveys still report which kernels rely on s_dcache_inv.
    list_after = len(flagged)
    if compute_list_after and dc_total > 0 and list_after == 0:
        _, raw_flagged = _run_dataflow(
            blocks, terms, label_to_bb, has_indirect, inv_total, live_mask, acq_blocks, karg_regs, karg_limit, clear_on_dc=False
        )
        list_after = len(raw_flagged)

    return {
        "name": name,
        "inv": inv_total,
        "dc": dc_total,
        "after": len(flagged),
        "list_after": list_after,
        "ex": flagged[:2],
    }


def _parse_amdhsa_karg_info(flags):
    """Compute AMDGPU Code Object V5 HSA kernarg_segment_ptr SGPR pair and byte limit."""
    ksize = flags.get("kernarg_size", 0)
    # Engine places R4dChainRec at RAD_CHAIN_KARG_OFF (0x3e0..0x400) and hidden kernargs follow explicit args.
    klimit = max(ksize + 256, 0x400)
    if not flags.get("kernarg_segment_ptr", 1):
        return (), klimit
    idx = 0
    if flags.get("private_segment_buffer", 0):
        idx += 4
    if flags.get("dispatch_ptr", 0):
        idx += 2
    if flags.get("queue_ptr", 0):
        idx += 2
    return (idx, idx + 1), klimit


def audit_asm_lines(lines, only_chained=False, compute_list_after=False):
    """Parse gfx1201 assembly lines and return per-kernel audit dicts."""
    funcs = []
    cur_name = None
    cur_lines = []
    karg_by_name = {}
    cur_kd = None
    cur_kd_flags = {}

    for line in lines:
        s = line.strip()
        if cur_kd is not None:
            if s.startswith(".end_amdhsa_kernel"):
                karg_by_name[cur_kd] = _parse_amdhsa_karg_info(cur_kd_flags)
                cur_kd = None
                cur_kd_flags = {}
            elif s.startswith(".amdhsa_user_sgpr_"):
                parts = s.split()
                if len(parts) >= 2:
                    key = parts[0][len(".amdhsa_user_sgpr_"):]
                    try:
                        cur_kd_flags[key] = int(parts[1])
                    except ValueError:
                        pass
            elif s.startswith(".amdhsa_kernarg_size"):
                parts = s.split()
                if len(parts) >= 2:
                    try:
                        cur_kd_flags["kernarg_size"] = int(parts[1])
                    except ValueError:
                        pass
            continue
        if s.startswith(".amdhsa_kernel "):
            if cur_name is not None:
                funcs.append((cur_name, cur_lines))
                cur_name = None
                cur_lines = []
            parts = s.split()
            if len(parts) >= 2:
                cur_kd = parts[1]
                cur_kd_flags = {}
            continue
        m = _FUNC_RE.match(line)
        if m:
            if cur_name is not None:
                funcs.append((cur_name, cur_lines))
            cand = m.group(1)
            if only_chained and "r4dchain" not in cand:
                cur_name = None
                cur_lines = []
            else:
                cur_name = cand
                cur_lines = []
            continue
        if cur_name is not None:
            if s.startswith((".size ", ".size\t", ".section")):
                funcs.append((cur_name, cur_lines))
                cur_name = None
                cur_lines = []
                continue
            cur_lines.append(line)
    if cur_name is not None:
        funcs.append((cur_name, cur_lines))

    rows = []
    for name, flines in funcs:
        kregs, klimit = karg_by_name.get(name, ((0, 1), 4096))
        rows.append(_analyze_func(name, flines, kregs, klimit, compute_list_after=compute_list_after))
    return rows


def _find_repo_root(src_dir):
    cur = os.path.abspath(src_dir)
    for _ in range(6):
        if os.path.isdir(os.path.join(cur, "libr4d")) and os.path.isdir(os.path.join(cur, "abi")):
            return cur
        nxt = os.path.dirname(cur)
        if nxt == cur:
            break
        cur = nxt
    return os.path.dirname(os.path.abspath(src_dir))


def _header_tree_sig(src_file):
    """Fast mtime/size signature of headers in the unit's directory plus repo libr4d/, abi/, core/{device,sched}/."""
    dirs = set()
    src_dir = os.path.dirname(os.path.abspath(src_file))
    if src_dir:
        dirs.add(src_dir)
        root = _find_repo_root(src_dir)
        for sub in ("libr4d", "abi", "kernelcommon", "core/device", "core/sched"):
            cand = os.path.join(root, sub)
            if os.path.isdir(cand):
                dirs.add(cand)
    h = hashlib.sha256()
    for d in sorted(dirs):
        try:
            entries = sorted(os.listdir(d))
        except OSError:
            continue
        for fn in entries:
            if not fn.endswith((".h", ".hpp", ".cuh", ".inc")):
                continue
            p = os.path.join(d, fn)
            try:
                st = os.stat(p)
                h.update(f"{p}:{st.st_mtime_ns}:{st.st_size}\0".encode())
            except OSError:
                pass
    return h.hexdigest()


def _resolve_compiler_bin(cmd_list):
    """Skip launcher wrappers (ccache, sccache, distcc, env) to identify the real compiler executable."""
    launchers = frozenset(("ccache", "sccache", "distcc", "env"))
    for tok in cmd_list:
        base = os.path.basename(tok)
        if base in launchers or "=" in tok:
            continue
        return tok
    return cmd_list[0] if cmd_list else ""


def _reuse_fingerprint(src_file, cmd_list, hdr_sig=""):
    def _file_sig(p):
        try:
            rp = os.path.realpath(p)
            st = os.stat(rp)
            return f"{rp}:{st.st_mtime_ns}:{st.st_size}"
        except OSError:
            return "missing"

    h = hashlib.sha256()
    h.update(_file_sig(src_file).encode())
    h.update(b"\0")
    comp = _resolve_compiler_bin(cmd_list)
    if comp:
        h.update(_file_sig(comp).encode())
    h.update(b"\0")
    h.update(hdr_sig.encode())
    h.update(b"\0")
    h.update("\0".join(cmd_list).encode())
    return h.hexdigest()


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    args = [a for a in argv if not a.startswith("--")]
    if len(args) < 2:
        print("usage: chain_scalar_audit.py BUILD_DIR OUT_DIR [--check] [--list] [--reuse]", file=sys.stderr)
        return 2
    bd, out = os.path.abspath(args[0]), os.path.abspath(args[1])
    check = "--check" in argv
    os.makedirs(out, exist_ok=True)
    cc = json.load(open(bd + "/compile_commands.json"))
    units = [e for e in cc if e["file"].endswith(".hip") and
             ("/libr4d/" in e["file"] or "/core/device/" in e["file"] or "/core/sched/" in e["file"])]
    if not units:
        print("ERROR: no HIP units matched in compile_commands.json", file=sys.stderr)
        return 1 if check else 0

    hdr_sig_cache = {}
    for e in units:
        d = os.path.dirname(os.path.abspath(e["file"]))
        if d not in hdr_sig_cache:
            hdr_sig_cache[d] = _header_tree_sig(e["file"])

    def run(e):
        a = shlex.split(e["command"])
        o = []
        i = 0
        while i < len(a):
            if a[i] == "-o":
                i += 2; continue
            if a[i] == "-c":
                i += 1; continue
            if a[i].startswith("--offload-arch=") and a[i] != "--offload-arch=gfx1201":
                i += 1; continue
            if a[i] == "--no-offload-compress":
                i += 1; continue
            o.append(a[i]); i += 1
        o += shlex.split(os.environ.get("AUDIT_FLAGS", ""))
        cmd_base = [x for x in o if x != e["file"]] + ["--offload-device-only", "-S", e["file"]]
        uid = hashlib.sha256((e["directory"] + "\0" + "\0".join(cmd_base)).encode()).hexdigest()[:12]
        s = os.path.join(out, f"{uid}_{os.path.basename(e['file'])}.s")
        meta = s + ".meta"
        cmd = [x for x in o if x != e["file"]] + ["--offload-device-only", "-S", "-o", s, e["file"]]
        hdr_sig = hdr_sig_cache.get(os.path.dirname(os.path.abspath(e["file"])), "")
        fp = _reuse_fingerprint(e["file"], cmd, hdr_sig)
        if "--reuse" in argv and os.path.exists(s) and os.path.exists(meta):
            try:
                if open(meta).read().strip() == fp:
                    return (True, s)
            except OSError:
                pass
        r = subprocess.run(cmd, cwd=e["directory"], capture_output=True, text=True)
        if r.returncode:
            print("FAIL", e["file"], r.stderr[-400:], file=sys.stderr)
            return (False, e["file"])
        try:
            with open(meta, "w") as mf:
                mf.write(fp + "\n")
        except OSError:
            pass
        return (True, s)

    j_env = os.environ.get("J")
    if j_env:
        J = max(1, int(j_env))
    else:
        try:
            J = max(1, min(24, len(os.sched_getaffinity(0))))
        except AttributeError:
            J = max(1, min(24, os.cpu_count() or 4))

    with cf.ThreadPoolExecutor(J) as ex:
        results = list(ex.map(run, units))
    compile_fails = sum(1 for ok, _ in results if not ok)
    sfs = [path for ok, path in results if ok]

    bad = nk = skip = keep = 0
    want_list = "--list" in argv
    for fn in sorted(sfs):
        rows = audit_asm_lines(open(fn, errors="replace"), only_chained=True, compute_list_after=want_list)
        for r in rows:
            nk += 1
            if r["dc"]:
                keep += 1
                if r["after"]:
                    bad += 1
                    print("BAD unflushed before/without s_dcache_inv: %-70s scalar loads: %d %s" %
                          (r["name"][:70], r["after"], r["ex"]))
                elif "--list" in argv:
                    print("keeps s_dcache_inv: %-90s scalar loads behind the acquire: %d" %
                          (r["name"][:90], r["list_after"]))
                continue
            skip += 1
            if r["after"]:
                bad += 1
            print("%s skips s_dcache_inv: %-90s scalar loads behind the acquire: %d %s" %
                  ("BAD" if r["after"] else "ok ", r["name"][:90], r["after"], r["ex"]))
    print("chained kernels %d: keep s_dcache_inv %d, skip it %d, of those with a scalar load behind the acquire %d" %
          (nk, keep, skip, bad))
    if compile_fails:
        print("ERROR: %d HIP unit(s) failed to compile to gfx1201 assembly" % compile_fails, file=sys.stderr)
    if nk == 0:
        print("ERROR: 0 chained kernels discovered", file=sys.stderr)
    return 1 if (check and (bad or compile_fails or nk == 0)) else 0


if __name__ == "__main__":
    sys.exit(main())
