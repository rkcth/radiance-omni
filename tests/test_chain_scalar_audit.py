#!/usr/bin/env python3
"""Unit tests for tests/chain_scalar_audit.py CFG dataflow analysis."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import chain_scalar_audit as csa


class TestChainScalarAuditCFG(unittest.TestCase):
    def test_cold_block_after_s_endpgm_keeps_kernarg_s0_s1(self) -> None:
        """LLVM 22 places r4d_chain_done() (clobbering s[0:1] before s_endpgm) ahead of cold blocks."""
        asm = """
_Z21mqa_sparse_h256_mergeI8r4dchainEvv: ; @merge
.LBB0_0:
    s_add_nc_u64 s[12:13], s[0:1], 0x3e0
    global_inv scope:SCOPE_DEV
    s_cbranch_scc0 .LBB0_5
.LBB0_1:
    s_mov_b64 s[2:3], 0
    s_cbranch_vccnz .LBB0_3
.LBB0_2:
    s_load_b128 s[4:7], s[0:1], 0x3e8
    s_load_b64 s[0:1], s[0:1], 0x3f8
    s_cselect_b32 s3, s13, 0
    s_cselect_b32 s2, s12, 0
.LBB0_3:
    s_cmp_eq_u64 s[2:3], 0
    s_cbranch_scc1 .LBB0_4
    s_load_b64 s[2:3], s[2:3], 0x10
.LBB0_4:
    s_endpgm
.LBB0_5:
    s_load_b128 s[4:7], s[0:1], 0x30
    s_load_b32 s2, s[0:1], 0xb4
    s_branch .LBB0_1
.size _Z21mqa_sparse_h256_mergeI8r4dchainEvv, 1
""".splitlines()
        rows = csa.audit_asm_lines(asm)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["inv"], 1)
        self.assertEqual(rows[0]["dc"], 0)
        self.assertEqual(rows[0]["after"], 0, msg=f"unexpected flags: {rows[0]}")

    def test_non_kernarg_scalar_load_behind_acquire_flagged(self) -> None:
        asm = """
_Z9bad_plainI8r4dchainEvv: ; @bad_plain
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    global_inv scope:SCOPE_DEV
    s_load_b32 s6, s[4:5], 0x0
    s_endpgm
.size _Z9bad_plainI8r4dchainEvv, 1
""".splitlines()
        rows = csa.audit_asm_lines(asm)
        self.assertEqual(rows[0]["after"], 1)
        self.assertEqual(rows[0]["ex"], ["s_load_b32 s6, s[4:5], 0x0"])

    def test_block_placed_before_acquire_but_reachable_after_flagged(self) -> None:
        asm = """
_Z7bad_oooI8r4dchainEvv: ; @bad_ooo
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    s_branch .LBB0_2
.LBB0_1:
    s_load_b32 s6, s[4:5], 0x0
    s_endpgm
.LBB0_2:
    global_inv scope:SCOPE_DEV
    s_branch .LBB0_1
.size _Z7bad_oooI8r4dchainEvv, 1
""".splitlines()
        rows = csa.audit_asm_lines(asm)
        self.assertEqual(rows[0]["after"], 1)

    def test_kernarg_struct_indexing_allowed_while_unknown_sgpr_and_buffer_flagged(self) -> None:
        # Proven 32-bit-derived small index (`s_ashr_i32` + `s_lshl_b64` / `s_lshl_b32`) on `_K` base
        asm_ok_karg = """
_Z10ok_kargidxI8r4dchainEvv: ; @ok_kargidx
.LBB0_0:
    s_mov_b64 s[6:7], s[0:1]
    s_ashr_i32 s5, s4, 31
    s_lshl_b64 s[16:17], s[4:5], 1
    s_add_nc_u64 s[16:17], s[6:7], s[16:17]
    s_lshl_b32 s2, s2, 2
    global_inv scope:SCOPE_DEV
    s_load_u16 s16, s[16:17], 0x4
    s_load_b32 s11, s[6:7], s2 offset:0x30
    s_endpgm
.size _Z10ok_kargidxI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_ok_karg)[0]["after"], 0)

        # Unknown 64-bit SGPR added to kernarg base MUST be flagged
        asm_bad_add = """
_Z11bad_reg_addI8r4dchainEvv: ; @bad_reg_add
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    s_add_nc_u64 s[2:3], s[0:1], s[4:5]
    global_inv scope:SCOPE_DEV
    s_load_b32 s6, s[2:3], 0x0
    s_endpgm
.size _Z11bad_reg_addI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_bad_add)[0]["after"], 1)

        # Unknown SGPR offset on s_load_* MUST be flagged
        asm_bad_off = """
_Z11bad_reg_offI8r4dchainEvv: ; @bad_reg_off
.LBB0_0:
    s_load_b32 s4, s[0:1], 0x10
    global_inv scope:SCOPE_DEV
    s_load_b32 s6, s[0:1], s4
    s_endpgm
.size _Z11bad_reg_offI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_bad_off)[0]["after"], 1)

        # s_buffer_load_* is always flagged
        asm_buf = """
_Z10bad_bufloadI8r4dchainEvv: ; @bad_bufload
.LBB0_0:
    global_inv scope:SCOPE_DEV
    s_buffer_load_b32 s6, s[0:3], 0x0
    s_endpgm
.size _Z10bad_bufloadI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_buf)[0]["after"], 1)

        # Adding an offset to a nullable (_KZ) pointer must NOT promote it to _K
        asm_kz_add = """
_Z10bad_kz_addI8r4dchainEvv: ; @bad_kz_add
.LBB0_0:
    s_cselect_b32 s3, s1, 0
    s_cselect_b32 s2, s0, 0
    s_add_nc_u64 s[2:3], s[2:3], 0x10
    global_inv scope:SCOPE_DEV
    s_load_b32 s6, s[2:3], 0x0
    s_endpgm
.size _Z10bad_kz_addI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_kz_add)[0]["after"], 1)

    def test_unguarded_cselect_and_mixed_half_u64_guard_flagged(self) -> None:
        asm_unguarded = """
_Z13bad_unguardedI8r4dchainEvv: ; @bad_unguarded
.LBB0_0:
    s_add_nc_u64 s[12:13], s[0:1], 0x3e0
    global_inv scope:SCOPE_DEV
    s_cselect_b32 s3, s13, 0
    s_cselect_b32 s2, s12, 0
    s_load_b64 s[2:3], s[2:3], 0x10
    s_endpgm
.size _Z13bad_unguardedI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_unguarded)[0]["after"], 1)

        # Mixed halves (s2=_K, s3=_KZ): s[2:3] != 0 does NOT prove s3 != 0 -> MUST be flagged!
        asm_mixed_u64 = """
_Z13bad_mixed_u64I8r4dchainEvv: ; @bad_mixed_u64
.LBB0_0:
    s_add_nc_u64 s[12:13], s[0:1], 0x3e0
    global_inv scope:SCOPE_DEV
    s_mov_b32 s2, s12
    s_cselect_b32 s3, s13, 0
    s_cmp_eq_u64 s[2:3], 0
    s_cbranch_scc1 .LBB0_1
    s_load_b64 s[2:3], s[2:3], 0x10
.LBB0_1:
    s_endpgm
.size _Z13bad_mixed_u64I8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_mixed_u64)[0]["after"], 1)

    def test_structurized_zero_mask_prunes_dead_implicit_def_path_only(self) -> None:
        asm_ok = """
_Z12ok_structI8r4dchainEvv: ; @ok_struct
.LBB0_0:
    s_add_nc_u64 s[34:35], s[0:1], 0x3e0
    global_inv scope:SCOPE_DEV
    s_cbranch_scc0 .LBB0_2
.LBB0_1:
    s_mov_b32 s4, 0
    ; implicit-def: $sgpr2_sgpr3
    s_cbranch_execz .LBB0_3
.LBB0_2:
    s_cselect_b32 s3, s35, 0
    s_cselect_b32 s2, s34, 0
    s_cmp_eq_u64 s[2:3], 0
    s_cbranch_scc1 .LBB0_4
    s_and_b32 s4, vcc_lo, exec_lo
.LBB0_3:
    s_and_saveexec_b32 s0, s4
    s_cbranch_execz .LBB0_4
    s_load_b64 s[2:3], s[2:3], 0x10
.LBB0_4:
    s_endpgm
.size _Z12ok_structI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_ok)[0]["after"], 0)

        # Without the zero-mask execz guard, implicit-def MUST poison s[2:3] and be flagged!
        asm_bad = """
_Z13bad_impdefI8r4dchainEvv: ; @bad_impdef
.LBB0_0:
    s_add_nc_u64 s[34:35], s[0:1], 0x3e0
    global_inv scope:SCOPE_DEV
    s_cbranch_scc0 .LBB0_2
.LBB0_1:
    ; implicit-def: $sgpr2_sgpr3_sgpr4_sgpr5
    s_branch .LBB0_3
.LBB0_2:
    s_mov_b64 s[2:3], s[34:35]
.LBB0_3:
    s_load_b64 s[2:3], s[2:3], 0x10
    s_endpgm
.size _Z13bad_impdefI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_bad)[0]["after"], 1)

    def test_s_dcache_inv_checked_per_path_and_in_order(self) -> None:
        # 1) s_load BEFORE s_dcache_inv -> MUST be flagged
        asm_wrong_order = """
_Z11bad_dc_ordI8r4dchainEvv: ; @bad_dc_ord
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    global_inv scope:SCOPE_DEV
    s_load_b32 s6, s[4:5], 0x0
    s_dcache_inv
    s_endpgm
.size _Z11bad_dc_ordI8r4dchainEvv, 1
""".splitlines()
        r_bad = csa.audit_asm_lines(asm_wrong_order)[0]
        self.assertEqual(r_bad["dc"], 1)
        self.assertEqual(r_bad["after"], 1)

        # 2) Stale s_dcache_inv BEFORE global_inv (same block AND separate blocks) -> MUST be flagged
        asm_stale_same = """
_Z13bad_stale_blkI8r4dchainEvv: ; @bad_stale_blk
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    s_dcache_inv
    global_inv scope:SCOPE_DEV
    s_load_b32 s6, s[4:5], 0x0
    s_endpgm
.size _Z13bad_stale_blkI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_stale_same)[0]["after"], 1)

        asm_stale_split = """
_Z13bad_stale_cfgI8r4dchainEvv: ; @bad_stale_cfg
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    s_dcache_inv
    s_branch .LBB0_1
.LBB0_1:
    global_inv scope:SCOPE_DEV
    s_load_b32 s6, s[4:5], 0x0
    s_endpgm
.size _Z13bad_stale_cfgI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_stale_split)[0]["after"], 1)

        # 3) Missing s_dcache_inv on one diamond path -> MUST be flagged
        asm_diamond = """
_Z11bad_diamondI8r4dchainEvv: ; @bad_diamond
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    global_inv scope:SCOPE_DEV
    s_cbranch_scc0 .LBB0_2
.LBB0_1:
    s_dcache_inv
.LBB0_2:
    s_load_b32 s6, s[4:5], 0x0
    s_endpgm
.size _Z11bad_diamondI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_diamond)[0]["after"], 1)

        # 3b) Asymmetric diamond (branch A flushes, branch B has global_inv without flush) -> MUST be flagged!
        asm_asym_diamond = """
_Z14bad_asym_diamI8r4dchainEvv: ; @bad_asym_diam
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    s_cbranch_scc0 .LBB0_2
.LBB0_1:
    global_inv scope:SCOPE_DEV
    s_dcache_inv
    s_branch .LBB0_3
.LBB0_2:
    global_inv scope:SCOPE_DEV
.LBB0_3:
    s_load_b32 s6, s[4:5], 0x0
    s_endpgm
.size _Z14bad_asym_diamI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_asym_diamond)[0]["after"], 1)

        # 4) s_dcache_inv BEFORE s_load on all paths -> clean (after=0, list_after=1 for survey)
        asm_good_order = """
_Z12good_dc_ordI8r4dchainEvv: ; @good_dc_ord
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    global_inv scope:SCOPE_DEV
    s_dcache_inv
    s_wait_kmcnt 0x0
    s_load_b32 s6, s[4:5], 0x0
    s_endpgm
.size _Z12good_dc_ordI8r4dchainEvv, 1
""".splitlines()
        r_good = csa.audit_asm_lines(asm_good_order, compute_list_after=True)[0]
        self.assertEqual(r_good["dc"], 1)
        self.assertEqual(r_good["after"], 0)
        self.assertEqual(r_good["list_after"], 1)

        # 5) Multi-GPU / work-pool kernel: conditional r4d_chain_wait() + later internal global_inv
        asm_allreduce = """
_Z12good_ar_peerI8r4dchainEvv: ; @good_ar_peer
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    s_cbranch_scc1 .LBB0_2
.LBB0_1:
    global_inv scope:SCOPE_DEV
    s_dcache_inv
.LBB0_2:
    global_inv scope:SCOPE_SYS
    s_load_b32 s6, s[4:5], 0x0
    s_endpgm
.size _Z12good_ar_peerI8r4dchainEvv, 1
""".splitlines()
        r_ar = csa.audit_asm_lines(asm_allreduce)[0]
        self.assertEqual(r_ar["dc"], 1)
        self.assertEqual(r_ar["after"], 0)

    def test_long_branch_resolved_while_indirect_jump_poisons(self) -> None:
        # LLVM PC-relative long branch preserves kernarg s[0:1] cleanly
        asm_lb = """
_Z10ok_long_brI8r4dchainEvv: ; @ok_long_br
.LBB0_0:
    global_inv scope:SCOPE_DEV
    s_getpc_b64 s[96:97]
.Lpost_getpc0:
    s_wait_alu 0xfffe
    s_add_co_u32 s96, s96, (.LBB0_1-.Lpost_getpc0)&4294967295
    s_add_co_ci_u32 s97, s97, (.LBB0_1-.Lpost_getpc0)>>32
    s_wait_alu 0xfffe
    s_setpc_b64 s[96:97]
.LBB0_1:
    s_load_b32 s6, s[0:1], 0x10
    s_endpgm
.size _Z10ok_long_brI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_lb)[0]["after"], 0)

        # Genuinely indirect s_setpc_b64 conservatively poisons labeled targets
        asm_ind = """
_Z10bad_indirI8r4dchainEvv: ; @bad_indir
.LBB0_0:
    global_inv scope:SCOPE_DEV
    s_setpc_b64 s[4:5]
.LBB0_1:
    s_load_b32 s6, s[0:1], 0x10
    s_endpgm
.size _Z10bad_indirI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_ind)[0]["after"], 1)

    def test_amdhsa_kernel_dispatch_ptr_shifts_kernarg_to_s2_s3(self) -> None:
        asm = """
_Z12ok_disp_kargI8r4dchainEvv: ; @ok_disp_karg
.LBB0_0:
    global_inv scope:SCOPE_DEV
    s_load_b64 s[4:5], s[2:3], 0x3e0
    s_endpgm
.size _Z12ok_disp_kargI8r4dchainEvv, 1
.amdhsa_kernel _Z12ok_disp_kargI8r4dchainEvv
    .amdhsa_user_sgpr_dispatch_ptr 1
    .amdhsa_user_sgpr_queue_ptr 0
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
.end_amdhsa_kernel
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm)[0]["after"], 0)

    def test_scc_overwrite_and_vcc_exec_clobbers_invalidate_guards(self) -> None:
        # Overwriting s2 after `s_cmp_eq_u32 s2, 0` MUST invalidate the SCC guard fact!
        asm_scc_stale = """
_Z13bad_scc_staleI8r4dchainEvv: ; @bad_scc_stale
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    global_inv scope:SCOPE_DEV
    s_cmp_eq_u32 s2, 0
    s_mov_b32 s2, s4
    s_cbranch_scc1 .LBB0_1
    s_endpgm
.LBB0_1:
    s_load_b32 s6, s[0:1], s2
    s_endpgm
.size _Z13bad_scc_staleI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_scc_stale)[0]["after"], 1)

        # `v_add_co_u32 v0, vcc_lo, v1, v2` writes vcc_lo in operand 1 -> MUST clobber vcc_zero!
        asm_vcc_clob = """
_Z13bad_vcc_clobI8r4dchainEvv: ; @bad_vcc_clob
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    global_inv scope:SCOPE_DEV
    s_mov_b32 s2, 0
    s_and_b32 vcc_lo, exec_lo, s2
    v_add_co_u32 v0, vcc_lo, v1, v2
    s_cbranch_vccz .LBB0_1
    s_load_b32 s6, s[4:5], 0x0
.LBB0_1:
    s_endpgm
.size _Z13bad_vcc_clobI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_vcc_clob)[0]["after"], 1)

        # `v_cmpx_eq_u32_e32` modifies exec_lo -> MUST clobber exec_zero!
        asm_exec_clob = """
_Z14bad_exec_clobI8r4dchainEvv: ; @bad_exec_clob
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    global_inv scope:SCOPE_DEV
    s_mov_b32 s2, 0
    s_and_saveexec_b32 s3, s2
    v_cmpx_eq_u32_e32 0, v0
    s_cbranch_execz .LBB0_1
    s_load_b32 s6, s[4:5], 0x0
.LBB0_1:
    s_endpgm
.size _Z14bad_exec_clobI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_exec_clob)[0]["after"], 1)

        # Huge/negative immediate offsets and shift-by-0 laundering MUST be rejected
        asm_huge_imm = """
_Z12bad_huge_immI8r4dchainEvv: ; @bad_huge_imm
.LBB0_0:
    s_add_nc_u64 s[2:3], s[0:1], 0x100000
    global_inv scope:SCOPE_DEV
    s_load_b32 s6, s[2:3], 0x0
    s_endpgm
.size _Z12bad_huge_immI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_huge_imm)[0]["after"], 1)

        asm_shl0 = """
_Z8bad_shl0I8r4dchainEvv: ; @bad_shl0
.LBB0_0:
    s_load_b32 s4, s[0:1], 0x10
    s_lshl_b32 s2, s4, 0
    global_inv scope:SCOPE_DEV
    s_load_b32 s6, s[0:1], s2
    s_endpgm
.size _Z8bad_shl0I8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_shl0)[0]["after"], 1)

        # `s_and_not1_saveexec_b32` flips exec_lo non-zero -> MUST clobber exec_zero!
        asm_saveexec_clob = """
_Z14bad_saveexec_cI8r4dchainEvv: ; @bad_saveexec_c
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    global_inv scope:SCOPE_DEV
    s_mov_b32 s2, 0
    s_and_saveexec_b32 s3, s2
    s_and_not1_saveexec_b32 s3, s3
    s_cbranch_execz .LBB0_1
    s_load_b32 s6, s[4:5], 0x0
.LBB0_1:
    s_endpgm
.size _Z14bad_saveexec_cI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_saveexec_clob)[0]["after"], 1)

        # VOP3B carry-out in ops[1] (`v_add_co_u32_e64 v0, s2, v1, v2`) MUST kill _Z in s2!
        asm_vop3b_kill = """
_Z13bad_vop3b_kilI8r4dchainEvv: ; @bad_vop3b_kil
.LBB0_0:
    s_load_b64 s[4:5], s[0:1], 0x10
    global_inv scope:SCOPE_DEV
    s_mov_b32 s2, 0
    v_add_co_u32_e64 v0, s2, v1, v2
    s_and_saveexec_b32 s3, s2
    s_cbranch_execz .LBB0_1
    s_load_b32 s6, s[4:5], 0x0
.LBB0_1:
    s_endpgm
.size _Z13bad_vop3b_kilI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_vop3b_kill)[0]["after"], 1)

        # Unrecognized 3rd operand on s_load_* (e.g. `m0`) and out-of-line calls behind acquire fail closed!
        asm_m0_off = """
_Z10bad_m0_offI8r4dchainEvv: ; @bad_m0_off
.LBB0_0:
    global_inv scope:SCOPE_DEV
    s_load_b32 s6, s[0:1], m0
    s_endpgm
.size _Z10bad_m0_offI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_m0_off)[0]["after"], 1)

        asm_call = """
_Z10bad_call_uI8r4dchainEvv: ; @bad_call_u
.LBB0_0:
    global_inv scope:SCOPE_DEV
    s_swappc_b64 s[30:31], s[4:5]
    s_endpgm
.size _Z10bad_call_uI8r4dchainEvv, 1
""".splitlines()
        self.assertEqual(csa.audit_asm_lines(asm_call)[0]["after"], 1)

    def test_tab_separated_mnemonics_and_operands_parsed_identically(self) -> None:
        """Tab-separated mnemonic/operand fields (e.g. `s_load_b32\\ts6, ...`) must be parsed identically."""
        asm_bad = [
            "_Z11bad_tab_sepI8r4dchainEvv: ; @bad_tab_sep",
            ".LBB0_0:",
            "\ts_load_b64\ts[4:5], s[0:1], 0x10",
            "\tglobal_inv\tscope:SCOPE_DEV",
            "\ts_branch\t.LBB0_1",
            ".LBB0_1:",
            "\ts_load_b32\ts6, s[4:5], 0x0",
            "\ts_endpgm",
            "\t.size\t_Z11bad_tab_sepI8r4dchainEvv, 1",
        ]
        rows = csa.audit_asm_lines(asm_bad)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["inv"], 1)
        self.assertEqual(rows[0]["after"], 1)
        self.assertEqual(rows[0]["ex"], ["s_load_b32\ts6, s[4:5], 0x0"])

    def test_missing_cli_args_returns_usage_code(self) -> None:
        self.assertEqual(csa.main([]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
