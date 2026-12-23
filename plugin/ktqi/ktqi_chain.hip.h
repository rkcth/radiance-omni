/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * Derived from StillDeadcode/radiance kernels/libr4d/r4d_chain.h, adapted for ktqi. */
/* ktqi_chain.hip.h -- Kernel chaining wait and completion helpers for ktqi (RadKernelChainFn,
 * rad_abi.h).
 *
 * A chained launch drops the AQL barrier bit. The engine writes a 32-byte record at
 * RAD_CHAIN_KARG_OFF in the kernel's argument slot. A chained kernel instantiation carries the
 * `r4dchain` template type in its symbol name and brackets its body with r4d_chain_wait() and
 * r4d_chain_done(). The plain form (R4dUnchained) never reads the record, so standalone tests and
 * unchained launches stay untouched.
 *
 * Every block must execute r4d_chain_done() exactly once, so any kernel with early returns keeps
 * its body inside a __device__ helper called from the kernel wrapper.
 *
 * r4d_chain_wait() follows the agent-scope acquire fence with s_dcache_inv and s_wait_kmcnt 0x0,
 * so scalar loads behind the wait see fresh data and ktqi can report rad_kernel_chain() == 2. */
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include "rad_abi.h"

/* Decode and verify row ceiling for chained kernel forms (matches stock libr4d m64 GEMM ceiling
 * and covers multi-user speculative verify batches up to 64 rows); prefill above this stays plain. */
#ifndef KTQI_CHAIN_MAX_M
#define KTQI_CHAIN_MAX_M 64
#endif

/* Kernel template chain tag: `r4dchain` puts "r4dchain" into the mangled kernel symbol name so the
 * Radiance AQL backend writes the chain record and drops the barrier bit. */
struct r4dchain     { static constexpr bool on = true; };
struct R4dUnchained { static constexpr bool on = false; };

#if !defined(__HIP__)
__device__ __forceinline__ void r4d_chain_wait() {}
__device__ __forceinline__ void r4d_chain_wait_vec() {}
__device__ __forceinline__ void r4d_chain_done() {}
#else

struct R4dChainRec {
    unsigned long long  magic, target;
    unsigned long long* ctr;
    unsigned long long  check;
};

/* Empty the scalar D-cache ahead of reading RadChainRec at kernarg + 992 on GFX12 (PR #1104). */
__device__ __forceinline__ void r4d_chain_flush_scalar() {
#if defined(__GFX12__)
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#endif
}

/* Re-read from kernarg at both ends so no pointer stays live across the kernel body. */
__device__ __forceinline__ const R4dChainRec* r4d_chain_rec() {
    const R4dChainRec* r = (const R4dChainRec*)((const char*)__builtin_amdgcn_kernarg_segment_ptr() +
                                                RAD_CHAIN_KARG_OFF);
    const unsigned long long magic = r->magic, target = r->target, check = r->check;
    const unsigned long long* ctr = r->ctr;
    if (magic != RAD_CHAIN_MAGIC ||
        check != (magic ^ target ^ (unsigned long long)(uintptr_t)ctr ^ RAD_CHAIN_CHECK))
        return nullptr;
    return r;
}

#ifndef R4D_CHAIN_FAST
#define R4D_CHAIN_FAST 8
#endif
#ifndef R4D_CHAIN_SLOW
#define R4D_CHAIN_SLOW 16
#endif
#ifndef R4D_CHAIN_TINY
#define R4D_CHAIN_TINY 16
#endif
#ifndef R4D_CHAIN_SMALL
#define R4D_CHAIN_SMALL 64
#endif
#ifndef R4D_CHAIN_MID
#define R4D_CHAIN_MID 4
#endif

/* Agent-scope acquire for vector caches plus manual scalar-cache invalidation for SMEM loads. */
__device__ __forceinline__ void r4d_chain_acquire(bool scalar = true) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (scalar) asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
}

template <bool Scalar>
__device__ __forceinline__ void r4d_chain_wait_impl() {
#ifndef R4D_CHAIN_SURVEY_NO_SCALAR
    r4d_chain_flush_scalar();
#endif
    const R4dChainRec* r = r4d_chain_rec();
    if (!r) return;
    /* All ktqi kernels launch 1D blocks (blockDim.y == 1, blockDim.z == 1); checking only
     * threadIdx.x keeps .amdhsa_system_vgpr_workitem_id at 0 and avoids an extra live VGPR. */
    if (threadIdx.x == 0) {
        const unsigned long long target = r->target;
        unsigned long long* ctr = r->ctr;
        const unsigned nblk = gridDim.x * gridDim.y * gridDim.z;
        int n = 0;
        while (__hip_atomic_load(ctr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < target) {
            if (n < R4D_CHAIN_FAST) {
                __builtin_amdgcn_s_sleep(1);
                ++n;
            } else if (nblk <= R4D_CHAIN_TINY) {
                __builtin_amdgcn_s_sleep(1);
            } else if (nblk <= R4D_CHAIN_SMALL) {
                __builtin_amdgcn_s_sleep(R4D_CHAIN_MID);
            } else {
                __builtin_amdgcn_s_sleep(R4D_CHAIN_SLOW);
            }
        }
    }
    __syncthreads();
    r4d_chain_acquire(Scalar);
}

#ifdef R4D_CHAIN_SURVEY_NO_SCALAR
__device__ __forceinline__ void r4d_chain_wait() { r4d_chain_wait_impl<false>(); }
#else
__device__ __forceinline__ void r4d_chain_wait() { r4d_chain_wait_impl<true>(); }
#endif

#ifdef R4D_CHAIN_SCINV_ALWAYS
__device__ __forceinline__ void r4d_chain_wait_vec() { r4d_chain_wait_impl<true>(); }
#else
__device__ __forceinline__ void r4d_chain_wait_vec() { r4d_chain_wait_impl<false>(); }
#endif

/* After the block's last write: agent-scope release, block barrier, then one add per block. */
__device__ __forceinline__ void r4d_chain_done() {
    const R4dChainRec* r = r4d_chain_rec();
    if (!r) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0)
        __hip_atomic_fetch_add(r->ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
#endif /* __HIP__ */
