/* OMNI-ONLY — DO NOT UPSTREAM: Radiance Omni npack v1 Universal Ring Bus Kernels. */
/* npack_wire.h -- Shared POD wire formats and math helpers for npack v1 Ring Bus ops.
 *
 * Lives in kernelcommon/npack/ (installed alongside abi/ headers; RAD_ABI_VERSION stays 50u).
 * Included by libref/, libr4d/, and host unit/selftest harnesses so host staging and every
 * backend kernel agree byte-for-byte on every buffer layout, both in-tree and out-of-tree.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

/* Upper bounds matching abi/omni_npack_format.h (NPK_FLOW_MAX_RINGS = 16). */
static constexpr uint32_t kRadNpackMaxRings          = 16u;
static constexpr uint32_t kRadNpackMaxCastPrototypes = 8u;   /* max prototypes K per ring */
static constexpr uint32_t kRadNpackMaxCastGates      = 64u;  /* max total CAST gate rows per layer */
static constexpr uint32_t kRadNpackMaxHc             = 8u;
static constexpr uint32_t kRadNpackMaxHits           = 8u;
static constexpr uint32_t kRadNpackMaxProbes         = 32u;

/* Word counts (32-bit u32 words) for structured POD device buffers. */
static constexpr uint32_t kRadNpackOnRowWords     = 2u;   /* [0]=masks, [1]=(seq_slot<<8)|phase */
static constexpr uint32_t kRadNpackRingDescWords  = 32u;  /* 128 B per-ring per-slot descriptor */
static constexpr uint32_t kRadNpackCastParamWords = 4u;   /* 16 B per-gate CAST config */

/* Phase flags in on_rows[m * 2 + 1] bits [0..7]. */
static constexpr uint32_t kRadNpackPhasePrefillLast = 1u << 0; /* Latch CAST gate on this row */
static constexpr uint32_t kRadNpackPhaseDecode      = 1u << 1; /* Decode / speculative verify */
static constexpr uint32_t kRadNpackPhasePrefill     = 1u << 2; /* Non-last prefill row */

/* Unmounted / invalid sequence slot sentinel (24-bit max in word 1 >> 8). */
static constexpr uint32_t kRadNpackNoSeqSlot = 0xFFFFFFu;

/* Feature flags in RadNpackRingSlotDesc::flags. */
static constexpr uint32_t kRadNpackRingHasEngram   = 1u << 0; /* Pillar 2 Engram active in ring */
static constexpr uint32_t kRadNpackRingHasKvmem    = 1u << 1; /* Pillar 3 KVMem active in ring */
static constexpr uint32_t kRadNpackRingDirectSlots = 1u << 2; /* probe_keys holds direct 1-based slot IDs */
static constexpr uint32_t kRadNpackRingWeightsF32  = 1u << 3; /* Weight pointers are F32 (default 0 = BF16) */

/* Flags in RadNpackCastGateParam::flags. */
static constexpr uint32_t kRadNpackCastFlagClearOther = 1u << 0; /* Clear non-evaluated bits on latch */

/* Fixed-size 128-byte (32 u32 words) per-ring per-slot device descriptor table entry.
 * Lives in a fixed-address device buffer `ring_descs[n_rings]` updated via H2D memcpy on
 * mount/unmount so HIP Graphs / PassTape never capture stale per-ring weight pointers. */
struct alignas(8) RadNpackRingSlotDesc {
    /* Pillar 2 Engram pointers (device/host addresses as u64, 0 if !HasEngram) */
    uint64_t eng_ht_keys;       /* [eng_ht_cap] u64 (0 = empty bucket) */
    uint64_t eng_ht_slots;      /* [eng_ht_cap] i32 (1..eng_n_active) */
    uint64_t eng_active_table;  /* [eng_n_active, eng_d_e] bf16 (or f32 if WeightsF32) */
    uint64_t eng_inv_freq;      /* [1 + eng_n_active] f32 (optional, 0 = all 1.0f) */
    uint64_t eng_w_k_bus;       /* [d_ring, eng_d_e] bf16 (or f32) */
    uint64_t eng_w_v_bus;       /* [d_ring, eng_d_e] bf16 (or f32) */
    /* Pillar 3 KVMem pointers (device/host addresses as u64, 0 if !HasKvmem) */
    uint64_t kv_keys;           /* [kv_num_slots, d_ring] bf16 (or f32) */
    uint64_t kv_values;         /* [kv_num_slots, d_ring] bf16 (or f32) */
    /* Pillar 2 Engram geometry & scalar params */
    uint32_t flags;             /* kRadNpackRing* bitmask */
    uint32_t eng_ht_cap;        /* power of two (0 if DirectSlots) */
    uint32_t eng_n_active;      /* number of rows in eng_active_table */
    uint32_t eng_d_e;           /* embedding dimension (e.g., 256) */
    uint32_t eng_max_hits;      /* max deduplicated hits/token (clamped to [1..kRadNpackMaxHits]) */
    float    eng_s_gate;        /* gate scale, clamped to [1.0, 32.0] */
    float    eng_b_gate;        /* gate bias */
    float    eng_eps;           /* hard-zero silence threshold in [0.0, 1.0) */
    /* Pillar 3 KVMem geometry & scalar params */
    uint32_t kv_num_slots;      /* M_kv (e.g., 128) */
    float    kv_eff_null_logit; /* pre-floored max(null_logit, log(M_kv) + null_margin) */
    float    kv_eff_scale;      /* pre-clamped exp(clamp(log_scale, 0, log(64))) */
    float    kv_eps;            /* hard-zero silence threshold in [0.0, 1.0) */
    /* Multi-ring scaling & reserved padding */
    float    ring_weight;       /* static per-ring scale multiplier (default 1.0f; <=0 disables) */
    uint32_t reserved[3];       /* 0 */
};

/* Fixed-size 16-byte (4 u32 words) per-gate CAST parameter entry. */
struct RadNpackCastGateParam {
    float    tau_gate; /* active iff cos(x - mu, v) >= tau_gate */
    uint32_t ring_bit; /* target bit index in [0..15] of seq_active[seq_slot] */
    uint32_t flags;    /* kRadNpackCastFlag* bitmask */
    uint32_t reserved; /* 0 */
};

#ifdef __cplusplus
static_assert(sizeof(RadNpackRingSlotDesc) == (size_t)kRadNpackRingDescWords * 4u,
              "RadNpackRingSlotDesc must be 128 bytes");
static_assert(alignof(RadNpackRingSlotDesc) == 8u,
              "RadNpackRingSlotDesc must be 8-byte aligned");
static_assert(sizeof(RadNpackCastGateParam) == (size_t)kRadNpackCastParamWords * 4u,
              "RadNpackCastGateParam must be 16 bytes");
static_assert(alignof(RadNpackCastGateParam) == 4u,
              "RadNpackCastGateParam must be 4-byte aligned");
#endif

#if defined(__HIPCC__)
#define RAD_NPK_HD __host__ __device__ __forceinline__
#else
#define RAD_NPK_HD static inline
#endif

RAD_NPK_HD uint32_t rad_npack_pack_on_w0(uint16_t active_mask16, uint16_t bypass_mask16) {
    return ((uint32_t)bypass_mask16 << 16) | (uint32_t)active_mask16;
}

RAD_NPK_HD uint32_t rad_npack_pack_on_w1(uint32_t seq_slot, uint8_t phase_flags) {
    return ((seq_slot & 0xFFFFFFu) << 8) | (uint32_t)phase_flags;
}

RAD_NPK_HD uint32_t rad_npack_on_seq_slot(uint32_t w1) { return w1 >> 8; }
RAD_NPK_HD uint32_t rad_npack_on_phase(uint32_t w1) { return w1 & 0xFFu; }

/* Effective active ring bitmask for row `m` (zero-sync device/host evaluation). */
RAD_NPK_HD uint32_t rad_npack_eff_mask(const uint32_t* on_rows, uint32_t m,
                                       const uint32_t* seq_active, uint32_t max_seqs,
                                       uint32_t n_rings) {
    if (!on_rows || n_rings == 0u) return 0u;
    const uint32_t w0          = on_rows[(size_t)m * 2u + 0u];
    const uint32_t w1          = on_rows[(size_t)m * 2u + 1u];
    const uint32_t req_mask    = w0 & 0xFFFFu;
    if (req_mask == 0u) return 0u;
    const uint32_t bypass_mask = (w0 >> 16) & 0xFFFFu;
    const uint32_t seq_slot    = w1 >> 8;
    const uint32_t gate_mask =
        (seq_active && seq_slot < max_seqs) ? (seq_active[seq_slot] & 0xFFFFu) : 0u;
    const uint32_t ring_bound = (n_rings >= 16u) ? 0xFFFFu : ((1u << n_rings) - 1u);
    return req_mask & (bypass_mask | gate_mask) & ring_bound;
}

/* Row-active check for socket Q/inject (does not depend on n_rings; checks any bit in 0..15). */
RAD_NPK_HD uint32_t rad_npack_row_active_mask(const uint32_t* on_rows, uint32_t m,
                                              const uint32_t* seq_active, uint32_t max_seqs) {
    return rad_npack_eff_mask(on_rows, m, seq_active, max_seqs, kRadNpackMaxRings);
}

RAD_NPK_HD float rad_npack_u32_to_f32(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
#endif
}

RAD_NPK_HD uint32_t rad_npack_f32_to_u32(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(uint32_t, f);
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
#endif
}

RAD_NPK_HD float rad_npack_bf16_to_f32(uint16_t b) {
    return rad_npack_u32_to_f32((uint32_t)b << 16);
}

/* IEEE round-to-nearest-even f32 -> bf16, preserving quiet NaNs. */
RAD_NPK_HD uint16_t rad_npack_f32_to_bf16(float f) {
    const uint32_t u = rad_npack_f32_to_u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

RAD_NPK_HD float rad_npack_f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t exp  = ((uint32_t)h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return rad_npack_u32_to_f32(bits);
}

/* Bounded open-addressed 64-bit hash table linear probe (0 = empty bucket, 1..n_active = slot).
 * Exact mirror of Utf8NGramVocab::probe_key64() in qwen4_hats_v3/npack_v1/utf8_ngram.py. */
RAD_NPK_HD int32_t rad_npack_ht_probe(const uint64_t* ht_keys, const int32_t* ht_slots,
                                      uint32_t ht_cap, uint32_t n_active, uint64_t key64) {
    if (key64 == 0ull || !ht_keys || !ht_slots || ht_cap == 0u ||
        (ht_cap & (ht_cap - 1u)) != 0u || n_active == 0u) {
        return 0;
    }
    const uint32_t mask = ht_cap - 1u;
    uint32_t idx = (uint32_t)(key64 & (uint64_t)mask);
    for (uint32_t step = 0u; step < ht_cap; ++step) {
        const uint64_t cur = ht_keys[idx];
        if (cur == 0ull) return 0;
        if (cur == key64) {
            const int32_t slot = ht_slots[idx];
            return (slot > 0 && (uint32_t)slot <= n_active) ? slot : 0;
        }
        idx = (idx + 1u) & mask;
    }
    return 0;
}

#undef RAD_NPK_HD
