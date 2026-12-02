/* bw_iqr.h -- IQR (int8-grid / trellis) weight descriptor and decode helpers for libbw.
 *
 * Shares the exact wire encoding of Radiance's IQR containers (IQ4R / IQ8R / IQ6R / TrellisMad)
 * so existing .rad containers load and execute on Blackwell (sm_120) without re-quantizing.
 */
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define BW_IQR_HD __host__ __device__
#else
#define BW_IQR_HD
#endif

namespace bw_iqr {

enum Kind : uint32_t {
    kSigned     = 1,
    kZero       = 2,
    kTable      = 3,
    kGrid       = 4,
    kTrellis    = 5,
    kTrellisMad = 6,
};

enum Scale : uint32_t {
    kBf16       = 0,
    kE4m3Tensor = 1,
    kE4m3Row    = 2,
    kRowF32     = 3,
};

constexpr uint32_t BW_DT_IQR_W = 0x40000000u;
constexpr uint32_t BW_DT_IQR_S = 0x50000000u;
constexpr uint32_t kWordMask   = 0x0FFFFFFFu;

struct Form {
    uint32_t kind = 0;
    uint32_t bits = 0;
    uint32_t lv   = 0;
    uint32_t L    = 0;
    uint32_t lrb  = 0;
    uint32_t scale = 0;
    uint32_t lrun = 0;
    uint32_t rot  = 0;
};

BW_IQR_HD constexpr Form form(uint32_t w) {
    Form f;
    f.kind  = w & 15u;
    f.bits  = (w >> 4) & 31u;
    f.lv    = (w >> 9) & 7u;
    f.L     = (w >> 12) & 31u;
    f.lrb   = (w >> 17) & 7u;
    f.scale = (w >> 20) & 3u;
    f.lrun  = (w >> 22) & 15u;
    f.rot   = (w >> 26) & 1u;
    return f;
}

BW_IQR_HD constexpr bool is_weight_dtype(uint32_t dt) { return (dt & ~kWordMask) == BW_DT_IQR_W; }
BW_IQR_HD constexpr bool is_scale_dtype(uint32_t dt)  { return (dt & ~kWordMask) == BW_DT_IQR_S; }
BW_IQR_HD constexpr bool is_trellis(uint32_t kind)    { return kind == kTrellis || kind == kTrellisMad; }

BW_IQR_HD constexpr uint32_t lane_bits(const Form& f) {
    return f.kind == kGrid ? (64u >> f.lv) * f.bits : 64u * f.bits;
}
BW_IQR_HD constexpr int64_t unit_bytes(const Form& f) { return 4 * static_cast<int64_t>(lane_bits(f)); }
BW_IQR_HD constexpr int64_t codes_bytes(const Form& f, int64_t N, int64_t K) {
    return (N / 16) * (K / 128) * unit_bytes(f);
}
BW_IQR_HD constexpr int64_t align256(int64_t b) { return (b + 255) / 256 * 256; }
BW_IQR_HD constexpr int64_t aux_off(const Form& f, int64_t N, int64_t K) {
    return align256(codes_bytes(f, N, K) + 16);
}
BW_IQR_HD constexpr int64_t s1_bytes(const Form& f, int64_t N, int64_t K) {
    return f.scale == kRowF32 ? N * 4 : N * (K / 128) * (f.scale == kBf16 ? 2 : 1);
}
BW_IQR_HD constexpr int64_t s2_off(const Form& f, int64_t N, int64_t K) {
    return align256(s1_bytes(f, N, K));
}
BW_IQR_HD constexpr int64_t cf_off(const Form& f, int64_t N, int64_t K) {
    return align256(s1_bytes(f, N, K));
}
BW_IQR_HD constexpr int64_t s2_bytes(const Form& f, int64_t N) {
    return f.scale == kE4m3Tensor ? 16 : f.scale == kE4m3Row ? 4 * N : 0;
}
BW_IQR_HD constexpr int64_t blk_off(const Form& f, int64_t N, int64_t K) {
    return s2_off(f, N, K) + align256(s2_bytes(f, N));
}
BW_IQR_HD constexpr int64_t tile_major(int64_t r, int64_t kb, int64_t nkb) {
    return ((r / 16) * nkb + kb) * 16 + (r % 16);
}

/* Extract up to 24 bits starting at bit offset `bit_pos` from a byte stream. */
BW_IQR_HD static inline uint32_t read_bits(const uint8_t* base, uint64_t bit_pos, uint32_t nbits) {
    const uint64_t byte_pos = bit_pos >> 3;
    const uint32_t shift    = static_cast<uint32_t>(bit_pos & 7u);
    uint32_t w = static_cast<uint32_t>(base[byte_pos])
               | (static_cast<uint32_t>(base[byte_pos + 1]) << 8)
               | (static_cast<uint32_t>(base[byte_pos + 2]) << 16)
               | (static_cast<uint32_t>(base[byte_pos + 3]) << 24);
    const uint32_t mask = (nbits >= 32u) ? 0xffffffffu : ((1u << nbits) - 1u);
    return (w >> shift) & mask;
}

/* Compute TrellisMad int8 value directly from trellis state (24-bit multiply matching v_mad_u32_u24). */
BW_IQR_HD static inline int8_t trellis_mad_val(uint32_t st, uint32_t A, uint32_t B) {
    const uint32_t x = ((st & 0xFFFFFFu) * (A & 0xFFFFFFu) + B) & 0x3F3F3F3Fu;
    const uint32_t sum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    return static_cast<int8_t>(static_cast<int32_t>(sum) - 126);
}

}  /* namespace bw_iqr */
