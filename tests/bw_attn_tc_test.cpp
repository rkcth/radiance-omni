/* bw_attn_tc_test.cpp -- deterministic host verification of libbw SM120 Tensor-Core Paged
 * Attention routing, static split-KV envelopes, exact m16n8k16 MMA fragment tiling, FP32 online
 * softmax, BF16/I8/F8E4M3 KV dequantization, causal/sliding-window/tree-verify (`tmask`) masking,
 * attention sinks, and ragged mixed-sequence isolation directly against libref.so.
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_plugin.h"
#include "../libbw/bw_attn_logic.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <string>
#include <vector>

namespace {

using LaunchFn = int (*)(const RadArgs*, RadStream);

struct RefLib {
    void*    h         = nullptr;
    LaunchFn paged     = nullptr;
    LaunchFn tree      = nullptr;
    LaunchFn sink      = nullptr;
    LaunchFn kv_store  = nullptr;
};

RefLib open_ref() {
    RefLib R;
    std::vector<std::string> paths;
    if (const char* home = std::getenv("RADIANCE_HOME"))
        paths.push_back(std::string(home) + "/kernels/libref.so");
    paths.push_back("radiance_home/kernels/libref.so");
    paths.push_back("build/radiance_home/kernels/libref.so");
    paths.push_back("../radiance_home/kernels/libref.so");
    for (const auto& p : paths) {
        R.h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (R.h) break;
    }
    if (!R.h) return R;
    auto open = reinterpret_cast<int (*)(void)>(dlsym(R.h, "rad_plugin_open"));
    if (open && open() < 0) return R;
    auto cnt = reinterpret_cast<int (*)(void)>(dlsym(R.h, "rad_kernel_count"));
    auto at  = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(R.h, "rad_kernel_at"));
    if (!cnt || !at) return R;
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* k = at(i);
        if (!k || !k->op) continue;
        if (std::strcmp(k->op, "attn_paged") == 0)      R.paged    = k->launch;
        if (std::strcmp(k->op, "attn_paged_tree") == 0) R.tree     = k->launch;
        if (std::strcmp(k->op, "attn_paged_sink") == 0) R.sink     = k->launch;
        if (std::strcmp(k->op, "kv_store") == 0)        R.kv_store = k->launch;
    }
    return R;
}

uint32_t g_rng = 0x51a7c0deu;
float rand_f32(float amp = 1.0f) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    const float u = static_cast<float>(g_rng & 0x00ffffffu) / static_cast<float>(0x01000000u);
    return (2.0f * u - 1.0f) * amp;
}

RadParam P_I(const char* k, int64_t v) {
    RadParam p {};
    p.key = k; p.kind = RAD_P_INT; p.ival = v;
    return p;
}
RadParam P_F(const char* k, double v) {
    RadParam p {};
    p.key = k; p.kind = RAD_P_F64; p.dval = v;
    return p;
}
RadParam P_S(const char* k, const char* v) {
    RadParam p {};
    p.key = k; p.kind = RAD_P_STR; p.sval = v;
    return p;
}

RadTensor make_1d(void* ptr, uint32_t dt, int64_t n) {
    RadTensor t {};
    t.data = ptr; t.dtype = dt; t.rank = 1;
    t.shape[0] = n; t.stride[0] = 1;
    return t;
}
RadTensor make_2d(void* ptr, uint32_t dt, int64_t r, int64_t c) {
    RadTensor t {};
    t.data = ptr; t.dtype = dt; t.rank = 2;
    t.shape[0] = r; t.shape[1] = c;
    t.stride[0] = c; t.stride[1] = 1;
    return t;
}
RadTensor make_3d(void* ptr, uint32_t dt, int64_t d0, int64_t d1, int64_t d2) {
    RadTensor t {};
    t.data = ptr; t.dtype = dt; t.rank = 3;
    t.shape[0] = d0; t.shape[1] = d1; t.shape[2] = d2;
    t.stride[0] = d1 * d2; t.stride[1] = d2; t.stride[2] = 1;
    return t;
}
RadTensor make_4d(void* ptr, uint32_t dt, int64_t d0, int64_t d1, int64_t d2, int64_t d3) {
    RadTensor t {};
    t.data = ptr; t.dtype = dt; t.rank = 4;
    t.shape[0] = d0; t.shape[1] = d1; t.shape[2] = d2; t.shape[3] = d3;
    t.stride[0] = d1 * d2 * d3; t.stride[1] = d2 * d3; t.stride[2] = d3; t.stride[3] = 1;
    return t;
}
RadTensor make_absent() {
    RadTensor t {};
    t.dtype = RAD_DT_INVALID;
    return t;
}

/* Exact host mirrors of bw_attn.cu's BF16/E4M3/I8 bit conversions & MMA m16n8k16 instruction. */
inline uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    return u;
}
inline float bits_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}
inline uint16_t sim_e4m3_to_bf16(uint8_t b) {
    const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 8;
    const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0xfu;
    const uint32_t m = static_cast<uint32_t>(b) & 0x7u;
    if (e == 0u) return static_cast<uint16_t>(s | (f32_bits(static_cast<float>(m) * 0.001953125f) >> 16));
    if (e == 0xfu && m == 0x7u) return static_cast<uint16_t>(s | 0x7fc0u);
    return static_cast<uint16_t>(s | ((e + 120u) << 7) | (m << 4));
}
inline uint16_t sim_i8_to_bf16(int8_t v) {
    return static_cast<uint16_t>(f32_bits(static_cast<float>(v)) >> 16);
}
inline uint32_t sim_pack_bf16x2(float lo, float hi) {
    return static_cast<uint32_t>(rad_f32_to_bf16(lo)) |
           (static_cast<uint32_t>(rad_f32_to_bf16(hi)) << 16);
}
inline float sim_nan_fmaxf(float a, float b) {
    return (std::isnan(a) || std::isnan(b)) ? std::numeric_limits<float>::quiet_NaN() : std::fmax(a, b);
}

/* Exact warp-level emulator of PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
 * Reconstructs A[16][16] and BT[8][16] from the 32 lanes' register fragments using the PTX ISA
 * fragment mapping and accumulates D[16][8] += A @ BT^T back into each lane's d[0..3]. */
void sim_warp_mma_m16n8k16_bf16(
    float d[32][4], const uint32_t a[32][4], const uint32_t b[32][2]) {
    float A[16][16] = {};
    float BT[8][16] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int grp = lane >> 2;
        const int tg  = lane & 3;
        auto unp = [](uint32_t w, float& lo, float& hi) {
            lo = rad_bf16_to_f32(static_cast<uint16_t>(w & 0xffffu));
            hi = rad_bf16_to_f32(static_cast<uint16_t>(w >> 16));
        };
        unp(a[lane][0], A[grp][2 * tg],         A[grp][2 * tg + 1]);
        unp(a[lane][1], A[grp + 8][2 * tg],     A[grp + 8][2 * tg + 1]);
        unp(a[lane][2], A[grp][2 * tg + 8],     A[grp][2 * tg + 9]);
        unp(a[lane][3], A[grp + 8][2 * tg + 8], A[grp + 8][2 * tg + 9]);
        unp(b[lane][0], BT[grp][2 * tg],        BT[grp][2 * tg + 1]);
        unp(b[lane][1], BT[grp][2 * tg + 8],    BT[grp][2 * tg + 9]);
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int grp = lane >> 2;
        const int tg  = lane & 3;
        const int rs[2] = { grp, grp + 8 };
        const int cs[2] = { 2 * tg, 2 * tg + 1 };
        for (int ri = 0; ri < 2; ++ri) {
            for (int ci = 0; ci < 2; ++ci) {
                float sum = d[lane][ri * 2 + ci];
                for (int k = 0; k < 16; ++k) sum += A[rs[ri]][k] * BT[cs[ci]][k];
                d[lane][ri * 2 + ci] = sum;
            }
        }
    }
}

/* Exact lane-level host simulation of `bw_attn_paged_tc_kernel<HD_PAD, BS16>`. */
struct TcSimInput {
    int64_t rows, n_seq, q_heads, kv_heads, gqa, head_dim, block_size, max_blocks, kv_blocks;
    int     causal;
    int64_t window;
    float   scale;
    uint32_t kv_dt;
    const uint16_t* q_bf16;
    const void*     kv;
    const int32_t*  bt;
    const int32_t*  seqused;
    const float*    k_descale; /* optional [n_seq * kv_heads] */
    const float*    v_descale; /* optional [n_seq * kv_heads] */
    const int32_t*  cu_seqlens;/* optional [n_seq + 1] */
    const int32_t*  tpar;      /* optional [rows] */
    const float*    sinks;     /* optional [q_heads] */
    uint16_t*       out_bf16;
};

struct HostQueryBounds {
    int64_t  seq, k_lo, k_hi, base;
    uint64_t tmask;
    int      tree, valid;
};

HostQueryBounds host_query_bounds(int64_t row, const TcSimInput& in) {
    HostQueryBounds qb {};
    int64_t seq = 0, q_start = 0, q_len_s = in.cu_seqlens ? 0 : (in.rows / in.n_seq);
    if (in.cu_seqlens) {
        if (row < in.cu_seqlens[0] || row >= in.cu_seqlens[in.n_seq]) return qb;
        int64_t lo = 0, hi = in.n_seq;
        while (lo + 1 < hi) {
            int64_t mid = (lo + hi) >> 1;
            if (in.cu_seqlens[mid] <= row) lo = mid;
            else                           hi = mid;
        }
        seq     = lo;
        q_start = in.cu_seqlens[lo];
        q_len_s = in.cu_seqlens[lo + 1] - q_start;
        if (q_len_s <= 0) return qb;
    } else {
        seq     = row / q_len_s;
        q_start = seq * q_len_s;
    }
    const int64_t qi      = row - q_start;
    const int64_t ctx_len = in.seqused[seq];
    const int64_t max_ctx = in.max_blocks * in.block_size;
    const int64_t base    = ctx_len - q_len_s;
    const int64_t q_pos   = base + qi;

    int tree = 0;
    uint64_t tmask = 0;
    int64_t tdep = 0;
    if (in.tpar) {
        const int64_t first = row - qi;
        int64_t pj = in.tpar[row];
        if (pj != -2 && qi >= 0 && qi < 64) {
            tree  = 1;
            tmask = 1ull << qi;
            for (int64_t at = qi; pj >= 0 && pj < at; ) {
                tmask |= 1ull << pj;
                ++tdep;
                at = pj;
                pj = in.tpar[first + pj];
            }
        }
    }
    const int64_t wpos = tree ? (base + tdep) : q_pos;
    int64_t k_lo = 0;
    int64_t k_hi = in.causal ? (q_pos + 1) : ctx_len;
    if (k_hi > ctx_len) k_hi = ctx_len;
    if (in.window > 0) {
        const int64_t w_lo = wpos - in.window + 1;
        if (w_lo > k_lo) k_lo = w_lo;
        if (!in.causal) {
            const int64_t w_hi = wpos + in.window;
            if (w_hi < k_hi) k_hi = w_hi;
        }
    }
    if (k_lo < 0)       k_lo = 0;
    if (k_hi < 0)       k_hi = 0;
    if (k_hi > max_ctx) k_hi = max_ctx;
    if (k_lo > k_hi)    k_lo = k_hi;

    qb.seq   = seq;
    qb.k_lo  = (ctx_len > 0) ? k_lo : 0;
    qb.k_hi  = (ctx_len > 0) ? k_hi : 0;
    qb.base  = base;
    qb.tmask = tmask;
    qb.tree  = tree;
    qb.valid = 1;
    return qb;
}

void run_tc_sim(const TcSimInput& in) {
    constexpr int BM = bw_attn::kTcBlockM;
    constexpr int BN = bw_attn::kTcBlockN;
    const int HD_PAD  = bw_attn::tc_hd_bucket(in.head_dim);
    const int K_TILES = HD_PAD / 16;
    const int D_BLKS  = HD_PAD / 8;
    const int SK_HSTRIDE = HD_PAD + 8;
    const int SV_HSTRIDE = BN + 8;

    const int64_t kv_row_el = (in.kv_dt == RAD_I8) ? (2 * in.head_dim + 4) : (2 * in.head_dim);
    const int64_t kv_so = kv_row_el;
    const int64_t kv_sh = in.block_size * kv_so;
    const int64_t kv_sb = in.kv_heads * kv_sh;

    const int64_t fixed_q_len = in.cu_seqlens ? 0 : (in.rows / in.n_seq);
    int64_t n_blocks = 0;
    if (!in.cu_seqlens) {
        const int64_t items_per_seq = fixed_q_len * in.gqa;
        const int64_t tiles_per_seq = (items_per_seq + BM - 1) / BM;
        n_blocks = in.n_seq * in.kv_heads * tiles_per_seq;
    } else {
        const int64_t total_items = in.rows * in.gqa;
        const int64_t n_tiles     = (total_items + BM - 1) / BM;
        n_blocks = n_tiles * in.kv_heads;
    }

    for (int64_t blk = 0; blk < n_blocks; ++blk) {
        int64_t kvh = 0, item_base = 0, item_limit = 0, row_base = 0;
        if (!in.cu_seqlens) {
            const int64_t items_per_seq = fixed_q_len * in.gqa;
            const int64_t tiles_per_seq = (items_per_seq + BM - 1) / BM;
            const int64_t tile_in_seq   = blk % tiles_per_seq;
            const int64_t rem           = blk / tiles_per_seq;
            kvh                         = rem % in.kv_heads;
            const int64_t seq_fixed     = rem / in.kv_heads;
            item_base  = tile_in_seq * BM;
            item_limit = items_per_seq;
            row_base   = seq_fixed * fixed_q_len;
        } else {
            const int64_t total_items = in.rows * in.gqa;
            const int64_t n_tiles     = (total_items + BM - 1) / BM;
            const int64_t tile_idx    = blk % n_tiles;
            kvh                       = blk / n_tiles;
            item_base  = tile_idx * BM;
            item_limit = total_items;
            row_base   = 0;
        }

        int64_t s_row[BM] {}, s_qh[BM] {}, s_seq[BM] {}, s_klo[BM] {}, s_khi[BM] {}, s_base[BM] {};
        uint64_t s_tmask[BM] {};
        int s_tree[BM] {}, s_valid_q[BM] {};
        for (int m = 0; m < BM; ++m) {
            const int64_t q_item = item_base + m;
            if (q_item < item_limit) {
                const int64_t row = row_base + (q_item / in.gqa);
                const int64_t qh  = kvh * in.gqa + (q_item % in.gqa);
                const HostQueryBounds qb = host_query_bounds(row, in);
                s_row[m] = row; s_qh[m] = qh; s_seq[m] = qb.seq;
                s_klo[m] = qb.k_lo; s_khi[m] = qb.k_hi; s_base[m] = qb.base;
                s_tmask[m] = qb.tmask; s_tree[m] = qb.tree; s_valid_q[m] = qb.valid;
            } else {
                s_seq[m] = -1; s_valid_q[m] = 0;
            }
        }
        std::vector<int64_t> seq_list;
        for (int m = 0; m < BM; ++m) {
            if (!s_valid_q[m]) continue;
            if (std::find(seq_list.begin(), seq_list.end(), s_seq[m]) == seq_list.end())
                seq_list.push_back(s_seq[m]);
        }
        if (seq_list.empty()) continue;

        /* Per-warp register state (4 warps x 32 lanes). */
        std::vector<std::vector<uint32_t>> q_frag(4, std::vector<uint32_t>(static_cast<size_t>(K_TILES) * 32 * 4, 0u));
        std::vector<std::vector<float>>    o_acc(4, std::vector<float>(static_cast<size_t>(D_BLKS) * 32 * 4, 0.0f));
        float m_max0[4][32], l_sum0[4][32], m_max1[4][32], l_sum1[4][32];
        for (int w = 0; w < 4; ++w) {
            for (int l = 0; l < 32; ++l) {
                m_max0[w][l] = -INFINITY; l_sum0[w][l] = 0.0f;
                m_max1[w][l] = -INFINITY; l_sum1[w][l] = 0.0f;
                const int grp = l >> 2, tg = l & 3;
                const int r0 = w * 16 + grp, r1 = w * 16 + grp + 8;
                auto ld_qp = [&](int r_idx, int d0) -> uint32_t {
                    if (!s_valid_q[r_idx] || d0 >= in.head_dim) return 0u;
                    const int64_t qb = (s_row[r_idx] * in.q_heads + s_qh[r_idx]) * in.head_dim;
                    const uint32_t lo = in.q_bf16[qb + d0];
                    const uint32_t hi = (d0 + 1 < in.head_dim) ? in.q_bf16[qb + d0 + 1] : 0u;
                    return lo | (hi << 16);
                };
                for (int kt = 0; kt < K_TILES; ++kt) {
                    const size_t base_q = (static_cast<size_t>(kt) * 32 + l) * 4;
                    const int d_lo = kt * 16 + tg * 2;
                    q_frag[w][base_q + 0] = ld_qp(r0, d_lo);
                    q_frag[w][base_q + 1] = ld_qp(r1, d_lo);
                    q_frag[w][base_q + 2] = ld_qp(r0, d_lo + 8);
                    q_frag[w][base_q + 3] = ld_qp(r1, d_lo + 8);
                }
            }
        }

        auto pack_pair = [](const uint16_t* p) -> uint32_t {
            return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
        };
        std::vector<uint16_t> sK(static_cast<size_t>(BN * SK_HSTRIDE), 0u);
        std::vector<uint16_t> sV_T(static_cast<size_t>(HD_PAD * SV_HSTRIDE), 0u);
        float s_ksc[BN], s_vsc[BN];
        int s_valid_k[BN];

        for (int64_t cur_seq : seq_list) {
            int64_t tile_klo = INT64_MAX, tile_khi = 0;
            for (int m = 0; m < BM; ++m) {
                if (s_valid_q[m] && s_seq[m] == cur_seq && s_klo[m] < s_khi[m]) {
                    tile_klo = std::min(tile_klo, s_klo[m]);
                    tile_khi = std::max(tile_khi, s_khi[m]);
                }
            }
            if (tile_klo == INT64_MAX || tile_klo >= tile_khi) continue;
            const float kd = (in.kv_dt != RAD_I8 && in.k_descale)
                           ? in.k_descale[cur_seq * in.kv_heads + kvh] : 1.0f;
            const float eff_scale = in.scale * kd;
            const int32_t* bt_row = in.bt + cur_seq * in.max_blocks;

            for (int64_t k_tile = tile_klo; k_tile < tile_khi; k_tile += BN) {
                std::fill(sK.begin(), sK.end(), 0u);
                std::fill(sV_T.begin(), sV_T.end(), 0u);
                bool tile_v_nonfinite = false;
                for (int n = 0; n < BN; ++n) {
                    const int64_t k_pos = k_tile + n;
                    int32_t phys_blk = -1;
                    int64_t blk_off = 0;
                    if (k_pos < tile_khi) {
                        const int64_t blk_idx = k_pos / in.block_size;
                        blk_off = k_pos % in.block_size;
                        if (blk_idx >= 0 && blk_idx < in.max_blocks) phys_blk = bt_row[blk_idx];
                    }
                    const bool k_ok = (phys_blk >= 0 && phys_blk < in.kv_blocks);
                    s_valid_k[n] = k_ok ? 1 : 0;
                    if (!k_ok) { s_ksc[n] = 1.0f; s_vsc[n] = 0.0f; continue; }
                    const int64_t kv_row = static_cast<int64_t>(phys_blk) * kv_sb + kvh * kv_sh + blk_off * kv_so;
                    if (in.kv_dt == RAD_BF16) {
                        s_ksc[n] = 1.0f; s_vsc[n] = 1.0f;
                        const uint16_t* p16 = static_cast<const uint16_t*>(in.kv) + kv_row;
                        for (int d = 0; d < in.head_dim; ++d) {
                            const uint16_t vv_b = p16[in.head_dim + d];
                            if ((vv_b & 0x7f80u) == 0x7f80u) tile_v_nonfinite = true;
                            sK[static_cast<size_t>(n * SK_HSTRIDE + d)] = p16[d];
                            sV_T[static_cast<size_t>(d * SV_HSTRIDE + n)] = vv_b;
                        }
                    } else if (in.kv_dt == RAD_F8E4M3) {
                        s_ksc[n] = 1.0f; s_vsc[n] = 1.0f;
                        const uint8_t* p8 = static_cast<const uint8_t*>(in.kv) + kv_row;
                        for (int d = 0; d < in.head_dim; ++d) {
                            const uint16_t vv_b = sim_e4m3_to_bf16(p8[in.head_dim + d]);
                            if ((vv_b & 0x7f80u) == 0x7f80u) tile_v_nonfinite = true;
                            sK[static_cast<size_t>(n * SK_HSTRIDE + d)] = sim_e4m3_to_bf16(p8[d]);
                            sV_T[static_cast<size_t>(d * SV_HSTRIDE + n)] = vv_b;
                        }
                    } else { /* RAD_I8 */
                        const uint8_t* rp = static_cast<const uint8_t*>(in.kv) + kv_row;
                        uint16_t khs = static_cast<uint16_t>(rp[2 * in.head_dim]) |
                                       (static_cast<uint16_t>(rp[2 * in.head_dim + 1]) << 8);
                        uint16_t vhs = static_cast<uint16_t>(rp[2 * in.head_dim + 2]) |
                                       (static_cast<uint16_t>(rp[2 * in.head_dim + 3]) << 8);
                        s_ksc[n] = rad_f16_to_f32(khs);
                        s_vsc[n] = rad_f16_to_f32(vhs);
                        if (!std::isfinite(s_vsc[n])) tile_v_nonfinite = true;
                        const int8_t* kp = reinterpret_cast<const int8_t*>(rp);
                        const int8_t* vp = kp + in.head_dim;
                        for (int d = 0; d < in.head_dim; ++d) {
                            sK[static_cast<size_t>(n * SK_HSTRIDE + d)] = sim_i8_to_bf16(kp[d]);
                            sV_T[static_cast<size_t>(d * SV_HSTRIDE + n)] = sim_i8_to_bf16(vp[d]);
                        }
                    }
                }

                for (int w = 0; w < 4; ++w) {
                    bool r0_act[32], r1_act[32], warp_act = false;
                    for (int l = 0; l < 32; ++l) {
                        const int grp = l >> 2;
                        const int r0 = w * 16 + grp, r1 = w * 16 + grp + 8;
                        r0_act[l] = s_valid_q[r0] && s_seq[r0] == cur_seq;
                        r1_act[l] = s_valid_q[r1] && s_seq[r1] == cur_seq;
                        if (r0_act[l] || r1_act[l]) warp_act = true;
                    }
                    if (!warp_act) continue;

                    float s_acc[4][32][4] = {};
                    for (int kt = 0; kt < K_TILES; ++kt) {
                        uint32_t af[32][4];
                        for (int l = 0; l < 32; ++l) {
                            const size_t base_q = (static_cast<size_t>(kt) * 32 + l) * 4;
                            for (int j = 0; j < 4; ++j) af[l][j] = q_frag[w][base_q + j];
                        }
                        for (int nt = 0; nt < 4; ++nt) {
                            uint32_t bf[32][2];
                            for (int l = 0; l < 32; ++l) {
                                const int grp = l >> 2, tg = l & 3;
                                bf[l][0] = pack_pair(&sK[static_cast<size_t>((nt * 8 + grp) * SK_HSTRIDE + kt * 16 + tg * 2)]);
                                bf[l][1] = pack_pair(&sK[static_cast<size_t>((nt * 8 + grp) * SK_HSTRIDE + kt * 16 + tg * 2 + 8)]);
                            }
                            sim_warp_mma_m16n8k16_bf16(s_acc[nt], af, bf);
                        }
                    }

                    float m_t0[32], m_t1[32];
                    for (int l = 0; l < 32; ++l) {
                        const int grp = l >> 2, tg = l & 3;
                        const int r0 = w * 16 + grp, r1 = w * 16 + grp + 8;
                        m_t0[l] = -INFINITY; m_t1[l] = -INFINITY;
                        for (int nt = 0; nt < 4; ++nt) {
                            for (int c = 0; c < 2; ++c) {
                                const int col = nt * 8 + tg * 2 + c;
                                const int64_t k_pos = k_tile + col;
                                const bool k_ok = (s_valid_k[col] != 0);
                                const float sc_k = eff_scale * s_ksc[col];
                                const bool vis0 = r0_act[l] && k_ok &&
                                    bw_attn::key_visible(k_pos, s_klo[r0], s_khi[r0], s_tree[r0], s_base[r0], s_tmask[r0]);
                                const float sv0 = vis0 ? (s_acc[nt][l][c] * sc_k) : -INFINITY;
                                s_acc[nt][l][c] = sv0;
                                if (vis0 && sv0 != -INFINITY) m_t0[l] = sim_nan_fmaxf(m_t0[l], sv0);

                                const bool vis1 = r1_act[l] && k_ok &&
                                    bw_attn::key_visible(k_pos, s_klo[r1], s_khi[r1], s_tree[r1], s_base[r1], s_tmask[r1]);
                                const float sv1 = vis1 ? (s_acc[nt][l][2 + c] * sc_k) : -INFINITY;
                                s_acc[nt][l][2 + c] = sv1;
                                if (vis1 && sv1 != -INFINITY) m_t1[l] = sim_nan_fmaxf(m_t1[l], sv1);
                            }
                        }
                    }
                    /* 4-lane xor-1 then xor-2 max reduction matching GPU shuffle. */
                    for (int off : { 1, 2 }) {
                        float n0[32], n1[32];
                        for (int l = 0; l < 32; ++l) {
                            n0[l] = sim_nan_fmaxf(m_t0[l], m_t0[l ^ off]);
                            n1[l] = sim_nan_fmaxf(m_t1[l], m_t1[l ^ off]);
                        }
                        std::memcpy(m_t0, n0, sizeof m_t0);
                        std::memcpy(m_t1, n1, sizeof m_t1);
                    }

                    bool upd0[32], upd1[32];
                    bool all_both_upd = true, any_upd = false;
                    float p_v[4][32][4] = {};
                    float l_t0[32] = {}, l_t1[32] = {};
                    float alpha0_v[32] = {}, alpha1_v[32] = {};
                    float mnew0_v[32] = {}, mnew1_v[32] = {};

                    for (int l = 0; l < 32; ++l) {
                        const int tg = l & 3;
                        upd0[l] = r0_act[l] && (m_t0[l] != -INFINITY || std::isnan(m_t0[l]));
                        upd1[l] = r1_act[l] && (m_t1[l] != -INFINITY || std::isnan(m_t1[l]));
                        if (!(upd0[l] && upd1[l])) all_both_upd = false;
                        if (upd0[l] || upd1[l])    any_upd = true;
                        if (upd0[l]) {
                            mnew0_v[l]  = sim_nan_fmaxf(m_max0[w][l], m_t0[l]);
                            alpha0_v[l] = (m_max0[w][l] == -INFINITY) ? 0.0f : std::exp(m_max0[w][l] - mnew0_v[l]);
                            for (int db = 0; db < D_BLKS; ++db) {
                                o_acc[w][(db * 32 + l) * 4 + 0] *= alpha0_v[l];
                                o_acc[w][(db * 32 + l) * 4 + 1] *= alpha0_v[l];
                            }
                            for (int nt = 0; nt < 4; ++nt) {
                                for (int c = 0; c < 2; ++c) {
                                    const float sv = s_acc[nt][l][c];
                                    if (sv != -INFINITY || std::isnan(sv)) {
                                        const float pv = std::isnan(mnew0_v[l]) ? std::numeric_limits<float>::quiet_NaN()
                                                                                : std::exp(sv - mnew0_v[l]);
                                        l_t0[l] += pv;
                                        p_v[nt][l][c] = pv * s_vsc[nt * 8 + tg * 2 + c];
                                    }
                                }
                            }
                        }
                        if (upd1[l]) {
                            mnew1_v[l]  = sim_nan_fmaxf(m_max1[w][l], m_t1[l]);
                            alpha1_v[l] = (m_max1[w][l] == -INFINITY) ? 0.0f : std::exp(m_max1[w][l] - mnew1_v[l]);
                            for (int db = 0; db < D_BLKS; ++db) {
                                o_acc[w][(db * 32 + l) * 4 + 2] *= alpha1_v[l];
                                o_acc[w][(db * 32 + l) * 4 + 3] *= alpha1_v[l];
                            }
                            for (int nt = 0; nt < 4; ++nt) {
                                for (int c = 0; c < 2; ++c) {
                                    const float sv = s_acc[nt][l][2 + c];
                                    if (sv != -INFINITY || std::isnan(sv)) {
                                        const float pv = std::isnan(mnew1_v[l]) ? std::numeric_limits<float>::quiet_NaN()
                                                                                : std::exp(sv - mnew1_v[l]);
                                        l_t1[l] += pv;
                                        p_v[nt][l][2 + c] = pv * s_vsc[nt * 8 + tg * 2 + c];
                                    }
                                }
                            }
                        }
                    }
                    for (int off : { 1, 2 }) {
                        float n0[32], n1[32];
                        for (int l = 0; l < 32; ++l) {
                            n0[l] = l_t0[l] + l_t0[l ^ off];
                            n1[l] = l_t1[l] + l_t1[l ^ off];
                        }
                        std::memcpy(l_t0, n0, sizeof l_t0);
                        std::memcpy(l_t1, n1, sizeof l_t1);
                    }
                    for (int l = 0; l < 32; ++l) {
                        if (upd0[l]) { l_sum0[w][l] = l_sum0[w][l] * alpha0_v[l] + l_t0[l]; m_max0[w][l] = mnew0_v[l]; }
                        if (upd1[l]) { l_sum1[w][l] = l_sum1[w][l] * alpha1_v[l] + l_t1[l]; m_max1[w][l] = mnew1_v[l]; }
                    }

                    if (any_upd) {
                        if (!tile_v_nonfinite) {
                            for (int ks = 0; ks < 2; ++ks) {
                                uint32_t pa[32][4];
                                for (int l = 0; l < 32; ++l) {
                                    pa[l][0] = sim_pack_bf16x2(p_v[ks * 2 + 0][l][0], p_v[ks * 2 + 0][l][1]);
                                    pa[l][1] = sim_pack_bf16x2(p_v[ks * 2 + 0][l][2], p_v[ks * 2 + 0][l][3]);
                                    pa[l][2] = sim_pack_bf16x2(p_v[ks * 2 + 1][l][0], p_v[ks * 2 + 1][l][1]);
                                    pa[l][3] = sim_pack_bf16x2(p_v[ks * 2 + 1][l][2], p_v[ks * 2 + 1][l][3]);
                                }
                                for (int db = 0; db < D_BLKS; ++db) {
                                    uint32_t vb[32][2];
                                    for (int l = 0; l < 32; ++l) {
                                        const int grp = l >> 2, tg = l & 3;
                                        vb[l][0] = pack_pair(&sV_T[static_cast<size_t>((db * 8 + grp) * SV_HSTRIDE + ks * 16 + tg * 2)]);
                                        vb[l][1] = pack_pair(&sV_T[static_cast<size_t>((db * 8 + grp) * SV_HSTRIDE + ks * 16 + tg * 2 + 8)]);
                                    }
                                    float d_tmp[32][4] = {};
                                    if (all_both_upd) {
                                        for (int l = 0; l < 32; ++l)
                                            for (int j = 0; j < 4; ++j)
                                                d_tmp[l][j] = o_acc[w][(db * 32 + l) * 4 + j];
                                        sim_warp_mma_m16n8k16_bf16(d_tmp, pa, vb);
                                        for (int l = 0; l < 32; ++l)
                                            for (int j = 0; j < 4; ++j)
                                                o_acc[w][(db * 32 + l) * 4 + j] = d_tmp[l][j];
                                    } else {
                                        sim_warp_mma_m16n8k16_bf16(d_tmp, pa, vb);
                                        for (int l = 0; l < 32; ++l) {
                                            if (upd0[l]) {
                                                o_acc[w][(db * 32 + l) * 4 + 0] += d_tmp[l][0];
                                                o_acc[w][(db * 32 + l) * 4 + 1] += d_tmp[l][1];
                                            }
                                            if (upd1[l]) {
                                                o_acc[w][(db * 32 + l) * 4 + 2] += d_tmp[l][2];
                                                o_acc[w][(db * 32 + l) * 4 + 3] += d_tmp[l][3];
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            for (int l = 0; l < 32; ++l) {
                                const int grp = l >> 2, tg = l & 3;
                                const int quad_base = grp * 4;
                                for (int nt = 0; nt < 4; ++nt) {
                                    for (int src_tg = 0; src_tg < 4; ++src_tg) {
                                        const int src_l = quad_base + src_tg;
                                        for (int c = 0; c < 2; ++c) {
                                            const int col = nt * 8 + src_tg * 2 + c;
                                            const float pv0 = p_v[nt][src_l][c];
                                            const float sv0 = s_acc[nt][src_l][c];
                                            const float pv1 = p_v[nt][src_l][2 + c];
                                            const float sv1 = s_acc[nt][src_l][2 + c];
                                            const bool act0 = upd0[l] && (sv0 != -INFINITY || std::isnan(sv0));
                                            const bool act1 = upd1[l] && (sv1 != -INFINITY || std::isnan(sv1));
                                            if (act0 || act1) {
                                                for (int db = 0; db < D_BLKS; ++db) {
                                                    const int d0 = db * 8 + tg * 2;
                                                    const int d1 = d0 + 1;
                                                    const float v0 = rad_bf16_to_f32(sV_T[static_cast<size_t>(d0 * SV_HSTRIDE + col)]);
                                                    const float v1 = rad_bf16_to_f32(sV_T[static_cast<size_t>(d1 * SV_HSTRIDE + col)]);
                                                    if (act0) {
                                                        o_acc[w][(db * 32 + l) * 4 + 0] += pv0 * v0;
                                                        o_acc[w][(db * 32 + l) * 4 + 1] += pv0 * v1;
                                                    }
                                                    if (act1) {
                                                        o_acc[w][(db * 32 + l) * 4 + 2] += pv1 * v0;
                                                        o_acc[w][(db * 32 + l) * 4 + 3] += pv1 * v1;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        /* Epilogue */
        for (int w = 0; w < 4; ++w) {
            for (int l = 0; l < 32; ++l) {
                const int grp = l >> 2, tg = l & 3;
                for (int half = 0; half < 2; ++half) {
                    const int r_idx = w * 16 + grp + half * 8;
                    if (!s_valid_q[r_idx]) continue;
                    float m_max = (half == 0) ? m_max0[w][l] : m_max1[w][l];
                    float l_sum = (half == 0) ? l_sum0[w][l] : l_sum1[w][l];
                    const int64_t row = s_row[r_idx], qh = s_qh[r_idx], seq = s_seq[r_idx];
                    const bool has_keys = (l_sum > 0.0f) || std::isnan(m_max) || std::isnan(l_sum);
                    if (in.sinks && has_keys) {
                        const float sk = in.sinks[qh];
                        if (std::isnan(sk)) {
                            m_max = std::numeric_limits<float>::quiet_NaN();
                            l_sum = std::numeric_limits<float>::quiet_NaN();
                        } else if (sk > -INFINITY) {
                            const float m_new = std::isnan(m_max) ? std::numeric_limits<float>::quiet_NaN()
                                                                  : std::fmax(m_max, sk);
                            const float alpha = (m_max == -INFINITY) ? 0.0f : std::exp(m_max - m_new);
                            l_sum = l_sum * alpha + std::exp(sk - m_new);
                            m_max = m_new;
                            for (int db = 0; db < D_BLKS; ++db) {
                                o_acc[w][(db * 32 + l) * 4 + half * 2 + 0] *= alpha;
                                o_acc[w][(db * 32 + l) * 4 + half * 2 + 1] *= alpha;
                            }
                        }
                    }
                    const float vd = (in.kv_dt != RAD_I8 && in.v_descale)
                                   ? in.v_descale[seq * in.kv_heads + kvh] : 1.0f;
                    const bool bad = std::isnan(m_max) || std::isnan(l_sum);
                    const float inv_l = bad ? std::numeric_limits<float>::quiet_NaN()
                                            : ((l_sum > 0.0f) ? (vd / l_sum) : 0.0f);
                    const int64_t ob = (row * in.q_heads + qh) * in.head_dim;
                    for (int db = 0; db < D_BLKS; ++db) {
                        const int d0 = db * 8 + tg * 2;
                        const float v0 = o_acc[w][(db * 32 + l) * 4 + half * 2 + 0];
                        const float v1 = o_acc[w][(db * 32 + l) * 4 + half * 2 + 1];
                        if (d0 < in.head_dim)
                            in.out_bf16[ob + d0] = rad_f32_to_bf16(bad ? std::numeric_limits<float>::quiet_NaN() : v0 * inv_l);
                        if (d0 + 1 < in.head_dim)
                            in.out_bf16[ob + d0 + 1] = rad_f32_to_bf16(bad ? std::numeric_limits<float>::quiet_NaN() : v1 * inv_l);
                    }
                }
            }
        }
    }
}

double max_abs_diff_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size()) return 1e9;
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = rad_bf16_to_f32(a[i]);
        const float fb = rad_bf16_to_f32(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) return 1e9;
        mx = std::max(mx, static_cast<double>(std::fabs(fa - fb)));
    }
    return mx;
}

}  /* namespace */

TEST(routing_and_static_split_kv_envelope) {
    /* Single-token decode (q_len == 1, even at gqa == 16) and low-batch decode (q_len * gqa < 16)
     * stay on warp / GQA / Split-KV FlashDecoding path (avoids BM=64 batch-decode serialization). */
    CHECK(!bw_attn::use_tensor_core_path(1, 1, 128, RAD_BF16, RAD_BF16));
    CHECK(!bw_attn::use_tensor_core_path(1, 8, 128, RAD_BF16, RAD_BF16));
    CHECK(!bw_attn::use_tensor_core_path(3, 4, 128, RAD_BF16, RAD_I8));
    CHECK(!bw_attn::use_tensor_core_path(1, 15, 128, RAD_BF16, RAD_F8E4M3));
    CHECK(!bw_attn::use_tensor_core_path(1, 16, 128, RAD_BF16, RAD_BF16));
    CHECK(!bw_attn::use_tensor_core_path(1, 16, 512, RAD_BF16, RAD_I6R));

    /* Prefill / verify / multi-token high-GQA (q_len >= 2 && q_len * gqa >= 16) routes to TC. */
    CHECK(bw_attn::use_tensor_core_path(2, 16, 128, RAD_BF16, RAD_BF16));
    CHECK(bw_attn::use_tensor_core_path(2, 16, 512, RAD_BF16, RAD_I6R));
    CHECK(bw_attn::use_tensor_core_path(4, 4, 128, RAD_BF16, RAD_I8));
    CHECK(bw_attn::use_tensor_core_path(16, 1, 64, RAD_BF16, RAD_F8E4M3));
    CHECK(bw_attn::use_tensor_core_path(512, 8, 256, RAD_BF16, RAD_BF16));

    /* F32/F16 queries, F32 KV, or head_dim > 512 keep exact warp/Split-KV path;
     * HD == 512 and rotated i4r/i6r (HD in {64,128,256,512}) route to Tensor-Core FA2 / tc512. */
    CHECK(!bw_attn::use_tensor_core_path(64, 4, 128, RAD_F32, RAD_BF16));
    CHECK(!bw_attn::use_tensor_core_path(64, 4, 128, RAD_F16, RAD_F16));
    CHECK(bw_attn::use_tensor_core_path(64, 4, 512, RAD_BF16, RAD_BF16));
    CHECK(!bw_attn::use_tensor_core_path(64, 4, 768, RAD_BF16, RAD_BF16));
    CHECK(!bw_attn::use_tensor_core_path(64, 4, 128, RAD_BF16, RAD_F32));
    CHECK(bw_attn::use_tensor_core_path(16, 4, 64, RAD_BF16, RAD_I4R));
    CHECK(bw_attn::use_tensor_core_path(16, 4, 128, RAD_BF16, RAD_I6R));
    CHECK(bw_attn::use_tensor_core_path(16, 4, 256, RAD_BF16, RAD_I4R));
    CHECK(bw_attn::use_tensor_core_path(16, 4, 512, RAD_BF16, RAD_I6R));
    CHECK(!bw_attn::use_tensor_core_path(16, 4, 32, RAD_BF16, RAD_I4R));
    CHECK(!bw_attn::use_tensor_core_path(16, 4, 96, RAD_BF16, RAD_I6R));
#ifdef RAD_OMNI_ONLY
    CHECK(!bw_attn::use_tensor_core_path(1, 16, 128, RAD_BF16, RAD_I6_4R));
    CHECK(!bw_attn::use_tensor_core_path(1, 16, 512, RAD_BF16, RAD_I6_4R));
    CHECK(bw_attn::use_tensor_core_path(2, 16, 128, RAD_BF16, RAD_I6_4R));
    CHECK(bw_attn::use_tensor_core_path(2, 16, 512, RAD_BF16, RAD_I6_4R));
    CHECK(bw_attn::use_tensor_core_path(16, 4, 64, RAD_BF16, RAD_I6_4R));
    CHECK(bw_attn::use_tensor_core_path(16, 4, 128, RAD_BF16, RAD_I6_4R));
    CHECK(bw_attn::use_tensor_core_path(16, 4, 256, RAD_BF16, RAD_I6_4R));
    CHECK(bw_attn::use_tensor_core_path(16, 4, 512, RAD_BF16, RAD_I6_4R));
    CHECK(!bw_attn::use_tensor_core_path(16, 4, 32, RAD_BF16, RAD_I6_4R));
    CHECK(!bw_attn::use_tensor_core_path(16, 4, 96, RAD_BF16, RAD_I6_4R));
#endif

    /* Effective q_len for uniform vs ragged batches. */
    CHECK_EQ(bw_attn::effective_q_len(8, 8, false), 1);
    CHECK_EQ(bw_attn::effective_q_len(8, 8, true), 1);
    CHECK_EQ(bw_attn::effective_q_len(520, 9, true), 58);

    /* Static declare-time split-KV envelope is deterministic and bounded. */
    const auto env = bw_attn::compute_split_kv_envelope(4, 1, 32, 128, 8192);
    CHECK(env.max_splits >= 24 && env.max_splits <= bw_attn::kMaxKvSplits);
    CHECK(env.scratch_bytes > 0 && (env.scratch_bytes % 256) == 0);
    /* choose_launch_splits returns 1 when tc_active=true; decode uses static splits bounded by
     * envelope and scales up for high-GQA low-kv_heads models (e.g. Muse gqa=16, kv_heads=2). */
    CHECK_EQ(bw_attn::choose_launch_splits(4, 32, 8192, 128, env.scratch_bytes, true), 1);
    const int sp = bw_attn::choose_launch_splits(4, 32, 8192, 128, env.scratch_bytes, false);
    CHECK(sp >= 2 && sp <= env.max_splits);
    const auto env_muse = bw_attn::compute_split_kv_envelope(32, 1, 32, 128, 32768);
    const int sp_gqa16 = bw_attn::choose_launch_splits(1, 32, 32768, 128, env_muse.scratch_bytes, false, 2);
    CHECK(sp_gqa16 >= 32 && sp_gqa16 <= bw_attn::kMaxKvSplits);

    /* BUG-4: choose_tc_splits() splits low-grid long-context TC verify launches across SMs while
     * leaving large prefills, short contexts, and HD=512 at 1 split (zero combine overhead). */
    /* Muse 1.5 DFlash2 verify (q_len=16, gqa=16, kv_heads=2, HD=128, ctx=32768): 8 base tiles -> >= 16 splits. */
    const int tc_muse = bw_attn::choose_tc_splits(16, 1, 2, 32, 16, 128, 32768, env_muse.scratch_bytes, false);
    CHECK(tc_muse >= 16 && tc_muse <= bw_attn::kMaxKvSplits);
    /* Qwen4 DFlash2 verify (q_len=8, gqa=8, kv_heads=2, HD=256, ctx=32768): 4 base tiles -> >= 24 splits. */
    const auto env_q4 = bw_attn::compute_split_kv_envelope(32, 1, 16, 256, 32768);
    const int tc_q4 = bw_attn::choose_tc_splits(8, 1, 2, 16, 8, 256, 32768, env_q4.scratch_bytes, false);
    CHECK(tc_q4 >= 24 && tc_q4 <= bw_attn::kMaxKvSplits);
    /* Ragged mixed batch (has_cu=true, rows=16, ctx=4096) also splits cleanly. */
    CHECK(bw_attn::choose_tc_splits(16, 2, 2, 32, 16, 128, 4096, env_muse.scratch_bytes, true) >= 2);
    /* Large prefill (rows=512), short context (ctx=512), HD=512, and zero scratch stay at 1 split. */
    CHECK_EQ(bw_attn::choose_tc_splits(512, 1, 2, 32, 16, 128, 32768, env_muse.scratch_bytes, false), 1);
    CHECK_EQ(bw_attn::choose_tc_splits(16, 1, 2, 32, 16, 128, 512, env_muse.scratch_bytes, false), 1);
    CHECK_EQ(bw_attn::choose_tc_splits(16, 1, 2, 32, 16, 512, 32768, env_muse.scratch_bytes, false), 1);
    CHECK_EQ(bw_attn::choose_tc_splits(16, 1, 2, 32, 16, 128, 32768, 0, false), 1);
}

TEST(exact_e4m3_and_i8_to_bf16_conversion_all_256_codes) {
    for (int b = 0; b < 256; ++b) {
        const float f_e4 = rad_fp8e4m3_to_f32(static_cast<uint8_t>(b));
        const uint16_t bf_e4 = sim_e4m3_to_bf16(static_cast<uint8_t>(b));
        if (std::isnan(f_e4)) {
            CHECK(std::isnan(rad_bf16_to_f32(bf_e4)));
        } else {
            CHECK_EQ(f32_bits(rad_bf16_to_f32(bf_e4)), f32_bits(f_e4));
        }
        const int8_t sv = static_cast<int8_t>(b);
        const uint16_t bf_i8 = sim_i8_to_bf16(sv);
        CHECK_EQ(f32_bits(rad_bf16_to_f32(bf_i8)), f32_bits(static_cast<float>(sv)));
    }
}

TEST(tc_paged_bf16_i8_fp8_causal_window_vs_libref) {
    const RefLib ref = open_ref();
    REQUIRE(ref.paged != nullptr);
    REQUIRE(ref.kv_store != nullptr);

    struct Case {
        const char* name;
        int64_t n_seq, q_len, ctx, gqa, kv_heads, hd, bs, window;
        int causal;
        uint32_t kv_dt;
        float k_scale, v_scale;
    };
    const Case cases[] = {
        { "bf16_prefill_hd64_causal",     1, 65, 97,  4, 2,  64, 16,  0, 1, RAD_BF16,   1.0f, 1.0f },
        { "bf16_verify_hd96_gqa4",        2,  4, 52,  4, 2,  96, 16,  0, 1, RAD_BF16,   1.0f, 1.0f },
        { "bf16_hd128_window17_causal",   2, 20, 80,  2, 2, 128, 16, 17, 1, RAD_BF16,   1.0f, 1.0f },
        { "bf16_hd128_window17_noncausal",1, 32, 64,  2, 1, 128, 32, 17, 0, RAD_BF16,   1.0f, 1.0f },
        { "bf16_hd256_prefill",           1, 18, 40,  2, 1, 256, 16,  0, 1, RAD_BF16,   1.0f, 1.0f },
        { "i8_hd128_causal_prefill",      2, 16, 70,  2, 2, 128, 16,  0, 1, RAD_I8,     1.0f, 1.0f },
        { "i8_hd64_window23",             1, 24, 65,  4, 1,  64, 16, 23, 1, RAD_I8,     1.0f, 1.0f },
        { "fp8_hd128_descale_causal",     2, 12, 68,  2, 2, 128, 16,  0, 1, RAD_F8E4M3, 0.75f, 1.25f },
        { "fp8_hd64_window19",            1, 20, 50,  4, 2,  64, 16, 19, 1, RAD_F8E4M3, 0.5f, 0.8f },
    };

    for (const auto& tc : cases) {
        const int64_t rows = tc.n_seq * tc.q_len;
        const int64_t q_heads = tc.gqa * tc.kv_heads;
        const int64_t max_blocks = (tc.ctx + tc.bs - 1) / tc.bs;
        const int64_t kv_blocks  = tc.n_seq * max_blocks + 2;
        const int64_t kv_row_el  = (tc.kv_dt == RAD_I8) ? (2 * tc.hd + 4) : (2 * tc.hd);
        const int64_t kv_el_sz   = (tc.kv_dt == RAD_BF16) ? 2 : 1;

        CHECK(bw_attn::use_tensor_core_path(tc.q_len, tc.gqa, tc.hd, RAD_BF16, tc.kv_dt));

        std::vector<uint16_t> q(static_cast<size_t>(rows * q_heads * tc.hd));
        for (auto& v : q) v = rad_f32_to_bf16(rand_f32(0.8f));

        /* Populate paged KV cache through libref kv_store with shuffled physical blocks! */
        std::vector<int32_t> bt(static_cast<size_t>(tc.n_seq * max_blocks));
        std::vector<int32_t> seqused(static_cast<size_t>(tc.n_seq), static_cast<int32_t>(tc.ctx));
        std::vector<int32_t> smap;
        for (int64_t s = 0; s < tc.n_seq; ++s) {
            for (int64_t b = 0; b < max_blocks; ++b) {
                const int32_t phys = static_cast<int32_t>(kv_blocks - 1 - (s * max_blocks + b));
                bt[static_cast<size_t>(s * max_blocks + b)] = phys;
            }
            for (int64_t t = 0; t < tc.ctx; ++t) {
                const int32_t phys = bt[static_cast<size_t>(s * max_blocks + t / tc.bs)];
                smap.push_back(phys * static_cast<int32_t>(tc.bs) + static_cast<int32_t>(t % tc.bs));
            }
        }
        const int64_t total_kv_tok = tc.n_seq * tc.ctx;
        std::vector<uint16_t> raw_k(static_cast<size_t>(total_kv_tok * tc.kv_heads * tc.hd));
        std::vector<uint16_t> raw_v(static_cast<size_t>(total_kv_tok * tc.kv_heads * tc.hd));
        for (auto& v : raw_k) v = rad_f32_to_bf16(rand_f32(0.8f));
        for (auto& v : raw_v) v = rad_f32_to_bf16(rand_f32(0.8f));
        std::vector<uint8_t> kv(static_cast<size_t>(kv_blocks * tc.kv_heads * tc.bs * kv_row_el * kv_el_sz), 0);

        const char* kvd_str = (tc.kv_dt == RAD_I8) ? "i8" : (tc.kv_dt == RAD_F8E4M3 ? "fp8_e4m3" : "bf16");
        RadParam pkv[] = { P_I("M", total_kv_tok), P_I("head_dim", tc.hd), P_I("n_head_kv", tc.kv_heads),
                           P_I("block_size", tc.bs), P_S("kv_dtype", kvd_str),
                           P_F("k_scale", tc.k_scale), P_F("v_scale", tc.v_scale) };
        RadTensor tkv[] = { make_3d(raw_k.data(), RAD_BF16, total_kv_tok, tc.kv_heads, tc.hd),
                            make_3d(raw_v.data(), RAD_BF16, total_kv_tok, tc.kv_heads, tc.hd),
                            make_1d(smap.data(), RAD_I32, total_kv_tok),
                            make_4d(kv.data(), tc.kv_dt, kv_blocks, tc.kv_heads, tc.bs, kv_row_el) };
        RadArgs akv { tkv, 4, pkv, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        CHECK_EQ(ref.kv_store(&akv, nullptr), RAD_OK);

        std::vector<float> kdes(static_cast<size_t>(tc.n_seq * tc.kv_heads), tc.k_scale);
        std::vector<float> vdes(static_cast<size_t>(tc.n_seq * tc.kv_heads), tc.v_scale);
        for (size_t i = 0; i < kdes.size(); ++i) {
            kdes[i] *= (0.85f + 0.1f * static_cast<float>(i % 3));
            vdes[i] *= (0.90f + 0.1f * static_cast<float>(i % 3));
        }

        const float scale = 1.0f / std::sqrt(static_cast<float>(tc.hd));
        std::vector<uint16_t> out_ref(static_cast<size_t>(rows * q_heads * tc.hd), 0);
        std::vector<uint16_t> out_tc(static_cast<size_t>(rows * q_heads * tc.hd), 0);

        RadParam pa[] = { P_I("q_len", tc.q_len), P_I("head_dim", tc.hd), P_I("gqa", tc.gqa),
                          P_I("block_size", tc.bs), P_I("causal", tc.causal), P_I("window", tc.window),
                          P_S("q_dtype", "bf16"), P_S("kv_dtype", kvd_str), P_F("scale", scale) };
        RadTensor ta[] = {
            make_3d(q.data(), RAD_BF16, rows, q_heads, tc.hd),
            make_4d(kv.data(), tc.kv_dt, kv_blocks, tc.kv_heads, tc.bs, kv_row_el),
            make_2d(bt.data(), RAD_I32, tc.n_seq, max_blocks),
            make_1d(seqused.data(), RAD_I32, tc.n_seq),
            (tc.kv_dt == RAD_F8E4M3) ? make_2d(kdes.data(), RAD_F32, tc.n_seq, tc.kv_heads) : make_absent(),
            (tc.kv_dt == RAD_F8E4M3) ? make_2d(vdes.data(), RAD_F32, tc.n_seq, tc.kv_heads) : make_absent(),
            make_absent(),
            make_3d(out_ref.data(), RAD_BF16, rows, q_heads, tc.hd)
        };
        RadArgs aa { ta, 8, pa, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
        CHECK_EQ(ref.paged(&aa, nullptr), RAD_OK);

        TcSimInput sim {};
        sim.rows = rows; sim.n_seq = tc.n_seq; sim.q_heads = q_heads; sim.kv_heads = tc.kv_heads;
        sim.gqa = tc.gqa; sim.head_dim = tc.hd; sim.block_size = tc.bs; sim.max_blocks = max_blocks;
        sim.kv_blocks = kv_blocks; sim.causal = tc.causal; sim.window = tc.window; sim.scale = scale;
        sim.kv_dt = tc.kv_dt; sim.q_bf16 = q.data(); sim.kv = kv.data(); sim.bt = bt.data();
        sim.seqused = seqused.data();
        sim.k_descale = (tc.kv_dt == RAD_F8E4M3) ? kdes.data() : nullptr;
        sim.v_descale = (tc.kv_dt == RAD_F8E4M3) ? vdes.data() : nullptr;
        sim.out_bf16  = out_tc.data();
        run_tc_sim(sim);

        const double err = max_abs_diff_bf16(out_ref, out_tc);
        std::fprintf(stderr, "    %-32s max_abs=%.4e\n", tc.name, err);
        CHECK(err <= 1.6e-2);
    }
}

TEST(tc_paged_tree_verify_sinks_and_ragged_mixed_isolation_vs_libref) {
    const RefLib ref = open_ref();
    REQUIRE(ref.tree != nullptr);
    REQUIRE(ref.sink != nullptr);
    REQUIRE(ref.paged != nullptr);
    REQUIRE(ref.kv_store != nullptr);

    /* 1. Tree verify (`tmask` + sliding window) against libref attn_paged_tree. */
    {
        const int64_t n_seq = 2, q_len = 16, ctx = 52, gqa = 4, kv_heads = 2, q_heads = gqa * kv_heads;
        const int64_t hd = 128, bs = 16, max_blocks = (ctx + bs - 1) / bs, kv_blocks = n_seq * max_blocks + 1;
        const int64_t rows = n_seq * q_len;
        const int64_t window = 24;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

        std::vector<uint16_t> q(static_cast<size_t>(rows * q_heads * hd));
        for (auto& v : q) v = rad_f32_to_bf16(rand_f32(0.75f));
        std::vector<int32_t> bt(static_cast<size_t>(n_seq * max_blocks));
        std::vector<int32_t> seqused(static_cast<size_t>(n_seq), static_cast<int32_t>(ctx));
        std::vector<int32_t> smap;
        for (int64_t s = 0; s < n_seq; ++s) {
            for (int64_t b = 0; b < max_blocks; ++b)
                bt[static_cast<size_t>(s * max_blocks + b)] = static_cast<int32_t>(s * max_blocks + b);
            for (int64_t t = 0; t < ctx; ++t)
                smap.push_back(bt[static_cast<size_t>(s * max_blocks + t / bs)] * static_cast<int32_t>(bs) +
                               static_cast<int32_t>(t % bs));
        }
        std::vector<uint16_t> raw_k(static_cast<size_t>(n_seq * ctx * kv_heads * hd));
        std::vector<uint16_t> raw_v(static_cast<size_t>(n_seq * ctx * kv_heads * hd));
        for (auto& v : raw_k) v = rad_f32_to_bf16(rand_f32(0.75f));
        for (auto& v : raw_v) v = rad_f32_to_bf16(rand_f32(0.75f));
        std::vector<uint16_t> kv(static_cast<size_t>(kv_blocks * kv_heads * bs * 2 * hd), 0);

        RadParam pkv[] = { P_I("M", n_seq * ctx), P_I("head_dim", hd), P_I("n_head_kv", kv_heads),
                           P_I("block_size", bs), P_S("kv_dtype", "bf16") };
        RadTensor tkv[] = { make_3d(raw_k.data(), RAD_BF16, n_seq * ctx, kv_heads, hd),
                            make_3d(raw_v.data(), RAD_BF16, n_seq * ctx, kv_heads, hd),
                            make_1d(smap.data(), RAD_I32, n_seq * ctx),
                            make_4d(kv.data(), RAD_BF16, kv_blocks, kv_heads, bs, 2 * hd) };
        RadArgs akv { tkv, 4, pkv, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        CHECK_EQ(ref.kv_store(&akv, nullptr), RAD_OK);

        /* Seq 0: branching speculative tree (root=-1, multiple children, depth up to 4).
         * Seq 1: ordinary causal rows (-2). */
        std::vector<int32_t> tpar(static_cast<size_t>(rows), -2);
        const int32_t tree16[16] = { -1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10 };
        for (int i = 0; i < 16; ++i) tpar[static_cast<size_t>(i)] = tree16[i];

        std::vector<uint16_t> out_ref(static_cast<size_t>(rows * q_heads * hd), 0);
        std::vector<uint16_t> out_tc(static_cast<size_t>(rows * q_heads * hd), 0);
        RadParam pa[] = { P_I("q_len", q_len), P_I("head_dim", hd), P_I("gqa", gqa),
                          P_I("block_size", bs), P_I("causal", 1), P_I("window", window),
                          P_S("q_dtype", "bf16"), P_S("kv_dtype", "bf16"), P_F("scale", scale) };
        RadTensor ta[] = {
            make_3d(q.data(), RAD_BF16, rows, q_heads, hd),
            make_4d(kv.data(), RAD_BF16, kv_blocks, kv_heads, bs, 2 * hd),
            make_2d(bt.data(), RAD_I32, n_seq, max_blocks),
            make_1d(seqused.data(), RAD_I32, n_seq),
            make_absent(), make_absent(), make_absent(),
            make_3d(out_ref.data(), RAD_BF16, rows, q_heads, hd),
            make_1d(tpar.data(), RAD_I32, rows)
        };
        RadArgs aa { ta, 9, pa, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
        CHECK_EQ(ref.tree(&aa, nullptr), RAD_OK);

        TcSimInput sim {};
        sim.rows = rows; sim.n_seq = n_seq; sim.q_heads = q_heads; sim.kv_heads = kv_heads;
        sim.gqa = gqa; sim.head_dim = hd; sim.block_size = bs; sim.max_blocks = max_blocks;
        sim.kv_blocks = kv_blocks; sim.causal = 1; sim.window = window; sim.scale = scale;
        sim.kv_dt = RAD_BF16; sim.q_bf16 = q.data(); sim.kv = kv.data(); sim.bt = bt.data();
        sim.seqused = seqused.data(); sim.tpar = tpar.data(); sim.out_bf16 = out_tc.data();
        run_tc_sim(sim);

        const double err = max_abs_diff_bf16(out_ref, out_tc);
        std::fprintf(stderr, "    %-32s max_abs=%.4e\n", "tree_verify_window24", err);
        CHECK(err <= 1.6e-2);
    }

    /* 2. Attention sinks (`attn_paged_sink`) against libref. */
    {
        const int64_t n_seq = 1, q_len = 24, ctx = 60, gqa = 2, kv_heads = 2, q_heads = gqa * kv_heads;
        const int64_t hd = 64, bs = 16, max_blocks = (ctx + bs - 1) / bs, kv_blocks = max_blocks;
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

        std::vector<uint16_t> q(static_cast<size_t>(q_len * q_heads * hd));
        for (auto& v : q) v = rad_f32_to_bf16(rand_f32(0.8f));
        std::vector<int32_t> bt = { 0, 1, 2, 3 };
        std::vector<int32_t> seqused = { static_cast<int32_t>(ctx) };
        std::vector<uint16_t> kv(static_cast<size_t>(kv_blocks * kv_heads * bs * 2 * hd));
        for (auto& v : kv) v = rad_f32_to_bf16(rand_f32(0.8f));
        std::vector<float> sinks = { -4.0f, 0.5f, 3.25f, 8.0f };

        std::vector<uint16_t> out_ref(static_cast<size_t>(q_len * q_heads * hd), 0);
        std::vector<uint16_t> out_tc(static_cast<size_t>(q_len * q_heads * hd), 0);
        RadParam pa[] = { P_I("q_len", q_len), P_I("head_dim", hd), P_I("gqa", gqa),
                          P_I("block_size", bs), P_I("causal", 1), P_I("window", 0),
                          P_S("q_dtype", "bf16"), P_S("kv_dtype", "bf16"), P_F("scale", scale) };
        RadTensor ta[] = {
            make_3d(q.data(), RAD_BF16, q_len, q_heads, hd),
            make_4d(kv.data(), RAD_BF16, kv_blocks, kv_heads, bs, 2 * hd),
            make_2d(bt.data(), RAD_I32, n_seq, max_blocks),
            make_1d(seqused.data(), RAD_I32, n_seq),
            make_absent(), make_absent(), make_absent(),
            make_1d(sinks.data(), RAD_F32, q_heads),
            make_3d(out_ref.data(), RAD_BF16, q_len, q_heads, hd)
        };
        RadArgs aa { ta, 9, pa, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
        CHECK_EQ(ref.sink(&aa, nullptr), RAD_OK);

        TcSimInput sim {};
        sim.rows = q_len; sim.n_seq = n_seq; sim.q_heads = q_heads; sim.kv_heads = kv_heads;
        sim.gqa = gqa; sim.head_dim = hd; sim.block_size = bs; sim.max_blocks = max_blocks;
        sim.kv_blocks = kv_blocks; sim.causal = 1; sim.window = 0; sim.scale = scale;
        sim.kv_dt = RAD_BF16; sim.q_bf16 = q.data(); sim.kv = kv.data(); sim.bt = bt.data();
        sim.seqused = seqused.data(); sim.sinks = sinks.data(); sim.out_bf16 = out_tc.data();
        run_tc_sim(sim);

        const double err = max_abs_diff_bf16(out_ref, out_tc);
        std::fprintf(stderr, "    %-32s max_abs=%.4e\n", "attn_paged_sink_hd64", err);
        CHECK(err <= 1.6e-2);
    }

    /* 3. Ragged / mixed batch (`cu_seqlens`) spanning 3 sequences inside ONE BM=64 tile,
     *    including cross-sequence NaN isolation! */
    {
        const int64_t n_seq = 3, gqa = 2, kv_heads = 1, q_heads = gqa * kv_heads;
        const int64_t hd = 64, bs = 16, max_blocks = 4, kv_blocks = 12;
        std::vector<int32_t> cu = { 0, 1, 20, 24 }; /* seq0: 1 decode, seq1: 19 prefill, seq2: 4 verify */
        const int64_t rows = cu.back();
        std::vector<int32_t> seqused = { 35, 50, 20 };
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

        std::vector<uint16_t> q(static_cast<size_t>(rows * q_heads * hd));
        for (auto& v : q) v = rad_f32_to_bf16(rand_f32(0.75f));
        std::vector<int32_t> bt(static_cast<size_t>(n_seq * max_blocks));
        for (int64_t i = 0; i < n_seq * max_blocks; ++i) bt[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        std::vector<uint16_t> kv(static_cast<size_t>(kv_blocks * kv_heads * bs * 2 * hd));
        for (auto& v : kv) v = rad_f32_to_bf16(rand_f32(0.75f));

        std::vector<uint16_t> out_ref(static_cast<size_t>(rows * q_heads * hd), 0);
        std::vector<uint16_t> out_tc(static_cast<size_t>(rows * q_heads * hd), 0);
        RadParam pa[] = { P_I("q_len", 19), P_I("head_dim", hd), P_I("gqa", gqa),
                          P_I("block_size", bs), P_I("causal", 1), P_I("window", 0),
                          P_S("q_dtype", "bf16"), P_S("kv_dtype", "bf16"), P_F("scale", scale) };
        RadTensor ta[] = {
            make_3d(q.data(), RAD_BF16, rows, q_heads, hd),
            make_4d(kv.data(), RAD_BF16, kv_blocks, kv_heads, bs, 2 * hd),
            make_2d(bt.data(), RAD_I32, n_seq, max_blocks),
            make_1d(seqused.data(), RAD_I32, n_seq),
            make_absent(), make_absent(),
            make_1d(cu.data(), RAD_I32, n_seq + 1),
            make_3d(out_ref.data(), RAD_BF16, rows, q_heads, hd)
        };
        RadArgs aa { ta, 8, pa, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
        CHECK_EQ(ref.paged(&aa, nullptr), RAD_OK);

        TcSimInput sim {};
        sim.rows = rows; sim.n_seq = n_seq; sim.q_heads = q_heads; sim.kv_heads = kv_heads;
        sim.gqa = gqa; sim.head_dim = hd; sim.block_size = bs; sim.max_blocks = max_blocks;
        sim.kv_blocks = kv_blocks; sim.causal = 1; sim.window = 0; sim.scale = scale;
        sim.kv_dt = RAD_BF16; sim.q_bf16 = q.data(); sim.kv = kv.data(); sim.bt = bt.data();
        sim.seqused = seqused.data(); sim.cu_seqlens = cu.data(); sim.out_bf16 = out_tc.data();
        run_tc_sim(sim);

        const double err = max_abs_diff_bf16(out_ref, out_tc);
        std::fprintf(stderr, "    %-32s max_abs=%.4e\n", "ragged_mixed_3seqs", err);
        CHECK(err <= 1.6e-2);

        /* Inject a NaN into seq 0's V cache and confirm seq 1 and seq 2 outputs stay 100% finite
         * and bit-exact unchanged! */
        const std::vector<uint16_t> out_clean = out_tc;
        kv[static_cast<size_t>(0 * bs * 2 * hd + hd)] = 0x7fc0u; /* qNaN in seq 0 block 0 V[0] */
        std::fill(out_tc.begin(), out_tc.end(), 0);
        run_tc_sim(sim);
        for (int64_t r = cu[1]; r < rows; ++r) {
            for (int64_t j = 0; j < q_heads * hd; ++j) {
                const size_t idx = static_cast<size_t>(r * q_heads * hd + j);
                CHECK(!std::isnan(rad_bf16_to_f32(out_tc[idx])));
                CHECK_EQ(out_tc[idx], out_clean[idx]);
            }
        }
    }

    /* 4. Intra-tile masked-V non-finite (NaN/+Inf) isolation:
     *    Inject NaN into causal-future key V[10] and +Inf into causal-future key V[12]
     *    inside the SAME 32-key tile of a single sequence, and verify earlier causal rows
     *    (0..9) remain 100% finite and match libref! */
    {
        const int64_t q_len = 16, gqa_i = 2, kv_h = 1, q_h = gqa_i * kv_h;
        const int64_t hd_i = 64, bs_i = 16, mb_i = 2, nblk_i = 2;
        const float sc_i = 1.0f / std::sqrt(static_cast<float>(hd_i));
        std::vector<uint16_t> q_i(static_cast<size_t>(q_len * q_h * hd_i));
        std::vector<uint16_t> kv_i(static_cast<size_t>(nblk_i * kv_h * bs_i * 2 * hd_i));
        for (auto& v : q_i) v = rad_f32_to_bf16(rand_f32(0.75f));
        for (auto& v : kv_i) v = rad_f32_to_bf16(rand_f32(0.75f));
        /* Poison V of key positions 10 (qNaN) and 12 (+Inf) in block 0! */
        kv_i[static_cast<size_t>(10 * 2 * hd_i + hd_i + 3)] = 0x7fc0u;
        kv_i[static_cast<size_t>(12 * 2 * hd_i + hd_i + 7)] = 0x7f80u;
        std::vector<int32_t> bt_i = { 0, 1 };
        std::vector<int32_t> sq_i = { static_cast<int32_t>(q_len) };
        std::vector<uint16_t> o_ref_i(static_cast<size_t>(q_len * q_h * hd_i), 0);
        std::vector<uint16_t> o_tc_i(static_cast<size_t>(q_len * q_h * hd_i), 0);

        RadParam pi[] = { P_I("q_len", q_len), P_I("head_dim", hd_i), P_I("gqa", gqa_i),
                          P_I("block_size", bs_i), P_I("causal", 1), P_I("window", 0),
                          P_S("q_dtype", "bf16"), P_S("kv_dtype", "bf16"), P_F("scale", sc_i) };
        RadTensor ti[] = {
            make_3d(q_i.data(), RAD_BF16, q_len, q_h, hd_i),
            make_4d(kv_i.data(), RAD_BF16, nblk_i, kv_h, bs_i, 2 * hd_i),
            make_2d(bt_i.data(), RAD_I32, 1, mb_i),
            make_1d(sq_i.data(), RAD_I32, 1),
            make_absent(), make_absent(), make_absent(),
            make_3d(o_ref_i.data(), RAD_BF16, q_len, q_h, hd_i)
        };
        RadArgs ai { ti, 8, pi, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
        CHECK_EQ(ref.paged(&ai, nullptr), RAD_OK);

        TcSimInput sim_i {};
        sim_i.rows = q_len; sim_i.n_seq = 1; sim_i.q_heads = q_h; sim_i.kv_heads = kv_h;
        sim_i.gqa = gqa_i; sim_i.head_dim = hd_i; sim_i.block_size = bs_i; sim_i.max_blocks = mb_i;
        sim_i.kv_blocks = nblk_i; sim_i.causal = 1; sim_i.window = 0; sim_i.scale = sc_i;
        sim_i.kv_dt = RAD_BF16; sim_i.q_bf16 = q_i.data(); sim_i.kv = kv_i.data();
        sim_i.bt = bt_i.data(); sim_i.seqused = sq_i.data(); sim_i.out_bf16 = o_tc_i.data();
        run_tc_sim(sim_i);

        double max_fin_err = 0.0;
        for (int64_t r = 0; r < 10; ++r) {
            for (int64_t j = 0; j < q_h * hd_i; ++j) {
                const size_t idx = static_cast<size_t>(r * q_h * hd_i + j);
                const float rf = rad_bf16_to_f32(o_ref_i[idx]);
                const float tf = rad_bf16_to_f32(o_tc_i[idx]);
                CHECK(std::isfinite(rf));
                CHECK(std::isfinite(tf));
                max_fin_err = std::max(max_fin_err, std::fabs(static_cast<double>(rf - tf)));
            }
        }
        /* Rows >= 10 can see V[10]=NaN so dim 3 must propagate NaN matching libref! */
        for (int64_t r = 10; r < q_len; ++r) {
            for (int64_t h = 0; h < q_h; ++h) {
                const size_t idx = static_cast<size_t>((r * q_h + h) * hd_i + 3);
                CHECK(std::isnan(rad_bf16_to_f32(o_ref_i[idx])));
                CHECK(std::isnan(rad_bf16_to_f32(o_tc_i[idx])));
            }
        }
        std::fprintf(stderr, "    %-32s max_abs=%.4e\n", "intratile_masked_v_nan_inf", max_fin_err);
        CHECK(max_fin_err <= 8e-3);
    }
}

RAD_TEST_MAIN()
