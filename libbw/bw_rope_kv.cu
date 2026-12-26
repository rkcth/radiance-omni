/* bw_rope_kv.cu -- RoPE (neox, gptj, mrope, imrope, axial + head ladder + YaRN / Llama3 scaling)
 * and paged KV cache scatter (`kv_store` for bf16, f16, fp8_e4m3, and i8) for Blackwell sm_120.
 *
 * Parity rules verified against libref/ref_attn.cpp and abi/rad_yarn.h:
 *   - NEVER sizes loops from the frozen band-ceiling parameter `M`; derives live rows strictly
 *     from operand extents (`positions` for rope, `slot_mapping` for kv_store).
 *   - Supports `ladder="head"` (Gemma 4 proportional RoPE: denominator = head_dim, NeoX pairing
 *     `(i, i + head_dim/2)` with frequencies >= rotary_dim/2 zeroed).
 *   - Exact `imrope` component mapping (`i % 3 == 1 && i < 3 * sec[1]`, `i % 3 == 2 && i < 3 * sec[2]`).
 *   - Shares `RadYarn` & `RadLlama3` directly from `abi/rad_yarn.h`.
 *   - `kv_store` applies `1/k_scale`, `1/v_scale` ONLY when `kv_cache->dtype == RAD_F8E4M3` and
 *     respects rank-3 head strides (`k->stride[1]`, `v->stride[1]`).
 */
#include "bw_common.cuh"
#include "bw_kv_i4r.cuh"
#include "rad_yarn.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {

enum {
    BW_ROPE_NEOX   = 0,
    BW_ROPE_GPTJ   = 1,
    BW_ROPE_MROPE  = 2,
    BW_ROPE_IMROPE = 3,
    BW_ROPE_AXIAL  = 4,
};

struct RopeCfg {
    int64_t rows;
    int64_t head_dim;
    int64_t rot;            /* pairing width (head_dim when head-ladder partial NeoX) */
    int64_t nfreq;          /* active frequency count (rotary_dim / 2); >= nfreq have inv=0 */
    int64_t den;            /* frequency exponent denominator (rotary_dim or head_dim) */
    int64_t rotary_offset;
    int64_t n_head;
    int64_t n_head_kv;
    int64_t qkv_rs;
    int64_t qkv_ds;
    uint32_t dt;
    uint32_t pos_dt;
    int     multi;
    int     pad_multi;
    int64_t pos_cs;
    int64_t pos_ms;
    bw::TensorView pos_v;
    int     mode;
    int     inverse;
    float   theta;
    float   rscale;
    RadYarn yarn;
    RadLlama3 l3;
    int     n_sections;
    int     pad_nsec;
    int64_t sections[8];
};
static_assert(sizeof(RopeCfg) == 20 * sizeof(int64_t) + 10 * sizeof(int) +
                                     sizeof(bw::TensorView) + sizeof(RadYarn) + sizeof(RadLlama3),
              "RopeCfg must have no implicit padding");

__device__ __forceinline__ float bw_load_pos(const void* pos, const RopeCfg& cfg,
                                             int comp, int64_t row) {
    const int64_t off = cfg.multi ? (static_cast<int64_t>(comp) * cfg.pos_cs + row * cfg.pos_ms)
                                  : bw::offlin(cfg.pos_v, row);
    const uint32_t dt = cfg.pos_dt;
    const bool is_flt = (dt == RAD_F32 || dt == RAD_BF16 || dt == RAD_F16);
    const float raw = is_flt ? bw::ld_dt(dt, pos, off) : static_cast<float>(bw::ld_int(dt, pos, off));
    const float div = (cfg.rscale != 0.0f) ? cfg.rscale : 1.0f;
    return raw / div;
}

__global__ void bw_rope_kernel(void* qkv, const void* positions, RopeCfg cfg) {
    const int64_t half_rot = cfg.rot / 2;
    const int64_t total_heads = cfg.n_head + cfg.n_head_kv;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = cfg.rows * total_heads * half_rot;
    if (idx >= total) return;

    const int64_t pair = idx % half_rot;
    const int64_t rem  = idx / half_rot;
    const int64_t h    = rem % total_heads;
    const int64_t row  = rem / total_heads;

    /* Component & base inverse frequency matching libref/ref_attn.cpp:1143-1158 verbatim. */
    int comp = 0;
    float inv = 0.0f;
    if (pair < cfg.nfreq) {
        inv = 1.0f / static_cast<float>(
            pow(static_cast<double>(cfg.theta),
                static_cast<double>(static_cast<float>(2 * pair) / static_cast<float>(cfg.den))));
        if (cfg.multi && cfg.n_sections > 0) {
            if (cfg.mode == BW_ROPE_MROPE || cfg.mode == BW_ROPE_AXIAL) {
                int64_t start = 0;
                for (int c = 0; c < cfg.n_sections; ++c) {
                    if (pair < start + cfg.sections[c]) {
                        comp = c;
                        if (cfg.mode == BW_ROPE_AXIAL) {
                            const int64_t j = pair - start;
                            inv = 1.0f / static_cast<float>(
                                pow(static_cast<double>(cfg.theta),
                                    static_cast<double>(static_cast<float>(2 * j) / static_cast<float>(2 * cfg.sections[c]))));
                        }
                        break;
                    }
                    start += cfg.sections[c];
                }
            } else if (cfg.mode == BW_ROPE_IMROPE && cfg.n_sections >= 3) {
                if (pair % 3 == 1 && pair < 3 * cfg.sections[1])      comp = 1;
                else if (pair % 3 == 2 && pair < 3 * cfg.sections[2]) comp = 2;
            }
        }
        if (cfg.yarn.factor != 0.0f) {
            inv = cfg.yarn.frequency(inv, static_cast<int>(pair));
        } else if (cfg.l3.factor != 0.0f) {
            inv = cfg.l3.frequency(inv);
        }
    }

    const float p = bw_load_pos(positions, cfg, comp, row);
    const float ang = p * inv;
    const float mag = (cfg.yarn.factor != 0.0f) ? cfg.yarn.magnitude : 1.0f;
    const float cs = static_cast<float>(cos(static_cast<double>(ang))) * mag;
    float       sn = static_cast<float>(sin(static_cast<double>(ang))) * mag;
    if (cfg.inverse) sn = -sn;

    const int64_t base = row * cfg.qkv_rs + (h * cfg.head_dim + cfg.rotary_offset) * cfg.qkv_ds;
    const int64_t i0 = (cfg.mode == BW_ROPE_GPTJ) ? (2 * pair) : pair;
    const int64_t i1 = (cfg.mode == BW_ROPE_GPTJ) ? (2 * pair + 1) : (pair + half_rot);
    const float x0 = bw::ld_dt(cfg.dt, qkv, base + i0 * cfg.qkv_ds);
    const float x1 = bw::ld_dt(cfg.dt, qkv, base + i1 * cfg.qkv_ds);
    bw::st_dt(cfg.dt, qkv, base + i0 * cfg.qkv_ds, x0 * cs - x1 * sn);
    bw::st_dt(cfg.dt, qkv, base + i1 * cfg.qkv_ds, x0 * sn + x1 * cs);
}

__global__ void bw_kv_store_kernel(const void* k, const void* v,
                                   const void* slot_mapping, bw::TensorView sm_v,
                                   void* kv_cache,
                                   int64_t rows, int64_t n_head_kv, int64_t head_dim,
                                   int64_t block_size, int64_t n_blocks,
                                   int64_t k_rs, int64_t k_hs, int64_t k_ds,
                                   int64_t v_rs, int64_t v_hs, int64_t v_ds,
                                   int64_t sb, int64_t sh, int64_t so, int64_t sd,
                                   uint32_t kdt_in, uint32_t vdt_in, uint32_t kv_dt,
                                   float k_inv_scale, float v_inv_scale) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * n_head_kv * head_dim;
    if (idx >= total) return;

    const int64_t d   = idx % head_dim;
    const int64_t rem = idx / head_dim;
    const int64_t h   = rem % n_head_kv;
    const int64_t r   = rem / n_head_kv;
    const int64_t slot = bw::ld_int(sm_v.dtype, slot_mapping, bw::offlin(sm_v, r));
    if (slot < 0) return;

    const int64_t blk = slot / block_size;
    if (blk >= n_blocks) return;
    const int64_t off = slot % block_size;
    const int64_t dst = blk * sb + h * sh + off * so;
    const float kv_val = bw::ld_dt(kdt_in, k, r * k_rs + h * k_hs + d * k_ds) * k_inv_scale;
    const float vv_val = bw::ld_dt(vdt_in, v, r * v_rs + h * v_hs + d * v_ds) * v_inv_scale;
    bw::st_dt(kv_dt, kv_cache, dst + d * sd,              kv_val);
    bw::st_dt(kv_dt, kv_cache, dst + (head_dim + d) * sd, vv_val);
}

/* Int8 KV store: one warp per (row, kv_head) computes absmax / 127 in f16 and quantizes K and V. */
__global__ void bw_kv_store_i8_kernel(const void* k, const void* v,
                                      const void* slot_mapping, bw::TensorView sm_v,
                                      uint8_t* kv_cache,
                                      int64_t rows, int64_t n_head_kv, int64_t head_dim,
                                      int64_t block_size, int64_t n_blocks,
                                      int64_t k_rs, int64_t k_hs, int64_t k_ds,
                                      int64_t v_rs, int64_t v_hs, int64_t v_ds,
                                      int64_t sb, int64_t sh, int64_t so,
                                      uint32_t kdt_in, uint32_t vdt_in) {
    const int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= rows * n_head_kv) return;
    const int64_t h = wid % n_head_kv;
    const int64_t r = wid / n_head_kv;
    const int64_t slot = bw::ld_int(sm_v.dtype, slot_mapping, bw::offlin(sm_v, r));
    if (slot < 0) return;

    const int64_t blk = slot / block_size;
    if (blk >= n_blocks) return;
    const int64_t off = slot % block_size;
    uint8_t* row_ptr = kv_cache + blk * sb + h * sh + off * so;

    for (int half = 0; half < 2; ++half) {
        const void* src     = (half == 0) ? k : v;
        const uint32_t sdt  = (half == 0) ? kdt_in : vdt_in;
        const int64_t rs    = (half == 0) ? k_rs : v_rs;
        const int64_t hs_in = (half == 0) ? k_hs : v_hs;
        const int64_t ds    = (half == 0) ? k_ds : v_ds;
        float am = 0.0f;
        for (int64_t d = lane; d < head_dim; d += 32) {
            am = fmaxf(am, fabsf(bw::ld_dt(sdt, src, r * rs + h * hs_in + d * ds)));
        }
        am = bw::warp_max_f32(am);
        const uint16_t hs = bw::f32_to_f16(fminf(am / 127.0f, 515.0f));
        const float sc = bw::f16_to_f32(hs);
        int8_t* c = reinterpret_cast<int8_t*>(row_ptr) + half * head_dim;
        for (int64_t d = lane; d < head_dim; d += 32) {
            const float xv = bw::ld_dt(sdt, src, r * rs + h * hs_in + d * ds);
            const float q  = (sc > 0.0f) ? rintf(xv / sc) : 0.0f;
            c[d] = static_cast<int8_t>(fminf(fmaxf(q, -127.0f), 127.0f));
        }
        if (lane == 0) {
            row_ptr[2 * head_dim + 2 * half]     = static_cast<uint8_t>(hs & 0xFFu);
            row_ptr[2 * head_dim + 2 * half + 1] = static_cast<uint8_t>(hs >> 8);
        }
    }
}

/* Hadamard-rotated i4r / i6r / OMNI-ONLY i6-4r KV store: 1 warp per (row, kv_head), 4 warps/CTA.
 * Strictly 4-byte aligned (NO uint2!) across HD in {32, 64, 128, 256, 512}. */
template <int HD, int K_BITS, int V_BITS>
__global__ __launch_bounds__(128, 4) void bw_kv_store_rot_kernel(
    const void* k, const void* v,
    const void* slot_mapping, bw::TensorView sm_v,
    uint8_t* kv_cache,
    int64_t rows, int64_t n_head_kv,
    int64_t block_size, int64_t n_blocks,
    int64_t k_rs, int64_t k_hs, int64_t k_ds,
    int64_t v_rs, int64_t v_hs, int64_t v_ds,
    int64_t sb, int64_t sh, int64_t so,
    uint32_t kdt_in, uint32_t vdt_in,
    int rot_mask, float wht_norm) {
    constexpr int VPL = HD / 32;
    const int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (wid >= rows * n_head_kv) return;
    const int64_t h = wid % n_head_kv;
    const int64_t r = wid / n_head_kv;
    const int64_t slot = bw::ld_int(sm_v.dtype, slot_mapping, bw::offlin(sm_v, r));
    if (slot < 0) return;

    const int64_t blk = slot / block_size;
    if (blk >= n_blocks) return;
    const int64_t off = slot % block_size;
    uint8_t* row_ptr = kv_cache + blk * sb + h * sh + off * so;

    const int64_t kb = r * k_rs + h * k_hs;
    float x[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const int64_t d = static_cast<int64_t>(lane * VPL + j);
        x[j] = bw::ld_dt(kdt_in, k, kb + d * k_ds);
    }
    bw_kvr::store_head_kv<HD, K_BITS, V_BITS, 0>(x, lane, wht_norm, rot_mask & 1, row_ptr);

    const int64_t vb = r * v_rs + h * v_hs;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const int64_t d = static_cast<int64_t>(lane * VPL + j);
        x[j] = bw::ld_dt(vdt_in, v, vb + d * v_ds);
    }
    bw_kvr::store_head_kv<HD, K_BITS, V_BITS, 1>(x, lane, wht_norm, (rot_mask >> 1) & 1, row_ptr);
}

/* === ABI-52 streamed KV store helpers ============================================================
 * Always writes to pinned host-RAM mirror (`host_kv`), and ALSO writes to `kv_cache` when resident;
 * when optional `slot_block` is passed, a newly produced block (`blk < slots`) whose first token
 * (`slot == blk * block_size`) is in this batch atomically claims its own identity slot
 * (`slot_block[blk] = blk`, `res[blk] = blk`) so it becomes resident immediately without a follow-up
 * host->device copy.
 *
 * Preconditions (enforced by Radiance's single-stream execution order; libbw does not export
 * `rad_kernel_concurrent` and CUDA `rad_xp_supported == 0`):
 *  1. Streamed KV stores NEVER overlap concurrently with `kv_resolve` (atomicCAS claim/rollback
 *     interacts only with sibling warps within the same store launch).
 *  2. Zero-copy PCIe writes to `RAD_MEM_HOST_MAPPED` rely on CUDA single-stream kernel completion
 *     drain (or CUDA event synchronization, never unfenced cross-engine device-flag polling) for
 *     system-scope visibility to subsequent `kv_resolve` / stage reads.
 */
static inline bool bw_mul_i64_ok(int64_t a, int64_t b, int64_t* out) {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) {
        *out = 0;
        return true;
    }
    if (a > INT64_MAX / b) return false;
    *out = a * b;
    return true;
}

static inline bool bw_dt_aligned(const RadTensor* t) {
    if (!t || !t->data) return true;
    const size_t align = static_cast<size_t>(rad_dtype_bytes(t->dtype, 1));
    if (align <= 1u) return true;
    return (reinterpret_cast<uintptr_t>(t->data) & (align - 1u)) == 0u;
}

static inline bool bw_check_positive_strides(const RadTensor* t) {
    if (!t || t->rank > RAD_MAX_RANK) return false;
    for (uint32_t d = 0; d < t->rank; ++d) {
        if (t->shape[d] > 1) {
            if (t->stride[d] <= 0) return false;
        } else if (t->stride[d] < 0) {
            return false;
        }
    }
    return true;
}

static inline int bw_check_mat_heads_strides(const RadTensor* t, int64_t rows, int64_t heads,
                                             int64_t cols_per_head, int64_t* rs_out,
                                             int64_t* hs_out, int64_t* ds_out) {
    if (!t || !bw_dt_aligned(t)) return RAD_E_STRIDE;
    if (t->rank < 1 || t->rank > 3) return RAD_E_SHAPE;
    int64_t row_w = 0, need = 0;
    if (!bw_mul_i64_ok(heads, cols_per_head, &row_w) || !bw_mul_i64_ok(rows, row_w, &need))
        return RAD_E_SHAPE;
    int64_t ds = 1, hs = 0, rs = 0;
    if (t->rank == 1) {
        if (t->shape[0] < need) return RAD_E_SHAPE;
        ds = t->stride[0];
        if (ds <= 0) return RAD_E_STRIDE;
        if (!bw_mul_i64_ok(cols_per_head, ds, &hs) || !bw_mul_i64_ok(row_w, ds, &rs))
            return RAD_E_SHAPE;
    } else if (t->rank == 2) {
        /* Allow wider rank-2 projections (e.g. Qwen4 QsaIndexer::op_qprep [T, (heads + 1) * hd]). */
        if (t->shape[0] < rows || t->shape[1] < row_w) return RAD_E_SHAPE;
        ds = t->stride[1];
        rs = t->stride[0];
        if (ds <= 0 || rs < 0) return RAD_E_STRIDE;
        int64_t min_rs = 0;
        if (!bw_mul_i64_ok(cols_per_head, ds, &hs) || !bw_mul_i64_ok(row_w, ds, &min_rs))
            return RAD_E_SHAPE;
        if (rows > 1 && rs < min_rs) return RAD_E_STRIDE;
    } else { /* t->rank == 3 */
        if (t->shape[0] < rows || t->shape[1] != heads || t->shape[2] != cols_per_head)
            return RAD_E_SHAPE;
        ds = t->stride[2];
        rs = t->stride[0];
        if (ds <= 0 || rs < 0) return RAD_E_STRIDE;
        int64_t min_hs = 0, min_rs = 0;
        if (!bw_mul_i64_ok(cols_per_head, ds, &min_hs)) return RAD_E_SHAPE;
        if (heads > 1) {
            hs = t->stride[1];
            if (hs < min_hs) return RAD_E_STRIDE;
            if (!bw_mul_i64_ok(heads, hs, &min_rs)) return RAD_E_SHAPE;
        } else {
            /* Size-1 head axis (e.g. MLA n_head_kv == 1): h is always 0, stride[1] may be 0. */
            hs = 0;
            min_rs = min_hs;
        }
        if (rows > 1 && rs < min_rs) return RAD_E_STRIDE;
    }
    *rs_out = rs;
    *hs_out = hs;
    *ds_out = ds;
    return RAD_OK;
}

__device__ __forceinline__ int32_t bw_kv_stream_claim(
    int32_t* __restrict__ res, int32_t* __restrict__ slot_block, int64_t blk) {
    const int32_t b32 = static_cast<int32_t>(blk);
    const int32_t own = atomicCAS(&slot_block[blk], -1, b32);
    if (own != -1 && own != b32) return res[blk];
    const int32_t r = atomicCAS(&res[blk], -1, b32);
    if (r == -1 || r == b32) return b32;
    if (own == -1) atomicCAS(&slot_block[blk], b32, -1);
    return r;
}

/* Warp-uniform ABI-52 residency lookup + identity claim.
 * Fast path: already resident (`res[blk] >= 0`) or `off == 0` or contiguous `smap[tok - off]`.
 * Fallback: warp-parallel coalesced scan over `smap[0..rows)` so non-contiguous / out-of-order /
 * padded batches that open `blk` in the same launch NEVER miss the identity claim and leave stale
 * VRAM bytes in `kv_cache[blk]`. */
__device__ __forceinline__ int32_t bw_kv_stream_resolve_slot_warp(
    int32_t* __restrict__ res, int32_t* __restrict__ slot_block,
    const void* slot_mapping, const bw::TensorView& sm_v,
    int64_t rows, int64_t r, int64_t slot, int64_t blk, int64_t off, int64_t slots, int lane) {
    int32_t rs = -1;
    if (lane == 0) rs = res[blk];
    rs = __shfl_sync(0xffffffffu, rs, 0);
    if ((rs >= 0 && static_cast<int64_t>(rs) < slots) || !slot_block || blk >= slots) return rs;

    const int64_t base_slot = slot - off;
    bool first = (off == 0);
    if (!first && r >= off && (r - off) < rows) {
        int match0 = 0;
        if (lane == 0) {
            match0 = (bw::ld_int(sm_v.dtype, slot_mapping, bw::offlin(sm_v, r - off)) == base_slot) ? 1 : 0;
        }
        first = (__shfl_sync(0xffffffffu, match0, 0) != 0);
    }
    if (!first) {
        for (int64_t base = 0; base < rows; base += 32) {
            const int64_t t = base + lane;
            const bool match = (t < rows) &&
                               (bw::ld_int(sm_v.dtype, slot_mapping, bw::offlin(sm_v, t)) == base_slot);
            if (__any_sync(0xffffffffu, match)) {
                first = true;
                break;
            }
        }
    }
    if (!first) return rs;
    if (lane == 0) rs = bw_kv_stream_claim(res, slot_block, blk);
    return __shfl_sync(0xffffffffu, rs, 0);
}

/* Streamed BF16 / FP8_E4M3 KV store: 1 warp per (row, kv_head) for coalesced PCIe writes to
 * pinned host mirror + conditional write to VRAM ring slot when `res[blk] in [0, slots)`. */
__global__ __launch_bounds__(128, 4) void bw_kv_store_streamed_kernel(
    const void* k, const void* v,
    const void* slot_mapping, bw::TensorView sm_v,
    void* kv_cache, int32_t* res, void* host_kv, int32_t* slot_block,
    int64_t rows, int64_t n_head_kv, int64_t head_dim,
    int64_t block_size, int64_t blocks, int64_t slots,
    int64_t k_rs, int64_t k_hs, int64_t k_ds,
    int64_t v_rs, int64_t v_hs, int64_t v_ds,
    int64_t sb, int64_t sh, int64_t so,
    uint32_t kdt_in, uint32_t vdt_in, uint32_t kv_dt,
    float k_inv_scale, float v_inv_scale) {
    const int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (wid >= rows * n_head_kv) return;
    const int64_t h = wid % n_head_kv;
    const int64_t r = wid / n_head_kv;
    const int64_t slot = bw::ld_int(sm_v.dtype, slot_mapping, bw::offlin(sm_v, r));
    if (slot < 0) return;
    const int64_t blk = slot / block_size;
    if (blk >= blocks) return;
    const int64_t off = slot % block_size;

    const int32_t rs = bw_kv_stream_resolve_slot_warp(
        res, slot_block, slot_mapping, sm_v, rows, r, slot, blk, off, slots, lane);
    const bool resident = (rs >= 0 && static_cast<int64_t>(rs) < slots);
    const int64_t h_dst = blk * sb + h * sh + off * so;
    const int64_t c_dst = resident ? (static_cast<int64_t>(rs) * sb + h * sh + off * so) : 0;

    const int64_t kb = r * k_rs + h * k_hs;
    const int64_t vb = r * v_rs + h * v_hs;
    for (int64_t d = lane; d < head_dim; d += 32) {
        const float kv_val = bw::ld_dt(kdt_in, k, kb + d * k_ds) * k_inv_scale;
        const float vv_val = bw::ld_dt(vdt_in, v, vb + d * v_ds) * v_inv_scale;
        bw::st_dt(kv_dt, host_kv, h_dst + d,            kv_val);
        bw::st_dt(kv_dt, host_kv, h_dst + head_dim + d, vv_val);
        if (resident) {
            bw::st_dt(kv_dt, kv_cache, c_dst + d,            kv_val);
            bw::st_dt(kv_dt, kv_cache, c_dst + head_dim + d, vv_val);
        }
    }
}

/* Streamed INT8 KV store: 1 warp per (row, kv_head), quantizes K/V once and writes to pinned
 * host mirror always + VRAM ring slot when resident. */
__global__ __launch_bounds__(128, 4) void bw_kv_store_streamed_i8_kernel(
    const void* k, const void* v,
    const void* slot_mapping, bw::TensorView sm_v,
    uint8_t* kv_cache, int32_t* res, uint8_t* host_kv, int32_t* slot_block,
    int64_t rows, int64_t n_head_kv, int64_t head_dim,
    int64_t block_size, int64_t blocks, int64_t slots,
    int64_t k_rs, int64_t k_hs, int64_t k_ds,
    int64_t v_rs, int64_t v_hs, int64_t v_ds,
    int64_t sb, int64_t sh, int64_t so,
    uint32_t kdt_in, uint32_t vdt_in) {
    const int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (wid >= rows * n_head_kv) return;
    const int64_t h = wid % n_head_kv;
    const int64_t r = wid / n_head_kv;
    const int64_t slot = bw::ld_int(sm_v.dtype, slot_mapping, bw::offlin(sm_v, r));
    if (slot < 0) return;
    const int64_t blk = slot / block_size;
    if (blk >= blocks) return;
    const int64_t off = slot % block_size;

    const int32_t rs = bw_kv_stream_resolve_slot_warp(
        res, slot_block, slot_mapping, sm_v, rows, r, slot, blk, off, slots, lane);
    const bool resident = (rs >= 0 && static_cast<int64_t>(rs) < slots);
    uint8_t* const h_ptr = host_kv + blk * sb + h * sh + off * so;
    uint8_t* const c_ptr = resident ? (kv_cache + static_cast<int64_t>(rs) * sb + h * sh + off * so) : nullptr;

    for (int half = 0; half < 2; ++half) {
        const void* src     = (half == 0) ? k : v;
        const uint32_t sdt  = (half == 0) ? kdt_in : vdt_in;
        const int64_t rs_in = (half == 0) ? k_rs : v_rs;
        const int64_t hs_in = (half == 0) ? k_hs : v_hs;
        const int64_t ds_in = (half == 0) ? k_ds : v_ds;
        float am = 0.0f;
        for (int64_t d = lane; d < head_dim; d += 32) {
            am = fmaxf(am, fabsf(bw::ld_dt(sdt, src, r * rs_in + h * hs_in + d * ds_in)));
        }
        am = bw::warp_max_f32(am);
        const uint16_t hs = bw::f32_to_f16(fminf(am / 127.0f, 515.0f));
        const float sc = bw::f16_to_f32(hs);
        int8_t* const hc = reinterpret_cast<int8_t*>(h_ptr) + half * head_dim;
        int8_t* const cc = c_ptr ? (reinterpret_cast<int8_t*>(c_ptr) + half * head_dim) : nullptr;
        for (int64_t d = lane; d < head_dim; d += 32) {
            const float xv = bw::ld_dt(sdt, src, r * rs_in + h * hs_in + d * ds_in);
            const float q  = (sc > 0.0f) ? rintf(xv / sc) : 0.0f;
            const int8_t qc = static_cast<int8_t>(fminf(fmaxf(q, -127.0f), 127.0f));
            hc[d] = qc;
            if (cc) cc[d] = qc;
        }
        if (lane == 0) {
            const uint8_t b0 = static_cast<uint8_t>(hs & 0xFFu);
            const uint8_t b1 = static_cast<uint8_t>(hs >> 8);
            h_ptr[2 * head_dim + 2 * half]     = b0;
            h_ptr[2 * head_dim + 2 * half + 1] = b1;
            if (c_ptr) {
                c_ptr[2 * head_dim + 2 * half]     = b0;
                c_ptr[2 * head_dim + 2 * half + 1] = b1;
            }
        }
    }
}

/* X-07 rotated INT8 latent row (`rope_dim > 0`, `kv_heads == 1`, e.g. HyV4-Flash MLA):
 * Layout per token row: [L int8 codes][L/128 f32 scales][R bf16 rope], where L = 2*head_dim - R,
 * matching libref/ref_attn.cpp::kv_row_i8_put and libgeneric/gen_model_kv_rope.hip bit-for-bit.
 * 128 threads (4 warps) per token row; each warp rotates 128-element chunks via bw_kvr::fwht<128>
 * (zero stack/spills on both sm_89 and sm_120). */
template <bool STREAMED>
__global__ __launch_bounds__(128, 4) void bw_kv_store_i8_row_kernel(
    const void* k, const void* v,
    const void* slot_mapping, bw::TensorView sm_v,
    uint8_t* kv_cache, int32_t* res, uint8_t* host_kv, int32_t* slot_block,
    int64_t rows, int64_t head_dim, int64_t L, int64_t R,
    int64_t block_size, int64_t blocks, int64_t slots,
    int64_t k_rs, int64_t k_ds, int64_t v_rs, int64_t v_ds,
    int64_t sb, int64_t so, uint32_t kdt_in, uint32_t vdt_in) {
    constexpr int64_t kBlk = 128;
    constexpr float kRotScale = 0.08838834764831844f; /* 1 / sqrt(128) */
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const int64_t slot = bw::ld_int(sm_v.dtype, slot_mapping, bw::offlin(sm_v, r));
    if (slot < 0) return;
    const int64_t blk = slot / block_size;
    if (blk >= blocks) return;
    const int64_t off = slot % block_size;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    uint8_t* p0 = nullptr;
    uint8_t* p1 = nullptr;
    if constexpr (STREAMED) {
        __shared__ int32_t s_rs;
        if (wid == 0) {
            const int32_t rs = bw_kv_stream_resolve_slot_warp(
                res, slot_block, slot_mapping, sm_v, rows, r, slot, blk, off, slots, lane);
            if (lane == 0) s_rs = rs;
        }
        __syncthreads();
        const int32_t rs = s_rs;
        p0 = host_kv + blk * sb + off * so;
        if (rs >= 0 && static_cast<int64_t>(rs) < slots) {
            p1 = kv_cache + static_cast<int64_t>(rs) * sb + off * so;
        }
    } else {
        p0 = kv_cache + blk * sb + off * so;
    }

    auto ld_col = [&](int64_t c) -> float {
        return (c < head_dim)
                   ? bw::ld_dt(kdt_in, k, r * k_rs + c * k_ds)
                   : bw::ld_dt(vdt_in, v, r * v_rs + (c - head_dim) * v_ds);
    };

    const int64_t n_chunks = L / kBlk;
    for (int64_t b = wid; b < n_chunks; b += 4) {
        const int64_t c0 = b * kBlk + static_cast<int64_t>(lane) * 4;
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = ld_col(c0 + j);
        bw_kvr::fwht<128>(x, lane);
        float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
        m = bw::warp_max_f32(m);
        const bool live = (m > 0.0f && m < 3.402823466e38f);
        const float qsc = m * (1.0f / 127.0f);
        const float inv = live ? (1.0f / qsc) : 0.0f;
        uint32_t packed = 0u;
        if (live) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = static_cast<int>(rintf(fminf(fmaxf(x[j] * inv, -127.0f), 127.0f)));
                packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q))) << (8 * j));
            }
        }
        const int64_t code_off = b * kBlk + static_cast<int64_t>(lane) * 4;
        *reinterpret_cast<uint32_t*>(p0 + code_off) = packed;
        if (p1) *reinterpret_cast<uint32_t*>(p1 + code_off) = packed;
        if (lane == 0) {
            const float sc = live ? (qsc * kRotScale) : 1.0f;
            const int64_t sc_off = L + 4 * b;
            *reinterpret_cast<float*>(p0 + sc_off) = sc;
            if (p1) *reinterpret_cast<float*>(p1 + sc_off) = sc;
        }
    }
    const int64_t rope_off = L + 4 * n_chunks;
    for (int64_t i = tid; i < R; i += 128) {
        const uint16_t bf = bw::f32_to_bf16(ld_col(L + i));
        *reinterpret_cast<uint16_t*>(p0 + rope_off + 2 * i) = bf;
        if (p1) *reinterpret_cast<uint16_t*>(p1 + rope_off + 2 * i) = bf;
    }
}

/* Streamed Hadamard-rotated i4r / i6r / OMNI-ONLY i6-4r KV store: 1 warp per (row, kv_head, half)
 * (K and V in parallel, 4 warps/CTA) so each warp keeps only one half's pointers live across
 * quant<HD, BITS> (0 B stack frame / 0 B spills on BOTH sm_89 and sm_120 even at HD=512).
 * Quantizes once and writes to pinned host mirror always + VRAM ring slot when resident.
 * Strictly 4-byte aligned (NO uint2!) across HD in {32, 64, 128, 256, 512}. */
template <int HD, int K_BITS, int V_BITS>
__global__ __launch_bounds__(128, (HD == 512) ? 2 : 4) void bw_kv_store_streamed_rot_kernel(
    const void* k, const void* v,
    const void* slot_mapping, bw::TensorView sm_v,
    uint8_t* kv_cache, int32_t* res, uint8_t* host_kv, int32_t* slot_block,
    int64_t rows, int64_t n_head_kv,
    int64_t block_size, int64_t blocks, int64_t slots,
    int64_t k_rs, int64_t k_hs, int64_t k_ds,
    int64_t v_rs, int64_t v_hs, int64_t v_ds,
    int64_t sb, int64_t sh, int64_t so,
    uint32_t kdt_in, uint32_t vdt_in,
    int rot_mask, float wht_norm) {
    constexpr int VPL = HD / 32;
    const int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (wid >= rows * n_head_kv * 2) return;
    const int half    = static_cast<int>(wid & 1);
    const int64_t wh  = wid >> 1;
    const int64_t h   = wh % n_head_kv;
    const int64_t r   = wh / n_head_kv;
    const int64_t slot = bw::ld_int(sm_v.dtype, slot_mapping, bw::offlin(sm_v, r));
    if (slot < 0) return;

    const int64_t blk = slot / block_size;
    if (blk >= blocks) return;
    const int64_t off = slot % block_size;

    const int32_t rs = bw_kv_stream_resolve_slot_warp(
        res, slot_block, slot_mapping, sm_v, rows, r, slot, blk, off, slots, lane);
    const bool resident = (rs >= 0 && static_cast<int64_t>(rs) < slots);
    uint8_t* const h_ptr = host_kv + blk * sb + h * sh + off * so;
    uint8_t* const c_ptr = resident ? (kv_cache + static_cast<int64_t>(rs) * sb + h * sh + off * so) : nullptr;

    const void* const src = half ? v : k;
    const uint32_t sdt    = half ? vdt_in : kdt_in;
    const int64_t base    = r * (half ? v_rs : k_rs) + h * (half ? v_hs : k_hs);
    const int64_t ds      = half ? v_ds : k_ds;
    float x[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const int64_t d = static_cast<int64_t>(lane * VPL + j);
        x[j] = bw::ld_dt(sdt, src, base + d * ds);
    }
    if (half == 0) {
        bw_kvr::store_head_kv<HD, K_BITS, V_BITS, 0>(x, lane, wht_norm, rot_mask & 1, h_ptr, c_ptr);
    } else {
        bw_kvr::store_head_kv<HD, K_BITS, V_BITS, 1>(x, lane, wht_norm, (rot_mask >> 1) & 1, h_ptr, c_ptr);
    }
}

static inline bool bw_rot_bits_valid(int k_bits, int v_bits) {
    if ((k_bits == 4 && v_bits == 4) || (k_bits == 6 && v_bits == 6)) return true;
#ifdef RAD_OMNI_ONLY
    /* OMNI-ONLY — DO NOT UPSTREAM: asymmetric 6-bit K / 4-bit V rotated KV (i6-4r). */
    if (k_bits == 6 && v_bits == 4) return true;
#endif
    return false;
}

static inline int bw_launch_kv_store_rot_streamed(
    const void* k_data, uint32_t k_dt, int64_t k_rs, int64_t k_hs, int64_t k_ds,
    const void* v_data, uint32_t v_dt, int64_t v_rs, int64_t v_hs, int64_t v_ds,
    const RadTensor* smap, uint8_t* kv_data, int32_t* res_data, uint8_t* host_data,
    int32_t* slot_block_data,
    int64_t rows, int64_t nk, int64_t hd, int64_t bs, int64_t blocks, int64_t slots,
    int64_t sb, int64_t sh, int64_t so, int k_bits, int v_bits, cudaStream_t cs) {
    if (!bw_rot_bits_valid(k_bits, v_bits)) return RAD_E_DTYPE;
    if (bs <= 0 || blocks <= 0 || slots <= 0) return RAD_E_SHAPE;
    const int64_t smap_len = smap ? rad_tensor_numel(smap) : 0;
    if (rows > smap_len) rows = smap_len;
    if (rows <= 0 || nk <= 0) return RAD_OK;
    const int rot_mask = rad_kv_i4r_rot_mask();
    const float wht_norm = rad_kv_i4r_norm(static_cast<int>(hd));
    int64_t n_warps = 0, n_threads = 0;
    if (!bw_mul_i64_ok(rows, nk, &n_warps) || !bw_mul_i64_ok(n_warps, 2, &n_warps) ||
        !bw_mul_i64_ok(n_warps, 32, &n_threads) || n_threads > INT64_MAX - 127)
        return RAD_E_SHAPE;
    const int64_t grid_i64 = (n_threads + 127) / 128;
    if (!bw::grid_fits_1d(grid_i64)) return RAD_E_SHAPE;
    const unsigned grid = static_cast<unsigned>(grid_i64);
    const bw::TensorView sm_v = bw::make_view(smap);
#ifdef RAD_OMNI_ONLY
#define BW_DISP_KVRS_OMNI(H) \
    else if (k_bits == 6 && v_bits == 4) { \
        bw_kv_store_streamed_rot_kernel<H, 6, 4><<<grid, 128, 0, cs>>>( \
            k_data, v_data, smap->data, sm_v, kv_data, res_data, host_data, slot_block_data, \
            rows, nk, bs, blocks, slots, k_rs, k_hs, k_ds, v_rs, v_hs, v_ds, \
            sb, sh, so, k_dt, v_dt, rot_mask, wht_norm); \
    }
#else
#define BW_DISP_KVRS_OMNI(H)
#endif
#define BW_DISP_KVRS(H) \
    if (k_bits == 6 && v_bits == 6) { \
        bw_kv_store_streamed_rot_kernel<H, 6, 6><<<grid, 128, 0, cs>>>( \
            k_data, v_data, smap->data, sm_v, kv_data, res_data, host_data, slot_block_data, \
            rows, nk, bs, blocks, slots, k_rs, k_hs, k_ds, v_rs, v_hs, v_ds, \
            sb, sh, so, k_dt, v_dt, rot_mask, wht_norm); \
    } BW_DISP_KVRS_OMNI(H) else { \
        bw_kv_store_streamed_rot_kernel<H, 4, 4><<<grid, 128, 0, cs>>>( \
            k_data, v_data, smap->data, sm_v, kv_data, res_data, host_data, slot_block_data, \
            rows, nk, bs, blocks, slots, k_rs, k_hs, k_ds, v_rs, v_hs, v_ds, \
            sb, sh, so, k_dt, v_dt, rot_mask, wht_norm); \
    }
    switch (hd) {
        case 32:  BW_DISP_KVRS(32);  break;
        case 64:  BW_DISP_KVRS(64);  break;
        case 128: BW_DISP_KVRS(128); break;
        case 256: BW_DISP_KVRS(256); break;
        case 512: BW_DISP_KVRS(512); break;
        default:  return RAD_E_SHAPE;
    }
#undef BW_DISP_KVRS
#undef BW_DISP_KVRS_OMNI
    return bw::check_cuda(cudaGetLastError());
}

static inline int bw_launch_kv_store_rot(
    const void* k_data, uint32_t k_dt, int64_t k_rs, int64_t k_hs, int64_t k_ds,
    const void* v_data, uint32_t v_dt, int64_t v_rs, int64_t v_hs, int64_t v_ds,
    const RadTensor* smap, uint8_t* kv_data,
    int64_t rows, int64_t nk, int64_t hd, int64_t bs, int64_t n_blocks,
    int64_t sb, int64_t sh, int64_t so, int k_bits, int v_bits, cudaStream_t cs) {
    if (!bw_rot_bits_valid(k_bits, v_bits)) return RAD_E_DTYPE;
    if (bs <= 0 || n_blocks <= 0) return RAD_E_SHAPE;
    const int64_t smap_len = smap ? rad_tensor_numel(smap) : 0;
    if (rows > smap_len) rows = smap_len;
    if (rows <= 0 || nk <= 0) return RAD_OK;
    const int rot_mask = rad_kv_i4r_rot_mask();
    const float wht_norm = rad_kv_i4r_norm(static_cast<int>(hd));
    const int64_t n_warps = rows * nk;
    const int64_t grid_i64 = (n_warps * 32 + 127) / 128;
    if (!bw::grid_fits_1d(grid_i64)) return RAD_E_SHAPE;
    const unsigned grid = static_cast<unsigned>(grid_i64);
    const bw::TensorView sm_v = bw::make_view(smap);
#ifdef RAD_OMNI_ONLY
#define BW_DISP_KVR_OMNI(H) \
    else if (k_bits == 6 && v_bits == 4) { \
        bw_kv_store_rot_kernel<H, 6, 4><<<grid, 128, 0, cs>>>( \
            k_data, v_data, smap->data, sm_v, kv_data, rows, nk, bs, n_blocks, \
            k_rs, k_hs, k_ds, v_rs, v_hs, v_ds, sb, sh, so, k_dt, v_dt, rot_mask, wht_norm); \
    }
#else
#define BW_DISP_KVR_OMNI(H)
#endif
#define BW_DISP_KVR(H) \
    if (k_bits == 6 && v_bits == 6) { \
        bw_kv_store_rot_kernel<H, 6, 6><<<grid, 128, 0, cs>>>( \
            k_data, v_data, smap->data, sm_v, kv_data, rows, nk, bs, n_blocks, \
            k_rs, k_hs, k_ds, v_rs, v_hs, v_ds, sb, sh, so, k_dt, v_dt, rot_mask, wht_norm); \
    } BW_DISP_KVR_OMNI(H) else { \
        bw_kv_store_rot_kernel<H, 4, 4><<<grid, 128, 0, cs>>>( \
            k_data, v_data, smap->data, sm_v, kv_data, rows, nk, bs, n_blocks, \
            k_rs, k_hs, k_ds, v_rs, v_hs, v_ds, sb, sh, so, k_dt, v_dt, rot_mask, wht_norm); \
    }
    switch (hd) {
        case 32:  BW_DISP_KVR(32);  break;
        case 64:  BW_DISP_KVR(64);  break;
        case 128: BW_DISP_KVR(128); break;
        case 256: BW_DISP_KVR(256); break;
        case 512: BW_DISP_KVR(512); break;
        default:  return RAD_E_SHAPE;
    }
#undef BW_DISP_KVR
#undef BW_DISP_KVR_OMNI
    return bw::check_cuda(cudaGetLastError());
}

}  /* namespace */

extern "C" int bw_rad_rope(const RadArgs* a, RadStream s) {
    const RadTensor* qkv = rad_arg_in(a, 0);
    const RadTensor* pos = rad_arg_in(a, 1);
    if (!qkv || !pos) return RAD_E_INVAL;
    if (!bw::is_float_dt(qkv->dtype)) return RAD_E_DTYPE;

    RopeCfg cfg {};
    cfg.head_dim      = rad_args_geti_or(a, "head_dim", 0);
    cfg.n_head        = rad_args_geti_or(a, "n_head", 0);
    cfg.n_head_kv     = rad_args_geti_or(a, "n_head_kv", 0);
    int64_t rot       = rad_args_geti_or(a, "rotary_dim", cfg.head_dim);
    cfg.rotary_offset = rad_args_geti_or(a, "rotary_offset", 0);
    cfg.inverse       = static_cast<int>(rad_args_geti_or(a, "inverse", 0));
    cfg.theta         = static_cast<float>(rad_args_getf_or(a, "theta", 10000.0));
    cfg.rscale        = static_cast<float>(rad_args_getf_or(a, "scale", 1.0));

    if (cfg.head_dim <= 0 || cfg.n_head <= 0 || cfg.n_head_kv < 0 ||
        rot <= 0 || rot > cfg.head_dim || (rot & 1))
        return RAD_E_SHAPE;
    if (cfg.inverse != 0 && cfg.inverse != 1) return RAD_E_INVAL;

    const char* mode_s = rad_args_gets_or(a, "mode", "neox");
    if (std::strcmp(mode_s, "neox") == 0)        cfg.mode = BW_ROPE_NEOX;
    else if (std::strcmp(mode_s, "gptj") == 0)   cfg.mode = BW_ROPE_GPTJ;
    else if (std::strcmp(mode_s, "mrope") == 0)  cfg.mode = BW_ROPE_MROPE;
    else if (std::strcmp(mode_s, "imrope") == 0) cfg.mode = BW_ROPE_IMROPE;
    else if (std::strcmp(mode_s, "axial") == 0)  cfg.mode = BW_ROPE_AXIAL;
    else                                         return RAD_E_UNSUPPORTED;

    const char* lad = rad_args_gets_or(a, "ladder", nullptr);
    if (!lad || std::strcmp(lad, "rotary") == 0) {
        cfg.den = rot;
    } else if (std::strcmp(lad, "head") == 0) {
        cfg.den = cfg.head_dim;
    } else {
        return RAD_E_UNSUPPORTED;
    }

    const char* secs = rad_args_gets_or(a, "sections", nullptr);
    if (secs && *secs) {
        const char* p = secs;
        while (*p && cfg.n_sections < 8) {
            char* end = nullptr;
            const long long v = std::strtoll(p, &end, 10);
            if (end == p) break;
            if (v <= 0) return RAD_E_SHAPE;
            cfg.sections[cfg.n_sections++] = v;
            p = end;
            while (*p == ',' || *p == ' ') ++p;
        }
    }

    /* Derive active token rows strictly from `positions` operand (never band ceiling `M`). */
    cfg.multi = (pos->rank >= 2) ? 1 : 0;
    const int64_t n_comp = cfg.multi ? pos->shape[0] : 1;
    cfg.rows = cfg.multi ? pos->shape[1] : rad_tensor_numel(pos);
    if (cfg.multi) {
        if (cfg.mode == BW_ROPE_NEOX || cfg.mode == BW_ROPE_GPTJ || cfg.n_sections <= 0)
            return RAD_E_SHAPE;
        const int64_t need = (cfg.mode == BW_ROPE_IMROPE) ? 3 : cfg.n_sections;
        if (n_comp < need || n_comp > 8) return RAD_E_SHAPE;
    }

    cfg.nfreq = rot / 2;
    if (cfg.rotary_offset < 0 || cfg.rotary_offset + rot > cfg.head_dim) return RAD_E_SHAPE;
    if (cfg.den == cfg.head_dim && rot < cfg.head_dim && cfg.rotary_offset != 0) return RAD_E_SHAPE;
    if (cfg.den == cfg.head_dim && rot < cfg.head_dim && !cfg.multi && cfg.mode == BW_ROPE_NEOX) {
        rot = cfg.head_dim;
    }
    cfg.rot = rot;

    if (cfg.multi && (cfg.mode == BW_ROPE_MROPE || cfg.mode == BW_ROPE_AXIAL) && cfg.n_sections > 0) {
        int64_t total_sec = 0;
        for (int c = 0; c < cfg.n_sections; ++c) total_sec += cfg.sections[c];
        if (total_sec != cfg.rot / 2) return RAD_E_SHAPE;
    }

    cfg.yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(cfg.yarn)) return RAD_E_INVAL;
    if (cfg.yarn.factor != 0.0f && (cfg.mode == BW_ROPE_AXIAL || cfg.rscale != 1.0f))
        return RAD_E_UNSUPPORTED;

    cfg.l3 = rad_llama3_args(a);
    if (!rad_llama3_valid(cfg.l3) || (cfg.l3.factor != 0.0f && cfg.yarn.factor != 0.0f))
        return RAD_E_INVAL;
    if (cfg.l3.factor != 0.0f && (cfg.mode == BW_ROPE_AXIAL || cfg.multi))
        return RAD_E_UNSUPPORTED;

    const int64_t width = (cfg.n_head + 2 * cfg.n_head_kv) * cfg.head_dim;
    if (cfg.rows <= 0 || rad_tensor_numel(qkv) < cfg.rows * width) return RAD_E_SHAPE;

    cfg.qkv_rs = bw::row_stride(qkv, width);
    cfg.qkv_ds = (qkv->rank > 0) ? qkv->stride[qkv->rank - 1] : 1;
    cfg.dt     = qkv->dtype;
    cfg.pos_dt = pos->dtype;
    cfg.pos_cs = cfg.multi ? pos->stride[0] : 0;
    cfg.pos_ms = cfg.multi ? pos->stride[1] : 0;
    cfg.pos_v  = bw::make_view(pos);

    const int64_t total = cfg.rows * (cfg.n_head + cfg.n_head_kv) * (cfg.rot / 2);
    if (total <= 0) return RAD_OK;
    bw::drain_stale_error("bw_rope");
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    bw_rope_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(qkv->data, pos->data, cfg);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_kv_store(const RadArgs* a, RadStream s) {
    const RadTensor* k    = rad_arg_in(a, 0);
    const RadTensor* v    = rad_arg_in(a, 1);
    const RadTensor* smap = rad_arg_in(a, 2);
    const RadTensor* kv   = rad_arg_in(a, 3);
    if (!k || !v || !smap || !kv) return RAD_E_INVAL;
    if (!bw::is_float_dt(k->dtype) || !bw::is_float_dt(v->dtype)) return RAD_E_DTYPE;
    const int k_bits = rad_kvr_k_bits(kv->dtype);
    const int v_bits = rad_kvr_v_bits(kv->dtype);
    const bool is_rot = (k_bits != 0);
    if (is_rot && !bw_rot_bits_valid(k_bits, v_bits)) return RAD_E_DTYPE;
    if (!bw::is_float_dt(kv->dtype) && kv->dtype != RAD_F8E4M3 && kv->dtype != RAD_I8 && !is_rot)
        return RAD_E_DTYPE;
    if (const char* kvd = rad_args_gets_or(a, "kv_dtype", nullptr)) {
        if (*kvd) {
            const uint32_t want = rad_dtype_parse(kvd);
            if (want == static_cast<uint32_t>(RAD_DT_INVALID) || want != kv->dtype) return RAD_E_DTYPE;
        }
    }

    const int64_t hd = rad_args_geti_or(a, "head_dim", 0);
    const int64_t nk = rad_args_geti_or(a, "n_head_kv", 0);
    const int64_t bs = rad_args_geti_or(a, "block_size", 16);
    const int64_t rope_dim = rad_args_geti_or(a, "rope_dim", 0);
    if (rope_dim < 0) return RAD_E_SHAPE;
    if (rope_dim > 0) {
        if (kv->dtype != RAD_I8) return RAD_E_DTYPE;
        if (!bw::is_int_dt(smap->dtype)) return RAD_E_DTYPE;
        if (nk != 1) return RAD_E_UNSUPPORTED;
        if (hd <= 0 || hd > (INT64_MAX / 4) || bs <= 0 || (rope_dim & 1) || rope_dim >= 2 * hd)
            return RAD_E_SHAPE;
        const int64_t L = 2 * hd - rope_dim;
        if (L <= 0 || (L % 128) != 0) return RAD_E_SHAPE;
        const int64_t row_bytes = L + 4 * (L / 128) + 2 * rope_dim;
        if (kv->rank != 4 || kv->shape[1] != 1 || kv->shape[2] != bs ||
            kv->shape[3] != row_bytes || kv->stride[3] != 1)
            return RAD_E_SHAPE;
        const int64_t n_blocks = kv->shape[0];
        const int64_t so = kv->stride[2];
        const int64_t sb = kv->stride[0];
        if (n_blocks <= 0) return RAD_E_SHAPE;
        if (so < 0 || sb < 0 || (bs > 1 && so < row_bytes)) return RAD_E_STRIDE;
        int64_t min_sb = row_bytes;
        if (bs > 1 && !bw_mul_i64_ok(bs, so, &min_sb)) return RAD_E_SHAPE;
        if ((n_blocks > 1 && sb < min_sb) || (so & 3) != 0 || (sb & 3) != 0 ||
            (reinterpret_cast<uintptr_t>(kv->data) & 3u) != 0u)
            return RAD_E_STRIDE;
        if (!bw_dt_aligned(smap) || !bw_check_positive_strides(smap)) return RAD_E_STRIDE;
        const int64_t rows = rad_tensor_numel(smap);
        if (rows <= 0) return RAD_E_SHAPE;
        int64_t k_rs = 0, k_hs = 0, k_ds = 0, v_rs = 0, v_hs = 0, v_ds = 0;
        const int krc = bw_check_mat_heads_strides(k, rows, 1, hd, &k_rs, &k_hs, &k_ds);
        if (krc != RAD_OK) return krc;
        const int vrc = bw_check_mat_heads_strides(v, rows, 1, hd, &v_rs, &v_hs, &v_ds);
        if (vrc != RAD_OK) return vrc;
        if (!bw::grid_fits_1d(rows)) return RAD_E_SHAPE;
        bw::drain_stale_error("bw_kv_store");
        bw_kv_store_i8_row_kernel<false><<<static_cast<unsigned>(rows), 128, 0, bw::to_cuda_stream(s)>>>(
            k->data, v->data, smap->data, bw::make_view(smap),
            static_cast<uint8_t*>(kv->data), nullptr, nullptr, nullptr,
            rows, hd, L, rope_dim, bs, n_blocks, n_blocks,
            k_rs, k_ds, v_rs, v_ds, sb, so, k->dtype, v->dtype);
        return bw::check_cuda(cudaGetLastError());
    }
    if (is_rot && !rad_kv_i4r_hd_ok(hd)) return RAD_E_SHAPE;
    /* Derive active rows strictly from `slot_mapping` operand (never band ceiling `M`). */
    const int64_t rows = rad_tensor_numel(smap);
    const int64_t row_w = nk * hd;
    if (hd <= 0 || nk <= 0 || bs <= 0 || rows <= 0 ||
        rad_tensor_numel(k) < rows * row_w || rad_tensor_numel(v) < rows * row_w)
        return RAD_E_SHAPE;

    const int64_t k_rs = bw::row_stride(k, row_w);
    const int64_t v_rs = bw::row_stride(v, row_w);
    const int64_t k_ds = (k->rank > 0) ? k->stride[k->rank - 1] : 1;
    const int64_t v_ds = (v->rank > 0) ? v->stride[v->rank - 1] : 1;
    const int64_t k_hs = (k->rank >= 3) ? k->stride[k->rank - 2] : (hd * k_ds);
    const int64_t v_hs = (v->rank >= 3) ? v->stride[v->rank - 2] : (hd * v_ds);

    const int64_t row_el = is_rot ? rad_kvr_row_bytes_kv(hd, k_bits, v_bits)
                         : (kv->dtype == RAD_I8 ? (2 * hd + 4) : (2 * hd));
    const int64_t sd = (kv->rank == 4) ? kv->stride[3] : 1;
    if ((kv->dtype == RAD_I8 || is_rot) && sd != 1) return RAD_E_STRIDE;
    const int64_t so = (kv->rank == 4) ? kv->stride[2] : row_el;
    const int64_t sh = (kv->rank == 4) ? kv->stride[1] : bs * so;
    const int64_t sb = (kv->rank == 4) ? kv->stride[0] : nk * sh;
    if (is_rot && ((so & 3) != 0 || (sh & 3) != 0 || (sb & 3) != 0 ||
                   (reinterpret_cast<uintptr_t>(kv->data) & 3u) != 0u))
        return RAD_E_STRIDE;
    if (kv->rank == 4 && (kv->shape[1] < nk || kv->shape[2] < bs || kv->shape[3] < row_el))
        return RAD_E_SHAPE;
    const int64_t blk_el = nk * bs * row_el;
    const int64_t n_blocks = (kv->rank == 4) ? kv->shape[0] : (blk_el > 0 ? rad_tensor_numel(kv) / blk_el : 0);
    if (n_blocks <= 0) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_kv_store");
    if (is_rot) {
        return bw_launch_kv_store_rot(
            k->data, k->dtype, k_rs, k_hs, k_ds,
            v->data, v->dtype, v_rs, v_hs, v_ds,
            smap, static_cast<uint8_t*>(kv->data),
            rows, nk, hd, bs, n_blocks, sb, sh, so, k_bits, v_bits, bw::to_cuda_stream(s));
    }
    if (kv->dtype == RAD_I8) {
        const int64_t n_warps  = rows * nk;
        const int64_t grid_i64 = (n_warps * 32 + 255) / 256;
        if (!bw::grid_fits_1d(grid_i64)) return RAD_E_SHAPE;
        const unsigned grid    = static_cast<unsigned>(grid_i64);
        bw_kv_store_i8_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            k->data, v->data, smap->data, bw::make_view(smap),
            static_cast<uint8_t*>(kv->data),
            rows, nk, hd, bs, n_blocks, k_rs, k_hs, k_ds, v_rs, v_hs, v_ds, sb, sh, so, k->dtype, v->dtype);
    } else {
        /* Apply k_scale/v_scale ONLY for FP8 E4M3 KV caches (libref/ref_attn.cpp:952-954). */
        float k_inv = 1.0f, v_inv = 1.0f;
        if (kv->dtype == RAD_F8E4M3) {
            const float ks = static_cast<float>(rad_args_getf_or(a, "k_scale", 1.0));
            const float vs = static_cast<float>(rad_args_getf_or(a, "v_scale", 1.0));
            if (ks > 0.0f) k_inv = 1.0f / ks;
            if (vs > 0.0f) v_inv = 1.0f / vs;
        }
        const int64_t total    = rows * nk * hd;
        const int64_t grid_i64 = (total + 255) / 256;
        if (!bw::grid_fits_1d(grid_i64)) return RAD_E_SHAPE;
        const unsigned grid    = static_cast<unsigned>(grid_i64);
        bw_kv_store_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            k->data, v->data, smap->data, bw::make_view(smap), kv->data,
            rows, nk, hd, bs, n_blocks, k_rs, k_hs, k_ds, v_rs, v_hs, v_ds, sb, sh, so, sd,
            k->dtype, v->dtype, kv->dtype, k_inv, v_inv);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_kv_store_streamed(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* k    = rad_arg_in(a, 0);
    const RadTensor* v    = rad_arg_in(a, 1);
    const RadTensor* smap = rad_arg_in(a, 2);
    const RadTensor* kv   = rad_arg_in(a, 3);
    const RadTensor* res  = rad_arg_in(a, 4);
    const RadTensor* host = rad_arg_in(a, 5);
    const RadTensor* sblk = (a->n_t > 6) ? rad_arg_in(a, 6) : nullptr; /* ABI-52 optional slot_block */
    if (!k || !v || !smap || !kv || !res || !host) return RAD_E_INVAL;

    if (!bw::is_float_dt(k->dtype) || !bw::is_float_dt(v->dtype)) return RAD_E_DTYPE;
    if (!bw::is_int_dt(smap->dtype)) return RAD_E_DTYPE;
    if (res->dtype != RAD_I32 || host->dtype != RAD_U8) return RAD_E_DTYPE;
    if (sblk && sblk->dtype != RAD_I32) return RAD_E_DTYPE;

    const int k_bits = rad_kvr_k_bits(kv->dtype);
    const int v_bits = rad_kvr_v_bits(kv->dtype);
    const bool is_rot = (k_bits != 0);
    if (kv->dtype != RAD_BF16 && kv->dtype != RAD_F8E4M3 && kv->dtype != RAD_I8 &&
        !bw_rot_bits_valid(k_bits, v_bits)) {
        return RAD_E_UNSUPPORTED;
    }
    if (const char* kvd = rad_args_gets_or(a, "kv_dtype", nullptr)) {
        if (*kvd) {
            const uint32_t want = rad_dtype_parse(kvd);
            if (want == static_cast<uint32_t>(RAD_DT_INVALID) || want != kv->dtype) return RAD_E_DTYPE;
        }
    }

    const int64_t hd = rad_args_geti_or(a, "head_dim", (k->rank == 3) ? k->shape[2] : 0);
    const int64_t nk = rad_args_geti_or(a, "n_head_kv", 0);
    const int64_t bs = rad_args_geti_or(a, "block_size", 0);
    const int64_t rope_dim = rad_args_geti_or(a, "rope_dim", 0);
    if (rope_dim < 0) return RAD_E_SHAPE;
    if (rope_dim > 0) {
        if (kv->dtype != RAD_I8) return RAD_E_DTYPE;
        if (nk != 1) return RAD_E_UNSUPPORTED;
    }
    if (is_rot && !rad_kv_i4r_hd_ok(hd)) return RAD_E_SHAPE;

    if (!bw_dt_aligned(smap) || !bw_check_positive_strides(smap)) return RAD_E_STRIDE;
    const int64_t rows = rad_tensor_numel(smap);
    if (hd <= 0 || hd > (INT64_MAX / 4) || nk <= 0 || bs <= 0 || rows <= 0) return RAD_E_SHAPE;
    int64_t k_rs = 0, k_hs = 0, k_ds = 0, v_rs = 0, v_hs = 0, v_ds = 0;
    const int krc = bw_check_mat_heads_strides(k, rows, nk, hd, &k_rs, &k_hs, &k_ds);
    if (krc != RAD_OK) return krc;
    const int vrc = bw_check_mat_heads_strides(v, rows, nk, hd, &v_rs, &v_hs, &v_ds);
    if (vrc != RAD_OK) return vrc;

    int64_t L_rot = 0;
    int64_t row_el = 0;
    if (rope_dim > 0) {
        if ((rope_dim & 1) || rope_dim >= 2 * hd) return RAD_E_SHAPE;
        L_rot = 2 * hd - rope_dim;
        if (L_rot <= 0 || (L_rot % 128) != 0) return RAD_E_SHAPE;
        row_el = L_rot + 4 * (L_rot / 128) + 2 * rope_dim;
    } else {
        row_el = is_rot ? rad_kvr_row_bytes_kv(hd, k_bits, v_bits)
               : (kv->dtype == RAD_I8 ? (2 * hd + 4) : (2 * hd));
    }
    const int64_t elem_b = (kv->dtype == RAD_BF16) ? 2 : 1;
    if (kv->rank != 4 || kv->shape[1] != nk || kv->shape[2] != bs || kv->shape[3] != row_el)
        return RAD_E_SHAPE;
    const int64_t so = row_el;
    int64_t sh = 0, sb = 0, row_bytes = 0;
    if (!bw_mul_i64_ok(bs, so, &sh) || !bw_mul_i64_ok(nk, sh, &sb) ||
        !bw_mul_i64_ok(sb, elem_b, &row_bytes))
        return RAD_E_SHAPE;
    if (kv->stride[3] != 1 || kv->stride[2] != so ||
        (nk > 1 && kv->stride[1] != sh) || kv->stride[0] != sb)
        return RAD_E_STRIDE;

    const int64_t slots = kv->shape[0];
    if (host->rank != 2) return RAD_E_SHAPE;
    const int64_t blocks = host->shape[0];
    if (slots <= 0 || blocks <= 0 || row_bytes <= 0 || slots > INT32_MAX || blocks > INT32_MAX)
        return RAD_E_SHAPE;
    if (host->shape[1] != row_bytes || host->stride[0] != row_bytes || host->stride[1] != 1)
        return RAD_E_STRIDE;
    if (res->rank != 1) return RAD_E_SHAPE;
    if (res->stride[0] != 1 || (reinterpret_cast<uintptr_t>(res->data) & 3u) != 0u)
        return RAD_E_STRIDE;
    if (rad_tensor_numel(res) < blocks) return RAD_E_SHAPE;
    if (sblk) {
        if (sblk->rank != 1) return RAD_E_SHAPE;
        if (sblk->stride[0] != 1 || (reinterpret_cast<uintptr_t>(sblk->data) & 3u) != 0u)
            return RAD_E_STRIDE;
        if (rad_tensor_numel(sblk) < slots) return RAD_E_SHAPE;
    }

    if ((is_rot || rope_dim > 0) &&
        (((reinterpret_cast<uintptr_t>(kv->data) & 3u) != 0u) ||
         ((reinterpret_cast<uintptr_t>(host->data) & 3u) != 0u)))
        return RAD_E_STRIDE;
    if (kv->dtype == RAD_BF16 && (((reinterpret_cast<uintptr_t>(kv->data) & 1u) != 0u) ||
                                  ((reinterpret_cast<uintptr_t>(host->data) & 1u) != 0u)))
        return RAD_E_STRIDE;

    int32_t* const res_p  = static_cast<int32_t*>(res->data);
    int32_t* const sblk_p = sblk ? static_cast<int32_t*>(sblk->data) : nullptr;
    cudaStream_t cs = bw::to_cuda_stream(s);

    bw::drain_stale_error("bw_kv_store_streamed");
    if (rope_dim > 0) {
        if (!bw::grid_fits_1d(rows)) return RAD_E_SHAPE;
        bw_kv_store_i8_row_kernel<true><<<static_cast<unsigned>(rows), 128, 0, cs>>>(
            k->data, v->data, smap->data, bw::make_view(smap),
            static_cast<uint8_t*>(kv->data), res_p, static_cast<uint8_t*>(host->data), sblk_p,
            rows, hd, L_rot, rope_dim, bs, blocks, slots,
            k_rs, k_ds, v_rs, v_ds, sb, so, k->dtype, v->dtype);
        return bw::check_cuda(cudaGetLastError());
    }
    if (is_rot) {
        return bw_launch_kv_store_rot_streamed(
            k->data, k->dtype, k_rs, k_hs, k_ds,
            v->data, v->dtype, v_rs, v_hs, v_ds,
            smap, static_cast<uint8_t*>(kv->data), res_p, static_cast<uint8_t*>(host->data),
            sblk_p, rows, nk, hd, bs, blocks, slots, sb, sh, so, k_bits, v_bits, cs);
    }

    int64_t n_warps = 0, n_threads = 0;
    if (!bw_mul_i64_ok(rows, nk, &n_warps) || !bw_mul_i64_ok(n_warps, 32, &n_threads) ||
        n_threads > INT64_MAX - 127)
        return RAD_E_SHAPE;
    const int64_t grid_i64 = (n_threads + 127) / 128;
    if (!bw::grid_fits_1d(grid_i64)) return RAD_E_SHAPE;
    const unsigned grid = static_cast<unsigned>(grid_i64);
    const bw::TensorView sm_v = bw::make_view(smap);

    if (kv->dtype == RAD_I8) {
        bw_kv_store_streamed_i8_kernel<<<grid, 128, 0, cs>>>(
            k->data, v->data, smap->data, sm_v,
            static_cast<uint8_t*>(kv->data), res_p, static_cast<uint8_t*>(host->data), sblk_p,
            rows, nk, hd, bs, blocks, slots,
            k_rs, k_hs, k_ds, v_rs, v_hs, v_ds, sb, sh, so, k->dtype, v->dtype);
    } else {
        float k_inv = 1.0f, v_inv = 1.0f;
        if (kv->dtype == RAD_F8E4M3) {
            const double ks = rad_args_getf_or(a, "k_scale", 1.0);
            const double vs = rad_args_getf_or(a, "v_scale", 1.0);
            const float ks_f = static_cast<float>(ks);
            const float vs_f = static_cast<float>(vs);
            if (!(ks_f > 0.0f) || !(vs_f > 0.0f) || !std::isfinite(ks_f) || !std::isfinite(vs_f))
                return RAD_E_INVAL;
            k_inv = 1.0f / ks_f;
            v_inv = 1.0f / vs_f;
            if (!std::isfinite(k_inv) || !std::isfinite(v_inv)) return RAD_E_INVAL;
        }
        bw_kv_store_streamed_kernel<<<grid, 128, 0, cs>>>(
            k->data, v->data, smap->data, sm_v,
            kv->data, res_p, host->data, sblk_p,
            rows, nk, hd, bs, blocks, slots,
            k_rs, k_hs, k_ds, v_rs, v_hs, v_ds, sb, sh, so,
            k->dtype, v->dtype, kv->dtype, k_inv, v_inv);
    }
    return bw::check_cuda(cudaGetLastError());
}

/* ================================================================== fused qkv_norm_rope[_kv_store]
 *
 * Warp-per-(row, head) fused kernel supporting head_dim <= 512 (64, 128, 256, 512):
 * fuses Q RMSNorm, K RMSNorm, optional weightless V RMSNorm / v_from_k, NeoX RoPE (rotary or
 * head ladder, partial or full rotary_dim, or NoPE when rotary_dim == 0), and optional paged
 * KV store (bf16, f16, f32, fp8_e4m3, or i8) into ONE launch!
 */
namespace {

struct QkvNormRopeCfg {
    int64_t rows;
    int64_t smap_len;
    int64_t head_dim;
    int64_t n_head;
    int64_t n_head_kv;
    int64_t rotary_dim;
    int64_t den;
    int64_t q_rs, q_hs, q_ds;
    int64_t k_rs, k_hs, k_ds;
    int64_t v_rs, v_hs, v_ds;
    int64_t block_size;
    int64_t n_blocks;
    int64_t sb, sh, so, sd;
    bw::TensorView pos_v;
    bw::TensorView qw_v;
    bw::TensorView kw_v;
    bw::TensorView sm_v;
    uint32_t q_dt;
    uint32_t k_dt;
    uint32_t v_dt;
    uint32_t kv_dt;
    float   rscale;
    float   eps;
    float   wadd;
    float   q_mult;
    float   yarn_mag;
    float   k_inv_scale;
    float   v_inv_scale;
    int     v_from_k;
    int     v_norm;
    int     pad_tail;
    float   rope_inv[256];
};
static_assert(sizeof(QkvNormRopeCfg) == 22 * sizeof(int64_t) + 4 * sizeof(bw::TensorView) +
              (14 + 256) * sizeof(int),
              "QkvNormRopeCfg must have no implicit padding");

template <int HD_ITERS, bool DO_STORE>
__global__ __launch_bounds__(128) void bw_qkv_norm_rope_kernel(
    void* q, void* k, void* v,
    const void* positions, const void* q_w, const void* k_w,
    const void* slot_mapping, void* kv_cache,
    QkvNormRopeCfg cfg) {
    constexpr int HD_CAP = HD_ITERS * 32;
    const int64_t total_h = cfg.n_head + cfg.n_head_kv;
    const int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    if (wid >= cfg.rows * total_h) return;

    __shared__ float s_head[4][HD_CAP];
    float* sh = s_head[warp_in_cta];

    const int64_t r = wid / total_h;
    const int64_t h = wid % total_h;
    const int half_rot = static_cast<int>(cfg.rotary_dim >> 1);
    const int pair_stride = (cfg.den == cfg.head_dim && cfg.rotary_dim < cfg.head_dim)
                          ? static_cast<int>(cfg.head_dim >> 1)
                          : half_rot;

    auto load_pos = [&]() -> float {
        const uint32_t dt = cfg.pos_v.dtype;
        const int64_t off = bw::offlin(cfg.pos_v, r);
        const bool is_flt = (dt == RAD_F32 || dt == RAD_BF16 || dt == RAD_F16);
        const float raw = is_flt ? bw::ld_dt(dt, positions, off)
                                 : static_cast<float>(bw::ld_int(dt, positions, off));
        return raw / ((cfg.rscale != 0.0f) ? cfg.rscale : 1.0f);
    };

    auto apply_neox_smem = [&](float pos_val) {
        if (half_rot <= 0) return;
        __syncwarp();
        for (int p = lane; p < half_rot; p += 32) {
            const double ang = static_cast<double>(pos_val) * static_cast<double>(cfg.rope_inv[p]);
            const float cs = static_cast<float>(cos(ang)) * cfg.yarn_mag;
            const float sn = static_cast<float>(sin(ang)) * cfg.yarn_mag;
            const float xlo = sh[p];
            const float xhi = sh[p + pair_stride];
            sh[p]               = xlo * cs - xhi * sn;
            sh[p + pair_stride] = xlo * sn + xhi * cs;
        }
        if (cfg.den == cfg.head_dim && cfg.rotary_dim < cfg.head_dim && cfg.yarn_mag != 1.0f) {
            for (int p = half_rot + lane; p < pair_stride; p += 32) {
                sh[p]               *= cfg.yarn_mag;
                sh[p + pair_stride] *= cfg.yarn_mag;
            }
        }
        __syncwarp();
    };

    if (h < cfg.n_head) {
        const int64_t qb  = r * cfg.q_rs + h * cfg.q_hs;
        const int64_t qws = bw::laststride(cfg.qw_v);
        float x_reg[HD_ITERS];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < HD_ITERS; ++i) {
            const int d = i * 32 + lane;
            const float xv = (d < cfg.head_dim) ? bw::ld_dt(cfg.q_dt, q, qb + d * cfg.q_ds) : 0.0f;
            x_reg[i] = xv;
            ss = fmaf(xv, xv, ss);
        }
        ss = bw::warp_sum_f32(ss);
        const float inv = rsqrtf(ss / static_cast<float>(cfg.head_dim) + cfg.eps);
#pragma unroll
        for (int i = 0; i < HD_ITERS; ++i) {
            const int d = i * 32 + lane;
            if (d < cfg.head_dim) {
                const float g = q_w ? (bw::ld_dt(cfg.qw_v.dtype, q_w, d * qws) + cfg.wadd) : 1.0f;
                sh[d] = bw::round_dt(cfg.q_dt, x_reg[i] * inv * g * cfg.q_mult);
            }
        }
        if (half_rot > 0 && positions) apply_neox_smem(load_pos());
#pragma unroll
        for (int i = 0; i < HD_ITERS; ++i) {
            const int d = i * 32 + lane;
            if (d < cfg.head_dim) bw::st_dt(cfg.q_dt, q, qb + d * cfg.q_ds, sh[d]);
        }
        return;
    }

    /* KV head: K norm + optional NeoX RoPE + optional V norm / v_from_k + optional KV store. */
    const int64_t kh  = h - cfg.n_head;
    const int64_t kb  = r * cfg.k_rs + kh * cfg.k_hs;
    const int64_t vb  = r * cfg.v_rs + kh * cfg.v_hs;
    const int64_t kws = bw::laststride(cfg.kw_v);

    float k_reg[HD_ITERS];
    float v_reg[HD_ITERS];
    float kss = 0.0f;
#pragma unroll
    for (int i = 0; i < HD_ITERS; ++i) {
        const int d = i * 32 + lane;
        const float kv = (d < cfg.head_dim) ? bw::ld_dt(cfg.k_dt, k, kb + d * cfg.k_ds) : 0.0f;
        k_reg[i] = kv;
        v_reg[i] = cfg.v_from_k ? kv : ((d < cfg.head_dim) ? bw::ld_dt(cfg.v_dt, v, vb + d * cfg.v_ds) : 0.0f);
        kss = fmaf(kv, kv, kss);
    }
    kss = bw::warp_sum_f32(kss);
    const float kinv = rsqrtf(kss / static_cast<float>(cfg.head_dim) + cfg.eps);
#pragma unroll
    for (int i = 0; i < HD_ITERS; ++i) {
        const int d = i * 32 + lane;
        if (d < cfg.head_dim) {
            const float g = k_w ? (bw::ld_dt(cfg.kw_v.dtype, k_w, d * kws) + cfg.wadd) : 1.0f;
            sh[d] = bw::round_dt(cfg.k_dt, k_reg[i] * kinv * g);
        }
    }
    if (half_rot > 0 && positions) apply_neox_smem(load_pos());
#pragma unroll
    for (int i = 0; i < HD_ITERS; ++i) {
        const int d = i * 32 + lane;
        if (d < cfg.head_dim) {
            const float kf = bw::round_dt(cfg.k_dt, sh[d]);
            k_reg[i] = kf;
            bw::st_dt(cfg.k_dt, k, kb + d * cfg.k_ds, kf);
        }
    }

    if (cfg.v_norm) {
        float vss = 0.0f;
#pragma unroll
        for (int i = 0; i < HD_ITERS; ++i) {
            const int d = i * 32 + lane;
            if (d < cfg.head_dim) vss = fmaf(v_reg[i], v_reg[i], vss);
        }
        vss = bw::warp_sum_f32(vss);
        const float vinv = rsqrtf(vss / static_cast<float>(cfg.head_dim) + cfg.eps);
#pragma unroll
        for (int i = 0; i < HD_ITERS; ++i) {
            const int d = i * 32 + lane;
            if (d < cfg.head_dim) v_reg[i] = bw::round_dt(cfg.v_dt, v_reg[i] * vinv);
        }
    }
    if (cfg.v_norm || cfg.v_from_k) {
#pragma unroll
        for (int i = 0; i < HD_ITERS; ++i) {
            const int d = i * 32 + lane;
            if (d < cfg.head_dim) bw::st_dt(cfg.v_dt, v, vb + d * cfg.v_ds, v_reg[i]);
        }
    }

    if constexpr (DO_STORE) {
        if (r >= cfg.smap_len) return;
        const int64_t slot = bw::ld_int(cfg.sm_v.dtype, slot_mapping, bw::offlin(cfg.sm_v, r));
        if (slot < 0) return;
        const int64_t blk = slot / cfg.block_size;
        if (blk >= cfg.n_blocks) return;
        const int64_t off = slot % cfg.block_size;

        if (cfg.kv_dt == RAD_I8) {
            uint8_t* row_ptr = static_cast<uint8_t*>(kv_cache) + blk * cfg.sb + kh * cfg.sh + off * cfg.so;
            float kam = 0.0f, vam = 0.0f;
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) {
                const int d = i * 32 + lane;
                if (d < cfg.head_dim) {
                    kam = fmaxf(kam, fabsf(k_reg[i]));
                    vam = fmaxf(vam, fabsf(v_reg[i]));
                }
            }
            kam = bw::warp_max_f32(kam);
            vam = bw::warp_max_f32(vam);
            const uint16_t khs = bw::f32_to_f16(fminf(kam / 127.0f, 515.0f));
            const uint16_t vhs = bw::f32_to_f16(fminf(vam / 127.0f, 515.0f));
            const float ksc = bw::f16_to_f32(khs);
            const float vsc = bw::f16_to_f32(vhs);
            int8_t* kc = reinterpret_cast<int8_t*>(row_ptr);
            int8_t* vc = kc + cfg.head_dim;
            auto q8 = [&](float x, float sc) -> int8_t {
                const float qv = (sc > 0.0f) ? rintf(x / sc) : 0.0f;
                return static_cast<int8_t>(fminf(fmaxf(qv, -127.0f), 127.0f));
            };
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) {
                const int d = i * 32 + lane;
                if (d < cfg.head_dim) {
                    kc[d] = q8(k_reg[i], ksc);
                    vc[d] = q8(v_reg[i], vsc);
                }
            }
            if (lane == 0) {
                row_ptr[2 * cfg.head_dim]     = static_cast<uint8_t>(khs & 0xFFu);
                row_ptr[2 * cfg.head_dim + 1] = static_cast<uint8_t>(khs >> 8);
                row_ptr[2 * cfg.head_dim + 2] = static_cast<uint8_t>(vhs & 0xFFu);
                row_ptr[2 * cfg.head_dim + 3] = static_cast<uint8_t>(vhs >> 8);
            }
        } else {
            const int64_t dst = blk * cfg.sb + kh * cfg.sh + off * cfg.so;
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) {
                const int d = i * 32 + lane;
                if (d < cfg.head_dim) {
                    bw::st_dt(cfg.kv_dt, kv_cache, dst + d * cfg.sd,                  k_reg[i] * cfg.k_inv_scale);
                    bw::st_dt(cfg.kv_dt, kv_cache, dst + (cfg.head_dim + d) * cfg.sd, v_reg[i] * cfg.v_inv_scale);
                }
            }
        }
    }
}

/* ================================================================== fused qk_norm_rope_gate[_kv_store]
 *
 * Splits packed [q|gate] per head, applies per-head Q & K RMSNorm (with eps & wadd, rounded to
 * q_dtype before RoPE), applies table-driven NeoX RoPE from precomputed `cos_sin`, copies
 * optional `gate_out`, and (for `_kv_store`) scatters K & V into paged `kv_cache` in ONE launch.
 */
struct QkNormRopeGateCfg {
    int64_t rows;
    int64_t head_dim;
    int64_t n_head;
    int64_t n_head_kv;
    int64_t rot;
    int64_t cs_rows;
    int64_t qg_rs, qg_hs, qg_ds;
    int64_t k_rs, k_hs, k_ds;
    int64_t cs_rs, cs_ds;
    int64_t qo_rs, qo_hs, qo_ds;
    int64_t ko_rs, ko_hs, ko_ds;
    int64_t go_rs, go_hs, go_ds;
    int64_t v_rs, v_hs, v_ds;
    int64_t block_size;
    int64_t n_blocks;
    int64_t blocks;  /* mirror block id space (streamed only; unused when !STREAMED) */
    int64_t sb, sh, so, sd;
    bw::TensorView pos_v;
    bw::TensorView qw_v;
    bw::TensorView kw_v;
    bw::TensorView sm_v;
    uint32_t qg_dt;
    uint32_t k_dt;
    uint32_t cs_dt;
    uint32_t qo_dt;
    uint32_t ko_dt;
    uint32_t go_dt;
    uint32_t v_dt;
    uint32_t kv_dt;
    float   eps;
    float   wadd;
    float   k_inv_scale;
    float   v_inv_scale;
    int     has_gate_out;
    int     rot_mask;
    float   wht_norm;
    int     no_norm;
};
static_assert(sizeof(QkNormRopeGateCfg) == 33 * sizeof(int64_t) + 4 * sizeof(bw::TensorView) +
              16 * sizeof(int),
              "QkNormRopeGateCfg must have no implicit padding");

template <int HD_ITERS, bool DO_STORE, int K_BITS = 0, int V_BITS = 0, bool STREAMED = false>
__global__ __launch_bounds__(128, 2) void bw_qk_norm_rope_gate_kernel(
    const void* q_gate, const void* k, const void* cos_sin, const void* positions,
    const void* q_w, const void* k_w,
    void* q_out, void* k_out, void* gate_out,
    const void* v, const void* slot_mapping, void* kv_cache,
    int32_t* res, void* host_kv, int32_t* slot_block,
    QkNormRopeGateCfg cfg) {
    constexpr int HD_CAP = HD_ITERS * 32;
    const int64_t total_h = cfg.n_head + cfg.n_head_kv;
    const int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= cfg.rows * total_h) return;

    __shared__ float s_head[4][HD_CAP];
    float* sh = s_head[warp_in_cta];

    const int64_t r = wid / total_h;
    const int64_t h = wid % total_h;
    const int half_rot = static_cast<int>(cfg.rot >> 1);

    int64_t p = bw::ld_int(cfg.pos_v.dtype, positions, bw::offlin(cfg.pos_v, r));
    if (p < 0) p = 0;
    else if (p >= cfg.cs_rows) p = cfg.cs_rows - 1;
    const int64_t cs_base = p * cfg.cs_rs;

    auto apply_table_neox = [&]() {
        __syncwarp();
        for (int j = lane; j < half_rot; j += 32) {
            const float c = bw::ld_dt(cfg.cs_dt, cos_sin, cs_base + j * cfg.cs_ds);
            const float s = bw::ld_dt(cfg.cs_dt, cos_sin, cs_base + (half_rot + j) * cfg.cs_ds);
            const float x0 = sh[j];
            const float x1 = sh[j + half_rot];
            sh[j]            = x0 * c - x1 * s;
            sh[j + half_rot] = x0 * s + x1 * c;
        }
        __syncwarp();
    };

    if (h < cfg.n_head) {
        const int64_t in_base = r * cfg.qg_rs + h * cfg.qg_hs;
        if (cfg.no_norm) {
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) {
                const int d = i * 32 + lane;
                if (d < cfg.head_dim)
                    sh[d] = bw::round_dt(cfg.qo_dt, bw::ld_dt(cfg.qg_dt, q_gate, in_base + d * cfg.qg_ds));
            }
        } else {
            const int64_t qws = bw::laststride(cfg.qw_v);
            float x_reg[HD_ITERS];
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) {
                const int d = i * 32 + lane;
                const float xv = (d < cfg.head_dim) ? bw::ld_dt(cfg.qg_dt, q_gate, in_base + d * cfg.qg_ds) : 0.0f;
                x_reg[i] = xv;
                ss = fmaf(xv, xv, ss);
            }
            ss = bw::warp_sum_f32(ss);
            const float inv = rsqrtf(ss / static_cast<float>(cfg.head_dim) + cfg.eps);
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) {
                const int d = i * 32 + lane;
                if (d < cfg.head_dim) {
                    const float g = bw::ld_dt(cfg.qw_v.dtype, q_w, d * qws) + cfg.wadd;
                    sh[d] = bw::round_dt(cfg.qo_dt, x_reg[i] * inv * g);
                }
            }
        }
        if (half_rot > 0) apply_table_neox();
        const int64_t qo_base = r * cfg.qo_rs + h * cfg.qo_hs;
#pragma unroll
        for (int i = 0; i < HD_ITERS; ++i) {
            const int d = i * 32 + lane;
            if (d < cfg.head_dim) bw::st_dt(cfg.qo_dt, q_out, qo_base + d * cfg.qo_ds, sh[d]);
        }
        if (cfg.has_gate_out && gate_out) {
            const int64_t go_base = r * cfg.go_rs + h * cfg.go_hs;
#pragma unroll
            for (int i = 0; i < HD_ITERS; ++i) {
                const int d = i * 32 + lane;
                if (d < cfg.head_dim) {
                    const float gv = bw::ld_dt(cfg.qg_dt, q_gate, in_base + (cfg.head_dim + d) * cfg.qg_ds);
                    bw::st_dt(cfg.go_dt, gate_out, go_base + d * cfg.go_ds, gv);
                }
            }
        }
        return;
    }

    /* K head (+ optional paged KV store). */
    const int64_t kh = h - cfg.n_head;
    const int64_t k_in_base  = r * cfg.k_rs + kh * cfg.k_hs;
    const int64_t k_out_base = r * cfg.ko_rs + kh * cfg.ko_hs;

    if (cfg.no_norm) {
#pragma unroll
        for (int i = 0; i < HD_ITERS; ++i) {
            const int d = i * 32 + lane;
            if (d < cfg.head_dim)
                sh[d] = bw::round_dt(cfg.ko_dt, bw::ld_dt(cfg.k_dt, k, k_in_base + d * cfg.k_ds));
        }
    } else {
        const int64_t kws = bw::laststride(cfg.kw_v);
        float k_reg[HD_ITERS];
        float kss = 0.0f;
#pragma unroll
        for (int i = 0; i < HD_ITERS; ++i) {
            const int d = i * 32 + lane;
            const float kv = (d < cfg.head_dim) ? bw::ld_dt(cfg.k_dt, k, k_in_base + d * cfg.k_ds) : 0.0f;
            k_reg[i] = kv;
            kss = fmaf(kv, kv, kss);
        }
        kss = bw::warp_sum_f32(kss);
        const float kinv = rsqrtf(kss / static_cast<float>(cfg.head_dim) + cfg.eps);
#pragma unroll
        for (int i = 0; i < HD_ITERS; ++i) {
            const int d = i * 32 + lane;
            if (d < cfg.head_dim) {
                const float g = bw::ld_dt(cfg.kw_v.dtype, k_w, d * kws) + cfg.wadd;
                sh[d] = bw::round_dt(cfg.ko_dt, k_reg[i] * kinv * g);
            }
        }
    }
    if (half_rot > 0) apply_table_neox();
    else              __syncwarp();  /* safe for in-place k_out == k */

#pragma unroll
    for (int i = 0; i < HD_ITERS; ++i) {
        const int d = i * 32 + lane;
        if (d < cfg.head_dim) {
            const float kf = bw::round_dt(cfg.ko_dt, sh[d]);
            sh[d] = kf;
            bw::st_dt(cfg.ko_dt, k_out, k_out_base + d * cfg.ko_ds, kf);
        }
    }

    if constexpr (DO_STORE) {
        const int64_t slot = bw::ld_int(cfg.sm_v.dtype, slot_mapping, bw::offlin(cfg.sm_v, r));
        if (slot < 0) return;
        const int64_t blk = slot / cfg.block_size;
        const int64_t id_limit = STREAMED ? cfg.blocks : cfg.n_blocks;
        if (blk >= id_limit) return;
        const int64_t off = slot % cfg.block_size;
        const int64_t v_base = r * cfg.v_rs + kh * cfg.v_hs;

        int32_t rs = 0;
        bool resident = true;
        if constexpr (STREAMED) {
            rs = bw_kv_stream_resolve_slot_warp(
                res, slot_block, slot_mapping, cfg.sm_v, cfg.rows, r, slot, blk, off, cfg.n_blocks, lane);
            resident = (rs >= 0 && static_cast<int64_t>(rs) < cfg.n_blocks);
        }

        if constexpr (K_BITS != 0) {
            constexpr int HD = HD_ITERS * 32;
            uint8_t* const p0 = static_cast<uint8_t*>(STREAMED ? host_kv : kv_cache) +
                                blk * cfg.sb + kh * cfg.sh + off * cfg.so;
            uint8_t* const p1 = (STREAMED && resident)
                ? (static_cast<uint8_t*>(kv_cache) + static_cast<int64_t>(rs) * cfg.sb +
                   kh * cfg.sh + off * cfg.so)
                : nullptr;
            __syncwarp();
            float xk[HD_ITERS];
#pragma unroll
            for (int j = 0; j < HD_ITERS; ++j) xk[j] = sh[lane * HD_ITERS + j];
            bw_kvr::store_head_kv<HD, K_BITS, V_BITS, 0>(xk, lane, cfg.wht_norm, cfg.rot_mask & 1, p0, p1);
            float xv[HD_ITERS];
#pragma unroll
            for (int j = 0; j < HD_ITERS; ++j) {
                const int d = lane * HD_ITERS + j;
                xv[j] = bw::ld_dt(cfg.v_dt, v, v_base + static_cast<int64_t>(d) * cfg.v_ds);
            }
            bw_kvr::store_head_kv<HD, K_BITS, V_BITS, 1>(xv, lane, cfg.wht_norm, (cfg.rot_mask >> 1) & 1, p0, p1);
        } else {
            if (cfg.kv_dt == RAD_I8) {
                uint8_t* const p0 = static_cast<uint8_t*>(STREAMED ? host_kv : kv_cache) +
                                    blk * cfg.sb + kh * cfg.sh + off * cfg.so;
                uint8_t* const p1 = (STREAMED && resident)
                    ? (static_cast<uint8_t*>(kv_cache) + static_cast<int64_t>(rs) * cfg.sb +
                       kh * cfg.sh + off * cfg.so)
                    : nullptr;
                float kam = 0.0f, vam = 0.0f;
#pragma unroll
                for (int i = 0; i < HD_ITERS; ++i) {
                    const int d = i * 32 + lane;
                    if (d < cfg.head_dim) {
                        const float vv = bw::ld_dt(cfg.v_dt, v, v_base + d * cfg.v_ds);
                        kam = fmaxf(kam, fabsf(sh[d]));
                        vam = fmaxf(vam, fabsf(vv));
                    }
                }
                kam = bw::warp_max_f32(kam);
                vam = bw::warp_max_f32(vam);
                const uint16_t khs = bw::f32_to_f16(fminf(kam / 127.0f, 515.0f));
                const uint16_t vhs = bw::f32_to_f16(fminf(vam / 127.0f, 515.0f));
                const float ksc = bw::f16_to_f32(khs);
                const float vsc = bw::f16_to_f32(vhs);
                int8_t* const kc0 = reinterpret_cast<int8_t*>(p0);
                int8_t* const vc0 = kc0 + cfg.head_dim;
                int8_t* const kc1 = p1 ? reinterpret_cast<int8_t*>(p1) : nullptr;
                int8_t* const vc1 = kc1 ? (kc1 + cfg.head_dim) : nullptr;
                auto q8 = [&](float x, float sc) -> int8_t {
                    const float qv = (sc > 0.0f) ? rintf(x / sc) : 0.0f;
                    return static_cast<int8_t>(fminf(fmaxf(qv, -127.0f), 127.0f));
                };
#pragma unroll
                for (int i = 0; i < HD_ITERS; ++i) {
                    const int d = i * 32 + lane;
                    if (d < cfg.head_dim) {
                        const float vv = bw::ld_dt(cfg.v_dt, v, v_base + d * cfg.v_ds);
                        const int8_t kq = q8(sh[d], ksc);
                        const int8_t vq = q8(vv, vsc);
                        kc0[d] = kq;
                        vc0[d] = vq;
                        if (kc1) { kc1[d] = kq; vc1[d] = vq; }
                    }
                }
                if (lane == 0) {
                    const uint8_t kb0 = static_cast<uint8_t>(khs & 0xFFu);
                    const uint8_t kb1 = static_cast<uint8_t>(khs >> 8);
                    const uint8_t vb0 = static_cast<uint8_t>(vhs & 0xFFu);
                    const uint8_t vb1 = static_cast<uint8_t>(vhs >> 8);
                    p0[2 * cfg.head_dim]     = kb0;
                    p0[2 * cfg.head_dim + 1] = kb1;
                    p0[2 * cfg.head_dim + 2] = vb0;
                    p0[2 * cfg.head_dim + 3] = vb1;
                    if (p1) {
                        p1[2 * cfg.head_dim]     = kb0;
                        p1[2 * cfg.head_dim + 1] = kb1;
                        p1[2 * cfg.head_dim + 2] = vb0;
                        p1[2 * cfg.head_dim + 3] = vb1;
                    }
                }
            } else {
                void* const dst0_buf = STREAMED ? host_kv : kv_cache;
                const int64_t dst0 = blk * cfg.sb + kh * cfg.sh + off * cfg.so;
                const int64_t dst1 = (STREAMED && resident)
                    ? (static_cast<int64_t>(rs) * cfg.sb + kh * cfg.sh + off * cfg.so)
                    : 0;
#pragma unroll
                for (int i = 0; i < HD_ITERS; ++i) {
                    const int d = i * 32 + lane;
                    if (d < cfg.head_dim) {
                        const float vv = bw::ld_dt(cfg.v_dt, v, v_base + d * cfg.v_ds);
                        const float ks_val = sh[d] * cfg.k_inv_scale;
                        const float vs_val = vv * cfg.v_inv_scale;
                        bw::st_dt(cfg.kv_dt, dst0_buf, dst0 + d * cfg.sd,                  ks_val);
                        bw::st_dt(cfg.kv_dt, dst0_buf, dst0 + (cfg.head_dim + d) * cfg.sd, vs_val);
                        if constexpr (STREAMED) {
                            if (resident) {
                                bw::st_dt(cfg.kv_dt, kv_cache, dst1 + d * cfg.sd,                  ks_val);
                                bw::st_dt(cfg.kv_dt, kv_cache, dst1 + (cfg.head_dim + d) * cfg.sd, vs_val);
                            }
                        }
                    }
                }
            }
        }
    }
}

int bw_qkv_norm_rope_impl(const RadArgs* a, RadStream s, bool do_store) {
    const RadTensor* q    = rad_arg_in(a, 0);
    const RadTensor* k    = rad_arg_in(a, 1);
    const RadTensor* v    = rad_arg_in(a, 2);
    const RadTensor* pos  = rad_arg_in(a, 3);
    const RadTensor* qw   = rad_arg_in(a, 4);
    const RadTensor* kw   = rad_arg_in(a, 5);
    const RadTensor* smap = do_store ? rad_arg_in(a, 6) : nullptr;
    const RadTensor* kv   = do_store ? rad_arg_in(a, 7) : nullptr;
    if (!k || !v) return RAD_E_INVAL;
    if (do_store && (!smap || !kv)) return RAD_E_INVAL;

    const int64_t hd  = rad_args_geti_or(a, "head_dim", 0);
    const int64_t nh  = rad_args_geti_or(a, "n_head", 0);
    const int64_t nk  = rad_args_geti_or(a, "n_head_kv", 0);
    const int64_t bs  = do_store ? rad_args_geti_or(a, "block_size", 16) : 16;
    const int64_t rot = rad_args_geti_or(a, "rotary_dim", hd);
    const int v_from_k = static_cast<int>(rad_args_geti_or(a, "v_from_k", 0));
    const int v_norm   = static_cast<int>(rad_args_geti_or(a, "v_norm", 1));
    if (v_from_k && !v_norm) return RAD_E_INVAL;
    const float theta  = static_cast<float>(rad_args_getf_or(a, "theta", 10000.0));
    const float eps    = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float rscale = static_cast<float>(rad_args_getf_or(a, "scale", 1.0));
    const float wadd   = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    const float q_mult = static_cast<float>(rad_args_getf_or(a, "q_mult", 1.0));
    if (!std::isfinite(q_mult)) return RAD_E_INVAL;
    const RadYarn yarn = rad_yarn_args(a);
    const RadLlama3 l3 = rad_llama3_args(a);
    if (!rad_yarn_valid(yarn) || !rad_llama3_valid(l3)) return RAD_E_INVAL;
    if (yarn.factor != 0.0f && rscale != 1.0f) return RAD_E_INVAL;
    if (l3.factor != 0.0f) return RAD_E_UNSUPPORTED;
    const char* mode_s = rad_args_gets_or(a, "mode", "neox");
    const char* lad    = rad_args_gets_or(a, "ladder", "rotary");
    if (hd < 2 || hd > 512 || (hd & 1) || nh < 0 || nk <= 0 || bs <= 0) return RAD_E_SHAPE;
    if (rot < 0 || rot > hd || (rot & 1)) return RAD_E_SHAPE;
    if (rot > 0 && !pos) return RAD_E_INVAL;
    if (nh > 0 && (qw != nullptr) != (kw != nullptr)) return RAD_E_INVAL;
    if (!bw::is_float_dt(k->dtype) || !bw::is_float_dt(v->dtype))
        return RAD_E_DTYPE;
    if (kw && !bw::is_float_dt(kw->dtype)) return RAD_E_DTYPE;
    if (pos && !bw::is_int_dt(pos->dtype) && !bw::is_float_dt(pos->dtype)) return RAD_E_DTYPE;
    const int k_bits = do_store ? rad_kvr_k_bits(kv->dtype) : 0;
    const int v_bits = do_store ? rad_kvr_v_bits(kv->dtype) : 0;
    const bool is_rot = (k_bits != 0);
    if (is_rot && !bw_rot_bits_valid(k_bits, v_bits)) return RAD_E_DTYPE;
    if (do_store && !bw::is_int_dt(smap->dtype)) return RAD_E_DTYPE;
    if (do_store && !bw::is_float_dt(kv->dtype) && kv->dtype != RAD_F8E4M3 && kv->dtype != RAD_I8 && !is_rot)
        return RAD_E_DTYPE;
    if (do_store) {
        if (const char* kvd = rad_args_gets_or(a, "kv_dtype", nullptr)) {
            if (*kvd) {
                const uint32_t want = rad_dtype_parse(kvd);
                if (want == static_cast<uint32_t>(RAD_DT_INVALID) || want != kv->dtype)
                    return RAD_E_DTYPE;
            }
        }
    }
    if (is_rot && !rad_kv_i4r_hd_ok(hd)) return RAD_E_SHAPE;
    if (nh > 0 && !q) return RAD_E_INVAL;
    if (nh > 0 && !bw::is_float_dt(q->dtype)) return RAD_E_DTYPE;
    if (nh > 0 && qw && !bw::is_float_dt(qw->dtype)) return RAD_E_DTYPE;
    if (pos && (pos->rank != 1 || pos->stride[0] <= 0 || !bw_dt_aligned(pos))) return RAD_E_SHAPE;
    if (std::strcmp(mode_s, "neox") != 0) return RAD_E_UNSUPPORTED;
    int64_t den = rot;
    if (std::strcmp(lad, "head") == 0) den = hd;
    else if (std::strcmp(lad, "rotary") != 0) return RAD_E_UNSUPPORTED;
    if (rot == 0) den = hd;

    const int64_t rows = pos ? rad_tensor_numel(pos) : bw::tensor_rows_for(k, nk * hd);
    const int64_t smap_len = do_store ? rad_tensor_numel(smap) : 0;
    if (rows <= 0) return RAD_E_SHAPE;
    if (kw && (kw->rank != 1 || kw->shape[0] < hd || kw->stride[0] <= 0 || !bw_dt_aligned(kw)))
        return RAD_E_SHAPE;
    if (nh > 0 && qw &&
        (qw->rank != 1 || qw->shape[0] < hd || qw->stride[0] <= 0 || !bw_dt_aligned(qw)))
        return RAD_E_SHAPE;
    if (do_store && smap_len <= 0) return RAD_E_SHAPE;
    if (nh > 0 && rad_tensor_numel(q) < rows * nh * hd)
        return RAD_E_SHAPE;
    if (rad_tensor_numel(k) < rows * nk * hd || rad_tensor_numel(v) < rows * nk * hd)
        return RAD_E_SHAPE;

    QkvNormRopeCfg cfg;
    std::memset(&cfg, 0, sizeof cfg);
    cfg.rows       = rows;
    cfg.smap_len   = smap_len;
    cfg.head_dim   = hd;
    cfg.n_head     = nh;
    cfg.n_head_kv  = nk;
    cfg.rotary_dim = rot;
    cfg.den        = den;
    cfg.q_rs = (nh > 0) ? bw::row_stride(q, nh * hd) : 0;
    cfg.q_ds = (nh > 0 && q->rank > 0) ? q->stride[q->rank - 1] : 1;
    cfg.q_hs = (nh > 0 && q->rank >= 3) ? q->stride[q->rank - 2] : (hd * cfg.q_ds);
    cfg.k_rs = bw::row_stride(k, nk * hd);
    cfg.k_ds = (k->rank > 0) ? k->stride[k->rank - 1] : 1;
    cfg.k_hs = (k->rank >= 3) ? k->stride[k->rank - 2] : (hd * cfg.k_ds);
    cfg.v_rs = bw::row_stride(v, nk * hd);
    cfg.v_ds = (v->rank > 0) ? v->stride[v->rank - 1] : 1;
    cfg.v_hs = (v->rank >= 3) ? v->stride[v->rank - 2] : (hd * cfg.v_ds);
    cfg.pos_v = bw::make_view(pos);
    cfg.qw_v  = bw::make_view(qw);
    cfg.kw_v  = bw::make_view(kw);
    cfg.sm_v  = bw::make_view(smap);
    cfg.q_dt  = q ? q->dtype : static_cast<uint32_t>(RAD_BF16);
    cfg.k_dt  = k->dtype;
    cfg.v_dt  = v->dtype;
    cfg.rscale   = rscale;
    cfg.eps      = eps;
    cfg.wadd     = wadd;
    cfg.q_mult   = q_mult;
    cfg.yarn_mag = (yarn.factor != 0.0f) ? yarn.magnitude : 1.0f;
    cfg.v_from_k = v_from_k;
    cfg.v_norm   = v_norm;
    cfg.k_inv_scale = 1.0f;
    cfg.v_inv_scale = 1.0f;

    if (do_store) {
        const int64_t row_el = is_rot ? rad_kvr_row_bytes_kv(hd, k_bits, v_bits)
                             : ((kv->dtype == RAD_I8) ? (2 * hd + 4) : (2 * hd));
        if (kv->rank == 4 && (kv->shape[1] < nk || kv->shape[2] < bs || kv->shape[3] < row_el))
            return RAD_E_SHAPE;
        const int64_t sd = (kv->rank == 4) ? kv->stride[3] : 1;
        if ((kv->dtype == RAD_I8 || is_rot) && sd != 1) return RAD_E_STRIDE;
        const int64_t so = (kv->rank == 4) ? kv->stride[2] : row_el;
        const int64_t sh = (kv->rank == 4) ? kv->stride[1] : bs * so;
        const int64_t sb = (kv->rank == 4) ? kv->stride[0] : nk * sh;
        if (is_rot && ((so & 3) != 0 || (sh & 3) != 0 || (sb & 3) != 0 ||
                       (reinterpret_cast<uintptr_t>(kv->data) & 3u) != 0u))
            return RAD_E_STRIDE;
        const int64_t blk_el = nk * bs * row_el;
        const int64_t n_blocks = (kv->rank == 4) ? kv->shape[0] : (blk_el > 0 ? rad_tensor_numel(kv) / blk_el : 0);
        if (n_blocks <= 0) return RAD_E_SHAPE;
        cfg.block_size = bs;
        cfg.n_blocks   = n_blocks;
        cfg.sb = sb; cfg.sh = sh; cfg.so = so; cfg.sd = sd;
        cfg.kv_dt = kv->dtype;
        if (!is_rot && kv->dtype == RAD_F8E4M3) {
            const float ks = static_cast<float>(rad_args_getf_or(a, "k_scale", 1.0));
            const float vs = static_cast<float>(rad_args_getf_or(a, "v_scale", 1.0));
            if (ks > 0.0f) cfg.k_inv_scale = 1.0f / ks;
            if (vs > 0.0f) cfg.v_inv_scale = 1.0f / vs;
        }
    }

    for (int p = 0; p < (rot >> 1); ++p) {
        const float base_inv = 1.0f / static_cast<float>(
            std::pow(static_cast<double>(theta),
                     static_cast<double>(static_cast<float>(2 * p) / static_cast<float>(den))));
        cfg.rope_inv[p] = (yarn.factor != 0.0f) ? yarn.frequency(base_inv, p) : base_inv;
    }

    bw::drain_stale_error(do_store ? "bw_qkv_norm_rope_kv_store" : "bw_qkv_norm_rope");
    const int64_t n_warps  = rows * (nh + nk);
    const int64_t grid_i64 = (n_warps * 32 + 127) / 128;
    if (!bw::grid_fits_1d(grid_i64)) return RAD_E_SHAPE;
    const unsigned grid    = static_cast<unsigned>(grid_i64);
    cudaStream_t cs = bw::to_cuda_stream(s);
    void* qp = q ? q->data : nullptr;
    const void* posp = pos ? pos->data : nullptr;
    const void* qwp = qw ? qw->data : nullptr;
    const void* kwp = kw ? kw->data : nullptr;
    const void* smp = smap ? smap->data : nullptr;
    void* kvp = kv ? kv->data : nullptr;

    if (do_store && is_rot) {
        /* Two CUDA-Graph-safe kernels: bw_qkv_norm_rope_kernel<..., false> updates k->data
         * (post-norm + RoPE) and v->data (post v_norm / Gemma-4 v_from_k derived from raw K)
         * in place per the qkv_norm_rope_kv_store ABI contract; bw_launch_kv_store_rot then
         * quantizes and packs those updated buffers (K at k_bits, V at v_bits) with 0 spills. */
        if (hd <= 64)       bw_qkv_norm_rope_kernel<2, false><<<grid, 128, 0, cs>>>(qp, k->data, v->data, posp, qwp, kwp, nullptr, nullptr, cfg);
        else if (hd <= 128) bw_qkv_norm_rope_kernel<4, false><<<grid, 128, 0, cs>>>(qp, k->data, v->data, posp, qwp, kwp, nullptr, nullptr, cfg);
        else if (hd <= 256) bw_qkv_norm_rope_kernel<8, false><<<grid, 128, 0, cs>>>(qp, k->data, v->data, posp, qwp, kwp, nullptr, nullptr, cfg);
        else                bw_qkv_norm_rope_kernel<16, false><<<grid, 128, 0, cs>>>(qp, k->data, v->data, posp, qwp, kwp, nullptr, nullptr, cfg);
        const int rc1 = bw::check_cuda(cudaGetLastError());
        if (rc1 != RAD_OK) return rc1;
        const int64_t store_rows = (rows < smap_len) ? rows : smap_len;
        return bw_launch_kv_store_rot(
            k->data, k->dtype, cfg.k_rs, cfg.k_hs, cfg.k_ds,
            v->data, v->dtype, cfg.v_rs, cfg.v_hs, cfg.v_ds,
            smap, static_cast<uint8_t*>(kv->data),
            store_rows, nk, hd, bs, cfg.n_blocks, cfg.sb, cfg.sh, cfg.so, k_bits, v_bits, cs);
    } else if (do_store) {
        if (hd <= 64)       bw_qkv_norm_rope_kernel<2, true><<<grid, 128, 0, cs>>>(qp, k->data, v->data, posp, qwp, kwp, smp, kvp, cfg);
        else if (hd <= 128) bw_qkv_norm_rope_kernel<4, true><<<grid, 128, 0, cs>>>(qp, k->data, v->data, posp, qwp, kwp, smp, kvp, cfg);
        else if (hd <= 256) bw_qkv_norm_rope_kernel<8, true><<<grid, 128, 0, cs>>>(qp, k->data, v->data, posp, qwp, kwp, smp, kvp, cfg);
        else                bw_qkv_norm_rope_kernel<16, true><<<grid, 128, 0, cs>>>(qp, k->data, v->data, posp, qwp, kwp, smp, kvp, cfg);
    } else {
        if (hd <= 64)       bw_qkv_norm_rope_kernel<2, false><<<grid, 128, 0, cs>>>(qp, k->data, v->data, posp, qwp, kwp, smp, kvp, cfg);
        else if (hd <= 128) bw_qkv_norm_rope_kernel<4, false><<<grid, 128, 0, cs>>>(qp, k->data, v->data, posp, qwp, kwp, smp, kvp, cfg);
        else if (hd <= 256) bw_qkv_norm_rope_kernel<8, false><<<grid, 128, 0, cs>>>(qp, k->data, v->data, posp, qwp, kwp, smp, kvp, cfg);
        else                bw_qkv_norm_rope_kernel<16, false><<<grid, 128, 0, cs>>>(qp, k->data, v->data, posp, qwp, kwp, smp, kvp, cfg);
    }
    return bw::check_cuda(cudaGetLastError());
}

int bw_qk_norm_rope_gate_impl(const RadArgs* a, RadStream s, bool do_store, bool streamed = false) {
    const int min_t = streamed ? 14 : (do_store ? 12 : 9);
    if (!a || a->n_t < min_t) return RAD_E_INVAL;
    const RadTensor* qg   = rad_arg_in(a, 0);   /* optional when n_head == 0 */
    const RadTensor* k    = rad_arg_in(a, 1);
    const RadTensor* cs_t = rad_arg_in(a, 2);
    const RadTensor* pos  = rad_arg_in(a, 3);
    const RadTensor* qw   = rad_arg_in(a, 4);   /* optional when n_head == 0 */
    const RadTensor* kw   = rad_arg_in(a, 5);
    const RadTensor* qo   = rad_arg_in(a, 6);   /* optional when n_head == 0 */
    const RadTensor* ko   = rad_arg_in(a, 7);
    const RadTensor* go   = rad_arg_in(a, 8);   /* optional */
    const RadTensor* v    = do_store ? rad_arg_in(a, 9)  : nullptr;
    const RadTensor* smap = do_store ? rad_arg_in(a, 10) : nullptr;
    const RadTensor* kv   = do_store ? rad_arg_in(a, 11) : nullptr;
    const RadTensor* res  = streamed ? rad_arg_in(a, 12) : nullptr;
    const RadTensor* host = streamed ? rad_arg_in(a, 13) : nullptr;
    const RadTensor* sblk = (streamed && a->n_t > 14) ? rad_arg_in(a, 14) : nullptr;
    const bool no_norm = rad_args_geti_or(a, "no_norm", 0) != 0;
    if (!k || !cs_t || !pos || !ko) return RAD_E_INVAL;
    if (no_norm && (qw || kw)) return RAD_E_INVAL;
    if (!no_norm && !kw) return RAD_E_INVAL;
    if (do_store && (!v || !smap || !kv)) return RAD_E_INVAL;
    if (streamed && (!res || !host)) return RAD_E_INVAL;

    const int64_t hd  = rad_args_geti_or(a, "head_dim", 0);
    const int64_t nh  = rad_args_geti_or(a, "n_head", 0);
    const int64_t nk  = rad_args_geti_or(a, "n_head_kv", 0);
    const int64_t rot = rad_args_geti_or(a, "rot", 0);
    if (hd < 2 || hd > 512 || (hd & 1) || nh < 0 || nk <= 0) return RAD_E_SHAPE;
    if (rot < 2 || (rot & 1) || rot > hd) return RAD_E_SHAPE;
    if (nh > 0 && (!qg || !qo || (!no_norm && !qw))) return RAD_E_INVAL;
    if (!bw::is_float_dt(k->dtype) || !bw::is_float_dt(cs_t->dtype) ||
        (!no_norm && !bw::is_float_dt(kw->dtype)) || !bw::is_float_dt(ko->dtype))
        return RAD_E_DTYPE;
    if (!bw::is_int_dt(pos->dtype)) return RAD_E_DTYPE;
    if (nh > 0 && (!bw::is_float_dt(qg->dtype) || (!no_norm && !bw::is_float_dt(qw->dtype)) || !bw::is_float_dt(qo->dtype)))
        return RAD_E_DTYPE;
    if (go && !bw::is_float_dt(go->dtype)) return RAD_E_DTYPE;
    const int k_bits = do_store ? rad_kvr_k_bits(kv->dtype) : 0;
    const int v_bits = do_store ? rad_kvr_v_bits(kv->dtype) : 0;
    const bool is_rot = (k_bits != 0);
    if (is_rot && !bw_rot_bits_valid(k_bits, v_bits)) return RAD_E_DTYPE;
    if (do_store) {
        if (!bw::is_float_dt(v->dtype) || !bw::is_int_dt(smap->dtype)) return RAD_E_DTYPE;
        if (streamed) {
            if (kv->dtype != RAD_BF16 && kv->dtype != RAD_F8E4M3 && kv->dtype != RAD_I8 &&
                !is_rot)
                return RAD_E_UNSUPPORTED;
            if (res->dtype != RAD_I32 || host->dtype != RAD_U8) return RAD_E_DTYPE;
            if (sblk && sblk->dtype != RAD_I32) return RAD_E_DTYPE;
        } else {
            if (!bw::is_float_dt(kv->dtype) && kv->dtype != RAD_F8E4M3 && kv->dtype != RAD_I8 && !is_rot)
                return RAD_E_DTYPE;
        }
        if (const char* kvd = rad_args_gets_or(a, "kv_dtype", nullptr)) {
            if (*kvd) {
                const uint32_t want = rad_dtype_parse(kvd);
                if (want == static_cast<uint32_t>(RAD_DT_INVALID) || want != kv->dtype)
                    return RAD_E_DTYPE;
            }
        }
        if (is_rot && !rad_kv_i4r_hd_ok(hd)) return RAD_E_SHAPE;
    }

    if (cs_t->rank < 1 || cs_t->rank > RAD_MAX_RANK) return RAD_E_SHAPE;
    const int64_t cs_nel = rad_tensor_numel(cs_t);
    if (cs_nel < rot || (cs_nel % rot) != 0) return RAD_E_SHAPE;
    const int64_t cs_rows = cs_nel / rot;
    if (pos->rank != 1) return RAD_E_SHAPE;
    if (!bw_dt_aligned(pos) || !bw_check_positive_strides(pos) ||
        !bw_dt_aligned(cs_t) ||
        (!no_norm && (!bw_dt_aligned(kw) || !bw_check_positive_strides(kw))) ||
        (!no_norm && nh > 0 && (!bw_dt_aligned(qw) || !bw_check_positive_strides(qw))))
        return RAD_E_STRIDE;
    const int64_t rows = rad_tensor_numel(pos);
    if (rows <= 0 || (!no_norm && rad_tensor_numel(kw) < hd) ||
        (!no_norm && nh > 0 && rad_tensor_numel(qw) < hd))
        return RAD_E_SHAPE;
    if (do_store) {
        if (!bw_dt_aligned(smap) || !bw_check_positive_strides(smap)) return RAD_E_STRIDE;
        if (rad_tensor_numel(smap) != rows) return RAD_E_SHAPE;
    }

    QkNormRopeGateCfg cfg;
    std::memset(&cfg, 0, sizeof cfg);
    cfg.rows      = rows;
    cfg.head_dim  = hd;
    cfg.n_head    = nh;
    cfg.n_head_kv = nk;
    cfg.rot       = rot;
    cfg.cs_rows   = cs_rows;
    if (nh > 0) {
        const int rc_qg = bw_check_mat_heads_strides(qg, rows, nh, 2 * hd, &cfg.qg_rs, &cfg.qg_hs, &cfg.qg_ds);
        if (rc_qg != RAD_OK) return rc_qg;
        const int rc_qo = bw_check_mat_heads_strides(qo, rows, nh, hd, &cfg.qo_rs, &cfg.qo_hs, &cfg.qo_ds);
        if (rc_qo != RAD_OK) return rc_qo;
        if (go) {
            const int rc_go = bw_check_mat_heads_strides(go, rows, nh, hd, &cfg.go_rs, &cfg.go_hs, &cfg.go_ds);
            if (rc_go != RAD_OK) return rc_go;
        }
    } else {
        cfg.qg_ds = 1; cfg.qo_ds = 1; cfg.go_ds = 1;
    }
    const int rc_k  = bw_check_mat_heads_strides(k,  rows, nk, hd, &cfg.k_rs,  &cfg.k_hs,  &cfg.k_ds);
    if (rc_k != RAD_OK) return rc_k;
    const int rc_ko = bw_check_mat_heads_strides(ko, rows, nk, hd, &cfg.ko_rs, &cfg.ko_hs, &cfg.ko_ds);
    if (rc_ko != RAD_OK) return rc_ko;
    cfg.cs_ds     = cs_t->stride[cs_t->rank - 1];
    if (cfg.cs_ds <= 0) return RAD_E_STRIDE;
    int64_t min_cs_rs = 0;
    if (!bw_mul_i64_ok(rot, cfg.cs_ds, &min_cs_rs)) return RAD_E_SHAPE;
    cfg.cs_rs     = (cs_t->rank == 1) ? min_cs_rs : bw::row_stride(cs_t, rot);
    if (cfg.cs_rs < 0 || (cs_rows > 1 && cfg.cs_rs < min_cs_rs)) return RAD_E_STRIDE;
    cfg.pos_v     = bw::make_view(pos);
    cfg.qw_v      = bw::make_view(qw);
    cfg.kw_v      = bw::make_view(kw);
    cfg.sm_v      = bw::make_view(smap);
    cfg.qg_dt     = qg ? qg->dtype : static_cast<uint32_t>(RAD_BF16);
    cfg.k_dt      = k->dtype;
    cfg.cs_dt     = cs_t->dtype;
    cfg.qo_dt     = qo ? qo->dtype : static_cast<uint32_t>(RAD_BF16);
    cfg.ko_dt     = ko->dtype;
    cfg.go_dt     = go ? go->dtype : static_cast<uint32_t>(RAD_BF16);
    cfg.eps       = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    cfg.wadd      = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    cfg.k_inv_scale  = 1.0f;
    cfg.v_inv_scale  = 1.0f;
    cfg.has_gate_out = (go && nh > 0) ? 1 : 0;
    cfg.no_norm      = no_norm ? 1 : 0;

    if (do_store) {
        const int rc_v = bw_check_mat_heads_strides(v, rows, nk, hd, &cfg.v_rs, &cfg.v_hs, &cfg.v_ds);
        if (rc_v != RAD_OK) return rc_v;
        const int64_t bs = rad_args_geti_or(a, "block_size", 16);
        if (bs <= 0) return RAD_E_SHAPE;
        const int64_t row_el = is_rot ? rad_kvr_row_bytes_kv(hd, k_bits, v_bits)
                             : ((kv->dtype == RAD_I8) ? (2 * hd + 4) : (2 * hd));
        if (streamed) {
            if (kv->rank != 4 || kv->shape[1] != nk || kv->shape[2] != bs || kv->shape[3] != row_el)
                return RAD_E_SHAPE;
            const int64_t so = row_el;
            int64_t sh = 0, sb = 0, row_bytes = 0;
            const int64_t elem_b = (kv->dtype == RAD_BF16) ? 2 : 1;
            if (!bw_mul_i64_ok(bs, so, &sh) || !bw_mul_i64_ok(nk, sh, &sb) ||
                !bw_mul_i64_ok(sb, elem_b, &row_bytes))
                return RAD_E_SHAPE;
            if (kv->stride[3] != 1 || kv->stride[2] != so ||
                (nk > 1 && kv->stride[1] != sh) || kv->stride[0] != sb)
                return RAD_E_STRIDE;
            const int64_t slots     = kv->shape[0];
            if (host->rank != 2) return RAD_E_SHAPE;
            const int64_t blocks    = host->shape[0];
            if (slots <= 0 || blocks <= 0 || row_bytes <= 0 ||
                slots > INT32_MAX || blocks > INT32_MAX)
                return RAD_E_SHAPE;
            if (host->shape[1] != row_bytes || host->stride[0] != row_bytes || host->stride[1] != 1)
                return RAD_E_STRIDE;
            if (res->rank != 1) return RAD_E_SHAPE;
            if (res->stride[0] != 1 || (reinterpret_cast<uintptr_t>(res->data) & 3u) != 0u)
                return RAD_E_STRIDE;
            if (rad_tensor_numel(res) < blocks) return RAD_E_SHAPE;
            if (sblk) {
                if (sblk->rank != 1) return RAD_E_SHAPE;
                if (sblk->stride[0] != 1 || (reinterpret_cast<uintptr_t>(sblk->data) & 3u) != 0u)
                    return RAD_E_STRIDE;
                if (rad_tensor_numel(sblk) < slots) return RAD_E_SHAPE;
            }
            if (is_rot && (((reinterpret_cast<uintptr_t>(kv->data) & 3u) != 0u) ||
                           ((reinterpret_cast<uintptr_t>(host->data) & 3u) != 0u)))
                return RAD_E_STRIDE;
            if (kv->dtype == RAD_BF16 && (((reinterpret_cast<uintptr_t>(kv->data) & 1u) != 0u) ||
                                          ((reinterpret_cast<uintptr_t>(host->data) & 1u) != 0u)))
                return RAD_E_STRIDE;
            cfg.block_size = bs;
            cfg.n_blocks   = slots;
            cfg.blocks     = blocks;
            cfg.sb = sb; cfg.sh = sh; cfg.so = so; cfg.sd = 1;
        } else {
            if (kv->rank == 4 && (kv->shape[1] < nk || kv->shape[2] < bs || kv->shape[3] < row_el))
                return RAD_E_SHAPE;
            const int64_t sd = (kv->rank == 4) ? kv->stride[3] : 1;
            if ((kv->dtype == RAD_I8 || is_rot) && sd != 1) return RAD_E_STRIDE;
            const int64_t so = (kv->rank == 4) ? kv->stride[2] : row_el;
            const int64_t sh = (kv->rank == 4) ? kv->stride[1] : bs * so;
            const int64_t sb = (kv->rank == 4) ? kv->stride[0] : nk * sh;
            if (is_rot && ((so & 3) != 0 || (sh & 3) != 0 || (sb & 3) != 0 ||
                           (reinterpret_cast<uintptr_t>(kv->data) & 3u) != 0u))
                return RAD_E_STRIDE;
            const int64_t blk_el = nk * bs * row_el;
            const int64_t n_blocks = (kv->rank == 4) ? kv->shape[0] : (blk_el > 0 ? rad_tensor_numel(kv) / blk_el : 0);
            if (n_blocks <= 0) return RAD_E_SHAPE;
            cfg.block_size = bs;
            cfg.n_blocks   = n_blocks;
            cfg.blocks     = n_blocks;
            cfg.sb = sb; cfg.sh = sh; cfg.so = so; cfg.sd = sd;
        }
        cfg.v_dt  = v->dtype;
        cfg.kv_dt = kv->dtype;
        if (is_rot) {
            cfg.rot_mask = rad_kv_i4r_rot_mask();
            cfg.wht_norm = rad_kv_i4r_norm(static_cast<int>(hd));
        } else if (kv->dtype == RAD_F8E4M3) {
            const double ks = rad_args_getf_or(a, "k_scale", 1.0);
            const double vs = rad_args_getf_or(a, "v_scale", 1.0);
            const float ks_f = static_cast<float>(ks);
            const float vs_f = static_cast<float>(vs);
            const bool k_ok = (ks_f > 0.0f) && std::isfinite(ks_f) && std::isfinite(1.0f / ks_f);
            const bool v_ok = (vs_f > 0.0f) && std::isfinite(vs_f) && std::isfinite(1.0f / vs_f);
            if (streamed && (!k_ok || !v_ok)) return RAD_E_INVAL;
            if (k_ok) cfg.k_inv_scale = 1.0f / ks_f;
            if (v_ok) cfg.v_inv_scale = 1.0f / vs_f;
        }
    }

    bw::drain_stale_error(streamed ? "bw_qk_norm_rope_gate_kv_store_streamed"
                          : (do_store ? "bw_qk_norm_rope_gate_kv_store" : "bw_qk_norm_rope_gate"));
    int64_t n_warps = 0, n_threads = 0;
    if (!bw_mul_i64_ok(rows, nh + nk, &n_warps) || !bw_mul_i64_ok(n_warps, 32, &n_threads) ||
        n_threads > INT64_MAX - 127)
        return RAD_E_SHAPE;
    const int64_t grid_i64 = (n_threads + 127) / 128;
    if (!bw::grid_fits_1d(grid_i64)) return RAD_E_SHAPE;
    const unsigned grid = static_cast<unsigned>(grid_i64);
    cudaStream_t cs = bw::to_cuda_stream(s);

    const void* qgp  = qg ? qg->data : nullptr;
    const void* qwp  = qw ? qw->data : nullptr;
    const void* kwp  = kw ? kw->data : nullptr;
    void*       qop  = qo ? qo->data : nullptr;
    void*       gop  = go ? go->data : nullptr;
    const void* vp   = v  ? v->data  : nullptr;
    const void* smp  = smap ? smap->data : nullptr;
    void*       kvp  = kv ? kv->data : nullptr;
    int32_t*    resp = res  ? static_cast<int32_t*>(res->data) : nullptr;
    void*       hop  = host ? host->data : nullptr;
    int32_t*    sbp  = sblk ? static_cast<int32_t*>(sblk->data) : nullptr;

    if (do_store && is_rot) {
        if (hd == 512) {
            /* Two CUDA-Graph-safe kernels at HD=512 to maintain 0 B spills / <= 160 regs. */
            bw_qk_norm_rope_gate_kernel<16, false, 0, 0, false><<<grid, 128, 0, cs>>>(
                qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, cfg);
            const int rc1 = bw::check_cuda(cudaGetLastError());
            if (rc1 != RAD_OK) return rc1;
            const int64_t smap_len = rad_tensor_numel(smap);
            const int64_t store_rows = (rows < smap_len) ? rows : smap_len;
            if (streamed) {
                return bw_launch_kv_store_rot_streamed(
                    ko->data, ko->dtype, cfg.ko_rs, cfg.ko_hs, cfg.ko_ds,
                    v->data, v->dtype, cfg.v_rs, cfg.v_hs, cfg.v_ds,
                    smap, static_cast<uint8_t*>(kv->data), resp, static_cast<uint8_t*>(hop), sbp,
                    store_rows, nk, hd, cfg.block_size, cfg.blocks, cfg.n_blocks,
                    cfg.sb, cfg.sh, cfg.so, k_bits, v_bits, cs);
            }
            return bw_launch_kv_store_rot(
                ko->data, ko->dtype, cfg.ko_rs, cfg.ko_hs, cfg.ko_ds,
                v->data, v->dtype, cfg.v_rs, cfg.v_hs, cfg.v_ds,
                smap, static_cast<uint8_t*>(kv->data),
                store_rows, nk, hd, cfg.block_size, cfg.n_blocks, cfg.sb, cfg.sh, cfg.so, k_bits, v_bits, cs);
        }
#ifdef RAD_OMNI_ONLY
#define BW_DISP_QKG_ROT_OMNI(IT, ST) \
        else if (k_bits == 6 && v_bits == 4) bw_qk_norm_rope_gate_kernel<IT, true, 6, 4, ST><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg);
#else
#define BW_DISP_QKG_ROT_OMNI(IT, ST)
#endif
#define BW_DISP_QKG_ROT(IT, ST) \
        if (k_bits == 6 && v_bits == 6) bw_qk_norm_rope_gate_kernel<IT, true, 6, 6, ST><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg); \
        BW_DISP_QKG_ROT_OMNI(IT, ST) \
        else bw_qk_norm_rope_gate_kernel<IT, true, 4, 4, ST><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg);
        if (streamed) {
            switch (hd) {
                case 32:  BW_DISP_QKG_ROT(1, true); break;
                case 64:  BW_DISP_QKG_ROT(2, true); break;
                case 128: BW_DISP_QKG_ROT(4, true); break;
                case 256: BW_DISP_QKG_ROT(8, true); break;
                default:  return RAD_E_SHAPE;
            }
        } else {
            switch (hd) {
                case 32:  BW_DISP_QKG_ROT(1, false); break;
                case 64:  BW_DISP_QKG_ROT(2, false); break;
                case 128: BW_DISP_QKG_ROT(4, false); break;
                case 256: BW_DISP_QKG_ROT(8, false); break;
                default:  return RAD_E_SHAPE;
            }
        }
#undef BW_DISP_QKG_ROT
#undef BW_DISP_QKG_ROT_OMNI
    } else if (do_store && streamed) {
        if (hd <= 64)       bw_qk_norm_rope_gate_kernel<2,  true, 0, 0, true><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg);
        else if (hd <= 128) bw_qk_norm_rope_gate_kernel<4,  true, 0, 0, true><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg);
        else if (hd <= 256) bw_qk_norm_rope_gate_kernel<8,  true, 0, 0, true><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg);
        else                bw_qk_norm_rope_gate_kernel<16, true, 0, 0, true><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg);
    } else if (do_store) {
        if (hd <= 64)       bw_qk_norm_rope_gate_kernel<2,  true, 0, 0, false><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg);
        else if (hd <= 128) bw_qk_norm_rope_gate_kernel<4,  true, 0, 0, false><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg);
        else if (hd <= 256) bw_qk_norm_rope_gate_kernel<8,  true, 0, 0, false><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg);
        else                bw_qk_norm_rope_gate_kernel<16, true, 0, 0, false><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg);
    } else {
        if (hd <= 64)       bw_qk_norm_rope_gate_kernel<2,  false, 0, 0, false><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg);
        else if (hd <= 128) bw_qk_norm_rope_gate_kernel<4,  false, 0, 0, false><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg);
        else if (hd <= 256) bw_qk_norm_rope_gate_kernel<8,  false, 0, 0, false><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg);
        else                bw_qk_norm_rope_gate_kernel<16, false, 0, 0, false><<<grid, 128, 0, cs>>>(qgp, k->data, cs_t->data, pos->data, qwp, kwp, qop, ko->data, gop, vp, smp, kvp, resp, hop, sbp, cfg);
    }
    return bw::check_cuda(cudaGetLastError());
}

}  /* namespace */

extern "C" int bw_rad_qkv_norm_rope(const RadArgs* a, RadStream s) {
    return bw_qkv_norm_rope_impl(a, s, false);
}

extern "C" int bw_rad_qkv_norm_rope_kv_store(const RadArgs* a, RadStream s) {
    return bw_qkv_norm_rope_impl(a, s, true);
}

extern "C" int bw_rad_qk_norm_rope_gate(const RadArgs* a, RadStream s) {
    return bw_qk_norm_rope_gate_impl(a, s, false, false);
}

extern "C" int bw_rad_qk_norm_rope_gate_kv_store(const RadArgs* a, RadStream s) {
    return bw_qk_norm_rope_gate_impl(a, s, true, false);
}

extern "C" int bw_rad_qk_norm_rope_gate_kv_store_streamed(const RadArgs* a, RadStream s) {
    return bw_qk_norm_rope_gate_impl(a, s, true, true);
}

/* ================================================================== qk_norm_rope / rope_table / rope_rows */

namespace {

struct QkNormRopeCfg {
    int64_t rows, hd, nh, nk, rot, rs, ds;
    uint32_t dt;
    float theta, eps, rscale, wadd;
    int v_norm, mode; /* 0=neox, 1=gptj, 2=blocks, 3=gptj_blocks, 4=imrope, 5=axial */
    int multi;
    int64_t n_comp, pcs, pms;
    bw::TensorView pos_v;
    int n_sec;
    int pad_nsec;
    int64_t sec[8], comp[8];
    int has_inv;
    float inv[128];
    int pad_tail;
};
static_assert(sizeof(QkNormRopeCfg) == 26 * sizeof(int64_t) + 140 * sizeof(int) + sizeof(bw::TensorView),
              "QkNormRopeCfg must have no implicit padding");

struct RopeTableInv {
    int has_inv;
    float inv[128];
};
static_assert(sizeof(RopeTableInv) == 129 * sizeof(int),
              "RopeTableInv must have no implicit padding");

/* 1 warp per head (Q heads + K heads + optional V-norm heads), arbitrary head_dim.
 * Uses host-precomputed double-precision inv[] (for half <= 128) to match libref/ref_attn.cpp
 * at long-context positions (pos >= 16384) and eliminate per-element powf(). */
__global__ void bw_qk_norm_rope_kernel(void* qkv, const void* pos,
                                       const void* qw, bw::TensorView qwv,
                                       const void* kw, bw::TensorView kwv,
                                       QkNormRopeCfg cfg) {
    const int64_t qk_h = cfg.nh + cfg.nk;
    const int64_t total_h = qk_h + (cfg.v_norm ? cfg.nk : 0);
    const int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= cfg.rows * total_h) return;

    const int64_t m = wid / total_h;
    const int64_t h = wid % total_h;
    const int64_t base = m * cfg.rs + h * cfg.hd * cfg.ds;

    /* 1. Per-head RMSNorm (rounded to qkv dtype before RoPE!). */
    float ss = 0.0f;
    for (int64_t d = lane; d < cfg.hd; d += 32) {
        const float x = bw::ld_dt(cfg.dt, qkv, base + d * cfg.ds);
        ss = fmaf(x, x, ss);
    }
    ss = bw::warp_sum_f32(ss);
    const float sc = rsqrtf(ss / static_cast<float>(cfg.hd) + cfg.eps);

    const bool is_v = (h >= qk_h);
    const void* wptr = is_v ? nullptr : ((h < cfg.nh) ? qw : kw);
    const bw::TensorView wv = (h < cfg.nh) ? qwv : kwv;
    const int64_t ws = wptr ? bw::laststride(wv) : 1;
    for (int64_t d = lane; d < cfg.hd; d += 32) {
        float x = bw::ld_dt(cfg.dt, qkv, base + d * cfg.ds) * sc;
        if (wptr) x *= (bw::ld_dt(wv.dtype, wptr, d * ws) + cfg.wadd);
        bw::st_dt(cfg.dt, qkv, base + d * cfg.ds, x);
    }
    __syncwarp();

    if (is_v || cfg.rot <= 0 || !pos) return;

    /* 2. Load positions for row m. */
    float p[8];
    const float div = (cfg.rscale != 0.0f) ? cfg.rscale : 1.0f;
    auto ld_pos = [&](int64_t off) -> float {
        const uint32_t pdt = cfg.pos_v.dtype;
        const bool flt = (pdt == RAD_F32 || pdt == RAD_BF16 || pdt == RAD_F16);
        const float raw = flt ? bw::ld_dt(pdt, pos, off) : static_cast<float>(bw::ld_int(pdt, pos, off));
        return raw / div;
    };
    if (cfg.multi) {
        for (int c = 0; c < 8; ++c)
            p[c] = (c < cfg.n_comp) ? ld_pos(static_cast<int64_t>(c) * cfg.pcs + m * cfg.pms) : 0.0f;
    } else {
        const float one = ld_pos(bw::offlin(cfg.pos_v, m));
        for (int c = 0; c < 8; ++c) p[c] = one;
    }

    const int64_t half = cfg.rot >> 1;
    if (cfg.mode == 2 || cfg.mode == 3) {
        /* blocks / gptj_blocks */
        const bool adjacent = (cfg.mode == 3);
        int64_t start = 0;
        int64_t pair_base = 0;
        for (int c = 0; c < cfg.n_sec; ++c) {
            const int64_t sc_len = cfg.sec[c];
            const float pc = p[cfg.comp[c]];
            for (int64_t j = lane; j < sc_len; j += 32) {
                const float inv = cfg.has_inv
                    ? cfg.inv[pair_base + j]
                    : (1.0f / static_cast<float>(pow(static_cast<double>(cfg.theta),
                                                     static_cast<double>(static_cast<float>(j) / static_cast<float>(sc_len)))));
                const double ang = static_cast<double>(pc * inv);
                const float cs = static_cast<float>(cos(ang));
                const float sn = static_cast<float>(sin(ang));
                const int64_t i0 = adjacent ? (start + 2 * j) : (start + j);
                const int64_t i1 = adjacent ? (start + 2 * j + 1) : (start + sc_len + j);
                const float x0 = bw::ld_dt(cfg.dt, qkv, base + i0 * cfg.ds);
                const float x1 = bw::ld_dt(cfg.dt, qkv, base + i1 * cfg.ds);
                bw::st_dt(cfg.dt, qkv, base + i0 * cfg.ds, x0 * cs - x1 * sn);
                bw::st_dt(cfg.dt, qkv, base + i1 * cfg.ds, x0 * sn + x1 * cs);
            }
            start += 2 * sc_len;
            pair_base += sc_len;
        }
        return;
    }

    /* neox (0), gptj (1), imrope (4), axial (5) */
    for (int64_t i = lane; i < half; i += 32) {
        int comp = 0;
        float inv = cfg.has_inv
            ? cfg.inv[i]
            : (1.0f / static_cast<float>(pow(static_cast<double>(cfg.theta),
                                             static_cast<double>(static_cast<float>(2 * i) / static_cast<float>(cfg.rot)))));
        if (cfg.mode == 4 && cfg.multi && cfg.n_sec >= 3) {
            if ((i % 3) == 1 && i < 3 * cfg.sec[1]) comp = 1;
            else if ((i % 3) == 2 && i < 3 * cfg.sec[2]) comp = 2;
        } else if (cfg.mode == 5 && cfg.n_sec > 0) {
            int64_t st = 0;
            for (int c = 0; c < cfg.n_sec; ++c) {
                if (i < st + cfg.sec[c]) {
                    comp = cfg.multi ? c : 0;
                    if (!cfg.has_inv) {
                        inv = 1.0f / static_cast<float>(
                            pow(static_cast<double>(cfg.theta),
                                static_cast<double>(static_cast<float>(2 * (i - st)) / static_cast<float>(2 * cfg.sec[c]))));
                    }
                    break;
                }
                st += cfg.sec[c];
            }
        }
        const double ang = static_cast<double>(p[comp] * inv);
        const float cs = static_cast<float>(cos(ang));
        const float sn = static_cast<float>(sin(ang));
        const int64_t i0 = (cfg.mode == 1) ? (2 * i) : i;
        const int64_t i1 = (cfg.mode == 1) ? (2 * i + 1) : (i + half);
        const float x0 = bw::ld_dt(cfg.dt, qkv, base + i0 * cfg.ds);
        const float x1 = bw::ld_dt(cfg.dt, qkv, base + i1 * cfg.ds);
        bw::st_dt(cfg.dt, qkv, base + i0 * cfg.ds, x0 * cs - x1 * sn);
        bw::st_dt(cfg.dt, qkv, base + i1 * cfg.ds, x0 * sn + x1 * cs);
    }
}

__global__ void bw_rope_table_kernel(const void* pos, bw::TensorView pv,
                                     void* cs, bw::TensorView csv,
                                     int64_t M, int64_t rows, int64_t rot, int64_t den,
                                     float theta, float rscale, RadYarn yarn, RopeTableInv ti) {
    const int64_t half = rot >> 1;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * half) return;
    const int64_t m = idx / half;
    const int64_t i = idx % half;
    const int64_t pp = bw::ld_int(pv.dtype, pos, bw::offlin(pv, m));
    if (pp < 0 || pp >= rows) return;
    const float p = static_cast<float>(pp) / ((rscale != 0.0f) ? rscale : 1.0f);
    float inv;
    if (ti.has_inv) {
        inv = ti.inv[i];
    } else {
        const float base_inv = 1.0f / static_cast<float>(
            pow(static_cast<double>(theta),
                static_cast<double>(static_cast<float>(2 * i) / static_cast<float>(den))));
        inv = yarn.frequency(base_inv, static_cast<int>(i));
    }
    const double ang = static_cast<double>(p * inv);
    const float cs_v = static_cast<float>(cos(ang));
    const float sn   = static_cast<float>(sin(ang));
    bw::st_dt(csv.dtype, cs, bw::offlin(csv, pp * rot + i), cs_v * yarn.magnitude);
    bw::st_dt(csv.dtype, cs, bw::offlin(csv, pp * rot + half + i), sn * yarn.magnitude);
}

__global__ void bw_ds41_rope_rows_kernel(void* x, bw::TensorView xv,
                                         const void* cs, bw::TensorView csv,
                                         const void* pos, bw::TensorView pv,
                                         int64_t M, int64_t rows, int64_t nh, int64_t hd,
                                         int64_t rot, int64_t off, int gptj, float sign) {
    const int64_t half = rot >> 1;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * nh * half) return;
    const int64_t i = idx % half;
    const int64_t t = idx / half;
    const int64_t h = t % nh;
    const int64_t m = t / nh;
    const int64_t p = bw::ld_int(pv.dtype, pos, bw::offlin(pv, m));
    if (p < 0 || p >= rows) return;
    const int64_t cb = bw::rowoff(csv, p, rot), css = bw::laststride(csv);
    const int64_t xb = bw::rowoff(xv, m, nh * hd), xs = bw::laststride(xv);
    const int64_t ia = h * hd + off + (gptj ? 2 * i : i);
    const int64_t ib = gptj ? (ia + 1) : (ia + half);
    const float c = bw::ld_dt(csv.dtype, cs, cb + i * css);
    const float s = sign * bw::ld_dt(csv.dtype, cs, cb + (half + i) * css);
    const float va = bw::ld_dt(xv.dtype, x, xb + ia * xs);
    const float vb = bw::ld_dt(xv.dtype, x, xb + ib * xs);
    bw::st_dt(xv.dtype, x, xb + ia * xs, va * c - vb * s);
    bw::st_dt(xv.dtype, x, xb + ib * xs, va * s + vb * c);
}

}  /* namespace */

extern "C" int bw_rad_qk_norm_rope(const RadArgs* a, RadStream s) {
    const RadTensor* qkv = rad_arg_in(a, 0);
    const RadTensor* pos = rad_arg_in(a, 1);
    const RadTensor* qw  = rad_arg_in(a, 2);
    const RadTensor* kw  = rad_arg_in(a, 3);
    if (!qkv) return RAD_E_INVAL;
    if (!bw::is_float_dt(qkv->dtype) ||
        (qw && !bw::is_float_dt(qw->dtype)) || (kw && !bw::is_float_dt(kw->dtype)))
        return RAD_E_DTYPE;

    QkNormRopeCfg cfg;
    std::memset(&cfg, 0, sizeof cfg);
    cfg.hd     = rad_args_geti_or(a, "head_dim", 0);
    cfg.nh     = rad_args_geti_or(a, "n_head", 0);
    cfg.nk     = rad_args_geti_or(a, "n_head_kv", 0);
    cfg.theta  = static_cast<float>(rad_args_getf_or(a, "theta", 10000.0));
    cfg.eps    = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    cfg.rscale = static_cast<float>(rad_args_getf_or(a, "scale", 1.0));
    cfg.wadd   = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    cfg.v_norm = static_cast<int>(rad_args_geti_or(a, "v_norm", 0));
    cfg.rot    = rad_args_geti_or(a, "rotary_dim", cfg.hd);
    if (cfg.hd <= 0 || cfg.nh <= 0 || cfg.nk < 0 || cfg.rot < 0 || cfg.rot > cfg.hd || (cfg.rot & 1))
        return RAD_E_SHAPE;
    if ((qw && rad_tensor_numel(qw) < cfg.hd) || (kw && rad_tensor_numel(kw) < cfg.hd))
        return RAD_E_SHAPE;
    const bool turn = (cfg.rot > 0);
    if (turn && !pos) return RAD_E_INVAL;

    const char* ms = rad_args_gets_or(a, "mode", "neox");
    if (std::strcmp(ms, "neox") == 0)             cfg.mode = 0;
    else if (std::strcmp(ms, "gptj") == 0)        cfg.mode = 1;
    else if (std::strcmp(ms, "blocks") == 0)      cfg.mode = 2;
    else if (std::strcmp(ms, "gptj_blocks") == 0) cfg.mode = 3;
    else if (std::strcmp(ms, "imrope") == 0)      cfg.mode = 4;
    else if (std::strcmp(ms, "axial") == 0)       cfg.mode = 5;
    else return RAD_E_UNSUPPORTED;

    if (turn && (cfg.mode == 2 || cfg.mode == 3 || cfg.mode == 4 || cfg.mode == 5)) {
        const char* ss = rad_args_gets(a, "sections");
        if (ss) {
            const char* p = ss;
            while (*p && cfg.n_sec < 8) {
                char* end = nullptr;
                long long v = std::strtoll(p, &end, 10);
                if (end == p) { ++p; continue; }
                cfg.sec[cfg.n_sec++] = v;
                p = end;
            }
        }
        if ((cfg.mode == 4 && cfg.n_sec < 3) || (cfg.mode != 4 && cfg.n_sec <= 0)) return RAD_E_SHAPE;
        int64_t tot = 0;
        for (int c = 0; c < cfg.n_sec; ++c) {
            if (cfg.sec[c] <= 0) return RAD_E_SHAPE;
            tot += cfg.sec[c];
            cfg.comp[c] = c;
        }
        if ((cfg.mode == 2 || cfg.mode == 3 || cfg.mode == 5) && 2 * tot != cfg.rot)
            return RAD_E_SHAPE;
        if (cfg.mode == 2 || cfg.mode == 3) {
            if (const char* cs = rad_args_gets(a, "comps")) {
                int k = 0;
                const char* p = cs;
                while (*p && k < 8) {
                    char* end = nullptr;
                    long long v = std::strtoll(p, &end, 10);
                    if (end == p) { ++p; continue; }
                    cfg.comp[k++] = v;
                    p = end;
                }
                if (k != cfg.n_sec) return RAD_E_SHAPE;
            }
            for (int c = 0; c < cfg.n_sec; ++c)
                if (cfg.comp[c] < 0 || cfg.comp[c] >= 8) return RAD_E_SHAPE;
        }
    }

    const int64_t stride_row = (cfg.nh + 2 * cfg.nk) * cfg.hd;
    cfg.multi  = (pos && pos->rank >= 2) ? 1 : 0;
    cfg.n_comp = cfg.multi ? pos->shape[0] : 1;
    cfg.rows   = !pos ? bw::tensor_rows_for(qkv, stride_row)
                      : (cfg.multi ? pos->shape[1] : rad_tensor_numel(pos));
    if (cfg.rows <= 0 || rad_tensor_numel(qkv) < cfg.rows * stride_row) return RAD_E_SHAPE;
    if (turn) {
        if (cfg.multi) {
            if (cfg.mode == 0 || cfg.mode == 1) return RAD_E_SHAPE;
            if (cfg.mode == 4 && cfg.n_comp < 3) return RAD_E_SHAPE;
            if (cfg.mode == 5 && cfg.n_comp < cfg.n_sec) return RAD_E_SHAPE;
        }
        for (int c = 0; (cfg.mode == 2 || cfg.mode == 3) && c < cfg.n_sec; ++c)
            if (cfg.comp[c] < 0 || cfg.comp[c] >= cfg.n_comp) return RAD_E_SHAPE;
    }
    cfg.pcs   = cfg.multi ? pos->stride[0] : 0;
    cfg.pms   = cfg.multi ? pos->stride[1] : 0;
    cfg.pos_v = bw::make_view(pos);
    cfg.rs    = bw::row_stride(qkv, stride_row);
    cfg.ds    = (qkv->rank > 0) ? qkv->stride[qkv->rank - 1] : 1;
    cfg.dt    = qkv->dtype;

    /* Precompute exact libref-matched inv[] on host when half <= 128 (float ratio widened to double). */
    const int64_t half = cfg.rot >> 1;
    if (turn && half > 0 && half <= 128) {
        cfg.has_inv = 1;
        if (cfg.mode == 2 || cfg.mode == 3 || cfg.mode == 5) {
            int64_t idx = 0;
            for (int c = 0; c < cfg.n_sec; ++c) {
                const int64_t sl = cfg.sec[c];
                for (int64_t j = 0; j < sl; ++j) {
                    cfg.inv[idx++] = 1.0f / static_cast<float>(
                        std::pow(static_cast<double>(cfg.theta),
                                 static_cast<double>(static_cast<float>(j) / static_cast<float>(sl))));
                }
            }
        } else {
            for (int64_t i = 0; i < half; ++i) {
                cfg.inv[i] = 1.0f / static_cast<float>(
                    std::pow(static_cast<double>(cfg.theta),
                             static_cast<double>(static_cast<float>(2 * i) / static_cast<float>(cfg.rot))));
            }
        }
    }

    bw::drain_stale_error("bw_qk_norm_rope");
    const int64_t total_h = cfg.nh + cfg.nk + (cfg.v_norm ? cfg.nk : 0);
    const unsigned grid = static_cast<unsigned>((cfg.rows * total_h * 32 + 127) / 128);
    bw_qk_norm_rope_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
        qkv->data, pos ? pos->data : nullptr,
        qw ? qw->data : nullptr, bw::make_view(qw),
        kw ? kw->data : nullptr, bw::make_view(kw), cfg);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_rope_table(const RadArgs* a, RadStream s) {
    const RadTensor* pos = rad_arg_in(a, 0);
    const RadTensor* cs  = rad_arg_in(a, 1);
    if (!pos || !cs) return RAD_E_INVAL;
    if (!bw::is_float_dt(cs->dtype)) return RAD_E_DTYPE;
    const int64_t rot = rad_args_geti_or(a, "rot", 0);
    const int64_t hd  = rad_args_geti_or(a, "head_dim", 0);
    const float theta = static_cast<float>(rad_args_getf_or(a, "theta", 10000.0));
    const float rscale = static_cast<float>(rad_args_getf_or(a, "scale", 1.0));
    if (rot < 2 || (rot & 1)) return RAD_E_SHAPE;
    const char* lad = rad_args_gets_or(a, "ladder", "rotary");
    int64_t den = rot;
    if (std::strcmp(lad, "head") == 0) {
        if (hd <= 0) return RAD_E_SHAPE;
        den = hd;
    } else if (std::strcmp(lad, "rotary") != 0) {
        return RAD_E_UNSUPPORTED;
    }
    const int64_t M = rad_tensor_numel(pos);
    const int64_t cs_nel = rad_tensor_numel(cs);
    if (M <= 0 || cs_nel <= 0 || (cs_nel % rot) != 0) return RAD_E_SHAPE;
    const int64_t rows = cs_nel / rot;
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn) || (yarn.factor != 0.0f && rscale != 1.0f)) return RAD_E_INVAL;

    RopeTableInv ti;
    std::memset(&ti, 0, sizeof ti);
    const int64_t half = rot >> 1;
    if (half <= 128) {
        ti.has_inv = 1;
        for (int64_t i = 0; i < half; ++i) {
            const float base_inv = 1.0f / static_cast<float>(
                std::pow(static_cast<double>(theta),
                         static_cast<double>(static_cast<float>(2 * i) / static_cast<float>(den))));
            ti.inv[i] = yarn.frequency(base_inv, static_cast<int>(i));
        }
    }

    bw::drain_stale_error("bw_rope_table");
    const int64_t total = M * half;
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    bw_rope_table_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        pos->data, bw::make_view(pos), cs->data, bw::make_view(cs),
        M, rows, rot, den, theta, rscale, yarn, ti);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_ds41_rope_rows(const RadArgs* a, RadStream s) {
    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* cs  = rad_arg_in(a, 1);
    const RadTensor* pos = rad_arg_in(a, 2);
    if (!x || !cs || !pos) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(cs->dtype)) return RAD_E_DTYPE;
    const int64_t nh  = rad_args_geti_or(a, "n_head", 0);
    const int64_t hd  = rad_args_geti_or(a, "head_dim", 0);
    const int64_t rot = rad_args_geti_or(a, "rot", 0);
    const int64_t off = rad_args_geti_or(a, "off", -1);
    const int64_t inv = rad_args_geti_or(a, "inverse", -1);
    const char* mode  = rad_args_gets_or(a, "mode", "");
    const int gptj = (std::strcmp(mode, "gptj") == 0) ? 1 : 0;
    if (!gptj && std::strcmp(mode, "neox") != 0) return RAD_E_UNSUPPORTED;
    if (nh < 1 || hd < 2 || rot < 2 || (rot & 1) || off < 0 || off + rot > hd || (inv != 0 && inv != 1))
        return RAD_E_SHAPE;
    if (x->rank != 2 || x->shape[0] < 1 || x->shape[1] != nh * hd ||
        cs->rank != 2 || cs->shape[1] != rot || rad_tensor_numel(pos) != x->shape[0])
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_ds41_rope_rows");
    const int64_t M = x->shape[0];
    const int64_t total = M * nh * (rot >> 1);
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    bw_ds41_rope_rows_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), cs->data, bw::make_view(cs),
        pos->data, bw::make_view(pos), M, cs->shape[0], nh, hd, rot, off, gptj, inv ? -1.0f : 1.0f);
    return bw::check_cuda(cudaGetLastError());
}
