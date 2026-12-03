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
    if (!bw::is_float_dt(kv->dtype) && kv->dtype != RAD_F8E4M3 && kv->dtype != RAD_I8)
        return RAD_E_DTYPE;

    const int64_t hd = rad_args_geti_or(a, "head_dim", 0);
    const int64_t nk = rad_args_geti_or(a, "n_head_kv", 0);
    const int64_t bs = rad_args_geti_or(a, "block_size", 16);
    /* Derive active rows strictly from `slot_mapping` operand (never band ceiling `M`). */
    const int64_t rows = rad_tensor_numel(smap);
    const int64_t row_w = nk * hd;
    if (hd <= 0 || nk <= 0 || bs <= 0 || rows <= 0 ||
        rad_tensor_numel(k) < rows * row_w || rad_tensor_numel(v) < rows * row_w)
        return RAD_E_SHAPE;

    const int64_t k_rs = bw::row_stride(k, row_w);
    const int64_t v_rs = bw::row_stride(v, row_w);
    const int64_t k_hs = (k->rank >= 3) ? k->stride[k->rank - 2] : hd;
    const int64_t v_hs = (v->rank >= 3) ? v->stride[v->rank - 2] : hd;
    const int64_t k_ds = (k->rank > 0) ? k->stride[k->rank - 1] : 1;
    const int64_t v_ds = (v->rank > 0) ? v->stride[v->rank - 1] : 1;

    const int64_t sd = (kv->rank == 4) ? kv->stride[3] : 1;
    if (kv->dtype == RAD_I8 && sd != 1) return RAD_E_STRIDE;
    const int64_t so = (kv->rank == 4) ? kv->stride[2] : (kv->dtype == RAD_I8 ? (2 * hd + 4) : (2 * hd));
    const int64_t sh = (kv->rank == 4) ? kv->stride[1] : bs * so;
    const int64_t sb = (kv->rank == 4) ? kv->stride[0] : nk * sh;
    const int64_t blk_el = nk * bs * (kv->dtype == RAD_I8 ? (2 * hd + 4) : (2 * hd));
    const int64_t n_blocks = (kv->rank == 4) ? kv->shape[0] : (blk_el > 0 ? rad_tensor_numel(kv) / blk_el : 0);
    if (n_blocks <= 0) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_kv_store");
    if (kv->dtype == RAD_I8) {
        const int64_t n_warps = rows * nk;
        const unsigned grid = static_cast<unsigned>((n_warps * 32 + 255) / 256);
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
        const int64_t total = rows * nk * hd;
        const unsigned grid = static_cast<unsigned>((total + 255) / 256);
        bw_kv_store_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            k->data, v->data, smap->data, bw::make_view(smap), kv->data,
            rows, nk, hd, bs, n_blocks, k_rs, k_hs, k_ds, v_rs, v_hs, v_ds, sb, sh, so, sd,
            k->dtype, v->dtype, kv->dtype, k_inv, v_inv);
    }
    return bw::check_cuda(cudaGetLastError());
}

/* ================================================================== fused qkv_norm_rope_kv_store
 *
 * Register-resident 1-warp-per-(row, head) kernel for head_dim == 128 (Ripple-65B & standard
 * transformers): fuses Q RMSNorm, K RMSNorm, optional weightless V RMSNorm / v_from_k, NeoX RoPE
 * (or NoPE when rotary_dim == 0), and paged KV store (bf16, f16, fp8_e4m3, or i8) into ONE launch!
 */
namespace {

struct QkvRopeInv64 {
    float inv[64];
};

__global__ __launch_bounds__(128, 6) void bw_qkv_norm_rope_kv_store_hd128_kernel(
    void* q, void* k, void* v,
    const void* positions, bw::TensorView pos_v,
    const void* q_w, bw::TensorView qw_v,
    const void* k_w, bw::TensorView kw_v,
    const void* slot_mapping, bw::TensorView sm_v,
    void* kv_cache,
    int64_t rows, int64_t n_head, int64_t n_head_kv,
    int64_t rotary_dim, int64_t den, QkvRopeInv64 rope_inv, float rscale,
    float eps, float wadd, int v_from_k, int v_norm,
    int64_t q_rs, int64_t q_hs, int64_t q_ds, uint32_t q_dt,
    int64_t k_rs, int64_t k_hs, int64_t k_ds, uint32_t k_dt,
    int64_t v_rs, int64_t v_hs, int64_t v_ds, uint32_t v_dt,
    int64_t block_size, int64_t n_blocks,
    int64_t sb, int64_t sh, int64_t so, int64_t sd, uint32_t kv_dt,
    float k_inv_scale, float v_inv_scale) {
    const int64_t total_h = n_head + n_head_kv;
    const int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    if (wid >= rows * total_h) return;

    __shared__ float s_head[4][128];

    const int64_t r = wid / total_h;
    const int64_t h = wid % total_h;

    /* NeoX pairs are in-lane for rotary_dim==128 or ladder=="head" (den==128):
     *   (i0, i2) = (lane, lane+64) and (i1, i3) = (lane+32, lane+96).
     * For partial ladder=="rotary" (0 < rotary_dim < 128 && den == rotary_dim), stage through
     * s_head[warp_in_cta][128] (2 KB/CTA) so exact (i, i + half_rot) pairs rotate cleanly! */
    const int i0 = lane;
    const int i1 = lane + 32;
    const int i2 = lane + 64;
    const int i3 = lane + 96;
    const int half_rot = static_cast<int>(rotary_dim >> 1);
    const bool partial_rot_ladder = (half_rot > 0 && half_rot < 64 && den == rotary_dim);

    auto load_pos = [&]() -> float {
        const uint32_t dt = pos_v.dtype;
        const int64_t off = bw::offlin(pos_v, r);
        const bool is_flt = (dt == RAD_F32 || dt == RAD_BF16 || dt == RAD_F16);
        const float raw = is_flt ? bw::ld_dt(dt, positions, off)
                                 : static_cast<float>(bw::ld_int(dt, positions, off));
        return raw / ((rscale != 0.0f) ? rscale : 1.0f);
    };

    auto apply_neox = [&](float& a0, float& a1, float& a2, float& a3, float pos_val) {
        if (half_rot <= 0) return;
        if (partial_rot_ladder) {
            float* sh_w = s_head[warp_in_cta];
            sh_w[i0] = a0; sh_w[i1] = a1; sh_w[i2] = a2; sh_w[i3] = a3;
            __syncwarp();
            for (int p = lane; p < half_rot; p += 32) {
                const double ang = static_cast<double>(pos_val) * static_cast<double>(rope_inv.inv[p]);
                const float cs = static_cast<float>(cos(ang));
                const float sn = static_cast<float>(sin(ang));
                const float xlo = sh_w[p];
                const float xhi = sh_w[p + half_rot];
                sh_w[p]            = xlo * cs - xhi * sn;
                sh_w[p + half_rot] = xlo * sn + xhi * cs;
            }
            __syncwarp();
            a0 = sh_w[i0]; a1 = sh_w[i1]; a2 = sh_w[i2]; a3 = sh_w[i3];
            return;
        }
        if (i0 < half_rot) {
            const double ang = static_cast<double>(pos_val) * static_cast<double>(rope_inv.inv[i0]);
            const float cs = static_cast<float>(cos(ang));
            const float sn = static_cast<float>(sin(ang));
            const float n0 = a0 * cs - a2 * sn;
            const float n2 = a0 * sn + a2 * cs;
            a0 = n0; a2 = n2;
        }
        if (i1 < half_rot) {
            const double ang = static_cast<double>(pos_val) * static_cast<double>(rope_inv.inv[i1]);
            const float cs = static_cast<float>(cos(ang));
            const float sn = static_cast<float>(sin(ang));
            const float n1 = a1 * cs - a3 * sn;
            const float n3 = a1 * sn + a3 * cs;
            a1 = n1; a3 = n3;
        }
    };

    if (h < n_head) {
        /* Q head: RMSNorm + optional NeoX RoPE -> store back to Q. */
        const int64_t qb  = r * q_rs + h * q_hs;
        const int64_t qws = bw::laststride(qw_v);
        float x0 = bw::ld_dt(q_dt, q, qb + i0 * q_ds);
        float x1 = bw::ld_dt(q_dt, q, qb + i1 * q_ds);
        float x2 = bw::ld_dt(q_dt, q, qb + i2 * q_ds);
        float x3 = bw::ld_dt(q_dt, q, qb + i3 * q_ds);
        const float ss = bw::warp_sum_f32(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        x0 = bw::round_dt(q_dt, x0 * inv * (bw::ld_dt(qw_v.dtype, q_w, i0 * qws) + wadd));
        x1 = bw::round_dt(q_dt, x1 * inv * (bw::ld_dt(qw_v.dtype, q_w, i1 * qws) + wadd));
        x2 = bw::round_dt(q_dt, x2 * inv * (bw::ld_dt(qw_v.dtype, q_w, i2 * qws) + wadd));
        x3 = bw::round_dt(q_dt, x3 * inv * (bw::ld_dt(qw_v.dtype, q_w, i3 * qws) + wadd));
        if (half_rot > 0) {
            const float pv = load_pos();
            apply_neox(x0, x1, x2, x3, pv);
        }
        bw::st_dt(q_dt, q, qb + i0 * q_ds, x0);
        bw::st_dt(q_dt, q, qb + i1 * q_ds, x1);
        bw::st_dt(q_dt, q, qb + i2 * q_ds, x2);
        bw::st_dt(q_dt, q, qb + i3 * q_ds, x3);
        return;
    }

    /* KV head: RMSNorm K + optional NeoX RoPE + optional V norm / v_from_k + KV store! */
    const int64_t kh  = h - n_head;
    const int64_t kb  = r * k_rs + kh * k_hs;
    const int64_t vb  = r * v_rs + kh * v_hs;
    const int64_t kws = bw::laststride(kw_v);

    float k0 = bw::ld_dt(k_dt, k, kb + i0 * k_ds);
    float k1 = bw::ld_dt(k_dt, k, kb + i1 * k_ds);
    float k2 = bw::ld_dt(k_dt, k, kb + i2 * k_ds);
    float k3 = bw::ld_dt(k_dt, k, kb + i3 * k_ds);

    float v0 = v_from_k ? k0 : bw::ld_dt(v_dt, v, vb + i0 * v_ds);
    float v1 = v_from_k ? k1 : bw::ld_dt(v_dt, v, vb + i1 * v_ds);
    float v2 = v_from_k ? k2 : bw::ld_dt(v_dt, v, vb + i2 * v_ds);
    float v3 = v_from_k ? k3 : bw::ld_dt(v_dt, v, vb + i3 * v_ds);

    const float kss = bw::warp_sum_f32(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
    const float kinv = rsqrtf(kss * (1.0f / 128.0f) + eps);
    k0 = bw::round_dt(k_dt, k0 * kinv * (bw::ld_dt(kw_v.dtype, k_w, i0 * kws) + wadd));
    k1 = bw::round_dt(k_dt, k1 * kinv * (bw::ld_dt(kw_v.dtype, k_w, i1 * kws) + wadd));
    k2 = bw::round_dt(k_dt, k2 * kinv * (bw::ld_dt(kw_v.dtype, k_w, i2 * kws) + wadd));
    k3 = bw::round_dt(k_dt, k3 * kinv * (bw::ld_dt(kw_v.dtype, k_w, i3 * kws) + wadd));
    if (half_rot > 0) {
        const float pv = load_pos();
        apply_neox(k0, k1, k2, k3, pv);
        k0 = bw::round_dt(k_dt, k0);
        k1 = bw::round_dt(k_dt, k1);
        k2 = bw::round_dt(k_dt, k2);
        k3 = bw::round_dt(k_dt, k3);
    }
    bw::st_dt(k_dt, k, kb + i0 * k_ds, k0);
    bw::st_dt(k_dt, k, kb + i1 * k_ds, k1);
    bw::st_dt(k_dt, k, kb + i2 * k_ds, k2);
    bw::st_dt(k_dt, k, kb + i3 * k_ds, k3);

    if (v_norm) {
        const float vss = bw::warp_sum_f32(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        const float vinv = rsqrtf(vss * (1.0f / 128.0f) + eps);
        v0 = bw::round_dt(v_dt, v0 * vinv);
        v1 = bw::round_dt(v_dt, v1 * vinv);
        v2 = bw::round_dt(v_dt, v2 * vinv);
        v3 = bw::round_dt(v_dt, v3 * vinv);
    }
    if (v_norm || v_from_k) {
        bw::st_dt(v_dt, v, vb + i0 * v_ds, v0);
        bw::st_dt(v_dt, v, vb + i1 * v_ds, v1);
        bw::st_dt(v_dt, v, vb + i2 * v_ds, v2);
        bw::st_dt(v_dt, v, vb + i3 * v_ds, v3);
    }

    const int64_t slot = bw::ld_int(sm_v.dtype, slot_mapping, bw::offlin(sm_v, r));
    if (slot < 0) return;
    const int64_t blk = slot / block_size;
    if (blk >= n_blocks) return;
    const int64_t off = slot % block_size;

    if (kv_dt == RAD_I8) {
        uint8_t* row_ptr = static_cast<uint8_t*>(kv_cache) + blk * sb + kh * sh + off * so;
        /* K half */
        float kam = fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3)));
        kam = bw::warp_max_f32(kam);
        const uint16_t khs = bw::f32_to_f16(fminf(kam / 127.0f, 515.0f));
        const float ksc = bw::f16_to_f32(khs);
        int8_t* kc = reinterpret_cast<int8_t*>(row_ptr);
        auto q8 = [&](float x, float sc) -> int8_t {
            const float qv = (sc > 0.0f) ? rintf(x / sc) : 0.0f;
            return static_cast<int8_t>(fminf(fmaxf(qv, -127.0f), 127.0f));
        };
        kc[i0] = q8(k0, ksc); kc[i1] = q8(k1, ksc); kc[i2] = q8(k2, ksc); kc[i3] = q8(k3, ksc);
        /* V half */
        float vam = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        vam = bw::warp_max_f32(vam);
        const uint16_t vhs = bw::f32_to_f16(fminf(vam / 127.0f, 515.0f));
        const float vsc = bw::f16_to_f32(vhs);
        int8_t* vc = kc + 128;
        vc[i0] = q8(v0, vsc); vc[i1] = q8(v1, vsc); vc[i2] = q8(v2, vsc); vc[i3] = q8(v3, vsc);
        if (lane == 0) {
            row_ptr[256] = static_cast<uint8_t>(khs & 0xFFu);
            row_ptr[257] = static_cast<uint8_t>(khs >> 8);
            row_ptr[258] = static_cast<uint8_t>(vhs & 0xFFu);
            row_ptr[259] = static_cast<uint8_t>(vhs >> 8);
        }
    } else {
        const int64_t dst = blk * sb + kh * sh + off * so;
        bw::st_dt(kv_dt, kv_cache, dst + i0 * sd, k0 * k_inv_scale);
        bw::st_dt(kv_dt, kv_cache, dst + i1 * sd, k1 * k_inv_scale);
        bw::st_dt(kv_dt, kv_cache, dst + i2 * sd, k2 * k_inv_scale);
        bw::st_dt(kv_dt, kv_cache, dst + i3 * sd, k3 * k_inv_scale);
        bw::st_dt(kv_dt, kv_cache, dst + (128 + i0) * sd, v0 * v_inv_scale);
        bw::st_dt(kv_dt, kv_cache, dst + (128 + i1) * sd, v1 * v_inv_scale);
        bw::st_dt(kv_dt, kv_cache, dst + (128 + i2) * sd, v2 * v_inv_scale);
        bw::st_dt(kv_dt, kv_cache, dst + (128 + i3) * sd, v3 * v_inv_scale);
    }
}

}  /* namespace */

extern "C" int bw_rad_qkv_norm_rope_kv_store(const RadArgs* a, RadStream s) {
    const RadTensor* q    = rad_arg_in(a, 0);
    const RadTensor* k    = rad_arg_in(a, 1);
    const RadTensor* v    = rad_arg_in(a, 2);
    const RadTensor* pos  = rad_arg_in(a, 3);
    const RadTensor* qw   = rad_arg_in(a, 4);
    const RadTensor* kw   = rad_arg_in(a, 5);
    const RadTensor* smap = rad_arg_in(a, 6);
    const RadTensor* kv   = rad_arg_in(a, 7);
    if (!k || !v || !pos || !kw || !smap || !kv) return RAD_E_INVAL;

    const int64_t hd  = rad_args_geti_or(a, "head_dim", 0);
    const int64_t nh  = rad_args_geti_or(a, "n_head", 0);
    const int64_t nk  = rad_args_geti_or(a, "n_head_kv", 0);
    const int64_t bs  = rad_args_geti_or(a, "block_size", 16);
    const int64_t rot = rad_args_geti_or(a, "rotary_dim", hd);
    const int v_from_k = static_cast<int>(rad_args_geti_or(a, "v_from_k", 0));
    const int v_norm   = static_cast<int>(rad_args_geti_or(a, "v_norm", 1));
    if (v_from_k && !v_norm) return RAD_E_INVAL;
    const float theta  = static_cast<float>(rad_args_getf_or(a, "theta", 10000.0));
    const float eps    = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float rscale = static_cast<float>(rad_args_getf_or(a, "scale", 1.0));
    const float wadd   = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    const RadYarn yarn = rad_yarn_args(a);
    const RadLlama3 l3 = rad_llama3_args(a);
    if (!rad_yarn_valid(yarn) || !rad_llama3_valid(l3)) return RAD_E_INVAL;
    if (yarn.factor != 0.0f || l3.factor != 0.0f) return RAD_E_UNSUPPORTED;
    const char* mode_s = rad_args_gets_or(a, "mode", "neox");
    const char* lad    = rad_args_gets_or(a, "ladder", "rotary");
    if (hd != 128 || nh < 0 || nk <= 0 || bs <= 0) return RAD_E_SHAPE;
    if (!bw::is_float_dt(k->dtype) || !bw::is_float_dt(v->dtype) || !bw::is_float_dt(kw->dtype))
        return RAD_E_DTYPE;
    if (!bw::is_float_dt(kv->dtype) && kv->dtype != RAD_F8E4M3 && kv->dtype != RAD_I8)
        return RAD_E_DTYPE;
    if (nh > 0 && (!q || !qw)) return RAD_E_INVAL;
    if (nh > 0 && (!bw::is_float_dt(q->dtype) || !bw::is_float_dt(qw->dtype)))
        return RAD_E_DTYPE;
    if (rot < 0 || rot > hd || (rot & 1)) return RAD_E_SHAPE;
    if (pos->rank > 1) return RAD_E_SHAPE;
    if (std::strcmp(mode_s, "neox") != 0) return RAD_E_UNSUPPORTED;
    int64_t den = rot;
    if (std::strcmp(lad, "head") == 0) den = hd;
    else if (std::strcmp(lad, "rotary") != 0) return RAD_E_UNSUPPORTED;
    if (rot == 0) den = hd;

    const int64_t rows = rad_tensor_numel(smap);
    if (rows <= 0 || rad_tensor_numel(pos) < rows || rad_tensor_numel(kw) < hd) return RAD_E_SHAPE;
    if (nh > 0 && (rad_tensor_numel(q) < rows * nh * hd || rad_tensor_numel(qw) < hd))
        return RAD_E_SHAPE;
    if (rad_tensor_numel(k) < rows * nk * hd || rad_tensor_numel(v) < rows * nk * hd)
        return RAD_E_SHAPE;

    const int64_t q_rs = (nh > 0) ? bw::row_stride(q, nh * hd) : 0;
    const int64_t q_hs = (nh > 0 && q->rank >= 3) ? q->stride[q->rank - 2] : hd;
    const int64_t q_ds = (nh > 0 && q->rank > 0) ? q->stride[q->rank - 1] : 1;
    const int64_t k_rs = bw::row_stride(k, nk * hd);
    const int64_t v_rs = bw::row_stride(v, nk * hd);
    const int64_t k_hs = (k->rank >= 3) ? k->stride[k->rank - 2] : hd;
    const int64_t v_hs = (v->rank >= 3) ? v->stride[v->rank - 2] : hd;
    const int64_t k_ds = (k->rank > 0) ? k->stride[k->rank - 1] : 1;
    const int64_t v_ds = (v->rank > 0) ? v->stride[v->rank - 1] : 1;

    const int64_t row_el = (kv->dtype == RAD_I8) ? (2 * hd + 4) : (2 * hd);
    if (kv->rank == 4 && (kv->shape[1] < nk || kv->shape[2] < bs || kv->shape[3] < row_el))
        return RAD_E_SHAPE;
    const int64_t sd = (kv->rank == 4) ? kv->stride[3] : 1;
    if (kv->dtype == RAD_I8 && sd != 1) return RAD_E_STRIDE;
    const int64_t so = (kv->rank == 4) ? kv->stride[2] : row_el;
    const int64_t sh = (kv->rank == 4) ? kv->stride[1] : bs * so;
    const int64_t sb = (kv->rank == 4) ? kv->stride[0] : nk * sh;
    const int64_t blk_el = nk * bs * row_el;
    const int64_t n_blocks = (kv->rank == 4) ? kv->shape[0] : (blk_el > 0 ? rad_tensor_numel(kv) / blk_el : 0);
    if (n_blocks <= 0) return RAD_E_SHAPE;

    float k_inv = 1.0f, v_inv = 1.0f;
    if (kv->dtype == RAD_F8E4M3) {
        const float ks = static_cast<float>(rad_args_getf_or(a, "k_scale", 1.0));
        const float vs = static_cast<float>(rad_args_getf_or(a, "v_scale", 1.0));
        if (ks > 0.0f) k_inv = 1.0f / ks;
        if (vs > 0.0f) v_inv = 1.0f / vs;
    }

    QkvRopeInv64 rope_inv {};
    for (int p = 0; p < (rot >> 1); ++p) {
        rope_inv.inv[p] = 1.0f / static_cast<float>(
            std::pow(static_cast<double>(theta),
                     static_cast<double>(static_cast<float>(2 * p) / static_cast<float>(den))));
    }

    bw::drain_stale_error("bw_qkv_norm_rope_kv_store");
    const int64_t n_warps = rows * (nh + nk);
    const unsigned grid = static_cast<unsigned>((n_warps * 32 + 127) / 128);
    bw_qkv_norm_rope_kv_store_hd128_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
        q ? q->data : nullptr, k->data, v->data,
        pos->data, bw::make_view(pos),
        qw ? qw->data : nullptr, bw::make_view(qw),
        kw->data, bw::make_view(kw),
        smap->data, bw::make_view(smap), kv->data,
        rows, nh, nk, rot, den, rope_inv, rscale, eps, wadd, v_from_k, v_norm,
        q_rs, q_hs, q_ds, q ? q->dtype : static_cast<uint32_t>(RAD_BF16),
        k_rs, k_hs, k_ds, k->dtype,
        v_rs, v_hs, v_ds, v->dtype,
        bs, n_blocks, sb, sh, so, sd, kv->dtype, k_inv, v_inv);
    return bw::check_cuda(cudaGetLastError());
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

    QkNormRopeCfg cfg {};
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

    RopeTableInv ti {};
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
