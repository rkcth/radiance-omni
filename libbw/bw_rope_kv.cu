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
    int64_t sections[8];
};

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
                static_cast<double>(2 * pair) / static_cast<double>(cfg.den)));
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
                                    static_cast<double>(2 * j) / static_cast<double>(2 * cfg.sections[c])));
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
