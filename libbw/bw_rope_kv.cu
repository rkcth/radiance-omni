/* bw_rope_kv.cu -- RoPE (neox, gptj, mrope, imrope, axial + YaRN / Llama3 scaling) and paged
 * KV cache scatter (`kv_store` for bf16, f16, fp8_e4m3, and i8) for Blackwell sm_120.
 */
#include "bw_common.cuh"

#include <cstring>
#include <cstdlib>

namespace {

struct RopeCfg {
    int64_t rows;
    int64_t head_dim;
    int64_t rotary_dim;
    int64_t rotary_offset;
    int64_t n_head;
    int64_t n_head_kv;
    int64_t qkv_pitch;
    uint32_t dt;
    uint32_t pos_dt;
    int64_t pos_rows;       /* number of position components (1 or C) */
    int64_t pos_pitch;
    int     mode;           /* 0=neox, 1=gptj, 2=mrope, 3=imrope, 4=axial */
    int     inverse;
    double  theta;
    double  scale;
    double  yarn_factor;
    double  yarn_low;
    double  yarn_high;
    double  yarn_mag;
    double  l3_factor;
    double  l3_low;
    double  l3_high;
    double  l3_orig;
    int     n_sections;
    int     sections[4];
};

__device__ __forceinline__ double bw_rope_inv_freq(int pair, int half_rot, const RopeCfg& cfg) {
    double freq = 1.0 / pow(cfg.theta, (2.0 * static_cast<double>(pair)) / static_cast<double>(cfg.rotary_dim));
    if (cfg.yarn_factor > 1.0) {
        const double inv_extrap = freq;
        const double inv_interp = freq / cfg.yarn_factor;
        const double denom = cfg.yarn_high - cfg.yarn_low;
        double ramp = 0.0;
        if (denom > 0.0) {
            ramp = (static_cast<double>(pair) - cfg.yarn_low) / denom;
            if (ramp < 0.0) ramp = 0.0;
            if (ramp > 1.0) ramp = 1.0;
        }
        freq = inv_interp * ramp + inv_extrap * (1.0 - ramp);
    } else if (cfg.l3_factor > 1.0 && cfg.l3_orig > 0.0) {
        const double wavelen = 2.0 * 3.14159265358979323846 / freq;
        const double low_wl  = cfg.l3_orig / cfg.l3_low;
        const double high_wl = cfg.l3_orig / cfg.l3_high;
        if (wavelen > low_wl) {
            freq /= cfg.l3_factor;
        } else if (wavelen >= high_wl && low_wl > high_wl) {
            const double smooth = (cfg.l3_orig / wavelen - cfg.l3_low) / (cfg.l3_high - cfg.l3_low);
            freq = (1.0 - smooth) * (freq / cfg.l3_factor) + smooth * freq;
        }
    }
    return freq;
}

__device__ __forceinline__ double bw_load_pos(const void* pos, uint32_t pos_dt, int64_t idx) {
    if (pos_dt == RAD_F32) return static_cast<double>(static_cast<const float*>(pos)[idx]);
    if (pos_dt == RAD_I64) return static_cast<double>(static_cast<const int64_t*>(pos)[idx]);
    return static_cast<double>(static_cast<const int32_t*>(pos)[idx]);
}

__global__ void bw_rope_kernel(void* qkv, const void* positions, RopeCfg cfg) {
    const int64_t half_rot = cfg.rotary_dim / 2;
    const int64_t total_heads = cfg.n_head + cfg.n_head_kv;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = cfg.rows * total_heads * half_rot;
    if (idx >= total) return;

    const int64_t pair = idx % half_rot;
    const int64_t rem  = idx / half_rot;
    const int64_t h    = rem % total_heads;
    const int64_t row  = rem / total_heads;

    int comp = 0;
    int freq_pair = static_cast<int>(pair);
    int freq_half = static_cast<int>(half_rot);
    if (cfg.mode == 2 && cfg.n_sections > 1) {
        /* mrope: contiguous sections */
        int acc = 0;
        for (int c = 0; c < cfg.n_sections; ++c) {
            if (pair < acc + cfg.sections[c]) { comp = c; break; }
            acc += cfg.sections[c];
        }
    } else if (cfg.mode == 3 && cfg.n_sections > 1) {
        /* imrope: interleaved sections across pairs */
        comp = static_cast<int>(pair % cfg.n_sections);
    } else if (cfg.mode == 4 && cfg.n_sections > 1) {
        /* axial: contiguous sections, each with its own frequency ladder */
        int acc = 0;
        for (int c = 0; c < cfg.n_sections; ++c) {
            if (pair < acc + cfg.sections[c]) {
                comp = c;
                freq_pair = static_cast<int>(pair - acc);
                freq_half = cfg.sections[c];
                break;
            }
            acc += cfg.sections[c];
        }
    }

    const int64_t pos_idx = (comp < cfg.pos_rows) ? (comp * cfg.pos_pitch + row) : row;
    const double p = bw_load_pos(positions, cfg.pos_dt, pos_idx) / cfg.scale;

    RopeCfg local_cfg = cfg;
    if (cfg.mode == 4) local_cfg.rotary_dim = freq_half * 2;
    const double angle = p * bw_rope_inv_freq(freq_pair, freq_half, local_cfg);
    double cs = cos(angle) * cfg.yarn_mag;
    double sn = sin(angle) * cfg.yarn_mag;
    if (cfg.inverse) sn = -sn;

    const int64_t base = row * cfg.qkv_pitch + h * cfg.head_dim + cfg.rotary_offset;
    int64_t i0, i1;
    if (cfg.mode == 1) {
        i0 = base + 2 * pair;
        i1 = base + 2 * pair + 1;
    } else {
        i0 = base + pair;
        i1 = base + pair + half_rot;
    }
    const double x0 = static_cast<double>(bw::ld_dt(cfg.dt, qkv, i0));
    const double x1 = static_cast<double>(bw::ld_dt(cfg.dt, qkv, i1));
    bw::st_dt(cfg.dt, qkv, i0, static_cast<float>(x0 * cs - x1 * sn));
    bw::st_dt(cfg.dt, qkv, i1, static_cast<float>(x0 * sn + x1 * cs));
}

__global__ void bw_kv_store_kernel(const void* k, const void* v, const int32_t* slot_mapping,
                                   void* kv_cache,
                                   int64_t rows, int64_t n_head_kv, int64_t head_dim,
                                   int64_t block_size,
                                   int64_t k_row_pitch, int64_t v_row_pitch,
                                   int64_t sb, int64_t sh, int64_t so,
                                   uint32_t kdt_in, uint32_t vdt_in, uint32_t kv_dt,
                                   float k_inv_scale, float v_inv_scale) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = rows * n_head_kv * head_dim;
    if (idx >= total) return;

    const int64_t d   = idx % head_dim;
    const int64_t rem = idx / head_dim;
    const int64_t h   = rem % n_head_kv;
    const int64_t r   = rem / n_head_kv;
    const int32_t slot = slot_mapping[r];
    if (slot < 0) return;

    const int64_t blk = slot / block_size;
    const int64_t off = slot % block_size;
    const int64_t dst = blk * sb + h * sh + off * so;
    const float kv_val = bw::ld_dt(kdt_in, k, r * k_row_pitch + h * head_dim + d) * k_inv_scale;
    const float vv_val = bw::ld_dt(vdt_in, v, r * v_row_pitch + h * head_dim + d) * v_inv_scale;
    bw::st_dt(kv_dt, kv_cache, dst + d,            kv_val);
    bw::st_dt(kv_dt, kv_cache, dst + head_dim + d, vv_val);
}

/* Int8 KV store: one warp per (row, kv_head) computes absmax / 127 in f16 and quantizes K and V. */
__global__ void bw_kv_store_i8_kernel(const void* k, const void* v, const int32_t* slot_mapping,
                                      uint8_t* kv_cache,
                                      int64_t rows, int64_t n_head_kv, int64_t head_dim,
                                      int64_t block_size,
                                      int64_t k_row_pitch, int64_t v_row_pitch,
                                      int64_t sb, int64_t sh, int64_t so,
                                      uint32_t kdt_in, uint32_t vdt_in) {
    const int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= rows * n_head_kv) return;
    const int64_t h = wid % n_head_kv;
    const int64_t r = wid / n_head_kv;
    const int32_t slot = slot_mapping[r];
    if (slot < 0) return;

    const int64_t blk = slot / block_size;
    const int64_t off = slot % block_size;
    uint8_t* row_ptr = kv_cache + blk * sb + h * sh + off * so;

    for (int half = 0; half < 2; ++half) {
        const void* src = (half == 0) ? k : v;
        const uint32_t sdt = (half == 0) ? kdt_in : vdt_in;
        const int64_t pitch = (half == 0) ? k_row_pitch : v_row_pitch;
        float am = 0.0f;
        for (int64_t d = lane; d < head_dim; d += 32) {
            am = fmaxf(am, fabsf(bw::ld_dt(sdt, src, r * pitch + h * head_dim + d)));
        }
        am = bw::warp_max_f32(am);
        const uint16_t hs = bw::f32_to_f16(fminf(am / 127.0f, 515.0f));
        const float sc = bw::f16_to_f32(hs);
        int8_t* c = reinterpret_cast<int8_t*>(row_ptr) + half * head_dim;
        for (int64_t d = lane; d < head_dim; d += 32) {
            const float xv = bw::ld_dt(sdt, src, r * pitch + h * head_dim + d);
            const float q  = (sc > 0.0f) ? rintf(xv / sc) : 0.0f;
            c[d] = static_cast<int8_t>(fminf(fmaxf(q, -127.0f), 127.0f));
        }
        if (lane == 0) {
            uint16_t* sp = reinterpret_cast<uint16_t*>(row_ptr + 2 * head_dim + 2 * half);
            *sp = hs;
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
    cfg.rotary_dim    = rad_args_geti_or(a, "rotary_dim", cfg.head_dim);
    cfg.rotary_offset = rad_args_geti_or(a, "rotary_offset", 0);
    cfg.inverse       = static_cast<int>(rad_args_geti_or(a, "inverse", 0));
    cfg.theta         = rad_args_getf_or(a, "theta", 10000.0);
    cfg.scale         = rad_args_getf_or(a, "scale", 1.0);
    cfg.yarn_factor   = rad_args_getf_or(a, "yarn_factor", 1.0);
    cfg.yarn_low      = rad_args_getf_or(a, "yarn_low", 0.0);
    cfg.yarn_high     = rad_args_getf_or(a, "yarn_high", 0.0);
    cfg.yarn_mag      = rad_args_getf_or(a, "yarn_magnitude", 1.0);
    cfg.l3_factor     = rad_args_getf_or(a, "llama3_factor", 1.0);
    cfg.l3_low        = rad_args_getf_or(a, "llama3_low", 1.0);
    cfg.l3_high       = rad_args_getf_or(a, "llama3_high", 4.0);
    cfg.l3_orig       = rad_args_getf_or(a, "llama3_orig", 0.0);
    if (cfg.head_dim <= 0 || cfg.rotary_dim <= 0 || (cfg.rotary_dim & 1) ||
        cfg.n_head < 0 || cfg.n_head_kv < 0) return RAD_E_SHAPE;

    const int64_t width = (cfg.n_head + 2 * cfg.n_head_kv) * cfg.head_dim;
    cfg.rows = rad_args_geti_or(a, "M", bw::tensor_rows_for(qkv, width));
    if (cfg.rows <= 0) return RAD_E_SHAPE;
    cfg.qkv_pitch = bw::row_pitch(qkv, width);
    cfg.dt        = qkv->dtype;
    cfg.pos_dt    = pos->dtype;
    cfg.pos_rows  = (pos->rank >= 2) ? pos->shape[0] : 1;
    cfg.pos_pitch = (pos->rank >= 2) ? pos->stride[0] : cfg.rows;

    const char* mode = rad_args_gets_or(a, "mode", "neox");
    if (std::strcmp(mode, "gptj") == 0)        cfg.mode = 1;
    else if (std::strcmp(mode, "mrope") == 0)  cfg.mode = 2;
    else if (std::strcmp(mode, "imrope") == 0) cfg.mode = 3;
    else if (std::strcmp(mode, "axial") == 0)  cfg.mode = 4;
    else                                       cfg.mode = 0;

    const char* secs = rad_args_gets_or(a, "sections", nullptr);
    if (secs && *secs) {
        const char* p = secs;
        while (*p && cfg.n_sections < 4) {
            char* end = nullptr;
            long v = std::strtol(p, &end, 10);
            if (end == p) break;
            cfg.sections[cfg.n_sections++] = static_cast<int>(v);
            p = end;
            while (*p == ',' || *p == ' ') ++p;
        }
    }

    const int64_t total = cfg.rows * (cfg.n_head + cfg.n_head_kv) * (cfg.rotary_dim / 2);
    if (total <= 0) return RAD_OK;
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
    const int64_t rows = rad_args_geti_or(a, "M", rad_tensor_numel(smap));
    if (hd <= 0 || nk <= 0 || bs <= 0 || rows <= 0) return RAD_E_SHAPE;

    const int64_t row_w = nk * hd;
    const int64_t kp = (k->rank >= 3) ? k->stride[0] : bw::row_pitch(k, row_w);
    const int64_t vp = (v->rank >= 3) ? v->stride[0] : bw::row_pitch(v, row_w);
    const int64_t so = (kv->rank == 4) ? kv->stride[2] : (kv->dtype == RAD_I8 ? (2 * hd + 4) : (2 * hd));
    const int64_t sh = (kv->rank == 4) ? kv->stride[1] : bs * so;
    const int64_t sb = (kv->rank == 4) ? kv->stride[0] : nk * sh;

    if (kv->dtype == RAD_I8) {
        const int64_t n_warps = rows * nk;
        const unsigned grid = static_cast<unsigned>((n_warps * 32 + 255) / 256);
        bw_kv_store_i8_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            k->data, v->data, static_cast<const int32_t*>(smap->data),
            static_cast<uint8_t*>(kv->data),
            rows, nk, hd, bs, kp, vp, sb, sh, so, k->dtype, v->dtype);
    } else {
        const float ks = static_cast<float>(rad_args_getf_or(a, "k_scale", 1.0));
        const float vs = static_cast<float>(rad_args_getf_or(a, "v_scale", 1.0));
        const int64_t total = rows * nk * hd;
        const unsigned grid = static_cast<unsigned>((total + 255) / 256);
        bw_kv_store_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            k->data, v->data, static_cast<const int32_t*>(smap->data), kv->data,
            rows, nk, hd, bs, kp, vp, sb, sh, so, k->dtype, v->dtype, kv->dtype,
            ks > 0.0f ? (1.0f / ks) : 1.0f, vs > 0.0f ? (1.0f / vs) : 1.0f);
    }
    return bw::check_cuda(cudaGetLastError());
}
