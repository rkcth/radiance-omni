/* gen_dfly2.hip -- hardware-neutral HIP kernels for Q4DFly2DraftModel (DFly2-KV):
 *   dfly2_init_block, dfly2_intra_merge, dfly2_block_gated_attn.
 *
 * Clean-room implementation matching shisuiki/Qwen4-35B-A3B-DFly2 (Apache-2.0) and
 * keptn42/radiance-ktq#144. Works across gfx9/gfx11/gfx12 with wave32 sub-warp reductions.
 */
#include "gen_common.h"

#include <cmath>
#include <cstdint>

namespace gen_dfly2 {

static constexpr int kMaxBlock = 64;
static constexpr int kMaxHd    = 256;
static constexpr int kWave     = 32;
static constexpr int kRegD     = kMaxHd / kWave;

template <bool BF16>
__device__ __forceinline__ float ld_el(const void* p, int64_t idx) {
    if constexpr (BF16) return gen_bf2f(((const uint16_t*)p)[idx]);
    else                return ((const float*)p)[idx];
}

template <bool BF16>
__device__ __forceinline__ void st_el(void* p, int64_t idx, float v) {
    if constexpr (BF16) ((uint16_t*)p)[idx] = gen_f2bf(v);
    else                ((float*)p)[idx] = v;
}

template <bool BF16>
__device__ __forceinline__ float rd_el(float v) {
    if constexpr (BF16) return gen_bf2f(gen_f2bf(v));
    else                return v;
}

__device__ __forceinline__ float ld_wgt(const void* p, uint32_t dt, int64_t idx) {
    if (dt == RAD_BF16) return gen_bf2f(((const uint16_t*)p)[idx]);
    return ((const float*)p)[idx];
}

/* ------------------------------------------------------------------ dfly2_init_block */
struct InitArgs {
    const void* anchor_emb;
    const void* mtp_delta;
    const void* mtp_gate;
    const void* mask_emb;
    void*       out;
    int64_t     a_rs, d_rs, o_rs;
    int         S, block, n;
    uint32_t    gate_dt, mask_dt;
};

template <bool BF16>
__global__ __launch_bounds__(256) void dfly2_init_block_kernel(InitArgs A) {
    const int row  = (int)blockIdx.x;
    const int s    = row / A.block;
    const int slot = row - s * A.block;
    if (s >= A.S) return;
    const int64_t ob = (int64_t)row * A.o_rs;
    if (slot == 0) {
        const int64_t ab = (int64_t)s * A.a_rs;
        const int64_t db = A.mtp_delta ? (int64_t)s * A.d_rs : 0;
        for (int d = (int)threadIdx.x; d < A.n; d += 256) {
            float v = ld_el<BF16>(A.anchor_emb, ab + d);
            if (A.mtp_delta) {
                const float g  = ld_wgt(A.mtp_gate, A.gate_dt, d);
                const float md = ld_el<BF16>(A.mtp_delta, db + d);
                v += rd_el<BF16>(md * g);
            }
            st_el<BF16>(A.out, ob + d, v);
        }
    } else {
        for (int d = (int)threadIdx.x; d < A.n; d += 256)
            st_el<BF16>(A.out, ob + d, ld_wgt(A.mask_emb, A.mask_dt, d));
    }
}

/* ------------------------------------------------------------------ dfly2_intra_merge */
struct MergeArgs {
    const void*  q;
    const void*  k_d;
    const void*  v_d;
    const void*  ctx_out;
    const float* ctx_lse;
    const void*  gate;
    void*        out;
    int64_t      q_rs, q_hs;
    int64_t      k_rs, k_hs;
    int64_t      v_rs, v_hs;
    int64_t      co_rs, co_hs;
    int64_t      lse_rs, lse_cs;
    int64_t      g_rs, g_hs;
    int64_t      o_rs, o_hs;
    float        scale;
    int          rows, block, n_head, gqa, head_dim, causal;
};

template <bool BF16>
__global__ __launch_bounds__(32) void dfly2_intra_merge_kernel(MergeArgs A) {
    const int job  = (int)blockIdx.x;
    const int r    = job / A.n_head;
    const int h    = job - r * A.n_head;
    if (r >= A.rows) return;
    const int s    = r / A.block;
    const int slot = r - s * A.block;
    const int kh   = h / A.gqa;
    const int jlim = A.causal ? (slot + 1) : A.block;
    const int r0   = s * A.block;
    const int lane = (int)(threadIdx.x & 31u);

    float qr[kRegD];
    const int64_t qb = (int64_t)r * A.q_rs + (int64_t)h * A.q_hs;
#pragma unroll
    for (int k = 0; k < kRegD; ++k) {
        const int d = lane + k * kWave;
        qr[k] = d < A.head_dim ? ld_el<BF16>(A.q, qb + d) : 0.0f;
    }

    __shared__ float sd[kMaxBlock];
    float md = -__builtin_inff();
    for (int j = 0; j < jlim; ++j) {
        const int64_t kb = (int64_t)(r0 + j) * A.k_rs + (int64_t)kh * A.k_hs;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < kRegD; ++k) {
            const int d = lane + k * kWave;
            if (d < A.head_dim) dot = fmaf(qr[k], ld_el<BF16>(A.k_d, kb + d), dot);
        }
        dot = gen_wave_sum32(dot) * A.scale;
        if (lane == 0) sd[j] = dot;
        md = fmaxf(md, dot);
    }
    __syncthreads();

    const float lse_c = A.ctx_lse[(int64_t)r * A.lse_rs + (int64_t)h * A.lse_cs];
    const int64_t ob = (int64_t)r * A.o_rs + (int64_t)h * A.o_hs;
    if (isnan(lse_c) || lse_c == __builtin_inff()) {
#pragma unroll
        for (int k = 0; k < kRegD; ++k) {
            const int d = lane + k * kWave;
            if (d < A.head_dim) st_el<BF16>(A.out, ob + d, __builtin_nanf(""));
        }
        return;
    }
    const bool has_ctx = (lse_c != -__builtin_inff());
    const float mx = has_ctx ? fmaxf(lse_c, md) : md;

    if (!isfinite(mx)) {
#pragma unroll
        for (int k = 0; k < kRegD; ++k) {
            const int d = lane + k * kWave;
            if (d < A.head_dim) st_el<BF16>(A.out, ob + d, 0.0f);
        }
        return;
    }

    const float w_ctx = has_ctx ? expf(lse_c - mx) : 0.0f;
    const int64_t cob = (int64_t)r * A.co_rs + (int64_t)h * A.co_hs;
    float acc[kRegD];
#pragma unroll
    for (int k = 0; k < kRegD; ++k) {
        const int d = lane + k * kWave;
        acc[k] = (d < A.head_dim && has_ctx) ? (w_ctx * ld_el<BF16>(A.ctx_out, cob + d)) : 0.0f;
    }

    float denom = w_ctx;
    for (int j = 0; j < jlim; ++j) {
        const float wj = expf(sd[j] - mx);
        denom += wj;
        const int64_t vb = (int64_t)(r0 + j) * A.v_rs + (int64_t)kh * A.v_hs;
#pragma unroll
        for (int k = 0; k < kRegD; ++k) {
            const int d = lane + k * kWave;
            if (d < A.head_dim) acc[k] = fmaf(wj, ld_el<BF16>(A.v_d, vb + d), acc[k]);
        }
    }

    const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
    const int64_t gb = A.gate ? ((int64_t)r * A.g_rs + (int64_t)h * A.g_hs) : 0;
#pragma unroll
    for (int k = 0; k < kRegD; ++k) {
        const int d = lane + k * kWave;
        if (d < A.head_dim) {
            float val = acc[k] * inv;
            if (A.gate) {
                const float gv  = ld_el<BF16>(A.gate, gb + d);
                const float sig = rd_el<BF16>(1.0f / (1.0f + expf(-gv)));
                val = rd_el<BF16>(val) * sig;
            }
            st_el<BF16>(A.out, ob + d, val);
        }
    }
}

/* ------------------------------------------------------------------ dfly2_block_gated_attn */
struct BgaArgs {
    const void* q;
    const void* k_blk;
    const void* v_blk;
    const void* ctx_out;
    const void* gate_in;
    const void* rel_bias;
    const void* sink;
    const void* gate_bias;
    void*       out;
    int64_t     q_rs, q_hs;
    int64_t     k_rs, k_hs;
    int64_t     v_rs, v_hs;
    int64_t     co_rs, co_hs;
    int64_t     gi_rs, gi_cs;
    int64_t     rb_rs, rb_cs;
    int64_t     gb_rs, gb_cs;
    int64_t     o_rs, o_hs;
    float       scale;
    int         S, slot, n_head, gqa, head_dim;
    uint32_t    rb_dt, sk_dt, gb_dt;
};

template <bool BF16>
__global__ __launch_bounds__(32) void dfly2_bga_kernel(BgaArgs A) {
    const int job  = (int)blockIdx.x;
    const int s    = job / A.n_head;
    const int h    = job - s * A.n_head;
    if (s >= A.S) return;
    const int kh   = h / A.gqa;
    const int lane = (int)(threadIdx.x & 31u);

    float qr[kRegD];
    float acc[kRegD];
    const int64_t qb = (int64_t)s * A.q_rs + (int64_t)h * A.q_hs;
#pragma unroll
    for (int k = 0; k < kRegD; ++k) {
        const int d = lane + k * kWave;
        qr[k]  = d < A.head_dim ? ld_el<BF16>(A.q, qb + d) : 0.0f;
        acc[k] = 0.0f;
    }

    const float sk = ld_wgt(A.sink, A.sk_dt, h);
    __shared__ float logits[kMaxBlock];
    float mx = sk;
    for (int j = 0; j <= A.slot; ++j) {
        const int64_t kb = (int64_t)(j * A.S + s) * A.k_rs + (int64_t)kh * A.k_hs;
        float dot = 0.0f;
#pragma unroll
        for (int k = 0; k < kRegD; ++k) {
            const int d = lane + k * kWave;
            if (d < A.head_dim) dot = fmaf(qr[k], ld_el<BF16>(A.k_blk, kb + d), dot);
        }
        dot = gen_wave_sum32(dot) * A.scale;
        const float rb = ld_wgt(A.rel_bias, A.rb_dt, (int64_t)h * A.rb_rs + (int64_t)(A.slot - j) * A.rb_cs);
        const float lv = dot + rb;
        if (lane == 0) logits[j] = lv;
        mx = fmaxf(mx, lv);
    }
    __syncthreads();

    float sum_exp = expf(sk - mx);
    for (int j = 0; j <= A.slot; ++j) {
        const float wj = expf(logits[j] - mx);
        sum_exp += wj;
        const int64_t vb = (int64_t)(j * A.S + s) * A.v_rs + (int64_t)kh * A.v_hs;
#pragma unroll
        for (int k = 0; k < kRegD; ++k) {
            const int d = lane + k * kWave;
            if (d < A.head_dim) acc[k] = fmaf(wj, ld_el<BF16>(A.v_blk, vb + d), acc[k]);
        }
    }

    const float inv = sum_exp > 0.0f ? (1.0f / sum_exp) : 0.0f;
    const float gv  = ld_el<BF16>(A.gate_in, (int64_t)s * A.gi_rs + (int64_t)h * A.gi_cs);
    const float gb  = ld_wgt(A.gate_bias, A.gb_dt, (int64_t)h * A.gb_rs + (int64_t)A.slot * A.gb_cs);
    const float gate_v = tanhf(gv + gb);

    const int64_t cob = (int64_t)s * A.co_rs + (int64_t)h * A.co_hs;
    const int64_t ob  = (int64_t)s * A.o_rs  + (int64_t)h * A.o_hs;
#pragma unroll
    for (int k = 0; k < kRegD; ++k) {
        const int d = lane + k * kWave;
        if (d < A.head_dim) {
            const float term = rd_el<BF16>((acc[k] * inv) * gate_v);
            st_el<BF16>(A.out, ob + d, ld_el<BF16>(A.ctx_out, cob + d) + term);
        }
    }
}

static inline void head_rs_hs(const RadTensor* t, int64_t heads, int64_t hd,
                              int64_t* rs, int64_t* hs) {
    *hs = t->rank >= 3 ? t->stride[t->rank - 2] : hd;
    *rs = t->rank >= 3 ? t->stride[t->rank - 3]
                       : (t->rank == 2 ? t->stride[0] : (heads * hd));
}

static inline bool last_dense(const RadTensor* t) {
    return t->rank < 1 || t->stride[t->rank - 1] == 1;
}

}  /* namespace gen_dfly2 */

extern "C" int gen_rad_dfly2_init_block(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* anchor_emb = rad_arg_in(a, 0);
    const RadTensor* mtp_delta  = rad_arg_in(a, 1);
    const RadTensor* mtp_gate   = rad_arg_in(a, 2);
    const RadTensor* mask_emb   = rad_arg_in(a, 3);
    const RadTensor* out        = rad_arg_in(a, 4);
    if (!anchor_emb || !mask_emb || !out) return RAD_E_INVAL;
    if ((mtp_delta != nullptr) != (mtp_gate != nullptr)) return RAD_E_INVAL;
    const uint32_t dt = out->dtype;
    if ((dt != RAD_BF16 && dt != RAD_F32) || anchor_emb->dtype != dt) return RAD_E_DTYPE;
    if (mtp_delta && mtp_delta->dtype != dt) return RAD_E_DTYPE;
    if (mask_emb->dtype != RAD_BF16 && mask_emb->dtype != RAD_F32) return RAD_E_DTYPE;
    if (mtp_gate && mtp_gate->dtype != RAD_BF16 && mtp_gate->dtype != RAD_F32) return RAD_E_DTYPE;
    if (!gen_dfly2::last_dense(anchor_emb) || !gen_dfly2::last_dense(mask_emb) ||
        !gen_dfly2::last_dense(out) || (mtp_delta && !gen_dfly2::last_dense(mtp_delta)) ||
        (mtp_gate && !gen_dfly2::last_dense(mtp_gate)))
        return RAD_E_SHAPE;

    const int64_t block = rad_args_geti_or(a, "block", 0);
    const int64_t n     = rad_args_geti_or(a, "n", 0);
    if (block < 1 || block > gen_dfly2::kMaxBlock || n <= 0) return RAD_E_SHAPE;
    const int64_t S = rad_tensor_numel(anchor_emb) / n;
    if (S <= 0 || rad_tensor_numel(anchor_emb) != S * n || rad_tensor_numel(mask_emb) != n ||
        rad_tensor_numel(out) < S * block * n)
        return RAD_E_SHAPE;
    if (mtp_delta && (rad_tensor_numel(mtp_delta) < S * n || rad_tensor_numel(mtp_gate) != n))
        return RAD_E_SHAPE;

    gen_dfly2::InitArgs A{};
    A.anchor_emb = anchor_emb->data;
    A.mtp_delta  = mtp_delta ? mtp_delta->data : nullptr;
    A.mtp_gate   = mtp_gate  ? mtp_gate->data  : nullptr;
    A.mask_emb   = mask_emb->data;
    A.out        = out->data;
    A.a_rs       = anchor_emb->rank >= 2 ? anchor_emb->stride[0] : n;
    A.d_rs       = mtp_delta ? (mtp_delta->rank >= 2 ? mtp_delta->stride[0] : n) : n;
    A.o_rs       = out->rank >= 2 ? out->stride[0] : n;
    A.S          = (int)S;
    A.block      = (int)block;
    A.n          = (int)n;
    A.gate_dt    = mtp_gate ? mtp_gate->dtype : RAD_BF16;
    A.mask_dt    = mask_emb->dtype;

    const dim3 grid((unsigned)(S * block)), blk(256);
    if (dt == RAD_BF16)
        hipLaunchKernelGGL((gen_dfly2::dfly2_init_block_kernel<true>), grid, blk, 0,
                           (hipStream_t)stream, A);
    else
        hipLaunchKernelGGL((gen_dfly2::dfly2_init_block_kernel<false>), grid, blk, 0,
                           (hipStream_t)stream, A);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int gen_rad_dfly2_intra_merge(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor* q       = rad_arg_in(a, 0);
    const RadTensor* k_d     = rad_arg_in(a, 1);
    const RadTensor* v_d     = rad_arg_in(a, 2);
    const RadTensor* ctx_out = rad_arg_in(a, 3);
    const RadTensor* ctx_lse = rad_arg_in(a, 4);
    const RadTensor* gate    = rad_arg_in(a, 5);
    const RadTensor* out     = rad_arg_in(a, 6);
    if (!q || !k_d || !v_d || !ctx_out || !ctx_lse || !out) return RAD_E_INVAL;
    const uint32_t dt = out->dtype;
    if ((dt != RAD_BF16 && dt != RAD_F32) || q->dtype != dt || k_d->dtype != dt ||
        v_d->dtype != dt || ctx_out->dtype != dt || ctx_lse->dtype != RAD_F32 ||
        (gate && gate->dtype != dt))
        return RAD_E_DTYPE;
    if (!gen_dfly2::last_dense(q) || !gen_dfly2::last_dense(k_d) || !gen_dfly2::last_dense(v_d) ||
        !gen_dfly2::last_dense(ctx_out) || !gen_dfly2::last_dense(out) ||
        (gate && !gen_dfly2::last_dense(gate)))
        return RAD_E_SHAPE;

    const int64_t block     = rad_args_geti_or(a, "block", 0);
    const int64_t n_head    = rad_args_geti_or(a, "n_head", 0);
    const int64_t n_head_kv = rad_args_geti_or(a, "n_head_kv", 0);
    const int64_t head_dim  = rad_args_geti_or(a, "head_dim", 0);
    const int64_t causal    = rad_args_geti_or(a, "causal", 0);
    if (block < 1 || block > gen_dfly2::kMaxBlock || n_head <= 0 || n_head_kv <= 0 ||
        (n_head % n_head_kv) != 0 || head_dim <= 0 || head_dim > gen_dfly2::kMaxHd)
        return RAD_E_SHAPE;
    const int64_t rows = rad_tensor_numel(q) / (n_head * head_dim);
    if (rows <= 0 || (rows % block) != 0) return RAD_E_SHAPE;
    if (rad_tensor_numel(k_d) < rows * n_head_kv * head_dim ||
        rad_tensor_numel(v_d) < rows * n_head_kv * head_dim ||
        rad_tensor_numel(ctx_out) < rows * n_head * head_dim ||
        rad_tensor_numel(ctx_lse) < rows * n_head ||
        rad_tensor_numel(out) < rows * n_head * head_dim ||
        (gate && rad_tensor_numel(gate) < rows * n_head * head_dim))
        return RAD_E_SHAPE;

    gen_dfly2::MergeArgs A{};
    A.q       = q->data;
    A.k_d     = k_d->data;
    A.v_d     = v_d->data;
    A.ctx_out = ctx_out->data;
    A.ctx_lse = (const float*)ctx_lse->data;
    A.gate    = gate ? gate->data : nullptr;
    A.out     = out->data;
    gen_dfly2::head_rs_hs(q, n_head, head_dim, &A.q_rs, &A.q_hs);
    gen_dfly2::head_rs_hs(k_d, n_head_kv, head_dim, &A.k_rs, &A.k_hs);
    gen_dfly2::head_rs_hs(v_d, n_head_kv, head_dim, &A.v_rs, &A.v_hs);
    gen_dfly2::head_rs_hs(ctx_out, n_head, head_dim, &A.co_rs, &A.co_hs);
    gen_dfly2::head_rs_hs(out, n_head, head_dim, &A.o_rs, &A.o_hs);
    if (gate) gen_dfly2::head_rs_hs(gate, n_head, head_dim, &A.g_rs, &A.g_hs);
    A.lse_rs   = ctx_lse->rank >= 2 ? ctx_lse->stride[ctx_lse->rank - 2] : n_head;
    A.lse_cs   = ctx_lse->rank >= 2 ? ctx_lse->stride[ctx_lse->rank - 1] : 1;
    A.scale    = (float)rad_args_getf_or(a, "scale", 1.0 / std::sqrt((double)head_dim));
    A.rows     = (int)rows;
    A.block    = (int)block;
    A.n_head   = (int)n_head;
    A.gqa      = (int)(n_head / n_head_kv);
    A.head_dim = (int)head_dim;
    A.causal   = causal ? 1 : 0;

    const dim3 grid((unsigned)(rows * n_head)), blk(32);
    if (dt == RAD_BF16)
        hipLaunchKernelGGL((gen_dfly2::dfly2_intra_merge_kernel<true>), grid, blk, 0,
                           (hipStream_t)stream, A);
    else
        hipLaunchKernelGGL((gen_dfly2::dfly2_intra_merge_kernel<false>), grid, blk, 0,
                           (hipStream_t)stream, A);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int gen_rad_dfly2_block_gated_attn(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* q         = rad_arg_in(a, 0);
    const RadTensor* k_blk     = rad_arg_in(a, 1);
    const RadTensor* v_blk     = rad_arg_in(a, 2);
    const RadTensor* ctx_out   = rad_arg_in(a, 3);
    const RadTensor* gate_in   = rad_arg_in(a, 4);
    const RadTensor* rel_bias  = rad_arg_in(a, 5);
    const RadTensor* sink      = rad_arg_in(a, 6);
    const RadTensor* gate_bias = rad_arg_in(a, 7);
    const RadTensor* out       = rad_arg_in(a, 8);
    if (!q || !k_blk || !v_blk || !ctx_out || !gate_in || !rel_bias || !sink || !gate_bias || !out)
        return RAD_E_INVAL;
    const uint32_t dt = out->dtype;
    if ((dt != RAD_BF16 && dt != RAD_F32) || q->dtype != dt || k_blk->dtype != dt ||
        v_blk->dtype != dt || ctx_out->dtype != dt || gate_in->dtype != dt)
        return RAD_E_DTYPE;
    if ((rel_bias->dtype != RAD_BF16 && rel_bias->dtype != RAD_F32) ||
        (sink->dtype != RAD_BF16 && sink->dtype != RAD_F32) ||
        (gate_bias->dtype != RAD_BF16 && gate_bias->dtype != RAD_F32))
        return RAD_E_DTYPE;
    if (!gen_dfly2::last_dense(q) || !gen_dfly2::last_dense(k_blk) ||
        !gen_dfly2::last_dense(v_blk) || !gen_dfly2::last_dense(ctx_out) ||
        !gen_dfly2::last_dense(sink) || !gen_dfly2::last_dense(out))
        return RAD_E_SHAPE;

    const int64_t slot      = rad_args_geti_or(a, "slot", -1);
    const int64_t max_slots = rad_args_geti_or(a, "max_slots", 0);
    const int64_t n_head    = rad_args_geti_or(a, "n_head", 0);
    const int64_t n_head_kv = rad_args_geti_or(a, "n_head_kv", 0);
    const int64_t head_dim  = rad_args_geti_or(a, "head_dim", 0);
    if (max_slots < 1 || max_slots > gen_dfly2::kMaxBlock || slot < 0 || slot >= max_slots ||
        n_head <= 0 || n_head_kv <= 0 || (n_head % n_head_kv) != 0 ||
        head_dim <= 0 || head_dim > gen_dfly2::kMaxHd)
        return RAD_E_SHAPE;
    const int64_t S = rad_tensor_numel(q) / (n_head * head_dim);
    if (S <= 0 || rad_tensor_numel(q) != S * n_head * head_dim) return RAD_E_SHAPE;
    const int64_t kv_rows = (slot + 1) * S;
    if (rad_tensor_numel(k_blk) < kv_rows * n_head_kv * head_dim ||
        rad_tensor_numel(v_blk) < kv_rows * n_head_kv * head_dim ||
        rad_tensor_numel(ctx_out) < S * n_head * head_dim ||
        rad_tensor_numel(gate_in) < S * n_head ||
        rad_tensor_numel(rel_bias) < n_head * max_slots ||
        rad_tensor_numel(sink) < n_head ||
        rad_tensor_numel(gate_bias) < n_head * max_slots ||
        rad_tensor_numel(out) < S * n_head * head_dim)
        return RAD_E_SHAPE;

    gen_dfly2::BgaArgs A{};
    A.q         = q->data;
    A.k_blk     = k_blk->data;
    A.v_blk     = v_blk->data;
    A.ctx_out   = ctx_out->data;
    A.gate_in   = gate_in->data;
    A.rel_bias  = rel_bias->data;
    A.sink      = sink->data;
    A.gate_bias = gate_bias->data;
    A.out       = out->data;
    gen_dfly2::head_rs_hs(q, n_head, head_dim, &A.q_rs, &A.q_hs);
    gen_dfly2::head_rs_hs(k_blk, n_head_kv, head_dim, &A.k_rs, &A.k_hs);
    gen_dfly2::head_rs_hs(v_blk, n_head_kv, head_dim, &A.v_rs, &A.v_hs);
    gen_dfly2::head_rs_hs(ctx_out, n_head, head_dim, &A.co_rs, &A.co_hs);
    gen_dfly2::head_rs_hs(out, n_head, head_dim, &A.o_rs, &A.o_hs);
    A.gi_rs     = gate_in->rank >= 2 ? gate_in->stride[gate_in->rank - 2] : n_head;
    A.gi_cs     = gate_in->rank >= 2 ? gate_in->stride[gate_in->rank - 1] : 1;
    A.rb_rs     = rel_bias->rank >= 2 ? rel_bias->stride[rel_bias->rank - 2] : max_slots;
    A.rb_cs     = rel_bias->rank >= 2 ? rel_bias->stride[rel_bias->rank - 1] : 1;
    A.gb_rs     = gate_bias->rank >= 2 ? gate_bias->stride[gate_bias->rank - 2] : max_slots;
    A.gb_cs     = gate_bias->rank >= 2 ? gate_bias->stride[gate_bias->rank - 1] : 1;
    A.scale     = (float)rad_args_getf_or(a, "scale", 1.0 / std::sqrt((double)head_dim));
    A.S         = (int)S;
    A.slot      = (int)slot;
    A.n_head    = (int)n_head;
    A.gqa       = (int)(n_head / n_head_kv);
    A.head_dim  = (int)head_dim;
    A.rb_dt     = rel_bias->dtype;
    A.sk_dt     = sink->dtype;
    A.gb_dt     = gate_bias->dtype;

    const dim3 grid((unsigned)(S * n_head)), blk(32);
    if (dt == RAD_BF16)
        hipLaunchKernelGGL((gen_dfly2::dfly2_bga_kernel<true>), grid, blk, 0,
                           (hipStream_t)stream, A);
    else
        hipLaunchKernelGGL((gen_dfly2::dfly2_bga_kernel<false>), grid, blk, 0,
                           (hipStream_t)stream, A);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
