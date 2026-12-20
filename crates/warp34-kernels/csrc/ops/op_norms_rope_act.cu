// Norms, RoPE, Embedding, and Activation kernels for warp34.
// Donor: vLLM 0.31.0 (GemmaRMSNorm 1.0 + weight, fused_qk_rmsnorm_rope_gate,
// RMSNormGated(norm_before_gate=True, activation="silu"), silu_and_mul).
#include "../warp34_cuda.h"
#include "hadamard_inline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>

// Preserve native FP16 rotary-cache precision at small angles despite this
// translation unit's -use_fast_math flag (MUFU sine has absolute error).
extern "C" __device__ float __nv_sinf(float);
extern "C" __device__ float __nv_cosf(float);
extern "C" __device__ float __nv_powf(float, float);
extern "C" __device__ float __nv_tanhf(float);

namespace warp34 {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* shared_warp_sums) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        shared_warp_sums[wid] = val;
    }
    __syncthreads();
    const int num_warps = blockDim.x >> 5;
    val = (threadIdx.x < num_warps) ? shared_warp_sums[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
        if (lane == 0) {
            shared_warp_sums[0] = val;
        }
    }
    __syncthreads();
    return shared_warp_sums[0];
}

__global__ void embed_lookup_f16_kernel(
    const int32_t* __restrict__ token_ids,
    const __half* __restrict__ embed_weight,
    __half* __restrict__ out_hidden,
    const uint8_t* __restrict__ valid_token_mask,
    int num_tokens,
    int hidden_size,
    int vocab_size) {
    const int row = blockIdx.x;
    if (row >= num_tokens) return;
    if (valid_token_mask != nullptr && valid_token_mask[row] == 0) {
        for (int c = threadIdx.x; c < hidden_size; c += blockDim.x) {
            out_hidden[(size_t)row * hidden_size + c] = __float2half(0.0f);
        }
        return;
    }
    int32_t tok = token_ids[row];
    if (tok < 0 || tok >= vocab_size) tok = 0;
    const __half* src = embed_weight + (size_t)tok * hidden_size;
    __half* dst = out_hidden + (size_t)row * hidden_size;
    for (int c = threadIdx.x; c < hidden_size; c += blockDim.x) {
        dst[c] = src[c];
    }
}

__global__ void copy_masked_rows_f16_kernel(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    const uint8_t* __restrict__ valid_token_mask,
    int num_tokens,
    int row_elems) {
    const int row = blockIdx.x;
    if (row >= num_tokens) return;
    if (valid_token_mask != nullptr && valid_token_mask[row] == 0) return;
    const __half* s = src + (size_t)row * row_elems;
    __half* d = dst + (size_t)row * row_elems;
    for (int c = threadIdx.x; c < row_elems; c += blockDim.x) {
        d[c] = s[c];
    }
}

template <int VEC_ITERS, int HAD512_WARPS = 0, int HAD_BLOCK = 512>
__global__ void gemma_rms_norm_vec8_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    __half* __restrict__ out_had64,
    const uint8_t* __restrict__ valid_token_mask,
    int hidden_size,
    float eps,
    float weight_bias) {
    const int row = blockIdx.x;
    const int vec_cols = hidden_size >> 3;
    uint4* out_v = (out != nullptr)
        ? reinterpret_cast<uint4*>(out + (size_t)row * hidden_size)
        : nullptr;
    uint4* out_had64_v = (out_had64 != nullptr)
        ? reinterpret_cast<uint4*>(out_had64 + (size_t)row * hidden_size)
        : nullptr;
    if (valid_token_mask != nullptr && valid_token_mask[row] == 0) {
        for (int vi = (int)threadIdx.x; vi < vec_cols; vi += (int)blockDim.x) {
            if (out_v != nullptr) out_v[vi] = make_uint4(0u, 0u, 0u, 0u);
            if (out_had64_v != nullptr) out_had64_v[vi] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const uint4* x_v = reinterpret_cast<const uint4*>(x + (size_t)row * hidden_size);
    const uint4* w_v = reinterpret_cast<const uint4*>(weight);

    __shared__ float s_warp[32];
    __shared__ float s_had512[HAD512_WARPS > 0 ? HAD512_WARPS : 1][32][8];
    float reg_v8[VEC_ITERS][8];
    float sum_sq = 0.0f;
#pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        const int vi = (int)threadIdx.x + k * (int)blockDim.x;
        if (vi < vec_cols) {
            const uint4 xv = __ldg(&x_v[vi]);
            const __half* xh = reinterpret_cast<const __half*>(&xv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vf = __half2float(xh[j]);
                reg_v8[k][j] = vf;
                sum_sq += vf * vf;
            }
        }
    }
    sum_sq = block_reduce_sum(sum_sq, s_warp);
    const float inv_rms = rsqrtf(sum_sq / (float)hidden_size + eps);

#pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        const int vi = (int)threadIdx.x + k * (int)blockDim.x;
        const bool active = vi < vec_cols;
        uint4 ov = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            uint4 wv = make_uint4(0u, 0u, 0u, 0u);
            if (w_v != nullptr) {
                wv = __ldg(&w_v[vi]);
            }
            const __half* wh = reinterpret_cast<const __half*>(&wv);
            __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w = (w_v != nullptr)
                    ? ((weight_bias != 0.0f) ? (weight_bias + __half2float(wh[j])) : __half2float(wh[j]))
                    : 1.0f;
                oh[j] = __float2half((reg_v8[k][j] * inv_rms) * w);
            }
            if (out_v != nullptr) {
                out_v[vi] = ov;
            }
        }
        if constexpr (HAD512_WARPS > 0) {
            const uint4 rot = (HAD_BLOCK == 1024)
                ? hadamard1024_vec8_f16(ov, active, s_had512)
                : hadamard512_vec8_f16(ov, active, s_had512);
            if (active && out_had64_v != nullptr) {
                out_had64_v[vi] = rot;
            }
        } else if (active && out_had64_v != nullptr) {
            out_had64_v[vi] = hadamard64_vec8_f16(ov, (int)threadIdx.x);
        }
    }
}

template <int VEC_ITERS>
__global__ void fused_sandwich_add_rms_norm_vec8_f16_kernel(
    const __half* __restrict__ x,
    __half* __restrict__ residual,
    const __half* __restrict__ post_weight,
    const __half* __restrict__ next_weight,
    __half* __restrict__ out,
    __half* __restrict__ out_had64,
    __nv_bfloat16* __restrict__ tap_dst_bf16,
    const uint8_t* __restrict__ valid_token_mask,
    int hidden_size,
    float post_eps,
    float next_eps,
    float next_weight_bias,
    int tap_row_stride,
    int tap_col_offset) {
    const int row = blockIdx.x;
    const int vec_cols = hidden_size >> 3;
    uint4* out_v = (out != nullptr)
        ? reinterpret_cast<uint4*>(out + (size_t)row * hidden_size)
        : nullptr;
    uint4* out_had64_v = (out_had64 != nullptr)
        ? reinterpret_cast<uint4*>(out_had64 + (size_t)row * hidden_size)
        : nullptr;
    if (valid_token_mask != nullptr && valid_token_mask[row] == 0) {
        for (int vi = (int)threadIdx.x; vi < vec_cols; vi += (int)blockDim.x) {
            if (out_v != nullptr) out_v[vi] = make_uint4(0u, 0u, 0u, 0u);
            if (out_had64_v != nullptr) out_had64_v[vi] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const uint4* x_v = reinterpret_cast<const uint4*>(x + (size_t)row * hidden_size);
    uint4* res_v = reinterpret_cast<uint4*>(residual + (size_t)row * hidden_size);
    uint4* tap_v = (tap_dst_bf16 != nullptr)
        ? reinterpret_cast<uint4*>(tap_dst_bf16 + (size_t)row * tap_row_stride + tap_col_offset)
        : nullptr;
    const uint4* pw_v = reinterpret_cast<const uint4*>(post_weight);
    const uint4* nw_v = reinterpret_cast<const uint4*>(next_weight);

    __shared__ float s_warp[32];
    float reg_v8[VEC_ITERS][8];

    // Pass 1: load x into registers and compute post-sublayer RMS.
    float sum_sq_post = 0.0f;
#pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        const int vi = (int)threadIdx.x + k * (int)blockDim.x;
        if (vi < vec_cols) {
            const uint4 xv = __ldg(&x_v[vi]);
            const __half* xh = reinterpret_cast<const __half*>(&xv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float xf = __half2float(xh[j]);
                reg_v8[k][j] = xf;
                sum_sq_post += xf * xf;
            }
        }
    }
    sum_sq_post = block_reduce_sum(sum_sq_post, s_warp);
    const float inv_rms_post = rsqrtf(sum_sq_post / (float)hidden_size + post_eps);

    // Pass 2: apply Gemma post-norm (rounding to FP16 to match unfused), add into residual,
    // export optional BF16 tap, and accumulate pre-norm RMS of the updated residual.
    float sum_sq_next = 0.0f;
#pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        const int vi = (int)threadIdx.x + k * (int)blockDim.x;
        if (vi < vec_cols) {
            const uint4 pwv = __ldg(&pw_v[vi]);
            const uint4 rv = res_v[vi];
            uint4 sv;
            const __half* pwh = reinterpret_cast<const __half*>(&pwv);
            const __half* rh = reinterpret_cast<const __half*>(&rv);
            __half* sh = reinterpret_cast<__half*>(&sv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float pw = 1.0f + __half2float(pwh[j]);
                const __half normed_post_h = __float2half((reg_v8[k][j] * inv_rms_post) * pw);
                sh[j] = __hadd(normed_post_h, rh[j]);
                const float vf = __half2float(normed_post_h) + __half2float(rh[j]);
                reg_v8[k][j] = vf;
                sum_sq_next += vf * vf;
            }
            res_v[vi] = sv;
            if (tap_v != nullptr) {
                uint4 tv;
                __nv_bfloat16* tbh = reinterpret_cast<__nv_bfloat16*>(&tv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    tbh[j] = __float2bfloat16(reg_v8[k][j]);
                }
                tap_v[vi] = tv;
            }
        }
    }
    sum_sq_next = block_reduce_sum(sum_sq_next, s_warp);
    const float inv_rms_next = rsqrtf(sum_sq_next / (float)hidden_size + next_eps);

    // Pass 3: apply next pre-norm + optional H_64 Hadamard rotation.
#pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        const int vi = (int)threadIdx.x + k * (int)blockDim.x;
        if (vi < vec_cols) {
            const uint4 nwv = __ldg(&nw_v[vi]);
            const __half* nwh = reinterpret_cast<const __half*>(&nwv);
            uint4 ov;
            __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float nw = (next_weight_bias != 0.0f)
                    ? (next_weight_bias + __half2float(nwh[j]))
                    : __half2float(nwh[j]);
                oh[j] = __float2half((reg_v8[k][j] * inv_rms_next) * nw);
            }
            if (out_v != nullptr) {
                out_v[vi] = ov;
            }
            if (out_had64_v != nullptr) {
                out_had64_v[vi] = hadamard64_vec8_f16(ov, (int)threadIdx.x);
            }
        }
    }
}

template <int MAX_ITERS>
__global__ void gemma_rms_norm_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    const uint8_t* __restrict__ valid_token_mask,
    int hidden_size,
    float eps,
    float weight_bias) {
    const int row = blockIdx.x;
    __half* out_row = out + (size_t)row * hidden_size;
    if (valid_token_mask != nullptr && valid_token_mask[row] == 0) {
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            out_row[i] = __float2half(0.0f);
        }
        return;
    }
    const __half* x_row = x + (size_t)row * hidden_size;

    __shared__ float s_warp[32];
    float reg_v[MAX_ITERS];
    float sum_sq = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_ITERS; k++) {
        const int i = threadIdx.x + k * blockDim.x;
        if (i < hidden_size) {
            float v = __half2float(x_row[i]);
            reg_v[k] = v;
            sum_sq += v * v;
        }
    }
    sum_sq = block_reduce_sum(sum_sq, s_warp);
    const float inv_rms = rsqrtf(sum_sq / (float)hidden_size + eps);

#pragma unroll
    for (int k = 0; k < MAX_ITERS; k++) {
        const int i = threadIdx.x + k * blockDim.x;
        if (i < hidden_size) {
            float v = reg_v[k] * inv_rms;
            float w = (weight != nullptr)
                ? ((weight_bias != 0.0f) ? (weight_bias + __half2float(weight[i])) : __half2float(weight[i]))
                : 1.0f;
            out_row[i] = __float2half(v * w);
        }
    }
}

__global__ void gemma_rms_norm_strided_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    __half* __restrict__ out_had64,
    const uint8_t* __restrict__ valid_token_mask,
    int hidden_size,
    float eps,
    float weight_bias) {
    const int row = blockIdx.x;
    __half* out_row = (out != nullptr) ? (out + (size_t)row * hidden_size) : nullptr;
    __half* had_row = (out_had64 != nullptr) ? (out_had64 + (size_t)row * hidden_size) : nullptr;
    if (valid_token_mask != nullptr && valid_token_mask[row] == 0) {
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            if (out_row != nullptr) out_row[i] = __float2half(0.0f);
            if (had_row != nullptr) had_row[i] = __float2half(0.0f);
        }
        return;
    }
    const __half* x_row = x + (size_t)row * hidden_size;

    __shared__ float s_warp[32];
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        const float v = __half2float(x_row[i]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq, s_warp);
    const float inv_rms = rsqrtf(sum_sq / (float)hidden_size + eps);

    if (had_row != nullptr) {
        const int vec_cols = hidden_size >> 3;
        for (int vi = threadIdx.x; vi < vec_cols; vi += blockDim.x) {
            const int col = vi << 3;
            uint4 ov;
            __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = __half2float(x_row[col + j]) * inv_rms;
                const float w = (weight != nullptr)
                    ? ((weight_bias != 0.0f) ? (weight_bias + __half2float(weight[col + j])) : __half2float(weight[col + j]))
                    : 1.0f;
                const __half h = __float2half(v * w);
                oh[j] = h;
                if (out_row != nullptr) out_row[col + j] = h;
            }
            const uint4 rot = hadamard64_vec8_f16(ov, (int)threadIdx.x);
            const __half* rh = reinterpret_cast<const __half*>(&rot);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                had_row[col + j] = rh[j];
            }
        }
    } else if (out_row != nullptr) {
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            const float v = __half2float(x_row[i]) * inv_rms;
            const float w = (weight != nullptr)
                ? ((weight_bias != 0.0f) ? (weight_bias + __half2float(weight[i])) : __half2float(weight[i]))
                : 1.0f;
            out_row[i] = __float2half(v * w);
        }
    }
}

template <int VEC_ITERS, int HAD512_WARPS = 0, int HAD_BLOCK = 512>
__global__ void fused_add_gemma_rms_norm_vec8_f16_kernel(
    const __half* __restrict__ x,
    __half* __restrict__ residual,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    __half* __restrict__ out_had64,
    __nv_bfloat16* __restrict__ tap_dst_bf16,
    const uint8_t* __restrict__ valid_token_mask,
    int hidden_size,
    float eps,
    int tap_row_stride,
    int tap_col_offset,
    float weight_bias) {
    const int row = blockIdx.x;
    const int vec_cols = hidden_size >> 3;
    uint4* out_v = (out != nullptr)
        ? reinterpret_cast<uint4*>(out + (size_t)row * hidden_size)
        : nullptr;
    uint4* out_had64_v = (out_had64 != nullptr)
        ? reinterpret_cast<uint4*>(out_had64 + (size_t)row * hidden_size)
        : nullptr;
    if (valid_token_mask != nullptr && valid_token_mask[row] == 0) {
        for (int vi = (int)threadIdx.x; vi < vec_cols; vi += (int)blockDim.x) {
            if (out_v != nullptr) out_v[vi] = make_uint4(0u, 0u, 0u, 0u);
            if (out_had64_v != nullptr) out_had64_v[vi] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const uint4* x_v = reinterpret_cast<const uint4*>(x + (size_t)row * hidden_size);
    uint4* res_v = reinterpret_cast<uint4*>(residual + (size_t)row * hidden_size);
    uint4* tap_v = (tap_dst_bf16 != nullptr)
        ? reinterpret_cast<uint4*>(tap_dst_bf16 + (size_t)row * tap_row_stride + tap_col_offset)
        : nullptr;
    const uint4* w_v = reinterpret_cast<const uint4*>(weight);

    __shared__ float s_warp[32];
    __shared__ float s_had512[HAD512_WARPS > 0 ? HAD512_WARPS : 1][32][8];
    float reg_v8[VEC_ITERS][8];
    float sum_sq = 0.0f;
#pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        const int vi = (int)threadIdx.x + k * (int)blockDim.x;
        if (vi < vec_cols) {
            const uint4 xv = __ldg(&x_v[vi]);
            const uint4 rv = res_v[vi];
            uint4 sv;
            const __half* xh = reinterpret_cast<const __half*>(&xv);
            const __half* rh = reinterpret_cast<const __half*>(&rv);
            __half* sh = reinterpret_cast<__half*>(&sv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sh[j] = __hadd(xh[j], rh[j]);
                const float vf = __half2float(xh[j]) + __half2float(rh[j]);
                reg_v8[k][j] = vf;
                sum_sq += vf * vf;
            }
            res_v[vi] = sv;
            if (tap_v != nullptr) {
                uint4 tv;
                __nv_bfloat16* tbh = reinterpret_cast<__nv_bfloat16*>(&tv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    tbh[j] = __float2bfloat16(reg_v8[k][j]);
                }
                tap_v[vi] = tv;
            }
        }
    }
    sum_sq = block_reduce_sum(sum_sq, s_warp);
    const float inv_rms = rsqrtf(sum_sq / (float)hidden_size + eps);
#pragma unroll
    for (int k = 0; k < VEC_ITERS; ++k) {
        const int vi = (int)threadIdx.x + k * (int)blockDim.x;
        const bool active = vi < vec_cols;
        uint4 ov = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            const uint4 wv = __ldg(&w_v[vi]);
            const __half* wh = reinterpret_cast<const __half*>(&wv);
            __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w = (weight_bias != 0.0f) ? (weight_bias + __half2float(wh[j])) : __half2float(wh[j]);
                oh[j] = __float2half((reg_v8[k][j] * inv_rms) * w);
            }
            if (out_v != nullptr) {
                out_v[vi] = ov;
            }
        }
        if constexpr (HAD512_WARPS > 0) {
            const uint4 rot = (HAD_BLOCK == 1024)
                ? hadamard1024_vec8_f16(ov, active, s_had512)
                : hadamard512_vec8_f16(ov, active, s_had512);
            if (active && out_had64_v != nullptr) {
                out_had64_v[vi] = rot;
            }
        } else if (active && out_had64_v != nullptr) {
            out_had64_v[vi] = hadamard64_vec8_f16(ov, (int)threadIdx.x);
        }
    }
}

template <int MAX_ITERS>
__global__ void fused_add_gemma_rms_norm_f16_kernel(
    const __half* __restrict__ x,
    __half* __restrict__ residual,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    __nv_bfloat16* __restrict__ tap_dst_bf16,
    const uint8_t* __restrict__ valid_token_mask,
    int hidden_size,
    float eps,
    int tap_row_stride,
    int tap_col_offset,
    float weight_bias) {
    const int row = blockIdx.x;
    __half* out_row = out + (size_t)row * hidden_size;
    if (valid_token_mask != nullptr && valid_token_mask[row] == 0) {
        for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
            out_row[i] = __float2half(0.0f);
        }
        return;
    }
    const __half* x_row = x + (size_t)row * hidden_size;
    __half* res_row = residual + (size_t)row * hidden_size;
    __nv_bfloat16* tap_row = (tap_dst_bf16 != nullptr)
        ? (tap_dst_bf16 + (size_t)row * tap_row_stride + tap_col_offset)
        : nullptr;

    __shared__ float s_warp[32];
    float reg_v[MAX_ITERS];
    float sum_sq = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_ITERS; k++) {
        const int i = threadIdx.x + k * blockDim.x;
        if (i < hidden_size) {
            const __half x_val = x_row[i];
            const __half res_old = res_row[i];
            if (tap_row != nullptr) {
                tap_row[i] = __float2bfloat16(__half2float(res_old) + __half2float(x_val));
            }
            __half sum_h = __hadd(x_val, res_old);
            res_row[i] = sum_h;
            // Native Gemma normalizes the unrounded FP32 sum (numerator and
            // variance), while the persistent residual remains FP16.
            float v = __half2float(x_val) + __half2float(res_old);
            reg_v[k] = v;
            sum_sq += v * v;
        }
    }
    sum_sq = block_reduce_sum(sum_sq, s_warp);
    const float inv_rms = rsqrtf(sum_sq / (float)hidden_size + eps);

#pragma unroll
    for (int k = 0; k < MAX_ITERS; k++) {
        const int i = threadIdx.x + k * blockDim.x;
        if (i < hidden_size) {
            float v = reg_v[k] * inv_rms;
            float w = (weight_bias != 0.0f) ? (weight_bias + __half2float(weight[i])) : __half2float(weight[i]);
            out_row[i] = __float2half(v * w);
        }
    }
}

// RMSNormGated(norm_before_gate=True, activation="silu" or "sigmoid"):
// Specialized 1-warp-per-row kernel for head_dim == 128 (e.g. Qwen 3.5 / Qwen 3.8 GDN).
// Vectorized 64-bit uint2 loads, single intra-warp shuffle reduction, zero smem, zero syncthreads.
template <bool IS_SIGMOID, bool HADAMARD_64 = false>
__global__ void rms_norm_gated_d128_warp_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ z,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    const uint8_t* __restrict__ valid_token_mask,
    int total_rows,
    int num_v_heads,
    int z_token_stride,
    float eps) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= total_rows) return;

    const int token_idx = row / num_v_heads;
    const int head_idx = row % num_v_heads;
    if (valid_token_mask != nullptr && valid_token_mask[token_idx] == 0) return;

    const int col4 = lane * 4;
    const __half* x_row = x + (size_t)row * 128 + col4;
    const __half* z_row = z + (size_t)token_idx * z_token_stride + (size_t)head_idx * 128 + col4;
    __half* out_row = out + (size_t)row * 128 + col4;

    const uint2 xv_u2 = *reinterpret_cast<const uint2*>(x_row);
    const __half2* xv_h2 = reinterpret_cast<const __half2*>(&xv_u2);
    const float2 x01 = __half22float2(xv_h2[0]);
    const float2 x23 = __half22float2(xv_h2[1]);

    float sum_sq = (x01.x * x01.x + x01.y * x01.y) + (x23.x * x23.x + x23.y * x23.y);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    }
    const float inv_rms = rsqrtf(sum_sq * 0.0078125f + eps);

    const uint2 zv_u2 = *reinterpret_cast<const uint2*>(z_row);
    const __half2* zv_h2 = reinterpret_cast<const __half2*>(&zv_u2);
    const float2 z01 = __half22float2(zv_h2[0]);
    const float2 z23 = __half22float2(zv_h2[1]);

    const uint2 wv_u2 = *reinterpret_cast<const uint2*>(weight + col4);
    const __half2* wv_h2 = reinterpret_cast<const __half2*>(&wv_u2);
    const float2 w01 = __half22float2(wv_h2[0]);
    const float2 w23 = __half22float2(wv_h2[1]);

    const float g0 = (IS_SIGMOID ? 1.0f : z01.x) / (1.0f + expf(-z01.x));
    const float g1 = (IS_SIGMOID ? 1.0f : z01.y) / (1.0f + expf(-z01.y));
    const float g2 = (IS_SIGMOID ? 1.0f : z23.x) / (1.0f + expf(-z23.x));
    const float g3 = (IS_SIGMOID ? 1.0f : z23.y) / (1.0f + expf(-z23.y));

    const __half2 o01 = __floats2half2_rn(x01.x * inv_rms * w01.x * g0, x01.y * inv_rms * w01.y * g1);
    const __half2 o23 = __floats2half2_rn(x23.x * inv_rms * w23.x * g2, x23.y * inv_rms * w23.y * g3);

    uint2 out_u2;
    __half2* out_h2 = reinterpret_cast<__half2*>(&out_u2);
    out_h2[0] = o01;
    out_h2[1] = o23;
    if (HADAMARD_64) {
        out_u2 = hadamard64_vec4_f16(out_u2, lane);
    }
    *reinterpret_cast<uint2*>(out_row) = out_u2;
}

// Generic fallback: Each block processes one (token, v_head) row of length head_dim.
template <bool IS_SIGMOID>
__global__ void rms_norm_gated_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ z,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    const uint8_t* __restrict__ valid_token_mask,
    int num_v_heads,
    int head_dim,
    int z_token_stride,
    float eps) {
    const int row = blockIdx.x;
    const int token_idx = row / num_v_heads;
    const int head_idx = row % num_v_heads;
    if (valid_token_mask != nullptr && valid_token_mask[token_idx] == 0) return;

    const __half* x_row = x + (size_t)row * head_dim;
    const __half* z_row = z + (size_t)token_idx * z_token_stride + (size_t)head_idx * head_dim;
    __half* out_row = out + (size_t)row * head_dim;

    __shared__ float s_warp[32];
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = __half2float(x_row[i]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq, s_warp);
    const float inv_rms = rsqrtf(sum_sq / (float)head_dim + eps);

    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float xv = __half2float(x_row[i]);
        float zv = __half2float(z_row[i]);
        float wv = __half2float(weight[i]);
        float normed = xv * inv_rms * wv;
        float gate = (IS_SIGMOID ? 1.0f : zv) / (1.0f + expf(-zv));
        out_row[i] = __float2half(normed * gate);
    }
}

// Fused Q/Gate split (or ungated Q when gate_out == nullptr) + per-head RMSNorm on Q and K + partial/full interleaved 3D mRoPE.
// Grid: (num_tokens, num_q_heads + num_kv_heads), Block: 128 threads (or head_dim / 2).
__global__ void fused_qk_rmsnorm_rope_gate_f16_kernel(
    const __half* __restrict__ q_gate_in,
    const __half* __restrict__ k_in,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const uint8_t* __restrict__ valid_token_mask,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ gate_out,
    int pos_plane_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int mrope_s0,
    int mrope_s1,
    int mrope_s2,
    int q_gate_row_stride,
    int k_row_stride,
    float rope_theta,
    float rms_eps,
    float weight_bias,
    float yarn_factor,
    float yarn_low,
    float yarn_inv_span,
    float yarn_mscale) {
    const int tok = blockIdx.x;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;

    const int head_idx = blockIdx.y;
    const bool is_q = head_idx < num_q_heads;
    const int local_head = is_q ? head_idx : (head_idx - num_q_heads);

    extern __shared__ float smem[];
    float* s_warp = smem;               // [32]
    float* s_normed = smem + 32;        // [head_dim]

    const __half* src_head = nullptr;
    const __half* norm_w = nullptr;
    __half* dst_head = nullptr;

    if (is_q) {
        if (gate_out != nullptr) {
            const __half* qg_base =
                q_gate_in + (size_t)tok * q_gate_row_stride + (size_t)local_head * (2 * head_dim);
            src_head = qg_base;
            const __half* gate_src = qg_base + head_dim;
            __half* gate_dst = gate_out + ((size_t)tok * num_q_heads + local_head) * head_dim;
            if ((head_dim & 7) == 0 &&
                ((((uintptr_t)gate_src | (uintptr_t)gate_dst) & 15u) == 0u)) {
                const int vec_hd = head_dim >> 3;
                const uint4* gs_v = reinterpret_cast<const uint4*>(gate_src);
                uint4* gd_v = reinterpret_cast<uint4*>(gate_dst);
                for (int v = threadIdx.x; v < vec_hd; v += blockDim.x) {
                    gd_v[v] = __ldg(&gs_v[v]);
                }
            } else {
                for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
                    gate_dst[i] = gate_src[i];
                }
            }
        } else {
            src_head =
                q_gate_in + (size_t)tok * q_gate_row_stride + (size_t)local_head * head_dim;
        }
        norm_w = q_norm_w;
        dst_head = q_out + ((size_t)tok * num_q_heads + local_head) * head_dim;
    } else {
        src_head = k_in + (size_t)tok * k_row_stride + (size_t)local_head * head_dim;
        norm_w = k_norm_w;
        dst_head = k_out + ((size_t)tok * num_kv_heads + local_head) * head_dim;
    }

    float sum_sq = 0.0f;
    const bool vec_src_w = ((head_dim & 7) == 0) &&
                           ((((uintptr_t)src_head | (uintptr_t)norm_w) & 15u) == 0u);
    if (vec_src_w) {
        const int vec_hd = head_dim >> 3;
        const uint4* src_v = reinterpret_cast<const uint4*>(src_head);
        for (int vc = threadIdx.x; vc < vec_hd; vc += blockDim.x) {
            const uint4 u = __ldg(&src_v[vc]);
            const __half* h = reinterpret_cast<const __half*>(&u);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = __half2float(h[j]);
                sum_sq += v * v;
            }
        }
    } else {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            float v = __half2float(src_head[i]);
            sum_sq += v * v;
        }
    }
    sum_sq = block_reduce_sum(sum_sq, s_warp);
    const float inv_rms = rsqrtf(sum_sq / (float)head_dim + rms_eps);

    if (vec_src_w) {
        const int vec_hd = head_dim >> 3;
        const uint4* src_v = reinterpret_cast<const uint4*>(src_head);
        const uint4* w_v = reinterpret_cast<const uint4*>(norm_w);
        for (int vc = threadIdx.x; vc < vec_hd; vc += blockDim.x) {
            const uint4 u = __ldg(&src_v[vc]);
            const uint4 wu = __ldg(&w_v[vc]);
            const __half* h = reinterpret_cast<const __half*>(&u);
            const __half* wh = reinterpret_cast<const __half*>(&wu);
            const int base_i = vc << 3;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = __half2float(h[j]) * inv_rms;
                const float w = (weight_bias != 0.0f) ? (weight_bias + __half2float(wh[j])) : __half2float(wh[j]);
                s_normed[base_i + j] = __half2float(__float2half(v * w));
            }
        }
    } else {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            float v = __half2float(src_head[i]) * inv_rms;
            float w = (weight_bias != 0.0f) ? (weight_bias + __half2float(norm_w[i])) : __half2float(norm_w[i]);
            s_normed[i] = __half2float(__float2half(v * w));
        }
    }
    __syncthreads();

    const int half_rot = rotary_dim / 2;
    for (int i = threadIdx.x; i < half_rot; i += blockDim.x) {
        int plane = 0;
        if ((i % 3) == 1 && i < mrope_s1 * 3) {
            plane = 1;
        } else if ((i % 3) == 2 && i < mrope_s2 * 3) {
            plane = 2;
        }
        const float pos = (float)positions[(size_t)plane * pos_plane_stride + tok];
        // Native cache construction computes reciprocal(pow(theta, exponent)),
        // not pow(theta, -exponent); near sine zeros the difference is observable.
        float inv_freq = __fdiv_rn(1.0f, __nv_powf(rope_theta, (float)(2 * i) / (float)rotary_dim));
        if (yarn_factor > 1.0f) {
            float ramp = ((float)i - yarn_low) * yarn_inv_span;
            ramp = fminf(fmaxf(ramp, 0.0f), 1.0f);
            const float extrap = 1.0f - ramp;
            inv_freq = (inv_freq / yarn_factor) * (1.0f - extrap) + inv_freq * extrap;
        }
        const float angle = pos * inv_freq;
        float sin_a = __nv_sinf(angle) * yarn_mscale;
        float cos_a = __nv_cosf(angle) * yarn_mscale;
        // Native target MRotaryEmbedding stores its cache in the query dtype
        // (FP16). Fused Triton loads those rounded coefficients into FP32.
        sin_a = __half2float(__float2half_rn(sin_a));
        cos_a = __half2float(__float2half_rn(cos_a));

        const float x1 = s_normed[i];
        const float x2 = s_normed[i + half_rot];
        dst_head[i] = __float2half(x1 * cos_a - x2 * sin_a);
        dst_head[i + half_rot] = __float2half(x2 * cos_a + x1 * sin_a);
    }
    if ((rotary_dim & 7) == 0 && (head_dim & 7) == 0 &&
        (((uintptr_t)dst_head & 15u) == 0u)) {
        const int vec_start = rotary_dim >> 3;
        const int vec_end = head_dim >> 3;
        uint4* dst_v = reinterpret_cast<uint4*>(dst_head);
        for (int vc = vec_start + threadIdx.x; vc < vec_end; vc += blockDim.x) {
            uint4 ov;
            __half* oh = reinterpret_cast<__half*>(&ov);
            const int base_i = vc << 3;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                oh[j] = __float2half(s_normed[base_i + j]);
            }
            dst_v[vc] = ov;
        }
    } else {
        for (int i = rotary_dim + threadIdx.x; i < head_dim; i += blockDim.x) {
            dst_head[i] = __float2half(s_normed[i]);
        }
    }
}

__global__ void silu_and_mul_f16_kernel(
    const __half* __restrict__ gate_up,
    __half* __restrict__ out,
    const uint8_t* __restrict__ valid_token_mask,
    int intermediate_size) {
    const int tok = blockIdx.x;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;
    if ((intermediate_size & 7) == 0 &&
        ((((uintptr_t)gate_up | (uintptr_t)out) & 15u) == 0u)) {
        const int vcol = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
        const int vec_cols = intermediate_size >> 3;
        if (vcol >= vec_cols) return;
        const uint4* row_in_v =
            reinterpret_cast<const uint4*>(gate_up + (size_t)tok * (2 * intermediate_size));
        const uint4 gv = __ldg(&row_in_v[vcol]);
        const uint4 uv = __ldg(&row_in_v[vcol + vec_cols]);
        uint4 ov;
        const __half* gh = reinterpret_cast<const __half*>(&gv);
        const __half* uh = reinterpret_cast<const __half*>(&uv);
        __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float g = __half2float(gh[j]);
            const float u = __half2float(uh[j]);
            oh[j] = __float2half((g / (1.0f + expf(-g))) * u);
        }
        reinterpret_cast<uint4*>(out + (size_t)tok * intermediate_size)[vcol] = ov;
        return;
    }
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= intermediate_size) return;

    const __half* row_in = gate_up + (size_t)tok * (2 * intermediate_size);
    const float g = __half2float(row_in[col]);
    const float u = __half2float(row_in[col + intermediate_size]);
    const float silu_g = g / (1.0f + expf(-g));
    out[(size_t)tok * intermediate_size + col] = __float2half(silu_g * u);
}

__global__ void silu_and_mul_split_f16_kernel(
    const __half* __restrict__ gate,
    const __half* __restrict__ up,
    __half* __restrict__ out,
    const uint8_t* __restrict__ valid_token_mask,
    int intermediate_size) {
    const int tok = blockIdx.x;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= intermediate_size) return;

    const size_t idx = (size_t)tok * intermediate_size + col;
    const float g = __half2float(gate[idx]);
    const float u = __half2float(up[idx]);
    const float silu_g = g / (1.0f + expf(-g));
    out[idx] = __float2half(silu_g * u);
}

__global__ void apply_attn_output_gate_f16_kernel(
    const __half* __restrict__ attn_out,
    const __half* __restrict__ gate,
    __half* __restrict__ out,
    const uint8_t* __restrict__ valid_token_mask,
    int total_dim) {
    const int tok = blockIdx.x;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;
    const int col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= total_dim) return;

    const size_t idx = (size_t)tok * total_dim + col;
    const float a = __half2float(attn_out[idx]);
    const float g = __half2float(gate[idx]);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[idx] = __float2half(a * sig);
}

__global__ void silu_and_mul_hadamard_f16_kernel(
    const __half* __restrict__ gate_up,
    __half* __restrict__ out,
    const uint8_t* __restrict__ valid_token_mask,
    int intermediate_size) {
    const int tok = blockIdx.x;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;
    const int vcol = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
    const int vec_cols = intermediate_size >> 3;
    if (vcol >= vec_cols) return;
    const int col = vcol << 3;
    const __half* row_in = gate_up + (size_t)tok * (2 * intermediate_size);
    __half* row_out = out + (size_t)tok * intermediate_size;
    const bool aligned = ((((uintptr_t)gate_up | (uintptr_t)out) & 15u) == 0u);
    uint4 ov;
    __half* oh = reinterpret_cast<__half*>(&ov);
    if (aligned) {
        const uint4* row_in_v = reinterpret_cast<const uint4*>(row_in);
        const uint4 gv = __ldg(&row_in_v[vcol]);
        const uint4 uv = __ldg(&row_in_v[vcol + vec_cols]);
        const __half* gh = reinterpret_cast<const __half*>(&gv);
        const __half* uh = reinterpret_cast<const __half*>(&uv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float g = __half2float(gh[j]);
            const float u = __half2float(uh[j]);
            oh[j] = __float2half((g / (1.0f + expf(-g))) * u);
        }
        reinterpret_cast<uint4*>(row_out)[vcol] = hadamard64_vec8_f16(ov, (int)threadIdx.x);
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float g = __half2float(row_in[col + j]);
            const float u = __half2float(row_in[col + intermediate_size + j]);
            oh[j] = __float2half((g / (1.0f + expf(-g))) * u);
        }
        const uint4 rot = hadamard64_vec8_f16(ov, (int)threadIdx.x);
        const __half* rh = reinterpret_cast<const __half*>(&rot);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            row_out[col + j] = rh[j];
        }
    }
}

__global__ void apply_attn_output_gate_hadamard_f16_kernel(
    const __half* __restrict__ attn_out,
    const __half* __restrict__ gate,
    __half* __restrict__ out,
    const uint8_t* __restrict__ valid_token_mask,
    int total_dim) {
    const int tok = blockIdx.x;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;
    const int vcol = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
    const int vec_cols = total_dim >> 3;
    if (vcol >= vec_cols) return;
    const int col = vcol << 3;
    const size_t row_off = (size_t)tok * total_dim;
    const bool aligned = ((((uintptr_t)attn_out | (uintptr_t)gate | (uintptr_t)out) & 15u) == 0u);
    uint4 ov;
    __half* oh = reinterpret_cast<__half*>(&ov);
    if (aligned) {
        const uint4 av = __ldg(&reinterpret_cast<const uint4*>(attn_out + row_off)[vcol]);
        const uint4 gv = __ldg(&reinterpret_cast<const uint4*>(gate + row_off)[vcol]);
        const __half* ah = reinterpret_cast<const __half*>(&av);
        const __half* gh = reinterpret_cast<const __half*>(&gv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float a = __half2float(ah[j]);
            const float g = __half2float(gh[j]);
            oh[j] = __float2half(a * (1.0f / (1.0f + expf(-g))));
        }
        reinterpret_cast<uint4*>(out + row_off)[vcol] = hadamard64_vec8_f16(ov, (int)threadIdx.x);
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float a = __half2float(attn_out[row_off + col + j]);
            const float g = __half2float(gate[row_off + col + j]);
            oh[j] = __float2half(a * (1.0f / (1.0f + expf(-g))));
        }
        const uint4 rot = hadamard64_vec8_f16(ov, (int)threadIdx.x);
        const __half* rh = reinterpret_cast<const __half*>(&rot);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[row_off + col + j] = rh[j];
        }
    }
}

template <int HAD_BLOCK = 512>
__global__ void silu_and_mul_hadamard512_f16_kernel(
    const __half* __restrict__ gate_up,
    __half* __restrict__ out,
    const uint8_t* __restrict__ valid_token_mask,
    int intermediate_size) {
    __shared__ float s_had512[4][32][8];
    const int tok = blockIdx.x;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;
    const int vcol = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
    const int vec_cols = intermediate_size >> 3;
    const bool active = vcol < vec_cols;
    const int col = vcol << 3;
    const __half* row_in = gate_up + (size_t)tok * (2 * intermediate_size);
    __half* row_out = out + (size_t)tok * intermediate_size;
    const bool aligned = ((((uintptr_t)gate_up | (uintptr_t)out) & 15u) == 0u);
    uint4 ov = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        __half* oh = reinterpret_cast<__half*>(&ov);
        if (aligned) {
            const uint4* row_in_v = reinterpret_cast<const uint4*>(row_in);
            const uint4 gv = __ldg(&row_in_v[vcol]);
            const uint4 uv = __ldg(&row_in_v[vcol + vec_cols]);
            const __half* gh = reinterpret_cast<const __half*>(&gv);
            const __half* uh = reinterpret_cast<const __half*>(&uv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float g = __half2float(gh[j]);
                const float u = __half2float(uh[j]);
                oh[j] = __float2half((g / (1.0f + expf(-g))) * u);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float g = __half2float(row_in[col + j]);
                const float u = __half2float(row_in[col + intermediate_size + j]);
                oh[j] = __float2half((g / (1.0f + expf(-g))) * u);
            }
        }
    }
    const uint4 rot = (HAD_BLOCK == 1024)
        ? hadamard1024_vec8_f16(ov, active, s_had512)
        : hadamard512_vec8_f16(ov, active, s_had512);
    if (active) {
        if (aligned) {
            reinterpret_cast<uint4*>(row_out)[vcol] = rot;
        } else {
            const __half* rh = reinterpret_cast<const __half*>(&rot);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                row_out[col + j] = rh[j];
            }
        }
    }
}

template <int HAD_BLOCK = 512>
__global__ void apply_attn_output_gate_hadamard512_f16_kernel(
    const __half* __restrict__ attn_out,
    const __half* __restrict__ gate,
    __half* __restrict__ out,
    const uint8_t* __restrict__ valid_token_mask,
    int total_dim) {
    __shared__ float s_had512[4][32][8];
    const int tok = blockIdx.x;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;
    const int vcol = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
    const int vec_cols = total_dim >> 3;
    const bool active = vcol < vec_cols;
    const int col = vcol << 3;
    const size_t row_off = (size_t)tok * total_dim;
    const bool aligned = ((((uintptr_t)attn_out | (uintptr_t)gate | (uintptr_t)out) & 15u) == 0u);
    uint4 ov = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        __half* oh = reinterpret_cast<__half*>(&ov);
        if (aligned) {
            const uint4 av = __ldg(&reinterpret_cast<const uint4*>(attn_out + row_off)[vcol]);
            const uint4 gv = __ldg(&reinterpret_cast<const uint4*>(gate + row_off)[vcol]);
            const __half* ah = reinterpret_cast<const __half*>(&av);
            const __half* gh = reinterpret_cast<const __half*>(&gv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = __half2float(ah[j]);
                const float g = __half2float(gh[j]);
                oh[j] = __float2half(a * (1.0f / (1.0f + expf(-g))));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float a = __half2float(attn_out[row_off + col + j]);
                const float g = __half2float(gate[row_off + col + j]);
                oh[j] = __float2half(a * (1.0f / (1.0f + expf(-g))));
            }
        }
    }
    const uint4 rot = (HAD_BLOCK == 1024)
        ? hadamard1024_vec8_f16(ov, active, s_had512)
        : hadamard512_vec8_f16(ov, active, s_had512);
    if (active) {
        if (aligned) {
            reinterpret_cast<uint4*>(out + row_off)[vcol] = rot;
        } else {
            const __half* rh = reinterpret_cast<const __half*>(&rot);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                out[row_off + col + j] = rh[j];
            }
        }
    }
}

}  // namespace warp34

extern "C" int warp34_embed_lookup_f16(const warp34_exec* ex, const int32_t* token_ids,
                                    const void* embed_weight, void* out_hidden,
                                    const uint8_t* valid_token_mask,
                                    int num_tokens, int hidden_size, int vocab_size) {
    if (ex == nullptr || token_ids == nullptr || embed_weight == nullptr || out_hidden == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || hidden_size <= 0) return 0;
    warp34::embed_lookup_f16_kernel<<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
        token_ids, (const __half*)embed_weight, (__half*)out_hidden,
        valid_token_mask, num_tokens, hidden_size, vocab_size);
    return (int)cudaGetLastError();
}

extern "C" int warp34_copy_masked_rows_f16(const warp34_exec* ex, const void* src, void* dst,
                                        const uint8_t* valid_token_mask,
                                        int num_tokens, int row_elems) {
    if (ex == nullptr || src == nullptr || dst == nullptr) return (int)cudaErrorInvalidValue;
    if (num_tokens <= 0 || row_elems <= 0) return 0;
    warp34::copy_masked_rows_f16_kernel<<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)src, (__half*)dst, valid_token_mask, num_tokens, row_elems);
    return (int)cudaGetLastError();
}

static int launch_rms_norm_hadamard_f16(
    const warp34_exec* ex,
    const void* x,
    const void* weight,
    void* out,
    void* out_had64,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int hidden_size,
    float eps,
    float weight_bias) {
    if (ex == nullptr || x == nullptr || (out == nullptr && out_had64 == nullptr)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || hidden_size <= 0) return 0;
    if (out_had64 != nullptr && (hidden_size & 63) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    const bool vec8_ok =
        (hidden_size <= 12288) && ((hidden_size & 7) == 0) &&
        ((((uintptr_t)x | (uintptr_t)weight | (uintptr_t)out | (uintptr_t)out_had64) & 15u) == 0u);
    if (vec8_ok) {
        if (hidden_size <= 2048) {
            warp34::gemma_rms_norm_vec8_f16_kernel<1><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)x, (const __half*)weight, (__half*)out, (__half*)out_had64,
                valid_token_mask, hidden_size, eps, weight_bias);
        } else if (hidden_size <= 4096) {
            warp34::gemma_rms_norm_vec8_f16_kernel<1><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)x, (const __half*)weight, (__half*)out, (__half*)out_had64,
                valid_token_mask, hidden_size, eps, weight_bias);
        } else if (hidden_size <= 8192) {
            warp34::gemma_rms_norm_vec8_f16_kernel<2><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)x, (const __half*)weight, (__half*)out, (__half*)out_had64,
                valid_token_mask, hidden_size, eps, weight_bias);
        } else {
            warp34::gemma_rms_norm_vec8_f16_kernel<3><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)x, (const __half*)weight, (__half*)out, (__half*)out_had64,
                valid_token_mask, hidden_size, eps, weight_bias);
        }
        return (int)cudaGetLastError();
    }
    if (hidden_size > 12288) {
        warp34::gemma_rms_norm_strided_f16_kernel<<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)weight, (__half*)out, (__half*)out_had64,
            valid_token_mask, hidden_size, eps, weight_bias);
        return (int)cudaGetLastError();
    }
    if (out_had64 != nullptr || out == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (hidden_size <= 2560) {
        warp34::gemma_rms_norm_f16_kernel<10><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)weight, (__half*)out,
            valid_token_mask, hidden_size, eps, weight_bias);
    } else if (hidden_size <= 4096) {
        warp34::gemma_rms_norm_f16_kernel<16><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)weight, (__half*)out,
            valid_token_mask, hidden_size, eps, weight_bias);
    } else if (hidden_size <= 5120) {
        warp34::gemma_rms_norm_f16_kernel<20><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)weight, (__half*)out,
            valid_token_mask, hidden_size, eps, weight_bias);
    } else if (hidden_size <= 6144) {
        warp34::gemma_rms_norm_f16_kernel<24><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)weight, (__half*)out,
            valid_token_mask, hidden_size, eps, weight_bias);
    } else {
        warp34::gemma_rms_norm_f16_kernel<48><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)weight, (__half*)out,
            valid_token_mask, hidden_size, eps, weight_bias);
    }
    return (int)cudaGetLastError();
}

extern "C" int warp34_gemma_rms_norm_hadamard_f16(
    const warp34_exec* ex,
    const void* x,
    const void* weight,
    void* out,
    void* out_had64,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int hidden_size,
    float eps) {
    return launch_rms_norm_hadamard_f16(
        ex, x, weight, out, out_had64, valid_token_mask, num_tokens, hidden_size, eps, 1.0f);
}

extern "C" int warp34_gemma_rms_norm_hadamard512_f16(
    const warp34_exec* ex,
    const void* x,
    const void* weight,
    void* out,
    void* out_had512,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int hidden_size,
    float eps) {
    if (ex == nullptr || x == nullptr || weight == nullptr || out_had512 == nullptr ||
        (hidden_size & 511) != 0 || hidden_size > 12288 ||
        ((((uintptr_t)x | (uintptr_t)weight | (uintptr_t)out | (uintptr_t)out_had512) & 15u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || hidden_size <= 0) return 0;
    if (hidden_size <= 2048) {
        warp34::gemma_rms_norm_vec8_f16_kernel<1, 8><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)weight, (__half*)out, (__half*)out_had512,
            valid_token_mask, hidden_size, eps, 1.0f);
    } else if (hidden_size <= 4096) {
        warp34::gemma_rms_norm_vec8_f16_kernel<1, 16><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)weight, (__half*)out, (__half*)out_had512,
            valid_token_mask, hidden_size, eps, 1.0f);
    } else if (hidden_size <= 8192) {
        warp34::gemma_rms_norm_vec8_f16_kernel<2, 16><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)weight, (__half*)out, (__half*)out_had512,
            valid_token_mask, hidden_size, eps, 1.0f);
    } else {
        warp34::gemma_rms_norm_vec8_f16_kernel<3, 16><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)weight, (__half*)out, (__half*)out_had512,
            valid_token_mask, hidden_size, eps, 1.0f);
    }
    return (int)cudaGetLastError();
}

extern "C" int warp34_gemma_rms_norm_hadamard1024_f16(
    const warp34_exec* ex,
    const void* x,
    const void* weight,
    void* out,
    void* out_had1024,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int hidden_size,
    float eps) {
    if (ex == nullptr || x == nullptr || weight == nullptr || out_had1024 == nullptr ||
        (hidden_size & 1023) != 0 || hidden_size > 12288 ||
        ((((uintptr_t)x | (uintptr_t)weight | (uintptr_t)out | (uintptr_t)out_had1024) & 15u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || hidden_size <= 0) return 0;
    if (hidden_size <= 2048) {
        warp34::gemma_rms_norm_vec8_f16_kernel<1, 8, 1024><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)weight, (__half*)out, (__half*)out_had1024,
            valid_token_mask, hidden_size, eps, 1.0f);
    } else if (hidden_size <= 4096) {
        warp34::gemma_rms_norm_vec8_f16_kernel<1, 16, 1024><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)weight, (__half*)out, (__half*)out_had1024,
            valid_token_mask, hidden_size, eps, 1.0f);
    } else if (hidden_size <= 8192) {
        warp34::gemma_rms_norm_vec8_f16_kernel<2, 16, 1024><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)weight, (__half*)out, (__half*)out_had1024,
            valid_token_mask, hidden_size, eps, 1.0f);
    } else {
        warp34::gemma_rms_norm_vec8_f16_kernel<3, 16, 1024><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)weight, (__half*)out, (__half*)out_had1024,
            valid_token_mask, hidden_size, eps, 1.0f);
    }
    return (int)cudaGetLastError();
}

extern "C" int warp34_fused_add_gemma_rms_norm_tap_hadamard512_f16(
    const warp34_exec* ex,
    const void* x,
    void* residual,
    const void* weight,
    void* out,
    void* out_had512,
    void* tap_dst_bf16,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int hidden_size,
    float eps,
    int tap_row_stride,
    int tap_col_offset) {
    if (ex == nullptr || x == nullptr || residual == nullptr || weight == nullptr ||
        out_had512 == nullptr || (hidden_size & 511) != 0 || hidden_size > 6144 ||
        ((tap_dst_bf16 != nullptr) &&
         (tap_col_offset < 0 || tap_row_stride < tap_col_offset + hidden_size ||
          (((tap_row_stride | tap_col_offset) & 7) != 0))) ||
        ((((uintptr_t)x | (uintptr_t)residual | (uintptr_t)tap_dst_bf16 |
           (uintptr_t)weight | (uintptr_t)out | (uintptr_t)out_had512) & 15u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || hidden_size <= 0) return 0;
    if (hidden_size <= 2048) {
        warp34::fused_add_gemma_rms_norm_vec8_f16_kernel<1, 8><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (__half*)residual, (const __half*)weight, (__half*)out, (__half*)out_had512,
            (__nv_bfloat16*)tap_dst_bf16, valid_token_mask, hidden_size, eps,
            tap_row_stride, tap_col_offset, 1.0f);
    } else if (hidden_size <= 4096) {
        warp34::fused_add_gemma_rms_norm_vec8_f16_kernel<1, 16><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (__half*)residual, (const __half*)weight, (__half*)out, (__half*)out_had512,
            (__nv_bfloat16*)tap_dst_bf16, valid_token_mask, hidden_size, eps,
            tap_row_stride, tap_col_offset, 1.0f);
    } else {
        warp34::fused_add_gemma_rms_norm_vec8_f16_kernel<2, 16><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (__half*)residual, (const __half*)weight, (__half*)out, (__half*)out_had512,
            (__nv_bfloat16*)tap_dst_bf16, valid_token_mask, hidden_size, eps,
            tap_row_stride, tap_col_offset, 1.0f);
    }
    return (int)cudaGetLastError();
}

extern "C" int warp34_fused_add_gemma_rms_norm_tap_hadamard1024_f16(
    const warp34_exec* ex,
    const void* x,
    void* residual,
    const void* weight,
    void* out,
    void* out_had1024,
    void* tap_dst_bf16,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int hidden_size,
    float eps,
    int tap_row_stride,
    int tap_col_offset) {
    if (ex == nullptr || x == nullptr || residual == nullptr || weight == nullptr ||
        out_had1024 == nullptr || (hidden_size & 1023) != 0 || hidden_size > 6144 ||
        ((tap_dst_bf16 != nullptr) &&
         (tap_col_offset < 0 || tap_row_stride < tap_col_offset + hidden_size ||
          (((tap_row_stride | tap_col_offset) & 7) != 0))) ||
        ((((uintptr_t)x | (uintptr_t)residual | (uintptr_t)tap_dst_bf16 |
           (uintptr_t)weight | (uintptr_t)out | (uintptr_t)out_had1024) & 15u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || hidden_size <= 0) return 0;
    if (hidden_size <= 2048) {
        warp34::fused_add_gemma_rms_norm_vec8_f16_kernel<1, 8, 1024><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (__half*)residual, (const __half*)weight, (__half*)out, (__half*)out_had1024,
            (__nv_bfloat16*)tap_dst_bf16, valid_token_mask, hidden_size, eps,
            tap_row_stride, tap_col_offset, 1.0f);
    } else if (hidden_size <= 4096) {
        warp34::fused_add_gemma_rms_norm_vec8_f16_kernel<1, 16, 1024><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (__half*)residual, (const __half*)weight, (__half*)out, (__half*)out_had1024,
            (__nv_bfloat16*)tap_dst_bf16, valid_token_mask, hidden_size, eps,
            tap_row_stride, tap_col_offset, 1.0f);
    } else {
        warp34::fused_add_gemma_rms_norm_vec8_f16_kernel<2, 16, 1024><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (__half*)residual, (const __half*)weight, (__half*)out, (__half*)out_had1024,
            (__nv_bfloat16*)tap_dst_bf16, valid_token_mask, hidden_size, eps,
            tap_row_stride, tap_col_offset, 1.0f);
    }
    return (int)cudaGetLastError();
}

extern "C" int warp34_gemma_rms_norm_f16(const warp34_exec* ex, const void* x, const void* weight,
                                      void* out, const uint8_t* valid_token_mask,
                                      int num_tokens, int hidden_size, float eps) {
    if (out == nullptr || weight == nullptr) return (int)cudaErrorInvalidValue;
    return launch_rms_norm_hadamard_f16(
        ex, x, weight, out, nullptr, valid_token_mask, num_tokens, hidden_size, eps, 1.0f);
}

extern "C" int warp34_rms_norm_f16(const warp34_exec* ex, const void* x, const void* weight,
                                void* out, const uint8_t* valid_token_mask,
                                int num_tokens, int hidden_size, float eps) {
    if (out == nullptr || weight == nullptr) return (int)cudaErrorInvalidValue;
    return launch_rms_norm_hadamard_f16(
        ex, x, weight, out, nullptr, valid_token_mask, num_tokens, hidden_size, eps, 0.0f);
}

extern "C" int warp34_rms_norm_weightless_f16(const warp34_exec* ex, const void* x,
                                              void* out, const uint8_t* valid_token_mask,
                                              int num_tokens, int hidden_size, float eps) {
    if (out == nullptr) return (int)cudaErrorInvalidValue;
    return launch_rms_norm_hadamard_f16(
        ex, x, nullptr, out, nullptr, valid_token_mask, num_tokens, hidden_size, eps, 1.0f);
}

static int launch_fused_add_rms_norm_tap_hadamard_f16(
    const warp34_exec* ex,
    const void* x,
    void* residual,
    const void* weight,
    void* out,
    void* out_had64,
    void* tap_dst_bf16,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int hidden_size,
    float eps,
    int tap_row_stride,
    int tap_col_offset,
    float weight_bias) {
    if (ex == nullptr || x == nullptr || residual == nullptr || weight == nullptr ||
        (out == nullptr && out_had64 == nullptr)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || hidden_size <= 0) return 0;
    if (hidden_size > 8192) return (int)cudaErrorInvalidValue;
    if (out_had64 != nullptr && (hidden_size & 63) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (tap_dst_bf16 != nullptr && (tap_col_offset < 0 || tap_row_stride < tap_col_offset + hidden_size)) {
        return (int)cudaErrorInvalidValue;
    }
    const bool vec8_ok =
        ((hidden_size & 7) == 0) &&
        ((tap_dst_bf16 == nullptr) || (((tap_row_stride | tap_col_offset) & 7) == 0)) &&
        ((((uintptr_t)x | (uintptr_t)residual | (uintptr_t)tap_dst_bf16 |
           (uintptr_t)weight | (uintptr_t)out | (uintptr_t)out_had64) & 15u) == 0u);
    if (vec8_ok) {
        if (hidden_size <= 2048) {
            warp34::fused_add_gemma_rms_norm_vec8_f16_kernel<1><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)x, (__half*)residual, (const __half*)weight, (__half*)out, (__half*)out_had64,
                (__nv_bfloat16*)tap_dst_bf16, valid_token_mask, hidden_size, eps,
                tap_row_stride, tap_col_offset, weight_bias);
        } else if (hidden_size <= 4096) {
            warp34::fused_add_gemma_rms_norm_vec8_f16_kernel<1><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)x, (__half*)residual, (const __half*)weight, (__half*)out, (__half*)out_had64,
                (__nv_bfloat16*)tap_dst_bf16, valid_token_mask, hidden_size, eps,
                tap_row_stride, tap_col_offset, weight_bias);
        } else {
            warp34::fused_add_gemma_rms_norm_vec8_f16_kernel<2><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)x, (__half*)residual, (const __half*)weight, (__half*)out, (__half*)out_had64,
                (__nv_bfloat16*)tap_dst_bf16, valid_token_mask, hidden_size, eps,
                tap_row_stride, tap_col_offset, weight_bias);
        }
        return (int)cudaGetLastError();
    }
    if (out_had64 != nullptr || out == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (hidden_size <= 2560) {
        warp34::fused_add_gemma_rms_norm_f16_kernel<10><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (__half*)residual, (const __half*)weight, (__half*)out,
            (__nv_bfloat16*)tap_dst_bf16, valid_token_mask, hidden_size, eps,
            tap_row_stride, tap_col_offset, weight_bias);
    } else if (hidden_size <= 4096) {
        warp34::fused_add_gemma_rms_norm_f16_kernel<16><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (__half*)residual, (const __half*)weight, (__half*)out,
            (__nv_bfloat16*)tap_dst_bf16, valid_token_mask, hidden_size, eps,
            tap_row_stride, tap_col_offset, weight_bias);
    } else if (hidden_size <= 5120) {
        warp34::fused_add_gemma_rms_norm_f16_kernel<20><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (__half*)residual, (const __half*)weight, (__half*)out,
            (__nv_bfloat16*)tap_dst_bf16, valid_token_mask, hidden_size, eps,
            tap_row_stride, tap_col_offset, weight_bias);
    } else if (hidden_size <= 6144) {
        warp34::fused_add_gemma_rms_norm_f16_kernel<24><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (__half*)residual, (const __half*)weight, (__half*)out,
            (__nv_bfloat16*)tap_dst_bf16, valid_token_mask, hidden_size, eps,
            tap_row_stride, tap_col_offset, weight_bias);
    } else {
        warp34::fused_add_gemma_rms_norm_f16_kernel<32><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (__half*)residual, (const __half*)weight, (__half*)out,
            (__nv_bfloat16*)tap_dst_bf16, valid_token_mask, hidden_size, eps,
            tap_row_stride, tap_col_offset, weight_bias);
    }
    return (int)cudaGetLastError();
}

extern "C" int warp34_fused_add_gemma_rms_norm_tap_hadamard_f16(
    const warp34_exec* ex,
    const void* x,
    void* residual,
    const void* weight,
    void* out,
    void* out_had64,
    void* tap_dst_bf16,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int hidden_size,
    float eps,
    int tap_row_stride,
    int tap_col_offset) {
    return launch_fused_add_rms_norm_tap_hadamard_f16(
        ex, x, residual, weight, out, out_had64, tap_dst_bf16, valid_token_mask,
        num_tokens, hidden_size, eps, tap_row_stride, tap_col_offset, 1.0f);
}

extern "C" int warp34_fused_add_gemma_rms_norm_tap_f16(
    const warp34_exec* ex,
    const void* x,
    void* residual,
    const void* weight,
    void* out,
    void* tap_dst_bf16,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int hidden_size,
    float eps,
    int tap_row_stride,
    int tap_col_offset) {
    if (out == nullptr) return (int)cudaErrorInvalidValue;
    return launch_fused_add_rms_norm_tap_hadamard_f16(
        ex, x, residual, weight, out, nullptr, tap_dst_bf16, valid_token_mask,
        num_tokens, hidden_size, eps, tap_row_stride, tap_col_offset, 1.0f);
}

extern "C" int warp34_fused_add_gemma_rms_norm_f16(const warp34_exec* ex, const void* x, void* residual,
                                                const void* weight, void* out,
                                                const uint8_t* valid_token_mask,
                                                int num_tokens, int hidden_size, float eps) {
    return warp34_fused_add_gemma_rms_norm_tap_f16(
        ex, x, residual, weight, out, nullptr, valid_token_mask, num_tokens, hidden_size, eps, 0, 0);
}

extern "C" int warp34_fused_add_rms_norm_f16(const warp34_exec* ex, const void* x, void* residual,
                                          const void* weight, void* out,
                                          const uint8_t* valid_token_mask,
                                          int num_tokens, int hidden_size, float eps) {
    if (out == nullptr) return (int)cudaErrorInvalidValue;
    return launch_fused_add_rms_norm_tap_hadamard_f16(
        ex, x, residual, weight, out, nullptr, nullptr, valid_token_mask,
        num_tokens, hidden_size, eps, 0, 0, 0.0f);
}

extern "C" int warp34_fused_sandwich_add_rms_norm_tap_hadamard_f16(
    const warp34_exec* ex,
    const void* x,
    void* residual,
    const void* post_weight,
    const void* next_weight,
    void* out,
    void* out_had64,
    void* tap_dst_bf16,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int hidden_size,
    float post_eps,
    float next_eps,
    float next_weight_bias,
    int tap_row_stride,
    int tap_col_offset) {
    if (ex == nullptr || x == nullptr || residual == nullptr ||
        post_weight == nullptr || next_weight == nullptr ||
        (out == nullptr && out_had64 == nullptr)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || hidden_size <= 0) return 0;
    if (hidden_size > 8192) return (int)cudaErrorInvalidValue;
    if (out_had64 != nullptr && (hidden_size & 63) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (tap_dst_bf16 != nullptr && (tap_col_offset < 0 || tap_row_stride < tap_col_offset + hidden_size)) {
        return (int)cudaErrorInvalidValue;
    }
    const bool vec8_ok =
        ((hidden_size & 7) == 0) &&
        ((tap_dst_bf16 == nullptr) || (((tap_row_stride | tap_col_offset) & 7) == 0)) &&
        ((((uintptr_t)x | (uintptr_t)residual | (uintptr_t)tap_dst_bf16 |
           (uintptr_t)post_weight | (uintptr_t)next_weight |
           (uintptr_t)out | (uintptr_t)out_had64) & 15u) == 0u);
    if (!vec8_ok) return (int)cudaErrorInvalidValue;
    if (hidden_size <= 2048) {
        warp34::fused_sandwich_add_rms_norm_vec8_f16_kernel<1><<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (__half*)residual, (const __half*)post_weight, (const __half*)next_weight,
            (__half*)out, (__half*)out_had64, (__nv_bfloat16*)tap_dst_bf16, valid_token_mask,
            hidden_size, post_eps, next_eps, next_weight_bias, tap_row_stride, tap_col_offset);
    } else if (hidden_size <= 4096) {
        warp34::fused_sandwich_add_rms_norm_vec8_f16_kernel<1><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (__half*)residual, (const __half*)post_weight, (const __half*)next_weight,
            (__half*)out, (__half*)out_had64, (__nv_bfloat16*)tap_dst_bf16, valid_token_mask,
            hidden_size, post_eps, next_eps, next_weight_bias, tap_row_stride, tap_col_offset);
    } else {
        warp34::fused_sandwich_add_rms_norm_vec8_f16_kernel<2><<<num_tokens, 512, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (__half*)residual, (const __half*)post_weight, (const __half*)next_weight,
            (__half*)out, (__half*)out_had64, (__nv_bfloat16*)tap_dst_bf16, valid_token_mask,
            hidden_size, post_eps, next_eps, next_weight_bias, tap_row_stride, tap_col_offset);
    }
    return (int)cudaGetLastError();
}

extern "C" int warp34_rms_norm_gated_silu_strided_f16(
    const warp34_exec* ex,
    const void* x,
    const void* z,
    const void* weight,
    void* out,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int num_v_heads,
    int head_dim,
    int z_token_stride,
    float eps) {
    if (ex == nullptr || x == nullptr || z == nullptr || weight == nullptr || out == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int total_rows = num_tokens * num_v_heads;
    if (total_rows <= 0 || head_dim <= 0) return 0;
    if (z_token_stride < num_v_heads * head_dim) return (int)cudaErrorInvalidValue;
    if (head_dim == 128 && ((uintptr_t)x & 7) == 0 && ((uintptr_t)z & 7) == 0 &&
        ((uintptr_t)weight & 7) == 0 && ((uintptr_t)out & 7) == 0 && (z_token_stride % 4) == 0) {
        constexpr int threads_per_block = 256;
        constexpr int rows_per_block = threads_per_block / 32;
        const int blocks = (total_rows + rows_per_block - 1) / rows_per_block;
        warp34::rms_norm_gated_d128_warp_f16_kernel<false><<<blocks, threads_per_block, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)z, (const __half*)weight, (__half*)out,
            valid_token_mask, total_rows, num_v_heads, z_token_stride, eps);
    } else {
        warp34::rms_norm_gated_f16_kernel<false><<<total_rows, 128, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)z, (const __half*)weight, (__half*)out,
            valid_token_mask, num_v_heads, head_dim, z_token_stride, eps);
    }
    return (int)cudaGetLastError();
}

extern "C" int warp34_rms_norm_gated_sigmoid_strided_f16(
    const warp34_exec* ex,
    const void* x,
    const void* z,
    const void* weight,
    void* out,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int num_v_heads,
    int head_dim,
    int z_token_stride,
    float eps) {
    if (ex == nullptr || x == nullptr || z == nullptr || weight == nullptr || out == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int total_rows = num_tokens * num_v_heads;
    if (total_rows <= 0 || head_dim <= 0) return 0;
    if (z_token_stride < num_v_heads * head_dim) return (int)cudaErrorInvalidValue;
    if (head_dim == 128 && ((uintptr_t)x & 7) == 0 && ((uintptr_t)z & 7) == 0 &&
        ((uintptr_t)weight & 7) == 0 && ((uintptr_t)out & 7) == 0 && (z_token_stride % 4) == 0) {
        constexpr int threads_per_block = 256;
        constexpr int rows_per_block = threads_per_block / 32;
        const int blocks = (total_rows + rows_per_block - 1) / rows_per_block;
        warp34::rms_norm_gated_d128_warp_f16_kernel<true><<<blocks, threads_per_block, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)z, (const __half*)weight, (__half*)out,
            valid_token_mask, total_rows, num_v_heads, z_token_stride, eps);
    } else {
        warp34::rms_norm_gated_f16_kernel<true><<<total_rows, 128, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)x, (const __half*)z, (const __half*)weight, (__half*)out,
            valid_token_mask, num_v_heads, head_dim, z_token_stride, eps);
    }
    return (int)cudaGetLastError();
}

extern "C" int warp34_rms_norm_gated_silu_strided_hadamard_f16(
    const warp34_exec* ex,
    const void* x,
    const void* z,
    const void* weight,
    void* out,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int num_v_heads,
    int head_dim,
    int z_token_stride,
    float eps) {
    if (ex == nullptr || x == nullptr || z == nullptr || weight == nullptr || out == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int total_rows = num_tokens * num_v_heads;
    if (total_rows <= 0 || head_dim <= 0) return 0;
    if (head_dim != 128 || z_token_stride < num_v_heads * head_dim ||
        ((uintptr_t)x & 7) != 0 || ((uintptr_t)z & 7) != 0 ||
        ((uintptr_t)weight & 7) != 0 || ((uintptr_t)out & 7) != 0 ||
        (z_token_stride % 4) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    constexpr int threads_per_block = 256;
    constexpr int rows_per_block = threads_per_block / 32;
    const int blocks = (total_rows + rows_per_block - 1) / rows_per_block;
    warp34::rms_norm_gated_d128_warp_f16_kernel<false, true><<<blocks, threads_per_block, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)x, (const __half*)z, (const __half*)weight, (__half*)out,
        valid_token_mask, total_rows, num_v_heads, z_token_stride, eps);
    return (int)cudaGetLastError();
}

extern "C" int warp34_rms_norm_gated_sigmoid_strided_hadamard_f16(
    const warp34_exec* ex,
    const void* x,
    const void* z,
    const void* weight,
    void* out,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int num_v_heads,
    int head_dim,
    int z_token_stride,
    float eps) {
    if (ex == nullptr || x == nullptr || z == nullptr || weight == nullptr || out == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int total_rows = num_tokens * num_v_heads;
    if (total_rows <= 0 || head_dim <= 0) return 0;
    if (head_dim != 128 || z_token_stride < num_v_heads * head_dim ||
        ((uintptr_t)x & 7) != 0 || ((uintptr_t)z & 7) != 0 ||
        ((uintptr_t)weight & 7) != 0 || ((uintptr_t)out & 7) != 0 ||
        (z_token_stride % 4) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    constexpr int threads_per_block = 256;
    constexpr int rows_per_block = threads_per_block / 32;
    const int blocks = (total_rows + rows_per_block - 1) / rows_per_block;
    warp34::rms_norm_gated_d128_warp_f16_kernel<true, true><<<blocks, threads_per_block, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)x, (const __half*)z, (const __half*)weight, (__half*)out,
        valid_token_mask, total_rows, num_v_heads, z_token_stride, eps);
    return (int)cudaGetLastError();
}

extern "C" int warp34_rms_norm_gated_silu_f16(const warp34_exec* ex, const void* x, const void* z,
                                           const void* weight, void* out,
                                           const uint8_t* valid_token_mask,
                                           int num_tokens, int num_v_heads, int head_dim, float eps) {
    return warp34_rms_norm_gated_silu_strided_f16(
        ex, x, z, weight, out, valid_token_mask, num_tokens, num_v_heads, head_dim,
        num_v_heads * head_dim, eps);
}

extern "C" int warp34_fused_qk_rmsnorm_rope_gate_strided_yarn_f16(
    const warp34_exec* ex,
    const void* q_gate_in,
    const void* k_in,
    const void* q_norm_w,
    const void* k_norm_w,
    const int32_t* positions,
    const uint8_t* valid_token_mask,
    void* q_out,
    void* k_out,
    void* gate_out,
    int num_tokens,
    int pos_plane_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int mrope_s0,
    int mrope_s1,
    int mrope_s2,
    int q_gate_row_stride,
    int k_row_stride,
    float rope_theta,
    float rms_eps,
    float yarn_factor,
    float yarn_low,
    float yarn_inv_span,
    float yarn_mscale) {
    if (ex == nullptr || q_gate_in == nullptr || k_in == nullptr || q_norm_w == nullptr ||
        k_norm_w == nullptr || positions == nullptr || q_out == nullptr ||
        k_out == nullptr || gate_out == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0) return 0;
    if (q_gate_row_stride < num_q_heads * 2 * head_dim || k_row_stride < num_kv_heads * head_dim) {
        return (int)cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)num_tokens, (unsigned)(num_q_heads + num_kv_heads));
    size_t smem = (32 + (size_t)head_dim) * sizeof(float);
    warp34::fused_qk_rmsnorm_rope_gate_f16_kernel<<<grid, 128, smem, (cudaStream_t)ex->stream>>>(
        (const __half*)q_gate_in, (const __half*)k_in,
        (const __half*)q_norm_w, (const __half*)k_norm_w,
        positions, valid_token_mask,
        (__half*)q_out, (__half*)k_out, (__half*)gate_out,
        pos_plane_stride, num_q_heads, num_kv_heads,
        head_dim, rotary_dim, mrope_s0, mrope_s1, mrope_s2,
        q_gate_row_stride, k_row_stride,
        rope_theta, rms_eps, 1.0f,
        yarn_factor, yarn_low, yarn_inv_span, yarn_mscale);
    return (int)cudaGetLastError();
}

extern "C" int warp34_fused_qk_rmsnorm_rope_gate_strided_f16(
    const warp34_exec* ex,
    const void* q_gate_in,
    const void* k_in,
    const void* q_norm_w,
    const void* k_norm_w,
    const int32_t* positions,
    const uint8_t* valid_token_mask,
    void* q_out,
    void* k_out,
    void* gate_out,
    int num_tokens,
    int pos_plane_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int mrope_s0,
    int mrope_s1,
    int mrope_s2,
    int q_gate_row_stride,
    int k_row_stride,
    float rope_theta,
    float rms_eps) {
    return warp34_fused_qk_rmsnorm_rope_gate_strided_yarn_f16(
        ex, q_gate_in, k_in, q_norm_w, k_norm_w, positions, valid_token_mask,
        q_out, k_out, gate_out, num_tokens, pos_plane_stride, num_q_heads, num_kv_heads,
        head_dim, rotary_dim, mrope_s0, mrope_s1, mrope_s2,
        q_gate_row_stride, k_row_stride, rope_theta, rms_eps,
        1.0f, 0.0f, 0.0f, 1.0f);
}

extern "C" int warp34_fused_qk_rmsnorm_rope_gate_f16(
    const warp34_exec* ex,
    const void* q_gate_in,
    const void* k_in,
    const void* q_norm_w,
    const void* k_norm_w,
    const int32_t* positions,
    const uint8_t* valid_token_mask,
    void* q_out,
    void* k_out,
    void* gate_out,
    int num_tokens,
    int pos_plane_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int mrope_s0,
    int mrope_s1,
    int mrope_s2,
    float rope_theta,
    float rms_eps) {
    return warp34_fused_qk_rmsnorm_rope_gate_strided_f16(
        ex, q_gate_in, k_in, q_norm_w, k_norm_w, positions, valid_token_mask,
        q_out, k_out, gate_out, num_tokens, pos_plane_stride, num_q_heads, num_kv_heads,
        head_dim, rotary_dim, mrope_s0, mrope_s1, mrope_s2,
        num_q_heads * 2 * head_dim, num_kv_heads * head_dim,
        rope_theta, rms_eps);
}

extern "C" int warp34_fused_qk_rmsnorm_rope_f16(
    const warp34_exec* ex,
    const void* q_in,
    const void* k_in,
    const void* q_norm_w,
    const void* k_norm_w,
    const int32_t* positions,
    const uint8_t* valid_token_mask,
    void* q_out,
    void* k_out,
    int num_tokens,
    int pos_plane_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int mrope_s0,
    int mrope_s1,
    int mrope_s2,
    float rope_theta,
    float rms_eps,
    float weight_bias) {
    if (ex == nullptr || q_in == nullptr || k_in == nullptr || q_norm_w == nullptr ||
        k_norm_w == nullptr || positions == nullptr || q_out == nullptr || k_out == nullptr ||
        num_tokens < 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens == 0) return 0;
    if (num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || rotary_dim <= 0 ||
        rotary_dim > head_dim) {
        return (int)cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)num_tokens, (unsigned)(num_q_heads + num_kv_heads));
    size_t smem = (32 + (size_t)head_dim) * sizeof(float);
    warp34::fused_qk_rmsnorm_rope_gate_f16_kernel<<<grid, 128, smem, (cudaStream_t)ex->stream>>>(
        (const __half*)q_in, (const __half*)k_in,
        (const __half*)q_norm_w, (const __half*)k_norm_w,
        positions, valid_token_mask,
        (__half*)q_out, (__half*)k_out, nullptr,
        pos_plane_stride, num_q_heads, num_kv_heads,
        head_dim, rotary_dim, mrope_s0, mrope_s1, mrope_s2,
        num_q_heads * head_dim, num_kv_heads * head_dim,
        rope_theta, rms_eps, weight_bias,
        1.0f, 0.0f, 0.0f, 1.0f);
    return (int)cudaGetLastError();
}

extern "C" int warp34_silu_and_mul_f16(const warp34_exec* ex, const void* gate_up, void* out,
                                    const uint8_t* valid_token_mask,
                                    int num_tokens, int intermediate_size) {
    if (ex == nullptr || gate_up == nullptr || out == nullptr) return (int)cudaErrorInvalidValue;
    if (num_tokens <= 0 || intermediate_size <= 0) return 0;
    const bool vec8 = ((intermediate_size & 7) == 0) &&
                      ((((uintptr_t)gate_up | (uintptr_t)out) & 15u) == 0u);
    const unsigned blk = vec8 ? 128u : 256u;
    const unsigned cols = vec8 ? (unsigned)(intermediate_size >> 3) : (unsigned)intermediate_size;
    const unsigned col_blocks = (cols + blk - 1u) / blk;
    if (col_blocks > 65535u) return (int)cudaErrorInvalidValue;
    dim3 grid((unsigned)num_tokens, col_blocks);
    warp34::silu_and_mul_f16_kernel<<<grid, blk, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)gate_up, (__half*)out, valid_token_mask, intermediate_size);
    return (int)cudaGetLastError();
}

extern "C" int warp34_silu_and_mul_hadamard_f16(const warp34_exec* ex, const void* gate_up, void* out,
                                             const uint8_t* valid_token_mask,
                                             int num_tokens, int intermediate_size) {
    if (ex == nullptr || gate_up == nullptr || out == nullptr || (intermediate_size & 63) != 0 ||
        ((((uintptr_t)gate_up | (uintptr_t)out) & 1u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || intermediate_size <= 0) return 0;
    const unsigned blk = 128u;
    const unsigned cols = (unsigned)(intermediate_size >> 3);
    const unsigned col_blocks = (cols + blk - 1u) / blk;
    if (col_blocks > 65535u) return (int)cudaErrorInvalidValue;
    dim3 grid((unsigned)num_tokens, col_blocks);
    warp34::silu_and_mul_hadamard_f16_kernel<<<grid, blk, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)gate_up, (__half*)out, valid_token_mask, intermediate_size);
    return (int)cudaGetLastError();
}

extern "C" int warp34_silu_and_mul_hadamard512_f16(const warp34_exec* ex, const void* gate_up, void* out,
                                                const uint8_t* valid_token_mask,
                                                int num_tokens, int intermediate_size) {
    if (ex == nullptr || gate_up == nullptr || out == nullptr || (intermediate_size & 511) != 0 ||
        ((((uintptr_t)gate_up | (uintptr_t)out) & 1u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || intermediate_size <= 0) return 0;
    const unsigned blk = 128u;
    const unsigned cols = (unsigned)(intermediate_size >> 3);
    const unsigned col_blocks = (cols + blk - 1u) / blk;
    if (col_blocks > 65535u) return (int)cudaErrorInvalidValue;
    dim3 grid((unsigned)num_tokens, col_blocks);
    warp34::silu_and_mul_hadamard512_f16_kernel<512><<<grid, blk, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)gate_up, (__half*)out, valid_token_mask, intermediate_size);
    return (int)cudaGetLastError();
}

extern "C" int warp34_silu_and_mul_hadamard1024_f16(const warp34_exec* ex, const void* gate_up, void* out,
                                                 const uint8_t* valid_token_mask,
                                                 int num_tokens, int intermediate_size) {
    if (ex == nullptr || gate_up == nullptr || out == nullptr || (intermediate_size & 1023) != 0 ||
        ((((uintptr_t)gate_up | (uintptr_t)out) & 1u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || intermediate_size <= 0) return 0;
    const unsigned blk = 128u;
    const unsigned cols = (unsigned)(intermediate_size >> 3);
    const unsigned col_blocks = (cols + blk - 1u) / blk;
    if (col_blocks > 65535u) return (int)cudaErrorInvalidValue;
    dim3 grid((unsigned)num_tokens, col_blocks);
    warp34::silu_and_mul_hadamard512_f16_kernel<1024><<<grid, blk, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)gate_up, (__half*)out, valid_token_mask, intermediate_size);
    return (int)cudaGetLastError();
}

extern "C" int warp34_silu_and_mul_split_f16(const warp34_exec* ex, const void* gate, const void* up,
                                          void* out, const uint8_t* valid_token_mask,
                                          int num_tokens, int intermediate_size) {
    if (ex == nullptr || gate == nullptr || up == nullptr || out == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || intermediate_size <= 0) return 0;
    const unsigned col_blocks = (unsigned)((intermediate_size + 255) / 256);
    if (col_blocks > 65535u) return (int)cudaErrorInvalidValue;
    dim3 grid((unsigned)num_tokens, col_blocks);
    warp34::silu_and_mul_split_f16_kernel<<<grid, 256, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)gate, (const __half*)up, (__half*)out,
        valid_token_mask, intermediate_size);
    return (int)cudaGetLastError();
}

extern "C" int warp34_apply_attn_output_gate_f16(const warp34_exec* ex, const void* attn_out,
                                              const void* gate, void* out,
                                              const uint8_t* valid_token_mask,
                                              int num_tokens, int total_dim) {
    if (ex == nullptr || attn_out == nullptr || gate == nullptr || out == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || total_dim <= 0) return 0;
    const unsigned col_blocks = (unsigned)((total_dim + 255) / 256);
    if (col_blocks > 65535u) return (int)cudaErrorInvalidValue;
    dim3 grid((unsigned)num_tokens, col_blocks);
    warp34::apply_attn_output_gate_f16_kernel<<<grid, 256, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)attn_out, (const __half*)gate, (__half*)out,
        valid_token_mask, total_dim);
    return (int)cudaGetLastError();
}

namespace warp34 {

__global__ void split_cols_2_f16_kernel(
    const __half* __restrict__ src,
    __half* __restrict__ dst0,
    __half* __restrict__ dst1,
    int dim0,
    int dim1) {
    const int tok = blockIdx.x;
    const int total = dim0 + dim1;
    const __half* row = src + (size_t)tok * total;
    __half* r0 = dst0 + (size_t)tok * dim0;
    __half* r1 = dst1 + (size_t)tok * dim1;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        if (i < dim0) {
            r0[i] = row[i];
        } else {
            r1[i - dim0] = row[i];
        }
    }
}

__global__ void split_cols_3_f16_kernel(
    const __half* __restrict__ src,
    __half* __restrict__ dst0,
    __half* __restrict__ dst1,
    __half* __restrict__ dst2,
    int dim0,
    int dim1,
    int dim2) {
    const int tok = blockIdx.x;
    const int total = dim0 + dim1 + dim2;
    const __half* row = src + (size_t)tok * total;
    __half* r0 = dst0 + (size_t)tok * dim0;
    __half* r1 = dst1 + (size_t)tok * dim1;
    __half* r2 = dst2 + (size_t)tok * dim2;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        if (i < dim0) {
            r0[i] = row[i];
        } else if (i < dim0 + dim1) {
            r1[i - dim0] = row[i];
        } else {
            r2[i - dim0 - dim1] = row[i];
        }
    }
}

}  // namespace warp34

extern "C" int warp34_split_cols_2_f16(const warp34_exec* ex, const void* src, void* dst0, void* dst1,
                                    int num_tokens, int dim0, int dim1) {
    if (num_tokens <= 0) return 0;
    warp34::split_cols_2_f16_kernel<<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)src, (__half*)dst0, (__half*)dst1, dim0, dim1);
    return (int)cudaGetLastError();
}

extern "C" int warp34_split_cols_3_f16(const warp34_exec* ex, const void* src, void* dst0, void* dst1, void* dst2,
                                    int num_tokens, int dim0, int dim1, int dim2) {
    if (num_tokens <= 0) return 0;
    warp34::split_cols_3_f16_kernel<<<num_tokens, 256, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)src, (__half*)dst0, (__half*)dst1, (__half*)dst2, dim0, dim1, dim2);
    return (int)cudaGetLastError();
}

namespace warp34 {

// Batch-size-invariant FP16 GEMM for small-N projections (e.g. GDN in_proj_ba, size_n <= 256):
// out[m, size_n] = x[m, size_k] * w[size_n, size_k]^T.
// One 256-thread (8-warp) CTA computes one output column `n` across up to `MAX_ROWS` rows
// (`1` for `m == 1`, `4` for `m >= 2` so `m = 8` launches 192 CTAs fitting in a single wave
// across 84 SMs at 52 regs/thread), preserving an identical 256-thread -> 8-warp FP32 reduction
// tree for every `m >= 1` (0-ULP M-invariant).
__device__ __forceinline__ void reduce_store_rows4_f16(
    const float acc[4],
    float s_warp[4][8],
    __half* __restrict__ out,
    int m_base,
    int n,
    int rows,
    int size_n) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;

    float w2[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const float send = (lane & 16) ? acc[i] : acc[i + 2];
        const float keep = (lane & 16) ? acc[i + 2] : acc[i];
        w2[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
    const float send8 = (lane & 8) ? w2[0] : w2[1];
    const float keep8 = (lane & 8) ? w2[1] : w2[0];
    float w1 = keep8 + __shfl_xor_sync(0xffffffffu, send8, 8);
    w1 += __shfl_xor_sync(0xffffffffu, w1, 4);
    w1 += __shfl_xor_sync(0xffffffffu, w1, 2);
    w1 += __shfl_xor_sync(0xffffffffu, w1, 1);

    if ((lane & 7) == 0) {
        s_warp[lane >> 3][wid] = w1;
    }
    __syncthreads();

    if (wid == 0) {
        const int r = lane >> 3;
        const int sub = lane & 7;
        float sum = s_warp[r][sub];
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        if (sub == 0 && r < rows) {
            out[(size_t)(m_base + r) * size_n + n] = __float2half(sum);
        }
    }
}

template <int MAX_ROWS, int K_UNROLL>
__global__ void small_n_gemm_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int m,
    int size_n,
    int size_k) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = (int)blockIdx.x;
    const int m_base = (int)blockIdx.y * MAX_ROWS;
    if (n >= size_n || m_base >= m) return;

    const int rows = (m - m_base < MAX_ROWS) ? (m - m_base) : MAX_ROWS;
    const __half* w_row = w + (size_t)n * size_k;

    float acc[MAX_ROWS];
#pragma unroll
    for (int r = 0; r < MAX_ROWS; r++) {
        acc[r] = 0.0f;
    }

    if (rows == MAX_ROWS) {
#pragma unroll K_UNROLL
        for (int k = (int)threadIdx.x * 8; k < size_k; k += 2048) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
            const __half* wh = reinterpret_cast<const __half*>(&wv);
            float wf[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                wf[j] = __half2float(wh[j]);
            }
#pragma unroll
            for (int r = 0; r < MAX_ROWS; r++) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x + (size_t)(m_base + r) * size_k + k);
                const __half* xh = reinterpret_cast<const __half*>(&xv);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    acc[r] = fmaf(__half2float(xh[j]), wf[j], acc[r]);
                }
            }
        }
    } else {
#pragma unroll K_UNROLL
        for (int k = (int)threadIdx.x * 8; k < size_k; k += 2048) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
            const __half* wh = reinterpret_cast<const __half*>(&wv);
            float wf[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                wf[j] = __half2float(wh[j]);
            }
#pragma unroll
            for (int r = 0; r < MAX_ROWS; r++) {
                if (r < rows) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(
                        x + (size_t)(m_base + r) * size_k + k);
                    const __half* xh = reinterpret_cast<const __half*>(&xv);
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        acc[r] = fmaf(__half2float(xh[j]), wf[j], acc[r]);
                    }
                }
            }
        }
    }

    __shared__ float s_warp[MAX_ROWS][8];
    if constexpr (MAX_ROWS == 4) {
        reduce_store_rows4_f16(acc, s_warp, out, m_base, n, rows, size_n);
    } else {
        float sum = acc[0];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) {
            s_warp[0][wid] = sum;
        }
        __syncthreads();
        if (wid == 0) {
            float total = (lane < 8) ? s_warp[0][lane] : 0.0f;
            total += __shfl_xor_sync(0xffffffffu, total, 4);
            total += __shfl_xor_sync(0xffffffffu, total, 2);
            total += __shfl_xor_sync(0xffffffffu, total, 1);
            if (lane == 0) {
                out[(size_t)m_base * size_n + n] = __float2half(total);
            }
        }
    }
}

template <int MAX_ROWS, int K_UNROLL>
__global__ void small_n_gemm_dual_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w0,
    __half* __restrict__ out0,
    int size_n0,
    const __half* __restrict__ w1,
    __half* __restrict__ out1,
    int size_n1,
    int m,
    int size_k) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m_base = (int)blockIdx.y * MAX_ROWS;
    if (m_base >= m) return;

    const bool second = ((int)blockIdx.x >= size_n0);
    const int n = second ? ((int)blockIdx.x - size_n0) : (int)blockIdx.x;
    const int size_n = second ? size_n1 : size_n0;
    if (n >= size_n) return;

    const __half* w_row = (second ? w1 : w0) + (size_t)n * size_k;
    __half* out = second ? out1 : out0;
    const int rows = (m - m_base < MAX_ROWS) ? (m - m_base) : MAX_ROWS;

    float acc[MAX_ROWS];
#pragma unroll
    for (int r = 0; r < MAX_ROWS; r++) {
        acc[r] = 0.0f;
    }

    if (rows == MAX_ROWS) {
#pragma unroll K_UNROLL
        for (int k = (int)threadIdx.x * 8; k < size_k; k += 2048) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
            const __half* wh = reinterpret_cast<const __half*>(&wv);
            float wf[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                wf[j] = __half2float(wh[j]);
            }
#pragma unroll
            for (int r = 0; r < MAX_ROWS; r++) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x + (size_t)(m_base + r) * size_k + k);
                const __half* xh = reinterpret_cast<const __half*>(&xv);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    acc[r] = fmaf(__half2float(xh[j]), wf[j], acc[r]);
                }
            }
        }
    } else {
#pragma unroll K_UNROLL
        for (int k = (int)threadIdx.x * 8; k < size_k; k += 2048) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k);
            const __half* wh = reinterpret_cast<const __half*>(&wv);
            float wf[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                wf[j] = __half2float(wh[j]);
            }
#pragma unroll
            for (int r = 0; r < MAX_ROWS; r++) {
                if (r < rows) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(
                        x + (size_t)(m_base + r) * size_k + k);
                    const __half* xh = reinterpret_cast<const __half*>(&xv);
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        acc[r] = fmaf(__half2float(xh[j]), wf[j], acc[r]);
                    }
                }
            }
        }
    }

    __shared__ float s_warp[MAX_ROWS][8];
    if constexpr (MAX_ROWS == 4) {
        reduce_store_rows4_f16(acc, s_warp, out, m_base, n, rows, size_n);
    } else {
        float sum = acc[0];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) {
            s_warp[0][wid] = sum;
        }
        __syncthreads();
        if (wid == 0) {
            float total = (lane < 8) ? s_warp[0][lane] : 0.0f;
            total += __shfl_xor_sync(0xffffffffu, total, 4);
            total += __shfl_xor_sync(0xffffffffu, total, 2);
            total += __shfl_xor_sync(0xffffffffu, total, 1);
            if (lane == 0) {
                out[(size_t)m_base * size_n + n] = __float2half(total);
            }
        }
    }
}

__device__ __forceinline__ void reduce_store_tile_4x4_f16(
    const float acc[4][4],
    float s_warp[16][8],
    __half* __restrict__ out,
    int m_base,
    int n_base,
    int rows,
    int cols,
    int size_n) {
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;

    float v[16];
#pragma unroll
    for (int r = 0; r < 4; r++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            v[r * 4 + c] = acc[r][c];
        }
    }

    float w8[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const float send = (lane & 16) ? v[i] : v[i + 8];
        const float keep = (lane & 16) ? v[i + 8] : v[i];
        w8[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }

    float w4[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float send = (lane & 8) ? w8[i] : w8[i + 4];
        const float keep = (lane & 8) ? w8[i + 4] : w8[i];
        w4[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }

    float w2[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const float send = (lane & 4) ? w4[i] : w4[i + 2];
        const float keep = (lane & 4) ? w4[i + 2] : w4[i];
        w2[i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    }

    const float send2 = (lane & 2) ? w2[0] : w2[1];
    const float keep2 = (lane & 2) ? w2[1] : w2[0];
    const float w1 = keep2 + __shfl_xor_sync(0xffffffffu, send2, 2);
    const float warp_sum = w1 + __shfl_xor_sync(0xffffffffu, w1, 1);

    if ((lane & 1) == 0) {
        s_warp[lane >> 1][wid] = warp_sum;
    }
    __syncthreads();

    if (threadIdx.x < 128) {
        const int p = (int)threadIdx.x >> 3;
        const int sub = (int)threadIdx.x & 7;
        const int r = p >> 2;
        const int c = p & 3;
        float sum = s_warp[p][sub];
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        if (sub == 0 && r < rows && c < cols) {
            out[(size_t)(m_base + r) * size_n + (n_base + c)] = __float2half(sum);
        }
    }
}

// 4x4 2D-tiled 256-thread GEMM for `m > 16`: each CTA computes up to 4 rows x 4 columns,
// cutting `x` L2 reads by 4x (`8` `uint4` loads per 128 FMAs instead of 17) while preserving
// the exact same 256-thread -> 8-warp FP32 reduction tree per `(row, col)` as `m == 1`.
__global__ void small_n_gemm_4x4_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int m,
    int size_n,
    int size_k) {
    const int n_base = (int)blockIdx.x * 4;
    const int m_base = (int)blockIdx.y * 4;
    if (n_base >= size_n || m_base >= m) return;

    const int rows = (m - m_base < 4) ? (m - m_base) : 4;
    const int cols = (size_n - n_base < 4) ? (size_n - n_base) : 4;

    float acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            acc[r][c] = 0.0f;
        }
    }

    if (rows == 4 && cols == 4) {
#pragma unroll 1
        for (int k = (int)threadIdx.x * 8; k < size_k; k += 2048) {
            uint4 xv[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                xv[r] = *reinterpret_cast<const uint4*>(
                    x + (size_t)(m_base + r) * size_k + k);
            }
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint4 wv = *reinterpret_cast<const uint4*>(
                    w + (size_t)(n_base + c) * size_k + k);
                const __half* wh = reinterpret_cast<const __half*>(&wv);
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const __half* xh = reinterpret_cast<const __half*>(&xv[r]);
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        acc[r][c] = fmaf(__half2float(xh[j]), __half2float(wh[j]), acc[r][c]);
                    }
                }
            }
        }
    } else if (rows == 1 && cols == 4) {
#pragma unroll 1
        for (int k = (int)threadIdx.x * 8; k < size_k; k += 2048) {
            const uint4 xv0 = *reinterpret_cast<const uint4*>(
                x + (size_t)m_base * size_k + k);
            const __half* xh = reinterpret_cast<const __half*>(&xv0);
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint4 wv = *reinterpret_cast<const uint4*>(
                    w + (size_t)(n_base + c) * size_k + k);
                const __half* wh = reinterpret_cast<const __half*>(&wv);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    acc[0][c] = fmaf(__half2float(xh[j]), __half2float(wh[j]), acc[0][c]);
                }
            }
        }
    } else {
#pragma unroll 1
        for (int k = (int)threadIdx.x * 8; k < size_k; k += 2048) {
            uint4 xv[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                if (r < rows) {
                    xv[r] = *reinterpret_cast<const uint4*>(
                        x + (size_t)(m_base + r) * size_k + k);
                }
            }
#pragma unroll
            for (int c = 0; c < 4; c++) {
                if (c < cols) {
                    const uint4 wv = *reinterpret_cast<const uint4*>(
                        w + (size_t)(n_base + c) * size_k + k);
                    const __half* wh = reinterpret_cast<const __half*>(&wv);
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        if (r < rows) {
                            const __half* xh = reinterpret_cast<const __half*>(&xv[r]);
#pragma unroll
                            for (int j = 0; j < 8; j++) {
                                acc[r][c] =
                                    fmaf(__half2float(xh[j]), __half2float(wh[j]), acc[r][c]);
                            }
                        }
                    }
                }
            }
        }
    }

    __shared__ float s_warp[16][8];
    reduce_store_tile_4x4_f16(acc, s_warp, out, m_base, n_base, rows, cols, size_n);
}

__global__ void small_n_gemm_dual_4x4_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w0,
    __half* __restrict__ out0,
    int size_n0,
    int tiles_n0,
    const __half* __restrict__ w1,
    __half* __restrict__ out1,
    int size_n1,
    int m,
    int size_k) {
    const int m_base = (int)blockIdx.y * 4;
    if (m_base >= m) return;

    const bool second = ((int)blockIdx.x >= tiles_n0);
    const int tile_x = second ? ((int)blockIdx.x - tiles_n0) : (int)blockIdx.x;
    const int n_base = tile_x * 4;
    const int size_n = second ? size_n1 : size_n0;
    if (n_base >= size_n) return;

    const __half* w = second ? w1 : w0;
    __half* out = second ? out1 : out0;
    const int rows = (m - m_base < 4) ? (m - m_base) : 4;
    const int cols = (size_n - n_base < 4) ? (size_n - n_base) : 4;

    float acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            acc[r][c] = 0.0f;
        }
    }

    if (rows == 4 && cols == 4) {
#pragma unroll 1
        for (int k = (int)threadIdx.x * 8; k < size_k; k += 2048) {
            uint4 xv[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                xv[r] = *reinterpret_cast<const uint4*>(
                    x + (size_t)(m_base + r) * size_k + k);
            }
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint4 wv = *reinterpret_cast<const uint4*>(
                    w + (size_t)(n_base + c) * size_k + k);
                const __half* wh = reinterpret_cast<const __half*>(&wv);
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const __half* xh = reinterpret_cast<const __half*>(&xv[r]);
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        acc[r][c] = fmaf(__half2float(xh[j]), __half2float(wh[j]), acc[r][c]);
                    }
                }
            }
        }
    } else if (rows == 1 && cols == 4) {
#pragma unroll 1
        for (int k = (int)threadIdx.x * 8; k < size_k; k += 2048) {
            const uint4 xv0 = *reinterpret_cast<const uint4*>(
                x + (size_t)m_base * size_k + k);
            const __half* xh = reinterpret_cast<const __half*>(&xv0);
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const uint4 wv = *reinterpret_cast<const uint4*>(
                    w + (size_t)(n_base + c) * size_k + k);
                const __half* wh = reinterpret_cast<const __half*>(&wv);
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    acc[0][c] = fmaf(__half2float(xh[j]), __half2float(wh[j]), acc[0][c]);
                }
            }
        }
    } else {
#pragma unroll 1
        for (int k = (int)threadIdx.x * 8; k < size_k; k += 2048) {
            uint4 xv[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                if (r < rows) {
                    xv[r] = *reinterpret_cast<const uint4*>(
                        x + (size_t)(m_base + r) * size_k + k);
                }
            }
#pragma unroll
            for (int c = 0; c < 4; c++) {
                if (c < cols) {
                    const uint4 wv = *reinterpret_cast<const uint4*>(
                        w + (size_t)(n_base + c) * size_k + k);
                    const __half* wh = reinterpret_cast<const __half*>(&wv);
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        if (r < rows) {
                            const __half* xh = reinterpret_cast<const __half*>(&xv[r]);
#pragma unroll
                            for (int j = 0; j < 8; j++) {
                                acc[r][c] =
                                    fmaf(__half2float(xh[j]), __half2float(wh[j]), acc[r][c]);
                            }
                        }
                    }
                }
            }
        }
    }

    __shared__ float s_warp[16][8];
    reduce_store_tile_4x4_f16(acc, s_warp, out, m_base, n_base, rows, cols, size_n);
}

// 8-row x 4-col tile variant for speculative verify (`m = 5..8` in a single CTA along Y),
// halving HBM weight reads vs `small_n_gemm_dual_4x4_f16_kernel` (`gridY = 1` instead of `2`).
__global__ void small_n_gemm_dual_8x4_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w0,
    __half* __restrict__ out0,
    int size_n0,
    int tiles_n0,
    const __half* __restrict__ w1,
    __half* __restrict__ out1,
    int size_n1,
    int m,
    int size_k) {
    const int m_base = (int)blockIdx.y * 8;
    if (m_base >= m) return;

    const bool second = ((int)blockIdx.x >= tiles_n0);
    const int tile_x = second ? ((int)blockIdx.x - tiles_n0) : (int)blockIdx.x;
    const int n_base = tile_x * 4;
    const int size_n = second ? size_n1 : size_n0;
    if (n_base >= size_n) return;

    const __half* w = second ? w1 : w0;
    __half* out = second ? out1 : out0;
    const int rows = (m - m_base < 8) ? (m - m_base) : 8;
    const int cols = (size_n - n_base < 4) ? (size_n - n_base) : 4;

    float acc_lo[4][4];
    float acc_hi[4][4];
#pragma unroll
    for (int r = 0; r < 4; r++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            acc_lo[r][c] = 0.0f;
            acc_hi[r][c] = 0.0f;
        }
    }

    if (rows == 8 && cols == 4) {
#pragma unroll 1
        for (int k = (int)threadIdx.x * 8; k < size_k; k += 2048) {
            uint4 wv[4];
#pragma unroll
            for (int c = 0; c < 4; c++) {
                wv[c] = *reinterpret_cast<const uint4*>(
                    w + (size_t)(n_base + c) * size_k + k);
            }
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x + (size_t)(m_base + r) * size_k + k);
                const __half* xh = reinterpret_cast<const __half*>(&xv);
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const __half* wh = reinterpret_cast<const __half*>(&wv[c]);
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        acc_lo[r][c] = fmaf(__half2float(xh[j]), __half2float(wh[j]), acc_lo[r][c]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x + (size_t)(m_base + 4 + r) * size_k + k);
                const __half* xh = reinterpret_cast<const __half*>(&xv);
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const __half* wh = reinterpret_cast<const __half*>(&wv[c]);
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        acc_hi[r][c] = fmaf(__half2float(xh[j]), __half2float(wh[j]), acc_hi[r][c]);
                    }
                }
            }
        }
    } else {
#pragma unroll 1
        for (int k = (int)threadIdx.x * 8; k < size_k; k += 2048) {
            uint4 wv[4];
#pragma unroll
            for (int c = 0; c < 4; c++) {
                if (c < cols) {
                    wv[c] = *reinterpret_cast<const uint4*>(
                        w + (size_t)(n_base + c) * size_k + k);
                }
            }
#pragma unroll
            for (int r = 0; r < 4; r++) {
                if (r < rows) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(
                        x + (size_t)(m_base + r) * size_k + k);
                    const __half* xh = reinterpret_cast<const __half*>(&xv);
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        if (c < cols) {
                            const __half* wh = reinterpret_cast<const __half*>(&wv[c]);
#pragma unroll
                            for (int j = 0; j < 8; j++) {
                                acc_lo[r][c] =
                                    fmaf(__half2float(xh[j]), __half2float(wh[j]), acc_lo[r][c]);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 4; r++) {
                if (4 + r < rows) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(
                        x + (size_t)(m_base + 4 + r) * size_k + k);
                    const __half* xh = reinterpret_cast<const __half*>(&xv);
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        if (c < cols) {
                            const __half* wh = reinterpret_cast<const __half*>(&wv[c]);
#pragma unroll
                            for (int j = 0; j < 8; j++) {
                                acc_hi[r][c] =
                                    fmaf(__half2float(xh[j]), __half2float(wh[j]), acc_hi[r][c]);
                            }
                        }
                    }
                }
            }
        }
    }

    __shared__ float s_warp[16][8];
    const int lo_rows = (rows < 4) ? rows : 4;
    reduce_store_tile_4x4_f16(acc_lo, s_warp, out, m_base, n_base, lo_rows, cols, size_n);
    if (rows > 4) {
        __syncthreads();
        reduce_store_tile_4x4_f16(acc_hi, s_warp, out, m_base + 4, n_base, rows - 4, cols, size_n);
    }
}

}  // namespace warp34

extern "C" int warp34_small_n_gemm_f16(
    const warp34_exec* ex,
    const void* x,
    const void* w,
    void* out,
    int m,
    int size_n,
    int size_k) {
    if (ex == nullptr || x == nullptr || w == nullptr || out == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (m <= 0 || size_n <= 0 || size_k <= 0) return 0;
    if ((size_k & 7) != 0 || ((((uintptr_t)x | (uintptr_t)w) & 15u) != 0u) ||
        (((uintptr_t)out & 1u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    cudaStream_t stream = (cudaStream_t)ex->stream;
    constexpr int kTile4 = 4;
    constexpr int kDecodeMaxM = 16;
    constexpr int k1xNMaxM = 2;
    constexpr int k1xNMaxTilesMN = 64;
    constexpr int kWide4x4MinTilesN = 128; // size_n >= 512
    const int tiles_m = (m + kTile4 - 1) / kTile4;
    const int tiles_n = (size_n + kTile4 - 1) / kTile4;
    if (m == 1 && tiles_n < kWide4x4MinTilesN) {
        dim3 grid((unsigned)size_n, 1u);
        warp34::small_n_gemm_f16_kernel<1, 4><<<grid, 256, 0, stream>>>(
            (const __half*)x, (const __half*)w, (__half*)out, m, size_n, size_k);
    } else if (m <= kDecodeMaxM &&
               (m <= k1xNMaxM || tiles_n * tiles_m < k1xNMaxTilesMN) &&
               tiles_n < kWide4x4MinTilesN) {
        dim3 grid((unsigned)size_n, (unsigned)tiles_m);
        warp34::small_n_gemm_f16_kernel<4, 4><<<grid, 256, 0, stream>>>(
            (const __half*)x, (const __half*)w, (__half*)out, m, size_n, size_k);
    } else {
        dim3 grid((unsigned)tiles_n, (unsigned)tiles_m);
        warp34::small_n_gemm_4x4_f16_kernel<<<grid, 256, 0, stream>>>(
            (const __half*)x, (const __half*)w, (__half*)out, m, size_n, size_k);
    }
    return (int)cudaGetLastError();
}

extern "C" int warp34_small_n_gemm_dual_f16(
    const warp34_exec* ex,
    const void* x,
    const void* w0,
    void* out0,
    int size_n0,
    const void* w1,
    void* out1,
    int size_n1,
    int m,
    int size_k) {
    if (ex == nullptr || x == nullptr || w0 == nullptr || out0 == nullptr ||
        w1 == nullptr || out1 == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (m <= 0 || size_n0 <= 0 || size_n1 <= 0 || size_k <= 0) return 0;
    if ((size_k & 7) != 0 ||
        ((((uintptr_t)x | (uintptr_t)w0 | (uintptr_t)w1) & 15u) != 0u) ||
        ((((uintptr_t)out0 | (uintptr_t)out1) & 1u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    cudaStream_t stream = (cudaStream_t)ex->stream;
    const int tiles_m = (m + 3) / 4;
    const int t0 = (size_n0 + 3) / 4;
    const int t1 = (size_n1 + 3) / 4;
    if (m == 1) {
        dim3 grid((unsigned)(size_n0 + size_n1), 1u);
        warp34::small_n_gemm_dual_f16_kernel<1, 4><<<grid, 256, 0, stream>>>(
            (const __half*)x, (const __half*)w0, (__half*)out0, size_n0,
            (const __half*)w1, (__half*)out1, size_n1, m, size_k);
    } else if (m <= 16 && (m < 3 || (t0 + t1) * tiles_m < 64)) {
        dim3 grid((unsigned)(size_n0 + size_n1), (unsigned)tiles_m);
        warp34::small_n_gemm_dual_f16_kernel<4, 4><<<grid, 256, 0, stream>>>(
            (const __half*)x, (const __half*)w0, (__half*)out0, size_n0,
            (const __half*)w1, (__half*)out1, size_n1, m, size_k);
    } else if (m >= 5 && m <= 16 && (t0 + t1) >= 64) {
        const int tiles_m8 = (m + 7) / 8;
        dim3 grid((unsigned)(t0 + t1), (unsigned)tiles_m8);
        warp34::small_n_gemm_dual_8x4_f16_kernel<<<grid, 256, 0, stream>>>(
            (const __half*)x, (const __half*)w0, (__half*)out0, size_n0, t0,
            (const __half*)w1, (__half*)out1, size_n1, m, size_k);
    } else {
        dim3 grid((unsigned)(t0 + t1), (unsigned)tiles_m);
        warp34::small_n_gemm_dual_4x4_f16_kernel<<<grid, 256, 0, stream>>>(
            (const __half*)x, (const __half*)w0, (__half*)out0, size_n0, t0,
            (const __half*)w1, (__half*)out1, size_n1, m, size_k);
    }
    return (int)cudaGetLastError();
}

extern "C" int warp34_apply_attn_output_gate_hadamard_f16(
    const warp34_exec* ex,
    const void* attn_out,
    const void* gate,
    void* out,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int total_dim) {
    if (ex == nullptr || attn_out == nullptr || gate == nullptr || out == nullptr ||
        (total_dim & 63) != 0 ||
        ((((uintptr_t)attn_out | (uintptr_t)gate | (uintptr_t)out) & 1u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || total_dim <= 0) return 0;
    const unsigned blk = 128u;
    const unsigned cols = (unsigned)(total_dim >> 3);
    const unsigned col_blocks = (cols + blk - 1u) / blk;
    if (col_blocks > 65535u) return (int)cudaErrorInvalidValue;
    dim3 grid((unsigned)num_tokens, col_blocks);
    warp34::apply_attn_output_gate_hadamard_f16_kernel<<<grid, blk, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)attn_out, (const __half*)gate, (__half*)out,
        valid_token_mask, total_dim);
    return (int)cudaGetLastError();
}

extern "C" int warp34_apply_attn_output_gate_hadamard512_f16(
    const warp34_exec* ex,
    const void* attn_out,
    const void* gate,
    void* out,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int total_dim) {
    if (ex == nullptr || attn_out == nullptr || gate == nullptr || out == nullptr ||
        (total_dim & 511) != 0 ||
        ((((uintptr_t)attn_out | (uintptr_t)gate | (uintptr_t)out) & 1u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || total_dim <= 0) return 0;
    const unsigned blk = 128u;
    const unsigned cols = (unsigned)(total_dim >> 3);
    const unsigned col_blocks = (cols + blk - 1u) / blk;
    if (col_blocks > 65535u) return (int)cudaErrorInvalidValue;
    dim3 grid((unsigned)num_tokens, col_blocks);
    warp34::apply_attn_output_gate_hadamard512_f16_kernel<512><<<grid, blk, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)attn_out, (const __half*)gate, (__half*)out,
        valid_token_mask, total_dim);
    return (int)cudaGetLastError();
}

extern "C" int warp34_apply_attn_output_gate_hadamard1024_f16(
    const warp34_exec* ex,
    const void* attn_out,
    const void* gate,
    void* out,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int total_dim) {
    if (ex == nullptr || attn_out == nullptr || gate == nullptr || out == nullptr ||
        (total_dim & 1023) != 0 ||
        ((((uintptr_t)attn_out | (uintptr_t)gate | (uintptr_t)out) & 1u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens <= 0 || total_dim <= 0) return 0;
    const unsigned blk = 128u;
    const unsigned cols = (unsigned)(total_dim >> 3);
    const unsigned col_blocks = (cols + blk - 1u) / blk;
    if (col_blocks > 65535u) return (int)cudaErrorInvalidValue;
    dim3 grid((unsigned)num_tokens, col_blocks);
    warp34::apply_attn_output_gate_hadamard512_f16_kernel<1024><<<grid, blk, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)attn_out, (const __half*)gate, (__half*)out,
        valid_token_mask, total_dim);
    return (int)cudaGetLastError();
}

namespace warp34 {

__global__ void midloop_damped_euler_f16_kernel(
    __half* dst_f16,
    const __half* x_prev_f16,
    const __half* g_x_f16,
    int64_t num_elems,
    float alpha) {
    const float one_minus_alpha = 1.0f - alpha;
    int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x * 2;
    for (; idx + 1 < num_elems; idx += stride) {
        const __half2 p2 = *reinterpret_cast<const __half2*>(x_prev_f16 + idx);
        const __half2 g2 = *reinterpret_cast<const __half2*>(g_x_f16 + idx);
        const float2 pf = __half22float2(p2);
        const float2 gf = __half22float2(g2);
        __half2 out2;
        out2.x = __float2half(one_minus_alpha * pf.x + alpha * gf.x);
        out2.y = __float2half(one_minus_alpha * pf.y + alpha * gf.y);
        *reinterpret_cast<__half2*>(dst_f16 + idx) = out2;
    }
    if (idx < num_elems) {
        const float pf = __half2float(x_prev_f16[idx]);
        const float gf = __half2float(g_x_f16[idx]);
        dst_f16[idx] = __float2half(one_minus_alpha * pf + alpha * gf);
    }
}

// Weightless per-head RMSNorm on Q and K + optional Q pre-scale (`qk_scale_factor`) +
// optional 1D NEOX RoPE (`rope_theta > 0.0f`; NoPE when `rope_theta <= 0.0f`).
// Grid: (num_tokens, num_q_heads + num_kv_heads), Block: 128 threads.
__global__ void fused_qk_weightless_rmsnorm_irope_f16_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_in,
    const int32_t* __restrict__ positions,
    const uint8_t* __restrict__ valid_token_mask,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int q_row_stride,
    int k_row_stride,
    float rope_theta,
    float rms_eps,
    float qk_scale_factor) {
    const int tok = blockIdx.x;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;

    const int head_idx = blockIdx.y;
    const bool is_q = head_idx < num_q_heads;
    const int local_head = is_q ? head_idx : (head_idx - num_q_heads);

    extern __shared__ float smem[];
    float* s_warp = smem;         // [32]
    float* s_normed = smem + 32;  // [head_dim]

    const __half* src_head = is_q
        ? (q_in + (size_t)tok * q_row_stride + (size_t)local_head * head_dim)
        : (k_in + (size_t)tok * k_row_stride + (size_t)local_head * head_dim);
    __half* dst_head = is_q
        ? (q_out + ((size_t)tok * num_q_heads + local_head) * head_dim)
        : (k_out + ((size_t)tok * num_kv_heads + local_head) * head_dim);

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float v = __half2float(src_head[i]);
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq, s_warp);
    const float inv_rms = rsqrtf(sum_sq / (float)head_dim + rms_eps);
    const float post_scale = is_q ? qk_scale_factor : 1.0f;

    if (rope_theta <= 0.0f || rotary_dim <= 0) {
        // NoPE layer: weightless QK-norm (+ qk_scale_factor on Q) directly to dst_head.
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            const float normed = __half2float(__float2half_rn(__half2float(src_head[i]) * inv_rms));
            dst_head[i] = __float2half_rn(normed * post_scale);
        }
        return;
    }

    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        const float normed = __half2float(__float2half_rn(__half2float(src_head[i]) * inv_rms));
        s_normed[i] = __half2float(__float2half_rn(normed * post_scale));
    }
    __syncthreads();

    const float pos = (float)positions[tok];
    const int half_rot = rotary_dim / 2;
    for (int i = threadIdx.x; i < half_rot; i += blockDim.x) {
        const float inv_freq =
            __fdiv_rn(1.0f, __nv_powf(rope_theta, (float)(2 * i) / (float)rotary_dim));
        const float angle = pos * inv_freq;
        const float sin_a = __half2float(__float2half_rn(__nv_sinf(angle)));
        const float cos_a = __half2float(__float2half_rn(__nv_cosf(angle)));
        const float x1 = s_normed[i];
        const float x2 = s_normed[i + half_rot];
        dst_head[i] = __float2half_rn(x1 * cos_a - x2 * sin_a);
        dst_head[i + half_rot] = __float2half_rn(x2 * cos_a + x1 * sin_a);
    }
    for (int i = rotary_dim + threadIdx.x; i < head_dim; i += blockDim.x) {
        dst_head[i] = __float2half_rn(s_normed[i]);
    }
}

__global__ void scale_softcap_logits_f32_kernel(
    float* __restrict__ logits,
    const uint8_t* __restrict__ valid_token_mask,
    int num_tokens,
    int vocab_size,
    float output_multiplier,
    float softcap) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;

    float* row = logits + (size_t)tok * vocab_size;
    const int tid = blockIdx.y * blockDim.x + threadIdx.x;
    const int stride = gridDim.y * blockDim.x;
    const bool has_softcap = softcap > 0.0f;
    const float inv_softcap = has_softcap ? __fdiv_rn(1.0f, softcap) : 0.0f;

    if ((vocab_size & 3) == 0 && ((((uintptr_t)row) & 15u) == 0u)) {
        const int vec_n = vocab_size >> 2;
        float4* row_v = reinterpret_cast<float4*>(row);
        for (int vi = tid; vi < vec_n; vi += stride) {
            float4 v = row_v[vi];
            v.x *= output_multiplier;
            v.y *= output_multiplier;
            v.z *= output_multiplier;
            v.w *= output_multiplier;
            if (has_softcap) {
                v.x = softcap * __nv_tanhf(v.x * inv_softcap);
                v.y = softcap * __nv_tanhf(v.y * inv_softcap);
                v.z = softcap * __nv_tanhf(v.z * inv_softcap);
                v.w = softcap * __nv_tanhf(v.w * inv_softcap);
            }
            row_v[vi] = v;
        }
    } else {
        for (int i = tid; i < vocab_size; i += stride) {
            float v = row[i] * output_multiplier;
            if (has_softcap) {
                v = softcap * __nv_tanhf(v * inv_softcap);
            }
            row[i] = v;
        }
    }
}

__global__ void scale_softcap_logits_f16_kernel(
    __half* __restrict__ logits,
    const uint8_t* __restrict__ valid_token_mask,
    int num_tokens,
    int vocab_size,
    float output_multiplier,
    float softcap) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;

    __half* row = logits + (size_t)tok * vocab_size;
    const int tid = blockIdx.y * blockDim.x + threadIdx.x;
    const int stride = gridDim.y * blockDim.x;
    const bool has_softcap = softcap > 0.0f;
    const float inv_softcap = has_softcap ? __fdiv_rn(1.0f, softcap) : 0.0f;

    if ((vocab_size & 1) == 0 && ((((uintptr_t)row) & 3u) == 0u)) {
        const int vec_n = vocab_size >> 1;
        __half2* row_v = reinterpret_cast<__half2*>(row);
        for (int vi = tid; vi < vec_n; vi += stride) {
            const float2 f = __half22float2(row_v[vi]);
            float x = f.x * output_multiplier;
            float y = f.y * output_multiplier;
            if (has_softcap) {
                x = softcap * __nv_tanhf(x * inv_softcap);
                y = softcap * __nv_tanhf(y * inv_softcap);
            }
            row_v[vi] = __halves2half2(__float2half_rn(x), __float2half_rn(y));
        }
    } else {
        for (int i = tid; i < vocab_size; i += stride) {
            float v = __half2float(row[i]) * output_multiplier;
            if (has_softcap) {
                v = softcap * __nv_tanhf(v * inv_softcap);
            }
            row[i] = __float2half_rn(v);
        }
    }
}

}  // namespace warp34

extern "C" int warp34_fused_qk_weightless_rmsnorm_irope_f16(
    const warp34_exec* ex,
    const void* q_in,
    const void* k_in,
    const int32_t* positions,
    const uint8_t* valid_token_mask,
    void* q_out,
    void* k_out,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rotary_dim,
    int q_row_stride,
    int k_row_stride,
    float rope_theta,
    float rms_eps,
    float qk_scale_factor) {
    if (ex == nullptr || q_in == nullptr || k_in == nullptr || q_out == nullptr ||
        k_out == nullptr || num_tokens < 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens == 0) return 0;
    if (num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0 || rotary_dim < 0 ||
        rotary_dim > head_dim || (rotary_dim & 1) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (rope_theta > 0.0f && rotary_dim > 0 && positions == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int q_stride = (q_row_stride > 0) ? q_row_stride : (num_q_heads * head_dim);
    const int k_stride = (k_row_stride > 0) ? k_row_stride : (num_kv_heads * head_dim);
    dim3 grid((unsigned)num_tokens, (unsigned)(num_q_heads + num_kv_heads));
    const size_t smem = (32 + (size_t)head_dim) * sizeof(float);
    warp34::fused_qk_weightless_rmsnorm_irope_f16_kernel<<<grid, 128, smem, (cudaStream_t)ex->stream>>>(
        (const __half*)q_in, (const __half*)k_in,
        positions, valid_token_mask,
        (__half*)q_out, (__half*)k_out,
        num_q_heads, num_kv_heads, head_dim, rotary_dim,
        q_stride, k_stride,
        rope_theta, rms_eps, qk_scale_factor);
    return (int)cudaGetLastError();
}

extern "C" int warp34_scale_softcap_logits_f32(
    const warp34_exec* ex,
    float* logits,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int vocab_size,
    float output_multiplier,
    float softcap) {
    if (ex == nullptr || logits == nullptr || num_tokens < 0 || vocab_size < 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens == 0 || vocab_size == 0) return 0;
    if (output_multiplier == 1.0f && softcap <= 0.0f) return 0;
    const unsigned blk = 256u;
    const unsigned work = ((vocab_size & 3) == 0 && ((((uintptr_t)logits) & 15u) == 0u))
        ? (unsigned)(vocab_size >> 2)
        : (unsigned)vocab_size;
    unsigned grid_y = (work + blk - 1u) / blk;
    if (grid_y > 512u) grid_y = 512u;
    if (grid_y == 0u) grid_y = 1u;
    dim3 grid((unsigned)num_tokens, grid_y);
    warp34::scale_softcap_logits_f32_kernel<<<grid, blk, 0, (cudaStream_t)ex->stream>>>(
        logits, valid_token_mask, num_tokens, vocab_size, output_multiplier, softcap);
    return (int)cudaGetLastError();
}

extern "C" int warp34_scale_softcap_logits_f16(
    const warp34_exec* ex,
    void* logits_f16,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int vocab_size,
    float output_multiplier,
    float softcap) {
    if (ex == nullptr || logits_f16 == nullptr || num_tokens < 0 || vocab_size < 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens == 0 || vocab_size == 0) return 0;
    if (output_multiplier == 1.0f && softcap <= 0.0f) return 0;
    const unsigned blk = 256u;
    const unsigned work = ((vocab_size & 1) == 0 && ((((uintptr_t)logits_f16) & 3u) == 0u))
        ? (unsigned)(vocab_size >> 1)
        : (unsigned)vocab_size;
    unsigned grid_y = (work + blk - 1u) / blk;
    if (grid_y > 512u) grid_y = 512u;
    if (grid_y == 0u) grid_y = 1u;
    dim3 grid((unsigned)num_tokens, grid_y);
    warp34::scale_softcap_logits_f16_kernel<<<grid, blk, 0, (cudaStream_t)ex->stream>>>(
        (__half*)logits_f16, valid_token_mask, num_tokens, vocab_size, output_multiplier, softcap);
    return (int)cudaGetLastError();
}

extern "C" int warp34_midloop_damped_euler_f16(
    const warp34_exec* ex,
    void* dst_f16,
    const void* x_prev_f16,
    const void* g_x_f16,
    int64_t num_elems,
    float alpha) {
    if (ex == nullptr || dst_f16 == nullptr || x_prev_f16 == nullptr || g_x_f16 == nullptr ||
        ((((uintptr_t)dst_f16 | (uintptr_t)x_prev_f16 | (uintptr_t)g_x_f16) & 3u) != 0u)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_elems <= 0) return 0;
    const unsigned blk = 256u;
    const int64_t pairs = (num_elems + 1) / 2;
    const unsigned grid = (unsigned)((pairs + blk - 1) / blk < 1024 ? (pairs + blk - 1) / blk : 1024);
    warp34::midloop_damped_euler_f16_kernel<<<grid, blk, 0, (cudaStream_t)ex->stream>>>(
        (__half*)dst_f16, (const __half*)x_prev_f16, (const __half*)g_x_f16, num_elems, alpha);
    return (int)cudaGetLastError();
}

