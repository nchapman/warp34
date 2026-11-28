#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "../warp34_cuda.h"

namespace warp34 {

constexpr int kMhcSplitK = 32;

__device__ __forceinline__ float mhc_warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float mhc_block_reduce_sum(float v, float* s_warp) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = mhc_warp_reduce_sum(v);
    if (lane == 0) {
        s_warp[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        v = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        v = mhc_warp_reduce_sum(v);
        if (lane == 0) {
            s_warp[0] = v;
        }
    }
    __syncthreads();
    return s_warp[0];
}

template <int S, bool FIXED_ID>
__device__ __forceinline__ void mhc_compute_gates_and_sinkhorn(
    const float* __restrict__ logits,
    float* __restrict__ s_pre,
    float* __restrict__ dst_post,
    float* __restrict__ dst_mix,
    int iterations) {
    float s_mix[S * S];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float p = 1.0f / (1.0f + expf(-logits[s]));
        // Match PyTorch `pre.to(residual.dtype)` rounding.
        s_pre[s] = __half2float(__float2half(p));
        dst_post[s] = 2.0f / (1.0f + expf(-logits[S + s]));
    }
    if constexpr (FIXED_ID) {
#pragma unroll
        for (int i = 0; i < S; ++i) {
#pragma unroll
            for (int j = 0; j < S; ++j) {
                dst_mix[i * S + j] = (i == j) ? 1.0f : 0.0f;
            }
        }
    } else {
#pragma unroll
        for (int idx = 0; idx < S * S; ++idx) {
            s_mix[idx] = logits[2 * S + idx];
        }
        for (int it = 0; it < iterations; ++it) {
            // Row logsumexp normalization
#pragma unroll
            for (int i = 0; i < S; ++i) {
                float mx = s_mix[i * S];
#pragma unroll
                for (int j = 1; j < S; ++j) {
                    mx = fmaxf(mx, s_mix[i * S + j]);
                }
                float se = 0.0f;
#pragma unroll
                for (int j = 0; j < S; ++j) {
                    se += expf(s_mix[i * S + j] - mx);
                }
                const float lse = mx + logf(se);
#pragma unroll
                for (int j = 0; j < S; ++j) {
                    s_mix[i * S + j] -= lse;
                }
            }
            // Column logsumexp normalization
#pragma unroll
            for (int j = 0; j < S; ++j) {
                float mx = s_mix[j];
#pragma unroll
                for (int i = 1; i < S; ++i) {
                    mx = fmaxf(mx, s_mix[i * S + j]);
                }
                float se = 0.0f;
#pragma unroll
                for (int i = 0; i < S; ++i) {
                    se += expf(s_mix[i * S + j] - mx);
                }
                const float lse = mx + logf(se);
#pragma unroll
                for (int i = 0; i < S; ++i) {
                    s_mix[i * S + j] -= lse;
                }
            }
        }
#pragma unroll
        for (int idx = 0; idx < S * S; ++idx) {
            dst_mix[idx] = expf(s_mix[idx]);
        }
    }
}

template <int S>
__device__ __forceinline__ void mhc_write_pre_branch(
    const __half* __restrict__ src,
    __half* __restrict__ dst_branch,
    const float* __restrict__ s_pre,
    int hidden_size,
    float pre_scale) {
    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((((uintptr_t)src | (uintptr_t)dst_branch) & 15u) == 0);
    if (vec8) {
        const int h8 = hidden_size >> 3;
        uint4* dst8 = reinterpret_cast<uint4*>(dst_branch);
        for (int d8 = threadIdx.x; d8 < h8; d8 += blockDim.x) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const uint4 v =
                    reinterpret_cast<const uint4*>(src + (size_t)s * hidden_size)[d8];
                const __half2* h2 = reinterpret_cast<const __half2*>(&v);
                const float ps = s_pre[s];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(h2[j]);
                    acc[2 * j] = fmaf(ps, f.x, acc[2 * j]);
                    acc[2 * j + 1] = fmaf(ps, f.y, acc[2 * j + 1]);
                }
            }
            uint4 out_v;
            __half2* oh2 = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                oh2[j] = __floats2half2_rn(acc[2 * j] * pre_scale, acc[2 * j + 1] * pre_scale);
            }
            dst8[d8] = out_v;
        }
    } else {
        for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < S; ++s) {
                sum = fmaf(s_pre[s], __half2float(src[(size_t)s * hidden_size + d]), sum);
            }
            dst_branch[d] = __float2half(sum * pre_scale);
        }
    }
}

// Multi-CTA split-K Stage 1 for small-M decode: `grid = (num_tokens, kMhcSplitK)`, 256 threads.
// Computes partial `sum_sq` and `raw_dot[0..OUT_DIM]` in a single pass with `float4` weight loads
// and `uint2` (`4 x __half`) residual loads, using 1 `__syncthreads()` per CTA.
template <int S, bool FIXED_ID>
__global__ void mhc_route_splitk_f16_kernel(
    const __half* __restrict__ residual,
    const float* __restrict__ weight,
    float* __restrict__ partials,
    const uint8_t* __restrict__ valid_token_mask,
    int num_tokens,
    int hidden_size) {
    constexpr int OUT_DIM = FIXED_ID ? (2 * S) : (2 * S + S * S);
    constexpr int STRIDE = OUT_DIM + 1;  // [0..OUT_DIM) = raw dots, [OUT_DIM] = sum_sq
    const int tok = blockIdx.x;
    const int split = blockIdx.y;
    if (tok >= num_tokens) return;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;

    const int flat_dim = S * hidden_size;
    const int flat4 = flat_dim >> 2;
    const int chunk4 = (flat4 + kMhcSplitK - 1) / kMhcSplitK;
    const int k4_start = split * chunk4;
    const int k4_end = min(flat4, k4_start + chunk4);

    const uint2* src4 = reinterpret_cast<const uint2*>(residual + (size_t)tok * flat_dim);
    const float4* w4 = reinterpret_cast<const float4*>(weight);

    float sum_sq = 0.0f;
    float acc[OUT_DIM];
#pragma unroll
    for (int o = 0; o < OUT_DIM; ++o) {
        acc[o] = 0.0f;
    }

    for (int k4 = k4_start + threadIdx.x; k4 < k4_end; k4 += blockDim.x) {
        const uint2 xv = src4[k4];
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        const float2 x01 = __half22float2(xh[0]);
        const float2 x23 = __half22float2(xh[1]);
        sum_sq = fmaf(x01.x, x01.x, sum_sq);
        sum_sq = fmaf(x01.y, x01.y, sum_sq);
        sum_sq = fmaf(x23.x, x23.x, sum_sq);
        sum_sq = fmaf(x23.y, x23.y, sum_sq);
#pragma unroll
        for (int o = 0; o < OUT_DIM; ++o) {
            const float4 wv = w4[(size_t)o * flat4 + k4];
            acc[o] = fmaf(x01.x, wv.x, acc[o]);
            acc[o] = fmaf(x01.y, wv.y, acc[o]);
            acc[o] = fmaf(x23.x, wv.z, acc[o]);
            acc[o] = fmaf(x23.y, wv.w, acc[o]);
        }
    }

    __shared__ float s_warp[8][STRIDE];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 0; o < OUT_DIM; ++o) {
        const float v = mhc_warp_reduce_sum(acc[o]);
        if (lane == 0) s_warp[warp][o] = v;
    }
    {
        const float v = mhc_warp_reduce_sum(sum_sq);
        if (lane == 0) s_warp[warp][OUT_DIM] = v;
    }
    __syncthreads();

    if (threadIdx.x < STRIDE) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            total += s_warp[w][threadIdx.x];
        }
        partials[((size_t)tok * kMhcSplitK + split) * STRIDE + threadIdx.x] = total;
    }
}

// Multi-CTA split-K Stage 2: 1 CTA per token, 256 threads.
// Reduces `kMhcSplitK = 32` partials in a single warp, runs Sinkhorn-Knopp, and writes `branch_out`.
template <int S, bool FIXED_ID>
__global__ void mhc_route_finalize_f16_kernel(
    const __half* __restrict__ residual,
    const float* __restrict__ bias,
    const float* __restrict__ partials,
    __half* __restrict__ branch_out,
    float* __restrict__ post_out,
    float* __restrict__ mix_out,
    const uint8_t* __restrict__ valid_token_mask,
    int num_tokens,
    int hidden_size,
    int iterations,
    float pre_scale) {
    constexpr int OUT_DIM = FIXED_ID ? (2 * S) : (2 * S + S * S);
    constexpr int STRIDE = OUT_DIM + 1;
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;

    __half* dst_branch = branch_out + (size_t)tok * hidden_size;
    float* dst_post = post_out + (size_t)tok * S;
    float* dst_mix = mix_out + (size_t)tok * (S * S);

    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) {
        for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
            dst_branch[d] = __float2half(0.0f);
        }
        if (threadIdx.x < S) dst_post[threadIdx.x] = 0.0f;
        if (threadIdx.x < S * S) {
            const int i = threadIdx.x / S;
            const int j = threadIdx.x % S;
            dst_mix[threadIdx.x] = (i == j) ? 1.0f : 0.0f;
        }
        return;
    }

    __shared__ float s_logits[OUT_DIM];
    __shared__ float s_pre[S];
    __shared__ float s_inv_rms;

    const float* p_tok = partials + (size_t)tok * kMhcSplitK * STRIDE;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (warp == 0) {
        // Reduce `sum_sq` across all 32 splits in warp 0.
        float sq = p_tok[lane * STRIDE + OUT_DIM];
        sq = mhc_warp_reduce_sum(sq);
        if (lane == 0) {
            const float flat_dim = (float)(S * hidden_size);
            s_inv_rms = rsqrtf(sq / flat_dim + 1e-6f);
        }
    }
    __syncthreads();

    const float inv_rms = s_inv_rms;
    // Each thread `o < OUT_DIM` sums its 32 partials directly.
    if (threadIdx.x < OUT_DIM) {
        const int o = threadIdx.x;
        float dot = 0.0f;
#pragma unroll
        for (int sp = 0; sp < kMhcSplitK; ++sp) {
            dot += p_tok[sp * STRIDE + o];
        }
        s_logits[o] = dot * inv_rms + bias[o];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        mhc_compute_gates_and_sinkhorn<S, FIXED_ID>(
            s_logits, s_pre, dst_post, dst_mix, iterations);
    }
    __syncthreads();

    const __half* src = residual + (size_t)tok * (S * hidden_size);
    mhc_write_pre_branch<S>(src, dst_branch, s_pre, hidden_size, pre_scale);
}

// Single-CTA prefill/fallback kernel: 1 CTA per token, 256 threads.
// Single pass over `residual` + `weight` (computes raw dot + sum_sq simultaneously and scales by
// `inv_rms` after reduction), with vectorized `float4`/`uint2` loads when 4-aligned and 1
// `__syncthreads()` for all `OUT_DIM + 1` reductions.
template <int S, bool FIXED_ID>
__global__ void mhc_route_and_pre_f16_kernel(
    const __half* __restrict__ residual,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    __half* __restrict__ branch_out,
    float* __restrict__ post_out,
    float* __restrict__ mix_out,
    const uint8_t* __restrict__ valid_token_mask,
    int num_tokens,
    int hidden_size,
    int iterations,
    float pre_scale) {
    constexpr int OUT_DIM = FIXED_ID ? (2 * S) : (2 * S + S * S);
    constexpr int STRIDE = OUT_DIM + 1;
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;

    __half* dst_branch = branch_out + (size_t)tok * hidden_size;
    float* dst_post = post_out + (size_t)tok * S;
    float* dst_mix = mix_out + (size_t)tok * (S * S);

    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) {
        for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
            dst_branch[d] = __float2half(0.0f);
        }
        if (threadIdx.x < S) dst_post[threadIdx.x] = 0.0f;
        if (threadIdx.x < S * S) {
            const int i = threadIdx.x / S;
            const int j = threadIdx.x % S;
            dst_mix[threadIdx.x] = (i == j) ? 1.0f : 0.0f;
        }
        return;
    }

    const int flat_dim = S * hidden_size;
    const __half* src = residual + (size_t)tok * flat_dim;

    float sum_sq = 0.0f;
    float acc[OUT_DIM];
#pragma unroll
    for (int o = 0; o < OUT_DIM; ++o) {
        acc[o] = 0.0f;
    }

    const bool vec4 = ((flat_dim & 3) == 0) &&
                      ((((uintptr_t)src & 7u) == 0) && (((uintptr_t)weight & 15u) == 0));
    if (vec4) {
        const int flat4 = flat_dim >> 2;
        const uint2* src4 = reinterpret_cast<const uint2*>(src);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        for (int k4 = threadIdx.x; k4 < flat4; k4 += blockDim.x) {
            const uint2 xv = src4[k4];
            const __half2* xh = reinterpret_cast<const __half2*>(&xv);
            const float2 x01 = __half22float2(xh[0]);
            const float2 x23 = __half22float2(xh[1]);
            sum_sq = fmaf(x01.x, x01.x, sum_sq);
            sum_sq = fmaf(x01.y, x01.y, sum_sq);
            sum_sq = fmaf(x23.x, x23.x, sum_sq);
            sum_sq = fmaf(x23.y, x23.y, sum_sq);
#pragma unroll
            for (int o = 0; o < OUT_DIM; ++o) {
                const float4 wv = w4[(size_t)o * flat4 + k4];
                acc[o] = fmaf(x01.x, wv.x, acc[o]);
                acc[o] = fmaf(x01.y, wv.y, acc[o]);
                acc[o] = fmaf(x23.x, wv.z, acc[o]);
                acc[o] = fmaf(x23.y, wv.w, acc[o]);
            }
        }
    } else {
        for (int k = threadIdx.x; k < flat_dim; k += blockDim.x) {
            const float x = __half2float(src[k]);
            sum_sq = fmaf(x, x, sum_sq);
#pragma unroll
            for (int o = 0; o < OUT_DIM; ++o) {
                acc[o] = fmaf(x, weight[(size_t)o * flat_dim + k], acc[o]);
            }
        }
    }

    __shared__ float s_warp[8][STRIDE];
    __shared__ float s_logits[OUT_DIM];
    __shared__ float s_pre[S];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 0; o < OUT_DIM; ++o) {
        const float v = mhc_warp_reduce_sum(acc[o]);
        if (lane == 0) s_warp[warp][o] = v;
    }
    {
        const float v = mhc_warp_reduce_sum(sum_sq);
        if (lane == 0) s_warp[warp][OUT_DIM] = v;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float total_sq = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            total_sq += s_warp[w][OUT_DIM];
        }
        const float inv_rms = rsqrtf(total_sq / (float)flat_dim + 1e-6f);
#pragma unroll
        for (int o = 0; o < OUT_DIM; ++o) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                total += s_warp[w][o];
            }
            s_logits[o] = total * inv_rms + bias[o];
        }
        mhc_compute_gates_and_sinkhorn<S, FIXED_ID>(
            s_logits, s_pre, dst_post, dst_mix, iterations);
    }
    __syncthreads();

    mhc_write_pre_branch<S>(src, dst_branch, s_pre, hidden_size, pre_scale);
}

// Vectorized (`uint4` = 8 FP16s/thread) in-place residual stream mix + branch update, optionally
// fused with `leave` mean reduction into `hidden_out` when `hidden_out != nullptr`.
template <int S>
__global__ void mhc_merge_vec8_f16_kernel(
    __half* __restrict__ residual,
    const __half* __restrict__ branch_out,
    const float* __restrict__ post_in,
    const float* __restrict__ mix_in,
    __half* __restrict__ hidden_out,
    const uint8_t* __restrict__ valid_token_mask,
    int num_tokens,
    int hidden_size) {
    const int tok = blockIdx.x;
    const int d8 = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
    const int h8 = hidden_size >> 3;
    if (tok >= num_tokens || d8 >= h8) return;

    const bool valid = (valid_token_mask == nullptr) || (valid_token_mask[tok] != 0);
    __half* res_tok = residual + (size_t)tok * S * hidden_size;
    if (!valid) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        if (hidden_out != nullptr) {
            reinterpret_cast<uint4*>(hidden_out + (size_t)tok * hidden_size)[d8] = zero4;
        } else {
#pragma unroll
            for (int i = 0; i < S; ++i) {
                reinterpret_cast<uint4*>(res_tok + (size_t)i * hidden_size)[d8] = zero4;
            }
        }
        return;
    }

    const float* post_tok = post_in + (size_t)tok * S;
    const float* mix_tok = mix_in + (size_t)tok * (S * S);

    float post_h[S];
    float mix_h[S * S];
#pragma unroll
    for (int i = 0; i < S; ++i) {
        post_h[i] = __half2float(__float2half(post_tok[i]));
#pragma unroll
        for (int j = 0; j < S; ++j) {
            mix_h[i * S + j] = __half2float(__float2half(mix_tok[i * S + j]));
        }
    }

    const uint4 bv = reinterpret_cast<const uint4*>(branch_out + (size_t)tok * hidden_size)[d8];
    const __half2* bh2 = reinterpret_cast<const __half2*>(&bv);
    float b[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 bf = __half22float2(bh2[k]);
        b[2 * k] = bf.x;
        b[2 * k + 1] = bf.y;
    }

    uint4 rv[S];
#pragma unroll
    for (int j = 0; j < S; ++j) {
        rv[j] = reinterpret_cast<const uint4*>(res_tok + (size_t)j * hidden_size)[d8];
    }

    if (hidden_out != nullptr) {
        float mean_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < S; ++i) {
            float nr[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) nr[e] = post_h[i] * b[e];
#pragma unroll
            for (int j = 0; j < S; ++j) {
                const float mij = mix_h[i * S + j];
                const __half2* rh2 = reinterpret_cast<const __half2*>(&rv[j]);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 rf = __half22float2(rh2[k]);
                    nr[2 * k] = fmaf(mij, rf.x, nr[2 * k]);
                    nr[2 * k + 1] = fmaf(mij, rf.y, nr[2 * k + 1]);
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) mean_acc[e] += nr[e];
        }
        const float inv_s = 1.0f / (float)S;
        uint4 out_v;
        __half2* oh2 = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            oh2[k] = __floats2half2_rn(mean_acc[2 * k] * inv_s, mean_acc[2 * k + 1] * inv_s);
        }
        reinterpret_cast<uint4*>(hidden_out + (size_t)tok * hidden_size)[d8] = out_v;
    } else {
#pragma unroll
        for (int i = 0; i < S; ++i) {
            float nr[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) nr[e] = post_h[i] * b[e];
#pragma unroll
            for (int j = 0; j < S; ++j) {
                const float mij = mix_h[i * S + j];
                const __half2* rh2 = reinterpret_cast<const __half2*>(&rv[j]);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 rf = __half22float2(rh2[k]);
                    nr[2 * k] = fmaf(mij, rf.x, nr[2 * k]);
                    nr[2 * k + 1] = fmaf(mij, rf.y, nr[2 * k + 1]);
                }
            }
            uint4 out_v;
            __half2* oh2 = reinterpret_cast<__half2*>(&out_v);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                oh2[k] = __floats2half2_rn(nr[2 * k], nr[2 * k + 1]);
            }
            reinterpret_cast<uint4*>(res_tok + (size_t)i * hidden_size)[d8] = out_v;
        }
    }
}

// Scalar fallback for unaligned or `hidden_size % 8 != 0`.
template <int S>
__global__ void mhc_merge_f16_kernel(
    __half* __restrict__ residual,
    const __half* __restrict__ branch_out,
    const float* __restrict__ post_in,
    const float* __restrict__ mix_in,
    __half* __restrict__ hidden_out,
    const uint8_t* __restrict__ valid_token_mask,
    int num_tokens,
    int hidden_size) {
    const int tok = blockIdx.x;
    const int d = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
    if (tok >= num_tokens || d >= hidden_size) return;

    const bool valid = (valid_token_mask == nullptr) || (valid_token_mask[tok] != 0);
    __half* res_tok = residual + (size_t)tok * S * hidden_size;
    if (!valid) {
        if (hidden_out != nullptr) {
            hidden_out[(size_t)tok * hidden_size + d] = __float2half(0.0f);
        } else {
#pragma unroll
            for (int i = 0; i < S; ++i) {
                res_tok[(size_t)i * hidden_size + d] = __float2half(0.0f);
            }
        }
        return;
    }

    const float* post_tok = post_in + (size_t)tok * S;
    const float* mix_tok = mix_in + (size_t)tok * (S * S);

    float r[S];
#pragma unroll
    for (int j = 0; j < S; ++j) {
        r[j] = __half2float(res_tok[(size_t)j * hidden_size + d]);
    }
    const float b = __half2float(branch_out[(size_t)tok * hidden_size + d]);

    float nr[S];
#pragma unroll
    for (int i = 0; i < S; ++i) {
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < S; ++j) {
            const float mij = __half2float(__float2half(mix_tok[i * S + j]));
            sum = fmaf(mij, r[j], sum);
        }
        const float pi = __half2float(__float2half(post_tok[i]));
        nr[i] = fmaf(pi, b, sum);
    }

    if (hidden_out != nullptr) {
        float mean_v = 0.0f;
#pragma unroll
        for (int i = 0; i < S; ++i) {
            mean_v += nr[i];
        }
        hidden_out[(size_t)tok * hidden_size + d] = __float2half(mean_v * (1.0f / (float)S));
    } else {
#pragma unroll
        for (int i = 0; i < S; ++i) {
            res_tok[(size_t)i * hidden_size + d] = __float2half(nr[i]);
        }
    }
}

template <int S, bool FIXED_ID>
static inline void launch_mhc_route(
    const warp34_exec* ex,
    cudaStream_t stream,
    const __half* residual,
    const float* weight,
    const float* bias,
    __half* branch_out,
    float* post_out,
    float* mix_out,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int hidden_size,
    int iterations,
    float pre_scale) {
    constexpr int OUT_DIM = FIXED_ID ? (2 * S) : (2 * S + S * S);
    const int flat_dim = S * hidden_size;
    const size_t partials_bytes =
        (size_t)num_tokens * kMhcSplitK * (size_t)(OUT_DIM + 1) * sizeof(float);
    const bool use_splitk =
        num_tokens <= 8 &&
        ((flat_dim & 3) == 0) &&
        flat_dim >= kMhcSplitK * 4 &&
        ex->scratch_ptr != 0 &&
        ex->scratch_size >= partials_bytes &&
        (((uintptr_t)residual & 7u) == 0) &&
        (((uintptr_t)weight & 15u) == 0);
    if (use_splitk) {
        float* partials = reinterpret_cast<float*>((uintptr_t)ex->scratch_ptr);
        dim3 grid1((unsigned)num_tokens, (unsigned)kMhcSplitK);
        mhc_route_splitk_f16_kernel<S, FIXED_ID><<<grid1, 256, 0, stream>>>(
            residual, weight, partials, valid_token_mask, num_tokens, hidden_size);
        mhc_route_finalize_f16_kernel<S, FIXED_ID><<<(unsigned)num_tokens, 256, 0, stream>>>(
            residual, bias, partials, branch_out, post_out, mix_out, valid_token_mask,
            num_tokens, hidden_size, iterations, pre_scale);
    } else {
        mhc_route_and_pre_f16_kernel<S, FIXED_ID><<<(unsigned)num_tokens, 256, 0, stream>>>(
            residual, weight, bias, branch_out, post_out, mix_out, valid_token_mask,
            num_tokens, hidden_size, iterations, pre_scale);
    }
}

}  // namespace warp34

extern "C" {

int warp34_mhc_route_and_pre_f16(
    const warp34_exec* ex,
    const void* residual,
    const float* weight,
    const float* bias,
    void* branch_out,
    float* post_out,
    float* mix_out,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int streams,
    int hidden_size,
    int iterations,
    int fixed_identity,
    float pre_scale) {
    if (!ex || num_tokens < 0 || hidden_size <= 0 || iterations < 1) {
        return -1;
    }
    if (num_tokens == 0) {
        return 0;
    }
    if (!residual || !weight || !bias || !branch_out || !post_out || !mix_out) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(ex->stream);
    const __half* res_h = reinterpret_cast<const __half*>(residual);
    __half* br_h = reinterpret_cast<__half*>(branch_out);
    if (streams == 2 && !fixed_identity) {
        warp34::launch_mhc_route<2, false>(
            ex, stream, res_h, weight, bias, br_h, post_out, mix_out, valid_token_mask,
            num_tokens, hidden_size, iterations, pre_scale);
    } else if (streams == 2 && fixed_identity) {
        warp34::launch_mhc_route<2, true>(
            ex, stream, res_h, weight, bias, br_h, post_out, mix_out, valid_token_mask,
            num_tokens, hidden_size, iterations, pre_scale);
    } else if (streams == 4 && !fixed_identity) {
        warp34::launch_mhc_route<4, false>(
            ex, stream, res_h, weight, bias, br_h, post_out, mix_out, valid_token_mask,
            num_tokens, hidden_size, iterations, pre_scale);
    } else if (streams == 4 && fixed_identity) {
        warp34::launch_mhc_route<4, true>(
            ex, stream, res_h, weight, bias, br_h, post_out, mix_out, valid_token_mask,
            num_tokens, hidden_size, iterations, pre_scale);
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

int warp34_mhc_merge_f16(
    const warp34_exec* ex,
    void* residual,
    const void* branch_out,
    const float* post_in,
    const float* mix_in,
    void* hidden_out,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int streams,
    int hidden_size) {
    if (!ex || num_tokens < 0 || hidden_size <= 0) {
        return -1;
    }
    if (num_tokens == 0) {
        return 0;
    }
    if (!residual || !branch_out || !post_in || !mix_in) {
        return -1;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(ex->stream);
    const bool vec8 =
        ((hidden_size & 7) == 0) &&
        ((((uintptr_t)residual | (uintptr_t)branch_out | (uintptr_t)hidden_out) & 15u) == 0);
    if (vec8) {
        const int h8 = hidden_size >> 3;
        dim3 grid((unsigned)num_tokens, (unsigned)((h8 + 255) / 256));
        if (streams == 2) {
            warp34::mhc_merge_vec8_f16_kernel<2><<<grid, 256, 0, stream>>>(
                reinterpret_cast<__half*>(residual),
                reinterpret_cast<const __half*>(branch_out),
                post_in,
                mix_in,
                reinterpret_cast<__half*>(hidden_out),
                valid_token_mask,
                num_tokens,
                hidden_size);
        } else if (streams == 4) {
            warp34::mhc_merge_vec8_f16_kernel<4><<<grid, 256, 0, stream>>>(
                reinterpret_cast<__half*>(residual),
                reinterpret_cast<const __half*>(branch_out),
                post_in,
                mix_in,
                reinterpret_cast<__half*>(hidden_out),
                valid_token_mask,
                num_tokens,
                hidden_size);
        } else {
            return -1;
        }
    } else {
        dim3 grid((unsigned)num_tokens, (unsigned)((hidden_size + 255) / 256));
        if (streams == 2) {
            warp34::mhc_merge_f16_kernel<2><<<grid, 256, 0, stream>>>(
                reinterpret_cast<__half*>(residual),
                reinterpret_cast<const __half*>(branch_out),
                post_in,
                mix_in,
                reinterpret_cast<__half*>(hidden_out),
                valid_token_mask,
                num_tokens,
                hidden_size);
        } else if (streams == 4) {
            warp34::mhc_merge_f16_kernel<4><<<grid, 256, 0, stream>>>(
                reinterpret_cast<__half*>(residual),
                reinterpret_cast<const __half*>(branch_out),
                post_in,
                mix_in,
                reinterpret_cast<__half*>(hidden_out),
                valid_token_mask,
                num_tokens,
                hidden_size);
        } else {
            return -1;
        }
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
