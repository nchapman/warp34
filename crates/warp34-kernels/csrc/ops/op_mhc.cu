// SenseNova-Loop Manifold-Constrained Hyper-Connections (mHC) CUDA Kernels.
// Reference: sensenova/SenseNova-Loop-9B `modeling_sensenova_loop.py` (`MHCRouter`, `sinkhorn`, `enter`, `leave`).
//   - Route + pre-mix: FP32 RMSNorm over [S * D] -> FP32 linear (weight [O, S*D], bias [O])
//     -> pre = sigmoid(logits[0..S]), post = 2 * sigmoid(logits[S..2S]),
//        mix = eye(S) if fixed_identity else sinkhorn(logits[2S..], iterations)
//     -> branch[t, d] = pre_scale * sum_s pre_h[s] * residual[t, s, d]
//   - Merge (+ optional leave): residual_new[t, i, d] = sum_j mix_h[i, j] * residual[t, j, d]
//                                                     + post_h[i] * branch_out[t, d]
//     If hidden_out != nullptr (leave at mhc.end - 1): hidden_out[t, d] = mean_i residual_new[t, i, d]
#include "../warp34_cuda.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace warp34 {

__device__ __forceinline__ float mhc_warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float mhc_block_reduce_sum(float val, float* s_warp) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = mhc_warp_reduce_sum(val);
    if (lane == 0) {
        s_warp[wid] = val;
    }
    __syncthreads();
    const int num_warps = blockDim.x >> 5;
    val = (threadIdx.x < num_warps) ? s_warp[lane] : 0.0f;
    if (wid == 0) {
        val = mhc_warp_reduce_sum(val);
        if (lane == 0) {
            s_warp[0] = val;
        }
    }
    __syncthreads();
    const float out = s_warp[0];
    __syncthreads();
    return out;
}

// 1 CTA per token, 256 threads. Supports S = 2 (O <= 8) and S = 4 (O <= 24).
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
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;

    __half* dst_branch = branch_out + (size_t)tok * hidden_size;
    float* dst_post = post_out + (size_t)tok * S;
    float* dst_mix = mix_out + (size_t)tok * (S * S);

    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) {
        for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
            dst_branch[d] = __float2half(0.0f);
        }
        if (threadIdx.x < S) {
            dst_post[threadIdx.x] = 0.0f;
        }
        if (threadIdx.x < S * S) {
            const int i = threadIdx.x / S;
            const int j = threadIdx.x % S;
            dst_mix[threadIdx.x] = (i == j) ? 1.0f : 0.0f;
        }
        return;
    }

    const int flat_dim = S * hidden_size;
    const __half* src = residual + (size_t)tok * flat_dim;

    __shared__ float s_warp[8];
    __shared__ float s_logits[OUT_DIM];
    __shared__ float s_pre[S];
    __shared__ float s_mix[S * S];

    // Pass 1: RMS over [S * D] in FP32.
    float sum_sq = 0.0f;
    for (int k = threadIdx.x; k < flat_dim; k += blockDim.x) {
        const float x = __half2float(src[k]);
        sum_sq += x * x;
    }
    sum_sq = mhc_block_reduce_sum(sum_sq, s_warp);
    const float inv_rms = rsqrtf(sum_sq / (float)flat_dim + 1e-6f);

    // Pass 2: FP32 linear projection `normalized @ weight^T + bias`.
    float acc[OUT_DIM];
#pragma unroll
    for (int o = 0; o < OUT_DIM; ++o) {
        acc[o] = 0.0f;
    }
    for (int k = threadIdx.x; k < flat_dim; k += blockDim.x) {
        const float xn = __half2float(src[k]) * inv_rms;
#pragma unroll
        for (int o = 0; o < OUT_DIM; ++o) {
            acc[o] = fmaf(xn, weight[(size_t)o * flat_dim + k], acc[o]);
        }
    }
#pragma unroll
    for (int o = 0; o < OUT_DIM; ++o) {
        const float sum = mhc_block_reduce_sum(acc[o], s_warp);
        if (threadIdx.x == 0) {
            s_logits[o] = sum + bias[o];
        }
    }
    __syncthreads();

    // Pass 3: sigmoid(pre), 2*sigmoid(post), and log-space Sinkhorn(mix) in FP32.
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const float p = 1.0f / (1.0f + expf(-s_logits[s]));
            // Match PyTorch `pre.to(residual.dtype)` rounding.
            s_pre[s] = __half2float(__float2half(p));
            dst_post[s] = 2.0f / (1.0f + expf(-s_logits[S + s]));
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
                s_mix[idx] = s_logits[2 * S + idx];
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
    __syncthreads();

    // Pass 4: Pre-mix residual streams into `branch_out[tok, d]`.
    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < S; ++s) {
            sum = fmaf(s_pre[s], __half2float(src[(size_t)s * hidden_size + d]), sum);
        }
        dst_branch[d] = __float2half(sum * pre_scale);
    }
}

// In-place residual stream mix + branch update, optionally fused with `leave` mean reduction
// into `hidden_out` when `hidden_out != nullptr`.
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
    if (!ex || !residual || !weight || !bias || !branch_out || !post_out || !mix_out) {
        return -1;
    }
    if (num_tokens <= 0 || hidden_size <= 0 || iterations < 1) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(ex->stream);
    if (streams == 2 && !fixed_identity) {
        warp34::mhc_route_and_pre_f16_kernel<2, false><<<(unsigned)num_tokens, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(residual), weight, bias,
            reinterpret_cast<__half*>(branch_out), post_out, mix_out, valid_token_mask,
            num_tokens, hidden_size, iterations, pre_scale);
    } else if (streams == 2 && fixed_identity) {
        warp34::mhc_route_and_pre_f16_kernel<2, true><<<(unsigned)num_tokens, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(residual), weight, bias,
            reinterpret_cast<__half*>(branch_out), post_out, mix_out, valid_token_mask,
            num_tokens, hidden_size, iterations, pre_scale);
    } else if (streams == 4 && !fixed_identity) {
        warp34::mhc_route_and_pre_f16_kernel<4, false><<<(unsigned)num_tokens, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(residual), weight, bias,
            reinterpret_cast<__half*>(branch_out), post_out, mix_out, valid_token_mask,
            num_tokens, hidden_size, iterations, pre_scale);
    } else if (streams == 4 && fixed_identity) {
        warp34::mhc_route_and_pre_f16_kernel<4, true><<<(unsigned)num_tokens, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(residual), weight, bias,
            reinterpret_cast<__half*>(branch_out), post_out, mix_out, valid_token_mask,
            num_tokens, hidden_size, iterations, pre_scale);
    } else {
        return -1;
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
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
    if (!ex || !residual || !branch_out || !post_in || !mix_in) return -1;
    if (num_tokens <= 0 || hidden_size <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(ex->stream);
    const unsigned col_blocks = (unsigned)((hidden_size + 255) / 256);
    if (streams == 2) {
        warp34::mhc_merge_f16_kernel<2><<<dim3((unsigned)num_tokens, col_blocks), 256, 0, stream>>>(
            reinterpret_cast<__half*>(residual),
            reinterpret_cast<const __half*>(branch_out),
            post_in,
            mix_in,
            reinterpret_cast<__half*>(hidden_out),
            valid_token_mask,
            num_tokens,
            hidden_size);
    } else if (streams == 4) {
        warp34::mhc_merge_f16_kernel<4><<<dim3((unsigned)num_tokens, col_blocks), 256, 0, stream>>>(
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
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
