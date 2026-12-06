// Qwen3.8-Flash-Next (qwen4_exp) Query-Sparse Attention (QSA) & Indexer CUDA Kernels.
// Reference: nvidia/qsa_indexer.py, nvidia/qsa.py, nvidia/ops/qsa.py, nvidia/ops/qsa_indexer.py
//   - Pre-indexer GemmaRMSNorm + partial interleaved NeoX mRoPE (head_dim=128, rotary_dim=64, [11,11,10])
//   - Paged raw key cache [num_pages, 16, 128] + 4:1 compressed key cache [num_pages, 4, 128]
//   - ReLU-sum MQA scoring + top-k block selector (k=64 blocks = 1024 tokens)
//   - Sparse paged GQA over selected blocks (FP16, Q8_0 272B/row, and TQ4 132B/row with Rademacher+WHT256)
//     with causal boundary masking & optional sigmoid output gate
#include "../warp34_cuda.h"
#include "../tq/tq4_codebook.cuh"
#include "hadamard_inline.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

extern "C" __device__ float __nv_sinf(float);
extern "C" __device__ float __nv_cosf(float);
extern "C" __device__ float __nv_powf(float, float);

namespace warp34 {

// Naturally 2-byte aligned (`__half d` + 64-byte `qs`); do NOT use `#pragma pack(push, 1)`
// here because 1-byte packing triggers a CUDA 13.0 `ptxas` peephole bug (`F2I.U8.F16.TRUNC.NTZ`)
// when storing the low byte of `__half d`.
struct qsa_block_tq4_0 {
    __half  d;
    uint8_t qs[64];
};
static_assert(sizeof(qsa_block_tq4_0) == 66, "qsa_block_tq4_0 must be 66 bytes");
static_assert(alignof(qsa_block_tq4_0) == 2, "qsa_block_tq4_0 must be 2-byte aligned");

struct qsa_block_q8_0_64 {
    float  d;
    int8_t qs[64];
};
static_assert(sizeof(qsa_block_q8_0_64) == 68, "qsa_block_q8_0_64 must be 68 bytes");
static_assert(alignof(qsa_block_q8_0_64) == 4, "qsa_block_q8_0_64 must be 4-byte aligned");

struct qsa_block_fp8_e4m3_256 {
    uint8_t qs[256];
    float   d0;
    float   d1;
};
static_assert(sizeof(qsa_block_fp8_e4m3_256) == 264, "qsa_block_fp8_e4m3_256 must be 264 bytes");
static_assert(alignof(qsa_block_fp8_e4m3_256) == 4, "qsa_block_fp8_e4m3_256 must be 4-byte aligned");

inline bool qsa_current_device_supports_fp8_kv() {
    warp34_device_props p{};
    if (warp34_get_current_device_props(&p) != 0) return false;
    return p.compute_major > 8 || (p.compute_major == 8 && p.compute_minor >= 9);
}

__device__ __forceinline__ float qsa_warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ void qsa_wht256_warp(float (&v)[8], int lane) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float val = v[j];
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
            float o = __shfl_xor_sync(0xffffffffu, val, h);
            val = (lane & h) ? (o - val) : (val + o);
        }
        v[j] = val;
    }
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
        float a = v[j], b = v[j + 1];
        v[j] = a + b;
        v[j + 1] = a - b;
    }
#pragma unroll
    for (int g = 0; g < 8; g += 4) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float a = v[g + i], b = v[g + i + 2];
            v[g + i] = a + b;
            v[g + i + 2] = a - b;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = v[i], b = v[i + 4];
        v[i] = (a + b) * 0.0625f;
        v[i + 4] = (a - b) * 0.0625f;
    }
}

// Grid: (num_tokens, q_heads + kv_heads), Block: 128 (1 thread per dim of head_dim=128).
__global__ void qsa_indexer_norm_rope_f16_kernel(
    const __half* __restrict__ qk_in,
    const __half* __restrict__ q_norm_weight,
    const __half* __restrict__ k_norm_weight,
    const int32_t* __restrict__ positions,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    const uint8_t* __restrict__ valid_token_mask,
    int num_tokens,
    int q_heads,
    int kv_heads,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    float eps,
    int mrope_s1,
    int mrope_s2,
    int pos_plane_stride) {
    const int tok = blockIdx.x;
    const int h = blockIdx.y;
    const int total_heads = q_heads + kv_heads;
    if (tok >= num_tokens || h >= total_heads) return;

    const bool is_q = (h < q_heads);
    __half* dst_head = is_q
        ? (q_out + ((size_t)tok * q_heads + h) * head_dim)
        : (k_out + ((size_t)tok * kv_heads + (h - q_heads)) * head_dim);

    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dst_head[d] = __float2half(0.0f);
        }
        return;
    }

    const __half* src_head = qk_in + ((size_t)tok * total_heads + h) * head_dim;
    if (!is_q) {
        // Upstream vLLM stores raw (pre-norm, pre-RoPE) keys in raw_key_cache;
        // k_layernorm + RoPE(first_position) are applied AFTER 4:1 mean-pooling.
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dst_head[d] = src_head[d];
        }
        return;
    }
    const __half* norm_w = q_norm_weight;

    __shared__ float s_warp[8];
    __shared__ float s_normed[128];

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v = __half2float(src_head[d]);
        sum_sq += v * v;
    }
    sum_sq = qsa_warp_reduce_sum(sum_sq);
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) s_warp[wid] = sum_sq;
    __syncthreads();
    const int num_warps = blockDim.x >> 5;
    sum_sq = (threadIdx.x < num_warps) ? s_warp[lane] : 0.0f;
    if (wid == 0) {
        sum_sq = qsa_warp_reduce_sum(sum_sq);
        if (lane == 0) s_warp[0] = sum_sq;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(s_warp[0] / (float)head_dim + eps);

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v = __half2float(src_head[d]) * inv_rms;
        const float w = 1.0f + __half2float(norm_w[d]);
        s_normed[d] = __half2float(__float2half(v * w));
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
        const float inv_freq =
            __fdiv_rn(1.0f, __nv_powf(rope_theta, (float)(2 * i) / (float)rotary_dim));
        const float angle = pos * inv_freq;
        float sin_a = __half2float(__float2half_rn(__nv_sinf(angle)));
        float cos_a = __half2float(__float2half_rn(__nv_cosf(angle)));

        const float x1 = s_normed[i];
        const float x2 = s_normed[i + half_rot];
        dst_head[i] = __float2half(x1 * cos_a - x2 * sin_a);
        dst_head[i + half_rot] = __float2half(x2 * cos_a + x1 * sin_a);
    }
    for (int d = rotary_dim + threadIdx.x; d < head_dim; d += blockDim.x) {
        dst_head[d] = __float2half(s_normed[d]);
    }
}

// Writes indexer keys [num_tokens, head_dim] into raw_k_cache [num_pages, 16, head_dim + 8]
// at write_slot_mapping[tok], and on group-leader slots (`slot & 3 == 0`) caches the 3-plane
// mRoPE coordinates of the group's first token in the 8-half metadata tail.
__global__ void qsa_indexer_write_raw_k_f16_kernel(
    const __half* __restrict__ k_in,
    __half* __restrict__ raw_k_cache,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ write_slot_mapping,
    const uint8_t* __restrict__ valid_token_mask,
    int num_tokens,
    int head_dim,
    int pos_plane_stride) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;
    const int32_t slot = write_slot_mapping[tok];
    if (slot < 0) return;

    const int raw_stride = head_dim + 8;
    const __half* src = k_in + (size_t)tok * head_dim;
    __half* dst = raw_k_cache + (size_t)slot * raw_stride;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        dst[d] = src[d];
    }
    if ((slot & 3) == 0 && positions != nullptr) {
        int32_t* meta = reinterpret_cast<int32_t*>(dst + head_dim);
        if (threadIdx.x < 3) {
            const int plane = (pos_plane_stride > 0) ? threadIdx.x : 0;
            meta[threadIdx.x] = positions[(size_t)plane * pos_plane_stride + tok];
        } else if (threadIdx.x == 3) {
            meta[3] = 0x51534130; // cached group-first coordinates valid marker
        }
    }
}

// Updates 4:1 compressed key cache [num_pages, 4, head_dim] from raw_k_cache [num_pages, 16, head_dim + 8]
// using a single writer per completed 4-token compressed group (`(slot & 3) == 3`):
//   1. Mean-pools the 4 raw keys in the sub-block: pooled = 0.25 * (v0 + v1 + v2 + v3)
//   2. Applies GemmaRMSNorm(k_norm_weight, eps) + partial mRoPE at the sub-block's cached first
//      mRoPE coordinates (matching upstream vLLM QSAIndexer.forward / _qsa_prepare_kernel).
__global__ void qsa_indexer_update_comp_k_f16_kernel(
    const __half* __restrict__ raw_k_cache,
    __half* __restrict__ comp_k_cache,
    const __half* __restrict__ k_norm_weight,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ write_slot_mapping,
    const uint8_t* __restrict__ valid_token_mask,
    int num_tokens,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    float eps,
    int mrope_s1,
    int mrope_s2,
    int pos_plane_stride) {
    const int tok = blockIdx.x;
    if (tok >= num_tokens) return;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;
    const int32_t slot = write_slot_mapping[tok];
    if (slot < 0) return;

    const int raw_stride = head_dim + 8;
    const int32_t sub_block = slot >> 2; // slot / 4
    const int32_t base_slot = sub_block << 2;
    const __half* raw_base = raw_k_cache + (size_t)base_slot * raw_stride;
    __half* comp_dst = comp_k_cache + (size_t)sub_block * head_dim;

    // Single writer per 4-token compressed group: only the CTA writing the 4th slot (`slot & 3 == 3`)
    // commits the compressed group into `comp_k_cache`.
    if ((slot & 3) != 3) {
        return;
    }

    if (k_norm_weight == nullptr || positions == nullptr) {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            const float v0 = __half2float(raw_base[0 * raw_stride + d]);
            const float v1 = __half2float(raw_base[1 * raw_stride + d]);
            const float v2 = __half2float(raw_base[2 * raw_stride + d]);
            const float v3 = __half2float(raw_base[3 * raw_stride + d]);
            comp_dst[d] = __float2half(0.25f * (v0 + v1 + v2 + v3));
        }
        return;
    }

    __shared__ float s_warp[8];
    __shared__ float s_normed[128];

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v0 = __half2float(raw_base[0 * raw_stride + d]);
        const float v1 = __half2float(raw_base[1 * raw_stride + d]);
        const float v2 = __half2float(raw_base[2 * raw_stride + d]);
        const float v3 = __half2float(raw_base[3 * raw_stride + d]);
        const float pooled = __half2float(__float2half(0.25f * (v0 + v1 + v2 + v3)));
        s_normed[d] = pooled;
        sum_sq += pooled * pooled;
    }
    sum_sq = qsa_warp_reduce_sum(sum_sq);
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) s_warp[wid] = sum_sq;
    __syncthreads();
    const int num_warps = blockDim.x >> 5;
    sum_sq = (threadIdx.x < num_warps) ? s_warp[lane] : 0.0f;
    if (wid == 0) {
        sum_sq = qsa_warp_reduce_sum(sum_sq);
        if (lane == 0) s_warp[0] = sum_sq;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(s_warp[0] / (float)head_dim + eps);

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float v = s_normed[d] * inv_rms;
        const float w = 1.0f + __half2float(k_norm_weight[d]);
        s_normed[d] = __half2float(__float2half(v * w));
    }
    __syncthreads();

    const int32_t* meta = reinterpret_cast<const int32_t*>(raw_base + head_dim);
    const bool has_cached_first = (meta[3] == 0x51534130);
    const int32_t offset_in_group = slot & 3;
    const int half_rot = rotary_dim / 2;
    for (int i = threadIdx.x; i < half_rot; i += blockDim.x) {
        int plane = 0;
        if ((i % 3) == 1 && i < mrope_s1 * 3) {
            plane = 1;
        } else if ((i % 3) == 2 && i < mrope_s2 * 3) {
            plane = 2;
        }
        const int eff_plane = (pos_plane_stride > 0) ? plane : 0;
        const float first_pos = has_cached_first
            ? (float)meta[eff_plane]
            : (float)(positions[(size_t)eff_plane * pos_plane_stride + tok] - offset_in_group);
        const float inv_freq =
            __fdiv_rn(1.0f, __nv_powf(rope_theta, (float)(2 * i) / (float)rotary_dim));
        const float angle = first_pos * inv_freq;
        float sin_a = __half2float(__float2half_rn(__nv_sinf(angle)));
        float cos_a = __half2float(__float2half_rn(__nv_cosf(angle)));

        const float x1 = s_normed[i];
        const float x2 = s_normed[i + half_rot];
        comp_dst[i] = __float2half(x1 * cos_a - x2 * sin_a);
        comp_dst[i + half_rot] = __float2half(x2 * cos_a + x1 * sin_a);
    }
    for (int d = rotary_dim + threadIdx.x; d < head_dim; d += blockDim.x) {
        comp_dst[d] = __float2half(s_normed[d]);
    }
}

// Shared helper: mean-pool 4 raw indexer keys, apply GemmaRMSNorm + partial mRoPE at the
// group's first-token coordinates, and commit one compressed key row into `comp_dst`.
// Assumes blockDim.x == 128 == head_dim.
__device__ __forceinline__ void qsa_commit_comp_group_f16(
    float v0,
    float v1,
    float v2,
    float v3,
    const __half* __restrict__ k_norm_weight,
    const int32_t* __restrict__ positions,
    const int32_t* s_meta,
    __half* __restrict__ comp_dst,
    float* s_warp,
    float* s_normed,
    int tok,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    float eps,
    int mrope_s1,
    int mrope_s2,
    int pos_plane_stride) {
    const int d = threadIdx.x;
    if (k_norm_weight == nullptr || positions == nullptr) {
        comp_dst[d] = __float2half(0.25f * (v0 + v1 + v2 + v3));
        return;
    }

    const float pooled = __half2float(__float2half(0.25f * (v0 + v1 + v2 + v3)));
    s_normed[d] = pooled;
    float sum_sq = qsa_warp_reduce_sum(pooled * pooled);
    const int lane = d & 31;
    const int wid = d >> 5;
    if (lane == 0) s_warp[wid] = sum_sq;
    __syncthreads();
    sum_sq = (d < 4) ? s_warp[lane] : 0.0f;
    if (wid == 0) {
        sum_sq = qsa_warp_reduce_sum(sum_sq);
        if (lane == 0) s_warp[0] = sum_sq;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(s_warp[0] / (float)head_dim + eps);

    const float v = s_normed[d] * inv_rms;
    const float w = 1.0f + __half2float(k_norm_weight[d]);
    s_normed[d] = __half2float(__float2half(v * w));
    __syncthreads();

    const bool has_cached_first = (s_meta[3] == 0x51534130);
    const int half_rot = rotary_dim / 2;
    if (d < half_rot) {
        int plane = 0;
        if ((d % 3) == 1 && d < mrope_s1 * 3) {
            plane = 1;
        } else if ((d % 3) == 2 && d < mrope_s2 * 3) {
            plane = 2;
        }
        const int eff_plane = (pos_plane_stride > 0) ? plane : 0;
        const float first_pos = has_cached_first
            ? (float)s_meta[eff_plane]
            : (float)(positions[(size_t)eff_plane * pos_plane_stride + tok] - 3);
        const float inv_freq =
            __fdiv_rn(1.0f, __nv_powf(rope_theta, (float)(2 * d) / (float)rotary_dim));
        const float angle = first_pos * inv_freq;
        float sin_a = __half2float(__float2half_rn(__nv_sinf(angle)));
        float cos_a = __half2float(__float2half_rn(__nv_cosf(angle)));

        const float x1 = s_normed[d];
        const float x2 = s_normed[d + half_rot];
        comp_dst[d] = __float2half(x1 * cos_a - x2 * sin_a);
        comp_dst[d + half_rot] = __float2half(x2 * cos_a + x1 * sin_a);
    } else if (d >= rotary_dim) {
        comp_dst[d] = __float2half(s_normed[d]);
    }
}

__device__ __forceinline__ void qsa_store_ring_state_f16(
    __half* __restrict__ raw_k_state_pool,
    int dst_slot,
    int head_dim,
    const float* s_hist,
    const int32_t* s_meta) {
    const int d = threadIdx.x;
    const int raw_stride = head_dim + 8;
    __half* dst = raw_k_state_pool + (size_t)dst_slot * 3 * raw_stride;
    dst[0 * raw_stride + d] = __float2half(s_hist[0 * 128 + d]);
    dst[1 * raw_stride + d] = __float2half(s_hist[1 * 128 + d]);
    dst[2 * raw_stride + d] = __float2half(s_hist[2 * 128 + d]);
    if (d < 4) {
        int32_t* meta = reinterpret_cast<int32_t*>(dst + head_dim);
        meta[d] = s_meta[d];
    }
}

// Per-state-slot QSA raw-key ring update (sequential per request; used for decode, batched decode,
// MTP/DFlash2 speculative verify with per-token `spec_state_indices` snapshots, and short prefills).
// Grid: (num_reqs,), Block: 128 (1 thread per dim of head_dim=128).
// History lives in shared memory and batch pointers are passed directly so extern trig/pow calls
// in `qsa_commit_comp_group_f16` spill 0 bytes to local/stack memory.
__global__ void qsa_indexer_update_ring_seq_f16_kernel(
    const __half* __restrict__ k_in,
    __half* __restrict__ raw_k_state_pool,
    __half* __restrict__ comp_k_cache,
    const __half* __restrict__ k_norm_weight,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ write_slot_mapping,
    const uint8_t* __restrict__ valid_token_mask,
    int num_reqs,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_in_indices,
    const int32_t* __restrict__ state_out_indices,
    const uint8_t* __restrict__ has_initial_state,
    const int32_t* __restrict__ spec_state_indices,
    int max_verify_tokens,
    const int32_t* __restrict__ checkpoint_dst_indices,
    const int32_t* __restrict__ checkpoint_token_offsets,
    int max_checkpoints_per_req,
    const uint8_t* __restrict__ valid_req_mask,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    float eps,
    int mrope_s1,
    int mrope_s2,
    int pos_plane_stride) {
    const int req = blockIdx.x;
    const int d = threadIdx.x;
    if (req >= num_reqs || d >= head_dim) return;
    if (valid_req_mask != nullptr && valid_req_mask[req] == 0) return;

    const int q_start = query_start_loc[req];
    const int q_end = query_start_loc[req + 1];
    const int seq_len = q_end - q_start;
    if (seq_len <= 0) return;

    const int state_in = (state_in_indices != nullptr) ? state_in_indices[req] : -1;
    const int state_out =
        (state_out_indices != nullptr) ? state_out_indices[req] : state_in;
    const bool has_init =
        (has_initial_state != nullptr) && (has_initial_state[req] != 0) && (state_in >= 0);

    const int raw_stride = head_dim + 8;
    __shared__ float s_warp[8];
    __shared__ float s_normed[128];
    __shared__ float s_hist[3 * 128];
    __shared__ int32_t s_meta[4];

    if (has_init) {
        const __half* src = raw_k_state_pool + (size_t)state_in * 3 * raw_stride;
        s_hist[0 * 128 + d] = __half2float(src[0 * raw_stride + d]);
        s_hist[1 * 128 + d] = __half2float(src[1 * raw_stride + d]);
        s_hist[2 * 128 + d] = __half2float(src[2 * raw_stride + d]);
        if (d < 4) {
            const int32_t* meta = reinterpret_cast<const int32_t*>(src + head_dim);
            s_meta[d] = meta[d];
        }
    } else {
        s_hist[0 * 128 + d] = 0.0f;
        s_hist[1 * 128 + d] = 0.0f;
        s_hist[2 * 128 + d] = 0.0f;
        if (d < 4) s_meta[d] = 0;
    }
    __syncthreads();

    for (int t = 0; t < seq_len; ++t) {
        const int tok = q_start + t;
        const bool tok_valid =
            (valid_token_mask == nullptr || valid_token_mask[tok] != 0);
        const int32_t slot = tok_valid ? write_slot_mapping[tok] : -1;
        if (slot >= 0) {
            const float kv = __half2float(k_in[(size_t)tok * head_dim + d]);
            const int g = slot & 3;
            if (g == 0) {
                s_hist[0 * 128 + d] = kv;
                if (positions != nullptr) {
                    if (d < 3) {
                        const int plane = (pos_plane_stride > 0) ? d : 0;
                        s_meta[d] = positions[(size_t)plane * pos_plane_stride + tok];
                    } else if (d == 3) {
                        s_meta[3] = 0x51534130;
                    }
                } else if (d == 3) {
                    s_meta[3] = 0;
                }
                __syncthreads();
            } else if (g == 1) {
                s_hist[1 * 128 + d] = kv;
            } else if (g == 2) {
                s_hist[2 * 128 + d] = kv;
            } else {
                const int32_t sub_block = slot >> 2;
                __half* comp_dst = comp_k_cache + (size_t)sub_block * head_dim;
                qsa_commit_comp_group_f16(
                    s_hist[0 * 128 + d],
                    s_hist[1 * 128 + d],
                    s_hist[2 * 128 + d],
                    kv,
                    k_norm_weight,
                    positions,
                    s_meta,
                    comp_dst,
                    s_warp,
                    s_normed,
                    tok,
                    head_dim,
                    rotary_dim,
                    rope_theta,
                    eps,
                    mrope_s1,
                    mrope_s2,
                    pos_plane_stride);
                __syncthreads();
            }
        }

        if (spec_state_indices != nullptr && max_verify_tokens > 0 && t < max_verify_tokens) {
            const int spec_slot = spec_state_indices[req * max_verify_tokens + t];
            if (spec_slot >= 0) {
                qsa_store_ring_state_f16(raw_k_state_pool, spec_slot, head_dim, s_hist, s_meta);
            }
        }
        if (checkpoint_dst_indices != nullptr && checkpoint_token_offsets != nullptr &&
            max_checkpoints_per_req > 0) {
            for (int e = 0; e < max_checkpoints_per_req; ++e) {
                const int trig_off =
                    checkpoint_token_offsets[req * max_checkpoints_per_req + e];
                if (trig_off == t + 1) {
                    const int chk_slot =
                        checkpoint_dst_indices[req * max_checkpoints_per_req + e];
                    if (chk_slot >= 0) {
                        qsa_store_ring_state_f16(
                            raw_k_state_pool, chk_slot, head_dim, s_hist, s_meta);
                    }
                }
            }
        }
    }

    if (spec_state_indices == nullptr && state_out >= 0) {
        qsa_store_ring_state_f16(raw_k_state_pool, state_out, head_dim, s_hist, s_meta);
    }
}

// Parallel prefill phase 1: commit every completed 4-token compressed group directly from `k_in`
// (and `raw_k_state_pool[state_in]` for the at-most-1 boundary group spanning the prior chunk).
// Grid: (num_tokens,), Block: 128.
__global__ void qsa_indexer_update_ring_prefill_comp_f16_kernel(
    const __half* __restrict__ k_in,
    const __half* __restrict__ raw_k_state_pool,
    __half* __restrict__ comp_k_cache,
    const __half* __restrict__ k_norm_weight,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ write_slot_mapping,
    const uint8_t* __restrict__ valid_token_mask,
    int num_reqs,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_in_indices,
    const uint8_t* __restrict__ has_initial_state,
    const uint8_t* __restrict__ valid_req_mask,
    int num_tokens,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    float eps,
    int mrope_s1,
    int mrope_s2,
    int pos_plane_stride) {
    const int tok = blockIdx.x;
    const int d = threadIdx.x;
    if (tok >= num_tokens || d >= head_dim) return;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) return;
    const int32_t slot = write_slot_mapping[tok];
    if (slot < 0 || (slot & 3) != 3) return;

    // Binary search `req` in `[0, num_reqs)` such that query_start_loc[req] <= tok < [req+1].
    int lo = 0;
    int hi = num_reqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (query_start_loc[mid] <= tok) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const int req = lo;
    if (req >= num_reqs) return;
    if (valid_req_mask != nullptr && valid_req_mask[req] == 0) return;

    const int q_start = query_start_loc[req];
    const int q_end = query_start_loc[req + 1];
    if (tok < q_start || tok >= q_end) return;
    const int t = tok - q_start;

    const int state_in = (state_in_indices != nullptr) ? state_in_indices[req] : -1;
    const bool has_init =
        (has_initial_state != nullptr) && (has_initial_state[req] != 0) && (state_in >= 0);
    const int raw_stride = head_dim + 8;
    const __half* raw_in =
        has_init ? (raw_k_state_pool + (size_t)state_in * 3 * raw_stride) : nullptr;

    const float v0 = (t >= 3)
        ? __half2float(k_in[(size_t)(tok - 3) * head_dim + d])
        : (raw_in != nullptr ? __half2float(raw_in[0 * raw_stride + d]) : 0.0f);
    const float v1 = (t >= 2)
        ? __half2float(k_in[(size_t)(tok - 2) * head_dim + d])
        : (raw_in != nullptr ? __half2float(raw_in[1 * raw_stride + d]) : 0.0f);
    const float v2 = (t >= 1)
        ? __half2float(k_in[(size_t)(tok - 1) * head_dim + d])
        : (raw_in != nullptr ? __half2float(raw_in[2 * raw_stride + d]) : 0.0f);
    const float v3 = __half2float(k_in[(size_t)tok * head_dim + d]);

    __shared__ float s_warp[8];
    __shared__ float s_normed[128];
    __shared__ int32_t s_meta[4];
    if (d < 4) {
        if (t >= 3 && positions != nullptr) {
            if (d < 3) {
                const int plane = (pos_plane_stride > 0) ? d : 0;
                s_meta[d] = positions[(size_t)plane * pos_plane_stride + (tok - 3)];
            } else {
                s_meta[3] = 0x51534130;
            }
        } else if (t < 3 && raw_in != nullptr) {
            const int32_t* meta = reinterpret_cast<const int32_t*>(raw_in + head_dim);
            s_meta[d] = meta[d];
        } else {
            s_meta[d] = 0;
        }
    }
    __syncthreads();

    const int32_t sub_block = slot >> 2;
    __half* comp_dst = comp_k_cache + (size_t)sub_block * head_dim;
    qsa_commit_comp_group_f16(
        v0,
        v1,
        v2,
        v3,
        k_norm_weight,
        positions,
        s_meta,
        comp_dst,
        s_warp,
        s_normed,
        tok,
        head_dim,
        rotary_dim,
        rope_theta,
        eps,
        mrope_s1,
        mrope_s2,
        pos_plane_stride);
}

// Parallel prefill phase 2: commit each request's incomplete trailing 1..3 raw keys into
// `raw_k_state_pool[state_out]` (and any non-4-aligned `checkpoint_dst_indices`).
// Runs strictly after phase 1 on the same stream, so `state_in == state_out` has no hazard.
// Grid: (batch.num_reqs,), Block: 128.
__global__ void qsa_indexer_update_ring_prefill_tail_f16_kernel(
    const __half* __restrict__ k_in,
    __half* __restrict__ raw_k_state_pool,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ write_slot_mapping,
    const uint8_t* __restrict__ valid_token_mask,
    warp34_gdn_batch batch,
    int head_dim,
    int pos_plane_stride) {
    const int req = blockIdx.x;
    const int d = threadIdx.x;
    if (req >= batch.num_reqs || d >= head_dim) return;
    if (batch.valid_req_mask != nullptr && batch.valid_req_mask[req] == 0) return;

    const int q_start = batch.query_start_loc[req];
    const int q_end = batch.query_start_loc[req + 1];
    const int seq_len = q_end - q_start;
    if (seq_len <= 0) return;

    const int state_in = (batch.state_in_indices != nullptr) ? batch.state_in_indices[req] : -1;
    const int state_out =
        (batch.state_out_indices != nullptr) ? batch.state_out_indices[req] : state_in;
    const bool has_init =
        (batch.has_initial_state != nullptr) && (batch.has_initial_state[req] != 0) &&
        (state_in >= 0);
    const int raw_stride = head_dim + 8;
    const __half* raw_in =
        has_init ? (raw_k_state_pool + (size_t)state_in * 3 * raw_stride) : nullptr;

    auto commit_tail = [&](int end_len, int dst_slot) {
        if (dst_slot < 0 || end_len <= 0) return;
        int last_t = -1;
        int32_t last_slot = -1;
        for (int t = end_len - 1; t >= 0 && t >= end_len - 4; --t) {
            const int tok = q_start + t;
            if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) continue;
            const int32_t s = write_slot_mapping[tok];
            if (s >= 0) {
                last_t = t;
                last_slot = s;
                break;
            }
        }
        if (last_t < 0) return;
        const int rem = (last_slot & 3) + 1;
        if (rem >= 4) return; // Last 4-token group is complete; no pending raw keys.

        __half* dst = raw_k_state_pool + (size_t)dst_slot * 3 * raw_stride;
        for (int g = 0; g < rem; ++g) {
            const int src_t = last_t - (rem - 1 - g);
            if (src_t >= 0) {
                const int src_tok = q_start + src_t;
                dst[g * raw_stride + d] = k_in[(size_t)src_tok * head_dim + d];
                if (g == 0 && d < 4) {
                    int32_t* meta = reinterpret_cast<int32_t*>(dst + head_dim);
                    if (positions != nullptr) {
                        if (d < 3) {
                            const int plane = (pos_plane_stride > 0) ? d : 0;
                            meta[d] = positions[(size_t)plane * pos_plane_stride + src_tok];
                        } else {
                            meta[3] = 0x51534130;
                        }
                    } else {
                        meta[d] = 0;
                    }
                }
            } else if (raw_in != nullptr && dst_slot != state_in) {
                dst[g * raw_stride + d] = raw_in[g * raw_stride + d];
                if (g == 0 && d < 4) {
                    const int32_t* src_meta = reinterpret_cast<const int32_t*>(raw_in + head_dim);
                    int32_t* dst_meta = reinterpret_cast<int32_t*>(dst + head_dim);
                    dst_meta[d] = src_meta[d];
                }
            }
        }
    };

    if (batch.checkpoint_dst_indices != nullptr && batch.checkpoint_token_offsets != nullptr &&
        batch.max_checkpoints_per_req > 0) {
        for (int e = 0; e < batch.max_checkpoints_per_req; ++e) {
            const int trig_off =
                batch.checkpoint_token_offsets[req * batch.max_checkpoints_per_req + e];
            const int chk_slot =
                batch.checkpoint_dst_indices[req * batch.max_checkpoints_per_req + e];
            if (trig_off > 0 && trig_off <= seq_len && chk_slot >= 0) {
                commit_tail(trig_off, chk_slot);
            }
        }
    }
    if (state_out >= 0) {
        commit_tail(seq_len, state_out);
    }
}

__device__ __forceinline__ bool qsa_cand_better(
    float sc_a,
    int32_t blk_a,
    float sc_b,
    int32_t blk_b) {
    if (blk_a < 0) return false;
    if (blk_b < 0) return true;
    return (sc_a > sc_b) || (sc_a == sc_b && blk_a < blk_b);
}

// Parallel 512-element bitonic merge step in descending `qsa_cand_better` order across 256 threads.
__device__ __forceinline__ void qsa_bitonic_merge_512_desc(
    float* s_sc,
    int32_t* s_blk,
    int tid) {
#pragma unroll
    for (int j = 256; j > 0; j >>= 1) {
        const int low = tid & (j - 1);
        const int ix = ((tid - low) << 1) + low;
        const int iy = ix ^ j;
        const float sa = s_sc[ix];
        const float sb = s_sc[iy];
        const int32_t ba = s_blk[ix];
        const int32_t bb = s_blk[iy];
        if (qsa_cand_better(sb, bb, sa, ba)) {
            s_sc[ix] = sb;
            s_blk[ix] = bb;
            s_sc[iy] = sa;
            s_blk[iy] = ba;
        }
        __syncthreads();
    }
}

// Parallel 512-element bitonic sort in descending `qsa_cand_better` order across 256 threads.
__device__ __forceinline__ void qsa_bitonic_sort_512_desc(
    float* s_sc,
    int32_t* s_blk,
    int tid) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low = tid & (j - 1);
            const int ix = ((tid - low) << 1) + low;
            const int iy = ix ^ j;
            const bool desc = ((ix & k) == 0);
            const float sa = s_sc[ix];
            const float sb = s_sc[iy];
            const int32_t ba = s_blk[ix];
            const int32_t bb = s_blk[iy];
            const bool swap = desc
                ? qsa_cand_better(sb, bb, sa, ba)
                : qsa_cand_better(sa, ba, sb, bb);
            if (swap) {
                s_sc[ix] = sb;
                s_blk[ix] = bb;
                s_sc[iy] = sa;
                s_blk[iy] = ba;
            }
            __syncthreads();
        }
    }
}

// Parallel 512-element bitonic sort in ascending int32 order across 256 threads.
__device__ __forceinline__ void qsa_bitonic_sort_512_i32_asc(
    int32_t* s_blk,
    int tid) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low = tid & (j - 1);
            const int ix = ((tid - low) << 1) + low;
            const int iy = ix ^ j;
            const bool asc = ((ix & k) == 0);
            const int32_t ba = s_blk[ix];
            const int32_t bb = s_blk[iy];
            if (asc ? (ba > bb) : (ba < bb)) {
                s_blk[ix] = bb;
                s_blk[iy] = ba;
            }
            __syncthreads();
        }
    }
}

// Selects up to `select_k_blocks` 4-token compressed groups per query token using the QSA Indexer:
//   - Each entry in `out_selected_logical_blocks` is a logical 4-token group index `g` (covering tokens `4*g .. 4*g+4`).
//   - Each entry in `out_selected_phys_blocks` is the resolved physical 4-token group index
//     `phys_page * (block_size / 4) + (g % (block_size / 4))`.
//   - If all valid 4-token groups fit within `select_k_blocks` (and completed groups <= 512): selects all `0..num_valid_groups`.
//   - Otherwise: scores completed 4-token groups in 512-group batches across 8 warps (256 threads),
//     maintains the exact top-`need_mid` groups via parallel bitonic merge in shared memory, sorts the selected
//     logical group indices ascending in parallel, and appends any incomplete causal tail group.
// Grid: num_tokens, Block: 256.
__global__ void qsa_select_blocks_f16_kernel(
    const __half* __restrict__ q_indexer,
    const __half* __restrict__ comp_k_cache,
    warp34_attention_batch batch,
    int32_t* __restrict__ out_selected_phys_blocks,
    int32_t* __restrict__ out_selected_logical_blocks,
    int32_t* __restrict__ out_num_selected_blocks,
    int32_t* __restrict__ out_token_seq_pos,
    int q_heads,
    int head_dim,
    int block_size,
    int select_k_blocks,
    int sink_blocks,
    int recent_blocks) {
    const int tok = blockIdx.x;
    if (tok >= batch.total_tokens) return;

    int32_t* dst_phys = out_selected_phys_blocks + (size_t)tok * select_k_blocks;
    int32_t* dst_log = out_selected_logical_blocks + (size_t)tok * select_k_blocks;

    if (batch.valid_token_mask != nullptr && batch.valid_token_mask[tok] == 0) {
        if (threadIdx.x == 0) {
            out_num_selected_blocks[tok] = 0;
            out_token_seq_pos[tok] = 0;
        }
        for (int i = threadIdx.x; i < select_k_blocks; i += blockDim.x) {
            dst_phys[i] = -1;
            dst_log[i] = -1;
        }
        return;
    }

    // Locate request owning `tok`.
    int req = -1;
    for (int r = 0; r < batch.num_reqs; ++r) {
        if (tok >= batch.query_start_loc[r] && tok < batch.query_start_loc[r + 1]) {
            req = r;
            break;
        }
    }
    if (req < 0 || (batch.valid_req_mask != nullptr && batch.valid_req_mask[req] == 0)) {
        if (threadIdx.x == 0) {
            out_num_selected_blocks[tok] = 0;
            out_token_seq_pos[tok] = 0;
        }
        for (int i = threadIdx.x; i < select_k_blocks; i += blockDim.x) {
            dst_phys[i] = -1;
            dst_log[i] = -1;
        }
        return;
    }
    const int q_start = batch.query_start_loc[req];
    const int ctx_before = (batch.context_lens_before != nullptr) ? batch.context_lens_before[req] : 0;
    const int token_pos = ctx_before + (tok - q_start);
    const int groups_per_page = block_size >> 2;
    const int num_comp_groups = (token_pos + 1) >> 2;
    const bool has_tail_group = ((token_pos + 1) & 3) != 0;
    const int num_valid_groups = num_comp_groups + (has_tail_group ? 1 : 0);
    const int32_t* req_block_table = batch.block_tables + (size_t)req * batch.max_blocks_per_req;

    if (threadIdx.x == 0) {
        out_token_seq_pos[tok] = token_pos;
    }

    const int max_comp = (select_k_blocks > 512) ? 512 : select_k_blocks;
    if (num_valid_groups <= select_k_blocks && num_comp_groups <= max_comp) {
        if (threadIdx.x == 0) {
            out_num_selected_blocks[tok] = num_valid_groups;
        }
        for (int g = threadIdx.x; g < select_k_blocks; g += blockDim.x) {
            if (g < num_valid_groups) {
                const int32_t phys_page = req_block_table[g / groups_per_page];
                const int sub_group = g % groups_per_page;
                dst_phys[g] = (phys_page >= 0) ? (phys_page * groups_per_page + sub_group) : -1;
                dst_log[g] = g;
            } else {
                dst_phys[g] = -1;
                dst_log[g] = -1;
            }
        }
        return;
    }

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5; // 8 warps

    // Cache q_indexer[tok, 0..3, lane*4 .. lane*4+3] directly in registers (16 FP32 regs,
    // zero shared-memory reads in the inner scoring loop).
    const __half* q_tok = q_indexer + (size_t)tok * q_heads * head_dim;
    float q_reg[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        if (h < q_heads) {
            const uint2 q_u2 = reinterpret_cast<const uint2*>(q_tok + (size_t)h * head_dim)[lane];
            const __half2 h0 = *reinterpret_cast<const __half2*>(&q_u2.x);
            const __half2 h1 = *reinterpret_cast<const __half2*>(&q_u2.y);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            q_reg[h][0] = f0.x;
            q_reg[h][1] = f0.y;
            q_reg[h][2] = f1.x;
            q_reg[h][3] = f1.y;
        } else {
            q_reg[h][0] = 0.0f;
            q_reg[h][1] = 0.0f;
            q_reg[h][2] = 0.0f;
            q_reg[h][3] = 0.0f;
        }
    }

    __shared__ float s_top_sc[512];
    __shared__ int32_t s_top_blk[512];
    __shared__ float s_cand_sc[512];
    __shared__ int32_t s_cand_blk[512];

    s_top_sc[tid] = -FLT_MAX;
    s_top_blk[tid] = -1;
    s_top_sc[tid + 256] = -FLT_MAX;
    s_top_blk[tid + 256] = -1;
    __syncthreads();

    const float scale = rsqrtf((float)head_dim);
    const int comp_budget = has_tail_group
        ? ((select_k_blocks - 1 < max_comp) ? (select_k_blocks - 1) : max_comp)
        : max_comp;

    // Candidate middle completed groups are in [mid_start, mid_end).
    const int mid_start = (sink_blocks < num_comp_groups) ? sink_blocks : num_comp_groups;
    const int mid_end = ((num_comp_groups - recent_blocks) > mid_start)
        ? (num_comp_groups - recent_blocks)
        : mid_start;
    const int num_forced = mid_start + (num_comp_groups - mid_end);
    int need_mid = (comp_budget > num_forced) ? (comp_budget - num_forced) : 0;
    if (need_mid > 512) need_mid = 512;

    if (need_mid > 0 && mid_end > mid_start) {
        for (int chunk_base = mid_start; chunk_base < mid_end; chunk_base += 512) {
            const int rem = mid_end - chunk_base;
            const int chunk_cnt = (rem < 512) ? rem : 512;
            const bool is_first_chunk = (chunk_base == mid_start);
            float* dst_sc = is_first_chunk ? s_top_sc : s_cand_sc;
            int32_t* dst_blk = is_first_chunk ? s_top_blk : s_cand_blk;

            // 8 warps score up to 512 groups in 64 warp steps without inner barriers.
            // Each warp loads 128 halfs via 1 coalesced 64-bit `uint2` load per lane.
            for (int c_off = wid; c_off < chunk_cnt; c_off += num_warps) {
                const int g = chunk_base + c_off;
                float grp_score = -FLT_MAX;
                const int32_t phys_page = req_block_table[g / groups_per_page];
                const int sub_group = g % groups_per_page;
                if (phys_page >= 0) {
                    const __half* ck =
                        comp_k_cache + ((size_t)phys_page * groups_per_page + sub_group) * head_dim;
                    const uint2 kv_u2 = reinterpret_cast<const uint2*>(ck)[lane];
                    const __half2 kh0 = *reinterpret_cast<const __half2*>(&kv_u2.x);
                    const __half2 kh1 = *reinterpret_cast<const __half2*>(&kv_u2.y);
                    const float2 kf0 = __half22float2(kh0);
                    const float2 kf1 = __half22float2(kh1);
                    float sum_relu = 0.0f;
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const float dot = fmaf(
                            q_reg[h][0],
                            kf0.x,
                            fmaf(q_reg[h][1], kf0.y, fmaf(q_reg[h][2], kf1.x, q_reg[h][3] * kf1.y)));
                        const float logit = qsa_warp_reduce_sum(dot);
                        sum_relu += fmaxf(logit, 0.0f);
                    }
                    grp_score = sum_relu * scale;
                }
                if (lane == 0) {
                    dst_sc[c_off] = grp_score;
                    dst_blk[c_off] = g;
                }
            }

            if (is_first_chunk) {
                __syncthreads();
                qsa_bitonic_sort_512_desc(s_top_sc, s_top_blk, tid);
            } else {
                if (tid >= chunk_cnt) {
                    s_cand_sc[tid] = -FLT_MAX;
                    s_cand_blk[tid] = -1;
                }
                if (tid + 256 >= chunk_cnt) {
                    s_cand_sc[tid + 256] = -FLT_MAX;
                    s_cand_blk[tid + 256] = -1;
                }
                __syncthreads();

                const float thresh_sc = s_top_sc[need_mid - 1];
                const int32_t thresh_blk = s_top_blk[need_mid - 1];
                const bool b0 =
                    qsa_cand_better(s_cand_sc[tid], s_cand_blk[tid], thresh_sc, thresh_blk);
                const bool b1 = qsa_cand_better(
                    s_cand_sc[tid + 256], s_cand_blk[tid + 256], thresh_sc, thresh_blk);
                if (__syncthreads_or(b0 || b1)) {
                    qsa_bitonic_sort_512_desc(s_cand_sc, s_cand_blk, tid);
#pragma unroll
                    for (int half_idx = 0; half_idx < 512; half_idx += 256) {
                        const int i = tid + half_idx;
                        const int mirror = 511 - i;
                        if (qsa_cand_better(
                                s_cand_sc[mirror], s_cand_blk[mirror], s_top_sc[i], s_top_blk[i])) {
                            s_top_sc[i] = s_cand_sc[mirror];
                            s_top_blk[i] = s_cand_blk[mirror];
                        }
                    }
                    __syncthreads();
                    qsa_bitonic_merge_512_desc(s_top_sc, s_top_blk, tid);
                }
            }
        }
    }

    // Mask entries beyond `need_mid` (or invalid `< 0`) to INT32_MAX and sort ascending by logical group index.
#pragma unroll
    for (int half_idx = 0; half_idx < 512; half_idx += 256) {
        const int i = tid + half_idx;
        if (i >= need_mid || s_top_blk[i] < 0) {
            s_top_blk[i] = 0x7fffffff;
        }
    }
    __syncthreads();
    if (need_mid > 0 && mid_end > mid_start) {
        qsa_bitonic_sort_512_i32_asc(s_top_blk, tid);
    }

    const int avail_mid = (mid_end > mid_start) ? (mid_end - mid_start) : 0;
    const int valid_mid = (need_mid < avail_mid) ? need_mid : avail_mid;
    const int prefix_cnt = (mid_start < comp_budget) ? mid_start : comp_budget;
    const int rem_after_prefix = comp_budget - prefix_cnt;
    const int mid_cnt = (valid_mid < rem_after_prefix) ? valid_mid : rem_after_prefix;
    const int rem_after_mid = rem_after_prefix - mid_cnt;
    const int suffix_avail = num_comp_groups - mid_end;
    const int suffix_cnt = (suffix_avail < rem_after_mid) ? suffix_avail : rem_after_mid;
    const int comp_out = prefix_cnt + mid_cnt + suffix_cnt;
    const int total_out =
        (has_tail_group && comp_out < select_k_blocks) ? (comp_out + 1) : comp_out;

    if (tid == 0) {
        out_num_selected_blocks[tok] = total_out;
    }

    for (int out_idx = tid; out_idx < select_k_blocks; out_idx += blockDim.x) {
        if (out_idx < total_out) {
            int32_t g;
            if (out_idx < prefix_cnt) {
                g = out_idx;
            } else if (out_idx < prefix_cnt + mid_cnt) {
                g = s_top_blk[out_idx - prefix_cnt];
            } else if (out_idx < comp_out) {
                g = mid_end + (out_idx - prefix_cnt - mid_cnt);
            } else {
                g = num_comp_groups;
            }
            const int32_t phys_page = req_block_table[g / groups_per_page];
            dst_log[out_idx] = g;
            dst_phys[out_idx] =
                (phys_page >= 0) ? (phys_page * groups_per_page + (g % groups_per_page)) : -1;
        } else {
            dst_log[out_idx] = -1;
            dst_phys[out_idx] = -1;
        }
    }
}

// Split-B decode stage 1 for `qsa_select_blocks_f16`: distributes the middle-group scan across
// `num_splits` CTAs per token so small-T decode (`total_tokens <= 16`) saturates SMs at long
// context instead of stalling on 2..8 CTAs.
// Grid: (total_tokens, num_splits), Block: 256.
__global__ void qsa_select_blocks_split_f16_kernel(
    const __half* __restrict__ q_indexer,
    const __half* __restrict__ comp_k_cache,
    warp34_attention_batch batch,
    int32_t* __restrict__ out_selected_phys_blocks,
    int32_t* __restrict__ out_selected_logical_blocks,
    int32_t* __restrict__ out_num_selected_blocks,
    int32_t* __restrict__ out_token_seq_pos,
    float* __restrict__ partial_sc,
    int32_t* __restrict__ partial_blk,
    int q_heads,
    int head_dim,
    int block_size,
    int select_k_blocks,
    int sink_blocks,
    int recent_blocks,
    int num_splits) {
    const int tok = blockIdx.x;
    const int split_idx = blockIdx.y;
    if (tok >= batch.total_tokens || split_idx >= num_splits) return;

    int32_t* dst_phys = out_selected_phys_blocks + (size_t)tok * select_k_blocks;
    int32_t* dst_log = out_selected_logical_blocks + (size_t)tok * select_k_blocks;

    if (batch.valid_token_mask != nullptr && batch.valid_token_mask[tok] == 0) {
        if (split_idx == 0) {
            if (threadIdx.x == 0) {
                out_num_selected_blocks[tok] = 0;
                out_token_seq_pos[tok] = 0;
            }
            for (int i = threadIdx.x; i < select_k_blocks; i += blockDim.x) {
                dst_phys[i] = -1;
                dst_log[i] = -1;
            }
        }
        return;
    }

    int req = -1;
    for (int r = 0; r < batch.num_reqs; ++r) {
        if (tok >= batch.query_start_loc[r] && tok < batch.query_start_loc[r + 1]) {
            req = r;
            break;
        }
    }
    if (req < 0 || (batch.valid_req_mask != nullptr && batch.valid_req_mask[req] == 0)) {
        if (split_idx == 0) {
            if (threadIdx.x == 0) {
                out_num_selected_blocks[tok] = 0;
                out_token_seq_pos[tok] = 0;
            }
            for (int i = threadIdx.x; i < select_k_blocks; i += blockDim.x) {
                dst_phys[i] = -1;
                dst_log[i] = -1;
            }
        }
        return;
    }

    const int q_start = batch.query_start_loc[req];
    const int ctx_before = (batch.context_lens_before != nullptr) ? batch.context_lens_before[req] : 0;
    const int token_pos = ctx_before + (tok - q_start);
    const int groups_per_page = block_size >> 2;
    const int num_comp_groups = (token_pos + 1) >> 2;
    const bool has_tail_group = ((token_pos + 1) & 3) != 0;
    const int num_valid_groups = num_comp_groups + (has_tail_group ? 1 : 0);
    const int32_t* req_block_table = batch.block_tables + (size_t)req * batch.max_blocks_per_req;

    if (split_idx == 0 && threadIdx.x == 0) {
        out_token_seq_pos[tok] = token_pos;
    }

    const int max_comp = (select_k_blocks > 512) ? 512 : select_k_blocks;
    if (num_valid_groups <= select_k_blocks && num_comp_groups <= max_comp) {
        if (split_idx == 0) {
            if (threadIdx.x == 0) {
                out_num_selected_blocks[tok] = num_valid_groups;
            }
            for (int g = threadIdx.x; g < select_k_blocks; g += blockDim.x) {
                if (g < num_valid_groups) {
                    const int32_t phys_page = req_block_table[g / groups_per_page];
                    const int sub_group = g % groups_per_page;
                    dst_phys[g] = (phys_page >= 0) ? (phys_page * groups_per_page + sub_group) : -1;
                    dst_log[g] = g;
                } else {
                    dst_phys[g] = -1;
                    dst_log[g] = -1;
                }
            }
        }
        return;
    }

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5;

    const int comp_budget = has_tail_group
        ? ((select_k_blocks - 1 < max_comp) ? (select_k_blocks - 1) : max_comp)
        : max_comp;
    const int mid_start = (sink_blocks < num_comp_groups) ? sink_blocks : num_comp_groups;
    const int mid_end = ((num_comp_groups - recent_blocks) > mid_start)
        ? (num_comp_groups - recent_blocks)
        : mid_start;
    const int num_forced = mid_start + (num_comp_groups - mid_end);
    int need_mid = (comp_budget > num_forced) ? (comp_budget - num_forced) : 0;
    if (need_mid > 512) need_mid = 512;

    float* out_sc = partial_sc + ((size_t)tok * num_splits + split_idx) * 512;
    int32_t* out_blk = partial_blk + ((size_t)tok * num_splits + split_idx) * 512;

    const int total_mid = (mid_end > mid_start) ? (mid_end - mid_start) : 0;
    const int per_split = (total_mid + num_splits - 1) / num_splits;
    const int my_start = mid_start + split_idx * per_split;
    const int my_end = (my_start + per_split < mid_end) ? (my_start + per_split) : mid_end;

    if (need_mid <= 0 || my_start >= my_end) {
        out_sc[tid] = -FLT_MAX;
        out_blk[tid] = -1;
        out_sc[tid + 256] = -FLT_MAX;
        out_blk[tid + 256] = -1;
        return;
    }

    const __half* q_tok = q_indexer + (size_t)tok * q_heads * head_dim;
    float q_reg[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint2 q_u2 = reinterpret_cast<const uint2*>(q_tok + (size_t)h * head_dim)[lane];
        const __half2 h0 = *reinterpret_cast<const __half2*>(&q_u2.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&q_u2.y);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        q_reg[h][0] = f0.x;
        q_reg[h][1] = f0.y;
        q_reg[h][2] = f1.x;
        q_reg[h][3] = f1.y;
    }

    __shared__ float s_top_sc[512];
    __shared__ int32_t s_top_blk[512];
    __shared__ float s_cand_sc[512];
    __shared__ int32_t s_cand_blk[512];

    s_top_sc[tid] = -FLT_MAX;
    s_top_blk[tid] = -1;
    s_top_sc[tid + 256] = -FLT_MAX;
    s_top_blk[tid + 256] = -1;
    __syncthreads();

    const float scale = rsqrtf((float)head_dim);
    for (int chunk_base = my_start; chunk_base < my_end; chunk_base += 512) {
        const int rem = my_end - chunk_base;
        const int chunk_cnt = (rem < 512) ? rem : 512;
        const bool is_first_chunk = (chunk_base == my_start);
        float* dst_sc = is_first_chunk ? s_top_sc : s_cand_sc;
        int32_t* dst_blk = is_first_chunk ? s_top_blk : s_cand_blk;

        for (int c_off = wid; c_off < chunk_cnt; c_off += num_warps) {
            const int g = chunk_base + c_off;
            float grp_score = -FLT_MAX;
            const int32_t phys_page = req_block_table[g / groups_per_page];
            const int sub_group = g % groups_per_page;
            if (phys_page >= 0) {
                const __half* ck =
                    comp_k_cache + ((size_t)phys_page * groups_per_page + sub_group) * head_dim;
                const uint2 kv_u2 = reinterpret_cast<const uint2*>(ck)[lane];
                const __half2 kh0 = *reinterpret_cast<const __half2*>(&kv_u2.x);
                const __half2 kh1 = *reinterpret_cast<const __half2*>(&kv_u2.y);
                const float2 kf0 = __half22float2(kh0);
                const float2 kf1 = __half22float2(kh1);
                float sum_relu = 0.0f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float dot = fmaf(
                        q_reg[h][0],
                        kf0.x,
                        fmaf(q_reg[h][1], kf0.y, fmaf(q_reg[h][2], kf1.x, q_reg[h][3] * kf1.y)));
                    const float logit = qsa_warp_reduce_sum(dot);
                    sum_relu += fmaxf(logit, 0.0f);
                }
                grp_score = sum_relu * scale;
            }
            if (lane == 0) {
                dst_sc[c_off] = grp_score;
                dst_blk[c_off] = g;
            }
        }

        if (is_first_chunk) {
            __syncthreads();
            qsa_bitonic_sort_512_desc(s_top_sc, s_top_blk, tid);
        } else {
            if (tid >= chunk_cnt) {
                s_cand_sc[tid] = -FLT_MAX;
                s_cand_blk[tid] = -1;
            }
            if (tid + 256 >= chunk_cnt) {
                s_cand_sc[tid + 256] = -FLT_MAX;
                s_cand_blk[tid + 256] = -1;
            }
            __syncthreads();

            const float thresh_sc = s_top_sc[need_mid - 1];
            const int32_t thresh_blk = s_top_blk[need_mid - 1];
            const bool b0 =
                qsa_cand_better(s_cand_sc[tid], s_cand_blk[tid], thresh_sc, thresh_blk);
            const bool b1 = qsa_cand_better(
                s_cand_sc[tid + 256], s_cand_blk[tid + 256], thresh_sc, thresh_blk);
            if (__syncthreads_or(b0 || b1)) {
                qsa_bitonic_sort_512_desc(s_cand_sc, s_cand_blk, tid);
#pragma unroll
                for (int half_idx = 0; half_idx < 512; half_idx += 256) {
                    const int i = tid + half_idx;
                    const int mirror = 511 - i;
                    if (qsa_cand_better(
                            s_cand_sc[mirror], s_cand_blk[mirror], s_top_sc[i], s_top_blk[i])) {
                        s_top_sc[i] = s_cand_sc[mirror];
                        s_top_blk[i] = s_cand_blk[mirror];
                    }
                }
                __syncthreads();
                qsa_bitonic_merge_512_desc(s_top_sc, s_top_blk, tid);
            }
        }
    }

    out_sc[tid] = s_top_sc[tid];
    out_blk[tid] = s_top_blk[tid];
    out_sc[tid + 256] = s_top_sc[tid + 256];
    out_blk[tid + 256] = s_top_blk[tid + 256];
}

// Split-B decode stage 2: merges `num_splits` already-sorted 512-element top lists using
// 1-pass `qsa_bitonic_merge_512_desc` per split and emits ascending selected logical/physical
// group indices (bit-exact with `qsa_select_blocks_f16_kernel`).
// Grid: total_tokens, Block: 256.
__global__ void qsa_select_blocks_merge_f16_kernel(
    warp34_attention_batch batch,
    const float* __restrict__ partial_sc,
    const int32_t* __restrict__ partial_blk,
    int32_t* __restrict__ out_selected_phys_blocks,
    int32_t* __restrict__ out_selected_logical_blocks,
    int32_t* __restrict__ out_num_selected_blocks,
    int block_size,
    int select_k_blocks,
    int sink_blocks,
    int recent_blocks,
    int num_splits) {
    const int tok = blockIdx.x;
    if (tok >= batch.total_tokens) return;
    if (batch.valid_token_mask != nullptr && batch.valid_token_mask[tok] == 0) return;

    int req = -1;
    for (int r = 0; r < batch.num_reqs; ++r) {
        if (tok >= batch.query_start_loc[r] && tok < batch.query_start_loc[r + 1]) {
            req = r;
            break;
        }
    }
    if (req < 0 || (batch.valid_req_mask != nullptr && batch.valid_req_mask[req] == 0)) return;

    const int q_start = batch.query_start_loc[req];
    const int ctx_before = (batch.context_lens_before != nullptr) ? batch.context_lens_before[req] : 0;
    const int token_pos = ctx_before + (tok - q_start);
    const int groups_per_page = block_size >> 2;
    const int num_comp_groups = (token_pos + 1) >> 2;
    const bool has_tail_group = ((token_pos + 1) & 3) != 0;
    const int num_valid_groups = num_comp_groups + (has_tail_group ? 1 : 0);
    const int max_comp = (select_k_blocks > 512) ? 512 : select_k_blocks;
    if (num_valid_groups <= select_k_blocks && num_comp_groups <= max_comp) return;

    const int tid = threadIdx.x;
    const int32_t* req_block_table = batch.block_tables + (size_t)req * batch.max_blocks_per_req;
    int32_t* dst_phys = out_selected_phys_blocks + (size_t)tok * select_k_blocks;
    int32_t* dst_log = out_selected_logical_blocks + (size_t)tok * select_k_blocks;

    const int comp_budget = has_tail_group
        ? ((select_k_blocks - 1 < max_comp) ? (select_k_blocks - 1) : max_comp)
        : max_comp;
    const int mid_start = (sink_blocks < num_comp_groups) ? sink_blocks : num_comp_groups;
    const int mid_end = ((num_comp_groups - recent_blocks) > mid_start)
        ? (num_comp_groups - recent_blocks)
        : mid_start;
    const int num_forced = mid_start + (num_comp_groups - mid_end);
    int need_mid = (comp_budget > num_forced) ? (comp_budget - num_forced) : 0;
    if (need_mid > 512) need_mid = 512;

    __shared__ float s_top_sc[512];
    __shared__ int32_t s_top_blk[512];
    __shared__ float s_cand_sc[512];
    __shared__ int32_t s_cand_blk[512];

    const size_t base0 = ((size_t)tok * num_splits) * 512;
    s_top_sc[tid] = partial_sc[base0 + tid];
    s_top_blk[tid] = partial_blk[base0 + tid];
    s_top_sc[tid + 256] = partial_sc[base0 + tid + 256];
    s_top_blk[tid + 256] = partial_blk[base0 + tid + 256];
    __syncthreads();

    if (need_mid > 0 && mid_end > mid_start) {
        for (int s = 1; s < num_splits; ++s) {
            const size_t base_s = ((size_t)tok * num_splits + s) * 512;
            const float thresh_sc = s_top_sc[need_mid - 1];
            const int32_t thresh_blk = s_top_blk[need_mid - 1];
            // Both lists are sorted descending, so `partial_sc[base_s]` is the max of split `s`.
            // Checking global index 0 before loading `s_cand_*` avoids unnecessary 4 KiB global
            // reads on cold splits and preserves CTA barrier lockstep across warps.
            if (qsa_cand_better(
                    __ldg(&partial_sc[base_s]), __ldg(&partial_blk[base_s]), thresh_sc, thresh_blk)) {
                s_cand_sc[tid] = partial_sc[base_s + tid];
                s_cand_blk[tid] = partial_blk[base_s + tid];
                s_cand_sc[tid + 256] = partial_sc[base_s + tid + 256];
                s_cand_blk[tid + 256] = partial_blk[base_s + tid + 256];
                __syncthreads();
#pragma unroll
                for (int half_idx = 0; half_idx < 512; half_idx += 256) {
                    const int i = tid + half_idx;
                    const int mirror = 511 - i;
                    if (qsa_cand_better(
                            s_cand_sc[mirror], s_cand_blk[mirror], s_top_sc[i], s_top_blk[i])) {
                        s_top_sc[i] = s_cand_sc[mirror];
                        s_top_blk[i] = s_cand_blk[mirror];
                    }
                }
                __syncthreads();
                qsa_bitonic_merge_512_desc(s_top_sc, s_top_blk, tid);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int half_idx = 0; half_idx < 512; half_idx += 256) {
        const int i = tid + half_idx;
        if (i >= need_mid || s_top_blk[i] < 0) {
            s_top_blk[i] = 0x7fffffff;
        }
    }
    __syncthreads();
    if (need_mid > 0 && mid_end > mid_start) {
        qsa_bitonic_sort_512_i32_asc(s_top_blk, tid);
    }

    const int avail_mid = (mid_end > mid_start) ? (mid_end - mid_start) : 0;
    const int valid_mid = (need_mid < avail_mid) ? need_mid : avail_mid;
    const int prefix_cnt = (mid_start < comp_budget) ? mid_start : comp_budget;
    const int rem_after_prefix = comp_budget - prefix_cnt;
    const int mid_cnt = (valid_mid < rem_after_prefix) ? valid_mid : rem_after_prefix;
    const int rem_after_mid = rem_after_prefix - mid_cnt;
    const int suffix_avail = num_comp_groups - mid_end;
    const int suffix_cnt = (suffix_avail < rem_after_mid) ? suffix_avail : rem_after_mid;
    const int comp_out = prefix_cnt + mid_cnt + suffix_cnt;
    const int total_out =
        (has_tail_group && comp_out < select_k_blocks) ? (comp_out + 1) : comp_out;

    if (tid == 0) {
        out_num_selected_blocks[tok] = total_out;
    }
    for (int out_idx = tid; out_idx < select_k_blocks; out_idx += blockDim.x) {
        if (out_idx < total_out) {
            int32_t g;
            if (out_idx < prefix_cnt) {
                g = out_idx;
            } else if (out_idx < prefix_cnt + mid_cnt) {
                g = s_top_blk[out_idx - prefix_cnt];
            } else if (out_idx < comp_out) {
                g = mid_end + (out_idx - prefix_cnt - mid_cnt);
            } else {
                g = num_comp_groups;
            }
            const int32_t phys_page = req_block_table[g / groups_per_page];
            dst_log[out_idx] = g;
            dst_phys[out_idx] =
                (phys_page >= 0) ? (phys_page * groups_per_page + (g % groups_per_page)) : -1;
        } else {
            dst_log[out_idx] = -1;
            dst_phys[out_idx] = -1;
        }
    }
}

// GQA-grouped + Split-K Sparse Paged Attention over the selected 4-token groups per token for
template <bool APPLY_HAD64 = false>
__device__ __forceinline__ void qsa_store_head256_warp(
    __half* __restrict__ dst_head,
    __half* __restrict__ s_head,
    int lane) {
    if constexpr (APPLY_HAD64) {
        __syncwarp();
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const int idx4 = blk * 32 + lane;
            const uint2 v = reinterpret_cast<const uint2*>(s_head)[idx4];
            reinterpret_cast<uint2*>(dst_head)[idx4] = hadamard64_vec4_f16(v);
        }
    }
}

// FP16, Q8_0, and TQ4 KV caches (head_dim == 256, 1 <= q_group_size <= 6).
// All `q_group_size` Q heads in the sub-group share the same `kv_head` and run in the same CTA so
// each selected KV row is fetched and dequantized once instead of `q_group_size` times.
// Grid: (num_tokens, local_q_heads / q_group_size, num_splits), Block: 128 (4 warps).
template <bool APPLY_HAD64 = false>
__global__ void qsa_sparse_paged_attn_gqa_f16_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ gate,
    warp34_kv_layer_layout kv_layout,
    const int32_t* __restrict__ selected_phys_blocks,
    const int32_t* __restrict__ selected_logical_blocks,
    const int32_t* __restrict__ num_selected_blocks,
    const int32_t* __restrict__ token_seq_pos,
    const uint8_t* __restrict__ valid_token_mask,
    __half* __restrict__ out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_d,
    float* __restrict__ partial_acc,
    int num_tokens,
    int local_q_heads,
    int q_group_size,
    int select_k_blocks,
    int num_splits,
    float sm_scale) {
    constexpr int kMaxGqa = 6;
    const int tok = blockIdx.x;
    const int q_group_idx = blockIdx.y;
    const int split_id = blockIdx.z;
    const int q_head_base = q_group_idx * q_group_size;
    if (tok >= num_tokens || q_head_base >= local_q_heads || split_id >= num_splits) return;
    const int full_gqa = local_q_heads / kv_layout.local_kv_heads;
    const int kv_head = q_head_base / full_gqa;
    const int gqa_group = q_group_size;

    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) {
        if (num_splits == 1) {
            for (int h = 0; h < gqa_group; ++h) {
                const int q_head = q_head_base + h;
                __half* dst_head = out + ((size_t)tok * local_q_heads + q_head) * 256;
                for (int d = threadIdx.x; d < 256; d += blockDim.x) {
                    dst_head[d] = __float2half(0.0f);
                }
            }
        }
        return;
    }

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // 16 KB shared workspace: aliased as `s_q[6][256]` during the KV loop and `s_work[4][4][256]`
    // during the two-pass 4-warp reduction at the end.
    __shared__ float s_work[4][4][256];
    __shared__ float s_m[kMaxGqa][4];
    __shared__ float s_d[kMaxGqa][4];
    float (*s_q)[256] = &s_work[0][0];

    for (int h = wid; h < gqa_group; h += 4) {
        const int q_head = q_head_base + h;
        const __half* q_head_ptr = q + ((size_t)tok * local_q_heads + q_head) * 256;
        float q_reg[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = lane + 32 * j;
            q_reg[j] = __half2float(q_head_ptr[col]) * sm_scale;
            if (kv_layout.k_transform == WARP34_KV_TRANSFORM_RADEMACHER_WHT256) {
                q_reg[j] *= kTq4Signs256[col];
            }
        }
        if (kv_layout.k_transform == WARP34_KV_TRANSFORM_RADEMACHER_WHT256) {
            qsa_wht256_warp(q_reg, lane);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_q[h][lane + 32 * j] = q_reg[j];
        }
    }
    __syncthreads();

    const int n_sel = num_selected_blocks[tok];
    const int seq_pos = token_seq_pos[tok];
    const int groups_per_page = kv_layout.block_size >> 2;
    const bool gpp_pow2 = (groups_per_page > 0) && ((groups_per_page & (groups_per_page - 1)) == 0);
    const int gpp_shift = gpp_pow2 ? (__ffs(groups_per_page) - 1) : 0;
    const int gpp_mask = groups_per_page - 1;
    const float tq4_lut = kTq4D256Centroids[lane & 15];
    const int groups_per_split = (n_sel + num_splits - 1) / num_splits;
    const int grp_start = split_id * groups_per_split;
    const int grp_end =
        ((grp_start + groups_per_split) < n_sel) ? (grp_start + groups_per_split) : n_sel;
    const int t_start = grp_start * 4;
    const int t_end = (grp_end > grp_start) ? (grp_end * 4) : t_start;

    float acc[kMaxGqa][8];
    float m_i[kMaxGqa];
    float d_i[kMaxGqa];
#pragma unroll
    for (int h = 0; h < kMaxGqa; ++h) {
        m_i[h] = -FLT_MAX;
        d_i[h] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[h][j] = 0.0f;
        }
    }

    const int32_t* tok_phys = selected_phys_blocks + (size_t)tok * select_k_blocks;
    const int32_t* tok_log = selected_logical_blocks + (size_t)tok * select_k_blocks;
    const uint8_t* k_base = reinterpret_cast<const uint8_t*>((uintptr_t)kv_layout.k_base);
    const uint8_t* v_base = reinterpret_cast<const uint8_t*>((uintptr_t)kv_layout.v_base);

    for (int t_idx = t_start + wid; t_idx < t_end; t_idx += 4) {
        const int grp_idx = t_idx >> 2;
        const int grp_off = t_idx & 3;
        const int32_t phys_grp = tok_phys[grp_idx];
        const int32_t log_grp = tok_log[grp_idx];
        const int kv_pos = log_grp * 4 + grp_off;
        if (phys_grp < 0 || kv_pos > seq_pos) continue;

        const int32_t phys_page =
            gpp_pow2 ? (phys_grp >> gpp_shift) : (phys_grp / groups_per_page);
        const int page_off =
            (gpp_pow2 ? (phys_grp & gpp_mask) : (phys_grp % groups_per_page)) * 4 + grp_off;
        const uint8_t* k_ptr =
            k_base + (size_t)phys_page * kv_layout.k_page_stride_bytes +
            (size_t)kv_head * kv_layout.k_head_stride_bytes +
            (size_t)page_off * kv_layout.k_token_stride_bytes;
        const uint8_t* v_ptr =
            v_base + (size_t)phys_page * kv_layout.v_page_stride_bytes +
            (size_t)kv_head * kv_layout.v_head_stride_bytes +
            (size_t)page_off * kv_layout.v_token_stride_bytes;

        float k_val[8];
        if (kv_layout.k_format == WARP34_KV_FORMAT_TQ4) {
            const qsa_block_tq4_0* k_blks = reinterpret_cast<const qsa_block_tq4_0*>(k_ptr);
            const float kd0 = __half2float(k_blks[0].d);
            const float kd1 = __half2float(k_blks[1].d);
            const int odd = lane & 1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t p0 = k_blks[0].qs[(lane + 32 * j) >> 1];
                const uint8_t p1 = k_blks[1].qs[(lane + 32 * j) >> 1];
                const uint8_t n0 = odd ? (p0 >> 4) : (p0 & 0x0Fu);
                const uint8_t n1 = odd ? (p1 >> 4) : (p1 & 0x0Fu);
                k_val[j] = kd0 * __shfl_sync(0xffffffffu, tq4_lut, n0);
                k_val[j + 4] = kd1 * __shfl_sync(0xffffffffu, tq4_lut, n1);
            }
        } else if (kv_layout.k_format == WARP34_KV_FORMAT_Q8_0) {
            const qsa_block_q8_0_64* k_blks = reinterpret_cast<const qsa_block_q8_0_64*>(k_ptr);
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float kd = k_blks[sb].d;
                k_val[2 * sb] = kd * (float)k_blks[sb].qs[lane];
                k_val[2 * sb + 1] = kd * (float)k_blks[sb].qs[lane + 32];
            }
#if __CUDA_ARCH__ >= 890
        } else if (kv_layout.k_format == WARP34_KV_FORMAT_FP8_E4M3) {
            const qsa_block_fp8_e4m3_256* k_blk = reinterpret_cast<const qsa_block_fp8_e4m3_256*>(k_ptr);
            const float kd0 = k_blk->d0;
            const float kd1 = k_blk->d1;
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float kd = (sb < 2) ? kd0 : kd1;
                const uint16_t bits = static_cast<uint16_t>(k_blk->qs[sb * 64 + lane]) |
                                      (static_cast<uint16_t>(k_blk->qs[sb * 64 + lane + 32]) << 8);
                const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(bits, __NV_E4M3);
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                k_val[2 * sb]     = kd * f2.x;
                k_val[2 * sb + 1] = kd * f2.y;
            }
#endif
        } else {
            const __half* k_tok = reinterpret_cast<const __half*>(k_ptr);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                k_val[j] = __half2float(k_tok[lane + 32 * j]);
            }
        }

        float alpha[kMaxGqa];
        float beta[kMaxGqa];
#pragma unroll
        for (int h = 0; h < kMaxGqa; ++h) {
            if (h < gqa_group) {
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot += s_q[h][lane + 32 * j] * k_val[j];
                }
                const float score = qsa_warp_reduce_sum(dot);
                const float m_new = fmaxf(m_i[h], score);
                alpha[h] = __expf(m_i[h] - m_new);
                beta[h] = __expf(score - m_new);
                d_i[h] = d_i[h] * alpha[h] + beta[h];
                m_i[h] = m_new;
            }
        }

        float v_val[8];
        if (kv_layout.v_format == WARP34_KV_FORMAT_TQ4) {
            const qsa_block_tq4_0* v_blks = reinterpret_cast<const qsa_block_tq4_0*>(v_ptr);
            const float vd0 = __half2float(v_blks[0].d);
            const float vd1 = __half2float(v_blks[1].d);
            const int odd = lane & 1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t p0 = v_blks[0].qs[(lane + 32 * j) >> 1];
                const uint8_t p1 = v_blks[1].qs[(lane + 32 * j) >> 1];
                const uint8_t n0 = odd ? (p0 >> 4) : (p0 & 0x0Fu);
                const uint8_t n1 = odd ? (p1 >> 4) : (p1 & 0x0Fu);
                v_val[j] = vd0 * __shfl_sync(0xffffffffu, tq4_lut, n0);
                v_val[j + 4] = vd1 * __shfl_sync(0xffffffffu, tq4_lut, n1);
            }
        } else if (kv_layout.v_format == WARP34_KV_FORMAT_Q8_0) {
            const qsa_block_q8_0_64* v_blks = reinterpret_cast<const qsa_block_q8_0_64*>(v_ptr);
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float vd = v_blks[sb].d;
                v_val[2 * sb] = vd * (float)v_blks[sb].qs[lane];
                v_val[2 * sb + 1] = vd * (float)v_blks[sb].qs[lane + 32];
            }
#if __CUDA_ARCH__ >= 890
        } else if (kv_layout.v_format == WARP34_KV_FORMAT_FP8_E4M3) {
            const qsa_block_fp8_e4m3_256* v_blk = reinterpret_cast<const qsa_block_fp8_e4m3_256*>(v_ptr);
            const float vd0 = v_blk->d0;
            const float vd1 = v_blk->d1;
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float vd = (sb < 2) ? vd0 : vd1;
                const uint16_t bits = static_cast<uint16_t>(v_blk->qs[sb * 64 + lane]) |
                                      (static_cast<uint16_t>(v_blk->qs[sb * 64 + lane + 32]) << 8);
                const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(bits, __NV_E4M3);
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                v_val[2 * sb]     = vd * f2.x;
                v_val[2 * sb + 1] = vd * f2.y;
            }
#endif
        } else {
            const __half* v_tok = reinterpret_cast<const __half*>(v_ptr);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v_val[j] = __half2float(v_tok[lane + 32 * j]);
            }
        }

#pragma unroll
        for (int h = 0; h < kMaxGqa; ++h) {
            if (h < gqa_group) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[h][j] = acc[h][j] * alpha[h] + beta[h] * v_val[j];
                }
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < kMaxGqa; ++h) {
            if (h < gqa_group) {
                s_m[h][wid] = m_i[h];
                s_d[h][wid] = d_i[h];
            }
        }
    }
    __syncthreads();

    for (int pass_base = 0; pass_base < gqa_group; pass_base += 4) {
        if (pass_base > 0) {
            __syncthreads();
        }
#pragma unroll
        for (int h = 0; h < kMaxGqa; ++h) {
            if (h >= pass_base && h < pass_base + 4 && h < gqa_group) {
                const int slot = h - pass_base;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_work[slot][wid][lane + 32 * j] = acc[h][j];
                }
            }
        }
        __syncthreads();

        const int h_out = pass_base + wid;
        if (h_out < gqa_group) {
            const int q_head = q_head_base + h_out;
            float m_all = -FLT_MAX;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (s_d[h_out][w] > 0.0f) {
                    m_all = fmaxf(m_all, s_m[h_out][w]);
                }
            }
            float d_all = 0.0f;
            float w_scale[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (s_d[h_out][w] > 0.0f) {
                    w_scale[w] = expf(s_m[h_out][w] - m_all);
                    d_all += s_d[h_out][w] * w_scale[w];
                } else {
                    w_scale[w] = 0.0f;
                }
            }

            if (num_splits > 1) {
                const size_t split_idx =
                    ((size_t)tok * local_q_heads + q_head) * num_splits + split_id;
                if (lane == 0) {
                    partial_m[split_idx] = m_all;
                    partial_d[split_idx] = d_all;
                }
                float* dst_acc = partial_acc + split_idx * 256;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = lane + 32 * j;
                    dst_acc[col] = s_work[wid][0][col] * w_scale[0]
                                 + s_work[wid][1][col] * w_scale[1]
                                 + s_work[wid][2][col] * w_scale[2]
                                 + s_work[wid][3][col] * w_scale[3];
                }
            } else {
                const float inv_d = (d_all > 0.0f) ? (1.0f / d_all) : 0.0f;
                float out_v[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = lane + 32 * j;
                    const float sum_v = s_work[wid][0][col] * w_scale[0]
                                      + s_work[wid][1][col] * w_scale[1]
                                      + s_work[wid][2][col] * w_scale[2]
                                      + s_work[wid][3][col] * w_scale[3];
                    out_v[j] = sum_v * inv_d;
                }
                if (kv_layout.v_transform == WARP34_KV_TRANSFORM_RADEMACHER_WHT256) {
                    qsa_wht256_warp(out_v, lane);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        out_v[j] *= kTq4Signs256[lane + 32 * j];
                    }
                }
                const __half* gate_head = (gate != nullptr)
                    ? (gate + ((size_t)tok * local_q_heads + q_head) * 256)
                    : nullptr;
                __half* dst_head = out + ((size_t)tok * local_q_heads + q_head) * 256;
                __half* s_head = APPLY_HAD64
                    ? reinterpret_cast<__half*>(s_work[wid][0])
                    : dst_head;
                if constexpr (APPLY_HAD64) {
                    // Ensure all lanes finish reading float `s_work[wid][0][0..255]` (0..1023 B)
                    // before any lane overwrites `__half s_head[0..255]` (0..511 B).
                    __syncwarp();
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int col = lane + 32 * j;
                    float val = out_v[j];
                    if (gate_head != nullptr) {
                        const float g = __half2float(gate_head[col]);
                        val *= (1.0f / (1.0f + expf(-g)));
                    }
                    s_head[col] = __float2half(val);
                }
                qsa_store_head256_warp<APPLY_HAD64>(dst_head, s_head, lane);
            }
        }
    }
}

__device__ __forceinline__ void qsa_dequant_kv_row_to_smem_warp(
    const uint8_t* __restrict__ ptr,
    __half* __restrict__ dst_row,
    int kv_format,
    float tq4_lut,
    int lane) {
    if (kv_format == WARP34_KV_FORMAT_TQ4) {
        const int half_id = lane >> 4;
        const int sub = lane & 15;
        const qsa_block_tq4_0* blk = reinterpret_cast<const qsa_block_tq4_0*>(ptr) + half_id;
        const float scale = __half2float(blk->d);
        const uint16_t* qs16 = reinterpret_cast<const uint16_t*>(blk->qs + (sub << 2));
        const uint16_t w0 = qs16[0];
        const uint16_t w1 = qs16[1];
        const float v0 = scale * __shfl_sync(0xffffffffu, tq4_lut, (int)(w0 & 0x0Fu));
        const float v1 = scale * __shfl_sync(0xffffffffu, tq4_lut, (int)((w0 >> 4) & 0x0Fu));
        const float v2 = scale * __shfl_sync(0xffffffffu, tq4_lut, (int)((w0 >> 8) & 0x0Fu));
        const float v3 = scale * __shfl_sync(0xffffffffu, tq4_lut, (int)((w0 >> 12) & 0x0Fu));
        const float v4 = scale * __shfl_sync(0xffffffffu, tq4_lut, (int)(w1 & 0x0Fu));
        const float v5 = scale * __shfl_sync(0xffffffffu, tq4_lut, (int)((w1 >> 4) & 0x0Fu));
        const float v6 = scale * __shfl_sync(0xffffffffu, tq4_lut, (int)((w1 >> 8) & 0x0Fu));
        const float v7 = scale * __shfl_sync(0xffffffffu, tq4_lut, (int)((w1 >> 12) & 0x0Fu));
        const __half2 h01 = __floats2half2_rn(v0, v1);
        const __half2 h23 = __floats2half2_rn(v2, v3);
        const __half2 h45 = __floats2half2_rn(v4, v5);
        const __half2 h67 = __floats2half2_rn(v6, v7);
        uint4 out_u4;
        out_u4.x = *reinterpret_cast<const uint32_t*>(&h01);
        out_u4.y = *reinterpret_cast<const uint32_t*>(&h23);
        out_u4.z = *reinterpret_cast<const uint32_t*>(&h45);
        out_u4.w = *reinterpret_cast<const uint32_t*>(&h67);
        *reinterpret_cast<uint4*>(dst_row + (half_id << 7) + (sub << 3)) = out_u4;
    } else if (kv_format == WARP34_KV_FORMAT_Q8_0) {
        const int sb = lane >> 3;
        const int sub = lane & 7;
        const qsa_block_q8_0_64* blk = reinterpret_cast<const qsa_block_q8_0_64*>(ptr) + sb;
        const float scale = blk->d;
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk->qs + (sub << 3));
        const uint32_t w0 = qs32[0];
        const uint32_t w1 = qs32[1];
        const float v0 = scale * (float)(int8_t)(w0 & 0xFFu);
        const float v1 = scale * (float)(int8_t)((w0 >> 8) & 0xFFu);
        const float v2 = scale * (float)(int8_t)((w0 >> 16) & 0xFFu);
        const float v3 = scale * (float)(int8_t)((w0 >> 24) & 0xFFu);
        const float v4 = scale * (float)(int8_t)(w1 & 0xFFu);
        const float v5 = scale * (float)(int8_t)((w1 >> 8) & 0xFFu);
        const float v6 = scale * (float)(int8_t)((w1 >> 16) & 0xFFu);
        const float v7 = scale * (float)(int8_t)((w1 >> 24) & 0xFFu);
        const __half2 h01 = __floats2half2_rn(v0, v1);
        const __half2 h23 = __floats2half2_rn(v2, v3);
        const __half2 h45 = __floats2half2_rn(v4, v5);
        const __half2 h67 = __floats2half2_rn(v6, v7);
        uint4 out_u4;
        out_u4.x = *reinterpret_cast<const uint32_t*>(&h01);
        out_u4.y = *reinterpret_cast<const uint32_t*>(&h23);
        out_u4.z = *reinterpret_cast<const uint32_t*>(&h45);
        out_u4.w = *reinterpret_cast<const uint32_t*>(&h67);
        *reinterpret_cast<uint4*>(dst_row + (sb << 6) + (sub << 3)) = out_u4;
#if __CUDA_ARCH__ >= 890
    } else if (kv_format == WARP34_KV_FORMAT_FP8_E4M3) {
        const qsa_block_fp8_e4m3_256* blk = reinterpret_cast<const qsa_block_fp8_e4m3_256*>(ptr);
        const float scale = (lane < 16) ? blk->d0 : blk->d1;
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(blk->qs + (lane << 3));
        const uint32_t w0 = qs32[0];
        const uint32_t w1 = qs32[1];
        const __half2_raw hr01 =
            __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w0 & 0xFFFFu), __NV_E4M3);
        const __half2_raw hr23 =
            __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w0 >> 16), __NV_E4M3);
        const __half2_raw hr45 =
            __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w1 & 0xFFFFu), __NV_E4M3);
        const __half2_raw hr67 =
            __nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(w1 >> 16), __NV_E4M3);
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hr01));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hr23));
        const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&hr45));
        const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&hr67));
        const __half2 h01 = __floats2half2_rn(scale * f01.x, scale * f01.y);
        const __half2 h23 = __floats2half2_rn(scale * f23.x, scale * f23.y);
        const __half2 h45 = __floats2half2_rn(scale * f45.x, scale * f45.y);
        const __half2 h67 = __floats2half2_rn(scale * f67.x, scale * f67.y);
        uint4 out_u4;
        out_u4.x = *reinterpret_cast<const uint32_t*>(&h01);
        out_u4.y = *reinterpret_cast<const uint32_t*>(&h23);
        out_u4.z = *reinterpret_cast<const uint32_t*>(&h45);
        out_u4.w = *reinterpret_cast<const uint32_t*>(&h67);
        *reinterpret_cast<uint4*>(dst_row + (lane << 3)) = out_u4;
#endif
    } else {
        *reinterpret_cast<uint4*>(dst_row + (lane << 3)) =
            reinterpret_cast<const uint4*>(ptr)[lane];
    }
}

__device__ __forceinline__ void qsa_mma_m16n8k16_f32_f16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1,
    float c0,
    float c1,
    float c2,
    float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// Tensor-Core (`mma.sync.aligned.m16n8k16`) multi-token QSA indexer scorer for prefill chunks
// (`num_reqs == 1`, `total_tokens > 16`, `q_heads == 4`, `head_dim == 128`, `block_size == 16`).
// Computes `scores[tok, g - tile_base] = sum_{h=0..3} relu(q[tok, h] . comp_k[g]) * rsqrt(128)`
// for a 32-token x 64-group tile per CTA, reusing each loaded `comp_k` row 32x across query
// tokens and running all dot products on FP32-accumulate Tensor Cores.
__global__ __launch_bounds__(128, 3) void qsa_score_tile_mma_f16_kernel(
    const __half* __restrict__ q_indexer,
    const __half* __restrict__ comp_k_cache,
    const int32_t* __restrict__ req_block_table,
    float* __restrict__ scores_buf,
    int total_tokens,
    int tile_base,
    int tile_groups,
    int g_tile_stride) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;

    const int tok_base = (int)blockIdx.x * 32;
    const int g_tile_off = (int)blockIdx.y * 64;
    const int g_base = tile_base + g_tile_off;
    const int rem_groups = tile_groups - g_tile_off;

    __shared__ __half s_k[64][136];
    __shared__ __half s_q[32][136];

    // Cooperatively load up to 64 compressed-K groups (128 halfs each = 16 uint4s) into `s_k`.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = tid + i * 128;
        const int r = idx >> 4;
        const int c8 = (idx & 15) * 8;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < rem_groups) {
            const int gg = g_base + r;
            const int32_t phys_page = req_block_table[gg >> 2];
            if (phys_page >= 0) {
                const int sub_group = gg & 3;
                const __half* ck =
                    comp_k_cache + ((size_t)phys_page * 4u + (size_t)sub_group) * 128u + c8;
                v = *reinterpret_cast<const uint4*>(ck);
            }
        }
        *reinterpret_cast<uint4*>(&s_k[r][c8]) = v;
    }

    const int warp_m = wid >> 1; // 0..1 (16 tokens per warp)
    const int warp_n = wid & 1;  // 0..1 (32 groups = 4 N=8 tiles per warp)
    const int m0 = warp_m * 16;
    const int n_base = warp_n * 32;

    float sum_relu[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        sum_relu[nt][0] = 0.0f;
        sum_relu[nt][1] = 0.0f;
        sum_relu[nt][2] = 0.0f;
        sum_relu[nt][3] = 0.0f;
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
        // Cooperatively load 32 query tokens for indexer head `h` into `s_q`.
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 4;
            const int c8 = (idx & 15) * 8;
            const int tok = tok_base + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (tok < total_tokens) {
                const __half* q_ptr = q_indexer + ((size_t)tok * 4u + (size_t)h) * 128u + c8;
                v = *reinterpret_cast<const uint4*>(q_ptr);
            }
            *reinterpret_cast<uint4*>(&s_q[r][c8]) = v;
        }
        __syncthreads();

        float acc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0] = 0.0f;
            acc[nt][1] = 0.0f;
            acc[nt][2] = 0.0f;
            acc[nt][3] = 0.0f;
        }

#pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[m0 + g][k0 + t4 * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[m0 + g + 8][k0 + t4 * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[m0 + g][k0 + t4 * 2 + 8]);
            const uint32_t a3 =
                *reinterpret_cast<const uint32_t*>(&s_q[m0 + g + 8][k0 + t4 * 2 + 8]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n0 = n_base + nt * 8;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[n0 + g][k0 + t4 * 2]);
                const uint32_t b1 =
                    *reinterpret_cast<const uint32_t*>(&s_k[n0 + g][k0 + t4 * 2 + 8]);
                qsa_mma_m16n8k16_f32_f16(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
            }
        }

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sum_relu[nt][0] += fmaxf(acc[nt][0], 0.0f);
            sum_relu[nt][1] += fmaxf(acc[nt][1], 0.0f);
            sum_relu[nt][2] += fmaxf(acc[nt][2], 0.0f);
            sum_relu[nt][3] += fmaxf(acc[nt][3], 0.0f);
        }
        __syncthreads();
    }

    const float scale = rsqrtf(128.0f);
    const int tok0 = tok_base + m0 + g;
    const int tok1 = tok0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col0 = g_tile_off + n_base + nt * 8 + t4 * 2;
        const int col1 = col0 + 1;
        if (tok0 < total_tokens) {
            float* row0 = scores_buf + (size_t)tok0 * (size_t)g_tile_stride;
            if (col0 < tile_groups) row0[col0] = sum_relu[nt][0] * scale;
            if (col1 < tile_groups) row0[col1] = sum_relu[nt][1] * scale;
        }
        if (tok1 < total_tokens) {
            float* row1 = scores_buf + (size_t)tok1 * (size_t)g_tile_stride;
            if (col0 < tile_groups) row1[col0] = sum_relu[nt][2] * scale;
            if (col1 < tile_groups) row1[col1] = sum_relu[nt][3] * scale;
        }
    }
}

// Tensor-Core (`mma.sync.aligned.m16n8k16`) decode/verify QSA indexer scorer (`num_reqs >= 1`,
// `max_q_len <= 16`, `q_heads == 4`, `head_dim == 128`, `block_size == 16`).
// Grid: `(ceil_div(tile_groups, 64), num_reqs)`. All `req_tokens <= 16` of request `blockIdx.y`
// share a single 16-row MMA tile and a single `comp_k_cache` read per 64-group CTA, saturating
// all SMs and early-exiting CTAs past live `context_lens_before[req]` so captured long-context
// CUDA graphs stay O(live_ctx) for both single-request and batched parallel decode/verify.
__global__ __launch_bounds__(128, 4) void qsa_score_decode_mma_f16_kernel(
    const __half* __restrict__ q_indexer,
    const __half* __restrict__ comp_k_cache,
    warp34_attention_batch batch,
    float* __restrict__ scores_buf,
    int tile_base,
    int tile_groups,
    int select_k_blocks,
    int recent_blocks) {
    const int req = (int)blockIdx.y;
    if (req >= batch.num_reqs) return;
    if (batch.valid_req_mask != nullptr && batch.valid_req_mask[req] == 0) return;
    const int ctx_before =
        (batch.context_lens_before != nullptr) ? batch.context_lens_before[req] : 0;
    const int q_start = batch.query_start_loc[req];
    const int q_end = batch.query_start_loc[req + 1];
    const int req_tokens = q_end - q_start;
    if (req_tokens <= 0 || req_tokens > 16) return;
    const int max_token_pos = ctx_before + (req_tokens - 1);
    const int actual_comp_groups = (max_token_pos + 1) >> 2;
    const bool has_tail = ((max_token_pos + 1) & 3) != 0;
    const int max_comp = (select_k_blocks > 512) ? 512 : select_k_blocks;
    if (actual_comp_groups + (has_tail ? 1 : 0) <= select_k_blocks &&
        actual_comp_groups <= max_comp) {
        return;
    }
    const int actual_mid_end = ((actual_comp_groups - recent_blocks) > tile_base)
        ? (actual_comp_groups - recent_blocks)
        : tile_base;
    const int g_tile_off = (int)blockIdx.x * 64;
    const int g_base = tile_base + g_tile_off;
    if (g_base >= actual_mid_end || g_tile_off >= tile_groups) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;

    const int rem_live = actual_mid_end - g_base;
    const int rem_tile = tile_groups - g_tile_off;
    const int rem_groups = (rem_live < rem_tile) ? rem_live : rem_tile;
    const int32_t* req_block_table = batch.block_tables + (size_t)req * batch.max_blocks_per_req;

    __shared__ __half s_k[64][136];
    __shared__ __half s_q[16][136];

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = tid + i * 128;
        const int r = idx >> 4;
        const int c8 = (idx & 15) * 8;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < rem_groups) {
            const int gg = g_base + r;
            const int32_t phys_page = req_block_table[gg >> 2];
            if (phys_page >= 0) {
                const int sub_group = gg & 3;
                const __half* ck =
                    comp_k_cache + ((size_t)phys_page * 4u + (size_t)sub_group) * 128u + c8;
                v = *reinterpret_cast<const uint4*>(ck);
            }
        }
        *reinterpret_cast<uint4*>(&s_k[r][c8]) = v;
    }

    const int n_base = wid * 16; // 4 warps x 16 groups = 64 groups (2 N=8 tiles per warp)
    float sum_relu[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        sum_relu[nt][0] = 0.0f;
        sum_relu[nt][1] = 0.0f;
        sum_relu[nt][2] = 0.0f;
        sum_relu[nt][3] = 0.0f;
    }

#pragma unroll
    for (int h = 0; h < 4; ++h) {
        // Cooperatively load up to 16 query tokens of request `req` for head `h`.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 4;
            const int c8 = (idx & 15) * 8;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < req_tokens) {
                const int tok = q_start + r;
                const __half* q_ptr = q_indexer + ((size_t)tok * 4u + (size_t)h) * 128u + c8;
                v = *reinterpret_cast<const uint4*>(q_ptr);
            }
            *reinterpret_cast<uint4*>(&s_q[r][c8]) = v;
        }
        __syncthreads();

        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][k0 + t4 * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][k0 + t4 * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][k0 + t4 * 2 + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][k0 + t4 * 2 + 8]);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n0 = n_base + nt * 8;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[n0 + g][k0 + t4 * 2]);
                const uint32_t b1 =
                    *reinterpret_cast<const uint32_t*>(&s_k[n0 + g][k0 + t4 * 2 + 8]);
                qsa_mma_m16n8k16_f32_f16(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
            }
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            sum_relu[nt][0] += fmaxf(acc[nt][0], 0.0f);
            sum_relu[nt][1] += fmaxf(acc[nt][1], 0.0f);
            sum_relu[nt][2] += fmaxf(acc[nt][2], 0.0f);
            sum_relu[nt][3] += fmaxf(acc[nt][3], 0.0f);
        }
        __syncthreads();
    }

    const float scale = rsqrtf(128.0f);
    const int tok0 = q_start + g;
    const int tok1 = q_start + g + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col0 = g_tile_off + n_base + nt * 8 + t4 * 2;
        const int col1 = col0 + 1;
        if (g < req_tokens && tok0 < batch.total_tokens) {
            float* row0 = scores_buf + (size_t)tok0 * (size_t)tile_groups;
            if (col0 < g_tile_off + rem_groups) row0[col0] = sum_relu[nt][0] * scale;
            if (col1 < g_tile_off + rem_groups) row0[col1] = sum_relu[nt][1] * scale;
        }
        if ((g + 8) < req_tokens && tok1 < batch.total_tokens) {
            float* row1 = scores_buf + (size_t)tok1 * (size_t)tile_groups;
            if (col0 < g_tile_off + rem_groups) row1[col0] = sum_relu[nt][2] * scale;
            if (col1 < g_tile_off + rem_groups) row1[col1] = sum_relu[nt][3] * scale;
        }
    }
}

// Compact-threshold top-`need_mid` merger for one `G_TILE` chunk of pre-computed MMA indexer
// scores (`num_reqs == 1`, `block_size == 16`). Filters out groups below the current running
// threshold in 256-group steps and only runs a 512-element bitonic sort+merge when >256
// survivors accumulate or at the end of the tile.
__global__ void qsa_merge_topk_tile_f16_kernel(
    const float* __restrict__ scores_buf,
    warp34_attention_batch batch,
    float* __restrict__ running_sc,
    int32_t* __restrict__ running_blk,
    int32_t* __restrict__ out_selected_phys_blocks,
    int32_t* __restrict__ out_selected_logical_blocks,
    int32_t* __restrict__ out_num_selected_blocks,
    int32_t* __restrict__ out_token_seq_pos,
    int tile_base,
    int tile_groups,
    int g_tile_stride,
    int select_k_blocks,
    int sink_blocks,
    int recent_blocks,
    int is_first_tile,
    int is_last_tile) {
    const int tok = blockIdx.x;
    if (tok >= batch.total_tokens) return;
    const int tid = threadIdx.x;

    int32_t* dst_phys = out_selected_phys_blocks + (size_t)tok * select_k_blocks;
    int32_t* dst_log = out_selected_logical_blocks + (size_t)tok * select_k_blocks;

    if ((batch.valid_token_mask != nullptr && batch.valid_token_mask[tok] == 0) ||
        (batch.valid_req_mask != nullptr && batch.valid_req_mask[0] == 0) ||
        tok < batch.query_start_loc[0] || tok >= batch.query_start_loc[1]) {
        if (is_first_tile) {
            if (tid == 0) {
                out_num_selected_blocks[tok] = 0;
                out_token_seq_pos[tok] = 0;
            }
            for (int i = tid; i < select_k_blocks; i += blockDim.x) {
                dst_phys[i] = -1;
                dst_log[i] = -1;
            }
        }
        return;
    }

    const int q_start = batch.query_start_loc[0];
    const int ctx_before = (batch.context_lens_before != nullptr) ? batch.context_lens_before[0] : 0;
    const int token_pos = ctx_before + (tok - q_start);
    const int num_comp_groups = (token_pos + 1) >> 2;
    const bool has_tail_group = ((token_pos + 1) & 3) != 0;
    const int num_valid_groups = num_comp_groups + (has_tail_group ? 1 : 0);
    const int32_t* req_block_table = batch.block_tables;

    if (is_first_tile && tid == 0) {
        out_token_seq_pos[tok] = token_pos;
    }

    const int max_comp = (select_k_blocks > 512) ? 512 : select_k_blocks;
    if (num_valid_groups <= select_k_blocks && num_comp_groups <= max_comp) {
        if (is_first_tile) {
            if (tid == 0) {
                out_num_selected_blocks[tok] = num_valid_groups;
            }
            for (int g = tid; g < select_k_blocks; g += blockDim.x) {
                if (g < num_valid_groups) {
                    const int32_t phys_page = req_block_table[g >> 2];
                    dst_phys[g] = (phys_page >= 0) ? (phys_page * 4 + (g & 3)) : -1;
                    dst_log[g] = g;
                } else {
                    dst_phys[g] = -1;
                    dst_log[g] = -1;
                }
            }
        }
        return;
    }

    __shared__ float s_top_sc[512];
    __shared__ int32_t s_top_blk[512];
    __shared__ float s_cand_sc[512];
    __shared__ int32_t s_cand_blk[512];
    __shared__ int32_t s_cand_cnt;

    float* tok_run_sc = running_sc + (size_t)tok * 512u;
    int32_t* tok_run_blk = running_blk + (size_t)tok * 512u;
    if (is_first_tile) {
        s_top_sc[tid] = -FLT_MAX;
        s_top_blk[tid] = -1;
        s_top_sc[tid + 256] = -FLT_MAX;
        s_top_blk[tid + 256] = -1;
    } else {
        s_top_sc[tid] = tok_run_sc[tid];
        s_top_blk[tid] = tok_run_blk[tid];
        s_top_sc[tid + 256] = tok_run_sc[tid + 256];
        s_top_blk[tid + 256] = tok_run_blk[tid + 256];
    }
    __syncthreads();

    const int comp_budget = has_tail_group
        ? ((select_k_blocks - 1 < max_comp) ? (select_k_blocks - 1) : max_comp)
        : max_comp;
    const int mid_start = (sink_blocks < num_comp_groups) ? sink_blocks : num_comp_groups;
    const int mid_end = ((num_comp_groups - recent_blocks) > mid_start)
        ? (num_comp_groups - recent_blocks)
        : mid_start;
    const int num_forced = mid_start + (num_comp_groups - mid_end);
    int need_mid = (comp_budget > num_forced) ? (comp_budget - num_forced) : 0;
    if (need_mid > 512) need_mid = 512;

    const int tok_start = (mid_start > tile_base) ? mid_start : tile_base;
    const int tile_end = tile_base + tile_groups;
    const int tok_end = (mid_end < tile_end) ? mid_end : tile_end;
    const float* tok_scores = scores_buf + (size_t)tok * (size_t)g_tile_stride;

    if (need_mid > 0 && tok_end > tok_start) {
        int cur = tok_start;
        if (is_first_tile && tok_start == mid_start) {
            const int init_cnt = ((tok_end - tok_start) < 512) ? (tok_end - tok_start) : 512;
            if (tid < init_cnt) {
                const int g = tok_start + tid;
                const float sc =
                    (req_block_table[g >> 2] >= 0) ? tok_scores[g - tile_base] : -FLT_MAX;
                s_top_sc[tid] = sc;
                s_top_blk[tid] = g;
            }
            if (tid + 256 < init_cnt) {
                const int g = tok_start + tid + 256;
                const float sc =
                    (req_block_table[g >> 2] >= 0) ? tok_scores[g - tile_base] : -FLT_MAX;
                s_top_sc[tid + 256] = sc;
                s_top_blk[tid + 256] = g;
            }
            __syncthreads();
            qsa_bitonic_sort_512_desc(s_top_sc, s_top_blk, tid);
            cur = tok_start + init_cnt;
        }

        if (cur < tok_end) {
            if (tid == 0) s_cand_cnt = 0;
            __syncthreads();

            float thresh_sc = s_top_sc[need_mid - 1];
            int32_t thresh_blk = s_top_blk[need_mid - 1];
            for (int sub = cur; sub < tok_end; sub += 256) {
                const int g = sub + tid;
                if (g < tok_end) {
                    const float sc =
                        (req_block_table[g >> 2] >= 0) ? tok_scores[g - tile_base] : -FLT_MAX;
                    if (qsa_cand_better(sc, g, thresh_sc, thresh_blk)) {
                        const int slot = atomicAdd(&s_cand_cnt, 1);
                        s_cand_sc[slot] = sc;
                        s_cand_blk[slot] = g;
                    }
                }
                __syncthreads();
                const int cnt = s_cand_cnt;
                __syncthreads();
                const bool last_step = (sub + 256 >= tok_end);
                if (cnt > 0 && (cnt > 256 || last_step)) {
                    if (tid >= cnt) {
                        s_cand_sc[tid] = -FLT_MAX;
                        s_cand_blk[tid] = -1;
                    }
                    if (tid + 256 >= cnt) {
                        s_cand_sc[tid + 256] = -FLT_MAX;
                        s_cand_blk[tid + 256] = -1;
                    }
                    __syncthreads();
                    qsa_bitonic_sort_512_desc(s_cand_sc, s_cand_blk, tid);
#pragma unroll
                    for (int half_idx = 0; half_idx < 512; half_idx += 256) {
                        const int i = tid + half_idx;
                        const int mirror = 511 - i;
                        if (qsa_cand_better(
                                s_cand_sc[mirror], s_cand_blk[mirror], s_top_sc[i], s_top_blk[i])) {
                            s_top_sc[i] = s_cand_sc[mirror];
                            s_top_blk[i] = s_cand_blk[mirror];
                        }
                    }
                    __syncthreads();
                    qsa_bitonic_merge_512_desc(s_top_sc, s_top_blk, tid);
                    if (tid == 0) s_cand_cnt = 0;
                    __syncthreads();
                    thresh_sc = s_top_sc[need_mid - 1];
                    thresh_blk = s_top_blk[need_mid - 1];
                }
            }
        }
    }

    if (!is_last_tile) {
        tok_run_sc[tid] = s_top_sc[tid];
        tok_run_blk[tid] = s_top_blk[tid];
        tok_run_sc[tid + 256] = s_top_sc[tid + 256];
        tok_run_blk[tid + 256] = s_top_blk[tid + 256];
        return;
    }

    // Final tile: mask entries beyond `need_mid`, sort ascending by logical group index, and emit.
#pragma unroll
    for (int half_idx = 0; half_idx < 512; half_idx += 256) {
        const int i = tid + half_idx;
        if (i >= need_mid || s_top_blk[i] < 0) {
            s_top_blk[i] = 0x7fffffff;
        }
    }
    __syncthreads();
    if (need_mid > 0 && mid_end > mid_start) {
        qsa_bitonic_sort_512_i32_asc(s_top_blk, tid);
    }

    const int avail_mid = (mid_end > mid_start) ? (mid_end - mid_start) : 0;
    const int valid_mid = (need_mid < avail_mid) ? need_mid : avail_mid;
    const int prefix_cnt = (mid_start < comp_budget) ? mid_start : comp_budget;
    const int rem_after_prefix = comp_budget - prefix_cnt;
    const int mid_cnt = (valid_mid < rem_after_prefix) ? valid_mid : rem_after_prefix;
    const int rem_after_mid = rem_after_prefix - mid_cnt;
    const int suffix_avail = num_comp_groups - mid_end;
    const int suffix_cnt = (suffix_avail < rem_after_mid) ? suffix_avail : rem_after_mid;
    const int comp_out = prefix_cnt + mid_cnt + suffix_cnt;
    const int total_out =
        (has_tail_group && comp_out < select_k_blocks) ? (comp_out + 1) : comp_out;

    if (tid == 0) {
        out_num_selected_blocks[tok] = total_out;
    }
    for (int out_idx = tid; out_idx < select_k_blocks; out_idx += blockDim.x) {
        if (out_idx < total_out) {
            int32_t g;
            if (out_idx < prefix_cnt) {
                g = out_idx;
            } else if (out_idx < prefix_cnt + mid_cnt) {
                g = s_top_blk[out_idx - prefix_cnt];
            } else if (out_idx < comp_out) {
                g = mid_end + (out_idx - prefix_cnt - mid_cnt);
            } else {
                g = num_comp_groups;
            }
            const int32_t phys_page = req_block_table[g >> 2];
            dst_log[out_idx] = g;
            dst_phys[out_idx] = (phys_page >= 0) ? (phys_page * 4 + (g & 3)) : -1;
        } else {
            dst_log[out_idx] = -1;
            dst_phys[out_idx] = -1;
        }
    }
}

__device__ __forceinline__ void qsa_bitonic_merge_top512(
    float* top_sc,
    int32_t* top_blk,
    const float* cand_sc,
    const int32_t* cand_blk,
    int tid) {
#pragma unroll
    for (int half_idx = 0; half_idx < 512; half_idx += 256) {
        const int i = tid + half_idx;
        const int mirror = 511 - i;
        if (qsa_cand_better(cand_sc[mirror], cand_blk[mirror], top_sc[i], top_blk[i])) {
            top_sc[i] = cand_sc[mirror];
            top_blk[i] = cand_blk[mirror];
        }
    }
    __syncthreads();
    qsa_bitonic_merge_512_desc(top_sc, top_blk, tid);
}

// Parallel split top-512 reduction over `scores_buf` for `total_tokens <= 16` decode/verify.
// Grid: `(num_splits, total_tokens)`, block: `256`. Each CTA scans 1/num_splits of the live
// middle range `[mid_start, mid_end)` and emits its sorted descending top-`<= 512` into
// `split_sc` / `split_blk`, keeping 64+ SMs busy even for `M = 1..4` at 64K-262K context.
__global__ void qsa_merge_topk_split_f16_kernel(
    const float* __restrict__ scores_buf,
    warp34_attention_batch batch,
    float* __restrict__ split_sc,
    int32_t* __restrict__ split_blk,
    int tile_base,
    int tile_stride,
    int select_k_blocks,
    int sink_blocks,
    int recent_blocks,
    int num_splits) {
    const int split_id = (int)blockIdx.x;
    const int tok = (int)blockIdx.y;
    if (tok >= batch.total_tokens || split_id >= num_splits) return;
    int req = -1;
    for (int r = 0; r < batch.num_reqs; ++r) {
        if (tok >= batch.query_start_loc[r] && tok < batch.query_start_loc[r + 1]) {
            req = r;
            break;
        }
    }
    if (req < 0) return;
    if (batch.valid_req_mask != nullptr && batch.valid_req_mask[req] == 0) return;

    const int q_start = batch.query_start_loc[req];
    const int ctx_before =
        (batch.context_lens_before != nullptr) ? batch.context_lens_before[req] : 0;
    const int token_pos = ctx_before + (tok - q_start);
    const int num_comp_groups = (token_pos + 1) >> 2;
    const bool has_tail = ((token_pos + 1) & 3) != 0;
    const int max_comp = (select_k_blocks > 512) ? 512 : select_k_blocks;
    if (num_comp_groups + (has_tail ? 1 : 0) <= select_k_blocks && num_comp_groups <= max_comp) {
        return;
    }

    const int comp_budget = (select_k_blocks - (has_tail ? 1 : 0) < max_comp)
        ? (select_k_blocks - (has_tail ? 1 : 0))
        : max_comp;
    const int mid_start = (sink_blocks < num_comp_groups) ? sink_blocks : num_comp_groups;
    const int mid_end =
        ((num_comp_groups - recent_blocks) > mid_start) ? (num_comp_groups - recent_blocks) : mid_start;
    const int forced_groups = mid_start + (num_comp_groups - mid_end);
    const int need_mid = (comp_budget > forced_groups) ? (comp_budget - forced_groups) : 0;
    if (need_mid <= 0 || mid_end <= mid_start) return;

    const int tid = threadIdx.x;
    const size_t out_off = ((size_t)tok * (size_t)num_splits + (size_t)split_id) * 512u;
    float* dst_sc = split_sc + out_off;
    int32_t* dst_blk = split_blk + out_off;

    const int mid_count = mid_end - mid_start;
    const int per_split = (mid_count + num_splits - 1) / num_splits;
    const int s_start = mid_start + split_id * per_split;
    const int s_end_raw = s_start + per_split;
    const int s_end = (s_end_raw < mid_end) ? s_end_raw : mid_end;
    if (s_start >= s_end) {
        dst_sc[tid] = -INFINITY;
        dst_blk[tid] = -1;
        dst_sc[tid + 256] = -INFINITY;
        dst_blk[tid + 256] = -1;
        return;
    }

    __shared__ float top_sc[512];
    __shared__ int32_t top_blk[512];
    __shared__ float cand_sc[512];
    __shared__ int32_t cand_blk[512];
    __shared__ int cand_count;

    top_sc[tid] = -INFINITY;
    top_blk[tid] = -1;
    top_sc[tid + 256] = -INFINITY;
    top_blk[tid + 256] = -1;
    if (tid == 0) cand_count = 0;
    __syncthreads();

    const float* score_row = scores_buf + (size_t)tok * (size_t)tile_stride;
    float thresh_sc = -INFINITY;
    int32_t thresh_blk = -1;

    for (int g0 = s_start; g0 < s_end; g0 += 256) {
        const int g = g0 + tid;
        if (g < s_end) {
            const float sc = score_row[g - tile_base];
            if (qsa_cand_better(sc, g, thresh_sc, thresh_blk)) {
                const int pos = atomicAdd(&cand_count, 1);
                cand_sc[pos] = sc;
                cand_blk[pos] = g;
            }
        }
        __syncthreads();
        const int cnt = cand_count;
        __syncthreads();
        if (cnt > 256 || (g0 + 256 >= s_end && cnt > 0)) {
            if (tid >= cnt) {
                cand_sc[tid] = -INFINITY;
                cand_blk[tid] = -1;
            }
            if (tid + 256 >= cnt) {
                cand_sc[tid + 256] = -INFINITY;
                cand_blk[tid + 256] = -1;
            }
            __syncthreads();
            qsa_bitonic_sort_512_desc(cand_sc, cand_blk, tid);
            qsa_bitonic_merge_top512(top_sc, top_blk, cand_sc, cand_blk, tid);
            if (tid == 0) cand_count = 0;
            __syncthreads();
            thresh_sc = top_sc[need_mid - 1];
            thresh_blk = top_blk[need_mid - 1];
        }
    }

    dst_sc[tid] = top_sc[tid];
    dst_blk[tid] = top_blk[tid];
    dst_sc[tid + 256] = top_sc[tid + 256];
    dst_blk[tid + 256] = top_blk[tid + 256];
}

// Final top-512 merge across `num_splits` sorted split outputs for `total_tokens <= 16`.
// Exploits descending sort order per split with early-break against `top[need_mid - 1]`.
__global__ void qsa_merge_topk_final_f16_kernel(
    warp34_attention_batch batch,
    const float* __restrict__ split_sc,
    const int32_t* __restrict__ split_blk,
    int32_t* __restrict__ out_selected_phys_blocks,
    int32_t* __restrict__ out_selected_logical_blocks,
    int32_t* __restrict__ out_num_selected_blocks,
    int32_t* __restrict__ out_token_seq_pos,
    int select_k_blocks,
    int sink_blocks,
    int recent_blocks,
    int num_splits) {
    const int tok = (int)blockIdx.x;
    if (tok >= batch.total_tokens) return;
    const int tid = threadIdx.x;
    int32_t* dst_phys = out_selected_phys_blocks + (size_t)tok * (size_t)select_k_blocks;
    int32_t* dst_log = out_selected_logical_blocks + (size_t)tok * (size_t)select_k_blocks;

    const bool tok_masked =
        (batch.valid_token_mask != nullptr && batch.valid_token_mask[tok] == 0);
    int req = -1;
    if (!tok_masked) {
        for (int r = 0; r < batch.num_reqs; ++r) {
            if (tok >= batch.query_start_loc[r] && tok < batch.query_start_loc[r + 1]) {
                req = r;
                break;
            }
        }
    }
    if (tok_masked || req < 0 ||
        (batch.valid_req_mask != nullptr && batch.valid_req_mask[req] == 0)) {
        if (tid == 0) {
            out_num_selected_blocks[tok] = 0;
            out_token_seq_pos[tok] = 0;
        }
        for (int out_idx = tid; out_idx < select_k_blocks; out_idx += blockDim.x) {
            dst_log[out_idx] = -1;
            dst_phys[out_idx] = -1;
        }
        return;
    }

    const int q_start = batch.query_start_loc[req];
    const int ctx_before =
        (batch.context_lens_before != nullptr) ? batch.context_lens_before[req] : 0;
    const int token_pos = ctx_before + (tok - q_start);
    const int num_comp_groups = (token_pos + 1) >> 2;
    const bool has_tail_group = ((token_pos + 1) & 3) != 0;
    const int num_valid_groups = num_comp_groups + (has_tail_group ? 1 : 0);
    const int max_comp = (select_k_blocks > 512) ? 512 : select_k_blocks;
    const int32_t* req_block_table = batch.block_tables + (size_t)req * batch.max_blocks_per_req;

    if (tid == 0) {
        out_token_seq_pos[tok] = token_pos;
    }

    if (num_valid_groups <= select_k_blocks && num_comp_groups <= max_comp) {
        if (tid == 0) {
            out_num_selected_blocks[tok] = num_valid_groups;
        }
        for (int out_idx = tid; out_idx < select_k_blocks; out_idx += blockDim.x) {
            if (out_idx < num_valid_groups) {
                const int32_t phys_page = req_block_table[out_idx >> 2];
                dst_log[out_idx] = out_idx;
                dst_phys[out_idx] = (phys_page >= 0) ? (phys_page * 4 + (out_idx & 3)) : -1;
            } else {
                dst_log[out_idx] = -1;
                dst_phys[out_idx] = -1;
            }
        }
        return;
    }

    const int comp_budget = (select_k_blocks - (has_tail_group ? 1 : 0) < max_comp)
        ? (select_k_blocks - (has_tail_group ? 1 : 0))
        : max_comp;
    const int mid_start = (sink_blocks < num_comp_groups) ? sink_blocks : num_comp_groups;
    const int mid_end =
        ((num_comp_groups - recent_blocks) > mid_start) ? (num_comp_groups - recent_blocks) : mid_start;
    const int forced_groups = mid_start + (num_comp_groups - mid_end);
    const int need_mid = (comp_budget > forced_groups) ? (comp_budget - forced_groups) : 0;

    __shared__ float top_sc[512];
    __shared__ int32_t top_blk[512];
    __shared__ float cand_sc[512];
    __shared__ int32_t cand_blk[512];
    __shared__ int cand_count;

    if (need_mid > 0 && mid_end > mid_start) {
        const size_t base0 = ((size_t)tok * (size_t)num_splits) * 512u;
        top_sc[tid] = split_sc[base0 + tid];
        top_blk[tid] = split_blk[base0 + tid];
        top_sc[tid + 256] = split_sc[base0 + tid + 256];
        top_blk[tid + 256] = split_blk[base0 + tid + 256];
        if (tid == 0) cand_count = 0;
        __syncthreads();

        float thresh_sc = top_sc[need_mid - 1];
        int32_t thresh_blk = top_blk[need_mid - 1];

        for (int s = 1; s < num_splits; ++s) {
            const size_t s_off = ((size_t)tok * (size_t)num_splits + (size_t)s) * 512u;
            const float* src_sc = split_sc + s_off;
            const int32_t* src_blk = split_blk + s_off;
            const float head_sc = src_sc[0];
            const int32_t head_blk = src_blk[0];
            if (head_blk < 0 || !qsa_cand_better(head_sc, head_blk, thresh_sc, thresh_blk)) {
                continue;
            }
            for (int half = 0; half < 2; ++half) {
                const int j = half * 256 + tid;
                if (j < need_mid) {
                    const int32_t blk = src_blk[j];
                    if (blk >= 0) {
                        const float sc = src_sc[j];
                        if (qsa_cand_better(sc, blk, thresh_sc, thresh_blk)) {
                            const int pos = atomicAdd(&cand_count, 1);
                            cand_sc[pos] = sc;
                            cand_blk[pos] = blk;
                        }
                    }
                }
                __syncthreads();
                const int cnt = cand_count;
                __syncthreads();
                if (cnt > 256) {
                    if (tid >= cnt) {
                        cand_sc[tid] = -INFINITY;
                        cand_blk[tid] = -1;
                    }
                    if (tid + 256 >= cnt) {
                        cand_sc[tid + 256] = -INFINITY;
                        cand_blk[tid + 256] = -1;
                    }
                    __syncthreads();
                    qsa_bitonic_sort_512_desc(cand_sc, cand_blk, tid);
                    qsa_bitonic_merge_top512(top_sc, top_blk, cand_sc, cand_blk, tid);
                    if (tid == 0) cand_count = 0;
                    __syncthreads();
                    thresh_sc = top_sc[need_mid - 1];
                    thresh_blk = top_blk[need_mid - 1];
                }
                if (half == 0 && (need_mid <= 256 || src_blk[255] < 0 ||
                                  !qsa_cand_better(src_sc[255], src_blk[255], thresh_sc, thresh_blk))) {
                    break;
                }
            }
        }
        const int final_cnt = cand_count;
        if (final_cnt > 0) {
            if (tid >= final_cnt) {
                cand_sc[tid] = -INFINITY;
                cand_blk[tid] = -1;
            }
            if (tid + 256 >= final_cnt) {
                cand_sc[tid + 256] = -INFINITY;
                cand_blk[tid + 256] = -1;
            }
            __syncthreads();
            qsa_bitonic_sort_512_desc(cand_sc, cand_blk, tid);
            qsa_bitonic_merge_top512(top_sc, top_blk, cand_sc, cand_blk, tid);
            __syncthreads();
        }
    } else {
        top_blk[tid] = 0x7fffffff;
        top_blk[tid + 256] = 0x7fffffff;
        __syncthreads();
    }

#pragma unroll
    for (int half_idx = 0; half_idx < 512; half_idx += 256) {
        const int i = tid + half_idx;
        if (i >= need_mid || top_blk[i] < 0) {
            top_blk[i] = 0x7fffffff;
        }
    }
    __syncthreads();
    if (need_mid > 0 && mid_end > mid_start) {
        qsa_bitonic_sort_512_i32_asc(top_blk, tid);
    }

    const int avail_mid = (mid_end > mid_start) ? (mid_end - mid_start) : 0;
    const int valid_mid = (need_mid < avail_mid) ? need_mid : avail_mid;
    const int prefix_cnt = (mid_start < comp_budget) ? mid_start : comp_budget;
    const int rem_after_prefix = comp_budget - prefix_cnt;
    const int mid_cnt = (valid_mid < rem_after_prefix) ? valid_mid : rem_after_prefix;
    const int rem_after_mid = rem_after_prefix - mid_cnt;
    const int suffix_avail = num_comp_groups - mid_end;
    const int suffix_cnt = (suffix_avail < rem_after_mid) ? suffix_avail : rem_after_mid;
    const int comp_out = prefix_cnt + mid_cnt + suffix_cnt;
    const int total_out =
        (has_tail_group && comp_out < select_k_blocks) ? (comp_out + 1) : comp_out;

    if (tid == 0) {
        out_num_selected_blocks[tok] = total_out;
    }
    for (int out_idx = tid; out_idx < select_k_blocks; out_idx += blockDim.x) {
        if (out_idx < total_out) {
            int32_t g;
            if (out_idx < prefix_cnt) {
                g = out_idx;
            } else if (out_idx < prefix_cnt + mid_cnt) {
                g = top_blk[out_idx - prefix_cnt];
            } else if (out_idx < comp_out) {
                g = mid_end + (out_idx - prefix_cnt - mid_cnt);
            } else {
                g = num_comp_groups;
            }
            const int32_t phys_page = req_block_table[g >> 2];
            dst_log[out_idx] = g;
            dst_phys[out_idx] = (phys_page >= 0) ? (phys_page * 4 + (g & 3)) : -1;
        } else {
            dst_log[out_idx] = -1;
            dst_phys[out_idx] = -1;
        }
    }
}

// Tensor-Core (`mma.sync.aligned.m16n8k16`) GQA + Split-K QSA kernel for `TQ4`/`Q8_0`/`FP16` KV caches
// (`head_dim = 256`, `4 <= full_gqa <= 16`, `num_splits >= 1`). Processes all `full_gqa` Q-heads per
// KV-head in a single CTA over 16-KV-token tiles (4 QSA 4-token groups per iteration), eliminating
// redundant KV loads and accelerating `Q @ K^T` and `P @ V` on Tensor Cores.
template <bool APPLY_HAD64 = false>
__global__ void __launch_bounds__(128, 2) qsa_sparse_paged_attn_mma_f16_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ gate,
    warp34_kv_layer_layout kv_layout,
    const int32_t* __restrict__ selected_phys_blocks,
    const int32_t* __restrict__ selected_logical_blocks,
    const int32_t* __restrict__ num_selected_blocks,
    const int32_t* __restrict__ token_seq_pos,
    const uint8_t* __restrict__ valid_token_mask,
    __half* __restrict__ out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_d,
    float* __restrict__ partial_acc,
    int num_tokens,
    int local_q_heads,
    int select_k_blocks,
    int num_splits,
    float sm_scale) {
    const int tok = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int split_idx = blockIdx.z;
    if (tok >= num_tokens || kv_head >= kv_layout.local_kv_heads || split_idx >= num_splits) return;
    const int full_gqa = local_q_heads / kv_layout.local_kv_heads;
    const int q_head_base = kv_head * full_gqa;

    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) {
        if (num_splits > 1) {
            if (threadIdx.x < full_gqa) {
                const size_t slot =
                    ((size_t)tok * local_q_heads + (q_head_base + threadIdx.x)) * num_splits +
                    split_idx;
                partial_m[slot] = -FLT_MAX;
                partial_d[slot] = 0.0f;
            }
        } else {
            for (int h = 0; h < full_gqa; ++h) {
                __half* dst_head = out + ((size_t)tok * local_q_heads + (q_head_base + h)) * 256;
                for (int d = threadIdx.x; d < 256; d += blockDim.x) {
                    dst_head[d] = __float2half(0.0f);
                }
            }
        }
        return;
    }

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;

    union __align__(16) QsaMmaSmem {
        struct {
            __half q[16][256];
            __half kv[16][264];
            float score_part[4][16][16];
            __half p[16][16];
            float m[16];
            float d[16];
            float alpha[16];
            uint8_t valid[16];
        } loop;
        float out_f32[16][260];
    };
    __shared__ QsaMmaSmem smem;

    for (int h = wid; h < 16; h += 4) {
        if (h < full_gqa) {
            const int q_head = q_head_base + h;
            const __half* q_head_ptr = q + ((size_t)tok * local_q_heads + q_head) * 256;
            float q_reg[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = lane + 32 * j;
                q_reg[j] = __half2float(q_head_ptr[col]);
                if (kv_layout.k_transform == WARP34_KV_TRANSFORM_RADEMACHER_WHT256) {
                    q_reg[j] *= kTq4Signs256[col];
                }
            }
            if (kv_layout.k_transform == WARP34_KV_TRANSFORM_RADEMACHER_WHT256) {
                qsa_wht256_warp(q_reg, lane);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                smem.loop.q[h][lane + 32 * j] = __float2half(q_reg[j]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                smem.loop.q[h][lane + 32 * j] = __float2half(0.0f);
            }
        }
    }
    if (tid < 16) {
        smem.loop.m[tid] = -FLT_MAX;
        smem.loop.d[tid] = 0.0f;
        smem.loop.alpha[tid] = 1.0f;
    }
    __syncthreads();

    const int n_sel = num_selected_blocks[tok];
    const int seq_pos = token_seq_pos[tok];
    const int t_total = n_sel * 4;
    const int groups_per_page = kv_layout.block_size >> 2;
    const bool gpp_pow2 = (groups_per_page > 0) && ((groups_per_page & (groups_per_page - 1)) == 0);
    const int gpp_shift = gpp_pow2 ? (__ffs(groups_per_page) - 1) : 0;
    const int gpp_mask = groups_per_page - 1;
    const float tq4_lut = kTq4D256Centroids[lane & 15];

    const int32_t* tok_phys = selected_phys_blocks + (size_t)tok * select_k_blocks;
    const int32_t* tok_log = selected_logical_blocks + (size_t)tok * select_k_blocks;
    const uint8_t* k_base = reinterpret_cast<const uint8_t*>((uintptr_t)kv_layout.k_base) +
                            (size_t)kv_head * kv_layout.k_head_stride_bytes;
    const uint8_t* v_base = reinterpret_cast<const uint8_t*>((uintptr_t)kv_layout.v_base) +
                            (size_t)kv_head * kv_layout.v_head_stride_bytes;

    // Each warp accumulates 64 output columns (`8` N=8 tiles) across all 16 rows.
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const int k_warp_base = wid * 64;
    const int n_warp_base = wid * 64;

    const int total_tiles = (t_total + 15) >> 4;
    const int tiles_per_split =
        (num_splits > 1) ? ((total_tiles + num_splits - 1) / num_splits) : total_tiles;
    const int t_start = (num_splits > 1) ? (split_idx * tiles_per_split * 16) : 0;
    const int t_end_raw = t_start + tiles_per_split * 16;
    const int t_end = (t_end_raw < t_total) ? t_end_raw : t_total;

    for (int tile_t = t_start; tile_t < t_end; tile_t += 16) {
        // 1. Dequantize 16 K tokens (4 tokens per warp) into `smem.loop.kv[0..15][0..255]`.
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int local_t = wid * 4 + s;
            const int t_idx = tile_t + local_t;
            bool ok = false;
            int32_t phys_page = 0;
            int page_off = 0;
            if (t_idx < t_total) {
                const int grp_idx = t_idx >> 2;
                const int grp_off = t_idx & 3;
                const int32_t phys_grp = tok_phys[grp_idx];
                const int32_t log_grp = tok_log[grp_idx];
                const int kv_pos = log_grp * 4 + grp_off;
                if (phys_grp >= 0 && kv_pos <= seq_pos) {
                    ok = true;
                    phys_page = gpp_pow2 ? (phys_grp >> gpp_shift) : (phys_grp / groups_per_page);
                    page_off =
                        (gpp_pow2 ? (phys_grp & gpp_mask) : (phys_grp % groups_per_page)) * 4 +
                        grp_off;
                }
            }
            if (lane == 0) {
                smem.loop.valid[local_t] = ok ? 1u : 0u;
            }
            if (ok) {
                const uint8_t* k_ptr = k_base +
                                       (size_t)phys_page * kv_layout.k_page_stride_bytes +
                                       (size_t)page_off * kv_layout.k_token_stride_bytes;
                qsa_dequant_kv_row_to_smem_warp(
                    k_ptr, smem.loop.kv[local_t], kv_layout.k_format, tq4_lut, lane);
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(smem.loop.kv[local_t] + lane * 8) = z4;
            }
        }
        __syncthreads();

        // 2. Q @ K^T (16x64 @ 64x16 per warp) via 8 `m16n8k16` MMAs.
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = k_warp_base + ks * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.q[g][k0 + t4 * 2]);
            const uint32_t a1 =
                *reinterpret_cast<const uint32_t*>(&smem.loop.q[g + 8][k0 + t4 * 2]);
            const uint32_t a2 =
                *reinterpret_cast<const uint32_t*>(&smem.loop.q[g][k0 + t4 * 2 + 8]);
            const uint32_t a3 =
                *reinterpret_cast<const uint32_t*>(&smem.loop.q[g + 8][k0 + t4 * 2 + 8]);

            const uint32_t b0_0 =
                *reinterpret_cast<const uint32_t*>(&smem.loop.kv[g][k0 + t4 * 2]);
            const uint32_t b1_0 =
                *reinterpret_cast<const uint32_t*>(&smem.loop.kv[g][k0 + t4 * 2 + 8]);
            qsa_mma_m16n8k16_f32_f16(
                s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0_0, b1_0, s0_0, s0_1, s0_2, s0_3);

            const uint32_t b0_1 =
                *reinterpret_cast<const uint32_t*>(&smem.loop.kv[g + 8][k0 + t4 * 2]);
            const uint32_t b1_1 =
                *reinterpret_cast<const uint32_t*>(&smem.loop.kv[g + 8][k0 + t4 * 2 + 8]);
            qsa_mma_m16n8k16_f32_f16(
                s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b0_1, b1_1, s1_0, s1_1, s1_2, s1_3);
        }

        smem.loop.score_part[wid][g][t4 * 2] = s0_0;
        smem.loop.score_part[wid][g][t4 * 2 + 1] = s0_1;
        smem.loop.score_part[wid][g + 8][t4 * 2] = s0_2;
        smem.loop.score_part[wid][g + 8][t4 * 2 + 1] = s0_3;
        smem.loop.score_part[wid][g][8 + t4 * 2] = s1_0;
        smem.loop.score_part[wid][g][8 + t4 * 2 + 1] = s1_1;
        smem.loop.score_part[wid][g + 8][8 + t4 * 2] = s1_2;
        smem.loop.score_part[wid][g + 8][8 + t4 * 2 + 1] = s1_3;
        __syncthreads();

        // 3. Online softmax across the 16 KV tokens (1 thread per Q-head, `tid < 16`).
        if (tid < 16) {
            if (tid < full_gqa) {
                float sc[16];
                float m_tile = -FLT_MAX;
#pragma unroll
                for (int t = 0; t < 16; ++t) {
                    if (smem.loop.valid[t]) {
                        const float v = (smem.loop.score_part[0][tid][t] +
                                         smem.loop.score_part[1][tid][t] +
                                         smem.loop.score_part[2][tid][t] +
                                         smem.loop.score_part[3][tid][t]) *
                                        sm_scale;
                        sc[t] = v;
                        m_tile = fmaxf(m_tile, v);
                    } else {
                        sc[t] = -FLT_MAX;
                    }
                }
                if (m_tile == -FLT_MAX) {
                    smem.loop.alpha[tid] = 1.0f;
#pragma unroll
                    for (int t = 0; t < 16; ++t) {
                        smem.loop.p[tid][t] = __float2half(0.0f);
                    }
                } else {
                    const float m_old = smem.loop.m[tid];
                    const float m_new = fmaxf(m_old, m_tile);
                    const float alpha = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
                    float d_tile = 0.0f;
#pragma unroll
                    for (int t = 0; t < 16; ++t) {
                        const float pv = smem.loop.valid[t] ? __expf(sc[t] - m_new) : 0.0f;
                        d_tile += pv;
                        smem.loop.p[tid][t] = __float2half(pv);
                    }
                    smem.loop.alpha[tid] = alpha;
                    smem.loop.m[tid] = m_new;
                    smem.loop.d[tid] = smem.loop.d[tid] * alpha + d_tile;
                }
            } else {
                smem.loop.alpha[tid] = 1.0f;
#pragma unroll
                for (int t = 0; t < 16; ++t) {
                    smem.loop.p[tid][t] = __float2half(0.0f);
                }
            }
        }

        // 4. Dequantize the same 16 V tokens into `smem.loop.kv[0..15][0..255]`.
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int local_t = wid * 4 + s;
            const int t_idx = tile_t + local_t;
            if (smem.loop.valid[local_t]) {
                const int grp_idx = t_idx >> 2;
                const int grp_off = t_idx & 3;
                const int32_t phys_grp = tok_phys[grp_idx];
                const int32_t phys_page =
                    gpp_pow2 ? (phys_grp >> gpp_shift) : (phys_grp / groups_per_page);
                const int page_off =
                    (gpp_pow2 ? (phys_grp & gpp_mask) : (phys_grp % groups_per_page)) * 4 +
                    grp_off;
                const uint8_t* v_ptr = v_base +
                                       (size_t)phys_page * kv_layout.v_page_stride_bytes +
                                       (size_t)page_off * kv_layout.v_token_stride_bytes;
                qsa_dequant_kv_row_to_smem_warp(
                    v_ptr, smem.loop.kv[local_t], kv_layout.v_format, tq4_lut, lane);
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(smem.loop.kv[local_t] + lane * 8) = z4;
            }
        }
        __syncthreads();

        // 5. Rescale `acc` by `alpha` and accumulate `P @ V` (`16x16 @ 16x64` per warp).
        const float alpha_lo = smem.loop.alpha[g];
        const float alpha_hi = smem.loop.alpha[g + 8];
        const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&smem.loop.p[g][t4 * 2]);
        const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&smem.loop.p[g + 8][t4 * 2]);
        const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&smem.loop.p[g][t4 * 2 + 8]);
        const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&smem.loop.p[g + 8][t4 * 2 + 8]);

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c_col = n_warp_base + nt * 8 + g;
            const __half2 vb0 =
                __halves2half2(smem.loop.kv[t4 * 2][c_col], smem.loop.kv[t4 * 2 + 1][c_col]);
            const __half2 vb1 = __halves2half2(
                smem.loop.kv[t4 * 2 + 8][c_col], smem.loop.kv[t4 * 2 + 9][c_col]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vb0);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&vb1);

            acc[nt][0] *= alpha_lo;
            acc[nt][1] *= alpha_lo;
            acc[nt][2] *= alpha_hi;
            acc[nt][3] *= alpha_hi;
            qsa_mma_m16n8k16_f32_f16(
                acc[nt][0],
                acc[nt][1],
                acc[nt][2],
                acc[nt][3],
                p0,
                p1,
                p2,
                p3,
                b0,
                b1,
                acc[nt][0],
                acc[nt][1],
                acc[nt][2],
                acc[nt][3]);
        }
        __syncthreads();
    }

    if (num_splits > 1) {
        if (tid < full_gqa) {
            const size_t slot =
                ((size_t)tok * local_q_heads + (q_head_base + tid)) * num_splits + split_idx;
            partial_m[slot] = smem.loop.m[tid];
            partial_d[slot] = smem.loop.d[tid];
        }
        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = n_warp_base + nt * 8 + t4 * 2;
            smem.out_f32[g][c0] = acc[nt][0];
            smem.out_f32[g][c0 + 1] = acc[nt][1];
            smem.out_f32[g + 8][c0] = acc[nt][2];
            smem.out_f32[g + 8][c0 + 1] = acc[nt][3];
        }
        __syncthreads();

        for (int h = wid; h < full_gqa; h += 4) {
            const size_t slot =
                ((size_t)tok * local_q_heads + (q_head_base + h)) * num_splits + split_idx;
            float* dst_acc = partial_acc + slot * 256;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = lane + 32 * j;
                dst_acc[col] = smem.out_f32[h][col];
            }
        }
        return;
    }

    // Normalize into registers BEFORE reusing `smem.out_f32` (which aliases `smem.loop.d`).
    const float inv_d_lo = (smem.loop.d[g] > 0.0f) ? (1.0f / smem.loop.d[g]) : 0.0f;
    const float inv_d_hi = (smem.loop.d[g + 8] > 0.0f) ? (1.0f / smem.loop.d[g + 8]) : 0.0f;
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c0 = n_warp_base + nt * 8 + t4 * 2;
        smem.out_f32[g][c0] = acc[nt][0] * inv_d_lo;
        smem.out_f32[g][c0 + 1] = acc[nt][1] * inv_d_lo;
        smem.out_f32[g + 8][c0] = acc[nt][2] * inv_d_hi;
        smem.out_f32[g + 8][c0 + 1] = acc[nt][3] * inv_d_hi;
    }
    __syncthreads();

    for (int h = wid; h < full_gqa; h += 4) {
        const int q_head = q_head_base + h;
        float out_v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out_v[j] = smem.out_f32[h][lane + 32 * j];
        }
        if (kv_layout.v_transform == WARP34_KV_TRANSFORM_RADEMACHER_WHT256) {
            qsa_wht256_warp(out_v, lane);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                out_v[j] *= kTq4Signs256[lane + 32 * j];
            }
        }
        const __half* gate_head = (gate != nullptr)
            ? (gate + ((size_t)tok * local_q_heads + q_head) * 256)
            : nullptr;
        __half* dst_head = out + ((size_t)tok * local_q_heads + q_head) * 256;
        __half* s_head =
            APPLY_HAD64 ? reinterpret_cast<__half*>(smem.out_f32[h]) : dst_head;
        if constexpr (APPLY_HAD64) {
            __syncwarp();
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = lane + 32 * j;
            float val = out_v[j];
            if (gate_head != nullptr) {
                const float gv = __half2float(gate_head[col]);
                val *= (1.0f / (1.0f + expf(-gv)));
            }
            s_head[col] = __float2half(val);
        }
        qsa_store_head256_warp<APPLY_HAD64>(dst_head, s_head, lane);
    }
}

// High-occupancy `GQA <= 8` specialization of `qsa_sparse_paged_attn_mma_f16_kernel` (Qwen4-35B:
// `full_gqa = 8`). Keeps `Q` permanently in 8 registers/thread (freeing `smem.q` completely),
// halves `acc` registers (`acc[8][2]`), halves `smem` (`21.5 KiB -> 10.8 KiB` for 4 CTAs/SM),
// hoists 4-token group page lookups once per warp per tile, and runs 128-thread parallel online
// softmax (1 thread per `(q_head, kv_tok)` with 16-lane butterfly reductions).
template <bool APPLY_HAD64 = false>
__global__ void __launch_bounds__(128, 4) qsa_sparse_paged_attn_mma_gqa8_f16_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ gate,
    warp34_kv_layer_layout kv_layout,
    const int32_t* __restrict__ selected_phys_blocks,
    const int32_t* __restrict__ selected_logical_blocks,
    const int32_t* __restrict__ num_selected_blocks,
    const int32_t* __restrict__ token_seq_pos,
    const uint8_t* __restrict__ valid_token_mask,
    __half* __restrict__ out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_d,
    float* __restrict__ partial_acc,
    int num_tokens,
    int local_q_heads,
    int select_k_blocks,
    int num_splits,
    float sm_scale) {
    const int tok = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int split_idx = blockIdx.z;
    if (tok >= num_tokens || kv_head >= kv_layout.local_kv_heads || split_idx >= num_splits) return;
    const int full_gqa = local_q_heads / kv_layout.local_kv_heads;
    const int q_head_base = kv_head * full_gqa;

    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) {
        if (num_splits > 1) {
            if (threadIdx.x < full_gqa) {
                const size_t slot =
                    ((size_t)tok * local_q_heads + (q_head_base + threadIdx.x)) * num_splits +
                    split_idx;
                partial_m[slot] = -FLT_MAX;
                partial_d[slot] = 0.0f;
            }
        } else {
            for (int h = 0; h < full_gqa; ++h) {
                __half* dst_head = out + ((size_t)tok * local_q_heads + (q_head_base + h)) * 256;
                for (int d = threadIdx.x; d < 256; d += blockDim.x) {
                    dst_head[d] = __float2half(0.0f);
                }
            }
        }
        return;
    }

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int k_warp_base = wid * 64;
    const int n_warp_base = wid * 64;

    union __align__(16) QsaMmaGqa8Smem {
        __half q_init[8][256];
        struct {
            __half kv[16][264];
            float score_part[4][8][16];
            __half p[8][16];
            float m[8];
            float d[8];
            float alpha[8];
            uint8_t valid[16];
        } loop;
        float out_f32[8][260];
    };
    __shared__ QsaMmaGqa8Smem smem;

    // Load & WHT-256 Q[0..full_gqa-1] into `smem.q_init`, then hoist into 8 registers/thread.
    for (int h = wid; h < 8; h += 4) {
        if (h < full_gqa) {
            const int q_head = q_head_base + h;
            const __half* q_head_ptr = q + ((size_t)tok * local_q_heads + q_head) * 256;
            float q_reg[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = lane + 32 * j;
                q_reg[j] = __half2float(q_head_ptr[col]);
                if (kv_layout.k_transform == WARP34_KV_TRANSFORM_RADEMACHER_WHT256) {
                    q_reg[j] *= kTq4Signs256[col];
                }
            }
            if (kv_layout.k_transform == WARP34_KV_TRANSFORM_RADEMACHER_WHT256) {
                qsa_wht256_warp(q_reg, lane);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                smem.q_init[h][lane + 32 * j] = __float2half(q_reg[j]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                smem.q_init[h][lane + 32 * j] = __float2half(0.0f);
            }
        }
    }
    __syncthreads();

    uint32_t qa0[4], qa2[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int k0 = k_warp_base + ks * 16;
        qa0[ks] = *reinterpret_cast<const uint32_t*>(&smem.q_init[g][k0 + t4 * 2]);
        qa2[ks] = *reinterpret_cast<const uint32_t*>(&smem.q_init[g][k0 + t4 * 2 + 8]);
    }
    __syncthreads();

    if (tid < 8) {
        smem.loop.m[tid] = -FLT_MAX;
        smem.loop.d[tid] = 0.0f;
        smem.loop.alpha[tid] = 1.0f;
    }
    __syncthreads();

    const int n_sel = num_selected_blocks[tok];
    const int seq_pos = token_seq_pos[tok];
    const int t_total = n_sel * 4;
    const int groups_per_page = kv_layout.block_size >> 2;
    const bool gpp_pow2 = (groups_per_page > 0) && ((groups_per_page & (groups_per_page - 1)) == 0);
    const int gpp_shift = gpp_pow2 ? (__ffs(groups_per_page) - 1) : 0;
    const int gpp_mask = groups_per_page - 1;
    const float tq4_lut = kTq4D256Centroids[lane & 15];

    const int32_t* tok_phys = selected_phys_blocks + (size_t)tok * select_k_blocks;
    const int32_t* tok_log = selected_logical_blocks + (size_t)tok * select_k_blocks;
    const uint8_t* k_base = reinterpret_cast<const uint8_t*>((uintptr_t)kv_layout.k_base) +
                            (size_t)kv_head * kv_layout.k_head_stride_bytes;
    const uint8_t* v_base = reinterpret_cast<const uint8_t*>((uintptr_t)kv_layout.v_base) +
                            (size_t)kv_head * kv_layout.v_head_stride_bytes;

    // Only rows 0..7 are active (`acc[nt][0..1]`), halving accumulator register pressure.
    float acc0[8], acc1[8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        acc0[nt] = 0.0f;
        acc1[nt] = 0.0f;
    }
    float m_running = -FLT_MAX;
    float d_running = 0.0f;

    const int total_tiles = (t_total + 15) >> 4;
    const int tiles_per_split =
        (num_splits > 1) ? ((total_tiles + num_splits - 1) / num_splits) : total_tiles;
    const int t_start = (num_splits > 1) ? (split_idx * tiles_per_split * 16) : 0;
    const int t_end_raw = t_start + tiles_per_split * 16;
    const int t_end = (t_end_raw < t_total) ? t_end_raw : t_total;

    const int sm_h = tid >> 4;   // 0..7 (for 128-thread parallel online softmax)
    const int sm_t = tid & 15;   // 0..15

    for (int tile_t = t_start; tile_t < t_end; tile_t += 16) {
        // 1. Hoist 4-token group page lookup ONCE per warp, then dequantize 4 K tokens.
        const int grp_idx = (tile_t >> 2) + wid;
        const bool grp_in_range = (grp_idx < n_sel);
        const int32_t phys_grp = grp_in_range ? tok_phys[grp_idx] : -1;
        const int32_t log_grp = grp_in_range ? tok_log[grp_idx] : 0;
        const bool grp_valid = (phys_grp >= 0);
        const int32_t phys_page =
            grp_valid ? (gpp_pow2 ? (phys_grp >> gpp_shift) : (phys_grp / groups_per_page)) : 0;
        const int page_off_base =
            grp_valid ? ((gpp_pow2 ? (phys_grp & gpp_mask) : (phys_grp % groups_per_page)) * 4) : 0;
        const int kv_pos_base = log_grp * 4;
        const uint8_t* k_page_ptr =
            k_base + (size_t)phys_page * kv_layout.k_page_stride_bytes +
            (size_t)page_off_base * kv_layout.k_token_stride_bytes;
        const uint8_t* v_page_ptr =
            v_base + (size_t)phys_page * kv_layout.v_page_stride_bytes +
            (size_t)page_off_base * kv_layout.v_token_stride_bytes;

        uint32_t valid_mask = 0u;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int local_t = wid * 4 + s;
            const bool ok = grp_valid && (kv_pos_base + s <= seq_pos);
            if (ok) valid_mask |= (1u << s);
            if (lane == 0) {
                smem.loop.valid[local_t] = ok ? 1u : 0u;
            }
            if (ok) {
                qsa_dequant_kv_row_to_smem_warp(
                    k_page_ptr + (size_t)s * kv_layout.k_token_stride_bytes,
                    smem.loop.kv[local_t],
                    kv_layout.k_format,
                    tq4_lut,
                    lane);
            } else {
                *reinterpret_cast<uint4*>(smem.loop.kv[local_t] + lane * 8) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. Q @ K^T (8x64 @ 64x16 per warp) from register-resident Q (`qa0`, `qa2`).
        float s0_0 = 0.0f, s0_1 = 0.0f, dmy0 = 0.0f, dmy1 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, dmy2 = 0.0f, dmy3 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k0 = k_warp_base + ks * 16;
            const uint32_t b0_0 =
                *reinterpret_cast<const uint32_t*>(&smem.loop.kv[g][k0 + t4 * 2]);
            const uint32_t b1_0 =
                *reinterpret_cast<const uint32_t*>(&smem.loop.kv[g][k0 + t4 * 2 + 8]);
            qsa_mma_m16n8k16_f32_f16(
                s0_0, s0_1, dmy0, dmy1, qa0[ks], 0u, qa2[ks], 0u, b0_0, b1_0,
                s0_0, s0_1, dmy0, dmy1);

            const uint32_t b0_1 =
                *reinterpret_cast<const uint32_t*>(&smem.loop.kv[g + 8][k0 + t4 * 2]);
            const uint32_t b1_1 =
                *reinterpret_cast<const uint32_t*>(&smem.loop.kv[g + 8][k0 + t4 * 2 + 8]);
            qsa_mma_m16n8k16_f32_f16(
                s1_0, s1_1, dmy2, dmy3, qa0[ks], 0u, qa2[ks], 0u, b0_1, b1_1,
                s1_0, s1_1, dmy2, dmy3);
        }

        smem.loop.score_part[wid][g][t4 * 2] = s0_0;
        smem.loop.score_part[wid][g][t4 * 2 + 1] = s0_1;
        smem.loop.score_part[wid][g][8 + t4 * 2] = s1_0;
        smem.loop.score_part[wid][g][8 + t4 * 2 + 1] = s1_1;
        __syncthreads();

        // 3. 128-thread parallel online softmax (1 thread per `(sm_h, sm_t)`).
        {
            const bool t_valid = (sm_h < full_gqa) && (smem.loop.valid[sm_t] != 0);
            const float sc = t_valid
                                 ? (smem.loop.score_part[0][sm_h][sm_t] +
                                    smem.loop.score_part[1][sm_h][sm_t] +
                                    smem.loop.score_part[2][sm_h][sm_t] +
                                    smem.loop.score_part[3][sm_h][sm_t]) *
                                       sm_scale
                                 : -FLT_MAX;
            float m_tile = sc;
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, off, 16));
            }
            const bool active = (sm_h < full_gqa) && (m_tile != -FLT_MAX);
            const float m_old = m_running;
            const float m_new = active ? fmaxf(m_old, m_tile) : m_old;
            const float pv = (active && t_valid) ? __expf(sc - m_new) : 0.0f;
            smem.loop.p[sm_h][sm_t] = __float2half(pv);
            float d_tile = pv;
#pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                d_tile += __shfl_xor_sync(0xffffffffu, d_tile, off, 16);
            }
            const float alpha =
                active ? ((m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new)) : 1.0f;
            if (active) {
                m_running = m_new;
                d_running = d_running * alpha + d_tile;
            }
            if (sm_t == 0) {
                smem.loop.alpha[sm_h] = alpha;
            }
        }

        // 4. Dequantize the same 4 V tokens per warp using the hoisted `v_page_ptr` & `valid_mask`.
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int local_t = wid * 4 + s;
            if ((valid_mask & (1u << s)) != 0u) {
                qsa_dequant_kv_row_to_smem_warp(
                    v_page_ptr + (size_t)s * kv_layout.v_token_stride_bytes,
                    smem.loop.kv[local_t],
                    kv_layout.v_format,
                    tq4_lut,
                    lane);
            } else {
                *reinterpret_cast<uint4*>(smem.loop.kv[local_t] + lane * 8) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 5. Rescale `acc` by `alpha` and accumulate `P @ V` (`8x16 @ 16x64` per warp).
        const float alpha_lo = smem.loop.alpha[g];
        const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&smem.loop.p[g][t4 * 2]);
        const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&smem.loop.p[g][t4 * 2 + 8]);

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c_col = n_warp_base + nt * 8 + g;
            const __half2 vb0 =
                __halves2half2(smem.loop.kv[t4 * 2][c_col], smem.loop.kv[t4 * 2 + 1][c_col]);
            const __half2 vb1 = __halves2half2(
                smem.loop.kv[t4 * 2 + 8][c_col], smem.loop.kv[t4 * 2 + 9][c_col]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vb0);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&vb1);

            acc0[nt] *= alpha_lo;
            acc1[nt] *= alpha_lo;
            float dmy_hi0 = 0.0f, dmy_hi1 = 0.0f;
            qsa_mma_m16n8k16_f32_f16(
                acc0[nt], acc1[nt], dmy_hi0, dmy_hi1,
                p0, 0u, p2, 0u, b0, b1,
                acc0[nt], acc1[nt], dmy_hi0, dmy_hi1);
        }
        __syncthreads();
    }

    if (sm_t == 0) {
        smem.loop.m[sm_h] = m_running;
        smem.loop.d[sm_h] = d_running;
    }
    __syncthreads();

    if (num_splits > 1) {
        if (tid < full_gqa) {
            const size_t slot =
                ((size_t)tok * local_q_heads + (q_head_base + tid)) * num_splits + split_idx;
            partial_m[slot] = smem.loop.m[tid];
            partial_d[slot] = smem.loop.d[tid];
        }
        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = n_warp_base + nt * 8 + t4 * 2;
            smem.out_f32[g][c0] = acc0[nt];
            smem.out_f32[g][c0 + 1] = acc1[nt];
        }
        __syncthreads();

        for (int h = wid; h < full_gqa; h += 4) {
            const size_t slot =
                ((size_t)tok * local_q_heads + (q_head_base + h)) * num_splits + split_idx;
            float* dst_acc = partial_acc + slot * 256;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = lane + 32 * j;
                dst_acc[col] = smem.out_f32[h][col];
            }
        }
        return;
    }

    const float inv_d_lo = (smem.loop.d[g] > 0.0f) ? (1.0f / smem.loop.d[g]) : 0.0f;
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int c0 = n_warp_base + nt * 8 + t4 * 2;
        smem.out_f32[g][c0] = acc0[nt] * inv_d_lo;
        smem.out_f32[g][c0 + 1] = acc1[nt] * inv_d_lo;
    }
    __syncthreads();

    for (int h = wid; h < full_gqa; h += 4) {
        const int q_head = q_head_base + h;
        float out_v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out_v[j] = smem.out_f32[h][lane + 32 * j];
        }
        if (kv_layout.v_transform == WARP34_KV_TRANSFORM_RADEMACHER_WHT256) {
            qsa_wht256_warp(out_v, lane);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                out_v[j] *= kTq4Signs256[lane + 32 * j];
            }
        }
        const __half* gate_head = (gate != nullptr)
            ? (gate + ((size_t)tok * local_q_heads + q_head) * 256)
            : nullptr;
        __half* dst_head = out + ((size_t)tok * local_q_heads + q_head) * 256;
        __half* s_head =
            APPLY_HAD64 ? reinterpret_cast<__half*>(smem.out_f32[h]) : dst_head;
        if constexpr (APPLY_HAD64) {
            __syncwarp();
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = lane + 32 * j;
            float val = out_v[j];
            if (gate_head != nullptr) {
                const float gv = __half2float(gate_head[col]);
                val *= (1.0f / (1.0f + expf(-gv)));
            }
            s_head[col] = __float2half(val);
        }
        qsa_store_head256_warp<APPLY_HAD64>(dst_head, s_head, lane);
    }
}

// 1-warp Split-K reduction kernel for `qsa_sparse_paged_attn_gqa_f16_kernel` (`num_splits` in 2..=32).
// Grid: (num_tokens, local_q_heads), Block: 32.
template <bool APPLY_HAD64 = false>
__global__ void qsa_sparse_paged_attn_merge_f16_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_d,
    const float* __restrict__ partial_acc,
    const __half* __restrict__ gate,
    const uint8_t* __restrict__ valid_token_mask,
    __half* __restrict__ out,
    int num_tokens,
    int local_q_heads,
    int num_splits,
    uint32_t v_transform) {
    const int tok = blockIdx.x;
    const int q_head = blockIdx.y;
    if (tok >= num_tokens || q_head >= local_q_heads) return;

    const int lane = threadIdx.x;
    __half* dst_head = out + ((size_t)tok * local_q_heads + q_head) * 256;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst_head[lane + 32 * j] = __float2half(0.0f);
        }
        return;
    }

    const size_t base_idx = ((size_t)tok * local_q_heads + q_head) * num_splits;
    const float m_s = (lane < num_splits) ? partial_m[base_idx + lane] : -FLT_MAX;
    const float d_s = (lane < num_splits) ? partial_d[base_idx + lane] : 0.0f;

    float m_all = (d_s > 0.0f) ? m_s : -FLT_MAX;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m_all = fmaxf(m_all, __shfl_xor_sync(0xffffffffu, m_all, off));
    }
    const float w_my = (d_s > 0.0f) ? expf(m_s - m_all) : 0.0f;
    const float d_all = qsa_warp_reduce_sum(d_s * w_my);
    const float inv_d = (d_all > 0.0f) ? (1.0f / d_all) : 0.0f;

    float out_v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < num_splits; ++s) {
        const float ws = __shfl_sync(0xffffffffu, w_my, s);
        if (ws > 0.0f) {
            const float* acc_s = partial_acc + (base_idx + s) * 256;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                out_v[j] += acc_s[lane + 32 * j] * ws;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out_v[j] *= inv_d;
    }

    if (v_transform == WARP34_KV_TRANSFORM_RADEMACHER_WHT256) {
        qsa_wht256_warp(out_v, lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out_v[j] *= kTq4Signs256[lane + 32 * j];
        }
    }

    const __half* gate_head = (gate != nullptr)
        ? (gate + ((size_t)tok * local_q_heads + q_head) * 256)
        : nullptr;
    __shared__ __align__(16) __half s_head_buf[256];
    __half* s_head = APPLY_HAD64 ? s_head_buf : dst_head;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = lane + 32 * j;
        float val = out_v[j];
        if (gate_head != nullptr) {
            const float g = __half2float(gate_head[col]);
            val *= (1.0f / (1.0f + expf(-g)));
        }
        s_head[col] = __float2half(val);
    }
    qsa_store_head256_warp<APPLY_HAD64>(dst_head, s_head, lane);
}

// Generic Sparse Paged GQA fallback (used when `local_kv_heads == 0`, `local_q_heads` is not
// divisible by `local_kv_heads`, or `head_dim != 256`; divisible GQA with `head_dim == 256`
// uses `qsa_sparse_paged_attn_gqa_f16_kernel` with `q_group_size` in `1..=6`).
// Grid: (num_tokens, local_q_heads), Block: 128 (4 warps, 8 dims per lane of head_dim=256).
template <bool APPLY_HAD64 = false>
__global__ void qsa_sparse_paged_attn_f16_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ gate,
    warp34_kv_layer_layout kv_layout,
    const int32_t* __restrict__ selected_phys_blocks,
    const int32_t* __restrict__ selected_logical_blocks,
    const int32_t* __restrict__ num_selected_blocks,
    const int32_t* __restrict__ token_seq_pos,
    const uint8_t* __restrict__ valid_token_mask,
    __half* __restrict__ out,
    int num_tokens,
    int local_q_heads,
    int select_k_blocks,
    float sm_scale) {
    const int tok = blockIdx.x;
    const int q_head = blockIdx.y;
    const int head_dim = kv_layout.head_dim;
    if (tok >= num_tokens || q_head >= local_q_heads) return;

    __half* dst_head = out + ((size_t)tok * local_q_heads + q_head) * head_dim;
    if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dst_head[d] = __float2half(0.0f);
        }
        return;
    }

    const int n_sel = num_selected_blocks[tok];
    const int seq_pos = token_seq_pos[tok];
    const int block_size = kv_layout.block_size;
    const int groups_per_page = block_size >> 2;
    const int gqa_group = local_q_heads / kv_layout.local_kv_heads;
    const int kv_head = q_head / gqa_group;

    const __half* q_head_ptr = q + ((size_t)tok * local_q_heads + q_head) * head_dim;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;

    float q_reg[8];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = lane + j * 32;
        q_reg[j] = (d < head_dim) ? (__half2float(q_head_ptr[d]) * sm_scale) : 0.0f;
    }
    if (head_dim == 256 && kv_layout.k_transform == WARP34_KV_TRANSFORM_RADEMACHER_WHT256) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            q_reg[j] *= kTq4Signs256[lane + 32 * j];
        }
        qsa_wht256_warp(q_reg, lane);
    }

    float m_i = -FLT_MAX;
    float d_i = 0.0f;

    const int32_t* tok_phys = selected_phys_blocks + (size_t)tok * select_k_blocks;
    const int32_t* tok_log = selected_logical_blocks + (size_t)tok * select_k_blocks;

    const uint8_t* k_base = reinterpret_cast<const uint8_t*>((uintptr_t)kv_layout.k_base);
    const uint8_t* v_base = reinterpret_cast<const uint8_t*>((uintptr_t)kv_layout.v_base);

    const int total_sel_tokens = n_sel * 4;
    for (int t_idx = wid; t_idx < total_sel_tokens; t_idx += num_warps) {
        const int grp_idx = t_idx >> 2;
        const int grp_off = t_idx & 3;
        const int32_t phys_grp = tok_phys[grp_idx];
        const int32_t log_grp = tok_log[grp_idx];
        const int kv_pos = log_grp * 4 + grp_off;
        if (phys_grp < 0 || kv_pos > seq_pos) continue;
        const int32_t phys_page = phys_grp / groups_per_page;
        const int page_off = (phys_grp % groups_per_page) * 4 + grp_off;

        const uint8_t* k_ptr =
            k_base + (size_t)phys_page * kv_layout.k_page_stride_bytes +
            (size_t)kv_head * kv_layout.k_head_stride_bytes +
            (size_t)page_off * kv_layout.k_token_stride_bytes;
        const uint8_t* v_ptr =
            v_base + (size_t)phys_page * kv_layout.v_page_stride_bytes +
            (size_t)kv_head * kv_layout.v_head_stride_bytes +
            (size_t)page_off * kv_layout.v_token_stride_bytes;

        float dot = 0.0f;
        if (head_dim == 256 && kv_layout.k_format == WARP34_KV_FORMAT_TQ4) {
            const qsa_block_tq4_0* k_blks = reinterpret_cast<const qsa_block_tq4_0*>(k_ptr);
            const float d0 = __half2float(k_blks[0].d);
            const float d1 = __half2float(k_blks[1].d);
            const int odd = lane & 1;
            float dot0 = 0.0f;
            float dot1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t p0 = k_blks[0].qs[(lane + 32 * j) >> 1];
                const uint8_t p1 = k_blks[1].qs[(lane + 32 * j) >> 1];
                const uint8_t n0 = odd ? (p0 >> 4) : (p0 & 0x0Fu);
                const uint8_t n1 = odd ? (p1 >> 4) : (p1 & 0x0Fu);
                dot0 += q_reg[j] * kTq4D256Centroids[n0];
                dot1 += q_reg[j + 4] * kTq4D256Centroids[n1];
            }
            dot = d0 * dot0 + d1 * dot1;
        } else if (head_dim == 256 && kv_layout.k_format == WARP34_KV_FORMAT_Q8_0) {
            const qsa_block_q8_0_64* k_blks = reinterpret_cast<const qsa_block_q8_0_64*>(k_ptr);
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float d = k_blks[sb].d;
                const float k0 = (float)k_blks[sb].qs[lane];
                const float k1 = (float)k_blks[sb].qs[lane + 32];
                dot += d * (q_reg[2 * sb] * k0 + q_reg[2 * sb + 1] * k1);
            }
#if __CUDA_ARCH__ >= 890
        } else if (head_dim == 256 && kv_layout.k_format == WARP34_KV_FORMAT_FP8_E4M3) {
            const qsa_block_fp8_e4m3_256* k_blk = reinterpret_cast<const qsa_block_fp8_e4m3_256*>(k_ptr);
            const float d0 = k_blk->d0;
            const float d1 = k_blk->d1;
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float d = (sb < 2) ? d0 : d1;
                const uint16_t bits = static_cast<uint16_t>(k_blk->qs[sb * 64 + lane]) |
                                      (static_cast<uint16_t>(k_blk->qs[sb * 64 + lane + 32]) << 8);
                const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(bits, __NV_E4M3);
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                dot += d * (q_reg[2 * sb] * f2.x + q_reg[2 * sb + 1] * f2.y);
            }
#endif
        } else {
            const __half* k_tok = reinterpret_cast<const __half*>(k_ptr);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = lane + j * 32;
                if (d < head_dim) {
                    dot += q_reg[j] * __half2float(k_tok[d]);
                }
            }
        }
        const float score = qsa_warp_reduce_sum(dot);
        const float m_new = fmaxf(m_i, score);
        const float alpha = expf(m_i - m_new);
        const float beta = expf(score - m_new);
        d_i = d_i * alpha + beta;
        m_i = m_new;

        if (head_dim == 256 && kv_layout.v_format == WARP34_KV_FORMAT_TQ4) {
            const qsa_block_tq4_0* v_blks = reinterpret_cast<const qsa_block_tq4_0*>(v_ptr);
            const float pd0 = beta * __half2float(v_blks[0].d);
            const float pd1 = beta * __half2float(v_blks[1].d);
            const int odd = lane & 1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t p0 = v_blks[0].qs[(lane + 32 * j) >> 1];
                const uint8_t p1 = v_blks[1].qs[(lane + 32 * j) >> 1];
                const uint8_t n0 = odd ? (p0 >> 4) : (p0 & 0x0Fu);
                const uint8_t n1 = odd ? (p1 >> 4) : (p1 & 0x0Fu);
                acc[j] = acc[j] * alpha + pd0 * kTq4D256Centroids[n0];
                acc[j + 4] = acc[j + 4] * alpha + pd1 * kTq4D256Centroids[n1];
            }
        } else if (head_dim == 256 && kv_layout.v_format == WARP34_KV_FORMAT_Q8_0) {
            const qsa_block_q8_0_64* v_blks = reinterpret_cast<const qsa_block_q8_0_64*>(v_ptr);
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float pd = beta * v_blks[sb].d;
                acc[2 * sb] = acc[2 * sb] * alpha + pd * (float)v_blks[sb].qs[lane];
                acc[2 * sb + 1] = acc[2 * sb + 1] * alpha + pd * (float)v_blks[sb].qs[lane + 32];
            }
#if __CUDA_ARCH__ >= 890
        } else if (head_dim == 256 && kv_layout.v_format == WARP34_KV_FORMAT_FP8_E4M3) {
            const qsa_block_fp8_e4m3_256* v_blk = reinterpret_cast<const qsa_block_fp8_e4m3_256*>(v_ptr);
            const float d0 = v_blk->d0;
            const float d1 = v_blk->d1;
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const float pd = beta * ((sb < 2) ? d0 : d1);
                const uint16_t bits = static_cast<uint16_t>(v_blk->qs[sb * 64 + lane]) |
                                      (static_cast<uint16_t>(v_blk->qs[sb * 64 + lane + 32]) << 8);
                const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(bits, __NV_E4M3);
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                acc[2 * sb]     = acc[2 * sb] * alpha + pd * f2.x;
                acc[2 * sb + 1] = acc[2 * sb + 1] * alpha + pd * f2.y;
            }
#endif
        } else {
            const __half* v_tok = reinterpret_cast<const __half*>(v_ptr);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = lane + j * 32;
                if (d < head_dim) {
                    acc[j] = acc[j] * alpha + beta * __half2float(v_tok[d]);
                }
            }
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_d[4];
    __shared__ float s_acc[4][256];

    if (lane == 0) {
        s_m[wid] = m_i;
        s_d[wid] = d_i;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = lane + j * 32;
        if (d < head_dim) {
            s_acc[wid][d] = acc[j];
        }
    }
    __syncthreads();

    float m_all = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_d[w] > 0.0f) {
            m_all = fmaxf(m_all, s_m[w]);
        }
    }
    float d_all = 0.0f;
    float w_scale[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_d[w] > 0.0f) {
            w_scale[w] = expf(s_m[w] - m_all);
            d_all += s_d[w] * w_scale[w];
        } else {
            w_scale[w] = 0.0f;
        }
    }
    const float inv_d = (d_all > 0.0f) ? (1.0f / d_all) : 0.0f;

    const __half* gate_head = (gate != nullptr)
        ? (gate + ((size_t)tok * local_q_heads + q_head) * head_dim)
        : nullptr;

    if (head_dim == 256 && kv_layout.v_transform == WARP34_KV_TRANSFORM_RADEMACHER_WHT256) {
        if (wid == 0) {
            float out_v[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = lane + 32 * j;
                float sum_v = s_acc[0][col] * w_scale[0]
                            + s_acc[1][col] * w_scale[1]
                            + s_acc[2][col] * w_scale[2]
                            + s_acc[3][col] * w_scale[3];
                out_v[j] = sum_v * inv_d;
            }
            qsa_wht256_warp(out_v, lane);
            __half* s_head = APPLY_HAD64 ? reinterpret_cast<__half*>(s_acc[0]) : dst_head;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = lane + 32 * j;
                float val = out_v[j] * kTq4Signs256[col];
                if (gate_head != nullptr) {
                    const float g = __half2float(gate_head[col]);
                    val *= (1.0f / (1.0f + expf(-g)));
                }
                s_head[col] = __float2half(val);
            }
            qsa_store_head256_warp<APPLY_HAD64>(dst_head, s_head, lane);
        }
        return;
    }

    __shared__ __align__(16) __half s_head_fallback[256];
    __half* s_head = APPLY_HAD64 ? s_head_fallback : dst_head;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float sum_v = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            sum_v += s_acc[w][d] * w_scale[w];
        }
        float val = sum_v * inv_d;
        if (gate_head != nullptr) {
            const float g = __half2float(gate_head[d]);
            val *= (1.0f / (1.0f + expf(-g)));
        }
        s_head[d] = __float2half(val);
    }
    if constexpr (APPLY_HAD64) {
        __syncthreads();
        if (wid == 0) {
            qsa_store_head256_warp<true>(dst_head, s_head, lane);
        }
    }
}

template <bool APPLY_HAD64 = false>
static int launch_qsa_sparse_paged_attn_f16(
    const warp34_exec* ex,
    const void* q,
    const void* gate,
    const warp34_kv_layer_layout* kv_layout,
    const int32_t* selected_phys_blocks,
    const int32_t* selected_logical_blocks,
    const int32_t* num_selected_blocks,
    const int32_t* token_seq_pos,
    const uint8_t* valid_token_mask,
    void* out,
    int num_tokens,
    int local_q_heads,
    int select_k_blocks,
    float sm_scale) {
    if (!ex || !q || !kv_layout || !selected_phys_blocks || !selected_logical_blocks ||
        !num_selected_blocks || !token_seq_pos || !out || num_tokens < 0 || local_q_heads <= 0 ||
        kv_layout->local_kv_heads <= 0 || (local_q_heads % kv_layout->local_kv_heads) != 0 ||
        kv_layout->head_dim != 256 || select_k_blocks < 0) {
        return (int)cudaErrorInvalidValue;
    }
    if ((kv_layout->k_format == WARP34_KV_FORMAT_FP8_E4M3 || kv_layout->v_format == WARP34_KV_FORMAT_FP8_E4M3) &&
        !qsa_current_device_supports_fp8_kv()) {
        return (int)cudaErrorNotSupported;
    }
    if (num_tokens == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(ex->stream);
    const int local_kv_heads = kv_layout->local_kv_heads;
    int q_group_size = 0;
    if (local_kv_heads > 0 && (local_q_heads % local_kv_heads) == 0) {
        const int full_gqa = local_q_heads / local_kv_heads;
        for (int cand = 6; cand >= 1; --cand) {
            if ((full_gqa % cand) == 0) {
                q_group_size = cand;
                break;
            }
        }
    }
    if (q_group_size >= 1 && q_group_size <= 6 && select_k_blocks > 0) {
        const int num_q_groups = local_q_heads / q_group_size;
        // Choose `target_splits` from `num_tokens` (independent of `local_q_heads` and constant
        // across `M = 1..16`) so Plain (`M = 1`), `MTP-3` (`M = 4`), and `DFlash2` (`M = 8..16`)
        // as well as `TP=1` and `TP=2` execute the exact same Split-K reduction tree.
        constexpr int kSplit8MaxTokens = 16;
        constexpr int kSplit4MaxTokens = 64;
        constexpr int kSplit2MaxTokens = 128;
        int target_splits = 1;
        if (num_tokens <= kSplit8MaxTokens) {
            target_splits = 8;
        } else if (num_tokens <= kSplit4MaxTokens) {
            target_splits = 4;
        } else if (num_tokens <= kSplit2MaxTokens) {
            target_splits = 2;
        }
        const int max_by_blocks = select_k_blocks >> 1;
        if (target_splits > max_by_blocks) {
            target_splits = (max_by_blocks >= 1) ? max_by_blocks : 1;
        }
        const size_t total_splits = (size_t)num_tokens * local_q_heads * target_splits;
        const size_t needed_bytes = total_splits * 258 * sizeof(float);
        const int num_splits =
            (target_splits > 1 && ex->scratch_ptr != 0 && ex->scratch_size >= needed_bytes)
                ? target_splits
                : 1;
        float* partial_m =
            (num_splits > 1) ? reinterpret_cast<float*>((uintptr_t)ex->scratch_ptr) : nullptr;
        float* partial_d = (num_splits > 1) ? (partial_m + total_splits) : nullptr;
        float* partial_acc = (num_splits > 1) ? (partial_d + total_splits) : nullptr;

        const int mma_full_gqa =
            (kv_layout->local_kv_heads > 0 && (local_q_heads % kv_layout->local_kv_heads) == 0)
                ? (local_q_heads / kv_layout->local_kv_heads)
                : 0;
        const bool mma_kv_supported =
            (kv_layout->k_format == WARP34_KV_FORMAT_TQ4 ||
             kv_layout->k_format == WARP34_KV_FORMAT_Q8_0 ||
             kv_layout->k_format == WARP34_KV_FORMAT_FP8_E4M3 ||
             kv_layout->k_format == WARP34_KV_FORMAT_FP16) &&
            (kv_layout->v_format == WARP34_KV_FORMAT_TQ4 ||
             kv_layout->v_format == WARP34_KV_FORMAT_Q8_0 ||
             kv_layout->v_format == WARP34_KV_FORMAT_FP8_E4M3 ||
             kv_layout->v_format == WARP34_KV_FORMAT_FP16);
        if (mma_kv_supported && mma_full_gqa >= 4 && mma_full_gqa <= 16) {
            dim3 mma_grid(num_tokens, kv_layout->local_kv_heads, num_splits);
            if (mma_full_gqa <= 8) {
                qsa_sparse_paged_attn_mma_gqa8_f16_kernel<APPLY_HAD64><<<mma_grid, 128, 0, stream>>>(
                    static_cast<const __half*>(q),
                    static_cast<const __half*>(gate),
                    *kv_layout,
                    selected_phys_blocks,
                    selected_logical_blocks,
                    num_selected_blocks,
                    token_seq_pos,
                    valid_token_mask,
                    static_cast<__half*>(out),
                    partial_m,
                    partial_d,
                    partial_acc,
                    num_tokens,
                    local_q_heads,
                    select_k_blocks,
                    num_splits,
                    sm_scale);
            } else {
                qsa_sparse_paged_attn_mma_f16_kernel<APPLY_HAD64><<<mma_grid, 128, 0, stream>>>(
                    static_cast<const __half*>(q),
                    static_cast<const __half*>(gate),
                    *kv_layout,
                    selected_phys_blocks,
                    selected_logical_blocks,
                    num_selected_blocks,
                    token_seq_pos,
                    valid_token_mask,
                    static_cast<__half*>(out),
                    partial_m,
                    partial_d,
                    partial_acc,
                    num_tokens,
                    local_q_heads,
                    select_k_blocks,
                    num_splits,
                    sm_scale);
            }
            if (num_splits > 1) {
                dim3 merge_grid(num_tokens, local_q_heads);
                qsa_sparse_paged_attn_merge_f16_kernel<APPLY_HAD64><<<merge_grid, 32, 0, stream>>>(
                    partial_m,
                    partial_d,
                    partial_acc,
                    static_cast<const __half*>(gate),
                    valid_token_mask,
                    static_cast<__half*>(out),
                    num_tokens,
                    local_q_heads,
                    num_splits,
                    kv_layout->v_transform);
            }
            return cudaGetLastError();
        }

        dim3 grid(num_tokens, num_q_groups, num_splits);
        qsa_sparse_paged_attn_gqa_f16_kernel<APPLY_HAD64><<<grid, 128, 0, stream>>>(
            static_cast<const __half*>(q),
            static_cast<const __half*>(gate),
            *kv_layout,
            selected_phys_blocks,
            selected_logical_blocks,
            num_selected_blocks,
            token_seq_pos,
            valid_token_mask,
            static_cast<__half*>(out),
            partial_m,
            partial_d,
            partial_acc,
            num_tokens,
            local_q_heads,
            q_group_size,
            select_k_blocks,
            num_splits,
            sm_scale);
        if (num_splits > 1) {
            dim3 merge_grid(num_tokens, local_q_heads);
            qsa_sparse_paged_attn_merge_f16_kernel<APPLY_HAD64><<<merge_grid, 32, 0, stream>>>(
                partial_m,
                partial_d,
                partial_acc,
                static_cast<const __half*>(gate),
                valid_token_mask,
                static_cast<__half*>(out),
                num_tokens,
                local_q_heads,
                num_splits,
                kv_layout->v_transform);
        }
        return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
    }

    dim3 grid(num_tokens, local_q_heads);
    qsa_sparse_paged_attn_f16_kernel<APPLY_HAD64><<<grid, 128, 0, stream>>>(
        static_cast<const __half*>(q),
        static_cast<const __half*>(gate),
        *kv_layout,
        selected_phys_blocks,
        selected_logical_blocks,
        num_selected_blocks,
        token_seq_pos,
        valid_token_mask,
        static_cast<__half*>(out),
        num_tokens,
        local_q_heads,
        select_k_blocks,
        sm_scale);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

} // namespace warp34

extern "C" {

int warp34_qsa_indexer_norm_rope_f16(
    const warp34_exec* ex,
    const void* qk_in,
    const void* q_norm_weight,
    const void* k_norm_weight,
    const int32_t* positions,
    void* q_out,
    void* k_out,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int q_heads,
    int kv_heads,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    float eps,
    int mrope_s1,
    int mrope_s2,
    int pos_plane_stride) {
    if (!ex || !qk_in || !q_norm_weight || !k_norm_weight || !positions || !q_out || !k_out ||
        num_tokens < 0 || q_heads <= 0 || kv_heads <= 0 || head_dim != 128) {
        return -1;
    }
    if (num_tokens == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(ex->stream);
    dim3 grid(num_tokens, q_heads + kv_heads);
    warp34::qsa_indexer_norm_rope_f16_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __half*>(qk_in),
        static_cast<const __half*>(q_norm_weight),
        static_cast<const __half*>(k_norm_weight),
        positions,
        static_cast<__half*>(q_out),
        static_cast<__half*>(k_out),
        valid_token_mask,
        num_tokens,
        q_heads,
        kv_heads,
        head_dim,
        rotary_dim,
        rope_theta,
        eps,
        mrope_s1,
        mrope_s2,
        pos_plane_stride);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int warp34_qsa_indexer_cache_update_f16(
    const warp34_exec* ex,
    const void* k_in,
    void* raw_k_cache,
    void* comp_k_cache,
    const void* k_norm_weight,
    const int32_t* positions,
    const int32_t* write_slot_mapping,
    const uint8_t* valid_token_mask,
    int num_tokens,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    float eps,
    int mrope_s1,
    int mrope_s2,
    int pos_plane_stride) {
    if (!ex || !k_in || !raw_k_cache || !comp_k_cache || !write_slot_mapping || num_tokens < 0 ||
        head_dim != 128) {
        return -1;
    }
    if (num_tokens == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(ex->stream);
    warp34::qsa_indexer_write_raw_k_f16_kernel<<<num_tokens, 128, 0, stream>>>(
        static_cast<const __half*>(k_in),
        static_cast<__half*>(raw_k_cache),
        positions,
        write_slot_mapping,
        valid_token_mask,
        num_tokens,
        head_dim,
        pos_plane_stride);
    warp34::qsa_indexer_update_comp_k_f16_kernel<<<num_tokens, 128, 0, stream>>>(
        static_cast<const __half*>(raw_k_cache),
        static_cast<__half*>(comp_k_cache),
        static_cast<const __half*>(k_norm_weight),
        positions,
        write_slot_mapping,
        valid_token_mask,
        num_tokens,
        head_dim,
        rotary_dim,
        rope_theta,
        eps,
        mrope_s1,
        mrope_s2,
        pos_plane_stride);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int warp34_qsa_indexer_cache_update_ring_f16(
    const warp34_exec* ex,
    const void* k_in,
    void* raw_k_state_pool,
    void* comp_k_cache,
    const void* k_norm_weight,
    const int32_t* positions,
    const int32_t* write_slot_mapping,
    const uint8_t* valid_token_mask,
    const warp34_gdn_batch* batch,
    int num_tokens,
    int head_dim,
    int rotary_dim,
    float rope_theta,
    float eps,
    int mrope_s1,
    int mrope_s2,
    int pos_plane_stride) {
    if (!ex || !k_in || !raw_k_state_pool || !comp_k_cache || !write_slot_mapping || !batch ||
        !batch->query_start_loc || batch->num_reqs < 0 || num_tokens < 0 || head_dim != 128) {
        return -1;
    }
    if (num_tokens == 0 || batch->num_reqs == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(ex->stream);
    if (batch->spec_state_indices != nullptr || num_tokens <= batch->num_reqs * 16) {
        warp34::qsa_indexer_update_ring_seq_f16_kernel<<<batch->num_reqs, 128, 0, stream>>>(
            static_cast<const __half*>(k_in),
            static_cast<__half*>(raw_k_state_pool),
            static_cast<__half*>(comp_k_cache),
            static_cast<const __half*>(k_norm_weight),
            positions,
            write_slot_mapping,
            valid_token_mask,
            batch->num_reqs,
            batch->query_start_loc,
            batch->state_in_indices,
            batch->state_out_indices,
            batch->has_initial_state,
            batch->spec_state_indices,
            batch->max_verify_tokens,
            batch->checkpoint_dst_indices,
            batch->checkpoint_token_offsets,
            batch->max_checkpoints_per_req,
            batch->valid_req_mask,
            head_dim,
            rotary_dim,
            rope_theta,
            eps,
            mrope_s1,
            mrope_s2,
            pos_plane_stride);
    } else {
        warp34::qsa_indexer_update_ring_prefill_comp_f16_kernel<<<num_tokens, 128, 0, stream>>>(
            static_cast<const __half*>(k_in),
            static_cast<const __half*>(raw_k_state_pool),
            static_cast<__half*>(comp_k_cache),
            static_cast<const __half*>(k_norm_weight),
            positions,
            write_slot_mapping,
            valid_token_mask,
            batch->num_reqs,
            batch->query_start_loc,
            batch->state_in_indices,
            batch->has_initial_state,
            batch->valid_req_mask,
            num_tokens,
            head_dim,
            rotary_dim,
            rope_theta,
            eps,
            mrope_s1,
            mrope_s2,
            pos_plane_stride);
        warp34::qsa_indexer_update_ring_prefill_tail_f16_kernel<<<batch->num_reqs, 128, 0, stream>>>(
            static_cast<const __half*>(k_in),
            static_cast<__half*>(raw_k_state_pool),
            positions,
            write_slot_mapping,
            valid_token_mask,
            *batch,
            head_dim,
            pos_plane_stride);
    }
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int warp34_qsa_select_blocks_f16(
    const warp34_exec* ex,
    const void* q_indexer,
    const void* comp_k_cache,
    const warp34_attention_batch* batch,
    int32_t* out_selected_phys_blocks,
    int32_t* out_selected_logical_blocks,
    int32_t* out_num_selected_blocks,
    int32_t* out_token_seq_pos,
    int q_heads,
    int head_dim,
    int block_size,
    int select_k_blocks,
    int sink_blocks,
    int recent_blocks) {
    if (!ex || !q_indexer || !comp_k_cache || !batch || !out_selected_phys_blocks ||
        !out_selected_logical_blocks || !out_num_selected_blocks || !out_token_seq_pos ||
        q_heads != 4 || head_dim != 128 || block_size != 16 || select_k_blocks <= 0) {
        return -1;
    }
    if (batch->total_tokens <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(ex->stream);

    // Single-request decode/verify Tensor-Core MMA indexer scorer + compact-threshold top-K
    // merger (`total_tokens <= 16`, `max_seq_len > select_k_blocks * 4`). Reuses `comp_k_cache`
    // across all `M <= 16` tokens in one pass and early-exits CTAs past live `context_lens_before`
    // so captured long-context CUDA graphs scale cleanly with live context.
    const int max_comp_groups = (batch->max_seq_len > 0) ? (batch->max_seq_len >> 2) : 0;
    const int tile_mid_start = (sink_blocks < max_comp_groups) ? sink_blocks : max_comp_groups;
    const int tile_mid_end = ((max_comp_groups - recent_blocks) > tile_mid_start)
        ? (max_comp_groups - recent_blocks)
        : tile_mid_start;
    if (batch->num_reqs >= 1 && batch->max_q_len <= 16 &&
        batch->max_seq_len > select_k_blocks * 4 && tile_mid_end > tile_mid_start &&
        ex->scratch_ptr != 0) {
        const int total_mid_groups = tile_mid_end - tile_mid_start;
        const size_t score_bytes =
            (size_t)batch->total_tokens * (size_t)total_mid_groups * sizeof(float);
        const size_t score_bytes_aligned = (score_bytes + 255u) & ~(size_t)255u;
        constexpr int kDecodeMergeSplits = 16;
        const size_t split_elems =
            (size_t)batch->total_tokens * (size_t)kDecodeMergeSplits * 512u;
        const size_t split_sc_bytes = split_elems * sizeof(float);
        const size_t split_blk_bytes = split_elems * sizeof(int32_t);
        if (ex->scratch_size >= score_bytes_aligned + split_sc_bytes + split_blk_bytes) {
            float* scores_buf = reinterpret_cast<float*>((uintptr_t)ex->scratch_ptr);
            float* split_sc =
                reinterpret_cast<float*>((uintptr_t)ex->scratch_ptr + score_bytes_aligned);
            int32_t* split_blk = reinterpret_cast<int32_t*>(
                (uintptr_t)ex->scratch_ptr + score_bytes_aligned + split_sc_bytes);
            dim3 score_grid((total_mid_groups + 63) / 64, batch->num_reqs);
            warp34::qsa_score_decode_mma_f16_kernel<<<score_grid, 128, 0, stream>>>(
                static_cast<const __half*>(q_indexer),
                static_cast<const __half*>(comp_k_cache),
                *batch,
                scores_buf,
                tile_mid_start,
                total_mid_groups,
                select_k_blocks,
                recent_blocks);
            dim3 split_grid(kDecodeMergeSplits, batch->total_tokens);
            warp34::qsa_merge_topk_split_f16_kernel<<<split_grid, 256, 0, stream>>>(
                scores_buf,
                *batch,
                split_sc,
                split_blk,
                tile_mid_start,
                total_mid_groups,
                select_k_blocks,
                sink_blocks,
                recent_blocks,
                kDecodeMergeSplits);
            warp34::qsa_merge_topk_final_f16_kernel<<<batch->total_tokens, 256, 0, stream>>>(
                *batch,
                split_sc,
                split_blk,
                out_selected_phys_blocks,
                out_selected_logical_blocks,
                out_num_selected_blocks,
                out_token_seq_pos,
                select_k_blocks,
                sink_blocks,
                recent_blocks,
                kDecodeMergeSplits);
            return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
        }
        if (batch->num_reqs == 1 && ex->scratch_size >= score_bytes) {
            float* scores_buf = reinterpret_cast<float*>((uintptr_t)ex->scratch_ptr);
            dim3 score_grid((total_mid_groups + 63) / 64, 1);
            warp34::qsa_score_decode_mma_f16_kernel<<<score_grid, 128, 0, stream>>>(
                static_cast<const __half*>(q_indexer),
                static_cast<const __half*>(comp_k_cache),
                *batch,
                scores_buf,
                tile_mid_start,
                total_mid_groups,
                select_k_blocks,
                recent_blocks);
            warp34::qsa_merge_topk_tile_f16_kernel<<<batch->total_tokens, 256, 0, stream>>>(
                scores_buf,
                *batch,
                nullptr,
                nullptr,
                out_selected_phys_blocks,
                out_selected_logical_blocks,
                out_num_selected_blocks,
                out_token_seq_pos,
                tile_mid_start,
                total_mid_groups,
                total_mid_groups,
                select_k_blocks,
                sink_blocks,
                recent_blocks,
                1,
                1);
            return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
        }
    }

    constexpr int kSelectSplits = 8;
    const size_t split_elems = (size_t)batch->total_tokens * kSelectSplits * 512u;
    const size_t split_sc_bytes = split_elems * sizeof(float);
    const size_t split_blk_bytes = split_elems * sizeof(int32_t);
    const bool use_split = (batch->total_tokens <= 16) && (ex->scratch_ptr != 0) &&
                           (ex->scratch_size >= split_sc_bytes + split_blk_bytes);
    if (use_split) {
        float* partial_sc = reinterpret_cast<float*>((uintptr_t)ex->scratch_ptr);
        int32_t* partial_blk =
            reinterpret_cast<int32_t*>((uintptr_t)ex->scratch_ptr + split_sc_bytes);
        dim3 split_grid(batch->total_tokens, kSelectSplits);
        warp34::qsa_select_blocks_split_f16_kernel<<<split_grid, 256, 0, stream>>>(
            static_cast<const __half*>(q_indexer),
            static_cast<const __half*>(comp_k_cache),
            *batch,
            out_selected_phys_blocks,
            out_selected_logical_blocks,
            out_num_selected_blocks,
            out_token_seq_pos,
            partial_sc,
            partial_blk,
            q_heads,
            head_dim,
            block_size,
            select_k_blocks,
            sink_blocks,
            recent_blocks,
            kSelectSplits);
        warp34::qsa_select_blocks_merge_f16_kernel<<<batch->total_tokens, 256, 0, stream>>>(
            *batch,
            partial_sc,
            partial_blk,
            out_selected_phys_blocks,
            out_selected_logical_blocks,
            out_num_selected_blocks,
            block_size,
            select_k_blocks,
            sink_blocks,
            recent_blocks,
            kSelectSplits);
        return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
    }

    // Multi-token Tensor-Core MMA indexer scorer + compact-threshold top-K merger for single-req
    // long-context prefill (`total_tokens > 16`, `max_seq_len > select_k_blocks * 4`).
    if (batch->num_reqs == 1 && batch->total_tokens > 16 &&
        batch->max_seq_len > select_k_blocks * 4 && tile_mid_end > tile_mid_start &&
        ex->scratch_ptr != 0) {
        const size_t run_sc_bytes = (size_t)batch->total_tokens * 512u * sizeof(float);
        const size_t run_blk_bytes = (size_t)batch->total_tokens * 512u * sizeof(int32_t);
        const size_t run_bytes = (run_sc_bytes + run_blk_bytes + 255u) & ~size_t(255u);
        if (ex->scratch_size > run_bytes) {
            const size_t avail_score_bytes = ex->scratch_size - run_bytes;
            const size_t row_bytes = (size_t)batch->total_tokens * sizeof(float);
            int g_tile = (int)((avail_score_bytes / row_bytes) & ~size_t(63u));
            if (g_tile > 2048) g_tile = 2048;
            if (g_tile >= 512) {
                float* running_sc = reinterpret_cast<float*>((uintptr_t)ex->scratch_ptr);
                int32_t* running_blk =
                    reinterpret_cast<int32_t*>((uintptr_t)ex->scratch_ptr + run_sc_bytes);
                float* scores_buf =
                    reinterpret_cast<float*>((uintptr_t)ex->scratch_ptr + run_bytes);
                const int m_blocks = (batch->total_tokens + 31) / 32;
                for (int tile_base = tile_mid_start; tile_base < tile_mid_end;
                     tile_base += g_tile) {
                    const int rem = tile_mid_end - tile_base;
                    const int tile_groups = (rem < g_tile) ? rem : g_tile;
                    const int n_blocks = (tile_groups + 63) / 64;
                    const int is_first_tile = (tile_base == tile_mid_start) ? 1 : 0;
                    const int is_last_tile = (tile_base + g_tile >= tile_mid_end) ? 1 : 0;
                    dim3 score_grid(m_blocks, n_blocks);
                    warp34::qsa_score_tile_mma_f16_kernel<<<score_grid, 128, 0, stream>>>(
                        static_cast<const __half*>(q_indexer),
                        static_cast<const __half*>(comp_k_cache),
                        batch->block_tables,
                        scores_buf,
                        batch->total_tokens,
                        tile_base,
                        tile_groups,
                        g_tile);
                    warp34::qsa_merge_topk_tile_f16_kernel<<<batch->total_tokens, 256, 0, stream>>>(
                        scores_buf,
                        *batch,
                        running_sc,
                        running_blk,
                        out_selected_phys_blocks,
                        out_selected_logical_blocks,
                        out_num_selected_blocks,
                        out_token_seq_pos,
                        tile_base,
                        tile_groups,
                        g_tile,
                        select_k_blocks,
                        sink_blocks,
                        recent_blocks,
                        is_first_tile,
                        is_last_tile);
                }
                return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
            }
        }
    }

    warp34::qsa_select_blocks_f16_kernel<<<batch->total_tokens, 256, 0, stream>>>(
        static_cast<const __half*>(q_indexer),
        static_cast<const __half*>(comp_k_cache),
        *batch,
        out_selected_phys_blocks,
        out_selected_logical_blocks,
        out_num_selected_blocks,
        out_token_seq_pos,
        q_heads,
        head_dim,
        block_size,
        select_k_blocks,
        sink_blocks,
        recent_blocks);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int warp34_qsa_sparse_paged_attn_f16(
    const warp34_exec* ex,
    const void* q,
    const void* gate,
    const warp34_kv_layer_layout* kv_layout,
    const int32_t* selected_phys_blocks,
    const int32_t* selected_logical_blocks,
    const int32_t* num_selected_blocks,
    const int32_t* token_seq_pos,
    const uint8_t* valid_token_mask,
    void* out,
    int num_tokens,
    int local_q_heads,
    int select_k_blocks,
    float sm_scale) {
    return warp34::launch_qsa_sparse_paged_attn_f16<false>(
        ex, q, gate, kv_layout, selected_phys_blocks, selected_logical_blocks,
        num_selected_blocks, token_seq_pos, valid_token_mask, out, num_tokens,
        local_q_heads, select_k_blocks, sm_scale);
}

int warp34_qsa_sparse_paged_attn_hadamard_f16(
    const warp34_exec* ex,
    const void* q,
    const void* gate,
    const warp34_kv_layer_layout* kv_layout,
    const int32_t* selected_phys_blocks,
    const int32_t* selected_logical_blocks,
    const int32_t* num_selected_blocks,
    const int32_t* token_seq_pos,
    const uint8_t* valid_token_mask,
    void* out,
    int num_tokens,
    int local_q_heads,
    int select_k_blocks,
    float sm_scale) {
    return warp34::launch_qsa_sparse_paged_attn_f16<true>(
        ex, q, gate, kv_layout, selected_phys_blocks, selected_logical_blocks,
        num_selected_blocks, token_seq_pos, valid_token_mask, out, num_tokens,
        local_q_heads, select_k_blocks, sm_scale);
}

} // extern "C"
