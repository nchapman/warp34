#pragma once
// Shared TQ4 / Q8_0 / FP8_E4M3 KV block layouts and warp/block reduction + WHT-256 helpers.
#include "../warp34_cuda.h"
#include "tq4_codebook.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace warp34_attn {

// block_tq4_0: 66 bytes per 128 elements (2 blocks = 132 B for head_dim = 256).
// Naturally 2-byte aligned (`__half d` + 64-byte `qs`); do NOT use `#pragma pack(push, 1)`
// here because 1-byte packing forces `ptxas` to split 16-bit `__half` scale stores into
// two 8-bit stores and triggers a CUDA 13.0 `ptxas` peephole bug (`F2I.U8.F16.TRUNC.NTZ`
// on the low byte of `d`).
struct block_tq4_0 {
    __half  d;
    uint8_t qs[64];
};
static_assert(sizeof(block_tq4_0) == 66, "block_tq4_0 must be 66 bytes");
static_assert(alignof(block_tq4_0) == 2, "block_tq4_0 must be 2-byte aligned");

// block_q8_0_64: 68 bytes per 64 elements (4 blocks = 272 B for head_dim = 256).
struct block_q8_0_64 {
    float  d;
    int8_t qs[64];
};
static_assert(sizeof(block_q8_0_64) == 68, "block_q8_0_64 must be 68 bytes");
static_assert(alignof(block_q8_0_64) == 4, "block_q8_0_64 must be 4-byte aligned");

// block_fp8_e4m3_128: 132 bytes per 128-dim head (`sm_89+` hardware FP8 E4M3).
// Contiguous 128-byte `qs` payload at offset 0 followed by one FP32 scale `d0` at offset 128
// so every row is 4-byte aligned (`132 = 33 * 4`), enabling single-instruction `uint32_t`
// (`LDG.E.32` / `STG.E.32`) warp I/O (32 lanes x 4 bytes = 128 bytes).
struct block_fp8_e4m3_128 {
    uint8_t qs[128];
    float   d0;
};
static_assert(sizeof(block_fp8_e4m3_128) == 132, "block_fp8_e4m3_128 must be 132 bytes");
static_assert(alignof(block_fp8_e4m3_128) == 4, "block_fp8_e4m3_128 must be 4-byte aligned");

// block_fp8_e4m3_256: 264 bytes per 256-dim head (`sm_89+` hardware FP8 E4M3).
// Contiguous 256-byte `qs` payload at offset 0 followed by two FP32 per-128 scales
// (`d0` for [0..128), `d1` for [128..256)) at offset 256 so every row is 8-byte aligned
// (`264 = 33 * 8`), enabling single-instruction `uint2` (`LDG.E.64` / `STG.E.64`) warp I/O.
struct block_fp8_e4m3_256 {
    uint8_t qs[256];
    float   d0;
    float   d1;
};
static_assert(sizeof(block_fp8_e4m3_256) == 264, "block_fp8_e4m3_256 must be 264 bytes");
static_assert(alignof(block_fp8_e4m3_256) == 4, "block_fp8_e4m3_256 must be 4-byte aligned");

inline bool current_device_supports_fp8_kv() {
    warp34_device_props p{};
    if (warp34_get_current_device_props(&p) != 0) return false;
    return p.compute_major > 8 || (p.compute_major == 8 && p.compute_minor >= 9);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// 256-point Walsh-Hadamard transform on a single warp holding v[0..7] at
// col = lane + 32 * j (j = 0..7). Stages h = 1..16 use intra-warp shuffles;
// stages h = 32, 64, 128 operate directly on each thread's register pair
// v[j] and v[j ^ (h >> 5)] with zero shared memory and zero __syncthreads().
// Matches warp3090's wht256 rounding order to 0 ULP.
__device__ __forceinline__ void wht256_warp(float (&v)[8], int lane) {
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

// 128-point Walsh-Hadamard transform on a single warp holding v[0..3] at
// col = lane + 32 * j (j = 0..3). Stages h = 1..16 use intra-warp shuffles;
// stages h = 32, 64 operate directly on each thread's register pair with zero
// shared memory and zero __syncthreads(). Self-inverse (1/sqrt(128) scaling).
__device__ __forceinline__ void wht128_warp(float (&v)[4], int lane) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float val = v[j];
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
            float o = __shfl_xor_sync(0xffffffffu, val, h);
            val = (lane & h) ? (o - val) : (val + o);
        }
        v[j] = val;
    }
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
        float a = v[j], b = v[j + 1];
        v[j] = a + b;
        v[j + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float a = v[i], b = v[i + 2];
        v[i] = (a + b) * 0.08838834764831844f;
        v[i + 2] = (a - b) * 0.08838834764831844f;
    }
}

template <int HEAD_DIM>
__device__ __forceinline__ float tq4_centroid(int idx) {
    if constexpr (HEAD_DIM == 128) {
        return kTq4D128Centroids[idx];
    } else {
        return kTq4D256Centroids[idx];
    }
}

template <int HEAD_DIM>
__device__ __forceinline__ float tq4_boundary(int idx) {
    if constexpr (HEAD_DIM == 128) {
        return kTq4D128Boundaries[idx];
    } else {
        return kTq4D256Boundaries[idx];
    }
}

__device__ __forceinline__ float block_reduce_sum_128(float v, float* s_warp) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) s_warp[wid] = v;
    __syncthreads();
    v = (threadIdx.x < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
    if (wid == 0) {
        v = warp_reduce_sum(v);
        if (lane == 0) s_warp[0] = v;
    }
    __syncthreads();
    const float out = s_warp[0];
    __syncthreads();
    return out;
}

__device__ __forceinline__ float block_reduce_max_128(float v, float* s_warp) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    if (lane == 0) s_warp[wid] = v;
    __syncthreads();
    v = (threadIdx.x < (blockDim.x >> 5)) ? s_warp[lane] : -FLT_MAX;
    if (wid == 0) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
        }
        if (lane == 0) s_warp[0] = v;
    }
    __syncthreads();
    const float out = s_warp[0];
    __syncthreads();
    return out;
}

}  // namespace warp34_attn
