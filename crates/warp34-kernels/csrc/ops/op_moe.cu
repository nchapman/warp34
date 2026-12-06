// Qwen3.5 / Qwen3.6 / Qwen3.8 Hybrid MoE Kernels (Top-K Softmax Router,
// Fused W4A16 & FP16 Gate+Up+SiLU and Down+TopK-Accum+SharedExpert Gate).
#include "../warp34_cuda.h"
#include "hadamard_inline.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

// Match donor vLLM C++ custom ops (activation_kernels.cu, moe_wna16) which are
// compiled without --use_fast_math.
extern "C" __device__ float __nv_expf(float);

namespace warp34_moe {

static constexpr int kWarpSize = 32;
static constexpr int kPackedU4PerWord = 8;
static constexpr int kMoeInterm256 = 256;
static constexpr int kMoeInterm512 = 512;
static constexpr int kMoeInterm640 = 640;
static constexpr int kWordsPerRow256 = kMoeInterm256 / kPackedU4PerWord;
static constexpr int kWordsPerRow512 = kMoeInterm512 / kPackedU4PerWord;
static constexpr int kWordsPerRow640 = kMoeInterm640 / kPackedU4PerWord;
static constexpr int kMoeTopK8 = 8;
static constexpr int kMoeTopK10 = 10;

// Donor vLLM SiluAndMul (activation_kernels.cu): gate & up are FP16; SiLU(gate)
// is computed in FP32 with IEEE div + __nv_expf, rounded to FP16, then multiplied
// by up in FP16.
__device__ __forceinline__ __half marlin_silu_and_mul_f16(__half gate_h, __half up_h) {
    const float gf = __half2float(gate_h);
    const __half silu_h = __float2half_rn(__fdiv_rn(gf, 1.0f + __nv_expf(-gf)));
    return __hmul(silu_h, up_h);
}

// Fast 0-ULP IEEE-754 binary16 magic-bias unpack of 2 consecutive U4B8 nibbles
// (zero-point 8) from `packed_w` (byte `tid_in_grp`), pre-multiplied in FP16 by
// group `scale` to match donor vLLM Marlin / moe_wna16 dequantization.
__device__ __forceinline__ __half2 unpack_u4b8_pair_scaled_h2(
    uint32_t packed_w,
    int tid_in_grp,
    __half2 scale_h2) {
    const uint32_t byte_v = (packed_w >> (tid_in_grp << 3)) & 0xFFu;
    const uint32_t h2_bits = ((byte_v & 0x0Fu) | ((byte_v & 0xF0u) << 12)) | 0x64006400u;
    const uint32_t bias_bits = 0x64086408u; // (1032.0, 1032.0) in FP16
    const __half2 q_h2 = __hsub2(
        *reinterpret_cast<const __half2*>(&h2_bits),
        *reinterpret_cast<const __half2*>(&bias_bits));
    return __hmul2(q_h2, scale_h2);
}

__device__ __forceinline__ uint32_t unpack_u4b8_pair_scaled(
    uint32_t packed_w,
    int tid_in_grp,
    __half2 scale_h2) {
    const __half2 h2 = unpack_u4b8_pair_scaled_h2(packed_w, tid_in_grp, scale_h2);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

// Fast 0-ULP IEEE-754 binary16 magic-bias unpack of 2 consecutive 2-bit crumbs
// from `packed_w` (pair `pair_idx` in 0..7), pre-multiplied in FP16 by group `scale_h2`:
// - `u2_add_bits == 0xdc08dc08u` (`-258.0`): `q - 2.0` (`{-2, -1, 0, +1}`, `code_offset == 0.0`)
// - `u2_add_bits == 0xdc06dc06u` (`-257.5`): `q - 1.5` (`{-1.5, -0.5, +0.5, +1.5}`, `code_offset == 0.5`)
__device__ __forceinline__ __half2 unpack_u2b2_pair_scaled_h2(
    uint32_t packed_w,
    int pair_idx,
    __half2 scale_h2,
    uint32_t u2_add_bits = 0xdc08dc08u) {
    const uint32_t nib_v = (packed_w >> (pair_idx << 2)) & 0x0Fu;
    const uint32_t h2_bits = (((nib_v & 0x03u) << 2) | ((nib_v & 0x0Cu) << 16)) | 0x64006400u;
    const uint32_t mul_bits = 0x34003400u; // (0.25, 0.25) in FP16
    const __half2 q_h2 = __hfma2(
        *reinterpret_cast<const __half2*>(&h2_bits),
        *reinterpret_cast<const __half2*>(&mul_bits),
        *reinterpret_cast<const __half2*>(&u2_add_bits));
    return __hmul2(q_h2, scale_h2);
}

__device__ __forceinline__ uint32_t unpack_u2b2_pair_scaled(
    uint32_t packed_w,
    int pair_idx,
    __half2 scale_h2,
    uint32_t u2_add_bits = 0xdc08dc08u) {
    const __half2 h2 = unpack_u2b2_pair_scaled_h2(packed_w, pair_idx, scale_h2, u2_add_bits);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ __half2 unpack_u4_zp_pair_scaled_h2(
    uint32_t packed_w,
    int tid_in_grp,
    uint32_t zp_nibble,
    __half2 scale_h2) {
    const uint32_t byte_v = (packed_w >> (tid_in_grp << 3)) & 0xFFu;
    const uint32_t h2_bits = ((byte_v & 0x0Fu) | ((byte_v & 0xF0u) << 12)) | 0x64006400u;
    const uint32_t bias_bits = 0x64006400u | zp_nibble | (zp_nibble << 16);
    const __half2 q_h2 = __hsub2(
        *reinterpret_cast<const __half2*>(&h2_bits),
        *reinterpret_cast<const __half2*>(&bias_bits));
    return __hmul2(q_h2, scale_h2);
}

__device__ __forceinline__ uint32_t unpack_u4_zp_pair_scaled(
    uint32_t packed_w,
    int tid_in_grp,
    uint32_t zp_nibble,
    __half2 scale_h2) {
    const __half2 h2 = unpack_u4_zp_pair_scaled_h2(packed_w, tid_in_grp, zp_nibble, scale_h2);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t load_zp_nibble(
    const uint32_t* qzeros_exp,
    int row_in_expert,
    int groups_per_row,
    int g_idx) {
    const uint32_t packed_zp = __ldg(&qzeros_exp[(size_t)(row_in_expert >> 3) * groups_per_row + g_idx]);
    return (packed_zp >> ((row_in_expert & 7) << 2)) & 0xFu;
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

// Stage 1 (W4A16 U4B8 / U4+ZP N-major): Fused gate_proj + up_proj + SiLU(gate) * up (+ optional H_64).
// gate_up_packed: [num_experts, 2 * n_interm, k_hidden / 8] uint32_t
// gate_up_scales: [num_experts, 2 * n_interm, k_hidden / group_size] __half
// gate_up_qzeros: [num_experts, (2 * n_interm) / 8, k_hidden / group_size] uint32_t (when HAS_ZP)
// Grid: ((n_interm + 3) / 4, num_tokens * top_k) when !APPLY_HAD64, or (n_interm / 64, num_tokens * top_k) when APPLY_HAD64.
// Block: 128 threads (4 warps).
template <bool HAS_ZP = false, bool APPLY_HAD64 = false, int BITS = 4>
__global__ void __launch_bounds__(128, APPLY_HAD64 ? 4 : 8) moe_w4a16_gate_up_silu_f16_kernel(
    const __half* __restrict__ x,
    const uint32_t* __restrict__ gate_up_packed,
    const __half* __restrict__ gate_up_scales,
    const uint32_t* __restrict__ gate_up_qzeros,
    const int32_t* __restrict__ topk_ids,
    __half* __restrict__ interm_out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size,
    uint32_t u2_add_bits = 0xdc08dc08u) {
    static_assert(BITS == 2 || BITS == 4, "BITS must be 2 or 4");
    static_assert(!HAS_ZP || BITS == 4, "HAS_ZP requires BITS == 4");
    using w_vec_t = typename std::conditional<BITS == 2, uint2, uint4>::type;
    constexpr uintptr_t kVecAlignMask = (BITS == 2) ? 7u : 15u;
    const int pair_idx = blockIdx.y;
    if (pair_idx >= num_tokens * top_k) return;
    const int tok = pair_idx / top_k;
    const int expert_id = __ldg(&topk_ids[pair_idx]);
    if (expert_id < 0 || expert_id >= num_experts) return;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5; // 0..3

    const int chunks8_per_row = k_hidden >> 3;
    const int row_stride_words = (BITS == 2) ? (k_hidden >> 4) : chunks8_per_row;
    const int words_per_group = group_size >> 3;
    const int group_shift = ((words_per_group & (words_per_group - 1)) == 0)
        ? (__ffs(words_per_group) - 1)
        : -1;
    const int groups_per_row = (k_hidden + group_size - 1) / group_size;
    const int n_gate_up = 2 * n_interm;

    const __half* x_row = x + (size_t)tok * k_hidden;
    const uint4* x_vec4 = (const uint4*)x_row;
    const size_t exp_row_base = (size_t)expert_id * n_gate_up;
    const uint32_t* zp_exp = HAS_ZP
        ? (gate_up_qzeros + (size_t)expert_id * (n_gate_up >> 3) * groups_per_row)
        : nullptr;

    if constexpr (APPLY_HAD64) {
        const int block_col_base = (int)blockIdx.x * 64;
        if (block_col_base >= n_interm) return;
        __shared__ __align__(16) __half s_had[64];

        for (int sub_tile = 0; sub_tile < 4; ++sub_tile) {
            const int col_base = block_col_base + sub_tile * 16 + wid * 4;
            float gate_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float up_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (int w = lane; w < chunks8_per_row; w += 32) {
                const uint4 xv = __ldg(&x_vec4[w]);
                const uint32_t* x2 = reinterpret_cast<const uint32_t*>(&xv);
                const int g_idx = (group_shift >= 0) ? (w >> group_shift) : (w / words_per_group);
                const int w_word = (BITS == 2) ? (w >> 1) : w;
                const int p_base = (BITS == 2) ? ((w & 1) << 2) : 0;

#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int col = col_base + ri;
                    const uint32_t gw = __ldg(&gate_up_packed[(exp_row_base + col) * row_stride_words + w_word]);
                    const uint32_t uw = __ldg(&gate_up_packed[(exp_row_base + n_interm + col) * row_stride_words + w_word]);
                    const __half2 gs_h2 = __half2half2(__ldg(&gate_up_scales[(exp_row_base + col) * groups_per_row + g_idx]));
                    const __half2 us_h2 = __half2half2(__ldg(&gate_up_scales[(exp_row_base + n_interm + col) * groups_per_row + g_idx]));
                    uint32_t g_zp = 8u;
                    uint32_t u_zp = 8u;
                    if constexpr (HAS_ZP) {
                        g_zp = load_zp_nibble(zp_exp, col, groups_per_row, g_idx);
                        u_zp = load_zp_nibble(zp_exp, n_interm + col, groups_per_row, g_idx);
                    }
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const __half2 xh2 = *reinterpret_cast<const __half2*>(&x2[p]);
                        const float x_lo = __low2float(xh2);
                        const float x_hi = __high2float(xh2);

                        const __half2 gwh2 = (BITS == 2)
                            ? unpack_u2b2_pair_scaled_h2(gw, p_base + p, gs_h2, u2_add_bits)
                            : (HAS_ZP
                                ? unpack_u4_zp_pair_scaled_h2(gw, p, g_zp, gs_h2)
                                : unpack_u4b8_pair_scaled_h2(gw, p, gs_h2));
                        gate_acc[ri] += __low2float(gwh2) * x_lo;
                        gate_acc[ri] += __high2float(gwh2) * x_hi;

                        const __half2 uwh2 = (BITS == 2)
                            ? unpack_u2b2_pair_scaled_h2(uw, p_base + p, us_h2, u2_add_bits)
                            : (HAS_ZP
                                ? unpack_u4_zp_pair_scaled_h2(uw, p, u_zp, us_h2)
                                : unpack_u4b8_pair_scaled_h2(uw, p, us_h2));
                        up_acc[ri] += __low2float(uwh2) * x_lo;
                        up_acc[ri] += __high2float(uwh2) * x_hi;
                    }
                }
            }

#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const float g_sum = warp_reduce_sum(gate_acc[ri]);
                const float u_sum = warp_reduce_sum(up_acc[ri]);
                if (lane == 0) {
                    s_had[sub_tile * 16 + wid * 4 + ri] =
                        marlin_silu_and_mul_f16(__float2half_rn(g_sum), __float2half_rn(u_sum));
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < 16) {
            const uint2 v = reinterpret_cast<const uint2*>(s_had)[threadIdx.x];
            reinterpret_cast<uint2*>(&interm_out[(size_t)pair_idx * n_interm + block_col_base])[threadIdx.x] =
                warp34::hadamard64_vec4_f16(v);
        }
        return;
    }

    const int col = blockIdx.x * 4 + wid;
    if (col >= n_interm) return;

    const uint32_t* gate_w = gate_up_packed + (exp_row_base + col) * row_stride_words;
    const uint32_t* up_w = gate_up_packed + (exp_row_base + n_interm + col) * row_stride_words;
    const __half* gate_s = gate_up_scales + (exp_row_base + col) * groups_per_row;
    const __half* up_s = gate_up_scales + (exp_row_base + n_interm + col) * groups_per_row;

    float gate_acc = 0.0f;
    float up_acc = 0.0f;

    if (!HAS_ZP && (chunks8_per_row & 3) == 0 && (words_per_group & 3) == 0 &&
        (((uintptr_t)gate_w | (uintptr_t)up_w) & kVecAlignMask) == 0u) {
        const int k_u4_per_row = chunks8_per_row >> 2;
        const int w_cols_per_group = words_per_group >> 2;
        const int lpr =
            (k_u4_per_row >= 32) ? 32 : (k_u4_per_row >= 16) ? 16 : (k_u4_per_row >= 8) ? 8 : 4;
        const w_vec_t* gate_w_u4 = reinterpret_cast<const w_vec_t*>(gate_w);
        const w_vec_t* up_w_u4 = reinterpret_cast<const w_vec_t*>(up_w);
        if (lane < lpr) {
            for (int w_col = lane; w_col < k_u4_per_row; w_col += lpr) {
                const int g_idx = w_col / w_cols_per_group;
                const int x_col0 = w_col * 4;
                const w_vec_t gw4 = __ldg(&gate_w_u4[w_col]);
                const w_vec_t uw4 = __ldg(&up_w_u4[w_col]);
                const __half2 gs_h2 = __half2half2(__ldg(&gate_s[g_idx]));
                const __half2 us_h2 = __half2half2(__ldg(&up_s[g_idx]));
                const uint32_t* gw_words = reinterpret_cast<const uint32_t*>(&gw4);
                const uint32_t* uw_words = reinterpret_cast<const uint32_t*>(&uw4);
#pragma unroll
                for (int word_i = 0; word_i < 4; ++word_i) {
                    const uint32_t gw_v = (BITS == 2) ? gw_words[word_i >> 1] : gw_words[word_i];
                    const uint32_t uw_v = (BITS == 2) ? uw_words[word_i >> 1] : uw_words[word_i];
                    const uint4 xv = __ldg(&x_vec4[x_col0 + word_i]);
                    const __half2* xh2 = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float x0 = __low2float(xh2[p]);
                        const float x1 = __high2float(xh2[p]);
                        const __half2 gd = (BITS == 2)
                            ? unpack_u2b2_pair_scaled_h2(gw_v, ((word_i & 1) << 2) + p, gs_h2, u2_add_bits)
                            : unpack_u4b8_pair_scaled_h2(gw_v, p, gs_h2);
                        const __half2 ud = (BITS == 2)
                            ? unpack_u2b2_pair_scaled_h2(uw_v, ((word_i & 1) << 2) + p, us_h2, u2_add_bits)
                            : unpack_u4b8_pair_scaled_h2(uw_v, p, us_h2);
                        gate_acc += __low2float(gd) * x0 + __high2float(gd) * x1;
                        up_acc += __low2float(ud) * x0 + __high2float(ud) * x1;
                    }
                }
            }
        }
        for (int off = lpr >> 1; off > 0; off >>= 1) {
            gate_acc += __shfl_xor_sync(0xffffffffu, gate_acc, off);
            up_acc += __shfl_xor_sync(0xffffffffu, up_acc, off);
        }
    } else {
#pragma unroll 4
        for (int w = lane; w < chunks8_per_row; w += 32) {
            const uint4 xv = __ldg(&x_vec4[w]);
            const uint32_t* x2 = reinterpret_cast<const uint32_t*>(&xv);
            const int w_word = (BITS == 2) ? (w >> 1) : w;
            const int p_base = (BITS == 2) ? ((w & 1) << 2) : 0;
            const uint32_t gw = __ldg(&gate_w[w_word]);
            const uint32_t uw = __ldg(&up_w[w_word]);
            const int g_idx = (group_shift >= 0) ? (w >> group_shift) : (w / words_per_group);
            const __half2 gs_h2 = __half2half2(__ldg(&gate_s[g_idx]));
            const __half2 us_h2 = __half2half2(__ldg(&up_s[g_idx]));
            uint32_t g_zp = 8u;
            uint32_t u_zp = 8u;
            if constexpr (HAS_ZP) {
                g_zp = load_zp_nibble(zp_exp, col, groups_per_row, g_idx);
                u_zp = load_zp_nibble(zp_exp, n_interm + col, groups_per_row, g_idx);
            }

#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const __half2 xh2 = *reinterpret_cast<const __half2*>(&x2[p]);
                const float x_lo = __low2float(xh2);
                const float x_hi = __high2float(xh2);

                const __half2 gwh2 = (BITS == 2)
                    ? unpack_u2b2_pair_scaled_h2(gw, p_base + p, gs_h2, u2_add_bits)
                    : (HAS_ZP
                        ? unpack_u4_zp_pair_scaled_h2(gw, p, g_zp, gs_h2)
                        : unpack_u4b8_pair_scaled_h2(gw, p, gs_h2));
                gate_acc += __low2float(gwh2) * x_lo;
                gate_acc += __high2float(gwh2) * x_hi;

                const __half2 uwh2 = (BITS == 2)
                    ? unpack_u2b2_pair_scaled_h2(uw, p_base + p, us_h2, u2_add_bits)
                    : (HAS_ZP
                        ? unpack_u4_zp_pair_scaled_h2(uw, p, u_zp, us_h2)
                        : unpack_u4b8_pair_scaled_h2(uw, p, us_h2));
                up_acc += __low2float(uwh2) * x_lo;
                up_acc += __high2float(uwh2) * x_hi;
            }
        }

        gate_acc = warp_reduce_sum(gate_acc);
        up_acc = warp_reduce_sum(up_acc);
    }

    if (lane == 0) {
        interm_out[(size_t)pair_idx * n_interm + col] =
            marlin_silu_and_mul_f16(__float2half_rn(gate_acc), __float2half_rn(up_acc));
    }
}

// Stage 2 (W4A16/W2A16 U4B8 / U2B2 / U4+ZP N-major): Fused down_proj + topk_weights sum + optional shared_expert * sigmoid(gate).
// down_packed: [num_experts, k_hidden, n_interm / (32 / BITS)] uint32_t
// down_scales: [num_experts, k_hidden, n_interm / group_size] __half
// down_qzeros: [num_experts, k_hidden / 8, n_interm / group_size] uint32_t (when HAS_ZP)
// Grid: ((k_hidden + 3) / 4, num_tokens), Block: 128 threads (4 warps).
template <bool HAS_ZP = false, int FIXED_WORDS_PER_ROW = 0, int FIXED_TOP_K = 0, int BITS = 4>
__global__ void __launch_bounds__(128, 8) moe_w4a16_down_accum_f16_kernel(
    const __half* __restrict__ interm_in,
    const uint32_t* __restrict__ down_packed,
    const __half* __restrict__ down_scales,
    const uint32_t* __restrict__ down_qzeros,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __half* shared_expert_out,
    const __half* __restrict__ shared_expert_gate_logits,
    __half* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int k_hidden,
    int n_interm,
    int group_size,
    bool subwarp_vec = false,
    uint32_t u2_add_bits = 0xdc08dc08u) {
    static_assert(BITS == 2 || BITS == 4, "BITS must be 2 or 4");
    static_assert(!HAS_ZP || BITS == 4, "HAS_ZP requires BITS == 4");
    using w_vec_t = typename std::conditional<BITS == 2, uint2, uint4>::type;
    constexpr uintptr_t kVecAlignMask = (BITS == 2) ? 7u : 15u;
    const int tok = blockIdx.y;
    if (tok >= num_tokens) return;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5; // 0..3

    const int chunks8_per_row = (FIXED_WORDS_PER_ROW > 0) ? FIXED_WORDS_PER_ROW : (n_interm >> 3);
    const int row_stride_words = (BITS == 2) ? (chunks8_per_row >> 1) : chunks8_per_row;
    const int words_per_group = group_size >> 3;
    const int group_shift = ((words_per_group & (words_per_group - 1)) == 0)
        ? (__ffs(words_per_group) - 1)
        : -1;
    const int groups_per_row = (n_interm + group_size - 1) / group_size;

    if (!HAS_ZP && FIXED_WORDS_PER_ROW > 0 && (FIXED_WORDS_PER_ROW & 3) == 0 &&
        FIXED_TOP_K > 0 && subwarp_vec) {
        constexpr int kU4PerRow = FIXED_WORDS_PER_ROW >> 2;
        constexpr int kFixedRowStrideWords = (BITS == 2) ? (FIXED_WORDS_PER_ROW >> 1) : FIXED_WORDS_PER_ROW;
        constexpr int kLpr =
            (kU4PerRow >= 32) ? 32 : (kU4PerRow >= 16) ? 16 : (kU4PerRow >= 8) ? 8 : 4;
        constexpr int kRpw = 32 / kLpr;
        const int sub_lane = lane & (kLpr - 1);
        const int sub_row = lane / kLpr;
        const int out_col = blockIdx.x * (4 * kRpw) + wid * kRpw + sub_row;
        if (out_col >= k_hidden) return;
        const int w_cols_per_group = words_per_group >> 2;
        float total_sum = 0.0f;
#pragma unroll
        for (int slot = 0; slot < FIXED_TOP_K; ++slot) {
            const int pair_idx = tok * FIXED_TOP_K + slot;
            const int expert_id = __ldg(&topk_ids[pair_idx]);
            if (expert_id < 0 || expert_id >= num_experts) continue;
            const __half tw_h = __float2half_rn(__ldg(&topk_weights[pair_idx]));

            const uint4* x_vec4 = (const uint4*)(interm_in + (size_t)pair_idx * n_interm);
            const size_t row_idx = (size_t)expert_id * k_hidden + out_col;
            const w_vec_t* dw_u4 = reinterpret_cast<const w_vec_t*>(down_packed + row_idx * kFixedRowStrideWords);
            const __half* ds_ptr = down_scales + row_idx * groups_per_row;

            float dot = 0.0f;
#pragma unroll
            for (int w_col = sub_lane; w_col < kU4PerRow; w_col += kLpr) {
                const int g_idx = w_col / w_cols_per_group;
                const int x_col0 = w_col * 4;
                const w_vec_t dw4 = __ldg(&dw_u4[w_col]);
                const __half2 ds_h2 = __half2half2(__ldg(&ds_ptr[g_idx]));
                const uint32_t* dw_words = reinterpret_cast<const uint32_t*>(&dw4);
#pragma unroll
                for (int word_i = 0; word_i < 4; ++word_i) {
                    const uint32_t dw = (BITS == 2) ? dw_words[word_i >> 1] : dw_words[word_i];
                    const uint4 xv = __ldg(&x_vec4[x_col0 + word_i]);
                    const __half2* xh2 = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const __half2 dwh2 = (BITS == 2)
                            ? unpack_u2b2_pair_scaled_h2(dw, ((word_i & 1) << 2) + p, ds_h2, u2_add_bits)
                            : unpack_u4b8_pair_scaled_h2(dw, p, ds_h2);
                        dot += __low2float(dwh2) * __low2float(xh2[p]) +
                               __high2float(dwh2) * __high2float(xh2[p]);
                    }
                }
            }
#pragma unroll
            for (int off = kLpr >> 1; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            total_sum += __half2float(__hmul(__float2half_rn(dot), tw_h));
        }
        if (sub_lane == 0) {
            __half res_h = __float2half_rn(total_sum);
            if (shared_expert_out != nullptr) {
                __half sh_h = shared_expert_out[(size_t)tok * k_hidden + out_col];
                if (shared_expert_gate_logits != nullptr) {
                    const float gl = __half2float(shared_expert_gate_logits[tok]);
                    const __half sig_h = __float2half_rn(__fdiv_rn(1.0f, 1.0f + __nv_expf(-gl)));
                    sh_h = __hmul(sig_h, sh_h);
                }
                res_h = __hadd(res_h, sh_h);
            }
            out[(size_t)tok * k_hidden + out_col] = res_h;
        }
        return;
    }

    const int out_col = blockIdx.x * 4 + wid;
    if (out_col >= k_hidden) return;

    float total_sum = 0.0f;

    if constexpr (FIXED_WORDS_PER_ROW > 0 && FIXED_TOP_K > 0) {
        constexpr int kFixedRowStrideWords = (BITS == 2) ? (FIXED_WORDS_PER_ROW >> 1) : FIXED_WORDS_PER_ROW;
#pragma unroll
        for (int slot = 0; slot < FIXED_TOP_K; ++slot) {
            const int pair_idx = tok * FIXED_TOP_K + slot;
            const int expert_id = __ldg(&topk_ids[pair_idx]);
            if (expert_id < 0 || expert_id >= num_experts) continue;
            const __half tw_h = __float2half_rn(__ldg(&topk_weights[pair_idx]));

            const uint4* x_vec4 = (const uint4*)(interm_in + (size_t)pair_idx * n_interm);
            const size_t row_idx = (size_t)expert_id * k_hidden + out_col;
            const uint32_t* dw_ptr = down_packed + row_idx * kFixedRowStrideWords;
            const __half* ds_ptr = down_scales + row_idx * groups_per_row;
            const uint32_t* zp_exp = HAS_ZP
                ? (down_qzeros + (size_t)expert_id * (k_hidden >> 3) * groups_per_row)
                : nullptr;

            float dot = 0.0f;
#pragma unroll
            for (int iter = 0; iter < ((FIXED_WORDS_PER_ROW + kWarpSize - 1) / kWarpSize); ++iter) {
                const int w = lane + iter * kWarpSize;
                if ((FIXED_WORDS_PER_ROW % kWarpSize) == 0 || w < FIXED_WORDS_PER_ROW) {
                    const uint4 xv = __ldg(&x_vec4[w]);
                    const uint32_t* x2 = reinterpret_cast<const uint32_t*>(&xv);
                    const int w_word = (BITS == 2) ? (w >> 1) : w;
                    const int p_base = (BITS == 2) ? ((w & 1) << 2) : 0;
                    const uint32_t dw = __ldg(&dw_ptr[w_word]);
                    const int g_idx = (group_shift >= 0) ? (w >> group_shift) : (w / words_per_group);
                    const __half2 ds_h2 = __half2half2(__ldg(&ds_ptr[g_idx]));
                    uint32_t d_zp = 8u;
                    if constexpr (HAS_ZP) {
                        d_zp = load_zp_nibble(zp_exp, out_col, groups_per_row, g_idx);
                    }

#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const __half2 xh2 = *reinterpret_cast<const __half2*>(&x2[p]);
                        const __half2 dwh2 = (BITS == 2)
                            ? unpack_u2b2_pair_scaled_h2(dw, p_base + p, ds_h2, u2_add_bits)
                            : (HAS_ZP
                                ? unpack_u4_zp_pair_scaled_h2(dw, p, d_zp, ds_h2)
                                : unpack_u4b8_pair_scaled_h2(dw, p, ds_h2));
                        dot += __low2float(dwh2) * __low2float(xh2);
                        dot += __high2float(dwh2) * __high2float(xh2);
                    }
                }
            }
            dot = warp_reduce_sum(dot);
            total_sum += __half2float(__hmul(__float2half_rn(dot), tw_h));
        }
    } else if (!HAS_ZP && (chunks8_per_row & 3) == 0 && (words_per_group & 3) == 0 &&
               (((uintptr_t)down_packed) & kVecAlignMask) == 0u) {
        const int k_u4_per_row = chunks8_per_row >> 2;
        const int w_cols_per_group = words_per_group >> 2;
        const int lpr =
            (k_u4_per_row >= 32) ? 32 : (k_u4_per_row >= 16) ? 16 : (k_u4_per_row >= 8) ? 8 : 4;
        for (int slot = 0; slot < top_k; ++slot) {
            const int pair_idx = tok * top_k + slot;
            const int expert_id = __ldg(&topk_ids[pair_idx]);
            if (expert_id < 0 || expert_id >= num_experts) continue;
            const __half tw_h = __float2half_rn(__ldg(&topk_weights[pair_idx]));

            const uint4* x_vec4 = (const uint4*)(interm_in + (size_t)pair_idx * n_interm);
            const size_t row_idx = (size_t)expert_id * k_hidden + out_col;
            const w_vec_t* dw_u4 = reinterpret_cast<const w_vec_t*>(down_packed + row_idx * row_stride_words);
            const __half* ds_ptr = down_scales + row_idx * groups_per_row;

            float dot = 0.0f;
            if (lane < lpr) {
                for (int w_col = lane; w_col < k_u4_per_row; w_col += lpr) {
                    const int g_idx = w_col / w_cols_per_group;
                    const int x_col0 = w_col * 4;
                    const w_vec_t dw4 = __ldg(&dw_u4[w_col]);
                    const __half2 ds_h2 = __half2half2(__ldg(&ds_ptr[g_idx]));
                    const uint32_t* dw_words = reinterpret_cast<const uint32_t*>(&dw4);
#pragma unroll
                    for (int word_i = 0; word_i < 4; ++word_i) {
                        const uint32_t dw = (BITS == 2) ? dw_words[word_i >> 1] : dw_words[word_i];
                        const uint4 xv = __ldg(&x_vec4[x_col0 + word_i]);
                        const __half2* xh2 = reinterpret_cast<const __half2*>(&xv);
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const __half2 dwh2 = (BITS == 2)
                                ? unpack_u2b2_pair_scaled_h2(dw, ((word_i & 1) << 2) + p, ds_h2, u2_add_bits)
                                : unpack_u4b8_pair_scaled_h2(dw, p, ds_h2);
                            dot += __low2float(dwh2) * __low2float(xh2[p]) +
                                   __high2float(dwh2) * __high2float(xh2[p]);
                        }
                    }
                }
            }
            for (int off = lpr >> 1; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            total_sum += __half2float(__hmul(__float2half_rn(dot), tw_h));
        }
    } else {
        for (int slot = 0; slot < top_k; ++slot) {
            const int pair_idx = tok * top_k + slot;
            const int expert_id = __ldg(&topk_ids[pair_idx]);
            if (expert_id < 0 || expert_id >= num_experts) continue;
            const __half tw_h = __float2half_rn(__ldg(&topk_weights[pair_idx]));

            const uint4* x_vec4 = (const uint4*)(interm_in + (size_t)pair_idx * n_interm);
            const size_t row_idx = (size_t)expert_id * k_hidden + out_col;
            const uint32_t* dw_ptr = down_packed + row_idx * row_stride_words;
            const __half* ds_ptr = down_scales + row_idx * groups_per_row;
            const uint32_t* zp_exp = HAS_ZP
                ? (down_qzeros + (size_t)expert_id * (k_hidden >> 3) * groups_per_row)
                : nullptr;

            float dot = 0.0f;
            for (int w = lane; w < chunks8_per_row; w += 32) {
                const uint4 xv = __ldg(&x_vec4[w]);
                const uint32_t* x2 = reinterpret_cast<const uint32_t*>(&xv);
                const int w_word = (BITS == 2) ? (w >> 1) : w;
                const int p_base = (BITS == 2) ? ((w & 1) << 2) : 0;
                const uint32_t dw = __ldg(&dw_ptr[w_word]);
                const int g_idx = (group_shift >= 0) ? (w >> group_shift) : (w / words_per_group);
                const __half2 ds_h2 = __half2half2(__ldg(&ds_ptr[g_idx]));
                uint32_t d_zp = 8u;
                if constexpr (HAS_ZP) {
                    d_zp = load_zp_nibble(zp_exp, out_col, groups_per_row, g_idx);
                }

#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const __half2 xh2 = *reinterpret_cast<const __half2*>(&x2[p]);
                    const __half2 dwh2 = (BITS == 2)
                        ? unpack_u2b2_pair_scaled_h2(dw, p_base + p, ds_h2, u2_add_bits)
                        : (HAS_ZP
                            ? unpack_u4_zp_pair_scaled_h2(dw, p, d_zp, ds_h2)
                            : unpack_u4b8_pair_scaled_h2(dw, p, ds_h2));
                    dot += __low2float(dwh2) * __low2float(xh2);
                    dot += __high2float(dwh2) * __high2float(xh2);
                }
            }
            dot = warp_reduce_sum(dot);
            total_sum += __half2float(__hmul(__float2half_rn(dot), tw_h));
        }
    }

    if (lane == 0) {
        __half res_h = __float2half_rn(total_sum);
        if (shared_expert_out != nullptr) {
            __half sh_h = shared_expert_out[(size_t)tok * k_hidden + out_col];
            if (shared_expert_gate_logits != nullptr) {
                const float gl = __half2float(shared_expert_gate_logits[tok]);
                const __half sig_h = __float2half_rn(__fdiv_rn(1.0f, 1.0f + __nv_expf(-gl)));
                sh_h = __hmul(sig_h, sh_h);
            }
            res_h = __hadd(res_h, sh_h);
        }
        out[(size_t)tok * k_hidden + out_col] = res_h;
    }
}

// --- Token-grouped (expert_id, token_slot) Marlin/moe_wna16 mma.sync MoE (M >= 4) ---

// Templated CUDA-Graph-safe single-CTA shared-memory counting sort grouping
// `total_pairs = num_tokens * top_k` routed (token, topk_slot) pairs into homogeneous
// BLOCK_M (`4` for sparse M=4..31 batches, `16` for dense mma.sync tiles) expert tiles.
template <int BLOCK_M>
__global__ void moe_align_block_size_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_pair_ids,
    int32_t* __restrict__ tile_expert_ids,
    int total_pairs,
    int num_experts,
    int max_tiles,
    const int32_t* __restrict__ active_count = nullptr) {
    if (active_count != nullptr && __ldg(active_count) <= 0) return;
    __shared__ int s_counts[1024];
    __shared__ int s_write_off[1024];

    const int tid = (int)threadIdx.x;
    for (int e = tid; e < num_experts; e += 256) {
        s_counts[e] = 0;
    }
    const int total_slots = max_tiles * BLOCK_M;
    for (int i = tid; i < total_slots; i += 256) {
        sorted_pair_ids[i] = -1;
    }
    for (int t = tid; t < max_tiles; t += 256) {
        tile_expert_ids[t] = -1;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int e = topk_ids[p];
        if (e >= 0 && e < num_experts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    if (num_experts <= 256) {
        const int c = (tid < num_experts) ? s_counts[tid] : 0;
        const int nt = (c > 0) ? ((c + BLOCK_M - 1) / BLOCK_M) : 0;
        int scan = nt;
        const int lane = tid & 31;
        const int wid = tid >> 5;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off) scan += v;
        }
        __shared__ int s_warp_tot[8];
        if (lane == 31) s_warp_tot[wid] = scan;
        __syncthreads();
        if (wid == 0) {
            int wscan = (lane < 8) ? s_warp_tot[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, wscan, off);
                if (lane >= off) wscan += v;
            }
            if (lane < 8) s_warp_tot[lane] = wscan;
        }
        __syncthreads();
        const int warp_base = (wid > 0) ? s_warp_tot[wid - 1] : 0;
        const int start_tile = warp_base + (scan - nt);
        if (tid < num_experts) {
            s_write_off[tid] = start_tile * BLOCK_M;
            for (int t = 0; t < nt; ++t) {
                tile_expert_ids[start_tile + t] = tid;
            }
        }
    } else if (tid == 0) {
        int cur_tile = 0;
        for (int e = 0; e < num_experts; ++e) {
            const int c = s_counts[e];
            s_write_off[e] = cur_tile * BLOCK_M;
            if (c > 0) {
                const int nt = (c + BLOCK_M - 1) / BLOCK_M;
                for (int t = 0; t < nt; ++t) {
                    tile_expert_ids[cur_tile + t] = e;
                }
                cur_tile += nt;
            }
        }
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        const int e = topk_ids[p];
        if (e >= 0 && e < num_experts) {
            const int pos = atomicAdd(&s_write_off[e], 1);
            sorted_pair_ids[pos] = p;
        }
    }
}

// Grouped Stage 1 (W4A16 U4B8 / U4+ZP -> m16n8k16 mma.sync):
// Computes gate_proj AND up_proj simultaneously (2x activation A register reuse) + SiLU(gate) * up (+ optional H_64).
// Grid: ((n_interm + 31) / 32, max_tiles) when !APPLY_HAD64, or ((n_interm + 63) / 64, max_tiles) when APPLY_HAD64.
// Block: 128 (4 warps; 8 gate + 8 up cols/warp = 32 cols/CTA, or 2x32 = 64 cols/CTA when APPLY_HAD64).
template <bool HAS_ZP = false, bool APPLY_HAD64 = false, int BITS = 4>
__global__ void moe_w4a16_grouped_gate_up_silu_mma_f16_kernel(
    const __half* __restrict__ x,
    const uint32_t* __restrict__ gate_up_packed,
    const __half* __restrict__ gate_up_scales,
    const uint32_t* __restrict__ gate_up_qzeros,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ tile_expert_ids,
    __half* __restrict__ interm_out,
    int top_k,
    int n_interm,
    int k_hidden,
    int group_size,
    uint32_t u2_add_bits = 0xdc08dc08u) {
    static_assert(BITS == 2 || BITS == 4, "BITS must be 2 or 4");
    static_assert(!HAS_ZP || BITS == 4, "HAS_ZP requires BITS == 4");
    const int tile_idx = (int)blockIdx.y;
    const int expert_id = tile_expert_ids[tile_idx];
    if (expert_id < 0) return;

    __shared__ __align__(16) __half s_a[16][72];
    __shared__ __align__(16) __half s_had[16][64];
    __shared__ int s_pairs[16];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    if (tid < 16) {
        s_pairs[tid] = sorted_pair_ids[(tile_idx << 4) + tid];
    }
    __syncthreads();

    const int words_per_row = (BITS == 2) ? (k_hidden >> 4) : (k_hidden >> 3);
    const int groups_per_row = k_hidden / group_size;
    const size_t exp_base = (size_t)expert_id * (size_t)(2 * n_interm);
    const uint32_t* zp_exp = HAS_ZP
        ? (gate_up_qzeros + (size_t)expert_id * ((size_t)(2 * n_interm) >> 3) * groups_per_row)
        : nullptr;

    const int load_r = tid >> 3;
    const int load_c8 = (tid & 7) << 3;
    const int load_pair = s_pairs[load_r];
    const int load_tok = (load_pair >= 0) ? (load_pair / top_k) : -1;

    constexpr int SUB_TILES = APPLY_HAD64 ? 2 : 1;
    for (int st_idx = 0; st_idx < SUB_TILES; ++st_idx) {
        const int n_warp_base =
            (int)blockIdx.x * (APPLY_HAD64 ? 64 : 32) + st_idx * 32 + wid * 8;
        const int n_col = n_warp_base + group_id;
        const bool n_valid = (n_col < n_interm);

        const uint32_t* gate_w_row = n_valid
            ? (gate_up_packed + (exp_base + (size_t)n_col) * words_per_row)
            : nullptr;
        const uint32_t* up_w_row = n_valid
            ? (gate_up_packed + (exp_base + (size_t)(n_interm + n_col)) * words_per_row)
            : nullptr;
        const __half* gate_s_row = n_valid
            ? (gate_up_scales + (exp_base + (size_t)n_col) * groups_per_row)
            : nullptr;
        const __half* up_s_row = n_valid
            ? (gate_up_scales + (exp_base + (size_t)(n_interm + n_col)) * groups_per_row)
            : nullptr;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        for (int kc = 0; kc < k_hidden; kc += 64) {
            if (load_tok >= 0) {
                *reinterpret_cast<uint4*>(&s_a[load_r][load_c8]) =
                    *reinterpret_cast<const uint4*>(&x[(size_t)load_tok * k_hidden + kc + load_c8]);
            } else {
                *reinterpret_cast<uint4*>(&s_a[load_r][load_c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            const int g_idx = kc / group_size;
            const bool group_covers_ktile = ((group_size & 63) == 0);
            const __half2 gs_h2 = n_valid ? __half2half2(gate_s_row[g_idx]) : __float2half2_rn(0.0f);
            const __half2 us_h2 = n_valid ? __half2half2(up_s_row[g_idx]) : __float2half2_rn(0.0f);
            uint32_t g_zp_64 = 8u;
            uint32_t u_zp_64 = 8u;
            if constexpr (HAS_ZP) {
                if (n_valid && group_covers_ktile) {
                    g_zp_64 = load_zp_nibble(zp_exp, n_col, groups_per_row, g_idx);
                    u_zp_64 = load_zp_nibble(zp_exp, n_interm + n_col, groups_per_row, g_idx);
                }
            }

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_off = ks << 4;
                const int col_base = kc + k_off;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[group_id][k_off + 2 * tid_in_grp]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[group_id + 8][k_off + 2 * tid_in_grp]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[group_id][k_off + 8 + 2 * tid_in_grp]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[group_id + 8][k_off + 8 + 2 * tid_in_grp]);

                uint32_t gb0 = 0u, gb1 = 0u, ub0 = 0u, ub1 = 0u;
                if (n_valid) {
                    const int cur_g = col_base / group_size;
                    const __half2 gs_cur = group_covers_ktile
                        ? gs_h2
                        : __half2half2(gate_s_row[cur_g]);
                    const __half2 us_cur = group_covers_ktile
                        ? us_h2
                        : __half2half2(up_s_row[cur_g]);
                    if constexpr (BITS == 2) {
                        const int w_idx = col_base >> 4;
                        const uint32_t gw16 = gate_w_row[w_idx];
                        const uint32_t uw16 = up_w_row[w_idx];
                        gb0 = unpack_u2b2_pair_scaled(gw16, tid_in_grp, gs_cur, u2_add_bits);
                        gb1 = unpack_u2b2_pair_scaled(gw16, tid_in_grp + 4, gs_cur, u2_add_bits);
                        ub0 = unpack_u2b2_pair_scaled(uw16, tid_in_grp, us_cur, u2_add_bits);
                        ub1 = unpack_u2b2_pair_scaled(uw16, tid_in_grp + 4, us_cur, u2_add_bits);
                    } else if constexpr (HAS_ZP) {
                        const int w_idx = col_base >> 3;
                        const uint32_t g_zp = group_covers_ktile
                            ? g_zp_64
                            : load_zp_nibble(zp_exp, n_col, groups_per_row, cur_g);
                        const uint32_t u_zp = group_covers_ktile
                            ? u_zp_64
                            : load_zp_nibble(zp_exp, n_interm + n_col, groups_per_row, cur_g);
                        gb0 = unpack_u4_zp_pair_scaled(gate_w_row[w_idx], tid_in_grp, g_zp, gs_cur);
                        gb1 = unpack_u4_zp_pair_scaled(gate_w_row[w_idx + 1], tid_in_grp, g_zp, gs_cur);
                        ub0 = unpack_u4_zp_pair_scaled(up_w_row[w_idx], tid_in_grp, u_zp, us_cur);
                        ub1 = unpack_u4_zp_pair_scaled(up_w_row[w_idx + 1], tid_in_grp, u_zp, us_cur);
                    } else {
                        const int w_idx = col_base >> 3;
                        gb0 = unpack_u4b8_pair_scaled(gate_w_row[w_idx], tid_in_grp, gs_cur);
                        gb1 = unpack_u4b8_pair_scaled(gate_w_row[w_idx + 1], tid_in_grp, gs_cur);
                        ub0 = unpack_u4b8_pair_scaled(up_w_row[w_idx], tid_in_grp, us_cur);
                        ub1 = unpack_u4b8_pair_scaled(up_w_row[w_idx + 1], tid_in_grp, us_cur);
                    }
                }
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(g0), "+f"(g1), "+f"(g2), "+f"(g3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(gb0), "r"(gb1));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(u0), "+f"(u1), "+f"(u2), "+f"(u3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(ub0), "r"(ub1));
            }
            __syncthreads();
        }

        const int out_c0 = n_warp_base + 2 * tid_in_grp;
        if constexpr (APPLY_HAD64) {
            const int local_c0 = st_idx * 32 + wid * 8 + 2 * tid_in_grp;
            const __half v0 = marlin_silu_and_mul_f16(__float2half_rn(g0), __float2half_rn(u0));
            const __half v1 = marlin_silu_and_mul_f16(__float2half_rn(g1), __float2half_rn(u1));
            const __half v2 = marlin_silu_and_mul_f16(__float2half_rn(g2), __float2half_rn(u2));
            const __half v3 = marlin_silu_and_mul_f16(__float2half_rn(g3), __float2half_rn(u3));
            *reinterpret_cast<__half2*>(&s_had[group_id][local_c0]) = __halves2half2(v0, v1);
            *reinterpret_cast<__half2*>(&s_had[group_id + 8][local_c0]) = __halves2half2(v2, v3);
        } else if (out_c0 + 1 < n_interm) {
            const int p0 = s_pairs[group_id];
            if (p0 >= 0) {
                const __half v0 = marlin_silu_and_mul_f16(__float2half_rn(g0), __float2half_rn(u0));
                const __half v1 = marlin_silu_and_mul_f16(__float2half_rn(g1), __float2half_rn(u1));
                *reinterpret_cast<__half2*>(&interm_out[(size_t)p0 * n_interm + out_c0]) =
                    __halves2half2(v0, v1);
            }
            const int p1 = s_pairs[group_id + 8];
            if (p1 >= 0) {
                const __half v2 = marlin_silu_and_mul_f16(__float2half_rn(g2), __float2half_rn(u2));
                const __half v3 = marlin_silu_and_mul_f16(__float2half_rn(g3), __float2half_rn(u3));
                *reinterpret_cast<__half2*>(&interm_out[(size_t)p1 * n_interm + out_c0]) =
                    __halves2half2(v2, v3);
            }
        }
    }

    if constexpr (APPLY_HAD64) {
        __syncthreads();
        const int grp = tid >> 4;
        const int lane16 = tid & 15;
        const int block_col_base = (int)blockIdx.x * 64;
        if (block_col_base < n_interm) {
#pragma unroll
            for (int r_off = 0; r_off < 16; r_off += 8) {
                const int r = grp + r_off;
                const int p = s_pairs[r];
                if (p >= 0) {
                    const uint2 v = reinterpret_cast<const uint2*>(s_had[r])[lane16];
                    reinterpret_cast<uint2*>(
                        &interm_out[(size_t)p * n_interm + block_col_base])[lane16] =
                        warp34::hadamard64_vec4_f16(v);
                }
            }
        }
    }
}

// Grouped Stage 2a (W4A16 U4B8 / U4+ZP -> m16n8k16 mma.sync with donor Marlin FP16 pre-scaling):
// Computes FP16 topk_weights[pair] * FP16(interm_in[pair] @ W_down[expert]^T) into FP16 `stage2_pair_out`.
// Grid: ((k_hidden + 63) / 64, max_tiles), Block: 128 (4 warps; 2x8 = 16 cols/warp = 64 cols/CTA).
template <bool HAS_ZP = false, int BITS = 4>
__global__ void moe_w4a16_grouped_down_mma_f16_kernel(
    const __half* __restrict__ interm_in,
    const uint32_t* __restrict__ down_packed,
    const __half* __restrict__ down_scales,
    const uint32_t* __restrict__ down_qzeros,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ tile_expert_ids,
    const float* __restrict__ topk_weights,
    __half* __restrict__ stage2_pair_out,
    int k_hidden,
    int n_interm,
    int group_size,
    uint32_t u2_add_bits = 0xdc08dc08u) {
    static_assert(BITS == 2 || BITS == 4, "BITS must be 2 or 4");
    static_assert(!HAS_ZP || BITS == 4, "HAS_ZP requires BITS == 4");
    const int tile_idx = (int)blockIdx.y;
    const int expert_id = tile_expert_ids[tile_idx];
    if (expert_id < 0) return;

    __shared__ __align__(16) __half s_a[16][72];
    __shared__ int s_pairs[16];
    __shared__ __half s_tw[16];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    if (tid < 16) {
        const int p = sorted_pair_ids[(tile_idx << 4) + tid];
        s_pairs[tid] = p;
        s_tw[tid] = (p >= 0) ? __float2half_rn(topk_weights[p]) : __float2half_rn(0.0f);
    }
    __syncthreads();

    const int out_warp_base = (int)blockIdx.x * 64 + wid * 16;
    const int col_a = out_warp_base + group_id;
    const int col_b = out_warp_base + 8 + group_id;
    const bool valid_a = (col_a < k_hidden);
    const bool valid_b = (col_b < k_hidden);

    const int words_per_row = (BITS == 2) ? (n_interm >> 4) : (n_interm >> 3);
    const int groups_per_row = n_interm / group_size;
    const size_t exp_base = (size_t)expert_id * (size_t)k_hidden;
    const uint32_t* dw_a = valid_a ? (down_packed + (exp_base + (size_t)col_a) * words_per_row) : nullptr;
    const uint32_t* dw_b = valid_b ? (down_packed + (exp_base + (size_t)col_b) * words_per_row) : nullptr;
    const __half* ds_a = valid_a ? (down_scales + (exp_base + (size_t)col_a) * groups_per_row) : nullptr;
    const __half* ds_b = valid_b ? (down_scales + (exp_base + (size_t)col_b) * groups_per_row) : nullptr;
    const uint32_t* zp_exp = HAS_ZP
        ? (down_qzeros + (size_t)expert_id * ((size_t)k_hidden >> 3) * groups_per_row)
        : nullptr;

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int load_r = tid >> 3;
    const int load_c8 = (tid & 7) << 3;
    const int load_pair = s_pairs[load_r];

    for (int kc = 0; kc < n_interm; kc += 64) {
        if (load_pair >= 0) {
            *reinterpret_cast<uint4*>(&s_a[load_r][load_c8]) =
                *reinterpret_cast<const uint4*>(&interm_in[(size_t)load_pair * n_interm + kc + load_c8]);
        } else {
            *reinterpret_cast<uint4*>(&s_a[load_r][load_c8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const int g_idx = kc / group_size;
        const bool group_covers_ktile = ((group_size & 63) == 0);
        const __half2 sa_h2 = valid_a ? __half2half2(ds_a[g_idx]) : __float2half2_rn(0.0f);
        const __half2 sb_h2 = valid_b ? __half2half2(ds_b[g_idx]) : __float2half2_rn(0.0f);
        uint32_t za_64 = 8u;
        uint32_t zb_64 = 8u;
        if constexpr (HAS_ZP) {
            if (group_covers_ktile) {
                if (valid_a) za_64 = load_zp_nibble(zp_exp, col_a, groups_per_row, g_idx);
                if (valid_b) zb_64 = load_zp_nibble(zp_exp, col_b, groups_per_row, g_idx);
            }
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks << 4;
            const int col_base = kc + k_off;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[group_id][k_off + 2 * tid_in_grp]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[group_id + 8][k_off + 2 * tid_in_grp]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[group_id][k_off + 8 + 2 * tid_in_grp]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[group_id + 8][k_off + 8 + 2 * tid_in_grp]);

            const int cur_g = col_base / group_size;
            uint32_t ba0 = 0u, ba1 = 0u, bb0 = 0u, bb1 = 0u;
            if (valid_a) {
                const __half2 sa_cur = group_covers_ktile
                    ? sa_h2
                    : __half2half2(ds_a[cur_g]);
                if constexpr (BITS == 2) {
                    const int w_idx = col_base >> 4;
                    const uint32_t dwa16 = dw_a[w_idx];
                    ba0 = unpack_u2b2_pair_scaled(dwa16, tid_in_grp, sa_cur, u2_add_bits);
                    ba1 = unpack_u2b2_pair_scaled(dwa16, tid_in_grp + 4, sa_cur, u2_add_bits);
                } else if constexpr (HAS_ZP) {
                    const int w_idx = col_base >> 3;
                    const uint32_t za = group_covers_ktile
                        ? za_64
                        : load_zp_nibble(zp_exp, col_a, groups_per_row, cur_g);
                    ba0 = unpack_u4_zp_pair_scaled(dw_a[w_idx], tid_in_grp, za, sa_cur);
                    ba1 = unpack_u4_zp_pair_scaled(dw_a[w_idx + 1], tid_in_grp, za, sa_cur);
                } else {
                    const int w_idx = col_base >> 3;
                    ba0 = unpack_u4b8_pair_scaled(dw_a[w_idx], tid_in_grp, sa_cur);
                    ba1 = unpack_u4b8_pair_scaled(dw_a[w_idx + 1], tid_in_grp, sa_cur);
                }
            }
            if (valid_b) {
                const __half2 sb_cur = group_covers_ktile
                    ? sb_h2
                    : __half2half2(ds_b[cur_g]);
                if constexpr (BITS == 2) {
                    const int w_idx = col_base >> 4;
                    const uint32_t dwb16 = dw_b[w_idx];
                    bb0 = unpack_u2b2_pair_scaled(dwb16, tid_in_grp, sb_cur, u2_add_bits);
                    bb1 = unpack_u2b2_pair_scaled(dwb16, tid_in_grp + 4, sb_cur, u2_add_bits);
                } else if constexpr (HAS_ZP) {
                    const int w_idx = col_base >> 3;
                    const uint32_t zb = group_covers_ktile
                        ? zb_64
                        : load_zp_nibble(zp_exp, col_b, groups_per_row, cur_g);
                    bb0 = unpack_u4_zp_pair_scaled(dw_b[w_idx], tid_in_grp, zb, sb_cur);
                    bb1 = unpack_u4_zp_pair_scaled(dw_b[w_idx + 1], tid_in_grp, zb, sb_cur);
                } else {
                    const int w_idx = col_base >> 3;
                    bb0 = unpack_u4b8_pair_scaled(dw_b[w_idx], tid_in_grp, sb_cur);
                    bb1 = unpack_u4b8_pair_scaled(dw_b[w_idx + 1], tid_in_grp, sb_cur);
                }
            }
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0_0), "+f"(d0_1), "+f"(d0_2), "+f"(d0_3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(ba0), "r"(ba1));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d1_0), "+f"(d1_1), "+f"(d1_2), "+f"(d1_3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bb0), "r"(bb1));
        }
        __syncthreads();
    }

    const int c0_a = out_warp_base + 2 * tid_in_grp;
    const int c0_b = out_warp_base + 8 + 2 * tid_in_grp;
    const int p0 = s_pairs[group_id];
    if (p0 >= 0) {
        const __half2 tw0_h2 = __half2half2(s_tw[group_id]);
        if (c0_a + 1 < k_hidden) {
            *reinterpret_cast<__half2*>(&stage2_pair_out[(size_t)p0 * k_hidden + c0_a]) =
                __hmul2(__floats2half2_rn(d0_0, d0_1), tw0_h2);
        }
        if (c0_b + 1 < k_hidden) {
            *reinterpret_cast<__half2*>(&stage2_pair_out[(size_t)p0 * k_hidden + c0_b]) =
                __hmul2(__floats2half2_rn(d1_0, d1_1), tw0_h2);
        }
    }
    const int p1 = s_pairs[group_id + 8];
    if (p1 >= 0) {
        const __half2 tw1_h2 = __half2half2(s_tw[group_id + 8]);
        if (c0_a + 1 < k_hidden) {
            *reinterpret_cast<__half2*>(&stage2_pair_out[(size_t)p1 * k_hidden + c0_a]) =
                __hmul2(__floats2half2_rn(d0_2, d0_3), tw1_h2);
        }
        if (c0_b + 1 < k_hidden) {
            *reinterpret_cast<__half2*>(&stage2_pair_out[(size_t)p1 * k_hidden + c0_b]) =
                __hmul2(__floats2half2_rn(d1_2, d1_3), tw1_h2);
        }
    }
}

} // namespace warp34_moe

#include "moe_sparse_inline.cuh"

namespace warp34_moe {

// Deterministic Stage 2b reduction in slot order (0..top_k-1) + FP16 shared_expert * sigmoid(gate).
// Grid: ((k_hidden + 511) / 512, num_tokens), Block: 128 (4 columns/thread via uint2 = 2x __half2).
__global__ void moe_down_topk_reduce_f16_kernel(
    const __half* __restrict__ stage2_pair_out,
    const int32_t* __restrict__ topk_ids,
    const __half* shared_expert_out,
    const __half* __restrict__ shared_expert_gate_logits,
    __half* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int k_hidden,
    const int32_t* __restrict__ active_count = nullptr) {
    if (active_count != nullptr && __ldg(active_count) <= 0) return;
    const int tok = (int)blockIdx.y;
    if (tok >= num_tokens) return;
    const int col4 = (int)blockIdx.x * 512 + (int)threadIdx.x * 4;
    if (col4 + 3 >= k_hidden) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int pair_idx = tok * top_k + slot;
        const int e = topk_ids[pair_idx];
        if (e >= 0 && e < num_experts) {
            const uint2 v =
                *reinterpret_cast<const uint2*>(&stage2_pair_out[(size_t)pair_idx * k_hidden + col4]);
            const __half2 vlo = *reinterpret_cast<const __half2*>(&v.x);
            const __half2 vhi = *reinterpret_cast<const __half2*>(&v.y);
            s0 += __low2float(vlo);
            s1 += __high2float(vlo);
            s2 += __low2float(vhi);
            s3 += __high2float(vhi);
        }
    }

    __half2 out_lo = __floats2half2_rn(s0, s1);
    __half2 out_hi = __floats2half2_rn(s2, s3);

    if (shared_expert_out != nullptr) {
        const uint2 sh2 =
            *reinterpret_cast<const uint2*>(&shared_expert_out[(size_t)tok * k_hidden + col4]);
        __half2 sh_lo = *reinterpret_cast<const __half2*>(&sh2.x);
        __half2 sh_hi = *reinterpret_cast<const __half2*>(&sh2.y);
        if (shared_expert_gate_logits != nullptr) {
            const float gl = __half2float(shared_expert_gate_logits[tok]);
            const __half sig_h = __float2half_rn(__fdiv_rn(1.0f, 1.0f + __nv_expf(-gl)));
            const __half2 sig_h2 = __half2half2(sig_h);
            sh_lo = __hmul2(sig_h2, sh_lo);
            sh_hi = __hmul2(sig_h2, sh_hi);
        }
        out_lo = __hadd2(out_lo, sh_lo);
        out_hi = __hadd2(out_hi, sh_hi);
    }

    uint2 out_u2;
    out_u2.x = *reinterpret_cast<const uint32_t*>(&out_lo);
    out_u2.y = *reinterpret_cast<const uint32_t*>(&out_hi);
    *reinterpret_cast<uint2*>(&out[(size_t)tok * k_hidden + col4]) = out_u2;
}

// Sparse active-pair-only in-place H_64 transform for `moe_wxa16_pulled_add_f16_impl`.
// Skips the entire grid when `*active_count <= 0` and skips every non-pulled `(tok, slot)` pair,
// avoiding full `[np, n_interm]` RMW traffic while keeping Stage-1 `cta_rows = 16`.
__global__ void moe_pulled_hadamard64_f16_kernel(
    __half* __restrict__ interm,
    const int32_t* __restrict__ pulled_topk_ids,
    const int32_t* __restrict__ active_count,
    int n_interm,
    int num_experts) {
    if (active_count != nullptr && __ldg(active_count) <= 0) return;
    const int pair_idx = (int)blockIdx.y;
    const int e = __ldg(&pulled_topk_ids[pair_idx]);
    if (e < 0 || e >= num_experts) return;
    const int tid = (int)threadIdx.x;
    const int base_col = ((int)blockIdx.x * 2 + (tid >> 4)) * 64;
    if (base_col >= n_interm) return;
    uint2* row_u2 = reinterpret_cast<uint2*>(interm + (size_t)pair_idx * n_interm + base_col);
    const int lane16 = tid & 15;
    row_u2[lane16] = warp34::hadamard64_vec4_f16(row_u2[lane16], tid);
}

template <int BLOCK_M>
static inline int compute_moe_max_tiles(int total_pairs, int num_experts) {
    const int e_star = (total_pairs < num_experts) ? total_pairs : num_experts;
    return e_star + ((total_pairs - e_star) / BLOCK_M);
}

static inline bool can_use_grouped_mma_moe_shape(
    const warp34_exec* ex,
    int num_tokens,
    int total_pairs,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size) {
    return num_tokens >= 4 &&
           total_pairs >= num_experts &&
           num_experts > 0 && num_experts <= 1024 &&
           (n_interm % 64) == 0 && (n_interm % group_size) == 0 &&
           (k_hidden % 64) == 0 && (k_hidden % group_size) == 0 &&
           (group_size % 16) == 0 &&
           ex->scratch_ptr != 0 &&
           (ex->scratch_ptr & 15u) == 0u;
}

static inline bool can_use_grouped_mma_moe(
    const warp34_exec* ex,
    int num_tokens,
    int total_pairs,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size,
    size_t needed_bytes) {
    return can_use_grouped_mma_moe_shape(
               ex, num_tokens, total_pairs, num_experts, n_interm, k_hidden, group_size) &&
           ex->scratch_size >= needed_bytes;
}

static inline size_t grouped_mma_stage2_scratch_bytes(
    int chunk_tokens,
    int top_k,
    int num_experts,
    int k_hidden,
    int* out_max_tiles16,
    size_t* out_pairs16,
    size_t* out_tiles16) {
    const int cp = chunk_tokens * top_k;
    const int mt = compute_moe_max_tiles<16>(cp, num_experts);
    const size_t p16 = (size_t)mt * 16u * sizeof(int32_t);
    const size_t t16 = (((size_t)mt * sizeof(int32_t)) + 15u) & ~15u;
    const size_t s2 = (size_t)cp * (size_t)k_hidden * sizeof(__half);
    if (out_max_tiles16) *out_max_tiles16 = mt;
    if (out_pairs16) *out_pairs16 = p16;
    if (out_tiles16) *out_tiles16 = t16;
    return p16 + t16 + s2;
}

// Returns balanced chunk count >= 1 if `num_tokens` can be partitioned into
// Grouped-MMA-eligible chunks that each fit in `ex->scratch_size` with zero
// extra VRAM allocation, or 0 if scratch is too small even for a minimal chunk.
static inline int plan_grouped_mma_chunks(
    const warp34_exec* ex,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size) {
    if (!can_use_grouped_mma_moe_shape(
            ex, num_tokens, num_tokens * top_k, num_experts, n_interm, k_hidden, group_size)) {
        return 0;
    }
    const int min_chunk_m = (num_experts + top_k - 1) / top_k;
    const int floor_m = (min_chunk_m > 4) ? min_chunk_m : 4;
    if (grouped_mma_stage2_scratch_bytes(floor_m, top_k, num_experts, k_hidden, nullptr, nullptr, nullptr) >
        ex->scratch_size) {
        return 0;
    }
    const int max_chunks = num_tokens / floor_m;
    for (int chunks = 1; chunks <= max_chunks; ++chunks) {
        const int ceil_m = (num_tokens + chunks - 1) / chunks;
        if (grouped_mma_stage2_scratch_bytes(ceil_m, top_k, num_experts, k_hidden, nullptr, nullptr, nullptr) <=
            ex->scratch_size) {
            return chunks;
        }
    }
    return 0;
}

} // namespace warp34_moe

extern "C" int warp34_moe_w4a16_select_regime(
    const warp34_exec* ex,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size);

namespace warp34_moe {

template <int BITS>
static int moe_wna16_gate_up_silu_f16_impl(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const int32_t* topk_ids,
    void* interm_out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size) {
    constexpr int kPackFactor = 32 / BITS;
    if (ex == nullptr || x == nullptr || gate_up_packed == nullptr || gate_up_scales == nullptr ||
        topk_ids == nullptr || interm_out == nullptr || num_tokens < 0 || top_k <= 0 ||
        num_experts <= 0 || n_interm <= 0 || k_hidden <= 0 || (k_hidden % kPackFactor) != 0 ||
        group_size <= 0 || (group_size % kPackFactor) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens == 0) return 0;
    const int total_pairs = num_tokens * top_k;
    const int max_tiles16 = compute_moe_max_tiles<16>(total_pairs, num_experts);
    const size_t pairs16 = (size_t)max_tiles16 * 16u * sizeof(int32_t);
    const size_t tiles16 = (((size_t)max_tiles16 * sizeof(int32_t)) + 15u) & ~15u;
    if (can_use_grouped_mma_moe(
            ex, num_tokens, total_pairs, num_experts, n_interm, k_hidden, group_size,
            pairs16 + tiles16)) {
        uint8_t* ws = reinterpret_cast<uint8_t*>((uintptr_t)ex->scratch_ptr);
        int32_t* sorted_pair_ids = reinterpret_cast<int32_t*>(ws);
        int32_t* tile_expert_ids = reinterpret_cast<int32_t*>(ws + pairs16);
        cudaStream_t st = (cudaStream_t)ex->stream;
        moe_align_block_size_kernel<16><<<1, 256, 0, st>>>(
            topk_ids, sorted_pair_ids, tile_expert_ids, total_pairs, num_experts, max_tiles16);
        dim3 grid((unsigned)((n_interm + 31) / 32), (unsigned)max_tiles16);
        moe_w4a16_grouped_gate_up_silu_mma_f16_kernel<false, false, BITS><<<grid, 128, 0, st>>>(
            (const __half*)x, gate_up_packed, (const __half*)gate_up_scales, nullptr,
            sorted_pair_ids, tile_expert_ids, (__half*)interm_out,
            top_k, n_interm, k_hidden, group_size);
        return (int)cudaGetLastError();
    }
    dim3 grid((unsigned)((n_interm + 3) / 4), (unsigned)(num_tokens * top_k));
    moe_w4a16_gate_up_silu_f16_kernel<false, false, BITS><<<grid, 128, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)x, gate_up_packed, (const __half*)gate_up_scales, nullptr, topk_ids,
        (__half*)interm_out, num_tokens, top_k, num_experts, n_interm, k_hidden, group_size);
    return (int)cudaGetLastError();
}

template <int BITS>
static int moe_wna16_down_accum_f16_impl(
    const warp34_exec* ex,
    const void* interm_in,
    const uint32_t* down_packed,
    const void* down_scales,
    const int32_t* topk_ids,
    const float* topk_weights,
    const void* shared_expert_out,
    const void* shared_expert_gate_logits,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int k_hidden,
    int n_interm,
    int group_size,
    uint32_t u2_add_bits = 0xdc08dc08u) {
    constexpr int kPackFactor = 32 / BITS;
    if (ex == nullptr || interm_in == nullptr || down_packed == nullptr || down_scales == nullptr ||
        topk_ids == nullptr || topk_weights == nullptr || out == nullptr || num_tokens < 0 ||
        top_k <= 0 || num_experts <= 0 || k_hidden <= 0 || n_interm <= 0 ||
        (n_interm % kPackFactor) != 0 || group_size <= 0 || (group_size % kPackFactor) != 0 ||
        (((uintptr_t)interm_in) & 15u) != 0u || (((uintptr_t)down_packed) & 3u) != 0u) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens == 0) return 0;
    const int num_chunks = plan_grouped_mma_chunks(
        ex, num_tokens, top_k, num_experts, n_interm, k_hidden, group_size);
    if (num_chunks > 0) {
        uint8_t* ws = reinterpret_cast<uint8_t*>((uintptr_t)ex->scratch_ptr);
        cudaStream_t st = (cudaStream_t)ex->stream;
        const int base_m = num_tokens / num_chunks;
        const int rem_m = num_tokens % num_chunks;
        int tok_off = 0;
        for (int c = 0; c < num_chunks; ++c) {
            const int chunk_m = base_m + ((c < rem_m) ? 1 : 0);
            int max_tiles16 = 0;
            size_t pairs16 = 0, tiles16 = 0;
            grouped_mma_stage2_scratch_bytes(
                chunk_m, top_k, num_experts, k_hidden, &max_tiles16, &pairs16, &tiles16);
            int32_t* sorted_pair_ids = reinterpret_cast<int32_t*>(ws);
            int32_t* tile_expert_ids = reinterpret_cast<int32_t*>(ws + pairs16);
            __half* stage2_pair_out = reinterpret_cast<__half*>(ws + pairs16 + tiles16);
            const int chunk_pairs = chunk_m * top_k;
            const int32_t* ids_chunk = topk_ids + (size_t)tok_off * top_k;
            const float* tw_chunk = topk_weights + (size_t)tok_off * top_k;
            const __half* interm_chunk =
                (const __half*)interm_in + (size_t)tok_off * top_k * n_interm;
            const __half* sh_out_chunk = (shared_expert_out != nullptr)
                ? ((const __half*)shared_expert_out + (size_t)tok_off * k_hidden)
                : nullptr;
            const __half* sh_gate_chunk = (shared_expert_gate_logits != nullptr)
                ? ((const __half*)shared_expert_gate_logits + tok_off)
                : nullptr;
            __half* out_chunk = (__half*)out + (size_t)tok_off * k_hidden;

            moe_align_block_size_kernel<16><<<1, 256, 0, st>>>(
                ids_chunk, sorted_pair_ids, tile_expert_ids, chunk_pairs, num_experts, max_tiles16);
            dim3 g_down((unsigned)((k_hidden + 63) / 64), (unsigned)max_tiles16);
            moe_w4a16_grouped_down_mma_f16_kernel<false, BITS><<<g_down, 128, 0, st>>>(
                interm_chunk, down_packed, (const __half*)down_scales, nullptr,
                sorted_pair_ids, tile_expert_ids, tw_chunk, stage2_pair_out,
                k_hidden, n_interm, group_size, u2_add_bits);
            dim3 g_red((unsigned)((k_hidden + 511) / 512), (unsigned)chunk_m);
            moe_down_topk_reduce_f16_kernel<<<g_red, 128, 0, st>>>(
                stage2_pair_out, ids_chunk, sh_out_chunk, sh_gate_chunk, out_chunk,
                chunk_m, top_k, num_experts, k_hidden);
            tok_off += chunk_m;
        }
        return (int)cudaGetLastError();
    }
    constexpr uintptr_t kDownAlign = (BITS == 2) ? 7u : 15u;
    const bool subwarp_vec = (((group_size >> 3) & 3) == 0) &&
                             ((((uintptr_t)down_packed) & kDownAlign) == 0u) &&
                             ((((uintptr_t)interm_in) & 15u) == 0u);
    auto grid_for_cols = [&](int cols_per_cta) {
        return dim3((unsigned)((k_hidden + cols_per_cta - 1) / cols_per_cta), (unsigned)num_tokens);
    };
    if (n_interm == kMoeInterm256 && top_k == kMoeTopK8) {
        const dim3 grid = grid_for_cols(subwarp_vec ? 16 : 4);
        moe_w4a16_down_accum_f16_kernel<false, kWordsPerRow256, kMoeTopK8, BITS>
            <<<grid, 128, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)interm_in, down_packed, (const __half*)down_scales, nullptr, topk_ids, topk_weights,
                (const __half*)shared_expert_out, (const __half*)shared_expert_gate_logits, (__half*)out,
                num_tokens, top_k, num_experts, k_hidden, n_interm, group_size, subwarp_vec, u2_add_bits);
    } else if (n_interm == kMoeInterm512 && top_k == kMoeTopK8) {
        const dim3 grid = grid_for_cols(subwarp_vec ? 8 : 4);
        moe_w4a16_down_accum_f16_kernel<false, kWordsPerRow512, kMoeTopK8, BITS>
            <<<grid, 128, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)interm_in, down_packed, (const __half*)down_scales, nullptr, topk_ids, topk_weights,
                (const __half*)shared_expert_out, (const __half*)shared_expert_gate_logits, (__half*)out,
                num_tokens, top_k, num_experts, k_hidden, n_interm, group_size, subwarp_vec, u2_add_bits);
    } else if (n_interm == kMoeInterm256 && top_k == kMoeTopK10) {
        const dim3 grid = grid_for_cols(subwarp_vec ? 16 : 4);
        moe_w4a16_down_accum_f16_kernel<false, kWordsPerRow256, kMoeTopK10, BITS>
            <<<grid, 128, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)interm_in, down_packed, (const __half*)down_scales, nullptr, topk_ids, topk_weights,
                (const __half*)shared_expert_out, (const __half*)shared_expert_gate_logits, (__half*)out,
                num_tokens, top_k, num_experts, k_hidden, n_interm, group_size, subwarp_vec, u2_add_bits);
    } else if (n_interm == kMoeInterm512 && top_k == kMoeTopK10) {
        const dim3 grid = grid_for_cols(subwarp_vec ? 8 : 4);
        moe_w4a16_down_accum_f16_kernel<false, kWordsPerRow512, kMoeTopK10, BITS>
            <<<grid, 128, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)interm_in, down_packed, (const __half*)down_scales, nullptr, topk_ids, topk_weights,
                (const __half*)shared_expert_out, (const __half*)shared_expert_gate_logits, (__half*)out,
                num_tokens, top_k, num_experts, k_hidden, n_interm, group_size, subwarp_vec, u2_add_bits);
    } else if (n_interm == kMoeInterm640 && top_k == kMoeTopK10) {
        const dim3 grid = grid_for_cols(subwarp_vec ? 8 : 4);
        moe_w4a16_down_accum_f16_kernel<false, kWordsPerRow640, kMoeTopK10, BITS>
            <<<grid, 128, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)interm_in, down_packed, (const __half*)down_scales, nullptr, topk_ids, topk_weights,
                (const __half*)shared_expert_out, (const __half*)shared_expert_gate_logits, (__half*)out,
                num_tokens, top_k, num_experts, k_hidden, n_interm, group_size, subwarp_vec, u2_add_bits);
    } else {
        const dim3 grid = grid_for_cols(4);
        moe_w4a16_down_accum_f16_kernel<false, 0, 0, BITS><<<grid, 128, 0, (cudaStream_t)ex->stream>>>(
            (const __half*)interm_in, down_packed, (const __half*)down_scales, nullptr, topk_ids, topk_weights,
            (const __half*)shared_expert_out, (const __half*)shared_expert_gate_logits, (__half*)out,
            num_tokens, top_k, num_experts, k_hidden, n_interm, group_size, false, u2_add_bits);
    }
    return (int)cudaGetLastError();
}

template <int BITS>
static int moe_wna16_mlp_ex_f16_impl(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const uint32_t* down_packed,
    const void* down_scales,
    const int32_t* topk_ids,
    const float* topk_weights,
    const void* shared_expert_out,
    const void* shared_expert_gate_logits,
    void* interm_buf,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size,
    int down_hadamard_block_size,
    uint32_t u2_add_bits = 0xdc08dc08u) {
    constexpr int kPackFactor = 32 / BITS;
    if (ex == nullptr || x == nullptr || gate_up_packed == nullptr || gate_up_scales == nullptr ||
        down_packed == nullptr || down_scales == nullptr || topk_ids == nullptr ||
        topk_weights == nullptr || interm_buf == nullptr || out == nullptr || num_tokens < 0 ||
        top_k <= 0 || num_experts <= 0 || n_interm <= 0 || k_hidden <= 0 ||
        (k_hidden % kPackFactor) != 0 || (n_interm % kPackFactor) != 0 || group_size <= 0 ||
        (group_size % kPackFactor) != 0 ||
        (down_hadamard_block_size != 0 && down_hadamard_block_size != 16 &&
         down_hadamard_block_size != 64 && down_hadamard_block_size != 128 &&
         down_hadamard_block_size != 512) ||
        (down_hadamard_block_size > 0 && (n_interm % down_hadamard_block_size) != 0)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens == 0) return 0;

    const int regime = warp34_moe_w4a16_select_regime(
        ex, num_tokens, top_k, num_experts, n_interm, k_hidden, group_size);
    const bool fuse_down_h64 = false;

    if (regime == 1) {
        const int np = num_tokens * top_k;
        const int nt = compute_moe_max_tiles<4>(np, num_experts);
        const size_t pb = nt * 4 * sizeof(int32_t), eb = (nt * sizeof(int32_t) + 15) & ~size_t(15);
        auto pairs = reinterpret_cast<int32_t *>((uintptr_t)ex->scratch_ptr);
        auto experts = reinterpret_cast<int32_t *>((char *)pairs + pb);
        auto down = reinterpret_cast<__half *>((char *)experts + eb);
        cudaStream_t st = (cudaStream_t)ex->stream;
        const int lpr_gu = sparse_vec4_lpr(k_hidden);
        const int base_rows_gu = 4 * 4 * (32 / lpr_gu);
        const int cta_rows_gu = (fuse_down_h64 && base_rows_gu < 64) ? 64 : base_rows_gu;
        const int lpr_dn = sparse_vec4_lpr(n_interm);
        const int cta_rows_dn = 4 * 4 * (32 / lpr_dn);
        moe_align_block_size_kernel<4>
            <<<1, 256, 0, st>>>(topk_ids, pairs, experts, np, num_experts, nt);
        const dim3 g_gu((n_interm + cta_rows_gu - 1) / cta_rows_gu, nt);
        const dim3 g_dn((k_hidden + cta_rows_dn - 1) / cta_rows_dn, nt);
        if (fuse_down_h64) {
            if (group_size == 64) {
                moe_sparse_vec4_kernel<true, 64, true, BITS><<<g_gu, 128, 0, st>>>(
                    (const __half *)x, gate_up_packed, (const __half *)gate_up_scales, pairs,
                    experts, topk_weights, (__half *)interm_buf, down, top_k, n_interm, k_hidden,
                    nullptr, u2_add_bits);
            } else {
                moe_sparse_vec4_kernel<true, 128, true, BITS><<<g_gu, 128, 0, st>>>(
                    (const __half *)x, gate_up_packed, (const __half *)gate_up_scales, pairs,
                    experts, topk_weights, (__half *)interm_buf, down, top_k, n_interm, k_hidden,
                    nullptr, u2_add_bits);
            }
        } else {
            if (group_size == 64) {
                moe_sparse_vec4_kernel<true, 64, false, BITS><<<g_gu, 128, 0, st>>>(
                    (const __half *)x, gate_up_packed, (const __half *)gate_up_scales, pairs,
                    experts, topk_weights, (__half *)interm_buf, down, top_k, n_interm, k_hidden,
                    nullptr, u2_add_bits);
            } else {
                moe_sparse_vec4_kernel<true, 128, false, BITS><<<g_gu, 128, 0, st>>>(
                    (const __half *)x, gate_up_packed, (const __half *)gate_up_scales, pairs,
                    experts, topk_weights, (__half *)interm_buf, down, top_k, n_interm, k_hidden,
                    nullptr, u2_add_bits);
            }
            if (down_hadamard_block_size > 0) {
                const int rc = warp34_block_hadamard_inplace_f16(
                    ex, interm_buf, np, n_interm, down_hadamard_block_size);
                if (rc != 0) return rc;
            }
        }
        if (group_size == 64) {
            moe_sparse_vec4_kernel<false, 64, false, BITS><<<g_dn, 128, 0, st>>>(
                (const __half *)interm_buf, down_packed, (const __half *)down_scales, pairs,
                experts, topk_weights, (__half *)interm_buf, down, top_k, k_hidden, n_interm,
                nullptr, u2_add_bits);
        } else {
            moe_sparse_vec4_kernel<false, 128, false, BITS><<<g_dn, 128, 0, st>>>(
                (const __half *)interm_buf, down_packed, (const __half *)down_scales, pairs,
                experts, topk_weights, (__half *)interm_buf, down, top_k, k_hidden, n_interm,
                nullptr, u2_add_bits);
        }
        moe_down_topk_reduce_f16_kernel<<<dim3((k_hidden + 511) / 512, num_tokens),
                                          128, 0, st>>>(
            down, topk_ids, (const __half *)shared_expert_out,
            (const __half *)shared_expert_gate_logits, (__half *)out, num_tokens, top_k,
            num_experts, k_hidden);
        return (int)cudaGetLastError();
    }

    if (regime == 2) {
        const int np = num_tokens * top_k;
        const int nt = compute_moe_max_tiles<8>(np, num_experts);
        const size_t pb = nt * 8 * sizeof(int32_t), eb = (nt * sizeof(int32_t) + 15) & ~size_t(15);
        auto pairs = reinterpret_cast<int32_t *>((uintptr_t)ex->scratch_ptr);
        auto experts = reinterpret_cast<int32_t *>((char *)pairs + pb);
        auto down = reinterpret_cast<__half *>((char *)experts + eb);
        cudaStream_t st = (cudaStream_t)ex->stream;
        moe_align_block_size_kernel<8>
            <<<1, 256, 0, st>>>(topk_ids, pairs, experts, np, num_experts, nt);
        if (fuse_down_h64) {
            if (group_size == 64) {
                moe_sparse_mma_kernel<true, 64, true, BITS><<<dim3(n_interm / 64, nt), 128, 0, st>>>(
                    (const __half *)x, gate_up_packed, (const __half *)gate_up_scales, pairs, experts,
                    topk_weights, (__half *)interm_buf, down, top_k, n_interm, k_hidden, u2_add_bits);
            } else {
                moe_sparse_mma_kernel<true, 128, true, BITS><<<dim3(n_interm / 64, nt), 128, 0, st>>>(
                    (const __half *)x, gate_up_packed, (const __half *)gate_up_scales, pairs, experts,
                    topk_weights, (__half *)interm_buf, down, top_k, n_interm, k_hidden, u2_add_bits);
            }
        } else {
            if (group_size == 64) {
                moe_sparse_mma_kernel<true, 64, false, BITS><<<dim3(n_interm / 16, nt), 128, 0, st>>>(
                    (const __half *)x, gate_up_packed, (const __half *)gate_up_scales, pairs, experts,
                    topk_weights, (__half *)interm_buf, down, top_k, n_interm, k_hidden, u2_add_bits);
            } else {
                moe_sparse_mma_kernel<true, 128, false, BITS><<<dim3(n_interm / 16, nt), 128, 0, st>>>(
                    (const __half *)x, gate_up_packed, (const __half *)gate_up_scales, pairs, experts,
                    topk_weights, (__half *)interm_buf, down, top_k, n_interm, k_hidden, u2_add_bits);
            }
            if (down_hadamard_block_size > 0) {
                const int rc = warp34_block_hadamard_inplace_f16(
                    ex, interm_buf, np, n_interm, down_hadamard_block_size);
                if (rc != 0) return rc;
            }
        }
        if (group_size == 64) {
            moe_sparse_mma_kernel<false, 64, false, BITS><<<dim3(k_hidden / 32, nt), 128, 0, st>>>(
                (const __half *)interm_buf, down_packed, (const __half *)down_scales, pairs,
                experts, topk_weights, (__half *)interm_buf, down, top_k, k_hidden, n_interm, u2_add_bits);
        } else {
            moe_sparse_mma_kernel<false, 128, false, BITS><<<dim3(k_hidden / 32, nt), 128, 0, st>>>(
                (const __half *)interm_buf, down_packed, (const __half *)down_scales, pairs,
                experts, topk_weights, (__half *)interm_buf, down, top_k, k_hidden, n_interm, u2_add_bits);
        }
        moe_down_topk_reduce_f16_kernel<<<dim3((k_hidden + 511) / 512, num_tokens),
                                          128, 0, st>>>(
            down, topk_ids, (const __half *)shared_expert_out,
            (const __half *)shared_expert_gate_logits, (__half *)out, num_tokens, top_k,
            num_experts, k_hidden);
        return (int)cudaGetLastError();
    }

    if (regime == 3) {
        if (num_experts <= 1024 && (n_interm % 128) == 0 && (k_hidden % 128) == 0 &&
            (n_interm % group_size) == 0 && (k_hidden % group_size) == 0 &&
            (group_size == 128 || group_size == 64) &&
            ex->scratch_ptr && !(ex->scratch_ptr & 15u)) {
            warp34_device_props dev_props{};
            const bool arch_wants_s8_prefill =
                (warp34_get_current_device_props(&dev_props) == 0) &&
                (dev_props.compute_major == 8 && dev_props.compute_minor >= 6);
            const bool use_w4a8_imma = (BITS == 4) && arch_wants_s8_prefill &&
                ((ex->flags & WARP34_EXEC_FLAG_ALLOW_W4A8_PREFILL) != 0u) &&
                (num_tokens >= 128);
            int sparse_chunks = 0;
            for (int cand = 1; cand <= num_tokens; ++cand) {
                const int cm = (num_tokens + cand - 1) / cand;
                const int np = cm * top_k;
                const int nt = use_w4a8_imma ? compute_moe_max_tiles<16>(np, num_experts)
                                             : compute_moe_max_tiles<8>(np, num_experts);
                const size_t pb = (size_t)nt * (use_w4a8_imma ? 16 : 8) * sizeof(int32_t);
                const size_t eb = ((size_t)nt * sizeof(int32_t) + 15) & ~size_t(15);
                const size_t down_b = (((size_t)np * k_hidden * sizeof(__half)) + 15) & ~size_t(15);
                const size_t q8_elems = ((size_t)cm * k_hidden > (size_t)np * n_interm)
                                            ? ((size_t)cm * k_hidden)
                                            : ((size_t)np * n_interm);
                const size_t q8_b = use_w4a8_imma ? ((q8_elems + 15) & ~size_t(15)) : 0;
                const size_t sc_b = use_w4a8_imma
                                        ? (((size_t)np * sizeof(float) + 15) & ~size_t(15))
                                        : 0;
                const size_t need = pb + eb + down_b + q8_b + sc_b;
                if (need <= ex->scratch_size) {
                    sparse_chunks = cand;
                    break;
                }
            }
            if (sparse_chunks > 0) {
                cudaStream_t st = (cudaStream_t)ex->stream;
                const int base_m = num_tokens / sparse_chunks;
                const int rem_m = num_tokens % sparse_chunks;
                int tok_off = 0;
                for (int c = 0; c < sparse_chunks; ++c) {
                    const int cm = base_m + ((c < rem_m) ? 1 : 0);
                    const int np = cm * top_k;
                    const int nt = use_w4a8_imma ? compute_moe_max_tiles<16>(np, num_experts)
                                                 : compute_moe_max_tiles<8>(np, num_experts);
                    const size_t pb = (size_t)nt * (use_w4a8_imma ? 16 : 8) * sizeof(int32_t);
                    const size_t eb = ((size_t)nt * sizeof(int32_t) + 15) & ~size_t(15);
                    const size_t down_b = (((size_t)np * k_hidden * sizeof(__half)) + 15) & ~size_t(15);
                    const size_t q8_elems = ((size_t)cm * k_hidden > (size_t)np * n_interm)
                                                ? ((size_t)cm * k_hidden)
                                                : ((size_t)np * n_interm);
                    const size_t q8_b = (q8_elems + 15) & ~size_t(15);
                    auto pairs = reinterpret_cast<int32_t *>((uintptr_t)ex->scratch_ptr);
                    auto experts = reinterpret_cast<int32_t *>((char *)pairs + pb);
                    auto down = reinterpret_cast<__half *>((char *)experts + eb);
                    const __half *x_c = (const __half *)x + (size_t)tok_off * k_hidden;
                    const int32_t *ids_c = topk_ids + (size_t)tok_off * top_k;
                    const float *tw_c = topk_weights + (size_t)tok_off * top_k;
                    __half *interm_c = (__half *)interm_buf + (size_t)tok_off * top_k * n_interm;
                    const __half *sh_out_c = (shared_expert_out != nullptr)
                        ? ((const __half *)shared_expert_out + (size_t)tok_off * k_hidden)
                        : nullptr;
                    const __half *sh_gate_c = (shared_expert_gate_logits != nullptr)
                        ? ((const __half *)shared_expert_gate_logits + tok_off)
                        : nullptr;
                    __half *out_c = (__half *)out + (size_t)tok_off * k_hidden;

                    if (use_w4a8_imma) {
                        auto q8_buf = reinterpret_cast<int8_t *>((char *)down + down_b);
                        auto sc_buf = reinterpret_cast<float *>((char *)q8_buf + q8_b);
                        moe_align_block_size_kernel<16>
                            <<<1, 256, 0, st>>>(ids_c, pairs, experts, np, num_experts, nt);
                        int qrc = warp34_per_token_quant_i8(ex, x_c, q8_buf, sc_buf, cm, k_hidden);
                        if (qrc != 0) return qrc;
                        if (group_size == 64) {
                            moe_sparse_imma_kernel<true, 64><<<dim3(n_interm / 16, nt), 128, 0, st>>>(
                                q8_buf, sc_buf, gate_up_packed, (const __half *)gate_up_scales,
                                pairs, experts, tw_c, interm_c, down, top_k, n_interm, k_hidden);
                        } else {
                            moe_sparse_imma_kernel<true, 128><<<dim3(n_interm / 16, nt), 128, 0, st>>>(
                                q8_buf, sc_buf, gate_up_packed, (const __half *)gate_up_scales,
                                pairs, experts, tw_c, interm_c, down, top_k, n_interm, k_hidden);
                        }
                        if (down_hadamard_block_size > 0) {
                            const int rc = warp34_block_hadamard_inplace_f16(
                                ex, interm_c, np, n_interm, down_hadamard_block_size);
                            if (rc != 0) return rc;
                        }
                        qrc = warp34_per_token_quant_i8(ex, interm_c, q8_buf, sc_buf, np, n_interm);
                        if (qrc != 0) return qrc;
                        if (group_size == 64) {
                            moe_sparse_imma_kernel<false, 64><<<dim3(k_hidden / 32, nt), 128, 0, st>>>(
                                q8_buf, sc_buf, down_packed, (const __half *)down_scales,
                                pairs, experts, tw_c, interm_c, down, top_k, k_hidden, n_interm);
                        } else {
                            moe_sparse_imma_kernel<false, 128><<<dim3(k_hidden / 32, nt), 128, 0, st>>>(
                                q8_buf, sc_buf, down_packed, (const __half *)down_scales,
                                pairs, experts, tw_c, interm_c, down, top_k, k_hidden, n_interm);
                        }
                    } else {
                        moe_align_block_size_kernel<8>
                            <<<1, 256, 0, st>>>(ids_c, pairs, experts, np, num_experts, nt);
                        if (fuse_down_h64) {
                            if (group_size == 64) {
                                moe_sparse_mma_kernel<true, 64, true, BITS><<<dim3(n_interm / 64, nt), 128, 0, st>>>(
                                    x_c, gate_up_packed, (const __half *)gate_up_scales, pairs, experts,
                                    tw_c, interm_c, down, top_k, n_interm, k_hidden, u2_add_bits);
                            } else {
                                moe_sparse_mma_kernel<true, 128, true, BITS><<<dim3(n_interm / 64, nt), 128, 0, st>>>(
                                    x_c, gate_up_packed, (const __half *)gate_up_scales, pairs, experts,
                                    tw_c, interm_c, down, top_k, n_interm, k_hidden, u2_add_bits);
                            }
                        } else {
                            if (group_size == 64) {
                                moe_sparse_mma_kernel<true, 64, false, BITS><<<dim3(n_interm / 16, nt), 128, 0, st>>>(
                                    x_c, gate_up_packed, (const __half *)gate_up_scales, pairs, experts,
                                    tw_c, interm_c, down, top_k, n_interm, k_hidden, u2_add_bits);
                            } else {
                                moe_sparse_mma_kernel<true, 128, false, BITS><<<dim3(n_interm / 16, nt), 128, 0, st>>>(
                                    x_c, gate_up_packed, (const __half *)gate_up_scales, pairs, experts,
                                    tw_c, interm_c, down, top_k, n_interm, k_hidden, u2_add_bits);
                            }
                            if (down_hadamard_block_size > 0) {
                                const int rc = warp34_block_hadamard_inplace_f16(
                                    ex, interm_c, np, n_interm, down_hadamard_block_size);
                                if (rc != 0) return rc;
                            }
                        }
                        if (group_size == 64) {
                            moe_sparse_mma_kernel<false, 64, false, BITS><<<dim3(k_hidden / 32, nt), 128, 0, st>>>(
                                interm_c, down_packed, (const __half *)down_scales, pairs, experts,
                                tw_c, interm_c, down, top_k, k_hidden, n_interm, u2_add_bits);
                        } else {
                            moe_sparse_mma_kernel<false, 128, false, BITS><<<dim3(k_hidden / 32, nt), 128, 0, st>>>(
                                interm_c, down_packed, (const __half *)down_scales, pairs, experts,
                                tw_c, interm_c, down, top_k, k_hidden, n_interm, u2_add_bits);
                        }
                    }
                    moe_down_topk_reduce_f16_kernel
                        <<<dim3((k_hidden + 511) / 512, cm), 128, 0, st>>>(
                            down, ids_c, sh_out_c, sh_gate_c, out_c, cm, top_k, num_experts,
                            k_hidden);
                    tok_off += cm;
                }
                return (int)cudaGetLastError();
            }
        }
        const int num_chunks = plan_grouped_mma_chunks(
            ex, num_tokens, top_k, num_experts, n_interm, k_hidden, group_size);
        uint8_t* ws = reinterpret_cast<uint8_t*>((uintptr_t)ex->scratch_ptr);
        cudaStream_t st = (cudaStream_t)ex->stream;
        const int base_m = num_tokens / num_chunks;
        const int rem_m = num_tokens % num_chunks;
        int tok_off = 0;
        for (int c = 0; c < num_chunks; ++c) {
            const int chunk_m = base_m + ((c < rem_m) ? 1 : 0);
            int max_tiles16 = 0;
            size_t pairs16 = 0, tiles16 = 0;
            grouped_mma_stage2_scratch_bytes(
                chunk_m, top_k, num_experts, k_hidden, &max_tiles16, &pairs16, &tiles16);
            int32_t* sorted_pair_ids = reinterpret_cast<int32_t*>(ws);
            int32_t* tile_expert_ids = reinterpret_cast<int32_t*>(ws + pairs16);
            __half* stage2_pair_out = reinterpret_cast<__half*>(ws + pairs16 + tiles16);
            const int chunk_pairs = chunk_m * top_k;
            const __half* x_chunk = (const __half*)x + (size_t)tok_off * k_hidden;
            const int32_t* ids_chunk = topk_ids + (size_t)tok_off * top_k;
            const float* tw_chunk = topk_weights + (size_t)tok_off * top_k;
            __half* interm_chunk = (__half*)interm_buf + (size_t)tok_off * top_k * n_interm;
            const __half* sh_out_chunk = (shared_expert_out != nullptr)
                ? ((const __half*)shared_expert_out + (size_t)tok_off * k_hidden)
                : nullptr;
            const __half* sh_gate_chunk = (shared_expert_gate_logits != nullptr)
                ? ((const __half*)shared_expert_gate_logits + tok_off)
                : nullptr;
            __half* out_chunk = (__half*)out + (size_t)tok_off * k_hidden;

            moe_align_block_size_kernel<16><<<1, 256, 0, st>>>(
                ids_chunk, sorted_pair_ids, tile_expert_ids, chunk_pairs, num_experts, max_tiles16);
            if (fuse_down_h64) {
                dim3 g_gu((unsigned)((n_interm + 63) / 64), (unsigned)max_tiles16);
                moe_w4a16_grouped_gate_up_silu_mma_f16_kernel<false, true, BITS><<<g_gu, 128, 0, st>>>(
                    x_chunk, gate_up_packed, (const __half*)gate_up_scales, nullptr,
                    sorted_pair_ids, tile_expert_ids, interm_chunk,
                    top_k, n_interm, k_hidden, group_size, u2_add_bits);
            } else {
                dim3 g_gu((unsigned)((n_interm + 31) / 32), (unsigned)max_tiles16);
                moe_w4a16_grouped_gate_up_silu_mma_f16_kernel<false, false, BITS><<<g_gu, 128, 0, st>>>(
                    x_chunk, gate_up_packed, (const __half*)gate_up_scales, nullptr,
                    sorted_pair_ids, tile_expert_ids, interm_chunk,
                    top_k, n_interm, k_hidden, group_size, u2_add_bits);
                if (down_hadamard_block_size > 0) {
                    const int rc = warp34_block_hadamard_inplace_f16(
                        ex, interm_chunk, chunk_pairs, n_interm, down_hadamard_block_size);
                    if (rc != 0) return rc;
                }
            }
            dim3 g_down((unsigned)((k_hidden + 63) / 64), (unsigned)max_tiles16);
            moe_w4a16_grouped_down_mma_f16_kernel<false, BITS><<<g_down, 128, 0, st>>>(
                interm_chunk, down_packed, (const __half*)down_scales, nullptr,
                sorted_pair_ids, tile_expert_ids, tw_chunk, stage2_pair_out,
                k_hidden, n_interm, group_size, u2_add_bits);
            dim3 g_red((unsigned)((k_hidden + 511) / 512), (unsigned)chunk_m);
            moe_down_topk_reduce_f16_kernel<<<g_red, 128, 0, st>>>(
                stage2_pair_out, ids_chunk, sh_out_chunk, sh_gate_chunk, out_chunk,
                chunk_m, top_k, num_experts, k_hidden);
            tok_off += chunk_m;
        }
        return (int)cudaGetLastError();
    }

    cudaStream_t st = (cudaStream_t)ex->stream;
    if (fuse_down_h64) {
        dim3 g1((unsigned)(n_interm / 64), (unsigned)(num_tokens * top_k));
        moe_w4a16_gate_up_silu_f16_kernel<false, true, BITS><<<g1, 128, 0, st>>>(
            (const __half*)x, gate_up_packed, (const __half*)gate_up_scales, nullptr, topk_ids,
            (__half*)interm_buf, num_tokens, top_k, num_experts, n_interm, k_hidden, group_size,
            u2_add_bits);
    } else {
        dim3 g1((unsigned)((n_interm + 3) / 4), (unsigned)(num_tokens * top_k));
        moe_w4a16_gate_up_silu_f16_kernel<false, false, BITS><<<g1, 128, 0, st>>>(
            (const __half*)x, gate_up_packed, (const __half*)gate_up_scales, nullptr, topk_ids,
            (__half*)interm_buf, num_tokens, top_k, num_experts, n_interm, k_hidden, group_size,
            u2_add_bits);
        if (down_hadamard_block_size > 0) {
            const int rc = warp34_block_hadamard_inplace_f16(
                ex, interm_buf, num_tokens * top_k, n_interm, down_hadamard_block_size);
            if (rc != 0) return rc;
        }
    }
    return moe_wna16_down_accum_f16_impl<BITS>(
        ex, interm_buf, down_packed, down_scales, topk_ids, topk_weights,
        shared_expert_out, shared_expert_gate_logits, out,
        num_tokens, top_k, num_experts, k_hidden, n_interm, group_size, u2_add_bits);
}

} // namespace warp34_moe

extern "C" int warp34_moe_w4a16_gate_up_silu_f16(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const int32_t* topk_ids,
    void* interm_out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size) {
    return warp34_moe::moe_wna16_gate_up_silu_f16_impl<4>(
        ex, x, gate_up_packed, gate_up_scales, topk_ids, interm_out,
        num_tokens, top_k, num_experts, n_interm, k_hidden, group_size);
}

extern "C" int warp34_moe_w2a16_gate_up_silu_f16(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const int32_t* topk_ids,
    void* interm_out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size) {
    return warp34_moe::moe_wna16_gate_up_silu_f16_impl<2>(
        ex, x, gate_up_packed, gate_up_scales, topk_ids, interm_out,
        num_tokens, top_k, num_experts, n_interm, k_hidden, group_size);
}

extern "C" int warp34_moe_w4a16_down_accum_f16(
    const warp34_exec* ex,
    const void* interm_in,
    const uint32_t* down_packed,
    const void* down_scales,
    const int32_t* topk_ids,
    const float* topk_weights,
    const void* shared_expert_out,
    const void* shared_expert_gate_logits,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int k_hidden,
    int n_interm,
    int group_size) {
    return warp34_moe::moe_wna16_down_accum_f16_impl<4>(
        ex, interm_in, down_packed, down_scales, topk_ids, topk_weights,
        shared_expert_out, shared_expert_gate_logits, out,
        num_tokens, top_k, num_experts, k_hidden, n_interm, group_size);
}

extern "C" int warp34_moe_w2a16_down_accum_f16(
    const warp34_exec* ex,
    const void* interm_in,
    const uint32_t* down_packed,
    const void* down_scales,
    const int32_t* topk_ids,
    const float* topk_weights,
    const void* shared_expert_out,
    const void* shared_expert_gate_logits,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int k_hidden,
    int n_interm,
    int group_size) {
    return warp34_moe::moe_wna16_down_accum_f16_impl<2>(
        ex, interm_in, down_packed, down_scales, topk_ids, topk_weights,
        shared_expert_out, shared_expert_gate_logits, out,
        num_tokens, top_k, num_experts, k_hidden, n_interm, group_size);
}

extern "C" int warp34_moe_w4a16_select_regime(
    const warp34_exec* ex,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size) {
    if (ex == nullptr || num_tokens <= 0 || top_k <= 0 || num_experts <= 0 ||
        n_interm <= 0 || k_hidden <= 0 || group_size <= 0) {
        return 0;
    }
    constexpr int kVec4MinTokens = 2;
    constexpr int kVec4MaxTokensDefault = 7;
    constexpr int kVec4MaxTokensWideTopK = 8;
    constexpr int kVec4WideTopKGroupSize = 64;
    constexpr int kVec4WideTopKMin = 10;
    const int max_vec4_tokens =
        (group_size == kVec4WideTopKGroupSize && top_k >= kVec4WideTopKMin)
            ? kVec4MaxTokensWideTopK
            : kVec4MaxTokensDefault;
    if (num_tokens >= kVec4MinTokens && num_tokens <= max_vec4_tokens &&
        num_tokens * top_k <= num_experts &&
        num_experts <= 1024 && n_interm % 64 == 0 && k_hidden % 64 == 0 &&
        n_interm % group_size == 0 && k_hidden % group_size == 0 &&
        (group_size == 128 || group_size == 64)) {
        const int np = num_tokens * top_k;
        const int nt = warp34_moe::compute_moe_max_tiles<4>(np, num_experts);
        const size_t pb = nt * 4 * sizeof(int32_t), eb = (nt * sizeof(int32_t) + 15) & ~size_t(15);
        if (ex->scratch_ptr && !(ex->scratch_ptr & 15u) &&
            ex->scratch_size >= pb + eb + (size_t)np * k_hidden * sizeof(__half)) {
            return 1;
        }
    }
    if (num_tokens >= 8 && num_tokens <= 128 && num_tokens * top_k <= 4 * num_experts &&
        num_experts <= 1024 && n_interm % 128 == 0 && k_hidden % 128 == 0 &&
        n_interm % group_size == 0 && k_hidden % group_size == 0 &&
        (group_size == 128 || group_size == 64)) {
        const int np = num_tokens * top_k;
        const int nt = warp34_moe::compute_moe_max_tiles<8>(np, num_experts);
        const size_t pb = nt * 8 * sizeof(int32_t), eb = (nt * sizeof(int32_t) + 15) & ~size_t(15);
        if (ex->scratch_ptr && !(ex->scratch_ptr & 15u) &&
            ex->scratch_size >= pb + eb + (size_t)np * k_hidden * sizeof(__half)) {
            return 2;
        }
    }
    if (warp34_moe::plan_grouped_mma_chunks(
            ex, num_tokens, top_k, num_experts, n_interm, k_hidden, group_size) > 0) {
        return 3;
    }
    return 0;
}

template <int BITS>
static int moe_wxa16_pulled_add_f16_impl(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const uint32_t* down_packed,
    const void* down_scales,
    const int32_t* pulled_topk_ids,
    const float* topk_weights,
    const int32_t* active_count,
    void* interm_buf,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size,
    int down_hadamard_block_size,
    uint32_t u2_add_bits = 0xdc08dc08u) {
    using namespace warp34_moe;
    if (ex == nullptr) return (int)cudaErrorInvalidValue;
    if (num_tokens < 0 || top_k <= 0 || num_experts <= 0 || num_experts > 1024 ||
        n_interm <= 0 || k_hidden <= 0 || (k_hidden % 4) != 0 ||
        (group_size != 64 && group_size != 128) ||
        (k_hidden % group_size) != 0 || (n_interm % group_size) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens == 0) return 0;
    if (x == nullptr || gate_up_packed == nullptr || gate_up_scales == nullptr ||
        down_packed == nullptr || down_scales == nullptr || pulled_topk_ids == nullptr ||
        topk_weights == nullptr || interm_buf == nullptr || out == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int np = num_tokens * top_k;
    const int nt = compute_moe_max_tiles<4>(np, num_experts);
    const size_t pb = (size_t)nt * 4u * sizeof(int32_t);
    const size_t eb = ((size_t)nt * sizeof(int32_t) + 15u) & ~size_t(15);
    const size_t down_bytes = (size_t)np * (size_t)k_hidden * sizeof(__half);
    const size_t needed_scratch = pb + eb + down_bytes;
    if (ex->scratch_ptr == 0 || ex->scratch_size < needed_scratch) {
        return (int)cudaErrorInvalidValue;
    }
    auto pairs = reinterpret_cast<int32_t*>((uintptr_t)ex->scratch_ptr);
    auto experts = reinterpret_cast<int32_t*>((char*)pairs + pb);
    auto down = reinterpret_cast<__half*>((char*)experts + eb);
    cudaStream_t st = (cudaStream_t)ex->stream;
    // Keep Stage-1 `APPLY_HAD64 = false` so `moe_sparse_vec4_kernel` uses `cta_rows = 16`
    // (`40` X-blocks instead of `10` for `n_interm = 640`), saturating all SMs even when only
    // 1..4 experts are pulled, then run `moe_pulled_hadamard64_f16_kernel` only on active pairs.
    const int lpr_gu = sparse_vec4_lpr(k_hidden);
    const int cta_rows_gu = 4 * 4 * (32 / lpr_gu);
    const int lpr_dn = sparse_vec4_lpr(n_interm);
    const int cta_rows_dn = 4 * 4 * (32 / lpr_dn);

    moe_align_block_size_kernel<4><<<1, 256, 0, st>>>(
        pulled_topk_ids, pairs, experts, np, num_experts, nt, active_count);
    const dim3 g_gu((n_interm + cta_rows_gu - 1) / cta_rows_gu, nt);
    const dim3 g_dn((k_hidden + cta_rows_dn - 1) / cta_rows_dn, nt);
    if (group_size == 64) {
        moe_sparse_vec4_kernel<true, 64, false, BITS><<<g_gu, 128, 0, st>>>(
            (const __half*)x, gate_up_packed, (const __half*)gate_up_scales, pairs, experts,
            topk_weights, (__half*)interm_buf, down, top_k, n_interm, k_hidden, active_count,
            u2_add_bits);
    } else {
        moe_sparse_vec4_kernel<true, 128, false, BITS><<<g_gu, 128, 0, st>>>(
            (const __half*)x, gate_up_packed, (const __half*)gate_up_scales, pairs, experts,
            topk_weights, (__half*)interm_buf, down, top_k, n_interm, k_hidden, active_count,
            u2_add_bits);
    }
    if (down_hadamard_block_size == 64 && (n_interm % 64) == 0 && ((uintptr_t)interm_buf & 7u) == 0u) {
        const dim3 g_had(((n_interm / 64) + 1) / 2, np);
        moe_pulled_hadamard64_f16_kernel<<<g_had, 32, 0, st>>>(
            (__half*)interm_buf, pulled_topk_ids, active_count, n_interm, num_experts);
    } else if (down_hadamard_block_size > 0) {
        const int rc = warp34_block_hadamard_inplace_f16(
            ex, interm_buf, np, n_interm, down_hadamard_block_size);
        if (rc != 0) return rc;
    }
    if (group_size == 64) {
        moe_sparse_vec4_kernel<false, 64, false, BITS><<<g_dn, 128, 0, st>>>(
            (const __half*)interm_buf, down_packed, (const __half*)down_scales, pairs, experts,
            topk_weights, (__half*)interm_buf, down, top_k, k_hidden, n_interm, active_count,
            u2_add_bits);
    } else {
        moe_sparse_vec4_kernel<false, 128, false, BITS><<<g_dn, 128, 0, st>>>(
            (const __half*)interm_buf, down_packed, (const __half*)down_scales, pairs, experts,
            topk_weights, (__half*)interm_buf, down, top_k, k_hidden, n_interm, active_count,
            u2_add_bits);
    }
    moe_down_topk_reduce_f16_kernel<<<dim3((k_hidden + 511) / 512, num_tokens), 128, 0, st>>>(
        down, pulled_topk_ids, (const __half*)out, nullptr, (__half*)out, num_tokens, top_k,
        num_experts, k_hidden, active_count);
    return (int)cudaGetLastError();
}

extern "C" int warp34_moe_w4a16_pulled_add_f16(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const uint32_t* down_packed,
    const void* down_scales,
    const int32_t* pulled_topk_ids,
    const float* topk_weights,
    const int32_t* active_count,
    void* interm_buf,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size,
    int down_hadamard_block_size) {
    return moe_wxa16_pulled_add_f16_impl<4>(
        ex, x, gate_up_packed, gate_up_scales, down_packed, down_scales, pulled_topk_ids,
        topk_weights, active_count, interm_buf, out, num_tokens, top_k, num_experts, n_interm,
        k_hidden, group_size, down_hadamard_block_size);
}

extern "C" int warp34_moe_w2a16_pulled_add_f16(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const uint32_t* down_packed,
    const void* down_scales,
    const int32_t* pulled_topk_ids,
    const float* topk_weights,
    const int32_t* active_count,
    void* interm_buf,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size,
    int down_hadamard_block_size) {
    return moe_wxa16_pulled_add_f16_impl<2>(
        ex, x, gate_up_packed, gate_up_scales, down_packed, down_scales, pulled_topk_ids,
        topk_weights, active_count, interm_buf, out, num_tokens, top_k, num_experts, n_interm,
        k_hidden, group_size, down_hadamard_block_size, 0xdc08dc08u);
}

extern "C" int warp34_moe_w2a16_sym_pulled_add_f16(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const uint32_t* down_packed,
    const void* down_scales,
    const int32_t* pulled_topk_ids,
    const float* topk_weights,
    const int32_t* active_count,
    void* interm_buf,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size,
    int down_hadamard_block_size) {
    return moe_wxa16_pulled_add_f16_impl<2>(
        ex, x, gate_up_packed, gate_up_scales, down_packed, down_scales, pulled_topk_ids,
        topk_weights, active_count, interm_buf, out, num_tokens, top_k, num_experts, n_interm,
        k_hidden, group_size, down_hadamard_block_size, 0xdc06dc06u);
}

extern "C" int warp34_moe_w4a16_mlp_ex_f16(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const uint32_t* down_packed,
    const void* down_scales,
    const int32_t* topk_ids,
    const float* topk_weights,
    const void* shared_expert_out,
    const void* shared_expert_gate_logits,
    void* interm_buf,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size,
    int down_hadamard_block_size) {
    return warp34_moe::moe_wna16_mlp_ex_f16_impl<4>(
        ex, x, gate_up_packed, gate_up_scales, down_packed, down_scales, topk_ids, topk_weights,
        shared_expert_out, shared_expert_gate_logits, interm_buf, out, num_tokens, top_k,
        num_experts, n_interm, k_hidden, group_size, down_hadamard_block_size);
}

extern "C" int warp34_moe_w4a16_mlp_f16(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const uint32_t* down_packed,
    const void* down_scales,
    const int32_t* topk_ids,
    const float* topk_weights,
    const void* shared_expert_out,
    const void* shared_expert_gate_logits,
    void* interm_buf,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size) {
    return warp34_moe::moe_wna16_mlp_ex_f16_impl<4>(
        ex, x, gate_up_packed, gate_up_scales, down_packed, down_scales, topk_ids, topk_weights,
        shared_expert_out, shared_expert_gate_logits, interm_buf, out, num_tokens, top_k,
        num_experts, n_interm, k_hidden, group_size, 0);
}

extern "C" int warp34_moe_w2a16_mlp_ex_f16(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const uint32_t* down_packed,
    const void* down_scales,
    const int32_t* topk_ids,
    const float* topk_weights,
    const void* shared_expert_out,
    const void* shared_expert_gate_logits,
    void* interm_buf,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size,
    int down_hadamard_block_size) {
    return warp34_moe::moe_wna16_mlp_ex_f16_impl<2>(
        ex, x, gate_up_packed, gate_up_scales, down_packed, down_scales, topk_ids, topk_weights,
        shared_expert_out, shared_expert_gate_logits, interm_buf, out, num_tokens, top_k,
        num_experts, n_interm, k_hidden, group_size, down_hadamard_block_size, 0xdc08dc08u);
}

extern "C" int warp34_moe_w2a16_sym_mlp_ex_f16(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const uint32_t* down_packed,
    const void* down_scales,
    const int32_t* topk_ids,
    const float* topk_weights,
    const void* shared_expert_out,
    const void* shared_expert_gate_logits,
    void* interm_buf,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size,
    int down_hadamard_block_size) {
    return warp34_moe::moe_wna16_mlp_ex_f16_impl<2>(
        ex, x, gate_up_packed, gate_up_scales, down_packed, down_scales, topk_ids, topk_weights,
        shared_expert_out, shared_expert_gate_logits, interm_buf, out, num_tokens, top_k,
        num_experts, n_interm, k_hidden, group_size, down_hadamard_block_size, 0xdc06dc06u);
}

extern "C" int warp34_moe_w2a16_mlp_f16(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const uint32_t* down_packed,
    const void* down_scales,
    const int32_t* topk_ids,
    const float* topk_weights,
    const void* shared_expert_out,
    const void* shared_expert_gate_logits,
    void* interm_buf,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size) {
    return warp34_moe::moe_wna16_mlp_ex_f16_impl<2>(
        ex, x, gate_up_packed, gate_up_scales, down_packed, down_scales, topk_ids, topk_weights,
        shared_expert_out, shared_expert_gate_logits, interm_buf, out, num_tokens, top_k,
        num_experts, n_interm, k_hidden, group_size, 0);
}

extern "C" int warp34_moe_w4a16_mlp_zp_ex_f16(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const uint32_t* gate_up_qzeros,
    const uint32_t* down_packed,
    const void* down_scales,
    const uint32_t* down_qzeros,
    const int32_t* topk_ids,
    const float* topk_weights,
    const void* shared_expert_out,
    const void* shared_expert_gate_logits,
    void* interm_buf,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size,
    int down_hadamard_block_size) {
    if (ex == nullptr || x == nullptr || gate_up_packed == nullptr || gate_up_scales == nullptr ||
        gate_up_qzeros == nullptr || down_packed == nullptr || down_scales == nullptr ||
        down_qzeros == nullptr || topk_ids == nullptr || topk_weights == nullptr ||
        interm_buf == nullptr || out == nullptr || num_tokens < 0 || top_k <= 0 ||
        num_experts <= 0 || n_interm <= 0 || k_hidden <= 0 || (k_hidden % 8) != 0 ||
        (n_interm % 8) != 0 || group_size <= 0 || (group_size % 8) != 0 ||
        (k_hidden % group_size) != 0 || (n_interm % group_size) != 0 ||
        (down_hadamard_block_size != 0 && down_hadamard_block_size != 16 &&
         down_hadamard_block_size != 64 && down_hadamard_block_size != 128 &&
         down_hadamard_block_size != 512) ||
        (down_hadamard_block_size > 0 && (n_interm % down_hadamard_block_size) != 0)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens == 0) return 0;

    const int num_chunks = warp34_moe::plan_grouped_mma_chunks(
        ex, num_tokens, top_k, num_experts, n_interm, k_hidden, group_size);
    const bool fuse_down_h64 = false;
    if (num_chunks > 0) {
        uint8_t* ws = reinterpret_cast<uint8_t*>((uintptr_t)ex->scratch_ptr);
        cudaStream_t st = (cudaStream_t)ex->stream;
        const int base_m = num_tokens / num_chunks;
        const int rem_m = num_tokens % num_chunks;
        int tok_off = 0;
        for (int c = 0; c < num_chunks; ++c) {
            const int chunk_m = base_m + ((c < rem_m) ? 1 : 0);
            int max_tiles16 = 0;
            size_t pairs16 = 0, tiles16 = 0;
            warp34_moe::grouped_mma_stage2_scratch_bytes(
                chunk_m, top_k, num_experts, k_hidden, &max_tiles16, &pairs16, &tiles16);
            int32_t* sorted_pair_ids = reinterpret_cast<int32_t*>(ws);
            int32_t* tile_expert_ids = reinterpret_cast<int32_t*>(ws + pairs16);
            __half* stage2_pair_out = reinterpret_cast<__half*>(ws + pairs16 + tiles16);
            const int chunk_pairs = chunk_m * top_k;
            const __half* x_chunk = (const __half*)x + (size_t)tok_off * k_hidden;
            const int32_t* ids_chunk = topk_ids + (size_t)tok_off * top_k;
            const float* tw_chunk = topk_weights + (size_t)tok_off * top_k;
            __half* interm_chunk = (__half*)interm_buf + (size_t)tok_off * top_k * n_interm;
            const __half* sh_out_chunk = (shared_expert_out != nullptr)
                ? ((const __half*)shared_expert_out + (size_t)tok_off * k_hidden)
                : nullptr;
            const __half* sh_gate_chunk = (shared_expert_gate_logits != nullptr)
                ? ((const __half*)shared_expert_gate_logits + tok_off)
                : nullptr;
            __half* out_chunk = (__half*)out + (size_t)tok_off * k_hidden;

            warp34_moe::moe_align_block_size_kernel<16><<<1, 256, 0, st>>>(
                ids_chunk, sorted_pair_ids, tile_expert_ids, chunk_pairs, num_experts, max_tiles16);
            if (fuse_down_h64) {
                dim3 g_gu((unsigned)((n_interm + 63) / 64), (unsigned)max_tiles16);
                warp34_moe::moe_w4a16_grouped_gate_up_silu_mma_f16_kernel<true, true><<<g_gu, 128, 0, st>>>(
                    x_chunk, gate_up_packed, (const __half*)gate_up_scales, gate_up_qzeros,
                    sorted_pair_ids, tile_expert_ids, interm_chunk,
                    top_k, n_interm, k_hidden, group_size);
            } else {
                dim3 g_gu((unsigned)((n_interm + 31) / 32), (unsigned)max_tiles16);
                warp34_moe::moe_w4a16_grouped_gate_up_silu_mma_f16_kernel<true, false><<<g_gu, 128, 0, st>>>(
                    x_chunk, gate_up_packed, (const __half*)gate_up_scales, gate_up_qzeros,
                    sorted_pair_ids, tile_expert_ids, interm_chunk,
                    top_k, n_interm, k_hidden, group_size);
                if (down_hadamard_block_size > 0) {
                    const int rc = warp34_block_hadamard_inplace_f16(
                        ex, interm_chunk, chunk_pairs, n_interm, down_hadamard_block_size);
                    if (rc != 0) return rc;
                }
            }
            dim3 g_down((unsigned)((k_hidden + 63) / 64), (unsigned)max_tiles16);
            warp34_moe::moe_w4a16_grouped_down_mma_f16_kernel<true><<<g_down, 128, 0, st>>>(
                interm_chunk, down_packed, (const __half*)down_scales, down_qzeros,
                sorted_pair_ids, tile_expert_ids, tw_chunk, stage2_pair_out,
                k_hidden, n_interm, group_size);
            dim3 g_red((unsigned)((k_hidden + 511) / 512), (unsigned)chunk_m);
            warp34_moe::moe_down_topk_reduce_f16_kernel<<<g_red, 128, 0, st>>>(
                stage2_pair_out, ids_chunk, sh_out_chunk, sh_gate_chunk, out_chunk,
                chunk_m, top_k, num_experts, k_hidden);
            tok_off += chunk_m;
        }
        return (int)cudaGetLastError();
    }

    cudaStream_t st = (cudaStream_t)ex->stream;
    if (fuse_down_h64) {
        dim3 g1((unsigned)(n_interm / 64), (unsigned)(num_tokens * top_k));
        warp34_moe::moe_w4a16_gate_up_silu_f16_kernel<true, true><<<g1, 128, 0, st>>>(
            (const __half*)x, gate_up_packed, (const __half*)gate_up_scales, gate_up_qzeros, topk_ids,
            (__half*)interm_buf, num_tokens, top_k, num_experts, n_interm, k_hidden, group_size);
    } else {
        dim3 g1((unsigned)((n_interm + 3) / 4), (unsigned)(num_tokens * top_k));
        warp34_moe::moe_w4a16_gate_up_silu_f16_kernel<true, false><<<g1, 128, 0, st>>>(
            (const __half*)x, gate_up_packed, (const __half*)gate_up_scales, gate_up_qzeros, topk_ids,
            (__half*)interm_buf, num_tokens, top_k, num_experts, n_interm, k_hidden, group_size);
        if (down_hadamard_block_size > 0) {
            const int rc = warp34_block_hadamard_inplace_f16(
                ex, interm_buf, num_tokens * top_k, n_interm, down_hadamard_block_size);
            if (rc != 0) return rc;
        }
    }
    dim3 g2((unsigned)((k_hidden + 3) / 4), (unsigned)num_tokens);
    warp34_moe::moe_w4a16_down_accum_f16_kernel<true><<<g2, 128, 0, st>>>(
        (const __half*)interm_buf, down_packed, (const __half*)down_scales, down_qzeros,
        topk_ids, topk_weights, (const __half*)shared_expert_out,
        (const __half*)shared_expert_gate_logits, (__half*)out,
        num_tokens, top_k, num_experts, k_hidden, n_interm, group_size);
    return (int)cudaGetLastError();
}

extern "C" int warp34_moe_w4a16_mlp_zp_f16(
    const warp34_exec* ex,
    const void* x,
    const uint32_t* gate_up_packed,
    const void* gate_up_scales,
    const uint32_t* gate_up_qzeros,
    const uint32_t* down_packed,
    const void* down_scales,
    const uint32_t* down_qzeros,
    const int32_t* topk_ids,
    const float* topk_weights,
    const void* shared_expert_out,
    const void* shared_expert_gate_logits,
    void* interm_buf,
    void* out,
    int num_tokens,
    int top_k,
    int num_experts,
    int n_interm,
    int k_hidden,
    int group_size) {
    return warp34_moe_w4a16_mlp_zp_ex_f16(
        ex, x, gate_up_packed, gate_up_scales, gate_up_qzeros, down_packed, down_scales,
        down_qzeros, topk_ids, topk_weights, shared_expert_out, shared_expert_gate_logits,
        interm_buf, out, num_tokens, top_k, num_experts, n_interm, k_hidden, group_size, 0);
}

