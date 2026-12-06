#pragma once

namespace warp34_moe {

// Coalesced sub-warp uint4 expert-grouped kernel for M = 4..7 (BLOCK_M = 4):
// Eliminates 40x strided-row L1 MSHR pressure at very small M by assigning
// `lanes_per_row = min(32, K / 32)` contiguous uint4 weight loads per row
// (512 contiguous bytes = 4 full 128B cache lines per warp instruction for all
// K in {128, 256, 512, 1024, 2048}), with a 4-row register-cached `valid_cnt == 1`
// fast path and a low-register per-slot loop for `valid_cnt >= 2` to preserve SM occupancy.
static __host__ __device__ __forceinline__ int sparse_vec4_lpr(int k_dim) {
    const int k_u4 = k_dim >> 5;
    return (k_u4 >= 32) ? 32 : (k_u4 >= 16) ? 16 : (k_u4 >= 8) ? 8 : 4;
}

template <bool GATE, int GROUP_SIZE = 128, bool APPLY_HAD64 = false, int BITS = 4>
__global__ __launch_bounds__(128, 4) void moe_sparse_vec4_kernel(
    const __half * __restrict__ x,
    const uint32_t * __restrict__ w,
    const __half * __restrict__ scales,
    const int32_t * __restrict__ pairs,
    const int32_t * __restrict__ experts,
    const float * __restrict__ tw,
    __half * __restrict__ intermediate,
    __half * __restrict__ down,
    int top_k, int N, int K,
    const int32_t * __restrict__ active_count = nullptr,
    uint32_t u2_add_bits = 0xdc08dc08u) {
    static_assert(BITS == 2 || BITS == 4, "BITS must be 2 or 4");
    static_assert(GROUP_SIZE == 64 || GROUP_SIZE == 128, "GROUP_SIZE must be 64 or 128");
    static_assert(!APPLY_HAD64 || GATE, "APPLY_HAD64 is only valid for GATE=true");
    if (active_count != nullptr && __ldg(active_count) <= 0)
        return;
    using w_vec_t = typename std::conditional<BITS == 2, uint2, uint4>::type;
    constexpr int W_COLS_PER_GROUP = GROUP_SIZE / 32;
    const int e = __ldg(&experts[blockIdx.y]);
    if (e < 0)
        return;

    int pair_v[4], xr_v[4];
    __half tw_v[4];
    int valid_cnt = 0;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int p = __ldg(&pairs[blockIdx.y * 4 + m]);
        pair_v[m] = p;
        xr_v[m] = GATE ? (p >= 0 ? p / top_k : -1) : p;
        tw_v[m] = (!GATE && p >= 0) ? __float2half_rn(__ldg(&tw[p])) : __float2half_rn(0.0f);
        if (p >= 0) ++valid_cnt;
    }
    if (valid_cnt == 0)
        return;

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int k_u4_per_row = K >> 5;
    const int lpr = sparse_vec4_lpr(K); // 4, 8, 16, or 32
    const int rpw = 32 / lpr;           // 8, 4, 2, or 1
    const int sub_lane = lane & (lpr - 1);
    const int sub_row = lane / lpr;
    const int wave_rows = 4 * rpw;
    const int tile_rows = 4 * wave_rows;
    const int cta_rows = APPLY_HAD64 ? ((tile_rows > 64) ? tile_rows : 64) : tile_rows;
    const int cta_base_row = (int)blockIdx.x * cta_rows;
    if (cta_base_row >= N)
        return;

    const int total_rows = GATE ? (N * 2) : N;
    const w_vec_t *w_vec = reinterpret_cast<const w_vec_t *>(w);
    const uint4 *x_u4 = reinterpret_cast<const uint4 *>(x);
    const int x_u4_per_row = K >> 3;
    const int groups_per_row = K / GROUP_SIZE;
    const int sub_tiles = cta_rows / tile_rows;
    __shared__ __align__(16) __half s_had[4][128];

    for (int st_idx = 0; st_idx < sub_tiles; ++st_idx) {
        const int sub_base = st_idx * tile_rows;
        const int base_row = cta_base_row + sub_base + wid * rpw + sub_row;
        if (valid_cnt == 1) {
            float g_r[4] = {};
            float u_r[4] = {};
            const size_t x0_base = (size_t)xr_v[0] * x_u4_per_row;
            for (int w_col = sub_lane; w_col < k_u4_per_row; w_col += lpr) {
                const int g_idx = w_col / W_COLS_PER_GROUP;
                const int x_col0 = w_col * 4;
                const uint4 xvs[4] = {
                    __ldg(&x_u4[x0_base + x_col0]),
                    __ldg(&x_u4[x0_base + x_col0 + 1]),
                    __ldg(&x_u4[x0_base + x_col0 + 2]),
                    __ldg(&x_u4[x0_base + x_col0 + 3]),
                };
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const int row = base_row + ri * wave_rows;
                    if (row < N) {
                        const size_t g_row_idx = (size_t)e * total_rows + row;
                        const w_vec_t gw4 = __ldg(&w_vec[g_row_idx * k_u4_per_row + w_col]);
                        const __half2 gs_h2 =
                            __half2half2(__ldg(&scales[g_row_idx * groups_per_row + g_idx]));
                        w_vec_t uw4;
                        __half2 us_h2;
                        if (GATE) {
                            const size_t u_row_idx = g_row_idx + N;
                            uw4 = __ldg(&w_vec[u_row_idx * k_u4_per_row + w_col]);
                            us_h2 = __half2half2(__ldg(&scales[u_row_idx * groups_per_row + g_idx]));
                        }
                        const uint32_t *gw_words = reinterpret_cast<const uint32_t *>(&gw4);
                        const uint32_t *uw_words = reinterpret_cast<const uint32_t *>(&uw4);
#pragma unroll
                        for (int word_i = 0; word_i < 4; ++word_i) {
                            const uint32_t gw_v = (BITS == 2) ? gw_words[word_i >> 1] : gw_words[word_i];
                            const uint32_t uw_v = GATE
                                ? ((BITS == 2) ? uw_words[word_i >> 1] : uw_words[word_i])
                                : 0u;
                            const __half2 *xh2 = reinterpret_cast<const __half2 *>(&xvs[word_i]);
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const float x0 = __low2float(xh2[p]);
                                const float x1 = __high2float(xh2[p]);
                                const __half2 gd = (BITS == 2)
                                    ? unpack_u2b2_pair_scaled_h2(gw_v, ((word_i & 1) << 2) + p, gs_h2, u2_add_bits)
                                    : unpack_u4b8_pair_scaled_h2(gw_v, p, gs_h2);
                                g_r[ri] += __low2float(gd) * x0 + __high2float(gd) * x1;
                                if (GATE) {
                                    const __half2 ud = (BITS == 2)
                                        ? unpack_u2b2_pair_scaled_h2(uw_v, ((word_i & 1) << 2) + p, us_h2, u2_add_bits)
                                        : unpack_u4b8_pair_scaled_h2(uw_v, p, us_h2);
                                    u_r[ri] += __low2float(ud) * x0 + __high2float(ud) * x1;
                                }
                            }
                        }
                    }
                }
            }
            const int p0 = pair_v[0];
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int row = base_row + ri * wave_rows;
                float gv = g_r[ri];
                float uv = GATE ? u_r[ri] : 0.0f;
                if (lpr >= 32) {
                    gv += __shfl_xor_sync(0xffffffffu, gv, 16);
                    if (GATE) uv += __shfl_xor_sync(0xffffffffu, uv, 16);
                }
                if (lpr >= 16) {
                    gv += __shfl_xor_sync(0xffffffffu, gv, 8);
                    if (GATE) uv += __shfl_xor_sync(0xffffffffu, uv, 8);
                }
                if (lpr >= 8) {
                    gv += __shfl_xor_sync(0xffffffffu, gv, 4);
                    if (GATE) uv += __shfl_xor_sync(0xffffffffu, uv, 4);
                }
                gv += __shfl_xor_sync(0xffffffffu, gv, 2);
                gv += __shfl_xor_sync(0xffffffffu, gv, 1);
                if (GATE) {
                    uv += __shfl_xor_sync(0xffffffffu, uv, 2);
                    uv += __shfl_xor_sync(0xffffffffu, uv, 1);
                }
                if (sub_lane == 0 && row < N) {
                    if constexpr (APPLY_HAD64) {
                        s_had[0][sub_base + wid * rpw + sub_row + ri * wave_rows] =
                            marlin_silu_and_mul_f16(__float2half_rn(gv), __float2half_rn(uv));
                    } else if (GATE) {
                        intermediate[(size_t)p0 * N + row] =
                            marlin_silu_and_mul_f16(__float2half_rn(gv), __float2half_rn(uv));
                    } else {
                        down[(size_t)p0 * N + row] = __hmul(__float2half_rn(gv), tw_v[0]);
                    }
                }
            }
            continue;
        }

        for (int ri = 0; ri < 4; ++ri) {
            const int row = base_row + ri * wave_rows;
            if (row >= N)
                break;
            const size_t g_row_idx = (size_t)e * total_rows + row;
            const size_t u_row_idx = g_row_idx + N;

            const bool has1 = (valid_cnt > 1);
            const bool has2 = (valid_cnt > 2);
            const bool has3 = (valid_cnt > 3);
            const size_t xm0 = (size_t)xr_v[0] * x_u4_per_row;
            const size_t xm1 = has1 ? ((size_t)xr_v[1] * x_u4_per_row) : 0;
            const size_t xm2 = has2 ? ((size_t)xr_v[2] * x_u4_per_row) : 0;
            const size_t xm3 = has3 ? ((size_t)xr_v[3] * x_u4_per_row) : 0;

            float gv0 = 0.0f, uv0 = 0.0f;
            float gv1 = 0.0f, uv1 = 0.0f;
            float gv2 = 0.0f, uv2 = 0.0f;
            float gv3 = 0.0f, uv3 = 0.0f;

            for (int w_col = sub_lane; w_col < k_u4_per_row; w_col += lpr) {
                const int g_idx = w_col / W_COLS_PER_GROUP;
                const int x_col0 = w_col * 4;
                const w_vec_t gw4 = __ldg(&w_vec[g_row_idx * k_u4_per_row + w_col]);
                const __half2 gs_h2 =
                    __half2half2(__ldg(&scales[g_row_idx * groups_per_row + g_idx]));
                w_vec_t uw4;
                __half2 us_h2;
                if (GATE) {
                    uw4 = __ldg(&w_vec[u_row_idx * k_u4_per_row + w_col]);
                    us_h2 = __half2half2(__ldg(&scales[u_row_idx * groups_per_row + g_idx]));
                }
                const uint32_t *gw_words = reinterpret_cast<const uint32_t *>(&gw4);
                const uint32_t *uw_words = reinterpret_cast<const uint32_t *>(&uw4);

#pragma unroll
                for (int word_i = 0; word_i < 4; ++word_i) {
                    const uint32_t gw_v = (BITS == 2) ? gw_words[word_i >> 1] : gw_words[word_i];
                    const uint32_t uw_v = GATE
                        ? ((BITS == 2) ? uw_words[word_i >> 1] : uw_words[word_i])
                        : 0u;
                    __half2 gd_h2[4];
                    __half2 ud_h2[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        gd_h2[p] = (BITS == 2)
                            ? unpack_u2b2_pair_scaled_h2(gw_v, ((word_i & 1) << 2) + p, gs_h2, u2_add_bits)
                            : unpack_u4b8_pair_scaled_h2(gw_v, p, gs_h2);
                        if (GATE) {
                            ud_h2[p] = (BITS == 2)
                                ? unpack_u2b2_pair_scaled_h2(uw_v, ((word_i & 1) << 2) + p, us_h2, u2_add_bits)
                                : unpack_u4b8_pair_scaled_h2(uw_v, p, us_h2);
                        }
                    }
                    {
                        const uint4 xv0 = __ldg(&x_u4[xm0 + x_col0 + word_i]);
                        const __half2 *xh0 = reinterpret_cast<const __half2 *>(&xv0);
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float x0_l = __low2float(xh0[p]), x0_h = __high2float(xh0[p]);
                            gv0 += __low2float(gd_h2[p]) * x0_l + __high2float(gd_h2[p]) * x0_h;
                            if (GATE) uv0 += __low2float(ud_h2[p]) * x0_l + __high2float(ud_h2[p]) * x0_h;
                        }
                    }
                    if (has1) {
                        const uint4 xv1 = __ldg(&x_u4[xm1 + x_col0 + word_i]);
                        const __half2 *xh1 = reinterpret_cast<const __half2 *>(&xv1);
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float x1_l = __low2float(xh1[p]), x1_h = __high2float(xh1[p]);
                            gv1 += __low2float(gd_h2[p]) * x1_l + __high2float(gd_h2[p]) * x1_h;
                            if (GATE) uv1 += __low2float(ud_h2[p]) * x1_l + __high2float(ud_h2[p]) * x1_h;
                        }
                    }
                    if (has2) {
                        const uint4 xv2 = __ldg(&x_u4[xm2 + x_col0 + word_i]);
                        const __half2 *xh2 = reinterpret_cast<const __half2 *>(&xv2);
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float x2_l = __low2float(xh2[p]), x2_h = __high2float(xh2[p]);
                            gv2 += __low2float(gd_h2[p]) * x2_l + __high2float(gd_h2[p]) * x2_h;
                            if (GATE) uv2 += __low2float(ud_h2[p]) * x2_l + __high2float(ud_h2[p]) * x2_h;
                        }
                    }
                    if (has3) {
                        const uint4 xv3 = __ldg(&x_u4[xm3 + x_col0 + word_i]);
                        const __half2 *xh3 = reinterpret_cast<const __half2 *>(&xv3);
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float x3_l = __low2float(xh3[p]), x3_h = __high2float(xh3[p]);
                            gv3 += __low2float(gd_h2[p]) * x3_l + __high2float(gd_h2[p]) * x3_h;
                            if (GATE) uv3 += __low2float(ud_h2[p]) * x3_l + __high2float(ud_h2[p]) * x3_h;
                        }
                    }
                }
            }

            for (int off = lpr >> 1; off > 0; off >>= 1) {
                gv0 += __shfl_xor_sync(0xffffffffu, gv0, off);
                if (GATE) uv0 += __shfl_xor_sync(0xffffffffu, uv0, off);
                if (has1) {
                    gv1 += __shfl_xor_sync(0xffffffffu, gv1, off);
                    if (GATE) uv1 += __shfl_xor_sync(0xffffffffu, uv1, off);
                }
                if (has2) {
                    gv2 += __shfl_xor_sync(0xffffffffu, gv2, off);
                    if (GATE) uv2 += __shfl_xor_sync(0xffffffffu, uv2, off);
                }
                if (has3) {
                    gv3 += __shfl_xor_sync(0xffffffffu, gv3, off);
                    if (GATE) uv3 += __shfl_xor_sync(0xffffffffu, uv3, off);
                }
            }
            if (sub_lane == 0) {
                const int col_in_64 = sub_base + wid * rpw + sub_row + ri * wave_rows;
                if constexpr (APPLY_HAD64) {
                    s_had[0][col_in_64] =
                        marlin_silu_and_mul_f16(__float2half_rn(gv0), __float2half_rn(uv0));
                    if (has1) {
                        s_had[1][col_in_64] =
                            marlin_silu_and_mul_f16(__float2half_rn(gv1), __float2half_rn(uv1));
                    }
                    if (has2) {
                        s_had[2][col_in_64] =
                            marlin_silu_and_mul_f16(__float2half_rn(gv2), __float2half_rn(uv2));
                    }
                    if (has3) {
                        s_had[3][col_in_64] =
                            marlin_silu_and_mul_f16(__float2half_rn(gv3), __float2half_rn(uv3));
                    }
                } else if (GATE) {
                    intermediate[(size_t)pair_v[0] * N + row] =
                        marlin_silu_and_mul_f16(__float2half_rn(gv0), __float2half_rn(uv0));
                    if (has1) {
                        intermediate[(size_t)pair_v[1] * N + row] =
                            marlin_silu_and_mul_f16(__float2half_rn(gv1), __float2half_rn(uv1));
                    }
                    if (has2) {
                        intermediate[(size_t)pair_v[2] * N + row] =
                            marlin_silu_and_mul_f16(__float2half_rn(gv2), __float2half_rn(uv2));
                    }
                    if (has3) {
                        intermediate[(size_t)pair_v[3] * N + row] =
                            marlin_silu_and_mul_f16(__float2half_rn(gv3), __float2half_rn(uv3));
                    }
                } else {
                    down[(size_t)pair_v[0] * N + row] = __hmul(__float2half_rn(gv0), tw_v[0]);
                    if (has1) {
                        down[(size_t)pair_v[1] * N + row] = __hmul(__float2half_rn(gv1), tw_v[1]);
                    }
                    if (has2) {
                        down[(size_t)pair_v[2] * N + row] = __hmul(__float2half_rn(gv2), tw_v[2]);
                    }
                    if (has3) {
                        down[(size_t)pair_v[3] * N + row] = __hmul(__float2half_rn(gv3), tw_v[3]);
                    }
                }
            }
        }
    }

    if constexpr (APPLY_HAD64) {
        __syncthreads();
        const int grp = tid >> 4;
        const int lane16 = tid & 15;
        if (grp < valid_cnt) {
            const int p =
                (grp == 0) ? pair_v[0] : ((grp == 1) ? pair_v[1] : ((grp == 2) ? pair_v[2] : pair_v[3]));
            if (p >= 0) {
                for (int b64 = 0; b64 < cta_rows; b64 += 64) {
                    if (cta_base_row + b64 < N) {
                        const uint2 v =
                            reinterpret_cast<const uint2 *>(&s_had[grp][b64])[lane16];
                        reinterpret_cast<uint2 *>(
                            &intermediate[(size_t)p * N + cta_base_row + b64])[lane16] =
                            warp34::hadamard64_vec4_f16(v);
                    }
                }
            }
        }
    }
}

// Sparse g128/g64 expert tiles (128 threads = 4 warps/CTA -> 32..48 warps/SM on sm_86):
// 16 output channels occupy MMA A, eight token slots occupy B (the small-M tile
// also selected by vLLM marlin_moe).
// - GATE=true  (small N, large K): 4 warps split K 4-way (16 rows/CTA, or 64 rows/CTA when APPLY_HAD64).
// - GATE=false (large N, small K): 2 row-tiles x 2 K-split warps (32 rows/CTA).
// Vectorized uint4 weight loads are exchanged within four-lane row groups and
// pre-scaled in FP16 to match donor vLLM Marlin / moe_wna16 rounding.
// N is a multiple of 64 and K a multiple of 128 at the dispatch below.
template <bool GATE, int GROUP_SIZE = 128, bool APPLY_HAD64 = false, int BITS = 4>
__global__ void moe_sparse_mma_kernel(
    const __half * __restrict__ x,
    const uint32_t * __restrict__ w,
    const __half * __restrict__ scales,
    const int32_t * __restrict__ pairs,
    const int32_t * __restrict__ experts,
    const float * __restrict__ tw,
    __half * __restrict__ intermediate,
    __half * __restrict__ down,
    int top_k, int N, int K,
    uint32_t u2_add_bits = 0xdc08dc08u) {
    static_assert(BITS == 2 || BITS == 4, "BITS must be 2 or 4");
    static_assert(GROUP_SIZE == 64 || GROUP_SIZE == 128, "GROUP_SIZE must be 64 or 128");
    static_assert(!APPLY_HAD64 || GATE, "APPLY_HAD64 is only valid for GATE=true");
    using w_vec_t = typename std::conditional<BITS == 2, uint2, uint4>::type;
    constexpr int PACK_FACTOR = 32 / BITS;
    constexpr int WORDS_PER_LANE = 32 / PACK_FACTOR;
    constexpr int TILE_K = 128;
    constexpr int SCALES_PER_TILE = TILE_K / GROUP_SIZE;
    const int e = __ldg(&experts[blockIdx.y]);
    if (e < 0)
        return;
    constexpr int K_WARPS = GATE ? 4 : 2;
    constexpr int ROW_TILES = 4 / K_WARPS;
    constexpr int SUB_TILES = APPLY_HAD64 ? 4 : 1;
    const int wid = threadIdx.x >> 5;
    const int tile_m = GATE ? 0 : (wid >> 1);
    const int warp_k = GATE ? wid : (wid & 1);
    const int lane = threadIdx.x & 31;
    const int r = lane >> 2, c = lane & 3;
    const int pair = __ldg(&pairs[blockIdx.y * 8 + r]);
    const int out_p0 = __ldg(&pairs[blockIdx.y * 8 + c * 2]);
    const int out_p1 = __ldg(&pairs[blockIdx.y * 8 + c * 2 + 1]);
    const __half out_tw0 = (!GATE && out_p0 >= 0) ? __float2half_rn(__ldg(&tw[out_p0])) : __float2half_rn(0.0f);
    const __half out_tw1 = (!GATE && out_p1 >= 0) ? __float2half_rn(__ldg(&tw[out_p1])) : __float2half_rn(0.0f);
    const int xr = GATE ? (pair >= 0 ? pair / top_k : -1) : pair;
    const int rows = GATE ? N * 2 : N;
    __shared__ float partial[APPLY_HAD64 ? 2 : 1][4][GATE ? 8 : 4][32];
    __shared__ __align__(16) __half s_had[8][64];

    for (int st_idx = 0; st_idx < SUB_TILES; ++st_idx) {
        const int buf = APPLY_HAD64 ? (st_idx & 1) : 0;
        const int base = (APPLY_HAD64 ? ((int)blockIdx.x * 4 + st_idx)
                                      : ((int)blockIdx.x * ROW_TILES + tile_m)) * 16;
        const int nr = base + r;
        float acc[4] = {}, up[4] = {};
        for (int kg = warp_k * TILE_K; kg < K; kg += K_WARPS * TILE_K) {
            w_vec_t gw[2], uw[2];
            __half2 gs_h2[2][SCALES_PER_TILE], us_h2[2][SCALES_PER_TILE];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int row = nr + j * 8;
                gw[j] = __ldg(reinterpret_cast<const w_vec_t *>(
                    w + ((size_t)e * rows + row) * (K / PACK_FACTOR) + kg / PACK_FACTOR + c * WORDS_PER_LANE));
#pragma unroll
                for (int sg = 0; sg < SCALES_PER_TILE; ++sg) {
                    gs_h2[j][sg] = __half2half2(__ldg(
                        &scales[((size_t)e * rows + row) * (K / GROUP_SIZE) + kg / GROUP_SIZE + sg]));
                }
                if (GATE) {
                    uw[j] = __ldg(reinterpret_cast<const w_vec_t *>(
                        w + ((size_t)e * rows + N + row) * (K / PACK_FACTOR) + kg / PACK_FACTOR + c * WORDS_PER_LANE));
#pragma unroll
                    for (int sg = 0; sg < SCALES_PER_TILE; ++sg) {
                        us_h2[j][sg] = __half2half2(__ldg(
                            &scales[((size_t)e * rows + N + row) * (K / GROUP_SIZE) + kg / GROUP_SIZE + sg]));
                    }
                }
            }
#pragma unroll
            for (int kk = 0; kk < TILE_K; kk += 16) {
                const int k = kg + kk;
                const int sg = kk / GROUP_SIZE;
                uint32_t av[4] = {}, uv[4] = {};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if constexpr (BITS == 2) {
                        const int word16 = kk / 16;
                        const uint32_t gv = reinterpret_cast<uint32_t *>(&gw[j & 1])[word16 % 2];
                        av[j] = unpack_u2b2_pair_scaled(
                            __shfl_sync(0xffffffffu, gv, (lane & ~3) + word16 / 2),
                            ((j >> 1) << 2) + c,
                            gs_h2[j & 1][sg], u2_add_bits);
                        if (GATE) {
                            const uint32_t uvv = reinterpret_cast<uint32_t *>(&uw[j & 1])[word16 % 2];
                            uv[j] = unpack_u2b2_pair_scaled(
                                __shfl_sync(0xffffffffu, uvv, (lane & ~3) + word16 / 2),
                                ((j >> 1) << 2) + c,
                                us_h2[j & 1][sg], u2_add_bits);
                        }
                    } else {
                        const int word = kk / 8 + (j >> 1);
                        const uint32_t gv = reinterpret_cast<uint32_t *>(&gw[j & 1])[word % 4];
                        av[j] = unpack_u4b8_pair_scaled(
                            __shfl_sync(0xffffffffu, gv, (lane & ~3) + word / 4), c, gs_h2[j & 1][sg]);
                        if (GATE) {
                            const uint32_t uvv = reinterpret_cast<uint32_t *>(&uw[j & 1])[word % 4];
                            uv[j] = unpack_u4b8_pair_scaled(
                                __shfl_sync(0xffffffffu, uvv, (lane & ~3) + word / 4), c, us_h2[j & 1][sg]);
                        }
                    }
                }
                const uint32_t b0 =
                    xr >= 0 ? __ldg(reinterpret_cast<const uint32_t *>(x + (size_t)xr * K + k + 2 * c)) : 0;
                const uint32_t b1 =
                    xr >= 0 ? __ldg(reinterpret_cast<const uint32_t *>(x + (size_t)xr * K + k + 8 + 2 * c))
                            : 0;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
                             "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                             : "r"(av[0]), "r"(av[1]), "r"(av[2]), "r"(av[3]), "r"(b0), "r"(b1));
                if (GATE)
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
                                 "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(up[0]), "+f"(up[1]), "+f"(up[2]), "+f"(up[3])
                                 : "r"(uv[0]), "r"(uv[1]), "r"(uv[2]), "r"(uv[3]), "r"(b0), "r"(b1));
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            partial[buf][wid][j][lane] = acc[j];
            if (GATE)
                partial[buf][wid][j + 4][lane] = up[j];
        }
        __syncthreads();
        if constexpr (GATE) {
            const int j = wid;
            const float a = (partial[buf][0][j][lane] + partial[buf][1][j][lane]) +
                            (partial[buf][2][j][lane] + partial[buf][3][j][lane]);
            const float u = (partial[buf][0][j + 4][lane] + partial[buf][1][j + 4][lane]) +
                            (partial[buf][2][j + 4][lane] + partial[buf][3][j + 4][lane]);
            if constexpr (APPLY_HAD64) {
                const int slot = c * 2 + (j & 1);
                const int col_in_64 = st_idx * 16 + r + (j / 2) * 8;
                s_had[slot][col_in_64] =
                    marlin_silu_and_mul_f16(__float2half_rn(a), __float2half_rn(u));
            } else {
                const int p = (j & 1) ? out_p1 : out_p0;
                const int row = nr + (j / 2) * 8;
                if (p >= 0) {
                    intermediate[(size_t)p * N + row] =
                        marlin_silu_and_mul_f16(__float2half_rn(a), __float2half_rn(u));
                }
            }
        } else {
            const int w0 = tile_m * 2;
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int j = warp_k * 2 + jj;
                const float a = partial[0][w0][j][lane] + partial[0][w0 + 1][j][lane];
                const int p = (j & 1) ? out_p1 : out_p0;
                const __half tw_val = (j & 1) ? out_tw1 : out_tw0;
                const int row = nr + (j / 2) * 8;
                if (p >= 0) {
                    down[(size_t)p * N + row] = __hmul(__float2half_rn(a), tw_val);
                }
            }
        }
    }

    if constexpr (APPLY_HAD64) {
        __syncthreads();
        const int slot = threadIdx.x >> 4;
        const int lane16 = threadIdx.x & 15;
        const int p = __ldg(&pairs[blockIdx.y * 8 + slot]);
        if (p >= 0) {
            const uint2 v = reinterpret_cast<const uint2 *>(s_had[slot])[lane16];
            reinterpret_cast<uint2 *>(&intermediate[(size_t)p * N + (int)blockIdx.x * 64])[lane16] =
                warp34::hadamard64_vec4_f16(v);
        }
    }
}

// Unpack 4 unsigned 4-bit nibbles (u4b8: signed value = nibble - 8 in [-8, +7])
// from bits [15:0] of `lo16` into 4 packed signed int8 bytes in a uint32_t.
static __device__ __forceinline__ uint32_t unpack_u4b8_4xs8(uint32_t lo16) {
    const uint32_t t = (lo16 & 0x00FFu) | ((lo16 & 0xFF00u) << 8);
    const uint32_t u = (t & 0x000F000Fu) | ((t & 0x00F000F0u) << 4);
    // Bit 3 == 0 (nibble in [0..7]) -> sign-extend upper 5 bits to 0xF8 via *0x1Fu (no cross-byte carry).
    return (u & 0x07070707u) | ((~u & 0x08080808u) * 0x1Fu);
}

// W4A8 INT8 IMMA (mma.sync.m16n8k32.row.col.s32.s8.s8.s32.satfinite) expert-grouped
// prefill MoE kernel with BLOCK_M = 16 tokens per tile (2x weight reuse vs BLOCK_M = 8,
// 4x higher Tensor Core throughput on sm_86/sm_89, and per-group float scale accumulation).
// `x_q8` is per-token symmetrically quantized INT8 with per-row `x_scales` (applied once
// in the epilogue since x_scale is constant across K).
// N is a multiple of 64 and K is a multiple of 128 at dispatch.
template <bool GATE, int GROUP_SIZE = 64>
__global__ void moe_sparse_imma_kernel(
    const int8_t * __restrict__ x_q8,
    const float * __restrict__ x_scales,
    const uint32_t * __restrict__ w,
    const __half * __restrict__ scales,
    const int32_t * __restrict__ pairs,
    const int32_t * __restrict__ experts,
    const float * __restrict__ tw,
    __half * __restrict__ intermediate,
    __half * __restrict__ down,
    int top_k, int N, int K) {
    static_assert(GROUP_SIZE == 64 || GROUP_SIZE == 128, "GROUP_SIZE must be 64 or 128");
    constexpr int TILE_K = 128;
    constexpr int SCALES_PER_TILE = TILE_K / GROUP_SIZE;
    constexpr int STEPS_PER_GROUP = GROUP_SIZE / 32;
    const int e = __ldg(&experts[blockIdx.y]);
    if (e < 0)
        return;

    constexpr int K_WARPS = GATE ? 4 : 2;
    constexpr int ROW_TILES = 4 / K_WARPS;
    const int wid = threadIdx.x >> 5;
    const int tile_m = GATE ? 0 : (wid >> 1);
    const int warp_k = GATE ? wid : (wid & 1);
    const int lane = threadIdx.x & 31;
    const int r = lane >> 2, c = lane & 3;

    const int pair0 = __ldg(&pairs[blockIdx.y * 16 + r]);
    const int pair1 = __ldg(&pairs[blockIdx.y * 16 + 8 + r]);
    const int xr0 = GATE ? (pair0 >= 0 ? pair0 / top_k : -1) : pair0;
    const int xr1 = GATE ? (pair1 >= 0 ? pair1 / top_k : -1) : pair1;
    const bool has_t1 = __any_sync(0xffffffffu, xr1 >= 0);

    const int rows = GATE ? N * 2 : N;
    const int base = ((int)blockIdx.x * ROW_TILES + tile_m) * 16;
    const int nr = base + r;

    float acc0[4] = {}, acc1[4] = {};
    float up0[4] = {}, up1[4] = {};

    for (int kg = warp_k * TILE_K; kg < K; kg += K_WARPS * TILE_K) {
        uint4 gw[2], uw[2];
        float gs[2][SCALES_PER_TILE], us[2][SCALES_PER_TILE];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = nr + j * 8;
            gw[j] = __ldg(reinterpret_cast<const uint4 *>(
                w + ((size_t)e * rows + row) * (K / 8) + kg / 8 + c * 4));
#pragma unroll
            for (int sg = 0; sg < SCALES_PER_TILE; ++sg) {
                gs[j][sg] = __half2float(__ldg(
                    &scales[((size_t)e * rows + row) * (K / GROUP_SIZE) + kg / GROUP_SIZE + sg]));
            }
            if constexpr (GATE) {
                uw[j] = __ldg(reinterpret_cast<const uint4 *>(
                    w + ((size_t)e * rows + N + row) * (K / 8) + kg / 8 + c * 4));
#pragma unroll
                for (int sg = 0; sg < SCALES_PER_TILE; ++sg) {
                    us[j][sg] = __half2float(__ldg(
                        &scales[((size_t)e * rows + N + row) * (K / GROUP_SIZE) + kg / GROUP_SIZE + sg]));
                }
            }
        }

#pragma unroll
        for (int sg = 0; sg < SCALES_PER_TILE; ++sg) {
            int32_t ga0[4] = {}, ga1[4] = {};
            int32_t gu0[4] = {}, gu1[4] = {};
#pragma unroll
            for (int st = 0; st < STEPS_PER_GROUP; ++st) {
                const int step = sg * STEPS_PER_GROUP + st;
                const int k = kg + step * 32;
                const int src = (lane & ~3) + step;

                uint32_t av[4], uv[4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t v0 = __shfl_sync(0xffffffffu, gw[j].x, src);
                    const uint32_t v1 = __shfl_sync(0xffffffffu, gw[j].y, src);
                    const uint32_t v2 = __shfl_sync(0xffffffffu, gw[j].z, src);
                    const uint32_t v3 = __shfl_sync(0xffffffffu, gw[j].w, src);
                    const uint32_t lo16 = ((c < 2) ? v0 : v1) >> ((c & 1) * 16);
                    const uint32_t hi16 = ((c < 2) ? v2 : v3) >> ((c & 1) * 16);
                    av[j] = unpack_u4b8_4xs8(lo16);
                    av[j + 2] = unpack_u4b8_4xs8(hi16);
                    if constexpr (GATE) {
                        const uint32_t u0 = __shfl_sync(0xffffffffu, uw[j].x, src);
                        const uint32_t u1 = __shfl_sync(0xffffffffu, uw[j].y, src);
                        const uint32_t u2 = __shfl_sync(0xffffffffu, uw[j].z, src);
                        const uint32_t u3 = __shfl_sync(0xffffffffu, uw[j].w, src);
                        const uint32_t ulo16 = ((c < 2) ? u0 : u1) >> ((c & 1) * 16);
                        const uint32_t uhi16 = ((c < 2) ? u2 : u3) >> ((c & 1) * 16);
                        uv[j] = unpack_u4b8_4xs8(ulo16);
                        uv[j + 2] = unpack_u4b8_4xs8(uhi16);
                    }
                }

                const uint32_t b0_0 =
                    xr0 >= 0 ? __ldg(reinterpret_cast<const uint32_t *>(x_q8 + (size_t)xr0 * K + k + 4 * c)) : 0u;
                const uint32_t b1_0 =
                    xr0 >= 0 ? __ldg(reinterpret_cast<const uint32_t *>(x_q8 + (size_t)xr0 * K + k + 16 + 4 * c)) : 0u;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(ga0[0]), "+r"(ga0[1]), "+r"(ga0[2]), "+r"(ga0[3])
                    : "r"(av[0]), "r"(av[1]), "r"(av[2]), "r"(av[3]), "r"(b0_0), "r"(b1_0));
                if constexpr (GATE) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(gu0[0]), "+r"(gu0[1]), "+r"(gu0[2]), "+r"(gu0[3])
                        : "r"(uv[0]), "r"(uv[1]), "r"(uv[2]), "r"(uv[3]), "r"(b0_0), "r"(b1_0));
                }
                if (has_t1) {
                    const uint32_t b0_1 =
                        xr1 >= 0 ? __ldg(reinterpret_cast<const uint32_t *>(x_q8 + (size_t)xr1 * K + k + 4 * c)) : 0u;
                    const uint32_t b1_1 =
                        xr1 >= 0 ? __ldg(reinterpret_cast<const uint32_t *>(x_q8 + (size_t)xr1 * K + k + 16 + 4 * c)) : 0u;
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                        : "+r"(ga1[0]), "+r"(ga1[1]), "+r"(ga1[2]), "+r"(ga1[3])
                        : "r"(av[0]), "r"(av[1]), "r"(av[2]), "r"(av[3]), "r"(b0_1), "r"(b1_1));
                    if constexpr (GATE) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+r"(gu1[0]), "+r"(gu1[1]), "+r"(gu1[2]), "+r"(gu1[3])
                            : "r"(uv[0]), "r"(uv[1]), "r"(uv[2]), "r"(uv[3]), "r"(b0_1), "r"(b1_1));
                    }
                }
            }
            const float gs0 = gs[0][sg], gs1 = gs[1][sg];
            acc0[0] += (float)ga0[0] * gs0;
            acc0[1] += (float)ga0[1] * gs0;
            acc0[2] += (float)ga0[2] * gs1;
            acc0[3] += (float)ga0[3] * gs1;
            if (has_t1) {
                acc1[0] += (float)ga1[0] * gs0;
                acc1[1] += (float)ga1[1] * gs0;
                acc1[2] += (float)ga1[2] * gs1;
                acc1[3] += (float)ga1[3] * gs1;
            }
            if constexpr (GATE) {
                const float us0 = us[0][sg], us1 = us[1][sg];
                up0[0] += (float)gu0[0] * us0;
                up0[1] += (float)gu0[1] * us0;
                up0[2] += (float)gu0[2] * us1;
                up0[3] += (float)gu0[3] * us1;
                if (has_t1) {
                    up1[0] += (float)gu1[0] * us0;
                    up1[1] += (float)gu1[1] * us0;
                    up1[2] += (float)gu1[2] * us1;
                    up1[3] += (float)gu1[3] * us1;
                }
            }
        }
    }

    __shared__ float partial[4][GATE ? 16 : 8][32];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        partial[wid][j][lane] = acc0[j];
        partial[wid][j + 4][lane] = acc1[j];
        if constexpr (GATE) {
            partial[wid][j + 8][lane] = up0[j];
            partial[wid][j + 12][lane] = up1[j];
        }
    }
    __syncthreads();

    if constexpr (GATE) {
        const int j = wid;
        const int row = nr + (j / 2) * 8;
        const int p0 = __ldg(&pairs[blockIdx.y * 16 + c * 2 + (j & 1)]);
        if (p0 >= 0) {
            const float xs0 = __ldg(&x_scales[p0 / top_k]);
            const float a0 = ((partial[0][j][lane] + partial[1][j][lane]) +
                              (partial[2][j][lane] + partial[3][j][lane])) * xs0;
            const float u0 = ((partial[0][j + 8][lane] + partial[1][j + 8][lane]) +
                              (partial[2][j + 8][lane] + partial[3][j + 8][lane])) * xs0;
            intermediate[(size_t)p0 * N + row] =
                marlin_silu_and_mul_f16(__float2half_rn(a0), __float2half_rn(u0));
        }
        if (has_t1) {
            const int p1 = __ldg(&pairs[blockIdx.y * 16 + 8 + c * 2 + (j & 1)]);
            if (p1 >= 0) {
                const float xs1 = __ldg(&x_scales[p1 / top_k]);
                const float a1 = ((partial[0][j + 4][lane] + partial[1][j + 4][lane]) +
                                  (partial[2][j + 4][lane] + partial[3][j + 4][lane])) * xs1;
                const float u1 = ((partial[0][j + 12][lane] + partial[1][j + 12][lane]) +
                                  (partial[2][j + 12][lane] + partial[3][j + 12][lane])) * xs1;
                intermediate[(size_t)p1 * N + row] =
                    marlin_silu_and_mul_f16(__float2half_rn(a1), __float2half_rn(u1));
            }
        }
    } else {
        const int w0 = tile_m * 2;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int j = warp_k * 2 + jj;
            const int row = nr + (j / 2) * 8;
            const int p0 = __ldg(&pairs[blockIdx.y * 16 + c * 2 + (j & 1)]);
            if (p0 >= 0) {
                const float xs0 = __ldg(&x_scales[p0]);
                const float a0 = (partial[w0][j][lane] + partial[w0 + 1][j][lane]) * xs0;
                const __half tw0 = __float2half_rn(__ldg(&tw[p0]));
                down[(size_t)p0 * N + row] = __hmul(__float2half_rn(a0), tw0);
            }
            if (has_t1) {
                const int p1 = __ldg(&pairs[blockIdx.y * 16 + 8 + c * 2 + (j & 1)]);
                if (p1 >= 0) {
                    const float xs1 = __ldg(&x_scales[p1]);
                    const float a1 = (partial[w0][j + 4][lane] + partial[w0 + 1][j + 4][lane]) * xs1;
                    const __half tw1 = __float2half_rn(__ldg(&tw[p1]));
                    down[(size_t)p1 * N + row] = __hmul(__float2half_rn(a1), tw1);
                }
            }
        }
    }
}

} // namespace warp34_moe
