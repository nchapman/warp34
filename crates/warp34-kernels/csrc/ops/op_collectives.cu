// Pinned-Sysmem TP=2 Collectives for warp34 (2x RTX 3090 Ti, PCIe Gen4 x8, topo PHB).
// Donor: warp3090 op_all_reduce.cu + vLLM 0.31.0 custom_all_reduce.cuh.
//
// Invariants enforced (docs/contracts/collectives.md):
// - System-scope release/acquire fences (st.release.sys.global.u32 / ld.acquire.sys.global.u32)
// - Double-buffered staging keyed by monotonic per-block epoch parity (1 barrier/call,
//   CUDA Graph capture-safe)
// - Distinct typed entrypoints for FP16, BF16, FP32, INT32, and (FP32, INT32) top-1 argmax
//   (never casting token IDs or integer counters through FP16).
#include "../warp34_cuda.h"
#include "hadamard_inline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace warp34_comm {

// Sized for up to 144 SMs (covering all 30-series 28..84 SMs and 40-series 24..142 SMs).
constexpr int kMaxBlocks = 144;
constexpr int kSmallMaxBlocks = 36;
constexpr int kTp2PcieBlockCap = 16;
constexpr int kRanks = 16;
// Crossover where Copy-Engine DMA TX (`cudaMemcpyAsync` D2H at ~20.5 GB/s) + 2-barrier SM RX
// beats 1-barrier in-kernel SM write-back TX (`st.global.wb.v4.u32`) on PCIe Gen4 mapped sysmem.
constexpr size_t kDmaThresholdBytes = 65536;
constexpr size_t kEvenStageEpochSlot = 1;
constexpr size_t kOddStageEpochSlot = 2;
constexpr int kVec8F16ElemsPerBlock = 4096;
constexpr int kVec4F32ElemsPerBlock = 2048;

struct Signal {
    alignas(128) uint32_t start[kMaxBlocks][kRanks];
    alignas(128) uint32_t end[kMaxBlocks][kRanks];
    alignas(128) uint32_t flag[kMaxBlocks];
};
static_assert(sizeof(Signal) == 19072, "Signal ABI size mismatch");

__device__ __forceinline__ void st_global_wb_v4(uint4* addr, uint4 val) {
    asm volatile("st.global.wb.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
                 : "memory");
}

template <typename T>
__device__ __forceinline__ T* stage_epoch_ptr(T* base, const Signal* sig, bool odd, size_t fallback_elems) {
    size_t cap_bytes = (size_t)sig->end[128][0] & ~15ULL;
    size_t min_bytes = fallback_elems * sizeof(T);
    if (cap_bytes >= min_bytes && cap_bytes > 0) {
        // `[0, cap_bytes)` is reserved exclusively for 2-barrier Copy-Engine DMA TX (`dma_tx`).
        // All 1-barrier `stage_epoch_ptr` operations (both `< 64 KiB` and `>= 64 KiB` gathers)
        // ping-pong across `[cap_bytes, 2 * cap_bytes)` (even) and `[2 * cap_bytes, 3 * cap_bytes)` (odd).
        size_t off_bytes = cap_bytes * (odd ? kOddStageEpochSlot : kEvenStageEpochSlot);
        return reinterpret_cast<T*>(reinterpret_cast<char*>(base) + off_bytes);
    }
    if (!odd) return base;
    const size_t aligned_min_bytes = (min_bytes + 15ULL) & ~15ULL;
    return reinterpret_cast<T*>(reinterpret_cast<char*>(base) + aligned_min_bytes);
}

template <typename T>
__device__ __forceinline__ T* small_epoch_ptr(T* fallback_base, Signal* sig, bool odd, size_t num_elems) {
    if (num_elems * sizeof(T) <= 4096) {
        return reinterpret_cast<T*>(odd ? &sig->end[64][0] : &sig->end[0][0]);
    }
    return stage_epoch_ptr(fallback_base, sig, odd, num_elems);
}

// Advances communicator-wide 1-barrier staging bank parity in `Signal::end[129..137]` (`144` u32s).
// Each active CTA `b < gridDim.x` updates only `bank_flags[b]`, while CTA 0 updates inactive
// slots `b >= gridDim.x` so consecutive collectives with different `gridDim.x` stay in lockstep
// across all ranks and CUDA Graph replays without any inter-CTA data race.
__device__ __forceinline__ bool next_comm_bank_odd(Signal* self_sg, bool advance_bank = true) {
    if (!advance_bank) return false;
    uint32_t* bank_flags = &self_sg->end[129][0];
    const uint32_t bp = bank_flags[blockIdx.x] + 1u;
    __syncthreads();
    if (threadIdx.x == 0) {
        bank_flags[blockIdx.x] = bp;
    }
    if (blockIdx.x == 0) {
        for (int b = (int)gridDim.x + (int)threadIdx.x; b < kMaxBlocks; b += (int)blockDim.x) {
            bank_flags[b] = bp;
        }
    }
    return (bp & 1u) != 0u;
}

inline int tp2_block_cap(bool is_small) {
    int min_sms = 84;
    if (warp34_get_tp2_min_sm_count(&min_sms) != 0 || min_sms < 1) {
        min_sms = 1;
    }
    int cap = is_small ? kSmallMaxBlocks : kMaxBlocks;
    if (cap > min_sms) cap = min_sms;
    if (cap < 1) cap = 1;
    return cap;
}

inline int tp2_pcie_block_cap() {
    int cap = tp2_block_cap(true);
    return (cap > kTp2PcieBlockCap) ? kTp2PcieBlockCap : cap;
}

inline int tp4_block_cap(bool is_small) {
    int min_sms = 84;
    if (warp34_get_tp_min_sm_count(4, &min_sms) != 0 || min_sms < 1) {
        min_sms = 1;
    }
    int cap = is_small ? kSmallMaxBlocks : kMaxBlocks;
    if (cap > min_sms) cap = min_sms;
    if (cap < 1) cap = 1;
    return cap;
}

inline int tp4_pcie_block_cap() {
    int cap = tp4_block_cap(true);
    return (cap > kTp2PcieBlockCap) ? kTp2PcieBlockCap : cap;
}

constexpr int kRankP2pFlag = 4;
constexpr int kRankForceDmaTxFlag = 8;
constexpr int kRankSkipTrailingBarrierFlag = 16;

inline cudaError_t query_p2p_device_stage(const void* ptr, bool* is_p2p_out) {
    cudaPointerAttributes attr{};
    cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        return err;
    }
    *is_p2p_out = (attr.type == cudaMemoryTypeDevice);
    return cudaSuccess;
}

inline int tp2_comm_block_cap(bool is_p2p) {
    return is_p2p ? tp2_block_cap(true) : tp2_pcie_block_cap();
}

__device__ __forceinline__ void st_flag_release(uint32_t* addr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%1], %0;" ::"r"(val), "l"(addr) : "memory");
}

__device__ __forceinline__ uint32_t ld_flag_acquire(uint32_t* addr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
}

__device__ __forceinline__ void barrier_epoch_release(
    Signal* sig0,
    Signal* sig1,
    Signal* self_sg,
    int rank,
    uint32_t* out_epoch) {
    __syncthreads();
    uint32_t epoch = self_sg->flag[blockIdx.x] + 1;
    if (threadIdx.x == 0) {
        // Only write to peer's Signal struct (`peer_sg->start[blockIdx.x][rank]`) and poll
        // our own slot written by the peer (`self_sg->start[blockIdx.x][1 - rank]`).
        // Writing to `self_sg->start[blockIdx.x][rank]` would dirty the same 128-byte host
        // cache line that the peer GPU's PCIe Posted Write updates, causing a coherence
        // bounce across the CPU root complex on every barrier.
        Signal* peer_sg = (rank == 0) ? sig1 : sig0;
        uint32_t* peer_counter = &peer_sg->start[blockIdx.x][rank];
        uint32_t* self_counter = &self_sg->start[blockIdx.x][1 - rank];
        st_flag_release(peer_counter, epoch);
        while (static_cast<int32_t>(ld_flag_acquire(self_counter) - epoch) < 0) {
        }
        self_sg->flag[blockIdx.x] = epoch;
    }
    __syncthreads();
    *out_epoch = epoch;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <int THREADS = 256>
__device__ __forceinline__ float block_reduce_sum(float val, float* s_warp) {
    constexpr int NUM_WARPS = THREADS / 32;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_sum_f32(val);
    if (lane == 0) {
        s_warp[wid] = val;
    }
    __syncthreads();
    val = (threadIdx.x < NUM_WARPS) ? s_warp[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum_f32(val);
        if (lane == 0) {
            s_warp[0] = val;
        }
    }
    __syncthreads();
    const float total = s_warp[0];
    __syncthreads();
    return total;
}

__global__ void __launch_bounds__(512, 1) tp2_all_reduce_f16_kernel(
    const __half* local_in,
    __half* out,
    __half* __restrict__ s0,
    __half* __restrict__ s1,
    Signal* __restrict__ sig0,
    Signal* __restrict__ sig1,
    int rank_and_flags,
    int num_elems) {
    const int rank = rank_and_flags & 1;
    const bool is_p2p = (rank_and_flags & kRankP2pFlag) != 0;
    Signal* self_sg = (rank == 0) ? sig0 : sig1;
    const bool dma_tx = !is_p2p && ((size_t)num_elems * sizeof(__half) >= kDmaThresholdBytes);
    bool odd = next_comm_bank_odd(self_sg, !dma_tx);

    __half* s0_buf = dma_tx ? s0 : stage_epoch_ptr(s0, self_sg, odd, num_elems);
    __half* s1_buf = dma_tx ? s1 : stage_epoch_ptr(s1, self_sg, odd, num_elems);
    __half* __restrict__ my_s = (rank == 0) ? s0_buf : s1_buf;
    const __half* __restrict__ peer_s = (rank == 0) ? s1_buf : s0_buf;

    const int chunk_elems = (num_elems + 7) >> 3;
    const bool vec8 = ((num_elems & 7) == 0) &&
                      ((((uintptr_t)local_in | (uintptr_t)out | (uintptr_t)my_s | (uintptr_t)peer_s) & 15u) == 0);
    if (!dma_tx) {
        if (vec8) {
            const uint4* local_v = reinterpret_cast<const uint4*>(local_in);
            uint4* my_v = reinterpret_cast<uint4*>(my_s);
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
                st_global_wb_v4(my_v + i, local_v[i]);
            }
        } else {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
                const int base = i << 3;
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    const int idx = base + d;
                    if (idx < num_elems) {
                        my_s[idx] = local_in[idx];
                    }
                }
            }
        }
    }

    uint32_t epoch = 0;
    barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);

    if (vec8) {
        const uint4* local_v = reinterpret_cast<const uint4*>(local_in);
        const uint4* peer_v = reinterpret_cast<const uint4*>(peer_s);
        uint4* out_v = reinterpret_cast<uint4*>(out);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
            const uint4 lv = local_v[i];
            const uint4 pv = peer_v[i];
            const __half* lh = reinterpret_cast<const __half*>(&lv);
            const __half* ph = reinterpret_cast<const __half*>(&pv);
            uint4 ov;
            __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const float fl = __half2float(lh[d]);
                const float fp = __half2float(ph[d]);
                oh[d] = __float2half((rank == 0) ? (fl + fp) : (fp + fl));
            }
            out_v[i] = ov;
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
            const int base = i << 3;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int idx = base + d;
                if (idx < num_elems) {
                    const float fl = __half2float(local_in[idx]);
                    const float fp = __half2float(peer_s[idx]);
                    out[idx] = __float2half((rank == 0) ? (fl + fp) : (fp + fl));
                }
            }
        }
    }
    if (dma_tx) {
        barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);
    }
}

__global__ void __launch_bounds__(512, 1) tp2_all_reduce_rx_chunk_f16_kernel(
    const __half* local_in,
    __half* out,
    const __half* __restrict__ peer_s,
    Signal* __restrict__ sig0,
    Signal* __restrict__ sig1,
    int rank,
    int num_elems,
    int trailing_barrier) {
    Signal* self_sg = (rank == 0) ? sig0 : sig1;
    uint32_t epoch = 0;
    barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);

    const int chunk_elems = (num_elems + 7) >> 3;
    const bool vec8 = ((num_elems & 7) == 0) &&
                      ((((uintptr_t)local_in | (uintptr_t)out | (uintptr_t)peer_s) & 15u) == 0);
    if (vec8) {
        const uint4* local_v = reinterpret_cast<const uint4*>(local_in);
        const uint4* peer_v = reinterpret_cast<const uint4*>(peer_s);
        uint4* out_v = reinterpret_cast<uint4*>(out);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
            const uint4 lv = local_v[i];
            const uint4 pv = peer_v[i];
            const __half* lh = reinterpret_cast<const __half*>(&lv);
            const __half* ph = reinterpret_cast<const __half*>(&pv);
            uint4 ov;
            __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const float fl = __half2float(lh[d]);
                const float fp = __half2float(ph[d]);
                oh[d] = __float2half((rank == 0) ? (fl + fp) : (fp + fl));
            }
            out_v[i] = ov;
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
            const int base = i << 3;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int idx = base + d;
                if (idx < num_elems) {
                    const float fl = __half2float(local_in[idx]);
                    const float fp = __half2float(peer_s[idx]);
                    out[idx] = __float2half((rank == 0) ? (fl + fp) : (fp + fl));
                }
            }
        }
    }
    if (trailing_barrier != 0) {
        barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);
    }
}

template <int THREADS, int MAX_ITERS>
__global__ void __launch_bounds__(THREADS, (THREADS <= 256) ? 2 : 1) tp2_all_reduce_residual_gemma_rms_norm_f16_kernel(
    const __half* local_in,
    __half* ar_out,
    __half* __restrict__ residual,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    __half* __restrict__ out_had64,
    __nv_bfloat16* __restrict__ tap_dst_bf16,
    __half* __restrict__ s0,
    __half* __restrict__ s1,
    Signal* __restrict__ sig0,
    Signal* __restrict__ sig1,
    int rank_and_flags,
    int num_tokens,
    int hidden_size,
    float eps,
    int tap_row_stride,
    int tap_col_offset) {
    const int rank = rank_and_flags & 1;
    const bool is_p2p = (rank_and_flags & kRankP2pFlag) != 0;
    const bool force_dma_tx = (rank_and_flags & kRankForceDmaTxFlag) != 0;
    const bool skip_trailing_barrier = (rank_and_flags & kRankSkipTrailingBarrierFlag) != 0;
    const int num_elems = num_tokens * hidden_size;
    const bool dma_tx = !is_p2p &&
        (force_dma_tx || ((size_t)num_elems * sizeof(__half) >= kDmaThresholdBytes));
    Signal* self_sg = (rank == 0) ? sig0 : sig1;
    bool odd = next_comm_bank_odd(self_sg, !dma_tx);

    __half* s0_buf = dma_tx ? s0 : stage_epoch_ptr(s0, self_sg, odd, num_elems);
    __half* s1_buf = dma_tx ? s1 : stage_epoch_ptr(s1, self_sg, odd, num_elems);
    __half* __restrict__ my_s = (rank == 0) ? s0_buf : s1_buf;
    const __half* __restrict__ peer_s = (rank == 0) ? s1_buf : s0_buf;

    constexpr int VEC_ITERS = (MAX_ITERS + 7) / 8;
    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((((uintptr_t)local_in | (uintptr_t)my_s | (uintptr_t)peer_s |
                         (uintptr_t)residual | (uintptr_t)weight | (uintptr_t)out |
                         (uintptr_t)out_had64 | (uintptr_t)ar_out) & 15u) == 0);
    // When `dma_tx` is active (`>= 64 KiB` on PCIe mapped host memory), Copy-Engine `cudaMemcpyAsync`
    // has already staged all rows into `my_s`, so we run a single RX pass bracketed by two barriers.
    // On P2P VRAM (`is_p2p`), NVLink handles full-duplex TX+RX directly in a single 1-barrier stage.
    const int num_stages = (dma_tx || is_p2p)
        ? 1
        : ((num_tokens > (int)gridDim.x * 12)
               ? 5
               : ((num_tokens > (int)gridDim.x * 4) ? 3 : 1));
    const int stage_rows = (num_tokens + num_stages - 1) / num_stages;

    __shared__ float s_warp[32];

    auto tx_stage = [&](int st) {
        const int rb = st * stage_rows;
        int re = rb + stage_rows;
        if (re > num_tokens) re = num_tokens;
        if (vec8) {
            const int vec_cols = hidden_size >> 3;
            for (int row = rb + (int)blockIdx.x; row < re; row += (int)gridDim.x) {
                const uint4* src_v = reinterpret_cast<const uint4*>(local_in + (size_t)row * hidden_size);
                uint4* dst_v = reinterpret_cast<uint4*>(my_s + (size_t)row * hidden_size);
#pragma unroll
                for (int k = 0; k < VEC_ITERS; ++k) {
                    const int c = threadIdx.x + k * THREADS;
                    if (c < vec_cols) {
                        st_global_wb_v4(dst_v + c, src_v[c]);
                    }
                }
            }
        } else {
            for (int row = rb + (int)blockIdx.x; row < re; row += (int)gridDim.x) {
                const __half* src_r = local_in + (size_t)row * hidden_size;
                __half* dst_r = my_s + (size_t)row * hidden_size;
                for (int c = threadIdx.x; c < hidden_size; c += THREADS) {
                    dst_r[c] = src_r[c];
                }
            }
        }
    };

    if (!dma_tx) {
        tx_stage(0);
    }

    for (int stage = 0; stage < num_stages; ++stage) {
        const int row_begin = stage * stage_rows;
        int row_end = row_begin + stage_rows;
        if (row_end > num_tokens) row_end = num_tokens;

        uint32_t epoch = 0;
        barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);

        // Software-pipeline TX of `stage + 1` onto PCIe Posted Write queues immediately
        // after `stage` barrier release so TX(stage + 1) overlaps in full duplex with
        // RX(stage) non-posted reads across PCIe.
        if (!dma_tx && stage + 1 < num_stages) {
            tx_stage(stage + 1);
        }

        if (vec8) {
            const int vec_cols = hidden_size >> 3;
            const uint4* weight_v = reinterpret_cast<const uint4*>(weight);
            for (int row = row_begin + (int)blockIdx.x; row < row_end; row += (int)gridDim.x) {
                const uint4* local_v = reinterpret_cast<const uint4*>(local_in + (size_t)row * hidden_size);
                const uint4* peer_v = reinterpret_cast<const uint4*>(peer_s + (size_t)row * hidden_size);
                uint4* ar_v = (ar_out != nullptr)
                    ? reinterpret_cast<uint4*>(ar_out + (size_t)row * hidden_size)
                    : nullptr;
                uint4* res_v = reinterpret_cast<uint4*>(residual + (size_t)row * hidden_size);
                uint4* out_v = (out != nullptr)
                    ? reinterpret_cast<uint4*>(out + (size_t)row * hidden_size)
                    : nullptr;
                uint4* out_had64_v = (out_had64 != nullptr)
                    ? reinterpret_cast<uint4*>(out_had64 + (size_t)row * hidden_size)
                    : nullptr;
                __nv_bfloat16* tap_row = (tap_dst_bf16 != nullptr)
                    ? (tap_dst_bf16 + (size_t)row * tap_row_stride + tap_col_offset)
                    : nullptr;

                float v_reg[VEC_ITERS][8];
                float sum_sq = 0.0f;
#pragma unroll
                for (int k = 0; k < VEC_ITERS; ++k) {
                    const int c = threadIdx.x + k * THREADS;
                    if (c < vec_cols) {
                        const uint4 lv = local_v[c];
                        const uint4 pv = peer_v[c];
                        const uint4 rv = res_v[c];
                        const __half* lh = reinterpret_cast<const __half*>(&lv);
                        const __half* ph = reinterpret_cast<const __half*>(&pv);
                        const __half* rh = reinterpret_cast<const __half*>(&rv);
                        uint4 arv, sumv;
                        __half* arh = reinterpret_cast<__half*>(&arv);
                        __half* sh = reinterpret_cast<__half*>(&sumv);
                        const int base_i = c << 3;
#pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            const float lf = __half2float(lh[d]);
                            const float pf = __half2float(ph[d]);
                            const float ar_f = (rank == 0) ? (lf + pf) : (pf + lf);
                            const __half ar_h = __float2half(ar_f);
                            arh[d] = ar_h;
                            const __half res_old = rh[d];
                            const float ar_hf = __half2float(ar_h);
                            const float res_hf = __half2float(res_old);
                            if (tap_row != nullptr) {
                                tap_row[base_i + d] = __float2bfloat16(res_hf + ar_hf);
                            }
                            sh[d] = __hadd(ar_h, res_old);
                            const float v = ar_hf + res_hf;
                            v_reg[k][d] = v;
                            sum_sq += v * v;
                        }
                        if (ar_v != nullptr) {
                            ar_v[c] = arv;
                        }
                        res_v[c] = sumv;
                    }
                }
                sum_sq = block_reduce_sum<THREADS>(sum_sq, s_warp);
                const float inv_rms = rsqrtf(sum_sq / (float)hidden_size + eps);

#pragma unroll
                for (int k = 0; k < VEC_ITERS; ++k) {
                    const int c = threadIdx.x + k * THREADS;
                    if (c < vec_cols) {
                        const uint4 wv = weight_v[c];
                        const __half* wh = reinterpret_cast<const __half*>(&wv);
                        uint4 ov;
                        __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
                        for (int d = 0; d < 8; ++d) {
                            const float v = v_reg[k][d] * inv_rms;
                            const float w = 1.0f + __half2float(wh[d]);
                            oh[d] = __float2half(v * w);
                        }
                        if (out_v != nullptr) {
                            out_v[c] = ov;
                        }
                        if (out_had64_v != nullptr) {
                            out_had64_v[c] = warp34::hadamard64_vec8_f16(ov, (int)threadIdx.x);
                        }
                    }
                }
            }
        } else {
            for (int row = row_begin + (int)blockIdx.x; row < row_end; row += (int)gridDim.x) {
                const __half* local_row = local_in + (size_t)row * hidden_size;
                const __half* peer_row = peer_s + (size_t)row * hidden_size;
                __half* ar_row = (ar_out != nullptr) ? (ar_out + (size_t)row * hidden_size) : nullptr;
                __half* res_row = residual + (size_t)row * hidden_size;
                __half* out_row = out + (size_t)row * hidden_size;
                __nv_bfloat16* tap_row = (tap_dst_bf16 != nullptr)
                    ? (tap_dst_bf16 + (size_t)row * tap_row_stride + tap_col_offset)
                    : nullptr;

                float v_scalar[MAX_ITERS];
                float sum_sq = 0.0f;
#pragma unroll
                for (int k = 0; k < MAX_ITERS; k++) {
                    const int i = threadIdx.x + k * THREADS;
                    if (i < hidden_size) {
                        const float local_f = __half2float(local_row[i]);
                        const float peer_f = __half2float(peer_row[i]);
                        const float ar_f = (rank == 0) ? (local_f + peer_f) : (peer_f + local_f);
                        const __half ar_h = __float2half(ar_f);
                        if (ar_row != nullptr) {
                            ar_row[i] = ar_h;
                        }
                        const __half res_old = res_row[i];
                        if (tap_row != nullptr) {
                            tap_row[i] = __float2bfloat16(__half2float(res_old) + __half2float(ar_h));
                        }
                        const __half sum_h = __hadd(ar_h, res_old);
                        res_row[i] = sum_h;
                        const float v = __half2float(ar_h) + __half2float(res_old);
                        v_scalar[k] = v;
                        sum_sq += v * v;
                    }
                }
                sum_sq = block_reduce_sum<THREADS>(sum_sq, s_warp);
                const float inv_rms = rsqrtf(sum_sq / (float)hidden_size + eps);

#pragma unroll
                for (int k = 0; k < MAX_ITERS; k++) {
                    const int i = threadIdx.x + k * THREADS;
                    if (i < hidden_size) {
                        const float v = v_scalar[k] * inv_rms;
                        const float w = 1.0f + __half2float(weight[i]);
                        out_row[i] = __float2half(v * w);
                    }
                }
            }
        }
        if (dma_tx && !skip_trailing_barrier) {
            barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);
        }
    }
}

inline void launch_tp2_all_reduce_residual_gemma_rms_norm_f16(
    cudaStream_t stream,
    int blocks,
    const __half* local_in,
    __half* ar_out,
    __half* residual,
    const __half* weight,
    __half* out,
    __half* out_had64,
    __nv_bfloat16* tap_dst_bf16,
    __half* stage0,
    __half* stage1,
    Signal* sig0,
    Signal* sig1,
    int rank_and_flags,
    int num_tokens,
    int hidden_size,
    float eps,
    int tap_row_stride,
    int tap_col_offset) {
    if (hidden_size <= 2560) {
        tp2_all_reduce_residual_gemma_rms_norm_f16_kernel<256, 10>
            <<<blocks, 256, 0, stream>>>(
                local_in, ar_out, residual, weight, out, out_had64, tap_dst_bf16,
                stage0, stage1, sig0, sig1, rank_and_flags, num_tokens, hidden_size,
                eps, tap_row_stride, tap_col_offset);
    } else if (hidden_size <= 4096) {
        tp2_all_reduce_residual_gemma_rms_norm_f16_kernel<256, 16>
            <<<blocks, 256, 0, stream>>>(
                local_in, ar_out, residual, weight, out, out_had64, tap_dst_bf16,
                stage0, stage1, sig0, sig1, rank_and_flags, num_tokens, hidden_size,
                eps, tap_row_stride, tap_col_offset);
    } else if (hidden_size <= 5120) {
        tp2_all_reduce_residual_gemma_rms_norm_f16_kernel<512, 10>
            <<<blocks, 512, 0, stream>>>(
                local_in, ar_out, residual, weight, out, out_had64, tap_dst_bf16,
                stage0, stage1, sig0, sig1, rank_and_flags, num_tokens, hidden_size,
                eps, tap_row_stride, tap_col_offset);
    } else {
        tp2_all_reduce_residual_gemma_rms_norm_f16_kernel<512, 12>
            <<<blocks, 512, 0, stream>>>(
                local_in, ar_out, residual, weight, out, out_had64, tap_dst_bf16,
                stage0, stage1, sig0, sig1, rank_and_flags, num_tokens, hidden_size,
                eps, tap_row_stride, tap_col_offset);
    }
}

template <int THREADS, int VEC_ITERS>
__global__ void __launch_bounds__(THREADS, (THREADS <= 256) ? 2 : 1) tp2_all_reduce_sandwich_rms_norm_f16_kernel(
    const __half* local_in,
    __half* ar_out,
    __half* __restrict__ residual,
    const __half* __restrict__ post_weight,
    const __half* __restrict__ next_weight,
    __half* __restrict__ out,
    __half* __restrict__ out_had64,
    __nv_bfloat16* __restrict__ tap_dst_bf16,
    __half* __restrict__ s0,
    __half* __restrict__ s1,
    Signal* __restrict__ sig0,
    Signal* __restrict__ sig1,
    int rank_and_flags,
    int num_tokens,
    int hidden_size,
    float post_eps,
    float next_eps,
    float next_weight_bias,
    int tap_row_stride,
    int tap_col_offset) {
    const int rank = rank_and_flags & 1;
    const bool is_p2p = (rank_and_flags & kRankP2pFlag) != 0;
    const bool force_dma_tx = (rank_and_flags & kRankForceDmaTxFlag) != 0;
    const bool skip_trailing_barrier = (rank_and_flags & kRankSkipTrailingBarrierFlag) != 0;
    const int num_elems = num_tokens * hidden_size;
    const bool dma_tx = !is_p2p &&
        (force_dma_tx || ((size_t)num_elems * sizeof(__half) >= kDmaThresholdBytes));
    Signal* self_sg = (rank == 0) ? sig0 : sig1;
    bool odd = next_comm_bank_odd(self_sg, !dma_tx);

    __half* s0_buf = dma_tx ? s0 : stage_epoch_ptr(s0, self_sg, odd, num_elems);
    __half* s1_buf = dma_tx ? s1 : stage_epoch_ptr(s1, self_sg, odd, num_elems);
    __half* __restrict__ my_s = (rank == 0) ? s0_buf : s1_buf;
    const __half* __restrict__ peer_s = (rank == 0) ? s1_buf : s0_buf;

    const int num_stages = (dma_tx || is_p2p)
        ? 1
        : ((num_tokens > (int)gridDim.x * 12)
               ? 5
               : ((num_tokens > (int)gridDim.x * 4) ? 3 : 1));
    const int stage_rows = (num_tokens + num_stages - 1) / num_stages;
    const int vec_cols = hidden_size >> 3;

    __shared__ float s_warp[32];

    auto tx_stage = [&](int st) {
        const int rb = st * stage_rows;
        int re = rb + stage_rows;
        if (re > num_tokens) re = num_tokens;
        for (int row = rb + (int)blockIdx.x; row < re; row += (int)gridDim.x) {
            const uint4* src_v = reinterpret_cast<const uint4*>(local_in + (size_t)row * hidden_size);
            uint4* dst_v = reinterpret_cast<uint4*>(my_s + (size_t)row * hidden_size);
#pragma unroll
            for (int k = 0; k < VEC_ITERS; ++k) {
                const int c = threadIdx.x + k * THREADS;
                if (c < vec_cols) {
                    st_global_wb_v4(dst_v + c, src_v[c]);
                }
            }
        }
    };

    if (!dma_tx) {
        tx_stage(0);
    }

    const uint4* pw_v = reinterpret_cast<const uint4*>(post_weight);
    const uint4* nw_v = reinterpret_cast<const uint4*>(next_weight);

    for (int stage = 0; stage < num_stages; ++stage) {
        const int row_begin = stage * stage_rows;
        int row_end = row_begin + stage_rows;
        if (row_end > num_tokens) row_end = num_tokens;

        uint32_t epoch = 0;
        barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);

        if (!dma_tx && stage + 1 < num_stages) {
            tx_stage(stage + 1);
        }

        for (int row = row_begin + (int)blockIdx.x; row < row_end; row += (int)gridDim.x) {
            const uint4* local_v = reinterpret_cast<const uint4*>(local_in + (size_t)row * hidden_size);
            const uint4* peer_v = reinterpret_cast<const uint4*>(peer_s + (size_t)row * hidden_size);
            uint4* ar_v = (ar_out != nullptr)
                ? reinterpret_cast<uint4*>(ar_out + (size_t)row * hidden_size)
                : nullptr;
            uint4* res_v = reinterpret_cast<uint4*>(residual + (size_t)row * hidden_size);
            uint4* out_v = (out != nullptr)
                ? reinterpret_cast<uint4*>(out + (size_t)row * hidden_size)
                : nullptr;
            uint4* out_had64_v = (out_had64 != nullptr)
                ? reinterpret_cast<uint4*>(out_had64 + (size_t)row * hidden_size)
                : nullptr;
            __nv_bfloat16* tap_row = (tap_dst_bf16 != nullptr)
                ? (tap_dst_bf16 + (size_t)row * tap_row_stride + tap_col_offset)
                : nullptr;

            float v_reg[VEC_ITERS][8];
            // Pass 1: deterministic TP=2 sum + post-sublayer RMS.
            float sum_sq_post = 0.0f;
#pragma unroll
            for (int k = 0; k < VEC_ITERS; ++k) {
                const int c = threadIdx.x + k * THREADS;
                if (c < vec_cols) {
                    const uint4 lv = local_v[c];
                    const uint4 pv = peer_v[c];
                    const __half* lh = reinterpret_cast<const __half*>(&lv);
                    const __half* ph = reinterpret_cast<const __half*>(&pv);
                    uint4 arv;
                    __half* arh = reinterpret_cast<__half*>(&arv);
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        const float lf = __half2float(lh[d]);
                        const float pf = __half2float(ph[d]);
                        const float ar_f = (rank == 0) ? (lf + pf) : (pf + lf);
                        const __half ar_h = __float2half(ar_f);
                        arh[d] = ar_h;
                        const float xf = __half2float(ar_h);
                        v_reg[k][d] = xf;
                        sum_sq_post += xf * xf;
                    }
                    if (ar_v != nullptr) {
                        ar_v[c] = arv;
                    }
                }
            }
            sum_sq_post = block_reduce_sum<THREADS>(sum_sq_post, s_warp);
            const float inv_rms_post = rsqrtf(sum_sq_post / (float)hidden_size + post_eps);

            // Pass 2: Gemma post-norm + residual add + optional BF16 tap + next pre-norm RMS.
            float sum_sq_next = 0.0f;
#pragma unroll
            for (int k = 0; k < VEC_ITERS; ++k) {
                const int c = threadIdx.x + k * THREADS;
                if (c < vec_cols) {
                    const uint4 pwv = __ldg(&pw_v[c]);
                    const uint4 rv = res_v[c];
                    const __half* pwh = reinterpret_cast<const __half*>(&pwv);
                    const __half* rh = reinterpret_cast<const __half*>(&rv);
                    uint4 sumv;
                    __half* sh = reinterpret_cast<__half*>(&sumv);
                    const int base_i = c << 3;
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        const float pw = 1.0f + __half2float(pwh[d]);
                        const __half normed_post_h = __float2half((v_reg[k][d] * inv_rms_post) * pw);
                        const __half res_old = rh[d];
                        const float v = __half2float(normed_post_h) + __half2float(res_old);
                        sh[d] = __hadd(normed_post_h, res_old);
                        if (tap_row != nullptr) {
                            tap_row[base_i + d] = __float2bfloat16(v);
                        }
                        v_reg[k][d] = v;
                        sum_sq_next += v * v;
                    }
                    res_v[c] = sumv;
                }
            }
            sum_sq_next = block_reduce_sum<THREADS>(sum_sq_next, s_warp);
            const float inv_rms_next = rsqrtf(sum_sq_next / (float)hidden_size + next_eps);

            // Pass 3: next pre-norm + optional H_64 Hadamard rotation.
#pragma unroll
            for (int k = 0; k < VEC_ITERS; ++k) {
                const int c = threadIdx.x + k * THREADS;
                if (c < vec_cols) {
                    const uint4 nwv = __ldg(&nw_v[c]);
                    const __half* nwh = reinterpret_cast<const __half*>(&nwv);
                    uint4 ov;
                    __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        const float nw = (next_weight_bias != 0.0f)
                            ? (next_weight_bias + __half2float(nwh[d]))
                            : __half2float(nwh[d]);
                        oh[d] = __float2half((v_reg[k][d] * inv_rms_next) * nw);
                    }
                    if (out_v != nullptr) {
                        out_v[c] = ov;
                    }
                    if (out_had64_v != nullptr) {
                        out_had64_v[c] = warp34::hadamard64_vec8_f16(ov, (int)threadIdx.x);
                    }
                }
            }
        }
        if (dma_tx && !skip_trailing_barrier) {
            barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);
        }
    }
}

inline void launch_tp2_all_reduce_sandwich_rms_norm_f16(
    cudaStream_t stream,
    int blocks,
    const __half* local_in,
    __half* ar_out,
    __half* residual,
    const __half* post_weight,
    const __half* next_weight,
    __half* out,
    __half* out_had64,
    __nv_bfloat16* tap_dst_bf16,
    __half* stage0,
    __half* stage1,
    Signal* sig0,
    Signal* sig1,
    int rank_and_flags,
    int num_tokens,
    int hidden_size,
    float post_eps,
    float next_eps,
    float next_weight_bias,
    int tap_row_stride,
    int tap_col_offset) {
    if (hidden_size <= 2048) {
        tp2_all_reduce_sandwich_rms_norm_f16_kernel<256, 1>
            <<<blocks, 256, 0, stream>>>(
                local_in, ar_out, residual, post_weight, next_weight, out, out_had64,
                tap_dst_bf16, stage0, stage1, sig0, sig1, rank_and_flags, num_tokens,
                hidden_size, post_eps, next_eps, next_weight_bias, tap_row_stride, tap_col_offset);
    } else if (hidden_size <= 4096) {
        tp2_all_reduce_sandwich_rms_norm_f16_kernel<512, 1>
            <<<blocks, 512, 0, stream>>>(
                local_in, ar_out, residual, post_weight, next_weight, out, out_had64,
                tap_dst_bf16, stage0, stage1, sig0, sig1, rank_and_flags, num_tokens,
                hidden_size, post_eps, next_eps, next_weight_bias, tap_row_stride, tap_col_offset);
    } else {
        tp2_all_reduce_sandwich_rms_norm_f16_kernel<512, 2>
            <<<blocks, 512, 0, stream>>>(
                local_in, ar_out, residual, post_weight, next_weight, out, out_had64,
                tap_dst_bf16, stage0, stage1, sig0, sig1, rank_and_flags, num_tokens,
                hidden_size, post_eps, next_eps, next_weight_bias, tap_row_stride, tap_col_offset);
    }
}

__global__ void __launch_bounds__(512, 1) tp2_all_reduce_bf16_kernel(
    const __nv_bfloat16* local_in,
    __nv_bfloat16* out,
    __nv_bfloat16* __restrict__ s0,
    __nv_bfloat16* __restrict__ s1,
    Signal* __restrict__ sig0,
    Signal* __restrict__ sig1,
    int rank_and_flags,
    int num_elems) {
    const int rank = rank_and_flags & 1;
    const bool is_p2p = (rank_and_flags & kRankP2pFlag) != 0;
    Signal* self_sg = (rank == 0) ? sig0 : sig1;
    const bool dma_tx = !is_p2p && ((size_t)num_elems * sizeof(__nv_bfloat16) >= kDmaThresholdBytes);
    bool odd = next_comm_bank_odd(self_sg, !dma_tx);

    __nv_bfloat16* s0_buf = dma_tx ? s0 : stage_epoch_ptr(s0, self_sg, odd, num_elems);
    __nv_bfloat16* s1_buf = dma_tx ? s1 : stage_epoch_ptr(s1, self_sg, odd, num_elems);
    __nv_bfloat16* __restrict__ my_s = (rank == 0) ? s0_buf : s1_buf;
    const __nv_bfloat16* __restrict__ peer_s = (rank == 0) ? s1_buf : s0_buf;

    const int chunk_elems = (num_elems + 7) >> 3;
    const bool vec8 = ((num_elems & 7) == 0) &&
                      ((((uintptr_t)local_in | (uintptr_t)out | (uintptr_t)my_s | (uintptr_t)peer_s) & 15u) == 0);
    if (!dma_tx) {
        if (vec8) {
            const uint4* local_v = reinterpret_cast<const uint4*>(local_in);
            uint4* my_v = reinterpret_cast<uint4*>(my_s);
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
                st_global_wb_v4(my_v + i, local_v[i]);
            }
        } else {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
                const int base = i << 3;
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    const int idx = base + d;
                    if (idx < num_elems) {
                        my_s[idx] = local_in[idx];
                    }
                }
            }
        }
    }

    uint32_t epoch = 0;
    barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);

    if (vec8) {
        const uint4* local_v = reinterpret_cast<const uint4*>(local_in);
        const uint4* peer_v = reinterpret_cast<const uint4*>(peer_s);
        uint4* out_v = reinterpret_cast<uint4*>(out);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
            const uint4 lv = local_v[i];
            const uint4 pv = peer_v[i];
            const __nv_bfloat16* lb = reinterpret_cast<const __nv_bfloat16*>(&lv);
            const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&pv);
            uint4 ov;
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const float fl = __bfloat162float(lb[d]);
                const float fp = __bfloat162float(pb[d]);
                ob[d] = __float2bfloat16((rank == 0) ? (fl + fp) : (fp + fl));
            }
            out_v[i] = ov;
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
            const int base = i << 3;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int idx = base + d;
                if (idx < num_elems) {
                    const float fl = __bfloat162float(local_in[idx]);
                    const float fp = __bfloat162float(peer_s[idx]);
                    out[idx] = __float2bfloat16((rank == 0) ? (fl + fp) : (fp + fl));
                }
            }
        }
    }
    if (dma_tx) {
        barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);
    }
}

__global__ void __launch_bounds__(512, 1) tp2_all_reduce_f32_kernel(
    const float* local_in,
    float* out,
    float* s0,
    float* s1,
    Signal* sig0,
    Signal* sig1,
    int rank_and_flags,
    int num_elems) {
    const int rank = rank_and_flags & 1;
    const bool is_p2p = (rank_and_flags & kRankP2pFlag) != 0;
    Signal* self_sg = (rank == 0) ? sig0 : sig1;
    const bool dma_tx = !is_p2p && ((size_t)num_elems * sizeof(float) >= kDmaThresholdBytes);
    bool odd = next_comm_bank_odd(self_sg, !dma_tx);

    float* s0_buf = dma_tx ? s0 : stage_epoch_ptr(s0, self_sg, odd, num_elems);
    float* s1_buf = dma_tx ? s1 : stage_epoch_ptr(s1, self_sg, odd, num_elems);
    float* my_s = (rank == 0) ? s0_buf : s1_buf;
    const float* peer_s = (rank == 0) ? s1_buf : s0_buf;

    const int chunk_elems = (num_elems + 3) >> 2;
    const bool vec4 = ((num_elems & 3) == 0) &&
                      ((((uintptr_t)local_in | (uintptr_t)out | (uintptr_t)my_s | (uintptr_t)peer_s) & 15u) == 0);
    if (!dma_tx) {
        if (vec4) {
            const uint4* local_v = reinterpret_cast<const uint4*>(local_in);
            uint4* my_v = reinterpret_cast<uint4*>(my_s);
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
                st_global_wb_v4(my_v + i, local_v[i]);
            }
        } else {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
                const int base = i << 2;
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const int idx = base + d;
                    if (idx < num_elems) {
                        my_s[idx] = local_in[idx];
                    }
                }
            }
        }
    }

    uint32_t epoch = 0;
    barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);

    if (vec4) {
        const uint4* local_v = reinterpret_cast<const uint4*>(local_in);
        const uint4* peer_v = reinterpret_cast<const uint4*>(peer_s);
        uint4* out_v = reinterpret_cast<uint4*>(out);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
            const uint4 lv = local_v[i];
            const uint4 pv = peer_v[i];
            const float* lf = reinterpret_cast<const float*>(&lv);
            const float* pf = reinterpret_cast<const float*>(&pv);
            uint4 ov;
            float* of = reinterpret_cast<float*>(&ov);
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                of[d] = (rank == 0) ? (lf[d] + pf[d]) : (pf[d] + lf[d]);
            }
            out_v[i] = ov;
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
            const int base = i << 2;
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int idx = base + d;
                if (idx < num_elems) {
                    const float lf = local_in[idx];
                    const float pf = peer_s[idx];
                    out[idx] = (rank == 0) ? (lf + pf) : (pf + lf);
                }
            }
        }
    }
    if (dma_tx) {
        barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);
    }
}

__global__ void __launch_bounds__(256, 1) tp2_broadcast_i32_kernel(
    const int32_t* __restrict__ src_rank0,
    int32_t* __restrict__ out,
    int32_t* s0,
    int32_t* s1,
    Signal* sig0,
    Signal* sig1,
    int rank,
    int num_elems) {
    (void)s1;
    Signal* self_sg = (rank == 0) ? sig0 : sig1;
    bool odd = next_comm_bank_odd(self_sg);
    int32_t* s0_buf = small_epoch_ptr(s0, sig0, odd, num_elems);

    if (rank == 0) {
        for (int i = threadIdx.x; i < num_elems; i += blockDim.x) {
            s0_buf[i] = src_rank0[i];
        }
    }

    uint32_t epoch = 0;
    barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);

    for (int i = threadIdx.x; i < num_elems; i += blockDim.x) {
        out[i] = s0_buf[i];
    }
}

struct Top1Pair {
    float   val;
    int32_t id;
};

__global__ void __launch_bounds__(256, 1) tp2_all_gather_top1_f32_i32_kernel(
    const float* __restrict__ local_max_val,
    const int32_t* __restrict__ local_max_id,
    float* __restrict__ global_max_val,
    int32_t* __restrict__ global_max_id,
    Top1Pair* s0,
    Top1Pair* s1,
    Signal* sig0,
    Signal* sig1,
    int rank,
    int num_rows) {
    Signal* self_sg = (rank == 0) ? sig0 : sig1;
    bool odd = next_comm_bank_odd(self_sg);

    Top1Pair* s0_buf = small_epoch_ptr(s0, sig0, odd, num_rows);
    Top1Pair* s1_buf = small_epoch_ptr(s1, sig1, odd, num_rows);
    Top1Pair* my_s = (rank == 0) ? s0_buf : s1_buf;

    for (int i = threadIdx.x; i < num_rows; i += blockDim.x) {
        my_s[i] = Top1Pair{local_max_val[i], local_max_id[i]};
    }

    uint32_t epoch = 0;
    barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);

    for (int i = threadIdx.x; i < num_rows; i += blockDim.x) {
        Top1Pair p0 = s0_buf[i];
        Top1Pair p1 = s1_buf[i];
        // Deterministic tie-break: lower token ID wins on exact float equality
        bool take0 = (p0.val > p1.val) || (p0.val == p1.val && p0.id <= p1.id);
        global_max_val[i] = take0 ? p0.val : p1.val;
        global_max_id[i] = take0 ? p0.id : p1.id;
    }
}

__global__ void __launch_bounds__(256, 1) tp2_all_gather_topk_f32_i32_kernel(
    const float* local_vals, const int32_t* local_ids,
    float* global_vals, int32_t* global_ids,
    Top1Pair* s0, Top1Pair* s1, Signal* sig0, Signal* sig1,
    int rank, int num_rows, int k) {
    const int num_elems = num_rows * k;
    Signal* self_sg = (rank == 0) ? sig0 : sig1;
    bool odd = next_comm_bank_odd(self_sg);
    Top1Pair* s0_buf = small_epoch_ptr(s0, sig0, odd, num_elems);
    Top1Pair* s1_buf = small_epoch_ptr(s1, sig1, odd, num_elems);
    Top1Pair* my_s = (rank == 0) ? s0_buf : s1_buf;
    for (int i = threadIdx.x; i < num_elems; i += blockDim.x) {
        my_s[i] = Top1Pair{local_vals[i], local_ids[i]};
    }
    uint32_t epoch = 0;
    barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);
    for (int row = threadIdx.x; row < num_rows; row += blockDim.x) {
        const Top1Pair* r0 = s0_buf + (size_t)row * k;
        const Top1Pair* r1 = s1_buf + (size_t)row * k;
        float* out_v = global_vals + (size_t)row * k;
        int32_t* out_i = global_ids + (size_t)row * k;
        int i0 = 0, i1 = 0;
        for (int j = 0; j < k; ++j) {
            const Top1Pair p0 = r0[i0];
            const Top1Pair p1 = r1[i1];
            if (!isfinite(p0.val) || !isfinite(p1.val) || p0.id < 0 || p1.id < 0) {
                out_v[j] = NAN;
                out_i[j] = -1;
                continue;
            }
            const bool take0 = (p0.val > p1.val) || (p0.val == p1.val && p0.id <= p1.id);
            out_v[j] = take0 ? p0.val : p1.val;
            out_i[j] = take0 ? p0.id : p1.id;
            if (take0) ++i0; else ++i1;
        }
    }
}

__global__ void __launch_bounds__(512, 1) tp2_all_reduce_hc_combine_tap_f16_kernel(
    const __half* residual_in, const __half* local_in, __half* ar_out,
    const float* inject_weights, const __half* ple_delta, __half* residual_out,
    __nv_bfloat16* tap_bf16_out, const uint8_t* valid_token_mask,
    __half* s0, __half* s1, Signal* sig0, Signal* sig1,
    int rank_and_flags, int num_tokens, int hc_count, int hidden_size,
    int tap_stride_elems, int tap_offset_elems) {
    const int rank = rank_and_flags & 1;
    const bool is_p2p = (rank_and_flags & kRankP2pFlag) != 0;
    const int num_elems = num_tokens * hidden_size;
    const bool dma_tx = !is_p2p && ((size_t)num_elems * sizeof(__half) >= kDmaThresholdBytes);
    Signal* self_sg = (rank == 0) ? sig0 : sig1;
    bool odd = next_comm_bank_odd(self_sg, !dma_tx);
    __half* s0_buf = dma_tx ? s0 : stage_epoch_ptr(s0, self_sg, odd, num_elems);
    __half* s1_buf = dma_tx ? s1 : stage_epoch_ptr(s1, self_sg, odd, num_elems);
    __half* my_s = (rank == 0) ? s0_buf : s1_buf;
    const __half* peer_s = (rank == 0) ? s1_buf : s0_buf;
    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((((uintptr_t)residual_in | (uintptr_t)local_in | (uintptr_t)ar_out |
                         (uintptr_t)ple_delta | (uintptr_t)residual_out | (uintptr_t)my_s |
                         (uintptr_t)peer_s) & 15u) == 0);
    if (!dma_tx) {
        if (vec8) {
            const int vec_cols = hidden_size >> 3;
            for (int tok = blockIdx.x; tok < num_tokens; tok += gridDim.x) {
                const uint4* src_v = reinterpret_cast<const uint4*>(local_in + (size_t)tok * hidden_size);
                uint4* dst_v = reinterpret_cast<uint4*>(my_s + (size_t)tok * hidden_size);
                for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
                    st_global_wb_v4(dst_v + c, src_v[c]);
                }
            }
        } else {
            for (int tok = blockIdx.x; tok < num_tokens; tok += gridDim.x) {
                const size_t roff = (size_t)tok * hidden_size;
                for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
                    my_s[roff + d] = local_in[roff + d];
                }
            }
        }
    }
    uint32_t epoch = 0;
    barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    for (int tok = blockIdx.x; tok < num_tokens; tok += gridDim.x) {
        if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) continue;
        const size_t base = (size_t)tok * hc_count * hidden_size;
        const __half* res_in_tok = residual_in + base;
        __half* res_out_tok = residual_out + base;
        const __half* ple_tok = (ple_delta != nullptr) ? (ple_delta + base) : nullptr;
        const float* inj_tok = inject_weights + (size_t)tok * hc_count;
        const __half* loc_row = local_in + (size_t)tok * hidden_size;
        const __half* peer_row = peer_s + (size_t)tok * hidden_size;
        __half* ar_row = (ar_out != nullptr) ? (ar_out + (size_t)tok * hidden_size) : nullptr;
        __nv_bfloat16* tap_row = (tap_bf16_out != nullptr)
            ? (tap_bf16_out + (size_t)tok * tap_stride_elems + tap_offset_elems)
            : nullptr;
        if (vec8) {
            const int vec_cols = hidden_size >> 3;
            const uint4* loc_v = reinterpret_cast<const uint4*>(loc_row);
            const uint4* peer_v = reinterpret_cast<const uint4*>(peer_row);
            uint4* ar_v = (ar_row != nullptr) ? reinterpret_cast<uint4*>(ar_row) : nullptr;
            const bool tap_vec8 = (tap_row != nullptr) && ((((uintptr_t)tap_row) & 15u) == 0);
            for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
                const uint4 lv = loc_v[c];
                const uint4 pv = peer_v[c];
                const __half* lh = reinterpret_cast<const __half*>(&lv);
                const __half* ph = reinterpret_cast<const __half*>(&pv);
                uint4 arv;
                __half* arh = reinterpret_cast<__half*>(&arv);
                float y0, y1, y2, y3, y4, y5, y6, y7;
                float ts0 = 0.0f, ts1 = 0.0f, ts2 = 0.0f, ts3 = 0.0f;
                float ts4 = 0.0f, ts5 = 0.0f, ts6 = 0.0f, ts7 = 0.0f;
                {
                    const __half a0 = __float2half((rank == 0) ? (__half2float(lh[0]) + __half2float(ph[0])) : (__half2float(ph[0]) + __half2float(lh[0])));
                    const __half a1 = __float2half((rank == 0) ? (__half2float(lh[1]) + __half2float(ph[1])) : (__half2float(ph[1]) + __half2float(lh[1])));
                    const __half a2 = __float2half((rank == 0) ? (__half2float(lh[2]) + __half2float(ph[2])) : (__half2float(ph[2]) + __half2float(lh[2])));
                    const __half a3 = __float2half((rank == 0) ? (__half2float(lh[3]) + __half2float(ph[3])) : (__half2float(ph[3]) + __half2float(lh[3])));
                    const __half a4 = __float2half((rank == 0) ? (__half2float(lh[4]) + __half2float(ph[4])) : (__half2float(ph[4]) + __half2float(lh[4])));
                    const __half a5 = __float2half((rank == 0) ? (__half2float(lh[5]) + __half2float(ph[5])) : (__half2float(ph[5]) + __half2float(lh[5])));
                    const __half a6 = __float2half((rank == 0) ? (__half2float(lh[6]) + __half2float(ph[6])) : (__half2float(ph[6]) + __half2float(lh[6])));
                    const __half a7 = __float2half((rank == 0) ? (__half2float(lh[7]) + __half2float(ph[7])) : (__half2float(ph[7]) + __half2float(lh[7])));
                    arh[0] = a0; arh[1] = a1; arh[2] = a2; arh[3] = a3;
                    arh[4] = a4; arh[5] = a5; arh[6] = a6; arh[7] = a7;
                    y0 = __half2float(a0); y1 = __half2float(a1); y2 = __half2float(a2); y3 = __half2float(a3);
                    y4 = __half2float(a4); y5 = __half2float(a5); y6 = __half2float(a6); y7 = __half2float(a7);
                }
                if (ar_v != nullptr) ar_v[c] = arv;
                for (int s = 0; s < hc_count; ++s) {
                    const float inj_s = inj_tok[s];
                    const uint4* rin_v = reinterpret_cast<const uint4*>(res_in_tok + (size_t)s * hidden_size);
                    uint4* rout_v = reinterpret_cast<uint4*>(res_out_tok + (size_t)s * hidden_size);
                    const uint4 rv = rin_v[c];
                    const __half* rh = reinterpret_cast<const __half*>(&rv);
                    uint4 pv_ple = make_uint4(0, 0, 0, 0);
                    if (ple_tok != nullptr) {
                        pv_ple = reinterpret_cast<const uint4*>(ple_tok + (size_t)s * hidden_size)[c];
                    }
                    const __half* plh = reinterpret_cast<const __half*>(&pv_ple);
                    uint4 outv;
                    __half* outh = reinterpret_cast<__half*>(&outv);
                    #define HC_ELEM(J, YJ, TSJ) do { \
                        float val = __half2float(rh[J]) + inj_s * (YJ); \
                        if (ple_tok != nullptr) val += __half2float(plh[J]); \
                        const __half out_h = __float2half(val); \
                        outh[J] = out_h; \
                        if (tap_row != nullptr) (TSJ) += __half2float(out_h); \
                    } while (0)
                    HC_ELEM(0, y0, ts0); HC_ELEM(1, y1, ts1); HC_ELEM(2, y2, ts2); HC_ELEM(3, y3, ts3);
                    HC_ELEM(4, y4, ts4); HC_ELEM(5, y5, ts5); HC_ELEM(6, y6, ts6); HC_ELEM(7, y7, ts7);
                    #undef HC_ELEM
                    rout_v[c] = outv;
                }
                if (tap_row != nullptr) {
                    if (tap_vec8) {
                        uint4 tv;
                        __nv_bfloat16* th = reinterpret_cast<__nv_bfloat16*>(&tv);
                        th[0] = __float2bfloat16_rn(ts0 * inv_hc);
                        th[1] = __float2bfloat16_rn(ts1 * inv_hc);
                        th[2] = __float2bfloat16_rn(ts2 * inv_hc);
                        th[3] = __float2bfloat16_rn(ts3 * inv_hc);
                        th[4] = __float2bfloat16_rn(ts4 * inv_hc);
                        th[5] = __float2bfloat16_rn(ts5 * inv_hc);
                        th[6] = __float2bfloat16_rn(ts6 * inv_hc);
                        th[7] = __float2bfloat16_rn(ts7 * inv_hc);
                        reinterpret_cast<uint4*>(tap_row)[c] = tv;
                    } else {
                        const int d_base = c << 3;
                        tap_row[d_base + 0] = __float2bfloat16_rn(ts0 * inv_hc);
                        tap_row[d_base + 1] = __float2bfloat16_rn(ts1 * inv_hc);
                        tap_row[d_base + 2] = __float2bfloat16_rn(ts2 * inv_hc);
                        tap_row[d_base + 3] = __float2bfloat16_rn(ts3 * inv_hc);
                        tap_row[d_base + 4] = __float2bfloat16_rn(ts4 * inv_hc);
                        tap_row[d_base + 5] = __float2bfloat16_rn(ts5 * inv_hc);
                        tap_row[d_base + 6] = __float2bfloat16_rn(ts6 * inv_hc);
                        tap_row[d_base + 7] = __float2bfloat16_rn(ts7 * inv_hc);
                    }
                }
            }
        } else {
            for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
                const float lf = __half2float(loc_row[d]);
                const float pf = __half2float(peer_row[d]);
                const __half ar_h = __float2half((rank == 0) ? (lf + pf) : (pf + lf));
                if (ar_row != nullptr) ar_row[d] = ar_h;
                const float y = __half2float(ar_h);
                float tap_sum = 0.0f;
                for (int s = 0; s < hc_count; ++s) {
                    const size_t idx = (size_t)s * hidden_size + d;
                    float val = __half2float(res_in_tok[idx]) + inj_tok[s] * y;
                    if (ple_tok != nullptr) val += __half2float(ple_tok[idx]);
                    const __half out_h = __float2half(val);
                    res_out_tok[idx] = out_h;
                    if (tap_row != nullptr) tap_sum += __half2float(out_h);
                }
                if (tap_row != nullptr) tap_row[d] = __float2bfloat16_rn(tap_sum * inv_hc);
            }
        }
    }
    if (dma_tx) {
        barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);
    }
}

__global__ void __launch_bounds__(512, 1) tp2_gather_vocab_f16_kernel(
    const __half* __restrict__ local_in,
    __half* __restrict__ rank0_full_out,
    __half* __restrict__ s1,
    Signal* __restrict__ sig0,
    Signal* __restrict__ sig1,
    int rank,
    int num_rows,
    int local_vocab_size) {
    const int num_elems = num_rows * local_vocab_size;
    Signal* self_sg = (rank == 0) ? sig0 : sig1;
    bool odd = next_comm_bank_odd(self_sg);
    __half* s1_buf = stage_epoch_ptr(s1, self_sg, odd, num_elems);
    const int full_vocab = local_vocab_size * 2;

    const int chunk_elems = (num_elems + 7) >> 3;
    const bool vec8 = ((local_vocab_size & 7) == 0) &&
                      ((((uintptr_t)local_in | (uintptr_t)s1_buf | (uintptr_t)rank0_full_out) & 15u) == 0);
    if (vec8) {
        const int vec_vocab = local_vocab_size >> 3;
        const int vec_full = full_vocab >> 3;
        const uint4* in_v = reinterpret_cast<const uint4*>(local_in);
        uint4* s1_v = reinterpret_cast<uint4*>(s1_buf);
        uint4* out_v = reinterpret_cast<uint4*>(rank0_full_out);
        if (rank == 1) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
                st_global_wb_v4(&s1_v[i], in_v[i]);
            }
        } else {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
                const int row = i / vec_vocab;
                const int col = i - row * vec_vocab;
                out_v[(size_t)row * vec_full + col] = in_v[i];
            }
        }
    } else if (rank == 1) {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
            const int base = i << 3;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int idx = base + d;
                if (idx < num_elems) {
                    s1_buf[idx] = local_in[idx];
                }
            }
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
            const int base = i << 3;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int idx = base + d;
                if (idx < num_elems) {
                    const int row = idx / local_vocab_size;
                    const int col = idx - row * local_vocab_size;
                    rank0_full_out[(size_t)row * full_vocab + col] = local_in[idx];
                }
            }
        }
    }

    uint32_t epoch = 0;
    barrier_epoch_release(sig0, sig1, self_sg, rank, &epoch);

    if (rank == 0) {
        if (vec8) {
            const int vec_vocab = local_vocab_size >> 3;
            const int vec_full = full_vocab >> 3;
            const uint4* s1_v = reinterpret_cast<const uint4*>(s1_buf);
            uint4* out_v = reinterpret_cast<uint4*>(rank0_full_out);
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
                const int row = i / vec_vocab;
                const int col = i - row * vec_vocab;
                out_v[(size_t)row * vec_full + vec_vocab + col] = s1_v[i];
            }
        } else {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunk_elems; i += gridDim.x * blockDim.x) {
                const int base = i << 3;
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    const int idx = base + d;
                    if (idx < num_elems) {
                        const int row = idx / local_vocab_size;
                        const int col = idx - row * local_vocab_size;
                        rank0_full_out[(size_t)row * full_vocab + local_vocab_size + col] = s1_buf[idx];
                    }
                }
            }
        }
    }
}

struct Tp4Ptrs {
    void* s[4];
    Signal* sig[4];
};

__device__ __forceinline__ Signal* tp4_select_sig(const Tp4Ptrs& ptrs, int r) {
    return (r == 0) ? ptrs.sig[0] : ((r == 1) ? ptrs.sig[1] : ((r == 2) ? ptrs.sig[2] : ptrs.sig[3]));
}

template <typename T>
__device__ __forceinline__ T* tp4_select_ptr(T* s0, T* s1, T* s2, T* s3, int r) {
    return (r == 0) ? s0 : ((r == 1) ? s1 : ((r == 2) ? s2 : s3));
}

__device__ __forceinline__ void barrier_tp4_epoch_release(
    const Tp4Ptrs& ptrs,
    Signal* self_sg,
    int rank,
    uint32_t* out_epoch) {
    __syncthreads();
    uint32_t epoch = self_sg->flag[blockIdx.x] + 1;
    if (threadIdx.x == 0) {
        if (rank != 0) st_flag_release(&ptrs.sig[0]->start[blockIdx.x][rank], epoch);
        if (rank != 1) st_flag_release(&ptrs.sig[1]->start[blockIdx.x][rank], epoch);
        if (rank != 2) st_flag_release(&ptrs.sig[2]->start[blockIdx.x][rank], epoch);
        if (rank != 3) st_flag_release(&ptrs.sig[3]->start[blockIdx.x][rank], epoch);
        if (rank != 0) {
            uint32_t* c0 = &self_sg->start[blockIdx.x][0];
            while (static_cast<int32_t>(ld_flag_acquire(c0) - epoch) < 0) {}
        }
        if (rank != 1) {
            uint32_t* c1 = &self_sg->start[blockIdx.x][1];
            while (static_cast<int32_t>(ld_flag_acquire(c1) - epoch) < 0) {}
        }
        if (rank != 2) {
            uint32_t* c2 = &self_sg->start[blockIdx.x][2];
            while (static_cast<int32_t>(ld_flag_acquire(c2) - epoch) < 0) {}
        }
        if (rank != 3) {
            uint32_t* c3 = &self_sg->start[blockIdx.x][3];
            while (static_cast<int32_t>(ld_flag_acquire(c3) - epoch) < 0) {}
        }
        self_sg->flag[blockIdx.x] = epoch;
    }
    __syncthreads();
    *out_epoch = epoch;
}

__global__ void __launch_bounds__(512, 1) tp4_all_reduce_f16_kernel(
    const __half* local_in,
    __half* out,
    Tp4Ptrs ptrs,
    int rank,
    int num_elems) {
    Signal* self_sg = tp4_select_sig(ptrs, rank);
    bool odd = next_comm_bank_odd(self_sg);

    __half* s0_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[0]), self_sg, odd, num_elems);
    __half* s1_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[1]), self_sg, odd, num_elems);
    __half* s2_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[2]), self_sg, odd, num_elems);
    __half* s3_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[3]), self_sg, odd, num_elems);
    __half* __restrict__ my_s = tp4_select_ptr(s0_buf, s1_buf, s2_buf, s3_buf, rank);

    const bool vec8 = ((num_elems & 7) == 0) &&
                      ((((uintptr_t)local_in | (uintptr_t)out | (uintptr_t)s0_buf |
                         (uintptr_t)s1_buf | (uintptr_t)s2_buf | (uintptr_t)s3_buf) & 15u) == 0);
    if (vec8) {
        const int vec_elems = num_elems >> 3;
        const uint4* local_v = reinterpret_cast<const uint4*>(local_in);
        uint4* my_v = reinterpret_cast<uint4*>(my_s);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vec_elems; i += gridDim.x * blockDim.x) {
            my_v[i] = local_v[i];
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elems; i += gridDim.x * blockDim.x) {
            my_s[i] = local_in[i];
        }
    }

    uint32_t epoch = 0;
    barrier_tp4_epoch_release(ptrs, self_sg, rank, &epoch);

    if (vec8) {
        const int vec_elems = num_elems >> 3;
        const uint4* local_v = reinterpret_cast<const uint4*>(local_in);
        const uint4* s0_v = reinterpret_cast<const uint4*>(s0_buf);
        const uint4* s1_v = reinterpret_cast<const uint4*>(s1_buf);
        const uint4* s2_v = reinterpret_cast<const uint4*>(s2_buf);
        const uint4* s3_v = reinterpret_cast<const uint4*>(s3_buf);
        uint4* out_v = reinterpret_cast<uint4*>(out);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vec_elems; i += gridDim.x * blockDim.x) {
            const uint4 lv = local_v[i];
            const uint4 v0 = (rank == 0) ? lv : s0_v[i];
            const uint4 v1 = (rank == 1) ? lv : s1_v[i];
            const uint4 v2 = (rank == 2) ? lv : s2_v[i];
            const uint4 v3 = (rank == 3) ? lv : s3_v[i];
            const __half* h0 = reinterpret_cast<const __half*>(&v0);
            const __half* h1 = reinterpret_cast<const __half*>(&v1);
            const __half* h2 = reinterpret_cast<const __half*>(&v2);
            const __half* h3 = reinterpret_cast<const __half*>(&v3);
            uint4 ov;
            __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const float f0 = __half2float(h0[d]);
                const float f1 = __half2float(h1[d]);
                const float f2 = __half2float(h2[d]);
                const float f3 = __half2float(h3[d]);
                oh[d] = __float2half((f0 + f1) + (f2 + f3));
            }
            out_v[i] = ov;
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elems; i += gridDim.x * blockDim.x) {
            const float lf = __half2float(local_in[i]);
            const float f0 = (rank == 0) ? lf : __half2float(s0_buf[i]);
            const float f1 = (rank == 1) ? lf : __half2float(s1_buf[i]);
            const float f2 = (rank == 2) ? lf : __half2float(s2_buf[i]);
            const float f3 = (rank == 3) ? lf : __half2float(s3_buf[i]);
            out[i] = __float2half((f0 + f1) + (f2 + f3));
        }
    }
}

template <int THREADS, int MAX_ITERS>
__global__ void __launch_bounds__(THREADS, (THREADS <= 256) ? 2 : 1) tp4_all_reduce_residual_gemma_rms_norm_f16_kernel(
    const __half* local_in,
    __half* ar_out,
    __half* __restrict__ residual,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    __half* __restrict__ out_had64,
    __nv_bfloat16* __restrict__ tap_dst_bf16,
    Tp4Ptrs ptrs,
    int rank,
    int num_tokens,
    int hidden_size,
    float eps,
    int tap_row_stride,
    int tap_col_offset) {
    const int num_elems = num_tokens * hidden_size;
    Signal* self_sg = tp4_select_sig(ptrs, rank);
    bool odd = next_comm_bank_odd(self_sg);

    __half* s0_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[0]), self_sg, odd, num_elems);
    __half* s1_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[1]), self_sg, odd, num_elems);
    __half* s2_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[2]), self_sg, odd, num_elems);
    __half* s3_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[3]), self_sg, odd, num_elems);
    __half* __restrict__ my_s = tp4_select_ptr(s0_buf, s1_buf, s2_buf, s3_buf, rank);

    constexpr int VEC_ITERS = (MAX_ITERS + 7) / 8;
    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((((uintptr_t)local_in | (uintptr_t)s0_buf | (uintptr_t)s1_buf |
                         (uintptr_t)s2_buf | (uintptr_t)s3_buf |
                         (uintptr_t)residual | (uintptr_t)weight | (uintptr_t)out |
                         (uintptr_t)out_had64 | (uintptr_t)ar_out) & 15u) == 0);

    __shared__ float s_warp[32];

    if (vec8) {
        const int vec_cols = hidden_size >> 3;
        for (int row = (int)blockIdx.x; row < num_tokens; row += (int)gridDim.x) {
            const uint4* src_v = reinterpret_cast<const uint4*>(local_in + (size_t)row * hidden_size);
            uint4* dst_v = reinterpret_cast<uint4*>(my_s + (size_t)row * hidden_size);
#pragma unroll
            for (int k = 0; k < VEC_ITERS; ++k) {
                const int c = threadIdx.x + k * THREADS;
                if (c < vec_cols) {
                    dst_v[c] = src_v[c];
                }
            }
        }
    } else {
        for (int row = (int)blockIdx.x; row < num_tokens; row += (int)gridDim.x) {
            const __half* src_r = local_in + (size_t)row * hidden_size;
            __half* dst_r = my_s + (size_t)row * hidden_size;
            for (int c = threadIdx.x; c < hidden_size; c += THREADS) {
                dst_r[c] = src_r[c];
            }
        }
    }

    uint32_t epoch = 0;
    barrier_tp4_epoch_release(ptrs, self_sg, rank, &epoch);

    if (vec8) {
        const int vec_cols = hidden_size >> 3;
        const uint4* weight_v = reinterpret_cast<const uint4*>(weight);
        for (int row = (int)blockIdx.x; row < num_tokens; row += (int)gridDim.x) {
            const uint4* local_v = reinterpret_cast<const uint4*>(local_in + (size_t)row * hidden_size);
            const uint4* s0_v = reinterpret_cast<const uint4*>(s0_buf + (size_t)row * hidden_size);
            const uint4* s1_v = reinterpret_cast<const uint4*>(s1_buf + (size_t)row * hidden_size);
            const uint4* s2_v = reinterpret_cast<const uint4*>(s2_buf + (size_t)row * hidden_size);
            const uint4* s3_v = reinterpret_cast<const uint4*>(s3_buf + (size_t)row * hidden_size);
            uint4* ar_v = (ar_out != nullptr)
                ? reinterpret_cast<uint4*>(ar_out + (size_t)row * hidden_size)
                : nullptr;
            uint4* res_v = reinterpret_cast<uint4*>(residual + (size_t)row * hidden_size);
            uint4* out_v = (out != nullptr)
                ? reinterpret_cast<uint4*>(out + (size_t)row * hidden_size)
                : nullptr;
            uint4* out_had_v = (out_had64 != nullptr)
                ? reinterpret_cast<uint4*>(out_had64 + (size_t)row * hidden_size)
                : nullptr;
            __nv_bfloat16* tap_row = (tap_dst_bf16 != nullptr)
                ? (tap_dst_bf16 + (size_t)row * tap_row_stride + tap_col_offset)
                : nullptr;

            float v_reg[VEC_ITERS][8];
            float sum_sq = 0.0f;
#pragma unroll
            for (int k = 0; k < VEC_ITERS; ++k) {
                const int c = threadIdx.x + k * THREADS;
                if (c < vec_cols) {
                    const uint4 lv = local_v[c];
                    const uint4 v0 = (rank == 0) ? lv : s0_v[c];
                    const uint4 v1 = (rank == 1) ? lv : s1_v[c];
                    const uint4 v2 = (rank == 2) ? lv : s2_v[c];
                    const uint4 v3 = (rank == 3) ? lv : s3_v[c];
                    const uint4 rv = res_v[c];
                    const __half* h0 = reinterpret_cast<const __half*>(&v0);
                    const __half* h1 = reinterpret_cast<const __half*>(&v1);
                    const __half* h2 = reinterpret_cast<const __half*>(&v2);
                    const __half* h3 = reinterpret_cast<const __half*>(&v3);
                    const __half* rh = reinterpret_cast<const __half*>(&rv);
                    uint4 arv, sumv;
                    __half* arh = reinterpret_cast<__half*>(&arv);
                    __half* sh = reinterpret_cast<__half*>(&sumv);
                    const int base_i = c << 3;
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        const float f0 = __half2float(h0[d]);
                        const float f1 = __half2float(h1[d]);
                        const float f2 = __half2float(h2[d]);
                        const float f3 = __half2float(h3[d]);
                        const float ar_f = (f0 + f1) + (f2 + f3);
                        const __half ar_h = __float2half(ar_f);
                        arh[d] = ar_h;
                        const __half res_old = rh[d];
                        const float ar_hf = __half2float(ar_h);
                        const float res_hf = __half2float(res_old);
                        if (tap_row != nullptr) {
                            tap_row[base_i + d] = __float2bfloat16(res_hf + ar_hf);
                        }
                        sh[d] = __hadd(ar_h, res_old);
                        const float v = ar_hf + res_hf;
                        v_reg[k][d] = v;
                        sum_sq += v * v;
                    }
                    if (ar_v != nullptr) {
                        ar_v[c] = arv;
                    }
                    res_v[c] = sumv;
                }
            }
            sum_sq = block_reduce_sum<THREADS>(sum_sq, s_warp);
            const float inv_rms = rsqrtf(sum_sq / (float)hidden_size + eps);

#pragma unroll
            for (int k = 0; k < VEC_ITERS; ++k) {
                const int c = threadIdx.x + k * THREADS;
                if (c < vec_cols) {
                    const uint4 wv = weight_v[c];
                    const __half* wh = reinterpret_cast<const __half*>(&wv);
                    uint4 ov;
                    __half* oh = reinterpret_cast<__half*>(&ov);
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        const float v = v_reg[k][d] * inv_rms;
                        const float w = 1.0f + __half2float(wh[d]);
                        oh[d] = __float2half(v * w);
                    }
                    if (out_v != nullptr) {
                        out_v[c] = ov;
                    }
                    if (out_had_v != nullptr) {
                        out_had_v[c] = warp34::hadamard64_vec8_f16(ov, (int)threadIdx.x & 7);
                    }
                }
            }
        }
    } else {
        for (int row = (int)blockIdx.x; row < num_tokens; row += (int)gridDim.x) {
            const __half* local_row = local_in + (size_t)row * hidden_size;
            const __half* s0_row = s0_buf + (size_t)row * hidden_size;
            const __half* s1_row = s1_buf + (size_t)row * hidden_size;
            const __half* s2_row = s2_buf + (size_t)row * hidden_size;
            const __half* s3_row = s3_buf + (size_t)row * hidden_size;
            __half* ar_row = (ar_out != nullptr) ? (ar_out + (size_t)row * hidden_size) : nullptr;
            __half* res_row = residual + (size_t)row * hidden_size;
            __half* out_row = out + (size_t)row * hidden_size;
            __nv_bfloat16* tap_row = (tap_dst_bf16 != nullptr)
                ? (tap_dst_bf16 + (size_t)row * tap_row_stride + tap_col_offset)
                : nullptr;

            float v_scalar[MAX_ITERS];
            float sum_sq = 0.0f;
#pragma unroll
            for (int k = 0; k < MAX_ITERS; k++) {
                const int i = threadIdx.x + k * THREADS;
                if (i < hidden_size) {
                    const float lf = __half2float(local_row[i]);
                    const float f0 = (rank == 0) ? lf : __half2float(s0_row[i]);
                    const float f1 = (rank == 1) ? lf : __half2float(s1_row[i]);
                    const float f2 = (rank == 2) ? lf : __half2float(s2_row[i]);
                    const float f3 = (rank == 3) ? lf : __half2float(s3_row[i]);
                    const float ar_f = (f0 + f1) + (f2 + f3);
                    const __half ar_h = __float2half(ar_f);
                    if (ar_row != nullptr) {
                        ar_row[i] = ar_h;
                    }
                    const __half res_old = res_row[i];
                    if (tap_row != nullptr) {
                        tap_row[i] = __float2bfloat16(__half2float(res_old) + __half2float(ar_h));
                    }
                    const __half sum_h = __hadd(ar_h, res_old);
                    res_row[i] = sum_h;
                    const float v = __half2float(ar_h) + __half2float(res_old);
                    v_scalar[k] = v;
                    sum_sq += v * v;
                }
            }
            sum_sq = block_reduce_sum<THREADS>(sum_sq, s_warp);
            const float inv_rms = rsqrtf(sum_sq / (float)hidden_size + eps);

#pragma unroll
            for (int k = 0; k < MAX_ITERS; k++) {
                const int i = threadIdx.x + k * THREADS;
                if (i < hidden_size) {
                    const float v = v_scalar[k] * inv_rms;
                    const float w = 1.0f + __half2float(weight[i]);
                    out_row[i] = __float2half(v * w);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(512, 1) tp4_all_reduce_bf16_kernel(
    const __nv_bfloat16* local_in,
    __nv_bfloat16* out,
    Tp4Ptrs ptrs,
    int rank,
    int num_elems) {
    Signal* self_sg = tp4_select_sig(ptrs, rank);
    bool odd = next_comm_bank_odd(self_sg);

    __nv_bfloat16* s0_buf = stage_epoch_ptr(reinterpret_cast<__nv_bfloat16*>(ptrs.s[0]), self_sg, odd, num_elems);
    __nv_bfloat16* s1_buf = stage_epoch_ptr(reinterpret_cast<__nv_bfloat16*>(ptrs.s[1]), self_sg, odd, num_elems);
    __nv_bfloat16* s2_buf = stage_epoch_ptr(reinterpret_cast<__nv_bfloat16*>(ptrs.s[2]), self_sg, odd, num_elems);
    __nv_bfloat16* s3_buf = stage_epoch_ptr(reinterpret_cast<__nv_bfloat16*>(ptrs.s[3]), self_sg, odd, num_elems);
    __nv_bfloat16* __restrict__ my_s = tp4_select_ptr(s0_buf, s1_buf, s2_buf, s3_buf, rank);

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elems; i += gridDim.x * blockDim.x) {
        my_s[i] = local_in[i];
    }

    uint32_t epoch = 0;
    barrier_tp4_epoch_release(ptrs, self_sg, rank, &epoch);

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elems; i += gridDim.x * blockDim.x) {
        const float lf = __bfloat162float(local_in[i]);
        const float f0 = (rank == 0) ? lf : __bfloat162float(s0_buf[i]);
        const float f1 = (rank == 1) ? lf : __bfloat162float(s1_buf[i]);
        const float f2 = (rank == 2) ? lf : __bfloat162float(s2_buf[i]);
        const float f3 = (rank == 3) ? lf : __bfloat162float(s3_buf[i]);
        out[i] = __float2bfloat16((f0 + f1) + (f2 + f3));
    }
}

__global__ void __launch_bounds__(512, 1) tp4_all_reduce_f32_kernel(
    const float* local_in,
    float* out,
    Tp4Ptrs ptrs,
    int rank,
    int num_elems) {
    Signal* self_sg = tp4_select_sig(ptrs, rank);
    bool odd = next_comm_bank_odd(self_sg);

    float* s0_buf = stage_epoch_ptr(reinterpret_cast<float*>(ptrs.s[0]), self_sg, odd, num_elems);
    float* s1_buf = stage_epoch_ptr(reinterpret_cast<float*>(ptrs.s[1]), self_sg, odd, num_elems);
    float* s2_buf = stage_epoch_ptr(reinterpret_cast<float*>(ptrs.s[2]), self_sg, odd, num_elems);
    float* s3_buf = stage_epoch_ptr(reinterpret_cast<float*>(ptrs.s[3]), self_sg, odd, num_elems);
    float* __restrict__ my_s = tp4_select_ptr(s0_buf, s1_buf, s2_buf, s3_buf, rank);

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elems; i += gridDim.x * blockDim.x) {
        my_s[i] = local_in[i];
    }

    uint32_t epoch = 0;
    barrier_tp4_epoch_release(ptrs, self_sg, rank, &epoch);

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elems; i += gridDim.x * blockDim.x) {
        const float lf = local_in[i];
        const float f0 = (rank == 0) ? lf : s0_buf[i];
        const float f1 = (rank == 1) ? lf : s1_buf[i];
        const float f2 = (rank == 2) ? lf : s2_buf[i];
        const float f3 = (rank == 3) ? lf : s3_buf[i];
        out[i] = (f0 + f1) + (f2 + f3);
    }
}

__global__ void __launch_bounds__(256, 1) tp4_broadcast_i32_kernel(
    const int32_t* __restrict__ src_rank0,
    int32_t* __restrict__ out,
    Tp4Ptrs ptrs,
    int rank,
    int num_elems) {
    Signal* self_sg = tp4_select_sig(ptrs, rank);
    bool odd = next_comm_bank_odd(self_sg);
    int32_t* s0_base = reinterpret_cast<int32_t*>(ptrs.s[0]);
    int32_t* s0_buf = small_epoch_ptr(s0_base, ptrs.sig[0], odd, num_elems);

    if (rank == 0) {
        for (int i = threadIdx.x; i < num_elems; i += blockDim.x) {
            s0_buf[i] = src_rank0[i];
        }
    }

    uint32_t epoch = 0;
    barrier_tp4_epoch_release(ptrs, self_sg, rank, &epoch);

    for (int i = threadIdx.x; i < num_elems; i += blockDim.x) {
        out[i] = s0_buf[i];
    }
}

__global__ void __launch_bounds__(256, 1) tp4_all_gather_top1_f32_i32_kernel(
    const float* __restrict__ local_max_val,
    const int32_t* __restrict__ local_max_id,
    float* __restrict__ global_max_val,
    int32_t* __restrict__ global_max_id,
    Tp4Ptrs ptrs,
    int rank,
    int num_rows) {
    Signal* self_sg = tp4_select_sig(ptrs, rank);
    bool odd = next_comm_bank_odd(self_sg);

    Top1Pair* s0_buf = small_epoch_ptr(reinterpret_cast<Top1Pair*>(ptrs.s[0]), ptrs.sig[0], odd, num_rows);
    Top1Pair* s1_buf = small_epoch_ptr(reinterpret_cast<Top1Pair*>(ptrs.s[1]), ptrs.sig[1], odd, num_rows);
    Top1Pair* s2_buf = small_epoch_ptr(reinterpret_cast<Top1Pair*>(ptrs.s[2]), ptrs.sig[2], odd, num_rows);
    Top1Pair* s3_buf = small_epoch_ptr(reinterpret_cast<Top1Pair*>(ptrs.s[3]), ptrs.sig[3], odd, num_rows);
    Top1Pair* my_s = tp4_select_ptr(s0_buf, s1_buf, s2_buf, s3_buf, rank);

    for (int i = threadIdx.x; i < num_rows; i += blockDim.x) {
        my_s[i] = Top1Pair{local_max_val[i], local_max_id[i]};
    }

    uint32_t epoch = 0;
    barrier_tp4_epoch_release(ptrs, self_sg, rank, &epoch);

    for (int i = threadIdx.x; i < num_rows; i += blockDim.x) {
        Top1Pair best = s0_buf[i];
        Top1Pair c1 = s1_buf[i];
        if ((c1.val > best.val) || (c1.val == best.val && c1.id < best.id)) best = c1;
        Top1Pair c2 = s2_buf[i];
        if ((c2.val > best.val) || (c2.val == best.val && c2.id < best.id)) best = c2;
        Top1Pair c3 = s3_buf[i];
        if ((c3.val > best.val) || (c3.val == best.val && c3.id < best.id)) best = c3;
        global_max_val[i] = best.val;
        global_max_id[i] = best.id;
    }
}

__global__ void __launch_bounds__(256, 1) tp4_all_gather_topk_f32_i32_kernel(
    const float* local_vals, const int32_t* local_ids,
    float* global_vals, int32_t* global_ids,
    Tp4Ptrs ptrs, int rank, int num_rows, int k) {
    const int num_elems = num_rows * k;
    Signal* self_sg = tp4_select_sig(ptrs, rank);
    bool odd = next_comm_bank_odd(self_sg);
    Top1Pair* s0_buf = small_epoch_ptr(reinterpret_cast<Top1Pair*>(ptrs.s[0]), ptrs.sig[0], odd, num_elems);
    Top1Pair* s1_buf = small_epoch_ptr(reinterpret_cast<Top1Pair*>(ptrs.s[1]), ptrs.sig[1], odd, num_elems);
    Top1Pair* s2_buf = small_epoch_ptr(reinterpret_cast<Top1Pair*>(ptrs.s[2]), ptrs.sig[2], odd, num_elems);
    Top1Pair* s3_buf = small_epoch_ptr(reinterpret_cast<Top1Pair*>(ptrs.s[3]), ptrs.sig[3], odd, num_elems);
    Top1Pair* my_s = tp4_select_ptr(s0_buf, s1_buf, s2_buf, s3_buf, rank);
    for (int i = threadIdx.x; i < num_elems; i += blockDim.x) {
        my_s[i] = Top1Pair{local_vals[i], local_ids[i]};
    }
    uint32_t epoch = 0;
    barrier_tp4_epoch_release(ptrs, self_sg, rank, &epoch);
    for (int row = threadIdx.x; row < num_rows; row += blockDim.x) {
        float* out_v = global_vals + (size_t)row * k;
        int32_t* out_i = global_ids + (size_t)row * k;
        int cur0 = 0, cur1 = 0, cur2 = 0, cur3 = 0;
        const size_t rbase = (size_t)row * k;
        for (int j = 0; j < k; ++j) {
            int best_r = -1;
            Top1Pair best{-INFINITY, -1};
            bool bad = false;
            if (cur0 < k) {
                const Top1Pair cand = s0_buf[rbase + cur0];
                if (!isfinite(cand.val) || cand.id < 0) bad = true;
                else { best = cand; best_r = 0; }
            }
            if (!bad && cur1 < k) {
                const Top1Pair cand = s1_buf[rbase + cur1];
                if (!isfinite(cand.val) || cand.id < 0) bad = true;
                else if (best_r < 0 || cand.val > best.val || (cand.val == best.val && cand.id < best.id)) {
                    best = cand; best_r = 1;
                }
            }
            if (!bad && cur2 < k) {
                const Top1Pair cand = s2_buf[rbase + cur2];
                if (!isfinite(cand.val) || cand.id < 0) bad = true;
                else if (best_r < 0 || cand.val > best.val || (cand.val == best.val && cand.id < best.id)) {
                    best = cand; best_r = 2;
                }
            }
            if (!bad && cur3 < k) {
                const Top1Pair cand = s3_buf[rbase + cur3];
                if (!isfinite(cand.val) || cand.id < 0) bad = true;
                else if (best_r < 0 || cand.val > best.val || (cand.val == best.val && cand.id < best.id)) {
                    best = cand; best_r = 3;
                }
            }
            if (bad || best_r < 0) {
                out_v[j] = NAN;
                out_i[j] = -1;
            } else {
                out_v[j] = best.val;
                out_i[j] = best.id;
                if (best_r == 0) ++cur0;
                else if (best_r == 1) ++cur1;
                else if (best_r == 2) ++cur2;
                else ++cur3;
            }
        }
    }
}

__global__ void __launch_bounds__(512, 1) tp4_all_reduce_hc_combine_tap_f16_kernel(
    const __half* residual_in, const __half* local_in, __half* ar_out,
    const float* inject_weights, const __half* ple_delta, __half* residual_out,
    __nv_bfloat16* tap_bf16_out, const uint8_t* valid_token_mask,
    Tp4Ptrs ptrs, int rank, int num_tokens, int hc_count, int hidden_size,
    int tap_stride_elems, int tap_offset_elems) {
    const int num_elems = num_tokens * hidden_size;
    Signal* self_sg = tp4_select_sig(ptrs, rank);
    bool odd = next_comm_bank_odd(self_sg);
    __half* s0_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[0]), self_sg, odd, num_elems);
    __half* s1_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[1]), self_sg, odd, num_elems);
    __half* s2_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[2]), self_sg, odd, num_elems);
    __half* s3_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[3]), self_sg, odd, num_elems);
    __half* my_s = tp4_select_ptr(s0_buf, s1_buf, s2_buf, s3_buf, rank);
    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((((uintptr_t)residual_in | (uintptr_t)local_in | (uintptr_t)ar_out |
                         (uintptr_t)ple_delta | (uintptr_t)residual_out | (uintptr_t)s0_buf |
                         (uintptr_t)s1_buf | (uintptr_t)s2_buf | (uintptr_t)s3_buf) & 15u) == 0);
    if (vec8) {
        const int vec_cols = hidden_size >> 3;
        for (int tok = blockIdx.x; tok < num_tokens; tok += gridDim.x) {
            const uint4* src_v = reinterpret_cast<const uint4*>(local_in + (size_t)tok * hidden_size);
            uint4* dst_v = reinterpret_cast<uint4*>(my_s + (size_t)tok * hidden_size);
            for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
                st_global_wb_v4(dst_v + c, src_v[c]);
            }
        }
    } else {
        for (int tok = blockIdx.x; tok < num_tokens; tok += gridDim.x) {
            const size_t roff = (size_t)tok * hidden_size;
            for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
                my_s[roff + d] = local_in[roff + d];
            }
        }
    }
    uint32_t epoch = 0;
    barrier_tp4_epoch_release(ptrs, self_sg, rank, &epoch);
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    for (int tok = blockIdx.x; tok < num_tokens; tok += gridDim.x) {
        if (valid_token_mask != nullptr && valid_token_mask[tok] == 0) continue;
        const size_t base = (size_t)tok * hc_count * hidden_size;
        const __half* res_in_tok = residual_in + base;
        __half* res_out_tok = residual_out + base;
        const __half* ple_tok = (ple_delta != nullptr) ? (ple_delta + base) : nullptr;
        const float* inj_tok = inject_weights + (size_t)tok * hc_count;
        const __half* loc_row = local_in + (size_t)tok * hidden_size;
        __half* ar_row = (ar_out != nullptr) ? (ar_out + (size_t)tok * hidden_size) : nullptr;
        __nv_bfloat16* tap_row = (tap_bf16_out != nullptr)
            ? (tap_bf16_out + (size_t)tok * tap_stride_elems + tap_offset_elems)
            : nullptr;
        if (vec8) {
            const int vec_cols = hidden_size >> 3;
            for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
                const size_t voff = (size_t)tok * vec_cols + (size_t)c;
                const uint4 lv = reinterpret_cast<const uint4*>(loc_row)[c];
                const uint4 v0 = (rank == 0) ? lv : reinterpret_cast<const uint4*>(s0_buf)[voff];
                const uint4 v1 = (rank == 1) ? lv : reinterpret_cast<const uint4*>(s1_buf)[voff];
                const uint4 v2 = (rank == 2) ? lv : reinterpret_cast<const uint4*>(s2_buf)[voff];
                const uint4 v3 = (rank == 3) ? lv : reinterpret_cast<const uint4*>(s3_buf)[voff];
                const __half* h0 = reinterpret_cast<const __half*>(&v0);
                const __half* h1 = reinterpret_cast<const __half*>(&v1);
                const __half* h2 = reinterpret_cast<const __half*>(&v2);
                const __half* h3 = reinterpret_cast<const __half*>(&v3);
                uint4 arv;
                __half* arh = reinterpret_cast<__half*>(&arv);
                float y0, y1, y2, y3, y4, y5, y6, y7;
                float ts0 = 0.0f, ts1 = 0.0f, ts2 = 0.0f, ts3 = 0.0f;
                float ts4 = 0.0f, ts5 = 0.0f, ts6 = 0.0f, ts7 = 0.0f;
                #define TP4_AR_ELEM(J, YJ) do { \
                    const __half a_h = __float2half((__half2float(h0[J]) + __half2float(h1[J])) + (__half2float(h2[J]) + __half2float(h3[J]))); \
                    arh[J] = a_h; \
                    (YJ) = __half2float(a_h); \
                } while (0)
                TP4_AR_ELEM(0, y0); TP4_AR_ELEM(1, y1); TP4_AR_ELEM(2, y2); TP4_AR_ELEM(3, y3);
                TP4_AR_ELEM(4, y4); TP4_AR_ELEM(5, y5); TP4_AR_ELEM(6, y6); TP4_AR_ELEM(7, y7);
                #undef TP4_AR_ELEM
                if (ar_row != nullptr) reinterpret_cast<uint4*>(ar_row)[c] = arv;
                for (int s = 0; s < hc_count; ++s) {
                    const float inj_s = inj_tok[s];
                    const uint4 rv = reinterpret_cast<const uint4*>(res_in_tok + (size_t)s * hidden_size)[c];
                    const __half* rh = reinterpret_cast<const __half*>(&rv);
                    uint4 pv_ple = make_uint4(0, 0, 0, 0);
                    if (ple_tok != nullptr) {
                        pv_ple = reinterpret_cast<const uint4*>(ple_tok + (size_t)s * hidden_size)[c];
                    }
                    const __half* plh = reinterpret_cast<const __half*>(&pv_ple);
                    uint4 outv;
                    __half* outh = reinterpret_cast<__half*>(&outv);
                    #define TP4_HC_ELEM(J, YJ, TSJ) do { \
                        float val = __half2float(rh[J]) + inj_s * (YJ); \
                        if (ple_tok != nullptr) val += __half2float(plh[J]); \
                        const __half out_h = __float2half(val); \
                        outh[J] = out_h; \
                        if (tap_row != nullptr) (TSJ) += __half2float(out_h); \
                    } while (0)
                    TP4_HC_ELEM(0, y0, ts0); TP4_HC_ELEM(1, y1, ts1); TP4_HC_ELEM(2, y2, ts2); TP4_HC_ELEM(3, y3, ts3);
                    TP4_HC_ELEM(4, y4, ts4); TP4_HC_ELEM(5, y5, ts5); TP4_HC_ELEM(6, y6, ts6); TP4_HC_ELEM(7, y7, ts7);
                    #undef TP4_HC_ELEM
                    reinterpret_cast<uint4*>(res_out_tok + (size_t)s * hidden_size)[c] = outv;
                }
                if (tap_row != nullptr) {
                    if ((((uintptr_t)tap_row) & 15u) == 0) {
                        uint4 tv;
                        __nv_bfloat16* th = reinterpret_cast<__nv_bfloat16*>(&tv);
                        th[0] = __float2bfloat16_rn(ts0 * inv_hc);
                        th[1] = __float2bfloat16_rn(ts1 * inv_hc);
                        th[2] = __float2bfloat16_rn(ts2 * inv_hc);
                        th[3] = __float2bfloat16_rn(ts3 * inv_hc);
                        th[4] = __float2bfloat16_rn(ts4 * inv_hc);
                        th[5] = __float2bfloat16_rn(ts5 * inv_hc);
                        th[6] = __float2bfloat16_rn(ts6 * inv_hc);
                        th[7] = __float2bfloat16_rn(ts7 * inv_hc);
                        reinterpret_cast<uint4*>(tap_row)[c] = tv;
                    } else {
                        const int d_base = c << 3;
                        tap_row[d_base + 0] = __float2bfloat16_rn(ts0 * inv_hc);
                        tap_row[d_base + 1] = __float2bfloat16_rn(ts1 * inv_hc);
                        tap_row[d_base + 2] = __float2bfloat16_rn(ts2 * inv_hc);
                        tap_row[d_base + 3] = __float2bfloat16_rn(ts3 * inv_hc);
                        tap_row[d_base + 4] = __float2bfloat16_rn(ts4 * inv_hc);
                        tap_row[d_base + 5] = __float2bfloat16_rn(ts5 * inv_hc);
                        tap_row[d_base + 6] = __float2bfloat16_rn(ts6 * inv_hc);
                        tap_row[d_base + 7] = __float2bfloat16_rn(ts7 * inv_hc);
                    }
                }
            }
        } else {
            for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
                const size_t roff = (size_t)tok * hidden_size + d;
                const float lf = __half2float(loc_row[d]);
                const float f0 = (rank == 0) ? lf : __half2float(s0_buf[roff]);
                const float f1 = (rank == 1) ? lf : __half2float(s1_buf[roff]);
                const float f2 = (rank == 2) ? lf : __half2float(s2_buf[roff]);
                const float f3 = (rank == 3) ? lf : __half2float(s3_buf[roff]);
                const __half ar_h = __float2half((f0 + f1) + (f2 + f3));
                if (ar_row != nullptr) ar_row[d] = ar_h;
                const float y = __half2float(ar_h);
                float tap_sum = 0.0f;
                for (int s = 0; s < hc_count; ++s) {
                    const size_t idx = (size_t)s * hidden_size + d;
                    float val = __half2float(res_in_tok[idx]) + inj_tok[s] * y;
                    if (ple_tok != nullptr) val += __half2float(ple_tok[idx]);
                    const __half out_h = __float2half(val);
                    res_out_tok[idx] = out_h;
                    if (tap_row != nullptr) tap_sum += __half2float(out_h);
                }
                if (tap_row != nullptr) tap_row[d] = __float2bfloat16_rn(tap_sum * inv_hc);
            }
        }
    }
}

__global__ void __launch_bounds__(512, 1) tp4_gather_vocab_f16_kernel(
    const __half* __restrict__ local_in,
    __half* __restrict__ rank0_full_out,
    Tp4Ptrs ptrs,
    int rank,
    int num_rows,
    int local_vocab_size) {
    const int num_elems = num_rows * local_vocab_size;
    Signal* self_sg = tp4_select_sig(ptrs, rank);
    bool odd = next_comm_bank_odd(self_sg);

    __half* s0_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[0]), self_sg, odd, num_elems);
    __half* s1_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[1]), self_sg, odd, num_elems);
    __half* s2_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[2]), self_sg, odd, num_elems);
    __half* s3_buf = stage_epoch_ptr(reinterpret_cast<__half*>(ptrs.s[3]), self_sg, odd, num_elems);
    __half* my_s = tp4_select_ptr(s0_buf, s1_buf, s2_buf, s3_buf, rank);
    const int full_vocab = local_vocab_size * 4;

    const bool vec8 = ((local_vocab_size & 7) == 0) &&
                      ((((uintptr_t)local_in | (uintptr_t)s1_buf | (uintptr_t)s2_buf |
                         (uintptr_t)s3_buf | (uintptr_t)rank0_full_out) & 15u) == 0);
    if (rank != 0) {
        if (vec8) {
            const int vec_elems = num_elems >> 3;
            const uint4* in_v = reinterpret_cast<const uint4*>(local_in);
            uint4* my_v = reinterpret_cast<uint4*>(my_s);
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vec_elems; i += gridDim.x * blockDim.x) {
                my_v[i] = in_v[i];
            }
        } else {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elems; i += gridDim.x * blockDim.x) {
                my_s[i] = local_in[i];
            }
        }
    } else if (vec8) {
        const int vec_vocab = local_vocab_size >> 3;
        const int vec_full = full_vocab >> 3;
        const int vec_elems = num_rows * vec_vocab;
        const uint4* in_v = reinterpret_cast<const uint4*>(local_in);
        uint4* out_v = reinterpret_cast<uint4*>(rank0_full_out);
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vec_elems; i += gridDim.x * blockDim.x) {
            const int row = i / vec_vocab;
            const int col = i - row * vec_vocab;
            out_v[(size_t)row * vec_full + col] = in_v[i];
        }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elems; i += gridDim.x * blockDim.x) {
            const int row = i / local_vocab_size;
            const int col = i - row * local_vocab_size;
            rank0_full_out[(size_t)row * full_vocab + col] = local_in[i];
        }
    }

    uint32_t epoch = 0;
    barrier_tp4_epoch_release(ptrs, self_sg, rank, &epoch);

    if (rank == 0) {
        if (vec8) {
            const int vec_vocab = local_vocab_size >> 3;
            const int vec_full = full_vocab >> 3;
            const int vec_elems = num_rows * vec_vocab;
            const uint4* s1_v = reinterpret_cast<const uint4*>(s1_buf);
            const uint4* s2_v = reinterpret_cast<const uint4*>(s2_buf);
            const uint4* s3_v = reinterpret_cast<const uint4*>(s3_buf);
            uint4* out_v = reinterpret_cast<uint4*>(rank0_full_out);
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vec_elems; i += gridDim.x * blockDim.x) {
                const int row = i / vec_vocab;
                const int col = i - row * vec_vocab;
                out_v[(size_t)row * vec_full + vec_vocab + col] = s1_v[i];
                out_v[(size_t)row * vec_full + 2 * vec_vocab + col] = s2_v[i];
                out_v[(size_t)row * vec_full + 3 * vec_vocab + col] = s3_v[i];
            }
        } else {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_elems; i += gridDim.x * blockDim.x) {
                const int row = i / local_vocab_size;
                const int col = i - row * local_vocab_size;
                rank0_full_out[(size_t)row * full_vocab + local_vocab_size + col] = s1_buf[i];
                rank0_full_out[(size_t)row * full_vocab + 2 * local_vocab_size + col] = s2_buf[i];
                rank0_full_out[(size_t)row * full_vocab + 3 * local_vocab_size + col] = s3_buf[i];
            }
        }
    }
}

}  // namespace warp34_comm

extern "C" size_t warp34_tp2_signal_bytes(void) {
    return sizeof(warp34_comm::Signal);
}

extern "C" int warp34_tp2_all_reduce_f16(const warp34_exec* ex, const void* local_in, void* out,
                                      void* stage0, void* stage1,
                                      void* sig0, void* sig1, int rank, int num_elems) {
    if (ex == nullptr || local_in == nullptr || out == nullptr ||
        stage0 == nullptr || stage1 == nullptr || sig0 == nullptr || sig1 == nullptr ||
        (rank != 0 && rank != 1) || num_elems <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    bool is_p2p = false;
    cudaError_t p2p_err = warp34_comm::query_p2p_device_stage(stage0, &is_p2p);
    if (p2p_err != cudaSuccess) return (int)p2p_err;
    const size_t num_bytes = (size_t)num_elems * sizeof(__half);
    if (!is_p2p && num_bytes >= warp34_comm::kDmaThresholdBytes) {
        cudaError_t cpy_err = cudaMemcpyAsync(
            (rank == 0) ? stage0 : stage1, local_in, num_bytes,
            cudaMemcpyDefault, (cudaStream_t)ex->stream);
        if (cpy_err != cudaSuccess) return (int)cpy_err;
    }
    int blocks = (num_elems + warp34_comm::kVec8F16ElemsPerBlock - 1) / warp34_comm::kVec8F16ElemsPerBlock;
    const int cap = warp34_comm::tp2_comm_block_cap(is_p2p);
    if (blocks > cap) blocks = cap;
    if (blocks < 1) blocks = 1;
    const int rank_and_flags = rank | (is_p2p ? warp34_comm::kRankP2pFlag : 0);
    warp34_comm::tp2_all_reduce_f16_kernel<<<blocks, 512, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)local_in, (__half*)out,
        (__half*)stage0, (__half*)stage1,
        (warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1,
        rank_and_flags, num_elems);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp2_all_reduce_pipelined_f16(
    const warp34_exec* ex,
    const void* local_in,
    void* out,
    void* stage0,
    void* stage1,
    void* sig0,
    void* sig1,
    int rank,
    int num_elems,
    uintptr_t dma_stream,
    uintptr_t ev_ready,
    const uintptr_t* ev_tx_done,
    int max_chunks) {
    if (ex == nullptr || local_in == nullptr || out == nullptr ||
        stage0 == nullptr || stage1 == nullptr || sig0 == nullptr || sig1 == nullptr ||
        (rank != 0 && rank != 1) || num_elems <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    const size_t num_bytes = (size_t)num_elems * sizeof(__half);
    if (dma_stream == 0 || ev_ready == 0 || ev_tx_done == nullptr ||
        max_chunks <= 1 || num_bytes < 512 * 1024) {
        return warp34_tp2_all_reduce_f16(ex, local_in, out, stage0, stage1, sig0, sig1, rank, num_elems);
    }
    int cur_dev = -1;
    cudaError_t dev_err = cudaGetDevice(&cur_dev);
    if (dev_err != cudaSuccess) return (int)dev_err;
    if (cur_dev != rank) {
        return warp34_tp2_all_reduce_f16(ex, local_in, out, stage0, stage1, sig0, sig1, rank, num_elems);
    }
    bool is_p2p = false;
    cudaError_t p2p_err = warp34_comm::query_p2p_device_stage(stage0, &is_p2p);
    if (p2p_err != cudaSuccess) return (int)p2p_err;
    if (is_p2p) {
        return warp34_tp2_all_reduce_f16(ex, local_in, out, stage0, stage1, sig0, sig1, rank, num_elems);
    }

    const int cap_blocks = warp34_comm::tp2_pcie_block_cap();
    const int min_chunk_elems = 131072 > (cap_blocks * warp34_comm::kVec8F16ElemsPerBlock)
        ? 131072
        : (cap_blocks * warp34_comm::kVec8F16ElemsPerBlock);
    int k = (max_chunks > 8) ? 8 : max_chunks;
    while (k > 1 && (num_elems / k) < min_chunk_elems) {
        k >>= 1;
    }
    if (k <= 1) {
        return warp34_tp2_all_reduce_f16(ex, local_in, out, stage0, stage1, sig0, sig1, rank, num_elems);
    }

    const int base_chunk = ((num_elems / k) & ~7);
    if (base_chunk < min_chunk_elems) {
        return warp34_tp2_all_reduce_f16(ex, local_in, out, stage0, stage1, sig0, sig1, rank, num_elems);
    }

    cudaStream_t main_s = (cudaStream_t)ex->stream;
    cudaStream_t dma_s = (cudaStream_t)dma_stream;
    const __half* in_h = (const __half*)local_in;
    __half* out_h = (__half*)out;
    __half* my_stage = (__half*)((rank == 0) ? stage0 : stage1);
    const __half* peer_stage = (const __half*)((rank == 0) ? stage1 : stage0);

    cudaError_t err = cudaEventRecord((cudaEvent_t)ev_ready, main_s);
    if (err != cudaSuccess) return (int)err;
    err = cudaStreamWaitEvent(dma_s, (cudaEvent_t)ev_ready, 0);
    if (err != cudaSuccess) return (int)err;

    for (int c = 0; c < k; ++c) {
        const int off = c * base_chunk;
        const int chunk = (c == k - 1) ? (num_elems - off) : base_chunk;
        err = cudaMemcpyAsync(
            my_stage + off,
            in_h + off,
            (size_t)chunk * sizeof(__half),
            cudaMemcpyDefault,
            dma_s);
        if (err != cudaSuccess) return (int)err;
        err = cudaEventRecord((cudaEvent_t)ev_tx_done[c], dma_s);
        if (err != cudaSuccess) return (int)err;
    }

    for (int c = 0; c < k; ++c) {
        const int off = c * base_chunk;
        const int chunk = (c == k - 1) ? (num_elems - off) : base_chunk;
        err = cudaStreamWaitEvent(main_s, (cudaEvent_t)ev_tx_done[c], 0);
        if (err != cudaSuccess) return (int)err;
        warp34_comm::tp2_all_reduce_rx_chunk_f16_kernel<<<cap_blocks, 512, 0, main_s>>>(
            in_h + off,
            out_h + off,
            peer_stage + off,
            (warp34_comm::Signal*)sig0,
            (warp34_comm::Signal*)sig1,
            rank,
            chunk,
            (c == k - 1) ? 1 : 0);
        err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}

extern "C" int warp34_tp2_all_reduce_residual_gemma_rms_norm_hadamard_f16(
    const warp34_exec* ex, const void* local_in, void* ar_out, void* residual,
    const void* weight, void* out, void* out_had64, void* tap_dst_bf16,
    void* stage0, void* stage1, void* sig0, void* sig1, int rank, int num_tokens,
    int hidden_size, float eps, int tap_row_stride, int tap_col_offset) {
    if (ex == nullptr || local_in == nullptr || residual == nullptr ||
        weight == nullptr || (out == nullptr && out_had64 == nullptr) ||
        stage0 == nullptr || stage1 == nullptr || sig0 == nullptr || sig1 == nullptr ||
        (rank != 0 && rank != 1) || num_tokens < 0 || hidden_size <= 0 ||
        hidden_size > 6144 || (int64_t)num_tokens * hidden_size > INT32_MAX) {
        return (int)cudaErrorInvalidValue;
    }
    if (out_had64 != nullptr &&
        ((hidden_size & 63) != 0 ||
         ((((uintptr_t)local_in | (uintptr_t)stage0 | (uintptr_t)stage1 |
            (uintptr_t)residual | (uintptr_t)weight | (uintptr_t)out |
            (uintptr_t)out_had64 | (uintptr_t)ar_out) & 15u) != 0))) {
        return (int)cudaErrorInvalidValue;
    }
    if (tap_dst_bf16 != nullptr &&
        (tap_col_offset < 0 || tap_row_stride < hidden_size ||
         tap_col_offset > tap_row_stride - hidden_size)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens == 0) return 0;
    bool is_p2p = false;
    cudaError_t p2p_err = warp34_comm::query_p2p_device_stage(stage0, &is_p2p);
    if (p2p_err != cudaSuccess) return (int)p2p_err;
    const size_t num_bytes = (size_t)num_tokens * (size_t)hidden_size * sizeof(__half);
    if (!is_p2p && num_bytes >= warp34_comm::kDmaThresholdBytes) {
        cudaError_t cpy_err = cudaMemcpyAsync(
            (rank == 0) ? stage0 : stage1, local_in, num_bytes,
            cudaMemcpyDefault, (cudaStream_t)ex->stream);
        if (cpy_err != cudaSuccess) return (int)cpy_err;
    }
    int blocks = num_tokens;
    // Cap blocks at `kTp2PcieBlockCap` (`16`) on PCIe mapped host memory, or `kSmallMaxBlocks` (`36`)
    // on NVLink P2P device memory.
    const int cap = warp34_comm::tp2_comm_block_cap(is_p2p);
    if (blocks > cap) blocks = cap;
    const int rank_and_flags = rank | (is_p2p ? warp34_comm::kRankP2pFlag : 0);
    warp34_comm::launch_tp2_all_reduce_residual_gemma_rms_norm_f16(
        (cudaStream_t)ex->stream, blocks,
        (const __half*)local_in, (__half*)ar_out, (__half*)residual,
        (const __half*)weight, (__half*)out, (__half*)out_had64,
        (__nv_bfloat16*)tap_dst_bf16, (__half*)stage0, (__half*)stage1,
        (warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1,
        rank_and_flags, num_tokens, hidden_size, eps, tap_row_stride, tap_col_offset);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp2_all_reduce_sandwich_rms_norm_hadamard_f16(
    const warp34_exec* ex, const void* local_in, void* ar_out, void* residual,
    const void* post_weight, const void* next_weight, void* out, void* out_had64,
    void* tap_dst_bf16, void* stage0, void* stage1, void* sig0, void* sig1,
    int rank, int num_tokens, int hidden_size, float post_eps, float next_eps,
    float next_weight_bias, int tap_row_stride, int tap_col_offset) {
    if (ex == nullptr || local_in == nullptr || residual == nullptr ||
        post_weight == nullptr || next_weight == nullptr ||
        (out == nullptr && out_had64 == nullptr) ||
        stage0 == nullptr || stage1 == nullptr || sig0 == nullptr || sig1 == nullptr ||
        (rank != 0 && rank != 1) || num_tokens < 0 || hidden_size <= 0 ||
        hidden_size > 8192 || (hidden_size & 7) != 0 ||
        (int64_t)num_tokens * hidden_size > INT32_MAX) {
        return (int)cudaErrorInvalidValue;
    }
    if ((((uintptr_t)local_in | (uintptr_t)stage0 | (uintptr_t)stage1 |
          (uintptr_t)residual | (uintptr_t)post_weight | (uintptr_t)next_weight |
          (uintptr_t)out | (uintptr_t)out_had64 | (uintptr_t)ar_out) & 15u) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (out_had64 != nullptr && (hidden_size & 63) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (tap_dst_bf16 != nullptr &&
        (tap_col_offset < 0 || tap_row_stride < hidden_size ||
         tap_col_offset > tap_row_stride - hidden_size)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens == 0) return 0;
    bool is_p2p = false;
    cudaError_t p2p_err = warp34_comm::query_p2p_device_stage(stage0, &is_p2p);
    if (p2p_err != cudaSuccess) return (int)p2p_err;
    const size_t num_bytes = (size_t)num_tokens * (size_t)hidden_size * sizeof(__half);
    if (!is_p2p && num_bytes >= warp34_comm::kDmaThresholdBytes) {
        cudaError_t cpy_err = cudaMemcpyAsync(
            (rank == 0) ? stage0 : stage1, local_in, num_bytes,
            cudaMemcpyDefault, (cudaStream_t)ex->stream);
        if (cpy_err != cudaSuccess) return (int)cpy_err;
    }
    int blocks = num_tokens;
    const int cap = warp34_comm::tp2_comm_block_cap(is_p2p);
    if (blocks > cap) blocks = cap;
    const int rank_and_flags = rank | (is_p2p ? warp34_comm::kRankP2pFlag : 0);
    warp34_comm::launch_tp2_all_reduce_sandwich_rms_norm_f16(
        (cudaStream_t)ex->stream, blocks,
        (const __half*)local_in, (__half*)ar_out, (__half*)residual,
        (const __half*)post_weight, (const __half*)next_weight,
        (__half*)out, (__half*)out_had64, (__nv_bfloat16*)tap_dst_bf16,
        (__half*)stage0, (__half*)stage1,
        (warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1,
        rank_and_flags, num_tokens, hidden_size, post_eps, next_eps,
        next_weight_bias, tap_row_stride, tap_col_offset);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp2_all_reduce_sandwich_rms_norm_hadamard_pipelined_f16(
    const warp34_exec* ex, const void* local_in, void* ar_out, void* residual,
    const void* post_weight, const void* next_weight, void* out, void* out_had64,
    void* tap_dst_bf16, void* stage0, void* stage1, void* sig0, void* sig1,
    int rank, int num_tokens, int hidden_size, float post_eps, float next_eps,
    float next_weight_bias, int tap_row_stride, int tap_col_offset,
    uintptr_t dma_stream, uintptr_t ev_ready, const uintptr_t* ev_tx_done, int max_chunks) {
    if (ex == nullptr || local_in == nullptr || residual == nullptr ||
        post_weight == nullptr || next_weight == nullptr ||
        (out == nullptr && out_had64 == nullptr) ||
        stage0 == nullptr || stage1 == nullptr || sig0 == nullptr || sig1 == nullptr ||
        (rank != 0 && rank != 1) || num_tokens < 0 || hidden_size <= 0 ||
        hidden_size > 8192 || (hidden_size & 7) != 0 ||
        (int64_t)num_tokens * hidden_size > INT32_MAX) {
        return (int)cudaErrorInvalidValue;
    }
    if ((((uintptr_t)local_in | (uintptr_t)stage0 | (uintptr_t)stage1 |
          (uintptr_t)residual | (uintptr_t)post_weight | (uintptr_t)next_weight |
          (uintptr_t)out | (uintptr_t)out_had64 | (uintptr_t)ar_out) & 15u) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (out_had64 != nullptr && (hidden_size & 63) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (tap_dst_bf16 != nullptr &&
        (tap_col_offset < 0 || tap_row_stride < hidden_size ||
         tap_col_offset > tap_row_stride - hidden_size)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens == 0) return 0;

    const size_t num_bytes = (size_t)num_tokens * (size_t)hidden_size * sizeof(__half);
    if (dma_stream == 0 || ev_ready == 0 || ev_tx_done == nullptr ||
        max_chunks <= 1 || num_bytes < 512 * 1024) {
        return warp34_tp2_all_reduce_sandwich_rms_norm_hadamard_f16(
            ex, local_in, ar_out, residual, post_weight, next_weight, out, out_had64,
            tap_dst_bf16, stage0, stage1, sig0, sig1, rank, num_tokens, hidden_size,
            post_eps, next_eps, next_weight_bias, tap_row_stride, tap_col_offset);
    }

    int cur_dev = -1;
    cudaError_t dev_err = cudaGetDevice(&cur_dev);
    if (dev_err != cudaSuccess) return (int)dev_err;
    if (cur_dev != rank) {
        return warp34_tp2_all_reduce_sandwich_rms_norm_hadamard_f16(
            ex, local_in, ar_out, residual, post_weight, next_weight, out, out_had64,
            tap_dst_bf16, stage0, stage1, sig0, sig1, rank, num_tokens, hidden_size,
            post_eps, next_eps, next_weight_bias, tap_row_stride, tap_col_offset);
    }

    bool is_p2p = false;
    cudaError_t p2p_err = warp34_comm::query_p2p_device_stage(stage0, &is_p2p);
    if (p2p_err != cudaSuccess) return (int)p2p_err;
    if (is_p2p) {
        return warp34_tp2_all_reduce_sandwich_rms_norm_hadamard_f16(
            ex, local_in, ar_out, residual, post_weight, next_weight, out, out_had64,
            tap_dst_bf16, stage0, stage1, sig0, sig1, rank, num_tokens, hidden_size,
            post_eps, next_eps, next_weight_bias, tap_row_stride, tap_col_offset);
    }

    const int cap_blocks = warp34_comm::tp2_pcie_block_cap();
    int min_chunk_rows = (131072 + hidden_size - 1) / hidden_size;
    if (min_chunk_rows < cap_blocks) min_chunk_rows = cap_blocks;
    int k = (max_chunks > 8) ? 8 : max_chunks;
    while (k > 1 && (num_tokens / k) < min_chunk_rows) {
        k >>= 1;
    }
    if (k <= 1) {
        return warp34_tp2_all_reduce_sandwich_rms_norm_hadamard_f16(
            ex, local_in, ar_out, residual, post_weight, next_weight, out, out_had64,
            tap_dst_bf16, stage0, stage1, sig0, sig1, rank, num_tokens, hidden_size,
            post_eps, next_eps, next_weight_bias, tap_row_stride, tap_col_offset);
    }

    const int base_rows = num_tokens / k;
    cudaStream_t main_s = (cudaStream_t)ex->stream;
    cudaStream_t dma_s = (cudaStream_t)dma_stream;
    const __half* in_h = (const __half*)local_in;
    __half* ar_h = (__half*)ar_out;
    __half* res_h = (__half*)residual;
    const __half* pw_h = (const __half*)post_weight;
    const __half* nw_h = (const __half*)next_weight;
    __half* out_h = (__half*)out;
    __half* out_had64_h = (__half*)out_had64;
    __nv_bfloat16* tap_h = (__nv_bfloat16*)tap_dst_bf16;
    __half* s0_h = (__half*)stage0;
    __half* s1_h = (__half*)stage1;
    __half* my_stage = (rank == 0) ? s0_h : s1_h;

    cudaError_t err = cudaEventRecord((cudaEvent_t)ev_ready, main_s);
    if (err != cudaSuccess) return (int)err;
    err = cudaStreamWaitEvent(dma_s, (cudaEvent_t)ev_ready, 0);
    if (err != cudaSuccess) return (int)err;

    for (int c = 0; c < k; ++c) {
        const int row_off = c * base_rows;
        const int chunk_rows = (c == k - 1) ? (num_tokens - row_off) : base_rows;
        const size_t elem_off = (size_t)row_off * (size_t)hidden_size;
        const size_t chunk_bytes = (size_t)chunk_rows * (size_t)hidden_size * sizeof(__half);
        err = cudaMemcpyAsync(
            my_stage + elem_off,
            in_h + elem_off,
            chunk_bytes,
            cudaMemcpyDefault,
            dma_s);
        if (err != cudaSuccess) {
            (void)cudaStreamSynchronize(dma_s);
            return (int)err;
        }
        err = cudaEventRecord((cudaEvent_t)ev_tx_done[c], dma_s);
        if (err != cudaSuccess) {
            (void)cudaStreamSynchronize(dma_s);
            return (int)err;
        }
    }

    for (int c = 0; c < k; ++c) {
        const int row_off = c * base_rows;
        const int chunk_rows = (c == k - 1) ? (num_tokens - row_off) : base_rows;
        const size_t elem_off = (size_t)row_off * (size_t)hidden_size;
        err = cudaStreamWaitEvent(main_s, (cudaEvent_t)ev_tx_done[c], 0);
        if (err != cudaSuccess) {
            (void)cudaStreamSynchronize(dma_s);
            return (int)err;
        }
        const int flags = rank | warp34_comm::kRankForceDmaTxFlag |
                          ((c + 1 < k) ? warp34_comm::kRankSkipTrailingBarrierFlag : 0);
        warp34_comm::launch_tp2_all_reduce_sandwich_rms_norm_f16(
            main_s,
            cap_blocks,
            in_h + elem_off,
            ar_h ? (ar_h + elem_off) : nullptr,
            res_h + elem_off,
            pw_h,
            nw_h,
            out_h ? (out_h + elem_off) : nullptr,
            out_had64_h ? (out_had64_h + elem_off) : nullptr,
            tap_h ? (tap_h + (size_t)row_off * (size_t)tap_row_stride) : nullptr,
            s0_h + elem_off,
            s1_h + elem_off,
            (warp34_comm::Signal*)sig0,
            (warp34_comm::Signal*)sig1,
            flags,
            chunk_rows,
            hidden_size,
            post_eps,
            next_eps,
            next_weight_bias,
            tap_row_stride,
            tap_col_offset);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            (void)cudaStreamSynchronize(dma_s);
            return (int)err;
        }
    }
    return 0;
}

extern "C" int warp34_tp2_all_reduce_residual_gemma_rms_norm_hadamard_pipelined_f16(
    const warp34_exec* ex, const void* local_in, void* ar_out, void* residual,
    const void* weight, void* out, void* out_had64, void* tap_dst_bf16,
    void* stage0, void* stage1, void* sig0, void* sig1, int rank, int num_tokens,
    int hidden_size, float eps, int tap_row_stride, int tap_col_offset,
    uintptr_t dma_stream, uintptr_t ev_ready, const uintptr_t* ev_tx_done, int max_chunks) {
    if (ex == nullptr || local_in == nullptr || residual == nullptr ||
        weight == nullptr || (out == nullptr && out_had64 == nullptr) ||
        stage0 == nullptr || stage1 == nullptr || sig0 == nullptr || sig1 == nullptr ||
        (rank != 0 && rank != 1) || num_tokens < 0 || hidden_size <= 0 ||
        hidden_size > 6144 || (int64_t)num_tokens * hidden_size > INT32_MAX) {
        return (int)cudaErrorInvalidValue;
    }
    if (out_had64 != nullptr &&
        ((hidden_size & 63) != 0 ||
         ((((uintptr_t)local_in | (uintptr_t)stage0 | (uintptr_t)stage1 |
            (uintptr_t)residual | (uintptr_t)weight | (uintptr_t)out |
            (uintptr_t)out_had64 | (uintptr_t)ar_out) & 15u) != 0))) {
        return (int)cudaErrorInvalidValue;
    }
    if (tap_dst_bf16 != nullptr &&
        (tap_col_offset < 0 || tap_row_stride < hidden_size ||
         tap_col_offset > tap_row_stride - hidden_size)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens == 0) return 0;

    const size_t num_bytes = (size_t)num_tokens * (size_t)hidden_size * sizeof(__half);
    if (dma_stream == 0 || ev_ready == 0 || ev_tx_done == nullptr ||
        max_chunks <= 1 || num_bytes < 512 * 1024) {
        return warp34_tp2_all_reduce_residual_gemma_rms_norm_hadamard_f16(
            ex, local_in, ar_out, residual, weight, out, out_had64, tap_dst_bf16,
            stage0, stage1, sig0, sig1, rank, num_tokens, hidden_size, eps,
            tap_row_stride, tap_col_offset);
    }

    int cur_dev = -1;
    cudaError_t dev_err = cudaGetDevice(&cur_dev);
    if (dev_err != cudaSuccess) return (int)dev_err;
    if (cur_dev != rank) {
        return warp34_tp2_all_reduce_residual_gemma_rms_norm_hadamard_f16(
            ex, local_in, ar_out, residual, weight, out, out_had64, tap_dst_bf16,
            stage0, stage1, sig0, sig1, rank, num_tokens, hidden_size, eps,
            tap_row_stride, tap_col_offset);
    }

    bool is_p2p = false;
    cudaError_t p2p_err = warp34_comm::query_p2p_device_stage(stage0, &is_p2p);
    if (p2p_err != cudaSuccess) return (int)p2p_err;
    if (is_p2p) {
        return warp34_tp2_all_reduce_residual_gemma_rms_norm_hadamard_f16(
            ex, local_in, ar_out, residual, weight, out, out_had64, tap_dst_bf16,
            stage0, stage1, sig0, sig1, rank, num_tokens, hidden_size, eps,
            tap_row_stride, tap_col_offset);
    }

    const int cap_blocks = warp34_comm::tp2_pcie_block_cap();
    int min_chunk_rows = (131072 + hidden_size - 1) / hidden_size;
    if (min_chunk_rows < cap_blocks) min_chunk_rows = cap_blocks;
    int k = (max_chunks > 8) ? 8 : max_chunks;
    while (k > 1 && (num_tokens / k) < min_chunk_rows) {
        k >>= 1;
    }
    if (k <= 1) {
        return warp34_tp2_all_reduce_residual_gemma_rms_norm_hadamard_f16(
            ex, local_in, ar_out, residual, weight, out, out_had64, tap_dst_bf16,
            stage0, stage1, sig0, sig1, rank, num_tokens, hidden_size, eps,
            tap_row_stride, tap_col_offset);
    }

    const int base_rows = num_tokens / k;
    cudaStream_t main_s = (cudaStream_t)ex->stream;
    cudaStream_t dma_s = (cudaStream_t)dma_stream;
    const __half* in_h = (const __half*)local_in;
    __half* ar_h = (__half*)ar_out;
    __half* res_h = (__half*)residual;
    const __half* w_h = (const __half*)weight;
    __half* out_h = (__half*)out;
    __half* out_had64_h = (__half*)out_had64;
    __nv_bfloat16* tap_h = (__nv_bfloat16*)tap_dst_bf16;
    __half* s0_h = (__half*)stage0;
    __half* s1_h = (__half*)stage1;
    __half* my_stage = (rank == 0) ? s0_h : s1_h;

    cudaError_t err = cudaEventRecord((cudaEvent_t)ev_ready, main_s);
    if (err != cudaSuccess) return (int)err;
    err = cudaStreamWaitEvent(dma_s, (cudaEvent_t)ev_ready, 0);
    if (err != cudaSuccess) return (int)err;

    for (int c = 0; c < k; ++c) {
        const int row_off = c * base_rows;
        const int chunk_rows = (c == k - 1) ? (num_tokens - row_off) : base_rows;
        const size_t elem_off = (size_t)row_off * (size_t)hidden_size;
        const size_t chunk_bytes = (size_t)chunk_rows * (size_t)hidden_size * sizeof(__half);
        err = cudaMemcpyAsync(
            my_stage + elem_off,
            in_h + elem_off,
            chunk_bytes,
            cudaMemcpyDefault,
            dma_s);
        if (err != cudaSuccess) return (int)err;
        err = cudaEventRecord((cudaEvent_t)ev_tx_done[c], dma_s);
        if (err != cudaSuccess) return (int)err;
    }

    for (int c = 0; c < k; ++c) {
        const int row_off = c * base_rows;
        const int chunk_rows = (c == k - 1) ? (num_tokens - row_off) : base_rows;
        const size_t elem_off = (size_t)row_off * (size_t)hidden_size;
        err = cudaStreamWaitEvent(main_s, (cudaEvent_t)ev_tx_done[c], 0);
        if (err != cudaSuccess) return (int)err;
        const int flags = rank | warp34_comm::kRankForceDmaTxFlag |
                          ((c + 1 < k) ? warp34_comm::kRankSkipTrailingBarrierFlag : 0);
        warp34_comm::launch_tp2_all_reduce_residual_gemma_rms_norm_f16(
            main_s,
            cap_blocks,
            in_h + elem_off,
            ar_h ? (ar_h + elem_off) : nullptr,
            res_h + elem_off,
            w_h,
            out_h ? (out_h + elem_off) : nullptr,
            out_had64_h ? (out_had64_h + elem_off) : nullptr,
            tap_h ? (tap_h + (size_t)row_off * (size_t)tap_row_stride) : nullptr,
            s0_h + elem_off,
            s1_h + elem_off,
            (warp34_comm::Signal*)sig0,
            (warp34_comm::Signal*)sig1,
            flags,
            chunk_rows,
            hidden_size,
            eps,
            tap_row_stride,
            tap_col_offset);
        err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}

extern "C" int warp34_tp2_all_reduce_residual_gemma_rms_norm_f16(
    const warp34_exec* ex, const void* local_in, void* ar_out, void* residual,
    const void* weight, void* out, void* tap_dst_bf16,
    void* stage0, void* stage1, void* sig0, void* sig1, int rank, int num_tokens,
    int hidden_size, float eps, int tap_row_stride, int tap_col_offset) {
    if (out == nullptr) return (int)cudaErrorInvalidValue;
    return warp34_tp2_all_reduce_residual_gemma_rms_norm_hadamard_f16(
        ex, local_in, ar_out, residual, weight, out, nullptr, tap_dst_bf16,
        stage0, stage1, sig0, sig1, rank, num_tokens, hidden_size, eps,
        tap_row_stride, tap_col_offset);
}

extern "C" int warp34_tp2_all_reduce_bf16(const warp34_exec* ex, const void* local_in, void* out,
                                       void* stage0, void* stage1,
                                       void* sig0, void* sig1, int rank, int num_elems) {
    if (ex == nullptr || local_in == nullptr || out == nullptr ||
        stage0 == nullptr || stage1 == nullptr || sig0 == nullptr || sig1 == nullptr ||
        (rank != 0 && rank != 1) || num_elems <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    bool is_p2p = false;
    cudaError_t p2p_err = warp34_comm::query_p2p_device_stage(stage0, &is_p2p);
    if (p2p_err != cudaSuccess) return (int)p2p_err;
    const size_t num_bytes = (size_t)num_elems * sizeof(__nv_bfloat16);
    if (!is_p2p && num_bytes >= warp34_comm::kDmaThresholdBytes) {
        cudaError_t cpy_err = cudaMemcpyAsync(
            (rank == 0) ? stage0 : stage1, local_in, num_bytes,
            cudaMemcpyDefault, (cudaStream_t)ex->stream);
        if (cpy_err != cudaSuccess) return (int)cpy_err;
    }
    int blocks = (num_elems + warp34_comm::kVec8F16ElemsPerBlock - 1) / warp34_comm::kVec8F16ElemsPerBlock;
    const int cap = warp34_comm::tp2_comm_block_cap(is_p2p);
    if (blocks > cap) blocks = cap;
    if (blocks < 1) blocks = 1;
    const int rank_and_flags = rank | (is_p2p ? warp34_comm::kRankP2pFlag : 0);
    warp34_comm::tp2_all_reduce_bf16_kernel<<<blocks, 512, 0, (cudaStream_t)ex->stream>>>(
        (const __nv_bfloat16*)local_in, (__nv_bfloat16*)out,
        (__nv_bfloat16*)stage0, (__nv_bfloat16*)stage1,
        (warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1,
        rank_and_flags, num_elems);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp2_all_reduce_f32(const warp34_exec* ex, const float* local_in, float* out,
                                      float* stage0, float* stage1,
                                      void* sig0, void* sig1, int rank, int num_elems) {
    if (ex == nullptr || local_in == nullptr || out == nullptr ||
        stage0 == nullptr || stage1 == nullptr || sig0 == nullptr || sig1 == nullptr ||
        (rank != 0 && rank != 1) || num_elems <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    bool is_p2p = false;
    cudaError_t p2p_err = warp34_comm::query_p2p_device_stage(stage0, &is_p2p);
    if (p2p_err != cudaSuccess) return (int)p2p_err;
    const size_t num_bytes = (size_t)num_elems * sizeof(float);
    if (!is_p2p && num_bytes >= warp34_comm::kDmaThresholdBytes) {
        cudaError_t cpy_err = cudaMemcpyAsync(
            (rank == 0) ? stage0 : stage1, local_in, num_bytes,
            cudaMemcpyDefault, (cudaStream_t)ex->stream);
        if (cpy_err != cudaSuccess) return (int)cpy_err;
    }
    int blocks = (num_elems + warp34_comm::kVec4F32ElemsPerBlock - 1) / warp34_comm::kVec4F32ElemsPerBlock;
    const int cap = warp34_comm::tp2_comm_block_cap(is_p2p);
    if (blocks > cap) blocks = cap;
    if (blocks < 1) blocks = 1;
    const int rank_and_flags = rank | (is_p2p ? warp34_comm::kRankP2pFlag : 0);
    warp34_comm::tp2_all_reduce_f32_kernel<<<blocks, 512, 0, (cudaStream_t)ex->stream>>>(
        local_in, out, stage0, stage1,
        (warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1,
        rank_and_flags, num_elems);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp2_broadcast_i32(const warp34_exec* ex, const int32_t* src_rank0, int32_t* out,
                                     int32_t* stage0, int32_t* stage1,
                                     void* sig0, void* sig1, int rank, int num_elems) {
    if (ex == nullptr || (rank == 0 && src_rank0 == nullptr) || out == nullptr ||
        stage0 == nullptr || stage1 == nullptr || sig0 == nullptr || sig1 == nullptr ||
        (rank != 0 && rank != 1) || num_elems <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    warp34_comm::tp2_broadcast_i32_kernel<<<1, 256, 0, (cudaStream_t)ex->stream>>>(
        src_rank0, out, stage0, stage1,
        (warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1,
        rank, num_elems);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp2_all_gather_top1_f32_i32(
    const warp34_exec* ex, const float* local_max_val, const int32_t* local_max_id,
    float* global_max_val, int32_t* global_max_id, void* stage0, void* stage1,
    void* sig0, void* sig1, int rank, int num_rows) {
    if (ex == nullptr || local_max_val == nullptr || local_max_id == nullptr ||
        global_max_val == nullptr || global_max_id == nullptr ||
        stage0 == nullptr || stage1 == nullptr || sig0 == nullptr || sig1 == nullptr ||
        (rank != 0 && rank != 1) || num_rows <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    warp34_comm::tp2_all_gather_top1_f32_i32_kernel<<<1, 256, 0, (cudaStream_t)ex->stream>>>(
        local_max_val, local_max_id, global_max_val, global_max_id,
        (warp34_comm::Top1Pair*)stage0, (warp34_comm::Top1Pair*)stage1,
        (warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1,
        rank, num_rows);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp2_gather_vocab_f16(
    const warp34_exec* ex, const void* local_logits_f16, void* rank0_full_logits_f16,
    void* stage0, void* stage1, void* sig0, void* sig1, int rank, int num_rows, int local_vocab_size) {
    (void)stage0;
    if (ex == nullptr || local_logits_f16 == nullptr ||
        (rank == 0 && rank0_full_logits_f16 == nullptr) ||
        stage1 == nullptr || sig0 == nullptr || sig1 == nullptr ||
        (rank != 0 && rank != 1) || num_rows <= 0 || local_vocab_size <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    bool is_p2p = false;
    cudaError_t p2p_err = warp34_comm::query_p2p_device_stage(stage1, &is_p2p);
    if (p2p_err != cudaSuccess) return (int)p2p_err;
    const int num_elems = num_rows * local_vocab_size;
    int blocks = (num_elems + warp34_comm::kVec8F16ElemsPerBlock - 1) / warp34_comm::kVec8F16ElemsPerBlock;
    const int cap = warp34_comm::tp2_comm_block_cap(is_p2p);
    if (blocks > cap) blocks = cap;
    if (blocks < 1) blocks = 1;
    warp34_comm::tp2_gather_vocab_f16_kernel<<<blocks, 512, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)local_logits_f16, (__half*)rank0_full_logits_f16, (__half*)stage1,
        (warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1, rank, num_rows, local_vocab_size);
    return (int)cudaGetLastError();
}

extern "C" int warp34_device_can_enable_p2p(int dev_a, int dev_b, int require_native_atomic, int* out_can_p2p) {
    if (out_can_p2p == nullptr) return (int)cudaErrorInvalidValue;
    *out_can_p2p = 0;
    if (dev_a < 0 || dev_b < 0) return (int)cudaErrorInvalidDevice;
    if (dev_a == dev_b) {
        *out_can_p2p = 1;
        return 0;
    }
    int can_ab = 0;
    int can_ba = 0;
    cudaError_t err = cudaDeviceCanAccessPeer(&can_ab, dev_a, dev_b);
    if (err != cudaSuccess) return (int)err;
    err = cudaDeviceCanAccessPeer(&can_ba, dev_b, dev_a);
    if (err != cudaSuccess) return (int)err;
    if (!can_ab || !can_ba) {
        return 0;
    }
    if (require_native_atomic) {
        int atomic_ab = 0;
        int atomic_ba = 0;
        err = cudaDeviceGetP2PAttribute(&atomic_ab, cudaDevP2PAttrNativeAtomicSupported, dev_a, dev_b);
        if (err != cudaSuccess) return (int)err;
        err = cudaDeviceGetP2PAttribute(&atomic_ba, cudaDevP2PAttrNativeAtomicSupported, dev_b, dev_a);
        if (err != cudaSuccess) return (int)err;
        if (!atomic_ab || !atomic_ba) {
            return 0;
        }
    }
    int prev_dev = 0;
    (void)cudaGetDevice(&prev_dev);
    err = cudaSetDevice(dev_a);
    if (err != cudaSuccess) return (int)err;
    err = cudaDeviceEnablePeerAccess(dev_b, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
    } else if (err != cudaSuccess) {
        (void)cudaSetDevice(prev_dev);
        return (int)err;
    }
    err = cudaSetDevice(dev_b);
    if (err != cudaSuccess) {
        (void)cudaSetDevice(prev_dev);
        return (int)err;
    }
    err = cudaDeviceEnablePeerAccess(dev_a, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
    } else if (err != cudaSuccess) {
        (void)cudaSetDevice(prev_dev);
        return (int)err;
    }
    (void)cudaSetDevice(prev_dev);
    *out_can_p2p = 1;
    return 0;
}

extern "C" int warp34_tp4_all_reduce_f16(
    const warp34_exec* ex, const void* local_in, void* out,
    void* stage0, void* stage1, void* stage2, void* stage3,
    void* sig0, void* sig1, void* sig2, void* sig3, int rank, int num_elems) {
    if (ex == nullptr || local_in == nullptr || out == nullptr ||
        stage0 == nullptr || stage1 == nullptr || stage2 == nullptr || stage3 == nullptr ||
        sig0 == nullptr || sig1 == nullptr || sig2 == nullptr || sig3 == nullptr ||
        rank < 0 || rank >= 4 || num_elems <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    int blocks = (num_elems + warp34_comm::kVec8F16ElemsPerBlock - 1) / warp34_comm::kVec8F16ElemsPerBlock;
    int cap = warp34_comm::tp4_block_cap(num_elems <= 36 * 5120);
    if (num_elems <= 36 * 5120 && cap > 16) cap = 16;
    if (blocks > cap) blocks = cap;
    if (blocks < 1) blocks = 1;
    warp34_comm::Tp4Ptrs ptrs{
        {stage0, stage1, stage2, stage3},
        {(warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1, (warp34_comm::Signal*)sig2, (warp34_comm::Signal*)sig3},
    };
    warp34_comm::tp4_all_reduce_f16_kernel<<<blocks, 512, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)local_in, (__half*)out, ptrs, rank, num_elems);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp4_all_reduce_residual_gemma_rms_norm_hadamard_f16(
    const warp34_exec* ex, const void* local_in, void* ar_out, void* residual,
    const void* weight, void* out, void* out_had64, void* tap_dst_bf16,
    void* stage0, void* stage1, void* stage2, void* stage3,
    void* sig0, void* sig1, void* sig2, void* sig3, int rank, int num_tokens,
    int hidden_size, float eps, int tap_row_stride, int tap_col_offset) {
    if (ex == nullptr || local_in == nullptr || residual == nullptr ||
        weight == nullptr || (out == nullptr && out_had64 == nullptr) ||
        stage0 == nullptr || stage1 == nullptr || stage2 == nullptr || stage3 == nullptr ||
        sig0 == nullptr || sig1 == nullptr || sig2 == nullptr || sig3 == nullptr ||
        rank < 0 || rank >= 4 || num_tokens < 0 || hidden_size <= 0 || hidden_size > 6144) {
        return (int)cudaErrorInvalidValue;
    }
    if (out_had64 != nullptr &&
        ((hidden_size & 63) != 0 ||
         ((((uintptr_t)local_in | (uintptr_t)stage0 | (uintptr_t)stage1 |
            (uintptr_t)stage2 | (uintptr_t)stage3 | (uintptr_t)residual |
            (uintptr_t)weight | (uintptr_t)out | (uintptr_t)out_had64 |
            (uintptr_t)ar_out) & 15u) != 0))) {
        return (int)cudaErrorInvalidValue;
    }
    if (tap_dst_bf16 != nullptr &&
        (tap_col_offset < 0 || tap_row_stride < hidden_size ||
         tap_col_offset > tap_row_stride - hidden_size)) {
        return (int)cudaErrorInvalidValue;
    }
    if (num_tokens == 0) return 0;
    int blocks = num_tokens;
    const int cap = warp34_comm::tp4_pcie_block_cap();
    if (blocks > cap) blocks = cap;
    warp34_comm::Tp4Ptrs ptrs{
        {stage0, stage1, stage2, stage3},
        {(warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1, (warp34_comm::Signal*)sig2, (warp34_comm::Signal*)sig3},
    };
    if (hidden_size <= 2560) {
        warp34_comm::tp4_all_reduce_residual_gemma_rms_norm_f16_kernel<256, 10>
            <<<blocks, 256, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)local_in, (__half*)ar_out, (__half*)residual,
                (const __half*)weight, (__half*)out, (__half*)out_had64,
                (__nv_bfloat16*)tap_dst_bf16, ptrs,
                rank, num_tokens, hidden_size, eps, tap_row_stride, tap_col_offset);
    } else if (hidden_size <= 4096) {
        warp34_comm::tp4_all_reduce_residual_gemma_rms_norm_f16_kernel<256, 16>
            <<<blocks, 256, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)local_in, (__half*)ar_out, (__half*)residual,
                (const __half*)weight, (__half*)out, (__half*)out_had64,
                (__nv_bfloat16*)tap_dst_bf16, ptrs,
                rank, num_tokens, hidden_size, eps, tap_row_stride, tap_col_offset);
    } else if (hidden_size <= 5120) {
        warp34_comm::tp4_all_reduce_residual_gemma_rms_norm_f16_kernel<512, 10>
            <<<blocks, 512, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)local_in, (__half*)ar_out, (__half*)residual,
                (const __half*)weight, (__half*)out, (__half*)out_had64,
                (__nv_bfloat16*)tap_dst_bf16, ptrs,
                rank, num_tokens, hidden_size, eps, tap_row_stride, tap_col_offset);
    } else {
        warp34_comm::tp4_all_reduce_residual_gemma_rms_norm_f16_kernel<512, 12>
            <<<blocks, 512, 0, (cudaStream_t)ex->stream>>>(
                (const __half*)local_in, (__half*)ar_out, (__half*)residual,
                (const __half*)weight, (__half*)out, (__half*)out_had64,
                (__nv_bfloat16*)tap_dst_bf16, ptrs,
                rank, num_tokens, hidden_size, eps, tap_row_stride, tap_col_offset);
    }
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp4_all_reduce_residual_gemma_rms_norm_f16(
    const warp34_exec* ex, const void* local_in, void* ar_out, void* residual,
    const void* weight, void* out, void* tap_dst_bf16,
    void* stage0, void* stage1, void* stage2, void* stage3,
    void* sig0, void* sig1, void* sig2, void* sig3, int rank, int num_tokens,
    int hidden_size, float eps, int tap_row_stride, int tap_col_offset) {
    if (out == nullptr) return (int)cudaErrorInvalidValue;
    return warp34_tp4_all_reduce_residual_gemma_rms_norm_hadamard_f16(
        ex, local_in, ar_out, residual, weight, out, nullptr, tap_dst_bf16,
        stage0, stage1, stage2, stage3, sig0, sig1, sig2, sig3,
        rank, num_tokens, hidden_size, eps, tap_row_stride, tap_col_offset);
}

extern "C" int warp34_tp4_all_reduce_bf16(
    const warp34_exec* ex, const void* local_in, void* out,
    void* stage0, void* stage1, void* stage2, void* stage3,
    void* sig0, void* sig1, void* sig2, void* sig3, int rank, int num_elems) {
    if (ex == nullptr || local_in == nullptr || out == nullptr ||
        stage0 == nullptr || stage1 == nullptr || stage2 == nullptr || stage3 == nullptr ||
        sig0 == nullptr || sig1 == nullptr || sig2 == nullptr || sig3 == nullptr ||
        rank < 0 || rank >= 4 || num_elems <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    int blocks = (num_elems + warp34_comm::kVec8F16ElemsPerBlock - 1) / warp34_comm::kVec8F16ElemsPerBlock;
    int cap = warp34_comm::tp4_block_cap(num_elems <= 36 * 5120);
    if (num_elems <= 36 * 5120 && cap > 16) cap = 16;
    if (blocks > cap) blocks = cap;
    if (blocks < 1) blocks = 1;
    warp34_comm::Tp4Ptrs ptrs{
        {stage0, stage1, stage2, stage3},
        {(warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1, (warp34_comm::Signal*)sig2, (warp34_comm::Signal*)sig3},
    };
    warp34_comm::tp4_all_reduce_bf16_kernel<<<blocks, 512, 0, (cudaStream_t)ex->stream>>>(
        (const __nv_bfloat16*)local_in, (__nv_bfloat16*)out, ptrs, rank, num_elems);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp4_all_reduce_f32(
    const warp34_exec* ex, const float* local_in, float* out,
    float* stage0, float* stage1, float* stage2, float* stage3,
    void* sig0, void* sig1, void* sig2, void* sig3, int rank, int num_elems) {
    if (ex == nullptr || local_in == nullptr || out == nullptr ||
        stage0 == nullptr || stage1 == nullptr || stage2 == nullptr || stage3 == nullptr ||
        sig0 == nullptr || sig1 == nullptr || sig2 == nullptr || sig3 == nullptr ||
        rank < 0 || rank >= 4 || num_elems <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    int blocks = (num_elems + warp34_comm::kVec4F32ElemsPerBlock - 1) / warp34_comm::kVec4F32ElemsPerBlock;
    int cap = warp34_comm::tp4_block_cap(num_elems <= 36 * 5120);
    if (num_elems <= 36 * 5120 && cap > 16) cap = 16;
    if (blocks > cap) blocks = cap;
    if (blocks < 1) blocks = 1;
    warp34_comm::Tp4Ptrs ptrs{
        {stage0, stage1, stage2, stage3},
        {(warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1, (warp34_comm::Signal*)sig2, (warp34_comm::Signal*)sig3},
    };
    warp34_comm::tp4_all_reduce_f32_kernel<<<blocks, 512, 0, (cudaStream_t)ex->stream>>>(
        local_in, out, ptrs, rank, num_elems);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp4_broadcast_i32(
    const warp34_exec* ex, const int32_t* src_rank0, int32_t* out,
    int32_t* stage0, int32_t* stage1, int32_t* stage2, int32_t* stage3,
    void* sig0, void* sig1, void* sig2, void* sig3, int rank, int num_elems) {
    if (ex == nullptr || (rank == 0 && src_rank0 == nullptr) || out == nullptr ||
        stage0 == nullptr || stage1 == nullptr || stage2 == nullptr || stage3 == nullptr ||
        sig0 == nullptr || sig1 == nullptr || sig2 == nullptr || sig3 == nullptr ||
        rank < 0 || rank >= 4 || num_elems <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    warp34_comm::Tp4Ptrs ptrs{
        {stage0, stage1, stage2, stage3},
        {(warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1, (warp34_comm::Signal*)sig2, (warp34_comm::Signal*)sig3},
    };
    warp34_comm::tp4_broadcast_i32_kernel<<<1, 256, 0, (cudaStream_t)ex->stream>>>(
        src_rank0, out, ptrs, rank, num_elems);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp4_all_gather_top1_f32_i32(
    const warp34_exec* ex, const float* local_max_val, const int32_t* local_max_id,
    float* global_max_val, int32_t* global_max_id,
    void* stage0, void* stage1, void* stage2, void* stage3,
    void* sig0, void* sig1, void* sig2, void* sig3, int rank, int num_rows) {
    if (ex == nullptr || local_max_val == nullptr || local_max_id == nullptr ||
        global_max_val == nullptr || global_max_id == nullptr ||
        stage0 == nullptr || stage1 == nullptr || stage2 == nullptr || stage3 == nullptr ||
        sig0 == nullptr || sig1 == nullptr || sig2 == nullptr || sig3 == nullptr ||
        rank < 0 || rank >= 4 || num_rows <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    warp34_comm::Tp4Ptrs ptrs{
        {stage0, stage1, stage2, stage3},
        {(warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1, (warp34_comm::Signal*)sig2, (warp34_comm::Signal*)sig3},
    };
    warp34_comm::tp4_all_gather_top1_f32_i32_kernel<<<1, 256, 0, (cudaStream_t)ex->stream>>>(
        local_max_val, local_max_id, global_max_val, global_max_id, ptrs, rank, num_rows);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp4_gather_vocab_f16(
    const warp34_exec* ex, const void* local_logits_f16, void* rank0_full_logits_f16,
    void* stage0, void* stage1, void* stage2, void* stage3,
    void* sig0, void* sig1, void* sig2, void* sig3, int rank, int num_rows, int local_vocab_size) {
    if (ex == nullptr || local_logits_f16 == nullptr ||
        (rank == 0 && rank0_full_logits_f16 == nullptr) ||
        stage1 == nullptr || stage2 == nullptr || stage3 == nullptr ||
        sig0 == nullptr || sig1 == nullptr || sig2 == nullptr || sig3 == nullptr ||
        rank < 0 || rank >= 4 || num_rows <= 0 || local_vocab_size <= 0) {
        return (int)cudaErrorInvalidValue;
    }
    const int num_elems = num_rows * local_vocab_size;
    int blocks = (num_elems + 511) / 512;
    const int cap = warp34_comm::tp4_block_cap(num_elems <= 36 * 5120);
    if (blocks > cap) blocks = cap;
    if (blocks < 1) blocks = 1;
    warp34_comm::Tp4Ptrs ptrs{
        {stage0, stage1, stage2, stage3},
        {(warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1, (warp34_comm::Signal*)sig2, (warp34_comm::Signal*)sig3},
    };
    warp34_comm::tp4_gather_vocab_f16_kernel<<<blocks, 512, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)local_logits_f16, (__half*)rank0_full_logits_f16, ptrs, rank, num_rows, local_vocab_size);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp2_all_gather_topk_f32_i32(
    const warp34_exec* ex, const float* local_vals, const int32_t* local_ids,
    float* global_vals, int32_t* global_ids, void* stage0, void* stage1,
    void* sig0, void* sig1, int rank, int num_rows, int top_k) {
    if (!ex || !local_vals || !local_ids || !global_vals || !global_ids ||
        !stage0 || !stage1 || !sig0 || !sig1 || (rank != 0 && rank != 1) ||
        num_rows <= 0 || top_k <= 0 || top_k > 32 ||
        (int64_t)num_rows * top_k > 65536) {
        return (int)cudaErrorInvalidValue;
    }
    warp34_comm::tp2_all_gather_topk_f32_i32_kernel<<<1, 256, 0, (cudaStream_t)ex->stream>>>(
        local_vals, local_ids, global_vals, global_ids,
        (warp34_comm::Top1Pair*)stage0, (warp34_comm::Top1Pair*)stage1,
        (warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1, rank, num_rows, top_k);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp4_all_gather_topk_f32_i32(
    const warp34_exec* ex, const float* local_vals, const int32_t* local_ids,
    float* global_vals, int32_t* global_ids, void* stage0, void* stage1,
    void* stage2, void* stage3, void* sig0, void* sig1, void* sig2, void* sig3,
    int rank, int num_rows, int top_k) {
    if (!ex || !local_vals || !local_ids || !global_vals || !global_ids ||
        !stage0 || !stage1 || !stage2 || !stage3 || !sig0 || !sig1 || !sig2 || !sig3 ||
        rank < 0 || rank >= 4 || num_rows <= 0 || top_k <= 0 || top_k > 32 ||
        (int64_t)num_rows * top_k > 65536) {
        return (int)cudaErrorInvalidValue;
    }
    warp34_comm::Tp4Ptrs ptrs{
        {stage0, stage1, stage2, stage3},
        {(warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1, (warp34_comm::Signal*)sig2, (warp34_comm::Signal*)sig3},
    };
    warp34_comm::tp4_all_gather_topk_f32_i32_kernel<<<1, 256, 0, (cudaStream_t)ex->stream>>>(
        local_vals, local_ids, global_vals, global_ids, ptrs, rank, num_rows, top_k);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp2_all_reduce_hc_combine_tap_f16(
    const warp34_exec* ex, const void* residual_in, const void* local_block_out,
    void* ar_out, const float* inject_weights, const void* ple_delta,
    void* residual_out, void* tap_bf16_out, const uint8_t* valid_token_mask,
    void* stage0, void* stage1, void* sig0, void* sig1, int rank, int num_tokens,
    int hc_count, int hidden_size, int tap_stride_elems, int tap_offset_elems) {
    if (!ex || !residual_in || !local_block_out || !inject_weights || !residual_out ||
        !stage0 || !stage1 || !sig0 || !sig1 || (rank != 0 && rank != 1) ||
        num_tokens <= 0 || hc_count <= 0 || hc_count > 8 || hidden_size <= 0 || hidden_size > 6144 ||
        (int64_t)num_tokens * hidden_size > (INT32_MAX / 2) ||
        (tap_bf16_out != nullptr && (tap_offset_elems < 0 || tap_stride_elems < tap_offset_elems + hidden_size))) {
        return (int)cudaErrorInvalidValue;
    }
    bool is_p2p = false;
    cudaError_t p2p_err = warp34_comm::query_p2p_device_stage(stage0, &is_p2p);
    if (p2p_err != cudaSuccess) return (int)p2p_err;
    const size_t num_bytes = (size_t)num_tokens * (size_t)hidden_size * sizeof(__half);
    if (!is_p2p && num_bytes >= warp34_comm::kDmaThresholdBytes) {
        cudaError_t cpy_err = cudaMemcpyAsync(
            (rank == 0) ? stage0 : stage1, local_block_out, num_bytes,
            cudaMemcpyDefault, (cudaStream_t)ex->stream);
        if (cpy_err != cudaSuccess) return (int)cpy_err;
    }
    const int cap = warp34_comm::tp2_comm_block_cap(is_p2p);
    const int blocks = (num_tokens > cap) ? cap : num_tokens;
    const unsigned threads = (hidden_size > 2048) ? 512u : 256u;
    const int rank_and_flags = rank | (is_p2p ? warp34_comm::kRankP2pFlag : 0);
    warp34_comm::tp2_all_reduce_hc_combine_tap_f16_kernel<<<blocks, threads, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)residual_in, (const __half*)local_block_out, (__half*)ar_out,
        inject_weights, (const __half*)ple_delta, (__half*)residual_out,
        (__nv_bfloat16*)tap_bf16_out, valid_token_mask,
        (__half*)stage0, (__half*)stage1, (warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1,
        rank_and_flags, num_tokens, hc_count, hidden_size, tap_stride_elems, tap_offset_elems);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp4_all_reduce_hc_combine_tap_f16(
    const warp34_exec* ex, const void* residual_in, const void* local_block_out,
    void* ar_out, const float* inject_weights, const void* ple_delta,
    void* residual_out, void* tap_bf16_out, const uint8_t* valid_token_mask,
    void* stage0, void* stage1, void* stage2, void* stage3,
    void* sig0, void* sig1, void* sig2, void* sig3, int rank, int num_tokens,
    int hc_count, int hidden_size, int tap_stride_elems, int tap_offset_elems) {
    if (!ex || !residual_in || !local_block_out || !inject_weights || !residual_out ||
        !stage0 || !stage1 || !stage2 || !stage3 || !sig0 || !sig1 || !sig2 || !sig3 ||
        rank < 0 || rank >= 4 || num_tokens <= 0 || hc_count <= 0 || hc_count > 8 ||
        hidden_size <= 0 || hidden_size > 6144 || (int64_t)num_tokens * hidden_size > (INT32_MAX / 2) ||
        (tap_bf16_out != nullptr && (tap_offset_elems < 0 || tap_stride_elems < tap_offset_elems + hidden_size))) {
        return (int)cudaErrorInvalidValue;
    }
    int cap = warp34_comm::tp4_block_cap(num_tokens * hidden_size <= 36 * 5120);
    if (num_tokens * hidden_size <= 36 * 5120 && cap > 16) cap = 16;
    const int blocks = (num_tokens > cap) ? cap : num_tokens;
    const unsigned threads = (hidden_size > 2048) ? 512u : 256u;
    warp34_comm::Tp4Ptrs ptrs{
        {stage0, stage1, stage2, stage3},
        {(warp34_comm::Signal*)sig0, (warp34_comm::Signal*)sig1, (warp34_comm::Signal*)sig2, (warp34_comm::Signal*)sig3},
    };
    warp34_comm::tp4_all_reduce_hc_combine_tap_f16_kernel<<<blocks, threads, 0, (cudaStream_t)ex->stream>>>(
        (const __half*)residual_in, (const __half*)local_block_out, (__half*)ar_out,
        inject_weights, (const __half*)ple_delta, (__half*)residual_out,
        (__nv_bfloat16*)tap_bf16_out, valid_token_mask, ptrs,
        rank, num_tokens, hc_count, hidden_size, tap_stride_elems, tap_offset_elems);
    return (int)cudaGetLastError();
}

extern "C" int warp34_tp2_warmup(void) {
    cudaFuncAttributes attr;
    #define WARM(fn) do { cudaError_t err = cudaFuncGetAttributes(&attr, (fn)); if (err != cudaSuccess) return (int)err; } while (0)
    WARM(warp34_comm::tp2_all_reduce_f16_kernel);
    WARM(warp34_comm::tp2_all_reduce_rx_chunk_f16_kernel);
    WARM(warp34_comm::tp2_all_reduce_bf16_kernel);
    WARM(warp34_comm::tp2_all_reduce_f32_kernel);
    WARM((warp34_comm::tp2_all_reduce_residual_gemma_rms_norm_f16_kernel<256, 10>));
    WARM((warp34_comm::tp2_all_reduce_residual_gemma_rms_norm_f16_kernel<256, 16>));
    WARM((warp34_comm::tp2_all_reduce_residual_gemma_rms_norm_f16_kernel<512, 10>));
    WARM((warp34_comm::tp2_all_reduce_residual_gemma_rms_norm_f16_kernel<512, 12>));
    WARM((warp34_comm::tp2_all_reduce_sandwich_rms_norm_f16_kernel<256, 1>));
    WARM((warp34_comm::tp2_all_reduce_sandwich_rms_norm_f16_kernel<512, 1>));
    WARM((warp34_comm::tp2_all_reduce_sandwich_rms_norm_f16_kernel<512, 2>));
    WARM(warp34_comm::tp2_all_gather_top1_f32_i32_kernel);
    WARM(warp34_comm::tp2_gather_vocab_f16_kernel);
    WARM(warp34_comm::tp2_broadcast_i32_kernel);
    WARM(warp34_comm::tp4_all_reduce_f16_kernel);
    WARM((warp34_comm::tp4_all_reduce_residual_gemma_rms_norm_f16_kernel<256, 10>));
    WARM((warp34_comm::tp4_all_reduce_residual_gemma_rms_norm_f16_kernel<256, 16>));
    WARM((warp34_comm::tp4_all_reduce_residual_gemma_rms_norm_f16_kernel<512, 10>));
    WARM((warp34_comm::tp4_all_reduce_residual_gemma_rms_norm_f16_kernel<512, 12>));
    WARM(warp34_comm::tp4_all_reduce_bf16_kernel);
    WARM(warp34_comm::tp4_all_reduce_f32_kernel);
    WARM(warp34_comm::tp4_all_gather_top1_f32_i32_kernel);
    WARM(warp34_comm::tp4_gather_vocab_f16_kernel);
    WARM(warp34_comm::tp4_broadcast_i32_kernel);
    WARM(warp34_comm::tp2_all_gather_topk_f32_i32_kernel);
    WARM(warp34_comm::tp4_all_gather_topk_f32_i32_kernel);
    WARM(warp34_comm::tp2_all_reduce_hc_combine_tap_f16_kernel);
    WARM(warp34_comm::tp4_all_reduce_hc_combine_tap_f16_kernel);
    #undef WARM
    return (int)cudaSuccess;
}
