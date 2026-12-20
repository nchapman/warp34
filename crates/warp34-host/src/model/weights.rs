//! Host quantization, weight loading, and device linear/FFN projections.

use super::*;
pub use crate::loader::{
    HADAMARD_BLOCK_16, HADAMARD_BLOCK_64, SUPPORTED_HADAMARD_BLOCKS,
    is_valid_hadamard_block_for_dim,
};

pub const FP16_ELEM_BYTES: usize = 2;
pub const HADAMARD_WORKSPACE_ALIGN_BYTES: usize = 16;
pub const PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE: usize = 6144;
pub const PRODUCER_FUSED_H64_SANDWICH_MAX_HIDDEN_SIZE: usize = 8192;
pub const MARLIN_TILE_N: usize = 64;
pub const MARLIN_TILE_K_W4: usize = 128;
pub const MARLIN_GROUP_BLOCK_K: usize = 16;
pub const MARLIN_CHANNELWISE_GROUP_BLOCKS: i32 = -1;
pub const U2B2_PACKED_ZERO_WORD: u32 = 0xaaaa_aaaa;
pub const U2_CRUMBS_PER_U32: usize = 16;
pub const U4B8_PACKED_ZERO_WORD: u32 = 0x8888_8888;
pub const U4_NIBBLES_PER_U32: usize = 8;
pub const U8_BYTES_PER_U32: usize = 4;
pub const DEVICE_SCRATCH_ALIGNMENT_BYTES: usize = 256;
pub const SMALL_N_GEMM_ALWAYS_MAX_N: usize = 256;
pub const SMALL_N_GEMM_ALWAYS_MAX_K: usize = 5120;
pub const SMALL_N_GEMM_ROUTER_512_MAX_N: usize = 512;
pub const SMALL_N_GEMM_DECODE_MAX_N: usize = 2048;
pub const SMALL_N_GEMM_DECODE_MAX_DIM: usize = 9216;
pub const SMALL_N_GEMM_PLE_MAX_N: usize = 18432;
pub const SMALL_N_GEMM_WIDE_N_MIN_K: usize = 2048;
pub const SMALL_N_GEMM_DECODE_MAX_M: usize = 16;
pub const SMALL_N_GEMM_K_ALIGN: usize = 8;

#[inline]
pub const fn align_up_hadamard_workspace(bytes: usize) -> usize {
    let mask = HADAMARD_WORKSPACE_ALIGN_BYTES - 1;
    bytes.saturating_add(mask) & !mask
}

#[inline]
pub const fn align_up_scratch(bytes: usize) -> Option<usize> {
    let mask = DEVICE_SCRATCH_ALIGNMENT_BYTES - 1;
    match bytes.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

#[cfg(feature = "cuda")]
pub enum LinearProj {
    /// Logical projection backed by padded Marlin weights in the Hadamard basis.
    Hadamard {
        inner: Box<Self>,
        size_n: usize,
        size_k: usize,
        block_size: usize,
        pre_signs_ptr: u64,
    },
    WithLora {
        inner: Box<Self>,
        lora: Box<crate::lora::DeviceLoraStack>,
    },
    MarlinW2A16 {
        b_q_weight_ptr: u64,
        b_scales_ptr: u64,
        size_n: usize,
        size_k: usize,
        group_blocks: i32,
        code_offset_half: bool,
    },
    MarlinW4A16 {
        b_q_weight_ptr: u64,
        b_scales_ptr: u64,
        size_n: usize,
        size_k: usize,
        group_blocks: i32,
    },
    MarlinW4A16Zp {
        b_q_weight_ptr: u64,
        b_scales_ptr: u64,
        b_zeros_ptr: u64,
        size_n: usize,
        size_k: usize,
        group_blocks: i32,
    },
    MarlinW8A16 {
        b_q_weight_ptr: u64,
        b_scales_ptr: u64,
        size_n: usize,
        size_k: usize,
        group_blocks: i32,
    },
    Ternary5Trit {
        packed_ptr: u64,
        size_n: usize,
        size_k: usize,
    },
    AffineInt4G256 {
        b_q_weight_ptr: u64,
        b_scales_ptr: u64,
        bias_t_ptr: u64,
        size_n: usize,
        size_n_pad: usize,
        size_k: usize,
    },
    DenseF16 {
        weight_ptr: u64,
        size_n: usize,
        size_k: usize,
    },
}

#[cfg(feature = "cuda")]
impl LinearProj {
    pub fn size_n(&self) -> usize {
        match self {
            Self::WithLora { inner, .. } => inner.size_n(),
            Self::Hadamard { size_n, .. }
            | Self::MarlinW2A16 { size_n, .. }
            | Self::MarlinW4A16 { size_n, .. }
            | Self::MarlinW4A16Zp { size_n, .. }
            | Self::MarlinW8A16 { size_n, .. }
            | Self::Ternary5Trit { size_n, .. }
            | Self::AffineInt4G256 { size_n, .. }
            | Self::DenseF16 { size_n, .. } => *size_n,
        }
    }

    pub fn size_k(&self) -> usize {
        match self {
            Self::WithLora { inner, .. } => inner.size_k(),
            Self::Hadamard { size_k, .. }
            | Self::MarlinW2A16 { size_k, .. }
            | Self::MarlinW4A16 { size_k, .. }
            | Self::MarlinW4A16Zp { size_k, .. }
            | Self::MarlinW8A16 { size_k, .. }
            | Self::Ternary5Trit { size_k, .. }
            | Self::AffineInt4G256 { size_k, .. }
            | Self::DenseF16 { size_k, .. } => *size_k,
        }
    }

    pub fn byte_footprint(&self) -> usize {
        match self {
            Self::Hadamard { inner, .. } | Self::WithLora { inner, .. } => inner.byte_footprint(),
            Self::MarlinW2A16 {
                size_n,
                size_k,
                group_blocks,
                ..
            } => {
                let groups = if *group_blocks < 0 {
                    1
                } else {
                    size_k / (*group_blocks as usize * MARLIN_GROUP_BLOCK_K)
                };
                (size_n * size_k / 4) + (size_n * groups * 2)
            }
            Self::MarlinW4A16 {
                size_n,
                size_k,
                group_blocks,
                ..
            } => {
                let groups = if *group_blocks < 0 {
                    1
                } else {
                    size_k / (*group_blocks as usize * MARLIN_GROUP_BLOCK_K)
                };
                (size_n * size_k / 2) + (size_n * groups * 2)
            }
            Self::MarlinW4A16Zp {
                size_n,
                size_k,
                group_blocks,
                ..
            } => {
                let g = (*group_blocks as usize) * MARLIN_GROUP_BLOCK_K;
                (size_n * size_k / 2) + (size_n * (size_k / g) * 2) + ((size_n / 2) * (size_k / g))
            }
            Self::MarlinW8A16 {
                size_n,
                size_k,
                group_blocks,
                ..
            } => {
                let num_groups = if *group_blocks < 0 {
                    1
                } else {
                    size_k / ((*group_blocks as usize) * MARLIN_GROUP_BLOCK_K)
                };
                (size_n * size_k) + (size_n * num_groups * 2)
            }
            Self::Ternary5Trit { size_n, size_k, .. } => size_n * (size_k / 128) * 28,
            Self::AffineInt4G256 { size_n, size_k, .. } => {
                (size_n * size_k / 2)
                    + (size_n * (size_k / 128) * 2)
                    + (size_n * (size_k / 256) * 2)
            }
            Self::DenseF16 { size_n, size_k, .. } => size_n * size_k * 2,
        }
    }

    /// Enqueue a projection using caller-managed device addresses. The model
    /// loader supplies weights; forward supplies MxK input, MxN output, and
    /// nonaliasing workspace on the execution stream. This legacy raw-address
    /// API does not enforce those capacities, lifetimes, or device affinity.
    /// Whether this projection can execute on `aux_stream` without `ex.scratch_ptr` or `cuBLAS`.
    #[inline]
    pub fn can_fork_on_aux_stream(&self) -> bool {
        match *self {
            Self::Hadamard { .. } | Self::Ternary5Trit { .. } | Self::AffineInt4G256 { .. } => {
                false
            }
            Self::WithLora {
                ref inner,
                ref lora,
            } => lora.is_currently_noop() && inner.can_fork_on_aux_stream(),
            Self::DenseF16 { size_n, size_k, .. } => {
                size_n <= SMALL_N_GEMM_ALWAYS_MAX_N
                    && size_k <= SMALL_N_GEMM_ALWAYS_MAX_K
                    && size_k.is_multiple_of(SMALL_N_GEMM_K_ALIGN)
            }
            Self::MarlinW2A16 { .. }
            | Self::MarlinW4A16 { .. }
            | Self::MarlinW4A16Zp { .. }
            | Self::MarlinW8A16 { .. } => true,
        }
    }

    /// Returns the underlying projection with any outer [`LinearProj::WithLora`] wrapper peeled off.
    #[inline]
    pub fn without_lora(&self) -> &Self {
        match self {
            Self::WithLora { inner, .. } => inner.without_lora(),
            other => other,
        }
    }

    /// Removes any attached [`LinearProj::WithLora`] wrapper in place, restoring the base projection.
    pub fn strip_lora(&mut self) {
        match self {
            Self::Hadamard { inner, .. } => inner.strip_lora(),
            Self::WithLora { inner, .. } => {
                inner.strip_lora();
                let dummy = Self::DenseF16 {
                    weight_ptr: 0,
                    size_n: 0,
                    size_k: 0,
                };
                let base = core::mem::replace(inner.as_mut(), dummy);
                *self = base;
            }
            _ => {}
        }
    }

    /// Wraps this projection (or its inner projection when `Self::Hadamard`) with a
    /// [`crate::lora::DeviceLoraStack`], uploading `a_f16` and `b_f16` (pre-rotated in the
    /// Hadamard basis when `Self::Hadamard`) into `lora_arena`.
    pub fn wrap_with_lora(
        &mut self,
        packed: &crate::lora::PackedProjLoraHost,
        lora_arena: &mut DeviceArena,
        stream: &CudaStream,
        state: &std::sync::Arc<crate::lora::RankLoraState>,
    ) -> Result<()> {
        self.strip_lora();
        let (target, had_blk): (&mut Self, Option<usize>) = match self {
            Self::Hadamard {
                inner, block_size, ..
            } => (inner.as_mut(), Some(*block_size)),
            other => (other, None),
        };
        let (phys_n, phys_k) = (target.size_n(), target.size_k());
        let (a_f16, b_f16) = packed.to_device_f16(phys_n, phys_k, had_blk);
        let lora_a_ptr = lora_arena.upload_slice(&a_f16, stream)?;
        let lora_b_ptr = lora_arena.upload_slice(&b_f16, stream)?;
        let prev = core::mem::replace(
            target,
            Self::DenseF16 {
                weight_ptr: 0,
                size_n: 0,
                size_k: 0,
            },
        );
        *target = Self::WithLora {
            inner: Box::new(prev),
            lora: Box::new(crate::lora::DeviceLoraStack {
                lora_a_ptr,
                lora_b_ptr,
                size_n: phys_n,
                size_k: phys_k,
                rank_pad: packed.rank_pad,
                num_adapters: packed.num_adapters,
                adapter_mask: packed.adapter_mask,
                num_b_slices: if phys_n == packed.logical_n {
                    packed.num_b_slices
                } else {
                    0
                },
                b_slices4: packed.b_slices4,
                state: std::sync::Arc::clone(state),
            }),
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ex: &Warp34Exec,
        cublas: &CublasHandle,
        marlin_ws_ptr: u64,
        marlin_ws_ints: usize,
        x_ptr: u64,
        out_ptr: u64,
        m: usize,
    ) -> Result<()> {
        if let Self::WithLora { inner, lora } = self {
            inner.forward(ex, cublas, marlin_ws_ptr, marlin_ws_ints, x_ptr, out_ptr, m)?;
            return lora.forward_with_cublas(ex, cublas.handle, x_ptr, out_ptr, m);
        }
        if let Self::Hadamard {
            inner,
            size_n,
            size_k,
            block_size,
            pre_signs_ptr,
        } = self
        {
            return Self::forward_hadamard(
                inner,
                *size_n,
                *size_k,
                *block_size,
                *pre_signs_ptr,
                ex,
                cublas,
                marlin_ws_ptr,
                marlin_ws_ints,
                x_ptr,
                out_ptr,
                m,
            );
        }
        match *self {
            Self::Hadamard { .. } | Self::WithLora { .. } => unreachable!("handled above"),
            Self::MarlinW2A16 {
                b_q_weight_ptr,
                b_scales_ptr,
                size_n,
                size_k,
                group_blocks,
                code_offset_half,
            } => {
                type MarlinU2GemmFn = unsafe extern "C" fn(
                    *const ffi::Warp34Exec,
                    *const c_void,
                    *const c_void,
                    *const c_void,
                    *mut c_void,
                    *mut i32,
                    i64,
                    i64,
                    i64,
                    i64,
                    i32,
                ) -> i32;
                let (gemm_fn, label): (MarlinU2GemmFn, &str) = if code_offset_half {
                    (
                        ffi::warp34_marlin_gemm_f16u2_sym,
                        "warp34_marlin_gemm_f16u2_sym",
                    )
                } else {
                    (ffi::warp34_marlin_gemm_f16u2, "warp34_marlin_gemm_f16u2")
                };
                check_rc(
                    // SAFETY: model upload repacks U2B2 weights and permutes scales
                    // for this N/K/group geometry. X/output/workspace extents and
                    // stream ordering are supplied by the raw-address caller.
                    unsafe {
                        gemm_fn(
                            ex,
                            x_ptr as *const c_void,
                            b_q_weight_ptr as *const c_void,
                            b_scales_ptr as *const c_void,
                            out_ptr as *mut c_void,
                            marlin_ws_ptr as *mut i32,
                            m as i64,
                            size_n as i64,
                            size_k as i64,
                            marlin_ws_ints as i64,
                            group_blocks,
                        )
                    },
                    label,
                )
            }
            Self::MarlinW4A16 {
                b_q_weight_ptr,
                b_scales_ptr,
                size_n,
                size_k,
                group_blocks,
            } => check_rc(
                // SAFETY: model upload repacks U4B8 weights and permutes scales
                // for this N/K/group geometry. X/output/workspace extents and
                // stream ordering are supplied by the raw-address caller.
                unsafe {
                    ffi::warp34_marlin_gemm_f16u4(
                        ex,
                        x_ptr as *const c_void,
                        b_q_weight_ptr as *const c_void,
                        b_scales_ptr as *const c_void,
                        out_ptr as *mut c_void,
                        marlin_ws_ptr as *mut i32,
                        m as i64,
                        size_n as i64,
                        size_k as i64,
                        marlin_ws_ints as i64,
                        group_blocks,
                    )
                },
                "warp34_marlin_gemm_f16u4",
            ),
            Self::MarlinW4A16Zp {
                b_q_weight_ptr,
                b_scales_ptr,
                b_zeros_ptr,
                size_n,
                size_k,
                group_blocks,
            } => check_rc(
                // SAFETY: upload creates Marlin U4 tiles with correspondingly
                // permuted scales and zero points. Caller-managed X/output and
                // workspace must match M/N/K and remain live for this stream.
                unsafe {
                    ffi::warp34_marlin_gemm_f16u4_zp(
                        ex,
                        x_ptr as *const c_void,
                        b_q_weight_ptr as *const c_void,
                        b_scales_ptr as *const c_void,
                        b_zeros_ptr as *const c_void,
                        out_ptr as *mut c_void,
                        marlin_ws_ptr as *mut i32,
                        m as i64,
                        size_n as i64,
                        size_k as i64,
                        marlin_ws_ints as i64,
                        group_blocks,
                    )
                },
                "warp34_marlin_gemm_f16u4_zp",
            ),
            Self::MarlinW8A16 {
                b_q_weight_ptr,
                b_scales_ptr,
                size_n,
                size_k,
                group_blocks,
            } => check_rc(
                // SAFETY: upload creates U8B128 Marlin weights/scales for this
                // geometry (including channelwise groups). The raw-address caller
                // supplies live MxK/MxN buffers and separate Marlin workspace.
                unsafe {
                    ffi::warp34_marlin_gemm_f16u8(
                        ex,
                        x_ptr as *const c_void,
                        b_q_weight_ptr as *const c_void,
                        b_scales_ptr as *const c_void,
                        out_ptr as *mut c_void,
                        marlin_ws_ptr as *mut i32,
                        m as i64,
                        size_n as i64,
                        size_k as i64,
                        marlin_ws_ints as i64,
                        group_blocks,
                    )
                },
                "warp34_marlin_gemm_f16u8",
            ),
            Self::AffineInt4G256 {
                b_q_weight_ptr,
                b_scales_ptr,
                bias_t_ptr,
                size_n,
                size_n_pad,
                size_k,
            } => {
                let sums_bytes = (m.saturating_mul(size_k / 256).saturating_mul(4) + 255) & !255;
                let pad_out_bytes = if size_n_pad != size_n {
                    (m.saturating_mul(size_n_pad).saturating_mul(2) + 255) & !255
                } else {
                    0
                };
                let needed = sums_bytes.saturating_add(pad_out_bytes);
                if ex.scratch_ptr == 0 || ex.scratch_size < needed {
                    return Err(loader_err(
                        "AffineInt4G256 forward requires ex.scratch_ptr workspace",
                    ));
                }
                let sums_ws = ex.scratch_ptr;
                let marlin_out = if size_n_pad != size_n {
                    ex.scratch_ptr + sums_bytes as u64
                } else {
                    out_ptr
                };
                check_rc(
                    // SAFETY: `b_q_weight_ptr` and `b_scales_ptr` are valid Marlin U4B8
                    // (group_size=128, group_blocks=8) buffers repacked from affine-int4-g256
                    // with `size_n_pad` (multiple of 64) rows.
                    unsafe {
                        ffi::warp34_marlin_gemm_f16u4(
                            ex,
                            x_ptr as *const c_void,
                            b_q_weight_ptr as *const c_void,
                            b_scales_ptr as *const c_void,
                            marlin_out as *mut c_void,
                            marlin_ws_ptr as *mut i32,
                            m as i64,
                            size_n_pad as i64,
                            size_k as i64,
                            marlin_ws_ints as i64,
                            8,
                        )
                    },
                    "warp34_marlin_gemm_f16u4(affine_int4_g256)",
                )?;
                check_rc(
                    // SAFETY: `bias_t_ptr` holds `[size_k/256, size_n]` FP16 group-offset
                    // corrections `(offset + 8) * scale`; `sums_ws` holds `m * (k/256)` f32s;
                    // `marlin_out` holds `[m, size_n_pad]` FP16s and `out_ptr` holds `[m, size_n]`.
                    unsafe {
                        ffi::warp34_affine_int4_g256_add_bias_f16(
                            ex,
                            x_ptr as *const c_void,
                            bias_t_ptr as *const c_void,
                            sums_ws as *mut c_void,
                            marlin_out as *const c_void,
                            out_ptr as *mut c_void,
                            m as i64,
                            size_n as i64,
                            size_n_pad as i64,
                            size_k as i64,
                        )
                    },
                    "warp34_affine_int4_g256_add_bias_f16",
                )
            }
            Self::Ternary5Trit {
                packed_ptr,
                size_n,
                size_k,
            } => {
                // For prefill (M > 8), prefer repacking 5-Trit -> 2.0 bpw Marlin U2B2 into
                // `ex.scratch_ptr` and executing `warp34_marlin_gemm_f16u2` (unlocks W2A8 INT8
                // IMMA 337/660 TOPS on sm_86/sm_89 and full-rate HMMA on sm_80, with 8x less
                // scratch traffic than FP16 dequant). Fall back to FP16 strip dequant + cuBLAS
                // if scratch is smaller than the full Marlin U2B2 tile.
                let w_bytes = size_k.saturating_mul(size_n) / 4;
                let s_bytes = (size_k / 128).saturating_mul(size_n).saturating_mul(2);
                let w_aligned = (w_bytes + 255) & !255;
                let s_aligned = (s_bytes + 255) & !255;
                let repack_total = w_aligned.saturating_add(s_aligned);
                let a8_reserve =
                    (m.saturating_mul(size_k).saturating_add(m.saturating_mul(4)) + 511) & !255;
                if m > 16
                    && size_k > 0
                    && size_n > 0
                    && size_n.is_multiple_of(64)
                    && size_k.is_multiple_of(128)
                    && marlin_ws_ptr != 0
                    && ex.scratch_ptr != 0
                    && ex.scratch_size >= repack_total.saturating_add(a8_reserve)
                {
                    let marlin_w_ptr = ex.scratch_ptr;
                    let marlin_s_ptr = marlin_w_ptr + w_aligned as u64;
                    let sub_ex = ffi::Warp34Exec {
                        scratch_ptr: marlin_w_ptr + repack_total as u64,
                        scratch_size: ex.scratch_size - repack_total,
                        ..*ex
                    };
                    check_rc(
                        // SAFETY: `packed_ptr` holds `[size_n/8, size_k/128, 7, 8]` u32 words;
                        // `marlin_w_ptr` and `marlin_s_ptr` are disjoint 256B-aligned regions
                        // inside `ex.scratch_ptr`.
                        unsafe {
                            ffi::warp34_repack_5trit_to_marlin_u2(
                                ex,
                                packed_ptr as *const u32,
                                marlin_w_ptr as *mut u32,
                                marlin_s_ptr as *mut u16,
                                size_n as i32,
                                size_k as i32,
                            )
                        },
                        "warp34_repack_5trit_to_marlin_u2",
                    )?;
                    check_rc(
                        // SAFETY: `marlin_w_ptr` and `marlin_s_ptr` hold Marlin U2B2 weights and
                        // permuted g128 scales; `sub_ex` points strictly past both buffers so W2A8
                        // dynamic activation quantization cannot alias them.
                        unsafe {
                            ffi::warp34_marlin_gemm_f16u2(
                                &sub_ex,
                                x_ptr as *const c_void,
                                marlin_w_ptr as *const c_void,
                                marlin_s_ptr as *const c_void,
                                out_ptr as *mut c_void,
                                marlin_ws_ptr as *mut i32,
                                m as i64,
                                size_n as i64,
                                size_k as i64,
                                marlin_ws_ints as i64,
                                8,
                            )
                        },
                        "warp34_marlin_gemm_f16u2(5trit)",
                    )
                } else {
                    const MAX_FP16_STRIP_BYTES: usize = 16 * 1024 * 1024;
                    let min_strip_bytes = 8usize.saturating_mul(size_k).saturating_mul(2);
                    if m > 256
                        && (ex.flags & ffi::WARP34_EXEC_FLAG_ALLOW_W4A8_PREFILL) != 0
                        && ex.stream == cublas.stream_handle
                        && size_k > 0
                        && size_n >= 8
                        && size_n.is_multiple_of(8)
                        && ex.scratch_ptr != 0
                        && ex.scratch_size >= min_strip_bytes
                    {
                        let strip_budget = ex
                            .scratch_size
                            .min(MAX_FP16_STRIP_BYTES)
                            .max(min_strip_bytes);
                        let max_chunk = (strip_budget / (size_k * 2)).min(size_n) & !7;
                        let mut n_start = 0usize;
                        while n_start < size_n {
                            let n_chunk = (size_n - n_start).min(max_chunk);
                            check_rc(
                                // SAFETY: `packed_ptr` holds `[size_n/8, size_k/128, 7, 8]` u32 words
                                // and `ex.scratch_ptr` holds at least `n_chunk * size_k * 2` bytes.
                                unsafe {
                                    ffi::warp34_dequant_5trit_to_f16(
                                        ex,
                                        packed_ptr as *const u32,
                                        ex.scratch_ptr as *mut c_void,
                                        n_start as i32,
                                        n_chunk as i32,
                                        size_k as i32,
                                    )
                                },
                                "warp34_dequant_5trit_to_f16",
                            )?;
                            cublas.gemm_f16_ldc(
                                x_ptr,
                                ex.scratch_ptr,
                                out_ptr + (n_start as u64) * 2,
                                m as i32,
                                n_chunk as i32,
                                size_k as i32,
                                size_n as i32,
                            )?;
                            n_start += n_chunk;
                        }
                        Ok(())
                    } else {
                        check_rc(
                            // SAFETY: `packed_ptr` holds `[size_n/8, size_k/128, 7, 8]` u32 words
                            // repacked at upload time; `x_ptr` and `out_ptr` are caller-managed
                            // `[m, size_k]` and `[m, size_n]` FP16 buffers on `ex.stream`.
                            unsafe {
                                ffi::warp34_gemm_5trit_f16(
                                    ex,
                                    x_ptr as *const c_void,
                                    packed_ptr as *const u32,
                                    out_ptr as *mut c_void,
                                    m as i32,
                                    size_n as i32,
                                    size_k as i32,
                                )
                            },
                            "warp34_gemm_5trit_f16",
                        )
                    }
                }
            }
            Self::DenseF16 {
                weight_ptr,
                size_n,
                size_k,
            } => {
                // Small-N projections:
                // - `size_n <= 256 && size_k <= 5120` (GDN `in_proj_ba` across 4B/9B/27B/35B,
                //   256-expert `router_gate`) uses the batch-size-invariant warp-reduction kernel
                //   across all `m` for 0-ULP prefill/decode parity and aux-stream safety
                //   (`can_fork_on_aux_stream`).
                // - `size_n <= 256 && size_k > 5120` (e.g. Qwen4 `hc_down_proj`, `N=256, K=8192`)
                //   uses the warp-reduction kernel for decode/verify (`m <= 16`, preserving 0-ULP
                //   decode-vs-verify parity) and routes `m > 16` chunked prefill to cuBLAS Tensor
                //   Cores (avoiding scalar GEMV weight re-reads on 4 MiB HC matrices).
                // - `size_n <= 2048 && size_k <= 2048` (`hc_lowrank = 320`, 512-expert `router_gate`,
                //   and unquantized HGPTQ MoE `shared_expert` `gate_up`/`down` projections) uses the
                //   warp-reduction kernel for decode and speculative verify (`m <= 16`) while keeping
                //   `m > 16` chunked prefill on cuBLAS Tensor Cores.
                if ((size_n <= SMALL_N_GEMM_ALWAYS_MAX_N
                    && (size_k <= SMALL_N_GEMM_ALWAYS_MAX_K || m <= SMALL_N_GEMM_DECODE_MAX_M))
                    || (size_k <= SMALL_N_GEMM_DECODE_MAX_DIM
                        && (size_n <= SMALL_N_GEMM_DECODE_MAX_N
                            || (size_n <= SMALL_N_GEMM_PLE_MAX_N
                                && size_k >= SMALL_N_GEMM_WIDE_N_MIN_K))
                        && m <= SMALL_N_GEMM_DECODE_MAX_M))
                    && size_k.is_multiple_of(SMALL_N_GEMM_K_ALIGN)
                {
                    check_rc(
                        // SAFETY: this branch enforces the small-N and K alignment
                        // specialization. The loaded weight is NxK FP16; input and
                        // output extents/lifetimes still rely on the caller.
                        unsafe {
                            ffi::warp34_small_n_gemm_f16(
                                ex,
                                x_ptr as *const c_void,
                                weight_ptr as *const c_void,
                                out_ptr as *mut c_void,
                                m as i32,
                                size_n as i32,
                                size_k as i32,
                            )
                        },
                        "warp34_small_n_gemm_f16",
                    )
                } else {
                    cublas.gemm_f16(
                        x_ptr,
                        weight_ptr,
                        out_ptr,
                        m as i32,
                        size_n as i32,
                        size_k as i32,
                    )
                }
            }
        }
    }
}

/// Raw host representation of a linear weight before sharding/uploading.
pub(crate) enum RawLinearHost {
    Hadamard {
        inner: Box<Self>,
        block_size: usize,
        pre_signs: Option<std::sync::Arc<[i8]>>,
    },
    U2B2NMajor {
        packed: Vec<u32>,
        scales: Vec<u16>,
        n: usize,
        k: usize,
        group_size: usize,
        code_offset_half: bool,
    },
    U4B8NMajor {
        packed: Vec<u32>,
        scales: Vec<u16>,
        n: usize,
        k: usize,
        group_size: usize,
    },
    U4ZpNMajor {
        packed: Vec<u32>,
        scales: Vec<u16>,
        /// N-major `[n / 8, k / group_size]` packed 4-bit zero-points (8 consecutive N-rows per `u32`).
        qzeros: Vec<u32>,
        n: usize,
        k: usize,
        group_size: usize,
    },
    U8B128NMajor {
        packed: Vec<u32>,
        scales: Vec<u16>,
        n: usize,
        k: usize,
        group_size: usize,
        channelwise: bool,
    },
    Ternary5Trit {
        packed_gpu: Vec<u32>,
        n: usize,
        k: usize,
    },
    AffineInt4G256 {
        packed: Vec<u8>,
        scales: Vec<u16>,
        offsets: Vec<u16>,
        n: usize,
        k: usize,
    },
    DenseF16 {
        weight: Vec<u16>,
        n: usize,
        k: usize,
    },
}

impl RawLinearHost {
    pub(crate) fn lm_head_online_u8_group_size(
        cfg: &ModelConfig,
        local_n: usize,
        k: usize,
    ) -> Option<usize> {
        let marlin_ok = (local_n.is_multiple_of(MARLIN_TILE_N)
            && k.is_multiple_of(MARLIN_TILE_K_W4))
            || (local_n.is_multiple_of(MARLIN_TILE_K_W4) && k.is_multiple_of(MARLIN_TILE_N));
        if cfg.uses_tiered_moe()
            && cfg.vocab_size >= 65_536
            && !matches!(cfg.quant, QuantScheme::Unquantized)
            && !cfg.tie_word_embeddings
            && marlin_ok
            && (k.is_multiple_of(64) || k.is_multiple_of(128))
        {
            Some(if k.is_multiple_of(64) { 64 } else { 128 })
        } else {
            None
        }
    }

    pub(crate) fn into_lm_head_u8b128_if_eligible(self, cfg: &ModelConfig) -> Self {
        match self {
            Self::DenseF16 { weight, n, k } => {
                if let Some(group_size) = Self::lm_head_online_u8_group_size(cfg, n, k) {
                    let (packed, scales) =
                        crate::loader::quantize_f16_n_major_to_u8b128(&weight, n, k, group_size);
                    Self::U8B128NMajor {
                        packed,
                        scales,
                        n,
                        k,
                        group_size,
                        channelwise: false,
                    }
                } else {
                    Self::DenseF16 { weight, n, k }
                }
            }
            other => other,
        }
    }

    pub(crate) fn dims(&self) -> (usize, usize) {
        match self {
            Self::Hadamard { inner, .. } => inner.dims(),
            Self::U2B2NMajor { n, k, .. }
            | Self::U4B8NMajor { n, k, .. }
            | Self::U4ZpNMajor { n, k, .. }
            | Self::U8B128NMajor { n, k, .. }
            | Self::Ternary5Trit { n, k, .. }
            | Self::AffineInt4G256 { n, k, .. }
            | Self::DenseF16 { n, k, .. } => (*n, *k),
        }
    }

    #[cfg(test)]
    pub(crate) fn into_u4b8_if_u2b2(self) -> Self {
        match self {
            Self::Hadamard {
                inner,
                block_size,
                pre_signs,
            } => Self::Hadamard {
                inner: Box::new(inner.into_u4b8_if_u2b2()),
                block_size,
                pre_signs,
            },
            Self::U2B2NMajor {
                packed,
                scales,
                n,
                k,
                group_size,
                code_offset_half,
            } => Self::U4B8NMajor {
                packed: if code_offset_half {
                    repack_u2b2_sym_to_u4b8(&packed)
                } else {
                    repack_u2b2_to_u4b8(&packed)
                },
                scales: if code_offset_half {
                    halve_f16_scales(&scales)
                } else {
                    scales
                },
                n,
                k,
                group_size,
            },
            other => other,
        }
    }

    pub(crate) fn to_f16_vec(&self) -> Vec<u16> {
        match self {
            Self::Hadamard {
                inner,
                block_size,
                pre_signs,
            } => hgptq::unrotate_weights(inner, *block_size, pre_signs.as_deref()),
            Self::DenseF16 { weight, .. } => weight.clone(),
            Self::U2B2NMajor {
                packed,
                scales,
                n,
                k,
                group_size,
                code_offset_half,
            } => dequant_u2b2_n_major_to_f16_with_offset(
                packed,
                scales,
                *n,
                *k,
                *group_size,
                *code_offset_half,
            ),
            Self::U4B8NMajor {
                packed,
                scales,
                n,
                k,
                group_size,
            } => dequant_u4b8_n_major_to_f16(packed, scales, *n, *k, *group_size),
            Self::U4ZpNMajor {
                packed,
                scales,
                qzeros,
                n,
                k,
                group_size,
            } => dequant_u4_zp_n_major_to_f16(packed, scales, qzeros, *n, *k, *group_size),
            Self::U8B128NMajor {
                packed,
                scales,
                n,
                k,
                group_size,
                ..
            } => dequant_u8b128_n_major_to_f16(packed, scales, *n, *k, *group_size),
            Self::Ternary5Trit { packed_gpu, n, k } => {
                crate::loader::dequant_5trit_gpu_to_f16(packed_gpu, *n, *k)
            }
            Self::AffineInt4G256 {
                packed,
                scales,
                offsets,
                n,
                k,
            } => {
                let n = *n;
                let k = *k;
                let packed_row = k / 2;
                let groups = k / 256;
                let mut out = vec![0u16; n * k];
                let threads = std::thread::available_parallelism()
                    .map_or(4, std::num::NonZero::get)
                    .clamp(1, 16);
                let rows_per_chunk = n.div_ceil(threads).max(1);
                std::thread::scope(|scope| {
                    for (ci, chunk) in out.chunks_mut(rows_per_chunk * k).enumerate() {
                        let r0 = ci * rows_per_chunk;
                        scope.spawn(move || {
                            for (dr, dst) in chunk.chunks_exact_mut(k).enumerate() {
                                let row = r0 + dr;
                                let p = &packed[row * packed_row..(row + 1) * packed_row];
                                let s = &scales[row * groups..(row + 1) * groups];
                                let o = &offsets[row * groups..(row + 1) * groups];
                                for g in 0..groups {
                                    let sc = crate::cuda::f16_to_f32(s[g]);
                                    let off = crate::cuda::f16_to_f32(o[g]);
                                    let p_base = g * 128;
                                    let d_base = g * 256;
                                    for j in 0..128 {
                                        let byte = p[p_base + j];
                                        let q0 = (byte & 0x0F) as f32;
                                        let q1 = (byte >> 4) as f32;
                                        dst[d_base + 2 * j] =
                                            crate::cuda::f32_to_f16((q0 + off) * sc);
                                        dst[d_base + 2 * j + 1] =
                                            crate::cuda::f32_to_f16((q1 + off) * sc);
                                    }
                                }
                            }
                        });
                    }
                });
                out
            }
        }
    }

    pub(crate) fn load(
        archive: &SafetensorsArchive,
        base_prefix: &str,
        quant: &QuantScheme,
    ) -> Result<Self> {
        Self::load_with_transform(archive, base_prefix, quant)
    }

    pub(crate) fn load_row_shard(
        archive: &SafetensorsArchive,
        base_prefix: &str,
        quant: &QuantScheme,
        row_start: usize,
        row_end: usize,
    ) -> Result<Self> {
        Self::load_with_transform_row_range(archive, base_prefix, quant, Some((row_start, row_end)))
            .map(|(shard, _)| shard)
    }

    pub(crate) fn load_row_shard_with_full_n(
        archive: &SafetensorsArchive,
        base_prefix: &str,
        quant: &QuantScheme,
        row_start: usize,
        row_end: usize,
    ) -> Result<(Self, usize)> {
        Self::load_with_transform_row_range(archive, base_prefix, quant, Some((row_start, row_end)))
    }

    pub(super) fn load_untransformed_row_range(
        archive: &SafetensorsArchive,
        base_prefix: &str,
        quant: &QuantScheme,
        row_range: Option<(usize, usize)>,
    ) -> Result<(Self, usize)> {
        let Some((row_start, row_end)) = row_range else {
            let full = Self::load_untransformed(archive, base_prefix, quant)?;
            let full_n = full.dims().0;
            return Ok((full, full_n));
        };
        if row_start >= row_end {
            return Err(loader_err("invalid linear N shard"));
        }
        let has_unquantized_weight = archive
            .resolve_name(&format!("{base_prefix}.weight"))
            .and_then(|k| archive.tensor_info(&k).ok())
            .is_some_and(|info| {
                info.shape.len() == 2
                    && matches!(info.dtype.as_str(), "F16" | "BF16" | "F32")
                    && archive
                        .resolve_name(&format!("{base_prefix}.weight_scale_inv"))
                        .is_none()
                    && (archive
                        .resolve_name(&format!("{base_prefix}.weight_scale"))
                        .is_none()
                        || archive
                            .resolve_name(&format!("{base_prefix}.weight_packed"))
                            .is_some())
            });

        // Fast path 0: native PTQ1_0 5-trit (`*.weight_5trit` + `*.weight_scale`).
        let trit5_key = format!("{base_prefix}.weight_5trit");
        if !has_unquantized_weight && let Some(real_5trit) = archive.resolve_name(&trit5_key) {
            let scale_key = archive
                .resolve_name(&format!("{base_prefix}.weight_scale"))
                .ok_or_else(|| {
                    loader_err_msg(format!(
                        "missing '{base_prefix}.weight_scale' for 5-trit tensor '{real_5trit}'"
                    ))
                })?;
            let p_info = archive
                .tensor_info(&real_5trit)
                .map_err(|e| loader_err_msg(format!("tensor_info('{real_5trit}') failed: {e}")))?;
            let s_info = archive
                .tensor_info(&scale_key)
                .map_err(|e| loader_err_msg(format!("tensor_info('{scale_key}') failed: {e}")))?;
            if p_info.shape.len() != 3
                || p_info.shape[0] == 0
                || p_info.shape[1] == 0
                || p_info.shape[2] != 26
                || p_info.dtype != "U8"
                || s_info.shape.len() != 2
                || s_info.shape[0] != p_info.shape[0]
                || s_info.shape[1] != p_info.shape[1]
                || !matches!(s_info.dtype.as_str(), "F16" | "BF16" | "F32")
            {
                return Err(loader_err_msg(format!(
                    "invalid 5-trit shapes/dtypes for '{base_prefix}': weight_5trit={:?} ({}), weight_scale={:?} ({})",
                    p_info.shape, p_info.dtype, s_info.shape, s_info.dtype
                )));
            }
            let full_n = p_info.shape[0];
            let groups = p_info.shape[1];
            let k = groups
                .checked_mul(128)
                .ok_or_else(|| loader_err_msg(format!("5-trit K overflow on '{real_5trit}'")))?;
            if row_end > full_n {
                return Err(loader_err_msg(format!(
                    "5-trit row shard [{row_start}..{row_end}) exceeds N={full_n} on '{real_5trit}'"
                )));
            }
            let out_n = row_end - row_start;
            if out_n == 0 || !out_n.is_multiple_of(8) {
                return Err(loader_err_msg(format!(
                    "5-trit row shard N={out_n} must be a non-zero multiple of 8 on '{real_5trit}'"
                )));
            }
            let scale_off = row_start
                .checked_mul(groups)
                .ok_or_else(|| loader_err("5-trit row_start * groups overflow"))?;
            let scale_len = out_n
                .checked_mul(groups)
                .ok_or_else(|| loader_err("5-trit out_n * groups overflow"))?;
            let byte_off = scale_off
                .checked_mul(26)
                .ok_or_else(|| loader_err("5-trit byte offset overflow"))?;
            let byte_len = scale_len
                .checked_mul(26)
                .ok_or_else(|| loader_err("5-trit byte length overflow"))?;
            let packed_bytes = archive
                .read_u8_subslice(&real_5trit, byte_off, byte_len)
                .map_err(|e| {
                    loader_err_msg(format!("read_u8_subslice('{real_5trit}') failed: {e}"))
                })?;
            let scales = archive
                .read_f16_bits_subslice(&scale_key, scale_off, scale_len)
                .map_err(|e| {
                    loader_err_msg(format!("read_f16_bits_subslice('{scale_key}') failed: {e}"))
                })?;
            let packed_gpu =
                crate::loader::repack_5trit_n_major_to_gpu(&packed_bytes, &scales, out_n, k);
            return Ok((
                Self::Ternary5Trit {
                    packed_gpu,
                    n: out_n,
                    k,
                },
                full_n,
            ));
        }

        // Fast path 0.5: Muse affine-int4-g256-v1 (`*.weight_packed` U8 + `*.weight_scale` F16 + `*.weight_offset` F16).
        let packed_key = format!("{base_prefix}.weight_packed");
        if !has_unquantized_weight
            && let Some(real_packed) = archive.resolve_name(&packed_key)
            && let Some(offset_key) = archive.resolve_name(&format!("{base_prefix}.weight_offset"))
            && let Some(scale_key) = archive.resolve_name(&format!("{base_prefix}.weight_scale"))
        {
            let p_info = archive
                .tensor_info(&real_packed)
                .map_err(|e| loader_err_msg(format!("tensor_info('{real_packed}') failed: {e}")))?;
            let s_info = archive
                .tensor_info(&scale_key)
                .map_err(|e| loader_err_msg(format!("tensor_info('{scale_key}') failed: {e}")))?;
            let o_info = archive
                .tensor_info(&offset_key)
                .map_err(|e| loader_err_msg(format!("tensor_info('{offset_key}') failed: {e}")))?;
            if p_info.dtype == "U8"
                && p_info.shape.len() == 2
                && s_info.shape.len() == 2
                && o_info.shape == s_info.shape
            {
                let full_n = p_info.shape[0];
                let k = p_info.shape[1] * 2;
                let groups = k / 256;
                if !k.is_multiple_of(256) || s_info.shape[0] != full_n || s_info.shape[1] != groups
                {
                    return Err(loader_err_msg(format!(
                        "invalid affine-int4-g256 shapes for '{base_prefix}': packed={:?} scale={:?} offset={:?}",
                        p_info.shape, s_info.shape, o_info.shape
                    )));
                }
                if row_end > full_n {
                    return Err(loader_err_msg(format!(
                        "affine-int4-g256 row shard [{row_start}..{row_end}) exceeds N={full_n} on '{real_packed}'"
                    )));
                }
                let out_n = row_end - row_start;
                let packed_len = out_n * (k / 2);
                let scale_len = out_n * groups;
                let packed = archive
                    .read_u8_subslice(&real_packed, row_start * (k / 2), packed_len)
                    .map_err(|e| {
                        loader_err_msg(format!("read_u8_subslice('{real_packed}') failed: {e}"))
                    })?;
                let scales = archive
                    .read_f16_bits_subslice(&scale_key, row_start * groups, scale_len)
                    .map_err(|e| {
                        loader_err_msg(format!("read_f16_bits_subslice('{scale_key}') failed: {e}"))
                    })?;
                let offsets = archive
                    .read_f16_bits_subslice(&offset_key, row_start * groups, scale_len)
                    .map_err(|e| {
                        loader_err_msg(format!(
                            "read_f16_bits_subslice('{offset_key}') failed: {e}"
                        ))
                    })?;
                if packed.len() != packed_len
                    || scales.len() != scale_len
                    || offsets.len() != scale_len
                {
                    return Err(loader_err_msg(format!(
                        "affine-int4-g256 payload length mismatch on '{base_prefix}': packed={} (expected {packed_len}), scales={} offsets={} (expected {scale_len})",
                        packed.len(),
                        scales.len(),
                        offsets.len()
                    )));
                }
                return Ok((
                    Self::AffineInt4G256 {
                        packed,
                        scales,
                        offsets,
                        n: out_n,
                        k,
                    },
                    full_n,
                ));
            }
        }

        // Fast path A: compressed-tensors row-major `weight_packed` + `weight_scale` without g_idx.
        let packed_key = format!("{base_prefix}.weight_packed");
        if !has_unquantized_weight
            && let Some(real_packed) = archive.resolve_name(&packed_key)
            && archive
                .resolve_name(&format!("{base_prefix}.weight_g_idx"))
                .is_none()
            && archive
                .resolve_name(&format!("{base_prefix}.g_idx"))
                .is_none()
            && let Some(scale_key) = archive.resolve_name(&format!("{base_prefix}.weight_scale"))
        {
            let p_info = archive
                .tensor_info(&real_packed)
                .map_err(|e| loader_err_msg(format!("tensor_info('{real_packed}') failed: {e}")))?;
            let s_info = archive
                .tensor_info(&scale_key)
                .map_err(|e| loader_err_msg(format!("tensor_info('{scale_key}') failed: {e}")))?;
            let zp_key = archive.resolve_name(&format!("{base_prefix}.weight_zero_point"));
            let zp_aligned =
                zp_key.is_none() || (row_start.is_multiple_of(8) && row_end.is_multiple_of(8));
            if p_info.shape.len() == 2
                && s_info.shape.len() == 2
                && s_info.shape[1] != 0
                && matches!(p_info.dtype.as_str(), "I32" | "U32")
                && matches!(s_info.dtype.as_str(), "F16" | "BF16" | "F32")
                && zp_aligned
            {
                let shape_override = archive
                    .resolve_name(&format!("{base_prefix}.weight_shape"))
                    .map(|sk| {
                        archive.read_weight_shape_2d(&sk).map_err(|e| {
                            loader_err_msg(format!("read_weight_shape_2d('{sk}') failed: {e}"))
                        })
                    })
                    .transpose()?;
                let bits_opt = if let Some([shape_n, shape_k]) = shape_override {
                    if shape_n == p_info.shape[0]
                        && p_info.shape[1] != 0
                        && shape_k.is_multiple_of(p_info.shape[1])
                    {
                        match shape_k / p_info.shape[1] {
                            16 => Some(2usize),
                            8 => Some(4usize),
                            4 => Some(8usize),
                            _ => None,
                        }
                        .filter(|&inf| {
                            quant.bits() == 0
                                || quant.bits() == inf
                                || base_prefix.ends_with("embed_tokens")
                        })
                    } else {
                        None
                    }
                } else {
                    match quant.bits() {
                        8 => Some(8usize),
                        4 | 0 => Some(4usize),
                        2 => Some(2usize),
                        _ => None,
                    }
                };
                if let Some(bits) = bits_opt {
                    let pack_factor = 32 / bits;
                    let n = p_info.shape[0];
                    if let Some(k) = p_info.shape[1].checked_mul(pack_factor) {
                        let num_groups = s_info.shape[1];
                        let words_per_row = p_info.shape[1];
                        let expected_packed_bytes =
                            n.checked_mul(words_per_row).and_then(|v| v.checked_mul(4));
                        let s_elem_bytes: usize = if s_info.dtype == "F32" { 4 } else { 2 };
                        let expected_scale_bytes = n
                            .checked_mul(num_groups)
                            .and_then(|v| v.checked_mul(s_elem_bytes));
                        if n > 0
                            && k > 0
                            && num_groups > 0
                            && s_info.shape[0] == n
                            && k.is_multiple_of(num_groups)
                            && row_end <= n
                            && expected_packed_bytes == Some(p_info.len_bytes as usize)
                            && expected_scale_bytes == Some(s_info.len_bytes as usize)
                            && zp_key.is_some()
                                >= (quant.expects_zero_points()
                                    && !base_prefix.ends_with("embed_tokens"))
                        {
                            let out_n = row_end - row_start;
                            let group_size = k / num_groups;
                            let channelwise =
                                num_groups == 1 && (quant.is_channelwise() || k > 128);
                            if let Some(zp_k) = zp_key {
                                let zp_info = archive.tensor_info(&zp_k).map_err(|e| {
                                    loader_err_msg(format!("tensor_info('{zp_k}') failed: {e}"))
                                })?;
                                if bits == 4
                                    && matches!(zp_info.dtype.as_str(), "I32" | "U32")
                                    && n.is_multiple_of(8)
                                    && zp_info.shape.as_slice() == [n / 8, num_groups]
                                    && (n / 8)
                                        .checked_mul(num_groups)
                                        .and_then(|v| v.checked_mul(4))
                                        == Some(zp_info.len_bytes as usize)
                                {
                                    let packed = archive
                                        .read_u32_subslice(
                                            &real_packed,
                                            row_start * words_per_row,
                                            out_n * words_per_row,
                                        )
                                        .map_err(|e| {
                                            loader_err_msg(format!(
                                                "read_u32_subslice('{real_packed}') failed: {e}"
                                            ))
                                        })?;
                                    let scales = archive
                                        .read_f16_bits_subslice(
                                            &scale_key,
                                            row_start * num_groups,
                                            out_n * num_groups,
                                        )
                                        .map_err(|e| {
                                            loader_err_msg(format!(
                                                "read_f16_bits_subslice('{scale_key}') failed: {e}"
                                            ))
                                        })?;
                                    let qzeros = archive
                                        .read_u32_subslice(
                                            &zp_k,
                                            (row_start / 8) * num_groups,
                                            (out_n / 8) * num_groups,
                                        )
                                        .map_err(|e| {
                                            loader_err_msg(format!(
                                                "read_u32_subslice('{zp_k}') failed: {e}"
                                            ))
                                        })?;
                                    return Ok((
                                        Self::U4ZpNMajor {
                                            packed,
                                            scales,
                                            qzeros,
                                            n: out_n,
                                            k,
                                            group_size,
                                        },
                                        n,
                                    ));
                                }
                            } else {
                                let packed = archive
                                    .read_u32_subslice(
                                        &real_packed,
                                        row_start * words_per_row,
                                        out_n * words_per_row,
                                    )
                                    .map_err(|e| {
                                        loader_err_msg(format!(
                                            "read_u32_subslice('{real_packed}') failed: {e}"
                                        ))
                                    })?;
                                let scales = archive
                                    .read_f16_bits_subslice(
                                        &scale_key,
                                        row_start * num_groups,
                                        out_n * num_groups,
                                    )
                                    .map_err(|e| {
                                        loader_err_msg(format!(
                                            "read_f16_bits_subslice('{scale_key}') failed: {e}"
                                        ))
                                    })?;
                                let shard = if bits == 8 {
                                    Self::U8B128NMajor {
                                        packed,
                                        scales,
                                        n: out_n,
                                        k,
                                        group_size,
                                        channelwise,
                                    }
                                } else if bits == 2 {
                                    Self::U2B2NMajor {
                                        packed,
                                        scales,
                                        n: out_n,
                                        k,
                                        group_size,
                                        code_offset_half: quant.u2_code_offset_half(),
                                    }
                                } else {
                                    Self::U4B8NMajor {
                                        packed,
                                        scales,
                                        n: out_n,
                                        k,
                                        group_size,
                                    }
                                };
                                return Ok((shard, n));
                            }
                        }
                    }
                }
            }
        }

        // Fast path B: unquantized row-major 2D `*.weight` (`F16` / `BF16` / `F32`).
        if has_unquantized_weight
            && archive
                .resolve_name(&format!("{base_prefix}.qweight"))
                .is_none()
            && archive
                .resolve_name(&format!("{base_prefix}.weight_packed"))
                .is_none()
            && let Some(weight_key) = archive.resolve_name(&format!("{base_prefix}.weight"))
        {
            let w_info = archive
                .tensor_info(&weight_key)
                .map_err(|e| loader_err_msg(format!("tensor_info('{weight_key}') failed: {e}")))?;
            if w_info.shape.len() == 2 {
                let n = w_info.shape[0];
                let k = w_info.shape[1];
                let elem_bytes: usize = if w_info.dtype == "F32" { 4 } else { 2 };
                if let Some(expected_bytes) =
                    n.checked_mul(k).and_then(|v| v.checked_mul(elem_bytes))
                    && expected_bytes == w_info.len_bytes as usize
                    && row_end <= n
                {
                    let out_n = row_end - row_start;
                    let weight = archive
                        .read_f16_bits_subslice(&weight_key, row_start * k, out_n * k)
                        .map_err(|e| {
                            loader_err_msg(format!(
                                "read_f16_bits_subslice('{weight_key}') failed: {e}"
                            ))
                        })?;
                    return Ok((
                        Self::DenseF16 {
                            weight,
                            n: out_n,
                            k,
                        },
                        n,
                    ));
                }
            }
        }

        let full = Self::load_untransformed(archive, base_prefix, quant)?;
        let full_n = full.dims().0;
        if row_end > full_n {
            return Err(loader_err("invalid linear N shard"));
        }
        Ok((full.into_slice_rows(row_start, row_end), full_n))
    }

    fn load_untransformed(
        archive: &SafetensorsArchive,
        base_prefix: &str,
        quant: &QuantScheme,
    ) -> Result<Self> {
        let has_unquantized_weight = archive
            .resolve_name(&format!("{base_prefix}.weight"))
            .and_then(|k| archive.tensor_info(&k).ok())
            .is_some_and(|info| {
                info.shape.len() == 2
                    && matches!(info.dtype.as_str(), "F16" | "BF16" | "F32")
                    && archive
                        .resolve_name(&format!("{base_prefix}.weight_scale_inv"))
                        .is_none()
                    && (archive
                        .resolve_name(&format!("{base_prefix}.weight_scale"))
                        .is_none()
                        || archive
                            .resolve_name(&format!("{base_prefix}.weight_packed"))
                            .is_some())
            });
        // 0. native PTQ1_0 5-trit (`*.weight_5trit` + `*.weight_scale`)
        let trit5_key = format!("{base_prefix}.weight_5trit");
        if !has_unquantized_weight && let Some(real_5trit) = archive.resolve_name(&trit5_key) {
            let scale_key = archive
                .resolve_name(&format!("{base_prefix}.weight_scale"))
                .ok_or_else(|| {
                    loader_err_msg(format!(
                        "missing '{base_prefix}.weight_scale' for 5-trit tensor '{real_5trit}'"
                    ))
                })?;
            let p_info = archive
                .tensor_info(&real_5trit)
                .map_err(|e| loader_err_msg(format!("tensor_info('{real_5trit}') failed: {e}")))?;
            let s_info = archive
                .tensor_info(&scale_key)
                .map_err(|e| loader_err_msg(format!("tensor_info('{scale_key}') failed: {e}")))?;
            if p_info.shape.len() != 3
                || p_info.shape[0] == 0
                || p_info.shape[1] == 0
                || p_info.shape[2] != 26
                || p_info.dtype != "U8"
                || s_info.shape.len() != 2
                || s_info.shape[0] != p_info.shape[0]
                || s_info.shape[1] != p_info.shape[1]
            {
                return Err(loader_err_msg(format!(
                    "invalid 5-trit shapes/dtypes for '{base_prefix}': weight_5trit={:?} ({}), weight_scale={:?} ({})",
                    p_info.shape, p_info.dtype, s_info.shape, s_info.dtype
                )));
            }
            let n = p_info.shape[0];
            let groups = p_info.shape[1];
            let k = groups
                .checked_mul(128)
                .ok_or_else(|| loader_err_msg(format!("5-trit K overflow on '{real_5trit}'")))?;
            if !n.is_multiple_of(8) {
                return Err(loader_err_msg(format!(
                    "5-trit N={n} must be a multiple of 8 on '{real_5trit}'"
                )));
            }
            let expected_scales = n
                .checked_mul(groups)
                .ok_or_else(|| loader_err("5-trit scale count overflow"))?;
            let expected_bytes = expected_scales
                .checked_mul(26)
                .ok_or_else(|| loader_err("5-trit byte count overflow"))?;
            let packed_bytes = archive
                .read_bytes(&real_5trit)
                .map_err(|e| loader_err_msg(format!("read_bytes('{real_5trit}') failed: {e}")))?;
            if packed_bytes.len() != expected_bytes {
                return Err(loader_err_msg(format!(
                    "'{real_5trit}' byte length {} != expected {expected_bytes}",
                    packed_bytes.len()
                )));
            }
            let scales = archive
                .read_f16_bits(&scale_key)
                .map_err(|e| loader_err_msg(format!("read_f16_bits('{scale_key}') failed: {e}")))?;
            if scales.len() != expected_scales {
                return Err(loader_err_msg(format!(
                    "'{scale_key}' element count {} != expected {expected_scales}",
                    scales.len()
                )));
            }
            let packed_gpu =
                crate::loader::repack_5trit_n_major_to_gpu(&packed_bytes, &scales, n, k);
            return Ok(Self::Ternary5Trit { packed_gpu, n, k });
        }

        // 0.5. Muse affine-int4-g256-v1 (`*.weight_packed` U8 + `*.weight_scale` F16 + `*.weight_offset` F16).
        let packed_key = format!("{base_prefix}.weight_packed");
        if !has_unquantized_weight
            && let Some(real_packed) = archive.resolve_name(&packed_key)
            && let Some(offset_key) = archive.resolve_name(&format!("{base_prefix}.weight_offset"))
            && let Some(scale_key) = archive.resolve_name(&format!("{base_prefix}.weight_scale"))
        {
            let p_info = archive
                .tensor_info(&real_packed)
                .map_err(|e| loader_err_msg(format!("tensor_info('{real_packed}') failed: {e}")))?;
            let s_info = archive
                .tensor_info(&scale_key)
                .map_err(|e| loader_err_msg(format!("tensor_info('{scale_key}') failed: {e}")))?;
            let o_info = archive
                .tensor_info(&offset_key)
                .map_err(|e| loader_err_msg(format!("tensor_info('{offset_key}') failed: {e}")))?;
            if p_info.dtype == "U8"
                && p_info.shape.len() == 2
                && s_info.shape.len() == 2
                && o_info.shape == s_info.shape
            {
                let n = p_info.shape[0];
                let k = p_info.shape[1] * 2;
                let groups = k / 256;
                if !k.is_multiple_of(256) || s_info.shape[0] != n || s_info.shape[1] != groups {
                    return Err(loader_err_msg(format!(
                        "invalid affine-int4-g256 shapes for '{base_prefix}': packed={:?} scale={:?} offset={:?}",
                        p_info.shape, s_info.shape, o_info.shape
                    )));
                }
                let packed_len = n * (k / 2);
                let scale_len = n * groups;
                let packed = archive.read_bytes(&real_packed).map_err(|e| {
                    loader_err_msg(format!("read_bytes('{real_packed}') failed: {e}"))
                })?;
                let scales = archive.read_f16_bits(&scale_key).map_err(|e| {
                    loader_err_msg(format!("read_f16_bits('{scale_key}') failed: {e}"))
                })?;
                let offsets = archive.read_f16_bits(&offset_key).map_err(|e| {
                    loader_err_msg(format!("read_f16_bits('{offset_key}') failed: {e}"))
                })?;
                if packed.len() != packed_len
                    || scales.len() != scale_len
                    || offsets.len() != scale_len
                {
                    return Err(loader_err_msg(format!(
                        "affine-int4-g256 payload length mismatch on '{base_prefix}': packed={} (expected {packed_len}), scales={} offsets={} (expected {scale_len})",
                        packed.len(),
                        scales.len(),
                        offsets.len()
                    )));
                }
                return Ok(Self::AffineInt4G256 {
                    packed,
                    scales,
                    offsets,
                    n,
                    k,
                });
            }
        }

        // 1. compressed-tensors pack-quantized (`*.weight_packed` + `*.weight_scale` [+ `*.weight_zero_point`])
        let packed_key = format!("{base_prefix}.weight_packed");
        if !has_unquantized_weight && let Some(real_packed) = archive.resolve_name(&packed_key) {
            let scale_key = archive
                .resolve_name(&format!("{base_prefix}.weight_scale"))
                .ok_or_else(|| {
                    loader_err_msg(format!(
                        "missing '{base_prefix}.weight_scale' for packed tensor '{real_packed}'"
                    ))
                })?;
            let p_info = archive
                .tensor_info(&real_packed)
                .map_err(|e| loader_err_msg(format!("tensor_info('{real_packed}') failed: {e}")))?;
            let s_info = archive
                .tensor_info(&scale_key)
                .map_err(|e| loader_err_msg(format!("tensor_info('{scale_key}') failed: {e}")))?;
            if p_info.shape.len() != 2 || s_info.shape.len() != 2 || s_info.shape[1] == 0 {
                return Err(loader_err_msg(format!(
                    "invalid compressed-tensors 2D shapes for '{base_prefix}': weight_packed={:?}, weight_scale={:?}",
                    p_info.shape, s_info.shape
                )));
            }
            if !matches!(p_info.dtype.as_str(), "I32" | "U32") {
                return Err(loader_err_msg(format!(
                    "unsupported weight_packed dtype '{}' on '{real_packed}' (expected I32/U32)",
                    p_info.dtype
                )));
            }
            if !matches!(s_info.dtype.as_str(), "F16" | "BF16" | "F32") {
                return Err(loader_err_msg(format!(
                    "unsupported weight_scale dtype '{}' on '{scale_key}' (expected F16/BF16/F32)",
                    s_info.dtype
                )));
            }
            let shape_override = archive
                .resolve_name(&format!("{base_prefix}.weight_shape"))
                .map(|sk| {
                    archive.read_weight_shape_2d(&sk).map_err(|e| {
                        loader_err_msg(format!("read_weight_shape_2d('{sk}') failed: {e}"))
                    })
                })
                .transpose()?;
            let bits = if let Some([shape_n, shape_k]) = shape_override {
                if shape_n != p_info.shape[0]
                    || p_info.shape[1] == 0
                    || !shape_k.is_multiple_of(p_info.shape[1])
                {
                    return Err(loader_err_msg(format!(
                        "mismatched compressed-tensors weight_shape [{shape_n}, {shape_k}] vs weight_packed {:?} on '{base_prefix}'",
                        p_info.shape
                    )));
                }
                let pf = shape_k / p_info.shape[1];
                let inferred = match pf {
                    16 => 2usize,
                    8 => 4usize,
                    4 => 8usize,
                    _ => {
                        return Err(loader_err_msg(format!(
                            "unsupported compressed-tensors pack_factor={pf} from weight_shape [{shape_n}, {shape_k}] on '{base_prefix}'",
                        )));
                    }
                };
                if quant.bits() != 0
                    && quant.bits() != inferred
                    && !base_prefix.ends_with("embed_tokens")
                {
                    return Err(loader_err_msg(format!(
                        "compressed-tensors weight_shape implies {inferred}-bit on '{base_prefix}', but config specifies {}-bit",
                        quant.bits()
                    )));
                }
                inferred
            } else {
                match quant.bits() {
                    8 => 8usize,
                    4 | 0 => 4usize,
                    2 => 2usize,
                    other => {
                        return Err(loader_err_msg(format!(
                            "unsupported compressed-tensors bit-width {other} on '{base_prefix}'"
                        )));
                    }
                }
            };
            let pack_factor = 32 / bits;
            let n = p_info.shape[0];
            let k = p_info.shape[1]
                .checked_mul(pack_factor)
                .ok_or_else(|| loader_err("overflow on packed K dimension"))?;
            let num_groups = s_info.shape[1];
            if n == 0
                || k == 0
                || num_groups == 0
                || s_info.shape[0] != n
                || !k.is_multiple_of(num_groups)
            {
                return Err(loader_err_msg(format!(
                    "mismatched compressed-tensors scale shape {:?} against [{n}, {k}] ({bits}-bit) on '{base_prefix}'",
                    s_info.shape
                )));
            }
            let group_size = k / num_groups;
            let channelwise = num_groups == 1 && (quant.is_channelwise() || k > 128);
            if let Some(g_idx_key) = archive
                .resolve_name(&format!("{base_prefix}.weight_g_idx"))
                .or_else(|| archive.resolve_name(&format!("{base_prefix}.g_idx")))
            {
                let g_idx = archive
                    .read_u32(&g_idx_key)
                    .map_err(|e| loader_err_msg(format!("read_u32('{g_idx_key}') failed: {e}")))?;
                validate_static_gptq_g_idx(
                    &g_idx,
                    k,
                    if channelwise { 0 } else { group_size },
                    &g_idx_key,
                )
                .map_err(|e| loader_err_msg(e.to_string()))?;
            }
            let packed = archive
                .read_u32(&real_packed)
                .map_err(|e| loader_err_msg(format!("read_u32('{real_packed}') failed: {e}")))?;
            let scales = archive
                .read_f16_bits(&scale_key)
                .map_err(|e| loader_err_msg(format!("read_f16_bits('{scale_key}') failed: {e}")))?;
            let expected_packed = n
                .checked_mul(k / pack_factor)
                .ok_or_else(|| loader_err("packed dimensions overflow"))?;
            if packed.len() != expected_packed {
                return Err(loader_err_msg(format!(
                    "packed length {} does not match expected {} on '{real_packed}'",
                    packed.len(),
                    expected_packed
                )));
            }
            let expected_scales = n
                .checked_mul(num_groups)
                .ok_or_else(|| loader_err("scale dimensions overflow"))?;
            if scales.len() != expected_scales {
                return Err(loader_err_msg(format!(
                    "scales length {} does not match expected {} on '{scale_key}'",
                    scales.len(),
                    expected_scales
                )));
            }

            if let Some(zp_key) = archive.resolve_name(&format!("{base_prefix}.weight_zero_point"))
            {
                if bits != 4 {
                    return Err(loader_err_msg(format!(
                        "unsupported {bits}-bit asymmetric weight_zero_point '{zp_key}' (only 4-bit zero-points are supported)"
                    )));
                }
                let zp_info = archive
                    .tensor_info(&zp_key)
                    .map_err(|e| loader_err_msg(format!("tensor_info('{zp_key}') failed: {e}")))?;
                if !matches!(zp_info.dtype.as_str(), "I32" | "U32") {
                    return Err(loader_err_msg(format!(
                        "unsupported weight_zero_point dtype '{}' on '{zp_key}' (expected I32/U32)",
                        zp_info.dtype
                    )));
                }
                if !n.is_multiple_of(8) || zp_info.shape.as_slice() != [n / 8, num_groups] {
                    return Err(loader_err_msg(format!(
                        "unexpected weight_zero_point shape {:?} on '{zp_key}' (expected [{}, {num_groups}])",
                        zp_info.shape,
                        n / 8
                    )));
                }
                let qzeros = archive
                    .read_u32(&zp_key)
                    .map_err(|e| loader_err_msg(format!("read_u32('{zp_key}') failed: {e}")))?;
                let expected_qzeros = (n / 8)
                    .checked_mul(num_groups)
                    .ok_or_else(|| loader_err("zero-point dimensions overflow"))?;
                if qzeros.len() != expected_qzeros {
                    return Err(loader_err_msg(format!(
                        "zero-point length {} does not match expected {} on '{zp_key}'",
                        qzeros.len(),
                        expected_qzeros
                    )));
                }
                return Ok(Self::U4ZpNMajor {
                    packed,
                    scales,
                    qzeros,
                    n,
                    k,
                    group_size,
                });
            }
            if quant.expects_zero_points() && !base_prefix.ends_with("embed_tokens") {
                return Err(loader_err_msg(format!(
                    "missing '{base_prefix}.weight_zero_point' required by asymmetric compressed-tensors config"
                )));
            }
            return if bits == 8 {
                Ok(Self::U8B128NMajor {
                    packed,
                    scales,
                    n,
                    k,
                    group_size,
                    channelwise,
                })
            } else if bits == 2 {
                Ok(Self::U2B2NMajor {
                    packed,
                    scales,
                    n,
                    k,
                    group_size,
                    code_offset_half: quant.u2_code_offset_half(),
                })
            } else {
                Ok(Self::U4B8NMajor {
                    packed,
                    scales,
                    n,
                    k,
                    group_size,
                })
            };
        }

        // 2. GPTQ / AutoRound / AutoAWQ (`*.qweight` + `*.scales` [+ `*.qzeros` / `*.g_idx`])
        let qweight_key = format!("{base_prefix}.qweight");
        if let Some(real_qw) = archive.resolve_name(&qweight_key) {
            let scale_key = archive
                .resolve_name(&format!("{base_prefix}.scales"))
                .ok_or_else(|| {
                    loader_err_msg(format!(
                        "missing '{base_prefix}.scales' for quantized tensor '{real_qw}'"
                    ))
                })?;
            let qw_info = archive
                .tensor_info(&real_qw)
                .map_err(|e| loader_err_msg(format!("tensor_info('{real_qw}') failed: {e}")))?;
            let s_info = archive
                .tensor_info(&scale_key)
                .map_err(|e| loader_err_msg(format!("tensor_info('{scale_key}') failed: {e}")))?;
            if qw_info.shape.len() != 2 || s_info.shape.len() != 2 || s_info.shape[0] == 0 {
                return Err(loader_err_msg(format!(
                    "invalid 2D qweight/scales shapes for '{base_prefix}': qweight={:?}, scales={:?}",
                    qw_info.shape, s_info.shape
                )));
            }
            if !matches!(qw_info.dtype.as_str(), "I32" | "U32") {
                return Err(loader_err_msg(format!(
                    "unsupported qweight dtype '{}' on '{real_qw}' (expected I32/U32)",
                    qw_info.dtype
                )));
            }

            if quant.is_awq_packing() {
                let k = qw_info.shape[0];
                let n8 = qw_info.shape[1];
                let n = n8
                    .checked_mul(8)
                    .ok_or_else(|| loader_err("overflow on AWQ N dimension"))?;
                let num_groups = s_info.shape[0];
                if n8 == 0
                    || k == 0
                    || num_groups == 0
                    || !k.is_multiple_of(8)
                    || s_info.shape[1] != n
                    || !k.is_multiple_of(num_groups)
                {
                    return Err(loader_err_msg(format!(
                        "mismatched AWQ qweight {:?} / scales {:?} on '{base_prefix}' (expected [K, N/8] and [K/g, N])",
                        qw_info.shape, s_info.shape
                    )));
                }
                let group_size = k / num_groups;
                let qw_k_n8 = archive
                    .read_u32(&real_qw)
                    .map_err(|e| loader_err_msg(format!("read_u32('{real_qw}') failed: {e}")))?;
                let expected_qw = k
                    .checked_mul(n8)
                    .ok_or_else(|| loader_err("AWQ qweight dimensions overflow"))?;
                if qw_k_n8.len() != expected_qw {
                    return Err(loader_err_msg(format!(
                        "AWQ qweight length {} does not match expected {} on '{real_qw}'",
                        qw_k_n8.len(),
                        expected_qw
                    )));
                }
                let packed = unpack_awq_qweight_k_n8_to_n_major(&qw_k_n8, k, n);
                let scales_kg_n = archive.read_f16_bits(&scale_key).map_err(|e| {
                    loader_err_msg(format!("read_f16_bits('{scale_key}') failed: {e}"))
                })?;
                let expected_sc = num_groups
                    .checked_mul(n)
                    .ok_or_else(|| loader_err("AWQ scale dimensions overflow"))?;
                if scales_kg_n.len() != expected_sc {
                    return Err(loader_err_msg(format!(
                        "AWQ scales length {} does not match expected {} on '{scale_key}'",
                        scales_kg_n.len(),
                        expected_sc
                    )));
                }
                let mut scales_n_kg = vec![0u16; n * num_groups];
                for g in 0..num_groups {
                    for c in 0..n {
                        scales_n_kg[c * num_groups + g] = scales_kg_n[g * n + c];
                    }
                }
                if quant.expects_zero_points() {
                    let qz_key = archive
                        .resolve_name(&format!("{base_prefix}.qzeros"))
                        .ok_or_else(|| {
                            loader_err_msg(format!(
                                "missing '{base_prefix}.qzeros' required by AWQ zero_point=true config"
                            ))
                        })?;
                    let qz_info = archive.tensor_info(&qz_key).map_err(|e| {
                        loader_err_msg(format!("tensor_info('{qz_key}') failed: {e}"))
                    })?;
                    if !matches!(qz_info.dtype.as_str(), "I32" | "U32") {
                        return Err(loader_err_msg(format!(
                            "unsupported qzeros dtype '{}' on '{qz_key}' (expected I32/U32)",
                            qz_info.dtype
                        )));
                    }
                    if qz_info.shape.as_slice() != [num_groups, n8] {
                        return Err(loader_err_msg(format!(
                            "unexpected AWQ qzeros shape {:?} on '{qz_key}' (expected [{num_groups}, {n8}])",
                            qz_info.shape
                        )));
                    }
                    let qz_kg_n8 = archive
                        .read_u32(&qz_key)
                        .map_err(|e| loader_err_msg(format!("read_u32('{qz_key}') failed: {e}")))?;
                    let expected_qz = num_groups
                        .checked_mul(n8)
                        .ok_or_else(|| loader_err("AWQ zero-point dimensions overflow"))?;
                    if qz_kg_n8.len() != expected_qz {
                        return Err(loader_err_msg(format!(
                            "AWQ qzeros length {} does not match expected {} on '{qz_key}'",
                            qz_kg_n8.len(),
                            expected_qz
                        )));
                    }
                    let qzeros = unpack_awq_qzeros_kg_n8_to_n_major(&qz_kg_n8, k, n, group_size);
                    return Ok(Self::U4ZpNMajor {
                        packed,
                        scales: scales_n_kg,
                        qzeros,
                        n,
                        k,
                        group_size,
                    });
                }
                return Ok(Self::U4B8NMajor {
                    packed,
                    scales: scales_n_kg,
                    n,
                    k,
                    group_size,
                });
            }

            let bits = if quant.bits() == 8 { 8usize } else { 4usize };
            let pack_factor = 32 / bits;
            let k = qw_info.shape[0]
                .checked_mul(pack_factor)
                .ok_or_else(|| loader_err("overflow on GPTQ K dimension"))?;
            let n = qw_info.shape[1];
            let num_groups = s_info.shape[0];
            if n == 0
                || k == 0
                || num_groups == 0
                || s_info.shape[1] != n
                || !k.is_multiple_of(num_groups)
            {
                return Err(loader_err_msg(format!(
                    "mismatched GPTQ qweight {:?} / scales {:?} ({bits}-bit) on '{base_prefix}'",
                    qw_info.shape, s_info.shape
                )));
            }
            let group_size = k.checked_div(num_groups).unwrap_or(quant.group_size_or(k));
            let channelwise = num_groups == 1 && (quant.is_channelwise() || k > 128);
            if let Some(g_idx_key) = archive.resolve_name(&format!("{base_prefix}.g_idx")) {
                let g_idx = archive
                    .read_u32(&g_idx_key)
                    .map_err(|e| loader_err_msg(format!("read_u32('{g_idx_key}') failed: {e}")))?;
                validate_static_gptq_g_idx(
                    &g_idx,
                    k,
                    if channelwise { 0 } else { group_size },
                    &g_idx_key,
                )
                .map_err(|e| loader_err_msg(e.to_string()))?;
            }
            let qw_raw = archive
                .read_u32(&real_qw)
                .map_err(|e| loader_err_msg(format!("read_u32('{real_qw}') failed: {e}")))?;
            let expected_qw = (k / pack_factor)
                .checked_mul(n)
                .ok_or_else(|| loader_err("GPTQ qweight dimensions overflow"))?;
            if qw_raw.len() != expected_qw {
                return Err(loader_err_msg(format!(
                    "GPTQ qweight length {} does not match expected {} on '{real_qw}'",
                    qw_raw.len(),
                    expected_qw
                )));
            }
            let packed = if bits == 8 {
                transpose_gptq_qweight_k4_n_to_n_major(&qw_raw, k, n)
            } else {
                transpose_gptq_qweight_k8_n_to_n_major(&qw_raw, k, n)
            };
            let scales_kg_n = archive
                .read_f16_bits(&scale_key)
                .map_err(|e| loader_err_msg(format!("read_f16_bits('{scale_key}') failed: {e}")))?;
            let expected_sc = num_groups
                .checked_mul(n)
                .ok_or_else(|| loader_err("GPTQ scale dimensions overflow"))?;
            if scales_kg_n.len() != expected_sc {
                return Err(loader_err_msg(format!(
                    "GPTQ scales length {} does not match expected {} on '{scale_key}'",
                    scales_kg_n.len(),
                    expected_sc
                )));
            }
            let mut scales_n_kg = vec![0u16; n * num_groups];
            const TILE: usize = 32;
            for g_base in (0..num_groups).step_by(TILE) {
                let g_end = (g_base + TILE).min(num_groups);
                for c_base in (0..n).step_by(TILE) {
                    let c_end = (c_base + TILE).min(n);
                    for g in g_base..g_end {
                        let src_row = &scales_kg_n[g * n..g * n + c_end];
                        for (c, &val) in src_row.iter().enumerate().skip(c_base) {
                            scales_n_kg[c * num_groups + g] = val;
                        }
                    }
                }
            }
            return if bits == 8 {
                Ok(Self::U8B128NMajor {
                    packed,
                    scales: scales_n_kg,
                    n,
                    k,
                    group_size,
                    channelwise,
                })
            } else {
                Ok(Self::U4B8NMajor {
                    packed,
                    scales: scales_n_kg,
                    n,
                    k,
                    group_size,
                })
            };
        }

        // 3. Unquantized FP16 / BF16 / FP32 (`*.weight`)
        let weight_key = archive
            .resolve_name(&format!("{base_prefix}.weight"))
            .ok_or_else(|| {
                if archive
                    .resolve_name(&format!("{base_prefix}_blocks"))
                    .is_some()
                    || archive
                        .resolve_name(&format!("{base_prefix}.weight_blocks"))
                        .is_some()
                {
                    loader_err_msg(format!(
                        "unsupported MXFP4/NVFP4 block-quantized tensor at '{base_prefix}' (sm_86/sm_89 supports W4A16/W8A16 integer Marlin or FP16/BF16)"
                    ))
                } else {
                    loader_err_msg(format!(
                        "missing tensor '{base_prefix}.weight' (nor quantized .weight_packed / .qweight)"
                    ))
                }
            })?;
        if (archive
            .resolve_name(&format!("{base_prefix}.weight_scale"))
            .is_some()
            && archive
                .resolve_name(&format!("{base_prefix}.weight_packed"))
                .is_none())
            || archive
                .resolve_name(&format!("{base_prefix}.weight_scale_inv"))
                .is_some()
        {
            return Err(loader_err_msg(format!(
                "unsupported FP8/float-quantized tensor '{weight_key}' (accompanied by weight_scale/weight_scale_inv; warp34 sm_86/sm_89 spine requires W4A16/W8A16 or FP16/BF16)"
            )));
        }
        let w_info = archive
            .tensor_info(&weight_key)
            .map_err(|e| loader_err_msg(format!("tensor_info('{weight_key}') failed: {e}")))?;
        if w_info.shape.len() != 2 {
            return Err(loader_err_msg(format!(
                "expected 2D weight tensor for '{weight_key}', found shape {:?} (dtype={})",
                w_info.shape, w_info.dtype
            )));
        }
        let n = w_info.shape[0];
        let k = w_info.shape[1];
        let weight = archive
            .read_f16_bits(&weight_key)
            .map_err(|e| loader_err_msg(format!("read_f16_bits('{weight_key}') failed: {e}")))?;
        let expected_weight = n
            .checked_mul(k)
            .ok_or_else(|| loader_err("dense weight dimensions overflow"))?;
        if weight.len() != expected_weight {
            return Err(loader_err_msg(format!(
                "dense weight element count {} does not match expected {} on '{weight_key}'",
                weight.len(),
                expected_weight
            )));
        }
        Ok(Self::DenseF16 { weight, n, k })
    }

    pub(crate) fn into_slice_rows(self, row_start: usize, row_end: usize) -> Self {
        if row_start == 0 && row_end == self.dims().0 {
            return self;
        }
        self.slice_rows(row_start, row_end)
    }

    pub(crate) fn into_slice_cols(self, col_start: usize, col_end: usize) -> Result<Self> {
        let full_k = self.dims().1;
        if col_start >= col_end || col_end > full_k {
            return Err(loader_err("invalid linear K shard"));
        }
        if let Self::Hadamard { block_size, .. } = &self
            && (!col_start.is_multiple_of(*block_size) || !col_end.is_multiple_of(*block_size))
        {
            return Err(loader_err("K shard splits a Hadamard block"));
        }
        if col_start == 0 && col_end == full_k {
            return Ok(self);
        }
        Ok(self.slice_cols_inner(col_start, col_end))
    }

    pub(crate) fn slice_rows(&self, row_start: usize, row_end: usize) -> Self {
        let out_n = row_end - row_start;
        match self {
            Self::Hadamard {
                inner,
                block_size,
                pre_signs,
            } => Self::Hadamard {
                inner: Box::new(inner.slice_rows(row_start, row_end)),
                block_size: *block_size,
                pre_signs: pre_signs.clone(),
            },
            Self::AffineInt4G256 {
                packed,
                scales,
                offsets,
                k,
                ..
            } => {
                let pr = k / 2;
                let gr = k / 256;
                Self::AffineInt4G256 {
                    packed: packed[row_start * pr..row_end * pr].to_vec(),
                    scales: scales[row_start * gr..row_end * gr].to_vec(),
                    offsets: offsets[row_start * gr..row_end * gr].to_vec(),
                    n: out_n,
                    k: *k,
                }
            }
            Self::Ternary5Trit { packed_gpu, k, .. } => {
                if row_start.is_multiple_of(8) && row_end.is_multiple_of(8) {
                    let groups = k / 128;
                    let words_per_blk = groups * 56;
                    Self::Ternary5Trit {
                        packed_gpu: packed_gpu
                            [(row_start / 8) * words_per_blk..(row_end / 8) * words_per_blk]
                            .to_vec(),
                        n: out_n,
                        k: *k,
                    }
                } else {
                    let f16_all = self.to_f16_vec();
                    Self::DenseF16 {
                        weight: f16_all[row_start * k..row_end * k].to_vec(),
                        n: out_n,
                        k: *k,
                    }
                }
            }
            Self::U2B2NMajor {
                packed,
                scales,
                k,
                group_size,
                code_offset_half,
                ..
            } => {
                let words_per_row = k / 16;
                let groups_per_row = k / group_size;
                Self::U2B2NMajor {
                    packed: packed[row_start * words_per_row..row_end * words_per_row].to_vec(),
                    scales: scales[row_start * groups_per_row..row_end * groups_per_row].to_vec(),
                    n: out_n,
                    k: *k,
                    group_size: *group_size,
                    code_offset_half: *code_offset_half,
                }
            }
            Self::U4B8NMajor {
                packed,
                scales,
                k,
                group_size,
                ..
            } => {
                let words_per_row = k / 8;
                let groups_per_row = k / group_size;
                Self::U4B8NMajor {
                    packed: packed[row_start * words_per_row..row_end * words_per_row].to_vec(),
                    scales: scales[row_start * groups_per_row..row_end * groups_per_row].to_vec(),
                    n: out_n,
                    k: *k,
                    group_size: *group_size,
                }
            }
            Self::U4ZpNMajor {
                packed,
                scales,
                qzeros,
                k,
                group_size,
                ..
            } => {
                if row_start.is_multiple_of(8) && row_end.is_multiple_of(8) {
                    let words_per_row = k / 8;
                    let groups_per_row = k / group_size;
                    let zp_start = (row_start / 8) * groups_per_row;
                    let zp_end = (row_end / 8) * groups_per_row;
                    Self::U4ZpNMajor {
                        packed: packed[row_start * words_per_row..row_end * words_per_row].to_vec(),
                        scales: scales[row_start * groups_per_row..row_end * groups_per_row]
                            .to_vec(),
                        qzeros: qzeros[zp_start..zp_end].to_vec(),
                        n: out_n,
                        k: *k,
                        group_size: *group_size,
                    }
                } else {
                    let f16_all = self.to_f16_vec();
                    Self::DenseF16 {
                        weight: f16_all[row_start * k..row_end * k].to_vec(),
                        n: out_n,
                        k: *k,
                    }
                }
            }
            Self::U8B128NMajor {
                packed,
                scales,
                k,
                group_size,
                channelwise,
                ..
            } => {
                let words_per_row = k / 4;
                let groups_per_row = if *channelwise { 1 } else { k / group_size };
                Self::U8B128NMajor {
                    packed: packed[row_start * words_per_row..row_end * words_per_row].to_vec(),
                    scales: scales[row_start * groups_per_row..row_end * groups_per_row].to_vec(),
                    n: out_n,
                    k: *k,
                    group_size: *group_size,
                    channelwise: *channelwise,
                }
            }
            Self::DenseF16 { weight, k, .. } => Self::DenseF16 {
                weight: weight[row_start * k..row_end * k].to_vec(),
                n: out_n,
                k: *k,
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn slice_cols(&self, col_start: usize, col_end: usize) -> Result<Self> {
        if col_start >= col_end || col_end > self.dims().1 {
            return Err(loader_err("invalid linear K shard"));
        }
        if let Self::Hadamard { block_size, .. } = self
            && (!col_start.is_multiple_of(*block_size) || !col_end.is_multiple_of(*block_size))
        {
            return Err(loader_err("K shard splits a Hadamard block"));
        }
        Ok(self.slice_cols_inner(col_start, col_end))
    }

    fn slice_cols_inner(&self, col_start: usize, col_end: usize) -> Self {
        let out_k = col_end - col_start;
        match self {
            Self::Hadamard {
                inner,
                block_size,
                pre_signs,
            } => Self::Hadamard {
                inner: Box::new(inner.slice_cols_inner(col_start, col_end)),
                block_size: *block_size,
                pre_signs: pre_signs
                    .as_ref()
                    .map(|s| std::sync::Arc::from(&s[col_start..col_end])),
            },
            Self::AffineInt4G256 { n, k, .. } => {
                let dense = self.to_f16_vec();
                let col_major: Vec<u16> = dense
                    .chunks_exact(*k)
                    .flat_map(|row| row[col_start..col_end].iter().copied())
                    .collect();
                Self::DenseF16 {
                    weight: col_major,
                    n: *n,
                    k: out_k,
                }
            }
            Self::Ternary5Trit { packed_gpu, n, k } => {
                if !col_start.is_multiple_of(128) || !out_k.is_multiple_of(128) {
                    let dense = self.to_f16_vec();
                    let col_major: Vec<u16> = dense
                        .chunks_exact(*k)
                        .flat_map(|row| row[col_start..col_end].iter().copied())
                        .collect();
                    return Self::DenseF16 {
                        weight: col_major,
                        n: *n,
                        k: out_k,
                    };
                }
                let n_blks = n / 8;
                let in_groups = k / 128;
                let out_groups = out_k / 128;
                let g_start = col_start / 128;
                let mut new_packed = vec![0u32; n_blks * out_groups * 56];
                for blk in 0..n_blks {
                    new_packed[blk * out_groups * 56..(blk + 1) * out_groups * 56].copy_from_slice(
                        &packed_gpu[(blk * in_groups + g_start) * 56
                            ..(blk * in_groups + g_start + out_groups) * 56],
                    );
                }
                Self::Ternary5Trit {
                    packed_gpu: new_packed,
                    n: *n,
                    k: out_k,
                }
            }
            Self::U2B2NMajor {
                packed,
                scales,
                n,
                k,
                group_size,
                code_offset_half,
            } => {
                let channelwise = *group_size == *k && *group_size > 128;
                if !col_start.is_multiple_of(16)
                    || !out_k.is_multiple_of(16)
                    || (!channelwise
                        && (!col_start.is_multiple_of(*group_size)
                            || !out_k.is_multiple_of(*group_size)))
                {
                    let dense = self.to_f16_vec();
                    let col_major: Vec<u16> = dense
                        .chunks_exact(*k)
                        .flat_map(|row| row[col_start..col_end].iter().copied())
                        .collect();
                    return Self::DenseF16 {
                        weight: col_major,
                        n: *n,
                        k: out_k,
                    };
                }
                let in_words = k / 16;
                let out_words = out_k / 16;
                let w_start = col_start / 16;
                let in_groups = k / group_size;
                let out_groups = if channelwise { 1 } else { out_k / group_size };
                let g_start = if channelwise {
                    0
                } else {
                    col_start / group_size
                };
                let mut new_packed = vec![0u32; n * out_words];
                let mut new_scales = vec![0u16; n * out_groups];
                for r in 0..*n {
                    new_packed[r * out_words..(r + 1) * out_words].copy_from_slice(
                        &packed[r * in_words + w_start..r * in_words + w_start + out_words],
                    );
                    new_scales[r * out_groups..(r + 1) * out_groups].copy_from_slice(
                        &scales[r * in_groups + g_start..r * in_groups + g_start + out_groups],
                    );
                }
                Self::U2B2NMajor {
                    packed: new_packed,
                    scales: new_scales,
                    n: *n,
                    k: out_k,
                    group_size: if channelwise { out_k } else { *group_size },
                    code_offset_half: *code_offset_half,
                }
            }
            Self::U4B8NMajor {
                packed,
                scales,
                n,
                k,
                group_size,
            } => {
                let channelwise = *group_size == *k && *group_size > 128;
                if !col_start.is_multiple_of(8)
                    || !out_k.is_multiple_of(8)
                    || (!channelwise
                        && (!col_start.is_multiple_of(*group_size)
                            || !out_k.is_multiple_of(*group_size)))
                {
                    let dense = self.to_f16_vec();
                    let col_major: Vec<u16> = dense
                        .chunks_exact(*k)
                        .flat_map(|row| row[col_start..col_end].iter().copied())
                        .collect();
                    return Self::DenseF16 {
                        weight: col_major,
                        n: *n,
                        k: out_k,
                    };
                }
                let in_words = k / 8;
                let out_words = out_k / 8;
                let w_start = col_start / 8;
                let in_groups = k / group_size;
                let out_groups = if channelwise { 1 } else { out_k / group_size };
                let g_start = if channelwise {
                    0
                } else {
                    col_start / group_size
                };
                let mut new_packed = vec![0u32; n * out_words];
                let mut new_scales = vec![0u16; n * out_groups];
                for r in 0..*n {
                    new_packed[r * out_words..(r + 1) * out_words].copy_from_slice(
                        &packed[r * in_words + w_start..r * in_words + w_start + out_words],
                    );
                    new_scales[r * out_groups..(r + 1) * out_groups].copy_from_slice(
                        &scales[r * in_groups + g_start..r * in_groups + g_start + out_groups],
                    );
                }
                Self::U4B8NMajor {
                    packed: new_packed,
                    scales: new_scales,
                    n: *n,
                    k: out_k,
                    group_size: if channelwise { out_k } else { *group_size },
                }
            }
            Self::U4ZpNMajor {
                packed,
                scales,
                qzeros,
                n,
                k,
                group_size,
            } => {
                if !col_start.is_multiple_of(8)
                    || !out_k.is_multiple_of(8)
                    || !col_start.is_multiple_of(*group_size)
                    || !out_k.is_multiple_of(*group_size)
                {
                    let dense = self.to_f16_vec();
                    let col_major: Vec<u16> = dense
                        .chunks_exact(*k)
                        .flat_map(|row| row[col_start..col_end].iter().copied())
                        .collect();
                    return Self::DenseF16 {
                        weight: col_major,
                        n: *n,
                        k: out_k,
                    };
                }
                let in_words = k / 8;
                let out_words = out_k / 8;
                let w_start = col_start / 8;
                let in_groups = k / group_size;
                let out_groups = out_k / group_size;
                let g_start = col_start / group_size;
                let mut new_packed = vec![0u32; n * out_words];
                let mut new_scales = vec![0u16; n * out_groups];
                for r in 0..*n {
                    new_packed[r * out_words..(r + 1) * out_words].copy_from_slice(
                        &packed[r * in_words + w_start..r * in_words + w_start + out_words],
                    );
                    new_scales[r * out_groups..(r + 1) * out_groups].copy_from_slice(
                        &scales[r * in_groups + g_start..r * in_groups + g_start + out_groups],
                    );
                }
                let n8 = n / 8;
                let mut new_qzeros = vec![0u32; n8 * out_groups];
                for np in 0..n8 {
                    new_qzeros[np * out_groups..(np + 1) * out_groups].copy_from_slice(
                        &qzeros[np * in_groups + g_start..np * in_groups + g_start + out_groups],
                    );
                }
                Self::U4ZpNMajor {
                    packed: new_packed,
                    scales: new_scales,
                    qzeros: new_qzeros,
                    n: *n,
                    k: out_k,
                    group_size: *group_size,
                }
            }
            Self::U8B128NMajor {
                packed,
                scales,
                n,
                k,
                group_size,
                channelwise,
            } => {
                if !col_start.is_multiple_of(4)
                    || !out_k.is_multiple_of(4)
                    || (!*channelwise
                        && (!col_start.is_multiple_of(*group_size)
                            || !out_k.is_multiple_of(*group_size)))
                {
                    let dense = self.to_f16_vec();
                    let col_major: Vec<u16> = dense
                        .chunks_exact(*k)
                        .flat_map(|row| row[col_start..col_end].iter().copied())
                        .collect();
                    return Self::DenseF16 {
                        weight: col_major,
                        n: *n,
                        k: out_k,
                    };
                }
                let in_words = k / 4;
                let out_words = out_k / 4;
                let w_start = col_start / 4;
                let mut new_packed = vec![0u32; n * out_words];
                for r in 0..*n {
                    new_packed[r * out_words..(r + 1) * out_words].copy_from_slice(
                        &packed[r * in_words + w_start..r * in_words + w_start + out_words],
                    );
                }
                if *channelwise {
                    Self::U8B128NMajor {
                        packed: new_packed,
                        scales: scales.clone(),
                        n: *n,
                        k: out_k,
                        group_size: out_k,
                        channelwise: true,
                    }
                } else {
                    let in_groups = k / group_size;
                    let out_groups = out_k / group_size;
                    let g_start = col_start / group_size;
                    let mut new_scales = vec![0u16; n * out_groups];
                    for r in 0..*n {
                        new_scales[r * out_groups..(r + 1) * out_groups].copy_from_slice(
                            &scales[r * in_groups + g_start..r * in_groups + g_start + out_groups],
                        );
                    }
                    Self::U8B128NMajor {
                        packed: new_packed,
                        scales: new_scales,
                        n: *n,
                        k: out_k,
                        group_size: *group_size,
                        channelwise: false,
                    }
                }
            }
            Self::DenseF16 { weight, n, k } => {
                let mut new_weight = vec![0u16; n * out_k];
                for r in 0..*n {
                    new_weight[r * out_k..(r + 1) * out_k]
                        .copy_from_slice(&weight[r * k + col_start..r * k + col_end]);
                }
                Self::DenseF16 {
                    weight: new_weight,
                    n: *n,
                    k: out_k,
                }
            }
        }
    }

    pub(crate) fn concat_rows(parts: &[Self]) -> Result<Self> {
        Self::concat_row_refs(&parts.iter().collect::<Vec<_>>())
    }

    fn concat_row_refs(parts: &[&Self]) -> Result<Self> {
        if parts.iter().any(|p| matches!(p, Self::Hadamard { .. })) {
            return Self::concat_transformed_rows(parts);
        }
        if parts.is_empty() {
            return Err(loader_err_msg("concat_rows called with empty parts"));
        }
        let k = parts[0].dims().1;
        for (i, p) in parts.iter().enumerate() {
            if p.dims().1 != k {
                return Err(loader_err_msg(format!(
                    "concat_rows K mismatch: part {i} has K={} but part 0 has K={k}",
                    p.dims().1
                )));
            }
        }
        if matches!(&parts[0], Self::Ternary5Trit { .. })
            && parts.iter().all(|p| matches!(p, Self::Ternary5Trit { .. }))
        {
            let cap: usize = parts
                .iter()
                .map(|p| match p {
                    Self::Ternary5Trit { packed_gpu, .. } => packed_gpu.len(),
                    _ => 0,
                })
                .sum();
            let mut packed_gpu = Vec::with_capacity(cap);
            let mut total_n = 0;
            for p in parts {
                if let Self::Ternary5Trit {
                    packed_gpu: pk, n, ..
                } = p
                {
                    packed_gpu.extend_from_slice(pk);
                    total_n += n;
                }
            }
            return Ok(Self::Ternary5Trit {
                packed_gpu,
                n: total_n,
                k,
            });
        }
        if let Self::U2B2NMajor {
            group_size: gs0,
            code_offset_half: co0,
            ..
        } = &parts[0]
            && parts.iter().all(|p| {
                matches!(
                    p,
                    Self::U2B2NMajor {
                        group_size,
                        code_offset_half,
                        ..
                    } if group_size == gs0 && code_offset_half == co0
                )
            })
        {
            let cap_pk: usize = parts
                .iter()
                .map(|p| match p {
                    Self::U2B2NMajor { packed, .. } => packed.len(),
                    _ => 0,
                })
                .sum();
            let cap_sc: usize = parts
                .iter()
                .map(|p| match p {
                    Self::U2B2NMajor { scales, .. } => scales.len(),
                    _ => 0,
                })
                .sum();
            let mut packed = Vec::with_capacity(cap_pk);
            let mut scales = Vec::with_capacity(cap_sc);
            let mut total_n = 0;
            for p in parts {
                if let Self::U2B2NMajor {
                    packed: pk,
                    scales: sc,
                    n,
                    ..
                } = p
                {
                    packed.extend_from_slice(pk);
                    scales.extend_from_slice(sc);
                    total_n += *n;
                }
            }
            return Ok(Self::U2B2NMajor {
                packed,
                scales,
                n: total_n,
                k,
                group_size: *gs0,
                code_offset_half: *co0,
            });
        }

        if let Self::U4B8NMajor {
            group_size: gs0, ..
        } = &parts[0]
            && parts
                .iter()
                .all(|p| matches!(p, Self::U4B8NMajor { group_size, .. } if group_size == gs0))
        {
            let cap_pk: usize = parts
                .iter()
                .map(|p| match p {
                    Self::U4B8NMajor { packed, .. } => packed.len(),
                    _ => 0,
                })
                .sum();
            let cap_sc: usize = parts
                .iter()
                .map(|p| match p {
                    Self::U4B8NMajor { scales, .. } => scales.len(),
                    _ => 0,
                })
                .sum();
            let mut packed = Vec::with_capacity(cap_pk);
            let mut scales = Vec::with_capacity(cap_sc);
            let mut total_n = 0;
            for p in parts {
                if let Self::U4B8NMajor {
                    packed: pk,
                    scales: sc,
                    n,
                    ..
                } = p
                {
                    packed.extend_from_slice(pk);
                    scales.extend_from_slice(sc);
                    total_n += *n;
                }
            }
            return Ok(Self::U4B8NMajor {
                packed,
                scales,
                n: total_n,
                k,
                group_size: *gs0,
            });
        }

        if let Self::U2B2NMajor {
            group_size: gs0, ..
        }
        | Self::U4B8NMajor {
            group_size: gs0, ..
        } = &parts[0]
            && parts.iter().all(|p| {
                matches!(
                    p,
                    Self::U2B2NMajor { group_size, .. } | Self::U4B8NMajor { group_size, .. }
                        if group_size == gs0
                )
            })
        {
            let cap_pk: usize = parts
                .iter()
                .map(|p| match p {
                    Self::U2B2NMajor { packed, .. } => packed.len() * 2,
                    Self::U4B8NMajor { packed, .. } => packed.len(),
                    _ => 0,
                })
                .sum();
            let cap_sc: usize = parts
                .iter()
                .map(|p| match p {
                    Self::U2B2NMajor { scales, .. } | Self::U4B8NMajor { scales, .. } => {
                        scales.len()
                    }
                    _ => 0,
                })
                .sum();
            let mut packed = Vec::with_capacity(cap_pk);
            let mut scales = Vec::with_capacity(cap_sc);
            let mut total_n = 0;
            for p in parts {
                match p {
                    Self::U2B2NMajor {
                        packed: pk,
                        scales: sc,
                        n,
                        code_offset_half,
                        ..
                    } => {
                        if *code_offset_half {
                            packed.extend_from_slice(&repack_u2b2_sym_to_u4b8(pk));
                            scales.extend_from_slice(&halve_f16_scales(sc));
                        } else {
                            packed.extend_from_slice(&repack_u2b2_to_u4b8(pk));
                            scales.extend_from_slice(sc);
                        }
                        total_n += *n;
                    }
                    Self::U4B8NMajor {
                        packed: pk,
                        scales: sc,
                        n,
                        ..
                    } => {
                        packed.extend_from_slice(pk);
                        scales.extend_from_slice(sc);
                        total_n += *n;
                    }
                    _ => unreachable!(),
                }
            }
            return Ok(Self::U4B8NMajor {
                packed,
                scales,
                n: total_n,
                k,
                group_size: *gs0,
            });
        }

        if let Self::U4ZpNMajor {
            group_size: gs0, ..
        } = &parts[0]
            && parts.iter().all(
                |p| matches!(p, Self::U4ZpNMajor { group_size, n, .. } if group_size == gs0 && n.is_multiple_of(8)),
            )
        {
            let cap_pk: usize = parts
                .iter()
                .map(|p| match p {
                    Self::U4ZpNMajor { packed, .. } => packed.len(),
                    _ => 0,
                })
                .sum();
            let cap_sc: usize = parts
                .iter()
                .map(|p| match p {
                    Self::U4ZpNMajor { scales, .. } => scales.len(),
                    _ => 0,
                })
                .sum();
            let cap_qz: usize = parts
                .iter()
                .map(|p| match p {
                    Self::U4ZpNMajor { qzeros, .. } => qzeros.len(),
                    _ => 0,
                })
                .sum();
            let mut packed = Vec::with_capacity(cap_pk);
            let mut scales = Vec::with_capacity(cap_sc);
            let mut qzeros = Vec::with_capacity(cap_qz);
            let mut total_n = 0;
            for p in parts {
                if let Self::U4ZpNMajor {
                    packed: pk,
                    scales: sc,
                    qzeros: qz,
                    n,
                    ..
                } = p
                {
                    packed.extend_from_slice(pk);
                    scales.extend_from_slice(sc);
                    qzeros.extend_from_slice(qz);
                    total_n += *n;
                }
            }
            return Ok(Self::U4ZpNMajor {
                packed,
                scales,
                qzeros,
                n: total_n,
                k,
                group_size: *gs0,
            });
        }

        if let Self::U8B128NMajor {
            group_size: gs0,
            channelwise: cw0,
            ..
        } = &parts[0]
            && parts.iter().all(|p| {
                matches!(
                    p,
                    Self::U8B128NMajor {
                        group_size,
                        channelwise,
                        ..
                    } if group_size == gs0 && channelwise == cw0
                )
            })
        {
            let cap_pk: usize = parts
                .iter()
                .map(|p| match p {
                    Self::U8B128NMajor { packed, .. } => packed.len(),
                    _ => 0,
                })
                .sum();
            let cap_sc: usize = parts
                .iter()
                .map(|p| match p {
                    Self::U8B128NMajor { scales, .. } => scales.len(),
                    _ => 0,
                })
                .sum();
            let mut packed = Vec::with_capacity(cap_pk);
            let mut scales = Vec::with_capacity(cap_sc);
            let mut total_n = 0;
            for p in parts {
                if let Self::U8B128NMajor {
                    packed: pk,
                    scales: sc,
                    n,
                    ..
                } = p
                {
                    packed.extend_from_slice(pk);
                    scales.extend_from_slice(sc);
                    total_n += *n;
                }
            }
            return Ok(Self::U8B128NMajor {
                packed,
                scales,
                n: total_n,
                k,
                group_size: *gs0,
                channelwise: *cw0,
            });
        }

        let total_rows: usize = parts.iter().map(|p| p.dims().0).sum();
        let mut weight = Vec::with_capacity(total_rows.saturating_mul(k));
        let mut total_n = 0;
        for p in parts {
            if let Self::DenseF16 { weight: w, n, .. } = p {
                weight.extend_from_slice(w);
                total_n += *n;
            } else {
                let dq = p.to_f16_vec();
                weight.extend_from_slice(&dq);
                total_n += p.dims().0;
            }
        }
        Ok(Self::DenseF16 {
            weight,
            n: total_n,
            k,
        })
    }

    #[cfg(feature = "cuda")]
    fn repack_with_staging(
        packed: &[u32],
        n: usize,
        k: usize,
        bits: usize,
        arena: &mut DeviceArena,
        stream: &CudaStream,
        staging: &mut UploadStaging<'_>,
    ) -> Result<u64> {
        let bytes = packed.len() * 4;
        let b_q_weight_ptr = arena.alloc_aligned(bytes)?;
        let ex = stream.exec(0, 0);
        let mut oversized_buf = None;
        let (r_slot, staging_addr) = match staging {
            UploadStaging::Single(repack_staging) => {
                if bytes > repack_staging.len_bytes {
                    let buf = DeviceBuffer::alloc_on_stream(stream.device_id, bytes, stream)?;
                    buf.copy_from_host(packed, stream)?;
                    let addr = buf.addr();
                    oversized_buf = Some(buf);
                    (None, addr)
                } else {
                    repack_staging.copy_from_host(packed, stream)?;
                    (None, repack_staging.addr())
                }
            }
            UploadStaging::Pipelined(ring) => {
                if bytes > ring.repack_capacity() {
                    let buf = DeviceBuffer::alloc_on_stream(stream.device_id, bytes, stream)?;
                    buf.copy_from_host(packed, stream)?;
                    let addr = buf.addr();
                    oversized_buf = Some(buf);
                    (None, addr)
                } else {
                    let (idx, addr) = ring.stage_repack_input(packed, stream)?;
                    (Some(idx), addr)
                }
            }
        };
        // SAFETY: staging capacity is checked and the destination reserves the
        // same packed byte count. Upload/repack are ordered on stream. The loader
        // supplies packed length and N/K consistent with the selected bit width.
        let rc = unsafe {
            if bits == 8 {
                ffi::warp34_marlin_repack_int8(
                    &ex,
                    staging_addr as *const u32,
                    b_q_weight_ptr as *mut u32,
                    k as i64,
                    n as i64,
                )
            } else if bits == 2 {
                ffi::warp34_marlin_repack_int2(
                    &ex,
                    staging_addr as *const u32,
                    b_q_weight_ptr as *mut u32,
                    k as i64,
                    n as i64,
                )
            } else {
                ffi::warp34_marlin_repack_int4(
                    &ex,
                    staging_addr as *const u32,
                    b_q_weight_ptr as *mut u32,
                    k as i64,
                    n as i64,
                )
            }
        };
        check_rc(rc, "warp34_marlin_repack")?;
        if let (UploadStaging::Pipelined(ring), Some(idx)) = (staging, r_slot) {
            ring.finish_repack_stage(idx, stream)?;
        }
        if oversized_buf.is_some() {
            stream.synchronize()?;
            drop(oversized_buf);
        }
        Ok(b_q_weight_ptr)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn upload(
        &self,
        arena: &mut DeviceArena,
        stream: &CudaStream,
        repack_staging: &DeviceBuffer,
    ) -> Result<LinearProj> {
        let mut staging = UploadStaging::Single(repack_staging);
        self.upload_with(arena, stream, &mut staging)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn upload_pipelined(
        &self,
        arena: &mut DeviceArena,
        stream: &CudaStream,
        ring: &mut crate::cuda::PinnedUploadRing,
    ) -> Result<LinearProj> {
        let mut staging = UploadStaging::Pipelined(ring);
        self.upload_with(arena, stream, &mut staging)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn upload_with(
        &self,
        arena: &mut DeviceArena,
        stream: &CudaStream,
        staging: &mut UploadStaging<'_>,
    ) -> Result<LinearProj> {
        let marlin_geom_ok = |n: usize, k: usize| {
            (n.is_multiple_of(MARLIN_TILE_N) && k.is_multiple_of(MARLIN_TILE_K_W4))
                || (n.is_multiple_of(MARLIN_TILE_K_W4) && k.is_multiple_of(MARLIN_TILE_N))
        };
        match self {
            Self::Hadamard {
                inner,
                block_size,
                pre_signs,
            } => inner.upload_hadamard_with(
                *block_size,
                pre_signs.as_deref(),
                arena,
                stream,
                staging,
            ),
            Self::AffineInt4G256 {
                packed,
                scales,
                offsets,
                n,
                k,
            } => {
                // Exact algebraic split: (q + offset) * scale = (q - 8) * scale + (offset + 8) * scale.
                // Repack (q - 8) * scale into Marlin W4A16 (group_size=128, duplicating each
                // g256 scale twice) for full Tensor Core throughput across all M, padding N up
                // to a multiple of MARLIN_TILE_N (64) when TP sharding yields a non-64-aligned N
                // (e.g. Muse Glimmer 202,048 / 2 = 101,024 -> 101,056), plus a coalesced
                // `[k/256, n]` FP16 group-bias correction table.
                let n_pad = (*n).div_ceil(MARLIN_TILE_N) * MARLIN_TILE_N;
                let words_per_row = *k / 8;
                let mut packed_u32 = Vec::with_capacity(n_pad * words_per_row);
                packed_u32.extend(
                    packed
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| u32::from_le_bytes(c)),
                );
                packed_u32.resize(n_pad * words_per_row, 0x8888_8888u32);
                let groups256 = *k / 256;
                let mut scales_g128 = Vec::with_capacity(n_pad * groups256 * 2);
                for &s in scales {
                    scales_g128.push(s);
                    scales_g128.push(s);
                }
                scales_g128.resize(n_pad * groups256 * 2, 0u16);
                let b_q_weight_ptr =
                    Self::repack_with_staging(&packed_u32, n_pad, *k, 4, arena, stream, staging)?;
                let perm_scales = marlin_permute_scales_from_n_major(&scales_g128, *k, n_pad, 128);
                let b_scales_ptr = staging.upload_slice(arena, &perm_scales, stream)?;
                let mut bias_t = vec![0u16; groups256 * *n];
                for row in 0..*n {
                    for g in 0..groups256 {
                        let idx = row * groups256 + g;
                        let s = crate::cuda::f16_to_f32(scales[idx]);
                        let o = crate::cuda::f16_to_f32(offsets[idx]);
                        bias_t[g * *n + row] = crate::cuda::f32_to_f16((o + 8.0) * s);
                    }
                }
                let bias_t_ptr = staging.upload_slice(arena, &bias_t, stream)?;
                Ok(LinearProj::AffineInt4G256 {
                    b_q_weight_ptr,
                    b_scales_ptr,
                    bias_t_ptr,
                    size_n: *n,
                    size_n_pad: n_pad,
                    size_k: *k,
                })
            }
            Self::Ternary5Trit { packed_gpu, n, k } => {
                let packed_ptr = staging.upload_slice(arena, packed_gpu, stream)?;
                Ok(LinearProj::Ternary5Trit {
                    packed_ptr,
                    size_n: *n,
                    size_k: *k,
                })
            }
            Self::U2B2NMajor {
                packed,
                scales,
                n,
                k,
                group_size,
                code_offset_half,
            } => {
                let channelwise = *group_size == *k && *group_size > MARLIN_TILE_K_W4;
                if marlin_geom_ok(*n, *k)
                    && k.is_multiple_of(64)
                    && (channelwise || matches!(*group_size, 32 | 64 | 128))
                {
                    let b_q_weight_ptr =
                        Self::repack_with_staging(packed, *n, *k, 2, arena, stream, staging)?;
                    let perm_scales = marlin_permute_scales_from_n_major(
                        scales,
                        *k,
                        *n,
                        if channelwise { 0 } else { *group_size },
                    );
                    let b_scales_ptr = staging.upload_slice(arena, &perm_scales, stream)?;
                    Ok(LinearProj::MarlinW2A16 {
                        b_q_weight_ptr,
                        b_scales_ptr,
                        size_n: *n,
                        size_k: *k,
                        group_blocks: if channelwise {
                            MARLIN_CHANNELWISE_GROUP_BLOCKS
                        } else {
                            (*group_size / MARLIN_GROUP_BLOCK_K) as i32
                        },
                        code_offset_half: *code_offset_half,
                    })
                } else {
                    let f16_w = dequant_u2b2_n_major_to_f16_with_offset(
                        packed,
                        scales,
                        *n,
                        *k,
                        *group_size,
                        *code_offset_half,
                    );
                    let weight_ptr = staging.upload_slice(arena, &f16_w, stream)?;
                    Ok(LinearProj::DenseF16 {
                        weight_ptr,
                        size_n: *n,
                        size_k: *k,
                    })
                }
            }
            Self::U4B8NMajor {
                packed,
                scales,
                n,
                k,
                group_size,
            } => {
                let channelwise = *group_size == *k && *group_size > MARLIN_TILE_K_W4;
                if marlin_geom_ok(*n, *k) && (channelwise || matches!(*group_size, 32 | 64 | 128)) {
                    let b_q_weight_ptr =
                        Self::repack_with_staging(packed, *n, *k, 4, arena, stream, staging)?;
                    let perm_scales = marlin_permute_scales_from_n_major(
                        scales,
                        *k,
                        *n,
                        if channelwise { 0 } else { *group_size },
                    );
                    let b_scales_ptr = staging.upload_slice(arena, &perm_scales, stream)?;
                    Ok(LinearProj::MarlinW4A16 {
                        b_q_weight_ptr,
                        b_scales_ptr,
                        size_n: *n,
                        size_k: *k,
                        group_blocks: if channelwise {
                            MARLIN_CHANNELWISE_GROUP_BLOCKS
                        } else {
                            (*group_size / MARLIN_GROUP_BLOCK_K) as i32
                        },
                    })
                } else {
                    let f16_w = dequant_u4b8_n_major_to_f16(packed, scales, *n, *k, *group_size);
                    let weight_ptr = staging.upload_slice(arena, &f16_w, stream)?;
                    Ok(LinearProj::DenseF16 {
                        weight_ptr,
                        size_n: *n,
                        size_k: *k,
                    })
                }
            }
            Self::U4ZpNMajor {
                packed,
                scales,
                qzeros,
                n,
                k,
                group_size,
            } => {
                if marlin_geom_ok(*n, *k) && matches!(*group_size, 32 | 64 | 128) {
                    let b_q_weight_ptr =
                        Self::repack_with_staging(packed, *n, *k, 4, arena, stream, staging)?;
                    let perm_scales =
                        marlin_permute_scales_from_n_major(scales, *k, *n, *group_size);
                    let b_scales_ptr = staging.upload_slice(arena, &perm_scales, stream)?;
                    let perm_zeros =
                        marlin_permute_zero_points_from_n_major(qzeros, *k, *n, *group_size);
                    let b_zeros_ptr = staging.upload_slice(arena, &perm_zeros, stream)?;
                    Ok(LinearProj::MarlinW4A16Zp {
                        b_q_weight_ptr,
                        b_scales_ptr,
                        b_zeros_ptr,
                        size_n: *n,
                        size_k: *k,
                        group_blocks: (*group_size / 16) as i32,
                    })
                } else {
                    let f16_w =
                        dequant_u4_zp_n_major_to_f16(packed, scales, qzeros, *n, *k, *group_size);
                    let weight_ptr = staging.upload_slice(arena, &f16_w, stream)?;
                    Ok(LinearProj::DenseF16 {
                        weight_ptr,
                        size_n: *n,
                        size_k: *k,
                    })
                }
            }
            Self::U8B128NMajor {
                packed,
                scales,
                n,
                k,
                group_size,
                channelwise,
            } => {
                let gs_ok = *channelwise || matches!(*group_size, 32 | 64 | 128);
                let eff_gs = if *channelwise { *k } else { *group_size };
                if marlin_geom_ok(*n, *k) && gs_ok {
                    let b_q_weight_ptr =
                        Self::repack_with_staging(packed, *n, *k, 8, arena, stream, staging)?;
                    let perm_gs = if *channelwise { 0 } else { *group_size };
                    let perm_scales = marlin_permute_scales_from_n_major(scales, *k, *n, perm_gs);
                    let b_scales_ptr = staging.upload_slice(arena, &perm_scales, stream)?;
                    let group_blocks = if *channelwise {
                        -1
                    } else {
                        (*group_size / 16) as i32
                    };
                    Ok(LinearProj::MarlinW8A16 {
                        b_q_weight_ptr,
                        b_scales_ptr,
                        size_n: *n,
                        size_k: *k,
                        group_blocks,
                    })
                } else {
                    let f16_w = dequant_u8b128_n_major_to_f16(packed, scales, *n, *k, eff_gs);
                    let weight_ptr = staging.upload_slice(arena, &f16_w, stream)?;
                    Ok(LinearProj::DenseF16 {
                        weight_ptr,
                        size_n: *n,
                        size_k: *k,
                    })
                }
            }
            Self::DenseF16 { weight, n, k } => {
                let weight_ptr = staging.upload_slice(arena, weight, stream)?;
                Ok(LinearProj::DenseF16 {
                    weight_ptr,
                    size_n: *n,
                    size_k: *k,
                })
            }
        }
    }
}

#[cfg(feature = "cuda")]
pub(crate) enum UploadStaging<'a> {
    Single(&'a DeviceBuffer),
    Pipelined(&'a mut crate::cuda::PinnedUploadRing),
}

#[cfg(feature = "cuda")]
impl UploadStaging<'_> {
    pub(crate) fn upload_slice<T: Copy>(
        &mut self,
        arena: &mut DeviceArena,
        src: &[T],
        stream: &CudaStream,
    ) -> Result<u64> {
        match self {
            Self::Single(_) => arena.upload_slice(src, stream),
            Self::Pipelined(ring) => ring.upload_slice(arena, src, stream),
        }
    }
}

impl RawLinearHost {
    pub(super) fn size_check(&self) -> usize {
        self.dims().0
    }
}

pub(super) mod hgptq;

mod layers;
pub use layers::*;

mod moe;
pub use moe::*;
