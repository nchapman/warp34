use super::*;

#[cfg(feature = "cuda")]
#[path = "warmup_vision_moe.rs"]
mod warmup_vision_moe;

/// Pre-warms every kernel specialization on `device_id` and synchronizes the device.
///
/// Mandatory under `docs/contracts/execution-contract.md` and `docs/contracts/collectives.md`
/// before any `TP=2` collective barrier or `cudaStreamBeginCapture` to prevent CUDA 13
/// lazy-module-loading deadlocks.
///
/// # Safety Notes
/// Warmup launches use the local arena and dedicated fixtures below. Small shapes
/// reuse 64 KiB buffers; wider attention, GDN, sampler and MoE specializations allocate
/// separate storage. These owners remain live through the final `dev.synchronize()`.
/// Keep fixture dimensions and capacities in sync when adding a specialization.
#[cfg(feature = "cuda")]
fn warmup_norms(
    ex: &Warp34Exec,
    buf_a: u64,
    buf_b: u64,
    buf_c: u64,
    buf_d: u64,
    buf_ws: u64,
) -> Result<()> {
    for hs in [128i32, 2048, 3072, 4096, 5120, 6144, 10240] {
        for byte_off in [0u64, 4u64] {
            let out_had = if byte_off == 0 && hs <= 6144 {
                buf_d as *mut c_void
            } else {
                core::ptr::null_mut()
            };
            check_rc(
                // SAFETY: Warmup arena buffers are sized for this launch and remain live until `dev.synchronize()`.
                unsafe {
                    ffi::warp34_gemma_rms_norm_hadamard_f16(
                        ex,
                        (buf_a + byte_off) as *const c_void,
                        (buf_b + byte_off) as *const c_void,
                        (buf_c + byte_off) as *mut c_void,
                        out_had,
                        core::ptr::null(),
                        1,
                        hs,
                        1e-6,
                    )
                },
                "warmup warp34_gemma_rms_norm_hadamard_f16",
            )?;
            if hs <= 6144 {
                check_rc(
                    // SAFETY: Warmup arena buffers are sized for this launch and remain live until `dev.synchronize()`.
                    unsafe {
                        ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard_f16(
                            ex,
                            (buf_a + byte_off) as *const c_void,
                            (buf_b + byte_off) as *mut c_void,
                            (buf_c + byte_off) as *const c_void,
                            (buf_d + byte_off) as *mut c_void,
                            if byte_off == 0 {
                                buf_ws as *mut c_void
                            } else {
                                core::ptr::null_mut()
                            },
                            core::ptr::null_mut(),
                            core::ptr::null(),
                            1,
                            hs,
                            1e-6,
                            0,
                            0,
                        )
                    },
                    "warmup warp34_fused_add_gemma_rms_norm_tap_hadamard_f16",
                )?;
            }
            if byte_off == 0 && (hs & 511) == 0 && hs <= 12288 {
                check_rc(
                    // SAFETY: Warmup arena buffers are 16-byte aligned and sized for this launch.
                    unsafe {
                        ffi::warp34_gemma_rms_norm_hadamard512_f16(
                            ex,
                            buf_a as *const c_void,
                            buf_b as *const c_void,
                            buf_c as *mut c_void,
                            buf_ws as *mut c_void,
                            core::ptr::null(),
                            1,
                            hs,
                            1e-6,
                        )
                    },
                    "warmup warp34_gemma_rms_norm_hadamard512_f16",
                )?;
                if hs <= 6144 {
                    check_rc(
                        // SAFETY: Warmup arena buffers are 16-byte aligned and sized for this launch.
                        unsafe {
                            ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard512_f16(
                                ex,
                                buf_a as *const c_void,
                                buf_b as *mut c_void,
                                buf_c as *const c_void,
                                buf_d as *mut c_void,
                                buf_ws as *mut c_void,
                                core::ptr::null_mut(),
                                core::ptr::null(),
                                1,
                                hs,
                                1e-6,
                                0,
                                0,
                            )
                        },
                        "warmup warp34_fused_add_gemma_rms_norm_tap_hadamard512_f16",
                    )?;
                }
            }
            if byte_off == 0 && (hs & 1023) == 0 && hs <= 12288 {
                check_rc(
                    // SAFETY: Warmup arena buffers are 16-byte aligned and sized for this launch.
                    unsafe {
                        ffi::warp34_gemma_rms_norm_hadamard1024_f16(
                            ex,
                            buf_a as *const c_void,
                            buf_b as *const c_void,
                            buf_c as *mut c_void,
                            buf_ws as *mut c_void,
                            core::ptr::null(),
                            1,
                            hs,
                            1e-6,
                        )
                    },
                    "warmup warp34_gemma_rms_norm_hadamard1024_f16",
                )?;
                if hs <= 6144 {
                    check_rc(
                        // SAFETY: Warmup arena buffers are 16-byte aligned and sized for this launch.
                        unsafe {
                            ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard1024_f16(
                                ex,
                                buf_a as *const c_void,
                                buf_b as *mut c_void,
                                buf_c as *const c_void,
                                buf_d as *mut c_void,
                                buf_ws as *mut c_void,
                                core::ptr::null_mut(),
                                core::ptr::null(),
                                1,
                                hs,
                                1e-6,
                                0,
                                0,
                            )
                        },
                        "warmup warp34_fused_add_gemma_rms_norm_tap_hadamard1024_f16",
                    )?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
static WARMED_LLM_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "cuda")]
static WARMED_LLM_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[cfg(feature = "cuda")]
static WARMED_QWEN_IMAGE_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "cuda")]
static WARMED_QWEN_IMAGE_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(feature = "cuda")]
fn warmup_hadamard_and_bonsai_kernels(
    ex: &ffi::Warp34Exec,
    buf_a: u64,
    buf_b: u64,
    buf_c: u64,
) -> Result<()> {
    for block_size in [16, 64, 128, 512, 1024, 4096] {
        let k_warm = block_size.max(512);
        let padded_k_warm = block_size.max(1024);
        for had_fn in [
            ffi::warp34_block_hadamard_f16,
            ffi::warp34_block_hadamard_bf16,
        ] {
            check_rc(
                // SAFETY: warmup buffers `buf_a` and `buf_b` are live device allocations sized for this launch.
                unsafe {
                    had_fn(
                        ex,
                        buf_a as *const c_void,
                        buf_b as *mut c_void,
                        2,
                        k_warm,
                        padded_k_warm,
                        block_size,
                    )
                },
                "warmup warp34_block_hadamard",
            )?;
        }
        check_rc(
            // SAFETY: warmup buffer `buf_b` is a live device allocation sized for this launch.
            unsafe {
                ffi::warp34_block_hadamard_inplace_f16(
                    ex,
                    buf_b as *mut c_void,
                    2,
                    k_warm,
                    block_size,
                )
            },
            "warmup warp34_block_hadamard_inplace_f16",
        )?;
    }
    for block_size in [512, 1024, 4096] {
        check_rc(
            // SAFETY: warmup buffers `buf_a`, `buf_b`, and `buf_c` are live device allocations sized for this launch.
            unsafe {
                ffi::warp34_block_hadamard_signed_f16(
                    ex,
                    buf_a as *const c_void,
                    buf_c as *const i8,
                    buf_b as *mut c_void,
                    2,
                    block_size,
                    block_size,
                    block_size,
                )
            },
            "warmup warp34_block_hadamard_signed_f16",
        )?;
    }
    for (m, n, k) in [
        (1i32, 32, 128),
        (1, 32, 1024),
        (1, 8, 6144),
        (2, 32, 128),
        (2, 16, 1024),
        (2, 8, 4096),
    ] {
        check_rc(
            // SAFETY: warmup buffers `buf_a`, `buf_b`, and `buf_c` are live device allocations sized for this launch.
            unsafe {
                ffi::warp34_gemm_5trit_f16(
                    ex,
                    buf_a as *const c_void,
                    buf_c as *const u32,
                    buf_b as *mut c_void,
                    m,
                    n,
                    k,
                )
            },
            "warmup warp34_gemm_5trit_f16",
        )?;
    }
    check_rc(
        // SAFETY: warmup buffers `buf_b` and `buf_c` are live device allocations sized for this launch.
        unsafe {
            ffi::warp34_dequant_5trit_to_f16(
                ex,
                buf_c as *const u32,
                buf_b as *mut c_void,
                0,
                32,
                128,
            )
        },
        "warmup warp34_dequant_5trit_to_f16",
    )?;
    check_rc(
        // SAFETY: warmup buffers `buf_a`, `buf_b`, and `buf_c` are live 64 KiB device allocations
        // (64*128/4 = 2 KiB marlin weights, 64*2 = 128 B scales, 8*1*56*4 = 1792 B 5-trit).
        unsafe {
            ffi::warp34_repack_5trit_to_marlin_u2(
                ex,
                buf_c as *const u32,
                buf_b as *mut u32,
                buf_a as *mut u16,
                64,
                128,
            )
        },
        "warmup warp34_repack_5trit_to_marlin_u2",
    )?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn warmup_mhc_kernels(
    ex: &Warp34Exec,
    buf_a: u64,
    buf_b: u64,
    buf_c: u64,
    buf_d: u64,
    buf_ws: u64,
    streams: i32,
) -> Result<()> {
    let mhc_bias = buf_c;
    let mhc_post = buf_c + 1024;
    let mhc_mix = buf_c + 2048;
    for fixed_identity in [0i32, 1i32] {
        for num_tokens in [1i32, 9i32] {
            check_rc(
                // SAFETY: Warmup arena buffers are aligned and disjoint across bias/post/mix.
                unsafe {
                    ffi::warp34_mhc_route_and_pre_f16(
                        ex,
                        buf_b as *const c_void,
                        buf_ws as *const f32,
                        mhc_bias as *const f32,
                        buf_d as *mut c_void,
                        mhc_post as *mut f32,
                        mhc_mix as *mut f32,
                        core::ptr::null(),
                        num_tokens,
                        streams,
                        64,
                        2,
                        fixed_identity,
                        1.0,
                    )
                },
                "warmup warp34_mhc_route_and_pre_f16",
            )?;
        }
    }
    for hs in [64i32, 60i32] {
        check_rc(
            // SAFETY: Warmup arena buffers are aligned and sized for both vec8 and scalar merge.
            unsafe {
                ffi::warp34_mhc_merge_f16(
                    ex,
                    buf_b as *mut c_void,
                    buf_d as *const c_void,
                    mhc_post as *const f32,
                    mhc_mix as *const f32,
                    buf_a as *mut c_void,
                    core::ptr::null(),
                    1,
                    streams,
                    hs,
                )
            },
            "warmup warp34_mhc_merge_f16",
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn warm_paged_attention_hd128(
    dev: &CudaDevice,
    ex: &Warp34Exec,
    ex_split: &Warp34Exec,
    base_layout: Warp34KvLayerLayout,
    tq4_buf: u64,
    attn_batch: &Warp34AttentionBatch,
    attn_batch_split: &Warp34AttentionBatch,
    buf_c: u64,
    buf_d: u64,
) -> Result<()> {
    let layout_128 = Warp34KvLayerLayout {
        head_dim: 128,
        k_token_stride_bytes: 256,
        v_token_stride_bytes: 256,
        k_head_stride_bytes: 16 * 256,
        v_head_stride_bytes: 16 * 256,
        k_page_stride_bytes: 16 * 256,
        v_page_stride_bytes: 16 * 256,
        ..base_layout
    };
    let layout_128_tq4 = Warp34KvLayerLayout {
        k_base: tq4_buf,
        v_base: tq4_buf,
        k_token_stride_bytes: 66,
        v_token_stride_bytes: 66,
        k_head_stride_bytes: 16 * 66,
        v_head_stride_bytes: 16 * 66,
        k_page_stride_bytes: 16 * 66,
        v_page_stride_bytes: 16 * 66,
        k_format: ffi::WARP34_KV_FORMAT_TQ4,
        v_format: ffi::WARP34_KV_FORMAT_TQ4,
        k_transform: ffi::WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
        v_transform: ffi::WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
        ..layout_128
    };
    check_rc(
        // SAFETY: Warmup arena and fixture buffers are sized for this launch and remain live until `dev.synchronize()`.
        unsafe {
            ffi::warp34_kv_cache_write(
                ex,
                &layout_128_tq4,
                attn_batch,
                buf_c as *const c_void,
                buf_c as *const c_void,
            )
        },
        "warmup warp34_kv_cache_write hd128 tq4",
    )?;
    for l128 in [&layout_128, &layout_128_tq4] {
        check_rc(
            // SAFETY: Warmup arena and fixture buffers are sized for this launch and remain live until `dev.synchronize()`.
            unsafe {
                ffi::warp34_paged_attention_f16(
                    ex,
                    l128,
                    attn_batch,
                    buf_c as *const c_void,
                    buf_d as *mut c_void,
                    8,
                )
            },
            "warmup warp34_paged_attention_f16 hd128 gqa_mma",
        )?;
        check_rc(
            // SAFETY: Warmup arena and fixture buffers are sized for this launch and remain live until `dev.synchronize()`.
            unsafe {
                ffi::warp34_paged_attention_f16(
                    ex_split,
                    l128,
                    attn_batch_split,
                    buf_c as *const c_void,
                    buf_d as *mut c_void,
                    8,
                )
            },
            "warmup warp34_paged_attention_f16 hd128 split_kv",
        )?;
    }
    for use_64q in [1i32, 2] {
        check_rc(
            // SAFETY: Warmup arena and fixture buffers are sized for this launch and remain live until `dev.synchronize()`.
            unsafe {
                ffi::warp34_paged_attention_f16_force_kernel_for_test(
                    ex,
                    &layout_128_tq4,
                    attn_batch,
                    buf_c as *const c_void,
                    buf_d as *mut c_void,
                    8,
                    use_64q,
                )
            },
            "warmup warp34_paged_attention_prefill_mma_f16 hd128",
        )?;
    }
    if dev.props()?.supports_fp8_kv() {
        let layout_128_fp8 = Warp34KvLayerLayout {
            k_token_stride_bytes: 132,
            v_token_stride_bytes: 132,
            k_head_stride_bytes: 16 * 132,
            v_head_stride_bytes: 16 * 132,
            k_page_stride_bytes: 16 * 132,
            v_page_stride_bytes: 16 * 132,
            k_format: ffi::WARP34_KV_FORMAT_FP8_E4M3,
            v_format: ffi::WARP34_KV_FORMAT_FP8_E4M3,
            k_transform: ffi::WARP34_KV_TRANSFORM_IDENTITY,
            v_transform: ffi::WARP34_KV_TRANSFORM_IDENTITY,
            ..layout_128
        };
        check_rc(
            // SAFETY: Warmup arena and fixture buffers are sized for this launch and remain live until `dev.synchronize()`.
            unsafe {
                ffi::warp34_kv_cache_write(
                    ex,
                    &layout_128_fp8,
                    attn_batch,
                    buf_c as *const c_void,
                    buf_c as *const c_void,
                )
            },
            "warmup warp34_kv_cache_write hd128 fp8_e4m3",
        )?;
        check_rc(
            // SAFETY: Warmup arena and fixture buffers are sized for this launch and remain live until `dev.synchronize()`.
            unsafe {
                ffi::warp34_paged_attention_f16(
                    ex,
                    &layout_128_fp8,
                    attn_batch,
                    buf_c as *const c_void,
                    buf_d as *mut c_void,
                    8,
                )
            },
            "warmup warp34_paged_attention_f16 hd128 fp8_e4m3",
        )?;
    }
    Ok(())
}

pub fn prepare_execution_plan(device_id: i32) -> Result<()> {
    let dev = CudaDevice::set_current(device_id)?;
    let dev_props = dev.props()?;
    dev_props.validate_supported()?;
    let bit = u32::try_from(device_id)
        .ok()
        .filter(|&d| d < 64)
        .map_or(0, |d| 1u64 << d);
    if bit != 0 && (WARMED_LLM_BITS.load(std::sync::atomic::Ordering::Acquire) & bit) != 0 {
        return dev.synchronize();
    }
    let _guard = WARMED_LLM_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let dev = CudaDevice::set_current(device_id)?;
    if bit != 0 && (WARMED_LLM_BITS.load(std::sync::atomic::Ordering::Acquire) & bit) != 0 {
        return dev.synchronize();
    }
    let marlin_ws_ints = dev_props.marlin_workspace_ints() as i64;
    let stream = CudaStream::new(device_id)?;
    let cublas = CublasHandle::new(&stream)?;
    let mut arena = DeviceArena::new(device_id, 16 * 1024 * 1024)?;
    let ex = stream.exec(arena.buf.addr(), arena.capacity());

    macro_rules! warmup_ffi {
        ($call:expr, $label:expr) => {{
            // SAFETY: Warmup arena and fixture buffers are sized for this launch and remain live until `dev.synchronize()`.
            check_rc(unsafe { $call }, $label)
        }};
    }

    let buf_a = arena.alloc_aligned(64 * 1024)?;
    let buf_b = arena.alloc_aligned(64 * 1024)?;
    let buf_c = arena.alloc_aligned(64 * 1024)?;
    let buf_d = arena.alloc_aligned(64 * 1024)?;
    let buf_ws = arena.alloc_aligned((64 * 1024).max(dev_props.marlin_workspace_bytes()))?;

    // HGPTQ input transforms are independent of GEMM and must be resident before
    // any rank enters graph capture or a collective warmup barrier.
    warmup_hadamard_and_bonsai_kernels(&ex, buf_a, buf_b, buf_c)?;

    warmup_ffi!(
        ffi::warp34_linear_epilogue_f16(
            &ex,
            buf_a as *const c_void,
            buf_c as *const c_void,
            buf_b as *mut c_void,
            2,
            64,
            128,
        ),
        "warmup warp34_linear_epilogue_f16"
    )?;

    warmup_ffi!(
        ffi::warp34_midloop_damped_euler_f16(
            &ex,
            buf_c as *mut c_void,
            buf_a as *const c_void,
            buf_b as *const c_void,
            128,
            0.5,
        ),
        "warmup warp34_midloop_damped_euler_f16"
    )?;

    // 1. Norms, RoPE, activations
    warmup_ffi!(
        ffi::warp34_embed_lookup_f16(
            &ex,
            buf_a as *const i32,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            core::ptr::null(),
            1,
            128,
            256,
        ),
        "warmup warp34_embed_lookup_f16"
    )?;
    warmup_norms(&ex, buf_a, buf_b, buf_c, buf_d, buf_ws)?;
    warmup_ffi!(
        ffi::warp34_rms_norm_gated_silu_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            core::ptr::null(),
            1,
            2,
            128,
            1e-6,
        ),
        "warmup warp34_rms_norm_gated_silu_f16"
    )?;
    for gated_fn in [
        ffi::warp34_rms_norm_gated_silu_strided_f16,
        ffi::warp34_rms_norm_gated_sigmoid_strided_f16,
        ffi::warp34_rms_norm_gated_silu_strided_hadamard_f16,
        ffi::warp34_rms_norm_gated_sigmoid_strided_hadamard_f16,
    ] {
        warmup_ffi!(
            gated_fn(
                &ex,
                buf_a as *const c_void,
                buf_b as *const c_void,
                buf_c as *const c_void,
                buf_d as *mut c_void,
                core::ptr::null(),
                1,
                2,
                128,
                256,
                1e-6,
            ),
            "warmup warp34_rms_norm_gated_strided_f16"
        )?;
    }
    warmup_ffi!(
        ffi::warp34_fused_qk_rmsnorm_rope_gate_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            buf_c as *const c_void,
            buf_ws as *const i32,
            core::ptr::null(),
            buf_d as *mut c_void,
            buf_d as *mut c_void,
            buf_d as *mut c_void,
            1,
            1,
            2,
            1,
            256,
            64,
            11,
            11,
            10,
            10_000_000.0,
            1e-6,
        ),
        "warmup warp34_fused_qk_rmsnorm_rope_gate_f16"
    )?;
    for d_warm in [128i32, 132] {
        warmup_ffi!(
            ffi::warp34_silu_and_mul_f16(
                &ex,
                buf_a as *const c_void,
                buf_c as *mut c_void,
                core::ptr::null(),
                1,
                d_warm,
            ),
            "warmup warp34_silu_and_mul_f16"
        )?;
    }
    warmup_ffi!(
        ffi::warp34_silu_and_mul_hadamard_f16(
            &ex,
            buf_a as *const c_void,
            buf_c as *mut c_void,
            core::ptr::null(),
            1,
            128,
        ),
        "warmup warp34_silu_and_mul_hadamard_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_silu_and_mul_hadamard512_f16(
            &ex,
            buf_a as *const c_void,
            buf_c as *mut c_void,
            core::ptr::null(),
            1,
            512,
        ),
        "warmup warp34_silu_and_mul_hadamard512_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_silu_and_mul_hadamard1024_f16(
            &ex,
            buf_a as *const c_void,
            buf_c as *mut c_void,
            core::ptr::null(),
            1,
            1024,
        ),
        "warmup warp34_silu_and_mul_hadamard1024_f16"
    )?;
    type GateFn = unsafe extern "C" fn(
        *const ffi::Warp34Exec,
        *const c_void,
        *const c_void,
        *mut c_void,
        *const u8,
        i32,
        i32,
    ) -> i32;
    for (gate_fn, gate_dim, label) in [
        (
            ffi::warp34_apply_attn_output_gate_f16 as GateFn,
            512,
            "warmup warp34_apply_attn_output_gate_f16",
        ),
        (
            ffi::warp34_apply_attn_output_gate_hadamard_f16 as GateFn,
            512,
            "warmup warp34_apply_attn_output_gate_hadamard_f16",
        ),
        (
            ffi::warp34_apply_attn_output_gate_hadamard512_f16 as GateFn,
            512,
            "warmup warp34_apply_attn_output_gate_hadamard512_f16",
        ),
        (
            ffi::warp34_apply_attn_output_gate_hadamard1024_f16 as GateFn,
            1024,
            "warmup warp34_apply_attn_output_gate_hadamard1024_f16",
        ),
    ] {
        warmup_ffi!(
            gate_fn(
                &ex,
                buf_a as *const c_void,
                buf_b as *const c_void,
                buf_c as *mut c_void,
                core::ptr::null(),
                1,
                gate_dim,
            ),
            label
        )?;
    }

    // 2. Marlin repack & GEMM + cuBLAS GEMM
    warmup_ffi!(
        ffi::warp34_marlin_warmup_specializations(),
        "warmup warp34_marlin_warmup_specializations"
    )?;
    warmup_ffi!(
        ffi::warp34_marlin_repack_int2(&ex, buf_a as *const u32, buf_b as *mut u32, 128, 64),
        "warmup warp34_marlin_repack_int2"
    )?;
    warmup_ffi!(
        ffi::warp34_marlin_repack_int4(&ex, buf_a as *const u32, buf_b as *mut u32, 128, 64),
        "warmup warp34_marlin_repack_int4"
    )?;
    warmup_ffi!(
        ffi::warp34_marlin_repack_int8(&ex, buf_a as *const u32, buf_b as *mut u32, 128, 64),
        "warmup warp34_marlin_repack_int8"
    )?;
    warmup_ffi!(
        ffi::warp34_marlin_quantize_f16_u4b8(
            &ex,
            buf_a as *const c_void,
            buf_b as *mut u32,
            buf_c as *mut c_void,
            128,
            64,
            64,
        ),
        "warmup warp34_marlin_quantize_f16_u4b8"
    )?;
    for m_warm in [1i64, 16, 40, 64] {
        type MarlinGemmFn = unsafe extern "C" fn(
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
        for group_blocks in [8i32, 4, 2, -1] {
            for (gemm_fn, label) in [
                (
                    ffi::warp34_marlin_gemm_f16u2 as MarlinGemmFn,
                    "warmup warp34_marlin_gemm_f16u2",
                ),
                (
                    ffi::warp34_marlin_gemm_f16u2_sym as MarlinGemmFn,
                    "warmup warp34_marlin_gemm_f16u2_sym",
                ),
                (
                    ffi::warp34_marlin_gemm_f16u4 as MarlinGemmFn,
                    "warmup warp34_marlin_gemm_f16u4",
                ),
                (
                    ffi::warp34_marlin_gemm_bf16u4 as MarlinGemmFn,
                    "warmup warp34_marlin_gemm_bf16u4",
                ),
                (
                    ffi::warp34_marlin_gemm_bf16u8 as MarlinGemmFn,
                    "warmup warp34_marlin_gemm_bf16u8",
                ),
                (
                    ffi::warp34_marlin_gemm_f16u8 as MarlinGemmFn,
                    "warmup warp34_marlin_gemm_f16u8",
                ),
            ] {
                warmup_ffi!(
                    gemm_fn(
                        &ex,
                        buf_a as *const c_void,
                        buf_b as *const c_void,
                        buf_c as *const c_void,
                        buf_d as *mut c_void,
                        buf_ws as *mut i32,
                        m_warm,
                        64,
                        128,
                        marlin_ws_ints,
                        group_blocks,
                    ),
                    label
                )?;
            }
            if group_blocks == -1 {
                continue;
            }
            warmup_ffi!(
                ffi::warp34_marlin_gemm_f16u4_zp(
                    &ex,
                    buf_a as *const c_void,
                    buf_b as *const c_void,
                    buf_c as *const c_void,
                    buf_c as *const c_void,
                    buf_d as *mut c_void,
                    buf_ws as *mut i32,
                    m_warm,
                    64,
                    128,
                    marlin_ws_ints,
                    group_blocks,
                ),
                "warmup warp34_marlin_gemm_f16u4_zp"
            )?;
        }
    }
    {
        let (rem_ws, rem_cap) = arena.remaining_workspace();
        let s8_ex = stream.exec(rem_ws, rem_cap);
        warmup_ffi!(
            ffi::warp34_per_token_quant_i8(
                &s8_ex,
                buf_a as *const c_void,
                buf_b as *mut c_void,
                buf_c as *mut f32,
                16,
                128,
            ),
            "warmup warp34_per_token_quant_i8"
        )?;
        for m_warm in [16i64, 40, 64] {
            for group_blocks in [8i32, 4, 2, -1] {
                warmup_ffi!(
                    ffi::warp34_marlin_gemm_s8u4_shared(
                        &s8_ex,
                        buf_a as *const c_void,
                        buf_b as *const c_void,
                        buf_c as *const c_void,
                        buf_d as *mut c_void,
                        buf_ws as *mut i32,
                        m_warm,
                        64,
                        128,
                        marlin_ws_ints,
                        group_blocks,
                    ),
                    "warmup warp34_marlin_gemm_s8u4_shared"
                )?;
            }
        }
    }
    cublas.gemm_f16(buf_a, buf_b, buf_c, 1, 64, 128)?;
    // Mandatory lazy-module warmup before TP workers/capture.
    cublas.gemm_f16_bias(buf_a, buf_b, buf_d, buf_c, 1, 64, 128)?;
    cublas.gemm_bf16(buf_a, buf_b, buf_c, 1, 64, 128)?;
    for m_warm in [1i32, 4, 20] {
        warmup_ffi!(
            ffi::warp34_small_n_gemm_f16(
                &ex,
                buf_a as *const c_void,
                buf_b as *const c_void,
                buf_c as *mut c_void,
                m_warm,
                64,
                128,
            ),
            "warmup warp34_small_n_gemm_f16"
        )?;
        warmup_ffi!(
            ffi::warp34_small_n_gemm_dual_f16(
                &ex,
                buf_a as *const c_void,
                buf_b as *const c_void,
                buf_c as *mut c_void,
                64,
                buf_b as *const c_void,
                buf_d as *mut c_void,
                1,
                m_warm,
                128,
            ),
            "warmup warp34_small_n_gemm_dual_f16"
        )?;
    }
    warmup_ffi!(
        ffi::warp34_small_n_gemm_dual_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            128,
            buf_b as *const c_void,
            buf_d as *mut c_void,
            128,
            8,
            128,
        ),
        "warmup warp34_small_n_gemm_dual_f16 (8x4)"
    )?;
    for streams in [2i32, 4i32] {
        warmup_ffi!(
            ffi::warp34_hc_init_streams_f16(
                &ex,
                buf_a as *const c_void,
                buf_b as *mut c_void,
                core::ptr::null(),
                1,
                streams,
                64,
            ),
            "warmup warp34_hc_init_streams_f16"
        )?;
        warmup_mhc_kernels(&ex, buf_a, buf_b, buf_c, buf_d, buf_ws, streams)?;
    }
    for hs in [128i32, 3072, 5120, 6144] {
        // SAFETY: Pure query returning constant signal struct byte size.
        let sig_bytes = unsafe { ffi::warp34_tp2_signal_bytes() };
        let sig_u32_len = (sig_bytes as usize).div_ceil(4);
        let mut fake_sig = vec![0u32; sig_u32_len.max(1216)];
        fake_sig[1] = 1; // pre-satisfy start[0][1] == epoch(1) for single-GPU warmup
        fake_sig[2] = 1;
        fake_sig[3] = 1;
        let sig_dev = arena.upload_slice(&fake_sig, &stream)?;
        warmup_ffi!(
            ffi::warp34_tp2_all_reduce_residual_gemma_rms_norm_hadamard_f16(
                &ex,
                buf_a as *const c_void,
                core::ptr::null_mut(),
                buf_b as *mut c_void,
                buf_c as *const c_void,
                buf_d as *mut c_void,
                buf_d as *mut c_void,
                core::ptr::null_mut(),
                buf_ws as *mut c_void,
                buf_ws as *mut c_void,
                sig_dev as *mut c_void,
                sig_dev as *mut c_void,
                0,
                1,
                hs,
                1e-6,
                0,
                0,
            ),
            "warmup warp34_tp2_all_reduce_residual_gemma_rms_norm_hadamard_f16"
        )?;
        let mut fake_sig4 = vec![0u32; sig_u32_len.max(1216)];
        fake_sig4[1] = 1;
        fake_sig4[2] = 1;
        fake_sig4[3] = 1;
        let sig4_dev = arena.upload_slice(&fake_sig4, &stream)?;
        warmup_ffi!(
            ffi::warp34_tp4_all_reduce_residual_gemma_rms_norm_hadamard_f16(
                &ex,
                buf_a as *const c_void,
                core::ptr::null_mut(),
                buf_b as *mut c_void,
                buf_c as *const c_void,
                buf_d as *mut c_void,
                buf_d as *mut c_void,
                core::ptr::null_mut(),
                buf_ws as *mut c_void,
                buf_ws as *mut c_void,
                buf_ws as *mut c_void,
                buf_ws as *mut c_void,
                sig4_dev as *mut c_void,
                sig4_dev as *mut c_void,
                sig4_dev as *mut c_void,
                sig4_dev as *mut c_void,
                0,
                1,
                hs,
                1e-6,
                0,
                0,
            ),
            "warmup warp34_tp4_all_reduce_residual_gemma_rms_norm_hadamard_f16"
        )?;
    }

    // 3. KV write & Paged Attention
    let q_start = arena.upload_slice(&[0i32, 1], &stream)?;
    let ctx_lens = arena.upload_slice(&[0i32], &stream)?;
    let seq_lens = arena.upload_slice(&[1i32], &stream)?;
    let blk_tbl = arena.upload_slice(&[0i32], &stream)?;
    let slot_map = arena.upload_slice(&[0i32], &stream)?;
    let layout = Warp34KvLayerLayout {
        k_base: buf_a,
        v_base: buf_b,
        k_page_stride_bytes: 16 * 256 * 2,
        k_head_stride_bytes: 16 * 256 * 2,
        k_token_stride_bytes: 256 * 2,
        v_page_stride_bytes: 16 * 256 * 2,
        v_head_stride_bytes: 16 * 256 * 2,
        v_token_stride_bytes: 256 * 2,
        namespace_id: ffi::WARP34_KV_NAMESPACE_TARGET_FULL_ATTN,
        layer_id: 0,
        local_kv_heads: 1,
        head_dim: 256,
        block_size: 16,
        k_format: ffi::WARP34_KV_FORMAT_FP16,
        v_format: ffi::WARP34_KV_FORMAT_FP16,
        k_transform: ffi::WARP34_KV_TRANSFORM_IDENTITY,
        v_transform: ffi::WARP34_KV_TRANSFORM_IDENTITY,
        reserved: 0,
    };
    let attn_batch = Warp34AttentionBatch {
        query_start_loc: q_start as *const i32,
        context_lens_before: ctx_lens as *const i32,
        seq_lens_after: seq_lens as *const i32,
        block_tables: blk_tbl as *const i32,
        write_slot_mapping: slot_map as *const i32,
        valid_token_mask: core::ptr::null(),
        valid_req_mask: core::ptr::null(),
        num_reqs: 1,
        total_tokens: 1,
        max_blocks_per_req: 1,
        max_q_len: 1,
        max_seq_len: 1,
        mask_mode: ffi::WARP34_ATTN_MASK_CAUSAL,
        sliding_window: 0,
        sm_scale: 0.0625,
        reserved: 0,
    };
    warmup_ffi!(
        ffi::warp34_kv_cache_write(
            &ex,
            &layout,
            &attn_batch,
            buf_c as *const c_void,
            buf_c as *const c_void,
        ),
        "warmup warp34_kv_cache_write"
    )?;
    warmup_ffi!(
        ffi::warp34_paged_attention_f16(
            &ex,
            &layout,
            &attn_batch,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            2,
        ),
        "warmup warp34_paged_attention_f16"
    )?;
    // Exercise the eligible paged FA2 branch on this selected device before capture.
    // Dedicated zeroed inputs and LSE must not alias the generic arena workspace.
    let fa_q = arena.upload_slice(&vec![0u16; 17 * 2 * 256], &stream)?;
    let fa_k = arena.upload_slice(&vec![0u16; 32 * 256], &stream)?;
    let fa_v = arena.upload_slice(&vec![0u16; 32 * 256], &stream)?;
    let fa_o = arena.alloc_aligned(17 * 2 * 256 * 2)?;
    let fa_ws = arena.alloc_aligned(17 * 2 * 4)?;
    let fa_start = arena.upload_slice(&[0i32, 17], &stream)?;
    let fa_seq = arena.upload_slice(&[17i32], &stream)?;
    let fa_pages = arena.upload_slice(&[1i32, 0], &stream)?;
    let fa_layout = Warp34KvLayerLayout {
        k_base: fa_k,
        v_base: fa_v,
        ..layout
    };
    let fa_batch = Warp34AttentionBatch {
        query_start_loc: fa_start as *const i32,
        seq_lens_after: fa_seq as *const i32,
        block_tables: fa_pages as *const i32,
        total_tokens: 17,
        max_q_len: 17,
        max_seq_len: 17,
        max_blocks_per_req: 2,
        ..attn_batch
    };
    warmup_ffi!(
        ffi::warp34_paged_attention_f16(
            &stream.exec(fa_ws, 17 * 2 * 4),
            &fa_layout,
            &fa_batch,
            fa_q as *const c_void,
            fa_o as *mut c_void,
            2,
        ),
        "warmup warp34_paged_attention_f16 FA2"
    )?;

    // Warm 64-query-row TQ4 FlashAttention-2 prefill specialization before TP capture.
    let fa64_q = arena.upload_slice(&vec![0u16; 64 * 8 * 256], &stream)?;
    let fa64_k = arena.upload_slice(&vec![0u8; 4 * 4 * 16 * 132], &stream)?;
    let fa64_v = arena.upload_slice(&vec![0u8; 4 * 4 * 16 * 132], &stream)?;
    let fa64_o = arena.alloc_aligned(64 * 8 * 256 * 2)?;
    let fa64_start = arena.upload_slice(&[0i32, 64], &stream)?;
    let fa64_seq = arena.upload_slice(&[64i32], &stream)?;
    let fa64_pages = arena.upload_slice(&[0i32, 1, 2, 3], &stream)?;
    let fa64_layout = Warp34KvLayerLayout {
        k_base: fa64_k,
        v_base: fa64_v,
        k_token_stride_bytes: 132,
        v_token_stride_bytes: 132,
        k_head_stride_bytes: 16 * 132,
        v_head_stride_bytes: 16 * 132,
        k_page_stride_bytes: 4 * 16 * 132,
        v_page_stride_bytes: 4 * 16 * 132,
        local_kv_heads: 4,
        k_format: ffi::WARP34_KV_FORMAT_TQ4,
        v_format: ffi::WARP34_KV_FORMAT_TQ4,
        k_transform: ffi::WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
        v_transform: ffi::WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
        ..layout
    };
    let fa64_batch = Warp34AttentionBatch {
        query_start_loc: fa64_start as *const i32,
        seq_lens_after: fa64_seq as *const i32,
        block_tables: fa64_pages as *const i32,
        total_tokens: 64,
        max_q_len: 64,
        max_seq_len: 64,
        max_blocks_per_req: 4,
        ..attn_batch
    };
    for variant in [1, 2] {
        warmup_ffi!(
            ffi::warp34_paged_attention_f16_force_kernel_for_test(
                &ex,
                &fa64_layout,
                &fa64_batch,
                fa64_q as *const c_void,
                fa64_o as *mut c_void,
                8,
                variant,
            ),
            "warmup warp34_paged_attention_prefill_mma_f16"
        )?;
    }

    // Warm GQA mma.sync + Split-KV reduction specialization (head_dim = 256)
    let layout_256 = Warp34KvLayerLayout {
        head_dim: 256,
        k_token_stride_bytes: 512,
        v_token_stride_bytes: 512,
        k_head_stride_bytes: 16 * 512,
        v_head_stride_bytes: 16 * 512,
        k_page_stride_bytes: 16 * 512,
        v_page_stride_bytes: 16 * 512,
        ..layout
    };
    let blk_tbl_128 = arena.upload_slice(&[0i32; 128], &stream)?;
    let seq_lens_2048 = arena.upload_slice(&[2048i32], &stream)?;
    let q_start_2 = arena.upload_slice(&[0i32, 2], &stream)?;
    let slot_map_2 = arena.upload_slice(&[0i32, 1], &stream)?;
    let mut attn_batch_m2 = attn_batch;
    attn_batch_m2.query_start_loc = q_start_2 as *const i32;
    attn_batch_m2.write_slot_mapping = slot_map_2 as *const i32;
    attn_batch_m2.total_tokens = 2;
    attn_batch_m2.max_q_len = 2;
    attn_batch_m2.seq_lens_after = seq_lens_2048 as *const i32;
    attn_batch_m2.block_tables = blk_tbl_128 as *const i32;
    attn_batch_m2.max_blocks_per_req = 128;
    attn_batch_m2.max_seq_len = 2048;
    let mut attn_batch_split = attn_batch;
    attn_batch_split.block_tables = blk_tbl_128 as *const i32;
    attn_batch_split.seq_lens_after = seq_lens_2048 as *const i32;
    attn_batch_split.max_blocks_per_req = 128;
    attn_batch_split.max_seq_len = 2048;
    let split_ws = arena.alloc_aligned(512 * 1024)?;
    let ex_split = stream.exec(split_ws, 512 * 1024);
    for q_heads in [4i32, 6, 8] {
        warmup_ffi!(
            ffi::warp34_paged_attention_f16(
                &ex,
                &layout_256,
                &attn_batch,
                buf_c as *const c_void,
                buf_d as *mut c_void,
                q_heads,
            ),
            "warmup warp34_paged_attention_f16 gqa_vec_m1"
        )?;
        warmup_ffi!(
            ffi::warp34_paged_attention_f16(
                &ex_split,
                &layout_256,
                &attn_batch_m2,
                buf_c as *const c_void,
                buf_d as *mut c_void,
                q_heads,
            ),
            "warmup warp34_paged_attention_f16 gqa_mma_split_kv"
        )?;
        warmup_ffi!(
            ffi::warp34_paged_attention_f16(
                &ex_split,
                &layout_256,
                &attn_batch_split,
                buf_c as *const c_void,
                buf_d as *mut c_void,
                q_heads,
            ),
            "warmup warp34_paged_attention_f16 split_kv"
        )?;
    }
    let tq4_buf = arena.upload_slice(&vec![0u8; 16 * 132], &stream)?;
    let layout_256_tq4 = Warp34KvLayerLayout {
        k_base: tq4_buf,
        v_base: tq4_buf,
        k_token_stride_bytes: 132,
        v_token_stride_bytes: 132,
        k_head_stride_bytes: 16 * 132,
        v_head_stride_bytes: 16 * 132,
        k_page_stride_bytes: 16 * 132,
        v_page_stride_bytes: 16 * 132,
        k_format: ffi::WARP34_KV_FORMAT_TQ4,
        v_format: ffi::WARP34_KV_FORMAT_TQ4,
        k_transform: ffi::WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
        v_transform: ffi::WARP34_KV_TRANSFORM_RADEMACHER_WHT256,
        ..layout_256
    };
    for q_heads in [4i32, 6, 8] {
        warmup_ffi!(
            ffi::warp34_paged_attention_f16(
                &ex,
                &layout_256_tq4,
                &attn_batch,
                buf_c as *const c_void,
                buf_d as *mut c_void,
                q_heads,
            ),
            "warmup warp34_paged_attention_f16 tq4 gqa_vec_m1"
        )?;
        warmup_ffi!(
            ffi::warp34_paged_attention_f16(
                &ex_split,
                &layout_256_tq4,
                &attn_batch_m2,
                buf_c as *const c_void,
                buf_d as *mut c_void,
                q_heads,
            ),
            "warmup warp34_paged_attention_f16 tq4 gqa_mma_split_kv"
        )?;
    }

    if dev.props()?.supports_fp8_kv() {
        let layout_256_fp8 = Warp34KvLayerLayout {
            k_token_stride_bytes: 264,
            v_token_stride_bytes: 264,
            k_head_stride_bytes: 16 * 264,
            v_head_stride_bytes: 16 * 264,
            k_page_stride_bytes: 16 * 264,
            v_page_stride_bytes: 16 * 264,
            k_format: ffi::WARP34_KV_FORMAT_FP8_E4M3,
            v_format: ffi::WARP34_KV_FORMAT_FP8_E4M3,
            k_transform: ffi::WARP34_KV_TRANSFORM_IDENTITY,
            v_transform: ffi::WARP34_KV_TRANSFORM_IDENTITY,
            ..layout_256
        };
        warmup_ffi!(
            ffi::warp34_kv_cache_write(
                &ex,
                &layout_256_fp8,
                &attn_batch,
                buf_c as *const c_void,
                buf_c as *const c_void,
            ),
            "warmup warp34_kv_cache_write fp8_e4m3"
        )?;
        warmup_ffi!(
            ffi::warp34_paged_attention_f16(
                &ex,
                &layout_256_fp8,
                &attn_batch,
                buf_c as *const c_void,
                buf_d as *mut c_void,
                4,
            ),
            "warmup warp34_paged_attention_f16 fp8_e4m3"
        )?;
    }

    warm_paged_attention_hd128(
        &dev,
        &ex,
        &ex_split,
        layout,
        tq4_buf,
        &attn_batch,
        &attn_batch_split,
        buf_c,
        buf_d,
    )?;

    let bf16_layout_128 = Warp34KvLayerLayout {
        namespace_id: ffi::WARP34_KV_NAMESPACE_DFLASH_DRAFT_CTX,
        head_dim: 128,
        k_token_stride_bytes: 256,
        v_token_stride_bytes: 256,
        k_head_stride_bytes: 16 * 256,
        v_head_stride_bytes: 16 * 256,
        k_page_stride_bytes: 16 * 256,
        v_page_stride_bytes: 16 * 256,
        k_format: ffi::WARP34_KV_FORMAT_BF16,
        v_format: ffi::WARP34_KV_FORMAT_BF16,
        ..layout
    };
    let bf16_layout = Warp34KvLayerLayout {
        namespace_id: ffi::WARP34_KV_NAMESPACE_DFLASH_DRAFT_CTX,
        k_format: ffi::WARP34_KV_FORMAT_BF16,
        v_format: ffi::WARP34_KV_FORMAT_BF16,
        ..layout
    };
    warmup_ffi!(
        ffi::warp34_kv_cache_write_bf16(
            &ex,
            &bf16_layout_128,
            &attn_batch,
            buf_c as *const c_void,
            buf_c as *const c_void,
        ),
        "warmup warp34_kv_cache_write_bf16 hd128"
    )?;
    warmup_ffi!(
        ffi::warp34_kv_cache_write_bf16(
            &ex,
            &bf16_layout,
            &attn_batch,
            buf_c as *const c_void,
            buf_c as *const c_void,
        ),
        "warmup warp34_kv_cache_write_bf16"
    )?;
    warmup_ffi!(
        ffi::warp34_paged_attention_bf16(
            &ex,
            &bf16_layout_128,
            &attn_batch,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            2,
        ),
        "warmup warp34_paged_attention_bf16 hd128"
    )?;
    warmup_ffi!(
        ffi::warp34_paged_attention_bf16(
            &ex,
            &bf16_layout_128,
            &attn_batch_m2,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            2,
        ),
        "warmup warp34_paged_attention_bf16 hd128 packed"
    )?;
    warmup_ffi!(
        ffi::warp34_paged_attention_bf16(
            &ex_split,
            &bf16_layout_128,
            &attn_batch_m2,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            2,
        ),
        "warmup warp34_paged_attention_bf16 hd128 splitk"
    )?;
    let bf16_layout_256 = Warp34KvLayerLayout {
        namespace_id: ffi::WARP34_KV_NAMESPACE_DFLASH_DRAFT_CTX,
        k_format: ffi::WARP34_KV_FORMAT_BF16,
        v_format: ffi::WARP34_KV_FORMAT_BF16,
        ..layout_256
    };
    warmup_ffi!(
        ffi::warp34_paged_attention_bf16(
            &ex,
            &bf16_layout_256,
            &attn_batch,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            2,
        ),
        "warmup warp34_paged_attention_bf16 hd256"
    )?;
    warmup_ffi!(
        ffi::warp34_paged_attention_bf16(
            &ex,
            &bf16_layout_256,
            &attn_batch_m2,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            2,
        ),
        "warmup warp34_paged_attention_bf16 hd256 packed"
    )?;
    warmup_ffi!(
        ffi::warp34_paged_attention_bf16(
            &ex_split,
            &bf16_layout_256,
            &attn_batch_m2,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            2,
        ),
        "warmup warp34_paged_attention_bf16 hd256 splitk"
    )?;
    warmup_ffi!(
        ffi::warp34_paged_attention_bf16(
            &ex,
            &bf16_layout,
            &attn_batch,
            (buf_c + 4) as *const c_void,
            buf_d as *mut c_void,
            2,
        ),
        "warmup warp34_paged_attention_bf16 fallback"
    )?;

    // 4. GDN conv1d & recurrent
    let state_in = arena.upload_slice(&[0i32], &stream)?;
    let state_out = arena.upload_slice(&[0i32], &stream)?;
    let has_init = arena.upload_slice(&[0u8], &stream)?;
    let gdn_batch = Warp34GdnBatch {
        query_start_loc: q_start as *const i32,
        state_in_indices: state_in as *const i32,
        state_out_indices: state_out as *const i32,
        spec_state_indices: core::ptr::null(),
        checkpoint_dst_indices: core::ptr::null(),
        checkpoint_token_offsets: core::ptr::null(),
        has_initial_state: has_init as *const u8,
        valid_req_mask: core::ptr::null(),
        num_reqs: 1,
        total_tokens: 1,
        max_verify_tokens: 0,
        max_checkpoints_per_req: 0,
    };
    warmup_ffi!(
        ffi::warp34_gdn_causal_conv1d_f16(
            &ex,
            &gdn_batch,
            buf_a as *const c_void,
            buf_b as *const c_void,
            core::ptr::null(),
            buf_c as *mut c_void,
            buf_d as *mut c_void,
            384,
            4,
            1,
            1,
        ),
        "warmup warp34_gdn_causal_conv1d_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_gdn_causal_conv1d_strided_f16(
            &ex,
            &gdn_batch,
            buf_a as *const c_void,
            buf_b as *const c_void,
            core::ptr::null(),
            buf_c as *mut c_void,
            buf_d as *mut c_void,
            384,
            384,
            4,
            1,
            1,
        ),
        "warmup warp34_gdn_causal_conv1d_strided_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_gdn_recurrent_f16(
            &ex,
            &gdn_batch,
            buf_d as *const c_void,
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            buf_a as *const c_void,
            buf_a as *const c_void,
            buf_b as *const f32,
            buf_b as *const f32,
            buf_ws as *mut f32,
            buf_c as *mut c_void,
            1,
            128,
            1,
            128,
            1,
        ),
        "warmup warp34_gdn_recurrent_f16 decode"
    )?;
    let gdn_ws_wide = arena.alloc_aligned(4 * 1024 * 1024)?;
    warmup_ffi!(
        ffi::warp34_gdn_recurrent_f16(
            &ex,
            &gdn_batch,
            buf_d as *const c_void,
            core::ptr::null(),
            core::ptr::null(),
            core::ptr::null(),
            buf_a as *const c_void,
            buf_a as *const c_void,
            buf_b as *const f32,
            buf_b as *const f32,
            gdn_ws_wide as *mut f32,
            buf_c as *mut c_void,
            1,
            128,
            96,
            32,
            1,
        ),
        "warmup warp34_gdn_recurrent_f16 decode wide"
    )?;
    let q_start_prefill = arena.upload_slice(&[0i32, 3], &stream)?;
    let gdn_batch_prefill = Warp34GdnBatch {
        query_start_loc: q_start_prefill as *const i32,
        total_tokens: 3,
        ..gdn_batch
    };
    let sms = dev_props.multi_processor_count.max(1);
    for num_v_heads in [
        1i32,
        (sms / 5).clamp(1, 48),
        (sms / 4).clamp(1, 48),
        (sms / 3).clamp(1, 48),
        16,
        24,
        32,
    ] {
        warmup_ffi!(
            ffi::warp34_gdn_recurrent_strided_f16(
                &ex,
                &gdn_batch_prefill,
                gdn_ws_wide as *const c_void,
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                buf_a as *const c_void,
                buf_a as *const c_void,
                buf_b as *const f32,
                buf_b as *const f32,
                gdn_ws_wide as *mut f32,
                buf_c as *mut c_void,
                1,
                128,
                num_v_heads,
                128,
                num_v_heads,
                1,
            ),
            "warmup warp34_gdn_recurrent_strided_f16 prefill"
        )?;
    }
    let q_start_wy = arena.upload_slice(&[0i32, 256], &stream)?;
    let gdn_batch_wy = Warp34GdnBatch {
        query_start_loc: q_start_wy as *const i32,
        total_tokens: 256,
        ..gdn_batch
    };
    warmup_ffi!(
        ffi::warp34_gdn_causal_conv1d_f16(
            &ex,
            &gdn_batch_wy,
            buf_a as *const c_void,
            buf_b as *const c_void,
            core::ptr::null(),
            buf_c as *mut c_void,
            buf_d as *mut c_void,
            8,
            4,
            1,
            1,
        ),
        "warmup warp34_gdn_causal_conv1d_f16 paired prefill"
    )?;
    let ex_wy_split = stream.exec(gdn_ws_wide + 1024 * 1024, 1024 * 1024);
    for ex_wy in [&ex, &ex_wy_split] {
        warmup_ffi!(
            ffi::warp34_gdn_recurrent_f16(
                ex_wy,
                &gdn_batch_wy,
                gdn_ws_wide as *const c_void,
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                gdn_ws_wide as *const c_void,
                gdn_ws_wide as *const c_void,
                buf_b as *const f32,
                buf_b as *const f32,
                buf_ws as *mut f32,
                (gdn_ws_wide + 512 * 1024) as *mut c_void,
                1,
                128,
                1,
                128,
                1,
            ),
            "warmup warp34_gdn_recurrent_f16 wy prefill"
        )?;
    }
    for (hv_warm, dv_warm) in [(96i32, 32i32), (24, 128), (32, 128)] {
        warmup_ffi!(
            ffi::warp34_gdn_recurrent_f16(
                &ex,
                &gdn_batch_prefill,
                buf_d as *const c_void,
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                buf_a as *const c_void,
                buf_a as *const c_void,
                buf_b as *const f32,
                buf_b as *const f32,
                gdn_ws_wide as *mut f32,
                buf_c as *mut c_void,
                1,
                128,
                hv_warm,
                dv_warm,
                1,
            ),
            "warmup warp34_gdn_recurrent_f16 prefill wide"
        )?;
    }
    let ckpt_ssm_ptrs = arena.upload_slice(&[buf_a], &stream)?;
    let ckpt_conv_ptrs = arena.upload_slice(&[buf_b], &stream)?;
    warmup_ffi!(
        ffi::warp34_gdn_checkpoint_pack_wht_q8(
            &ex,
            ckpt_ssm_ptrs as *const u64,
            ckpt_conv_ptrs as *const u64,
            (buf_b + 4096) as *const c_void,
            0,
            1,
            1,
            4,
            128,
            64,
            64,
            buf_c as *mut c_void,
            (buf_c + 4096) as *mut c_void,
            (buf_c + 8192) as *mut c_void,
            (buf_c + 12288) as *mut c_void,
        ),
        "warmup warp34_gdn_checkpoint_pack_wht_q8"
    )?;
    warmup_ffi!(
        ffi::warp34_gdn_checkpoint_unpack_wht_q8(
            &ex,
            buf_c as *const c_void,
            (buf_c + 4096) as *const c_void,
            (buf_c + 8192) as *const c_void,
            (buf_c + 12288) as *const c_void,
            ckpt_ssm_ptrs as *const u64,
            ckpt_conv_ptrs as *const u64,
            (buf_d + 4096) as *mut c_void,
            0,
            1,
            1,
            4,
            128,
            64,
            64,
        ),
        "warmup warp34_gdn_checkpoint_unpack_wht_q8"
    )?;

    // 5. Sampler & MTP / DFlash2 kernels
    warmup_ffi!(ffi::warp34_tp2_warmup(), "warmup op_collectives module")?;
    warmup_ffi!(
        ffi::warp34_sampler_greedy_top5_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *mut i32,
            buf_c as *mut i32,
            buf_d as *mut f32,
            1,
            256,
            0,
        ),
        "warmup warp34_sampler_greedy_top5_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_sampler_greedy_top5_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *mut i32,
            core::ptr::null_mut(),
            buf_d as *mut f32,
            1,
            4096,
            0,
        ),
        "warmup warp34_sampler_greedy_top5_f16 split_top1"
    )?;
    let sampler_cfg = ffi::Warp34SamplerRowCfg {
        temperature: 1.0,
        top_k: 8,
        top_p: 0.9,
        min_p: 0.05,
        repetition_penalty: 1.1,
        frequency_penalty: 0.1,
        presence_penalty: 0.1,
        uniform_sample: 0.5,
        recovery_uniform: 0.5,
        draft_token_id: -1,
        has_bitmask: 0,
        row_bitmask_word_offset: 0,
        sparse_offset: 0,
        sparse_count: 1,
        top_logprobs_k: 5,
        use_token_id_cdf: 0,
    };
    let sampler_sparse = ffi::Warp34SamplerSparseEntry {
        token_id: 0,
        output_count: 1,
        logit_bias: 0.0,
        in_prompt: 1,
        banned: 0,
    };
    let sampler_cfg_dev = arena.upload_slice(&[sampler_cfg], &stream)?;
    let sampler_sparse_dev = arena.upload_slice(&[sampler_sparse], &stream)?;
    let sampler_out_dev = arena.alloc_aligned(core::mem::size_of::<ffi::Warp34SamplerRowOut>())?;
    let sampler_ws = arena.alloc_aligned(64 * 1024)?;
    let ex_sampler = stream.exec(sampler_ws, 64 * 1024);
    warmup_ffi!(
        ffi::warp34_sampler_step_f16(
            &ex_sampler,
            buf_a as *const c_void,
            sampler_cfg_dev as *const ffi::Warp34SamplerRowCfg,
            core::ptr::null(),
            sampler_sparse_dev as *const ffi::Warp34SamplerSparseEntry,
            sampler_out_dev as *mut ffi::Warp34SamplerRowOut,
            1,
            256,
            1,
        ),
        "warmup warp34_sampler_step_f16"
    )?;
    let greedy_sampler_cfg = ffi::Warp34SamplerRowCfg {
        temperature: 0.0,
        top_k: 1,
        sparse_count: 1,
        top_logprobs_k: 0,
        ..sampler_cfg
    };
    let greedy_sampler_cfg_dev = arena.upload_slice(&[greedy_sampler_cfg], &stream)?;
    warmup_ffi!(
        ffi::warp34_sampler_step_fast_greedy_f16(
            &ex_sampler,
            buf_a as *const c_void,
            greedy_sampler_cfg_dev as *const ffi::Warp34SamplerRowCfg,
            sampler_sparse_dev as *const ffi::Warp34SamplerSparseEntry,
            sampler_out_dev as *mut ffi::Warp34SamplerRowOut,
            1,
            1024,
        ),
        "warmup warp34_sampler_step_fast_greedy_f16"
    )?;
    let plain_greedy_cfg = ffi::Warp34SamplerRowCfg {
        sparse_count: 0,
        ..greedy_sampler_cfg
    };
    let plain_greedy_cfg_dev = arena.upload_slice(&[plain_greedy_cfg], &stream)?;
    let masked_greedy_cfg = ffi::Warp34SamplerRowCfg {
        has_bitmask: 1,
        row_bitmask_word_offset: 0,
        sparse_count: 0,
        top_logprobs_k: -1,
        ..greedy_sampler_cfg
    };
    let masked_greedy_cfg_dev = arena.upload_slice(&[masked_greedy_cfg], &stream)?;
    let masked_words_dev = arena.upload_slice(&[u32::MAX; 32], &stream)?;
    warmup_ffi!(
        ffi::warp34_sampler_step_fast_greedy_masked_f16(
            &ex_sampler,
            buf_a as *const c_void,
            masked_greedy_cfg_dev as *const ffi::Warp34SamplerRowCfg,
            masked_words_dev as *const u32,
            core::ptr::null(),
            sampler_out_dev as *mut ffi::Warp34SamplerRowOut,
            1,
            1024,
        ),
        "warmup warp34_sampler_step_fast_greedy_masked_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_sampler_shard_fast_greedy_f16(
            &ex_sampler,
            buf_a as *const c_void,
            masked_greedy_cfg_dev as *const ffi::Warp34SamplerRowCfg,
            masked_words_dev as *const u32,
            core::ptr::null(),
            buf_d as *mut f32,
            buf_b as *mut i32,
            1,
            1024,
            0,
        ),
        "warmup warp34_sampler_shard_fast_greedy_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_sampler_step_f16(
            &ex_sampler,
            buf_a as *const c_void,
            plain_greedy_cfg_dev as *const ffi::Warp34SamplerRowCfg,
            core::ptr::null(),
            core::ptr::null(),
            sampler_out_dev as *mut ffi::Warp34SamplerRowOut,
            1,
            1024,
            0,
        ),
        "warmup warp34_sampler_step_f16 fast_greedy"
    )?;
    warmup_ffi!(
        ffi::warp34_sampler_scatter_ids_to_tokens(
            &ex_sampler,
            sampler_out_dev as *const ffi::Warp34SamplerRowOut,
            core::ptr::null(),
            buf_b as *mut i32,
            1,
        ),
        "warmup warp34_sampler_scatter_ids_to_tokens"
    )?;
    warmup_ffi!(
        ffi::warp34_concat_cols_2_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            1,
            128,
            128,
        ),
        "warmup warp34_concat_cols_2_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_tap_add_f16_to_bf16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            1,
            128,
            640,
            0,
        ),
        "warmup warp34_tap_add_f16_to_bf16"
    )?;
    // Selector IDs are indices, not the FP32 GDN state previously in buf_ws.
    let candidate_ids = arena.upload_slice(&[0i32; 16], &stream)?;
    warmup_ffi!(
        ffi::warp34_dflash_qk_norm_rope_kv_write_bf16_f32_table(
            &ex,
            buf_a as *mut c_void,
            buf_d as *mut c_void,
            candidate_ids as *const i32,
            buf_b as *const c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            &bf16_layout,
            slot_map as *const i32,
            1,
            1,
            1,
            256,
            1,
            1e-6,
        ),
        "warmup BF16 QK/RoPE + KV write"
    )?;
    warmup_ffi!(
        ffi::warp34_dflash_qk_norm_rope_kv_write_bf16_inv_freq(
            &ex,
            buf_a as *mut c_void,
            buf_d as *mut c_void,
            candidate_ids as *const i32,
            buf_b as *const c_void,
            buf_b as *const c_void,
            buf_c as *const f32,
            &bf16_layout,
            slot_map as *const i32,
            1,
            1,
            1,
            256,
            1e-6,
        ),
        "warmup BF16 QK/RoPE inv_freq + KV write"
    )?;
    warmup_ffi!(
        ffi::warp34_dflash_select_greedy_bf16(
            &ex,
            candidate_ids as *const i32,
            buf_c as *const f32,
            buf_a as *const c_void,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_d as *mut i32,
            0,
            1,
            16,
            256,
            1,
        ),
        "warmup dflash_select_greedy_bf16"
    )?;
    warmup_ffi!(
        ffi::warp34_embed_lookup_f16_to_bf16(
            &ex,
            candidate_ids as *const i32,
            buf_a as *const c_void,
            buf_b as *mut c_void,
            1,
            128,
            1,
        ),
        "warmup embed_f16_to_bf16"
    )?;
    warmup_ffi!(
        ffi::warp34_cast_bf16_to_f16(&ex, buf_a as *const c_void, buf_b as *mut c_void, 128),
        "warmup cast_bf16_to_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_dflash_edges_bf16(
            &ex,
            candidate_ids as *const i32,
            buf_c as *const f32,
            buf_a as *const c_void,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_d as *mut f32,
            0,
            1,
            16,
            256,
            1,
        ),
        "warmup dflash_edges_bf16"
    )?;
    warmup_ffi!(
        ffi::warp34_topk_rows_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *mut i32,
            buf_c as *mut f32,
            1,
            256,
            0,
            16,
        ),
        "warmup warp34_topk_rows_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_topk_rows_split_f16(
            &ex,
            buf_a as *const c_void,
            buf_ws as *mut i32,
            (buf_ws + 4096) as *mut f32,
            buf_b as *mut i32,
            buf_c as *mut f32,
            1,
            2048,
            0,
            16,
            16,
        ),
        "warmup warp34_topk_rows_split_f16"
    )?;
    let zero_i32 = arena.upload_slice(&[0i32; 16], &stream)?;
    warmup_ffi!(
        ffi::warp34_dflash_select_greedy_bf16(
            &ex,
            zero_i32 as *const i32,
            buf_c as *const f32,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_b as *const c_void,
            buf_d as *mut i32,
            0,
            1,
            16,
            256,
            1,
        ),
        "warmup warp34_dflash_select_greedy_bf16"
    )?;
    warmup_ffi!(
        ffi::warp34_dflash_select_greedy_dev_anchor_bf16(
            &ex,
            zero_i32 as *const i32,
            buf_c as *const f32,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_b as *const c_void,
            buf_d as *mut i32,
            zero_i32 as *const i32,
            1,
            16,
            256,
            1,
        ),
        "warmup warp34_dflash_select_greedy_dev_anchor_bf16"
    )?;

    warmup_ffi!(
        ffi::warp34_rms_norm_bf16(
            &ex,
            buf_a as *const c_void,
            buf_b as *mut c_void,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            1,
            128,
            1e-6,
        ),
        "warmup rms_norm_bf16"
    )?;
    for hs_bf16 in (256..=3072).step_by(256).chain([4096, 5120]) {
        warmup_ffi!(
            ffi::warp34_rms_norm_bf16(
                &ex,
                buf_a as *const c_void,
                buf_b as *mut c_void,
                buf_c as *const c_void,
                buf_d as *mut c_void,
                1,
                hs_bf16,
                1e-6,
            ),
            "warmup rms_norm_bf16 vec8"
        )?;
    }
    for (ne, tk) in [(256i32, 8i32), (512, 10), (128, 4), (384, 8), (768, 8)] {
        warmup_ffi!(
            ffi::warp34_moe_topk_router_f16(
                &ex,
                buf_a as *const c_void,
                buf_b as *mut f32,
                buf_c as *mut i32,
                1,
                ne,
                tk,
                1,
                0,
            ),
            "warmup moe_topk_router_f16"
        )?;
    }
    warmup_ffi!(
        ffi::warp34_silu_and_mul_bf16(&ex, buf_a as *const c_void, buf_b as *mut c_void, 1, 128),
        "warmup silu_and_mul_bf16"
    )?;
    warmup_ffi!(
        ffi::warp34_dflash_conv_bf16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            1,
            128,
            8,
            64,
            3,
            0,
        ),
        "warmup dflash_conv_bf16"
    )?;
    warmup_ffi!(
        ffi::warp34_dflash_qk_norm_rope_bf16(
            &ex,
            buf_a as *mut c_void,
            slot_map as *const i32,
            buf_b as *const c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            1,
            2,
            1,
            128,
            1,
            1e-6,
        ),
        "warmup dflash_qk_norm_rope_bf16"
    )?;
    warmup_ffi!(
        ffi::warp34_copy_cols_bf16(
            &ex,
            buf_a as *const c_void,
            buf_b as *mut c_void,
            1,
            256,
            128,
            128,
            0,
            128,
        ),
        "warmup copy_cols_bf16"
    )?;

    // Rejection kernels consume explicit probabilities/draws, not raw scratch.
    let reject_ids = arena.upload_slice(&[0i32; 2], &stream)?;
    let reject_probs = arena.upload_slice(&[1.0f32; 2], &stream)?;
    let reject_draws = arena.upload_slice(&[0.5f64], &stream)?;
    warmup_ffi!(
        ffi::warp34_rejection_greedy(
            &ex,
            reject_ids as *const i32,
            reject_ids as *const i32,
            core::ptr::null(),
            buf_a as *mut i32,
            buf_b as *mut i32,
            buf_c as *mut i32,
            1,
            1,
        ),
        "warmup warp34_rejection_greedy"
    )?;
    warmup_ffi!(
        ffi::warp34_rejection_stochastic(
            &ex,
            reject_ids as *const i32,
            reject_probs as *const f32,
            reject_probs as *const f32,
            reject_draws as *const f64,
            reject_draws as *const f64,
            core::ptr::null(),
            buf_a as *mut i32,
            buf_b as *mut i32,
            buf_c as *mut i32,
            1,
            1,
            1,
        ),
        "warmup warp34_rejection_stochastic"
    )?;
    for &(size_n, rank_pad) in &[
        (64, 4),
        (64, 8),
        (4096, 8),
        (64, 16),
        (64, 32),
        (64, 64),
        (64, 68),
        (64, 128),
        (256, 128),
    ] {
        warmup_ffi!(
            ffi::warp34_lora_shrink_expand_f16(
                &ex,
                buf_a as *const c_void,
                buf_b as *const c_void,
                buf_c as *const c_void,
                reject_ids as *const i32,
                buf_ws as *mut f32,
                16 * 1024,
                buf_d as *mut c_void,
                1,
                size_n,
                64,
                rank_pad,
                1,
                0,
                1,
                0,
                core::ptr::null(),
            ),
            "warmup warp34_lora_shrink_expand_f16"
        )?;
    }
    let lora_warmup_slices: [i32; 8] = [0, 64, 0, 8, 64, 64, 8, 8];
    warmup_ffi!(
        ffi::warp34_cublas_lora_shrink_expand_f16(
            cublas.handle,
            buf_a as *const c_void,
            buf_d as *mut c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            buf_ws as *mut c_void,
            0,
            32,
            128,
            128,
            16,
            2,
            lora_warmup_slices.as_ptr(),
        ),
        "warmup warp34_cublas_lora_shrink_expand_f16 (r=8 sliced)"
    )?;
    warmup_ffi!(
        ffi::warp34_cublas_lora_shrink_expand_f16(
            cublas.handle,
            buf_a as *const c_void,
            buf_d as *mut c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            buf_ws as *mut c_void,
            0,
            32,
            128,
            128,
            64,
            0,
            core::ptr::null(),
        ),
        "warmup warp34_cublas_lora_shrink_expand_f16 (r=64)"
    )?;
    warmup_ffi!(
        ffi::warp34_lora_moe_down_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            buf_ws as *const i32,
            buf_ws as *const f32,
            core::ptr::null(),
            buf_d as *mut c_void,
            1,
            1,
            2,
            16,
            16,
            1,
            1,
            0,
            1u64,
        ),
        "warmup warp34_lora_moe_down_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_lora_moe_down_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            buf_ws as *const i32,
            buf_ws as *const f32,
            core::ptr::null(),
            buf_d as *mut c_void,
            1,
            1,
            2,
            16,
            12,
            1,
            1,
            0,
            1u64,
        ),
        "warmup warp34_lora_moe_down_f16 (scalar)"
    )?;
    warmup_vision_moe::warmup_vision_moe_and_qwen4(
        &mut arena,
        &stream,
        &ex,
        buf_a,
        buf_b,
        buf_c,
        buf_d,
        buf_ws,
        zero_i32,
        reject_ids,
        reject_probs,
        &attn_batch,
        &layout_256,
        &gdn_batch,
    )?;

    dev.synchronize()?;
    if bit != 0 {
        WARMED_LLM_BITS.fetch_or(bit, std::sync::atomic::Ordering::Release);
    }
    Ok(())
}

/// Pre-warms every kernel specialization reachable by `QwenImage21PipelineEngine`
/// (`QwenImage21Transformer`, `QwenImage21VaeEngine`, and `Qwen3VlConditioningEncoder`)
/// on `device_id` without touching LLM-only modules (`GDN`, `PagedAttention`, `TQ4`, `MoE`,
/// `DFlash`, `QSA`, `MTP`, `Sampler`, `LoRA`).
#[cfg(feature = "cuda")]
pub fn prepare_qwen_image_execution_plan(device_id: i32) -> Result<()> {
    let dev = CudaDevice::set_current(device_id)?;
    let dev_props = dev.props()?;
    dev_props.validate_supported()?;
    let bit = u32::try_from(device_id)
        .ok()
        .filter(|&d| d < 64)
        .map_or(0, |d| 1u64 << d);
    if bit != 0 && (WARMED_QWEN_IMAGE_BITS.load(std::sync::atomic::Ordering::Acquire) & bit) != 0 {
        return dev.synchronize();
    }
    let _guard = WARMED_QWEN_IMAGE_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dev = CudaDevice::set_current(device_id)?;
    if bit != 0 && (WARMED_QWEN_IMAGE_BITS.load(std::sync::atomic::Ordering::Acquire) & bit) != 0 {
        return dev.synchronize();
    }
    warmup_vision_moe::warmup_qwen_image_plan(device_id, &dev, &dev_props)?;
    if bit != 0 {
        WARMED_QWEN_IMAGE_BITS.fetch_or(bit, std::sync::atomic::Ordering::Release);
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    #[test]
    fn test_prepare_execution_plan_succeeds() {
        super::prepare_execution_plan(0).expect("prepare_execution_plan(0)");
    }
}
