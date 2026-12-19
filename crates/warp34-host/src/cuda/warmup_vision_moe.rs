use super::*;
use core::ffi::c_void;
use warp34_kernels::ffi::{
    self, Warp34AttentionBatch, Warp34Exec, Warp34GdnBatch, Warp34KvLayerLayout,
};

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments, clippy::cognitive_complexity)]
pub(super) fn warmup_vision_moe_and_qwen4(
    arena: &mut DeviceArena,
    stream: &CudaStream,
    ex: &Warp34Exec,
    buf_a: u64,
    buf_b: u64,
    buf_c: u64,
    buf_d: u64,
    buf_ws: u64,
    zero_i32: u64,
    reject_ids: u64,
    reject_probs: u64,
    attn_batch: &Warp34AttentionBatch,
    layout_256: &Warp34KvLayerLayout,
    gdn_batch: &Warp34GdnBatch,
) -> Result<()> {
    macro_rules! warmup_ffi {
        ($call:expr, $label:expr) => {{
            // SAFETY: Warmup arena and fixture buffers are sized for this launch and remain live until `dev.synchronize()`.
            check_rc(unsafe { $call }, $label)
        }};
    }

    // Warm Vision & MoE kernels so CUDA 13 lazy loading
    // resolves all module symbols before any TP=2 collective or graph capture.
    let cu_seqlens = arena.upload_slice(&[0i32, 1i32], stream)?;
    warmup_ffi!(
        ffi::warp34_vision_bias_add_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_a as *const c_void,
            buf_c as *mut c_void,
            1,
            64,
        ),
        "warmup warp34_vision_bias_add_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_vision_layernorm_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            1,
            64,
            1e-6,
        ),
        "warmup warp34_vision_layernorm_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_vision_bias_gelu_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            1,
            64,
            1,
        ),
        "warmup warp34_vision_bias_gelu_f16"
    )?;
    let ex_vision = stream.exec(buf_ws, 64 * 1024);
    for head_dim in [64, 72, 96] {
        warmup_ffi!(
            ffi::warp34_vision_qkv_rope_attn_f16(
                &ex_vision,
                buf_a as *mut c_void,
                buf_b as *const c_void,
                reject_ids as *const i32,
                cu_seqlens as *const i32,
                buf_c as *mut c_void,
                1,
                1,
                2,
                head_dim,
                10000.0,
            ),
            "warmup warp34_vision_qkv_rope_attn_f16"
        )?;
    }
    warmup_ffi!(
        ffi::warp34_vision_permute_rows_f16(
            ex,
            buf_a as *const c_void,
            zero_i32 as *const i32,
            buf_c as *mut c_void,
            1,
            64,
        ),
        "warmup warp34_vision_permute_rows_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_vision_pixel_shuffle_f16(
            ex,
            buf_a as *const c_void,
            zero_i32 as *const i32,
            buf_c as *mut c_void,
            1,
            1,
            64,
        ),
        "warmup warp34_vision_pixel_shuffle_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_vision_permute_rows_f32(
            ex,
            buf_a as *const f32,
            zero_i32 as *const i32,
            buf_c as *mut f32,
            1,
            64,
        ),
        "warmup warp34_vision_permute_rows_f32"
    )?;
    warmup_ffi!(
        ffi::warp34_vision_scale_bias_add_f16_to_f32(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *const f32,
            buf_c as *mut f32,
            1,
            64,
            1.0,
        ),
        "warmup warp34_vision_scale_bias_add_f16_to_f32"
    )?;
    warmup_ffi!(
        ffi::warp34_vision_layernorm_f32_to_f16(
            ex,
            buf_c as *const f32,
            buf_b as *const c_void,
            buf_b as *const c_void,
            buf_a as *mut c_void,
            1,
            64,
            1e-5,
        ),
        "warmup warp34_vision_layernorm_f32_to_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_vision_scale_f16(ex, buf_a as *const c_void, buf_b as *mut c_void, 64, 1.0,),
        "warmup warp34_vision_scale_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_embedding_splice_f16(
            ex,
            buf_c as *mut c_void,
            buf_a as *const c_void,
            reject_ids as *const i32,
            1,
            64,
        ),
        "warmup warp34_embedding_splice_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_embedding_add_f16(
            ex,
            buf_c as *mut c_void,
            buf_a as *const c_void,
            reject_ids as *const i32,
            1,
            1,
            64,
        ),
        "warmup warp34_embedding_add_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_rms_norm_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            core::ptr::null(),
            1,
            128,
            1e-6,
        ),
        "warmup warp34_rms_norm_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_rms_norm_weightless_f16(
            ex,
            buf_a as *const c_void,
            buf_c as *mut c_void,
            core::ptr::null(),
            1,
            128,
            1e-5,
        ),
        "warmup warp34_rms_norm_weightless_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_fused_qk_weightless_rmsnorm_irope_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            zero_i32 as *const i32,
            core::ptr::null(),
            buf_c as *mut c_void,
            buf_d as *mut c_void,
            1,
            2,
            2,
            128,
            128,
            0,
            0,
            500_000.0,
            1e-5,
            3.87,
        ),
        "warmup warp34_fused_qk_weightless_rmsnorm_irope_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_scale_softcap_logits_f32(
            ex,
            buf_d as *mut f32,
            core::ptr::null(),
            1,
            128,
            0.196_116_14,
            20.0,
        ),
        "warmup warp34_scale_softcap_logits_f32"
    )?;
    warmup_ffi!(
        ffi::warp34_scale_softcap_logits_f16(
            ex,
            buf_d as *mut c_void,
            core::ptr::null(),
            1,
            128,
            0.196_116_14,
            20.0,
        ),
        "warmup warp34_scale_softcap_logits_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_fused_add_rms_norm_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *mut c_void,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            core::ptr::null(),
            1,
            128,
            1e-6,
        ),
        "warmup warp34_fused_add_rms_norm_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_fused_qk_rmsnorm_rope_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            buf_c as *const c_void,
            zero_i32 as *const i32,
            core::ptr::null(),
            buf_d as *mut c_void,
            (buf_c + 1024) as *mut c_void,
            1,
            1,
            2,
            1,
            128,
            128,
            24,
            20,
            20,
            5_000_000.0,
            1e-6,
            0.0,
        ),
        "warmup warp34_fused_qk_rmsnorm_rope_f16"
    )?;
    for is_causal in [0i32, 1i32] {
        warmup_ffi!(
            ffi::warp34_mha_fa2_d128_f16(
                &ex_vision,
                buf_a as *const c_void,
                buf_b as *const c_void,
                buf_b as *const c_void,
                buf_c as *mut c_void,
                1,
                1,
                1,
                2,
                1,
                is_causal,
            ),
            "warmup warp34_mha_fa2_d128_f16"
        )?;
    }
    for (n_exp, top_k) in [(8i32, 2i32), (256, 8), (512, 2)] {
        warmup_ffi!(
            ffi::warp34_moe_topk_router_f16(
                ex,
                buf_a as *const c_void,
                buf_b as *mut f32,
                buf_d as *mut i32,
                1,
                n_exp,
                top_k,
                1,
                0,
            ),
            "warmup warp34_moe_topk_router_f16"
        )?;
    }
    warmup_ffi!(
        ffi::warp34_moe_w4a16_gate_up_silu_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const u32,
            buf_a as *const c_void,
            reject_ids as *const i32,
            buf_c as *mut c_void,
            1,
            1,
            2,
            8,
            64,
            64,
        ),
        "warmup warp34_moe_w4a16_gate_up_silu_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_moe_w2a16_gate_up_silu_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const u32,
            buf_a as *const c_void,
            reject_ids as *const i32,
            buf_c as *mut c_void,
            1,
            1,
            2,
            16,
            64,
            64,
        ),
        "warmup warp34_moe_w2a16_gate_up_silu_f16"
    )?;
    for (top_k, n_interm) in [
        (1i32, 64i32),
        (8, 256),
        (8, 512),
        (10, 256),
        (10, 512),
        (10, 640),
    ] {
        warmup_ffi!(
            ffi::warp34_moe_w4a16_down_accum_f16(
                ex,
                buf_c as *const c_void,
                buf_b as *const u32,
                buf_a as *const c_void,
                zero_i32 as *const i32,
                buf_a as *const f32,
                buf_a as *const c_void,
                buf_a as *const c_void,
                buf_c as *mut c_void,
                1,
                top_k,
                2,
                64,
                n_interm,
                64,
            ),
            "warmup warp34_moe_w4a16_down_accum_f16"
        )?;
        warmup_ffi!(
            ffi::warp34_moe_w2a16_down_accum_f16(
                ex,
                buf_c as *const c_void,
                buf_b as *const u32,
                buf_a as *const c_void,
                zero_i32 as *const i32,
                buf_a as *const f32,
                buf_a as *const c_void,
                buf_a as *const c_void,
                buf_c as *mut c_void,
                1,
                top_k,
                2,
                64,
                n_interm,
                64,
            ),
            "warmup warp34_moe_w2a16_down_accum_f16"
        )?;
    }
    let moe_ids_m4 = arena.upload_slice(&[0i32, 1, 0, 1], stream)?;
    let moe_w_m4 = arena.upload_slice(&[1.0f32; 4], stream)?;
    let moe_ws = arena.alloc_aligned(64 * 1024)?;
    let ex_moe = stream.exec(moe_ws, 64 * 1024);
    for (m_tok, n_exp) in [(1i32, 2i32), (4, 8), (4, 2)] {
        for down_had in [0i32, 64] {
            warmup_ffi!(
                ffi::warp34_moe_w4a16_mlp_ex_f16(
                    &ex_moe,
                    buf_a as *const c_void,
                    buf_b as *const u32,
                    buf_a as *const c_void,
                    buf_b as *const u32,
                    buf_a as *const c_void,
                    moe_ids_m4 as *const i32,
                    moe_w_m4 as *const f32,
                    buf_a as *const c_void,
                    buf_a as *const c_void,
                    buf_c as *mut c_void,
                    buf_d as *mut c_void,
                    m_tok,
                    1,
                    n_exp,
                    64,
                    64,
                    64,
                    down_had,
                ),
                "warmup warp34_moe_w4a16_mlp_ex_f16"
            )?;
            warmup_ffi!(
                ffi::warp34_moe_w2a16_mlp_ex_f16(
                    &ex_moe,
                    buf_a as *const c_void,
                    buf_b as *const u32,
                    buf_a as *const c_void,
                    buf_b as *const u32,
                    buf_a as *const c_void,
                    moe_ids_m4 as *const i32,
                    moe_w_m4 as *const f32,
                    buf_a as *const c_void,
                    buf_a as *const c_void,
                    buf_c as *mut c_void,
                    buf_d as *mut c_void,
                    m_tok,
                    1,
                    n_exp,
                    64,
                    64,
                    64,
                    down_had,
                ),
                "warmup warp34_moe_w2a16_mlp_ex_f16"
            )?;
            warmup_ffi!(
                ffi::warp34_moe_w2a16_sym_mlp_ex_f16(
                    &ex_moe,
                    buf_a as *const c_void,
                    buf_b as *const u32,
                    buf_a as *const c_void,
                    buf_b as *const u32,
                    buf_a as *const c_void,
                    moe_ids_m4 as *const i32,
                    moe_w_m4 as *const f32,
                    buf_a as *const c_void,
                    buf_a as *const c_void,
                    buf_c as *mut c_void,
                    buf_d as *mut c_void,
                    m_tok,
                    1,
                    n_exp,
                    64,
                    64,
                    64,
                    down_had,
                ),
                "warmup warp34_moe_w2a16_sym_mlp_ex_f16"
            )?;
            warmup_ffi!(
                ffi::warp34_moe_w4a16_mlp_zp_ex_f16(
                    &ex_moe,
                    buf_a as *const c_void,
                    buf_b as *const u32,
                    buf_a as *const c_void,
                    buf_b as *const u32,
                    buf_b as *const u32,
                    buf_a as *const c_void,
                    buf_b as *const u32,
                    moe_ids_m4 as *const i32,
                    moe_w_m4 as *const f32,
                    buf_a as *const c_void,
                    buf_a as *const c_void,
                    buf_c as *mut c_void,
                    buf_d as *mut c_void,
                    m_tok,
                    1,
                    n_exp,
                    64,
                    64,
                    64,
                    down_had,
                ),
                "warmup warp34_moe_w4a16_mlp_zp_ex_f16"
            )?;
        }
    }
    // Sparse M4 (BLOCK_M=4 vec4) and M8..128 (BLOCK_M=8 MMA) g64/g128 dispatches have
    // distinct sorting and kernel specializations. Warm both on each rank before
    // any TP collective capture or replay.
    let moe_ids_m8 = arena.upload_slice(&[0i32, 0, 2, 3, 4, 5, 6, 7], stream)?;
    let moe_w_m8 = arena.upload_slice(&[1.0f32; 8], stream)?;
    let moe_sparse_weights = arena.alloc_aligned(16 * 256 * 128 / 2)?;
    for m_sparse in [4i32, 8] {
        for group_size in [64i32, 128] {
            for down_had in [0i32, 64] {
                warmup_ffi!(
                    ffi::warp34_moe_w4a16_mlp_ex_f16(
                        &ex_moe,
                        buf_a as *const c_void,
                        moe_sparse_weights as *const u32,
                        buf_a as *const c_void,
                        moe_sparse_weights as *const u32,
                        buf_a as *const c_void,
                        moe_ids_m8 as *const i32,
                        moe_w_m8 as *const f32,
                        core::ptr::null(),
                        core::ptr::null(),
                        buf_c as *mut c_void,
                        buf_d as *mut c_void,
                        m_sparse,
                        1,
                        16,
                        128,
                        128,
                        group_size,
                        down_had,
                    ),
                    "warmup sparse warp34_moe_w4a16_mlp_ex_f16"
                )?;
                warmup_ffi!(
                    ffi::warp34_moe_w2a16_mlp_ex_f16(
                        &ex_moe,
                        buf_a as *const c_void,
                        moe_sparse_weights as *const u32,
                        buf_a as *const c_void,
                        moe_sparse_weights as *const u32,
                        buf_a as *const c_void,
                        moe_ids_m8 as *const i32,
                        moe_w_m8 as *const f32,
                        core::ptr::null(),
                        core::ptr::null(),
                        buf_c as *mut c_void,
                        buf_d as *mut c_void,
                        m_sparse,
                        1,
                        16,
                        128,
                        128,
                        group_size,
                        down_had,
                    ),
                    "warmup sparse warp34_moe_w2a16_mlp_ex_f16"
                )?;
            }
        }
    }
    // Warm W4A8 INT8 IMMA sparse prefill MoE (M >= 128, BLOCK_M = 16, g64/g128).
    let moe_ids_m128 = arena.upload_slice(&[0i32; 128], stream)?;
    let moe_w_m128 = arena.upload_slice(&[1.0f32; 128], stream)?;
    let moe_x_m128 = arena.alloc_aligned(128 * 128 * 2)?;
    let moe_interm_m128 = arena.alloc_aligned(128 * 128 * 2)?;
    let moe_out_m128 = arena.alloc_aligned(128 * 128 * 2)?;
    let mut ex_moe_w4a8 = ex_moe;
    ex_moe_w4a8.flags |= ffi::WARP34_EXEC_FLAG_ALLOW_W4A8_PREFILL;
    for group_size in [64i32, 128] {
        warmup_ffi!(
            ffi::warp34_moe_w4a16_mlp_ex_f16(
                &ex_moe_w4a8,
                moe_x_m128 as *const c_void,
                moe_sparse_weights as *const u32,
                buf_a as *const c_void,
                moe_sparse_weights as *const u32,
                buf_a as *const c_void,
                moe_ids_m128 as *const i32,
                moe_w_m128 as *const f32,
                core::ptr::null(),
                core::ptr::null(),
                moe_interm_m128 as *mut c_void,
                moe_out_m128 as *mut c_void,
                128,
                1,
                16,
                128,
                128,
                group_size,
                0,
            ),
            "warmup sparse w4a8 imma warp34_moe_w4a16_mlp_ex_f16"
        )?;
    }
    warmup_ffi!(
        ffi::warp34_moe_f16_gate_up_silu(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            reject_ids as *const i32,
            buf_c as *mut c_void,
            1,
            1,
            2,
            8,
            64,
        ),
        "warmup warp34_moe_f16_gate_up_silu"
    )?;
    warmup_ffi!(
        ffi::warp34_moe_f16_down_accum(
            ex,
            buf_c as *const c_void,
            buf_b as *const c_void,
            reject_ids as *const i32,
            reject_probs as *const f32,
            buf_a as *const c_void,
            buf_a as *const c_void,
            buf_c as *mut c_void,
            1,
            1,
            2,
            64,
            8,
        ),
        "warmup warp34_moe_f16_down_accum"
    )?;

    // Warm Qwen4Exp (HC, PLE, QSA, and Tiered MoE offload) kernels across TP ranks.
    warmup_ffi!(
        ffi::warp34_hc_init_streams_f16(
            ex,
            buf_a as *const c_void,
            buf_c as *mut c_void,
            core::ptr::null(),
            1,
            4,
            128,
        ),
        "warmup warp34_hc_init_streams_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_hc_rmsnorm_f16(
            ex,
            buf_c as *const c_void,
            buf_b as *const c_void,
            buf_d as *mut c_void,
            core::ptr::null(),
            1,
            4,
            128,
            1e-6,
        ),
        "warmup warp34_hc_rmsnorm_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_hc_down_silu_inject_f16(
            ex,
            buf_a as *const c_void,
            buf_c as *mut c_void,
            buf_b as *const c_void,
            buf_d as *mut f32,
            core::ptr::null(),
            1,
            64,
            4,
        ),
        "warmup warp34_hc_down_silu_inject_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_hc_mix_streams_hadamard_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            buf_d as *mut c_void,
            core::ptr::null(),
            1,
            4,
            128,
        ),
        "warmup warp34_hc_mix_streams_hadamard_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_hc_up_mix_streams_hadamard_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            buf_d as *mut c_void,
            core::ptr::null(),
            1,
            4,
            64,
            64,
        ),
        "warmup warp34_hc_up_mix_streams_hadamard_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_hc_combine_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_d as *const f32,
            core::ptr::null(),
            buf_c as *mut c_void,
            core::ptr::null(),
            1,
            4,
            128,
        ),
        "warmup warp34_hc_combine_f16"
    )?;
    let hc_inject_w = buf_d;
    let hc_tap_out = buf_d + 4096;
    let hc_next_norm_w = buf_a + 4096;
    let hc_next_norm_out = buf_d + 8192;
    warmup_ffi!(
        ffi::warp34_hc_combine_tap_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            hc_inject_w as *const f32,
            core::ptr::null(),
            buf_c as *mut c_void,
            hc_tap_out as *mut c_void,
            core::ptr::null(),
            1,
            4,
            128,
            128,
            0,
        ),
        "warmup warp34_hc_combine_tap_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_hc_combine_tap_rmsnorm_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            hc_inject_w as *const f32,
            core::ptr::null(),
            buf_c as *mut c_void,
            core::ptr::null_mut(),
            hc_next_norm_w as *const c_void,
            hc_next_norm_out as *mut c_void,
            core::ptr::null(),
            1,
            4,
            128,
            1e-6,
            0,
            0,
        ),
        "warmup warp34_hc_combine_tap_rmsnorm_f16 (notap)"
    )?;
    warmup_ffi!(
        ffi::warp34_hc_combine_tap_rmsnorm_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            hc_inject_w as *const f32,
            core::ptr::null(),
            buf_c as *mut c_void,
            hc_tap_out as *mut c_void,
            hc_next_norm_w as *const c_void,
            hc_next_norm_out as *mut c_void,
            core::ptr::null(),
            1,
            4,
            128,
            1e-6,
            128,
            0,
        ),
        "warmup warp34_hc_combine_tap_rmsnorm_f16 (tap)"
    )?;
    warmup_ffi!(
        ffi::warp34_qwen4_mtp_broadcast_add_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            1,
            4,
            128,
        ),
        "warmup warp34_qwen4_mtp_broadcast_add_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_ple_dequant_f8_to_f16(
            ex,
            buf_a as *const u8,
            buf_c as *mut c_void,
            core::ptr::null(),
            1,
            128,
            1.0,
        ),
        "warmup warp34_ple_dequant_f8_to_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_ple_dequant_f8_hadamard_to_f16(
            ex,
            buf_a as *const u8,
            buf_c as *mut c_void,
            core::ptr::null(),
            1,
            128,
            1.0,
        ),
        "warmup warp34_ple_dequant_f8_hadamard_to_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_ple_dequant_lut4_to_f16(
            ex,
            buf_a as *const u8,
            buf_b as *const f32,
            buf_c as *mut c_void,
            core::ptr::null(),
            1,
            16,
            160,
            32,
        ),
        "warmup warp34_ple_dequant_lut4_to_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_ple_dequant_lut4_hadamard_to_f16(
            ex,
            buf_a as *const u8,
            buf_b as *const f32,
            buf_c as *mut c_void,
            core::ptr::null(),
            1,
            16,
            160,
            32,
        ),
        "warmup warp34_ple_dequant_lut4_hadamard_to_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_ple_dilated_conv1d_add_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            buf_d as *mut c_void,
            buf_d as *mut c_void,
            gdn_batch,
            64,
        ),
        "warmup warp34_ple_dilated_conv1d_add_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_ple_signed_sqrt_gate_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            core::ptr::null(),
            1,
            4,
            128,
            1e-6,
        ),
        "warmup warp34_ple_signed_sqrt_gate_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_ple_signed_sqrt_gate_norm_add_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            buf_d as *mut c_void,
            buf_b as *const c_void,
            buf_d as *mut c_void,
            core::ptr::null(),
            1,
            4,
            128,
            1e-6,
            1e-6,
        ),
        "warmup warp34_ple_signed_sqrt_gate_norm_add_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_qsa_indexer_norm_rope_f16(
            ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_b as *const c_void,
            zero_i32 as *const i32,
            buf_c as *mut c_void,
            buf_d as *mut c_void,
            core::ptr::null(),
            1,
            4,
            1,
            128,
            32,
            10_000_000.0,
            1e-6,
            6,
            11,
            1,
        ),
        "warmup warp34_qsa_indexer_norm_rope_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_qsa_indexer_cache_update_f16(
            ex,
            buf_a as *const c_void,
            buf_c as *mut c_void,
            buf_d as *mut c_void,
            buf_b as *const c_void,
            zero_i32 as *const i32,
            zero_i32 as *const i32,
            core::ptr::null(),
            1,
            128,
            64,
            10_000_000.0,
            1e-6,
            11,
            11,
            1,
        ),
        "warmup warp34_qsa_indexer_cache_update_f16"
    )?;
    // Warm both dispatch paths of `warp34_qsa_indexer_cache_update_ring_f16`
    // (sequential decode/verify kernel and parallel prefill comp + tail kernels).
    let qsa_qstart_1 = arena.upload_slice(&[0i32, 1i32], stream)?;
    let qsa_qstart_17 = arena.upload_slice(&[0i32, 17i32], stream)?;
    let qsa_slots_17 = arena.upload_slice(&[0i32; 17], stream)?;
    let qsa_pos_17 = arena.upload_slice(&[0i32; 51], stream)?;
    let qsa_init_0 = arena.upload_slice(&[0u8; 4], stream)?;
    let mut qsa_ring_batch = ffi::Warp34GdnBatch {
        num_reqs: 1,
        total_tokens: 1,
        query_start_loc: qsa_qstart_1 as *const i32,
        state_in_indices: zero_i32 as *const i32,
        state_out_indices: zero_i32 as *const i32,
        has_initial_state: qsa_init_0 as *const u8,
        spec_state_indices: core::ptr::null(),
        max_verify_tokens: 0,
        checkpoint_dst_indices: core::ptr::null(),
        checkpoint_token_offsets: core::ptr::null(),
        max_checkpoints_per_req: 0,
        valid_req_mask: core::ptr::null(),
    };
    warmup_ffi!(
        ffi::warp34_qsa_indexer_cache_update_ring_f16(
            ex,
            buf_a as *const c_void,
            buf_c as *mut c_void,
            buf_d as *mut c_void,
            buf_b as *const c_void,
            zero_i32 as *const i32,
            zero_i32 as *const i32,
            core::ptr::null(),
            &qsa_ring_batch,
            1,
            128,
            64,
            10_000_000.0,
            1e-6,
            11,
            11,
            1,
        ),
        "warmup warp34_qsa_indexer_cache_update_ring_f16 (seq)"
    )?;
    qsa_ring_batch.total_tokens = 17;
    qsa_ring_batch.query_start_loc = qsa_qstart_17 as *const i32;
    warmup_ffi!(
        ffi::warp34_qsa_indexer_cache_update_ring_f16(
            ex,
            buf_a as *const c_void,
            buf_c as *mut c_void,
            buf_d as *mut c_void,
            buf_b as *const c_void,
            qsa_pos_17 as *const i32,
            qsa_slots_17 as *const i32,
            core::ptr::null(),
            &qsa_ring_batch,
            17,
            128,
            64,
            10_000_000.0,
            1e-6,
            11,
            11,
            17,
        ),
        "warmup warp34_qsa_indexer_cache_update_ring_f16 (prefill)"
    )?;
    let warm_scratch = arena.alloc_aligned(256 * 1024)?;
    let ex_no_ws = stream.exec(0, 0);
    let ex_ws = stream.exec(warm_scratch, 256 * 1024);
    let ex_tile_ws = stream.exec(warm_scratch, 1024);
    let zeros_16_i32 = arena.upload_slice(&[0i32; 16], stream)?;
    let mut qsa_mma_batch = *attn_batch;
    qsa_mma_batch.max_seq_len = 16;
    for qsa_ex in [&ex_no_ws, &ex_ws] {
        warmup_ffi!(
            ffi::warp34_qsa_select_blocks_f16(
                qsa_ex,
                buf_a as *const c_void,
                buf_b as *const c_void,
                attn_batch,
                buf_c as *mut i32,
                (buf_c + 256) as *mut i32,
                (buf_c + 512) as *mut i32,
                (buf_c + 768) as *mut i32,
                4,
                128,
                16,
                16,
                2,
                2,
            ),
            "warmup warp34_qsa_select_blocks_f16"
        )?;
        for mma_ex in [&ex_ws, &ex_tile_ws] {
            warmup_ffi!(
                ffi::warp34_qsa_select_blocks_f16(
                    mma_ex,
                    buf_a as *const c_void,
                    buf_b as *const c_void,
                    &qsa_mma_batch,
                    buf_c as *mut i32,
                    (buf_c + 256) as *mut i32,
                    (buf_c + 512) as *mut i32,
                    (buf_c + 768) as *mut i32,
                    4,
                    128,
                    16,
                    1,
                    0,
                    0,
                ),
                "warmup warp34_qsa_select_blocks_f16 (decode mma)"
            )?;
        }
        for local_q_heads in [2i32, 4] {
            warmup_ffi!(
                ffi::warp34_qsa_sparse_paged_attn_f16(
                    qsa_ex,
                    buf_a as *const c_void,
                    buf_b as *const c_void,
                    layout_256,
                    zeros_16_i32 as *const i32,
                    zeros_16_i32 as *const i32,
                    zero_i32 as *const i32,
                    zero_i32 as *const i32,
                    core::ptr::null(),
                    buf_d as *mut c_void,
                    1,
                    local_q_heads,
                    16,
                    0.0625,
                ),
                "warmup warp34_qsa_sparse_paged_attn_f16"
            )?;
            warmup_ffi!(
                ffi::warp34_qsa_sparse_paged_attn_hadamard_f16(
                    qsa_ex,
                    buf_a as *const c_void,
                    buf_b as *const c_void,
                    layout_256,
                    zeros_16_i32 as *const i32,
                    zeros_16_i32 as *const i32,
                    zero_i32 as *const i32,
                    zero_i32 as *const i32,
                    core::ptr::null(),
                    buf_d as *mut c_void,
                    1,
                    local_q_heads,
                    16,
                    0.0625,
                ),
                "warmup warp34_qsa_sparse_paged_attn_hadamard_f16"
            )?;
        }
    }
    warmup_ffi!(
        ffi::warp34_moe_unpack_staged_experts(
            ex,
            buf_a as *const c_void,
            zero_i32 as *const i32,
            buf_c as *mut u32,
            (buf_c + 32768) as *mut c_void,
            buf_d as *mut u32,
            (buf_d + 32768) as *mut c_void,
            1,
            1,
            28672,
            128,
            128,
            128,
            4,
        ),
        "warmup warp34_moe_unpack_staged_experts"
    )?;
    warmup_ffi!(
        ffi::warp34_moe_remap_topk_ids_i32(
            ex,
            zero_i32 as *const i32,
            zero_i32 as *const i32,
            buf_c as *mut i32,
            1,
            0,
            16,
        ),
        "warmup warp34_moe_remap_topk_ids_i32"
    )?;
    warmup_ffi!(
        ffi::warp34_add_inplace_f16(ex, buf_c as *mut c_void, buf_a as *const c_void, 128),
        "warmup warp34_add_inplace_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_moe_gpu_lru_update_and_pull(
            ex,
            zero_i32 as *const i32,
            buf_c as *mut i32,
            (buf_c + 256) as *mut i32,
            (buf_c + 512) as *mut u64,
            (buf_c + 1024) as *mut u64,
            (buf_c + 1280) as *mut i32,
            (buf_c + 1536) as *mut i32,
            (buf_c + 1792) as *mut i32,
            (buf_c + 2048) as *mut i32,
            buf_a as *const c_void,
            core::ptr::null(),
            buf_b as *mut u32,
            (buf_b + 16384) as *mut c_void,
            (buf_b + 32768) as *mut u32,
            (buf_b + 49152) as *mut c_void,
            1,
            0,
            16,
            16,
            0,
            8,
            1,
            28672,
            128,
            128,
            128,
            4,
        ),
        "warmup warp34_moe_gpu_lru_update_and_pull"
    )?;
    for gs in [64i32, 128] {
        for pulled_fn in [
            ffi::warp34_moe_w4a16_pulled_add_f16,
            ffi::warp34_moe_w2a16_pulled_add_f16,
            ffi::warp34_moe_w2a16_sym_pulled_add_f16,
        ] {
            warmup_ffi!(
                pulled_fn(
                    &ex_ws,
                    buf_a as *const c_void,
                    buf_b as *const u32,
                    (buf_a + 4096) as *const c_void,
                    (buf_b + 32768) as *const u32,
                    (buf_a + 8192) as *const c_void,
                    reject_ids as *const i32,
                    reject_probs as *const f32,
                    zero_i32 as *const i32,
                    buf_c as *mut c_void,
                    buf_d as *mut c_void,
                    1,
                    1,
                    2,
                    128,
                    128,
                    gs,
                    64,
                ),
                "warmup warp34_moe_wxa16_pulled_add_f16"
            )?;
        }
    }
    let hybrid_slots = arena.alloc_aligned(128 * 1024)?;
    let hybrid_state = arena.alloc_aligned(4096)?;
    let hybrid_desc = ffi::Warp34MoeHybridDesc {
        d_req_slot: hybrid_slots as *mut c_void,
        x_f16: buf_a as *const c_void,
        global_topk_ids: zero_i32 as *const i32,
        topk_weights: reject_probs as *const f32,
        expert_to_slot: hybrid_state as *mut i32,
        slot_to_expert: (hybrid_state + 256) as *mut i32,
        slot_last_used: (hybrid_state + 512) as *mut u64,
        step_counter: (hybrid_state + 1024) as *mut u64,
        expert_freq: (hybrid_state + 1280) as *mut u8,
        remapped_topk_ids: (hybrid_state + 1536) as *mut i32,
        pulled_topk_ids: core::ptr::null_mut(),
        miss_local_experts: (hybrid_state + 1792) as *mut i32,
        miss_victim_slots: (hybrid_state + 2048) as *mut i32,
        num_misses_buf: (hybrid_state + 2304) as *mut i32,
        mapped_host_packs: core::ptr::null(),
        local_to_host_slot: core::ptr::null(),
        gate_up_packed_base: buf_b as *mut u32,
        gate_up_scales_base: (buf_b + 16384) as *mut c_void,
        down_packed_base: (buf_b + 32768) as *mut u32,
        down_scales_base: (buf_b + 49152) as *mut c_void,
        pull_stream: core::ptr::null_mut(),
        plan_event: core::ptr::null_mut(),
        pull_done_event: core::ptr::null_mut(),
        pack_stride_bytes: 28672,
        num_tokens: 1,
        top_k: 1,
        global_expert_offset: 0,
        local_num_experts: 16,
        k_static: 8,
        k_hot: 8,
        n_interm: 128,
        k_hidden: 128,
        group_size: 128,
        bits: 4,
        gpu_share_frac: 0.0,
        host_num_experts: 16,
    };
    warmup_ffi!(
        ffi::warp34_moe_hybrid_submit_and_pull(&ex_ws, &hybrid_desc),
        "warmup warp34_moe_hybrid_submit_and_pull"
    )?;
    warmup_ffi!(
        ffi::warp34_moe_hybrid_wait_and_add(
            &ex_ws,
            hybrid_slots as *const c_void,
            (hybrid_slots + 65536) as *const c_void,
            buf_d as *mut c_void,
            (hybrid_state + 2304) as *const i32,
            1,
            128,
        ),
        "warmup warp34_moe_hybrid_wait_and_add"
    )?;
    Ok(())
}

#[cfg(feature = "cuda")]
pub(super) fn warmup_qwen_image_plan(
    device_id: i32,
    dev: &CudaDevice,
    dev_props: &CudaDeviceProps,
) -> Result<()> {
    let marlin_ws_ints = dev_props.marlin_workspace_ints() as i64;
    let stream = CudaStream::new(device_id)?;
    let cublas = CublasHandle::new(&stream)?;
    let mut arena = DeviceArena::new(device_id, 2 * 1024 * 1024)?;
    let ex = stream.exec(arena.buf.addr(), arena.capacity());

    macro_rules! warmup_ffi {
        ($call:expr, $label:expr) => {{
            // SAFETY: Warmup arena buffers are sized for this launch and remain live until `dev.synchronize()`.
            check_rc(unsafe { $call }, $label)
        }};
    }

    let buf_a = arena.alloc_aligned(64 * 1024)?;
    let buf_b = arena.alloc_aligned(64 * 1024)?;
    let buf_c = arena.alloc_aligned(64 * 1024)?;
    let buf_d = arena.alloc_aligned(64 * 1024)?;
    let buf_ws = arena.alloc_aligned((64 * 1024).max(dev_props.marlin_workspace_bytes()))?;
    let zero_i32 = arena.upload_slice(&[0i32; 16], &stream)?;
    let reject_ids = arena.upload_slice(&[0i32; 4], &stream)?;
    let reject_probs = arena.upload_slice(&[1.0f32; 256], &stream)?;
    let cu_seqlens = arena.upload_slice(&[0i32, 1i32], &stream)?;

    // 1. Linear, Hadamard, Marlin & cuBLAS GEMMs used by Qwen3-VL, DiT & VAE
    for block_size in [16, 64] {
        warmup_ffi!(
            ffi::warp34_block_hadamard_f16(
                &ex,
                buf_a as *const c_void,
                buf_b as *mut c_void,
                2,
                128,
                192,
                block_size,
            ),
            "warmup warp34_block_hadamard_f16"
        )?;
        warmup_ffi!(
            ffi::warp34_block_hadamard_inplace_f16(&ex, buf_b as *mut c_void, 2, 128, block_size),
            "warmup warp34_block_hadamard_inplace_f16"
        )?;
    }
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
        ffi::warp34_marlin_warmup_specializations(),
        "warmup warp34_marlin_warmup_specializations"
    )?;
    warmup_ffi!(
        ffi::warp34_marlin_repack_int4(&ex, buf_a as *const u32, buf_b as *mut u32, 128, 64),
        "warmup warp34_marlin_repack_int4"
    )?;
    for m_warm in [1i64, 16, 40, 64] {
        for group_blocks in [8i32, 4, 2, -1] {
            warmup_ffi!(
                ffi::warp34_marlin_gemm_f16u4(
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
                "warmup warp34_marlin_gemm_f16u4"
            )?;
            warmup_ffi!(
                ffi::warp34_marlin_gemm_f16u8(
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
                "warmup warp34_marlin_gemm_f16u8"
            )?;
            if group_blocks != -1 {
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
    cublas.gemm_f16_bias(buf_a, buf_b, buf_d, buf_c, 1, 64, 128)?;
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
    }

    // 2. Qwen3-VL conditioning encoder & Vision kernels
    warmup_ffi!(
        ffi::warp34_gemma_rms_norm_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            core::ptr::null(),
            1,
            128,
            1e-6,
        ),
        "warmup warp34_gemma_rms_norm_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_vision_bias_add_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_a as *const c_void,
            buf_c as *mut c_void,
            1,
            64,
        ),
        "warmup warp34_vision_bias_add_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_vision_layernorm_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            1,
            64,
            1e-6,
        ),
        "warmup warp34_vision_layernorm_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_vision_bias_gelu_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            1,
            64,
            1,
        ),
        "warmup warp34_vision_bias_gelu_f16"
    )?;
    let ex_vision = stream.exec(buf_ws, 64 * 1024);
    for head_dim in [64, 72, 96] {
        warmup_ffi!(
            ffi::warp34_vision_qkv_rope_attn_f16(
                &ex_vision,
                buf_a as *mut c_void,
                buf_b as *const c_void,
                reject_ids as *const i32,
                cu_seqlens as *const i32,
                buf_c as *mut c_void,
                1,
                1,
                2,
                head_dim,
                10000.0,
            ),
            "warmup warp34_vision_qkv_rope_attn_f16"
        )?;
    }
    warmup_ffi!(
        ffi::warp34_embedding_splice_f16(
            &ex,
            buf_c as *mut c_void,
            buf_a as *const c_void,
            reject_ids as *const i32,
            1,
            64,
        ),
        "warmup warp34_embedding_splice_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_embedding_add_f16(
            &ex,
            buf_c as *mut c_void,
            buf_a as *const c_void,
            reject_ids as *const i32,
            1,
            1,
            64,
        ),
        "warmup warp34_embedding_add_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_rms_norm_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            core::ptr::null(),
            1,
            128,
            1e-6,
        ),
        "warmup warp34_rms_norm_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_fused_add_rms_norm_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *mut c_void,
            buf_c as *const c_void,
            buf_d as *mut c_void,
            core::ptr::null(),
            1,
            128,
            1e-6,
        ),
        "warmup warp34_fused_add_rms_norm_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_fused_qk_rmsnorm_rope_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            buf_c as *const c_void,
            zero_i32 as *const i32,
            core::ptr::null(),
            buf_d as *mut c_void,
            (buf_c + 1024) as *mut c_void,
            1,
            1,
            2,
            1,
            128,
            128,
            24,
            20,
            20,
            5_000_000.0,
            1e-6,
            0.0,
        ),
        "warmup warp34_fused_qk_rmsnorm_rope_f16"
    )?;
    for is_causal in [0i32, 1i32] {
        warmup_ffi!(
            ffi::warp34_mha_fa2_d128_f16(
                &ex_vision,
                buf_a as *const c_void,
                buf_b as *const c_void,
                buf_b as *const c_void,
                buf_c as *mut c_void,
                1,
                1,
                1,
                2,
                1,
                is_causal,
            ),
            "warmup warp34_mha_fa2_d128_f16"
        )?;
    }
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
        ffi::warp34_add_inplace_f16(&ex, buf_c as *mut c_void, buf_a as *const c_void, 128),
        "warmup warp34_add_inplace_f16"
    )?;

    // 3. Qwen-Image-2.1 DiT & 3D Causal VAE kernel specializations (generic & vectorized fast paths).
    warmup_ffi!(
        ffi::warp34_qwen_image_timestep_sinusoidal_f16(
            &ex,
            reject_probs as *const f32,
            buf_c as *mut c_void,
            1,
            256,
            10000.0,
            1000.0,
        ),
        "warmup warp34_qwen_image_timestep_sinusoidal_f16"
    )?;
    for n in [7i64, 64i64] {
        warmup_ffi!(
            ffi::warp34_qwen_image_silu_f16(&ex, buf_a as *const c_void, buf_c as *mut c_void, n),
            "warmup warp34_qwen_image_silu_f16"
        )?;
        warmup_ffi!(
            ffi::warp34_qwen_image_euler_cfg_step_f16(
                &ex,
                buf_c as *mut c_void,
                buf_a as *const c_void,
                buf_b as *const c_void,
                4.0,
                -0.125,
                n,
            ),
            "warmup warp34_qwen_image_euler_cfg_step_f16"
        )?;
    }
    for hs in [66i32, 64i32] {
        warmup_ffi!(
            ffi::warp34_qwen_image_build_joint_hidden_f16(
                &ex,
                buf_a as *const c_void,
                buf_b as *const c_void,
                zero_i32 as *const i32,
                buf_c as *mut c_void,
                1,
                1,
                1,
                hs,
            ),
            "warmup warp34_qwen_image_build_joint_hidden_f16"
        )?;
    }
    for hs in [66i32, 64i32, 4096i32] {
        let had64 = i32::from((hs & 63) == 0);
        warmup_ffi!(
            ffi::warp34_qwen_image_adaln_modulate_ex_f16(
                &ex,
                buf_a as *const c_void,
                buf_b as *const c_void,
                core::ptr::null(),
                buf_c as *mut c_void,
                1,
                hs,
                hs * 4,
                0,
                1e-6,
                had64,
            ),
            "warmup warp34_qwen_image_adaln_modulate_ex_f16"
        )?;
        warmup_ffi!(
            ffi::warp34_qwen_image_gated_residual_f16(
                &ex,
                buf_c as *mut c_void,
                buf_a as *const c_void,
                buf_b as *const c_void,
                core::ptr::null(),
                1,
                hs,
                hs * 4,
                hs,
            ),
            "warmup warp34_qwen_image_gated_residual_f16"
        )?;
        warmup_ffi!(
            ffi::warp34_qwen_image_fused_gated_residual_adaln_f16(
                &ex,
                buf_c as *mut c_void,
                buf_a as *const c_void,
                buf_b as *const c_void,
                core::ptr::null(),
                hs * 4,
                hs,
                buf_b as *const c_void,
                core::ptr::null(),
                hs * 4,
                hs * 2,
                buf_d as *mut c_void,
                1,
                hs,
                1e-6,
                had64,
            ),
            "warmup warp34_qwen_image_fused_gated_residual_adaln_f16"
        )?;
    }
    warmup_ffi!(
        ffi::warp34_qwen_image_qk_rmsnorm_complex_rope_d128_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *const c_void,
            buf_c as *const c_void,
            reject_probs as *const f32,
            reject_probs as *const f32,
            buf_d as *mut c_void,
            (buf_c + 1024) as *mut c_void,
            core::ptr::null_mut(),
            1,
            2,
            0,
            1e-6,
        ),
        "warmup warp34_qwen_image_qk_rmsnorm_complex_rope_d128_f16"
    )?;
    for sp in [4i32, 16i32] {
        warmup_ffi!(
            ffi::warp34_qwen_image_vae_rms_norm_f16(
                &ex,
                buf_a as *const c_void,
                buf_b as *const c_void,
                buf_c as *mut c_void,
                8,
                sp,
                1,
            ),
            "warmup warp34_qwen_image_vae_rms_norm_f16"
        )?;
        warmup_ffi!(
            ffi::warp34_qwen_image_vae_bias_residual_f16(
                &ex,
                buf_a as *const c_void,
                buf_b as *const c_void,
                buf_c as *const c_void,
                buf_d as *mut c_void,
                8,
                sp,
                1,
            ),
            "warmup warp34_qwen_image_vae_bias_residual_f16"
        )?;
    }
    for (w_out, stride_w) in [(8i32, 1i32), (4i32, 2i32)] {
        warmup_ffi!(
            ffi::warp34_qwen_image_vae_im2col_f16(
                &ex,
                buf_a as *const c_void,
                buf_c as *mut c_void,
                4,
                8,
                8,
                3,
                3,
                1,
                1,
                1,
                stride_w,
                0,
                4,
                w_out,
            ),
            "warmup warp34_qwen_image_vae_im2col_f16"
        )?;
    }
    for w_in in [2i32, 4i32] {
        warmup_ffi!(
            ffi::warp34_qwen_image_vae_upsample2d_nearest2x_f16(
                &ex,
                buf_a as *const c_void,
                buf_c as *mut c_void,
                4,
                4,
                w_in,
            ),
            "warmup warp34_qwen_image_vae_upsample2d_nearest2x_f16"
        )?;
    }
    warmup_ffi!(
        ffi::warp34_qwen_image_vae_avg_down_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            4,
            4,
            4,
            4,
            1,
            2,
        ),
        "warmup warp34_qwen_image_vae_avg_down_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_qwen_image_vae_dup_up_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            4,
            4,
            2,
            2,
            1,
            2,
        ),
        "warmup warp34_qwen_image_vae_dup_up_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_qwen_image_vae_dup_up_scaled_f16(
            &ex,
            buf_a as *const c_void,
            buf_b as *const c_void,
            buf_c as *mut c_void,
            4,
            4,
            2,
            2,
            1,
            2,
            0.25,
        ),
        "warmup warp34_qwen_image_vae_dup_up_scaled_f16"
    )?;
    warmup_ffi!(
        ffi::warp34_qwen_image_vae_softmax_f32_to_f16(
            &ex,
            reject_probs as *const f32,
            buf_c as *mut c_void,
            4,
        ),
        "warmup warp34_qwen_image_vae_softmax_f32_to_f16"
    )?;

    dev.synchronize()
}
