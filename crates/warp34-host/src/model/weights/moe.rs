use super::*;

#[cfg(any(feature = "cuda", test))]
mod host_f16;

#[cfg(feature = "cuda")]
pub enum MoeExpertStorage {
    W2A16 {
        gate_up_packed_ptr: u64,
        gate_up_scales_ptr: u64,
        down_packed_ptr: u64,
        down_scales_ptr: u64,
        group_size: usize,
        code_offset_half: bool,
    },
    W4A16 {
        gate_up_packed_ptr: u64,
        gate_up_scales_ptr: u64,
        down_packed_ptr: u64,
        down_scales_ptr: u64,
        group_size: usize,
    },
    W4A16Zp {
        gate_up_packed_ptr: u64,
        gate_up_scales_ptr: u64,
        gate_up_qzeros_ptr: u64,
        down_packed_ptr: u64,
        down_scales_ptr: u64,
        down_qzeros_ptr: u64,
        group_size: usize,
    },
    DenseF16 {
        gate_up_ptr: u64,
        down_ptr: u64,
        // Immutable after loading; pins both device aliases for the layer lifetime.
        _mapped: Option<[crate::cuda::MappedHostBuffer; 2]>,
    },
    /// Host/VRAM tiered expert storage managed by `RankTieredMoe` (or MTP's tiered workspace).
    Tiered { layer_id: usize },
}

#[cfg(feature = "cuda")]
pub struct MoeLayerWeights {
    pub router_gate: LinearProj,
    pub experts: MoeExpertStorage,
    pub num_experts: usize,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    pub scoring_func: i32,
    pub local_moe_interm: usize,
    pub routed_input_hadamard: usize,
    pub routed_down_hadamard: usize,
    pub shared_gate_up_proj: Option<LinearProj>,
    pub shared_down_proj: Option<LinearProj>,
    pub shared_expert_gate: Option<LinearProj>,
    pub local_shared_interm: usize,
    pub routed_down_lora: Option<crate::lora::DeviceMoeLoraStack>,
}

#[cfg(feature = "cuda")]
pub enum FfnBlockWeights {
    Dense {
        gate_up_proj: LinearProj,
        down_proj: LinearProj,
    },
    Moe(Box<MoeLayerWeights>),
}

#[cfg(feature = "cuda")]
impl FfnBlockWeights {
    #[inline]
    pub fn pre_mlp_norm_targets(
        &self,
        normed_buf: u64,
        mlp_out_buf: u64,
        ex: &Warp34Exec,
        rows: usize,
        h_dim: usize,
    ) -> [u64; 2] {
        self.pre_mlp_norm_targets_with_block(normed_buf, mlp_out_buf, ex, rows, h_dim, false)
            .0
    }

    #[inline]
    pub fn pre_mlp_norm_targets_with_block(
        &self,
        normed_buf: u64,
        mlp_out_buf: u64,
        ex: &Warp34Exec,
        rows: usize,
        h_dim: usize,
        allow_h512: bool,
    ) -> ([u64; 2], usize) {
        self.pre_mlp_norm_targets_with_block_max_h(
            normed_buf,
            mlp_out_buf,
            ex,
            rows,
            h_dim,
            allow_h512,
            PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pre_mlp_norm_targets_with_block_max_h(
        &self,
        normed_buf: u64,
        mlp_out_buf: u64,
        ex: &Warp34Exec,
        rows: usize,
        h_dim: usize,
        allow_h512: bool,
        max_h: usize,
    ) -> ([u64; 2], usize) {
        if h_dim > max_h || !h_dim.is_multiple_of(HADAMARD_BLOCK_64) {
            return ([normed_buf, 0], 0);
        }
        match self {
            Self::Dense { gate_up_proj, .. } => {
                if gate_up_proj.can_fuse_h64_from_producer() {
                    ([0, normed_buf], HADAMARD_BLOCK_64)
                } else if allow_h512
                    && h_dim <= PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE
                    && h_dim.is_multiple_of(512)
                    && gate_up_proj.can_fuse_h512_from_producer()
                {
                    ([0, normed_buf], 512)
                } else if allow_h512
                    && h_dim <= PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE
                    && h_dim.is_multiple_of(1024)
                    && gate_up_proj.can_fuse_h1024_from_producer()
                {
                    ([0, normed_buf], 1024)
                } else {
                    ([normed_buf, 0], 0)
                }
            }
            Self::Moe(moe) => {
                let had_block = if moe.routed_input_hadamard == HADAMARD_BLOCK_64
                    && moe
                        .shared_gate_up_proj
                        .as_ref()
                        .is_none_or(LinearProj::can_fuse_h64_from_producer)
                {
                    HADAMARD_BLOCK_64
                } else if allow_h512
                    && h_dim <= PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE
                    && moe.routed_input_hadamard == 512
                    && h_dim.is_multiple_of(512)
                    && moe
                        .shared_gate_up_proj
                        .as_ref()
                        .is_none_or(LinearProj::can_fuse_h512_from_producer)
                {
                    512
                } else if allow_h512
                    && h_dim <= PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE
                    && moe.routed_input_hadamard == 1024
                    && h_dim.is_multiple_of(1024)
                    && moe
                        .shared_gate_up_proj
                        .as_ref()
                        .is_none_or(LinearProj::can_fuse_h1024_from_producer)
                {
                    1024
                } else {
                    return ([normed_buf, 0], 0);
                };
                match &moe.experts {
                    MoeExpertStorage::W2A16 { .. }
                    | MoeExpertStorage::W4A16 { .. }
                    | MoeExpertStorage::W4A16Zp { .. }
                        if mlp_out_buf != 0 && mlp_out_buf != normed_buf =>
                    {
                        ([normed_buf, mlp_out_buf], had_block)
                    }
                    MoeExpertStorage::Tiered { .. } => {
                        let reserved = align_up_hadamard_workspace(
                            rows.saturating_mul(h_dim).saturating_mul(FP16_ELEM_BYTES),
                        );
                        let extra_ws = moe
                            .shared_down_proj
                            .as_ref()
                            .filter(|p| {
                                !p.can_fuse_h64_from_producer()
                                    && !p.can_fuse_h512_from_producer()
                                    && !p.can_fuse_h1024_from_producer()
                            })
                            .and_then(|p| p.input_transform_workspace_bytes(rows))
                            .unwrap_or(0);
                        if ex.scratch_ptr != 0
                            && ex
                                .scratch_ptr
                                .is_multiple_of(HADAMARD_WORKSPACE_ALIGN_BYTES as u64)
                            && ex.scratch_size >= reserved.saturating_add(extra_ws)
                        {
                            ([normed_buf, ex.scratch_ptr], had_block)
                        } else {
                            ([normed_buf, 0], 0)
                        }
                    }
                    _ => ([normed_buf, 0], 0),
                }
            }
        }
    }

    /// Enqueue the loaded FFN using the model's phase-local scratch layout.
    /// Raw buffer extents, device affinity, and ordering are caller obligations;
    /// accepting u64 addresses here does not validate arbitrary allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ex: &Warp34Exec,
        cublas: &CublasHandle,
        marlin_ws_ptr: u64,
        marlin_ws_ints: usize,
        normed_buf: u64,
        mlp_out_buf: u64,
        num_tokens: usize,
        h_dim: usize,
        local_interm: usize,
        gate_up_buf: u64,
        act_buf: u64,
        moe_router_logits_buf: u64,
        moe_topk_weights_buf: u64,
        moe_topk_ids_buf: u64,
        moe_interm_buf: u64,
        moe_sh_gu_buf: u64,
        moe_sh_act_buf: u64,
        moe_sh_out_buf: u64,
        moe_sh_gate_buf: u64,
    ) -> Result<()> {
        self.forward_with_prerotated_input(
            ex,
            cublas,
            marlin_ws_ptr,
            marlin_ws_ints,
            normed_buf,
            mlp_out_buf,
            num_tokens,
            h_dim,
            local_interm,
            gate_up_buf,
            act_buf,
            moe_router_logits_buf,
            moe_topk_weights_buf,
            moe_topk_ids_buf,
            moe_interm_buf,
            moe_sh_gu_buf,
            moe_sh_act_buf,
            moe_sh_out_buf,
            moe_sh_gate_buf,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[expect(
        clippy::cognitive_complexity,
        reason = "Keep the stream-ordered FFN launches together so scratch-buffer reuse is visible."
    )]
    pub fn forward_with_prerotated_input(
        &self,
        ex: &Warp34Exec,
        cublas: &CublasHandle,
        marlin_ws_ptr: u64,
        marlin_ws_ints: usize,
        normed_buf: u64,
        mlp_out_buf: u64,
        num_tokens: usize,
        h_dim: usize,
        local_interm: usize,
        gate_up_buf: u64,
        act_buf: u64,
        moe_router_logits_buf: u64,
        moe_topk_weights_buf: u64,
        moe_topk_ids_buf: u64,
        moe_interm_buf: u64,
        moe_sh_gu_buf: u64,
        moe_sh_act_buf: u64,
        moe_sh_out_buf: u64,
        moe_sh_gate_buf: u64,
        prerotated_input_buf: u64,
    ) -> Result<()> {
        let input_prerotated = prerotated_input_buf != 0;
        let reserved_prerot = align_up_hadamard_workspace(
            num_tokens
                .saturating_mul(h_dim)
                .saturating_mul(FP16_ELEM_BYTES),
        );
        let sub_ex = if input_prerotated
            && prerotated_input_buf == ex.scratch_ptr
            && ex.scratch_size >= reserved_prerot
        {
            Warp34Exec {
                stream: ex.stream,
                scratch_ptr: ex.scratch_ptr + reserved_prerot as u64,
                scratch_size: ex.scratch_size - reserved_prerot,
                flags: ex.flags,
            }
        } else {
            *ex
        };
        let ex = &sub_ex;
        match self {
            Self::Dense {
                gate_up_proj,
                down_proj,
            } => {
                if input_prerotated {
                    gate_up_proj.forward_prerotated(
                        ex,
                        cublas,
                        marlin_ws_ptr,
                        marlin_ws_ints,
                        prerotated_input_buf,
                        gate_up_buf,
                        num_tokens,
                    )?;
                } else {
                    gate_up_proj.forward(
                        ex,
                        cublas,
                        marlin_ws_ptr,
                        marlin_ws_ints,
                        normed_buf,
                        gate_up_buf,
                        num_tokens,
                    )?;
                }
                let fuse_down_h64 = down_proj.can_fuse_h64_from_producer();
                let fuse_down_h512 = !fuse_down_h64 && down_proj.can_fuse_h512_from_producer();
                let fuse_down_h1024 =
                    !fuse_down_h64 && !fuse_down_h512 && down_proj.can_fuse_h1024_from_producer();
                let silu_fn = if fuse_down_h64 {
                    ffi::warp34_silu_and_mul_hadamard_f16
                } else if fuse_down_h512 {
                    ffi::warp34_silu_and_mul_hadamard512_f16
                } else if fuse_down_h1024 {
                    ffi::warp34_silu_and_mul_hadamard1024_f16
                } else {
                    ffi::warp34_silu_and_mul_f16
                };
                check_rc(
                    // SAFETY: the model's dense FFN phase reserves [M,2*interm]
                    // gate/up and [M,interm] activation regions. The projection
                    // precedes this launch on ex.stream; these addresses are supplied
                    // by the caller rather than capacity-checked by this method.
                    unsafe {
                        silu_fn(
                            ex,
                            gate_up_buf as *const c_void,
                            act_buf as *mut c_void,
                            core::ptr::null(),
                            num_tokens as i32,
                            local_interm as i32,
                        )
                    },
                    "warp34_silu_and_mul_f16",
                )?;
                if fuse_down_h64 || fuse_down_h512 || fuse_down_h1024 {
                    down_proj.forward_prerotated(
                        ex,
                        cublas,
                        marlin_ws_ptr,
                        marlin_ws_ints,
                        act_buf,
                        mlp_out_buf,
                        num_tokens,
                    )
                } else {
                    down_proj.forward(
                        ex,
                        cublas,
                        marlin_ws_ptr,
                        marlin_ws_ints,
                        act_buf,
                        mlp_out_buf,
                        num_tokens,
                    )
                }
            }
            Self::Moe(moe) => {
                let fused_dual_small_n = match (
                    &moe.router_gate,
                    &moe.shared_expert_gate,
                    moe.shared_gate_up_proj.is_some() && moe.shared_down_proj.is_some(),
                ) {
                    (
                        LinearProj::DenseF16 {
                            weight_ptr: w0,
                            size_n: n0,
                            size_k: k0,
                        },
                        Some(LinearProj::DenseF16 {
                            weight_ptr: w1,
                            size_n: n1,
                            size_k: k1,
                        }),
                        true,
                        // `n0 <= 256` runs across all `num_tokens`; `256 < n0 <= 512` (512-expert router)
                        // runs for decode and speculative verify (`num_tokens <= 16`) so `M = 1` and
                        // `M <= 16` verify are 0-ULP identical while `m > 16` prefill uses Tensor Cores.
                    ) if (*n0 <= SMALL_N_GEMM_ALWAYS_MAX_N
                        || (*n0 <= SMALL_N_GEMM_ROUTER_512_MAX_N
                            && num_tokens <= SMALL_N_GEMM_DECODE_MAX_M))
                        && *n1 <= SMALL_N_GEMM_ALWAYS_MAX_N
                        && *k0 == *k1
                        && k0.is_multiple_of(SMALL_N_GEMM_K_ALIGN) =>
                    {
                        Some((*w0, *n0, *w1, *n1, *k0))
                    }
                    _ => None,
                };
                if let Some((w0, n0, w1, n1, k)) = fused_dual_small_n {
                    check_rc(
                        // SAFETY: the match checked both small-N geometries and
                        // equal K. Router/shared-gate weights come from upload;
                        // model scratch provides separate router and gate outputs.
                        unsafe {
                            ffi::warp34_small_n_gemm_dual_f16(
                                ex,
                                normed_buf as *const c_void,
                                w0 as *const c_void,
                                moe_router_logits_buf as *mut c_void,
                                n0 as i32,
                                w1 as *const c_void,
                                moe_sh_gate_buf as *mut c_void,
                                n1 as i32,
                                num_tokens as i32,
                                k as i32,
                            )
                        },
                        "warp34_small_n_gemm_dual_f16",
                    )?;
                } else {
                    moe.router_gate.forward(
                        ex,
                        cublas,
                        marlin_ws_ptr,
                        marlin_ws_ints,
                        normed_buf,
                        moe_router_logits_buf,
                        num_tokens,
                    )?;
                    if moe.shared_gate_up_proj.is_some()
                        && moe.shared_down_proj.is_some()
                        && let Some(sh_gate) = &moe.shared_expert_gate
                    {
                        sh_gate.forward(
                            ex,
                            cublas,
                            marlin_ws_ptr,
                            marlin_ws_ints,
                            normed_buf,
                            moe_sh_gate_buf,
                            num_tokens,
                        )?;
                    }
                }
                check_rc(
                    // SAFETY: router projection precedes this on ex.stream.
                    // The model scratch layout reserves M*experts FP16 logits and
                    // M*top_k FP32 weights/i32 IDs for the loaded MoE geometry.
                    unsafe {
                        ffi::warp34_moe_topk_router_f16(
                            ex,
                            moe_router_logits_buf as *const c_void,
                            moe_topk_weights_buf as *mut f32,
                            moe_topk_ids_buf as *mut i32,
                            num_tokens as i32,
                            moe.num_experts as i32,
                            moe.top_k as i32,
                            i32::from(moe.norm_topk_prob),
                            moe.scoring_func,
                        )
                    },
                    "warp34_moe_topk_router_f16",
                )?;

                let fuse_shared_and_routed_in_hadamard = !input_prerotated
                    && moe.routed_input_hadamard > 0
                    && h_dim.is_multiple_of(moe.routed_input_hadamard)
                    && moe.shared_gate_up_proj.as_ref().is_some_and(|p| {
                        p.can_fuse_hadamard_from_producer(moe.routed_input_hadamard)
                    });
                if fuse_shared_and_routed_in_hadamard {
                    check_rc(
                        // SAFETY: `normed_buf` holds `num_tokens * h_dim` FP16 elements with `h_dim`
                        // divisible by `moe.routed_input_hadamard`; router_gate and shared_expert_gate have
                        // already consumed the unrotated input on `ex.stream`.
                        unsafe {
                            ffi::warp34_block_hadamard_inplace_f16(
                                ex,
                                normed_buf as *mut c_void,
                                num_tokens as i32,
                                h_dim as i32,
                                moe.routed_input_hadamard as i32,
                            )
                        },
                        "warp34_block_hadamard_inplace_f16 (moe shared+routed input)",
                    )?;
                }
                let rotated_input_buf = if input_prerotated {
                    prerotated_input_buf
                } else {
                    normed_buf
                };

                let (sh_out_ptr, sh_gate_ptr) = if let (Some(sh_gu), Some(sh_dn)) =
                    (&moe.shared_gate_up_proj, &moe.shared_down_proj)
                {
                    if input_prerotated || fuse_shared_and_routed_in_hadamard {
                        sh_gu.forward_prerotated(
                            ex,
                            cublas,
                            marlin_ws_ptr,
                            marlin_ws_ints,
                            rotated_input_buf,
                            moe_sh_gu_buf,
                            num_tokens,
                        )?;
                    } else {
                        sh_gu.forward(
                            ex,
                            cublas,
                            marlin_ws_ptr,
                            marlin_ws_ints,
                            normed_buf,
                            moe_sh_gu_buf,
                            num_tokens,
                        )?;
                    }
                    let fuse_sh_down_h64 = sh_dn.can_fuse_h64_from_producer();
                    let fuse_sh_down_h512 =
                        !fuse_sh_down_h64 && sh_dn.can_fuse_h512_from_producer();
                    let fuse_sh_down_h1024 = !fuse_sh_down_h64
                        && !fuse_sh_down_h512
                        && sh_dn.can_fuse_h1024_from_producer();
                    let sh_silu_fn = if fuse_sh_down_h64 {
                        ffi::warp34_silu_and_mul_hadamard_f16
                    } else if fuse_sh_down_h512 {
                        ffi::warp34_silu_and_mul_hadamard512_f16
                    } else if fuse_sh_down_h1024 {
                        ffi::warp34_silu_and_mul_hadamard1024_f16
                    } else {
                        ffi::warp34_silu_and_mul_f16
                    };
                    check_rc(
                        // SAFETY: the shared projection just produced [M,2*shared]
                        // gate/up; model scratch reserves [M,shared] activation.
                        // Both regions are distinct within the FFN phase.
                        unsafe {
                            sh_silu_fn(
                                ex,
                                moe_sh_gu_buf as *const c_void,
                                moe_sh_act_buf as *mut c_void,
                                core::ptr::null(),
                                num_tokens as i32,
                                moe.local_shared_interm as i32,
                            )
                        },
                        "warp34_silu_and_mul_f16 (shared_expert)",
                    )?;
                    if fuse_sh_down_h64 || fuse_sh_down_h512 || fuse_sh_down_h1024 {
                        sh_dn.forward_prerotated(
                            ex,
                            cublas,
                            marlin_ws_ptr,
                            marlin_ws_ints,
                            moe_sh_act_buf,
                            moe_sh_out_buf,
                            num_tokens,
                        )?;
                    } else {
                        sh_dn.forward(
                            ex,
                            cublas,
                            marlin_ws_ptr,
                            marlin_ws_ints,
                            moe_sh_act_buf,
                            moe_sh_out_buf,
                            num_tokens,
                        )?;
                    }
                    let sg_ptr = if moe.shared_expert_gate.is_some() {
                        moe_sh_gate_buf as *const c_void
                    } else {
                        core::ptr::null()
                    };
                    (moe_sh_out_buf as *const c_void, sg_ptr)
                } else {
                    (core::ptr::null(), core::ptr::null())
                };

                if moe.routed_input_hadamard > 0
                    && !input_prerotated
                    && !fuse_shared_and_routed_in_hadamard
                {
                    check_rc(
                        // SAFETY: `normed_buf` holds `num_tokens * h_dim` FP16 elements with `h_dim`
                        // divisible by `moe.routed_input_hadamard`; router_gate, shared_expert_gate,
                        // and shared_gate_up_proj have already consumed the unrotated input on `ex.stream`.
                        unsafe {
                            ffi::warp34_block_hadamard_inplace_f16(
                                ex,
                                normed_buf as *mut c_void,
                                num_tokens as i32,
                                h_dim as i32,
                                moe.routed_input_hadamard as i32,
                            )
                        },
                        "warp34_block_hadamard_inplace_f16 (moe routed input)",
                    )?;
                }

                match &moe.experts {
                    MoeExpertStorage::W2A16 {
                        gate_up_packed_ptr,
                        gate_up_scales_ptr,
                        down_packed_ptr,
                        down_scales_ptr,
                        group_size,
                        code_offset_half,
                    } => {
                        type MoeW2MlpExFn = unsafe extern "C" fn(
                            *const ffi::Warp34Exec,
                            *const c_void,
                            *const u32,
                            *const c_void,
                            *const u32,
                            *const c_void,
                            *const i32,
                            *const f32,
                            *const c_void,
                            *const c_void,
                            *mut c_void,
                            *mut c_void,
                            i32,
                            i32,
                            i32,
                            i32,
                            i32,
                            i32,
                            i32,
                        ) -> i32;
                        let (moe_fn, label): (MoeW2MlpExFn, &str) = if *code_offset_half {
                            (
                                ffi::warp34_moe_w2a16_sym_mlp_ex_f16,
                                "warp34_moe_w2a16_sym_mlp_ex_f16",
                            )
                        } else {
                            (
                                ffi::warp34_moe_w2a16_mlp_ex_f16,
                                "warp34_moe_w2a16_mlp_ex_f16",
                            )
                        };
                        check_rc(
                            // SAFETY: loader stores expert-major packed U2B2 weights and
                            // FP16 scales with the loaded group size. Top-k buffers were
                            // produced above; model scratch reserves routed intermediate
                            // and output rows. Shared inputs are null when absent.
                            unsafe {
                                moe_fn(
                                    ex,
                                    rotated_input_buf as *const c_void,
                                    *gate_up_packed_ptr as *const u32,
                                    *gate_up_scales_ptr as *const c_void,
                                    *down_packed_ptr as *const u32,
                                    *down_scales_ptr as *const c_void,
                                    moe_topk_ids_buf as *const i32,
                                    moe_topk_weights_buf as *const f32,
                                    sh_out_ptr,
                                    sh_gate_ptr,
                                    moe_interm_buf as *mut c_void,
                                    mlp_out_buf as *mut c_void,
                                    num_tokens as i32,
                                    moe.top_k as i32,
                                    moe.num_experts as i32,
                                    moe.local_moe_interm as i32,
                                    h_dim as i32,
                                    *group_size as i32,
                                    moe.routed_down_hadamard as i32,
                                )
                            },
                            label,
                        )
                    }
                    MoeExpertStorage::W4A16 {
                        gate_up_packed_ptr,
                        gate_up_scales_ptr,
                        down_packed_ptr,
                        down_scales_ptr,
                        group_size,
                    } => check_rc(
                        // SAFETY: loader stores expert-major packed U4 weights and
                        // FP16 scales with the loaded group size. Top-k buffers were
                        // produced above; model scratch reserves routed intermediate
                        // and output rows. Shared inputs are null when absent.
                        unsafe {
                            ffi::warp34_moe_w4a16_mlp_ex_f16(
                                ex,
                                rotated_input_buf as *const c_void,
                                *gate_up_packed_ptr as *const u32,
                                *gate_up_scales_ptr as *const c_void,
                                *down_packed_ptr as *const u32,
                                *down_scales_ptr as *const c_void,
                                moe_topk_ids_buf as *const i32,
                                moe_topk_weights_buf as *const f32,
                                sh_out_ptr,
                                sh_gate_ptr,
                                moe_interm_buf as *mut c_void,
                                mlp_out_buf as *mut c_void,
                                num_tokens as i32,
                                moe.top_k as i32,
                                moe.num_experts as i32,
                                moe.local_moe_interm as i32,
                                h_dim as i32,
                                *group_size as i32,
                                moe.routed_down_hadamard as i32,
                            )
                        },
                        "warp34_moe_w4a16_mlp_ex_f16",
                    ),
                    MoeExpertStorage::W4A16Zp {
                        gate_up_packed_ptr,
                        gate_up_scales_ptr,
                        gate_up_qzeros_ptr,
                        down_packed_ptr,
                        down_scales_ptr,
                        down_qzeros_ptr,
                        group_size,
                    } => check_rc(
                        // SAFETY: expert-major U4 weights/scales/zero points use
                        // the same loaded geometry. Router outputs and shared inputs
                        // precede this on ex.stream; model scratch supplies separate
                        // routed intermediates/output, with null shared inputs allowed.
                        unsafe {
                            ffi::warp34_moe_w4a16_mlp_zp_ex_f16(
                                ex,
                                rotated_input_buf as *const c_void,
                                *gate_up_packed_ptr as *const u32,
                                *gate_up_scales_ptr as *const c_void,
                                *gate_up_qzeros_ptr as *const u32,
                                *down_packed_ptr as *const u32,
                                *down_scales_ptr as *const c_void,
                                *down_qzeros_ptr as *const u32,
                                moe_topk_ids_buf as *const i32,
                                moe_topk_weights_buf as *const f32,
                                sh_out_ptr,
                                sh_gate_ptr,
                                moe_interm_buf as *mut c_void,
                                mlp_out_buf as *mut c_void,
                                num_tokens as i32,
                                moe.top_k as i32,
                                moe.num_experts as i32,
                                moe.local_moe_interm as i32,
                                h_dim as i32,
                                *group_size as i32,
                                moe.routed_down_hadamard as i32,
                            )
                        },
                        "warp34_moe_w4a16_mlp_zp_ex_f16",
                    ),
                    MoeExpertStorage::DenseF16 {
                        gate_up_ptr,
                        down_ptr,
                        ..
                    } => {
                        check_rc(
                            // SAFETY: dense expert weights are uploaded with this
                            // expert/intermediate/hidden geometry. Router IDs select
                            // experts; model scratch provides M*top_k*interm FP16
                            // intermediates distinct from the normalized input.
                            unsafe {
                                ffi::warp34_moe_f16_gate_up_silu(
                                    ex,
                                    normed_buf as *const c_void,
                                    *gate_up_ptr as *const c_void,
                                    moe_topk_ids_buf as *const i32,
                                    moe_interm_buf as *mut c_void,
                                    num_tokens as i32,
                                    moe.top_k as i32,
                                    moe.num_experts as i32,
                                    moe.local_moe_interm as i32,
                                    h_dim as i32,
                                )
                            },
                            "warp34_moe_f16_gate_up_silu",
                        )?;
                        if moe.routed_down_hadamard > 0 {
                            check_rc(
                                // SAFETY: `moe_interm_buf` holds `num_tokens * moe.top_k * moe.local_moe_interm`
                                // FP16 elements with `local_moe_interm` divisible by `moe.routed_down_hadamard`.
                                unsafe {
                                    ffi::warp34_block_hadamard_inplace_f16(
                                        ex,
                                        moe_interm_buf as *mut c_void,
                                        (num_tokens * moe.top_k) as i32,
                                        moe.local_moe_interm as i32,
                                        moe.routed_down_hadamard as i32,
                                    )
                                },
                                "warp34_block_hadamard_inplace_f16 (moe dense down)",
                            )?;
                        }
                        check_rc(
                            // SAFETY: gate/up above produced routed intermediates;
                            // down weights use the matching expert geometry and
                            // output is M*h_dim FP16 in the model scratch layout.
                            // Same-stream ordering preserves router/shared inputs.
                            unsafe {
                                ffi::warp34_moe_f16_down_accum(
                                    ex,
                                    moe_interm_buf as *const c_void,
                                    *down_ptr as *const c_void,
                                    moe_topk_ids_buf as *const i32,
                                    moe_topk_weights_buf as *const f32,
                                    sh_out_ptr,
                                    sh_gate_ptr,
                                    mlp_out_buf as *mut c_void,
                                    num_tokens as i32,
                                    moe.top_k as i32,
                                    moe.num_experts as i32,
                                    h_dim as i32,
                                    moe.local_moe_interm as i32,
                                )
                            },
                            "warp34_moe_f16_down_accum",
                        )
                    }
                    MoeExpertStorage::Tiered { .. } => Ok(()),
                }?;
                if !matches!(moe.experts, MoeExpertStorage::Tiered { .. })
                    && let Some(routed_lora) = &moe.routed_down_lora
                {
                    routed_lora.forward(
                        ex,
                        moe_interm_buf,
                        mlp_out_buf,
                        moe_topk_ids_buf,
                        moe_topk_weights_buf,
                        num_tokens,
                        moe.top_k,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Executes the host/VRAM tiered MoE dispatch when `self` is a tiered `FfnBlockWeights::Moe`;
    /// no-op for `Dense` and VRAM-resident `Moe`.
    /// Executes a tiered MoE FFN layer while overlapping `shared_expert` (`gate_up -> SiLU -> down`)
    /// behind `warp34_moe_hybrid_submit_and_pull` so CPU `eval_expert_vnni` wakes immediately
    /// after `warp34_moe_topk_router_f16`. Falls back to sequential execution for non-tiered FFNs
    /// or mixed-Hadamard layouts where `normed_buf` must be rotated after `shared_gate_up_proj`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_and_execute_tiered_overlapped(
        &self,
        tiered_moe: Option<&mut crate::moe_offload::RankTieredMoe>,
        ex: &ffi::Warp34Exec,
        stream: &CudaStream,
        is_capturing_graph: bool,
        cublas: &CublasHandle,
        marlin_ws_ptr: u64,
        marlin_ws_ints: usize,
        normed_buf: u64,
        mlp_out_buf: u64,
        num_tokens: usize,
        h_dim: usize,
        interm: usize,
        gate_up_buf: u64,
        mlp_act_buf: u64,
        moe_router_logits_buf: u64,
        moe_topk_weights_buf: u64,
        moe_topk_ids_buf: u64,
        moe_interm_buf: u64,
        moe_sh_gu_buf: u64,
        moe_sh_act_buf: u64,
        moe_sh_out_buf: u64,
        moe_sh_gate_buf: u64,
        prerotated_input_buf: u64,
    ) -> Result<()> {
        let input_prerotated = prerotated_input_buf != 0;
        let can_defer_shared = (num_tokens
            <= crate::moe_offload::TIERED_MOE_CPU_BRIDGE_MAX_DECODE_TOKENS
            || (!is_capturing_graph && num_tokens <= 40))
            && match self {
                Self::Moe(moe) => {
                    matches!(moe.experts, MoeExpertStorage::Tiered { .. })
                        && (input_prerotated
                            || moe.routed_input_hadamard == 0
                            || (moe.routed_input_hadamard > 0
                                && h_dim.is_multiple_of(moe.routed_input_hadamard)
                                && moe.shared_gate_up_proj.as_ref().is_some_and(|p| {
                                    p.can_fuse_hadamard_from_producer(moe.routed_input_hadamard)
                                })))
                }
                Self::Dense { .. } => false,
            };
        if !can_defer_shared {
            self.forward_with_prerotated_input(
                ex,
                cublas,
                marlin_ws_ptr,
                marlin_ws_ints,
                normed_buf,
                mlp_out_buf,
                num_tokens,
                h_dim,
                interm,
                gate_up_buf,
                mlp_act_buf,
                moe_router_logits_buf,
                moe_topk_weights_buf,
                moe_topk_ids_buf,
                moe_interm_buf,
                moe_sh_gu_buf,
                moe_sh_act_buf,
                moe_sh_out_buf,
                moe_sh_gate_buf,
                prerotated_input_buf,
            )?;
            return self.execute_tiered(
                tiered_moe,
                ex,
                stream,
                is_capturing_graph,
                if input_prerotated {
                    prerotated_input_buf
                } else {
                    normed_buf
                },
                [
                    moe_topk_ids_buf,
                    moe_topk_weights_buf,
                    moe_sh_out_buf,
                    moe_sh_gate_buf,
                    mlp_out_buf,
                ],
                num_tokens,
            );
        }

        let Self::Moe(moe) = self else {
            unreachable!();
        };
        let MoeExpertStorage::Tiered { layer_id } = moe.experts else {
            unreachable!();
        };
        let reserved_prerot = align_up_hadamard_workspace(
            num_tokens
                .saturating_mul(h_dim)
                .saturating_mul(FP16_ELEM_BYTES),
        );
        let sub_ex = if input_prerotated
            && prerotated_input_buf == ex.scratch_ptr
            && ex.scratch_size >= reserved_prerot
        {
            Warp34Exec {
                stream: ex.stream,
                scratch_ptr: ex.scratch_ptr + reserved_prerot as u64,
                scratch_size: ex.scratch_size - reserved_prerot,
                flags: ex.flags,
            }
        } else {
            *ex
        };
        let ex = &sub_ex;
        let dual_router_sh_gate = match (
            &moe.router_gate,
            moe.shared_gate_up_proj
                .as_ref()
                .zip(moe.shared_down_proj.as_ref()),
            &moe.shared_expert_gate,
            num_tokens <= 16,
        ) {
            (
                LinearProj::DenseF16 {
                    weight_ptr: w0,
                    size_n: n0,
                    size_k: k0,
                },
                Some(_),
                Some(LinearProj::DenseF16 {
                    weight_ptr: w1,
                    size_n: n1,
                    size_k: k1,
                }),
                true,
            ) if *n0 <= SMALL_N_GEMM_ROUTER_512_MAX_N
                && *n1 <= SMALL_N_GEMM_ALWAYS_MAX_N
                && *k0 == *k1
                && k0.is_multiple_of(SMALL_N_GEMM_K_ALIGN) =>
            {
                Some((*w0, *n0, *w1, *n1, *k0))
            }
            _ => None,
        };
        if let Some((w0, n0, w1, n1, k)) = dual_router_sh_gate {
            check_rc(
                // SAFETY: `normed_buf` holds `[num_tokens, k]` FP16 inputs and scratch reserves
                // disjoint `moe_router_logits_buf` / `moe_sh_gate_buf` outputs.
                unsafe {
                    ffi::warp34_small_n_gemm_dual_f16(
                        ex,
                        normed_buf as *const c_void,
                        w0 as *const c_void,
                        moe_router_logits_buf as *mut c_void,
                        n0 as i32,
                        w1 as *const c_void,
                        moe_sh_gate_buf as *mut c_void,
                        n1 as i32,
                        num_tokens as i32,
                        k as i32,
                    )
                },
                "warp34_small_n_gemm_dual_f16",
            )?;
        } else {
            moe.router_gate.forward(
                ex,
                cublas,
                marlin_ws_ptr,
                marlin_ws_ints,
                normed_buf,
                moe_router_logits_buf,
                num_tokens,
            )?;
            if moe.shared_gate_up_proj.is_some()
                && moe.shared_down_proj.is_some()
                && let Some(sh_gate) = &moe.shared_expert_gate
            {
                sh_gate.forward(
                    ex,
                    cublas,
                    marlin_ws_ptr,
                    marlin_ws_ints,
                    normed_buf,
                    moe_sh_gate_buf,
                    num_tokens,
                )?;
            }
        }
        check_rc(
            // SAFETY: router projection precedes this on `ex.stream`.
            unsafe {
                ffi::warp34_moe_topk_router_f16(
                    ex,
                    moe_router_logits_buf as *const c_void,
                    moe_topk_weights_buf as *mut f32,
                    moe_topk_ids_buf as *mut i32,
                    num_tokens as i32,
                    moe.num_experts as i32,
                    moe.top_k as i32,
                    i32::from(moe.norm_topk_prob),
                    moe.scoring_func,
                )
            },
            "warp34_moe_topk_router_f16",
        )?;
        let fuse_shared_and_routed_in_hadamard = !input_prerotated
            && moe.routed_input_hadamard > 0
            && h_dim.is_multiple_of(moe.routed_input_hadamard)
            && moe
                .shared_gate_up_proj
                .as_ref()
                .is_some_and(|p| p.can_fuse_hadamard_from_producer(moe.routed_input_hadamard));
        if fuse_shared_and_routed_in_hadamard {
            check_rc(
                // SAFETY: `normed_buf` holds `num_tokens * h_dim` FP16 elements.
                unsafe {
                    ffi::warp34_block_hadamard_inplace_f16(
                        ex,
                        normed_buf as *mut c_void,
                        num_tokens as i32,
                        h_dim as i32,
                        moe.routed_input_hadamard as i32,
                    )
                },
                "warp34_block_hadamard_inplace_f16 (moe shared+routed input)",
            )?;
        }
        let rotated_input_buf = if input_prerotated {
            prerotated_input_buf
        } else {
            normed_buf
        };
        let sh_out_ptr = if moe.shared_down_proj.is_some() {
            moe_sh_out_buf
        } else {
            0
        };
        let sh_gate_ptr = if moe.shared_expert_gate.is_some() {
            moe_sh_gate_buf
        } else {
            0
        };
        let tmoe_engine =
            tiered_moe.ok_or_else(|| loader_err("missing RankTieredMoe for tiered MoE layer"))?;
        let mut run_shared = |_s: &CudaStream| -> Result<()> {
            if let (Some(sh_gu), Some(sh_dn)) = (&moe.shared_gate_up_proj, &moe.shared_down_proj) {
                if input_prerotated || fuse_shared_and_routed_in_hadamard {
                    sh_gu.forward_prerotated(
                        ex,
                        cublas,
                        marlin_ws_ptr,
                        marlin_ws_ints,
                        rotated_input_buf,
                        moe_sh_gu_buf,
                        num_tokens,
                    )?;
                } else {
                    sh_gu.forward(
                        ex,
                        cublas,
                        marlin_ws_ptr,
                        marlin_ws_ints,
                        normed_buf,
                        moe_sh_gu_buf,
                        num_tokens,
                    )?;
                }
                let fuse_sh_down_h64 = sh_dn.can_fuse_h64_from_producer();
                let fuse_sh_down_h512 = !fuse_sh_down_h64 && sh_dn.can_fuse_h512_from_producer();
                let fuse_sh_down_h1024 =
                    !fuse_sh_down_h64 && !fuse_sh_down_h512 && sh_dn.can_fuse_h1024_from_producer();
                let sh_silu_fn = if fuse_sh_down_h64 {
                    ffi::warp34_silu_and_mul_hadamard_f16
                } else if fuse_sh_down_h512 {
                    ffi::warp34_silu_and_mul_hadamard512_f16
                } else if fuse_sh_down_h1024 {
                    ffi::warp34_silu_and_mul_hadamard1024_f16
                } else {
                    ffi::warp34_silu_and_mul_f16
                };
                check_rc(
                    // SAFETY: `moe_sh_gu_buf` and `moe_sh_act_buf` are disjoint FFN scratch buffers.
                    unsafe {
                        sh_silu_fn(
                            ex,
                            moe_sh_gu_buf as *const c_void,
                            moe_sh_act_buf as *mut c_void,
                            core::ptr::null(),
                            num_tokens as i32,
                            moe.local_shared_interm as i32,
                        )
                    },
                    "warp34_silu_and_mul_f16 (shared_expert)",
                )?;
                if fuse_sh_down_h64 || fuse_sh_down_h512 || fuse_sh_down_h1024 {
                    sh_dn.forward_prerotated(
                        ex,
                        cublas,
                        marlin_ws_ptr,
                        marlin_ws_ints,
                        moe_sh_act_buf,
                        moe_sh_out_buf,
                        num_tokens,
                    )?;
                } else {
                    sh_dn.forward(
                        ex,
                        cublas,
                        marlin_ws_ptr,
                        marlin_ws_ints,
                        moe_sh_act_buf,
                        moe_sh_out_buf,
                        num_tokens,
                    )?;
                }
            }
            Ok(())
        };
        tmoe_engine.execute_layer_auto_with_hook(
            stream,
            is_capturing_graph,
            layer_id,
            rotated_input_buf,
            moe_topk_ids_buf,
            moe_topk_weights_buf,
            sh_out_ptr,
            sh_gate_ptr,
            mlp_out_buf,
            num_tokens,
            moe.top_k,
            Some(&mut run_shared),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_tiered(
        &self,
        tiered_moe: Option<&mut crate::moe_offload::RankTieredMoe>,
        ex: &ffi::Warp34Exec,
        stream: &CudaStream,
        is_capturing_graph: bool,
        normed_buf: u64,
        [
            moe_topk_ids_buf,
            moe_topk_weights_buf,
            moe_sh_out_buf,
            moe_sh_gate_buf,
            mlp_out_buf,
        ]: [u64; 5],
        num_tokens: usize,
    ) -> Result<()> {
        let Self::Moe(moe) = self else {
            return Ok(());
        };
        let MoeExpertStorage::Tiered { layer_id } = moe.experts else {
            return Ok(());
        };
        let tmoe_engine =
            tiered_moe.ok_or_else(|| loader_err("missing RankTieredMoe for tiered MoE layer"))?;
        let sh_out_ptr = if moe.shared_down_proj.is_some() {
            moe_sh_out_buf
        } else {
            0
        };
        let sh_gate_ptr = if moe.shared_expert_gate.is_some() {
            moe_sh_gate_buf
        } else {
            0
        };
        let mut ext_ptr = ex.scratch_ptr;
        let mut ext_size = ex.scratch_size;
        let x_bytes = (num_tokens * tmoe_engine.stores[layer_id].layout().hidden * 2) as u64;
        if normed_buf != 0 && normed_buf >= ext_ptr && normed_buf < ext_ptr + ext_size as u64 {
            let after_x = (normed_buf + x_bytes + 255) & !255u64;
            let end_cap = ext_ptr + ext_size as u64;
            if after_x < end_cap {
                ext_ptr = after_x;
                ext_size = (end_cap - after_x) as usize;
            } else {
                ext_ptr = 0;
                ext_size = 0;
            }
        }
        tmoe_engine.ws.external_scratch = (ext_ptr, ext_size);
        let res = tmoe_engine.execute_layer_auto(
            stream,
            is_capturing_graph,
            layer_id,
            normed_buf,
            moe_topk_ids_buf,
            moe_topk_weights_buf,
            sh_out_ptr,
            sh_gate_ptr,
            mlp_out_buf,
            num_tokens,
            moe.top_k,
        );
        tmoe_engine.ws.external_scratch = (0, 0);
        res
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn load_moe_layer_weights(
    archive: &SafetensorsArchive,
    cfg: &ModelConfig,
    tiered_layer_id: Option<usize>,
    pfx: &str,
    [rank, tp_size]: [usize; 2],
    weight_arena: &mut DeviceArena,
    (stream, upload_ring): (&CudaStream, &mut crate::cuda::PinnedUploadRing),
) -> Result<MoeLayerWeights> {
    if rank >= tp_size {
        return Err(loader_err("invalid MoE tensor-parallel rank"));
    }
    let raw_router = RawLinearHost::load(archive, &format!("{pfx}.mlp.gate"), &cfg.quant)?;
    let router_gate = raw_router.upload_pipelined(weight_arena, stream, upload_ring)?;

    let full_interm = cfg.moe_intermediate_size;
    if tiered_layer_id.is_none() && !full_interm.is_multiple_of(tp_size) {
        return Err(loader_err_msg(format!(
            "moe_intermediate_size {full_interm} is not divisible by TP={tp_size}"
        )));
    }
    // Tiered MoE partitions expert IDs across EP ranks, preserving full `moe_intermediate_size` per expert.
    let local_moe_interm = if tiered_layer_id.is_some() {
        full_interm
    } else {
        full_interm / tp_size
    };
    let num_exp = cfg.num_experts;
    let top_k = cfg.num_experts_per_tok.max(1);
    let scoring_func = i32::from(cfg.scoring_func.eq_ignore_ascii_case("sigmoid"));
    let h = cfg.hidden_size;

    let fused_gu_key = archive
        .resolve_name(&format!("{pfx}.mlp.experts.gate_up_proj"))
        .or_else(|| archive.resolve_name(&format!("{pfx}.mlp.experts.gate_up_proj.weight")));
    let fused_dn_key = archive
        .resolve_name(&format!("{pfx}.mlp.experts.down_proj"))
        .or_else(|| archive.resolve_name(&format!("{pfx}.mlp.experts.down_proj.weight")));

    if cfg.uses_host_f16_experts()
        && (tiered_layer_id.is_some() || fused_gu_key.is_none() || fused_dn_key.is_none())
    {
        return Err(loader_err_msg(format!(
            "mapped FP16 experts require non-tiered fused gate_up_proj and down_proj at '{pfx}'"
        )));
    }

    let resolve_expert0_hadamard_blocks = || -> Result<(usize, usize)> {
        let resolve_proj = |proj: &str, k_dim: usize| -> Result<usize> {
            let cand = format!("{pfx}.mlp.experts.0.{proj}");
            let name = ["weight_packed", "qweight", "weight"]
                .into_iter()
                .find_map(|suffix| {
                    archive
                        .resolve_name(&format!("{cand}.{suffix}"))
                        .and_then(|s| s.strip_suffix(&format!(".{suffix}")).map(str::to_owned))
                })
                .unwrap_or(cand);
            let (b, signs) = match cfg
                .quant
                .input_hadamard_with_signs(&name)
                .map_err(|e| loader_err_msg(e.to_string()))?
            {
                Some((b, signs)) => (b, signs),
                None => (0, None),
            };
            if signs.is_some() {
                return Err(loader_err_msg(format!(
                    "signed Hadamard pre-signs are not supported on routed MoE expert '{name}'"
                )));
            }
            if !is_valid_hadamard_block_for_dim(b, k_dim) {
                return Err(loader_err_msg(format!(
                    "invalid MoE Hadamard block_size={b} for K={k_dim} at '{name}'"
                )));
            }
            Ok(b)
        };
        let gate_had = resolve_proj("gate_proj", h)?;
        let up_had = resolve_proj("up_proj", h)?;
        if gate_had != up_had {
            return Err(loader_err_msg(format!(
                "mismatched Hadamard block sizes on MoE gate_proj ({gate_had}) vs up_proj ({up_had}) at '{pfx}'"
            )));
        }
        let down_had = resolve_proj("down_proj", local_moe_interm)?;
        if !matches!(down_had, 0 | 16 | 64 | 128 | 512) {
            return Err(loader_err_msg(format!(
                "unsupported routed MoE down_proj Hadamard block_size={down_had} at '{pfx}' (supported: 0, 16, 64, 128, 512)"
            )));
        }
        Ok((gate_had, down_had))
    };

    let (experts, routed_input_hadamard, routed_down_hadamard) = if let Some(layer_id) =
        tiered_layer_id
    {
        let (gate_had, down_had) = resolve_expert0_hadamard_blocks()?;
        (MoeExpertStorage::Tiered { layer_id }, gate_had, down_had)
    } else if let (Some(gu_key), Some(dn_key)) = (fused_gu_key, fused_dn_key) {
        if archive
            .resolve_name(&format!("{pfx}.mlp.experts.gate_up_proj_scale_inv"))
            .is_some()
            || archive
                .resolve_name(&format!("{pfx}.mlp.experts.gate_up_proj.weight_scale"))
                .is_some()
            || archive
                .resolve_name(&format!("{pfx}.mlp.experts.gate_up_proj.weight_scale_inv"))
                .is_some()
        {
            return Err(loader_err_msg(format!(
                "unsupported FP8 fused MoE expert tensor '{gu_key}' (warp34 sm_86/sm_89 spine requires W4A16 or BF16/FP16 MoE)"
            )));
        }
        let gu_info = archive
            .tensor_info(&gu_key)
            .map_err(|e| loader_err_msg(format!("tensor_info fused experts.gate_up_proj: {e}")))?;
        let dn_info = archive
            .tensor_info(&dn_key)
            .map_err(|e| loader_err_msg(format!("tensor_info fused experts.down_proj: {e}")))?;
        let gate_up_rows = full_interm
            .checked_mul(2)
            .ok_or_else(|| loader_err("fused MoE gate/up dimension overflow"))?;
        if gu_info.shape.as_slice() != [num_exp, gate_up_rows, h]
            || dn_info.shape.as_slice() != [num_exp, h, full_interm]
        {
            return Err(loader_err_msg(format!(
                "unexpected fused 3D MoE expert shapes on '{pfx}': gate_up_proj={:?}, down_proj={:?}",
                gu_info.shape, dn_info.shape
            )));
        }
        if cfg.uses_host_f16_experts() {
            let width = full_interm
                .checked_mul(h)
                .ok_or_else(|| loader_err("gate/up stripe overflow"))?;
            let gu_rows = num_exp
                .checked_mul(2)
                .ok_or_else(|| loader_err("gate/up rows overflow"))?;
            let dn_rows = num_exp
                .checked_mul(h)
                .ok_or_else(|| loader_err("down rows overflow"))?;
            let gu = host_f16::load(archive, gu_info, gu_rows, width, rank, tp_size)?;
            let dn = host_f16::load(archive, dn_info, dn_rows, full_interm, rank, tp_size)?;
            (
                MoeExpertStorage::DenseF16 {
                    gate_up_ptr: gu.dev_addr(),
                    down_ptr: dn.dev_addr(),
                    _mapped: Some([gu, dn]),
                },
                0,
                0,
            )
        } else {
            let gu_all = archive
                .read_f16_bits(&gu_key)
                .map_err(|e| loader_err_msg(format!("read fused experts.gate_up_proj: {e}")))?;
            let dn_all = archive
                .read_f16_bits(&dn_key)
                .map_err(|e| loader_err_msg(format!("read fused experts.down_proj: {e}")))?;

            let expected_gu = num_exp
                .checked_mul(2)
                .and_then(|v| v.checked_mul(full_interm))
                .and_then(|v| v.checked_mul(h))
                .ok_or_else(|| loader_err("fused experts.gate_up_proj size overflow"))?;
            let expected_dn = num_exp
                .checked_mul(h)
                .and_then(|v| v.checked_mul(full_interm))
                .ok_or_else(|| loader_err("fused experts.down_proj size overflow"))?;
            if gu_all.len() != expected_gu || dn_all.len() != expected_dn {
                return Err(loader_err(
                    "fused MoE expert tensor element count mismatch against shape",
                ));
            }
            let local_gu_cap = num_exp
                .checked_mul(2)
                .and_then(|v| v.checked_mul(local_moe_interm))
                .and_then(|v| v.checked_mul(h))
                .ok_or_else(|| loader_err("local fused gate_up capacity overflow"))?;
            let local_dn_cap = num_exp
                .checked_mul(h)
                .and_then(|v| v.checked_mul(local_moe_interm))
                .ok_or_else(|| loader_err("local fused down capacity overflow"))?;
            let mut all_gu_f16 = Vec::with_capacity(local_gu_cap);
            let mut all_dn_f16 = Vec::with_capacity(local_dn_cap);
            let col_start = rank * local_moe_interm;
            let col_end = (rank + 1) * local_moe_interm;

            for e in 0..num_exp {
                let exp_gu = &gu_all[e * 2 * full_interm * h..(e + 1) * 2 * full_interm * h];
                all_gu_f16.extend_from_slice(&exp_gu[col_start * h..col_end * h]);
                all_gu_f16.extend_from_slice(
                    &exp_gu[(full_interm + col_start) * h..(full_interm + col_end) * h],
                );

                let exp_dn = &dn_all[e * h * full_interm..(e + 1) * h * full_interm];
                if tp_size == 1 {
                    all_dn_f16.extend_from_slice(exp_dn);
                } else {
                    for row in 0..h {
                        let row_base = row * full_interm;
                        all_dn_f16
                            .extend_from_slice(&exp_dn[row_base + col_start..row_base + col_end]);
                    }
                }
            }
            drop(gu_all);
            drop(dn_all);
            let gate_up_ptr = upload_ring.upload_slice(weight_arena, &all_gu_f16, stream)?;
            let down_ptr = upload_ring.upload_slice(weight_arena, &all_dn_f16, stream)?;
            (
                MoeExpertStorage::DenseF16 {
                    gate_up_ptr,
                    down_ptr,
                    _mapped: None,
                },
                0,
                0,
            )
        }
    } else {
        if archive
            .resolve_name(&format!("{pfx}.mlp.experts.gate_up_proj_blocks"))
            .is_some()
            || archive
                .resolve_name(&format!("{pfx}.mlp.experts.gate_up_proj.weight_packed"))
                .is_some()
        {
            return Err(loader_err_msg(format!(
                "unsupported fused 3D quantized MoE expert layout on '{pfx}' (expected per-expert W4A16 or 3D BF16/FP16)"
            )));
        }
        let (exp0_in_had, exp0_dn_had) = resolve_expert0_hadamard_blocks()?;

        // Probe expert 0 to determine W2A16 vs W4A16 vs W4A16Zp vs DenseF16 storage and validate full dims.
        let (exp0_gate, _) = RawLinearHost::load(
            archive,
            &format!("{pfx}.mlp.experts.0.gate_proj"),
            &cfg.quant,
        )?
        .unwrap_hadamard()?;
        if exp0_gate.dims() != (full_interm, h) {
            return Err(loader_err_msg(format!(
                "MoE gate_proj dims {:?} at '{pfx}.mlp.experts.0' do not match expected ({full_interm}, {h})",
                exp0_gate.dims()
            )));
        }
        if matches!(exp0_gate, RawLinearHost::U8B128NMajor { .. }) {
            return Err(loader_err_msg(format!(
                "unsupported 8-bit W8A16 routed MoE experts at '{pfx}' (sm_86/sm_89 MoE supports 4-bit W4A16 or FP16/BF16 experts)"
            )));
        }

        let load_expert_parts = |e: usize| -> Result<(RawLinearHost, RawLinearHost)> {
            let epfx = format!("{pfx}.mlp.experts.{e}");
            let (rg, rg_full_n) = RawLinearHost::load_row_shard_with_full_n(
                archive,
                &format!("{epfx}.gate_proj"),
                &cfg.quant,
                rank * local_moe_interm,
                (rank + 1) * local_moe_interm,
            )?;
            if rg_full_n != full_interm || rg.dims() != (local_moe_interm, h) {
                return Err(loader_err_msg(format!(
                    "MoE gate_proj full_n={rg_full_n} shard dims {:?} at '{epfx}' do not match expected ({local_moe_interm}, {h}) from full ({full_interm}, {h})",
                    rg.dims()
                )));
            }
            let (ru, ru_full_n) = RawLinearHost::load_row_shard_with_full_n(
                archive,
                &format!("{epfx}.up_proj"),
                &cfg.quant,
                rank * local_moe_interm,
                (rank + 1) * local_moe_interm,
            )?;
            if ru_full_n != full_interm || ru.dims() != (local_moe_interm, h) {
                return Err(loader_err_msg(format!(
                    "MoE up_proj full_n={ru_full_n} shard dims {:?} at '{epfx}' do not match expected ({local_moe_interm}, {h}) from full ({full_interm}, {h})",
                    ru.dims()
                )));
            }
            let rd_full = RawLinearHost::load(archive, &format!("{epfx}.down_proj"), &cfg.quant)?;
            if rd_full.dims() != (h, full_interm) {
                return Err(loader_err_msg(format!(
                    "MoE down_proj dims {:?} at '{epfx}' do not match expected ({h}, {full_interm})",
                    rd_full.dims()
                )));
            }
            let (gu, gu_had) = RawLinearHost::concat_rows(&[rg, ru])?.unwrap_hadamard()?;
            let (rd, rd_had) = rd_full
                .into_slice_cols(rank * local_moe_interm, (rank + 1) * local_moe_interm)?
                .unwrap_hadamard()?;
            if gu_had != exp0_in_had || rd_had != exp0_dn_had {
                return Err(loader_err_msg(format!(
                    "inconsistent MoE Hadamard block sizes at '{epfx}' (expected in={exp0_in_had}, down={exp0_dn_had}; got in={gu_had}, down={rd_had})"
                )));
            }
            Ok((gu, rd))
        };

        let num_workers = std::thread::available_parallelism()
            .map_or(4, |n| (n.get() / tp_size.max(1)).clamp(1, 12))
            .min(num_exp.max(1));

        match exp0_gate {
            RawLinearHost::U4B8NMajor { group_size, .. } => {
                if !h.is_multiple_of(8)
                    || !local_moe_interm.is_multiple_of(8)
                    || !h.is_multiple_of(group_size)
                    || !local_moe_interm.is_multiple_of(group_size)
                {
                    return Err(loader_err_msg(format!(
                        "W4A16 MoE requires hidden_size ({h}) and local_moe_interm ({local_moe_interm}) divisible by 8 and group_size ({group_size})"
                    )));
                }
                let gu_words_per_exp = (2 * local_moe_interm) * (h / 8);
                let gu_scales_per_exp = (2 * local_moe_interm) * (h / group_size);
                let dn_words_per_exp = h * (local_moe_interm / 8);
                let dn_scales_per_exp = h * (local_moe_interm / group_size);

                let mut all_gu_packed = vec![0u32; num_exp * gu_words_per_exp];
                let mut all_gu_scales = vec![0u16; num_exp * gu_scales_per_exp];
                let mut all_dn_packed = vec![0u32; num_exp * dn_words_per_exp];
                let mut all_dn_scales = vec![0u16; num_exp * dn_scales_per_exp];

                let exp_per_worker = num_exp.div_ceil(num_workers).max(1);
                std::thread::scope(|s| -> Result<()> {
                    let mut handles = Vec::with_capacity(num_workers);
                    let load_fn = &load_expert_parts;
                    for (chunk_idx, (((gu_pk_ch, gu_sc_ch), dn_pk_ch), dn_sc_ch)) in all_gu_packed
                        .chunks_mut(exp_per_worker * gu_words_per_exp)
                        .zip(all_gu_scales.chunks_mut(exp_per_worker * gu_scales_per_exp))
                        .zip(all_dn_packed.chunks_mut(exp_per_worker * dn_words_per_exp))
                        .zip(all_dn_scales.chunks_mut(exp_per_worker * dn_scales_per_exp))
                        .enumerate()
                    {
                        let base_e = chunk_idx * exp_per_worker;
                        let count_e = gu_pk_ch.len() / gu_words_per_exp;
                        handles.push(s.spawn(move || -> Result<()> {
                            for rel in 0..count_e {
                                let e = base_e + rel;
                                let (gu, rd) = load_fn(e)?;
                                let epfx = format!("{pfx}.mlp.experts.{e}");
                                if let RawLinearHost::U4B8NMajor {
                                    packed,
                                    scales,
                                    group_size: gs,
                                    ..
                                } = gu
                                    && gs == group_size
                                {
                                    gu_pk_ch[rel * gu_words_per_exp..(rel + 1) * gu_words_per_exp]
                                        .copy_from_slice(&packed);
                                    gu_sc_ch
                                        [rel * gu_scales_per_exp..(rel + 1) * gu_scales_per_exp]
                                        .copy_from_slice(&scales);
                                } else {
                                    return Err(loader_err_msg(format!(
                                        "inconsistent MoE expert quantization at '{epfx}' (expected symmetric W4A16 group_size={group_size})"
                                    )));
                                }
                                if let RawLinearHost::U4B8NMajor {
                                    packed,
                                    scales,
                                    group_size: gs,
                                    ..
                                } = rd
                                    && gs == group_size
                                {
                                    dn_pk_ch[rel * dn_words_per_exp..(rel + 1) * dn_words_per_exp]
                                        .copy_from_slice(&packed);
                                    dn_sc_ch
                                        [rel * dn_scales_per_exp..(rel + 1) * dn_scales_per_exp]
                                        .copy_from_slice(&scales);
                                } else {
                                    return Err(loader_err_msg(format!(
                                        "inconsistent MoE down_proj quantization at '{epfx}' (expected symmetric W4A16 group_size={group_size})"
                                    )));
                                }
                            }
                            Ok(())
                        }));
                    }
                    for h_worker in handles {
                        h_worker
                            .join()
                            .map_err(|_| loader_err("MoE expert loader thread panicked"))??;
                    }
                    Ok(())
                })?;

                let gate_up_packed_ptr =
                    upload_ring.upload_slice(weight_arena, &all_gu_packed, stream)?;
                let gate_up_scales_ptr =
                    upload_ring.upload_slice(weight_arena, &all_gu_scales, stream)?;
                let down_packed_ptr =
                    upload_ring.upload_slice(weight_arena, &all_dn_packed, stream)?;
                let down_scales_ptr =
                    upload_ring.upload_slice(weight_arena, &all_dn_scales, stream)?;
                (
                    MoeExpertStorage::W4A16 {
                        gate_up_packed_ptr,
                        gate_up_scales_ptr,
                        down_packed_ptr,
                        down_scales_ptr,
                        group_size,
                    },
                    exp0_in_had,
                    exp0_dn_had,
                )
            }
            RawLinearHost::U4ZpNMajor { group_size, .. } => {
                if !h.is_multiple_of(8)
                    || !local_moe_interm.is_multiple_of(8)
                    || !h.is_multiple_of(group_size)
                    || !local_moe_interm.is_multiple_of(group_size)
                {
                    return Err(loader_err_msg(format!(
                        "W4A16 asymmetric MoE requires hidden_size ({h}) and local_moe_interm ({local_moe_interm}) divisible by 8 and group_size ({group_size})"
                    )));
                }
                let gu_groups = h / group_size;
                let dn_groups = local_moe_interm / group_size;
                let gu_words_per_exp = (2 * local_moe_interm) * (h / 8);
                let gu_scales_per_exp = (2 * local_moe_interm) * gu_groups;
                let gu_qzeros_per_exp = ((2 * local_moe_interm) / 8) * gu_groups;
                let dn_words_per_exp = h * (local_moe_interm / 8);
                let dn_scales_per_exp = h * dn_groups;
                let dn_qzeros_per_exp = (h / 8) * dn_groups;

                let mut all_gu_packed = vec![0u32; num_exp * gu_words_per_exp];
                let mut all_gu_scales = vec![0u16; num_exp * gu_scales_per_exp];
                let mut all_gu_qzeros = vec![0u32; num_exp * gu_qzeros_per_exp];
                let mut all_dn_packed = vec![0u32; num_exp * dn_words_per_exp];
                let mut all_dn_scales = vec![0u16; num_exp * dn_scales_per_exp];
                let mut all_dn_qzeros = vec![0u32; num_exp * dn_qzeros_per_exp];

                let exp_per_worker = num_exp.div_ceil(num_workers).max(1);
                std::thread::scope(|s| -> Result<()> {
                    let mut handles = Vec::with_capacity(num_workers);
                    let load_fn = &load_expert_parts;
                    for (
                        chunk_idx,
                        (((((gu_pk_ch, gu_sc_ch), gu_qz_ch), dn_pk_ch), dn_sc_ch), dn_qz_ch),
                    ) in all_gu_packed
                        .chunks_mut(exp_per_worker * gu_words_per_exp)
                        .zip(all_gu_scales.chunks_mut(exp_per_worker * gu_scales_per_exp))
                        .zip(all_gu_qzeros.chunks_mut(exp_per_worker * gu_qzeros_per_exp))
                        .zip(all_dn_packed.chunks_mut(exp_per_worker * dn_words_per_exp))
                        .zip(all_dn_scales.chunks_mut(exp_per_worker * dn_scales_per_exp))
                        .zip(all_dn_qzeros.chunks_mut(exp_per_worker * dn_qzeros_per_exp))
                        .enumerate()
                    {
                        let base_e = chunk_idx * exp_per_worker;
                        let count_e = gu_pk_ch.len() / gu_words_per_exp;
                        handles.push(s.spawn(move || -> Result<()> {
                            for rel in 0..count_e {
                                let e = base_e + rel;
                                let (gu, rd) = load_fn(e)?;
                                let epfx = format!("{pfx}.mlp.experts.{e}");
                                if let RawLinearHost::U4ZpNMajor {
                                    packed,
                                    scales,
                                    qzeros,
                                    group_size: gs,
                                    ..
                                } = gu
                                    && gs == group_size
                                {
                                    gu_pk_ch[rel * gu_words_per_exp..(rel + 1) * gu_words_per_exp]
                                        .copy_from_slice(&packed);
                                    gu_sc_ch
                                        [rel * gu_scales_per_exp..(rel + 1) * gu_scales_per_exp]
                                        .copy_from_slice(&scales);
                                    gu_qz_ch
                                        [rel * gu_qzeros_per_exp..(rel + 1) * gu_qzeros_per_exp]
                                        .copy_from_slice(&qzeros);
                                } else {
                                    return Err(loader_err_msg(format!(
                                        "inconsistent MoE expert quantization at '{epfx}' (expected asymmetric W4A16 group_size={group_size})"
                                    )));
                                }
                                if let RawLinearHost::U4ZpNMajor {
                                    packed,
                                    scales,
                                    qzeros,
                                    group_size: gs,
                                    ..
                                } = rd
                                    && gs == group_size
                                {
                                    dn_pk_ch[rel * dn_words_per_exp..(rel + 1) * dn_words_per_exp]
                                        .copy_from_slice(&packed);
                                    dn_sc_ch
                                        [rel * dn_scales_per_exp..(rel + 1) * dn_scales_per_exp]
                                        .copy_from_slice(&scales);
                                    dn_qz_ch
                                        [rel * dn_qzeros_per_exp..(rel + 1) * dn_qzeros_per_exp]
                                        .copy_from_slice(&qzeros);
                                } else {
                                    return Err(loader_err_msg(format!(
                                        "inconsistent MoE down_proj quantization at '{epfx}' (expected asymmetric W4A16 group_size={group_size})"
                                    )));
                                }
                            }
                            Ok(())
                        }));
                    }
                    for h_worker in handles {
                        h_worker
                            .join()
                            .map_err(|_| loader_err("MoE expert loader thread panicked"))??;
                    }
                    Ok(())
                })?;

                let gate_up_packed_ptr =
                    upload_ring.upload_slice(weight_arena, &all_gu_packed, stream)?;
                let gate_up_scales_ptr =
                    upload_ring.upload_slice(weight_arena, &all_gu_scales, stream)?;
                let gate_up_qzeros_ptr =
                    upload_ring.upload_slice(weight_arena, &all_gu_qzeros, stream)?;
                let down_packed_ptr =
                    upload_ring.upload_slice(weight_arena, &all_dn_packed, stream)?;
                let down_scales_ptr =
                    upload_ring.upload_slice(weight_arena, &all_dn_scales, stream)?;
                let down_qzeros_ptr =
                    upload_ring.upload_slice(weight_arena, &all_dn_qzeros, stream)?;
                (
                    MoeExpertStorage::W4A16Zp {
                        gate_up_packed_ptr,
                        gate_up_scales_ptr,
                        gate_up_qzeros_ptr,
                        down_packed_ptr,
                        down_scales_ptr,
                        down_qzeros_ptr,
                        group_size,
                    },
                    exp0_in_had,
                    exp0_dn_had,
                )
            }
            RawLinearHost::Hadamard { .. } | RawLinearHost::U8B128NMajor { .. } => unreachable!(),
            RawLinearHost::DenseF16 { .. } => {
                let gu_elems_per_exp = 2 * local_moe_interm * h;
                let dn_elems_per_exp = h * local_moe_interm;
                let mut all_gu_f16 = vec![0u16; num_exp * gu_elems_per_exp];
                let mut all_dn_f16 = vec![0u16; num_exp * dn_elems_per_exp];
                let exp_per_worker = num_exp.div_ceil(num_workers).max(1);
                std::thread::scope(|s| -> Result<()> {
                    let mut handles = Vec::with_capacity(num_workers);
                    let load_fn = &load_expert_parts;
                    for (chunk_idx, (gu_ch, dn_ch)) in all_gu_f16
                        .chunks_mut(exp_per_worker * gu_elems_per_exp)
                        .zip(all_dn_f16.chunks_mut(exp_per_worker * dn_elems_per_exp))
                        .enumerate()
                    {
                        let base_e = chunk_idx * exp_per_worker;
                        let count_e = gu_ch.len() / gu_elems_per_exp;
                        handles.push(s.spawn(move || -> Result<()> {
                            for rel in 0..count_e {
                                let e = base_e + rel;
                                let (gu, rd) = load_fn(e)?;
                                let epfx = format!("{pfx}.mlp.experts.{e}");
                                if let RawLinearHost::DenseF16 { weight, .. } = gu {
                                    gu_ch[rel * gu_elems_per_exp..(rel + 1) * gu_elems_per_exp]
                                        .copy_from_slice(&weight);
                                } else {
                                    return Err(loader_err_msg(format!(
                                        "inconsistent MoE expert quantization at '{epfx}' (expected DenseF16)"
                                    )));
                                }
                                if let RawLinearHost::DenseF16 { weight, .. } = rd {
                                    dn_ch[rel * dn_elems_per_exp..(rel + 1) * dn_elems_per_exp]
                                        .copy_from_slice(&weight);
                                } else {
                                    return Err(loader_err_msg(format!(
                                        "inconsistent MoE down_proj quantization at '{epfx}' (expected DenseF16)"
                                    )));
                                }
                            }
                            Ok(())
                        }));
                    }
                    for h_worker in handles {
                        h_worker
                            .join()
                            .map_err(|_| loader_err("MoE expert loader thread panicked"))??;
                    }
                    Ok(())
                })?;
                let gate_up_ptr = upload_ring.upload_slice(weight_arena, &all_gu_f16, stream)?;
                let down_ptr = upload_ring.upload_slice(weight_arena, &all_dn_f16, stream)?;
                (
                    MoeExpertStorage::DenseF16 {
                        gate_up_ptr,
                        down_ptr,
                        _mapped: None,
                    },
                    exp0_in_had,
                    exp0_dn_had,
                )
            }
            RawLinearHost::U2B2NMajor {
                group_size,
                code_offset_half,
                ..
            } => {
                if !h.is_multiple_of(16)
                    || !local_moe_interm.is_multiple_of(16)
                    || !h.is_multiple_of(group_size)
                    || !local_moe_interm.is_multiple_of(group_size)
                {
                    return Err(loader_err_msg(format!(
                        "W2A16 MoE requires hidden_size ({h}) and local_moe_interm ({local_moe_interm}) divisible by 16 and group_size ({group_size})"
                    )));
                }
                let gu_words_per_exp = (2 * local_moe_interm) * (h / 16);
                let gu_scales_per_exp = (2 * local_moe_interm) * (h / group_size);
                let dn_words_per_exp = h * (local_moe_interm / 16);
                let dn_scales_per_exp = h * (local_moe_interm / group_size);

                let mut all_gu_packed = vec![0u32; num_exp * gu_words_per_exp];
                let mut all_gu_scales = vec![0u16; num_exp * gu_scales_per_exp];
                let mut all_dn_packed = vec![0u32; num_exp * dn_words_per_exp];
                let mut all_dn_scales = vec![0u16; num_exp * dn_scales_per_exp];

                let exp_per_worker = num_exp.div_ceil(num_workers).max(1);
                std::thread::scope(|s| -> Result<()> {
                    let mut handles = Vec::with_capacity(num_workers);
                    let load_fn = &load_expert_parts;
                    for (chunk_idx, (((gu_pk_ch, gu_sc_ch), dn_pk_ch), dn_sc_ch)) in all_gu_packed
                        .chunks_mut(exp_per_worker * gu_words_per_exp)
                        .zip(all_gu_scales.chunks_mut(exp_per_worker * gu_scales_per_exp))
                        .zip(all_dn_packed.chunks_mut(exp_per_worker * dn_words_per_exp))
                        .zip(all_dn_scales.chunks_mut(exp_per_worker * dn_scales_per_exp))
                        .enumerate()
                    {
                        let base_e = chunk_idx * exp_per_worker;
                        let count_e = gu_pk_ch.len() / gu_words_per_exp;
                        handles.push(s.spawn(move || -> Result<()> {
                            for rel in 0..count_e {
                                let e = base_e + rel;
                                let (gu, rd) = load_fn(e)?;
                                let epfx = format!("{pfx}.mlp.experts.{e}");
                                if let RawLinearHost::U2B2NMajor {
                                    packed,
                                    scales,
                                    group_size: gs,
                                    code_offset_half: co,
                                    ..
                                } = gu
                                    && gs == group_size
                                    && co == code_offset_half
                                {
                                    gu_pk_ch[rel * gu_words_per_exp..(rel + 1) * gu_words_per_exp]
                                        .copy_from_slice(&packed);
                                    gu_sc_ch
                                        [rel * gu_scales_per_exp..(rel + 1) * gu_scales_per_exp]
                                        .copy_from_slice(&scales);
                                } else {
                                    return Err(loader_err_msg(format!(
                                        "inconsistent MoE expert quantization at '{epfx}' (expected symmetric W2A16 group_size={group_size}, code_offset_half={code_offset_half})"
                                    )));
                                }
                                if let RawLinearHost::U2B2NMajor {
                                    packed,
                                    scales,
                                    group_size: gs,
                                    code_offset_half: co,
                                    ..
                                } = rd
                                    && gs == group_size
                                    && co == code_offset_half
                                {
                                    dn_pk_ch[rel * dn_words_per_exp..(rel + 1) * dn_words_per_exp]
                                        .copy_from_slice(&packed);
                                    dn_sc_ch
                                        [rel * dn_scales_per_exp..(rel + 1) * dn_scales_per_exp]
                                        .copy_from_slice(&scales);
                                } else {
                                    return Err(loader_err_msg(format!(
                                        "inconsistent MoE down_proj quantization at '{epfx}' (expected symmetric W2A16 group_size={group_size}, code_offset_half={code_offset_half})"
                                    )));
                                }
                            }
                            Ok(())
                        }));
                    }
                    for h_worker in handles {
                        h_worker
                            .join()
                            .map_err(|_| loader_err("MoE expert loader thread panicked"))??;
                    }
                    Ok(())
                })?;

                let gate_up_packed_ptr =
                    upload_ring.upload_slice(weight_arena, &all_gu_packed, stream)?;
                let gate_up_scales_ptr =
                    upload_ring.upload_slice(weight_arena, &all_gu_scales, stream)?;
                let down_packed_ptr =
                    upload_ring.upload_slice(weight_arena, &all_dn_packed, stream)?;
                let down_scales_ptr =
                    upload_ring.upload_slice(weight_arena, &all_dn_scales, stream)?;
                (
                    MoeExpertStorage::W2A16 {
                        gate_up_packed_ptr,
                        gate_up_scales_ptr,
                        down_packed_ptr,
                        down_scales_ptr,
                        group_size,
                        code_offset_half,
                    },
                    exp0_in_had,
                    exp0_dn_had,
                )
            }
            RawLinearHost::Ternary5Trit { .. } | RawLinearHost::AffineInt4G256 { .. } => {
                return Err(loader_err("5-trit MoE experts are not yet supported"));
            }
        }
    };

    let full_shared_interm = cfg.shared_expert_intermediate_size;
    let local_shared_interm = full_shared_interm / tp_size;
    let (shared_gate_up_proj, shared_down_proj, shared_expert_gate) = if local_shared_interm > 0
        && archive
            .resolve_name(&format!("{pfx}.mlp.shared_expert.gate_proj.weight"))
            .or_else(|| archive.resolve_name(&format!("{pfx}.mlp.shared_expert.gate_proj.qweight")))
            .or_else(|| {
                archive.resolve_name(&format!("{pfx}.mlp.shared_expert.gate_proj.weight_packed"))
            })
            .is_some()
    {
        let (s_gate, sg_full_n) = RawLinearHost::load_row_shard_with_full_n(
            archive,
            &format!("{pfx}.mlp.shared_expert.gate_proj"),
            &cfg.quant,
            rank * local_shared_interm,
            (rank + 1) * local_shared_interm,
        )?;
        if sg_full_n != full_shared_interm || s_gate.dims() != (local_shared_interm, h) {
            return Err(loader_err_msg(format!(
                "shared_expert.gate_proj full_n={sg_full_n} shard dims {:?} at '{pfx}' do not match expected ({local_shared_interm}, {h}) from full ({full_shared_interm}, {h})",
                s_gate.dims()
            )));
        }
        let (s_up, su_full_n) = RawLinearHost::load_row_shard_with_full_n(
            archive,
            &format!("{pfx}.mlp.shared_expert.up_proj"),
            &cfg.quant,
            rank * local_shared_interm,
            (rank + 1) * local_shared_interm,
        )?;
        if su_full_n != full_shared_interm || s_up.dims() != (local_shared_interm, h) {
            return Err(loader_err_msg(format!(
                "shared_expert.up_proj full_n={su_full_n} shard dims {:?} at '{pfx}' do not match expected ({local_shared_interm}, {h}) from full ({full_shared_interm}, {h})",
                s_up.dims()
            )));
        }
        let s_gu = RawLinearHost::concat_rows(&[s_gate, s_up])?.upload_pipelined(
            weight_arena,
            stream,
            upload_ring,
        )?;
        let s_dn_full = RawLinearHost::load(
            archive,
            &format!("{pfx}.mlp.shared_expert.down_proj"),
            &cfg.quant,
        )?;
        if s_dn_full.dims() != (h, full_shared_interm) {
            return Err(loader_err_msg(format!(
                "shared_expert.down_proj dims {:?} at '{pfx}' do not match expected ({h}, {full_shared_interm})",
                s_dn_full.dims()
            )));
        }
        let s_dn = s_dn_full
            .into_slice_cols(rank * local_shared_interm, (rank + 1) * local_shared_interm)?
            .upload_pipelined(weight_arena, stream, upload_ring)?;
        let s_eg = if archive
            .resolve_name(&format!("{pfx}.mlp.shared_expert_gate.weight"))
            .or_else(|| archive.resolve_name(&format!("{pfx}.mlp.shared_expert_gate.qweight")))
            .or_else(|| {
                archive.resolve_name(&format!("{pfx}.mlp.shared_expert_gate.weight_packed"))
            })
            .is_some()
        {
            let raw_eg = RawLinearHost::load(
                archive,
                &format!("{pfx}.mlp.shared_expert_gate"),
                &cfg.quant,
            )?;
            if raw_eg.dims() != (1, h) {
                return Err(loader_err_msg(format!(
                    "shared_expert_gate dims {:?} at '{pfx}' do not match expected (1, {h})",
                    raw_eg.dims()
                )));
            }
            Some(raw_eg.upload_pipelined(weight_arena, stream, upload_ring)?)
        } else {
            None
        };
        (Some(s_gu), Some(s_dn), s_eg)
    } else {
        (None, None, None)
    };

    Ok(MoeLayerWeights {
        router_gate,
        experts,
        num_experts: num_exp,
        top_k,
        norm_topk_prob: cfg.norm_topk_prob,
        scoring_func,
        local_moe_interm,
        routed_input_hadamard,
        routed_down_hadamard,
        shared_gate_up_proj,
        shared_down_proj,
        shared_expert_gate,
        local_shared_interm,
        routed_down_lora: None,
    })
}

#[cfg(feature = "cuda")]
pub(crate) fn load_hc_block_weights(
    archive: &SafetensorsArchive,
    cfg: &ModelConfig,
    hc_pfx: &str,
    has_inject: bool,
    weight_arena: &mut DeviceArena,
    stream: &CudaStream,
    upload_ring: &mut crate::cuda::PinnedUploadRing,
) -> Result<HcBlockWeights> {
    let total_dim = cfg.hc_count * cfg.hidden_size;
    let low_dim = cfg.hc_lowrank;
    let hc_norm_key = archive
        .resolve_name(&format!("{hc_pfx}.hc_norm.weight"))
        .ok_or_else(|| loader_err_msg(format!("missing '{hc_pfx}.hc_norm.weight'")))?;
    let mut hc_norm_bits = archive
        .read_f16_bits(&hc_norm_key)
        .map_err(|e| loader_err_msg(format!("read '{hc_norm_key}': {e}")))?;
    if hc_norm_bits.len() == cfg.hidden_size && cfg.hc_count > 1 {
        hc_norm_bits = hc_norm_bits.repeat(cfg.hc_count);
    }
    if hc_norm_bits.len() != total_dim {
        return Err(loader_err_msg(format!(
            "'{hc_norm_key}' length {} != expected {total_dim} (or {})",
            hc_norm_bits.len(),
            cfg.hidden_size
        )));
    }
    let hc_norm_ptr = upload_ring.upload_slice(weight_arena, &hc_norm_bits, stream)?;

    let raw_down = RawLinearHost::load(
        archive,
        &format!("{hc_pfx}.input_mix_weight_down"),
        &cfg.quant,
    )?;
    if raw_down.dims() != (low_dim, total_dim) {
        return Err(loader_err_msg(format!(
            "'{hc_pfx}.input_mix_weight_down' dims {:?} != ({low_dim}, {total_dim})",
            raw_down.dims()
        )));
    }
    let input_mix_weight_down = raw_down.upload_pipelined(weight_arena, stream, upload_ring)?;

    let raw_up = RawLinearHost::load(
        archive,
        &format!("{hc_pfx}.input_mix_weight_up"),
        &cfg.quant,
    )?;
    if raw_up.dims() != (total_dim, low_dim) {
        return Err(loader_err_msg(format!(
            "'{hc_pfx}.input_mix_weight_up' dims {:?} != ({total_dim}, {low_dim})",
            raw_up.dims()
        )));
    }
    let input_mix_weight_up = raw_up.upload_pipelined(weight_arena, stream, upload_ring)?;

    let block_inject_weight = if has_inject {
        let raw_inj = RawLinearHost::load(
            archive,
            &format!("{hc_pfx}.block_inject_weight"),
            &cfg.quant,
        )?;
        if raw_inj.dims() != (cfg.hc_count, total_dim) {
            return Err(loader_err_msg(format!(
                "'{hc_pfx}.block_inject_weight' dims {:?} != ({}, {total_dim})",
                raw_inj.dims(),
                cfg.hc_count
            )));
        }
        Some(raw_inj.upload_pipelined(weight_arena, stream, upload_ring)?)
    } else {
        None
    };

    Ok(HcBlockWeights {
        hc_norm_ptr,
        input_mix_weight_down,
        input_mix_weight_up,
        block_inject_weight,
    })
}

#[cfg(feature = "cuda")]
pub(crate) fn load_qsa_indexer_weights(
    archive: &SafetensorsArchive,
    cfg: &ModelConfig,
    pfx: &str,
    weight_arena: &mut DeviceArena,
    stream: &CudaStream,
    upload_ring: &mut crate::cuda::PinnedUploadRing,
) -> Result<QsaIndexerWeights> {
    let idx_pfx = format!("{pfx}.self_attn.indexer");
    let expected_n = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    let raw_qk = RawLinearHost::load(archive, &format!("{idx_pfx}.index_qk_proj"), &cfg.quant)?;
    if raw_qk.dims() != (expected_n, cfg.hidden_size) {
        return Err(loader_err_msg(format!(
            "'{idx_pfx}.index_qk_proj' dims {:?} != ({expected_n}, {})",
            raw_qk.dims(),
            cfg.hidden_size
        )));
    }
    let index_qk_proj = raw_qk.upload_pipelined(weight_arena, stream, upload_ring)?;

    let q_ln_key = archive
        .resolve_name(&format!("{idx_pfx}.q_layernorm.weight"))
        .ok_or_else(|| loader_err_msg(format!("missing '{idx_pfx}.q_layernorm.weight'")))?;
    let q_ln_bits = archive
        .read_f16_bits(&q_ln_key)
        .map_err(|e| loader_err_msg(format!("read '{q_ln_key}': {e}")))?;
    if q_ln_bits.len() != cfg.indexer_head_dim {
        return Err(loader_err_msg(format!(
            "'{q_ln_key}' len {} != {}",
            q_ln_bits.len(),
            cfg.indexer_head_dim
        )));
    }
    let q_layernorm_ptr = upload_ring.upload_slice(weight_arena, &q_ln_bits, stream)?;

    let k_ln_key = archive
        .resolve_name(&format!("{idx_pfx}.k_layernorm.weight"))
        .ok_or_else(|| loader_err_msg(format!("missing '{idx_pfx}.k_layernorm.weight'")))?;
    let k_ln_bits = archive
        .read_f16_bits(&k_ln_key)
        .map_err(|e| loader_err_msg(format!("read '{k_ln_key}': {e}")))?;
    if k_ln_bits.len() != cfg.indexer_head_dim {
        return Err(loader_err_msg(format!(
            "'{k_ln_key}' len {} != {}",
            k_ln_bits.len(),
            cfg.indexer_head_dim
        )));
    }
    let k_layernorm_ptr = upload_ring.upload_slice(weight_arena, &k_ln_bits, stream)?;

    Ok(QsaIndexerWeights {
        index_qk_proj,
        q_layernorm_ptr,
        k_layernorm_ptr,
    })
}

#[cfg(feature = "cuda")]
pub(crate) fn load_ple_layer_weights(
    archive: &SafetensorsArchive,
    cfg: &ModelConfig,
    pfx: &str,
    weight_arena: &mut DeviceArena,
    stream: &CudaStream,
    upload_ring: &mut crate::cuda::PinnedUploadRing,
) -> Result<PleLayerWeights> {
    let ple_pfx = format!("{pfx}.ple");
    let total_dim = cfg.hc_count * cfg.hidden_size;
    let raw_key = RawLinearHost::load(archive, &format!("{ple_pfx}.key_proj"), &cfg.quant)?;
    if raw_key.dims() != (total_dim, cfg.ple_embed_dim) {
        return Err(loader_err_msg(format!(
            "'{ple_pfx}.key_proj' dims {:?} != ({total_dim}, {})",
            raw_key.dims(),
            cfg.ple_embed_dim
        )));
    }
    let key_proj = raw_key.upload_pipelined(weight_arena, stream, upload_ring)?;

    let raw_val = RawLinearHost::load(archive, &format!("{ple_pfx}.value_proj"), &cfg.quant)?;
    if raw_val.dims() != (cfg.hidden_size, cfg.ple_embed_dim) {
        return Err(loader_err_msg(format!(
            "'{ple_pfx}.value_proj' dims {:?} != ({}, {})",
            raw_val.dims(),
            cfg.hidden_size,
            cfg.ple_embed_dim
        )));
    }
    let value_proj = raw_val.upload_pipelined(weight_arena, stream, upload_ring)?;

    let mut load_norm = |suffix: &str, arena: &mut DeviceArena| -> Result<u64> {
        let key = archive
            .resolve_name(&format!("{ple_pfx}.{suffix}"))
            .ok_or_else(|| loader_err_msg(format!("missing '{ple_pfx}.{suffix}'")))?;
        let bits = archive
            .read_f16_bits(&key)
            .map_err(|e| loader_err_msg(format!("read '{key}': {e}")))?;
        if bits.len() != total_dim {
            return Err(loader_err_msg(format!(
                "'{key}' len {} != {total_dim}",
                bits.len()
            )));
        }
        upload_ring.upload_slice(arena, &bits, stream)
    };
    let norm_key_ptr = load_norm("norm_key.weight", weight_arena)?;
    let norm_query_ptr = load_norm("norm_query.weight", weight_arena)?;
    let norm_conv_ptr = load_norm("norm_conv.weight", weight_arena)?;

    let conv_key = archive
        .resolve_name(&format!("{ple_pfx}.conv1d.weight"))
        .ok_or_else(|| loader_err_msg(format!("missing '{ple_pfx}.conv1d.weight'")))?;
    let conv_bits = archive
        .read_f16_bits(&conv_key)
        .map_err(|e| loader_err_msg(format!("read '{conv_key}': {e}")))?;
    if conv_bits.len() != total_dim * cfg.ple_conv_kernel_size {
        return Err(loader_err_msg(format!(
            "'{conv_key}' len {} != {}",
            conv_bits.len(),
            total_dim * cfg.ple_conv_kernel_size
        )));
    }
    let conv1d_weight_ptr = upload_ring.upload_slice(weight_arena, &conv_bits, stream)?;

    let ngram_heads = (cfg.heads_per_ngram * cfg.ngram_size.saturating_sub(1)).max(1);
    if cfg.ple_embed_dim == 0 || !cfg.ple_embed_dim.is_multiple_of(ngram_heads) {
        return Err(loader_err_msg(format!(
            "'{ple_pfx}' ple_embed_dim ({}) is not a positive multiple of ngram_heads ({ngram_heads})",
            cfg.ple_embed_dim
        )));
    }
    let head_dim = cfg.ple_embed_dim / ngram_heads;
    let emb_pfx = format!("{ple_pfx}.ple_embedding.ngram_embedding");
    let input = if archive
        .resolve_name(&format!("{emb_pfx}.shard_0.weight_packed"))
        .is_some()
    {
        let lut_key = archive
            .resolve_name(&format!("{emb_pfx}.shard_0.weight_lut"))
            .ok_or_else(|| loader_err_msg(format!("missing '{emb_pfx}.shard_0.weight_lut'")))?;
        let lut_vals = archive
            .read_f32(&lut_key)
            .map_err(|e| loader_err_msg(format!("read '{lut_key}': {e}")))?;
        if lut_vals.len() != 16 {
            return Err(loader_err_msg(format!(
                "'{lut_key}' len {} != 16",
                lut_vals.len()
            )));
        }
        let scale_key = archive
            .resolve_name(&format!("{emb_pfx}.shard_0.weight_scale"))
            .ok_or_else(|| loader_err_msg(format!("missing '{emb_pfx}.shard_0.weight_scale'")))?;
        let scale_info = archive
            .tensor_info(&scale_key)
            .map_err(|e| loader_err_msg(format!("info '{scale_key}': {e}")))?;
        if scale_info.shape.len() != 2
            || scale_info.shape[1] == 0
            || !head_dim.is_multiple_of(scale_info.shape[1])
        {
            return Err(loader_err_msg(format!(
                "'{scale_key}' invalid shape {:?} for head_dim={head_dim}",
                scale_info.shape
            )));
        }
        let group_size = head_dim / scale_info.shape[1];
        let lut_ptr = upload_ring.upload_slice(weight_arena, &lut_vals, stream)?;
        PleInput::Lut4 {
            lut: lut_ptr,
            group_size,
        }
    } else {
        let key = archive
            .resolve_name(&format!("{emb_pfx}.shard_0.weight"))
            .ok_or_else(|| loader_err_msg(format!("missing '{emb_pfx}.shard_0.weight'")))?;
        let info = archive
            .tensor_info(&key)
            .map_err(|e| loader_err_msg(format!("info '{key}': {e}")))?;
        match info.dtype.as_str() {
            "BF16" => PleInput::Bf16,
            "F8_E4M3" => {
                let scale_key = archive
                    .resolve_name(&format!("{emb_pfx}.weight_scale"))
                    .ok_or_else(|| loader_err_msg(format!("missing '{emb_pfx}.weight_scale'")))?;
                let vals = archive
                    .read_f32(&scale_key)
                    .map_err(|e| loader_err_msg(format!("read '{scale_key}': {e}")))?;
                let &[scale] = vals.as_slice() else {
                    return Err(loader_err_msg(format!(
                        "expected one scale in '{scale_key}'"
                    )));
                };
                PleInput::F8 { scale }
            }
            other => {
                return Err(loader_err_msg(format!(
                    "unsupported PLE dtype {other} in '{key}'"
                )));
            }
        }
    };

    Ok(PleLayerWeights {
        key_proj,
        value_proj,
        norm_key_ptr,
        norm_query_ptr,
        norm_conv_ptr,
        conv1d_weight_ptr,
        input,
        ngram_heads,
    })
}

#[cfg(feature = "cuda")]
pub struct MhcLayerWeights {
    pub attn_weight_ptr: u64,
    pub attn_bias_ptr: u64,
    pub ffn_weight_ptr: u64,
    pub ffn_bias_ptr: u64,
}

#[cfg(feature = "cuda")]
pub struct DecoderLayerWeights {
    pub layer_id: usize,
    pub residual: LayerResidual,
    pub mhc: Option<MhcLayerWeights>,
    pub ple: Option<PleLayerWeights>,
    pub block: LayerBlockWeights,
    pub ffn: FfnBlockWeights,
}
