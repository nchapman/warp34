use super::*;

#[cfg(feature = "cuda")]
pub struct QsaIndexerWeights {
    pub index_qk_proj: LinearProj,
    pub q_layernorm_ptr: u64,
    pub k_layernorm_ptr: u64,
}

#[cfg(feature = "cuda")]
pub struct FullAttentionLayerWeights {
    pub layer_id: usize,
    pub kv_layer_ordinal: usize,
    pub qkv_proj: LinearProj,
    /// Optional separate attention output gate projection (e.g. Muse Glimmer `self_attn.gate_proj`),
    /// when Q is plain `[q_dim]` instead of Qwen's interleaved `[2 * q_dim]` Q+gate projection.
    pub output_gate_proj: Option<LinearProj>,
    pub o_proj: LinearProj,
    /// Device pointer to Q-norm weights, or `0` for weightless QK-norm (e.g. Muse Glimmer).
    pub q_norm_ptr: u64,
    /// Device pointer to K-norm weights, or `0` for weightless QK-norm (e.g. Muse Glimmer).
    pub k_norm_ptr: u64,
    pub qsa_indexer: Option<QsaIndexerWeights>,
}

#[cfg(feature = "cuda")]
impl FullAttentionLayerWeights {
    /// Returns `[unrotated_out, had64_out]` targets for the pre-attention norm / stream mixer.
    #[inline]
    pub fn pre_attn_norm_targets(
        &self,
        normed_buf: u64,
        ex: &Warp34Exec,
        rows: usize,
        h_dim: usize,
    ) -> [u64; 2] {
        self.pre_attn_norm_targets_with_block(normed_buf, ex, rows, h_dim, false)
            .0
    }

    #[inline]
    pub fn pre_attn_norm_targets_with_block(
        &self,
        normed_buf: u64,
        ex: &Warp34Exec,
        rows: usize,
        h_dim: usize,
        allow_h512: bool,
    ) -> ([u64; 2], usize) {
        self.pre_attn_norm_targets_with_block_max_h(
            normed_buf,
            ex,
            rows,
            h_dim,
            allow_h512,
            PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE,
        )
    }

    #[inline]
    pub fn pre_attn_norm_targets_with_block_max_h(
        &self,
        normed_buf: u64,
        ex: &Warp34Exec,
        rows: usize,
        h_dim: usize,
        allow_h512: bool,
        max_h: usize,
    ) -> ([u64; 2], usize) {
        let gate_matches_h64 = self
            .output_gate_proj
            .as_ref()
            .is_none_or(LinearProj::can_fuse_h64_from_producer);
        let gate_matches_h512 = self
            .output_gate_proj
            .as_ref()
            .is_none_or(LinearProj::can_fuse_h512_from_producer);
        let gate_matches_h1024 = self
            .output_gate_proj
            .as_ref()
            .is_none_or(LinearProj::can_fuse_h1024_from_producer);
        let had_block = if h_dim <= max_h
            && h_dim.is_multiple_of(HADAMARD_BLOCK_64)
            && self.qkv_proj.can_fuse_h64_from_producer()
            && gate_matches_h64
        {
            HADAMARD_BLOCK_64
        } else if allow_h512
            && h_dim <= PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE
            && h_dim.is_multiple_of(512)
            && self.qkv_proj.can_fuse_h512_from_producer()
            && gate_matches_h512
        {
            512
        } else if allow_h512
            && h_dim <= PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE
            && h_dim.is_multiple_of(1024)
            && self.qkv_proj.can_fuse_h1024_from_producer()
            && gate_matches_h1024
        {
            1024
        } else {
            return ([normed_buf, 0], 0);
        };
        if self.qsa_indexer.is_none() {
            ([0, normed_buf], had_block)
        } else if ex.scratch_ptr != 0
            && ex
                .scratch_ptr
                .is_multiple_of(HADAMARD_WORKSPACE_ALIGN_BYTES as u64)
            && ex.scratch_size >= rows.saturating_mul(h_dim).saturating_mul(FP16_ELEM_BYTES)
        {
            ([normed_buf, ex.scratch_ptr], had_block)
        } else {
            ([normed_buf, 0], 0)
        }
    }

    /// Runs QSA pre-indexer norm+RoPE, updates raw/compressed indexer key caches,
    /// optionally selects top-k sparse blocks, and executes sparse paged GQA + sigmoid output gate.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_qsa_attention(
        &self,
        qsa_idx: &QsaIndexerWeights,
        ex: &Warp34Exec,
        cublas: &CublasHandle,
        marlin_ws_ptr: u64,
        marlin_ws_ints: usize,
        cfg: &ModelConfig,
        kv_pool: &crate::cache::KvPool,
        kv_layout: &ffi::Warp34KvLayerLayout,
        attn_batch: &Warp34AttentionBatch,
        gdn_batch: &Warp34GdnBatch,
        qsa_raw_k_state_ptr: u64,
        normed_buf: u64,
        q_buf: u64,
        gate_buf: u64,
        gated_attn_buf: u64,
        [
            qsa_qk_buf,
            qsa_q_buf,
            qsa_k_buf,
            qsa_sel_phys_buf,
            qsa_sel_log_buf,
            qsa_num_sel_buf,
            qsa_seq_pos_buf,
        ]: [u64; 7],
        positions_ptr: u64,
        pos_plane_stride: i32,
        num_tokens: usize,
        local_q_heads: usize,
        skip_topk: bool,
        fuse_o_h64: bool,
        cache_ord: usize,
        update_cache_only: bool,
    ) -> Result<()> {
        let kv_bufs = &kv_pool.layers[cache_ord];
        qsa_idx.index_qk_proj.forward(
            ex,
            cublas,
            marlin_ws_ptr,
            marlin_ws_ints,
            normed_buf,
            qsa_qk_buf,
            num_tokens,
        )?;
        crate::ple::gpu_ops::qsa_indexer_norm_rope_f16(
            ex,
            qsa_qk_buf,
            qsa_idx.q_layernorm_ptr,
            qsa_idx.k_layernorm_ptr,
            positions_ptr,
            qsa_q_buf,
            qsa_k_buf,
            0,
            num_tokens,
            cfg.indexer_n_heads,
            cfg.indexer_kv_heads,
            cfg.indexer_head_dim,
            cfg.rotary_dim,
            cfg.rope_theta,
            cfg.rms_norm_eps,
            cfg.mrope_section[0],
            cfg.mrope_section[1],
            pos_plane_stride as usize,
        )?;
        let comp_k_cache_ptr = kv_bufs
            .qsa_comp_k_buf
            .as_ref()
            .ok_or_else(|| loader_err("missing qsa_comp_k_buf"))?
            .addr();
        crate::ple::gpu_ops::qsa_indexer_cache_update_ring_f16(
            ex,
            qsa_k_buf,
            qsa_raw_k_state_ptr,
            comp_k_cache_ptr,
            qsa_idx.k_layernorm_ptr,
            positions_ptr,
            attn_batch.write_slot_mapping as usize as u64,
            0,
            gdn_batch,
            num_tokens,
            cfg.indexer_head_dim,
            cfg.rotary_dim,
            cfg.rope_theta,
            cfg.rms_norm_eps,
            cfg.mrope_section[0],
            cfg.mrope_section[1],
            pos_plane_stride as usize,
        )?;
        if update_cache_only {
            return Ok(());
        }
        let select_k_blocks =
            (cfg.indexer_budget / cfg.indexer_compress_ratio.max(1)).clamp(1, 512) + 1;
        if !skip_topk {
            crate::ple::gpu_ops::qsa_select_blocks_f16(
                ex,
                qsa_q_buf,
                comp_k_cache_ptr,
                attn_batch,
                qsa_sel_phys_buf,
                qsa_sel_log_buf,
                qsa_num_sel_buf,
                qsa_seq_pos_buf,
                cfg.indexer_n_heads,
                cfg.indexer_head_dim,
                16,
                select_k_blocks,
                0,
                0,
            )?;
        }
        let attn_fn = if fuse_o_h64 {
            crate::ple::gpu_ops::qsa_sparse_paged_attn_hadamard_f16
        } else {
            crate::ple::gpu_ops::qsa_sparse_paged_attn_f16
        };
        attn_fn(
            ex,
            q_buf,
            gate_buf,
            kv_layout,
            qsa_sel_phys_buf,
            qsa_sel_log_buf,
            qsa_num_sel_buf,
            qsa_seq_pos_buf,
            0,
            gated_attn_buf,
            num_tokens,
            local_q_heads,
            select_k_blocks,
            attn_batch.sm_scale,
        )
    }
}

#[cfg(feature = "cuda")]
pub struct HcBlockWeights {
    pub hc_norm_ptr: u64,
    pub input_mix_weight_down: LinearProj,
    pub input_mix_weight_up: LinearProj,
    pub block_inject_weight: Option<LinearProj>,
}

/// Shared execution, scratch, and geometry context for single-stream and HyperConnection
/// residual updates across a decoder layer stack.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub struct HcStepContext<'a> {
    pub ex: &'a Warp34Exec,
    pub cublas: &'a CublasHandle,
    pub marlin_ws_ptr: u64,
    pub marlin_ws_ints: usize,
    pub residual_buf: u64,
    pub hc_residual_buf: u64,
    pub hc_inj_weights_buf: u64,
    pub ple_bufs: [u64; 3],
    pub num_tokens: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub h_dim: usize,
    pub eps: f32,
}

/// Optional BF16 hidden-state tap export destination for `DFlash2` / `MTP` verification.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Default)]
pub struct TapExport {
    pub dst: u64,
    pub stride: i32,
    pub offset: i32,
}

#[cfg(feature = "cuda")]
impl HcBlockWeights {
    pub fn forward_mix(&self, ctx: &HcStepContext<'_>, out_mixed_buf: u64) -> Result<()> {
        self.forward_mix_with_targets(ctx, [out_mixed_buf, 0])
    }

    pub fn forward_mix_with_targets(
        &self,
        ctx: &HcStepContext<'_>,
        [out_mixed_buf, out_had64_buf]: [u64; 2],
    ) -> Result<()> {
        self.forward_mix_with_targets_ex(ctx, [out_mixed_buf, out_had64_buf], false)
    }

    pub fn forward_mix_with_targets_ex(
        &self,
        ctx: &HcStepContext<'_>,
        [out_mixed_buf, out_had64_buf]: [u64; 2],
        skip_rmsnorm: bool,
    ) -> Result<()> {
        let ex = ctx.ex;
        let cublas = ctx.cublas;
        let marlin_ws_ptr = ctx.marlin_ws_ptr;
        let marlin_ws_ints = ctx.marlin_ws_ints;
        let hc_residual_buf = ctx.hc_residual_buf;
        let hc_inj_weights_buf = ctx.hc_inj_weights_buf;
        let [ple_buf_a, ple_buf_b, ple_val_buf] = ctx.ple_bufs;
        let num_tokens = ctx.num_tokens;
        let hc_count = ctx.hc_count;
        let low_dim = ctx.hc_lowrank;
        let h_dim = ctx.h_dim;
        let eps = ctx.eps;
        let hc_down_buf = ple_val_buf;
        let hc_inj_raw_buf = ple_val_buf + (num_tokens * low_dim * 2) as u64;
        if !skip_rmsnorm {
            crate::ple::gpu_ops::hc_rmsnorm_f16(
                ex,
                hc_residual_buf,
                self.hc_norm_ptr,
                ple_buf_a,
                0,
                num_tokens,
                hc_count,
                h_dim,
                eps,
            )?;
        }
        // Fuse HC down (`N0 <= 512`, e.g. `hc_lowrank = 320`) + inject (`N1 <= 256`, e.g. `4`)
        // for decode and speculative verification (`num_tokens <= 16`), preserving 0-ULP parity
        // between `M = 1` decode and `M <= 16` speculative verify while keeping `m > 16` prefill
        // on cuBLAS Tensor Cores.
        let fused_dual_hc = match (
            &self.input_mix_weight_down,
            &self.block_inject_weight,
            num_tokens <= 16,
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
            ) if *n0 <= SMALL_N_GEMM_ROUTER_512_MAX_N
                && *n1 <= SMALL_N_GEMM_ALWAYS_MAX_N
                && *k0 == *k1
                && k0.is_multiple_of(SMALL_N_GEMM_K_ALIGN) =>
            {
                Some((*w0, *n0, *w1, *n1, *k0))
            }
            _ => None,
        };
        let (inj_raw_ptr, inj_w_ptr) = if let Some((w0, n0, w1, n1, k)) = fused_dual_hc {
            check_rc(
                // SAFETY: both HC down and inject weights share the same K extent (`ple_buf_a`)
                // and write to disjoint `hc_down_buf` / `hc_inj_raw_buf` regions in `ple_val_buf`.
                unsafe {
                    ffi::warp34_small_n_gemm_dual_f16(
                        ex,
                        ple_buf_a as *const c_void,
                        w0 as *const c_void,
                        hc_down_buf as *mut c_void,
                        n0 as i32,
                        w1 as *const c_void,
                        hc_inj_raw_buf as *mut c_void,
                        n1 as i32,
                        num_tokens as i32,
                        k as i32,
                    )
                },
                "warp34_small_n_gemm_dual_f16 (hc_down + hc_inj)",
            )?;
            (hc_inj_raw_buf, hc_inj_weights_buf)
        } else {
            self.input_mix_weight_down.forward(
                ex,
                cublas,
                marlin_ws_ptr,
                marlin_ws_ints,
                ple_buf_a,
                hc_down_buf,
                num_tokens,
            )?;
            if let Some(inj_proj) = &self.block_inject_weight {
                inj_proj.forward(
                    ex,
                    cublas,
                    marlin_ws_ptr,
                    marlin_ws_ints,
                    ple_buf_a,
                    hc_inj_raw_buf,
                    num_tokens,
                )?;
                (hc_inj_raw_buf, hc_inj_weights_buf)
            } else {
                (0, 0)
            }
        };
        crate::ple::gpu_ops::hc_down_silu_inject_f16(
            ex,
            hc_down_buf,
            hc_down_buf,
            inj_raw_ptr,
            inj_w_ptr,
            0,
            num_tokens,
            low_dim,
            hc_count,
        )?;
        // Fused `hc_up_proj + hc_mix_streams_hadamard` runs 1 token per `blockIdx.y`,
        // preserving 0-ULP batch invariance across `M = 1` decode and `M = 2..16` speculative verify
        // while eliminating the cuBLAS launch and `[M, hc_count * hidden_size]` HBM round-trip.
        if num_tokens <= SMALL_N_GEMM_DECODE_MAX_M
            && low_dim <= 512
            && low_dim.is_multiple_of(8)
            && h_dim.is_multiple_of(64)
            && let LinearProj::DenseF16 {
                weight_ptr: up_w_ptr,
                size_n: up_n,
                size_k: up_k,
            } = self.input_mix_weight_up
            && up_n == hc_count * h_dim
            && up_k == low_dim
        {
            return crate::ple::gpu_ops::hc_up_mix_streams_hadamard_f16(
                ex,
                ple_buf_a,
                hc_down_buf,
                up_w_ptr,
                out_mixed_buf,
                out_had64_buf,
                0,
                num_tokens,
                hc_count,
                h_dim,
                low_dim,
            );
        }
        self.input_mix_weight_up.forward(
            ex,
            cublas,
            marlin_ws_ptr,
            marlin_ws_ints,
            hc_down_buf,
            ple_buf_b,
            num_tokens,
        )?;
        crate::ple::gpu_ops::hc_mix_streams_hadamard_f16(
            ex,
            ple_buf_a,
            ple_buf_b,
            out_mixed_buf,
            out_had64_buf,
            0,
            num_tokens,
            hc_count,
            h_dim,
        )
    }

    pub fn forward_combine(&self, ctx: &HcStepContext<'_>, block_out_buf: u64) -> Result<()> {
        self.forward_combine_with_tap(ctx, block_out_buf, TapExport::default())
    }

    pub fn forward_combine_with_tap(
        &self,
        ctx: &HcStepContext<'_>,
        block_out_buf: u64,
        tap: TapExport,
    ) -> Result<()> {
        self.forward_combine_tap_rmsnorm(ctx, block_out_buf, 0, 0, tap)
    }

    pub fn forward_combine_tap_rmsnorm(
        &self,
        ctx: &HcStepContext<'_>,
        block_out_buf: u64,
        next_norm_weight: u64,
        next_normed_out: u64,
        tap: TapExport,
    ) -> Result<()> {
        crate::ple::gpu_ops::hc_combine_tap_rmsnorm_f16(
            ctx.ex,
            ctx.hc_residual_buf,
            block_out_buf,
            ctx.hc_inj_weights_buf,
            0,
            ctx.hc_residual_buf,
            tap.dst,
            next_norm_weight,
            next_normed_out,
            0,
            ctx.num_tokens,
            ctx.hc_count,
            ctx.h_dim,
            ctx.eps,
            tap.stride,
            tap.offset,
        )
    }
}

/// Per-layer residual stream topology and normalization weights.
#[cfg(feature = "cuda")]
// One value per layer; inline weights avoid extra indirection in the forward loop.
#[allow(clippy::large_enum_variant)]
pub enum LayerResidual {
    /// Single-stream `[num_tokens, h_dim]` residual with `GemmaRMSNorm` (Qwen 3.5 / 3.6).
    SingleStream {
        input_layernorm_ptr: u64,
        post_attention_layernorm_ptr: u64,
    },
    /// Gemma2 / Muse Glimmer sandwich-norm single-stream residual (`GemmaRMSNorm` pre + post
    /// around both attention and FFN, with distinct `post_norm_eps` for the post-norms).
    SandwichStream {
        input_layernorm_ptr: u64,
        post_attention_layernorm_ptr: u64,
        pre_feedforward_layernorm_ptr: u64,
        post_feedforward_layernorm_ptr: u64,
        post_norm_eps: f32,
    },
    /// Multi-stream `[num_tokens, hc_count * h_dim]` HyperConnection residual (Qwen 3.8 / 4).
    HyperConnection {
        attn_hc: HcBlockWeights,
        mlp_hc: HcBlockWeights,
    },
}

#[cfg(feature = "cuda")]
impl LayerResidual {
    #[inline]
    pub fn is_sandwich_stream(&self) -> bool {
        matches!(self, Self::SandwichStream { .. })
    }

    pub fn single_stream_input_norm_ptr(&self) -> Option<u64> {
        match self {
            Self::SingleStream {
                input_layernorm_ptr,
                ..
            }
            | Self::SandwichStream {
                input_layernorm_ptr,
                ..
            } => Some(*input_layernorm_ptr),
            Self::HyperConnection { .. } => None,
        }
    }

    pub fn hc_input_norm_ptr(&self) -> Option<u64> {
        match self {
            Self::SingleStream { .. } | Self::SandwichStream { .. } => None,
            Self::HyperConnection { attn_hc, .. } => Some(attn_hc.hc_norm_ptr),
        }
    }

    pub fn single_stream_post_attn_norm_ptr(&self) -> Option<u64> {
        match self {
            Self::SingleStream {
                post_attention_layernorm_ptr,
                ..
            }
            | Self::SandwichStream {
                post_attention_layernorm_ptr,
                ..
            } => Some(*post_attention_layernorm_ptr),
            Self::HyperConnection { .. } => None,
        }
    }

    pub fn is_single_stream(&self) -> bool {
        matches!(
            self,
            Self::SingleStream { .. } | Self::SandwichStream { .. }
        )
    }

    /// Runs the pre-attention normalization / stream mixing step.
    /// On `SingleStream`, `layer_idx > 0` is a no-op because the preceding layer's
    /// `post_mlp` fused the residual addition with this layer's `input_layernorm`.
    pub fn pre_attn(
        &self,
        layer_idx: usize,
        ctx: &HcStepContext<'_>,
        normed_buf: u64,
    ) -> Result<()> {
        self.pre_attn_with_targets(layer_idx, ctx, [normed_buf, 0])
    }

    pub fn pre_attn_with_targets(
        &self,
        layer_idx: usize,
        ctx: &HcStepContext<'_>,
        [norm_out, norm_had64]: [u64; 2],
    ) -> Result<()> {
        self.pre_attn_with_targets_ex(layer_idx, false, ctx, [norm_out, norm_had64])
    }

    pub fn pre_attn_with_targets_ex(
        &self,
        layer_idx: usize,
        hc_pre_normed: bool,
        ctx: &HcStepContext<'_>,
        [norm_out, norm_had]: [u64; 2],
    ) -> Result<()> {
        self.pre_attn_with_targets_block(layer_idx, hc_pre_normed, ctx, [norm_out, norm_had], 64)
    }

    pub fn pre_attn_with_targets_block(
        &self,
        layer_idx: usize,
        hc_pre_normed: bool,
        ctx: &HcStepContext<'_>,
        [norm_out, norm_had]: [u64; 2],
        had_block: usize,
    ) -> Result<()> {
        match self {
            Self::SingleStream {
                input_layernorm_ptr,
                ..
            }
            | Self::SandwichStream {
                input_layernorm_ptr,
                ..
            } => {
                if layer_idx == 0 {
                    let norm_fn = if had_block == 1024 && norm_had != 0 {
                        ffi::warp34_gemma_rms_norm_hadamard1024_f16
                    } else if had_block == 512 && norm_had != 0 {
                        ffi::warp34_gemma_rms_norm_hadamard512_f16
                    } else {
                        ffi::warp34_gemma_rms_norm_hadamard_f16
                    };
                    check_rc(
                        // SAFETY: `residual_buf`, `norm_out`, and `norm_had` are disjoint
                        // `num_tokens * h_dim` FP16 buffers; `input_layernorm_ptr` holds `h_dim` FP16 elements.
                        unsafe {
                            norm_fn(
                                ctx.ex,
                                ctx.residual_buf as *const c_void,
                                *input_layernorm_ptr as *const c_void,
                                norm_out as *mut c_void,
                                norm_had as *mut c_void,
                                core::ptr::null(),
                                ctx.num_tokens as i32,
                                ctx.h_dim as i32,
                                ctx.eps,
                            )
                        },
                        "warp34_gemma_rms_norm_hadamard_f16",
                    )?;
                }
                Ok(())
            }
            Self::HyperConnection { attn_hc, .. } => {
                attn_hc.forward_mix_with_targets_ex(ctx, [norm_out, norm_had], hc_pre_normed)
            }
        }
    }

    /// Runs the post-attention residual update and pre-MLP normalization / stream mixing step.
    pub fn post_attn_pre_mlp(
        &self,
        ctx: &HcStepContext<'_>,
        tp2: Option<&Tp2Collectives>,
        rank: usize,
        block_out_buf: u64,
        normed_buf: u64,
        preserve_block_out_on_tp2: bool,
    ) -> Result<()> {
        self.post_attn_pre_mlp_with_targets(
            ctx,
            tp2,
            rank,
            block_out_buf,
            [normed_buf, 0],
            preserve_block_out_on_tp2,
        )
    }

    pub fn post_attn_pre_mlp_with_targets(
        &self,
        ctx: &HcStepContext<'_>,
        tp2: Option<&Tp2Collectives>,
        rank: usize,
        block_out_buf: u64,
        [norm_out, norm_had]: [u64; 2],
        preserve_block_out_on_tp2: bool,
    ) -> Result<()> {
        self.post_attn_pre_mlp_with_targets_block(
            ctx,
            tp2,
            rank,
            block_out_buf,
            [norm_out, norm_had],
            64,
            preserve_block_out_on_tp2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_attn_pre_mlp_with_targets_block(
        &self,
        ctx: &HcStepContext<'_>,
        tp2: Option<&Tp2Collectives>,
        rank: usize,
        block_out_buf: u64,
        [norm_out, norm_had64]: [u64; 2],
        had_block: usize,
        preserve_block_out_on_tp2: bool,
    ) -> Result<()> {
        match self {
            Self::SingleStream {
                post_attention_layernorm_ptr,
                ..
            } => {
                if let Some(comm) = tp2 {
                    let ar_out = if preserve_block_out_on_tp2 {
                        block_out_buf
                    } else {
                        0
                    };
                    comm.all_reduce_residual_gemma_rms_norm_hadamard_f16(
                        ctx.ex,
                        block_out_buf,
                        ar_out,
                        ctx.residual_buf,
                        *post_attention_layernorm_ptr,
                        norm_out,
                        norm_had64,
                        0,
                        rank as i32,
                        ctx.num_tokens as i32,
                        ctx.h_dim as i32,
                        ctx.eps,
                        0,
                        0,
                    )
                } else {
                    let norm_fn = if had_block == 1024 && norm_had64 != 0 {
                        ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard1024_f16
                    } else if had_block == 512 && norm_had64 != 0 {
                        ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard512_f16
                    } else {
                        ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard_f16
                    };
                    check_rc(
                        // SAFETY: `block_out_buf`, `residual_buf`, `norm_out`, and `norm_had64` each hold
                        // `num_tokens * h_dim` FP16 elements.
                        unsafe {
                            norm_fn(
                                ctx.ex,
                                block_out_buf as *const c_void,
                                ctx.residual_buf as *mut c_void,
                                *post_attention_layernorm_ptr as *const c_void,
                                norm_out as *mut c_void,
                                norm_had64 as *mut c_void,
                                core::ptr::null_mut(),
                                core::ptr::null(),
                                ctx.num_tokens as i32,
                                ctx.h_dim as i32,
                                ctx.eps,
                                0,
                                0,
                            )
                        },
                        "warp34_fused_add_gemma_rms_norm_tap_hadamard_f16 (post_attn)",
                    )
                }
            }
            Self::SandwichStream {
                post_attention_layernorm_ptr,
                pre_feedforward_layernorm_ptr,
                post_norm_eps,
                ..
            } => {
                let can_fuse_sandwich = (had_block == 0 || had_block == 64 || norm_had64 == 0)
                    && ctx.h_dim <= 8192
                    && ctx.h_dim.is_multiple_of(8);
                if can_fuse_sandwich {
                    if let Some(comm) = tp2 {
                        let ar_out = if preserve_block_out_on_tp2 {
                            block_out_buf
                        } else {
                            0
                        };
                        return comm.all_reduce_sandwich_rms_norm_hadamard_f16(
                            ctx.ex,
                            block_out_buf,
                            ar_out,
                            ctx.residual_buf,
                            *post_attention_layernorm_ptr,
                            *pre_feedforward_layernorm_ptr,
                            norm_out,
                            norm_had64,
                            0,
                            rank as i32,
                            ctx.num_tokens as i32,
                            ctx.h_dim as i32,
                            *post_norm_eps,
                            ctx.eps,
                            1.0,
                            0,
                            0,
                        );
                    }
                    return check_rc(
                        // SAFETY: `block_out_buf`, `residual_buf`, `norm_out`, and `norm_had64` each
                        // hold `num_tokens * h_dim` 16-byte-aligned FP16 elements.
                        unsafe {
                            ffi::warp34_fused_sandwich_add_rms_norm_tap_hadamard_f16(
                                ctx.ex,
                                block_out_buf as *const c_void,
                                ctx.residual_buf as *mut c_void,
                                *post_attention_layernorm_ptr as *const c_void,
                                *pre_feedforward_layernorm_ptr as *const c_void,
                                norm_out as *mut c_void,
                                norm_had64 as *mut c_void,
                                core::ptr::null_mut(),
                                core::ptr::null(),
                                ctx.num_tokens as i32,
                                ctx.h_dim as i32,
                                *post_norm_eps,
                                ctx.eps,
                                1.0,
                                0,
                                0,
                            )
                        },
                        "warp34_fused_sandwich_add_rms_norm_tap_hadamard_f16 (post_attn)",
                    );
                }
                if let Some(comm) = tp2 {
                    comm.all_reduce_chunked_f16(
                        ctx.ex,
                        block_out_buf,
                        block_out_buf,
                        rank as i32,
                        ctx.num_tokens * ctx.h_dim,
                    )?;
                }
                check_rc(
                    // SAFETY: `block_out_buf` holds `num_tokens * h_dim` FP16s; in-place RMSNorm
                    // completes its block reduction before writing output.
                    unsafe {
                        ffi::warp34_gemma_rms_norm_f16(
                            ctx.ex,
                            block_out_buf as *const c_void,
                            *post_attention_layernorm_ptr as *const c_void,
                            block_out_buf as *mut c_void,
                            core::ptr::null(),
                            ctx.num_tokens as i32,
                            ctx.h_dim as i32,
                            *post_norm_eps,
                        )
                    },
                    "warp34_gemma_rms_norm_f16 (sandwich post_attn)",
                )?;
                let norm_fn = if had_block == 1024 && norm_had64 != 0 {
                    ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard1024_f16
                } else if had_block == 512 && norm_had64 != 0 {
                    ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard512_f16
                } else {
                    ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard_f16
                };
                check_rc(
                    // SAFETY: `block_out_buf`, `residual_buf`, `norm_out`, and `norm_had64` each
                    // hold `num_tokens * h_dim` FP16 elements.
                    unsafe {
                        norm_fn(
                            ctx.ex,
                            block_out_buf as *const c_void,
                            ctx.residual_buf as *mut c_void,
                            *pre_feedforward_layernorm_ptr as *const c_void,
                            norm_out as *mut c_void,
                            norm_had64 as *mut c_void,
                            core::ptr::null_mut(),
                            core::ptr::null(),
                            ctx.num_tokens as i32,
                            ctx.h_dim as i32,
                            ctx.eps,
                            0,
                            0,
                        )
                    },
                    "warp34_fused_add_gemma_rms_norm_tap_hadamard_f16 (sandwich pre_ffn)",
                )
            }
            Self::HyperConnection { attn_hc, mlp_hc } => {
                if let Some(comm) = tp2 {
                    let ar_out = if preserve_block_out_on_tp2 {
                        block_out_buf
                    } else {
                        0
                    };
                    comm.all_reduce_hc_combine_tap_f16(
                        ctx.ex,
                        ctx.hc_residual_buf,
                        block_out_buf,
                        ar_out,
                        ctx.hc_inj_weights_buf,
                        0,
                        ctx.hc_residual_buf,
                        0,
                        0,
                        rank as i32,
                        ctx.num_tokens as i32,
                        ctx.hc_count as i32,
                        ctx.h_dim as i32,
                        0,
                        0,
                    )?;
                } else {
                    attn_hc.forward_combine_tap_rmsnorm(
                        ctx,
                        block_out_buf,
                        mlp_hc.hc_norm_ptr,
                        ctx.ple_bufs[0],
                        TapExport::default(),
                    )?;
                }
                mlp_hc.forward_mix_with_targets_ex(ctx, [norm_out, norm_had64], tp2.is_none())
            }
        }
    }

    /// Runs the post-MLP residual update (fusing the next layer's input norm or final norm on `SingleStream`).
    pub fn post_mlp(
        &self,
        ctx: &HcStepContext<'_>,
        tp2: Option<&Tp2Collectives>,
        rank: usize,
        mlp_out_buf: u64,
        [next_norm_weight, next_norm_out]: [u64; 2],
        tap: TapExport,
    ) -> Result<()> {
        self.post_mlp_with_targets(
            ctx,
            tp2,
            rank,
            mlp_out_buf,
            [next_norm_weight, next_norm_out, 0],
            tap,
        )
    }

    pub fn post_mlp_with_targets(
        &self,
        ctx: &HcStepContext<'_>,
        tp2: Option<&Tp2Collectives>,
        rank: usize,
        mlp_out_buf: u64,
        [next_norm_weight, next_norm_out, next_norm_had64]: [u64; 3],
        tap: TapExport,
    ) -> Result<()> {
        self.post_mlp_with_targets_block(
            ctx,
            tp2,
            rank,
            mlp_out_buf,
            [next_norm_weight, next_norm_out, next_norm_had64],
            64,
            tap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_mlp_with_targets_block(
        &self,
        ctx: &HcStepContext<'_>,
        tp2: Option<&Tp2Collectives>,
        rank: usize,
        mlp_out_buf: u64,
        [next_norm_weight, next_norm_out, next_norm_had64]: [u64; 3],
        next_had_block: usize,
        tap: TapExport,
    ) -> Result<()> {
        self.post_mlp_with_targets_block_ex(
            ctx,
            tp2,
            rank,
            mlp_out_buf,
            [next_norm_weight, next_norm_out, next_norm_had64],
            next_had_block,
            tap,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_mlp_with_targets_block_ex(
        &self,
        ctx: &HcStepContext<'_>,
        tp2: Option<&Tp2Collectives>,
        rank: usize,
        mlp_out_buf: u64,
        [next_norm_weight, next_norm_out, next_norm_had64]: [u64; 3],
        next_had_block: usize,
        tap: TapExport,
        next_norm_gemma_offset: bool,
    ) -> Result<()> {
        match self {
            Self::SingleStream { .. } => {
                if let Some(comm) = tp2 {
                    comm.all_reduce_residual_gemma_rms_norm_hadamard_f16(
                        ctx.ex,
                        mlp_out_buf,
                        0,
                        ctx.residual_buf,
                        next_norm_weight,
                        next_norm_out,
                        next_norm_had64,
                        tap.dst,
                        rank as i32,
                        ctx.num_tokens as i32,
                        ctx.h_dim as i32,
                        ctx.eps,
                        tap.stride,
                        tap.offset,
                    )
                } else {
                    let norm_fn = if next_had_block == 1024 && next_norm_had64 != 0 {
                        ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard1024_f16
                    } else if next_had_block == 512 && next_norm_had64 != 0 {
                        ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard512_f16
                    } else {
                        ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard_f16
                    };
                    check_rc(
                        // SAFETY: `mlp_out_buf`, `residual_buf`, `next_norm_out`, and `next_norm_had64` hold
                        // `num_tokens * h_dim` FP16 elements; `tap.dst` is 0 or a validated BF16 tap buffer.
                        unsafe {
                            norm_fn(
                                ctx.ex,
                                mlp_out_buf as *const c_void,
                                ctx.residual_buf as *mut c_void,
                                next_norm_weight as *const c_void,
                                next_norm_out as *mut c_void,
                                next_norm_had64 as *mut c_void,
                                tap.dst as *mut c_void,
                                core::ptr::null(),
                                ctx.num_tokens as i32,
                                ctx.h_dim as i32,
                                ctx.eps,
                                tap.stride,
                                tap.offset,
                            )
                        },
                        "warp34_fused_add_gemma_rms_norm_tap_hadamard_f16 (post_mlp)",
                    )
                }
            }
            Self::SandwichStream {
                post_feedforward_layernorm_ptr,
                post_norm_eps,
                ..
            } => {
                let can_fuse_sandwich = next_norm_weight != 0
                    && (next_had_block == 0 || next_had_block == 64 || next_norm_had64 == 0)
                    && ctx.h_dim <= 8192
                    && ctx.h_dim.is_multiple_of(8);
                if can_fuse_sandwich {
                    let next_bias = if next_norm_gemma_offset {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    let had64_dst = if next_norm_gemma_offset {
                        next_norm_had64
                    } else {
                        0
                    };
                    if let Some(comm) = tp2 {
                        return comm.all_reduce_sandwich_rms_norm_hadamard_f16(
                            ctx.ex,
                            mlp_out_buf,
                            0,
                            ctx.residual_buf,
                            *post_feedforward_layernorm_ptr,
                            next_norm_weight,
                            next_norm_out,
                            had64_dst,
                            tap.dst,
                            rank as i32,
                            ctx.num_tokens as i32,
                            ctx.h_dim as i32,
                            *post_norm_eps,
                            ctx.eps,
                            next_bias,
                            tap.stride,
                            tap.offset,
                        );
                    }
                    return check_rc(
                        // SAFETY: `mlp_out_buf`, `residual_buf`, `next_norm_out`, and `had64_dst`
                        // hold `num_tokens * h_dim` 16-byte-aligned FP16 elements; `tap.dst` is 0 or valid.
                        unsafe {
                            ffi::warp34_fused_sandwich_add_rms_norm_tap_hadamard_f16(
                                ctx.ex,
                                mlp_out_buf as *const c_void,
                                ctx.residual_buf as *mut c_void,
                                *post_feedforward_layernorm_ptr as *const c_void,
                                next_norm_weight as *const c_void,
                                next_norm_out as *mut c_void,
                                had64_dst as *mut c_void,
                                tap.dst as *mut c_void,
                                core::ptr::null(),
                                ctx.num_tokens as i32,
                                ctx.h_dim as i32,
                                *post_norm_eps,
                                ctx.eps,
                                next_bias,
                                tap.stride,
                                tap.offset,
                            )
                        },
                        "warp34_fused_sandwich_add_rms_norm_tap_hadamard_f16 (post_mlp)",
                    );
                }
                if let Some(comm) = tp2 {
                    comm.all_reduce_chunked_f16(
                        ctx.ex,
                        mlp_out_buf,
                        mlp_out_buf,
                        rank as i32,
                        ctx.num_tokens * ctx.h_dim,
                    )?;
                }
                check_rc(
                    // SAFETY: `mlp_out_buf` holds `num_tokens * h_dim` FP16 elements; in-place
                    // RMSNorm finishes its reduction before writing output.
                    unsafe {
                        ffi::warp34_gemma_rms_norm_f16(
                            ctx.ex,
                            mlp_out_buf as *const c_void,
                            *post_feedforward_layernorm_ptr as *const c_void,
                            mlp_out_buf as *mut c_void,
                            core::ptr::null(),
                            ctx.num_tokens as i32,
                            ctx.h_dim as i32,
                            *post_norm_eps,
                        )
                    },
                    "warp34_gemma_rms_norm_f16 (sandwich post_ffn)",
                )?;
                if next_norm_gemma_offset {
                    let norm_fn = if next_had_block == 1024 && next_norm_had64 != 0 {
                        ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard1024_f16
                    } else if next_had_block == 512 && next_norm_had64 != 0 {
                        ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard512_f16
                    } else {
                        ffi::warp34_fused_add_gemma_rms_norm_tap_hadamard_f16
                    };
                    check_rc(
                        // SAFETY: `mlp_out_buf`, `residual_buf`, `next_norm_out`, and `next_norm_had64`
                        // hold `num_tokens * h_dim` FP16 elements; `tap.dst` is 0 or a validated BF16 tap buffer.
                        unsafe {
                            norm_fn(
                                ctx.ex,
                                mlp_out_buf as *const c_void,
                                ctx.residual_buf as *mut c_void,
                                next_norm_weight as *const c_void,
                                next_norm_out as *mut c_void,
                                next_norm_had64 as *mut c_void,
                                tap.dst as *mut c_void,
                                core::ptr::null(),
                                ctx.num_tokens as i32,
                                ctx.h_dim as i32,
                                ctx.eps,
                                tap.stride,
                                tap.offset,
                            )
                        },
                        "warp34_fused_add_gemma_rms_norm_tap_hadamard_f16 (sandwich post_mlp)",
                    )
                } else {
                    check_rc(
                        // SAFETY: `mlp_out_buf`, `residual_buf`, and `next_norm_out` hold
                        // `num_tokens * h_dim` FP16 elements; `next_norm_weight` holds `h_dim` FP16s.
                        unsafe {
                            ffi::warp34_fused_add_rms_norm_f16(
                                ctx.ex,
                                mlp_out_buf as *const c_void,
                                ctx.residual_buf as *mut c_void,
                                next_norm_weight as *const c_void,
                                next_norm_out as *mut c_void,
                                core::ptr::null(),
                                ctx.num_tokens as i32,
                                ctx.h_dim as i32,
                                ctx.eps,
                            )
                        },
                        "warp34_fused_add_rms_norm_f16 (sandwich final_norm)",
                    )?;
                    if tap.dst != 0 {
                        check_rc(
                            // SAFETY: `residual_buf` holds `num_tokens * h_dim` FP16s; `tap.dst` holds BF16 taps.
                            unsafe {
                                ffi::warp34_tap_add_f16_to_bf16(
                                    ctx.ex,
                                    ctx.residual_buf as *const c_void,
                                    core::ptr::null(),
                                    tap.dst as *mut c_void,
                                    ctx.num_tokens as i32,
                                    ctx.h_dim as i32,
                                    tap.stride,
                                    tap.offset,
                                )
                            },
                            "warp34_tap_add_f16_to_bf16 (sandwich final_norm)",
                        )?;
                    }
                    Ok(())
                }
            }
            Self::HyperConnection { mlp_hc, .. } => {
                if let Some(comm) = tp2 {
                    comm.all_reduce_hc_combine_tap_f16(
                        ctx.ex,
                        ctx.hc_residual_buf,
                        mlp_out_buf,
                        0,
                        ctx.hc_inj_weights_buf,
                        0,
                        ctx.hc_residual_buf,
                        tap.dst,
                        0,
                        rank as i32,
                        ctx.num_tokens as i32,
                        ctx.hc_count as i32,
                        ctx.h_dim as i32,
                        tap.stride,
                        tap.offset,
                    )
                } else {
                    mlp_hc.forward_combine_tap_rmsnorm(
                        ctx,
                        mlp_out_buf,
                        next_norm_weight,
                        next_norm_out,
                        tap,
                    )
                }
            }
        }
    }
}

/// Returns `true` when a `GemmaRMSNorm` weight vector (`scale = 1 + w`) has random Hadamard
/// pre-signs (`signs_h ∈ {-1, +1}`) folded into it (`1 + w < 0` on roughly half of channels).
///
/// Standard unsigned `GemmaRMSNorm` weights satisfy `1 + w >= 0` (`w >= -1`), whereas checkpoints
/// with folded `lm_head` Hadamard pre-signs (such as Ternary Bonsai) negate ~50% of channels so
/// speculative MTP `pre_fc_norm_hidden` must consume pre-norm residuals instead of post-norm outputs.
#[inline]
pub fn gemma_rms_norm_has_folded_signs(f16_bits: &[u16]) -> bool {
    if f16_bits.is_empty() {
        return false;
    }
    let neg_scale_count = f16_bits
        .iter()
        .filter(|&&bits| (bits & 0x8000) != 0 && (0x3C01..0x7C00).contains(&(bits & 0x7FFF)))
        .count();
    neg_scale_count.saturating_mul(4) >= f16_bits.len()
}

/// Final pre-LM-head residual normalization / stream mixer.
#[cfg(feature = "cuda")]
#[allow(clippy::large_enum_variant)]
pub enum FinalResidual {
    /// Single-stream RMSNorm (`[num_tokens, h_dim] -> [num_tokens, h_dim]`).
    SingleStream {
        norm_ptr: u64,
        norm_has_folded_signs: bool,
        /// `true` for GemmaRMSNorm (`scale = 1 + w`, Qwen); `false` for plain RMSNorm (`scale = w`, Muse Glimmer).
        gemma_offset: bool,
    },
    /// Multi-stream HyperConnection mixer (`[num_tokens, hc_count * h_dim] -> [num_tokens, h_dim]`).
    HyperConnection { mixer: HcBlockWeights },
}

#[cfg(feature = "cuda")]
impl FinalResidual {
    pub fn single_stream_norm_ptr(&self) -> Option<u64> {
        match self {
            Self::SingleStream { norm_ptr, .. } => Some(*norm_ptr),
            Self::HyperConnection { .. } => None,
        }
    }

    pub fn single_stream_gemma_offset(&self) -> bool {
        match self {
            Self::SingleStream { gemma_offset, .. } => *gemma_offset,
            Self::HyperConnection { .. } => true,
        }
    }

    pub fn hc_norm_ptr(&self) -> Option<u64> {
        match self {
            Self::SingleStream { .. } => None,
            Self::HyperConnection { mixer } => Some(mixer.hc_norm_ptr),
        }
    }

    pub fn is_hyper_connection(&self) -> bool {
        matches!(self, Self::HyperConnection { .. })
    }

    /// True when MTP `pre_fc_norm_hidden` consumes the pre-final-norm residual stream rather than
    /// the post-norm `lm_head` input (HyperConnection multi-stream stacks and single-stream models
    /// whose `model.norm` / `mtp.norm` weights have Hadamard `signs_h` folded in).
    pub fn exports_pre_norm_hidden(&self) -> bool {
        match self {
            Self::SingleStream {
                norm_has_folded_signs,
                ..
            } => *norm_has_folded_signs,
            Self::HyperConnection { .. } => true,
        }
    }

    /// Initializes the multi-stream residual buffer from `embed_buf` (`[num_tokens, h_dim]`)
    /// when `HyperConnection` is active; no-op on `SingleStream`.
    pub fn init_streams(
        &self,
        ex: &Warp34Exec,
        embed_buf: u64,
        hc_residual_buf: u64,
        num_tokens: usize,
        hc_count: usize,
        h_dim: usize,
    ) -> Result<()> {
        match self {
            Self::SingleStream { .. } => Ok(()),
            Self::HyperConnection { .. } => crate::ple::gpu_ops::hc_init_streams_f16(
                ex,
                embed_buf,
                hc_residual_buf,
                0,
                num_tokens,
                hc_count,
                h_dim,
            ),
        }
    }

    /// Completes the final normalization / stream collapse after the layer stack.
    /// On `SingleStream`, the last layer's `post_mlp` already wrote `final_norm_out_buf`.
    /// On `HyperConnection`, exports `hc_residual_buf` (`[num_tokens, hc_count * h_dim]`) to
    /// `last_final_hidden_f16` (if enabled) and collapses `hc_residual_buf -> final_norm_out_buf`.
    pub fn finish_stack(
        &self,
        ctx: &HcStepContext<'_>,
        stream: &CudaStream,
        final_norm_out_buf: u64,
        last_final_hidden_f16: Option<&DeviceBuffer>,
    ) -> Result<()> {
        self.finish_stack_ex(
            ctx,
            stream,
            final_norm_out_buf,
            last_final_hidden_f16,
            false,
        )
    }

    pub fn finish_stack_ex(
        &self,
        ctx: &HcStepContext<'_>,
        stream: &CudaStream,
        final_norm_out_buf: u64,
        last_final_hidden_f16: Option<&DeviceBuffer>,
        hc_pre_normed: bool,
    ) -> Result<()> {
        match self {
            Self::SingleStream {
                norm_has_folded_signs,
                ..
            } => {
                if *norm_has_folded_signs
                    && let Some(final_h_buf) = last_final_hidden_f16
                    && ctx.num_tokens * ctx.h_dim * 2 <= final_h_buf.len_bytes
                {
                    check_rc(
                        // SAFETY: `residual_buf` and `final_h_buf` hold at least
                        // `num_tokens * h_dim * 2` bytes on `stream`.
                        unsafe {
                            ffi::warp34_memcpy_d2d_async(
                                final_h_buf.addr() as *mut c_void,
                                ctx.residual_buf as *const c_void,
                                ctx.num_tokens * ctx.h_dim * 2,
                                stream.handle,
                            )
                        },
                        "export pre-norm last_final_hidden_f16",
                    )?;
                }
                Ok(())
            }
            Self::HyperConnection { mixer } => {
                if let Some(final_h_buf) = last_final_hidden_f16
                    && ctx.num_tokens * ctx.hc_count * ctx.h_dim * 2 <= final_h_buf.len_bytes
                {
                    check_rc(
                        // SAFETY: `hc_residual_buf` and `final_h_buf` hold at least
                        // `num_tokens * hc_count * h_dim * 2` bytes.
                        unsafe {
                            ffi::warp34_memcpy_d2d_async(
                                final_h_buf.addr() as *mut c_void,
                                ctx.hc_residual_buf as *const c_void,
                                ctx.num_tokens * ctx.hc_count * ctx.h_dim * 2,
                                stream.handle,
                            )
                        },
                        "export pre-mixer last_final_hidden_f16",
                    )?;
                }
                let mut mix_ctx = *ctx;
                mix_ctx.hc_inj_weights_buf = 0;
                mixer.forward_mix_with_targets_ex(&mix_ctx, [final_norm_out_buf, 0], hc_pre_normed)
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
pub enum PleInput {
    Bf16,
    F8 { scale: f32 },
    Lut4 { lut: u64, group_size: usize },
}

#[cfg(feature = "cuda")]
pub struct PleLayerWeights {
    pub key_proj: LinearProj,
    pub value_proj: LinearProj,
    pub norm_key_ptr: u64,
    pub norm_query_ptr: u64,
    pub norm_conv_ptr: u64,
    pub conv1d_weight_ptr: u64,
    pub input: PleInput,
    pub ngram_heads: usize,
}

#[cfg(feature = "cuda")]
impl PleLayerWeights {
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        ex: &Warp34Exec,
        cublas: &CublasHandle,
        marlin_ws_ptr: u64,
        marlin_ws_ints: usize,
        ple_staging_ptr: u64,
        hc_residual_buf: u64,
        normed_buf: u64,
        ple_buf_a: u64,
        ple_buf_b: u64,
        ple_val_buf: u64,
        ple_conv_state_ptr: u64,
        gdn_batch: &ffi::Warp34GdnBatch,
        num_tokens: usize,
        hc_count: usize,
        h_dim: usize,
        eps: f32,
    ) -> Result<()> {
        let total_dim = hc_count * h_dim;
        let ple_embed_dim = self.key_proj.size_k();
        let fuse_ple_in_h64 = !matches!(self.input, PleInput::Bf16)
            && ple_embed_dim.is_multiple_of(HADAMARD_BLOCK_64)
            && self.key_proj.can_fuse_h64_from_producer()
            && self.value_proj.can_fuse_h64_from_producer();
        match self.input {
            PleInput::Bf16 => {
                check_rc(
                    // SAFETY: staging and FP16 projection input both hold num_tokens * ple_embed_dim words.
                    unsafe {
                        ffi::warp34_cast_bf16_to_f16(
                            ex,
                            ple_staging_ptr as *const c_void,
                            ple_val_buf as *mut c_void,
                            (num_tokens * ple_embed_dim) as i64,
                        )
                    },
                    "PLE BF16 to FP16",
                )?;
            }
            PleInput::Lut4 { lut, group_size } => {
                let num_heads = self.ngram_heads.max(1);
                let head_dim = ple_embed_dim / num_heads;
                let dequant_lut4 = if fuse_ple_in_h64 {
                    crate::ple::gpu_ops::ple_dequant_lut4_hadamard_to_f16
                } else {
                    crate::ple::gpu_ops::ple_dequant_lut4_to_f16
                };
                dequant_lut4(
                    ex,
                    ple_staging_ptr,
                    lut,
                    ple_val_buf,
                    0,
                    num_tokens,
                    num_heads,
                    head_dim,
                    group_size,
                )?;
            }
            PleInput::F8 { scale } => {
                let dequant_f8 = if fuse_ple_in_h64 {
                    crate::ple::gpu_ops::ple_dequant_f8_hadamard_to_f16
                } else {
                    crate::ple::gpu_ops::ple_dequant_f8_to_f16
                };
                dequant_f8(
                    ex,
                    ple_staging_ptr,
                    ple_val_buf,
                    0,
                    num_tokens,
                    ple_embed_dim,
                    scale,
                )?;
            }
        }
        if fuse_ple_in_h64 {
            self.key_proj.forward_prerotated(
                ex,
                cublas,
                marlin_ws_ptr,
                marlin_ws_ints,
                ple_val_buf,
                ple_buf_a,
                num_tokens,
            )?;
            self.value_proj.forward_prerotated(
                ex,
                cublas,
                marlin_ws_ptr,
                marlin_ws_ints,
                ple_val_buf,
                normed_buf,
                num_tokens,
            )?;
        } else {
            self.key_proj.forward(
                ex,
                cublas,
                marlin_ws_ptr,
                marlin_ws_ints,
                ple_val_buf,
                ple_buf_a,
                num_tokens,
            )?;
            self.value_proj.forward(
                ex,
                cublas,
                marlin_ws_ptr,
                marlin_ws_ints,
                ple_val_buf,
                normed_buf,
                num_tokens,
            )?;
        }
        crate::ple::gpu_ops::hc_rmsnorm_f16(
            ex,
            ple_buf_a,
            self.norm_key_ptr,
            ple_buf_a,
            0,
            num_tokens,
            hc_count,
            h_dim,
            eps,
        )?;
        crate::ple::gpu_ops::hc_rmsnorm_f16(
            ex,
            hc_residual_buf,
            self.norm_query_ptr,
            ple_buf_b,
            0,
            num_tokens,
            hc_count,
            h_dim,
            eps,
        )?;
        crate::ple::gpu_ops::ple_signed_sqrt_gate_norm_add_f16(
            ex,
            ple_buf_b,
            ple_buf_a,
            normed_buf,
            0,
            hc_residual_buf,
            self.norm_conv_ptr,
            ple_buf_b,
            0,
            num_tokens,
            hc_count,
            h_dim,
            crate::ple::PLE_SIGNED_SQRT_GATE_EPS,
            eps,
        )?;
        crate::ple::gpu_ops::ple_dilated_conv1d_add_f16(
            ex,
            ple_buf_b,
            self.conv1d_weight_ptr,
            ple_conv_state_ptr,
            0,
            hc_residual_buf,
            gdn_batch,
            total_dim,
        )
    }
}

#[cfg(feature = "cuda")]
pub struct GdnLayerWeights {
    pub layer_id: usize,
    pub gdn_layer_ordinal: usize,
    pub in_proj_qkvz: LinearProj,
    pub in_proj_ba: LinearProj,
    pub out_proj: LinearProj,
    pub conv_weight_ptr: u64,
    pub a_log_ptr: u64,
    pub dt_bias_ptr: u64,
    pub norm_weight_ptr: u64,
}

#[cfg(feature = "cuda")]
pub enum LayerBlockWeights {
    FullAttention(FullAttentionLayerWeights),
    LinearAttention(GdnLayerWeights),
}

#[cfg(feature = "cuda")]
impl LayerBlockWeights {
    /// Returns `[unrotated_out, had64_out]` targets for the pre-attention norm / stream mixer.
    pub fn pre_attn_norm_targets(
        &self,
        normed_buf: u64,
        ex: &Warp34Exec,
        rows: usize,
        h_dim: usize,
    ) -> [u64; 2] {
        self.pre_attn_norm_targets_with_block(normed_buf, ex, rows, h_dim, false)
            .0
    }

    #[inline]
    pub fn pre_attn_norm_targets_with_block(
        &self,
        normed_buf: u64,
        ex: &Warp34Exec,
        rows: usize,
        h_dim: usize,
        allow_h512: bool,
    ) -> ([u64; 2], usize) {
        self.pre_attn_norm_targets_with_block_max_h(
            normed_buf,
            ex,
            rows,
            h_dim,
            allow_h512,
            PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE,
        )
    }

    pub fn pre_attn_norm_targets_with_block_max_h(
        &self,
        normed_buf: u64,
        ex: &Warp34Exec,
        rows: usize,
        h_dim: usize,
        allow_h512: bool,
        max_h: usize,
    ) -> ([u64; 2], usize) {
        match self {
            Self::FullAttention(fa) => fa.pre_attn_norm_targets_with_block_max_h(
                normed_buf, ex, rows, h_dim, allow_h512, max_h,
            ),
            Self::LinearAttention(gdn) => {
                let had_block = if h_dim <= PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE
                    && h_dim.is_multiple_of(HADAMARD_BLOCK_64)
                    && gdn.in_proj_qkvz.can_fuse_h64_from_producer()
                {
                    HADAMARD_BLOCK_64
                } else if allow_h512
                    && h_dim <= PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE
                    && h_dim.is_multiple_of(512)
                    && gdn.in_proj_qkvz.can_fuse_h512_from_producer()
                {
                    512
                } else if allow_h512
                    && h_dim <= PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE
                    && h_dim.is_multiple_of(1024)
                    && gdn.in_proj_qkvz.can_fuse_h1024_from_producer()
                {
                    1024
                } else {
                    0
                };
                if had_block > 0
                    && ex.scratch_ptr != 0
                    && ex
                        .scratch_ptr
                        .is_multiple_of(HADAMARD_WORKSPACE_ALIGN_BYTES as u64)
                    && ex.scratch_size >= rows.saturating_mul(h_dim).saturating_mul(FP16_ELEM_BYTES)
                {
                    ([normed_buf, ex.scratch_ptr], had_block)
                } else {
                    ([normed_buf, 0], 0)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::gemma_rms_norm_has_folded_signs;

    #[test]
    fn gemma_rms_norm_folded_signs_distinguishes_unsigned_and_signed_norms() {
        assert!(!gemma_rms_norm_has_folded_signs(&[]));
        // Unsigned GemmaRMSNorm (`w >= -1.0`, `1 + w >= 0.0`): 0.0, -0.5, -1.0, +0.25.
        let unsigned = [
            0x0000u16, 0xB800, 0xBC00, 0x3400, 0x3C00, 0xB400, 0x0000, 0x3800,
        ];
        assert!(!gemma_rms_norm_has_folded_signs(&unsigned));
        // Single noisy channel < -1.0 out of 8 (12.5% < 25%) does not false-trigger.
        let one_outlier = [
            0xBC01u16, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000,
        ];
        assert!(!gemma_rms_norm_has_folded_signs(&one_outlier));
        // Folded Rademacher `signs_h` (`w = gamma * signs_h - 1.0`, ~50% < -1.0, e.g. -2.0 = 0xC000).
        let signed = [
            0xC000u16, 0x0000, 0xC100, 0x3400, 0xBC01, 0x3800, 0xC200, 0x0000,
        ];
        assert!(gemma_rms_norm_has_folded_signs(&signed));
        // Non-finite negative bit patterns (`-inf` = 0xFC00, `-NaN` = 0xFE00) are ignored.
        let non_finite = [0xFC00u16, 0xFE00, 0xFC00, 0xFE00];
        assert!(!gemma_rms_norm_has_folded_signs(&non_finite));
    }
}
