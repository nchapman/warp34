use core::ffi::c_void;
use warp34_kernels::ffi::{self, WARP34_ATTN_MASK_CAUSAL, Warp34AttentionBatch};

use crate::cuda::{CudaGraph, Result, Tp2Collectives, check_rc};
use crate::model::{FfnBlockWeights, HcStepContext, Qwen3_5ModelRank, TapExport, loader_err};

use super::{BATCHED_MTP_META_I32_LEN, MAX_MTP_BATCH_SLOTS, MtpInputFusion, Qwen3_5MtpRank};

const MAX_CACHED_BATCHED_PROPOSE_GRAPHS: usize = 16;

struct BatchedProposeBufs {
    normed_buf: u64,
    fc_embed_buf: u64,
    embed: u64,
    concat: u64,
    hc_norm_buf: u64,
    hc_residual_buf: u64,
    hc_inj_weights_buf: u64,
    hc_scratch_a: u64,
    hc_scratch_b: u64,
    hc_scratch_c: u64,
    qkv_proj_buf: u64,
    q_buf: u64,
    k_buf: u64,
    gate_buf: u64,
    attn_out_buf: u64,
    gated_attn_buf: u64,
    block_out_buf: u64,
    mlp_out_buf: u64,
    qsa_qk_buf: u64,
    qsa_q_buf: u64,
    qsa_k_buf: u64,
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
    logits_buf: u64,
    local_id: u64,
    local_val: u64,
    global_val: u64,
}

/// Per-slot shifted token span for batched multi-slot MTP `KV`-only ingest.
pub(crate) struct MtpIngestSlice<'a> {
    pub slot: usize,
    pub tokens: &'a [i32],
}

impl Qwen3_5MtpRank {
    fn validate_distinct_batch_slots(&self, slots: &[usize], extra_tokens: &[usize]) -> Result<()> {
        let slot_count = self.batch_slot_count();
        if !self.batch_mode
            || !self.supports_cuda_graph()
            || slots.len() != extra_tokens.len()
            || slots.len() > self.max_batch_rows
        {
            return Err(loader_err("invalid batched MTP slot configuration"));
        }
        let mut seen = 0u16;
        for (&slot, &extra) in slots.iter().zip(extra_tokens) {
            let slot_cap = self.slot_capacity(slot);
            if slot >= slot_count
                || slot >= 16
                || slot_cap < 32
                || (seen & (1u16 << slot)) != 0
                || self.slot_len(slot) != self.slot_committed(slot)
                || self.slot_len(slot).saturating_add(extra) > slot_cap
            {
                return Err(loader_err("invalid or duplicate MTP batch slot state"));
            }
            seen |= 1u16 << slot;
        }
        Ok(())
    }

    /// Populates `mtp.layers.0` KV cache rows across multiple active batch slots in a single
    /// batched pass (`embed` -> `rms_norm` -> `concat_fc` -> `qkv_proj` -> `rope` -> `kv_write`)
    /// without synchronizing the target stream.
    pub(crate) fn ingest_kv_only_multi_slot_no_sync(
        &mut self,
        t: &Qwen3_5ModelRank,
        slices: &[MtpIngestSlice<'_>],
        packed_hidden: u64,
    ) -> Result<()> {
        let nonempty: Vec<&MtpIngestSlice<'_>> =
            slices.iter().filter(|s| !s.tokens.is_empty()).collect();
        if nonempty.is_empty() {
            return Ok(());
        }
        if t.embed_tokens_ptr != self.target_embedding {
            return Err(loader_err("MTP target rank mismatch"));
        }
        let slots: Vec<usize> = nonempty.iter().map(|s| s.slot).collect();
        let lens: Vec<usize> = nonempty.iter().map(|s| s.tokens.len()).collect();
        self.validate_distinct_batch_slots(&slots, &lens)?;
        let total_tokens: usize = lens.iter().sum();
        let span = total_tokens
            .checked_mul(self.hidden_size)
            .and_then(|n| n.checked_mul(2));
        if total_tokens > self.max_batch_rows
            || packed_hidden == 0
            || !packed_hidden.is_multiple_of(2)
            || span
                .and_then(|n| packed_hidden.checked_add(n as u64))
                .is_none()
            || nonempty.iter().any(|s| {
                s.tokens
                    .iter()
                    .any(|&id| id < 0 || id as usize >= t.cfg.vocab_size)
            })
        {
            return Err(loader_err("invalid multi-slot MTP ingest rows"));
        }

        t.device.make_current()?;
        self.scratch.reset();
        let h_dim = t.cfg.hidden_size;
        let hc_count = self.hidden_size / h_dim;
        let hc_lowrank = t.cfg.hc_lowrank.max(1);
        let head_dim = t.cfg.head_dim;
        let local_q_heads = t.cfg.num_attention_heads / t.tp_size;
        let local_kv_heads = t.cfg.local_kv_heads(t.tp_size);
        let q_gate_dim = local_q_heads * head_dim * 2;
        let kv_dim = local_kv_heads * head_dim;

        let embed = self.scratch.alloc_aligned(total_tokens * h_dim * 2)?;
        let norm_e = self.scratch.alloc_aligned(total_tokens * h_dim * 2)?;
        let fc_embed_buf = self.scratch.alloc_aligned(total_tokens * h_dim * 2)?;
        let concat = self.scratch.alloc_aligned(total_tokens * 2 * h_dim * 2)?;
        let hc_norm_buf = self
            .scratch
            .alloc_aligned(total_tokens * hc_count * h_dim * 2)?;
        let hc_residual_buf = self
            .scratch
            .alloc_aligned(total_tokens * hc_count * h_dim * 2)?;
        let hc_inj_weights_buf = self.scratch.alloc_aligned(total_tokens * hc_count * 4)?;
        let hc_scratch_a = self
            .scratch
            .alloc_aligned(total_tokens * hc_count * h_dim * 2)?;
        let hc_scratch_b = self
            .scratch
            .alloc_aligned(total_tokens * hc_count * h_dim * 2)?;
        let hc_scratch_c = self
            .scratch
            .alloc_aligned(total_tokens * (hc_lowrank + hc_count) * 2)?;
        let qkv_proj_buf = self
            .scratch
            .alloc_aligned(total_tokens * (q_gate_dim + 2 * kv_dim) * 2)?;
        let q_buf = self
            .scratch
            .alloc_aligned(total_tokens * (local_q_heads * head_dim) * 2)?;
        let k_buf = self.scratch.alloc_aligned(total_tokens * kv_dim * 2)?;
        let gate_buf = self
            .scratch
            .alloc_aligned(total_tokens * (local_q_heads * head_dim) * 2)?;
        let qsa_qk_cols = (t.cfg.indexer_n_heads + t.cfg.indexer_kv_heads) * t.cfg.indexer_head_dim;
        let qsa_qk_buf = if qsa_qk_cols > 0 {
            self.scratch.alloc_aligned(total_tokens * qsa_qk_cols * 2)?
        } else {
            0
        };
        let qsa_q_buf = if qsa_qk_cols > 0 {
            self.scratch
                .alloc_aligned(total_tokens * t.cfg.indexer_n_heads * t.cfg.indexer_head_dim * 2)?
        } else {
            0
        };
        let qsa_k_buf = if qsa_qk_cols > 0 {
            self.scratch
                .alloc_aligned(total_tokens * t.cfg.indexer_kv_heads * t.cfg.indexer_head_dim * 2)?
        } else {
            0
        };

        let slot_pages = self.max_slot_page_count();
        let num_reqs = nonempty.len();
        let mut meta = Vec::with_capacity(3 * total_tokens + 3 * num_reqs + 1);
        for s in &nonempty {
            meta.extend_from_slice(s.tokens);
        }
        for s in &nonempty {
            let start = self.slot_len(s.slot);
            meta.extend((start..start + s.tokens.len()).map(|p| p as i32));
        }
        for s in &nonempty {
            let start = self.slot_len(s.slot);
            let page_base = self.slot_page_start(s.slot);
            meta.extend(
                (start..start + s.tokens.len())
                    .map(|p| self.all_pages[page_base + p / 16] * 16 + (p % 16) as i32),
            );
        }
        let mut cursor = 0i32;
        meta.push(0);
        for s in &nonempty {
            cursor += s.tokens.len() as i32;
            meta.push(cursor);
        }
        for s in &nonempty {
            meta.push(self.slot_len(s.slot) as i32);
        }
        let mut max_after = 0usize;
        for s in &nonempty {
            let after = self.slot_len(s.slot) + s.tokens.len();
            max_after = max_after.max(after);
            meta.push(after as i32);
        }
        let meta_base = self.scratch.upload_slice(&meta, &t.stream)?;
        let tok_ptr = meta_base;
        let pos_ptr = tok_ptr + (total_tokens * 4) as u64;
        let ws_ptr = pos_ptr + (total_tokens * 4) as u64;
        let qs_ptr = ws_ptr + (total_tokens * 4) as u64;
        let cb_ptr = qs_ptr + ((num_reqs + 1) * 4) as u64;
        let sa_ptr = cb_ptr + (num_reqs * 4) as u64;

        let (rem_ptr, rem_cap) = self.scratch.remaining_workspace();
        let ex = t.stream.exec(rem_ptr, rem_cap);
        check_rc(
            // SAFETY: tok_ptr holds total_tokens valid token IDs; embed has total_tokens * h_dim half capacity.
            unsafe {
                ffi::warp34_embed_lookup_f16(
                    &ex,
                    tok_ptr as *const i32,
                    t.embed_tokens_ptr as *const c_void,
                    embed as *mut c_void,
                    core::ptr::null(),
                    total_tokens as i32,
                    h_dim as i32,
                    t.cfg.vocab_size as i32,
                )
            },
            "MTP batched ingest embed",
        )?;
        match &self.input_fusion {
            MtpInputFusion::ConcatLinear { fc } => {
                for (input, weight, output) in [
                    (embed, self.norms[0], norm_e),
                    (packed_hidden, self.norms[1], hc_norm_buf),
                ] {
                    check_rc(
                        // SAFETY: input and output hold total_tokens * h_dim FP16 elements on t.stream.
                        unsafe {
                            ffi::warp34_gemma_rms_norm_f16(
                                &ex,
                                input as *const c_void,
                                weight as *const c_void,
                                output as *mut c_void,
                                core::ptr::null(),
                                total_tokens as i32,
                                h_dim as i32,
                                t.cfg.rms_norm_eps,
                            )
                        },
                        "MTP batched ingest pre FC norm",
                    )?;
                }
                check_rc(
                    // SAFETY: norm_e and hc_norm_buf hold total_tokens * h_dim elements; concat holds 2x that.
                    unsafe {
                        ffi::warp34_concat_cols_2_f16(
                            &ex,
                            norm_e as *const c_void,
                            hc_norm_buf as *const c_void,
                            concat as *mut c_void,
                            total_tokens as i32,
                            h_dim as i32,
                            h_dim as i32,
                        )
                    },
                    "MTP batched ingest concat",
                )?;
                Self::project(fc, &ex, t, concat, hc_residual_buf, total_tokens)?;
            }
            MtpInputFusion::DualStreamBroadcast {
                fc_embedding,
                fc_hidden,
            } => {
                check_rc(
                    // SAFETY: embed and norm_e hold total_tokens * h_dim FP16 elements.
                    unsafe {
                        ffi::warp34_gemma_rms_norm_f16(
                            &ex,
                            embed as *const c_void,
                            self.norms[0] as *const c_void,
                            norm_e as *mut c_void,
                            core::ptr::null(),
                            total_tokens as i32,
                            h_dim as i32,
                            t.cfg.rms_norm_eps,
                        )
                    },
                    "MTP batched ingest pre_fc_norm_embedding",
                )?;
                Self::project(fc_embedding, &ex, t, norm_e, fc_embed_buf, total_tokens)?;
                check_rc(
                    // SAFETY: packed_hidden and hc_norm_buf hold total_tokens * hc_count * h_dim FP16 elements.
                    unsafe {
                        ffi::warp34_gemma_rms_norm_f16(
                            &ex,
                            packed_hidden as *const c_void,
                            self.norms[1] as *const c_void,
                            hc_norm_buf as *mut c_void,
                            core::ptr::null(),
                            total_tokens as i32,
                            (hc_count * h_dim) as i32,
                            t.cfg.rms_norm_eps,
                        )
                    },
                    "MTP batched ingest pre_fc_norm_hidden",
                )?;
                Self::project(
                    fc_hidden,
                    &ex,
                    t,
                    hc_norm_buf,
                    hc_residual_buf,
                    total_tokens * hc_count,
                )?;
                check_rc(
                    // SAFETY: fc_embed_buf holds [total_tokens, h_dim] and hc_residual_buf holds [total_tokens * hc_count, h_dim].
                    unsafe {
                        ffi::warp34_qwen4_mtp_broadcast_add_f16(
                            &ex,
                            fc_embed_buf as *const c_void,
                            hc_residual_buf as *const c_void,
                            hc_residual_buf as *mut c_void,
                            total_tokens as i32,
                            hc_count as i32,
                            h_dim as i32,
                        )
                    },
                    "MTP batched ingest broadcast add",
                )?;
            }
        }
        let marlin_ws_ptr = t.marlin_ws.addr();
        let marlin_ws_ints = t.marlin_ws.len_bytes / 4;
        let hc_ctx = HcStepContext {
            ex: &ex,
            cublas: &t.cublas,
            marlin_ws_ptr,
            marlin_ws_ints,
            residual_buf: hc_residual_buf,
            hc_residual_buf,
            hc_inj_weights_buf,
            ple_bufs: [hc_scratch_a, hc_scratch_b, hc_scratch_c],
            num_tokens: total_tokens,
            hc_count,
            hc_lowrank,
            h_dim,
            eps: t.cfg.rms_norm_eps,
        };
        let fa = &self.fa;
        let pre_attn_targets = fa.pre_attn_norm_targets(norm_e, &ex, total_tokens, h_dim);
        let fuse_qkv_h64 = pre_attn_targets[1] != 0;
        self.residual
            .pre_attn_with_targets(0, &hc_ctx, pre_attn_targets)?;
        Self::project_maybe_prerotated(
            &fa.qkv_proj,
            fuse_qkv_h64,
            &ex,
            t,
            if fuse_qkv_h64 {
                pre_attn_targets[1]
            } else {
                norm_e
            },
            qkv_proj_buf,
            total_tokens,
        )?;
        let qkv_row_stride = (q_gate_dim + 2 * kv_dim) as i32;
        let q_gate_ptr = qkv_proj_buf;
        let k_raw_ptr = qkv_proj_buf + (q_gate_dim * 2) as u64;
        let v_ptr = qkv_proj_buf + ((q_gate_dim + kv_dim) * 2) as u64;
        check_rc(
            // SAFETY: qkv_proj_buf and output buffers span total_tokens strided rows on t.stream.
            unsafe {
                ffi::warp34_fused_qk_rmsnorm_rope_gate_strided_yarn_f16(
                    &ex,
                    q_gate_ptr as *const c_void,
                    k_raw_ptr as *const c_void,
                    fa.q_norm_ptr as *const c_void,
                    fa.k_norm_ptr as *const c_void,
                    pos_ptr as *const i32,
                    core::ptr::null(),
                    q_buf as *mut c_void,
                    k_buf as *mut c_void,
                    gate_buf as *mut c_void,
                    total_tokens as i32,
                    0,
                    local_q_heads as i32,
                    local_kv_heads as i32,
                    head_dim as i32,
                    t.cfg.rotary_dim as i32,
                    t.cfg.mrope_section[0] as i32,
                    t.cfg.mrope_section[1] as i32,
                    t.cfg.mrope_section[2] as i32,
                    qkv_row_stride,
                    qkv_row_stride,
                    t.cfg.rope_theta,
                    t.cfg.rms_norm_eps,
                    t.cfg.yarn_factor,
                    t.cfg.yarn_low,
                    t.cfg.yarn_inv_span,
                    t.cfg.yarn_mscale,
                )
            },
            "MTP batched ingest rope",
        )?;
        let attn_batch = Warp34AttentionBatch {
            query_start_loc: qs_ptr as *const i32,
            context_lens_before: cb_ptr as *const i32,
            seq_lens_after: sa_ptr as *const i32,
            block_tables: core::ptr::null(),
            write_slot_mapping: ws_ptr as *const i32,
            valid_token_mask: core::ptr::null(),
            valid_req_mask: core::ptr::null(),
            num_reqs: num_reqs as i32,
            total_tokens: total_tokens as i32,
            max_blocks_per_req: slot_pages as i32,
            max_q_len: total_tokens as i32,
            max_seq_len: max_after as i32,
            mask_mode: WARP34_ATTN_MASK_CAUSAL,
            sliding_window: 0,
            sm_scale: (head_dim as f32).powf(-0.5),
            reserved: 0,
        };
        let kv_bufs = &self.kv.layers[fa.kv_layer_ordinal];
        let kv_layout = &kv_bufs.layout;
        check_rc(
            // SAFETY: kv_layout and ws_ptr describe valid disjoint slot pages for total_tokens rows.
            unsafe {
                ffi::warp34_kv_cache_write_strided(
                    &ex,
                    kv_layout,
                    &attn_batch,
                    k_buf as *const c_void,
                    v_ptr as *const c_void,
                    kv_dim as i32,
                    qkv_row_stride,
                )
            },
            "MTP batched ingest kv write",
        )?;
        if let Some(qsa) = &fa.qsa_indexer {
            qsa.index_qk_proj.forward(
                &ex,
                &t.cublas,
                marlin_ws_ptr,
                marlin_ws_ints,
                norm_e,
                qsa_qk_buf,
                total_tokens,
            )?;
            crate::ple::gpu_ops::qsa_indexer_norm_rope_f16(
                &ex,
                qsa_qk_buf,
                qsa.q_layernorm_ptr,
                qsa.k_layernorm_ptr,
                pos_ptr,
                qsa_q_buf,
                qsa_k_buf,
                0,
                total_tokens,
                t.cfg.indexer_n_heads,
                t.cfg.indexer_kv_heads,
                t.cfg.indexer_head_dim,
                t.cfg.rotary_dim,
                t.cfg.rope_theta,
                t.cfg.rms_norm_eps,
                t.cfg.mrope_section[0],
                t.cfg.mrope_section[1],
                0,
            )?;
            let raw_k_cache_ptr = kv_bufs
                .qsa_raw_k_buf
                .as_ref()
                .ok_or_else(|| loader_err("missing MTP qsa_raw_k_buf"))?
                .addr();
            let comp_k_cache_ptr = kv_bufs
                .qsa_comp_k_buf
                .as_ref()
                .ok_or_else(|| loader_err("missing MTP qsa_comp_k_buf"))?
                .addr();
            crate::ple::gpu_ops::qsa_indexer_cache_update_f16(
                &ex,
                qsa_k_buf,
                raw_k_cache_ptr,
                comp_k_cache_ptr,
                qsa.k_layernorm_ptr,
                pos_ptr,
                ws_ptr,
                0,
                total_tokens,
                t.cfg.indexer_head_dim,
                t.cfg.rotary_dim,
                t.cfg.rope_theta,
                t.cfg.rms_norm_eps,
                t.cfg.mrope_section[0],
                t.cfg.mrope_section[1],
                0,
            )?;
        }
        for s in &nonempty {
            let new_len = self.slot_len(s.slot) + s.tokens.len();
            self.set_slot_state(s.slot, new_len, new_len);
        }
        Ok(())
    }

    pub fn captured_batched_propose_graph_shapes(&self) -> Vec<(usize, usize, bool)> {
        let mut shapes: Vec<(usize, usize, bool)> = self
            .graph_io
            .batched
            .graphs
            .iter()
            .map(|(k, _)| *k)
            .collect();
        shapes.sort_unstable();
        shapes.dedup();
        shapes
    }

    fn enqueue_batched_propose_steps(
        &mut self,
        t: &Qwen3_5ModelRank,
        b_reqs: usize,
        k: usize,
        long_ctx: bool,
        tp2: Option<&Tp2Collectives>,
    ) -> Result<()> {
        self.graph_io.propose_arena.reset();
        let h_dim = t.cfg.hidden_size;
        let hc_count = self.hidden_size / h_dim;
        let hc_lowrank = t.cfg.hc_lowrank.max(1);
        let head_dim = t.cfg.head_dim;
        let local_q_heads = t.cfg.num_attention_heads / t.tp_size;
        let local_kv_heads = t.cfg.local_kv_heads(t.tp_size);
        let local_interm = t.cfg.intermediate_size / t.tp_size;
        let q_gate_dim = local_q_heads * head_dim * 2;
        let kv_dim = local_kv_heads * head_dim;
        let slot_pages = self.max_slot_page_count();
        let slot_cap = slot_pages * 16;

        let arena = &mut self.graph_io.propose_arena;
        let normed_buf = arena.alloc_aligned(b_reqs * h_dim * 2)?;
        let fc_embed_buf = arena.alloc_aligned(b_reqs * h_dim * 2)?;
        let embed = arena.alloc_aligned(b_reqs * h_dim * 2)?;
        let concat = arena.alloc_aligned(b_reqs * (2 * h_dim) * 2)?;
        let hc_norm_buf = arena.alloc_aligned(b_reqs * hc_count * h_dim * 2)?;
        let hc_residual_buf = arena.alloc_aligned(b_reqs * hc_count * h_dim * 2)?;
        let hc_inj_weights_buf = arena.alloc_aligned(b_reqs * hc_count * 4)?;
        let hc_scratch_a = arena.alloc_aligned(b_reqs * hc_count * h_dim * 2)?;
        let hc_scratch_b = arena.alloc_aligned(b_reqs * hc_count * h_dim * 2)?;
        let hc_scratch_c = arena.alloc_aligned(b_reqs * (hc_lowrank + hc_count) * 2)?;
        let qkv_proj_buf = arena.alloc_aligned(b_reqs * (q_gate_dim + 2 * kv_dim) * 2)?;
        let q_buf = arena.alloc_aligned(b_reqs * (local_q_heads * head_dim) * 2)?;
        let k_buf = arena.alloc_aligned(b_reqs * kv_dim * 2)?;
        let gate_buf = arena.alloc_aligned(b_reqs * (local_q_heads * head_dim) * 2)?;
        let attn_out_buf = arena.alloc_aligned(b_reqs * (local_q_heads * head_dim) * 2)?;
        let gated_attn_buf = arena.alloc_aligned(b_reqs * (local_q_heads * head_dim) * 2)?;
        let block_out_buf = arena.alloc_aligned(b_reqs * h_dim * 2)?;
        let mlp_out_buf = arena.alloc_aligned(b_reqs * h_dim * 2)?;
        let qsa_qk_cols = (t.cfg.indexer_n_heads + t.cfg.indexer_kv_heads) * t.cfg.indexer_head_dim;
        let qsa_qk_buf = if qsa_qk_cols > 0 {
            arena.alloc_aligned(b_reqs * qsa_qk_cols * 2)?
        } else {
            0
        };
        let qsa_q_buf = if qsa_qk_cols > 0 {
            arena.alloc_aligned(b_reqs * t.cfg.indexer_n_heads * t.cfg.indexer_head_dim * 2)?
        } else {
            0
        };
        let qsa_k_buf = if qsa_qk_cols > 0 {
            arena.alloc_aligned(b_reqs * t.cfg.indexer_kv_heads * t.cfg.indexer_head_dim * 2)?
        } else {
            0
        };
        let (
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
        ) = Self::alloc_batched_ffn_scratch(arena, &self.ffn, b_reqs, h_dim, local_interm)?;
        let logits_buf = arena.alloc_aligned(b_reqs * t.local_vocab_size * 2)?;
        let local_id = arena.alloc_aligned(b_reqs * 4)?;
        let local_val = arena.alloc_aligned(b_reqs * 4)?;
        let global_val = arena.alloc_aligned(b_reqs * 4)?;
        let (ws_ptr, ws_cap) = arena.remaining_workspace();
        let ex = t.stream.exec(ws_ptr, ws_cap);

        let bufs = BatchedProposeBufs {
            normed_buf,
            fc_embed_buf,
            embed,
            concat,
            hc_norm_buf,
            hc_residual_buf,
            hc_inj_weights_buf,
            hc_scratch_a,
            hc_scratch_b,
            hc_scratch_c,
            qkv_proj_buf,
            q_buf,
            k_buf,
            gate_buf,
            attn_out_buf,
            gated_attn_buf,
            block_out_buf,
            mlp_out_buf,
            qsa_qk_buf,
            qsa_q_buf,
            qsa_k_buf,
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
            logits_buf,
            local_id,
            local_val,
            global_val,
        };

        let meta_base = self.graph_io.batched.meta_dev.addr();
        let token_ids_ptr = meta_base;
        let qs_ptr = meta_base + (10 * MAX_MTP_BATCH_SLOTS * 4) as u64;
        let hidden_ptr = self.graph_io.batched.hidden_dev.addr();
        let bt_ptr = self.graph_io.batched.block_tables_dev.addr();
        let qkv_row_stride = (q_gate_dim + 2 * kv_dim) as i32;
        let q_gate_ptr = qkv_proj_buf;
        let k_raw_ptr = qkv_proj_buf + (q_gate_dim * 2) as u64;
        let v_ptr = qkv_proj_buf + ((q_gate_dim + kv_dim) * 2) as u64;

        for step in 0..k {
            let positions_ptr = meta_base + ((1 + 3 * step) * MAX_MTP_BATCH_SLOTS * 4) as u64;
            let slot_ptr = meta_base + ((2 + 3 * step) * MAX_MTP_BATCH_SLOTS * 4) as u64;
            let after_ptr = meta_base + ((3 + 3 * step) * MAX_MTP_BATCH_SLOTS * 4) as u64;
            let out_id =
                self.graph_io.batched.out_ids_dev.addr() + (step * MAX_MTP_BATCH_SLOTS * 4) as u64;
            let attn_batch = Warp34AttentionBatch {
                query_start_loc: qs_ptr as *const i32,
                context_lens_before: positions_ptr as *const i32,
                seq_lens_after: after_ptr as *const i32,
                block_tables: bt_ptr as *const i32,
                write_slot_mapping: slot_ptr as *const i32,
                valid_token_mask: core::ptr::null(),
                valid_req_mask: core::ptr::null(),
                num_reqs: b_reqs as i32,
                total_tokens: b_reqs as i32,
                max_blocks_per_req: slot_pages as i32,
                max_q_len: 1,
                max_seq_len: if long_ctx {
                    slot_cap as i32
                } else {
                    slot_cap.min(1024) as i32
                },
                mask_mode: WARP34_ATTN_MASK_CAUSAL,
                sliding_window: 0,
                sm_scale: (head_dim as f32).powf(-0.5),
                reserved: 0,
            };
            self.enqueue_batched_propose_one_step(
                t,
                &ex,
                b_reqs,
                step + 1 == k,
                step + 1 < k,
                tp2,
                token_ids_ptr,
                positions_ptr,
                slot_ptr,
                hidden_ptr,
                out_id,
                &attn_batch,
                qkv_row_stride,
                q_gate_ptr,
                k_raw_ptr,
                v_ptr,
                &bufs,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    fn alloc_batched_ffn_scratch(
        arena: &mut crate::cuda::DeviceArena,
        ffn: &FfnBlockWeights,
        b_reqs: usize,
        h_dim: usize,
        local_interm: usize,
    ) -> Result<(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64)> {
        match ffn {
            FfnBlockWeights::Dense { .. } => Ok((
                arena.alloc_aligned(b_reqs * (2 * local_interm) * 2)?,
                arena.alloc_aligned(b_reqs * local_interm * 2)?,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            )),
            FfnBlockWeights::Moe(moe) => {
                let sh_gu = if moe.local_shared_interm > 0 {
                    arena.alloc_aligned(b_reqs * 2 * moe.local_shared_interm * 2)?
                } else {
                    0
                };
                let sh_act = if moe.local_shared_interm > 0 {
                    arena.alloc_aligned(b_reqs * moe.local_shared_interm * 2)?
                } else {
                    0
                };
                let sh_out = if moe.local_shared_interm > 0 {
                    arena.alloc_aligned(b_reqs * h_dim * 2)?
                } else {
                    0
                };
                let sh_gate = if moe.shared_expert_gate.is_some() {
                    arena.alloc_aligned(b_reqs * 2)?
                } else {
                    0
                };
                let moe_interm =
                    if matches!(moe.experts, crate::model::MoeExpertStorage::Tiered { .. }) {
                        0
                    } else {
                        arena.alloc_aligned(b_reqs * moe.top_k * moe.local_moe_interm * 2)?
                    };
                Ok((
                    0,
                    0,
                    arena.alloc_aligned(b_reqs * moe.num_experts * 2)?,
                    arena.alloc_aligned(b_reqs * moe.top_k * 4)?,
                    arena.alloc_aligned(b_reqs * moe.top_k * 4)?,
                    moe_interm,
                    sh_gu,
                    sh_act,
                    sh_out,
                    sh_gate,
                ))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_batched_propose_one_step(
        &self,
        t: &Qwen3_5ModelRank,
        ex: &ffi::Warp34Exec,
        b_reqs: usize,
        is_last_step: bool,
        has_next_step: bool,
        tp2: Option<&Tp2Collectives>,
        token_ids_ptr: u64,
        positions_ptr: u64,
        slot_ptr: u64,
        hidden_ptr: u64,
        out_id: u64,
        attn_batch: &Warp34AttentionBatch,
        qkv_row_stride: i32,
        q_gate_ptr: u64,
        k_raw_ptr: u64,
        v_ptr: u64,
        bufs: &BatchedProposeBufs,
    ) -> Result<()> {
        let h_dim = t.cfg.hidden_size;
        let hc_count = self.hidden_size / h_dim;
        let hc_lowrank = t.cfg.hc_lowrank.max(1);
        let head_dim = t.cfg.head_dim;
        let local_q_heads = t.cfg.num_attention_heads / t.tp_size;
        let local_kv_heads = t.cfg.local_kv_heads(t.tp_size);
        let local_interm = t.cfg.intermediate_size / t.tp_size;
        let kv_dim = local_kv_heads * head_dim;

        check_rc(
            // SAFETY: token_ids_ptr holds b_reqs valid IDs; embed has b_reqs * h_dim half elements.
            unsafe {
                ffi::warp34_embed_lookup_f16(
                    ex,
                    token_ids_ptr as *const i32,
                    t.embed_tokens_ptr as *const c_void,
                    bufs.embed as *mut c_void,
                    core::ptr::null(),
                    b_reqs as i32,
                    h_dim as i32,
                    t.cfg.vocab_size as i32,
                )
            },
            "MTP batched embed",
        )?;
        match &self.input_fusion {
            MtpInputFusion::ConcatLinear { fc } => {
                for (input, weight, output) in [
                    (bufs.embed, self.norms[0], bufs.normed_buf),
                    (hidden_ptr, self.norms[1], bufs.hc_norm_buf),
                ] {
                    check_rc(
                        // SAFETY: input and output hold b_reqs * h_dim FP16 elements.
                        unsafe {
                            ffi::warp34_gemma_rms_norm_f16(
                                ex,
                                input as *const c_void,
                                weight as *const c_void,
                                output as *mut c_void,
                                core::ptr::null(),
                                b_reqs as i32,
                                h_dim as i32,
                                t.cfg.rms_norm_eps,
                            )
                        },
                        "MTP batched pre FC norm",
                    )?;
                }
                check_rc(
                    // SAFETY: normed_buf and hc_norm_buf hold b_reqs * h_dim elements; concat holds 2x that.
                    unsafe {
                        ffi::warp34_concat_cols_2_f16(
                            ex,
                            bufs.normed_buf as *const c_void,
                            bufs.hc_norm_buf as *const c_void,
                            bufs.concat as *mut c_void,
                            b_reqs as i32,
                            h_dim as i32,
                            h_dim as i32,
                        )
                    },
                    "MTP batched concat",
                )?;
                Self::project(fc, ex, t, bufs.concat, bufs.hc_residual_buf, b_reqs)?;
            }
            MtpInputFusion::DualStreamBroadcast {
                fc_embedding,
                fc_hidden,
            } => {
                check_rc(
                    // SAFETY: embed and normed_buf hold b_reqs * h_dim FP16 elements.
                    unsafe {
                        ffi::warp34_gemma_rms_norm_f16(
                            ex,
                            bufs.embed as *const c_void,
                            self.norms[0] as *const c_void,
                            bufs.normed_buf as *mut c_void,
                            core::ptr::null(),
                            b_reqs as i32,
                            h_dim as i32,
                            t.cfg.rms_norm_eps,
                        )
                    },
                    "MTP batched pre_fc_norm_embedding",
                )?;
                Self::project(
                    fc_embedding,
                    ex,
                    t,
                    bufs.normed_buf,
                    bufs.fc_embed_buf,
                    b_reqs,
                )?;
                check_rc(
                    // SAFETY: hidden_ptr and hc_norm_buf hold b_reqs * hc_count * h_dim FP16 elements.
                    unsafe {
                        ffi::warp34_gemma_rms_norm_f16(
                            ex,
                            hidden_ptr as *const c_void,
                            self.norms[1] as *const c_void,
                            bufs.hc_norm_buf as *mut c_void,
                            core::ptr::null(),
                            b_reqs as i32,
                            (hc_count * h_dim) as i32,
                            t.cfg.rms_norm_eps,
                        )
                    },
                    "MTP batched pre_fc_norm_hidden",
                )?;
                Self::project(
                    fc_hidden,
                    ex,
                    t,
                    bufs.hc_norm_buf,
                    bufs.hc_residual_buf,
                    b_reqs * hc_count,
                )?;
                check_rc(
                    // SAFETY: fc_embed_buf holds [b_reqs, h_dim] and hc_residual_buf holds [b_reqs * hc_count, h_dim].
                    unsafe {
                        ffi::warp34_qwen4_mtp_broadcast_add_f16(
                            ex,
                            bufs.fc_embed_buf as *const c_void,
                            bufs.hc_residual_buf as *const c_void,
                            bufs.hc_residual_buf as *mut c_void,
                            b_reqs as i32,
                            hc_count as i32,
                            h_dim as i32,
                        )
                    },
                    "MTP batched broadcast add",
                )?;
            }
        }

        let marlin_ws_ptr = t.marlin_ws.addr();
        let marlin_ws_ints = t.marlin_ws.len_bytes / 4;
        let hc_ctx = HcStepContext {
            ex,
            cublas: &t.cublas,
            marlin_ws_ptr,
            marlin_ws_ints,
            residual_buf: bufs.hc_residual_buf,
            hc_residual_buf: bufs.hc_residual_buf,
            hc_inj_weights_buf: bufs.hc_inj_weights_buf,
            ple_bufs: [bufs.hc_scratch_a, bufs.hc_scratch_b, bufs.hc_scratch_c],
            num_tokens: b_reqs,
            hc_count,
            hc_lowrank,
            h_dim,
            eps: t.cfg.rms_norm_eps,
        };
        let fa = &self.fa;
        let pre_attn_targets = fa.pre_attn_norm_targets(bufs.normed_buf, ex, b_reqs, h_dim);
        let fuse_qkv_h64 = pre_attn_targets[1] != 0;
        self.residual
            .pre_attn_with_targets(0, &hc_ctx, pre_attn_targets)?;
        Self::project_maybe_prerotated(
            &fa.qkv_proj,
            fuse_qkv_h64,
            ex,
            t,
            if fuse_qkv_h64 {
                pre_attn_targets[1]
            } else {
                bufs.normed_buf
            },
            bufs.qkv_proj_buf,
            b_reqs,
        )?;
        check_rc(
            // SAFETY: qkv_proj_buf and output buffers hold b_reqs strided rows on t.stream.
            unsafe {
                ffi::warp34_fused_qk_rmsnorm_rope_gate_strided_yarn_f16(
                    ex,
                    q_gate_ptr as *const c_void,
                    k_raw_ptr as *const c_void,
                    fa.q_norm_ptr as *const c_void,
                    fa.k_norm_ptr as *const c_void,
                    positions_ptr as *const i32,
                    core::ptr::null(),
                    bufs.q_buf as *mut c_void,
                    bufs.k_buf as *mut c_void,
                    bufs.gate_buf as *mut c_void,
                    b_reqs as i32,
                    0,
                    local_q_heads as i32,
                    local_kv_heads as i32,
                    head_dim as i32,
                    t.cfg.rotary_dim as i32,
                    t.cfg.mrope_section[0] as i32,
                    t.cfg.mrope_section[1] as i32,
                    t.cfg.mrope_section[2] as i32,
                    qkv_row_stride,
                    qkv_row_stride,
                    t.cfg.rope_theta,
                    t.cfg.rms_norm_eps,
                    t.cfg.yarn_factor,
                    t.cfg.yarn_low,
                    t.cfg.yarn_inv_span,
                    t.cfg.yarn_mscale,
                )
            },
            "MTP batched rope",
        )?;
        let kv_bufs = &self.kv.layers[fa.kv_layer_ordinal];
        let kv_layout = &kv_bufs.layout;
        check_rc(
            // SAFETY: kv_layout and attn_batch describe valid paged memory for b_reqs tokens.
            unsafe {
                ffi::warp34_kv_cache_write_strided(
                    ex,
                    kv_layout,
                    attn_batch,
                    bufs.k_buf as *const c_void,
                    v_ptr as *const c_void,
                    kv_dim as i32,
                    qkv_row_stride,
                )
            },
            "MTP batched kv write",
        )?;
        let fuse_o_h64 = fa.o_proj.can_fuse_h64_from_producer();
        if let Some(qsa) = &fa.qsa_indexer {
            let qsa_ws = self
                .qsa
                .as_ref()
                .ok_or_else(|| loader_err("missing MTP QSA helpers"))?;
            let select_k_blocks =
                (t.cfg.indexer_budget / t.cfg.indexer_compress_ratio.max(1)).clamp(1, 512) + 1;
            qsa.index_qk_proj.forward(
                ex,
                &t.cublas,
                marlin_ws_ptr,
                marlin_ws_ints,
                bufs.normed_buf,
                bufs.qsa_qk_buf,
                b_reqs,
            )?;
            crate::ple::gpu_ops::qsa_indexer_norm_rope_f16(
                ex,
                bufs.qsa_qk_buf,
                qsa.q_layernorm_ptr,
                qsa.k_layernorm_ptr,
                positions_ptr,
                bufs.qsa_q_buf,
                bufs.qsa_k_buf,
                0,
                b_reqs,
                t.cfg.indexer_n_heads,
                t.cfg.indexer_kv_heads,
                t.cfg.indexer_head_dim,
                t.cfg.rotary_dim,
                t.cfg.rope_theta,
                t.cfg.rms_norm_eps,
                t.cfg.mrope_section[0],
                t.cfg.mrope_section[1],
                0,
            )?;
            let raw_k_cache_ptr = kv_bufs
                .qsa_raw_k_buf
                .as_ref()
                .ok_or_else(|| loader_err("missing MTP qsa_raw_k_buf"))?
                .addr();
            let comp_k_cache_ptr = kv_bufs
                .qsa_comp_k_buf
                .as_ref()
                .ok_or_else(|| loader_err("missing MTP qsa_comp_k_buf"))?
                .addr();
            crate::ple::gpu_ops::qsa_indexer_cache_update_f16(
                ex,
                bufs.qsa_k_buf,
                raw_k_cache_ptr,
                comp_k_cache_ptr,
                qsa.k_layernorm_ptr,
                positions_ptr,
                slot_ptr,
                0,
                b_reqs,
                t.cfg.indexer_head_dim,
                t.cfg.rotary_dim,
                t.cfg.rope_theta,
                t.cfg.rms_norm_eps,
                t.cfg.mrope_section[0],
                t.cfg.mrope_section[1],
                0,
            )?;
            crate::ple::gpu_ops::qsa_select_blocks_f16(
                ex,
                bufs.qsa_q_buf,
                comp_k_cache_ptr,
                attn_batch,
                qsa_ws.qsa_sel_phys_buf.addr(),
                qsa_ws.qsa_sel_log_buf.addr(),
                qsa_ws.qsa_num_sel_buf.addr(),
                qsa_ws.qsa_seq_pos_buf.addr(),
                t.cfg.indexer_n_heads,
                t.cfg.indexer_head_dim,
                16,
                select_k_blocks,
                0,
                0,
            )?;
            let attn_fn = if fuse_o_h64 {
                crate::ple::gpu_ops::qsa_sparse_paged_attn_hadamard_f16
            } else {
                crate::ple::gpu_ops::qsa_sparse_paged_attn_f16
            };
            attn_fn(
                ex,
                bufs.q_buf,
                bufs.gate_buf,
                kv_layout,
                qsa_ws.qsa_sel_phys_buf.addr(),
                qsa_ws.qsa_sel_log_buf.addr(),
                qsa_ws.qsa_num_sel_buf.addr(),
                qsa_ws.qsa_seq_pos_buf.addr(),
                0,
                bufs.gated_attn_buf,
                b_reqs,
                local_q_heads,
                select_k_blocks,
                attn_batch.sm_scale,
            )?;
        } else {
            check_rc(
                // SAFETY: kv_layout and attn_batch describe valid b_reqs-request paged attention.
                unsafe {
                    ffi::warp34_paged_attention_f16(
                        ex,
                        kv_layout,
                        attn_batch,
                        bufs.q_buf as *const c_void,
                        bufs.attn_out_buf as *mut c_void,
                        local_q_heads as i32,
                    )
                },
                "MTP batched paged attention",
            )?;
            let gate_fn = if fuse_o_h64 {
                ffi::warp34_apply_attn_output_gate_hadamard_f16
            } else {
                ffi::warp34_apply_attn_output_gate_f16
            };
            check_rc(
                // SAFETY: attn_out_buf, gate_buf, and gated_attn_buf hold b_reqs * local_q_heads * head_dim halves.
                unsafe {
                    gate_fn(
                        ex,
                        bufs.attn_out_buf as *const c_void,
                        bufs.gate_buf as *const c_void,
                        bufs.gated_attn_buf as *mut c_void,
                        core::ptr::null(),
                        b_reqs as i32,
                        (local_q_heads * head_dim) as i32,
                    )
                },
                "MTP batched attn gate",
            )?;
        }
        Self::project_maybe_prerotated(
            &fa.o_proj,
            fuse_o_h64,
            ex,
            t,
            bufs.gated_attn_buf,
            bufs.block_out_buf,
            b_reqs,
        )?;
        self.enqueue_batched_post_attn_and_ffn(
            t,
            &hc_ctx,
            b_reqs,
            is_last_step,
            has_next_step,
            tp2,
            token_ids_ptr,
            hidden_ptr,
            out_id,
            local_interm,
            bufs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_batched_post_attn_and_ffn(
        &self,
        t: &Qwen3_5ModelRank,
        hc_ctx: &HcStepContext<'_>,
        b_reqs: usize,
        is_last_step: bool,
        has_next_step: bool,
        tp2: Option<&Tp2Collectives>,
        token_ids_ptr: u64,
        hidden_ptr: u64,
        out_id: u64,
        local_interm: usize,
        bufs: &BatchedProposeBufs,
    ) -> Result<()> {
        let ex = hc_ctx.ex;
        let h_dim = hc_ctx.h_dim;
        let multi_row_bytes = hc_ctx.hc_count * h_dim * 2;
        let pre_mlp_targets =
            self.ffn
                .pre_mlp_norm_targets(bufs.normed_buf, bufs.mlp_out_buf, ex, b_reqs, h_dim);
        self.residual.post_attn_pre_mlp_with_targets(
            hc_ctx,
            tp2,
            t.rank,
            bufs.block_out_buf,
            pre_mlp_targets,
            false,
        )?;
        if let FfnBlockWeights::Dense {
            gate_up_proj,
            down_proj,
        } = &self.ffn
            && matches!(self.input_fusion, MtpInputFusion::ConcatLinear { .. })
        {
            Self::project_maybe_prerotated(
                gate_up_proj,
                pre_mlp_targets[1] != 0,
                ex,
                t,
                bufs.normed_buf,
                bufs.gate_up_buf,
                b_reqs,
            )?;
            let fuse_down_h64 = down_proj.can_fuse_h64_from_producer();
            let silu_fn = if fuse_down_h64 {
                ffi::warp34_silu_and_mul_hadamard_f16
            } else {
                ffi::warp34_silu_and_mul_f16
            };
            check_rc(
                // SAFETY: gate_up_buf and act_buf hold b_reqs rows of local_interm halves.
                unsafe {
                    silu_fn(
                        ex,
                        bufs.gate_up_buf as *const c_void,
                        bufs.act_buf as *mut c_void,
                        core::ptr::null(),
                        b_reqs as i32,
                        local_interm as i32,
                    )
                },
                "MTP batched silu",
            )?;
            Self::project_maybe_prerotated(
                down_proj,
                fuse_down_h64,
                ex,
                t,
                bufs.act_buf,
                bufs.mlp_out_buf,
                b_reqs,
            )?;
        } else {
            self.ffn.forward_with_prerotated_input(
                ex,
                &t.cublas,
                t.marlin_ws.addr(),
                t.marlin_ws.len_bytes / 4,
                bufs.normed_buf,
                bufs.mlp_out_buf,
                b_reqs,
                h_dim,
                local_interm,
                bufs.gate_up_buf,
                bufs.act_buf,
                bufs.moe_router_logits_buf,
                bufs.moe_topk_weights_buf,
                bufs.moe_topk_ids_buf,
                bufs.moe_interm_buf,
                bufs.moe_sh_gu_buf,
                bufs.moe_sh_act_buf,
                bufs.moe_sh_out_buf,
                bufs.moe_sh_gate_buf,
                pre_mlp_targets[1],
            )?;
        }
        let export_pre_norm = self.final_residual.exports_pre_norm_hidden();
        let post_mlp_norm_out = if export_pre_norm {
            bufs.normed_buf
        } else {
            hidden_ptr
        };
        self.residual.post_mlp(
            hc_ctx,
            tp2,
            t.rank,
            bufs.mlp_out_buf,
            [
                self.final_residual.single_stream_norm_ptr().unwrap_or(0),
                post_mlp_norm_out,
            ],
            TapExport::default(),
        )?;
        let pre_norm_src = if self.final_residual.is_hyper_connection() {
            bufs.hc_residual_buf
        } else {
            hc_ctx.residual_buf
        };
        if export_pre_norm && has_next_step {
            check_rc(
                // SAFETY: hidden_ptr and pre_norm_src hold >= b_reqs * multi_row_bytes on t.stream.
                unsafe {
                    ffi::warp34_memcpy_d2d_async(
                        hidden_ptr as *mut c_void,
                        pre_norm_src as *const c_void,
                        b_reqs * multi_row_bytes,
                        t.stream.handle,
                    )
                },
                "MTP batched pre-norm hidden recurrence",
            )?;
        }
        if is_last_step {
            let tail_src = if export_pre_norm {
                pre_norm_src
            } else {
                hidden_ptr
            };
            check_rc(
                // SAFETY: batch_hidden and tail_src hold >= b_reqs * multi_row_bytes on t.stream.
                unsafe {
                    ffi::warp34_memcpy_d2d_async(
                        self.batch_hidden.addr() as *mut c_void,
                        tail_src as *const c_void,
                        b_reqs * multi_row_bytes,
                        t.stream.handle,
                    )
                },
                "MTP batched hidden tail",
            )?;
        }
        let lm_input = if self.final_residual.is_hyper_connection() {
            self.final_residual
                .finish_stack(hc_ctx, &t.stream, bufs.normed_buf, None)?;
            bufs.normed_buf
        } else if export_pre_norm {
            bufs.normed_buf
        } else {
            hidden_ptr
        };
        Self::project(self.lm_head(t)?, ex, t, lm_input, bufs.logits_buf, b_reqs)?;
        check_rc(
            // SAFETY: logits_buf holds b_reqs * local_vocab_size halves; output holds b_reqs i32/f32s.
            unsafe {
                ffi::warp34_sampler_greedy_top5_f16(
                    ex,
                    bufs.logits_buf as *const c_void,
                    if tp2.is_some() { bufs.local_id } else { out_id } as *mut i32,
                    core::ptr::null_mut(),
                    if tp2.is_some() {
                        bufs.local_val as *mut f32
                    } else {
                        core::ptr::null_mut()
                    },
                    b_reqs as i32,
                    t.local_vocab_size as i32,
                    t.vocab_offset as i32,
                )
            },
            "MTP batched greedy",
        )?;
        if let Some(comm) = tp2 {
            comm.all_gather_top1_f32_i32(
                ex,
                bufs.local_val,
                bufs.local_id,
                bufs.global_val,
                out_id,
                t.rank as i32,
                b_reqs as i32,
            )?;
        }
        if has_next_step {
            check_rc(
                // SAFETY: token_ids_ptr and out_id hold >= b_reqs * 4 bytes on t.stream.
                unsafe {
                    ffi::warp34_memcpy_d2d_async(
                        token_ids_ptr as *mut c_void,
                        out_id as *const c_void,
                        b_reqs * 4,
                        t.stream.handle,
                    )
                },
                "MTP batched recurrent draft token",
            )?;
        }
        Ok(())
    }

    pub(crate) fn ensure_batched_propose_graph(
        &mut self,
        target: &Qwen3_5ModelRank,
        b_reqs: usize,
        k: usize,
        long_ctx: bool,
        tp2: Option<&Tp2Collectives>,
    ) -> Result<()> {
        let key = (b_reqs, k, long_ctx);
        if let Some(pos) = self
            .graph_io
            .batched
            .graphs
            .iter()
            .position(|(cap_key, _)| *cap_key == key)
        {
            if pos + 1 != self.graph_io.batched.graphs.len() {
                let entry = self.graph_io.batched.graphs.remove(pos);
                self.graph_io.batched.graphs.push(entry);
            }
            return Ok(());
        }
        target.device.make_current()?;
        target.stream.synchronize()?;
        if self.graph_io.batched.graphs.len() >= MAX_CACHED_BATCHED_PROPOSE_GRAPHS {
            self.graph_io.batched.graphs.remove(0);
        }
        let graph = CudaGraph::capture(&target.stream, || {
            self.enqueue_batched_propose_steps(target, b_reqs, k, long_ctx, tp2)
        })?;
        self.graph_io.batched.graphs.push((key, graph));
        Ok(())
    }

    pub(crate) fn prepare_batched_propose_graph_inputs_async(
        &mut self,
        target: &Qwen3_5ModelRank,
        slots: &[usize],
        anchors: &[i32],
        target_hiddens: &[u64],
        k: usize,
    ) -> Result<bool> {
        let b_reqs = slots.len();
        if !(2..=MAX_MTP_BATCH_SLOTS).contains(&b_reqs)
            || !(1..=3).contains(&k)
            || anchors.len() != b_reqs
            || target_hiddens.len() != b_reqs
            || target.embed_tokens_ptr != self.target_embedding
        {
            return Err(loader_err("invalid batched MTP propose geometry"));
        }
        let extras = vec![k; b_reqs];
        self.validate_distinct_batch_slots(slots, &extras)?;
        let row_bytes = self.hidden_size * 2;
        if anchors
            .iter()
            .any(|&a| a < 0 || a as usize >= target.cfg.vocab_size)
            || target_hiddens.iter().any(|&h| {
                h == 0 || !h.is_multiple_of(2) || h.checked_add(row_bytes as u64).is_none()
            })
        {
            return Err(loader_err("invalid batched MTP anchor or hidden pointer"));
        }

        target.device.make_current()?;
        let stride_pages = self.max_slot_page_count();
        if self.graph_io.batched.cached_slots.as_slice() != slots {
            let mut bt_host = vec![0i32; b_reqs * stride_pages];
            for (b, &slot) in slots.iter().enumerate() {
                let start = self.slot_page_start(slot);
                let end = self.slot_page_end(slot);
                bt_host[b * stride_pages..b * stride_pages + (end - start)]
                    .copy_from_slice(&self.all_pages[start..end]);
            }
            self.graph_io
                .batched
                .block_tables_dev
                .copy_from_host(&bt_host, &target.stream)?;
            self.graph_io.batched.cached_slots.clear();
            self.graph_io.batched.cached_slots.extend_from_slice(slots);
        }

        let mut meta = [0i32; BATCHED_MTP_META_I32_LEN];
        meta[..b_reqs].copy_from_slice(anchors);
        for step in 0..3 {
            let s_clamped = step.min(k - 1);
            let pos_base = (1 + 3 * step) * MAX_MTP_BATCH_SLOTS;
            let ws_base = (2 + 3 * step) * MAX_MTP_BATCH_SLOTS;
            let after_base = (3 + 3 * step) * MAX_MTP_BATCH_SLOTS;
            for (b, &slot) in slots.iter().enumerate() {
                let p = self.slot_len(slot) + s_clamped;
                let page_base = self.slot_page_start(slot);
                meta[pos_base + b] = p as i32;
                meta[ws_base + b] = self.all_pages[page_base + p / 16] * 16 + (p % 16) as i32;
                meta[after_base + b] = (p + 1) as i32;
            }
        }
        let qs_base = 10 * MAX_MTP_BATCH_SLOTS;
        for i in 0..=MAX_MTP_BATCH_SLOTS {
            meta[qs_base + i] = i as i32;
        }
        self.graph_io
            .batched
            .meta_dev
            .copy_from_host(&meta, &target.stream)?;

        let dst_base = self.graph_io.batched.hidden_dev.addr();
        for (b, &src_ptr) in target_hiddens.iter().enumerate() {
            check_rc(
                // SAFETY: hidden_dev holds MAX_MTP_BATCH_SLOTS rows; src_ptr holds 1 row on target.stream.
                unsafe {
                    ffi::warp34_memcpy_d2d_async(
                        (dst_base + (b * row_bytes) as u64) as *mut c_void,
                        src_ptr as *const c_void,
                        row_bytes,
                        target.stream.handle,
                    )
                },
                "MTP batched seed hidden",
            )?;
        }
        let long_ctx = slots.iter().any(|&slot| self.slot_len(slot) + k > 1024);
        Ok(long_ctx)
    }

    pub(crate) fn replay_batched_propose_graph_async(
        &self,
        target: &Qwen3_5ModelRank,
        b_reqs: usize,
        k: usize,
        long_ctx: bool,
    ) -> Result<()> {
        target.device.make_current()?;
        let key = (b_reqs, k, long_ctx);
        let (_, graph) = self
            .graph_io
            .batched
            .graphs
            .iter()
            .find(|(cap_key, _)| *cap_key == key)
            .ok_or_else(|| loader_err("batched MTP propose graph not captured"))?;
        graph.launch(&target.stream)
    }

    pub(crate) fn collect_batched_propose_host(
        &mut self,
        target: &Qwen3_5ModelRank,
        slots: &[usize],
        k_budgets: &[usize],
        k_max: usize,
    ) -> Result<Vec<Vec<i32>>> {
        target.device.make_current()?;
        let mut raw = [0i32; 3 * MAX_MTP_BATCH_SLOTS];
        self.graph_io
            .batched
            .out_ids_dev
            .copy_to_host(&mut raw[..k_max * MAX_MTP_BATCH_SLOTS], &target.stream)?;
        self.batch_hidden_rows = slots.len();
        let mut out = Vec::with_capacity(slots.len());
        for (b, (&slot, &kb)) in slots.iter().zip(k_budgets).enumerate() {
            let committed = self.slot_committed(slot);
            let new_len = self.slot_len(slot) + k_max;
            self.set_slot_state(slot, new_len, committed);
            let n = kb.min(k_max);
            out.push(
                (0..n)
                    .map(|step| raw[step * MAX_MTP_BATCH_SLOTS + b])
                    .collect(),
            );
        }
        Ok(out)
    }
}
