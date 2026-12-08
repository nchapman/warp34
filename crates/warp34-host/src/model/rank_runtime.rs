//! Post-load runtime configuration and batch staging for [`Qwen3_5ModelRank`]
//! (tiered MoE initialization, PLE staging, speculative tap configuration, and
//! prefill token capacity queries).

use super::rank::{MIN_PLE_ROW_STAGING_BYTES, PleRankRuntime, select_tiered_moe_stage_capacity};
use super::*;

#[cfg(feature = "cuda")]
pub(super) fn alloc_ple_runtime(
    device_id: i32,
    cfg: &ModelConfig,
    ple_hasher: Arc<crate::ple::PleNgramHasher>,
    ple_mmap_table: Arc<crate::ple::PleMmapTable>,
) -> Result<PleRankRuntime> {
    // Pre-allocate native-format staging buffer at a fixed device address
    // so both eager forward and CUDA Graphs can read from `staging_dev.addr()`.
    let max_ple_tokens = if cfg.uses_tiered_moe() {
        crate::moe_offload::TIERED_MOE_MAX_BATCH_TOKENS
    } else {
        crate::scheduler::DEFAULT_MAX_NUM_BATCHED_TOKENS
    };
    if cfg.ple_embed_dim > cfg.hidden_size {
        return Err(loader_err(
            "PLE input exceeds FP16 projection scratch width",
        ));
    }
    let staged_row_bytes = ple_hasher
        .ngram_heads
        .checked_mul(ple_mmap_table.staged_bytes_per_head())
        .ok_or_else(|| loader_err("PLE row size overflow"))?;
    let ple_row_bytes = cfg.ple_embed_dim.max(cfg.hidden_size).max(staged_row_bytes);
    let staging_cap = max_ple_tokens
        .checked_mul(ple_row_bytes.max(MIN_PLE_ROW_STAGING_BYTES))
        .ok_or_else(|| loader_err("PLE staging size overflow"))?;
    let host_cap = staging_cap
        .checked_mul(2)
        .ok_or_else(|| loader_err("PLE host staging size overflow"))?;
    let staging_dev = DeviceBuffer::alloc(device_id, staging_cap)?;
    let host_scratch = crate::cuda::MappedHostBuffer::alloc(host_cap)?;
    Ok(PleRankRuntime {
        hasher: ple_hasher,
        mmap_table: ple_mmap_table,
        staging_dev,
        host_scratch,
        host_slot: 0,
        ids_scratch: Vec::new(),
        slice_tokens_scratch: Vec::new(),
        slice_q_start_scratch: Vec::new(),
        slice_st_in_scratch: Vec::new(),
        slice_st_out_scratch: Vec::new(),
        slice_has_init_scratch: Vec::new(),
        slice_ckpt_dst_scratch: Vec::new(),
        slice_ckpt_off_scratch: Vec::new(),
    })
}

#[cfg(feature = "cuda")]
impl Qwen3_5ModelRank {
    /// Returns the active damped-Euler `midloop` `(start_layer, end_layer, passes)` specs
    /// for the currently bound LoRA adapter (falling back to `&self.cfg.midloop` when
    /// `lora_id == -1` or when the active adapter defines no `midloop`).
    pub fn active_midloop_specs(&self) -> &[(usize, usize, usize)] {
        if let Some(rt) = &self.lora_runtime {
            let lid = rt
                .state
                .default_lora_id
                .load(std::sync::atomic::Ordering::Relaxed);
            if lid >= 0
                && let Some(ml) = rt.adapter_midloops.get(lid as usize)
                && !ml.is_empty()
            {
                return ml.as_slice();
            }
        }
        &self.cfg.midloop
    }

    /// Returns whether the base model or the currently bound LoRA adapter configures
    /// full-prompt non-causal attention (`WARP34_ATTN_MASK_SYMMETRIC_WINDOW`).
    pub fn active_noncausal_full_attention(&self) -> bool {
        if self.cfg.noncausal_full_attention {
            return true;
        }
        if let Some(rt) = &self.lora_runtime {
            let lid = rt
                .state
                .default_lora_id
                .load(std::sync::atomic::Ordering::Relaxed);
            if lid >= 0
                && let Some(&nc) = rt.adapter_noncausal.get(lid as usize)
            {
                return nc;
            }
        }
        false
    }

    /// Returns whether the base model or any attached LoRA adapter configures multi-pass `midloop`.
    pub fn any_midloop_configured(&self) -> bool {
        self.cfg.midloop.iter().any(|&(_, _, passes)| passes > 1)
            || self.lora_runtime.as_ref().is_some_and(|rt| {
                rt.adapter_midloops
                    .iter()
                    .any(|ml| ml.iter().any(|&(_, _, passes)| passes > 1))
            })
    }

    /// Returns the worst-case number of GDN layers inside any single `midloop` span across
    /// the base model and all attached LoRA adapters.
    pub fn max_midloop_span_gdn_layers(&self) -> usize {
        let span_gdn = |specs: &[(usize, usize, usize)]| -> usize {
            specs
                .iter()
                .filter(|&&(_, _, passes)| passes > 1)
                .map(|&(a, b, _)| {
                    self.state_pool
                        .layers
                        .iter()
                        .filter(|st| st.layer_id >= a && st.layer_id <= b)
                        .count()
                })
                .max()
                .unwrap_or(0)
        };
        let mut max_gdn = span_gdn(&self.cfg.midloop);
        if let Some(rt) = &self.lora_runtime {
            for ml in &rt.adapter_midloops {
                max_gdn = max_gdn.max(span_gdn(ml));
            }
        }
        max_gdn
    }

    /// Returns whether all layers on this rank can execute `num_tokens` under `lora_mode`
    /// inside a captured CUDA Graph.
    pub fn supports_cuda_graph_for_tokens_with_lora(
        &self,
        num_tokens: usize,
        lora_mode: GraphLoraMode,
    ) -> bool {
        if self.lm_head.is_none()
            || self.cfg.noncausal_full_attention
            || self.cfg.midloop.iter().any(|&(_, _, passes)| passes > 1)
        {
            return false;
        }
        if let Some(rt) = &self.lora_runtime {
            match lora_mode {
                GraphLoraMode::BaseOnly => {}
                GraphLoraMode::Uniform(lid) => {
                    if lid < 0 {
                        // Treated identically to BaseOnly.
                    } else {
                        let idx = lid as usize;
                        if rt.adapter_noncausal.get(idx).copied().unwrap_or(false)
                            || rt
                                .adapter_midloops
                                .get(idx)
                                .is_some_and(|ml| ml.iter().any(|&(_, _, passes)| passes > 1))
                        {
                            return false;
                        }
                    }
                }
                GraphLoraMode::Mixed => {
                    if rt.adapter_noncausal.iter().any(|&nc| nc)
                        || rt
                            .adapter_midloops
                            .iter()
                            .any(|ml| ml.iter().any(|&(_, _, passes)| passes > 1))
                    {
                        return false;
                    }
                }
            }
        }
        let top_k = self.cfg.num_experts_per_tok.max(1);
        self.tiered_moe
            .as_ref()
            .is_none_or(|tm| tm.supports_cuda_graph_for_tokens(num_tokens, top_k))
    }

    /// Returns whether all layers on this rank can execute `num_tokens` inside a captured CUDA Graph
    /// under conservative adapter-agnostic assumptions (`Mixed` when LoRA is attached).
    pub fn supports_cuda_graph_for_tokens(&self, num_tokens: usize) -> bool {
        let mode = if self.lora_runtime.is_some() {
            GraphLoraMode::Mixed
        } else {
            GraphLoraMode::BaseOnly
        };
        self.supports_cuda_graph_for_tokens_with_lora(num_tokens, mode)
    }

    /// Initializes expert residency independently of residual topology and PLE.
    pub fn init_tiered_moe(&mut self, archive: &SafetensorsArchive) -> Result<()> {
        self.device.make_current()?;
        let local_experts = (self.cfg.num_experts / self.tp_size).max(1);
        let default_hot = default_tiered_moe_hot_ceiling(self.tp_size, local_experts, usize::MAX);
        let hot_per_layer = if self.tiered_moe_hot_per_layer > 0 {
            self.tiered_moe_hot_per_layer
        } else if self.cfg.num_experts < TIERED_MOE_MIN_MODEL_EXPERTS {
            (local_experts / 2).max(1)
        } else {
            default_hot
        };
        let stage_cap = select_tiered_moe_stage_capacity(&self.cfg, self.tp_size, hot_per_layer);
        let tiered_moe = crate::moe_offload::RankTieredMoe::load_for_rank(
            archive,
            &self.cfg,
            self.device.device_id,
            self.rank,
            self.tp_size,
            hot_per_layer,
            stage_cap,
            &self.stream,
        )?;
        self.tiered_moe = Some(tiered_moe);
        Ok(())
    }

    pub(super) fn mark_tiered_moe_device_lru_dirty(&mut self) {
        if let Some(tm) = &mut self.tiered_moe {
            for (store, c) in tm.stores.iter().zip(&mut tm.caches) {
                if c.slots.capacity < c.expert_ids.len()
                    && (!c.has_cpu_bridge()
                        || (c.k_static < c.slots.capacity && store.mapped_dev_ptr() != 0))
                {
                    c.device_lru_dirty = true;
                }
            }
        }
    }

    /// Initializes shared PLE tables and rank-local staging independently of MoE.
    pub fn init_ple(
        &mut self,
        ple_hasher: Arc<crate::ple::PleNgramHasher>,
        ple_mmap_table: Arc<crate::ple::PleMmapTable>,
    ) -> Result<()> {
        self.device.make_current()?;
        self.ple_runtime = Some(alloc_ple_runtime(
            self.device.device_id,
            &self.cfg,
            ple_hasher,
            ple_mmap_table,
        )?);
        Ok(())
    }

    /// Computes PLE n-gram hashes for a batch, updates `state_pool.ple_ngram_context` across
    /// `state_in`/`state_out`/`spec_state_indices`/`checkpoint_dst_indices`, gathers native-format rows
    /// from `PleMmapTable`, and uploads them asynchronously into `ple_runtime.staging_dev`.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_ple_for_batch(
        &mut self,
        input_ids: &[i32],
        query_start_loc: &[i32],
        state_in_indices: &[i32],
        state_out_indices: &[i32],
        has_initial_state: &[u8],
        spec_state_indices: &[i32],
        max_verify_tokens: usize,
        checkpoint_dst_indices: &[i32],
        checkpoint_token_offsets: &[i32],
        max_checkpoints_per_req: usize,
    ) -> Result<()> {
        let Some(ple) = &mut self.ple_runtime else {
            return Ok(());
        };
        if input_ids.is_empty() {
            return Ok(());
        }
        let num_tokens = input_ids.len();
        let num_heads = ple.hasher.ngram_heads;
        let ple_row_bytes = ple.staged_row_bytes();
        ple.ensure_staging_rows(
            num_tokens,
            "PLE batch token count exceeds staging buffer capacity",
        )?;
        ple.ids_scratch.resize(num_tokens * num_heads, 0);
        ple.hasher.compute_ngram_ids_for_slots(
            input_ids,
            query_start_loc,
            state_in_indices,
            state_out_indices,
            has_initial_state,
            spec_state_indices,
            max_verify_tokens,
            checkpoint_dst_indices,
            checkpoint_token_offsets,
            max_checkpoints_per_req,
            &mut self.state_pool.ple_ngram_context,
            &mut ple.ids_scratch,
        );
        let byte_len = num_tokens * ple_row_bytes;
        let slot_cap = ple.staging_dev.len_bytes;
        let slot_offset = (ple.host_slot & 1) * slot_cap;
        ple.host_slot = ple.host_slot.wrapping_add(1);
        // SAFETY: `host_scratch` owns `2 * slot_cap` pinned bytes and `byte_len <= slot_cap`.
        let host_slice = unsafe {
            core::slice::from_raw_parts_mut(
                ple.host_scratch.host_ptr.cast::<u8>().add(slot_offset),
                byte_len,
            )
        };
        ple.mmap_table.gather_staged(&ple.ids_scratch, host_slice);
        self.device.make_current()?;
        ple.staging_dev.copy_from_host(host_slice, &self.stream)
    }

    pub(super) fn stage_ple_for_decode_slices(
        &mut self,
        slices: &[EngineBatchSlice<'_>],
    ) -> Result<()> {
        let Some(mut ple) = self.ple_runtime.take() else {
            return Ok(());
        };
        if slices.is_empty() {
            self.ple_runtime = Some(ple);
            return Ok(());
        }
        let n = slices.len();
        ple.slice_tokens_scratch.clear();
        ple.slice_q_start_scratch.clear();
        ple.slice_q_start_scratch.push(0i32);
        ple.slice_st_in_scratch.clear();
        ple.slice_st_out_scratch.clear();
        ple.slice_has_init_scratch.clear();
        ple.slice_ckpt_dst_scratch.clear();
        ple.slice_ckpt_dst_scratch.resize(n, -1i32);
        ple.slice_ckpt_off_scratch.clear();
        ple.slice_ckpt_off_scratch.resize(n, -1i32);
        for (i, s) in slices.iter().enumerate() {
            ple.slice_tokens_scratch.extend_from_slice(s.tokens);
            ple.slice_q_start_scratch
                .push(ple.slice_tokens_scratch.len() as i32);
            ple.slice_st_in_scratch.push(s.state_in_slot);
            ple.slice_st_out_scratch.push(s.state_out_slot);
            ple.slice_has_init_scratch
                .push(u8::from(s.has_initial_state));
            if let Some(&(trig_off, dst_slot)) = s.checkpoints.first() {
                ple.slice_ckpt_off_scratch[i] = trig_off;
                ple.slice_ckpt_dst_scratch[i] = dst_slot;
            }
        }
        let mut tokens = core::mem::take(&mut ple.slice_tokens_scratch);
        let mut q_start = core::mem::take(&mut ple.slice_q_start_scratch);
        let mut st_in = core::mem::take(&mut ple.slice_st_in_scratch);
        let mut st_out = core::mem::take(&mut ple.slice_st_out_scratch);
        let mut has_init = core::mem::take(&mut ple.slice_has_init_scratch);
        let mut ckpt_dst = core::mem::take(&mut ple.slice_ckpt_dst_scratch);
        let mut ckpt_off = core::mem::take(&mut ple.slice_ckpt_off_scratch);
        self.ple_runtime = Some(ple);
        let res = self.stage_ple_for_batch(
            &tokens,
            &q_start,
            &st_in,
            &st_out,
            &has_init,
            &[],
            0,
            &ckpt_dst,
            &ckpt_off,
            1,
        );
        if let Some(ple) = &mut self.ple_runtime {
            tokens.clear();
            q_start.clear();
            st_in.clear();
            st_out.clear();
            has_init.clear();
            ckpt_dst.clear();
            ckpt_off.clear();
            ple.slice_tokens_scratch = tokens;
            ple.slice_q_start_scratch = q_start;
            ple.slice_st_in_scratch = st_in;
            ple.slice_st_out_scratch = st_out;
            ple.slice_has_init_scratch = has_init;
            ple.slice_ckpt_dst_scratch = ckpt_dst;
            ple.slice_ckpt_off_scratch = ckpt_off;
        }
        res
    }

    /// Configures replicated `TapPlan` auxiliary hidden-state capture for TP
    /// DFlash2 and/or post-final-norm hidden export for native MTP. Each target
    /// rank already owns the all-reduced activation; local capture avoids a
    /// second PCIe transfer before the replicated drafter context projection.
    /// Call on every TP rank with identical arguments before any forward or
    /// graph capture, enforcing the same row capacity. Engine callers must also
    /// propagate configuration failures before dispatching any rank forward.
    #[inline]
    pub(crate) fn has_speculative_taps(&self) -> bool {
        !self.tap_layer_ids.is_empty() || self.tap_final_postnorm
    }

    pub fn configure_speculative_taps(
        &mut self,
        tap_layer_ids: &[usize],
        tap_final_postnorm: bool,
        export_final_hidden: bool,
        max_tap_rows: usize,
    ) -> Result<()> {
        self.configure_speculative_taps_with_reduction(
            tap_layer_ids,
            tap_final_postnorm,
            false,
            export_final_hidden,
            max_tap_rows,
        )
    }

    pub fn configure_speculative_taps_with_reduction(
        &mut self,
        tap_layer_ids: &[usize],
        tap_final_postnorm: bool,
        hc_tap_next_attn_mix: bool,
        export_final_hidden: bool,
        max_tap_rows: usize,
    ) -> Result<()> {
        // Captured graphs own these destination addresses and the tap geometry.
        // Require configuration before capture rather than freeing live targets.
        if !self.decode_graph.is_empty()
            || !self.spec_verify_graphs.is_empty()
            || !self.batched_spec_verify_graphs.is_empty()
            || !self.batched_decode_graphs.is_empty()
        {
            return Err(loader_err(
                "configure speculative taps before decode graph capture",
            ));
        }
        let total_taps = tap_layer_ids.len() + usize::from(tap_final_postnorm);
        if (export_final_hidden || total_taps > 0) && max_tap_rows == 0 {
            return Err(loader_err("speculative tap capacity must be positive"));
        }
        if hc_tap_next_attn_mix && (!tap_layer_ids.is_empty() || tap_final_postnorm) {
            if self.cfg.hc_count <= 1 {
                return Err(loader_err(
                    "next_block_attn_mix speculative tap requires multi-stream HyperConnection target",
                ));
            }
            if self.cfg.mhc.is_some() {
                return Err(loader_err(
                    "next_block_attn_mix speculative tap is incompatible with mHC target",
                ));
            }
        }
        if tap_layer_ids
            .iter()
            .enumerate()
            .any(|(i, &id)| id >= self.execution_plan.len() || tap_layer_ids[..i].contains(&id))
        {
            return Err(loader_err("tap layer ids must be unique and in range"));
        }
        if tap_final_postnorm && self.final_residual.exports_pre_norm_hidden() {
            return Err(loader_err(
                "final_postnorm speculative tap is incompatible with folded final-norm signs",
            ));
        }
        if let Some(mhc) = self.cfg.mhc {
            for &id in tap_layer_ids {
                let phys = self.execution_plan[id];
                if phys >= mhc.start && phys < mhc.end - 1 {
                    return Err(loader_err(
                        "speculative taps cannot target interior (non-leave) mHC layers",
                    ));
                }
            }
        }
        self.device.make_current()?;
        self.stream.synchronize()?;
        let row_elems = max_tap_rows
            .checked_mul(self.cfg.hidden_size)
            .ok_or_else(|| loader_err("tap capacity overflow"))?;
        let tap_aux_bf16 = if total_taps > 0 {
            let bytes = row_elems
                .checked_mul(total_taps)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| loader_err("tap capacity overflow"))?;
            Some(DeviceBuffer::alloc(self.device.device_id, bytes)?)
        } else {
            None
        };
        let last_final_hidden_f16 = if export_final_hidden {
            let hc_mult = self.cfg.hc_count.max(1);
            let bytes = row_elems
                .checked_mul(hc_mult)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| loader_err("final hidden capacity overflow"))?;
            Some(DeviceBuffer::alloc(self.device.device_id, bytes)?)
        } else {
            None
        };
        self.tap_layer_ids = tap_layer_ids.to_vec();
        self.tap_final_postnorm = tap_final_postnorm;
        self.hc_tap_next_attn_mix = hc_tap_next_attn_mix && total_taps > 0;
        self.max_tap_rows = max_tap_rows;
        self.tap_aux_bf16 = tap_aux_bf16;
        self.last_final_hidden_f16 = last_final_hidden_f16;
        if (export_final_hidden || total_taps > 0) && self.rank == 0 {
            let _ = self
                .batched_decode_io
                .ensure_pipeline_hidden_slot_ptr(0, self.cfg.hyper_hidden_size() * 2);
        }
        if total_taps == 0 && !export_final_hidden && max_tap_rows == 0 {
            self.speculative_logits_rows = 0;
            self.speculative_logits = None;
        }
        Ok(())
    }

    /// Maximum aligned ordinary prefill budget, including worst-case selected outputs.
    pub fn ordinary_prefill_token_capacity(&self, max_num_seqs: usize) -> Result<usize> {
        let max_chunks = if self.cfg.uses_tiered_moe() {
            96
        } else if self.cfg.requires_atomic_prefix_prefill() || self.lora_runtime.is_some() {
            64
        } else {
            32
        };
        let has_active_midloop = self.any_midloop_configured();
        let midloop_gdn_snap_bytes: usize =
            if has_active_midloop && let Some(first_st) = self.state_pool.layers.first() {
                let total_slots = self.state_pool.total_slots.max(1);
                let conv_slot_b = first_st.conv_state.len_bytes / total_slots;
                let ssm_slot_b = first_st.ssm_state.len_bytes / total_slots;
                let active_slots = max_num_seqs.clamp(1, total_slots);
                let max_span_gdn = self.max_midloop_span_gdn_layers();
                max_span_gdn.saturating_mul(
                    active_slots
                        .saturating_mul(conv_slot_b.saturating_add(ssm_slot_b))
                        .saturating_add(512),
                )
            } else {
                0
            };
        let local_vocab_for_scratch = if self.lm_head.is_some() {
            self.local_vocab_size
        } else {
            0
        };
        scratch::token_capacity_up_to(
            self.scratch_arena.capacity(),
            self.cfg.hidden_size,
            local_vocab_for_scratch,
            max_num_seqs,
            max_chunks,
            |tokens| {
                let streams = if self.final_residual.is_hyper_connection() {
                    self.cfg.hc_count.max(1)
                } else {
                    1
                };
                let hc_extra = if self.final_residual.is_hyper_connection() {
                    tokens * (streams - 1) * self.cfg.hidden_size * 2 + tokens * streams * 4 + 512
                } else {
                    0
                };
                let mhc_extra = if let Some(mhc) = self.cfg.mhc {
                    tokens
                        .saturating_mul(mhc.streams + 1)
                        .saturating_mul(self.cfg.hidden_size)
                        .saturating_mul(2)
                        .saturating_add(
                            tokens
                                .saturating_mul(mhc.streams + mhc.streams * mhc.streams)
                                .saturating_mul(4),
                        )
                        .saturating_add(1024)
                } else {
                    0
                };
                let midloop_extra = if has_active_midloop {
                    tokens
                        .saturating_mul(streams)
                        .saturating_mul(self.cfg.hidden_size)
                        .saturating_mul(2)
                        .saturating_add(256)
                        .saturating_add(midloop_gdn_snap_bytes)
                } else {
                    0
                };
                layer_scratch_layout(&self.cfg, self.tp_size, tokens)
                    .ok()
                    .map(|l| {
                        let transform = if matches!(
                            self.cfg.quant,
                            QuantScheme::CompressedTensors { rules: Some(_), .. }
                        ) {
                            if self.cfg.uses_tiered_moe() {
                                // On tiered MoE (`qwen4_exp`), producer-fused H_64 covers
                                // `o_proj`, `out_proj`, and `shared_down_proj`, so `ex.scratch_ptr`
                                // only holds one `hidden_size`-wide prerotated FP16 input buffer
                                // (`required_bytes` already includes the first 8 MiB of `ex.scratch_size`).
                                tokens
                                    .saturating_mul(self.cfg.hidden_size.div_ceil(128) * 128)
                                    .saturating_mul(2)
                                    .saturating_add(512)
                                    .saturating_sub(8 * 1024 * 1024)
                            } else {
                                let max_dim = self
                                    .cfg
                                    .hidden_size
                                    .max(self.cfg.intermediate_size)
                                    .max(self.cfg.num_attention_heads * self.cfg.head_dim)
                                    .max(
                                        self.cfg.linear_num_value_heads
                                            * self.cfg.linear_value_head_dim,
                                    )
                                    .div_ceil(128)
                                    * 128;
                                tokens
                                    .saturating_mul(max_dim)
                                    .saturating_mul(4)
                                    .saturating_add(512)
                            }
                        } else {
                            0
                        };
                        l.0.saturating_add(hc_extra)
                            .saturating_add(mhc_extra)
                            .saturating_add(midloop_extra)
                            .saturating_add(transform)
                    })
            },
        )
        .ok_or_else(|| loader_err("scratch cannot fit one 64-token prefill chunk"))
    }
}

// SAFETY: moving a rank transfers its CUDA owners, not host references into device
// storage. Forward/load entrypoints select the device on the executing thread;
// scoped TP workers receive exclusive rank borrows and join before returning.
// Moving is not synchronization: callers must still order queued work and must
// not use copied raw addresses concurrently with the new owner.
#[cfg(feature = "cuda")]
unsafe impl Send for Qwen3_5ModelRank {}
