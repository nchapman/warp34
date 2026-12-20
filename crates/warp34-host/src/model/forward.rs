//! Rank-local hybrid attention/GDN forward execution and metadata upload.

use super::*;

/// All layer phases share an overlay; outputs and GEMM workspace are reserved after it.
#[cfg(feature = "cuda")]
struct ForwardScratch {
    residual: u64,
    normed: u64,
    block: u64,
    mlp: u64,
    injection: u64,
    mhc_residual: u64,
    mhc_post: u64,
    mhc_mix: u64,
    mhc_branch: u64,
    midloop_residual: u64,
    midloop_gdn_snaps: Vec<(u64, usize, u64, usize)>,
    attention: [u64; 6],
    gdn: [u64; 5],
    ffn: [u64; 10],
    ple: [u64; 3],
    qsa: [u64; 7],
    overlay_end: u64,
}

#[cfg(feature = "cuda")]
impl Qwen3_5ModelRank {
    fn alloc_forward_scratch(&mut self, rows: usize) -> Result<ForwardScratch> {
        let h = self.cfg.hidden_size;
        let streams = if self.final_residual.is_hyper_connection() {
            self.cfg.hc_count.max(1)
        } else {
            1
        };
        let residual = self.scratch_arena.alloc_aligned(rows * streams * h * 2)?;
        let normed = self.scratch_arena.alloc_aligned(rows * h * 2)?;
        let block = self.scratch_arena.alloc_aligned(rows * h * 2)?;
        let mlp = self.scratch_arena.alloc_aligned(rows * h * 2)?;
        let injection = if self.final_residual.is_hyper_connection() {
            self.scratch_arena.alloc_aligned(rows * streams * 4)?
        } else {
            0
        };
        let (mhc_residual, mhc_post, mhc_mix, mhc_branch) = if let Some(mhc) = self.cfg.mhc {
            (
                self.scratch_arena
                    .alloc_aligned(rows * mhc.streams * h * 2)?,
                self.scratch_arena.alloc_aligned(rows * mhc.streams * 4)?,
                self.scratch_arena
                    .alloc_aligned(rows * mhc.streams * mhc.streams * 4)?,
                self.scratch_arena.alloc_aligned(rows * h * 2)?,
            )
        } else {
            (0, 0, 0, 0)
        };
        let midloop_specs = self.active_midloop_specs();
        let has_active_midloop = midloop_specs.iter().any(|&(_, _, passes)| passes > 1);
        let midloop_residual = if has_active_midloop {
            self.scratch_arena.alloc_aligned(rows * streams * h * 2)?
        } else {
            0
        };
        let mut midloop_gdn_snaps = Vec::new();
        if has_active_midloop
            && !self.last_batch_state_slots.is_empty()
            && let Some(first_st) = self.state_pool.layers.first()
        {
            let total_slots = self.state_pool.total_slots.max(1);
            let conv_slot_b = first_st.conv_state.len_bytes / total_slots;
            let ssm_slot_b = first_st.ssm_state.len_bytes / total_slots;
            let active_slots = self.last_batch_state_slots.len().min(total_slots);
            let max_span_gdn = self
                .active_midloop_specs()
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
                .unwrap_or(0);
            for _ in 0..max_span_gdn {
                let conv_snap = self
                    .scratch_arena
                    .alloc_aligned(active_slots * conv_slot_b)?;
                let ssm_snap = self
                    .scratch_arena
                    .alloc_aligned(active_slots * ssm_slot_b)?;
                midloop_gdn_snaps.push((conv_snap, conv_slot_b, ssm_snap, ssm_slot_b));
            }
        }
        let (attention, gdn, ffn, ple, qsa, overlay_end) =
            alloc_layer_scratch(&mut self.scratch_arena, &self.cfg, self.tp_size, rows)?;
        Ok(ForwardScratch {
            residual,
            normed,
            block,
            mlp,
            injection,
            mhc_residual,
            mhc_post,
            mhc_mix,
            mhc_branch,
            midloop_residual,
            midloop_gdn_snaps,
            attention,
            gdn,
            ffn,
            ple,
            qsa,
            overlay_end,
        })
    }

    #[inline]
    fn layer_tap_target(
        &self,
        layer_idx: usize,
        num_tokens: usize,
        h_dim: usize,
    ) -> (u64, i32, i32) {
        if num_tokens <= self.max_tap_rows
            && let Some(slot) = self.tap_layer_ids.iter().position(|&id| id == layer_idx)
            && let Some(buf) = &self.tap_aux_bf16
        {
            let total_taps = self.tap_layer_ids.len() + usize::from(self.tap_final_postnorm);
            (
                buf.addr(),
                (total_taps * h_dim) as i32,
                (slot * h_dim) as i32,
            )
        } else {
            (0, 0, 0)
        }
    }

    fn record_final_forward_dump(
        &self,
        residual: u64,
        normed: u64,
        rows: usize,
        h: usize,
        dump: &mut ForwardDump,
    ) -> Result<()> {
        let streams = if self.final_residual.is_hyper_connection() {
            self.cfg.hc_count.max(1)
        } else {
            1
        };
        Self::record_dump_f16(
            &self.stream,
            residual,
            vec![rows, streams * h],
            &format!("layer_{}_hidden_after", self.layers.len() - 1),
            dump,
        )?;
        Self::record_dump_f16(&self.stream, normed, vec![rows, h], "final_norm", dump)?;
        if rows <= self.max_tap_rows {
            let total_taps = self.tap_layer_ids.len() + usize::from(self.tap_final_postnorm);
            if let Some(buf) = &self.tap_aux_bf16
                && total_taps > 0
            {
                let cols = total_taps * h;
                let mut host = vec![0u16; rows * cols];
                check_rc(
                    // SAFETY: tap capacity is bounded by max_tap_rows; host lives through synchronization.
                    unsafe {
                        ffi::warp34_memcpy_d2h_async(
                            host.as_mut_ptr().cast(),
                            buf.addr() as *const c_void,
                            host.len() * 2,
                            self.stream.handle,
                        )
                    },
                    "record_dump_bf16 d2h",
                )?;
                self.stream.synchronize()?;
                dump.tensors_f32.insert(
                    "tap_aux_bf16".into(),
                    (
                        vec![rows, cols],
                        host.into_iter()
                            .map(|b| f32::from_bits((b as u32) << 16))
                            .collect(),
                    ),
                );
            }
            if let Some(buf) = &self.last_final_hidden_f16 {
                Self::record_dump_f16(
                    &self.stream,
                    buf.addr(),
                    vec![rows, streams * h],
                    "last_final_hidden_f16",
                    dump,
                )?;
            }
        }
        Ok(())
    }

    /// Enqueues the model and samples the last row. Device addresses and batch indices must
    /// remain valid through stream/graph completion; the caller owns their capacities.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_device_batches(
        &mut self,
        token_ids_ptr: u64,
        positions_ptr: u64,
        num_tokens: usize,
        attn_batch: &Warp34AttentionBatch,
        gdn_batch: &Warp34GdnBatch,
        tp2: Option<&Tp2Collectives>,
        out_greedy_id_ptr: u64,
        out_top5_ids_ptr: u64,
        out_top5_logprobs_ptr: u64,
        mut dump_out: Option<&mut ForwardDump>,
    ) -> Result<i32> {
        self.device.make_current()?;
        self.scratch_arena.reset();
        let s = self.alloc_forward_scratch(num_tokens)?;
        let logits = self
            .scratch_arena
            .alloc_aligned(self.local_vocab_size * 2)?;
        self.last_logits_ptr = logits;
        self.last_logits_rows = 1;
        let (ws, cap) = self.scratch_arena.remaining_workspace();
        let ex = self.stream.exec(ws, cap);
        let final_out = self.final_norm_target(num_tokens, s.normed);
        self.run_layer_stack(
            &ex,
            token_ids_ptr,
            positions_ptr,
            num_tokens,
            attn_batch,
            gdn_batch,
            tp2,
            &s,
            final_out,
            dump_out.as_deref_mut(),
        )?;
        let lm_head = self
            .lm_head
            .as_ref()
            .ok_or_else(|| loader_err("checkpoint has no lm_head for token generation"))?;
        lm_head.forward(
            &ex,
            &self.cublas,
            self.marlin_ws.addr(),
            self.marlin_ws.len_bytes / 4,
            final_out + ((num_tokens - 1) * self.cfg.hidden_size * 2) as u64,
            logits,
            1,
        )?;
        if self.cfg.output_multiplier != 1.0 || self.cfg.final_logit_softcapping.is_some() {
            check_rc(
                // SAFETY: `logits` holds one row of `local_vocab_size` FP16 elements.
                unsafe {
                    ffi::warp34_scale_softcap_logits_f16(
                        &ex,
                        logits as *mut c_void,
                        core::ptr::null(),
                        1,
                        self.local_vocab_size as i32,
                        self.cfg.output_multiplier,
                        self.cfg.final_logit_softcapping.unwrap_or(0.0),
                    )
                },
                "warp34_scale_softcap_logits_f16",
            )?;
        }
        if tp2.is_some() {
            self.sample_forward_rows(
                &ex,
                tp2,
                logits,
                1,
                out_greedy_id_ptr,
                [
                    self.decode_io.local_max_id.addr(),
                    self.decode_io.local_max_val_ptr(),
                    self.decode_io.global_max_val.addr(),
                ],
            )?;
        }
        if tp2.is_none() || (out_top5_ids_ptr != 0 && out_top5_logprobs_ptr != 0) {
            check_rc(
                // SAFETY: logits is one vocab row; caller supplies five-element optional outputs.
                unsafe {
                    ffi::warp34_sampler_greedy_top5_f16(
                        &ex,
                        logits as *const c_void,
                        if tp2.is_some() {
                            self.decode_io.local_max_id.addr()
                        } else {
                            out_greedy_id_ptr
                        } as *mut i32,
                        out_top5_ids_ptr as *mut i32,
                        out_top5_logprobs_ptr as *mut f32,
                        1,
                        self.local_vocab_size as i32,
                        self.vocab_offset as i32,
                    )
                },
                "warp34_sampler_greedy_top5_f16 (top5)",
            )?;
        }
        if let Some(dump) = dump_out
            && self.rank == 0
        {
            Self::record_dump_f16(
                &self.stream,
                logits,
                vec![self.local_vocab_size],
                "logits_last",
                dump,
            )?;
        }
        Ok(0)
    }

    fn final_norm_target(&self, rows: usize, fallback: u64) -> u64 {
        if !self.final_residual.exports_pre_norm_hidden()
            && rows <= self.max_tap_rows
            && let Some(buf) = &self.last_final_hidden_f16
        {
            buf.addr()
        } else {
            fallback
        }
    }

    fn sample_forward_rows(
        &self,
        ex: &Warp34Exec,
        tp2: Option<&Tp2Collectives>,
        logits: u64,
        rows: usize,
        output: u64,
        [local_ids, local_vals, global_vals]: [u64; 3],
    ) -> Result<()> {
        check_rc(
            // SAFETY: caller reserves rows logits and ID/value outputs; null top IDs selects local argmax.
            unsafe {
                ffi::warp34_sampler_greedy_top5_f16(
                    ex,
                    logits as *const c_void,
                    if tp2.is_some() { local_ids } else { output } as *mut i32,
                    core::ptr::null_mut(),
                    if tp2.is_some() {
                        local_vals as *mut f32
                    } else {
                        core::ptr::null_mut()
                    },
                    rows as i32,
                    self.local_vocab_size as i32,
                    self.vocab_offset as i32,
                )
            },
            "warp34_sampler_greedy_top5_f16",
        )?;
        if let Some(comm) = tp2 {
            comm.all_gather_top1_f32_i32(
                ex,
                local_vals,
                local_ids,
                global_vals,
                output,
                self.rank as i32,
                rows as i32,
            )?;
        }
        Ok(())
    }

    /// Evaluates the stack and returns one greedy ID per selected row.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_selected_rows(
        &mut self,
        token_ids_ptr: u64,
        positions_ptr: u64,
        num_tokens: usize,
        attn_batch: &Warp34AttentionBatch,
        gdn_batch: &Warp34GdnBatch,
        tp2: Option<&Tp2Collectives>,
        selected_rows: &[usize],
    ) -> Result<Vec<i32>> {
        self.forward_selected_rows_maybe_skip_greedy(
            token_ids_ptr,
            positions_ptr,
            num_tokens,
            attn_batch,
            gdn_batch,
            tp2,
            selected_rows,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_selected_rows_maybe_skip_greedy(
        &mut self,
        token_ids_ptr: u64,
        positions_ptr: u64,
        num_tokens: usize,
        attn_batch: &Warp34AttentionBatch,
        gdn_batch: &Warp34GdnBatch,
        tp2: Option<&Tp2Collectives>,
        selected_rows: &[usize],
        skip_host_greedy: bool,
    ) -> Result<Vec<i32>> {
        if skip_host_greedy && !selected_rows.is_empty() {
            let (_, use_spec) = self.forward_selected_rows_device(
                token_ids_ptr,
                positions_ptr,
                num_tokens,
                attn_batch,
                gdn_batch,
                tp2,
                selected_rows,
                None,
                false,
            )?;
            self.speculative_logits_rows = if use_spec { selected_rows.len() } else { 0 };
            return Ok(Vec::new());
        }
        let (out, use_spec) = self.forward_selected_rows_device(
            token_ids_ptr,
            positions_ptr,
            num_tokens,
            attn_batch,
            gdn_batch,
            tp2,
            selected_rows,
            None,
            !selected_rows.is_empty(),
        )?;
        let mut ids = vec![0i32; selected_rows.len()];
        if !ids.is_empty() {
            check_rc(
                // SAFETY: device output and host vector both contain selected_rows.len() i32s.
                unsafe {
                    ffi::warp34_memcpy_d2h_async(
                        ids.as_mut_ptr().cast(),
                        out as *const c_void,
                        ids.len() * 4,
                        self.stream.handle,
                    )
                },
                "copy selected greedy ids",
            )?;
        }
        self.stream.synchronize()?;
        self.speculative_logits_rows = if use_spec { selected_rows.len() } else { 0 };
        Ok(ids)
    }

    /// Device-only selected-row core; no synchronization unless tiered host dispatch requires it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_selected_rows_device(
        &mut self,
        token_ids_ptr: u64,
        positions_ptr: u64,
        num_tokens: usize,
        attn_batch: &Warp34AttentionBatch,
        gdn_batch: &Warp34GdnBatch,
        tp2: Option<&Tp2Collectives>,
        selected_rows: &[usize],
        out_greedy_ids_override: Option<u64>,
        emit_device_greedy: bool,
    ) -> Result<(u64, bool)> {
        if selected_rows.iter().any(|&r| r >= num_tokens) {
            return Err(loader_err("selected row outside token batch"));
        }
        self.speculative_logits_rows = 0;
        self.device.make_current()?;
        self.scratch_arena.reset();
        let h = self.cfg.hidden_size;
        let s = self.alloc_forward_scratch(num_tokens)?;
        let n = selected_rows.len();
        let use_spec = n > 0
            && self
                .speculative_logits
                .as_ref()
                .is_some_and(|b| n <= b.len_bytes / (self.local_vocab_size * 2));
        let logits = if n == 0 {
            0
        } else if use_spec {
            self.speculative_logits.as_ref().unwrap().addr()
        } else {
            self.scratch_arena
                .alloc_aligned(n * self.local_vocab_size * 2)?
        };
        let contiguous = n > 0
            && selected_rows
                .iter()
                .enumerate()
                .all(|(i, &r)| r == selected_rows[0] + i);
        let gathered = if n > 0 && !contiguous {
            self.scratch_arena.alloc_aligned(n * h * 2)?
        } else {
            0
        };
        let output = if emit_device_greedy && n > 0 {
            if let Some(out) = out_greedy_ids_override {
                out
            } else {
                self.scratch_arena.alloc_aligned(n * 4)?
            }
        } else {
            0
        };
        let (local_ids, local_vals, global_vals) = if emit_device_greedy && n > 0 && tp2.is_some() {
            (
                self.scratch_arena.alloc_aligned(n * 4)?,
                self.scratch_arena.alloc_aligned(n * 4)?,
                self.scratch_arena.alloc_aligned(n * 4)?,
            )
        } else {
            (0, 0, 0)
        };
        let (ws, cap) = self.scratch_arena.remaining_workspace();
        let ex = self.stream.exec(ws, cap);
        let final_out = self.final_norm_target(num_tokens, s.normed);
        self.run_layer_stack(
            &ex,
            token_ids_ptr,
            positions_ptr,
            num_tokens,
            attn_batch,
            gdn_batch,
            tp2,
            &s,
            final_out,
            None,
        )?;
        self.last_logits_ptr = logits;
        self.last_logits_rows = n;
        if n == 0 {
            return Ok((0, false));
        }
        let lm_head = self
            .lm_head
            .as_ref()
            .ok_or_else(|| loader_err("checkpoint has no lm_head for token generation"))?;
        let orig_lora_ids_ptr = self.lora_runtime.as_ref().map_or(0, |rt| {
            rt.state
                .token_lora_ids_ptr
                .load(std::sync::atomic::Ordering::Relaxed)
        });
        let (hidden, lm_lora_ids_ptr) = if contiguous {
            let h_ptr = final_out + (selected_rows[0] * h * 2) as u64;
            let l_ptr = if orig_lora_ids_ptr != 0 {
                orig_lora_ids_ptr + (selected_rows[0] * 4) as u64
            } else {
                0
            };
            (h_ptr, l_ptr)
        } else {
            let l_ptr = if orig_lora_ids_ptr != 0 {
                self.batch_meta_arena.alloc_aligned(n * 4)?
            } else {
                0
            };
            let mut i = 0usize;
            while i < n {
                let start_row = selected_rows[i];
                let mut run_len = 1usize;
                while i + run_len < n && selected_rows[i + run_len] == start_row + run_len {
                    run_len += 1;
                }
                check_rc(
                    // SAFETY: rows were checked above and destination reserves n disjoint hidden rows.
                    unsafe {
                        ffi::warp34_memcpy_d2d_async(
                            (gathered + (i * h * 2) as u64) as *mut c_void,
                            (final_out + (start_row * h * 2) as u64) as *const c_void,
                            run_len * h * 2,
                            self.stream.handle,
                        )
                    },
                    "gather selected hidden rows",
                )?;
                if l_ptr != 0 {
                    check_rc(
                        // SAFETY: `orig_lora_ids_ptr` holds `num_tokens` i32s and `l_ptr` reserves `n` i32s.
                        unsafe {
                            ffi::warp34_memcpy_d2d_async(
                                (l_ptr + (i * 4) as u64) as *mut c_void,
                                (orig_lora_ids_ptr + (start_row * 4) as u64) as *const c_void,
                                run_len * 4,
                                self.stream.handle,
                            )
                        },
                        "gather selected lora ids",
                    )?;
                }
                i += run_len;
            }
            (gathered, l_ptr)
        };
        if orig_lora_ids_ptr != 0
            && let Some(rt) = &self.lora_runtime
        {
            rt.state.set_device_ids(lm_lora_ids_ptr);
        }
        let lm_res = lm_head.forward(
            &ex,
            &self.cublas,
            self.marlin_ws.addr(),
            self.marlin_ws.len_bytes / 4,
            hidden,
            logits,
            n,
        );
        if orig_lora_ids_ptr != 0
            && let Some(rt) = &self.lora_runtime
        {
            rt.state.set_device_ids(orig_lora_ids_ptr);
        }
        lm_res?;
        if self.cfg.output_multiplier != 1.0 || self.cfg.final_logit_softcapping.is_some() {
            check_rc(
                // SAFETY: `logits` holds `n * local_vocab_size` FP16 elements.
                unsafe {
                    ffi::warp34_scale_softcap_logits_f16(
                        &ex,
                        logits as *mut c_void,
                        core::ptr::null(),
                        n as i32,
                        self.local_vocab_size as i32,
                        self.cfg.output_multiplier,
                        self.cfg.final_logit_softcapping.unwrap_or(0.0),
                    )
                },
                "warp34_scale_softcap_logits_f16 (multi_row)",
            )?;
        }
        if emit_device_greedy {
            self.sample_forward_rows(
                &ex,
                tp2,
                logits,
                n,
                output,
                [local_ids, local_vals, global_vals],
            )?;
        }
        Ok((output, use_spec))
    }

    /// The one model spine. Residual policy, PLE, QSA and tiered FFN are independent capabilities.
    #[allow(clippy::too_many_arguments, clippy::cognitive_complexity)]
    fn run_layer_stack(
        &mut self,
        ex: &Warp34Exec,
        token_ids: u64,
        positions: u64,
        rows: usize,
        attn: &Warp34AttentionBatch,
        gdn_batch: &Warp34GdnBatch,
        tp2: Option<&Tp2Collectives>,
        s: &ForwardScratch,
        final_out: u64,
        mut dump_out: Option<&mut ForwardDump>,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let allow_w4a8_prefill = !self.is_capturing_graph
            && dump_out.is_none()
            && rows >= 128
            && attn.max_q_len >= 128
            && gdn_batch.max_verify_tokens == 0
            && gdn_batch.spec_state_indices.is_null();
        let layer_ex = Warp34Exec {
            flags: if allow_w4a8_prefill {
                ex.flags | ffi::WARP34_EXEC_FLAG_ALLOW_W4A8_PREFILL
            } else {
                ex.flags
            },
            ..*ex
        };
        let ex = &layer_ex;
        let hc = self.final_residual.is_hyper_connection();
        let streams = if hc { self.cfg.hc_count.max(1) } else { 1 };
        let lowrank = self.cfg.hc_lowrank;
        let eps = self.cfg.rms_norm_eps;
        let mw = self.marlin_ws.addr();
        let mi = self.marlin_ws.len_bytes / 4;
        let embed = if hc { s.normed } else { s.residual };
        check_rc(
            // SAFETY: embed reserves rows * h FP16 elements; caller supplies valid token IDs.
            unsafe {
                ffi::warp34_embed_lookup_f16(
                    ex,
                    token_ids as *const i32,
                    self.embed_tokens_ptr as *const c_void,
                    embed as *mut c_void,
                    core::ptr::null(),
                    rows as i32,
                    h as i32,
                    self.cfg.vocab_size as i32,
                )
            },
            "warp34_embed_lookup_f16",
        )?;
        if self.cfg.is_muse_glimmer() {
            check_rc(
                // SAFETY: `embed` holds `rows * h` FP16 elements; in-place weightless RMSNorm
                // completes its block reduction before writing back.
                unsafe {
                    ffi::warp34_rms_norm_weightless_f16(
                        ex,
                        embed as *const c_void,
                        embed as *mut c_void,
                        core::ptr::null(),
                        rows as i32,
                        h as i32,
                        eps,
                    )
                },
                "warp34_rms_norm_weightless_f16 (embed_norm)",
            )?;
        }
        if let Some((vis, indices, count)) = self.pending_visual_splice
            && count > 0
        {
            check_rc(
                // SAFETY: vision path keeps the embeddings and destination indices live through forward.
                unsafe {
                    ffi::warp34_embedding_splice_f16(
                        ex,
                        embed as *mut c_void,
                        vis as *const c_void,
                        indices as *const i32,
                        count as i32,
                        h as i32,
                    )
                },
                "warp34_embedding_splice_f16",
            )?;
        }
        if let Some(dump) = dump_out.as_deref_mut()
            && self.rank == 0
        {
            Self::record_dump_f16(&self.stream, embed, vec![rows, h], "embed", dump)?;
        }
        self.final_residual
            .init_streams(ex, embed, s.residual, rows, streams, h)?;
        let [pa, pb, pv] = s.ple;
        let [
            gu,
            act,
            router,
            topw,
            topids,
            interm,
            shgu,
            shact,
            shout,
            shgate,
        ] = s.ffn;
        // Graph capture may use a padded row count rather than the live batch size.
        let ple_staging = if let Some(p) = &self.ple_runtime {
            p.ensure_staging_rows(rows, "PLE forward exceeds staging capacity")?;
            p.staging_dev.addr()
        } else {
            0
        };
        let ple_state = self
            .state_pool
            .ple_conv_state
            .as_ref()
            .map_or(0, |b| b.addr());
        let top_k = self.cfg.num_experts_per_tok.max(1);
        if !self.is_capturing_graph
            && rows > 0
            && let Some(tm) = self.tiered_moe.as_mut()
            && !tm.supports_cuda_graph_for_tokens(rows, top_k)
        {
            tm.sync_all_dirty_from_device(&self.stream)?;
        }
        let mut active_midloop: Option<(usize, usize, usize, usize)> = None;
        let mut exec_idx = 0usize;
        while exec_idx < self.execution_plan.len() {
            let phys_idx = self.execution_plan[exec_idx];
            let cache_ord = self.exec_cache_ordinals[exec_idx];
            let layer_idx = phys_idx;
            if active_midloop.is_none()
                && let Some(&(a, b, passes)) = self
                    .active_midloop_specs()
                    .iter()
                    .find(|&&(a, _, passes)| a == layer_idx && passes > 1)
            {
                check_rc(
                    // SAFETY: midloop_residual and residual both hold rows * streams * h FP16 elements.
                    unsafe {
                        ffi::warp34_memcpy_d2d_async(
                            s.midloop_residual as *mut c_void,
                            s.residual as *const c_void,
                            rows * streams * h * 2,
                            self.stream.handle,
                        )
                    },
                    "snapshot midloop_residual",
                )?;
                for (st, &(conv_snap, conv_slot_b, ssm_snap, ssm_slot_b)) in self
                    .state_pool
                    .layers
                    .iter()
                    .filter(|st| st.layer_id >= a && st.layer_id <= b)
                    .zip(s.midloop_gdn_snaps.iter())
                {
                    for (slot_pos, &slot) in self.last_batch_state_slots.iter().enumerate() {
                        if slot >= self.state_pool.total_slots {
                            continue;
                        }
                        check_rc(
                            // SAFETY: slot < total_slots and conv_snap reserves last_batch_state_slots.len() * conv_slot_b bytes.
                            unsafe {
                                ffi::warp34_memcpy_d2d_async(
                                    (conv_snap + (slot_pos * conv_slot_b) as u64) as *mut c_void,
                                    (st.conv_state.addr() + (slot * conv_slot_b) as u64)
                                        as *const c_void,
                                    conv_slot_b,
                                    self.stream.handle,
                                )
                            },
                            "snapshot midloop gdn conv_state",
                        )?;
                        check_rc(
                            // SAFETY: slot < total_slots and ssm_snap reserves last_batch_state_slots.len() * ssm_slot_b bytes.
                            unsafe {
                                ffi::warp34_memcpy_d2d_async(
                                    (ssm_snap + (slot_pos * ssm_slot_b) as u64) as *mut c_void,
                                    (st.ssm_state.addr() + (slot * ssm_slot_b) as u64)
                                        as *const c_void,
                                    ssm_slot_b,
                                    self.stream.handle,
                                )
                            },
                            "snapshot midloop gdn ssm_state",
                        )?;
                    }
                }
                active_midloop = Some((a, b, passes, 0));
            }
            let layer = &self.layers[layer_idx];
            if let (Some(mhc_cfg), Some(mhc_w)) = (self.cfg.mhc, layer.mhc.as_ref()) {
                // SenseNova-Loop mHC layer: multi-stream residual with Sinkhorn routing.
                let valid_mask_ptr = attn.valid_token_mask as usize as u64;
                if phys_idx == mhc_cfg.start {
                    crate::ple::gpu_ops::hc_init_streams_f16(
                        ex,
                        s.residual,
                        s.mhc_residual,
                        valid_mask_ptr,
                        rows,
                        mhc_cfg.streams,
                        h,
                    )?;
                }
                crate::ple::gpu_ops::mhc_route_and_pre_f16(
                    ex,
                    s.mhc_residual,
                    mhc_w.attn_weight_ptr,
                    mhc_w.attn_bias_ptr,
                    s.mhc_branch,
                    s.mhc_post,
                    s.mhc_mix,
                    valid_mask_ptr,
                    rows,
                    mhc_cfg.streams,
                    h,
                    mhc_cfg.iterations,
                    mhc_cfg.fixed_identity,
                    mhc_cfg.pre_scale,
                )?;
                let allow_h512_norm =
                    tp2.is_none() && layer.residual.single_stream_input_norm_ptr().is_some();
                let (pre_attn_targets, pre_attn_had_block) = layer
                    .block
                    .pre_attn_norm_targets_with_block(s.normed, ex, rows, h, allow_h512_norm);
                let mhc_branch_ctx = super::HcStepContext {
                    ex,
                    cublas: &self.cublas,
                    marlin_ws_ptr: mw,
                    marlin_ws_ints: mi,
                    residual_buf: s.mhc_branch,
                    hc_residual_buf: s.mhc_branch,
                    hc_inj_weights_buf: 0,
                    ple_bufs: [pa, pb, pv],
                    num_tokens: rows,
                    hc_count: 1,
                    hc_lowrank: 0,
                    h_dim: h,
                    eps,
                };
                layer.residual.pre_attn_with_targets_block(
                    0,
                    false,
                    &mhc_branch_ctx,
                    pre_attn_targets,
                    pre_attn_had_block,
                )?;
                self.run_attention_block(
                    ex,
                    layer_idx,
                    cache_ord,
                    positions,
                    rows,
                    attn,
                    gdn_batch,
                    s,
                    pre_attn_targets,
                )?;
                if let Some(tp2) = tp2 {
                    tp2.all_reduce_chunked_f16(ex, s.block, s.block, self.rank as i32, rows * h)?;
                }
                if let Some(dump) = dump_out.as_deref_mut()
                    && self.rank == 0
                {
                    Self::record_dump_f16(
                        &self.stream,
                        s.block,
                        vec![rows, h],
                        &format!("exec_{exec_idx}_layer_{layer_idx}_attn_or_gdn_out"),
                        dump,
                    )?;
                }
                crate::ple::gpu_ops::mhc_merge_f16(
                    ex,
                    s.mhc_residual,
                    s.block,
                    s.mhc_post,
                    s.mhc_mix,
                    0,
                    valid_mask_ptr,
                    rows,
                    mhc_cfg.streams,
                    h,
                )?;
                crate::ple::gpu_ops::mhc_route_and_pre_f16(
                    ex,
                    s.mhc_residual,
                    mhc_w.ffn_weight_ptr,
                    mhc_w.ffn_bias_ptr,
                    s.mhc_branch,
                    s.mhc_post,
                    s.mhc_mix,
                    valid_mask_ptr,
                    rows,
                    mhc_cfg.streams,
                    h,
                    mhc_cfg.iterations,
                    mhc_cfg.fixed_identity,
                    mhc_cfg.pre_scale,
                )?;
                let (pre_mlp_targets, pre_mlp_had_block) = layer
                    .ffn
                    .pre_mlp_norm_targets_with_block(s.normed, s.mlp, ex, rows, h, allow_h512_norm);
                let post_ln_ptr = layer
                    .residual
                    .single_stream_post_attn_norm_ptr()
                    .ok_or_else(|| {
                        CudaError::new(-1, "mHC layer missing post_attention_layernorm_ptr")
                    })?;
                if pre_mlp_targets[1] != 0 && pre_mlp_had_block > 0 {
                    let norm_fn = match pre_mlp_had_block {
                        512 => ffi::warp34_gemma_rms_norm_hadamard512_f16,
                        1024 => ffi::warp34_gemma_rms_norm_hadamard1024_f16,
                        _ => ffi::warp34_gemma_rms_norm_hadamard_f16,
                    };
                    check_rc(
                        // SAFETY: mhc_branch and pre_mlp_targets hold rows * h FP16 elements.
                        unsafe {
                            norm_fn(
                                ex,
                                s.mhc_branch as *const c_void,
                                post_ln_ptr as *const c_void,
                                pre_mlp_targets[0] as *mut c_void,
                                pre_mlp_targets[1] as *mut c_void,
                                attn.valid_token_mask,
                                rows as i32,
                                h as i32,
                                eps,
                            )
                        },
                        "mhc post_attn_norm_hadamard",
                    )?;
                } else {
                    check_rc(
                        // SAFETY: mhc_branch and s.normed hold rows * h FP16 elements.
                        unsafe {
                            ffi::warp34_gemma_rms_norm_f16(
                                ex,
                                s.mhc_branch as *const c_void,
                                post_ln_ptr as *const c_void,
                                s.normed as *mut c_void,
                                attn.valid_token_mask,
                                rows as i32,
                                h as i32,
                                eps,
                            )
                        },
                        "mhc post_attn_norm",
                    )?;
                }
                layer.ffn.forward_and_execute_tiered_overlapped(
                    self.tiered_moe.as_mut(),
                    ex,
                    &self.stream,
                    self.is_capturing_graph,
                    &self.cublas,
                    mw,
                    mi,
                    s.normed,
                    s.mlp,
                    rows,
                    h,
                    self.cfg.intermediate_size / self.tp_size,
                    gu,
                    act,
                    router,
                    topw,
                    topids,
                    interm,
                    shgu,
                    shact,
                    shout,
                    shgate,
                    pre_mlp_targets[1],
                )?;
                if let Some(tp2) = tp2 {
                    tp2.all_reduce_chunked_f16(ex, s.mlp, s.mlp, self.rank as i32, rows * h)?;
                }
                let is_leave = phys_idx == mhc_cfg.end - 1;
                crate::ple::gpu_ops::mhc_merge_f16(
                    ex,
                    s.mhc_residual,
                    s.mlp,
                    s.mhc_post,
                    s.mhc_mix,
                    if is_leave { s.residual } else { 0 },
                    valid_mask_ptr,
                    rows,
                    mhc_cfg.streams,
                    h,
                )?;
                if is_leave {
                    let (tap_dst, tap_stride, tap_offset) =
                        self.layer_tap_target(exec_idx, rows, h);
                    if tap_dst != 0 {
                        check_rc(
                            // SAFETY: s.residual holds rows * h FP16s; tap_dst is sized for rows * tap_stride BF16s.
                            unsafe {
                                ffi::warp34_tap_add_f16_to_bf16(
                                    ex,
                                    s.residual as *const c_void,
                                    core::ptr::null(),
                                    tap_dst as *mut c_void,
                                    rows as i32,
                                    h as i32,
                                    tap_stride,
                                    tap_offset,
                                )
                            },
                            "mhc leave layer tap",
                        )?;
                    }
                }
                if let Some(dump) = dump_out.as_deref_mut()
                    && self.rank == 0
                    && exec_idx + 1 < self.execution_plan.len()
                {
                    if is_leave {
                        Self::record_dump_f16(
                            &self.stream,
                            s.residual,
                            vec![rows, h],
                            &format!("exec_{exec_idx}_layer_{layer_idx}_hidden_after"),
                            dump,
                        )?;
                    } else {
                        Self::record_dump_f16(
                            &self.stream,
                            s.mhc_residual,
                            vec![rows, mhc_cfg.streams * h],
                            &format!("exec_{exec_idx}_layer_{layer_idx}_mhc_after"),
                            dump,
                        )?;
                    }
                }
                if is_leave
                    && exec_idx + 1 == self.execution_plan.len()
                    && let Some(norm_w) = self.final_residual.single_stream_norm_ptr()
                {
                    check_rc(
                        // SAFETY: s.residual and final_out hold rows * h FP16 elements.
                        unsafe {
                            ffi::warp34_gemma_rms_norm_f16(
                                ex,
                                s.residual as *const c_void,
                                norm_w as *const c_void,
                                final_out as *mut c_void,
                                attn.valid_token_mask,
                                rows as i32,
                                h as i32,
                                eps,
                            )
                        },
                        "mhc final_rms_norm",
                    )?;
                }
                exec_idx += 1;
                continue;
            }
            if let Some(ple) = &layer.ple {
                ple.forward(
                    ex,
                    &self.cublas,
                    mw,
                    mi,
                    ple_staging,
                    s.residual,
                    s.normed,
                    pa,
                    pb,
                    pv,
                    ple_state,
                    gdn_batch,
                    rows,
                    streams,
                    h,
                    eps,
                )?;
            }
            // PLE mutates the residual: a single-stream layer must then redo the input norm,
            // rather than consume the norm fused by its predecessor before that mutation.
            // Similarly, midloop pass > 0 at loop start `a` or the layer `b + 1` immediately
            // following a midloop damped-Euler update must recompute its input norm from `s.residual`.
            let prev_was_mhc =
                exec_idx > 0 && self.layers[self.execution_plan[exec_idx - 1]].mhc.is_some();
            let redo_input_norm = layer.ple.is_some()
                || prev_was_mhc
                || active_midloop.is_some_and(|(a, _, _, pass_idx)| layer_idx == a && pass_idx > 0)
                || self
                    .active_midloop_specs()
                    .iter()
                    .any(|&(_, b, passes)| passes > 1 && b + 1 == layer_idx);
            let norm_layer_idx = if redo_input_norm { 0 } else { exec_idx };
            let hc_pre_normed = tp2.is_none() && !redo_input_norm && exec_idx > 0;
            let hc_ctx = super::HcStepContext {
                ex,
                cublas: &self.cublas,
                marlin_ws_ptr: mw,
                marlin_ws_ints: mi,
                residual_buf: s.residual,
                hc_residual_buf: s.residual,
                hc_inj_weights_buf: s.injection,
                ple_bufs: [pa, pb, pv],
                num_tokens: rows,
                hc_count: streams,
                hc_lowrank: lowrank,
                h_dim: h,
                eps,
            };
            let allow_h512_norm =
                tp2.is_none() && layer.residual.single_stream_input_norm_ptr().is_some();
            let norm_had_max_h = if layer.residual.is_sandwich_stream() {
                PRODUCER_FUSED_H64_SANDWICH_MAX_HIDDEN_SIZE
            } else {
                PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE
            };
            let (mut pre_attn_targets, pre_attn_had_block) =
                layer.block.pre_attn_norm_targets_with_block_max_h(
                    s.normed,
                    ex,
                    rows,
                    h,
                    allow_h512_norm,
                    norm_had_max_h,
                );
            let prev_attn_mix_tap = if self.hc_tap_next_attn_mix
                && exec_idx > 0
                && active_midloop
                    .is_none_or(|(a, _, _, pass_idx)| !(layer_idx == a && pass_idx > 0))
            {
                self.layer_tap_target(exec_idx - 1, rows, h)
            } else {
                (0, 0, 0)
            };
            if prev_attn_mix_tap.0 != 0 && pre_attn_targets[0] == 0 {
                pre_attn_targets[0] = s.mlp;
            }
            layer.residual.pre_attn_with_targets_block(
                norm_layer_idx,
                hc_pre_normed,
                &hc_ctx,
                pre_attn_targets,
                pre_attn_had_block,
            )?;
            if prev_attn_mix_tap.0 != 0 {
                let (tap_dst, tap_stride, tap_offset) = prev_attn_mix_tap;
                check_rc(
                    // SAFETY: pre_attn_targets[0] holds rows * h FP16s; tap_dst holds rows * tap_stride BF16s.
                    unsafe {
                        ffi::warp34_tap_add_f16_to_bf16(
                            ex,
                            pre_attn_targets[0] as *const c_void,
                            core::ptr::null(),
                            tap_dst as *mut c_void,
                            rows as i32,
                            h as i32,
                            tap_stride,
                            tap_offset,
                        )
                    },
                    "hc next_block_attn_mix layer tap",
                )?;
            }
            self.run_attention_block(
                ex,
                layer_idx,
                cache_ord,
                positions,
                rows,
                attn,
                gdn_batch,
                s,
                pre_attn_targets,
            )?;
            let (pre_mlp_targets, pre_mlp_had_block) =
                layer.ffn.pre_mlp_norm_targets_with_block_max_h(
                    s.normed,
                    s.mlp,
                    ex,
                    rows,
                    h,
                    allow_h512_norm,
                    norm_had_max_h,
                );
            layer.residual.post_attn_pre_mlp_with_targets_block(
                &hc_ctx,
                tp2,
                self.rank,
                s.block,
                pre_mlp_targets,
                pre_mlp_had_block,
                dump_out.is_some(),
            )?;
            if let Some(dump) = dump_out.as_deref_mut()
                && self.rank == 0
            {
                Self::record_dump_f16(
                    &self.stream,
                    s.block,
                    vec![rows, h],
                    &format!("layer_{layer_idx}_attn_or_gdn_out"),
                    dump,
                )?;
            }
            layer.ffn.forward_and_execute_tiered_overlapped(
                self.tiered_moe.as_mut(),
                ex,
                &self.stream,
                self.is_capturing_graph,
                &self.cublas,
                mw,
                mi,
                s.normed,
                s.mlp,
                rows,
                h,
                self.cfg.intermediate_size / self.tp_size,
                gu,
                act,
                router,
                topw,
                topids,
                interm,
                shgu,
                shact,
                shout,
                shgate,
                pre_mlp_targets[1],
            )?;
            let is_midloop_end = active_midloop.is_some_and(|(_, b, _, _)| layer_idx == b);
            let ([next_weight, next_out, next_had64], next_had_block) =
                if let Some(&next_phys) = self.execution_plan.get(exec_idx + 1) {
                    let next = &self.layers[next_phys];
                    if let Some(w) = next.residual.single_stream_input_norm_ptr() {
                        let ([no, nh], hb) = if next.ple.is_some() || next.mhc.is_some() {
                            ([s.normed, 0], 0)
                        } else {
                            let next_had_max_h = if next.residual.is_sandwich_stream() {
                                PRODUCER_FUSED_H64_SANDWICH_MAX_HIDDEN_SIZE
                            } else {
                                PRODUCER_FUSED_H64_MAX_HIDDEN_SIZE
                            };
                            next.block.pre_attn_norm_targets_with_block_max_h(
                                s.normed,
                                ex,
                                rows,
                                h,
                                allow_h512_norm,
                                next_had_max_h,
                            )
                        };
                        ([w, no, nh], hb)
                    } else if tp2.is_none() && !is_midloop_end && next.ple.is_none() {
                        ([next.residual.hc_input_norm_ptr().unwrap_or(0), pa, 0], 0)
                    } else {
                        ([0, 0, 0], 0)
                    }
                } else if let Some(w) = self.final_residual.single_stream_norm_ptr() {
                    ([w, final_out, 0], 0)
                } else if tp2.is_none() && !is_midloop_end {
                    ([self.final_residual.hc_norm_ptr().unwrap_or(0), pa, 0], 0)
                } else {
                    ([0, 0, 0], 0)
                };
            let is_final_midloop_pass =
                active_midloop.is_none_or(|(_, _, passes, pass_idx)| pass_idx + 1 == passes);
            let (dst, stride, offset) = if is_final_midloop_pass && !self.hc_tap_next_attn_mix {
                self.layer_tap_target(exec_idx, rows, h)
            } else {
                (0, 0, 0)
            };
            let next_norm_gemma_offset = if self.execution_plan.get(exec_idx + 1).is_some() {
                true
            } else {
                self.final_residual.single_stream_gemma_offset()
            };
            self.layers[layer_idx]
                .residual
                .post_mlp_with_targets_block_ex(
                    &hc_ctx,
                    tp2,
                    self.rank,
                    s.mlp,
                    [next_weight, next_out, next_had64],
                    next_had_block,
                    super::TapExport {
                        dst,
                        stride,
                        offset,
                    },
                    next_norm_gemma_offset,
                )?;
            if let Some((a, b, passes, pass_idx)) = active_midloop
                && layer_idx == b
            {
                let alpha = 1.0f32 / (passes as f32);
                let elem_count = (rows * streams * h) as i64;
                check_rc(
                    // SAFETY: s.residual and s.midloop_residual hold elem_count FP16 elements.
                    unsafe {
                        ffi::warp34_midloop_damped_euler_f16(
                            ex,
                            s.residual as *mut c_void,
                            s.midloop_residual as *const c_void,
                            s.residual as *const c_void,
                            elem_count,
                            alpha,
                        )
                    },
                    "warp34_midloop_damped_euler_f16",
                )?;
                if pass_idx + 1 < passes {
                    check_rc(
                        // SAFETY: midloop_residual and residual have identical size.
                        unsafe {
                            ffi::warp34_memcpy_d2d_async(
                                s.midloop_residual as *mut c_void,
                                s.residual as *const c_void,
                                rows * streams * h * 2,
                                self.stream.handle,
                            )
                        },
                        "update midloop_residual",
                    )?;
                    for (st, &(conv_snap, conv_slot_b, ssm_snap, ssm_slot_b)) in self
                        .state_pool
                        .layers
                        .iter()
                        .filter(|st| st.layer_id >= a && st.layer_id <= b)
                        .zip(s.midloop_gdn_snaps.iter())
                    {
                        for (slot_pos, &slot) in self.last_batch_state_slots.iter().enumerate() {
                            if slot >= self.state_pool.total_slots {
                                continue;
                            }
                            check_rc(
                                // SAFETY: slot < total_slots and conv_snap holds last_batch_state_slots.len() * conv_slot_b bytes.
                                unsafe {
                                    ffi::warp34_memcpy_d2d_async(
                                        (st.conv_state.addr() + (slot * conv_slot_b) as u64)
                                            as *mut c_void,
                                        (conv_snap + (slot_pos * conv_slot_b) as u64)
                                            as *const c_void,
                                        conv_slot_b,
                                        self.stream.handle,
                                    )
                                },
                                "restore midloop gdn conv_state",
                            )?;
                            check_rc(
                                // SAFETY: slot < total_slots and ssm_snap holds last_batch_state_slots.len() * ssm_slot_b bytes.
                                unsafe {
                                    ffi::warp34_memcpy_d2d_async(
                                        (st.ssm_state.addr() + (slot * ssm_slot_b) as u64)
                                            as *mut c_void,
                                        (ssm_snap + (slot_pos * ssm_slot_b) as u64)
                                            as *const c_void,
                                        ssm_slot_b,
                                        self.stream.handle,
                                    )
                                },
                                "restore midloop gdn ssm_state",
                            )?;
                        }
                    }
                    active_midloop = Some((a, b, passes, pass_idx + 1));
                    exec_idx = a;
                    continue;
                }
                active_midloop = None;
                if exec_idx + 1 == self.execution_plan.len()
                    && let Some(norm_w) = self.final_residual.single_stream_norm_ptr()
                {
                    check_rc(
                        // SAFETY: final_out and s.residual hold rows * h FP16 elements.
                        unsafe {
                            ffi::warp34_gemma_rms_norm_f16(
                                ex,
                                s.residual as *const c_void,
                                norm_w as *const c_void,
                                final_out as *mut c_void,
                                std::ptr::null(),
                                rows as i32,
                                h as i32,
                                eps,
                            )
                        },
                        "warp34_gemma_rms_norm_f16 (post-midloop final norm)",
                    )?;
                }
            }
            if exec_idx + 1 < self.execution_plan.len()
                && let Some(dump) = dump_out.as_deref_mut()
                && self.rank == 0
            {
                let key = if self.cfg.loop_settings.is_some() {
                    format!("exec_{exec_idx}_layer_{layer_idx}_hidden_after")
                } else {
                    format!("layer_{layer_idx}_hidden_after")
                };
                Self::record_dump_f16(
                    &self.stream,
                    s.residual,
                    vec![rows, streams * h],
                    &key,
                    dump,
                )?;
            }
            exec_idx += 1;
        }
        let final_hc_ctx = super::HcStepContext {
            ex,
            cublas: &self.cublas,
            marlin_ws_ptr: mw,
            marlin_ws_ints: mi,
            residual_buf: s.residual,
            hc_residual_buf: s.residual,
            hc_inj_weights_buf: s.injection,
            ple_bufs: [pa, pb, pv],
            num_tokens: rows,
            hc_count: streams,
            hc_lowrank: lowrank,
            h_dim: h,
            eps,
        };
        let final_hc_pre_normed = tp2.is_none()
            && !self.layers.is_empty()
            && !self
                .active_midloop_specs()
                .iter()
                .any(|&(_, b, passes)| passes > 1 && b + 1 == self.layers.len());
        self.final_residual.finish_stack_ex(
            &final_hc_ctx,
            &self.stream,
            final_out,
            if rows <= self.max_tap_rows {
                self.last_final_hidden_f16.as_ref()
            } else {
                None
            },
            final_hc_pre_normed,
        )?;
        if self.hc_tap_next_attn_mix && !self.execution_plan.is_empty() {
            let (tap_dst, tap_stride, tap_offset) =
                self.layer_tap_target(self.execution_plan.len() - 1, rows, h);
            if tap_dst != 0 {
                check_rc(
                    // SAFETY: final_out holds rows * h FP16s; tap_dst holds rows * tap_stride BF16s.
                    unsafe {
                        ffi::warp34_tap_add_f16_to_bf16(
                            ex,
                            final_out as *const c_void,
                            core::ptr::null(),
                            tap_dst as *mut c_void,
                            rows as i32,
                            h as i32,
                            tap_stride,
                            tap_offset,
                        )
                    },
                    "hc final_mixer layer tap",
                )?;
            }
        }
        if self.tap_final_postnorm
            && rows <= self.max_tap_rows
            && let Some(buf) = &self.tap_aux_bf16
        {
            let total_taps = self.tap_layer_ids.len() + 1;
            check_rc(
                // SAFETY: final_out holds rows * h FP16s; tap_aux_bf16 holds rows * total_taps * h BF16s.
                unsafe {
                    ffi::warp34_tap_add_f16_to_bf16(
                        ex,
                        final_out as *const c_void,
                        core::ptr::null(),
                        buf.addr() as *mut c_void,
                        rows as i32,
                        h as i32,
                        (total_taps * h) as i32,
                        (self.tap_layer_ids.len() * h) as i32,
                    )
                },
                "final_postnorm layer tap",
            )?;
        }
        self.last_norm_hidden_ptr = final_out;
        self.last_norm_hidden_rows = rows;
        self.last_mtp_hidden_ptr = match &self.final_residual {
            FinalResidual::SingleStream {
                norm_has_folded_signs: true,
                ..
            } => final_hc_ctx.residual_buf,
            FinalResidual::HyperConnection { .. } => final_hc_ctx.hc_residual_buf,
            FinalResidual::SingleStream {
                norm_has_folded_signs: false,
                ..
            } => final_out,
        };
        self.last_mtp_hidden_rows = rows;
        if let Some(dump) = dump_out
            && self.rank == 0
        {
            self.record_final_forward_dump(s.residual, final_out, rows, h, dump)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_attention_block(
        &self,
        ex: &Warp34Exec,
        layer_idx: usize,
        cache_ord: usize,
        positions: u64,
        rows: usize,
        attn: &Warp34AttentionBatch,
        batch: &Warp34GdnBatch,
        s: &ForwardScratch,
        [_pre_attn_out, pre_attn_had64]: [u64; 2],
    ) -> Result<()> {
        let mw = self.marlin_ws.addr();
        let mi = self.marlin_ws.len_bytes / 4;
        let eps = self.cfg.rms_norm_eps;
        match &self.layers[layer_idx].block {
            LayerBlockWeights::FullAttention(fa) => {
                let [qkv, q, k, gate, out, gated] = s.attention;
                let qh = self.cfg.num_attention_heads / self.tp_size;
                let kh = self.cfg.local_kv_heads(self.tp_size);
                let hd = self.cfg.head_dim;
                let kd = kh * hd;
                let layout = &self.kv_pool.layers[cache_ord].layout;
                let mut layer_attn = *attn;
                let layer_win = self.cfg.layer_sliding_window(layer_idx);
                if layer_win > 0 {
                    layer_attn.sliding_window = layer_win as i32;
                }
                if let Some(gate_proj) = &fa.output_gate_proj {
                    // Muse Glimmer: plain QKV projection (`q_dim + 2*kv_dim`), separate output
                    // gate projection reading pre-attn `normed`, weightless QK-norm + qk_scale +
                    // 1D NEOX iRoPE/NoPE.
                    let qd = qh * hd;
                    let stride = (qd + 2 * kd) as i32;
                    if pre_attn_had64 != 0 {
                        fa.qkv_proj.forward_prerotated(
                            ex,
                            &self.cublas,
                            mw,
                            mi,
                            pre_attn_had64,
                            qkv,
                            rows,
                        )?;
                        gate_proj.forward_prerotated(
                            ex,
                            &self.cublas,
                            mw,
                            mi,
                            pre_attn_had64,
                            gate,
                            rows,
                        )?;
                    } else {
                        fa.qkv_proj
                            .forward(ex, &self.cublas, mw, mi, s.normed, qkv, rows)?;
                        gate_proj.forward(ex, &self.cublas, mw, mi, s.normed, gate, rows)?;
                    }
                    check_rc(
                        // SAFETY: packed QKV and contiguous Q/K scratch buffers match local heads.
                        unsafe {
                            ffi::warp34_fused_qk_weightless_rmsnorm_irope_f16(
                                ex,
                                qkv as *const c_void,
                                (qkv + (qd * 2) as u64) as *const c_void,
                                positions as *const i32,
                                core::ptr::null(),
                                q as *mut c_void,
                                k as *mut c_void,
                                rows as i32,
                                qh as i32,
                                kh as i32,
                                hd as i32,
                                self.cfg.rotary_dim as i32,
                                stride,
                                stride,
                                self.cfg.layer_rope_theta(layer_idx),
                                eps,
                                self.cfg.qk_scale_factor,
                            )
                        },
                        "warp34_fused_qk_weightless_rmsnorm_irope_f16",
                    )?;
                    check_rc(
                        // SAFETY: K is contiguous, V is the packed QKV suffix.
                        unsafe {
                            ffi::warp34_kv_cache_write_strided(
                                ex,
                                layout,
                                &layer_attn,
                                k as *const c_void,
                                (qkv + ((qd + kd) * 2) as u64) as *const c_void,
                                kd as i32,
                                stride,
                            )
                        },
                        "warp34_kv_cache_write_strided (muse_glimmer)",
                    )?;
                } else {
                    let qgd = qh * hd * 2;
                    let stride = (qgd + 2 * kd) as i32;
                    if pre_attn_had64 != 0 {
                        fa.qkv_proj.forward_prerotated(
                            ex,
                            &self.cublas,
                            mw,
                            mi,
                            pre_attn_had64,
                            qkv,
                            rows,
                        )?;
                    } else {
                        fa.qkv_proj
                            .forward(ex, &self.cublas, mw, mi, s.normed, qkv, rows)?;
                    }
                    check_rc(
                        // SAFETY: packed QKV and separate Q/K/gate buffers match the local head geometry.
                        // Caller supplies position planes according to current_pos_plane_stride.
                        unsafe {
                            ffi::warp34_fused_qk_rmsnorm_rope_gate_strided_yarn_f16(
                                ex,
                                qkv as *const c_void,
                                (qkv + (qgd * 2) as u64) as *const c_void,
                                fa.q_norm_ptr as *const c_void,
                                fa.k_norm_ptr as *const c_void,
                                positions as *const i32,
                                core::ptr::null(),
                                q as *mut c_void,
                                k as *mut c_void,
                                gate as *mut c_void,
                                rows as i32,
                                self.current_pos_plane_stride,
                                qh as i32,
                                kh as i32,
                                hd as i32,
                                self.cfg.rotary_dim as i32,
                                self.cfg.mrope_section[0] as i32,
                                self.cfg.mrope_section[1] as i32,
                                self.cfg.mrope_section[2] as i32,
                                stride,
                                stride,
                                self.cfg.rope_theta,
                                eps,
                                self.cfg.yarn_factor,
                                self.cfg.yarn_low,
                                self.cfg.yarn_inv_span,
                                self.cfg.yarn_mscale,
                            )
                        },
                        "warp34_fused_qk_rmsnorm_rope_gate_strided_yarn_f16",
                    )?;
                    check_rc(
                        // SAFETY: K is contiguous, V is the packed projection suffix; batch slots index the owned KV pool.
                        unsafe {
                            ffi::warp34_kv_cache_write_strided(
                                ex,
                                layout,
                                &layer_attn,
                                k as *const c_void,
                                (qkv + ((qgd + kd) * 2) as u64) as *const c_void,
                                kd as i32,
                                stride,
                            )
                        },
                        "warp34_kv_cache_write_strided",
                    )?;
                }
                let attn = &layer_attn;
                let fuse_o_h64 = fa.o_proj.can_fuse_h64_from_producer();
                let fuse_o_h512 = !fuse_o_h64
                    && fa.qsa_indexer.is_none()
                    && fa.o_proj.can_fuse_h512_from_producer();
                let fuse_o_h1024 = !fuse_o_h64
                    && !fuse_o_h512
                    && fa.qsa_indexer.is_none()
                    && fa.o_proj.can_fuse_h1024_from_producer();
                let qsa_dense_prefill = fa.qsa_indexer.is_some()
                    && rows > 16
                    && (attn.max_seq_len as usize) <= self.cfg.indexer_budget;
                if let Some(indexer) = &fa.qsa_indexer {
                    let qsa_raw_k_state = self
                        .state_pool
                        .qsa_raw_k_state
                        .get(cache_ord)
                        .ok_or_else(|| loader_err("missing qsa_raw_k_state"))?
                        .addr();
                    fa.forward_qsa_attention(
                        indexer,
                        ex,
                        &self.cublas,
                        mw,
                        mi,
                        &self.cfg,
                        &self.kv_pool,
                        layout,
                        attn,
                        batch,
                        qsa_raw_k_state,
                        s.normed,
                        q,
                        gate,
                        gated,
                        s.qsa,
                        positions,
                        self.current_pos_plane_stride,
                        rows,
                        qh,
                        false,
                        fuse_o_h64,
                        cache_ord,
                        qsa_dense_prefill,
                    )?;
                }
                if fa.qsa_indexer.is_none() || qsa_dense_prefill {
                    check_rc(
                        // SAFETY: Q/output are local-Q-sized rows; KV writes precede attention on this stream.
                        unsafe {
                            ffi::warp34_paged_attention_f16(
                                ex,
                                layout,
                                attn,
                                q as *const c_void,
                                out as *mut c_void,
                                qh as i32,
                            )
                        },
                        "warp34_paged_attention_f16",
                    )?;
                    let gate_fn = if fuse_o_h64 {
                        ffi::warp34_apply_attn_output_gate_hadamard_f16
                    } else if fuse_o_h512 {
                        ffi::warp34_apply_attn_output_gate_hadamard512_f16
                    } else if fuse_o_h1024 {
                        ffi::warp34_apply_attn_output_gate_hadamard1024_f16
                    } else {
                        ffi::warp34_apply_attn_output_gate_f16
                    };
                    check_rc(
                        // SAFETY: attention, gate and destination are distinct local-Q-sized overlay buffers.
                        unsafe {
                            gate_fn(
                                ex,
                                out as *const c_void,
                                gate as *const c_void,
                                gated as *mut c_void,
                                core::ptr::null(),
                                rows as i32,
                                (qh * hd) as i32,
                            )
                        },
                        "warp34_apply_attn_output_gate_f16",
                    )?;
                }
                if fuse_o_h64 || fuse_o_h512 || fuse_o_h1024 {
                    fa.o_proj
                        .forward_prerotated(ex, &self.cublas, mw, mi, gated, s.block, rows)?;
                } else {
                    fa.o_proj
                        .forward(ex, &self.cublas, mw, mi, gated, s.block, rows)?;
                }
            }
            LayerBlockWeights::LinearAttention(gdn) => {
                let [qkvz, ba, conv, raw, normed] = s.gdn;
                let kh = self.cfg.linear_num_key_heads / self.tp_size;
                let vh = self.cfg.linear_num_value_heads / self.tp_size;
                let kd = self.cfg.linear_key_head_dim;
                let vd = self.cfg.linear_value_head_dim;
                let cd = 2 * kh * kd + vh * vd;
                let stride = (cd + vh * vd) as i32;
                // cuBLAS uses the main stream and Hadamard uses ex.scratch_ptr, so only custom
                // non-Hadamard small-N/Marlin projections may fork onto aux_stream.
                let fork = gdn.in_proj_ba.can_fork_on_aux_stream();
                if fork {
                    self.aux_fork_event.record_in_current_ctx(&self.stream)?;
                    self.aux_stream.wait_event(&self.aux_fork_event)?;
                    let aux = self.aux_stream.exec(0, 0);
                    gdn.in_proj_ba.forward(
                        &aux,
                        &self.cublas,
                        self.aux_marlin_ws.addr(),
                        self.aux_marlin_ws.len_bytes / 4,
                        s.normed,
                        ba,
                        rows,
                    )?;
                    self.aux_join_event
                        .record_in_current_ctx(&self.aux_stream)?;
                }
                if pre_attn_had64 != 0 {
                    gdn.in_proj_qkvz.forward_prerotated(
                        ex,
                        &self.cublas,
                        mw,
                        mi,
                        pre_attn_had64,
                        qkvz,
                        rows,
                    )?;
                } else {
                    gdn.in_proj_qkvz
                        .forward(ex, &self.cublas, mw, mi, s.normed, qkvz, rows)?;
                }
                if !fork {
                    gdn.in_proj_ba
                        .forward(ex, &self.cublas, mw, mi, s.normed, ba, rows)?;
                }
                let state = &self.state_pool.layers[cache_ord];
                check_rc(
                    // SAFETY: QKV is the cd prefix of each row; state indices are supplied by the batch caller.
                    unsafe {
                        ffi::warp34_gdn_causal_conv1d_strided_f16(
                            ex,
                            batch,
                            qkvz as *const c_void,
                            gdn.conv_weight_ptr as *const c_void,
                            core::ptr::null(),
                            state.conv_state.addr() as *mut c_void,
                            conv as *mut c_void,
                            cd as i32,
                            stride,
                            self.cfg.linear_conv_kernel_dim as i32,
                            self.state_pool.total_slots as i32,
                            1,
                        )
                    },
                    "warp34_gdn_causal_conv1d_strided_f16",
                )?;
                if fork {
                    self.stream.wait_event(&self.aux_join_event)?;
                }
                // Borrow the contiguous scratch arena tail `[normed .. arena_end)` for the
                // parallel 3-stage split-WY workspace (`pa/pb/pv` in `s.ple`, post-stack
                // `logits`, and `ex.scratch_ptr` are not live during `warp34_gdn_recurrent_strided_f16`).
                let arena_end = if ex.scratch_ptr == 0 {
                    s.overlay_end
                } else {
                    ex.scratch_ptr
                        .saturating_add(ex.scratch_size as u64)
                        .max(s.overlay_end)
                };
                let tail = arena_end.saturating_sub(normed) as usize;
                let recurrent_ex = if tail > ex.scratch_size {
                    self.stream.exec(normed, tail)
                } else {
                    *ex
                };
                check_rc(
                    // SAFETY: BA writer is joined; conv/raw/state match local heads. Borrowed tail expires before normed is written.
                    unsafe {
                        ffi::warp34_gdn_recurrent_strided_f16(
                            &recurrent_ex,
                            batch,
                            conv as *const c_void,
                            core::ptr::null(),
                            core::ptr::null(),
                            core::ptr::null(),
                            ba as *const c_void,
                            (ba + (vh * 2) as u64) as *const c_void,
                            gdn.a_log_ptr as *const f32,
                            gdn.dt_bias_ptr as *const f32,
                            state.ssm_state.addr() as *mut f32,
                            raw as *mut c_void,
                            kh as i32,
                            kd as i32,
                            vh as i32,
                            vd as i32,
                            (2 * vh) as i32,
                            self.state_pool.total_slots as i32,
                        )
                    },
                    "warp34_gdn_recurrent_strided_f16",
                )?;
                const GDN_FUSED_GATED_NORM_HEAD_DIM: usize = 128;
                let fuse_out_h64 = vd == GDN_FUSED_GATED_NORM_HEAD_DIM
                    && stride % 4 == 0
                    && gdn.out_proj.can_fuse_h64_from_producer();
                let gated_norm = match (
                    self.cfg.output_gate_type.eq_ignore_ascii_case("sigmoid"),
                    fuse_out_h64,
                ) {
                    (true, true) => ffi::warp34_rms_norm_gated_sigmoid_strided_hadamard_f16,
                    (true, false) => ffi::warp34_rms_norm_gated_sigmoid_strided_f16,
                    (false, true) => ffi::warp34_rms_norm_gated_silu_strided_hadamard_f16,
                    (false, false) => ffi::warp34_rms_norm_gated_silu_strided_f16,
                };
                check_rc(
                    // SAFETY: Z is the suffix of QKVZ; raw/normed contain rows * vh * vd elements.
                    unsafe {
                        gated_norm(
                            ex,
                            raw as *const c_void,
                            (qkvz + (cd * 2) as u64) as *const c_void,
                            gdn.norm_weight_ptr as *const c_void,
                            normed as *mut c_void,
                            core::ptr::null(),
                            rows as i32,
                            vh as i32,
                            vd as i32,
                            stride,
                            eps,
                        )
                    },
                    "warp34_rms_norm_gated_strided_f16",
                )?;
                if fuse_out_h64 {
                    gdn.out_proj.forward_prerotated(
                        ex,
                        &self.cublas,
                        mw,
                        mi,
                        normed,
                        s.block,
                        rows,
                    )?;
                } else {
                    gdn.out_proj
                        .forward(ex, &self.cublas, mw, mi, normed, s.block, rows)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload_batch_meta(
        &mut self,
        flat_tokens: &[i32],
        flat_positions: &[i32],
        q_start_loc: &[i32],
        ctx_lens_before: &[i32],
        seq_lens_after: &[i32],
        block_tables: &[i32],
        flat_write_slots: &[i32],
        state_in_indices: &[i32],
        state_out_indices: &[i32],
        has_initial_state: &[u8],
        spec_state_indices: &[i32],
        checkpoint_dst_indices: &[i32],
        checkpoint_token_offsets: &[i32],
        num_reqs: usize,
        total_tokens: usize,
        max_blocks_per_req: usize,
        max_q_len: usize,
        max_seq_len: usize,
        max_verify_tokens: usize,
        max_checkpoints_per_req: usize,
    ) -> Result<(u64, u64, Warp34AttentionBatch, Warp34GdnBatch)> {
        self.device.make_current()?;
        if self.cfg.uses_ple() {
            self.stage_ple_for_batch(
                flat_tokens,
                q_start_loc,
                state_in_indices,
                state_out_indices,
                has_initial_state,
                spec_state_indices,
                max_verify_tokens,
                checkpoint_dst_indices,
                checkpoint_token_offsets,
                max_checkpoints_per_req,
            )?;
        }
        self.batch_meta_arena.reset();
        let total_i32 = flat_tokens.len()
            + flat_positions.len()
            + q_start_loc.len()
            + ctx_lens_before.len()
            + seq_lens_after.len()
            + block_tables.len()
            + flat_write_slots.len()
            + state_in_indices.len()
            + state_out_indices.len()
            + spec_state_indices.len()
            + checkpoint_dst_indices.len()
            + checkpoint_token_offsets.len();
        let mut packed = Vec::with_capacity(total_i32);
        let push_slice = |v: &mut Vec<i32>, s: &[i32]| -> usize {
            let off = v.len();
            v.extend_from_slice(s);
            off
        };
        let off_tok = push_slice(&mut packed, flat_tokens);
        let off_pos = push_slice(&mut packed, flat_positions);
        let off_qs = push_slice(&mut packed, q_start_loc);
        let off_cb = push_slice(&mut packed, ctx_lens_before);
        let off_sa = push_slice(&mut packed, seq_lens_after);
        let off_bt = push_slice(&mut packed, block_tables);
        let off_ws = push_slice(&mut packed, flat_write_slots);
        let off_si = push_slice(&mut packed, state_in_indices);
        let off_so = push_slice(&mut packed, state_out_indices);
        let off_sp = push_slice(&mut packed, spec_state_indices);
        let off_cd = push_slice(&mut packed, checkpoint_dst_indices);
        let off_co = push_slice(&mut packed, checkpoint_token_offsets);
        self.last_batch_state_slots.clear();
        for (req_idx, &slot) in state_in_indices.iter().enumerate() {
            let is_init = has_initial_state.get(req_idx).copied().unwrap_or(1) != 0;
            if is_init && slot >= 0 && (slot as usize) < self.state_pool.total_slots {
                let u = slot as usize;
                if !self.last_batch_state_slots.contains(&u) {
                    self.last_batch_state_slots.push(u);
                }
            }
        }
        let base = self.batch_meta_arena.upload_slice(&packed, &self.stream)?;
        let ptr_at = |off: usize| -> u64 { base + (off * 4) as u64 };
        let has_init_ptr = self
            .batch_meta_arena
            .upload_slice(has_initial_state, &self.stream)?;
        let mask_mode = if self.active_noncausal_full_attention() {
            warp34_kernels::ffi::WARP34_ATTN_MASK_SYMMETRIC_WINDOW
        } else {
            WARP34_ATTN_MASK_CAUSAL
        };
        let attn_batch = Warp34AttentionBatch {
            query_start_loc: ptr_at(off_qs) as *const i32,
            context_lens_before: ptr_at(off_cb) as *const i32,
            seq_lens_after: ptr_at(off_sa) as *const i32,
            block_tables: ptr_at(off_bt) as *const i32,
            write_slot_mapping: ptr_at(off_ws) as *const i32,
            valid_token_mask: core::ptr::null(),
            valid_req_mask: core::ptr::null(),
            num_reqs: num_reqs as i32,
            total_tokens: total_tokens as i32,
            max_blocks_per_req: max_blocks_per_req as i32,
            max_q_len: max_q_len as i32,
            max_seq_len: max_seq_len as i32,
            mask_mode,
            sliding_window: 0,
            sm_scale: (self.cfg.head_dim as f32).powf(-0.5),
            reserved: 0,
        };
        let gdn_batch = Warp34GdnBatch {
            query_start_loc: ptr_at(off_qs) as *const i32,
            state_in_indices: ptr_at(off_si) as *const i32,
            state_out_indices: ptr_at(off_so) as *const i32,
            spec_state_indices: if spec_state_indices.is_empty() {
                core::ptr::null()
            } else {
                ptr_at(off_sp) as *const i32
            },
            checkpoint_dst_indices: if checkpoint_dst_indices.is_empty() {
                core::ptr::null()
            } else {
                ptr_at(off_cd) as *const i32
            },
            checkpoint_token_offsets: if checkpoint_token_offsets.is_empty() {
                core::ptr::null()
            } else {
                ptr_at(off_co) as *const i32
            },
            has_initial_state: has_init_ptr as *const u8,
            valid_req_mask: core::ptr::null(),
            num_reqs: num_reqs as i32,
            total_tokens: total_tokens as i32,
            max_verify_tokens: max_verify_tokens as i32,
            max_checkpoints_per_req: max_checkpoints_per_req as i32,
        };
        Ok((ptr_at(off_tok), ptr_at(off_pos), attn_batch, gdn_batch))
    }

    fn record_dump_f16(
        stream: &CudaStream,
        dev_ptr: u64,
        shape: Vec<usize>,
        name: &str,
        dump: &mut ForwardDump,
    ) -> Result<()> {
        let count: usize = shape.iter().copied().product();
        let mut host = vec![0u16; count];
        check_rc(
            // SAFETY: caller supplies a live region matching shape; host remains live through synchronization.
            unsafe {
                ffi::warp34_memcpy_d2h_async(
                    host.as_mut_ptr().cast(),
                    dev_ptr as *const c_void,
                    count * 2,
                    stream.handle,
                )
            },
            "record_dump_f16 d2h",
        )?;
        stream.synchronize()?;
        dump.tensors_f32.insert(
            name.to_string(),
            (shape, host.into_iter().map(f16_to_f32).collect()),
        );
        Ok(())
    }
}
