use std::time::Instant;
use warp34_kernels::ffi;

use crate::{
    cache::StateTx,
    cuda::{Result, check_rc},
    model::{EngineBatchSlice, Qwen3_5Engine, loader_err},
    parser::SamplerV1,
    radix::PlannedCheckpoint,
    speculative::RejectionSampler,
};

use super::{NativeProposer, Ranks};

/// Returns `Some(drafts)` of length `k_budget` when `history` (`>= 64` tokens) contains a
/// suffix match of length `min_ngram..=16` for `[..history_tail, anchor]` and none of the
/// looked-up tokens is a stop/EOS/soft-banned token.
pub(crate) fn try_lookup_scheduled_suffix_drafts(
    history: &[i32],
    anchor: i32,
    k_budget: usize,
    min_ngram: usize,
    generated_len: usize,
    sampler: &SamplerV1,
    eos_token_ids: &[i32],
) -> Option<Vec<i32>> {
    if k_budget == 0 || history.len() < 64 || sampler.constraint.is_some() {
        return None;
    }
    let tail_prev = history.len().min(15);
    let mut tail = Vec::with_capacity(tail_prev + 1);
    tail.extend_from_slice(&history[history.len() - tail_prev..]);
    tail.push(anchor);
    let drafts =
        crate::speculative::lookup_suffix_continuation(history, &tail, min_ngram, 16, k_budget)?;
    if drafts.len() != k_budget {
        return None;
    }
    let has_stop = drafts.iter().enumerate().any(|(idx, &id)| {
        let pos_before = generated_len + idx;
        if pos_before < sampler.params.min_tokens {
            sampler.is_token_soft_banned(id, eos_token_ids)
        } else {
            sampler.is_token_soft_banned(id, eos_token_ids)
                || sampler.params.is_stop_or_eos(id, eos_token_ids)
        }
    });
    (!has_stop).then_some(drafts)
}

impl NativeProposer {
    #[inline]
    pub(crate) fn can_restore_prefix(&self, prefix: &[i32], prompt_len: usize) -> bool {
        self.can_restore_for_prompt(prefix, prompt_len)
    }

    pub(crate) fn can_restore_batch_slot(
        &self,
        slot: usize,
        prefix: &[i32],
        prompt_len: usize,
    ) -> bool {
        self.can_restore_for_prompt_with_cap(prefix, prompt_len, self.batch_slot_capacity_for(slot))
    }

    /// Returns true if the proposer is in MTP batch mode and at least one batch slot both
    /// fits `prompt_len` and already holds a resident GPU KV match for `prefix` (exact tail
    /// or `64`-token checkpoint), so switching back to single-slot mode would unnecessarily
    /// discard warm multi-session GPU draft KV slots.
    pub(crate) fn has_warm_resident_mtp_slot_for(&self, prefix: &[i32], prompt_len: usize) -> bool {
        if !self.is_mtp_batch_mode() || !matches!(self.ranks, Ranks::Mtp(_)) || prefix.is_empty() {
            return false;
        }
        let n = prefix.len();
        let slot_count = self.batch_slot_count().min(self.mtp_batch_slots.len());
        (0..slot_count).any(|slot| {
            if !self.fits_mtp_batch_slot(slot, prompt_len) {
                return false;
            }
            let (res, ckpts) = if slot == self.mtp_batch_active_slot {
                (&self.resident_tokens, &self.resident_checkpoints)
            } else {
                (
                    &self.mtp_batch_slots[slot].resident_tokens,
                    &self.mtp_batch_slots[slot].resident_checkpoints,
                )
            };
            res.starts_with(prefix) && (n == res.len() || ckpts.has_checkpoint(n))
        })
    }

    pub(crate) fn restore_prefix(
        &mut self,
        engine: &mut Qwen3_5Engine,
        prefix: &[i32],
    ) -> Result<()> {
        self.restore(engine, prefix)
    }

    pub(crate) fn abort_scheduled(&mut self) {
        self.commit_current_memo();
        self.current = None;
        self.clear_round_log();
    }

    pub(crate) fn finish_scheduled(
        &mut self,
        engine: &mut Qwen3_5Engine,
        pending_ingest: &mut Vec<i32>,
    ) -> Result<()> {
        if !pending_ingest.is_empty() {
            let features = self.captured(engine)?;
            self.ingest(engine, pending_ingest, &features)?;
            pending_ingest.clear();
        }
        self.commit_current_memo();
        Ok(())
    }

    pub(crate) fn step_scheduled_prefill_chunk(
        &mut self,
        engine: &mut Qwen3_5Engine,
        radix: &mut crate::radix::MambaRadixCache,
        seq: &mut crate::scheduler::SeqEntry,
        sampler: &mut SamplerV1,
        use_gpu_sampler: bool,
        chunk: usize,
    ) -> Result<Option<(i32, Option<crate::parser::StepLogprobs>)>> {
        let start = seq.prefilled_tokens;
        let rem = seq.prompt_tokens.len() - start;
        let mamba_chunk = seq.radix_state.mamba_chunk_size.max(1);
        let mut max_take = rem.min(chunk.max(1).min(self.prefill_max_rows()));
        if let Some(branch_end) = seq.mamba_branching_seqlen {
            let aligned_branch = (branch_end / mamba_chunk) * mamba_chunk;
            if aligned_branch > start && aligned_branch < seq.prompt_tokens.len() {
                max_take = max_take.min(aligned_branch - start);
            }
        }
        let take = if start + max_take < seq.prompt_tokens.len() {
            let next_aligned = ((start + max_take) / mamba_chunk) * mamba_chunk;
            if next_aligned > start {
                next_aligned - start
            } else {
                max_take
            }
        } else {
            max_take
        };
        let end = start + take;
        let tokens = &seq.prompt_tokens[start..end];
        let radix_tokens = &seq.radix_key_tokens[start..end];
        let planned = seq.radix_state.plan_checkpoints(tokens.len());
        let pairs: Vec<_> = planned
            .iter()
            .map(|p| (p.trigger_offset_1based, p.dst_slot))
            .collect();
        engine.materialize_pending_checkpoint(&mut seq.radix_state)?;
        engine.set_active_lora_id(seq.lora_id);
        engine.clear_slice_lora_ids();
        let is_last_chunk = end == seq.prompt_tokens.len();
        let emit_last = is_last_chunk && seq.max_new_tokens > 0;
        let out = engine.step_batch_slices_for_sampler_filtered(
            &[EngineBatchSlice {
                tokens,
                ctx_len_before: start,
                block_table: &seq.radix_state.kv_pages,
                state_in_slot: seq.radix_state.current_state_in_slot(),
                state_out_slot: seq.radix_state.active_state_slot,
                has_initial_state: seq.radix_state.has_initial_state,
                spec_slots: &[],
                checkpoints: &pairs,
                emit_all_query_tokens: false,
            }],
            None,
            Some(&[emit_last]),
            use_gpu_sampler && emit_last,
        )?;
        let mut anchor = if emit_last && !use_gpu_sampler {
            out[0][0]
        } else {
            0
        };
        let features = self.captured_for_rows(engine, take)?;
        self.ingest_for_prompt_len(engine, radix_tokens, &features, seq.prompt_tokens.len())?;
        seq.radix_state.commit_tokens(radix_tokens, &planned);
        seq.prefilled_tokens = end;

        if end < seq.prompt_tokens.len() {
            if seq.prefix_bidir_len.is_none() && seq.radix_state.has_donatable_checkpoint() {
                if engine.has_checkpoint_pool() {
                    engine.donate_req_checkpoint(radix, &mut seq.radix_state, false)?;
                    if engine.dp_prefix_pool.is_some()
                        && let Some((num_tokens, _, _)) =
                            radix.node_kv_pages_and_mamba(seq.radix_state.last_locked_node)
                        && num_tokens.is_multiple_of(2048)
                        && num_tokens <= 8192
                        && num_tokens <= seq.radix_key_tokens.len()
                    {
                        engine.try_publish_radix_node_to_shared_pool_with_features(
                            radix,
                            seq.radix_state.last_locked_node,
                            seq.lora_id,
                            &seq.radix_key_tokens,
                            true,
                            || {
                                self.export_shared_memo_features(
                                    &seq.radix_key_tokens[..num_tokens],
                                )
                            },
                        );
                    }
                } else {
                    let can_recycle =
                        radix.can_recycle_locked_mamba(seq.radix_state.last_locked_node);
                    let rep = engine
                        .alloc_state_slot_preserving_leaves(radix)
                        .or_else(|| {
                            (start < 2048 && !can_recycle)
                                .then(|| engine.alloc_state_slot_from(radix))
                                .flatten()
                        });
                    if rep.is_some() || can_recycle {
                        let don = seq
                            .radix_state
                            .donate_committed_checkpoint(radix, rep, false);
                        engine.free_kv_pages(&don.freed_kv_pages);
                        engine.free_state_slots(&don.freed_mamba_slots);
                        if engine.dp_prefix_pool.is_some()
                            && let Some((num_tokens, _, _)) =
                                radix.node_kv_pages_and_mamba(seq.radix_state.last_locked_node)
                            && num_tokens.is_multiple_of(2048)
                            && num_tokens <= 8192
                            && num_tokens <= seq.radix_key_tokens.len()
                        {
                            engine.try_publish_radix_node_to_shared_pool_with_features(
                                radix,
                                seq.radix_state.last_locked_node,
                                seq.lora_id,
                                &seq.radix_key_tokens,
                                true,
                                || {
                                    self.export_shared_memo_features(
                                        &seq.radix_key_tokens[..num_tokens],
                                    )
                                },
                            );
                        }
                    }
                }
            }
            return Ok(None);
        }

        if seq.max_new_tokens == 0 {
            seq.finished = true;
            return Ok(None);
        }
        let lp = if use_gpu_sampler {
            let (tok, lp) = engine.sample_single_gpu_step(sampler)?;
            anchor = tok;
            lp
        } else {
            sampler.commit_token(anchor);
            None
        };
        seq.generated_tokens.push(anchor);
        if seq.generated_tokens.len() >= seq.max_new_tokens
            || seq.should_stop_on_token(anchor)
            || sampler
                .constraint
                .as_ref()
                .is_some_and(|c| c.is_terminal_eos())
        {
            seq.finished = true;
        }
        if !seq.finished
            && seq.prefix_bidir_len.is_none()
            && seq.radix_state.has_donatable_checkpoint()
        {
            if engine.has_checkpoint_pool() {
                engine.donate_req_checkpoint(radix, &mut seq.radix_state, false)?;
                if engine.dp_prefix_pool.is_some()
                    && let Some((num_tokens, _, _)) =
                        radix.node_kv_pages_and_mamba(seq.radix_state.last_locked_node)
                    && num_tokens <= seq.radix_key_tokens.len()
                {
                    engine.try_publish_radix_node_to_shared_pool_with_features(
                        radix,
                        seq.radix_state.last_locked_node,
                        seq.lora_id,
                        &seq.radix_key_tokens,
                        true,
                        || self.export_shared_memo_features(&seq.radix_key_tokens[..num_tokens]),
                    );
                }
            } else {
                let can_recycle = radix.can_recycle_locked_mamba(seq.radix_state.last_locked_node);
                let rep = engine
                    .alloc_state_slot_preserving_leaves(radix)
                    .or_else(|| {
                        (!can_recycle)
                            .then(|| engine.alloc_state_slot_from(radix))
                            .flatten()
                    });
                if rep.is_some() || can_recycle {
                    let don = seq
                        .radix_state
                        .donate_committed_checkpoint(radix, rep, false);
                    engine.free_kv_pages(&don.freed_kv_pages);
                    engine.free_state_slots(&don.freed_mamba_slots);
                    if engine.dp_prefix_pool.is_some()
                        && let Some((num_tokens, _, _)) =
                            radix.node_kv_pages_and_mamba(seq.radix_state.last_locked_node)
                        && num_tokens <= seq.radix_key_tokens.len()
                    {
                        engine.try_publish_radix_node_to_shared_pool_with_features(
                            radix,
                            seq.radix_state.last_locked_node,
                            seq.lora_id,
                            &seq.radix_key_tokens,
                            true,
                            || {
                                self.export_shared_memo_features(
                                    &seq.radix_key_tokens[..num_tokens],
                                )
                            },
                        );
                    }
                }
            }
        }
        Ok(Some((anchor, lp)))
    }

    pub(crate) fn step_scheduled_verify_round(
        &mut self,
        engine: &mut Qwen3_5Engine,
        radix: &mut crate::radix::MambaRadixCache,
        seq: &mut crate::scheduler::SeqEntry,
        pending_ingest: &mut Vec<i32>,
        sampler: &mut SamplerV1,
        use_gpu_sampler: bool,
    ) -> Result<(Vec<i32>, Vec<crate::parser::StepLogprobs>)> {
        let anchor = *seq
            .generated_tokens
            .last()
            .ok_or_else(|| loader_err("missing anchor in step_scheduled_verify_round"))?;
        engine.materialize_pending_checkpoint(&mut seq.radix_state)?;
        engine.set_active_lora_id(seq.lora_id);
        engine.clear_slice_lora_ids();
        let mut tx = StateTx::new(seq.radix_state.active_state_slot);
        tx.commit_prefill(seq.radix_state.token_ids.len());

        let k_budget = self
            .k
            .min(
                seq.max_new_tokens
                    .saturating_sub(seq.generated_tokens.len() + 1),
            )
            .min(engine.available_spec_verify_rows());
        let lookup_min_ngram =
            if engine.cfg.uses_tiered_moe() && matches!(self.ranks, Ranks::DFlash(_)) {
                Some(5)
            } else {
                None
            };
        let lookup_drafts = lookup_min_ngram.and_then(|min_ngram| {
            try_lookup_scheduled_suffix_drafts(
                &seq.radix_state.token_ids,
                anchor,
                k_budget,
                min_ngram,
                seq.generated_tokens.len(),
                sampler,
                &engine.cfg.eos_token_ids,
            )
        });
        let used_lookup = lookup_drafts.is_some();
        let k_draft = self.adaptive.draft_budget_for_batch(1, k_budget);
        let draft_start = Instant::now();
        let mut drafts = if let Some(out) = lookup_drafts {
            if !pending_ingest.is_empty() {
                let features = self.captured(engine)?;
                self.ingest(engine, pending_ingest, &features)?;
                pending_ingest.clear();
            }
            out
        } else if k_draft == 0 {
            if !pending_ingest.is_empty() {
                let features = self.captured(engine)?;
                self.ingest(engine, pending_ingest, &features)?;
                pending_ingest.clear();
            }
            Vec::new()
        } else if pending_ingest.is_empty() {
            self.propose(engine, anchor, k_draft)?
        } else {
            let features = self.captured(engine)?;
            let out =
                self.ingest_and_propose(engine, pending_ingest, &features, anchor, k_draft)?;
            pending_ingest.clear();
            out
        };
        let draft_ms = if !used_lookup && k_draft > 0 {
            draft_start.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        let drafted_count = if used_lookup { 0 } else { drafts.len() };
        let mut round_confs = if used_lookup {
            Vec::new()
        } else {
            self.adaptive_prune_single(&mut drafts)
        };
        if let Some(eos) = drafts.iter().enumerate().position(|(idx, id)| {
            let pos_before = seq.generated_tokens.len() + idx;
            if pos_before < sampler.params.min_tokens {
                sampler.is_token_soft_banned(*id, &engine.cfg.eos_token_ids)
            } else {
                sampler
                    .params
                    .is_stop_or_eos(*id, &engine.cfg.eos_token_ids)
            }
        }) {
            drafts.truncate(eos);
        }
        let mut prepared_sampler = if use_gpu_sampler {
            Some(crate::model::PreparedSpecSamplerRows::prepare_drafts(
                engine.cfg.vocab_size,
                &engine.cfg.eos_token_ids,
                sampler,
                &mut drafts,
            )?)
        } else {
            None
        };
        let mut extras = Vec::with_capacity(drafts.len());
        for _ in 0..drafts.len() {
            let Some(s) = engine.alloc_state_slot_preserving_leaves(radix) else {
                break;
            };
            extras.push(s);
        }
        drafts.truncate(extras.len());
        if let Some(prep) = &mut prepared_sampler {
            prep.truncate_drafts(drafts.len());
        }
        let k = drafts.len();
        round_confs.truncate(k);
        let mut verify = vec![anchor];
        verify.extend_from_slice(&drafts);
        let schedule = if k > 0 {
            tx.begin_spec_verify(extras);
            tx.verify_slot_schedule()
        } else {
            vec![tx.committed_slot]
        };
        let before = seq.radix_state.token_ids.len();
        let planned: Vec<PlannedCheckpoint> = seq.radix_state.plan_checkpoints(verify.len());
        let pairs: Vec<_> = planned
            .iter()
            .map(|p| (p.trigger_offset_1based, p.dst_slot))
            .collect();
        let verify_start = Instant::now();
        let step_res = engine.step_batch_slices_for_sampler(
            &[EngineBatchSlice {
                tokens: &verify,
                ctx_len_before: before,
                block_table: &seq.radix_state.kv_pages,
                state_in_slot: tx.committed_slot,
                state_out_slot: *schedule.last().unwrap(),
                has_initial_state: seq.radix_state.has_initial_state,
                spec_slots: &schedule,
                checkpoints: &pairs,
                emit_all_query_tokens: true,
            }],
            None,
            use_gpu_sampler,
        );
        let verify_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
        let out = match step_res {
            Ok(v) => v,
            Err(e) => {
                if !tx.spec_slots.is_empty() {
                    let freed = tx.resolve_spec_verify(1);
                    engine.free_state_slots(&freed);
                }
                seq.radix_state.active_state_slot = tx.committed_slot;
                return Err(e);
            }
        };
        let (decision, round_lps) = if let Some(prepared) = prepared_sampler {
            match engine.verify_speculative_gpu_prepared(prepared, sampler, &drafts) {
                Ok(v) => v,
                Err(e) => {
                    if !tx.spec_slots.is_empty() {
                        let freed = tx.resolve_spec_verify(1);
                        engine.free_state_slots(&freed);
                    }
                    seq.radix_state.active_state_slot = tx.committed_slot;
                    return Err(e);
                }
            }
        } else {
            let Ok(decision) = RejectionSampler::greedy(&drafts, &out[0]) else {
                if !tx.spec_slots.is_empty() {
                    engine.free_state_slots(&tx.resolve_spec_verify(1));
                }
                seq.radix_state.active_state_slot = tx.committed_slot;
                return Err(loader_err("greedy rejection geometry"));
            };
            (decision, Vec::new())
        };
        let processed = decision.processed_rows();
        if k > 0 {
            let Ok(freed) = decision.commit(&mut tx, sampler, 0) else {
                if !tx.spec_slots.is_empty() {
                    engine.free_state_slots(&tx.resolve_spec_verify(1));
                }
                seq.radix_state.active_state_slot = tx.committed_slot;
                return Err(loader_err("speculative sampler commit"));
            };
            engine.free_state_slots(&freed);
        } else {
            tx.kv_seq_len_before += 1;
            sampler
                .try_commit_token(decision.emitted_tokens()[0])
                .map_err(|_| loader_err("sampler/grammar commit failed"))?;
        }
        seq.radix_state.active_state_slot = tx.committed_slot;
        seq.radix_state
            .commit_tokens(&verify[..processed], &planned);
        pending_ingest.extend_from_slice(&verify[..processed]);
        let accepted = decision.accepted_drafts();
        self.last_accepted.push(accepted);
        self.last_verified_drafts.push(k);
        self.last_verify_ms.push(verify_ms);
        if !used_lookup {
            self.adaptive_observe_single(
                drafted_count,
                verify.len(),
                draft_ms,
                verify_ms,
                accepted,
                &round_confs,
            );
        }

        let emitted = decision.emitted_tokens().to_vec();
        let mut pushed = 0usize;
        for &tok in &emitted {
            seq.generated_tokens.push(tok);
            pushed += 1;
            if seq.generated_tokens.len() >= seq.max_new_tokens || seq.should_stop_on_token(tok) {
                seq.finished = true;
                break;
            }
        }
        if sampler
            .constraint
            .as_ref()
            .is_some_and(|c| c.is_terminal_eos())
        {
            seq.finished = true;
        }
        let lp_len = round_lps.len().min(pushed);
        self.last_verified_draft_tokens = k;
        Ok((emitted[..pushed].to_vec(), round_lps[..lp_len].to_vec()))
    }

    pub(crate) fn is_mtp(&self) -> bool {
        matches!(self.ranks, Ranks::Mtp(_))
    }

    pub(crate) fn is_mtp_batch_mode(&self) -> bool {
        match &self.ranks {
            Ranks::Mtp(rs) => rs.first().is_some_and(|r| r.is_batch_mode()),
            Ranks::DFlash(rs) => rs.first().is_some_and(|r| r.is_batch_mode()),
        }
    }

    pub(crate) fn batch_slot_count(&self) -> usize {
        match &self.ranks {
            Ranks::Mtp(rs) => rs.first().map_or(0, |r| r.batch_slot_count()),
            Ranks::DFlash(rs) => rs.first().map_or(0, |r| r.batch_slot_count()),
        }
    }

    /// Stable, page-budget-derived maximum slot count (not the transiently
    /// shrunk `active_batch_slots`). Used by the promotion offered-load gate so a
    /// prior page-pressure shrink cannot latch promotion off permanently.
    pub(crate) fn max_batch_slot_count(&self) -> usize {
        match &self.ranks {
            Ranks::Mtp(rs) => rs.first().map_or(0, |r| r.max_batch_slot_count()),
            Ranks::DFlash(rs) => rs.first().map_or(0, |r| r.max_batch_slot_count()),
        }
    }

    pub(crate) fn batch_slot_capacity_for(&self, slot: usize) -> usize {
        match &self.ranks {
            Ranks::Mtp(rs) => rs.first().map_or(0, |r| r.slot_capacity(slot)),
            Ranks::DFlash(rs) => rs.first().map_or(0, |r| r.slot_capacity(slot)),
        }
    }

    pub(crate) fn fits_mtp_batch_slot(&self, slot: usize, current_len: usize) -> bool {
        let slot_cap = self.batch_slot_capacity_for(slot);
        slot_cap >= 32 && current_len.saturating_add(self.k + 2) <= slot_cap
    }

    pub(crate) fn fits_free_mtp_batch_slot<T>(
        &self,
        active: &[Option<T>],
        current_len: usize,
    ) -> bool {
        if let Ranks::DFlash(rs) = &self.ranks
            && rs.first().is_some_and(|r| r.is_ring_kv())
        {
            return self.fits_mtp_batch_slot_capacity(current_len);
        }
        let slot_count = self
            .batch_slot_count()
            .min(self.mtp_batch_slots.len())
            .min(active.len());
        (0..slot_count)
            .any(|slot| active[slot].is_none() && self.fits_mtp_batch_slot(slot, current_len))
    }

    pub(crate) fn can_restore_for_prompt_in_current_mode(
        &self,
        prefix_tokens: &[i32],
        prompt_len: usize,
    ) -> bool {
        let cap = if self.is_mtp_batch_mode() {
            self.max_batch_slot_capacity()
        } else {
            self.capacity
        };
        self.can_restore_for_prompt_with_cap(prefix_tokens, prompt_len, cap)
    }

    pub(crate) fn max_batch_slot_capacity(&self) -> usize {
        match &self.ranks {
            Ranks::Mtp(rs) => rs
                .first()
                .map_or(0, |r| r.max_slot_page_count().saturating_mul(16)),
            Ranks::DFlash(rs) => rs.first().map_or(0, |r| r.max_batch_slot_capacity()),
        }
    }

    pub(crate) fn fits_mtp_batch_slot_capacity(&self, current_len: usize) -> bool {
        let max_slot_cap = self.max_batch_slot_capacity();
        if max_slot_cap < 32 {
            return false;
        }
        current_len.saturating_add(self.k + 2) <= max_slot_cap
    }

    pub(crate) fn set_mtp_batch_mode(&mut self, enable: bool) -> Result<()> {
        if self.is_mtp_batch_mode() == enable {
            return Ok(());
        }
        self.commit_current_memo();
        for slot in &mut self.mtp_batch_slots {
            if let Some(memo) = slot.current.take() {
                super::push_mtp_memo_with_budget(&mut self.memos, memo, self.memo_budget);
            }
        }
        // If exiting batch mode while a non-zero slot was active, swap slot 0's tail back in.
        if !enable
            && matches!(self.ranks, Ranks::Mtp(_))
            && !self.mtp_batch_slots.is_empty()
            && self.mtp_batch_active_slot != 0
        {
            let prev = self.mtp_batch_active_slot;
            std::mem::swap(&mut self.tail, &mut self.mtp_batch_slots[prev].tail);
            std::mem::swap(&mut self.tail, &mut self.mtp_batch_slots[0].tail);
        }
        let slot_cap = match &mut self.ranks {
            Ranks::Mtp(rs) => {
                for r in rs.iter_mut() {
                    r.set_batch_mode(enable)?;
                }
                rs[0].batch_slot_capacity()
            }
            Ranks::DFlash(rs) => {
                for r in rs.iter_mut() {
                    r.set_batch_mode(enable)?;
                }
                rs[0].batch_slot_capacity()
            }
        };
        for slot in &mut self.mtp_batch_slots {
            slot.resident_tokens.clear();
            slot.resident_checkpoints.clear();
            slot.resident_valid_from = 0;
            slot.resident_sliding_valid_from = 0;
            slot.processed = 0;
            slot.current = None;
            slot.last_used_tick = 0;
        }
        self.resident_tokens.clear();
        self.resident_checkpoints.clear();
        self.resident_valid_from = 0;
        self.resident_sliding_valid_from = 0;
        self.processed = 0;
        self.current = None;
        self.mtp_batch_active_slot = 0;
        self.active_slot_last_used_tick = 0;
        self.capacity = if enable {
            slot_cap
        } else {
            self.total_capacity
        };
        Ok(())
    }

    /// Promotes an already-active single-slot proposer sequence (`batch_mode == false`) into
    /// batch slot 0 without discarding its resident draft KV pages, `tail`, `current` memo,
    /// or `pending_ingest` target hidden rows.
    pub(crate) fn promote_single_to_mtp_batch_slot0(
        &mut self,
        engine: &Qwen3_5Engine,
        pending_ingest_rows: usize,
    ) -> Result<()> {
        if self.mtp_batch_slots.is_empty() || pending_ingest_rows > self.k + 1 {
            return Err(loader_err(
                "invalid single-to-batch proposer promotion state",
            ));
        }
        let slot_cap = match &mut self.ranks {
            Ranks::Mtp(rs) => {
                for r in rs.iter_mut() {
                    r.promote_single_to_batch_slot0()?;
                }
                rs[0].batch_slot_capacity()
            }
            Ranks::DFlash(rs) => {
                for r in rs.iter_mut() {
                    r.promote_single_to_batch_slot0()?;
                }
                rs[0].batch_slot_capacity()
            }
        };
        for (idx, slot) in self.mtp_batch_slots.iter_mut().enumerate() {
            if idx != 0 {
                slot.resident_tokens.clear();
                slot.resident_checkpoints.clear();
                slot.resident_valid_from = 0;
                slot.resident_sliding_valid_from = 0;
                slot.processed = 0;
                slot.current = None;
                slot.last_used_tick = 0;
            }
        }
        self.batch_slot_tick_counter += 1;
        self.active_slot_last_used_tick = self.batch_slot_tick_counter;
        if pending_ingest_rows > 0 {
            let h_bytes = self.tap_row_bytes;
            let src_ptrs = self.captured(engine)?;
            for (rank_idx, t) in engine.ranks.iter().enumerate() {
                let src = src_ptrs[rank_idx];
                let dst = self.mtp_batch_slots[0].captured_verify_hidden[rank_idx].addr();
                t.device.make_current()?;
                check_rc(
                    // SAFETY: `src` holds at least `pending_ingest_rows` rows from slot 0's
                    // last verify round, and `captured_verify_hidden` holds `(k+1)` rows on `t.stream`.
                    unsafe {
                        ffi::warp34_memcpy_d2d_async(
                            dst as *mut _,
                            src as *const _,
                            pending_ingest_rows * h_bytes,
                            t.stream.handle,
                        )
                    },
                    "promote single proposer slot 0 hidden copy",
                )?;
            }
        }
        self.mtp_batch_active_slot = 0;
        self.capacity = slot_cap;
        Ok(())
    }

    pub(crate) fn select_mtp_batch_slot(&mut self, slot: usize) -> Result<()> {
        let slot_count = self.batch_slot_count();
        if !self.is_mtp_batch_mode() || slot >= slot_count || slot >= self.mtp_batch_slots.len() {
            return Err(loader_err("invalid proposer batch slot selection"));
        }
        let is_mtp = matches!(self.ranks, Ranks::Mtp(_));
        match &mut self.ranks {
            Ranks::Mtp(rs) => {
                for r in rs.iter_mut() {
                    r.select_batch_slot(slot)?;
                }
            }
            Ranks::DFlash(rs) => {
                for r in rs.iter_mut() {
                    r.select_batch_slot(slot)?;
                }
            }
        }
        if slot == self.mtp_batch_active_slot {
            self.capacity = self.batch_slot_capacity_for(slot);
            return Ok(());
        }
        let prev = self.mtp_batch_active_slot;
        if is_mtp {
            std::mem::swap(&mut self.tail, &mut self.mtp_batch_slots[prev].tail);
        }
        std::mem::swap(
            &mut self.resident_tokens,
            &mut self.mtp_batch_slots[prev].resident_tokens,
        );
        std::mem::swap(
            &mut self.resident_checkpoints,
            &mut self.mtp_batch_slots[prev].resident_checkpoints,
        );
        std::mem::swap(
            &mut self.resident_valid_from,
            &mut self.mtp_batch_slots[prev].resident_valid_from,
        );
        std::mem::swap(
            &mut self.resident_sliding_valid_from,
            &mut self.mtp_batch_slots[prev].resident_sliding_valid_from,
        );
        std::mem::swap(&mut self.current, &mut self.mtp_batch_slots[prev].current);
        self.mtp_batch_slots[prev].processed = self.processed;
        self.mtp_batch_slots[prev].last_used_tick = self.active_slot_last_used_tick;

        self.mtp_batch_active_slot = slot;
        if is_mtp {
            std::mem::swap(&mut self.tail, &mut self.mtp_batch_slots[slot].tail);
        }
        std::mem::swap(
            &mut self.resident_tokens,
            &mut self.mtp_batch_slots[slot].resident_tokens,
        );
        std::mem::swap(
            &mut self.resident_checkpoints,
            &mut self.mtp_batch_slots[slot].resident_checkpoints,
        );
        std::mem::swap(
            &mut self.resident_valid_from,
            &mut self.mtp_batch_slots[slot].resident_valid_from,
        );
        std::mem::swap(
            &mut self.resident_sliding_valid_from,
            &mut self.mtp_batch_slots[slot].resident_sliding_valid_from,
        );
        std::mem::swap(&mut self.current, &mut self.mtp_batch_slots[slot].current);
        self.processed = self.mtp_batch_slots[slot].processed;
        self.batch_slot_tick_counter += 1;
        self.active_slot_last_used_tick = self.batch_slot_tick_counter;
        self.capacity = self.batch_slot_capacity_for(slot);
        Ok(())
    }

    fn batch_slot_resident_tokens(&self, slot: usize) -> &[i32] {
        if slot == self.mtp_batch_active_slot {
            &self.resident_tokens
        } else {
            &self.mtp_batch_slots[slot].resident_tokens
        }
    }

    fn batch_slot_last_used_tick(&self, slot: usize) -> u64 {
        if slot == self.mtp_batch_active_slot {
            self.active_slot_last_used_tick
        } else {
            self.mtp_batch_slots[slot].last_used_tick
        }
    }

    /// Selects a free batch slot (`active[slot].is_none()`), ranking candidates in 3 tiers:
    /// - Tier 2: true continuation of this slot's resident session (`lcp >= 16` and `res.len() - lcp <= 256`)
    /// - Tier 1: unused empty slot (`res.is_empty()`) so new sessions never overwrite another
    ///   session's warm conversation slot just because they share a system prompt
    /// - Tier 0: LRU fallback when all slots hold prior sessions (`u64::MAX - last_used_tick`).
    pub(crate) fn pick_free_mtp_batch_slot<T>(
        &self,
        active: &[Option<T>],
        prompt: &[i32],
    ) -> Option<usize> {
        let slot_count = self
            .batch_slot_count()
            .min(self.mtp_batch_slots.len())
            .min(active.len());
        let mut best: Option<(usize, (u8, usize, u64))> = None;
        for (slot, entry) in active.iter().enumerate().take(slot_count) {
            if entry.is_some() || !self.fits_mtp_batch_slot(slot, prompt.len()) {
                continue;
            }
            let res = self.batch_slot_resident_tokens(slot);
            let tick = self.batch_slot_last_used_tick(slot);
            let rank = rank_batch_slot_candidate(res, prompt, tick);
            if best.is_none_or(|(_, best_rank)| rank > best_rank) {
                best = Some((slot, rank));
            }
        }
        best.map(|(slot, _)| slot)
    }

    pub(crate) fn restore_mtp_batch_slot(
        &mut self,
        engine: &mut Qwen3_5Engine,
        slot: usize,
        prefix: &[i32],
    ) -> Result<()> {
        self.select_mtp_batch_slot(slot)?;
        self.restore(engine, prefix)
    }

    /// Flushes any trailing target-verified tokens from `captured_verify_hidden[slot]` into
    /// the slot's draft KV cache + `PrefixMemo`, commits the memo for future multi-turn reuse,
    /// and leaves the slot's GPU draft KV cache warm for `pick_free_mtp_batch_slot`.
    pub(crate) fn finish_mtp_batch_slot(
        &mut self,
        engine: &mut Qwen3_5Engine,
        slot: usize,
        pending_ingest: &mut Vec<i32>,
    ) -> Result<()> {
        self.select_mtp_batch_slot(slot)?;
        if !pending_ingest.is_empty() {
            let ptrs: Vec<u64> = self.mtp_batch_slots[slot]
                .captured_verify_hidden
                .iter()
                .map(|b| b.addr())
                .collect();
            self.ingest(engine, pending_ingest, &ptrs)?;
            pending_ingest.clear();
        }
        self.commit_current_memo();
        Ok(())
    }

    pub(crate) fn reset_mtp_batch_slot(&mut self, slot: usize) -> Result<()> {
        self.select_mtp_batch_slot(slot)?;
        self.commit_current_memo();
        match &mut self.ranks {
            Ranks::Mtp(rs) => {
                for r in rs.iter_mut() {
                    r.truncate(0)?;
                }
            }
            Ranks::DFlash(rs) => {
                for r in rs.iter_mut() {
                    r.truncate(0)?;
                }
            }
        }
        self.resident_tokens.clear();
        self.resident_checkpoints.clear();
        self.resident_valid_from = 0;
        self.resident_sliding_valid_from = 0;
        self.processed = 0;
        self.current = None;
        Ok(())
    }

    fn move_host_batch_slot_metadata<T>(
        &mut self,
        active: &mut [Option<T>],
        src: usize,
        dst: usize,
    ) {
        if src == dst {
            return;
        }
        if dst == 0 {
            self.commit_current_memo();
            std::mem::swap(&mut self.tail, &mut self.mtp_batch_slots[src].tail);
            std::mem::swap(
                &mut self.resident_tokens,
                &mut self.mtp_batch_slots[src].resident_tokens,
            );
            std::mem::swap(
                &mut self.resident_checkpoints,
                &mut self.mtp_batch_slots[src].resident_checkpoints,
            );
            std::mem::swap(
                &mut self.resident_valid_from,
                &mut self.mtp_batch_slots[src].resident_valid_from,
            );
            std::mem::swap(
                &mut self.resident_sliding_valid_from,
                &mut self.mtp_batch_slots[src].resident_sliding_valid_from,
            );
            std::mem::swap(&mut self.current, &mut self.mtp_batch_slots[src].current);
            self.processed = self.mtp_batch_slots[src].processed;
            self.active_slot_last_used_tick = self.mtp_batch_slots[src].last_used_tick;
            let (left, right) = self.mtp_batch_slots.split_at_mut(src);
            std::mem::swap(
                &mut left[0].captured_verify_hidden,
                &mut right[0].captured_verify_hidden,
            );
            self.mtp_batch_slots[src].resident_tokens.clear();
            self.mtp_batch_slots[src].resident_checkpoints.clear();
            self.mtp_batch_slots[src].resident_valid_from = 0;
            self.mtp_batch_slots[src].resident_sliding_valid_from = 0;
            self.mtp_batch_slots[src].processed = 0;
            self.mtp_batch_slots[src].current = None;
            self.mtp_batch_slots[src].last_used_tick = 0;
        } else if src == 0 {
            if let Some(memo) = self.mtp_batch_slots[dst].current.take() {
                super::push_mtp_memo_with_budget(&mut self.memos, memo, self.memo_budget);
            }
            std::mem::swap(&mut self.tail, &mut self.mtp_batch_slots[dst].tail);
            std::mem::swap(
                &mut self.resident_tokens,
                &mut self.mtp_batch_slots[dst].resident_tokens,
            );
            std::mem::swap(
                &mut self.resident_checkpoints,
                &mut self.mtp_batch_slots[dst].resident_checkpoints,
            );
            std::mem::swap(
                &mut self.resident_valid_from,
                &mut self.mtp_batch_slots[dst].resident_valid_from,
            );
            std::mem::swap(
                &mut self.resident_sliding_valid_from,
                &mut self.mtp_batch_slots[dst].resident_sliding_valid_from,
            );
            std::mem::swap(&mut self.current, &mut self.mtp_batch_slots[dst].current);
            self.mtp_batch_slots[dst].processed = self.processed;
            self.mtp_batch_slots[dst].last_used_tick = self.active_slot_last_used_tick;
            let (left, right) = self.mtp_batch_slots.split_at_mut(dst);
            std::mem::swap(
                &mut left[0].captured_verify_hidden,
                &mut right[0].captured_verify_hidden,
            );
            self.resident_tokens.clear();
            self.resident_checkpoints.clear();
            self.resident_valid_from = 0;
            self.resident_sliding_valid_from = 0;
            self.processed = 0;
            self.current = None;
            self.active_slot_last_used_tick = 0;
        } else {
            if let Some(memo) = self.mtp_batch_slots[dst].current.take() {
                super::push_mtp_memo_with_budget(&mut self.memos, memo, self.memo_budget);
            }
            self.mtp_batch_slots.swap(src, dst);
            self.mtp_batch_slots[src].resident_tokens.clear();
            self.mtp_batch_slots[src].resident_checkpoints.clear();
            self.mtp_batch_slots[src].resident_valid_from = 0;
            self.mtp_batch_slots[src].resident_sliding_valid_from = 0;
            self.mtp_batch_slots[src].processed = 0;
            self.mtp_batch_slots[src].current = None;
            self.mtp_batch_slots[src].last_used_tick = 0;
        }
        if src < active.len() && dst < active.len() {
            active[dst] = active[src].take();
        }
    }

    fn clear_host_batch_slot_metadata(&mut self, slot: usize) {
        if slot == 0 {
            self.commit_current_memo();
            self.resident_tokens.clear();
            self.resident_checkpoints.clear();
            self.resident_valid_from = 0;
            self.resident_sliding_valid_from = 0;
            self.processed = 0;
            self.active_slot_last_used_tick = 0;
        } else if let Some(s) = self.mtp_batch_slots.get_mut(slot) {
            if let Some(memo) = s.current.take() {
                super::push_mtp_memo_with_budget(&mut self.memos, memo, self.memo_budget);
            }
            s.resident_tokens.clear();
            s.resident_checkpoints.clear();
            s.resident_valid_from = 0;
            s.resident_sliding_valid_from = 0;
            s.processed = 0;
            s.last_used_tick = 0;
        }
    }

    fn build_mtp_batch_slot_page_plan(
        &self,
        total_pages: usize,
        target_slots: usize,
        sim_occupied: &[bool; crate::mtp::MAX_MTP_BATCH_SLOTS],
        hard_pages: &[usize; crate::mtp::MAX_MTP_BATCH_SLOTS],
        slot_headroom: usize,
        min_slot_pages: usize,
    ) -> Vec<usize> {
        let uniform_pages = total_pages / target_slots;
        if hard_pages[..target_slots]
            .iter()
            .all(|&p| p <= uniform_pages)
        {
            return vec![uniform_pages; target_slots];
        }
        let mut pages = hard_pages[..target_slots].to_vec();
        let hard_sum: usize = pages.iter().sum();
        let mut rem = total_pages.saturating_sub(hard_sum);
        let quantum = (total_pages / (target_slots * 8)).max(1);
        for (&occ, p) in sim_occupied.iter().zip(pages.iter_mut()).take(target_slots) {
            if occ && rem > 0 {
                let target_q = (*p + quantum / 2).div_ceil(quantum) * quantum;
                let add = target_q.saturating_sub(*p).min(rem);
                *p += add;
                rem -= add;
            }
        }
        let mut warm_idle: Vec<usize> = (0..target_slots)
            .filter(|&s| !sim_occupied[s] && !self.batch_slot_resident_tokens(s).is_empty())
            .collect();
        warm_idle.sort_by_key(|&s| std::cmp::Reverse(self.batch_slot_last_used_tick(s)));
        for s in warm_idle {
            if rem == 0 {
                break;
            }
            let warm_need = self
                .batch_slot_resident_tokens(s)
                .len()
                .saturating_add(slot_headroom)
                .div_ceil(16)
                .max(min_slot_pages);
            let add = warm_need.saturating_sub(pages[s]).min(rem);
            pages[s] += add;
            rem -= add;
        }
        let occ_count = sim_occupied
            .iter()
            .take(target_slots)
            .filter(|&&o| o)
            .count();
        if occ_count > 0 && rem > 0 {
            let per_occ = rem / occ_count;
            let mut extra = rem % occ_count;
            for (&occ, p) in sim_occupied.iter().zip(pages.iter_mut()).take(target_slots) {
                if occ {
                    *p += per_occ + usize::from(extra > 0);
                    extra = extra.saturating_sub(1);
                }
            }
        } else if rem > 0 {
            let per_slot = rem / target_slots;
            let mut extra = rem % target_slots;
            for p in &mut pages {
                *p += per_slot + usize::from(extra > 0);
                extra = extra.saturating_sub(1);
            }
        }
        pages
    }

    fn build_compaction_slot_sources<T>(
        &self,
        active: &[Option<T>],
        cur_slots: usize,
        target_slots: usize,
    ) -> Option<Vec<Option<usize>>> {
        let needs_compaction = self.is_mtp_batch_mode()
            && target_slots < cur_slots
            && active
                .iter()
                .enumerate()
                .skip(target_slots)
                .take(cur_slots.saturating_sub(target_slots))
                .any(|(_, a)| a.is_some());
        if !needs_compaction {
            return None;
        }
        let old_active: Vec<usize> = (0..cur_slots.min(active.len()))
            .filter(|&s| active[s].is_some())
            .collect();
        if old_active.len() > target_slots {
            return None;
        }
        let mut srcs = vec![None; target_slots];
        for (new_s, &old_s) in old_active.iter().enumerate() {
            srcs[new_s] = Some(old_s);
        }
        Some(srcs)
    }

    fn apply_compaction_host_metadata<T>(
        &mut self,
        active: &mut [Option<T>],
        srcs: &[Option<usize>],
        cur_slots: usize,
    ) {
        for (new_s, &src) in srcs.iter().enumerate() {
            if let Some(old_s) = src {
                self.move_host_batch_slot_metadata(active, old_s, new_s);
            } else {
                self.clear_host_batch_slot_metadata(new_s);
                if new_s < active.len() {
                    active[new_s] = None;
                }
            }
        }
        for s in srcs.len()..cur_slots.min(self.mtp_batch_slots.len()) {
            self.clear_host_batch_slot_metadata(s);
            if s < active.len() {
                active[s] = None;
            }
        }
    }

    /// Dynamically adapts both the MTP batch slot count (`16 <-> 8 <-> 4 <-> 2`) and the
    /// per-slot page partition (`reconfigure_batch_slot_pages`) based on each active slot's
    /// sequence length and any incoming waiting prompts. When one or more workers exceed the
    /// uniform per-slot ceiling (e.g. `> 65,536` tokens with 4 active workers), unused pages
    /// from shorter slots are assigned to the longer slots so all workers remain in batched
    /// `MTP-3` as long as their combined page demand fits in the `262,144`-token MTP KV pool.
    pub(crate) fn adapt_mtp_batch_slot_layout<T>(
        &mut self,
        engine: &Qwen3_5Engine,
        active: &mut [Option<T>],
        active_slot_lens: &[usize],
        waiting_prompts: &[&[i32]],
    ) -> Result<bool> {
        let (cur_slots, max_slots, total_pages, slot_headroom, min_slot_pages) = match &self.ranks {
            Ranks::Mtp(rs) => {
                let Some(r0) = rs.first() else {
                    return Ok(false);
                };
                (
                    r0.batch_slot_count(),
                    r0.max_batch_slot_count(),
                    r0.kv_pool().num_pages,
                    self.k + 2,
                    2usize,
                )
            }
            Ranks::DFlash(rs) => {
                let Some(r0) = rs.first() else {
                    return Ok(false);
                };
                if r0.is_ring_kv() {
                    let max_len = active_slot_lens
                        .iter()
                        .copied()
                        .chain(waiting_prompts.iter().map(|p| p.len()))
                        .max()
                        .unwrap_or(0);
                    return Ok(self.fits_mtp_batch_slot_capacity(max_len));
                }
                (
                    r0.batch_slot_count(),
                    r0.max_batch_slot_count(),
                    r0.total_kv_pages(),
                    self.k + 2 + r0.cfg.block_size,
                    (r0.cfg.block_size + 16).div_ceil(16).max(2),
                )
            }
        };
        let mut slot_lens = [0usize; crate::mtp::MAX_PROPOSER_BATCH_SLOTS];
        for (i, &len) in active_slot_lens.iter().enumerate().take(slot_lens.len()) {
            slot_lens[i] = len;
        }
        let active_count = active.iter().filter(|s| s.is_some()).count();
        let desired_slots = (active_count + waiting_prompts.len()).max(1);
        let min_slots = desired_slots
            .max(active_count)
            .clamp(2, max_slots)
            .next_power_of_two()
            .min(max_slots);
        let max_seq_len = active
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.as_ref().map(|_| slot_lens.get(i).copied().unwrap_or(0)))
            .chain(waiting_prompts.iter().map(|p| p.len()))
            .max()
            .unwrap_or(0);
        let max_req_tokens = max_seq_len.saturating_add(self.k + 2);
        let cap_for_slots = |slots: usize| -> usize {
            match &self.ranks {
                Ranks::Mtp(rs) => rs[0].batch_slot_capacity_for_slots(slots),
                Ranks::DFlash(rs) => rs[0].batch_slot_capacity_for_slots(slots),
            }
        };
        let active_pages_need: usize = active
            .iter()
            .enumerate()
            .filter_map(|(i, a)| {
                a.as_ref().map(|_| {
                    slot_lens
                        .get(i)
                        .copied()
                        .unwrap_or(0)
                        .saturating_add(slot_headroom)
                        .div_ceil(16)
                        .max(min_slot_pages)
                })
            })
            .sum();
        let fits_total_demand_for_slots = |slots: usize| -> bool {
            let open = slots.saturating_sub(active_count);
            let w_need: usize = waiting_prompts
                .iter()
                .take(open)
                .map(|p| {
                    p.len()
                        .saturating_add(slot_headroom)
                        .div_ceil(16)
                        .max(min_slot_pages)
                })
                .sum();
            let used = active_count + waiting_prompts.len().min(open);
            let empty_need = slots.saturating_sub(used) * min_slot_pages;
            active_pages_need + w_need + empty_need <= total_pages
        };
        let target_slots = if active_count == 0 {
            let max_warm_resident_len = if self.is_mtp_batch_mode() {
                (0..cur_slots.min(self.mtp_batch_slots.len()))
                    .map(|s| self.batch_slot_resident_tokens(s).len())
                    .max()
                    .unwrap_or(0)
            } else {
                0
            };
            choose_idle_mtp_batch_slot_count(
                self.is_mtp_batch_mode(),
                cur_slots,
                min_slots,
                max_slots,
                max_req_tokens,
                max_warm_resident_len,
                cap_for_slots,
                fits_total_demand_for_slots(cur_slots),
            )
        } else if cur_slots >= min_slots && fits_total_demand_for_slots(cur_slots) {
            // Keep `cur_slots` whenever total asymmetric demand fits in `total_pages` to avoid
            // unnecessary `4 -> 2 -> 4` shrink/expand thrashing and graph invalidations.
            cur_slots
        } else if min_slots > cur_slots && fits_total_demand_for_slots(min_slots) {
            min_slots
        } else {
            let mut candidate = cur_slots.max(min_slots);
            while candidate > min_slots && !fits_total_demand_for_slots(candidate) {
                candidate /= 2;
            }
            candidate
        };
        let open_for_waiting = target_slots.saturating_sub(active_count);
        if !fits_total_demand_for_slots(target_slots) {
            return Ok(false);
        }

        let slot_sources = self.build_compaction_slot_sources(active, cur_slots, target_slots);

        let mut sim_occupied = [false; crate::mtp::MAX_MTP_BATCH_SLOTS];
        let mut hard_pages = [min_slot_pages; crate::mtp::MAX_MTP_BATCH_SLOTS];
        for s in 0..target_slots {
            let old_s = match &slot_sources {
                Some(srcs) => srcs[s],
                None => (s < cur_slots && active.get(s).is_some_and(|e| e.is_some())).then_some(s),
            };
            if let Some(os) = old_s {
                sim_occupied[s] = true;
                hard_pages[s] = slot_lens[os]
                    .saturating_add(slot_headroom)
                    .div_ceil(16)
                    .max(min_slot_pages);
            }
        }
        for &w_prompt in waiting_prompts.iter().take(open_for_waiting) {
            let best = if !self.is_mtp_batch_mode() {
                // When entering batch mode from plain/single-slot serving, `set_mtp_batch_mode(true)`
                // resets all slots and callers assign waiting sequences sequentially to `0..N`.
                (0..target_slots).find(|&s| !sim_occupied[s])
            } else {
                (0..target_slots)
                    .filter(|&s| !sim_occupied[s])
                    .max_by_key(|&s| {
                        let (res, tick) = if slot_sources.is_some() {
                            (&[][..], 0u64)
                        } else {
                            (
                                self.batch_slot_resident_tokens(s),
                                self.batch_slot_last_used_tick(s),
                            )
                        };
                        rank_batch_slot_candidate(res, w_prompt, tick)
                    })
            };
            if let Some(s) = best {
                sim_occupied[s] = true;
                hard_pages[s] = hard_pages[s].max(
                    w_prompt
                        .len()
                        .saturating_add(slot_headroom)
                        .div_ceil(16)
                        .max(min_slot_pages),
                );
            }
        }

        let already_fits = slot_sources.is_none()
            && match &self.ranks {
                Ranks::Mtp(rs) => {
                    target_slots == cur_slots
                        && (0..target_slots).all(|s| rs[0].slot_page_count(s) >= hard_pages[s])
                }
                Ranks::DFlash(rs) => {
                    target_slots == cur_slots
                        && (0..target_slots).all(|s| rs[0].slot_page_count(s) >= hard_pages[s])
                }
            };
        if already_fits {
            return Ok(true);
        }

        let new_slot_pages = self.build_mtp_batch_slot_page_plan(
            total_pages,
            target_slots,
            &sim_occupied,
            &hard_pages,
            slot_headroom,
            min_slot_pages,
        );

        let dflash_margin = match &self.ranks {
            Ranks::Mtp(_) => 0,
            Ranks::DFlash(rs) => rs[0].cfg.block_size,
        };
        if self.is_mtp_batch_mode() {
            if slot_sources.is_none() {
                for s in 0..cur_slots.min(self.mtp_batch_slots.len()) {
                    let new_cap = (new_slot_pages.get(s).copied().unwrap_or(0) * 16)
                        .saturating_sub(dflash_margin);
                    if active.get(s).is_none_or(|e| e.is_none())
                        && self.batch_slot_resident_tokens(s).len() > new_cap
                    {
                        self.reset_mtp_batch_slot(s)?;
                    }
                }
            }
            self.select_mtp_batch_slot(0)?;
        }

        let new_cap = match &mut self.ranks {
            Ranks::Mtp(rs) => {
                for (r, t) in rs.iter_mut().zip(&engine.ranks) {
                    r.reconfigure_batch_slot_pages_from(
                        t,
                        &new_slot_pages,
                        slot_sources.as_deref(),
                    )?;
                }
                rs[0].batch_slot_capacity()
            }
            Ranks::DFlash(rs) => {
                for (r, t) in rs.iter_mut().zip(&engine.ranks) {
                    r.reconfigure_batch_slot_pages_from(
                        t,
                        &new_slot_pages,
                        slot_sources.as_deref(),
                    )?;
                }
                rs[0].batch_slot_capacity()
            }
        };
        if let Some(ref srcs) = slot_sources {
            self.apply_compaction_host_metadata(active, srcs, cur_slots);
        }
        if self.is_mtp_batch_mode() {
            self.capacity = new_cap;
        }
        Ok(true)
    }

    /// Execute one batched `B = 2..=4` greedy MTP propose + shared target verification round.
    /// Each active slot runs its fast single-layer MTP draft graph (`k = 1..3`), then all
    /// `B` sequences verify together in a single target `step_batch_slices` pass (`M = sum(1 + k_b)`).
    #[allow(clippy::cognitive_complexity)]
    pub(crate) fn step_scheduled_batched_mtp_verify_round(
        &mut self,
        engine: &mut Qwen3_5Engine,
        radix: &mut crate::radix::MambaRadixCache,
        items: &mut [(
            usize,
            &mut crate::scheduler::SeqEntry,
            &mut Vec<i32>,
            &mut SamplerV1,
        )],
    ) -> Result<Vec<Vec<i32>>> {
        self.last_verified_draft_tokens = 0;
        if items.is_empty() {
            return Ok(vec![]);
        }
        let h_bytes = self.tap_row_bytes;
        struct PreparedItem {
            slot: usize,
            drafts: Vec<i32>,
            prepared_sampler: Option<crate::model::PreparedSpecSamplerRows>,
            verify: Vec<i32>,
            tx: StateTx,
            schedule: Vec<i32>,
            before: usize,
            planned: Vec<PlannedCheckpoint>,
            pairs: Vec<(i32, i32)>,
            row_offset: usize,
        }
        let mut prepared = Vec::with_capacity(items.len());
        let mut row_offset = 0usize;

        let batch_len = items.len();
        let k_cap = match &self.ranks {
            Ranks::Mtp(_) => {
                if batch_len >= 5 {
                    if self.max_rows > 256 || engine.cfg.num_experts > 0 || engine.tp_size > 1 {
                        self.k.min(2)
                    } else {
                        self.k.min(1)
                    }
                } else if batch_len >= 3 {
                    self.k.min(2)
                } else {
                    self.k
                }
            }
            Ranks::DFlash(_) => {
                if batch_len >= 3 {
                    self.k.min(7)
                } else {
                    self.k
                }
            }
        };

        let k_cap = self.adaptive.draft_budget_for_batch(batch_len, k_cap);
        // waiting session leaf nodes in `radix`) so every slot gets a fair share of speculative
        // verify capacity when GDN state slots are contended on TP=1.
        let raw_budgets: Vec<usize> = items
            .iter()
            .map(|(_, seq, _, _)| {
                k_cap.min(
                    seq.max_new_tokens
                        .saturating_sub(seq.generated_tokens.len() + 1),
                )
            })
            .collect();
        let max_budget = raw_budgets.iter().copied().max().unwrap_or(0);
        let mut all_extras: Vec<Vec<i32>> =
            raw_budgets.iter().map(|&b| Vec::with_capacity(b)).collect();
        let max_verify_rows = if engine.cfg.uses_tiered_moe() {
            crate::moe_offload::TIERED_MOE_CPU_BRIDGE_MAX_DECODE_TOKENS
        } else {
            crate::model::MAX_BATCHED_SPEC_TOKENS
        };
        let mut total_verify_rows = batch_len;
        'outer: for round in 0..max_budget {
            for (idx, &budget) in raw_budgets.iter().enumerate() {
                if round < budget {
                    if total_verify_rows >= max_verify_rows {
                        break 'outer;
                    }
                    let Some(s) = engine.alloc_state_slot_preserving_leaves(radix) else {
                        break 'outer;
                    };
                    all_extras[idx].push(s);
                    total_verify_rows += 1;
                }
            }
        }

        let any_gpu_sampler = items.iter().any(|(_, _, _, sampler)| {
            !sampler.params.is_plain_greedy(sampler.constraint.is_some())
        });

        struct ProposedSlot {
            slot: usize,
            anchor: i32,
            drafts: Vec<i32>,
            prepared_sampler: Option<crate::model::PreparedSpecSamplerRows>,
            extras: Vec<i32>,
        }
        // Pass 1: run proposer draft forwards across active items using their reserved state slots.
        let mut proposed: Vec<ProposedSlot> = Vec::with_capacity(batch_len);
        let mut batch_confs: Vec<Vec<f32>> = Vec::with_capacity(batch_len);
        let draft_start = Instant::now();
        let propose_res: Result<()> = (|| {
            let mut deferred_dflash_ingest = false;
            let batched_drafts = if k_cap == 0 {
                if self.is_dflash() && items.len() >= 2 {
                    let max_slot_rows = self.k + 1;
                    let total_pending: usize =
                        items.iter().map(|(_, _, pending, _)| pending.len()).sum();
                    // Accumulate up to `k + 1` plain-fallback tap rows per slot (capped at the
                    // 128-row batched ingest scratch limit) so `fc` + per-layer KV projection
                    // runs once every ~16 steps instead of every step during `k_cap == 0`.
                    let can_defer = total_pending + items.len() <= 128
                        && items
                            .iter()
                            .all(|(_, _, pending, _)| pending.len() < max_slot_rows);
                    if can_defer {
                        deferred_dflash_ingest = true;
                        Some(vec![Vec::new(); items.len()])
                    } else {
                        let slots_vec: Vec<usize> = items.iter().map(|(s, _, _, _)| *s).collect();
                        let ingests_vec: Vec<&[i32]> = items
                            .iter()
                            .map(|(_, _, pending, _)| pending.as_slice())
                            .collect();
                        if self.try_ingest_dflash_batch_only(engine, &slots_vec, &ingests_vec)? {
                            Some(vec![Vec::new(); items.len()])
                        } else {
                            None
                        }
                    }
                } else {
                    None
                }
            } else {
                let slots_vec: Vec<usize> = items.iter().map(|(s, _, _, _)| *s).collect();
                let ingests_vec: Vec<&[i32]> = items
                    .iter()
                    .map(|(_, _, pending, _)| pending.as_slice())
                    .collect();
                let anchors_vec: Vec<i32> = items
                    .iter()
                    .map(|(_, seq, _, _)| {
                        seq.generated_tokens
                            .last()
                            .copied()
                            .ok_or_else(|| loader_err("missing anchor in batched MTP verify"))
                    })
                    .collect::<Result<Vec<i32>>>()?;
                let k_budgets_vec: Vec<usize> = all_extras.iter().map(Vec::len).collect();
                self.try_ingest_and_propose_mtp_batch(
                    engine,
                    &slots_vec,
                    &ingests_vec,
                    &anchors_vec,
                    &k_budgets_vec,
                )?
            };
            let used_batched_dflash = batched_drafts.is_some();
            let mut batched_confs_iter = if used_batched_dflash && self.adaptive.is_enabled() {
                Some(self.last_batch_draft_confs().to_vec().into_iter())
            } else {
                None
            };
            let mut batched_iter = batched_drafts.map(Vec::into_iter);
            for ((slot, seq, pending_ingest, sampler), slot_extras) in
                items.iter_mut().zip(all_extras.iter_mut())
            {
                let slot = *slot;
                let anchor = *seq
                    .generated_tokens
                    .last()
                    .ok_or_else(|| loader_err("missing anchor in batched MTP verify"))?;
                let mut extras = std::mem::take(slot_extras);
                let k_budget = extras.len();
                let mut drafts = if let Some(it) = batched_iter.as_mut() {
                    if !deferred_dflash_ingest {
                        pending_ingest.clear();
                    }
                    it.next().unwrap_or_default()
                } else if k_budget == 0 {
                    if !pending_ingest.is_empty() {
                        self.select_mtp_batch_slot(slot)?;
                        let ptrs: Vec<u64> = self.mtp_batch_slots[slot]
                            .captured_verify_hidden
                            .iter()
                            .map(|b| b.addr())
                            .collect();
                        if let Err(e) = self.ingest(engine, pending_ingest, &ptrs) {
                            engine.free_state_slots(&extras);
                            return Err(e);
                        }
                        pending_ingest.clear();
                    }
                    Vec::new()
                } else {
                    self.select_mtp_batch_slot(slot)?;
                    let propose_step = if pending_ingest.is_empty() {
                        self.propose(engine, anchor, k_budget)
                    } else {
                        let ptrs: Vec<u64> = self.mtp_batch_slots[slot]
                            .captured_verify_hidden
                            .iter()
                            .map(|b| b.addr())
                            .collect();
                        let res = self.ingest_and_propose(
                            engine,
                            pending_ingest,
                            &ptrs,
                            anchor,
                            k_budget,
                        );
                        if res.is_ok() {
                            pending_ingest.clear();
                        }
                        res
                    };
                    match propose_step {
                        Ok(out) => out,
                        Err(e) => {
                            engine.free_state_slots(&extras);
                            return Err(e);
                        }
                    }
                };
                let mut slot_confs = if let Some(ci) = batched_confs_iter.as_mut() {
                    ci.next().unwrap_or_default()
                } else if self.adaptive.is_enabled() && !drafts.is_empty() {
                    self.last_single_draft_confs().to_vec()
                } else {
                    Vec::new()
                };
                slot_confs.truncate(drafts.len());
                batch_confs.push(slot_confs);
                if let Err(e) = engine.materialize_pending_checkpoint(&mut seq.radix_state) {
                    engine.free_state_slots(&extras);
                    return Err(e);
                }
                if let Some(eos) = drafts.iter().enumerate().position(|(idx, id)| {
                    let pos_before = seq.generated_tokens.len() + idx;
                    if pos_before < sampler.params.min_tokens {
                        sampler.is_token_soft_banned(*id, &engine.cfg.eos_token_ids)
                    } else {
                        sampler.is_token_soft_banned(*id, &engine.cfg.eos_token_ids)
                            || sampler
                                .params
                                .is_stop_or_eos(*id, &engine.cfg.eos_token_ids)
                    }
                }) {
                    drafts.truncate(eos);
                }
                let prepared_sampler = if any_gpu_sampler {
                    match crate::model::PreparedSpecSamplerRows::prepare_drafts(
                        engine.cfg.vocab_size,
                        &engine.cfg.eos_token_ids,
                        sampler,
                        &mut drafts,
                    ) {
                        Ok(p) => Some(p),
                        Err(e) => {
                            engine.free_state_slots(&extras);
                            return Err(e);
                        }
                    }
                } else {
                    None
                };
                if extras.len() > drafts.len() {
                    let excess = extras.split_off(drafts.len());
                    engine.free_state_slots(&excess);
                }
                proposed.push(ProposedSlot {
                    slot,
                    anchor,
                    drafts,
                    prepared_sampler,
                    extras,
                });
            }
            Ok(())
        })();
        if let Err(e) = propose_res {
            for extras in &all_extras {
                engine.free_state_slots(extras);
            }
            for item in &proposed {
                engine.free_state_slots(&item.extras);
            }
            return Err(e);
        }

        let draft_ms = if k_cap > 0 {
            draft_start.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        let total_drafted: usize = proposed.iter().map(|p| p.drafts.len()).sum();
        if self.adaptive.is_enabled() && batch_confs.iter().any(|c| !c.is_empty()) {
            for (item, confs) in proposed.iter().zip(batch_confs.iter_mut()) {
                confs.truncate(item.drafts.len());
            }
            let conf_refs: Vec<&[f32]> = batch_confs.iter().map(Vec::as_slice).collect();
            let keep_lens = self.adaptive.choose_batch_verify_lens(&conf_refs);
            for ((item, confs), keep) in proposed
                .iter_mut()
                .zip(batch_confs.iter_mut())
                .zip(keep_lens)
            {
                if keep < item.drafts.len() {
                    item.drafts.truncate(keep);
                    confs.truncate(keep);
                    if let Some(prep) = &mut item.prepared_sampler {
                        prep.truncate_drafts(keep);
                    }
                    if item.extras.len() > keep {
                        let excess = item.extras.split_off(keep);
                        engine.free_state_slots(&excess);
                    }
                }
            }
        }

        // Pass 2: infallibly assemble `StateTx` schedules. Every fallible operation after this
        // point runs inside `res` so any error triggers deterministic `StateTx` cleanup.
        for (
            (_, seq, _, _),
            ProposedSlot {
                slot,
                anchor,
                drafts,
                prepared_sampler,
                extras,
            },
        ) in items.iter_mut().zip(proposed)
        {
            let mut tx = StateTx::new(seq.radix_state.active_state_slot);
            tx.commit_prefill(seq.radix_state.token_ids.len());
            let schedule = if !drafts.is_empty() {
                tx.begin_spec_verify(extras);
                tx.verify_slot_schedule()
            } else {
                engine.free_state_slots(&extras);
                vec![tx.committed_slot]
            };
            let mut verify = Vec::with_capacity(1 + drafts.len());
            verify.push(anchor);
            verify.extend_from_slice(&drafts);
            let before = seq.radix_state.token_ids.len();
            let planned = seq.radix_state.plan_checkpoints(verify.len());
            let pairs = planned
                .iter()
                .map(|p| (p.trigger_offset_1based, p.dst_slot))
                .collect();
            let this_offset = row_offset;
            row_offset += verify.len();
            prepared.push(PreparedItem {
                slot,
                drafts,
                prepared_sampler,
                verify,
                tx,
                schedule,
                before,
                planned,
                pairs,
                row_offset: this_offset,
            });
        }

        let verify_start = Instant::now();
        let mut batch_accepted: Vec<usize> = Vec::with_capacity(batch_len);
        let mut batch_verified_drafts: Vec<usize> = Vec::with_capacity(batch_len);
        let res: Result<Vec<Vec<i32>>> = (|| {
            let outs = {
                let slice_lids: Vec<i32> = items.iter().map(|(_, seq, _, _)| seq.lora_id).collect();
                engine.set_slice_lora_ids(&slice_lids);
                let slices: Vec<EngineBatchSlice<'_>> = items
                    .iter()
                    .zip(&prepared)
                    .map(|((_, seq, _, _), prep)| EngineBatchSlice {
                        tokens: &prep.verify,
                        ctx_len_before: prep.before,
                        block_table: &seq.radix_state.kv_pages,
                        state_in_slot: prep.tx.committed_slot,
                        state_out_slot: *prep.schedule.last().unwrap(),
                        has_initial_state: seq.radix_state.has_initial_state,
                        spec_slots: &prep.schedule,
                        checkpoints: &prep.pairs,
                        emit_all_query_tokens: true,
                    })
                    .collect();
                let res = engine.step_batch_slices_for_sampler(&slices, None, any_gpu_sampler);
                engine.clear_slice_lora_ids();
                res?
            };

            let decisions = if any_gpu_sampler {
                let pairs: Vec<(crate::model::PreparedSpecSamplerRows, &[i32])> = prepared
                    .iter_mut()
                    .map(|prep| {
                        (
                            prep.prepared_sampler
                                .take()
                                .expect("prepared_sampler present when any_gpu_sampler"),
                            prep.drafts.as_slice(),
                        )
                    })
                    .collect();
                engine.verify_batched_speculative_gpu_prepared(pairs)?
            } else {
                let mut ds = Vec::with_capacity(items.len());
                for (idx, prep) in prepared.iter().enumerate() {
                    let d = RejectionSampler::greedy(&prep.drafts, &outs[idx])
                        .map_err(|_| loader_err("batched MTP greedy rejection geometry"))?;
                    ds.push(d);
                }
                ds
            };

            // Copy each slot's `processed` target feature rows from the unified capture buffer
            // (`last_final_hidden_f16` for MTP or `tap_aux_bf16` for DFlash2) into that slot's
            // dedicated per-rank staging buffer.
            let captured_ptrs = self.captured(engine)?;
            for (rank_idx, t) in engine.ranks.iter().enumerate() {
                let final_h = captured_ptrs[rank_idx];
                t.device.make_current()?;
                for (((_, _, pending_ingest, _), prep), decision) in
                    items.iter().zip(&prepared).zip(&decisions)
                {
                    let processed = decision.processed_rows();
                    let existing_rows = pending_ingest.len();
                    if existing_rows + processed > self.k + 1 {
                        return Err(loader_err(
                            "deferred proposer verify hidden rows exceed slot staging capacity",
                        ));
                    }
                    let src = final_h + (prep.row_offset * h_bytes) as u64;
                    let dst = self.mtp_batch_slots[prep.slot].captured_verify_hidden[rank_idx]
                        .addr()
                        + (existing_rows * h_bytes) as u64;
                    check_rc(
                        // SAFETY: `captured_ptrs` holds all `row_offset <= max_rows` rows,
                        // and `captured_verify_hidden` holds `(k + 1) * h_bytes >= (existing_rows + processed) * h_bytes`.
                        unsafe {
                            ffi::warp34_memcpy_d2d_async(
                                dst as *mut _,
                                src as *const _,
                                processed * h_bytes,
                                t.stream.handle,
                            )
                        },
                        "batched proposer verify hidden copy",
                    )?;
                }
            }

            let mut all_emitted = Vec::with_capacity(items.len());
            for (((_, seq, pending_ingest, sampler), prep), decision) in
                items.iter_mut().zip(&mut prepared).zip(decisions)
            {
                let processed = decision.processed_rows();
                if !prep.drafts.is_empty() {
                    let freed = decision
                        .commit(&mut prep.tx, sampler, 0)
                        .map_err(|_| loader_err("batched MTP sampler commit"))?;
                    engine.free_state_slots(&freed);
                } else {
                    prep.tx.kv_seq_len_before += 1;
                    sampler
                        .try_commit_token(decision.emitted_tokens()[0])
                        .map_err(|_| loader_err("batched MTP fallback commit"))?;
                }
                seq.radix_state.active_state_slot = prep.tx.committed_slot;
                seq.radix_state
                    .commit_tokens(&prep.verify[..processed], &prep.planned);
                pending_ingest.extend_from_slice(&prep.verify[..processed]);
                let acc = decision.accepted_drafts();
                batch_accepted.push(acc);
                batch_verified_drafts.push(prep.drafts.len());

                let emitted = decision.emitted_tokens().to_vec();
                let mut pushed = 0usize;
                for &tok in &emitted {
                    seq.generated_tokens.push(tok);
                    pushed += 1;
                    if seq.generated_tokens.len() >= seq.max_new_tokens
                        || seq.should_stop_on_token(tok)
                    {
                        seq.finished = true;
                        break;
                    }
                }
                if !seq.finished
                    && sampler
                        .constraint
                        .as_ref()
                        .is_some_and(|c| c.is_terminal_eos())
                {
                    seq.finished = true;
                }
                all_emitted.push(emitted[..pushed].to_vec());
            }
            Ok(all_emitted)
        })();

        if res.is_ok() {
            let verify_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
            self.last_accepted.extend_from_slice(&batch_accepted);
            self.last_verified_drafts
                .extend_from_slice(&batch_verified_drafts);
            self.last_verify_ms
                .extend(std::iter::repeat_n(verify_ms, batch_accepted.len()));
            self.last_verified_draft_tokens = prepared.iter().map(|prep| prep.drafts.len()).sum();
            if self.adaptive.is_enabled() {
                let total_verify_tokens: usize = prepared.iter().map(|p| p.verify.len()).sum();
                let conf_refs: Vec<&[f32]> = batch_confs.iter().map(Vec::as_slice).collect();
                let obs_confs = if conf_refs.iter().any(|c| !c.is_empty()) {
                    conf_refs.as_slice()
                } else {
                    &[]
                };
                self.adaptive.observe_round(
                    batch_len,
                    total_drafted,
                    total_verify_tokens,
                    draft_ms,
                    verify_ms,
                    &batch_accepted,
                    obs_confs,
                );
            }
        }
        if res.is_err() {
            for ((_, seq, _, _), prep) in items.iter_mut().zip(&mut prepared) {
                if !prep.tx.spec_slots.is_empty() {
                    let freed = prep.tx.resolve_spec_verify(1);
                    engine.free_state_slots(&freed);
                }
                seq.radix_state.active_state_slot = prep.tx.committed_slot;
            }
        }
        res
    }
}

pub(crate) fn rank_batch_slot_candidate(
    res: &[i32],
    prompt: &[i32],
    last_used_tick: u64,
) -> (u8, usize, u64) {
    let lcp = res.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    if lcp >= 16 && res.len().saturating_sub(lcp) <= 256 {
        (2, lcp, u64::MAX - (res.len() as u64))
    } else if res.is_empty() {
        (1, 0, u64::MAX)
    } else {
        (0, 0, u64::MAX - last_used_tick)
    }
}

/// Chooses the target power-of-two batch slot count when `active_count == 0`.
/// Preserves warm long-context resident slots (e.g. `4×65K` slots holding `46K` sessions)
/// instead of expanding back to `max_slots` (`8×32K`) on a smaller/shorter arrival, while
/// still expanding when `min_slots > cur_slots` demands more concurrent slots.
#[allow(clippy::too_many_arguments)]
fn choose_idle_mtp_batch_slot_count(
    is_batch_mode: bool,
    cur_slots: usize,
    min_slots: usize,
    max_slots: usize,
    max_req_tokens: usize,
    max_warm_resident_len: usize,
    cap_for_slots: impl Fn(usize) -> usize,
    cur_slots_fits_demand: bool,
) -> usize {
    let mut candidate = max_slots;
    while candidate > min_slots && cap_for_slots(candidate) < max_req_tokens {
        candidate /= 2;
    }
    if is_batch_mode
        && cur_slots >= min_slots
        && cur_slots < candidate
        && cur_slots_fits_demand
        && max_warm_resident_len > cap_for_slots(candidate)
    {
        cur_slots
    } else {
        candidate
    }
}

#[cfg(test)]
mod tests {
    use super::{
        choose_idle_mtp_batch_slot_count, rank_batch_slot_candidate,
        try_lookup_scheduled_suffix_drafts,
    };
    use crate::parser::{SamplerV1, SamplingParams};

    #[test]
    fn idle_mtp_batch_slot_count_preserves_warm_long_slots_on_short_arrival() {
        let cap_for_slots = |slots: usize| 262_144 / slots;

        // 4 warm 46K sessions in 4×65K slots: a short 200-token arrival (min_slots=2) must
        // keep 4 slots instead of expanding to 8×32K and wiping the warm 46K slots.
        assert_eq!(
            choose_idle_mtp_batch_slot_count(true, 4, 2, 8, 205, 46_700, cap_for_slots, true),
            4
        );

        // When no warm resident slot exceeds 8×32K, expanding back to 8 slots is allowed.
        assert_eq!(
            choose_idle_mtp_batch_slot_count(true, 4, 2, 8, 205, 16_000, cap_for_slots, true),
            8
        );

        // When an 8-way short burst genuinely requires min_slots=8, expand to 8 slots.
        assert_eq!(
            choose_idle_mtp_batch_slot_count(true, 4, 8, 8, 205, 46_700, cap_for_slots, true),
            8
        );

        // When not yet in batch mode, always pick the candidate slot count for incoming demand.
        assert_eq!(
            choose_idle_mtp_batch_slot_count(false, 4, 2, 8, 205, 46_700, cap_for_slots, true),
            8
        );
    }

    #[test]
    fn batch_slot_ranking_prefers_session_continuation_then_empty_then_shared_prefix() {
        let mut s0_turn1: Vec<i32> = (0..1800).collect();
        s0_turn1.extend(10_000..11_400); // 3200 tokens total
        let mut s4_turn1: Vec<i32> = (0..1800).collect();
        s4_turn1.extend(20_000..21_100); // shares 1800-token system prompt, diverges after
        let mut s0_turn2 = s0_turn1.clone();
        s0_turn2.extend(30_000..31_300); // continues s0_turn1

        // When Session 4 arrives on Turn 1, an empty slot (Tier 1) must beat Session 0's
        // diverged slot (Tier 0) even though Session 0 shares the 1800-token system prompt.
        let empty_rank = rank_batch_slot_candidate(&[], &s4_turn1, 0);
        let diverged_rank = rank_batch_slot_candidate(&s0_turn1, &s4_turn1, 10);
        assert!(empty_rank > diverged_rank);

        // When Session 0 arrives on Turn 2, its own slot (Tier 2) must beat both an empty
        // slot (Tier 1) and Session 4's diverged slot (Tier 0).
        let continuation_rank = rank_batch_slot_candidate(&s0_turn1, &s0_turn2, 10);
        let empty_for_s0 = rank_batch_slot_candidate(&[], &s0_turn2, 0);
        let s4_for_s0 = rank_batch_slot_candidate(&s4_turn1, &s0_turn2, 20);
        assert!(continuation_rank > empty_for_s0);
        assert!(empty_for_s0 > s4_for_s0);

        // When all slots are non-empty and none is a Tier 2 continuation, Tier 0 must evict
        // the oldest LRU slot (tick=5) rather than a newer short slot (tick=50), even if the
        // older slot has a longer resident token sequence from an earlier workload.
        let stale_long: Vec<i32> = (50_000..61_000).collect();
        let recent_short: Vec<i32> = (70_000..70_600).collect();
        let new_session: Vec<i32> = (80_000..81_500).collect();
        let stale_rank = rank_batch_slot_candidate(&stale_long, &new_session, 5);
        let recent_rank = rank_batch_slot_candidate(&recent_short, &new_session, 50);
        assert!(stale_rank > recent_rank);
    }

    #[test]
    fn scheduled_suffix_lookup_respects_budget_min_tokens_and_stop_tokens() {
        let mut history: Vec<i32> = (0..80).collect();
        // Repeat a 4-token pattern followed by [200, 201, 202]
        history.extend_from_slice(&[500, 501, 502, 503, 200, 201, 202]);
        history.extend(1000..1020);
        history.extend_from_slice(&[500, 501, 502]);

        let params = SamplingParams {
            min_tokens: 2,
            ..SamplingParams::default()
        };
        let sampler = SamplerV1::new(params, &history, None);

        // With EOS=999 (not in drafts), suffix lookup succeeds
        let drafts =
            try_lookup_scheduled_suffix_drafts(&history, 503, 3, 2, 0, &sampler, &[999]).unwrap();
        assert_eq!(drafts, vec![200, 201, 202]);

        // EOS 201 in drafts rejects the lookup both before min_tokens (soft-banned) and after
        assert_eq!(
            try_lookup_scheduled_suffix_drafts(&history, 503, 3, 2, 0, &sampler, &[201]),
            None
        );
        assert_eq!(
            try_lookup_scheduled_suffix_drafts(&history, 503, 3, 2, 2, &sampler, &[201]),
            None
        );
        // k_budget == 0 or short history returns None
        assert_eq!(
            try_lookup_scheduled_suffix_drafts(&history, 503, 0, 2, 0, &sampler, &[]),
            None
        );
        assert_eq!(
            try_lookup_scheduled_suffix_drafts(&history[..32], 503, 3, 2, 0, &sampler, &[]),
            None
        );
    }
}
