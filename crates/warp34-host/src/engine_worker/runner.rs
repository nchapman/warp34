use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};
use tokio::sync::mpsc::{self, Receiver};

use super::{
    GenerationEvent, Qwen3_5Engine, Request, SchedulerConfig, SchedulerV1, StepLogprobs,
    WorkerError, WorkerStats, decode::step_plain, enqueue, finish_early, notify_request_error,
    panic_payload_message, publish_pools, release,
};

/// On any exit, closes ingress and terminates active and queued requests. A panic
/// first publishes dead health and its actual diagnostic; normal return reports
/// [`WorkerError::WorkerStopped`]. CUDA engine ownership must stay outside `body`
/// so engine teardown cannot delay publication of poisoned health.
pub(super) fn run_supervised_loop(
    receiver: &mut Receiver<Request>,
    requests: &mut HashMap<u64, Request>,
    stats: &WorkerStats,
    panicked: &AtomicBool,
    panic_reason: &Mutex<Option<String>>,
    body: impl FnOnce(&mut Receiver<Request>, &mut HashMap<u64, Request>),
) {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        body(receiver, requests);
    }));
    let err = if let Err(payload) = outcome {
        let reason = panic_payload_message(&*payload);
        eprintln!("[warp34-cuda] FATAL: engine worker thread panicked: {reason}");
        *panic_reason.lock().unwrap_or_else(|e| e.into_inner()) = Some(reason.clone());
        panicked.store(true, Ordering::Release);
        stats.telemetry.set_status("unhealthy");
        WorkerError::worker_panicked(reason)
    } else {
        WorkerError::worker_stopped("engine worker stopped")
    };
    stats.telemetry.set_status("stopping");
    stats.active.store(0, Ordering::Relaxed);
    receiver.close();
    for (_, r) in requests.drain() {
        notify_request_error(r, err.clone());
    }
    while let Ok(r) = receiver.try_recv() {
        notify_request_error(r, err.clone());
    }
}

pub(super) fn run(
    mut engine: Qwen3_5Engine,
    config: SchedulerConfig,
    mut receiver: Receiver<Request>,
    shutdown: Arc<AtomicBool>,
    stats: Arc<WorkerStats>,
    panicked: Arc<AtomicBool>,
    panic_reason: Arc<Mutex<Option<String>>>,
) {
    let mut requests = HashMap::new();
    run_supervised_loop(
        &mut receiver,
        &mut requests,
        &stats,
        &panicked,
        &panic_reason,
        |receiver, requests| {
            // Borrow only: CUDA destruction (which may synchronize) must happen after
            // the supervisor publishes poisoned health and notifies retained callers.
            run_loop(&mut engine, config, receiver, requests, &shutdown, &stats);
        },
    );
}

type MtpBatchSlots = [Option<(u64, Vec<i32>)>; crate::mtp::MAX_PROPOSER_BATCH_SLOTS];

/// Tick-to-tick speculative bookkeeping only. Engine ownership remains in `run`,
/// outside the supervisor's caught closure.
#[derive(Default)]
struct SpeculativeLoopState {
    speculative_id: Option<u64>,
    pending_ingest: Vec<i32>,
    mtp_batch_slots: MtpBatchSlots,
    interleave_decode_next: bool,
}

/// A failed host-assisted graph may have written invalid KV/recurrent state.
/// Escalate to the existing supervised worker boundary: it closes ingress,
/// publishes failed health and notifies active/queued requests before CUDA teardown.
/// Do not clear the error and keep serving from a potentially corrupted model.
pub(super) fn require_healthy_host_compute<'a>(
    failures: impl IntoIterator<Item = &'a crate::cuda::HostFailures>,
) {
    for failures in failures {
        if let Err(error) = failures.check() {
            panic!("host-assisted compute failed; restart engine: {error}");
        }
    }
}

pub(super) fn run_loop(
    engine: &mut Qwen3_5Engine,
    config: SchedulerConfig,
    receiver: &mut Receiver<Request>,
    requests: &mut HashMap<u64, Request>,
    shutdown: &AtomicBool,
    stats: &WorkerStats,
) {
    let mut sched = SchedulerV1::new(config);
    sched.use_checkpoint_pool = engine.has_checkpoint_pool();
    let mut speculation = SpeculativeLoopState::default();
    let mut prev_active_peak = 1usize;
    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        require_healthy_host_compute(engine.ranks.iter().map(|r| &r.stream.host_failures));
        let first = if requests.is_empty() {
            match receiver.blocking_recv() {
                Some(r) => Some(r),
                None => break,
            }
        } else {
            None
        };
        let was_idle = first.is_some();
        // The engine retains the canonical radix between ticks (including diagnostics).
        std::mem::swap(&mut engine.radix, &mut sched.radix);
        if let Some(r) = first {
            enqueue(engine, &mut sched, requests, r);
        }
        // Bound queue draining even if producers keep replenishing it.
        for _ in 0..256 {
            match receiver.try_recv() {
                Ok(r) => enqueue(engine, &mut sched, requests, r),
                Err(_) => break,
            }
        }
        if was_idle && requests.len() < config.max_num_seqs && !shutdown.load(Ordering::Acquire) {
            coalesce_idle_burst(
                engine,
                &mut sched,
                requests,
                receiver,
                shutdown,
                prev_active_peak,
            );
        }
        if !requests.is_empty() {
            prev_active_peak = requests.len();
        }
        cancel_requests(engine, &mut sched, requests, &mut speculation, stats);
        yield_single_speculation(engine, &mut sched, requests, &mut speculation);
        extend_or_yield_mtp_batch(
            engine,
            &mut sched,
            requests,
            &mut speculation.mtp_batch_slots,
        );
        admit_requests(engine, &mut sched, requests, &mut speculation);
        reserve_request_capacity(engine, &mut sched, requests, &mut speculation, stats);
        publish_pools(engine, &sched.radix, &stats.telemetry);

        let result = if let Some(id) = speculation.speculative_id {
            let Some(result) =
                step_single_speculation(engine, &mut sched, requests, &mut speculation, id, stats)
            else {
                // A constraint error fails only this request and skips tick completion.
                std::mem::swap(&mut engine.radix, &mut sched.radix);
                continue;
            };
            result
        } else if speculation.mtp_batch_slots.iter().any(|s| s.is_some()) {
            step_mtp_batch(engine, &mut sched, requests, &mut speculation, stats)
        } else {
            step_plain(engine, &mut sched, requests, receiver, shutdown)
        };
        if let Err(error) = result {
            abort_active_batch(engine, &mut sched, requests, &mut speculation, &error);
        }
        complete_tick(engine, &mut sched, requests, stats);
        publish_pools(engine, &sched.radix, &stats.telemetry);
        std::mem::swap(&mut engine.radix, &mut sched.radix);
    }
    std::mem::swap(&mut engine.radix, &mut sched.radix);
    let ids: Vec<_> = requests.keys().copied().collect();
    for id in &ids {
        let cancelled = sched.cancel_request(*id);
        release(engine, &mut sched.radix, cancelled);
    }
    if let Some(p) = &mut engine.speculative {
        p.clear_plain_memos();
        if !ids.is_empty() {
            p.abort_scheduled();
        }
    }
    std::mem::swap(&mut engine.radix, &mut sched.radix);
    publish_pools(engine, &engine.radix, &stats.telemetry);
}

// When waking from idle, briefly coalesce concurrent HTTP burst peers that are
// finishing socket connect + tokenization (including Python client GIL bursts and
// wave-to-wave batch turnarounds) so simultaneous N=8/16 arrivals batch onto tick 1
// instead of staggering request 0 into a lone prefill pass.
fn coalesce_idle_burst(
    engine: &Qwen3_5Engine,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    receiver: &mut Receiver<Request>,
    shutdown: &AtomicBool,
    prev_active_peak: usize,
) {
    let burst_start = std::time::Instant::now();
    let mut last_arrival = burst_start;
    let spec_active = engine.speculative.is_some();
    while requests.len() < sched.cfg.max_num_seqs && !shutdown.load(Ordering::Acquire) {
        if prev_active_peak >= 2 && requests.len() >= prev_active_peak {
            break;
        }
        let max_window = if requests.len() >= 2 || prev_active_peak >= 2 {
            std::time::Duration::from_millis(8)
        } else {
            std::time::Duration::from_micros(3000)
        };
        if burst_start.elapsed() >= max_window {
            break;
        }
        match receiver.try_recv() {
            Ok(r) => {
                enqueue(engine, sched, requests, r);
                last_arrival = std::time::Instant::now();
            }
            Err(mpsc::error::TryRecvError::Disconnected) => break,
            Err(mpsc::error::TryRecvError::Empty) => {
                let all_decision_taps =
                    !requests.is_empty() && requests.values().all(|r| r.decision_tap.is_some());
                let quiet_cap = if all_decision_taps {
                    if requests.len() >= 2 || prev_active_peak >= 2 {
                        std::time::Duration::from_micros(1500)
                    } else {
                        std::time::Duration::from_micros(100)
                    }
                } else if prev_active_peak >= 2 {
                    std::time::Duration::from_micros(3500)
                } else if requests.len() <= 1 {
                    if spec_active {
                        std::time::Duration::from_micros(2500)
                    } else {
                        std::time::Duration::from_micros(600)
                    }
                } else {
                    std::time::Duration::from_micros(1500)
                };
                if last_arrival.elapsed() >= quiet_cap {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_micros(40));
            }
        }
    }
}

fn cancel_requests(
    engine: &mut Qwen3_5Engine,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    speculation: &mut SpeculativeLoopState,
    stats: &WorkerStats,
) {
    let SpeculativeLoopState {
        speculative_id,
        pending_ingest,
        mtp_batch_slots,
        ..
    } = speculation;
    let cancelled: Vec<_> = requests
        .iter()
        .filter_map(|(&id, r)| r.cancelled.load(Ordering::Acquire).then_some(id))
        .collect();
    for id in cancelled {
        stats.cancelled.fetch_add(1, Ordering::Relaxed);
        if *speculative_id == Some(id) {
            if let Some(mut p) = engine.speculative.take() {
                if let Err(err) = p.finish_scheduled(engine, pending_ingest) {
                    eprintln!("[warp34] speculative cancel flush failed: {err}");
                    p.abort_scheduled();
                    let _ = p.reset();
                }
                engine.speculative = Some(p);
            }
            *speculative_id = None;
            pending_ingest.clear();
        }
        for (slot_idx, slot_entry) in mtp_batch_slots.iter_mut().enumerate() {
            if slot_entry.as_ref().is_some_and(|(sid, _)| *sid == id)
                && let Some((_, mut slot_pending)) = slot_entry.take()
                && let Some(mut p) = engine.speculative.take()
            {
                if let Err(err) = p.finish_mtp_batch_slot(engine, slot_idx, &mut slot_pending) {
                    eprintln!(
                        "[warp34] speculative batch slot {slot_idx} cancel flush failed: {err}"
                    );
                    let _ = p.reset_mtp_batch_slot(slot_idx);
                }
                engine.speculative = Some(p);
            }
        }
        finish_early(engine, sched, id);
        if let Some(p) = engine.speculative.as_mut() {
            p.finish_plain_memo(id);
        }
        let cancelled = sched.cancel_request(id);
        release(engine, &mut sched.radix, cancelled);
        if let Some(mut r) = requests.remove(&id)
            && let Some(tap) = r.decision_tap.take()
        {
            tap.recycle_into(engine);
        }
    }
}

fn is_batched_mtp_eligible(r: &Request) -> bool {
    r.decision_tap.is_none() && r.sampler.params.max_tokens > 0 && !r.sampler.params.logprobs
}

fn mtp_batch_pages_needed(
    prompt_len: usize,
    max_new_tokens: usize,
    reserved_pages: usize,
    proposer_k: usize,
) -> usize {
    let min_spec = (prompt_len + max_new_tokens.max(1).min(proposer_k + 1)).div_ceil(16);
    reserved_pages.max(min_spec)
}

fn is_waiting_mtp_batch_eligible<T>(
    proposer: &crate::proposer::NativeProposer,
    active: &[Option<T>],
    w: &crate::scheduler::WaitingReq,
    req: &Request,
) -> bool {
    !w.custom_prefill
        && w.prefix_bidir_len.is_none()
        && is_batched_mtp_eligible(req)
        && proposer.fits_free_mtp_batch_slot(active, w.prompt_tokens.len())
}

/// Pure decision helper: returns `true` when a waiting request has a deep (`>= 2048` token)
/// local or L2 radix prefix hit whose speculative proposer memo is unavailable, so running
/// through `step_plain` avoids discarding thousands of cached KV+GDN tokens AND avoids
/// head-of-line queue starvation behind an active MTP batch.
fn unwarmed_long_radix_decision(
    local_matched: usize,
    local_can_restore: bool,
    l2_probe: Option<(usize, bool)>,
    l2_can_restore: bool,
) -> bool {
    if let Some((l2_len, l2_has_features)) = l2_probe
        && l2_len >= 2048
    {
        return !l2_has_features && !l2_can_restore;
    }
    local_matched >= 2048 && !local_can_restore
}

fn waiting_needs_plain_for_unwarmed_long_radix(
    engine: &Qwen3_5Engine,
    proposer: &crate::proposer::NativeProposer,
    radix: &mut crate::radix::MambaRadixCache,
    w: &crate::scheduler::WaitingReq,
) -> bool {
    if w.radix_key_tokens.len() <= 1 {
        return false;
    }
    let lookup = &w.radix_key_tokens[..w.radix_key_tokens.len() - 1];
    let prev_lora = radix.active_lora_id;
    radix.active_lora_id = w.lora_id;
    let local_matched = radix.peek_matched_tokens(lookup);
    radix.active_lora_id = prev_lora;

    let local_can_restore = local_matched < 2048
        || proposer.can_restore_for_prompt_in_current_mode(
            &w.radix_key_tokens[..local_matched],
            w.prompt_tokens.len(),
        );

    let min_l2 = if local_matched > 0 {
        local_matched.saturating_add(1024)
    } else {
        0
    };
    let l2_probe = if w.prefix_bidir_len.is_none() {
        engine
            .dp_prefix_pool
            .as_ref()
            .and_then(|pool| pool.peek_longest_match(w.lora_id, lookup, min_l2))
    } else {
        None
    };
    let l2_can_restore = l2_probe.is_none_or(|(l2_len, l2_has_features)| {
        l2_len < 2048
            || l2_has_features
            || proposer.can_restore_for_prompt_in_current_mode(
                &w.radix_key_tokens[..l2_len],
                w.prompt_tokens.len(),
            )
    });

    unwarmed_long_radix_decision(local_matched, local_can_restore, l2_probe, l2_can_restore)
}

/// Maximum batched speculative decode slots on sparse MoE models (`num_experts >= 64`).
/// Above 4 concurrent sequences, speculative verify activates nearly all routed experts per
/// round (multiplying weight reads ~4×) and becomes slower than plain batched decode, while
/// `try_promote_plain_active_to_mtp_batch` seamlessly resumes speculation once `B <= cap`.
///
/// DFlash2 uses an 8-token verification block (2× MTP-3's 4-token block), so its matching
/// 16-token MoE verify budget is `B <= 2` (`2 × 8 = 16`, same as MTP-3's `4 × 4 = 16`).
/// Above `B = 2`, sparse-MoE DFlash2 both saturates 256-expert weight bandwidth and starves
/// GDN verification slots on 24 GiB `DP=2` replicas at 262K context.
/// Maximum concurrent plain-decode sequences for `engine`.
///
/// Tiered-MoE offload caps plain batching at `TIERED_MOE_CPU_BRIDGE_MAX_DECODE_TOKENS` (`8`) so
/// every decode step stays on the zero-copy GPU+CPU hybrid bridge instead of falling back to
/// `StreamedPrefill` at `9+` tokens.
pub(crate) fn plain_active_batch_limit(uses_tiered_moe: bool, max_num_seqs: usize) -> usize {
    if uses_tiered_moe {
        max_num_seqs.min(crate::moe_offload::TIERED_MOE_CPU_BRIDGE_MAX_DECODE_TOKENS)
    } else {
        max_num_seqs
    }
}

pub(crate) fn sparse_moe_spec_batch_cap(num_experts: usize, is_dflash: bool) -> Option<usize> {
    (num_experts >= 64).then_some(if is_dflash { 2 } else { 4 })
}

/// Maximum concurrent speculative-decode sequences for tiered-MoE offload.
///
/// The zero-copy GPU+CPU hybrid bridge handles up to `TIERED_MOE_CPU_BRIDGE_MAX_DECODE_TOKENS`
/// (`8`) verify rows per step:
/// - `DFlash2` (`block_size = 8`) fills all 8 rows at `B = 1` (and already outruns plain `B = 8`).
/// - `MTP` (`k + 1 = 4` rows/seq) fits `B = 2` (`2 × 4 = 8` rows) inside the hybrid bridge.
pub(crate) fn tiered_moe_spec_batch_cap(is_dflash: bool, k: usize) -> usize {
    if is_dflash {
        1
    } else {
        (crate::moe_offload::TIERED_MOE_CPU_BRIDGE_MAX_DECODE_TOKENS / k.saturating_add(1).max(1))
            .max(1)
    }
}

fn effective_spec_batch_limit(
    max_num_seqs: usize,
    proposer: &crate::proposer::NativeProposer,
    num_experts: usize,
    uses_tiered_moe: bool,
) -> usize {
    let is_dflash = proposer.is_dflash();
    let mut kind_cap = if is_dflash {
        crate::dflash::MAX_DFLASH_DRAFT_BATCH
    } else {
        crate::mtp::MAX_MTP_BATCH_SLOTS
    };
    if let Some(cap) = sparse_moe_spec_batch_cap(num_experts, is_dflash) {
        kind_cap = kind_cap.min(cap);
    }
    if uses_tiered_moe {
        kind_cap = kind_cap.min(tiered_moe_spec_batch_cap(is_dflash, proposer.k));
    }
    max_num_seqs.min(proposer.batch_slot_count()).min(kind_cap)
}

/// Upper bound on the speculative slot budget using the *stable* page-budget
/// maximum rather than the transiently shrunk active layout. The promotion
/// offered-load gate uses this so a prior shrink cannot permanently block a
/// small handoff; the post-adapt `effective_spec_batch_limit` check remains the
/// real admission bound.
fn max_spec_batch_limit(
    max_num_seqs: usize,
    proposer: &crate::proposer::NativeProposer,
    num_experts: usize,
) -> usize {
    let is_dflash = proposer.is_dflash();
    let mut kind_cap = if is_dflash {
        crate::dflash::MAX_DFLASH_DRAFT_BATCH
    } else {
        crate::mtp::MAX_MTP_BATCH_SLOTS
    };
    if let Some(cap) = sparse_moe_spec_batch_cap(num_experts, is_dflash) {
        kind_cap = kind_cap.min(cap);
    }
    max_num_seqs
        .min(proposer.max_batch_slot_count())
        .min(kind_cap)
}

/// Total unique KV pages committed by active sequences, counting shared locked radix prefix
/// pages once via `radix.full_protected_pages()` plus each sequence's unshared private +
/// future-growth budget.
fn committed_active_kv_pages(sched: &SchedulerV1, requests: &HashMap<u64, Request>) -> usize {
    let private_and_future: usize = sched
        .active
        .iter()
        .map(|seq| {
            requests[&seq.req_id]
                .reserved_pages
                .saturating_sub(seq.radix_state.protected_pages)
        })
        .sum();
    sched.radix.full_protected_pages() + private_and_future
}

/// Additional unique KV pages required to admit a waiting request whose matched prefix may
/// already be locked in `sched.radix` by active sequences (zero-copy CoW shared pages).
/// Only credits pages when `allow_credit(matched_tokens)` confirms admission will not shorten
/// the restored prefix below `matched_tokens`.
fn incremental_waiting_kv_pages(
    radix: &mut crate::radix::MambaRadixCache,
    radix_key_tokens: &[i32],
    lora_id: i32,
    unshareable: bool,
    need_pages: usize,
    allow_credit: impl FnOnce(usize) -> bool,
) -> usize {
    if unshareable || radix_key_tokens.len() <= 1 {
        return need_pages;
    }
    let prev_lora = radix.active_lora_id;
    radix.active_lora_id = lora_id;
    let (matched_tokens, locked_shared) =
        radix.peek_locked_matched_pages(&radix_key_tokens[..radix_key_tokens.len() - 1]);
    radix.active_lora_id = prev_lora;
    if matched_tokens > 0 && allow_credit(matched_tokens) {
        need_pages.saturating_sub(locked_shared)
    } else {
        need_pages
    }
}

fn admit_into_mtp_batch_slots(
    engine: &mut Qwen3_5Engine,
    proposer: &mut crate::proposer::NativeProposer,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    mtp_batch_slots: &mut MtpBatchSlots,
) {
    let saved_max = sched.cfg.max_num_seqs;
    let slot_limit = effective_spec_batch_limit(
        saved_max,
        proposer,
        engine.cfg.num_experts,
        engine.cfg.uses_tiered_moe(),
    );
    while sched.active.len() < slot_limit && sched.active.iter().all(|s| s.is_prefill_complete()) {
        let Some(w) = sched.waiting.front() else {
            break;
        };
        let id = w.req_id;
        if !is_waiting_mtp_batch_eligible(proposer, mtp_batch_slots, w, &requests[&id]) {
            break;
        };
        if requests
            .get_mut(&id)
            .unwrap()
            .sampler
            .materialize_pending_constraint()
            .is_err()
        {
            break;
        }
        let need_pages = mtp_batch_pages_needed(
            w.prompt_tokens.len(),
            w.max_new_tokens,
            requests[&id].reserved_pages,
            proposer.k,
        );
        let Some(slot_idx) =
            proposer.pick_free_mtp_batch_slot(mtp_batch_slots, &w.radix_key_tokens)
        else {
            break;
        };
        let active_committed = committed_active_kv_pages(sched, requests);
        let incremental_pages = incremental_waiting_kv_pages(
            &mut sched.radix,
            &w.radix_key_tokens,
            w.lora_id,
            w.prefix_bidir_len.is_some(),
            need_pages,
            |matched| {
                proposer.can_restore_batch_slot(
                    slot_idx,
                    &w.radix_key_tokens[..matched],
                    w.prompt_tokens.len(),
                )
            },
        );
        if active_committed + incremental_pages > engine.ranks[0].kv_pool.num_pages {
            break;
        }
        let prev_reserved = requests[&id].reserved_pages;
        requests.get_mut(&id).unwrap().reserved_pages = need_pages;
        if engine.dp_prefix_pool.is_some()
            && w.prefix_bidir_len.is_none()
            && w.radix_key_tokens.len() > 1
        {
            let lookup_len = w.radix_key_tokens.len() - 1;
            let lora_id = w.lora_id;
            let key_tokens = w.radix_key_tokens[..lookup_len].to_vec();
            if let Some(entry) =
                engine.try_hydrate_waiting_from_shared_pool(&mut sched.radix, lora_id, &key_tokens)
                && let Some(feats) = &entry.proposer_features
            {
                proposer.import_shared_memo_features(&entry.token_ids, feats);
            }
        }
        // Do not force speculative admission if the proposer lacks a memo for a deep warm
        // radix hit (>= 2K tokens): throwing away thousands of cached KV+GDN tokens to run
        // MTP causes multi-second re-prefill cliffs. Defer to plain admission instead.
        if w.radix_key_tokens.len() > 1 {
            let prev_lora = sched.radix.active_lora_id;
            sched.radix.active_lora_id = w.lora_id;
            let radix_matched = sched
                .radix
                .peek_matched_tokens(&w.radix_key_tokens[..w.radix_key_tokens.len() - 1]);
            sched.radix.active_lora_id = prev_lora;
            if radix_matched >= 2048
                && !proposer.can_restore_batch_slot(
                    slot_idx,
                    &w.radix_key_tokens[..radix_matched],
                    w.prompt_tokens.len(),
                )
            {
                requests.get_mut(&id).unwrap().reserved_pages = prev_reserved;
                // If active MTP slots are already prefill-complete, yield the MTP batch now so
                // `admit_requests` immediately admits this request into `step_plain` instead of
                // leaving it stranded at the head of `sched.waiting`.
                let all_prefilled = mtp_batch_slots.iter().flatten().all(|(sid, _)| {
                    sched
                        .active
                        .iter()
                        .find(|s| s.req_id == *sid)
                        .is_none_or(|s| s.is_prefill_complete())
                });
                if all_prefilled && mtp_batch_slots.iter().any(|s| s.is_some()) {
                    for (s_idx, slot_entry) in mtp_batch_slots.iter_mut().enumerate() {
                        if let Some((sid, mut pending)) = slot_entry.take() {
                            let _ = proposer.finish_mtp_batch_slot(engine, s_idx, &mut pending);
                            if let Some(seq) = sched.active.iter_mut().find(|s| s.req_id == sid) {
                                seq.custom_prefill = false;
                            }
                        }
                    }
                }
                break;
            }
        }
        let before = sched.active.len();
        sched.cfg.max_num_seqs = before + 1;
        sched.admit_waiting_with_filter(
            |r| engine.alloc_three_state_slots_from(r),
            |_, prompt, matched| {
                proposer.can_restore_batch_slot(slot_idx, &prompt[..matched], prompt.len())
            },
        );
        sched.cfg.max_num_seqs = saved_max;
        record_admissions(sched, requests);
        if sched.active.len() == before {
            requests.get_mut(&id).unwrap().reserved_pages = prev_reserved;
            break;
        }
        let prefix = {
            let seq = sched.active.last().unwrap();
            seq.radix_key_tokens[..seq.cached_prefix_tokens].to_vec()
        };
        match proposer.restore_mtp_batch_slot(engine, slot_idx, &prefix) {
            Ok(()) => {
                sched.active.last_mut().unwrap().custom_prefill = true;
                mtp_batch_slots[slot_idx] = Some((id, Vec::new()));
            }
            Err(e) => {
                let _ = proposer.reset_mtp_batch_slot(slot_idx);
                let r = requests.remove(&id).unwrap();
                notify_request_error(r, WorkerError::Cuda(e));
                let cancelled = sched.cancel_request(id);
                release(engine, &mut sched.radix, cancelled);
            }
        }
    }
}

fn yield_single_speculation(
    engine: &mut Qwen3_5Engine,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    speculation: &mut SpeculativeLoopState,
) {
    let SpeculativeLoopState {
        speculative_id,
        pending_ingest,
        mtp_batch_slots,
        ..
    } = speculation;
    // Yield only at a committed tick boundary. Verification has resolved its
    // StateTx and released extra slots; the final emitted anchor is still
    // unconsumed, exactly as ordinary scheduler decode expects. Keep target
    // state, generated tokens, and sampler intact. pending_ingest contains
    // only deferred drafter features, not uncommitted target work.
    // Partial prefill stays speculative until its final chunk commits.
    if sched.cfg.max_num_seqs > 1
        && !sched.waiting.is_empty()
        && let Some(id) = *speculative_id
        && let Some(seq) = sched.active.iter_mut().find(|s| s.req_id == id)
        && seq.is_prefill_complete()
    {
        let w0 = &sched.waiting[0];
        if requests[&id].reserved_pages + requests[&w0.req_id].reserved_pages
            > engine.ranks[0].kv_pool.num_pages
        {
            return;
        }
        let desired_active = (1 + sched.waiting.len()).min(sched.cfg.max_num_seqs);
        let open_slots = desired_active.saturating_sub(1);
        let proposer_k = engine.speculative.as_ref().map_or(3, |p| p.k);
        let active_need = mtp_batch_pages_needed(
            seq.prompt_tokens.len(),
            seq.max_new_tokens,
            requests[&id].reserved_pages,
            proposer_k,
        );
        let mut sim_active: MtpBatchSlots = std::array::from_fn(|_| None);
        sim_active[0] = Some((id, Vec::new()));
        if let Some(mut proposer) = engine.speculative.take() {
            let mut active_slot_lens = [0usize; crate::mtp::MAX_PROPOSER_BATCH_SLOTS];
            active_slot_lens[0] = seq.prompt_tokens.len() + seq.generated_tokens.len();
            let mut rem_pages = engine.ranks[0]
                .kv_pool
                .num_pages
                .saturating_sub(active_need);
            let mut waiting_prompts: Vec<&[i32]> = Vec::with_capacity(open_slots);
            for w in sched.waiting.iter().take(open_slots) {
                let need = mtp_batch_pages_needed(
                    w.prompt_tokens.len(),
                    w.max_new_tokens,
                    requests[&w.req_id].reserved_pages,
                    proposer.k,
                );
                if need > rem_pages {
                    break;
                }
                rem_pages -= need;
                waiting_prompts.push(&w.radix_key_tokens);
            }
            let _ = proposer.adapt_mtp_batch_slot_layout(
                engine,
                &mut sim_active,
                &active_slot_lens,
                &waiting_prompts,
            );
            engine.speculative = Some(proposer);
        }
        let slot_limit = engine.speculative.as_ref().map_or(0, |p| {
            effective_spec_batch_limit(
                sched.cfg.max_num_seqs,
                p,
                engine.cfg.num_experts,
                engine.cfg.uses_tiered_moe(),
            )
        });
        let w0_need = mtp_batch_pages_needed(
            w0.prompt_tokens.len(),
            w0.max_new_tokens,
            requests[&w0.req_id].reserved_pages,
            proposer_k,
        );
        let can_promote_to_mtp_batch = desired_active <= slot_limit
            && active_need + w0_need <= engine.ranks[0].kv_pool.num_pages
            && is_batched_mtp_eligible(&requests[&id])
            && requests
                .get_mut(&id)
                .unwrap()
                .sampler
                .materialize_pending_constraint()
                .is_ok()
            && engine.speculative.as_ref().is_some_and(|p| {
                p.fits_mtp_batch_slot(0, seq.prompt_tokens.len() + seq.generated_tokens.len())
                    && sched.waiting.iter().take(open_slots).all(|w| {
                        is_waiting_mtp_batch_eligible(p, &sim_active, w, &requests[&w.req_id])
                    })
                    && !(0..open_slots).any(|idx| {
                        let w = &sched.waiting[idx];
                        waiting_needs_plain_for_unwarmed_long_radix(engine, p, &mut sched.radix, w)
                    })
            })
            && (0..open_slots).all(|idx| {
                let wid = sched.waiting[idx].req_id;
                requests
                    .get_mut(&wid)
                    .unwrap()
                    .sampler
                    .materialize_pending_constraint()
                    .is_ok()
            });
        let promoted = if can_promote_to_mtp_batch {
            let mut proposer = engine.speculative.take().unwrap();
            let ok = proposer
                .promote_single_to_mtp_batch_slot0(engine, pending_ingest.len())
                .is_ok();
            engine.speculative = Some(proposer);
            ok
        } else {
            false
        };
        if promoted {
            let req = requests.get_mut(&id).unwrap();
            req.reserved_pages = req.reserved_pages.max(active_need);
            mtp_batch_slots[0] = Some((id, std::mem::take(pending_ingest)));
            *speculative_id = None;
        } else {
            if let Some(mut proposer) = engine.speculative.take() {
                let _ = proposer.finish_scheduled(engine, pending_ingest);
                proposer.abort_scheduled();
                engine.speculative = Some(proposer);
            }
            pending_ingest.clear();
            *speculative_id = None;
            seq.custom_prefill = false;
        }
    }
}

fn adapt_batch_slots_for_waiting_prefix(
    proposer: &mut crate::proposer::NativeProposer,
    engine: &mut Qwen3_5Engine,
    mtp_batch_slots: &mut MtpBatchSlots,
    active_slot_lens: &[usize],
    waiting_prompts: &mut Vec<&[i32]>,
) {
    while !waiting_prompts.is_empty() {
        match proposer.adapt_mtp_batch_slot_layout(
            engine,
            mtp_batch_slots,
            active_slot_lens,
            waiting_prompts,
        ) {
            Ok(true) => return,
            Ok(false) => {
                waiting_prompts.pop();
            }
            Err(err) => {
                eprintln!(
                    "[warp34] proposer batch slot adaptation failed (waiting={}): {err:#}",
                    waiting_prompts.len()
                );
                return;
            }
        }
    }
    if let Err(err) =
        proposer.adapt_mtp_batch_slot_layout(engine, mtp_batch_slots, active_slot_lens, &[])
    {
        eprintln!("[warp34] proposer batch slot adaptation fallback failed: {err:#}");
    }
}

fn extend_or_yield_mtp_batch(
    engine: &mut Qwen3_5Engine,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    mtp_batch_slots: &mut MtpBatchSlots,
) {
    // Handle waiting arrivals while a B=2..4 batched MTP burst is active:
    // admit eligible plain-greedy arrivals into free MTP slots up to `max_num_seqs`,
    // or yield cleanly at a committed post-prefill boundary when `max_num_seqs > 4`
    // (`B >= 5`) or an open slot has an ineligible waiting arrival that fits KV.
    if !mtp_batch_slots.iter().any(|s| s.is_some()) {
        return;
    }
    let active_mtp_now = mtp_batch_slots.iter().filter(|s| s.is_some()).count();
    if !engine.cfg.uses_tiered_moe()
        && let Some(mut proposer) = engine.speculative.take()
    {
        let mut active_slot_lens = [0usize; crate::mtp::MAX_PROPOSER_BATCH_SLOTS];
        for (slot_idx, entry) in mtp_batch_slots.iter().enumerate() {
            if let Some((id, _)) = entry
                && let Some(seq) = sched.active.iter().find(|s| s.req_id == *id)
            {
                active_slot_lens[slot_idx] = seq.prompt_tokens.len() + seq.generated_tokens.len();
            }
        }
        let active_committed = committed_active_kv_pages(sched, requests);
        let mut rem_pages = engine.ranks[0]
            .kv_pool
            .num_pages
            .saturating_sub(active_committed);
        let max_open = sched.cfg.max_num_seqs.saturating_sub(active_mtp_now);
        let mut waiting_prompts: Vec<&[i32]> = Vec::with_capacity(max_open);
        for w in sched.waiting.iter().take(max_open) {
            if w.custom_prefill || !is_batched_mtp_eligible(&requests[&w.req_id]) {
                break;
            }
            let need = mtp_batch_pages_needed(
                w.prompt_tokens.len(),
                w.max_new_tokens,
                requests[&w.req_id].reserved_pages,
                proposer.k,
            );
            let incremental = incremental_waiting_kv_pages(
                &mut sched.radix,
                &w.radix_key_tokens,
                w.lora_id,
                w.prefix_bidir_len.is_some(),
                need,
                |_| true,
            );
            if incremental > rem_pages {
                break;
            }
            rem_pages -= incremental;
            waiting_prompts.push(&w.radix_key_tokens);
        }
        adapt_batch_slots_for_waiting_prefix(
            &mut proposer,
            engine,
            mtp_batch_slots,
            &active_slot_lens,
            &mut waiting_prompts,
        );
        engine.speculative = Some(proposer);
    }
    let slot_cap_exhausted = engine.speculative.as_ref().is_some_and(|p| {
        mtp_batch_slots
            .iter()
            .enumerate()
            .filter_map(|(slot_idx, entry)| entry.as_ref().map(|(id, _)| (slot_idx, *id)))
            .any(|(slot_idx, id)| {
                sched
                    .active
                    .iter()
                    .find(|s| s.req_id == id)
                    .is_some_and(|s| {
                        !p.fits_mtp_batch_slot(
                            slot_idx,
                            s.prompt_tokens.len() + s.generated_tokens.len(),
                        )
                    })
            })
    });
    if slot_cap_exhausted {
        let all_prefilled = mtp_batch_slots.iter().flatten().all(|(id, _)| {
            sched
                .active
                .iter()
                .find(|s| s.req_id == *id)
                .is_none_or(|s| s.is_prefill_complete())
        });
        if all_prefilled && let Some(mut proposer) = engine.speculative.take() {
            for (slot_idx, slot_entry) in mtp_batch_slots.iter_mut().enumerate() {
                if let Some((id, mut pending)) = slot_entry.take() {
                    let _ = proposer.finish_mtp_batch_slot(engine, slot_idx, &mut pending);
                    if let Some(seq) = sched.active.iter_mut().find(|s| s.req_id == id) {
                        seq.custom_prefill = false;
                    }
                }
            }
            engine.speculative = Some(proposer);
        }
        return;
    }
    if !sched.waiting.is_empty() {
        let active_mtp = mtp_batch_slots.iter().filter(|s| s.is_some()).count();
        let slot_limit = engine.speculative.as_ref().map_or(0, |p| {
            effective_spec_batch_limit(
                sched.cfg.max_num_seqs,
                p,
                engine.cfg.num_experts,
                engine.cfg.uses_tiered_moe(),
            )
        });
        let active_cap = slot_limit;
        let active_committed = committed_active_kv_pages(sched, requests);
        let kv_cap = engine.ranks[0].kv_pool.num_pages;
        let mut fit_pages = active_committed;
        let mut fit_waiting = 0usize;
        for w in &sched.waiting {
            let need = requests[&w.req_id].reserved_pages;
            let incremental = incremental_waiting_kv_pages(
                &mut sched.radix,
                &w.radix_key_tokens,
                w.lora_id,
                w.prefix_bidir_len.is_some(),
                need,
                |_| true,
            );
            if fit_pages + incremental > kv_cap {
                break;
            }
            fit_pages += incremental;
            fit_waiting += 1;
        }
        let desired_active = if engine.cfg.uses_tiered_moe() {
            // Tiered-MoE speculative decode (`DFlash2 B=1` or `MTP B=2`) outruns plain
            // batched decode, so fill speculative slots without yielding to plain mode.
            (active_mtp + fit_waiting).min(active_cap)
        } else {
            (active_mtp + fit_waiting).min(sched.cfg.max_num_seqs)
        };
        let open_slots = active_cap.saturating_sub(active_mtp);
        let front_plain_fits = fit_waiting > 0;
        let check_waiting = open_slots.min(fit_waiting);
        let should_yield = front_plain_fits
            && (desired_active > slot_limit
                || (check_waiting > 0
                    && (!engine.speculative.as_ref().is_some_and(|p| {
                        sched.waiting.iter().take(check_waiting).all(|w| {
                            is_waiting_mtp_batch_eligible(
                                p,
                                mtp_batch_slots,
                                w,
                                &requests[&w.req_id],
                            )
                        }) && !(0..check_waiting).any(|idx| {
                            let w = &sched.waiting[idx];
                            waiting_needs_plain_for_unwarmed_long_radix(
                                engine,
                                p,
                                &mut sched.radix,
                                w,
                            )
                        })
                    }) || !(0..check_waiting).all(|idx| {
                        let wid = sched.waiting[idx].req_id;
                        requests
                            .get_mut(&wid)
                            .unwrap()
                            .sampler
                            .materialize_pending_constraint()
                            .is_ok()
                    }))));
        if should_yield {
            // Yield immediately even when some slots are still mid-prefill: completed slots
            // flush their proposer memo via `finish_mtp_batch_slot`, while mid-prefill slots
            // reset only the proposer slot and continue target prefill seamlessly in `step_plain`
            // (avoiding serializing an entire `B=8` prefill burst behind `step_mtp_batch`).
            if let Some(mut proposer) = engine.speculative.take() {
                for (slot_idx, slot_entry) in mtp_batch_slots.iter_mut().enumerate() {
                    if let Some((id, mut pending)) = slot_entry.take() {
                        let prefill_done = sched
                            .active
                            .iter()
                            .find(|s| s.req_id == id)
                            .is_none_or(|s| s.is_prefill_complete());
                        if prefill_done {
                            let _ = proposer.finish_mtp_batch_slot(engine, slot_idx, &mut pending);
                        } else {
                            let _ = proposer.reset_mtp_batch_slot(slot_idx);
                        }
                        if let Some(seq) = sched.active.iter_mut().find(|s| s.req_id == id) {
                            seq.custom_prefill = false;
                        }
                    }
                }
                engine.speculative = Some(proposer);
            }
        } else if open_slots > 0 && engine.speculative.is_some() {
            let mut proposer = engine.speculative.take().unwrap();
            admit_into_mtp_batch_slots(engine, &mut proposer, sched, requests, mtp_batch_slots);
            engine.speculative = Some(proposer);
        }
    }
}

/// Mid-flight plain→MTP promotion is only worthwhile when the *offered* load
/// (active + waiting) fits the speculative slot budget. Under a saturated burst
/// (e.g. C=16 against an 8-slot MTP pool) promoting mid-decode bounces the batch
/// between plain and speculative modes and re-prefills GDN state on every switch,
/// which is strictly slower than staying in the wide plain batch. Small offered
/// loads (the B=4 SWE-bench handoff case) still promote.
fn promotion_fits_offered_load(active: usize, waiting: usize, slot_limit: usize) -> bool {
    active > 0 && active.saturating_add(waiting) <= slot_limit
}

fn try_promote_plain_active_to_mtp_batch(
    engine: &mut Qwen3_5Engine,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    mtp_batch_slots: &mut MtpBatchSlots,
) {
    if sched.active.is_empty()
        || engine.cfg.uses_tiered_moe()
        || engine.speculative.is_none()
        || sched.cfg.max_num_seqs < 2
    {
        return;
    }
    // Cheap offered-load gate before any slot-layout adaptation: a saturated
    // plain batch must not be pulled back into speculative mode. Use the stable
    // maximum slot budget so a transient page-pressure shrink cannot latch
    // promotion off for a later small handoff.
    {
        let proposer = engine.speculative.as_ref().unwrap();
        let slot_limit =
            max_spec_batch_limit(sched.cfg.max_num_seqs, proposer, engine.cfg.num_experts);
        if !promotion_fits_offered_load(sched.active.len(), sched.waiting.len(), slot_limit) {
            return;
        }
    }
    let Some(mut proposer) = engine.speculative.take() else {
        return;
    };
    let active_prompts: Vec<&[i32]> = sched
        .active
        .iter()
        .map(|s| s.radix_state.token_ids.as_slice())
        .collect();
    if !proposer
        .adapt_mtp_batch_slot_layout(engine, mtp_batch_slots, &[], &active_prompts)
        .unwrap_or(false)
    {
        engine.speculative = Some(proposer);
        return;
    }
    let slot_limit = effective_spec_batch_limit(
        sched.cfg.max_num_seqs,
        &proposer,
        engine.cfg.num_experts,
        engine.cfg.uses_tiered_moe(),
    );
    let active_count = sched.active.len();
    // Re-check offered load against the post-adapt *effective* slot limit so a saturated
    // draft pool (which could not expand) does not re-promote and starve a waiting request
    // in a yield/re-promote oscillation loop.
    if !promotion_fits_offered_load(active_count, sched.waiting.len(), slot_limit) {
        engine.speculative = Some(proposer);
        return;
    }
    // Avoid bouncing into speculative batch mode if a plain-only waiting request would
    // immediately force a yield back to `step_plain`.
    if let Some(w0) = sched.waiting.front()
        && (w0.custom_prefill
            || w0.prefix_bidir_len.is_some()
            || !is_batched_mtp_eligible(&requests[&w0.req_id])
            || waiting_needs_plain_for_unwarmed_long_radix(engine, &proposer, &mut sched.radix, w0))
    {
        engine.speculative = Some(proposer);
        return;
    }

    let mut total_need_pages = 0usize;
    let mut active_needs = Vec::with_capacity(active_count);
    for (slot_idx, seq) in sched.active.iter().enumerate() {
        let Some(req) = requests.get_mut(&seq.req_id) else {
            engine.speculative = Some(proposer);
            return;
        };
        let committed_len = seq.radix_state.token_ids.len();
        let remaining_out = req
            .sampler
            .params
            .max_tokens
            .saturating_sub(seq.generated_tokens.len());
        let slot_cap = proposer.batch_slot_capacity_for(slot_idx);
        if !seq.is_prefill_complete()
            || seq.custom_prefill
            || seq.prefix_bidir_len.is_some()
            || seq.generated_tokens.is_empty()
            || committed_len == 0
            || remaining_out < 2
            || !is_batched_mtp_eligible(req)
            || req.sampler.materialize_pending_constraint().is_err()
            || !proposer.fits_mtp_batch_slot(slot_idx, committed_len)
            || !proposer.can_restore_for_prompt_with_cap(
                &seq.radix_state.token_ids,
                committed_len,
                slot_cap,
            )
        {
            engine.speculative = Some(proposer);
            return;
        }
        let need =
            mtp_batch_pages_needed(committed_len, remaining_out, req.reserved_pages, proposer.k);
        total_need_pages = total_need_pages.saturating_add(need);
        active_needs.push((seq.req_id, need));
    }
    if total_need_pages > engine.ranks[0].kv_pool.num_pages {
        engine.speculative = Some(proposer);
        return;
    }
    let was_batch_mode = proposer.is_mtp_batch_mode();
    if proposer.set_mtp_batch_mode(true).is_err() {
        engine.speculative = Some(proposer);
        return;
    }

    // Pre-assign distinct batch slots and validate per-slot capacity before mutating KV state.
    let mut planned_slots: Vec<(usize, u64, usize)> = Vec::with_capacity(active_count);
    let mut sim_occupied: [Option<()>; crate::mtp::MAX_PROPOSER_BATCH_SLOTS] =
        std::array::from_fn(|_| None);
    for (seq, &(_, need)) in sched.active.iter().zip(&active_needs) {
        let Some(slot_idx) =
            proposer.pick_free_mtp_batch_slot(&sim_occupied, &seq.radix_state.token_ids)
        else {
            if !was_batch_mode {
                let _ = proposer.set_mtp_batch_mode(false);
            }
            engine.speculative = Some(proposer);
            return;
        };
        if !proposer.fits_mtp_batch_slot(slot_idx, seq.radix_state.token_ids.len()) {
            if !was_batch_mode {
                let _ = proposer.set_mtp_batch_mode(false);
            }
            engine.speculative = Some(proposer);
            return;
        }
        sim_occupied[slot_idx] = Some(());
        planned_slots.push((slot_idx, seq.req_id, need));
    }

    let mut promoted_slots = Vec::with_capacity(active_count);
    let mut prev_reserved = Vec::with_capacity(active_count);
    let mut ok = true;
    for (seq, &(slot_idx, _, need)) in sched.active.iter().zip(&planned_slots) {
        if proposer
            .restore_mtp_batch_slot(engine, slot_idx, &seq.radix_state.token_ids)
            .is_err()
        {
            ok = false;
            break;
        }
        let req = requests.get_mut(&seq.req_id).unwrap();
        prev_reserved.push((seq.req_id, req.reserved_pages));
        req.reserved_pages = need;
        mtp_batch_slots[slot_idx] = Some((seq.req_id, Vec::new()));
        promoted_slots.push((slot_idx, seq.req_id));
    }

    if !ok {
        for (slot_idx, _) in promoted_slots {
            mtp_batch_slots[slot_idx] = None;
            if was_batch_mode {
                let _ = proposer.reset_mtp_batch_slot(slot_idx);
            }
        }
        for (req_id, old_res) in prev_reserved {
            if let Some(req) = requests.get_mut(&req_id) {
                req.reserved_pages = old_res;
            }
        }
        if !was_batch_mode {
            let _ = proposer.set_mtp_batch_mode(false);
            let _ = proposer.reset();
        }
        engine.speculative = Some(proposer);
        return;
    }

    for (_, req_id) in promoted_slots {
        proposer.discard_plain_memo(req_id);
    }
    if !sched.waiting.is_empty() {
        admit_into_mtp_batch_slots(engine, &mut proposer, sched, requests, mtp_batch_slots);
    }
    engine.speculative = Some(proposer);
}

fn admit_single_speculative_request(
    engine: &mut Qwen3_5Engine,
    proposer: &mut crate::proposer::NativeProposer,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    speculative_id: &mut Option<u64>,
    mtp_batch_slots: &mut MtpBatchSlots,
) {
    let id = sched.waiting[0].req_id;
    let p = &sched.waiting[0];
    let prev_lora = sched.radix.active_lora_id;
    sched.radix.active_lora_id = p.lora_id;
    let pre_radix_matched = if p.radix_key_tokens.len() > 1 {
        sched
            .radix
            .peek_matched_tokens(&p.radix_key_tokens[..p.radix_key_tokens.len() - 1])
    } else {
        0
    };
    sched.radix.active_lora_id = prev_lora;
    if pre_radix_matched >= 2048
        && proposer.has_warm_resident_mtp_slot_for(
            &p.radix_key_tokens[..pre_radix_matched],
            p.prompt_tokens.len(),
        )
    {
        admit_into_mtp_batch_slots(engine, proposer, sched, requests, mtp_batch_slots);
        return;
    }
    let init_need = requests[&id]
        .reserved_pages
        .max((p.prompt_tokens.len() + p.max_new_tokens.max(1).min(proposer.k + 1)).div_ceil(16));
    if proposer
        .fits_single_slot_capacity(p.prompt_tokens.len(), p.max_new_tokens)
        .is_none()
        || init_need > engine.ranks[0].kv_pool.num_pages
    {
        return;
    }
    if engine.dp_prefix_pool.is_some()
        && p.prefix_bidir_len.is_none()
        && p.radix_key_tokens.len() > 1
    {
        let lookup_len = p.radix_key_tokens.len() - 1;
        let lora_id = p.lora_id;
        let key_tokens = p.radix_key_tokens[..lookup_len].to_vec();
        if let Some(entry) =
            engine.try_hydrate_waiting_from_shared_pool(&mut sched.radix, lora_id, &key_tokens)
            && let Some(feats) = &entry.proposer_features
        {
            proposer.import_shared_memo_features(&entry.token_ids, feats);
        }
    }
    let prev_lora = sched.radix.active_lora_id;
    sched.radix.active_lora_id = p.lora_id;
    let radix_matched = if p.radix_key_tokens.len() > 1 {
        sched
            .radix
            .peek_matched_tokens(&p.radix_key_tokens[..p.radix_key_tokens.len() - 1])
    } else {
        0
    };
    sched.radix.active_lora_id = prev_lora;
    let skip_spec_for_warm_radix = radix_matched >= 2048
        && !proposer.can_restore_after_exiting_batch_mode(
            &p.radix_key_tokens[..radix_matched],
            p.prompt_tokens.len(),
        );
    if skip_spec_for_warm_radix {
        return;
    }
    let _ = proposer.set_mtp_batch_mode(false);
    requests.get_mut(&id).unwrap().reserved_pages = init_need;
    let saved_max = sched.cfg.max_num_seqs;
    sched.cfg.max_num_seqs = 1;
    sched.admit_waiting_with_filter(
        |r| engine.alloc_three_state_slots_from(r),
        |_, prompt, matched| proposer.can_restore_prefix(&prompt[..matched], prompt.len()),
    );
    sched.cfg.max_num_seqs = saved_max;
    record_admissions(sched, requests);
    if let Some(seq) = sched.active.first_mut() {
        match proposer.restore_prefix(engine, &seq.radix_key_tokens[..seq.cached_prefix_tokens]) {
            Ok(()) => {
                *speculative_id = Some(id);
                seq.custom_prefill = true;
            }
            Err(e) => {
                let r = requests.remove(&id).unwrap();
                notify_request_error(r, WorkerError::Cuda(e));
                let cancelled = sched.cancel_request(id);
                release(engine, &mut sched.radix, cancelled);
                proposer.abort_scheduled();
            }
        }
    }
}

fn admit_requests(
    engine: &mut Qwen3_5Engine,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    speculation: &mut SpeculativeLoopState,
) {
    let SpeculativeLoopState {
        speculative_id,
        mtp_batch_slots,
        ..
    } = speculation;
    // If `step_plain` drained its plain-only request(s) (e.g. `logprobs` or a `B > 4` burst)
    // and all remaining active decode sequences are spec-eligible with warm `plain_memos`,
    // promote them mid-flight back into batched speculation without waiting for an idle drain.
    if speculative_id.is_none()
        && mtp_batch_slots.iter().all(|s| s.is_none())
        && !sched.active.is_empty()
    {
        try_promote_plain_active_to_mtp_batch(engine, sched, requests, mtp_batch_slots);
    }
    // Single-slot speculation handles `target_batch == 1` (`MTP` or `DFlash2`).
    // Batched multi-slot MTP handles `target_batch` in `2..=4` regardless of deeper queue depth.
    if speculative_id.is_none() && mtp_batch_slots.iter().all(|s| s.is_none()) {
        let raw_target_batch = sched.waiting.len().min(sched.cfg.max_num_seqs);
        let proposer_k = engine.speculative.as_ref().map_or(3, |p| p.k);
        let mut fit_pages = 0usize;
        let mut fit_count = 0usize;
        let first_waiting_prefix = sched
            .waiting
            .front()
            .filter(|w| w.prefix_bidir_len.is_none() && w.radix_key_tokens.len() > 1)
            .map(|w| {
                let prev_lora = sched.radix.active_lora_id;
                sched.radix.active_lora_id = w.lora_id;
                let matched = sched
                    .radix
                    .peek_matched_tokens(&w.radix_key_tokens[..w.radix_key_tokens.len() - 1]);
                sched.radix.active_lora_id = prev_lora;
                (w.lora_id, w.radix_key_tokens[..matched].to_vec())
            })
            .filter(|(_, pfx)| !pfx.is_empty());
        for w in sched.waiting.iter().take(raw_target_batch) {
            let need = mtp_batch_pages_needed(
                w.prompt_tokens.len(),
                w.max_new_tokens,
                requests[&w.req_id].reserved_pages,
                proposer_k,
            );
            // Subsequent waiting requests that share the same warm radix prefix as the
            // first waiting request reuse those CoW KV pages rather than allocating fresh copies.
            let shared_pages = if fit_count > 0
                && w.prefix_bidir_len.is_none()
                && let Some((first_lora, ref first_pfx)) = first_waiting_prefix
                && w.lora_id == first_lora
            {
                let lcp = first_pfx
                    .iter()
                    .zip(&w.radix_key_tokens)
                    .take_while(|(a, b)| a == b)
                    .count();
                lcp / 16
            } else {
                0
            };
            let incremental = need.saturating_sub(shared_pages);
            if fit_count > 0 && fit_pages + incremental > engine.ranks[0].kv_pool.num_pages {
                break;
            }
            fit_pages += incremental;
            fit_count += 1;
        }
        let target_batch = fit_count;
        if sched.active.is_empty()
            && target_batch >= 1
            && !engine.cfg.uses_tiered_moe()
            && engine.speculative.as_ref().is_some_and(|p| {
                target_batch
                    <= max_spec_batch_limit(sched.cfg.max_num_seqs, p, engine.cfg.num_experts)
                    && sched.waiting.iter().take(target_batch).all(|w| {
                        !w.custom_prefill
                            && w.prefix_bidir_len.is_none()
                            && is_batched_mtp_eligible(&requests[&w.req_id])
                    })
            })
            && let Some(mut proposer) = engine.speculative.take()
        {
            let waiting_prompts: Vec<&[i32]> = sched
                .waiting
                .iter()
                .take(target_batch)
                .map(|w| w.radix_key_tokens.as_slice())
                .collect();
            let active_slot_lens = [0usize; crate::mtp::MAX_PROPOSER_BATCH_SLOTS];
            let _ = proposer.adapt_mtp_batch_slot_layout(
                engine,
                mtp_batch_slots,
                &active_slot_lens,
                &waiting_prompts,
            );
            engine.speculative = Some(proposer);
        }
        let batch_slot_limit = engine.speculative.as_ref().map_or(0, |p| {
            effective_spec_batch_limit(
                sched.cfg.max_num_seqs,
                p,
                engine.cfg.num_experts,
                engine.cfg.uses_tiered_moe(),
            )
        });
        // On tiered-MoE, MTP batches up to `batch_slot_limit` (2) while plain decode can batch up
        // to `plain_active_batch_limit` (4). Clamp the speculative admission target to
        // `batch_slot_limit` so a 3–4 request burst still enters batched MTP (or single-slot MTP
        // when `batch_slot_limit == 1`) instead of silently dropping speculation for plain decode.
        let spec_target_batch = if engine.cfg.uses_tiered_moe() {
            target_batch.min(batch_slot_limit)
        } else {
            target_batch
        };
        // Use multi-slot speculation by default whenever the server allows concurrent slots
        // (`max_num_seqs >= 2`), even for `target_batch == 1`, so alternating sequential
        // sessions (e.g. Claude Code main turns + background classifier calls) stay warm in
        // separate proposer slots instead of evicting each other. `--max-num-seqs 1` and
        // tiered-MoE keep single-slot mode for full pooled ring depth.
        let prefer_batch_mode = engine.speculative.as_ref().is_some_and(|p| {
            spec_target_batch >= 1
                && spec_target_batch <= batch_slot_limit
                && (spec_target_batch >= 2
                    || p.is_mtp_batch_mode()
                    || (sched.cfg.max_num_seqs >= 2 && !engine.cfg.uses_tiered_moe()))
                && sched.waiting.iter().take(spec_target_batch).all(|w| {
                    is_waiting_mtp_batch_eligible(p, mtp_batch_slots, w, &requests[&w.req_id])
                })
                && !(0..spec_target_batch).any(|idx| {
                    let w = &sched.waiting[idx];
                    waiting_needs_plain_for_unwarmed_long_radix(engine, p, &mut sched.radix, w)
                })
        }) && (0..spec_target_batch).all(|idx| {
            let wid = sched.waiting[idx].req_id;
            requests
                .get_mut(&wid)
                .unwrap()
                .sampler
                .materialize_pending_constraint()
                .is_ok()
        });
        if sched.active.is_empty() && prefer_batch_mode {
            let mut proposer = engine.speculative.take().unwrap();
            let first_two_pages: usize = sched
                .waiting
                .iter()
                .take(spec_target_batch.min(2))
                .enumerate()
                .map(|(idx, w)| {
                    let need = mtp_batch_pages_needed(
                        w.prompt_tokens.len(),
                        w.max_new_tokens,
                        requests[&w.req_id].reserved_pages,
                        proposer.k,
                    );
                    let shared = if idx > 0
                        && w.prefix_bidir_len.is_none()
                        && let Some((first_lora, ref first_pfx)) = first_waiting_prefix
                        && w.lora_id == first_lora
                    {
                        first_pfx
                            .iter()
                            .zip(&w.radix_key_tokens)
                            .take_while(|(a, b)| a == b)
                            .count()
                            / 16
                    } else {
                        0
                    };
                    need.saturating_sub(shared)
                })
                .sum();
            if first_two_pages <= engine.ranks[0].kv_pool.num_pages
                && proposer.set_mtp_batch_mode(true).is_ok()
            {
                admit_into_mtp_batch_slots(engine, &mut proposer, sched, requests, mtp_batch_slots);
            }
            engine.speculative = Some(proposer);
        } else if sched.active.is_empty()
            && spec_target_batch == 1
            && !sched.waiting[0].custom_prefill
            && sched.waiting[0].prefix_bidir_len.is_none()
            && requests[&sched.waiting[0].req_id].decision_tap.is_none()
            && requests[&sched.waiting[0].req_id].sampler.params.max_tokens > 0
            && engine.speculative.is_some()
        {
            let mut proposer = engine.speculative.take().unwrap();
            admit_single_speculative_request(
                engine,
                &mut proposer,
                sched,
                requests,
                speculative_id,
                mtp_batch_slots,
            );
            engine.speculative = Some(proposer);
        }
        if speculative_id.is_none() && mtp_batch_slots.iter().all(|s| s.is_none()) {
            let limit =
                plain_active_batch_limit(engine.cfg.uses_tiered_moe(), sched.cfg.max_num_seqs);
            while sched.active.len() < limit {
                let Some(waiting) = sched.waiting.front() else {
                    break;
                };
                let pages = requests[&waiting.req_id].reserved_pages;
                let active_committed = committed_active_kv_pages(sched, requests);
                let incremental_pages = incremental_waiting_kv_pages(
                    &mut sched.radix,
                    &waiting.radix_key_tokens,
                    waiting.lora_id,
                    waiting.prefix_bidir_len.is_some(),
                    pages,
                    |_| true,
                );
                if active_committed + incremental_pages > engine.ranks[0].kv_pool.num_pages {
                    break;
                }
                if engine.dp_prefix_pool.is_some()
                    && waiting.prefix_bidir_len.is_none()
                    && waiting.radix_key_tokens.len() > 1
                {
                    let lookup_len = waiting.radix_key_tokens.len() - 1;
                    let lora_id = waiting.lora_id;
                    let key_tokens = waiting.radix_key_tokens[..lookup_len].to_vec();
                    if let Some(entry) = engine.try_hydrate_waiting_from_shared_pool(
                        &mut sched.radix,
                        lora_id,
                        &key_tokens,
                    ) && let Some(feats) = &entry.proposer_features
                        && let Some(proposer) = engine.speculative.as_mut()
                    {
                        proposer.import_shared_memo_features(&entry.token_ids, feats);
                    }
                }
                let before = sched.active.len();
                // Admit exactly one request so its complete budget is reserved before
                // considering the next. Existing requests can never lose capacity.
                sched.cfg.max_num_seqs = before + 1;
                sched.admit_waiting_by_shareability(|r, unshareable| {
                    if unshareable {
                        engine.alloc_state_slot_from(r).map(|s0| (s0, [-1, -1]))
                    } else {
                        engine.alloc_three_state_slots_from(r)
                    }
                });
                record_admissions(sched, requests);
                sched.cfg.max_num_seqs = limit;
                if sched.active.len() == before {
                    break;
                }
            }
        }
    }
}

pub(super) fn record_admissions(sched: &SchedulerV1, requests: &HashMap<u64, Request>) {
    for seq in &sched.active {
        let request = &requests[&seq.req_id];
        request.cache_lookup.get_or_init(|| {
            // Publish HTTP usage and engine metrics from the same admission, even
            // if speculation setup fails before the first capacity/decode tick.
            request
                .cached_tokens
                .store(seq.cached_prefix_tokens as u64, Ordering::Release);
            if let Some(life) = &request.lifecycle {
                life.scheduled(seq.cached_prefix_tokens);
            }
            seq.cache_lookup
        });
    }
}

fn reserve_request_capacity(
    engine: &mut Qwen3_5Engine,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    speculation: &mut SpeculativeLoopState,
    stats: &WorkerStats,
) {
    let SpeculativeLoopState {
        speculative_id,
        pending_ingest,
        mtp_batch_slots,
        ..
    } = speculation;
    if sched.active.is_empty() && !sched.waiting.is_empty() {
        // Admission failed with no active work that could release state slots.
        let ids: Vec<_> = sched.waiting.iter().map(|w| w.req_id).collect();
        for id in ids {
            sched.cancel_request(id);
            if let Some(r) = requests.remove(&id) {
                notify_request_error(r, WorkerError::overload("state pool exhausted"));
            }
        }
    }
    stats
        .peak_active
        .fetch_max(sched.active.len() as u64, Ordering::Relaxed);
    const KV_DECODE_SLAB_TOKENS: usize = 128;
    let step_tokens = engine.speculative.as_ref().map_or(1, |p| p.k + 1);
    let mut failed = Vec::new();
    // Pass 1: reserve the strict minimum physical pages required for the next step across
    // all active sequences first so no sequence's 128-token lookahead slab can starve a peer.
    for idx in 0..sched.active.len() {
        if sched.active[idx].finished {
            continue;
        }
        let id = sched.active[idx].req_id;
        let prompt_len = sched.active[idx].prompt_tokens.len();
        let max_new = sched.active[idx].max_new_tokens;
        let total_cap_pages = (prompt_len + max_new.max(1)).div_ceil(16);
        let is_prefill_done = sched.active[idx].is_prefill_complete();
        let generated_len = sched.active[idx].generated_tokens.len();
        let min_pages = if is_prefill_done {
            let cur_tokens = prompt_len + generated_len;
            (cur_tokens + step_tokens).div_ceil(16).min(total_cap_pages)
        } else {
            (prompt_len + 1).div_ceil(16).min(total_cap_pages)
        };
        if engine.reserve_kv_pages_from(
            &mut sched.radix,
            &mut sched.active[idx].radix_state.kv_pages,
            min_pages,
        ) {
            let resident = sched.active[idx].radix_state.kv_pages.len();
            let req = requests.get_mut(&id).unwrap();
            req.reserved_pages = req.reserved_pages.max(resident);
            sched.resolve_promoted_host_kv_pages();
        } else if is_prefill_done && generated_len > 0 {
            finish_soft_kv_limit(
                engine,
                sched,
                requests,
                speculative_id,
                pending_ingest,
                mtp_batch_slots,
                id,
            );
        } else {
            failed.push((id, WorkerError::overload("KV pool exhausted")));
        }
    }
    // Pass 2: opportunistically pre-allocate 128-token (8-page) decode slabs for remaining
    // active sequences without failing if free + evictable pages only covered `min_pages`.
    for idx in 0..sched.active.len() {
        if sched.active[idx].finished {
            continue;
        }
        let id = sched.active[idx].req_id;
        if failed.iter().any(|(fid, _)| *fid == id) {
            continue;
        }
        let prompt_len = sched.active[idx].prompt_tokens.len();
        let max_new = sched.active[idx].max_new_tokens;
        let total_cap_pages = (prompt_len + max_new.max(1)).div_ceil(16);
        let is_prefill_done = sched.active[idx].is_prefill_complete();
        let generated_len = sched.active[idx].generated_tokens.len();
        let slab_pages = if is_prefill_done {
            let cur_tokens = prompt_len + generated_len;
            (cur_tokens + step_tokens.max(KV_DECODE_SLAB_TOKENS))
                .div_ceil(16)
                .min(total_cap_pages)
        } else {
            (prompt_len + KV_DECODE_SLAB_TOKENS)
                .div_ceil(16)
                .min(total_cap_pages)
        };
        if engine.reserve_kv_pages_from(
            &mut sched.radix,
            &mut sched.active[idx].radix_state.kv_pages,
            slab_pages,
        ) {
            let resident = sched.active[idx].radix_state.kv_pages.len();
            let req = requests.get_mut(&id).unwrap();
            req.reserved_pages = req.reserved_pages.max(resident);
        }
    }
    cancel_kv_exhausted_requests(
        engine,
        sched,
        requests,
        speculative_id,
        pending_ingest,
        mtp_batch_slots,
        failed,
    );
}

#[allow(clippy::too_many_arguments)]
fn finish_soft_kv_limit(
    engine: &mut Qwen3_5Engine,
    sched: &mut SchedulerV1,
    requests: &HashMap<u64, Request>,
    speculative_id: &mut Option<u64>,
    pending_ingest: &mut Vec<i32>,
    mtp_batch_slots: &mut MtpBatchSlots,
    id: u64,
) {
    requests[&id].hit_limit.store(true, Ordering::Release);
    if *speculative_id == Some(id) {
        if let Some(p) = &mut engine.speculative {
            p.abort_scheduled();
        }
        *speculative_id = None;
        pending_ingest.clear();
    }
    for (slot_idx, slot_entry) in mtp_batch_slots.iter_mut().enumerate() {
        if slot_entry.as_ref().is_some_and(|(sid, _)| *sid == id) {
            *slot_entry = None;
            if let Some(p) = &mut engine.speculative {
                let _ = p.reset_mtp_batch_slot(slot_idx);
            }
        }
    }
    if let Some(p) = &mut engine.speculative {
        p.finish_plain_memo(id);
    }
    finish_early(engine, sched, id);
}

fn cancel_kv_exhausted_requests(
    engine: &mut Qwen3_5Engine,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    speculative_id: &mut Option<u64>,
    pending_ingest: &mut Vec<i32>,
    mtp_batch_slots: &mut MtpBatchSlots,
    failed: Vec<(u64, WorkerError)>,
) {
    for (id, error) in failed {
        if let Some(r) = requests.remove(&id) {
            notify_request_error(r, error);
        }
        if let Some(p) = &mut engine.speculative {
            p.discard_plain_memo(id);
        }
        let cancelled = sched.cancel_request(id);
        release(engine, &mut sched.radix, cancelled);
        if *speculative_id == Some(id) {
            engine.speculative.as_mut().unwrap().abort_scheduled();
            *speculative_id = None;
            pending_ingest.clear();
        }
        for (slot_idx, slot_entry) in mtp_batch_slots.iter_mut().enumerate() {
            if slot_entry.as_ref().is_some_and(|(sid, _)| *sid == id) {
                *slot_entry = None;
                if let Some(p) = &mut engine.speculative {
                    let _ = p.reset_mtp_batch_slot(slot_idx);
                }
            }
        }
    }
}

/// `None` means a request-local constraint failure: restore the radix and continue
/// the loop without batch error handling, tick stats, or finished-event publication.
fn step_single_speculation(
    engine: &mut Qwen3_5Engine,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    speculation: &mut SpeculativeLoopState,
    id: u64,
    stats: &WorkerStats,
) -> Option<Result<(), WorkerError>> {
    let SpeculativeLoopState {
        speculative_id,
        pending_ingest,
        ..
    } = speculation;
    let mut proposer = engine.speculative.take().unwrap();
    let seq = sched.active.iter_mut().find(|s| s.req_id == id).unwrap();
    let r = requests.get_mut(&id).unwrap();
    let gpu = !r
        .sampler
        .params
        .is_plain_greedy(r.sampler.constraint.is_some());
    if let Err(err) = r.sampler.materialize_pending_constraint() {
        proposer.abort_scheduled();
        engine.speculative = Some(proposer);
        fail_request(
            engine,
            sched,
            requests,
            id,
            WorkerError::invalid_request(err),
        );
        *speculative_id = None;
        pending_ingest.clear();
        return None;
    }
    let prefilled_before = seq.prefilled_tokens;
    let result = if !seq.is_prefill_complete() {
        proposer
            .step_scheduled_prefill_chunk(
                engine,
                &mut sched.radix,
                seq,
                &mut r.sampler,
                gpu,
                sched.cfg.chunk_prefill_size,
            )
            .map(|token| token.into_iter().collect::<Vec<_>>())
    } else {
        proposer
            .step_scheduled_verify_round(
                engine,
                &mut sched.radix,
                seq,
                pending_ingest,
                &mut r.sampler,
                gpu,
            )
            .map(|(tokens, lps)| {
                stats.telemetry.speculation(
                    1,
                    proposer.last_verified_draft_tokens as u64,
                    proposer.last_accepted.last().copied().unwrap_or(0) as u64,
                );
                stats.verify_rounds.fetch_add(1, Ordering::Relaxed);
                stats.accepted_drafts.fetch_add(
                    proposer.last_accepted.last().copied().unwrap_or(0) as u64,
                    Ordering::Relaxed,
                );
                tokens
                    .into_iter()
                    .enumerate()
                    .map(|(i, t)| (t, lps.get(i).cloned()))
                    .collect()
            })
    };
    r.computed(seq.prefilled_tokens - prefilled_before);
    let result = result.and_then(|tokens| {
        for (token, lp) in tokens {
            emit(r, token, lp);
        }
        if seq.finished {
            proposer.finish_scheduled(engine, pending_ingest)?;
        }
        Ok(())
    });
    engine.speculative = Some(proposer);
    if seq.finished {
        finish_early(engine, sched, id);
        *speculative_id = None;
    }
    Some(result.map_err(WorkerError::Cuda))
}

fn step_mtp_batch_prefill_chunk(
    engine: &mut Qwen3_5Engine,
    proposer: &mut crate::proposer::NativeProposer,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    mtp_batch_slots: &mut MtpBatchSlots,
    slot_idx: usize,
    id: u64,
) -> Result<bool, WorkerError> {
    let seq = sched.active.iter_mut().find(|s| s.req_id == id).unwrap();
    let r = requests.get_mut(&id).unwrap();
    let gpu = !r
        .sampler
        .params
        .is_plain_greedy(r.sampler.constraint.is_some());
    let prefilled_before = seq.prefilled_tokens;
    let step = proposer
        .select_mtp_batch_slot(slot_idx)
        .and_then(|()| {
            proposer.step_scheduled_prefill_chunk(
                engine,
                &mut sched.radix,
                seq,
                &mut r.sampler,
                gpu,
                sched.cfg.chunk_prefill_size,
            )
        })
        .map_err(WorkerError::Cuda);
    r.computed(seq.prefilled_tokens - prefilled_before);
    match step {
        Ok(token) => {
            if let Some((tok, lp)) = token {
                emit(r, tok, lp);
            }
            let still_prefilling = !seq.is_prefill_complete() && !seq.finished;
            if seq.finished {
                let finish_res = proposer.finish_mtp_batch_slot(engine, slot_idx, &mut Vec::new());
                if finish_res.is_err() {
                    let _ = proposer.reset_mtp_batch_slot(slot_idx);
                }
                mtp_batch_slots[slot_idx] = None;
                crate::engine_worker::finish_early_with_proposer(engine, sched, id, Some(proposer));
                finish_res.map_err(WorkerError::Cuda)?;
            }
            Ok(still_prefilling)
        }
        Err(e) => Err(e),
    }
}

fn step_mtp_batch_verify_round(
    engine: &mut Qwen3_5Engine,
    proposer: &mut crate::proposer::NativeProposer,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    mtp_batch_slots: &mut MtpBatchSlots,
    slot_map: &[(usize, u64)],
    stats: &WorkerStats,
) -> Result<(), WorkerError> {
    let mut pulled: Vec<(usize, u64, Vec<i32>, Request)> = Vec::with_capacity(slot_map.len());
    for &(slot_idx, id) in slot_map {
        let (_, pending_vec) = mtp_batch_slots[slot_idx].take().unwrap();
        let req = requests.remove(&id).unwrap();
        pulled.push((slot_idx, id, pending_vec, req));
    }
    let round_res = {
        let mut seq_refs: Vec<&mut crate::scheduler::SeqEntry> = sched
            .active
            .iter_mut()
            .filter(|s| pulled.iter().any(|(_, id, _, _)| *id == s.req_id))
            .collect();
        pulled.sort_by_key(|(_, id, _, _)| seq_refs.iter().position(|s| s.req_id == *id).unwrap());
        let mut items: Vec<(
            usize,
            &mut crate::scheduler::SeqEntry,
            &mut Vec<i32>,
            &mut crate::parser::SamplerV1,
        )> = seq_refs
            .iter_mut()
            .zip(pulled.iter_mut())
            .map(|(seq, (slot_idx, _, pending_vec, req))| {
                assert!(
                    !req.sampler.params.logprobs,
                    "batched MTP verify does not emit logprobs; admission must exclude logprobs"
                );
                (*slot_idx, &mut **seq, pending_vec, &mut req.sampler)
            })
            .collect();
        proposer.step_scheduled_batched_mtp_verify_round(engine, &mut sched.radix, &mut items)
    };
    match round_res {
        Ok(all_emitted) => {
            let n = all_emitted.len();
            stats.verify_rounds.fetch_add(n as u64, Ordering::Relaxed);
            let acc_sum: usize = proposer.last_accepted.iter().rev().take(n).copied().sum();
            stats.telemetry.speculation(
                n as u64,
                proposer.last_verified_draft_tokens as u64,
                acc_sum as u64,
            );
            stats
                .accepted_drafts
                .fetch_add(acc_sum as u64, Ordering::Relaxed);
            let mut finished_ids = Vec::new();
            let mut finish_err: Option<WorkerError> = None;
            for ((slot_idx, id, mut pending_vec, req), emitted) in
                pulled.into_iter().zip(all_emitted)
            {
                for tok in emitted {
                    emit(&req, tok, None);
                }
                let is_done = sched
                    .active
                    .iter()
                    .find(|s| s.req_id == id)
                    .is_some_and(|s| s.finished);
                requests.insert(id, req);
                if is_done {
                    if let Err(e) =
                        proposer.finish_mtp_batch_slot(engine, slot_idx, &mut pending_vec)
                    {
                        let _ = proposer.reset_mtp_batch_slot(slot_idx);
                        if finish_err.is_none() {
                            finish_err = Some(WorkerError::Cuda(e));
                        }
                    }
                    mtp_batch_slots[slot_idx] = None;
                    finished_ids.push(id);
                } else {
                    mtp_batch_slots[slot_idx] = Some((id, pending_vec));
                }
            }
            for id in finished_ids {
                finish_early(engine, sched, id);
            }
            match finish_err {
                Some(err) => Err(err),
                None => Ok(()),
            }
        }
        Err(e) => {
            for (slot_idx, id, pending_vec, req) in pulled {
                requests.insert(id, req);
                mtp_batch_slots[slot_idx] = Some((id, pending_vec));
            }
            Err(WorkerError::Cuda(e))
        }
    }
}

fn step_mtp_batch(
    engine: &mut Qwen3_5Engine,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    speculation: &mut SpeculativeLoopState,
    stats: &WorkerStats,
) -> Result<(), WorkerError> {
    let SpeculativeLoopState {
        mtp_batch_slots,
        interleave_decode_next,
        ..
    } = speculation;
    let mut proposer = engine.speculative.take().unwrap();
    let prefill_target = mtp_batch_slots
        .iter()
        .enumerate()
        .filter_map(|(slot_idx, entry)| entry.as_ref().map(|(id, _)| (slot_idx, *id)))
        .find(|(_, id)| {
            sched
                .active
                .iter()
                .any(|s| s.req_id == *id && !s.is_prefill_complete())
        });
    let decode_slots: Vec<(usize, u64)> = mtp_batch_slots
        .iter()
        .enumerate()
        .filter_map(|(slot_idx, entry)| entry.as_ref().map(|(id, _)| (slot_idx, *id)))
        .filter(|(_, id)| {
            sched
                .active
                .iter()
                .any(|s| s.req_id == *id && s.is_prefill_complete())
        })
        .collect();
    let res = match prefill_target {
        Some((slot_idx, id))
            if !(*interleave_decode_next
                && !decode_slots.is_empty()
                && decode_slots.iter().all(|&(d_slot, did)| {
                    sched
                        .active
                        .iter()
                        .find(|s| s.req_id == did)
                        .is_some_and(|s| {
                            proposer.fits_mtp_batch_slot(
                                d_slot,
                                s.prompt_tokens.len() + s.generated_tokens.len(),
                            )
                        })
                })) =>
        {
            let step = step_mtp_batch_prefill_chunk(
                engine,
                &mut proposer,
                sched,
                requests,
                mtp_batch_slots,
                slot_idx,
                id,
            );
            *interleave_decode_next = matches!(step, Ok(true)) && !decode_slots.is_empty();
            step.map(|_| ())
        }
        _ => {
            *interleave_decode_next = false;
            step_mtp_batch_verify_round(
                engine,
                &mut proposer,
                sched,
                requests,
                mtp_batch_slots,
                &decode_slots,
                stats,
            )
        }
    };
    engine.speculative = Some(proposer);
    res
}

fn abort_active_batch(
    engine: &mut Qwen3_5Engine,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    speculation: &mut SpeculativeLoopState,
    error: &WorkerError,
) {
    let SpeculativeLoopState {
        speculative_id,
        pending_ingest,
        mtp_batch_slots,
        ..
    } = speculation;
    // GPU errors invalidate this batch; abort private state rather than publishing it.
    let ids: Vec<_> = sched.active.iter().map(|s| s.req_id).collect();
    for id in ids {
        if let Some(mut r) = requests.remove(&id) {
            if let Some(tap) = r.decision_tap.take() {
                tap.fail(error.clone());
            }
            r.set_terminal(GenerationEvent::Error(error.clone()));
        }
        let cancelled = sched.cancel_request(id);
        release(engine, &mut sched.radix, cancelled);
    }
    if let Some(p) = &mut engine.speculative {
        p.clear_plain_memos();
        p.abort_scheduled();
        let _ = p.set_mtp_batch_mode(false);
    }
    *speculative_id = None;
    pending_ingest.clear();
    *mtp_batch_slots = std::array::from_fn(|_| None);
    speculation.interleave_decode_next = false;
}

fn complete_tick(
    engine: &Qwen3_5Engine,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    stats: &WorkerStats,
) {
    for (bucket, _) in engine.captured_decode_graph_keys() {
        stats
            .decode_bucket_mask
            .fetch_or(1 << bucket.trailing_zeros(), Ordering::Relaxed);
    }
    stats
        .telemetry
        .publish_decode_bucket_mask(stats.decode_bucket_mask.load(Ordering::Relaxed));
    stats.active.store(
        sched.active.iter().filter(|s| !s.finished).count() as u64,
        Ordering::Relaxed,
    );
    for seq in sched.take_finished() {
        if let Some(r) = requests.remove(&seq.req_id) {
            if r.cancelled.load(Ordering::Acquire) {
                // If output backpressure or disconnect cancelled the request on its final
                // step, do not publish `Finished` (which would disguise a dropped token as
                // a normal completion).
                stats.cancelled.fetch_add(1, Ordering::Relaxed);
            } else {
                stats.completed.fetch_add(1, Ordering::Relaxed);
                stats
                    .cached_tokens
                    .fetch_add(seq.cached_prefix_tokens as u64, Ordering::Relaxed);
                r.set_terminal(GenerationEvent::Finished {
                    cached_tokens: seq.cached_prefix_tokens,
                    generated_tokens: seq.generated_tokens.len(),
                    thinking_budget_exhausted: r.sampler.thinking_budget_exhausted(),
                });
            }
        }
    }
}

pub(super) fn emit(request: &Request, id: i32, logprobs: Option<StepLogprobs>) {
    // Prefill is complete as soon as the first generated token is produced.
    request.prefill_release.mark_done();
    // Engine output exists even if the bounded delivery channel rejects it.
    if let Some(life) = &request.lifecycle {
        life.token();
    }
    if request
        .output
        .try_send(GenerationEvent::Token { id, logprobs })
        .is_err()
    {
        request.cancelled.store(true, Ordering::Release);
    }
}

pub(super) fn fail_request(
    engine: &mut Qwen3_5Engine,
    sched: &mut SchedulerV1,
    requests: &mut HashMap<u64, Request>,
    id: u64,
    error: WorkerError,
) {
    if let Some(mut r) = requests.remove(&id) {
        if let Some(tap) = r.decision_tap.take() {
            tap.fail_and_recycle(engine, error.clone());
        }
        r.set_terminal(GenerationEvent::Error(error));
    }
    if let Some(p) = engine.speculative.as_mut() {
        p.discard_plain_memo(id);
    }
    let cancelled = sched.cancel_request(id);
    release(engine, &mut sched.radix, cancelled);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promotion_fits_offered_load_gates_saturated_bursts_but_keeps_small_handoffs() {
        // C=16 against an 8-slot MTP pool: offered load exceeds the budget, so the
        // plain batch must NOT be promoted mid-flight (regression 4b933f6).
        assert!(!promotion_fits_offered_load(16, 0, 8));
        assert!(!promotion_fits_offered_load(8, 8, 8));
        assert!(!promotion_fits_offered_load(6, 4, 8));
        // Saturated draft pool: 4 active long sessions + 1 short waiter against an effective
        // post-adapt limit of 4 must NOT re-promote (prevents yield/re-promote oscillation and
        // head-of-line starvation of the short waiter).
        assert!(!promotion_fits_offered_load(4, 1, 4));
        // Small offered load that fits the slots still promotes (B=4 SWE handoff).
        assert!(promotion_fits_offered_load(4, 0, 8));
        assert!(promotion_fits_offered_load(6, 2, 8));
        assert!(promotion_fits_offered_load(8, 0, 8));
        // Empty active set never promotes.
        assert!(!promotion_fits_offered_load(0, 4, 8));
    }

    #[test]
    fn mtp_batch_pages_needed_respects_reserved_and_proposer_cap() {
        // prompt_len=16, proposer_k=4, max_new=100 -> min_spec = ceil((16 + 5)/16) = 2
        assert_eq!(mtp_batch_pages_needed(16, 100, 1, 4), 2);
        // reserved_pages dominates when larger
        assert_eq!(mtp_batch_pages_needed(16, 100, 5, 4), 5);
        // max_new=0 clamps to 1 token
        assert_eq!(mtp_batch_pages_needed(15, 0, 1, 4), 1);
    }

    #[test]
    fn unwarmed_long_radix_decision_prevents_hol_starvation_while_preserving_l2_mtp_hits() {
        // Short local prefix (< 2048) never forces a yield out of MTP.
        assert!(!unwarmed_long_radix_decision(1024, false, None, true));

        // Deep local radix hit (>= 2048) WITH a restorable proposer memo stays in MTP.
        assert!(!unwarmed_long_radix_decision(4096, true, None, true));

        // Deep local radix hit (>= 2048) WITHOUT a proposer memo MUST yield to `step_plain`
        // so `admit_into_mtp_batch_slots` never strands the request at the head of `waiting`.
        assert!(unwarmed_long_radix_decision(4096, false, None, true));

        // Shared DP L2 pool hit (>= 2048) carrying `proposer_features = true` stays in MTP
        // because `admit_into_mtp_batch_slots` hydrates KV+GDN and imports the memo together.
        assert!(!unwarmed_long_radix_decision(
            0,
            true,
            Some((4096, true)),
            true,
        ));

        // Shared DP L2 pool hit (>= 2048) from a plain-mode run (`proposer_features = false`)
        // without a local memo yields to `step_plain` so hydration + plain_memo capture run.
        assert!(unwarmed_long_radix_decision(
            0,
            true,
            Some((4096, false)),
            false,
        ));
    }

    #[test]
    fn tiered_moe_batch_limits_match_cpu_bridge_verify_budget() {
        assert_eq!(plain_active_batch_limit(false, 16), 16);
        assert_eq!(plain_active_batch_limit(true, 16), 8);
        assert_eq!(plain_active_batch_limit(true, 4), 4);
        assert_eq!(tiered_moe_spec_batch_cap(true, 7), 1);
        assert_eq!(tiered_moe_spec_batch_cap(false, 3), 2);
        assert_eq!(tiered_moe_spec_batch_cap(false, 7), 1);
    }
}
