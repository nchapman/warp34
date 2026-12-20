//! Hybrid adaptive speculative draft-length controller.
//!
//! Combines two complementary mechanisms inspired by SGLang v0.5.23 and vLLM 0.34.0:
//! - **Option A (draft-side EMA + hysteresis, SGLang `adaptive_spec_params.py`)**:
//!   Per-batch-size-bucket exponential moving average of accepted drafts with hysteresis
//!   and periodic probing out of `k = 0` (plain decode). Controls whether to skip drafting
//!   entirely at high concurrency / sustained low acceptance, and selects active sequential
//!   steps (`0..=mtp_k`) for MTP.
//! - **Option B (verify-side cost model + survival probability, vLLM `adaptive_verification.py`)**:
//!   Tracks online exponentially-smoothed target verify latency `verify_ms[total_tokens]` and
//!   draft latency `draft_ms[batch_size]`, calibrates per-step draft confidences online against
//!   observed acceptance, and prunes draft tokens per round via
//!   `argmax(expected_accepted_tokens / round_ms)`. On MoE targets where verify cost scales
//!   steeply with `M`, this keeps long blocks on predictable code while aggressively trimming
//!   uncertain reasoning tokens before target verification.

use super::SpeculativeKind;

/// Maximum total verified tokens tracked directly in the online verify-latency table.
const MAX_TRACKED_VERIFY_TOKENS: usize = 256;
/// Maximum batch size tracked directly in the online draft-latency table.
const MAX_TRACKED_BATCH_SIZE: usize = 16;

/// Number of batch-size buckets for Option A (`B=1`, `B=2..=4`, `B=5..=8`, `B>=9`).
const NUM_BATCH_BUCKETS: usize = 4;

const ACCEPT_EMA_ALPHA: f64 = 0.20;
const LATENCY_EMA_ALPHA: f64 = 0.15;
/// Minimum predicted throughput gain required to prune a draft block below its full length.
const VERIFY_TRIM_MARGIN: f64 = 0.05;
/// Rounds between forced full-block rounds, keeping the reference shape's latency fresh across
/// context-length regime shifts even while pruning (bounded `1 / N` throughput cost).
const VERIFY_FULL_BLOCK_REFRESH_INTERVAL: u64 = 16;
const CALIBRATION_EMA_ALPHA: f64 = 0.12;
const CALIBRATION_MIN: f64 = 0.25;
const CALIBRATION_MAX: f64 = 1.35;

/// Per-batch-size-bucket EMA + hysteresis state (Option A).
#[derive(Clone, Debug)]
struct AdaptiveBatchSlot {
    candidate_steps: Vec<usize>,
    current_steps: usize,
    ema_accept_len: f64,
    down_hysteresis: f64,
    up_hysteresis: f64,
    warmup_batches: u64,
    update_interval: u64,
    zero_probe_interval: u64,
    batch_count: u64,
    zero_rounds: u64,
}

impl AdaptiveBatchSlot {
    fn new(
        candidate_steps: Vec<usize>,
        initial_steps: usize,
        down_hysteresis: f64,
        up_hysteresis: f64,
    ) -> Self {
        let clamped = candidate_steps
            .iter()
            .copied()
            .min_by_key(|&s| s.abs_diff(initial_steps))
            .unwrap_or(0);
        Self {
            candidate_steps,
            current_steps: clamped,
            ema_accept_len: -1.0,
            down_hysteresis,
            up_hysteresis,
            warmup_batches: 4,
            update_interval: 4,
            zero_probe_interval: 16,
            batch_count: 0,
            zero_rounds: 0,
        }
    }

    /// Draft step budget for the upcoming round (returns `0` to skip drafting,
    /// or periodically probes with the smallest positive tier out of `0`).
    fn draft_budget(&self) -> usize {
        if self.current_steps > 0 {
            return self.current_steps;
        }
        if self.zero_rounds >= self.zero_probe_interval {
            return self
                .candidate_steps
                .iter()
                .copied()
                .find(|&s| s > 0)
                .unwrap_or(0);
        }
        0
    }

    fn observe(&mut self, drafted: usize, accepted_avg: f64, spec_slower_than_plain: bool) {
        if drafted == 0 {
            self.zero_rounds = self.zero_rounds.saturating_add(1);
            return;
        }
        self.zero_rounds = 0;
        if self.ema_accept_len < 0.0 {
            self.ema_accept_len = accepted_avg;
        } else {
            self.ema_accept_len =
                (1.0 - ACCEPT_EMA_ALPHA) * self.ema_accept_len + ACCEPT_EMA_ALPHA * accepted_avg;
        }
        self.batch_count = self.batch_count.saturating_add(1);
        if self.batch_count <= self.warmup_batches {
            return;
        }
        if !(self.batch_count - self.warmup_batches).is_multiple_of(self.update_interval) {
            return;
        }
        self.recompute(spec_slower_than_plain);
    }

    fn recompute(&mut self, spec_slower_than_plain: bool) {
        let Some(mut idx) = self
            .candidate_steps
            .iter()
            .position(|&s| s == self.current_steps)
        else {
            return;
        };
        let old_idx = idx;

        // If we were at 0 and just completed a probe, step up if acceptance is worthwhile.
        if self.current_steps == 0 {
            if !spec_slower_than_plain && self.ema_accept_len > 0.5 + self.up_hysteresis {
                idx = (idx + 1).min(self.candidate_steps.len() - 1);
                self.current_steps = self.candidate_steps[idx];
            }
            return;
        }

        // Throughput safety override: if speculation is measurably slower than plain decode
        // (smoothed spec tok/s < 95% of measured plain tok/s), step down toward 0.
        if spec_slower_than_plain && idx > 0 {
            idx -= 1;
            self.current_steps = self.candidate_steps[idx];
            return;
        }

        while idx > 0 {
            let prev_step = self.candidate_steps[idx - 1];
            let drop_threshold = if prev_step == 0 {
                (0.35 + self.down_hysteresis).max(0.20)
            } else {
                (prev_step as f64 * 0.35 + 0.15 + self.down_hysteresis).max(0.25)
            };
            if self.ema_accept_len <= drop_threshold {
                idx -= 1;
            } else {
                break;
            }
        }

        if idx == old_idx {
            while idx + 1 < self.candidate_steps.len() {
                let cur_step = self.candidate_steps[idx];
                let rise_threshold = if cur_step == 0 {
                    0.50 + self.up_hysteresis
                } else {
                    cur_step as f64 * 0.40 + 0.25 + self.up_hysteresis
                };
                if self.ema_accept_len > rise_threshold {
                    idx += 1;
                } else {
                    break;
                }
            }
        }

        self.current_steps = self.candidate_steps[idx];
    }
}

/// Hybrid adaptive speculative draft controller.
#[derive(Clone, Debug)]
pub struct AdaptiveDraftController {
    enabled: bool,
    kind: SpeculativeKind,
    is_moe: bool,
    slots: [AdaptiveBatchSlot; NUM_BATCH_BUCKETS],
    /// Online EMA of target verify latency (ms) by total verified tokens (`1..=MAX`).
    /// `0.0` means not yet observed.
    verify_ms: Vec<f64>,
    verify_seen: Vec<u32>,
    verify_spike_streak: Vec<u8>,
    /// Online EMA of drafter latency (ms) by batch size (`1..=MAX_TRACKED_BATCH_SIZE`).
    draft_ms: [f64; MAX_TRACKED_BATCH_SIZE + 1],
    draft_seen: [u32; MAX_TRACKED_BATCH_SIZE + 1],
    draft_spike_streak: [u8; MAX_TRACKED_BATCH_SIZE + 1],
    /// Online calibration multiplier mapping raw draft top-1 confidence to expected
    /// target acceptance probability.
    prob_calibration: f64,
    rounds_observed: u64,
}

impl AdaptiveDraftController {
    pub fn new(enabled: bool, kind: SpeculativeKind, max_k: usize, is_moe: bool) -> Self {
        let make_candidates = |cap: usize| -> Vec<usize> {
            let cap = cap.min(max_k);
            let mut steps = vec![0];
            match kind {
                SpeculativeKind::Mtp => {
                    for s in 1..=cap {
                        steps.push(s);
                    }
                }
                SpeculativeKind::DFlash2 => {
                    // DFlash is a parallel block-diffusion drafter: one forward pass always
                    // produces all `cap` tokens at fixed cost. Option A only gates drafting
                    // on/off (`0` vs `cap`); Option B chooses the optimal verify prefix length.
                    if cap > 0 {
                        steps.push(cap);
                    }
                }
            }
            steps
        };

        let slots = [
            // B = 1: full range, conservative step-down so moderate-entropy workloads keep k=3
            AdaptiveBatchSlot::new(make_candidates(max_k), max_k, -0.10, 0.0),
            // B = 2..=4: full range for MTP, capped at 7 for DFlash
            AdaptiveBatchSlot::new(
                make_candidates(if kind == SpeculativeKind::DFlash2 {
                    max_k.min(7)
                } else {
                    max_k
                }),
                if kind == SpeculativeKind::DFlash2 {
                    max_k.min(7)
                } else {
                    max_k
                },
                -0.15,
                0.0,
            ),
            // B = 5..=8: tighter cap under medium concurrency
            {
                let mut slot = AdaptiveBatchSlot::new(
                    make_candidates(if kind == SpeculativeKind::DFlash2 {
                        max_k.min(4)
                    } else {
                        max_k.min(3)
                    }),
                    if kind == SpeculativeKind::DFlash2 {
                        max_k.min(4)
                    } else {
                        max_k.min(3)
                    },
                    0.0,
                    0.0,
                );
                if kind == SpeculativeKind::DFlash2 {
                    // Probing a full parallel DFlash2 batch pass every 16 plain rounds (~0.3s)
                    // wastes ~15% of throughput; space probes to 64 rounds (~1.1s).
                    slot.zero_probe_interval = 64;
                }
                slot
            },
            // B >= 9: conservative cap under high concurrency
            AdaptiveBatchSlot::new(make_candidates(max_k.min(2)), max_k.min(2), 0.0, 0.1),
        ];

        Self {
            enabled,
            kind,
            is_moe,
            slots,
            verify_ms: vec![0.0; MAX_TRACKED_VERIFY_TOKENS + 1],
            verify_seen: vec![0; MAX_TRACKED_VERIFY_TOKENS + 1],
            verify_spike_streak: vec![0; MAX_TRACKED_VERIFY_TOKENS + 1],
            draft_ms: [0.0; MAX_TRACKED_BATCH_SIZE + 1],
            draft_seen: [0; MAX_TRACKED_BATCH_SIZE + 1],
            draft_spike_streak: [0; MAX_TRACKED_BATCH_SIZE + 1],
            prob_calibration: 1.0,
            rounds_observed: 0,
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub fn is_moe(&self) -> bool {
        self.is_moe
    }

    #[inline]
    fn bucket_index(batch_size: usize) -> usize {
        match batch_size {
            0 | 1 => 0,
            2..=4 => 1,
            5..=8 => 2,
            _ => 3,
        }
    }

    /// Draft-side budget before running the drafter (Option A).
    /// - When disabled, returns `k_cap`.
    /// - Returns `0` when the batch-size bucket has gated off drafting (skipping drafter compute).
    /// - For sequential MTP, returns `slot.draft_budget().min(k_cap)`.
    /// - For parallel DFlash, returns `k_cap` whenever `slot.draft_budget() > 0` so the fixed
    ///   drafter CUDA Graph runs once and Option B prunes before target verification.
    pub fn draft_budget_for_batch(&self, batch_size: usize, k_cap: usize) -> usize {
        if !self.enabled || k_cap == 0 {
            return k_cap;
        }
        let slot = &self.slots[Self::bucket_index(batch_size)];
        // At high concurrency (`B >= 5`), DFlash2 runs a full parallel drafter pass
        // before verification and can be slower than plain batched decode on low-acceptance
        // bursts. Run 2 plain calibration rounds after the first 2 speculative rounds so
        // `verify_ms[batch_size]` captures the true steady-state plain CUDA Graph latency
        // instead of leaving `spec_slower_than_plain` permanently blind.
        if self.kind == SpeculativeKind::DFlash2
            && (5..=MAX_TRACKED_VERIFY_TOKENS).contains(&batch_size)
            && slot.batch_count >= 2
            && self.verify_seen[batch_size] < 2
        {
            return 0;
        }
        let budget = slot.draft_budget();
        if budget == 0 {
            return 0;
        }
        match self.kind {
            SpeculativeKind::Mtp => budget.min(k_cap),
            SpeculativeKind::DFlash2 => k_cap,
        }
    }

    /// Estimated target verify latency (ms) for `total_tokens` verified in one step.
    /// Uses the observed EMA when available, otherwise interpolates between nearest observed
    /// neighbors, or falls back to a smooth MoE / dense prior.
    pub fn estimated_verify_ms(&self, total_tokens: usize) -> f64 {
        let t = total_tokens.clamp(1, MAX_TRACKED_VERIFY_TOKENS);
        if self.verify_ms[t] > 0.0 {
            return self.verify_ms[t];
        }
        // Interpolate from nearest observed points below and above `t`.
        let lower = (1..t).rev().find(|&i| self.verify_ms[i] > 0.0);
        let upper = ((t + 1)..=MAX_TRACKED_VERIFY_TOKENS).find(|&i| self.verify_ms[i] > 0.0);
        match (lower, upper) {
            (Some(lo), Some(hi)) => {
                let frac = (t - lo) as f64 / (hi - lo) as f64;
                self.verify_ms[lo] + frac * (self.verify_ms[hi] - self.verify_ms[lo])
            }
            (Some(lo), None) => {
                let slope = self.marginal_token_slope_prior(self.verify_ms[lo], lo);
                self.verify_ms[lo] + slope * (t - lo) as f64
            }
            (None, Some(hi)) => {
                let slope = self.marginal_token_slope_prior(self.verify_ms[hi], hi);
                (self.verify_ms[hi] - slope * (hi - t) as f64).max(self.verify_ms[hi] * 0.35)
            }
            (None, None) => {
                // Smooth dimensionless prior before any observation arrives:
                // MoE verify grows ~8% per extra token (expert activation); dense Marlin M<=16
                // is weight-bandwidth bound (~0.6%/token until long-context attention dominates).
                let base = 1.0;
                let per_tok = if self.is_moe { 0.08 } else { 0.006 };
                base + per_tok * (t - 1) as f64
            }
        }
    }

    fn marginal_token_slope_prior(&self, ref_ms: f64, ref_tokens: usize) -> f64 {
        let frac = if self.is_moe { 0.08 } else { 0.006 };
        let base_est = ref_ms / (1.0 + frac * (ref_tokens.saturating_sub(1)) as f64);
        base_est * frac
    }

    fn estimated_draft_ms(&self, batch_size: usize) -> f64 {
        let b = batch_size.clamp(1, MAX_TRACKED_BATCH_SIZE);
        if self.draft_ms[b] > 0.0 {
            return self.draft_ms[b];
        }
        if self.draft_ms[1] > 0.0 {
            return self.draft_ms[1] * (1.0 + 0.15 * (b - 1) as f64);
        }
        // Dimensionless prior (~15% of base verify cost).
        0.15
    }

    /// Graph-friendly candidate `k` values for single-request verify pruning.
    /// Quantizing to a coarse ladder keeps the target `spec_verify_graphs` cache compact
    /// (avoiding repeated lazy CUDA Graph captures across all 1..=16 shapes) and
    /// concentrates online latency observations into fewer buckets.
    #[inline]
    fn is_single_verify_candidate(k: usize, max_len: usize) -> bool {
        k == max_len || matches!(k, 0 | 1 | 3 | 5 | 7 | 11 | 15)
    }

    /// Option B single-request verify-side pruning: returns optimal `k* in 0..=confs.len()`
    /// maximizing `expected_accepted_tokens(k) / (draft_ms + verify_ms(k + 1))`.
    pub fn choose_single_verify_len(&self, confs: &[f32]) -> usize {
        if !self.enabled || confs.is_empty() {
            return confs.len();
        }
        let max_len = confs.len();
        // Measure before pruning: the controller only observes shapes it verifies, so pricing the
        // full block by extrapolation lets a run lock into a mis-priced smaller `k` for its whole
        // duration. Until the full block has a measured latency, verify it.
        if !self.estimated_verify_ms_is_measured(max_len + 1) {
            return max_len;
        }
        let round = self.rounds_observed;
        if round % VERIFY_FULL_BLOCK_REFRESH_INTERVAL == VERIFY_FULL_BLOCK_REFRESH_INTERVAL - 1 {
            return max_len;
        }
        let draft_ms = self.estimated_draft_ms(1);
        // `prob_calibration` is learned in `observe_round` as a *sum-level* ratio
        // (actual accepted / raw survival sum), so it must scale the accumulated survival sum.
        // Folding it into each per-position factor instead compounds it as `cal^k`, which
        // under-predicts long blocks (cal 0.84 at k=7 predicts 3.64 vs 5.76 measured) and makes
        // the controller trim blocks whose verify cost is nearly flat.
        let mut survival = 1.0f64;
        let mut raw_sum = 0.0f64;
        let mut best_k = 0usize;
        let mut best_tps = 1.0 / (draft_ms + self.estimated_verify_ms(1));
        let mut full_tps = 0.0f64;

        for (idx, &raw_p) in confs.iter().enumerate() {
            let p = if raw_p.is_finite() {
                (raw_p as f64).clamp(0.0, 0.995)
            } else {
                0.0
            };
            survival *= p;
            raw_sum += survival;
            let k = idx + 1;
            if !Self::is_single_verify_candidate(k, max_len) {
                continue;
            }
            let expected = 1.0 + self.prob_calibration * raw_sum;
            let cost = draft_ms + self.estimated_verify_ms(k + 1);
            let tps = expected / cost.max(1e-6);
            if k == max_len {
                full_tps = tps;
            }
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        // Dead-band: the survival model and the latency curve are both estimates, and on a
        // weight-bandwidth-bound verify the cost of a longer block is nearly flat, so candidate
        // margins are often ~1%. Trimming on a margin smaller than the model's own error loses
        // real accepted tokens, so keep the full block unless pruning predicts a clear win.
        if best_k < max_len && full_tps > 0.0 && best_tps < full_tps * (1.0 + VERIFY_TRIM_MARGIN) {
            return max_len;
        }
        best_k.min(max_len)
    }

    /// Whether `total_tokens` has a measured steady-state latency (vs. a prior extrapolation).
    fn estimated_verify_ms_is_measured(&self, total_tokens: usize) -> bool {
        let t = total_tokens.clamp(1, MAX_TRACKED_VERIFY_TOKENS);
        self.verify_ms[t] > 0.0
    }

    /// Option B batched verify-side pruning (vLLM `AdaptiveVerificationManager` global ranking):
    /// given per-request step confidences, returns the optimal number of draft tokens to keep
    /// for each request so that total verified tokens maximize batch `tok/s`.
    pub fn choose_batch_verify_lens(&self, batch_confs: &[&[f32]]) -> Vec<usize> {
        let num_reqs = batch_confs.len();
        if !self.enabled || num_reqs == 0 {
            return batch_confs.iter().map(|c| c.len()).collect();
        }
        // Build globally ranked `(survival_prob, req_idx)` entries.
        // Because `p_cal in [0, 0.995]`, survival probability is monotonically non-increasing
        // within each request, so taking the top-`D` global slots automatically selects a
        // contiguous prefix `0..keep[r]` for every request `r`!
        let total_candidates: usize = batch_confs.iter().map(|c| c.len()).sum();
        if total_candidates == 0 {
            return vec![0; num_reqs];
        }
        // Mirror the single-request measure-before-prune and periodic full-block refresh rules
        // so batched pruning never locks into an unmeasured extrapolated shape.
        let full_verify_tokens = num_reqs + total_candidates;
        if !self.estimated_verify_ms_is_measured(full_verify_tokens)
            || self.rounds_observed % VERIFY_FULL_BLOCK_REFRESH_INTERVAL
                == VERIFY_FULL_BLOCK_REFRESH_INTERVAL - 1
        {
            return batch_confs.iter().map(|c| c.len()).collect();
        }
        let mut ranked: Vec<(f64, usize)> = Vec::with_capacity(total_candidates);
        for (req_idx, confs) in batch_confs.iter().enumerate() {
            let mut survival = 1.0f64;
            for &raw_p in *confs {
                // Rank on raw survival: calibration is a sum-level scale (see
                // `choose_single_verify_len`), and folding it in per position would both
                // compound it and distort the cross-request ranking against long prefixes.
                let p = if raw_p.is_finite() {
                    (raw_p as f64).clamp(0.0, 0.995)
                } else {
                    0.0
                };
                survival *= p;
                ranked.push((survival, req_idx));
            }
        }
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let draft_ms = self.estimated_draft_ms(num_reqs);
        let anchors = num_reqs as f64; // each request gets its anchor token
        let mut raw_sum = 0.0f64;
        let mut best_budget = 0usize;
        let mut best_tps = anchors / (draft_ms + self.estimated_verify_ms(num_reqs));
        let coarse_step = num_reqs.max(1);

        for (i, &(surv, _)) in ranked.iter().enumerate() {
            raw_sum += surv;
            let expected = anchors + self.prob_calibration * raw_sum;
            let budget = i + 1;
            // Quantize batched verify budget to a graph-friendly ladder (multiples of batch
            // size up to 4*B, then 2*B, plus full budget) so cold `batched_spec_verify_graphs`
            // does not capture dozens of distinct shapes on the first burst.
            let is_candidate = budget == total_candidates
                || (budget <= 4 * coarse_step && budget.is_multiple_of(coarse_step))
                || (budget > 4 * coarse_step && budget.is_multiple_of(2 * coarse_step));
            if !is_candidate {
                continue;
            }
            let total_verify = num_reqs + budget;
            let cost = draft_ms + self.estimated_verify_ms(total_verify);
            let tps = expected / cost.max(1e-6);
            if tps > best_tps {
                best_tps = tps;
                best_budget = budget;
            }
        }

        let mut keep = vec![0usize; num_reqs];
        for &(_, req_idx) in ranked.iter().take(best_budget) {
            keep[req_idx] += 1;
        }
        keep
    }

    /// Record observed round timings and outcomes to update both Option A and Option B state.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_round(
        &mut self,
        batch_size: usize,
        total_drafted: usize,
        total_verify_tokens: usize,
        draft_ms: f64,
        verify_ms: f64,
        accepted_per_req: &[usize],
        verified_confs_per_req: &[&[f32]],
    ) {
        if !self.enabled || batch_size == 0 {
            return;
        }
        self.rounds_observed = self.rounds_observed.saturating_add(1);

        // 1. Update online verify latency table (skip the 1st observation per shape so lazy
        //    CUDA Graph capture stalls do not poison the steady-state replay cost curve, and
        //    reject single >2.5x spikes while accepting 2 consecutive high observations as a
        //    genuine context-length regime shift, e.g. 4K -> 32K on a live server).
        if verify_ms.is_finite()
            && verify_ms > 0.0
            && (1..=MAX_TRACKED_VERIFY_TOKENS).contains(&total_verify_tokens)
        {
            let seen = &mut self.verify_seen[total_verify_tokens];
            *seen = seen.saturating_add(1);
            if *seen >= 2 {
                let slot = &mut self.verify_ms[total_verify_tokens];
                let streak = &mut self.verify_spike_streak[total_verify_tokens];
                if *slot <= 0.0 {
                    *slot = verify_ms;
                    *streak = 0;
                } else if verify_ms <= *slot * 2.5 {
                    *slot = (1.0 - LATENCY_EMA_ALPHA) * *slot + LATENCY_EMA_ALPHA * verify_ms;
                    *streak = 0;
                } else {
                    *streak = streak.saturating_add(1);
                    if *streak >= 2 {
                        *slot = verify_ms;
                        *streak = 0;
                    }
                }
            }
        }

        // 2. Update online draft latency table when drafting actually ran (skip the 1st
        //    observation per batch size to avoid drafter graph-capture spikes, and mirror
        //    verify's 2-consecutive-spike regime shift so sustained long-context drafter
        //    slowdowns are learned).
        if total_drafted > 0 && draft_ms.is_finite() && draft_ms > 0.0 {
            let b = batch_size.clamp(1, MAX_TRACKED_BATCH_SIZE);
            let seen = &mut self.draft_seen[b];
            *seen = seen.saturating_add(1);
            if *seen >= 2 {
                let slot = &mut self.draft_ms[b];
                let streak = &mut self.draft_spike_streak[b];
                if *slot <= 0.0 {
                    *slot = draft_ms;
                    *streak = 0;
                } else if draft_ms <= *slot * 2.5 {
                    *slot = (1.0 - LATENCY_EMA_ALPHA) * *slot + LATENCY_EMA_ALPHA * draft_ms;
                    *streak = 0;
                } else {
                    *streak = streak.saturating_add(1);
                    if *streak >= 2 {
                        *slot = draft_ms;
                        *streak = 0;
                    }
                }
            }
        }

        // 3. Update online probability calibration from observed accepted drafts vs
        //    uncalibrated survival-sum expectation (skip rows with non-finite confidences).
        if !verified_confs_per_req.is_empty()
            && verified_confs_per_req.len() == accepted_per_req.len()
        {
            let mut sum_raw_expected = 0.0f64;
            let mut sum_actual = 0.0f64;
            for (&acc, &confs) in accepted_per_req.iter().zip(verified_confs_per_req.iter()) {
                if confs.is_empty() || confs.iter().any(|p| !p.is_finite()) {
                    continue;
                }
                let mut surv = 1.0f64;
                for &p in confs {
                    surv *= (p as f64).clamp(0.0, 0.995);
                    sum_raw_expected += surv;
                }
                sum_actual += acc as f64;
            }
            if sum_raw_expected >= 0.25 {
                let ratio = (sum_actual / sum_raw_expected).clamp(CALIBRATION_MIN, CALIBRATION_MAX);
                self.prob_calibration = ((1.0 - CALIBRATION_EMA_ALPHA) * self.prob_calibration
                    + CALIBRATION_EMA_ALPHA * ratio)
                    .clamp(CALIBRATION_MIN, CALIBRATION_MAX);
            }
        }

        // 4. Update Option A EMA + hysteresis slot.
        let accepted_avg = if accepted_per_req.is_empty() {
            0.0
        } else {
            accepted_per_req.iter().sum::<usize>() as f64 / accepted_per_req.len() as f64
        };
        let bucket_idx = Self::bucket_index(batch_size);
        let plain_verify = self.verify_ms.get(batch_size).copied().unwrap_or(0.0);
        let b_clamped = batch_size.clamp(1, MAX_TRACKED_BATCH_SIZE);
        let ema_draft = self.draft_ms[b_clamped];
        let ema_verify = self
            .verify_ms
            .get(total_verify_tokens)
            .copied()
            .unwrap_or(0.0);
        let spec_slower_than_plain = if plain_verify > 0.0 && total_drafted > 0 {
            let plain_tps = batch_size as f64 / plain_verify;
            // Prefer smoothed EMAs when available so a single noisy round cannot flip the gate;
            // fall back to current-round observations while probing out of `k = 0`.
            let use_ema =
                self.slots[bucket_idx].current_steps > 0 && ema_draft > 0.0 && ema_verify > 0.0;
            let eff_accept = if use_ema && self.slots[bucket_idx].ema_accept_len >= 0.0 {
                (1.0 - ACCEPT_EMA_ALPHA) * self.slots[bucket_idx].ema_accept_len
                    + ACCEPT_EMA_ALPHA * accepted_avg
            } else {
                accepted_avg
            };
            let eff_round_ms = if use_ema {
                ema_draft + ema_verify
            } else {
                draft_ms + verify_ms
            };
            let spec_tps = (batch_size as f64 * (1.0 + eff_accept)) / eff_round_ms.max(1e-6);
            spec_tps < plain_tps * 0.95
        } else {
            false
        };

        let bucket = &mut self.slots[bucket_idx];
        bucket.observe(total_drafted, accepted_avg, spec_slower_than_plain);
    }

    #[cfg(test)]
    pub fn prob_calibration(&self) -> f64 {
        self.prob_calibration
    }

    #[cfg(test)]
    pub fn current_steps_for_batch(&self, batch_size: usize) -> usize {
        self.slots[Self::bucket_index(batch_size)].current_steps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_controller_is_passthrough() {
        let ctrl = AdaptiveDraftController::new(false, SpeculativeKind::DFlash2, 15, true);
        assert_eq!(ctrl.draft_budget_for_batch(1, 15), 15);
        assert_eq!(ctrl.choose_single_verify_len(&[0.05, 0.05, 0.05]), 3);
        assert_eq!(
            ctrl.choose_batch_verify_lens(&[&[0.1, 0.1], &[0.9, 0.9]]),
            vec![2, 2]
        );
    }

    /// Regression: `prob_calibration` is learned as a *sum-level* ratio, so it must scale the
    /// accumulated survival sum. Folding it into each per-position factor compounded it as
    /// `cal^k`, under-predicting long blocks and over-pruning. On this steep MoE curve the
    /// compounding claims a 33% gain for k=1 (far above the dead-band), so this pins the
    /// calibration math independently of the margin.
    #[test]
    fn option_b_applies_calibration_at_sum_level_not_per_position() {
        let mut ctrl = AdaptiveDraftController::new(true, SpeculativeKind::DFlash2, 7, true);
        ctrl.draft_ms[1] = 1.0;
        for (t, ms) in [(1, 3.6), (2, 4.2), (3, 4.8), (4, 5.5), (8, 7.3)] {
            ctrl.verify_ms[t] = ms;
        }
        ctrl.prob_calibration = 0.7;
        let confs = [0.46, 0.68, 0.56, 0.72, 0.73, 0.35, 0.31];
        assert_eq!(ctrl.choose_single_verify_len(&confs), 3);
    }

    /// The survival model and latency curve are estimates; a predicted gain smaller than their
    /// error must not prune the block, or the controller loses real accepted tokens.
    #[test]
    fn option_b_keeps_full_block_when_predicted_gain_is_within_the_dead_band() {
        let mut ctrl = AdaptiveDraftController::new(true, SpeculativeKind::DFlash2, 7, false);
        ctrl.draft_ms[1] = 2.3;
        for t in 1..=8 {
            ctrl.verify_ms[t] = 13.0 * (1.0 + 0.006 * (t - 1) as f64);
        }
        ctrl.prob_calibration = 0.9;
        // Pruning to k=3 predicts only a 1.4% gain here — below the 5% dead-band.
        let confs = [0.35, 0.19, 0.66, 0.12, 0.55, 0.39, 0.10];
        assert_eq!(ctrl.choose_single_verify_len(&confs), 7);
    }

    #[test]
    fn option_b_prunes_hard_tokens_and_keeps_easy_code_run() {
        let mut ctrl = AdaptiveDraftController::new(true, SpeculativeKind::DFlash2, 15, true);
        // Seed realistic 35B-A3B MoE verify latency curve:
        // M=1: 3.6ms, M=4: 5.5ms, M=8: 7.3ms, M=16: 10.7ms; draft_ms: 1.0ms
        ctrl.draft_ms[1] = 1.0;
        ctrl.verify_ms[1] = 3.6;
        ctrl.verify_ms[2] = 4.2;
        ctrl.verify_ms[3] = 4.8;
        ctrl.verify_ms[4] = 5.5;
        ctrl.verify_ms[8] = 7.3;
        ctrl.verify_ms[16] = 10.7;

        // Easy code boilerplate: 12 high-confidence tokens followed by 3 uncertain tokens.
        let easy_code = [
            0.96, 0.97, 0.95, 0.96, 0.98, 0.97, 0.95, 0.96, 0.97, 0.95, 0.94, 0.92, 0.15, 0.10,
            0.10,
        ];
        let keep_easy = ctrl.choose_single_verify_len(&easy_code);
        assert!(
            (10..=12).contains(&keep_easy),
            "expected easy code run to keep 10..=12 drafts, got {keep_easy}"
        );

        // Hard reasoning token: low confidence right away.
        let hard_prose = [0.20, 0.15, 0.10, 0.10, 0.10, 0.10, 0.10];
        let keep_hard = ctrl.choose_single_verify_len(&hard_prose);
        assert!(
            keep_hard <= 1,
            "expected hard prose to prune to <=1 draft on expensive MoE, got {keep_hard}"
        );
    }

    /// Regression: a run that only ever verified small shapes priced the full block by prior
    /// extrapolation and locked into `k=5` for its whole duration on Qwen4-35B-A3B `TP=1`
    /// (`-10.8%`), because the measured `M=8` was actually cheaper than `M=6`. The full block
    /// must be measured before it may be pruned.
    #[test]
    fn option_b_measures_the_full_block_before_pruning() {
        let mut ctrl = AdaptiveDraftController::new(true, SpeculativeKind::DFlash2, 7, true);
        ctrl.draft_ms[1] = 1.0;
        ctrl.verify_ms[2] = 4.2;
        ctrl.verify_ms[4] = 5.5;
        ctrl.verify_ms[6] = 10.4;
        let hard = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
        assert_eq!(
            ctrl.choose_single_verify_len(&hard),
            7,
            "full block is still unmeasured"
        );
        ctrl.verify_ms[8] = 10.0;
        assert_eq!(
            ctrl.choose_single_verify_len(&hard),
            1,
            "measured full block may be pruned"
        );
    }

    /// While pruning, the full block is re-verified on a bounded cadence so its latency tracks
    /// context-length regime shifts instead of going stale for the rest of the run.
    #[test]
    fn option_b_refreshes_the_full_block_on_a_bounded_cadence() {
        let mut ctrl = AdaptiveDraftController::new(true, SpeculativeKind::DFlash2, 7, true);
        // Cheap drafting on a steep MoE verify: one confident draft is worth verifying, the rest
        // are not, so steady state prunes to k=1 well outside the dead-band.
        ctrl.draft_ms[1] = 0.1;
        for t in 1..=8 {
            ctrl.verify_ms[t] = 5.0 * (1.0 + 0.3 * (t - 1) as f64);
        }
        let hard = [0.6, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
        assert_eq!(ctrl.choose_single_verify_len(&hard), 1);
        ctrl.rounds_observed = VERIFY_FULL_BLOCK_REFRESH_INTERVAL - 1;
        assert_eq!(ctrl.choose_single_verify_len(&hard), 7);
        ctrl.rounds_observed = VERIFY_FULL_BLOCK_REFRESH_INTERVAL;
        assert_eq!(ctrl.choose_single_verify_len(&hard), 1);
    }

    #[test]
    fn option_b_mixed_batch_allocates_budget_to_predictable_request() {
        let mut ctrl = AdaptiveDraftController::new(true, SpeculativeKind::DFlash2, 7, true);
        ctrl.draft_ms[2] = 1.2;
        for m in 2..=16 {
            ctrl.verify_ms[m] = 3.5 + 0.55 * (m - 2) as f64;
        }
        let coding = [0.95, 0.95, 0.95, 0.95, 0.95, 0.90, 0.85];
        let chat = [0.15, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10];
        let keep = ctrl.choose_batch_verify_lens(&[&coding, &chat]);
        assert!(
            keep[0] >= 5 && keep[1] <= 1,
            "expected coding req to get >=5 drafts and chat req <=1, got {keep:?}"
        );
    }

    #[test]
    fn option_b_batch_measures_the_full_block_before_pruning_and_refreshes() {
        let mut ctrl = AdaptiveDraftController::new(true, SpeculativeKind::DFlash2, 7, true);
        ctrl.draft_ms[2] = 0.5;
        for t in 1..=15 {
            ctrl.verify_ms[t] = 2.0 + 0.6 * t as f64;
        }
        let hard_a = [0.1f32; 7];
        let hard_b = [0.1f32; 7];
        // Full batch total_verify = 2 + 14 = 16 is unmeasured: must verify full block.
        assert_eq!(
            ctrl.choose_batch_verify_lens(&[&hard_a, &hard_b]),
            vec![7, 7]
        );

        // Once measured, pruning trims both hard requests.
        ctrl.verify_ms[16] = 2.0 + 0.6 * 16.0;
        let pruned = ctrl.choose_batch_verify_lens(&[&hard_a, &hard_b]);
        assert!(
            pruned.iter().sum::<usize>() < 14,
            "expected pruning, got {pruned:?}"
        );

        // On the refresh cadence round, full batch block is verified again.
        ctrl.rounds_observed = VERIFY_FULL_BLOCK_REFRESH_INTERVAL - 1;
        assert_eq!(
            ctrl.choose_batch_verify_lens(&[&hard_a, &hard_b]),
            vec![7, 7]
        );
    }

    #[test]
    fn option_a_mtp_steps_down_to_zero_and_probes_back_up() {
        let mut ctrl = AdaptiveDraftController::new(true, SpeculativeKind::Mtp, 3, true);
        assert_eq!(ctrl.current_steps_for_batch(1), 3);

        // Sustained zero acceptance should walk 3 -> 2 -> 1 -> 0.
        for _ in 0..32 {
            let k = ctrl.draft_budget_for_batch(1, 3);
            ctrl.observe_round(1, k, k + 1, 0.5, 4.0, &[0], &[]);
        }
        assert_eq!(ctrl.current_steps_for_batch(1), 0);
        assert_eq!(ctrl.draft_budget_for_batch(1, 3), 0);

        // After zero_probe_interval (16) skipped rounds, controller probes with k=1.
        for _ in 0..16 {
            ctrl.observe_round(1, 0, 1, 0.0, 3.5, &[0], &[]);
        }
        assert_eq!(ctrl.draft_budget_for_batch(1, 3), 1);

        // High acceptance on probes should ramp back up.
        for _ in 0..40 {
            let k = ctrl.draft_budget_for_batch(1, 3).max(1);
            ctrl.observe_round(1, k, k + 1, 0.5, 4.0, &[k], &[]);
        }
        assert_eq!(ctrl.current_steps_for_batch(1), 3);
    }

    #[test]
    fn online_calibration_corrects_overconfident_drafter() {
        let mut ctrl = AdaptiveDraftController::new(true, SpeculativeKind::DFlash2, 7, false);
        let overconfident = [0.95f32; 7];
        for _ in 0..25 {
            // Drafter claims ~0.95^j (sum ~5.7), actual acceptance is only 1.
            ctrl.observe_round(1, 7, 8, 0.5, 5.0, &[1], &[&overconfident]);
        }
        assert!(
            ctrl.prob_calibration() < 0.5,
            "expected calibration to drop below 0.5 for overconfident drafter, got {}",
            ctrl.prob_calibration()
        );
    }

    #[test]
    fn draft_and_verify_latency_regime_shift_requires_two_spikes() {
        let mut ctrl = AdaptiveDraftController::new(true, SpeculativeKind::DFlash2, 7, true);
        // 1st observation skipped (capture stall), 2nd seeds steady state.
        ctrl.observe_round(1, 7, 8, 50.0, 80.0, &[3], &[]);
        ctrl.observe_round(1, 7, 8, 1.0, 4.0, &[3], &[]);
        assert!((ctrl.draft_ms[1] - 1.0).abs() < 1e-6);
        assert!((ctrl.verify_ms[8] - 4.0).abs() < 1e-6);

        // Single >2.5x outlier is rejected for both draft and verify.
        ctrl.observe_round(1, 7, 8, 5.0, 20.0, &[3], &[]);
        assert!((ctrl.draft_ms[1] - 1.0).abs() < 1e-6);
        assert!((ctrl.verify_ms[8] - 4.0).abs() < 1e-6);

        // A normal observation resets both spike streaks.
        ctrl.observe_round(1, 7, 8, 1.0, 4.0, &[3], &[]);
        assert_eq!(ctrl.draft_spike_streak[1], 0);
        assert_eq!(ctrl.verify_spike_streak[8], 0);

        // Two consecutive >2.5x observations are accepted as a genuine regime shift.
        ctrl.observe_round(1, 7, 8, 5.0, 20.0, &[3], &[]);
        assert!((ctrl.draft_ms[1] - 1.0).abs() < 1e-6);
        assert!((ctrl.verify_ms[8] - 4.0).abs() < 1e-6);
        ctrl.observe_round(1, 7, 8, 5.5, 22.0, &[3], &[]);
        assert!((ctrl.draft_ms[1] - 5.5).abs() < 1e-6);
        assert!((ctrl.verify_ms[8] - 22.0).abs() < 1e-6);
    }

    #[test]
    fn calibration_ignores_nonfinite_confidence_rows_and_prunes_safely() {
        let mut ctrl = AdaptiveDraftController::new(true, SpeculativeKind::DFlash2, 7, true);
        let initial_cal = ctrl.prob_calibration();
        let bad_row = [0.95f32, f32::NAN, 0.95, 0.95];
        // Non-finite rows must not drift calibration.
        for _ in 0..10 {
            ctrl.observe_round(1, 4, 5, 1.0, 4.0, &[0], &[&bad_row]);
        }
        assert!(
            (ctrl.prob_calibration() - initial_cal).abs() < 1e-9,
            "non-finite confidences drifted calibration: {}",
            ctrl.prob_calibration()
        );
        // Pruning treats NaN as 0.0 survival, cutting off the suffix cleanly.
        let keep = ctrl.choose_single_verify_len(&bad_row);
        assert!(keep <= 1, "expected NaN suffix pruned, got keep={keep}");
    }

    #[test]
    fn dflash2_high_concurrency_calibrates_plain_and_drops_to_zero_when_slower() {
        let mut ctrl = AdaptiveDraftController::new(true, SpeculativeKind::DFlash2, 15, false);
        // First 2 spec rounds run normally at B=8 (acceptance 1.9, round = 30ms draft + 35ms verify).
        for _ in 0..2 {
            assert_eq!(ctrl.draft_budget_for_batch(8, 15), 15);
            ctrl.observe_round(8, 120, 40, 30.0, 35.0, &[2, 2, 2, 2, 2, 2, 2, 1], &[]);
        }
        // Next 2 rounds calibrate plain B=8 latency (18ms -> 444 tok/s > 353 tok/s spec).
        for _ in 0..2 {
            assert_eq!(ctrl.draft_budget_for_batch(8, 15), 0);
            ctrl.observe_round(8, 0, 8, 0.0, 18.0, &[0; 8], &[]);
        }
        assert!((ctrl.verify_ms[8] - 18.0).abs() < 1e-6);

        // Continued low-acceptance B=8 spec rounds (353 tok/s < 444 tok/s) must step down to 0
        // even though ema_accept_len (~1.9) is well above 0.45.
        for _ in 0..8 {
            let k = ctrl.draft_budget_for_batch(8, 15);
            if k > 0 {
                ctrl.observe_round(8, k * 8, 40, 30.0, 35.0, &[2, 2, 2, 2, 2, 2, 2, 1], &[]);
            }
        }
        assert_eq!(ctrl.current_steps_for_batch(8), 0);
        assert_eq!(ctrl.draft_budget_for_batch(8, 15), 0);
    }

    #[test]
    fn dflash2_high_concurrency_stays_enabled_when_faster_than_plain() {
        let mut ctrl = AdaptiveDraftController::new(true, SpeculativeKind::DFlash2, 15, false);
        // High-acceptance B=8 workload (6 accepted/req -> 56 tok / 65ms = 861 tok/s >> 444 tok/s).
        for _ in 0..16 {
            let k = ctrl.draft_budget_for_batch(8, 15);
            if k == 0 {
                ctrl.observe_round(8, 0, 8, 0.0, 18.0, &[0; 8], &[]);
            } else {
                ctrl.observe_round(8, k * 8, 64, 30.0, 35.0, &[6; 8], &[]);
            }
        }
        assert!(ctrl.current_steps_for_batch(8) > 0);
        assert_eq!(ctrl.draft_budget_for_batch(8, 15), 15);
    }
}
