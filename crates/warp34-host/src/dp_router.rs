//! In-process Data-Parallel (`--dp`) prefix directory and load/affinity request router.
//!
//! Designed for `DP = 1..=64` (primary targets: 2×, 3×, and 4× GPU servers, including
//! `DP=2 × TP=2` on 4 GPUs). Because all DP workers live in one Rust process:
//! - Each worker's [`crate::radix::MambaRadixCache`] updates [`DpPrefixDirectory`] directly
//!   on insert/evict/reset, giving exact zero-drift prefix visibility without an external
//!   indexer or network KV-events.
//! - Routing combines exact chained 64-token block-hash prefix matching (galloping + binary
//!   search in `O(log N)` under a read lock), quadratic length weighting (borrowed from
//!   `llm-d`'s `prefix-cache-scorer`), an idle-GPU spread guard (preventing staggered agents
//!   with a shallow shared harness prefix from piling onto GPU 0), router-local atomic
//!   in-flight tracking (borrowed from `sgl-router`), and hard KV/queue admission guards.

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Tokens per chained prefix block in [`DpPrefixDirectory`] (matches `MambaRadixCache`
/// `mamba_chunk_size = 64` and `llm-d` `blockSizeTokens = 64`).
pub const DP_PREFIX_BLOCK_TOKENS: usize = 64;

/// Maximum supported in-process DP replicas (`u64` worker bitmask).
pub const MAX_DP_WORKERS: usize = 64;

/// Minimum matched prefix tokens required to override an idle GPU when no idle worker
/// already holds the shared harness prefix.
const IDLE_SPREAD_MIN_MATCHED_TOKENS: usize = 4096;
/// Minimum fraction of prompt tokens matched required to override an idle GPU.
const IDLE_SPREAD_MIN_MATCH_RATIO: f64 = 0.75;
/// Minimum fraction of prompt tokens matched to keep a multi-turn continuation pinned when
/// an idle worker already holds the shallow shared harness (`best_idle_match > 0`).
const IDLE_CONTINUATION_MIN_MATCH_RATIO: f64 = 0.65;
/// Maximum shallow shared-harness match (tokens) that should still spread across cold idle
/// workers when multiple workers are idle.
const SHALLOW_HARNESS_MAX_TOKENS: usize = 2048;
/// Maximum concurrent sequences stacked onto a busy worker while another worker is completely
/// idle (`4` = `MAX_MOE_SPEC_BATCH_SLOTS`, avoiding pushing a speculative MoE worker into 1-tok/step plain decode).
const IDLE_SPREAD_MAX_BUSY_STACK: usize = 4;
/// Minimum unique prefix-match advantage (tokens) required to award a non-zero prefix bonus.
const MIN_PREFIX_BONUS_DELTA_TOKENS: usize = 256;
/// Quadratic length-bonus scale `(delta_matched / scale)^2`.
const PREFIX_LENGTH_SCALE_TOKENS: f64 = 4096.0;
/// Active KV utilization above which a worker is treated as saturated for admission filtering.
const SATURATED_KV_UTIL_THRESHOLD: f64 = 0.90;
/// Maximum bounded session-affinity map entries before LRU eviction.
const MAX_SESSION_AFFINITY_ENTRIES: usize = 4096;

/// Request routing policy across in-process DP workers (`--dp-routing`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DpRoutingPolicy {
    /// Exact radix prefix affinity + load/KV-pressure balance + idle-GPU spread guard.
    #[default]
    Prefix,
    /// Pure least-loaded (running + waiting + router-inflight + KV pressure).
    LeastLoaded,
    /// Round-robin across healthy workers.
    RoundRobin,
}

impl DpRoutingPolicy {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "prefix" | "cache" | "cache-aware" | "cache_aware" | "auto" => Ok(Self::Prefix),
            "least-loaded" | "least_loaded" | "load" => Ok(Self::LeastLoaded),
            "round-robin" | "round_robin" | "rr" => Ok(Self::RoundRobin),
            other => Err(format!(
                "invalid --dp-routing '{other}'; expected one of: prefix, least-loaded, round-robin"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prefix => "prefix",
            Self::LeastLoaded => "least-loaded",
            Self::RoundRobin => "round-robin",
        }
    }
}

/// Computes chained 64-bit FNV-1a / SplitMix64 block hashes over already-salted token IDs
/// (as stored in [`crate::radix::MambaRadixCache`] nodes).
pub fn compute_chained_prefix_hashes_raw(tokens: &[i32]) -> Vec<u64> {
    let num_blocks = tokens.len() / DP_PREFIX_BLOCK_TOKENS;
    if num_blocks == 0 {
        return Vec::new();
    }
    let mut hashes = Vec::with_capacity(num_blocks);
    let mut state = mix64(0x9e37_79b9_7f4a_7c15u64);
    for block in tokens.as_chunks::<DP_PREFIX_BLOCK_TOKENS>().0 {
        let mut h = state;
        for &tok in block {
            h ^= (tok as u32) as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        state = mix64(h);
        hashes.push(state);
    }
    hashes
}

/// Computes chained 64-bit block hashes for raw (unsalted) prompt tokens and `lora_id`,
/// applying [`crate::lora::salt_radix_key_in_place`] to token 0 inline (zero allocation)
/// when `lora_id >= 0` so hashes match [`crate::radix::MambaRadixCache`] nodes identically
/// for both base model and LoRA adapters.
pub fn compute_chained_prefix_hashes(lora_id: i32, tokens: &[i32]) -> Vec<u64> {
    let num_blocks = tokens.len() / DP_PREFIX_BLOCK_TOKENS;
    if num_blocks == 0 {
        return Vec::new();
    }
    if lora_id < 0 {
        return compute_chained_prefix_hashes_raw(tokens);
    }
    let mut first_salted = [tokens[0]];
    crate::lora::salt_radix_key_in_place(&mut first_salted, lora_id);
    let mut hashes = Vec::with_capacity(num_blocks);
    let mut state = mix64(0x9e37_79b9_7f4a_7c15u64);
    for (block_idx, block) in tokens
        .as_chunks::<DP_PREFIX_BLOCK_TOKENS>()
        .0
        .iter()
        .enumerate()
    {
        let mut h = state;
        for (i, &raw_tok) in block.iter().enumerate() {
            let tok = if block_idx == 0 && i == 0 {
                first_salted[0]
            } else {
                raw_tok
            };
            h ^= (tok as u32) as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        state = mix64(h);
        hashes.push(state);
    }
    hashes
}

/// Computes the terminal 64-token chained prefix block hash without allocating a `Vec`.
/// Returns `None` when `tokens.len() < DP_PREFIX_BLOCK_TOKENS`.
pub fn compute_last_prefix_hash(lora_id: i32, tokens: &[i32]) -> Option<u64> {
    let blocks = tokens.as_chunks::<DP_PREFIX_BLOCK_TOKENS>().0;
    if blocks.is_empty() {
        return None;
    }
    let first_tok = if lora_id < 0 {
        tokens[0]
    } else {
        let mut s = [tokens[0]];
        crate::lora::salt_radix_key_in_place(&mut s, lora_id);
        s[0]
    };
    let mut state = mix64(0x9e37_79b9_7f4a_7c15u64);
    for (block_idx, block) in blocks.iter().enumerate() {
        let mut h = state;
        for (i, &raw_tok) in block.iter().enumerate() {
            let tok = if block_idx == 0 && i == 0 {
                first_tok
            } else {
                raw_tok
            };
            h ^= (tok as u32) as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        state = mix64(h);
    }
    Some(state)
}

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Number of independent lock shards in [`DpPrefixDirectory`] (must be a power of two).
const DP_PREFIX_SHARDS: usize = 64;

/// Uncached prompt tokens equivalent to 1 sequence slot of prefill work in [`load_cost`].
const PREFILL_TOKEN_LOAD_UNIT: f64 = 1024.0;

/// Per-block worker residency bitmasks inside [`DpPrefixDirectory`].
#[derive(Clone, Copy, Debug, Default)]
struct BlockEntry {
    /// Bit `dp_rank` is set iff worker `dp_rank` currently holds KV pages covering this block.
    kv_mask: u64,
    /// Bit `dp_rank` is set iff worker `dp_rank` currently holds a live Mamba/GDN checkpoint
    /// at or terminating on this block (cleared on checkpoint tombstoning/reclamation).
    ckpt_mask: u64,
}

/// Exact in-process directory mapping chained 64-token prefix block hashes to per-worker
/// KV residency and live Mamba-checkpoint bitmasks in [`crate::radix::MambaRadixCache`].
///
/// Sharded across `DP_PREFIX_SHARDS` (64) independent `RwLock` buckets so concurrent worker
/// inserts/evictions and HTTP prefix lookups never contend on a single global lock.
#[derive(Debug)]
pub struct DpPrefixDirectory {
    shards: Box<[RwLock<HashMap<u64, BlockEntry>>; DP_PREFIX_SHARDS]>,
}

impl Default for DpPrefixDirectory {
    fn default() -> Self {
        Self::new()
    }
}

impl DpPrefixDirectory {
    pub fn new() -> Self {
        let shards = std::array::from_fn(|_| RwLock::new(HashMap::new()));
        Self {
            shards: Box::new(shards),
        }
    }

    #[inline]
    fn shard_for(&self, hash: u64) -> &RwLock<HashMap<u64, BlockEntry>> {
        &self.shards[(hash as usize) & (DP_PREFIX_SHARDS - 1)]
    }

    #[inline]
    fn lookup_entry(&self, hash: u64) -> BlockEntry {
        self.shard_for(hash)
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&hash)
            .copied()
            .unwrap_or_default()
    }

    #[inline]
    fn rank_bit(dp_rank: usize) -> Option<u64> {
        (dp_rank < MAX_DP_WORKERS).then_some(1u64 << dp_rank)
    }

    /// Returns true if `hash` is currently both KV-resident and backed by a live Mamba/GDN
    /// checkpoint on `dp_rank` (returns false after eviction, tombstoning, or worker reset).
    pub fn is_checkpoint_live(&self, dp_rank: usize, hash: u64) -> bool {
        let Some(bit) = Self::rank_bit(dp_rank) else {
            return false;
        };
        let entry = self.lookup_entry(hash);
        (entry.kv_mask & bit) != 0 && (entry.ckpt_mask & bit) != 0
    }

    /// Marks every complete 64-token block in `tokens` (for `lora_id`) as resident and
    /// checkpoint-usable on `dp_rank` (convenience helper for tests and pure-attention models).
    pub fn record_insert(&self, dp_rank: usize, lora_id: i32, tokens: &[i32]) {
        let hashes = compute_chained_prefix_hashes(lora_id, tokens);
        self.record_insert_hashes(dp_rank, &hashes);
    }

    /// Marks pre-computed chained block hashes as KV-resident and checkpoint-usable on `dp_rank`.
    pub fn record_insert_hashes(&self, dp_rank: usize, hashes: &[u64]) {
        let Some(bit) = Self::rank_bit(dp_rank) else {
            return;
        };
        if hashes.is_empty() {
            return;
        }
        for &h in hashes {
            let mut guard = self.shard_for(h).write().unwrap_or_else(|e| e.into_inner());
            let entry = guard.entry(h).or_default();
            entry.kv_mask |= bit;
            entry.ckpt_mask |= bit;
        }
    }

    /// Marks newly inserted KV blocks `hashes[first_new_block..]` as KV-resident on `dp_rank`
    /// and marks the terminal block (`hashes.last()`) as holding a live Mamba/GDN checkpoint.
    pub fn record_insert_with_checkpoint(
        &self,
        dp_rank: usize,
        hashes: &[u64],
        first_new_block: usize,
    ) {
        let Some(bit) = Self::rank_bit(dp_rank) else {
            return;
        };
        if hashes.is_empty() {
            return;
        }
        let start = first_new_block.min(hashes.len());
        let last_idx = hashes.len() - 1;
        for &h in &hashes[start..] {
            let mut guard = self.shard_for(h).write().unwrap_or_else(|e| e.into_inner());
            guard.entry(h).or_default().kv_mask |= bit;
        }
        // Always mark the terminal block's checkpoint bit (including when reviving a tombstone
        // on an existing internal node where `start == hashes.len()`).
        let term_h = hashes[last_idx];
        let mut guard = self
            .shard_for(term_h)
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let entry = guard.entry(term_h).or_default();
        entry.kv_mask |= bit;
        entry.ckpt_mask |= bit;
    }

    /// Clears `dp_rank`'s live Mamba-checkpoint bit on `hash` (called when a live radix node's
    /// `mamba_value` is tombstoned via `reclaim_internal_mamba`, `evict_mamba`, or
    /// `invalidate_mamba_slot` without retiring its KV pages).
    pub fn record_tombstone_hash(&self, dp_rank: usize, hash: u64) {
        let Some(bit) = Self::rank_bit(dp_rank) else {
            return;
        };
        let mut guard = self
            .shard_for(hash)
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.get_mut(&hash) {
            entry.ckpt_mask &= !bit;
            if entry.kv_mask == 0 && entry.ckpt_mask == 0 {
                guard.remove(&hash);
            }
        }
    }

    /// Clears `dp_rank`'s KV and checkpoint bits for the given evicted block hashes in reverse
    /// order (tail-first) so concurrent galloping/binary readers never observe a hole.
    pub fn record_evict_hashes(&self, dp_rank: usize, hashes: &[u64]) {
        let Some(bit) = Self::rank_bit(dp_rank) else {
            return;
        };
        if hashes.is_empty() {
            return;
        }
        for &h in hashes.iter().rev() {
            let mut guard = self.shard_for(h).write().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = guard.get_mut(&h) {
                entry.kv_mask &= !bit;
                entry.ckpt_mask &= !bit;
                if entry.kv_mask == 0 && entry.ckpt_mask == 0 {
                    guard.remove(&h);
                }
            }
        }
    }

    /// Clears all blocks belonging to `dp_rank` (called on `MambaRadixCache::reset` or worker panic).
    pub fn clear_worker(&self, dp_rank: usize) {
        let Some(bit) = Self::rank_bit(dp_rank) else {
            return;
        };
        for shard in &*self.shards {
            let mut guard = shard.write().unwrap_or_else(|e| e.into_inner());
            guard.retain(|_, entry| {
                entry.kv_mask &= !bit;
                entry.ckpt_mask &= !bit;
                entry.kv_mask != 0 || entry.ckpt_mask != 0
            });
        }
    }

    /// Returns the number of matched prefix tokens (multiple of [`DP_PREFIX_BLOCK_TOKENS`])
    /// backed by a live Mamba/GDN checkpoint on each worker `0..num_workers`, using galloping
    /// + binary search over KV blocks followed by stepping back to the deepest live checkpoint.
    pub fn match_prefix_tokens_per_worker(
        &self,
        num_workers: usize,
        lora_id: i32,
        tokens: &[i32],
    ) -> Vec<usize> {
        let mut matched = vec![0usize; num_workers];
        let hashes = compute_chained_prefix_hashes(lora_id, tokens);
        if hashes.is_empty() || num_workers == 0 {
            return matched;
        }
        let first_kv_mask = self.lookup_entry(hashes[0]).kv_mask;
        if first_kv_mask == 0 {
            return matched;
        }
        let n = hashes.len();
        for (rank, slot) in matched
            .iter_mut()
            .enumerate()
            .take(num_workers.min(MAX_DP_WORKERS))
        {
            let bit = 1u64 << rank;
            if (first_kv_mask & bit) == 0 {
                continue;
            }
            // Galloping (exponential) search from index 1, then binary search over `kv_mask`.
            let mut lo = 1usize; // known: hashes[0..lo] are KV-present
            let mut step = 1usize;
            let mut hi = n;
            while lo < n {
                let probe = (lo + step - 1).min(n - 1);
                let present = (self.lookup_entry(hashes[probe]).kv_mask & bit) != 0;
                if present {
                    lo = probe + 1;
                    step = step.saturating_mul(2);
                } else {
                    hi = probe;
                    break;
                }
            }
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let present = (self.lookup_entry(hashes[mid]).kv_mask & bit) != 0;
                if present {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            // Step back from the deepest KV-matched block to the deepest live Mamba checkpoint
            // so tombstoned spans never produce false-positive prefix hits.
            while lo > 0 && (self.lookup_entry(hashes[lo - 1]).ckpt_mask & bit) == 0 {
                lo -= 1;
            }
            *slot = lo * DP_PREFIX_BLOCK_TOKENS;
        }
        matched
    }

    #[cfg(test)]
    pub fn tracked_block_count(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.read().unwrap_or_else(|e| e.into_inner()).len())
            .sum()
    }
}

/// Live per-worker load & health snapshot consumed by [`select_dp_worker`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WorkerLoadSample {
    pub healthy: bool,
    pub active_requests: usize,
    pub waiting_requests: usize,
    pub router_inflight: usize,
    /// Uncached prompt tokens currently in flight on this worker (prevents short
    /// requests from piling up behind a heavy 16K–32K prefill on another GPU).
    pub router_inflight_prefill_tokens: usize,
    pub max_num_seqs: usize,
    /// Maximum context/KV token capacity of this worker (`0` = unconstrained / unknown).
    pub kv_token_capacity: usize,
    /// Active (non-evictable) KV utilization in `[0.0, 1.0]`.
    pub active_kv_util: f64,
}

impl WorkerLoadSample {
    #[inline]
    pub fn effective_running(self) -> usize {
        self.active_requests.max(self.router_inflight)
    }

    #[inline]
    pub fn total_load(self) -> usize {
        self.active_requests
            .saturating_add(self.waiting_requests)
            .max(self.router_inflight)
    }

    #[inline]
    pub fn is_idle(self) -> bool {
        self.active_requests == 0 && self.waiting_requests == 0 && self.router_inflight == 0
    }

    #[inline]
    pub fn is_saturated(self) -> bool {
        self.active_kv_util >= SATURATED_KV_UTIL_THRESHOLD
            || (self.max_num_seqs > 0 && self.waiting_requests >= self.max_num_seqs)
    }
}

/// Request routing context passed to [`select_dp_worker`].
#[derive(Clone, Copy, Debug)]
pub struct DpRouteContext<'a> {
    pub policy: DpRoutingPolicy,
    pub prompt_tokens: usize,
    pub matched_tokens: &'a [usize],
    pub pinned_worker: Option<usize>,
    pub tie_break_cursor: usize,
}

/// Pure, deterministic worker selection for `DP = 1..=64`.
///
/// Returns `None` only when zero workers are healthy.
pub fn select_dp_worker(workers: &[WorkerLoadSample], ctx: &DpRouteContext<'_>) -> Option<usize> {
    select_dp_worker_with_l2(workers, ctx, 0)
}

/// Worker selection with optional shared L2 Host-RAM prefix pool match length (`l2_matched_tokens`).
///
/// When `l2_matched_tokens > 0`, any idle replica can hydrate `l2_matched_tokens` in ~2 ms over
/// PCIe DMA, so shared harnesses (`> 4096` tokens) spread across idle GPUs instead of piling
/// onto GPU 0, while genuine single-session multi-turn continuations (`> effective_idle_match + 256`)
/// remain pinned on their warm replica up to `MAX_MTP_BATCH_SLOTS`.
pub fn select_dp_worker_with_l2(
    workers: &[WorkerLoadSample],
    ctx: &DpRouteContext<'_>,
    l2_matched_tokens: usize,
) -> Option<usize> {
    let n = workers.len();
    if n == 0 {
        return None;
    }
    let healthy: Vec<usize> = (0..n).filter(|&i| workers[i].healthy).collect();
    if healthy.is_empty() {
        return None;
    }
    if healthy.len() == 1 {
        return Some(healthy[0]);
    }

    // Hard capacity + admission filter: exclude workers whose KV capacity cannot fit the
    // prompt + at least 1 generated token (heterogeneous VRAM) or that are KV/queue-saturated,
    // if any other healthy worker remains available.
    let fits_generation: Vec<usize> = healthy
        .iter()
        .copied()
        .filter(|&i| {
            workers[i].kv_token_capacity == 0 || workers[i].kv_token_capacity > ctx.prompt_tokens
        })
        .collect();
    let fits_prompt: Vec<usize> = if fits_generation.is_empty() {
        healthy
            .iter()
            .copied()
            .filter(|&i| {
                workers[i].kv_token_capacity == 0
                    || workers[i].kv_token_capacity >= ctx.prompt_tokens
            })
            .collect()
    } else {
        fits_generation
    };
    let cap_pool = if fits_prompt.is_empty() {
        &healthy
    } else {
        &fits_prompt
    };

    if ctx.policy == DpRoutingPolicy::RoundRobin {
        let start = ctx.tie_break_cursor % n;
        for offset in 0..n {
            let idx = (start + offset) % n;
            if cap_pool.contains(&idx) {
                return Some(idx);
            }
        }
        return Some(cap_pool[0]);
    }

    let admitted: Vec<usize> = cap_pool
        .iter()
        .copied()
        .filter(|&i| !workers[i].is_saturated())
        .collect();
    let candidates = if admitted.is_empty() {
        cap_pool
    } else {
        &admitted
    };

    if ctx.policy == DpRoutingPolicy::LeastLoaded {
        return pick_lowest_score(candidates, n, ctx.tie_break_cursor, |idx| {
            load_cost(workers[idx])
        });
    }

    // Hard session affinity (`previous_response_id` or `x-session-id`), respected unless
    // the pinned worker is unhealthy or excluded by admission saturation.
    if let Some(pinned) = ctx.pinned_worker
        && candidates.contains(&pinned)
    {
        return Some(pinned);
    }

    let matched = |idx: usize| ctx.matched_tokens.get(idx).copied().unwrap_or(0);
    let prompt_len = ctx.prompt_tokens.max(1);

    // Idle-GPU spread guard: if any admitted worker is completely idle, only stack onto a
    // lightly-loaded busy worker when the prefix match is a genuine multi-turn continuation
    // (either >= 4K tokens & >= 75% of the prompt, or > 256 unique tokens past an idle
    // worker's shared harness with >= 65% prompt coverage).
    let idle_candidates: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|&i| workers[i].is_idle())
        .collect();
    if !idle_candidates.is_empty() {
        let best_idle_match = idle_candidates
            .iter()
            .map(|&i| matched(i))
            .max()
            .unwrap_or(0);
        let effective_idle_match = best_idle_match.max(l2_matched_tokens);
        let best_busy_continuation = candidates
            .iter()
            .copied()
            .filter(|&i| !workers[i].is_idle())
            .filter(|&i| {
                let w = workers[i];
                let m = matched(i);
                let ratio = m as f64 / prompt_len as f64;
                let max_busy_stack = (w.max_num_seqs / 2).clamp(1, IDLE_SPREAD_MAX_BUSY_STACK);
                let light_load =
                    w.router_inflight_prefill_tokens < 4096 && w.total_load() < max_busy_stack;
                let deep_continuation = m >= IDLE_SPREAD_MIN_MATCHED_TOKENS
                    && ratio >= IDLE_SPREAD_MIN_MATCH_RATIO
                    && m > effective_idle_match.saturating_add(DP_PREFIX_BLOCK_TOKENS);
                let unique_past_harness = effective_idle_match > 0
                    && m >= effective_idle_match.saturating_add(MIN_PREFIX_BONUS_DELTA_TOKENS)
                    && ratio >= IDLE_CONTINUATION_MIN_MATCH_RATIO;
                light_load && (deep_continuation || unique_past_harness)
            })
            .max_by_key(|&i| matched(i));

        if let Some(best_busy) = best_busy_continuation
            && matched(best_busy) > effective_idle_match.saturating_add(DP_PREFIX_BLOCK_TOKENS)
        {
            return Some(best_busy);
        }

        // Among multiple idle workers, if the best match is only a shared harness
        // (<= 2K tokens or already backed by L2, and < 85% of the prompt) and another idle
        // worker is completely cold (0 matched tokens), warm the cold idle worker so staggered
        // agents spread evenly.
        if idle_candidates.len() > 1
            && best_idle_match > 0
            && (best_idle_match <= SHALLOW_HARNESS_MAX_TOKENS
                || l2_matched_tokens >= best_idle_match)
            && (best_idle_match as f64 / prompt_len as f64) < 0.85
        {
            let cold_idle: Vec<usize> = idle_candidates
                .iter()
                .copied()
                .filter(|&i| matched(i) == 0)
                .collect();
            if !cold_idle.is_empty() {
                return pick_lowest_score(&cold_idle, n, ctx.tie_break_cursor, |idx| {
                    workers[idx].active_kv_util
                });
            }
        }

        // Otherwise prefer idle workers with the deepest prefix match, rotating ties.
        let best_idle: Vec<usize> = idle_candidates
            .into_iter()
            .filter(|&i| matched(i) == best_idle_match)
            .collect();
        return pick_lowest_score(&best_idle, n, ctx.tie_break_cursor, |idx| {
            workers[idx].active_kv_util
        });
    }

    // All admitted workers are busy: balance load + KV pressure against relative prefix advantage.
    let min_matched = candidates.iter().map(|&i| matched(i)).min().unwrap_or(0);
    pick_lowest_score(candidates, n, ctx.tie_break_cursor, |idx| {
        let delta_matched = matched(idx).saturating_sub(min_matched);
        let prefix_bonus = if delta_matched >= MIN_PREFIX_BONUS_DELTA_TOKENS {
            let len_factor = (delta_matched as f64 / PREFIX_LENGTH_SCALE_TOKENS)
                .min(1.0)
                .powi(2);
            let ratio_factor = (delta_matched as f64 / prompt_len as f64).min(1.0);
            2.5 * len_factor + ratio_factor
        } else {
            0.0
        };
        load_cost(workers[idx]) - prefix_bonus
    })
}

#[inline]
fn load_cost(w: WorkerLoadSample) -> f64 {
    let base = w.total_load() as f64;
    let prefill_work = w.router_inflight_prefill_tokens as f64 / PREFILL_TOKEN_LOAD_UNIT;
    let kv_over = (w.active_kv_util - 0.5).max(0.0);
    let kv_pressure = (w.waiting_requests as f64) * 6.0 * kv_over + 0.5 * kv_over;
    base + prefill_work + kv_pressure
}

fn pick_lowest_score(
    candidates: &[usize],
    num_workers: usize,
    tie_break_cursor: usize,
    score_fn: impl Fn(usize) -> f64,
) -> Option<usize> {
    const EPS: f64 = 1e-6;
    let mut best_score = f64::INFINITY;
    let mut best_idx = None;
    let n = candidates.len();
    if n == 0 || num_workers == 0 {
        return None;
    }
    let target_worker = tie_break_cursor % num_workers;
    let start = candidates
        .iter()
        .position(|&idx| idx >= target_worker)
        .unwrap_or(0);
    for offset in 0..n {
        let idx = candidates[(start + offset) % n];
        let s = score_fn(idx);
        if s + EPS < best_score {
            best_score = s;
            best_idx = Some(idx);
        }
    }
    best_idx
}

/// Bounded LRU session-affinity map (`session_key -> (dp_rank, last_prefix_block_hash)`).
#[derive(Debug, Default)]
pub struct SessionAffinityMap {
    map: HashMap<String, (usize, Option<u64>)>,
    order: VecDeque<String>,
}

impl SessionAffinityMap {
    pub fn get(&mut self, key: &str) -> Option<usize> {
        self.get_with_prefix(key).map(|(rank, _)| rank)
    }

    pub fn get_with_prefix(&mut self, key: &str) -> Option<(usize, Option<u64>)> {
        let entry = self.map.get(key).copied()?;
        if let Some(pos) = self.order.iter().position(|k| k == key)
            && let Some(item) = self.order.remove(pos)
        {
            self.order.push_back(item);
        }
        Some(entry)
    }

    pub fn bind(&mut self, key: String, dp_rank: usize) {
        self.bind_with_prefix(key, dp_rank, None);
    }

    pub fn bind_with_prefix(&mut self, key: String, dp_rank: usize, prefix_hash: Option<u64>) {
        // Preserve a previously recorded prefix block hash when re-binding to the SAME worker
        // with `None` (e.g. a `<64`-token short turn); clear it if migrating to another worker.
        let effective_hash = prefix_hash.or_else(|| {
            self.map
                .get(&key)
                .filter(|&&(prev_rank, _)| prev_rank == dp_rank)
                .and_then(|&(_, prev_h)| prev_h)
        });
        if self
            .map
            .insert(key.clone(), (dp_rank, effective_hash))
            .is_some()
        {
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
            self.order.push_back(key);
        } else {
            self.order.push_back(key);
            while self.order.len() > MAX_SESSION_AFFINITY_ENTRIES {
                if let Some(evicted) = self.order.pop_front() {
                    self.map.remove(&evicted);
                }
            }
        }
    }

    pub fn remove(&mut self, key: &str) {
        if self.map.remove(key).is_some()
            && let Some(pos) = self.order.iter().position(|k| k == key)
        {
            self.order.remove(pos);
        }
    }
}

/// Shared router state tracking per-worker in-flight requests, session affinity,
/// tie-breaking cursor, and exact [`DpPrefixDirectory`].
#[derive(Debug)]
pub struct DpRouterCore {
    pub policy: DpRoutingPolicy,
    pub prefix_dir: Arc<DpPrefixDirectory>,
    l2_pool: Option<Arc<crate::dp_prefix_pool::SharedDpPrefixPool>>,
    inflight: Vec<AtomicUsize>,
    inflight_prefill_tokens: Vec<AtomicUsize>,
    /// Short critical section serializing load read -> `select_dp_worker` -> atomic increment
    /// (after prefix hashing) so concurrent requests never race on stale `inflight == 0`.
    select_lock: Mutex<()>,
    sessions: Mutex<SessionAffinityMap>,
    cursor: AtomicUsize,
}

/// Idempotent RAII guard for a request's uncached prefill-token load.
///
/// Released by the worker as soon as prefill completes (first generated token or terminal
/// event), and also on drop so cancelled/aborted requests never leak prefill weight.
#[derive(Debug)]
pub struct PrefillTokenGuard {
    counter: Arc<DpRouterCore>,
    dp_rank: usize,
    remaining: AtomicUsize,
}

impl PrefillTokenGuard {
    /// Releases any remaining prefill-token load immediately (idempotent).
    #[inline]
    pub fn release(&self) {
        let prev = self.remaining.swap(0, Ordering::AcqRel);
        if prev > 0
            && let Some(slot) = self.counter.inflight_prefill_tokens.get(self.dp_rank)
        {
            slot.fetch_sub(prev, Ordering::AcqRel);
        }
    }
}

impl Drop for PrefillTokenGuard {
    fn drop(&mut self) {
        self.release();
    }
}

/// RAII guard that decrements a worker's `router_inflight` counter when dropped and
/// holds a handle to the request's [`PrefillTokenGuard`].
pub struct InflightGuard {
    counter: Arc<DpRouterCore>,
    dp_rank: usize,
    prefill: Option<Arc<PrefillTokenGuard>>,
}

impl InflightGuard {
    /// Returns the shared [`PrefillTokenGuard`] so the worker can release prefill-token
    /// load as soon as prefill finishes (before decode completes).
    #[inline]
    pub fn prefill_guard(&self) -> Option<Arc<PrefillTokenGuard>> {
        self.prefill.clone()
    }

    /// Releases the prefill-token weight immediately (idempotent).
    #[inline]
    pub fn release_prefill(&self) {
        if let Some(p) = &self.prefill {
            p.release();
        }
    }
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.release_prefill();
        if let Some(slot) = self.counter.inflight.get(self.dp_rank) {
            slot.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl DpRouterCore {
    pub fn new(num_workers: usize, policy: DpRoutingPolicy) -> Arc<Self> {
        Self::with_l2_pool(num_workers, policy, None)
    }

    pub fn with_l2_pool(
        num_workers: usize,
        policy: DpRoutingPolicy,
        l2_pool: Option<Arc<crate::dp_prefix_pool::SharedDpPrefixPool>>,
    ) -> Arc<Self> {
        let inflight = (0..num_workers).map(|_| AtomicUsize::new(0)).collect();
        let inflight_prefill_tokens = (0..num_workers).map(|_| AtomicUsize::new(0)).collect();
        Arc::new(Self {
            policy,
            prefix_dir: Arc::new(DpPrefixDirectory::new()),
            l2_pool,
            inflight,
            inflight_prefill_tokens,
            select_lock: Mutex::new(()),
            sessions: Mutex::new(SessionAffinityMap::default()),
            cursor: AtomicUsize::new(0),
        })
    }

    #[inline]
    pub fn inflight_count(&self, dp_rank: usize) -> usize {
        self.inflight
            .get(dp_rank)
            .map_or(0, |a| a.load(Ordering::Acquire))
    }

    #[inline]
    pub fn inflight_prefill_tokens(&self, dp_rank: usize) -> usize {
        self.inflight_prefill_tokens
            .get(dp_rank)
            .map_or(0, |a| a.load(Ordering::Acquire))
    }

    pub fn lookup_session(&self, session_key: &str) -> Option<usize> {
        self.sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(session_key)
    }

    pub fn bind_session(&self, session_key: String, dp_rank: usize) {
        self.sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bind(session_key, dp_rank);
    }

    pub fn bind_session_with_prefix(
        &self,
        session_key: String,
        dp_rank: usize,
        prefix_hash: Option<u64>,
    ) {
        self.sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bind_with_prefix(session_key, dp_rank, prefix_hash);
    }

    /// Removes any recorded local worker / prefix binding for `session_key` (e.g. when the
    /// session escalates to cloud so stale Turn-0 local KV does not pull later turns back).
    pub fn unbind_session(&self, session_key: &str) {
        self.sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(session_key);
    }

    /// Returns true only when `session_key` has a bound worker whose last recorded prefix block
    /// is still KV-resident and backed by a live Mamba/GDN checkpoint in `prefix_dir`.
    pub fn has_warm_local_kv(&self, session_key: &str) -> bool {
        let entry = self
            .sessions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_with_prefix(session_key);
        let Some((rank, Some(prefix_hash))) = entry else {
            return false;
        };
        self.prefix_dir.is_checkpoint_live(rank, prefix_hash)
    }

    /// Selects a worker and atomically acquires an [`InflightGuard`] on it.
    pub fn select_and_acquire(
        self: &Arc<Self>,
        mut samples: Vec<WorkerLoadSample>,
        lora_id: i32,
        prompt_tokens: &[i32],
        session_key: Option<&str>,
    ) -> Option<(usize, InflightGuard)> {
        // Compute prefix matches outside `select_lock` so heavy prompts never block
        // concurrent routing decisions while hashing.
        let matched = if self.policy == DpRoutingPolicy::Prefix && !prompt_tokens.is_empty() {
            self.prefix_dir
                .match_prefix_tokens_per_worker(samples.len(), lora_id, prompt_tokens)
        } else {
            Vec::new()
        };
        let l2_matched_tokens = if self.policy == DpRoutingPolicy::Prefix
            && !prompt_tokens.is_empty()
        {
            self.l2_pool
                .as_ref()
                .and_then(|pool| {
                    if lora_id >= 0 {
                        let salted = crate::lora::salt_radix_key_for_lora(prompt_tokens, lora_id);
                        pool.peek_longest_match(lora_id, &salted, 0)
                    } else {
                        pool.peek_longest_match(lora_id, prompt_tokens, 0)
                    }
                })
                .map_or(0, |(len, _)| len)
        } else {
            0
        };
        let pinned_worker = session_key.and_then(|k| self.lookup_session(k));

        let (chosen, uncached_prompt_tokens) = {
            let _guard = self.select_lock.lock().unwrap_or_else(|e| e.into_inner());
            for (i, sample) in samples.iter_mut().enumerate() {
                sample.router_inflight = self.inflight_count(i);
                sample.router_inflight_prefill_tokens = self.inflight_prefill_tokens(i);
            }
            let cursor = self.cursor.fetch_add(1, Ordering::Relaxed);
            let chosen = select_dp_worker_with_l2(
                &samples,
                &DpRouteContext {
                    policy: self.policy,
                    prompt_tokens: prompt_tokens.len(),
                    matched_tokens: &matched,
                    pinned_worker,
                    tie_break_cursor: cursor,
                },
                l2_matched_tokens,
            )?;
            let matched_on_chosen = matched
                .get(chosen)
                .copied()
                .unwrap_or(0)
                .max(l2_matched_tokens);
            let uncached_prompt_tokens = prompt_tokens.len().saturating_sub(matched_on_chosen);
            self.inflight[chosen].fetch_add(1, Ordering::AcqRel);
            if uncached_prompt_tokens > 0 {
                self.inflight_prefill_tokens[chosen]
                    .fetch_add(uncached_prompt_tokens, Ordering::AcqRel);
            }
            (chosen, uncached_prompt_tokens)
        };

        // Preserve an existing healthy session binding on transient saturation spillover;
        // only bind when the session is new or its previous worker is unhealthy.
        if let Some(k) = session_key {
            let keep_existing = pinned_worker
                .is_some_and(|p| p != chosen && samples.get(p).is_some_and(|s| s.healthy));
            if !keep_existing {
                let prefix_hash = compute_last_prefix_hash(lora_id, prompt_tokens);
                self.bind_session_with_prefix(k.to_owned(), chosen, prefix_hash);
            }
        }

        let prefill = (uncached_prompt_tokens > 0).then(|| {
            Arc::new(PrefillTokenGuard {
                counter: Arc::clone(self),
                dp_rank: chosen,
                remaining: AtomicUsize::new(uncached_prompt_tokens),
            })
        });
        Some((
            chosen,
            InflightGuard {
                counter: Arc::clone(self),
                dp_rank: chosen,
                prefill,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idle_worker() -> WorkerLoadSample {
        WorkerLoadSample {
            healthy: true,
            active_requests: 0,
            waiting_requests: 0,
            router_inflight: 0,
            router_inflight_prefill_tokens: 0,
            max_num_seqs: 16,
            kv_token_capacity: 0,
            active_kv_util: 0.0,
        }
    }

    fn busy_worker(active: usize, waiting: usize, kv_util: f64) -> WorkerLoadSample {
        WorkerLoadSample {
            healthy: true,
            active_requests: active,
            waiting_requests: waiting,
            router_inflight: 0,
            router_inflight_prefill_tokens: 0,
            max_num_seqs: 16,
            kv_token_capacity: 0,
            active_kv_util: kv_util,
        }
    }

    #[test]
    fn prefix_directory_insert_evict_and_lora_isolation() {
        let base = crate::lora::BASE_MODEL_LORA_ID;
        let dir = DpPrefixDirectory::new();
        let seq: Vec<i32> = (0..1024).collect();
        dir.record_insert(0, base, &seq);
        dir.record_insert(2, base, &seq[..512]);
        dir.record_insert(1, 7, &seq); // different LoRA adapter

        // Base model (-1): worker 0 matches 1024, worker 1 matches 0, worker 2 matches 512, worker 3 matches 0.
        assert_eq!(
            dir.match_prefix_tokens_per_worker(4, base, &seq),
            vec![1024, 0, 512, 0]
        );
        // LoRA 7: only worker 1 matches.
        assert_eq!(
            dir.match_prefix_tokens_per_worker(4, 7, &seq),
            vec![0, 1024, 0, 0]
        );

        // Evict the tail 512 tokens from worker 0 -> drops to 512.
        let all_hashes = compute_chained_prefix_hashes(base, &seq);
        dir.record_evict_hashes(0, &all_hashes[8..]);
        assert_eq!(
            dir.match_prefix_tokens_per_worker(4, base, &seq),
            vec![512, 0, 512, 0]
        );

        // Clear worker 2 -> worker 2 drops to 0 while worker 0 stays 512.
        dir.clear_worker(2);
        assert_eq!(
            dir.match_prefix_tokens_per_worker(4, base, &seq),
            vec![512, 0, 0, 0]
        );
    }

    #[test]
    fn staggered_three_agents_shared_2k_harness_spreads_on_dp2_and_pins_turns() {
        let dir = DpPrefixDirectory::new();
        let harness: Vec<i32> = (100..2148).collect(); // 2,048 tokens (32 blocks)

        // Turn 1 of Agent A (3K prompt): both GPUs idle -> GPU 0.
        let mut agent_a = harness.clone();
        agent_a.extend(10_000..11_024);
        let matched = dir.match_prefix_tokens_per_worker(2, 0, &agent_a);
        let w_a1 = select_dp_worker(
            &[idle_worker(), idle_worker()],
            &DpRouteContext {
                policy: DpRoutingPolicy::Prefix,
                prompt_tokens: agent_a.len(),
                matched_tokens: &matched,
                pinned_worker: None,
                tie_break_cursor: 0,
            },
        );
        assert_eq!(w_a1, Some(0));
        dir.record_insert(0, 0, &agent_a);

        // Turn 1 of Agent B (3K prompt, shares 2K harness): GPU 0 is busy, GPU 1 is idle.
        // Idle-GPU spread guard MUST send Agent B to GPU 1 instead of piling onto GPU 0!
        let mut agent_b = harness.clone();
        agent_b.extend(20_000..21_024);
        let matched = dir.match_prefix_tokens_per_worker(2, 0, &agent_b);
        assert_eq!(matched, vec![2048, 0]);
        let w_b1 = select_dp_worker(
            &[busy_worker(1, 0, 0.05), idle_worker()],
            &DpRouteContext {
                policy: DpRoutingPolicy::Prefix,
                prompt_tokens: agent_b.len(),
                matched_tokens: &matched,
                pinned_worker: None,
                tie_break_cursor: 1,
            },
        );
        assert_eq!(w_b1, Some(1));
        dir.record_insert(1, 0, &agent_b);

        // Turn 1 of Agent C (3K prompt, shares 2K harness): both GPUs now match 2048 -> tied on prefix,
        // routes to whichever GPU has lower load/KV.
        let mut agent_c = harness.clone();
        agent_c.extend(30_000..31_024);
        let matched = dir.match_prefix_tokens_per_worker(2, 0, &agent_c);
        assert_eq!(matched, vec![2048, 2048]);
        let w_c1 = select_dp_worker(
            &[busy_worker(2, 0, 0.15), busy_worker(1, 0, 0.05)],
            &DpRouteContext {
                policy: DpRoutingPolicy::Prefix,
                prompt_tokens: agent_c.len(),
                matched_tokens: &matched,
                pinned_worker: None,
                tie_break_cursor: 2,
            },
        );
        assert_eq!(w_c1, Some(1));

        // Turn 2 of Agent A (10K prompt: 9K cached on GPU 0, only 2K on GPU 1):
        // Even if GPU 0 has 1 active request and GPU 1 is idle, Agent A's 90% / 9K continuation
        // stays pinned to GPU 0!
        agent_a.extend(11_024..18_000);
        dir.record_insert(0, 0, &agent_a);
        let mut agent_a_turn2 = agent_a.clone();
        agent_a_turn2.extend(18_000..18_512);
        let matched = dir.match_prefix_tokens_per_worker(2, 0, &agent_a_turn2);
        assert!(matched[0] >= 9000 && matched[1] == 2048);
        let w_a2 = select_dp_worker(
            &[busy_worker(1, 0, 0.10), idle_worker()],
            &DpRouteContext {
                policy: DpRoutingPolicy::Prefix,
                prompt_tokens: agent_a_turn2.len(),
                matched_tokens: &matched,
                pinned_worker: None,
                tie_break_cursor: 3,
            },
        );
        assert_eq!(w_a2, Some(0));
    }

    #[test]
    fn dp3_and_dp4_spread_and_spillover_on_kv_saturation() {
        // 3× GPUs: 3 staggered agents spread across GPUs 0, 1, 2.
        let mut workers = vec![idle_worker(); 3];
        let w0 = select_dp_worker(
            &workers,
            &DpRouteContext {
                policy: DpRoutingPolicy::Prefix,
                prompt_tokens: 3000,
                matched_tokens: &[0, 0, 0],
                pinned_worker: None,
                tie_break_cursor: 0,
            },
        );
        assert_eq!(w0, Some(0));
        workers[0] = busy_worker(1, 0, 0.05);

        let w1 = select_dp_worker(
            &workers,
            &DpRouteContext {
                policy: DpRoutingPolicy::Prefix,
                prompt_tokens: 3000,
                matched_tokens: &[2048, 0, 0],
                pinned_worker: None,
                tie_break_cursor: 1,
            },
        );
        assert_eq!(w1, Some(1));
        workers[1] = busy_worker(1, 0, 0.05);

        let w2 = select_dp_worker(
            &workers,
            &DpRouteContext {
                policy: DpRoutingPolicy::Prefix,
                prompt_tokens: 3000,
                matched_tokens: &[2048, 2048, 0],
                pinned_worker: None,
                tie_break_cursor: 2,
            },
        );
        assert_eq!(w2, Some(2));

        // 4× GPUs: GPU 0 has a huge prefix match (32K) AND a session pin, but is KV-saturated (0.95)
        // -> hard admission guard spills to the least-loaded healthy GPU (GPU 3).
        let dp4_workers = vec![
            busy_worker(2, 1, 0.95), // saturated
            busy_worker(2, 0, 0.40),
            busy_worker(2, 0, 0.50),
            busy_worker(1, 0, 0.20), // freest
        ];
        let spilled = select_dp_worker(
            &dp4_workers,
            &DpRouteContext {
                policy: DpRoutingPolicy::Prefix,
                prompt_tokens: 34_000,
                matched_tokens: &[32_768, 2048, 2048, 2048],
                pinned_worker: Some(0),
                tie_break_cursor: 0,
            },
        );
        assert_eq!(spilled, Some(3));
    }

    #[test]
    fn inflight_guard_spreads_simultaneous_burst_before_telemetry_ticks() {
        let router = DpRouterCore::new(4, DpRoutingPolicy::Prefix);
        let prompt: Vec<i32> = (0..256).collect();
        let samples = vec![idle_worker(); 4];

        let mut guards = Vec::new();
        let mut chosen = Vec::new();
        for _ in 0..4 {
            let (idx, guard) = router
                .select_and_acquire(samples.clone(), 0, &prompt, None)
                .expect("worker");
            chosen.push(idx);
            guards.push(guard);
        }
        assert_eq!(chosen, vec![0, 1, 2, 3]);
        assert_eq!(router.inflight_count(0), 1);
        drop(guards);
        assert_eq!(router.inflight_count(0), 0);
    }

    #[test]
    fn mamba_radix_cache_observer_syncs_insert_evict_and_reset() {
        let base = crate::lora::BASE_MODEL_LORA_ID;
        let dir = Arc::new(DpPrefixDirectory::new());
        let mut cache0 = crate::radix::MambaRadixCache::new(16, 64);
        let mut cache1 = crate::radix::MambaRadixCache::new(16, 64);
        cache0.set_dp_prefix_observer(0, Arc::clone(&dir));
        cache1.set_dp_prefix_observer(1, Arc::clone(&dir));

        let seq_a: Vec<i32> = (0..256).collect();
        let pages_a: Vec<i32> = (0..16).collect();
        cache0.insert(&seq_a, &pages_a, &[], 0, 1);

        let mut seq_b = seq_a[..128].to_vec();
        seq_b.extend(500..628);
        let pages_b: Vec<i32> = (100..116).collect();
        cache1.insert(&seq_b, &pages_b, &[], 0, 2);

        // Each worker only has a live Mamba checkpoint at its terminal token (256), not at
        // the divergence point (128), so checkpoint-aware matching accurately reports 0 for
        // the non-matching branch.
        assert_eq!(
            dir.match_prefix_tokens_per_worker(2, base, &seq_a),
            vec![256, 0]
        );
        assert_eq!(
            dir.match_prefix_tokens_per_worker(2, base, &seq_b),
            vec![0, 256]
        );

        // Evict all pages from cache0 -> worker 0's entries vanish while worker 1's stay intact.
        let _ = cache0.evict_full_pages(16);
        assert_eq!(
            dir.match_prefix_tokens_per_worker(2, base, &seq_a),
            vec![0, 0]
        );
        assert_eq!(
            dir.match_prefix_tokens_per_worker(2, base, &seq_b),
            vec![0, 256]
        );

        // LoRA insert + evict also matches raw unsalted tokens queried with that lora_id.
        cache0.active_lora_id = 3;
        cache0.insert(&seq_a, &pages_a, &[], 3, 0);
        assert_eq!(
            dir.match_prefix_tokens_per_worker(2, 3, &seq_a),
            vec![256, 0]
        );
        assert_eq!(
            dir.match_prefix_tokens_per_worker(2, base, &seq_a),
            vec![0, 0]
        );
        let _ = cache0.evict_full_pages(16);
        assert_eq!(dir.match_prefix_tokens_per_worker(2, 3, &seq_a), vec![0, 0]);

        // Reset cache1 -> directory becomes completely empty.
        cache1.reset();
        assert_eq!(dir.tracked_block_count(), 0);
    }

    #[test]
    fn heterogeneous_heavy_prefill_deflects_short_requests_to_other_gpu() {
        let router = DpRouterCore::new(2, DpRoutingPolicy::Prefix);
        let heavy_prompt: Vec<i32> = (0..24_576).collect();
        let short_prompt: Vec<i32> = (50_000..50_064).collect();
        let samples = vec![idle_worker(); 2];

        // Heavy 24K prompt lands on worker 0 (adds ~12 sequence-slots of prefill work).
        let (w_heavy, g_heavy) = router
            .select_and_acquire(
                samples.clone(),
                crate::lora::BASE_MODEL_LORA_ID,
                &heavy_prompt,
                None,
            )
            .unwrap();
        assert_eq!(w_heavy, 0);
        assert_eq!(router.inflight_prefill_tokens(0), 24_576);

        // Next 8 short requests should ALL deflect to worker 1 rather than stalling behind
        // worker 0's 24K prefill!
        let mut short_guards = Vec::new();
        for _ in 0..8 {
            let (w, g) = router
                .select_and_acquire(
                    samples.clone(),
                    crate::lora::BASE_MODEL_LORA_ID,
                    &short_prompt,
                    None,
                )
                .unwrap();
            assert_eq!(
                w, 1,
                "short request must not stall behind 24K prefill on GPU 0"
            );
            short_guards.push(g);
        }

        // Dropping all guards resets both inflight counts and prefill token counters to 0.
        drop(short_guards);
        drop(g_heavy);
        assert_eq!(router.inflight_count(0), 0);
        assert_eq!(router.inflight_count(1), 0);
        assert_eq!(router.inflight_prefill_tokens(0), 0);
        assert_eq!(router.inflight_prefill_tokens(1), 0);
    }

    #[test]
    fn total_load_does_not_double_count_waiting_and_prefill_guard_releases_before_decode() {
        let w = WorkerLoadSample {
            healthy: true,
            active_requests: 12,
            waiting_requests: 4,
            router_inflight: 16,
            router_inflight_prefill_tokens: 0,
            max_num_seqs: 16,
            kv_token_capacity: 0,
            active_kv_util: 0.2,
        };
        assert_eq!(w.total_load(), 16);

        let router = DpRouterCore::new(2, DpRoutingPolicy::Prefix);
        let heavy: Vec<i32> = (0..16_384).collect();
        let (rank, guard) = router
            .select_and_acquire(
                vec![idle_worker(); 2],
                crate::lora::BASE_MODEL_LORA_ID,
                &heavy,
                None,
            )
            .unwrap();
        assert_eq!(rank, 0);
        assert_eq!(router.inflight_count(0), 1);
        assert_eq!(router.inflight_prefill_tokens(0), 16_384);

        // Releasing prefill guard clears prefill weight while request stays in decode.
        let pg = guard.prefill_guard().unwrap();
        pg.release();
        pg.release(); // idempotent
        assert_eq!(router.inflight_prefill_tokens(0), 0);
        assert_eq!(router.inflight_count(0), 1);

        drop(guard);
        assert_eq!(router.inflight_count(0), 0);
    }

    #[test]
    fn both_idle_shallow_harness_warms_cold_gpu_and_unique_continuation_stays_pinned() {
        // Both GPUs idle: GPU 0 has 2K harness cached, GPU 1 is cold (0).
        // New agent Turn 0 (3K prompt, only 2K harness match < 85%) warms cold GPU 1!
        let workers_both_idle = vec![idle_worker(), idle_worker()];
        let turn0_new_agent = select_dp_worker(
            &workers_both_idle,
            &DpRouteContext {
                policy: DpRoutingPolicy::Prefix,
                prompt_tokens: 3000,
                matched_tokens: &[2048, 0],
                pinned_worker: None,
                tie_break_cursor: 0,
            },
        );
        assert_eq!(turn0_new_agent, Some(1));

        // Now both GPUs have the 2K harness; GPU 0 is lightly busy (1 decode, 0 prefill)
        // with Agent A's 2.8K Turn-2 history while GPU 1 is idle (2K harness only).
        // Agent A Turn 2 (3.2K prompt, 2.8K matched on GPU 0 = 87.5%) stays pinned on GPU 0!
        let workers_one_busy = vec![busy_worker(1, 0, 0.1), idle_worker()];
        let turn2_agent_a = select_dp_worker(
            &workers_one_busy,
            &DpRouteContext {
                policy: DpRoutingPolicy::Prefix,
                prompt_tokens: 3200,
                matched_tokens: &[2816, 2048],
                pinned_worker: None,
                tie_break_cursor: 1,
            },
        );
        assert_eq!(turn2_agent_a, Some(0));
    }

    #[test]
    fn mamba_checkpoint_tombstoning_falls_back_to_live_ancestor_and_capacity_filter_excludes_small_gpu()
     {
        let base = crate::lora::BASE_MODEL_LORA_ID;
        let dir = Arc::new(DpPrefixDirectory::new());
        let mut cache0 = crate::radix::MambaRadixCache::new(16, 64);
        cache0.set_dp_prefix_observer(0, Arc::clone(&dir));

        // Insert 3 chained turns: 128 -> 256 -> 384 tokens (checkpoints at slots 0, 1, 2).
        let seq: Vec<i32> = (1..=384).collect();
        let pages: Vec<i32> = (0..24).collect();
        cache0.insert(&seq[..128], &pages[..8], &[], 0, 0);
        cache0.insert(&seq[..256], &pages[..16], &[], 1, 0);
        cache0.insert(&seq[..384], &pages[..24], &[], 2, 0);

        // Before tombstoning, querying 256 tokens matches 256 on worker 0.
        assert_eq!(
            dir.match_prefix_tokens_per_worker(2, base, &seq[..256]),
            vec![256, 0]
        );

        // Tombstone slot 1 (the internal node at 256 tokens) without retiring KV pages.
        let _ = cache0.invalidate_mamba_slot(1);

        // Now querying 256 tokens steps back to the live ancestor checkpoint at 128 tokens!
        // Meanwhile querying the full 384 tokens still matches the live leaf checkpoint at 384!
        assert_eq!(
            dir.match_prefix_tokens_per_worker(2, base, &seq[..256]),
            vec![128, 0]
        );
        assert_eq!(
            dir.match_prefix_tokens_per_worker(2, base, &seq[..384]),
            vec![384, 0]
        );

        // Heterogeneous GPU KV capacity filter: worker 0 has 16K cap, worker 1 has 64K cap.
        let mut small = idle_worker();
        small.kv_token_capacity = 16_384;
        let mut large = idle_worker();
        large.kv_token_capacity = 65_536;
        let chosen = select_dp_worker(
            &[small, large],
            &DpRouteContext {
                policy: DpRoutingPolicy::Prefix,
                prompt_tokens: 32_768,
                matched_tokens: &[16_384, 0],
                pinned_worker: None,
                tie_break_cursor: 0,
            },
        );
        assert_eq!(chosen, Some(1));

        // Boundary & RoundRobin capacity filter: prompt == 16_384 leaves 0 generation room on
        // `small`, so both RoundRobin and Prefix must pick `large`.
        for policy in [DpRoutingPolicy::RoundRobin, DpRoutingPolicy::Prefix] {
            assert_eq!(
                select_dp_worker(
                    &[small, large],
                    &DpRouteContext {
                        policy,
                        prompt_tokens: 16_384,
                        matched_tokens: &[16_384, 0],
                        pinned_worker: None,
                        tie_break_cursor: 0,
                    },
                ),
                Some(1)
            );
        }
    }

    #[test]
    fn l2_backed_6k_shared_harness_spreads_to_idle_gpu_and_caps_mtp_busy_stack() {
        let base = crate::lora::BASE_MODEL_LORA_ID;
        let l2 = Arc::new(crate::dp_prefix_pool::SharedDpPrefixPool::new(
            64 * 1024 * 1024,
            16,
        ));
        let harness_6k: Vec<i32> = (1..=6144).collect();
        assert!(l2.insert(crate::dp_prefix_pool::SharedPrefixEntry::new(
            base,
            harness_6k.clone(),
            harness_6k.len() / 16,
            vec![vec![0x11; 1024]],
            vec![],
            Some(vec![0x22; 1024]),
            0,
        )));

        let router = DpRouterCore::with_l2_pool(2, DpRoutingPolicy::Prefix, Some(Arc::clone(&l2)));
        router.prefix_dir.record_insert(0, base, &harness_6k);

        // Agent B arrives with the 6K shared harness + 512 unique tokens (6,656 total, >92% match
        // on GPU 0) while GPU 0 is busy (1 active) and GPU 1 is idle (cold L1, warm L2).
        // Because L2 holds all 6,144 harness tokens, GPU 1 must be chosen and charged only
        // 512 uncached prefill tokens!
        let mut agent_b = harness_6k.clone();
        agent_b.extend(90_000..90_512);
        let (chosen_b, guard_b) = router
            .select_and_acquire(
                vec![busy_worker(1, 0, 0.10), idle_worker()],
                base,
                &agent_b,
                None,
            )
            .expect("worker");
        assert_eq!(
            chosen_b, 1,
            "6K shared harness backed by L2 must spread to idle GPU 1 instead of stacking on GPU 0"
        );
        assert_eq!(
            router.inflight_prefill_tokens(1),
            512,
            "L2 hydration leaves only the 512-token unique suffix as uncached prefill load"
        );
        drop(guard_b);

        // Genuine Turn-2 continuation of Agent A on GPU 0 (6K harness + 2K unique Turn 1 = 8,192
        // cached on GPU 0 vs 6,144 in L2) stays pinned on GPU 0 when load < 4!
        let mut agent_a_t1 = harness_6k.clone();
        agent_a_t1.extend(50_000..52_048);
        router.prefix_dir.record_insert(0, base, &agent_a_t1);
        let mut agent_a_t2 = agent_a_t1.clone();
        agent_a_t2.extend(52_048..52_560);
        let (chosen_a2, guard_a2) = router
            .select_and_acquire(
                vec![busy_worker(2, 0, 0.15), idle_worker()],
                base,
                &agent_a_t2,
                None,
            )
            .expect("worker");
        assert_eq!(
            chosen_a2, 0,
            "genuine multi-turn continuation (> L2 harness + 256) must stay pinned on GPU 0"
        );
        drop(guard_a2);

        // Once GPU 0 already has 4 active MTP slots (`IDLE_SPREAD_MAX_BUSY_STACK = 4`) while GPU 1
        // is completely idle, a 5th request spills to idle GPU 1 rather than knocking GPU 0 out
        // of 4-slot MTP-3 into 1-tok/step plain decode.
        let (chosen_fifth, _guard5) = router
            .select_and_acquire(
                vec![busy_worker(4, 0, 0.25), idle_worker()],
                base,
                &agent_a_t2,
                None,
            )
            .expect("worker");
        assert_eq!(chosen_fifth, 1);
    }

    #[test]
    fn has_warm_local_kv_tracks_live_kv_and_gdn_checkpoint_residency() {
        let router = DpRouterCore::new(2, DpRoutingPolicy::Prefix);
        let prompt: Vec<i32> = (100..228).collect(); // 2 full 64-token blocks
        let hashes = compute_chained_prefix_hashes(0, &prompt);
        let last_hash = *hashes.last().unwrap();

        // Bound session without resident radix block is NOT warm.
        router.bind_session_with_prefix("sess-1".to_string(), 0, Some(last_hash));
        assert!(!router.has_warm_local_kv("sess-1"));

        // Inserting KV + GDN checkpoint on rank 0 makes it warm.
        router.prefix_dir.record_insert(0, 0, &prompt);
        assert!(router.has_warm_local_kv("sess-1"));

        // Tombstoning the GDN checkpoint immediately clears warm status even if KV remains.
        router.prefix_dir.record_tombstone_hash(0, last_hash);
        assert!(!router.has_warm_local_kv("sess-1"));

        // Re-inserting then clearing the worker (reset) also clears warm status.
        router.prefix_dir.record_insert(0, 0, &prompt);
        assert!(router.has_warm_local_kv("sess-1"));
        router.prefix_dir.clear_worker(0);
        assert!(!router.has_warm_local_kv("sess-1"));
    }

    #[test]
    fn compute_last_prefix_hash_matches_chained_and_session_affinity_preserves_prefix() {
        for lora_id in [-1, 0, 3] {
            assert_eq!(compute_last_prefix_hash(lora_id, &[1, 2, 3]), None);
            for len in [64usize, 128, 192, 205] {
                let toks: Vec<i32> = (0..len as i32).map(|i| i * 7 + 11).collect();
                assert_eq!(
                    compute_last_prefix_hash(lora_id, &toks),
                    compute_chained_prefix_hashes(lora_id, &toks)
                        .last()
                        .copied()
                );
            }
        }

        let router = DpRouterCore::new(2, DpRoutingPolicy::Prefix);
        let turn0: Vec<i32> = (10..150).collect(); // 2 complete 64-token blocks
        let (r0, g0) = router
            .select_and_acquire(
                vec![idle_worker(), idle_worker()],
                -1,
                &turn0,
                Some("sess:a"),
            )
            .expect("turn0");
        drop(g0);
        router.prefix_dir.record_insert(r0, -1, &turn0);
        assert!(router.has_warm_local_kv("sess:a"));

        // Short `<64`-token follow-up on the SAME worker preserves the prior prefix hash.
        let short_turn: Vec<i32> = (1..20).collect();
        let (r1, g1) = router
            .select_and_acquire(
                vec![idle_worker(), idle_worker()],
                -1,
                &short_turn,
                Some("sess:a"),
            )
            .expect("short turn");
        assert_eq!(r1, r0);
        drop(g1);
        assert!(
            router.has_warm_local_kv("sess:a"),
            "short turn on same worker must not wipe existing prefix hash"
        );

        // Transient saturation spillover onto the healthy peer preserves `(r0, prefix_hash)`.
        let mut sat = idle_worker();
        sat.waiting_requests = sat.max_num_seqs;
        let samples = if r0 == 0 {
            vec![sat, idle_worker()]
        } else {
            vec![idle_worker(), sat]
        };
        let other_turn: Vec<i32> = (500..650).collect();
        let (r_spill, g_spill) = router
            .select_and_acquire(samples, -1, &other_turn, Some("sess:a"))
            .expect("spillover");
        assert_ne!(r_spill, r0);
        drop(g_spill);
        assert_eq!(router.lookup_session("sess:a"), Some(r0));
        assert!(
            router.has_warm_local_kv("sess:a"),
            "transient saturation spillover must preserve healthy home worker + prefix hash"
        );

        // Unhealthy home worker failover onto peer with `<64`-token prompt clears stale hash.
        let mut dead = idle_worker();
        dead.healthy = false;
        let dead_samples = if r0 == 0 {
            vec![dead, idle_worker()]
        } else {
            vec![idle_worker(), dead]
        };
        let (r_failover, _g_fail) = router
            .select_and_acquire(dead_samples, -1, &short_turn, Some("sess:a"))
            .expect("failover");
        assert_ne!(r_failover, r0);
        assert!(
            !router.has_warm_local_kv("sess:a"),
            "failover to another worker without a resident block must clear stale prefix hash"
        );
    }
}
