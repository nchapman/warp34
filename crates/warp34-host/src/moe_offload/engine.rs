use super::*;
use crate::loader::SafetensorsArchive;

/// Maximum batch token count for `MoeOffloadMode::Auto` to select `GpuLru` when misses fit in staging.
const TIERED_MOE_AUTO_GPU_LRU_MAX_TOKENS: usize = 32;
/// Maximum prefill token count that fits cold-miss staging in a single GPU chunk (`<= 384` tokens).
const TIERED_MOE_PREFILL_SINGLE_CHUNK_MAX_TOKENS: usize = 384;
/// Small-batch threshold (`<= 16` tokens) for `StreamedPrefill` CPU-bridge share tuning on AVX2 hosts.
const TIERED_MOE_PREFILL_SMALL_BATCH_MAX_TOKENS: usize = 16;
/// Percentage (`74%`) of cold misses delegated to the CPU bridge for `<= 384`-token batches on AVX-512 hosts
/// (`~38 GB/s` 16-core AVX-512 VNNI DDR5 vs `~13.4 GB/s` PCIe 4.0 x8 => `38 / (38 + 13.4) = 73.9%`).
const TIERED_MOE_PREFILL_AVX512_SINGLE_CHUNK_CPU_SHARE_PCT: usize = 74;
/// Percentage (`35%`) of cold misses delegated to the CPU bridge for `<= 16`-token batches on AVX2 hosts.
const TIERED_MOE_PREFILL_AVX2_SMALL_CPU_SHARE_PCT: usize = 35;
/// Percentage (`45%`) of cold misses delegated to the CPU bridge for `17..=384`-token batches on AVX2 hosts.
const TIERED_MOE_PREFILL_AVX2_SINGLE_CHUNK_CPU_SHARE_PCT: usize = 45;
/// Percentage (`70%`) of cold misses delegated to the CPU bridge for `> 384`-token batches on AVX-512 hosts
/// (`~38 GB/s` 16-core AVX-512 VNNI DDR5 vs `~13.4 GB/s` PCIe 4.0 x8).
const TIERED_MOE_PREFILL_AVX512_MULTI_CHUNK_CPU_SHARE_PCT: usize = 70;
/// Percentage (`38%`) of cold misses delegated to the CPU bridge for `> 384`-token batches on AVX2 hosts.
const TIERED_MOE_PREFILL_AVX2_MULTI_CHUNK_CPU_SHARE_PCT: usize = 38;
/// Maximum routed tokens per cold expert eligible for CPU evaluation in `<= 384`-token prefill batches.
const TIERED_MOE_PREFILL_SINGLE_CHUNK_MAX_TOK_PER_JOB: usize = 16;
/// Maximum routed tokens per cold expert eligible for CPU evaluation in `> 384`-token prefill batches
/// (`prefill_tasks` / `eval_expert_vnni_u4` supports `1..=512` tokens per expert).
const TIERED_MOE_PREFILL_MULTI_CHUNK_MAX_TOK_PER_JOB: usize = 256;

/// Executes a tiered 512-expert MoE layer across `TP=1` or `TP=2 / EP=2` in `GpuLru`
/// or double-buffered `StreamedPrefill` mode (with optional SIMD CPU bridge co-scheduling).
pub struct TieredMoeEngine;

pub type PreRoutedHook<'a> = &'a mut dyn FnMut(&crate::cuda::CudaStream) -> crate::cuda::Result<()>;

impl TieredMoeEngine {
    /// Pure device-side CUDA-Graph-safe `GpuLru` execution for `num_tokens <= 16`.
    /// Uses `warp34_moe_gpu_lru_update_and_pull` to update on-device LRU tables and pull any
    /// missed experts over zero-copy PCIe from `store.mapped_dev_ptr()` (when non-zero),
    /// followed by `warp34_moe_w4a16_mlp_f16`.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_layer_device_lru(
        store: &HostExpertStore,
        cache: &mut HotExpertCache,
        ws: &TieredMoeWorkspace,
        compute_stream: &crate::cuda::CudaStream,
        x_addr: u64,
        d_topk_ids_addr: u64,
        d_topk_weights_addr: u64,
        shared_expert_out_addr: u64,
        shared_expert_gate_addr: u64,
        out_addr: u64,
        num_tokens: usize,
        top_k: usize,
    ) -> crate::cuda::Result<()> {
        Self::execute_layer_device_lru_with_hook(
            store,
            cache,
            ws,
            compute_stream,
            x_addr,
            d_topk_ids_addr,
            d_topk_weights_addr,
            shared_expert_out_addr,
            shared_expert_gate_addr,
            out_addr,
            num_tokens,
            top_k,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_layer_device_lru_with_hook(
        store: &HostExpertStore,
        cache: &mut HotExpertCache,
        ws: &TieredMoeWorkspace,
        compute_stream: &crate::cuda::CudaStream,
        x_addr: u64,
        d_topk_ids_addr: u64,
        d_topk_weights_addr: u64,
        shared_expert_out_addr: u64,
        shared_expert_gate_addr: u64,
        out_addr: u64,
        num_tokens: usize,
        top_k: usize,
        mut pre_routed_hook: Option<PreRoutedHook<'_>>,
    ) -> crate::cuda::Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        if num_tokens > ws.max_tokens || top_k > ws.top_k {
            return Err(crate::cuda::CudaError::new(
                -1,
                "execute_layer_device_lru batch exceeds TieredMoeWorkspace capacity",
            ));
        }
        let k_hot = cache.slots.capacity;
        let ex = compute_stream.exec(ws.d_scratch.addr(), ws.d_scratch.len_bytes);
        if k_hot >= cache.expert_ids.len() {
            if let Some(hook) = pre_routed_hook.as_deref_mut() {
                hook(compute_stream)?;
            }
            let total_pairs = num_tokens * top_k;
            crate::cuda::check_rc(
                // SAFETY: `d_topk_ids_addr`, `d_expert_to_slot`, and `d_remapped_topk_ids[0]` are
                // live device buffers sized for `total_pairs` and `cache.expert_ids.len()`.
                unsafe {
                    warp34_kernels::ffi::warp34_moe_remap_topk_ids_i32(
                        &ex,
                        d_topk_ids_addr as *const i32,
                        cache.d_expert_to_slot.addr() as *const i32,
                        ws.d_remapped_topk_ids[0].addr() as *mut i32,
                        total_pairs as i32,
                        cache.expert_ids.start as i32,
                        cache.expert_ids.len() as i32,
                    )
                },
                "warp34_moe_remap_topk_ids_i32",
            )?;
            return cache.slots.launch_moe_w4a16(
                &ex,
                x_addr,
                ws.d_remapped_topk_ids[0].addr(),
                d_topk_weights_addr,
                shared_expert_out_addr,
                shared_expert_gate_addr,
                ws.d_interm_buf.addr(),
                out_addr,
                num_tokens,
                top_k,
            );
        }
        if let Some(ref mailbox) = cache.bridge_mailbox
            && num_tokens <= TIERED_MOE_CPU_BRIDGE_MAX_DECODE_TOKENS
            && top_k <= TIERED_MOE_CPU_BRIDGE_MAX_TOP_K
            && (cache.ep_size <= 1
                || num_tokens >= 2
                || store.mapped_dev_ptr() == 0
                || cache.slots.capacity.saturating_sub(cache.k_static_pinned) < num_tokens * top_k)
        {
            if cache.k_static < k_hot && store.mapped_dev_ptr() != 0 {
                cache.device_lru_dirty = true;
            }
            let req_ptr = mailbox.request_ptr();
            let resp_ptr = mailbox.response_ptr();
            let gpu_share = if cache.k_static < k_hot && store.mapped_dev_ptr() != 0 {
                if crate::moe_cpu_bridge::has_avx512() && k_hot >= 64 {
                    0.30f32
                } else if crate::moe_cpu_bridge::has_avx512() || num_tokens == 1 {
                    TIERED_MOE_CPU_BRIDGE_COLD_WEIGHT_THRESHOLD
                } else {
                    TIERED_MOE_CPU_BRIDGE_AVX2_GPU_SHARE_FRAC
                }
            } else {
                0.0f32
            };
            let use_overlapped_pull = cache.k_static < k_hot
                && store.mapped_dev_ptr() != 0
                && crate::moe_cpu_bridge::has_avx512()
                && num_tokens >= 1;
            let hybrid_desc = warp34_kernels::ffi::Warp34MoeHybridDesc {
                d_req_slot: req_ptr,
                x_f16: x_addr as *const core::ffi::c_void,
                global_topk_ids: d_topk_ids_addr as *const i32,
                topk_weights: d_topk_weights_addr as *const f32,
                expert_to_slot: cache.d_expert_to_slot.addr() as *mut i32,
                slot_to_expert: cache.d_slot_to_expert.addr() as *mut i32,
                slot_last_used: cache.d_slot_last_used.addr() as *mut u64,
                step_counter: cache.d_step_counter.addr() as *mut u64,
                expert_freq: cache.d_expert_freq.addr() as *mut u8,
                remapped_topk_ids: ws.d_remapped_topk_ids[0].addr() as *mut i32,
                pulled_topk_ids: if use_overlapped_pull {
                    ws.d_remapped_topk_ids[1].addr() as *mut i32
                } else {
                    core::ptr::null_mut()
                },
                miss_local_experts: ws.d_miss_local_experts.addr() as *mut i32,
                miss_victim_slots: ws.d_miss_victim_slots.addr() as *mut i32,
                num_misses_buf: ws.d_num_misses.addr() as *mut i32,
                mapped_host_packs: store.mapped_dev_ptr() as *const core::ffi::c_void,
                local_to_host_slot: cache.local_to_host_slot_dev_ptr(),
                gate_up_packed_base: cache.slots.gate_up_packed.addr() as *mut u32,
                gate_up_scales_base: cache.slots.gate_up_scales.addr() as *mut core::ffi::c_void,
                down_packed_base: cache.slots.down_packed.addr() as *mut u32,
                down_scales_base: cache.slots.down_scales.addr() as *mut core::ffi::c_void,
                pull_stream: if use_overlapped_pull {
                    ws.h2d_stream.handle as *mut core::ffi::c_void
                } else {
                    core::ptr::null_mut()
                },
                plan_event: if use_overlapped_pull {
                    ws.hybrid_plan_event.handle as *mut core::ffi::c_void
                } else {
                    core::ptr::null_mut()
                },
                pull_done_event: if use_overlapped_pull {
                    ws.hybrid_pull_done_event.handle as *mut core::ffi::c_void
                } else {
                    core::ptr::null_mut()
                },
                pack_stride_bytes: store.layout().stride,
                num_tokens: num_tokens as i32,
                top_k: top_k as i32,
                global_expert_offset: cache.expert_ids.start as i32,
                local_num_experts: cache.expert_ids.len() as i32,
                k_static: cache.k_static as i32,
                k_hot: k_hot as i32,
                n_interm: store.layout().intermediate as i32,
                k_hidden: store.layout().hidden as i32,
                group_size: store.layout().group_size as i32,
                bits: store.layout().bits as i32,
                gpu_share_frac: gpu_share,
                host_num_experts: store.host_num_experts() as i32,
            };
            crate::cuda::check_rc(
                // SAFETY: device pointers and capacities are owned and validated by `cache` and `ws`.
                unsafe {
                    warp34_kernels::ffi::warp34_moe_hybrid_submit_and_pull(&ex, &hybrid_desc)
                },
                "warp34_moe_hybrid_submit_and_pull",
            )?;
            if let Some(hook) = pre_routed_hook.as_deref_mut() {
                hook(compute_stream)?;
            }
            cache.slots.launch_moe_w4a16(
                &ex,
                x_addr,
                ws.d_remapped_topk_ids[0].addr(),
                d_topk_weights_addr,
                shared_expert_out_addr,
                shared_expert_gate_addr,
                ws.d_interm_buf.addr(),
                out_addr,
                num_tokens,
                top_k,
            )?;
            if use_overlapped_pull {
                crate::cuda::check_rc(
                    // SAFETY: `compute_stream` and `ws.hybrid_pull_done_event` are live on this device.
                    unsafe {
                        warp34_kernels::ffi::warp34_stream_wait_event(
                            compute_stream.handle,
                            ws.hybrid_pull_done_event.handle,
                        )
                    },
                    "warp34_stream_wait_event(hybrid_pull_done_event)",
                )?;
                cache.slots.launch_moe_w4a16_pulled_add(
                    &ex,
                    x_addr,
                    ws.d_remapped_topk_ids[1].addr(),
                    d_topk_weights_addr,
                    ws.d_num_misses.addr(),
                    ws.d_interm_buf.addr(),
                    out_addr,
                    num_tokens,
                    top_k,
                )?;
            }
            return crate::cuda::check_rc(
                // SAFETY: `out_addr` is a valid `[num_tokens, hidden]` FP16 buffer.
                unsafe {
                    warp34_kernels::ffi::warp34_moe_hybrid_wait_and_add(
                        &ex,
                        req_ptr,
                        resp_ptr,
                        out_addr as *mut core::ffi::c_void,
                        ws.d_num_misses.addr() as *const i32,
                        num_tokens as i32,
                        store.layout().hidden as i32,
                    )
                },
                "warp34_moe_hybrid_wait_and_add",
            );
        }
        if let Some(hook) = pre_routed_hook {
            hook(compute_stream)?;
        }
        cache.device_lru_dirty = true;
        let total_pairs = num_tokens * top_k;
        let max_misses = total_pairs
            .min(k_hot)
            .min(ws.d_miss_local_experts.len_bytes / 4);
        crate::cuda::check_rc(
            // SAFETY: device pointers in `cache` and `ws` are sized for `total_pairs`, `k_hot`, and `max_misses`.
            unsafe {
                warp34_kernels::ffi::warp34_moe_gpu_lru_update_and_pull(
                    &ex,
                    d_topk_ids_addr as *const i32,
                    cache.d_expert_to_slot.addr() as *mut i32,
                    cache.d_slot_to_expert.addr() as *mut i32,
                    cache.d_slot_last_used.addr() as *mut u64,
                    cache.d_step_counter.addr() as *mut u64,
                    ws.d_remapped_topk_ids[0].addr() as *mut i32,
                    ws.d_miss_local_experts.addr() as *mut i32,
                    ws.d_miss_victim_slots.addr() as *mut i32,
                    ws.d_num_misses.addr() as *mut i32,
                    store.mapped_dev_ptr() as *const core::ffi::c_void,
                    cache.local_to_host_slot_dev_ptr(),
                    cache.slots.gate_up_packed.addr() as *mut u32,
                    cache.slots.gate_up_scales.addr() as *mut core::ffi::c_void,
                    cache.slots.down_packed.addr() as *mut u32,
                    cache.slots.down_scales.addr() as *mut core::ffi::c_void,
                    total_pairs as i32,
                    cache.expert_ids.start as i32,
                    cache.expert_ids.len() as i32,
                    store.host_num_experts() as i32,
                    cache.k_static_pinned as i32,
                    k_hot as i32,
                    max_misses as i32,
                    store.layout().stride,
                    store.layout().intermediate as i32,
                    store.layout().hidden as i32,
                    store.layout().group_size as i32,
                    store.layout().bits as i32,
                )
            },
            "warp34_moe_gpu_lru_update_and_pull",
        )?;
        cache.slots.launch_moe_w4a16(
            &ex,
            x_addr,
            ws.d_remapped_topk_ids[0].addr(),
            d_topk_weights_addr,
            shared_expert_out_addr,
            shared_expert_gate_addr,
            ws.d_interm_buf.addr(),
            out_addr,
            num_tokens,
            top_k,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::cognitive_complexity)]
    pub fn execute_layer(
        mode: MoeOffloadMode,
        store: &HostExpertStore,
        cache: &mut HotExpertCache,
        ws: &mut TieredMoeWorkspace,
        compute_stream: &crate::cuda::CudaStream,
        x_addr: u64,
        d_topk_ids_addr: u64,
        d_topk_weights_addr: u64,
        h_topk_ids: &[i32],
        h_topk_weights: &[f32],
        shared_expert_out_addr: u64,
        shared_expert_gate_addr: u64,
        out_addr: u64,
        num_tokens: usize,
        top_k: usize,
    ) -> crate::cuda::Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        if num_tokens > ws.max_tokens || top_k > ws.top_k {
            return Err(crate::cuda::CudaError::new(
                -1,
                "execute_layer batch exceeds TieredMoeWorkspace capacity",
            ));
        }
        if cache.slots.capacity >= cache.expert_ids.len() {
            return Self::execute_layer_device_lru(
                store,
                cache,
                ws,
                compute_stream,
                x_addr,
                d_topk_ids_addr,
                d_topk_weights_addr,
                shared_expert_out_addr,
                shared_expert_gate_addr,
                out_addr,
                num_tokens,
                top_k,
            );
        }
        cache.sync_from_device_if_dirty(compute_stream)?;
        let use_prefill_hot_limit = num_tokens < TIERED_MOE_LONG_PROMPT_ADAPT_MIN_TOKENS
            && (cache.has_cpu_bridge()
                || matches!(mode, MoeOffloadMode::StreamedPrefill)
                || (num_tokens > TIERED_MOE_AUTO_GPU_LRU_MAX_TOKENS
                    && !matches!(mode, MoeOffloadMode::GpuLru)));
        if (use_prefill_hot_limit
            || (TIERED_MOE_CPU_BRIDGE_MAX_DECODE_TOKENS..TIERED_MOE_LONG_PROMPT_ADAPT_MIN_TOKENS)
                .contains(&num_tokens))
            && cache.adapted_slots_dirty
        {
            cache.restore_initial_if_adapted(store, ws, compute_stream)?;
        }
        assert_eq!(h_topk_ids.len(), num_tokens * top_k);

        // Identify unique active local experts and count cache hits/misses.
        // For `TP=2` serving prefill chunks (`num_tokens >= 256`, `!cache.has_cpu_bridge()`),
        // `sync_from_device_if_dirty` has already synchronized `expert_to_slot` across all
        // `0..cache.slots.capacity` GPU slots, so Pass 0 can use the full resident GPU hot cache.
        let local_start = cache.expert_ids.start;
        let local_len = cache.expert_ids.len();
        let prefill_hot_limit = if use_prefill_hot_limit
            && ((cache.has_cpu_bridge() && cache.slots.capacity < 64) || num_tokens < 256)
        {
            cache.prefill_hot_limit()
        } else {
            cache.slots.capacity
        }
        .max(cache.k_static_pinned)
        .min(cache.slots.capacity);
        let mut seen_local = vec![false; local_len];
        let mut active_local: Vec<usize> = Vec::new();
        let mut hits_in_step: Vec<usize> = Vec::new();
        let mut misses_in_step: Vec<usize> = Vec::new();

        for &raw_id in h_topk_ids {
            if raw_id < 0 {
                continue;
            }
            let ge = raw_id as usize;
            let le = ge.wrapping_sub(local_start);
            if le >= local_len {
                continue;
            }
            let slot = cache.expert_to_slot[le];
            let is_hit = slot >= 0 && (slot as usize) < prefill_hot_limit;
            if is_hit {
                cache.hits += 1;
            } else {
                cache.misses += 1;
            }
            if !seen_local[le] {
                seen_local[le] = true;
                active_local.push(ge);
                if is_hit {
                    hits_in_step.push(ge);
                } else {
                    misses_in_step.push(ge);
                }
            }
        }

        let evictable_slots = cache.slots.capacity.saturating_sub(cache.k_static_pinned);
        let active_dynamic_hits = hits_in_step
            .iter()
            .filter(|&&ge| (cache.slot_of(ge).unwrap() as usize) >= cache.k_static_pinned)
            .count();
        let fits_gpu_lru = active_local.len() <= cache.slots.capacity
            && active_dynamic_hits + misses_in_step.len() <= evictable_slots
            && misses_in_step.len() <= ws.stage_capacity;
        let effective_mode = if cache.has_cpu_bridge() {
            MoeOffloadMode::StreamedPrefill
        } else {
            match mode {
                MoeOffloadMode::Auto => {
                    if num_tokens <= TIERED_MOE_AUTO_GPU_LRU_MAX_TOKENS && fits_gpu_lru {
                        MoeOffloadMode::GpuLru
                    } else {
                        MoeOffloadMode::StreamedPrefill
                    }
                }
                MoeOffloadMode::GpuLru => {
                    if fits_gpu_lru {
                        MoeOffloadMode::GpuLru
                    } else {
                        MoeOffloadMode::StreamedPrefill
                    }
                }
                MoeOffloadMode::StreamedPrefill => MoeOffloadMode::StreamedPrefill,
            }
        };

        let step = cache
            .step_clock
            .max(cache.slot_last_used.iter().copied().max().unwrap_or(0) + 1);
        let mut active_slot = vec![false; cache.slots.capacity];
        if !matches!(effective_mode, MoeOffloadMode::StreamedPrefill) {
            // Touch LRU timestamps on all hit slots first so they cannot be evicted this step.
            cache.step_clock = step + 1;
            for &ge in &hits_in_step {
                let slot = cache.slot_of(ge).unwrap() as usize;
                cache.slot_last_used[slot] = step;
                active_slot[slot] = true;
            }
        }

        let (scratch_ptr, scratch_size) = if ws.external_scratch.0 != 0
            && (ws.external_scratch.0 & 15) == 0
            && ws.external_scratch.1 > ws.d_scratch.len_bytes
        {
            ws.external_scratch
        } else {
            (ws.d_scratch.addr(), ws.d_scratch.len_bytes)
        };
        let ex = compute_stream.exec(scratch_ptr, scratch_size);

        match effective_mode {
            MoeOffloadMode::GpuLru => {
                if !misses_in_step.is_empty() {
                    let min_evict = cache.k_static_pinned;
                    let lru_start = cache
                        .slots
                        .capacity
                        .saturating_sub(TIERED_MOE_GPU_LRU_TAIL_SLOTS)
                        .max(min_evict);
                    let mut victim_slots = Vec::with_capacity(misses_in_step.len());
                    for &ge in &misses_in_step {
                        // Choose the non-active slot with the smallest `slot_last_used` timestamp,
                        // preferring `lru_start..k_hot` and spilling to `min_evict..lru_start` if every
                        // tail slot is already active in this step (never evicting `0..min_evict`).
                        let victim_slot = cache
                            .slot_last_used
                            .iter()
                            .enumerate()
                            .skip(lru_start)
                            .filter(|&(s, _)| !active_slot[s])
                            .min_by_key(|&(_, &ts)| ts)
                            .or_else(|| {
                                cache.slot_last_used[min_evict..lru_start]
                                    .iter()
                                    .enumerate()
                                    .map(|(off, ts)| (min_evict + off, ts))
                                    .filter(|&(s, _)| !active_slot[s])
                                    .min_by_key(|&(_, &ts)| ts)
                            })
                            .expect("fits_gpu_lru guarantees an inactive evictable slot")
                            .0;
                        let old_ge = cache.slot_to_expert[victim_slot];
                        if old_ge >= 0 {
                            cache.expert_to_slot[old_ge as usize - cache.expert_ids.start] = -1;
                            cache.evictions += 1;
                        }
                        cache.expert_to_slot[ge - cache.expert_ids.start] = victim_slot as i32;
                        cache.slot_to_expert[victim_slot] = ge as i32;
                        cache.slot_last_used[victim_slot] = step;
                        active_slot[victim_slot] = true;
                        victim_slots.push(victim_slot as i32);
                    }
                    cache.dma_experts_loaded += misses_in_step.len() as u64;
                    for (m_chunk, v_chunk) in misses_in_step
                        .chunks(ws.stage_capacity)
                        .zip(victim_slots.chunks(ws.stage_capacity))
                    {
                        ws.stage_experts_to_slots(
                            0,
                            store,
                            m_chunk,
                            v_chunk,
                            &cache.slots,
                            compute_stream,
                        )?;
                    }
                    ws.compute_done_events[0].record(compute_stream)?;
                    let check_limit = cache
                        .prefill_hot_limit()
                        .min(cache.initial_slot_to_expert.len());
                    if cache.k_static > 1
                        && (0..check_limit)
                            .any(|s| cache.slot_to_expert[s] != cache.initial_slot_to_expert[s])
                    {
                        cache.adapted_slots_dirty = true;
                    }
                    cache.upload_lru_metadata(compute_stream)?;
                }
                // Remap global `d_topk_ids_addr` on GPU using `cache.d_expert_to_slot`.
                crate::cuda::check_rc(
                    // SAFETY: pointers and counts match allocated device buffers.
                    unsafe {
                        warp34_kernels::ffi::warp34_moe_remap_topk_ids_i32(
                            &ex,
                            d_topk_ids_addr as *const i32,
                            cache.d_expert_to_slot.addr() as *const i32,
                            ws.d_remapped_topk_ids[0].addr() as *mut i32,
                            (num_tokens * top_k) as i32,
                            cache.expert_ids.start as i32,
                            cache.expert_ids.len() as i32,
                        )
                    },
                    "warp34_moe_remap_topk_ids_i32",
                )?;
                cache.slots.launch_moe_w4a16(
                    &ex,
                    x_addr,
                    ws.d_remapped_topk_ids[0].addr(),
                    d_topk_weights_addr,
                    shared_expert_out_addr,
                    shared_expert_gate_addr,
                    ws.d_interm_buf.addr(),
                    out_addr,
                    num_tokens,
                    top_k,
                )
            }

            MoeOffloadMode::StreamedPrefill => {
                misses_in_step.sort_unstable();

                // When the C++ AVX2/FMA CPU bridge is active on this layer (`TP=1`) and
                // `h_topk_weights` is provided, partition `misses_in_step` so cold experts
                // with `<= 4` routed tokens (up to ~68% of cold experts, matching the
                // ~65 GB/s DDR5 vs ~25 GB/s PCIe bandwidth ratio) run on the 16-core CPU
                // worker pool in parallel with GPU Pass 0 + PCIe `StreamedPrefill`!
                let mut gpu_misses: Vec<usize> = Vec::new();
                ws.cpu_tasks_scratch.clear();
                let mut cpu_job_count = 0usize;

                let mut promote_victim_slots: Vec<i32> = Vec::new();
                let mut promote_new_ges: Vec<usize> = Vec::new();

                let local_start = cache.expert_ids.start;
                let local_len = cache.expert_ids.len();
                let adapt_end = if cache.has_cpu_bridge() && cache.k_static > 1 {
                    cache.k_static
                } else {
                    cache.slots.capacity
                };
                let use_cpu_bridge = cache.bridge_runtime.is_some()
                    && num_tokens <= ws.max_tokens
                    && h_topk_weights.len() == num_tokens * top_k;
                // Only run `dynamic_short_adapt` on short/medium prompts (`32 <= num_tokens < 1024`)
                // so multi-chunk long-context prefills (`code-context-r64`, 2048-tok chunks) do not
                // overwrite the hot decode cache with high-`expert_freq` prompt-only experts.
                let dynamic_short_adapt = cache.k_static <= 1
                    && cache.k_static_pinned == 0
                    && cache.slots.capacity >= 64
                    && (32..TIERED_MOE_LONG_PROMPT_ADAPT_MIN_TOKENS).contains(&num_tokens);
                let want_freq_stats = use_cpu_bridge
                    || dynamic_short_adapt
                    || (num_tokens >= TIERED_MOE_LONG_PROMPT_ADAPT_MIN_TOKENS && adapt_end >= 64);

                if want_freq_stats && !misses_in_step.is_empty() {
                    let mut exp_toks: Vec<Vec<(i32, f32)>> = if use_cpu_bridge {
                        vec![Vec::new(); local_len]
                    } else {
                        Vec::new()
                    };
                    let mut miss_freq: Vec<usize> = vec![0; local_len];
                    let mut hit_freq: Vec<usize> = vec![0; local_len];
                    for (pair_idx, &raw_id) in h_topk_ids.iter().enumerate() {
                        if raw_id < 0 {
                            continue;
                        }
                        let ge = raw_id as usize;
                        let le = ge.wrapping_sub(local_start);
                        if le < local_len {
                            let slot = cache.expert_to_slot[le];
                            if slot < 0 || (slot as usize) >= prefill_hot_limit {
                                miss_freq[le] += 1;
                                if use_cpu_bridge {
                                    let tok = (pair_idx / top_k) as i32;
                                    let wt = h_topk_weights[pair_idx];
                                    let list = &mut exp_toks[le];
                                    if let Some(last) = list.last_mut()
                                        && last.0 == tok
                                    {
                                        last.1 += wt;
                                    } else {
                                        list.push((tok, wt));
                                    }
                                }
                            } else {
                                hit_freq[le] += 1;
                            }
                        }
                    }

                    let mut is_promoted = vec![false; local_len];
                    if dynamic_short_adapt && adapt_end >= 64 && !misses_in_step.is_empty() {
                        // On `TP=1` dynamic TinyLFU (`k_static <= 1`), select prompt-hot cold experts
                        // BEFORE partitioning `misses_in_step` into CPU `light_candidates` vs `gpu_misses`
                        // so prompt-hot experts on `64..=6144`-token prompts always land in `gpu_misses`
                        // Chunk 0 (`ws.d_stage_packs[0]`) and warm VRAM at zero extra PCIe DMA cost.
                        let core_keep = (adapt_end / 4).clamp(16, 32);
                        let mut victim_cands: Vec<(usize, u8, u64, usize)> = (core_keep..adapt_end)
                            .map(|slot| {
                                let ge_i32 = cache.slot_to_expert[slot];
                                let (h_f, e_f) = if ge_i32 >= 0
                                    && cache.expert_ids.contains(&(ge_i32 as usize))
                                {
                                    let le = ge_i32 as usize - local_start;
                                    let ef = cache.expert_freq.get(le).copied().unwrap_or(0);
                                    (hit_freq[le], ef)
                                } else {
                                    (0, 0)
                                };
                                (h_f, e_f, cache.slot_last_used[slot], slot)
                            })
                            .collect();
                        victim_cands.sort_unstable();

                        let mut heavy_cands: Vec<(usize, usize)> = misses_in_step
                            .iter()
                            .copied()
                            .map(|ge| (miss_freq[ge - local_start], ge))
                            .collect();
                        heavy_cands.sort_unstable_by(|a, b| b.cmp(a));

                        let min_freq = (num_tokens / 48).clamp(3, 14);
                        let promote_cap = ws.stage_capacity.min(24);
                        let max_promote =
                            victim_cands.len().min(heavy_cands.len()).min(promote_cap);
                        let mut pairs: Vec<(usize, i32, usize)> = Vec::new();
                        for i in 0..max_promote {
                            let (new_freq, new_ge) = heavy_cands[i];
                            let (old_freq, old_ef, _, slot) = victim_cands[i];
                            if new_freq >= min_freq
                                && new_freq > old_freq * 2 + (usize::from(old_ef) / 4)
                            {
                                pairs.push((new_ge, slot as i32, new_freq));
                            } else {
                                break;
                            }
                        }
                        if !pairs.is_empty() {
                            pairs.sort_unstable_by_key(|&(ge, _, _)| ge);
                            for &(ge, slot, new_freq) in &pairs {
                                let new_le = ge - local_start;
                                is_promoted[new_le] = true;
                                promote_new_ges.push(ge);
                                promote_victim_slots.push(slot);
                                if !cache.expert_freq.is_empty() {
                                    let boost = (4 + (new_freq / 2)).min(24) as u8;
                                    cache.expert_freq[new_le] =
                                        cache.expert_freq[new_le].max(boost);
                                }
                            }
                        }
                    }

                    if use_cpu_bridge {
                        // Rank cold experts with `1..=max_tok_per_job` routed tokens by token count ascending
                        // so the sparsest tail experts go to the CPU DDR5 pool (where row pairs are
                        // unpacked once and FMA-accumulated across all routed tokens) and the densest
                        // cold experts (plus any Chunk-0 promotions) run on the GPU.
                        let (max_cpu_jobs, max_tok_per_job) = if cache.has_cpu_bridge() {
                            let avx512 = crate::moe_cpu_bridge::has_avx512();
                            let (target_gpu_misses, cpu_share_pct, max_tok_per_job) = if num_tokens
                                <= TIERED_MOE_PREFILL_SINGLE_CHUNK_MAX_TOKENS
                            {
                                let pct = if avx512 {
                                    TIERED_MOE_PREFILL_AVX512_SINGLE_CHUNK_CPU_SHARE_PCT
                                } else if num_tokens <= TIERED_MOE_PREFILL_SMALL_BATCH_MAX_TOKENS {
                                    TIERED_MOE_PREFILL_AVX2_SMALL_CPU_SHARE_PCT
                                } else {
                                    TIERED_MOE_PREFILL_AVX2_SINGLE_CHUNK_CPU_SHARE_PCT
                                };
                                (
                                    if avx512 {
                                        ws.stage_capacity.max(32)
                                    } else {
                                        ws.stage_capacity
                                    },
                                    pct,
                                    TIERED_MOE_PREFILL_SINGLE_CHUNK_MAX_TOK_PER_JOB,
                                )
                            } else {
                                (
                                    if avx512 {
                                        ws.stage_capacity.max(96)
                                    } else {
                                        ws.stage_capacity
                                    },
                                    if avx512 {
                                        TIERED_MOE_PREFILL_AVX512_MULTI_CHUNK_CPU_SHARE_PCT
                                    } else {
                                        TIERED_MOE_PREFILL_AVX2_MULTI_CHUNK_CPU_SHARE_PCT
                                    },
                                    if avx512 {
                                        ((num_tokens * top_k * 2) / local_len.max(1) + 24).clamp(
                                            40,
                                            TIERED_MOE_PREFILL_MULTI_CHUNK_MAX_TOK_PER_JOB,
                                        )
                                    } else {
                                        96
                                    },
                                )
                            };
                            let rem_misses =
                                misses_in_step.len().saturating_sub(promote_new_ges.len());
                            let jobs = rem_misses
                                .saturating_sub(
                                    target_gpu_misses.saturating_sub(promote_new_ges.len()),
                                )
                                .max((rem_misses * cpu_share_pct) / 100);
                            (jobs, max_tok_per_job)
                        } else if num_tokens <= 384 {
                            // Multi-rank (`TP=2`) ranks share one host CPU: cap per-rank prefill
                            // tail offload to ultra-sparse `<= 4`-token experts so CPU evaluation
                            // finishes well inside Pass 0 + Chunk 0 GPU compute.
                            let jobs = misses_in_step
                                .len()
                                .saturating_sub(ws.stage_capacity)
                                .min(12);
                            (jobs, 4usize)
                        } else {
                            let jobs = misses_in_step
                                .len()
                                .saturating_sub(ws.stage_capacity)
                                .min(8);
                            (jobs, 3usize)
                        };
                        let mut light_candidates: Vec<(usize, usize)> = misses_in_step
                            .iter()
                            .copied()
                            .filter_map(|ge| {
                                let le = ge - local_start;
                                if is_promoted[le] {
                                    return None;
                                }
                                let cnt = exp_toks[le].len();
                                (1..=max_tok_per_job).contains(&cnt).then_some((cnt, ge))
                            })
                            .collect();
                        light_candidates.sort_unstable();
                        light_candidates.truncate(max_cpu_jobs);
                        // Schedule heaviest CPU jobs first (Longest-Processing-Time-First)
                        // so 1-token tail jobs fill in across all 16 worker threads at the end.
                        light_candidates.reverse();

                        let mut is_cpu_le = vec![false; local_len];
                        for &(_, ge) in &light_candidates {
                            let le = ge - local_start;
                            is_cpu_le[le] = true;
                            cpu_job_count += 1;
                            for &(tok, wt) in &exp_toks[le] {
                                ws.cpu_tasks_scratch.push((tok as usize, le, wt));
                            }
                        }
                        gpu_misses.extend_from_slice(&promote_new_ges);
                        for &ge in &misses_in_step {
                            let le = ge - local_start;
                            if !is_cpu_le[le] && !is_promoted[le] {
                                gpu_misses.push(ge);
                            }
                        }
                    } else {
                        gpu_misses.clone_from(&misses_in_step);
                    }

                    // On long prompts (`num_tokens >= 1024` when `!dynamic_short_adapt`, e.g. `TP=2 / EP=2`),
                    // adapt the bottom 24 slots of `0..adapt_end` by promoting up to 16 cold experts
                    // from `gpu_misses` that are >= 3x more frequent in this prompt than the
                    // lowest-frequency resident tail slots, unpacking them directly from
                    // `ws.d_stage_packs[0]` during Chunk 0 at zero extra PCIe DMA cost.
                    let victim_start = adapt_end.saturating_sub(24).max(cache.k_static_pinned);
                    if !dynamic_short_adapt
                        && num_tokens >= TIERED_MOE_LONG_PROMPT_ADAPT_MIN_TOKENS
                        && adapt_end >= 64
                        && victim_start < adapt_end
                        && !gpu_misses.is_empty()
                    {
                        let victim_range = victim_start..adapt_end;
                        let mut victim_cands: Vec<(usize, u64, usize)> = victim_range
                            .map(|slot| {
                                let ge_i32 = cache.slot_to_expert[slot];
                                let freq = if ge_i32 >= 0
                                    && cache.expert_ids.contains(&(ge_i32 as usize))
                                {
                                    hit_freq[ge_i32 as usize - local_start]
                                } else {
                                    0
                                };
                                (freq, cache.slot_last_used[slot], slot)
                            })
                            .collect();
                        victim_cands.sort_unstable();

                        let mut heavy_cands: Vec<(usize, usize)> = gpu_misses
                            .iter()
                            .copied()
                            .map(|ge| (miss_freq[ge - local_start], ge))
                            .collect();
                        heavy_cands.sort_unstable_by(|a, b| b.cmp(a));

                        let min_freq = (num_tokens / 64).max(16);
                        let promote_cap = 16usize;
                        let max_promote =
                            victim_cands.len().min(heavy_cands.len()).min(promote_cap);
                        let mut pairs: Vec<(usize, i32)> = Vec::new();
                        for i in 0..max_promote {
                            let (new_freq, new_ge) = heavy_cands[i];
                            let (old_freq, _, slot) = victim_cands[i];
                            if new_freq >= min_freq && new_freq > old_freq * 3 {
                                pairs.push((new_ge, slot as i32));
                            } else {
                                break;
                            }
                        }
                        if !pairs.is_empty() {
                            pairs.sort_unstable_by_key(|&(ge, _)| ge);
                            let mut is_prom = vec![false; local_len];
                            for &(ge, slot) in &pairs {
                                is_prom[ge - local_start] = true;
                                promote_new_ges.push(ge);
                                promote_victim_slots.push(slot);
                            }
                            let mut reordered = Vec::with_capacity(gpu_misses.len());
                            reordered.extend_from_slice(&promote_new_ges);
                            for &ge in &gpu_misses {
                                if !is_prom[ge - local_start] {
                                    reordered.push(ge);
                                }
                            }
                            gpu_misses = reordered;
                        }
                    }
                } else {
                    gpu_misses.clone_from(&misses_in_step);
                }

                // Ensure any prior `StreamedPrefill` call's async H2Ds from `ws.h_chunk_slot_pinned`
                // and `ws.h_prefill_out` have completed (already satisfied after `execute_auto`'s
                // routing sync, and prevents back-to-back direct `execute_layer` unit-test races).
                ws.pinned_h2d_done_event.synchronize()?;

                // Enqueue async D2H of `x_addr` into pinned `ws.h_prefill_x` and record `ws.d2h_done_event`
                // WITHOUT blocking the host thread yet — we enqueue Pass 0 and all GPU cold chunks first!
                let x_bytes = num_tokens * ws.layout.hidden * core::mem::size_of::<u16>();
                if cpu_job_count > 0 {
                    crate::cuda::check_rc(
                        // SAFETY: `ws.h_prefill_x` and `x_addr` cover `x_bytes` bytes.
                        unsafe {
                            warp34_kernels::ffi::warp34_memcpy_d2h_async(
                                ws.h_prefill_x.host_ptr,
                                x_addr as *const core::ffi::c_void,
                                x_bytes,
                                compute_stream.handle,
                            )
                        },
                        "warp34_memcpy_d2h_async (StreamedPrefill hybrid x)",
                    )?;
                    ws.d2h_done_event.record(compute_stream)?;
                }

                // Pass 0: Execute all hot-cache hits on `compute_stream` (plus shared expert).
                let pass0_slot_map_addr = if prefill_hot_limit < cache.slots.capacity {
                    cache.d_prefill_expert_to_slot.addr()
                } else {
                    cache.d_expert_to_slot.addr()
                };
                crate::cuda::check_rc(
                    // SAFETY: pointers and counts match allocated device buffers.
                    unsafe {
                        warp34_kernels::ffi::warp34_moe_remap_topk_ids_i32(
                            &ex,
                            d_topk_ids_addr as *const i32,
                            pass0_slot_map_addr as *const i32,
                            ws.d_remapped_topk_ids[0].addr() as *mut i32,
                            (num_tokens * top_k) as i32,
                            cache.expert_ids.start as i32,
                            cache.expert_ids.len() as i32,
                        )
                    },
                    "warp34_moe_remap_topk_ids_i32 (Pass 0)",
                )?;

                // Pre-upload `promote_victim_slots` and all `chunks.len()` per-chunk slot tables
                // on `compute_stream` BEFORE kicking off `ws.h2d_stream`'s large expert H2D DMAs.
                // NVIDIA GPUs serialize all `cudaMemcpyAsync(H2D)` calls through a single hardware
                // H2D copy engine; issuing per-chunk `local_to_chunk_slot` H2D copies inside the
                // streaming loop would stall `compute_stream` behind `next_chunk`'s 40 MB PCIe DMA.
                let chunks: Vec<&[usize]> = gpu_misses.chunks(ws.stage_capacity).collect();
                if !chunks.is_empty() && !promote_victim_slots.is_empty() {
                    let max_pinned_victims = 1024usize.min(ws.d_miss_victim_slots.len_bytes / 4);
                    if promote_victim_slots.len() <= max_pinned_victims {
                        // SAFETY: `[0..1024]` i32s in `h_chunk_slot_pinned` are reserved for
                        // `promote_victim_slots`, protected across calls by `pinned_h2d_done_event`.
                        unsafe {
                            let p_vic = ws.h_chunk_slot_pinned.host_ptr.cast::<i32>();
                            core::ptr::copy_nonoverlapping(
                                promote_victim_slots.as_ptr(),
                                p_vic,
                                promote_victim_slots.len(),
                            );
                            crate::cuda::check_rc(
                                warp34_kernels::ffi::warp34_memcpy_h2d_async(
                                    ws.d_miss_victim_slots.addr() as *mut core::ffi::c_void,
                                    p_vic.cast(),
                                    promote_victim_slots.len() * 4,
                                    compute_stream.handle,
                                ),
                                "warp34_memcpy_h2d_async (promote_victim_slots)",
                            )?;
                        }
                    } else {
                        ws.d_miss_victim_slots
                            .copy_from_host(&promote_victim_slots, compute_stream)?;
                    }
                }
                let preuploaded_slot_tables = !chunks.is_empty()
                    && local_len <= 512
                    && chunks.len() <= 512
                    && chunks.len() * local_len * 4 <= ws.d_chunk_slot_tables.len_bytes;
                if preuploaded_slot_tables {
                    // SAFETY: `h_chunk_slot_pinned` reserves `512 * 512` i32s starting at offset
                    // `1024`, protected across calls by `pinned_h2d_done_event`.
                    unsafe {
                        let p_base = ws.h_chunk_slot_pinned.host_ptr.cast::<i32>().add(1024);
                        let total_i32 = chunks.len() * local_len;
                        let all_slots = core::slice::from_raw_parts_mut(p_base, total_i32);
                        all_slots.fill(-1);
                        for (c_idx, chunk) in chunks.iter().enumerate() {
                            let row = &mut all_slots[c_idx * local_len..(c_idx + 1) * local_len];
                            for (pos, &ge) in chunk.iter().enumerate() {
                                row[ge - local_start] = pos as i32;
                            }
                        }
                        crate::cuda::check_rc(
                            warp34_kernels::ffi::warp34_memcpy_h2d_async(
                                ws.d_chunk_slot_tables.addr() as *mut core::ffi::c_void,
                                p_base.cast(),
                                total_i32 * 4,
                                compute_stream.handle,
                            ),
                            "warp34_memcpy_h2d_async (all local_to_chunk_slot tables)",
                        )?;
                    }
                }

                // Before launching Pass 0 on `compute_stream`, kick off Chunk 0 H2D DMA on `ws.h2d_stream`
                // so hardware PCIe DMA overlaps 100% with Pass 0 GPU compute!
                if !chunks.is_empty() {
                    let c0 = chunks[0];
                    let dst_slots: Vec<i32> = (0..c0.len() as i32).collect();
                    ws.h2d_stream.wait_event(&ws.compute_done_events[0])?;
                    ws.stage_experts_h2d_dma(0, store, c0, &dst_slots, &ws.h2d_stream)?;
                    cache.dma_experts_loaded += c0.len() as u64;
                    ws.h2d_done_events[0].record(&ws.h2d_stream)?;
                }

                cache.slots.launch_moe_w4a16(
                    &ex,
                    x_addr,
                    ws.d_remapped_topk_ids[0].addr(),
                    d_topk_weights_addr,
                    shared_expert_out_addr,
                    shared_expert_gate_addr,
                    ws.d_interm_buf.addr(),
                    out_addr,
                    num_tokens,
                    top_k,
                )?;

                let mut need_lru_upload_after_chunks = false;
                // Passes 1..=chunks.len(): Double-buffered hardware H2D DMA + Grouped-MMA streaming.
                for (c_idx, chunk) in chunks.iter().enumerate() {
                    let buf_idx = c_idx & 1;
                    // Enqueue H2D DMA for `c_idx + 1` on `ws.h2d_stream` into `1 - buf_idx`
                    // before launching compute for `c_idx` on `compute_stream`!
                    if c_idx + 1 < chunks.len() {
                        let next_buf = 1 - buf_idx;
                        let next_chunk = chunks[c_idx + 1];
                        let dst_slots: Vec<i32> = (0..next_chunk.len() as i32).collect();
                        ws.h2d_stream
                            .wait_event(&ws.compute_done_events[next_buf])?;
                        ws.stage_experts_h2d_dma(
                            next_buf,
                            store,
                            next_chunk,
                            &dst_slots,
                            &ws.h2d_stream,
                        )?;
                        cache.dma_experts_loaded += next_chunk.len() as u64;
                        ws.h2d_done_events[next_buf].record(&ws.h2d_stream)?;
                    }

                    let local_start = cache.expert_ids.start;
                    let local_len = cache.expert_ids.len();

                    compute_stream.wait_event(&ws.h2d_done_events[buf_idx])?;
                    let stage_cap = ws.stage_table.capacity;
                    let sl = store.layout();
                    if ws.d_stage_packs[buf_idx].len_bytes < chunk.len().saturating_mul(sl.stride)
                        || ws.stage_table.gate_up_packed.len_bytes
                            < stage_cap.saturating_mul(sl.gate_up_packed.len())
                        || ws.stage_table.gate_up_scales.len_bytes
                            < stage_cap.saturating_mul(sl.gate_up_scales.len())
                        || ws.stage_table.down_packed.len_bytes
                            < stage_cap.saturating_mul(sl.down_packed.len())
                        || ws.stage_table.down_scales.len_bytes
                            < stage_cap.saturating_mul(sl.down_scales.len())
                    {
                        return Err(crate::cuda::CudaError::with_detail(
                            -1,
                            "TieredMoeEngine::execute_layer_streamed_prefill",
                            "stage table buffer capacity smaller than layer ExpertPackLayout",
                        ));
                    }
                    ws.stage_table.layout = sl.clone();
                    ws.stage_table.unpack_staged(
                        compute_stream,
                        ws.d_stage_packs[buf_idx].addr(),
                        ws.d_stage_slots[buf_idx].addr(),
                        chunk.len(),
                    )?;
                    if c_idx == 0 && !promote_victim_slots.is_empty() {
                        cache.slots.unpack_staged(
                            compute_stream,
                            ws.d_stage_packs[0].addr(),
                            ws.d_miss_victim_slots.addr(),
                            promote_victim_slots.len(),
                        )?;
                        cache.step_clock = cache.step_clock.saturating_add(7);
                        let promoted_ts = cache.step_clock;
                        cache.step_clock = cache.step_clock.saturating_add(1);
                        if cache.k_static > 1 {
                            cache.adapted_slots_dirty = true;
                        }
                        for (&new_ge, &slot_i32) in
                            promote_new_ges.iter().zip(&promote_victim_slots)
                        {
                            let slot = slot_i32 as usize;
                            let old_ge = cache.slot_to_expert[slot];
                            if old_ge >= 0 && cache.expert_ids.contains(&(old_ge as usize)) {
                                cache.expert_to_slot[old_ge as usize - local_start] = -1;
                                cache.evictions += 1;
                            }
                            cache.expert_to_slot[new_ge - local_start] = slot_i32;
                            cache.slot_to_expert[slot] = new_ge as i32;
                            cache.slot_last_used[slot] = promoted_ts;
                        }
                        need_lru_upload_after_chunks = true;
                    }
                    ws.compute_done_events[buf_idx].record(compute_stream)?;

                    let chunk_slot_dev_addr = if preuploaded_slot_tables {
                        ws.d_chunk_slot_tables.addr() + (c_idx * local_len * 4) as u64
                    } else {
                        let mut local_to_chunk_slot = vec![-1i32; local_len];
                        for (pos, &ge) in chunk.iter().enumerate() {
                            local_to_chunk_slot[ge - local_start] = pos as i32;
                        }
                        ws.d_miss_local_experts
                            .copy_from_host(&local_to_chunk_slot, compute_stream)?;
                        ws.d_miss_local_experts.addr()
                    };
                    crate::cuda::check_rc(
                        // SAFETY: pointers and counts match allocated device buffers.
                        unsafe {
                            warp34_kernels::ffi::warp34_moe_remap_topk_ids_i32(
                                &ex,
                                d_topk_ids_addr as *const i32,
                                chunk_slot_dev_addr as *const i32,
                                ws.d_remapped_topk_ids[buf_idx].addr() as *mut i32,
                                (num_tokens * top_k) as i32,
                                local_start as i32,
                                local_len as i32,
                            )
                        },
                        "warp34_moe_remap_topk_ids_i32 (StreamedPrefill chunk)",
                    )?;
                    ws.stage_table.launch_moe_w4a16(
                        &ex,
                        x_addr,
                        ws.d_remapped_topk_ids[buf_idx].addr(),
                        d_topk_weights_addr,
                        out_addr,
                        0,
                        ws.d_interm_buf.addr(),
                        out_addr,
                        num_tokens,
                        top_k,
                    )?;
                }
                if need_lru_upload_after_chunks {
                    cache.upload_lru_metadata(compute_stream)?;
                }

                // While the GPU is executing Pass 0 + `chunks` on `compute_stream`, wait only for
                // `ws.d2h_done_event` (which was recorded before Pass 0!) and evaluate `cpu_job_le`
                // across the 16-core AVX2/FMA worker pool in DDR5 RAM!
                if cpu_job_count > 0
                    && let Some(ref runtime) = cache.bridge_runtime
                {
                    ws.d2h_done_event.synchronize()?;
                    cache.cpu_cold_evals += cpu_job_count as u64;
                    // SAFETY: event completed D2H; these pinned buffers cover the batch and are exclusively used here.
                    unsafe {
                        runtime.prefill_tasks(
                            store,
                            std::slice::from_raw_parts(
                                ws.h_prefill_x.host_ptr.cast::<u16>(),
                                num_tokens * ws.layout.hidden,
                            ),
                            num_tokens,
                            &ws.cpu_tasks_scratch,
                            std::slice::from_raw_parts_mut(
                                ws.h_prefill_out.host_ptr.cast::<u16>(),
                                num_tokens * ws.layout.hidden,
                            ),
                        )?;
                    }
                    crate::cuda::check_rc(
                        // SAFETY: `ws.h_prefill_out` is pinned host memory and `ws.d_chunk_out` fits `x_bytes`.
                        unsafe {
                            warp34_kernels::ffi::warp34_memcpy_h2d_async(
                                ws.d_chunk_out.addr() as *mut core::ffi::c_void,
                                ws.h_prefill_out.host_ptr,
                                x_bytes,
                                compute_stream.handle,
                            )
                        },
                        "warp34_memcpy_h2d_async (StreamedPrefill CPU hybrid out)",
                    )?;
                    crate::cuda::check_rc(
                        // SAFETY: `out_addr` and `ws.d_chunk_out` are disjoint 4-byte-aligned FP16 buffers.
                        unsafe {
                            warp34_kernels::ffi::warp34_add_inplace_f16(
                                &ex,
                                out_addr as *mut core::ffi::c_void,
                                ws.d_chunk_out.addr() as *const core::ffi::c_void,
                                (num_tokens * ws.layout.hidden) as i64,
                            )
                        },
                        "warp34_add_inplace_f16 (StreamedPrefill CPU hybrid)",
                    )?;
                }
                ws.pinned_h2d_done_event.record(compute_stream)?;
                Ok(())
            }

            MoeOffloadMode::Auto => unreachable!(),
        }
    }
    /// Returns whether `(store, cache)` can execute `(num_tokens, top_k)` on the pure
    /// device-side CUDA-Graph-safe path (`execute_layer_device_lru`).
    #[inline]
    pub fn can_execute_device_lru(
        store: &HostExpertStore,
        cache: &HotExpertCache,
        num_tokens: usize,
        top_k: usize,
    ) -> bool {
        let evictable_slots = cache.slots.capacity.saturating_sub(cache.k_static_pinned);
        cache.slots.capacity >= cache.expert_ids.len()
            || (!cache.has_cpu_bridge()
                && num_tokens <= TIERED_MOE_GPU_LRU_MAX_DECODE_TOKENS
                && num_tokens * top_k <= evictable_slots
                && store.mapped_dev_ptr() != 0)
            || (num_tokens <= TIERED_MOE_CPU_BRIDGE_MAX_DECODE_TOKENS
                && top_k <= TIERED_MOE_CPU_BRIDGE_MAX_TOP_K
                && cache.has_cpu_bridge())
    }

    /// Unified execution seam: dispatches to CUDA-Graph-safe `execute_layer_device_lru` when
    /// eligible (`can_execute_device_lru`), or downloads routing IDs/weights and dispatches
    /// to host-coordinated `execute_layer(mode, ...)` for prefill batches.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_auto(
        mode: MoeOffloadMode,
        store: &HostExpertStore,
        cache: &mut HotExpertCache,
        ws: &mut TieredMoeWorkspace,
        compute_stream: &crate::cuda::CudaStream,
        is_capturing_graph: bool,
        x_addr: u64,
        d_topk_ids_addr: u64,
        d_topk_weights_addr: u64,
        shared_expert_out_addr: u64,
        shared_expert_gate_addr: u64,
        out_addr: u64,
        num_tokens: usize,
        top_k: usize,
    ) -> crate::cuda::Result<()> {
        Self::execute_auto_with_hook(
            mode,
            store,
            cache,
            ws,
            compute_stream,
            is_capturing_graph,
            x_addr,
            d_topk_ids_addr,
            d_topk_weights_addr,
            shared_expert_out_addr,
            shared_expert_gate_addr,
            out_addr,
            num_tokens,
            top_k,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_auto_with_hook(
        mode: MoeOffloadMode,
        store: &HostExpertStore,
        cache: &mut HotExpertCache,
        ws: &mut TieredMoeWorkspace,
        compute_stream: &crate::cuda::CudaStream,
        is_capturing_graph: bool,
        x_addr: u64,
        d_topk_ids_addr: u64,
        d_topk_weights_addr: u64,
        shared_expert_out_addr: u64,
        shared_expert_gate_addr: u64,
        out_addr: u64,
        num_tokens: usize,
        top_k: usize,
        mut pre_routed_hook: Option<PreRoutedHook<'_>>,
    ) -> crate::cuda::Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let device_lru_safe = Self::can_execute_device_lru(store, cache, num_tokens, top_k);
        if is_capturing_graph && !device_lru_safe {
            return Err(crate::cuda::CudaError::new(
                -10,
                "tiered MoE graph exceeds mapped hot-cache capacity",
            ));
        }
        if device_lru_safe {
            return Self::execute_layer_device_lru_with_hook(
                store,
                cache,
                ws,
                compute_stream,
                x_addr,
                d_topk_ids_addr,
                d_topk_weights_addr,
                shared_expert_out_addr,
                shared_expert_gate_addr,
                out_addr,
                num_tokens,
                top_k,
                pre_routed_hook,
            );
        }
        // For GDN checkpoint warm-prefix tails and short micro-batches (`9..=40` tokens,
        // `<= 5` slices of `8`), slice into `<= 8`-token
        // device-bridge launches so we avoid 48-layer `sync_from_device_if_dirty` + routing D2H
        // stalls while promoting hot suffix experts via GPU TinyLFU and overlapping slice 0's
        // CPU/PCIe work with the full `[num_tokens, h_dim]` shared-expert GPU projection.
        if !is_capturing_graph
            && matches!(mode, MoeOffloadMode::Auto | MoeOffloadMode::GpuLru)
            && num_tokens <= 40
            && top_k <= TIERED_MOE_CPU_BRIDGE_MAX_TOP_K
            && cache.has_cpu_bridge()
            && cache.slots.capacity >= crate::model::TIERED_MOE_DYNAMIC_LRU_MIN_HOT_EXPERTS
        {
            let hidden_f16_bytes = (store.layout().hidden * core::mem::size_of::<u16>()) as u64;
            let topk_i32_bytes = (top_k * core::mem::size_of::<i32>()) as u64;
            let topk_f32_bytes = (top_k * core::mem::size_of::<f32>()) as u64;
            for c0 in (0..num_tokens).step_by(TIERED_MOE_CPU_BRIDGE_MAX_DECODE_TOKENS) {
                let m = (num_tokens - c0).min(TIERED_MOE_CPU_BRIDGE_MAX_DECODE_TOKENS);
                let c0_u64 = c0 as u64;
                Self::execute_layer_device_lru_with_hook(
                    store,
                    cache,
                    ws,
                    compute_stream,
                    x_addr + c0_u64 * hidden_f16_bytes,
                    d_topk_ids_addr + c0_u64 * topk_i32_bytes,
                    d_topk_weights_addr + c0_u64 * topk_f32_bytes,
                    if shared_expert_out_addr != 0 {
                        shared_expert_out_addr + c0_u64 * hidden_f16_bytes
                    } else {
                        0
                    },
                    if shared_expert_gate_addr != 0 {
                        shared_expert_gate_addr + c0_u64 * (core::mem::size_of::<u16>() as u64)
                    } else {
                        0
                    },
                    out_addr + c0_u64 * hidden_f16_bytes,
                    m,
                    top_k,
                    pre_routed_hook.take(),
                )?;
            }
            return Ok(());
        }
        if let Some(hook) = pre_routed_hook {
            hook(compute_stream)?;
        }
        let pairs = num_tokens * top_k;
        let ids_bytes = pairs * 4;
        let need_weights = cache.bridge_runtime.is_some();
        let mut h_topk_ids = core::mem::take(&mut ws.h_topk_ids_scratch);
        let mut h_topk_weights = core::mem::take(&mut ws.h_topk_weights_scratch);
        h_topk_ids.resize(pairs, 0);
        if need_weights {
            h_topk_weights.resize(pairs, 0.0);
        } else {
            h_topk_weights.clear();
        }
        if ids_bytes * 2 <= ws.h_routing_pinned.len_bytes {
            // SAFETY: `ws.h_routing_pinned` spans at least `2 * ids_bytes` pinned bytes,
            // and `compute_stream.synchronize()` completes both async DMAs before reading.
            unsafe {
                let p_ids = ws.h_routing_pinned.host_ptr.cast::<i32>();
                let p_wts = ws.h_routing_pinned.host_ptr.add(ids_bytes).cast::<f32>();
                crate::cuda::check_rc(
                    warp34_kernels::ffi::warp34_memcpy_d2h_async(
                        p_ids.cast(),
                        d_topk_ids_addr as *const core::ffi::c_void,
                        ids_bytes,
                        compute_stream.handle,
                    ),
                    "warp34_memcpy_d2h_async (pinned h_topk_ids)",
                )?;
                if need_weights {
                    crate::cuda::check_rc(
                        warp34_kernels::ffi::warp34_memcpy_d2h_async(
                            p_wts.cast(),
                            d_topk_weights_addr as *const core::ffi::c_void,
                            ids_bytes,
                            compute_stream.handle,
                        ),
                        "warp34_memcpy_d2h_async (pinned h_topk_weights)",
                    )?;
                }
                compute_stream.synchronize()?;
                core::ptr::copy_nonoverlapping(p_ids, h_topk_ids.as_mut_ptr(), pairs);
                if need_weights {
                    core::ptr::copy_nonoverlapping(p_wts, h_topk_weights.as_mut_ptr(), pairs);
                }
            }
        } else {
            crate::cuda::check_rc(
                // SAFETY: `d_topk_ids_addr` holds `pairs` i32 elements.
                unsafe {
                    warp34_kernels::ffi::warp34_memcpy_d2h_async(
                        h_topk_ids.as_mut_ptr().cast::<core::ffi::c_void>(),
                        d_topk_ids_addr as *const core::ffi::c_void,
                        ids_bytes,
                        compute_stream.handle,
                    )
                },
                "warp34_memcpy_d2h_async (h_topk_ids)",
            )?;
            if need_weights {
                crate::cuda::check_rc(
                    // SAFETY: `d_topk_weights_addr` holds `pairs` f32 elements.
                    unsafe {
                        warp34_kernels::ffi::warp34_memcpy_d2h_async(
                            h_topk_weights.as_mut_ptr().cast::<core::ffi::c_void>(),
                            d_topk_weights_addr as *const core::ffi::c_void,
                            ids_bytes,
                            compute_stream.handle,
                        )
                    },
                    "warp34_memcpy_d2h_async (h_topk_weights)",
                )?;
            }
            compute_stream.synchronize()?;
        }
        let res = Self::execute_layer(
            mode,
            store,
            cache,
            ws,
            compute_stream,
            x_addr,
            d_topk_ids_addr,
            d_topk_weights_addr,
            &h_topk_ids,
            &h_topk_weights,
            shared_expert_out_addr,
            shared_expert_gate_addr,
            out_addr,
            num_tokens,
            top_k,
        );
        ws.h_topk_ids_scratch = h_topk_ids;
        ws.h_topk_weights_scratch = h_topk_weights;
        res
    }
}

/// Self-contained single-layer tiered MoE runtime (`store`, `cache`, `ws`, and `mode`),
/// used by single-layer speculative proposers (`MTP`) and standalone layer tests.
pub struct LayerTieredMoe {
    pub store: HostExpertStore,
    pub cache: HotExpertCache,
    pub ws: TieredMoeWorkspace,
    pub mode: MoeOffloadMode,
}

impl LayerTieredMoe {
    pub fn new(store: HostExpertStore, cache: HotExpertCache, ws: TieredMoeWorkspace) -> Self {
        Self {
            store,
            cache,
            ws,
            mode: MoeOffloadMode::Auto,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute(
        &mut self,
        compute_stream: &crate::cuda::CudaStream,
        is_capturing_graph: bool,
        x_addr: u64,
        d_topk_ids_addr: u64,
        d_topk_weights_addr: u64,
        shared_expert_out_addr: u64,
        shared_expert_gate_addr: u64,
        out_addr: u64,
        num_tokens: usize,
        top_k: usize,
    ) -> crate::cuda::Result<()> {
        TieredMoeEngine::execute_auto(
            self.mode,
            &self.store,
            &mut self.cache,
            &mut self.ws,
            compute_stream,
            is_capturing_graph,
            x_addr,
            d_topk_ids_addr,
            d_topk_weights_addr,
            shared_expert_out_addr,
            shared_expert_gate_addr,
            out_addr,
            num_tokens,
            top_k,
        )
    }
}

/// Per-rank 48-layer tiered 512-expert MoE runtime (`stores`, `caches`, `ws`, and `mode`).
pub struct RankTieredMoe {
    pub stores: Vec<HostExpertStore>,
    pub caches: Vec<HotExpertCache>,
    pub ws: TieredMoeWorkspace,
    pub mode: MoeOffloadMode,
}

impl RankTieredMoe {
    #[allow(clippy::too_many_arguments)]
    pub fn load_for_rank(
        archive: &SafetensorsArchive,
        cfg: &crate::loader::ModelConfig,
        device_id: i32,
        ep_rank: usize,
        ep_size: usize,
        k_hot: usize,
        stage_capacity: usize,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<Self> {
        Self::load_for_rank_with_dp(
            archive,
            cfg,
            device_id,
            ep_rank,
            ep_size,
            0,
            1,
            k_hot,
            stage_capacity,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_for_rank_with_dp(
        archive: &SafetensorsArchive,
        cfg: &crate::loader::ModelConfig,
        device_id: i32,
        ep_rank: usize,
        ep_size: usize,
        dp_rank: usize,
        dp_size: usize,
        k_hot: usize,
        stage_capacity: usize,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<Self> {
        let min_group_size = (0..cfg.num_hidden_layers)
            .filter(|l| !cfg.mlp_only_layers.contains(l))
            .filter_map(|l| {
                cfg.layer_moe_expert_pack_layout(l)
                    .map(|lay| lay.group_size)
            })
            .min()
            .unwrap_or_else(|| cfg.routed_expert_quant_scheme().group_size_or(128));
        let max_bits = (0..cfg.num_hidden_layers)
            .filter(|l| !cfg.mlp_only_layers.contains(l))
            .filter_map(|l| cfg.layer_moe_expert_pack_layout(l).map(|lay| lay.bits))
            .max()
            .unwrap_or(4);
        let base_layout = ExpertPackLayout::new_with_bits(
            cfg.moe_intermediate_size,
            cfg.hidden_size,
            min_group_size,
            max_bits,
        )
        .map_err(|e| {
            crate::cuda::CudaError::with_detail(
                -1,
                "ExpertPackLayout::new_with_bits",
                e.to_string(),
            )
        })?;
        let ws = TieredMoeWorkspace::new(
            device_id,
            base_layout.clone(),
            stage_capacity,
            TIERED_MOE_MAX_BATCH_TOKENS,
            cfg.num_experts_per_tok.max(1),
        )?;
        let rankings = archive
            .base_dir()
            .and_then(HotExpertRankings::from_model_dir);
        let mut stores = Vec::with_capacity(cfg.num_hidden_layers);
        let mut caches = Vec::with_capacity(cfg.num_hidden_layers);
        let local_experts = cfg.num_experts / ep_size.max(1);
        let fully_resident = k_hot >= local_experts;
        let uniform_stride = (0..cfg.num_hidden_layers)
            .filter(|l| !cfg.mlp_only_layers.contains(l))
            .all(|l| {
                cfg.layer_moe_expert_pack_layout(l)
                    .map_or(base_layout.stride, |lay| lay.stride)
                    == base_layout.stride
            });
        let layer_k_hots = if !fully_resident && ep_size == 1 && uniform_stride {
            rankings.as_ref().map_or_else(
                || vec![k_hot; cfg.num_hidden_layers],
                |r| {
                    r.plan_layer_capacities(
                        cfg.num_hidden_layers,
                        k_hot,
                        crate::model::TIERED_MOE_TP1_MIN_HOT_EXPERTS.min(local_experts),
                        local_experts,
                        2,
                    )
                },
            )
        } else {
            vec![k_hot; cfg.num_hidden_layers]
        };
        let cpu_bridge_enabled = !fully_resident
            && k_hot >= TIERED_MOE_CPU_BRIDGE_MIN_HOT_EXPERTS
            && HotExpertCache::auto_cpu_bridge_preferred();
        let mut slab_pool = host_store::PinnedSlabPool::new(cfg.num_hidden_layers.max(1));
        for (layer_id, &layer_k_hot) in layer_k_hots.iter().enumerate() {
            let prefix = format!("model.layers.{layer_id}.mlp.experts");
            let layer_layout = cfg
                .layer_moe_expert_pack_layout(layer_id)
                .unwrap_or_else(|| base_layout.clone());
            let meta = HostExpertStore::resolve_experts_meta(
                archive,
                &prefix,
                &cfg.quant,
                layer_layout,
                cfg.num_experts,
                ep_rank,
                ep_size,
            )
            .map_err(|e| {
                crate::cuda::CudaError::with_detail(-1, "HostExpertStore::load", e.to_string())
            })?;
            let chosen: Vec<usize> = rankings
                .as_ref()
                .and_then(|r| r.select_for_layer(layer_id, meta.expert_ids.clone(), layer_k_hot))
                .unwrap_or_else(|| meta.expert_ids.clone().take(layer_k_hot).collect());
            let k_static = plan_static_vram_experts(
                layer_k_hot,
                local_experts,
                cpu_bridge_enabled && meta.layout.supports_cpu_bridge(),
            );
            let (local_to_host_slot, cold_global_ids) =
                build_cold_host_slot_map(meta.expert_ids.clone(), &chosen[..k_static]);
            let remaining_layers = cfg.num_hidden_layers - layer_id;
            let preallocated = if cold_global_ids.is_empty() {
                None
            } else {
                let bytes = meta
                    .layout
                    .stride
                    .checked_mul(cold_global_ids.len())
                    .ok_or_else(|| {
                        crate::cuda::CudaError::new(-1, "tiered MoE layer size overflow")
                    })?;
                Some(
                    slab_pool
                        .alloc_layer(bytes, remaining_layers, true)
                        .map_err(|e| {
                            crate::cuda::CudaError::with_detail(
                                -1,
                                "PinnedSlabPool::alloc_layer",
                                e.to_string(),
                            )
                        })?,
                )
            };
            let store = HostExpertStore::load_cold_with_meta(
                archive,
                &meta,
                &cfg.quant,
                ep_size,
                local_to_host_slot,
                &cold_global_ids,
                !cold_global_ids.is_empty(),
                preallocated,
            )
            .map_err(|e| {
                crate::cuda::CudaError::with_detail(-1, "HostExpertStore::load", e.to_string())
            })?;
            let mut cache = HotExpertCache::new_on_stream(
                device_id,
                layer_k_hot,
                store.expert_ids(),
                store.layout().clone(),
                stream,
            )?;
            HostExpertStore::stream_static_experts_to_vram_async(
                archive,
                &meta,
                &cfg.quant,
                ep_size,
                &chosen[..k_static],
                &ws,
                &cache.slots,
                stream,
            )?;
            cache.populate_initial_with_preloaded_static_async(
                &store, &chosen, k_static, &ws, stream,
            )?;
            stores.push(store);
            caches.push(cache);
        }
        drop(slab_pool);
        if dp_size <= 1 {
            archive.drop_page_cache();
        }

        // Defer spinning up the CPU MoE bridge (`moe-responder` busy-polls its assigned CPU)
        // until all layers have finished `pread`ing and packing so loader threads never contend.
        // Under DP > 1, partition physical CPUs disjointly across `dp_size * ep_size` ranks so
        // sibling replicas never collide on the same responder CPU.
        let eff_dp = dp_size.max(1);
        let global_cpu_rank = dp_rank.min(eff_dp - 1) * ep_size.max(1) + ep_rank;
        let global_cpu_ranks = eff_dp * ep_size.max(1);
        if cpu_bridge_enabled {
            let mut bridge_runtime = None;
            for (store, cache) in stores.iter().zip(&mut caches) {
                let ck_hot = cache.slots.capacity;
                if ck_hot >= store.expert_ids().len() || !store.layout().supports_cpu_bridge() {
                    continue;
                }
                let k_static = cache.k_static.max(cache.k_static_pinned);
                if bridge_runtime.is_none() {
                    bridge_runtime = Some(crate::moe_cpu_bridge::Runtime::new_for_ep(
                        stream,
                        global_cpu_rank,
                        global_cpu_ranks,
                    )?);
                }
                cache.ep_size = ep_size;
                cache.bridge_runtime.clone_from(&bridge_runtime);
                cache.register_cpu_bridge_async(store, k_static, stream)?;
            }
        }
        stream.synchronize()?;
        Ok(Self {
            stores,
            caches,
            ws,
            mode: MoeOffloadMode::Auto,
        })
    }

    /// Returns whether all layers on this rank can execute `(num_tokens, top_k)` on the
    /// pure device-side CUDA-Graph-safe path (`execute_layer_device_lru`).
    pub fn supports_cuda_graph_for_tokens(&self, num_tokens: usize, top_k: usize) -> bool {
        self.stores.iter().zip(&self.caches).all(|(store, cache)| {
            TieredMoeEngine::can_execute_device_lru(store, cache, num_tokens, top_k)
        })
    }

    pub(crate) fn bridge_runtime(&self) -> Option<std::sync::Arc<crate::moe_cpu_bridge::Runtime>> {
        self.caches
            .first()
            .and_then(|c| c.bridge_runtime.as_ref().cloned())
    }

    /// Coalesces `device_lru_dirty` metadata readback across all layers on this rank into
    /// a single pinned D2H burst + 1 `stream.synchronize()` + async prefill-map H2D update.
    pub fn sync_all_dirty_from_device(
        &mut self,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<()> {
        if !self.caches.iter().any(|c| c.device_lru_dirty) {
            return Ok(());
        }
        let pinned_cap = self.ws.h_lru_sync_pinned.len_bytes;
        let pinned_base = self.ws.h_lru_sync_pinned.host_ptr.cast::<u8>();
        let mut idx = 0usize;
        while idx < self.caches.len() {
            if !self.caches[idx].device_lru_dirty {
                idx += 1;
                continue;
            }
            let mut batch_records: Vec<(usize, usize, usize, usize, usize, usize)> = Vec::new();
            let mut off = 0usize;
            while idx < self.caches.len() {
                let c = &self.caches[idx];
                if !c.device_lru_dirty {
                    idx += 1;
                    continue;
                }
                let e2s_b = c.expert_to_slot.len() * 4;
                let s2e_b = c.slot_to_expert.len() * 4;
                let slu_b = c.slot_last_used.len() * 8;
                let freq_b = c.expert_freq.len();
                let need = (e2s_b + s2e_b + slu_b + 8 + freq_b + 15) & !7;
                if need > pinned_cap {
                    break;
                }
                if off + need > pinned_cap {
                    break;
                }
                let base_off = off;
                let s2e_off = base_off + e2s_b;
                let slu_off = (s2e_off + s2e_b + 7) & !7;
                let step_off = slu_off + slu_b;
                let freq_off = step_off + 8;
                off = (freq_off + freq_b + 7) & !7;
                // SAFETY: `freq_off + freq_b <= pinned_cap`, 8-byte aligned for `u64` slices,
                // and `stream.synchronize()` completes every D2H before reading.
                unsafe {
                    crate::cuda::check_rc(
                        warp34_kernels::ffi::warp34_memcpy_d2h_async(
                            pinned_base.add(base_off).cast(),
                            c.d_expert_to_slot.addr() as *const core::ffi::c_void,
                            e2s_b,
                            stream.handle,
                        ),
                        "coalesced d_expert_to_slot D2H",
                    )?;
                    crate::cuda::check_rc(
                        warp34_kernels::ffi::warp34_memcpy_d2h_async(
                            pinned_base.add(s2e_off).cast(),
                            c.d_slot_to_expert.addr() as *const core::ffi::c_void,
                            s2e_b,
                            stream.handle,
                        ),
                        "coalesced d_slot_to_expert D2H",
                    )?;
                    crate::cuda::check_rc(
                        warp34_kernels::ffi::warp34_memcpy_d2h_async(
                            pinned_base.add(slu_off).cast(),
                            c.d_slot_last_used.addr() as *const core::ffi::c_void,
                            slu_b,
                            stream.handle,
                        ),
                        "coalesced d_slot_last_used D2H",
                    )?;
                    crate::cuda::check_rc(
                        warp34_kernels::ffi::warp34_memcpy_d2h_async(
                            pinned_base.add(step_off).cast(),
                            c.d_step_counter.addr() as *const core::ffi::c_void,
                            8,
                            stream.handle,
                        ),
                        "coalesced d_step_counter D2H",
                    )?;
                    if freq_b > 0 {
                        crate::cuda::check_rc(
                            warp34_kernels::ffi::warp34_memcpy_d2h_async(
                                pinned_base.add(freq_off).cast(),
                                c.d_expert_freq.addr() as *const core::ffi::c_void,
                                freq_b,
                                stream.handle,
                            ),
                            "coalesced d_expert_freq D2H",
                        )?;
                    }
                }
                batch_records.push((idx, base_off, s2e_off, slu_off, step_off, freq_off));
                idx += 1;
            }
            if batch_records.is_empty() {
                self.caches[idx].sync_from_device_if_dirty(stream)?;
                idx += 1;
                continue;
            }
            stream.synchronize()?;
            for (layer_idx, base_off, s2e_off, slu_off, step_off, freq_off) in batch_records {
                let c = &mut self.caches[layer_idx];
                // SAFETY: `stream.synchronize()` completed all D2H into aligned `pinned_base` offsets.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        pinned_base.add(base_off).cast::<i32>(),
                        c.expert_to_slot.as_mut_ptr(),
                        c.expert_to_slot.len(),
                    );
                    core::ptr::copy_nonoverlapping(
                        pinned_base.add(s2e_off).cast::<i32>(),
                        c.slot_to_expert.as_mut_ptr(),
                        c.slot_to_expert.len(),
                    );
                    core::ptr::copy_nonoverlapping(
                        pinned_base.add(slu_off).cast::<u64>(),
                        c.slot_last_used.as_mut_ptr(),
                        c.slot_last_used.len(),
                    );
                    if !c.expert_freq.is_empty() {
                        core::ptr::copy_nonoverlapping(
                            pinned_base.add(freq_off),
                            c.expert_freq.as_mut_ptr(),
                            c.expert_freq.len(),
                        );
                    }
                    let step_val = core::ptr::read(pinned_base.add(step_off).cast::<u64>());
                    c.step_clock = step_val.saturating_add(1).max(1);
                }
                let check_limit = if c.has_cpu_bridge() {
                    if c.k_static <= 1 {
                        c.k_static_pinned
                    } else {
                        c.k_static.max(c.k_static_pinned)
                    }
                } else {
                    c.prefill_hot_limit()
                }
                .min(c.initial_slot_to_expert.len());
                if (0..check_limit).any(|s| c.slot_to_expert[s] != c.initial_slot_to_expert[s]) {
                    c.adapted_slots_dirty = true;
                }
                c.sync_prefill_expert_to_slot(stream)?;
                c.device_lru_dirty = false;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_layer_auto(
        &mut self,
        compute_stream: &crate::cuda::CudaStream,
        is_capturing_graph: bool,
        layer_idx: usize,
        x_addr: u64,
        d_topk_ids_addr: u64,
        d_topk_weights_addr: u64,
        shared_expert_out_addr: u64,
        shared_expert_gate_addr: u64,
        out_addr: u64,
        num_tokens: usize,
        top_k: usize,
    ) -> crate::cuda::Result<()> {
        TieredMoeEngine::execute_auto(
            self.mode,
            &self.stores[layer_idx],
            &mut self.caches[layer_idx],
            &mut self.ws,
            compute_stream,
            is_capturing_graph,
            x_addr,
            d_topk_ids_addr,
            d_topk_weights_addr,
            shared_expert_out_addr,
            shared_expert_gate_addr,
            out_addr,
            num_tokens,
            top_k,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_layer_auto_with_hook(
        &mut self,
        compute_stream: &crate::cuda::CudaStream,
        is_capturing_graph: bool,
        layer_idx: usize,
        x_addr: u64,
        d_topk_ids_addr: u64,
        d_topk_weights_addr: u64,
        shared_expert_out_addr: u64,
        shared_expert_gate_addr: u64,
        out_addr: u64,
        num_tokens: usize,
        top_k: usize,
        pre_routed_hook: Option<PreRoutedHook<'_>>,
    ) -> crate::cuda::Result<()> {
        TieredMoeEngine::execute_auto_with_hook(
            self.mode,
            &self.stores[layer_idx],
            &mut self.caches[layer_idx],
            &mut self.ws,
            compute_stream,
            is_capturing_graph,
            x_addr,
            d_topk_ids_addr,
            d_topk_weights_addr,
            shared_expert_out_addr,
            shared_expert_gate_addr,
            out_addr,
            num_tokens,
            top_k,
            pre_routed_hook,
        )
    }
}
