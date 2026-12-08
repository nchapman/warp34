use super::*;
use crate::cuda::MappedHostBuffer;
use crate::loader::{QuantScheme, SafetensorsArchive};
use std::io::Result;

pub(super) fn require(valid: bool, message: impl Into<String>) -> Result<()> {
    if valid {
        Ok(())
    } else {
        Err(io::Error::new(io::ErrorKind::InvalidData, message.into()))
    }
}

/// Immutable pinned backing for one layer's locally owned, complete experts.
/// EP partitions expert IDs, never the intermediate dimension. Retain this
/// store until every stream reading its mapped address or DMA source completes.
static TOTAL_PINNED_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static WARNED_HEAP_FALLBACK: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn current_pinned_budget_bytes(_current_pinned: usize) -> usize {
    // Budget from the effective host/cgroup total RAM limit (not `cgroup.max - memory.current`),
    // because checkpoint `pread`s fill reclaimable page cache in `memory.current` mid-load and
    // would otherwise falsely demote `HostExpertStore` to pageable heap.
    plan_pinned_host_budget_bytes(crate::cache::detect_total_host_ram_bytes(), 0)
}

fn warn_pinned_heap_fallback_once() {
    if !WARNED_HEAP_FALLBACK.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "warning: pinned host MoE allocation fell back to pageable heap (check memlock / ulimit -l or available host RAM / cgroup limit); H2D expert streaming may be slower"
        );
    }
}

pub(super) struct SharedPinnedSlab(MappedHostBuffer);

impl Drop for SharedPinnedSlab {
    fn drop(&mut self) {
        TOTAL_PINNED_BYTES.fetch_sub(self.0.len_bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(super) struct PinnedSlabPool {
    current: Option<(std::sync::Arc<SharedPinnedSlab>, usize)>,
    max_slab_layers: usize,
}

impl PinnedSlabPool {
    pub(super) fn new(max_slab_layers: usize) -> Self {
        Self {
            current: None,
            max_slab_layers: max_slab_layers.max(1),
        }
    }

    pub(super) fn alloc_layer(
        &mut self,
        layer_bytes: usize,
        remaining_layers: usize,
        prefer_mapped: bool,
    ) -> Result<HostPackStorage> {
        if !prefer_mapped || layer_bytes == 0 {
            return Ok(HostPackStorage::alloc_unzeroed(layer_bytes, false));
        }
        if let Some((ref slab, used)) = self.current
            && used.saturating_add(layer_bytes) <= slab.0.len_bytes
        {
            let slab_arc = slab.clone();
            let offset = used;
            self.current = Some((slab_arc.clone(), used + layer_bytes));
            return Ok(HostPackStorage::MappedSlice {
                slab: slab_arc,
                offset,
                len: layer_bytes,
            });
        }
        self.current = None;
        let mut try_layers = remaining_layers.clamp(1, self.max_slab_layers);
        let budget_bytes = current_pinned_budget_bytes(
            TOTAL_PINNED_BYTES.load(std::sync::atomic::Ordering::Acquire),
        );
        while try_layers >= 1 {
            if let Some(slab_bytes) = layer_bytes.checked_mul(try_layers) {
                let reserved = TOTAL_PINNED_BYTES
                    .try_update(
                        std::sync::atomic::Ordering::AcqRel,
                        std::sync::atomic::Ordering::Acquire,
                        |cur| {
                            let next = cur.checked_add(slab_bytes)?;
                            (next <= budget_bytes).then_some(next)
                        },
                    )
                    .is_ok();
                if reserved {
                    if let Ok(m) = MappedHostBuffer::alloc_unzeroed(slab_bytes) {
                        let slab_arc = std::sync::Arc::new(SharedPinnedSlab(m));
                        if try_layers > 1 {
                            self.current = Some((slab_arc.clone(), layer_bytes));
                        }
                        return Ok(HostPackStorage::MappedSlice {
                            slab: slab_arc,
                            offset: 0,
                            len: layer_bytes,
                        });
                    }
                    TOTAL_PINNED_BYTES.fetch_sub(slab_bytes, std::sync::atomic::Ordering::Release);
                }
            }
            if try_layers == 1 {
                break;
            }
            try_layers /= 2;
        }
        warn_pinned_heap_fallback_once();
        Ok(HostPackStorage::Heap(vec![0u8; layer_bytes]))
    }
}

pub(super) enum HostPackStorage {
    Mapped(MappedHostBuffer),
    MappedSlice {
        slab: std::sync::Arc<SharedPinnedSlab>,
        offset: usize,
        len: usize,
    },
    Heap(Vec<u8>),
}

impl Drop for HostPackStorage {
    fn drop(&mut self) {
        if let Self::Mapped(m) = self {
            TOTAL_PINNED_BYTES.fetch_sub(m.len_bytes, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl HostPackStorage {
    /// Allocates unzeroed pinned storage (or zeroed heap fallback).
    /// Callers MUST initialize all `0..bytes` via `raw_mut_ptr()` before calling `as_slice()`.
    fn alloc_unzeroed(bytes: usize, prefer_mapped: bool) -> Self {
        let cur = TOTAL_PINNED_BYTES.load(std::sync::atomic::Ordering::Acquire);
        let budget_bytes = current_pinned_budget_bytes(cur);
        if prefer_mapped
            && bytes > 0
            && cur.saturating_add(bytes) <= budget_bytes
            && let Ok(m) = MappedHostBuffer::alloc_unzeroed(bytes)
        {
            TOTAL_PINNED_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
            return Self::Mapped(m);
        }
        if prefer_mapped && bytes > 0 {
            warn_pinned_heap_fallback_once();
        }
        Self::Heap(vec![0u8; bytes])
    }

    fn raw_mut_ptr(&mut self) -> *mut u8 {
        match self {
            Self::Mapped(m) => m.host_ptr.cast::<u8>(),
            // SAFETY: `offset + len <= slab.0.len_bytes` by `PinnedSlabPool` construction.
            Self::MappedSlice { slab, offset, .. } => unsafe {
                slab.0.host_ptr.cast::<u8>().add(*offset)
            },
            Self::Heap(v) => v.as_mut_ptr(),
        }
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            // SAFETY: `m.host_ptr` points to a fully initialized `m.len_bytes`-byte allocation
            // alive for the lifetime of `&self`.
            Self::Mapped(m) => unsafe {
                std::slice::from_raw_parts(m.host_ptr.cast::<u8>(), m.len_bytes)
            },
            // SAFETY: `offset + len <= slab.0.len_bytes` and all `len` bytes are initialized
            // before `HostExpertStore` exposes `&self`.
            Self::MappedSlice { slab, offset, len } => unsafe {
                std::slice::from_raw_parts(slab.0.host_ptr.cast::<u8>().add(*offset), *len)
            },
            Self::Heap(v) => v.as_slice(),
        }
    }

    fn len_bytes(&self) -> usize {
        match self {
            Self::Mapped(m) => m.len_bytes,
            Self::MappedSlice { len, .. } => *len,
            Self::Heap(v) => v.len(),
        }
    }

    fn mapped_dev_ptr(&self) -> u64 {
        match self {
            Self::Mapped(m) => m.dev_ptr as u64,
            Self::MappedSlice { slab, offset, .. } => {
                (slab.0.dev_ptr as u64).wrapping_add(*offset as u64)
            }
            Self::Heap(_) => 0,
        }
    }
}

#[derive(Clone, Copy)]
struct SendMutPtr(*mut u8);
// SAFETY: Used only to send disjoint `[offset .. offset + len]` non-overlapping raw pointers
// across scoped loader worker threads.
unsafe impl Send for SendMutPtr {}

pub(super) struct ResolvedExpertsMeta {
    pub(super) layout: ExpertPackLayout,
    pub(super) expert_ids: Range<usize>,
    pub(super) experts_prefix: String,
    pub(super) resolved_prefix: String,
    pub(super) is_compressed_tensors: bool,
    pub(super) gate_had: usize,
    pub(super) up_had: usize,
    pub(super) down_had: usize,
    pub(super) check_hadamard_all: bool,
    pub(super) num_experts: usize,
}

#[derive(Clone)]
pub struct HostExpertStore {
    storage: std::sync::Arc<HostPackStorage>,
    layout: ExpertPackLayout,
    expert_ids: Range<usize>,
    /// Maps local expert index `le = global_id - expert_ids.start` to packed slot index in
    /// `storage` (`0..host_num_experts`), or `-1` if statically VRAM-resident with no host copy.
    /// `None` means identity mapping (`host_slot == le`, all `expert_ids.len()` experts stored).
    local_to_host_slot: Option<std::sync::Arc<[i32]>>,
    host_num_experts: usize,
}

impl HostExpertStore {
    /// Load only this EP rank's experts, bounded by an explicit pinned-RAM budget.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        archive: &SafetensorsArchive,
        experts_prefix: &str,
        quant: &QuantScheme,
        layout: ExpertPackLayout,
        num_experts: usize,
        ep_rank: usize,
        ep_size: usize,
        max_pinned_bytes: usize,
    ) -> Result<Self> {
        Self::load_with_pin(
            archive,
            experts_prefix,
            quant,
            layout,
            num_experts,
            ep_rank,
            ep_size,
            max_pinned_bytes,
            true,
        )
    }

    /// Load only this EP rank's experts, optionally using mapped pinned RAM (`prefer_mapped`).
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_pin(
        archive: &SafetensorsArchive,
        experts_prefix: &str,
        quant: &QuantScheme,
        layout: ExpertPackLayout,
        num_experts: usize,
        ep_rank: usize,
        ep_size: usize,
        max_pinned_bytes: usize,
        prefer_mapped: bool,
    ) -> Result<Self> {
        let store = Self::load_with_storage(
            archive,
            experts_prefix,
            quant,
            layout,
            num_experts,
            ep_rank,
            ep_size,
            max_pinned_bytes,
            prefer_mapped,
            None,
        )?;
        archive.drop_page_cache();
        Ok(store)
    }

    pub(super) fn resolve_experts_meta(
        archive: &SafetensorsArchive,
        experts_prefix: &str,
        quant: &QuantScheme,
        layout: ExpertPackLayout,
        num_experts: usize,
        ep_rank: usize,
        ep_size: usize,
    ) -> Result<ResolvedExpertsMeta> {
        require(
            matches!(ep_size, 1 | 2 | 4)
                && ep_rank < ep_size
                && num_experts > 0
                && num_experts.is_multiple_of(ep_size),
            "invalid expert parallel partition",
        )?;
        // Revalidate public geometry before using it to size or address unsafe storage.
        require(
            layout
                == ExpertPackLayout::new_with_bits(
                    layout.intermediate,
                    layout.hidden,
                    layout.group_size,
                    layout.bits,
                )?
                .with_down_hadamard(layout.down_hadamard_block_size)?,
            "inconsistent expert pack layout",
        )?;
        let count = num_experts / ep_size;
        let expert_ids = ep_rank * count..(ep_rank + 1) * count;
        let first_id = expert_ids.start;
        let (resolved_prefix, is_compressed_tensors) = if let Some(real_wp) = archive.resolve_name(
            &format!("{experts_prefix}.{first_id}.gate_proj.weight_packed"),
        ) {
            let pfx = real_wp
                .strip_suffix(&format!(".{first_id}.gate_proj.weight_packed"))
                .unwrap_or(experts_prefix)
                .to_string();
            (pfx, true)
        } else if let Some(real_qw) =
            archive.resolve_name(&format!("{experts_prefix}.{first_id}.gate_proj.qweight"))
        {
            let pfx = real_qw
                .strip_suffix(&format!(".{first_id}.gate_proj.qweight"))
                .unwrap_or(experts_prefix)
                .to_string();
            (pfx, false)
        } else {
            (experts_prefix.to_string(), false)
        };
        let resolved_prefix_ref = resolved_prefix.as_str();
        let first_gate_name = format!("{resolved_prefix_ref}.{first_id}.gate_proj");
        let first_up_name = format!("{resolved_prefix_ref}.{first_id}.up_proj");
        let first_down_name = format!("{resolved_prefix_ref}.{first_id}.down_proj");
        let gate_had = quant.input_hadamard(&first_gate_name)?.unwrap_or(0);
        let up_had = quant.input_hadamard(&first_up_name)?.unwrap_or(0);
        let down_had = quant.input_hadamard(&first_down_name)?.unwrap_or(0);
        require(
            gate_had == up_had
                && crate::loader::is_valid_hadamard_block_for_dim(gate_had, layout.hidden),
            "inconsistent or unsupported input Hadamard block size on routed MoE gate_proj/up_proj",
        )?;
        require(
            crate::loader::is_valid_hadamard_block_for_dim(down_had, layout.intermediate)
                && (layout.down_hadamard_block_size == 0
                    || layout.down_hadamard_block_size == down_had),
            "inconsistent or unsupported input Hadamard block size on routed MoE down_proj",
        )?;
        let check_hadamard_all = quant.has_transforms();
        let layout = layout.with_down_hadamard(down_had)?;
        let expert_quant = quant
            .for_linear(&first_gate_name)
            .ok()
            .filter(|q| *q != QuantScheme::Unquantized)
            .unwrap_or_else(|| quant.clone());
        require(
            expert_quant.symmetric_gptq_u2_or_u4_group_size() == Some(layout.group_size),
            "host expert store requires symmetric 2-bit/4-bit GPTQ/AutoRound/CompressedTensors W2A16/W4A16",
        )?;

        // Validate qzeros and g_idx on the first local expert (plus dimensions on all experts in parallel).
        if let Some(first_expert_id) = expert_ids.clone().next() {
            let prefix = format!("{experts_prefix}.{first_expert_id}");
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                let name = format!("{prefix}.{projection}.qzeros");
                if let Some(name) = archive.resolve_name(&name) {
                    require(
                        archive.read_u32(&name)?.iter().all(|&v| v == 0x7777_7777),
                        format!("{name}: expected symmetric U4B8 zero points"),
                    )?;
                }
                let name = format!("{prefix}.{projection}.g_idx");
                if let Some(name) = archive.resolve_name(&name) {
                    let k = if projection == "down_proj" {
                        layout.intermediate
                    } else {
                        layout.hidden
                    };
                    crate::loader::validate_static_gptq_g_idx(
                        &archive.read_u32(&name)?,
                        k,
                        layout.group_size,
                        &name,
                    )?;
                }
            }
        }

        Ok(ResolvedExpertsMeta {
            layout,
            expert_ids,
            experts_prefix: experts_prefix.to_string(),
            resolved_prefix,
            is_compressed_tensors,
            gate_had,
            up_had,
            down_had,
            check_hadamard_all,
            num_experts,
        })
    }

    /// Unpacks `global_expert_ids` into `dst_base_ptr` (at sequential `i * meta.layout.stride`
    /// offsets) in parallel across scoped loader worker threads.
    ///
    /// # Safety
    /// `dst_base_ptr` must point to at least `global_expert_ids.len() * meta.layout.stride`
    /// writable bytes that are not aliased for the duration of this call.
    unsafe fn pack_experts_into_ptr(
        archive: &SafetensorsArchive,
        meta: &ResolvedExpertsMeta,
        quant: &QuantScheme,
        global_expert_ids: &[usize],
        dst_base_ptr: *mut u8,
        ep_size: usize,
        validate_hadamard: bool,
    ) -> Result<()> {
        let count = global_expert_ids.len();
        if count == 0 {
            if validate_hadamard && meta.check_hadamard_all {
                use std::fmt::Write as _;
                let mut key_buf = String::with_capacity(96);
                for expert_id in 0..meta.num_experts {
                    key_buf.clear();
                    let _ = write!(
                        &mut key_buf,
                        "{}.{expert_id}.gate_proj",
                        meta.resolved_prefix
                    );
                    let e_gate = quant.input_hadamard(&key_buf)?.unwrap_or(0);
                    key_buf.clear();
                    let _ = write!(&mut key_buf, "{}.{expert_id}.up_proj", meta.resolved_prefix);
                    let e_up = quant.input_hadamard(&key_buf)?.unwrap_or(0);
                    key_buf.clear();
                    let _ = write!(
                        &mut key_buf,
                        "{}.{expert_id}.down_proj",
                        meta.resolved_prefix
                    );
                    let e_down = quant.input_hadamard(&key_buf)?.unwrap_or(0);
                    require(
                        e_gate == meta.gate_had && e_up == meta.up_had && e_down == meta.down_had,
                        "routed MoE experts within a layer must share uniform input Hadamard transforms",
                    )?;
                }
            }
            return Ok(());
        }
        let num_threads = std::thread::available_parallelism()
            .map_or(8, |n| (n.get() / ep_size.max(1)).clamp(1, 16))
            .min(count.max(1));
        let experts_per_chunk = count.div_ceil(num_threads).max(1);
        let num_chunks = count.div_ceil(experts_per_chunk);
        let had_experts_per_chunk = meta.num_experts.div_ceil(num_chunks.max(1));
        let stride = meta.layout.stride;
        let layout_ref = &meta.layout;
        let resolved_prefix_ref = meta.resolved_prefix.as_str();
        let experts_prefix = meta.experts_prefix.as_str();
        let is_compressed_tensors = meta.is_compressed_tensors;
        let check_hadamard_all = validate_hadamard && meta.check_hadamard_all;
        let gate_had = meta.gate_had;
        let up_had = meta.up_had;
        let down_had = meta.down_had;
        let num_experts = meta.num_experts;
        let gu_half_packed = layout_ref.gate_up_packed.len() / 2;
        let gu_half_scales = layout_ref.gate_up_scales.len() / 2;

        std::thread::scope(|s| -> Result<()> {
            let mut handles = Vec::with_capacity(num_chunks);
            for chunk_idx in 0..num_chunks {
                let local_start = chunk_idx * experts_per_chunk;
                let chunk_count = (count - local_start).min(experts_per_chunk);
                let chunk_ids = &global_expert_ids[local_start..local_start + chunk_count];
                // SAFETY: `local_start * stride + chunk_count * stride <= count * stride`, and chunks are disjoint.
                let chunk_ptr = SendMutPtr(unsafe { dst_base_ptr.add(local_start * stride) });
                let had_start = chunk_idx * had_experts_per_chunk;
                let had_end = (had_start + had_experts_per_chunk).min(num_experts);
                handles.push(s.spawn(move || -> Result<()> {
                    let chunk_ptr = chunk_ptr;
                    let mut key_buf = String::with_capacity(96);
                    if check_hadamard_all && had_start < had_end {
                        use std::fmt::Write as _;
                        for expert_id in had_start..had_end {
                            key_buf.clear();
                            let _ =
                                write!(&mut key_buf, "{resolved_prefix_ref}.{expert_id}.gate_proj");
                            let e_gate = quant.input_hadamard(&key_buf)?.unwrap_or(0);
                            key_buf.clear();
                            let _ =
                                write!(&mut key_buf, "{resolved_prefix_ref}.{expert_id}.up_proj");
                            let e_up = quant.input_hadamard(&key_buf)?.unwrap_or(0);
                            key_buf.clear();
                            let _ =
                                write!(&mut key_buf, "{resolved_prefix_ref}.{expert_id}.down_proj");
                            let e_down = quant.input_hadamard(&key_buf)?.unwrap_or(0);
                            require(
                                e_gate == gate_had && e_up == up_had && e_down == down_had,
                                "routed MoE experts within a layer must share uniform input Hadamard transforms",
                            )?;
                        }
                    }

                    let mut raw_qw_bytes = if is_compressed_tensors && layout_ref.bits != 4 {
                        Vec::new()
                    } else {
                        vec![0u8; gu_half_packed.max(layout_ref.down_packed.len())]
                    };
                    let mut raw_sc_words =
                        vec![0u16; (gu_half_scales / 2).max(layout_ref.down_scales.len() / 2)];
                    let mut gptq_sc_bytes = if is_compressed_tensors {
                        Vec::new()
                    } else {
                        vec![0u8; gu_half_scales.max(layout_ref.down_scales.len())]
                    };
                    for (i, &expert_id) in chunk_ids.iter().enumerate() {
                        // SAFETY: `i < chunk_count`, so `pack_ptr..pack_ptr + stride` is exclusively owned by this thread.
                        let pack_ptr = unsafe { chunk_ptr.0.add(i * stride) };
                        // SAFETY: `down_scales.end <= stride` by `ExpertPackLayout`, and `pack_ptr` owns `stride` writable bytes.
                        unsafe {
                            core::ptr::write_bytes(
                                pack_ptr.add(layout_ref.down_scales.end),
                                0,
                                stride - layout_ref.down_scales.end,
                            );
                        }
                        for (proj_name, n_exp, k_exp, w_range, s_range) in [
                            (
                                "gate_proj",
                                layout_ref.intermediate,
                                layout_ref.hidden,
                                layout_ref.gate_up_packed.start
                                    ..layout_ref.gate_up_packed.start + gu_half_packed,
                                layout_ref.gate_up_scales.start
                                    ..layout_ref.gate_up_scales.start + gu_half_scales,
                            ),
                            (
                                "up_proj",
                                layout_ref.intermediate,
                                layout_ref.hidden,
                                layout_ref.gate_up_packed.start + gu_half_packed
                                    ..layout_ref.gate_up_packed.end,
                                layout_ref.gate_up_scales.start + gu_half_scales
                                    ..layout_ref.gate_up_scales.end,
                            ),
                            (
                                "down_proj",
                                layout_ref.hidden,
                                layout_ref.intermediate,
                                layout_ref.down_packed.clone(),
                                layout_ref.down_scales.clone(),
                            ),
                        ] {
                            use std::fmt::Write as _;
                            let k8 = k_exp / 8;
                            let num_groups = k_exp / layout_ref.group_size;
                            if is_compressed_tensors {
                                key_buf.clear();
                                let _ = write!(
                                    key_buf,
                                    "{resolved_prefix_ref}.{expert_id}.{proj_name}.weight_packed"
                                );
                                let wp_info = archive.tensor_info(&key_buf)?;
                                key_buf.clear();
                                let _ = write!(
                                    key_buf,
                                    "{resolved_prefix_ref}.{expert_id}.{proj_name}.weight_scale"
                                );
                                let ws_info = archive.tensor_info(&key_buf).map_err(|_| {
                                    io::Error::other(format!(
                                        "missing {experts_prefix}.{expert_id}.{proj_name}.weight_scale"
                                    ))
                                })?;
                                let is_u2 = k8.is_multiple_of(2) && wp_info.shape == [n_exp, k8 / 2];
                                require(
                                    (if layout_ref.bits == 2 {
                                        is_u2
                                    } else {
                                        wp_info.shape == [n_exp, k8] || is_u2
                                    }) && ws_info.shape == [n_exp, num_groups],
                                    format!(
                                        "mismatched compressed-tensors weight_packed {:?} / weight_scale {:?} (2/4-bit) on '{experts_prefix}.{expert_id}.{proj_name}'",
                                        wp_info.shape, ws_info.shape
                                    ),
                                )?;
                                let mut u2_dilated_half_offset = false;
                                if is_u2 && layout_ref.bits == 4 {
                                    key_buf.clear();
                                    let _ = write!(
                                        key_buf,
                                        "{resolved_prefix_ref}.{expert_id}.{proj_name}"
                                    );
                                    u2_dilated_half_offset =
                                        quant.for_linear(&key_buf)?.u2_code_offset_half();
                                    let u2_len = w_range.len() / 2;
                                    if raw_qw_bytes.len() < u2_len {
                                        raw_qw_bytes.resize(u2_len, 0);
                                    }
                                    let u2_buf = &mut raw_qw_bytes[..u2_len];
                                    archive.read_exact_info(wp_info, u2_buf)?;
                                    // SAFETY: `w_range` lies within `0..stride` of `pack_ptr`.
                                    let dst_w_ptr = unsafe { pack_ptr.add(w_range.start) };
                                    for (word_idx, src_word) in
                                        u2_buf.as_chunks::<4>().0.iter().enumerate()
                                    {
                                        let w = u32::from_le_bytes(*src_word);
                                        for (half_idx, half) in
                                            [w & 0xFFFF, w >> 16].into_iter().enumerate()
                                        {
                                            let mut x = half;
                                            x = (x | (x << 8)) & 0x00FF_00FF;
                                            x = (x | (x << 4)) & 0x0F0F_0F0F;
                                            x = (x | (x << 2)) & 0x3333_3333;
                                            x = if u2_dilated_half_offset {
                                                (x << 1).wrapping_add(0x5555_5555)
                                            } else {
                                                x.wrapping_add(0x6666_6666)
                                            };
                                            // SAFETY: `word_idx * 8 + half_idx * 4 + 4 <= w_range.len()` inside `dst_w_ptr`.
                                            unsafe {
                                                core::ptr::copy_nonoverlapping(
                                                    x.to_le_bytes().as_ptr(),
                                                    dst_w_ptr.add(word_idx * 8 + half_idx * 4),
                                                    4,
                                                );
                                            }
                                        }
                                    }
                                } else {
                                    // `weight_packed` is already N-major (`[n_exp, k8 / 2]` for 2-bit or `[n_exp, k8]` for 4-bit).
                                    // SAFETY: `w_range` lies within `0..stride` of `pack_ptr`.
                                    unsafe {
                                        archive.read_exact_info_raw(
                                            wp_info,
                                            pack_ptr.add(w_range.start),
                                            w_range.len(),
                                        )?;
                                    }
                                }
                                // `weight_scale` is already N-major `[n_exp, num_groups]`.
                                let sc_words = &mut raw_sc_words[..n_exp * num_groups];
                                archive.read_f16_bits_info_into(ws_info, sc_words)?;
                                if u2_dilated_half_offset {
                                    for s in sc_words.iter_mut() {
                                        *s = crate::cuda::f32_to_f16(
                                            crate::cuda::f16_to_f32(*s) * 0.5,
                                        );
                                    }
                                }
                                #[cfg(target_endian = "little")]
                                // SAFETY: `sc_words` has `s_range.len() / 2` `u16` elements (`s_range.len()` LE bytes),
                                // and `s_range` lies within `0..stride` of `pack_ptr`.
                                unsafe {
                                    core::ptr::copy_nonoverlapping(
                                        sc_words.as_ptr().cast::<u8>(),
                                        pack_ptr.add(s_range.start),
                                        s_range.len(),
                                    );
                                }
                                #[cfg(not(target_endian = "little"))]
                                unsafe {
                                    let dst_s_ptr = pack_ptr.add(s_range.start);
                                    for (idx_s, &s) in sc_words.iter().enumerate() {
                                        core::ptr::copy_nonoverlapping(
                                            s.to_le_bytes().as_ptr(),
                                            dst_s_ptr.add(idx_s * 2),
                                            2,
                                        );
                                    }
                                }
                            } else {
                                key_buf.clear();
                                let _ = write!(
                                    key_buf,
                                    "{resolved_prefix_ref}.{expert_id}.{proj_name}.qweight"
                                );
                                let qw_info = archive.tensor_info(&key_buf).map_err(|_| {
                                    io::Error::other(format!(
                                        "missing {experts_prefix}.{expert_id}.{proj_name}.qweight"
                                    ))
                                })?;
                                key_buf.clear();
                                let _ = write!(
                                    key_buf,
                                    "{resolved_prefix_ref}.{expert_id}.{proj_name}.scales"
                                );
                                let sc_info = archive.tensor_info(&key_buf).map_err(|_| {
                                    io::Error::other(format!(
                                        "missing {experts_prefix}.{expert_id}.{proj_name}.scales"
                                    ))
                                })?;
                                require(
                                    qw_info.shape == [k8, n_exp]
                                        && sc_info.shape == [num_groups, n_exp],
                                    format!(
                                        "CUDA error -10 in model loader error: mismatched GPTQ qweight {:?} / scales {:?} (4-bit) on '{experts_prefix}.{expert_id}.{proj_name}'",
                                        qw_info.shape, sc_info.shape
                                    ),
                                )?;
                                let qw_buf = &mut raw_qw_bytes[..w_range.len()];
                                archive.read_exact_info(qw_info, qw_buf)?;
                                // SAFETY: `w_range` lies within `0..stride` of `pack_ptr`.
                                let dst_w_ptr = unsafe { pack_ptr.add(w_range.start) };
                                // Cache-blocked transpose `[k8, n_exp]` u32 words -> `[n_exp, k8]` u32 words
                                // with sequential destination writes into pinned `dst_w_ptr`.
                                const TILE: usize = 32;
                                let mut tile = [[[0u8; 4]; TILE]; TILE];
                                for col_base in (0..k8).step_by(TILE) {
                                    let col_len = (k8 - col_base).min(TILE);
                                    for row_base in (0..n_exp).step_by(TILE) {
                                        let row_len = (n_exp - row_base).min(TILE);
                                        for c in 0..col_len {
                                            let src_row = &qw_buf
                                                [(col_base + c) * n_exp * 4 + row_base * 4..];
                                            for (r, slot) in
                                                src_row.as_chunks::<4>().0.iter().enumerate().take(row_len)
                                            {
                                                tile[r][c] = *slot;
                                            }
                                        }
                                        for (r, tile_row) in tile.iter().enumerate().take(row_len) {
                                            let dst_row_off =
                                                ((row_base + r) * k8 + col_base) * 4;
                                            // SAFETY: `dst_row_off + col_len * 4 <= w_range.len()` inside `dst_w_ptr`.
                                            unsafe {
                                                core::ptr::copy_nonoverlapping(
                                                    tile_row.as_ptr().cast::<u8>(),
                                                    dst_w_ptr.add(dst_row_off),
                                                    col_len * 4,
                                                );
                                            }
                                        }
                                    }
                                }
                                let sc_words = &mut raw_sc_words[..num_groups * n_exp];
                                archive.read_f16_bits_info_into(sc_info, sc_words)?;
                                let sc_out = &mut gptq_sc_bytes[..s_range.len()];
                                for row in 0..n_exp {
                                    let dst_row =
                                        &mut sc_out[row * num_groups * 2..(row + 1) * num_groups * 2];
                                    for (g, dst_elem) in
                                        dst_row.as_chunks_mut::<2>().0.iter_mut().enumerate()
                                    {
                                        dst_elem.copy_from_slice(
                                            &sc_words[g * n_exp + row].to_le_bytes(),
                                        );
                                    }
                                }
                                // SAFETY: `sc_out` has `s_range.len()` initialized bytes and `s_range` lies within `pack_ptr`.
                                unsafe {
                                    core::ptr::copy_nonoverlapping(
                                        sc_out.as_ptr(),
                                        pack_ptr.add(s_range.start),
                                        s_range.len(),
                                    );
                                }
                            }
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join()
                    .map_err(|_| io::Error::other("HostExpertStore loader thread panicked"))??;
            }
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_with_storage(
        archive: &SafetensorsArchive,
        experts_prefix: &str,
        quant: &QuantScheme,
        layout: ExpertPackLayout,
        num_experts: usize,
        ep_rank: usize,
        ep_size: usize,
        max_pinned_bytes: usize,
        prefer_mapped: bool,
        preallocated: Option<HostPackStorage>,
    ) -> Result<Self> {
        let meta = Self::resolve_experts_meta(
            archive,
            experts_prefix,
            quant,
            layout,
            num_experts,
            ep_rank,
            ep_size,
        )?;
        let count = meta.expert_ids.len();
        let bytes = meta
            .layout
            .stride
            .checked_mul(count)
            .ok_or_else(|| io::Error::other("expert store size overflow"))?;
        require(
            bytes <= max_pinned_bytes,
            format!("expert store needs {bytes} pinned bytes, budget is {max_pinned_bytes}"),
        )?;
        let mut storage = match preallocated {
            Some(pre) if pre.len_bytes() == bytes => pre,
            _ => HostPackStorage::alloc_unzeroed(bytes, prefer_mapped),
        };
        let all_ids: Vec<usize> = meta.expert_ids.clone().collect();
        // SAFETY: `storage` owns `count * meta.layout.stride == bytes` writable bytes.
        unsafe {
            Self::pack_experts_into_ptr(
                archive,
                &meta,
                quant,
                &all_ids,
                storage.raw_mut_ptr(),
                ep_size,
                true,
            )?;
        }
        Ok(Self {
            storage: std::sync::Arc::new(storage),
            layout: meta.layout,
            expert_ids: meta.expert_ids,
            local_to_host_slot: None,
            host_num_experts: count,
        })
    }

    /// Loads only the cold subset of this EP rank's experts (excluding `static_experts` that
    /// are streamed directly into GPU VRAM), storing a compact `local_to_host_slot[le]` table.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_cold_with_meta(
        archive: &SafetensorsArchive,
        meta: &ResolvedExpertsMeta,
        quant: &QuantScheme,
        ep_size: usize,
        local_to_host_slot: Vec<i32>,
        cold_global_ids: &[usize],
        prefer_mapped: bool,
        preallocated: Option<HostPackStorage>,
    ) -> Result<Self> {
        let cold_count = cold_global_ids.len();
        let bytes = meta
            .layout
            .stride
            .checked_mul(cold_count)
            .ok_or_else(|| io::Error::other("cold expert store size overflow"))?;
        let mut storage = if cold_count == 0 {
            HostPackStorage::Heap(Vec::new())
        } else {
            match preallocated {
                Some(pre) if pre.len_bytes() == bytes => pre,
                _ => HostPackStorage::alloc_unzeroed(bytes, prefer_mapped),
            }
        };
        // SAFETY: `storage` owns `cold_count * meta.layout.stride == bytes` writable bytes.
        unsafe {
            Self::pack_experts_into_ptr(
                archive,
                meta,
                quant,
                cold_global_ids,
                storage.raw_mut_ptr(),
                ep_size,
                true,
            )?;
        }
        Ok(Self {
            storage: std::sync::Arc::new(storage),
            layout: meta.layout.clone(),
            expert_ids: meta.expert_ids.clone(),
            local_to_host_slot: Some(std::sync::Arc::from(local_to_host_slot)),
            host_num_experts: cold_count,
        })
    }

    /// Streams `static_experts` directly from `archive` into `dst_table` slots `0..static_experts.len()`
    /// via `ws` staging buffers without retaining any duplicate copy in host RAM.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stream_static_experts_to_vram_async(
        archive: &SafetensorsArchive,
        meta: &ResolvedExpertsMeta,
        quant: &QuantScheme,
        ep_size: usize,
        static_experts: &[usize],
        ws: &TieredMoeWorkspace,
        dst_table: &DeviceExpertSlotTable,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<()> {
        if static_experts.is_empty() {
            return Ok(());
        }
        let stride = meta.layout.stride;
        let chunk_cap = ws.stage_capacity;
        let mut fallback_buf: Vec<u8> = Vec::new();
        for (chunk_idx, chunk) in static_experts.chunks(chunk_cap).enumerate() {
            let chunk_start = chunk_idx * chunk_cap;
            let n = chunk.len();
            let total_bytes = n * stride;
            let buf_idx = chunk_idx & 1;
            let dst_slots: Vec<i32> = (chunk_start as i32..(chunk_start + n) as i32).collect();
            if let Some(ref h_stage) = ws.h_stage_packs {
                ws.compute_done_events[buf_idx].synchronize()?;
                // SAFETY: `compute_done_events[buf_idx]` completed and `h_stage[buf_idx]` holds
                // at least `chunk_cap * stride >= total_bytes` writable bytes.
                unsafe {
                    Self::pack_experts_into_ptr(
                        archive,
                        meta,
                        quant,
                        chunk,
                        h_stage[buf_idx].host_ptr.cast::<u8>(),
                        ep_size,
                        false,
                    )
                    .map_err(|e| {
                        crate::cuda::CudaError::with_detail(
                            -1,
                            "stream_static_experts_to_vram_async",
                            e.to_string(),
                        )
                    })?;
                    let pinned_src = std::slice::from_raw_parts(
                        h_stage[buf_idx].host_ptr.cast::<u8>(),
                        total_bytes,
                    );
                    ws.d_stage_packs[buf_idx].copy_from_host(pinned_src, stream)?;
                }
                ws.d_miss_victim_slots.copy_from_host(&dst_slots, stream)?;
                dst_table.unpack_staged(
                    stream,
                    ws.d_stage_packs[buf_idx].addr(),
                    ws.d_miss_victim_slots.addr(),
                    n,
                )?;
                ws.compute_done_events[buf_idx].record(stream)?;
            } else {
                fallback_buf.resize(total_bytes, 0);
                // SAFETY: `fallback_buf` has `total_bytes == n * stride` writable bytes.
                unsafe {
                    Self::pack_experts_into_ptr(
                        archive,
                        meta,
                        quant,
                        chunk,
                        fallback_buf.as_mut_ptr(),
                        ep_size,
                        false,
                    )
                    .map_err(|e| {
                        crate::cuda::CudaError::with_detail(
                            -1,
                            "stream_static_experts_to_vram_async",
                            e.to_string(),
                        )
                    })?;
                }
                ws.d_stage_packs[0].copy_from_host(&fallback_buf, stream)?;
                ws.d_miss_victim_slots.copy_from_host(&dst_slots, stream)?;
                dst_table.unpack_staged(
                    stream,
                    ws.d_stage_packs[0].addr(),
                    ws.d_miss_victim_slots.addr(),
                    n,
                )?;
                // Must synchronize before `fallback_buf` is overwritten or dropped.
                stream.synchronize()?;
            }
        }
        Ok(())
    }

    /// Constructs a `HostExpertStore` directly from pre-packed contiguous expert slots.
    pub fn from_raw_packs(
        layout: ExpertPackLayout,
        expert_ids: Range<usize>,
        raw_packs: &[u8],
        max_pinned_bytes: usize,
    ) -> Result<Self> {
        require(
            layout
                == ExpertPackLayout::new_with_bits(
                    layout.intermediate,
                    layout.hidden,
                    layout.group_size,
                    layout.bits,
                )?
                .with_down_hadamard(layout.down_hadamard_block_size)?,
            "inconsistent expert pack layout",
        )?;
        let count = expert_ids.len();
        let bytes = layout
            .stride
            .checked_mul(count)
            .ok_or_else(|| io::Error::other("expert store size overflow"))?;
        require(
            count > 0 && raw_packs.len() == bytes,
            "invalid raw_packs length for HostExpertStore::from_raw_packs",
        )?;
        require(
            bytes <= max_pinned_bytes,
            format!("expert store needs {bytes} pinned bytes, budget is {max_pinned_bytes}"),
        )?;
        let mut storage = HostPackStorage::alloc_unzeroed(bytes, true);
        // SAFETY: `raw_packs` has `bytes` initialized bytes and `storage.raw_mut_ptr()` points to `bytes` writable bytes.
        unsafe {
            core::ptr::copy_nonoverlapping(raw_packs.as_ptr(), storage.raw_mut_ptr(), bytes);
        }
        Ok(Self {
            storage: std::sync::Arc::new(storage),
            layout,
            expert_ids,
            local_to_host_slot: None,
            host_num_experts: count,
        })
    }

    pub fn layout(&self) -> &ExpertPackLayout {
        &self.layout
    }
    pub fn expert_ids(&self) -> Range<usize> {
        self.expert_ids.clone()
    }
    pub fn pinned_bytes(&self) -> usize {
        self.storage.len_bytes()
    }
    pub fn mapped_dev_ptr(&self) -> u64 {
        self.storage.mapped_dev_ptr()
    }
    pub fn raw_packs_ptr(&self) -> *const u8 {
        self.storage.as_slice().as_ptr()
    }
    pub fn local_to_host_slot(&self) -> Option<&[i32]> {
        self.local_to_host_slot.as_deref()
    }
    pub fn host_num_experts(&self) -> usize {
        self.host_num_experts
    }
    pub fn is_cold_only(&self) -> bool {
        self.local_to_host_slot.is_some()
    }

    /// Maps `global_id` to its packed slot index in host storage (`0..host_num_experts`),
    /// returning `None` if `global_id` is out of range or statically VRAM-resident only.
    #[inline]
    pub fn host_slot(&self, global_id: usize) -> Option<usize> {
        if !self.expert_ids.contains(&global_id) {
            return None;
        }
        let le = global_id - self.expert_ids.start;
        let slot = match &self.local_to_host_slot {
            Some(map) => {
                let s = *map.get(le)?;
                if s < 0 {
                    return None;
                }
                s as usize
            }
            None => le,
        };
        (slot < self.host_num_experts).then_some(slot)
    }

    /// Releases the host backing buffer once all local experts are permanently resident in VRAM.
    pub fn release_host_storage(&mut self) {
        self.storage = std::sync::Arc::new(HostPackStorage::Heap(Vec::new()));
        self.host_num_experts = 0;
    }

    /// Read-only bytes, also suitable as a source for a synchronized H2D copy.
    pub fn expert_pack(&self, global_id: usize) -> Option<&[u8]> {
        let slot = self.host_slot(global_id)?;
        let offset = slot * self.layout.stride;
        let slice = self.storage.as_slice();
        if offset.saturating_add(self.layout.stride) > slice.len() {
            return None;
        }
        Some(&slice[offset..offset + self.layout.stride])
    }

    /// Evaluates a single locally owned expert on CPU and accumulates into `out_accum_f32`.
    #[cfg(test)]
    pub fn eval_expert_u4b8_cpu(
        &self,
        global_id: usize,
        x_f16: &[u16],
        topk_weight: f32,
        out_accum_f32: &mut [f32],
    ) -> bool {
        let Some(pack) = self.expert_pack(global_id) else {
            return false;
        };
        self.layout
            .eval_expert_u4b8_cpu(pack, x_f16, topk_weight, out_accum_f32);
        true
    }

    /// Evaluates a batch of cold `(token_idx, global_expert_id, topk_weight)` tasks in parallel
    /// across CPU threads and returns `FP16` per-token partial sums `[num_tokens, hidden]`.
    #[cfg(test)]
    pub fn eval_cold_tasks_cpu(
        &self,
        x_f16: &[u16],
        num_tokens: usize,
        tasks: &[(usize, usize, f32)],
    ) -> Vec<u16> {
        use crate::cuda::f32_to_f16;
        let h = self.layout.hidden;
        assert_eq!(x_f16.len(), num_tokens * h);
        if tasks.is_empty() || num_tokens == 0 {
            return vec![0u16; num_tokens * h];
        }

        let per_task_out: Vec<Vec<f32>> = if tasks.len() == 1 {
            let (tok, ge, weight) = tasks[0];
            let mut acc = vec![0.0f32; h];
            self.eval_expert_u4b8_cpu(ge, &x_f16[tok * h..(tok + 1) * h], weight, &mut acc);
            vec![acc]
        } else {
            let max_workers = std::thread::available_parallelism()
                .map_or(4, |n| n.get().min(16))
                .min(tasks.len());
            let chunk_len = tasks.len().div_ceil(max_workers);
            let mut out_vecs = vec![Vec::new(); tasks.len()];
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for (chunk_idx, task_chunk) in tasks.chunks(chunk_len).enumerate() {
                    handles.push((
                        chunk_idx,
                        s.spawn(move || {
                            let mut chunk_res = Vec::with_capacity(task_chunk.len());
                            for &(tok, ge, weight) in task_chunk {
                                let mut acc = vec![0.0f32; h];
                                self.eval_expert_u4b8_cpu(
                                    ge,
                                    &x_f16[tok * h..(tok + 1) * h],
                                    weight,
                                    &mut acc,
                                );
                                chunk_res.push(acc);
                            }
                            chunk_res
                        }),
                    ));
                }
                for (chunk_idx, handle) in handles {
                    let chunk_res = handle.join().expect("CPU cold expert worker panicked");
                    let base = chunk_idx * chunk_len;
                    for (i, acc) in chunk_res.into_iter().enumerate() {
                        out_vecs[base + i] = acc;
                    }
                }
            });
            out_vecs
        };

        let mut tok_accum = vec![0.0f32; num_tokens * h];
        for (&(tok, _, _), task_vec) in tasks.iter().zip(&per_task_out) {
            let dst = &mut tok_accum[tok * h..(tok + 1) * h];
            for (d, &v) in dst.iter_mut().zip(task_vec) {
                *d += v;
            }
        }
        tok_accum.into_iter().map(f32_to_f16).collect()
    }
}

/// Device-resident table of `capacity` expert slots in VRAM (`U4B8` N-major layout).
pub struct DeviceExpertSlotTable {
    pub device_id: i32,
    pub capacity: usize,
    pub layout: ExpertPackLayout,
    pub gate_up_packed: crate::cuda::DeviceBuffer,
    pub gate_up_scales: crate::cuda::DeviceBuffer,
    pub down_packed: crate::cuda::DeviceBuffer,
    pub down_scales: crate::cuda::DeviceBuffer,
}

impl DeviceExpertSlotTable {
    pub fn alloc(
        device_id: i32,
        capacity: usize,
        layout: ExpertPackLayout,
    ) -> crate::cuda::Result<Self> {
        use crate::cuda::{CudaError, DeviceBuffer};
        if capacity == 0 || capacity > 65535 {
            return Err(CudaError::new(-1, "invalid DeviceExpertSlotTable capacity"));
        }
        let gate_up_packed =
            DeviceBuffer::alloc(device_id, capacity * layout.gate_up_packed.len())?;
        let gate_up_scales =
            DeviceBuffer::alloc(device_id, capacity * layout.gate_up_scales.len())?;
        let down_packed = DeviceBuffer::alloc(device_id, capacity * layout.down_packed.len())?;
        let down_scales = DeviceBuffer::alloc(device_id, capacity * layout.down_scales.len())?;
        Ok(Self {
            device_id,
            capacity,
            layout,
            gate_up_packed,
            gate_up_scales,
            down_packed,
            down_scales,
        })
    }

    pub fn alloc_on_stream(
        device_id: i32,
        capacity: usize,
        layout: ExpertPackLayout,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<Self> {
        use crate::cuda::{CudaError, DeviceBuffer};
        if capacity == 0 || capacity > 65535 {
            return Err(CudaError::new(-1, "invalid DeviceExpertSlotTable capacity"));
        }
        let gate_up_packed = DeviceBuffer::alloc_on_stream(
            device_id,
            capacity * layout.gate_up_packed.len(),
            stream,
        )?;
        let gate_up_scales = DeviceBuffer::alloc_on_stream(
            device_id,
            capacity * layout.gate_up_scales.len(),
            stream,
        )?;
        let down_packed =
            DeviceBuffer::alloc_on_stream(device_id, capacity * layout.down_packed.len(), stream)?;
        let down_scales =
            DeviceBuffer::alloc_on_stream(device_id, capacity * layout.down_scales.len(), stream)?;
        Ok(Self {
            device_id,
            capacity,
            layout,
            gate_up_packed,
            gate_up_scales,
            down_packed,
            down_scales,
        })
    }

    /// Unpacks `num_staged` contiguous expert packs on `stream` into `dst_slots_dev`.
    pub fn unpack_staged(
        &self,
        stream: &crate::cuda::CudaStream,
        staged_packs_addr: u64,
        dst_slots_addr: u64,
        num_staged: usize,
    ) -> crate::cuda::Result<()> {
        if num_staged == 0 {
            return Ok(());
        }
        let ex = stream.exec(0, 0);
        crate::cuda::check_rc(
            // SAFETY: device pointers and capacities are owned and validated by `self` and caller.
            unsafe {
                warp34_kernels::ffi::warp34_moe_unpack_staged_experts(
                    &ex,
                    staged_packs_addr as *const core::ffi::c_void,
                    dst_slots_addr as *const i32,
                    self.gate_up_packed.addr() as *mut u32,
                    self.gate_up_scales.addr() as *mut core::ffi::c_void,
                    self.down_packed.addr() as *mut u32,
                    self.down_scales.addr() as *mut core::ffi::c_void,
                    num_staged as i32,
                    self.capacity as i32,
                    self.layout.stride,
                    self.layout.intermediate as i32,
                    self.layout.hidden as i32,
                    self.layout.group_size as i32,
                    self.layout.bits as i32,
                )
            },
            "warp34_moe_unpack_staged_experts",
        )
    }

    /// Pulls `num_staged` experts directly from zero-copy mapped host memory (`mapped_packs_addr`)
    /// at `src_local_experts_addr` into `dst_slots_addr` on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn pull_mapped(
        &self,
        stream: &crate::cuda::CudaStream,
        mapped_packs_addr: u64,
        local_to_host_slot_addr: u64,
        src_local_experts_addr: u64,
        dst_slots_addr: u64,
        num_staged: usize,
        local_num_experts: usize,
        host_num_experts: usize,
    ) -> crate::cuda::Result<()> {
        if num_staged == 0 {
            return Ok(());
        }
        let ex = stream.exec(0, 0);
        crate::cuda::check_rc(
            // SAFETY: device pointers and capacities are owned and validated by `self` and caller.
            unsafe {
                warp34_kernels::ffi::warp34_moe_pull_mapped_experts(
                    &ex,
                    mapped_packs_addr as *const core::ffi::c_void,
                    local_to_host_slot_addr as *const i32,
                    src_local_experts_addr as *const i32,
                    dst_slots_addr as *const i32,
                    self.gate_up_packed.addr() as *mut u32,
                    self.gate_up_scales.addr() as *mut core::ffi::c_void,
                    self.down_packed.addr() as *mut u32,
                    self.down_scales.addr() as *mut core::ffi::c_void,
                    num_staged as i32,
                    local_num_experts as i32,
                    host_num_experts as i32,
                    self.capacity as i32,
                    self.layout.stride,
                    self.layout.intermediate as i32,
                    self.layout.hidden as i32,
                    self.layout.group_size as i32,
                    self.layout.bits as i32,
                )
            },
            "warp34_moe_pull_mapped_experts",
        )
    }

    /// Launches `warp34_moe_w4a16_mlp_f16` against this slot table.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_w4a16(
        &self,
        ex: &warp34_kernels::ffi::Warp34Exec,
        x_addr: u64,
        remapped_topk_ids_addr: u64,
        topk_weights_addr: u64,
        shared_expert_out_addr: u64,
        shared_expert_gate_addr: u64,
        interm_buf_addr: u64,
        out_addr: u64,
        num_tokens: usize,
        top_k: usize,
    ) -> crate::cuda::Result<()> {
        type MoeMlpExFn = unsafe extern "C" fn(
            *const warp34_kernels::ffi::Warp34Exec,
            *const core::ffi::c_void,
            *const u32,
            *const core::ffi::c_void,
            *const u32,
            *const core::ffi::c_void,
            *const i32,
            *const f32,
            *const core::ffi::c_void,
            *const core::ffi::c_void,
            *mut core::ffi::c_void,
            *mut core::ffi::c_void,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
            i32,
        ) -> i32;
        let (mlp_fn, label): (MoeMlpExFn, &str) = if self.layout.bits == 2 {
            if self.layout.u2_code_offset_half {
                (
                    warp34_kernels::ffi::warp34_moe_w2a16_sym_mlp_ex_f16,
                    "warp34_moe_w2a16_sym_mlp_ex_f16 (tiered)",
                )
            } else {
                (
                    warp34_kernels::ffi::warp34_moe_w2a16_mlp_ex_f16,
                    "warp34_moe_w2a16_mlp_ex_f16 (tiered)",
                )
            }
        } else {
            (
                warp34_kernels::ffi::warp34_moe_w4a16_mlp_ex_f16,
                "warp34_moe_w4a16_mlp_ex_f16 (tiered)",
            )
        };
        crate::cuda::check_rc(
            // SAFETY: all device addresses are valid for `num_tokens` and `top_k`.
            unsafe {
                mlp_fn(
                    ex,
                    x_addr as *const core::ffi::c_void,
                    self.gate_up_packed.addr() as *const u32,
                    self.gate_up_scales.addr() as *const core::ffi::c_void,
                    self.down_packed.addr() as *const u32,
                    self.down_scales.addr() as *const core::ffi::c_void,
                    remapped_topk_ids_addr as *const i32,
                    topk_weights_addr as *const f32,
                    shared_expert_out_addr as *const core::ffi::c_void,
                    shared_expert_gate_addr as *const core::ffi::c_void,
                    interm_buf_addr as *mut core::ffi::c_void,
                    out_addr as *mut core::ffi::c_void,
                    num_tokens as i32,
                    top_k as i32,
                    self.capacity as i32,
                    self.layout.intermediate as i32,
                    self.layout.hidden as i32,
                    self.layout.group_size as i32,
                    self.layout.down_hadamard_block_size as i32,
                )
            },
            label,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_moe_w4a16_pulled_add(
        &self,
        ex: &warp34_kernels::ffi::Warp34Exec,
        x_addr: u64,
        pulled_topk_ids_addr: u64,
        topk_weights_addr: u64,
        active_count_addr: u64,
        interm_buf_addr: u64,
        out_addr: u64,
        num_tokens: usize,
        top_k: usize,
    ) -> crate::cuda::Result<()> {
        let (rc, label) = if self.layout.bits == 2 {
            type MoePulledAddFn = unsafe extern "C" fn(
                *const warp34_kernels::ffi::Warp34Exec,
                *const core::ffi::c_void,
                *const u32,
                *const core::ffi::c_void,
                *const u32,
                *const core::ffi::c_void,
                *const i32,
                *const f32,
                *const i32,
                *mut core::ffi::c_void,
                *mut core::ffi::c_void,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
            ) -> i32;
            let (pulled_fn, label): (MoePulledAddFn, &str) = if self.layout.u2_code_offset_half {
                (
                    warp34_kernels::ffi::warp34_moe_w2a16_sym_pulled_add_f16,
                    "warp34_moe_w2a16_sym_pulled_add_f16",
                )
            } else {
                (
                    warp34_kernels::ffi::warp34_moe_w2a16_pulled_add_f16,
                    "warp34_moe_w2a16_pulled_add_f16",
                )
            };
            (
                // SAFETY: all device addresses are valid for `num_tokens` and `top_k`.
                unsafe {
                    pulled_fn(
                        ex,
                        x_addr as *const core::ffi::c_void,
                        self.gate_up_packed.addr() as *const u32,
                        self.gate_up_scales.addr() as *const core::ffi::c_void,
                        self.down_packed.addr() as *const u32,
                        self.down_scales.addr() as *const core::ffi::c_void,
                        pulled_topk_ids_addr as *const i32,
                        topk_weights_addr as *const f32,
                        active_count_addr as *const i32,
                        interm_buf_addr as *mut core::ffi::c_void,
                        out_addr as *mut core::ffi::c_void,
                        num_tokens as i32,
                        top_k as i32,
                        self.capacity as i32,
                        self.layout.intermediate as i32,
                        self.layout.hidden as i32,
                        self.layout.group_size as i32,
                        self.layout.down_hadamard_block_size as i32,
                    )
                },
                label,
            )
        } else {
            (
                // SAFETY: all device addresses are valid for `num_tokens` and `top_k`.
                unsafe {
                    warp34_kernels::ffi::warp34_moe_w4a16_pulled_add_f16(
                        ex,
                        x_addr as *const core::ffi::c_void,
                        self.gate_up_packed.addr() as *const u32,
                        self.gate_up_scales.addr() as *const core::ffi::c_void,
                        self.down_packed.addr() as *const u32,
                        self.down_scales.addr() as *const core::ffi::c_void,
                        pulled_topk_ids_addr as *const i32,
                        topk_weights_addr as *const f32,
                        active_count_addr as *const i32,
                        interm_buf_addr as *mut core::ffi::c_void,
                        out_addr as *mut core::ffi::c_void,
                        num_tokens as i32,
                        top_k as i32,
                        self.capacity as i32,
                        self.layout.intermediate as i32,
                        self.layout.hidden as i32,
                        self.layout.group_size as i32,
                        self.layout.down_hadamard_block_size as i32,
                    )
                },
                "warp34_moe_w4a16_pulled_add_f16",
            )
        };
        crate::cuda::check_rc(rc, label)
    }
}

/// Per-layer VRAM hot expert cache (`K_hot` slots) with LRU eviction tracking and telemetry.
pub struct HotExpertCache {
    pub slots: DeviceExpertSlotTable,
    pub expert_ids: Range<usize>,
    pub expert_to_slot: Vec<i32>,
    pub prefill_expert_to_slot: Vec<i32>,
    /// Global expert ID resident in each VRAM slot (`-1` if empty).
    pub slot_to_expert: Vec<i32>,
    pub slot_last_used: Vec<u64>,
    pub expert_freq: Vec<u8>,
    pub d_expert_to_slot: crate::cuda::DeviceBuffer,
    pub d_prefill_expert_to_slot: crate::cuda::DeviceBuffer,
    pub d_slot_to_expert: crate::cuda::DeviceBuffer,
    pub d_slot_last_used: crate::cuda::DeviceBuffer,
    pub d_step_counter: crate::cuda::DeviceBuffer,
    pub d_expert_freq: crate::cuda::DeviceBuffer,
    /// Optional device indirection table `d_local_to_host_slot[le]` mapping local expert index to
    /// compact cold-only `HostExpertStore` slot (`-1` for permanently VRAM-resident static experts).
    pub d_local_to_host_slot: Option<crate::cuda::DeviceBuffer>,
    pub(crate) bridge_runtime: Option<std::sync::Arc<crate::moe_cpu_bridge::Runtime>>,
    pub(crate) bridge_mailbox: Option<std::sync::Arc<crate::moe_cpu_bridge::Mailbox>>,
    pub ep_size: usize,
    pub k_static: usize,
    /// Number of permanently VRAM-resident static slots (`0..k_static_pinned`) excluded from
    /// `HostExpertStore` that must never be evicted.
    pub k_static_pinned: usize,
    pub initial_slot_to_expert: Vec<i32>,
    pub adapted_slots_dirty: bool,
    pub device_lru_dirty: bool,
    pub step_clock: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub dma_experts_loaded: u64,
    pub cpu_cold_evals: u64,
}

impl HotExpertCache {
    pub fn new(
        device_id: i32,
        k_hot: usize,
        expert_ids: Range<usize>,
        layout: ExpertPackLayout,
    ) -> crate::cuda::Result<Self> {
        let local_count = expert_ids.len();
        if k_hot == 0 || k_hot > local_count {
            return Err(crate::cuda::CudaError::new(
                -1,
                "invalid HotExpertCache k_hot",
            ));
        }
        let slots = DeviceExpertSlotTable::alloc(device_id, k_hot, layout)?;
        let d_expert_to_slot =
            crate::cuda::DeviceBuffer::alloc(device_id, local_count * core::mem::size_of::<i32>())?;
        let d_prefill_expert_to_slot =
            crate::cuda::DeviceBuffer::alloc(device_id, local_count * core::mem::size_of::<i32>())?;
        let d_slot_to_expert =
            crate::cuda::DeviceBuffer::alloc(device_id, k_hot * core::mem::size_of::<i32>())?;
        let d_slot_last_used =
            crate::cuda::DeviceBuffer::alloc(device_id, k_hot * core::mem::size_of::<u64>())?;
        let d_step_counter =
            crate::cuda::DeviceBuffer::alloc(device_id, core::mem::size_of::<u64>())?;
        let d_expert_freq = crate::cuda::DeviceBuffer::alloc(device_id, local_count.max(1))?;
        Ok(Self {
            slots,
            expert_ids,
            expert_to_slot: vec![-1; local_count],
            prefill_expert_to_slot: vec![-1; local_count],
            slot_to_expert: vec![-1; k_hot],
            slot_last_used: vec![0; k_hot],
            expert_freq: vec![0; local_count],
            d_expert_to_slot,
            d_prefill_expert_to_slot,
            d_slot_to_expert,
            d_slot_last_used,
            d_step_counter,
            d_expert_freq,
            d_local_to_host_slot: None,
            bridge_runtime: None,
            bridge_mailbox: None,
            ep_size: 1,
            k_static: k_hot,
            k_static_pinned: 0,
            initial_slot_to_expert: Vec::new(),
            adapted_slots_dirty: false,
            device_lru_dirty: false,
            step_clock: 1,
            hits: 0,
            misses: 0,
            evictions: 0,
            dma_experts_loaded: 0,
            cpu_cold_evals: 0,
        })
    }

    pub fn new_on_stream(
        device_id: i32,
        k_hot: usize,
        expert_ids: Range<usize>,
        layout: ExpertPackLayout,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<Self> {
        let local_count = expert_ids.len();
        if k_hot == 0 || k_hot > local_count {
            return Err(crate::cuda::CudaError::new(
                -1,
                "invalid HotExpertCache k_hot",
            ));
        }
        let slots = DeviceExpertSlotTable::alloc_on_stream(device_id, k_hot, layout, stream)?;
        let d_expert_to_slot = crate::cuda::DeviceBuffer::alloc_on_stream(
            device_id,
            local_count * core::mem::size_of::<i32>(),
            stream,
        )?;
        let d_prefill_expert_to_slot = crate::cuda::DeviceBuffer::alloc_on_stream(
            device_id,
            local_count * core::mem::size_of::<i32>(),
            stream,
        )?;
        let d_slot_to_expert = crate::cuda::DeviceBuffer::alloc_on_stream(
            device_id,
            k_hot * core::mem::size_of::<i32>(),
            stream,
        )?;
        let d_slot_last_used = crate::cuda::DeviceBuffer::alloc_on_stream(
            device_id,
            k_hot * core::mem::size_of::<u64>(),
            stream,
        )?;
        let d_step_counter = crate::cuda::DeviceBuffer::alloc_on_stream(
            device_id,
            core::mem::size_of::<u64>(),
            stream,
        )?;
        let d_expert_freq =
            crate::cuda::DeviceBuffer::alloc_on_stream(device_id, local_count.max(1), stream)?;
        Ok(Self {
            slots,
            expert_ids,
            expert_to_slot: vec![-1; local_count],
            prefill_expert_to_slot: vec![-1; local_count],
            slot_to_expert: vec![-1; k_hot],
            slot_last_used: vec![0; k_hot],
            expert_freq: vec![0; local_count],
            d_expert_to_slot,
            d_prefill_expert_to_slot,
            d_slot_to_expert,
            d_slot_last_used,
            d_step_counter,
            d_expert_freq,
            d_local_to_host_slot: None,
            bridge_runtime: None,
            bridge_mailbox: None,
            ep_size: 1,
            k_static: k_hot,
            k_static_pinned: 0,
            initial_slot_to_expert: Vec::new(),
            adapted_slots_dirty: false,
            device_lru_dirty: false,
            step_clock: 1,
            hits: 0,
            misses: 0,
            evictions: 0,
            dma_experts_loaded: 0,
            cpu_cold_evals: 0,
        })
    }

    /// Whether this cache has a registered decode/verify CPU mailbox (`TP=1` hybrid bridge).
    #[inline]
    pub fn has_cpu_bridge(&self) -> bool {
        self.bridge_mailbox.is_some()
    }

    /// Returns the device pointer to `d_local_to_host_slot[le]`, or null for identity indexing.
    #[inline]
    pub fn local_to_host_slot_dev_ptr(&self) -> *const i32 {
        self.d_local_to_host_slot
            .as_ref()
            .map_or(core::ptr::null(), |b| b.addr() as *const i32)
    }

    pub(super) fn sync_local_to_host_slot_async(
        &mut self,
        store: &HostExpertStore,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<()> {
        if let Some(map) = store.local_to_host_slot() {
            let bytes = core::mem::size_of_val(map);
            let buf = crate::cuda::DeviceBuffer::alloc_on_stream(
                self.slots.device_id,
                bytes.max(4),
                stream,
            )?;
            if !map.is_empty() {
                buf.copy_from_host(map, stream)?;
            }
            self.d_local_to_host_slot = Some(buf);
        } else {
            self.d_local_to_host_slot = None;
        }
        Ok(())
    }

    /// Uploads the current host LRU metadata (`expert_to_slot`, `prefill_expert_to_slot`,
    /// `slot_to_expert`, `slot_last_used`, and `step_clock`) to device buffers on `stream`.
    pub fn upload_lru_metadata(
        &mut self,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<()> {
        self.d_expert_to_slot
            .copy_from_host(&self.expert_to_slot, stream)?;
        self.sync_prefill_expert_to_slot(stream)?;
        self.d_slot_to_expert
            .copy_from_host(&self.slot_to_expert, stream)?;
        self.d_slot_last_used
            .copy_from_host(&self.slot_last_used, stream)?;
        if !self.expert_freq.is_empty() {
            self.d_expert_freq
                .copy_from_host(&self.expert_freq, stream)?;
        }
        self.d_step_counter
            .copy_from_host(std::slice::from_ref(&self.step_clock), stream)
    }

    /// Populates the `K_hot` VRAM slots with `initial_experts` (or the first `K_hot` local experts).
    pub fn populate_initial(
        &mut self,
        store: &HostExpertStore,
        initial_experts: Option<&[usize]>,
        ws: &mut TieredMoeWorkspace,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<()> {
        self.populate_initial_async(store, initial_experts, ws, stream)?;
        stream.synchronize()
    }

    /// Enqueues population of the `K_hot` VRAM slots on `stream` without a trailing `stream.synchronize()`.
    pub(super) fn populate_initial_async(
        &mut self,
        store: &HostExpertStore,
        initial_experts: Option<&[usize]>,
        ws: &mut TieredMoeWorkspace,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<()> {
        let k_hot = self.slots.capacity;
        let chosen: Vec<usize> = match initial_experts {
            Some(ids) => {
                if ids.len() != k_hot || ids.iter().any(|id| !self.expert_ids.contains(id)) {
                    return Err(crate::cuda::CudaError::new(
                        -1,
                        "invalid initial_experts for HotExpertCache",
                    ));
                }
                ids.to_vec()
            }
            None => self.expert_ids.clone().take(k_hot).collect(),
        };
        self.initial_slot_to_expert = chosen.iter().map(|&ge| ge as i32).collect();
        self.adapted_slots_dirty = false;
        self.expert_to_slot.fill(-1);
        self.expert_freq.fill(0);
        for (slot, &ge) in chosen.iter().enumerate() {
            let le = ge - self.expert_ids.start;
            self.expert_to_slot[le] = slot as i32;
            self.slot_to_expert[slot] = ge as i32;
            self.expert_freq[le] = if slot == 0 {
                16
            } else if slot < 24 {
                8
            } else if slot < 56 {
                5
            } else if slot < 88 {
                3
            } else {
                1
            };
            // Preserve ranking order (`k_hot - slot`) while keeping `step_clock` >= 40 steps
            // ahead of slots `24..k_hot` so unused non-core static slots can be smoothly
            // replaced by active conversation experts without waiting 32 decode rounds.
            self.slot_last_used[slot] = (k_hot - slot) as u64;
        }
        self.step_clock = (k_hot as u64) + 40;

        // Upload in chunks of `ws.stage_capacity`.
        let chunk_cap = ws.stage_capacity;
        for chunk_start in (0..k_hot).step_by(chunk_cap) {
            let chunk_end = (chunk_start + chunk_cap).min(k_hot);
            ws.stage_experts_to_slots(
                0,
                store,
                &chosen[chunk_start..chunk_end],
                &(chunk_start as i32..chunk_end as i32).collect::<Vec<_>>(),
                &self.slots,
                stream,
            )?;
        }
        self.sync_local_to_host_slot_async(store, stream)?;
        self.upload_lru_metadata(stream)?;
        self.device_lru_dirty = false;
        Ok(())
    }

    /// Initializes LRU metadata for `chosen[0..k_hot]` when `chosen[0..static_count]` were
    /// already streamed directly into VRAM slots `0..static_count` (and excluded from `store`),
    /// uploading only the dynamic tail `chosen[static_count..k_hot]` from `store`.
    pub(super) fn populate_initial_with_preloaded_static_async(
        &mut self,
        store: &HostExpertStore,
        chosen: &[usize],
        static_count: usize,
        ws: &TieredMoeWorkspace,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<()> {
        let k_hot = self.slots.capacity;
        if chosen.len() != k_hot
            || static_count > k_hot
            || chosen.iter().any(|id| !self.expert_ids.contains(id))
        {
            return Err(crate::cuda::CudaError::new(
                -1,
                "invalid chosen/static_count for HotExpertCache",
            ));
        }
        self.initial_slot_to_expert = chosen.iter().map(|&ge| ge as i32).collect();
        self.adapted_slots_dirty = false;
        self.k_static = static_count;
        self.k_static_pinned = static_count;
        self.expert_to_slot.fill(-1);
        self.expert_freq.fill(0);
        for (slot, &ge) in chosen.iter().enumerate() {
            let le = ge - self.expert_ids.start;
            self.expert_to_slot[le] = slot as i32;
            self.slot_to_expert[slot] = ge as i32;
            self.expert_freq[le] = if slot == 0 {
                16
            } else if slot < 24 {
                8
            } else if slot < 56 {
                5
            } else if slot < 88 {
                3
            } else {
                1
            };
            self.slot_last_used[slot] = (k_hot - slot) as u64;
        }
        self.step_clock = (k_hot as u64) + 40;

        let chunk_cap = ws.stage_capacity;
        for chunk_start in (static_count..k_hot).step_by(chunk_cap) {
            let chunk_end = (chunk_start + chunk_cap).min(k_hot);
            ws.stage_experts_to_slots(
                0,
                store,
                &chosen[chunk_start..chunk_end],
                &(chunk_start as i32..chunk_end as i32).collect::<Vec<_>>(),
                &self.slots,
                stream,
            )?;
        }
        self.sync_local_to_host_slot_async(store, stream)?;
        self.upload_lru_metadata(stream)?;
        self.device_lru_dirty = false;
        Ok(())
    }

    #[inline]
    pub fn prefill_hot_limit(&self) -> usize {
        compute_prefill_hot_limit(
            self.slots.capacity,
            self.expert_ids.len(),
            self.has_cpu_bridge(),
            self.k_static,
            self.k_static_pinned,
        )
    }

    pub fn sync_prefill_expert_to_slot(
        &mut self,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<()> {
        let prefill_cap = self.prefill_hot_limit();
        for (dst, &s) in self
            .prefill_expert_to_slot
            .iter_mut()
            .zip(&self.expert_to_slot)
        {
            *dst = if s >= 0 && (s as usize) < prefill_cap {
                s
            } else {
                -1
            };
        }
        self.d_prefill_expert_to_slot
            .copy_from_host(&self.prefill_expert_to_slot, stream)
    }

    #[inline]
    pub fn cpu_bridge_supported() -> bool {
        crate::moe_cpu_bridge::supported()
    }

    /// Whether `RankTieredMoe::load_for_rank` should enable the hybrid CPU+GPU MoE bridge
    /// by default (`avx2 + fma + f16c` or `avx512` on `x86_64`).
    #[inline]
    pub fn auto_cpu_bridge_preferred() -> bool {
        Self::cpu_bridge_supported()
    }

    /// Registers this layer with the owned Rust SIMD CPU+GPU hybrid cold-expert bridge and reserves the top `k_hot - k_static`
    /// slots (`k_static..k_hot`) as transient GPU PCIe staging slots while keeping
    /// slots `0..k_static` permanently resident in VRAM.
    pub fn register_cpu_bridge(
        &mut self,
        store: &HostExpertStore,
        k_static: usize,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<()> {
        self.register_cpu_bridge_async(store, k_static, stream)?;
        stream.synchronize()
    }

    pub(super) fn register_cpu_bridge_async(
        &mut self,
        store: &HostExpertStore,
        k_static: usize,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<()> {
        let k_hot = self.slots.capacity;
        let k_static = k_static.clamp(1, k_hot);
        if !Self::cpu_bridge_supported() {
            return Ok(());
        }
        if !store.layout.supports_cpu_bridge() {
            return Err(crate::cuda::CudaError::new(
                -1,
                "CPU MoE bridge requires hidden <= 4096 and % 128 == 0, intermediate <= 2048 and % 128 == 0, group size 64 or 128, and down Hadamard 0 or 64",
            ));
        }
        if self.bridge_runtime.is_none() {
            self.bridge_runtime = Some(crate::moe_cpu_bridge::Runtime::new(stream)?);
        }
        let runtime = self.bridge_runtime.as_ref().unwrap();
        self.bridge_mailbox = Some(runtime.register(store)?);
        self.k_static = k_static;
        self.sync_prefill_expert_to_slot(stream)
    }

    /// Pulls updated LRU metadata from device before host-side `execute_layer` runs.
    pub fn sync_from_device_if_dirty(
        &mut self,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<()> {
        if !self.device_lru_dirty {
            return Ok(());
        }
        let mut step_arr = [0u64; 1];
        self.d_expert_to_slot
            .copy_to_host(&mut self.expert_to_slot, stream)?;
        self.d_slot_to_expert
            .copy_to_host(&mut self.slot_to_expert, stream)?;
        self.d_slot_last_used
            .copy_to_host(&mut self.slot_last_used, stream)?;
        if !self.expert_freq.is_empty() {
            self.d_expert_freq
                .copy_to_host(&mut self.expert_freq, stream)?;
        }
        self.d_step_counter.copy_to_host(&mut step_arr, stream)?;
        stream.synchronize()?;
        self.step_clock = step_arr[0].saturating_add(1).max(1);
        let check_limit = if self.has_cpu_bridge() {
            if self.k_static <= 1 {
                self.k_static_pinned
            } else {
                self.k_static.max(self.k_static_pinned)
            }
        } else {
            self.prefill_hot_limit()
        }
        .min(self.initial_slot_to_expert.len());
        if (0..check_limit).any(|s| self.slot_to_expert[s] != self.initial_slot_to_expert[s]) {
            self.adapted_slots_dirty = true;
        }
        self.sync_prefill_expert_to_slot(stream)?;
        self.device_lru_dirty = false;
        Ok(())
    }

    /// Restores any static hot slots (`0..prefill_hot_limit()`) that were temporarily adapted for a
    /// long prompt (`num_tokens >= 1024`) or mutated by device-side LRU eviction back to
    /// `initial_slot_to_expert` when a subsequent normal/short prompt (`num_tokens < 1024`) arrives.
    pub fn restore_initial_if_adapted(
        &mut self,
        store: &HostExpertStore,
        ws: &mut TieredMoeWorkspace,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<()> {
        if !self.adapted_slots_dirty {
            return Ok(());
        }
        let restore_limit = if self.k_static > 0 {
            self.k_static.min(self.initial_slot_to_expert.len())
        } else {
            self.slots.capacity.min(self.initial_slot_to_expert.len())
        };
        let local_start = self.expert_ids.start;
        let mut restore_ges = Vec::new();
        let mut restore_slots = Vec::new();
        for slot in self.k_static_pinned..restore_limit {
            let init_ge_i32 = self.initial_slot_to_expert[slot];
            if self.slot_to_expert[slot] != init_ge_i32
                && store.expert_pack(init_ge_i32 as usize).is_some()
            {
                let old_ge_i32 = self.slot_to_expert[slot];
                if old_ge_i32 >= 0 {
                    let old_ge = old_ge_i32 as usize;
                    if self.expert_ids.contains(&old_ge) {
                        let old_le = old_ge - local_start;
                        if self.expert_to_slot[old_le] == slot as i32 {
                            self.expert_to_slot[old_le] = -1;
                        }
                    }
                }
                restore_ges.push(init_ge_i32 as usize);
                restore_slots.push(slot as i32);
            }
        }
        if !restore_ges.is_empty() {
            let k_hot = self.slots.capacity;
            for (&init_ge, &slot_i32) in restore_ges.iter().zip(&restore_slots) {
                let slot = slot_i32 as usize;
                let prev_slot = self.expert_to_slot[init_ge - local_start];
                if prev_slot >= 0 && (prev_slot as usize) != slot {
                    let ps = prev_slot as usize;
                    self.slot_to_expert[ps] = -1;
                    self.slot_last_used[ps] = 0;
                }
                self.expert_to_slot[init_ge - local_start] = slot_i32;
                self.slot_to_expert[slot] = init_ge as i32;
            }
            for slot in 0..k_hot {
                if self.slot_to_expert[slot] >= 0 {
                    self.slot_last_used[slot] = self.step_clock + (k_hot - slot) as u64;
                } else {
                    self.slot_last_used[slot] = 0;
                }
            }
            self.step_clock += (k_hot as u64) + 1;
            self.dma_experts_loaded += restore_ges.len() as u64;
            for (g_chunk, s_chunk) in restore_ges
                .chunks(ws.stage_capacity)
                .zip(restore_slots.chunks(ws.stage_capacity))
            {
                ws.stage_experts_to_slots(0, store, g_chunk, s_chunk, &self.slots, stream)?;
            }
            ws.compute_done_events[0].record(stream)?;
            self.upload_lru_metadata(stream)?;
            stream.synchronize()?;
        }
        self.adapted_slots_dirty = false;
        Ok(())
    }

    #[inline]
    pub fn slot_of(&self, global_id: usize) -> Option<i32> {
        if !self.expert_ids.contains(&global_id) {
            return None;
        }
        let slot = self.expert_to_slot[global_id - self.expert_ids.start];
        (slot >= 0).then_some(slot)
    }
}

/// Reusable double-buffered staging & scratch workspace for `TieredMoeEngine`.
pub struct TieredMoeWorkspace {
    pub device_id: i32,
    pub layout: ExpertPackLayout,
    pub stage_capacity: usize,
    pub max_tokens: usize,
    pub top_k: usize,
    pub h_stage_packs: Option<[MappedHostBuffer; 2]>,
    pub d_stage_packs: [crate::cuda::DeviceBuffer; 2],
    pub d_stage_src_local_experts: [crate::cuda::DeviceBuffer; 2],
    pub d_stage_slots: [crate::cuda::DeviceBuffer; 2],
    pub stage_table: DeviceExpertSlotTable,
    pub h2d_stream: crate::cuda::CudaStream,
    pub h2d_done_events: [crate::cuda::CudaEvent; 2],
    pub compute_done_events: [crate::cuda::CudaEvent; 2],
    pub hybrid_plan_event: crate::cuda::CudaEvent,
    pub hybrid_pull_done_event: crate::cuda::CudaEvent,
    pub d_remapped_topk_ids: [crate::cuda::DeviceBuffer; 2],
    pub d_interm_buf: crate::cuda::DeviceBuffer,
    pub d_chunk_out: crate::cuda::DeviceBuffer,
    pub d_scratch: crate::cuda::DeviceBuffer,
    /// Optional larger caller-owned scratch tail `(addr, len_bytes)` borrowed for the duration of
    /// a single `execute_layer_auto` call so large prefill chunks avoid `sparse_chunks` splitting.
    pub external_scratch: (u64, usize),
    pub d_miss_local_experts: crate::cuda::DeviceBuffer,
    pub d_miss_victim_slots: crate::cuda::DeviceBuffer,
    pub d_chunk_slot_tables: crate::cuda::DeviceBuffer,
    pub d_num_misses: crate::cuda::DeviceBuffer,
    pub h_prefill_x: MappedHostBuffer,
    pub h_prefill_out: MappedHostBuffer,
    pub h_routing_pinned: MappedHostBuffer,
    pub h_lru_sync_pinned: MappedHostBuffer,
    pub h_chunk_slot_pinned: MappedHostBuffer,
    pub h_topk_ids_scratch: Vec<i32>,
    pub h_topk_weights_scratch: Vec<f32>,
    pub cpu_tasks_scratch: Vec<(usize, usize, f32)>,
    pub d2h_done_event: crate::cuda::CudaEvent,
    pub pinned_h2d_done_event: crate::cuda::CudaEvent,
}

impl TieredMoeWorkspace {
    pub fn new(
        device_id: i32,
        layout: ExpertPackLayout,
        stage_capacity: usize,
        max_tokens: usize,
        top_k: usize,
    ) -> crate::cuda::Result<Self> {
        Self::new_with_host_staging(device_id, layout, stage_capacity, max_tokens, top_k, true)
    }

    pub fn new_with_host_staging(
        device_id: i32,
        layout: ExpertPackLayout,
        stage_capacity: usize,
        max_tokens: usize,
        top_k: usize,
        alloc_host_stage_packs: bool,
    ) -> crate::cuda::Result<Self> {
        use crate::cuda::{CudaEvent, CudaStream, DeviceBuffer};
        let stage_cap = stage_capacity.max(1);
        let stage_bytes = stage_cap * layout.stride;
        let pairs = (max_tokens * top_k).max(1);
        let h2d_stream = CudaStream::new(device_id)?;
        let h_stage_packs = if alloc_host_stage_packs {
            Some([
                MappedHostBuffer::alloc(stage_bytes)?,
                MappedHostBuffer::alloc(stage_bytes)?,
            ])
        } else {
            None
        };
        let d_stage_packs = [
            DeviceBuffer::alloc_on_stream(device_id, stage_bytes, &h2d_stream)?,
            DeviceBuffer::alloc_on_stream(device_id, stage_bytes, &h2d_stream)?,
        ];
        let d_stage_src_local_experts = [
            DeviceBuffer::alloc_on_stream(
                device_id,
                stage_cap * core::mem::size_of::<i32>(),
                &h2d_stream,
            )?,
            DeviceBuffer::alloc_on_stream(
                device_id,
                stage_cap * core::mem::size_of::<i32>(),
                &h2d_stream,
            )?,
        ];
        let d_stage_slots = [
            DeviceBuffer::alloc_on_stream(
                device_id,
                stage_cap * core::mem::size_of::<i32>(),
                &h2d_stream,
            )?,
            DeviceBuffer::alloc_on_stream(
                device_id,
                stage_cap * core::mem::size_of::<i32>(),
                &h2d_stream,
            )?,
        ];
        let stage_table = DeviceExpertSlotTable::alloc_on_stream(
            device_id,
            stage_cap,
            layout.clone(),
            &h2d_stream,
        )?;
        let identity_slots: Vec<i32> = (0..stage_cap as i32).collect();
        d_stage_slots[0].copy_from_host(&identity_slots, &h2d_stream)?;
        d_stage_slots[1].copy_from_host(&identity_slots, &h2d_stream)?;
        let h2d_done_events = [
            CudaEvent::new(device_id, false)?,
            CudaEvent::new(device_id, false)?,
        ];
        let compute_done_events = [
            CudaEvent::new(device_id, false)?,
            CudaEvent::new(device_id, false)?,
        ];
        let hybrid_plan_event = CudaEvent::new(device_id, false)?;
        let hybrid_pull_done_event = CudaEvent::new(device_id, false)?;
        // Record initial compute_done_events so the first wait_event is immediately satisfied.
        compute_done_events[0].record(&h2d_stream)?;
        compute_done_events[1].record(&h2d_stream)?;

        let d_remapped_topk_ids = [
            DeviceBuffer::alloc_on_stream(
                device_id,
                pairs * core::mem::size_of::<i32>(),
                &h2d_stream,
            )?,
            DeviceBuffer::alloc_on_stream(
                device_id,
                pairs * core::mem::size_of::<i32>(),
                &h2d_stream,
            )?,
        ];
        let d_interm_buf = DeviceBuffer::alloc_on_stream(
            device_id,
            pairs * layout.intermediate * core::mem::size_of::<u16>(),
            &h2d_stream,
        )?;
        let d_chunk_out = DeviceBuffer::alloc_on_stream(
            device_id,
            max_tokens.max(1) * layout.hidden * core::mem::size_of::<u16>(),
            &h2d_stream,
        )?;
        // Scratch for grouped-MMA token-expert sorting inside `warp34_moe_w4a16_mlp_f16`.
        let d_scratch = DeviceBuffer::alloc_on_stream(device_id, 16 * 1024 * 1024, &h2d_stream)?;
        let max_misses = 512usize;
        let d_miss_local_experts = DeviceBuffer::alloc_on_stream(
            device_id,
            max_misses * core::mem::size_of::<i32>(),
            &h2d_stream,
        )?;
        let d_miss_victim_slots = DeviceBuffer::alloc_on_stream(
            device_id,
            max_misses * core::mem::size_of::<i32>(),
            &h2d_stream,
        )?;
        let d_chunk_slot_tables = DeviceBuffer::alloc_on_stream(
            device_id,
            512 * 512 * core::mem::size_of::<i32>(),
            &h2d_stream,
        )?;
        let d_num_misses =
            DeviceBuffer::alloc_on_stream(device_id, 2 * core::mem::size_of::<i32>(), &h2d_stream)?;
        let prefill_buf_bytes = max_tokens.max(1) * layout.hidden * core::mem::size_of::<u16>();
        let h_prefill_x = MappedHostBuffer::alloc(prefill_buf_bytes)?;
        let h_prefill_out = MappedHostBuffer::alloc(prefill_buf_bytes)?;
        let h_routing_pinned = MappedHostBuffer::alloc(pairs * 8)?;
        let h_lru_sync_pinned = MappedHostBuffer::alloc(64 * 8208)?;
        let h_chunk_slot_pinned =
            MappedHostBuffer::alloc((1024 + 512 * 512) * core::mem::size_of::<i32>())?;
        let d2h_done_event = CudaEvent::new(device_id, false)?;
        let pinned_h2d_done_event = CudaEvent::new(device_id, false)?;
        pinned_h2d_done_event.record(&h2d_stream)?;
        h2d_stream.synchronize()?;

        Ok(Self {
            device_id,
            layout,
            stage_capacity: stage_cap,
            max_tokens,
            top_k,
            h_stage_packs,
            d_stage_packs,
            d_stage_src_local_experts,
            d_stage_slots,
            stage_table,
            h2d_stream,
            h2d_done_events,
            compute_done_events,
            hybrid_plan_event,
            hybrid_pull_done_event,
            d_remapped_topk_ids,
            d_interm_buf,
            d_chunk_out,
            d_scratch,
            external_scratch: (0, 0),
            d_miss_local_experts,
            d_miss_victim_slots,
            d_chunk_slot_tables,
            d_num_misses,
            h_prefill_x,
            h_prefill_out,
            h_routing_pinned,
            h_lru_sync_pinned,
            h_chunk_slot_pinned,
            h_topk_ids_scratch: Vec::new(),
            h_topk_weights_scratch: Vec::new(),
            cpu_tasks_scratch: Vec::new(),
            d2h_done_event,
            pinned_h2d_done_event,
        })
    }

    /// Lazily allocates `h_stage_packs` when a workspace initialized without host staging
    /// later requires pageable-to-pinned H2D staging (e.g., partial-residency MTP fallback).
    pub fn ensure_host_stage_packs(&mut self) -> crate::cuda::Result<()> {
        if self.h_stage_packs.is_none() {
            let stage_bytes = self.stage_capacity * self.layout.stride;
            self.h_stage_packs = Some([
                MappedHostBuffer::alloc(stage_bytes)?,
                MappedHostBuffer::alloc(stage_bytes)?,
            ]);
        }
        Ok(())
    }

    /// Copies `global_expert_ids` into pinned `h_stage_packs[buf_idx]`, DMAs them to
    /// `d_stage_packs[buf_idx]`, and scatters them into `dst_table` at `dst_slots`.
    pub fn stage_experts_to_slots(
        &self,
        buf_idx: usize,
        store: &HostExpertStore,
        global_expert_ids: &[usize],
        dst_slots: &[i32],
        dst_table: &DeviceExpertSlotTable,
        stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<()> {
        let n = global_expert_ids.len();
        if n == 0 {
            return Ok(());
        }
        assert_eq!(n, dst_slots.len());
        assert!(n <= self.stage_capacity);
        let stride = store.layout().stride;
        assert!(stride <= self.layout.stride);
        if store.mapped_dev_ptr() != 0 {
            let host_slots: Vec<i32> = global_expert_ids
                .iter()
                .map(|&ge| {
                    store.host_slot(ge).map(|s| s as i32).ok_or_else(|| {
                        crate::cuda::CudaError::with_detail(
                            -1,
                            "stage_experts_to_slots",
                            format!("expert {ge} not present in HostExpertStore"),
                        )
                    })
                })
                .collect::<crate::cuda::Result<Vec<_>>>()?;
            let host_count = store.host_num_experts();
            self.d_stage_src_local_experts[buf_idx].copy_from_host(&host_slots, stream)?;
            self.d_miss_victim_slots.copy_from_host(dst_slots, stream)?;
            dst_table.pull_mapped(
                stream,
                store.mapped_dev_ptr(),
                0,
                self.d_stage_src_local_experts[buf_idx].addr(),
                self.d_miss_victim_slots.addr(),
                n,
                host_count,
                host_count,
            )?;
            return self.compute_done_events[buf_idx].record(stream);
        }
        let total_bytes = n * stride;
        if let Some(ref h_stage) = self.h_stage_packs {
            self.compute_done_events[buf_idx].synchronize()?;
            // SAFETY: caller ensures previous DMA from `h_stage[buf_idx]` has completed.
            let pinned_dst = unsafe {
                std::slice::from_raw_parts_mut(h_stage[buf_idx].host_ptr.cast::<u8>(), total_bytes)
            };
            for (i, &ge) in global_expert_ids.iter().enumerate() {
                let src = store.expert_pack(ge).ok_or_else(|| {
                    crate::cuda::CudaError::with_detail(
                        -1,
                        "stage_experts_to_slots",
                        format!("expert {ge} not present in HostExpertStore"),
                    )
                })?;
                pinned_dst[i * stride..(i + 1) * stride].copy_from_slice(src);
            }
            self.d_stage_packs[buf_idx].copy_from_host(pinned_dst, stream)?;
            self.d_miss_victim_slots.copy_from_host(dst_slots, stream)?;
            dst_table.unpack_staged(
                stream,
                self.d_stage_packs[buf_idx].addr(),
                self.d_miss_victim_slots.addr(),
                n,
            )?;
            self.compute_done_events[buf_idx].record(stream)
        } else {
            let mut tmp = vec![0u8; total_bytes];
            for (i, &ge) in global_expert_ids.iter().enumerate() {
                let src = store.expert_pack(ge).ok_or_else(|| {
                    crate::cuda::CudaError::with_detail(
                        -1,
                        "stage_experts_to_slots",
                        format!("expert {ge} not present in HostExpertStore"),
                    )
                })?;
                tmp[i * stride..(i + 1) * stride].copy_from_slice(src);
            }
            self.d_stage_packs[buf_idx].copy_from_host(&tmp, stream)?;
            self.d_miss_victim_slots.copy_from_host(dst_slots, stream)?;
            dst_table.unpack_staged(
                stream,
                self.d_stage_packs[buf_idx].addr(),
                self.d_miss_victim_slots.addr(),
                n,
            )?;
            // Must synchronize before pageable `tmp` is dropped.
            stream.synchronize()?;
            self.compute_done_events[buf_idx].record(stream)
        }
    }

    /// Enqueues asynchronous H2D DMA of `global_expert_ids` into `d_stage_packs[buf_idx]`
    /// and `d_stage_slots[buf_idx]` on `h2d_stream` using the hardware PCIe Copy Engine
    /// (without touching `dst_table` or GPU SMs, so it overlaps 100% with `compute_stream`).
    pub fn stage_experts_h2d_dma(
        &self,
        buf_idx: usize,
        store: &HostExpertStore,
        global_expert_ids: &[usize],
        dst_slots: &[i32],
        h2d_stream: &crate::cuda::CudaStream,
    ) -> crate::cuda::Result<()> {
        let n = global_expert_ids.len();
        if n == 0 {
            return Ok(());
        }
        assert_eq!(n, dst_slots.len());
        assert!(n <= self.stage_capacity);
        let stride = store.layout().stride;
        assert!(stride <= self.layout.stride);
        if store.mapped_dev_ptr() != 0 {
            debug_assert!(
                dst_slots.iter().copied().eq(0..n as i32),
                "mapped stage_experts_h2d_dma requires contiguous identity dst_slots 0..n"
            );
            let mut i = 0;
            while i < n {
                let ge = global_expert_ids[i];
                let base_host_slot = store.host_slot(ge).ok_or_else(|| {
                    crate::cuda::CudaError::with_detail(
                        -1,
                        "stage_experts_h2d_dma",
                        format!("expert {ge} not present in HostExpertStore"),
                    )
                })?;
                let mut run_len = 1;
                while i + run_len < n
                    && store.host_slot(global_expert_ids[i + run_len])
                        == Some(base_host_slot + run_len)
                {
                    run_len += 1;
                }
                let src_ptr = store
                    .expert_pack(ge)
                    .ok_or_else(|| {
                        crate::cuda::CudaError::with_detail(
                            -1,
                            "stage_experts_h2d_dma",
                            format!("expert {ge} not present in HostExpertStore"),
                        )
                    })?
                    .as_ptr();
                let dst_addr = self.d_stage_packs[buf_idx].addr() + ((i * stride) as u64);
                crate::cuda::check_rc(
                    // SAFETY: `store` is pinned host memory and `d_stage_packs[buf_idx]` fits `n * stride` bytes.
                    unsafe {
                        warp34_kernels::ffi::warp34_memcpy_h2d_async(
                            dst_addr as *mut core::ffi::c_void,
                            src_ptr.cast::<core::ffi::c_void>(),
                            run_len * stride,
                            h2d_stream.handle,
                        )
                    },
                    "warp34_memcpy_h2d_async (stage_experts_h2d_dma)",
                )?;
                i += run_len;
            }
            return Ok(());
        }
        let total_bytes = n * stride;
        if let Some(ref h_stage) = self.h_stage_packs {
            self.compute_done_events[buf_idx].synchronize()?;
            // SAFETY: caller ensures previous DMA from `h_stage[buf_idx]` has completed.
            let pinned_dst = unsafe {
                std::slice::from_raw_parts_mut(h_stage[buf_idx].host_ptr.cast::<u8>(), total_bytes)
            };
            for (i, &ge) in global_expert_ids.iter().enumerate() {
                let src = store.expert_pack(ge).ok_or_else(|| {
                    crate::cuda::CudaError::with_detail(
                        -1,
                        "stage_experts_h2d_dma",
                        format!("expert {ge} not present in HostExpertStore"),
                    )
                })?;
                pinned_dst[i * stride..(i + 1) * stride].copy_from_slice(src);
            }
            self.d_stage_packs[buf_idx].copy_from_host(pinned_dst, h2d_stream)?;
            self.d_stage_slots[buf_idx].copy_from_host(dst_slots, h2d_stream)
        } else {
            let mut tmp = vec![0u8; total_bytes];
            for (i, &ge) in global_expert_ids.iter().enumerate() {
                let src = store.expert_pack(ge).ok_or_else(|| {
                    crate::cuda::CudaError::with_detail(
                        -1,
                        "stage_experts_h2d_dma",
                        format!("expert {ge} not present in HostExpertStore"),
                    )
                })?;
                tmp[i * stride..(i + 1) * stride].copy_from_slice(src);
            }
            self.d_stage_packs[buf_idx].copy_from_host(&tmp, h2d_stream)?;
            self.d_stage_slots[buf_idx].copy_from_host(dst_slots, h2d_stream)?;
            h2d_stream.synchronize()
        }
    }
}
