//! Per-rank VRAM capacity, tiered-MoE hot cache, and host-embedding offload planners.

use super::*;

#[cfg(feature = "cuda")]
#[derive(Default)]
pub(super) struct SharedVocabHost {
    pub(super) host_f16: std::sync::OnceLock<Result<Vec<u16>>>,
    pub(super) mapped_embed:
        std::sync::OnceLock<Result<std::sync::Arc<crate::cuda::MappedHostBuffer>>>,
}

pub use crate::lora::LoraCapacityReserve;

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Default)]
pub(super) struct PoolCapacity {
    pub(super) kv_pages: Option<usize>,
    pub(super) state_slots: Option<usize>,
    pub(super) rank0_extra_headroom_bytes: usize,
    pub(super) native_mtp: bool,
    /// Metadata-validated per-rank DFlash resident reserve at the requested page bound.
    pub(super) dflash_reserve_bytes: usize,
    pub(super) dflash_min_state_slots: usize,
    /// Pre-computed per-rank LoRA VRAM reserve and execution traits.
    pub(super) lora_reserve: LoraCapacityReserve,
    /// Enables compressed `WHT128-Q8_0` `GdnCheckpointPool` (L1 VRAM + L2 Pinned Host RAM).
    pub(super) enable_checkpoint_pool: bool,
    pub(super) checkpoint_vram_slots: Option<usize>,
    pub(super) checkpoint_host_slots: Option<usize>,
    /// Number of in-process data-parallel replicas (`>= 1`); divides per-rank host-RAM budgets.
    pub(super) dp_size: usize,
    /// Planner-resolved MoE residency override (`Some(false)` = resident VRAM MoE,
    /// `Some(true)` = tiered `HotExpertCache` + `HostExpertStore`, `None` = auto-plan).
    pub(super) tiered_moe_override: Option<bool>,
}

/// Number of state slots allocated per active sequence in serving mode (three private
/// decode/speculative rollback slots plus one borrowed radix-prefix checkpoint slot).
#[cfg(any(test, feature = "cuda"))]
pub(super) const SERVING_STATE_SLOTS_PER_SEQ: usize = 4;

/// Minimum total serving state slots across the pool even when `max_num_seqs == 1`.
#[cfg(any(test, feature = "cuda"))]
pub(super) const MIN_SERVING_STATE_SLOTS_TOTAL: usize = 8;

/// Minimum state-bundle slots required to execute single-sequence prefill + speculative verify.
#[cfg(any(test, feature = "cuda"))]
pub(super) const MIN_ACTIVE_STATE_SLOTS: usize = 3;

/// Default target KV page count (`256 * 16 = 4,096` tokens) when `--kv-pages` is omitted in non-serving mode.
pub const DEFAULT_TARGET_KV_PAGES: usize = 256;

/// Default serving KV page target (`2,048 * 16 = 32,768` tokens) when `--kv-pages` is omitted in serving mode.
pub const DEFAULT_SERVING_TARGET_KV_PAGES: usize = 2048;

/// Upper bound (`65,536 * 16 = 1,048,576` tokens) when expanding a multi-session serving KV pool
/// into surplus VRAM beyond single-request `max_model_len` (when `--kv-pages` / `--ctx-size` is
/// not explicitly pinned).
#[cfg(any(test, feature = "cuda"))]
pub(super) const MAX_SERVING_EXPANDED_KV_PAGES: usize = 65_536;

/// Extra post-pool VRAM breathing room (`1.5 GiB`) preserved when auto-sizing serving KV pages.
pub const AUTO_SERVING_KV_EXTRA_HEADROOM_BYTES: usize = 1536 * 1024 * 1024;

/// Per-rank transient `scratch_arena` capacity (`960 MiB`) when a multi-pass `midloop` LoRA adapter is attached.
pub const MIDLOOP_LORA_SCRATCH_ARENA_BYTES: usize = 960 * 1024 * 1024;

/// Tokens per paged-attention KV block (`KvPool` page size).
#[cfg(any(test, feature = "cuda"))]
pub(super) const KV_PAGE_BLOCK_TOKENS: usize = 16;

/// Default state-bundle slot count for PLE / large (`>= 15 GiB`) checkpoints in non-serving mode.
#[cfg(feature = "cuda")]
pub(super) const PLE_OR_LARGE_MODEL_DEFAULT_STATE_SLOTS: usize = 12;

/// Default state-bundle slot count for smaller non-PLE checkpoints in non-serving mode.
#[cfg(feature = "cuda")]
pub(super) const STANDARD_DEFAULT_STATE_SLOTS: usize = 24;

/// Estimated weight footprint threshold (`15 GiB`) above which non-serving mode uses
/// `PLE_OR_LARGE_MODEL_DEFAULT_STATE_SLOTS` and single-GPU scratch uses
/// [`crate::scheduler::LARGE_MODEL_TP1_SCRATCH_ARENA_BYTES`].
pub const LARGE_MODEL_WEIGHT_THRESHOLD_BYTES: usize = 15 * 1024 * 1024 * 1024;

/// Dedicated VRAM reserve (`1.5 GiB`) set aside symmetrically across serving ranks for
/// lazy `Qwen3VisionEncoder` loading when serving multimodal checkpoints.
#[cfg(any(test, feature = "cuda"))]
pub(super) const VISION_ENCODER_LAZY_RESERVE_BYTES: usize = 1536 * 1024 * 1024;

/// Dedicated VRAM reserve (`2.25 GiB`) for lazy Muse Glimmer ViT-G/14 vision loading
/// (~1.05 GiB exact-sized 50-layer weight arena + ~0.55 GiB peak chunked FP32/FP16 activations
/// for 4096-token / 16M-pixel screenshots + headroom for concurrent DFlash tap growth).
#[cfg(any(test, feature = "cuda"))]
pub(super) const MUSE_GLIMMER_VISION_LAZY_RESERVE_BYTES: usize = 2304 * 1024 * 1024;

/// Lazy `Qwen3VisionEncoder` reserve (`320 MiB`) for single-GPU tiered-MoE checkpoints (`qwen4_exp`),
/// covering `Qwen3VisionEncoder::try_load` peak arena + repack staging (~262 MiB on HGPTQ, ~294 MiB
/// raw+slack) plus ViT activation workspace while preserving `hot_per_layer = 128` and 131K TQ4
/// auto-fit on 24 GiB cards.
#[cfg(any(test, feature = "cuda"))]
pub(super) const TIERED_MOE_VISION_LAZY_RESERVE_BYTES: usize = 320 * 1024 * 1024;

/// Steady-state post-pool headroom (`200 MiB`) on single-GPU (`<= 28 GiB`) tiered-MoE long-context
/// deployments when no lazy vision reserve applies (`vision_lazy_extra_headroom` adds the delta above
/// this baseline when `has_vision` is true).
#[cfg(any(test, feature = "cuda"))]
pub(super) const TIERED_MOE_TP1_LONGCTX_HEADROOM_BYTES: usize = 200 * 1024 * 1024;

#[cfg(any(test, feature = "cuda"))]
#[inline]
pub(super) fn vision_lazy_reserve_bytes(cfg: &ModelConfig, tp_size: usize) -> usize {
    if cfg.is_muse_glimmer() {
        MUSE_GLIMMER_VISION_LAZY_RESERVE_BYTES
    } else if cfg.uses_tiered_moe() && tp_size == 1 {
        TIERED_MOE_VISION_LAZY_RESERVE_BYTES
    } else {
        VISION_ENCODER_LAZY_RESERVE_BYTES
    }
}

#[cfg(feature = "cuda")]
pub(super) fn vision_lazy_extra_headroom(
    cfg: &ModelConfig,
    tp_size: usize,
    has_vision: bool,
    base_headroom: usize,
) -> usize {
    if has_vision {
        vision_lazy_reserve_bytes(cfg, tp_size).saturating_sub(base_headroom)
    } else {
        0
    }
}

/// Layer-count threshold (`64` layers) for applying [`crate::cuda::EXTREME_LONGCTX_HEADROOM_BYTES`].
pub const EXTREME_LONGCTX_MIN_LAYERS: usize = 64;

/// Page-count threshold (`8,192` pages = `128K` tokens) for extreme long-context headroom.
pub const EXTREME_LONGCTX_MIN_PAGES: usize = 8_192;

/// Live allocation rounding margin (`64 MiB`) preserved when pre-fitting serving KV capacity.
pub const AUTO_FIT_LIVE_ALLOC_MARGIN_BYTES: usize = 64 * 1024 * 1024;

/// Summary of the serving KV format and context capacity selected by automatic VRAM fitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServingAutoFitPlan {
    pub kv_policy: KvFormatPolicy,
    pub kv_pages: usize,
    pub context_tokens: usize,
    pub max_model_context_tokens: usize,
    pub estimated_state_slots: usize,
    pub host_embed_offload: bool,
    pub min_free_vram_bytes: usize,
    pub total_vram_bytes: usize,
    pub kv_policy_auto_adjusted: bool,
    pub kv_pages_auto_fitted: bool,
    /// `true` when at least one candidate KV/state budget fit within live free VRAM;
    /// `false` when the planner had to fall back to the minimum floor because the
    /// placement exceeded available VRAM.
    pub fitted: bool,
}

/// Rounding quantum (`2 MiB`) for `weight_arena` capacity estimation.
pub const WEIGHT_ARENA_ALIGNMENT_BYTES: usize = 2 * 1024 * 1024;

/// Minimum `weight_arena` allocation (`128 MiB`) for tiny synthetic models.
pub const MIN_WEIGHT_ARENA_BYTES: usize = 128 * 1024 * 1024;

/// Default alignment/padding margin (`96 MiB`) added to raw estimated weight bytes.
#[cfg(feature = "cuda")]
pub(super) const WEIGHT_ARENA_DEFAULT_MARGIN_BYTES: usize = 96 * 1024 * 1024;

/// Compact alignment/padding margin (`32 MiB`) added to raw estimated weight bytes under extreme long-context budgets.
#[cfg(feature = "cuda")]
pub(super) const WEIGHT_ARENA_EXTREME_LONGCTX_MARGIN_BYTES: usize = 32 * 1024 * 1024;

/// Minimum temporary repack staging buffer (`128 MiB`) allocated during weight upload.
#[cfg(feature = "cuda")]
pub(super) const MIN_REPACK_STAGING_BYTES: usize = 128 * 1024 * 1024;

/// Multiplier (`3×` largest packed tensor) used to size the temporary repack staging buffer.
#[cfg(feature = "cuda")]
pub(super) const REPACK_STAGING_TENSOR_MULTIPLIER: usize = 3;

/// Extra safety margin (`16 MiB`) checked before initial weight + scratch arena boot allocations.
pub const MIN_BOOT_MARGIN_BYTES: usize = 16 * 1024 * 1024;

/// Alignment quantum (`256 B`) for GPU tensor sub-allocations inside `DeviceArena`.
pub const DEVICE_ARENA_TENSOR_ALIGNMENT_BYTES: usize = 256;

/// Minimum post-boot VRAM slack (`2 GiB`) for `StateBundlePool`, `KvPool`, and runtime headroom
/// required to keep untied `embed_tokens` inside GPU `weight_arena`. When keeping `embed_tokens`
/// in GPU VRAM would leave less than this slack, `embed_tokens` is offloaded to zero-copy
/// `MappedHostBuffer` if doing so allows the rank to fit within `free_vram` with at least
/// [`crate::cuda::MIN_HEADROOM_BYTES`] remaining.
pub const HOST_EMBED_GPU_RESIDENCY_MIN_SLACK_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Capacity (`16 MiB`) of the per-rank `batch_meta_arena` used for batch descriptors and page tables.
#[cfg(feature = "cuda")]
pub(super) const BATCH_META_ARENA_BYTES: usize = 16 * 1024 * 1024;

/// Alignment quantum (`8` slots) for per-layer GPU hot expert cache sizing.
pub const TIERED_MOE_HOT_SLOT_ALIGNMENT: usize = 8;

/// Minimum total model experts (`64`) required before applying full tiered-MoE VRAM planning.
pub const TIERED_MOE_MIN_MODEL_EXPERTS: usize = 64;

/// Maximum local experts per rank (`80`) treated as a tiny synthetic test model (`hot = local / 2`).
pub const TIERED_MOE_SYNTHETIC_LOCAL_EXPERTS_MAX: usize = 80;

/// Minimum per-layer GPU hot expert cache capacity on `TP=1` under extreme KV pressure.
pub const TIERED_MOE_TP1_MIN_HOT_EXPERTS: usize = 16;

/// Minimum per-layer GPU hot expert cache capacity per rank on `TP >= 2` under extreme KV pressure.
pub const TIERED_MOE_TP2_MIN_HOT_EXPERTS: usize = 32;

/// Maximum per-layer GPU hot expert count (`24`) in the compact `< 12 GiB` tiered-MoE regime
/// that selects compact `32`-slot H2D staging ([`TIERED_MOE_STAGE_CAPACITY_TP4`]).
pub const TIERED_MOE_COMPACT_MAX_HOT_EXPERTS: usize = 24;

/// Double-buffered H2D expert staging reserve (`64` expert slots = `2 × 32`) for compact
/// tiered-MoE ranks where [`TIERED_MOE_STAGE_CAPACITY_TP4`] is active.
pub const TIERED_MOE_COMPACT_STAGE_RESERVE_SLOTS: usize = 64;

/// Free VRAM threshold (`12 GiB`) below which tiered-MoE ranks select the standard
/// `512 MiB` scratch arena ([`crate::scheduler::DEFAULT_SCRATCH_ARENA_BYTES`] instead of
/// `880 MiB` [`crate::scheduler::TIERED_MOE_SCRATCH_ARENA_BYTES`]) and `512 MiB` runtime
/// headroom ([`crate::cuda::EXTREME_LONGCTX_HEADROOM_BYTES`]).
pub const TIERED_MOE_COMPACT_VRAM_THRESHOLD_BYTES: usize = 12 * 1024 * 1024 * 1024;

/// Minimum state slots (`8` = `1` active + `7` draft verify slots) reserved on `TP=1`
/// when planning tiered-MoE hot experts so `DFlash2` (`M=8`) verification fits.
pub const SINGLE_GPU_DFLASH2_MIN_STATE_SLOTS: usize = 8;

/// `base_headroom + kv_pool` threshold (`1.5 GiB`) separating compact `TP=1` KV budgets (`256` pages)
/// from multi-thousand-page serving KV budgets (`4,096` pages).
pub const TIERED_MOE_TP1_COMPACT_KV_THRESHOLD_BYTES: usize = 1536 * 1024 * 1024;

/// Auto-tuned `TP=1` per-layer GPU hot expert ceiling for compact KV budgets (`<= 1.5 GiB`),
/// leaving `>= 1.35 GiB` post-target VRAM for `MTP` (`k_hot = 192`) and CUDA graphs on 24 GiB cards.
pub const TIERED_MOE_TP1_COMPACT_KV_DEFAULT_HOT: usize = 104;

/// Auto-tuned `TP=1` per-layer GPU hot expert ceiling for larger serving KV budgets (`> 1.5 GiB`).
pub const TIERED_MOE_TP1_SERVING_KV_DEFAULT_HOT: usize = 96;

/// Auto-tuned `TP=2` per-rank GPU hot expert ceiling (`320 / 512` experts across 2 GPUs),
/// leaving room for `100%` VRAM-resident `MTP` (`256 / 256` local experts) plus `>= 1.4 GiB` headroom.
pub const TIERED_MOE_TP2_DEFAULT_HOT: usize = 160;

/// Extra expert-stride slots (`512`) reserved on `TP=1` / `TP=2` for `TieredMoeWorkspace` staging
/// and downstream `MTP` expert cache allocation.
pub const TIERED_MOE_STAGE_RESERVE_SLOTS: usize = 512;

/// Extra expert-stride slots (`256`) reserved on `TP >= 4` where all local experts fit in VRAM.
pub const TIERED_MOE_TP4_STAGE_RESERVE_SLOTS: usize = 256;

/// Fixed post-target VRAM reserve (`896 MiB`) on `TP=1` / `TP=2` for `MTP` non-expert weights,
/// `QSA` workspace buffers, `128K+` MTP KV cache, and CUDA graph capture pools (`>= 512 MiB` free).
pub const TIERED_MOE_MTP_AND_GRAPH_RESERVE_BYTES: usize = 896 * 1024 * 1024;

/// Metadata + CUDA allocator rounding reserve (`384 MiB`) for `RankTieredMoe` when `DFlash2` is
/// active (where `dflash_reserve_bytes` replaces `post_pool_moe_reserve` and `StateBundlePool`
/// enforces a hard `dflash_min_state_slots` floor immediately after `RankTieredMoe::load_for_rank`).
pub const TIERED_MOE_DFLASH_METADATA_RESERVE_BYTES: usize = 384 * 1024 * 1024;

/// Fixed post-target VRAM cushion (`128 MiB`) on `TP=1` / `TP=2` in Plain mode (no `MTP`/`DFlash2`)
/// for tiered-MoE slot-table metadata and graph capture slack beyond `base_headroom`.
pub const TIERED_MOE_PLAIN_METADATA_RESERVE_BYTES: usize = 128 * 1024 * 1024;

/// Ideal coding-agent KV baseline (`8,192` pages = `128K` tokens) targeted by tiered-MoE
/// serving auto-fit before trading extra KV beyond `128K` against hot expert residency.
pub const TIERED_MOE_AUTO_FIT_IDEAL_KV_PAGES: usize = 8_192;

/// Minimum practical KV baseline (`4,096` pages = `64K` tokens) used when `128K` would push
/// hot experts below the async CPU-bridge cliff (`64` experts/layer on `TP=1`).
pub const TIERED_MOE_AUTO_FIT_FLOOR_KV_PAGES: usize = 4_096;

/// Minimum hot experts per layer (`64`) required to reserve `16` dynamic LRU slots alongside
/// the static hot cache on `TP=1` (below `64`, decode drops `-31%` from `48.8` to `33.6 tok/s`).
pub const TIERED_MOE_DYNAMIC_LRU_MIN_HOT_EXPERTS: usize = 64;

/// Empirical Pareto diminishing-returns knee (`75%` of `local_experts`, 8-aligned): below `75%`,
/// each `+12.5%` hot experts yields `+12%..+23%` decode speedup; above `75%`, marginal gain drops
/// to `< 4%`, so surplus VRAM expands auto-fit KV from `128K` toward `262K` first.
pub const TIERED_MOE_AUTO_FIT_KNEE_NUM: usize = 3;
pub const TIERED_MOE_AUTO_FIT_KNEE_DEN: usize = 4;

/// Fixed extra VRAM reserve (`64 MiB`) for tiny synthetic tiered-MoE unit-test models.
pub const TIERED_MOE_SYNTHETIC_EXTRA_RESERVE_BYTES: usize = 64 * 1024 * 1024;

/// Double-buffered H2D staging capacity (`96` experts) for `RankTieredMoe` on `TP=1` / `TP=2`.
pub const TIERED_MOE_STAGE_CAPACITY_DEFAULT: usize = 96;

/// Double-buffered H2D staging capacity (`16` experts) for `RankTieredMoe` on `TP=1` AVX-512 CPU-bridge ranks.
pub const TIERED_MOE_STAGE_CAPACITY_TP1_BRIDGE: usize = 16;

/// Double-buffered H2D staging capacity (`32` experts) for `RankTieredMoe` on `TP >= 4` and compact `< 12 GiB` budgets.
pub const TIERED_MOE_STAGE_CAPACITY_TP4: usize = 32;

/// Minimum per-row byte stride (`2,560 B`) for `PLE` FP8 staging buffers.
#[cfg(feature = "cuda")]
pub(super) const MIN_PLE_ROW_STAGING_BYTES: usize = 2560;

/// Free VRAM headroom (`512 MiB`) preserved after placing `100%` of `MTP` local experts in VRAM on `TP >= 2`.
pub const MTP_FULL_RESIDENCY_HEADROOM_BYTES: usize = 512 * 1024 * 1024;

/// Free VRAM headroom (`512 MiB`) preserved after allocating a partial `MTP` `HotExpertCache`
/// so `QSA` workspaces, `FullAttentionLayerWeights`, and `MTP` CUDA graphs keep `>= ~480 MiB` free.
pub const MTP_PARTIAL_CACHE_HEADROOM_BYTES: usize = 512 * 1024 * 1024;

/// Maximum `MTP` GPU hot expert count (`192`) on `TP=1` (`local_experts = 512`).
pub const MTP_TP1_STREAMED_PREFILL_MAX_HOT: usize = 192;

/// Intermediate `MTP` GPU hot expert count (`128`) when free VRAM cannot fit `192` slots.
pub const MTP_MEDIUM_HOT_EXPERTS: usize = 128;

/// Minimum free VRAM (`512 MiB`) required to select [`MTP_MEDIUM_HOT_EXPERTS`].
pub const MTP_MEDIUM_MIN_FREE_VRAM_BYTES: usize = 512 * 1024 * 1024;

/// Compact `MTP` GPU hot expert count (`64`) under tight VRAM budgets.
pub const MTP_COMPACT_HOT_EXPERTS: usize = 64;

/// Fallback `MTP` GPU hot expert count (`16`) for tiny synthetic models (`local_experts < 64`).
pub const MTP_FALLBACK_HOT_EXPERTS: usize = 16;

/// Returns the auto-tuned per-layer GPU hot expert ceiling for a tiered-MoE target rank.
#[inline]
pub fn default_tiered_moe_hot_ceiling(
    tp_size: usize,
    local_experts: usize,
    base_headroom_plus_kv_bytes: usize,
) -> usize {
    if tp_size >= 4 {
        local_experts
    } else if tp_size == 2 {
        TIERED_MOE_TP2_DEFAULT_HOT.min(local_experts)
    } else if base_headroom_plus_kv_bytes <= TIERED_MOE_TP1_COMPACT_KV_THRESHOLD_BYTES {
        TIERED_MOE_TP1_COMPACT_KV_DEFAULT_HOT.min(local_experts)
    } else {
        TIERED_MOE_TP1_SERVING_KV_DEFAULT_HOT.min(local_experts)
    }
}

/// `TP=1` `MTP` hot expert count (`320 / 512`) when `>= 1,700 MiB` free VRAM is available.
pub const MTP_TP1_SERVING_HOT_EXPERTS: usize = 320;
pub const MTP_TP1_SERVING_MIN_FREE_VRAM_BYTES: usize = 1700 * 1024 * 1024;

/// Computes the `MTP` proposer's GPU hot expert cache capacity (`k_hot`) from live free VRAM.
pub fn plan_mtp_tiered_moe_hot_experts(
    tp_size: usize,
    local_experts: usize,
    expert_stride_bytes: usize,
    free_vram_bytes: usize,
) -> usize {
    let local_experts = local_experts.max(1);
    let slots_all_need = local_experts
        .saturating_mul(expert_stride_bytes)
        .saturating_add(MTP_FULL_RESIDENCY_HEADROOM_BYTES);
    let slots_tp1_serving_need = MTP_TP1_SERVING_HOT_EXPERTS
        .saturating_mul(expert_stride_bytes)
        .saturating_add(MTP_PARTIAL_CACHE_HEADROOM_BYTES);
    let slots_tp1_max_need = MTP_TP1_STREAMED_PREFILL_MAX_HOT
        .saturating_mul(expert_stride_bytes)
        .saturating_add(MTP_PARTIAL_CACHE_HEADROOM_BYTES);
    let slots_medium_need = MTP_MEDIUM_HOT_EXPERTS
        .saturating_mul(expert_stride_bytes)
        .saturating_add(MTP_PARTIAL_CACHE_HEADROOM_BYTES);
    const MTP_COMPACT_HEADROOM_BYTES: usize = 64 * 1024 * 1024;
    let slots_compact_need = MTP_COMPACT_HOT_EXPERTS
        .saturating_mul(expert_stride_bytes)
        .saturating_add(MTP_COMPACT_HEADROOM_BYTES);
    if free_vram_bytes >= slots_all_need {
        local_experts
    } else if tp_size == 1
        && local_experts >= MTP_TP1_SERVING_HOT_EXPERTS
        && free_vram_bytes >= slots_tp1_serving_need.max(MTP_TP1_SERVING_MIN_FREE_VRAM_BYTES)
    {
        MTP_TP1_SERVING_HOT_EXPERTS
    } else if tp_size == 1
        && local_experts >= MTP_TP1_STREAMED_PREFILL_MAX_HOT
        && free_vram_bytes >= slots_tp1_max_need
    {
        MTP_TP1_STREAMED_PREFILL_MAX_HOT
    } else if local_experts >= MTP_MEDIUM_HOT_EXPERTS
        && free_vram_bytes >= slots_medium_need.max(MTP_MEDIUM_MIN_FREE_VRAM_BYTES)
    {
        MTP_MEDIUM_HOT_EXPERTS
    } else if local_experts >= MTP_COMPACT_HOT_EXPERTS && free_vram_bytes >= slots_compact_need {
        MTP_COMPACT_HOT_EXPERTS
    } else {
        let fallback_cap = MTP_FALLBACK_HOT_EXPERTS.min(local_experts).max(1);
        let budget = free_vram_bytes
            .saturating_sub(MTP_COMPACT_HEADROOM_BYTES)
            .max(free_vram_bytes / 2);
        match budget.checked_div(expert_stride_bytes) {
            Some(affordable) => affordable.clamp(1, fallback_cap),
            None => fallback_cap,
        }
    }
}

/// Select the per-step `TieredMoeWorkspace` H2D staging slot capacity (`stage_cap`) for a rank.
pub(super) fn select_tiered_moe_stage_capacity(
    cfg: &ModelConfig,
    tp_size: usize,
    hot_per_layer: usize,
) -> usize {
    select_tiered_moe_stage_capacity_with_bridge(
        cfg,
        tp_size,
        hot_per_layer,
        crate::moe_offload::HotExpertCache::auto_cpu_bridge_preferred(),
    )
}

pub(super) fn select_tiered_moe_stage_capacity_with_bridge(
    cfg: &ModelConfig,
    tp_size: usize,
    hot_per_layer: usize,
    cpu_bridge_preferred: bool,
) -> usize {
    let local_experts = (cfg.num_experts / tp_size.max(1)).max(1);
    let cpu_bridge_tp1 =
        tp_size == 1 && cfg.num_experts >= TIERED_MOE_MIN_MODEL_EXPERTS && cpu_bridge_preferred;
    let cpu_bridge_tp2 =
        tp_size == 2 && cfg.num_experts >= TIERED_MOE_MIN_MODEL_EXPERTS && cpu_bridge_preferred;
    if cpu_bridge_tp1 && hot_per_layer > TIERED_MOE_COMPACT_MAX_HOT_EXPERTS {
        local_experts.clamp(1, TIERED_MOE_STAGE_CAPACITY_TP1_BRIDGE)
    } else if tp_size >= 4
        || cpu_bridge_tp2
        || (cfg.num_experts >= TIERED_MOE_MIN_MODEL_EXPERTS
            && hot_per_layer <= TIERED_MOE_COMPACT_MAX_HOT_EXPERTS)
    {
        local_experts.clamp(1, TIERED_MOE_STAGE_CAPACITY_TP4)
    } else {
        local_experts.clamp(1, TIERED_MOE_STAGE_CAPACITY_DEFAULT)
    }
}

/// Selects the per-rank transient `scratch_arena` capacity (`336 MiB`, `384 MiB`,
/// `512 MiB`, `880 MiB`, or `960 MiB`) based on model geometry, `tp_size`, estimated weight
/// footprint, requested KV pages, and any pre-planned LoRA adapter traits.
pub fn plan_scratch_arena_bytes_with_lora(
    cfg: &ModelConfig,
    tp_size: usize,
    est_weight_bytes: usize,
    requested_kv_pages: Option<usize>,
    lora: LoraCapacityReserve,
) -> usize {
    // Keep LoRA scratch sizing aligned with `attach_lora_adapters`, which requires
    // 960 MiB (midloop) or 880 MiB (non-midloop) regardless of KV page count.
    if lora.has_midloop {
        MIDLOOP_LORA_SCRATCH_ARENA_BYTES
    } else if lora.requires_atomic_prefix || lora.device_bytes_per_rank > 0 {
        crate::scheduler::TIERED_MOE_SCRATCH_ARENA_BYTES
    } else if tp_size == 1
        && cfg.num_hidden_layers >= EXTREME_LONGCTX_MIN_LAYERS
        && requested_kv_pages.unwrap_or(0) >= EXTREME_LONGCTX_MIN_PAGES
    {
        crate::scheduler::EXTREME_LONGCTX_SCRATCH_ARENA_BYTES
    } else if ((cfg.uses_ple()
        || cfg.requires_atomic_prefix_prefill()
        || cfg.intermediate_size > 0)
        && cfg.uses_tiered_moe()
        || cfg.requires_atomic_prefix_prefill())
        && requested_kv_pages.unwrap_or(0) <= crate::scheduler::TIERED_MOE_FULL_SCRATCH_MAX_KV_PAGES
    {
        crate::scheduler::TIERED_MOE_SCRATCH_ARENA_BYTES
    } else if cfg.uses_tiered_moe() {
        crate::scheduler::DEFAULT_SCRATCH_ARENA_BYTES
    } else if tp_size == 1 && est_weight_bytes >= LARGE_MODEL_WEIGHT_THRESHOLD_BYTES {
        crate::scheduler::LARGE_MODEL_TP1_SCRATCH_ARENA_BYTES
    } else {
        crate::scheduler::DEFAULT_SCRATCH_ARENA_BYTES
    }
}

/// Selects the per-rank transient `scratch_arena` capacity (`336 MiB`, `384 MiB`,
/// `512 MiB`, or `880 MiB`) based on model geometry, `tp_size`, estimated weight
/// footprint, and requested KV pages.
pub fn plan_scratch_arena_bytes(
    cfg: &ModelConfig,
    tp_size: usize,
    est_weight_bytes: usize,
    requested_kv_pages: Option<usize>,
) -> usize {
    plan_scratch_arena_bytes_with_lora(
        cfg,
        tp_size,
        est_weight_bytes,
        requested_kv_pages,
        LoraCapacityReserve::default(),
    )
}

/// Selects the target `KvPool` page count:
/// - When `requested_kv_pages` is `Some(req)`, returns `req` verbatim.
/// - In non-serving CLI/test mode (`!is_serving`) or when `dflash_reserve_bytes > 0` / `native_mtp`,
///   returns [`DEFAULT_TARGET_KV_PAGES`] (`256` pages = `4,096` tokens).
/// - In serving mode (`is_serving`) when `--kv-pages` is omitted (`None`), auto-sizes between
///   [`DEFAULT_TARGET_KV_PAGES`] (`256` pages = `4,096` tokens) and
///   [`DEFAULT_SERVING_TARGET_KV_PAGES`] (`2,048` pages = `32,768` tokens) in 64-page increments
///   while preserving `required_headroom + AUTO_SERVING_KV_EXTRA_HEADROOM_BYTES`.
#[allow(clippy::too_many_arguments)]
pub fn plan_target_kv_pages(
    requested_kv_pages: Option<usize>,
    is_serving: bool,
    dflash_reserve_bytes: usize,
    native_mtp: bool,
    plan_free_vram: usize,
    fixed_without_kv: usize,
    required_headroom: usize,
    bytes_per_kv_page_all_layers: usize,
) -> usize {
    if let Some(req) = requested_kv_pages {
        return req;
    }
    if !is_serving || dflash_reserve_bytes > 0 || native_mtp || bytes_per_kv_page_all_layers == 0 {
        return DEFAULT_TARGET_KV_PAGES;
    }
    let auto_reserved = fixed_without_kv
        .saturating_add(required_headroom)
        .saturating_add(AUTO_SERVING_KV_EXTRA_HEADROOM_BYTES);
    if plan_free_vram <= auto_reserved {
        return DEFAULT_TARGET_KV_PAGES;
    }
    let max_auto_pages = (plan_free_vram - auto_reserved) / bytes_per_kv_page_all_layers;
    let aligned_pages = (max_auto_pages / 64) * 64;
    aligned_pages.clamp(DEFAULT_TARGET_KV_PAGES, DEFAULT_SERVING_TARGET_KV_PAGES)
}

#[cfg(any(test, feature = "cuda"))]
pub(super) fn serving_state_slots(max_num_seqs: usize) -> Result<usize> {
    max_num_seqs
        .checked_mul(SERVING_STATE_SLOTS_PER_SEQ)
        .filter(|&slots| slots != 0)
        .map(|slots| slots.max(MIN_SERVING_STATE_SLOTS_TOTAL))
        .ok_or_else(|| {
            loader_err("serving max_num_seqs must be nonzero and fit four state slots per sequence")
        })
}

/// Computes the per-layer hot expert cache capacity (`K_hot`) and total VRAM reserve
/// for tiered MoE models (`qwen4_exp`), reserving `MTP` headroom by default.
pub fn plan_tiered_moe_hot_per_layer(
    cfg: &ModelConfig,
    tp_size: usize,
    available_vram_after_weights_and_scratch: usize,
    base_headroom_plus_kv_bytes: usize,
    min_state_pool_bytes: usize,
) -> (usize, usize) {
    plan_tiered_moe_hot_per_layer_with_options(
        cfg,
        tp_size,
        available_vram_after_weights_and_scratch,
        base_headroom_plus_kv_bytes,
        min_state_pool_bytes,
        true,
        0,
    )
}

/// Computes the per-layer hot expert cache capacity (`K_hot`) and total VRAM reserve
/// for tiered MoE models (`qwen4_exp`), accounting for an explicit `DFlash2` resident
/// drafter + sliding-window KV reserve when `dflash_reserve_bytes > 0`.
pub fn plan_tiered_moe_hot_per_layer_with_dflash(
    cfg: &ModelConfig,
    tp_size: usize,
    available_vram_after_weights_and_scratch: usize,
    base_headroom_plus_kv_bytes: usize,
    min_state_pool_bytes: usize,
    dflash_reserve_bytes: usize,
) -> (usize, usize) {
    plan_tiered_moe_hot_per_layer_with_options(
        cfg,
        tp_size,
        available_vram_after_weights_and_scratch,
        base_headroom_plus_kv_bytes,
        min_state_pool_bytes,
        dflash_reserve_bytes == 0,
        dflash_reserve_bytes,
    )
}

/// Computes the per-layer hot expert cache capacity (`K_hot`) and total VRAM reserve
/// for tiered MoE models (`qwen4_exp`), filling available VRAM above `fixed_overhead`
/// smoothly up to `local_experts` (8-aligned) without static `TP=1`/`TP=2` caps and
/// charging `MTP` / `DFlash2` reserves only when those speculative modes are enabled.
pub fn plan_tiered_moe_hot_per_layer_with_options(
    cfg: &ModelConfig,
    tp_size: usize,
    available_vram_after_weights_and_scratch: usize,
    base_headroom_plus_kv_bytes: usize,
    min_state_pool_bytes: usize,
    native_mtp: bool,
    dflash_reserve_bytes: usize,
) -> (usize, usize) {
    if !cfg.uses_tiered_moe() {
        return (0, 0);
    }
    let local_experts = (cfg.num_experts / tp_size.max(1)).max(1);
    let exp_bytes = cfg.moe_expert_pack_layout().map_or(0, |l| l.stride);
    if (tp_size < 4 && local_experts <= TIERED_MOE_SYNTHETIC_LOCAL_EXPERTS_MAX)
        || cfg.num_experts < TIERED_MOE_MIN_MODEL_EXPERTS
        || exp_bytes == 0
        || cfg.num_hidden_layers == 0
    {
        let hot = (local_experts / 2).max(1);
        let reserve = (cfg.num_hidden_layers * hot + TIERED_MOE_STAGE_RESERVE_SLOTS) * exp_bytes
            + TIERED_MOE_SYNTHETIC_EXTRA_RESERVE_BYTES
            + dflash_reserve_bytes;
        return (hot, reserve);
    }
    let min_hot = if tp_size >= 2 {
        TIERED_MOE_TP2_MIN_HOT_EXPERTS.min(local_experts)
    } else {
        TIERED_MOE_TP1_MIN_HOT_EXPERTS.min(local_experts)
    };
    let cpu_bridge_tp1 = tp_size == 1
        && cfg.num_experts >= TIERED_MOE_MIN_MODEL_EXPERTS
        && crate::moe_offload::HotExpertCache::auto_cpu_bridge_preferred();
    let cpu_bridge_tp2 = tp_size == 2
        && cfg.num_experts >= TIERED_MOE_MIN_MODEL_EXPERTS
        && crate::moe_offload::HotExpertCache::auto_cpu_bridge_preferred();
    let stage_slots_default = if cpu_bridge_tp1 {
        TIERED_MOE_STAGE_CAPACITY_TP1_BRIDGE.saturating_mul(2)
    } else if cpu_bridge_tp2 {
        TIERED_MOE_STAGE_CAPACITY_TP4.saturating_mul(2)
    } else {
        TIERED_MOE_STAGE_CAPACITY_DEFAULT.saturating_mul(2)
    };
    let dflash_meta_reserve = if cpu_bridge_tp1 {
        512 * 1024 * 1024
    } else {
        TIERED_MOE_DFLASH_METADATA_RESERVE_BYTES
    };
    let extra_reserve = if tp_size >= 4 {
        (TIERED_MOE_TP4_STAGE_RESERVE_SLOTS * exp_bytes).saturating_add(dflash_reserve_bytes)
    } else if native_mtp {
        (TIERED_MOE_STAGE_RESERVE_SLOTS * exp_bytes)
            .saturating_add(TIERED_MOE_MTP_AND_GRAPH_RESERVE_BYTES.max(dflash_reserve_bytes))
    } else if dflash_reserve_bytes > 0 {
        (stage_slots_default * exp_bytes)
            .saturating_add(dflash_meta_reserve)
            .saturating_add(dflash_reserve_bytes)
    } else {
        (stage_slots_default * exp_bytes).saturating_add(TIERED_MOE_PLAIN_METADATA_RESERVE_BYTES)
    };
    let fixed_overhead = base_headroom_plus_kv_bytes
        .saturating_add(min_state_pool_bytes)
        .saturating_add(extra_reserve);
    let per_hot_step = cfg.num_hidden_layers * exp_bytes;
    let actual_per_hot_step: usize = (0..cfg.num_hidden_layers)
        .filter(|l| !cfg.mlp_only_layers.contains(l))
        .map(|l| {
            cfg.layer_moe_expert_pack_layout(l)
                .map_or(exp_bytes, |lay| lay.stride)
        })
        .sum();
    let min_standard_total = fixed_overhead.saturating_add(min_hot.saturating_mul(per_hot_step));
    let min_base_and_state = base_headroom_plus_kv_bytes.saturating_add(min_state_pool_bytes);
    if available_vram_after_weights_and_scratch < min_standard_total
        && available_vram_after_weights_and_scratch > min_base_and_state
        && per_hot_step > 0
    {
        // Compact 8–12 GiB regime intentionally drops to 16 hot experts/layer even on TP=2
        // (and lets MTP degrade via `plan_mtp_tiered_moe_hot_experts`), but must still retain
        // mandatory DFlash2 draft-model weight reservations when DFlash2 is requested.
        let compact_extra_reserve = TIERED_MOE_COMPACT_STAGE_RESERVE_SLOTS
            .saturating_mul(exp_bytes)
            .saturating_add(dflash_reserve_bytes);
        let hot = TIERED_MOE_TP1_MIN_HOT_EXPERTS.min(local_experts);
        let reserve = hot
            .saturating_mul(actual_per_hot_step)
            .saturating_add(compact_extra_reserve);
        return (hot, reserve);
    }
    let hot =
        if available_vram_after_weights_and_scratch > fixed_overhead && actual_per_hot_step > 0 {
            let max_affordable =
                (available_vram_after_weights_and_scratch - fixed_overhead) / actual_per_hot_step;
            if max_affordable >= local_experts {
                local_experts
            } else {
                let align = if tp_size <= 2 {
                    2
                } else {
                    TIERED_MOE_HOT_SLOT_ALIGNMENT
                };
                let aligned = (max_affordable / align) * align;
                aligned.clamp(min_hot, local_experts)
            }
        } else {
            min_hot
        };
    let reserve = hot.saturating_mul(actual_per_hot_step) + extra_reserve;
    (hot, reserve)
}

/// Returns the Pareto diminishing-returns knee (`75%` of `local_experts`, 8-aligned) for
/// tiered-MoE auto-fit KV vs hot-expert balancing.
#[cfg(any(test, feature = "cuda"))]
pub(super) fn tiered_moe_auto_fit_knee_hot(cfg: &ModelConfig, tp_size: usize) -> usize {
    let local_experts = (cfg.num_experts / tp_size.max(1)).max(1);
    let min_hot = if tp_size >= 2 {
        TIERED_MOE_TP2_MIN_HOT_EXPERTS.min(local_experts)
    } else {
        TIERED_MOE_TP1_MIN_HOT_EXPERTS.min(local_experts)
    };
    let knee = (local_experts.saturating_mul(TIERED_MOE_AUTO_FIT_KNEE_NUM)
        / TIERED_MOE_AUTO_FIT_KNEE_DEN
        / TIERED_MOE_HOT_SLOT_ALIGNMENT)
        * TIERED_MOE_HOT_SLOT_ALIGNMENT;
    knee.clamp(min_hot, local_experts)
}

/// Selects the Pareto-optimal `(pages, state_slots, host_embed, hot_per_layer)` for tiered-MoE
/// serving auto-fit when `--ctx-size` / `--kv-pages` is omitted:
/// 1. Above `128K` (`8,192` pages): expand KV up to `max_target_pages` only while `hot >= 75%`
///    (the empirical diminishing-returns knee).
/// 2. In `[64K, 128K]`: pick the largest context (starting at the `128K` coding-agent ideal,
///    stepping down to the `64K` floor) that keeps `hot >= 64` (dynamic LRU active, avoiding
///    the `-31%` decode cliff). Never sacrifices context below `64K` just to chase `hot >= 64`.
/// 3. Fallback: if even `64K` cannot sustain `hot >= 64` (e.g., tight `16 GB` cards), pick the
///    largest fitting context in `[4K, 128K]` with whatever `hot >= min_hot` fits.
#[cfg(any(test, feature = "cuda"))]
pub(super) fn select_tiered_moe_auto_fit_pages<F>(
    cfg: &ModelConfig,
    tp_size: usize,
    max_target_pages: usize,
    mut eval: F,
) -> Option<(usize, usize, bool, usize)>
where
    F: FnMut(usize) -> Option<(usize, bool, usize)>,
{
    let local_experts = (cfg.num_experts / tp_size.max(1)).max(1);
    let knee_hot = tiered_moe_auto_fit_knee_hot(cfg, tp_size);
    let bridge_floor_hot = if local_experts >= 128 {
        TIERED_MOE_DYNAMIC_LRU_MIN_HOT_EXPERTS
    } else {
        0
    };
    let ideal_pages = TIERED_MOE_AUTO_FIT_IDEAL_KV_PAGES.min(max_target_pages);
    let floor_pages = TIERED_MOE_AUTO_FIT_FLOOR_KV_PAGES.min(ideal_pages);

    // Tier 1: > 128K only while maintaining >= 75% hot experts.
    if max_target_pages > ideal_pages {
        let mut pages = max_target_pages;
        while pages > ideal_pages {
            if let Some((slots, host_embed, hot)) = eval(pages)
                && hot >= knee_hot
            {
                return Some((pages, slots, host_embed, hot));
            }
            pages = pages.saturating_sub(64);
        }
    }

    // Tier 2: largest context in [64K, 128K] that stays above the 64-expert dynamic-LRU cliff.
    // Never crushes context below the 64K floor just to chase hot >= 64.
    let mut pages = ideal_pages;
    loop {
        if let Some((slots, host_embed, hot)) = eval(pages)
            && hot >= bridge_floor_hot
        {
            return Some((pages, slots, host_embed, hot));
        }
        if pages <= floor_pages {
            break;
        }
        pages = pages.saturating_sub(64).max(floor_pages);
    }

    // Tier 3: tight/compact GPU fallback — largest KV in [4K..=128K] that fits at all.
    let mut pages = ideal_pages;
    loop {
        if let Some((slots, host_embed, hot)) = eval(pages) {
            return Some((pages, slots, host_embed, hot));
        }
        if pages <= DEFAULT_TARGET_KV_PAGES {
            break;
        }
        pages = pages.saturating_sub(64).max(DEFAULT_TARGET_KV_PAGES);
    }
    None
}

/// Determines whether untied `embed_tokens` should be placed in zero-copy `MappedHostBuffer`
/// instead of GPU `weight_arena`, returning `(adjusted_est_weight_bytes, use_host_embed)`.
pub fn plan_host_embed_offload(
    cfg: &ModelConfig,
    est_weight_bytes: usize,
    scratch_bytes: usize,
    staging_bytes: usize,
    free_vram_bytes: usize,
) -> (usize, bool) {
    plan_host_embed_with_budget(
        cfg,
        est_weight_bytes,
        scratch_bytes,
        staging_bytes,
        free_vram_bytes,
        0,
        None,
    )
}

pub(super) fn has_vision_weights(cfg: &ModelConfig, archive: &SafetensorsArchive) -> bool {
    cfg.vision_config.is_some()
        && (archive
            .resolve_name("model.visual.patch_embed.proj.weight")
            .is_some()
            || archive
                .resolve_name("visual.patch_embed.proj.weight")
                .is_some()
            || archive
                .resolve_name("model.vision_tower.patch_embedder.patch_embedding.weight")
                .is_some())
}

/// Boot staging is transient: it must never be charged alongside target pools.
/// `steady_bytes` includes persistent metadata/workspaces, minimum pools and headroom.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_host_embed_with_budget(
    cfg: &ModelConfig,
    est_weight_bytes: usize,
    scratch_bytes: usize,
    staging_bytes: usize,
    free_vram_bytes: usize,
    boot_persistent_bytes: usize,
    steady_bytes: Option<usize>,
) -> (usize, bool) {
    plan_host_embed_with_serving_budget(
        cfg,
        est_weight_bytes,
        scratch_bytes,
        staging_bytes,
        free_vram_bytes,
        boot_persistent_bytes,
        steady_bytes,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_host_embed_with_serving_budget(
    cfg: &ModelConfig,
    est_weight_bytes: usize,
    scratch_bytes: usize,
    staging_bytes: usize,
    free_vram_bytes: usize,
    boot_persistent_bytes: usize,
    steady_bytes: Option<usize>,
    desired_gpu_steady_bytes: Option<usize>,
) -> (usize, bool) {
    let fits_budget = |weights: usize, budget: Option<usize>| {
        budget.is_none_or(|bytes| {
            (weights as u128 + scratch_bytes as u128 + bytes as u128) <= free_vram_bytes as u128
        })
    };
    if cfg.tie_word_embeddings {
        return (est_weight_bytes, false);
    }
    if cfg.uses_tiered_moe() {
        return (est_weight_bytes, true);
    }
    // `PinnedUploadRing::new` allocates two device repack staging slots concurrently.
    let boot_need = |weights: usize| {
        weights as u128
            + scratch_bytes as u128
            + staging_bytes.saturating_mul(2) as u128
            + boot_persistent_bytes as u128
            + MIN_BOOT_MARGIN_BYTES as u128
    };
    if boot_need(est_weight_bytes) + HOST_EMBED_GPU_RESIDENCY_MIN_SLACK_BYTES as u128
        <= free_vram_bytes as u128
        && fits_budget(est_weight_bytes, steady_bytes)
        && fits_budget(est_weight_bytes, desired_gpu_steady_bytes)
    {
        return (est_weight_bytes, false);
    }
    let embed_fp16_aligned = (cfg
        .vocab_size
        .saturating_mul(cfg.hidden_size)
        .saturating_mul(core::mem::size_of::<u16>()))
    .div_ceil(DEVICE_ARENA_TENSOR_ALIGNMENT_BYTES)
    .saturating_mul(DEVICE_ARENA_TENSOR_ALIGNMENT_BYTES);
    let est_without_embed = est_weight_bytes
        .saturating_sub(embed_fp16_aligned)
        .div_ceil(WEIGHT_ARENA_ALIGNMENT_BYTES)
        .saturating_mul(WEIGHT_ARENA_ALIGNMENT_BYTES)
        .max(MIN_WEIGHT_ARENA_BYTES);
    let boot_reserve = if steady_bytes.is_some() {
        0
    } else {
        crate::cuda::MIN_HEADROOM_BYTES
    };
    if boot_need(est_without_embed) + boot_reserve as u128 <= free_vram_bytes as u128
        && fits_budget(est_without_embed, steady_bytes)
    {
        (est_without_embed, true)
    } else {
        (est_weight_bytes, false)
    }
}

#[cfg(any(test, feature = "cuda"))]
pub(super) fn pool_weight_budget(use_live_budget: bool, used: usize, capacity: usize) -> usize {
    if use_live_budget { used } else { capacity }
}

/// Shared target pool geometry; QSA indexer KV is replicated, ordinary KV follows
/// `local_kv_heads` (including replication when TP exceeds the KV head count).
#[cfg(test)]
pub(super) fn target_pool_geometry(
    cfg: &ModelConfig,
    tp: usize,
    policy: KvFormatPolicy,
) -> (usize, usize) {
    target_pool_geometry_with_fp8(cfg, tp, policy, false)
}

#[cfg(any(test, feature = "cuda"))]
pub(super) fn target_pool_geometry_with_fp8(
    cfg: &ModelConfig,
    tp: usize,
    policy: KvFormatPolicy,
    supports_fp8_kv: bool,
) -> (usize, usize) {
    let full = cfg.exec_full_attn_layer_count();
    let gdn = cfg.exec_linear_attn_layer_count();
    let block = KV_PAGE_BLOCK_TOKENS;
    let mut page = 0usize;
    for ord in 0..full {
        let (kf, vf, _, _) = policy.resolve_layer_with_fp8(ord, full, supports_fp8_kv);
        let rows = crate::cache::kv_format_row_bytes(kf, cfg.head_dim)
            .saturating_add(crate::cache::kv_format_row_bytes(vf, cfg.head_dim));
        page = page.saturating_add(
            cfg.local_kv_heads(tp)
                .saturating_mul(block)
                .saturating_mul(rows),
        );
        if cfg.uses_qsa() {
            // Only the 4:1 compressed indexer keys live per KV page; raw indexer keys are staged
            // in per-state-slot rings (`StateBundlePool::qsa_raw_k_state`, matching vLLM's
            // `CircularBufferManager`).
            let compressed = block / cfg.indexer_compress_ratio.max(1);
            let qsa_elems = compressed.saturating_mul(cfg.indexer_head_dim);
            page = page.saturating_add(
                cfg.indexer_kv_heads
                    .saturating_mul(qsa_elems)
                    .saturating_mul(2),
            );
        }
    }
    let k = cfg
        .linear_num_key_heads
        .saturating_mul(cfg.linear_key_head_dim)
        / tp;
    let v = cfg
        .linear_num_value_heads
        .saturating_mul(cfg.linear_value_head_dim)
        / tp;
    let conv = k
        .saturating_mul(2)
        .saturating_add(v)
        .saturating_mul(cfg.linear_conv_kernel_dim.saturating_sub(1))
        .saturating_mul(2);
    let recurrent = (cfg.linear_num_value_heads / tp)
        .saturating_mul(cfg.linear_value_head_dim)
        .saturating_mul(cfg.linear_key_head_dim)
        .saturating_mul(4);
    let ple = if cfg.uses_ple() {
        cfg.ple_layer_ids
            .len()
            .saturating_mul(cfg.hc_count)
            .saturating_mul(cfg.hidden_size)
            .saturating_mul(18)
    } else {
        0
    };
    let qsa_raw_state = if cfg.uses_qsa() {
        full.saturating_mul(cfg.indexer_kv_heads)
            .saturating_mul(cfg.indexer_compress_ratio.saturating_sub(1).max(1))
            .saturating_mul(cfg.indexer_head_dim.saturating_add(8))
            .saturating_mul(2)
    } else {
        0
    };
    (
        page,
        gdn.saturating_mul(conv.saturating_add(recurrent))
            .saturating_add(ple)
            .saturating_add(qsa_raw_state),
    )
}

#[cfg(any(test, feature = "cuda"))]
pub(super) fn should_use_compact_tiered_moe_scratch(
    cfg: &ModelConfig,
    tp_size: usize,
    free_vram: usize,
    lora: LoraCapacityReserve,
) -> bool {
    if !cfg.uses_tiered_moe() {
        return false;
    }
    if free_vram < TIERED_MOE_COMPACT_VRAM_THRESHOLD_BYTES {
        return true;
    }
    tp_size <= 2
        && free_vram < 28 * 1024 * 1024 * 1024
        && !lora.has_midloop
        && !lora.requires_atomic_prefix
        && lora.device_bytes_per_rank == 0
}

#[cfg(any(test, feature = "cuda"))]
pub(super) fn target_base_headroom(
    cfg: &ModelConfig,
    tp: usize,
    pages: usize,
    free: usize,
) -> usize {
    if tp == 1
        && cfg.uses_tiered_moe()
        && pages >= EXTREME_LONGCTX_MIN_PAGES
        && (TIERED_MOE_COMPACT_VRAM_THRESHOLD_BYTES..28 * 1024 * 1024 * 1024).contains(&free)
    {
        TIERED_MOE_TP1_LONGCTX_HEADROOM_BYTES
    } else if (tp == 1
        && (cfg.num_hidden_layers >= EXTREME_LONGCTX_MIN_LAYERS || cfg.uses_tiered_moe())
        && pages >= EXTREME_LONGCTX_MIN_PAGES)
        || (cfg.uses_tiered_moe() && free < TIERED_MOE_COMPACT_VRAM_THRESHOLD_BYTES)
    {
        crate::cuda::EXTREME_LONGCTX_HEADROOM_BYTES
    } else {
        crate::cuda::MIN_HEADROOM_BYTES
    }
}

#[cfg(any(test, feature = "cuda"))]
pub(super) fn clamp_state_slots(
    requested: usize,
    free: usize,
    fixed: usize,
    per_slot: usize,
) -> usize {
    if per_slot == 0 {
        requested
    } else if free > fixed {
        ((free - fixed) / per_slot).clamp(MIN_ACTIVE_STATE_SLOTS.min(requested), requested)
    } else {
        MIN_ACTIVE_STATE_SLOTS.min(requested)
    }
}

/// Minimum free VRAM (`384 MiB`) preserved after loading a resident MoE MTP rank
/// when no lazy vision reserve is present (covers CUDA graph capture and runtime warmup).
#[cfg(any(test, feature = "cuda"))]
pub(super) const RESIDENT_MOE_MTP_POST_HEADROOM_NO_VISION_BYTES: usize = 384 * 1024 * 1024;

/// Minimum free VRAM (`256 MiB`) added on top of `vision_lazy_extra_headroom` (`512 MiB`,
/// yielding `768 MiB` total free after loading a resident MoE MTP rank) to cover both
/// CUDA graph capture (`~300 MiB`) and lazy vision encoder loading (`~320 MiB`).
#[cfg(any(test, feature = "cuda"))]
pub(super) const RESIDENT_MOE_MTP_POST_HEADROOM_WITH_VISION_BYTES: usize = 256 * 1024 * 1024;

#[cfg(any(test, feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn resident_moe_mtp_serving_reserve_for_budget(
    cfg: &ModelConfig,
    tp_size: usize,
    pages: usize,
    is_serving: bool,
    native_mtp: bool,
    mtp_experts_w4: bool,
    archive_weight_base_bytes: Option<usize>,
    base_headroom: usize,
    has_vision: bool,
) -> usize {
    if !(is_serving
        && native_mtp
        && cfg.num_experts > 0
        && !cfg.uses_tiered_moe()
        && !cfg.uses_host_f16_experts())
    {
        return 0;
    }
    let mtp_total = crate::mtp::mtp_resident_moe_total_bytes(
        cfg,
        tp_size,
        pages.saturating_mul(16),
        archive_weight_base_bytes,
        mtp_experts_w4,
    );
    let post_headroom = if has_vision {
        RESIDENT_MOE_MTP_POST_HEADROOM_WITH_VISION_BYTES
    } else {
        RESIDENT_MOE_MTP_POST_HEADROOM_NO_VISION_BYTES
    };
    mtp_total
        .saturating_add(post_headroom)
        .saturating_sub(base_headroom)
}

#[cfg(test)]
pub(super) fn resident_moe_mtp_serving_reserve(
    cfg: &ModelConfig,
    is_serving: bool,
    native_mtp: bool,
    mtp_experts_w4: bool,
) -> usize {
    resident_moe_mtp_serving_reserve_for_budget(
        cfg,
        1,
        16_384,
        is_serving,
        native_mtp,
        mtp_experts_w4,
        None,
        crate::cuda::MIN_HEADROOM_BYTES,
        false,
    )
}

/// Evaluates whether a candidate `(kv_policy, pages)` serving allocation passes both
/// `load_rank_pre_pool` and `finalize_runtime_and_pools` admission on a rank with `free_vram`.
///
/// Returns `Some((estimated_state_slots, use_host_embed))` when the candidate fits.
/// Computes the actual VRAM allocated by `RankTieredMoe` (resident hot experts +
/// double-buffered H2D staging slots) for a given `hot_per_layer`.
#[cfg(any(test, feature = "cuda"))]
fn tiered_moe_resident_and_staging_bytes(
    cfg: &ModelConfig,
    tp_size: usize,
    hot_per_layer: usize,
) -> usize {
    let exp_bytes = cfg.moe_expert_pack_layout().map_or(0, |l| l.stride);
    let actual_per_hot_step: usize = (0..cfg.num_hidden_layers)
        .filter(|l| !cfg.mlp_only_layers.contains(l))
        .map(|l| {
            cfg.layer_moe_expert_pack_layout(l)
                .map_or(exp_bytes, |lay| lay.stride)
        })
        .sum();
    let stage_cap = select_tiered_moe_stage_capacity(cfg, tp_size, hot_per_layer);
    hot_per_layer
        .saturating_mul(actual_per_hot_step)
        .saturating_add(stage_cap.saturating_mul(2).saturating_mul(exp_bytes))
}

#[cfg(any(test, feature = "cuda"))]
fn serving_live_overhead_bytes(cfg: &ModelConfig, tp_size: usize, marlin_ws_bytes: usize) -> usize {
    let ple_bytes = if cfg.uses_ple() {
        let max_ple_tokens = if cfg.uses_tiered_moe() {
            crate::moe_offload::TIERED_MOE_MAX_BATCH_TOKENS
        } else {
            crate::scheduler::DEFAULT_MAX_NUM_BATCHED_TOKENS
        };
        // Archive dtype is not available during planning; raw BF16 is the widest row.
        let ple_row_bytes = cfg
            .ple_embed_dim
            .saturating_mul(2)
            .max(cfg.hidden_size)
            .max(MIN_PLE_ROW_STAGING_BYTES);
        max_ple_tokens.saturating_mul(ple_row_bytes)
    } else {
        0
    };
    // `Tp2Collectives::new_for_tp` allocates 3 x 40 MiB P2P staging buffers per rank when
    // TP > 1 on P2P-capable links, right after `fit_serving_plan` measures `min_free_vram`.
    let tp_comm_bytes = if tp_size > 1 { 3 * 40 * 1024 * 1024 } else { 0 };
    BATCH_META_ARENA_BYTES
        .saturating_add(marlin_ws_bytes.saturating_mul(2))
        .saturating_add(ple_bytes)
        .saturating_add(tp_comm_bytes)
        .saturating_add(AUTO_FIT_LIVE_ALLOC_MARGIN_BYTES)
}

/// Shared state-slot floor reserved ahead of `RankTieredMoe` hot-expert placement so
/// `rank.rs` allocation and `evaluate_serving_kv_candidate_budget` stay in lockstep.
#[cfg(any(test, feature = "cuda"))]
pub(super) fn tiered_moe_min_state_slots_for_budget(
    tp_size: usize,
    native_mtp: bool,
    pages: usize,
    requested_state_slots: usize,
    dflash_reserve_bytes: usize,
    dflash_min_state_slots: usize,
) -> usize {
    let cap = if tp_size >= 2 {
        if dflash_reserve_bytes > 0 {
            dflash_min_state_slots.max(14)
        } else if native_mtp && pages < 2048 {
            16
        } else {
            18
        }
    } else if dflash_reserve_bytes > 0 {
        dflash_min_state_slots.max(SINGLE_GPU_DFLASH2_MIN_STATE_SLOTS)
    } else {
        PLE_OR_LARGE_MODEL_DEFAULT_STATE_SLOTS.max(dflash_min_state_slots)
    };
    let floor = MIN_ACTIVE_STATE_SLOTS.max(dflash_min_state_slots);
    requested_state_slots.clamp(floor, cap.max(floor))
}

#[cfg(any(test, feature = "cuda"))]
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_serving_kv_candidate_budget(
    cfg: &ModelConfig,
    tp_size: usize,
    kv_policy: KvFormatPolicy,
    supports_fp8_kv: bool,
    pages: usize,
    raw_est_weight_bytes: usize,
    staging_bytes: usize,
    marlin_ws_bytes: usize,
    free_vram: usize,
    requested_state_slots: usize,
    native_mtp: bool,
    mtp_experts_w4: bool,
    archive_has_vision: bool,
    dflash_reserve_bytes: usize,
    dflash_min_state_slots: usize,
    lora_reserve: LoraCapacityReserve,
    auto_fit_mode: bool,
) -> Option<(usize, bool, usize)> {
    evaluate_serving_kv_candidate_budget_with_mtp_weights(
        cfg,
        tp_size,
        kv_policy,
        supports_fp8_kv,
        pages,
        raw_est_weight_bytes,
        staging_bytes,
        marlin_ws_bytes,
        free_vram,
        requested_state_slots,
        native_mtp,
        mtp_experts_w4,
        None,
        archive_has_vision,
        dflash_reserve_bytes,
        dflash_min_state_slots,
        lora_reserve,
        auto_fit_mode,
    )
}

#[cfg(any(test, feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_serving_kv_candidate_budget_with_mtp_weights(
    cfg: &ModelConfig,
    tp_size: usize,
    kv_policy: KvFormatPolicy,
    supports_fp8_kv: bool,
    pages: usize,
    raw_est_weight_bytes: usize,
    staging_bytes: usize,
    marlin_ws_bytes: usize,
    free_vram: usize,
    requested_state_slots: usize,
    native_mtp: bool,
    mtp_experts_w4: bool,
    mtp_weight_base_bytes: Option<usize>,
    archive_has_vision: bool,
    dflash_reserve_bytes: usize,
    dflash_min_state_slots: usize,
    lora_reserve: LoraCapacityReserve,
    auto_fit_mode: bool,
) -> Option<(usize, bool, usize)> {
    if !matches!(cfg.head_dim, 128 | 256)
        && !matches!(kv_policy, KvFormatPolicy::Fp16 | KvFormatPolicy::Bf16)
    {
        return None;
    }
    if matches!(kv_policy, KvFormatPolicy::Fp8) && !supports_fp8_kv {
        return None;
    }
    let mut scratch_bytes = plan_scratch_arena_bytes_with_lora(
        cfg,
        tp_size,
        raw_est_weight_bytes,
        Some(pages),
        lora_reserve,
    );
    if should_use_compact_tiered_moe_scratch(cfg, tp_size, free_vram, lora_reserve) {
        scratch_bytes = crate::scheduler::DEFAULT_SCRATCH_ARENA_BYTES;
    }
    let (page_bytes, state_bytes) =
        target_pool_geometry_with_fp8(cfg, tp_size, kv_policy, supports_fp8_kv);
    let min_state_floor = if dflash_reserve_bytes != 0 {
        dflash_min_state_slots
    } else {
        MIN_ACTIVE_STATE_SLOTS
    };
    let base_headroom = target_base_headroom(cfg, tp_size, pages, free_vram);
    let mtp_dense_reserve = if native_mtp {
        crate::mtp::mtp_serving_reserve(cfg, tp_size, pages.saturating_mul(16))
    } else {
        0
    };
    let steady_without_states = BATCH_META_ARENA_BYTES
        .saturating_add(marlin_ws_bytes.saturating_mul(2))
        .saturating_add(page_bytes.saturating_mul(pages))
        .saturating_add(base_headroom)
        .saturating_add(dflash_reserve_bytes)
        .saturating_add(lora_reserve.device_bytes_per_rank)
        .saturating_add(mtp_dense_reserve);
    let steady_bytes =
        steady_without_states.saturating_add(state_bytes.saturating_mul(min_state_floor));
    let resident_moe_mtp_reserve = resident_moe_mtp_serving_reserve_for_budget(
        cfg,
        tp_size,
        pages,
        true,
        native_mtp,
        mtp_experts_w4,
        mtp_weight_base_bytes,
        base_headroom,
        archive_has_vision,
    );
    let desired_slots = requested_state_slots.max(min_state_floor);
    let vision_extra = if archive_has_vision {
        vision_lazy_reserve_bytes(cfg, tp_size).saturating_sub(base_headroom)
    } else {
        0
    };
    let desired_gpu_steady_bytes = steady_without_states
        .saturating_add(resident_moe_mtp_reserve)
        .saturating_add(state_bytes.saturating_mul(desired_slots))
        .saturating_add(vision_extra);
    let runtime_arena_bytes = BATCH_META_ARENA_BYTES.saturating_add(marlin_ws_bytes);
    let (est_weight_bytes, use_host_embed) = plan_host_embed_with_serving_budget(
        cfg,
        raw_est_weight_bytes,
        scratch_bytes,
        staging_bytes,
        free_vram,
        runtime_arena_bytes,
        Some(steady_bytes),
        Some(desired_gpu_steady_bytes),
    );
    let min_boot_bytes = est_weight_bytes
        .saturating_add(scratch_bytes)
        .saturating_add(staging_bytes.saturating_mul(2))
        .saturating_add(runtime_arena_bytes)
        .saturating_add(MIN_BOOT_MARGIN_BYTES);
    if min_boot_bytes > free_vram {
        return None;
    }
    if (est_weight_bytes as u128)
        .saturating_add(scratch_bytes as u128)
        .saturating_add(steady_bytes as u128)
        > free_vram as u128
    {
        return None;
    }

    let live_overhead = serving_live_overhead_bytes(cfg, tp_size, marlin_ws_bytes);
    let post_weight_available = free_vram.checked_sub(
        est_weight_bytes
            .saturating_add(scratch_bytes)
            .saturating_add(live_overhead),
    )?;
    let req_kv_bytes = page_bytes.saturating_mul(pages);
    let min_state_slots_for_moe = tiered_moe_min_state_slots_for_budget(
        tp_size,
        native_mtp,
        pages,
        requested_state_slots,
        dflash_reserve_bytes,
        dflash_min_state_slots,
    );
    let (allocated_moe_bytes, post_pool_spec_or_moe_reserve, planned_hot_per_layer) =
        if cfg.uses_tiered_moe() {
            let (hot_per_layer, total_moe_reserve) = plan_tiered_moe_hot_per_layer_with_options(
                cfg,
                tp_size,
                post_weight_available,
                base_headroom
                    .saturating_add(vision_extra)
                    .saturating_add(req_kv_bytes)
                    .saturating_add(lora_reserve.device_bytes_per_rank),
                state_bytes.saturating_mul(min_state_slots_for_moe),
                native_mtp,
                dflash_reserve_bytes,
            );
            let allocated_moe = tiered_moe_resident_and_staging_bytes(cfg, tp_size, hot_per_layer);
            let post_pool_reserve = if dflash_reserve_bytes > 0 {
                dflash_reserve_bytes
            } else {
                total_moe_reserve.saturating_sub(allocated_moe)
            };
            (allocated_moe, post_pool_reserve, hot_per_layer)
        } else {
            (0, dflash_reserve_bytes, 0)
        };
    let available_for_pools = post_weight_available.checked_sub(allocated_moe_bytes)?;
    // Keep vision headroom unconditional to match `finalize_runtime_and_pools` (`rank.rs`),
    // which always reserves `vision_reserve` for vision checkpoints; `auto_fit_mode == false`
    // relaxes only the `target_min_slots` floor below.
    let vision_headroom = if archive_has_vision {
        vision_lazy_reserve_bytes(cfg, tp_size).saturating_sub(base_headroom)
    } else {
        0
    };
    let required_headroom = base_headroom
        .saturating_add(vision_headroom)
        .saturating_add(mtp_dense_reserve)
        .saturating_add(resident_moe_mtp_reserve)
        .saturating_add(post_pool_spec_or_moe_reserve)
        .saturating_add(lora_reserve.device_bytes_per_rank);
    let effective_requested_state_slots = if cfg.uses_tiered_moe() {
        let max_tiered_serving_slots = if tp_size >= 2 {
            if native_mtp && pages < 2048 { 16 } else { 18 }
        } else if dflash_reserve_bytes > 0 {
            16
        } else {
            20
        }
        .max(dflash_min_state_slots);
        requested_state_slots
            .min(max_tiered_serving_slots)
            .max(dflash_min_state_slots)
    } else {
        requested_state_slots.max(dflash_min_state_slots)
    };
    let base_reserved = required_headroom.saturating_add(req_kv_bytes);
    let target_min_slots = if !auto_fit_mode {
        min_state_floor
    } else if dflash_reserve_bytes != 0 {
        dflash_min_state_slots
    } else if native_mtp {
        8.min(effective_requested_state_slots)
            .max(MIN_ACTIVE_STATE_SLOTS)
    } else {
        4.min(effective_requested_state_slots)
            .max(MIN_ACTIVE_STATE_SLOTS)
    };
    if available_for_pools
        < base_reserved.saturating_add(state_bytes.saturating_mul(target_min_slots))
    {
        return None;
    }
    let total_state_slots = clamp_state_slots(
        effective_requested_state_slots,
        available_for_pools,
        base_reserved,
        state_bytes,
    );
    if total_state_slots < target_min_slots {
        return None;
    }
    Some((total_state_slots, use_host_embed, planned_hot_per_layer))
}

/// Returns `true` when a tiered-capable MoE model fits 100% resident in `free_vram`
/// alongside the requested KV pool, state slots, and speculative/LoRA reserves.
///
/// When this returns `false` (e.g. a 35B-A3B model on a 16 GiB GPU or 80B Flash-Next
/// on 1–2× 24 GiB GPUs), the planner selects tiered `HotExpertCache` + `HostExpertStore`
/// instead of OOMing.
#[cfg(any(test, feature = "cuda"))]
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_resident_moe_fits(
    cfg: &ModelConfig,
    tp_size: usize,
    free_vram: usize,
    resident_raw_est_weight_bytes: usize,
    staging_bytes: usize,
    marlin_ws_bytes: usize,
    archive_has_vision: bool,
    kv_policy: KvFormatPolicy,
    supports_fp8_kv: bool,
    pages: usize,
    requested_state_slots: usize,
    native_mtp: bool,
    mtp_experts_w4: bool,
    dflash_reserve_bytes: usize,
    dflash_min_state_slots: usize,
    lora_reserve: LoraCapacityReserve,
    auto_fit_mode: bool,
) -> bool {
    plan_resident_moe_fits_with_mtp_weights(
        cfg,
        tp_size,
        free_vram,
        resident_raw_est_weight_bytes,
        staging_bytes,
        marlin_ws_bytes,
        archive_has_vision,
        kv_policy,
        supports_fp8_kv,
        pages,
        requested_state_slots,
        native_mtp,
        mtp_experts_w4,
        None,
        dflash_reserve_bytes,
        dflash_min_state_slots,
        lora_reserve,
        auto_fit_mode,
    )
}

#[cfg(any(test, feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_resident_moe_fits_with_mtp_weights(
    cfg: &ModelConfig,
    tp_size: usize,
    free_vram: usize,
    resident_raw_est_weight_bytes: usize,
    staging_bytes: usize,
    marlin_ws_bytes: usize,
    archive_has_vision: bool,
    kv_policy: KvFormatPolicy,
    supports_fp8_kv: bool,
    pages: usize,
    requested_state_slots: usize,
    native_mtp: bool,
    mtp_experts_w4: bool,
    mtp_weight_base_bytes: Option<usize>,
    dflash_reserve_bytes: usize,
    dflash_min_state_slots: usize,
    lora_reserve: LoraCapacityReserve,
    auto_fit_mode: bool,
) -> bool {
    if !cfg.supports_tiered_moe() {
        return true;
    }
    let resident_cfg = cfg.with_tiered_moe_override(false);
    evaluate_serving_kv_candidate_budget_with_mtp_weights(
        &resident_cfg,
        tp_size,
        kv_policy,
        supports_fp8_kv,
        pages,
        resident_raw_est_weight_bytes,
        staging_bytes,
        marlin_ws_bytes,
        free_vram,
        requested_state_slots,
        native_mtp,
        mtp_experts_w4,
        mtp_weight_base_bytes,
        archive_has_vision,
        dflash_reserve_bytes,
        dflash_min_state_slots,
        lora_reserve,
        auto_fit_mode,
    )
    .is_some()
}

/// Expands an already-fitted serving KV pool beyond single-request `base_pages` into surplus
/// VRAM (up to `min(base_pages * 4, MAX_SERVING_EXPANDED_KV_PAGES)` in 64-page increments)
/// so multi-worker serving (especially `TP=2` with abundant free VRAM per rank) caches many
/// concurrent long-context sessions instead of thrashing a 1-sequence pool.
///
/// Guarantees:
/// - Never expands when `base_slots < requested_state_slots` (so tight 24 GiB hybrid models
///   never trade live GDN concurrency slots for a marginal KV increase above `max_model_len`).
/// - Never shrinks `estimated_state_slots` below `base_slots`.
/// - Never flips `host_embed_offload` from `false` to `true` (`host_embed == base_host_embed`).
/// - Only probes `eval_candidate` in strict `auto_mode = true` so full vision, CUDA-graph,
///   and allocator headroom remain preserved.
#[cfg(any(test, feature = "cuda"))]
pub(super) fn expand_serving_kv_pool_pages<F>(
    base_pages: usize,
    base_slots: usize,
    requested_state_slots: usize,
    base_host_embed: bool,
    mut eval_candidate: F,
) -> (usize, usize, bool)
where
    F: FnMut(usize) -> Option<(usize, bool, usize)>,
{
    if base_slots < requested_state_slots {
        return (base_pages, base_slots, base_host_embed);
    }
    let max_pages = base_pages
        .saturating_mul(4)
        .min(MAX_SERVING_EXPANDED_KV_PAGES)
        & !63;
    if max_pages <= base_pages {
        return (base_pages, base_slots, base_host_embed);
    }
    let base_step = base_pages / 64;
    let max_step = max_pages / 64;
    if max_step <= base_step {
        return (base_pages, base_slots, base_host_embed);
    }
    let mut lo = base_step;
    let mut hi = max_step;
    let mut best = (base_pages, base_slots, base_host_embed);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let candidate_pages = mid * 64;
        if let Some((slots, host_embed, _)) = eval_candidate(candidate_pages)
            && slots >= base_slots
            && host_embed == base_host_embed
        {
            best = (candidate_pages, slots, host_embed);
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    best
}
