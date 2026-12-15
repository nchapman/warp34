//! Native single-layer dense & MoE Qwen3.5 / Qwen3.6 MTP (`Qwen3_5MTP` + `Qwen3_5MoeMTP`),
//! using the target stream and shared vocabulary weights.
//!
//! Donor: vLLM qwen3_5_mtp.py and llm_base_proposer.py. At MTP position p,
//! the inputs are target FINAL-normalized `hidden[p]` and `token[p+1]`, NOT
//! `hidden[p-1]` and `token[p]`. Positions stay p when input IDs shift left.
//! Ingest prompt pairs up to p-1, then propose with `hidden[p]` and the target's
//! newly sampled anchor `token[p+1]`. The output predicts `token[p+2]`. Later
//! steps feed the previous MTP final-normalized hidden and sampled draft,
//! increasing position by one. No target GDN state is touched.
//!
//! This is a single-sequence eager component. All rows use FP16; FC is
//! replicated (algebraically the donor's column-shard + gather), attention
//! and dense/MoE FFN are TP-sharded. Vocabulary storage is borrowed, never copied.
//! TP2 callers must run both ranks concurrently with the same collective order.
use crate::cache::{KvFormatPolicy, KvPool};
use crate::cuda::{CudaGraph, DeviceArena, DeviceBuffer, Result, Tp2Collectives};
use crate::loader::{ModelConfig, SafetensorsArchive};
use crate::model::{
    FfnBlockWeights, FinalResidual, FullAttentionLayerWeights, LayerResidual, LinearProj,
    MARLIN_TILE_K_W4, MARLIN_TILE_N, Qwen3_5ModelRank, RawLinearHost, load_hc_block_weights,
    load_moe_layer_weights, load_qsa_indexer_weights, loader_err,
};
use std::path::Path;
use warp34_kernels::ffi::{self, WARP34_KV_NAMESPACE_MTP_FULL_ATTN};

mod batched;
mod propose;

pub(crate) use batched::MtpIngestSlice;

/// Alignment/padding margin (`16 MiB`) added to archive-estimated MTP weight bytes.
const MTP_WEIGHT_ARENA_ARCHIVE_MARGIN_BYTES: usize = 16 * 1024 * 1024;
/// Rounding quantum (`2 MiB`) for archive-estimated MTP weight arena capacity.
const MTP_WEIGHT_ARENA_ALIGNMENT_BYTES: usize = 2 * 1024 * 1024;
/// Minimum archive-estimated MTP weight arena allocation (`32 MiB`) for tiny synthetic models.
const MIN_MTP_WEIGHT_ARENA_BYTES: usize = 32 * 1024 * 1024;

// Analytical fallback used by pre-placement dense admission and tests without an MTP archive.
fn weight_arena_bytes(c: &ModelConfig, tp: usize, capacity: usize, ffn: usize) -> usize {
    let h = c.hidden_size;
    let q = c.num_attention_heads * c.head_dim;
    let local_kv = c.local_kv_heads(tp) * c.head_dim;
    let hc = if c.uses_hyper_connection() {
        c.hc_count.max(1)
    } else {
        1
    };
    (2 * (2 * h * h
        + 2 * q * h / tp
        + 2 * local_kv * h
        + h * q / tp
        + (5 + hc) * h
        + 2 * c.head_dim))
        .saturating_add(ffn)
        .saturating_add(capacity.div_ceil(16).saturating_mul(4))
        .saturating_add(32 * 1024 * 1024)
}

fn mtp_fused_row_siblings(base_name: &str) -> Option<(&str, &'static [&'static str])> {
    for (suffix, group) in [
        (".self_attn.q_proj", &["q_proj", "k_proj", "v_proj"][..]),
        (".self_attn.k_proj", &["q_proj", "k_proj", "v_proj"][..]),
        (".self_attn.v_proj", &["q_proj", "k_proj", "v_proj"][..]),
        (".mlp.gate_proj", &["gate_proj", "up_proj"][..]),
        (".mlp.up_proj", &["gate_proj", "up_proj"][..]),
        (".shared_expert.gate_proj", &["gate_proj", "up_proj"][..]),
        (".shared_expert.up_proj", &["gate_proj", "up_proj"][..]),
    ] {
        if base_name.ends_with(suffix) {
            let stem_end = base_name.rfind('.').unwrap_or(base_name.len());
            return Some((&base_name[..stem_end], group));
        }
    }
    None
}

/// Estimates per-rank MTP `weight_arena` raw tensor bytes (excluding page table and arena margin)
/// directly from `archive`, accounting for quantized weight packing, Marlin fallback dequantization,
/// and TP/KV-head sharding. Returns `None` if `archive` contains no `mtp.*` tensors.
pub(crate) fn estimate_mtp_weight_base_bytes_from_archive(
    c: &ModelConfig,
    archive: &SafetensorsArchive,
    tp: usize,
    is_tiered_moe_mtp: bool,
    mapped_mtp_experts: bool,
) -> Option<usize> {
    let tp = tp.max(1);
    let bits = c.quant.bits();
    let pack_factor = if bits == 8 { 4usize } else { 8usize };
    let mut found_mtp = false;
    let mut per_rank_bytes = 0usize;

    for (name, info) in archive.iter_entries() {
        if !(name.starts_with("mtp.") || name.contains(".mtp.")) {
            continue;
        }
        found_mtp = true;
        if name.ends_with(".g_idx")
            || name.ends_with(".weight_g_idx")
            || name.ends_with(".weight_shape")
            || (name.ends_with(".qzeros") && !c.quant.expects_zero_points())
            || ((is_tiered_moe_mtp || mapped_mtp_experts) && name.contains(".experts."))
        {
            continue;
        }
        let is_kv_proj = name.contains(".self_attn.k_proj.") || name.contains(".self_attn.v_proj.");
        let is_replicated = name.starts_with("mtp.fc.")
            || name.contains(".mtp.fc.")
            || name.starts_with("mtp.fc_embedding.")
            || name.contains(".mtp.fc_embedding.")
            || name.starts_with("mtp.fc_hidden.")
            || name.contains(".mtp.fc_hidden.")
            || name.contains("norm.")
            || name.contains("hyper_connection")
            || name.contains(".indexer.")
            || name.ends_with(".mlp.gate.weight")
            || name.ends_with(".mlp.gate.weight_packed")
            || name.ends_with(".mlp.gate.weight_scale")
            || name.ends_with(".mlp.gate.weight_zero_point")
            || name.ends_with(".mlp.gate.qweight")
            || name.ends_with(".mlp.gate.scales")
            || name.ends_with(".mlp.gate.qzeros")
            || name.contains(".shared_expert_gate.");
        let is_col_sharded = name.contains(".o_proj.") || name.contains(".down_proj.");

        let raw_gpu_bytes = match info.dtype.as_str() {
            "F16" | "BF16" => {
                let mut elems = info.num_elems();
                if c.uses_hyper_connection()
                    && name.ends_with(".hc_norm.weight")
                    && elems == c.hidden_size
                {
                    elems = elems.saturating_mul(c.hc_count.max(1));
                }
                elems.saturating_mul(2)
            }
            "F32" => info.num_elems().saturating_mul(2),
            "I32" | "U32" => {
                let is_expert = name.contains(".experts.");
                if info.shape.len() == 2
                    && (name.ends_with(".weight_packed") || name.ends_with(".qweight"))
                {
                    let base_name = name
                        .trim_end_matches(".weight_packed")
                        .trim_end_matches(".qweight");
                    let dequant_check = c.quant.for_linear(base_name).map(|t_quant| {
                        let t_bits = t_quant.bits();
                        let t_pf = match t_bits {
                            2 => 16usize,
                            8 => 4usize,
                            _ => pack_factor,
                        };
                        let (n, k) = if t_quant.is_awq_packing() && name.ends_with(".qweight") {
                            (info.shape[1] * 8, info.shape[0])
                        } else if name.ends_with(".qweight") {
                            (info.shape[1], info.shape[0] * t_pf)
                        } else {
                            (info.shape[0], info.shape[1] * t_pf)
                        };
                        let (local_n, local_k) = if is_replicated {
                            (n, k)
                        } else if is_kv_proj {
                            (
                                n.saturating_mul(c.local_kv_heads(tp))
                                    .div_ceil(c.num_key_value_heads.max(1)),
                                k,
                            )
                        } else if is_col_sharded {
                            (n, k.div_ceil(tp))
                        } else {
                            (n.div_ceil(tp), k)
                        };
                        let marlin_ok = (local_n % 64 == 0 && local_k % 128 == 0)
                            || (local_n % 128 == 0 && local_k % 64 == 0);
                        let gs = t_quant.group_size_or(local_k);
                        let gs_ok = (t_quant.is_channelwise() || matches!(gs, 32 | 64 | 128))
                            && (gs == 0 || local_k.is_multiple_of(gs));
                        if !marlin_ok || !gs_ok {
                            Some(n.saturating_mul(k).saturating_mul(2))
                        } else if !is_expert
                            && let Some((parent, group)) = mtp_fused_row_siblings(base_name)
                        {
                            let mut dequant_f16 = false;
                            let mut widen_w2_to_w4 = false;
                            for sib in group {
                                let sib_name = format!("{parent}.{sib}");
                                let sib_has_packed = archive
                                    .resolve_name(&format!("{sib_name}.weight_packed"))
                                    .is_some()
                                    || archive
                                        .resolve_name(&format!("{sib_name}.qweight"))
                                        .is_some();
                                let sib_has_f16 = archive
                                    .resolve_name(&format!("{sib_name}.weight"))
                                    .is_some();
                                if !sib_has_packed && sib_has_f16 {
                                    dequant_f16 = true;
                                    break;
                                }
                                let Ok(sib_quant) = c.quant.for_linear(&sib_name) else {
                                    dequant_f16 = true;
                                    break;
                                };
                                if sib_quant == t_quant {
                                    continue;
                                }
                                if matches!(t_bits, 2 | 4)
                                    && matches!(sib_quant.bits(), 2 | 4)
                                    && !t_quant.expects_zero_points()
                                    && !sib_quant.expects_zero_points()
                                    && sib_quant.group_size_or(local_k) == gs
                                {
                                    if t_bits == 2 && sib_quant.bits() == 4 {
                                        widen_w2_to_w4 = true;
                                    }
                                } else {
                                    dequant_f16 = true;
                                    break;
                                }
                            }
                            if dequant_f16 {
                                Some(n.saturating_mul(k).saturating_mul(2))
                            } else if widen_w2_to_w4 {
                                Some(n.saturating_mul(k) / 2)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    });
                    match dequant_check {
                        Ok(Some(bytes)) => bytes,
                        Ok(None) => info.len_bytes as usize,
                        Err(_) => (info.len_bytes as usize).saturating_mul(4),
                    }
                } else {
                    info.len_bytes as usize
                }
            }
            _ => info.len_bytes as usize,
        };

        let rank_bytes = if is_replicated {
            raw_gpu_bytes
        } else if is_kv_proj {
            raw_gpu_bytes
                .saturating_mul(c.local_kv_heads(tp))
                .div_ceil(c.num_key_value_heads.max(1))
        } else {
            raw_gpu_bytes.div_ceil(tp)
        };
        let aligned = rank_bytes.saturating_add(255) & !255;
        per_rank_bytes = per_rank_bytes.saturating_add(aligned);
    }

    found_mtp.then_some(per_rank_bytes)
}

/// Converts archive-estimated base weight bytes into the final MTP `DeviceArena` capacity
/// for `mtp_capacity` tokens (including `pages_dev`, margin, and `2 MiB` alignment).
pub(crate) fn finalize_mtp_weight_arena_bytes(base_bytes: usize, mtp_capacity: usize) -> usize {
    let pages_dev = mtp_capacity
        .div_ceil(16)
        .saturating_mul(4)
        .saturating_add(255)
        & !255;
    base_bytes
        .saturating_add(pages_dev)
        .saturating_add(MTP_WEIGHT_ARENA_ARCHIVE_MARGIN_BYTES)
        .div_ceil(MTP_WEIGHT_ARENA_ALIGNMENT_BYTES)
        .saturating_mul(MTP_WEIGHT_ARENA_ALIGNMENT_BYTES)
        .max(MIN_MTP_WEIGHT_ARENA_BYTES)
}

/// Estimates the full per-rank VRAM footprint of a resident MoE MTP predictor (weight arena,
/// draft KV + QSA indexer caches, scratch + batched propose arenas, metadata, and proposer IO).
pub(crate) fn mtp_resident_moe_total_bytes(
    c: &ModelConfig,
    tp: usize,
    capacity: usize,
    archive_weight_base_bytes: Option<usize>,
    experts_are_w4: bool,
) -> usize {
    let tp = tp.max(1);
    let pool = mtp_pool_capacity(capacity, tp, false);
    let pages = pool.div_ceil(16);
    let rows = capacity.min(256);
    let slots = MAX_MTP_BATCH_SLOTS;
    let h = c.hidden_size;
    let local_moe_i = c.moe_intermediate_size / tp;
    let local_sh_i = c.shared_expert_intermediate_size / tp;
    let weights_bytes = if let Some(base) = archive_weight_base_bytes {
        finalize_mtp_weight_arena_bytes(base, pool)
    } else {
        // Analytical fallback when no safetensors archive is available (e.g. unit tests):
        // W4A16 packed weights + g128 scales use ~9/16 bytes/element; FP16 uses 2 bytes/element.
        let routed_bytes = if experts_are_w4 {
            c.num_experts
                .saturating_mul(3)
                .saturating_mul(h)
                .saturating_mul(local_moe_i)
                .saturating_mul(9)
                / 16
        } else {
            c.num_experts
                .saturating_mul(3)
                .saturating_mul(h)
                .saturating_mul(local_moe_i)
                .saturating_mul(2)
        };
        let ffn = routed_bytes.saturating_add(
            2usize.saturating_mul(
                c.num_experts
                    .saturating_mul(h)
                    .saturating_add(3usize.saturating_mul(h).saturating_mul(local_sh_i))
                    .saturating_add(h),
            ),
        );
        let q = c.num_attention_heads.saturating_mul(c.head_dim);
        let local_kv = c.local_kv_heads(tp).saturating_mul(c.head_dim);
        let hc = if c.uses_hyper_connection() {
            c.hc_count.max(1)
        } else {
            1
        };
        let non_ffn = 2usize.saturating_mul(
            2usize
                .saturating_mul(h)
                .saturating_mul(h)
                .saturating_add(2usize.saturating_mul(q).saturating_mul(h) / tp)
                .saturating_add(2usize.saturating_mul(local_kv).saturating_mul(h))
                .saturating_add(h.saturating_mul(q) / tp)
                .saturating_add((5 + hc).saturating_mul(h))
                .saturating_add(2usize.saturating_mul(c.head_dim)),
        );
        finalize_mtp_weight_arena_bytes(non_ffn.saturating_add(ffn), pool)
    };
    let top_k = c.num_experts_per_tok;
    let ffn_elems = moe_row_elements(
        c.num_experts,
        top_k,
        top_k.saturating_mul(local_moe_i),
        local_sh_i,
        h,
    );
    let row = scratch_row_elements(c, tp, ffn_elems).saturating_mul(2);
    let hidden = c.hyper_hidden_size().saturating_mul(2);
    let logits = c.vocab_size.div_ceil(tp).saturating_mul(2);
    let mut page_bytes = 16usize
        .saturating_mul(c.local_kv_heads(tp))
        .saturating_mul(c.head_dim)
        .saturating_mul(4);
    let mut selection = 0usize;
    if c.uses_qsa() {
        let ratio = c.indexer_compress_ratio.max(1);
        page_bytes = page_bytes.saturating_add(
            (16usize
                .saturating_mul(c.indexer_head_dim.saturating_add(8))
                .saturating_add((16 / ratio).saturating_mul(c.indexer_head_dim)))
            .saturating_mul(2),
        );
        let groups = (c.indexer_budget / ratio).clamp(1, 512) + 1;
        selection = rows.saturating_mul(2 * groups + 2).saturating_mul(4);
    }
    let tap_rows = crate::proposer::plan_proposer_max_rows(
        false,
        crate::proposer::SpeculativeKind::Mtp,
        tp,
        capacity.div_ceil(16),
    );
    let proposer_io = tap_rows
        .saturating_add(rows)
        .saturating_add(1)
        .saturating_add(5 * slots)
        .saturating_mul(hidden)
        .saturating_add(4usize.saturating_mul(logits));
    [
        weights_bytes,
        pages.saturating_mul(page_bytes),
        selection,
        rows.saturating_mul(row)
            .saturating_add(logits)
            .saturating_add(MTP_SCRATCH_SLACK)
            .saturating_add(capacity.div_ceil(16).saturating_mul(4)),
        slots
            .saturating_mul(row.saturating_add(logits))
            .saturating_add(MTP_SCRATCH_SLACK),
        (rows + 1 + slots).saturating_mul(hidden),
        (BATCHED_MTP_META_I32_LEN + 3 * slots + 16 + 4) * 4,
        pages.max(1).saturating_mul(slots * 4),
        proposer_io,
    ]
    .into_iter()
    .fold(0usize, usize::saturating_add)
}

fn repack_staging_bytes(c: &ModelConfig, tp: usize) -> usize {
    (64 * 1024 * 1024).max(
        2 * (c.intermediate_size / tp).div_ceil(MARLIN_TILE_N)
            * MARLIN_TILE_N
            * c.hidden_size.div_ceil(MARLIN_TILE_K_W4)
            * MARLIN_TILE_K_W4
            * c.quant.bits()
            / 8,
    )
}

fn scratch_row_elements(c: &ModelConfig, tp: usize, ffn: usize) -> usize {
    let hc = if c.uses_hyper_connection() {
        c.hc_count.max(1)
    } else {
        1
    };
    (9 + 4 * hc) * c.hidden_size
        + c.hc_lowrank.max(1)
        + 3 * hc
        + 8 * c.num_attention_heads * c.head_dim / tp
        + 6 * c.local_kv_heads(tp) * c.head_dim
        + 2 * (c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim
        + ffn
}

/// Extra headroom for MTP scratch and propose arenas (`4.5 MiB`), covering
/// `op_paged_attn`'s 64-split long-context reduction workspace (`4.03 MiB` at `B=16`, `H=32`)
/// on both `TP=1` and `TP=2`.
const MTP_SCRATCH_SLACK: usize = 4 * 1024 * 1024 + 524288;

fn mtp_pool_capacity(capacity: usize, tp: usize, tiered: bool) -> usize {
    if (65536..262144).contains(&capacity) && !tiered && tp > 1 {
        262144
    } else if (65536..131072).contains(&capacity) && !tiered {
        131072
    } else {
        capacity
    }
}

fn nonresident_ffn_weight_bytes(c: &ModelConfig, tp: usize) -> usize {
    let h = c.hidden_size;
    2 * (c.num_experts * h + 3 * h * (c.shared_expert_intermediate_size / tp) + h)
        + 32 * 1024 * 1024
}

fn moe_row_elements(experts: usize, top_k: usize, routed: usize, shared: usize, h: usize) -> usize {
    experts + 4 * top_k + routed + 3 * shared + h + 64
}

// Only the draft layer's KV and QSA caches belong here. Target caches are
// already in target_pool_geometry; neither routed expert stack is in VRAM.
fn host_f16_serving_reserve(c: &ModelConfig, tp: usize, capacity: usize) -> usize {
    let pool = mtp_pool_capacity(capacity, tp, false);
    let pages = pool.div_ceil(16);
    let rows = capacity.min(256);
    let slots = MAX_MTP_BATCH_SLOTS;
    let top_k = c.num_experts_per_tok;
    let ffn = moe_row_elements(
        c.num_experts,
        top_k,
        top_k * (c.moe_intermediate_size / tp),
        c.shared_expert_intermediate_size / tp,
        c.hidden_size,
    );
    let row = scratch_row_elements(c, tp, ffn) * 2;
    let hidden = c.hyper_hidden_size() * 2;
    let logits = c.vocab_size.div_ceil(tp) * 2;
    let mut page_bytes = 16 * c.local_kv_heads(tp) * c.head_dim * 4;
    let mut selection = 0;
    if c.uses_qsa() {
        let ratio = c.indexer_compress_ratio.max(1);
        page_bytes += (16 * (c.indexer_head_dim + 8) + (16 / ratio) * c.indexer_head_dim) * 2;
        let groups = (c.indexer_budget / ratio).clamp(1, 512) + 1;
        selection = rows * (2 * groups + 2) * 4;
    }
    let propose_rows = if c.uses_hyper_connection() || c.uses_qsa() {
        1
    } else {
        slots
    };
    let tap_rows = crate::proposer::plan_proposer_max_rows(
        false,
        crate::proposer::SpeculativeKind::Mtp,
        tp,
        capacity.div_ceil(16),
    );
    let proposer_io = (tap_rows + rows + 1 + 5 * slots) * hidden + 4 * logits;
    let runtime = [
        pages.saturating_mul(page_bytes),
        rows * row + logits + MTP_SCRATCH_SLACK,
        capacity.div_ceil(16).saturating_mul(4),
        propose_rows * (row + logits) + MTP_SCRATCH_SLACK,
        (rows + 1 + slots) * hidden,
        (BATCHED_MTP_META_I32_LEN + 3 * slots + 16 + 4) * 4,
        pages.max(1).saturating_mul(slots * 4),
        proposer_io,
    ]
    .into_iter()
    .fold(0usize, usize::saturating_add);
    // QSA selection buffers overlap upload, but the ring is dropped before KV.
    weight_arena_bytes(c, tp, pool, nonresident_ffn_weight_bytes(c, tp))
        .saturating_add(selection)
        .saturating_add(runtime.max(2 * repack_staging_bytes(c, tp)))
}

/// Mandatory MTP draft reserve; quantized MoE retains its separate expert/cache contract.
pub(crate) fn mtp_serving_reserve(c: &ModelConfig, tp: usize, capacity: usize) -> usize {
    if c.uses_host_f16_experts() {
        return host_f16_serving_reserve(c, tp, capacity);
    }
    if c.num_experts > 0 || c.uses_qsa() {
        return 0;
    }
    let pages = capacity.div_ceil(16);
    let rows = capacity.min(256);
    let hc = if c.uses_hyper_connection() {
        c.hc_count.max(1)
    } else {
        1
    };
    let row = scratch_row_elements(c, tp, 3 * (c.intermediate_size / tp));
    let logits = c.vocab_size.div_ceil(tp) * 2;
    // Proposer IO: final-hidden tap, shifted rows, tail, four verify logits,
    // and per-slot tail + four captured verify rows (maximum supported MTP-3).
    // Using the tap row ceiling also bounds the proposer's staging row count.
    let tap_rows = capacity.min(crate::dflash::DFLASH2_MAX_BATCH_ROWS);
    let proposer_io =
        (2 * tap_rows + 1 + MAX_MTP_BATCH_SLOTS * 5) * c.hyper_hidden_size() * 2 + 4 * logits;
    // Capacity originates in --kv-pages. Saturate its products and the total so
    // impossible requests fail admission rather than wrapping to a small reserve.
    let kv_bytes = pages
        .saturating_mul(16)
        .saturating_mul(c.local_kv_heads(tp))
        .saturating_mul(c.head_dim)
        .saturating_mul(4);
    [
        proposer_io,
        weight_arena_bytes(
            c,
            tp,
            capacity,
            6 * c.hidden_size * (c.intermediate_size / tp),
        ),
        repack_staging_bytes(c, tp),
        kv_bytes,
        (rows + 1) * row * 2,
        2 * logits,
        2 * MTP_SCRATCH_SLACK,
        pages.saturating_mul(4),
        (rows + 1) * hc * c.hidden_size * 2,
        16 * 4,
        4 * 4,
    ]
    .into_iter()
    .fold(0usize, usize::saturating_add)
}

/// Target GDN state-slot budget for native MTP serving.
///
/// Single-sequence serving keeps the existing 8-slot pool (`3` private + `1` locked
/// radix checkpoint + `3` MTP-3 verify extras + `1` spare). Multi-sequence serving
/// budgets `3` private + `1` locked checkpoint per active sequence, batched MTP
/// verification extras (`2 * k` at `B = 2`, `min(B, 4) * min(k, 1)` at `B >= 3`),
/// plus `1` cached radix checkpoint per sequence for burst/multi-turn reuse.
pub(crate) fn serving_state_slots(max_num_seqs: usize, mtp_k: usize) -> crate::cuda::Result<usize> {
    if max_num_seqs == 0 {
        return Err(crate::model::loader_err(
            "serving max_num_seqs must be nonzero and fit four state slots per sequence",
        ));
    }
    let k = mtp_k.clamp(1, 3);
    if max_num_seqs == 1 {
        return Ok((4 + k).max(8));
    }
    let active_and_cached = max_num_seqs.checked_mul(5).ok_or_else(|| {
        crate::model::loader_err(
            "serving max_num_seqs must be nonzero and fit four state slots per sequence",
        )
    })?;
    let verify_extras = if max_num_seqs == 2 {
        2 * k
    } else if max_num_seqs <= 4 {
        max_num_seqs.min(4) * k.min(1)
    } else {
        max_num_seqs * k
    };
    active_and_cached.checked_add(verify_extras).ok_or_else(|| {
        crate::model::loader_err(
            "serving max_num_seqs must be nonzero and fit four state slots per sequence",
        )
    })
}

/// Double-buffered H2D staging capacity (`32` experts) for the single-layer `MTP` MoE workspace.
const MTP_MOE_STAGE_CAPACITY: usize = 32;

/// Minimum batch token capacity (`64` rows) allocated for the `MTP` tiered-MoE workspace.
const MTP_MOE_MIN_WORKSPACE_BATCH_ROWS: usize = 64;

/// Group size (`64`, `0.5625 B/weight`) used when online-quantizing a `DenseF16` `target.lm_head`
/// into a private `MarlinW4A16` (`U4B8`) proposal head for `MTP` (`vLLM` PR #59973
/// `vllm/model_executor/layers/quantization/online/lm_head.py`: `quantized_lm_head_copy`).
pub(crate) const MTP_DRAFT_LM_HEAD_GROUP_SIZE: usize = 64;

/// Alignment slack (`4 KiB`) added to the `MTP` `draft_lm_head` `DeviceArena` for 256-byte
/// aligned `b_q_weight` and `b_scales` sub-allocations.
pub(crate) const MTP_DRAFT_LM_HEAD_ARENA_SLACK_BYTES: usize = 4 * 1024;

/// Minimum free VRAM (`256 MiB`) that must remain after allocating all `MTP` weights, hot
/// experts, KV pool, scratch arenas, and the quantized `draft_lm_head` copy.
pub(crate) const MTP_DRAFT_LM_HEAD_POST_HEADROOM_BYTES: usize = 256 * 1024 * 1024;

/// Pure hardware-aware planner for an online-quantized `MarlinW4A16` copy of `target.lm_head`
/// (`vLLM` PR #59973 `quantized_lm_head_copy`).
///
/// Returns `Some((qweight_bytes, scales_bytes, arena_bytes))` when:
/// 1. `target_lm_head` is unquantized `LinearProj::DenseF16 { size_n, size_k, .. }`
///    (already-quantized `MarlinW4A16` / `MarlinW8A16` heads are shared at `0 B` extra VRAM),
/// 2. `(size_n, size_k)` satisfies Marlin's `U4B8` `group_size = 64` tile alignment
///    (`size_n % 64 == 0 && size_k % 128 == 0`), and
/// 3. `free_vram_after_mtp_init >= arena_bytes + MTP_DRAFT_LM_HEAD_POST_HEADROOM_BYTES`.
pub(crate) fn plan_mtp_draft_lm_head_bytes(
    target_lm_head: &LinearProj,
    free_vram_after_mtp_init: usize,
) -> Option<(usize, usize, usize)> {
    let LinearProj::DenseF16 { size_n, size_k, .. } = *target_lm_head.without_lora() else {
        return None;
    };
    if size_n == 0
        || size_k == 0
        || !size_n.is_multiple_of(64)
        || !size_k.is_multiple_of(128)
        || !size_k.is_multiple_of(MTP_DRAFT_LM_HEAD_GROUP_SIZE)
    {
        return None;
    }
    let qweight_bytes = (size_n / 2).checked_mul(size_k)?;
    let scales_bytes = size_n
        .checked_mul(size_k / MTP_DRAFT_LM_HEAD_GROUP_SIZE)?
        .checked_mul(2)?;
    let arena_bytes = qweight_bytes
        .checked_add(scales_bytes)?
        .checked_add(MTP_DRAFT_LM_HEAD_ARENA_SLACK_BYTES)?;
    let required_vram = arena_bytes.checked_add(MTP_DRAFT_LM_HEAD_POST_HEADROOM_BYTES)?;
    if free_vram_after_mtp_init >= required_vram {
        Some((qweight_bytes, scales_bytes, arena_bytes))
    } else {
        None
    }
}

/// Validate before slicing weights: both dense (`Qwen3_5MTP`) and MoE (`Qwen3_5MoeMTP`) geometries are checked explicitly.
pub fn validate_geometry(c: &ModelConfig, rank: usize, tp: usize) -> Result<()> {
    let ffn_ok = if c.num_experts == 0 {
        c.intermediate_size > 0 && c.intermediate_size.is_multiple_of(tp)
    } else {
        c.num_experts <= 512
            && c.num_experts_per_tok > 0
            && c.num_experts_per_tok <= 16
            && c.num_experts_per_tok <= c.num_experts
            && c.moe_intermediate_size > 0
            && (if c.uses_tiered_moe() {
                c.num_experts.is_multiple_of(tp) && c.moe_intermediate_size.is_multiple_of(8)
            } else {
                c.moe_intermediate_size.is_multiple_of(tp)
            })
            && c.shared_expert_intermediate_size.is_multiple_of(tp)
    };
    if !matches!(tp, 1 | 2 | 4)
        || rank >= tp
        || !ffn_ok
        || c.mtp_num_hidden_layers != 1
        || !c.attn_output_gate
        || c.hidden_size == 0
        || !matches!(c.head_dim, 128 | 256)
        || c.rotary_dim > c.head_dim
        || !c.rotary_dim.is_multiple_of(2)
        || c.vocab_size == 0
        || c.num_key_value_heads == 0
        || c.num_attention_heads == 0
        || !c.hidden_size.is_multiple_of(tp)
        || !c.num_attention_heads.is_multiple_of(tp)
        || !c.kv_heads_compatible_with_tp(tp)
        || !c.vocab_size.is_multiple_of(tp)
        || !(c.num_attention_heads / tp).is_multiple_of(c.local_kv_heads(tp))
    {
        return Err(loader_err("unsupported MTP TP geometry"));
    }
    Ok(())
}

pub const MAX_MTP_BATCH_SLOTS: usize = 16;
pub const MAX_PROPOSER_BATCH_SLOTS: usize = 16;
pub(crate) const BATCHED_MTP_META_I32_LEN: usize =
    10 * MAX_MTP_BATCH_SLOTS + (MAX_MTP_BATCH_SLOTS + 1);

pub(crate) struct BatchedMtpProposeIo {
    pub(crate) graphs: Vec<((usize, usize, bool), CudaGraph)>,
    pub(crate) meta_dev: DeviceBuffer,
    pub(crate) out_ids_dev: DeviceBuffer,
    pub(crate) hidden_dev: DeviceBuffer,
    pub(crate) block_tables_dev: DeviceBuffer,
    pub(crate) cached_slots: Vec<usize>,
}

struct MtpGraphIo {
    propose_graphs: [Option<(usize, bool, CudaGraph)>; MAX_MTP_BATCH_SLOTS],
    batched: BatchedMtpProposeIo,
    propose_arena: DeviceArena,
    meta_dev: DeviceBuffer,
    out_ids_dev: DeviceBuffer,
}

enum MtpInputFusion {
    ConcatLinear {
        fc: LinearProj,
    },
    DualStreamBroadcast {
        fc_embedding: LinearProj,
        fc_hidden: LinearProj,
    },
}

struct MtpQsaWorkspace {
    qsa_sel_phys_buf: DeviceBuffer,
    qsa_sel_log_buf: DeviceBuffer,
    qsa_num_sel_buf: DeviceBuffer,
    qsa_seq_pos_buf: DeviceBuffer,
    skip_topk: bool,
    step0_page_idx: usize,
}

/// Owns only predictor weights and predictor KV. Pass the same target rank to
/// each operation; it is not borrowed across calls, allowing target verification
/// between rounds. The target must remain loaded (and its config unchanged).
pub struct Qwen3_5MtpRank {
    pub use_cuda_graph: bool,
    target_embedding: u64,
    hidden_size: usize,
    capacity: usize,
    total_capacity: usize,
    graph_io: MtpGraphIo,
    _weights: DeviceArena,
    scratch: DeviceArena,
    kv: KvPool,
    all_pages: Vec<i32>,
    all_pages_dev: u64,
    pages: Vec<i32>,
    pages_dev: u64,
    len: usize,
    committed: usize,
    active_slot: usize,
    active_batch_slots: usize,
    slot_page_offsets: [usize; MAX_MTP_BATCH_SLOTS + 1],
    batch_mode: bool,
    slot_state: [(usize, usize); MAX_MTP_BATCH_SLOTS],
    input_fusion: MtpInputFusion,
    residual: LayerResidual,
    final_residual: FinalResidual,
    fa: FullAttentionLayerWeights,
    ffn: FfnBlockWeights,
    norms: [u64; 2],
    tiered_moe: Option<crate::moe_offload::LayerTieredMoe>,
    qsa: Option<MtpQsaWorkspace>,
    _draft_lm_head_arena: Option<DeviceArena>,
    draft_lm_head: Option<LinearProj>,
    /// Recurrent proposal input: final-normalized for single-stream residuals,
    /// or the uncollapsed multi-stream residual for HyperConnection fusion.
    pub hidden: DeviceBuffer,
    /// Contiguous outputs of the last forward; only batch_hidden_rows rows are live.
    pub batch_hidden: DeviceBuffer,
    pub batch_hidden_rows: usize,
    max_batch_rows: usize,
}
pub(crate) fn load_mtp_linear_rows(
    archive: &SafetensorsArchive,
    quant: &crate::loader::QuantScheme,
    name: &str,
    full_n: usize,
    k: usize,
    row_start: usize,
    row_end: usize,
) -> Result<RawLinearHost> {
    let pfx_key = format!("mtp.{name}");
    let (raw, actual_full_n) =
        RawLinearHost::load_row_shard_with_full_n(archive, &pfx_key, quant, row_start, row_end)?;
    if actual_full_n == full_n && raw.dims() == (row_end - row_start, k) {
        Ok(raw)
    } else {
        Err(crate::cuda::CudaError::with_detail(
            -301,
            "MTP requires correctly shaped weights",
            format!(
                "mtp.{name} has full_n={actual_full_n} shard dims {:?}, expected ({}, {k}) from full ({full_n}, {k})",
                raw.dims(),
                row_end - row_start
            ),
        ))
    }
}

impl Qwen3_5MtpRank {
    fn concat_fc(&self) -> Result<&LinearProj> {
        match &self.input_fusion {
            MtpInputFusion::ConcatLinear { fc } => Ok(fc),
            MtpInputFusion::DualStreamBroadcast { .. } => {
                Err(loader_err("MTP concat fusion required"))
            }
        }
    }

    /// Returns the online-quantized `MarlinW4A16` `draft_lm_head` copy when enabled, or
    /// falls back to borrowing `target.lm_head` (`vLLM` PR #59973 `quantized_lm_head_copy`).
    #[inline]
    pub(crate) fn lm_head<'a>(&'a self, target: &'a Qwen3_5ModelRank) -> Result<&'a LinearProj> {
        self.draft_lm_head
            .as_ref()
            .or(target.lm_head.as_ref())
            .ok_or_else(|| loader_err("target checkpoint has no lm_head"))
    }

    /// Returns `true` when this `MTP` rank owns an online-quantized `MarlinW4A16` copy of `target.lm_head`.
    pub fn has_quantized_draft_lm_head(&self) -> bool {
        self.draft_lm_head.is_some()
    }

    fn clear_all_propose_graphs(&mut self) {
        self.graph_io.propose_graphs = std::array::from_fn(|_| None);
        self.graph_io.batched.graphs.clear();
        self.graph_io.batched.cached_slots.clear();
    }

    /// Temporarily detaches the online-quantized `draft_lm_head` (falling back to `target.lm_head`)
    /// and invalidates any captured `propose_graphs`.
    pub fn take_quantized_draft_lm_head(&mut self) -> Option<LinearProj> {
        self.clear_all_propose_graphs();
        self.draft_lm_head.take()
    }

    /// Restores a previously detached `draft_lm_head` and invalidates any captured `propose_graphs`.
    pub fn restore_quantized_draft_lm_head(&mut self, head: Option<LinearProj>) {
        self.clear_all_propose_graphs();
        self.draft_lm_head = head;
    }

    /// Returns true if this MTP rank supports batched multi-slot CUDA Graph capture
    /// (every resident MTP rank, including Qwen4 HC + QSA).
    pub fn supports_cuda_graph(&self) -> bool {
        self.tiered_moe.is_none()
    }

    /// Returns true if single-request `propose()` can use the specialized single-stream
    /// `ConcatLinear` + non-QSA graph helper instead of `forward_inner_with_device_step`.
    pub(super) fn supports_single_stream_graph(&self) -> bool {
        matches!(self.input_fusion, MtpInputFusion::ConcatLinear { .. })
            && !self.final_residual.is_hyper_connection()
            && self.qsa.is_none()
            && self.tiered_moe.is_none()
    }

    /// Single-request `propose()` supports CUDA Graph capture on every resident MTP rank
    /// (including Qwen4 HC + QSA).
    pub fn supports_single_propose_cuda_graph(&self) -> bool {
        self.tiered_moe.is_none()
    }

    #[allow(clippy::cognitive_complexity)]
    pub fn load(target: &Qwen3_5ModelRank, dir: &Path, capacity: usize) -> Result<Self> {
        let c = &target.cfg;
        validate_geometry(c, target.rank, target.tp_size)?;
        if capacity == 0 || capacity > i32::MAX as usize - 16 {
            return Err(loader_err("invalid MTP capacity"));
        }
        target.device.make_current()?;
        let mut archive =
            SafetensorsArchive::open(dir).map_err(|_| loader_err("open MTP archive"))?;
        if archive.resolve_name("mtp.norm.weight").is_none()
            && archive
                .resolve_name("mtp.hyper_connection_mixer.hc_norm.weight")
                .is_none()
        {
            let compact_dir = dir.join("runtime/mtp-int4-g32");
            if compact_dir.is_dir() {
                archive = SafetensorsArchive::open(&compact_dir)
                    .map_err(|_| loader_err("open compact MTP archive"))?;
            }
        }
        let r = target.rank;
        let tp = target.tp_size;
        let h = c.hidden_size;
        let q = c.num_attention_heads * c.head_dim;
        let kv = c.num_key_value_heads * c.head_dim;
        let local_kv = c.local_kv_heads(tp) * c.head_dim;
        let kv_shard_idx = c.kv_head_shard_index(r, tp);
        let i = c.intermediate_size;
        let uses_hc = c.uses_hyper_connection();
        let hc_count = if uses_hc { c.hc_count.max(1) } else { 1 };
        let mtp_row_elems = hc_count * h;
        let is_moe_mtp = c.num_experts > 0
            && (archive
                .resolve_name("mtp.layers.0.mlp.gate.weight")
                .is_some()
                || archive
                    .resolve_name("mtp.layers.0.mlp.gate.qweight")
                    .is_some()
                || archive
                    .resolve_name("mtp.layers.0.mlp.gate.weight_packed")
                    .is_some());
        let is_tiered_moe_mtp = uses_hc
            && c.uses_tiered_moe()
            && is_moe_mtp
            && (archive
                .resolve_name("mtp.layers.0.mlp.experts.0.gate_proj.qweight")
                .is_some()
                || archive
                    .resolve_name("mtp.layers.0.mlp.experts.0.gate_proj.weight_packed")
                    .is_some());
        let mapped_mtp_experts = is_moe_mtp && c.uses_host_f16_experts();
        let ffn_weight_bytes = if is_tiered_moe_mtp || mapped_mtp_experts {
            nonresident_ffn_weight_bytes(c, tp)
        } else if is_moe_mtp {
            let local_moe_i = c.moe_intermediate_size / tp;
            let local_sh_i = c.shared_expert_intermediate_size / tp;
            let experts_are_w4 = c.quant.bits() == 4
                && (archive
                    .resolve_name("mtp.layers.0.mlp.experts.0.gate_proj.qweight")
                    .is_some()
                    || archive
                        .resolve_name("mtp.layers.0.mlp.experts.0.gate_proj.weight_packed")
                        .is_some());
            let expert_elem_bytes = if experts_are_w4 { 1usize } else { 2usize };
            c.num_experts * 3 * h * local_moe_i * expert_elem_bytes
                + 2 * (c.num_experts * h + 3 * h * local_sh_i + h)
                + 16 * 1024 * 1024
        } else {
            2 * 3 * h * (i / tp)
        };
        let mtp_capacity = mtp_pool_capacity(capacity, tp, is_tiered_moe_mtp);
        let bytes = estimate_mtp_weight_base_bytes_from_archive(
            c,
            &archive,
            tp,
            is_tiered_moe_mtp,
            mapped_mtp_experts,
        )
        .map_or_else(
            || weight_arena_bytes(c, tp, mtp_capacity, ffn_weight_bytes),
            |base| finalize_mtp_weight_arena_bytes(base, mtp_capacity),
        );
        let mut weights =
            DeviceArena::new_on_stream(target.device.device_id, bytes, &target.stream)?;
        let staging_bytes = repack_staging_bytes(c, tp);
        let mut upload_ring = crate::cuda::PinnedUploadRing::new(
            target.device.device_id,
            staging_bytes,
            &target.stream,
        )?;
        let load = |name: &str, n: usize, k: usize| -> Result<RawLinearHost> {
            let raw = RawLinearHost::load(&archive, &format!("mtp.{name}"), &c.quant)?;
            if raw.dims() == (n, k) {
                Ok(raw)
            } else {
                Err(crate::cuda::CudaError::with_detail(
                    -301,
                    "MTP requires correctly shaped weights",
                    format!("mtp.{name} has dims {:?}, expected ({n}, {k})", raw.dims()),
                ))
            }
        };
        let load_rows = |name: &str,
                         full_n: usize,
                         k: usize,
                         row_start: usize,
                         row_end: usize|
         -> Result<RawLinearHost> {
            load_mtp_linear_rows(&archive, &c.quant, name, full_n, k, row_start, row_end)
        };
        let input_fusion = if uses_hc {
            MtpInputFusion::DualStreamBroadcast {
                fc_embedding: load("fc_embedding", h, h)?.upload_pipelined(
                    &mut weights,
                    &target.stream,
                    &mut upload_ring,
                )?,
                fc_hidden: load("fc_hidden", h, h)?.upload_pipelined(
                    &mut weights,
                    &target.stream,
                    &mut upload_ring,
                )?,
            }
        } else {
            MtpInputFusion::ConcatLinear {
                fc: load("fc", h, 2 * h)?.upload_pipelined(
                    &mut weights,
                    &target.stream,
                    &mut upload_ring,
                )?,
            }
        };
        let qs = load_rows(
            "layers.0.self_attn.q_proj",
            2 * q,
            h,
            r * 2 * q / tp,
            (r + 1) * 2 * q / tp,
        )?;
        let ks = load_rows(
            "layers.0.self_attn.k_proj",
            kv,
            h,
            kv_shard_idx * local_kv,
            (kv_shard_idx + 1) * local_kv,
        )?;
        let vs = load_rows(
            "layers.0.self_attn.v_proj",
            kv,
            h,
            kv_shard_idx * local_kv,
            (kv_shard_idx + 1) * local_kv,
        )?;
        let qkv_proj = RawLinearHost::concat_rows(&[qs, ks, vs])?.upload_pipelined(
            &mut weights,
            &target.stream,
            &mut upload_ring,
        )?;
        let o_proj = load("layers.0.self_attn.o_proj", h, q)?
            .into_slice_cols(r * q / tp, (r + 1) * q / tp)?
            .upload_pipelined(&mut weights, &target.stream, &mut upload_ring)?;
        let ffn = if is_moe_mtp {
            FfnBlockWeights::Moe(Box::new(load_moe_layer_weights(
                &archive,
                c,
                is_tiered_moe_mtp.then_some(c.num_hidden_layers),
                "mtp.layers.0",
                [r, tp],
                &mut weights,
                (&target.stream, &mut upload_ring),
            )?))
        } else {
            let gs = load_rows("layers.0.mlp.gate_proj", i, h, r * i / tp, (r + 1) * i / tp)?;
            let us = load_rows("layers.0.mlp.up_proj", i, h, r * i / tp, (r + 1) * i / tp)?;
            let gate_up_proj = RawLinearHost::concat_rows(&[gs, us])?.upload_pipelined(
                &mut weights,
                &target.stream,
                &mut upload_ring,
            )?;
            let down_proj = load("layers.0.mlp.down_proj", h, i)?
                .into_slice_cols(r * i / tp, (r + 1) * i / tp)?
                .upload_pipelined(&mut weights, &target.stream, &mut upload_ring)?;
            FfnBlockWeights::Dense {
                gate_up_proj,
                down_proj,
            }
        };
        let qsa_indexer = if c.uses_qsa() {
            Some(load_qsa_indexer_weights(
                &archive,
                c,
                "mtp.layers.0",
                &mut weights,
                &target.stream,
                &mut upload_ring,
            )?)
        } else {
            None
        };
        let norm_with_signs = |weights: &mut DeviceArena,
                               ring: &mut crate::cuda::PinnedUploadRing,
                               name: &str,
                               size: usize|
         -> Result<(u64, bool)> {
            let key = archive
                .resolve_name(&format!("mtp.{name}.weight"))
                .ok_or_else(|| loader_err("missing MTP norm"))?;
            let v = archive
                .read_f16_bits(&key)
                .map_err(|_| loader_err("read MTP norm"))?;
            if v.len() != size {
                return Err(loader_err("MTP norm shape"));
            }
            let has_folded_signs = crate::model::weights::gemma_rms_norm_has_folded_signs(&v);
            Ok((
                ring.upload_slice(weights, &v, &target.stream)?,
                has_folded_signs,
            ))
        };
        let norm = |weights: &mut DeviceArena,
                    ring: &mut crate::cuda::PinnedUploadRing,
                    name: &str,
                    size: usize|
         -> Result<u64> {
            norm_with_signs(weights, ring, name, size).map(|(ptr, _)| ptr)
        };
        let max_batch_rows = capacity.min(256);
        let (norms, residual, final_residual) = if uses_hc {
            let attn_hc = load_hc_block_weights(
                &archive,
                c,
                "mtp.layers.0.attn_hyper_connection",
                true,
                &mut weights,
                &target.stream,
                &mut upload_ring,
            )?;
            let mlp_hc = load_hc_block_weights(
                &archive,
                c,
                "mtp.layers.0.mlp_hyper_connection",
                true,
                &mut weights,
                &target.stream,
                &mut upload_ring,
            )?;
            let final_hc_mixer = load_hc_block_weights(
                &archive,
                c,
                "mtp.hyper_connection_mixer",
                false,
                &mut weights,
                &target.stream,
                &mut upload_ring,
            )?;
            let pre_fc_norm_embedding_ptr =
                norm(&mut weights, &mut upload_ring, "pre_fc_norm_embedding", h)?;
            let pre_fc_norm_hidden_ptr = norm(
                &mut weights,
                &mut upload_ring,
                "pre_fc_norm_hidden",
                hc_count * h,
            )?;
            (
                [pre_fc_norm_embedding_ptr, pre_fc_norm_hidden_ptr, 0, 0, 0],
                LayerResidual::HyperConnection { attn_hc, mlp_hc },
                FinalResidual::HyperConnection {
                    mixer: final_hc_mixer,
                },
            )
        } else {
            let (final_norm_ptr, norm_has_folded_signs) =
                norm_with_signs(&mut weights, &mut upload_ring, "norm", h)?;
            let norms = [
                norm(&mut weights, &mut upload_ring, "pre_fc_norm_embedding", h)?,
                norm(&mut weights, &mut upload_ring, "pre_fc_norm_hidden", h)?,
                norm(
                    &mut weights,
                    &mut upload_ring,
                    "layers.0.input_layernorm",
                    h,
                )?,
                norm(
                    &mut weights,
                    &mut upload_ring,
                    "layers.0.post_attention_layernorm",
                    h,
                )?,
                final_norm_ptr,
            ];
            (
                norms,
                LayerResidual::SingleStream {
                    input_layernorm_ptr: norms[2],
                    post_attention_layernorm_ptr: norms[3],
                },
                FinalResidual::SingleStream {
                    norm_ptr: norms[4],
                    norm_has_folded_signs,
                },
            )
        };
        let qsa = if qsa_indexer.is_some() {
            let max_select_groups =
                (c.indexer_budget / c.indexer_compress_ratio.max(1)).clamp(1, 512) + 1;
            let qsa_sel_phys_buf = DeviceBuffer::alloc(
                target.device.device_id,
                max_batch_rows * max_select_groups * 4,
            )?;
            let qsa_sel_log_buf = DeviceBuffer::alloc(
                target.device.device_id,
                max_batch_rows * max_select_groups * 4,
            )?;
            let qsa_num_sel_buf = DeviceBuffer::alloc(target.device.device_id, max_batch_rows * 4)?;
            let qsa_seq_pos_buf = DeviceBuffer::alloc(target.device.device_id, max_batch_rows * 4)?;
            Some(MtpQsaWorkspace {
                qsa_sel_phys_buf,
                qsa_sel_log_buf,
                qsa_num_sel_buf,
                qsa_seq_pos_buf,
                skip_topk: false,
                step0_page_idx: usize::MAX,
            })
        } else {
            None
        };
        let fa = FullAttentionLayerWeights {
            layer_id: c.num_hidden_layers,
            kv_layer_ordinal: 0,
            qkv_proj,
            o_proj,
            q_norm_ptr: norm(
                &mut weights,
                &mut upload_ring,
                "layers.0.self_attn.q_norm",
                c.head_dim,
            )?,
            k_norm_ptr: norm(
                &mut weights,
                &mut upload_ring,
                "layers.0.self_attn.k_norm",
                c.head_dim,
            )?,
            qsa_indexer,
        };
        drop(upload_ring);
        let mut kv = KvPool::new(
            target.device.device_id,
            WARP34_KV_NAMESPACE_MTP_FULL_ATTN,
            &[c.num_hidden_layers],
            c.local_kv_heads(tp),
            c.head_dim,
            16,
            mtp_capacity.div_ceil(16),
            KvFormatPolicy::Fp16,
        )?;
        if c.uses_qsa() {
            kv.init_qsa_indexer_caches(c.indexer_head_dim, c.indexer_compress_ratio.max(1))?;
        }
        let pages: Vec<i32> = (0..kv.num_pages)
            .map(|_| kv.alloc_page().unwrap())
            .collect();
        let pages_dev = weights.upload_slice(&pages, &target.stream)?;
        // All FP16 intermediates (including split QKV and full vocabulary logits),
        // plus alignment and per-request/token metadata.
        let ffn_row_elements = match &ffn {
            FfnBlockWeights::Dense { .. } => 3 * (i / tp),
            FfnBlockWeights::Moe(moe) => {
                let routed_interm =
                    if matches!(moe.experts, crate::model::MoeExpertStorage::Tiered { .. }) {
                        0
                    } else {
                        moe.top_k * moe.local_moe_interm
                    };
                moe_row_elements(
                    moe.num_experts,
                    moe.top_k,
                    routed_interm,
                    moe.local_shared_interm,
                    h,
                )
            }
        };
        let row_elements = scratch_row_elements(c, tp, ffn_row_elements);
        let single_row_logits_bytes = target.local_vocab_size * 2;
        let scratch_bytes = max_batch_rows
            .checked_mul(row_elements)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(single_row_logits_bytes))
            .and_then(|n| n.checked_add(MTP_SCRATCH_SLACK + capacity.div_ceil(16) * 4))
            .ok_or_else(|| loader_err("MTP scratch size overflow"))?;
        let arena_rows = if is_tiered_moe_mtp {
            1
        } else {
            MAX_MTP_BATCH_SLOTS
        };
        let propose_arena_bytes = row_elements
            .checked_mul(2)
            .and_then(|n| n.checked_add(single_row_logits_bytes))
            .and_then(|n| n.checked_mul(arena_rows))
            .and_then(|n| n.checked_add(MTP_SCRATCH_SLACK))
            .ok_or_else(|| loader_err("MTP propose arena overflow"))?;
        let batched_bt_bytes =
            (MAX_MTP_BATCH_SLOTS * mtp_capacity.div_ceil(16)).max(MAX_MTP_BATCH_SLOTS) * 4;
        let graph_io = MtpGraphIo {
            propose_graphs: std::array::from_fn(|_| None),
            batched: BatchedMtpProposeIo {
                graphs: Vec::new(),
                meta_dev: DeviceBuffer::alloc(
                    target.device.device_id,
                    BATCHED_MTP_META_I32_LEN * 4,
                )?,
                out_ids_dev: DeviceBuffer::alloc(
                    target.device.device_id,
                    3 * MAX_MTP_BATCH_SLOTS * 4,
                )?,
                hidden_dev: DeviceBuffer::alloc(
                    target.device.device_id,
                    MAX_MTP_BATCH_SLOTS * mtp_row_elems * 2,
                )?,
                block_tables_dev: DeviceBuffer::alloc(target.device.device_id, batched_bt_bytes)?,
                cached_slots: Vec::new(),
            },
            propose_arena: DeviceArena::new(target.device.device_id, propose_arena_bytes)?,
            meta_dev: DeviceBuffer::alloc(target.device.device_id, 16 * 4)?,
            out_ids_dev: DeviceBuffer::alloc(target.device.device_id, 4 * 4)?,
        };
        let scratch = DeviceArena::new(target.device.device_id, scratch_bytes)?;
        let hidden = DeviceBuffer::alloc(target.device.device_id, mtp_row_elems * 2)?;
        let batch_hidden =
            DeviceBuffer::alloc(target.device.device_id, max_batch_rows * mtp_row_elems * 2)?;
        let tiered_moe = if is_tiered_moe_mtp {
            let (group_size, mtp_quant) = if let Some(ws_key) =
                archive.resolve_name("mtp.layers.0.mlp.experts.0.gate_proj.weight_scale")
                && let Ok(ws_info) = archive.tensor_info(&ws_key)
                && ws_info.shape.len() == 2
                && ws_info.shape[1] > 0
                && h.is_multiple_of(ws_info.shape[1])
            {
                let gs = h / ws_info.shape[1];
                let (ignore, rules) = match &c.quant {
                    crate::loader::QuantScheme::CompressedTensors { ignore, rules, .. } => {
                        (ignore.clone(), rules.clone())
                    }
                    _ => (Vec::new(), None),
                };
                (
                    gs,
                    crate::loader::QuantScheme::CompressedTensors {
                        num_bits: 4,
                        group_size: gs,
                        symmetric: true,
                        code_offset_half: false,
                        ignore,
                        rules,
                    },
                )
            } else if let Some(sc_key) =
                archive.resolve_name("mtp.layers.0.mlp.experts.0.gate_proj.scales")
                && let Ok(sc_info) = archive.tensor_info(&sc_key)
                && sc_info.shape.len() == 2
                && sc_info.shape[0] > 0
                && h.is_multiple_of(sc_info.shape[0])
            {
                let gs = h / sc_info.shape[0];
                (
                    gs,
                    crate::loader::QuantScheme::AutoRound {
                        bits: 4,
                        group_size: gs,
                        sym: true,
                        awq_packing: false,
                    },
                )
            } else {
                (
                    c.routed_expert_quant_scheme().group_size_or(128),
                    c.quant.clone(),
                )
            };
            let down_had = archive
                .resolve_name("mtp.layers.0.mlp.experts.0.down_proj.weight_packed")
                .and_then(|k| k.strip_suffix(".weight_packed").map(str::to_owned))
                .or_else(|| {
                    archive
                        .resolve_name("mtp.layers.0.mlp.experts.0.down_proj.qweight")
                        .and_then(|k| k.strip_suffix(".qweight").map(str::to_owned))
                })
                .map_or_else(
                    || {
                        mtp_quant
                            .input_hadamard("mtp.layers.0.mlp.experts.0.down_proj")
                            .ok()
                            .flatten()
                            .unwrap_or(0)
                    },
                    |name| mtp_quant.input_hadamard(&name).ok().flatten().unwrap_or(0),
                );
            let layout =
                crate::moe_offload::ExpertPackLayout::new(c.moe_intermediate_size, h, group_size)
                    .and_then(|l| l.with_down_hadamard(down_had))
                    .map_err(|e| {
                        crate::cuda::CudaError::with_detail(
                            -1,
                            "MTP ExpertPackLayout::new",
                            e.to_string(),
                        )
                    })?;
            let local_experts = c.num_experts / tp;
            let stage_cap = MTP_MOE_STAGE_CAPACITY.min(local_experts).max(1);
            // Defer pinned `h_stage_packs` allocation until `fully_resident` is known so
            // fully VRAM-resident MTP heads skip the `2 * stage_cap * stride` pinned host buffer.
            let mut ws = crate::moe_offload::TieredMoeWorkspace::new_with_host_staging(
                target.device.device_id,
                layout.clone(),
                stage_cap,
                max_batch_rows.max(MTP_MOE_MIN_WORKSPACE_BATCH_ROWS),
                c.num_experts_per_tok.max(1),
                false,
            )?;
            let free_vram = target.device.mem_info().map_or(0, |(free, _)| free);
            let k_hot = crate::model::plan_mtp_tiered_moe_hot_experts(
                tp,
                local_experts,
                layout.stride,
                free_vram,
            );
            let fully_resident = k_hot >= local_experts;
            if !fully_resident {
                ws.ensure_host_stage_packs()?;
            }
            let mut store = crate::moe_offload::HostExpertStore::load_with_pin(
                &archive,
                "mtp.layers.0.mlp.experts",
                &mtp_quant,
                layout.clone(),
                c.num_experts,
                r,
                tp,
                usize::MAX,
                !fully_resident,
            )
            .map_err(|e| {
                crate::cuda::CudaError::with_detail(-1, "MTP HostExpertStore::load", e.to_string())
            })?;
            let mut cache = crate::moe_offload::HotExpertCache::new(
                target.device.device_id,
                k_hot,
                store.expert_ids(),
                layout,
            )?;
            let initial =
                crate::moe_offload::HotExpertRankings::from_model_dir(dir).and_then(|rk| {
                    rk.select_for_layer(
                        c.num_hidden_layers.saturating_sub(1),
                        store.expert_ids(),
                        k_hot,
                    )
                });
            cache.populate_initial(&store, initial.as_deref(), &mut ws, &target.stream)?;
            if fully_resident {
                target.stream.synchronize()?;
                store.release_host_storage();
            } else if tp == 1
                && store.layout().supports_cpu_bridge()
                && let Some(ref tmoe) = target.tiered_moe
                && let Some(rt) = tmoe.bridge_runtime()
            {
                let k_static = if k_hot >= 64 { k_hot - 24 } else { k_hot };
                cache.bridge_runtime = Some(rt);
                cache.register_cpu_bridge(&store, k_static, &target.stream)?;
            }
            Some(crate::moe_offload::LayerTieredMoe::new(store, cache, ws))
        } else {
            None
        };
        let free_vram_post_mtp = target.device.mem_info().map_or(0, |(free, _)| free);
        // The native 16-bit Qwen4 path shares its dense target head, including for drafting.
        let (_draft_lm_head_arena, draft_lm_head) = if !c.uses_host_f16_experts()
            && let Some(target_lm_head) = &target.lm_head
            && let LinearProj::DenseF16 {
                weight_ptr,
                size_n,
                size_k,
            } = *target_lm_head.without_lora()
            && let Some((qweight_bytes, scales_bytes, arena_bytes)) =
                plan_mtp_draft_lm_head_bytes(target_lm_head, free_vram_post_mtp)
            && let Ok(mut arena) = DeviceArena::new(target.device.device_id, arena_bytes)
            && let Ok(b_q_weight_ptr) = arena.alloc_aligned(qweight_bytes)
            && let Ok(b_scales_ptr) = arena.alloc_aligned(scales_bytes)
        {
            let ex = target.stream.exec(0, 0);
            // SAFETY: `weight_ptr` holds `size_n * size_k` FP16 elements on `target.device`,
            // and `b_q_weight_ptr` / `b_scales_ptr` are freshly allocated in `arena` with
            // `qweight_bytes` and `scales_bytes` capacity on `target.stream`.
            let rc = unsafe {
                ffi::warp34_marlin_quantize_f16_u4b8(
                    &ex,
                    weight_ptr as *const core::ffi::c_void,
                    b_q_weight_ptr as *mut u32,
                    b_scales_ptr as *mut core::ffi::c_void,
                    size_k as i64,
                    size_n as i64,
                    MTP_DRAFT_LM_HEAD_GROUP_SIZE as i32,
                )
            };
            if rc == 0 {
                (
                    Some(arena),
                    Some(LinearProj::MarlinW4A16 {
                        b_q_weight_ptr,
                        b_scales_ptr,
                        size_n,
                        size_k,
                        group_blocks: (MTP_DRAFT_LM_HEAD_GROUP_SIZE / 16) as i32,
                    }),
                )
            } else if rc < 0 {
                (None, None)
            } else {
                crate::cuda::check_rc(rc, "warp34_marlin_quantize_f16_u4b8 (MTP draft_lm_head)")?;
                unreachable!()
            }
        } else {
            (None, None)
        };
        target.stream.synchronize()?;
        let all_pages = pages.clone();
        let active_batch_slots = Self::default_batch_slot_count(all_pages.len());
        let slot_page_offsets =
            Self::uniform_slot_page_offsets(all_pages.len(), active_batch_slots);
        Ok(Self {
            use_cuda_graph: !is_tiered_moe_mtp,
            target_embedding: target.embed_tokens_ptr,
            hidden_size: mtp_row_elems,
            capacity,
            total_capacity: capacity,
            graph_io,
            _weights: weights,
            scratch,
            kv,
            all_pages,
            all_pages_dev: pages_dev,
            pages,
            pages_dev,
            len: 0,
            committed: 0,
            active_slot: 0,
            active_batch_slots,
            slot_page_offsets,
            batch_mode: false,
            slot_state: [(0, 0); MAX_MTP_BATCH_SLOTS],
            input_fusion,
            residual,
            final_residual,
            fa,
            ffn,
            norms: [norms[0], norms[1]],
            tiered_moe,
            qsa,
            _draft_lm_head_arena,
            draft_lm_head,
            hidden,
            batch_hidden,
            batch_hidden_rows: 0,
            max_batch_rows,
        })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn committed_len(&self) -> usize {
        self.committed
    }
    pub fn kv_layout(&self) -> &ffi::Warp34KvLayerLayout {
        &self.kv.layers[0].layout
    }
    pub fn kv_pool(&self) -> &KvPool {
        &self.kv
    }
    pub const fn default_batch_slot_count(num_pages: usize) -> usize {
        if num_pages >= 16384 {
            MAX_MTP_BATCH_SLOTS
        } else if num_pages >= 512 {
            8
        } else {
            4
        }
    }
    pub const fn uniform_slot_page_offsets(
        total_pages: usize,
        slot_count: usize,
    ) -> [usize; MAX_MTP_BATCH_SLOTS + 1] {
        let count = if slot_count == 0 { 1 } else { slot_count };
        let slot_pages = total_pages / count;
        let mut offsets = [count * slot_pages; MAX_MTP_BATCH_SLOTS + 1];
        let mut s = 0;
        while s < count && s <= MAX_MTP_BATCH_SLOTS {
            offsets[s] = s * slot_pages;
            s += 1;
        }
        offsets
    }
    pub fn max_batch_slot_count(&self) -> usize {
        Self::default_batch_slot_count(self.all_pages.len())
    }
    pub fn reset_batch_slot_count(&mut self) {
        self.clear_all_propose_graphs();
        self.active_batch_slots = self.max_batch_slot_count();
        self.slot_page_offsets =
            Self::uniform_slot_page_offsets(self.all_pages.len(), self.active_batch_slots);
    }
    pub fn batch_slot_count(&self) -> usize {
        self.active_batch_slots
    }
    #[inline]
    pub fn slot_page_start(&self, slot: usize) -> usize {
        self.slot_page_offsets[slot.min(self.active_batch_slots)]
    }
    #[inline]
    pub fn slot_page_end(&self, slot: usize) -> usize {
        self.slot_page_offsets[(slot + 1).min(self.active_batch_slots)]
    }
    #[inline]
    pub fn slot_page_count(&self, slot: usize) -> usize {
        self.slot_page_end(slot)
            .saturating_sub(self.slot_page_start(slot))
    }
    #[inline]
    pub fn slot_capacity(&self, slot: usize) -> usize {
        self.slot_page_count(slot) * 16
    }
    #[inline]
    pub fn max_slot_page_count(&self) -> usize {
        (0..self.active_batch_slots)
            .map(|s| self.slot_page_count(s))
            .max()
            .unwrap_or(0)
    }
    pub fn batch_slot_capacity(&self) -> usize {
        self.slot_capacity(self.active_slot)
    }
    pub fn batch_slot_capacity_for_slots(&self, slots: usize) -> usize {
        let max_slots = self.max_batch_slot_count();
        let clamped = slots.clamp(2, max_slots).next_power_of_two().min(max_slots);
        (self.all_pages.len() / clamped) * 16
    }
    fn copy_disjoint_page_range_d2d(
        &self,
        target: &Qwen3_5ModelRank,
        src_page_start: usize,
        dst_page_start: usize,
        pages_to_copy: usize,
    ) -> Result<()> {
        if src_page_start == dst_page_start || pages_to_copy == 0 {
            return Ok(());
        }
        target.device.make_current()?;
        for layer in &self.kv.layers {
            let k_stride = layer.layout.k_page_stride_bytes as usize;
            let v_stride = layer.layout.v_page_stride_bytes as usize;
            let k_src = layer.k_buf.addr() + (src_page_start * k_stride) as u64;
            let k_dst = layer.k_buf.addr() + (dst_page_start * k_stride) as u64;
            let v_src = layer.v_buf.addr() + (src_page_start * v_stride) as u64;
            let v_dst = layer.v_buf.addr() + (dst_page_start * v_stride) as u64;
            crate::cuda::check_rc(
                // SAFETY: `k_src` and `k_dst` refer to disjoint slot page ranges within `layer.k_buf`.
                unsafe {
                    ffi::warp34_memcpy_d2d_async(
                        k_dst as *mut _,
                        k_src as *const _,
                        pages_to_copy * k_stride,
                        target.stream.handle,
                    )
                },
                "MTP slot K copy",
            )?;
            crate::cuda::check_rc(
                // SAFETY: `v_src` and `v_dst` refer to disjoint slot page ranges within `layer.v_buf`.
                unsafe {
                    ffi::warp34_memcpy_d2d_async(
                        v_dst as *mut _,
                        v_src as *const _,
                        pages_to_copy * v_stride,
                        target.stream.handle,
                    )
                },
                "MTP slot V copy",
            )?;
            let total_pages = self.kv.num_pages.max(1);
            if let Some(ref raw_buf) = layer.qsa_raw_k_buf {
                let raw_stride = raw_buf.len_bytes / total_pages;
                let r_src = raw_buf.addr() + (src_page_start * raw_stride) as u64;
                let r_dst = raw_buf.addr() + (dst_page_start * raw_stride) as u64;
                crate::cuda::check_rc(
                    // SAFETY: `r_src` and `r_dst` refer to disjoint slot page ranges within `qsa_raw_k_buf`.
                    unsafe {
                        ffi::warp34_memcpy_d2d_async(
                            r_dst as *mut _,
                            r_src as *const _,
                            pages_to_copy * raw_stride,
                            target.stream.handle,
                        )
                    },
                    "MTP slot QSA raw K copy",
                )?;
            }
            if let Some(ref comp_buf) = layer.qsa_comp_k_buf {
                let comp_stride = comp_buf.len_bytes / total_pages;
                let c_src = comp_buf.addr() + (src_page_start * comp_stride) as u64;
                let c_dst = comp_buf.addr() + (dst_page_start * comp_stride) as u64;
                crate::cuda::check_rc(
                    // SAFETY: `c_src` and `c_dst` refer to disjoint slot page ranges within `qsa_comp_k_buf`.
                    unsafe {
                        ffi::warp34_memcpy_d2d_async(
                            c_dst as *mut _,
                            c_src as *const _,
                            pages_to_copy * comp_stride,
                            target.stream.handle,
                        )
                    },
                    "MTP slot QSA comp K copy",
                )?;
            }
        }
        Ok(())
    }
    fn copy_page_range_d2d(
        &self,
        target: &Qwen3_5ModelRank,
        src_page_start: usize,
        dst_page_start: usize,
        pages_to_copy: usize,
    ) -> Result<()> {
        if src_page_start == dst_page_start || pages_to_copy == 0 {
            return Ok(());
        }
        let step = src_page_start.abs_diff(dst_page_start);
        // When an overlapping slot shift has a small `step` (e.g. shifting a 2,200-page
        // 35K slot by 1..16 pages during dynamic slot repartitioning), the `step`-chunked
        // loop issues thousands of tiny `cudaMemcpyAsync` calls. Stage each buffer through
        // the idle `target.scratch_arena` in two bulk D2D copies instead.
        if step < pages_to_copy && pages_to_copy > step.saturating_mul(4) {
            let (scratch_ptr, scratch_bytes) = target.scratch_arena.remaining_workspace();
            let total_pages = self.kv.num_pages.max(1);
            let max_layer_bytes = self
                .kv
                .layers
                .iter()
                .map(|layer| {
                    let k = pages_to_copy * (layer.layout.k_page_stride_bytes as usize);
                    let v = pages_to_copy * (layer.layout.v_page_stride_bytes as usize);
                    let r = layer
                        .qsa_raw_k_buf
                        .as_ref()
                        .map_or(0, |b| pages_to_copy * (b.len_bytes / total_pages));
                    let c = layer
                        .qsa_comp_k_buf
                        .as_ref()
                        .map_or(0, |b| pages_to_copy * (b.len_bytes / total_pages));
                    k.max(v).max(r).max(c)
                })
                .max()
                .unwrap_or(0);
            if scratch_ptr != 0 && max_layer_bytes > 0 && max_layer_bytes <= scratch_bytes {
                target.device.make_current()?;
                let staged_move =
                    |buf_addr: u64, stride: usize, label: &'static str| -> Result<()> {
                        let bytes = pages_to_copy * stride;
                        let src = buf_addr + (src_page_start * stride) as u64;
                        let dst = buf_addr + (dst_page_start * stride) as u64;
                        crate::cuda::check_rc(
                            // SAFETY: `scratch_ptr` has `scratch_bytes >= bytes` on `target.stream`
                            // and is disjoint from `self.kv` buffers.
                            unsafe {
                                ffi::warp34_memcpy_d2d_async(
                                    scratch_ptr as *mut _,
                                    src as *const _,
                                    bytes,
                                    target.stream.handle,
                                )
                            },
                            label,
                        )?;
                        crate::cuda::check_rc(
                            // SAFETY: `dst` spans `bytes` inside the KV buffer and is disjoint from `scratch_ptr`.
                            unsafe {
                                ffi::warp34_memcpy_d2d_async(
                                    dst as *mut _,
                                    scratch_ptr as *const _,
                                    bytes,
                                    target.stream.handle,
                                )
                            },
                            label,
                        )
                    };
                for layer in &self.kv.layers {
                    staged_move(
                        layer.k_buf.addr(),
                        layer.layout.k_page_stride_bytes as usize,
                        "MTP slot K staged copy",
                    )?;
                    staged_move(
                        layer.v_buf.addr(),
                        layer.layout.v_page_stride_bytes as usize,
                        "MTP slot V staged copy",
                    )?;
                    if let Some(ref raw_buf) = layer.qsa_raw_k_buf {
                        staged_move(
                            raw_buf.addr(),
                            raw_buf.len_bytes / total_pages,
                            "MTP slot QSA raw K staged copy",
                        )?;
                    }
                    if let Some(ref comp_buf) = layer.qsa_comp_k_buf {
                        staged_move(
                            comp_buf.addr(),
                            comp_buf.len_bytes / total_pages,
                            "MTP slot QSA comp K staged copy",
                        )?;
                    }
                }
                return Ok(());
            }
        }
        if dst_page_start < src_page_start {
            let mut off = 0;
            while off < pages_to_copy {
                let chunk = step.min(pages_to_copy - off);
                self.copy_disjoint_page_range_d2d(
                    target,
                    src_page_start + off,
                    dst_page_start + off,
                    chunk,
                )?;
                off += chunk;
            }
        } else {
            let mut end = pages_to_copy;
            while end > 0 {
                let chunk = step.min(end);
                let off = end - chunk;
                self.copy_disjoint_page_range_d2d(
                    target,
                    src_page_start + off,
                    dst_page_start + off,
                    chunk,
                )?;
                end = off;
            }
        }
        Ok(())
    }
    /// Dynamically reconfigures the per-slot page partition across `new_slot_pages.len()` slots
    /// (supporting both uniform power-of-two partitions and demand-sized asymmetric partitions)
    /// while relocating resident KV pages in-place on device in 2 conflict-free passes.
    /// `slot_sources[new_s]` optionally specifies the strictly increasing source slot index
    /// `old_s` whose KV state moves into `new_s` (identity when `None`), allowing order-preserving
    /// compaction + resize in a single non-truncating pass.
    pub fn reconfigure_batch_slot_pages_from(
        &mut self,
        target: &Qwen3_5ModelRank,
        new_slot_pages: &[usize],
        slot_sources: Option<&[Option<usize>]>,
    ) -> Result<()> {
        let max_slots = self.max_batch_slot_count();
        let new_slot_count = new_slot_pages.len();
        if !(2..=max_slots).contains(&new_slot_count) || !new_slot_count.is_power_of_two() {
            return Err(loader_err("invalid MTP batch slot count"));
        }
        if let Some(srcs) = slot_sources
            && srcs.len() != new_slot_count
        {
            return Err(loader_err("invalid MTP slot_sources length"));
        }
        let total_pages: usize = new_slot_pages.iter().sum();
        if total_pages > self.all_pages.len() || new_slot_pages.iter().any(|&p| p * 16 < 32) {
            return Err(loader_err("insufficient MTP KV pages for batched slots"));
        }
        let mut new_offsets = [total_pages; MAX_MTP_BATCH_SLOTS + 1];
        let mut acc = 0usize;
        for (s, &p) in new_slot_pages.iter().enumerate() {
            new_offsets[s] = acc;
            acc += p;
        }
        let old_slot_count = self.active_batch_slots;
        let is_identity_sources = slot_sources.is_none_or(|srcs| {
            srcs.iter()
                .enumerate()
                .all(|(s, src)| *src == (s < old_slot_count).then_some(s))
        });
        if new_slot_count == old_slot_count
            && new_offsets == self.slot_page_offsets
            && is_identity_sources
        {
            return Ok(());
        }
        if !self.batch_mode {
            self.active_batch_slots = new_slot_count;
            self.slot_page_offsets = new_offsets;
            return Ok(());
        }
        self.slot_state[self.active_slot] = (self.len, self.committed);
        let old_offsets = self.slot_page_offsets;
        let old_state = self.slot_state;

        let mut sources = [None; MAX_MTP_BATCH_SLOTS];
        let mut prev_old: Option<usize> = None;
        for s in 0..new_slot_count {
            let src = match slot_sources {
                Some(srcs) => srcs[s],
                None => (s < old_slot_count).then_some(s),
            };
            if let Some(old_s) = src {
                if old_s >= old_slot_count {
                    return Err(loader_err("MTP slot_sources index out of range"));
                }
                if prev_old.is_some_and(|p| old_s <= p) {
                    return Err(loader_err("MTP slot_sources must be strictly increasing"));
                }
                prev_old = Some(old_s);
            }
            sources[s] = src;
        }

        let mut new_state = [(0usize, 0usize); MAX_MTP_BATCH_SLOTS];
        for (s, &new_pages) in new_slot_pages.iter().enumerate() {
            if let Some(old_s) = sources[s] {
                let max_toks = new_pages * 16;
                let (len, comm) = old_state[old_s];
                let clamped = len.min(max_toks);
                new_state[s] = (clamped, comm.min(clamped));
            }
        }
        // Pass 1: left-movers (`new_start < old_start`) in ascending slot order.
        for s in 0..new_slot_count {
            let Some(old_s) = sources[s] else {
                continue;
            };
            let old_start = old_offsets[old_s];
            let new_start = new_offsets[s];
            if new_start < old_start {
                let old_pages = old_offsets[old_s + 1] - old_start;
                let new_pages = new_offsets[s + 1] - new_start;
                let pages = new_state[s].0.div_ceil(16).min(old_pages).min(new_pages);
                self.copy_page_range_d2d(target, old_start, new_start, pages)?;
            }
        }
        // Pass 2: right-movers (`new_start > old_start`) in descending slot order.
        for s in (0..new_slot_count).rev() {
            let Some(old_s) = sources[s] else {
                continue;
            };
            let old_start = old_offsets[old_s];
            let new_start = new_offsets[s];
            if new_start > old_start {
                let old_pages = old_offsets[old_s + 1] - old_start;
                let new_pages = new_offsets[s + 1] - new_start;
                let pages = new_state[s].0.div_ceil(16).min(old_pages).min(new_pages);
                self.copy_page_range_d2d(target, old_start, new_start, pages)?;
            }
        }
        self.slot_state = new_state;
        self.clear_all_propose_graphs();
        self.active_batch_slots = new_slot_count;
        self.slot_page_offsets = new_offsets;
        self.active_slot = self.active_slot.min(new_slot_count - 1);
        (self.len, self.committed) = self.slot_state[self.active_slot];
        let start = self.slot_page_start(self.active_slot);
        let end = self.slot_page_end(self.active_slot);
        self.pages = self.all_pages[start..end].to_vec();
        self.pages_dev = self.all_pages_dev + (start * 4) as u64;
        self.capacity = (end - start) * 16;
        Ok(())
    }
    pub fn reconfigure_batch_slot_pages(
        &mut self,
        target: &Qwen3_5ModelRank,
        new_slot_pages: &[usize],
    ) -> Result<()> {
        self.reconfigure_batch_slot_pages_from(target, new_slot_pages, None)
    }
    /// Dynamically adjusts `active_batch_slots` (`16 <-> 8 <-> 4 <-> 2`) to a uniform
    /// per-slot partition `total_capacity / new_slot_count`.
    pub fn reconfigure_batch_slot_count(
        &mut self,
        target: &Qwen3_5ModelRank,
        new_slot_count: usize,
    ) -> Result<()> {
        let max_slots = self.max_batch_slot_count();
        if !(2..=max_slots).contains(&new_slot_count) || !new_slot_count.is_power_of_two() {
            return Err(loader_err("invalid MTP batch slot count"));
        }
        let new_slot_pages = self.all_pages.len() / new_slot_count;
        let pages = vec![new_slot_pages; new_slot_count];
        self.reconfigure_batch_slot_pages(target, &pages)
    }
    pub fn is_batch_mode(&self) -> bool {
        self.batch_mode
    }
    pub fn set_batch_mode(&mut self, batch_mode: bool) -> Result<()> {
        if batch_mode && self.slot_capacity(0) < 32 {
            return Err(loader_err("insufficient MTP KV pages for batched slots"));
        }
        if self.batch_mode != batch_mode {
            self.clear_all_propose_graphs();
            self.batch_mode = batch_mode;
        } else {
            self.graph_io.batched.cached_slots.clear();
        }
        self.slot_state = [(0, 0); MAX_MTP_BATCH_SLOTS];
        self.active_slot = 0;
        self.len = 0;
        self.committed = 0;
        if batch_mode {
            let start = self.slot_page_start(0);
            let end = self.slot_page_end(0);
            self.pages = self.all_pages[start..end].to_vec();
            self.pages_dev = self.all_pages_dev + (start * 4) as u64;
            self.capacity = (end - start) * 16;
        } else {
            self.pages = self.all_pages.clone();
            self.pages_dev = self.all_pages_dev;
            self.capacity = self.total_capacity;
        }
        Ok(())
    }
    pub fn promote_single_to_batch_slot0(&mut self) -> Result<()> {
        let slot_cap = self.slot_capacity(0);
        if slot_cap < 32 || self.len > slot_cap {
            return Err(loader_err(
                "single-slot MTP state exceeds batch slot 0 capacity",
            ));
        }
        if !self.batch_mode {
            self.clear_all_propose_graphs();
            self.batch_mode = true;
        } else {
            self.graph_io.batched.cached_slots.clear();
        }
        self.slot_state = [(0, 0); MAX_MTP_BATCH_SLOTS];
        self.slot_state[0] = (self.len, self.committed);
        self.active_slot = 0;
        let start = self.slot_page_start(0);
        let end = self.slot_page_end(0);
        self.pages = self.all_pages[start..end].to_vec();
        self.pages_dev = self.all_pages_dev + (start * 4) as u64;
        self.capacity = slot_cap;
        Ok(())
    }
    #[inline]
    pub fn slot_len(&self, slot: usize) -> usize {
        if slot == self.active_slot {
            self.len
        } else {
            self.slot_state[slot].0
        }
    }
    #[inline]
    pub fn slot_committed(&self, slot: usize) -> usize {
        if slot == self.active_slot {
            self.committed
        } else {
            self.slot_state[slot].1
        }
    }
    #[inline]
    pub fn set_slot_state(&mut self, slot: usize, len: usize, committed: usize) {
        self.slot_state[slot] = (len, committed);
        if slot == self.active_slot {
            self.len = len;
            self.committed = committed;
        }
    }
    pub(crate) fn truncate_slot(&mut self, slot: usize, len: usize) -> Result<()> {
        let cur_len = self.slot_len(slot);
        if len > cur_len {
            return Err(loader_err("MTP truncate grows cache"));
        }
        let committed = self.slot_committed(slot).min(len);
        self.set_slot_state(slot, len, committed);
        Ok(())
    }
    pub fn select_batch_slot(&mut self, slot: usize) -> Result<()> {
        let slot_count = self.batch_slot_count();
        if !self.batch_mode || slot >= slot_count {
            return Err(loader_err("invalid MTP batch slot"));
        }
        if slot == self.active_slot {
            return Ok(());
        }
        self.slot_state[self.active_slot] = (self.len, self.committed);
        self.active_slot = slot;
        (self.len, self.committed) = self.slot_state[slot];
        let start = self.slot_page_start(slot);
        let end = self.slot_page_end(slot);
        self.pages = self.all_pages[start..end].to_vec();
        self.pages_dev = self.all_pages_dev + (start * 4) as u64;
        self.capacity = (end - start) * 16;
        Ok(())
    }
    /// Discard provisional suffix. Stale bytes remain unreachable and are overwritten.
    /// Even accepted draft rows must be replayed using TARGET hidden rows before
    /// another round: recurrent draft hidden is not the committed target hidden.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if len > self.len {
            return Err(loader_err("MTP truncate grows cache"));
        }
        self.len = len;
        self.committed = self.committed.min(len);
        self.slot_state[self.active_slot] = (self.len, self.committed);
        Ok(())
    }
    pub fn copy_kv_from_slot(
        &mut self,
        target: &Qwen3_5ModelRank,
        src_slot: usize,
        dst_slot: usize,
        tokens: usize,
    ) -> Result<()> {
        if src_slot >= self.active_batch_slots || dst_slot >= self.active_batch_slots {
            return Err(loader_err("MTP copy_kv_from_slot slot out of range"));
        }
        if tokens > self.slot_capacity(dst_slot) {
            return Err(loader_err(
                "MTP copy_kv_from_slot exceeds destination slot capacity",
            ));
        }
        let src_pages = self.slot_page_count(src_slot);
        let dst_pages = self.slot_page_count(dst_slot);
        let pages_to_copy = tokens.div_ceil(16).min(src_pages).min(dst_pages);
        self.copy_page_range_d2d(
            target,
            self.slot_page_start(src_slot),
            self.slot_page_start(dst_slot),
            pages_to_copy,
        )?;
        self.slot_state[dst_slot] = (tokens, tokens);
        if self.active_slot == dst_slot {
            self.len = tokens;
            self.committed = tokens;
        }
        Ok(())
    }
    /// Ingest shifted committed pairs: `next_tokens[j]` is `token[start+j+1]`,
    /// `target_hidden` contains final-normalized target `hidden[start+j]`, FP16.
    /// Caller must keep `next_tokens.len() * hidden_size * 2` readable device
    /// bytes at this pointer on the target device through this call. The span
    /// may be a separate restored-prefix buffer, not necessarily the tap buffer.
    /// At most min(capacity, 256) rows per call. On error no rows are committed.
    pub fn ingest_no_sync(
        &mut self,
        target: &Qwen3_5ModelRank,
        next_tokens: &[i32],
        target_hidden: u64,
        tp2: Option<&Tp2Collectives>,
    ) -> Result<()> {
        self.ingest_inner(target, next_tokens, target_hidden, tp2, false)
    }
    /// Populate only `mtp.layers.0` KV cache rows for committed historical tokens when the
    /// caller will seed the next proposal directly from the target model's final hidden state.
    /// Because MTP has a single transformer layer, post-KV attention, `o_proj`, MoE/FFN, and
    /// `TP=2` all-reduces on ingested rows have zero effect on `self.kv` or subsequent proposals.
    pub fn ingest_kv_only_no_sync(
        &mut self,
        target: &Qwen3_5ModelRank,
        next_tokens: &[i32],
        target_hidden: u64,
        tp2: Option<&Tp2Collectives>,
    ) -> Result<()> {
        self.ingest_inner(target, next_tokens, target_hidden, tp2, true)
    }
    pub fn ingest_kv_only(
        &mut self,
        target: &Qwen3_5ModelRank,
        next_tokens: &[i32],
        target_hidden: u64,
        tp2: Option<&Tp2Collectives>,
    ) -> Result<()> {
        self.ingest_kv_only_no_sync(target, next_tokens, target_hidden, tp2)?;
        if !next_tokens.is_empty() {
            target.device.make_current()?;
            target.stream.synchronize()?;
        }
        Ok(())
    }
    fn ingest_inner(
        &mut self,
        target: &Qwen3_5ModelRank,
        next_tokens: &[i32],
        target_hidden: u64,
        tp2: Option<&Tp2Collectives>,
        kv_only: bool,
    ) -> Result<()> {
        if self.len != self.committed {
            return Err(loader_err("truncate provisional MTP rows before ingest"));
        }
        if self.len.saturating_add(next_tokens.len()) > self.capacity
            || next_tokens
                .iter()
                .any(|&id| id < 0 || id as usize >= target.cfg.vocab_size)
            || (!next_tokens.is_empty() && target_hidden == 0)
        {
            return Err(loader_err("invalid MTP ingest rows"));
        }
        if !next_tokens.is_empty() {
            self.forward_inner(
                target,
                next_tokens,
                target_hidden,
                tp2,
                false,
                false,
                kv_only,
            )?;
            self.committed = self.len;
        }
        Ok(())
    }
    pub fn ingest(
        &mut self,
        target: &Qwen3_5ModelRank,
        next_tokens: &[i32],
        target_hidden: u64,
        tp2: Option<&Tp2Collectives>,
    ) -> Result<()> {
        self.ingest_no_sync(target, next_tokens, target_hidden, tp2)?;
        if !next_tokens.is_empty() {
            target.device.make_current()?;
            target.stream.synchronize()?;
        }
        Ok(())
    }
}
