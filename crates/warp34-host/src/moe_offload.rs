//! Tiered routed-expert storage and execution (pinned host RAM + VRAM hot cache + EP).

use std::io;
use std::ops::Range;

/// One expert's DMA layout. All four regions and successive packs are aligned.
/// We keep N-major `U4B8` / `U2B2` weights and unpermuted FP16 scales, matching the MoE kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertPackLayout {
    pub intermediate: usize,
    pub hidden: usize,
    pub group_size: usize,
    pub bits: usize,
    pub u2_code_offset_half: bool,
    pub down_hadamard_block_size: usize,
    pub gate_up_packed: Range<usize>,
    pub gate_up_scales: Range<usize>,
    pub down_packed: Range<usize>,
    pub down_scales: Range<usize>,
    pub stride: usize,
}

impl ExpertPackLayout {
    pub fn new(intermediate: usize, hidden: usize, group_size: usize) -> io::Result<Self> {
        Self::new_with_bits(intermediate, hidden, group_size, 4)
    }

    pub fn new_with_bits(
        intermediate: usize,
        hidden: usize,
        group_size: usize,
        bits: usize,
    ) -> io::Result<Self> {
        let invalid =
            || io::Error::new(io::ErrorKind::InvalidInput, "invalid expert pack geometry");
        if !matches!(bits, 2 | 4) {
            return Err(invalid());
        }
        let pack_factor = 32 / bits;
        if intermediate == 0
            || hidden == 0
            || group_size == 0
            || !intermediate.is_multiple_of(pack_factor)
            || !hidden.is_multiple_of(pack_factor)
            || !intermediate.is_multiple_of(group_size)
            || !hidden.is_multiple_of(group_size)
            || intermediate > i32::MAX as usize / 2
            || hidden > i32::MAX as usize
            || group_size > i32::MAX as usize
        {
            return Err(invalid());
        }
        let matrix = intermediate.checked_mul(hidden).ok_or_else(invalid)?;
        let gu_packed_bytes = if bits == 2 { matrix / 2 } else { matrix };
        let dn_packed_bytes = if bits == 2 { matrix / 4 } else { matrix / 2 };
        let sizes = [
            gu_packed_bytes,
            matrix
                .checked_div(group_size)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(invalid)?,
            dn_packed_bytes,
            matrix
                .checked_div(group_size)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(invalid)?,
        ];
        let mut end = 0usize;
        let mut regions = Vec::with_capacity(4);
        for bytes in sizes {
            if bytes == 0 || !bytes.is_multiple_of(16) {
                return Err(invalid());
            }
            let next = end.checked_add(bytes).ok_or_else(invalid)?;
            regions.push(end..next);
            end = next;
        }
        let stride = end.checked_add(4095).ok_or_else(invalid)? & !4095;
        Ok(Self {
            intermediate,
            hidden,
            group_size,
            bits,
            u2_code_offset_half: false,
            down_hadamard_block_size: 0,
            gate_up_packed: regions[0].clone(),
            gate_up_scales: regions[1].clone(),
            down_packed: regions[2].clone(),
            down_scales: regions[3].clone(),
            stride,
        })
    }

    /// Configures whether 2-bit experts use symmetric half-integer codes (`code_offset == 0.5`).
    #[inline]
    pub fn with_u2_code_offset_half(mut self, half: bool) -> Self {
        self.u2_code_offset_half = self.bits == 2 && half;
        self
    }

    /// Configures the optional pre-`down_proj` Hadamard block size (`0`, `16`, `64`, `128`, or `512`).
    pub fn with_down_hadamard(mut self, block_size: usize) -> io::Result<Self> {
        if !crate::loader::is_valid_hadamard_block_for_dim(block_size, self.intermediate) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid down_proj Hadamard block size for ExpertPackLayout",
            ));
        }
        self.down_hadamard_block_size = block_size;
        Ok(self)
    }

    /// Returns whether this expert pack geometry is supported by the SIMD CPU+GPU hybrid bridge.
    #[inline]
    pub fn supports_cpu_bridge(&self) -> bool {
        !self.u2_code_offset_half
            && self.hidden <= TIERED_MOE_CPU_BRIDGE_MAX_HIDDEN
            && self.intermediate <= TIERED_MOE_CPU_BRIDGE_MAX_INTERMEDIATE
            && self.hidden.is_multiple_of(128)
            && self.intermediate.is_multiple_of(128)
            && matches!(self.group_size, 64 | 128)
            && matches!(self.down_hadamard_block_size, 0 | 64)
    }

    /// Packs a single expert's N-major `U4B8` weights and `FP16` scales into a `stride`-byte slot.
    pub fn write_pack(
        &self,
        gate_up_packed: &[u32],
        gate_up_scales: &[u16],
        down_packed: &[u32],
        down_scales: &[u16],
        dst_pack: &mut [u8],
    ) -> io::Result<()> {
        if dst_pack.len() != self.stride
            || gate_up_packed.len() * 4 != self.gate_up_packed.len()
            || gate_up_scales.len() * 2 != self.gate_up_scales.len()
            || down_packed.len() * 4 != self.down_packed.len()
            || down_scales.len() * 2 != self.down_scales.len()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid expert slice lengths for write_pack",
            ));
        }
        dst_pack.fill(0);
        for (dst, &w) in dst_pack[self.gate_up_packed.clone()]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(gate_up_packed)
        {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        for (dst, &s) in dst_pack[self.gate_up_scales.clone()]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(gate_up_scales)
        {
            dst.copy_from_slice(&s.to_le_bytes());
        }
        for (dst, &w) in dst_pack[self.down_packed.clone()]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(down_packed)
        {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        for (dst, &s) in dst_pack[self.down_scales.clone()]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(down_scales)
        {
            dst.copy_from_slice(&s.to_le_bytes());
        }
        Ok(())
    }

    /// Evaluates one packed `U4B8` expert on CPU matching `op_moe.cu` (`marlin_silu_and_mul_f16`
    /// and FP16-rounded `U4B8` dequantization) and accumulates into `out_accum_f32: [hidden]`.
    #[cfg(test)]
    pub fn eval_expert_u4b8_cpu(
        &self,
        pack: &[u8],
        x_f16: &[u16],
        topk_weight: f32,
        out_accum_f32: &mut [f32],
    ) {
        use crate::cuda::{f16_to_f32, f32_to_f16};
        assert_eq!(pack.len(), self.stride);
        assert_eq!(x_f16.len(), self.hidden);
        assert_eq!(out_accum_f32.len(), self.hidden);

        let gu_packed_bytes = &pack[self.gate_up_packed.clone()];
        let gu_scales_bytes = &pack[self.gate_up_scales.clone()];
        let dn_packed_bytes = &pack[self.down_packed.clone()];
        let dn_scales_bytes = &pack[self.down_scales.clone()];

        let pack_factor = 32 / self.bits;
        let mask = (1u32 << self.bits) - 1;
        let bias = if self.bits == 2 && self.u2_code_offset_half {
            1.5f32
        } else {
            (1i32 << (self.bits - 1)) as f32
        };
        let words_per_k = self.hidden / pack_factor;
        let groups_per_k = self.hidden / self.group_size;
        let words_per_group_k = self.group_size / pack_factor;

        // 1. Gate + Up projection + donor vLLM SiluAndMul (FP16 intermediate)
        let mut interm_f16 = vec![0u16; self.intermediate];
        for (n, dst_interm) in interm_f16.iter_mut().enumerate() {
            let mut gate_acc = 0.0f32;
            let mut up_acc = 0.0f32;
            let gate_row_w = n * words_per_k;
            let up_row_w = (self.intermediate + n) * words_per_k;
            let gate_row_s = n * groups_per_k;
            let up_row_s = (self.intermediate + n) * groups_per_k;

            for g in 0..groups_per_k {
                let gs_off = (gate_row_s + g) * 2;
                let us_off = (up_row_s + g) * 2;
                let gs = f16_to_f32(u16::from_le_bytes([
                    gu_scales_bytes[gs_off],
                    gu_scales_bytes[gs_off + 1],
                ]));
                let us = f16_to_f32(u16::from_le_bytes([
                    gu_scales_bytes[us_off],
                    gu_scales_bytes[us_off + 1],
                ]));
                for w in 0..words_per_group_k {
                    let w_idx = g * words_per_group_k + w;
                    let gw_off = (gate_row_w + w_idx) * 4;
                    let uw_off = (up_row_w + w_idx) * 4;
                    let gw = u32::from_le_bytes([
                        gu_packed_bytes[gw_off],
                        gu_packed_bytes[gw_off + 1],
                        gu_packed_bytes[gw_off + 2],
                        gu_packed_bytes[gw_off + 3],
                    ]);
                    let uw = u32::from_le_bytes([
                        gu_packed_bytes[uw_off],
                        gu_packed_bytes[uw_off + 1],
                        gu_packed_bytes[uw_off + 2],
                        gu_packed_bytes[uw_off + 3],
                    ]);
                    let k_base = w_idx * pack_factor;
                    for b in 0..pack_factor {
                        let x_val = f16_to_f32(x_f16[k_base + b]);
                        let gnib = ((gw >> (b * self.bits)) & mask) as f32 - bias;
                        let unib = ((uw >> (b * self.bits)) & mask) as f32 - bias;
                        let gw_h = f16_to_f32(f32_to_f16(gnib * gs));
                        let uw_h = f16_to_f32(f32_to_f16(unib * us));
                        gate_acc += gw_h * x_val;
                        up_acc += uw_h * x_val;
                    }
                }
            }
            let gate_h = f16_to_f32(f32_to_f16(gate_acc));
            let up_h = f16_to_f32(f32_to_f16(up_acc));
            let silu_h = f16_to_f32(f32_to_f16(gate_h / (1.0f32 + (-gate_h).exp())));
            *dst_interm = f32_to_f16(silu_h * up_h);
        }

        if self.down_hadamard_block_size > 0 {
            let block = self.down_hadamard_block_size;
            let norm = 1.0f32 / (block as f32).sqrt();
            let mut values = vec![0.0f32; block];
            for chunk in interm_f16.chunks_exact_mut(block) {
                for (v, &bits) in values.iter_mut().zip(chunk.iter()) {
                    *v = f16_to_f32(bits);
                }
                let mut step = 1;
                while step < block {
                    for base in (0..block).step_by(2 * step) {
                        for i in 0..step {
                            let a = values[base + i];
                            let b = values[base + i + step];
                            values[base + i] = a + b;
                            values[base + i + step] = a - b;
                        }
                    }
                    step *= 2;
                }
                for (bits, &v) in chunk.iter_mut().zip(&values) {
                    *bits = f32_to_f16(v * norm);
                }
            }
        }

        // 2. Down projection + Top-K weight scaling
        let words_per_interm = self.intermediate / pack_factor;
        let groups_per_interm = self.intermediate / self.group_size;
        let tw_h = f16_to_f32(f32_to_f16(topk_weight));
        for (h, dst_out) in out_accum_f32.iter_mut().enumerate() {
            let mut down_acc = 0.0f32;
            let row_w = h * words_per_interm;
            let row_s = h * groups_per_interm;
            for g in 0..groups_per_interm {
                let ds_off = (row_s + g) * 2;
                let ds = f16_to_f32(u16::from_le_bytes([
                    dn_scales_bytes[ds_off],
                    dn_scales_bytes[ds_off + 1],
                ]));
                for w in 0..words_per_group_k {
                    let w_idx = g * words_per_group_k + w;
                    let dw_off = (row_w + w_idx) * 4;
                    let dw = u32::from_le_bytes([
                        dn_packed_bytes[dw_off],
                        dn_packed_bytes[dw_off + 1],
                        dn_packed_bytes[dw_off + 2],
                        dn_packed_bytes[dw_off + 3],
                    ]);
                    let k_base = w_idx * pack_factor;
                    for b in 0..pack_factor {
                        let x_val = f16_to_f32(interm_f16[k_base + b]);
                        let dnib = ((dw >> (b * self.bits)) & mask) as f32 - bias;
                        let dw_h = f16_to_f32(f32_to_f16(dnib * ds));
                        down_acc += dw_h * x_val;
                    }
                }
            }
            let prod_h = f16_to_f32(f32_to_f16(down_acc)) * tw_h;
            *dst_out += f16_to_f32(f32_to_f16(prod_h));
        }
    }
}

/// Optional static expert frequency rankings (`"<layer_id>": [<global_expert_id>, ...]`).
///
/// Discovered automatically from `static_hot_cache_rankings.json` or
/// `runtime/static_hot_cache_rankings.json` inside a checkpoint directory when present.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HotExpertRankings {
    by_layer: std::collections::HashMap<usize, Vec<usize>>,
    /// Dedicated MTP layer rankings keyed by `"mtp.<idx>"` (e.g. `"mtp.0"`).
    mtp_by_layer: std::collections::HashMap<usize, Vec<usize>>,
    /// Piecewise `(cache_size, cumulative_hit_rate)` points per layer from
    /// `runtime/expert_routing_profile.json` when available.
    hit_curves: std::collections::HashMap<usize, Vec<(usize, f64)>>,
}

impl HotExpertRankings {
    pub fn from_json(val: &serde_json::Value) -> Option<Self> {
        let obj = val.as_object()?;
        if let Some(layers_obj) = obj.get("layers").and_then(serde_json::Value::as_object) {
            let mut by_layer = std::collections::HashMap::with_capacity(layers_obj.len());
            let mut mtp_by_layer = std::collections::HashMap::new();
            let mut hit_curves = std::collections::HashMap::with_capacity(layers_obj.len());
            for (k, v) in layers_obj {
                let Some(lobj) = v.as_object() else {
                    continue;
                };
                if let Some(mtp_idx) = k.strip_prefix("mtp.").and_then(|s| s.parse::<usize>().ok())
                {
                    if let Some(arr) = lobj
                        .get("ranked_expert_ids")
                        .and_then(serde_json::Value::as_array)
                    {
                        let ids: Vec<usize> = arr
                            .iter()
                            .filter_map(|x| x.as_u64().and_then(|n| usize::try_from(n).ok()))
                            .collect();
                        if !ids.is_empty() {
                            mtp_by_layer.insert(mtp_idx, ids);
                        }
                    }
                    continue;
                }
                let Ok(layer_id) = k.parse::<usize>() else {
                    continue;
                };
                if let Some(arr) = lobj
                    .get("ranked_expert_ids")
                    .and_then(serde_json::Value::as_array)
                {
                    let ids: Vec<usize> = arr
                        .iter()
                        .filter_map(|x| x.as_u64().and_then(|n| usize::try_from(n).ok()))
                        .collect();
                    if !ids.is_empty() {
                        by_layer.insert(layer_id, ids);
                    }
                }
                if let Some(hr_obj) = lobj
                    .get("hit_rate_by_cache_size")
                    .and_then(serde_json::Value::as_object)
                {
                    let mut pts = Vec::with_capacity(hr_obj.len() + 2);
                    pts.push((0usize, 0.0f64));
                    for (hk, hv) in hr_obj {
                        if let Some(sz_str) = hk.strip_prefix("top_")
                            && let Ok(sz) = sz_str.parse::<usize>()
                            && let Some(rate) = hv.as_f64()
                            && sz > 0
                            && rate.is_finite()
                        {
                            pts.push((sz, rate.clamp(0.0, 1.0)));
                        }
                    }
                    let num_exp = lobj
                        .get("num_experts")
                        .and_then(serde_json::Value::as_u64)
                        .and_then(|n| usize::try_from(n).ok())
                        .unwrap_or(512);
                    pts.push((num_exp, 1.0f64));
                    pts.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
                    pts.dedup_by_key(|p| p.0);
                    if pts.len() >= 3 {
                        hit_curves.insert(layer_id, pts);
                    }
                }
            }
            if !by_layer.is_empty() || !mtp_by_layer.is_empty() {
                return Some(Self {
                    by_layer,
                    mtp_by_layer,
                    hit_curves,
                });
            }
        }
        let mut by_layer = std::collections::HashMap::with_capacity(obj.len());
        let mut mtp_by_layer = std::collections::HashMap::new();
        for (k, v) in obj {
            let Some(arr) = v.as_array() else {
                continue;
            };
            let ids: Vec<usize> = arr
                .iter()
                .filter_map(|x| x.as_u64().and_then(|n| usize::try_from(n).ok()))
                .collect();
            if ids.is_empty() {
                continue;
            }
            if let Some(mtp_idx) = k.strip_prefix("mtp.").and_then(|s| s.parse::<usize>().ok()) {
                mtp_by_layer.insert(mtp_idx, ids);
            } else if let Ok(layer_id) = k.parse::<usize>() {
                by_layer.insert(layer_id, ids);
            }
        }
        (!by_layer.is_empty() || !mtp_by_layer.is_empty()).then_some(Self {
            by_layer,
            mtp_by_layer,
            hit_curves: std::collections::HashMap::new(),
        })
    }

    /// Probes standard checkpoint locations (`runtime/expert_routing_profile.json`,
    /// `static_hot_cache_rankings.json`, and `runtime/static_hot_cache_rankings.json`) inside `model_dir`.
    pub fn from_model_dir(model_dir: &std::path::Path) -> Option<Self> {
        for rel in [
            "runtime/expert_routing_profile.json",
            "static_hot_cache_rankings.json",
            "runtime/static_hot_cache_rankings.json",
        ] {
            let path = model_dir.join(rel);
            if let Ok(bytes) = std::fs::read(&path)
                && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes)
                && let Some(rankings) = Self::from_json(&val)
            {
                return Some(rankings);
            }
        }
        None
    }

    fn interp_hit_rate(&self, layer_id: usize, k: usize) -> Option<f64> {
        let pts = self.hit_curves.get(&layer_id)?;
        if k == 0 {
            return Some(0.0);
        }
        for w in pts.windows(2) {
            let (k0, r0) = w[0];
            let (k1, r1) = w[1];
            if k <= k1 {
                if k1 == k0 {
                    return Some(r1);
                }
                let t = (k.saturating_sub(k0)) as f64 / (k1 - k0) as f64;
                return Some(r0 + t * (r1 - r0));
            }
        }
        pts.last().map(|&(_, r)| r)
    }

    /// Allocates per-layer `k_hot` capacities summing to `num_layers * mean_hot` by greedy
    /// marginal hit-rate gain when empirical `hit_curves` are present, falling back to uniform
    /// `mean_hot` otherwise. Preserves exact total VRAM slot count across all layers.
    pub fn plan_layer_capacities(
        &self,
        num_layers: usize,
        mean_hot: usize,
        min_hot: usize,
        max_hot: usize,
        align: usize,
    ) -> Vec<usize> {
        if num_layers == 0 {
            return Vec::new();
        }
        let step = align.max(2);
        if mean_hot >= max_hot
            || mean_hot <= min_hot
            || !(0..num_layers).all(|l| self.hit_curves.contains_key(&l))
        {
            return vec![mean_hot; num_layers];
        }
        let total_budget = num_layers * mean_hot;
        let dyn_floor = if mean_hot >= TIERED_MOE_DYNAMIC_LRU_MIN_HOT_EXPERTS {
            TIERED_MOE_DYNAMIC_LRU_MIN_HOT_EXPERTS
        } else {
            min_hot
        };
        let floor = ((mean_hot * 3 / 4) / step * step).clamp(dyn_floor.max(min_hot), mean_hot);
        let ceil = ((mean_hot * 5 / 4).max(mean_hot + 32) / step * step)
            .min(max_hot)
            .max(mean_hot);
        let mut caps = vec![floor; num_layers];
        let mut used = floor * num_layers;
        while used + step <= total_budget {
            let best = (0..num_layers)
                .filter(|&l| caps[l] + step <= ceil)
                .max_by(|&a, &b| {
                    let ga = self.interp_hit_rate(a, caps[a] + step).unwrap_or(0.0)
                        - self.interp_hit_rate(a, caps[a]).unwrap_or(0.0);
                    let gb = self.interp_hit_rate(b, caps[b] + step).unwrap_or(0.0)
                        - self.interp_hit_rate(b, caps[b]).unwrap_or(0.0);
                    ga.total_cmp(&gb)
                });
            let Some(l) = best else {
                break;
            };
            caps[l] += step;
            used += step;
        }
        for cap in &mut caps {
            if used >= total_budget {
                break;
            }
            let add = (total_budget - used).min(max_hot.saturating_sub(*cap));
            *cap += add;
            used += add;
        }
        if used != total_budget {
            return vec![mean_hot; num_layers];
        }
        caps
    }

    fn select_from_ranked(
        ranked: &[usize],
        local_expert_ids: Range<usize>,
        k_hot: usize,
    ) -> Option<Vec<usize>> {
        if k_hot == 0 || k_hot > local_expert_ids.len() {
            return None;
        }
        let mut chosen = Vec::with_capacity(k_hot);
        for &gid in ranked {
            if local_expert_ids.contains(&gid) && !chosen.contains(&gid) {
                chosen.push(gid);
                if chosen.len() == k_hot {
                    return Some(chosen);
                }
            }
        }
        for gid in local_expert_ids {
            if !chosen.contains(&gid) {
                chosen.push(gid);
                if chosen.len() == k_hot {
                    return Some(chosen);
                }
            }
        }
        None
    }

    /// Selects `k_hot` unique local expert IDs within `local_expert_ids` for `layer_id`
    /// in ranked frequency order, backfilling with any remaining local expert IDs if needed.
    pub fn select_for_layer(
        &self,
        layer_id: usize,
        local_expert_ids: Range<usize>,
        k_hot: usize,
    ) -> Option<Vec<usize>> {
        let ranked = self.by_layer.get(&layer_id)?;
        Self::select_from_ranked(ranked, local_expert_ids, k_hot)
    }

    /// Selects `k_hot` unique local expert IDs for MTP layer `mtp_idx` (`"mtp.<idx>"`).
    pub fn select_for_mtp_layer(
        &self,
        mtp_idx: usize,
        local_expert_ids: Range<usize>,
        k_hot: usize,
    ) -> Option<Vec<usize>> {
        let ranked = self.mtp_by_layer.get(&mtp_idx)?;
        Self::select_from_ranked(ranked, local_expert_ids, k_hot)
    }
}

/// Maximum token rows (`6,144`) supported in a single tiered-MoE / `PLE` batch workspace.
pub const TIERED_MOE_MAX_BATCH_TOKENS: usize = 6144;

/// Maximum decode/verify batch size (`8` tokens) eligible for zero-copy GPU+CPU hybrid MoE execution.
pub const TIERED_MOE_CPU_BRIDGE_MAX_DECODE_TOKENS: usize = 8;

/// Maximum decode/verify batch size (`16` tokens) eligible for pure-GPU mapped `GpuLru` execution
/// inside CUDA Graphs when `!cache.has_cpu_bridge()` (e.g., `TP=2 / EP=2` `B=16` decode or `B=2..4` verify).
pub const TIERED_MOE_GPU_LRU_MAX_DECODE_TOKENS: usize = 16;

/// Maximum routed `top_k` (`16` experts/token) supported by the GPU+CPU hybrid MoE mailbox ABI.
pub const TIERED_MOE_CPU_BRIDGE_MAX_TOP_K: usize = 16;

/// Maximum hidden dimension (`4,096`) supported by the GPU+CPU hybrid MoE mailbox ABI.
pub const TIERED_MOE_CPU_BRIDGE_MAX_HIDDEN: usize = 4096;

/// Maximum per-expert intermediate dimension (`2,048`) supported by the GPU+CPU hybrid MoE mailbox ABI.
pub const TIERED_MOE_CPU_BRIDGE_MAX_INTERMEDIATE: usize = 2048;

/// Number of tail GPU hot-cache slots (`40`, matching `M = 4, top_k = 10` in `op_moe_router.cu`)
/// reserved for dynamic decode LRU eviction while keeping `0..k_hot - 40` static for prefill.
pub const TIERED_MOE_GPU_LRU_TAIL_SLOTS: usize = 40;

/// Minimum prompt token count (`1,024`) before `StreamedPrefill` adapts tail hot-cache slots.
pub const TIERED_MOE_LONG_PROMPT_ADAPT_MIN_TOKENS: usize = 1024;

/// Fraction (`0.14`) of distinct cold experts pulled onto GPU evictable LRU slots over PCIe DMA
/// on AVX-512 hosts when dynamic LRU slots (`k_static < k_hot`) are available on the GPU.
pub const TIERED_MOE_CPU_BRIDGE_COLD_WEIGHT_THRESHOLD: f32 = 0.14;

/// Fraction (`0.50`) of distinct cold experts pulled onto GPU evictable LRU slots over PCIe DMA
/// on AVX2/FMA hosts without AVX-512, balancing PCIe Gen4 x16 DMA against CPU evaluation.
pub const TIERED_MOE_CPU_BRIDGE_AVX2_GPU_SHARE_FRAC: f32 = 0.50;

/// Minimum GPU hot expert count (`16`) required before auto-enabling the `TP=1` CPU MoE bridge.
pub const TIERED_MOE_CPU_BRIDGE_MIN_HOT_EXPERTS: usize = 16;

/// Minimum per-layer GPU hot expert capacity (`64`) required before enabling dynamic TinyLFU
/// slot replacement and overlapped PCIe expert staging on the CPU MoE bridge.
pub const TIERED_MOE_DYNAMIC_LRU_MIN_HOT_EXPERTS: usize = 64;

/// Dynamic LRU tail slots (`24`) reserved per layer in `HotExpertCache` when permanently
/// VRAM-resident static experts (`0..k_static`) are excluded from `HostExpertStore`.
pub const TIERED_MOE_DYNAMIC_LRU_SLOTS: usize = 24;

/// Hard upper ceiling (`80 GiB`) on process-wide CUDA pinned host RAM for `HostExpertStore`.
pub const MAX_PROCESS_PINNED_BYTES: usize = 80 * 1024 * 1024 * 1024;

/// Host RAM headroom (`8 GiB`, clamped to 25% of usable RAM on smaller hosts) reserved outside
/// `HostExpertStore` pinned slabs for process heap, collectives, embed_tokens, and OS cache.
const PINNED_HOST_RAM_HEADROOM_BYTES: usize = 8 * 1024 * 1024 * 1024;

/// Computes the process-wide pinned host RAM budget for `HostExpertStore` from live cgroup-aware
/// available host RAM (`crate::cache::detect_available_host_ram_bytes()`) and already-reserved
/// `current_pinned_bytes`.
pub fn plan_pinned_host_budget_bytes(
    available_ram_bytes: Option<usize>,
    current_pinned_bytes: usize,
) -> usize {
    let Some(avail) = available_ram_bytes else {
        return MAX_PROCESS_PINNED_BYTES;
    };
    let effective_total = avail.saturating_add(current_pinned_bytes);
    let headroom = PINNED_HOST_RAM_HEADROOM_BYTES.min(effective_total / 4);
    effective_total
        .saturating_sub(headroom)
        .min(MAX_PROCESS_PINNED_BYTES)
}

/// Plans the number of permanently VRAM-resident static experts (`k_static`) per layer that are
/// streamed directly into GPU VRAM at load and excluded from `HostExpertStore`.
///
/// - When `k_hot >= local_experts` (fully resident): all `local_experts` are static VRAM-resident
///   (`0` cold experts stored on host).
/// - When `k_hot >= TIERED_MOE_DYNAMIC_LRU_MIN_HOT_EXPERTS` (64): keeps
///   `k_hot - TIERED_MOE_DYNAMIC_LRU_SLOTS` static experts in VRAM, leaving `24` dynamic LRU slots.
/// - When `32 <= k_hot < 64`: leaves `16` dynamic LRU slots so tight-VRAM tiers (`8g`) still cache
///   conversation-hot experts in VRAM and overlap PCIe pulls with the CPU bridge.
/// - When `k_hot < 32`: keeps all `k_hot` slots static when the CPU bridge handles cold misses,
///   or leaves up to `16` dynamic LRU slots otherwise.
pub fn plan_static_vram_experts(
    k_hot: usize,
    local_experts: usize,
    cpu_bridge_enabled: bool,
) -> usize {
    if k_hot >= local_experts {
        return local_experts;
    }
    if k_hot >= TIERED_MOE_DYNAMIC_LRU_MIN_HOT_EXPERTS {
        k_hot - TIERED_MOE_DYNAMIC_LRU_SLOTS
    } else if k_hot >= 32 {
        k_hot - 16
    } else if cpu_bridge_enabled {
        k_hot
    } else {
        k_hot.saturating_sub(16)
    }
}

/// Computes the resident hot-slot boundary (`0..limit`) treated as prefill hits in
/// `HotExpertCache::prefill_hot_limit()`.
///
/// Always clamped to at least `k_static_pinned` (and at most `k_hot`) so permanently
/// VRAM-resident static experts excluded from a cold-only `HostExpertStore` are never
/// classified as prefill misses.
#[inline]
pub fn compute_prefill_hot_limit(
    k_hot: usize,
    local_experts: usize,
    has_cpu_bridge: bool,
    k_static: usize,
    k_static_pinned: usize,
) -> usize {
    let limit = if k_hot >= local_experts {
        k_hot
    } else if has_cpu_bridge {
        if k_static <= 1 { k_hot } else { k_static }
    } else if k_hot > TIERED_MOE_GPU_LRU_TAIL_SLOTS {
        k_hot - TIERED_MOE_GPU_LRU_TAIL_SLOTS
    } else {
        k_hot
    };
    limit.max(k_static_pinned).min(k_hot)
}

/// Builds the compact per-layer `local_to_host_slot[le]` indirection table and ordered list of
/// cold global expert IDs to retain in `HostExpertStore`.
///
/// Experts listed in `static_experts` are mapped to `-1` (permanently resident in VRAM with no
/// host copy); all remaining local experts in `expert_ids` are packed sequentially into host
/// slots `0..cold_global_ids.len()`.
pub fn build_cold_host_slot_map(
    expert_ids: Range<usize>,
    static_experts: &[usize],
) -> (Vec<i32>, Vec<usize>) {
    let local_count = expert_ids.len();
    let local_start = expert_ids.start;
    let mut is_static = vec![false; local_count];
    for &ge in static_experts {
        if expert_ids.contains(&ge) {
            is_static[ge - local_start] = true;
        }
    }
    let mut local_to_host_slot = vec![-1i32; local_count];
    let mut cold_global_ids = Vec::with_capacity(local_count);
    for (le, &st) in is_static.iter().enumerate() {
        if !st {
            local_to_host_slot[le] = cold_global_ids.len() as i32;
            cold_global_ids.push(local_start + le);
        }
    }
    (local_to_host_slot, cold_global_ids)
}

/// Execution policy for tiered 512-expert MoE layers on multi-token prefill batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeOffloadMode {
    /// Automatically selects `GpuLru` when unique active local experts fit in `K_hot`
    /// and cold misses fit in `stage_capacity` for small batches (`<= 32` tokens), or
    /// `StreamedPrefill` otherwise.
    Auto,
    /// Dynamic GPU LRU slot replacement via single-DMA H2D transfer + device unpack.
    /// Automatically falls back to `StreamedPrefill` if a batch activates `> K_hot` unique local experts.
    GpuLru,
    /// Executes hot experts in Pass 0 and streams cold experts through double-buffered
    /// H2D + compute staging arenas (`stage_buf[0..2]`), co-scheduling sparse cold experts
    /// on the SIMD CPU bridge when registered.
    StreamedPrefill,
}

#[cfg(feature = "cuda")]
mod engine;
#[cfg(feature = "cuda")]
mod host_store;

#[cfg(feature = "cuda")]
pub use engine::{LayerTieredMoe, RankTieredMoe, TieredMoeEngine};
#[cfg(feature = "cuda")]
pub use host_store::{DeviceExpertSlotTable, HostExpertStore, HotExpertCache, TieredMoeWorkspace};

#[cfg(test)]
mod tests;
