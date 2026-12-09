//! Startup preflight for LoRA stacks that include named blends.
use super::*;

pub(crate) fn load_lora_module(spec: &LoraModuleSpec) -> io::Result<LoraAdapterHost> {
    let dir = match &spec.resolved_dir {
        Some(dir) => dir.clone(),
        None => resolve_cached_or_local_lora_dir(&spec.path, spec.revision.as_deref())?,
    };
    LoraAdapterHost::load_from_dir(&spec.name, &spec.path, &dir)
}

pub(crate) fn has_decision_profile(dir: &Path, archive: &SafetensorsArchive) -> bool {
    dir.join("decision_config.json").is_file()
        || dir.join("readout.safetensors").is_file()
        || dir.join("joint_config.json").is_file()
        || archive.contains("readout.weight")
        || archive.contains("weight")
}

pub(crate) fn load_lora_blend_stack(
    modules: &[LoraModuleSpec],
    blends: &[LoraBlendSpec],
) -> io::Result<Vec<LoraAdapterHost>> {
    validate_lora_blends(modules, blends)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let mut adapters = Vec::with_capacity(modules.len() + blends.len());
    for spec in modules {
        let adapter = load_lora_module(spec)?;
        if blends.iter().any(|blend| {
            blend
                .members
                .iter()
                .any(|member| member.name == spec.name && member.scale != 0.0)
        }) {
            let archive = SafetensorsArchive::open(&adapter.dir.join("adapter_model.safetensors"))?;
            if has_decision_profile(&adapter.dir, &archive) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "LoRA adapter '{}' has a decision profile and cannot be blended",
                        spec.name
                    ),
                ));
            }
        }
        adapters.push(adapter);
    }
    // Append in CLI order on every replica so registry IDs are stable for DP prefix routing.
    for blend in blends {
        adapters.push(compose_lora_blend(blend, &adapters[..modules.len()])?);
    }
    Ok(adapters)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum PackedTarget {
    AttentionQkv,
    AttentionOut,
    GdnQkvz,
    GdnBa,
    GdnOut,
    GateUp,
    Down,
    SharedGateUp,
    SharedDown,
    MoeDown,
    LmHead,
}

impl From<TargetLoraModule> for PackedTarget {
    fn from(target: TargetLoraModule) -> Self {
        use TargetLoraModule::*;
        match target {
            QProj | KProj | VProj | QkvProj => Self::AttentionQkv,
            OProj => Self::AttentionOut,
            InProjQkv | InProjZ | InProjQkvz => Self::GdnQkvz,
            InProjB | InProjA | InProjBa => Self::GdnBa,
            OutProj => Self::GdnOut,
            GateProj | UpProj | GateUpProj => Self::GateUp,
            DownProj => Self::Down,
            SharedGateProj | SharedUpProj | SharedGateUpProj => Self::SharedGateUp,
            SharedDownProj => Self::SharedDown,
            MoeExpertsDownProj => Self::MoeDown,
            LmHead => Self::LmHead,
        }
    }
}

impl PackedTarget {
    // Match the sharded shapes in attach_lora_to_rank. Packed split projections
    // still cover the entire fused projection even if only one slice has weights.
    fn dims(self, cfg: &ModelConfig, tp: usize) -> (usize, usize) {
        let h = cfg.hidden_size;
        let q = cfg.num_attention_heads / tp * cfg.head_dim;
        let kv = cfg.local_kv_heads(tp) * cfg.head_dim;
        let v_heads = cfg.linear_num_value_heads / tp;
        let v = v_heads * cfg.linear_value_head_dim;
        let intermediate = cfg.intermediate_size / tp;
        let shared = cfg.shared_expert_intermediate_size / tp;
        match self {
            Self::AttentionQkv => (2 * (q + kv), h),
            Self::AttentionOut => (h, q),
            Self::GdnQkvz => (
                2 * (cfg.linear_num_key_heads / tp * cfg.linear_key_head_dim + v),
                h,
            ),
            Self::GdnBa => (2 * v_heads, h),
            Self::GdnOut => (h, v),
            Self::GateUp => (2 * intermediate, h),
            Self::Down => (h, intermediate),
            Self::SharedGateUp => (2 * shared, h),
            Self::SharedDown => (h, shared),
            Self::MoeDown => (h, cfg.moe_intermediate_size / tp),
            Self::LmHead => (cfg.vocab_size / tp, h),
        }
    }
}

#[derive(Default)]
struct ProjectionPacking {
    active_adapters: usize,
    rank_pad: usize,
}

impl ProjectionPacking {
    fn add_adapter(&mut self, rank: usize) {
        if rank > 0 {
            self.active_adapters += 1;
            self.rank_pad = self.rank_pad.max(rank);
        }
    }
}

/// Count only the adapters that contribute to each packed projection. A blend can
/// still raise the shared rank stride for those contributors, so raw bytes are not enough.
/// Only used with blends, so the existing reserve path stays intact for plain adapters.
pub(crate) fn estimate_blended_lora_reserve(
    adapters: &[LoraAdapterHost],
    cfg: &ModelConfig,
    tp: usize,
) -> io::Result<usize> {
    let mut packing: BTreeMap<(usize, PackedTarget), ProjectionPacking> = BTreeMap::new();
    for adapter in adapters {
        let mut projections: BTreeMap<_, Vec<&LoraSliceWeight>> = BTreeMap::new();
        for (&(layer, target), w) in &adapter.layer_weights {
            projections
                .entry((layer, target.into()))
                .or_default()
                .push(w);
        }
        if let Some(w) = &adapter.lm_head_weight {
            projections
                .entry((0, PackedTarget::LmHead))
                .or_default()
                .push(w);
        }
        for (key, slices) in projections {
            // The packer shares A for joint-SVD split targets. Column sharding
            // in these fused projections does not slice A, so the comparison
            // is valid before sharding.
            let rank = slices
                .iter()
                .enumerate()
                .filter(|&(i, w)| {
                    !slices[..i]
                        .iter()
                        .any(|prev| prev.r == w.r && f32_slice_bits_eq(&prev.a_f32, &w.a_f32))
                })
                .map(|(_, w)| w.r)
                .sum::<usize>()
                .next_multiple_of(4);
            if rank > MAX_LORA_RANK_PAD {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "LoRA adapter '{}': packed rank {rank} for layer {} {:?} exceeds {MAX_LORA_RANK_PAD}",
                        adapter.name, key.0, key.1
                    ),
                ));
            }
            packing.entry(key).or_default().add_adapter(rank);
        }
        for (&(layer, _), w) in &adapter.moe_expert_weights {
            packing
                .entry((layer, PackedTarget::MoeDown))
                .or_default()
                .add_adapter(w.r);
        }
    }
    let mut bytes = 64usize * 1024 * 1024;
    let mut max_rank_pad = 4;
    for ((_, target), layout) in packing {
        let (n, k) = target.dims(cfg, tp);
        let slots = layout.active_adapters * layout.rank_pad;
        let (n, k, slots) = if target == PackedTarget::MoeDown {
            // Routed weights are already at their physical dimensions, and use a
            // separate shrink/expand kernel without the shared decode workspace.
            (n, k, slots.saturating_mul(cfg.num_experts))
        } else {
            max_rank_pad = max_rank_pad.max(layout.rank_pad);
            // The largest physical dimensions are the Hadamard/Marlin padded ones.
            (
                n.next_multiple_of(crate::model::MARLIN_TILE_N),
                k.next_multiple_of(crate::model::MARLIN_TILE_K_W4),
                slots,
            )
        };
        bytes = bytes.saturating_add(packed_lora_matrix_bytes(slots, n, k));
    }
    let max_tokens = crate::scheduler::DEFAULT_MAX_NUM_BATCHED_TOKENS.max(6144);
    Ok(bytes.saturating_add(max_tokens * max_rank_pad * 4))
}
