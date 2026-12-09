//! Named host-side linear combinations of already loaded LoRA updates.

use super::{
    LoraAdapterHost, LoraModuleSpec, LoraSliceWeight, MAX_LORA_ADAPTERS, MAX_LORA_RANK_PAD,
    MoeLoraExpertWeight, PeftConfig, TargetLoraModule,
};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    io,
};

/// A named blend exposing a weighted sum of source LoRA updates as one adapter.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraBlendSpec {
    pub name: String,
    pub members: Vec<LoraBlendMember>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoraBlendMember {
    pub name: String,
    pub scale: f32,
}

impl LoraBlendSpec {
    /// Parses `alias=source[:scale],source[:scale],...`. Omitted scales are 1.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let (name, members) = raw.split_once('=').ok_or_else(|| {
            format!("invalid LoRA blend '{raw}': expected alias=source[:scale],source[:scale]")
        })?;
        let name = name.trim().to_owned();
        let members = members
            .split(',')
            .map(|entry| {
                let (source, scale) = if let Some((source, scale)) = entry.split_once(':') {
                    let scale = scale.trim().parse::<f32>().map_err(|_| {
                        format!(
                            "LoRA blend '{name}': invalid scale '{scale}' for source '{}'",
                            source.trim()
                        )
                    })?;
                    (source, scale)
                } else {
                    (entry, 1.0)
                };
                Ok(LoraBlendMember {
                    name: source.trim().to_owned(),
                    scale,
                })
            })
            .collect::<Result<_, String>>()?;
        let blend = Self { name, members };
        blend.validate_members()?;
        Ok(blend)
    }

    fn validate_members(&self) -> Result<(), String> {
        let name = &self.name;
        if !valid_name(name) {
            return Err(format!(
                "invalid LoRA blend name '{name}': expected a non-empty name without '=', ',' or ':'"
            ));
        }
        if self.members.len() < 2 {
            return Err(format!(
                "LoRA blend '{name}': expected at least two distinct sources"
            ));
        }
        let mut seen = HashSet::new();
        let mut enabled = false;
        for member in &self.members {
            let source = member.name.as_str();
            if !valid_name(source) {
                return Err(format!(
                    "LoRA blend '{name}': invalid source name '{source}'"
                ));
            }
            if !seen.insert(source) {
                return Err(format!("LoRA blend '{name}': duplicate source '{source}'"));
            }
            if !member.scale.is_finite() {
                return Err(format!(
                    "LoRA blend '{name}': scale for source '{source}' must be finite"
                ));
            }
            enabled |= member.scale != 0.0;
        }
        if !enabled {
            return Err(format!(
                "LoRA blend '{name}': at least one source scale must be nonzero"
            ));
        }
        Ok(())
    }
}

fn valid_name(name: &str) -> bool {
    !name.is_empty() && name == name.trim() && !name.contains(['=', ',', ':'])
}

/// Checks the adapter slot budget and that all listed members name declared source adapters.
/// Blend aliases cannot refer to other blends, including blends declared later.
pub fn validate_lora_blends(
    sources: &[LoraModuleSpec],
    blends: &[LoraBlendSpec],
) -> Result<(), String> {
    if sources.len().saturating_add(blends.len()) > MAX_LORA_ADAPTERS {
        return Err(format!(
            "cannot load more than {MAX_LORA_ADAPTERS} LoRA adapters (sources and blends combined)"
        ));
    }
    let mut source_names = HashSet::new();
    for source in sources {
        if !source_names.insert(source.name.as_str()) {
            return Err(format!("duplicate LoRA source name '{}'", source.name));
        }
    }
    let mut blend_names = HashSet::new();
    for blend in blends {
        blend.validate_members()?;
        let alias = blend.name.to_ascii_lowercase();
        // The adapter registry also resolves aliases case-insensitively as a fallback.
        if sources
            .iter()
            .any(|source| source.name.eq_ignore_ascii_case(&alias))
            || !blend_names.insert(alias)
        {
            return Err(format!(
                "LoRA blend name '{}' collides with an adapter or blend name",
                blend.name
            ));
        }
    }
    for blend in blends {
        for member in &blend.members {
            if blend_names.contains(&member.name.to_ascii_lowercase()) {
                return Err(format!(
                    "LoRA blend '{}': source '{}' is a blend; recursive blend references are not supported",
                    blend.name, member.name
                ));
            }
            if !source_names.contains(member.name.as_str()) {
                return Err(format!(
                    "LoRA blend '{}': undeclared source adapter '{}'",
                    blend.name, member.name
                ));
            }
        }
    }
    Ok(())
}

type Contribution<'a, W> = (&'a LoraBlendMember, &'a W);

/// Constructs an independent adapter implementing `sum(scale_i * B_i * A_i)`.
/// The input weights already include their PEFT scaling; only the blend scales
/// are applied here. Pass the loaded source adapters, not other blends.
/// Disabled members must still be declared but contribute no weights or behavior.
pub fn compose_lora_blend(
    blend: &LoraBlendSpec,
    adapters: &[LoraAdapterHost],
) -> io::Result<LoraAdapterHost> {
    blend
        .validate_members()
        .map_err(|message| io::Error::new(io::ErrorKind::InvalidInput, message))?;
    if adapters
        .iter()
        .any(|adapter| adapter.name.eq_ignore_ascii_case(&blend.name))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "LoRA blend name '{}' collides with a loaded adapter name",
                blend.name
            ),
        ));
    }
    let mut dense = BTreeMap::<_, Vec<Contribution<'_, _>>>::new();
    let mut routed = BTreeMap::<_, Vec<Contribution<'_, _>>>::new();
    let mut lm_head = Vec::new();
    for member in &blend.members {
        let mut matches = adapters.iter().filter(|ad| ad.name == member.name);
        let adapter = matches.next().ok_or_else(|| {
            invalid_data(format!(
                "LoRA blend '{}': source adapter '{}' is not loaded",
                blend.name, member.name
            ))
        })?;
        if matches.next().is_some() {
            return Err(invalid_data(format!(
                "LoRA blend '{}': ambiguous source adapter '{}'",
                blend.name, member.name
            )));
        }
        if member.scale == 0.0 {
            continue;
        }
        if !adapter.midloop.is_empty() || adapter.noncausal_full_attention {
            return Err(invalid_data(format!(
                "LoRA blend '{}': source '{}' has unsupported midloop or noncausal attention behavior",
                blend.name, member.name
            )));
        }
        for (&key, weight) in &adapter.layer_weights {
            dense.entry(key).or_default().push((member, weight));
        }
        for (&key, weight) in &adapter.moe_expert_weights {
            routed.entry(key).or_default().push((member, weight));
        }
        if let Some(weight) = &adapter.lm_head_weight {
            lm_head.push((member, weight));
        }
    }
    check_fused_targets(&blend.name, &dense)?;

    let mut max_rank = 1;
    let mut layer_weights = BTreeMap::new();
    for ((layer, target), parts) in dense {
        let context = format!("LoRA blend '{}' layer {layer} {target:?}", blend.name);
        let weight = compose_dense(&context, &parts)?;
        max_rank = max_rank.max(weight.r);
        layer_weights.insert((layer, target), weight);
    }
    let mut moe_expert_weights = BTreeMap::new();
    for ((layer, target), parts) in routed {
        let context = format!("LoRA blend '{}' layer {layer} {target:?}", blend.name);
        let weight = compose_routed(&context, &parts)?;
        max_rank = max_rank.max(weight.r);
        moe_expert_weights.insert((layer, target), weight);
    }
    let lm_head_weight = if lm_head.is_empty() {
        None
    } else {
        let weight = compose_dense(&format!("LoRA blend '{}' lm_head", blend.name), &lm_head)?;
        max_rank = max_rank.max(weight.r);
        Some(weight)
    };

    Ok(LoraAdapterHost {
        name: blend.name.clone(),
        raw_path: format!("blend:{}", blend.name),
        dir: Default::default(),
        // This metadata has no on-disk PEFT counterpart. Scaling is already in B.
        config: PeftConfig {
            r: max_rank,
            lora_alpha: max_rank as f32,
            peft_type: Some("LORA".into()),
            bias: None,
            use_rslora: false,
            use_dora: false,
            fan_in_fan_out: false,
            rank_pattern: HashMap::new(),
            alpha_pattern: HashMap::new(),
            modules_to_save: None,
            base_model_name_or_path: None,
        },
        layer_weights,
        moe_expert_weights,
        lm_head_weight,
        midloop: Vec::new(),
        noncausal_full_attention: false,
    })
}

fn check_fused_targets(
    name: &str,
    dense: &BTreeMap<(usize, TargetLoraModule), Vec<Contribution<'_, LoraSliceWeight>>>,
) -> io::Result<()> {
    use TargetLoraModule::*;
    // Mirror the fused/split groups in pack_fused_or_split_for_adapters.
    for &(layer, target) in dense.keys() {
        let splits: &[TargetLoraModule] = match target {
            QkvProj => &[QProj, KProj, VProj],
            InProjQkvz => &[InProjQkv, InProjZ],
            InProjBa => &[InProjB, InProjA],
            GateUpProj => &[GateProj, UpProj],
            SharedGateUpProj => &[SharedGateProj, SharedUpProj],
            _ => continue,
        };
        if let Some(split) = splits
            .iter()
            .find(|&&split| dense.contains_key(&(layer, split)))
        {
            return Err(invalid_data(format!(
                "LoRA blend '{name}' layer {layer}: cannot mix fused {target:?} and split {split:?} weights for the same projection"
            )));
        }
    }
    Ok(())
}

fn invalid_data(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn add_rank(context: &str, total: usize, rank: usize) -> io::Result<usize> {
    let sum = total.saturating_add(rank);
    if rank == 0 || sum > MAX_LORA_RANK_PAD {
        return Err(invalid_data(format!(
            "{context}: invalid source rank {rank} or combined rank {sum} exceeds limit {MAX_LORA_RANK_PAD}"
        )));
    }
    Ok(sum)
}

fn append_scaled_b(
    context: &str,
    member: &LoraBlendMember,
    dst: &mut Vec<f32>,
    src: &[f32],
) -> io::Result<()> {
    for &value in src {
        let scaled = value * member.scale;
        // Round-to-nearest-even FP16 overflows at 65520 (max finite is 65504).
        if !scaled.is_finite() || scaled.abs() >= 65_520.0 {
            return Err(invalid_data(format!(
                "{context}: scaled B from source '{}' (scale {}) is non-finite or overflows FP16",
                member.name, member.scale
            )));
        }
        dst.push(scaled);
    }
    Ok(())
}

fn tensor_len(context: &str, rows: usize, cols: usize) -> io::Result<usize> {
    rows.checked_mul(cols)
        .filter(|&len| len <= isize::MAX as usize / size_of::<f32>())
        .ok_or_else(|| invalid_data(format!("{context}: tensor dimensions are too large")))
}

fn compose_dense(
    context: &str,
    parts: &[Contribution<'_, LoraSliceWeight>],
) -> io::Result<LoraSliceWeight> {
    let (_, first) = parts[0];
    let (in_features, out_features) = (first.in_features, first.out_features);
    let mut r = 0;
    for &(member, weight) in parts {
        r = add_rank(context, r, weight.r)?;
        if in_features == 0
            || out_features == 0
            || (weight.in_features, weight.out_features) != (in_features, out_features)
            || weight.r.checked_mul(in_features) != Some(weight.a_f32.len())
            || weight.r.checked_mul(out_features) != Some(weight.b_f32.len())
        {
            return Err(invalid_data(format!(
                "{context}: incompatible weight shape for source '{}' (expected in={in_features}, out={out_features})",
                member.name
            )));
        }
    }
    let mut a_f32 = Vec::with_capacity(tensor_len(context, r, in_features)?);
    let mut b_f32 = Vec::with_capacity(tensor_len(context, r, out_features)?);
    // A concatenates whole matrices vertically; B concatenates along each output row.
    for &(_, weight) in parts {
        a_f32.extend_from_slice(&weight.a_f32);
    }
    for row in 0..out_features {
        for &(member, weight) in parts {
            append_scaled_b(
                context,
                member,
                &mut b_f32,
                &weight.b_f32[row * weight.r..(row + 1) * weight.r],
            )?;
        }
    }
    Ok(LoraSliceWeight {
        r,
        in_features,
        out_features,
        a_f32,
        b_f32,
    })
}

fn compose_routed(
    context: &str,
    parts: &[Contribution<'_, MoeLoraExpertWeight>],
) -> io::Result<MoeLoraExpertWeight> {
    let (_, first) = parts[0];
    let (num_experts, in_features, out_features) =
        (first.num_experts, first.in_features, first.out_features);
    let mut r = 0;
    for &(member, weight) in parts {
        r = add_rank(context, r, weight.r)?;
        let rows = tensor_len(context, num_experts, weight.r)?;
        if num_experts == 0
            || in_features == 0
            || out_features == 0
            || (weight.num_experts, weight.in_features, weight.out_features)
                != (num_experts, in_features, out_features)
            || rows.checked_mul(in_features) != Some(weight.a_f32.len())
            || rows.checked_mul(out_features) != Some(weight.b_t_f32.len())
        {
            return Err(invalid_data(format!(
                "{context}: incompatible routed weight shape for source '{}' (expected experts={num_experts}, in={in_features}, out={out_features})",
                member.name
            )));
        }
    }
    let rows = tensor_len(context, num_experts, r)?;
    let mut a_f32 = Vec::with_capacity(tensor_len(context, rows, in_features)?);
    let mut b_t_f32 = Vec::with_capacity(tensor_len(context, rows, out_features)?);
    // Both matrices are expert-major; interleave the rank blocks within each expert.
    for expert in 0..num_experts {
        for &(member, weight) in parts {
            let a_stride = weight.r * in_features;
            let b_stride = weight.r * out_features;
            a_f32.extend_from_slice(&weight.a_f32[expert * a_stride..(expert + 1) * a_stride]);
            append_scaled_b(
                context,
                member,
                &mut b_t_f32,
                &weight.b_t_f32[expert * b_stride..(expert + 1) * b_stride],
            )?;
        }
    }
    Ok(MoeLoraExpertWeight {
        num_experts,
        r,
        in_features,
        out_features,
        a_f32,
        b_t_f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use TargetLoraModule::*;

    fn spec(raw: &str) -> LoraBlendSpec {
        LoraBlendSpec::parse(raw).unwrap()
    }

    fn sources(names: &[&str]) -> Vec<LoraModuleSpec> {
        names
            .iter()
            .map(|name| LoraModuleSpec::parse(name).unwrap())
            .collect()
    }

    #[test]
    fn parses_default_signed_and_disabled_scales_with_repo_names() {
        let blend = spec(" mix = owner/heretic/subfolder, atticus : -2.5 , third : -0 ");
        assert_eq!(blend.name, "mix");
        assert_eq!(
            blend.members,
            vec![
                LoraBlendMember {
                    name: "owner/heretic/subfolder".into(),
                    scale: 1.0
                },
                LoraBlendMember {
                    name: "atticus".into(),
                    scale: -2.5
                },
                LoraBlendMember {
                    name: "third".into(),
                    scale: -0.0
                },
            ]
        );
        assert!(
            validate_lora_blends(
                &sources(&["owner/heretic/subfolder", "atticus", "third"]),
                &[blend]
            )
            .is_ok()
        );
    }

    #[test]
    fn rejects_malformed_specs() {
        for raw in [
            "",
            "a,b",
            "=a,b",
            "x=a",
            "x=,b",
            "x=a,b,",
            "x=a,a:0",
            "x=a:0,b:-0",
            "x=a:,b",
            "x=a:NaN,b",
            "x=a:inf,b",
            "x=a:1e100,b",
            "x=a:1:2,b",
            "x=a=b,c",
            "x:y=a,b",
        ] {
            assert!(LoraBlendSpec::parse(raw).is_err(), "accepted {raw:?}");
        }
    }

    #[test]
    fn validates_source_names_recursion_collisions_and_slot_limit() {
        let declarations = sources(&["a", "b"]);
        for (blends, diagnostic) in [
            (vec![spec("mix=a,missing:0")], "undeclared source"),
            (vec![spec("mix=a,mix:0")], "recursive"),
            (vec![spec("mix=a,later"), spec("later=a,b")], "recursive"),
            (vec![spec("A=a,b")], "collides"),
            (vec![spec("mix=a,b"), spec("MIX=a,b")], "collides"),
        ] {
            let err = validate_lora_blends(&declarations, &blends).unwrap_err();
            assert!(err.contains(diagnostic), "{err}");
        }
        let mut declarations = declarations;
        for i in 2..MAX_LORA_ADAPTERS - 1 {
            declarations.push(LoraModuleSpec::parse(&format!("source-{i}")).unwrap());
        }
        assert!(validate_lora_blends(&declarations, &[spec("mix=a,b")]).is_ok());
        assert!(
            validate_lora_blends(&declarations, &[spec("mix=a,b"), spec("another=a,b")])
                .unwrap_err()
                .contains("62")
        );
    }

    fn adapter(name: &str) -> LoraAdapterHost {
        LoraAdapterHost {
            name: name.into(),
            raw_path: name.into(),
            dir: name.into(),
            // Non-unity PEFT metadata: the host B values below are already pre-scaled.
            config: serde_json::from_str(r#"{"r":1,"lora_alpha":8}"#).unwrap(),
            layer_weights: BTreeMap::new(),
            moe_expert_weights: BTreeMap::new(),
            lm_head_weight: None,
            midloop: Vec::new(),
            noncausal_full_attention: false,
        }
    }

    fn dense_weight(a: &[f32], b: &[f32]) -> LoraSliceWeight {
        LoraSliceWeight {
            r: a.len() / 2,
            in_features: 2,
            out_features: 2,
            a_f32: a.into(),
            b_f32: b.into(),
        }
    }

    fn dense_update(w: &LoraSliceWeight, x: [f32; 2]) -> [f32; 2] {
        let ax: Vec<f32> = w
            .a_f32
            .as_chunks::<2>()
            .0
            .iter()
            .map(|a| a[0] * x[0] + a[1] * x[1])
            .collect();
        std::array::from_fn(|out| (0..w.r).map(|k| w.b_f32[out * w.r + k] * ax[k]).sum())
    }

    #[test]
    fn dense_and_lm_head_sum_prescaled_updates_without_normalizing() {
        let mut a = adapter("a");
        let mut b = adapter("b");
        let wa = dense_weight(&[1., 2.], &[3., 4.]);
        let wb = dense_weight(&[2., 3., 5., 7.], &[11., 13., 17., 19.]);
        a.layer_weights.insert((0, OProj), wa.clone());
        b.layer_weights.insert((0, OProj), wb.clone());
        a.lm_head_weight = Some(wa.clone());
        b.lm_head_weight = Some(wb.clone());
        let adapters = [b, a]; // Blending follows spec order, not adapter load order.
        for (raw, scale_b) in [("mix=a,b", 1.0), ("mix=a:1,b:-0.5", -0.5)] {
            let blend = compose_lora_blend(&spec(raw), &adapters).unwrap();
            assert_eq!(blend.name, "mix");
            let x = [1., 2.];
            let xa = dense_update(&wa, x);
            let xb = dense_update(&wb, x);
            let expected = std::array::from_fn(|out| xa[out] + scale_b * xb[out]);
            for w in [
                blend.get_layer_module(0, OProj).unwrap(),
                blend.lm_head_weight.as_ref().unwrap(),
            ] {
                assert_eq!(w.r, 3);
                assert_eq!(w.a_f32, vec![1., 2., 2., 3., 5., 7.]);
                assert_eq!(
                    w.b_f32,
                    vec![
                        3.,
                        11. * scale_b,
                        13. * scale_b,
                        4.,
                        17. * scale_b,
                        19. * scale_b
                    ]
                );
                assert_eq!(dense_update(w, x), expected);
            }
        }
        assert_eq!(
            adapters[0].get_layer_module(0, OProj).unwrap().b_f32,
            wb.b_f32
        );
        assert_eq!(
            adapters[1].get_layer_module(0, OProj).unwrap().b_f32,
            wa.b_f32
        );
    }

    #[test]
    fn disjoint_targets_form_union_and_zero_scale_removes_targets_and_rank() {
        let mut a = adapter("a");
        let mut b = adapter("b");
        let weight = dense_weight(&[1., 2.], &[3., 4.]);
        a.layer_weights.insert((0, QkvProj), weight.clone());
        b.layer_weights.insert((1, QProj), weight.clone());
        b.layer_weights.insert((0, QkvProj), weight);
        let adapters = [a, b];
        let both = compose_lora_blend(&spec("mix=a,b"), &adapters).unwrap();
        assert_eq!(both.layer_weights.len(), 2);
        assert_eq!(both.get_layer_module(0, QkvProj).unwrap().r, 2);
        assert_eq!(both.get_layer_module(1, QProj).unwrap().r, 1);
        let single = compose_lora_blend(&spec("mix=a,b:0"), &adapters).unwrap();
        assert_eq!(single.layer_weights.len(), 1);
        assert_eq!(single.get_layer_module(0, QkvProj).unwrap().r, 1);
    }

    fn routed_weight(r: usize, a: &[f32], b_t: &[f32]) -> MoeLoraExpertWeight {
        MoeLoraExpertWeight {
            num_experts: 2,
            r,
            in_features: 2,
            out_features: 2,
            a_f32: a.into(),
            b_t_f32: b_t.into(),
        }
    }

    fn routed_update(w: &MoeLoraExpertWeight, expert: usize, x: [f32; 2]) -> [f32; 2] {
        std::array::from_fn(|out| {
            (expert * w.r..(expert + 1) * w.r)
                .map(|k| {
                    w.b_t_f32[k * 2 + out] * (w.a_f32[k * 2] * x[0] + w.a_f32[k * 2 + 1] * x[1])
                })
                .sum()
        })
    }

    #[test]
    fn routed_blend_concatenates_rank_within_experts_for_distinct_scales() {
        let wa = routed_weight(1, &[1., 2., 3., 4.], &[5., 6., 7., 8.]);
        let wb = routed_weight(
            2,
            &[2., 3., 4., 5., 6., 7., 8., 9.],
            &[11., 12., 13., 14., 15., 16., 17., 18.],
        );
        let mut a = adapter("a");
        let mut b = adapter("b");
        a.moe_expert_weights
            .insert((3, MoeExpertsDownProj), wa.clone());
        b.moe_expert_weights
            .insert((3, MoeExpertsDownProj), wb.clone());
        let blend = compose_lora_blend(&spec("mix=a:2,b:-0.5"), &[a, b]).unwrap();
        let w = blend.get_layer_moe_module(3, MoeExpertsDownProj).unwrap();
        assert_eq!((w.num_experts, w.r), (2, 3));
        assert_eq!(
            w.a_f32,
            vec![1., 2., 2., 3., 4., 5., 3., 4., 6., 7., 8., 9.]
        );
        assert_eq!(
            w.b_t_f32,
            vec![
                10., 12., -5.5, -6., -6.5, -7., 14., 16., -7.5, -8., -8.5, -9.
            ]
        );
        let x = [2., -3.];
        for expert in 0..2 {
            let xa = routed_update(&wa, expert, x);
            let xb = routed_update(&wb, expert, x);
            assert_eq!(
                routed_update(w, expert, x),
                std::array::from_fn(|out| 2.0 * xa[out] - 0.5 * xb[out])
            );
        }
    }

    #[test]
    fn combined_rank_limit_applies_to_dense_and_per_expert_routed_weights() {
        let mut a = adapter("a");
        let mut b = adapter("b");
        let r = MAX_LORA_RANK_PAD / 2;
        let dense = |r| dense_weight(&vec![1.; r * 2], &vec![1.; r * 2]);
        let routed = |r| routed_weight(r, &vec![1.; r * 4], &vec![1.; r * 4]);
        a.lm_head_weight = Some(dense(r));
        b.lm_head_weight = Some(dense(r));
        a.moe_expert_weights
            .insert((0, MoeExpertsDownProj), routed(r));
        b.moe_expert_weights
            .insert((0, MoeExpertsDownProj), routed(r));
        let mut adapters = [a, b];
        let blend = spec("mix=a,b");
        assert_eq!(
            compose_lora_blend(&blend, &adapters).unwrap().config.r,
            MAX_LORA_RANK_PAD
        );
        adapters[1].lm_head_weight = Some(dense(r + 1));
        let err = compose_lora_blend(&blend, &adapters)
            .unwrap_err()
            .to_string();
        assert!(err.contains("lm_head") && err.contains("rank 513"), "{err}");
        adapters[1]
            .moe_expert_weights
            .insert((0, MoeExpertsDownProj), routed(r + 1));
        let err = compose_lora_blend(&blend, &adapters)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("MoeExpertsDownProj") && err.contains("rank 513"),
            "{err}"
        );
    }

    #[test]
    fn rejects_overflow_in_scaled_b_and_incompatible_shapes() {
        let mut a = adapter("a");
        let mut b = adapter("b");
        a.layer_weights
            .insert((0, OProj), dense_weight(&[1., 2.], &[32_760., 1.]));
        b.layer_weights
            .insert((0, OProj), dense_weight(&[1., 2.], &[3., 4.]));
        let mut adapters = [a, b];
        assert!(compose_lora_blend(&spec("mix=a,b"), &adapters).is_ok());
        let err = compose_lora_blend(&spec("mix=a:-2,b"), &adapters)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("OProj") && err.contains("source 'a'") && err.contains("overflows FP16"),
            "{err}"
        );
        adapters[1]
            .layer_weights
            .get_mut(&(0, OProj))
            .unwrap()
            .out_features = 1;
        let err = compose_lora_blend(&spec("mix=a,b"), &adapters)
            .unwrap_err()
            .to_string();
        assert!(err.contains("shape") && err.contains("source 'b'"), "{err}");
    }

    #[test]
    fn rejects_fused_and_split_weights_for_the_same_layer_projection() {
        for (fused, split) in [
            (QkvProj, VProj),
            (InProjQkvz, InProjQkv),
            (InProjBa, InProjA),
            (GateUpProj, GateProj),
            (SharedGateUpProj, SharedUpProj),
        ] {
            let mut a = adapter("a");
            let mut b = adapter("b");
            let weight = dense_weight(&[1., 2.], &[3., 4.]);
            a.layer_weights.insert((2, fused), weight.clone());
            b.layer_weights.insert((2, split), weight);
            let adapters = [a, b];
            let err = compose_lora_blend(&spec("mix=a,b"), &adapters)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains(&format!(
                    "layer 2: cannot mix fused {fused:?} and split {split:?}"
                )),
                "{err}"
            );
            assert!(compose_lora_blend(&spec("mix=a,b:0"), &adapters).is_ok());
        }
    }

    #[test]
    fn rejects_missing_sources_and_non_weight_behavior() {
        let a = adapter("a");
        let b = adapter("b");
        let mut adapters = [a, b];
        let blend = spec("mix=a,b");
        assert!(
            compose_lora_blend(&blend, &adapters[..1])
                .unwrap_err()
                .to_string()
                .contains("source adapter 'b' is not loaded")
        );
        adapters[1].midloop.push((0, 1, 2));
        assert!(
            compose_lora_blend(&blend, &adapters)
                .unwrap_err()
                .to_string()
                .contains("unsupported midloop")
        );
        adapters[1].midloop.clear();
        adapters[1].noncausal_full_attention = true;
        assert!(compose_lora_blend(&spec("mix=a,b:0"), &adapters).is_ok());
        assert!(
            compose_lora_blend(&blend, &adapters)
                .unwrap_err()
                .to_string()
                .contains("noncausal attention")
        );
    }
}
