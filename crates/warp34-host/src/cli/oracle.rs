use super::*;

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn tensor_diff_metrics(a: &[f32], b: &[f32]) -> (f32, f64, f64) {
    let mut max_abs = 0.0f32;
    let mut err_sq = 0.0f64;
    let mut a_sq = 0.0f64;
    let mut b_sq = 0.0f64;
    let mut dot = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
        let xf = f64::from(x);
        let yf = f64::from(y);
        err_sq += (xf - yf) * (xf - yf);
        a_sq += xf * xf;
        b_sq += yf * yf;
        dot += xf * yf;
    }
    let rel_l2 = (err_sq / b_sq.max(1e-30)).sqrt();
    let denom = (a_sq * b_sq).sqrt();
    let cosine = if denom > 1e-30 {
        dot / denom
    } else if a_sq <= 1e-30 && b_sq <= 1e-30 {
        1.0
    } else {
        0.0
    };
    (max_abs, rel_l2, cosine)
}

#[cfg(any(test, feature = "cuda"))]
const GOLDEN_STRICT_MAX_REL_L2: f64 = 0.05;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_STRICT_MIN_LAST_COSINE: f64 = 0.998;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_MM_MAX_FULL_REL_L2: f64 = 0.16;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_MM_MIN_ROW_COSINE: f64 = 0.70;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_MOE_SUBLAYER_MAX_FULL_REL_L2: f64 = 0.55;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_MOE_SUBLAYER_MIN_FULL_COSINE: f64 = 0.85;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_MOE_RESIDUAL_MAX_FULL_REL_L2: f64 = 0.35;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_MOE_RESIDUAL_MIN_FULL_COSINE: f64 = 0.94;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_MOE_SUBLAYER_MAX_LAST_REL_L2: f64 = 0.30;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_MOE_SUBLAYER_MIN_LAST_COSINE: f64 = 0.95;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_MOE_MM_FINAL_MAX_LAST_REL_L2: f64 = 0.22;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_MOE_MM_FINAL_MIN_LAST_COSINE: f64 = 0.975;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_MOE_MM_LAYER_MAX_LAST_REL_L2: f64 = 0.30;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_MOE_MM_LAYER_MIN_LAST_COSINE: f64 = 0.955;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_MOE_TEXT_RESIDUAL_MAX_LAST_REL_L2: f64 = 0.22;
#[cfg(any(test, feature = "cuda"))]
const GOLDEN_MOE_TEXT_RESIDUAL_MIN_LAST_COSINE: f64 = 0.975;

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn evaluate_golden_tensor_diff(
    name: &str,
    shape: &[usize],
    vals: &[f32],
    ref_vals: &[f32],
    is_multimodal: bool,
) -> Result<(f32, f64, f64), String> {
    if vals.len() != ref_vals.len() {
        return Err(format!(
            "dump-diff golden length mismatch on {name}: got {}, expected {}",
            vals.len(),
            ref_vals.len()
        ));
    }
    let expected_len = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| format!("dump-diff golden shape overflow on {name}: {shape:?}"))?;
    if !shape.is_empty() && expected_len != vals.len() {
        return Err(format!(
            "dump-diff golden shape mismatch on {name}: shape {shape:?} implies {expected_len}, got {}",
            vals.len()
        ));
    }
    let (d, full_rel, full_cos) = tensor_diff_metrics(vals, ref_vals);
    let is_deep_mm_layer = is_multimodal
        && shape.len() == 2
        && shape[0] > 1
        && shape[1] > 0
        && (name == "final_norm" || (name.starts_with("layer_") && name != "layer_0_hidden_after"));
    if is_deep_mm_layer {
        if full_rel > GOLDEN_MM_MAX_FULL_REL_L2 {
            return Err(format!(
                "dump-diff multimodal full-sequence envelope failed on {name}: full_rel_l2={full_rel:.6}"
            ));
        }
        let cols = shape[1];
        for r in 0..shape[0] {
            let row_start = r * cols;
            let row_end = row_start + cols;
            let (_, row_rel, row_cos) =
                tensor_diff_metrics(&vals[row_start..row_end], &ref_vals[row_start..row_end]);
            if row_cos < GOLDEN_MM_MIN_ROW_COSINE {
                return Err(format!(
                    "dump-diff multimodal row {r} cosine failed on {name}: row_rel_l2={row_rel:.6} row_cosine={row_cos:.6}"
                ));
            }
        }
        let last_start = (shape[0] - 1) * cols;
        let (last_d, last_rel, last_cos) =
            tensor_diff_metrics(&vals[last_start..], &ref_vals[last_start..]);
        if last_rel > GOLDEN_STRICT_MAX_REL_L2 || last_cos < GOLDEN_STRICT_MIN_LAST_COSINE {
            return Err(format!(
                "dump-diff multimodal prompt-end check failed on {name}: last_rel_l2={last_rel:.6} last_cosine={last_cos:.6}"
            ));
        }
        Ok((d.max(last_d), last_rel, full_cos.min(last_cos)))
    } else {
        if full_rel > GOLDEN_STRICT_MAX_REL_L2 {
            return Err(format!(
                "dump-diff golden check failed on {name}: rel_l2={full_rel:.6} cosine={full_cos:.6}"
            ));
        }
        Ok((d, full_rel, full_cos))
    }
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn evaluate_moe_or_golden_tensor_diff(
    name: &str,
    shape: &[usize],
    vals: &[f32],
    ref_vals: &[f32],
    is_multimodal: bool,
    is_moe: bool,
) -> Result<(f32, f64, f64), String> {
    // Diagnostic: trace every tensor's TP1-vs-TP2 drift so a tolerance failure can be read as
    // a profile (lone outlier vs. depth-compounding drift) instead of a single aborting line.
    if std::env::var_os("WARP34_DUMP_DIFF_TRACE").is_some_and(|v| v != "0") {
        if vals.len() == ref_vals.len() {
            let (d, rel, cos) = tensor_diff_metrics(vals, ref_vals);
            eprintln!(
                "[dump-diff trace] {name}: rel_l2={rel:.6} cos={cos:.6} max_abs={d:.6} n={}",
                vals.len()
            );
        } else {
            // zip would silently truncate; say so rather than print misleading metrics.
            eprintln!(
                "[dump-diff trace] {name}: length mismatch {} vs {}",
                vals.len(),
                ref_vals.len()
            );
        }
    }
    let is_deep_post_router = is_moe
        && shape.len() == 2
        && shape[0] > 1
        && shape[1] > 0
        && (matches!(name, "final_norm" | "last_final_hidden_f16")
            || (name.starts_with("layer_") && !name.starts_with("layer_0_")));
    if is_deep_post_router {
        if vals.len() != ref_vals.len() {
            return Err(format!(
                "dump-diff golden length mismatch on {name}: got {}, expected {}",
                vals.len(),
                ref_vals.len()
            ));
        }
        let expected_len = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("dump-diff golden shape overflow on {name}: {shape:?}"))?;
        if expected_len != vals.len() {
            return Err(format!(
                "dump-diff golden shape mismatch on {name}: shape {shape:?} implies {expected_len}, got {}",
                vals.len()
            ));
        }
        let (d, full_rel, full_cos) = tensor_diff_metrics(vals, ref_vals);
        let is_sublayer_delta = name.ends_with("_attn_or_gdn_out") || name.ends_with("_mlp_out");
        let (max_full_rel, min_full_cos) = if is_sublayer_delta {
            (
                GOLDEN_MOE_SUBLAYER_MAX_FULL_REL_L2,
                GOLDEN_MOE_SUBLAYER_MIN_FULL_COSINE,
            )
        } else {
            (
                GOLDEN_MOE_RESIDUAL_MAX_FULL_REL_L2,
                GOLDEN_MOE_RESIDUAL_MIN_FULL_COSINE,
            )
        };
        if full_rel > max_full_rel || full_cos < min_full_cos {
            return Err(format!(
                "dump-diff MoE full-sequence envelope failed on {name}: full_rel_l2={full_rel:.6} full_cosine={full_cos:.6}"
            ));
        }
        let cols = shape[1];
        let last_start = (shape[0] - 1) * cols;
        let (last_d, last_rel, last_cos) =
            tensor_diff_metrics(&vals[last_start..], &ref_vals[last_start..]);
        let (max_last_rel, min_last_cos) = if is_sublayer_delta {
            (
                GOLDEN_MOE_SUBLAYER_MAX_LAST_REL_L2,
                GOLDEN_MOE_SUBLAYER_MIN_LAST_COSINE,
            )
        } else if !is_multimodal {
            (
                GOLDEN_MOE_TEXT_RESIDUAL_MAX_LAST_REL_L2,
                GOLDEN_MOE_TEXT_RESIDUAL_MIN_LAST_COSINE,
            )
        } else if name == "final_norm" {
            (
                GOLDEN_MOE_MM_FINAL_MAX_LAST_REL_L2,
                GOLDEN_MOE_MM_FINAL_MIN_LAST_COSINE,
            )
        } else {
            (
                GOLDEN_MOE_MM_LAYER_MAX_LAST_REL_L2,
                GOLDEN_MOE_MM_LAYER_MIN_LAST_COSINE,
            )
        };
        if last_rel > max_last_rel || last_cos < min_last_cos {
            return Err(format!(
                "dump-diff MoE prompt-end check failed on {name}: last_rel_l2={last_rel:.6} last_cosine={last_cos:.6}"
            ));
        }
        Ok((d.max(last_d), last_rel, full_cos.min(last_cos)))
    } else {
        evaluate_golden_tensor_diff(name, shape, vals, ref_vals, is_multimodal)
    }
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) struct Tp1VsTp2Summary {
    pub max_layer_diff: f32,
    pub target_max_rel_l2: f64,
    pub min_cosine: f64,
    pub drafter_rel_l2: f64,
    pub drafter_cosine: f64,
    pub compared_drafter_hidden: bool,
    /// Raw pre-projection drafter feature tap (`tap_aux_bf16`): the HyperConnection feature
    /// (`StreamMean` mean or `NextBlockAttnMix` `attn_hyper_connection` output) before the
    /// drafter's `fc` + `hidden_norm` collapse it into `drafter_hidden`. It is a small-norm raw
    /// intermediate whose TP-sharded reduction-order drift inflates relative to its norm (the
    /// same effect as the `_attn_or_gdn_out` raw streams above), so it is reported and gated at
    /// the drafter tolerance rather than the strict target gate. The drafter's parity signals
    /// remain `drafter_hidden` and the exact draft tokens.
    pub tap_aux_rel_l2: f64,
    pub tap_aux_cosine: f64,
    pub compared_tap_aux: bool,
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn compare_tp1_vs_tp2_tensors(
    tp1_tensors: &std::collections::HashMap<String, (Vec<usize>, Vec<f32>)>,
    tp2_tensors: &std::collections::HashMap<String, (Vec<usize>, Vec<f32>)>,
    is_multimodal: bool,
    is_moe: bool,
) -> Result<Tp1VsTp2Summary, String> {
    let mut max_layer_diff = 0.0f32;
    let mut target_max_rel_l2 = 0.0f64;
    let mut min_cosine = 1.0f64;
    let mut drafter_rel_l2 = 0.0f64;
    let mut drafter_cosine = 1.0f64;
    let mut compared_drafter_hidden = false;
    let mut tap_aux_rel_l2 = 0.0f64;
    let mut tap_aux_cosine = 1.0f64;
    let mut compared_tap_aux = false;
    let mut names: Vec<&String> = tp1_tensors.keys().collect();
    names.sort_by_key(|name| {
        if *name == "embed" {
            (0u8, 0usize, name.as_str())
        } else if let Some(rest) = name.strip_prefix("layer_")
            && let Some((num, _)) = rest.split_once('_')
            && let Ok(idx) = num.parse::<usize>()
        {
            (1u8, idx, name.as_str())
        } else if *name == "final_norm" {
            (2u8, 0usize, name.as_str())
        } else if *name == "last_final_hidden_f16" {
            (3u8, 0usize, name.as_str())
        } else if *name == "drafter_hidden" {
            (4u8, 0usize, name.as_str())
        } else {
            (5u8, 0usize, name.as_str())
        }
    });
    // Loop-mHC models (e.g. SenseNova-Loop-9B) emit both the raw per-stream `_attn_or_gdn_out`
    // intermediate and its `_mhc_after` mix. The raw stream has a small norm, so its relative
    // drift inflates ~5x on the same absolute error that the mHC mix immediately collapses, and
    // the loop re-applies the block so that inflation compounds across execs. The mix is what
    // feeds the residual stream, so skip a raw stream only when its own sibling mix is present;
    // the loop's leave layer emits `hidden_after` instead, and that raw stream stays compared.
    for name in names {
        let (shape1, vals1) = &tp1_tensors[name];
        if matches!(name.as_str(), "logits" | "logits_last") {
            continue; // logits_buf on rank 0 is vocab-sharded under TP=2
        }
        if let Some(prefix) = name.strip_suffix("_attn_or_gdn_out")
            && tp1_tensors.contains_key(&format!("{prefix}_mhc_after"))
        {
            // Superseded by the stricter, post-mix `_mhc_after` comparison below. Still trace it:
            // the skipped raw stream is the tensor whose inflated drift motivates the skip.
            if std::env::var_os("WARP34_DUMP_DIFF_TRACE").is_some_and(|v| v != "0")
                && let Some((_, vals2)) = tp2_tensors.get(name)
                && vals1.len() == vals2.len()
            {
                let (d, rel, cos) = tensor_diff_metrics(vals1, vals2);
                eprintln!(
                    "[dump-diff trace] {name}: rel_l2={rel:.6} cos={cos:.6} max_abs={d:.6} n={} (skipped: mHC mix compared instead)",
                    vals1.len()
                );
            }
            continue;
        }
        let (shape2, vals2) = tp2_tensors
            .get(name)
            .ok_or_else(|| format!("dump-diff tp1-vs-tp2 missing tensor on TP=2: {name}"))?;
        if shape1 != shape2 || vals1.len() != vals2.len() {
            return Err(format!(
                "dump-diff tp1-vs-tp2 shape/length mismatch on {name}: tp1={shape1:?} (len={}), tp2={shape2:?} (len={})",
                vals1.len(),
                vals2.len()
            ));
        }
        if name == "drafter_hidden" {
            let (_, rel, cos) = tensor_diff_metrics(vals1, vals2);
            drafter_rel_l2 = rel;
            drafter_cosine = cos;
            compared_drafter_hidden = true;
        } else if name == "tap_aux_bf16" {
            // Drafter-side raw feature tap: measured, not put through the strict target gate
            // (see `Tp1VsTp2Summary::tap_aux_rel_l2`).
            let (_, rel, cos) = tensor_diff_metrics(vals1, vals2);
            tap_aux_rel_l2 = rel;
            tap_aux_cosine = cos;
            compared_tap_aux = true;
        } else if !(is_multimodal
            && (name.ends_with("_attn_or_gdn_out") || name.ends_with("_mlp_out")))
        {
            let (mdiff, rel, cos) = evaluate_moe_or_golden_tensor_diff(
                name,
                shape1,
                vals1,
                vals2,
                is_multimodal,
                is_moe,
            )?;
            max_layer_diff = max_layer_diff.max(mdiff);
            target_max_rel_l2 = target_max_rel_l2.max(rel);
            min_cosine = min_cosine.min(cos);
        }
    }
    let mut tp2_names: Vec<&String> = tp2_tensors.keys().collect();
    tp2_names.sort();
    for name in tp2_names {
        if !matches!(name.as_str(), "logits" | "logits_last") && !tp1_tensors.contains_key(name) {
            return Err(format!(
                "dump-diff tp1-vs-tp2 missing tensor on TP=1: {name}"
            ));
        }
    }
    Ok(Tp1VsTp2Summary {
        max_layer_diff,
        target_max_rel_l2,
        min_cosine,
        drafter_rel_l2,
        drafter_cosine,
        compared_drafter_hidden,
        tap_aux_rel_l2,
        tap_aux_cosine,
        compared_tap_aux,
    })
}

#[cfg(feature = "cuda")]
pub(crate) type GreedyCase = (String, Vec<i32>, Vec<i32>, Option<Vec<Vec<(i32, f64)>>>);

#[cfg(feature = "cuda")]
pub(crate) fn load_greedy_cases(
    engine: &Qwen3_5Engine,
    golden_arg: &str,
) -> Result<Vec<GreedyCase>, String> {
    let golden_p = Path::new(golden_arg);
    let mut cases = Vec::new();
    if golden_p.is_dir() {
        let prompts_path = golden_p.parent().and_then(|p| p.parent()).map_or_else(
            || Path::new("tools/oracle/prompts.json").to_path_buf(),
            |p| p.join("prompts.json"),
        );
        let prompts_str = fs::read_to_string(&prompts_path)
            .map_err(|e| format!("failed to read {}: {e}", prompts_path.display()))?;
        let prompts_json: serde_json::Value =
            serde_json::from_str(&prompts_str).map_err(|e| e.to_string())?;
        for group in ["chat", "agentic"] {
            if let Some(arr) = prompts_json.get(group).and_then(|v| v.as_array()) {
                for (idx, p_val) in arr.iter().enumerate() {
                    let tag = format!("{group}{idx:02}");
                    let ids_file = golden_p.join(format!("{tag}.ids"));
                    if !ids_file.exists() {
                        continue;
                    }
                    let prompt_text = p_val.as_str().unwrap_or("");
                    let prompt_ids = engine.encode(prompt_text).map_err(|e| e.to_string())?;
                    let ids_str = fs::read_to_string(&ids_file).map_err(|e| e.to_string())?;
                    let ref_gen_ids: Vec<i32> = ids_str
                        .split_whitespace()
                        .filter_map(|s| s.parse::<i32>().ok())
                        .collect();
                    let top5_file = golden_p.join(format!("{tag}.top5.json"));
                    let top5_opt = if top5_file.exists() {
                        let t_str = fs::read_to_string(&top5_file).map_err(|e| e.to_string())?;
                        let t_json: serde_json::Value =
                            serde_json::from_str(&t_str).map_err(|e| e.to_string())?;
                        t_json.as_array().map(|steps| {
                            steps
                                .iter()
                                .map(|step_arr| {
                                    step_arr
                                        .as_array()
                                        .map(|entries| {
                                            entries
                                                .iter()
                                                .filter_map(|pair| {
                                                    let p = pair.as_array()?;
                                                    Some((
                                                        p.first()?.as_i64()? as i32,
                                                        p.get(1)?.as_f64()?,
                                                    ))
                                                })
                                                .collect::<Vec<_>>()
                                        })
                                        .unwrap_or_default()
                                })
                                .collect::<Vec<_>>()
                        })
                    } else {
                        None
                    };
                    cases.push((tag, prompt_ids, ref_gen_ids, top5_opt));
                }
            }
        }
    } else {
        let golden_str = fs::read_to_string(golden_p)
            .map_err(|e| format!("failed to read {golden_arg}: {e}"))?;
        let golden_json: serde_json::Value =
            serde_json::from_str(&golden_str).map_err(|e| e.to_string())?;
        let prompts = golden_json["prompts"]
            .as_array()
            .ok_or("missing prompts array in golden json")?;
        for p in prompts {
            let id = p["id"].as_str().unwrap_or("unknown").to_string();
            let prompt_ids: Vec<i32> = p["prompt_token_ids"]
                .as_array()
                .ok_or("missing prompt_token_ids")?
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect();
            let ref_gen_ids: Vec<i32> = p["generated_token_ids"]
                .as_array()
                .ok_or("missing generated_token_ids")?
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect();
            let top5_opt = p.get("top5").and_then(|v| v.as_array()).map(|steps| {
                steps
                    .iter()
                    .map(|step_arr| {
                        step_arr
                            .as_array()
                            .map(|entries| {
                                entries
                                    .iter()
                                    .filter_map(|pair| {
                                        let p = pair.as_array()?;
                                        Some((p.first()?.as_i64()? as i32, p.get(1)?.as_f64()?))
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .unwrap_or_default()
                    })
                    .collect::<Vec<_>>()
            });
            cases.push((id, prompt_ids, ref_gen_ids, top5_opt));
        }
    }

    Ok(cases)
}

#[cfg(feature = "cuda")]
fn generate_radix_or_multimodal(
    engine: &mut Qwen3_5Engine,
    prompt_ids: &[i32],
    mm_images: &[crate::vision::PreprocessedImage],
    cmp_len: usize,
) -> Result<crate::model::RadixBenchMetrics, String> {
    if !mm_images.is_empty() {
        engine
            .generate_multimodal_with_radix_cache(prompt_ids, mm_images, cmp_len, 64, false)
            .map_err(|e| e.to_string())
    } else {
        engine
            .generate_with_radix_cache(prompt_ids, cmp_len, 64, false)
            .map_err(|e| e.to_string())
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn run_greedy_diff(
    options: CudaCliOptions,
    policy: KvFormatPolicy,
    spec_config: Option<crate::proposer::SpeculativeConfig>,
) -> Result<ExitCode, String> {
    let CudaCliOptions {
        model,
        resolved_model,
        tp,
        image_urls,
        allow_remote_images,
        golden_path,
        max_prompts,
        max_tokens,
        verify_lossless,
        verify_radix_warm,
        kv_format,
        kv_pages,
        use_cuda_graph,
        lora_modules,
        active_lora,
        ..
    } = options;
    let golden_arg = golden_path.ok_or("--golden <dir-or-json> is required")?;
    ensure_llm_model_dir(&model, &resolved_model, "greedy-diff")?;
    if !image_urls.is_empty() && (spec_config.is_some() || verify_lossless) {
        return Err(
            "greedy-diff with --image does not support --speculative or --verify-lossless".into(),
        );
    }
    let mut engine = load_cli_engine_with_lora(
        &resolved_model,
        tp,
        policy,
        kv_pages,
        use_cuda_graph,
        &spec_config,
        &lora_modules,
        active_lora.as_deref(),
    )
    .map_err(|e| e.to_string())?;
    let (_, mm_images) = if image_urls.is_empty() {
        (String::new(), Vec::new())
    } else {
        prepare_multimodal_prompt_and_images(&engine.cfg, "", &image_urls, allow_remote_images)?
    };
    let cases = load_greedy_cases(&engine, &golden_arg)?;

    let mut total_tokens_compared = 0usize;
    let mut total_matches = 0usize;
    let mut first_step_matches = 0usize;
    let mut adjudicated_passes = 0usize;
    let mut total_spec_rounds = 0usize;
    let mut total_spec_accepted = 0usize;
    let mut lossless_passes = 0usize;
    let mut radix_warm_passes = 0usize;
    let num_cases = cases.len().min(max_prompts);
    if num_cases == 0 {
        return Err("no golden cases found to compare".into());
    }

    for (id, prompt_ids, ref_gen_ids, top5_opt) in cases.iter().take(num_cases) {
        let cmp_len = ref_gen_ids.len().min(max_tokens);
        let plain_ref_ids = if verify_lossless && engine.speculative.is_some() {
            let saved_spec = engine.speculative.take();
            engine.reset_all_states().map_err(|e| e.to_string())?;
            let plain_ids = engine
                .generate_tokens(prompt_ids, cmp_len, false)
                .map_err(|e| e.to_string())?
                .generated_token_ids;
            engine.speculative = saved_spec;
            Some(plain_ids)
        } else {
            None
        };

        engine.reset_all_states().map_err(|e| e.to_string())?;
        let metrics = if !mm_images.is_empty() || verify_radix_warm {
            generate_radix_or_multimodal(&mut engine, prompt_ids, &mm_images, cmp_len).map(|m| {
                crate::model::BenchMetrics {
                    prompt_len: m.prompt_len,
                    gen_len: m.gen_len,
                    ttft_ms: m.ttft_ms,
                    prefill_tok_per_s: m.prefill_tok_per_s,
                    decode_ms: m.decode_ms,
                    decode_tok_per_s: m.decode_tok_per_s,
                    itl_ms: m.itl_ms,
                    generated_token_ids: m.generated_token_ids,
                }
            })?
        } else {
            engine
                .generate_tokens(prompt_ids, cmp_len, false)
                .map_err(|e| e.to_string())?
        };

        let mut spec_info = String::new();
        if let Some(proposer) = &engine.speculative {
            let r = proposer.last_accepted.len();
            let a: usize = proposer.last_accepted.iter().copied().sum();
            total_spec_rounds += r;
            total_spec_accepted += a;
            let tau = if r > 0 {
                1.0 + (a as f64 / r as f64)
            } else {
                1.0
            };
            spec_info = format!(" [spec: r={r} acc={a} tau={tau:.2}x]");
        }

        if let Some(ref plain_ids) = plain_ref_ids {
            if &metrics.generated_token_ids == plain_ids {
                lossless_passes += 1;
            } else {
                return Err(format!(
                    "greedy-diff --verify-lossless failed on case {id}: speculative output diverged from plain target greedy"
                ));
            }
        } else if verify_lossless {
            lossless_passes += 1;
        }

        if verify_radix_warm {
            let warm = generate_radix_or_multimodal(&mut engine, prompt_ids, &mm_images, cmp_len)?;
            if warm.generated_token_ids == metrics.generated_token_ids {
                radix_warm_passes += 1;
                spec_info.push_str(&format!(
                    " [radix: cached={} ttft={:.1}->{:.1}ms]",
                    warm.cached_prefix_tokens, metrics.ttft_ms, warm.ttft_ms
                ));
            } else {
                return Err(format!(
                    "greedy-diff --verify-radix-warm failed on case {id}: warm prefix-hit output diverged from cold output"
                ));
            }
        }

        let mut prefix_match = 0usize;
        let mut exact_matches = 0usize;
        for (k, (&got, &want)) in metrics
            .generated_token_ids
            .iter()
            .zip(ref_gen_ids.iter())
            .enumerate()
            .take(cmp_len)
        {
            if got == want {
                exact_matches += 1;
                if prefix_match == k {
                    prefix_match += 1;
                }
            }
        }
        if cmp_len > 0 && metrics.generated_token_ids[0] == ref_gen_ids[0] {
            first_step_matches += 1;
        }
        let mut flip_info = String::from("exact");
        let mut is_benign = prefix_match == cmp_len;
        if prefix_match < cmp_len {
            let got_tok = metrics.generated_token_ids[prefix_match];
            let want_tok = ref_gen_ids[prefix_match];
            if let Some(top5) = top5_opt
                && let Some(step_top5) = top5.get(prefix_match)
            {
                let rank_pos = step_top5.iter().position(|&(tid, _)| tid == got_tok);
                if let Some(r_idx) = rank_pos {
                    let gap = step_top5[0].1 - step_top5[r_idx].1;
                    let max_runner_up_gap = match parse_kv_policy(&kv_format) {
                        Ok(KvFormatPolicy::Fp16 | KvFormatPolicy::Bf16) => 0.60,
                        _ => 0.75,
                    };
                    is_benign = (r_idx == 1 && gap < max_runner_up_gap)
                        || (prefix_match >= 64 && r_idx <= 2);
                    flip_info = format!(
                        "seat={prefix_match} got={got_tok}(rank#{}) want={want_tok} gap={gap:.4}",
                        r_idx + 1
                    );
                } else {
                    flip_info = format!("seat={prefix_match} got={got_tok}(>top5) want={want_tok}");
                }
            } else {
                flip_info = format!("seat={prefix_match} got={got_tok} want={want_tok}");
            }
        }
        if is_benign {
            adjudicated_passes += 1;
        }
        total_tokens_compared += cmp_len;
        total_matches += exact_matches;
        println!(
            "[greedy-diff] case={id:<10} first_tok={} prefix={prefix_match:>3}/{cmp_len} exact={exact_matches:>3}/{cmp_len} decode={:>5.1}tok/s [{flip_info}]{spec_info}",
            metrics.generated_token_ids.first() == ref_gen_ids.first(),
            metrics.decode_tok_per_s
        );
    }
    let spec_summary = if total_spec_rounds > 0 {
        let tau = 1.0 + (total_spec_accepted as f64 / total_spec_rounds as f64);
        format!(
            " spec_rounds={total_spec_rounds} spec_accepted={total_spec_accepted} mean_tau={tau:.2}x"
        )
    } else {
        String::new()
    };
    let lossless_summary = if verify_lossless {
        format!(" lossless={lossless_passes}/{num_cases}")
    } else {
        String::new()
    };
    let radix_summary = if verify_radix_warm {
        format!(" radix_warm={radix_warm_passes}/{num_cases}")
    } else {
        String::new()
    };
    println!(
        "[greedy-diff summary] model={model} tp={tp} kv={kv_format} first_step={first_step_matches}/{num_cases} adjudicated={adjudicated_passes}/{num_cases} total_token_match={total_matches}/{total_tokens_compared} ({:.1}%){spec_summary}{lossless_summary}{radix_summary}",
        if total_tokens_compared > 0 {
            100.0 * (total_matches as f64) / (total_tokens_compared as f64)
        } else {
            100.0
        }
    );
    if adjudicated_passes < num_cases {
        return Err(format!(
            "greedy-diff failed: only {adjudicated_passes}/{num_cases} prompts passed adjudication"
        ));
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(feature = "cuda")]
fn compute_image_psnr(a: &[u8], b: &[u8], channels: u8) -> Result<(f64, u8), String> {
    if a.len() != b.len() || a.is_empty() {
        return Err(format!(
            "image pixel length mismatch: {} vs {}",
            a.len(),
            b.len()
        ));
    }
    let mut sum_sq = 0.0f64;
    let mut max_diff = 0u8;
    if channels == 4 && a.len().is_multiple_of(4) {
        for (px_a, px_b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
            let aa = (px_a[3] as f64) / 255.0;
            let ab = (px_b[3] as f64) / 255.0;
            for c in 0..3 {
                let va = (px_a[c] as f64) * aa;
                let vb = (px_b[c] as f64) * ab;
                let d = (va - vb).abs();
                max_diff = max_diff.max(d.round() as u8);
                sum_sq += d * d;
            }
            let da = px_a[3].abs_diff(px_b[3]);
            max_diff = max_diff.max(da);
            let daf = da as f64;
            sum_sq += daf * daf;
        }
    } else {
        for (&x, &y) in a.iter().zip(b.iter()) {
            let diff = x.abs_diff(y);
            max_diff = max_diff.max(diff);
            let d = diff as f64;
            sum_sq += d * d;
        }
    }
    let mse = sum_sq / (a.len() as f64);
    let psnr = if mse <= 1e-12 {
        99.99
    } else {
        10.0 * ((255.0 * 255.0) / mse).log10()
    };
    Ok((psnr, max_diff))
}

#[cfg(feature = "cuda")]
fn run_qwen_image_dump_diff(options: CudaCliOptions) -> Result<ExitCode, String> {
    let CudaCliOptions {
        model,
        resolved_model,
        tp,
        tp_auto,
        tp_explicit,
        prompt,
        negative_prompt,
        image_urls,
        allow_remote_images,
        image_width,
        image_height,
        output_resolution,
        image_steps,
        cfg_scale,
        seed,
        rgba_output,
        use_cuda_graph,
        compare_tp2,
        golden_path,
        out_json,
        ..
    } = options;
    let write_report = |report: serde_json::Value| -> Result<(), String> {
        if let Some(ref out_path) = out_json {
            let text = serde_json::to_string_pretty(&report)
                .map_err(|e| format!("failed to serialize dump-diff JSON: {e}"))?;
            std::fs::write(out_path, text)
                .map_err(|e| format!("failed to write dump-diff JSON '{out_path}': {e}"))?;
        }
        Ok(())
    };
    let condition_images =
        crate::cli::commands::load_cli_condition_images(&image_urls, allow_remote_images)?;
    let (width, height) = crate::server::parse_size_spec(None, image_width, image_height)?;
    let golden_loaded = if let Some(ref golden) = golden_path {
        let bytes = std::fs::read(golden)
            .map_err(|e| format!("failed to read golden image '{golden}': {e}"))?;
        let dyn_img = image::load_from_memory(&bytes)
            .map_err(|e| format!("failed to decode golden image '{golden}': {e}"))?;
        let rgba8 = dyn_img.to_rgba8().into_raw();
        let has_transparent_alpha =
            dyn_img.color().has_alpha() && rgba8.as_chunks::<4>().0.iter().any(|px| px[3] < 255);
        let use_rgba = rgba_output || has_transparent_alpha;
        let (gw, gh) = (dyn_img.width(), dyn_img.height());
        let pixels = if use_rgba {
            rgba8
        } else {
            dyn_img.to_rgb8().into_raw()
        };
        Some((gw, gh, use_rgba, pixels))
    } else {
        None
    };
    let want_rgba = rgba_output || golden_loaded.as_ref().is_some_and(|(_, _, a, _)| *a);
    let effective_tp = if compare_tp2 {
        1
    } else if !tp_explicit || tp_auto {
        0
    } else {
        tp
    };
    let mut engine = crate::qwen_image::QwenImage21PipelineEngine::load(
        std::path::Path::new(&resolved_model),
        effective_tp,
    )
    .map_err(|e| e.to_string())?;
    let steps = image_steps.unwrap_or_else(|| engine.cfg.default_steps());
    let cfg_scale = cfg_scale.unwrap_or_else(|| engine.cfg.default_cfg_scale());
    let effective_prompt = if want_rgba && condition_images.is_empty() {
        crate::qwen_image::ensure_rgba_transparency_prompt(&prompt)
    } else {
        prompt
    };
    let effective_neg = negative_prompt.or_else(|| (cfg_scale > 1.0).then(String::new));
    let req = crate::qwen_image::QwenImage21GenerationRequest {
        prompt: effective_prompt,
        negative_prompt: effective_neg,
        condition_images,
        width,
        height,
        output_resolution,
        num_inference_steps: Some(steps),
        sigmas: None,
        true_cfg_scale: cfg_scale,
        seed,
        initial_latents_chw_f16: None,
        rgba_output: want_rgba,
        use_cuda_graph,
    };
    let res = engine.generate(&req).map_err(|e| e.to_string())?;
    if compare_tp2 {
        drop(engine);
        let mut engine_tp2 = crate::qwen_image::QwenImage21PipelineEngine::load(
            std::path::Path::new(&resolved_model),
            2,
        )
        .map_err(|e| e.to_string())?;
        let res_tp2 = engine_tp2.generate(&req).map_err(|e| e.to_string())?;
        let (psnr, max_diff) =
            compute_image_psnr(&res.pixels_u8, &res_tp2.pixels_u8, res.channels)?;
        println!(
            "[warp34 dump-diff tp1-vs-tp2] model={model} size={}x{}x{} steps={steps} psnr={psnr:.2}dB max_px_diff={max_diff} tp1_ms={:.2} tp2_ms={:.2}",
            res.width, res.height, res.channels, res.timings.total_ms, res_tp2.timings.total_ms,
        );
        let min_tp2_psnr =
            if engine_tp2.cfg.transformer.quant != crate::loader::QuantScheme::Unquantized {
                25.0
            } else {
                35.0
            };
        let passed = psnr >= min_tp2_psnr;
        write_report(serde_json::json!({
            "mode": "tp1-vs-tp2",
            "model": model,
            "width": res.width,
            "height": res.height,
            "channels": res.channels,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "rgba": want_rgba,
            "psnr_db": psnr,
            "max_px_diff": max_diff,
            "min_psnr_db": min_tp2_psnr,
            "tp1_ms": res.timings.total_ms,
            "tp2_ms": res_tp2.timings.total_ms,
            "pass": passed,
        }))?;
        if !passed {
            return Err(format!(
                "dump-diff tp1-vs-tp2 PSNR {psnr:.2} dB below {min_tp2_psnr:.1} dB threshold"
            ));
        }
        return Ok(ExitCode::SUCCESS);
    }
    if let (Some(golden), Some((gw, gh, _, ref_pixels))) = (&golden_path, &golden_loaded) {
        if res.width != *gw || res.height != *gh {
            return Err(format!(
                "dump-diff output dimensions {}x{} do not match golden '{golden}' dimensions {gw}x{gh}",
                res.width, res.height
            ));
        }
        let (psnr, max_diff) = compute_image_psnr(&res.pixels_u8, ref_pixels, res.channels)?;
        println!(
            "[warp34 dump-diff] model={model} tp={} size={}x{}x{} steps={steps} golden={golden} psnr={psnr:.2}dB max_px_diff={max_diff} total_ms={:.2}",
            engine.tp_size(),
            res.width,
            res.height,
            res.channels,
            res.timings.total_ms,
        );
        let min_psnr = if engine.cfg.transformer.quant != crate::loader::QuantScheme::Unquantized {
            20.0
        } else {
            28.0
        };
        let passed = psnr >= min_psnr;
        write_report(serde_json::json!({
            "mode": "golden",
            "model": model,
            "tp": engine.tp_size(),
            "width": res.width,
            "height": res.height,
            "channels": res.channels,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "rgba": want_rgba,
            "golden": golden,
            "psnr_db": psnr,
            "max_px_diff": max_diff,
            "min_psnr_db": min_psnr,
            "total_ms": res.timings.total_ms,
            "pass": passed,
        }))?;
        if !passed {
            return Err(format!(
                "dump-diff PSNR {psnr:.2} dB below {min_psnr:.1} dB threshold against '{golden}'"
            ));
        }
    } else {
        println!(
            "[warp34 dump-diff] model={model} tp={} size={}x{}x{} steps={steps} total_ms={:.2}",
            engine.tp_size(),
            res.width,
            res.height,
            res.channels,
            res.timings.total_ms,
        );
        write_report(serde_json::json!({
            "mode": "single",
            "model": model,
            "tp": engine.tp_size(),
            "width": res.width,
            "height": res.height,
            "channels": res.channels,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "rgba": want_rgba,
            "total_ms": res.timings.total_ms,
            "pass": true,
        }))?;
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(feature = "cuda")]
pub(crate) fn run_dump_diff(
    options: CudaCliOptions,
    policy: KvFormatPolicy,
    spec_config: Option<crate::proposer::SpeculativeConfig>,
) -> Result<ExitCode, String> {
    if crate::cli::commands::is_qwen_image_model(&options.resolved_model) {
        return run_qwen_image_dump_diff(options);
    }
    let CudaCliOptions {
        model,
        resolved_model,
        tp,
        prompt,
        image_urls,
        allow_remote_images,
        kv_format,
        compare_tp2,
        golden_path,
        kv_pages,
        use_cuda_graph,
        lora_modules,
        active_lora,
        ..
    } = options;
    let mut engine = load_cli_engine_with_lora(
        &resolved_model,
        tp,
        policy,
        kv_pages,
        use_cuda_graph,
        &spec_config,
        &lora_modules,
        active_lora.as_deref(),
    )
    .map_err(|e| e.to_string())?;
    let (expanded_prompt, mm_images) = prepare_multimodal_prompt_and_images(
        &engine.cfg,
        &prompt,
        &image_urls,
        allow_remote_images,
    )?;
    let prompt_ids = engine.encode(&expanded_prompt).map_err(|e| e.to_string())?;
    let dump = if mm_images.is_empty() {
        engine.dump_prompt(&prompt_ids).map_err(|e| e.to_string())?
    } else {
        engine
            .dump_multimodal_prompt(&prompt_ids, &mm_images)
            .map_err(|e| e.to_string())?
    };
    let decoded_top1 = engine
        .decode(&[dump.greedy_token_id])
        .unwrap_or_else(|_| "<err>".to_string());
    let draft_str = if !dump.draft_proposal_ids.is_empty() {
        format!(" draft_proposals={:?}", dump.draft_proposal_ids)
    } else {
        String::new()
    };
    let img_str = if mm_images.is_empty() {
        String::new()
    } else {
        format!(" images={}", mm_images.len())
    };
    println!(
        "[dump-diff] model={model} tp={tp} kv={kv_format}{img_str} prompt_len={} tensors_captured={} greedy_id={} ({:?}) top5_ids={:?} top5_logprobs={:?}{draft_str}",
        prompt_ids.len(),
        dump.tensors_f32.len(),
        dump.greedy_token_id,
        decoded_top1,
        dump.top5_ids,
        dump.top5_logprobs
    );
    let is_multimodal = !mm_images.is_empty();
    let is_moe = engine.cfg.num_experts > 0;
    let max_allowed_rel_l2 = if is_moe {
        GOLDEN_MOE_SUBLAYER_MAX_LAST_REL_L2
    } else {
        GOLDEN_STRICT_MAX_REL_L2
    };
    if compare_tp2 {
        drop(engine);
        let pages = kv_pages.or_else(|| spec_config.as_ref().map(|_| 256));
        let mut engine_tp2 = Qwen3_5Engine::load(&resolved_model, 2, policy, pages, false)
            .map_err(|e| e.to_string())?;
        attach_cli_lora(&mut engine_tp2, &lora_modules, active_lora.as_deref(), true)
            .map_err(|e| e.to_string())?;
        if let Some(config) = &spec_config {
            engine_tp2
                .enable_speculative(config)
                .map_err(|e| e.to_string())?;
        }
        let dump_tp2 = if mm_images.is_empty() {
            engine_tp2
                .dump_prompt(&prompt_ids)
                .map_err(|e| e.to_string())?
        } else {
            engine_tp2
                .dump_multimodal_prompt(&prompt_ids, &mm_images)
                .map_err(|e| e.to_string())?
        };
        let Tp1VsTp2Summary {
            max_layer_diff,
            target_max_rel_l2,
            min_cosine,
            drafter_rel_l2,
            drafter_cosine,
            compared_drafter_hidden,
            tap_aux_rel_l2,
            tap_aux_cosine,
            compared_tap_aux,
        } = compare_tp1_vs_tp2_tensors(
            &dump.tensors_f32,
            &dump_tp2.tensors_f32,
            is_multimodal,
            is_moe,
        )?;
        let top1_match = dump.greedy_token_id == dump_tp2.greedy_token_id;
        let draft_prefix_match = dump
            .draft_proposal_ids
            .iter()
            .zip(dump_tp2.draft_proposal_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let draft_exact_match = dump
            .draft_proposal_ids
            .iter()
            .zip(dump_tp2.draft_proposal_ids.iter())
            .filter(|(a, b)| a == b)
            .count();
        let draft_len = dump.draft_proposal_ids.len();
        let draft_ok = if spec_config.is_some() {
            compared_drafter_hidden
                && draft_len > 0
                && dump_tp2.draft_proposal_ids.len() == draft_len
                && (draft_prefix_match >= 1 || draft_exact_match >= 3)
                && drafter_cosine >= 0.95
                && (!compared_tap_aux || tap_aux_cosine >= 0.95)
        } else {
            true
        };
        let spec_cmp = if spec_config.is_some() {
            format!(
                " drafter_rel_l2={drafter_rel_l2:.6} drafter_cosine={drafter_cosine:.6} tap_aux_rel_l2={tap_aux_rel_l2:.6} tap_aux_cosine={tap_aux_cosine:.6} draft_prefix={draft_prefix_match}/{draft_len} draft_exact={draft_exact_match}/{draft_len} tp1_drafts={:?} tp2_drafts={:?}",
                dump.draft_proposal_ids, dump_tp2.draft_proposal_ids
            )
        } else {
            String::new()
        };
        println!(
            "[dump-diff tp1-vs-tp2] model={model} max_hidden_diff={max_layer_diff:.6} target_max_rel_l2={target_max_rel_l2:.6} min_cosine={min_cosine:.6} tp1_top1={} tp2_top1={} match={top1_match}{spec_cmp}",
            dump.greedy_token_id, dump_tp2.greedy_token_id,
        );
        if !top1_match || !draft_ok || target_max_rel_l2 > max_allowed_rel_l2 {
            return Err(format!(
                "dump-diff tp1-vs-tp2 parity check failed: top1_match={top1_match} draft_ok={draft_ok} target_max_rel_l2={target_max_rel_l2:.6}"
            ));
        }
    }
    if let Some(gpath) = golden_path {
        let archive = crate::loader::SafetensorsArchive::open(Path::new(&gpath))
            .map_err(|e| e.to_string())?;
        let mut compared = 0usize;
        let mut skipped = 0usize;
        let mut max_diff = 0.0f32;
        let mut max_rel_l2 = 0.0f64;
        let mut min_cosine = 1.0f64;
        let mut names: Vec<&String> = dump.tensors_f32.keys().collect();
        names.sort();
        for name in names {
            let (shape, vals) = &dump.tensors_f32[name];
            if let Some(resolved) = archive.resolve_name(name) {
                let ref_vals = archive.read_f32(&resolved).map_err(|e| e.to_string())?;
                let (d, rel, cos) = evaluate_moe_or_golden_tensor_diff(
                    name,
                    shape,
                    vals,
                    &ref_vals,
                    is_multimodal,
                    is_moe,
                )?;
                max_diff = max_diff.max(d);
                max_rel_l2 = max_rel_l2.max(rel);
                min_cosine = min_cosine.min(cos);
                compared += 1;
            } else {
                skipped += 1;
            }
        }
        println!(
            "[dump-diff golden] golden={gpath} compared_tensors={compared} skipped_tensors={skipped} max_abs_diff={max_diff:.6} max_rel_l2={max_rel_l2:.6} min_cosine={min_cosine:.6}"
        );
        if compared == 0 || max_rel_l2 > max_allowed_rel_l2 {
            return Err(format!(
                "dump-diff golden check failed: compared_tensors={compared} max_rel_l2={max_rel_l2:.6}"
            ));
        }
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(feature = "cuda")]
pub(crate) fn profile_bench_args(options: &CudaCliOptions, exe: &Path) -> Vec<String> {
    let mut args = vec![
        exe.display().to_string(),
        "bench".to_string(),
        "--model".to_string(),
        options.model.clone(),
        "--tp".to_string(),
        options.tp.to_string(),
        "--prompt-len".to_string(),
        options.prompt_len.to_string(),
        "--gen-len".to_string(),
        options.gen_len.to_string(),
        "--kv-format".to_string(),
        options.kv_format.clone(),
    ];
    if let Some(kind) = options.speculative_kind {
        args.push("--speculative".to_string());
        match kind {
            crate::proposer::SpeculativeKind::Mtp => {
                args.push("mtp".to_string());
                args.push("--mtp-k".to_string());
                args.push(options.mtp_k.to_string());
            }
            crate::proposer::SpeculativeKind::DFlash2 => {
                args.push("dflash2".to_string());
                if let Some(bs) = options.dflash_block_size {
                    args.push("--dflash-block-size".to_string());
                    args.push(bs.to_string());
                }
            }
        }
        if options.adaptive_draft {
            args.push("--adaptive-draft".to_string());
        } else {
            args.push("--no-adaptive-draft".to_string());
        }
    }
    for (flag, value) in [
        ("--draft-model", &options.draft_model),
        ("--revision", &options.revision),
        ("--draft-revision", &options.draft_revision),
    ] {
        if let Some(value) = value {
            args.push(flag.to_string());
            args.push(value.clone());
        }
    }
    if options.offline {
        args.push("--offline".to_string());
    }
    if let Some(pages) = options.kv_pages {
        args.push("--kv-pages".to_string());
        args.push(pages.to_string());
    }
    if let Some(bytes) = options.max_vram_bytes {
        args.push("--max-vram".to_string());
        args.push(bytes.to_string());
    }
    if !options.use_cuda_graph {
        args.push("--no-cuda-graph".to_string());
    }
    if options.realistic_prompt {
        args.push("--realistic-prompt".to_string());
    }
    if options.prompt_explicit {
        args.push("--prompt".to_string());
        args.push(options.prompt.clone());
    }
    if options.bench_stage != "all" {
        args.push("--stage".to_string());
        args.push(options.bench_stage.clone());
    }
    if options.batch_size != 8 {
        args.push("--batch-size".to_string());
        args.push(options.batch_size.to_string());
    }
    for url in &options.image_urls {
        args.push("--image".to_string());
        args.push(url.clone());
    }
    if options.allow_remote_images {
        args.push("--allow-remote-images".to_string());
    }
    if !options.lora_modules.is_empty() {
        args.push("--lora-modules".to_string());
        for spec in &options.lora_modules {
            let rev_suffix = spec
                .revision
                .as_deref()
                .map(|r| format!("@{r}"))
                .unwrap_or_default();
            args.push(format!("{}={}{rev_suffix}", spec.name, spec.path));
        }
    }
    if let Some(ref active) = options.active_lora {
        args.push("--active-lora".to_string());
        args.push(active.clone());
    }
    args
}

#[cfg(feature = "cuda")]
pub(crate) fn run_profile_diff(options: CudaCliOptions) -> Result<ExitCode, String> {
    let CudaCliOptions {
        ref oracle_path,
        ref preset_key,
        ref warp34_prof_path,
        prof_rounds,
        live_profile,
        ref out_json,
        ..
    } = options;
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let resolve_repo_file = |rel: &str| -> String {
        let p = Path::new(rel);
        if p.exists() {
            rel.to_string()
        } else {
            repo_root.join(rel).display().to_string()
        }
    };
    let oracle = oracle_path
        .clone()
        .unwrap_or_else(|| resolve_repo_file("tools/oracle/goldens/oracle_baselines.json"));
    let script = resolve_repo_file("tools/oracle/profile_diff.py");
    let mut cmd = std::process::Command::new("python3");
    cmd.arg("-B")
        .arg(&script)
        .arg("--oracle")
        .arg(&oracle)
        .arg("--rounds")
        .arg(prof_rounds.to_string());
    if let Some(p) = preset_key {
        cmd.arg("--preset").arg(p);
    }
    if let Some(w) = warp34_prof_path {
        cmd.arg("--warp34").arg(w);
    } else if live_profile {
        let exe = env::current_exe().map_err(|e| e.to_string())?;
        let bench_args = profile_bench_args(&options, &exe);
        cmd.arg("--live-cmd")
            .arg(serde_json::to_string(&bench_args).unwrap());
    }
    if let Some(o) = out_json {
        cmd.arg("--json-out").arg(o);
    }
    let status = cmd
        .status()
        .map_err(|e| format!("failed to run profile_diff.py: {e}"))?;
    if status.success() {
        Ok(ExitCode::SUCCESS)
    } else {
        Err("profile_diff.py exited with non-zero status".to_string())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::{
        compare_tp1_vs_tp2_tensors, evaluate_golden_tensor_diff,
        evaluate_moe_or_golden_tensor_diff, tensor_diff_metrics,
    };
    use std::collections::HashMap;

    #[test]
    fn compare_tp1_vs_tp2_skips_vocab_sharded_logits_and_logits_last() {
        let mut tp1 = HashMap::new();
        tp1.insert(
            "final_norm".to_string(),
            (vec![1usize, 4usize], vec![1.0f32, 2.0, 3.0, 4.0]),
        );
        tp1.insert("logits".to_string(), (vec![1, 8], vec![0.1; 8]));
        tp1.insert("logits_last".to_string(), (vec![8], vec![0.1; 8]));

        let mut tp2 = HashMap::new();
        tp2.insert(
            "final_norm".to_string(),
            (vec![1, 4], vec![1.0, 2.0, 3.0, 4.0]),
        );
        tp2.insert("logits".to_string(), (vec![1, 4], vec![0.1; 4]));
        tp2.insert("logits_last".to_string(), (vec![4], vec![0.1; 4]));

        let summary = compare_tp1_vs_tp2_tensors(&tp1, &tp2, false, false).unwrap();
        assert_eq!(summary.max_layer_diff, 0.0);
        assert_eq!(summary.target_max_rel_l2, 0.0);
    }

    /// Loop-mHC models: the raw per-stream `_attn_or_gdn_out` intermediate has a small norm, so
    /// its relative drift inflates on the same absolute error that the `_mhc_after` mix collapses.
    /// When the mix is present it is compared at the strict tolerance and the raw stream is skipped.
    #[test]
    fn compare_tp1_vs_tp2_skips_raw_stream_when_mhc_mix_is_present() {
        // A residual-style tensor that is well within tolerance.
        let clean = (vec![1usize, 4usize], vec![1.0f32, 2.0, 3.0, 4.0]);
        // Raw stream: small norm, ~7% relative drift -> would fail the strict 0.05 gate.
        let raw_tp1 = (vec![1usize, 4usize], vec![0.01f32, 0.02, 0.03, 0.04]);
        let raw_tp2 = (
            vec![1usize, 4usize],
            vec![0.0107f32, 0.0214, 0.0321, 0.0428],
        );
        // Post-mix output: the same absolute error over a larger norm -> ~0.7%, passes.
        let mix_tp1 = (vec![1usize, 4usize], vec![0.1f32, 0.2, 0.3, 0.4]);
        let mix_tp2 = (
            vec![1usize, 4usize],
            vec![0.1007f32, 0.2014, 0.3021, 0.4028],
        );

        let mut tp1 = HashMap::new();
        let mut tp2 = HashMap::new();
        tp1.insert(
            "exec_15_layer_15_attn_or_gdn_out".to_string(),
            raw_tp1.clone(),
        );
        tp2.insert(
            "exec_15_layer_15_attn_or_gdn_out".to_string(),
            raw_tp2.clone(),
        );
        tp1.insert("exec_15_layer_15_mhc_after".to_string(), mix_tp1.clone());
        tp2.insert("exec_15_layer_15_mhc_after".to_string(), mix_tp2.clone());
        tp1.insert("exec_15_layer_15_hidden_after".to_string(), clean.clone());
        tp2.insert("exec_15_layer_15_hidden_after".to_string(), clean.clone());

        let summary = compare_tp1_vs_tp2_tensors(&tp1, &tp2, false, false)
            .expect("raw stream must be superseded by its mHC mix");
        // The mix itself is compared (not skipped): its drift is what the summary reports.
        let (mix_shape, mix_vals) = &mix_tp1;
        let (_, mix_rel, _) = tensor_diff_metrics(mix_vals, &mix_tp2.1);
        assert!(mix_rel > 0.0);
        assert_eq!(summary.target_max_rel_l2, mix_rel);
        assert!(mix_shape[0] > 0);

        // Without the mix (dense model), the same raw drift is still compared and still fails:
        // the skip is per-tensor, not a blanket exemption for `_attn_or_gdn_out`.
        tp1.remove("exec_15_layer_15_mhc_after");
        tp2.remove("exec_15_layer_15_mhc_after");
        assert!(compare_tp1_vs_tp2_tensors(&tp1, &tp2, false, false).is_err());
    }

    /// The loop's leave layer emits `hidden_after` rather than `mhc_after`, so its raw stream has
    /// no sibling mix and must stay compared even when other layers in the same dump do have one.
    #[test]
    fn compare_tp1_vs_tp2_keeps_leave_layer_raw_stream_without_a_sibling_mix() {
        let raw_tp1 = (vec![1usize, 4usize], vec![0.01f32, 0.02, 0.03, 0.04]);
        let raw_tp2 = (
            vec![1usize, 4usize],
            vec![0.0107f32, 0.0214, 0.0321, 0.0428],
        );
        let clean = (vec![1usize, 4usize], vec![1.0f32, 2.0, 3.0, 4.0]);
        let mut tp1 = HashMap::new();
        let mut tp2 = HashMap::new();
        // A non-leave layer whose mix supersedes its raw stream.
        for (map, mix) in [(&mut tp1, 0.1f32), (&mut tp2, 0.1007)] {
            map.insert(
                "exec_15_layer_14_mhc_after".to_string(),
                (vec![1, 4], vec![mix, mix * 2.0, mix * 3.0, mix * 4.0]),
            );
            map.insert(
                "exec_15_layer_14_attn_or_gdn_out".to_string(),
                clean.clone(),
            );
        }
        // The leave layer: raw stream + `hidden_after`, no `_mhc_after` anywhere for layer 15.
        tp1.insert("exec_15_layer_15_attn_or_gdn_out".to_string(), raw_tp1);
        tp2.insert("exec_15_layer_15_attn_or_gdn_out".to_string(), raw_tp2);
        tp1.insert("exec_15_layer_15_hidden_after".to_string(), clean.clone());
        tp2.insert("exec_15_layer_15_hidden_after".to_string(), clean);

        let Err(err) = compare_tp1_vs_tp2_tensors(&tp1, &tp2, false, false) else {
            panic!("leave-layer raw stream must still be gated")
        };
        assert!(err.contains("exec_15_layer_15_attn_or_gdn_out"), "{err}");
    }

    /// `tap_aux_bf16` is the drafter's raw, pre-projection HyperConnection feature tap. Under
    /// `NextBlockAttnMix` (the TP-sharded `attn_hyper_connection` output) its TP=1 vs TP=2
    /// reduction-order drift can exceed the strict target gate while the projected
    /// `drafter_hidden` and the draft tokens stay in parity, so it is measured and reported at the
    /// drafter tolerance instead of failing the comparison — and the strict gate still applies to
    /// every target tensor in the same dump.
    #[test]
    fn compare_tp1_vs_tp2_reports_raw_tap_aux_at_drafter_tolerance() {
        let clean = (vec![1usize, 4usize], vec![1.0f32, 2.0, 3.0, 4.0]);
        // ~6.5% relative drift on a well-scaled tensor: over the strict 0.05 target gate.
        let tap_tp1 = (vec![1usize, 4usize], vec![0.5f32, 1.0, 1.5, 2.0]);
        let tap_tp2 = (vec![1usize, 4usize], vec![0.5325f32, 1.065, 1.5975, 2.13]);

        let mut tp1 = HashMap::new();
        let mut tp2 = HashMap::new();
        tp1.insert("layer_0_hidden_after".to_string(), clean.clone());
        tp2.insert("layer_0_hidden_after".to_string(), clean.clone());
        tp1.insert("drafter_hidden".to_string(), clean.clone());
        tp2.insert("drafter_hidden".to_string(), clean.clone());
        tp1.insert("tap_aux_bf16".to_string(), tap_tp1.clone());
        tp2.insert("tap_aux_bf16".to_string(), tap_tp2.clone());

        let summary = compare_tp1_vs_tp2_tensors(&tp1, &tp2, false, false)
            .expect("raw tap drift must not fail the target gate");
        assert!(summary.compared_tap_aux);
        let (_, tap_rel, tap_cos) = tensor_diff_metrics(&tap_tp1.1, &tap_tp2.1);
        assert!(
            tap_rel > 0.05,
            "fixture must exceed the strict gate: {tap_rel}"
        );
        assert!((summary.tap_aux_rel_l2 - tap_rel).abs() < 1e-9);
        assert!((summary.tap_aux_cosine - tap_cos).abs() < 1e-9);
        // The tap drift is not a target tensor: it must not leak into the strict metrics.
        assert_eq!(summary.target_max_rel_l2, 0.0);
        assert_eq!(summary.min_cosine, 1.0);
        assert!(summary.compared_drafter_hidden);
        assert_eq!(summary.drafter_cosine, 1.0);

        // The identical drift on a target tensor in the same dump still fails.
        tp1.insert("layer_1_hidden_after".to_string(), tap_tp1.clone());
        tp2.insert("layer_1_hidden_after".to_string(), tap_tp2.clone());
        let Err(err) = compare_tp1_vs_tp2_tensors(&tp1, &tp2, false, false) else {
            panic!("target tensor drift must still be gated")
        };
        assert!(err.contains("layer_1_hidden_after"), "{err}");

        // Without a tap in the dump, nothing is reported as compared.
        tp1.remove("tap_aux_bf16");
        tp2.remove("tap_aux_bf16");
        tp1.remove("layer_1_hidden_after");
        tp2.remove("layer_1_hidden_after");
        let summary = compare_tp1_vs_tp2_tensors(&tp1, &tp2, false, false).unwrap();
        assert!(!summary.compared_tap_aux);
        assert_eq!(summary.tap_aux_cosine, 1.0);
    }

    #[test]
    fn evaluate_golden_and_moe_tensor_diff_cover_strict_mm_and_moe_branches() {
        let (d, rel, cos) = tensor_diff_metrics(&[0.0, 0.0], &[0.0, 0.0]);
        assert_eq!((d, rel, cos), (0.0, 0.0, 1.0));
        let (_, _, cos_zero_vs_nonzero) = tensor_diff_metrics(&[0.0, 0.0], &[1.0, 0.0]);
        assert_eq!(cos_zero_vs_nonzero, 0.0);

        // Length & shape errors
        assert!(evaluate_golden_tensor_diff("x", &[2], &[1.0], &[1.0, 2.0], false).is_err());
        assert!(evaluate_golden_tensor_diff("x", &[usize::MAX, 2], &[1.0], &[1.0], false).is_err());
        assert!(
            evaluate_golden_tensor_diff("x", &[2, 2], &[1.0, 2.0], &[1.0, 2.0], false).is_err()
        );

        // Deep multimodal layer pass & failure paths
        let a = vec![1.0, 0.0, 0.0, 1.0];
        let b = vec![1.0, 0.01, 0.0, 1.0];
        assert!(evaluate_golden_tensor_diff("layer_1_out", &[2, 2], &a, &b, true).is_ok());
        assert!(
            evaluate_golden_tensor_diff(
                "layer_1_out",
                &[2, 2],
                &[0.0, 1.0, 0.0, 1.0],
                &[1.0, 0.0, 0.0, 1.0],
                true
            )
            .is_err()
        );

        // Deep MoE post-router sublayer & residual branches
        assert!(
            evaluate_moe_or_golden_tensor_diff(
                "layer_1_mlp_out",
                &[2, 2],
                &[1.0, 0.0, 0.0, 1.0],
                &[1.0, 0.05, 0.0, 1.0],
                false,
                true
            )
            .is_ok()
        );
        assert!(
            evaluate_moe_or_golden_tensor_diff(
                "final_norm",
                &[2, 2],
                &[1.0, 0.0, 0.0, 1.0],
                &[1.0, 0.01, 0.0, 1.0],
                true,
                true
            )
            .is_ok()
        );
        assert!(
            evaluate_moe_or_golden_tensor_diff(
                "layer_2_hidden_after",
                &[2, 2],
                &[1.0, 0.0, 1.0, 0.0],
                &[1.0, 0.0, 0.0, 1.0],
                false,
                true
            )
            .is_err()
        );
    }
}
