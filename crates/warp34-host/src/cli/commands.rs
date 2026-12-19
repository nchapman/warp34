use super::*;

#[cfg(feature = "cuda")]
pub(crate) fn prepare_multimodal_prompt_and_images(
    cfg: &crate::loader::ModelConfig,
    raw_prompt: &str,
    image_urls: &[String],
    allow_remote_images: bool,
) -> Result<(String, Vec<crate::vision::PreprocessedImage>), String> {
    if image_urls.is_empty() {
        return Ok((raw_prompt.to_string(), Vec::new()));
    }
    let merge_size = cfg.vision_preprocessor.spatial_merge_size;
    let mut images = Vec::with_capacity(image_urls.len());
    let mut prefix = String::new();
    let is_mg = cfg.vision_preprocessor.is_muse_glimmer;
    let placeholder = if is_mg { "<|patch|>" } else { "<|image_pad|>" };
    for url in image_urls {
        let (rgb, h, w) = crate::vision::load_cli_image_with_policy(url, allow_remote_images)?;
        crate::vision::validate_image_aspect_ratio(h, w)?;
        let pre =
            crate::vision::preprocess_rgb_image_with_config(&rgb, h, w, &cfg.vision_preprocessor);
        if !raw_prompt.contains(placeholder) {
            let n_pads = pre.num_merged_tokens(merge_size);
            if !is_mg {
                prefix.push_str("<|vision_start|>");
            }
            for _ in 0..n_pads {
                prefix.push_str(placeholder);
            }
            if !is_mg {
                prefix.push_str("<|vision_end|>");
            }
        }
        images.push(pre);
    }
    let expanded = if prefix.is_empty() {
        raw_prompt.to_string()
    } else {
        format!("{prefix}{raw_prompt}")
    };
    Ok((expanded, images))
}

#[cfg(feature = "cuda")]
pub fn run_cuda_cli(args: &[String]) -> Result<ExitCode, String> {
    if args.first().map(String::as_str) == Some("update") {
        return run_update(&args[1..]);
    }
    let Some(PreparedCudaCli {
        options,
        policy,
        spec_config,
    }) = prepare_cuda_cli(args, crate::hub::resolve_model)?
    else {
        return Ok(ExitCode::SUCCESS);
    };
    crate::cuda::set_max_vram_bytes(options.max_vram_bytes);
    match args[0].as_str() {
        "generate" => run_generate(options, policy, spec_config),
        "bench" => run_bench(options, policy, spec_config),
        "greedy-diff" => run_greedy_diff(options, policy, spec_config),
        "dump-diff" => run_dump_diff(options, policy, spec_config),
        "profile-diff" => run_profile_diff(options),
        "serve" => run_serve(options, policy, spec_config),
        "chat" => run_chat(options, policy, spec_config),
        "image" => run_image(options),
        "bench-image" => run_bench_image(options),
        other => Err(format!("unknown subcommand: {other}")),
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn is_qwen_image_model(resolved_model: &str) -> bool {
    matches!(
        crate::loader::ModelKind::detect_dir(std::path::Path::new(resolved_model)),
        Ok(crate::loader::ModelKind::Image)
    )
}

#[cfg(feature = "cuda")]
pub(crate) fn ensure_image_model_dir(
    model: &str,
    resolved_model: &str,
    subcommand: &str,
) -> Result<(), String> {
    match crate::loader::ModelKind::detect_dir(std::path::Path::new(resolved_model)) {
        Ok(crate::loader::ModelKind::Image) => Ok(()),
        Ok(other) => Err(format!(
            "model '{model}' is a {} model; use 'warp34 generate', 'warp34 chat', or 'warp34 bench', or pass a QwenImage21Pipeline model to 'warp34 {subcommand}'",
            other.as_str()
        )),
        Err(e) => Err(e.to_string()),
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn ensure_llm_model_dir(
    model: &str,
    resolved_model: &str,
    subcommand: &str,
) -> Result<(), String> {
    match crate::loader::ModelKind::detect_dir(std::path::Path::new(resolved_model)) {
        Ok(crate::loader::ModelKind::Llm | crate::loader::ModelKind::Decision) => Ok(()),
        Ok(crate::loader::ModelKind::Image) => Err(format!(
            "model '{model}' is an image generation pipeline (ModelKind::Image); use 'warp34 image', 'warp34 bench-image', or 'warp34 serve' instead of 'warp34 {subcommand}'"
        )),
        Err(e) => Err(e.to_string()),
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn load_cli_condition_images(
    image_urls: &[String],
    allow_remote_images: bool,
) -> Result<Vec<crate::qwen_image::QwenImage21ConditionImage>, String> {
    if image_urls.len() > 4 {
        return Err("at most 4 --image inputs are supported".into());
    }
    let mut out = Vec::with_capacity(image_urls.len());
    for spec in image_urls {
        let trimmed = spec.trim();
        if trimmed.starts_with("http://")
            || trimmed.starts_with("https://")
            || trimmed.starts_with("data:")
        {
            out.push(crate::server::load_condition_image_str(
                trimmed,
                allow_remote_images,
            )?);
        } else {
            let path_str = trimmed.strip_prefix("file://").unwrap_or(trimmed);
            let meta = std::fs::metadata(path_str)
                .map_err(|e| format!("failed to stat image '{path_str}': {e}"))?;
            if meta.len() > 64 * 1024 * 1024 {
                return Err(format!(
                    "image '{path_str}' exceeds 64 MiB CLI limit ({} bytes)",
                    meta.len()
                ));
            }
            let bytes = std::fs::read(path_str)
                .map_err(|e| format!("failed to read image '{path_str}': {e}"))?;
            out.push(crate::server::decode_condition_image_bytes(&bytes)?);
        }
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
pub(crate) fn run_image(options: CudaCliOptions) -> Result<ExitCode, String> {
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
        out_json,
        ..
    } = options;
    ensure_image_model_dir(&model, &resolved_model, "image")?;
    if tp_explicit && !tp_auto && !matches!(tp, 1 | 2) {
        return Err("--tp for QwenImage21 models must be 1, 2, or auto".into());
    }
    let condition_images = load_cli_condition_images(&image_urls, allow_remote_images)?;
    let (width, height) = crate::server::parse_size_spec(None, image_width, image_height)?;
    let requested_tp = if !tp_explicit || tp_auto { 0 } else { tp };
    let mut engine = crate::qwen_image::QwenImage21PipelineEngine::load(
        std::path::Path::new(&resolved_model),
        requested_tp,
    )
    .map_err(|e| e.to_string())?;
    let steps = image_steps.unwrap_or_else(|| engine.cfg.default_steps());
    let cfg_scale = cfg_scale.unwrap_or_else(|| engine.cfg.default_cfg_scale());
    let effective_prompt = if rgba_output && condition_images.is_empty() {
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
        rgba_output,
        use_cuda_graph,
    };
    let res = engine.generate(&req).map_err(|e| e.to_string())?;
    let out_path = out_json.unwrap_or_else(|| "out.png".to_string());
    std::fs::write(&out_path, &res.png_bytes)
        .map_err(|e| format!("failed to write output PNG '{out_path}': {e}"))?;
    println!(
        "[warp34 image] model={model} tp={} size={}x{}x{} steps={steps} cfg={cfg_scale:.1} seed={seed} cond_ms={:.2} vae_enc_ms={:.2} step0_ms={:.2} cached_ms={:.2} vae_dec_ms={:.2} total_ms={:.2} out={out_path}",
        engine.tp_size(),
        res.width,
        res.height,
        res.channels,
        res.timings.condition_encode_ms,
        res.timings.vae_encode_ms,
        res.timings.denoise_step0_ms,
        res.timings.denoise_cached_ms,
        res.timings.vae_decode_ms,
        res.timings.total_ms,
    );
    Ok(ExitCode::SUCCESS)
}

#[cfg(feature = "cuda")]
pub(crate) fn run_bench_image(options: CudaCliOptions) -> Result<ExitCode, String> {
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
        prof_rounds,
        out_json,
        ..
    } = options;
    ensure_image_model_dir(&model, &resolved_model, "bench-image")?;
    if tp_explicit && !tp_auto && !matches!(tp, 1 | 2) {
        return Err("--tp for QwenImage21 models must be 1, 2, or auto".into());
    }
    let condition_images = load_cli_condition_images(&image_urls, allow_remote_images)?;
    let (width, height) = crate::server::parse_size_spec(None, image_width, image_height)?;
    let requested_tp = if !tp_explicit || tp_auto { 0 } else { tp };
    let mut engine = crate::qwen_image::QwenImage21PipelineEngine::load(
        std::path::Path::new(&resolved_model),
        requested_tp,
    )
    .map_err(|e| e.to_string())?;
    let steps = image_steps.unwrap_or_else(|| engine.cfg.default_steps());
    let cfg_scale = cfg_scale.unwrap_or_else(|| engine.cfg.default_cfg_scale());
    let rounds = prof_rounds.max(1);
    let effective_prompt = if rgba_output && condition_images.is_empty() {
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
        rgba_output,
        use_cuda_graph,
    };
    // Warmup pass
    let _ = engine.generate(&req).map_err(|e| e.to_string())?;

    let mut cond_ms = 0.0;
    let mut vae_enc_ms = 0.0;
    let mut step0_ms = 0.0;
    let mut cached_ms = 0.0;
    let mut vae_dec_ms = 0.0;
    let mut total_ms = 0.0;
    let mut out_w = 0u32;
    let mut out_h = 0u32;
    let mut out_c = 0u8;
    for _ in 0..rounds {
        let r = engine.generate(&req).map_err(|e| e.to_string())?;
        cond_ms += r.timings.condition_encode_ms;
        vae_enc_ms += r.timings.vae_encode_ms;
        step0_ms += r.timings.denoise_step0_ms;
        cached_ms += r.timings.denoise_cached_ms;
        vae_dec_ms += r.timings.vae_decode_ms;
        total_ms += r.timings.total_ms;
        out_w = r.width;
        out_h = r.height;
        out_c = r.channels;
    }
    let inv = 1.0 / (rounds as f64);
    cond_ms *= inv;
    vae_enc_ms *= inv;
    step0_ms *= inv;
    cached_ms *= inv;
    vae_dec_ms *= inv;
    total_ms *= inv;
    let per_cached_step_ms = if steps > 1 {
        cached_ms / ((steps - 1) as f64)
    } else {
        0.0
    };
    println!(
        "[warp34 bench-image] model={model} tp={} size={}x{}x{} steps={steps} rounds={rounds} cond_ms={cond_ms:.2} vae_enc_ms={vae_enc_ms:.2} step0_ms={step0_ms:.2} cached_step_ms={per_cached_step_ms:.2} cached_total_ms={cached_ms:.2} vae_dec_ms={vae_dec_ms:.2} total_ms={total_ms:.2} img_per_s={:.3}",
        engine.tp_size(),
        out_w,
        out_h,
        out_c,
        1000.0 / total_ms,
    );
    if let Some(path) = out_json {
        let report = serde_json::json!({
            "model": model,
            "tp": engine.tp_size(),
            "width": out_w,
            "height": out_h,
            "channels": out_c,
            "steps": steps,
            "rounds": rounds,
            "condition_encode_ms": cond_ms,
            "vae_encode_ms": vae_enc_ms,
            "denoise_step0_ms": step0_ms,
            "denoise_cached_step_ms": per_cached_step_ms,
            "denoise_cached_total_ms": cached_ms,
            "vae_decode_ms": vae_dec_ms,
            "total_ms": total_ms,
            "images_per_sec": 1000.0 / total_ms,
        });
        std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap())
            .map_err(|e| format!("failed to write benchmark JSON '{path}': {e}"))?;
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(feature = "cuda")]
pub(crate) fn run_generate(
    options: CudaCliOptions,
    policy: KvFormatPolicy,
    spec_config: Option<crate::proposer::SpeculativeConfig>,
) -> Result<ExitCode, String> {
    if is_qwen_image_model(&options.resolved_model) {
        return run_image(options);
    }
    let CudaCliOptions {
        model,
        resolved_model,
        tp,
        prompt,
        system_prompt,
        sampling,
        image_urls,
        allow_remote_images,
        max_tokens,
        kv_format,
        kv_pages,
        use_cuda_graph,
        lora_modules,
        active_lora,
        adaptive_draft,
        ..
    } = options;
    let gen_kv_pages = kv_pages.or_else(|| {
        let min_pages = max_tokens.saturating_add(512).div_ceil(16);
        if min_pages > crate::model::DEFAULT_TARGET_KV_PAGES {
            let max_cap = if spec_config
                .as_ref()
                .is_some_and(|c| c.kind == crate::proposer::SpeculativeKind::DFlash2)
            {
                crate::dflash::DFLASH2_MAX_KV_CAPACITY / 16
            } else {
                super::options::MAX_CLI_KV_PAGES
            };
            Some(min_pages.min(max_cap))
        } else {
            None
        }
    });
    let mut engine = load_cli_engine_with_lora(
        &resolved_model,
        tp,
        policy,
        gen_kv_pages,
        use_cuda_graph,
        &spec_config,
        &lora_modules,
        active_lora.as_deref(),
    )
    .map_err(|e| e.to_string())?;
    engine.set_adaptive_draft(adaptive_draft);
    let (expanded_prompt, mm_images) = prepare_multimodal_prompt_and_images(
        &engine.cfg,
        &prompt,
        &image_urls,
        allow_remote_images,
    )?;
    let final_prompt = if let Some(ref sys) = system_prompt {
        let msgs = vec![
            crate::server::ChatMessage {
                tool_calls: Vec::new(),
                role: "system".to_string(),
                content: Some(sys.clone()),
                reasoning_content: None,
                tool_call_id: None,
            },
            crate::server::ChatMessage {
                tool_calls: Vec::new(),
                role: "user".to_string(),
                content: Some(expanded_prompt),
                reasoning_content: None,
                tool_call_id: None,
            },
        ];
        let chat_template = crate::chatml::ChatTemplate::from_model_dir(&engine.model_dir);
        let mut template_kwargs = serde_json::Map::new();
        template_kwargs.insert("enable_thinking".into(), serde_json::Value::Bool(false));
        chat_template.render(&msgs, None, true, &template_kwargs)?
    } else {
        expanded_prompt
    };
    let prompt_ids = engine.encode(&final_prompt).map_err(|e| e.to_string())?;
    let (gen_ids, prompt_len, gen_len, ttft_ms, decode_tok_per_s, itl_ms) = if sampling.is_custom()
    {
        let params = sampling.to_sampling_params(max_tokens, &engine.cfg.eos_token_ids);
        let m = engine
            .generate_multimodal_sampled_with_radix_cache(
                &prompt_ids,
                &mm_images,
                params,
                None,
                64,
                true,
            )
            .map_err(|e| e.to_string())?;
        (
            m.generated_token_ids,
            m.prompt_len,
            m.gen_len,
            m.ttft_ms,
            m.decode_tok_per_s,
            m.itl_ms,
        )
    } else if mm_images.is_empty() {
        let m = engine
            .generate_tokens(&prompt_ids, max_tokens, true)
            .map_err(|e| e.to_string())?;
        (
            m.generated_token_ids,
            m.prompt_len,
            m.gen_len,
            m.ttft_ms,
            m.decode_tok_per_s,
            m.itl_ms,
        )
    } else {
        let m = engine
            .generate_multimodal_with_radix_cache(&prompt_ids, &mm_images, max_tokens, 64, true)
            .map_err(|e| e.to_string())?;
        (
            m.generated_token_ids,
            m.prompt_len,
            m.gen_len,
            m.ttft_ms,
            m.decode_tok_per_s,
            m.itl_ms,
        )
    };
    let text = engine.decode(&gen_ids).map_err(|e| e.to_string())?;
    println!("{text}");
    let img_tag = if mm_images.is_empty() {
        String::new()
    } else {
        format!(" images={}", mm_images.len())
    };
    eprintln!(
        "[warp34 generate] model={model} tp={tp} kv={kv_format}{img_tag} prompt_toks={prompt_len} gen_toks={gen_len} ttft={ttft_ms:.2}ms decode={decode_tok_per_s:.2}tok/s ({itl_ms:.2}ms/tok)"
    );
    Ok(ExitCode::SUCCESS)
}

#[cfg(feature = "cuda")]
const REALISTIC_BENCH_PROMPT_CORPUS: &str = "\
<|im_start|>user\n\
Write a clean, well-commented Rust implementation of a bounded lock-free SPSC ring buffer with \
explicit acquire/release atomic ordering, a complexity analysis, and a unit test. Keep your \
explanation concise and avoid repeating the prompt.\n\
```rust\n\
use std::sync::atomic::{AtomicUsize, Ordering};\n\
pub struct RingBuffer<T, const N: usize> {\n\
    head: AtomicUsize,\n\
    tail: AtomicUsize,\n\
    slots: [std::mem::MaybeUninit<T>; N],\n\
}\n\
```\n\
<|im_end|>\n\
<|im_start|>assistant\n\
<think>\n\n</think>\n\n";

#[cfg(feature = "cuda")]
fn select_bench_prompt_seed(
    prompt: &str,
    prompt_explicit: bool,
    realistic_prompt: bool,
) -> (&'static str, &str) {
    if prompt_explicit {
        ("custom", prompt)
    } else if realistic_prompt {
        ("realistic", REALISTIC_BENCH_PROMPT_CORPUS)
    } else {
        ("synthetic", "The quick brown fox jumps over the lazy dog. ")
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn run_bench(
    options: CudaCliOptions,
    policy: KvFormatPolicy,
    spec_config: Option<crate::proposer::SpeculativeConfig>,
) -> Result<ExitCode, String> {
    if is_qwen_image_model(&options.resolved_model) {
        return run_bench_image(options);
    }
    let CudaCliOptions {
        model,
        resolved_model,
        tp,
        prompt,
        prompt_explicit,
        realistic_prompt,
        prompt_len,
        gen_len,
        kv_format,
        speculative_kind,
        bench_stage,
        batch_size,
        image_urls,
        allow_remote_images,
        out_json,
        kv_pages,
        use_cuda_graph,
        lora_modules,
        active_lora,
        adaptive_draft,
        ..
    } = options;
    let min_stage_tokens =
        super::options::bench_required_stage_tokens(&bench_stage, prompt_len, gen_len);
    let min_stage_pages = min_stage_tokens.div_ceil(16);
    let (pages, state_slot_seqs) = bench_serving_loader_plan(
        &bench_stage,
        min_stage_pages,
        batch_size,
        kv_pages,
        spec_config.as_ref(),
    );
    let mut engine = Qwen3_5Engine::load_for_serving_with_speculative_and_lora(
        &resolved_model,
        tp,
        policy,
        pages,
        use_cuda_graph,
        state_slot_seqs,
        spec_config.as_ref(),
        &lora_modules,
    )
    .map_err(|e| e.to_string())?;
    attach_cli_lora(&mut engine, &lora_modules, active_lora.as_deref(), true)
        .map_err(|e| e.to_string())?;
    engine.set_adaptive_draft(adaptive_draft);
    let (prompt_source, seed_text) =
        select_bench_prompt_seed(prompt.as_str(), prompt_explicit, realistic_prompt);
    let base_ids = engine.encode(seed_text).map_err(|e| e.to_string())?;
    if base_ids.is_empty() {
        return Err("benchmark prompt encoded to 0 tokens".into());
    }
    let make_prompt = |len: usize| -> Vec<i32> {
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            for &id in &base_ids {
                if out.len() < len {
                    out.push(id);
                }
            }
        }
        out
    };
    let synth_prompt = if prompt_explicit || realistic_prompt {
        let mut custom = base_ids.clone();
        custom.truncate(prompt_len);
        custom
    } else {
        make_prompt(prompt_len)
    };
    // Warmup pass (captures CUDA Graph on decode step 1, warms tiered MoE / L2, and ramps GPU boost clock out of P8)
    let _ = engine
        .generate_tokens(&synth_prompt, 64, false)
        .map_err(|e| e.to_string())?;

    let spec_label = speculative_kind.map(|k| match k {
        crate::proposer::SpeculativeKind::Mtp => "mtp",
        crate::proposer::SpeculativeKind::DFlash2 => "dflash2",
    });

    let mut decode_summary = serde_json::Value::Null;
    if matches!(bench_stage.as_str(), "decode" | "all") {
        engine.reset_all_states().map_err(|e| e.to_string())?;
        let metrics = {
            let _measured = crate::profiling::Range::new(c"warp34.bench.measured");
            engine
                .generate_tokens(&synth_prompt, gen_len, false)
                .map_err(|e| e.to_string())?
        };
        let accepted = engine.speculative.as_ref().map(|p| p.last_accepted.clone());
        let verified = engine
            .speculative
            .as_ref()
            .map(|p| p.last_verified_drafts.clone());
        let verify_ms_rounds = engine
            .speculative
            .as_ref()
            .map(|p| p.last_verify_ms.clone());
        let verify_rounds = accepted.as_ref().map(Vec::len);
        let total_accepted: usize = accepted.as_ref().map_or(0, |v| v.iter().copied().sum());
        let mean_accepted_drafts = verify_rounds.and_then(|r| {
            if r > 0 {
                Some(total_accepted as f64 / r as f64)
            } else {
                None
            }
        });
        let mean_tokens_per_round = mean_accepted_drafts.map(|a| 1.0 + a);
        let ms_per_verify_round = verify_rounds.and_then(|r| {
            if r > 0 {
                Some(metrics.decode_ms / r as f64)
            } else {
                None
            }
        });
        let kv_bytes_per_token: usize = engine.ranks[0]
            .kv_pool
            .layers
            .iter()
            .map(|l| {
                (l.layout.k_token_stride_bytes as usize + l.layout.v_token_stride_bytes as usize)
                    * l.layout.local_kv_heads as usize
            })
            .sum();
        decode_summary = serde_json::json!({
            "model": model,
            "tp": tp,
            "kv_format": kv_format,
            "kv_bytes_per_token": kv_bytes_per_token,
            "num_experts": engine.cfg.num_experts,
            "num_experts_per_tok": engine.cfg.num_experts_per_tok,
            "cuda_graph": engine.use_cuda_graph,
            "speculative": spec_label,
            // Latency-driven adaptive draft pruning (`--adaptive-draft`, the default) makes the
            // verify batch shape -- and therefore greedy tokens at numerical near-ties and the
            // acceptance record -- vary run to run. Record it so results can be interpreted.
            "adaptive_draft": adaptive_draft,
            "prompt_source": prompt_source,
            "accepted_drafts_per_round": accepted,
            "verified_drafts_per_round": verified,
            "verify_ms_per_round": verify_ms_rounds,
            "verify_rounds": verify_rounds,
            "measured_rounds": verify_rounds.unwrap_or(metrics.gen_len.saturating_sub(1)),
            "prompt_token_ids": synth_prompt,
            "generated_token_ids": metrics.generated_token_ids,
            "mean_accepted_drafts": mean_accepted_drafts,
            "mean_tokens_per_round": mean_tokens_per_round,
            "ms_per_verify_round": ms_per_verify_round,
            "prompt_len": metrics.prompt_len,
            "gen_len": metrics.gen_len,
            "ttft_ms": metrics.ttft_ms,
            "prefill_tok_per_s": metrics.prefill_tok_per_s,
            "decode_ms": metrics.decode_ms,
            "decode_tok_per_s": metrics.decode_tok_per_s,
            "itl_ms": metrics.itl_ms,
        });
    }

    let mut radix_summary = serde_json::Value::Null;
    if matches!(bench_stage.as_str(), "radix" | "all") {
        engine.reset_all_states().map_err(|e| e.to_string())?;
        let r_prompt_len = (prompt_len.max(128) / 64) * 64 + 8;
        let r_prompt = make_prompt(r_prompt_len);
        let r_gen = gen_len.clamp(4, 32);
        let cold = engine
            .generate_with_radix_cache(&r_prompt, r_gen, 64, false)
            .map_err(|e| e.to_string())?;
        let warm = engine
            .generate_with_radix_cache(&r_prompt, r_gen, 64, false)
            .map_err(|e| e.to_string())?;
        let lossless_parity = cold.generated_token_ids == warm.generated_token_ids;
        if !lossless_parity {
            return Err(
                "radix benchmark: warm prefix-hit output diverged from cold reference".into(),
            );
        }
        if warm.cached_prefix_tokens < 64 {
            return Err(format!(
                "radix benchmark: expected >= 64 cached prefix tokens on warm hit, got {}",
                warm.cached_prefix_tokens
            ));
        }
        let restored_proposer = engine.speculative.as_ref().map(|p| p.last_restored_tokens);
        let ttft_reduction_pct = if cold.ttft_ms > 0.0 {
            100.0 * (1.0 - warm.ttft_ms / cold.ttft_ms)
        } else {
            0.0
        };
        let ttft_speedup_x = if warm.ttft_ms > 0.0 {
            cold.ttft_ms / warm.ttft_ms
        } else {
            0.0
        };
        radix_summary = serde_json::json!({
            "prompt_len": r_prompt.len(),
            "gen_len": r_gen,
            "cold_ttft_ms": cold.ttft_ms,
            "warm_ttft_ms": warm.ttft_ms,
            "ttft_speedup_x": ttft_speedup_x,
            "ttft_reduction_pct": ttft_reduction_pct,
            "cached_prefix_tokens": warm.cached_prefix_tokens,
            "donated_seq_len": cold.donated_seq_len,
            "proposer_restored_tokens": restored_proposer,
            "warm_decode_tok_per_s": warm.decode_tok_per_s,
            "lossless_parity": lossless_parity,
        });
    }

    let mut scheduler_summary = serde_json::Value::Null;
    if matches!(bench_stage.as_str(), "scheduler" | "all") {
        let shared_prefix = make_prompt(64);
        let max_spec_slots = engine
            .speculative
            .as_ref()
            .map_or(8, |p| p.batch_slot_count());
        let batch = BenchSchedulerBatch::new(batch_size, max_spec_slots);
        scheduler_summary = run_bench_scheduler_stage(
            &mut engine,
            &base_ids,
            &shared_prefix,
            batch,
            gen_len,
            speculative_kind,
        )?;
        if let Some(cap) = mtp_probe_width(
            speculative_kind,
            engine.cfg.num_experts,
            batch.max_active_seqs,
        ) {
            // Keep throughput on the requested batch. Independently exercise scheduled
            // MTP at the policy boundary, after the timed run and with reset state.
            scheduler_summary["mtp_probe"] = run_bench_scheduler_stage(
                &mut engine,
                &base_ids,
                &shared_prefix,
                BenchSchedulerBatch::new(cap, max_spec_slots),
                gen_len,
                speculative_kind,
            )?;
        }
    }

    let mut vision_summary = serde_json::Value::Null;
    if bench_stage == "vision" || (bench_stage == "all" && engine.cfg.vision_config.is_some()) {
        let vis_ready = match engine.ensure_vision_encoder() {
            Ok(()) => true,
            Err(e) if bench_stage == "all" => {
                vision_summary = serde_json::json!({
                    "skipped": true,
                    "reason": e.to_string(),
                });
                false
            }
            Err(e) => return Err(e.to_string()),
        };
        if vis_ready {
            engine.reset_all_states().map_err(|e| e.to_string())?;
            // The vision parity gate compares cold vs warm greedy output. Compressed
            // `WHT128-Q8_0` GDN checkpoints carry ~43 dB SNR roundtrip drift that can flip a
            // near-tie first token (observed on `sm_89`, where `tq4` resolves the attention
            // tail to hardware `FP8 E4M3` and shifts the cold logits). Retain exact `FP32`
            // GDN state for this comparison so the gate demands bit-exact parity on every
            // architecture; the compressed pool stays enabled for serving and other stages.
            engine.set_exact_gdn_checkpoints(true);
            let urls = if image_urls.is_empty() {
                vec!["rgb://https://warp34.test/bench_img_a.ppm".to_string()]
            } else {
                image_urls.clone()
            };
            let (v_prompt_str, mm_imgs_a) = prepare_multimodal_prompt_and_images(
                &engine.cfg,
                "Describe the colors, geometry, and layout of the image in detail across several sentences.",
                &urls,
                allow_remote_images,
            )?;
            let (_, mm_imgs_b) = prepare_multimodal_prompt_and_images(
                &engine.cfg,
                "Describe the colors, geometry, and layout of the image in detail across several sentences.",
                &["rgb://https://warp34.test/bench_img_b_distinct.ppm".to_string()],
                allow_remote_images,
            )?;
            let mut v_prompt_ids = engine.encode(&v_prompt_str).map_err(|e| e.to_string())?;
            while v_prompt_ids.len() < 72 {
                v_prompt_ids.extend_from_slice(&base_ids);
            }
            let v_gen = gen_len.clamp(4, 32);
            let cold = engine
                .generate_multimodal_with_radix_cache(&v_prompt_ids, &mm_imgs_a, v_gen, 64, false)
                .map_err(|e| e.to_string())?;
            let warm = engine
                .generate_multimodal_with_radix_cache(&v_prompt_ids, &mm_imgs_a, v_gen, 64, false)
                .map_err(|e| e.to_string())?;
            let distinct = engine
                .generate_multimodal_with_radix_cache(&v_prompt_ids, &mm_imgs_b, 4, 64, false)
                .map_err(|e| e.to_string())?;
            let (lossless_parity, prefix_match_tokens) = vision_warm_parity_ok(
                &cold.generated_token_ids,
                &warm.generated_token_ids,
                engine.has_checkpoint_pool(),
            );
            if !lossless_parity {
                return Err(format!(
                    "vision benchmark: warm multimodal radix hit diverged from cold reference (prefix_match={prefix_match_tokens}/{v_gen}, compressed_ckpt={}, cached_prefix={}, cold_sample={:?}, warm_sample={:?})",
                    engine.has_checkpoint_pool(),
                    warm.cached_prefix_tokens,
                    &cold.generated_token_ids[..cold.generated_token_ids.len().min(8)],
                    &warm.generated_token_ids[..warm.generated_token_ids.len().min(8)],
                ));
            }
            if warm.cached_prefix_tokens < 64 {
                return Err(format!(
                    "vision benchmark: expected >= 64 cached prefix tokens on warm image hit, got {}",
                    warm.cached_prefix_tokens
                ));
            }
            let content_hash_isolated = distinct.cached_prefix_tokens < 64;
            if !content_hash_isolated {
                return Err(format!(
                    "vision benchmark: distinct image falsely matched {} cached prefix tokens",
                    distinct.cached_prefix_tokens
                ));
            }
            let merge_sz = engine
                .cfg
                .vision_config
                .as_ref()
                .map_or(2, |v| v.spatial_merge_size);
            let visual_tokens: usize = mm_imgs_a
                .iter()
                .map(|img| img.num_merged_tokens(merge_sz))
                .sum();
            let ttft_reduction_pct = if cold.ttft_ms > 0.0 {
                100.0 * (1.0 - warm.ttft_ms / cold.ttft_ms)
            } else {
                0.0
            };
            let ttft_speedup_x = if warm.ttft_ms > 0.0 {
                cold.ttft_ms / warm.ttft_ms
            } else {
                0.0
            };
            vision_summary = serde_json::json!({
                "image_grid_thw": mm_imgs_a.first().map(|img| img.grid_thw),
                "visual_tokens": visual_tokens,
                "prompt_len": v_prompt_ids.len(),
                "gen_len": v_gen,
                "cold_ttft_ms": cold.ttft_ms,
                "warm_ttft_ms": warm.ttft_ms,
                "ttft_speedup_x": ttft_speedup_x,
                "ttft_reduction_pct": ttft_reduction_pct,
                "cached_prefix_tokens": warm.cached_prefix_tokens,
                "distinct_image_cached_tokens": distinct.cached_prefix_tokens,
                "content_hash_isolated": content_hash_isolated,
                "warm_decode_tok_per_s": warm.decode_tok_per_s,
                "lossless_parity": lossless_parity,
                "gdn_checkpoint_policy": "exact",
            });
            // Restore the compressed serving default only with an empty radix: the exact
            // FP32 nodes donated above are not `GdnCheckpointPool`-tagged, so flipping back
            // while they are live would break checkpoint-pool slot accounting.
            engine.reset_all_states().map_err(|e| e.to_string())?;
            engine.set_exact_gdn_checkpoints(false);
        }
    }

    let summary = match bench_stage.as_str() {
        "decode" => decode_summary,
        "radix" => radix_summary,
        "scheduler" => scheduler_summary,
        "vision" => vision_summary,
        "all" => serde_json::json!({
            "model": model,
            "tp": tp,
            "kv_format": kv_format,
            "speculative": spec_label,
            "decode": decode_summary,
            "radix": radix_summary,
            "scheduler": scheduler_summary,
            "vision": vision_summary,
        }),
        _ => unreachable!(),
    };
    println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    if let Some(out_p) = out_json {
        fs::write(out_p, serde_json::to_string_pretty(&summary).unwrap())
            .map_err(|e| e.to_string())?;
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
struct BenchSchedulerBatch {
    requested: usize,
    max_active_seqs: usize,
}

#[cfg(feature = "cuda")]
impl BenchSchedulerBatch {
    fn new(requested: usize, max_spec_slots: usize) -> Self {
        Self {
            requested,
            max_active_seqs: requested.min(8).min(max_spec_slots.max(1)),
        }
    }
}

#[cfg(feature = "cuda")]
fn sparse_mtp_cap(
    kind: Option<crate::proposer::SpeculativeKind>,
    num_experts: usize,
) -> Option<usize> {
    // Matches `engine_worker::effective_spec_batch_limit`, which caps MTP at
    // B=4 and DFlash2 at B=2 on sparse MoE models (16 verify tokens/round).
    let is_dflash = matches!(kind?, crate::proposer::SpeculativeKind::DFlash2);
    crate::engine_worker::sparse_moe_spec_batch_cap(num_experts, is_dflash)
}

#[cfg(feature = "cuda")]
fn mtp_probe_width(
    kind: Option<crate::proposer::SpeculativeKind>,
    num_experts: usize,
    max_active_seqs: usize,
) -> Option<usize> {
    sparse_mtp_cap(kind, num_experts).filter(|&cap| max_active_seqs > cap)
}

#[cfg(feature = "cuda")]
fn validate_bench_scheduler_rounds(
    kind: Option<crate::proposer::SpeculativeKind>,
    num_experts: usize,
    max_active_seqs: usize,
    turn_peak_active: [u64; 2],
    verify_rounds: u64,
) -> Result<(), String> {
    if let Some(cap) = sparse_mtp_cap(kind, num_experts) {
        if turn_peak_active != [max_active_seqs as u64; 2] {
            return Err(format!(
                "scheduler benchmark: both sparse MTP turns must reach B{max_active_seqs} (turn peaks: {turn_peak_active:?})"
            ));
        }
        if max_active_seqs > cap {
            return Ok(()); // The separately timed probe must exercise scheduled MTP.
        }
    }
    if kind.is_some() && verify_rounds == 0 {
        return Err(format!(
            "scheduler benchmark: speculative B{max_active_seqs} executed 0 scheduled verify rounds (turn peaks: {turn_peak_active:?})"
        ));
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn run_bench_scheduler_stage(
    engine: &mut Qwen3_5Engine,
    base_ids: &[i32],
    shared_prefix: &[i32],
    batch: BenchSchedulerBatch,
    gen_len: usize,
    speculative_kind: Option<crate::proposer::SpeculativeKind>,
) -> Result<serde_json::Value, String> {
    let batch_size = batch.requested;
    engine.reset_all_states().map_err(|e| e.to_string())?;
    let s_gen = gen_len.clamp(8, 32);
    let mut batch_prompts = Vec::with_capacity(batch_size);
    for b in 0..batch_size {
        let mut p = shared_prefix.to_vec();
        for t in 0..16 {
            p.push(base_ids[(b * 7 + t) % base_ids.len()]);
        }
        batch_prompts.push(p);
    }
    // Seed shared 64-token prefix into MambaRadixCache so Turn 1 exercises shared-prefix hits.
    let _ = engine
        .generate_with_radix_cache(&batch_prompts[0], 2, 64, false)
        .map_err(|e| e.to_string())?;
    let sched_cfg = crate::scheduler::SchedulerConfig {
        max_num_seqs: batch.max_active_seqs,
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    let (turn1_res, stats1) =
        crate::engine_worker::run_batch_in_place(engine, &batch_prompts, s_gen, sched_cfg)?;
    let mut turn2_prompts = Vec::with_capacity(batch_size);
    for (b, (p1, (gen1, _))) in batch_prompts.iter().zip(turn1_res.iter()).enumerate() {
        let mut p2 = Vec::with_capacity(p1.len() + gen1.len() + 16);
        p2.extend_from_slice(p1);
        p2.extend_from_slice(gen1);
        for t in 0..16 {
            p2.push(base_ids[(b * 11 + t + 3) % base_ids.len()]);
        }
        turn2_prompts.push(p2);
    }
    let (turn2_res, stats2) =
        crate::engine_worker::run_batch_in_place(engine, &turn2_prompts, s_gen, sched_cfg)?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let turn1_prompt_tokens: usize = batch_prompts.iter().map(Vec::len).sum();
    let turn2_prompt_tokens: usize = turn2_prompts.iter().map(Vec::len).sum();
    let total_prompt_tokens = turn1_prompt_tokens + turn2_prompt_tokens;
    let turn1_cached_tokens: usize = turn1_res.iter().map(|(_, c)| *c).sum();
    let turn2_cached_tokens: usize = turn2_res.iter().map(|(_, c)| *c).sum();
    let total_cached_tokens = turn1_cached_tokens + turn2_cached_tokens;
    if turn2_cached_tokens < batch_size * 64 {
        return Err(format!(
            "scheduler benchmark: expected >= {} cached tokens on Turn 2 continuation, got {}",
            batch_size * 64,
            turn2_cached_tokens
        ));
    }
    let total_gen_tokens: usize = turn1_res.iter().map(|(g, _)| g.len()).sum::<usize>()
        + turn2_res.iter().map(|(g, _)| g.len()).sum::<usize>();
    let verify_rounds = stats1
        .verify_rounds
        .load(std::sync::atomic::Ordering::Relaxed)
        + stats2
            .verify_rounds
            .load(std::sync::atomic::Ordering::Relaxed);
    let accepted_drafts = stats1
        .accepted_drafts
        .load(std::sync::atomic::Ordering::Relaxed)
        + stats2
            .accepted_drafts
            .load(std::sync::atomic::Ordering::Relaxed);
    let turn_peak_active =
        [&stats1, &stats2].map(|s| s.peak_active.load(std::sync::atomic::Ordering::Relaxed));
    validate_bench_scheduler_rounds(
        speculative_kind,
        engine.cfg.num_experts,
        sched_cfg.max_num_seqs,
        turn_peak_active,
        verify_rounds,
    )?;
    let mean_accepted_drafts =
        (verify_rounds > 0).then(|| accepted_drafts as f64 / verify_rounds as f64);
    let aggregate_decode_tok_per_s = if wall_ms > 0.0 {
        total_gen_tokens as f64 * 1000.0 / wall_ms
    } else {
        0.0
    };
    let total_tok_per_s = if wall_ms > 0.0 {
        (total_prompt_tokens + total_gen_tokens) as f64 * 1000.0 / wall_ms
    } else {
        0.0
    };
    Ok(serde_json::json!({
        "batch_size": batch_size,
        "max_active_seqs": sched_cfg.max_num_seqs,
        "turn_peak_active": turn_peak_active,
        "turns": 2,
        "total_prompt_tokens": total_prompt_tokens,
        "total_cached_prefix_tokens": total_cached_tokens,
        "turn2_cached_prefix_tokens": turn2_cached_tokens,
        "radix_hit_rate": engine.radix.hit_rate(),
        "total_gen_tokens": total_gen_tokens,
        "verify_rounds": verify_rounds,
        "accepted_drafts": accepted_drafts,
        "mean_accepted_drafts": mean_accepted_drafts,
        "wall_ms": wall_ms,
        "aggregate_decode_tok_per_s": aggregate_decode_tok_per_s,
        "total_tok_per_s": total_tok_per_s,
    }))
}

#[cfg(feature = "cuda")]
pub(crate) fn serve_state_slot_seqs(
    max_num_seqs: usize,
    spec_config: Option<&crate::proposer::SpeculativeConfig>,
) -> usize {
    if spec_config.is_some_and(|c| c.kind == crate::proposer::SpeculativeKind::DFlash2) {
        max_num_seqs.max(6)
    } else {
        max_num_seqs
    }
}

/// Plan `(kv_pages, state_slot_seqs)` for `warp34 bench` so every stage loads through the serving
/// loader (`load_for_serving_with_speculative_and_lora`) — matching `warp34 serve`'s VRAM planner,
/// MoE residency decision, and DFlash2 state-slot reservation — without over-allocating 8-sequence
/// GDN state on single-stream `--stage decode` runs.
#[cfg(feature = "cuda")]
pub(crate) fn bench_serving_loader_plan(
    bench_stage: &str,
    min_stage_pages: usize,
    batch_size: usize,
    kv_pages: Option<usize>,
    spec_config: Option<&crate::proposer::SpeculativeConfig>,
) -> (Option<usize>, usize) {
    let multi_seq_stage = matches!(bench_stage, "scheduler" | "all");
    let default_pages = if multi_seq_stage {
        if spec_config.is_some() {
            Some(min_stage_pages.max(512))
        } else if min_stage_pages > crate::model::DEFAULT_TARGET_KV_PAGES {
            Some(min_stage_pages)
        } else {
            Some(crate::model::DEFAULT_SERVING_TARGET_KV_PAGES)
        }
    } else if spec_config.is_some() {
        Some(min_stage_pages.max(256))
    } else if min_stage_pages > crate::model::DEFAULT_TARGET_KV_PAGES {
        Some(min_stage_pages)
    } else {
        Some(crate::model::DEFAULT_TARGET_KV_PAGES)
    };
    let pages = kv_pages.or(default_pages);
    let base_seqs = if multi_seq_stage {
        batch_size.max(8)
    } else {
        1
    };
    let state_slot_seqs = serve_state_slot_seqs(base_seqs, spec_config);
    (pages, state_slot_seqs)
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub(crate) struct ServeBootSummary {
    pub(crate) served_model: String,
    pub(crate) checkpoint_label: String,
    pub(crate) gpu_name: String,
    pub(crate) gpu_sm_tag: String,
    pub(crate) gpu_sm_count: i32,
    pub(crate) tp_size: usize,
    pub(crate) dp_size: usize,
    pub(crate) dp_routing: &'static str,
    pub(crate) total_vram_bytes: usize,
    pub(crate) post_load_free_vram_bytes: usize,
    pub(crate) kv_policy: KvFormatPolicy,
    pub(crate) supports_fp8_kv: bool,
    pub(crate) kv_head_dim: usize,
    pub(crate) kv_has_tq4_layers: bool,
    pub(crate) kv_compression_ratio: f64,
    pub(crate) kv_policy_explicit: bool,
    pub(crate) kv_policy_auto_adjusted: bool,
    pub(crate) kv_pages: usize,
    pub(crate) context_limit: usize,
    pub(crate) auto_fit_ceiling_tokens: usize,
    pub(crate) context_auto_fitted: bool,
    pub(crate) kv_pool_bytes_per_rank: usize,
    pub(crate) state_slots: usize,
    pub(crate) state_pool_bytes_per_rank: usize,
    pub(crate) ckpt_vram_slots: usize,
    pub(crate) ckpt_host_slots: usize,
    pub(crate) ckpt_bytes_per_slot: usize,
    pub(crate) weight_bytes_per_rank: usize,
    pub(crate) scratch_bytes_per_rank: usize,
    pub(crate) host_embed_offload: bool,
    pub(crate) embed_saved_bytes: usize,
    pub(crate) speculative_label: String,
    pub(crate) max_num_seqs: usize,
    pub(crate) bind_addr: String,
    pub(crate) auth_enabled: bool,
    pub(crate) webui_enabled: bool,
    pub(crate) use_cuda_graph: bool,
    pub(crate) default_sampling_params: crate::parser::SamplingParams,
    pub(crate) sampling_from_generation_config: bool,
    pub(crate) sampling_overridden: bool,
    pub(crate) fixed_sampling_seed: Option<u64>,
    pub(crate) chat_template_source: String,
    pub(crate) preserve_thinking: bool,
    pub(crate) default_reasoning_effort: Option<String>,
    pub(crate) reasoning_effort_budget: bool,
    pub(crate) default_reasoning_budget: Option<usize>,
    pub(crate) default_reasoning_budget_message: Option<String>,
    pub(crate) vision_banner: Option<String>,
    pub(crate) router_banner: Option<String>,
    pub(crate) lora_adapters: Vec<String>,
}

#[cfg(feature = "cuda")]
fn format_thinking_banner_line(
    default_effort: Option<&str>,
    effort_budget: bool,
    default_budget: Option<usize>,
    default_message: Option<&str>,
) -> String {
    let effort_prefix = default_effort.map(|e| format!("effort={e} [configured], "));
    let effort = if effort_budget {
        format!(
            "effort-budget=on (ceil={})",
            crate::server::DEFAULT_MAX_REASONING_BUDGET_TOKENS
        )
    } else {
        "effort-budget=off [configured]".to_string()
    };
    let budget = match default_budget {
        Some(n) => format!("budget={n} [configured]"),
        None if effort_budget => "budget=auto".to_string(),
        None => "budget=unlimited".to_string(),
    };
    let cutoff = match default_message {
        Some("") => "cutoff=none [configured]".to_string(),
        Some(m) => {
            let trimmed = m.trim().replace('\n', " ");
            let preview = if trimmed.chars().count() > 48 {
                let s: String = trimmed.chars().take(45).collect();
                format!("{s}...")
            } else {
                trimmed
            };
            format!("cutoff=\"{preview}\" [configured]")
        }
        None if effort_budget || default_budget.is_some() => {
            let trimmed = crate::server::DEFAULT_REASONING_BUDGET_MESSAGE
                .trim()
                .replace('\n', " ");
            format!("cutoff=\"{trimmed}\" [default]")
        }
        None => "cutoff=none".to_string(),
    };
    format!(
        "{}{effort}, {budget}, {cutoff}",
        effort_prefix.unwrap_or_default()
    )
}

#[cfg(feature = "cuda")]
fn format_sampling_banner_line(
    p: &crate::parser::SamplingParams,
    from_generation_config: bool,
    overridden: bool,
    fixed_seed: Option<u64>,
) -> String {
    let tag = match (from_generation_config, overridden) {
        (true, true) => "[generation_config.json + CLI overrides]",
        (false, true) => "[default + CLI overrides]",
        (true, false) => "[generation_config.json]",
        (false, false) => "[default]",
    };
    let mut parts = vec![if p.temperature == 0.0 {
        "temp=0.0 (greedy)".into()
    } else {
        format!("temp={}", p.temperature)
    }];
    if p.top_p < 1.0 {
        parts.push(format!("top_p={}", p.top_p));
    }
    if p.top_k > 0 {
        parts.push(format!("top_k={}", p.top_k));
    }
    if p.min_p > 0.0 {
        parts.push(format!("min_p={}", p.min_p));
    }
    if (p.repetition_penalty - 1.0).abs() > f32::EPSILON {
        parts.push(format!("rep_pen={}", p.repetition_penalty));
    }
    if p.presence_penalty.abs() > f32::EPSILON {
        parts.push(format!("pres_pen={}", p.presence_penalty));
    }
    if p.frequency_penalty.abs() > f32::EPSILON {
        parts.push(format!("freq_pen={}", p.frequency_penalty));
    }
    let seed = fixed_seed.map_or_else(|| "random per request".into(), |seed| seed.to_string());
    format!("{} {tag}; seed={seed}", parts.join(", "))
}

#[cfg(feature = "cuda")]
pub(crate) fn format_serve_boot_banner(s: &ServeBootSummary) -> String {
    let gib = 1024.0 * 1024.0 * 1024.0;
    let mib = 1024.0 * 1024.0;
    let kv_desc = match s.kv_policy {
        KvFormatPolicy::Tq4 if s.kv_has_tq4_layers && s.supports_fp8_kv => {
            format!(
                "tq4 ({:.2}x, rotated TQ4 + FP8 tail)",
                s.kv_compression_ratio
            )
        }
        KvFormatPolicy::Tq4 if s.kv_has_tq4_layers => {
            format!(
                "tq4 ({:.2}x, rotated TQ4 + Q8_0 tail)",
                s.kv_compression_ratio
            )
        }
        KvFormatPolicy::Tq4 if s.supports_fp8_kv => {
            format!("tq4 ({:.2}x, all-boundary FP8)", s.kv_compression_ratio)
        }
        KvFormatPolicy::Tq4 => {
            format!("tq4 ({:.2}x, all-boundary Q8_0)", s.kv_compression_ratio)
        }
        KvFormatPolicy::Tq4All => format!(
            "tq4_all (3.88x, {}B/row TQ4 all attention layers)",
            66 * (s.kv_head_dim / 128).max(1)
        ),
        KvFormatPolicy::Fp8 => format!(
            "fp8 (1.94x, {}B/row hardware E4M3)",
            s.kv_head_dim + 4 * (s.kv_head_dim / 128).max(1)
        ),
        KvFormatPolicy::Q8_0 => format!("q8_0 (1.88x, {}B/row)", 68 * (s.kv_head_dim / 64).max(1)),
        KvFormatPolicy::Fp16 => format!("fp16 (1.00x, {}B/row)", s.kv_head_dim.saturating_mul(2)),
        KvFormatPolicy::Bf16 => format!("bf16 (1.00x, {}B/row)", s.kv_head_dim.saturating_mul(2)),
    };
    let kv_mode_tag = match (s.kv_policy, s.kv_policy_auto_adjusted, s.kv_policy_explicit) {
        (KvFormatPolicy::Fp16, true, _) => "[auto: fp16 fallback for non-256 head_dim]",
        (KvFormatPolicy::Tq4All, true, _) => "[auto: fewer KV bytes per token than tq4]",
        (_, true, _) => "[auto-adjusted]",
        (_, false, true) => "[configured]",
        (_, false, false) => "[auto]",
    };
    let ctx_mode_tag = if s.context_auto_fitted {
        format!("[auto-fit ceiling: {} tokens]", s.auto_fit_ceiling_tokens)
    } else {
        "[configured]".to_string()
    };
    let embed_desc = if s.host_embed_offload {
        format!(
            "host-mapped ({:.2} GiB VRAM saved) [auto]",
            s.embed_saved_bytes as f64 / gib
        )
    } else {
        "gpu-resident".to_string()
    };
    let ckpt_desc = if s.ckpt_vram_slots + s.ckpt_host_slots > 0 {
        format!(
            " + {} WHT128-Q8_0 ckpts ({} VRAM + {} Host, {:.1} MiB/slot)",
            s.ckpt_vram_slots + s.ckpt_host_slots,
            s.ckpt_vram_slots,
            s.ckpt_host_slots,
            s.ckpt_bytes_per_slot as f64 / mib,
        )
    } else {
        String::new()
    };
    let model_line = if s.served_model == s.checkpoint_label {
        s.served_model.clone()
    } else {
        format!("{} ({})", s.served_model, s.checkpoint_label)
    };
    let sampling_line = format_sampling_banner_line(
        &s.default_sampling_params,
        s.sampling_from_generation_config,
        s.sampling_overridden,
        s.fixed_sampling_seed,
    );
    let thinking_line = format_thinking_banner_line(
        s.default_reasoning_effort.as_deref(),
        s.reasoning_effort_budget,
        s.default_reasoning_budget,
        s.default_reasoning_budget_message.as_deref(),
    );
    let lora_line = match s.lora_adapters.len() {
        0 => String::new(),
        1 => format!("  LoRA         : {}\n", s.lora_adapters[0]),
        n => format!(
            "  LoRA         : {} ({n} adapters)\n",
            s.lora_adapters.join(", ")
        ),
    };
    let vision_line = s
        .vision_banner
        .as_deref()
        .map(|v| format!("  Vision       : {v}\n"))
        .unwrap_or_default();
    let router_line = s
        .router_banner
        .as_deref()
        .map(|r| format!("  Router       : {r}\n"))
        .unwrap_or_default();
    let total_gpus = s.tp_size.saturating_mul(s.dp_size.max(1));
    let topology_tag = if s.dp_size > 1 {
        format!(
            "tp={}, dp={}, routing={}",
            s.tp_size, s.dp_size, s.dp_routing
        )
    } else {
        format!("tp={}", s.tp_size)
    };
    let seqs_label = if s.dp_size > 1 {
        format!(
            "{}/replica ({} total)",
            s.max_num_seqs,
            s.max_num_seqs.saturating_mul(s.dp_size)
        )
    } else {
        s.max_num_seqs.to_string()
    };
    format!(
        concat!(
            "\n",
            "                          _____  __ __\n",
            " _      ______ _________ |__  / / // /\n",
            "| | /| / / __ `/ ___/ __ \\/_ < / // /_\n",
            "| |/ |/ / /_/ / /  / /_/ /__/ /__  __/\n",
            "|__/|__/\\__,_/_/  / .___/____/  /_/    v{}\n",
            "                 /_/                   Hybrid GDN + Attention + MoE CUDA Engine\n",
            "\n",
            "  Model        : {}\n",
            "{}",
            "  Hardware     : {}x {} ({}, {} SMs, {:.2} GiB VRAM) [{}]\n",
            "  Speculative  : {}\n",
            "  Sampling     : {}\n",
            "  Template     : {} (preserve_thinking={})\n",
            "  Thinking     : {}\n",
            "{}",
            "{}",
            "  KV Cache     : {} {}\n",
            "  Context      : {} tokens per request ({} KV pages, {:.2} GiB/rank) {}\n",
            "  GDN States   : {} slots ({:.2} GiB/rank, max_num_seqs={}){} [auto-sized]\n",
            "  Placement    : weights={:.2} GiB, scratch={:.0} MiB, embed={}, free={:.0} MiB\n",
            "  Endpoint     : http://{} (auth={}, webui={}, cuda_graph={})\n",
        ),
        env!("CARGO_PKG_VERSION"),
        model_line,
        lora_line,
        total_gpus,
        s.gpu_name,
        s.gpu_sm_tag,
        s.gpu_sm_count,
        s.total_vram_bytes as f64 / gib,
        topology_tag,
        s.speculative_label,
        sampling_line,
        s.chat_template_source,
        s.preserve_thinking,
        thinking_line,
        vision_line,
        router_line,
        kv_desc,
        kv_mode_tag,
        s.context_limit,
        s.kv_pages,
        s.kv_pool_bytes_per_rank as f64 / gib,
        ctx_mode_tag,
        s.state_slots,
        s.state_pool_bytes_per_rank as f64 / gib,
        seqs_label,
        ckpt_desc,
        s.weight_bytes_per_rank as f64 / gib,
        s.scratch_bytes_per_rank as f64 / mib,
        embed_desc,
        s.post_load_free_vram_bytes as f64 / mib,
        s.bind_addr,
        if s.auth_enabled {
            "enabled"
        } else {
            "disabled"
        },
        if s.webui_enabled {
            "enabled"
        } else {
            "disabled"
        },
        if s.use_cuda_graph {
            "enabled"
        } else {
            "disabled"
        },
    )
}

#[cfg(feature = "cuda")]
pub(crate) fn run_serve(
    options: CudaCliOptions,
    policy: KvFormatPolicy,
    spec_config: Option<crate::proposer::SpeculativeConfig>,
) -> Result<ExitCode, String> {
    let CudaCliOptions {
        model: raw_model,
        mut serve,
        resolved_model,
        tp,
        tp_auto,
        tp_explicit,
        dp,
        dp_auto,
        host,
        explicit_host,
        port,
        allow_remote_images,
        kv_format,
        explicit_kv_format,
        kv_pages,
        use_cuda_graph,
        lora_modules,
        speculative_choice,
        adaptive_draft,
        offline,
        ..
    } = options;
    let checkpoint_label = raw_model.clone();
    let model = serve
        .model_name
        .map_or(raw_model, |name| name.trim().to_string());
    let max_num_seqs = serve.options.max_num_seqs;
    let max_model_len = serve.options.max_model_len;
    let auth_enabled = serve.options.api_key.is_some();
    let webui_enabled = serve.options.webui;
    let spec_label = match spec_config.as_ref().map(|s| s.kind) {
        Some(crate::proposer::SpeculativeKind::Mtp) => {
            format!("mtp (k={})", spec_config.as_ref().map_or(3, |s| s.mtp_k))
        }
        Some(crate::proposer::SpeculativeKind::DFlash2) => {
            if let Some(draft) = spec_config.as_ref().and_then(|s| s.draft_model.as_deref()) {
                let p = std::path::Path::new(draft);
                let draft_short = p
                    .parent()
                    .filter(|par| par.file_name().and_then(|n| n.to_str()) == Some("snapshots"))
                    .and_then(|par| par.parent())
                    .and_then(|repo| repo.file_name())
                    .and_then(|n| n.to_str())
                    .and_then(|n| n.strip_prefix("models--"))
                    .and_then(|s| s.split_once("--"))
                    .map_or_else(
                        || {
                            p.file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or(draft)
                                .to_string()
                        },
                        |(org, name)| format!("{org}/{name}"),
                    );
                format!("dflash2 ({draft_short})")
            } else {
                "dflash2".to_string()
            }
        }
        None => "none".to_string(),
    };
    let spec_label = if speculative_choice == SpeculativeChoice::Auto && spec_config.is_some() {
        format!("{spec_label} [auto]")
    } else {
        spec_label
    };
    let host = resolve_serve_host(
        &host,
        explicit_host,
        std::env::var("WARP34_HOST").ok().as_deref(),
    );
    let image_model = is_qwen_image_model(&resolved_model);
    let lora_blends = std::mem::take(&mut serve.lora_blends);
    if image_model && !lora_blends.is_empty() {
        return Err("--lora-blend is only supported when serving text models".into());
    }
    let sampling_overridden = serve.options.sampling_overrides.is_custom();
    let fixed_sampling_seed = serve.options.sampling_overrides.seed;
    if image_model && sampling_overridden {
        return Err("text sampling flags are not supported when serving image models".into());
    }
    let bind_addr = format!("{host}:{port}");
    preflight_bind_addr(&bind_addr, port)?;
    let num_gpus = crate::cuda::CudaDevice::count()
        .map_err(|e| format!("failed to query CUDA device count: {e}"))?
        .max(1) as usize;

    if image_model {
        if tp_explicit && !tp_auto && !matches!(tp, 1 | 2) {
            return Err("--tp for QwenImage21 models must be 1, 2, or auto".into());
        }
        let dp_routing = serve.options.dp_routing;
        let (effective_tp, effective_dp) = if dp_auto {
            let t = if tp_explicit && !tp_auto { tp } else { 1 };
            (t, (num_gpus / t).max(1))
        } else if dp > 1 {
            let t = if tp_explicit && !tp_auto { tp } else { 1 };
            (t, dp)
        } else {
            let t = if !tp_explicit || tp_auto { 0 } else { tp };
            (t, 1)
        };
        if effective_dp > 1 {
            let needed = effective_tp.saturating_mul(effective_dp);
            if needed > num_gpus {
                return Err(format!(
                    "--tp {effective_tp} --dp {effective_dp} requires {needed} CUDA GPUs, but only {num_gpus} visible"
                ));
            }
            println!(
                "[warp34 serve] loading QwenImage21 model={model} tp={effective_tp} dp={effective_dp} routing={} for http://{bind_addr}",
                dp_routing.as_str()
            );
            let webui_enabled = serve.options.webui;
            let loaders: Vec<
                Box<
                    dyn FnOnce() -> Result<crate::qwen_image::QwenImage21PipelineEngine, String>
                        + Send,
                >,
            > = (0..effective_dp)
                .map(|dp_rank| {
                    let worker_model = resolved_model.clone();
                    let devices: Vec<i32> = (0..effective_tp)
                        .map(|r| (dp_rank * effective_tp + r) as i32)
                        .collect();
                    Box::new(move || {
                        crate::qwen_image::QwenImage21PipelineEngine::load_with_devices(
                            std::path::Path::new(&worker_model),
                            &devices,
                        )
                        .map_err(|e| e.to_string())
                    })
                        as Box<
                            dyn FnOnce() -> Result<
                                    crate::qwen_image::QwenImage21PipelineEngine,
                                    String,
                                > + Send,
                        >
                })
                .collect();
            let state = crate::server::QwenImage21ServerState::from_loaders_with_options(
                model,
                allow_remote_images,
                use_cuda_graph,
                serve.options,
                loaders,
            )?;
            println!(
                "[warp34 serve] QwenImage21 api_auth={} webui={} tp={} dp={} default_steps={} max_num_seqs={} (per replica)",
                if auth_enabled { "enabled" } else { "disabled" },
                if webui_enabled { "enabled" } else { "disabled" },
                state.worker.tp_size,
                state.dp_size(),
                state.worker.default_steps,
                max_num_seqs,
            );
            crate::server::run_blocking_image_server(&bind_addr, state)
                .map_err(|e| format!("server error: {e}"))?;
            return Ok(ExitCode::SUCCESS);
        }
        let requested_tp = effective_tp;
        println!(
            "[warp34 serve] loading QwenImage21 model={model} tp={} for http://{bind_addr}",
            if requested_tp == 0 {
                "auto".to_string()
            } else {
                requested_tp.to_string()
            }
        );
        let worker_model = resolved_model;
        let webui_enabled = serve.options.webui;
        let state = crate::server::QwenImage21ServerState::from_loader_with_options(
            model,
            allow_remote_images,
            use_cuda_graph,
            serve.options,
            move || {
                crate::qwen_image::QwenImage21PipelineEngine::load(
                    std::path::Path::new(&worker_model),
                    requested_tp,
                )
                .map_err(|e| e.to_string())
            },
        )?;
        println!(
            "[warp34 serve] QwenImage21 api_auth={} webui={} tp={} default_steps={} max_num_seqs={max_num_seqs}",
            if auth_enabled { "enabled" } else { "disabled" },
            if webui_enabled { "enabled" } else { "disabled" },
            state.worker.tp_size,
            state.worker.default_steps,
        );
        crate::server::run_blocking_image_server(&bind_addr, state)
            .map_err(|e| format!("server error: {e}"))?;
        return Ok(ExitCode::SUCCESS);
    }

    let effective_dp = if dp_auto { (num_gpus / tp).max(1) } else { dp };
    let needed_gpus = tp.saturating_mul(effective_dp);
    if needed_gpus > num_gpus {
        return Err(format!(
            "--tp {tp} --dp {effective_dp} requires {needed_gpus} CUDA GPUs, but only {num_gpus} visible"
        ));
    }

    let kv_mode_init = if explicit_kv_format {
        kv_format.clone()
    } else {
        format!("{kv_format} (auto)")
    };
    if effective_dp > 1 {
        println!(
            "[warp34 serve] loading model={model} tp={tp} dp={effective_dp} routing={} kv={kv_mode_init} speculative={spec_label} for http://{bind_addr}",
            serve.options.dp_routing.as_str()
        );
    } else {
        println!(
            "[warp34 serve] loading model={model} tp={tp} kv={kv_mode_init} speculative={spec_label} for http://{bind_addr}"
        );
    }
    let boot_info = std::sync::Arc::new(std::sync::OnceLock::new());
    let loaders: Vec<crate::server::DpEngineLoader> = (0..effective_dp)
        .map(|dp_rank| {
            let devices: Vec<i32> = (0..tp).map(|r| (dp_rank * tp + r) as i32).collect();
            let worker_model = resolved_model.clone();
            let boot_info_loader = std::sync::Arc::clone(&boot_info);
            let spec_label_loader = spec_label.clone();
            let checkpoint_label_loader = checkpoint_label.clone();
            let model_loader = model.clone();
            let bind_addr_loader = bind_addr.clone();
            let spec_config_loader = spec_config.clone();
            let lora_modules_loader = lora_modules.clone();
            let lora_blends_loader = lora_blends.clone();
            Box::new(
                move |_dp_rank, _dir: std::sync::Arc<crate::dp_router::DpPrefixDirectory>| {
                    let pages = ServeCliConfig::effective_kv_pages(
                        kv_pages,
                        max_model_len,
                        spec_config_loader.as_ref(),
                    );
                    let state_slot_seqs =
                        serve_state_slot_seqs(max_num_seqs, spec_config_loader.as_ref());
                    let mut engine = Qwen3_5Engine::load_for_serving_with_lora_blends_on_devices(
                        &worker_model,
                        &devices,
                        effective_dp,
                        policy,
                        !explicit_kv_format,
                        kv_pages.is_none(),
                        pages,
                        use_cuda_graph,
                        state_slot_seqs,
                        spec_config_loader.as_ref(),
                        &lora_modules_loader,
                        &lora_blends_loader,
                    )
                    .map_err(|e| e.to_string())?;
                    engine.set_adaptive_draft(adaptive_draft);
                    if dp_rank == 0
                        && let Some(r0) = engine.ranks.first()
                    {
                        let props = r0.device.props().ok();
                        let (post_free, total_vram) = r0.device.mem_info().unwrap_or((0, 0));
                        let supports_fp8 = engine
                            .ranks
                            .iter()
                            .all(|r| r.device.props().is_ok_and(|p| p.supports_fp8_kv()));
                        let fit = engine.serving_fit;
                        let selected_kv_policy = fit.map_or(policy, |f| f.kv_policy);
                        let (page_bytes, state_bytes) =
                            crate::model::Qwen3_5ModelRank::pool_geometry(
                                &engine.cfg,
                                tp,
                                selected_kv_policy,
                                supports_fp8,
                            );
                        let (fp16_page_bytes, _) = crate::model::Qwen3_5ModelRank::pool_geometry(
                            &engine.cfg,
                            tp,
                            KvFormatPolicy::Fp16,
                            false,
                        );
                        let kv_compression_ratio = if page_bytes > 0 {
                            fp16_page_bytes as f64 / page_bytes as f64
                        } else {
                            1.0
                        };
                        let auto_fit_ceiling_tokens = fit.map_or_else(
                            || engine.cfg.max_position_embeddings.unwrap_or(262_144),
                            |f| f.max_model_context_tokens,
                        );
                        let _ = boot_info_loader.set(ServeBootSummary {
                            served_model: model_loader,
                            checkpoint_label: checkpoint_label_loader,
                            gpu_name: props
                                .as_ref()
                                .map_or_else(|| "CUDA GPU".to_string(), |p| p.name.clone()),
                            gpu_sm_tag: props
                                .as_ref()
                                .map_or_else(|| "sm_80+".to_string(), |p| p.sm_tag()),
                            gpu_sm_count: props.as_ref().map_or(0, |p| p.multi_processor_count),
                            tp_size: tp,
                            dp_size: effective_dp,
                            dp_routing: serve.options.dp_routing.as_str(),
                            total_vram_bytes: total_vram,
                            post_load_free_vram_bytes: post_free,
                            kv_policy: selected_kv_policy,
                            supports_fp8_kv: supports_fp8,
                            kv_head_dim: engine.cfg.head_dim,
                            kv_has_tq4_layers: r0.kv_pool.layers.iter().any(|l| {
                                l.layout.k_format == warp34_kernels::ffi::WARP34_KV_FORMAT_TQ4
                                    || l.layout.v_format
                                        == warp34_kernels::ffi::WARP34_KV_FORMAT_TQ4
                            }),
                            kv_compression_ratio,
                            kv_policy_explicit: explicit_kv_format,
                            kv_policy_auto_adjusted: fit.is_some_and(|f| f.kv_policy_auto_adjusted),
                            kv_pages: r0.kv_pool.num_pages,
                            context_limit: max_model_len
                                .unwrap_or_else(|| r0.kv_pool.num_pages.saturating_mul(16)),
                            auto_fit_ceiling_tokens,
                            context_auto_fitted: kv_pages.is_none() && max_model_len.is_none(),
                            kv_pool_bytes_per_rank: page_bytes.saturating_mul(r0.kv_pool.num_pages),
                            state_slots: r0.state_pool.total_slots,
                            state_pool_bytes_per_rank: state_bytes
                                .saturating_mul(r0.state_pool.total_slots),
                            ckpt_vram_slots: r0
                                .checkpoint_pool
                                .as_ref()
                                .map_or(0, |c| c.vram_slots),
                            ckpt_host_slots: r0
                                .checkpoint_pool
                                .as_ref()
                                .map_or(0, |c| c.host_slots),
                            ckpt_bytes_per_slot: r0
                                .checkpoint_pool
                                .as_ref()
                                .map_or(0, |c| c.layout.bundle_bytes),
                            weight_bytes_per_rank: r0.weight_arena.used(),
                            scratch_bytes_per_rank: r0.scratch_arena.capacity(),
                            host_embed_offload: r0.host_embed_tokens.is_some(),
                            embed_saved_bytes: engine
                                .cfg
                                .vocab_size
                                .saturating_mul(engine.cfg.hidden_size)
                                .saturating_mul(2),
                            speculative_label: spec_label_loader,
                            max_num_seqs,
                            bind_addr: bind_addr_loader,
                            auth_enabled,
                            webui_enabled,
                            use_cuda_graph,
                            // Filled with the effective defaults after the server state is built.
                            default_sampling_params: Default::default(),
                            sampling_from_generation_config: engine
                                .model_dir
                                .join("generation_config.json")
                                .is_file(),
                            sampling_overridden,
                            fixed_sampling_seed,
                            chat_template_source: String::new(),
                            preserve_thinking: false,
                            default_reasoning_effort: None,
                            reasoning_effort_budget: false,
                            default_reasoning_budget: None,
                            default_reasoning_budget_message: None,
                            vision_banner: engine.cfg.vision_config.as_ref().map(|_| {
                                let vp = &engine.cfg.vision_preprocessor;
                                format!(
                                    "{} (patch={}, merge={}, pixels={}..{})",
                                    vp.source_name,
                                    vp.patch_size,
                                    vp.spatial_merge_size,
                                    vp.min_pixels,
                                    vp.max_pixels,
                                )
                            }),
                            router_banner: None,
                            lora_adapters: engine
                                .lora_registry
                                .entries()
                                .iter()
                                .map(|e| e.name.clone())
                                .collect(),
                        });
                    }
                    Ok(engine)
                },
            ) as crate::server::DpEngineLoader
        })
        .collect();
    // Cascade router: enabled when cloud spillover candidates are configured. No extra GPU model is
    // loaded — intake self-assessment runs on the served workhorse's in-process decision readout
    // and periodic difficulty re-assessment rides the warm conversation KV via the generation engine.
    let mut router_banner: Option<String> = None;
    if let Some(cloud_spec) = serve.router_cloud.as_deref() {
        let reassess_interval = serve
            .router_reassess
            .unwrap_or(crate::cascade_router::DEFAULT_REASSESS_INTERVAL);
        let router = crate::cascade_router::CascadeRouter::load(
            crate::cascade_router::CascadeRouterConfig {
                cloud_model: Some(cloud_spec.to_string()),
                local_base_effort: serve
                    .options
                    .reasoning_effort
                    .clone()
                    .unwrap_or_else(|| "high".to_string()),
                offline,
                reassess_interval,
                escalate_rules: serve.router_escalate.clone(),
            },
        )?;
        let reassess_label = if reassess_interval == 0 {
            "off".to_string()
        } else {
            reassess_interval.to_string()
        };
        router_banner = Some(format!(
            "model=\"{model}-router\", reassess={reassess_label}, cloud={}",
            router.cloud_summary(),
        ));
        serve.options.cascade_router = Some(std::sync::Arc::new(router));
    }
    let state = crate::server::OpenAiServerState::from_loaders_with_options(
        model,
        allow_remote_images,
        serve.options,
        loaders,
    )?;
    // Cascade intake self-assessment runs on the loaded model's in-process decision readout.
    state.attach_cascade_intake_assessor();
    if let Some(mut summary) = boot_info.get().cloned() {
        summary.context_limit = state.worker.max_model_len();
        summary.default_sampling_params = state.worker.default_sampling_params.clone();
        summary.chat_template_source = state.worker.chat_template.source_name().to_string();
        summary.preserve_thinking = state.worker.default_preserve_thinking;
        summary
            .default_reasoning_effort
            .clone_from(&state.default_reasoning_effort);
        summary.reasoning_effort_budget = state.reasoning_effort_budget;
        summary.default_reasoning_budget = state.default_reasoning_budget;
        summary
            .default_reasoning_budget_message
            .clone_from(&state.default_reasoning_budget_message);
        summary.router_banner = router_banner;
        print!("{}", format_serve_boot_banner(&summary));
    }
    println!(
        "[warp34 serve] api_auth={} max_num_seqs={max_num_seqs} kv_pool={} tokens context_limit={} tokens",
        if auth_enabled { "enabled" } else { "disabled" },
        state.worker.kv_token_capacity,
        state.worker.max_model_len(),
    );
    crate::server::run_blocking_server(&bind_addr, state)
        .map_err(|e| format!("server error: {e}"))?;
    Ok(ExitCode::SUCCESS)
}

#[cfg(feature = "cuda")]
pub(crate) fn run_chat(
    options: CudaCliOptions,
    policy: KvFormatPolicy,
    spec_config: Option<crate::proposer::SpeculativeConfig>,
) -> Result<ExitCode, String> {
    let CudaCliOptions {
        model,
        resolved_model,
        tp,
        prompt,
        prompt_explicit,
        system_prompt,
        interactive,
        sampling,
        image_urls,
        allow_remote_images,
        enable_thinking,
        max_tokens,
        kv_format,
        kv_pages,
        use_cuda_graph,
        lora_modules,
        active_lora,
        adaptive_draft,
        ..
    } = options;
    ensure_llm_model_dir(&model, &resolved_model, "chat")?;
    let chat_kv_pages = kv_pages.or(Some(1024));
    let mut engine = load_cli_engine_with_lora(
        &resolved_model,
        tp,
        policy,
        chat_kv_pages,
        use_cuda_graph,
        &spec_config,
        &lora_modules,
        active_lora.as_deref(),
    )
    .map_err(|e| e.to_string())?;
    engine.set_adaptive_draft(adaptive_draft);
    let enter_repl = interactive
        || (!prompt_explicit
            && image_urls.is_empty()
            && std::io::IsTerminal::is_terminal(&std::io::stdin()));
    if enter_repl {
        return run_chat_repl(
            &mut engine,
            &model,
            tp,
            &kv_format,
            system_prompt,
            enable_thinking,
            max_tokens,
            sampling,
        );
    }
    let (expanded_prompt, mm_images) = prepare_multimodal_prompt_and_images(
        &engine.cfg,
        &prompt,
        &image_urls,
        allow_remote_images,
    )?;
    let mut msgs = Vec::with_capacity(2);
    if let Some(sys) = system_prompt {
        msgs.push(crate::server::ChatMessage {
            tool_calls: Vec::new(),
            role: "system".to_string(),
            content: Some(sys),
            reasoning_content: None,
            tool_call_id: None,
        });
    }
    msgs.push(crate::server::ChatMessage {
        tool_calls: Vec::new(),
        role: "user".to_string(),
        content: Some(expanded_prompt),
        reasoning_content: None,
        tool_call_id: None,
    });
    let chat_template = crate::chatml::ChatTemplate::from_model_dir(&engine.model_dir);
    let mut template_kwargs = serde_json::Map::new();
    template_kwargs.insert(
        "enable_thinking".into(),
        serde_json::Value::Bool(enable_thinking),
    );
    let formatted = chat_template.render(&msgs, None, true, &template_kwargs)?;
    let prompt_ids = engine.encode(&formatted).map_err(|e| e.to_string())?;
    let metrics = if sampling.is_custom() {
        let params = sampling.to_sampling_params(max_tokens, &engine.cfg.eos_token_ids);
        engine
            .generate_multimodal_sampled_with_radix_cache(
                &prompt_ids,
                &mm_images,
                params,
                None,
                64,
                true,
            )
            .map_err(|e| e.to_string())?
    } else if mm_images.is_empty() {
        engine
            .generate_with_radix_cache(&prompt_ids, max_tokens, 64, true)
            .map_err(|e| e.to_string())?
    } else {
        engine
            .generate_multimodal_with_radix_cache(&prompt_ids, &mm_images, max_tokens, 64, true)
            .map_err(|e| e.to_string())?
    };
    let raw_text = engine
        .decode(&metrics.generated_token_ids)
        .map_err(|e| e.to_string())?;
    let parsed = crate::parser::OutputParser::parse_complete(
        engine.cfg.family(),
        &raw_text,
        enable_thinking,
    );
    let img_tag = if mm_images.is_empty() {
        String::new()
    } else {
        format!(" images={}", mm_images.len())
    };
    println!(
        "[warp34 chat] model={model} tp={tp} kv={kv_format}{img_tag} prompt_tokens={} cached_tokens={} gen_tokens={} ttft={:.2}ms decode={:.2}tok/s",
        metrics.prompt_len,
        metrics.cached_prefix_tokens,
        metrics.gen_len,
        metrics.ttft_ms,
        metrics.decode_tok_per_s
    );
    if let Some(ref r) = parsed.reasoning_content {
        println!("--- reasoning ---\n{r}");
    }
    if let Some(ref c) = parsed.content {
        println!("--- content ---\n{c}");
    }
    if !parsed.tool_calls.is_empty() {
        println!(
            "--- tool_calls ---\n{}",
            serde_json::to_string_pretty(&parsed.tool_calls).unwrap_or_default()
        );
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_chat_repl(
    engine: &mut Qwen3_5Engine,
    model: &str,
    tp: usize,
    kv_format: &str,
    mut system_prompt: Option<String>,
    mut enable_thinking: bool,
    max_tokens: usize,
    mut sampling: SamplingOverrides,
) -> Result<ExitCode, String> {
    use std::io::{BufRead, Write};
    let kv_tokens = engine.ranks.first().map_or(0, |r| r.kv_pool.num_pages * 16);
    eprintln!(
        "[warp34 chat] model={model} tp={tp} kv={kv_format} ({kv_tokens} tokens) thinking={}\n\
         Interactive multi-turn REPL (MambaRadixCache prefix reuse enabled).\n\
         Commands: /help  /clear  /system <text>  /think [on|off]  /temp <0..2>  /stats  /exit",
        if enable_thinking { "on" } else { "off" }
    );
    let chat_template = crate::chatml::ChatTemplate::from_model_dir(&engine.model_dir);
    let mut history: Vec<crate::server::ChatMessage> = Vec::new();
    let mut last_stats: Option<(usize, usize, usize, f64, f64)> = None;
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();

    loop {
        print!("\n> ");
        std::io::stdout().flush().ok();
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            println!();
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if let Some(cmd) = input.strip_prefix('/') {
            let (verb, rest) = cmd
                .split_once(char::is_whitespace)
                .map_or((cmd, ""), |(v, r)| (v, r.trim()));
            match verb {
                "exit" | "quit" | "q" => break,
                "help" | "?" => {
                    eprintln!(
                        "Commands:\n\
                         \x20 /clear, /reset       Clear conversation history\n\
                         \x20 /system <prompt>     Set system prompt and reset conversation\n\
                         \x20 /think [on|off]      Toggle <think> reasoning blocks\n\
                         \x20 /temp <0..2>         Set sampling temperature (0 = greedy)\n\
                         \x20 /stats               Show last turn prefill/decode/cache telemetry\n\
                         \x20 /exit, /quit         Exit interactive chat"
                    );
                    continue;
                }
                "clear" | "reset" => {
                    history.clear();
                    eprintln!("[chat] conversation history cleared.");
                    continue;
                }
                "system" => {
                    system_prompt = (!rest.is_empty()).then(|| rest.to_string());
                    history.clear();
                    eprintln!(
                        "[chat] system prompt {} and history reset.",
                        if system_prompt.is_some() {
                            "updated"
                        } else {
                            "cleared"
                        }
                    );
                    continue;
                }
                "think" | "thinking" => {
                    enable_thinking = match rest {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => !enable_thinking,
                    };
                    eprintln!(
                        "[chat] thinking mode: {}",
                        if enable_thinking { "on" } else { "off" }
                    );
                    continue;
                }
                "temp" | "temperature" => {
                    match rest.parse::<f32>() {
                        Ok(t) if (0.0..=2.0).contains(&t) => {
                            sampling.temperature = if t == 0.0 { None } else { Some(t) };
                            eprintln!("[chat] temperature = {t}");
                        }
                        _ => eprintln!("[chat] usage: /temp <0.0..2.0>"),
                    }
                    continue;
                }
                "stats" => {
                    if let Some((p_tok, c_tok, g_tok, ttft, tps)) = last_stats {
                        eprintln!(
                            "[stats] prompt={p_tok} tok (cached={c_tok} tok) gen={g_tok} tok ttft={ttft:.2} ms decode={tps:.2} tok/s"
                        );
                    } else {
                        eprintln!("[stats] no turns generated yet.");
                    }
                    continue;
                }
                _ => {
                    eprintln!("[chat] unknown command '/{verb}' (type /help for commands)");
                    continue;
                }
            }
        }

        let mut trimmed_turns = 0usize;
        let prompt_ids = loop {
            let mut msgs = Vec::with_capacity(history.len() + 2);
            if let Some(ref sys) = system_prompt {
                msgs.push(crate::server::ChatMessage {
                    tool_calls: Vec::new(),
                    role: "system".to_string(),
                    content: Some(sys.clone()),
                    reasoning_content: None,
                    tool_call_id: None,
                });
            }
            msgs.extend(history.iter().cloned());
            msgs.push(crate::server::ChatMessage {
                tool_calls: Vec::new(),
                role: "user".to_string(),
                content: Some(input.to_string()),
                reasoning_content: None,
                tool_call_id: None,
            });
            let mut template_kwargs = serde_json::Map::new();
            template_kwargs.insert(
                "enable_thinking".into(),
                serde_json::Value::Bool(enable_thinking),
            );
            let formatted = chat_template.render(&msgs, None, true, &template_kwargs)?;
            let ids = engine.encode(&formatted).map_err(|e| e.to_string())?;
            if kv_tokens > 0
                && ids.len().saturating_add(max_tokens) > kv_tokens
                && history.len() >= 2
            {
                history.drain(0..2);
                trimmed_turns += 1;
                continue;
            }
            break ids;
        };
        if trimmed_turns > 0 {
            eprintln!(
                "[chat] trimmed {trimmed_turns} older turn(s) to fit {kv_tokens}-token KV window."
            );
        }
        let gen_res = if sampling.is_custom() {
            let params = sampling.to_sampling_params(max_tokens, &engine.cfg.eos_token_ids);
            engine.generate_multimodal_sampled_with_radix_cache(
                &prompt_ids,
                &[],
                params,
                None,
                64,
                true,
            )
        } else {
            engine.generate_with_radix_cache(&prompt_ids, max_tokens, 64, true)
        };
        let metrics = match gen_res {
            Ok(m) => m,
            Err(e) => {
                eprintln!("[chat] generation error: {e} (use /clear or increase --ctx-size)");
                continue;
            }
        };
        let raw_text = engine
            .decode(&metrics.generated_token_ids)
            .map_err(|e| e.to_string())?;
        let parsed = crate::parser::OutputParser::parse_complete(
            engine.cfg.family(),
            &raw_text,
            enable_thinking,
        );
        if let Some(ref r) = parsed.reasoning_content
            && !r.trim().is_empty()
        {
            println!("\n[thinking]\n{}\n[/thinking]", r.trim());
        }
        let assistant_reply = parsed.content.clone().unwrap_or_default();
        println!("\n{}", assistant_reply.trim());
        eprintln!(
            "[{} prompt tok ({} cached) | {} gen tok | ttft {:.1} ms | {:.1} tok/s]",
            metrics.prompt_len,
            metrics.cached_prefix_tokens,
            metrics.gen_len,
            metrics.ttft_ms,
            metrics.decode_tok_per_s
        );
        last_stats = Some((
            metrics.prompt_len,
            metrics.cached_prefix_tokens,
            metrics.gen_len,
            metrics.ttft_ms,
            metrics.decode_tok_per_s,
        ));
        history.push(crate::server::ChatMessage {
            tool_calls: Vec::new(),
            role: "user".to_string(),
            content: Some(input.to_string()),
            reasoning_content: None,
            tool_call_id: None,
        });
        history.push(crate::server::ChatMessage {
            tool_calls: Vec::new(),
            role: "assistant".to_string(),
            content: Some(assistant_reply),
            reasoning_content: parsed.reasoning_content,
            tool_call_id: None,
        });
    }
    Ok(ExitCode::SUCCESS)
}

/// Minimum matching greedy prefix length required when comparing cold vs warm
/// vision benchmark runs backed by lossy 8-bit `WHT128-Q8_0` GDN checkpoints.
/// Long enough (6 consecutive tokens immediately after restore) to catch
/// corrupted state restores or off-by-one radix prefixes while tolerating
/// synonym greedy near-ties (e.g. "diagonal stripes" vs "diagonal bands").
const COMPRESSED_VISION_MIN_PREFIX_TOKENS: usize = 6;

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn preflight_bind_addr(addr: &str, port: u16) -> Result<(), String> {
    if port == 0 {
        return Ok(());
    }
    match std::net::TcpListener::bind(addr) {
        Ok(listener) => {
            drop(listener);
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => Err(format!(
            "cannot bind {addr}: {e} (is another server already running on port {port}?)"
        )),
        Err(e) => Err(format!("cannot bind {addr}: {e}")),
    }
}

fn vision_warm_parity_ok(
    cold_ids: &[i32],
    warm_ids: &[i32],
    compressed_checkpoint: bool,
) -> (bool, usize) {
    let prefix_match_tokens = cold_ids
        .iter()
        .zip(warm_ids)
        .take_while(|(a, b)| a == b)
        .count();
    let exact_parity = cold_ids == warm_ids;
    let same_len = cold_ids.len() == warm_ids.len();
    let ok = if compressed_checkpoint {
        exact_parity
            || (same_len
                && prefix_match_tokens >= cold_ids.len().min(COMPRESSED_VISION_MIN_PREFIX_TOKENS))
    } else {
        exact_parity
    };
    (ok, prefix_match_tokens)
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::proposer::{SpeculativeConfig, SpeculativeKind};

    #[test]
    fn select_bench_prompt_seed_picks_custom_realistic_or_synthetic() {
        assert_eq!(
            select_bench_prompt_seed("my prompt", true, true),
            ("custom", "my prompt")
        );
        let (kind, corpus) = select_bench_prompt_seed("ignored", false, true);
        assert_eq!(kind, "realistic");
        assert!(!corpus.is_empty());
        assert_eq!(
            select_bench_prompt_seed("ignored", false, false),
            ("synthetic", "The quick brown fox jumps over the lazy dog. ")
        );
    }

    #[test]
    fn only_oversized_sparse_mtp_batches_get_a_smaller_probe() {
        let mtp = Some(SpeculativeKind::Mtp);
        assert_eq!(mtp_probe_width(mtp, 256, 8), Some(4));
        assert_eq!(mtp_probe_width(mtp, 64, 5), Some(4));
        assert_eq!(mtp_probe_width(mtp, 256, 4), None);
        assert_eq!(mtp_probe_width(mtp, 63, 8), None);
        assert_eq!(
            mtp_probe_width(Some(SpeculativeKind::DFlash2), 256, 8),
            Some(2)
        );
        assert_eq!(
            mtp_probe_width(Some(SpeculativeKind::DFlash2), 256, 4),
            Some(2)
        );
        assert_eq!(
            mtp_probe_width(Some(SpeculativeKind::DFlash2), 256, 2),
            None
        );
        assert_eq!(mtp_probe_width(None, 256, 8), None);
    }

    #[test]
    fn zero_scheduler_rounds_require_both_turns_to_reach_the_sparse_mtp_fallback() {
        let mtp = Some(SpeculativeKind::Mtp);
        assert!(validate_bench_scheduler_rounds(mtp, 256, 8, [8, 8], 0).is_ok());
        assert!(validate_bench_scheduler_rounds(mtp, 256, 8, [8, 4], 0).is_err());
        assert!(validate_bench_scheduler_rounds(mtp, 256, 4, [4, 4], 0).is_err());
        assert!(validate_bench_scheduler_rounds(mtp, 256, 4, [4, 4], 1).is_ok());
        assert!(validate_bench_scheduler_rounds(mtp, 0, 8, [8, 8], 0).is_err());
        assert!(validate_bench_scheduler_rounds(None, 0, 8, [8, 8], 0).is_ok());
    }

    #[test]
    fn queued_sparse_mtp_requests_use_effective_scheduler_width() {
        let mtp = Some(SpeculativeKind::Mtp);
        for (slots, width, probe) in [
            (16, 8, Some(4)),
            (6, 6, Some(4)),
            (4, 4, None),
            (2, 2, None),
        ] {
            let batch = BenchSchedulerBatch::new(12, slots);
            assert_eq!(batch.requested, 12);
            assert_eq!(batch.max_active_seqs, width);
            assert_eq!(mtp_probe_width(mtp, 256, width), probe);
            assert_eq!(
                validate_bench_scheduler_rounds(mtp, 256, width, [width as u64; 2], 0).is_ok(),
                probe.is_some()
            );
        }
        assert!(
            validate_bench_scheduler_rounds(Some(SpeculativeKind::DFlash2), 256, 8, [8, 8], 0)
                .is_ok()
        );
        assert!(
            validate_bench_scheduler_rounds(Some(SpeculativeKind::DFlash2), 256, 4, [4, 4], 0)
                .is_ok()
        );
        assert!(
            validate_bench_scheduler_rounds(Some(SpeculativeKind::DFlash2), 256, 2, [2, 2], 0)
                .is_err()
        );
        assert!(
            validate_bench_scheduler_rounds(Some(SpeculativeKind::DFlash2), 256, 2, [2, 2], 1)
                .is_ok()
        );
    }

    #[test]
    fn sparse_mtp_receipts_must_reach_the_effective_width_even_with_rounds() {
        let mtp = Some(SpeculativeKind::Mtp);
        assert!(validate_bench_scheduler_rounds(mtp, 256, 6, [6, 5], 1).is_err());
        assert!(validate_bench_scheduler_rounds(mtp, 256, 4, [3, 4], 1).is_err());
    }

    #[test]
    fn serve_state_slot_seqs_enforces_dflash2_minimum() {
        assert_eq!(serve_state_slot_seqs(2, None), 2);
        let mtp = SpeculativeConfig {
            kind: SpeculativeKind::Mtp,
            draft_model: None,
            mtp_k: 4,
            dflash_block_size: None,
        };
        assert_eq!(serve_state_slot_seqs(2, Some(&mtp)), 2);
        let dflash = SpeculativeConfig {
            kind: SpeculativeKind::DFlash2,
            ..mtp
        };
        assert_eq!(serve_state_slot_seqs(2, Some(&dflash)), 6);
        assert_eq!(serve_state_slot_seqs(12, Some(&dflash)), 12);
    }

    #[test]
    fn bench_serving_loader_plan_sizes_decode_and_scheduler_stages() {
        let mtp = SpeculativeConfig {
            kind: SpeculativeKind::Mtp,
            draft_model: None,
            mtp_k: 3,
            dflash_block_size: None,
        };
        let dflash = SpeculativeConfig {
            kind: SpeculativeKind::DFlash2,
            ..mtp.clone()
        };
        // Single-stream decode: 1 seq for plain/MTP, 6-seq DFlash2 floor so the serving planner
        // reserves `dflash_min_state_slots` ahead of tiered MoE hot experts.
        assert_eq!(
            bench_serving_loader_plan("decode", 16, 8, None, None),
            (Some(crate::model::DEFAULT_TARGET_KV_PAGES), 1)
        );
        assert_eq!(
            bench_serving_loader_plan("decode", 16, 8, None, Some(&mtp)),
            (Some(256), 1)
        );
        assert_eq!(
            bench_serving_loader_plan("decode", 16, 8, None, Some(&dflash)),
            (Some(256), 6)
        );
        // Explicit `--kv-pages` always wins.
        assert_eq!(
            bench_serving_loader_plan("decode", 16, 8, Some(512), Some(&dflash)),
            (Some(512), 6)
        );
        // Scheduler / all stages preserve the >=8-seq budget and >=512 speculative page floor.
        assert_eq!(
            bench_serving_loader_plan("all", 16, 4, None, Some(&mtp)),
            (Some(512), 8)
        );
        assert_eq!(
            bench_serving_loader_plan("scheduler", 16, 12, None, Some(&dflash)),
            (Some(512), 12)
        );
    }

    #[test]
    fn prepare_multimodal_prompt_handles_empty_and_missing_images() {
        let cfg = crate::loader::ModelConfig::from_json(&serde_json::json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "hidden_size": 1024,
            "num_hidden_layers": 1,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 1024,
            "intermediate_size": 2048
        }))
        .unwrap();
        let (prompt, imgs) =
            prepare_multimodal_prompt_and_images(&cfg, "hello", &[], false).unwrap();
        assert_eq!(prompt, "hello");
        assert!(imgs.is_empty());

        let missing = vec!["/nonexistent/warp34_test_image.png".to_string()];
        assert!(prepare_multimodal_prompt_and_images(&cfg, "hello", &missing, false).is_err());
    }

    #[test]
    fn vision_warm_parity_rejects_early_divergence_and_requires_exact_fp32() {
        let cold: Vec<i32> = (100..132).collect();

        // Exact match passes in both FP32 and compressed modes.
        assert_eq!(vision_warm_parity_ok(&cold, &cold, false), (true, 32));
        assert_eq!(vision_warm_parity_ok(&cold, &cold, true), (true, 32));

        // Early divergence at step 4 (after 4 matching tokens) must fail in BOTH modes.
        let mut early_div = cold.clone();
        early_div[4] = 9999;
        assert_eq!(vision_warm_parity_ok(&cold, &early_div, false), (false, 4));
        assert_eq!(vision_warm_parity_ok(&cold, &early_div, true), (false, 4));

        // Divergence just before the 6-token threshold (step 5) must also fail.
        let mut step5_div = cold.clone();
        step5_div[5] = 9999;
        assert_eq!(vision_warm_parity_ok(&cold, &step5_div, true), (false, 5));

        // Synonym near-tie divergence (step 7/32) fails FP32 exact mode, passes compressed mode.
        let mut late_div = cold.clone();
        late_div[7] = 9999;
        assert_eq!(vision_warm_parity_ok(&cold, &late_div, false), (false, 7));
        assert_eq!(vision_warm_parity_ok(&cold, &late_div, true), (true, 7));

        // Length mismatch always fails even when the shared prefix is >= 6 tokens.
        assert_eq!(vision_warm_parity_ok(&cold, &cold[..24], true), (false, 24));
    }

    #[test]
    fn preflight_bind_addr_fails_fast_when_port_in_use() {
        // Ephemeral port 0 is skipped so OS-assigned ports always pass.
        assert!(preflight_bind_addr("127.0.0.1:0", 0).is_ok());

        let occupied = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = occupied.local_addr().unwrap().port();
        let addr = format!("127.0.0.1:{port}");

        let err = preflight_bind_addr(&addr, port).unwrap_err();
        assert!(
            err.contains("already running on port") && err.contains(&port.to_string()),
            "unexpected error: {err}"
        );

        // Once released, preflight succeeds and leaves the port free for the server.
        drop(occupied);
        assert!(preflight_bind_addr(&addr, port).is_ok());
        assert!(std::net::TcpListener::bind(&addr).is_ok());
    }
}
