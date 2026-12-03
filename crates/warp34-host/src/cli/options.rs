#[cfg(feature = "cuda")]
use super::*;

#[cfg(feature = "cuda")]
pub(crate) fn parse_kv_policy(s: &str) -> Result<KvFormatPolicy, String> {
    match s.to_ascii_lowercase().as_str() {
        "fp16" | "f16" | "half" => Ok(KvFormatPolicy::Fp16),
        "bf16" | "bfloat16" => Ok(KvFormatPolicy::Bf16),
        "fp8" | "fp8_e4m3" | "fp8-e4m3" => Ok(KvFormatPolicy::Fp8),
        "q8_0" | "q8" => Ok(KvFormatPolicy::Q8_0),
        "tq4" | "auto" => Ok(KvFormatPolicy::Tq4),
        "tq4_all" | "tq4-all" => Ok(KvFormatPolicy::Tq4All),
        other => Err(format!(
            "unknown --kv-format '{other}' (expected tq4, tq4_all, fp8, q8_0, fp16, bf16, or auto)"
        )),
    }
}

/// Parses a token count or page count, accepting plain integers (`4096`), underscore
/// separators (`32_768`), or binary `k`/`K` (`× 1024`) and `m`/`M` (`× 1_048_576`) suffixes
/// (`4k` -> `4096`, `32k` -> `32768`, `128k` -> `131072`).
/// Parses a byte-size argument like `8g`, `7.5GiB`, `7600m`, `8192MiB`, or raw bytes.
#[cfg(feature = "cuda")]
pub(crate) fn parse_byte_size(raw: &str, flag: &str) -> Result<usize, String> {
    let s = raw.trim().replace('_', "");
    if s.is_empty() {
        return Err(format!("invalid {flag} value '{raw}'"));
    }
    let lower = s.to_ascii_lowercase();
    let (num_str, mult): (&str, f64) = if let Some(n) = lower.strip_suffix("gib") {
        (n, (1024.0f64).powi(3))
    } else if let Some(n) = lower.strip_suffix("gb") {
        (n, (1024.0f64).powi(3))
    } else if let Some(n) = lower.strip_suffix('g') {
        (n, (1024.0f64).powi(3))
    } else if let Some(n) = lower.strip_suffix("mib") {
        (n, (1024.0f64).powi(2))
    } else if let Some(n) = lower.strip_suffix("mb") {
        (n, (1024.0f64).powi(2))
    } else if let Some(n) = lower.strip_suffix('m') {
        (n, (1024.0f64).powi(2))
    } else if let Some(n) = lower.strip_suffix('b') {
        (n, 1.0)
    } else {
        (lower.as_str(), 1.0)
    };
    let val: f64 = num_str
        .trim()
        .parse()
        .map_err(|_| format!("invalid {flag} value '{raw}' (expected e.g. 8g, 7600m, 12GiB)"))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("{flag} must be positive (got '{raw}')"));
    }
    let bytes = (val * mult).round();
    if !bytes.is_finite() || bytes < (256.0 * 1024.0 * 1024.0) || bytes >= (usize::MAX as f64) {
        return Err(format!("{flag} must be at least 256m (got '{raw}')"));
    }
    Ok(bytes as usize)
}

#[cfg(feature = "cuda")]
pub(crate) fn parse_token_count(raw: &str, flag: &str) -> Result<usize, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('-') {
        return Err(format!("invalid {flag}"));
    }
    let cleaned: String = trimmed.chars().filter(|&c| c != '_').collect();
    if cleaned.is_empty() {
        return Err(format!("invalid {flag}"));
    }
    let (num_str, multiplier) = match cleaned.as_bytes().last().copied() {
        Some(b'k' | b'K') => (&cleaned[..cleaned.len() - 1], 1024usize),
        Some(b'm' | b'M') => (&cleaned[..cleaned.len() - 1], 1024usize * 1024),
        _ => (cleaned.as_str(), 1usize),
    };
    if num_str.is_empty() {
        return Err(format!("invalid {flag}"));
    }
    let base = num_str
        .parse::<usize>()
        .map_err(|_| format!("invalid {flag}"))?;
    base.checked_mul(multiplier)
        .ok_or_else(|| format!("invalid {flag}"))
}

/// Resolves `--tp auto` from `CUDA_VISIBLE_DEVICES` without initializing CUDA before Hub downloads.
#[cfg(feature = "cuda")]
pub(crate) fn parse_tp_arg(raw: &str) -> Result<usize, String> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("auto") {
        let visible = env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
        let count = visible
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "-1")
            .count();
        return Ok(if count >= 4 {
            4
        } else if count >= 2 {
            2
        } else {
            1
        });
    }
    trimmed.parse::<usize>().map_err(|_| "invalid --tp".into())
}

pub fn print_usage() {
    eprintln!("{USAGE}");
}

pub(crate) const USAGE: &str = r#"Usage: warp34 <subcommand> [model] [options]

Subcommands:
  serve        [model] Start OpenAI/Anthropic/Images HTTP server & embedded dashboard (default :8000)
  chat         [model] Interactive multi-turn chat REPL or single-turn chat (--prompt)
  generate     [model] Single-prompt text/multimodal generation
  image        [model] Qwen-Image-2.1 text-to-image, single/multi-image editing, & RGBA generation
  bench        [model] Throughput & latency benchmark (--stage decode|radix|scheduler|vision|all)
  bench-image  [model] Qwen-Image-2.1 end-to-end diffusion latency & throughput benchmark
  update               Update a release-bundle installation to the latest GitHub Release (--check)
  greedy-diff  [model] Token-level parity check against oracle golden JSON (--golden <dir|json>)
  dump-diff    [model] Layer-by-layer tensor or image parity check (--compare-tp2 | --golden <path>)
  profile-diff         Nsight Systems SQLite kernel category comparison vs vLLM/SGLang
  -V, --version        Print warp34 version and exit

Model & Hub Options:
  <model>, -m, --model <id|path>      Hugging Face repo ID or local Safetensors directory
                                      (default: nchapman/Qwen3.5-4B-W4A16-HGPTQ;
                                       Qwen/Qwen-Image-2.1-Turbo for image / bench-image)
  --revision <rev>                    Hub branch, tag, or full 40-char commit SHA
  --draft-revision <rev>              Hub revision for --draft-model (requires --draft-model)
  --offline                           Use local Hugging Face cache only (also respects HF_HUB_OFFLINE=1)
  --lora-modules <name=path|path>...  Preload up to 62 hot-swappable LoRA adapters (supports @rev)
  --lora, --active-lora <name|spec>   Activate a LoRA adapter for single-sequence CLI commands

Context & KV Cache Options:
  -c, --ctx-size <auto|tokens>        Target KV pool capacity in tokens (default: auto up to 256k in serve,
                                      16k chat, 4k generate; supports k/M suffixes: 4k, 16k, 32k, 64k, 128k, 256k;
                                      aliases: --context-length, --kv-tokens)
  --kv-format <policy>                auto (default: tq4 3.07x, auto-fits tq4_all in serve when needed for full context),
                                      tq4, tq4_all (3.88x), fp8, q8_0, fp16, bf16
                                      (aliases: --kv-cache-dtype, --cache-type-k)
  --kv-pages <n>                      Target KV pool in 16-token pages (low-level alternative to --ctx-size)
  --max-vram <size>                   Cap per-GPU VRAM budget (e.g. 8g, 7600m, 12GiB; alias: --vram-limit)

Parallelism & Speculative Decoding:
  --tp, --tp-size <1|2|4|auto>        Tensor parallelism degree (default: 1; alias: --tensor-parallel-size)
  --dp, --dp-size <n|auto>            Data-parallel replicas in serve (default: 1; auto = visible_gpus / tp;
                                      supports 2x/3x/4x GPU configs, e.g. --tp 1 --dp 3 or --tp 2 --dp 2;
                                      alias: --data-parallel-size)
  --dp-routing <policy>               DP request routing: prefix (default), least-loaded, round-robin
  --speculative auto|mtp|dflash|dflash2|off
                                      Speculative decoding (default: auto in serve/chat/generate — uses native MTP
                                      when present or DFlash/DFlash2 when --draft-model is set; off in bench/oracle;
                                      alias: --speculative-algorithm)
  --draft-model <id|path>             DFlash/DFlash2 draft checkpoint (implies --speculative dflash2 when --speculative is auto)
  --mtp-k <1..3>                      Draft tokens per MTP round (default: 3; alias: --num-speculative-tokens)
  --dflash-block-size <8|16>          Override DFlash block size (default: checkpoint block_size; alias: --speculative-dflash-block-size)
  --no-cuda-graph, --enforce-eager    Disable CUDA Graph capture and run eager launches

Serving Options (warp34 serve):
  --host <addr>                       Bind address (default: 127.0.0.1, or WARP34_HOST; select an interface for remote access)
  --port <n>                          Listen port (default: 8000)
  --max-num-seqs <1..16>              Max concurrent active sequences (default: 16; alias: --max-running-requests)
  --max-model-len <tokens>            Max total prompt + output tokens per request (supports 16k, 64k, etc.;
                                      auto-expands KV pool when --ctx-size/--kv-pages is omitted)
  --served-model-name, --alias <name> Public model ID advertised on /v1/models (default: model ID)
  --api-key <val> | --api-key-env <v> Optional bearer token auth for all API operations, including aliases (not only /v1)
                                      Metrics (/metrics and /api/metrics), minimal health, and enabled webui remain unauthenticated
  --no-webui                         Disable the web UI only; metrics and API remain available
  --reasoning-effort <level>          Default reasoning_effort (off|none|minimal|low|medium|high|xhigh|max)
  --reasoning-budget <auto|off|n>     Default thinking token budget (default: auto; off/-1 = unlimited, disables effort cap)
  --reasoning-budget-message <text>   Transition text injected before </think> on budget exhaustion ("" for none)
  --no-reasoning-effort-budget        Disable automatic OpenRouter % thinking caps (minimal=10%, low=20%,
                                      medium=50%, high=80%, xhigh/max=95% of min(max_tokens, 32k))
  --router [repo|dir]                 Enable native ARC-1.0 router (default: nchapman/ARC-1.0-W4A16-HGPTQ)
  --router-policy <policy>            Routing policy: cascade (intake tier + lexical observation), local-first (default), prefer-local, sage, or swift
  --router-min-p-pass <0..1>          Local-first return bar / prefer-local min P(pass) (default: 0.40 local-first, 0.65 prefer-local)
  --router-local-bias <float>         Override logit-space local strength offset vs anchor slot (e.g. +0.4, -0.5; default: auto)
  --router-value <usd>                Override utility task value V in USD (default: 1.5 prefer-local, 4.5 sage, 0.1 swift)
  --router-cloud-models <csv|auto|none> Cloud models as provider/model, openrouter/vendor/model, https://host/v1#model, or standard=/frontier= (aliases: sonnet=/opus=) prefix (default: none = local-only; auto = detect from env keys)
  --router-pin-pii <csv|none>         PII classes pinned locally (default: credential,government_id,financial_account,payment_card)

Generation & Chat Options (warp34 chat / generate):
  -p, --prompt <text>                 Prompt text (omit in terminal with `warp34 chat` for interactive REPL)
  -f, --prompt-file <path>            Read prompt text from a UTF-8 file
  --system, --system-prompt <text>    System prompt prepended to the conversation
  -i, --interactive                   Force interactive multi-turn REPL mode in `warp34 chat`
  -n, --max-tokens <tokens>           Max generated tokens (default: 2048 chat, 512 generate, 64 greedy-diff)
  --temp, --temperature <0..2>        Sampling temperature (0 = greedy default)
  --top-p <0..1> / --top-k <n>        Nucleus (top-p) and top-k sampling filters
  --min-p <0..1> / --seed <u64>       Min-p filter threshold and deterministic RNG seed
  --repetition-penalty <float>        Repetition penalty (> 0.0; default: 1.0)
  --presence-penalty <float>          Presence penalty (-2.0..2.0; default: 0.0)
  --frequency-penalty <float>         Frequency penalty (-2.0..2.0; default: 0.0)
  --no-thinking / --thinking          Disable or enable <think> reasoning blocks (enabled by default in chat)
  --image <path|url>...               Attach image(s) for multimodal VL / Qwen-Image editing (--allow-remote-images for URLs)

Image Generation & Editing Options (warp34 image / bench-image):
  --size <WxH>                        Output resolution shorthand (e.g. 1024x1024, 512x512)
  --width <px> / --height <px>        Explicit output width and height in pixels (64..2048, multiple of 32)
  --resolution <px>                   Target side length when aspect ratio is derived (default: 1024)
  --steps, --num-inference-steps <n>  Flow-matching Euler steps (default: 8 Turbo, 40 standard)
  --cfg-scale, --guidance-scale <f>   Classifier-free guidance scale (default: 1.0 Turbo, 4.0 standard)
  --negative-prompt <text>            Negative prompt when --cfg-scale > 1.0
  --rgba, --transparent               Preserve 4-channel RGBA alpha in output PNG
  -o, --out, --output <path>          Output PNG path (default: qwen_image_out.png) or JSON report path

Benchmark Options (warp34 bench):
  --stage <decode|radix|scheduler|vision|all>  Benchmark stage (default: decode)
  --prompt-len <tokens>               Prompt length in tokens (default: 128; supports k/M suffixes)
  --gen-len <tokens>                  Generated output length in tokens (default: 128; supports k/M suffixes)
  --realistic-prompt, --realistic     Use realistic coding/systems prompt instead of synthetic repetition
  --batch-size <1..1024>              Concurrent batch size for scheduler stage (default: 8)
  --out <path>                        Write benchmark JSON summary to file

Examples:
  warp34 serve nchapman/Qwen3.8-27B-W4A16-HGPTQ
  warp34 serve nchapman/Qwen3.8-27B-W4A16-HGPTQ --draft-model nchapman/Qwen3.8-27B-DFlash2-W4A16-HGPTQ
  warp34 serve nchapman/Qwen3.8-Flash-Next-W2.6A16-HGPTQ-RCO --tp 2
  warp34 serve Qwen/Qwen-Image-2.1-Turbo --tp 2
  warp34 image Qwen/Qwen-Image-2.1-Turbo -p "A macro photo of a mechanical watch" --size 1024x1024 -o watch.png
  warp34 chat nchapman/Qwen3.8-27B-W4A16-HGPTQ
  warp34 generate nchapman/Qwen3.5-9B-W4A16-HGPTQ -p "Write a lock-free ring buffer in Rust" -n 512 --temp 0.6"#;

#[cfg(feature = "cuda")]
#[derive(Clone, Debug, Default)]
pub(crate) struct CliSamplingOptions {
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    pub(crate) top_k: Option<i32>,
    pub(crate) min_p: Option<f32>,
    pub(crate) seed: Option<u64>,
    pub(crate) repetition_penalty: Option<f32>,
    pub(crate) presence_penalty: Option<f32>,
    pub(crate) frequency_penalty: Option<f32>,
}

#[cfg(feature = "cuda")]
impl CliSamplingOptions {
    pub(crate) fn is_custom(&self) -> bool {
        self.temperature.is_some()
            || self.top_p.is_some()
            || self.top_k.is_some()
            || self.min_p.is_some()
            || self.seed.is_some()
            || self.repetition_penalty.is_some()
            || self.presence_penalty.is_some()
            || self.frequency_penalty.is_some()
    }

    pub(crate) fn to_sampling_params(
        &self,
        max_tokens: usize,
        eos_token_ids: &[i32],
    ) -> crate::parser::SamplingParams {
        let mut params = crate::parser::SamplingParams {
            max_tokens,
            stop_token_ids: eos_token_ids.to_vec(),
            eos_token_ids: eos_token_ids.to_vec(),
            ..Default::default()
        };
        if let Some(t) = self.temperature {
            params.temperature = t;
        }
        if let Some(p) = self.top_p {
            params.top_p = p;
        }
        if let Some(k) = self.top_k {
            params.top_k = k;
        }
        if let Some(mp) = self.min_p {
            params.min_p = mp;
        }
        if let Some(s) = self.seed {
            params.seed = s;
        }
        if let Some(rp) = self.repetition_penalty {
            params.repetition_penalty = rp;
        }
        if let Some(pp) = self.presence_penalty {
            params.presence_penalty = pp;
        }
        if let Some(fp) = self.frequency_penalty {
            params.frequency_penalty = fp;
        }
        params
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        let params = self.to_sampling_params(1, &[]);
        params.validate()
    }
}

#[cfg(feature = "cuda")]
#[derive(Default)]
pub(crate) struct ServeCliConfig {
    pub(crate) options: crate::server::ServeOptions,
    pub(crate) model_name: Option<String>,
    pub(crate) api_key: Option<String>,
    pub(crate) api_key_env: Option<String>,
    pub(crate) router_model: Option<String>,
    pub(crate) router_policy: Option<String>,
    pub(crate) router_min_p_pass: Option<f64>,
    pub(crate) router_local_bias: Option<f64>,
    pub(crate) router_value_usd: Option<f64>,
    pub(crate) router_cloud_models: Vec<String>,
    pub(crate) router_pin_pii: Option<String>,
    pub(crate) used: bool,
    pub(crate) rejected: Option<String>,
}

#[cfg(feature = "cuda")]
impl ServeCliConfig {
    /// Derives the explicit KV page request for `warp34 serve`:
    /// - When `--ctx-size` or `--kv-pages` was explicitly set, honors `kv_pages`.
    /// - When `--max-model-len` was explicitly set, sizes the KV pool to at least
    ///   `max_model_len.div_ceil(16)` pages.
    /// - Otherwise returns `None` so [`Qwen3_5Engine::load_for_serving_with_auto_fit`]
    ///   automatically fits the maximum context window up to the model's `max_position_embeddings`.
    pub(crate) fn effective_kv_pages(
        kv_pages: Option<usize>,
        max_model_len: Option<usize>,
        _spec_config: Option<&crate::proposer::SpeculativeConfig>,
    ) -> Option<usize> {
        if let Some(explicit) = kv_pages {
            return Some(explicit);
        }
        max_model_len.map(|tokens| {
            tokens
                .div_ceil(16)
                .max(crate::model::DEFAULT_TARGET_KV_PAGES)
        })
    }

    pub(super) fn parse(&mut self, args: &[String], i: &mut usize) -> Result<bool, String> {
        let flag = args[*i].as_str();
        if flag == "--no-webui" {
            self.used = true;
            self.options.webui = false;
            return Ok(true);
        }
        if flag == "--no-reasoning-effort-budget" {
            self.used = true;
            self.options.reasoning_effort_budget = false;
            return Ok(true);
        }
        if flag == "--reasoning-effort-budget" {
            self.used = true;
            self.options.reasoning_effort_budget = true;
            return Ok(true);
        }
        if flag == "--reasoning-budget" {
            self.used = true;
            *i += 1;
            let value = args
                .get(*i)
                .ok_or_else(|| "missing --reasoning-budget value".to_string())?;
            let trimmed = value.trim();
            if trimmed.eq_ignore_ascii_case("auto") {
                self.options.reasoning_budget = None;
                self.options.reasoning_effort_budget = true;
            } else if trimmed.eq_ignore_ascii_case("off")
                || trimmed.eq_ignore_ascii_case("none")
                || trimmed.eq_ignore_ascii_case("unlimited")
            {
                self.options.reasoning_budget = None;
                self.options.reasoning_effort_budget = false;
            } else if let Ok(parsed) = trimmed.parse::<i64>() {
                if parsed < -1 {
                    return Err("--reasoning-budget must be >= -1 (-1/off for unlimited)".into());
                }
                if parsed == -1 {
                    self.options.reasoning_budget = None;
                    self.options.reasoning_effort_budget = false;
                } else {
                    self.options.reasoning_budget =
                        Some(usize::try_from(parsed).map_err(|_| "invalid --reasoning-budget")?);
                }
            } else {
                self.options.reasoning_budget =
                    Some(parse_token_count(trimmed, "--reasoning-budget")?);
            }
            return Ok(true);
        }
        if flag == "--reasoning-budget-message" {
            self.used = true;
            *i += 1;
            let value = args
                .get(*i)
                .cloned()
                .ok_or_else(|| "missing --reasoning-budget-message value".to_string())?;
            self.options.reasoning_budget_message = Some(value);
            return Ok(true);
        }
        if flag == "--router" {
            self.used = true;
            if let Some(next) = args.get(*i + 1)
                && !next.starts_with('-')
            {
                *i += 1;
                self.router_model = Some(next.clone());
            } else {
                self.router_model = Some(crate::arc_router::DEFAULT_ARC_ROUTER_MODEL.to_string());
            }
            return Ok(true);
        }
        if flag == "--router-policy" {
            self.used = true;
            *i += 1;
            let value = args
                .get(*i)
                .cloned()
                .ok_or_else(|| "missing --router-policy value".to_string())?;
            self.router_policy = Some(value);
            return Ok(true);
        }
        if flag == "--router-min-p-pass" {
            self.used = true;
            *i += 1;
            let raw = args
                .get(*i)
                .ok_or_else(|| "missing --router-min-p-pass value".to_string())?;
            let val: f64 = raw
                .parse()
                .map_err(|_| format!("invalid --router-min-p-pass `{raw}`"))?;
            self.router_min_p_pass = Some(val);
            return Ok(true);
        }
        if flag == "--router-local-bias" {
            self.used = true;
            *i += 1;
            let raw = args
                .get(*i)
                .ok_or_else(|| "missing --router-local-bias value".to_string())?;
            let val: f64 = raw
                .parse()
                .map_err(|_| format!("invalid --router-local-bias `{raw}`"))?;
            if !val.is_finite() || !(-4.0..=4.0).contains(&val) {
                return Err(format!(
                    "--router-local-bias `{raw}` must be a finite number in -4.0..=4.0"
                ));
            }
            self.router_local_bias = Some(val);
            return Ok(true);
        }
        if flag == "--router-value" {
            self.used = true;
            *i += 1;
            let raw = args
                .get(*i)
                .ok_or_else(|| "missing --router-value value".to_string())?;
            let val: f64 = raw
                .parse()
                .map_err(|_| format!("invalid --router-value `{raw}`"))?;
            self.router_value_usd = Some(val);
            return Ok(true);
        }
        if flag == "--router-cloud-models" {
            self.used = true;
            *i += 1;
            let raw = args
                .get(*i)
                .ok_or_else(|| "missing --router-cloud-models value".to_string())?;
            self.router_cloud_models = raw
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            return Ok(true);
        }
        if flag == "--router-pin-pii" {
            self.used = true;
            *i += 1;
            let value = args
                .get(*i)
                .cloned()
                .ok_or_else(|| "missing --router-pin-pii value".to_string())?;
            self.router_pin_pii = Some(value);
            return Ok(true);
        }
        if !matches!(
            flag,
            "--api-key"
                | "--api-key-env"
                | "--served-model-name"
                | "--alias"
                | "-a"
                | "--max-num-seqs"
                | "--max-running-requests"
                | "--parallel"
                | "-np"
                | "--max-model-len"
                | "--reasoning-effort"
        ) {
            if matches!(
                flag,
                "--batch-size"
                    | "--prompt"
                    | "-p"
                    | "--prompt-file"
                    | "-f"
                    | "--system"
                    | "--system-prompt"
                    | "-sys"
                    | "--interactive"
                    | "-i"
                    | "--image"
                    | "--max-tokens"
                    | "--max-new-tokens"
                    | "-n"
                    | "--no-thinking"
                    | "--disable-thinking"
                    | "--thinking"
                    | "--enable-thinking"
                    | "--temperature"
                    | "--temp"
                    | "--top-p"
                    | "--top-k"
                    | "--min-p"
                    | "--seed"
                    | "--repetition-penalty"
                    | "--repeat-penalty"
                    | "--presence-penalty"
                    | "--frequency-penalty"
                    | "--prompt-len"
                    | "--gen-len"
                    | "--realistic-prompt"
                    | "--stage"
                    | "--golden"
                    | "--out"
                    | "--output"
                    | "-o"
                    | "--max-prompts"
                    | "--compare-tp2"
                    | "--oracle"
                    | "--preset"
                    | "--warp34"
                    | "--rounds"
                    | "--verify-lossless"
                    | "--verify-radix-warm"
                    | "--live"
                    | "--negative-prompt"
                    | "--neg-prompt"
                    | "--width"
                    | "--height"
                    | "--size"
                    | "--resolution"
                    | "--output-resolution"
                    | "--steps"
                    | "--num-inference-steps"
                    | "--cfg-scale"
                    | "--guidance-scale"
                    | "--true-cfg-scale"
                    | "--rgba"
                    | "--transparent"
            ) {
                self.rejected.get_or_insert_with(|| flag.to_string());
            }
            return Ok(false);
        }
        self.used = true;
        let value = revision_value(args, i)?;
        match flag {
            "--api-key" => self.api_key = Some(value),
            "--api-key-env" => self.api_key_env = Some(value),
            "--served-model-name" | "--alias" | "-a" => self.model_name = Some(value),
            "--max-num-seqs" | "--max-running-requests" | "--parallel" | "-np" => {
                self.options.max_num_seqs = value.parse().map_err(|_| "invalid --max-num-seqs")?;
            }
            "--max-model-len" => {
                self.options.max_model_len = Some(parse_token_count(&value, "--max-model-len")?);
            }
            "--reasoning-effort" => {
                let normalized = if value.trim().eq_ignore_ascii_case("off") {
                    "none".to_string()
                } else {
                    value
                };
                crate::server::validate_reasoning_effort(&normalized)?;
                self.options.reasoning_effort = Some(normalized);
            }
            _ => unreachable!(),
        }
        Ok(true)
    }

    pub(super) fn validate(&self, sub: &str) -> Result<(), String> {
        if sub != "serve" && self.used {
            return Err(
                "API key, webui, served model name and admission options require serve".into(),
            );
        }
        if sub == "serve"
            && let Some(flag) = &self.rejected
        {
            return Err(if flag == "--batch-size" {
                "--batch-size is not supported by serve; use --max-num-seqs".into()
            } else {
                format!("{flag} is not supported by serve")
            });
        }
        if self.api_key.is_some() && self.api_key_env.is_some() {
            return Err("--api-key and --api-key-env are mutually exclusive".into());
        }
        if let Some(name) = &self.model_name
            && (name.trim().is_empty() || name.chars().any(char::is_control))
        {
            return Err(
                "--served-model-name must be nonempty and contain no control characters".into(),
            );
        }
        self.options.validate()
    }

    fn resolve_key(
        &mut self,
        mut lookup: impl FnMut(&str) -> Result<String, env::VarError>,
    ) -> Result<(), String> {
        let value = match self.api_key.take() {
            Some(value) => Some(value),
            None => self
                .api_key_env
                .take()
                .map(|name| {
                    lookup(&name).map_err(|_| {
                        "--api-key-env must name a set Unicode environment variable".to_string()
                    })
                })
                .transpose()?,
        };
        self.options.api_key = value
            .as_deref()
            .map(crate::api_auth::ApiKey::new)
            .transpose()
            .map_err(|_| "invalid API key".to_string())?;
        Ok(())
    }
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpeculativeChoice {
    Auto,
    Off,
    Explicit(crate::proposer::SpeculativeKind),
}

#[cfg(feature = "cuda")]
pub(crate) fn checkpoint_supports_auto_mtp(dir: &std::path::Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    // Decision-only CodeReadout checkpoints (GLiDE/d3) do not decode tokens with MTP.
    if dir.join("readout.safetensors").is_file() || dir.join("decision_config.json").is_file() {
        return false;
    }
    let has_mtp = |path: &std::path::Path| -> bool {
        crate::loader::SafetensorsArchive::open(path).is_ok_and(|archive| {
            archive.resolve_name("mtp.norm.weight").is_some()
                || archive
                    .resolve_name("mtp.hyper_connection_mixer.hc_norm.weight")
                    .is_some()
        })
    };
    if has_mtp(dir) {
        return true;
    }
    let compact_dir = dir.join("runtime/mtp-int4-g32");
    compact_dir.is_dir() && has_mtp(&compact_dir)
}

#[cfg(feature = "cuda")]
pub(crate) struct CudaCliOptions {
    pub(crate) serve: ServeCliConfig,
    pub(crate) model: String,
    // Populated centrally after validation; never used as the public model name.
    pub(crate) resolved_model: String,
    pub(crate) revision: Option<String>,
    pub(crate) draft_revision: Option<String>,
    pub(crate) offline: bool,
    pub(crate) tp: usize,
    pub(crate) tp_auto: bool,
    pub(crate) tp_explicit: bool,
    pub(crate) dp: usize,
    pub(crate) dp_auto: bool,
    pub(crate) prompt: String,
    pub(crate) prompt_explicit: bool,
    pub(crate) prompt_file: Option<String>,
    pub(crate) system_prompt: Option<String>,
    pub(crate) interactive: bool,
    pub(crate) sampling: CliSamplingOptions,
    pub(crate) max_tokens: usize,
    pub(crate) prompt_len: usize,
    pub(crate) gen_len: usize,
    pub(crate) realistic_prompt: bool,
    pub(crate) kv_format: String,
    pub(crate) explicit_kv_format: bool,
    pub(crate) golden_path: Option<String>,
    pub(crate) out_json: Option<String>,
    pub(crate) max_prompts: usize,
    pub(crate) use_cuda_graph: bool,
    pub(crate) compare_tp2: bool,
    pub(crate) oracle_path: Option<String>,
    pub(crate) preset_key: Option<String>,
    pub(crate) warp34_prof_path: Option<String>,
    pub(crate) prof_rounds: usize,
    pub(crate) host: String,
    pub(crate) explicit_host: bool,
    pub(crate) port: u16,
    pub(crate) enable_thinking: bool,
    pub(crate) speculative_choice: SpeculativeChoice,
    pub(crate) speculative_kind: Option<crate::proposer::SpeculativeKind>,
    pub(crate) draft_model: Option<String>,
    pub(crate) mtp_k: usize,
    pub(crate) dflash_block_size: Option<usize>,
    pub(crate) adaptive_draft: bool,
    pub(crate) kv_pages: Option<usize>,
    pub(crate) ctx_tokens: Option<usize>,
    pub(crate) explicit_kv_pages: bool,
    pub(crate) max_vram_bytes: Option<usize>,
    pub(crate) bench_stage: String,
    pub(crate) batch_size: usize,
    pub(crate) verify_lossless: bool,
    pub(crate) verify_radix_warm: bool,
    pub(crate) live_profile: bool,
    pub(crate) image_urls: Vec<String>,
    pub(crate) allow_remote_images: bool,
    pub(crate) lora_modules: Vec<crate::lora::LoraModuleSpec>,
    pub(crate) active_lora: Option<String>,
    pub(crate) negative_prompt: Option<String>,
    pub(crate) image_width: Option<u32>,
    pub(crate) image_height: Option<u32>,
    pub(crate) output_resolution: u32,
    pub(crate) image_steps: Option<usize>,
    pub(crate) cfg_scale: Option<f32>,
    pub(crate) seed: u64,
    pub(crate) rgba_output: bool,
}

#[cfg(feature = "cuda")]
pub(crate) fn revision_value(args: &[String], index: &mut usize) -> Result<String, String> {
    let flag = &args[*index];
    *index += 1;
    args.get(*index)
        .filter(|value| !value.trim().is_empty() && !value.starts_with('-'))
        .cloned()
        .ok_or_else(|| format!("missing {flag} value"))
}

// None means help was requested; stop parsing immediately, before validation.
#[cfg(feature = "cuda")]
pub(crate) fn parse_cuda_options(args: &[String]) -> Result<Option<CudaCliOptions>, String> {
    let sub = args.first().map_or("", String::as_str);
    let is_image_sub = matches!(sub, "image" | "bench-image");
    let mut serve = ServeCliConfig::default();
    let mut model = if is_image_sub {
        "Qwen/Qwen-Image-2.1-Turbo".to_string()
    } else {
        "nchapman/Qwen3.5-4B-W4A16-HGPTQ".to_string()
    };
    let mut explicit_model_flag = false;
    let mut positional_model: Option<String> = None;
    let mut revision = None;
    let mut draft_revision = None;
    let mut offline = false;
    let mut tp = if is_image_sub { 2usize } else { 1usize };
    let mut tp_auto = is_image_sub;
    let mut tp_explicit = false;
    let mut dp = 1usize;
    let mut dp_auto = false;
    let mut prompt = if is_image_sub {
        "A cinematic macro photograph of a translucent mechanical watch movement on dark slate, studio lighting".to_string()
    } else {
        "Explain the difference between a mutex and a semaphore in two sentences.".to_string()
    };
    let mut prompt_explicit = false;
    let mut prompt_file: Option<String> = None;
    let mut system_prompt: Option<String> = None;
    let mut interactive = false;
    let mut sampling = CliSamplingOptions::default();
    let mut max_tokens = match sub {
        "chat" => 2048usize,
        "generate" => 512usize,
        _ => 64usize,
    };
    let mut prompt_len = 128usize;
    let mut gen_len = 128usize;
    let mut realistic_prompt = false;
    let mut kv_format = "tq4".to_string();
    let mut explicit_kv_format = false;
    let mut golden_path: Option<String> = None;
    let mut out_json: Option<String> = None;
    let mut max_prompts = 12usize;
    let mut use_cuda_graph = true;
    let mut compare_tp2 = false;
    let mut oracle_path: Option<String> = None;
    let mut preset_key: Option<String> = None;
    let mut warp34_prof_path: Option<String> = None;
    let mut prof_rounds = if sub == "bench-image" {
        3usize
    } else {
        128usize
    };
    let mut host = "127.0.0.1".to_string();
    let mut explicit_host = false;
    let mut port = 8000u16;
    let mut enable_thinking = true;
    let mut speculative_choice = match sub {
        "serve" | "chat" | "generate" => SpeculativeChoice::Auto,
        _ => SpeculativeChoice::Off,
    };
    let mut speculative_kind = None;
    let mut draft_model = None;
    let mut mtp_k = 3usize;
    let mut dflash_block_size: Option<usize> = None;
    let mut adaptive_draft = true;
    let mut kv_pages = None;
    let mut ctx_tokens = None;
    let mut explicit_kv_pages = false;
    let mut max_vram_bytes = None;
    let mut bench_stage = "decode".to_string();
    let mut batch_size = 8usize;
    let mut verify_lossless = false;
    let mut verify_radix_warm = false;
    let mut live_profile = false;
    let mut image_urls: Vec<String> = Vec::new();
    let mut allow_remote_images = false;
    let mut lora_modules: Vec<crate::lora::LoraModuleSpec> = Vec::new();
    let mut active_lora: Option<String> = None;
    let mut negative_prompt: Option<String> = None;
    let mut image_width: Option<u32> = None;
    let mut image_height: Option<u32> = None;
    let mut output_resolution: u32 = 1024;
    let mut image_steps: Option<usize> = None;
    let mut cfg_scale: Option<f32> = None;
    let mut seed: u64 = 42;
    let mut rgba_output = false;

    let mut i = 1;
    while i < args.len() {
        if serve.parse(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--revision" => revision = Some(revision_value(args, &mut i)?),
            "--draft-revision" => draft_revision = Some(revision_value(args, &mut i)?),
            "--offline" => offline = true,
            "--speculative" | "--speculative-algorithm" => {
                i += 1;
                speculative_choice = match args.get(i).map(|s| s.to_ascii_lowercase()).as_deref() {
                    Some("auto") => SpeculativeChoice::Auto,
                    Some("mtp" | "nextn") => {
                        SpeculativeChoice::Explicit(crate::proposer::SpeculativeKind::Mtp)
                    }
                    Some("dflash2" | "dflash") => {
                        SpeculativeChoice::Explicit(crate::proposer::SpeculativeKind::DFlash2)
                    }
                    Some("none" | "off" | "disabled") => SpeculativeChoice::Off,
                    _ => return Err("--speculative expects auto, mtp, dflash2, or off".into()),
                };
                speculative_kind = match speculative_choice {
                    SpeculativeChoice::Explicit(kind) => Some(kind),
                    SpeculativeChoice::Auto | SpeculativeChoice::Off => None,
                };
            }
            "--draft-model" | "--speculative-draft-model-path" | "--model-draft" | "-md" => {
                i += 1;
                draft_model = Some(args.get(i).cloned().ok_or("missing --draft-model")?);
            }
            "--mtp-k"
            | "--num-speculative-tokens"
            | "--draft-tokens"
            | "--speculative-num-draft-tokens" => {
                i += 1;
                mtp_k = args
                    .get(i)
                    .ok_or("missing --mtp-k")?
                    .parse()
                    .map_err(|_| "invalid --mtp-k")?;
            }
            "--dflash-block-size" | "--speculative-dflash-block-size" => {
                i += 1;
                let bs: usize = args
                    .get(i)
                    .ok_or("missing --dflash-block-size")?
                    .parse()
                    .map_err(|_| "invalid --dflash-block-size")?;
                if !matches!(bs, 8 | 16) {
                    return Err("--dflash-block-size must be 8 or 16".into());
                }
                dflash_block_size = Some(bs);
            }
            "--adaptive-draft" => {
                adaptive_draft = true;
            }
            "--no-adaptive-draft" => {
                adaptive_draft = false;
            }
            "--ctx-size" | "-c" | "--context-length" | "--kv-tokens" => {
                i += 1;
                let raw = args.get(i).ok_or("missing --ctx-size")?;
                if raw.trim().eq_ignore_ascii_case("auto") {
                    ctx_tokens = None;
                } else {
                    ctx_tokens = Some(parse_token_count(raw, "--ctx-size")?);
                }
            }
            "--kv-pages" | "--num-gpu-blocks-override" => {
                i += 1;
                let raw = args.get(i).ok_or("missing --kv-pages")?;
                kv_pages = Some(parse_token_count(raw, "--kv-pages")?);
                explicit_kv_pages = true;
            }
            "--max-vram" | "--vram-limit" => {
                i += 1;
                let raw = args.get(i).ok_or("missing --max-vram value")?;
                max_vram_bytes = Some(parse_byte_size(raw, "--max-vram")?);
            }
            "--model" | "-m" | "--model-path" | "--hf-repo" | "-hf" => {
                i += 1;
                model = args.get(i).cloned().ok_or("missing --model value")?;
                explicit_model_flag = true;
            }
            "--tp" | "-tp" | "--tp-size" | "--tensor-parallel-size" => {
                i += 1;
                let raw = args.get(i).ok_or("missing --tp value")?;
                tp_explicit = true;
                tp_auto = raw.trim().eq_ignore_ascii_case("auto");
                tp = parse_tp_arg(raw)?;
            }
            "--dp" | "-dp" | "--dp-size" | "--data-parallel-size" => {
                i += 1;
                let raw = args.get(i).ok_or("missing --dp value")?;
                if raw.trim().eq_ignore_ascii_case("auto") {
                    dp_auto = true;
                    dp = 1;
                } else {
                    dp_auto = false;
                    dp = raw
                        .trim()
                        .parse::<usize>()
                        .map_err(|_| "invalid --dp value")?;
                }
            }
            "--dp-routing" | "--load-balance-method" => {
                i += 1;
                let raw = args.get(i).ok_or("missing --dp-routing value")?;
                serve.options.dp_routing = crate::dp_router::DpRoutingPolicy::parse(raw)?;
            }
            "--prompt" | "-p" => {
                i += 1;
                prompt = args.get(i).cloned().ok_or("missing --prompt value")?;
                prompt_explicit = true;
            }
            "--prompt-file" | "-f" => {
                i += 1;
                prompt_file = Some(args.get(i).cloned().ok_or("missing --prompt-file value")?);
                prompt_explicit = true;
            }
            "--system" | "--system-prompt" | "-sys" => {
                i += 1;
                system_prompt = Some(args.get(i).cloned().ok_or("missing --system value")?);
            }
            "--interactive" | "-i" => {
                interactive = true;
            }
            "--max-tokens" | "-n" | "--max-new-tokens" => {
                i += 1;
                let raw = args.get(i).ok_or("missing --max-tokens")?;
                max_tokens = parse_token_count(raw, "--max-tokens")?;
            }
            "--temperature" | "--temp" => {
                i += 1;
                sampling.temperature = Some(
                    args.get(i)
                        .ok_or("missing --temperature")?
                        .parse()
                        .map_err(|_| "invalid --temperature")?,
                );
            }
            "--top-p" => {
                i += 1;
                sampling.top_p = Some(
                    args.get(i)
                        .ok_or("missing --top-p")?
                        .parse()
                        .map_err(|_| "invalid --top-p")?,
                );
            }
            "--top-k" => {
                i += 1;
                sampling.top_k = Some(
                    args.get(i)
                        .ok_or("missing --top-k")?
                        .parse()
                        .map_err(|_| "invalid --top-k")?,
                );
            }
            "--min-p" => {
                i += 1;
                sampling.min_p = Some(
                    args.get(i)
                        .ok_or("missing --min-p")?
                        .parse()
                        .map_err(|_| "invalid --min-p")?,
                );
            }
            "--seed" => {
                i += 1;
                let parsed_seed: u64 = args
                    .get(i)
                    .ok_or("missing --seed")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
                sampling.seed = Some(parsed_seed);
                seed = parsed_seed;
            }
            "--repetition-penalty" | "--repeat-penalty" => {
                i += 1;
                sampling.repetition_penalty = Some(
                    args.get(i)
                        .ok_or("missing --repetition-penalty")?
                        .parse()
                        .map_err(|_| "invalid --repetition-penalty")?,
                );
            }
            "--presence-penalty" => {
                i += 1;
                sampling.presence_penalty = Some(
                    args.get(i)
                        .ok_or("missing --presence-penalty")?
                        .parse()
                        .map_err(|_| "invalid --presence-penalty")?,
                );
            }
            "--frequency-penalty" => {
                i += 1;
                sampling.frequency_penalty = Some(
                    args.get(i)
                        .ok_or("missing --frequency-penalty")?
                        .parse()
                        .map_err(|_| "invalid --frequency-penalty")?,
                );
            }
            "--prompt-len" => {
                i += 1;
                let raw = args.get(i).ok_or("missing --prompt-len")?;
                prompt_len = parse_token_count(raw, "--prompt-len")?;
            }
            "--gen-len" => {
                i += 1;
                let raw = args.get(i).ok_or("missing --gen-len")?;
                gen_len = parse_token_count(raw, "--gen-len")?;
            }
            "--realistic-prompt" | "--realistic" => {
                realistic_prompt = true;
            }
            "--kv-format" | "--kv-cache-dtype" | "--cache-type-k" => {
                i += 1;
                kv_format = args.get(i).cloned().ok_or("missing --kv-format")?;
                explicit_kv_format = !kv_format.trim().eq_ignore_ascii_case("auto");
            }
            "--golden" => {
                i += 1;
                golden_path = Some(args.get(i).cloned().ok_or("missing --golden")?);
            }
            "--out" | "--out-json" | "--output" | "-o" => {
                i += 1;
                out_json = Some(args.get(i).cloned().ok_or("missing --out")?);
            }
            "--max-prompts" => {
                i += 1;
                max_prompts = args
                    .get(i)
                    .ok_or("missing --max-prompts")?
                    .parse()
                    .map_err(|_| "invalid --max-prompts")?;
            }
            "--no-cuda-graph" | "--enforce-eager" | "--disable-cuda-graph" => {
                use_cuda_graph = false;
            }
            "--cuda-graph" => {
                use_cuda_graph = true;
            }
            "--compare-tp2" => {
                compare_tp2 = true;
            }
            "--oracle" => {
                i += 1;
                oracle_path = Some(args.get(i).cloned().ok_or("missing --oracle")?);
            }
            "--preset" => {
                i += 1;
                preset_key = Some(args.get(i).cloned().ok_or("missing --preset")?);
            }
            "--warp34" => {
                i += 1;
                warp34_prof_path = Some(args.get(i).cloned().ok_or("missing --warp34")?);
            }
            "--rounds" => {
                i += 1;
                prof_rounds = args
                    .get(i)
                    .ok_or("missing --rounds")?
                    .parse()
                    .map_err(|_| "invalid --rounds")?;
            }
            "--host" => {
                i += 1;
                host = args.get(i).cloned().ok_or("missing --host")?;
                explicit_host = true;
            }
            "--port" | "-P" => {
                i += 1;
                port = args
                    .get(i)
                    .ok_or("missing --port")?
                    .parse()
                    .map_err(|_| "invalid --port")?;
            }
            "--no-thinking" | "--disable-thinking" => {
                enable_thinking = false;
            }
            "--thinking" | "--enable-thinking" => {
                enable_thinking = true;
            }
            "--stage" => {
                i += 1;
                bench_stage = args.get(i).cloned().ok_or("missing --stage value")?;
                if !matches!(
                    bench_stage.as_str(),
                    "decode" | "radix" | "scheduler" | "vision" | "all"
                ) {
                    return Err("--stage expects decode, radix, scheduler, vision, or all".into());
                }
            }
            "--allow-remote-images" => allow_remote_images = true,
            "--image" => {
                i += 1;
                image_urls.push(args.get(i).cloned().ok_or("missing --image value")?);
            }
            "--lora-modules" | "--lora-module" => {
                let mut count = 0usize;
                while i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    i += 1;
                    let spec =
                        crate::lora::LoraModuleSpec::parse(&args[i]).map_err(|e| e.to_string())?;
                    lora_modules.push(spec);
                    count += 1;
                }
                if count == 0 {
                    return Err("missing --lora-modules value".into());
                }
            }
            "--lora" => {
                i += 1;
                let val = args.get(i).cloned().ok_or("missing --lora value")?;
                if val.starts_with('-') || val.trim().is_empty() {
                    return Err("missing --lora value".into());
                }
                if val.contains('=') || val.contains('/') || val.contains('.') || val.contains('{')
                {
                    let spec =
                        crate::lora::LoraModuleSpec::parse(&val).map_err(|e| e.to_string())?;
                    active_lora = Some(spec.name.clone());
                    lora_modules.push(spec);
                } else {
                    active_lora = Some(val);
                }
            }
            "--active-lora" => {
                i += 1;
                let val = args.get(i).cloned().ok_or("missing --active-lora value")?;
                if val.starts_with('-') || val.trim().is_empty() {
                    return Err("missing --active-lora value".into());
                }
                active_lora = Some(val);
            }
            "--batch-size" => {
                i += 1;
                batch_size = args
                    .get(i)
                    .ok_or("missing --batch-size")?
                    .parse()
                    .map_err(|_| "invalid --batch-size")?;
                if !(1..=1024).contains(&batch_size) {
                    return Err("--batch-size must be 1..1024".into());
                }
            }
            "--verify-lossless" => {
                verify_lossless = true;
            }
            "--verify-radix-warm" => {
                verify_radix_warm = true;
            }
            "--live" => {
                live_profile = true;
            }
            "--negative-prompt" | "--neg-prompt" => {
                i += 1;
                negative_prompt = Some(
                    args.get(i)
                        .cloned()
                        .ok_or("missing --negative-prompt value")?,
                );
            }
            "--size" => {
                i += 1;
                let raw = args.get(i).ok_or("missing --size")?;
                let (w_str, h_str) = raw
                    .split_once('x')
                    .or_else(|| raw.split_once('X'))
                    .ok_or_else(|| "invalid --size (expected <width>x<height>)".to_string())?;
                let w: u32 = w_str.parse().map_err(|_| "invalid --size width")?;
                let h: u32 = h_str.parse().map_err(|_| "invalid --size height")?;
                image_width = Some(w);
                image_height = Some(h);
            }
            "--width" => {
                i += 1;
                image_width = Some(
                    args.get(i)
                        .ok_or("missing --width")?
                        .parse()
                        .map_err(|_| "invalid --width")?,
                );
            }
            "--height" => {
                i += 1;
                image_height = Some(
                    args.get(i)
                        .ok_or("missing --height")?
                        .parse()
                        .map_err(|_| "invalid --height")?,
                );
            }
            "--resolution" | "--output-resolution" => {
                i += 1;
                output_resolution = args
                    .get(i)
                    .ok_or("missing --resolution")?
                    .parse()
                    .map_err(|_| "invalid --resolution")?;
            }
            "--steps" | "--num-inference-steps" => {
                i += 1;
                image_steps = Some(
                    args.get(i)
                        .ok_or("missing --steps")?
                        .parse()
                        .map_err(|_| "invalid --steps")?,
                );
            }
            "--cfg-scale" | "--guidance-scale" | "--true-cfg-scale" => {
                i += 1;
                cfg_scale = Some(
                    args.get(i)
                        .ok_or("missing --cfg-scale")?
                        .parse()
                        .map_err(|_| "invalid --cfg-scale")?,
                );
            }
            "--rgba" | "--transparent" => {
                rgba_output = true;
            }
            "--help" | "-h" => {
                print_usage();
                return Ok(None);
            }
            other if !other.starts_with('-') && positional_model.is_none() => {
                positional_model = Some(other.to_string());
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    if let Some(pos_model) = positional_model {
        if explicit_model_flag {
            return Err("cannot specify both positional <model> and --model".into());
        }
        model = pos_model;
    }

    if let Some(tokens) = ctx_tokens
        && !explicit_kv_pages
        && tokens > 0
    {
        kv_pages = Some(tokens.div_ceil(16));
    }

    if speculative_choice == SpeculativeChoice::Auto && draft_model.is_some() {
        speculative_kind = Some(crate::proposer::SpeculativeKind::DFlash2);
    }

    Ok(Some(CudaCliOptions {
        serve,
        model,
        resolved_model: String::new(),
        revision,
        draft_revision,
        offline,
        tp,
        tp_auto,
        tp_explicit,
        dp,
        dp_auto,
        prompt,
        prompt_explicit,
        prompt_file,
        system_prompt,
        interactive,
        sampling,
        max_tokens,
        prompt_len,
        gen_len,
        realistic_prompt,
        kv_format,
        explicit_kv_format,
        golden_path,
        out_json,
        max_prompts,
        use_cuda_graph,
        compare_tp2,
        oracle_path,
        preset_key,
        warp34_prof_path,
        prof_rounds,
        host,
        explicit_host,
        port,
        enable_thinking,
        speculative_choice,
        speculative_kind,
        draft_model,
        mtp_k,
        dflash_block_size,
        adaptive_draft,
        kv_pages,
        ctx_tokens,
        explicit_kv_pages,
        max_vram_bytes,
        bench_stage,
        batch_size,
        verify_lossless,
        verify_radix_warm,
        live_profile,
        image_urls,
        allow_remote_images,
        lora_modules,
        active_lora,
        negative_prompt,
        image_width,
        image_height,
        output_resolution,
        image_steps,
        cfg_scale,
        seed,
        rgba_output,
    }))
}

#[cfg(feature = "cuda")]
pub(crate) fn validate_cuda_command(options: &CudaCliOptions, sub: &str) -> Result<(), String> {
    if !matches!(
        sub,
        "generate"
            | "bench"
            | "greedy-diff"
            | "dump-diff"
            | "profile-diff"
            | "serve"
            | "chat"
            | "image"
            | "bench-image"
    ) {
        if options.speculative_kind.is_some() {
            return Err("speculation is supported by generate, bench, greedy-diff, dump-diff, profile-diff, serve and chat".into());
        }
        return Err(format!("unknown subcommand: {sub}"));
    }
    if !matches!(options.tp, 1 | 2 | 4) {
        return Err("--tp must be 1, 2, or 4".into());
    }
    if !options.dp_auto && (options.dp == 0 || options.dp > crate::dp_router::MAX_DP_WORKERS) {
        return Err(format!(
            "--dp must be between 1 and {} (or 'auto')",
            crate::dp_router::MAX_DP_WORKERS
        ));
    }
    if (options.dp > 1 || options.dp_auto) && sub != "serve" {
        return Err("--dp > 1 (or --dp auto) is only supported by the serve subcommand".into());
    }
    if matches!(sub, "image" | "bench-image") && !options.tp_auto && !matches!(options.tp, 1 | 2) {
        return Err("--tp for image/bench-image must be 1, 2, or auto".into());
    }
    if sub == "greedy-diff" && options.golden_path.is_none() {
        return Err("--golden <dir-or-json> is required".into());
    }
    if sub == "greedy-diff"
        && !options.image_urls.is_empty()
        && (options.speculative_kind.is_some() || options.verify_lossless)
    {
        return Err(
            "greedy-diff with --image does not support --speculative or --verify-lossless".into(),
        );
    }
    if options.draft_revision.is_some() && options.draft_model.is_none() {
        return Err("--draft-revision requires --draft-model".into());
    }
    Ok(())
}

#[cfg(feature = "cuda")]
pub(crate) fn resolve_serve_host(
    host: &str,
    explicit_host: bool,
    env_host: Option<&str>,
) -> String {
    if explicit_host {
        return host.to_string();
    }
    if let Some(env_val) = env_host.map(str::trim).filter(|s| !s.is_empty()) {
        return env_val.to_string();
    }
    host.to_string()
}

#[cfg(feature = "cuda")]
pub(crate) const MAX_CLI_KV_PAGES: usize = 65_536;
#[cfg(feature = "cuda")]
pub(crate) const MAX_CLI_KV_TOKENS: usize = MAX_CLI_KV_PAGES * 16;

#[cfg(feature = "cuda")]
pub(crate) fn bench_required_stage_tokens(stage: &str, prompt_len: usize, gen_len: usize) -> usize {
    let decode_tokens = prompt_len.saturating_add(gen_len.max(1));
    let radix_prompt_len = (prompt_len.max(128) / 64)
        .saturating_mul(64)
        .saturating_add(8);
    let radix_tokens = radix_prompt_len.saturating_add(gen_len.clamp(4, 32));
    match stage {
        "decode" => decode_tokens,
        "radix" => radix_tokens,
        "all" => decode_tokens.max(radix_tokens),
        _ => 0,
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn validate_cuda_options(
    options: &CudaCliOptions,
    sub: &str,
) -> Result<KvFormatPolicy, String> {
    let CudaCliOptions {
        kv_format,
        kv_pages,
        ctx_tokens,
        explicit_kv_pages,
        mtp_k,
        draft_model,
        speculative_kind,
        verify_lossless,
        sampling,
        ..
    } = options;
    options.serve.validate(sub)?;
    let policy = parse_kv_policy(kv_format)?;
    if ctx_tokens.is_some() && *explicit_kv_pages {
        return Err(
            "--ctx-size and --kv-pages are mutually exclusive; specify context in tokens (--ctx-size) or 16-token pages (--kv-pages)".into(),
        );
    }
    if *ctx_tokens == Some(0) {
        return Err("--ctx-size must be positive".into());
    }
    if let Some(tokens) = *ctx_tokens
        && tokens > MAX_CLI_KV_TOKENS
    {
        return Err(format!(
            "--ctx-size ({tokens} tokens) exceeds maximum supported context ({MAX_CLI_KV_TOKENS} tokens / 1M)"
        ));
    }
    if *kv_pages == Some(0) {
        return Err("--kv-pages must be positive".into());
    }
    if let Some(pages) = *kv_pages
        && pages > MAX_CLI_KV_PAGES
    {
        return Err(format!(
            "--kv-pages ({pages}) exceeds maximum supported capacity ({MAX_CLI_KV_PAGES} pages / {MAX_CLI_KV_TOKENS} tokens)"
        ));
    }
    if sub == "serve"
        && let Some(max_len) = options.serve.options.max_model_len
    {
        if max_len > MAX_CLI_KV_TOKENS {
            return Err(format!(
                "--max-model-len ({max_len} tokens) exceeds maximum supported context ({MAX_CLI_KV_TOKENS} tokens / 1M)"
            ));
        }
        if let Some(pages) = *kv_pages {
            let cap_tokens = pages.saturating_mul(16);
            if max_len > cap_tokens {
                return Err(format!(
                    "--max-model-len ({max_len} tokens) exceeds allocated KV capacity ({cap_tokens} tokens from {pages} pages; need at least --ctx-size {max_len} or --kv-pages {})",
                    max_len.div_ceil(16)
                ));
            }
        }
    }
    sampling.validate()?;
    if !matches!(mtp_k, 1..=3) {
        return Err("--mtp-k must be 1..3".into());
    }
    if draft_model.is_some() && *speculative_kind != Some(crate::proposer::SpeculativeKind::DFlash2)
    {
        return Err(if options.speculative_choice == SpeculativeChoice::Off {
            "--draft-model cannot be combined with --speculative off".into()
        } else {
            "--draft-model requires --speculative dflash2; native MTP uses target weights".into()
        });
    }
    if options.dflash_block_size.is_some()
        && *speculative_kind != Some(crate::proposer::SpeculativeKind::DFlash2)
    {
        return Err("--dflash-block-size requires --speculative dflash/dflash2".into());
    }
    if *speculative_kind == Some(crate::proposer::SpeculativeKind::DFlash2) && draft_model.is_none()
    {
        return Err("--speculative dflash2 requires --draft-model".into());
    }
    if *speculative_kind == Some(crate::proposer::SpeculativeKind::DFlash2) {
        let max_dflash_tokens = crate::dflash::DFLASH2_MAX_KV_CAPACITY;
        let max_dflash_pages = max_dflash_tokens / 16;
        if let Some(pages) = *kv_pages
            && pages > max_dflash_pages
        {
            return Err(format!(
                "--speculative dflash2 supports at most {max_dflash_tokens} tokens ({max_dflash_pages} KV pages); got {} tokens ({pages} pages)",
                pages.saturating_mul(16)
            ));
        }
        if sub == "serve"
            && let Some(max_len) = options.serve.options.max_model_len
            && max_len > max_dflash_tokens
        {
            return Err(format!(
                "--max-model-len ({max_len} tokens) exceeds --speculative dflash2 maximum capacity ({max_dflash_tokens} tokens / {max_dflash_pages} pages)"
            ));
        }
        if sub == "bench" {
            let bench_tokens = bench_required_stage_tokens(
                &options.bench_stage,
                options.prompt_len,
                options.gen_len,
            );
            if bench_tokens > max_dflash_tokens {
                return Err(format!(
                    "bench stage '{}' requires {bench_tokens} tokens (--prompt-len {} + --gen-len {}), which exceeds --speculative dflash2 maximum capacity ({max_dflash_tokens} tokens / {max_dflash_pages} pages)",
                    options.bench_stage, options.prompt_len, options.gen_len
                ));
            }
        }
    }
    if sub == "bench" {
        if options.prompt_len == 0 {
            return Err("--prompt-len must be >= 1".into());
        }
        if options.gen_len == 0 {
            return Err("--gen-len must be >= 1".into());
        }
        let total_bench_tokens =
            bench_required_stage_tokens(&options.bench_stage, options.prompt_len, options.gen_len);
        if total_bench_tokens > MAX_CLI_KV_TOKENS {
            return Err(format!(
                "bench stage '{}' requires {total_bench_tokens} tokens (--prompt-len {} + --gen-len {}), which exceeds maximum supported context ({MAX_CLI_KV_TOKENS} tokens / 1M)",
                options.bench_stage, options.prompt_len, options.gen_len
            ));
        }
        if let Some(pages) = *kv_pages {
            let cap_tokens = pages.saturating_mul(16);
            if total_bench_tokens > cap_tokens {
                return Err(format!(
                    "bench stage '{}' requires {total_bench_tokens} tokens (--prompt-len {} + --gen-len {}), which exceeds allocated KV capacity ({cap_tokens} tokens from {pages} pages; need at least --ctx-size {total_bench_tokens} or --kv-pages {})",
                    options.bench_stage,
                    options.prompt_len,
                    options.gen_len,
                    total_bench_tokens.div_ceil(16)
                ));
            }
        }
    }
    if *verify_lossless && speculative_kind.is_none() {
        return Err("--verify-lossless requires --speculative".into());
    }
    if options.interactive && !options.image_urls.is_empty() {
        return Err("--interactive cannot be combined with --image".into());
    }
    if options.max_prompts == 0 {
        return Err("--max-prompts must be >= 1".into());
    }
    if let Some(w) = options.image_width
        && !(64..=2048).contains(&w)
    {
        return Err("--width must be in 64..=2048".into());
    }
    if let Some(h) = options.image_height
        && !(64..=2048).contains(&h)
    {
        return Err("--height must be in 64..=2048".into());
    }
    if !(64..=2048).contains(&options.output_resolution) {
        return Err("--resolution must be in 64..=2048".into());
    }
    if let Some(steps) = options.image_steps
        && !(1..=100).contains(&steps)
    {
        return Err("--steps must be in 1..=100".into());
    }
    if let Some(cfg) = options.cfg_scale
        && (!cfg.is_finite() || !(0.0..=30.0).contains(&cfg))
    {
        return Err("--cfg-scale must be in 0.0..=30.0".into());
    }
    if options.lora_modules.len() > crate::lora::MAX_LORA_ADAPTERS {
        return Err(format!(
            "at most {} LoRA adapters can be loaded simultaneously",
            crate::lora::MAX_LORA_ADAPTERS
        ));
    }
    for (idx, a) in options.lora_modules.iter().enumerate() {
        if options.lora_modules[..idx].iter().any(|b| b.name == a.name) {
            return Err(format!("duplicate LoRA adapter name '{}'", a.name));
        }
    }
    if let Some(ref active) = options.active_lora
        && !options.lora_modules.iter().any(|m| &m.name == active)
    {
        return Err(format!("unknown active LoRA adapter '{active}'"));
    }
    validate_cuda_command(options, sub)?;
    Ok(policy)
}

#[cfg(feature = "cuda")]
pub(crate) fn attach_cli_lora(
    engine: &mut Qwen3_5Engine,
    lora_modules: &[crate::lora::LoraModuleSpec],
    active_lora: Option<&str>,
    activate_for_single_seq: bool,
) -> crate::cuda::Result<()> {
    if lora_modules.is_empty() {
        if let Some(name) = active_lora {
            return Err(crate::model::loader_err_msg(format!(
                "unknown active LoRA adapter '{name}'"
            )));
        }
        return Ok(());
    }
    if engine.lora_registry.is_empty() {
        engine.attach_lora_adapters(lora_modules)?;
    }
    if activate_for_single_seq {
        let lid = if let Some(name) = active_lora {
            engine.lora_registry.resolve_name(name).ok_or_else(|| {
                crate::model::loader_err_msg(format!("unknown active LoRA adapter '{name}'"))
            })?
        } else {
            0
        };
        engine.set_active_lora_id(lid);
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_cli_engine_with_lora(
    model: &str,
    tp: usize,
    policy: KvFormatPolicy,
    kv_pages: Option<usize>,
    use_cuda_graph: bool,
    spec_config: &Option<crate::proposer::SpeculativeConfig>,
    lora_modules: &[crate::lora::LoraModuleSpec],
    active_lora: Option<&str>,
) -> crate::cuda::Result<Qwen3_5Engine> {
    // Leave VRAM for the resident drafter instead of filling it with target KV.
    // Speculative taps/logits are configured in enable_speculative before lazy graph capture.
    let pages = kv_pages.or_else(|| spec_config.as_ref().map(|_| 256));
    let mut engine =
        Qwen3_5Engine::load_with_lora(model, tp, policy, pages, use_cuda_graph, lora_modules)?;
    attach_cli_lora(&mut engine, lora_modules, active_lora, true)?;
    if let Some(config) = spec_config {
        engine.enable_speculative(config)?;
    }
    Ok(engine)
}

#[cfg(feature = "cuda")]
pub(crate) struct PreparedCudaCli {
    pub(crate) options: CudaCliOptions,
    pub(crate) policy: KvFormatPolicy,
    pub(crate) spec_config: Option<crate::proposer::SpeculativeConfig>,
}

#[cfg(feature = "cuda")]
pub(crate) fn engine_path(path: std::path::PathBuf) -> Result<String, String> {
    path.into_os_string()
        .into_string()
        .map_err(|path| format!("resolved model path is not valid UTF-8: {path:?}"))
}

// Keep validation and resolution together so no command can download before
// argument checks, or initialize a GPU before all model paths are available.
#[cfg(feature = "cuda")]
pub(crate) fn prepare_cuda_cli(
    args: &[String],
    resolve: impl FnMut(&str, &HubOptions, ModelRole) -> std::io::Result<std::path::PathBuf>,
) -> Result<Option<PreparedCudaCli>, String> {
    prepare_cuda_cli_with_env(args, resolve, |name| env::var(name))
}

#[cfg(feature = "cuda")]
pub(crate) fn prepare_cuda_cli_with_env(
    args: &[String],
    mut resolve: impl FnMut(&str, &HubOptions, ModelRole) -> std::io::Result<std::path::PathBuf>,
    lookup: impl FnMut(&str) -> Result<String, env::VarError>,
) -> Result<Option<PreparedCudaCli>, String> {
    let Some(sub) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(None);
    };
    if matches!(sub, "--help" | "-h" | "help") {
        print_usage();
        return Ok(None);
    }
    if matches!(sub, "--version" | "-V" | "version") {
        println!("warp34 {}", env!("CARGO_PKG_VERSION"));
        return Ok(None);
    }
    let Some(mut options) = parse_cuda_options(args)? else {
        return Ok(None);
    };
    let policy = validate_cuda_options(&options, sub)?;
    if let Some(ref pf) = options.prompt_file {
        options.prompt = fs::read_to_string(pf)
            .map_err(|e| format!("failed to read --prompt-file '{pf}': {e}"))?;
    }
    options.serve.resolve_key(lookup)?;
    // Comparison is local. Live profiling resolves in the nested bench command,
    // not here (and --warp34 takes precedence over --live).
    if sub == "profile-diff" {
        return Ok(Some(PreparedCudaCli {
            options,
            policy,
            spec_config: None,
        }));
    }
    options.resolved_model = engine_path(
        resolve(
            &options.model,
            &HubOptions {
                revision: options.revision.clone(),
                offline: options.offline,
            },
            ModelRole::Target,
        )
        .map_err(|e| e.to_string())?,
    )?;
    if options.speculative_choice == SpeculativeChoice::Auto
        && options.speculative_kind.is_none()
        && options.image_urls.is_empty()
        && checkpoint_supports_auto_mtp(std::path::Path::new(&options.resolved_model))
    {
        options.speculative_kind = Some(crate::proposer::SpeculativeKind::Mtp);
    }
    let draft_model = options
        .draft_model
        .as_ref()
        .map(|model| {
            engine_path(
                resolve(
                    model,
                    &HubOptions {
                        revision: options.draft_revision.clone(),
                        offline: options.offline,
                    },
                    ModelRole::Draft,
                )
                .map_err(|e| e.to_string())?,
            )
        })
        .transpose()?;
    let spec_config = options
        .speculative_kind
        .map(|kind| crate::proposer::SpeculativeConfig {
            kind,
            draft_model,
            mtp_k: options.mtp_k,
            dflash_block_size: options.dflash_block_size,
        });
    for spec in &mut options.lora_modules {
        let dir = resolve(
            &spec.path,
            &HubOptions {
                revision: spec.revision.clone(),
                offline: options.offline,
            },
            ModelRole::Lora,
        )
        .map_err(|e| e.to_string())?;
        spec.resolved_dir = Some(dir);
    }
    Ok(Some(PreparedCudaCli {
        options,
        policy,
        spec_config,
    }))
}
