//! OpenAI request validation and Axum HTTP/SSE serving.
use axum::http::StatusCode;
use core::fmt;

pub use crate::chatml::{ChatMessage, format_chatml_prompt, format_chatml_prompt_with_options};
#[cfg(feature = "cuda")]
mod decision_http;
#[cfg(feature = "cuda")]
mod http;
#[cfg(feature = "cuda")]
mod image_http;
#[cfg(feature = "cuda")]
mod request_log;
#[cfg(feature = "cuda")]
pub use http::*;
#[cfg(feature = "cuda")]
pub use image_http::*;

/// Deployment controls shared by the CLI, HTTP server, and engine ingress.
/// Authentication is opt-in; secrets deliberately have no Debug implementation.
#[derive(Clone)]
pub struct ServeOptions {
    pub api_key: Option<crate::api_auth::ApiKey>,
    /// Serve the unauthenticated dashboard; disabling it does not disable metrics or APIs.
    pub webui: bool,
    pub max_num_seqs: usize,
    /// Optional total prompt + output admission ceiling, not a KV allocation size.
    pub max_model_len: Option<usize>,
    /// Explicit deployment sampling defaults, overriding checkpoint values per field.
    pub sampling_overrides: crate::parser::SamplingOverrides,
    /// Optional server-default `reasoning_effort` passed to the chat template when the
    /// request omits `reasoning_effort` / `reasoning.effort` / `output_config.effort`.
    pub reasoning_effort: Option<String>,
    /// Optional server-default thinking token budget (`None` = unlimited or effort-derived, `Some(0)` = immediate close).
    pub reasoning_budget: Option<usize>,
    /// Optional transition message injected before `</think>` when the thinking budget is exhausted.
    pub reasoning_budget_message: Option<String>,
    /// Automatically derive a percentage-based thinking budget from `reasoning_effort` (OpenRouter ratios,
    /// capped at `DEFAULT_MAX_REASONING_BUDGET_TOKENS = 32_768`) when no explicit token budget is specified.
    /// Enabled by default; disable with `--no-reasoning-effort-budget`.
    pub reasoning_effort_budget: bool,
    /// Request routing policy when serving multiple data-parallel (`--dp > 1`) replicas.
    pub dp_routing: crate::dp_router::DpRoutingPolicy,
    /// Optional native cascade hybrid local/cloud router (`--router-cloud`).
    pub cascade_router: Option<std::sync::Arc<crate::cascade_router::CascadeRouter>>,
}

impl Default for ServeOptions {
    fn default() -> Self {
        Self {
            api_key: None,
            webui: true,
            max_num_seqs: crate::scheduler::SchedulerConfig::default().max_num_seqs,
            max_model_len: None,
            sampling_overrides: Default::default(),
            reasoning_effort: None,
            reasoning_budget: None,
            reasoning_budget_message: None,
            reasoning_effort_budget: true,
            dp_routing: crate::dp_router::DpRoutingPolicy::Prefix,
            cascade_router: None,
        }
    }
}

/// Hard ceiling (32K tokens) applied when deriving a thinking budget from `reasoning_effort`
/// percentages so omitted `max_tokens` on 262K contexts stays bounded and effort levels remain distinct.
pub const DEFAULT_MAX_REASONING_BUDGET_TOKENS: usize = 32_768;

/// Default transition line injected right before `</think>` when a thinking budget is exhausted.
/// Overridable via `--reasoning-budget-message` (pass `""` for bare `</think>`).
pub const DEFAULT_REASONING_BUDGET_MESSAGE: &str =
    "\nI've hit my thinking limit. I'll move forward with the solution now.\n";

/// OpenRouter-compatible `reasoning_effort` -> thinking budget fraction of `max_tokens`.
pub fn reasoning_effort_budget_ratio(effort: &str) -> Option<f64> {
    match effort {
        "max" | "xhigh" => Some(0.95),
        "high" => Some(0.80),
        "medium" => Some(0.50),
        "low" => Some(0.20),
        "minimal" => Some(0.10),
        "none" => Some(0.0),
        _ => None,
    }
}

/// Computes a percentage-based thinking token budget from `reasoning_effort` (defaulting to
/// `"medium"` = 50% when omitted) and the request's effective `max_tokens`, capping the base at
/// `DEFAULT_MAX_REASONING_BUDGET_TOKENS` (`32_768`) and clamping to `[1, max_tokens - 1]`.
pub fn compute_effort_reasoning_budget(effort: Option<&str>, max_tokens: usize) -> Option<usize> {
    let ratio = reasoning_effort_budget_ratio(effort.unwrap_or("medium"))?;
    if ratio <= 0.0 || max_tokens <= 1 {
        return None;
    }
    let base = max_tokens.min(DEFAULT_MAX_REASONING_BUDGET_TOKENS);
    let raw = ((base as f64) * ratio).floor() as usize;
    Some(raw.clamp(1, max_tokens.saturating_sub(1)))
}

/// Explicit vs default thinking-budget resolution for a chat request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedReasoningBudget {
    /// Explicit token limit from a per-request field (`thinking.budget_tokens`, `thinking_token_budget`, etc.).
    PerRequestExplicit(usize),
    /// Explicit server-default token limit from `--reasoning-budget <n>`.
    ServerDefault(usize),
    /// Request explicitly opted out of any thinking cap (`-1`).
    Unlimited,
    /// Neither request nor server specified an explicit token limit; caller may apply
    /// effort-derived percentage budget when `reasoning_effort_budget` is enabled.
    Default,
}

/// Validates a normalized `reasoning_effort` level shared across OpenAI, Anthropic, `vLLM`, and `llama.cpp`.
pub fn validate_reasoning_effort(effort: &str) -> Result<(), String> {
    match effort {
        "none" | "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max" => Ok(()),
        other => Err(format!(
            "unsupported reasoning_effort '{other}' (expected none|off|minimal|low|medium|high|xhigh|max)"
        )),
    }
}

impl ServeOptions {
    pub fn validate(&self) -> Result<(), String> {
        // The current decode graph IO and capture buckets support at most 16 requests.
        if !(1..=16).contains(&self.max_num_seqs) {
            return Err("--max-num-seqs must be 1..16".into());
        }
        if self.max_model_len == Some(0) {
            return Err("--max-model-len must be positive".into());
        }
        if let Some(effort) = self.reasoning_effort.as_deref() {
            validate_reasoning_effort(effort)?;
        }
        self.sampling_overrides.validate()
    }
}

/// Typed error seam between the engine worker thread and HTTP handlers.
///
/// Preserves failure categories from the producer so handlers return accurate
/// HTTP status codes (`400`, `429`, `503`, `500`) instead of flattening
/// client validation errors, overload, and panics into a generic `500`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkerError {
    /// Client-fixable invalid request (`400 Bad Request`).
    InvalidRequest(String),
    /// Request prompt + output exceeds the configured context window (`400 Bad Request`, `context_length_exceeded`).
    ContextLengthExceeded {
        prompt_tokens: usize,
        output_tokens: usize,
        limit: usize,
    },
    /// Transient server capacity exhaustion (`429 Too Many Requests`).
    Overload(String),
    /// Graceful worker shutdown (`503 Service Unavailable`).
    WorkerStopped(String),
    /// Fatal worker thread panic caught at the scheduler loop boundary (`500 Internal Server Error`).
    WorkerPanicked(String),
    /// Structured CUDA / kernel failure (`500 Internal Server Error`).
    Cuda(crate::cuda::CudaError),
    /// Internal execution or sampling invariant failure (`500 Internal Server Error`).
    Internal(String),
}

impl WorkerError {
    #[inline]
    pub fn invalid_request(msg: impl Into<String>) -> Self {
        Self::InvalidRequest(msg.into())
    }

    #[inline]
    pub const fn context_length_exceeded(
        prompt_tokens: usize,
        output_tokens: usize,
        limit: usize,
    ) -> Self {
        Self::ContextLengthExceeded {
            prompt_tokens,
            output_tokens,
            limit,
        }
    }

    #[inline]
    pub fn overload(msg: impl Into<String>) -> Self {
        Self::Overload(msg.into())
    }

    #[inline]
    pub fn worker_stopped(msg: impl Into<String>) -> Self {
        Self::WorkerStopped(msg.into())
    }

    #[inline]
    pub fn worker_panicked(msg: impl Into<String>) -> Self {
        Self::WorkerPanicked(msg.into())
    }

    #[inline]
    pub fn internal(msg: impl Into<String>) -> Self {
        Self::Internal(msg.into())
    }

    /// Maps `op_sampler.cu` non-zero row statuses: `1` denotes an unsatisfiable
    /// client bitmask (zero allowed tokens), `2` denotes non-finite logits, and
    /// `3` denotes a row incorrectly dispatched to the fast-greedy kernel.
    #[inline]
    pub fn sampler_status(status: i32) -> Self {
        if status == 1 {
            Self::InvalidRequest("GPU sampler status 1: grammar bitmask allows zero tokens".into())
        } else {
            Self::Internal(format!("GPU sampler status {status}"))
        }
    }

    #[inline]
    pub const fn http_status(&self) -> StatusCode {
        match self {
            Self::InvalidRequest(_) | Self::ContextLengthExceeded { .. } => StatusCode::BAD_REQUEST,
            Self::Overload(_) => StatusCode::TOO_MANY_REQUESTS,
            Self::WorkerStopped(_) => StatusCode::SERVICE_UNAVAILABLE,
            Self::WorkerPanicked(_) | Self::Cuda(_) | Self::Internal(_) => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
        }
    }

    #[inline]
    pub const fn openai_error_type(&self) -> &'static str {
        match self {
            Self::InvalidRequest(_) | Self::ContextLengthExceeded { .. } => "invalid_request_error",
            Self::Overload(_) => "rate_limit_error",
            Self::WorkerStopped(_)
            | Self::WorkerPanicked(_)
            | Self::Cuda(_)
            | Self::Internal(_) => "server_error",
        }
    }

    #[inline]
    pub const fn openai_error_code(&self) -> Option<&'static str> {
        match self {
            Self::ContextLengthExceeded { .. } => Some("context_length_exceeded"),
            _ => None,
        }
    }
}

impl fmt::Display for WorkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(m)
            | Self::Overload(m)
            | Self::WorkerStopped(m)
            | Self::Internal(m) => f.write_str(m),
            Self::ContextLengthExceeded {
                prompt_tokens,
                output_tokens,
                limit,
            } => write!(
                f,
                "This model's maximum context length is {limit} tokens (serving context limit). However, prompt ({prompt_tokens}) + output budget ({output_tokens}) exceeds {limit} tokens."
            ),
            Self::WorkerPanicked(m) => write!(f, "engine worker terminated after panic: {m}"),
            Self::Cuda(err) => fmt::Display::fmt(err, f),
        }
    }
}

impl std::error::Error for WorkerError {}

impl From<crate::cuda::CudaError> for WorkerError {
    #[inline]
    fn from(err: crate::cuda::CudaError) -> Self {
        Self::Cuda(err)
    }
}

impl From<WorkerError> for String {
    #[inline]
    fn from(err: WorkerError) -> Self {
        err.to_string()
    }
}

/// Endpoint-specific wire validation; chat retains its boolean logprobs contract.
pub fn completion_sampling_params(
    req: &serde_json::Value,
    max_tokens: usize,
) -> Result<crate::parser::SamplingParams, String> {
    completion_sampling_params_with_defaults(
        req,
        max_tokens,
        &crate::parser::SamplingParams::default(),
    )
}

/// Endpoint-specific wire validation for `/v1/completions` using model-level default
/// sampling parameters (e.g. from `generation_config.json`) when request fields are omitted.
pub fn completion_sampling_params_with_defaults(
    req: &serde_json::Value,
    max_tokens: usize,
    defaults: &crate::parser::SamplingParams,
) -> Result<crate::parser::SamplingParams, String> {
    if !req.is_object() {
        return Err("completion request must be a JSON object".into());
    }
    let mut normalized = req.clone();
    let count = match req.get("logprobs") {
        None | Some(serde_json::Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .filter(|&n| n <= warp34_kernels::ffi::WARP34_MAX_TOP_LOGPROBS as u64)
                .ok_or_else(|| {
                    format!(
                        "logprobs must be an integer in 0..={}",
                        warp34_kernels::ffi::WARP34_MAX_TOP_LOGPROBS
                    )
                })?,
        ),
    };
    // top_logprobs is a chat-only option, not an override for the integer count.
    if req.get("top_logprobs").is_some_and(|v| !v.is_null()) {
        return Err("top_logprobs is only supported for chat completions".into());
    }
    normalized["logprobs"] = serde_json::json!(count.is_some());
    normalized["top_logprobs"] = serde_json::json!(count.unwrap_or(0));
    native_sampling_params_with_defaults(&normalized, max_tokens, defaults)
}

/// Convert token records to the legacy parallel-array wire shape. Offsets are
/// Unicode character positions in generated text (the prompt is not echoed).
pub fn completion_logprobs(logs: &[serde_json::Value], offset: &mut usize) -> serde_json::Value {
    use serde_json::{Value, json};
    let mut tokens = Vec::new();
    let mut probabilities = Vec::new();
    let mut alternatives = Vec::new();
    let mut offsets = Vec::new();
    for log in logs {
        let token = log["token"].as_str().unwrap_or_default();
        // Serving records carry positions from the response's incremental decoder.
        // Single-token decoding can contain replacement characters for byte fragments.
        if let Some(position) = log["_text_offset"].as_u64() {
            offsets.push(position as usize);
            *offset = position as usize;
        } else {
            // Compatibility for callers supplying already-decoded token records.
            offsets.push(*offset);
            *offset += token.chars().count();
        }
        tokens.push(token);
        probabilities.push(log["logprob"].clone());
        let mut top = serde_json::Map::new();
        if let Some(entries) = log["top_logprobs"].as_array() {
            for entry in entries {
                if let Some(token) = entry["token"].as_str() {
                    top.insert(token.to_owned(), entry["logprob"].clone());
                }
            }
        }
        alternatives.push(Value::Object(top));
    }
    json!({"tokens":tokens,"token_logprobs":probabilities,"top_logprobs":alternatives,"text_offset":offsets})
}

/// Maximum per-request output token budget (`1,048,576` tokens = `65,536` KV pages)
/// accepted at the HTTP JSON validation boundary before per-engine `max_model_len` checks.
pub const MAX_OUTPUT_TOKENS: usize = 65_536 * 16;

/// Default output token budget (`256` tokens) for legacy `/v1/completions` when `max_tokens` is omitted.
pub const DEFAULT_COMPLETION_MAX_TOKENS: usize = 256;

pub fn native_sampling_params(
    req: &serde_json::Value,
    max_tokens: usize,
) -> Result<crate::parser::SamplingParams, String> {
    native_sampling_params_with_defaults(req, max_tokens, &crate::parser::SamplingParams::default())
}

/// Parses OpenAI chat/completion sampling parameters from `req`, falling back to `defaults`
/// (e.g. loaded from `<model_dir>/generation_config.json`) for omitted or `null` fields.
pub fn native_sampling_params_with_defaults(
    req: &serde_json::Value,
    max_tokens: usize,
    defaults: &crate::parser::SamplingParams,
) -> Result<crate::parser::SamplingParams, String> {
    use crate::parser::SamplingParams;
    if max_tokens == 0 || max_tokens > MAX_OUTPUT_TOKENS {
        return Err(format!("max_tokens must be in 1..={MAX_OUTPUT_TOKENS}"));
    }
    if req
        .get("stop_token_ids")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|ids| ids.len() > 256)
        || req
            .get("logit_bias")
            .and_then(serde_json::Value::as_object)
            .is_some_and(|bias| bias.len() > 256)
    {
        return Err("stop_token_ids and logit_bias are limited to 256 entries each".into());
    }
    let number = |name: &str, default: f32| -> Result<f32, String> {
        req.get(name)
            .filter(|v| !v.is_null())
            .map_or(Ok(default), |v| {
                v.as_f64()
                    .map(|x| x as f32)
                    .ok_or_else(|| format!("invalid {name}"))
            })
    };
    let boolean = |name: &str| -> Result<bool, String> {
        req.get(name)
            .filter(|v| !v.is_null())
            .map_or(Ok(false), |v| {
                v.as_bool().ok_or_else(|| format!("invalid {name}"))
            })
    };
    let unsigned = |name: &str, default: u64| -> Result<u64, String> {
        req.get(name)
            .filter(|v| !v.is_null())
            .map_or(Ok(default), |v| {
                v.as_u64().ok_or_else(|| format!("invalid {name}"))
            })
    };
    let stop_strings = match req.get("stop") {
        None | Some(serde_json::Value::Null) => Vec::new(),
        Some(serde_json::Value::String(s)) => vec![s.clone()],
        Some(serde_json::Value::Array(a)) if a.len() <= 4 => a
            .iter()
            .map(|s| {
                s.as_str()
                    .map(str::to_owned)
                    .ok_or("invalid stop string".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err("stop must be a string or up to four strings".into()),
    };
    if stop_strings.iter().any(|s| s.is_empty() || s.len() > 4096) {
        return Err("stop strings must contain 1..4096 bytes".into());
    }
    let stop_token_ids = match req.get("stop_token_ids") {
        None | Some(serde_json::Value::Null) => Vec::new(),
        Some(v) => v
            .as_array()
            .ok_or("invalid stop_token_ids")?
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|i| i32::try_from(i).ok())
                    .ok_or("invalid stop token".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?,
    };
    let mut logit_bias = std::collections::BTreeMap::new();
    if let Some(v) = req.get("logit_bias").filter(|v| !v.is_null()) {
        for (key, value) in v.as_object().ok_or("invalid logit_bias")? {
            logit_bias.insert(
                key.parse::<i32>().map_err(|_| "invalid logit_bias token")?,
                value.as_f64().ok_or("invalid logit_bias value")? as f32,
            );
        }
    }
    let params = SamplingParams {
        temperature: number("temperature", defaults.temperature)?,
        top_k: req
            .get("top_k")
            .filter(|v| !v.is_null())
            .map_or(Ok(defaults.top_k), |v| {
                v.as_i64()
                    .and_then(|x| i32::try_from(x).ok())
                    .ok_or("invalid top_k")
            })?,
        top_p: number("top_p", defaults.top_p)?,
        min_p: number("min_p", defaults.min_p)?,
        repetition_penalty: number("repetition_penalty", defaults.repetition_penalty)?,
        frequency_penalty: number("frequency_penalty", defaults.frequency_penalty)?,
        presence_penalty: number("presence_penalty", defaults.presence_penalty)?,
        seed: unsigned("seed", defaults.seed)?,
        max_tokens,
        min_tokens: usize::try_from(unsigned("min_tokens", 0)?)
            .map_err(|_| "invalid min_tokens")?,
        ignore_eos: boolean("ignore_eos")?,
        logprobs: boolean("logprobs")?,
        top_logprobs: usize::try_from(unsigned("top_logprobs", 0)?)
            .map_err(|_| "invalid top_logprobs")?,
        logit_bias,
        stop_strings,
        stop_token_ids,
        ..defaults.clone()
    };
    params.validate()?;
    if params.min_tokens > max_tokens {
        return Err("min_tokens exceeds max_tokens".into());
    }
    if params.top_logprobs > 0 && !params.logprobs {
        return Err("top_logprobs requires logprobs=true".into());
    }
    Ok(params)
}

/// Extracts a per-request `reasoning_effort` if explicitly supplied by the caller
/// (`reasoning_effort`, `reasoning.effort`, or `chat_template_kwargs.reasoning_effort`).
pub fn request_explicit_reasoning_effort(
    req: &serde_json::Value,
) -> Result<Option<String>, String> {
    if let Some(v) = req.get("reasoning_effort").filter(|v| !v.is_null()) {
        Ok(Some(
            v.as_str()
                .ok_or("reasoning_effort must be a string")?
                .to_owned(),
        ))
    } else if let Some(v) = req.pointer("/reasoning/effort").filter(|v| !v.is_null()) {
        Ok(Some(
            v.as_str()
                .ok_or("reasoning.effort must be a string")?
                .to_owned(),
        ))
    } else if let Some(v) = req
        .pointer("/chat_template_kwargs/reasoning_effort")
        .filter(|v| !v.is_null())
    {
        Ok(Some(
            v.as_str()
                .ok_or("chat_template_kwargs.reasoning_effort must be a string")?
                .to_owned(),
        ))
    } else {
        Ok(None)
    }
}

/// Resolves `(enable_thinking, reasoning_effort)` for chat requests from
/// `chat_template_kwargs`, top-level `reasoning_effort`, OpenRouter-style `reasoning.effort`,
/// and an optional server default (`vLLM` `ChatCompletionRequest.build_chat_params` parity).
///
/// Guarantees template/parser consistency: when `enable_thinking` is explicitly `true` while
/// effort resolved to `"none"` (e.g., server `--reasoning-effort none` + Anthropic
/// `thinking: {"type": "adaptive"}`), `reasoning_effort` is cleared to `None` so Jinja does not
/// close `<think>` while the parser expects open thinking; conversely, when `enable_thinking` is
/// `false`, any non-`"none"` effort is cleared so custom templates cannot re-enable thinking.
pub fn resolve_chat_reasoning_config(
    req: &serde_json::Value,
    default_effort: Option<&str>,
) -> Result<(bool, Option<String>), String> {
    resolve_chat_reasoning_config_for_template(req, default_effort, false)
}

/// Template-aware variant of [`resolve_chat_reasoning_config`].
///
/// When `requires_thinking` is `true` (mandatory-thinking templates such as `Ternary-Bonsai-2.5`
/// whose Jinja only supports `('xhigh', 'medium', 'low')`), `"none"` / `"minimal"` efforts clamp
/// to `(true, Some("low"))` and `"high"` / `"max"` normalize to `Some("xhigh")` instead of
/// prefilling an empty `<think>\n\n</think>\n\n` block. Explicit
/// `chat_template_kwargs.enable_thinking = false` remains available as a raw template escape hatch.
pub fn resolve_chat_reasoning_config_for_template(
    req: &serde_json::Value,
    default_effort: Option<&str>,
    requires_thinking: bool,
) -> Result<(bool, Option<String>), String> {
    let mut raw_effort =
        request_explicit_reasoning_effort(req)?.or_else(|| default_effort.map(str::to_owned));

    if let Some(ref eff) = raw_effort {
        validate_reasoning_effort(eff)?;
    }
    // Qwen4 spells disabled thinking `off`; normalize to the internal `none`
    // canonical form so the enable_thinking logic below treats it identically
    // (vLLM `Qwen4Renderer` / llama.cpp server `none || off`).
    if raw_effort.as_deref() == Some("off") {
        raw_effort = Some("none".to_string());
    }

    // `chat_template_kwargs.thinking` (Qwen4 native-encoder kwarg) takes
    // precedence over `enable_thinking`, matching vLLM's `Qwen4Parser`.
    let kw_bool = |ptr: &str, name: &str| -> Result<Option<bool>, String> {
        match req.pointer(ptr).filter(|v| !v.is_null()) {
            Some(kw) => {
                Ok(Some(kw.as_bool().ok_or_else(|| {
                    format!("invalid chat_template_kwargs.{name}")
                })?))
            }
            None => Ok(None),
        }
    };
    let explicit_kw_thinking = match kw_bool("/chat_template_kwargs/thinking", "thinking")? {
        Some(t) => Some(t),
        None => kw_bool("/chat_template_kwargs/enable_thinking", "enable_thinking")?,
    };

    if requires_thinking {
        if explicit_kw_thinking == Some(false) {
            return Ok((false, None));
        }
        let clamped = raw_effort
            .as_deref()
            .map(|e| crate::chatml::ChatTemplate::clamp_mandatory_effort(e).to_owned());
        return Ok((true, clamped));
    }

    let enable_thinking = explicit_kw_thinking.unwrap_or(raw_effort.as_deref() != Some("none"));

    if (enable_thinking && raw_effort.as_deref() == Some("none"))
        || (!enable_thinking && raw_effort.as_deref() != Some("none"))
    {
        raw_effort = None;
    }

    Ok((enable_thinking, raw_effort))
}

/// Resolves `enable_thinking` for chat requests from `chat_template_kwargs.enable_thinking`
/// and top-level `reasoning_effort` (`vLLM` `ChatCompletionRequest.build_chat_params` parity).
pub fn resolve_chat_enable_thinking(req: &serde_json::Value) -> Result<bool, String> {
    Ok(resolve_chat_reasoning_config(req, None)?.0)
}

/// Resolves an optional per-request thinking token budget and budget exhaustion message from
/// OpenAI (`thinking_token_budget`, `reasoning_budget_tokens`, `thinking_budget_tokens`,
/// `reasoning.max_tokens`) with fallback to server defaults.
///
/// Precedence is handled cleanly by returning `PerRequestExplicit` vs `ServerDefault` vs
/// `Unlimited` vs `Default`. When `message` is `None`, callers fall back to
/// [`DEFAULT_REASONING_BUDGET_MESSAGE`] (except when `budget == 0` or headroom is too tight).
pub fn resolve_chat_reasoning_budget(
    req: &serde_json::Value,
    default_budget: Option<usize>,
    default_message: Option<&str>,
) -> Result<(ResolvedReasoningBudget, Option<String>), String> {
    let budget_val = req
        .get("thinking_token_budget")
        .or_else(|| req.get("reasoning_budget_tokens"))
        .or_else(|| req.get("thinking_budget_tokens"))
        .or_else(|| req.pointer("/reasoning/max_tokens"))
        .filter(|v| !v.is_null());

    let budget = match budget_val {
        None => match default_budget {
            Some(n) => ResolvedReasoningBudget::ServerDefault(n),
            None => ResolvedReasoningBudget::Default,
        },
        Some(v) => {
            let n = v
                .as_i64()
                .ok_or("thinking_token_budget must be an integer")?;
            if n < -1 {
                return Err("thinking_token_budget must be >= -1".into());
            }
            if n == -1 {
                ResolvedReasoningBudget::Unlimited
            } else {
                ResolvedReasoningBudget::PerRequestExplicit(
                    usize::try_from(n).map_err(|_| "thinking_token_budget out of range")?,
                )
            }
        }
    };

    let msg_val = req
        .get("reasoning_budget_message")
        .or_else(|| req.get("thinking_budget_message"))
        .filter(|v| !v.is_null());
    const MAX_REASONING_BUDGET_MESSAGE_BYTES: usize = 512;
    let message = match msg_val {
        None => default_message.map(str::to_owned),
        Some(v) => {
            let s = v
                .as_str()
                .ok_or("reasoning_budget_message must be a string")?;
            if s.len() > MAX_REASONING_BUDGET_MESSAGE_BYTES {
                return Err(format!(
                    "reasoning_budget_message exceeds {MAX_REASONING_BUDGET_MESSAGE_BYTES} bytes"
                ));
            }
            Some(s.to_owned())
        }
    };

    Ok((budget, message))
}

pub fn parse_openai_messages_multimodal(
    messages: &serde_json::Value,
) -> Result<(Vec<ChatMessage>, Vec<crate::vision::PreprocessedImage>), String> {
    parse_openai_messages_with_image_policy(messages, false)
}

pub fn parse_openai_messages_with_image_policy(
    messages: &serde_json::Value,
    allow_remote_images: bool,
) -> Result<(Vec<ChatMessage>, Vec<crate::vision::PreprocessedImage>), String> {
    parse_openai_messages_with_vision_config(
        messages,
        allow_remote_images,
        &crate::vision::VisionPreprocessorConfig::default(),
        None,
    )
}

/// Phase-1 ingress outcome per image: a warm cache hit (no decode, no pool share) or a
/// miss carrying its raw payload, expected patch cost, and cache key for phase 2.
enum IngressImage {
    Hit(crate::vision::PreprocessedImage),
    Miss {
        payload: crate::vision::ImagePayload,
        exp_bytes: usize,
        key: crate::vision::ingress::PatchCacheKey,
    },
}

pub fn parse_openai_messages_with_vision_config(
    messages: &serde_json::Value,
    allow_remote_images: bool,
    vision_preprocessor: &crate::vision::VisionPreprocessorConfig,
    max_vision_tokens: Option<usize>,
) -> Result<(Vec<ChatMessage>, Vec<crate::vision::PreprocessedImage>), String> {
    let arr = messages.as_array().ok_or("'messages' must be an array")?;
    if arr.is_empty() {
        return Err("'messages' must not be empty".into());
    }
    let image_count = arr
        .iter()
        .filter_map(|m| m.get("content").and_then(serde_json::Value::as_array))
        .flatten()
        .filter(|p| p.get("type").and_then(serde_json::Value::as_str) == Some("image_url"))
        .count();
    if image_count > crate::vision::MAX_IMAGES_PER_REQUEST {
        return Err(format!(
            "at most {} images are allowed per request",
            crate::vision::MAX_IMAGES_PER_REQUEST
        ));
    }
    let deadline = std::time::Instant::now() + crate::remote_images::REMOTE_IMAGE_TIMEOUT;
    // Phase 1: fetch compressed payloads and sniff header dimensions (no decode allocation).
    // The whole request's vision-token cost is checked against the serving context and its
    // patch bytes reserved from the host pool *before* any image is decoded or preprocessed.
    let mut fetched: Vec<IngressImage> = Vec::with_capacity(image_count);
    let mut expected_tokens = 0usize;
    let mut miss_bytes = Vec::with_capacity(image_count);
    let mut fetched_bytes = 0usize;
    for item in arr {
        let Some(parts) = item.get("content").and_then(serde_json::Value::as_array) else {
            continue;
        };
        let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("");
        for part in parts {
            if part.get("type").and_then(|v| v.as_str()) != Some("image_url") {
                continue;
            }
            if role == "system" || role == "developer" {
                return Err("system message cannot contain images".into());
            }
            let url = part
                .get("image_url")
                .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|v| v.as_str())))
                .ok_or("image_url part missing 'url'")?;
            let payload = crate::vision::fetch_image_payload_with_deadline(
                url,
                allow_remote_images,
                deadline,
            )
            .map_err(|e| format!("invalid image_url: {e}"))?;
            fetched_bytes += match &payload {
                crate::vision::ImagePayload::Encoded { bytes, .. } => bytes.len(),
                crate::vision::ImagePayload::FixtureRgb { rgb, .. } => rgb.len(),
            };
            if fetched_bytes > crate::vision::MAX_FETCHED_IMAGE_BYTES {
                return Err(format!(
                    "image payloads exceed the {} MiB per-request fetch budget",
                    crate::vision::MAX_FETCHED_IMAGE_BYTES / (1024 * 1024)
                ));
            }
            let (h, w) = crate::vision::image_payload_dimensions(&payload)
                .map_err(|e| format!("invalid image_url: {e}"))?;
            crate::vision::validate_image_aspect_ratio(h, w)
                .map_err(|e| format!("invalid image_url: {e}"))?;
            expected_tokens += crate::vision::expected_vision_tokens(
                h,
                w,
                vision_preprocessor.patch_size,
                vision_preprocessor.spatial_merge_size,
                vision_preprocessor.min_pixels,
                vision_preprocessor.max_pixels,
            );
            // Reject over-context requests incrementally, before fetching more images.
            if let Some(limit) = max_vision_tokens
                && expected_tokens > limit
            {
                return Err(format!(
                    "images expand to {expected_tokens} vision tokens, exceeding the {limit}-token serving context; reduce image count, resolution, or history length"
                ));
            }
            // vLLM-style hash-before-processing: a warm hit on the raw payload skips
            // decode + preprocess entirely and needs no pool share (cache cap accounts
            // for its bytes).
            let key = crate::vision::payload_cache_key(&payload, vision_preprocessor);
            if let Some(cached) = crate::vision::ingress::patch_cache().get(key) {
                fetched.push(IngressImage::Hit(cached));
                continue;
            }
            let exp_bytes = crate::vision::expected_patch_bytes(
                h,
                w,
                vision_preprocessor.patch_size,
                vision_preprocessor.temporal_patch_size,
                vision_preprocessor.spatial_merge_size,
                vision_preprocessor.min_pixels,
                vision_preprocessor.max_pixels,
            );
            miss_bytes.push(exp_bytes);
            fetched.push(IngressImage::Miss {
                payload,
                exp_bytes,
                key,
            });
        }
    }
    // Reserve the whole fresh-preprocess cost up front (all-or-nothing); warm hits are
    // already accounted by the cache cap.
    let mut guards = crate::vision::ingress::patch_pool()
        .reserve_many(&miss_bytes, crate::vision::ingress::RESERVE_TIMEOUT)?
        .into_iter();
    // Phase 2: decode + preprocess the misses under the reservation; attach each image's
    // pool share so bytes return to the pool as the GPU worker encodes and drops patches.
    let mut images = Vec::with_capacity(fetched.len());
    for entry in fetched {
        let (payload, recorded_bytes, key) = match entry {
            IngressImage::Hit(cached) => {
                images.push(cached);
                continue;
            }
            IngressImage::Miss {
                payload,
                exp_bytes,
                key,
            } => (payload, exp_bytes, key),
        };
        let guard = guards.next().expect("one pool share per cache miss");
        let (rgb, h, w) = crate::vision::decode_image_payload(payload)
            .map_err(|e| format!("invalid image_url: {e}"))?;
        let mut prep =
            crate::vision::preprocess_rgb_image_with_config(&rgb, h, w, vision_preprocessor);
        // Guard against header-sniff vs decode geometry drift: the reservation was sized
        // from the sniffed dimensions recorded in phase 1.
        debug_assert_eq!(crate::vision::vision_patch_bytes(&prep), recorded_bytes);
        let mut warm = prep.clone();
        warm.ingress_reservation = None;
        crate::vision::ingress::patch_cache().insert(key, warm);
        prep.ingress_reservation = Some(guard);
        images.push(prep);
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut image_idx = 0usize;
    for item in arr {
        let raw_role = item
            .get("role")
            .and_then(|v| v.as_str())
            .ok_or("message missing string 'role'")?;
        let role = match raw_role {
            "system" | "developer" => "system",
            "user" | "assistant" | "tool" => raw_role,
            other => return Err(format!("unsupported message role '{other}'")),
        };
        let tool_calls = crate::chatml::parse_history_tools(item.get("tool_calls"))?;
        if role != "assistant" && !tool_calls.is_empty() {
            return Err("tool_calls are only valid on assistant messages".into());
        }
        let reasoning_content = item
            .get("reasoning_content")
            .or_else(|| item.get("reasoning"))
            .and_then(|v| v.as_str())
            .map(str::to_owned);
        let content = match item.get("content") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(s)) => Some(s.clone()),
            Some(serde_json::Value::Array(parts)) => {
                let mut text = String::new();
                for part in parts {
                    match part.get("type").and_then(|v| v.as_str()).unwrap_or("text") {
                        "text" => {
                            if let Some(s) = part.get("text").and_then(|v| v.as_str()) {
                                text.push_str(s);
                            }
                        }
                        "image_url" => {
                            if role == "system" {
                                return Err("system message cannot contain images".into());
                            }
                            let prep = &images[image_idx];
                            image_idx += 1;
                            text.push_str("<|vision_start|>");
                            for _ in
                                0..prep.num_merged_tokens(vision_preprocessor.spatial_merge_size)
                            {
                                text.push_str("<|image_pad|>");
                            }
                            text.push_str("<|vision_end|>");
                        }
                        other => {
                            return Err(format!("unsupported message content part type '{other}'"));
                        }
                    }
                }
                Some(text)
            }
            _ => return Err("message 'content' must be string, array, or null".into()),
        };
        let tool_call_id = item
            .get("tool_call_id")
            .and_then(|v| v.as_str())
            .map(str::to_owned);
        out.push(ChatMessage {
            role: role.into(),
            content,
            reasoning_content,
            tool_calls,
            tool_call_id,
        });
    }
    if !out.iter().any(|m| {
        let c = m.content.as_deref().unwrap_or("").trim();
        m.role == "user" && !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>"))
    }) {
        return Err("no user query found in messages".into());
    }
    Ok((out, images))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_completion_sampling_params_validation() {
        let valid_req = serde_json::json!({
            "temperature": 0.7,
            "max_tokens": 100,
            "logprobs": 5
        });
        let params = completion_sampling_params(&valid_req, 100).unwrap();
        assert_eq!(params.temperature, 0.7);
        assert!(params.logprobs);
        assert_eq!(params.top_logprobs, 5);

        // Invalid: non-object
        assert!(completion_sampling_params(&serde_json::json!("not an object"), 100).is_err());

        // Invalid: logprobs exceeds WARP34_MAX_TOP_LOGPROBS
        let oversized = serde_json::json!({
            "logprobs": warp34_kernels::ffi::WARP34_MAX_TOP_LOGPROBS + 1
        });
        assert!(completion_sampling_params(&oversized, 100).is_err());

        // Invalid: top_logprobs specified in legacy completion endpoint
        let chat_opt = serde_json::json!({
            "logprobs": 2,
            "top_logprobs": 2
        });
        assert!(completion_sampling_params(&chat_opt, 100).is_err());
    }

    #[test]
    fn test_completion_logprobs_wire_format() {
        let logs = vec![
            serde_json::json!({
                "token": "Hello",
                "logprob": -0.5,
                "top_logprobs": [{"token": "Hello", "logprob": -0.5}, {"token": "Hi", "logprob": -1.2}]
            }),
            serde_json::json!({
                "token": " world",
                "logprob": -0.1,
                "top_logprobs": [{"token": " world", "logprob": -0.1}]
            }),
        ];

        let mut offset = 0;
        let result = completion_logprobs(&logs, &mut offset);

        assert_eq!(result["tokens"], serde_json::json!(["Hello", " world"]));
        assert_eq!(result["token_logprobs"], serde_json::json!([-0.5, -0.1]));
        assert_eq!(result["text_offset"], serde_json::json!([0, 5]));
        assert_eq!(offset, 11); // "Hello world" has length 11
    }

    #[test]
    fn test_native_sampling_params_bounds() {
        // max_tokens = 0 or > MAX_OUTPUT_TOKENS must fail
        assert!(native_sampling_params(&serde_json::json!({}), 0).is_err());
        assert!(native_sampling_params(&serde_json::json!({}), MAX_OUTPUT_TOKENS + 1).is_err());

        // Large output budgets (> 4096) up to MAX_OUTPUT_TOKENS are allowed at the parser layer
        for valid_max in [5000, 16_384, 32_768, 65_536, MAX_OUTPUT_TOKENS] {
            let p = native_sampling_params(&serde_json::json!({}), valid_max).unwrap();
            assert_eq!(p.max_tokens, valid_max);
        }

        // Valid request
        let req = serde_json::json!({
            "temperature": 0.8,
            "top_p": 0.95,
            "seed": 42
        });
        let params = native_sampling_params(&req, 128).unwrap();
        assert_eq!(params.temperature, 0.8);
        assert_eq!(params.top_p, 0.95);
        assert_eq!(params.seed, 42);
    }

    #[test]
    fn test_resolve_chat_enable_thinking_and_developer_role() {
        assert!(resolve_chat_enable_thinking(&serde_json::json!({})).unwrap());
        assert!(
            !resolve_chat_enable_thinking(&serde_json::json!({"reasoning_effort": "none"}))
                .unwrap()
        );
        for eff in ["minimal", "low", "medium", "high", "xhigh", "max"] {
            assert!(
                resolve_chat_enable_thinking(&serde_json::json!({"reasoning_effort": eff}))
                    .unwrap(),
                "expected thinking enabled for effort={eff}"
            );
            let (thinking, resolved_eff) =
                resolve_chat_reasoning_config(&serde_json::json!({"reasoning_effort": eff}), None)
                    .unwrap();
            assert!(thinking);
            assert_eq!(resolved_eff.as_deref(), Some(eff));
        }
        assert_eq!(
            resolve_chat_reasoning_config(&serde_json::json!({}), Some("low")).unwrap(),
            (true, Some("low".to_string()))
        );
        assert_eq!(
            resolve_chat_reasoning_budget(
                &serde_json::json!({"thinking_token_budget": 2048}),
                Some(4096),
                Some("Time is up.")
            )
            .unwrap(),
            (
                ResolvedReasoningBudget::PerRequestExplicit(2048),
                Some("Time is up.".to_string())
            )
        );
        assert_eq!(
            resolve_chat_reasoning_budget(&serde_json::json!({}), Some(4096), None).unwrap(),
            (ResolvedReasoningBudget::ServerDefault(4096), None)
        );
        assert_eq!(
            resolve_chat_reasoning_budget(
                &serde_json::json!({"reasoning_budget_tokens": -1}),
                Some(4096),
                None
            )
            .unwrap(),
            (ResolvedReasoningBudget::Unlimited, None)
        );
        assert_eq!(
            resolve_chat_reasoning_budget(&serde_json::json!({}), None, None).unwrap(),
            (ResolvedReasoningBudget::Default, None)
        );
        // enable_thinking=true + effort="none" clears effort to None so Jinja & parser stay synced
        assert_eq!(
            resolve_chat_reasoning_config(
                &serde_json::json!({
                    "reasoning_effort": "none",
                    "chat_template_kwargs": {"enable_thinking": true}
                }),
                None
            )
            .unwrap(),
            (true, None)
        );
        assert_eq!(
            resolve_chat_reasoning_config(
                &serde_json::json!({"chat_template_kwargs": {"enable_thinking": true}}),
                Some("none")
            )
            .unwrap(),
            (true, None)
        );
        assert_eq!(
            resolve_chat_reasoning_config(
                &serde_json::json!({"chat_template_kwargs": {"enable_thinking": false}}),
                Some("high")
            )
            .unwrap(),
            (false, None)
        );
        assert!(
            resolve_chat_enable_thinking(&serde_json::json!({"reasoning_effort": "bogus"}))
                .is_err()
        );

        // Mandatory-thinking templates (`requires_thinking == true`, e.g. Ternary-Bonsai-2.5)
        // clamp disabled/minimal efforts onto `"low"` and `"high"`/`"max"` onto `"xhigh"` instead
        // of setting `enable_thinking = false`.
        assert_eq!(
            resolve_chat_reasoning_config_for_template(&serde_json::json!({}), None, true).unwrap(),
            (true, None)
        );
        for (req_eff, expected_eff) in [
            ("none", "low"),
            ("minimal", "low"),
            ("low", "low"),
            ("medium", "medium"),
            ("high", "xhigh"),
            ("xhigh", "xhigh"),
            ("max", "xhigh"),
        ] {
            assert_eq!(
                resolve_chat_reasoning_config_for_template(
                    &serde_json::json!({"reasoning_effort": req_eff}),
                    None,
                    true,
                )
                .unwrap(),
                (true, Some(expected_eff.to_string())),
                "mandatory-thinking clamp failed for effort={req_eff}"
            );
        }
        assert_eq!(
            resolve_chat_reasoning_config_for_template(
                &serde_json::json!({"reasoning": {"effort": "none"}}),
                None,
                true,
            )
            .unwrap(),
            (true, Some("low".to_string()))
        );
        assert_eq!(
            resolve_chat_reasoning_config_for_template(&serde_json::json!({}), Some("none"), true,)
                .unwrap(),
            (true, Some("low".to_string()))
        );
        // Raw template escape hatch (`chat_template_kwargs.enable_thinking = false`) is honored.
        assert_eq!(
            resolve_chat_reasoning_config_for_template(
                &serde_json::json!({
                    "reasoning_effort": "high",
                    "chat_template_kwargs": {"enable_thinking": false}
                }),
                None,
                true,
            )
            .unwrap(),
            (false, None)
        );
        assert!(
            resolve_chat_reasoning_config_for_template(
                &serde_json::json!({"reasoning_effort": "bogus"}),
                None,
                true,
            )
            .is_err()
        );

        let (msgs, _) = parse_openai_messages_multimodal(&serde_json::json!([
            {"role": "developer", "content": "Be strict."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello", "reasoning": "thought"}
        ]))
        .unwrap();
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[2].reasoning_content.as_deref(), Some("thought"));
    }

    #[test]
    fn test_qwen4_reasoning_effort_off_and_thinking_kwarg() {
        // `off` is Qwen4's spelling for disabled thinking: accepted, and treated
        // exactly like `none` (thinking off; the effort is forwarded so the Qwen4
        // template renders `Reasoning effort is set to off.`).
        assert_eq!(
            resolve_chat_reasoning_config_for_template(
                &serde_json::json!({"reasoning_effort": "off"}),
                None,
                false,
            )
            .unwrap(),
            (false, Some("none".to_string()))
        );
        // Server default `off` behaves the same as a request-level `off`.
        assert_eq!(
            resolve_chat_reasoning_config_for_template(&serde_json::json!({}), Some("off"), false)
                .unwrap(),
            (false, Some("none".to_string()))
        );
        // `chat_template_kwargs.thinking` takes precedence over `enable_thinking`,
        // matching vLLM's Qwen4Parser/Qwen4Renderer.
        assert_eq!(
            resolve_chat_reasoning_config_for_template(
                &serde_json::json!({
                    "reasoning_effort": "high",
                    "chat_template_kwargs": {"thinking": false, "enable_thinking": true}
                }),
                None,
                true,
            )
            .unwrap(),
            (false, None)
        );
        assert_eq!(
            resolve_chat_reasoning_config_for_template(
                &serde_json::json!({
                    "chat_template_kwargs": {"thinking": true, "enable_thinking": false}
                }),
                None,
                true,
            )
            .unwrap(),
            (true, None)
        );
        // Non-boolean `thinking` is rejected like a non-boolean `enable_thinking`.
        assert!(
            resolve_chat_reasoning_config_for_template(
                &serde_json::json!({"chat_template_kwargs": {"thinking": "yes"}}),
                None,
                true,
            )
            .is_err()
        );
    }

    #[test]
    fn test_parse_openai_messages_preserves_tool_call_id() {
        // Qwen4 templates reorder tool results by `tool_call_id`, so the id must
        // survive request parsing on both the call and the result.
        let (msgs, _) = parse_openai_messages_multimodal(&serde_json::json!([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "call_b", "type": "function",
                "function": {"name": "lookup", "arguments": "{\"q\":1}"}
            }]},
            {"role": "tool", "tool_call_id": "call_b", "content": "42"}
        ]))
        .unwrap();
        assert_eq!(msgs[1].tool_calls[0].id.as_deref(), Some("call_b"));
        assert_eq!(msgs[2].tool_call_id.as_deref(), Some("call_b"));
    }

    #[test]
    fn test_worker_error_http_status_and_wire_classification() {
        let bad = WorkerError::invalid_request("invalid tokens or request exceeds KV capacity");
        assert_eq!(bad.http_status(), StatusCode::BAD_REQUEST);
        assert_eq!(bad.openai_error_type(), "invalid_request_error");

        let overload = WorkerError::overload("engine admission capacity exceeded");
        assert_eq!(overload.http_status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(overload.openai_error_type(), "rate_limit_error");

        let stopped = WorkerError::worker_stopped("engine worker stopped");
        assert_eq!(stopped.http_status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(stopped.openai_error_type(), "server_error");

        let panicked = WorkerError::worker_panicked("invariant failure");
        assert_eq!(panicked.http_status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(panicked.openai_error_type(), "server_error");
        assert_eq!(
            panicked.to_string(),
            "engine worker terminated after panic: invariant failure"
        );

        let cuda = WorkerError::from(crate::cuda::CudaError::new(-10, "kernel launch"));
        assert_eq!(cuda.http_status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(cuda.openai_error_type(), "server_error");

        assert_eq!(
            WorkerError::sampler_status(1).http_status(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            WorkerError::sampler_status(2).http_status(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
    }

    #[test]
    fn test_generation_config_default_sampling_params_inheritance_and_overrides() {
        use crate::parser::SamplingParams;

        let qwen_gen_cfg = SamplingParams::from_generation_config_json(
            r#"{
                "bos_token_id": 248044,
                "eos_token_id": [248046, 248044],
                "pad_token_id": 248044,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "do_sample": true
            }"#,
        );
        assert_eq!(qwen_gen_cfg.temperature, 1.0);
        assert_eq!(qwen_gen_cfg.top_p, 0.95);
        assert_eq!(qwen_gen_cfg.top_k, 20);

        // `do_sample: false` forces greedy `temperature = 0.0` even if `temperature` is listed.
        let greedy_gen_cfg = SamplingParams::from_generation_config_json(
            r#"{"temperature": 0.7, "top_p": 0.9, "top_k": 0, "do_sample": false}"#,
        );
        assert_eq!(greedy_gen_cfg.temperature, 0.0);
        assert_eq!(greedy_gen_cfg.top_p, 0.9);
        assert_eq!(greedy_gen_cfg.top_k, -1);

        // Omitted and explicit `null` sampling fields inherit model `generation_config.json` defaults.
        for req in [
            serde_json::json!({}),
            serde_json::json!({"temperature": null, "top_p": null, "top_k": null, "seed": null}),
        ] {
            let chat_p = native_sampling_params_with_defaults(&req, 256, &qwen_gen_cfg).unwrap();
            assert_eq!(chat_p.temperature, 1.0);
            assert_eq!(chat_p.top_p, 0.95);
            assert_eq!(chat_p.top_k, 20);
            assert!(!chat_p.is_plain_greedy(false));

            let comp_p =
                completion_sampling_params_with_defaults(&req, 256, &qwen_gen_cfg).unwrap();
            assert_eq!(comp_p.temperature, 1.0);
            assert_eq!(comp_p.top_p, 0.95);
            assert_eq!(comp_p.top_k, 20);
        }

        // Explicit `"temperature": 0.0` overrides `generation_config.json` and enters plain greedy.
        let explicit_greedy = native_sampling_params_with_defaults(
            &serde_json::json!({"temperature": 0.0}),
            128,
            &qwen_gen_cfg,
        )
        .unwrap();
        assert_eq!(explicit_greedy.temperature, 0.0);
        assert!(explicit_greedy.is_plain_greedy(false));
    }

    #[test]
    fn serving_sampling_defaults_resolve_each_field_independently() {
        use crate::parser::{SamplingOverrides, SamplingParams};
        use serde_json::json;

        let mut defaults = SamplingParams::from_generation_config_json(
            r#"{"do_sample":false,"temperature":0.7,"top_k":20,"top_p":0.95}"#,
        );
        SamplingOverrides {
            temperature: Some(0.6),
            top_p: Some(0.9),
            seed: Some(123),
            ..Default::default()
        }
        .apply_to(&mut defaults);

        for parse in [
            native_sampling_params_with_defaults,
            completion_sampling_params_with_defaults,
        ] {
            let inherited = parse(&json!({"top_p":null}), 128, &defaults).unwrap();
            assert_eq!(inherited.temperature, 0.6); // Deployment, including over do_sample: false.
            assert_eq!(inherited.top_p, 0.9);
            assert_eq!(inherited.top_k, 20); // Checkpoint.
            assert_eq!(inherited.min_p, 0.0); // Built-in.
            assert_eq!(inherited.seed, 123);

            let explicit = parse(
                &json!({"temperature":0,"top_p":1,"top_k":-1,"seed":0}),
                128,
                &defaults,
            )
            .unwrap();
            assert_eq!(explicit.temperature, 0.0);
            assert_eq!(explicit.top_p, 1.0);
            assert_eq!(explicit.top_k, -1);
            assert_eq!(explicit.seed, 0);
        }
    }

    #[test]
    fn test_reasoning_effort_budget_openrouter_ratios() {
        assert!(ServeOptions::default().reasoning_effort_budget);
        // OpenRouter effort ratios on explicit max_tokens=4000
        let explicit_cases = [
            (Some("minimal"), Some(400)),
            (Some("low"), Some(800)),
            (Some("medium"), Some(2000)),
            (None, Some(2000)),
            (Some("high"), Some(3200)),
            (Some("xhigh"), Some(3800)),
            (Some("max"), Some(3800)),
            (Some("none"), None),
        ];
        for (effort, expected) in explicit_cases {
            assert_eq!(
                compute_effort_reasoning_budget(effort, 4000),
                expected,
                "effort={effort:?}"
            );
        }
        // Omitted max_tokens on 262K context caps base at 32,768 so effort levels stay distinct
        let capped_cases = [
            (Some("minimal"), Some(3_276)),
            (Some("low"), Some(6_553)),
            (Some("medium"), Some(16_384)),
            (Some("high"), Some(26_214)),
            (Some("xhigh"), Some(31_129)),
            (Some("max"), Some(31_129)),
        ];
        for (effort, expected) in capped_cases {
            assert_eq!(
                compute_effort_reasoning_budget(effort, 260_000),
                expected,
                "capped effort={effort:?}"
            );
        }
        // Small max_tokens always leaves at least 1 token for visible output
        assert_eq!(compute_effort_reasoning_budget(Some("max"), 2), Some(1));
        assert_eq!(compute_effort_reasoning_budget(Some("medium"), 1), None);
    }

    #[test]
    fn screenshot_history_over_four_images_is_accepted() {
        // Regression: a coding agent accumulates screenshots across turns; five images
        // in one request's history must parse (count is not a resource bound).
        let mut content: Vec<serde_json::Value> = (0..5)
            .map(|i| {
                serde_json::json!({"type": "image_url", "image_url": {"url": format!("rgb://shot{i}")}})
            })
            .collect();
        content.push(serde_json::json!({"type": "text", "text": "review these screenshots"}));
        let (_, images) = parse_openai_messages_multimodal(&serde_json::json!([
            {"role": "user", "content": content}
        ]))
        .unwrap();
        assert_eq!(images.len(), 5);
    }

    #[test]
    fn tiny_image_flood_is_rejected_before_decode_work() {
        // Regression: min_pixels upscaling makes even 1x1 images cost ~1.5 MiB of patches;
        // a small body with hundreds of tiny images must hit the cheap pre-decode work
        // guard, not run hundreds of decodes before the byte budget rejects it.
        let content: Vec<serde_json::Value> = (0..300)
            .map(|i| {
                serde_json::json!({"type": "image_url", "image_url": {"url": format!("rgb://flood{i}")}})
            })
            .collect();
        let err = parse_openai_messages_multimodal(&serde_json::json!([
            {"role": "user", "content": content}
        ]))
        .unwrap_err();
        assert!(err.contains("at most 256 images"), "{err}");
    }

    #[test]
    fn vision_tokens_over_context_rejected_before_allocation() {
        // The per-request ceiling is the serving context: five 64x64 fixtures upscale to
        // min_pixels (256x256) and expand to 5 * 64 = 320 vision tokens under default
        // preprocessing; a 64-token ceiling must reject from header arithmetic, before any
        // decode/preprocess allocation.
        let content: Vec<serde_json::Value> = (0..5)
            .map(|i| {
                serde_json::json!({"type": "image_url", "image_url": {"url": format!("rgb://ctx{i}")}})
            })
            .collect();
        let messages = serde_json::json!([{"role": "user", "content": content}]);
        let cfg = crate::vision::VisionPreprocessorConfig::default();
        let err =
            parse_openai_messages_with_vision_config(&messages, false, &cfg, Some(64)).unwrap_err();
        assert!(err.contains("vision tokens"), "{err}");
        assert!(err.contains("history length"), "{err}");
        // Under the ceiling the same request parses.
        let (_, images) =
            parse_openai_messages_with_vision_config(&messages, false, &cfg, Some(320)).unwrap();
        assert_eq!(images.len(), 5);
    }

    #[test]
    fn warm_screenshot_history_reuses_preprocessed_patches() {
        // An agent re-sends its screenshot history every turn; the second parse must hit
        // the warm host patch cache (O(1) Arc clones) instead of re-preprocessing.
        // Distinct solid-color PPMs: rgb:// fixtures can collide because their generator
        // keeps only the top byte of an FNV-derived sequence, so similar seeds repeat pixels.
        fn b64(data: &[u8]) -> String {
            const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut out = String::new();
            for c in data.chunks(3) {
                let b = [
                    c[0],
                    c.get(1).copied().unwrap_or(0),
                    c.get(2).copied().unwrap_or(0),
                ];
                let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
                out.push(A[(n >> 18) as usize & 63] as char);
                out.push(A[(n >> 12) as usize & 63] as char);
                out.push(if c.len() > 1 {
                    A[(n >> 6) as usize & 63] as char
                } else {
                    '='
                });
                out.push(if c.len() > 2 {
                    A[n as usize & 63] as char
                } else {
                    '='
                });
            }
            out
        }
        let content: Vec<serde_json::Value> = (0..3)
            .map(|i| {
                let mut ppm = b"P6\n8 8\n255\n".to_vec();
                ppm.extend(
                    std::iter::repeat_n([10 + i * 40, 200 - i * 30, 50 + i * 60], 64).flatten(),
                );
                serde_json::json!({"type": "image_url", "image_url": {"url": format!("data:image/x-portable-pixmap;base64,{}", b64(&ppm))}})
            })
            .collect();
        let messages = serde_json::json!([{"role": "user", "content": content}]);
        let (_, first) = parse_openai_messages_multimodal(&messages).unwrap();
        let (_, second) = parse_openai_messages_multimodal(&messages).unwrap();
        let hashes: std::collections::HashSet<u64> =
            first.iter().map(|img| img.content_hash).collect();
        assert_eq!(hashes.len(), 3, "test images must be distinct");
        for (a, b) in first.iter().zip(second.iter()) {
            assert!(std::sync::Arc::ptr_eq(&a.patches_f32, &b.patches_f32));
            assert_eq!(a.content_hash, b.content_hash);
        }
        // Warm hits carry no pool reservation (cache cap accounts for their bytes).
        assert!(second.iter().all(|img| img.ingress_reservation.is_none()));
    }
}
