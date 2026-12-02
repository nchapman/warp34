//! Async HTTP proxy for multi-provider cloud spillover requests (streaming SSE and JSON).

use std::sync::Arc;

use super::{
    RouterMetrics,
    input::ApiProtocol,
    policy::RoutingDecision,
    registry::{ModelCapabilities, ProviderEndpoint, WireDialect},
};
use axum::{
    body::Body,
    http::{HeaderValue, StatusCode},
    response::Response,
};
use serde_json::Value;
use tokio_stream::StreamExt;

#[derive(Debug, Default, PartialEq, Eq)]
struct ParsedUsage {
    prompt_tokens: u64,
    cached_tokens: u64,
    cache_write_tokens: u64,
    completion_tokens: u64,
}

/// Extracts token usage from OpenAI Chat, OpenAI Responses, or Anthropic Messages JSON objects.
///
/// Normalizes `prompt_tokens` to **total** input tokens (inclusive of cached & cache-write tokens)
/// so downstream spend calculation is uniform across dialects:
/// - OpenAI Chat (`prompt_tokens`) and OpenAI Responses (`input_tokens`) already include cached tokens.
/// - Anthropic Messages (`input_tokens`) reports **non-cached** input tokens separately from
///   `cache_read_input_tokens` and `cache_creation_input_tokens`, so we add them back.
fn extract_usage_from_json(v: &Value, is_anthropic_dialect: bool) -> Option<ParsedUsage> {
    let usage = v
        .get("usage")
        .or_else(|| v.pointer("/response/usage"))
        .or_else(|| v.pointer("/message/usage"))?;
    if !usage.is_object() {
        return None;
    }
    let raw_prompt = usage
        .get("prompt_tokens")
        .or_else(|| usage.get("input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let completion = usage
        .get("completion_tokens")
        .or_else(|| usage.get("output_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached = usage
        .pointer("/prompt_tokens_details/cached_tokens")
        .or_else(|| usage.pointer("/input_tokens_details/cached_tokens"))
        .or_else(|| usage.get("cache_read_input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_write = usage
        .get("cache_creation_input_tokens")
        .or_else(|| usage.pointer("/prompt_tokens_details/cache_write_tokens"))
        .or_else(|| usage.pointer("/input_tokens_details/cache_write_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let anthropic_schema = is_anthropic_dialect
        || usage.get("cache_read_input_tokens").is_some()
        || usage.get("cache_creation_input_tokens").is_some();
    let prompt_tokens = if anthropic_schema {
        raw_prompt
            .saturating_add(cached)
            .saturating_add(cache_write)
    } else {
        raw_prompt
    };
    if prompt_tokens == 0 && completion == 0 && cached == 0 && cache_write == 0 {
        return None;
    }
    Some(ParsedUsage {
        prompt_tokens,
        cached_tokens: cached,
        cache_write_tokens: cache_write,
        completion_tokens: completion,
    })
}

/// Bounded SSE/JSON usage tracker that merges incremental usage events (e.g. Anthropic
/// `message_start` + `message_delta`) and commits a single `record_cloud_usage` call on `Drop`
/// (when the response stream finishes or closes), with zero added TTFB and bounded memory.
struct UsageStreamTracker {
    metrics: Arc<RouterMetrics>,
    model: String,
    prices: [f64; 4],
    is_sse: bool,
    is_anthropic: bool,
    /// Incomplete SSE line carry-over across TCP chunk boundaries (bounded to 64 KiB).
    sse_line_buf: Vec<u8>,
    sse_line_overflow: bool,
    /// Bounded non-SSE JSON body capture (up to 2 MiB) so large bodies never OOM.
    json_buf: Vec<u8>,
    json_overflow: bool,
    /// Merged peak usage seen across the stream (prevents double-counting cumulative events).
    merged: ParsedUsage,
}

const MAX_SSE_LINE_BYTES: usize = 2 * 1024 * 1024;
const MAX_JSON_USAGE_BYTES: usize = 2 * 1024 * 1024;

impl UsageStreamTracker {
    fn new(
        metrics: Arc<RouterMetrics>,
        model: String,
        prices: [f64; 4],
        is_sse: bool,
        is_anthropic: bool,
    ) -> Self {
        Self {
            metrics,
            model,
            prices,
            is_sse,
            is_anthropic,
            sse_line_buf: Vec::new(),
            sse_line_overflow: false,
            json_buf: Vec::new(),
            json_overflow: false,
            merged: ParsedUsage::default(),
        }
    }

    fn merge(&mut self, u: ParsedUsage) {
        self.merged.prompt_tokens = self.merged.prompt_tokens.max(u.prompt_tokens);
        self.merged.cached_tokens = self.merged.cached_tokens.max(u.cached_tokens);
        self.merged.cache_write_tokens = self.merged.cache_write_tokens.max(u.cache_write_tokens);
        self.merged.completion_tokens = self.merged.completion_tokens.max(u.completion_tokens);
    }

    fn process_sse_line(&mut self, line: &[u8]) {
        let Ok(text) = std::str::from_utf8(line) else {
            return;
        };
        let Some(data) = text.trim_end_matches('\r').strip_prefix("data:") else {
            return;
        };
        let trimmed = data.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" || !trimmed.contains("\"usage\"") {
            return;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed)
            && let Some(u) = extract_usage_from_json(&val, self.is_anthropic)
        {
            self.merge(u);
        }
    }

    fn push_chunk(&mut self, chunk: &[u8]) {
        if self.is_sse {
            for &b in chunk {
                if b == b'\n' {
                    if !self.sse_line_overflow && !self.sse_line_buf.is_empty() {
                        let line = std::mem::take(&mut self.sse_line_buf);
                        self.process_sse_line(&line);
                    } else {
                        self.sse_line_buf.clear();
                    }
                    self.sse_line_overflow = false;
                } else if !self.sse_line_overflow {
                    if self.sse_line_buf.len() < MAX_SSE_LINE_BYTES {
                        self.sse_line_buf.push(b);
                    } else {
                        self.sse_line_buf.clear();
                        self.sse_line_overflow = true;
                    }
                }
            }
        } else if !self.json_overflow {
            if self.json_buf.len().saturating_add(chunk.len()) <= MAX_JSON_USAGE_BYTES {
                self.json_buf.extend_from_slice(chunk);
            } else {
                self.json_buf.clear();
                self.json_overflow = true;
            }
        }
    }
}

impl Drop for UsageStreamTracker {
    fn drop(&mut self) {
        if self.is_sse {
            if !self.sse_line_overflow && !self.sse_line_buf.is_empty() {
                let line = std::mem::take(&mut self.sse_line_buf);
                self.process_sse_line(&line);
            }
        } else if !self.json_overflow
            && !self.json_buf.is_empty()
            && let Ok(val) = serde_json::from_slice::<Value>(&self.json_buf)
            && let Some(u) = extract_usage_from_json(&val, self.is_anthropic)
        {
            self.merge(u);
        }

        let u = &self.merged;
        if u.prompt_tokens > 0
            || u.completion_tokens > 0
            || u.cached_tokens > 0
            || u.cache_write_tokens > 0
        {
            self.metrics.record_cloud_usage(
                &self.model,
                self.prices,
                u.prompt_tokens,
                u.cached_tokens,
                u.cache_write_tokens,
                u.completion_tokens,
            );
        }
    }
}

/// Rewrites `"model"`, strips warp34-local extension fields, forwards ARC's Stage-2
/// `reasoning_effort` when the caller did not specify an explicit reasoning control, and enables
/// `stream_options.include_usage` for streaming OpenAI-compatible Chat requests.
fn prepare_upstream_body(
    body: &mut Value,
    wire_model: &str,
    dialect: WireDialect,
    protocol: ApiProtocol,
    selected_effort: Option<&str>,
    capabilities: Option<&ModelCapabilities>,
) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    obj.insert("model".to_string(), Value::String(wire_model.to_string()));
    for local_ext in [
        "chat_template_kwargs",
        "thinking_budget",
        "thinking_token_budget",
        "reasoning_budget_tokens",
        "thinking_budget_tokens",
        "reasoning_budget_message",
        "thinking_budget_message",
        "min_p",
        "repetition_penalty",
        "min_tokens",
        "ignore_eos",
    ] {
        obj.remove(local_ext);
    }
    if dialect == WireDialect::OpenAiNative {
        obj.remove("top_k");
    }
    // `warp34` treats omitted `store` on `/v1/responses` as `false` (stateless), whereas native
    // OpenAI defaults omitted `store` to `true`. Make statelessness explicit upstream.
    if protocol == ApiProtocol::OpenAiResponses
        && matches!(dialect, WireDialect::OpenAiNative | WireDialect::OpenRouter)
        && !obj.contains_key("store")
    {
        obj.insert("store".to_string(), Value::Bool(false));
    }

    // Forward ARC's Stage-2 reasoning effort when the caller omitted explicit reasoning controls
    // and the target cloud model supports reasoning. Note that OpenAI Responses callers often pass
    // `"reasoning": {"summary": "auto"}` without an `"effort"`, so inspect concrete control keys
    // rather than treating any `"reasoning"` object as an explicit effort override.
    let is_forced_anthropic_tool = protocol == ApiProtocol::AnthropicMessages
        && obj
            .get("tool_choice")
            .and_then(|v| v.get("type"))
            .and_then(Value::as_str)
            .is_some_and(|t| matches!(t, "any" | "tool"));
    let is_adaptive_anthropic = protocol == ApiProtocol::AnthropicMessages
        && !is_forced_anthropic_tool
        && obj
            .get("thinking")
            .and_then(|v| v.get("type"))
            .and_then(Value::as_str)
            == Some("adaptive")
        && obj
            .get("output_config")
            .and_then(|v| v.get("effort"))
            .is_none_or(Value::is_null);
    let caller_set_reasoning = obj.get("reasoning_effort").is_some_and(|v| !v.is_null())
        || obj
            .get("reasoning")
            .and_then(|r| r.get("effort"))
            .is_some_and(|v| !v.is_null())
        || obj
            .get("reasoning")
            .and_then(|r| r.get("enabled"))
            .is_some_and(|v| !v.is_null())
        || obj
            .get("reasoning")
            .and_then(|r| r.get("max_tokens"))
            .is_some_and(|v| !v.is_null())
        || obj
            .get("output_config")
            .and_then(|o| o.get("effort"))
            .is_some_and(|v| !v.is_null())
        || (obj.get("thinking").is_some_and(|v| !v.is_null()) && !is_adaptive_anthropic);
    // Native OpenAI `/v1/chat/completions` rejects OpenRouter's nested `"reasoning"` object;
    // translate `"reasoning": {"effort": ...}` to `"reasoning_effort"` after checking
    // `caller_set_reasoning`, so `{"enabled": false}` isn't overwritten by Stage 2.
    if dialect == WireDialect::OpenAiNative
        && protocol == ApiProtocol::OpenAiChat
        && obj.get("reasoning").is_some_and(Value::is_object)
        && let Some(reasoning_val) = obj.remove("reasoning")
        && obj.get("reasoning_effort").is_none_or(Value::is_null)
        && let Some(eff) = reasoning_val
            .get("effort")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
    {
        obj.insert(
            "reasoning_effort".to_string(),
            Value::String(eff.to_string()),
        );
    }
    let supports_reasoning = capabilities.is_none_or(|c| c.supports_reasoning);
    if !caller_set_reasoning
        && supports_reasoning
        && let Some(raw_effort) = selected_effort.filter(|s| !s.is_empty())
    {
        let effort =
            capabilities.map_or_else(|| raw_effort.to_string(), |c| c.clamp_effort(raw_effort));
        let toggle_off = effort == "none"
            && capabilities
                .is_some_and(|c| c.supports_toggle && !c.effort_values.iter().any(|v| v == "none"));
        let merge_reasoning_field =
            |obj: &mut serde_json::Map<String, Value>, key: &str, val: Value| {
                let entry = obj
                    .entry("reasoning".to_string())
                    .or_insert_with(|| serde_json::json!({}));
                if !entry.is_object() {
                    *entry = serde_json::json!({});
                }
                if let Some(r_obj) = entry.as_object_mut() {
                    r_obj.insert(key.to_string(), val);
                }
            };
        match (dialect, protocol) {
            (WireDialect::OpenRouter, ApiProtocol::OpenAiChat | ApiProtocol::OpenAiResponses) => {
                if toggle_off {
                    merge_reasoning_field(obj, "enabled", Value::Bool(false));
                } else {
                    merge_reasoning_field(obj, "effort", Value::String(effort));
                }
            }
            (WireDialect::OpenAiNative, ApiProtocol::OpenAiResponses) => {
                if !toggle_off {
                    merge_reasoning_field(obj, "effort", Value::String(effort));
                }
            }
            (WireDialect::OpenAiNative, ApiProtocol::OpenAiChat) => {
                if !toggle_off {
                    obj.insert("reasoning_effort".to_string(), Value::String(effort));
                }
            }
            (WireDialect::OpenAiChatCompat, ApiProtocol::OpenAiChat) => {
                // Only inject `reasoning_effort` on OpenAiChatCompat providers when the target
                // model explicitly declares `effort` values in `models.dev` (avoiding 400s on
                // toggle-only models or custom OpenAI-compatible gateways).
                let declares_effort = capabilities.is_some_and(|c| !c.effort_values.is_empty());
                if declares_effort && !toggle_off {
                    obj.insert("reasoning_effort".to_string(), Value::String(effort));
                }
            }
            (WireDialect::AnthropicNative, ApiProtocol::AnthropicMessages)
                if is_adaptive_anthropic =>
            {
                if effort == "none" {
                    obj.insert(
                        "thinking".to_string(),
                        serde_json::json!({ "type": "disabled" }),
                    );
                } else {
                    let supports_xhigh =
                        capabilities.is_some_and(|c| c.effort_values.iter().any(|v| v == "xhigh"));
                    let anthropic_eff = match effort.as_str() {
                        "low" | "medium" | "high" | "max" => effort,
                        "xhigh" if supports_xhigh => effort,
                        "xhigh" => "max".to_string(),
                        _ => "low".to_string(),
                    };
                    let out_cfg = obj
                        .entry("output_config".to_string())
                        .or_insert_with(|| serde_json::json!({}));
                    if !out_cfg.is_object() {
                        *out_cfg = serde_json::json!({});
                    }
                    if let Some(o_obj) = out_cfg.as_object_mut() {
                        o_obj.insert("effort".to_string(), Value::String(anthropic_eff));
                    }
                }
            }
            (WireDialect::AnthropicNative, _) => {
                // Anthropic Messages without `thinking: {"type": "adaptive"}` uses explicit
                // `thinking: {type, budget_tokens}` or omits thinking per Anthropic's spec.
            }
            _ => {}
        }
    }

    if protocol == ApiProtocol::OpenAiChat
        && dialect != WireDialect::AnthropicNative
        && obj.get("stream").and_then(Value::as_bool) == Some(true)
    {
        let opts = obj
            .entry("stream_options".to_string())
            .or_insert_with(|| serde_json::json!({}));
        if let Some(opts_obj) = opts.as_object_mut() {
            opts_obj
                .entry("include_usage".to_string())
                .or_insert(Value::Bool(true));
        }
    }

    deduplicate_tool_call_ids(obj);
}

/// Ensures every tool call ID in `messages` / `input` is unique across the conversation,
/// rewriting any duplicate assistant tool-call ID and its matching subsequent tool-result
/// reference in lockstep. This heals sessions whose earlier turns emitted colliding IDs
/// (such as legacy `call_warp34_0` across multiple local turns) so strict cloud upstreams
/// never reject with `duplicate tool call ID`.
fn deduplicate_tool_call_ids(obj: &mut serde_json::Map<String, Value>) {
    use std::collections::{HashMap, HashSet};

    let fresh_id = |orig: &str, seen: &mut HashSet<String>, counter: &mut usize| -> String {
        loop {
            *counter += 1;
            let candidate = format!("{orig}_d{}", *counter);
            if seen.insert(candidate.clone()) {
                return candidate;
            }
        }
    };

    if let Some(messages) = obj.get_mut("messages").and_then(Value::as_array_mut) {
        let mut seen: HashSet<String> = HashSet::new();
        let mut active_remap: HashMap<String, String> = HashMap::new();
        let mut counter = 0usize;

        for msg in messages.iter_mut() {
            let role = msg
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if role == "assistant" {
                if let Some(tcs) = msg.get_mut("tool_calls").and_then(Value::as_array_mut) {
                    for tc in tcs.iter_mut() {
                        if let Some(id_val) = tc.get_mut("id")
                            && let Some(orig) = id_val.as_str().map(str::to_string)
                            && !orig.is_empty()
                        {
                            if !seen.insert(orig.clone()) {
                                let new_id = fresh_id(&orig, &mut seen, &mut counter);
                                active_remap.insert(orig, new_id.clone());
                                *id_val = Value::String(new_id);
                            } else {
                                active_remap.remove(&orig);
                            }
                        }
                    }
                }
            } else if role == "tool"
                && let Some(id_val) = msg.get_mut("tool_call_id")
                && let Some(orig) = id_val.as_str()
                && let Some(mapped) = active_remap.get(orig)
            {
                *id_val = Value::String(mapped.clone());
            }

            // Anthropic-style `content` blocks (`tool_use` / `tool_result`).
            if let Some(blocks) = msg.get_mut("content").and_then(Value::as_array_mut) {
                for block in blocks.iter_mut() {
                    let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                    if btype == "tool_use" {
                        if let Some(id_val) = block.get_mut("id")
                            && let Some(orig) = id_val.as_str().map(str::to_string)
                            && !orig.is_empty()
                        {
                            if !seen.insert(orig.clone()) {
                                let new_id = fresh_id(&orig, &mut seen, &mut counter);
                                active_remap.insert(orig, new_id.clone());
                                *id_val = Value::String(new_id);
                            } else {
                                active_remap.remove(&orig);
                            }
                        }
                    } else if btype == "tool_result"
                        && let Some(id_val) = block.get_mut("tool_use_id")
                        && let Some(orig) = id_val.as_str()
                        && let Some(mapped) = active_remap.get(orig)
                    {
                        *id_val = Value::String(mapped.clone());
                    }
                }
            }
        }
    }

    if let Some(input) = obj.get_mut("input").and_then(Value::as_array_mut) {
        let mut seen: HashSet<String> = HashSet::new();
        let mut active_remap: HashMap<String, String> = HashMap::new();
        let mut counter = 0usize;

        for item in input.iter_mut() {
            let itype = item.get("type").and_then(Value::as_str).unwrap_or("");
            if itype == "function_call" {
                if let Some(id_val) = item.get_mut("call_id")
                    && let Some(orig) = id_val.as_str().map(str::to_string)
                    && !orig.is_empty()
                {
                    if !seen.insert(orig.clone()) {
                        let new_id = fresh_id(&orig, &mut seen, &mut counter);
                        active_remap.insert(orig, new_id.clone());
                        *id_val = Value::String(new_id);
                    } else {
                        active_remap.remove(&orig);
                    }
                }
            } else if itype == "function_call_output"
                && let Some(id_val) = item.get_mut("call_id")
                && let Some(orig) = id_val.as_str()
                && let Some(mapped) = active_remap.get(orig)
            {
                *id_val = Value::String(mapped.clone());
            }
        }
    }
}

pub struct UpstreamProxy {
    client: reqwest::Client,
}

impl UpstreamProxy {
    pub fn new() -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .read_timeout(std::time::Duration::from_secs(300))
            .build()
            .map_err(|e| format!("build upstream HTTP client: {e}"))?;
        Ok(Self { client })
    }

    /// Returns true if `protocol` can be forwarded natively to `endpoint` without schema mismatch.
    pub fn supports_protocol(endpoint: &ProviderEndpoint, protocol: ApiProtocol) -> bool {
        match endpoint.dialect {
            WireDialect::AnthropicNative => protocol == ApiProtocol::AnthropicMessages,
            WireDialect::OpenRouter | WireDialect::OpenAiNative => {
                matches!(
                    protocol,
                    ApiProtocol::OpenAiChat | ApiProtocol::OpenAiResponses
                )
            }
            WireDialect::OpenAiChatCompat => protocol == ApiProtocol::OpenAiChat,
        }
    }

    /// Returns the `x-opencode-session` header value required by `opencode-go` endpoints,
    /// reusing the ARC router's stable conversation `session_key` when available so multi-turn
    /// spillover requests retain upstream session affinity and prompt caching.
    ///
    /// The key is scoped per upstream `wire_model`: OpenCode Go binds a session to the model (and
    /// connection) that first used it and rejects reuse across models with `400 "Responses
    /// continuation requires its original connection and model"`. ARC-1.0 may spill different turns
    /// of one conversation to different cloud tiers (`standard` vs `frontier`), so the same
    /// conversation must present a distinct upstream session per cloud model.
    fn opencode_session_header(
        endpoint: &ProviderEndpoint,
        session_key: Option<&str>,
        wire_model: &str,
    ) -> Option<String> {
        let is_opencode_go = endpoint.provider_id.eq_ignore_ascii_case("opencode-go")
            || endpoint.base_url.contains("opencode.ai/inference/go");
        if !is_opencode_go {
            return None;
        }
        if let Some(key) = session_key.map(str::trim).filter(|s| !s.is_empty()) {
            return Some(format!("{key}#{}", wire_model.trim()));
        }
        static FALLBACK_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let seq = FALLBACK_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(format!("warp34-{}-{seq}", std::process::id()))
    }

    /// Forward a request to `endpoint`, rewriting `"model"` to `wire_model` and streaming the
    /// response body + `x-warp34-route*` headers directly back to the client. Records actual cloud
    /// usage & USD spend in `metrics` when reported by the upstream.
    #[allow(clippy::too_many_arguments)]
    pub async fn forward(
        &self,
        endpoint: &ProviderEndpoint,
        protocol: ApiProtocol,
        mut body: Value,
        wire_model: &str,
        model_display_name: &str,
        prices: [f64; 4],
        capabilities: Option<&ModelCapabilities>,
        metrics: Arc<RouterMetrics>,
        decision: &RoutingDecision,
        anthropic_beta: Option<&str>,
        session_key: Option<&str>,
    ) -> (Response, bool) {
        let base = endpoint.base_url.trim_end_matches('/');
        let url = match (endpoint.dialect, protocol) {
            (WireDialect::AnthropicNative, ApiProtocol::AnthropicMessages) => {
                if base.ends_with("/v1") {
                    format!("{base}/messages")
                } else {
                    format!("{base}/v1/messages")
                }
            }
            (WireDialect::OpenRouter | WireDialect::OpenAiNative, ApiProtocol::OpenAiResponses) => {
                format!("{base}/responses")
            }
            _ => {
                if base.ends_with("/chat/completions") {
                    base.to_string()
                } else {
                    format!("{base}/chat/completions")
                }
            }
        };

        prepare_upstream_body(
            &mut body,
            wire_model,
            endpoint.dialect,
            protocol,
            Some(decision.reasoning_effort.as_str()),
            capabilities,
        );

        let mut req = self.client.post(&url).json(&body);
        if endpoint.dialect == WireDialect::AnthropicNative {
            req = req.header("anthropic-version", "2023-06-01");
            if let Some(beta) = anthropic_beta.filter(|s| !s.is_empty()) {
                req = req.header("anthropic-beta", beta);
            }
            if let Some(key) = &endpoint.api_key {
                req = req.header("x-api-key", key);
            }
        } else {
            if let Some(key) = &endpoint.api_key {
                req = req.bearer_auth(key);
            }
            if endpoint.dialect == WireDialect::OpenRouter {
                req = req
                    .header("HTTP-Referer", "https://github.com/warp34/warp34")
                    .header("X-Title", "warp34");
            }
        }
        if let Some(oc_session) = Self::opencode_session_header(endpoint, session_key, wire_model) {
            req = req.header("x-opencode-session", oc_session);
        }

        let upstream_resp = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                let err_msg = format!(
                    "ARC cloud upstream ({}) request failed: {}",
                    endpoint.provider_id,
                    e.without_url()
                );
                let payload = match protocol {
                    ApiProtocol::AnthropicMessages => serde_json::json!({
                        "type": "error",
                        "error": { "type": "api_error", "message": err_msg }
                    }),
                    _ => serde_json::json!({
                        "error": { "message": err_msg, "type": "upstream_error" }
                    }),
                };
                let mut resp = Response::new(Body::from(payload.to_string()));
                *resp.status_mut() = StatusCode::BAD_GATEWAY;
                resp.headers_mut().insert(
                    axum::http::header::CONTENT_TYPE,
                    HeaderValue::from_static("application/json"),
                );
                super::apply_routing_headers(resp.headers_mut(), decision);
                return (resp, true);
            }
        };

        let status = StatusCode::from_u16(upstream_resp.status().as_u16())
            .unwrap_or(StatusCode::BAD_GATEWAY);
        let is_err = !status.is_success();
        let content_type = upstream_resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(ToString::to_string);
        let retry_after = upstream_resp
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .map(ToString::to_string);

        let is_sse = content_type
            .as_deref()
            .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));

        // Buffer upstream error bodies (small JSON error objects) so relayed 4xx/5xx are
        // diagnosable from `docker logs`; success bodies keep streaming untouched. The preview
        // is truncated to 500 chars and is the upstream's error message, never request content.
        if is_err && !is_sse {
            let mut buf = Vec::new();
            let mut stream = upstream_resp.bytes_stream();
            while let Some(chunk) = stream.next().await {
                match chunk {
                    Ok(bytes) => {
                        buf.extend_from_slice(&bytes);
                        if buf.len() > 8192 {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            let preview: String = String::from_utf8_lossy(&buf).chars().take(500).collect();
            let truncated = buf.len() > 8192 || preview.len() >= 500;
            let record = serde_json::json!({
                "event": "arc.upstream_error",
                "level": if status.as_u16() >= 500 { "error" } else { "warn" },
                "timestamp_unix_ms": std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis() as u64,
                "provider": endpoint.provider_id,
                "wire_model": wire_model,
                "upstream_status": status.as_u16(),
                "session_key": session_key,
                "upstream_body_preview": preview,
                "truncated": truncated,
            });
            let _ = std::io::Write::write_fmt(
                &mut std::io::stderr().lock(),
                format_args!("{record}\n"),
            );
            let mut resp = Response::new(Body::from(buf));
            *resp.status_mut() = status;
            if let Some(ct) = content_type
                && let Ok(val) = HeaderValue::from_str(&ct)
            {
                resp.headers_mut()
                    .insert(axum::http::header::CONTENT_TYPE, val);
            }
            if let Some(ra) = retry_after
                && let Ok(val) = HeaderValue::from_str(&ra)
            {
                resp.headers_mut()
                    .insert(axum::http::header::RETRY_AFTER, val);
            }
            super::apply_routing_headers(resp.headers_mut(), decision);
            return (resp, true);
        }

        let is_anthropic = endpoint.dialect == WireDialect::AnthropicNative;
        let mut tracker = if status.is_success() {
            Some(UsageStreamTracker::new(
                metrics,
                model_display_name.to_string(),
                prices,
                is_sse,
                is_anthropic,
            ))
        } else {
            None
        };
        let stream = upstream_resp.bytes_stream().map(move |chunk| {
            if let (Some(t), Ok(bytes)) = (tracker.as_mut(), &chunk) {
                t.push_chunk(bytes);
            }
            chunk.map_err(|e| std::io::Error::other(format!("upstream stream read error: {e}")))
        });

        let mut resp = Response::new(Body::from_stream(stream));
        *resp.status_mut() = status;
        if let Some(ct) = content_type
            && let Ok(val) = HeaderValue::from_str(&ct)
        {
            resp.headers_mut()
                .insert(axum::http::header::CONTENT_TYPE, val);
        }
        if let Some(ra) = retry_after
            && let Ok(val) = HeaderValue::from_str(&ra)
        {
            resp.headers_mut()
                .insert(axum::http::header::RETRY_AFTER, val);
        }
        if status.is_success() {
            resp.headers_mut().insert(
                axum::http::header::CACHE_CONTROL,
                HeaderValue::from_static("no-cache"),
            );
        }
        super::apply_routing_headers(resp.headers_mut(), decision);
        (resp, is_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_openai_anthropic_and_split_sse_usage_without_double_counting() {
        let openai = serde_json::json!({
            "usage": {
                "prompt_tokens": 5000,
                "completion_tokens": 400,
                "prompt_tokens_details": { "cached_tokens": 2000 }
            }
        });
        assert_eq!(
            extract_usage_from_json(&openai, false),
            Some(ParsedUsage {
                prompt_tokens: 5000,
                cached_tokens: 2000,
                cache_write_tokens: 0,
                completion_tokens: 400,
            })
        );

        // Anthropic SSE reports `input_tokens` EXCLUDING `cache_read_input_tokens` and
        // `cache_creation_input_tokens`, split across `message_start` and `message_delta`.
        // Verify line reassembly + total prompt normalization + single accounting (no double-subtract).
        let metrics = Arc::new(RouterMetrics::default());
        {
            let mut tracker = UsageStreamTracker::new(
                Arc::clone(&metrics),
                "anthropic/claude-sonnet-4.6".to_string(),
                [2.0, 0.1, 2.5, 10.0],
                true,
                true,
            );
            tracker.push_chunk(
                b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":",
            );
            tracker.push_chunk(
                b"{\"input_tokens\":3000,\"cache_read_input_tokens\":2000,\"cache_creation_input_tokens\":1000,\"output_tokens\":1}}}\n\n",
            );
            tracker.push_chunk(
                b"event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":400}}\n\n",
            );
        }
        let snap = metrics.snapshot();
        // 3000 non-cached in ($0.006) + 2000 cached ($0.0002) + 1000 cache-write ($0.0025) + 400 out ($0.004) = $0.0127
        assert!((snap.total_spend_usd - 0.0127).abs() < 1e-9);
        assert_eq!(snap.models.len(), 1);
        assert_eq!(snap.models[0].prompt_tokens, 6000);
        assert_eq!(snap.models[0].cached_tokens, 2000);
        assert_eq!(snap.models[0].completion_tokens, 400);

        // Non-SSE OpenAI Responses JSON stream commits once on Drop.
        let metrics_json = Arc::new(RouterMetrics::default());
        {
            let mut tracker = UsageStreamTracker::new(
                Arc::clone(&metrics_json),
                "openai/gpt-5.4".to_string(),
                [2.5, 0.25, 0.0, 15.0],
                false,
                false,
            );
            tracker.push_chunk(b"{\"id\":\"resp_1\",\"usage\":{\"input_tokens\":1000,");
            tracker.push_chunk(b"\"output_tokens\":200}}");
        }
        let snap_json = metrics_json.snapshot();
        assert_eq!(snap_json.models[0].prompt_tokens, 1000);
        assert_eq!(snap_json.models[0].completion_tokens, 200);
    }

    #[test]
    fn prepares_upstream_body_with_stream_usage_and_stripped_local_fields() {
        let mut chat_stream = serde_json::json!({
            "model": "auto",
            "stream": true,
            "chat_template_kwargs": {"enable_thinking": true},
            "thinking_token_budget": 1024,
            "min_tokens": 16,
            "ignore_eos": true,
            "top_k": 20,
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut chat_stream,
            "anthropic/claude-sonnet-4.6",
            WireDialect::OpenRouter,
            ApiProtocol::OpenAiChat,
            Some("high"),
            None,
        );
        assert_eq!(chat_stream["model"], "anthropic/claude-sonnet-4.6");
        assert!(chat_stream.get("chat_template_kwargs").is_none());
        assert!(chat_stream.get("thinking_token_budget").is_none());
        assert!(chat_stream.get("min_tokens").is_none());
        assert!(chat_stream.get("ignore_eos").is_none());
        assert_eq!(chat_stream["top_k"], 20);
        assert_eq!(chat_stream["stream_options"]["include_usage"], true);
        assert_eq!(chat_stream["reasoning"]["effort"], "high");

        // Explicit caller reasoning_effort must be respected (not overwritten).
        let mut explicit_effort = serde_json::json!({
            "model": "auto",
            "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut explicit_effort,
            "gpt-5.4",
            WireDialect::OpenAiNative,
            ApiProtocol::OpenAiChat,
            Some("high"),
            None,
        );
        assert_eq!(explicit_effort["reasoning_effort"], "low");

        // Anthropic Messages must NOT receive `stream_options` or `reasoning_effort`.
        let mut anthropic_stream = serde_json::json!({
            "model": "auto",
            "stream": true,
            "thinking_budget": 1024,
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut anthropic_stream,
            "claude-sonnet-4-6",
            WireDialect::AnthropicNative,
            ApiProtocol::AnthropicMessages,
            Some("medium"),
            None,
        );
        assert!(anthropic_stream.get("thinking_budget").is_none());
        assert!(anthropic_stream.get("stream_options").is_none());
        assert!(anthropic_stream.get("reasoning_effort").is_none());

        // Toggle-capable models without `"none"` in `effort_values` emit `enabled: false` on
        // OpenRouter and omit `reasoning_effort` on OpenAiChatCompat instead of forcing `"low"`.
        let toggle_caps = ModelCapabilities {
            tool_call: true,
            supports_image: false,
            context_limit: Some(128_000),
            effort_values: vec!["low".into(), "high".into(), "max".into()],
            supports_toggle: true,
            supports_reasoning: true,
        };
        let mut or_toggle_off = serde_json::json!({
            "model": "router",
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut or_toggle_off,
            "deepseek/deepseek-v4-pro",
            WireDialect::OpenRouter,
            ApiProtocol::OpenAiChat,
            Some("none"),
            Some(&toggle_caps),
        );
        assert_eq!(or_toggle_off["reasoning"]["enabled"], false);
        assert!(or_toggle_off["reasoning"].get("effort").is_none());

        let mut compat_toggle_off = serde_json::json!({
            "model": "router",
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut compat_toggle_off,
            "deepseek-v4-pro",
            WireDialect::OpenAiChatCompat,
            ApiProtocol::OpenAiChat,
            Some("none"),
            Some(&toggle_caps),
        );
        assert!(compat_toggle_off.get("reasoning_effort").is_none());

        let mut compat_high = serde_json::json!({
            "model": "router",
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut compat_high,
            "deepseek-v4-pro",
            WireDialect::OpenAiChatCompat,
            ApiProtocol::OpenAiChat,
            Some("high"),
            Some(&toggle_caps),
        );
        assert_eq!(compat_high["reasoning_effort"], "high");

        // OpenAI Responses `"reasoning": {"summary": "auto"}` without `"effort"` must preserve
        // `"summary"` while merging ARC's Stage-2 `"effort"`.
        let mut resp_summary = serde_json::json!({
            "model": "router",
            "input": "solve",
            "reasoning": {"summary": "auto"}
        });
        prepare_upstream_body(
            &mut resp_summary,
            "gpt-5.4",
            WireDialect::OpenAiNative,
            ApiProtocol::OpenAiResponses,
            Some("medium"),
            None,
        );
        assert_eq!(resp_summary["reasoning"]["summary"], "auto");
        assert_eq!(resp_summary["reasoning"]["effort"], "medium");

        // Anthropic adaptive thinking without `output_config.effort` receives Stage-2 effort.
        let mut anthropic_adaptive = serde_json::json!({
            "model": "router",
            "max_tokens": 8192,
            "thinking": {"type": "adaptive"},
            "messages": [{"role": "user", "content": "solve"}]
        });
        prepare_upstream_body(
            &mut anthropic_adaptive,
            "claude-opus-5-5",
            WireDialect::AnthropicNative,
            ApiProtocol::AnthropicMessages,
            Some("xhigh"),
            Some(&ModelCapabilities::default()),
        );
        assert_eq!(anthropic_adaptive["thinking"]["type"], "adaptive");
        assert_eq!(anthropic_adaptive["output_config"]["effort"], "high");
    }

    #[test]
    fn prepares_upstream_body_dialect_protocol_guards() {
        // OpenAiNative Chat strips top_k and translates OpenRouter-style `reasoning.effort`.
        let mut openai_chat = serde_json::json!({
            "model": "auto",
            "top_k": 20,
            "reasoning": {"effort": "medium"},
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut openai_chat,
            "gpt-5.4",
            WireDialect::OpenAiNative,
            ApiProtocol::OpenAiChat,
            Some("high"),
            None,
        );
        assert!(openai_chat.get("top_k").is_none());
        assert!(openai_chat.get("reasoning").is_none());
        assert_eq!(openai_chat["reasoning_effort"], "medium");

        // OpenAiResponses injects `"store": false` when omitted.
        let mut resp_body = serde_json::json!({
            "model": "auto",
            "input": "hello"
        });
        prepare_upstream_body(
            &mut resp_body,
            "gpt-5.4",
            WireDialect::OpenAiNative,
            ApiProtocol::OpenAiResponses,
            Some("medium"),
            None,
        );
        assert_eq!(resp_body["store"], false);

        // AnthropicNative preserves `top_k`, respects forced `tool_choice`, and preserves `xhigh`.
        let mut anth_forced = serde_json::json!({
            "model": "auto",
            "top_k": 20,
            "thinking": {"type": "adaptive"},
            "tool_choice": {"type": "any"},
            "messages": [{"role": "user", "content": "hi"}]
        });
        let anth_caps = ModelCapabilities {
            supports_reasoning: true,
            effort_values: vec!["low", "medium", "high", "xhigh", "max"]
                .into_iter()
                .map(ToString::to_string)
                .collect(),
            ..ModelCapabilities::default()
        };
        prepare_upstream_body(
            &mut anth_forced,
            "claude-sonnet-5-5",
            WireDialect::AnthropicNative,
            ApiProtocol::AnthropicMessages,
            Some("xhigh"),
            Some(&anth_caps),
        );
        assert_eq!(anth_forced["top_k"], 20);
        assert!(anth_forced.get("output_config").is_none());

        let mut anth_xhigh = serde_json::json!({
            "model": "auto",
            "thinking": {"type": "adaptive"},
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut anth_xhigh,
            "claude-opus-5-5",
            WireDialect::AnthropicNative,
            ApiProtocol::AnthropicMessages,
            Some("xhigh"),
            Some(&anth_caps),
        );
        assert_eq!(anth_xhigh["output_config"]["effort"], "xhigh");
    }

    #[test]
    fn opencode_go_requires_and_reuses_session_header() {
        let go_ep = ProviderEndpoint {
            provider_id: "opencode-go".into(),
            base_url: "https://opencode.ai/inference/go/openai/v1".into(),
            dialect: WireDialect::OpenAiChatCompat,
            api_key: Some("k".into()),
            env_hint: "OPENCODE_API_KEY".into(),
        };
        assert_eq!(
            UpstreamProxy::opencode_session_header(&go_ep, Some("sess-42"), "muse-spark-1.3")
                .as_deref(),
            Some("sess-42#muse-spark-1.3")
        );
        // The same conversation spilling to a different cloud tier must not reuse the upstream
        // session id: OpenCode Go rejects cross-model session reuse with a 400.
        assert_ne!(
            UpstreamProxy::opencode_session_header(&go_ep, Some("sess-42"), "muse-spark-1.3"),
            UpstreamProxy::opencode_session_header(&go_ep, Some("sess-42"), "gemini-4-argon")
        );
        let fallback = UpstreamProxy::opencode_session_header(&go_ep, None, "m").unwrap();
        assert!(fallback.starts_with("warp34-"));
        let fallback2 = UpstreamProxy::opencode_session_header(&go_ep, Some("  "), "m").unwrap();
        assert_ne!(fallback, fallback2);

        let zen_ep = ProviderEndpoint {
            provider_id: "opencode".into(),
            base_url: "https://opencode.ai/inference/openai/v1".into(),
            dialect: WireDialect::OpenAiChatCompat,
            api_key: Some("k".into()),
            env_hint: "OPENCODE_API_KEY".into(),
        };
        assert_eq!(
            UpstreamProxy::opencode_session_header(&zen_ep, Some("sess-42"), "m"),
            None
        );
    }

    #[test]
    fn prepare_upstream_body_deduplicates_colliding_tool_call_ids() {
        let mut body = serde_json::json!({
            "model": "router",
            "messages": [
                {"role": "user", "content": "step 1"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_warp34_0", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_warp34_0", "content": "ok 1"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_warp34_0", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
                    {"id": "call_warp34_1", "type": "function", "function": {"name": "read", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_warp34_0", "content": "ok 2a"},
                {"role": "tool", "tool_call_id": "call_warp34_1", "content": "ok 2b"}
            ]
        });
        prepare_upstream_body(
            &mut body,
            "muse-spark-1.3-contributor",
            WireDialect::OpenAiChatCompat,
            ApiProtocol::OpenAiChat,
            Some("medium"),
            None,
        );
        let msgs = body["messages"].as_array().unwrap();
        let first_id = msgs[1]["tool_calls"][0]["id"].as_str().unwrap();
        let second_id = msgs[3]["tool_calls"][0]["id"].as_str().unwrap();
        let second_b_id = msgs[3]["tool_calls"][1]["id"].as_str().unwrap();
        assert_eq!(first_id, "call_warp34_0");
        assert_eq!(msgs[2]["tool_call_id"], "call_warp34_0");
        assert_ne!(second_id, first_id);
        assert_eq!(msgs[4]["tool_call_id"], second_id);
        assert_eq!(second_b_id, "call_warp34_1");
        assert_eq!(msgs[5]["tool_call_id"], "call_warp34_1");
    }
}
