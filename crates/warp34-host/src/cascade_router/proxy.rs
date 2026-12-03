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
    /// Incomplete SSE line carry-over across TCP chunk boundaries (bounded to `MAX_SSE_LINE_BYTES`).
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

/// Returns true when `id` is accepted verbatim by every target dialect (OpenAI Chat,
/// OpenAI Responses, Anthropic Messages): `^[a-zA-Z0-9_-]{1,64}$`.
fn is_valid_tool_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Per-request deterministic remapper for provider-specific tool-call IDs
/// (e.g. OpenAI Responses `fc_...|item_...` blobs) that Anthropic and strict
/// OpenAI gateways reject. The same source ID always maps to the same target
/// ID within one request so `assistant.tool_calls[].id` and `tool.tool_call_id`
/// (or their Anthropic/Responses equivalents) stay consistent.
struct ToolIdNormalizer {
    map: std::collections::HashMap<String, String>,
    /// Every ID already present verbatim in the transcript (valid IDs) plus every generated
    /// remap: generated `{stem}_r{n}` candidates must avoid all of them so a remap can never
    /// collide with a valid ID appearing anywhere in the transcript (even later in order).
    taken: std::collections::HashSet<String>,
    counter: usize,
}

impl ToolIdNormalizer {
    fn new() -> Self {
        Self {
            map: std::collections::HashMap::new(),
            taken: std::collections::HashSet::new(),
            counter: 0,
        }
    }

    /// Pre-registers an ID that must survive verbatim so later remaps avoid it.
    /// Call for every transcript ID (in a pre-pass) before normalizing.
    fn reserve(&mut self, id: &str) {
        self.taken.insert(id.to_string());
    }

    fn normalize(&mut self, id: &str) -> String {
        if is_valid_tool_id(id) {
            return id.to_string();
        }
        if let Some(mapped) = self.map.get(id) {
            return mapped.clone();
        }
        self.counter += 1;
        let stem: String = id
            .bytes()
            .filter(|b| b.is_ascii_alphanumeric() || *b == b'-' || *b == b'_')
            .take(48)
            .map(|b| b as char)
            .collect();
        let stem = if stem.is_empty() {
            "call".to_string()
        } else {
            stem
        };
        let mut candidate = format!("{stem}_r{}", self.counter);
        // Guard against a stem that collides with any transcript ID or earlier remap.
        while self.taken.contains(&candidate) {
            self.counter += 1;
            candidate = format!("{stem}_r{}", self.counter);
        }
        self.taken.insert(candidate.clone());
        self.map.insert(id.to_string(), candidate.clone());
        candidate
    }
}

/// Collects every tool-call ID in a Chat body so the sanitizer can reserve valid IDs
/// before remapping invalid ones (prevents remap collisions).
fn collect_tool_ids(body: &Value, out: &mut Vec<String>) {
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        for msg in msgs {
            if let Some(role) = msg.get("role").and_then(Value::as_str) {
                if role == "assistant"
                    && let Some(calls) = msg.get("tool_calls").and_then(Value::as_array)
                {
                    for call in calls {
                        if let Some(id) = call.get("id").and_then(Value::as_str) {
                            out.push(id.to_string());
                        }
                    }
                }
                if role == "tool"
                    && let Some(id) = msg.get("tool_call_id").and_then(Value::as_str)
                {
                    out.push(id.to_string());
                }
            }
        }
    }
}

/// Returns true when a `reasoning_details` entry carries model-bound encrypted reasoning
/// that only the minting model/connection can decrypt (`openai-responses-v1`
/// `reasoning.encrypted` blobs with `rs_...` continuation IDs). Forwarding such an entry to a
/// different backend model makes OpenCode Go / OpenAI reject the turn with
/// `400 "Responses continuation requires its original connection and model"`.
fn is_encrypted_reasoning_entry(entry: &Value) -> bool {
    let Some(obj) = entry.as_object() else {
        return false;
    };
    if obj.contains_key("encrypted_content") {
        return true;
    }
    if obj
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| t == "reasoning.encrypted" || t == "reasoning" && obj.contains_key("data"))
    {
        return true;
    }
    if obj
        .get("format")
        .and_then(Value::as_str)
        .is_some_and(|f| f == "openai-responses-v1")
    {
        return true;
    }
    if obj
        .get("id")
        .and_then(Value::as_str)
        .is_some_and(|id| id.starts_with("rs_"))
    {
        return true;
    }
    false
}

/// Strips model-bound encrypted reasoning / thinking signatures from historical
/// `role: "assistant"` messages and normalizes cross-dialect tool-call IDs before a
/// router turn is forwarded to a cloud model.
///
/// Applied unconditionally (conservative): behind one `<alias>-router` name the router
/// cannot guarantee the target cloud model matches the one that minted the history, so
/// it always drops undecryptable cryptographic replay state rather than risk a
/// foreign-signature 400. This is stricter than `pi`'s `transformMessages`
/// `if (!isSameModel)` rule — same-model reasoning replay is not preserved — and mirrors
/// the safe direction of LiteLLM's `EncryptedContentAffinityCheck` fallback.
///
/// Readable history (`content`, `reasoning_content`, `tool_calls`, `tool` results) is
/// preserved verbatim; only undecryptable cryptographic replay state is dropped.
fn sanitize_cross_model_history(body: &mut Value, capabilities: Option<&ModelCapabilities>) {
    let supports_image = capabilities.is_none_or(|c| c.supports_image);
    let mut ids = ToolIdNormalizer::new();
    // Pre-pass: reserve every transcript ID so remaps avoid valid IDs anywhere in order.
    let mut pre = Vec::new();
    collect_tool_ids(body, &mut pre);
    for id in &pre {
        if is_valid_tool_id(id) {
            ids.reserve(id);
        }
    }
    let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    for msg in msgs.iter_mut() {
        let Some(m_obj) = msg.as_object_mut() else {
            continue;
        };
        let is_assistant = m_obj
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|r| r == "assistant");
        if is_assistant {
            // Drop encrypted `reasoning_details` entries, keep readable ones.
            if let Some(details) = m_obj
                .get_mut("reasoning_details")
                .and_then(Value::as_array_mut)
            {
                details.retain(|e| !is_encrypted_reasoning_entry(e));
                if details.is_empty() {
                    m_obj.remove("reasoning_details");
                }
            }
            // Drop foreign thinking-signature scalars; readable `reasoning_content` stays.
            for sig_key in [
                "signature",
                "thinking_signature",
                "thinkingSignature",
                "thoughtSignature",
                "thought_signature",
                "encrypted_content",
            ] {
                m_obj.remove(sig_key);
            }
            if let Some(calls) = m_obj.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for call in calls.iter_mut() {
                    if let Some(id) = call
                        .get("id")
                        .and_then(Value::as_str)
                        .map(ToString::to_string)
                        && !is_valid_tool_id(&id)
                    {
                        let mapped = ids.normalize(&id);
                        if let Some(call_obj) = call.as_object_mut() {
                            call_obj.insert("id".to_string(), Value::String(mapped));
                        }
                    }
                }
            }
        }
        let is_tool = m_obj
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|r| r == "tool");
        if is_tool
            && let Some(id) = m_obj
                .get("tool_call_id")
                .and_then(Value::as_str)
                .map(ToString::to_string)
            && !is_valid_tool_id(&id)
        {
            let mapped = ids.normalize(&id);
            m_obj.insert("tool_call_id".to_string(), Value::String(mapped));
        }
        if !supports_image
            && let Some(content) = m_obj.get_mut("content")
            && let Some(parts) = content.as_array_mut()
        {
            for part in parts.iter_mut() {
                let is_image = part
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t == "image_url" || t == "image");
                if is_image {
                    *part = serde_json::json!({
                        "type": "text",
                        "text": "[image omitted: target model does not support vision]"
                    });
                }
            }
        }
    }
}

/// Rewrites `"model"`, strips warp34-local extension fields, forwards the cascade's
/// `reasoning_effort` when the caller did not specify an explicit reasoning control, and enables
/// `stream_options.include_usage` for streaming OpenAI-compatible Chat requests.
fn prepare_upstream_body(
    body: &mut Value,
    protocol: ApiProtocol,
    wire_model: &str,
    dialect: WireDialect,
    selected_effort: Option<&str>,
    capabilities: Option<&ModelCapabilities>,
) {
    if protocol != ApiProtocol::OpenAiChat {
        // Native Responses / Anthropic Messages passthrough: the caller already speaks the
        // endpoint's wire protocol, so only pin the model (and apply cross-model history
        // sanitization). No Chat-style reasoning/thinking/stream_options injection.
        sanitize_cross_model_history(body, capabilities);
        if let Some(obj) = body.as_object_mut() {
            obj.insert("model".to_string(), Value::String(wire_model.to_string()));
        }
        return;
    }
    sanitize_cross_model_history(body, capabilities);
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    obj.insert("model".to_string(), Value::String(wire_model.to_string()));
    // Capture the caller's explicit thinking budget (same alias precedence as the local path,
    // `resolve_chat_reasoning_budget`) before local extensions are stripped, so a budget-capable
    // upstream honors it instead of the effort-derived default. `-1` (unlimited) falls back to the
    // bounded default rather than an unbounded cloud thinking chain.
    let caller_thinking_budget = obj
        .get("thinking_token_budget")
        .or_else(|| obj.get("reasoning_budget_tokens"))
        .or_else(|| obj.get("thinking_budget_tokens"))
        .or_else(|| obj.get("reasoning").and_then(|r| r.get("max_tokens")))
        .or_else(|| obj.get("thinking_budget"))
        .and_then(Value::as_i64)
        .filter(|n| *n >= 0)
        .map(|n| n as u64);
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

    // Forward the cascade's reasoning effort when the caller omitted explicit reasoning
    // controls and the target cloud model supports reasoning. OpenRouter-style callers may
    // pass `"reasoning": {"summary": "auto"}` without an `"effort"`, so inspect concrete
    // control keys rather than treating any `"reasoning"` object as an explicit override.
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
            .is_some_and(|v| !v.is_null());
    // Native OpenAI `/v1/chat/completions` rejects OpenRouter's nested `"reasoning"` object;
    // translate `"reasoning": {"effort": ...}` to `"reasoning_effort"` after checking
    // `caller_set_reasoning`, so `{"enabled": false}` isn't overwritten by Stage 2.
    if dialect == WireDialect::OpenAiNative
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
        match dialect {
            WireDialect::OpenRouter => {
                let entry = obj
                    .entry("reasoning".to_string())
                    .or_insert_with(|| serde_json::json!({}));
                if !entry.is_object() {
                    *entry = serde_json::json!({});
                }
                if let Some(r_obj) = entry.as_object_mut() {
                    if toggle_off {
                        r_obj.insert("enabled".to_string(), Value::Bool(false));
                    } else {
                        r_obj.insert("effort".to_string(), Value::String(effort));
                    }
                }
            }
            WireDialect::OpenAiNative => {
                if !toggle_off {
                    obj.insert("reasoning_effort".to_string(), Value::String(effort));
                }
            }
            WireDialect::OpenAiChatCompat => {
                // Only inject `reasoning_effort` on OpenAiChatCompat providers when the target
                // model explicitly declares `effort` values in `models.dev` (avoiding 400s on
                // toggle-only models or custom OpenAI-compatible gateways).
                let declares_effort = capabilities.is_some_and(|c| !c.effort_values.is_empty());
                if declares_effort && !toggle_off {
                    obj.insert("reasoning_effort".to_string(), Value::String(effort));
                }
            }
            // Anthropic-native endpoints are rejected at config resolution; nothing to steer.
            WireDialect::AnthropicNative => {}
        }
    }

    // Qwen thinking models on OpenAiChatCompat gateways accept `thinking_budget` but ignore
    // `reasoning_effort`, so bound the thinking chain explicitly. This runs even when the caller
    // set other reasoning controls: the local-extension strip above removed the caller's original
    // budget key, so an explicit budget must be re-forwarded here rather than silently dropped.
    // `0` disables thinking; the 32768 ceiling caps billable upstream thinking. The budget is
    // independent of `max_tokens` (which caps the answer, not the thinking chain). Non-qwen /
    // toggle-only / effort-declaring gateways are left untouched to avoid 400s on unknown fields.
    if dialect == WireDialect::OpenAiChatCompat
        && wire_model.to_ascii_lowercase().contains("qwen")
        && capabilities.is_some_and(|c| {
            c.supports_reasoning && !c.supports_toggle && c.effort_values.is_empty()
        })
        && obj.get("thinking_budget").is_none()
    {
        let budget = match caller_thinking_budget {
            Some(explicit) => explicit.clamp(0, 32768),
            None => {
                let eff = obj
                    .get("reasoning_effort")
                    .and_then(Value::as_str)
                    .or(selected_effort)
                    .unwrap_or("medium");
                match eff {
                    "low" | "none" => 1024u64,
                    "medium" => 2048,
                    _ => 4096,
                }
            }
        };
        obj.insert("thinking_budget".to_string(), Value::from(budget));
    }

    if obj.get("stream").and_then(Value::as_bool) == Some(true) {
        let opts = obj
            .entry("stream_options".to_string())
            .or_insert_with(|| serde_json::json!({}));
        if let Some(opts_obj) = opts.as_object_mut() {
            opts_obj
                .entry("include_usage".to_string())
                .or_insert(Value::Bool(true));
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

    /// Selects the endpoint serving `protocol`: the per-model native endpoint when it matches,
    /// otherwise the provider-level compat-bridge fallback (e.g. `opencode-go` Anthropic-npm
    /// models served through `/openai/v1/chat/completions` for Chat ingress).
    pub fn endpoint_for_protocol<'a>(
        primary: &'a ProviderEndpoint,
        fallback: Option<&'a ProviderEndpoint>,
        protocol: ApiProtocol,
    ) -> &'a ProviderEndpoint {
        if Self::supports_protocol(primary, protocol) {
            primary
        } else if fallback.is_some_and(|f| Self::supports_protocol(f, protocol)) {
            // `supports_protocol` just returned true for `fallback`, so this is `Some`.
            fallback.unwrap_or(primary)
        } else {
            primary
        }
    }

    /// Returns true if `protocol` can be forwarded natively to `primary` or its compat fallback.
    pub fn is_routable(
        primary: &ProviderEndpoint,
        fallback: Option<&ProviderEndpoint>,
        protocol: ApiProtocol,
    ) -> bool {
        Self::supports_protocol(
            Self::endpoint_for_protocol(primary, fallback, protocol),
            protocol,
        )
    }

    /// Returns true if `protocol` can be forwarded natively to `endpoint`.
    ///
    /// Spillover is protocol-matched: the ingress API must equal the cloud endpoint's wire
    /// dialect (OpenAI Chat -> a chat-capable endpoint, OpenAI Responses -> a `/responses`
    /// endpoint, Anthropic Messages -> an Anthropic-native endpoint). A cross-protocol pairing
    /// is rejected with an ingress-shaped error at the HTTP layer, never translated.
    pub fn supports_protocol(endpoint: &ProviderEndpoint, protocol: ApiProtocol) -> bool {
        match protocol {
            ApiProtocol::OpenAiChat => matches!(
                endpoint.dialect,
                WireDialect::OpenAiChatCompat | WireDialect::OpenAiNative | WireDialect::OpenRouter
            ),
            ApiProtocol::OpenAiResponses => {
                matches!(
                    endpoint.dialect,
                    WireDialect::OpenAiNative | WireDialect::OpenRouter
                )
            }
            ApiProtocol::AnthropicMessages => endpoint.dialect == WireDialect::AnthropicNative,
        }
    }

    /// Ingress-shaped error for a cloud-bound decision whose ingress API does not match the
    /// selected cloud endpoint's protocol: spillover is protocol-matched, so fail fast instead
    /// of translating across APIs or silently queueing the request locally.
    pub fn unsupported_spillover(protocol: ApiProtocol) -> Response {
        let message = "Cascade cloud spillover requires the ingress API to match the cloud \
             endpoint's protocol; this request would route to a cloud endpoint that does not \
             speak its ingress API. Configure a cloud model that serves this API, or run \
             without --router-cloud-models for local-only serving.";
        let payload = match protocol {
            ApiProtocol::AnthropicMessages => serde_json::json!({
                "type": "error",
                "error": { "type": "overloaded_error", "message": message }
            }),
            _ => serde_json::json!({
                "error": { "message": message, "type": "server_error" }
            }),
        };
        let mut resp = Response::new(Body::from(payload.to_string()));
        *resp.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
        resp.headers_mut().insert(
            axum::http::header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        resp
    }

    /// Returns the `x-opencode-session` header value required by `opencode-go` endpoints,
    /// reusing the cascade router's stable conversation `session_key` when available so multi-turn
    /// spillover requests retain upstream session affinity and prompt caching.
    ///
    /// The key is scoped per upstream `wire_model`: OpenCode Go binds a session to the model (and
    /// connection) that first used it and rejects reuse across models with `400 "Responses
    /// continuation requires its original connection and model"`. The cascade may spill different turns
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

    /// Forward a Chat Completions request to `endpoint`, rewriting `"model"` to `wire_model` and
    /// streaming the response body + `x-warp34-route*` headers directly back to the client.
    /// Records actual cloud usage & USD spend in `metrics` when reported by the upstream.
    ///
    /// Lockdown: only OpenAI Chat Completions egress is supported; the HTTP layer guarantees
    /// `protocol == OpenAiChat` and a Chat-capable endpoint before calling this.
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
        session_key: Option<&str>,
        anthropic_beta: Option<&str>,
    ) -> (Response, bool) {
        let base = endpoint.base_url.trim_end_matches('/');
        let path = match protocol {
            ApiProtocol::OpenAiChat => "/chat/completions",
            ApiProtocol::OpenAiResponses => "/responses",
            ApiProtocol::AnthropicMessages => "/messages",
        };
        let url = if base.ends_with(path) {
            base.to_string()
        } else {
            format!("{base}{path}")
        };

        prepare_upstream_body(
            &mut body,
            protocol,
            wire_model,
            endpoint.dialect,
            Some(decision.reasoning_effort.as_str()),
            capabilities,
        );

        let mut req = self.client.post(&url).json(&body);
        if endpoint.dialect == WireDialect::AnthropicNative {
            // Anthropic Messages authenticates with `x-api-key` + a required version header,
            // not a bearer token.
            if let Some(key) = &endpoint.api_key {
                req = req.header("x-api-key", key);
            }
            req = req.header("anthropic-version", "2023-06-01");
            // Preserve the client's beta negotiation (e.g. `context-1m-2025-08-07`, interleaved
            // thinking): dropping it would silently change the upstream contract for a spilled
            // request that would have succeeded locally.
            if let Some(beta) = anthropic_beta.filter(|b| !b.is_empty()) {
                req = req.header("anthropic-beta", beta);
            }
        } else if let Some(key) = &endpoint.api_key {
            req = req.bearer_auth(key);
        }
        if endpoint.dialect == WireDialect::OpenRouter {
            req = req
                .header("HTTP-Referer", "https://github.com/warp34/warp34")
                .header("X-Title", "warp34");
        }
        if let Some(oc_session) = Self::opencode_session_header(endpoint, session_key, wire_model) {
            req = req.header("x-opencode-session", oc_session);
        }

        let upstream_resp = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                let err_msg = format!(
                    "Cascade cloud upstream ({}) request failed: {}",
                    endpoint.provider_id,
                    e.without_url()
                );
                let payload = serde_json::json!({
                    "error": { "message": err_msg, "type": "upstream_error" }
                });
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
                "event": "cascade.upstream_error",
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

        // Lockdown: only OpenAI-compatible Chat endpoints remain after config validation;
        // the usage parser still tolerates Anthropic-style usage fields from compat gateways.
        let is_anthropic = false;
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
            ApiProtocol::OpenAiChat,
            "anthropic/claude-sonnet-4.6",
            WireDialect::OpenRouter,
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
            ApiProtocol::OpenAiChat,
            "gpt-5.4",
            WireDialect::OpenAiNative,
            Some("high"),
            None,
        );
        assert_eq!(explicit_effort["reasoning_effort"], "low");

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
            ApiProtocol::OpenAiChat,
            "deepseek/deepseek-v4-pro",
            WireDialect::OpenRouter,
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
            ApiProtocol::OpenAiChat,
            "deepseek-v4-pro",
            WireDialect::OpenAiChatCompat,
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
            ApiProtocol::OpenAiChat,
            "deepseek-v4-pro",
            WireDialect::OpenAiChatCompat,
            Some("high"),
            Some(&toggle_caps),
        );
        assert_eq!(compat_high["reasoning_effort"], "high");
    }

    #[test]
    fn qwen_thinking_budget_is_gated_and_honors_caller() {
        // Qwen reasoning models without declared effort values get a bounded thinking_budget.
        let qwen_caps = ModelCapabilities {
            effort_values: vec![],
            supports_toggle: false,
            supports_reasoning: true,
            ..ModelCapabilities::default()
        };
        let mut qwen = serde_json::json!({
            "model": "router",
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut qwen,
            ApiProtocol::OpenAiChat,
            "qwen3.8-max",
            WireDialect::OpenAiChatCompat,
            Some("high"),
            Some(&qwen_caps),
        );
        assert_eq!(qwen["thinking_budget"], 4096);

        // Unknown / non-qwen gateways are left untouched (no unrecognized field -> no 400).
        let mut unknown = serde_json::json!({
            "model": "router",
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut unknown,
            ApiProtocol::OpenAiChat,
            "custom-gw/chat-model",
            WireDialect::OpenAiChatCompat,
            Some("high"),
            Some(&ModelCapabilities::default()),
        );
        assert!(unknown.get("thinking_budget").is_none());

        // Toggle-only models control reasoning via `enabled`, not a token budget.
        let toggle_caps = ModelCapabilities {
            effort_values: vec![],
            supports_toggle: true,
            supports_reasoning: true,
            ..ModelCapabilities::default()
        };
        let mut toggle = serde_json::json!({
            "model": "router",
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut toggle,
            ApiProtocol::OpenAiChat,
            "qwen3.8-max",
            WireDialect::OpenAiChatCompat,
            Some("high"),
            Some(&toggle_caps),
        );
        assert!(toggle.get("thinking_budget").is_none());

        // A caller-set budget via the documented local alias is honored over the default.
        let mut caller = serde_json::json!({
            "model": "router",
            "thinking_token_budget": 512,
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut caller,
            ApiProtocol::OpenAiChat,
            "qwen3.8-max",
            WireDialect::OpenAiChatCompat,
            Some("high"),
            Some(&qwen_caps),
        );
        assert_eq!(caller["thinking_budget"], 512);
        assert!(caller.get("thinking_token_budget").is_none());

        // An oversized caller budget is clamped to the absolute ceiling (cost-amplification guard).
        let mut huge = serde_json::json!({
            "model": "router",
            "thinking_budget": 1_000_000_000u64,
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut huge,
            ApiProtocol::OpenAiChat,
            "qwen3.8-max",
            WireDialect::OpenAiChatCompat,
            Some("high"),
            Some(&qwen_caps),
        );
        assert_eq!(huge["thinking_budget"], 32768);

        // Regression: an explicit caller budget must survive even when the caller also sets a
        // reasoning control (the local-extension strip removes the budget key; it must be
        // re-forwarded, not silently dropped because `caller_set_reasoning` is true).
        let mut budget_plus_effort = serde_json::json!({
            "model": "router",
            "thinking_budget": 768,
            "reasoning_effort": "high",
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut budget_plus_effort,
            ApiProtocol::OpenAiChat,
            "qwen3.8-max",
            WireDialect::OpenAiChatCompat,
            Some("high"),
            Some(&qwen_caps),
        );
        assert_eq!(budget_plus_effort["thinking_budget"], 768);

        // An explicit `0` disables thinking and is preserved (not clamped up to 1).
        let mut zero = serde_json::json!({
            "model": "router",
            "thinking_budget": 0,
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut zero,
            ApiProtocol::OpenAiChat,
            "qwen3.8-max",
            WireDialect::OpenAiChatCompat,
            Some("high"),
            Some(&qwen_caps),
        );
        assert_eq!(zero["thinking_budget"], 0);

        // A caller reasoning control without a budget still gets a bounded default (not unbounded).
        let mut effort_only = serde_json::json!({
            "model": "router",
            "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut effort_only,
            ApiProtocol::OpenAiChat,
            "qwen3.8-max",
            WireDialect::OpenAiChatCompat,
            Some("high"),
            Some(&qwen_caps),
        );
        assert_eq!(effort_only["thinking_budget"], 1024);
    }

    #[test]
    fn prepares_upstream_body_dialect_guards() {
        // OpenAiNative Chat strips top_k and translates OpenRouter-style `reasoning.effort`.
        let mut openai_chat = serde_json::json!({
            "model": "auto",
            "top_k": 20,
            "reasoning": {"effort": "medium"},
            "messages": [{"role": "user", "content": "hi"}]
        });
        prepare_upstream_body(
            &mut openai_chat,
            ApiProtocol::OpenAiChat,
            "gpt-5.4",
            WireDialect::OpenAiNative,
            Some("high"),
            None,
        );
        assert!(openai_chat.get("top_k").is_none());
        assert!(openai_chat.get("reasoning").is_none());
        assert_eq!(openai_chat["reasoning_effort"], "medium");

        // OpenRouter Chat preserves a caller `"reasoning": {"summary": ...}` object while
        // merging the cascade's `"effort"`.
        let mut or_summary = serde_json::json!({
            "model": "router",
            "messages": [{"role": "user", "content": "solve"}],
            "reasoning": {"summary": "auto"}
        });
        prepare_upstream_body(
            &mut or_summary,
            ApiProtocol::OpenAiChat,
            "anthropic/claude-sonnet-4.6",
            WireDialect::OpenRouter,
            Some("medium"),
            None,
        );
        assert_eq!(or_summary["reasoning"]["summary"], "auto");
        assert_eq!(or_summary["reasoning"]["effort"], "medium");
    }

    #[test]
    fn sanitizer_strips_encrypted_reasoning_but_keeps_readable_history() {
        // Muse Spark's `openai-responses-v1` encrypted blob must not reach Gemini.
        let mut spark_to_gemini = serde_json::json!({
            "model": "router",
            "messages": [
                {"role": "user", "content": "Call bash ls"},
                {"role": "assistant", "content": null,
                 "reasoning_content": "Thinking about calling ls.",
                 "reasoning_details": [
                     {"format": "openai-responses-v1", "id": "rs_abc123",
                      "type": "reasoning.encrypted", "data": "Q-PaDgGoNJak..."}
                 ],
                 "tool_calls": [{"id": "call_abc_0", "type": "function",
                     "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]},
                {"role": "tool", "tool_call_id": "call_abc_0", "content": "README\n"}
            ]
        });
        prepare_upstream_body(
            &mut spark_to_gemini,
            ApiProtocol::OpenAiChat,
            "gemini-4-argon",
            WireDialect::OpenAiChatCompat,
            Some("medium"),
            None,
        );
        let asst = &spark_to_gemini["messages"][1];
        assert!(asst.get("reasoning_details").is_none());
        assert_eq!(asst["reasoning_content"], "Thinking about calling ls.");
        assert_eq!(asst["tool_calls"][0]["id"], "call_abc_0");
        assert_eq!(spark_to_gemini["messages"][2]["tool_call_id"], "call_abc_0");

        // Non-encrypted reasoning entries survive the sanitizer.
        let mut plain = serde_json::json!({
            "model": "router",
            "messages": [
                {"role": "assistant", "content": "hi",
                 "reasoning_details": [{"type": "reasoning.text", "text": "plain thought"}]}
            ]
        });
        prepare_upstream_body(
            &mut plain,
            ApiProtocol::OpenAiChat,
            "gemini-4-argon",
            WireDialect::OpenAiChatCompat,
            Some("medium"),
            None,
        );
        assert_eq!(
            plain["messages"][0]["reasoning_details"][0]["text"],
            "plain thought"
        );
    }

    #[test]
    fn sanitizer_remap_avoids_valid_ids_anywhere_in_transcript() {
        // `good_r1` is valid and appears AFTER the invalid ID; the remap must avoid it.
        let mut body = serde_json::json!({
            "model": "router",
            "messages": [
                {"role": "assistant", "content": null,
                 "tool_calls": [{"id": "bad|id", "type": "function",
                     "function": {"name": "bash", "arguments": "{}"}}]},
                {"role": "assistant", "content": null,
                 "tool_calls": [{"id": "bad_r1", "type": "function",
                     "function": {"name": "bash", "arguments": "{}"}}]}
            ]
        });
        prepare_upstream_body(
            &mut body,
            ApiProtocol::OpenAiChat,
            "deepseek-v4-pro",
            WireDialect::OpenAiChatCompat,
            Some("medium"),
            None,
        );
        let first = body["messages"][0]["tool_calls"][0]["id"].as_str().unwrap();
        assert!(is_valid_tool_id(first));
        assert_ne!(first, "bad_r1");
        assert_eq!(body["messages"][1]["tool_calls"][0]["id"], "bad_r1");
    }

    #[test]
    fn sanitizer_normalizes_foreign_tool_ids_consistently() {
        let long_id = format!("fc_{}|item_{}", "a".repeat(200), "b".repeat(200));
        let mut body = serde_json::json!({
            "model": "router",
            "messages": [
                {"role": "assistant", "content": null,
                 "tool_calls": [{"id": long_id, "type": "function",
                     "function": {"name": "bash", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": long_id, "content": "out"}
            ]
        });
        prepare_upstream_body(
            &mut body,
            ApiProtocol::OpenAiChat,
            "deepseek-v4-pro",
            WireDialect::OpenAiChatCompat,
            Some("medium"),
            None,
        );
        let new_id = body["messages"][0]["tool_calls"][0]["id"]
            .as_str()
            .expect("normalized id")
            .to_string();
        assert!(is_valid_tool_id(&new_id));
        // Assistant + tool result IDs must agree after normalization.
        assert_eq!(body["messages"][1]["tool_call_id"], new_id);
    }

    #[test]
    fn sanitizer_downgrades_images_for_text_only_models() {
        let text_only = ModelCapabilities {
            supports_image: false,
            ..ModelCapabilities::default()
        };
        let mut body = serde_json::json!({
            "model": "router",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
            ]}]
        });
        prepare_upstream_body(
            &mut body,
            ApiProtocol::OpenAiChat,
            "deepseek-v4-pro",
            WireDialect::OpenAiChatCompat,
            Some("medium"),
            Some(&text_only),
        );
        let parts = body["messages"][0]["content"].as_array().expect("parts");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[1]["type"], "text");
        assert!(parts[1]["text"].as_str().unwrap().contains("image omitted"));
    }

    #[test]
    fn endpoint_selection_chat_only_lockdown() {
        let chat = ProviderEndpoint {
            provider_id: "opencode-go".into(),
            base_url: "https://opencode.ai/inference/go/openai/v1".into(),
            dialect: WireDialect::OpenAiChatCompat,
            api_key: Some("k".into()),
            env_hint: "OPENCODE_API_KEY".into(),
        };
        // Protocol-matched spillover: Chat ingress routes to Chat-capable endpoints; Responses
        // and Anthropic ingress do not pair with a Chat-only endpoint.
        assert_eq!(
            UpstreamProxy::endpoint_for_protocol(&chat, None, ApiProtocol::OpenAiChat).base_url,
            chat.base_url
        );
        assert!(UpstreamProxy::is_routable(
            &chat,
            None,
            ApiProtocol::OpenAiChat
        ));
        for proto in [ApiProtocol::AnthropicMessages, ApiProtocol::OpenAiResponses] {
            assert!(!UpstreamProxy::supports_protocol(&chat, proto));
            assert!(!UpstreamProxy::is_routable(&chat, None, proto));
        }
        // Responses ingress needs a `/responses`-capable endpoint (native OpenAI / OpenRouter).
        let native_openai = ProviderEndpoint {
            dialect: WireDialect::OpenAiNative,
            ..chat.clone()
        };
        assert!(UpstreamProxy::supports_protocol(
            &native_openai,
            ApiProtocol::OpenAiResponses
        ));
        assert!(UpstreamProxy::supports_protocol(
            &native_openai,
            ApiProtocol::OpenAiChat
        ));
        assert!(!UpstreamProxy::supports_protocol(
            &native_openai,
            ApiProtocol::AnthropicMessages
        ));
        // Anthropic-native endpoints serve Anthropic ingress natively and never pair with Chat
        // or Responses ingress; a Chat-capable fallback bridges Chat ingress (config resolution
        // rejects native-only entries at startup).
        let native = ProviderEndpoint {
            base_url: "https://opencode.ai/inference/go/anthropic/v1".into(),
            dialect: WireDialect::AnthropicNative,
            ..chat.clone()
        };
        assert!(!UpstreamProxy::supports_protocol(
            &native,
            ApiProtocol::OpenAiChat
        ));
        assert!(UpstreamProxy::supports_protocol(
            &native,
            ApiProtocol::AnthropicMessages
        ));
        assert!(!UpstreamProxy::supports_protocol(
            &native,
            ApiProtocol::OpenAiResponses
        ));
        assert!(!UpstreamProxy::is_routable(
            &native,
            None,
            ApiProtocol::OpenAiChat
        ));
        assert!(UpstreamProxy::is_routable(
            &native,
            None,
            ApiProtocol::AnthropicMessages
        ));
        assert_eq!(
            UpstreamProxy::endpoint_for_protocol(&native, Some(&chat), ApiProtocol::OpenAiChat)
                .base_url,
            chat.base_url
        );
    }

    #[test]
    fn unsupported_spillover_returns_ingress_shaped_503() {
        let chat = UpstreamProxy::unsupported_spillover(ApiProtocol::OpenAiChat);
        assert_eq!(chat.status(), StatusCode::SERVICE_UNAVAILABLE);

        let anth = UpstreamProxy::unsupported_spillover(ApiProtocol::AnthropicMessages);
        assert_eq!(anth.status(), StatusCode::SERVICE_UNAVAILABLE);
        let resp = UpstreamProxy::unsupported_spillover(ApiProtocol::OpenAiResponses);
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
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
}
