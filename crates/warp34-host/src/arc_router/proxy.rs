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

/// Collects every tool-call ID in `body` (all three ingress dialects) so the sanitizer can
/// reserve valid IDs before remapping invalid ones (prevents remap collisions).
fn collect_tool_ids(body: &Value, protocol: ApiProtocol, out: &mut Vec<String>) {
    match protocol {
        ApiProtocol::OpenAiChat => {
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
        ApiProtocol::AnthropicMessages => {
            if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
                for msg in msgs {
                    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
                        for block in blocks {
                            let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                            if btype == "tool_use"
                                && let Some(id) = block.get("id").and_then(Value::as_str)
                            {
                                out.push(id.to_string());
                            }
                            if btype == "tool_result"
                                && let Some(id) = block.get("tool_use_id").and_then(Value::as_str)
                            {
                                out.push(id.to_string());
                            }
                        }
                    }
                }
            }
        }
        ApiProtocol::OpenAiResponses => {
            if let Some(items) = body.get("input").and_then(Value::as_array) {
                for item in items {
                    let itype = item.get("type").and_then(Value::as_str).unwrap_or("");
                    if (itype == "function_call" || itype == "function_call_output")
                        && let Some(id) = item.get("call_id").and_then(Value::as_str)
                    {
                        out.push(id.to_string());
                    }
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
/// router turn is forwarded to a cloud model that may differ from the model that
/// produced the history (mirrors `pi`'s `transformMessages` `if (!isSameModel)` rule
/// and LiteLLM's `EncryptedContentAffinityCheck` fallback).
///
/// Readable history (`content`, `reasoning_content`, `tool_calls`, `tool` results) is
/// preserved verbatim; only undecryptable cryptographic replay state is dropped.
fn sanitize_cross_model_history(
    body: &mut Value,
    protocol: ApiProtocol,
    capabilities: Option<&ModelCapabilities>,
) {
    let supports_image = capabilities.is_none_or(|c| c.supports_image);
    let mut ids = ToolIdNormalizer::new();
    // Pre-pass: reserve every transcript ID so remaps avoid valid IDs anywhere in order.
    let mut pre = Vec::new();
    collect_tool_ids(body, protocol, &mut pre);
    for id in &pre {
        if is_valid_tool_id(id) {
            ids.reserve(id);
        }
    }
    match protocol {
        ApiProtocol::OpenAiChat => {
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
        ApiProtocol::AnthropicMessages => {
            let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) else {
                return;
            };
            for msg in msgs.iter_mut() {
                let Some(m_obj) = msg.as_object_mut() else {
                    continue;
                };
                let Some(blocks) = m_obj.get_mut("content").and_then(Value::as_array_mut) else {
                    continue;
                };
                // Thinking / redacted-thinking blocks are bound to the minting model's
                // signature. The router multiplexes models behind one model ID, so replaying
                // them risks a foreign-signature 400; drop them and keep readable history.
                blocks.retain(|b| {
                    !b.get("type")
                        .and_then(Value::as_str)
                        .is_some_and(|t| t == "thinking" || t == "redacted_thinking")
                });
                // An empty `content[]` is malformed upstream input; keep a readable marker
                // so a thinking-only assistant turn still forwards instead of 400ing.
                if blocks.is_empty() {
                    blocks.push(serde_json::json!({
                        "type": "text",
                        "text": "[thinking omitted: cross-model continuation]"
                    }));
                }
                for block in blocks.iter_mut() {
                    let Some(b_obj) = block.as_object_mut() else {
                        continue;
                    };
                    let btype = b_obj
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if btype == "tool_use"
                        && let Some(id) = b_obj
                            .get("id")
                            .and_then(Value::as_str)
                            .map(ToString::to_string)
                        && !is_valid_tool_id(&id)
                    {
                        let mapped = ids.normalize(&id);
                        b_obj.insert("id".to_string(), Value::String(mapped));
                    }
                    if btype == "tool_result"
                        && let Some(id) = b_obj
                            .get("tool_use_id")
                            .and_then(Value::as_str)
                            .map(ToString::to_string)
                        && !is_valid_tool_id(&id)
                    {
                        let mapped = ids.normalize(&id);
                        b_obj.insert("tool_use_id".to_string(), Value::String(mapped));
                    }
                    if !supports_image && btype == "image" {
                        *block = serde_json::json!({
                            "type": "text",
                            "text": "[image omitted: target model does not support vision]"
                        });
                    }
                }
            }
        }
        ApiProtocol::OpenAiResponses => {
            // `previous_response_id` chains server-side state bound to the minting model;
            // the router may spill this turn elsewhere, so send stateless history instead.
            if let Some(obj) = body.as_object_mut() {
                obj.remove("previous_response_id");
            }
            let Some(items) = body
                .get_mut("input")
                .and_then(|v| if v.is_array() { v.as_array_mut() } else { None })
            else {
                return;
            };
            // `reasoning` items are replay-only (often carrying `encrypted_content` bound to
            // the minting model); readable `message` / `function_call[_output]` items remain.
            items.retain(|item| {
                !item
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t == "reasoning")
            });
            // An empty `input[]` is malformed upstream input; keep a readable marker.
            if items.is_empty() {
                items.push(serde_json::json!({
                    "type": "message",
                    "role": "user",
                    "content": "[reasoning history omitted: cross-model continuation]"
                }));
            }
            for item in items.iter_mut() {
                let Some(i_obj) = item.as_object_mut() else {
                    continue;
                };
                i_obj.remove("encrypted_content");
                let itype = i_obj.get("type").and_then(Value::as_str).unwrap_or("");
                if (itype == "function_call" || itype == "function_call_output")
                    && let Some(id) = i_obj
                        .get("call_id")
                        .and_then(Value::as_str)
                        .map(ToString::to_string)
                    && !is_valid_tool_id(&id)
                {
                    let mapped = ids.normalize(&id);
                    i_obj.insert("call_id".to_string(), Value::String(mapped));
                }
            }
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
    sanitize_cross_model_history(body, protocol, capabilities);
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
    /// models served through `/openai/v1/chat/completions` for Chat/Responses ingress).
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
            "gemini-4-argon",
            WireDialect::OpenAiChatCompat,
            ApiProtocol::OpenAiChat,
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
            "gemini-4-argon",
            WireDialect::OpenAiChatCompat,
            ApiProtocol::OpenAiChat,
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
            "claude-sonnet-4-6",
            WireDialect::AnthropicNative,
            ApiProtocol::OpenAiChat,
            Some("medium"),
            None,
        );
        let first = body["messages"][0]["tool_calls"][0]["id"].as_str().unwrap();
        assert!(is_valid_tool_id(first));
        assert_ne!(first, "bad_r1");
        assert_eq!(body["messages"][1]["tool_calls"][0]["id"], "bad_r1");
    }

    #[test]
    fn sanitizer_keeps_thinking_only_turns_routable() {
        let mut anth = serde_json::json!({
            "model": "router",
            "messages": [{"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "sig123"}
            ]}]
        });
        prepare_upstream_body(
            &mut anth,
            "claude-haiku-5-5",
            WireDialect::AnthropicNative,
            ApiProtocol::AnthropicMessages,
            Some("medium"),
            None,
        );
        let blocks = anth["messages"][0]["content"].as_array().expect("blocks");
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0]["type"], "text");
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
            "claude-sonnet-4-6",
            WireDialect::AnthropicNative,
            ApiProtocol::OpenAiChat,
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
            "deepseek-v4-pro",
            WireDialect::OpenAiChatCompat,
            ApiProtocol::OpenAiChat,
            Some("medium"),
            Some(&text_only),
        );
        let parts = body["messages"][0]["content"].as_array().expect("parts");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[1]["type"], "text");
        assert!(parts[1]["text"].as_str().unwrap().contains("image omitted"));
    }

    #[test]
    fn sanitizer_strips_anthropic_thinking_and_reasoning_items() {
        // Anthropic ingress: thinking signatures must not replay across models.
        let mut anth = serde_json::json!({
            "model": "router",
            "messages": [{"role": "assistant", "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "sig123"},
                {"type": "redacted_thinking", "data": "XYZ"},
                {"type": "text", "text": "hello"}
            ]}]
        });
        prepare_upstream_body(
            &mut anth,
            "claude-haiku-5-5",
            WireDialect::AnthropicNative,
            ApiProtocol::AnthropicMessages,
            Some("medium"),
            None,
        );
        let blocks = anth["messages"][0]["content"].as_array().expect("blocks");
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0]["type"], "text");

        // Responses ingress: reasoning replay items + previous_response_id go stateless.
        let mut resp = serde_json::json!({
            "model": "router",
            "previous_response_id": "resp_123",
            "input": [
                {"type": "message", "role": "user", "content": "hi"},
                {"type": "reasoning", "id": "rs_abc", "encrypted_content": "ZZZ"}
            ]
        });
        prepare_upstream_body(
            &mut resp,
            "gpt-5.4",
            WireDialect::OpenAiNative,
            ApiProtocol::OpenAiResponses,
            Some("medium"),
            None,
        );
        assert!(resp.get("previous_response_id").is_none());
        let input = resp["input"].as_array().expect("input");
        assert_eq!(input.len(), 1);
        assert_eq!(input[0]["type"], "message");
    }

    #[test]
    fn endpoint_selection_prefers_native_then_compat_bridge() {
        let native = ProviderEndpoint {
            provider_id: "opencode-go".into(),
            base_url: "https://opencode.ai/inference/go/anthropic/v1".into(),
            dialect: WireDialect::AnthropicNative,
            api_key: Some("k".into()),
            env_hint: "OPENCODE_API_KEY".into(),
        };
        let bridge = ProviderEndpoint {
            base_url: "https://opencode.ai/inference/go/openai/v1".into(),
            dialect: WireDialect::OpenAiChatCompat,
            ..native.clone()
        };
        // Messages ingress uses the native Anthropic endpoint.
        assert_eq!(
            UpstreamProxy::endpoint_for_protocol(
                &native,
                Some(&bridge),
                ApiProtocol::AnthropicMessages
            )
            .base_url,
            native.base_url
        );
        // Chat ingress falls back to the compat bridge.
        assert_eq!(
            UpstreamProxy::endpoint_for_protocol(&native, Some(&bridge), ApiProtocol::OpenAiChat)
                .base_url,
            bridge.base_url
        );
        assert!(UpstreamProxy::is_routable(
            &native,
            Some(&bridge),
            ApiProtocol::OpenAiChat
        ));
        assert!(UpstreamProxy::is_routable(
            &native,
            Some(&bridge),
            ApiProtocol::AnthropicMessages
        ));
        // Without a fallback, chat to an Anthropic-only endpoint is unroutable (local fallback).
        assert!(!UpstreamProxy::is_routable(
            &native,
            None,
            ApiProtocol::OpenAiChat
        ));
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
