//! Qwen 3.5/3.6 chat-template serialization, including multi-step tool history.
//!
//! Mirrors the checkpoints' `chat_template.jinja` text branch. Images are expanded
//! into model-specific patch tokens by the request parser before reaching here.

use std::io;
use std::sync::{Arc, OnceLock};

use minijinja::value::Kwargs;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

/// Embedded fallback Qwen ChatML Jinja2 template used when a checkpoint omits
/// both `chat_template.jinja` and `tokenizer_config.json["chat_template"]`.
pub const DEFAULT_QWEN_CHAT_TEMPLATE: &str = include_str!("default_qwen_chat_template.jinja");

/// Released Qwen4 compatibility template (compact `<think>…</think>`, `<|im_start|>tool`
/// tool turns, effort line). Used for `qwen4`/`qwen4_moe` checkpoints that ship no
/// usable Jinja template; the checkpoint's own template still takes precedence.
pub const DEFAULT_QWEN4_CHAT_TEMPLATE: &str = include_str!("../vendor/qwen4/chat_template.jinja");

/// Upper bound on a chat template's source size. The largest real Qwen templates
/// are a few KB; this rejects pathological repository-controlled input before
/// any parsing or stripping pass runs.
pub const MAX_TEMPLATE_SOURCE_BYTES: usize = 1 << 20;

/// Reads a chat-template source file, returning `Ok(None)` when it is absent.
/// The size bound is checked from the file's metadata *before* reading so a
/// pathological repository-controlled template is rejected without being fully
/// loaded into memory.
fn read_template_source(path: &std::path::Path) -> io::Result<Option<String>> {
    let meta = match std::fs::metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    if meta.len() > MAX_TEMPLATE_SOURCE_BYTES as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "chat template '{}' is {} bytes, over the {} byte limit",
                path.display(),
                meta.len(),
                MAX_TEMPLATE_SOURCE_BYTES
            ),
        ));
    }
    Ok(Some(std::fs::read_to_string(path)?))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ChatToolCall>,
    /// OpenAI `tool_call_id` on `tool`-role messages. Preserved so Qwen4 chat
    /// templates can reorder tool results to match their originating call
    /// (vLLM `_reorder_tool_results`, llama.cpp PR #33626).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatToolCall {
    /// OpenAI tool-call `id`, used by Qwen4 templates to order tool results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub function: ChatFunctionCall,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatFunctionCall {
    pub name: String,
    #[serde(default, deserialize_with = "deserialize_arguments")]
    pub arguments: Map<String, Value>,
}

fn deserialize_arguments<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Map<String, Value>, D::Error> {
    let value = Value::deserialize(deserializer)?;
    let value = if let Value::String(text) = value {
        serde_json::from_str(&text).map_err(serde::de::Error::custom)?
    } else {
        value
    };
    match value {
        Value::Object(map) => Ok(map),
        _ => Err(serde::de::Error::custom(
            "tool arguments must be a JSON object",
        )),
    }
}

pub fn parse_history_tools(value: Option<&Value>) -> Result<Vec<ChatToolCall>, String> {
    let Some(value) = value.filter(|v| !v.is_null()) else {
        return Ok(Vec::new());
    };
    let calls: Vec<ChatToolCall> = serde_json::from_value(value.clone())
        .map_err(|e| format!("invalid assistant tool_calls: {e}"))?;
    for call in &calls {
        if !valid_xml_name(&call.function.name)
            || call
                .function
                .arguments
                .keys()
                .any(|key| !valid_xml_name(key))
        {
            return Err("tool and parameter names must be nonempty and contain no XML delimiters or whitespace".into());
        }
    }
    Ok(calls)
}

fn valid_xml_name(name: &str) -> bool {
    !name.is_empty()
        && !name
            .chars()
            .any(|c| c.is_whitespace() || "<>=/".contains(c))
}

// Transformers overrides Jinja's HTML-escaping tojson with json.dumps, using
// UTF-8, insertion-order keys, and a space after commas and colons.
fn template_json(value: &Value) -> String {
    match value {
        Value::Array(items) => format!(
            "[{}]",
            items
                .iter()
                .map(template_json)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Object(items) => format!(
            "{{{}}}",
            items
                .iter()
                .map(|(key, value)| {
                    format!(
                        "{}: {}",
                        serde_json::to_string(key).unwrap(),
                        template_json(value)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => value.to_string(),
    }
}

fn tojson_filter(value: minijinja::Value, kwargs: Kwargs) -> Result<String, minijinja::Error> {
    let indent: Option<usize> = kwargs.get("indent").ok().flatten();
    let _ensure_ascii: Option<bool> = kwargs.get("ensure_ascii").ok().flatten();
    let _sort_keys: Option<bool> = kwargs.get("sort_keys").ok().flatten();
    let json_val = serde_json::to_value(&value).map_err(|e| {
        minijinja::Error::new(
            minijinja::ErrorKind::InvalidOperation,
            format!("tojson serialization failed: {e}"),
        )
    })?;
    if indent.is_some() {
        serde_json::to_string_pretty(&json_val).map_err(|e| {
            minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                format!("tojson pretty serialization failed: {e}"),
            )
        })
    } else {
        Ok(template_json(&json_val))
    }
}

/// Compiled Jinja2 chat template loaded from a model checkpoint (`chat_template.jinja`
/// or `tokenizer_config.json`), with an embedded Qwen ChatML template as fallback.
#[derive(Clone)]
pub struct ChatTemplate {
    env: Arc<minijinja::Environment<'static>>,
    source_name: String,
    bos_token: String,
    eos_token: String,
    strict_xhigh_effort: bool,
    /// Template uses the Qwen4 effort set `('xhigh', 'high', 'low', 'off')`
    /// (no `medium`/`none`); `render` normalizes onto it.
    qwen4_efforts: bool,
    /// Template uses the Muse Glimmer 1.5 effort set `('low', 'medium', 'high', 'xhigh')`
    /// (no `none`/`off`/`minimal`/`max`); `render` normalizes onto it.
    muse_glimmer_efforts: bool,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate")
            .field("source_name", &self.source_name)
            .field("bos_token", &self.bos_token)
            .field("eos_token", &self.eos_token)
            .finish()
    }
}

impl ChatTemplate {
    /// Returns the shared embedded default Qwen ChatML Jinja2 template.
    pub fn default_qwen() -> Self {
        static DEFAULT: OnceLock<ChatTemplate> = OnceLock::new();
        DEFAULT
            .get_or_init(|| {
                Self::from_source_with_tokens(
                    DEFAULT_QWEN_CHAT_TEMPLATE,
                    "default-qwen",
                    String::new(),
                    "<|im_end|>".to_string(),
                )
                .expect("embedded default Qwen chat template must compile")
            })
            .clone()
    }

    /// Returns the shared embedded default Qwen4 ChatML Jinja2 template.
    pub fn default_qwen4() -> Self {
        static DEFAULT: OnceLock<ChatTemplate> = OnceLock::new();
        DEFAULT
            .get_or_init(|| {
                Self::from_source_with_tokens(
                    DEFAULT_QWEN4_CHAT_TEMPLATE,
                    "default-qwen4",
                    String::new(),
                    "<|im_end|>".to_string(),
                )
                .expect("embedded default Qwen4 chat template must compile")
            })
            .clone()
    }

    /// Whether this template uses the Qwen4 effort set / protocol. True for the
    /// embedded Qwen4 fallback, for checkpoint templates carrying the Qwen4 effort
    /// validation guard, and for any template loaded from a `qwen4*` model
    /// directory (see [`Self::with_qwen4_protocol`]).
    pub fn is_qwen4(&self) -> bool {
        self.qwen4_efforts || self.source_name == "default-qwen4"
    }

    /// Marks this template as following the Qwen4 protocol regardless of how its
    /// effort guard is spelled. `from_model_dir` applies this for every template
    /// source when the checkpoint's `config.json` identifies a Qwen4 model, so
    /// effort clamping and think-block sync no longer depend on a byte-exact
    /// literal in the (repository-controlled) template.
    pub fn with_qwen4_protocol(mut self) -> Self {
        self.qwen4_efforts = true;
        self
    }

    /// Compiles an arbitrary Jinja2 chat template string.
    pub fn from_source(source: &str, name: &str) -> Result<Self, String> {
        Self::from_source_with_tokens(source, name, String::new(), "<|im_end|>".to_string())
    }

    fn from_source_with_tokens(
        source: &str,
        name: &str,
        bos_token: String,
        eos_token: String,
    ) -> Result<Self, String> {
        // Bound the pre-compile source size so the `{% generation %}` strip pass
        // and minijinja's parser operate on bounded repository-controlled input.
        if source.len() > MAX_TEMPLATE_SOURCE_BYTES {
            return Err(format!(
                "chat template '{name}' is {} bytes, over the {} byte limit",
                source.len(),
                MAX_TEMPLATE_SOURCE_BYTES
            ));
        }
        let mut env = minijinja::Environment::new();
        env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        // Bound template recursion and instruction count against pathological chat
        // templates (matches vLLM #50300 / GHSA-4hhp-h66f-j5j7 resource-exhaustion fix).
        env.set_recursion_limit(100);
        env.set_fuel(Some(10_000_000));
        env.add_filter("tojson", tojson_filter);
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    msg,
                ))
            },
        );
        // HF chat templates mark assistant generation spans with
        // `{% generation %}...{% endgeneration %}` (for `return_assistant_tokens_mask`).
        // minijinja has no such block tag, so strip the markers and keep the body;
        // this lets the Qwen4 checkpoint template compile (llama.cpp PR #33626 ships
        // the same template with these blocks).
        let cleaned = strip_generation_blocks(source);
        env.add_template_owned("chat".to_string(), cleaned.clone())
            .map_err(|e| format!("failed to compile chat template '{name}': {e}"))?;
        let strict_xhigh_effort = cleaned.contains("not in ('xhigh', 'medium', 'low')");
        let qwen4_efforts = contains_qwen4_effort_guard(&cleaned);
        let muse_glimmer_efforts = cleaned.contains("Expected one of: low, medium, high, xhigh.")
            || cleaned.contains("{'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}");
        Ok(Self {
            env: Arc::new(env),
            source_name: name.to_string(),
            bos_token,
            eos_token,
            strict_xhigh_effort,
            qwen4_efforts,
            muse_glimmer_efforts,
        })
    }

    /// Loads the chat template from a HuggingFace model directory following `vLLM` precedence:
    /// 1. `chat_template.jinja`
    /// 2. `tokenizer_config.json` -> `chat_template`
    /// 3. Embedded default Qwen ChatML template
    pub fn from_model_dir(model_dir: &std::path::Path) -> Self {
        let tc_path = model_dir.join("tokenizer_config.json");
        let tc_text = match std::fs::read_to_string(&tc_path) {
            Ok(text) => Some(text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => {
                eprintln!("warning: failed to read {}: {e}", tc_path.display());
                None
            }
        };
        if let Some(ref text) = tc_text
            && let Err(e) = serde_json::from_str::<Value>(text)
        {
            eprintln!("warning: malformed {}: {e}", tc_path.display());
        }
        let (bos_token, eos_token) = tc_text.as_deref().map_or_else(
            || (String::new(), "<|im_end|>".to_string()),
            extract_special_tokens_from_tokenizer_config,
        );
        // Every checkpoint-supplied template for a Qwen4 model follows the Qwen4
        // protocol however its guard is spelled; carry that knowledge in so the
        // effort clamp and think-block sync do not depend on a byte-exact literal.
        let mark_qwen4 = |tmpl: Self| {
            if is_qwen4_model_dir(model_dir) {
                tmpl.with_qwen4_protocol()
            } else {
                tmpl
            }
        };

        for (name, source) in checkpoint_template_sources(model_dir, tc_text.as_deref()) {
            match Self::from_source_with_tokens(
                &source,
                &name,
                bos_token.clone(),
                eos_token.clone(),
            ) {
                Ok(tmpl) => return mark_qwen4(tmpl),
                Err(err) => eprintln!(
                    "warning: {err} (from {name}); falling back to the next chat template source"
                ),
            }
        }
        if is_qwen4_model_dir(model_dir) {
            Self::default_qwen4()
        } else {
            Self::default_qwen()
        }
    }

    /// Name of the loaded template source (`chat_template.jinja`, `tokenizer_config.json`, or `default-qwen`).
    pub fn source_name(&self) -> &str {
        &self.source_name
    }

    /// Returns `true` when the model's chat template mandates `<think>` reasoning on chat turns
    /// (e.g. `Ternary-Bonsai-2.5`, whose Jinja template rejects efforts outside `('xhigh', 'medium', 'low')`).
    pub fn requires_thinking(&self) -> bool {
        self.strict_xhigh_effort
    }

    /// Maps an arbitrary canonical `reasoning_effort` onto the `('low', 'medium', 'xhigh')` levels
    /// accepted by mandatory-thinking `strict_xhigh_effort` templates.
    pub fn clamp_mandatory_effort(effort: &str) -> &'static str {
        match effort.to_ascii_lowercase().as_str() {
            "none" | "off" | "minimal" | "low" => "low",
            "medium" => "medium",
            "high" | "xhigh" | "max" => "xhigh",
            _ => "xhigh",
        }
    }

    /// Maps an arbitrary canonical `reasoning_effort` onto the Qwen4 effort set
    /// `('xhigh', 'high', 'low', 'off')`. `none`/`off` disable thinking (`off`),
    /// matching vLLM's `Qwen4Renderer` (`reasoning_effort == "none" -> "off"`).
    /// Unsupported levels clamp to the nearest supported one (`medium -> high`,
    /// `max -> xhigh`, `minimal -> low`) rather than erroring, consistent with
    /// [`Self::clamp_mandatory_effort`]; the Qwen4 Jinja otherwise rejects them.
    pub fn clamp_qwen4_effort(effort: &str) -> &'static str {
        match effort.to_ascii_lowercase().as_str() {
            "none" | "off" => "off",
            "minimal" | "low" => "low",
            "medium" | "high" => "high",
            "xhigh" | "max" => "xhigh",
            _ => "high",
        }
    }

    /// Maps an arbitrary canonical `reasoning_effort` onto the Muse Glimmer 1.5
    /// effort set `('low', 'medium', 'high', 'xhigh')`. Unsupported levels clamp
    /// to the nearest supported level so the checkpoint Jinja guard does not
    /// raise an exception.
    pub fn clamp_muse_glimmer_effort(effort: &str) -> &'static str {
        match effort.to_ascii_lowercase().as_str() {
            "none" | "off" | "minimal" | "low" => "low",
            "medium" => "medium",
            "high" => "high",
            "xhigh" | "max" => "xhigh",
            _ => "xhigh",
        }
    }

    /// Renders `messages` and optional `tools` with arbitrary `chat_template_kwargs`.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&Value>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, String> {
        self.render_value(
            serde_json::to_value(messages).map_err(|e| e.to_string())?,
            tools,
            add_generation_prompt,
            kwargs,
        )
    }

    pub fn render_value(
        &self,
        messages_value: Value,
        tools: Option<&Value>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, String> {
        let mut ctx = kwargs.clone();
        if self.strict_xhigh_effort
            && let Some(Value::String(eff)) = ctx.get_mut("reasoning_effort")
        {
            *eff = Self::clamp_mandatory_effort(eff).to_string();
        }
        // Qwen4 effort set (`xhigh|high|low|off`): normalize before rendering so a
        // checkpoint template (which `raise_exception`s on other levels) and the
        // embedded fallback receive the same supported effort.
        if self.is_qwen4()
            && let Some(Value::String(eff)) = ctx.get_mut("reasoning_effort")
        {
            *eff = Self::clamp_qwen4_effort(eff).to_string();
        }
        // Muse Glimmer 1.5 effort set (`low|medium|high|xhigh`): normalize before
        // rendering so `none`/`off`/`minimal`/`max` do not trip `raise_exception`.
        if self.muse_glimmer_efforts
            && let Some(Value::String(eff)) = ctx.get_mut("reasoning_effort")
        {
            *eff = Self::clamp_muse_glimmer_effort(eff).to_string();
        }
        ctx.insert("messages".into(), messages_value);
        ctx.insert(
            "add_generation_prompt".into(),
            Value::Bool(add_generation_prompt),
        );
        ctx.entry("bos_token".to_string())
            .or_insert_with(|| Value::String(self.bos_token.clone()));
        ctx.entry("eos_token".to_string())
            .or_insert_with(|| Value::String(self.eos_token.clone()));
        if let Some(t) = tools.filter(|v| v.as_array().is_some_and(|a| !a.is_empty())) {
            ctx.insert("tools".into(), t.clone());
        } else {
            ctx.remove("tools");
        }
        let tmpl = self
            .env
            .get_template("chat")
            .map_err(|e| format!("missing compiled chat template: {e}"))?;
        tmpl.render(minijinja::value::Serde(&ctx))
            .map_err(|e| format!("chat template render failed ({}): {e}", self.source_name))
    }
}

/// Whether a checkpoint directory is a Qwen4 (`qwen4` / `qwen4_moe`) model, as
/// opposed to Qwen4Exp (`qwen4_exp`, Qwen3.8-Flash-Next) which keeps the Qwen3.5
/// chat protocol. Reads the raw `model_type` (text body or root) and the
/// `architectures` list; used only to pick the embedded fallback template.
fn is_qwen4_model_dir(model_dir: &std::path::Path) -> bool {
    let Ok(text) = std::fs::read_to_string(model_dir.join("config.json")) else {
        return false;
    };
    let Ok(root) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    let body = root.get("text_config").unwrap_or(&root);
    let kind = body
        .get("model_type")
        .or_else(|| root.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if matches!(
        kind,
        "qwen4" | "qwen4_text" | "qwen4_moe" | "qwen4_moe_text"
    ) {
        return true;
    }
    root.get("architectures")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| {
            arr.iter().any(|a| {
                matches!(
                    a.as_str(),
                    Some(
                        "Qwen4ForCausalLM"
                            | "Qwen4ForConditionalGeneration"
                            | "Qwen4MoeForCausalLM"
                            | "Qwen4MoeForConditionalGeneration"
                    )
                )
            })
        })
}

/// Removes HF `{% generation %}` / `{% endgeneration %}` block markers while
/// preserving the content between them. These tags mark assistant generation
/// spans for `return_assistant_tokens_mask`; minijinja has no equivalent block
/// tag, so they must be stripped for the template to compile. Whitespace control
/// is honored as Jinja would apply it: `{%-` trims whitespace preceding the tag
/// and `-%}` skips whitespace following it. Other tags, expressions, and
/// comments are left untouched. The scan is linear in the template length and
/// templates over [`MAX_TEMPLATE_SOURCE_BYTES`] are rejected upstream.
fn strip_generation_blocks(source: &str) -> String {
    if !source.contains("generation") {
        return source.to_string();
    }
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    while i < source.len() {
        // Jump straight to the next tag opener; remember that no `%}` exists past
        // a failed lookup so an unterminated `{%` is never re-scanned (keeps the
        // scan linear on adversarial repository-controlled templates).
        let Some(rel) = source[i..].find("{%") else {
            out.push_str(&source[i..]);
            break;
        };
        let start = i + rel;
        out.push_str(&source[i..start]);
        let body = &source[start + 2..];
        let Some(rel_end) = body.find("%}") else {
            // Unterminated tag: keep the rest verbatim.
            out.push_str(&source[start..]);
            break;
        };
        let end = start + 2 + rel_end;
        let inner = source[start + 2..end].trim();
        let (trim_before, inner) = inner
            .strip_prefix('-')
            .map_or((false, inner), |rest| (true, rest.trim_start()));
        let (trim_after, inner) = inner
            .strip_suffix('-')
            .map_or((false, inner), |rest| (true, rest.trim_end()));
        if inner == "generation" || inner == "endgeneration" {
            if trim_before {
                out.truncate(out.trim_end().len());
            }
            i = end + 2;
            if trim_after {
                i += source[i..]
                    .chars()
                    .take_while(|c| c.is_whitespace())
                    .map(char::len_utf8)
                    .sum::<usize>();
            }
            continue;
        }
        // Some other tag: copy it through untouched.
        out.push_str(&source[start..end + 2]);
        i = end + 2;
    }
    out
}

fn extract_special_tokens_from_tokenizer_config(json_text: &str) -> (String, String) {
    let Ok(root) = serde_json::from_str::<Value>(json_text) else {
        return (String::new(), "<|im_end|>".to_string());
    };
    let token_str = |key: &str| -> Option<String> {
        let v = root.get(key)?;
        if let Some(s) = v.as_str() {
            return Some(s.to_owned());
        }
        v.get("content").and_then(Value::as_str).map(str::to_owned)
    };
    let bos = token_str("bos_token").unwrap_or_default();
    let eos = token_str("eos_token").unwrap_or_else(|| "<|im_end|>".to_string());
    (bos, eos)
}

/// Formats a list of chat messages into a ChatML prompt string using the embedded default template.
///
/// # Examples
///
/// ```
/// use warp34_host::chatml::{ChatMessage, format_chatml_prompt};
///
/// let messages = vec![ChatMessage {
///     role: "user".into(),
///     content: Some("Hello".into()),
///     reasoning_content: None,
///     tool_calls: Vec::new(),
///     tool_call_id: None,
/// }];
/// let prompt = format_chatml_prompt(&messages, None, false);
/// assert!(prompt.contains("Hello"));
/// ```
pub fn format_chatml_prompt(
    messages: &[ChatMessage],
    tools: Option<&Value>,
    enable_thinking: bool,
) -> String {
    format_chatml_prompt_with_options(messages, tools, enable_thinking, false)
}

pub fn format_chatml_prompt_with_options(
    messages: &[ChatMessage],
    tools: Option<&Value>,
    enable_thinking: bool,
    preserve_thinking: bool,
) -> String {
    let mut kwargs = Map::new();
    kwargs.insert("enable_thinking".into(), Value::Bool(enable_thinking));
    kwargs.insert("preserve_thinking".into(), Value::Bool(preserve_thinking));
    match ChatTemplate::default_qwen().render(messages, tools, true, &kwargs) {
        Ok(rendered) => rendered,
        Err(err) => {
            eprintln!("warning: default chat template render failed: {err}");
            let mut fallback = String::new();
            for m in messages {
                fallback.push_str("<|im_start|>");
                fallback.push_str(&m.role);
                fallback.push('\n');
                if let Some(c) = m.content.as_deref() {
                    fallback.push_str(c.trim());
                }
                fallback.push_str("<|im_end|>\n");
            }
            fallback.push_str("<|im_start|>assistant\n");
            if enable_thinking {
                fallback.push_str("<think>\n");
            } else {
                fallback.push_str("<think>\n\n</think>\n\n");
            }
            fallback
        }
    }
}

/// Inspects a checkpoint directory's `chat_template.jinja` (falling back to
/// `tokenizer_config.json` `chat_template`) to determine whether the model's
/// Jinja chat template defaults `preserve_thinking` / `_preserve_thinking` to `true`
/// (e.g. `Qwen3.8` and `qwen3.8-froggeric-v22.5` templates) or `false` (official `Qwen3.5` / `Qwen3.6`).
/// Checkpoint-supplied chat-template sources for `model_dir`, in precedence order:
/// root `chat_template.jinja`, root `tokenizer_config.json` (`chat_template`),
/// then the Qwen4 `tokenizer-compat/` equivalents. `root_tokenizer_config` is the
/// already-read root config text (avoiding a re-read). Unreadable or oversized
/// files are skipped with a warning; absent files are skipped silently. This is
/// the single source of truth for template probe order, shared by
/// [`ChatTemplate::from_model_dir`] and [`detect_default_preserve_thinking`].
fn checkpoint_template_sources(
    model_dir: &std::path::Path,
    root_tokenizer_config: Option<&str>,
) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let push_file = |out: &mut Vec<(String, String)>, rel: &str| {
        let path = model_dir.join(rel);
        match read_template_source(&path) {
            Ok(Some(text)) => {
                let source = if rel.ends_with(".jinja") {
                    Some(text)
                } else {
                    extract_chat_template_from_tokenizer_config(&text)
                };
                if let Some(source) = source {
                    out.push((rel.to_string(), source));
                }
            }
            Ok(None) => {}
            Err(err) => eprintln!("warning: {err}; skipping {rel}"),
        }
    };
    push_file(&mut out, "chat_template.jinja");
    if let Some(source) =
        root_tokenizer_config.and_then(extract_chat_template_from_tokenizer_config)
    {
        out.push(("tokenizer_config.json".to_string(), source));
    }
    // Qwen4 repositories keep the HF-compatible tokenizer artifacts under
    // `tokenizer-compat/`; a checkpoint template stored there must still win over
    // the embedded fallback.
    push_file(&mut out, "tokenizer-compat/chat_template.jinja");
    push_file(&mut out, "tokenizer-compat/tokenizer_config.json");
    out
}

/// Whether the checkpoint's chat template preserves prior-turn reasoning by
/// default, probing every checkpoint template source in precedence order
/// (root `chat_template.jinja`, root `tokenizer_config.json`, `tokenizer-compat/`).
pub fn detect_default_preserve_thinking(model_dir: &std::path::Path) -> bool {
    let root_tc = std::fs::read_to_string(model_dir.join("tokenizer_config.json")).ok();
    let sources = checkpoint_template_sources(model_dir, root_tc.as_deref());
    detect_preserve_thinking_from_template(sources.first().map_or("", |(_, s)| s))
}

fn extract_chat_template_from_tokenizer_config(json_text: &str) -> Option<String> {
    let root = serde_json::from_str::<serde_json::Value>(json_text).ok()?;
    let ct = root.get("chat_template")?;
    if let Some(s) = ct.as_str() {
        return Some(s.to_owned());
    }
    let arr = ct.as_array()?;
    arr.iter()
        .find(|item| item.get("name").and_then(|n| n.as_str()) == Some("default"))
        .or_else(|| arr.first())
        .and_then(|item| item.get("template").and_then(|t| t.as_str()))
        .map(str::to_owned)
}

/// Whether a template carries the Qwen4 reasoning-effort validation guard
/// (`reasoning_effort not in ('xhigh', 'high', 'low', 'off')`). Matching is
/// tolerant of whitespace, quote style, and tuple ordering so a checkpoint
/// template is recognized however it is formatted.
fn contains_qwen4_effort_guard(template: &str) -> bool {
    // Drop all whitespace and lowercase; keep quotes so the tuple is still a
    // distinct token sequence.
    let compact: String = template
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();
    let Some(pos) = compact.find("notin(") else {
        return false;
    };
    let rest = &compact[pos + "notin(".len()..];
    let Some(end) = rest.find(')') else {
        return false;
    };
    let mut levels: Vec<&str> = rest[..end]
        .split(',')
        .map(|item| item.trim_matches(|c| c == '\'' || c == '"'))
        .collect();
    levels.sort_unstable();
    levels == ["high", "low", "off", "xhigh"]
}

pub fn detect_preserve_thinking_from_template(template: &str) -> bool {
    let norm = template
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    let compact: String = norm.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    compact.contains("_preserve_thinking=true")
        || compact.contains("preserve_thinking|default(true)")
        || norm.contains("preserve_thinking is undefined or ")
        || (norm.contains("preserve_thinking is undefined")
            && compact.contains("setpreserve_thinking=true"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen4_msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    // Think tags built via concat! so the exact bytes are unambiguous.
    const TS: &str = concat!("<", "think", ">");
    const TE: &str = concat!("<", "/think", ">");

    #[test]
    fn test_qwen4_generation_prompt_thinking_on_off() {
        let tmpl = ChatTemplate::default_qwen4();
        let msgs = vec![qwen4_msg("user", "Hi")];
        let mut kw = Map::new();
        kw.insert("enable_thinking".into(), Value::Bool(true));
        let on = tmpl.render(&msgs, None, true, &kw).unwrap();
        assert!(
            on.ends_with(&format!("<|im_start|>assistant\n{TS}")),
            "on: {on}"
        );
        assert!(on.contains("Reasoning effort is set to high."), "on: {on}");

        let mut kw_off = Map::new();
        kw_off.insert("enable_thinking".into(), Value::Bool(false));
        let off = tmpl.render(&msgs, None, true, &kw_off).unwrap();
        assert!(
            off.ends_with(&format!("<|im_start|>assistant\n{TS}{TE}")),
            "off: {off}"
        );
        assert!(
            off.contains("Reasoning effort is set to off."),
            "off: {off}"
        );
    }

    #[test]
    fn test_qwen4_compact_think_and_tool_role() {
        let tmpl = ChatTemplate::default_qwen4();
        let mut assistant = qwen4_msg("assistant", "Hello!");
        assistant.reasoning_content = Some("I'm thinking".into());
        let mut tool = qwen4_msg("tool", "42");
        tool.tool_call_id = Some("call_1".into());
        let msgs = vec![qwen4_msg("user", "Hi"), assistant, tool];
        let mut kw = Map::new();
        kw.insert("enable_thinking".into(), Value::Bool(true));
        let out = tmpl.render(&msgs, None, true, &kw).unwrap();
        // compact think: no separators between hardt/reasoning/answer/content
        assert!(
            out.contains(&format!(
                "<|im_start|>assistant\n{TS}I'm thinking{TE}Hello!"
            )),
            "out: {out}"
        );
        // tool results are their own turn
        assert!(
            out.contains("<|im_start|>tool\n42\n<|im_end|>"),
            "out: {out}"
        );
    }

    #[test]
    fn test_qwen4_effort_clamp_matches_table_for_checkpoint_and_fallback() {
        // Single source of truth: the Rust clamp must be applied for both a
        // checkpoint template carrying the Qwen4 effort guard and the embedded
        // fallback, so they render identical effort lines for any accepted effort.
        for (req, expected) in [
            ("none", "off"),
            ("off", "off"),
            ("minimal", "low"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", "xhigh"),
        ] {
            assert_eq!(
                ChatTemplate::clamp_qwen4_effort(req),
                expected,
                "clamp {req}"
            );
            let mut kw = Map::new();
            kw.insert("enable_thinking".into(), Value::Bool(expected != "off"));
            kw.insert("reasoning_effort".into(), Value::String(req.into()));
            let msgs = vec![qwen4_msg("user", "Hi")];
            let line = format!("Reasoning effort is set to {expected}.");
            let fallback = ChatTemplate::default_qwen4()
                .render(&msgs, None, true, &kw)
                .unwrap();
            assert!(fallback.contains(&line), "fallback {req}: {fallback}");
            assert!(ChatTemplate::default_qwen4().is_qwen4(),);
            // A checkpoint template with the Qwen4 guard would `raise_exception` on
            // an un-clamped effort; the pre-render clamp keeps it valid.
            let guard = "{%- if reasoning_effort is defined and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{{- raise_exception('bad effort') }}%}{%- endif -%}";
            let ckpt = format!(
                "{guard}<|im_start|>system\nReasoning effort is set to {{{{ reasoning_effort | default('high') }}}}."
            );
            let tmpl = ChatTemplate::from_source(&ckpt, "ckpt-qwen4").unwrap();
            assert!(tmpl.is_qwen4(), "guard template must be detected as Qwen4");
            let out = tmpl.render(&msgs, None, false, &kw).unwrap();
            assert!(out.contains(&line), "checkpoint {req}: {out}");
        }
    }

    #[test]
    fn test_qwen4_preserve_thinking_default_true_and_last_turn_scoping() {
        // Two user turns; the assistant of turn 1 carries reasoning. With the
        // default (preserve_thinking=true) it is kept; with
        // preserve_thinking=false only reasoning on/after the last user turn
        // survives. This is independent of `thinking`: the current turn's own
        // reasoning is kept even when thinking is off.
        let mut turn1 = qwen4_msg("assistant", "A1");
        turn1.reasoning_content = Some("OLD_REASONING".into());
        let msgs = vec![qwen4_msg("user", "Q1"), turn1, qwen4_msg("user", "Q2")];
        let tmpl = ChatTemplate::default_qwen4();

        let mut kw = Map::new();
        kw.insert("enable_thinking".into(), Value::Bool(true));
        let default_out = tmpl.render(&msgs, None, true, &kw).unwrap();
        assert!(
            default_out.contains("OLD_REASONING"),
            "default preserve: {default_out}"
        );

        let mut kw_off = Map::new();
        kw_off.insert("enable_thinking".into(), Value::Bool(true));
        kw_off.insert("preserve_thinking".into(), Value::Bool(false));
        let scoped = tmpl.render(&msgs, None, true, &kw_off).unwrap();
        assert!(
            !scoped.contains("OLD_REASONING"),
            "pre-last-turn reasoning must be dropped: {scoped}"
        );
        // The think block is still rendered (empty) so history stays well-formed.
        assert!(scoped.contains(&format!("{TS}{TE}A1")), "scoped: {scoped}");

        // Thinking off + preserve_thinking=false: the *current* turn's reasoning is
        // still kept (it is on/after the last user turn).
        let mut cur = qwen4_msg("assistant", "A2");
        cur.reasoning_content = Some("CUR_REASONING".into());
        let msgs2 = vec![qwen4_msg("user", "Q"), cur];
        let mut kw_cur = Map::new();
        kw_cur.insert("enable_thinking".into(), Value::Bool(false));
        kw_cur.insert("preserve_thinking".into(), Value::Bool(false));
        let out = tmpl.render(&msgs2, None, true, &kw_cur).unwrap();
        assert!(
            out.contains(&format!("{TS}CUR_REASONING{TE}A2")),
            "current-turn reasoning must survive: {out}"
        );
    }

    #[test]
    fn test_qwen4_effort_turn_precedes_caller_system_turn() {
        let tmpl = ChatTemplate::default_qwen4();
        // No caller system message: exactly one leading system turn with the effort line.
        let out = tmpl
            .render(&[qwen4_msg("user", "Hi")], None, true, &Map::new())
            .unwrap();
        assert_eq!(out.matches("<|im_start|>system").count(), 1, "{out}");
        assert!(
            out.starts_with("<|im_start|>system\nReasoning effort is set to high."),
            "{out}"
        );

        // The reference opens a separate turn for the caller's instructions.
        let msgs = vec![qwen4_msg("system", "Be terse."), qwen4_msg("user", "Hi")];
        let out = tmpl.render(&msgs, None, true, &Map::new()).unwrap();
        assert_eq!(out.matches("<|im_start|>system").count(), 2, "{out}");
        assert!(
            out.starts_with("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe terse.<|im_end|>\n<|im_start|>user"),
            "{out}"
        );
    }

    #[test]
    fn test_qwen4_tool_call_arguments_use_json_for_non_strings() {
        let tmpl = ChatTemplate::default_qwen4();
        let mut assistant = qwen4_msg("assistant", "");
        let mut args = Map::new();
        args.insert("s".into(), Value::String("x".into()));
        args.insert("n".into(), Value::Null);
        args.insert("b".into(), Value::Bool(false));
        args.insert("i".into(), serde_json::json!(7));
        assistant.tool_calls = vec![ChatToolCall {
            id: Some("c".into()),
            function: ChatFunctionCall {
                name: "f".into(),
                arguments: args,
            },
        }];
        let msgs = vec![qwen4_msg("user", "Hi"), assistant];
        let out = tmpl.render(&msgs, None, false, &Map::new()).unwrap();
        assert!(out.contains("<parameter=s>\nx\n</parameter>"), "{out}");
        assert!(
            out.contains("<parameter=n>\nnull\n</parameter>"),
            "null must be JSON, not 'none': {out}"
        );
        assert!(out.contains("<parameter=b>\nfalse\n</parameter>"), "{out}");
        assert!(out.contains("<parameter=i>\n7\n</parameter>"), "{out}");
    }

    #[test]
    fn test_qwen4_effort_only_checkpoint_template_closes_think_when_thinking_off() {
        // Regression for the one-directional thinking/effort sync: a checkpoint
        // template that decides the think block from `reasoning_effort` alone
        // must render a *closed* block when thinking is off and the resolver has
        // dropped the conflicting effort. The server injects `off` in that case;
        // this locks the template-side contract the server relies on.
        let ckpt = concat!(
            "{%- if reasoning_effort is defined and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}",
            "{{- raise_exception('bad effort') }}%}{%- endif -%}",
            "{%- set eff = reasoning_effort | default('high') -%}",
            "<|im_start|>system\nReasoning effort is set to {{ eff }}.<|im_end|>\n",
            "{%- if add_generation_prompt %}<|im_start|>assistant\n<",
            "think>",
            "{%- if eff == 'off' %}</",
            "think>",
            "{%- endif -%}{%- endif %}"
        );
        let tmpl = ChatTemplate::from_source(ckpt, "effort-only").unwrap();
        assert!(
            tmpl.is_qwen4(),
            "guard literal must mark the template Qwen4"
        );
        let msgs = vec![qwen4_msg("user", "Hi")];

        // Server-side contract: thinking off + no effort -> server injects `off`.
        let mut kw = Map::new();
        kw.insert("enable_thinking".into(), Value::Bool(false));
        kw.insert("reasoning_effort".into(), Value::String("off".into()));
        let out = tmpl.render(&msgs, None, true, &kw).unwrap();
        assert!(
            out.ends_with(&format!("<|im_start|>assistant\n{TS}{TE}")),
            "off: {out}"
        );

        // And the counter-case that motivated the fix: without the injected `off`,
        // this template would default to `high` and leave the block open.
        let mut kw_leak = Map::new();
        kw_leak.insert("enable_thinking".into(), Value::Bool(false));
        let leak = tmpl.render(&msgs, None, true, &kw_leak).unwrap();
        assert!(
            leak.ends_with(&format!("<|im_start|>assistant\n{TS}")),
            "counter-case: {leak}"
        );
    }

    #[test]
    fn test_qwen4_effort_guard_detection_is_format_tolerant() {
        // Canonical form and common reformattings must all be detected.
        for tmpl in [
            "{% if reasoning_effort not in ('xhigh', 'high', 'low', 'off') %}{% endif %}",
            "{%- if reasoning_effort not in ('xhigh','high','low','off') -%}{%- endif -%}",
            "{% if reasoning_effort not in (\"xhigh\", \"low\", \"high\", \"off\") %}{% endif %}",
            "{% if reasoning_effort\n  not in ( 'off', 'low', 'high', 'xhigh' ) %}{% endif %}",
        ] {
            assert!(contains_qwen4_effort_guard(tmpl), "must detect: {tmpl}");
        }
        // Different level sets are not the Qwen4 guard.
        for tmpl in [
            "{% if reasoning_effort not in ('xhigh', 'medium', 'low') %}{% endif %}",
            "{% if reasoning_effort not in ('low', 'medium', 'high') %}{% endif %}",
            "{% if reasoning_effort not in ('xhigh', 'high', 'low') %}{% endif %}",
            "no guard here",
        ] {
            assert!(
                !contains_qwen4_effort_guard(tmpl),
                "must not detect: {tmpl}"
            );
        }
    }

    #[test]
    fn test_qwen4_model_dir_marks_checkpoint_template_regardless_of_guard_spelling() {
        // A Qwen4 checkpoint whose template spells the guard differently (or omits
        // it entirely) must still get the Qwen4 effort clamp, via the model-dir signal.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "qwen4_moe"}"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("chat_template.jinja"),
            "EFF:{{ reasoning_effort | default('unset') }}",
        )
        .unwrap();
        let tmpl = ChatTemplate::from_model_dir(dir.path());
        assert_eq!(tmpl.source_name(), "chat_template.jinja");
        assert!(
            tmpl.is_qwen4(),
            "model-dir knowledge must mark the template Qwen4"
        );
        // `medium` is not in the Qwen4 set: the clamp must normalize it to `high`.
        let mut kw = Map::new();
        kw.insert("enable_thinking".into(), Value::Bool(true));
        kw.insert("reasoning_effort".into(), Value::String("medium".into()));
        let out = tmpl
            .render(&[qwen4_msg("user", "Hi")], None, false, &kw)
            .unwrap();
        assert_eq!(out, "EFF:high");

        // A non-Qwen4 model dir leaves the same template un-clamped.
        let other = tempfile::tempdir().unwrap();
        std::fs::write(
            other.path().join("config.json"),
            r#"{"model_type": "qwen3_5"}"#,
        )
        .unwrap();
        std::fs::write(
            other.path().join("chat_template.jinja"),
            "EFF:{{ reasoning_effort | default('unset') }}",
        )
        .unwrap();
        let tmpl = ChatTemplate::from_model_dir(other.path());
        assert!(!tmpl.is_qwen4());
        let out = tmpl
            .render(&[qwen4_msg("user", "Hi")], None, false, &kw)
            .unwrap();
        assert_eq!(out, "EFF:medium");
    }

    #[test]
    fn test_qwen4_effort_clamp_none_to_off() {
        let tmpl = ChatTemplate::default_qwen4();
        assert!(tmpl.is_qwen4());
        let msgs = vec![qwen4_msg("user", "Hi")];
        // reasoning_effort=none with enable_thinking=false must render 'off', not error
        let mut kw = Map::new();
        kw.insert("enable_thinking".into(), Value::Bool(false));
        kw.insert("reasoning_effort".into(), Value::String("none".into()));
        let out = tmpl.render(&msgs, None, true, &kw).unwrap();
        assert!(
            out.contains("Reasoning effort is set to off."),
            "out: {out}"
        );
        // medium clamps to high (Qwen4 has no medium)
        let mut kw_med = Map::new();
        kw_med.insert("enable_thinking".into(), Value::Bool(true));
        kw_med.insert("reasoning_effort".into(), Value::String("medium".into()));
        let med = tmpl.render(&msgs, None, true, &kw_med).unwrap();
        assert!(
            med.contains("Reasoning effort is set to high."),
            "med: {med}"
        );
    }

    #[test]
    fn test_qwen4_tool_result_reorder() {
        let tmpl = ChatTemplate::default_qwen4();
        // assistant issues two calls (id a then b); tool results arrive b then a.
        let mut assistant = qwen4_msg("assistant", "");
        assistant.tool_calls = vec![
            ChatToolCall {
                id: Some("a".into()),
                function: ChatFunctionCall {
                    name: "f".into(),
                    arguments: Map::new(),
                },
            },
            ChatToolCall {
                id: Some("b".into()),
                function: ChatFunctionCall {
                    name: "g".into(),
                    arguments: Map::new(),
                },
            },
        ];
        let mut tb = qwen4_msg("tool", "RESULT_B");
        tb.tool_call_id = Some("b".into());
        let mut ta = qwen4_msg("tool", "RESULT_A");
        ta.tool_call_id = Some("a".into());
        let msgs = vec![qwen4_msg("user", "Hi"), assistant, tb, ta];
        let mut kw = Map::new();
        kw.insert("enable_thinking".into(), Value::Bool(true));
        let out = tmpl.render(&msgs, None, true, &kw).unwrap();
        let pa = out.find("RESULT_A").expect("RESULT_A present");
        let pb = out.find("RESULT_B").expect("RESULT_B present");
        assert!(
            pa < pb,
            "tool results must be reordered to call order (a before b): {out}"
        );
    }

    #[test]
    fn test_strip_generation_blocks() {
        let src = "A{% generation %}B{%- endgeneration -%}C{% if x %}D{% endif %}";
        assert_eq!(strip_generation_blocks(src), "ABC{% if x %}D{% endif %}");
        // no generation tags -> unchanged
        assert_eq!(strip_generation_blocks("plain {{ x }}"), "plain {{ x }}");
        // Whitespace control is honored exactly as Jinja would: `{%-` trims the
        // preceding whitespace, `-%}` skips the following whitespace.
        assert_eq!(
            strip_generation_blocks("A \n{%- generation %}B{% endgeneration -%}\n C"),
            "ABC"
        );
        assert_eq!(strip_generation_blocks("A {%- endgeneration %} B"), "A B");
        assert_eq!(strip_generation_blocks("A {% endgeneration -%} B"), "A B");
        assert_eq!(strip_generation_blocks("A {% endgeneration %} B"), "A  B");
        // Only the adjacent whitespace is touched: text before a non-trimming
        // `{% generation %}` and after a plain `%}` is kept verbatim.
        assert_eq!(
            strip_generation_blocks("A {% generation %} B {% endgeneration %} C"),
            "A  B  C"
        );
        // Unterminated / non-generation tags are copied through verbatim.
        assert_eq!(strip_generation_blocks("x{% generation"), "x{% generation");
        assert_eq!(
            strip_generation_blocks("{% if generation %}k{% endif %}"),
            "{% if generation %}k{% endif %}"
        );
    }

    #[test]
    fn test_strip_generation_blocks_is_linear_on_unterminated_tags() {
        // Many `{%` with no `%}` anywhere: must complete quickly (no rescans).
        let adversarial = "{%x".repeat(200_000);
        let out = strip_generation_blocks(&adversarial);
        assert_eq!(out, adversarial);
    }

    #[test]
    fn test_oversized_template_source_is_rejected() {
        let huge = "x".repeat(MAX_TEMPLATE_SOURCE_BYTES + 1);
        let err = ChatTemplate::from_source(&huge, "huge").unwrap_err();
        assert!(err.contains("over the"), "{err}");

        // The bound is enforced from file metadata before the file is read.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chat_template.jinja");
        std::fs::File::create(&path)
            .unwrap()
            .set_len(MAX_TEMPLATE_SOURCE_BYTES as u64 + 1)
            .unwrap();
        let err = read_template_source(&path).unwrap_err();
        assert!(err.to_string().contains("over the"), "{err}");
        assert_eq!(
            read_template_source(&dir.path().join("missing")).unwrap(),
            None
        );
        std::fs::write(&path, "{{ messages }}").unwrap();
        assert_eq!(
            read_template_source(&path).unwrap().unwrap(),
            "{{ messages }}"
        );
    }

    #[test]
    fn test_qwen4_checkpoint_template_with_generation_blocks_compiles() {
        // A minimal Qwen4-style template carrying {% generation %} blocks must compile.
        let src =
            format!("{{%- if add_generation_prompt %}}<|im_start|>assistant\n{TS}{{%- endif %}}");
        let with_gen = format!("{{% generation %}}{src}{{% endgeneration %}}");
        let tmpl = ChatTemplate::from_source(&with_gen, "gen-test").unwrap();
        let msgs = vec![qwen4_msg("user", "Hi")];
        let out = tmpl.render(&msgs, None, true, &Map::new()).unwrap();
        assert_eq!(out, format!("<|im_start|>assistant\n{TS}"));
    }

    #[test]
    fn test_chatml_user_and_assistant_formatting() {
        let messages = vec![
            ChatMessage {
                role: "user".into(),
                content: Some("What is the capital of France?".into()),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some("The capital of France is Paris.".into()),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
        ];

        let prompt = format_chatml_prompt(&messages, None, false);
        assert!(prompt.contains("<|im_start|>user\nWhat is the capital of France?<|im_end|>\n"));
        assert!(prompt.contains("<|im_start|>assistant\n<think>\n\n</think>\n\nThe capital of France is Paris.<|im_end|>\n"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn test_chatml_thinking_enabled_vs_disabled() {
        let messages = vec![ChatMessage {
            role: "user".into(),
            content: Some("Hello".into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }];

        // Thinking enabled: leaves open `<think>\n` tag for assistant to fill
        let p_enabled = format_chatml_prompt(&messages, None, true);
        assert!(p_enabled.ends_with("<|im_start|>assistant\n<think>\n"));

        // Thinking disabled: emits closed `<think>\n\n</think>\n\n`
        let p_disabled = format_chatml_prompt(&messages, None, false);
        assert!(p_disabled.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn test_chatml_reasoning_stripping_and_preservation() {
        let messages = vec![
            ChatMessage {
                role: "user".into(),
                content: Some("Question 1".into()),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some("Answer 1".into()),
                reasoning_content: Some("Old private reasoning that should be stripped".into()),
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some("Question 2".into()),
                reasoning_content: None,
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some("Answer 2".into()),
                reasoning_content: Some("Current turn reasoning".into()),
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
        ];

        // Default: strips older reasoning
        let p_default = format_chatml_prompt_with_options(&messages, None, true, false);
        assert!(!p_default.contains("Old private reasoning that should be stripped"));
        assert!(p_default.contains("Current turn reasoning"));

        // Preserve thinking: retains all reasoning
        let p_preserved = format_chatml_prompt_with_options(&messages, None, true, true);
        assert!(p_preserved.contains("Old private reasoning that should be stripped"));
        assert!(p_preserved.contains("Current turn reasoning"));
    }

    #[test]
    fn test_chatml_tool_calls_and_instructions() {
        let tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "lookup_stock",
                "description": "Look up stock ticker",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ticker": {"type": "string"}
                    },
                    "required": ["ticker"]
                }
            }
        }]);

        let messages = vec![ChatMessage {
            role: "user".into(),
            content: Some("What is AAPL stock?".into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }];

        let prompt = format_chatml_prompt(&messages, Some(&tools), false);
        assert!(prompt.contains("# Tools"));
        assert!(prompt.contains("lookup_stock"));
        assert!(prompt.contains(
            "If you choose to call a function ONLY reply in the following format with NO suffix:"
        ));
    }

    #[test]
    fn test_parse_history_tools_validation() {
        // Valid tool call
        let valid_json = serde_json::json!([{
            "function": {
                "name": "search",
                "arguments": {"query": "rust"}
            }
        }]);
        let parsed = parse_history_tools(Some(&valid_json)).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].function.name, "search");

        // Invalid tool call with XML delimiter in function name
        let invalid_json = serde_json::json!([{
            "function": {
                "name": "bad<tag>",
                "arguments": {}
            }
        }]);
        assert!(parse_history_tools(Some(&invalid_json)).is_err());
    }

    #[test]
    fn test_detect_preserve_thinking_from_template_variants() {
        // Official Qwen3.5 (no preserve_thinking flag) -> false
        assert!(!detect_preserve_thinking_from_template(
            "{%- if loop.index0 > ns.last_query_index %}"
        ));
        // Official Qwen3.6 (explicitly requires preserve_thinking is defined and true) -> false
        assert!(!detect_preserve_thinking_from_template(
            "{%- if (preserve_thinking is defined and preserve_thinking is true) or (loop.index0 > ns.last_query_index) %}"
        ));
        // Qwen3.8 standard template -> true
        assert!(detect_preserve_thinking_from_template(
            "{%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}"
        ));
        // froggeric v22.5 template -> true
        assert!(detect_preserve_thinking_from_template(
            "{%- if preserve_reasoning is defined %}{%- set _preserve_thinking = preserve_reasoning %}{%- else %}{%- set _preserve_thinking = true %}{%- endif %}"
        ));
        // default(true) filter template (including uppercase True / tight spacing) -> true
        assert!(detect_preserve_thinking_from_template(
            "{%- set preserve_thinking = preserve_thinking | default(true) %}"
        ));
        assert!(detect_preserve_thinking_from_template(
            "{%- set preserve_thinking=preserve_thinking|default( True ) %}"
        ));
        // Explicit undefined -> false guard must NOT false-positive -> false
        assert!(!detect_preserve_thinking_from_template(
            "{%- if preserve_thinking is undefined %}{%- set preserve_thinking = false %}{%- endif %}"
        ));
        // Modern list-form `chat_template` in `tokenizer_config.json`
        let list_cfg = r#"{"chat_template":[{"name":"tool_use","template":"x"},{"name":"default","template":"{%- set _preserve_thinking = true %}"}]}"#;
        let extracted = extract_chat_template_from_tokenizer_config(list_cfg).unwrap();
        assert!(detect_preserve_thinking_from_template(&extracted));
    }

    #[test]
    fn test_multi_turn_tool_trajectory_roundtrip_prefix_parity() {
        use crate::parser::Qwen3Parser;
        use serde_json::json;

        let tools_vec = vec![json!({
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"}
                    },
                    "required": ["command"]
                }
            }
        })];
        let tools_val = json!(tools_vec);

        let mut history = vec![
            ChatMessage {
                role: "system".into(),
                content: Some("You are a coding agent.".into()),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some("Check the Node version and list files.".into()),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
            },
        ];

        let prompt_t1 = format_chatml_prompt_with_options(&history, Some(&tools_val), true, true);
        let raw_assistant_t1 = "Let me check the environment first.\n</think>\n\n<tool_call>\n<function=bash>\n<parameter=command>\nnode --version && ls -la\n</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>";

        // Parse via streaming chunks with native tool schema enabled.
        let mut parser = Qwen3Parser::with_tools(true, &tools_vec).unwrap();
        let mut streamed_reasoning = String::new();
        let mut streamed_content = String::new();
        let mut streamed_calls = Vec::new();
        for chunk in [
            "Let me check ",
            "the environment first.\n</think>",
            "\n\n",
            "<tool_call>\n<function=bash>\n<parameter=command>\nnode --version && ls -la\n</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>",
        ] {
            let d = parser.push_str(chunk);
            if let Some(r) = d.reasoning_delta {
                streamed_reasoning.push_str(&r);
            }
            if let Some(c) = d.content_delta {
                streamed_content.push_str(&c);
            }
            streamed_calls.extend(d.completed_tool_calls);
        }
        let (df, turn) = parser.finish();
        if let Some(r) = df.reasoning_delta {
            streamed_reasoning.push_str(&r);
        }
        if let Some(c) = df.content_delta {
            streamed_content.push_str(&c);
        }
        streamed_calls.extend(df.completed_tool_calls);

        assert!(
            streamed_content.is_empty(),
            "no spurious content delta allowed: {streamed_content:?}"
        );
        assert_eq!(turn.content, None);
        assert_eq!(streamed_calls.len(), 1);

        let tool_calls_json = serde_json::to_value(&streamed_calls).unwrap();
        let history_calls = parse_history_tools(Some(&tool_calls_json)).unwrap();
        history.push(ChatMessage {
            role: "assistant".into(),
            content: (!streamed_content.is_empty()).then_some(streamed_content),
            reasoning_content: Some(streamed_reasoning),
            tool_calls: history_calls,
            tool_call_id: None,
        });
        history.push(ChatMessage {
            role: "tool".into(),
            content: Some("v24.9.0\ntotal 0".into()),
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
        });

        let prompt_t2 = format_chatml_prompt_with_options(&history, Some(&tools_val), true, true);
        let expected_prefix = format!("{prompt_t1}{raw_assistant_t1}<|im_end|>\n");
        assert!(
            prompt_t2.starts_with(&expected_prefix),
            "Turn 2 prompt must start with exact Turn 1 prompt + output prefix!\nprompt_t2:\n{prompt_t2}\nexpected_prefix:\n{expected_prefix}"
        );
    }

    #[test]
    fn test_chat_template_reasoning_effort_and_model_dir_precedence() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some("Be helpful.".into()),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some("Hi".into()),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
            },
        ];
        let tmpl = ChatTemplate::default_qwen();

        let mut kw_low = Map::new();
        kw_low.insert("reasoning_effort".into(), Value::String("low".into()));
        let p_low = tmpl.render(&msgs, None, true, &kw_low).unwrap();
        assert!(p_low.contains("Reasoning effort is set to low."));
        assert!(p_low.ends_with("<|im_start|>assistant\n<think>\n"));

        let mut kw_high = Map::new();
        kw_high.insert("reasoning_effort".into(), Value::String("high".into()));
        let p_high = tmpl.render(&msgs, None, true, &kw_high).unwrap();
        assert!(p_high.contains("Reasoning effort is set to xhigh."));
        assert!(p_high.ends_with("<|im_start|>assistant\n<think>\n"));

        let mut kw_med = Map::new();
        kw_med.insert("reasoning_effort".into(), Value::String("medium".into()));
        let p_med = tmpl.render(&msgs, None, true, &kw_med).unwrap();
        assert!(!p_med.contains("Reasoning effort is set to"));
        assert!(p_med.ends_with("<|im_start|>assistant\n<think>\n"));

        let mut kw_none = Map::new();
        kw_none.insert("reasoning_effort".into(), Value::String("none".into()));
        let p_none = tmpl.render(&msgs, None, true, &kw_none).unwrap();
        assert!(p_none.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        // Precedence: chat_template.jinja > tokenizer_config.json > default-qwen
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            ChatTemplate::from_model_dir(dir.path()).source_name(),
            "default-qwen"
        );

        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"chat_template": "TC:{{ messages[0].content }}:{{ reasoning_effort | default('unset') }}"}"#,
        )
        .unwrap();
        let tc_tmpl = ChatTemplate::from_model_dir(dir.path());
        assert_eq!(tc_tmpl.source_name(), "tokenizer_config.json");
        assert_eq!(
            tc_tmpl.render(&msgs, None, true, &kw_low).unwrap(),
            "TC:Be helpful.:low"
        );

        std::fs::write(
            dir.path().join("chat_template.jinja"),
            "JINJA:{{ messages[1].content }}:{{ reasoning_effort | default('unset') }}",
        )
        .unwrap();
        let j_tmpl = ChatTemplate::from_model_dir(dir.path());
        assert_eq!(j_tmpl.source_name(), "chat_template.jinja");
        assert_eq!(
            j_tmpl.render(&msgs, None, true, &kw_high).unwrap(),
            "JINJA:Hi:high"
        );

        // Qwen4 layout: with no root template artifacts, `tokenizer-compat/`
        // supplies the checkpoint template before any embedded fallback.
        let q4 = tempfile::tempdir().unwrap();
        std::fs::write(
            q4.path().join("config.json"),
            r#"{"model_type": "qwen4_moe"}"#,
        )
        .unwrap();
        // No template anywhere -> the Qwen4 embedded fallback is selected.
        let q4_tmpl = ChatTemplate::from_model_dir(q4.path());
        assert_eq!(q4_tmpl.source_name(), "default-qwen4");
        assert!(q4_tmpl.is_qwen4());

        let compat = q4.path().join("tokenizer-compat");
        std::fs::create_dir(&compat).unwrap();
        std::fs::write(
            compat.join("tokenizer_config.json"),
            r#"{"chat_template": "COMPAT-TC:{{ messages[0].content }}"}"#,
        )
        .unwrap();
        let compat_tc = ChatTemplate::from_model_dir(q4.path());
        assert_eq!(
            compat_tc.source_name(),
            "tokenizer-compat/tokenizer_config.json"
        );
        assert_eq!(
            compat_tc.render(&msgs, None, true, &Map::new()).unwrap(),
            "COMPAT-TC:Be helpful."
        );
        std::fs::write(
            compat.join("chat_template.jinja"),
            "COMPAT-J:{{ messages[1].content }}",
        )
        .unwrap();
        let compat_j = ChatTemplate::from_model_dir(q4.path());
        assert_eq!(
            compat_j.source_name(),
            "tokenizer-compat/chat_template.jinja"
        );
        assert_eq!(
            compat_j.render(&msgs, None, true, &Map::new()).unwrap(),
            "COMPAT-J:Hi"
        );
        // A non-Qwen4 model dir never selects the Qwen4 fallback.
        let not_q4 = tempfile::tempdir().unwrap();
        std::fs::write(
            not_q4.path().join("config.json"),
            r#"{"model_type": "qwen3_5"}"#,
        )
        .unwrap();
        assert_eq!(
            ChatTemplate::from_model_dir(not_q4.path()).source_name(),
            "default-qwen"
        );

        // Negative step slicing (used by Qwen3.5/3.6/3.8 chat_template.jinja: `_msgs[::-1]`)
        let slice_tmpl = ChatTemplate::from_source(
            "{%- for m in messages[::-1] %}{{ m.role }},{%- endfor %}",
            "slice-test",
        )
        .unwrap();
        assert_eq!(
            slice_tmpl.render(&msgs, None, false, &Map::new()).unwrap(),
            "user,system,"
        );
    }

    #[test]
    fn test_real_cached_qwen38_chat_template_if_present() {
        let Some(home) = std::env::var_os("HOME") else {
            return;
        };
        let snap = std::path::PathBuf::from(home).join(
            ".cache/huggingface/hub/models--nchapman--Qwen3.8-27B-W4A16-HGPTQ/snapshots/cc31dcc0856d9b8b53ef4f22253f6c753f0f692e",
        );
        if !snap.join("chat_template.jinja").is_file() {
            return;
        }
        let tmpl = ChatTemplate::from_model_dir(&snap);
        assert_eq!(tmpl.source_name(), "chat_template.jinja");
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some("You are helpful.".into()),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some("Hello".into()),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some("Hi there!".into()),
                reasoning_content: Some("Thinking...".into()),
                tool_calls: vec![],
                tool_call_id: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some("Run a tool".into()),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
            },
        ];
        let tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run shell",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
            }
        }]);
        let mut kw = Map::new();
        kw.insert("enable_thinking".into(), Value::Bool(true));
        kw.insert("reasoning_effort".into(), Value::String("low".into()));
        let rendered = tmpl.render(&msgs, Some(&tools), true, &kw).unwrap();
        assert!(rendered.contains("Reasoning effort is set to low."));
        assert!(rendered.contains("<think>\nThinking...\n</think>"));
        assert!(rendered.contains("# Tools"));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>\n"));
    }

    #[test]
    fn mandatory_thinking_template_clamps_efforts_and_preserves_open_think_block() {
        let bonsai_source = concat!(
            "{%- set reasoning_instructions = '' %}\n",
            "{%- if enable_thinking is undefined or enable_thinking is true %}\n",
            "    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}\n",
            "    {%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}\n",
            "        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) }}\n",
            "    {%- endif %}\n",
            "    {%- if resolved_reasoning_effort == 'xhigh' %}\n",
            "        {%- set reasoning_instructions = 'Reasoning effort is set to xhigh.' %}\n",
            "    {%- elif resolved_reasoning_effort == 'low' %}\n",
            "        {%- set reasoning_instructions = 'Reasoning effort is set to low.' %}\n",
            "    {%- endif %}\n",
            "{%- endif %}\n",
            "{%- if reasoning_instructions %}<|im_start|>system\n{{ reasoning_instructions }}<|im_end|>\n{%- endif %}",
            "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}",
            "{%- if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}{%- endif %}"
        );
        let bonsai = ChatTemplate::from_source(bonsai_source, "bonsai-test").unwrap();
        assert!(bonsai.requires_thinking());
        assert!(!ChatTemplate::default_qwen().requires_thinking());

        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some("Solve 2+2".into()),
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
        }];

        for (raw, expected_instr) in [
            ("none", Some("Reasoning effort is set to low.")),
            ("off", Some("Reasoning effort is set to low.")),
            ("minimal", Some("Reasoning effort is set to low.")),
            ("low", Some("Reasoning effort is set to low.")),
            ("medium", None),
            ("high", Some("Reasoning effort is set to xhigh.")),
            ("xhigh", Some("Reasoning effort is set to xhigh.")),
            ("max", Some("Reasoning effort is set to xhigh.")),
        ] {
            let mut kw = Map::new();
            kw.insert("enable_thinking".into(), Value::Bool(true));
            kw.insert("reasoning_effort".into(), Value::String(raw.into()));
            let out = bonsai.render(&msgs, None, true, &kw).unwrap();
            assert!(
                out.ends_with("<|im_start|>assistant\n<think>\n"),
                "raw={raw} must keep open <think>, got: {out}"
            );
            assert!(!out.contains("<think>\n\n</think>"));
            match expected_instr {
                Some(instr) => assert!(out.contains(instr), "raw={raw} missing {instr}: {out}"),
                None => assert!(
                    !out.contains("Reasoning effort is set to"),
                    "raw=medium must be unsteered, got: {out}"
                ),
            }
        }

        // Real cached Ternary-Bonsai-2.5-27B template if present on disk
        if let Some(home) = std::env::var_os("HOME") {
            let snaps = std::path::PathBuf::from(home).join(
                ".cache/huggingface/hub/models--nchapman--Ternary-Bonsai-2.5-27B-warp34/snapshots",
            );
            if let Some(dir) = std::fs::read_dir(snaps)
                .ok()
                .and_then(|mut it| it.next())
                .and_then(Result::ok)
                .map(|e| e.path())
                && dir.join("chat_template.jinja").is_file()
            {
                let real = ChatTemplate::from_model_dir(&dir);
                assert!(real.requires_thinking());
                let mut kw = Map::new();
                kw.insert("enable_thinking".into(), Value::Bool(true));
                kw.insert("reasoning_effort".into(), Value::String("medium".into()));
                let rendered = real.render(&msgs, None, true, &kw).unwrap();
                assert!(rendered.ends_with("<|im_start|>assistant\n<think>\n"));
                assert!(!rendered.contains("Reasoning effort is set to"));
            }
        }
    }

    #[test]
    fn chat_template_fuel_bounds_runaway_loops() {
        let tmpl = ChatTemplate::from_source_with_tokens(
            "{% for i in range(100000) %}{% for j in range(100000) %}{{ i }}{% endfor %}{% endfor %}",
            "runaway",
            String::new(),
            String::new(),
        )
        .unwrap();
        let err = tmpl
            .render(&[], None, false, &Map::new())
            .expect_err("runaway template must fail on fuel exhaustion");
        assert!(
            err.to_lowercase().contains("fuel"),
            "expected fuel exhaustion error, got: {err}"
        );
    }

    #[test]
    fn test_muse_glimmer_chat_template_effort_clamping_and_real_jinja() {
        assert_eq!(ChatTemplate::clamp_muse_glimmer_effort("none"), "low");
        assert_eq!(ChatTemplate::clamp_muse_glimmer_effort("off"), "low");
        assert_eq!(ChatTemplate::clamp_muse_glimmer_effort("minimal"), "low");
        assert_eq!(ChatTemplate::clamp_muse_glimmer_effort("low"), "low");
        assert_eq!(ChatTemplate::clamp_muse_glimmer_effort("medium"), "medium");
        assert_eq!(ChatTemplate::clamp_muse_glimmer_effort("high"), "high");
        assert_eq!(ChatTemplate::clamp_muse_glimmer_effort("xhigh"), "xhigh");
        assert_eq!(ChatTemplate::clamp_muse_glimmer_effort("max"), "xhigh");

        let inline_guard = concat!(
            "{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}",
            "{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}",
            "{%- if not (reasoning_effort is string and reasoning_effort in reasoning_effort_map) -%}",
            "{{- raise_exception('Unsupported reasoning_effort: ' ~ reasoning_effort ~ '. Expected one of: low, medium, high, xhigh.') -}}",
            "{%- endif -%}",
            "Reasoning strength: {{ reasoning_effort_map[reasoning_effort] }}."
        );
        let inline_tmpl = ChatTemplate::from_source_with_tokens(
            inline_guard,
            "muse_glimmer_inline",
            "<|begin_of_text|>".to_string(),
            "<|end_of_text|>".to_string(),
        )
        .unwrap();
        for (raw, expected) in [
            ("none", "Reasoning strength: 8."),
            ("minimal", "Reasoning strength: 8."),
            ("low", "Reasoning strength: 8."),
            ("medium", "Reasoning strength: 32."),
            ("high", "Reasoning strength: 256."),
            ("xhigh", "Reasoning strength: 512."),
            ("max", "Reasoning strength: 512."),
        ] {
            let mut kw = Map::new();
            kw.insert("reasoning_effort".into(), Value::String(raw.into()));
            assert_eq!(
                inline_tmpl.render(&[], None, false, &kw).unwrap(),
                expected,
                "raw={raw}"
            );
        }

        let path = std::path::Path::new("/tmp/muse_glimmer_chat_template.jinja");
        if path.is_file() {
            let src = std::fs::read_to_string(path).unwrap();
            let tmpl = ChatTemplate::from_source_with_tokens(
                &src,
                "muse_glimmer_real",
                "<|begin_of_text|>".to_string(),
                "<|end_of_text|>".to_string(),
            )
            .expect("real Muse Glimmer 1.5 chat_template.jinja must compile");

            let msgs = vec![
                ChatMessage {
                    role: "system".into(),
                    content: Some("Be helpful.".into()),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                ChatMessage {
                    role: "user".into(),
                    content: Some("What is the weather in NYC?".into()),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                },
                ChatMessage {
                    role: "assistant".into(),
                    content: Some("Checking now.".into()),
                    reasoning_content: Some("Need to call get_weather.".into()),
                    tool_calls: vec![ChatToolCall {
                        id: Some("call_1".into()),
                        function: ChatFunctionCall {
                            name: "get_weather".into(),
                            arguments: serde_json::from_str(r#"{"city":"NYC","units":"c"}"#)
                                .unwrap(),
                        },
                    }],
                    tool_call_id: None,
                },
                ChatMessage {
                    role: "tool".into(),
                    content: Some(r#"{"temp":20}"#.into()),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    tool_call_id: Some("call_1".into()),
                },
            ];
            let tools = serde_json::json!([
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {
                            "type": "object",
                            "properties": { "city": { "type": "string" } },
                            "required": ["city"]
                        }
                    }
                },
                {
                    "type": "namespace",
                    "name": "search",
                    "description": "Search tools",
                    "defer_loading": true,
                    "tools": [
                        {
                            "name": "web",
                            "description": "Search web",
                            "defer_loading": false,
                            "parameters": { "type": "object", "properties": {} }
                        }
                    ]
                }
            ]);

            for (effort, expected_strength) in [
                ("none", "Reasoning strength: 8."),
                ("low", "Reasoning strength: 8."),
                ("medium", "Reasoning strength: 32."),
                ("high", "Reasoning strength: 256."),
                ("xhigh", "Reasoning strength: 512."),
                ("max", "Reasoning strength: 512."),
            ] {
                let mut kw = Map::new();
                kw.insert("reasoning_effort".into(), Value::String(effort.into()));
                let rendered = tmpl
                    .render(&msgs, Some(&tools), true, &kw)
                    .unwrap_or_else(|e| panic!("effort={effort} render failed: {e}"));
                assert!(rendered.starts_with("<|begin_of_text|><|start|>system<|message|>"));
                assert!(rendered.contains(expected_strength), "effort={effort}");
                assert!(rendered.contains(
                    "<|start|>assistant to=self<|message|>Need to call get_weather.<|eom|>"
                ));
                assert!(
                    rendered.contains(
                        "<|start|>assistant to=commentary<|message|>Checking now.<|eom|>"
                    )
                );
                assert!(rendered.contains("<atem:invoke name=\"get_weather\">"));
                assert!(rendered.contains(
                    "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">"
                ));
                assert!(rendered.ends_with("<|start|>assistant"));
            }
        }
    }
}
