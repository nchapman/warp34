//! Native XGrammar compilation and rollback-safe sampler state.
//!
//! Reasoning is deliberately outside the grammar. Only the bounded delimiter
//! prefix is retained; matcher rollback counts are recorded per emitted token.
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};
use xgrammar::{CompiledGrammar, GrammarCompiler, GrammarMatcher, TokenizerInfo};

#[derive(Clone, Debug, serde::Deserialize)]
pub struct StructuralTag {
    pub begin: String,
    pub end: String,
    pub schema: Value,
}

// Inspect syntax only: never retry invalid EBNF as a different language.
// Lark's native lexer recognizes double-quoted strings, /regex/, and # / // comments.
fn has_ebnf_rule_operator(grammar: &str) -> bool {
    let bytes = grammar.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'#' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'"' | b'/' => {
                let delimiter = bytes[i];
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i = (i + 2).min(bytes.len());
                    } else if bytes[i] == delimiter {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            b':' if bytes[i..].starts_with(b"::=") => return true,
            _ => i += 1,
        }
    }
    false
}

pub struct ConstraintFactory {
    compiler: Arc<GrammarCompiler>,
    bytes: Arc<Vec<Vec<u8>>>,
    valid_mask: Arc<Vec<u32>>,
    vocab_size: usize,
    eos_ids: Vec<i32>,
    muse_glimmer: bool,
}
impl ConstraintFactory {
    pub fn new(
        tokenizer: &tokenizers::Tokenizer,
        vocab_size: usize,
        eos_ids: &[u32],
    ) -> Result<Self, String> {
        let vocab = tokenizer.get_vocab(true);
        if vocab_size > i32::MAX as usize
            || eos_ids.is_empty()
            || eos_ids
                .iter()
                .any(|id| *id as usize >= vocab_size || !vocab.values().any(|v| v == id))
        {
            return Err(
                "grammar EOS IDs must be nonempty and inside the tokenizer/model vocabulary".into(),
            );
        }
        if vocab.values().any(|id| *id as usize >= vocab_size) {
            return Err("model vocabulary is smaller than tokenizer vocabulary".into());
        }
        let eos_ids: Vec<i32> = eos_ids.iter().map(|id| *id as i32).collect();
        let info = TokenizerInfo::from_huggingface(tokenizer, Some(vocab_size), Some(&eos_ids))?;
        let bytes = Arc::new(info.decoded_vocab().to_vec());
        let mut valid_mask = vec![0; vocab_size.div_ceil(32)];
        for id in vocab.values() {
            valid_mask[*id as usize / 32] |= 1 << (*id as usize % 32);
        }
        Ok(Self {
            compiler: Arc::new(GrammarCompiler::new(info, 8, true, 512 * 1024 * 1024)),
            bytes,
            valid_mask: Arc::new(valid_mask),
            vocab_size,
            eos_ids,
            muse_glimmer: false,
        })
    }
    /// Configure the factory for Muse Glimmer channel framing (`to=user<|message|>`
    /// reasoning gate and ATEM tool-choice guard).
    pub fn with_muse_glimmer(mut self, enabled: bool) -> Self {
        self.muse_glimmer = enabled;
        self
    }
    /// Reuse compiled grammars while overriding request-specific termination IDs,
    /// like vLLM's all_stop_token_ids. Stop tokens remain masked until completion.
    pub fn with_stop_tokens(&self, stop_ids: &[i32]) -> Result<Self, String> {
        let mut eos_ids = self.eos_ids.clone();
        for &id in stop_ids {
            if id < 0
                || id as usize >= self.vocab_size
                || self.valid_mask[id as usize / 32] & (1 << (id as usize % 32)) == 0
            {
                return Err("stop token is not in the tokenizer vocabulary".into());
            }
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }
        Ok(Self {
            compiler: Arc::clone(&self.compiler),
            bytes: Arc::clone(&self.bytes),
            valid_mask: Arc::clone(&self.valid_mask),
            vocab_size: self.vocab_size,
            eos_ids,
            muse_glimmer: self.muse_glimmer,
        })
    }

    pub fn json_object(&self, thinking: bool) -> Result<TokenBitmaskConstraint, String> {
        self.json_schema(&json!({"type":"object"}), thinking)
    }
    pub fn json_schema(
        &self,
        schema: &Value,
        thinking: bool,
    ) -> Result<TokenBitmaskConstraint, String> {
        validate_json_schema(schema)?;
        let g = self
            .compiler
            .compile_json_schema(&schema.to_string(), true, None, None, true, None)
            .map_err(|e| e.to_string())?;
        self.wrap(&g, thinking, false)
    }
    pub fn regex(&self, regex: &str, thinking: bool) -> Result<TokenBitmaskConstraint, String> {
        if regex.contains('\0') {
            return Err("regex must not contain NUL".into());
        }
        let g = self
            .compiler
            .compile_regex(regex)
            .map_err(|e| e.to_string())?;
        self.wrap(&g, thinking, false)
    }
    /// Accept native Lark (start rule) or EBNF (root rule).
    pub fn lark(&self, grammar: &str, thinking: bool) -> Result<TokenBitmaskConstraint, String> {
        let g = if has_ebnf_rule_operator(grammar) {
            self.compiler.compile_grammar_ebnf(grammar, "root")
        } else {
            self.compiler.compile_lark(grammar, &[])
        }
        .map_err(|e| e.to_string())?;
        self.wrap(&g, thinking, false)
    }
    pub fn structural_tags(
        &self,
        tags: &[StructuralTag],
        triggers: &[String],
        thinking: bool,
    ) -> Result<TokenBitmaskConstraint, String> {
        let mut native = Vec::new();
        for tag in tags {
            validate_json_schema(&tag.schema)?;
            native.push(json!({"type":"tag", "begin":tag.begin,"end":tag.end,"content":{"type":"json_schema","json_schema":tag.schema}}));
        }
        self.structural_tag(
            &json!({"type":"structural_tag","format":{"type":"triggered_tags","triggers":triggers,"tags":native}}),
            thinking,
        )
    }
    pub fn structural_tag(
        &self,
        value: &Value,
        thinking: bool,
    ) -> Result<TokenBitmaskConstraint, String> {
        validate_tag_schemas(value)?;
        let g = self
            .compiler
            .compile_structural_tag(&value.to_string())
            .map_err(|e| e.to_string())?;
        self.wrap(&g, thinking, false)
    }
    pub fn tools(
        &self,
        tools: &Value,
        choice: &crate::tool_constraints::ToolChoice,
        thinking: bool,
    ) -> Result<TokenBitmaskConstraint, String> {
        self.tools_with_parallel(tools, choice, thinking, true)
    }

    pub fn tools_with_parallel(
        &self,
        tools: &Value,
        choice: &crate::tool_constraints::ToolChoice,
        thinking: bool,
        parallel: bool,
    ) -> Result<TokenBitmaskConstraint, String> {
        if self.muse_glimmer {
            return match choice {
                crate::tool_constraints::ToolChoice::Auto
                | crate::tool_constraints::ToolChoice::None => {
                    let mut c = TokenBitmaskConstraint::unconstrained(self.vocab_size)
                        .with_terminal_eos_ids(self.eos_ids.clone());
                    c.mask.clone_from(self.valid_mask.as_ref());
                    c.base_mask = Arc::clone(&self.valid_mask);
                    Ok(c)
                }
                crate::tool_constraints::ToolChoice::Required
                | crate::tool_constraints::ToolChoice::Named(_) => Err(
                    "constrained tool_choice (required/named) is not yet supported for Muse Glimmer ATEM tool calls; use tool_choice=\"auto\""
                        .to_string(),
                ),
            };
        }
        let Some(value) =
            crate::tool_constraints::tool_structural_tag_with_parallel(tools, choice, parallel)?
        else {
            let mut c = TokenBitmaskConstraint::unconstrained(self.vocab_size)
                .with_terminal_eos_ids(self.eos_ids.clone());
            c.mask.clone_from(self.valid_mask.as_ref());
            c.base_mask = Arc::clone(&self.valid_mask);
            return Ok(c);
        };
        validate_tag_schemas(&value)?;
        let g = self
            .compiler
            .compile_structural_tag(&value.to_string())
            .map_err(|e| e.to_string())?;
        self.wrap(&g, thinking, true)
    }
    fn wrap(
        &self,
        g: &CompiledGrammar,
        thinking: bool,
        implicit_tool: bool,
    ) -> Result<TokenBitmaskConstraint, String> {
        let mut c = TokenBitmaskConstraint::unconstrained(self.vocab_size);
        c.matcher = Some(
            GrammarMatcher::with_options(g, Some(self.eos_ids.clone()), false, None)
                .map_err(|e| e.to_string())?,
        );
        c.bytes = Arc::clone(&self.bytes);
        c.base_mask = Arc::clone(&self.valid_mask);
        c.eos_ids.clone_from(&self.eos_ids);
        c.gate = thinking.then(Vec::new);
        c.implicit_tool = implicit_tool;
        c.muse_glimmer = self.muse_glimmer;
        c.refresh()?;
        Ok(c)
    }
}

fn validate_tag_schemas(v: &Value) -> Result<(), String> {
    if let Some(schema) = v.get("json_schema") {
        validate_json_schema(schema)?;
    }
    match v {
        Value::Object(o) => {
            for (k, v) in o {
                if k != "json_schema" {
                    validate_tag_schemas(v)?;
                }
            }
        }
        Value::Array(a) => {
            for v in a {
                validate_tag_schemas(v)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Maximum allowed JSON value nesting depth for structured-output schemas
/// (matches vLLM `#60036` hardening against stack overflow / compiler DoS).
pub(crate) const MAX_JSON_SCHEMA_DEPTH: usize = 64;

fn check_json_depth(root: &Value, max_depth: usize) -> Result<(), String> {
    let mut stack: Vec<(&Value, usize)> = vec![(root, 0)];
    while let Some((node, depth)) = stack.pop() {
        if depth > max_depth {
            return Err(format!(
                "JSON schema exceeds maximum nesting depth of {max_depth}"
            ));
        }
        match node {
            Value::Object(map) => {
                for v in map.values() {
                    stack.push((v, depth + 1));
                }
            }
            Value::Array(arr) => {
                for v in arr {
                    stack.push((v, depth + 1));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Reject known silently weakened constraints, while leaving schema syntax and
/// supported extensions to the native compiler. Traverse schema positions only
/// (a property named `contains`, or an enum object, is not a keyword).
pub(crate) fn validate_json_schema(v: &Value) -> Result<(), String> {
    check_json_depth(v, MAX_JSON_SCHEMA_DEPTH)?;
    validate_json_schema_inner(v)
}

fn validate_json_schema_inner(v: &Value) -> Result<(), String> {
    let Some(o) = v.as_object() else {
        return Ok(());
    };
    if let Some(reference) = o.get("$ref").and_then(Value::as_str)
        && reference != "#"
        && !reference.starts_with("#/")
    {
        return Err("only local JSON schema references are supported".into());
    }
    // Native 0.2.8 otherwise warns and lowers overlapping oneOf to anyOf.
    // Accept the common provably-disjoint primitive-type case; reject other
    // cases conservatively rather than silently weaken exclusivity.
    if let Some(branches) = o.get("oneOf").and_then(Value::as_array) {
        for (i, a) in branches.iter().enumerate() {
            for b in &branches[i + 1..] {
                let disjoint = match (
                    a.get("type").and_then(Value::as_str),
                    b.get("type").and_then(Value::as_str),
                ) {
                    (Some(a), Some(b)) => {
                        a != b
                            && !(["integer", "number"].contains(&a)
                                && ["integer", "number"].contains(&b))
                    }
                    _ => false,
                };
                if !disjoint {
                    return Err("oneOf branches must have provably disjoint primitive types; use anyOf for overlapping alternatives".into());
                }
            }
        }
    }
    for k in [
        "multipleOf",
        "uniqueItems",
        "contains",
        "minContains",
        "maxContains",
        "not",
        "if",
        "then",
        "else",
        "dependentSchemas",
        "dependentRequired",
    ] {
        if o.contains_key(k) {
            return Err(format!("unsupported JSON schema keyword: {k}"));
        }
    }
    if (o.contains_key("pattern") || o.contains_key("format"))
        && (o.contains_key("minLength") || o.contains_key("maxLength"))
    {
        return Err("pattern/format combined with length bounds is unsupported".into());
    }
    if let Some(f) = o.get("format").and_then(Value::as_str)
        && ![
            "email",
            "date",
            "time",
            "date-time",
            "duration",
            "ipv4",
            "ipv6",
            "hostname",
            "uuid",
            "uri",
            "uri-reference",
            "uri-template",
            "json-pointer",
            "relative-json-pointer",
        ]
        .contains(&f)
    {
        return Err(format!("unsupported string format: {f}"));
    }
    if o.contains_key("propertyNames")
        && (o.contains_key("properties")
            || o.contains_key("patternProperties")
            || o.get("additionalProperties") == Some(&Value::Bool(false))
            || o.get("unevaluatedProperties") == Some(&Value::Bool(false)))
    {
        return Err(
            "propertyNames combined with object property constraints is unsupported".into(),
        );
    }
    if let Some(p) = o.get("patternProperties").and_then(Value::as_object)
        && (p.len() > 1 || o.contains_key("properties"))
    {
        return Err("overlapping patternProperties constraints are unsupported".into());
    }
    for k in ["properties", "patternProperties", "$defs", "definitions"] {
        if let Some(m) = o.get(k).and_then(Value::as_object) {
            for v in m.values() {
                validate_json_schema_inner(v)?;
            }
        }
    }
    for k in [
        "items",
        "additionalItems",
        "additionalProperties",
        "unevaluatedProperties",
        "propertyNames",
    ] {
        if let Some(v) = o.get(k) {
            if let Some(a) = v.as_array() {
                for v in a {
                    validate_json_schema_inner(v)?;
                }
            } else {
                validate_json_schema_inner(v)?;
            }
        }
    }
    for k in ["allOf", "anyOf", "oneOf", "prefixItems"] {
        if let Some(a) = o.get(k).and_then(Value::as_array) {
            for v in a {
                validate_json_schema_inner(v)?;
            }
        }
    }
    Ok(())
}

const SUPPORTED_STRING_FORMATS: &[&str] = &[
    "email",
    "date",
    "time",
    "date-time",
    "duration",
    "ipv4",
    "ipv6",
    "hostname",
    "uuid",
    "uri",
    "uri-reference",
    "uri-template",
    "json-pointer",
    "relative-json-pointer",
];

/// Normalize a client-supplied tool parameter JSON Schema for XGrammar lowering.
///
/// Unlike explicit `response_format: json_schema` constraints (which fail closed),
/// real-world tool schemas (Claude Code, MCP servers, Zod, Pydantic) routinely use
/// JSON Schema 2020-12 features that XGrammar cannot enforce exactly (such as JS
/// lookahead regexes `(?!...)`, `pattern` + `maxLength`, `allOf`, `oneOf` over
/// objects, `multipleOf`, or unknown `format` strings). Following `llama.cpp` and
/// `vLLM`, drop or relax only those unsupported sub-constraints while keeping the
/// full original schema in the prompt and rejecting unresolvable external `$ref`s.
pub(crate) fn sanitize_tool_schema(v: &Value) -> Result<Value, String> {
    let mut budget = 4096usize;
    sanitize_tool_schema_inner(v, 0, &mut budget)
}

fn sanitize_tool_schema_inner(
    v: &Value,
    depth: usize,
    budget: &mut usize,
) -> Result<Value, String> {
    if depth >= 32 {
        return Err("tool JSON schema exceeds maximum nesting depth".into());
    }
    if *budget == 0 {
        return Err("tool JSON schema exceeds maximum node budget".into());
    }
    *budget -= 1;
    let Some(o) = v.as_object() else {
        return Ok(v.clone());
    };
    if let Some(reference) = o.get("$ref").and_then(Value::as_str)
        && reference != "#"
        && !reference.starts_with("#/")
    {
        return Err("only local JSON schema references are supported".into());
    }
    let mut out = o.clone();
    for k in [
        "multipleOf",
        "uniqueItems",
        "contains",
        "minContains",
        "maxContains",
        "not",
        "if",
        "then",
        "else",
        "dependentSchemas",
        "dependentRequired",
    ] {
        out.remove(k);
    }
    if let Some(f) = out.get("format").and_then(Value::as_str)
        && !SUPPORTED_STRING_FORMATS.contains(&f)
    {
        out.remove("format");
    }
    if let Some(pat) = out.get("pattern").and_then(Value::as_str)
        && xgrammar::Grammar::from_regex(pat).is_err()
    {
        out.remove("pattern");
    }
    if out.contains_key("pattern") || out.contains_key("format") {
        out.remove("minLength");
        out.remove("maxLength");
    }
    if out.contains_key("propertyNames")
        && (out.contains_key("properties")
            || out.contains_key("patternProperties")
            || out.get("additionalProperties") == Some(&Value::Bool(false))
            || out.get("unevaluatedProperties") == Some(&Value::Bool(false)))
    {
        out.remove("propertyNames");
    }
    if let Some(pp) = out.get("patternProperties").and_then(Value::as_object) {
        let unsupported = pp.len() > 1
            || out.contains_key("properties")
            || pp
                .keys()
                .any(|pat| xgrammar::Grammar::from_regex(pat).is_err());
        if unsupported {
            out.remove("patternProperties");
            // Relax additionalProperties unconditionally so dropping patternProperties
            // never narrows an existing `additionalProperties: false` / typed schema.
            out.insert("additionalProperties".into(), Value::Bool(true));
        }
    }
    if let Some(branches) = out.get("allOf").and_then(Value::as_array)
        && branches.len() != 1
    {
        out.remove("allOf");
    }
    if !out.contains_key("anyOf")
        && let Some(one_of) = out.remove("oneOf")
    {
        out.insert("anyOf".into(), one_of);
    }
    for k in ["properties", "patternProperties", "$defs", "definitions"] {
        if let Some(m) = out.get(k).and_then(Value::as_object).cloned() {
            let mut next = serde_json::Map::with_capacity(m.len());
            for (name, val) in m {
                next.insert(name, sanitize_tool_schema_inner(&val, depth + 1, budget)?);
            }
            out.insert(k.into(), Value::Object(next));
        }
    }
    for k in [
        "items",
        "additionalItems",
        "additionalProperties",
        "unevaluatedProperties",
        "propertyNames",
    ] {
        if let Some(val) = out.get(k).cloned() {
            let next = if let Some(a) = val.as_array() {
                a.iter()
                    .map(|item| sanitize_tool_schema_inner(item, depth + 1, budget))
                    .collect::<Result<Vec<_>, _>>()
                    .map(Value::Array)?
            } else {
                sanitize_tool_schema_inner(&val, depth + 1, budget)?
            };
            out.insert(k.into(), next);
        }
    }
    for k in ["allOf", "anyOf", "oneOf", "prefixItems"] {
        if let Some(a) = out.get(k).and_then(Value::as_array).cloned() {
            let next = a
                .iter()
                .map(|item| sanitize_tool_schema_inner(item, depth + 1, budget))
                .collect::<Result<Vec<_>, _>>()?;
            out.insert(k.into(), Value::Array(next));
        }
    }
    Ok(Value::Object(out))
}

#[derive(Clone, Debug)]
struct Step {
    gate: Option<Vec<u8>>,
    matcher_step: bool,
    terminal: bool,
}
type ReasoningMasks = Arc<Mutex<HashMap<Vec<u8>, Vec<u32>>>>;

#[derive(Clone)]
pub struct TokenBitmaskConstraint {
    vocab_size: usize,
    matcher: Option<GrammarMatcher>,
    bytes: Arc<Vec<Vec<u8>>>,
    base_mask: Arc<Vec<u32>>,
    eos_ids: Vec<i32>,
    gate: Option<Vec<u8>>,
    implicit_tool: bool,
    muse_glimmer: bool,
    reasoning_masks: ReasoningMasks,
    terminal: bool,
    pending_token: Option<i32>,
    mask: Vec<u32>,
    history: Vec<Step>,
}
impl std::fmt::Debug for TokenBitmaskConstraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenBitmaskConstraint")
            .field("vocab_size", &self.vocab_size)
            .field("grammar", &self.matcher.is_some())
            .field("gate", &self.gate)
            .field("terminal", &self.terminal)
            .field("pending_token", &self.pending_token)
            .field("committed", &self.committed_len())
            .field("mask", &self.mask)
            .finish()
    }
}
impl TokenBitmaskConstraint {
    pub fn unconstrained(vocab_size: usize) -> Self {
        let mut mask = vec![u32::MAX; vocab_size.div_ceil(32)];
        if !vocab_size.is_multiple_of(32) {
            *mask.last_mut().unwrap() = (1 << (vocab_size % 32)) - 1;
        }
        Self {
            vocab_size,
            matcher: None,
            bytes: Arc::new(Vec::new()),
            base_mask: Arc::new(mask.clone()),
            eos_ids: Vec::new(),
            gate: None,
            implicit_tool: false,
            muse_glimmer: false,
            reasoning_masks: Arc::new(Mutex::new(HashMap::new())),
            terminal: false,
            pending_token: None,
            mask,
            history: Vec::new(),
        }
    }
    pub fn from_allowed_tokens(vocab_size: usize, allowed: Vec<i32>) -> Self {
        let mut c = Self::unconstrained(vocab_size);
        c.mask.fill(0);
        for id in allowed {
            if id >= 0 && (id as usize) < vocab_size {
                c.mask[id as usize / 32] |= 1 << (id as usize % 32);
            }
        }
        c.base_mask = Arc::new(c.mask.clone());
        c
    }
    pub fn with_terminal_eos_ids(mut self, ids: Vec<i32>) -> Self {
        self.eos_ids = ids;
        self
    }
    pub fn has_pending(&self) -> bool {
        self.pending_token.is_some()
    }
    /// Returns `true` if the constraint is currently inside its `<think>` reasoning gate
    /// (accounting for any pending deferred token).
    pub fn in_reasoning_gate(&self) -> bool {
        let Some(prefix) = &self.gate else {
            return false;
        };
        if let Some(pending_id) = self.pending_token
            && let Some(bytes) = usize::try_from(pending_id)
                .ok()
                .and_then(|idx| self.bytes.get(idx))
        {
            let (_, answer) = gate_token(prefix, bytes, self.implicit_tool, self.muse_glimmer);
            return answer.is_none();
        }
        true
    }
    pub fn is_terminal_eos(&self) -> bool {
        self.terminal
            || self
                .pending_token
                .is_some_and(|id| self.eos_ids.contains(&id))
    }
    pub fn committed_len(&self) -> usize {
        self.history.len() + usize::from(self.has_pending())
    }
    pub fn current_bitmask(&self) -> Vec<u32> {
        self.mask_words().to_vec()
    }
    pub fn mask_words(&self) -> &[u32] {
        assert!(!self.has_pending(), "materialize pending mask first");
        &self.mask
    }
    pub fn is_token_allowed(&self, id: i32) -> bool {
        id >= 0
            && (id as usize) < self.vocab_size
            && self.mask_words()[id as usize / 32] & (1 << (id as usize % 32)) != 0
    }
    pub fn advance_deferred(&mut self, id: i32) -> Result<(), String> {
        self.materialize_pending()?;
        if !self.is_token_allowed(id) {
            return Err(format!("token {id} violates grammar"));
        }
        self.pending_token = Some(id);
        Ok(())
    }
    pub fn advance(&mut self, id: i32) -> Result<(), String> {
        self.advance_deferred(id)?;
        if let Err(e) = self.materialize_pending() {
            self.pending_token = None;
            return Err(e);
        }
        Ok(())
    }
    pub fn materialize_pending(&mut self) -> Result<(), String> {
        let Some(id) = self.pending_token else {
            return Ok(());
        };
        let step = Step {
            gate: self.gate.clone(),
            matcher_step: false,
            terminal: self.terminal,
        };
        let mut used = false;
        if let Some(prefix) = &self.gate {
            if self.eos_ids.contains(&id) {
                return Err("EOS token is not allowed inside reasoning gate".into());
            }
            let (next, answer) = gate_token(
                prefix,
                &self.bytes[id as usize],
                self.implicit_tool,
                self.muse_glimmer,
            );
            if let Some(answer) = answer
                && !answer.is_empty()
            {
                if !self.matcher.as_mut().unwrap().accept_bytes(&answer) {
                    return Err("reasoning boundary suffix violates grammar".into());
                }
                used = true;
            }
            self.gate = next;
        } else if let Some(m) = &mut self.matcher {
            if !m.accept_token(id) {
                return Err(format!("native matcher rejected token {id}"));
            }
            used = true;
            self.terminal = m.is_terminated();
        } else {
            self.terminal = self.eos_ids.contains(&id);
        }
        if let Err(e) = self.refresh() {
            if used {
                self.matcher
                    .as_mut()
                    .unwrap()
                    .rollback(1)
                    .map_err(|e| e.to_string())?;
            }
            self.gate = step.gate;
            self.terminal = step.terminal;
            return Err(e);
        }
        self.history.push(Step {
            matcher_step: used,
            ..step
        });
        self.pending_token = None;
        Ok(())
    }
    fn refresh(&mut self) -> Result<(), String> {
        let mut mask = self.base_mask.as_ref().clone();
        if self.terminal {
            mask.fill(0);
        } else if let Some(prefix) = &self.gate {
            // The grammar has not advanced while this gate is active. Each finite
            // delimiter-prefix state therefore has one immutable mask, reusable
            // across reasoning tokens and speculative forks/rollbacks.
            let mut cached = self
                .reasoning_masks
                .lock()
                .map_err(|_| "reasoning mask cache poisoned")?;
            if let Some(saved) = cached.get(prefix) {
                self.mask.clone_from(saved);
                return Ok(());
            }
            // Mask EOS/stop tokens while inside `<think>` so the model must emit
            // `</think>` (or an implicit `<tool_call>`) before terminating, matching
            // upstream xgrammar/vLLM `_build_reasoning_prefix`.
            for &eos in &self.eos_ids {
                if eos >= 0 && (eos as usize) < self.vocab_size {
                    mask[eos as usize / 32] &= !(1 << (eos as usize % 32));
                }
            }
            // Only tokens that cross a boundary need a matcher fork. Ordinary
            // reasoning tokens never clone the growing grammar parser.
            for (id, bytes) in self.bytes.iter().enumerate() {
                if id >= self.vocab_size || self.eos_ids.contains(&(id as i32)) {
                    continue;
                }
                let (_, answer) = gate_token(prefix, bytes, self.implicit_tool, self.muse_glimmer);
                if let Some(answer) = answer
                    && !answer.is_empty()
                    && !self.matcher.as_ref().unwrap().fork().accept_bytes(&answer)
                {
                    mask[id / 32] &= !(1 << (id % 32));
                }
            }
            cached.insert(prefix.clone(), mask.clone());
        } else if let Some(m) = &mut self.matcher {
            let mut native = vec![0i32; mask.len()];
            m.fill_next_token_bitmask(&mut native, &[1, mask.len() as i64], 0)
                .map_err(|e| e.to_string())?;
            for (word, native) in mask.iter_mut().zip(native) {
                *word &= native as u32;
            }
        }
        self.mask = mask;
        Ok(())
    }
    pub fn rollback(&mut self, count: usize) -> Result<(), String> {
        if count > self.committed_len() {
            return Err("grammar rollback exceeds committed tokens".into());
        }
        let mut remaining = count;
        if remaining > 0 && self.pending_token.take().is_some() {
            remaining -= 1;
        }
        if remaining == 0 {
            return Ok(());
        }
        let start = self.history.len() - remaining;
        let native = self.history[start..]
            .iter()
            .filter(|s| s.matcher_step)
            .count();
        if native > 0 {
            self.matcher
                .as_mut()
                .unwrap()
                .rollback(i32::try_from(native).map_err(|_| "rollback too large")?)
                .map_err(|e| e.to_string())?;
        }
        self.gate = self.history[start].gate.clone();
        self.terminal = self.history[start].terminal;
        self.history.truncate(start);
        self.refresh()
    }
}

/// Return the next partial delimiter, or the exact grammar bytes after activation.
fn gate_token(
    prefix: &[u8],
    bytes: &[u8],
    implicit_tool: bool,
    muse_glimmer: bool,
) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    let mut input = prefix.to_vec();
    input.extend_from_slice(bytes);
    let markers: &[&[u8]] = if muse_glimmer {
        &[b"to=user<|message|>", b"assistant<|message|>"]
    } else if implicit_tool {
        &[b"</think>", b"<tool_call>"]
    } else {
        &[b"</think>"]
    };
    let hit = markers
        .iter()
        .filter_map(|marker| {
            input
                .windows(marker.len())
                .position(|w| w == *marker)
                .map(|pos| (pos, *marker))
        })
        .min_by_key(|(pos, _)| *pos);
    if let Some((pos, marker)) = hit {
        let start = if marker == b"<tool_call>" {
            pos
        } else {
            pos + marker.len()
        };
        return (None, Some(input[start..].to_vec()));
    }
    let max_keep = markers
        .iter()
        .map(|m| m.len().saturating_sub(1))
        .max()
        .unwrap_or(0);
    let keep = (1..=input.len().min(max_keep))
        .rev()
        .find(|n| {
            markers
                .iter()
                .any(|m| m.starts_with(&input[input.len() - n..]))
        })
        .unwrap_or(0);
    (Some(input[input.len() - keep..].to_vec()), None)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn factory() -> ConstraintFactory {
        let mut bytes: Vec<Vec<u8>> = (0..=255).map(|b| vec![b]).collect();
        bytes.extend([
            b"</s>".to_vec(),
            b"</think>a".to_vec(),
            b"</think>x".to_vec(),
            b"<tool_call>".to_vec(),
        ]);
        let info = TokenizerInfo::new_from_bytes(
            &bytes,
            xgrammar::VocabType::Raw,
            Some(263),
            Some(vec![256]),
            false,
        )
        .unwrap();
        let mut mask = vec![0; 263usize.div_ceil(32)];
        for id in 0..bytes.len() {
            mask[id / 32] |= 1 << (id % 32);
        }
        ConstraintFactory {
            compiler: Arc::new(GrammarCompiler::new(info, 1, true, 1024 * 1024)),
            bytes: Arc::new(bytes),
            valid_mask: Arc::new(mask),
            vocab_size: 263,
            eos_ids: vec![256],
            muse_glimmer: false,
        }
    }
    #[test]
    fn grammar_operators_in_literals_and_comments() {
        let f = factory();
        for (grammar, output) in [
            (r#"start: "::=""#, "::="),
            (r#"start: /::=/"#, "::="),
            ("// ::= ignored\nstart: \"ok\"", "ok"),
            ("# ::= ignored\nstart: \"ok\"", "ok"),
            (r#"start: "\"::=""#, "\"::="),
            (r#"start: /\/::=/"#, "/::="),
            (r##"root ::= "#""##, "#"),
        ] {
            let mut constraint = f
                .lark(grammar, false)
                .unwrap_or_else(|e| panic!("{grammar}: {e}"));
            assert!(!constraint.is_token_allowed(b'x' as i32));
            for byte in output.bytes() {
                constraint.advance(byte as i32).unwrap();
            }
            assert!(constraint.is_token_allowed(256), "{grammar}");
        }
        assert!(f.lark(r#"root ::= "ok""#, false).is_ok());
        assert!(f.lark("root ::= (", false).is_err());
    }
    #[test]
    fn request_stop_tokens_are_masked_until_grammar_completion() {
        let f = factory();
        let request = f.with_stop_tokens(&[b'x' as i32]).unwrap();
        let mut c = request.regex("ab", false).unwrap();
        assert!(!c.is_token_allowed(b'x' as i32));
        c.advance(b'a' as i32).unwrap();
        assert!(!c.is_token_allowed(b'x' as i32));
        c.advance(b'b' as i32).unwrap();
        assert!(c.is_token_allowed(b'x' as i32));
        c.advance(b'x' as i32).unwrap();
        assert!(c.is_terminal_eos());
        c.rollback(1).unwrap();
        assert!(c.is_token_allowed(256));
        assert!(f.with_stop_tokens(&[262]).is_err());
        assert!(!f.regex("ab", false).unwrap().is_token_allowed(b'x' as i32));
    }

    #[test]
    fn native_eos_deferred_clone_rollback() {
        let f = factory();
        let mut c = f.regex("ab", false).unwrap();
        assert!(c.is_token_allowed(97));
        assert!(!c.is_token_allowed(256));
        c.advance_deferred(97).unwrap();
        let mut branch = c.clone();
        branch.materialize_pending().unwrap();
        branch.advance(98).unwrap();
        assert!(branch.is_token_allowed(256));
        branch.advance(256).unwrap();
        assert!(branch.is_terminal_eos());
        assert!(branch.mask_words().iter().all(|w| *w == 0));
        branch.rollback(1).unwrap();
        assert!(branch.is_token_allowed(256));
        branch.rollback(2).unwrap();
        assert_eq!(branch.committed_len(), 0);
        assert!(branch.is_token_allowed(97));
        c.rollback(1).unwrap();
        assert_eq!(c.current_bitmask(), branch.current_bitmask());
        assert!(c.advance(98).is_err());
        assert_eq!(c.committed_len(), 0);
    }
    #[test]
    fn gate_split_transition_and_suffix_are_reversible() {
        let f = factory();
        let mut c = f.regex("ab", true).unwrap();
        assert!(c.is_token_allowed(257));
        assert!(!c.is_token_allowed(258));
        assert!(!c.is_token_allowed(260));
        c.advance(257).unwrap();
        assert!(c.is_token_allowed(98));
        c.rollback(1).unwrap();
        assert!(c.is_token_allowed(257));
        for b in b"reason</think>" {
            c.advance(*b as i32).unwrap();
        }
        assert!(c.is_token_allowed(97));
        assert!(!c.is_token_allowed(120));
        c.rollback(1).unwrap();
        assert!(c.is_token_allowed(120));
        c.advance(b'>' as i32).unwrap();
        c.advance(97).unwrap();
        c.advance(98).unwrap();
        c.rollback(3).unwrap();
        assert!(c.is_token_allowed(120));
    }
    #[test]
    fn implicit_tool_boundary_preserves_marker() {
        let f = factory();
        let g = f.compiler.compile_regex("<tool_call>a").unwrap();
        let mut c = f.wrap(&g, true, true).unwrap();
        c.advance(259).unwrap();
        assert!(c.is_token_allowed(97));
        c.rollback(1).unwrap();
        assert!(c.is_token_allowed(120));
    }
    #[test]
    fn static_masks_and_validation() {
        let mut c = TokenBitmaskConstraint::from_allowed_tokens(35, vec![1, 34, 35, -1])
            .with_terminal_eos_ids(vec![34]);
        c.advance(1).unwrap();
        c.advance(34).unwrap();
        c.rollback(1).unwrap();
        assert!(c.is_token_allowed(34));
        assert_eq!(c.mask_words()[1], 4);
        assert!(
            validate_json_schema(&json!({"type":"string","pattern":"a+","maxLength":3})).is_err()
        );
        assert!(validate_json_schema(&json!({"type":"object","properties":{"contains":{"type":"string"}},"enum":[{"not":true}]})).is_ok());
        for schema in [
            json!({"type":"integer","multipleOf":3}),
            json!({"type":"integer","multipleOf":3,"minimum":0,"maximum":9}),
            json!({"type":"number","multipleOf":0.5}),
            json!({"multipleOf":null}),
            json!({"properties":{"value":{"multipleOf":2}}}),
        ] {
            assert_eq!(
                validate_json_schema(&schema).unwrap_err(),
                "unsupported JSON schema keyword: multipleOf"
            );
        }
        assert!(
            validate_json_schema(
                &json!({"properties":{"multipleOf":{"type":"integer"}},"enum":[{"multipleOf":3}]})
            )
            .is_ok()
        );
        // xgrammar-rs 0.2.8 natively supports propertyNames + additionalProperties schema objects.
        assert!(
            validate_json_schema(&json!({
                "type": "object",
                "propertyNames": {"type": "string", "minLength": 1, "maxLength": 64},
                "additionalProperties": {"type": "string"}
            }))
            .is_ok()
        );
        // Still reject propertyNames combined with declared properties or additionalProperties: false.
        assert!(
            validate_json_schema(&json!({
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "propertyNames": {"type": "string"}
            }))
            .is_err()
        );
        assert!(
            validate_json_schema(&json!({
                "type": "object",
                "propertyNames": {"type": "string"},
                "additionalProperties": false
            }))
            .is_err()
        );
    }

    #[test]
    fn sanitize_tool_schema_relaxes_unsupported_keywords_and_preserves_external_ref_error() {
        assert!(sanitize_tool_schema(&json!({"$ref": "https://example.invalid/schema"})).is_err());
        let schema = json!({
            "type": "object",
            "properties": {
                "collection": {
                    "type": "string",
                    "maxLength": 1000,
                    "pattern": "^(?!\\.\\.?)[a-z]+$"
                },
                "version": {
                    "type": "string",
                    "pattern": "^[0-9]+\\.[0-9]+$",
                    "maxLength": 20
                },
                "to": {
                    "type": "string",
                    "allOf": [{"pattern": "^[^\\n]*$"}, {"pattern": "^.{0,300}$"}]
                },
                "choice": {
                    "oneOf": [
                        {"type": "object", "properties": {"a": {"type": "string"}}},
                        {"type": "object", "properties": {"b": {"type": "integer"}}}
                    ]
                },
                "step": {"type": "integer", "multipleOf": 5},
                "custom_fmt": {"type": "string", "format": "file-path"},
                "map": {
                    "type": "object",
                    "propertyNames": {"type": "string", "minLength": 1, "maxLength": 64},
                    "additionalProperties": {"type": "string"}
                }
            }
        });
        let sanitized = sanitize_tool_schema(&schema).unwrap();
        validate_json_schema(&sanitized).unwrap();
        // Unsupported lookahead pattern dropped, maxLength preserved.
        assert!(
            sanitized["properties"]["collection"]
                .get("pattern")
                .is_none()
        );
        assert_eq!(sanitized["properties"]["collection"]["maxLength"], 1000);
        // Supported pattern preserved, conflicting maxLength dropped.
        assert_eq!(
            sanitized["properties"]["version"]["pattern"],
            "^[0-9]+\\.[0-9]+$"
        );
        assert!(
            sanitized["properties"]["version"]
                .get("maxLength")
                .is_none()
        );
        // Multi-branch allOf dropped so type:string is preserved.
        assert!(sanitized["properties"]["to"].get("allOf").is_none());
        assert_eq!(sanitized["properties"]["to"]["type"], "string");
        // oneOf rewritten to anyOf.
        assert!(sanitized["properties"]["choice"].get("oneOf").is_none());
        assert!(sanitized["properties"]["choice"].get("anyOf").is_some());
        // multipleOf and unknown format dropped.
        assert!(sanitized["properties"]["step"].get("multipleOf").is_none());
        assert!(
            sanitized["properties"]["custom_fmt"]
                .get("format")
                .is_none()
        );
        // propertyNames + additionalProperties preserved.
        assert!(
            sanitized["properties"]["map"]
                .get("propertyNames")
                .is_some()
        );
        // Unsupported patternProperties with additionalProperties: false relaxes to true.
        let pp_relaxed = sanitize_tool_schema(&json!({
            "type": "object",
            "patternProperties": {"^(?!bad)[a-z]+$": {"type": "string"}},
            "additionalProperties": false
        }))
        .unwrap();
        assert!(pp_relaxed.get("patternProperties").is_none());
        assert_eq!(pp_relaxed["additionalProperties"], json!(true));
        // Coexisting anyOf + oneOf preserves oneOf instead of silently discarding it.
        let both = sanitize_tool_schema(&json!({
            "anyOf": [{"type": "string"}],
            "oneOf": [{"type": "object"}, {"type": "object"}]
        }))
        .unwrap();
        assert!(both.get("oneOf").is_some());
        assert!(validate_json_schema(&both).is_err());
        // Depth bound fails closed without stack overflow.
        let mut deep = json!({"type": "string"});
        for _ in 0..40 {
            deep = json!({"type": "array", "items": deep});
        }
        assert!(sanitize_tool_schema(&deep).is_err());

        // validate_json_schema enforces MAX_JSON_SCHEMA_DEPTH (64, matching vLLM #60036).
        let mut at_limit = json!({"type": "string"});
        for _ in 0..63 {
            at_limit = json!({"type": "array", "items": at_limit});
        }
        assert!(validate_json_schema(&at_limit).is_ok());
        let over_limit = json!({"type": "array", "items": at_limit});
        let err = validate_json_schema(&over_limit).unwrap_err();
        assert!(err.contains("maximum nesting depth"), "unexpected: {err}");
    }

    #[test]
    fn tool_call_trigger_constrains_immediately_after_tool_call_tag() {
        let mut bytes: Vec<Vec<u8>> = (0..=255).map(|b| vec![b]).collect();
        bytes.extend([
            b"</s>".to_vec(),         // 256 (EOS / <|im_end|>)
            b"<tool_call>".to_vec(),  // 257
            b"<|im_start|>".to_vec(), // 258
        ]);
        let vocab_size = bytes.len();
        let info = TokenizerInfo::new_from_bytes(
            &bytes,
            xgrammar::VocabType::Raw,
            Some(vocab_size as i32),
            Some(vec![256]),
            false,
        )
        .unwrap();
        let mut mask = vec![0u32; vocab_size.div_ceil(32)];
        for id in 0..vocab_size {
            mask[id / 32] |= 1 << (id % 32);
        }
        let f = ConstraintFactory {
            compiler: Arc::new(GrammarCompiler::new(info, 1, true, 1024 * 1024)),
            bytes: Arc::new(bytes),
            valid_mask: Arc::new(mask),
            vocab_size,
            eos_ids: vec![256],
            muse_glimmer: false,
        };
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": { "command": { "type": "string" } },
                    "required": ["command"]
                }
            }
        }]);
        let mut c = f
            .tools_with_parallel(
                &tools,
                &crate::tool_constraints::ToolChoice::Auto,
                false,
                true,
            )
            .unwrap();
        // Before `<tool_call>`, free prose and EOS are allowed.
        assert!(c.is_token_allowed(b'A' as i32));
        assert!(c.is_token_allowed(256));
        // Emit `<tool_call>` — grammar must trigger immediately so premature EOS and
        // `<|im_start|>` corruption cannot slip through before `<function=`.
        c.advance(257).unwrap();
        assert!(
            !c.is_token_allowed(256),
            "EOS must be masked immediately after <tool_call>"
        );
        assert!(
            !c.is_token_allowed(258),
            "<|im_start|> must be masked immediately after <tool_call>"
        );
        assert!(
            c.is_token_allowed(b'\n' as i32),
            "newline must be allowed immediately after <tool_call>"
        );
        c.advance(b'\n' as i32).unwrap();
        assert!(
            !c.is_token_allowed(258),
            "<|im_start|> must be masked after <tool_call>\\n"
        );
        assert!(
            c.is_token_allowed(b'<' as i32),
            "'<' must be allowed after <tool_call>\\n to start <function=bash>"
        );
    }

    #[test]
    fn eos_is_masked_inside_reasoning_gate() {
        let f = factory();
        // 1. JSON schema with thinking=true: EOS must be masked until </think> + valid JSON.
        let mut c = f.json_object(true).unwrap();
        assert!(c.in_reasoning_gate());
        assert!(
            !c.is_token_allowed(256),
            "EOS must be masked while inside <think> reasoning gate"
        );
        assert!(c.advance(256).is_err());
        // Reasoning text stays inside the gate and keeps EOS masked.
        c.advance(b'a' as i32).unwrap();
        assert!(c.in_reasoning_gate());
        assert!(!c.is_token_allowed(256));
        // Close `</think>` byte-by-byte; still need valid JSON object before EOS.
        for &b in b"</think>" {
            c.advance(b as i32).unwrap();
        }
        assert!(!c.in_reasoning_gate());
        assert!(!c.is_token_allowed(256));
        c.advance(b'{' as i32).unwrap();
        c.advance(b'}' as i32).unwrap();
        assert!(c.is_token_allowed(256));

        // 2. Tools with thinking=true (Auto): EOS must be masked inside <think>, allowed after </think>.
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "ping",
                "parameters": { "type": "object", "properties": {} }
            }
        }]);
        let mut t = f
            .tools_with_parallel(
                &tools,
                &crate::tool_constraints::ToolChoice::Auto,
                true,
                true,
            )
            .unwrap();
        assert!(t.in_reasoning_gate());
        assert!(
            !t.is_token_allowed(256),
            "EOS must be masked inside <think> for tools(Auto)"
        );
        for &b in b"</think>" {
            t.advance(b as i32).unwrap();
        }
        assert!(!t.in_reasoning_gate());
        assert!(
            t.is_token_allowed(256),
            "EOS must be allowed after </think> for tools(Auto)"
        );
    }

    #[test]
    fn muse_glimmer_reasoning_gate_activates_on_to_user_message_and_guards_tools() {
        let f = factory().with_muse_glimmer(true);
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
            "additionalProperties": false
        });
        let mut c = f.json_schema(&schema, true).unwrap();
        assert!(c.in_reasoning_gate());
        assert!(
            !c.is_token_allowed(256),
            "EOS masked inside Muse Glimmer reasoning"
        );
        for &b in b" to=self<|message|>thinking<|eom|><|start|>assistant to=user<|message|>" {
            c.advance(b as i32).unwrap();
        }
        assert!(
            !c.in_reasoning_gate(),
            "gate should open after to=user<|message|>"
        );
        assert!(c.is_token_allowed(b'{' as i32));
        assert!(!c.is_token_allowed(b'x' as i32));
        for &b in br#"{"ok":true}"# {
            c.advance(b as i32).unwrap();
        }
        assert!(c.is_token_allowed(256), "EOS allowed after valid JSON");

        // Bare assistant<|message|> (without explicit to=user) also opens the gate.
        let mut c_bare = f.json_schema(&schema, true).unwrap();
        for &b in b"<|start|>assistant<|message|>" {
            c_bare.advance(b as i32).unwrap();
        }
        assert!(!c_bare.in_reasoning_gate());
        assert!(c_bare.is_token_allowed(b'{' as i32));

        // Auto tool_choice is unconstrained; Required is rejected cleanly for ATEM.
        let tools = serde_json::json!([{
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}}
        }]);
        assert!(
            f.tools_with_parallel(
                &tools,
                &crate::tool_constraints::ToolChoice::Auto,
                true,
                true
            )
            .is_ok()
        );
        assert!(
            f.tools_with_parallel(
                &tools,
                &crate::tool_constraints::ToolChoice::Required,
                true,
                true,
            )
            .is_err()
        );
    }
}
