//! Muse Glimmer 1.5 ATEM channel & tool-call parser (`vLLM 0.34.0`
//! `MuseGlimmerReasoningParser` + `MuseGlimmerToolParser` parity).
//!
//! Muse Glimmer emits channel-scoped assistant turns delimited by special tokens:
//! - `to=self<|message|>...<|eom|>` -> `reasoning_content`
//! - `to=user<|message|>...<|eot|>` (or bare `<|message|>...`) -> `content`
//! - `to=<tool>[.<fn>]<|message|><atem:function_calls><atem:invoke name="...">
//!   <atem:parameter name="k">v</atem:parameter></atem:invoke></atem:function_calls><|eom|>`
//!   -> `tool_calls`
//!
//! Channel scoping is strict: `<atem:invoke>` echoed inside `to=self` or `to=user`
//! is never parsed as a tool call. An unterminated `to=self` block followed directly
//! by another `to=<rcpt><|message|>` header terminates at the next header so the
//! following tool call or answer is never swallowed.

use super::{
    ParsedAssistantTurn, ParsedFunctionCall, ParsedToolCall, StreamParseDelta, StreamToolCallDelta,
};
use std::collections::HashSet;

const MSG_OPEN: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
const START_TOK: &str = "<|start|>";
const INVOKE_OPEN: &str = "<atem:invoke";
const INVOKE_CLOSE: &str = "</atem:invoke>";
const PARAM_OPEN: &str = "<atem:parameter";
const PARAM_CLOSE: &str = "</atem:parameter>";

const STRUCTURAL_MARKERS: [&str; 4] = [EOM, EOT, START_TOK, MSG_OPEN];

#[derive(Debug, Clone, Copy)]
struct MuseMessage<'a> {
    recipient: Option<&'a str>,
    body: &'a str,
    closed: bool,
}

#[inline]
fn is_rcpt_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-')
}

#[inline]
fn is_horiz_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r')
}

/// Locate the next `(?:\<\|start\|\>\s*assistant)?[^\S\n]*(?:to=(?P<rcpt>[A-Za-z0-9_.\-]+))?\<\|message\|\>`
/// at or after `from`, returning `(header_start, header_end, recipient)`.
fn find_next_header(text: &str, from: usize) -> Option<(usize, usize, Option<&str>)> {
    let bytes = text.as_bytes();
    let search = from;
    if search < text.len() {
        let rel = text[search..].find(MSG_OPEN)?;
        let msg_pos = search + rel;
        let header_end = msg_pos + MSG_OPEN.len();

        // Optional `to=<rcpt>` immediately before `<|message|>`.
        let mut cursor = msg_pos;
        let mut rcpt: Option<&str> = None;
        let mut rcpt_start = msg_pos;
        while rcpt_start > from && is_rcpt_byte(bytes[rcpt_start - 1]) {
            rcpt_start -= 1;
        }
        if rcpt_start < msg_pos
            && rcpt_start >= from + 3
            && &bytes[rcpt_start - 3..rcpt_start] == b"to="
        {
            rcpt = Some(&text[rcpt_start..msg_pos]);
            cursor = rcpt_start - 3;
        }

        // Optional horizontal whitespace before `to=` or `<|message|>`.
        let mut ws_start = cursor;
        while ws_start > from && is_horiz_ws(bytes[ws_start - 1]) {
            ws_start -= 1;
        }

        // Optional `<|start|>\s*assistant` before horizontal whitespace.
        let mut hdr_start = ws_start;
        if ws_start >= from + "assistant".len()
            && &bytes[ws_start - "assistant".len()..ws_start] == b"assistant"
        {
            let mut s_pos = ws_start - "assistant".len();
            while s_pos > from && bytes[s_pos - 1].is_ascii_whitespace() {
                s_pos -= 1;
            }
            if s_pos >= from + START_TOK.len()
                && &bytes[s_pos - START_TOK.len()..s_pos] == START_TOK.as_bytes()
            {
                hdr_start = s_pos - START_TOK.len();
            }
        }

        return Some((hdr_start, header_end, rcpt));
    }
    None
}

fn find_next_end_marker(text: &str, from: usize) -> Option<(usize, usize)> {
    let eom = text[from..]
        .find(EOM)
        .map(|p| (from + p, from + p + EOM.len()));
    let eot = text[from..]
        .find(EOT)
        .map(|p| (from + p, from + p + EOT.len()));
    match (eom, eot) {
        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Segment `text` into Muse channel messages (parity with `vLLM`'s `_iter_messages`).
fn iter_messages(text: &str) -> Vec<MuseMessage<'_>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < text.len() {
        let Some((_hdr_start, body_start, recipient)) = find_next_header(text, pos) else {
            break;
        };
        let end_marker = find_next_end_marker(text, body_start);
        let next_hdr = find_next_header(text, body_start);

        let mut body_end = end_marker.map_or(text.len(), |(s, _)| s);
        let mut closed = end_marker.is_some();
        let next_pos;

        if let Some((nh_start, _, _)) = next_hdr
            && nh_start < body_end
        {
            body_end = nh_start;
            closed = false;
            next_pos = nh_start;
        } else {
            next_pos = end_marker.map_or(text.len(), |(_, e)| e);
        }

        let mut body = &text[body_start..body_end];
        if let Some(start_pos) = body.find(START_TOK) {
            body = &body[..start_pos];
            closed = false;
        }

        out.push(MuseMessage {
            recipient,
            body,
            closed,
        });
        pos = next_pos;
    }
    out
}

/// Hold back any trailing suffix of a still-open body that could still grow into a
/// structural marker (`<|eom|>`, `<|eot|>`, `<|start|>`, `<|message|>`) or a bare
/// channel header (` to`, ` to=`, ` to=skill`). Iterated to a fixpoint so
/// `" to=skill<"` trims `<` and then `" to=skill"`.
fn trim_open_body(mut body: &str) -> &str {
    loop {
        let mut trimmed = body;
        // 1. Trailing prefix of any structural marker.
        for marker in STRUCTURAL_MARKERS {
            let max_k = (marker.len() - 1).min(trimmed.len());
            let mut cut = 0usize;
            for k in (1..=max_k).rev() {
                let start = trimmed.len() - k;
                if trimmed.is_char_boundary(start) && trimmed[start..] == marker[..k] {
                    cut = k;
                    break;
                }
            }
            if cut > 0 {
                trimmed = &trimmed[..trimmed.len() - cut];
                break;
            }
        }
        // 2. Trailing partial header: `(?:^|\s)(?:t|to|to=[A-Za-z0-9_.\-]*)`
        if let Some(cut_pos) = find_open_tail_header(trimmed) {
            trimmed = &trimmed[..cut_pos];
        }
        // 3. Trailing horizontal whitespace that could precede a bare `to=<rcpt><|message|>`
        //    header (consumed by `find_next_header`).
        trimmed = trimmed.trim_end_matches([' ', '\t', '\r']);
        if trimmed.len() == body.len() {
            return body;
        }
        body = trimmed;
    }
}

/// Returns the start index of a trailing partial header (`" t"`, `" to"`, `" to=foo"`,
/// or at string start `"to=foo"` / `" to=foo"`) if present.
fn find_open_tail_header(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    // Scan backwards over valid recipient chars.
    let mut i = bytes.len();
    while i > 0 && is_rcpt_byte(bytes[i - 1]) {
        i -= 1;
    }
    // Case A: ends with `to=<rcpt_prefix>` (possibly empty prefix right after `to=`).
    if i >= 3 && &bytes[i - 3..i] == b"to=" {
        let to_start = i - 3;
        if to_start == 0 {
            return Some(0);
        }
        if bytes[to_start - 1].is_ascii_whitespace() {
            let mut ws = to_start;
            while ws > 0 && is_horiz_ws(bytes[ws - 1]) {
                ws -= 1;
            }
            return Some(if ws < to_start { ws } else { to_start - 1 });
        }
    }
    // Case B: ends with whitespace + `"t"` or `"to"` (or bare `"t"`/`"to"` at index 0).
    let tail = &bytes[i..];
    if matches!(tail, b"t" | b"to") {
        if i == 0 {
            return Some(0);
        }
        if bytes[i - 1].is_ascii_whitespace() {
            let mut ws = i;
            while ws > 0 && is_horiz_ws(bytes[ws - 1]) {
                ws -= 1;
            }
            return Some(if ws < i { ws } else { i - 1 });
        }
    }
    None
}

fn extract_attr<'a>(tag: &'a str, attr_name: &str) -> Option<&'a str> {
    let needle = format!("{attr_name}=\"");
    let mut search = 0usize;
    while let Some(rel) = tag[search..].find(&needle) {
        let pos = search + rel;
        // Require word boundary before attr_name.
        if pos == 0 || !tag.as_bytes()[pos - 1].is_ascii_alphanumeric() {
            let val_start = pos + needle.len();
            let val_end = val_start + tag[val_start..].find('"')?;
            return Some(&tag[val_start..val_end]);
        }
        search = pos + needle.len();
    }
    None
}

fn decode_param_value(raw: &str) -> serde_json::Value {
    match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(v) => v,
        Err(_) => serde_json::Value::String(raw.to_owned()),
    }
}

fn normalize_tool_name(emitted: &str, registered: &HashSet<String>) -> Option<String> {
    if registered.contains(emitted) {
        return Some(emitted.to_owned());
    }
    if let Some((head, tail)) = emitted.split_once('.')
        && head == tail
        && registered.contains(head)
    {
        return Some(head.to_owned());
    }
    None
}

fn parse_invokes_from_scoped(
    scoped: &str,
    registered: &HashSet<String>,
    id_prefix: &str,
) -> Vec<ParsedToolCall> {
    let mut calls = Vec::new();
    let mut pos = 0usize;
    while let Some(rel_open) = scoped[pos..].find(INVOKE_OPEN) {
        let open_start = pos + rel_open;
        let after_kw = open_start + INVOKE_OPEN.len();
        // Require tag boundary after `<atem:invoke`.
        if after_kw < scoped.len()
            && !matches!(
                scoped.as_bytes()[after_kw],
                b' ' | b'\t' | b'\n' | b'\r' | b'>' | b'/'
            )
        {
            pos = after_kw;
            continue;
        }
        let Some(rel_gt) = scoped[after_kw..].find('>') else {
            break;
        };
        let tag_end = after_kw + rel_gt;
        let Some(rel_close) = scoped[tag_end + 1..].find(INVOKE_CLOSE) else {
            break;
        };
        let body_start = tag_end + 1;
        let body_end = body_start + rel_close;
        let next_pos = body_end + INVOKE_CLOSE.len();

        let open_tag = &scoped[open_start..=tag_end];
        let invoke_body = &scoped[body_start..body_end];
        if let Some(raw_name) = extract_attr(open_tag, "name")
            && let Some(name) = normalize_tool_name(raw_name, registered)
        {
            let mut args = serde_json::Map::new();
            let mut p_pos = 0usize;
            while let Some(p_rel) = invoke_body[p_pos..].find(PARAM_OPEN) {
                let p_open = p_pos + p_rel;
                let p_after_kw = p_open + PARAM_OPEN.len();
                let Some(p_gt) = invoke_body[p_after_kw..].find('>') else {
                    break;
                };
                let p_tag_end = p_after_kw + p_gt;
                let Some(p_close) = invoke_body[p_tag_end + 1..].find(PARAM_CLOSE) else {
                    break;
                };
                let p_val_start = p_tag_end + 1;
                let p_val_end = p_val_start + p_close;
                let p_tag = &invoke_body[p_open..=p_tag_end];
                if let Some(key) = extract_attr(p_tag, "name") {
                    let raw_val = &invoke_body[p_val_start..p_val_end];
                    args.insert(key.to_owned(), decode_param_value(raw_val));
                }
                p_pos = p_val_end + PARAM_CLOSE.len();
            }
            let call_idx = calls.len();
            let arguments = serde_json::to_string(&serde_json::Value::Object(args))
                .unwrap_or_else(|_| "{}".to_owned());
            calls.push(ParsedToolCall {
                id: format!("{id_prefix}{call_idx}"),
                call_type: "function".to_owned(),
                function: ParsedFunctionCall { name, arguments },
            });
        }
        pos = next_pos;
    }
    calls
}

#[derive(Clone, Debug)]
pub struct MuseGlimmerParser {
    pub enable_thinking: bool,
    raw_accum: String,
    emitted_reasoning_len: usize,
    emitted_content_len: usize,
    emitted_tool_calls: usize,
    completed_tool_calls: Vec<ParsedToolCall>,
    in_reasoning: bool,
    tool_id_prefix: String,
    registered_tools: HashSet<String>,
    tools_enabled: bool,
}

impl MuseGlimmerParser {
    pub fn new(enable_thinking: bool) -> Self {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let full = crate::responses_api::generate_unguessable_prefixed_id("call_", seq);
        let short = &full[..full.len().min(21)];
        Self {
            enable_thinking,
            raw_accum: String::new(),
            emitted_reasoning_len: 0,
            emitted_content_len: 0,
            emitted_tool_calls: 0,
            completed_tool_calls: Vec::new(),
            in_reasoning: false,
            tool_id_prefix: format!("{short}_"),
            registered_tools: HashSet::new(),
            tools_enabled: false,
        }
    }

    pub fn with_tools(enable_thinking: bool, tools: &[serde_json::Value]) -> Result<Self, String> {
        let mut parser = Self::new(enable_thinking);
        for tool in tools {
            if let Some(name) = tool
                .pointer("/function/name")
                .or_else(|| tool.get("name"))
                .and_then(serde_json::Value::as_str)
                && !name.is_empty()
            {
                parser.registered_tools.insert(name.to_owned());
            }
        }
        parser.tools_enabled = !parser.registered_tools.is_empty();
        Ok(parser)
    }

    #[inline]
    pub fn in_reasoning(&self) -> bool {
        self.in_reasoning
    }

    #[inline]
    pub fn emitted_tool_calls_count(&self) -> usize {
        self.emitted_tool_calls
    }

    fn compute_channels(&self, finishing: bool) -> (String, String, Vec<ParsedToolCall>, bool) {
        let messages = iter_messages(&self.raw_accum);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_bodies = Vec::new();
        let mut in_reasoning = false;

        if messages.is_empty() {
            // Unframed text: either no headers exist or the very first header is still
            // streaming in. Never promote unframed ATEM markup to a tool call — tool calls
            // must be scoped to a framed tool recipient header.
            let slice = if finishing {
                self.raw_accum.as_str()
            } else {
                let before_start = self
                    .raw_accum
                    .find(START_TOK)
                    .map_or(self.raw_accum.as_str(), |i| &self.raw_accum[..i]);
                trim_open_body(before_start)
            };
            content.push_str(slice);
        } else {
            let mut last_reasoning_idx = None;
            let mut last_content_idx = None;
            for (idx, msg) in messages.iter().enumerate() {
                match msg.recipient {
                    Some("self") => last_reasoning_idx = Some(idx),
                    None | Some("user") | Some("commentary") => last_content_idx = Some(idx),
                    Some(_) => {}
                }
            }
            if let Some(last) = messages.last() {
                in_reasoning =
                    self.enable_thinking && last.recipient == Some("self") && !last.closed;
            }
            for (idx, msg) in messages.iter().enumerate() {
                match msg.recipient {
                    Some("self") => {
                        if self.enable_thinking {
                            let body =
                                if !finishing && !msg.closed && last_reasoning_idx == Some(idx) {
                                    trim_open_body(msg.body)
                                } else {
                                    msg.body
                                };
                            reasoning.push_str(body);
                        }
                    }
                    None | Some("user") | Some("commentary") => {
                        let body = if !finishing && !msg.closed && last_content_idx == Some(idx) {
                            trim_open_body(msg.body)
                        } else {
                            msg.body
                        };
                        content.push_str(body);
                    }
                    Some("developer") => {}
                    Some(_) => {
                        if self.tools_enabled {
                            tool_bodies.push(msg.body);
                        }
                    }
                }
            }
        }

        let tool_calls = if tool_bodies.is_empty() {
            Vec::new()
        } else {
            let joined = tool_bodies.join("\n");
            parse_invokes_from_scoped(&joined, &self.registered_tools, &self.tool_id_prefix)
        };
        (reasoning, content, tool_calls, in_reasoning)
    }

    fn step(&mut self, finishing: bool) -> (StreamParseDelta, String, String) {
        let (reasoning, content, tool_calls, in_reasoning) = self.compute_channels(finishing);
        self.in_reasoning = if finishing { false } else { in_reasoning };

        let mut delta = StreamParseDelta::default();
        if reasoning.len() > self.emitted_reasoning_len
            && reasoning.is_char_boundary(self.emitted_reasoning_len)
        {
            delta.reasoning_delta = Some(reasoning[self.emitted_reasoning_len..].to_owned());
            self.emitted_reasoning_len = reasoning.len();
        }
        if content.len() > self.emitted_content_len
            && content.is_char_boundary(self.emitted_content_len)
        {
            delta.content_delta = Some(content[self.emitted_content_len..].to_owned());
            self.emitted_content_len = content.len();
        }
        if tool_calls.len() > self.emitted_tool_calls {
            for (idx, call) in tool_calls.iter().enumerate().skip(self.emitted_tool_calls) {
                delta.tool_call_deltas.push(StreamToolCallDelta {
                    index: idx,
                    id: Some(call.id.clone()),
                    name: Some(call.function.name.clone()),
                    arguments_delta: Some(call.function.arguments.clone()),
                });
                delta.completed_tool_calls.push(call.clone());
                self.completed_tool_calls.push(call.clone());
            }
            self.emitted_tool_calls = tool_calls.len();
        }
        (delta, reasoning, content)
    }

    pub fn push_str(&mut self, chunk: &str) -> StreamParseDelta {
        if chunk.is_empty() {
            return StreamParseDelta::default();
        }
        self.raw_accum.push_str(chunk);
        self.step(false).0
    }

    pub fn finish(&mut self) -> (StreamParseDelta, ParsedAssistantTurn) {
        let (delta, reasoning, content) = self.step(true);
        let turn = ParsedAssistantTurn {
            reasoning_content: if reasoning.is_empty() {
                None
            } else {
                Some(reasoning)
            },
            content: if content.is_empty() {
                None
            } else {
                Some(content)
            },
            tool_calls: self.completed_tool_calls.clone(),
        };
        (delta, turn)
    }

    pub fn parse_complete(text: &str, enable_thinking: bool) -> ParsedAssistantTurn {
        let mut p = Self::new(enable_thinking);
        p.push_str(text);
        p.finish().1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::ModelFamily;
    use crate::parser::OutputParser;
    use serde_json::json;

    fn run_chunked(
        mut parser: MuseGlimmerParser,
        text: &str,
        chunk_size: usize,
    ) -> (String, String, Vec<ParsedToolCall>, ParsedAssistantTurn) {
        let mut r_stream = String::new();
        let mut c_stream = String::new();
        let mut t_stream = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for chunk in chars.chunks(chunk_size) {
            let s: String = chunk.iter().collect();
            let d = parser.push_str(&s);
            if let Some(r) = d.reasoning_delta {
                r_stream.push_str(&r);
            }
            if let Some(c) = d.content_delta {
                c_stream.push_str(&c);
            }
            t_stream.extend(d.completed_tool_calls);
        }
        let (d, turn) = parser.finish();
        if let Some(r) = d.reasoning_delta {
            r_stream.push_str(&r);
        }
        if let Some(c) = d.content_delta {
            c_stream.push_str(&c);
        }
        t_stream.extend(d.completed_tool_calls);
        (r_stream, c_stream, t_stream, turn)
    }

    #[test]
    fn reasoning_and_user_answer_stream_without_leaking_markers() {
        let text = " to=self<|message|>Let me think about 2+2.<|eom|><|start|>assistant to=user<|message|>The answer is 4.<|eot|>";
        for chunk_size in [1, 2, 3, 7, 19, text.len()] {
            let (r, c, tools, turn) = run_chunked(MuseGlimmerParser::new(true), text, chunk_size);
            assert_eq!(r, "Let me think about 2+2.", "chunk_size={chunk_size}");
            assert_eq!(c, "The answer is 4.", "chunk_size={chunk_size}");
            assert!(tools.is_empty());
            assert_eq!(
                turn.reasoning_content.as_deref(),
                Some("Let me think about 2+2.")
            );
            assert_eq!(turn.content.as_deref(), Some("The answer is 4."));
            assert!(turn.tool_calls.is_empty());
        }
    }

    #[test]
    fn channel_scoping_ignores_echoed_atem_in_reasoning_and_user_and_parses_tool_channel() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" }, "days": { "type": "integer" } } }
            }
        })];
        let text = concat!(
            " to=self<|message|>Example <atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Fake</atem:parameter></atem:invoke> in CoT.<|eom|>",
            "<|start|>assistant to=get_weather<|message|>",
            "<atem:function_calls>\n",
            "<atem:invoke name=\"get_weather.get_weather\">\n",
            "<atem:parameter name=\"city\">Seattle</atem:parameter>\n",
            "<atem:parameter name=\"days\">3</atem:parameter>\n",
            "<atem:parameter name=\"flag\">true</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls><|eom|>",
            "<|start|>assistant to=user<|message|>Checking weather (not <atem:invoke name=\"bad\"></atem:invoke>).<|eot|>"
        );
        for chunk_size in [1, 3, 11, text.len()] {
            let parser = MuseGlimmerParser::with_tools(true, &tools).unwrap();
            let (r, c, streamed_tools, turn) = run_chunked(parser, text, chunk_size);
            assert!(r.contains("Example <atem:invoke"));
            assert!(c.contains("Checking weather"));
            assert_eq!(streamed_tools.len(), 1, "chunk_size={chunk_size}");
            assert_eq!(turn.tool_calls.len(), 1);
            assert_eq!(turn.tool_calls[0].function.name, "get_weather");
            let args: serde_json::Value =
                serde_json::from_str(&turn.tool_calls[0].function.arguments).unwrap();
            assert_eq!(args, json!({"city": "Seattle", "days": 3, "flag": true}));
        }
    }

    #[test]
    fn unterminated_reasoning_before_bare_tool_header_preserves_tool_call() {
        // Model-side defect documented in vLLM muse_reasoning_parser.py: missing <|eom|>
        // before `to=<tool><|message|>`.
        let tools = vec![json!({"type": "function", "function": {"name": "ping"}})];
        let text = " to=self<|message|>Need to ping now to=ping<|message|><atem:function_calls><atem:invoke name=\"ping\"></atem:invoke></atem:function_calls><|eom|>";
        for chunk_size in [1, 4, text.len()] {
            let parser = MuseGlimmerParser::with_tools(true, &tools).unwrap();
            let (r, c, streamed_tools, turn) = run_chunked(parser, text, chunk_size);
            assert_eq!(r, "Need to ping now", "chunk_size={chunk_size}");
            assert_eq!(c, "", "chunk_size={chunk_size}");
            assert_eq!(streamed_tools.len(), 1);
            assert_eq!(turn.tool_calls[0].function.name, "ping");
            assert_eq!(turn.tool_calls[0].function.arguments, "{}");
        }
    }

    #[test]
    fn output_parser_dispatches_by_model_family() {
        let mut p = OutputParser::new(ModelFamily::MuseGlimmer, true);
        let d1 = p.push_str(" to=self<|message|>hi");
        assert!(p.in_reasoning());
        assert_eq!(d1.reasoning_delta.as_deref(), Some("hi"));
        let d2 = p.push_str("<|eom|><|start|>assistant to=user<|message|>yo<|eot|>");
        assert!(!p.in_reasoning());
        assert_eq!(d2.content_delta.as_deref(), Some("yo"));
        let (_, turn) = p.finish();
        assert_eq!(turn.reasoning_content.as_deref(), Some("hi"));
        assert_eq!(turn.content.as_deref(), Some("yo"));

        let qwen_turn =
            OutputParser::parse_complete(ModelFamily::Qwen3_5, "<think>abc</think>xyz", true);
        assert_eq!(qwen_turn.reasoning_content.as_deref(), Some("abc"));
        assert_eq!(qwen_turn.content.as_deref(), Some("xyz"));
    }

    #[test]
    fn bare_message_and_unframed_text_map_to_content() {
        let bare = MuseGlimmerParser::parse_complete("<|message|>Direct answer<|eot|>", false);
        assert_eq!(bare.reasoning_content, None);
        assert_eq!(bare.content.as_deref(), Some("Direct answer"));

        let unframed = MuseGlimmerParser::parse_complete("Plain fallback text", false);
        assert_eq!(unframed.reasoning_content, None);
        assert_eq!(unframed.content.as_deref(), Some("Plain fallback text"));

        // Unregistered tool names and unframed ATEM when no tools are registered must not
        // emit executable tool calls.
        let unframed_atem = MuseGlimmerParser::parse_complete(
            "<atem:function_calls><atem:invoke name=\"shell\"></atem:invoke></atem:function_calls>",
            false,
        );
        assert!(unframed_atem.tool_calls.is_empty());
        assert!(unframed_atem.content.is_some());

        let allowed = vec![json!({"type": "function", "function": {"name": "ping"}})];
        let mut p = MuseGlimmerParser::with_tools(true, &allowed).unwrap();
        p.push_str(
            " to=shell<|message|><atem:function_calls><atem:invoke name=\"shell\"></atem:invoke></atem:function_calls><|eom|>",
        );
        let (_, turn) = p.finish();
        assert!(turn.tool_calls.is_empty());
    }

    #[test]
    fn commentary_routes_to_content_and_developer_is_non_tool() {
        let allowed = vec![json!({"type": "function", "function": {"name": "get_weather"}})];
        let mut p = MuseGlimmerParser::with_tools(true, &allowed).unwrap();
        let text = concat!(
            " to=self<|message|>Plan tool.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Checking weather now.<|eom|>",
            "<|start|>assistant to=developer<|message|><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Fake</atem:parameter></atem:invoke><|eom|>",
            "<|start|>assistant to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">NYC</atem:parameter></atem:invoke></atem:function_calls><|eom|>"
        );
        let mut streamed_content = String::new();
        for chunk in text.as_bytes().chunks(7) {
            let delta = p.push_str(std::str::from_utf8(chunk).unwrap());
            if let Some(c) = delta.content_delta {
                streamed_content.push_str(&c);
            }
        }
        let (_, turn) = p.finish();
        assert_eq!(turn.reasoning_content.as_deref(), Some("Plan tool."));
        assert_eq!(turn.content.as_deref(), Some("Checking weather now."));
        assert_eq!(streamed_content, "Checking weather now.");
        assert_eq!(turn.tool_calls.len(), 1);
        assert_eq!(turn.tool_calls[0].function.name, "get_weather");
        assert!(turn.tool_calls[0].function.arguments.contains("NYC"));
    }

    #[test]
    fn enable_thinking_false_suppresses_self_reasoning_channel() {
        let mut p = MuseGlimmerParser::new(false);
        let text = " to=self<|message|>Hidden thought.<|eom|><|start|>assistant to=user<|message|>Visible answer.<|eot|>";
        let mut saw_reasoning = false;
        for chunk in text.as_bytes().chunks(5) {
            let delta = p.push_str(std::str::from_utf8(chunk).unwrap());
            if delta.reasoning_delta.is_some() || p.in_reasoning() {
                saw_reasoning = true;
            }
        }
        let (_, turn) = p.finish();
        assert!(!saw_reasoning);
        assert_eq!(turn.reasoning_content, None);
        assert_eq!(turn.content.as_deref(), Some("Visible answer."));
    }

    #[test]
    fn unframed_atem_markup_is_never_promoted_to_tool_call() {
        let tools = vec![serde_json::json!({"function": {"name": "get_weather"}})];
        let mut p = MuseGlimmerParser::with_tools(true, &tools).unwrap();
        let text = "Here is an example: <atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">NYC</atem:parameter></atem:invoke></atem:function_calls>";
        let _ = p.push_str(text);
        let (_, turn) = p.finish();
        assert!(turn.tool_calls.is_empty());
        assert_eq!(turn.content.as_deref(), Some(text));
    }

    #[test]
    fn multibyte_utf8_near_header_boundaries_never_panics() {
        let mut p = MuseGlimmerParser::new(true);
        let full = "to=self<|message|>Let Q ∈ ℝ^{N×d}, K ∈ ℝ^{N×d} — check 🚀中文<|eot|><|start|>assistant to=user<|message|>Q ∈ ℝ^{N×d} → done.";
        for ch in full.chars() {
            let mut buf = [0u8; 4];
            let _ = p.push_str(ch.encode_utf8(&mut buf));
        }
        let (_, turn) = p.finish();
        assert_eq!(
            turn.reasoning_content.as_deref(),
            Some("Let Q ∈ ℝ^{N×d}, K ∈ ℝ^{N×d} — check 🚀中文")
        );
        assert_eq!(turn.content.as_deref(), Some("Q ∈ ℝ^{N×d} → done."));
    }
}
