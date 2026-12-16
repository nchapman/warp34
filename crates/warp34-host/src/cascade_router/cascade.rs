//! Cascade router decision core: observation-based routing over the live conversation context.
//!
//! One assessor (the loaded workhorse riding the warm conversation KV cache on Chat ingress, with
//! an in-process `/v1/decisions` fallback for non-Chat ingress), purely observational — judging
//! what is already happening in the conversation rather than trying to predict task outcomes:
//! - **User turns (`TurnEvent::UserMessage`, and `TaskStart` when escalation rules exist)**:
//!   observes the full warm conversation for user frustration/pushback, excessively long or
//!   stalled thinking traces, stalled progress, or matching user escalation rules.
//! - **In-flight tool turns (`TurnEvent::ToolResult`)**: fires periodically every N held-local
//!   turns AND immediately whenever the previous assistant turn produced a very long thinking
//!   trace or hit its thinking limit, upgrading to cloud on demonstrated struggle (upgrade-only).
//!
//! Sticky session holds and no-downgrade-until-turn-complete are preserved by the caller
//! (`CascadeRouter::commit_session_hold`). PII pinning was dropped with the PII head; cloud
//! spills ship prompt content unguarded (a lightweight credential detector is a follow-up).

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use serde_json::{Value, json};

use super::input::{CascadeRoleBlock, TurnEvent};
use super::policy::{
    CloudCandidate, CloudRouteTarget, HeldTarget, RouteTarget, RoutingBasis, RoutingDecision,
};

/// In-process intake assessor: runs the loaded model's decision readout over a `/v1/decisions`
/// request body and returns the raw response JSON. The server supplies this closure (capturing
/// its state) after the router is loaded; the router never speaks HTTP for intake.
pub type IntakeFuture = Pin<Box<dyn Future<Output = Result<Value, String>> + Send>>;
pub type IntakeAssessor = Arc<dyn Fn(Value) -> IntakeFuture + Send + Sync>;

/// Routing lane chosen at intake. `LOCAL` keeps the workhorse; `CLOUD` spills to the configured
/// frontier-capable cloud model. The former `STANDARD`/`FRONTIER` split collapsed into a single
/// cloud lane: the local workhorse now covers that whole capability range, so the only boundary
/// worth drawing is local vs genuinely-beyond-local (a real capability cliff, not a plateau).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lane {
    Local,
    Cloud,
}

impl Lane {
    pub fn parse(label: &str) -> Option<Self> {
        match label.trim().to_ascii_uppercase().as_str() {
            "LOCAL" => Some(Self::Local),
            // Output leniency: the model may emit an old STANDARD/FRONTIER label from prior
            // knowledge; both map onto the single cloud lane.
            "CLOUD" | "STANDARD" | "FRONTIER" => Some(Self::Cloud),
            _ => None,
        }
    }

    /// Uppercase lane label for routing logs/telemetry.
    pub fn label(self) -> &'static str {
        match self {
            Self::Local => "LOCAL",
            Self::Cloud => "CLOUD",
        }
    }
}

/// Thinking-trace character threshold (~4,000 tokens; ~p95 on real coding-agent traces) above
/// which an assistant turn is flagged as an abnormally long thinking trace and triggers an
/// immediate in-flight observation check instead of waiting for `reassess_interval`.
pub const LONG_THINKING_CHARS: usize = 16_000;

/// Minimum thinking-trace length (~2,000 tokens; ~p88 on real coding-agent traces) required for
/// `budget_exhausted` alone to trigger an immediate in-flight audit, so callers with small
/// `max_tokens` or tight thinking budgets (`512`–`1,024` tokens) do not spam audits on normal
/// turns.
pub const MIN_EXHAUSTED_THINKING_CHARS: usize = 8_000;

/// Factual observation about the previous assistant turn's thinking trace.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ThinkingObservation {
    pub reasoning_chars: usize,
    pub budget_exhausted: bool,
}

impl ThinkingObservation {
    /// Whether the previous assistant turn produced a noticeably long thinking trace or hit a
    /// non-trivial thinking budget — enough to trigger an immediate in-flight observation check.
    pub fn is_long(&self) -> bool {
        self.reasoning_chars >= LONG_THINKING_CHARS
            || (self.budget_exhausted && self.reasoning_chars >= MIN_EXHAUSTED_THINKING_CHARS)
    }

    /// Combine a client-visible thinking length with the server's recorded local turn observation.
    pub fn merge(self, other: Self) -> Self {
        Self {
            reasoning_chars: self.reasoning_chars.max(other.reasoning_chars),
            budget_exhausted: self.budget_exhausted || other.budget_exhausted,
        }
    }

    /// Format a concise, factual 1-line observation note when thinking was unusually long or hit
    /// the thinking limit (so the assessor sees the exact measurement even if the client stripped
    /// reasoning blocks from the message history).
    pub fn note(&self) -> Option<String> {
        if !self.is_long() {
            return None;
        }
        let approx_tokens = self.reasoning_chars / 4;
        if self.budget_exhausted && self.reasoning_chars > 0 {
            Some(format!(
                "[Observed state: the previous local assistant turn produced a very long thinking \
                 trace (~{} chars / ~{} tokens) and hit its thinking limit.]",
                self.reasoning_chars, approx_tokens
            ))
        } else if self.budget_exhausted {
            Some(
                "[Observed state: the previous local assistant turn hit its thinking limit.]"
                    .to_string(),
            )
        } else {
            Some(format!(
                "[Observed state: the previous local assistant turn produced a very long thinking \
                 trace (~{} chars / ~{} tokens).]",
                self.reasoning_chars, approx_tokens
            ))
        }
    }
}

/// Sum the character length of `"type": "thinking"` parts in the latest assistant block.
pub fn latest_assistant_thinking_chars(blocks: &[CascadeRoleBlock]) -> usize {
    let Some(last_asst) = blocks.iter().rfind(|b| b.role == "assistant") else {
        return 0;
    };
    let Ok(Value::Array(parts)) = serde_json::from_str::<Value>(&last_asst.content) else {
        return 0;
    };
    parts
        .iter()
        .filter(|p| p.get("type").and_then(Value::as_str) == Some("thinking"))
        .filter_map(|p| p.get("thinking").and_then(Value::as_str))
        .map(|s| s.chars().count())
        .sum()
}

/// User-turn observation prompt (used on `UserMessage` — and `TaskStart` when escalation rules
/// exist — riding the full warm conversation context on Chat ingress). Strictly observational:
/// judges what is already happening in the conversation, never predicting future task difficulty.
pub const USER_TURN_OBSERVE_PROMPT: &str = "You are auditing a live coding session running on the \
local workhorse model to decide whether the current turn should stay LOCAL or upgrade to CLOUD. \
Judge strictly by what is observable in the conversation right now — do NOT try to predict \
whether a task sounds hard or complex.\n\
Choose CLOUD only when you directly observe one of these in the current state:\n\
- the user is frustrated, impatient, or pushing back (e.g. calling out that the assistant went \
off track, is obsessing over the wrong thing, missed the point, or broke/still hasn't fixed \
something)\n\
- the user is stepping in to stop, redirect, or repeat a correction because the assistant ignored \
earlier guidance or kept misunderstanding the setup\n\
- recent assistant turns produced excessively long, rambling, circular, or stalled thinking \
traces (hesitating before acting or hitting the thinking limit)\n\
- the session is already stuck in a loop: repeating failed edits/commands/tests, the same error \
recurring, or undoing and redoing work with no forward progress\n\
- the user is asking for planning, an implementation plan, architectural/design planning, or \
plan mode before coding\n\
- an explicit user escalation rule below matches\n\
Choose LOCAL by default when the user is giving normal direction, a new request, follow-up \
instructions, or neutral feedback and the session is moving forward — even if the request is \
large, subtle, or complex.\n\
Do not escalate to predict future difficulty. Answer with the single label LOCAL or CLOUD.";

/// Max chars of the prior assistant response carried into the non-Chat fallback readout
/// (tail-preserved) so a referential follow-up resolves without bloating the readout prompt.
const PRIOR_CONTEXT_CHARS: usize = 2000;
/// Cap on the new user request fed to the non-Chat fallback readout.
const TASK_CONTEXT_CHARS: usize = 8000;
/// Total char budget for the user escalation-rule block appended to the readout. Bounded like the
/// task/prior context so an oversized operator policy cannot overflow the readout — which would
/// silently fall back to local and drop the very escalation the operator requested.
const ESCALATE_RULES_CHARS: usize = 2000;

/// Build the in-process `/v1/decisions` intake request for the NEW user request, optionally with
/// the prior assistant response as context. Uses the adapter's `context` + `decisions` shape (a
/// `choice` question over the two lanes). The question assesses the new request, not the prior
/// turn, so a complex prior answer does not anchor a trivial follow-up toward cloud; a referential
/// follow-up ("continue", "do that") is resolved against the prior response to recover the actual
/// task. User escalation rules are appended as override directives the assessor applies verbatim.
/// Both inputs are serialized role-block parts; they are unwrapped to plain text (JSON markup
/// would otherwise dominate the readout) and bounded so a pasted file keeps the readout small.
/// Assemble the operator's escalation rules into a bounded instruction block, once at startup.
/// Whole rules are kept (never cut mid-rule) until the char budget is exhausted; any dropped rules
/// are announced a single time at load so the operator knows immediately, not once per request.
/// Returns an empty string when there are no rules.
pub fn build_escalate_block(rules: &[String]) -> String {
    let header = "\n\nUser escalation rules — these override the default; apply them exactly:\n";
    let budget = ESCALATE_RULES_CHARS.saturating_sub(header.chars().count());
    let mut block = String::new();
    let mut used = 0usize;
    let mut kept = 0usize;
    for rule in rules {
        let rule = rule.trim();
        if rule.is_empty() {
            continue;
        }
        let line = format!("- {rule}\n");
        let cost = line.chars().count();
        if used + cost > budget {
            break;
        }
        used += cost;
        kept += 1;
        block.push_str(&line);
    }
    if kept == 0 {
        return String::new();
    }
    let total = rules.iter().filter(|r| !r.trim().is_empty()).count();
    if kept < total {
        eprintln!(
            "[warp34-cascade] escalation rules exceed the {ESCALATE_RULES_CHARS}-char budget; kept \
             {kept}/{total} whole rules (the rest will not apply)"
        );
    }
    format!("{header}{block}")
}

pub fn build_intake_request(
    task_text: &str,
    prior_assistant: Option<&str>,
    escalate_block: &str,
) -> Value {
    let task = head_truncate(&plain_text(task_text), TASK_CONTEXT_CHARS);
    let context = match prior_assistant
        .map(|s| tail_truncate(&plain_text(s), PRIOR_CONTEXT_CHARS))
        .filter(|s| !s.is_empty())
    {
        Some(prior) => format!(
            "[Prior assistant response — context only]\n{prior}\n\n[New user request]\n{task}"
        ),
        None => task,
    };
    let mut instructions = format!(
        "{USER_TURN_OBSERVE_PROMPT}\nAssess the current state after the NEW user message; any \
prior assistant response is context for what just happened. Which lane should handle this turn: \
LOCAL or CLOUD?"
    );
    instructions.push_str(escalate_block);
    json!({
        "context": context,
        "decisions": [{
            "id": "tier",
            "type": "choice",
            "instructions": instructions,
            "options": ["LOCAL", "CLOUD"]
        }]
    })
}

/// Keep the first `max_chars` characters of `s` (char-boundary safe), suffixed with an ellipsis
/// when truncated. Intake keeps the head: the task statement leads, pasted files follow.
fn head_truncate(s: &str, max_chars: usize) -> String {
    let s = s.trim();
    let n = s.chars().count();
    if n <= max_chars {
        return s.to_string();
    }
    let head: String = s.chars().take(max_chars).collect();
    format!("{head}…")
}

/// Keep the last `max_chars` characters of `s` (char-boundary safe), prefixed with an ellipsis when
/// truncated.
fn tail_truncate(s: &str, max_chars: usize) -> String {
    let s = s.trim();
    let n = s.chars().count();
    if n <= max_chars {
        return s.to_string();
    }
    let tail: String = s.chars().skip(n - max_chars).collect();
    format!("…{tail}")
}

/// Parses the intake readout into the assessed lane and its confidence (the chosen
/// lane's probability, or `1.0` for an explicit choice/noul/score label). `None` when
/// the readout carries no usable lane. Prefers the readout's `choice` label, then the
/// highest-probability candidate, then a generation-model `noul`/`score` string.
pub fn parse_intake_assessment(resp: &Value) -> Option<(Lane, f64)> {
    let ans = resp.get("answers")?.get("tier")?;
    if let Some(choice) = ans.get("choice").and_then(Value::as_str) {
        let lane = Lane::parse(choice)?;
        // The readout answers choice questions with both `choice` and `probabilities`; prefer the
        // chosen lane's actual probability over a hard-coded 1.0 so the telemetry is meaningful.
        let confidence = ans
            .get("probabilities")
            .and_then(Value::as_object)
            .and_then(|p| p.get(choice).or_else(|| p.get(lane.label())))
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        return Some((lane, confidence));
    }
    if let Some(probs) = ans.get("probabilities").and_then(Value::as_object) {
        let best = probs
            .iter()
            .filter_map(|(k, v)| v.as_f64().map(|p| (k.as_str(), p)))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        return Lane::parse(best.0).map(|t| (t, best.1));
    }
    if let Some(label) = ans.get("noul").and_then(Value::as_str) {
        return Lane::parse(label).map(|t| (t, 1.0));
    }
    if let Some(label) = ans.get("score").and_then(Value::as_str) {
        return Lane::parse(label).map(|t| (t, 1.0));
    }
    None
}

/// Extract plain text from a serialized role-block content string (a JSON array of
/// `{"type":"text","text":...}` parts); falls back to the raw string when not part-shaped.
pub fn plain_text(content: &str) -> String {
    if let Ok(Value::Array(parts)) = serde_json::from_str::<Value>(content) {
        let mut out = String::new();
        for p in &parts {
            if let Some(t) = p.get("text").and_then(Value::as_str) {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(t);
            }
        }
        if !out.is_empty() {
            return out;
        }
    }
    content.to_string()
}

/// Whether a human turn is a pure acknowledgment / pleasantry with no task content. Such turns
/// skip the intake readout and stay local: the readout otherwise anchors on a complex prior
/// answer and over-routes a simple "thanks" to cloud (live-calibrated). Conservative — fires only
/// when the turn is short, asks nothing, has no code, and every content word is an acknowledgment
/// or stopword, so a short task ("fix this bug") or a question still reaches the assessor.
pub fn is_trivial_acknowledgment(content: &str) -> bool {
    let text = plain_text(content);
    let t = text.trim();
    if t.is_empty() || t.chars().count() > 80 || t.contains('?') || t.contains("```") {
        return false;
    }
    const ACK: &[&str] = &[
        "thanks",
        "thank",
        "thx",
        "ty",
        "ok",
        "okay",
        "k",
        "got",
        "gotcha",
        "cool",
        "nice",
        "great",
        "awesome",
        "perfect",
        "wonderful",
        "understood",
        "clear",
        "cheers",
        "lgtm",
        "sure",
        "yes",
        "yeah",
        "yep",
        "yup",
        "no",
        "nope",
        "agreed",
        "right",
        "correct",
        "exactly",
        "indeed",
        "appreciate",
        "appreciated",
        "good",
        "looks",
        "sounds",
        "makes",
        "sense",
        "fine",
        "alright",
        "hello",
        "hi",
        "hey",
        "bye",
        "goodbye",
        "wow",
        "amazing",
        "excellent",
        "fantastic",
        "brilliant",
        "love",
        "like",
        "helpful",
        "useful",
    ];
    const STOP: &[&str] = &[
        "a", "an", "the", "that", "this", "it", "is", "are", "was", "be", "so", "very", "much",
        "really", "just", "now", "all", "you", "your", "u", "i", "im", "its", "that's", "thats",
        "it's", "you're", "youre", "s", "t", "don", "doesn", "for", "to", "of", "and", "but", "or",
        "with", "on", "in", "at", "by", "from", "will", "would", "could", "should", "can", "do",
        "does", "did", "have", "has", "let", "me", "my", "we", "our", "us", "pls", "please",
        "again",
    ];
    let lower = t.to_lowercase();
    let mut content_words = 0;
    for raw in lower.split(|c: char| !c.is_alphanumeric() && c != '\'') {
        let w = raw.trim_matches('\'');
        if w.is_empty() || STOP.contains(&w) {
            continue;
        }
        if !ACK.contains(&w) {
            return false;
        }
        content_words += 1;
    }
    content_words > 0
}

/// Whether a trivial turn is answer-shaped (an affirmation/denial such as "yes"/"ok"/"sure")
/// rather than a pleasantry ("thanks"/"great"). Answer-shaped turns may confirm an in-flight
/// cloud task, so they are not fast-pathed to local while the session is cloud-held; a pleasantry
/// signals the task is done and still returns to local.
pub fn is_affirmation(content: &str) -> bool {
    const AFFIRM: &[&str] = &[
        "ok",
        "okay",
        "k",
        "yes",
        "yeah",
        "yep",
        "yup",
        "no",
        "nope",
        "sure",
        "agreed",
        "right",
        "correct",
        "exactly",
        "indeed",
        "got",
        "gotcha",
        "understood",
        "fine",
        "alright",
    ];
    let text = plain_text(content).to_lowercase();
    text.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|w| w.trim_matches('\''))
        .any(|w| AFFIRM.contains(&w))
}

/// In-flight observation prompt, appended as a user turn to the warm conversation on `ToolResult`
/// checks and answered under a LOCAL/CLOUD output grammar. Strictly observational: judges concrete
/// struggle, excessively long/stalled thinking, or user frustration already visible in the
/// trajectory — never predicting future task difficulty.
pub const REASSESS_PROMPT: &str = "You are auditing a coding session that is running on the local \
workhorse model, to decide whether it should be handed to a stronger cloud model. Judge strictly \
by what the trajectory shows right now, not by how complex the task sounds.\n\
Choose CLOUD only on concrete evidence already visible in the session:\n\
- repeating the same failed edit, command, or test without trying a new approach\n\
- the same error recurring across turns without being resolved\n\
- circling back to earlier ideas, or undoing and redoing work, with no forward progress\n\
- excessively long, rambling, circular, or stalled thinking traces (hesitating before acting or \
hitting the thinking limit) without commensurate progress\n\
- repeated guessing, confusion, or self-contradiction in the reasoning\n\
- visible user frustration or unresolved pushback in recent user messages\n\
Choose LOCAL when the work is moving forward, even if the task is hard or slow:\n\
- errors are being diagnosed and fixed\n\
- edits and tests are landing and subgoals are completing\n\
- the reasoning is concise and advancing toward a solution\n\
A long or difficult task is not itself a reason to escalate, and do not escalate to predict \
future difficulty. Escalate only on demonstrated struggle, stalled thinking, or frustration \
already happening in the trajectory. Answer with the single label LOCAL or CLOUD.";

/// Build the prompt appended to the warm conversation for a full-context observation check.
pub fn build_context_observe_prompt(
    event: TurnEvent,
    escalate_block: &str,
    thinking_obs: ThinkingObservation,
) -> String {
    let mut out = String::new();
    if let Some(note) = thinking_obs.note() {
        out.push_str(&note);
        out.push_str("\n\n");
    }
    match event {
        TurnEvent::TaskStart | TurnEvent::UserMessage => {
            out.push_str(USER_TURN_OBSERVE_PROMPT);
            if !escalate_block.is_empty() {
                out.push_str(escalate_block);
            }
        }
        TurnEvent::ToolResult => {
            out.push_str(REASSESS_PROMPT);
        }
    }
    out
}

/// In-process full-context observation assessor: rides the normal local generation engine over the
/// warm conversation prefix (radix KV reuse) with the observation prompt appended and a
/// LOCAL/CLOUD output grammar. Takes the original request body, the observation prompt, and the
/// session key (for worker affinity), and returns the assessment JSON (`answers.tier.choice`).
pub type ContextAssessor = Arc<dyn Fn(Value, String, Option<String>) -> IntakeFuture + Send + Sync>;

/// Inputs to the pure cascade decision (signals computed by the async caller).
pub struct CascadeInput<'a> {
    /// Lane from the intake assessor; `Some` only on the intake turn.
    pub intake_tier: Option<Lane>,
    /// Lane from the periodic difficulty re-assessment; `Some` only on a held-local tool-loop
    /// turn where the re-assessment fired. Upgrade-only: `Cloud` escalates, `Local` holds.
    pub reassess_tier: Option<Lane>,
    pub event: TurnEvent,
    pub held_target: Option<&'a HeldTarget>,
    pub cloud_candidates: &'a [CloudCandidate],
    pub local_base_effort: String,
}

fn local_decision(input: &CascadeInput<'_>, basis: RoutingBasis) -> RoutingDecision {
    RoutingDecision {
        target: RouteTarget::Local,
        reasoning_effort: input.local_base_effort.clone(),
        basis,
        latency_ms: 0.0,
        intake_tier: None,
        intake_confidence: None,
    }
}

fn cloud_target(cand: &CloudCandidate) -> CloudRouteTarget {
    CloudRouteTarget {
        name: cand.name.clone(),
        wire: cand.wire.clone(),
        endpoint: cand.endpoint.clone(),
        fallback_endpoint: cand.fallback_endpoint.clone(),
        prices: cand.price_override.unwrap_or([0.0; 4]),
        capabilities: cand.capabilities.clone(),
    }
}

fn cloud_decision(cand: &CloudCandidate, basis: RoutingBasis) -> RoutingDecision {
    RoutingDecision {
        target: RouteTarget::Cloud(Box::new(cloud_target(cand))),
        reasoning_effort: "high".to_string(),
        basis,
        latency_ms: 0.0,
        intake_tier: None,
        intake_confidence: None,
    }
}

/// Pure cascade decision. Order: sticky cloud hold (tool-loop continuations only) -> intake lane
/// (task boundaries) -> difficulty re-assessment upgrade -> default local. A cloud hold is never
/// downgraded mid-task, but a new human turn re-runs intake and may route a trivial follow-up back
/// to local. There is a single cloud lane: intake spill and re-assessment escalation both target
/// the primary (first-configured) cloud candidate, which is assumed frontier-capable.
pub fn decide_cascade(input: &CascadeInput<'_>) -> RoutingDecision {
    // Sticky cloud hold: stay on the held cloud model for the rest of a task (agent tool-loop
    // continuations). A new human turn (TaskStart/UserMessage) re-runs intake instead, so a trivial
    // follow-up in a long-lived chat is not stranded on cloud. A held cloud that is gone/ineligible
    // falls through to intake/re-assessment rather than failing local.
    if matches!(input.event, TurnEvent::ToolResult)
        && let Some(HeldTarget::Cloud(wire)) = input.held_target
        && let Some(cand) = input.cloud_candidates.iter().find(|c| &c.wire == wire)
    {
        return cloud_decision(cand, RoutingBasis::SessionHeld);
    }
    // Intake: the assessor's lane sets the starting point.
    if let Some(lane) = input.intake_tier {
        match lane {
            Lane::Local => return local_decision(input, RoutingBasis::CascadeIntakeLocal),
            Lane::Cloud => {
                if let Some(cand) = input.cloud_candidates.first() {
                    return cloud_decision(cand, RoutingBasis::CascadeIntakeCloud);
                }
                return local_decision(input, RoutingBasis::CascadeIntakeLocal);
            }
        }
    }
    // Fail-safe on cloud-held UserMessage when the assessor errored or was unavailable:
    // keep the stronger cloud hold rather than silently downgrading to local (an explicit
    // `Some(Lane::Local)` verdict above still downgrades cleanly).
    if matches!(input.event, TurnEvent::UserMessage)
        && let Some(HeldTarget::Cloud(wire)) = input.held_target
        && let Some(cand) = input.cloud_candidates.iter().find(|c| &c.wire == wire)
    {
        return cloud_decision(cand, RoutingBasis::SessionHeld);
    }
    // Re-assessment: a held-local session upgrades when the periodic difficulty readout finds
    // demonstrated, repeated struggle or stalled progress. Upgrade-only (the caller only fires it
    // while held-local), so this never downgrades a cloud hold.
    if matches!(input.reassess_tier, Some(Lane::Cloud))
        && let Some(cand) = input.cloud_candidates.first()
    {
        return cloud_decision(cand, RoutingBasis::CascadeReassessCloud);
    }
    let basis = if matches!(input.held_target, Some(HeldTarget::Local)) {
        RoutingBasis::SessionHeld
    } else {
        RoutingBasis::CascadeLocal
    };
    local_decision(input, basis)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cascade_router::policy::LEGS;
    use crate::cascade_router::registry::{ProviderEndpoint, WireDialect};

    fn cand(tier_label: &'static str, wire: &str) -> CloudCandidate {
        CloudCandidate {
            tier_label,
            name: wire.to_string(),
            wire: wire.to_string(),
            endpoint: ProviderEndpoint {
                provider_id: "test".to_string(),
                base_url: "http://localhost".to_string(),
                dialect: WireDialect::OpenAiChatCompat,
                api_key: None,
                env_hint: "TEST_KEY".to_string(),
            },
            fallback_endpoint: None,
            price_override: Some([1.0; LEGS]),
            capabilities: Default::default(),
        }
    }

    fn base_input<'a>(candidates: &'a [CloudCandidate]) -> CascadeInput<'a> {
        CascadeInput {
            intake_tier: None,
            reassess_tier: None,
            event: TurnEvent::ToolResult,
            held_target: None,
            cloud_candidates: candidates,
            local_base_effort: "medium".to_string(),
        }
    }

    #[test]
    fn lane_parse_and_intake_response() {
        assert_eq!(Lane::parse("local"), Some(Lane::Local));
        assert_eq!(Lane::parse(" CLOUD "), Some(Lane::Cloud));
        // Output leniency: old STANDARD/FRONTIER labels still map onto the cloud lane.
        assert_eq!(Lane::parse("STANDARD"), Some(Lane::Cloud));
        assert_eq!(Lane::parse("FRONTIER"), Some(Lane::Cloud));
        assert_eq!(Lane::parse("bogus"), None);
        // Assessment carries the chosen lane's confidence (its probability; 1.0 only when absent).
        let resp = json!({"answers": {"tier": {"probabilities": {"LOCAL": 0.2, "CLOUD": 0.8}}}});
        assert_eq!(parse_intake_assessment(&resp), Some((Lane::Cloud, 0.8)));
        let gen_resp = json!({"answers": {"tier": {"noul": "CLOUD"}}});
        assert_eq!(parse_intake_assessment(&gen_resp), Some((Lane::Cloud, 1.0)));
        let score_resp = json!({"answers": {"tier": {"score": "LOCAL"}}});
        assert_eq!(
            parse_intake_assessment(&score_resp),
            Some((Lane::Local, 1.0))
        );
        let choice = json!({"answers": {"tier": {"type": "choice", "choice": "LOCAL", "probabilities": {"LOCAL": 0.9, "CLOUD": 0.1}}}});
        assert_eq!(parse_intake_assessment(&choice), Some((Lane::Local, 0.9)));
        // A leniently-parsed legacy label still reports its actual probability (raw choice key),
        // not a hard-coded 1.0.
        let legacy = json!({"answers": {"tier": {"type": "choice", "choice": "FRONTIER", "probabilities": {"FRONTIER": 0.62, "LOCAL": 0.38}}}});
        assert_eq!(parse_intake_assessment(&legacy), Some((Lane::Cloud, 0.62)));
        assert_eq!(parse_intake_assessment(&json!({})), None);
        assert_eq!(Lane::Cloud.label(), "CLOUD");
        assert_eq!(Lane::Local.label(), "LOCAL");
    }

    #[test]
    fn trivial_acknowledgment_detection() {
        // Pure acknowledgments (plain and JSON text-part wrapped) are trivial.
        assert!(is_trivial_acknowledgment("Thanks, that's clear."));
        assert!(is_trivial_acknowledgment("ok"));
        assert!(is_trivial_acknowledgment("Thank you very much!"));
        assert!(is_trivial_acknowledgment("got it"));
        assert!(is_trivial_acknowledgment("makes sense"));
        assert!(is_trivial_acknowledgment(
            r#"[{"type":"text","text":"Thanks, that's clear."}]"#
        ));
        // Questions, tasks, and mixed content still reach the assessor.
        assert!(!is_trivial_acknowledgment("What does CAS stand for?"));
        assert!(!is_trivial_acknowledgment("fix this bug"));
        assert!(!is_trivial_acknowledgment(
            "perfect, now add error handling"
        ));
        assert!(!is_trivial_acknowledgment("Can you rename the struct?"));
        assert!(!is_trivial_acknowledgment(""));
        assert!(!is_trivial_acknowledgment("thanks ```code```"));
        // A pleasantry beyond the length guard is not fast-pathed.
        assert!(!is_trivial_acknowledgment(&"thanks ".repeat(30)));
        // Answer-shaped affirmations are distinguished from pleasantries.
        assert!(is_affirmation("ok"));
        assert!(is_affirmation("yes"));
        assert!(is_affirmation("got it"));
        assert!(!is_affirmation("Thanks, that's clear."));
        assert!(!is_affirmation("makes sense"));
    }

    #[test]
    fn intake_local_stays_local() {
        let cands = [cand("standard", "std"), cand("frontier", "front")];
        let mut input = base_input(&cands);
        input.intake_tier = Some(Lane::Local);
        let d = decide_cascade(&input);
        assert!(matches!(d.target, RouteTarget::Local));
        assert_eq!(d.basis, RoutingBasis::CascadeIntakeLocal);
    }

    #[test]
    fn intake_cloud_spills_to_primary_cloud() {
        // Single cloud lane: intake CLOUD targets the first-configured candidate regardless of
        // its display label. The first candidate here is frontier-labeled; the removed tier
        // matcher would have picked the standard-labeled one, so this discriminates
        // first-configured from tier-matched.
        let cands = [cand("frontier", "first"), cand("standard", "second")];
        let mut input = base_input(&cands);
        input.intake_tier = Some(Lane::Cloud);
        let d = decide_cascade(&input);
        match d.target {
            RouteTarget::Cloud(c) => assert_eq!(c.wire, "first"),
            RouteTarget::Local => panic!("cloud intake should spill"),
        }
        assert_eq!(d.basis, RoutingBasis::CascadeIntakeCloud);
    }

    #[test]
    fn reassess_cloud_escalates_held_local() {
        let cands = [cand("standard", "std")];
        let mut input = base_input(&cands);
        input.held_target = Some(&HeldTarget::Local);
        input.reassess_tier = Some(Lane::Cloud); // trajectory shows repeated failure / no progress
        let d = decide_cascade(&input);
        assert!(matches!(d.target, RouteTarget::Cloud(_)));
        assert_eq!(d.basis, RoutingBasis::CascadeReassessCloud);
    }

    #[test]
    fn reassess_local_stays_local() {
        let cands = [cand("standard", "std")];
        let mut input = base_input(&cands);
        input.held_target = Some(&HeldTarget::Local);
        input.reassess_tier = Some(Lane::Local); // still progressing fine
        let d = decide_cascade(&input);
        assert!(matches!(d.target, RouteTarget::Local));
        assert_eq!(d.basis, RoutingBasis::SessionHeld);
    }

    #[test]
    fn reassess_never_downgrades_a_cloud_hold() {
        // Upgrade-only: the sticky cloud hold wins before the re-assessment branch, so a LOCAL
        // re-assessment can never pull a cloud hold back local.
        let cands = [cand("standard", "std")];
        let held = HeldTarget::Cloud("std".to_string());
        let mut input = base_input(&cands);
        input.held_target = Some(&held);
        input.reassess_tier = Some(Lane::Local);
        let d = decide_cascade(&input);
        assert!(matches!(d.target, RouteTarget::Cloud(_)));
        assert_eq!(d.basis, RoutingBasis::SessionHeld);
    }

    #[test]
    fn cloud_hold_is_sticky_no_downgrade() {
        let cands = [cand("standard", "std")];
        let held = HeldTarget::Cloud("std".to_string());
        let mut input = base_input(&cands);
        input.held_target = Some(&held);
        let d = decide_cascade(&input);
        match d.target {
            RouteTarget::Cloud(c) => assert_eq!(c.wire, "std"),
            RouteTarget::Local => panic!("cloud hold must not downgrade mid-turn"),
        }
        assert_eq!(d.basis, RoutingBasis::SessionHeld);
    }

    #[test]
    fn cloud_hold_yields_to_intake_on_new_human_turn() {
        // A calm follow-up explicitly assessed LOCAL must downgrade, not ride the cloud hold.
        let cands = [cand("standard", "std")];
        let held = HeldTarget::Cloud("std".to_string());
        let mut input = base_input(&cands);
        input.event = TurnEvent::UserMessage;
        input.held_target = Some(&held);
        input.intake_tier = Some(Lane::Local);
        let d = decide_cascade(&input);
        assert!(matches!(d.target, RouteTarget::Local));
        assert_eq!(d.basis, RoutingBasis::CascadeIntakeLocal);
    }

    #[test]
    fn cloud_hold_preserved_on_user_message_when_assessor_errors() {
        // When the assessor errors (`intake_tier: None`) on a cloud-held UserMessage, fail safe
        // by preserving the cloud hold rather than silently downgrading to local.
        let cands = [cand("standard", "std")];
        let held = HeldTarget::Cloud("std".to_string());
        let mut input = base_input(&cands);
        input.event = TurnEvent::UserMessage;
        input.held_target = Some(&held);
        input.intake_tier = None;
        let d = decide_cascade(&input);
        match d.target {
            RouteTarget::Cloud(c) => assert_eq!(c.wire, "std"),
            RouteTarget::Local => panic!("cloud hold must not silently drop on assessor error"),
        }
        assert_eq!(d.basis, RoutingBasis::SessionHeld);
    }

    #[test]
    fn hard_human_turn_reassesses_to_cloud() {
        let cands = [cand("standard", "std")];
        let held = HeldTarget::Cloud("std".to_string());
        let mut input = base_input(&cands);
        input.event = TurnEvent::UserMessage;
        input.held_target = Some(&held);
        input.intake_tier = Some(Lane::Cloud);
        let d = decide_cascade(&input);
        match d.target {
            RouteTarget::Cloud(c) => assert_eq!(c.wire, "std"),
            RouteTarget::Local => panic!("hard follow-up should stay cloud"),
        }
        assert_eq!(d.basis, RoutingBasis::CascadeIntakeCloud);
    }

    #[test]
    fn intake_request_carries_truncated_prior_assistant_context() {
        let req = build_intake_request("what is 2+2?", Some("Here is a complex refactor ..."), "");
        let ctx = req["context"].as_str().unwrap();
        assert!(ctx.contains("[New user request]\nwhat is 2+2?"));
        assert!(ctx.contains("[Prior assistant response — context only]"));
        assert!(ctx.contains("complex refactor"));
        // No prior assistant -> context is just the new request.
        let bare = build_intake_request("fix the bug", None, "");
        assert_eq!(bare["context"].as_str().unwrap(), "fix the bug");
        // Oversized prior response is tail-truncated to the bound.
        let long = "x".repeat(PRIOR_CONTEXT_CHARS + 500);
        let trunc = build_intake_request("next", Some(&long), "");
        let ctx = trunc["context"].as_str().unwrap();
        assert!(ctx.contains('…'));
        assert!(ctx.len() < long.len());
    }

    #[test]
    fn intake_request_is_binary_and_carries_escalation_rules() {
        // Binary lane options; no rules -> no escalation block.
        let bare = build_intake_request("fix the bug", None, "");
        assert_eq!(bare["decisions"][0]["options"], json!(["LOCAL", "CLOUD"]));
        let instr = bare["decisions"][0]["instructions"].as_str().unwrap();
        assert!(!instr.contains("User escalation rules"));
        // User one-liners are appended as override directives the assessor applies.
        let rules = vec![
            "send all cuda coding to the frontier model".to_string(),
            "  ".to_string(), // blank rules are dropped
            "keep all UI work local".to_string(),
        ];
        let req = build_intake_request("optimize this kernel", None, &build_escalate_block(&rules));
        let instr = req["decisions"][0]["instructions"].as_str().unwrap();
        assert!(instr.contains("User escalation rules"));
        assert!(instr.contains("- send all cuda coding to the frontier model"));
        assert!(instr.contains("- keep all UI work local"));
        assert!(!instr.contains("-   "));
        // Escalate rules are bounded once at load on whole-rule boundaries: a rule too large to
        // fit is dropped (announced at load), never cut mid-rule into the readout.
        let huge = vec!["x".repeat(ESCALATE_RULES_CHARS + 500)];
        assert_eq!(build_escalate_block(&huge), "");
        // A fitting rule followed by an oversized one keeps the whole first rule only.
        let mixed = vec![
            "keep UI local".to_string(),
            "x".repeat(ESCALATE_RULES_CHARS),
        ];
        let block = build_escalate_block(&mixed);
        assert!(block.contains("- keep UI local"));
        assert!(!block.contains("xxxx"));
        assert!(block.chars().count() <= ESCALATE_RULES_CHARS);
    }

    #[test]
    fn no_cloud_candidates_reassess_stays_local() {
        let cands: [CloudCandidate; 0] = [];
        let mut input = base_input(&cands);
        input.reassess_tier = Some(Lane::Cloud);
        let d = decide_cascade(&input);
        assert!(matches!(d.target, RouteTarget::Local));
    }

    #[test]
    fn reassess_prompt_is_evidence_based_with_false_positive_guards() {
        // Concrete struggle criteria (including long/stalled thinking and user frustration).
        assert!(REASSESS_PROMPT.contains("repeating the same failed"));
        assert!(REASSESS_PROMPT.contains("same error recurring"));
        assert!(REASSESS_PROMPT.contains("no forward progress"));
        assert!(REASSESS_PROMPT.contains("stalled thinking"));
        assert!(REASSESS_PROMPT.contains("user frustration"));
        // Explicit guards against predicting future difficulty or complexity bias.
        assert!(REASSESS_PROMPT.contains("not by how complex the task sounds"));
        assert!(REASSESS_PROMPT.contains("not itself a reason to escalate"));
        assert!(REASSESS_PROMPT.contains("do not escalate to predict"));
        assert!(REASSESS_PROMPT.contains("LOCAL or CLOUD"));

        // User-turn observation prompt is also strictly observational.
        assert!(USER_TURN_OBSERVE_PROMPT.contains("frustrated"));
        assert!(USER_TURN_OBSERVE_PROMPT.contains("stalled thinking"));
        assert!(USER_TURN_OBSERVE_PROMPT.contains("planning"));
        assert!(USER_TURN_OBSERVE_PROMPT.contains("Do not escalate to predict"));
        assert!(USER_TURN_OBSERVE_PROMPT.contains("LOCAL or CLOUD"));

        // Factual thinking-observation note is included only when thinking is long/exhausted.
        let short = ThinkingObservation {
            reasoning_chars: 2000,
            budget_exhausted: false,
        };
        assert!(!short.is_long());
        assert!(short.note().is_none());
        let long = ThinkingObservation {
            reasoning_chars: 24_000,
            budget_exhausted: true,
        };
        assert!(long.is_long());
        let prompt = build_context_observe_prompt(TurnEvent::ToolResult, "", long);
        assert!(prompt.contains("24000 chars"));
        assert!(prompt.contains("hit its thinking limit"));
    }

    #[test]
    fn intake_request_unwraps_parts_and_bounds_the_task() {
        let task = serde_json::json!([
            {"type": "text", "text": "Fix the deletion cascade bug."},
            {"type": "image"}
        ])
        .to_string();
        let prior = serde_json::json!([
            {"type": "thinking", "thinking": "prior reasoning"},
            {"type": "text", "text": "prior answer"}
        ])
        .to_string();
        let req = build_intake_request(&task, Some(&prior), "");
        let ctx = req["context"].as_str().unwrap();
        assert!(ctx.contains("[New user request]\nFix the deletion cascade bug."));
        assert!(ctx.contains("[Prior assistant response"));
        assert!(
            !ctx.contains("\"type\""),
            "JSON markup leaked into intake: {ctx}"
        );
        // The task is head-truncated so a pasted file cannot overflow the readout.
        let huge = "x".repeat(TASK_CONTEXT_CHARS + 500);
        let req = build_intake_request(&huge, None, "");
        let ctx = req["context"].as_str().unwrap();
        assert!(ctx.ends_with('…'));
        assert!(ctx.chars().count() <= TASK_CONTEXT_CHARS + 2);
    }

    #[test]
    fn thinking_observation_requires_minimum_length_for_budget_exhausted() {
        // Tiny budgets (e.g. small max_tokens) must not fire an audit on every turn.
        let tiny = ThinkingObservation {
            reasoning_chars: 256,
            budget_exhausted: true,
        };
        assert!(!tiny.is_long());
        assert!(tiny.note().is_none());

        // Exhausting a non-trivial thinking budget triggers immediately.
        let substantial = ThinkingObservation {
            reasoning_chars: MIN_EXHAUSTED_THINKING_CHARS,
            budget_exhausted: true,
        };
        assert!(substantial.is_long());
        assert!(
            substantial
                .note()
                .unwrap()
                .contains("hit its thinking limit")
        );

        // Long thinking triggers unconditionally even without hitting a budget.
        let long = ThinkingObservation {
            reasoning_chars: LONG_THINKING_CHARS,
            budget_exhausted: false,
        };
        assert!(long.is_long());
    }
}
