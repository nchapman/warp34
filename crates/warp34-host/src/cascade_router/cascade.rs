//! Cascade router decision core: intake capability lane + mid-trajectory lexical observation.
//!
//! Replaces the `P(pass)`/question-head decision (validated unfaithful for struggle
//! observation) with two validated signals:
//! - **Intake** (`TurnEvent::TaskStart`): the loaded workhorse self-assesses the task via its
//!   own in-process decision readout (`/v1/decisions` semantics) into a routing lane
//!   `LOCAL` / `CLOUD`. No extra model, no HTTP. User escalation rules (natural-language
//!   one-liners) are appended to the readout so a specific use case ("send all CUDA coding to
//!   cloud") just works.
//! - **Observation** (continuing turns): the GPU-free [`lexical`](super::lexical) struggle
//!   scorer over exposed reasoning escalates a held-local session to cloud when off-track.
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

/// The intake question: the workhorse decides whether it can handle the task (LOCAL) or it
/// genuinely needs the frontier-capable cloud model (CLOUD). Local-biased by design — the local
/// workhorse punches into what used to be "standard" territory, and the lexical struggle
/// observation is the safety net that escalates a local session that goes off-track, so intake
/// should only spill work that clearly exceeds the local model.
const LOCAL_CLOUD_PROMPT: &str = "You are a routing assessor for a local-first coding agent. \
Decide whether the LOCAL workhorse can handle the user's task well, or whether it genuinely needs \
the CLOUD model.\n\
LOCAL: the capable local workhorse model running on this machine. It handles the vast majority of \
coding work well — routine to complex edits, multi-file changes, debugging, UI/layout work, \
well-scoped features, common framework and library usage, and continuing an in-progress task.\n\
CLOUD: a frontier-capable cloud model. Choose it only when the task genuinely exceeds the local \
workhorse — the hardest long-horizon problems, deep specialization, research-grade difficulty — \
or when a user escalation rule below applies.\n\
Default to LOCAL. Only choose CLOUD when the task clearly exceeds the local model or an escalation \
rule matches. Answer with the single label LOCAL or CLOUD.";

/// Max chars of the prior assistant response carried into intake as context (tail-preserved) so a
/// referential follow-up resolves without bloating the readout prompt.
const PRIOR_CONTEXT_CHARS: usize = 2000;
/// Cap on the new user request fed to the intake readout. The task statement leads, so the head
/// is kept; a pasted file beyond this bound is left to the serving path, not the lane readout.
const TASK_CONTEXT_CHARS: usize = 8000;
/// Total char budget for the user escalation-rule block appended to the intake readout. Bounded
/// like the task/prior context so an oversized operator policy cannot overflow the readout — which
/// would silently fall back to local and drop the very escalation the operator requested.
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
        "{LOCAL_CLOUD_PROMPT}\nAssess the NEW user request; any prior assistant response is context \
only, not the task to route. If the request is referential (\"continue\", \"yep\", \"do that\"), \
resolve it against the prior response to determine the actual task, then assess that task. Which \
lane handles it well: LOCAL or CLOUD?"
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

/// Extracts the exposed reasoning from assistant blocks for the lexical struggle scorer. Block
/// content is a serialized JSON parts array (`{"type":"thinking","thinking":...}` /
/// `text` / `tool_use`); the scorer was trained on reasoning prose, so take the `thinking` (and
/// visible `text`) fields and skip JSON markup and tool-call payloads, which would otherwise
/// inject a constant markup floor and dilute the signal under L2 normalization. Falls back to
/// the raw string when a block is not part-shaped (plain text).
pub fn extract_reasoning(blocks: &[CascadeRoleBlock]) -> String {
    let mut out = String::new();
    for b in blocks {
        if b.role != "assistant" {
            continue;
        }
        let text = thinking_and_text(b);
        if text.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&text);
    }
    out
}

/// `thinking` + `text` fields of a serialized assistant parts array; raw string if not part-shaped.
fn thinking_and_text(block: &CascadeRoleBlock) -> String {
    let Ok(Value::Array(parts)) = serde_json::from_str::<Value>(&block.content) else {
        return block.content.clone();
    };
    let mut out = String::new();
    for p in &parts {
        let field = match p.get("type").and_then(Value::as_str) {
            Some("thinking") => "thinking",
            Some("text") => "text",
            _ => continue,
        };
        if let Some(t) = p.get(field).and_then(Value::as_str)
            && !t.is_empty()
        {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(t);
        }
    }
    out
}

/// Inputs to the pure cascade decision (signals computed by the async caller).
pub struct CascadeInput<'a> {
    /// Lane from the intake assessor; `Some` only on the intake turn.
    pub intake_tier: Option<Lane>,
    /// Lexical struggle score over exposed reasoning (`[0, 1]`).
    pub struggle_score: f64,
    /// Operating-point threshold above which a held-local session escalates.
    pub struggle_threshold: f64,
    pub event: TurnEvent,
    pub held_target: Option<&'a HeldTarget>,
    pub cloud_candidates: &'a [CloudCandidate],
    pub local_base_effort: String,
}

fn local_decision(input: &CascadeInput<'_>, basis: RoutingBasis) -> RoutingDecision {
    RoutingDecision {
        target: RouteTarget::Local,
        struggle_score: input.struggle_score,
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

fn cloud_decision(
    input: &CascadeInput<'_>,
    cand: &CloudCandidate,
    basis: RoutingBasis,
) -> RoutingDecision {
    RoutingDecision {
        target: RouteTarget::Cloud(Box::new(cloud_target(cand))),
        struggle_score: input.struggle_score,
        reasoning_effort: "high".to_string(),
        basis,
        latency_ms: 0.0,
        intake_tier: None,
        intake_confidence: None,
    }
}

/// Pure cascade decision. Order: sticky cloud hold (tool-loop continuations only) -> intake lane
/// (task boundaries) -> observation escalation -> default local. A cloud hold is never downgraded
/// mid-task, but a new human turn re-runs intake and may route a trivial follow-up back to local.
/// There is a single cloud lane: both intake spill and struggle escalation target the primary
/// (first-configured) cloud candidate, which is assumed frontier-capable.
pub fn decide_cascade(input: &CascadeInput<'_>) -> RoutingDecision {
    // Sticky cloud hold: stay on the held cloud model for the rest of a task (agent tool-loop
    // continuations). A new human turn (TaskStart/UserMessage) re-runs intake instead, so a trivial
    // follow-up in a long-lived chat is not stranded on cloud. A held cloud that is gone/ineligible
    // falls through to intake/observation rather than failing local.
    if matches!(input.event, TurnEvent::ToolResult)
        && let Some(HeldTarget::Cloud(wire)) = input.held_target
        && let Some(cand) = input.cloud_candidates.iter().find(|c| &c.wire == wire)
    {
        return cloud_decision(input, cand, RoutingBasis::SessionHeld);
    }
    // Intake: the assessor's lane sets the starting point.
    if let Some(lane) = input.intake_tier {
        match lane {
            Lane::Local => return local_decision(input, RoutingBasis::CascadeIntakeLocal),
            Lane::Cloud => {
                if let Some(cand) = input.cloud_candidates.first() {
                    return cloud_decision(input, cand, RoutingBasis::CascadeIntakeCloud);
                }
                return local_decision(input, RoutingBasis::CascadeIntakeLocal);
            }
        }
    }
    // Observation: a held-local (or continuing) session escalates when struggle crosses the bar.
    let struggling = input.struggle_score >= input.struggle_threshold;
    if struggling && let Some(cand) = input.cloud_candidates.first() {
        return cloud_decision(input, cand, RoutingBasis::CascadeObservationSpill);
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
            struggle_score: 0.1,
            struggle_threshold: 0.53,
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
    fn observation_escalates_held_local_on_struggle() {
        let cands = [cand("standard", "std")];
        let mut input = base_input(&cands);
        input.held_target = Some(&HeldTarget::Local);
        input.struggle_score = 0.7; // above 0.53 threshold
        let d = decide_cascade(&input);
        assert!(matches!(d.target, RouteTarget::Cloud(_)));
        assert_eq!(d.basis, RoutingBasis::CascadeObservationSpill);
    }

    #[test]
    fn observation_below_threshold_stays_local() {
        let cands = [cand("standard", "std")];
        let mut input = base_input(&cands);
        input.held_target = Some(&HeldTarget::Local);
        input.struggle_score = 0.3;
        let d = decide_cascade(&input);
        assert!(matches!(d.target, RouteTarget::Local));
        assert_eq!(d.basis, RoutingBasis::SessionHeld);
    }

    #[test]
    fn cloud_hold_is_sticky_no_downgrade() {
        let cands = [cand("standard", "std")];
        let held = HeldTarget::Cloud("std".to_string());
        let mut input = base_input(&cands);
        input.held_target = Some(&held);
        input.struggle_score = 0.0; // no struggle, but hold persists
        let d = decide_cascade(&input);
        match d.target {
            RouteTarget::Cloud(c) => assert_eq!(c.wire, "std"),
            RouteTarget::Local => panic!("cloud hold must not downgrade mid-turn"),
        }
        assert_eq!(d.basis, RoutingBasis::SessionHeld);
    }

    #[test]
    fn cloud_hold_yields_to_intake_on_new_human_turn() {
        // A trivial follow-up in a long-lived chat must downgrade to local, not ride the cloud hold.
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
    fn no_cloud_candidates_observation_stays_local() {
        let cands: [CloudCandidate; 0] = [];
        let mut input = base_input(&cands);
        input.struggle_score = 0.99;
        let d = decide_cascade(&input);
        assert!(matches!(d.target, RouteTarget::Local));
    }

    #[test]
    fn extract_reasoning_joins_assistant_blocks_only() {
        let blocks = vec![
            CascadeRoleBlock {
                role: "user".into(),
                content: "do the task".into(),
            },
            CascadeRoleBlock {
                role: "assistant".into(),
                content: "hmm let me think".into(),
            },
            CascadeRoleBlock {
                role: "tool".into(),
                content: "error".into(),
            },
            CascadeRoleBlock {
                role: "assistant".into(),
                content: "wait that failed".into(),
            },
        ];
        assert_eq!(
            extract_reasoning(&blocks),
            "hmm let me think wait that failed"
        );
    }

    /// Production blocks are serialized parts arrays, not plain text. The scorer must see the
    /// reasoning prose, not the JSON markup or the tool-call payload (which for a coding agent
    /// includes whole file contents): markup tokens appear in every block and would otherwise put a
    /// constant floor under the score and dilute the signal under L2 normalization.
    #[test]
    fn extract_reasoning_unwraps_parts_and_skips_tool_payloads() {
        let assistant = serde_json::json!([
            {"type": "thinking", "thinking": "hmm the test still fails"},
            {"type": "text", "text": "Let me look at the file."},
            {"type": "tool_use", "id": "toolu_1", "name": "bash",
             "input": {"cmd": "cat src/main.rs  # a very long file payload"}}
        ])
        .to_string();
        let blocks = vec![
            CascadeRoleBlock {
                role: "user".into(),
                content: serde_json::json!([{"type": "text", "text": "fix it"}]).to_string(),
            },
            CascadeRoleBlock {
                role: "assistant".into(),
                content: assistant,
            },
        ];
        let out = extract_reasoning(&blocks);
        assert_eq!(out, "hmm the test still fails Let me look at the file.");
        for markup in ["\"type\"", "tool_use", "toolu_1", "main.rs"] {
            assert!(!out.contains(markup), "leaked {markup}: {out}");
        }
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
}
