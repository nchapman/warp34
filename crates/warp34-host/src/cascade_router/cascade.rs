//! Cascade router decision core: intake capability tier + mid-trajectory lexical observation.
//!
//! Replaces the `P(pass)`/question-head decision (validated unfaithful for struggle
//! observation) with two validated signals:
//! - **Intake** (`TurnEvent::TaskStart`): the loaded workhorse self-assesses the task via its
//!   own in-process decision readout (`/v1/decisions` semantics) into a capability tier
//!   `LOCAL` / `STANDARD` / `FRONTIER`. No extra model, no HTTP.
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
    remote_tier_label,
};

/// In-process intake assessor: runs the loaded model's decision readout over a `/v1/decisions`
/// request body and returns the raw response JSON. The server supplies this closure (capturing
/// its state) after the router is loaded; the router never speaks HTTP for intake.
pub type IntakeFuture = Pin<Box<dyn Future<Output = Result<Value, String>> + Send>>;
pub type IntakeAssessor = Arc<dyn Fn(Value) -> IntakeFuture + Send + Sync>;

/// Capability tier chosen at intake. `LOCAL` keeps the workhorse; `STANDARD`/`FRONTIER` spill
/// to the matching cloud archetype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Local,
    Standard,
    Frontier,
}

impl Tier {
    pub fn parse(label: &str) -> Option<Self> {
        match label.trim().to_ascii_uppercase().as_str() {
            "LOCAL" => Some(Self::Local),
            "STANDARD" => Some(Self::Standard),
            "FRONTIER" => Some(Self::Frontier),
            _ => None,
        }
    }

    fn cloud_label(self) -> Option<&'static str> {
        match self {
            Self::Local => None,
            Self::Standard => Some("standard"),
            Self::Frontier => Some("frontier"),
        }
    }

    /// Uppercase tier label for routing logs/telemetry.
    pub fn label(self) -> &'static str {
        match self {
            Self::Local => "LOCAL",
            Self::Standard => "STANDARD",
            Self::Frontier => "FRONTIER",
        }
    }
}

/// The intake question: the workhorse picks the cheapest capable tier for the task. Mirrors the
/// validated `TIERS` prompt (capability + specialization, conservative calibration).
const TIERS_PROMPT: &str = "You are a routing assessor for a local-first coding agent. Choose the \
cheapest capability tier that can reliably solve the user's task.\n\
LOCAL: a small local model can handle it — routine edits, simple bugs, well-scoped questions, \
standard library usage.\n\
STANDARD: needs a stronger model — multi-file reasoning, subtle bugs, framework internals, \
non-trivial design.\n\
FRONTIER: needs a top frontier model — hard long-horizon problems, deep specialization, \
research-grade difficulty.\n\
Be conservative: when genuinely uncertain between two tiers, pick the higher one. Answer with \
the single tier label.";

/// Max chars of the prior assistant response carried into intake as context (tail-preserved) so a
/// referential follow-up resolves without bloating the readout prompt.
const PRIOR_CONTEXT_CHARS: usize = 2000;

/// Build the in-process `/v1/decisions` intake request for the NEW user request, optionally with
/// the prior assistant response as context. Uses the adapter's `context` + `decisions` shape (a
/// `choice` question over the three tiers). The question assesses the new request, not the prior
/// turn, so a complex prior answer does not anchor a trivial follow-up toward cloud.
pub fn build_intake_request(task_text: &str, prior_assistant: Option<&str>) -> Value {
    let context = match prior_assistant
        .map(|s| tail_truncate(s, PRIOR_CONTEXT_CHARS))
        .filter(|s| !s.is_empty())
    {
        Some(prior) => format!(
            "[Prior assistant response — context only]\n{prior}\n\n[New user request]\n{task_text}"
        ),
        None => task_text.to_string(),
    };
    json!({
        "context": context,
        "decisions": [{
            "id": "tier",
            "type": "choice",
            "instructions": format!(
                "{TIERS_PROMPT}\nAssess the NEW user request; any prior assistant response is context only, not the task to route. Which tier can handle the new request well? Choose the cheapest capable tier."
            ),
            "options": ["LOCAL", "STANDARD", "FRONTIER"]
        }]
    })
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

/// Parse the chosen tier from a `/v1/decisions` adapter response. Prefers the readout's `choice`
/// label, then the highest-probability candidate, then a generation-model `noul`/`score` string.
pub fn parse_intake_tier(resp: &Value) -> Option<Tier> {
    parse_intake_assessment(resp).map(|(tier, _)| tier)
}

/// Parses the intake readout into the assessed tier and its confidence (the chosen
/// tier's probability, or `1.0` for an explicit choice/noul/score label). `None` when
/// the readout carries no usable tier.
pub fn parse_intake_assessment(resp: &Value) -> Option<(Tier, f64)> {
    let ans = resp.get("answers")?.get("tier")?;
    if let Some(choice) = ans.get("choice").and_then(Value::as_str) {
        let tier = Tier::parse(choice)?;
        // The readout answers choice questions with both `choice` and `probabilities`; prefer the
        // chosen tier's actual probability over a hard-coded 1.0 so the telemetry is meaningful.
        let confidence = ans
            .get("probabilities")
            .and_then(Value::as_object)
            .and_then(|p| p.get(tier.label()))
            .and_then(Value::as_f64)
            .unwrap_or(1.0);
        return Some((tier, confidence));
    }
    if let Some(probs) = ans.get("probabilities").and_then(Value::as_object) {
        let best = probs
            .iter()
            .filter_map(|(k, v)| v.as_f64().map(|p| (k.as_str(), p)))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        return Tier::parse(best.0).map(|t| (t, best.1));
    }
    if let Some(label) = ans.get("noul").and_then(Value::as_str) {
        return Tier::parse(label).map(|t| (t, 1.0));
    }
    if let Some(label) = ans.get("score").and_then(Value::as_str) {
        return Tier::parse(label).map(|t| (t, 1.0));
    }
    None
}

/// Extract plain text from a serialized role-block content string (a JSON array of
/// `{"type":"text","text":...}` parts); falls back to the raw string when not part-shaped.
fn plain_text(content: &str) -> String {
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

/// Extract exposed assistant reasoning from serialized role blocks for the observation scorer.
/// The serializer embeds reasoning as `thinking` parts; we also accept raw assistant content so
/// the signal degrades gracefully when reasoning is not separated.
pub fn extract_reasoning(blocks: &[CascadeRoleBlock]) -> String {
    let mut out = String::new();
    for b in blocks {
        if b.role != "assistant" {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&b.content);
    }
    out
}

/// Extracts the underlying task from agent scaffolding for intake assessment. Coding-agent
/// harnesses (e.g. mini-swe-agent) wrap the real problem in role instructions and a recommended
/// workflow; live calibration showed that scaffolding systematically biases the workhorse's
/// self-assessment toward `LOCAL` (the same SWE task assesses `STANDARD` from the raw problem but
/// `LOCAL` once wrapped, stable across samples and robust to an "ignore the scaffolding" rubric).
/// When a delimited task block is present, assess that content rather than the instructions.
/// Falls back to the full text when no delimiter is found.
pub fn extract_intake_task(text: &str) -> String {
    for tag in ["pr_description", "problem_statement", "task", "issue"] {
        let open = format!("<{tag}>");
        let close = format!("</{tag}>");
        if let Some(start) = text.find(&open) {
            let rest = &text[start + open.len()..];
            if let Some(end) = rest.find(&close) {
                let inner = rest[..end].trim();
                if !inner.is_empty() {
                    return inner.to_string();
                }
            }
        }
    }
    text.to_string()
}

/// Inputs to the pure cascade decision (signals computed by the async caller).
pub struct CascadeInput<'a> {
    /// Tier from the intake assessor; `Some` only on the intake turn.
    pub intake_tier: Option<Tier>,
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
        p_pass: input.struggle_score,
        local_p_pass: input.struggle_score,
        reasoning_effort: input.local_base_effort.clone(),
        basis,
        latency_ms: 0.0,
        intake_tier: None,
        intake_confidence: None,
    }
}

fn cloud_target(cand: &CloudCandidate) -> CloudRouteTarget {
    CloudRouteTarget {
        slot: cand.slot,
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
        p_pass: input.struggle_score,
        local_p_pass: input.struggle_score,
        reasoning_effort: "high".to_string(),
        basis,
        latency_ms: 0.0,
        intake_tier: None,
        intake_confidence: None,
    }
}

/// Pick the cloud candidate matching a tier label (falls back to the first candidate).
fn candidate_for_tier<'a>(
    candidates: &'a [CloudCandidate],
    label: &str,
) -> Option<&'a CloudCandidate> {
    candidates
        .iter()
        .find(|c| remote_tier_label(c.slot) == label)
        .or_else(|| candidates.first())
}

/// Pure cascade decision. Order: sticky cloud hold (tool-loop continuations only) -> intake tier
/// (task boundaries) -> observation escalation -> default local. A cloud hold is never downgraded
/// mid-task, but a new human turn re-runs intake and may route a trivial follow-up back to local.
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
    // Intake: the assessor's tier sets the starting lane.
    if let Some(tier) = input.intake_tier {
        match tier.cloud_label() {
            None => return local_decision(input, RoutingBasis::CascadeIntakeLocal),
            Some(label) => {
                if let Some(cand) = candidate_for_tier(input.cloud_candidates, label) {
                    return cloud_decision(input, cand, RoutingBasis::CascadeIntakeCloud);
                }
                return local_decision(input, RoutingBasis::CascadeIntakeLocal);
            }
        }
    }
    // Observation: a held-local (or continuing) session escalates when struggle crosses the bar.
    let struggling = input.struggle_score >= input.struggle_threshold;
    if struggling && !input.cloud_candidates.is_empty() {
        let cand = candidate_for_tier(input.cloud_candidates, "standard").unwrap();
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

    fn cand(slot: usize, wire: &str) -> CloudCandidate {
        CloudCandidate {
            slot,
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
    fn tier_parse_and_intake_response() {
        assert_eq!(Tier::parse("local"), Some(Tier::Local));
        assert_eq!(Tier::parse(" FRONTIER "), Some(Tier::Frontier));
        assert_eq!(Tier::parse("bogus"), None);
        let resp = json!({"answers": {"tier": {"probabilities": {"LOCAL": 0.1, "STANDARD": 0.8, "FRONTIER": 0.1}}}});
        assert_eq!(parse_intake_tier(&resp), Some(Tier::Standard));
        let gen_resp = json!({"answers": {"tier": {"noul": "FRONTIER"}}});
        assert_eq!(parse_intake_tier(&gen_resp), Some(Tier::Frontier));
        let choice = json!({"answers": {"tier": {"type": "choice", "choice": "STANDARD", "probabilities": {"LOCAL": 0.07, "STANDARD": 0.9, "FRONTIER": 0.03}}}});
        assert_eq!(parse_intake_tier(&choice), Some(Tier::Standard));
        assert_eq!(parse_intake_tier(&json!({})), None);
        // Assessment carries the chosen tier's confidence (its probability; 1.0 only when absent).
        assert_eq!(parse_intake_assessment(&resp), Some((Tier::Standard, 0.8)));
        assert_eq!(
            parse_intake_assessment(&gen_resp),
            Some((Tier::Frontier, 1.0))
        );
        assert_eq!(
            parse_intake_assessment(&choice),
            Some((Tier::Standard, 0.9))
        );
        assert_eq!(parse_intake_assessment(&json!({})), None);
        assert_eq!(Tier::Standard.label(), "STANDARD");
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
        let cands = [cand(1, "std"), cand(2, "front")];
        let mut input = base_input(&cands);
        input.intake_tier = Some(Tier::Local);
        let d = decide_cascade(&input);
        assert!(matches!(d.target, RouteTarget::Local));
        assert_eq!(d.basis, RoutingBasis::CascadeIntakeLocal);
    }

    #[test]
    fn intake_standard_spills_to_matching_cloud() {
        // REMOTE_SONNET_SLOT=2 == standard, REMOTE_OPUS_SLOT=1 == frontier.
        let cands = [cand(2, "std"), cand(1, "front")];
        let mut input = base_input(&cands);
        input.intake_tier = Some(Tier::Standard);
        let d = decide_cascade(&input);
        match d.target {
            RouteTarget::Cloud(c) => assert_eq!(c.wire, "std"),
            RouteTarget::Local => panic!("standard intake should spill"),
        }
        assert_eq!(d.basis, RoutingBasis::CascadeIntakeCloud);
    }

    #[test]
    fn observation_escalates_held_local_on_struggle() {
        let cands = [cand(1, "std")];
        let mut input = base_input(&cands);
        input.held_target = Some(&HeldTarget::Local);
        input.struggle_score = 0.7; // above 0.53 threshold
        let d = decide_cascade(&input);
        assert!(matches!(d.target, RouteTarget::Cloud(_)));
        assert_eq!(d.basis, RoutingBasis::CascadeObservationSpill);
    }

    #[test]
    fn observation_below_threshold_stays_local() {
        let cands = [cand(1, "std")];
        let mut input = base_input(&cands);
        input.held_target = Some(&HeldTarget::Local);
        input.struggle_score = 0.3;
        let d = decide_cascade(&input);
        assert!(matches!(d.target, RouteTarget::Local));
        assert_eq!(d.basis, RoutingBasis::SessionHeld);
    }

    #[test]
    fn cloud_hold_is_sticky_no_downgrade() {
        let cands = [cand(1, "std")];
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
        let cands = [cand(1, "std")];
        let held = HeldTarget::Cloud("std".to_string());
        let mut input = base_input(&cands);
        input.event = TurnEvent::UserMessage;
        input.held_target = Some(&held);
        input.intake_tier = Some(Tier::Local);
        let d = decide_cascade(&input);
        assert!(matches!(d.target, RouteTarget::Local));
        assert_eq!(d.basis, RoutingBasis::CascadeIntakeLocal);
    }

    #[test]
    fn hard_human_turn_reassesses_to_cloud() {
        let cands = [cand(1, "std")];
        let held = HeldTarget::Cloud("std".to_string());
        let mut input = base_input(&cands);
        input.event = TurnEvent::UserMessage;
        input.held_target = Some(&held);
        input.intake_tier = Some(Tier::Standard);
        let d = decide_cascade(&input);
        match d.target {
            RouteTarget::Cloud(c) => assert_eq!(c.wire, "std"),
            RouteTarget::Local => panic!("hard follow-up should stay cloud"),
        }
        assert_eq!(d.basis, RoutingBasis::CascadeIntakeCloud);
    }

    #[test]
    fn intake_request_carries_truncated_prior_assistant_context() {
        let req = build_intake_request("what is 2+2?", Some("Here is a complex refactor ..."));
        let ctx = req["context"].as_str().unwrap();
        assert!(ctx.contains("[New user request]\nwhat is 2+2?"));
        assert!(ctx.contains("[Prior assistant response — context only]"));
        assert!(ctx.contains("complex refactor"));
        // No prior assistant -> context is just the new request.
        let bare = build_intake_request("fix the bug", None);
        assert_eq!(bare["context"].as_str().unwrap(), "fix the bug");
        // Oversized prior response is tail-truncated to the bound.
        let long = "x".repeat(PRIOR_CONTEXT_CHARS + 500);
        let trunc = build_intake_request("next", Some(&long));
        let ctx = trunc["context"].as_str().unwrap();
        assert!(ctx.contains('…'));
        assert!(ctx.len() < long.len());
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

    #[test]
    fn extract_intake_task_strips_agent_scaffolding() {
        let wrapped = "You are a helpful assistant.\n<pr_description>\nFix the deletion cascade bug.\n</pr_description>\n# Task Instructions\nfollow this workflow";
        assert_eq!(
            extract_intake_task(wrapped),
            "Fix the deletion cascade bug."
        );
        // No delimiter (plain chat) -> unchanged, so trivial detection still works.
        assert_eq!(extract_intake_task("thanks"), "thanks");
        assert_eq!(extract_intake_task("refactor that"), "refactor that");
        // Empty delimited block -> fall back to the full text.
        assert_eq!(extract_intake_task("<task></task>"), "<task></task>");
    }
}
