//! Cascade router decision core: intake capability tier + mid-trajectory lexical observation.
//!
//! Replaces the ARC `P(pass)`/question-head decision (validated unfaithful for struggle
//! observation) with two validated signals:
//! - **Intake** (`TurnEvent::TaskStart`): the loaded workhorse self-assesses the task via its
//!   own in-process decision readout (`/v1/decisions` semantics) into a capability tier
//!   `LOCAL` / `STANDARD` / `FRONTIER`. No extra model, no HTTP.
//! - **Observation** (continuing turns): the GPU-free [`lexical`](super::lexical) struggle
//!   scorer over exposed reasoning escalates a held-local session to cloud when off-track.
//!
//! Sticky session holds and no-downgrade-until-turn-complete are preserved by the caller
//! (`ArcRouter::commit_session_hold`); PII pinning still forces local.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use serde_json::{Value, json};

use super::input::{ArcRoleBlock, TurnEvent};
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

/// Build the in-process `/v1/decisions` intake request for a task description.
pub fn build_intake_request(task_text: &str) -> Value {
    json!({
        "system": "You are a precise routing assessor. Answer only with the requested label.",
        "questions": [{
            "id": "tier",
            "prompt": format!("{TIERS_PROMPT}\n\nTask:\n{task_text}\n\nTier:"),
            "candidates": ["LOCAL", "STANDARD", "FRONTIER"],
            "kind": "candidate"
        }]
    })
}

/// Parse the chosen tier from a `/v1/decisions` adapter response. Reads the highest-probability
/// candidate for the `tier` question (`answers.tier.probabilities` or `.noul`/`.score` fallback).
pub fn parse_intake_tier(resp: &Value) -> Option<Tier> {
    let ans = resp.get("answers")?.get("tier")?;
    if let Some(probs) = ans.get("probabilities").and_then(Value::as_object) {
        let best = probs
            .iter()
            .filter_map(|(k, v)| v.as_f64().map(|p| (k.as_str(), p)))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        return Tier::parse(best.0);
    }
    // Generation-model readout: a single label string.
    if let Some(label) = ans.get("noul").and_then(Value::as_str) {
        return Tier::parse(label);
    }
    if let Some(label) = ans.get("score").and_then(Value::as_str) {
        return Tier::parse(label);
    }
    None
}

/// Extract exposed assistant reasoning from serialized role blocks for the observation scorer.
/// The serializer embeds reasoning as `thinking` parts; we also accept raw assistant content so
/// the signal degrades gracefully when reasoning is not separated.
pub fn extract_reasoning(blocks: &[ArcRoleBlock]) -> String {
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
    pub pii_pinned: bool,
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
        pii_triggered: Vec::new(),
        latency_ms: 0.0,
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
        reasoning_effort: "none".to_string(),
        basis,
        pii_triggered: Vec::new(),
        latency_ms: 0.0,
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

/// Pure cascade decision. Order: PII pin -> sticky cloud hold -> intake tier -> observation
/// escalation -> default local. No downgrade from a cloud hold (caller commits holds only after
/// a turn succeeds).
pub fn decide_cascade(input: &CascadeInput<'_>) -> RoutingDecision {
    if input.pii_pinned {
        return local_decision(input, RoutingBasis::PiiPinnedLocal);
    }
    // Sticky cloud hold: stay on the held cloud model for the rest of the turn.
    if let Some(HeldTarget::Cloud(wire)) = input.held_target {
        if let Some(cand) = input.cloud_candidates.iter().find(|c| &c.wire == wire) {
            return cloud_decision(input, cand, RoutingBasis::SessionHeld);
        }
        // Held cloud gone/ineligible: fall through to intake/observation rather than fail local.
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
    use crate::arc_router::heads::LEGS;
    use crate::arc_router::registry::{ProviderEndpoint, WireDialect};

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
            pii_pinned: false,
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
        assert_eq!(parse_intake_tier(&json!({})), None);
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
    fn pii_pin_forces_local_over_everything() {
        let cands = [cand(1, "std")];
        let mut input = base_input(&cands);
        input.pii_pinned = true;
        input.intake_tier = Some(Tier::Frontier);
        input.struggle_score = 0.99;
        let d = decide_cascade(&input);
        assert!(matches!(d.target, RouteTarget::Local));
        assert_eq!(d.basis, RoutingBasis::PiiPinnedLocal);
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
            ArcRoleBlock {
                role: "user".into(),
                content: "do the task".into(),
            },
            ArcRoleBlock {
                role: "assistant".into(),
                content: "hmm let me think".into(),
            },
            ArcRoleBlock {
                role: "tool".into(),
                content: "error".into(),
            },
            ArcRoleBlock {
                role: "assistant".into(),
                content: "wait that failed".into(),
            },
        ];
        assert_eq!(
            extract_reasoning(&blocks),
            "hmm let me think wait that failed"
        );
    }
}
