//! Cascade router types and cloud-candidate resolution via the `models.dev` registry.
//!
//! The old `P(pass)` / Stage-1/2 / PII decision logic has been removed; routing is now
//! the cascade (intake local/cloud lane + lexical struggle observation, see [`super::cascade`]). What
//! remains here is the routing target/decision vocabulary and the resolution of the single cloud
//! candidate. Routing uses one cloud lane (the configured candidate, assumed frontier-capable);
//! the `standard`/`frontier` label inferred below is display metadata only, not a routing tier.
//! Label inference is driven by model-ID tokens and live `models.dev` pricing — no runtime
//! catalog or GPU model is involved.

use super::registry::{
    ModelCapabilities, ModelsDevRegistry, ProviderEndpoint, infer_tier_from_prices,
};

/// Number of USD/Mtok price legs: `[input, cache_read, cache_write, output]`.
pub const LEGS: usize = 4;

/// Maps a cloud model to its price/capability archetype label (`standard` / `frontier`) for the
/// startup banner — display metadata only; routing uses a single cloud lane, not tiers.
///
/// Precedence:
/// 1. Explicit archetype token in the model ID (`"opus"` vs `"sonnet"`).
/// 2. Live `models.dev` output pricing (`> $15/M` -> `frontier`, `<= $15/M` -> `standard`).
/// 3. Default fallback: `standard`.
pub fn cloud_tier_label(
    canonical_id: &str,
    wire_model: &str,
    prices: Option<[f64; LEGS]>,
) -> &'static str {
    let has_token = |s: &str, needle: &str| {
        s.split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| tok.eq_ignore_ascii_case(needle))
    };
    if has_token(canonical_id, "opus") || has_token(wire_model, "opus") {
        "frontier"
    } else if has_token(canonical_id, "sonnet") || has_token(wire_model, "sonnet") {
        "standard"
    } else if let Some(p) = prices {
        infer_tier_from_prices(p)
    } else {
        "standard"
    }
}

/// Returns true when a `--router-cloud` spec requests local-only routing (empty, `none`, or
/// `local`), allowing startup to skip loading or refreshing `models.dev`.
pub fn is_local_only(spec: &str) -> bool {
    matches!(
        spec.trim().to_ascii_lowercase().as_str(),
        "" | "none" | "local"
    )
}

/// A resolved cloud spillover candidate.
#[derive(Debug, Clone)]
pub struct CloudCandidate {
    /// Price/capability archetype label (`standard`/`frontier`) for the startup banner.
    pub tier_label: &'static str,
    pub name: String,
    pub wire: String,
    /// Per-candidate upstream endpoint resolved via `models.dev`.
    pub endpoint: ProviderEndpoint,
    /// Provider-level OpenAI-compat bridge kept when `endpoint` is a per-model native dialect.
    pub fallback_endpoint: Option<ProviderEndpoint>,
    /// Live USD/Mtok `[input, cache_read, cache_write, output]` from `models.dev`.
    pub price_override: Option<[f64; LEGS]>,
    /// Model capabilities & valid reasoning effort levels from `models.dev`.
    pub capabilities: ModelCapabilities,
}

/// Resolves a single `--router-cloud` spec through the `models.dev` registry, auto-detecting the
/// provider base URL, API key from environment variables, live USD/Mtok pricing, and model
/// capabilities. Returns `None` for a local-only spec (empty/`none`/`local`). `auto` expansion and
/// protocol-routability checks live in the caller (`CascadeRouter::load`).
pub fn resolve_cloud_candidate<F>(
    registry: &ModelsDevRegistry,
    spec: &str,
    env_lookup: F,
) -> Result<Option<CloudCandidate>, String>
where
    F: Fn(&str) -> Option<String>,
{
    if is_local_only(spec) {
        return Ok(None);
    }
    let raw = spec.trim();
    let resolved = registry.resolve_spec(raw, &env_lookup)?;
    let is_custom_url = resolved.endpoint.provider_id.starts_with("http://")
        || resolved.endpoint.provider_id.starts_with("https://");
    if resolved.endpoint.api_key.is_none() && !is_custom_url {
        return Err(format!(
            "cloud model `{raw}` resolved to provider `{}` ({}) which requires `{}` (or OPENROUTER_API_KEY) to be set",
            resolved.endpoint.provider_id, resolved.endpoint.base_url, resolved.endpoint.env_hint,
        ));
    }
    Ok(Some(CloudCandidate {
        tier_label: cloud_tier_label(
            &resolved.canonical_id,
            &resolved.wire_model,
            resolved.prices,
        ),
        name: resolved.canonical_id,
        wire: resolved.wire_model,
        endpoint: resolved.endpoint,
        fallback_endpoint: resolved.fallback_endpoint,
        price_override: resolved.prices,
        capabilities: resolved.capabilities,
    }))
}

/// The session's currently-held routing target (sticky across a turn).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeldTarget {
    Local,
    Cloud(String),
}

/// Why the cascade chose its target (surfaced in `x-warp34-route-basis` and metrics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingBasis {
    /// Held the session's current model (local or cloud) across a `tool_result` loop.
    SessionHeld,
    /// Cascade intake: the workhorse self-assessed the task as LOCAL-capable.
    CascadeIntakeLocal,
    /// Cascade intake: the workhorse self-assessed the task as needing the cloud lane.
    CascadeIntakeCloud,
    /// Cascade observation: lexical struggle crossed the bar; escalated a local session.
    CascadeObservationSpill,
    /// Cascade default: local (no intake lane, no struggle escalation).
    CascadeLocal,
    /// Cascade trivial fast-path: a standalone chat acknowledgment skipped the intake readout.
    CascadeTrivialLocal,
}

impl RoutingBasis {
    pub fn as_header_str(self) -> &'static str {
        match self {
            Self::SessionHeld => "session_held",
            Self::CascadeIntakeLocal => "cascade_intake_local",
            Self::CascadeIntakeCloud => "cascade_intake_cloud",
            Self::CascadeObservationSpill => "cascade_observation_spill",
            Self::CascadeLocal => "cascade_local",
            Self::CascadeTrivialLocal => "cascade_trivial_local",
        }
    }
}

/// A resolved cloud routing target.
#[derive(Debug, Clone)]
pub struct CloudRouteTarget {
    pub name: String,
    pub wire: String,
    pub endpoint: ProviderEndpoint,
    pub fallback_endpoint: Option<ProviderEndpoint>,
    pub prices: [f64; LEGS],
    pub capabilities: ModelCapabilities,
}

/// Where the cascade routes a request.
#[derive(Debug, Clone)]
pub enum RouteTarget {
    Local,
    Cloud(Box<CloudRouteTarget>),
}

/// The cascade's routing decision. `struggle_score` is the lexical observation signal
/// (the two fields formerly named `p_pass`/`local_p_pass` both carried it; there is no `P(pass)`).
#[derive(Debug, Clone)]
pub struct RoutingDecision {
    pub target: RouteTarget,
    pub struggle_score: f64,
    pub reasoning_effort: String,
    pub basis: RoutingBasis,
    pub latency_ms: f64,
    /// Intake-assessed lane label (LOCAL/CLOUD) for the new human turn, if any.
    pub intake_tier: Option<&'static str>,
    /// Confidence of the intake assessment (chosen lane probability; 1.0 for explicit choice).
    pub intake_confidence: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_tier_label_tokens_prices_and_default() {
        assert_eq!(
            cloud_tier_label("claude-opus-5.5", "claude-opus-5.5", None),
            "frontier"
        );
        assert_eq!(
            cloud_tier_label("claude-sonnet-5.5", "claude-sonnet-5.5", None),
            "standard"
        );
        // Expensive output -> frontier; cheap -> standard.
        assert_eq!(
            cloud_tier_label("some-model", "some-model", Some([0.0, 0.0, 0.0, 30.0])),
            "frontier"
        );
        assert_eq!(
            cloud_tier_label("some-model", "some-model", Some([0.0, 0.0, 0.0, 3.0])),
            "standard"
        );
        assert_eq!(
            cloud_tier_label("some-model", "some-model", None),
            "standard"
        );
    }

    #[test]
    fn local_only_spec_detects_empty_and_none_aliases() {
        assert!(is_local_only(""));
        assert!(is_local_only("none"));
        assert!(is_local_only("LOCAL"));
        assert!(is_local_only("  "));
        assert!(!is_local_only("auto"));
        assert!(!is_local_only("openai/gpt-5"));
    }

    #[test]
    fn resolve_cloud_candidate_single_spec_and_key_validation() {
        let reg = ModelsDevRegistry::from_json_bytes(
            br#"{"deepseek":{"id":"deepseek","api":"https://api.deepseek.com/v1","npm":"@ai-sdk/openai-compatible","env":["DEEPSEEK_API_KEY"],"models":{"deepseek-v4-pro":{"id":"deepseek-v4-pro","cost":{"input":0.3,"output":1.2}}}}}"#,
        )
        .unwrap();
        // Local-only specs resolve to no candidate without touching the registry.
        assert!(
            resolve_cloud_candidate(&reg, "none", |_| None)
                .unwrap()
                .is_none()
        );
        assert!(
            resolve_cloud_candidate(&reg, "  ", |_| None)
                .unwrap()
                .is_none()
        );
        // A missing provider API key fails fast with the env hint.
        let err = resolve_cloud_candidate(&reg, "deepseek/deepseek-v4-pro", |_| None)
            .expect_err("missing key should fail");
        assert!(err.contains("DEEPSEEK_API_KEY"), "err: {err}");
        let cand = resolve_cloud_candidate(&reg, "deepseek/deepseek-v4-pro", |k| {
            (k == "DEEPSEEK_API_KEY").then(|| "ds-key".to_string())
        })
        .unwrap()
        .expect("candidate");
        assert_eq!(cand.wire, "deepseek-v4-pro");
        assert_eq!(cand.tier_label, "standard");
    }
}
