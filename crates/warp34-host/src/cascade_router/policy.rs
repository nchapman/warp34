//! Cascade router types and cloud-candidate resolution via the `models.dev` registry.
//!
//! The old `P(pass)` / Stage-1/2 / PII decision logic has been removed; routing is now
//! the cascade (intake local/cloud lane + lexical struggle observation, see [`super::cascade`]). What
//! remains here is the routing target/decision vocabulary and the resolution of swappable cloud
//! candidates. Routing uses a single cloud lane (the first-configured candidate, assumed
//! frontier-capable); the `standard`/`frontier` slot inferred below is pricing/capability metadata
//! only, not a routing tier. Slot inference is driven by explicit tier prefixes, model-ID tokens,
//! and live `models.dev` pricing — no runtime catalog or GPU model is involved.

use super::registry::{
    ModelCapabilities, ModelsDevRegistry, ProviderEndpoint, WireDialect, infer_tier_from_prices,
};

/// Number of USD/Mtok price legs: `[input, cache_read, cache_write, output]`.
pub const LEGS: usize = 4;

/// Canonical reference slot for the mid/workhorse remote tier (`standard`).
pub const REMOTE_SONNET_SLOT: usize = 2;
/// Canonical reference slot for the frontier/heavy remote tier (`frontier`).
pub const REMOTE_OPUS_SLOT: usize = 1;

/// Maps a remote slot to its generalized tier label.
pub fn remote_tier_label(slot: usize) -> &'static str {
    if slot == REMOTE_OPUS_SLOT {
        "frontier"
    } else {
        "standard"
    }
}

/// Resolves an explicit remote tier prefix (`standard=`/`sonnet=` or `frontier=`/`opus=`).
pub fn resolve_remote_tier_slot(token: &str) -> Option<usize> {
    match token.trim().to_ascii_lowercase().as_str() {
        "standard" | "sonnet" => Some(REMOTE_SONNET_SLOT),
        "frontier" | "opus" => Some(REMOTE_OPUS_SLOT),
        _ => None,
    }
}

/// Maps any swappable cloud model to the generalized two-tier remote archetypes.
///
/// Precedence:
/// 1. Explicit tier prefix (`standard=`/`sonnet=` or `frontier=`/`opus=`).
/// 2. Explicit archetype token in the model ID (`"opus"` vs `"sonnet"`).
/// 3. Live `models.dev` output pricing (`> $15/M` -> `frontier`, `<= $15/M` -> `standard`).
/// 4. Default fallback: `standard`.
pub fn infer_remote_slot(
    explicit_tier: Option<&str>,
    canonical_id: &str,
    wire_model: &str,
    prices: Option<[f64; LEGS]>,
) -> Result<usize, String> {
    if let Some(tier) = explicit_tier {
        return resolve_remote_tier_slot(tier)
            .ok_or_else(|| format!("unknown remote tier `{tier}`"));
    }
    let has_token = |s: &str, needle: &str| {
        s.split(|c: char| !c.is_ascii_alphanumeric())
            .any(|tok| tok.eq_ignore_ascii_case(needle))
    };
    let tier = if has_token(canonical_id, "opus") || has_token(wire_model, "opus") {
        "frontier"
    } else if has_token(canonical_id, "sonnet") || has_token(wire_model, "sonnet") {
        "standard"
    } else if let Some(p) = prices {
        infer_tier_from_prices(p)
    } else {
        "standard"
    };
    Ok(resolve_remote_tier_slot(tier).unwrap_or(REMOTE_SONNET_SLOT))
}

/// Returns true when `--router-cloud-models` requests local-only routing (`[]`, `none`, or `local`),
/// allowing startup to skip loading or refreshing `models.dev`.
pub fn is_local_only_cloud_filter(filter: &[String]) -> bool {
    let non_empty: Vec<&str> = filter
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    non_empty.is_empty()
        || (non_empty.len() == 1
            && matches!(non_empty[0].to_ascii_lowercase().as_str(), "none" | "local"))
}

/// A resolved cloud spillover candidate.
#[derive(Debug, Clone)]
pub struct CloudCandidate {
    pub slot: usize,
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

/// Resolves cloud candidates through the `models.dev` registry, auto-detecting provider base URLs,
/// API keys from environment variables, live USD/Mtok pricing, and model capabilities.
pub fn resolve_cloud_candidates_from_registry<F>(
    registry: &ModelsDevRegistry,
    filter: &[String],
    env_lookup: F,
) -> Result<Vec<CloudCandidate>, String>
where
    F: Fn(&str) -> Option<String>,
{
    if is_local_only_cloud_filter(filter) {
        return Ok(Vec::new());
    }
    let auto_expanded = filter.len() == 1 && filter[0].trim().eq_ignore_ascii_case("auto");
    let specs: Vec<String> = if auto_expanded {
        registry.default_models_for_env(&env_lookup)
    } else {
        filter
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    };
    if specs.is_empty() {
        return Ok(Vec::new());
    }

    let mut out = Vec::with_capacity(specs.len());
    for raw in &specs {
        let resolved = registry.resolve_spec(raw, &env_lookup)?;
        // Hard rule: cloud spillover speaks OpenAI Chat Completions only. Fail fast at startup on
        // endpoints with no Chat-capable path. A native primary with a Chat bridge stays routable.
        if resolved.endpoint.dialect == WireDialect::AnthropicNative
            && !resolved
                .fallback_endpoint
                .as_ref()
                .is_some_and(|f| f.dialect != WireDialect::AnthropicNative)
        {
            if auto_expanded {
                eprintln!(
                    "[warp34-cascade] skipping auto-selected `{raw}`: Anthropic-native endpoint ({}) \
                     cannot spill — cloud spillover is OpenAI Chat Completions only",
                    resolved.endpoint.base_url
                );
                continue;
            }
            return Err(format!(
                "cloud model `{raw}` resolves to an Anthropic-native endpoint ({}); cloud spillover supports OpenAI Chat Completions APIs only — configure an OpenAI-compatible endpoint for this model",
                resolved.endpoint.base_url
            ));
        }
        let is_custom_url = resolved.endpoint.provider_id.starts_with("http://")
            || resolved.endpoint.provider_id.starts_with("https://");
        if resolved.endpoint.api_key.is_none() && !is_custom_url {
            return Err(format!(
                "cloud model `{raw}` resolved to provider `{}` ({}) which requires `{}` (or OPENROUTER_API_KEY) to be set",
                resolved.endpoint.provider_id,
                resolved.endpoint.base_url,
                resolved.endpoint.env_hint,
            ));
        }

        let slot = infer_remote_slot(
            resolved.explicit_tier.as_deref(),
            &resolved.canonical_id,
            &resolved.wire_model,
            resolved.prices,
        )
        .map_err(|e| format!("{e} in --router-cloud-models `{raw}`"))?;

        out.push(CloudCandidate {
            slot,
            name: resolved.canonical_id,
            wire: resolved.wire_model,
            endpoint: resolved.endpoint,
            fallback_endpoint: resolved.fallback_endpoint,
            price_override: resolved.prices,
            capabilities: resolved.capabilities,
        });
    }
    Ok(out)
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
    /// Cascade intake: the workhorse self-assessed the task as needing a cloud tier.
    CascadeIntakeCloud,
    /// Cascade observation: lexical struggle crossed the bar; escalated a local session.
    CascadeObservationSpill,
    /// Cascade default: local (no intake tier, no struggle escalation).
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
    pub slot: usize,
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
    /// Intake-assessed tier label (LOCAL/STANDARD/FRONTIER) for the new human turn, if any.
    pub intake_tier: Option<&'static str>,
    /// Confidence of the intake assessment (chosen tier probability; 1.0 for explicit choice).
    pub intake_confidence: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_tier_labels_and_explicit_prefixes() {
        assert_eq!(remote_tier_label(REMOTE_OPUS_SLOT), "frontier");
        assert_eq!(remote_tier_label(REMOTE_SONNET_SLOT), "standard");
        assert_eq!(resolve_remote_tier_slot("frontier"), Some(REMOTE_OPUS_SLOT));
        assert_eq!(resolve_remote_tier_slot("sonnet"), Some(REMOTE_SONNET_SLOT));
        assert_eq!(resolve_remote_tier_slot("bogus"), None);
    }

    #[test]
    fn infer_remote_slot_tokens_prices_and_default() {
        assert_eq!(
            infer_remote_slot(None, "claude-opus-5.5", "claude-opus-5.5", None).unwrap(),
            REMOTE_OPUS_SLOT
        );
        assert_eq!(
            infer_remote_slot(None, "claude-sonnet-5.5", "claude-sonnet-5.5", None).unwrap(),
            REMOTE_SONNET_SLOT
        );
        // Expensive output -> frontier; cheap -> standard.
        assert_eq!(
            infer_remote_slot(
                None,
                "some-model",
                "some-model",
                Some([0.0, 0.0, 0.0, 30.0])
            )
            .unwrap(),
            REMOTE_OPUS_SLOT
        );
        assert_eq!(
            infer_remote_slot(None, "some-model", "some-model", Some([0.0, 0.0, 0.0, 3.0]))
                .unwrap(),
            REMOTE_SONNET_SLOT
        );
        assert_eq!(
            infer_remote_slot(None, "some-model", "some-model", None).unwrap(),
            REMOTE_SONNET_SLOT
        );
        assert_eq!(
            infer_remote_slot(Some("frontier"), "x", "x", None).unwrap(),
            REMOTE_OPUS_SLOT
        );
        assert!(infer_remote_slot(Some("bogus"), "x", "x", None).is_err());
    }

    #[test]
    fn local_only_cloud_filter_detects_empty_and_none_aliases() {
        assert!(is_local_only_cloud_filter(&[]));
        assert!(is_local_only_cloud_filter(&["none".to_string()]));
        assert!(is_local_only_cloud_filter(&["local".to_string()]));
        assert!(is_local_only_cloud_filter(&["  ".to_string()]));
        assert!(!is_local_only_cloud_filter(&["auto".to_string()]));
        assert!(!is_local_only_cloud_filter(&["openai/gpt-5".to_string()]));
    }
}
