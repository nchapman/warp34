//! Routing policy, local model slot auto-mapping, and ARC-1.0 Stage 1/2/PII decision logic.

use super::{
    heads::{ArcHeads, ArcRuntimeCatalog, LEGS, PiiSignalPrediction, StageOnePrediction},
    input::TurnEvent,
    registry::{
        ModelCapabilities, ModelsDevRegistry, ProviderEndpoint, WireDialect, infer_tier_from_prices,
    },
};
use std::collections::HashSet;

/// Default `prefer-local` threshold on the local model's `P(pass)` (`rayline-arc-decide` parity).
pub const DEFAULT_PREFER_LOCAL_MIN_P_PASS: f64 = 0.65;

/// Default `local-first` return bar: a cloud-held session returns to local once the local
/// model's biased `P(pass)` climbs back to this value.
pub const DEFAULT_LOCAL_FIRST_MIN_P_PASS: f64 = 0.40;
/// Hysteresis gap below the `local-first` return bar. Local is sticky: a local session only
/// spills to cloud when `P(pass)` drops below `min_p_pass - LOCAL_FIRST_HYSTERESIS` (a clear
/// failure), so noisy mid-session dips in the head's prediction do not eject a capable local
/// model. Cloud is leaky: it returns to local as soon as `P(pass)` recovers to the return bar.
pub const LOCAL_FIRST_HYSTERESIS: f64 = 0.15;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RoutingPolicy {
    /// Stay local whenever the local model clears `min_p_pass`; otherwise pick the best
    /// cloud model by `value_usd * P(pass) - expected_cost`.
    PreferLocal { min_p_pass: f64, value_usd: f64 },
    /// Pure utility maximization across local ($0) + cloud models with `value_usd`.
    Utility { value_usd: f64 },
    /// Local-first application focused on warp34's local-inference use case: local is the
    /// default and is sticky (spills only on a clear `P(pass)` failure), cloud is leaky
    /// (returns to local once `P(pass)` recovers to `min_p_pass`), and local reasoning effort
    /// honors the user's configured base effort rather than being cost-steered downward. The
    /// ARC head's `P(pass)` is a soft signal, not a cost-optimized gate. No `value_usd`.
    LocalFirst { min_p_pass: f64 },
    /// Cascade: intake capability tier (workhorse self-assessment via the in-process decision
    /// readout) + mid-trajectory lexical struggle observation. `operating_point` selects the
    /// exported struggle threshold (e.g. `p80`) above which a held-local session escalates.
    /// No ARC `P(pass)` lane/spill; the encoder is retained only for the PII guard.
    Cascade { operating_point: &'static str },
}

impl RoutingPolicy {
    pub fn from_args(
        policy: &str,
        min_p_pass: f64,
        value_usd_override: Option<f64>,
    ) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&min_p_pass) {
            return Err(format!(
                "--router-min-p-pass must be in 0.0..=1.0, got {min_p_pass}"
            ));
        }
        match policy.trim().to_ascii_lowercase().as_str() {
            "local-first" | "local_first" => Ok(Self::LocalFirst { min_p_pass }),
            "cascade" => Ok(Self::Cascade {
                operating_point: "p80",
            }),
            "prefer-local" | "prefer_local" => Ok(Self::PreferLocal {
                min_p_pass,
                value_usd: value_usd_override.unwrap_or(1.5),
            }),
            "sage" => Ok(Self::Utility {
                value_usd: value_usd_override.unwrap_or(4.5),
            }),
            "swift" => Ok(Self::Utility {
                value_usd: value_usd_override.unwrap_or(0.1),
            }),
            other => Err(format!(
                "invalid --router-policy `{other}` (expected cascade, local-first, prefer-local, sage, or swift)"
            )),
        }
    }
}

/// Default `--router-min-p-pass` for a policy label: `prefer-local` keeps the rayline-parity
/// 0.65 bar; the local-first default (and other labels) use the lower local-first return bar.
pub fn default_min_p_pass_for(policy_label: &str) -> f64 {
    if policy_label.eq_ignore_ascii_case("prefer-local")
        || policy_label.eq_ignore_ascii_case("prefer_local")
    {
        DEFAULT_PREFER_LOCAL_MIN_P_PASS
    } else {
        DEFAULT_LOCAL_FIRST_MIN_P_PASS
    }
}

/// Trained ARC-1.0 local anchor for 80B-A3B MoE (`qwen3.8-flash-next`, 2 Stage-2 actions).
pub const LOCAL_FLASH_NEXT_SLOT: usize = 53;
/// Trained ARC-1.0 local anchor for small/9B-class models (`qwen3.5-9b`, 4 Stage-2 actions).
pub const LOCAL_9B_SLOT: usize = 54;
/// Canonical ARC-1.0 reference slot for the ~27B local model target (`qwen3.8-27b`, 4 Stage-2
/// actions: `down` / `none` / `up` / unsteered).
pub const DEFAULT_LOCAL_SLOT: usize = 55;
/// Canonical ARC-1.0 reference slot for the mid/workhorse remote tier (`claude-sonnet-5.5`).
pub const REMOTE_SONNET_SLOT: usize = 2;
/// Canonical ARC-1.0 reference slot for the frontier/heavy remote tier (`claude-opus-5.5`).
pub const REMOTE_OPUS_SLOT: usize = 1;

/// Calibrated local routing profile pairing one of ARC-1.0's three trained local anchors
/// (`[54] qwen3.5-9b`, `[55] qwen3.8-27b`, `[53] qwen3.8-flash-next`) with a monotone
/// logit-space ability offset (`local_p' = sigmoid(logit(local_p) + logit_bias)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalProfile {
    pub slot: usize,
    pub logit_bias: f64,
}

fn has_ascii_token(haystack: &str, needle: &str) -> bool {
    haystack
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
        .any(|tok| tok.eq_ignore_ascii_case(needle))
}

/// Maps a served local `warp34` model ID/path onto its empirically calibrated ARC-1.0 anchor
/// slot and logit bias (all calibrated on the 4-task `--preset router` coding/agentic suite:
/// `live_code_bench` N=50, `bfcl_v4` N=100, `gpqa_diamond` N=50, `swe_bench_verified_mini_agentic`
/// N=50 at native `262K` context, `--reasoning-effort medium`, `omit_max_tokens=True`; anchors:
/// `[54] qwen3.5-9b` = `51.50%`, `[55] qwen3.8-27b` = `72.00%`):
/// - `Flash-Next` (`flash-next` / `flash_next`): `[53]` `qwen3.8-flash-next`, `bias = 0.0`
/// - `SenseNova-Loop-9B`: `[54]` `qwen3.5-9b`, `bias = +0.50` (`63.50%` macro avg: `86.0%` SWE, `72.0%` LCB, `32.0%` BFCL, `64.0%` GPQA)
/// - `Qwen3.6-35B-A3B`: `[54]` `qwen3.5-9b`, `bias = +0.45` (`62.00%` macro avg: `54.0%` SWE, `62.0%` LCB, `44.0%` BFCL, `88.0%` GPQA)
/// - `Ornith-1.5-9B`: `[54]` `qwen3.5-9b`, `bias = +0.35` (`60.25%` macro avg: `68.0%` SWE, `56.0%` LCB, `35.0%` BFCL, `82.0%` GPQA)
/// - `Apex-35B` (`apex-35b` / `apex_35b`): `[55]` `qwen3.8-27b`, `bias = -0.30` (`66.00%` macro avg: `80.0%` SWE, `52.0%` LCB, `54.0%` BFCL, `78.0%` GPQA)
/// - `Ornith-1.5-35B`: `[55]` `qwen3.8-27b`, `bias = -0.15` (`68.75%` macro avg: `78.0%` SWE, `68.0%` LCB, `41.0%` BFCL, `88.0%` GPQA)
/// - `Ternary-Bonsai-2.5-27B`: `[55]` `qwen3.8-27b`, `bias = -0.05` (`70.50%` macro avg: `80.0%` SWE, `70.0%` LCB, `48.0%` BFCL, `84.0%` GPQA)
/// - Small `<= 14B` models (`0.5b`..`14b`): `[54]` `qwen3.5-9b`, `bias = 0.0`
/// - Default (including `27B` and arbitrary/third-party local models): `[55]` `qwen3.8-27b`, `bias = 0.0`
pub fn infer_local_profile(model_name: &str, catalog: &ArcRuntimeCatalog) -> LocalProfile {
    // Match only the model basename/leaf segment so parent directory names never skew matching.
    let trimmed = model_name.trim().trim_end_matches(['/', '\\']);
    let leaf = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
    let lower = leaf.to_ascii_lowercase();
    let is_small = [
        "0.5b", "0.8b", "1b", "1.5b", "1.7b", "2b", "3b", "4b", "7b", "8b", "9b", "12b", "14b",
    ]
    .iter()
    .any(|sz| has_ascii_token(&lower, sz));
    let (raw_slot, logit_bias) = if lower.contains("flash-next") || lower.contains("flash_next") {
        (LOCAL_FLASH_NEXT_SLOT, 0.0)
    } else if lower.contains("sensenova") && lower.contains("loop") && has_ascii_token(&lower, "9b")
    {
        (LOCAL_9B_SLOT, 0.50)
    } else if (lower.contains("qwen3.6") || lower.contains("qwen3_6"))
        && has_ascii_token(&lower, "35b")
    {
        (LOCAL_9B_SLOT, 0.45)
    } else if lower.contains("ornith") && has_ascii_token(&lower, "9b") {
        (LOCAL_9B_SLOT, 0.35)
    } else if lower.contains("apex-35b") || lower.contains("apex_35b") {
        (DEFAULT_LOCAL_SLOT, -0.30)
    } else if lower.contains("ornith") && has_ascii_token(&lower, "35b") {
        (DEFAULT_LOCAL_SLOT, -0.15)
    } else if lower.contains("bonsai") && has_ascii_token(&lower, "27b") {
        (DEFAULT_LOCAL_SLOT, -0.05)
    } else if is_small {
        (LOCAL_9B_SLOT, 0.0)
    } else {
        (DEFAULT_LOCAL_SLOT, 0.0)
    };
    LocalProfile {
        slot: raw_slot.min(catalog.models.len().saturating_sub(1)),
        logit_bias,
    }
}

/// Convenience wrapper returning just the resolved local anchor slot.
pub fn infer_local_slot(model_name: &str, catalog: &ArcRuntimeCatalog) -> usize {
    infer_local_profile(model_name, catalog).slot
}

/// Applies a monotone logit-space calibration offset (`sigmoid(logit(p) + bias)`) to a Stage-1
/// pass probability `p`. Returns `p` clamped to `[0, 1]` when `bias == 0.0` or non-finite.
pub fn apply_logit_bias(p: f64, bias: f64) -> f64 {
    let clamped = p.clamp(0.0, 1.0);
    if bias == 0.0 || !bias.is_finite() {
        return clamped;
    }
    let eps = 1e-6;
    let p_safe = clamped.clamp(eps, 1.0 - eps);
    let logit = (p_safe / (1.0 - p_safe)).ln();
    1.0 / (1.0 + (-(logit + bias)).exp())
}

/// Human-readable archetype label for a resolved remote cloud slot.
pub fn remote_tier_label(slot: usize) -> &'static str {
    if slot == REMOTE_OPUS_SLOT {
        "frontier"
    } else {
        "standard"
    }
}

#[derive(Debug, Clone)]
pub struct CloudCandidate {
    pub slot: usize,
    pub name: String,
    pub wire: String,
    /// Per-candidate upstream endpoint resolved via `models.dev`.
    pub endpoint: ProviderEndpoint,
    /// Provider-level OpenAI-compat bridge kept when `endpoint` is a per-model native
    /// dialect (e.g. `opencode-go` Anthropic-npm models); selected per request protocol.
    pub fallback_endpoint: Option<ProviderEndpoint>,
    /// Live USD/Mtok `[input, cache_read, cache_write, output]` from `models.dev` (overrides slot price).
    pub price_override: Option<[f64; LEGS]>,
    /// Model capabilities & valid reasoning effort levels from `models.dev`.
    pub capabilities: ModelCapabilities,
}

/// Resolves an explicit remote tier prefix (`standard=`/`sonnet=` or `frontier=`/`opus=`) to one
/// of the two canonical remote ARC-1.0 archetypes (`REMOTE_SONNET_SLOT` or `REMOTE_OPUS_SLOT`).
pub fn resolve_remote_tier_slot(token: &str, catalog: &ArcRuntimeCatalog) -> Option<usize> {
    let idx = match token.trim().to_ascii_lowercase().as_str() {
        "standard" | "sonnet" => REMOTE_SONNET_SLOT,
        "frontier" | "opus" => REMOTE_OPUS_SLOT,
        _ => return None,
    };
    (idx < catalog.models.len()).then_some(idx)
}

/// Maps any swappable cloud model to the generalized two-tier remote ARC-1.0 archetypes:
/// `REMOTE_SONNET_SLOT` (`claude-sonnet-5.5`, `standard`) or `REMOTE_OPUS_SLOT`
/// (`claude-opus-5.5`, `frontier`).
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
    catalog: &ArcRuntimeCatalog,
) -> Result<usize, String> {
    if let Some(tier) = explicit_tier {
        return resolve_remote_tier_slot(tier, catalog)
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
    Ok(resolve_remote_tier_slot(tier, catalog)
        .unwrap_or_else(|| REMOTE_SONNET_SLOT.min(catalog.models.len().saturating_sub(1))))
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

/// Resolves cloud candidates through the `models.dev` registry, auto-detecting provider base URLs,
/// API keys from environment variables, live USD/Mtok pricing, and model capabilities.
pub fn resolve_cloud_candidates_from_registry<F>(
    registry: &ModelsDevRegistry,
    catalog: &ArcRuntimeCatalog,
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
        // Hard rule: ARC cloud spillover speaks OpenAI Chat Completions only. Fail fast
        // at startup on endpoints with no Chat-capable path instead of silently degrading
        // at request time. A native primary with a Chat bridge fallback stays routable:
        // `endpoint_for_protocol` selects the bridge for Chat egress.
        if resolved.endpoint.dialect == WireDialect::AnthropicNative
            && !resolved
                .fallback_endpoint
                .as_ref()
                .is_some_and(|f| f.dialect != WireDialect::AnthropicNative)
        {
            // `auto` is best-effort env-derived selection: skip defaults that cannot
            // spill under the Chat-only lock (e.g. ANTHROPIC_API_KEY alone) instead of
            // refusing to start. Explicit specs still fail fast below.
            if auto_expanded {
                eprintln!(
                    "[warp34-arc] skipping auto-selected `{raw}`: Anthropic-native endpoint ({}) \
                     cannot spill — cloud spillover is OpenAI Chat Completions only",
                    resolved.endpoint.base_url
                );
                continue;
            }
            return Err(format!(
                "cloud model `{raw}` resolves to an Anthropic-native endpoint ({}); ARC cloud spillover supports OpenAI Chat Completions APIs only — configure an OpenAI-compatible endpoint for this model",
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
            catalog,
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

/// Last served routing target for a session, held symmetrically across `TurnEvent::ToolResult`
/// loops to match `rayline-arc-decide` (`Local` or a specific cloud model's `wire` ID).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeldTarget {
    Local,
    Cloud(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingBasis {
    /// Local-only mode (no cloud upstream configured); Stage 2 selects reasoning effort.
    LocalOnlyEffort,
    /// Sensitive PII/credential class triggered `signals.pii.payload`; pinned locally.
    PiiPinnedLocal,
    /// Local radix KV prefix cache is warm on a continuing session; stayed local to preserve KV.
    WarmKvStayLocal,
    /// Held the session's current model (local or cloud) across a `tool_result` loop.
    SessionHeld,
    /// Local model cleared `prefer-local` `min_p_pass` threshold.
    PreferLocal,
    /// Local-first policy chose local (default lane, or returned from a cloud hold).
    LocalFirst,
    /// Local model won utility maximization `V * P(pass) - expected_cost`.
    UtilityLocal,
    /// Spilled over to best cloud model under `V * P(pass) - expected_cost`.
    CloudSpillover,
    /// Cascade intake: the workhorse self-assessed the task as LOCAL-capable.
    CascadeIntakeLocal,
    /// Cascade intake: the workhorse self-assessed the task as needing a cloud tier.
    CascadeIntakeCloud,
    /// Cascade observation: lexical struggle crossed the bar; escalated a local session.
    CascadeObservationSpill,
    /// Cascade default: local (no intake tier, no struggle escalation).
    CascadeLocal,
}

impl RoutingBasis {
    pub fn as_header_str(self) -> &'static str {
        match self {
            Self::LocalOnlyEffort => "local_only_effort",
            Self::PiiPinnedLocal => "pii_pinned_local",
            Self::WarmKvStayLocal => "warm_kv_stay_local",
            Self::SessionHeld => "session_held",
            Self::PreferLocal => "prefer_local",
            Self::LocalFirst => "local_first",
            Self::UtilityLocal => "utility_local",
            Self::CloudSpillover => "cloud_spillover",
            Self::CascadeIntakeLocal => "cascade_intake_local",
            Self::CascadeIntakeCloud => "cascade_intake_cloud",
            Self::CascadeObservationSpill => "cascade_observation_spill",
            Self::CascadeLocal => "cascade_local",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CloudRouteTarget {
    pub slot: usize,
    pub name: String,
    pub wire: String,
    pub endpoint: ProviderEndpoint,
    /// Compat-bridge fallback selected per request protocol (see `ResolvedCloudSpec`).
    pub fallback_endpoint: Option<ProviderEndpoint>,
    pub prices: [f64; LEGS],
    pub capabilities: ModelCapabilities,
}

#[derive(Debug, Clone)]
pub enum RouteTarget {
    Local,
    Cloud(Box<CloudRouteTarget>),
}

#[derive(Debug, Clone)]
pub struct RoutingDecision {
    pub target: RouteTarget,
    pub p_pass: f64,
    pub local_p_pass: f64,
    pub reasoning_effort: String,
    pub basis: RoutingBasis,
    pub pii_triggered: Vec<String>,
    pub latency_ms: f64,
}

fn expected_cost_usd(usage: &[f64; LEGS], rates: &[f64; LEGS]) -> f64 {
    usage
        .iter()
        .zip(rates)
        .map(|(toks, rate)| if toks.is_finite() { toks * rate } else { 0.0 })
        .sum::<f64>()
        / 1_000_000.0
}

/// Map ARC Stage-2 `(effort, level)` action fields to `warp34`'s canonical reasoning effort.
///
/// In `ARC-1.0` (`rayline-arc-decide` `release.rs` / `rayline-arc-routes` `shape.rs`), every
/// Stage-2 action runs with `thinking.mode = "on"`: `effort` is the base model effort
/// (`"default"`, `"medium"`, `"high"`) and `level` (`Thinking::steering_level`) is a
/// `-1 / 0 / +1` steering delta (`"down"`, `"none"` / `None`, `"up"`). `level == Some("none")`
/// means *unsteered* baseline thinking, not disabled thinking.
pub(crate) fn map_arc_effort_to_warp34(effort: &str, level: Option<&str>) -> &'static str {
    match (effort, level) {
        ("none" | "off", _) => "none",
        ("minimal", Some("up")) => "low",
        ("minimal", _) => "minimal",
        ("low", Some("up")) => "medium",
        ("low", _) => "low",
        ("default" | "medium", Some("down")) => "low",
        ("default" | "medium", Some("up")) => "high",
        ("default" | "medium", _) => "medium",
        ("high", Some("down")) => "medium",
        ("high", Some("up")) => "xhigh",
        ("high", _) => "high",
        ("xhigh" | "max", Some("down")) => "high",
        ("xhigh" | "max", _) => "xhigh",
        _ => "medium",
    }
}

/// Select the best Stage-2 reasoning effort for `model_slot` using multi-block pooled history,
/// filtering to supported arms (`quality_support && usage_support`), using `catalog.stage_two_cost_weight`,
/// effective `rates_override` (from `models.dev` when present), and scoring each action by its
/// best (`max`) supported arm (`rayline-arc-decide` parity).
fn choose_effort_for_slot(
    heads: &ArcHeads,
    block_readouts: &[Vec<f32>],
    block_roles: &[String],
    model_slot: usize,
    rates_override: Option<[f64; LEGS]>,
    cost_weight_override: Option<f32>,
) -> String {
    let actions: Vec<&super::heads::ArcActionEntry> = heads
        .catalog
        .actions
        .iter()
        .filter(|a| a.model == model_slot && !a.arms.is_empty())
        .collect();
    if actions.is_empty() {
        return "medium".to_string();
    }
    let all_arms: Vec<usize> = actions
        .iter()
        .flat_map(|a| a.arms.iter().copied())
        .filter(|&arm| {
            heads
                .stage_two
                .quality_support
                .get(arm)
                .copied()
                .unwrap_or(false)
                && heads
                    .stage_two
                    .usage_support
                    .get(arm)
                    .copied()
                    .unwrap_or(false)
        })
        .collect();
    if all_arms.is_empty() {
        return "medium".to_string();
    }
    let Ok(scored) = heads
        .stage_two
        .predict_arms(block_readouts, block_roles, &[], &all_arms)
    else {
        return "medium".to_string();
    };
    let score_map: std::collections::HashMap<usize, super::heads::ArmScore> =
        scored.into_iter().collect();
    let rates = rates_override
        .or(heads.catalog.model_prices[model_slot])
        .unwrap_or([0.0; LEGS]);
    let cost_weight = cost_weight_override
        .filter(|w| w.is_finite() && *w >= 0.0)
        .unwrap_or(heads.catalog.stage_two_cost_weight as f32);

    let mut best_effort = "medium";
    let mut best_score = f32::NEG_INFINITY;
    for action in &actions {
        let mut action_best = f32::NEG_INFINITY;
        for &arm in &action.arms {
            if let Some(s) = score_map.get(&arm) {
                let arm_cost: f32 = s
                    .usage
                    .iter()
                    .zip(&rates)
                    .map(|(toks, r)| toks * (*r as f32))
                    .sum::<f32>()
                    / 1_000_000.0;
                let score = s.quality - cost_weight * arm_cost;
                if score.is_finite() && score > action_best {
                    action_best = score;
                }
            }
        }
        if action_best > best_score {
            best_score = action_best;
            best_effort = map_arc_effort_to_warp34(&action.effort, action.level.as_deref());
        }
    }
    best_effort.to_string()
}

pub struct DecideInput<'a> {
    pub block_readouts: &'a [Vec<f32>],
    pub block_roles: &'a [String],
    pub prompt_tokens: usize,
    pub has_tools: bool,
    pub has_images: bool,
    pub warm_local_kv: bool,
    pub event: TurnEvent,
    pub held_target: Option<&'a HeldTarget>,
    pub local_slot: usize,
    pub local_logit_bias: f64,
    /// User-configured base reasoning effort honored for local turns under `LocalFirst`
    /// (no cost-aware down-steering of free local tokens).
    pub local_base_effort: String,
    pub cloud_candidates: &'a [CloudCandidate],
    pub policy: RoutingPolicy,
    pub pin_pii_classes: &'a HashSet<String>,
}

/// Which lane the `local-first` policy selects for a turn. Pure decision core (no heads / IO)
/// so the asymmetric hysteresis is exhaustively unit-testable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LocalFirstLane {
    /// Serve locally: the default lane, a sticky local hold, or a return from cloud.
    Local,
    /// Keep the session's current cloud model (cloud holds only while local is clearly below
    /// the return bar).
    HoldCloud,
    /// Spill to the best capable cloud model (clear local failure with no cloud hold).
    SpillCloud,
}

/// Asymmetric local-first hysteresis: local is sticky (spills only below the clear-fail floor
/// `min_p_pass - LOCAL_FIRST_HYSTERESIS`), cloud is leaky (returns to local at `min_p_pass`).
/// A fresh `TaskStart`/`UserMessage` turn re-decides from the local-first default.
pub(crate) fn local_first_lane(
    local_p: f64,
    min_p_pass: f64,
    event: TurnEvent,
    held: Option<&HeldTarget>,
    warm_local_kv: bool,
) -> (LocalFirstLane, RoutingBasis) {
    let return_bar = min_p_pass;
    let spill_floor = (min_p_pass - LOCAL_FIRST_HYSTERESIS).clamp(0.0, min_p_pass);
    let escape = matches!(event, TurnEvent::TaskStart | TurnEvent::UserMessage);
    let held_cloud = matches!(held, Some(HeldTarget::Cloud(_)));
    let held_local = matches!(held, Some(HeldTarget::Local));

    // Cloud is leaky: on a continuing tool turn, return to local once P(pass) recovers.
    if held_cloud && !escape {
        return if local_p >= return_bar {
            (LocalFirstLane::Local, RoutingBasis::LocalFirst)
        } else {
            (LocalFirstLane::HoldCloud, RoutingBasis::SessionHeld)
        };
    }

    // Local is sticky and the default: only a clear failure below the spill floor ejects to
    // cloud; noisy mid-session dips above the floor keep a capable local model.
    if local_p >= spill_floor {
        let basis = if escape || held_cloud {
            RoutingBasis::LocalFirst
        } else if warm_local_kv {
            RoutingBasis::WarmKvStayLocal
        } else if held_local {
            RoutingBasis::SessionHeld
        } else {
            RoutingBasis::LocalFirst
        };
        (LocalFirstLane::Local, basis)
    } else {
        (LocalFirstLane::SpillCloud, RoutingBasis::CloudSpillover)
    }
}

/// Capability gate for a cloud candidate (tool calls, images, context limit).
fn cloud_eligible_for(input: &DecideInput<'_>, cand: &CloudCandidate) -> bool {
    (!input.has_tools || cand.capabilities.tool_call)
        && (!input.has_images || cand.capabilities.supports_image)
        && cand
            .capabilities
            .context_limit
            .is_none_or(|lim| input.prompt_tokens <= lim)
}

/// Build a cloud `RoutingDecision` for `cand`, steering only the cloud effort (cloud pays).
#[allow(clippy::too_many_arguments)]
fn cloud_decision(
    heads: &ArcHeads,
    input: &DecideInput<'_>,
    cand: &CloudCandidate,
    preds: &[StageOnePrediction],
    local_p: f64,
    pii_triggered: Vec<String>,
    basis: RoutingBasis,
    t0: std::time::Instant,
) -> RoutingDecision {
    let cloud_p = heads
        .catalog
        .stage_one_candidate_for_model(cand.slot)
        .and_then(|idx| preds.get(idx))
        .map(|p| p.p_pass)
        .filter(|p| p.is_finite())
        .unwrap_or(local_p);
    let rates = cand
        .price_override
        .or(heads.catalog.model_prices[cand.slot])
        .unwrap_or([0.0; LEGS]);
    let raw_effort = choose_effort_for_slot(
        heads,
        input.block_readouts,
        input.block_roles,
        cand.slot,
        cand.price_override,
        None,
    );
    let effort = cand.capabilities.clamp_effort(&raw_effort);
    RoutingDecision {
        target: RouteTarget::Cloud(Box::new(CloudRouteTarget {
            slot: cand.slot,
            name: cand.name.clone(),
            wire: cand.wire.clone(),
            endpoint: cand.endpoint.clone(),
            fallback_endpoint: cand.fallback_endpoint.clone(),
            prices: rates,
            capabilities: cand.capabilities.clone(),
        })),
        p_pass: cloud_p,
        local_p_pass: local_p,
        reasoning_effort: effort,
        basis,
        pii_triggered,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Spill to the most capable eligible cloud model that strictly beats local `P(pass)`; if none
/// qualifies, stay local (local-first fallback). Shared by the `SpillCloud` lane and the
/// `HoldCloud` fallback when the held cloud model is missing or no longer eligible.
fn local_first_spill(
    heads: &ArcHeads,
    input: &DecideInput<'_>,
    preds: &[StageOnePrediction],
    local_p: f64,
    pii_triggered: Vec<String>,
    t0: std::time::Instant,
) -> RoutingDecision {
    let mut best: Option<(&CloudCandidate, f64)> = None;
    for cand in input.cloud_candidates {
        if !cloud_eligible_for(input, cand) {
            continue;
        }
        let Some(idx) = heads.catalog.stage_one_candidate_for_model(cand.slot) else {
            continue;
        };
        let Some(pred) = preds.get(idx) else {
            continue;
        };
        if !pred.p_pass.is_finite() || pred.p_pass <= local_p {
            continue;
        }
        if best.is_none_or(|(_, best_p)| pred.p_pass > best_p) {
            best = Some((cand, pred.p_pass));
        }
    }
    match best {
        Some((cand, _)) => cloud_decision(
            heads,
            input,
            cand,
            preds,
            local_p,
            pii_triggered,
            RoutingBasis::CloudSpillover,
            t0,
        ),
        None => RoutingDecision {
            target: RouteTarget::Local,
            p_pass: local_p,
            local_p_pass: local_p,
            reasoning_effort: input.local_base_effort.clone(),
            basis: RoutingBasis::LocalFirst,
            pii_triggered,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        },
    }
}

/// Local-first application: local by default and sticky, cloud leaky, local effort honored
/// from the user's configuration. The head's `P(pass)` is a soft lane signal, not a cost gate.
fn local_first_decision(
    heads: &ArcHeads,
    input: &DecideInput<'_>,
    local_p: f64,
    preds: &[StageOnePrediction],
    pii_triggered: Vec<String>,
    t0: std::time::Instant,
) -> RoutingDecision {
    let RoutingPolicy::LocalFirst { min_p_pass } = input.policy else {
        unreachable!("local_first_decision requires the LocalFirst policy");
    };
    let (lane, basis) = local_first_lane(
        local_p,
        min_p_pass,
        input.event,
        input.held_target,
        input.warm_local_kv,
    );
    let local = |basis: RoutingBasis| RoutingDecision {
        target: RouteTarget::Local,
        p_pass: local_p,
        local_p_pass: local_p,
        reasoning_effort: input.local_base_effort.clone(),
        basis,
        pii_triggered: pii_triggered.clone(),
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    };
    match lane {
        LocalFirstLane::Local => local(basis),
        LocalFirstLane::HoldCloud => {
            if let Some(HeldTarget::Cloud(wire)) = input.held_target
                && let Some(cand) = input
                    .cloud_candidates
                    .iter()
                    .find(|c| &c.wire == wire && cloud_eligible_for(input, c))
            {
                return cloud_decision(
                    heads,
                    input,
                    cand,
                    preds,
                    local_p,
                    pii_triggered,
                    RoutingBasis::SessionHeld,
                    t0,
                );
            }
            // Held cloud missing or ineligible (e.g. context grew past its limit, or new
            // tools/images): re-run the spill selection rather than serve a failing local turn.
            local_first_spill(heads, input, preds, local_p, pii_triggered, t0)
        }
        LocalFirstLane::SpillCloud => {
            local_first_spill(heads, input, preds, local_p, pii_triggered, t0)
        }
    }
}

pub fn decide(heads: &ArcHeads, input: &DecideInput<'_>) -> Result<RoutingDecision, String> {
    let t0 = std::time::Instant::now();
    let decision_readout = input
        .block_readouts
        .last()
        .map(Vec::as_slice)
        .ok_or_else(|| "ARC decide requires at least one block readout".to_string())?;
    // Collect only the Stage-1 candidate indices for active local + cloud models
    // (models[] indices != stage_one.candidates[] indices in arc-runtime.json!).
    let local_cand = heads
        .catalog
        .stage_one_candidate_for_model(input.local_slot);
    let mut active_cands = Vec::with_capacity(1 + input.cloud_candidates.len());
    if let Some(c) = local_cand {
        active_cands.push(c);
    }
    for cand in input.cloud_candidates {
        if let Some(c) = heads.catalog.stage_one_candidate_for_model(cand.slot) {
            active_cands.push(c);
        }
    }
    let preds: Vec<StageOnePrediction> = heads.stage_one.predict_selected(
        decision_readout,
        heads.catalog.stage_one_regime,
        &active_cands,
    )?;
    let raw_local_p = local_cand
        .and_then(|c| preds.get(c))
        .map(|p| p.p_pass)
        .filter(|p| p.is_finite())
        .unwrap_or(0.5);
    let local_p = apply_logit_bias(raw_local_p, input.local_logit_bias);

    let pii_thresh = heads.catalog.pii_threshold_for_tokens(input.prompt_tokens);
    let pii: PiiSignalPrediction = heads.pii.predict(
        decision_readout,
        pii_thresh,
        heads.catalog.pii_type_threshold,
    )?;
    let pii_pin = !input.pin_pii_classes.is_empty()
        && pii
            .triggered_classes
            .iter()
            .any(|c| input.pin_pii_classes.contains(c));

    let value_usd = match input.policy {
        RoutingPolicy::PreferLocal { value_usd, .. } | RoutingPolicy::Utility { value_usd } => {
            value_usd
        }
        // Local-first dispatches before cloud utility scoring; no task-value term.
        RoutingPolicy::LocalFirst { .. } | RoutingPolicy::Cascade { .. } => 0.0,
    };
    let cloud_stage_two_cost_weight =
        (value_usd.is_finite() && value_usd > 0.0).then_some((1.0 / value_usd) as f32);

    // 1–2. Unconditional local guards:
    //      (a) PII / credential guard (`pii_pinned_local`),
    //      (b) local-only mode / stateful local-pinned request (`local_only_effort`).
    if pii_pin || input.cloud_candidates.is_empty() {
        let basis = if pii_pin {
            RoutingBasis::PiiPinnedLocal
        } else if input.warm_local_kv {
            RoutingBasis::WarmKvStayLocal
        } else {
            RoutingBasis::LocalOnlyEffort
        };
        let effort = if matches!(input.policy, RoutingPolicy::LocalFirst { .. }) {
            input.local_base_effort.clone()
        } else {
            choose_effort_for_slot(
                heads,
                input.block_readouts,
                input.block_roles,
                input.local_slot,
                None,
                None,
            )
        };
        return Ok(RoutingDecision {
            target: RouteTarget::Local,
            p_pass: local_p,
            local_p_pass: local_p,
            reasoning_effort: effort,
            basis,
            pii_triggered: pii.triggered_classes,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // Local-first application: a focused asymmetric local-first policy (see `local_first_lane`).
    if matches!(input.policy, RoutingPolicy::LocalFirst { .. }) {
        return Ok(local_first_decision(
            heads,
            input,
            local_p,
            &preds,
            pii.triggered_classes.clone(),
            t0,
        ));
    }

    let cloud_eligible = |cand: &CloudCandidate| -> bool {
        (!input.has_tools || cand.capabilities.tool_call)
            && (!input.has_images || cand.capabilities.supports_image)
            && cand
                .capabilities
                .context_limit
                .is_none_or(|lim| input.prompt_tokens <= lim)
    };

    // 3. Symmetric tool-loop hold (matching `rayline-arc-decide`): on `TurnEvent::ToolResult`,
    //    hold whichever model (local OR cloud) was last served for this session and run Stage 2
    //    for effort steering, preserving prompt/KV caches and avoiding mid-task split-brain flips.
    //    If the in-memory hold was evicted but local radix KV is warm, preserve local KV.
    if input.event == TurnEvent::ToolResult {
        if let Some(held) = input.held_target {
            match held {
                HeldTarget::Local => {
                    let effort = choose_effort_for_slot(
                        heads,
                        input.block_readouts,
                        input.block_roles,
                        input.local_slot,
                        None,
                        None,
                    );
                    return Ok(RoutingDecision {
                        target: RouteTarget::Local,
                        p_pass: local_p,
                        local_p_pass: local_p,
                        reasoning_effort: effort,
                        basis: if input.warm_local_kv {
                            RoutingBasis::WarmKvStayLocal
                        } else {
                            RoutingBasis::SessionHeld
                        },
                        pii_triggered: pii.triggered_classes,
                        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    });
                }
                HeldTarget::Cloud(held_wire) => {
                    if let Some(cand) = input
                        .cloud_candidates
                        .iter()
                        .find(|c| c.wire == *held_wire && cloud_eligible(c))
                    {
                        let prices = cand
                            .price_override
                            .or(heads.catalog.model_prices[cand.slot])
                            .unwrap_or([0.0; LEGS]);
                        let cloud_p = heads
                            .catalog
                            .stage_one_candidate_for_model(cand.slot)
                            .and_then(|idx| preds.get(idx))
                            .map(|p| p.p_pass)
                            .filter(|p| p.is_finite())
                            .unwrap_or(local_p);
                        let raw_effort = choose_effort_for_slot(
                            heads,
                            input.block_readouts,
                            input.block_roles,
                            cand.slot,
                            Some(prices),
                            cloud_stage_two_cost_weight,
                        );
                        let effort = cand.capabilities.clamp_effort(&raw_effort);
                        return Ok(RoutingDecision {
                            target: RouteTarget::Cloud(Box::new(CloudRouteTarget {
                                slot: cand.slot,
                                name: cand.name.clone(),
                                wire: cand.wire.clone(),
                                endpoint: cand.endpoint.clone(),
                                fallback_endpoint: cand.fallback_endpoint.clone(),
                                prices,
                                capabilities: cand.capabilities.clone(),
                            })),
                            p_pass: cloud_p,
                            local_p_pass: local_p,
                            reasoning_effort: effort,
                            basis: RoutingBasis::SessionHeld,
                            pii_triggered: pii.triggered_classes,
                            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        });
                    }
                }
            }
        } else if input.warm_local_kv {
            let effort = choose_effort_for_slot(
                heads,
                input.block_readouts,
                input.block_roles,
                input.local_slot,
                None,
                None,
            );
            return Ok(RoutingDecision {
                target: RouteTarget::Local,
                p_pass: local_p,
                local_p_pass: local_p,
                reasoning_effort: effort,
                basis: RoutingBasis::WarmKvStayLocal,
                pii_triggered: pii.triggered_classes,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }
    }

    // 4. Warm local KV continuation on a new `UserMessage` (cache-boundary hysteresis):
    //    only applies when the session is NOT currently held on cloud (preventing stale Turn-0
    //    local KV from hijacking an escalated cloud session). Under `PreferLocal`, stay local
    //    while `local_p >= (min_p_pass - 0.15).clamp(0.0, min_p_pass)`. Under `Utility`, warm KV
    //    is modeled in Step 5 as a small prefill-savings utility bonus rather than a value-blind
    //    probability floor.
    let eligible_warm_local = input.warm_local_kv
        && input.event == TurnEvent::UserMessage
        && !matches!(input.held_target, Some(HeldTarget::Cloud(_)));
    if eligible_warm_local && let RoutingPolicy::PreferLocal { min_p_pass, .. } = input.policy {
        let warm_floor = (min_p_pass - 0.15).clamp(0.0, min_p_pass);
        if local_p >= warm_floor {
            let effort = choose_effort_for_slot(
                heads,
                input.block_readouts,
                input.block_roles,
                input.local_slot,
                None,
                None,
            );
            return Ok(RoutingDecision {
                target: RouteTarget::Local,
                p_pass: local_p,
                local_p_pass: local_p,
                reasoning_effort: effort,
                basis: RoutingBasis::WarmKvStayLocal,
                pii_triggered: pii.triggered_classes,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            });
        }
    }

    // 5. Boundary Stage-1 policy decision: PreferLocal vs Utility.
    if let RoutingPolicy::PreferLocal { min_p_pass, .. } = input.policy
        && local_p >= min_p_pass
    {
        let effort = choose_effort_for_slot(
            heads,
            input.block_readouts,
            input.block_roles,
            input.local_slot,
            None,
            None,
        );
        return Ok(RoutingDecision {
            target: RouteTarget::Local,
            p_pass: local_p,
            local_p_pass: local_p,
            reasoning_effort: effort,
            basis: RoutingBasis::PreferLocal,
            pii_triggered: pii.triggered_classes,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // Score cloud candidates by `V * P(pass) - expected_cost` (local cost = $0),
    // indexing Stage-1 predictions through `stage_one_candidate_for_model`, filtering by
    // `models.dev` capabilities (`tool_call`, `supports_image`, `context_limit`), and using
    // live prices if present. Under `PreferLocal`, only consider cloud models that strictly
    // beat `local_p` so a weaker cheap model cannot block a stronger frontier model.
    const WARM_LOCAL_KV_BONUS_USD: f64 = 0.01;
    let local_utility = value_usd * local_p
        + if eligible_warm_local {
            WARM_LOCAL_KV_BONUS_USD
        } else {
            0.0
        };
    let require_better_p_pass = matches!(input.policy, RoutingPolicy::PreferLocal { .. });
    let mut best_cloud: Option<(&CloudCandidate, f64, f64)> = None;
    for cand in input.cloud_candidates {
        if !cloud_eligible(cand) {
            continue;
        }
        let Some(cand_idx) = heads.catalog.stage_one_candidate_for_model(cand.slot) else {
            continue;
        };
        let Some(pred) = preds.get(cand_idx) else {
            continue;
        };
        if !pred.p_pass.is_finite() {
            continue;
        }
        if require_better_p_pass && pred.p_pass <= local_p {
            continue;
        }
        let rates = cand
            .price_override
            .or(heads.catalog.model_prices[cand.slot])
            .unwrap_or([0.0; LEGS]);
        let cost = expected_cost_usd(&pred.usage, &rates);
        let util = value_usd * pred.p_pass - cost;
        if best_cloud.is_none_or(|(_, best_u, _)| util > best_u) {
            best_cloud = Some((cand, util, pred.p_pass));
        }
    }

    let Some((cand, _, cloud_p)) = best_cloud.filter(|&(_, best_u, _)| match input.policy {
        RoutingPolicy::Utility { .. } => best_u > local_utility,
        RoutingPolicy::PreferLocal { .. } => true,
        RoutingPolicy::LocalFirst { .. } | RoutingPolicy::Cascade { .. } => true,
    }) else {
        let effort = choose_effort_for_slot(
            heads,
            input.block_readouts,
            input.block_roles,
            input.local_slot,
            None,
            None,
        );
        let basis = match input.policy {
            RoutingPolicy::PreferLocal { .. } => RoutingBasis::PreferLocal,
            RoutingPolicy::LocalFirst { .. } => RoutingBasis::LocalFirst,
            RoutingPolicy::Cascade { .. } => RoutingBasis::CascadeLocal,
            RoutingPolicy::Utility { .. } => {
                if eligible_warm_local
                    && best_cloud.is_some_and(|(_, best_u, _)| best_u > value_usd * local_p)
                {
                    RoutingBasis::WarmKvStayLocal
                } else {
                    RoutingBasis::UtilityLocal
                }
            }
        };
        return Ok(RoutingDecision {
            target: RouteTarget::Local,
            p_pass: local_p,
            local_p_pass: local_p,
            reasoning_effort: effort,
            basis,
            pii_triggered: pii.triggered_classes,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        });
    };

    let raw_effort = choose_effort_for_slot(
        heads,
        input.block_readouts,
        input.block_roles,
        cand.slot,
        cand.price_override,
        cloud_stage_two_cost_weight,
    );
    let effort = cand.capabilities.clamp_effort(&raw_effort);
    let prices = cand
        .price_override
        .or_else(|| heads.catalog.model_prices.get(cand.slot).copied().flatten())
        .unwrap_or([0.0; LEGS]);
    Ok(RoutingDecision {
        target: RouteTarget::Cloud(Box::new(CloudRouteTarget {
            slot: cand.slot,
            name: cand.name.clone(),
            wire: cand.wire.clone(),
            endpoint: cand.endpoint.clone(),
            fallback_endpoint: cand.fallback_endpoint.clone(),
            prices,
            capabilities: cand.capabilities.clone(),
        })),
        p_pass: cloud_p,
        local_p_pass: local_p,
        reasoning_effort: effort,
        basis: RoutingBasis::CloudSpillover,
        pii_triggered: pii.triggered_classes,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_two_steering_levels_preserve_thinking_mode() {
        // In ARC-1.0 (`rayline-arc-decide` `release.rs` / `rayline-arc-routes` `shape.rs`),
        // `level: Some("none")` means unsteered baseline thinking (`thinking.mode = "on"`),
        // NOT disabled thinking.
        assert_eq!(map_arc_effort_to_warp34("default", Some("none")), "medium");
        assert_eq!(map_arc_effort_to_warp34("default", None), "medium");
        assert_eq!(map_arc_effort_to_warp34("default", Some("down")), "low");
        assert_eq!(map_arc_effort_to_warp34("default", Some("up")), "high");
        assert_eq!(map_arc_effort_to_warp34("high", Some("none")), "high");
        assert_eq!(map_arc_effort_to_warp34("high", None), "high");
        assert_eq!(map_arc_effort_to_warp34("high", Some("down")), "medium");
        assert_eq!(map_arc_effort_to_warp34("high", Some("up")), "xhigh");
        assert_eq!(map_arc_effort_to_warp34("low", Some("up")), "medium");
        assert_eq!(map_arc_effort_to_warp34("low", None), "low");
        assert_eq!(map_arc_effort_to_warp34("medium", None), "medium");
        assert_eq!(map_arc_effort_to_warp34("none", None), "none");
    }

    #[test]
    fn local_first_policy_parses_with_its_own_default_bar() {
        assert_eq!(
            RoutingPolicy::from_args("local-first", 0.40, None).unwrap(),
            RoutingPolicy::LocalFirst { min_p_pass: 0.40 }
        );
        assert_eq!(
            RoutingPolicy::from_args("local_first", 0.5, None).unwrap(),
            RoutingPolicy::LocalFirst { min_p_pass: 0.5 }
        );
        assert!((DEFAULT_LOCAL_FIRST_MIN_P_PASS - 0.40).abs() < 1e-12);
        assert!((LOCAL_FIRST_HYSTERESIS - 0.15).abs() < 1e-12);
    }

    #[test]
    fn local_first_lane_is_sticky_local_and_leaky_cloud() {
        let bar = 0.40; // return bar; clear-fail spill floor = 0.25
        let cloud = HeldTarget::Cloud("wire".to_string());
        let local = HeldTarget::Local;
        // Fresh turn defaults local unless a clear failure below the spill floor.
        assert_eq!(
            local_first_lane(0.50, bar, TurnEvent::TaskStart, None, false).0,
            LocalFirstLane::Local
        );
        assert_eq!(
            local_first_lane(0.30, bar, TurnEvent::TaskStart, None, false).0,
            LocalFirstLane::Local
        );
        assert_eq!(
            local_first_lane(0.20, bar, TurnEvent::TaskStart, None, false).0,
            LocalFirstLane::SpillCloud
        );
        // Sticky local: a mid-session dip above the floor keeps local; only a clear failure spills.
        assert_eq!(
            local_first_lane(0.30, bar, TurnEvent::ToolResult, Some(&local), false).0,
            LocalFirstLane::Local
        );
        assert_eq!(
            local_first_lane(0.20, bar, TurnEvent::ToolResult, Some(&local), false).0,
            LocalFirstLane::SpillCloud
        );
        // Leaky cloud: return to local once P(pass) recovers to the return bar; else hold cloud.
        assert_eq!(
            local_first_lane(0.45, bar, TurnEvent::ToolResult, Some(&cloud), false).0,
            LocalFirstLane::Local
        );
        assert_eq!(
            local_first_lane(0.30, bar, TurnEvent::ToolResult, Some(&cloud), false).0,
            LocalFirstLane::HoldCloud
        );
        // Hysteresis band [0.25, 0.40): local holds (warm KV), cloud holds — no ping-pong.
        assert_eq!(
            local_first_lane(0.30, bar, TurnEvent::ToolResult, Some(&local), true).1,
            RoutingBasis::WarmKvStayLocal
        );
        assert_eq!(
            local_first_lane(0.30, bar, TurnEvent::ToolResult, Some(&cloud), false).1,
            RoutingBasis::SessionHeld
        );
        // A new user message escapes a cloud hold and re-decides from the local-first default.
        assert_eq!(
            local_first_lane(0.30, bar, TurnEvent::UserMessage, Some(&cloud), false).0,
            LocalFirstLane::Local
        );
        assert_eq!(
            local_first_lane(0.50, bar, TurnEvent::ToolResult, Some(&cloud), false).1,
            RoutingBasis::LocalFirst
        );
    }

    fn synthetic_catalog() -> super::super::heads::ArcRuntimeCatalog {
        use super::super::heads::{ArcModelEntry, ArcRuntimeCatalog};
        let models: Vec<ArcModelEntry> = (0..56)
            .map(|i| ArcModelEntry {
                name: format!("slot-{i}"),
                wire: None,
            })
            .collect();
        ArcRuntimeCatalog {
            models,
            actions: Vec::new(),
            fallback_action: 0,
            model_to_candidate: (0..56).map(Some).collect(),
            candidate_latency_factor: vec![None; 56],
            stage_one_regime: 0,
            stage_one_cost_weight: 0.3,
            stage_one_latency_weight: 0.0,
            stage_two_cost_weight: 0.3,
            stage_two_support_columns: Vec::new(),
            model_prices: vec![None; 56],
            pii_classes: Vec::new(),
            pii_presence_threshold: 0.5,
            pii_type_threshold: 0.5,
            pii_length_buckets: Vec::new(),
        }
    }

    #[test]
    fn local_profile_calibration_and_logit_bias_are_monotone() {
        let catalog = synthetic_catalog();
        assert_eq!(
            infer_local_profile("nchapman/Qwen3.8-Flash-Next-W4A16-HGPTQ", &catalog),
            LocalProfile {
                slot: LOCAL_FLASH_NEXT_SLOT,
                logit_bias: 0.0,
            }
        );
        assert_eq!(
            infer_local_profile("nchapman/Ornith-1.5-35B-A3B-W4A16-HGPTQ", &catalog),
            LocalProfile {
                slot: DEFAULT_LOCAL_SLOT,
                logit_bias: -0.15,
            }
        );
        assert_eq!(
            infer_local_profile("nchapman/Ornith-1.5-9B-W4A16-HGPTQ", &catalog),
            LocalProfile {
                slot: LOCAL_9B_SLOT,
                logit_bias: 0.35,
            }
        );
        assert_eq!(
            infer_local_profile("nchapman/Qwen3.6-35B-A3B-W4A16-HGPTQ", &catalog),
            LocalProfile {
                slot: LOCAL_9B_SLOT,
                logit_bias: 0.45,
            }
        );
        assert_eq!(
            infer_local_profile("nchapman/Apex-35B-V1.0-W4A16-HGPTQ", &catalog),
            LocalProfile {
                slot: DEFAULT_LOCAL_SLOT,
                logit_bias: -0.30,
            }
        );
        assert_eq!(
            infer_local_profile("nchapman/Ternary-Bonsai-2.5-27B-warp34", &catalog),
            LocalProfile {
                slot: DEFAULT_LOCAL_SLOT,
                logit_bias: -0.05,
            }
        );
        assert_eq!(
            infer_local_profile("nchapman/Qwen3.5-9B-W4A16-HGPTQ", &catalog),
            LocalProfile {
                slot: LOCAL_9B_SLOT,
                logit_bias: 0.0,
            }
        );
        assert_eq!(
            infer_local_profile("nchapman/Qwen3.5-4B-W4A16-HGPTQ", &catalog),
            LocalProfile {
                slot: LOCAL_9B_SLOT,
                logit_bias: 0.0,
            }
        );
        assert_eq!(
            infer_local_profile("nchapman/Qwen3.8-27B-W4A16-HGPTQ", &catalog),
            LocalProfile {
                slot: DEFAULT_LOCAL_SLOT,
                logit_bias: 0.0,
            }
        );
        assert_eq!(
            infer_local_profile("custom-local-model", &catalog),
            LocalProfile {
                slot: DEFAULT_LOCAL_SLOT,
                logit_bias: 0.0,
            }
        );

        // Logit-space bias is identity at 0 and strictly monotone.
        assert!((apply_logit_bias(0.75, 0.0) - 0.75).abs() < 1e-12);
        // Parent directory names must not skew basename matching; 7B/14B map to 9B anchor.
        assert_eq!(
            infer_local_profile("/models/9b-experiments/Qwen3.8-27B-W4A16", &catalog),
            LocalProfile {
                slot: DEFAULT_LOCAL_SLOT,
                logit_bias: 0.0,
            }
        );
        assert_eq!(
            infer_local_profile("nchapman/SenseNova-Loop-9B-W4A16-HGPTQ", &catalog),
            LocalProfile {
                slot: LOCAL_9B_SLOT,
                logit_bias: 0.50,
            }
        );
        assert_eq!(
            infer_local_profile("Qwen/Qwen2.5-14B-Instruct", &catalog),
            LocalProfile {
                slot: LOCAL_9B_SLOT,
                logit_bias: 0.0,
            }
        );

        let p_up = apply_logit_bias(0.75, 0.20);
        let p_down = apply_logit_bias(0.75, -0.50);
        assert!(p_up > 0.75 && p_up < 1.0);
        assert!(p_down < 0.75 && p_down > 0.0);
        assert!((p_up - 0.7856).abs() < 0.002);
    }

    #[test]
    fn remote_archetype_slot_mapping_covers_standard_and_frontier() {
        let catalog = synthetic_catalog();
        // Explicit tier prefixes: vendor-neutral (`standard`/`frontier`) + Claude (`sonnet`/`opus`).
        for tok in ["standard", "sonnet"] {
            assert_eq!(
                infer_remote_slot(Some(tok), "x/y", "y", None, &catalog).unwrap(),
                REMOTE_SONNET_SLOT
            );
        }
        for tok in ["frontier", "opus"] {
            assert_eq!(
                infer_remote_slot(Some(tok), "x/y", "y", None, &catalog).unwrap(),
                REMOTE_OPUS_SLOT
            );
        }
        for removed in ["fast", "medium", "mid", "strong", "bogus"] {
            assert!(infer_remote_slot(Some(removed), "x/y", "y", None, &catalog).is_err());
        }

        // Name cues for swappable Sonnet/Opus models (including dash/dot variants).
        assert_eq!(
            infer_remote_slot(
                None,
                "opencode/claude-sonnet-5-5",
                "claude-sonnet-5-5",
                Some([2.0, 0.2, 2.5, 10.0]),
                &catalog
            )
            .unwrap(),
            REMOTE_SONNET_SLOT
        );
        assert_eq!(
            infer_remote_slot(
                None,
                "opencode/claude-opus-5-5",
                "claude-opus-5-5",
                Some([4.0, 0.4, 5.0, 20.0]),
                &catalog
            )
            .unwrap(),
            REMOTE_OPUS_SLOT
        );
        // Price-based tiering for non-Claude swappable cloud models.
        assert_eq!(
            infer_remote_slot(
                None,
                "openai/gpt-5.4",
                "gpt-5.4",
                Some([2.5, 0.25, 0.0, 15.0]),
                &catalog
            )
            .unwrap(),
            REMOTE_SONNET_SLOT
        );
        assert_eq!(
            infer_remote_slot(
                None,
                "openai/gpt-5.4-pro",
                "gpt-5.4-pro",
                Some([30.0, 3.0, 0.0, 180.0]),
                &catalog
            )
            .unwrap(),
            REMOTE_OPUS_SLOT
        );
        assert_eq!(
            infer_remote_slot(None, "custom/unknown", "unknown", None, &catalog).unwrap(),
            REMOTE_SONNET_SLOT
        );
        assert_eq!(remote_tier_label(REMOTE_SONNET_SLOT), "standard");
        assert_eq!(remote_tier_label(REMOTE_OPUS_SLOT), "frontier");
        assert!((DEFAULT_PREFER_LOCAL_MIN_P_PASS - 0.65).abs() < 1e-12);
    }

    #[test]
    fn local_only_cloud_filter_detects_empty_and_none_aliases() {
        assert!(is_local_only_cloud_filter(&[]));
        assert!(is_local_only_cloud_filter(&["  ".to_string()]));
        assert!(is_local_only_cloud_filter(&["none".to_string()]));
        assert!(is_local_only_cloud_filter(&["LOCAL".to_string()]));
        assert!(!is_local_only_cloud_filter(&["auto".to_string()]));
        assert!(!is_local_only_cloud_filter(&[
            "deepseek/deepseek-v4-pro".to_string()
        ]));
    }

    #[test]
    fn cloud_candidates_reject_anthropic_native_endpoints() {
        use super::super::{input::ApiProtocol, proxy::UpstreamProxy};

        let json = r#"{
            "anthropic": {
                "id": "anthropic",
                "api": "https://api.anthropic.com",
                "npm": "@ai-sdk/anthropic",
                "env": ["ANTHROPIC_API_KEY"],
                "models": {
                    "claude-sonnet-4-6": {
                        "id": "claude-sonnet-4-6",
                        "tool_call": true,
                        "cost": {"input": 3.0, "output": 15.0},
                        "limit": {"context": 200000}
                    }
                }
            }
        }"#;
        let registry = ModelsDevRegistry::from_json_bytes(json.as_bytes()).expect("registry");
        let catalog = synthetic_catalog();
        let err = resolve_cloud_candidates_from_registry(
            &registry,
            &catalog,
            &["anthropic/claude-sonnet-4-6".to_string()],
            |_| Some("sk-test".to_string()),
        )
        .expect_err("anthropic-native endpoint must be rejected at startup");
        assert!(err.contains("OpenAI Chat Completions"), "err={err}");
        assert!(err.contains("anthropic/claude-sonnet-4-6"), "err={err}");

        // A native primary WITH a Chat bridge fallback stays accepted: Chat egress uses
        // the bridge (opencode-go/qwen3.8-max shape from the registry override tests).
        let bridged = r#"{
            "opencode-go": {
                "id": "opencode-go",
                "api": "https://opencode.ai/inference/go/openai/v1",
                "npm": "@ai-sdk/openai-compatible",
                "env": ["OPENCODE_API_KEY"],
                "models": {
                    "qwen3.8-max": {
                        "id": "qwen3.8-max",
                        "tool_call": true,
                        "provider": {"npm": "@ai-sdk/anthropic", "api": "https://opencode.ai/inference/go/anthropic/v1"}
                    }
                }
            }
        }"#;
        let registry = ModelsDevRegistry::from_json_bytes(bridged.as_bytes()).expect("registry");
        let candidates = resolve_cloud_candidates_from_registry(
            &registry,
            &catalog,
            &["opencode-go/qwen3.8-max".to_string()],
            |_| Some("oc-key".to_string()),
        )
        .expect("native primary with Chat bridge fallback must stay routable");
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].endpoint.dialect, WireDialect::AnthropicNative);
        let bridge = candidates[0]
            .fallback_endpoint
            .as_ref()
            .expect("Chat bridge fallback");
        assert_eq!(bridge.dialect, WireDialect::OpenAiChatCompat);
        assert_eq!(
            UpstreamProxy::endpoint_for_protocol(
                &candidates[0].endpoint,
                Some(bridge),
                ApiProtocol::OpenAiChat
            )
            .base_url,
            bridge.base_url
        );

        // `auto` with only an ANTHROPIC key expands to native-only defaults that cannot
        // spill: skip them (local-only router) instead of refusing to start.
        let auto = resolve_cloud_candidates_from_registry(
            &ModelsDevRegistry::builtin_fallback(),
            &catalog,
            &["auto".to_string()],
            |k| (k == "ANTHROPIC_API_KEY").then(|| "sk-test".to_string()),
        )
        .expect("auto must not fatal on non-spillable env defaults");
        assert!(auto.is_empty());
    }
}
