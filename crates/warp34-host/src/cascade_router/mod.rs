//! Native cascade local/cloud router for `warp34 serve`.
//!
//! Two validated signals replace the retired `P(pass)`/question-head router:
//! - **Intake**: the loaded workhorse self-assesses the task's routing lane
//!   (`LOCAL`/`CLOUD`) via its own in-process decision readout — no extra model,
//!   no HTTP. User escalation rules (natural-language one-liners) override the default.
//! - **Observation**: a GPU-free lexical struggle scorer ([`lexical`]) over exposed reasoning
//!   escalates a held-local session to cloud when it goes off-track.
//!
//! Retained plumbing: zero-config OpenRouter / Anthropic / OpenAI / custom HTTP spillover proxy,
//! `models.dev` cloud-candidate resolution, sticky session holds (no mid-turn downgrade),
//! per-model metrics, and `x-warp34-route*` transparency headers.

pub mod cascade;
pub mod input;
pub mod lexical;
pub mod policy;
pub mod proxy;
pub mod registry;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use axum::http::{HeaderMap, HeaderName, HeaderValue};
use cascade::{
    CascadeInput, IntakeAssessor, Lane, build_intake_request, decide_cascade, extract_reasoning,
    is_affirmation, is_trivial_acknowledgment, parse_intake_assessment,
};
use input::{
    ApiProtocol, SerializedCascadeInput, TurnEvent, derive_prefix_session_key_from_serialized,
};
use lexical::StruggleModel;
use policy::{
    CloudCandidate, HeldTarget, RouteTarget, RoutingBasis, RoutingDecision, is_local_only,
    resolve_cloud_candidate,
};
use proxy::UpstreamProxy;
use registry::ModelsDevRegistry;
use serde::Serialize;
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

/// Default lexical struggle operating point (flag the top ~20% struggle at ~0.74 precision).
pub const DEFAULT_STRUGGLE_OPERATING_POINT: &str = "p80";

#[derive(Debug, Clone)]
pub struct CascadeRouterConfig {
    /// The single cloud escalation target (`provider/model`, `https://host/v1#model`, or `auto`).
    /// `None` (or `none`/`local`) means local-only — no cloud spillover.
    pub cloud_model: Option<String>,
    /// User-configured base reasoning effort honored for local turns.
    pub local_base_effort: String,
    pub offline: bool,
    /// Optional override for the lexical struggle model artifact; defaults to the embedded
    /// `struggle_model.json` exported from quant-lab.
    pub struggle_model_path: Option<PathBuf>,
    /// Exported struggle operating point selecting the escalation threshold (e.g. `p80`).
    pub struggle_operating_point: String,
    /// User-defined natural-language escalation rules appended to the intake readout (e.g.
    /// "send all cuda coding to cloud"). Each is an override directive the assessor applies.
    pub escalate_rules: Vec<String>,
}

#[derive(Debug, Default, Clone)]
struct ModelRouteStats {
    is_local: bool,
    requests: u64,
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    spend_usd: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RouterModelStatsSnapshot {
    pub model: String,
    pub is_local: bool,
    pub requests: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub spend_usd: f64,
}

#[derive(Debug, Default)]
pub struct RouterMetrics {
    pub total_requests: AtomicU64,
    pub local_requests: AtomicU64,
    pub cloud_requests: AtomicU64,
    pub intake_cloud_requests: AtomicU64,
    pub observation_spill_requests: AtomicU64,
    pub effort_none: AtomicU64,
    pub effort_low: AtomicU64,
    pub effort_medium: AtomicU64,
    pub effort_high: AtomicU64,
    pub router_fallbacks: AtomicU64,
    pub cloud_upstream_errors: AtomicU64,
    pub total_router_latency_us: AtomicU64,
    per_model: Mutex<HashMap<String, ModelRouteStats>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RouterMetricsSnapshot {
    pub total_requests: u64,
    pub local_requests: u64,
    pub cloud_requests: u64,
    pub intake_cloud_requests: u64,
    pub observation_spill_requests: u64,
    pub effort_none: u64,
    pub effort_low: u64,
    pub effort_medium: u64,
    pub effort_high: u64,
    pub router_fallbacks: u64,
    pub cloud_upstream_errors: u64,
    pub mean_router_latency_ms: f64,
    pub total_spend_usd: f64,
    pub models: Vec<RouterModelStatsSnapshot>,
}

impl RouterMetrics {
    pub fn record(&self, d: &RoutingDecision) {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        let (model_key, is_local) = match &d.target {
            RouteTarget::Local => {
                self.local_requests.fetch_add(1, Ordering::Relaxed);
                ("local".to_string(), true)
            }
            RouteTarget::Cloud(cloud) => {
                self.cloud_requests.fetch_add(1, Ordering::Relaxed);
                (cloud.name.clone(), false)
            }
        };
        if let Ok(mut map) = self.per_model.lock() {
            let entry = map.entry(model_key).or_insert_with(|| ModelRouteStats {
                is_local,
                ..Default::default()
            });
            entry.requests = entry.requests.saturating_add(1);
        }
        match d.basis {
            RoutingBasis::CascadeIntakeCloud => {
                self.intake_cloud_requests.fetch_add(1, Ordering::Relaxed);
            }
            RoutingBasis::CascadeObservationSpill => {
                self.observation_spill_requests
                    .fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
        match d.reasoning_effort.as_str() {
            "none" => {
                self.effort_none.fetch_add(1, Ordering::Relaxed);
            }
            "minimal" | "low" => {
                self.effort_low.fetch_add(1, Ordering::Relaxed);
            }
            "high" | "xhigh" | "max" => {
                self.effort_high.fetch_add(1, Ordering::Relaxed);
            }
            _ => {
                self.effort_medium.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.total_router_latency_us
            .fetch_add((d.latency_ms * 1000.0) as u64, Ordering::Relaxed);
    }

    /// Records actual token usage & USD spend reported by an upstream cloud response.
    /// `prices` is `[input, cache_read, cache_write, output]` in USD per million tokens.
    pub fn record_cloud_usage(
        &self,
        model_name: &str,
        prices: [f64; 4],
        prompt_tokens: u64,
        cached_tokens: u64,
        cache_write_tokens: u64,
        completion_tokens: u64,
    ) {
        let non_cached_in = prompt_tokens.saturating_sub(cached_tokens + cache_write_tokens);
        let spend = (non_cached_in as f64 * prices[0]
            + cached_tokens as f64 * prices[1]
            + cache_write_tokens as f64 * prices[2]
            + completion_tokens as f64 * prices[3])
            * 1e-6;
        if let Ok(mut map) = self.per_model.lock() {
            let entry = map
                .entry(model_name.to_string())
                .or_insert_with(|| ModelRouteStats {
                    is_local: false,
                    ..Default::default()
                });
            entry.prompt_tokens = entry.prompt_tokens.saturating_add(prompt_tokens);
            entry.completion_tokens = entry.completion_tokens.saturating_add(completion_tokens);
            entry.cached_tokens = entry.cached_tokens.saturating_add(cached_tokens);
            if spend.is_finite() && spend > 0.0 {
                entry.spend_usd += spend;
            }
        }
    }

    pub fn record_fallback(&self) {
        self.router_fallbacks.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_cloud_error(&self) {
        self.cloud_upstream_errors.fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> RouterMetricsSnapshot {
        let total = self.total_requests.load(Ordering::Relaxed);
        let total_us = self.total_router_latency_us.load(Ordering::Relaxed);
        let mut models: Vec<RouterModelStatsSnapshot> = self
            .per_model
            .lock()
            .map(|map| {
                map.iter()
                    .map(|(model, st)| RouterModelStatsSnapshot {
                        model: model.clone(),
                        is_local: st.is_local,
                        requests: st.requests,
                        prompt_tokens: st.prompt_tokens,
                        completion_tokens: st.completion_tokens,
                        cached_tokens: st.cached_tokens,
                        spend_usd: st.spend_usd,
                    })
                    .collect()
            })
            .unwrap_or_default();
        models.sort_by(|a, b| {
            b.requests
                .cmp(&a.requests)
                .then_with(|| a.model.cmp(&b.model))
        });
        let total_spend_usd = models.iter().map(|m| m.spend_usd).sum();
        RouterMetricsSnapshot {
            total_requests: total,
            local_requests: self.local_requests.load(Ordering::Relaxed),
            cloud_requests: self.cloud_requests.load(Ordering::Relaxed),
            intake_cloud_requests: self.intake_cloud_requests.load(Ordering::Relaxed),
            observation_spill_requests: self.observation_spill_requests.load(Ordering::Relaxed),
            effort_none: self.effort_none.load(Ordering::Relaxed),
            effort_low: self.effort_low.load(Ordering::Relaxed),
            effort_medium: self.effort_medium.load(Ordering::Relaxed),
            effort_high: self.effort_high.load(Ordering::Relaxed),
            router_fallbacks: self.router_fallbacks.load(Ordering::Relaxed),
            cloud_upstream_errors: self.cloud_upstream_errors.load(Ordering::Relaxed),
            mean_router_latency_ms: if total > 0 {
                (total_us as f64 / total as f64) / 1000.0
            } else {
                0.0
            },
            total_spend_usd,
            models,
        }
    }
}

const MAX_SESSION_HOLDS: usize = 4096;

#[derive(Debug, Default)]
struct SessionHoldMap {
    map: HashMap<String, HeldTarget>,
    order: VecDeque<String>,
}

impl SessionHoldMap {
    fn get(&self, key: &str) -> Option<&HeldTarget> {
        self.map.get(key)
    }

    fn insert(&mut self, key: String, target: HeldTarget) {
        if self.map.insert(key.clone(), target).is_some() {
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
            self.order.push_back(key);
        } else {
            self.order.push_back(key);
            while self.order.len() > MAX_SESSION_HOLDS {
                if let Some(evicted) = self.order.pop_front() {
                    self.map.remove(&evicted);
                }
            }
        }
    }
}

pub struct CascadeRouter {
    cloud_candidates: Vec<CloudCandidate>,
    cloud_candidates_by_proto: [Arc<[CloudCandidate]>; 3],
    empty_candidates: Arc<[CloudCandidate]>,
    local_base_effort: String,
    session_holds: Mutex<SessionHoldMap>,
    proxy: Option<UpstreamProxy>,
    metrics: Arc<RouterMetrics>,
    struggle_model: StruggleModel,
    struggle_threshold: f64,
    escalate_rules: Vec<String>,
    /// Server-supplied in-process decision-readout closure (attached after the server state
    /// exists). `RwLock` because `route_*` takes `&self`.
    intake_assessor: RwLock<Option<IntakeAssessor>>,
}

fn proto_index(protocol: ApiProtocol) -> usize {
    match protocol {
        ApiProtocol::OpenAiChat => 0,
        ApiProtocol::OpenAiResponses => 1,
        ApiProtocol::AnthropicMessages => 2,
    }
}

/// Ingress protocols with their operator-facing names, for startup routability checks.
const INGRESS_PROTOCOLS: [(ApiProtocol, &str); 3] = [
    (ApiProtocol::OpenAiChat, "Chat"),
    (ApiProtocol::OpenAiResponses, "Responses"),
    (ApiProtocol::AnthropicMessages, "Anthropic"),
];

/// Splits the ingress protocols into those that can spill to `c` and those that would stay
/// local (the endpoint speaks neither natively nor through its compat bridge).
fn routable_protocols(c: &CloudCandidate) -> (Vec<&'static str>, Vec<&'static str>) {
    let mut speaks = Vec::new();
    let mut stays_local = Vec::new();
    for (proto, name) in INGRESS_PROTOCOLS {
        if UpstreamProxy::is_routable(&c.endpoint, c.fallback_endpoint.as_ref(), proto) {
            speaks.push(name);
        } else {
            stays_local.push(name);
        }
    }
    (speaks, stays_local)
}

impl CascadeRouter {
    pub fn load(cfg: CascadeRouterConfig) -> Result<Self, String> {
        // Fail fast on an invalid local effort: it is forwarded verbatim into every local turn.
        let local_base_effort = if cfg.local_base_effort.trim().eq_ignore_ascii_case("off") {
            "none".to_string()
        } else {
            cfg.local_base_effort.clone()
        };
        crate::server::validate_reasoning_effort(&local_base_effort)
            .map_err(|e| format!("invalid router local_base_effort: {e}"))?;
        let env_lookup = |var: &str| std::env::var(var).ok();
        let cloud_candidate = match cfg.cloud_model.as_deref() {
            Some(spec) if !is_local_only(spec) => {
                let registry = ModelsDevRegistry::load_cached_or_fetch_with_options(cfg.offline);
                if spec.trim().eq_ignore_ascii_case("auto") {
                    // Auto: among the priority-ordered default specs that resolve, pick the one
                    // with the widest ingress coverage (tie-break: frontier-first order), so a
                    // narrow Anthropic-only endpoint never silently disarms Chat spillover when a
                    // Chat-capable candidate is available. A later spec's failure must not abort
                    // startup when an earlier candidate is usable.
                    let mut picked: Option<(usize, CloudCandidate)> = None;
                    for raw in registry.default_model_candidates_for_env(env_lookup) {
                        match resolve_cloud_candidate(&registry, &raw, env_lookup) {
                            Ok(Some(c)) => {
                                let coverage = routable_protocols(&c).0.len();
                                if coverage == 0 {
                                    eprintln!(
                                        "[warp34-cascade] skipping auto-selected `{raw}`: endpoint ({}) speaks no supported ingress API",
                                        c.endpoint.base_url
                                    );
                                    continue;
                                }
                                if picked.as_ref().is_none_or(|(cov, _)| coverage > *cov) {
                                    picked = Some((coverage, c));
                                }
                                if coverage == INGRESS_PROTOCOLS.len() {
                                    break; // full coverage — nothing better exists
                                }
                            }
                            Ok(None) => {}
                            Err(e) => {
                                eprintln!("[warp34-cascade] skipping auto-selected `{raw}`: {e}");
                            }
                        }
                    }
                    let picked = picked.map(|(_, c)| c);
                    if picked.is_none() {
                        return Err(
                            "--router-cloud auto found no usable cloud model: set a provider API key \
                             (OPENROUTER_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY, OPENAI_API_KEY, \
                             DEEPSEEK_API_KEY) or pass an explicit provider/model"
                                .to_string(),
                        );
                    }
                    picked
                } else {
                    resolve_cloud_candidate(&registry, spec, env_lookup)?
                }
            }
            _ => None,
        };
        // Spillover is protocol-matched: fail fast only when the cloud endpoint can serve NO
        // ingress protocol; partial coverage is a loud warning, not an error.
        if let Some(c) = &cloud_candidate {
            let (speaks, stays_local) = routable_protocols(c);
            if speaks.is_empty() {
                return Err(format!(
                    "cloud model `{}` resolves to an endpoint ({}) that speaks none of the supported ingress APIs (OpenAI Chat, OpenAI Responses, Anthropic Messages); configure an endpoint warp34 can forward to",
                    c.name, c.endpoint.base_url
                ));
            }
            if !stays_local.is_empty() {
                eprintln!(
                    "[warp34-cascade] WARNING: cloud model `{}` speaks {} only; {} ingress will stay local (escalation disabled for those APIs)",
                    c.wire,
                    speaks.join("/"),
                    stays_local.join("/")
                );
            }
        }
        let cloud_candidates: Vec<CloudCandidate> = cloud_candidate.into_iter().collect();
        let proxy = if cloud_candidates.is_empty() {
            None
        } else {
            Some(UpstreamProxy::new()?)
        };
        let empty_candidates: Arc<[CloudCandidate]> = Arc::from(Vec::new());
        // Protocol-matched spillover: each ingress protocol decides only against cloud candidates
        // whose endpoint natively speaks that API, so a cross-protocol pairing never selects a
        // cloud target (the HTTP layer fail-fasts any remaining mismatch with an ingress-shaped
        // error instead of translating across APIs or silently queueing the request locally).
        let cloud_candidates_by_proto = if proxy.is_some() {
            let per_protocol = |protocol: ApiProtocol| {
                let filtered: Vec<CloudCandidate> = cloud_candidates
                    .iter()
                    .filter(|c| {
                        UpstreamProxy::is_routable(
                            &c.endpoint,
                            c.fallback_endpoint.as_ref(),
                            protocol,
                        )
                    })
                    .cloned()
                    .collect();
                Arc::from(filtered) as Arc<[CloudCandidate]>
            };
            [
                per_protocol(ApiProtocol::OpenAiChat),
                per_protocol(ApiProtocol::OpenAiResponses),
                per_protocol(ApiProtocol::AnthropicMessages),
            ]
        } else {
            [
                Arc::clone(&empty_candidates),
                Arc::clone(&empty_candidates),
                Arc::clone(&empty_candidates),
            ]
        };
        let struggle_model = match &cfg.struggle_model_path {
            Some(p) => StruggleModel::load(p)?,
            None => StruggleModel::from_json(include_str!("struggle_model.json"))?,
        };
        // Fail fast on an unknown operating point so a typo doesn't silently fall back to a
        // miscalibrated threshold. Custom models without exported thresholds keep the 0.53 default.
        let struggle_threshold = match struggle_model
            .thresholds
            .get(cfg.struggle_operating_point.as_str())
        {
            Some(o) => o.threshold,
            None if struggle_model.thresholds.is_empty() => 0.53,
            None => {
                let mut points: Vec<&str> = struggle_model
                    .thresholds
                    .keys()
                    .map(String::as_str)
                    .collect();
                points.sort_unstable();
                return Err(format!(
                    "invalid --router-struggle `{}`: expected one of {}",
                    cfg.struggle_operating_point,
                    points.join(", ")
                ));
            }
        };
        Ok(Self {
            cloud_candidates,
            cloud_candidates_by_proto,
            empty_candidates,
            local_base_effort,
            session_holds: Mutex::new(SessionHoldMap::default()),
            proxy,
            metrics: Arc::new(RouterMetrics::default()),
            struggle_model,
            struggle_threshold,
            escalate_rules: cfg.escalate_rules.clone(),
            intake_assessor: RwLock::new(None),
        })
    }

    /// Attach the in-process intake assessor (the loaded model's decision readout). The server
    /// calls this once its state exists; intake then runs internally with no HTTP or extra model.
    pub fn set_intake_assessor(&self, assessor: IntakeAssessor) {
        if let Ok(mut guard) = self.intake_assessor.write() {
            *guard = Some(assessor);
        }
    }

    pub fn metrics_handle(&self) -> Arc<RouterMetrics> {
        Arc::clone(&self.metrics)
    }

    pub fn cloud_model_names(&self) -> Vec<String> {
        self.cloud_candidates
            .iter()
            .map(|c| c.wire.clone())
            .collect()
    }

    /// Whether the cloud spillover candidate accepts image input. The router
    /// model card only advertises vision when the local model *and* the cloud
    /// target support it — otherwise a spilled image request would be silently
    /// rewritten to a text placeholder by the proxy. Vacuously true with no
    /// cloud candidate (local-only cascade).
    pub fn cloud_all_support_image(&self) -> bool {
        self.cloud_candidates
            .iter()
            .all(|c| c.capabilities.supports_image)
    }

    pub fn cloud_summary(&self) -> String {
        if self.cloud_candidates.is_empty() {
            return "none (local adaptive effort)".to_string();
        }
        let items: Vec<String> = self
            .cloud_candidates
            .iter()
            .map(|c| {
                let prov = c.endpoint.provider_id.as_str();
                let tier = c.tier_label;
                let price = c
                    .price_override
                    .map(|p| format!(" ${:.2}/${:.2}", p[0], p[3]))
                    .unwrap_or_default();
                format!("{prov}:{} [{tier}{price}]", c.wire)
            })
            .collect();
        format!("[{}]", items.join(", "))
    }

    pub fn metrics(&self) -> &RouterMetrics {
        &self.metrics
    }

    pub fn proxy(&self) -> Option<&UpstreamProxy> {
        self.proxy.as_ref()
    }

    /// Cascade routing: intake capability lane (in-process workhorse self-assessment on the
    /// task-start turn) + lexical struggle observation over exposed reasoning.
    pub async fn route_serialized(
        &self,
        protocol: ApiProtocol,
        canonical: SerializedCascadeInput,
        allow_cloud: bool,
        session_key: Option<&str>,
        t0: std::time::Instant,
    ) -> Result<RoutingDecision, String> {
        let resolved_session_key = session_key
            .map(ToString::to_string)
            .or_else(|| derive_prefix_session_key_from_serialized(&canonical).map(|(k, _)| k));
        let held_target = resolved_session_key.as_deref().and_then(|key| {
            self.session_holds
                .lock()
                .ok()
                .and_then(|map| map.get(key).cloned())
        });
        let cloud_candidates = if allow_cloud {
            Arc::clone(&self.cloud_candidates_by_proto[proto_index(protocol)])
        } else {
            Arc::clone(&self.empty_candidates)
        };
        // Observation signal (CPU, no GPU): lexical struggle over exposed assistant reasoning.
        let reasoning = extract_reasoning(&canonical.blocks);
        let struggle_score = self.struggle_model.score(&reasoning);
        // Intake assesses the NEW user request (latest user block), with the prior assistant
        // response as context so referential follow-ups ("refactor that") resolve correctly.
        let task_text = canonical
            .blocks
            .iter()
            .rfind(|b| b.role == "user")
            .map(|b| b.content.clone())
            .unwrap_or_default();
        let prior_assistant = canonical
            .blocks
            .iter()
            .rfind(|b| b.role == "assistant")
            .map(|b| b.content.clone());
        let event = canonical.event;
        // Intake fires on each task boundary (opening request or a new human turn), not on agent
        // tool-loop continuations. Fail open to observation/local if the assessor is unset or errors
        // so serving never breaks.
        // Trivial chat turns (pure acknowledgments) stay local without the intake readout: the
        // readout anchors on a complex prior answer and over-routes a simple "thanks" to cloud
        // (live-calibrated). Never fast-path a tool/attachment-bearing turn (the caption alone must
        // not route an agent/vision request). On a cloud-held session, a pleasantry ("thanks")
        // still returns to local (task done), but an answer-shaped ack ("yes"/"ok") may confirm an
        // in-flight cloud task and is left to the assessor so the hold is not blindly downgraded.
        // This also skips the ~300 ms readout on the common trivial chat turn.
        let cloud_held = matches!(held_target, Some(HeldTarget::Cloud(_)));
        let trivial_local = matches!(event, TurnEvent::TaskStart | TurnEvent::UserMessage)
            && !canonical.has_tools
            && !canonical.has_images
            && is_trivial_acknowledgment(&task_text)
            && (!cloud_held || !is_affirmation(&task_text));
        let (intake_tier, intake_confidence) = if trivial_local {
            (Some(Lane::Local), None)
        } else if matches!(event, TurnEvent::TaskStart | TurnEvent::UserMessage) {
            let assessor = self.intake_assessor.read().ok().and_then(|g| g.clone());
            match assessor {
                Some(assessor) => {
                    match assessor(build_intake_request(
                        &task_text,
                        prior_assistant.as_deref(),
                        &self.escalate_rules,
                    ))
                    .await
                    {
                        Ok(resp) => match parse_intake_assessment(&resp) {
                            Some((tier, confidence)) => (Some(tier), Some(confidence)),
                            None => (None, None),
                        },
                        Err(e) => {
                            eprintln!("[warp34-cascade] intake assessor fallback to local: {e}");
                            (None, None)
                        }
                    }
                }
                None => (None, None),
            }
        } else {
            (None, None)
        };
        let mut decision = decide_cascade(&CascadeInput {
            intake_tier,
            struggle_score,
            struggle_threshold: self.struggle_threshold,
            event,
            held_target: held_target.as_ref(),
            cloud_candidates: &cloud_candidates,
            local_base_effort: self.local_base_effort.clone(),
        });
        if trivial_local {
            decision.basis = RoutingBasis::CascadeTrivialLocal;
        }
        decision.intake_tier = intake_tier.map(Lane::label);
        decision.intake_confidence = intake_confidence;
        decision.latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.metrics.record(&decision);
        Ok(decision)
    }

    /// Commits the served routing target for `session_key` into the bounded LRU session-hold
    /// cache so subsequent `TurnEvent::ToolResult` turns stay on the same model. Must only be
    /// called after the chosen target has succeeded (HTTP 2xx for cloud, or local dispatch), so
    /// failed cloud calls never poison a session's hold.
    pub fn commit_session_hold(&self, session_key: &str, decision: &RoutingDecision) {
        if session_key.is_empty() {
            return;
        }
        if let Ok(mut holds) = self.session_holds.lock() {
            let target = match &decision.target {
                RouteTarget::Local => HeldTarget::Local,
                RouteTarget::Cloud(c) => HeldTarget::Cloud(c.wire.clone()),
            };
            holds.insert(session_key.to_string(), target);
        }
    }
}

/// Attach standardized `x-warp34-route*` transparency headers to any HTTP response.
pub fn apply_routing_headers(headers: &mut HeaderMap, decision: &RoutingDecision) {
    let target_str = match &decision.target {
        RouteTarget::Local => "local".to_string(),
        RouteTarget::Cloud(cloud) => format!("cloud:{}", cloud.wire),
    };
    let pairs = [
        ("x-warp34-route", target_str),
        (
            "x-warp34-route-basis",
            decision.basis.as_header_str().to_string(),
        ),
        (
            "x-warp34-route-struggle-score",
            format!("{:.4}", decision.struggle_score),
        ),
        ("x-warp34-route-effort", decision.reasoning_effort.clone()),
        (
            "x-warp34-route-latency-ms",
            format!("{:.2}", decision.latency_ms),
        ),
    ];
    for (k, v) in pairs {
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(&v),
        ) {
            headers.insert(name, val);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn router_metrics_buckets_minimal_and_xhigh_max_efforts_accurately() {
        let metrics = RouterMetrics::default();
        let make = |effort: &str| RoutingDecision {
            target: RouteTarget::Local,
            struggle_score: 0.8,
            reasoning_effort: effort.to_string(),
            basis: RoutingBasis::CascadeLocal,
            latency_ms: 1.5,
            intake_tier: None,
            intake_confidence: None,
        };
        metrics.record(&make("none"));
        metrics.record(&make("minimal"));
        metrics.record(&make("low"));
        metrics.record(&make("medium"));
        metrics.record(&make("high"));
        metrics.record(&make("xhigh"));
        metrics.record(&make("max"));

        let snap = metrics.snapshot();
        assert_eq!(snap.effort_none, 1);
        assert_eq!(snap.effort_low, 2);
        assert_eq!(snap.effort_medium, 1);
        assert_eq!(snap.effort_high, 3);
    }

    #[test]
    fn struggle_operating_point_validated_and_selects_threshold() {
        let base = || CascadeRouterConfig {
            cloud_model: None,
            local_base_effort: "high".to_string(),
            offline: true,
            struggle_model_path: None,
            struggle_operating_point: "p80".to_string(),
            escalate_rules: vec![],
        };
        // Default p80 loads and selects its exported threshold.
        let r = CascadeRouter::load(base()).unwrap();
        let p80 = r.struggle_model.thresholds.get("p80").unwrap().threshold;
        assert!((r.struggle_threshold - p80).abs() < 1e-9);
        // A higher operating point selects a strictly higher escalation threshold.
        let mut cfg = base();
        cfg.struggle_operating_point = "p95".to_string();
        let r95 = CascadeRouter::load(cfg).unwrap();
        assert!(r95.struggle_threshold > p80);
        // An unknown point fails fast (listing valid points) rather than silently falling back.
        let mut cfg = base();
        cfg.struggle_operating_point = "p99".to_string();
        let err = CascadeRouter::load(cfg).err().expect("p99 should fail");
        assert!(err.contains("p99") && err.contains("p80"), "err: {err}");
    }

    #[test]
    fn router_image_capability_follows_the_cloud_candidate() {
        use registry::{ModelCapabilities, ProviderEndpoint, WireDialect};
        let mut router = CascadeRouter::load(CascadeRouterConfig {
            cloud_model: None,
            local_base_effort: "high".to_string(),
            offline: true,
            struggle_model_path: None,
            struggle_operating_point: "p80".to_string(),
            escalate_rules: vec![],
        })
        .unwrap();
        // Local-only cascade: no spill targets, so nothing constrains vision.
        assert!(router.cloud_all_support_image());
        let candidate = |supports_image: bool| CloudCandidate {
            tier_label: "standard",
            name: "cloud".to_string(),
            wire: "cloud".to_string(),
            endpoint: ProviderEndpoint {
                provider_id: "test".to_string(),
                base_url: "http://127.0.0.1:9".to_string(),
                dialect: WireDialect::OpenAiChatCompat,
                api_key: None,
                env_hint: "TEST".to_string(),
            },
            fallback_endpoint: None,
            price_override: None,
            capabilities: ModelCapabilities {
                supports_image,
                ..Default::default()
            },
        };
        router.cloud_candidates = vec![candidate(true)];
        assert!(router.cloud_all_support_image());
        // A text-only spill target is enough to withhold image advertisement.
        router.cloud_candidates = vec![candidate(false)];
        assert!(!router.cloud_all_support_image());
    }

    #[tokio::test]
    async fn trivial_fast_path_respects_cloud_hold_and_attachments() {
        let router = CascadeRouter::load(CascadeRouterConfig {
            cloud_model: None,
            local_base_effort: "high".to_string(),
            offline: true,
            struggle_model_path: None,
            struggle_operating_point: "p80".to_string(),
            escalate_rules: vec![],
        })
        .unwrap();
        let ack = || SerializedCascadeInput {
            blocks: vec![input::CascadeRoleBlock {
                role: "user".to_string(),
                content: r#"[{"type":"text","text":"ok"}]"#.to_string(),
            }],
            last_role: "user".to_string(),
            has_tools: false,
            has_images: false,
            turn_count: 1,
            event: TurnEvent::UserMessage,
        };
        // Standalone chat ack: fast-path local with the trivial basis (no readout).
        let d = router
            .route_serialized(
                ApiProtocol::OpenAiChat,
                ack(),
                true,
                Some("sess"),
                std::time::Instant::now(),
            )
            .await
            .unwrap();
        assert_eq!(d.basis, RoutingBasis::CascadeTrivialLocal);
        assert!(matches!(d.target, RouteTarget::Local));

        // Cloud-held session: the ack must NOT fast-path (would downgrade the cloud hold).
        router
            .session_holds
            .lock()
            .unwrap()
            .insert("sess".to_string(), HeldTarget::Cloud("std".to_string()));
        let d = router
            .route_serialized(
                ApiProtocol::OpenAiChat,
                ack(),
                true,
                Some("sess"),
                std::time::Instant::now(),
            )
            .await
            .unwrap();
        assert_ne!(d.basis, RoutingBasis::CascadeTrivialLocal);

        // A pleasantry ("thanks") on a cloud-held session still fast-path local (task done).
        let thanks = SerializedCascadeInput {
            blocks: vec![input::CascadeRoleBlock {
                role: "user".to_string(),
                content: r#"[{"type":"text","text":"Thanks, that's clear."}]"#.to_string(),
            }],
            last_role: "user".to_string(),
            has_tools: false,
            has_images: false,
            turn_count: 1,
            event: TurnEvent::UserMessage,
        };
        let d = router
            .route_serialized(
                ApiProtocol::OpenAiChat,
                thanks,
                true,
                Some("sess"),
                std::time::Instant::now(),
            )
            .await
            .unwrap();
        assert_eq!(d.basis, RoutingBasis::CascadeTrivialLocal);

        // Attachment-bearing turn: the caption alone must not fast-path a vision request.
        router
            .session_holds
            .lock()
            .unwrap()
            .insert("sess".to_string(), HeldTarget::Local);
        let mut img = ack();
        img.has_images = true;
        let d = router
            .route_serialized(
                ApiProtocol::OpenAiChat,
                img,
                true,
                Some("sess"),
                std::time::Instant::now(),
            )
            .await
            .unwrap();
        assert_ne!(d.basis, RoutingBasis::CascadeTrivialLocal);
    }
}
