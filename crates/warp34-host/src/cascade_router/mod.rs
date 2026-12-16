//! Native cascade local/cloud router for `warp34 serve`.
//!
//! One full-context observation assessor (the loaded workhorse riding the warm conversation KV
//! cache on OpenAI Chat ingress, with an in-process `/v1/decisions` fallback for non-Chat ingress):
//! - **User turns (`UserMessage`, and `TaskStart` when `--router-escalate` rules exist)**: observes
//!   the live conversation for user frustration/pushback, excessively long/stalled thinking,
//!   stalled progress, or matching escalation rules. `TaskStart` without rules stays local with
//!   zero overhead.
//! - **In-flight tool turns (`ToolResult`)**: fires periodically every N held-local turns AND
//!   immediately when the previous local turn produced a very long thinking trace or hit its
//!   thinking limit (upgrade-only, disabled by `--router-reassess 0`).
//!
//! Retained plumbing: zero-config OpenRouter / Anthropic / OpenAI / custom HTTP spillover proxy,
//! `models.dev` cloud-candidate resolution, sticky session holds (no mid-turn downgrade),
//! per-model metrics, and `x-warp34-route*` transparency headers.

pub mod cascade;
pub mod input;
pub mod policy;
pub mod proxy;
pub mod registry;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use axum::http::{HeaderMap, HeaderName, HeaderValue};
use cascade::{
    CascadeInput, ContextAssessor, IntakeAssessor, Lane, ThinkingObservation,
    build_context_observe_prompt, build_escalate_block, build_intake_request, decide_cascade,
    is_affirmation, is_trivial_acknowledgment, latest_assistant_thinking_chars,
    parse_intake_assessment,
};
use input::{
    ApiProtocol, SerializedCascadeInput, TurnEvent, derive_prefix_session_key_from_serialized,
};
use policy::{
    CloudCandidate, HeldTarget, RouteTarget, RoutingBasis, RoutingDecision, is_local_only,
    resolve_cloud_candidate,
};
use proxy::UpstreamProxy;
use registry::ModelsDevRegistry;
use serde::Serialize;
use serde_json::Value;
use std::{
    collections::VecDeque,
    sync::atomic::{AtomicU64, Ordering},
};

/// Default re-assessment interval: `0` (disabled by default; opt in via `--router-reassess N`).
pub const DEFAULT_REASSESS_INTERVAL: usize = 0;

#[derive(Debug, Clone)]
pub struct CascadeRouterConfig {
    /// The single cloud escalation target (`provider/model` or `https://host/v1#model`).
    /// `None` (or `none`/`local`) means local-only — no cloud spillover.
    pub cloud_model: Option<String>,
    /// User-configured base reasoning effort honored for local turns.
    pub local_base_effort: String,
    pub offline: bool,
    /// Re-assess difficulty every N held-local tool-loop turns (0 disables re-assessment).
    pub reassess_interval: usize,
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
    pub reassess_cloud_requests: AtomicU64,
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
    /// Older snapshots omitted this marker and left local token totals at zero.
    pub local_usage_tracked: bool,
    pub total_requests: u64,
    pub local_requests: u64,
    pub cloud_requests: u64,
    pub intake_cloud_requests: u64,
    pub reassess_cloud_requests: u64,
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
    fn record_target(&self, target: &RouteTarget) {
        self.total_requests.fetch_add(1, Ordering::Relaxed);
        let (model_key, is_local) = match target {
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
    }

    pub fn record(&self, d: &RoutingDecision) {
        self.record_target(&d.target);
        match d.basis {
            RoutingBasis::CascadeIntakeCloud => {
                self.intake_cloud_requests.fetch_add(1, Ordering::Relaxed);
            }
            RoutingBasis::CascadeReassessCloud => {
                self.reassess_cloud_requests.fetch_add(1, Ordering::Relaxed);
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

    /// Add usage to the already-counted local decision, never to cloud spend.
    pub fn record_local_usage(&self, prompt: u64, cached: u64, output: u64) {
        if let Ok(mut map) = self.per_model.lock()
            && let Some(local) = map.get_mut("local")
        {
            local.prompt_tokens = local.prompt_tokens.saturating_add(prompt);
            local.cached_tokens = local.cached_tokens.saturating_add(cached);
            local.completion_tokens = local.completion_tokens.saturating_add(output);
        }
    }

    pub fn record_fallback(&self, elapsed: std::time::Duration) {
        self.record_target(&RouteTarget::Local);
        self.total_router_latency_us
            .fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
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
            local_usage_tracked: true,
            total_requests: total,
            local_requests: self.local_requests.load(Ordering::Relaxed),
            cloud_requests: self.cloud_requests.load(Ordering::Relaxed),
            intake_cloud_requests: self.intake_cloud_requests.load(Ordering::Relaxed),
            reassess_cloud_requests: self.reassess_cloud_requests.load(Ordering::Relaxed),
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

#[derive(Debug)]
struct SessionHoldMap<V> {
    map: HashMap<String, V>,
    order: VecDeque<String>,
}

impl<V> Default for SessionHoldMap<V> {
    fn default() -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }
}

impl<V> SessionHoldMap<V> {
    fn get(&self, key: &str) -> Option<&V> {
        self.map.get(key)
    }

    fn remove(&mut self, key: &str) -> Option<V> {
        let removed = self.map.remove(key);
        if removed.is_some()
            && let Some(pos) = self.order.iter().position(|k| k == key)
        {
            self.order.remove(pos);
        }
        removed
    }

    fn insert(&mut self, key: String, value: V) {
        if self.map.insert(key.clone(), value).is_some() {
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
    session_holds: Mutex<SessionHoldMap<HeldTarget>>,
    /// Per-session count of held-local tool-loop turns since the last observation check.
    reassess_counters: Mutex<SessionHoldMap<u32>>,
    /// Server-recorded thinking trace observation from the most recent completed local turn per
    /// session (captures long traces and thinking-budget exhaustion even if the client strips
    /// reasoning blocks from subsequent requests).
    last_local_thinking: Mutex<SessionHoldMap<ThinkingObservation>>,
    proxy: Option<UpstreamProxy>,
    metrics: Arc<RouterMetrics>,
    reassess_interval: usize,
    escalate_block: String,
    /// Server-supplied in-process `/v1/decisions` fallback assessor (used for non-Chat ingress
    /// where the request body is not an OpenAI Chat `messages` array).
    intake_assessor: RwLock<Option<IntakeAssessor>>,
    /// Server-supplied full-context observation assessor (rides the warm conversation KV cache
    /// on OpenAI Chat ingress for both mid-chat user turns and in-flight tool-loop checks).
    context_assessor: RwLock<Option<ContextAssessor>>,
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
                resolve_cloud_candidate(&registry, spec, env_lookup)?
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
        Ok(Self {
            cloud_candidates,
            cloud_candidates_by_proto,
            empty_candidates,
            local_base_effort,
            session_holds: Mutex::new(SessionHoldMap::default()),
            reassess_counters: Mutex::new(SessionHoldMap::default()),
            last_local_thinking: Mutex::new(SessionHoldMap::default()),
            proxy,
            metrics: Arc::new(RouterMetrics::default()),
            reassess_interval: cfg.reassess_interval,
            escalate_block: build_escalate_block(&cfg.escalate_rules),
            intake_assessor: RwLock::new(None),
            context_assessor: RwLock::new(None),
        })
    }

    /// Attach the in-process intake assessor (the loaded model's decision readout). The server
    /// calls this once its state exists; intake then runs internally with no HTTP or extra model.
    pub fn set_intake_assessor(&self, assessor: IntakeAssessor) {
        if let Ok(mut guard) = self.intake_assessor.write() {
            *guard = Some(assessor);
        }
    }

    /// Attach the full-context observation assessor (rides the normal local generation engine over
    /// the warm conversation prefix with a LOCAL/CLOUD output grammar, used for both mid-chat user
    /// turns and in-flight tool-loop checks on Chat ingress).
    pub fn set_context_assessor(&self, assessor: ContextAssessor) {
        if let Ok(mut guard) = self.context_assessor.write() {
            *guard = Some(assessor);
        }
    }

    /// Record the thinking-trace observation from a completed local turn for `session_key` so the
    /// next turn can immediately observe long thinking traces or thinking-budget exhaustion even
    /// if the client strips `reasoning_content` from message history.
    pub fn local_base_effort(&self) -> &str {
        &self.local_base_effort
    }

    pub fn record_local_thinking(
        &self,
        session_key: &str,
        reasoning_chars: usize,
        budget_exhausted: bool,
    ) {
        if session_key.is_empty() || self.reassess_interval == 0 {
            return;
        }
        if let Ok(mut map) = self.last_local_thinking.lock() {
            map.insert(
                session_key.to_string(),
                ThinkingObservation {
                    reasoning_chars,
                    budget_exhausted,
                },
            );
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

    fn observe_local_thinking(
        &self,
        canonical: &SerializedCascadeInput,
        session_key: Option<&str>,
        cloud_held: bool,
    ) -> ThinkingObservation {
        if self.reassess_interval == 0 || cloud_held {
            return ThinkingObservation::default();
        }
        let recorded = session_key
            .and_then(|key| {
                self.last_local_thinking
                    .lock()
                    .ok()
                    .and_then(|map| map.get(key).copied())
            })
            .unwrap_or_default();
        ThinkingObservation {
            reasoning_chars: latest_assistant_thinking_chars(&canonical.blocks),
            budget_exhausted: false,
        }
        .merge(recorded)
    }

    fn clear_recorded_thinking(&self, session_key: Option<&str>) {
        if let Some(key) = session_key
            && let Ok(mut map) = self.last_local_thinking.lock()
        {
            map.remove(key);
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn assess_user_turn(
        &self,
        protocol: ApiProtocol,
        event: TurnEvent,
        body: &Value,
        task_text: &str,
        prior_assistant: Option<&str>,
        session_key: Option<&str>,
        thinking_obs: ThinkingObservation,
    ) -> (Option<Lane>, Option<f64>) {
        if matches!(protocol, ApiProtocol::OpenAiChat)
            && let Some(assessor) = self.context_assessor.read().ok().and_then(|g| g.clone())
        {
            let prompt = build_context_observe_prompt(event, &self.escalate_block, thinking_obs);
            return match assessor(body.clone(), prompt, session_key.map(ToString::to_string)).await
            {
                Ok(resp) => {
                    self.clear_recorded_thinking(session_key);
                    match parse_intake_assessment(&resp) {
                        Some((tier, confidence)) => (Some(tier), Some(confidence)),
                        None => (None, None),
                    }
                }
                Err(e) => {
                    eprintln!("[warp34-cascade] user-turn observation fallback to local: {e}");
                    (None, None)
                }
            };
        }
        let Some(assessor) = self.intake_assessor.read().ok().and_then(|g| g.clone()) else {
            return (None, None);
        };
        let req = build_intake_request(task_text, prior_assistant, &self.escalate_block);
        match assessor(req).await {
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

    #[allow(clippy::too_many_arguments)]
    async fn assess_inflight_turn(
        &self,
        protocol: ApiProtocol,
        event: TurnEvent,
        held_target: Option<&HeldTarget>,
        cloud_candidates: &[CloudCandidate],
        body: &Value,
        session_key: Option<&str>,
        thinking_obs: ThinkingObservation,
    ) -> Option<Lane> {
        if self.reassess_interval == 0
            || !matches!(protocol, ApiProtocol::OpenAiChat)
            || cloud_candidates.is_empty()
        {
            return None;
        }
        let key = session_key?;
        let long_thinking_due = matches!(event, TurnEvent::ToolResult)
            && matches!(held_target, Some(HeldTarget::Local))
            && thinking_obs.is_long();
        let due = if let Ok(mut counters) = self.reassess_counters.lock() {
            match event {
                TurnEvent::TaskStart | TurnEvent::UserMessage => {
                    counters.insert(key.to_string(), 0);
                    false
                }
                TurnEvent::ToolResult if matches!(held_target, Some(HeldTarget::Local)) => {
                    if long_thinking_due {
                        counters.insert(key.to_string(), 0);
                        true
                    } else {
                        let n = counters.get(key).copied().unwrap_or(0) + 1;
                        if n as usize >= self.reassess_interval {
                            counters.insert(key.to_string(), 0);
                            true
                        } else {
                            counters.insert(key.to_string(), n);
                            false
                        }
                    }
                }
                _ => false,
            }
        } else {
            long_thinking_due
        };
        if !due {
            return None;
        }
        let assessor = self.context_assessor.read().ok().and_then(|g| g.clone())?;
        let prompt = build_context_observe_prompt(event, &self.escalate_block, thinking_obs);
        match assessor(body.clone(), prompt, Some(key.to_string())).await {
            Ok(resp) => {
                self.clear_recorded_thinking(Some(key));
                parse_intake_assessment(&resp).map(|(lane, _)| lane)
            }
            Err(e) => {
                eprintln!("[warp34-cascade] re-assessment fallback to local: {e}");
                None
            }
        }
    }

    /// Cascade routing: full-context warm-KV observation on user turns and in-flight tool loops.
    pub async fn route_serialized(
        &self,
        protocol: ApiProtocol,
        canonical: SerializedCascadeInput,
        body: &Value,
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
        let cloud_held = matches!(held_target, Some(HeldTarget::Cloud(_)));
        let trivial_local = matches!(event, TurnEvent::TaskStart | TurnEvent::UserMessage)
            && !canonical.has_tools
            && !canonical.has_images
            && is_trivial_acknowledgment(&task_text)
            && (!cloud_held || !is_affirmation(&task_text));
        let thinking_obs =
            self.observe_local_thinking(&canonical, resolved_session_key.as_deref(), cloud_held);

        let (intake_tier, intake_confidence) = if trivial_local
            || (matches!(event, TurnEvent::TaskStart) && self.escalate_block.is_empty())
        {
            (Some(Lane::Local), None)
        } else if matches!(event, TurnEvent::TaskStart | TurnEvent::UserMessage)
            && !cloud_candidates.is_empty()
        {
            self.assess_user_turn(
                protocol,
                event,
                body,
                &task_text,
                prior_assistant.as_deref(),
                resolved_session_key.as_deref(),
                thinking_obs,
            )
            .await
        } else {
            (None, None)
        };
        let reassess_tier = self
            .assess_inflight_turn(
                protocol,
                event,
                held_target.as_ref(),
                &cloud_candidates,
                body,
                resolved_session_key.as_deref(),
                thinking_obs,
            )
            .await;
        let mut decision = decide_cascade(&CascadeInput {
            intake_tier,
            reassess_tier,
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
    fn fail_open_records_a_local_route_once() {
        let metrics = RouterMetrics::default();
        metrics.record_fallback(std::time::Duration::from_micros(1500));
        let snap = metrics.snapshot();
        assert_eq!(snap.mean_router_latency_ms, 1.5);
        assert_eq!(
            (
                snap.total_requests,
                snap.local_requests,
                snap.router_fallbacks
            ),
            (1, 1, 1)
        );
        assert_eq!(snap.models.len(), 1);
        assert!(snap.models[0].is_local);
        assert_eq!(snap.models[0].requests, 1);
    }

    #[test]
    fn router_metrics_buckets_minimal_and_xhigh_max_efforts_accurately() {
        let metrics = RouterMetrics::default();
        let make = |effort: &str| RoutingDecision {
            target: RouteTarget::Local,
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

    #[tokio::test]
    async fn reassessment_upgrades_held_local_after_interval() {
        use registry::{ModelCapabilities, ProviderEndpoint, WireDialect};
        let mut router = CascadeRouter::load(CascadeRouterConfig {
            cloud_model: None,
            local_base_effort: "high".to_string(),
            offline: true,
            reassess_interval: 3,
            escalate_rules: vec![],
        })
        .unwrap();
        // Inject a Chat-protocol cloud candidate so the re-assessment can upgrade.
        router.cloud_candidates_by_proto[0] = Arc::from(vec![CloudCandidate {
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
            capabilities: ModelCapabilities::default(),
        }]);
        // The context assessor always reports demonstrated struggle (CLOUD).
        router.set_context_assessor(Arc::new(|_body, _prompt, _session| {
            Box::pin(async {
                Ok(
                    serde_json::json!({"answers": {"tier": {"type": "choice", "choice": "CLOUD",
                    "probabilities": {"LOCAL": 0.1, "CLOUD": 0.9}}}}),
                )
            }) as crate::cascade_router::cascade::IntakeFuture
        }));
        router
            .session_holds
            .lock()
            .unwrap()
            .insert("sess".to_string(), HeldTarget::Local);
        let tool_turn = || SerializedCascadeInput {
            blocks: vec![
                input::CascadeRoleBlock {
                    role: "user".to_string(),
                    content: "fix the bug".to_string(),
                },
                input::CascadeRoleBlock {
                    role: "assistant".to_string(),
                    content: "trying a fix".to_string(),
                },
                input::CascadeRoleBlock {
                    role: "tool".to_string(),
                    content: "error: still broken".to_string(),
                },
            ],
            last_role: "tool".to_string(),
            has_tools: true,
            has_images: false,
            turn_count: 5,
            event: TurnEvent::ToolResult,
        };
        // Turns 1-2: below the interval, hold local without a readout.
        for _ in 0..2 {
            let d = router
                .route_serialized(
                    ApiProtocol::OpenAiChat,
                    tool_turn(),
                    &serde_json::json!({}),
                    true,
                    Some("sess"),
                    std::time::Instant::now(),
                )
                .await
                .unwrap();
            assert!(matches!(d.target, RouteTarget::Local));
            assert_eq!(d.basis, RoutingBasis::SessionHeld);
        }
        // Turn 3: interval reached -> re-assess CLOUD -> upgrade (upgrade-only).
        let d = router
            .route_serialized(
                ApiProtocol::OpenAiChat,
                tool_turn(),
                &serde_json::json!({}),
                true,
                Some("sess"),
                std::time::Instant::now(),
            )
            .await
            .unwrap();
        assert!(matches!(d.target, RouteTarget::Cloud(_)));
        assert_eq!(d.basis, RoutingBasis::CascadeReassessCloud);
    }

    #[tokio::test]
    async fn reassessment_skips_non_chat_ingress() {
        use registry::{ModelCapabilities, ProviderEndpoint, WireDialect};
        let mut router = CascadeRouter::load(CascadeRouterConfig {
            cloud_model: None,
            local_base_effort: "high".to_string(),
            offline: true,
            reassess_interval: 3,
            escalate_rules: vec![],
        })
        .unwrap();
        // A Responses-protocol cloud candidate exists, but the review rides the OpenAI-chat body,
        // so re-assessment must not fire for non-Chat ingress (it would mis-shape the readout).
        router.cloud_candidates_by_proto[1] = Arc::from(vec![CloudCandidate {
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
            capabilities: ModelCapabilities::default(),
        }]);
        router.set_context_assessor(Arc::new(|_body, _prompt, _session| {
            Box::pin(async {
                Ok(serde_json::json!({"answers": {"tier": {"type": "choice", "choice": "CLOUD"}}}))
            }) as crate::cascade_router::cascade::IntakeFuture
        }));
        router
            .session_holds
            .lock()
            .unwrap()
            .insert("sess".to_string(), HeldTarget::Local);
        let tool_turn = || SerializedCascadeInput {
            blocks: vec![input::CascadeRoleBlock {
                role: "tool".to_string(),
                content: "error: still broken".to_string(),
            }],
            last_role: "tool".to_string(),
            has_tools: true,
            has_images: false,
            turn_count: 5,
            event: TurnEvent::ToolResult,
        };
        // Well past the interval: a Chat session would have upgraded, but Responses stays local.
        for _ in 0..6 {
            let d = router
                .route_serialized(
                    ApiProtocol::OpenAiResponses,
                    tool_turn(),
                    &serde_json::json!({}),
                    true,
                    Some("sess"),
                    std::time::Instant::now(),
                )
                .await
                .unwrap();
            assert!(matches!(d.target, RouteTarget::Local));
            assert_eq!(d.basis, RoutingBasis::SessionHeld);
        }
    }

    #[test]
    fn router_image_capability_follows_the_cloud_candidate() {
        use registry::{ModelCapabilities, ProviderEndpoint, WireDialect};
        let mut router = CascadeRouter::load(CascadeRouterConfig {
            cloud_model: None,
            local_base_effort: "high".to_string(),
            offline: true,
            reassess_interval: DEFAULT_REASSESS_INTERVAL,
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
            reassess_interval: DEFAULT_REASSESS_INTERVAL,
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
                &serde_json::json!({}),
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
                &serde_json::json!({}),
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
                &serde_json::json!({}),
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
                &serde_json::json!({}),
                true,
                Some("sess"),
                std::time::Instant::now(),
            )
            .await
            .unwrap();
        assert_ne!(d.basis, RoutingBasis::CascadeTrivialLocal);
    }

    #[tokio::test]
    async fn user_turn_uses_full_context_assessor_and_task_start_without_rules_stays_local() {
        use registry::{ModelCapabilities, ProviderEndpoint, WireDialect};
        use std::sync::atomic::AtomicUsize;

        let mut router = CascadeRouter::load(CascadeRouterConfig {
            cloud_model: None,
            local_base_effort: "high".to_string(),
            offline: true,
            reassess_interval: 10,
            escalate_rules: vec![],
        })
        .unwrap();
        router.cloud_candidates_by_proto[0] = Arc::from(vec![CloudCandidate {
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
            capabilities: ModelCapabilities::default(),
        }]);

        let calls = Arc::new(AtomicUsize::new(0));
        let seen_prompt = Arc::new(Mutex::new(String::new()));
        let calls_c = Arc::clone(&calls);
        let seen_c = Arc::clone(&seen_prompt);
        router.set_context_assessor(Arc::new(move |body, prompt, _session| {
            calls_c.fetch_add(1, Ordering::Relaxed);
            *seen_c.lock().unwrap() = prompt;
            assert!(body.get("messages").is_some());
            Box::pin(async {
                Ok(serde_json::json!({"answers": {"tier": {"type": "choice", "choice": "CLOUD"}}}))
            }) as crate::cascade_router::cascade::IntakeFuture
        }));

        // TaskStart with no escalation rules: nothing to observe yet -> LOCAL with 0 assessor calls.
        let start = SerializedCascadeInput {
            blocks: vec![input::CascadeRoleBlock {
                role: "user".to_string(),
                content: "build a new multi-room speaker grouping feature".to_string(),
            }],
            last_role: "user".to_string(),
            has_tools: true,
            has_images: false,
            turn_count: 1,
            event: TurnEvent::TaskStart,
        };
        let d = router
            .route_serialized(
                ApiProtocol::OpenAiChat,
                start,
                &serde_json::json!({"messages": [{"role": "user", "content": "build it"}]}),
                true,
                Some("sess"),
                std::time::Instant::now(),
            )
            .await
            .unwrap();
        assert!(matches!(d.target, RouteTarget::Local));
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        // Mid-chat UserMessage (e.g. frustrated user): rides the full-context assessor -> CLOUD.
        let mid_chat = SerializedCascadeInput {
            blocks: vec![
                input::CascadeRoleBlock {
                    role: "user".to_string(),
                    content: "start an endpoint on xfold".to_string(),
                },
                input::CascadeRoleBlock {
                    role: "assistant".to_string(),
                    content: "trying script again".to_string(),
                },
                input::CascadeRoleBlock {
                    role: "user".to_string(),
                    content: "bro this is out of hand. you're killing me.".to_string(),
                },
            ],
            last_role: "user".to_string(),
            has_tools: true,
            has_images: false,
            turn_count: 3,
            event: TurnEvent::UserMessage,
        };
        let d = router
            .route_serialized(
                ApiProtocol::OpenAiChat,
                mid_chat,
                &serde_json::json!({"messages": [{"role": "user", "content": "bro this is out of hand"}]}),
                true,
                Some("sess"),
                std::time::Instant::now(),
            )
            .await
            .unwrap();
        assert!(matches!(d.target, RouteTarget::Cloud(_)));
        assert_eq!(d.basis, RoutingBasis::CascadeIntakeCloud);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(seen_prompt.lock().unwrap().contains("frustrated"));
    }

    #[tokio::test]
    async fn long_thinking_trace_triggers_immediate_inflight_audit() {
        use registry::{ModelCapabilities, ProviderEndpoint, WireDialect};

        let mut router = CascadeRouter::load(CascadeRouterConfig {
            cloud_model: None,
            local_base_effort: "high".to_string(),
            offline: true,
            reassess_interval: 10,
            escalate_rules: vec![],
        })
        .unwrap();
        router.cloud_candidates_by_proto[0] = Arc::from(vec![CloudCandidate {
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
            capabilities: ModelCapabilities::default(),
        }]);
        router
            .session_holds
            .lock()
            .unwrap()
            .insert("sess".to_string(), HeldTarget::Local);

        let seen_prompt = Arc::new(Mutex::new(String::new()));
        let seen_c = Arc::clone(&seen_prompt);
        router.set_context_assessor(Arc::new(move |_body, prompt, _session| {
            *seen_c.lock().unwrap() = prompt;
            Box::pin(async {
                Ok(serde_json::json!({"answers": {"tier": {"type": "choice", "choice": "CLOUD"}}}))
            }) as crate::cascade_router::cascade::IntakeFuture
        }));

        // Server observed the previous local turn hit its thinking budget (even if client strips
        // reasoning_content from the next request). Must audit immediately on turn 1 (< 10).
        router.record_local_thinking("sess", 42_000, true);
        let tool_turn = SerializedCascadeInput {
            blocks: vec![
                input::CascadeRoleBlock {
                    role: "assistant".to_string(),
                    content: r#"[{"type":"text","text":"running tool"}]"#.to_string(),
                },
                input::CascadeRoleBlock {
                    role: "tool".to_string(),
                    content: "ok".to_string(),
                },
            ],
            last_role: "tool".to_string(),
            has_tools: true,
            has_images: false,
            turn_count: 2,
            event: TurnEvent::ToolResult,
        };
        let d = router
            .route_serialized(
                ApiProtocol::OpenAiChat,
                tool_turn,
                &serde_json::json!({"messages": []}),
                true,
                Some("sess"),
                std::time::Instant::now(),
            )
            .await
            .unwrap();
        assert!(matches!(d.target, RouteTarget::Cloud(_)));
        assert_eq!(d.basis, RoutingBasis::CascadeReassessCloud);
        let prompt = seen_prompt.lock().unwrap().clone();
        assert!(prompt.contains("42000 chars"));
        assert!(prompt.contains("hit its thinking limit"));

        // `reassess_interval = 0` must still disable in-flight observation checks even on long
        // thinking traces (honoring `--router-reassess 0` as the kill switch).
        router.reassess_interval = 0;
        router.record_local_thinking("sess", 80_000, true);
        let tool_turn2 = SerializedCascadeInput {
            blocks: vec![
                input::CascadeRoleBlock {
                    role: "assistant".to_string(),
                    content: r#"[{"type":"text","text":"running tool"}]"#.to_string(),
                },
                input::CascadeRoleBlock {
                    role: "tool".to_string(),
                    content: "ok".to_string(),
                },
            ],
            last_role: "tool".to_string(),
            has_tools: true,
            has_images: false,
            turn_count: 3,
            event: TurnEvent::ToolResult,
        };
        let d2 = router
            .route_serialized(
                ApiProtocol::OpenAiChat,
                tool_turn2,
                &serde_json::json!({"messages": []}),
                true,
                Some("sess"),
                std::time::Instant::now(),
            )
            .await
            .unwrap();
        assert!(matches!(d2.target, RouteTarget::Local));
        assert_eq!(d2.basis, RoutingBasis::SessionHeld);

        // And with `reassess_interval = 0`, a subsequent UserMessage must not receive a stale
        // thinking-trace observation note.
        let user_turn = SerializedCascadeInput {
            blocks: vec![
                input::CascadeRoleBlock {
                    role: "assistant".to_string(),
                    content: r#"[{"type":"text","text":"done"}]"#.to_string(),
                },
                input::CascadeRoleBlock {
                    role: "user".to_string(),
                    content: "next step please".to_string(),
                },
            ],
            last_role: "user".to_string(),
            has_tools: true,
            has_images: false,
            turn_count: 4,
            event: TurnEvent::UserMessage,
        };
        let _ = router
            .route_serialized(
                ApiProtocol::OpenAiChat,
                user_turn,
                &serde_json::json!({"messages": []}),
                true,
                Some("sess"),
                std::time::Instant::now(),
            )
            .await
            .unwrap();
        assert!(!seen_prompt.lock().unwrap().contains("Observed state:"));
    }
}
