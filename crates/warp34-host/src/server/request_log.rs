//! One content-free JSON line per generation, including abandoned SSE bodies.
use crate::cascade_router::RouterMetrics;
use crate::scheduler::CacheLookup;
use serde_json::{Value, json};
use std::{
    io::{self, Write},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

fn emit(record: &Value) {
    // A single locked line prevents concurrent requests interleaving; a closed log
    // collector must not panic a serving task (especially during Drop).
    let _ = writeln!(io::stderr().lock(), "{record}");
}

pub(super) fn http_error(endpoint: &str, status: u16) {
    emit(
        &json!({"event":"inference.http_error", "level":if status >= 500 {"error"} else {"warn"},
        "timestamp_unix_ms":timestamp_ms(), "endpoint":endpoint, "http_status":status}),
    );
}

/// One content-free JSON line per cascade routing decision (local and cloud spillover alike).
///
/// Local inference already emits `inference.turn_end`, but cloud-proxied turns otherwise leave
/// no trace in the logs, and per-request `basis` / `turn_event` only
/// survive in aggregate counters. This mirrors the `x-warp34-route*` response headers so a
/// single `docker logs` stream shows why each routed request went local or cloud.
#[allow(clippy::too_many_arguments)]
pub(super) fn cascade_route(
    api: &'static str,
    model: &str,
    decision: &crate::cascade_router::policy::RoutingDecision,
    turn_event: &'static str,
    turn_count: usize,
    blocks: usize,
    prompt_chars: usize,
    has_tools: bool,
    has_images: bool,
    warm_local_kv: bool,
    session_key: Option<&str>,
    upstream_status: Option<u16>,
    upstream_error: bool,
) {
    emit(&cascade_route_record(
        api,
        model,
        decision,
        turn_event,
        turn_count,
        blocks,
        prompt_chars,
        has_tools,
        has_images,
        warm_local_kv,
        session_key,
        upstream_status,
        upstream_error,
    ));
}

#[allow(clippy::too_many_arguments)]
fn cascade_route_record(
    api: &'static str,
    model: &str,
    decision: &crate::cascade_router::policy::RoutingDecision,
    turn_event: &'static str,
    turn_count: usize,
    blocks: usize,
    prompt_chars: usize,
    has_tools: bool,
    has_images: bool,
    warm_local_kv: bool,
    session_key: Option<&str>,
    upstream_status: Option<u16>,
    upstream_error: bool,
) -> Value {
    use crate::cascade_router::policy::RouteTarget;
    let (target, cloud_model) = match &decision.target {
        RouteTarget::Local => ("local".to_string(), None),
        RouteTarget::Cloud(cloud) => (format!("cloud:{}", cloud.wire), Some(cloud.name.clone())),
    };
    let level = if upstream_error || upstream_status.is_some_and(|s| s >= 500) {
        "error"
    } else if upstream_status.is_some_and(|s| s >= 400) {
        "warn"
    } else {
        "info"
    };
    fn round4(x: f64) -> f64 {
        (x * 10_000.0).round() / 10_000.0
    }
    json!({
        "event": "cascade.route",
        "timestamp_unix_ms": timestamp_ms(),
        "level": level,
        "api": api,
        "model": model,
        "target": target,
        "cloud_model": cloud_model,
        "basis": decision.basis.as_header_str(),
        "intake_tier": decision.intake_tier,
        "intake_confidence": decision.intake_confidence.map(round4),
        "reasoning_effort": decision.reasoning_effort,
        "turn_event": turn_event,
        "turn_count": turn_count,
        "blocks": blocks,
        "prompt_chars": prompt_chars,
        "has_tools": has_tools,
        "has_images": has_images,
        "warm_local_kv": warm_local_kv,
        "session_key": session_key,
        "router_latency_ms": (decision.latency_ms * 100.0).round() / 100.0,
        "upstream_status": upstream_status,
        "upstream_error": upstream_error,
    })
}

fn timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub(super) struct TurnLog {
    id: String,
    api: &'static str,
    model: String,
    stream: bool,
    prompt: usize,
    requested: Option<usize>,
    effective: usize,
    context: usize,
    messages: Option<usize>,
    tools: Option<usize>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<String>,
    reasoning_budget_tokens: Option<usize>,
    thinking_budget_exhausted: Option<bool>,
    sampling: Option<Value>,
    start: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
    tokens: u64,
    reasoning_tokens: Option<u64>,
    tool_calls: Option<usize>,
    cached: Option<Arc<AtomicU64>>,
    cache_lookup: Option<Arc<OnceLock<CacheLookup>>>,
    routed_metrics: Option<Arc<RouterMetrics>>,
    finished: bool,
}

impl TurnLog {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        id: String,
        api: &'static str,
        model: String,
        stream: bool,
        prompt: usize,
        requested: Option<usize>,
        effective: usize,
        context: usize,
    ) -> Self {
        Self {
            id,
            api,
            model,
            stream,
            prompt,
            requested,
            effective,
            context,
            messages: None,
            tools: None,
            enable_thinking: None,
            reasoning_effort: None,
            reasoning_budget_tokens: None,
            thinking_budget_exhausted: None,
            sampling: None,
            start: Instant::now(),
            first: None,
            last: None,
            tokens: 0,
            reasoning_tokens: None,
            tool_calls: None,
            cached: None,
            cache_lookup: None,
            routed_metrics: None,
            finished: false,
        }
    }
    pub(super) fn with_turn_metadata(
        mut self,
        messages: Option<usize>,
        tools: Option<usize>,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<String>,
        reasoning_budget_tokens: Option<usize>,
        params: &crate::parser::SamplingParams,
    ) -> Self {
        self.messages = messages;
        self.tools = tools;
        self.enable_thinking = enable_thinking;
        self.reasoning_effort = reasoning_effort;
        self.reasoning_budget_tokens = reasoning_budget_tokens;
        self.thinking_budget_exhausted = reasoning_budget_tokens.map(|_| false);
        if enable_thinking.is_some() {
            self.reasoning_tokens = Some(0);
            self.tool_calls = Some(0);
        }
        fn f32_json(x: f32) -> f64 {
            x.to_string().parse::<f64>().unwrap_or(f64::from(x))
        }
        self.sampling = Some(json!({
            "temperature": f32_json(params.temperature),
            "top_p": f32_json(params.top_p),
            "top_k": params.top_k,
            "min_p": f32_json(params.min_p),
            "repetition_penalty": f32_json(params.repetition_penalty),
            "presence_penalty": f32_json(params.presence_penalty),
            "frequency_penalty": f32_json(params.frequency_penalty),
            "seed": params.seed,
        }));
        self
    }
    pub(super) fn track_routed_usage(&mut self, metrics: Option<Arc<RouterMetrics>>) {
        self.routed_metrics = metrics;
    }
    pub(super) fn track_cache(
        &mut self,
        cached: Arc<AtomicU64>,
        lookup: Arc<OnceLock<CacheLookup>>,
    ) {
        self.cache_lookup = Some(lookup);
        self.cached = Some(cached);
    }
    pub(super) fn token(&mut self) {
        self.token_at(Instant::now());
    }
    pub(super) fn reasoning_token(&mut self) {
        *self.reasoning_tokens.get_or_insert(0) += 1;
    }
    pub(super) fn set_tool_calls(&mut self, count: usize) {
        self.tool_calls = Some(count);
    }
    pub(super) fn mark_thinking_budget_exhausted(&mut self) {
        if self.thinking_budget_exhausted == Some(true) {
            return;
        }
        self.thinking_budget_exhausted = Some(true);
        emit(&json!({
            "event": "inference.thinking_budget_exhausted",
            "level": "info",
            "timestamp_unix_ms": timestamp_ms(),
            "request_id": self.id,
            "api": self.api,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "reasoning_budget_tokens": self.reasoning_budget_tokens,
            "reasoning_tokens": self.reasoning_tokens.map(|r| r.min(self.tokens)),
        }));
    }
    pub(super) fn set_turn_outcome(&mut self, reasoning_tokens: Option<u64>, tool_calls: usize) {
        if let Some(r) = reasoning_tokens {
            self.reasoning_tokens = Some(r.min(self.tokens));
        }
        self.tool_calls = Some(tool_calls);
    }
    fn token_at(&mut self, now: Instant) {
        self.first.get_or_insert(now);
        self.last = Some(now);
        self.tokens += 1;
    }
    fn record(&self, reason: &'static str, hit_limit: bool, now: Instant) -> Value {
        let limit = matches!(reason, "length" | "max_tokens").then(|| {
            if hit_limit {
                "kv_capacity"
            } else if self.effective == self.context.saturating_sub(self.prompt) {
                "context_window"
            } else if self.requested.is_some() {
                "requested_output"
            } else {
                "default_output"
            }
        });
        let rate = self.first.zip(self.last).and_then(|(a, b)| {
            let seconds = (b - a).as_secs_f64();
            (seconds > 0.0).then(|| (self.tokens - 1) as f64 / seconds)
        });
        json!({"event":"inference.turn_end", "timestamp_unix_ms":timestamp_ms(), "level":if reason == "error" {"error"} else {"info"},
            "request_id":self.id, "api":self.api, "model":self.model, "stream":self.stream,
            "finish_reason":reason, "length_limit":limit, "context_window":self.context,
            "requested_max_output_tokens":self.requested, "effective_max_output_tokens":self.effective,
            "messages":self.messages, "tools":self.tools, "enable_thinking":self.enable_thinking,
            "reasoning_effort":self.reasoning_effort,
            "reasoning_budget_tokens":self.reasoning_budget_tokens,
            "thinking_budget_exhausted":self.thinking_budget_exhausted,
            "sampling":self.sampling,
            "prompt_tokens":self.prompt, "cached_prompt_tokens":self.cached.as_ref().map(|c| c.load(Ordering::Acquire)),
            "cache_lookup":self.cache_lookup.as_ref().and_then(|lookup| lookup.get()),
            "output_tokens":self.tokens, "reasoning_tokens":self.reasoning_tokens.map(|r| r.min(self.tokens)),
            "tool_calls":self.tool_calls,
            "duration_ms":(now-self.start).as_secs_f64()*1000.,
            "ttft_ms":self.first.map(|t| (t-self.start).as_secs_f64()*1000.), "output_tokens_per_s":rate})
    }
    pub(super) fn finish(&mut self, reason: &'static str, hit_limit: bool) {
        if !self.finished {
            self.finished = true;
            // A submitted turn can still be rejected or cancelled in the worker queue.
            // The worker publishes its cache lookup at admission (including misses).
            if let Some(metrics) = &self.routed_metrics
                && (self.tokens > 0
                    || self
                        .cache_lookup
                        .as_ref()
                        .is_some_and(|lookup| lookup.get().is_some()))
            {
                let cached = self
                    .cached
                    .as_ref()
                    .map_or(0, |c| c.load(Ordering::Acquire));
                metrics.record_local_usage(self.prompt as u64, cached, self.tokens);
            }
            emit(&self.record(reason, hit_limit, Instant::now()));
        }
    }
}
impl Drop for TurnLog {
    fn drop(&mut self) {
        self.finish(
            if std::thread::panicking() {
                "error"
            } else {
                "cancelled"
            },
            false,
        );
    }
}

/// One content-free JSON line per image generation/edit request, including cancelled requests.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(super) struct ImageTurnLog {
    id: String,
    api: &'static str,
    model: String,
    images_requested: usize,
    images_completed: usize,
    condition_images: usize,
    width: Option<u32>,
    height: Option<u32>,
    steps: usize,
    guidance_scale: f32,
    rgba: bool,
    start: Instant,
    finished: bool,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl ImageTurnLog {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        id: String,
        api: &'static str,
        model: String,
        images_requested: usize,
        condition_images: usize,
        width: Option<u32>,
        height: Option<u32>,
        steps: usize,
        guidance_scale: f32,
        rgba: bool,
    ) -> Self {
        Self {
            id,
            api,
            model,
            images_requested,
            images_completed: 0,
            condition_images,
            width,
            height,
            steps,
            guidance_scale,
            rgba,
            start: Instant::now(),
            finished: false,
        }
    }

    pub(super) fn image_completed(&mut self, width: u32, height: u32) {
        self.images_completed += 1;
        self.width = Some(width);
        self.height = Some(height);
    }

    fn record(&self, reason: &'static str, now: Instant) -> Value {
        let guidance = self
            .guidance_scale
            .to_string()
            .parse::<f64>()
            .unwrap_or(f64::from(self.guidance_scale));
        json!({
            "event": "inference.image_end",
            "timestamp_unix_ms": timestamp_ms(),
            "level": if reason == "error" { "error" } else { "info" },
            "request_id": self.id,
            "api": self.api,
            "model": self.model,
            "finish_reason": reason,
            "images_requested": self.images_requested,
            "images_completed": self.images_completed,
            "condition_images": self.condition_images,
            "width": self.width,
            "height": self.height,
            "steps": self.steps,
            "guidance_scale": guidance,
            "rgba": self.rgba,
            "duration_ms": (now - self.start).as_secs_f64() * 1000.0,
        })
    }

    pub(super) fn finish(&mut self, reason: &'static str) {
        if !self.finished {
            self.finished = true;
            emit(&self.record(reason, Instant::now()));
        }
    }
}

impl Drop for ImageTurnLog {
    fn drop(&mut self) {
        self.finish(if std::thread::panicking() {
            "error"
        } else {
            "cancelled"
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn distinguishes_output_context_and_runtime_capacity_limits() {
        for (requested, effective, capacity, expected) in [
            (Some(4), 4, false, "requested_output"),
            (Some(128), 32, false, "context_window"),
            (None, 32, false, "context_window"),
            (None, 4, false, "default_output"),
            (Some(128), 32, true, "kv_capacity"),
        ] {
            let log = TurnLog::new(
                "id".into(),
                "chat",
                "model".into(),
                true,
                32,
                requested,
                effective,
                64,
            );
            assert_eq!(
                log.record("length", capacity, log.start)["length_limit"],
                expected
            );
            assert!(log.record("stop", false, log.start)["length_limit"].is_null());
        }
    }

    #[test]
    fn routed_usage_counts_admitted_turns_once_on_finish_or_drop() {
        let metrics = Arc::new(RouterMetrics::default());
        let turn = |admitted: bool| {
            metrics.record_fallback(std::time::Duration::ZERO);
            let mut log = TurnLog::new("id".into(), "chat", "model".into(), true, 10, None, 8, 32);
            log.track_routed_usage(Some(metrics.clone()));
            let lookup = Arc::new(OnceLock::new());
            if admitted {
                lookup.set(CacheLookup::default()).unwrap();
            }
            log.track_cache(Arc::new(AtomicU64::new(4)), lookup);
            log
        };
        drop(turn(false)); // cancelled before admission
        drop(turn(true)); // admitted, cancelled before output
        let mut partial = turn(true);
        partial.token();
        drop(partial);
        let mut complete = turn(true);
        complete.token();
        complete.token();
        complete.finish("stop", false);
        drop(complete);
        let snap = metrics.snapshot();
        assert!(snap.local_usage_tracked);
        let row = &snap.models[0];
        assert_eq!(
            (
                row.requests,
                row.prompt_tokens,
                row.cached_tokens,
                row.completion_tokens
            ),
            (4, 30, 12, 3)
        );
    }

    #[test]
    fn reports_partial_usage_and_rate_excluding_first_token_latency() {
        let mut log = TurnLog::new(
            "id".into(),
            "chat",
            "model".into(),
            true,
            100,
            None,
            16,
            116,
        );
        let lookup = Arc::new(OnceLock::new());
        log.track_cache(Arc::new(AtomicU64::new(80)), lookup.clone());
        assert_eq!(
            log.record("cancelled", false, log.start)
                .get("cache_lookup"),
            Some(&Value::Null)
        );
        let snapshot = CacheLookup {
            restored_tokens: 80,
            ..Default::default()
        };
        lookup.set(snapshot).unwrap();
        assert!(log.record("cancelled", false, log.start)["ttft_ms"].is_null());
        let first = log.start + Duration::from_millis(200);
        log.token_at(first);
        assert!(log.record("stop", false, first)["output_tokens_per_s"].is_null());
        log.token_at(first + Duration::from_millis(10));
        let row = log.record("cancelled", false, first + Duration::from_secs(1));
        assert_eq!(row["ttft_ms"], 200.);
        assert_eq!(row["output_tokens_per_s"], 100.);
        assert_eq!(row["cache_lookup"], json!(snapshot));
        assert_eq!(row["cached_prompt_tokens"], 80);
        assert_eq!(row["output_tokens"], 2);
    }

    #[test]
    fn records_request_shape_sampling_and_reasoning_tool_counts() {
        let params = crate::parser::SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.05,
            repetition_penalty: 1.1,
            presence_penalty: 0.5,
            frequency_penalty: -0.2,
            seed: 42,
            ..Default::default()
        };
        let mut log = TurnLog::new(
            "chatcmpl-0123456789abcdef0123456789abcdef".into(),
            "chat",
            "qwen3.8-27b-warp34".into(),
            true,
            13269,
            Some(65536),
            65536,
            262144,
        )
        .with_turn_metadata(
            Some(5),
            Some(14),
            Some(true),
            Some("medium".into()),
            Some(16384),
            &params,
        );

        let t0 = log.start + Duration::from_millis(100);
        log.token_at(t0);
        log.reasoning_token();
        log.token_at(t0 + Duration::from_millis(10));
        log.reasoning_token();
        log.token_at(t0 + Duration::from_millis(20));
        log.set_tool_calls(1);

        let row = log.record("tool_calls", false, t0 + Duration::from_millis(30));
        assert_eq!(row["reasoning_effort"], "medium");
        assert_eq!(row["reasoning_budget_tokens"], 16384);
        assert_eq!(row["thinking_budget_exhausted"], false);
        log.mark_thinking_budget_exhausted();
        let exhausted_row = log.record("tool_calls", false, t0 + Duration::from_millis(30));
        assert_eq!(exhausted_row["thinking_budget_exhausted"], true);
        assert_eq!(row["messages"], 5);
        assert_eq!(row["tools"], 14);
        assert_eq!(row["enable_thinking"], true);
        assert_eq!(row["sampling"]["temperature"], 1.0);
        assert_eq!(row["sampling"]["top_p"], 0.95);
        assert_eq!(row["sampling"]["top_k"], 20);
        assert_eq!(row["sampling"]["min_p"], 0.05);
        assert_eq!(row["sampling"]["repetition_penalty"], 1.1);
        assert_eq!(row["sampling"]["presence_penalty"], 0.5);
        assert_eq!(row["sampling"]["frequency_penalty"], -0.2);
        assert_eq!(row["sampling"]["seed"], 42);
        assert_eq!(row["output_tokens"], 3);
        assert_eq!(row["reasoning_tokens"], 2);
        assert_eq!(row["tool_calls"], 1);
    }

    #[test]
    fn cascade_route_record_mirrors_routing_headers() {
        use crate::cascade_router::policy::{RouteTarget, RoutingBasis, RoutingDecision};
        let decision = RoutingDecision {
            target: RouteTarget::Local,
            reasoning_effort: "medium".into(),
            basis: RoutingBasis::CascadeLocal,
            latency_ms: 5.14159,
            intake_tier: Some("CLOUD"),
            intake_confidence: Some(0.8123456),
        };
        let row = cascade_route_record(
            "chat",
            "ornith-1.5-35b-a3b-router",
            &decision,
            "tool_result",
            2,
            5,
            91234,
            true,
            false,
            true,
            Some("pfx:abc"),
            None,
            false,
        );
        assert_eq!(row["event"], "cascade.route");
        assert_eq!(row["level"], "info");
        assert_eq!(row["api"], "chat");
        assert_eq!(row["target"], "local");
        assert!(row["cloud_model"].is_null());
        assert_eq!(row["basis"], "cascade_local");
        assert_eq!(row["intake_tier"], "CLOUD");
        assert_eq!(row["intake_confidence"], 0.8123);
        assert_eq!(row["turn_event"], "tool_result");
        assert_eq!(row["turn_count"], 2);
        assert_eq!(row["prompt_chars"], 91234);
        assert_eq!(row["has_tools"], true);
        assert_eq!(row["warm_local_kv"], true);
        assert_eq!(row["session_key"], "pfx:abc");
        assert_eq!(row["router_latency_ms"], 5.14);
        assert!(row["upstream_status"].is_null());

        // Upstream 400s surface as warnings, transport errors (or 5xx) as errors.
        let warn = cascade_route_record(
            "chat",
            "m",
            &decision,
            "tool_result",
            1,
            1,
            10,
            false,
            false,
            false,
            None,
            Some(400),
            false,
        );
        assert_eq!(warn["level"], "warn");
        assert_eq!(warn["upstream_status"], 400);
        let err = cascade_route_record(
            "chat",
            "m",
            &decision,
            "tool_result",
            1,
            1,
            10,
            false,
            false,
            false,
            None,
            Some(400),
            true,
        );
        assert_eq!(err["level"], "error");
    }

    #[test]
    fn image_turn_log_records_shape_completion_and_duration() {
        let mut log = ImageTurnLog::new(
            "img-0123456789abcdef".into(),
            "images_edits",
            "Qwen-Image-2.1-Turbo-W4A16-HGPTQ".into(),
            2,
            1,
            None,
            None,
            8,
            1.0,
            true,
        );
        log.image_completed(1024, 1024);
        let partial = log.record("cancelled", log.start + Duration::from_millis(500));
        assert_eq!(partial["event"], "inference.image_end");
        assert_eq!(partial["level"], "info");
        assert_eq!(partial["api"], "images_edits");
        assert_eq!(partial["finish_reason"], "cancelled");
        assert_eq!(partial["images_requested"], 2);
        assert_eq!(partial["images_completed"], 1);
        assert_eq!(partial["condition_images"], 1);
        assert_eq!(partial["width"], 1024);
        assert_eq!(partial["height"], 1024);
        assert_eq!(partial["steps"], 8);
        assert_eq!(partial["guidance_scale"], 1.0);
        assert_eq!(partial["rgba"], true);
        assert_eq!(partial["duration_ms"], 500.0);

        let err_row = log.record("error", log.start + Duration::from_millis(600));
        assert_eq!(err_row["level"], "error");
        assert_eq!(err_row["finish_reason"], "error");
        log.finished = true;
    }
}
