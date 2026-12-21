//! Axum owns transport; only EngineWorker's OS thread owns CUDA objects.
use super::request_log::TurnLog;
use crate::{
    engine_worker::{EngineWorker, GenerationEvent, GenerationStream, WorkerError},
    model::Qwen3_5Engine,
    parser::{OutputParser, SamplingOverrides, SamplingParams, StepLogprobs, StreamParseDelta},
    scheduler::SchedulerConfig,
};
use axum::{
    Json, Router,
    body::to_bytes,
    extract::{Path, Request, State},
    http::StatusCode,
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio_stream::{Stream, StreamExt};

const BODY_LIMIT: usize = 32 * 1024 * 1024;
const BODY_TIMEOUT: Duration = Duration::from_secs(10);

/// Loader closure for a single in-process DP LLM/Decision replica.
pub type DpEngineLoader = Box<
    dyn FnOnce(usize, Arc<crate::dp_router::DpPrefixDirectory>) -> Result<Qwen3_5Engine, String>
        + Send,
>;

pub struct OpenAiServerState {
    pub model_name: String,
    api_key: Option<crate::api_auth::ApiKey>,
    webui: bool,
    pub default_reasoning_effort: Option<String>,
    pub default_reasoning_budget: Option<usize>,
    pub default_reasoning_budget_message: Option<String>,
    pub reasoning_effort_budget: bool,
    randomize_sampling_seed: bool,
    max_num_seqs: usize,
    pub worker: EngineWorker,
    extra_workers: Vec<EngineWorker>,
    dp_router: Arc<crate::dp_router::DpRouterCore>,
    dp_prefix_pool: Option<Arc<crate::dp_prefix_pool::SharedDpPrefixPool>>,
    pub cascade_router: Option<Arc<crate::cascade_router::CascadeRouter>>,
    pub metrics: Arc<crate::telemetry::Telemetry>,
    pub metrics_history: Arc<MetricsHistory>,
    next_request_id: AtomicU64,
    pub allow_remote_images: bool,
    pub response_store: crate::responses_api::ResponseStore,
    constraint_factory: Option<crate::constraints::ConstraintFactory>,
    decoded_vocab: Vec<std::sync::OnceLock<Box<str>>>,
    pub(super) preprocessing: Arc<Semaphore>,
    pub(super) admission: Arc<Semaphore>,
}
impl OpenAiServerState {
    pub fn new(model_name: String, engine: Qwen3_5Engine) -> Arc<Self> {
        Self::with_image_policy(model_name, engine, false)
    }
    pub fn with_image_policy(
        model_name: String,
        engine: Qwen3_5Engine,
        allow_remote_images: bool,
    ) -> Arc<Self> {
        Self::with_worker(
            model_name,
            EngineWorker::start(engine, SchedulerConfig::default()),
            allow_remote_images,
        )
    }
    pub fn from_loader(
        model_name: String,
        allow_remote_images: bool,
        loader: impl FnOnce() -> Result<Qwen3_5Engine, String> + Send + 'static,
    ) -> Result<Arc<Self>, String> {
        Self::from_loader_with_options(
            model_name,
            allow_remote_images,
            super::ServeOptions::default(),
            loader,
        )
    }
    pub fn from_loader_with_options(
        model_name: String,
        allow_remote_images: bool,
        options: super::ServeOptions,
        loader: impl FnOnce() -> Result<Qwen3_5Engine, String> + Send + 'static,
    ) -> Result<Arc<Self>, String> {
        Self::from_loaders_with_options(
            model_name,
            allow_remote_images,
            options,
            vec![Box::new(move |_dp_rank, _dir| loader())],
        )
    }

    /// Loads `loaders.len()` (`>= 1`) independent data-parallel engine replicas in parallel
    /// and attaches a shared [`crate::dp_router::DpPrefixDirectory`] observer to each replica's
    /// `MambaRadixCache` when `dp > 1`.
    pub fn from_loaders_with_options(
        model_name: String,
        allow_remote_images: bool,
        options: super::ServeOptions,
        loaders: Vec<DpEngineLoader>,
    ) -> Result<Arc<Self>, String> {
        options.validate()?;
        if loaders.is_empty() {
            return Err("from_loaders_with_options requires at least one loader".to_owned());
        }
        let dp_size = loaders.len();
        let shared_l2_pool = if dp_size > 1 {
            crate::dp_prefix_pool::SharedDpPrefixPool::auto_sized(16)
        } else {
            None
        };
        let dp_router = crate::dp_router::DpRouterCore::with_l2_pool(
            dp_size,
            options.dp_routing,
            shared_l2_pool.clone(),
        );
        let config = SchedulerConfig {
            max_num_seqs: options.max_num_seqs,
            ..SchedulerConfig::default()
        };
        let track_dp1_prefixes = options.cascade_router.is_some();
        let mut workers = if dp_size == 1 {
            let loader = loaders.into_iter().next().unwrap();
            let dir = Arc::clone(&dp_router.prefix_dir);
            let mut w = EngineWorker::from_loader(
                move || {
                    let mut engine = loader(0, Arc::clone(&dir))?;
                    if track_dp1_prefixes {
                        engine.radix.set_dp_prefix_observer(0, dir);
                    }
                    Ok(engine)
                },
                config,
            )?;
            w.set_max_model_len(options.max_model_len)?;
            vec![w]
        } else {
            let max_model_len = options.max_model_len;
            if let Some(pool) = &shared_l2_pool {
                eprintln!(
                    "[warp34] DP shared L2 host-RAM prefix pool enabled ({:.2} GiB cap across {dp_size} replicas)",
                    pool.max_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
            let results: Vec<Result<EngineWorker, String>> = std::thread::scope(|s| {
                let handles: Vec<_> = loaders
                    .into_iter()
                    .enumerate()
                    .map(|(dp_rank, loader)| {
                        let cfg = config;
                        let dir = Arc::clone(&dp_router.prefix_dir);
                        let pool = shared_l2_pool.clone();
                        s.spawn(move || {
                            let mut w = EngineWorker::from_loader(
                                move || {
                                    let mut engine = loader(dp_rank, Arc::clone(&dir))?;
                                    engine.radix.set_dp_prefix_observer(dp_rank, dir);
                                    if let Some(pool) = pool {
                                        engine.set_dp_prefix_pool(dp_rank, pool);
                                    }
                                    Ok(engine)
                                },
                                cfg,
                            )?;
                            w.set_max_model_len(max_model_len)?;
                            Ok(w)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err("DP replica loader thread panicked".to_owned()))
                    })
                    .collect()
            });
            let mut ok_workers = Vec::with_capacity(dp_size);
            let mut first_err: Option<String> = None;
            for res in results {
                match res {
                    Ok(w) => ok_workers.push(w),
                    Err(e) if first_err.is_none() => first_err = Some(e),
                    Err(_) => {}
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
            ok_workers
        };
        let primary = workers.remove(0);
        let mut state = Self::with_workers(
            model_name,
            primary,
            workers,
            dp_router,
            allow_remote_images,
            options.sampling_overrides,
        );
        // This newly created state has not been shared with any request handler.
        let unshared = Arc::get_mut(&mut state).expect("unshared server state");
        unshared.api_key = options.api_key;
        unshared.webui = options.webui;
        unshared.default_reasoning_effort = options.reasoning_effort;
        unshared.default_reasoning_budget = options.reasoning_budget;
        unshared.default_reasoning_budget_message = options.reasoning_budget_message;
        unshared.reasoning_effort_budget = options.reasoning_effort_budget;
        unshared.max_num_seqs = options.max_num_seqs;
        unshared.dp_prefix_pool = shared_l2_pool;
        unshared.cascade_router = options.cascade_router;
        Ok(state)
    }

    fn with_worker(
        model_name: String,
        worker: EngineWorker,
        allow_remote_images: bool,
    ) -> Arc<Self> {
        let dp_router =
            crate::dp_router::DpRouterCore::new(1, crate::dp_router::DpRoutingPolicy::Prefix);
        Self::with_workers(
            model_name,
            worker,
            Vec::new(),
            dp_router,
            allow_remote_images,
            SamplingOverrides::default(),
        )
    }

    fn with_workers(
        model_name: String,
        mut worker: EngineWorker,
        mut extra_workers: Vec<EngineWorker>,
        dp_router: Arc<crate::dp_router::DpRouterCore>,
        allow_remote_images: bool,
        sampling_overrides: SamplingOverrides,
    ) -> Arc<Self> {
        for w in std::iter::once(&mut worker).chain(&mut extra_workers) {
            sampling_overrides.apply_to(&mut w.default_sampling_params);
        }
        let dp_size = 1 + extra_workers.len();
        let constraint_factory = worker.tokenizer.as_ref().and_then(|t| {
            let eos: Vec<u32> = worker
                .eos_token_ids
                .iter()
                .filter_map(|&id| u32::try_from(id).ok())
                .filter(|&id| t.id_to_token(id).is_some())
                .collect();
            match crate::constraints::ConstraintFactory::new(t, worker.vocab_size, &eos) {
                Ok(factory) => Some(factory.with_muse_glimmer(
                    worker.model_family == crate::loader::ModelFamily::MuseGlimmer,
                )),
                Err(err) => {
                    eprintln!("warning: structured output constraints disabled: {err}");
                    None
                }
            }
        });
        let decoded_vocab = if worker.tokenizer.is_some() {
            (0..worker.vocab_size)
                .map(|_| std::sync::OnceLock::new())
                .collect()
        } else {
            Vec::new()
        };
        let metrics = worker.stats.telemetry.clone();
        metrics.set_model(model_name.clone());
        for w in &extra_workers {
            w.stats.telemetry.set_model(model_name.clone());
        }
        Arc::new(Self {
            model_name,
            api_key: None,
            webui: true,
            default_reasoning_effort: None,
            default_reasoning_budget: None,
            default_reasoning_budget_message: None,
            reasoning_effort_budget: true,
            randomize_sampling_seed: sampling_overrides.seed.is_none(),
            max_num_seqs: SchedulerConfig::default().max_num_seqs,
            worker,
            extra_workers,
            dp_router,
            dp_prefix_pool: None,
            cascade_router: None,
            allow_remote_images,
            response_store: crate::responses_api::ResponseStore::default(),
            constraint_factory,
            decoded_vocab,
            metrics,
            metrics_history: Arc::new(MetricsHistory::new()),
            next_request_id: AtomicU64::new(0),
            preprocessing: Arc::new(Semaphore::new(32 * dp_size)),
            admission: Arc::new(Semaphore::new(32 * dp_size)),
        })
    }

    #[inline]
    pub fn dp_size(&self) -> usize {
        1 + self.extra_workers.len()
    }

    #[inline]
    pub fn worker_at(&self, dp_rank: usize) -> &EngineWorker {
        if dp_rank == 0 {
            &self.worker
        } else {
            &self.extra_workers[dp_rank - 1]
        }
    }

    pub fn all_workers(&self) -> impl Iterator<Item = &EngineWorker> {
        std::iter::once(&self.worker).chain(self.extra_workers.iter())
    }

    pub fn snapshot_metrics(&self) -> crate::telemetry::Snapshot {
        if self.extra_workers.is_empty() {
            return self.metrics.snapshot();
        }
        let snaps: Vec<crate::telemetry::Snapshot> = self
            .all_workers()
            .map(|w| {
                let mut snap = w.stats.telemetry.snapshot();
                if w.is_panicked() || w.is_stopping() {
                    snap.status = "unavailable";
                }
                snap
            })
            .collect();
        crate::telemetry::Snapshot::aggregate(&snaps)
    }

    /// Selects a DP worker using the configured [`crate::dp_router::DpRoutingPolicy`],
    /// returning `(dp_rank, worker, Option<InflightGuard>)`.
    ///
    /// Maximum serving context length across healthy DP workers (supporting heterogeneous VRAM).
    pub fn max_healthy_model_len(&self) -> usize {
        self.all_workers()
            .filter(|w| !w.is_panicked() && !w.is_stopping())
            .map(EngineWorker::max_model_len)
            .max()
            .unwrap_or_else(|| self.worker.max_model_len())
    }

    /// When `images` is non-empty and the model has a vision encoder, hashes the
    /// content-hashed multimodal radix key (`vision::compute_multimodal_radix_key`) so
    /// multi-turn VLM prompts match the exact keys stored in `MambaRadixCache`.
    pub(super) fn select_worker(
        &self,
        lora_id: i32,
        prompt_tokens: &[i32],
        images: &[crate::vision::PreprocessedImage],
        session_key: Option<&str>,
    ) -> Result<
        (
            usize,
            &EngineWorker,
            Option<crate::dp_router::InflightGuard>,
        ),
        WorkerError,
    > {
        self.select_worker_with_affinity(lora_id, prompt_tokens, images, session_key, None)
    }

    fn select_worker_with_affinity(
        &self,
        lora_id: i32,
        prompt_tokens: &[i32],
        images: &[crate::vision::PreprocessedImage],
        pin_session_key: Option<&str>,
        record_after_select_key: Option<&str>,
    ) -> Result<
        (
            usize,
            &EngineWorker,
            Option<crate::dp_router::InflightGuard>,
        ),
        WorkerError,
    > {
        let mm_key = if !images.is_empty()
            && let Some(vcfg) = self.worker.vision_config.as_ref()
        {
            Some(crate::vision::compute_multimodal_radix_key(
                prompt_tokens,
                images,
                vcfg.image_token_id,
                vcfg.spatial_merge_size,
            ))
        } else {
            None
        };
        let routing_tokens = mm_key.as_deref().unwrap_or(prompt_tokens);
        if self.extra_workers.is_empty() {
            if self.cascade_router.is_some()
                && let Some(k) = pin_session_key.or(record_after_select_key)
            {
                let prefix_hash =
                    crate::dp_router::compute_last_prefix_hash(lora_id, routing_tokens);
                self.dp_router
                    .bind_session_with_prefix(k.to_string(), 0, prefix_hash);
            }
            return Ok((0, &self.worker, None));
        }
        let samples: Vec<crate::dp_router::WorkerLoadSample> = self
            .all_workers()
            .enumerate()
            .map(|(dp_rank, w)| {
                let panicked = w.is_panicked();
                if panicked {
                    self.dp_router.prefix_dir.clear_worker(dp_rank);
                }
                let snap = w.stats.telemetry.snapshot();
                let active_kv_util = if snap.pools.kv.capacity > 0 {
                    snap.pools.kv.active.unwrap_or(0) as f64 / snap.pools.kv.capacity as f64
                } else {
                    0.0
                };
                crate::dp_router::WorkerLoadSample {
                    healthy: !panicked && !w.is_stopping(),
                    active_requests: snap.requests.running as usize,
                    waiting_requests: snap.requests.waiting as usize,
                    router_inflight: 0,
                    router_inflight_prefill_tokens: 0,
                    max_num_seqs: self.max_num_seqs,
                    kv_token_capacity: w.max_model_len(),
                    active_kv_util,
                }
            })
            .collect();
        let Some((rank, guard)) =
            self.dp_router
                .select_and_acquire(samples, lora_id, routing_tokens, pin_session_key)
        else {
            return Err(WorkerError::worker_stopped(
                "all data-parallel workers are unavailable",
            ));
        };
        if pin_session_key.is_none()
            && let Some(k) = record_after_select_key
        {
            let prefix_hash = crate::dp_router::compute_last_prefix_hash(lora_id, routing_tokens);
            self.dp_router
                .bind_session_with_prefix(k.to_string(), rank, prefix_hash);
        }
        Ok((rank, self.worker_at(rank), Some(guard)))
    }

    pub(super) fn bind_session_to_worker_with_prompt(
        &self,
        session_key: String,
        dp_rank: usize,
        lora_id: i32,
        prompt_tokens: &[i32],
        images: &[crate::vision::PreprocessedImage],
    ) {
        if !self.extra_workers.is_empty() || self.cascade_router.is_some() {
            let mm_key = if !images.is_empty()
                && let Some(vcfg) = self.worker.vision_config.as_ref()
            {
                Some(crate::vision::compute_multimodal_radix_key(
                    prompt_tokens,
                    images,
                    vcfg.image_token_id,
                    vcfg.spatial_merge_size,
                ))
            } else {
                None
            };
            let routing_tokens = mm_key.as_deref().unwrap_or(prompt_tokens);
            let prefix_hash = crate::dp_router::compute_last_prefix_hash(lora_id, routing_tokens);
            self.dp_router
                .bind_session_with_prefix(session_key, dp_rank, prefix_hash);
        }
    }

    pub async fn shutdown_all(&self) -> Result<(), String> {
        let mut first_err: Option<String> = None;
        for w in self.all_workers() {
            if let Err(e) = w.shutdown().await
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Attach the cascade intake assessor: the loaded model's in-process decision readout
    /// (`/v1/decisions` semantics), so intake self-assessment runs internally with no HTTP and no
    /// extra model. A `Weak` self-reference avoids a state -> router -> assessor -> state cycle.
    pub fn attach_cascade_intake_assessor(self: &Arc<Self>) {
        let Some(router) = &self.cascade_router else {
            return;
        };
        let weak = Arc::downgrade(self);
        let assessor: crate::cascade_router::cascade::IntakeAssessor = Arc::new(move |body| {
            let weak = weak.clone();
            Box::pin(async move {
                let s = weak
                    .upgrade()
                    .ok_or_else(|| "server state dropped".to_string())?;
                // Mirror the `/v1/decisions` HTTP handler: normalize the adapter request
                // (context/decisions -> state/questions) before the in-process readout.
                let canonical = crate::decision::normalize_decisions_adapter_request(&body)
                    .map_err(|e| format!("intake request normalize: {}", e.message))?;
                super::decision_http::execute_systemone_json(&s, canonical)
                    .await
                    .map_err(|(status, json)| {
                        format!("intake decision readout {status}: {}", json.0)
                    })
            })
        });
        router.set_intake_assessor(assessor);
        // Full-context observation assessor: appends the observation prompt to the warm
        // conversation and reads a grammar-constrained LOCAL/CLOUD answer (radix KV reuse).
        // Used for both mid-chat user turns and in-flight tool-loop checks on OpenAI Chat ingress.
        let weak_context = Arc::downgrade(self);
        let context_assessor: crate::cascade_router::cascade::ContextAssessor =
            Arc::new(move |body, prompt, session_key| {
                let weak = weak_context.clone();
                Box::pin(async move {
                    let s = weak
                        .upgrade()
                        .ok_or_else(|| "server state dropped".to_string())?;
                    let label =
                        run_context_assessment(&s, &body, &prompt, session_key.as_deref()).await?;
                    Ok(json!({"answers": {"tier": {"type": "choice", "choice": label}}}))
                })
            });
        router.set_context_assessor(context_assessor);
    }

    pub fn resolve_request_lora(
        &self,
        req_model: Option<&str>,
        explicit_lora: Option<&str>,
    ) -> Result<(i32, String), String> {
        if let Some(lora_name) = explicit_lora.filter(|s| !s.is_empty()) {
            let id = self
                .worker
                .lora_registry
                .resolve_name(lora_name)
                .ok_or_else(|| format!("unknown LoRA adapter '{lora_name}'"))?;
            return Ok((id, lora_name.to_owned()));
        }
        if let Some(m) = req_model.filter(|s| !s.is_empty())
            && let Some(id) = self.worker.lora_registry.resolve_name(m)
        {
            return Ok((id, m.to_owned()));
        }
        Ok((crate::lora::BASE_MODEL_LORA_ID, self.model_name.clone()))
    }
}

pub(super) type ApiError = (StatusCode, Json<Value>);
pub(super) fn error(status: StatusCode, message: impl ToString) -> ApiError {
    let err_type = if status == StatusCode::TOO_MANY_REQUESTS {
        "rate_limit_error"
    } else if status.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    (
        status,
        Json(json!({"error":{"message":message.to_string(),"type":err_type}})),
    )
}
pub(super) fn worker_api_err(err: WorkerError) -> ApiError {
    let mut obj = serde_json::Map::from_iter([
        ("message".to_owned(), json!(err.to_string())),
        ("type".to_owned(), json!(err.openai_error_type())),
    ]);
    if let Some(code) = err.openai_error_code() {
        obj.insert("code".to_owned(), json!(code));
        obj.insert("param".to_owned(), Value::Null);
    }
    (err.http_status(), Json(json!({"error": obj})))
}
pub(super) fn bad(message: impl ToString) -> ApiError {
    error(StatusCode::BAD_REQUEST, message)
}
fn busy() -> ApiError {
    error(
        StatusCode::SERVICE_UNAVAILABLE,
        "server at capacity or shutting down",
    )
}

pub(super) fn admission_error(err: tokio::sync::TryAcquireError) -> ApiError {
    match err {
        tokio::sync::TryAcquireError::NoPermits => {
            worker_api_err(WorkerError::overload("server admission capacity exceeded"))
        }
        tokio::sync::TryAcquireError::Closed => {
            worker_api_err(WorkerError::worker_stopped("server shutting down"))
        }
    }
}

async fn health(State(s): State<Arc<OpenAiServerState>>) -> Response {
    let all_panicked = s.all_workers().all(|w| w.is_panicked());
    let all_stopping = s.admission.is_closed() || s.all_workers().all(|w| w.is_stopping());
    health_response(all_panicked, all_stopping)
}

fn health_response(panicked: bool, stopping: bool) -> Response {
    // Readiness is public. The worker logs diagnostics; never publish them here.
    if panicked {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status":"error"})),
        )
            .into_response();
    }
    if stopping {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status":"stopping"})),
        )
            .into_response();
    }
    Json(json!({"status":"ok"})).into_response()
}

pub fn router(state: Arc<OpenAiServerState>) -> Router {
    let app = Router::new()
        .route("/v1/models", get(models))
        .route("/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/chat/completions/input_tokens", post(chat_input_tokens))
        .route("/chat/completions/input_tokens", post(chat_input_tokens))
        .route("/v1/completions", post(completion))
        .route("/v1/responses", post(responses_create))
        .route("/v1/responses/input_tokens", post(responses_input_tokens))
        .route("/responses/input_tokens", post(responses_input_tokens))
        .route(
            "/v1/responses/{response_id}",
            get(responses_get).delete(responses_delete),
        )
        .route("/v1/responses/{response_id}/cancel", post(responses_cancel))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .route("/v1/systemone", post(systemone_decide))
        .route("/systemone", post(systemone_decide))
        .route("/v1/decisions", post(decisions_adapter))
        .route("/decisions", post(decisions_adapter))
        // Protect every inference, tokenization, model, and stored-response route,
        // including unversioned aliases, before reading bodies or fetching media.
        .route_layer(axum::middleware::from_fn_with_state(
            state.api_key.clone(),
            crate::api_auth::authenticate,
        ))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/api/metrics", get(metrics_json))
        .route("/api/metrics/history", get(metrics_history_json));
    // UI visibility is independent of API authentication and telemetry exposure.
    let app = if state.webui {
        app.merge(crate::dashboard::router())
    } else {
        app
    };
    app.layer(axum::middleware::from_fn_with_state(
        state.clone(),
        count_inference_responses,
    ))
    .fallback(|| async { error(StatusCode::NOT_FOUND, "not found") })
    .with_state(state)
}
async fn models(State(s): State<Arc<OpenAiServerState>>) -> Json<Value> {
    let max_model_len = s.max_healthy_model_len();
    // Advertise the union of de-facto ecosystem metadata so auto-probing clients
    // (vLLM-style `max_model_len`, OpenRouter-style `context_length`/`architecture`,
    // llama.cpp/llama-swap-style `meta.n_ctx`) all see the *actual fitted* serving
    // window and modalities, never the RoPE training maximum.
    let vision = s.worker.has_vision_weights;
    let base = json!({
        "object": "model",
        "owned_by": "warp34",
        "max_model_len": max_model_len,
        "context_length": max_model_len,
        "meta": { "n_ctx": max_model_len },
        "architecture": {
            "input_modalities": if vision { json!(["text", "image"]) } else { json!(["text"]) },
            "output_modalities": ["text"],
            "modality": if vision { "text+image->text" } else { "text->text" },
        },
    });
    let mut data = Vec::with_capacity(1 + s.worker.lora_registry.len());
    let mut entry = base.clone();
    entry["id"] = json!(s.model_name);
    data.push(entry);
    if let Some(router) = &s.cascade_router {
        let mut entry = base.clone();
        entry["id"] = json!(format!("{}-router", s.model_name));
        entry["policy"] = json!("cascade");
        entry["cloud_models"] = json!(router.cloud_model_names());
        // Spill targets may be text-only; advertising image here would invite
        // requests whose images the proxy silently rewrites to placeholders.
        if vision && !router.cloud_all_support_image() {
            entry["architecture"] = json!({
                "input_modalities": ["text"],
                "output_modalities": ["text"],
                "modality": "text->text",
            });
        }
        data.push(entry);
    }
    for lora in s.worker.lora_registry.entries() {
        let mut entry = base.clone();
        entry["id"] = json!(lora.name);
        entry["parent"] = json!(s.model_name);
        data.push(entry);
    }
    Json(json!({"object":"list","data":data}))
}
async fn metrics(State(s): State<Arc<OpenAiServerState>>) -> impl IntoResponse {
    let mut body = s.snapshot_metrics().prometheus();
    if let Some(pool) = &s.dp_prefix_pool {
        use std::fmt::Write as _;
        let st = pool.stats();
        let _ = writeln!(
            body,
            "# HELP warp34_dp_l2_pool_entries Entries in the shared cross-replica DP L2 host-RAM prefix pool\n\
             # TYPE warp34_dp_l2_pool_entries gauge\n\
             warp34_dp_l2_pool_entries {}\n\
             # HELP warp34_dp_l2_pool_used_bytes Host RAM bytes used by the shared DP L2 prefix pool\n\
             # TYPE warp34_dp_l2_pool_used_bytes gauge\n\
             warp34_dp_l2_pool_used_bytes {}\n\
             # HELP warp34_dp_l2_pool_publishes_total Total prefixes published to the shared DP L2 prefix pool\n\
             # TYPE warp34_dp_l2_pool_publishes_total counter\n\
             warp34_dp_l2_pool_publishes_total {}\n\
             # HELP warp34_dp_l2_pool_hits_total Total cross-replica L2 prefix hydrations\n\
             # TYPE warp34_dp_l2_pool_hits_total counter\n\
             warp34_dp_l2_pool_hits_total {}\n\
             # HELP warp34_dp_l2_pool_hydrated_tokens_total Total prompt tokens hydrated across DP replicas from L2\n\
             # TYPE warp34_dp_l2_pool_hydrated_tokens_total counter\n\
             warp34_dp_l2_pool_hydrated_tokens_total {}",
            st.entries, st.used_bytes, st.publishes, st.hits, st.hydrated_tokens
        );
    }
    if let Some(router) = &s.cascade_router {
        use std::fmt::Write as _;
        let rm = router.metrics().snapshot();
        let _ = writeln!(
            body,
            "# HELP warp34_cascade_router_requests_total Total requests routed by the cascade router\n\
             # TYPE warp34_cascade_router_requests_total counter\n\
             warp34_cascade_router_requests_total {}\n\
             # HELP warp34_cascade_router_local_total Requests routed locally by the cascade router\n\
             # TYPE warp34_cascade_router_local_total counter\n\
             warp34_cascade_router_local_total {}\n\
             # HELP warp34_cascade_router_cloud_total Requests spilled to cloud by the cascade router\n\
             # TYPE warp34_cascade_router_cloud_total counter\n\
             warp34_cascade_router_cloud_total {}\n\
             # HELP warp34_cascade_router_intake_cloud_total Requests sent to cloud by intake tier assessment\n\
             # TYPE warp34_cascade_router_intake_cloud_total counter\n\
             warp34_cascade_router_intake_cloud_total {}\n\
             # HELP warp34_cascade_router_reassess_cloud_total Requests escalated to cloud by periodic difficulty re-assessment\n\
             # TYPE warp34_cascade_router_reassess_cloud_total counter\n\
             warp34_cascade_router_reassess_cloud_total {}\n\
             # HELP warp34_cascade_router_latency_ms_mean Mean cascade routing latency in milliseconds\n\
             # TYPE warp34_cascade_router_latency_ms_mean gauge\n\
             warp34_cascade_router_latency_ms_mean {:.3}\n\
             # HELP warp34_cascade_router_effort_total Requests by cascade-selected reasoning effort\n\
             # TYPE warp34_cascade_router_effort_total counter\n\
             warp34_cascade_router_effort_total{{effort=\"none\"}} {}\n\
             warp34_cascade_router_effort_total{{effort=\"low\"}} {}\n\
             warp34_cascade_router_effort_total{{effort=\"medium\"}} {}\n\
             warp34_cascade_router_effort_total{{effort=\"high\"}} {}\n\
             # HELP warp34_cascade_router_fallbacks_total Router fail-open fallbacks to local\n\
             # TYPE warp34_cascade_router_fallbacks_total counter\n\
             warp34_cascade_router_fallbacks_total {}\n\
             # HELP warp34_cascade_router_cloud_errors_total Upstream cloud proxy errors\n\
             # TYPE warp34_cascade_router_cloud_errors_total counter\n\
             warp34_cascade_router_cloud_errors_total {}",
            rm.total_requests,
            rm.local_requests,
            rm.cloud_requests,
            rm.intake_cloud_requests,
            rm.reassess_cloud_requests,
            rm.mean_router_latency_ms,
            rm.effort_none,
            rm.effort_low,
            rm.effort_medium,
            rm.effort_high,
            rm.router_fallbacks,
            rm.cloud_upstream_errors,
        );
    }
    (
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4",
        )],
        body,
    )
}
/// Server-side ring buffer of recent `/api/metrics` snapshots, sampled every 2s for a 5-minute
/// window (151 slots, matching the dashboard's `MAX_SAMPLES`). Lets the dashboard backfill the
/// full chart window on load, on return from a background tab, or after a refresh — the server,
/// not the tab, is the source of truth for history (issue #30).
pub struct MetricsHistory {
    inner: std::sync::Mutex<MetricsHistoryInner>,
}
struct MetricsHistoryInner {
    samples: std::collections::VecDeque<Value>,
    /// Pre-serialized JSON array, refreshed on each sample so the unauthenticated endpoint serves
    /// a cached string instead of re-cloning and re-serializing every snapshot tree per request.
    serialized: String,
}
impl MetricsHistory {
    /// 5 minutes at a 2s cadence, 1:1 with the dashboard chart window.
    const CAPACITY: usize = 151;
    fn new() -> Self {
        Self {
            inner: std::sync::Mutex::new(MetricsHistoryInner {
                samples: std::collections::VecDeque::new(),
                serialized: "[]".to_string(),
            }),
        }
    }
    fn push(&self, sample: Value) {
        let mut inner = self.inner.lock().unwrap();
        if inner.samples.len() >= Self::CAPACITY {
            inner.samples.pop_front();
        }
        inner.samples.push_back(sample);
        inner.serialized =
            serde_json::to_string(&inner.samples).unwrap_or_else(|_| "[]".to_string());
    }
    fn serialized(&self) -> String {
        self.inner.lock().unwrap().serialized.clone()
    }
}

/// The full `/api/metrics` payload: the telemetry snapshot plus cascade-router metrics when a
/// router is attached. Shared by the live endpoint and the history sampler so they never drift.
fn metrics_snapshot_json(s: &OpenAiServerState) -> Value {
    let mut val = serde_json::to_value(s.snapshot_metrics()).unwrap_or_else(|_| json!({}));
    if let Some(router) = &s.cascade_router
        && let Some(obj) = val.as_object_mut()
    {
        obj.insert(
            "cascade_router".to_string(),
            serde_json::to_value(router.metrics().snapshot()).unwrap_or(Value::Null),
        );
    }
    val
}

async fn metrics_json(State(s): State<Arc<OpenAiServerState>>) -> impl IntoResponse {
    (
        [(axum::http::header::CACHE_CONTROL, "no-store")],
        Json(metrics_snapshot_json(&s)),
    )
}

async fn metrics_history_json(State(s): State<Arc<OpenAiServerState>>) -> impl IntoResponse {
    (
        [
            (axum::http::header::CACHE_CONTROL, "no-store"),
            (axum::http::header::CONTENT_TYPE, "application/json"),
        ],
        s.metrics_history.serialized(),
    )
}
fn is_inference_endpoint(method: &axum::http::Method, path: &str) -> bool {
    *method == axum::http::Method::POST
        && matches!(
            path,
            "/v1/chat/completions"
                | "/v1/completions"
                | "/v1/responses"
                | "/v1/messages"
                | "/v1/systemone"
                | "/systemone"
                | "/v1/decisions"
                | "/decisions"
        )
}
async fn count_inference_responses(
    State(s): State<Arc<OpenAiServerState>>,
    request: Request,
    next: axum::middleware::Next,
) -> Response {
    let endpoint = is_inference_endpoint(request.method(), request.uri().path())
        .then(|| request.uri().path().to_owned());
    let response = next.run(request).await;
    if let Some(endpoint) = endpoint {
        let status = response.status();
        s.metrics.http_response(status.as_u16());
        if status.is_client_error() || status.is_server_error() {
            super::request_log::http_error(&endpoint, status.as_u16());
        }
    }
    response
}
pub(super) async fn read_json(state: &OpenAiServerState, req: Request) -> Result<Value, ApiError> {
    read_json_with_len(state, req).await.map(|(v, _)| v)
}
async fn read_json_with_len(
    state: &OpenAiServerState,
    req: Request,
) -> Result<(Value, usize), ApiError> {
    let bytes = tokio::time::timeout(BODY_TIMEOUT, to_bytes(req.into_body(), BODY_LIMIT))
        .await
        .map_err(|_| {
            error(
                StatusCode::REQUEST_TIMEOUT,
                "request body deadline exceeded",
            )
        })?
        .map_err(|e| error(StatusCode::PAYLOAD_TOO_LARGE, e))?;
    let len = bytes.len();
    if len <= 16 * 1024 {
        return serde_json::from_slice(&bytes)
            .map(|v| (v, len))
            .map_err(bad);
    }
    cpu(state, move || {
        serde_json::from_slice(&bytes)
            .map(|v| (v, len))
            .map_err(|e| e.to_string())
    })
    .await
}
pub(super) async fn cpu<T: Send + 'static>(
    state: &OpenAiServerState,
    f: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, ApiError> {
    cpu_with(state, f, bad).await
}
async fn cpu_with<T: Send + 'static, E: Send + 'static>(
    state: &OpenAiServerState,
    f: impl FnOnce() -> Result<T, E> + Send + 'static,
    map_err: impl FnOnce(E) -> ApiError,
) -> Result<T, ApiError> {
    let permit = state
        .preprocessing
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| busy())?;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        f()
    })
    .await
    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, e))?
    .map_err(map_err)
}
async fn tokenize(
    State(s): State<Arc<OpenAiServerState>>,
    req: Request,
) -> Result<Json<Value>, ApiError> {
    let _admission = s
        .admission
        .clone()
        .try_acquire_owned()
        .map_err(admission_error)?;
    let body = read_json(&s, req).await?;
    if s.worker.tokenizer.is_none() {
        return Err(bad("tokenizer unavailable"));
    }
    let s_tok = s.clone();
    cpu(&s, move || {
        let tokenizer = s_tok
            .worker
            .tokenizer
            .as_ref()
            .ok_or("tokenizer unavailable")?;
        let text = body
            .get("prompt")
            .or_else(|| body.get("text"))
            .and_then(Value::as_str)
            .ok_or("missing prompt")?;
        let encoded = tokenizer.encode(text, false).map_err(|e| e.to_string())?;
        Ok(Json(
            json!({"tokens":encoded.get_ids(),"count":encoded.len()}),
        ))
    })
    .await
}
async fn detokenize(
    State(s): State<Arc<OpenAiServerState>>,
    req: Request,
) -> Result<Json<Value>, ApiError> {
    let _admission = s
        .admission
        .clone()
        .try_acquire_owned()
        .map_err(admission_error)?;
    let body = read_json(&s, req).await?;
    if s.worker.tokenizer.is_none() {
        return Err(bad("tokenizer unavailable"));
    }
    let s_tok = s.clone();
    cpu(&s, move || {
        let tokenizer = s_tok
            .worker
            .tokenizer
            .as_ref()
            .ok_or("tokenizer unavailable")?;
        let ids: Vec<u32> =
            serde_json::from_value(body.get("tokens").cloned().ok_or("missing tokens")?)
                .map_err(|e| e.to_string())?;
        if ids.iter().any(|&id| tokenizer.id_to_token(id).is_none()) {
            return Err("invalid token id".into());
        }
        let text = tokenizer.decode(&ids, false).map_err(|e| e.to_string())?;
        Ok(Json(json!({"text":text})))
    })
    .await
}
async fn chat(State(s): State<Arc<OpenAiServerState>>, req: Request) -> Result<Response, ApiError> {
    generate(s, req, true).await
}
async fn completion(
    State(s): State<Arc<OpenAiServerState>>,
    req: Request,
) -> Result<Response, ApiError> {
    generate(s, req, false).await
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PrepareMode {
    Generate,
    CountTokens,
}

#[cfg_attr(test, derive(Debug))]
enum PrepareError {
    BadRequest(String),
    ContextLengthExceeded {
        prompt_tokens: usize,
        max_model_len: usize,
        param: &'static str,
    },
}

impl From<String> for PrepareError {
    fn from(msg: String) -> Self {
        Self::BadRequest(msg)
    }
}

impl From<&str> for PrepareError {
    fn from(msg: &str) -> Self {
        Self::BadRequest(msg.to_owned())
    }
}

fn clamp_max_tokens_for_worker(
    max_tokens: usize,
    prompt_len: usize,
    worker_max_len: usize,
    param: &'static str,
) -> Result<usize, PrepareError> {
    if prompt_len >= worker_max_len {
        return Err(PrepareError::ContextLengthExceeded {
            prompt_tokens: prompt_len,
            max_model_len: worker_max_len,
            param,
        });
    }
    Ok(max_tokens.min(worker_max_len - prompt_len))
}

fn prepare_openai_err(err: PrepareError) -> ApiError {
    match err {
        PrepareError::BadRequest(msg) => bad(msg),
        PrepareError::ContextLengthExceeded {
            prompt_tokens,
            max_model_len,
            param,
        } => (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": format!(
                        "This model's maximum context length is {max_model_len} tokens (serving context limit). However, your prompt contains {prompt_tokens} input tokens, leaving no room for generation. Please reduce the length of the {param}."
                    ),
                    "type": "invalid_request_error",
                    "param": param,
                    "code": "context_length_exceeded",
                }
            })),
        ),
    }
}

fn prepare_responses_err(err: PrepareError) -> ApiError {
    match err {
        PrepareError::BadRequest(msg) => {
            responses_api_err(crate::responses_api::ResponsesApiError::bad_request(msg))
        }
        PrepareError::ContextLengthExceeded {
            prompt_tokens,
            max_model_len,
            ..
        } => responses_api_err(
            crate::responses_api::ResponsesApiError::context_length_exceeded(
                prompt_tokens,
                max_model_len,
            ),
        ),
    }
}

fn prepare_anthropic_err(err: PrepareError) -> ApiError {
    match err {
        PrepareError::BadRequest(msg) => anthropic_api_err(
            StatusCode::BAD_REQUEST,
            crate::anthropic_api::AnthropicApiError::bad_request(msg),
        ),
        PrepareError::ContextLengthExceeded {
            prompt_tokens,
            max_model_len,
            ..
        } => anthropic_api_err(
            StatusCode::BAD_REQUEST,
            crate::anthropic_api::AnthropicApiError::bad_request(format!(
                "prompt is too long: {prompt_tokens} tokens > {} maximum",
                max_model_len.saturating_sub(1)
            )),
        ),
    }
}

struct Prepared {
    explicit_max_tokens: Option<usize>,
    parser: OutputParser,
    prompt: Vec<i32>,
    images: Vec<crate::vision::PreprocessedImage>,
    params: SamplingParams,
    soft_output_budget: bool,
    constraint: Option<crate::parser::TokenBitmaskConstraint>,
    lora_id: i32,
    served_model: String,
    stream: bool,
    include_usage: bool,
    messages_count: Option<usize>,
    tools_count: Option<usize>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<String>,
}
impl Prepared {
    fn turn_log(&self, id: String, api: &'static str, context: usize) -> TurnLog {
        TurnLog::new(
            id,
            api,
            self.served_model.clone(),
            self.stream,
            self.prompt.len(),
            self.explicit_max_tokens,
            self.params.max_tokens,
            context,
        )
        .with_turn_metadata(
            self.messages_count,
            self.tools_count,
            self.enable_thinking,
            self.reasoning_effort.clone(),
            self.params.thinking_budget.as_ref().map(|b| b.budget),
            &self.params,
        )
    }
}

fn build_thinking_budget_config(
    s: &OpenAiServerState,
    request: &Value,
    tokenizer: &tokenizers::Tokenizer,
    per_request_effort: Option<&str>,
    resolved_effort: Option<&str>,
    max_tokens: usize,
    has_tools: bool,
) -> Result<Option<crate::parser::ThinkingBudgetConfig>, PrepareError> {
    let (budget_kind, budget_msg) = super::resolve_chat_reasoning_budget(
        request,
        s.default_reasoning_budget,
        s.default_reasoning_budget_message.as_deref(),
    )?;
    let budget_effort = resolved_effort.or_else(|| {
        s.worker
            .chat_template
            .requires_thinking()
            .then_some("xhigh")
    });
    let (effective_budget, is_effort_derived) = match budget_kind {
        super::ResolvedReasoningBudget::PerRequestExplicit(n) => (Some(n), false),
        super::ResolvedReasoningBudget::Unlimited => (None, false),
        super::ResolvedReasoningBudget::ServerDefault(_)
            if per_request_effort.is_some() && s.reasoning_effort_budget =>
        {
            (
                super::compute_effort_reasoning_budget(budget_effort, max_tokens),
                true,
            )
        }
        super::ResolvedReasoningBudget::ServerDefault(n) => (Some(n), false),
        super::ResolvedReasoningBudget::Default if s.reasoning_effort_budget => (
            super::compute_effort_reasoning_budget(budget_effort, max_tokens),
            true,
        ),
        super::ResolvedReasoningBudget::Default => (None, false),
    };
    let Some(mut budget) = effective_budget else {
        return Ok(None);
    };
    let enc = |text: &str| -> Result<Vec<i32>, String> {
        Ok(tokenizer
            .encode(text, false)
            .map_err(|e| e.to_string())?
            .get_ids()
            .iter()
            .map(|&id| id as i32)
            .collect())
    };
    let tag_ids = |tag: &str| -> Result<Vec<i32>, String> {
        if let Some(id) = tokenizer.token_to_id(tag) {
            Ok(vec![id as i32])
        } else {
            enc(tag)
        }
    };
    let (start_token_ids, end_token_ids, post_close_token_ids) = if s.worker.model_family
        == crate::loader::ModelFamily::MuseGlimmer
    {
        let Some(msg_id) = tokenizer.token_to_id("<|message|>") else {
            return if is_effort_derived {
                Ok(None)
            } else {
                Err(
                        "tokenizer missing <|message|> special token required for MuseGlimmer thinking budget"
                            .into(),
                    )
            };
        };
        let Some(eom_id) = tokenizer.token_to_id("<|eom|>") else {
            return if is_effort_derived {
                Ok(None)
            } else {
                Err(
                        "tokenizer missing <|eom|> special token required for MuseGlimmer thinking budget"
                            .into(),
                    )
            };
        };
        let mut start = enc("to=self")?;
        start.push(msg_id as i32);
        let mut to_user = enc("to=user")?;
        to_user.push(msg_id as i32);
        (start, vec![eom_id as i32], to_user)
    } else {
        (tag_ids("<think>")?, tag_ids("</think>")?, Vec::new())
    };
    let explicit_custom_msg = budget_msg.is_some();
    let mut forced_token_ids = Vec::new();
    // Skip the default transition line when budget == 0 (immediate close) unless
    // the caller explicitly configured a custom message.
    let effective_msg = match budget_msg.as_deref() {
        Some(m) => m,
        None if budget == 0 => "",
        None => super::DEFAULT_REASONING_BUDGET_MESSAGE,
    };
    if !effective_msg.is_empty() {
        forced_token_ids.extend(enc(effective_msg)?);
    }
    // Stop forcing at `</think>` (Qwen) or `<|eom|>to=user<|message|>` (MuseGlimmer)
    // so structured outputs and tool grammars control byte 0 of the answer cleanly.
    forced_token_ids.extend_from_slice(&end_token_ids);
    forced_token_ids.extend_from_slice(&post_close_token_ids);
    if start_token_ids.is_empty() || end_token_ids.is_empty() || forced_token_ids.is_empty() {
        return Err(
            "tokenizer cannot encode reasoning boundary tags required for thinking budget".into(),
        );
    }
    // Reserve headroom for forced closing tokens + at least 1 answer token so
    // small `max_tokens` requests never truncate mid-transition before `</think>`.
    if budget
        .saturating_add(forced_token_ids.len())
        .saturating_add(1)
        > max_tokens
    {
        if is_effort_derived {
            if max_tokens > forced_token_ids.len() + 1 {
                budget = max_tokens - forced_token_ids.len() - 1;
            } else {
                forced_token_ids.clone_from(&end_token_ids);
                forced_token_ids.extend_from_slice(&post_close_token_ids);
                budget = max_tokens.saturating_sub(forced_token_ids.len() + 1);
            }
        } else if !explicit_custom_msg {
            forced_token_ids.clone_from(&end_token_ids);
            forced_token_ids.extend_from_slice(&post_close_token_ids);
        }
    }
    let mut extra_end_token_ids = Vec::new();
    if has_tools
        && s.worker.model_family != crate::loader::ModelFamily::MuseGlimmer
        && let Ok(tool_ids) = tag_ids("<tool_call>")
        && !tool_ids.is_empty()
    {
        extra_end_token_ids.push(tool_ids);
    }
    Ok(Some(crate::parser::ThinkingBudgetConfig {
        budget,
        start_token_ids,
        end_token_ids,
        forced_token_ids,
        extra_end_token_ids,
    }))
}

fn sanitize_muse_glimmer_messages(raw: &Value) -> Value {
    let mut raw_msgs = raw.clone();
    if let Some(arr) = raw_msgs.as_array_mut() {
        for m in arr {
            if let Some(parts) = m.get_mut("content").and_then(Value::as_array_mut) {
                for p in parts {
                    if p.get("type").and_then(Value::as_str) == Some("image_url") {
                        *p = serde_json::json!({"type": "image_url"});
                    }
                }
            }
        }
    }
    raw_msgs
}

fn expand_muse_glimmer_image_tokens(
    prompt: Vec<i32>,
    images: &[crate::vision::PreprocessedImage],
    vcfg: &crate::vision::VisionConfig,
) -> Result<Vec<i32>, String> {
    let image_tok = vcfg.image_token_id;
    let merge = vcfg.spatial_merge_size;
    let mut expanded = Vec::with_capacity(prompt.len() + images.len() * 64);
    let mut img_idx = 0usize;
    for &tok in &prompt {
        if tok == image_tok {
            let Some(img) = images.get(img_idx) else {
                return Err(format!(
                    "Muse Glimmer prompt emitted more image placeholders than provided images ({})",
                    images.len()
                ));
            };
            expanded.extend(std::iter::repeat_n(image_tok, img.num_merged_tokens(merge)));
            img_idx += 1;
        } else {
            expanded.push(tok);
        }
    }
    if img_idx != images.len() {
        return Err(format!(
            "Muse Glimmer prompt emitted {img_idx} image placeholder(s), expected {}",
            images.len()
        ));
    }
    Ok(expanded)
}

fn prepare(
    s: &OpenAiServerState,
    request: Value,
    chat: bool,
    mode: PrepareMode,
) -> Result<Prepared, PrepareError> {
    if !request.is_object() {
        return Err("request must be an object".into());
    }
    if request.get("n").is_some_and(|n| n.as_u64() != Some(1)) {
        return Err("only n=1 is supported".into());
    }
    let req_model = request.get("model").and_then(Value::as_str);
    let explicit_lora = request
        .get("lora")
        .or_else(|| request.get("adapter"))
        .and_then(Value::as_str);
    let (lora_id, served_model) = s.resolve_request_lora(req_model, explicit_lora)?;
    let explicit_max_tokens = match request
        .get("max_completion_tokens")
        .or_else(|| request.get("max_tokens"))
        .filter(|v| !v.is_null())
    {
        None => None,
        Some(n) => {
            let n = n
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("invalid max_tokens")?;
            if n == 0 {
                return Err("max_tokens must be positive".into());
            }
            Some(n)
        }
    };
    let initial_max_tokens = explicit_max_tokens.unwrap_or(super::MAX_OUTPUT_TOKENS);
    let mut params = if chat {
        super::native_sampling_params_with_defaults(
            &request,
            initial_max_tokens,
            &s.worker.default_sampling_params,
        )?
    } else {
        super::completion_sampling_params_with_defaults(
            &request,
            initial_max_tokens,
            &s.worker.default_sampling_params,
        )?
    };
    params.eos_token_ids.clone_from(&s.worker.eos_token_ids);
    if params
        .stop_token_ids
        .iter()
        .chain(params.logit_bias.keys())
        .any(|&id| id < 0 || id as usize >= s.worker.vocab_size)
    {
        return Err("stop_token_ids/logit_bias token outside model vocabulary".into());
    }
    let per_request_effort = if chat {
        super::request_explicit_reasoning_effort(&request)?
    } else {
        None
    };
    let (thinking, resolved_effort) = if chat {
        super::resolve_chat_reasoning_config_for_template(
            &request,
            s.default_reasoning_effort.as_deref(),
            s.worker.chat_template.requires_thinking(),
        )?
    } else {
        (false, None)
    };
    let (prompt, images, messages_count, tools_count, enable_thinking) = if chat {
        let (messages, images) = super::parse_openai_messages_with_vision_config(
            request.get("messages").ok_or("missing messages")?,
            s.allow_remote_images,
            &s.worker.vision_preprocessor,
            Some(s.worker.max_model_len()),
        )?;
        let mut template_kwargs = match request.get("chat_template_kwargs").filter(|v| !v.is_null())
        {
            None => serde_json::Map::new(),
            Some(v) => v
                .as_object()
                .cloned()
                .ok_or("chat_template_kwargs must be an object")?,
        };
        template_kwargs.insert("enable_thinking".into(), Value::Bool(thinking));
        // Keep the template's effort and thinking views in sync. A Qwen4 template
        // may key its think block on `reasoning_effort` alone: if a conflicting
        // effort was dropped (leaving none) the template would default to `high`
        // and render an *open* think block while the parser starts in content
        // state, leaking reasoning into `content`. Force `off` for Qwen4 templates
        // whenever thinking is resolved off and no effort survived.
        if let Some(ref effort) = resolved_effort {
            template_kwargs.insert("reasoning_effort".into(), Value::String(effort.clone()));
        } else if !thinking && s.worker.chat_template.is_qwen4() {
            template_kwargs.insert("reasoning_effort".into(), Value::String("off".into()));
        } else if !thinking && s.worker.model_family == crate::loader::ModelFamily::MuseGlimmer {
            // Muse Glimmer's template only accepts low/medium/high/xhigh and defaults to xhigh
            // when omitted; pin to the minimum supported effort when thinking is disabled.
            template_kwargs.insert("reasoning_effort".into(), Value::String("low".into()));
        } else {
            template_kwargs.remove("reasoning_effort");
        }
        // Render the tool definitions whenever present, except when tools are disabled
        // (tool_choice:none) with no output grammar. An active output grammar (the cascade
        // re-assessment's LOCAL/CLOUD choice) keeps the `# Tools` section rendered so the prompt
        // prefix matches the served turn (warm radix KV) while tool_choice:none lets the grammar win.
        let tools_disabled = request["tool_choice"] == "none"
            && request.get("structured_outputs").is_none()
            && request.get("response_format").is_none();
        let active_tools = request
            .get("tools")
            .filter(|v| !v.is_null() && !tools_disabled);
        let msg_cnt = messages.len();
        let tool_cnt = active_tools.and_then(Value::as_array).map_or(0, Vec::len);
        let mut rendered = if s.worker.vision_preprocessor.is_muse_glimmer && !images.is_empty() {
            // Muse Glimmer's chat_template escapes `<|` in string content, so pass structured
            // content parts (`image_url` stripped of payload) to emit unescaped `<|patch|>`
            // placeholders, which are expanded to per-image merged token counts after tokenization.
            let raw_msgs = sanitize_muse_glimmer_messages(&request["messages"]);
            s.worker
                .chat_template
                .render_value(raw_msgs, active_tools, true, &template_kwargs)?
        } else {
            s.worker
                .chat_template
                .render(&messages, active_tools, true, &template_kwargs)?
        };
        if s.worker.model_family == crate::loader::ModelFamily::MuseGlimmer
            && !thinking
            && rendered.trim_end().ends_with("<|start|>assistant")
        {
            // Muse Glimmer's generation prompt ends at `<|start|>assistant` and ignores
            // `enable_thinking: false`; open the `user` answer channel directly so no-thinking
            // requests and byte-0 grammars (e.g. `root ::= [ABCDEFGH]`) skip `to=self`.
            rendered.push_str(" to=user<|message|>");
        }
        let effective_thinking = if s.worker.model_family == crate::loader::ModelFamily::MuseGlimmer
        {
            thinking && !rendered.trim_end().ends_with("to=user<|message|>")
        } else {
            thinking && !rendered.trim_end().ends_with("</think>")
        };
        (
            rendered,
            images,
            Some(msg_cnt),
            Some(tool_cnt),
            Some(effective_thinking),
        )
    } else {
        (
            request
                .get("prompt")
                .and_then(Value::as_str)
                .ok_or("missing string prompt")?
                .to_owned(),
            Vec::new(),
            None,
            None,
            None,
        )
    };
    let thinking = enable_thinking.unwrap_or(false);
    params.enable_thinking = thinking;
    let tokenizer = s.worker.tokenizer.as_ref().ok_or("tokenizer unavailable")?;
    let mut prompt: Vec<i32> = tokenizer
        .encode(prompt, false)
        .map_err(|e| e.to_string())?
        .get_ids()
        .iter()
        .map(|&id| id as i32)
        .collect();
    if s.worker.vision_preprocessor.is_muse_glimmer
        && !images.is_empty()
        && let Some(vcfg) = s.worker.vision_config.as_ref()
    {
        prompt = expand_muse_glimmer_image_tokens(prompt, &images, vcfg)?;
    }
    if prompt.is_empty() {
        return Err("prompt must be nonempty".into());
    }
    let mut soft_output_budget = false;
    if mode == PrepareMode::Generate {
        let max_len = s.max_healthy_model_len();
        if prompt.len() >= max_len {
            return Err(PrepareError::ContextLengthExceeded {
                prompt_tokens: prompt.len(),
                max_model_len: max_len,
                param: if chat { "messages" } else { "prompt" },
            });
        }
        let remaining = max_len - prompt.len();
        const SOFT_CEILING_THRESHOLD_TOKENS: usize = 2048;
        let (resolved_max, soft) = match explicit_max_tokens {
            Some(n) => (
                n.min(remaining),
                n > remaining || (chat && !params.ignore_eos && n > SOFT_CEILING_THRESHOLD_TOKENS),
            ),
            None if chat => (remaining, true),
            None => (remaining.min(super::DEFAULT_COMPLETION_MAX_TOKENS), false),
        };
        params.max_tokens = resolved_max;
        soft_output_budget = soft;
        if params.min_tokens > params.max_tokens {
            return Err("min_tokens exceeds max_tokens".into());
        }
        if chat && thinking {
            params.thinking_budget = build_thinking_budget_config(
                s,
                &request,
                tokenizer,
                per_request_effort.as_deref(),
                resolved_effort.as_deref(),
                params.max_tokens,
                tools_count.unwrap_or(0) > 0,
            )?;
        }
    }
    let constraint = if mode == PrepareMode::Generate {
        match crate::request_constraints::RequestConstraint::parse(&request)? {
            Some(spec) => {
                let factory = s
                    .constraint_factory
                    .as_ref()
                    .ok_or("constraint tokenizer unavailable")?;
                let request_factory = factory.with_stop_tokens(&params.stop_token_ids)?;
                Some(spec.compile(&request_factory, thinking)?)
            }
            None => None,
        }
    } else {
        None
    };
    let stream = request
        .get("stream")
        .map_or(Ok(false), |v| v.as_bool().ok_or("invalid stream"))?;
    let include_usage = request
        .pointer("/stream_options/include_usage")
        .map_or(Ok(false), |v| v.as_bool().ok_or("invalid include_usage"))?;
    if mode == PrepareMode::Generate
        && s.randomize_sampling_seed
        && request.get("seed").is_none_or(Value::is_null)
    {
        // Keep generated seeds lossless through JSON clients such as JavaScript so
        // callers can replay the exact seed recorded in the turn log.
        params.seed = fastrand::u64(0..(1_u64 << 53));
    }
    Ok(Prepared {
        explicit_max_tokens,
        parser: OutputParser::with_tools(
            s.worker.model_family,
            thinking,
            &crate::request_constraints::parser_tools(&request)?,
        )?,
        prompt,
        images,
        params,
        soft_output_budget,
        constraint,
        lora_id,
        served_model,
        stream,
        include_usage,
        messages_count,
        tools_count,
        enable_thinking,
        reasoning_effort: resolved_effort,
    })
}
enum ArcRouteOutcome {
    Proxied(Response),
    Local {
        decision: Option<crate::cascade_router::policy::RoutingDecision>,
        metrics: Arc<crate::cascade_router::RouterMetrics>,
    },
}

/// Returns `true` when the request `"model"` targets the cascade router (`*-router`, `*/router`,
/// or a canonical router alias `router` / `auto`). Requests matching the
/// served `base_model` name itself (even if it happens to end in `-router`) or any non-router name
/// return `false` and run local-only.
pub(crate) fn is_cascade_router_model(model: &str, base_model: &str) -> bool {
    let m = model.trim().to_ascii_lowercase();
    let base = base_model.trim().to_ascii_lowercase();
    if !base.is_empty() && m == base {
        return false;
    }
    matches!(m.as_str(), "router" | "auto") || m.ends_with("-router") || m.ends_with("/router")
}

fn attach_cascade_headers(
    mut resp: Response,
    decision: Option<&crate::cascade_router::policy::RoutingDecision>,
) -> Response {
    if let Some(d) = decision {
        crate::cascade_router::apply_routing_headers(resp.headers_mut(), d);
    }
    resp
}

#[derive(Default)]
struct RequestSessionAffinity {
    /// Session key passed as `pinned_worker` affinity into `select_worker` (`None` on Turn-0
    /// derived `pfx:` keys so independent Turn-0 requests load-balance across DP replicas).
    pin_session_key: Option<String>,
    /// Derived Turn-0 `pfx:` key bound AFTER worker selection so Turn 1+ continuations can check
    /// `has_warm_local_kv` and route back to the worker holding Turn 0's KV+GDN checkpoint.
    record_after_select_key: Option<String>,
}

impl OpenAiServerState {
    #[allow(clippy::too_many_arguments)]
    async fn maybe_cascade_route(
        &self,
        protocol: crate::cascade_router::input::ApiProtocol,
        bypass_header: bool,
        explicit_session_key: Option<String>,
        force_local: bool,
        prior_chat_messages: Option<Vec<Value>>,
        anthropic_beta: Option<&str>,
        body: &mut Value,
    ) -> Result<(Option<ArcRouteOutcome>, RequestSessionAffinity), ApiError> {
        let passthrough = |pin_session_key| {
            Ok((
                None,
                RequestSessionAffinity {
                    pin_session_key,
                    record_after_select_key: None,
                },
            ))
        };
        let Some(router) = &self.cascade_router else {
            return passthrough(explicit_session_key);
        };
        if bypass_header {
            return passthrough(explicit_session_key);
        }
        // Only invoke the cascade when the caller targets a router model (`*-router` / `router` /
        // `auto`); requests for the base local model or a LoRA adapter run local-only.
        let Some(req_model) = body.get("model").and_then(Value::as_str) else {
            return passthrough(explicit_session_key);
        };
        if !is_cascade_router_model(req_model, &self.model_name)
            || self.worker.lora_registry.resolve_name(req_model).is_some()
        {
            return passthrough(explicit_session_key);
        }
        if body
            .get("adapter")
            .or_else(|| body.get("lora"))
            .and_then(Value::as_str)
            .is_some_and(|s| !s.trim().is_empty())
        {
            return passthrough(explicit_session_key);
        }

        // Serialize `body` once on the blocking pool (moving `body` in and back out with zero
        // `serde_json::Value::clone()`) and derive any fallback `pfx:` session key from the
        // already-serialized blocks. Clone the router model name first: the `body` borrow must
        // end before `std::mem::take(body)`.
        let log_model = req_model.to_string();
        let t0 = std::time::Instant::now();
        let taken_body = std::mem::take(body);
        let need_derived_session = explicit_session_key.is_none();
        let (restored_body, canonical, derived) = tokio::task::spawn_blocking(move || {
            let canonical = crate::cascade_router::input::serialize_request_with_prior_history(
                protocol,
                &taken_body,
                prior_chat_messages.as_deref(),
            );
            let derived = need_derived_session
                .then(|| {
                    crate::cascade_router::input::derive_prefix_session_key_from_serialized(
                        &canonical,
                    )
                })
                .flatten();
            (taken_body, canonical, derived)
        })
        .await
        .map_err(|e| {
            error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Cascade serialize join error: {e}"),
            )
        })?;
        *body = restored_body;

        // Content-free shape metadata for the `cascade.route` structured log line (extracted
        // before `canonical` moves into the router). `prompt_chars` is a length only, so no
        // request content ever reaches the logs.
        let api_str = match protocol {
            crate::cascade_router::input::ApiProtocol::OpenAiChat => "chat",
            crate::cascade_router::input::ApiProtocol::OpenAiResponses => "responses",
            crate::cascade_router::input::ApiProtocol::AnthropicMessages => "messages",
        };
        let turn_event_str = match canonical.event {
            crate::cascade_router::input::TurnEvent::TaskStart => "task_start",
            crate::cascade_router::input::TurnEvent::UserMessage => "user_message",
            crate::cascade_router::input::TurnEvent::ToolResult => "tool_result",
        };
        let log_turn_count = canonical.turn_count;
        let log_blocks = canonical.blocks.len();
        let log_prompt_chars: usize = canonical.blocks.iter().map(|b| b.content.len()).sum();
        let log_has_tools = canonical.has_tools;
        let log_has_images = canonical.has_images;

        let (warm_local_kv, affinity) = if let Some(k) = explicit_session_key {
            let warm = self.dp_router.has_warm_local_kv(&k);
            (
                warm,
                RequestSessionAffinity {
                    pin_session_key: Some(k),
                    record_after_select_key: None,
                },
            )
        } else if let Some((pfx_key, has_asst)) = derived {
            if has_asst {
                let warm = self.dp_router.has_warm_local_kv(&pfx_key);
                (
                    warm,
                    RequestSessionAffinity {
                        pin_session_key: Some(pfx_key),
                        record_after_select_key: None,
                    },
                )
            } else {
                (
                    false,
                    RequestSessionAffinity {
                        pin_session_key: None,
                        record_after_select_key: Some(pfx_key),
                    },
                )
            }
        } else {
            (false, RequestSessionAffinity::default())
        };

        let session_key = affinity
            .pin_session_key
            .as_deref()
            .or(affinity.record_after_select_key.as_deref());
        let decision = match router
            .route_serialized(protocol, canonical, body, !force_local, session_key, t0)
            .await
        {
            Ok(d) => d,
            Err(e) => {
                // Fail open to local inference on transient router errors so serving never breaks.
                router.metrics().record_fallback(t0.elapsed());
                eprintln!("[warp34-cascade] router fallback to local: {e}");
                if let Some(obj) = body.as_object_mut()
                    && let Some(m) = obj.get("model").and_then(Value::as_str)
                    && is_cascade_router_model(m, &self.model_name)
                {
                    obj.insert("model".to_string(), Value::String(self.model_name.clone()));
                }
                return Ok((
                    Some(ArcRouteOutcome::Local {
                        decision: None,
                        metrics: router.metrics_handle(),
                    }),
                    affinity,
                ));
            }
        };

        // Protocol-matched spillover: a cloud-bound decision forwards only when a cloud
        // endpoint speaks this request's ingress API. A cross-protocol pairing fail-fasts with
        // an ingress-shaped error instead of being translated or silently queued locally.
        if let crate::cascade_router::policy::RouteTarget::Cloud(cloud) = &decision.target
            && !crate::cascade_router::proxy::UpstreamProxy::is_routable(
                &cloud.endpoint,
                cloud.fallback_endpoint.as_ref(),
                protocol,
            )
        {
            let resp = crate::cascade_router::proxy::UpstreamProxy::unsupported_spillover(protocol);
            super::request_log::cascade_route(
                api_str,
                &log_model,
                &decision,
                turn_event_str,
                log_turn_count,
                log_blocks,
                log_prompt_chars,
                log_has_tools,
                log_has_images,
                warm_local_kv,
                session_key,
                None,
                false,
            );
            // Nothing was sent upstream: this is a local lockdown rejection, not a provider
            // failure. Keep it out of `cloud_upstream_errors` and out of the upstream-error
            // log stream (no upstream status/error flag) so dashboards don't read it as a 5xx.
            return Ok((Some(ArcRouteOutcome::Proxied(resp)), affinity));
        }

        if let crate::cascade_router::policy::RouteTarget::Cloud(cloud) = &decision.target
            && let Some(proxy) = router.proxy()
            && crate::cascade_router::proxy::UpstreamProxy::is_routable(
                &cloud.endpoint,
                cloud.fallback_endpoint.as_ref(),
                protocol,
            )
        {
            let taken_body = std::mem::take(body);
            let endpoint = crate::cascade_router::proxy::UpstreamProxy::endpoint_for_protocol(
                &cloud.endpoint,
                cloud.fallback_endpoint.as_ref(),
                protocol,
            );
            let (resp, is_err) = proxy
                .forward(
                    endpoint,
                    protocol,
                    taken_body,
                    &cloud.wire,
                    &cloud.name,
                    cloud.prices,
                    Some(&cloud.capabilities),
                    router.metrics_handle(),
                    &decision,
                    session_key,
                    anthropic_beta,
                )
                .await;
            let upstream_status = resp.status().as_u16();
            super::request_log::cascade_route(
                api_str,
                &log_model,
                &decision,
                turn_event_str,
                log_turn_count,
                log_blocks,
                log_prompt_chars,
                log_has_tools,
                log_has_images,
                warm_local_kv,
                session_key,
                Some(upstream_status),
                is_err,
            );
            if is_err {
                router.metrics().record_cloud_error();
            } else if let Some(key) = session_key {
                // Commit cloud hold only after HTTP 2xx, and unbind any stale Turn-0 local KV
                // affinity so subsequent UserMessage turns aren't falsely pulled back to local.
                router.commit_session_hold(key, &decision);
                self.dp_router.unbind_session(key);
            }
            return Ok((Some(ArcRouteOutcome::Proxied(resp)), affinity));
        }

        // Local target: commit hold, rewrite virtual `"router"` / `"auto"` model aliases to the
        // served local model, and apply cascade reasoning effort when the caller didn't specify one.
        super::request_log::cascade_route(
            api_str,
            &log_model,
            &decision,
            turn_event_str,
            log_turn_count,
            log_blocks,
            log_prompt_chars,
            log_has_tools,
            log_has_images,
            warm_local_kv,
            session_key,
            None,
            false,
        );
        if let Some(key) = session_key {
            router.commit_session_hold(key, &decision);
        }
        self.apply_local_cascade_decision_to_body(protocol, body, &decision);
        Ok((
            Some(ArcRouteOutcome::Local {
                decision: Some(decision),
                metrics: router.metrics_handle(),
            }),
            affinity,
        ))
    }

    fn apply_local_cascade_decision_to_body(
        &self,
        protocol: crate::cascade_router::input::ApiProtocol,
        body: &mut Value,
        decision: &crate::cascade_router::policy::RoutingDecision,
    ) {
        let has_explicit_effort = body.get("reasoning_effort").is_some_and(|v| !v.is_null())
            || body
                .pointer("/reasoning/effort")
                .is_some_and(|v| !v.is_null())
            || body
                .pointer("/reasoning/enabled")
                .is_some_and(|v| !v.is_null())
            || body
                .pointer("/reasoning/max_tokens")
                .is_some_and(|v| !v.is_null())
            || body
                .pointer("/output_config/effort")
                .is_some_and(|v| !v.is_null())
            || body.get("thinking").is_some_and(|v| !v.is_null())
            || body
                .get("thinking_token_budget")
                .is_some_and(|v| !v.is_null())
            || body
                .get("reasoning_budget_tokens")
                .is_some_and(|v| !v.is_null())
            || body
                .get("thinking_budget_tokens")
                .is_some_and(|v| !v.is_null())
            || body
                .pointer("/chat_template_kwargs/reasoning_effort")
                .is_some_and(|v| !v.is_null())
            || body
                .pointer("/chat_template_kwargs/enable_thinking")
                .is_some_and(|v| !v.is_null());
        let is_forced_anthropic_tool = protocol
            == crate::cascade_router::input::ApiProtocol::AnthropicMessages
            && body
                .pointer("/tool_choice/type")
                .and_then(Value::as_str)
                .is_some_and(|t| matches!(t, "any" | "tool"));
        let requires_thinking = self.worker.chat_template.requires_thinking();
        let Some(obj) = body.as_object_mut() else {
            return;
        };
        if let Some(m) = obj.get("model").and_then(Value::as_str)
            && is_cascade_router_model(m, &self.model_name)
        {
            obj.insert("model".to_string(), Value::String(self.model_name.clone()));
        }
        if !has_explicit_effort {
            match protocol {
                crate::cascade_router::input::ApiProtocol::OpenAiChat => {
                    obj.insert(
                        "reasoning_effort".to_string(),
                        Value::String(decision.reasoning_effort.clone()),
                    );
                }
                crate::cascade_router::input::ApiProtocol::OpenAiResponses => {
                    let reasoning = obj.entry("reasoning").or_insert_with(|| json!({}));
                    if !reasoning.is_object() {
                        *reasoning = json!({});
                    }
                    if let Some(r_obj) = reasoning.as_object_mut() {
                        r_obj.insert(
                            "effort".to_string(),
                            Value::String(decision.reasoning_effort.clone()),
                        );
                    }
                }
                crate::cascade_router::input::ApiProtocol::AnthropicMessages => {
                    // Per Anthropic's Messages spec, omitting `thinking` disables thinking on
                    // hybrid models; on mandatory-thinking local models (`requires_thinking`),
                    // forward the cascade's effort via `output_config.effort` unless `tool_choice`
                    // forces immediate tool use (`"any"` / `"tool"`).
                    if requires_thinking && !is_forced_anthropic_tool {
                        let eff = crate::chatml::ChatTemplate::clamp_mandatory_effort(
                            &decision.reasoning_effort,
                        );
                        let out_cfg = obj.entry("output_config").or_insert_with(|| json!({}));
                        if !out_cfg.is_object() {
                            *out_cfg = json!({});
                        }
                        if let Some(o_obj) = out_cfg.as_object_mut() {
                            o_obj.insert("effort".to_string(), Value::String(eff.to_string()));
                        }
                    }
                }
            }
        } else if protocol == crate::cascade_router::input::ApiProtocol::AnthropicMessages
            && !is_forced_anthropic_tool
            && obj
                .get("thinking")
                .and_then(|v| v.get("type"))
                .and_then(Value::as_str)
                == Some("adaptive")
            && obj
                .get("output_config")
                .and_then(|v| v.get("effort"))
                .is_none_or(Value::is_null)
        {
            if decision.reasoning_effort == "none" && !requires_thinking {
                obj.insert("thinking".to_string(), json!({ "type": "disabled" }));
            } else {
                let eff = if requires_thinking {
                    crate::chatml::ChatTemplate::clamp_mandatory_effort(&decision.reasoning_effort)
                        .to_string()
                } else {
                    decision.reasoning_effort.clone()
                };
                let out_cfg = obj.entry("output_config").or_insert_with(|| json!({}));
                if !out_cfg.is_object() {
                    *out_cfg = json!({});
                }
                if let Some(o_obj) = out_cfg.as_object_mut() {
                    o_obj.insert("effort".to_string(), Value::String(eff));
                }
            }
        }
    }
}

async fn generate(
    s: Arc<OpenAiServerState>,
    request: Request,
    chat: bool,
) -> Result<Response, ApiError> {
    let bypass_router = request
        .headers()
        .get("x-warp34-bypass-router")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let header_session = request
        .headers()
        .get("x-session-id")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(|s| format!("sess:{s}"));
    let (mut json, body_len) = read_json_with_len(&s, request).await?;
    let (cascade_decision, routed_metrics, affinity) = if chat {
        let (outcome, aff) = s
            .maybe_cascade_route(
                crate::cascade_router::input::ApiProtocol::OpenAiChat,
                bypass_router,
                header_session,
                false,
                None,
                None,
                &mut json,
            )
            .await?;
        match outcome {
            Some(ArcRouteOutcome::Proxied(resp)) => return Ok(resp),
            Some(ArcRouteOutcome::Local { decision, metrics }) => (decision, Some(metrics), aff),
            None => (None, None, aff),
        }
    } else {
        (
            None,
            None,
            RequestSessionAffinity {
                pin_session_key: header_session,
                record_after_select_key: None,
            },
        )
    };
    // Acquire local GPU admission only after cloud spillover is ruled out so slow cloud TTFB
    // cannot starve local GPU requests.
    let admission = s
        .admission
        .clone()
        .try_acquire_owned()
        .map_err(admission_error)?;
    let prep_state = s.clone();
    let inline_fast = !chat
        && body_len <= 16 * 1024
        && json.get("prompt").is_some_and(Value::is_string)
        && json
            .get("prompt")
            .and_then(Value::as_str)
            .is_some_and(|p| p.len() <= 4096)
        && matches!(
            crate::request_constraints::RequestConstraint::parse(&json),
            Ok(None)
        );
    let mut prepared = if inline_fast {
        prepare(&prep_state, json, chat, PrepareMode::Generate).map_err(prepare_openai_err)?
    } else {
        cpu_with(
            &s,
            move || prepare(&prep_state, json, chat, PrepareMode::Generate),
            prepare_openai_err,
        )
        .await?
    };
    let request_id = s.next_request_id.fetch_add(1, Ordering::Relaxed) + 1;
    let id = crate::responses_api::generate_unguessable_prefixed_id(
        if chat { "chatcmpl-" } else { "cmpl-" },
        request_id,
    );
    let mut log = prepared.turn_log(
        id.clone(),
        if chat { "chat" } else { "completions" },
        s.max_healthy_model_len(),
    );
    let prompt_len = prepared.prompt.len();
    let (_dp_rank, target_worker, inflight_guard) = s
        .select_worker_with_affinity(
            prepared.lora_id,
            &prepared.prompt,
            &prepared.images,
            affinity.pin_session_key.as_deref(),
            affinity.record_after_select_key.as_deref(),
        )
        .inspect_err(|_| log.finish("error", false))
        .map_err(worker_api_err)?;
    prepared.params.max_tokens = clamp_max_tokens_for_worker(
        prepared.params.max_tokens,
        prompt_len,
        target_worker.max_model_len(),
        if chat { "messages" } else { "prompt" },
    )
    .inspect_err(|_| log.finish("error", false))
    .map_err(prepare_openai_err)?;
    let mut generation = target_worker
        .submit_with_images_lora_and_budget_mode(
            prepared.prompt,
            prepared.images,
            prepared.params.clone(),
            prepared.constraint,
            prepared.lora_id,
            prepared.soft_output_budget,
        )
        .inspect_err(|_| log.finish("error", false))
        .map_err(worker_api_err)?;
    generation.attach_inflight_guard(inflight_guard);
    log.track_routed_usage(routed_metrics);
    log.track_cache(
        generation.cached_tokens.clone(),
        generation.cache_lookup.clone(),
    );
    let stream = prepared.stream;
    let include_usage = prepared.include_usage;
    let router_session_key = cascade_decision.as_ref().and_then(|_| {
        affinity
            .pin_session_key
            .or(affinity.record_after_select_key)
    });
    let output = output_stream(
        s,
        generation,
        prepared.params,
        prepared.parser,
        prepared.served_model,
        chat,
        prompt_len,
        id,
        log,
        admission,
        router_session_key,
    );
    if stream {
        let events = async_stream::stream! {
            let mut output = std::pin::pin!(output);
            while let Some(item) = output.next().await {
                match item {
                    Output::Delta(value) => yield Ok::<_,Infallible>(Event::default().data(value.to_string())),
                    Output::Complete(value) => {
                        let mut final_chunk = value.clone();
                        final_chunk["object"] = json!(if chat { "chat.completion.chunk" } else { "text_completion" });
                        if chat { final_chunk["choices"][0].as_object_mut().unwrap().remove("message"); final_chunk["choices"][0]["delta"] = json!({}); }
                        else { final_chunk["choices"][0]["text"] = json!(""); }
                        final_chunk.as_object_mut().unwrap().remove("usage");
                        final_chunk["choices"][0]["logprobs"] = Value::Null;
                        yield Ok(Event::default().data(final_chunk.to_string()));
                        if include_usage { final_chunk["choices"] = json!([]); final_chunk["usage"] = value["usage"].clone(); yield Ok(Event::default().data(final_chunk.to_string())); }
                    }
                    Output::Error(err) => {
                        yield Ok(Event::default().data(
                            json!({"error":{"message":err.to_string(),"type":err.openai_error_type()}}).to_string(),
                        ));
                    }
                }
            }
            yield Ok(Event::default().data("[DONE]"));
        };
        Ok(attach_cascade_headers(
            Sse::new(events)
                .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
                .into_response(),
            cascade_decision.as_ref(),
        ))
    } else {
        let mut output = std::pin::pin!(output);
        while let Some(item) = output.next().await {
            match item {
                Output::Complete(value) => {
                    return Ok(attach_cascade_headers(
                        Json(value).into_response(),
                        cascade_decision.as_ref(),
                    ));
                }
                Output::Error(err) => {
                    return Err(worker_api_err(err));
                }
                Output::Delta(_) => {}
            }
        }
        Err(error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "engine stream ended without completion",
        ))
    }
}

/// Full-context observation check that rides the normal local generation engine over the warm
/// conversation prefix (radix KV reuse). Appends `prompt` as a user turn to the chat messages and
/// forces the answer to LOCAL/CLOUD via a choice grammar, so only the new turn + prompt + answer
/// prefill/decode — the prior conversation is already cached (and any new user message is warmed
/// in the radix cache for the local reply that follows). Returns the generated label.
/// Calibrated `P(CLOUD)` threshold for the 1-step logit context assessment readout.
/// Requires clear evidence (`>= 0.65`) before escalating to cloud, avoiding false-positive
/// flip-flops on borderline ~50/50 turns.
const CONTEXT_ASSESS_CLOUD_THRESHOLD: f64 = 0.65;

/// Close an open `<think>` tag at the tail of a rendered assistant generation prompt
/// (e.g. `<|im_start|>assistant\n<think>\n`) by appending `\n</think>\n\n` — or, for
/// Muse Glimmer (`<|start|>assistant`), open the user answer channel (` to=user<|message|>`) —
/// so the very next token is the `LOCAL`/`CLOUD` answer while preserving 100% of the warm
/// conversation radix KV prefix without mutating the leading `reasoning_effort` system turn.
fn append_think_close_suffix(
    prompt: &mut Vec<i32>,
    tokenizer: &tokenizers::Tokenizer,
    model_family: crate::loader::ModelFamily,
) {
    if model_family == crate::loader::ModelFamily::MuseGlimmer {
        let Some(start_tok) = tokenizer.token_to_id("<|start|>").map(|id| id as i32) else {
            return;
        };
        let Some(msg_tok) = tokenizer.token_to_id("<|message|>").map(|id| id as i32) else {
            return;
        };
        let tail_start = prompt.len().saturating_sub(16);
        let tail = &prompt[tail_start..];
        let last_start = tail.iter().rposition(|&t| t == start_tok);
        let last_msg = tail.iter().rposition(|&t| t == msg_tok);
        match (last_start, last_msg) {
            (Some(s), Some(m)) if m > s => {
                // If the trailing header opened `to=self<|message|>`, close it and open `to=user`.
                let eom_tok = tokenizer.token_to_id("<|eom|>").map(|id| id as i32);
                let header_text = tokenizer
                    .decode(
                        &tail[s + 1..m]
                            .iter()
                            .map(|&id| id as u32)
                            .collect::<Vec<_>>(),
                        false,
                    )
                    .unwrap_or_default();
                if header_text.contains("to=self") {
                    if let Some(eom) = eom_tok {
                        prompt.push(eom);
                    }
                    prompt.push(start_tok);
                    if let Ok(enc) = tokenizer.encode("assistant to=user", false) {
                        prompt.extend(enc.get_ids().iter().map(|&id| id as i32));
                    }
                    prompt.push(msg_tok);
                }
            }
            (Some(_), None) | (Some(_), Some(_)) => {
                if let Ok(enc) = tokenizer.encode(" to=user", false) {
                    prompt.extend(enc.get_ids().iter().map(|&id| id as i32));
                }
                prompt.push(msg_tok);
            }
            _ => {}
        }
        return;
    }
    let Some(think_start) = tokenizer.token_to_id("<think>").map(|id| id as i32) else {
        return;
    };
    let Some(think_end) = tokenizer.token_to_id("</think>").map(|id| id as i32) else {
        return;
    };
    let tail_start = prompt.len().saturating_sub(16);
    let tail = &prompt[tail_start..];
    let last_open = tail.iter().rposition(|&t| t == think_start);
    let last_close = tail.iter().rposition(|&t| t == think_end);
    let has_open_think = match (last_open, last_close) {
        (Some(o), Some(c)) => o > c,
        (Some(_), None) => true,
        _ => false,
    };
    if !has_open_think {
        return;
    }
    if let Ok(enc) = tokenizer.encode("\n", false) {
        prompt.extend(enc.get_ids().iter().map(|&id| id as i32));
    }
    prompt.push(think_end);
    if let Ok(enc) = tokenizer.encode("\n\n", false) {
        prompt.extend(enc.get_ids().iter().map(|&id| id as i32));
    }
}

/// Resolve distinct first-token candidate IDs for `LOCAL` vs `CLOUD`.
/// Returns `(all_candidate_ids, local_count)` where `all_candidate_ids[..local_count]` are
/// `LOCAL` prefixes and `all_candidate_ids[local_count..]` are `CLOUD` prefixes.
fn resolve_local_cloud_candidate_tokens(
    tokenizer: &tokenizers::Tokenizer,
) -> Result<(Vec<i32>, usize), String> {
    let first_tok = |s: &str| -> Result<i32, String> {
        let enc = tokenizer
            .encode(s, false)
            .map_err(|e| format!("reassess: tokenize {s:?}: {e}"))?;
        enc.get_ids()
            .first()
            .map(|&id| id as i32)
            .ok_or_else(|| format!("reassess: empty tokenization for {s:?}"))
    };
    let mut local_ids = Vec::with_capacity(2);
    for s in ["LOCAL", "L"] {
        let id = first_tok(s)?;
        if !local_ids.contains(&id) {
            local_ids.push(id);
        }
    }
    let mut cloud_ids = Vec::with_capacity(2);
    for s in ["CLOUD", "C"] {
        let id = first_tok(s)?;
        if !cloud_ids.contains(&id) {
            cloud_ids.push(id);
        }
    }
    if local_ids.iter().any(|id| cloud_ids.contains(id)) {
        return Err("reassess: LOCAL and CLOUD share a first token id".to_string());
    }
    let local_count = local_ids.len();
    local_ids.extend(cloud_ids);
    Ok((local_ids, local_count))
}

/// Compute calibrated `P(CLOUD)` over `[local_candidates..., cloud_candidates...]` using the
/// canonical `decision::scoring::softmax_temperature` readout scorer.
fn score_local_vs_cloud_prob(logits: &[f64], local_count: usize) -> Option<f64> {
    if local_count == 0 || logits.len() <= local_count {
        return None;
    }
    let probs = crate::decision::softmax_temperature(logits, 1.0).ok()?;
    let p_cloud: f64 = probs[local_count..].iter().sum();
    p_cloud.is_finite().then_some(p_cloud)
}

async fn run_context_assessment(
    s: &Arc<OpenAiServerState>,
    body: &Value,
    prompt: &str,
    session_key: Option<&str>,
) -> Result<String, String> {
    // Ride the warm conversation KV cache via a 0-decode-step candidate-logit readout: the audit
    // reuses the client's exact messages and every field that renders into the prompt (leading
    // `reasoning_effort` system turn + `# Tools` system section) so the radix prefix matches the
    // served conversation. After rendering, any open `<think>` tag at the very tail is closed with
    // `\n</think>\n\n` (leaving the warm prefix intact) and the engine scores `LOCAL` vs `CLOUD`
    // first-token logits in a single prefill pass with zero decode steps.
    let mut req = body.clone();
    let obj = req
        .as_object_mut()
        .ok_or_else(|| "reassess: request body is not an object".to_string())?;
    let messages = obj
        .get_mut("messages")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "reassess: no chat messages to re-assess".to_string())?;
    messages.push(json!({
        "role": "user",
        "content": prompt,
    }));
    for k in [
        "response_format",
        "structured_outputs",
        "parallel_tool_calls",
        "max_completion_tokens",
        "min_tokens",
        "ignore_eos",
        "stop",
        "stop_token_ids",
        "logprobs",
        "top_logprobs",
        "thinking_token_budget",
        "reasoning_budget_tokens",
        "thinking_budget_tokens",
    ] {
        obj.remove(k);
    }
    // Mirror `apply_local_cascade_decision_to_body` so the probe renders the exact same leading
    // reasoning-effort system turn as the local reply (preserving warm radix KV prefix reuse even
    // when the model's template default differs from `local_base_effort`).
    if let Some(ref router) = s.cascade_router {
        let has_explicit_effort = body.get("reasoning_effort").is_some_and(|v| !v.is_null())
            || body
                .pointer("/reasoning/effort")
                .is_some_and(|v| !v.is_null())
            || body
                .pointer("/reasoning/enabled")
                .is_some_and(|v| !v.is_null())
            || body.get("thinking").is_some_and(|v| !v.is_null())
            || body
                .pointer("/chat_template_kwargs/enable_thinking")
                .is_some_and(|v| !v.is_null());
        if !has_explicit_effort {
            obj.insert(
                "reasoning_effort".to_string(),
                json!(router.local_base_effort()),
            );
        }
    }
    obj.insert("model".to_string(), json!(s.model_name.clone()));
    obj.insert("stream".to_string(), json!(false));
    obj.insert("max_tokens".to_string(), json!(1));
    obj.insert("tool_choice".to_string(), json!("none"));

    let _admission = s
        .admission
        .clone()
        .try_acquire_owned()
        .map_err(|e| format!("reassess admission: {e}"))?;
    // Offload the full-conversation tokenization/render to the blocking pool under the
    // preprocessing semaphore (same as the request path) so a due re-assessment never blocks a
    // Tokio worker for a full-context prepare.
    let prep_state = s.clone();
    let (mut prepared, candidate_ids, local_count) = cpu_with(
        s,
        move || {
            let mut prepared = prepare(&prep_state, req, true, PrepareMode::Generate)?;
            let tokenizer = prep_state
                .worker
                .tokenizer
                .as_ref()
                .ok_or_else(|| PrepareError::BadRequest("tokenizer unavailable".to_string()))?;
            append_think_close_suffix(
                &mut prepared.prompt,
                tokenizer,
                prep_state.worker.model_family,
            );
            let (candidate_ids, local_count) = resolve_local_cloud_candidate_tokens(tokenizer)
                .map_err(PrepareError::BadRequest)?;
            Ok((prepared, candidate_ids, local_count))
        },
        prepare_openai_err,
    )
    .await
    .map_err(|e| format!("reassess prepare: {}", e.1.0["error"]["message"]))?;
    let prompt_len = prepared.prompt.len();
    let (_dp_rank, target_worker, inflight_guard) = s
        .select_worker_with_affinity(
            prepared.lora_id,
            &prepared.prompt,
            &prepared.images,
            session_key,
            None,
        )
        .map_err(|e| format!("reassess worker select: {e:?}"))?;
    if prompt_len >= target_worker.max_model_len() {
        return Err(format!(
            "reassess prompt length {prompt_len} reaches model limit {}",
            target_worker.max_model_len()
        ));
    }
    let (logits, _cached_tokens) = super::decision_http::run_candidate_logits_query(
        target_worker,
        std::mem::take(&mut prepared.prompt),
        std::mem::take(&mut prepared.images),
        candidate_ids,
        None,
        prepared.lora_id,
        inflight_guard,
    )
    .await
    .map_err(|(status, json)| format!("reassess logit readout {status}: {}", json.0))?;
    let p_cloud = score_local_vs_cloud_prob(&logits, local_count)
        .ok_or_else(|| "reassess: invalid or non-finite candidate logits".to_string())?;
    Ok(if p_cloud >= CONTEXT_ASSESS_CLOUD_THRESHOLD {
        "CLOUD".to_string()
    } else {
        "LOCAL".to_string()
    })
}

enum Output {
    Delta(Value),
    Complete(Value),
    Error(WorkerError),
}

/// Hold only the suffix that might begin a stop string. Never expose part of a delimiter.
#[derive(Default)]
struct StopBuffer {
    pending: String,
}
impl StopBuffer {
    fn push(&mut self, chunk: &str, stops: &[String]) -> (String, bool) {
        let (text, matched) = self.push_matched(chunk, stops);
        (text, matched.is_some())
    }

    fn push_matched(&mut self, chunk: &str, stops: &[String]) -> (String, Option<String>) {
        self.pending.push_str(chunk);
        if let Some((pos, matched)) = stops
            .iter()
            .filter_map(|s| self.pending.find(s).map(|p| (p, s)))
            .min_by_key(|(p, _)| *p)
        {
            let matched = matched.clone();
            let text = self.pending[..pos].to_owned();
            self.pending.clear();
            return (text, Some(matched));
        }
        let hold = stops
            .iter()
            .flat_map(|s| {
                s.char_indices()
                    .map(|(n, _)| n)
                    .filter(|&n| n > 0)
                    .map(move |n| &s[..n])
            })
            .filter(|prefix| self.pending.ends_with(prefix))
            .map(str::len)
            .max()
            .unwrap_or(0);
        let split = self.pending.len() - hold;
        let rest = self.pending.split_off(split);
        (std::mem::replace(&mut self.pending, rest), None)
    }
}
fn delta_value(d: StreamParseDelta, tool_index: &mut usize) -> Value {
    let mut value = json!({});
    if let Some(text) = d.reasoning_delta {
        value["reasoning_content"] = json!(text);
    }
    if let Some(text) = d.content_delta {
        value["content"] = json!(text);
    }
    if !d.tool_call_deltas.is_empty() {
        value["tool_calls"] = json!(
            d.tool_call_deltas
                .into_iter()
                .map(|tc| {
                    *tool_index = (*tool_index).max(tc.index + 1);
                    let mut fn_obj = serde_json::Map::new();
                    if let Some(name) = tc.name {
                        fn_obj.insert("name".into(), json!(name));
                    }
                    if let Some(args) = tc.arguments_delta {
                        fn_obj.insert("arguments".into(), json!(args));
                    } else if fn_obj.contains_key("name") {
                        fn_obj.insert("arguments".into(), json!(""));
                    }
                    let mut item = serde_json::Map::new();
                    item.insert("index".into(), json!(tc.index));
                    if let Some(id) = tc.id {
                        item.insert("id".into(), json!(id));
                        item.insert("type".into(), json!("function"));
                    }
                    item.insert("function".into(), Value::Object(fn_obj));
                    Value::Object(item)
                })
                .collect::<Vec<_>>()
        );
    } else if !d.completed_tool_calls.is_empty() {
        value["tool_calls"] = json!(
            d.completed_tool_calls
                .into_iter()
                .map(|call| {
                    let mut v = serde_json::to_value(call).unwrap();
                    v["index"] = json!(*tool_index);
                    *tool_index += 1;
                    v
                })
                .collect::<Vec<_>>()
        );
    }
    value
}
fn logprob_value(
    lp: &StepLogprobs,
    tokenizer: &tokenizers::Tokenizer,
    decoded_vocab: &[std::sync::OnceLock<Box<str>>],
) -> Value {
    let token_str = |id: i32| -> String {
        if id >= 0
            && let Some(cell) = decoded_vocab.get(id as usize)
        {
            return cell
                .get_or_init(|| {
                    tokenizer
                        .decode(&[id as u32], false)
                        .unwrap_or_default()
                        .into_boxed_str()
                })
                .to_string();
        }
        tokenizer.decode(&[id as u32], false).unwrap_or_default()
    };
    let text = token_str(lp.token_id);
    json!({"token":text,"logprob":lp.logprob,"bytes":text.as_bytes(),"top_logprobs":lp.top_logprobs.iter().map(|p| { let text = token_str(p.token_id); json!({"token":text,"logprob":p.logprob,"bytes":text.as_bytes()}) }).collect::<Vec<_>>()})
}
#[allow(clippy::too_many_arguments)]
fn output_stream(
    s: Arc<OpenAiServerState>,
    mut generation: GenerationStream,
    params: SamplingParams,
    parser: OutputParser,
    served_model: String,
    chat: bool,
    prompt_len: usize,
    id: String,
    mut log: TurnLog,
    admission: OwnedSemaphorePermit,
    router_session_key: Option<String>,
) -> impl Stream<Item = Output> + Send {
    async_stream::stream! {
        let _admission = admission;
        let tokenizer = s.worker.tokenizer.as_ref().unwrap();
        let mut decoder = tokenizer.decode_stream(false);
        let mut parser = parser;
        let mut stops = StopBuffer::default();
        let mut text = String::new();
        let mut count = 0;
        let mut cached = 0;
        let mut thinking_budget_hit = false;
        let mut done = false;
        let mut stopped = false;
        let mut logs = Vec::new();
        let mut legacy_offset = 0;
        let mut decoded_offset = 0;
        let mut tool_index = 0;
        let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs();
        let chunk = |delta: Value, lp: Value| {
            let choice = if chat { json!({"index":0,"delta":delta,"finish_reason":null,"logprobs":lp}) }
                else { json!({"index":0,"text":delta["content"].as_str().unwrap_or(""),"finish_reason":null,"logprobs":lp}) };
            json!({"id":id,"object":if chat {"chat.completion.chunk"} else {"text_completion"},"created":created,"model":&served_model,"choices":[choice]})
        };
        if chat { yield Output::Delta(chunk(json!({"role":"assistant"}),Value::Null)); }
        while let Some(event) = generation.events.recv().await {
            match event {
                GenerationEvent::Token { id, logprobs } => {
                    log.token();
                    count += 1;
                    let mut lp = logprobs.as_ref().map(|lp| logprob_value(lp, tokenizer, &s.decoded_vocab));
                    if chat && let Some(lp) = &lp { logs.push(lp.clone()); }
                    if count >= params.min_tokens && params.is_stop_or_eos(id,&s.worker.eos_token_ids) {
                        // The hidden terminal token still counts toward usage. Record its
                        // position without decoding it or exposing stop/EOS text. Emit a
                        // logprob-only legacy delta so SSE and collected arrays agree.
                        if !chat && let Some(mut lp) = lp {
                            lp["_text_offset"] = json!(decoded_offset);
                            logs.push(lp.clone());
                            yield Output::Delta(chunk(json!({"content":""}),super::completion_logprobs(&[lp], &mut legacy_offset)));
                        }
                        stopped = true;
                        continue;
                    }
                    let decoded = match decoder.step(id as u32) {
                        Ok(Some(text)) => text,
                        Ok(None) if chat => {
                            if parser.in_reasoning() {
                                log.reasoning_token();
                            }
                            continue;
                        }
                        Ok(None) => String::new(),
                        Err(e) => { log.finish("error", false); yield Output::Error(WorkerError::internal(e.to_string())); return; }
                    };
                    if !chat {
                        if let Some(lp) = &mut lp {
                            lp["_text_offset"] = json!(decoded_offset);
                            logs.push(lp.clone());
                        }
                        // Advance even without logprobs; decoder None contributes zero.
                        // Stop buffering may delay emission, but does not change positions.
                        decoded_offset += decoded.chars().count();
                    }
                    let active_stops = if count >= params.min_tokens { params.stop_strings.as_slice() } else { &[] };
                    let (visible, matched) = stops.push(&decoded, active_stops);
                    text.push_str(&visible);
                    let was_reasoning = chat && parser.in_reasoning();
                    let delta = if chat {
                        let raw_delta = parser.push_str(&visible);
                        if was_reasoning && (parser.in_reasoning() || raw_delta.reasoning_delta.is_some()) {
                            log.reasoning_token();
                        }
                        log.set_tool_calls(parser.emitted_tool_calls_count());
                        delta_value(raw_delta, &mut tool_index)
                    } else {
                        json!({"content":visible})
                    };
                    if delta.as_object().is_some_and(|o| !o.is_empty()) || lp.is_some() {
                        yield Output::Delta(chunk(delta,lp.map_or(Value::Null,|v| if chat { json!({"content":[v]}) } else { super::completion_logprobs(&[v], &mut legacy_offset) })));
                    }
                    if matched { stopped = true; done = true; break; }
                }
                GenerationEvent::Finished { cached_tokens, thinking_budget_exhausted, .. } => {
                    if thinking_budget_exhausted {
                        thinking_budget_hit = true;
                        log.mark_thinking_budget_exhausted();
                    }
                    cached = cached_tokens; done = true; break;
                }
                GenerationEvent::Error(err) => {
                    if chat
                        && let Some(ref key) = router_session_key
                        && let Some(ref router) = s.cascade_router
                    {
                        let (_, partial) = parser.finish();
                        let rc = partial
                            .reasoning_content
                            .as_deref()
                            .map_or(0, |r| r.chars().count());
                        if rc > 0 || thinking_budget_hit {
                            router.record_local_thinking(key, rc, thinking_budget_hit);
                        }
                    }
                    log.finish("error", false);
                    yield Output::Error(err);
                    return;
                }
            }
        }
        cached = cached.max(generation.cached_tokens.load(Ordering::Acquire) as usize);
        let hit_limit = generation.hit_limit.load(Ordering::Acquire);
        drop(generation); // cancellation also covers stop strings and a dropped HTTP response body
        if !done {
            if chat
                && let Some(ref key) = router_session_key
                && let Some(ref router) = s.cascade_router
            {
                let (_, partial) = parser.finish();
                let rc = partial
                    .reasoning_content
                    .as_deref()
                    .map_or(0, |r| r.chars().count());
                if rc > 0 || thinking_budget_hit {
                    router.record_local_thinking(key, rc, thinking_budget_hit);
                }
            }
            log.finish("error", false);
            yield Output::Error(WorkerError::internal("engine stream closed before completion (client backpressure, overload, shutdown, or worker failure)"));
            return;
        }
        let tail = std::mem::take(&mut stops.pending);
        text.push_str(&tail);
        if !tail.is_empty() {
            let delta = if chat { delta_value(parser.push_str(&tail),&mut tool_index) } else { json!({"content":tail}) };
            yield Output::Delta(chunk(delta,Value::Null));
        }
        let (tail,turn) = parser.finish();
        let delta = delta_value(tail,&mut tool_index);
        if chat && delta.as_object().is_some_and(|o| !o.is_empty()) { yield Output::Delta(chunk(delta,Value::Null)); }
        if chat {
            let reasoning_chars = turn
                .reasoning_content
                .as_deref()
                .map_or(0, |r| r.chars().count());
            let reasoning_override = (reasoning_chars == 0).then_some(0);
            log.set_turn_outcome(reasoning_override, turn.tool_calls.len());
            if let Some(ref key) = router_session_key
                && let Some(ref router) = s.cascade_router
            {
                router.record_local_thinking(key, reasoning_chars, thinking_budget_hit);
            }
        }
        let finish = if chat && !turn.tool_calls.is_empty() { "tool_calls" } else if !stopped && (count >= params.max_tokens || hit_limit) { "length" } else { "stop" };
        let lp = if !params.logprobs { Value::Null } else if chat { json!({"content":logs}) } else { super::completion_logprobs(&logs, &mut 0) };
        let choice = if chat { json!({"index":0,"message":{"role":"assistant","content":turn.content,"reasoning_content":turn.reasoning_content,"tool_calls":turn.tool_calls},"finish_reason":finish,"logprobs":lp}) }
            else { json!({"index":0,"text":text,"finish_reason":finish,"logprobs":lp}) };
        log.finish(finish, hit_limit);
        yield Output::Complete(json!({"id":id,"object":if chat {"chat.completion"} else {"text_completion"},"created":created,"model":served_model,"choices":[choice],"usage":{"prompt_tokens":prompt_len,"completion_tokens":count,"total_tokens":prompt_len+count,"prompt_tokens_details":{"cached_tokens":cached}}}));
    }
}

fn responses_api_err(err: crate::responses_api::ResponsesApiError) -> ApiError {
    let status = match err.kind {
        crate::responses_api::ResponsesErrorKind::InvalidRequest => StatusCode::BAD_REQUEST,
        crate::responses_api::ResponsesErrorKind::NotFound => StatusCode::NOT_FOUND,
    };
    (status, Json(err.to_openai_json()))
}

fn anthropic_api_err(status: StatusCode, err: crate::anthropic_api::AnthropicApiError) -> ApiError {
    (status, Json(err.to_json()))
}

fn worker_anthropic_err(err: WorkerError) -> ApiError {
    if let WorkerError::ContextLengthExceeded {
        prompt_tokens,
        output_tokens,
        limit,
    } = err
    {
        let max_input = if output_tokens == 0 {
            limit
        } else {
            limit.saturating_sub(1)
        };
        return anthropic_api_err(
            StatusCode::BAD_REQUEST,
            crate::anthropic_api::AnthropicApiError::bad_request(format!(
                "prompt is too long: {prompt_tokens} tokens > {max_input} maximum"
            )),
        );
    }
    to_anthropic_err(worker_api_err(err))
}

fn to_anthropic_err((status, Json(body)): ApiError) -> ApiError {
    let msg = body
        .pointer("/error/message")
        .and_then(Value::as_str)
        .unwrap_or("request failed")
        .to_owned();
    let err_type = match status {
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
            crate::anthropic_api::AnthropicErrorType::Authentication
        }
        StatusCode::NOT_FOUND => crate::anthropic_api::AnthropicErrorType::NotFound,
        StatusCode::TOO_MANY_REQUESTS | StatusCode::SERVICE_UNAVAILABLE => {
            crate::anthropic_api::AnthropicErrorType::Overloaded
        }
        s if s.is_client_error() => crate::anthropic_api::AnthropicErrorType::InvalidRequest,
        _ => crate::anthropic_api::AnthropicErrorType::Api,
    };
    (
        status,
        Json(
            crate::anthropic_api::AnthropicApiError {
                error_type: err_type,
                message: msg,
            }
            .to_json(),
        ),
    )
}

struct ActiveResponseGuard {
    state: Arc<OpenAiServerState>,
    id: String,
}
impl Drop for ActiveResponseGuard {
    fn drop(&mut self) {
        self.state.response_store.unregister_active(&self.id);
    }
}

async fn chat_input_tokens(
    State(s): State<Arc<OpenAiServerState>>,
    req: Request,
) -> Result<Json<Value>, ApiError> {
    let _admission = s
        .admission
        .clone()
        .try_acquire_owned()
        .map_err(admission_error)?;
    let mut body = read_json(&s, req).await?;
    if let Some(obj) = body.as_object_mut() {
        obj.remove("max_tokens");
        obj.remove("max_completion_tokens");
        obj.remove("min_tokens");
    }
    let prep_state = s.clone();
    let count = cpu_with(
        &s,
        move || prepare(&prep_state, body, true, PrepareMode::CountTokens).map(|p| p.prompt.len()),
        prepare_openai_err,
    )
    .await?;
    Ok(Json(json!({
        "object": "response.input_tokens",
        "input_tokens": count,
    })))
}

fn responses_caller_scope(
    s: &OpenAiServerState,
    headers: &axum::http::HeaderMap,
) -> Option<String> {
    let raw = headers
        .get(axum::http::header::AUTHORIZATION)
        .or_else(|| headers.get("x-api-key"))
        .map(|v| v.as_bytes());
    s.response_store.scope_for_credential(raw)
}

async fn responses_input_tokens(
    State(s): State<Arc<OpenAiServerState>>,
    req: Request,
) -> Result<Json<Value>, ApiError> {
    let _admission = s
        .admission
        .clone()
        .try_acquire_owned()
        .map_err(admission_error)?;
    let caller_scope = responses_caller_scope(&s, req.headers());
    let mut body = read_json(&s, req).await?;
    if let Some(obj) = body.as_object_mut() {
        obj.remove("max_output_tokens");
        obj.remove("max_tokens");
        obj.remove("min_tokens");
    }
    let (chat_req, _) = crate::responses_api::translate_responses_to_chat_with_thinking(
        &body,
        &s.model_name,
        &s.response_store,
        caller_scope.as_deref(),
        0,
        s.worker.chat_template.requires_thinking(),
    )
    .map_err(responses_api_err)?;
    let prep_state = s.clone();
    let count = cpu_with(
        &s,
        move || {
            prepare(&prep_state, chat_req, true, PrepareMode::CountTokens).map(|p| p.prompt.len())
        },
        prepare_responses_err,
    )
    .await?;
    Ok(Json(json!({
        "object": "response.input_tokens",
        "input_tokens": count,
    })))
}

async fn anthropic_count_tokens(
    State(s): State<Arc<OpenAiServerState>>,
    req: Request,
) -> Result<Json<Value>, ApiError> {
    let _admission = s
        .admission
        .clone()
        .try_acquire_owned()
        .map_err(|err| to_anthropic_err(admission_error(err)))?;
    let body = read_json(&s, req).await.map_err(to_anthropic_err)?;
    let (mut chat_req, _) = crate::anthropic_api::translate_anthropic_to_chat_with_thinking(
        &body,
        &s.model_name,
        0,
        false,
        s.worker.chat_template.requires_thinking(),
    )
    .map_err(|e| anthropic_api_err(StatusCode::BAD_REQUEST, e))?;
    if let Some(obj) = chat_req.as_object_mut() {
        obj.insert("max_tokens".into(), json!(256));
        obj.remove("min_tokens");
    }
    let prep_state = s.clone();
    let count = cpu_with(
        &s,
        move || {
            prepare(&prep_state, chat_req, true, PrepareMode::CountTokens).map(|p| p.prompt.len())
        },
        prepare_anthropic_err,
    )
    .await?;
    Ok(Json(json!({
        "input_tokens": count,
    })))
}

async fn responses_get(
    State(s): State<Arc<OpenAiServerState>>,
    headers: axum::http::HeaderMap,
    Path(response_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let not_found = || {
        responses_api_err(crate::responses_api::ResponsesApiError::not_found(format!(
            "response '{response_id}' not found"
        )))
    };
    let caller_scope = responses_caller_scope(&s, &headers).ok_or_else(not_found)?;
    s.response_store
        .get_response(&response_id, &caller_scope)
        .map(Json)
        .ok_or_else(not_found)
}

async fn responses_delete(
    State(s): State<Arc<OpenAiServerState>>,
    headers: axum::http::HeaderMap,
    Path(response_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let not_found = || {
        responses_api_err(crate::responses_api::ResponsesApiError::not_found(format!(
            "response '{response_id}' not found"
        )))
    };
    let caller_scope = responses_caller_scope(&s, &headers).ok_or_else(not_found)?;
    if s.response_store.delete(&response_id, &caller_scope) {
        Ok(Json(json!({
            "id": response_id,
            "object": "response.deleted",
            "deleted": true,
        })))
    } else {
        Err(not_found())
    }
}

async fn responses_cancel(
    State(s): State<Arc<OpenAiServerState>>,
    headers: axum::http::HeaderMap,
    Path(response_id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let not_found = || {
        responses_api_err(crate::responses_api::ResponsesApiError::not_found(format!(
            "response '{response_id}' not found"
        )))
    };
    let caller_scope = responses_caller_scope(&s, &headers).ok_or_else(not_found)?;
    s.response_store
        .cancel(&response_id, &caller_scope)
        .map(Json)
        .ok_or_else(not_found)
}

fn count_reasoning_tokens(
    tokenizer: &tokenizers::Tokenizer,
    turn: &crate::parser::ParsedAssistantTurn,
    output_tokens: usize,
) -> usize {
    match turn.reasoning_content.as_deref().filter(|s| !s.is_empty()) {
        None => 0,
        Some(text) => tokenizer
            .encode(text, false)
            .map_or(0, |e| e.len().min(output_tokens)),
    }
}

fn finalize_response(
    store: &crate::responses_api::ResponseStore,
    meta: &crate::responses_api::ResponsesPreparedMeta,
    scope: Option<&str>,
    response: Value,
    history: Vec<Value>,
) -> Value {
    let Some(scope) = scope else { return response };
    store.finalize(
        crate::responses_api::StoredResponse {
            id: meta.response_id.clone(),
            owner_scope: scope.to_owned(),
            response,
            history_messages: history,
        },
        meta.store,
    )
}

fn responses_stream_failure(
    store: &crate::responses_api::ResponseStore,
    meta: &crate::responses_api::ResponsesPreparedMeta,
    scope: Option<&str>,
    sse: &mut crate::responses_api::ResponsesSseFormatter,
    message: &str,
) -> (String, Value) {
    let response = finalize_response(
        store,
        meta,
        scope,
        sse.failure_response(message),
        Vec::new(),
    );
    sse.terminal_response(response)
}

fn responses_sync_failure(
    store: &crate::responses_api::ResponseStore,
    meta: &crate::responses_api::ResponsesPreparedMeta,
    scope: Option<&str>,
    failure: ApiError,
) -> Result<Response, ApiError> {
    let response = finalize_response(store, meta, scope, json!({"status": "failed"}), Vec::new());
    if response["status"] == "cancelled" {
        Ok(Json(response).into_response())
    } else {
        Err(failure)
    }
}

async fn responses_create(
    State(s): State<Arc<OpenAiServerState>>,
    request: Request,
) -> Result<Response, ApiError> {
    let caller_scope = responses_caller_scope(&s, request.headers());
    let bypass_router = request
        .headers()
        .get("x-warp34-bypass-router")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let header_session = request
        .headers()
        .get("x-session-id")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(|s| format!("sess:{s}"));
    let mut body = read_json(&s, request).await?;
    let prev_resp_id = body
        .get("previous_response_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let prev_resp_history = prev_resp_id
        .as_deref()
        .zip(caller_scope.as_deref())
        .and_then(|(id, scope)| s.response_store.get_history(id, scope));
    let has_local_prev_resp = prev_resp_history.is_some();
    let explicit_session = prev_resp_id
        .as_ref()
        .filter(|_| has_local_prev_resp)
        .map(|id| format!("resp:{id}"))
        .or(header_session);
    // Keep stateful Responses (`"store": true` opt-in, matching `responses_api.rs`) and
    // `previous_response_id` continuations local so GET/DELETE/cancel and continuation lookups
    // stay consistent with `warp34`'s local `ResponseStore`. Stateless Responses (omitted `store`
    // or `"store": false`) may spill to cloud.
    let store_enabled = body.get("store").and_then(Value::as_bool).unwrap_or(false);
    let invalid_local_state = (prev_resp_id.is_some() && !has_local_prev_resp)
        || (store_enabled && caller_scope.is_none());
    let (cascade_decision, routed_metrics, affinity) = if invalid_local_state {
        (None, None, RequestSessionAffinity::default())
    } else {
        let (outcome, aff) = s
            .maybe_cascade_route(
                crate::cascade_router::input::ApiProtocol::OpenAiResponses,
                bypass_router,
                explicit_session,
                prev_resp_id.is_some() || store_enabled,
                prev_resp_history,
                None,
                &mut body,
            )
            .await?;
        match outcome {
            Some(ArcRouteOutcome::Proxied(resp)) => return Ok(resp),
            Some(ArcRouteOutcome::Local { decision, metrics }) => (decision, Some(metrics), aff),
            None => (None, None, aff),
        }
    };
    let admission = s
        .admission
        .clone()
        .try_acquire_owned()
        .map_err(admission_error)?;
    let request_id = s.next_request_id.fetch_add(1, Ordering::Relaxed) + 1;
    let (chat_req, mut meta) = crate::responses_api::translate_responses_to_chat_with_thinking(
        &body,
        &s.model_name,
        &s.response_store,
        caller_scope.as_deref(),
        request_id,
        s.worker.chat_template.requires_thinking(),
    )
    .map_err(responses_api_err)?;
    let prep_state = s.clone();
    let mut prepared = cpu_with(
        &s,
        move || prepare(&prep_state, chat_req, true, PrepareMode::Generate),
        prepare_responses_err,
    )
    .await?;
    meta.model.clone_from(&prepared.served_model);
    meta.max_output_tokens = prepared.params.max_tokens;
    meta.temperature = f64::from(prepared.params.temperature);
    meta.top_p = f64::from(prepared.params.top_p);
    let mut log = prepared.turn_log(
        meta.response_id.clone(),
        "responses",
        s.max_healthy_model_len(),
    );
    let prompt_len = prepared.prompt.len();
    let (dp_rank, target_worker, inflight_guard) = s
        .select_worker_with_affinity(
            prepared.lora_id,
            &prepared.prompt,
            &prepared.images,
            affinity.pin_session_key.as_deref(),
            affinity.record_after_select_key.as_deref(),
        )
        .inspect_err(|_| log.finish("error", false))
        .map_err(worker_api_err)?;
    prepared.params.max_tokens = clamp_max_tokens_for_worker(
        prepared.params.max_tokens,
        prompt_len,
        target_worker.max_model_len(),
        "input",
    )
    .inspect_err(|_| log.finish("error", false))
    .map_err(prepare_responses_err)?;
    s.bind_session_to_worker_with_prompt(
        format!("resp:{}", meta.response_id),
        dp_rank,
        prepared.lora_id,
        &prepared.prompt,
        &prepared.images,
    );
    let mut generation = target_worker
        .submit_with_images_lora_and_budget_mode(
            prepared.prompt,
            prepared.images,
            prepared.params.clone(),
            prepared.constraint,
            prepared.lora_id,
            prepared.soft_output_budget,
        )
        .inspect_err(|_| log.finish("error", false))
        .map_err(worker_api_err)?;
    generation.attach_inflight_guard(inflight_guard);
    log.track_routed_usage(routed_metrics);
    log.track_cache(
        generation.cached_tokens.clone(),
        generation.cache_lookup.clone(),
    );
    if let Some(ref scope) = caller_scope {
        s.response_store.register_active(
            meta.response_id.clone(),
            scope.clone(),
            generation.cancel_handle(),
        );
    }
    let active_guard = ActiveResponseGuard {
        state: s.clone(),
        id: meta.response_id.clone(),
    };

    if meta.stream {
        let params = prepared.params;
        let parser = prepared.parser;
        let events = async_stream::stream! {
            let _admission = admission;
            let _active_guard = active_guard;
            let tokenizer = s.worker.tokenizer.as_ref().unwrap();
            let mut decoder = tokenizer.decode_stream(false);
            let mut parser = parser;
            let mut stops = StopBuffer::default();
            let mut sse = crate::responses_api::ResponsesSseFormatter::new(meta.clone());
            let mut generation = generation;
            let mut count = 0usize;
            let mut cached = 0usize;
            let mut done = false;
            let mut stopped = false;

            for (ev_name, payload) in sse.start() {
                yield Ok::<_, Infallible>(Event::default().event(ev_name).data(payload.to_string()));
            }

            while let Some(event) = generation.events.recv().await {
                match event {
                    GenerationEvent::Token { id, .. } => {
                        log.token();
                        count += 1;
                        if count >= params.min_tokens && params.is_stop_or_eos(id, &s.worker.eos_token_ids) {
                            stopped = true;
                            continue;
                        }
                        let decoded = match decoder.step(id as u32) {
                            Ok(Some(t)) => t,
                            Ok(None) => {
                                if parser.in_reasoning() {
                                    log.reasoning_token();
                                }
                                continue;
                            }
                            Err(e) => {
                                log.finish("error", false);
                                let (ev_name, payload) = responses_stream_failure(&s.response_store, &meta, caller_scope.as_deref(), &mut sse, &e.to_string());
                                yield Ok(Event::default().event(ev_name).data(payload.to_string()));
                                return;
                            }
                        };
                        let active_stops = if count >= params.min_tokens { params.stop_strings.as_slice() } else { &[] };
                        let (visible, matched) = stops.push(&decoded, active_stops);
                        let was_reasoning = parser.in_reasoning();
                        let raw_delta = parser.push_str(&visible);
                        let emitted_reasoning = raw_delta.reasoning_delta.is_some();
                        for (ev_name, payload) in sse.push_delta(raw_delta) {
                            yield Ok(Event::default().event(ev_name).data(payload.to_string()));
                        }
                        if was_reasoning && (parser.in_reasoning() || emitted_reasoning) {
                            log.reasoning_token();
                        }
                        log.set_tool_calls(parser.emitted_tool_calls_count());
                        if matched {
                            stopped = true;
                            done = true;
                            break;
                        }
                    }
                    GenerationEvent::Finished {
                        cached_tokens,
                        thinking_budget_exhausted,
                        ..
                    } => {
                        if thinking_budget_exhausted {
                            log.mark_thinking_budget_exhausted();
                        }
                        cached = cached_tokens;
                        done = true;
                        break;
                    }
                    GenerationEvent::Error(err) => {
                        log.finish("error", false);
                        let msg = err.to_string();
                        let (ev_name, payload) = responses_stream_failure(&s.response_store, &meta, caller_scope.as_deref(), &mut sse, &msg);
                        yield Ok(Event::default().event(ev_name).data(payload.to_string()));
                        return;
                    }
                }
            }
            cached = cached.max(generation.cached_tokens.load(Ordering::Acquire) as usize);
            let hit_limit = generation.hit_limit.load(Ordering::Acquire);
            drop(generation);
            if !done {
                log.finish("error", false);
                let (ev_name, payload) = responses_stream_failure(&s.response_store, &meta, caller_scope.as_deref(), &mut sse, "engine stream closed before completion");
                yield Ok(Event::default().event(ev_name).data(payload.to_string()));
                return;
            }
            let tail = std::mem::take(&mut stops.pending);
            if !tail.is_empty() {
                for (ev_name, payload) in sse.push_delta(parser.push_str(&tail)) {
                    yield Ok(Event::default().event(ev_name).data(payload.to_string()));
                }
            }
            let (tail_delta, turn) = parser.finish();
            for (ev_name, payload) in sse.push_delta(tail_delta) {
                yield Ok(Event::default().event(ev_name).data(payload.to_string()));
            }
            let finish = if !turn.tool_calls.is_empty() {
                "tool_calls"
            } else if !stopped && (count >= params.max_tokens || hit_limit) {
                "length"
            } else {
                "stop"
            };
            let reasoning_tokens = count_reasoning_tokens(tokenizer, &turn, count);
            log.set_turn_outcome(Some(reasoning_tokens as u64), turn.tool_calls.len());
            let (end_frames, final_resp, history) =
                sse.finish_output(&turn, finish, prompt_len, cached, count, reasoning_tokens);
            let final_resp = finalize_response(&s.response_store, &meta, caller_scope.as_deref(), final_resp, history);
            for (ev_name, payload) in end_frames {
                yield Ok(Event::default().event(ev_name).data(payload.to_string()));
            }
            let (ev_name, payload) = sse.terminal_response(final_resp);
            log.finish(finish, hit_limit);
            yield Ok(Event::default().event(ev_name).data(payload.to_string()));
        };
        Ok(attach_cascade_headers(
            Sse::new(events)
                .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
                .into_response(),
            cascade_decision.as_ref(),
        ))
    } else {
        let _admission = admission;
        let _active_guard = active_guard;
        let tokenizer = s.worker.tokenizer.as_ref().unwrap();
        let mut decoder = tokenizer.decode_stream(false);
        let mut parser = prepared.parser;
        let mut stops = StopBuffer::default();
        let mut generation = generation;
        let mut count = 0usize;
        let mut cached = 0usize;
        let mut done = false;
        let mut stopped = false;

        while let Some(event) = generation.events.recv().await {
            match event {
                GenerationEvent::Token { id, .. } => {
                    log.token();
                    count += 1;
                    if count >= prepared.params.min_tokens
                        && prepared.params.is_stop_or_eos(id, &s.worker.eos_token_ids)
                    {
                        stopped = true;
                        continue;
                    }
                    let decoded = match decoder.step(id as u32) {
                        Ok(Some(t)) => t,
                        Ok(None) => continue,
                        Err(e) => {
                            log.finish("error", false);
                            return responses_sync_failure(
                                &s.response_store,
                                &meta,
                                caller_scope.as_deref(),
                                error(StatusCode::INTERNAL_SERVER_ERROR, e),
                            );
                        }
                    };
                    let active_stops = if count >= prepared.params.min_tokens {
                        prepared.params.stop_strings.as_slice()
                    } else {
                        &[]
                    };
                    let (visible, matched) = stops.push(&decoded, active_stops);
                    let was_reasoning = parser.in_reasoning();
                    let _ = parser.push_str(&visible);
                    if was_reasoning && parser.in_reasoning() {
                        log.reasoning_token();
                    }
                    log.set_tool_calls(parser.emitted_tool_calls_count());
                    if matched {
                        stopped = true;
                        done = true;
                        break;
                    }
                }
                GenerationEvent::Finished {
                    cached_tokens,
                    thinking_budget_exhausted,
                    ..
                } => {
                    if thinking_budget_exhausted {
                        log.mark_thinking_budget_exhausted();
                    }
                    cached = cached_tokens;
                    done = true;
                    break;
                }
                GenerationEvent::Error(err) => {
                    log.finish("error", false);
                    return responses_sync_failure(
                        &s.response_store,
                        &meta,
                        caller_scope.as_deref(),
                        worker_api_err(err),
                    );
                }
            }
        }
        cached = cached.max(generation.cached_tokens.load(Ordering::Acquire) as usize);
        let hit_limit = generation.hit_limit.load(Ordering::Acquire);
        drop(generation);
        if !done {
            log.finish("error", false);
            return responses_sync_failure(
                &s.response_store,
                &meta,
                caller_scope.as_deref(),
                error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "engine stream closed before completion",
                ),
            );
        }
        let tail = std::mem::take(&mut stops.pending);
        if !tail.is_empty() {
            let _ = parser.push_str(&tail);
        }
        let (_, turn) = parser.finish();
        let finish = if !turn.tool_calls.is_empty() {
            "tool_calls"
        } else if !stopped && (count >= prepared.params.max_tokens || hit_limit) {
            "length"
        } else {
            "stop"
        };
        let reasoning_tokens = count_reasoning_tokens(tokenizer, &turn, count);
        log.set_turn_outcome(Some(reasoning_tokens as u64), turn.tool_calls.len());
        let (resp, history) = crate::responses_api::build_response_object(
            &meta,
            &turn,
            finish,
            prompt_len,
            cached,
            count,
            reasoning_tokens,
        );
        let resp = finalize_response(
            &s.response_store,
            &meta,
            caller_scope.as_deref(),
            resp,
            history,
        );
        log.finish(finish, hit_limit);
        Ok(attach_cascade_headers(
            Json(resp).into_response(),
            cascade_decision.as_ref(),
        ))
    }
}

async fn anthropic_messages(
    State(s): State<Arc<OpenAiServerState>>,
    request: Request,
) -> Result<Response, ApiError> {
    let bypass_router = request
        .headers()
        .get("x-warp34-bypass-router")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let header_session = request
        .headers()
        .get("x-session-id")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(|s| format!("sess:{s}"));
    // Client beta negotiation (e.g. `context-1m-2025-08-07`, interleaved thinking) must survive an
    // Anthropic-native cloud spill; read it before the request body is consumed.
    let anthropic_beta = request
        .headers()
        .get("anthropic-beta")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    let mut body = read_json(&s, request).await.map_err(to_anthropic_err)?;
    let (outcome, affinity) = s
        .maybe_cascade_route(
            crate::cascade_router::input::ApiProtocol::AnthropicMessages,
            bypass_router,
            header_session,
            false,
            None,
            anthropic_beta.as_deref(),
            &mut body,
        )
        .await
        .map_err(to_anthropic_err)?;
    let (cascade_decision, routed_metrics) = match outcome {
        Some(ArcRouteOutcome::Proxied(resp)) => return Ok(resp),
        Some(ArcRouteOutcome::Local { decision, metrics }) => (decision, Some(metrics)),
        None => (None, None),
    };
    let admission = s
        .admission
        .clone()
        .try_acquire_owned()
        .map_err(|err| to_anthropic_err(admission_error(err)))?;
    let request_id = s.next_request_id.fetch_add(1, Ordering::Relaxed) + 1;
    let (chat_req, mut meta) = crate::anthropic_api::translate_anthropic_to_chat_with_thinking(
        &body,
        &s.model_name,
        request_id,
        true,
        s.worker.chat_template.requires_thinking(),
    )
    .map_err(|e| anthropic_api_err(StatusCode::BAD_REQUEST, e))?;
    let prep_state = s.clone();
    let mut prepared = cpu_with(
        &s,
        move || prepare(&prep_state, chat_req, true, PrepareMode::Generate),
        prepare_anthropic_err,
    )
    .await?;
    meta.model.clone_from(&prepared.served_model);
    let mut log = prepared.turn_log(
        meta.message_id.clone(),
        "anthropic",
        s.max_healthy_model_len(),
    );
    let prompt_len = prepared.prompt.len();
    let (_dp_rank, target_worker, inflight_guard) = s
        .select_worker_with_affinity(
            prepared.lora_id,
            &prepared.prompt,
            &prepared.images,
            affinity.pin_session_key.as_deref(),
            affinity.record_after_select_key.as_deref(),
        )
        .inspect_err(|_| log.finish("error", false))
        .map_err(worker_anthropic_err)?;
    prepared.params.max_tokens = clamp_max_tokens_for_worker(
        prepared.params.max_tokens,
        prompt_len,
        target_worker.max_model_len(),
        "messages",
    )
    .inspect_err(|_| log.finish("error", false))
    .map_err(prepare_anthropic_err)?;
    let mut generation = target_worker
        .submit_with_images_lora_and_budget_mode(
            prepared.prompt,
            prepared.images,
            prepared.params.clone(),
            prepared.constraint,
            prepared.lora_id,
            prepared.soft_output_budget,
        )
        .inspect_err(|_| log.finish("error", false))
        .map_err(worker_anthropic_err)?;
    generation.attach_inflight_guard(inflight_guard);
    log.track_routed_usage(routed_metrics);
    log.track_cache(
        generation.cached_tokens.clone(),
        generation.cache_lookup.clone(),
    );

    if meta.stream {
        let params = prepared.params;
        let parser = prepared.parser;
        let events = async_stream::stream! {
            let _admission = admission;
            let tokenizer = s.worker.tokenizer.as_ref().unwrap();
            let mut decoder = tokenizer.decode_stream(false);
            let mut parser = parser;
            let mut stops = StopBuffer::default();
            let mut sse = crate::anthropic_api::AnthropicSseFormatter::new(meta, prompt_len);
            let mut generation = generation;
            let mut count = 0usize;
            let mut cached = 0usize;
            let mut done = false;
            let mut stopped = false;
            let mut matched_stop: Option<String> = None;

            while let Some(event) = generation.events.recv().await {
                match event {
                    GenerationEvent::Token { id, .. } => {
                        log.token();
                        count += 1;
                        cached = cached.max(generation.cached_tokens.load(Ordering::Acquire) as usize);
                        for (ev_name, payload) in sse.ensure_started(cached) {
                            yield Ok::<_, Infallible>(Event::default().event(ev_name).data(payload.to_string()));
                        }
                        if count >= params.min_tokens && params.is_stop_or_eos(id, &s.worker.eos_token_ids) {
                            stopped = true;
                            continue;
                        }
                        let decoded = match decoder.step(id as u32) {
                            Ok(Some(t)) => t,
                            Ok(None) => {
                                if parser.in_reasoning() {
                                    log.reasoning_token();
                                }
                                continue;
                            }
                            Err(e) => {
                                log.finish("error", false);
                                let (ev_name, payload) = crate::anthropic_api::AnthropicSseFormatter::error_event(&e.to_string());
                                yield Ok(Event::default().event(ev_name).data(payload.to_string()));
                                return;
                            }
                        };
                        let active_stops = if count >= params.min_tokens { params.stop_strings.as_slice() } else { &[] };
                        let (visible, m_stop) = stops.push_matched(&decoded, active_stops);
                        let was_reasoning = parser.in_reasoning();
                        let raw_delta = parser.push_str(&visible);
                        let emitted_reasoning = raw_delta.reasoning_delta.is_some();
                        for (ev_name, payload) in sse.push_delta(raw_delta, cached) {
                            yield Ok(Event::default().event(ev_name).data(payload.to_string()));
                        }
                        if was_reasoning && (parser.in_reasoning() || emitted_reasoning) {
                            log.reasoning_token();
                        }
                        log.set_tool_calls(parser.emitted_tool_calls_count());
                        if let Some(seq) = m_stop {
                            matched_stop = Some(seq);
                            stopped = true;
                            done = true;
                            break;
                        }
                    }
                    GenerationEvent::Finished {
                        cached_tokens,
                        thinking_budget_exhausted,
                        ..
                    } => {
                        if thinking_budget_exhausted {
                            log.mark_thinking_budget_exhausted();
                        }
                        cached = cached.max(cached_tokens);
                        done = true;
                        break;
                    }
                    GenerationEvent::Error(err) => {
                        log.finish("error", false);
                        let msg = err.to_string();
                        let (ev_name, payload) = crate::anthropic_api::AnthropicSseFormatter::error_event(&msg);
                        yield Ok(Event::default().event(ev_name).data(payload.to_string()));
                        return;
                    }
                }
            }
            cached = cached.max(generation.cached_tokens.load(Ordering::Acquire) as usize);
            let hit_limit = generation.hit_limit.load(Ordering::Acquire);
            drop(generation);
            if !done {
                log.finish("error", false);
                let (ev_name, payload) = crate::anthropic_api::AnthropicSseFormatter::error_event(
                    "engine stream closed before completion",
                );
                yield Ok(Event::default().event(ev_name).data(payload.to_string()));
                return;
            }
            let tail = std::mem::take(&mut stops.pending);
            if !tail.is_empty() {
                for (ev_name, payload) in sse.push_delta(parser.push_str(&tail), cached) {
                    yield Ok(Event::default().event(ev_name).data(payload.to_string()));
                }
            }
            let (tail_delta, turn) = parser.finish();
            for (ev_name, payload) in sse.push_delta(tail_delta, cached) {
                yield Ok(Event::default().event(ev_name).data(payload.to_string()));
            }
            let reasoning_override = turn
                .reasoning_content
                .as_deref()
                .is_none_or(str::is_empty)
                .then_some(0);
            log.set_turn_outcome(reasoning_override, turn.tool_calls.len());
            let finish = if !turn.tool_calls.is_empty() {
                "tool_calls"
            } else if !stopped && (count >= params.max_tokens || hit_limit) {
                "length"
            } else {
                "stop"
            };
            for (ev_name, payload) in sse.finish(&turn, finish, matched_stop.as_deref(), cached, count) {
                if ev_name == "message_delta" {
                    let (reason, _) = crate::anthropic_api::resolve_stop_reason(&turn, finish, matched_stop.as_deref());
                    log.finish(reason, hit_limit);
                }
                yield Ok(Event::default().event(ev_name).data(payload.to_string()));
            }
        };
        Ok(attach_cascade_headers(
            Sse::new(events)
                .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
                .into_response(),
            cascade_decision.as_ref(),
        ))
    } else {
        let _admission = admission;
        let tokenizer = s.worker.tokenizer.as_ref().unwrap();
        let mut decoder = tokenizer.decode_stream(false);
        let mut parser = prepared.parser;
        let mut stops = StopBuffer::default();
        let mut generation = generation;
        let mut count = 0usize;
        let mut cached = 0usize;
        let mut done = false;
        let mut stopped = false;
        let mut matched_stop: Option<String> = None;

        while let Some(event) = generation.events.recv().await {
            match event {
                GenerationEvent::Token { id, .. } => {
                    log.token();
                    count += 1;
                    if count >= prepared.params.min_tokens
                        && prepared.params.is_stop_or_eos(id, &s.worker.eos_token_ids)
                    {
                        stopped = true;
                        continue;
                    }
                    let decoded = match decoder.step(id as u32) {
                        Ok(Some(t)) => t,
                        Ok(None) => {
                            if parser.in_reasoning() {
                                log.reasoning_token();
                            }
                            continue;
                        }
                        Err(e) => {
                            log.finish("error", false);
                            return Err(anthropic_api_err(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                crate::anthropic_api::AnthropicApiError::api_error(e.to_string()),
                            ));
                        }
                    };
                    let active_stops = if count >= prepared.params.min_tokens {
                        prepared.params.stop_strings.as_slice()
                    } else {
                        &[]
                    };
                    let (visible, m_stop) = stops.push_matched(&decoded, active_stops);
                    let was_reasoning = parser.in_reasoning();
                    let raw_delta = parser.push_str(&visible);
                    if was_reasoning
                        && (parser.in_reasoning() || raw_delta.reasoning_delta.is_some())
                    {
                        log.reasoning_token();
                    }
                    log.set_tool_calls(parser.emitted_tool_calls_count());
                    if let Some(seq) = m_stop {
                        matched_stop = Some(seq);
                        stopped = true;
                        done = true;
                        break;
                    }
                }
                GenerationEvent::Finished {
                    cached_tokens,
                    thinking_budget_exhausted,
                    ..
                } => {
                    if thinking_budget_exhausted {
                        log.mark_thinking_budget_exhausted();
                    }
                    cached = cached_tokens;
                    done = true;
                    break;
                }
                GenerationEvent::Error(err) => {
                    log.finish("error", false);
                    return Err(worker_anthropic_err(err));
                }
            }
        }
        cached = cached.max(generation.cached_tokens.load(Ordering::Acquire) as usize);
        let hit_limit = generation.hit_limit.load(Ordering::Acquire);
        drop(generation);
        if !done {
            log.finish("error", false);
            return Err(anthropic_api_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                crate::anthropic_api::AnthropicApiError::api_error(
                    "engine stream closed before completion",
                ),
            ));
        }
        let tail = std::mem::take(&mut stops.pending);
        if !tail.is_empty() {
            let _ = parser.push_str(&tail);
        }
        let (_, turn) = parser.finish();
        let reasoning_override = turn
            .reasoning_content
            .as_deref()
            .is_none_or(str::is_empty)
            .then_some(0);
        log.set_turn_outcome(reasoning_override, turn.tool_calls.len());
        let finish = if !turn.tool_calls.is_empty() {
            "tool_calls"
        } else if !stopped && (count >= prepared.params.max_tokens || hit_limit) {
            "length"
        } else {
            "stop"
        };
        let msg = crate::anthropic_api::build_anthropic_message(
            &meta,
            &turn,
            finish,
            matched_stop.as_deref(),
            prompt_len,
            cached,
            count,
        );
        let (reason, _) =
            crate::anthropic_api::resolve_stop_reason(&turn, finish, matched_stop.as_deref());
        log.finish(reason, hit_limit);
        Ok(attach_cascade_headers(
            Json(msg).into_response(),
            cascade_decision.as_ref(),
        ))
    }
}

use super::decision_http::{decisions_adapter, systemone_decide};

pub(super) async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("SIGTERM handler");
        tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = terminate.recv() => {} }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

pub(super) async fn serve_with_graceful_shutdown(
    listener: tokio::net::TcpListener,
    app: Router,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
    on_shutdown: impl FnOnce() + Send,
) -> std::io::Result<()> {
    use axum::serve::ListenerExt;
    use std::future::IntoFuture;
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel();
    let listener = listener.tap_io(|tcp_stream| {
        let _ = tcp_stream.set_nodelay(true);
    });
    let mut serving = Box::pin(
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stop_rx.await;
            })
            .into_future(),
    );
    tokio::select! {
        result = &mut serving => result,
        _ = shutdown => {
            on_shutdown();
            // Existing generations can complete while HTTP drains. Callers cancel
            // remaining worker activity once draining finishes or hits its deadline.
            let _ = stop_tx.send(());
            tokio::time::timeout(Duration::from_secs(30), &mut serving)
                .await
                .map_err(|_| std::io::Error::other("HTTP graceful shutdown deadline exceeded"))
                .and_then(|result| result)
        }
    }
}

pub async fn serve(
    listener: tokio::net::TcpListener,
    state: Arc<OpenAiServerState>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let drain_state = state.clone();
    // Sample telemetry into the server-side history ring every 2s so the dashboard can backfill
    // the chart window after a background tab, refresh, or late open (issue #30). Runs for the
    // server lifetime and is aborted once serving drains.
    let sampler_state = state.clone();
    let sampler = tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(2));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tick.tick().await;
            sampler_state
                .metrics_history
                .push(metrics_snapshot_json(&sampler_state));
        }
    });
    let result =
        serve_with_graceful_shutdown(listener, router(state.clone()), shutdown, move || {
            for w in drain_state.all_workers() {
                w.stats.telemetry.set_status("stopping");
            }
            drain_state.admission.close();
            drain_state.preprocessing.close();
        })
        .await;
    sampler.abort();
    state.shutdown_all().await.map_err(std::io::Error::other)?;
    result
}
/// Format only deployment state, never credentials or user-supplied hostnames.
pub(crate) fn serve_exposure_notice(
    addr: std::net::SocketAddr,
    auth_enabled: bool,
    webui: bool,
) -> String {
    let auth = if auth_enabled { "enabled" } else { "disabled" };
    let ui = if webui {
        "webui enabled and unauthenticated"
    } else {
        "webui disabled (API and metrics remain available)"
    };
    let warning = if addr.ip().is_loopback() {
        ""
    } else {
        "WARNING: non-loopback listener exposes public endpoints; "
    };
    format!(
        "[warp34 serve] {warning}ready on http://{addr}; API auth {auth} (all API operations including aliases); metrics (/metrics, /api/metrics, and /api/metrics/history) and minimal health are unauthenticated; {ui}"
    )
}

pub fn run_blocking_server(addr: &str, state: Arc<OpenAiServerState>) -> std::io::Result<()> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async {
        let listener = match tokio::net::TcpListener::bind(addr).await {
            Ok(listener) => listener,
            Err(error) => {
                state.shutdown_all().await.map_err(std::io::Error::other)?;
                return Err(error);
            }
        };
        eprintln!(
            "{}",
            serve_exposure_notice(listener.local_addr()?, state.api_key.is_some(), state.webui)
        );
        serve(listener, state, shutdown_signal()).await
    })
}

#[cfg(test)]
mod muse_glimmer_http_tests {
    use super::*;

    fn dummy_img(grid_h: usize, grid_w: usize) -> crate::vision::PreprocessedImage {
        crate::vision::PreprocessedImage {
            patches_f32: Vec::new().into(),
            grid_thw: [1, grid_h, grid_w],
            content_hash: 0,
            ingress_reservation: None,
        }
    }

    #[test]
    fn expand_muse_glimmer_image_tokens_matches_or_errors_on_mismatch() {
        let vcfg = crate::vision::VisionConfig {
            depth: 1,
            hidden_size: 1536,
            intermediate_size: 8960,
            num_heads: 16,
            in_channels: 3,
            patch_size: 14,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            num_position_embeddings: 1024,
            out_hidden_size: 6144,
            hidden_act: "gelu".to_string(),
            deepstack_visual_indexes: Vec::new(),
            image_token_id: 200_092,
            vision_start_token_id: -1,
            vision_end_token_id: -1,
            is_muse_glimmer: true,
            projector_hidden_size: 4096,
            pos_emb_height: 32,
            pos_emb_width: 32,
            use_ij_pos_encoding: true,
            layer_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            layer_types: vec!["full_attention".to_string()],
        };

        // 4x4 patches with merge=2 -> 4 merged tokens
        let img = dummy_img(4, 4);
        let ok = expand_muse_glimmer_image_tokens(
            vec![1, 200_092, 2],
            std::slice::from_ref(&img),
            &vcfg,
        )
        .expect("exact placeholder count");
        assert_eq!(ok, vec![1, 200_092, 200_092, 200_092, 200_092, 2]);

        // Extra placeholder -> error
        assert!(
            expand_muse_glimmer_image_tokens(
                vec![1, 200_092, 200_092, 2],
                std::slice::from_ref(&img),
                &vcfg,
            )
            .is_err()
        );

        // Missing placeholder -> error
        assert!(
            expand_muse_glimmer_image_tokens(vec![1, 2], std::slice::from_ref(&img), &vcfg)
                .is_err()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{StopBuffer, admission_error, json, to_anthropic_err, worker_api_err};
    use crate::engine_worker::WorkerError;
    use crate::parser::Qwen3Parser;
    use axum::http::StatusCode;

    #[test]
    fn metrics_history_ring_buffers_capacity_and_order() {
        let history = super::MetricsHistory::new();
        assert_eq!(history.serialized(), "[]");
        for i in 0..200 {
            history.push(json!({ "i": i }));
        }
        // Assert against the exact payload the endpoint serves.
        let snaps: Vec<serde_json::Value> = serde_json::from_str(&history.serialized()).unwrap();
        assert_eq!(snaps.len(), super::MetricsHistory::CAPACITY);
        // Oldest samples are evicted; the newest are retained in order.
        assert_eq!(snaps[0]["i"], 200 - super::MetricsHistory::CAPACITY);
        assert_eq!(snaps.last().unwrap()["i"], 199);
    }

    #[test]
    fn stop_holdback_handles_every_utf8_split_and_overlaps() {
        let input = "hello 🛑END trailing";
        for (split, _) in input.char_indices() {
            let mut b = StopBuffer::default();
            let stops = vec!["🛑END".to_string(), "ENDING".to_string()];
            let (mut visible, done) = b.push(&input[..split], &stops);
            if !done {
                let (tail, done) = b.push(&input[split..], &stops);
                visible.push_str(&tail);
                assert!(done);
            }
            assert_eq!(visible, "hello ");
        }
    }

    #[test]
    fn telemetry_http_filter_excludes_scrapes_status_static_and_token_counts() {
        use axum::http::Method;
        for path in [
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/responses",
            "/v1/messages",
            "/systemone",
            "/v1/systemone",
            "/decisions",
            "/v1/decisions",
        ] {
            assert!(super::is_inference_endpoint(&Method::POST, path));
            assert!(!super::is_inference_endpoint(&Method::GET, path));
        }
        for path in [
            "/",
            "/metrics",
            "/api/metrics",
            "/health",
            "/assets/app.js",
            "/tokenize",
            "/v1/messages/count_tokens",
            "/v1/responses/input_tokens",
            "/v1/responses/123/cancel",
        ] {
            assert!(!super::is_inference_endpoint(&Method::POST, path));
            assert!(!super::is_inference_endpoint(&Method::GET, path));
        }
    }

    #[tokio::test]
    async fn responses_failure_paths_distinguish_explicit_cancel_from_transport_failure() {
        use crate::responses_api::{
            ResponseStore, ResponsesSseFormatter, translate_responses_to_chat,
        };
        use serde_json::{Value, json};
        use std::sync::{Arc, atomic::AtomicBool};
        for streaming in [false, true] {
            for explicit_cancel in [false, true] {
                let store = ResponseStore::default();
                let (_, meta) = translate_responses_to_chat(
                    &json!({"input": "hi", "store": true}),
                    "q",
                    &store,
                    Some("owner"),
                    1,
                )
                .unwrap();
                // The worker flag is also set on backpressure/disconnect. It must
                // not itself turn a transport error into explicit cancellation.
                store.register_active(
                    meta.response_id.clone(),
                    "owner".into(),
                    Arc::new(AtomicBool::new(true)),
                );
                let cancelled =
                    explicit_cancel.then(|| store.cancel(&meta.response_id, "owner").unwrap());
                if streaming {
                    let mut formatter = ResponsesSseFormatter::new(meta.clone());
                    let (event, payload) = super::responses_stream_failure(
                        &store,
                        &meta,
                        Some("owner"),
                        &mut formatter,
                        "channel closed",
                    );
                    if let Some(ref cancelled) = cancelled {
                        assert_eq!(event, "response.cancelled");
                        assert_eq!(&payload["response"], cancelled);
                    } else {
                        assert_eq!(event, "response.failed");
                        assert_eq!(payload["response"]["error"]["message"], "channel closed");
                    }
                } else {
                    let result = super::responses_sync_failure(
                        &store,
                        &meta,
                        Some("owner"),
                        super::error(StatusCode::INTERNAL_SERVER_ERROR, "channel closed"),
                    );
                    if let Some(ref cancelled) = cancelled {
                        let response = result.unwrap();
                        assert_eq!(response.status(), StatusCode::OK);
                        let bytes = axum::body::to_bytes(response.into_body(), 4096)
                            .await
                            .unwrap();
                        assert_eq!(&serde_json::from_slice::<Value>(&bytes).unwrap(), cancelled);
                    } else {
                        assert_eq!(result.unwrap_err().0, StatusCode::INTERNAL_SERVER_ERROR);
                    }
                }
                assert_eq!(store.get_response(&meta.response_id, "owner"), cancelled);
            }
        }
    }

    #[tokio::test]
    async fn readiness_is_unavailable_without_exposing_panic_diagnostics() {
        use axum::body::to_bytes;
        assert_eq!(
            super::health_response(false, false).status(),
            StatusCode::OK
        );
        let stopping = super::health_response(false, true);
        assert_eq!(stopping.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(stopping.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(body["status"], "stopping");
        let failed = super::health_response(true, true);
        assert_eq!(failed.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(failed.into_body(), 4096).await.unwrap()).unwrap();
        assert_eq!(body, serde_json::json!({"status": "error"}));
    }

    #[test]
    fn admission_distinguishes_capacity_from_shutdown() {
        let (status, body) = admission_error(tokio::sync::TryAcquireError::NoPermits);
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(body.0["error"]["type"], "rate_limit_error");
        let (status, body) = admission_error(tokio::sync::TryAcquireError::Closed);
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body.0["error"]["type"], "server_error");
    }

    #[test]
    fn worker_api_err_maps_openai_and_anthropic_status_codes_and_types() {
        let (st, body) =
            worker_api_err(WorkerError::overload("engine admission capacity exceeded"));
        assert_eq!(st, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(body.0["error"]["type"], "rate_limit_error");

        let (ast, abody) = to_anthropic_err((st, body));
        assert_eq!(ast, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(abody.0["error"]["type"], "overloaded_error");

        let (st, body) = worker_api_err(WorkerError::invalid_request(
            "invalid tokens or request exceeds KV capacity",
        ));
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(body.0["error"]["type"], "invalid_request_error");

        let (ast, abody) = to_anthropic_err((st, body));
        assert_eq!(ast, StatusCode::BAD_REQUEST);
        assert_eq!(abody.0["error"]["type"], "invalid_request_error");

        let (st, body) = worker_api_err(WorkerError::worker_panicked("boom"));
        assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body.0["error"]["type"], "server_error");

        let (ast, abody) = to_anthropic_err((st, body));
        assert_eq!(ast, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(abody.0["error"]["type"], "api_error");
    }

    #[test]
    fn chat_completions_delta_value_streams_incremental_tool_call_chunks() {
        let tools = vec![json!({"function":{"name":"write","parameters":{
            "type":"object",
            "properties":{
                "path":{"type":"string"},
                "content":{"type":"string"}
            }
        }}})];
        let mut parser = Qwen3Parser::with_tools(false, &tools).unwrap();
        let mut tool_index = 0usize;
        let mut chunks = Vec::new();
        for piece in [
            "<tool_call>\n<function=write>\n<parameter=path>\nsrc/",
            "scene.js\n</parameter>\n<parameter=content>\nhello",
            " world\n</parameter>\n</function>\n</tool_call>",
        ] {
            let v = super::delta_value(parser.push_str(piece), &mut tool_index);
            if v != json!({}) {
                chunks.push(v);
            }
        }
        let (final_d, turn) = parser.finish();
        let vf = super::delta_value(final_d, &mut tool_index);
        if vf != json!({}) {
            chunks.push(vf);
        }
        assert_eq!(tool_index, 1);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0]["tool_calls"][0]["index"], 0);
        assert_eq!(
            chunks[0]["tool_calls"][0]["id"].as_str(),
            Some(turn.tool_calls[0].id.as_str())
        );
        assert_eq!(chunks[0]["tool_calls"][0]["type"], "function");
        assert_eq!(chunks[0]["tool_calls"][0]["function"]["name"], "write");
        for later in &chunks[1..] {
            assert_eq!(later["tool_calls"][0]["index"], 0);
            assert!(later["tool_calls"][0].get("id").is_none());
            assert!(later["tool_calls"][0].get("type").is_none());
            assert!(later["tool_calls"][0]["function"].get("name").is_none());
        }
        let joined_args: String = chunks
            .iter()
            .filter_map(|c| c["tool_calls"][0]["function"]["arguments"].as_str())
            .collect();
        assert_eq!(joined_args, turn.tool_calls[0].function.arguments);
        assert_eq!(
            joined_args,
            r#"{"path":"src/scene.js","content":"hello world"}"#
        );
    }

    #[test]
    fn clamp_max_tokens_for_worker_rejects_prompt_at_or_above_worker_capacity() {
        assert_eq!(
            super::clamp_max_tokens_for_worker(4096, 12_000, 16_384, "messages").unwrap(),
            4096
        );
        assert_eq!(
            super::clamp_max_tokens_for_worker(8192, 12_000, 16_384, "messages").unwrap(),
            4384
        );
        let err_eq =
            super::clamp_max_tokens_for_worker(256, 16_384, 16_384, "messages").unwrap_err();
        let (st, body) = super::prepare_openai_err(err_eq);
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(body.0["error"]["code"], "context_length_exceeded");
        let err_gt = super::clamp_max_tokens_for_worker(256, 20_000, 16_384, "input").unwrap_err();
        let (rst, _) = super::prepare_responses_err(err_gt);
        assert_eq!(rst, StatusCode::BAD_REQUEST);
    }

    fn ascii_chatml_tokenizer() -> tokenizers::Tokenizer {
        use tokenizers::{
            AddedToken, Tokenizer,
            models::bpe::{BPE, Vocab},
        };
        let mut vocab = Vocab::default();
        vocab.insert("[UNK]".to_owned(), 0);
        for (next_id, ch) in (1u32..).zip(
            ['\t', '\n', '\r']
                .into_iter()
                .chain((0x20u8..=0x7eu8).map(|b| b as char)),
        ) {
            vocab.insert(ch.to_string(), next_id);
        }
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .unk_token("[UNK]".to_owned())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(bpe);
        let added: Vec<AddedToken> = [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
        ]
        .into_iter()
        .map(|s| AddedToken::from(s, true))
        .collect();
        tok.add_special_tokens(&added);
        tok
    }

    #[tokio::test]
    async fn local_token_totals_are_independent_of_http_protocol_and_streaming() {
        use axum::{
            body::Body,
            extract::{Request, State},
        };
        let tok = ascii_chatml_tokenizer();
        let ids = vec![tok.token_to_id("x").unwrap() as i32, 0]; // Includes a hidden EOS.
        let worker = crate::engine_worker::EngineWorker::for_test(
            tok,
            crate::chatml::ChatTemplate::default_qwen(),
        )
        .with_test_output(ids);
        let state = super::OpenAiServerState::with_worker("model".into(), worker, false);
        let messages = json!([{"role":"user", "content":"Say x"}]);
        for (path, body) in [
            ("chat", json!({"messages":messages,"max_tokens":2})),
            ("completions", json!({"prompt":"Say x","max_tokens":2})),
            (
                "responses",
                json!({"input":"Say x","max_output_tokens":2,"store":false}),
            ),
            (
                "messages",
                json!({"messages":messages,"model":"model","max_tokens":2}),
            ),
        ] {
            let mut expected_prompt = None;
            for stream in [false, true] {
                let mut body = body.clone();
                body["stream"] = json!(stream);
                let before = state.snapshot_metrics();
                let req = Request::new(Body::from(body.to_string()));
                let app = State(state.clone());
                let response = match path {
                    "chat" => super::chat(app, req).await,
                    "completions" => super::completion(app, req).await,
                    "responses" => super::responses_create(app, req).await,
                    _ => super::anthropic_messages(app, req).await,
                }
                .unwrap();
                let bytes = super::to_bytes(response.into_body(), 1024 * 1024)
                    .await
                    .unwrap();
                if !stream {
                    let usage =
                        &serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()["usage"];
                    expected_prompt = usage["input_tokens"]
                        .as_u64()
                        .or(usage["prompt_tokens"].as_u64());
                }
                let after = state.snapshot_metrics();
                assert_eq!(
                    after.requests.submitted - before.requests.submitted,
                    1,
                    "{path}"
                );
                assert_eq!(
                    after.tokens.prompt - before.tokens.prompt,
                    expected_prompt.unwrap(),
                    "{path}"
                );
                assert_eq!(
                    after.tokens.generated - before.tokens.generated,
                    2,
                    "{path}"
                );
            }
        }
    }

    #[tokio::test]
    async fn cascade_local_row_only_counts_router_aliases_across_protocols() {
        use crate::cascade_router::{CascadeRouter, CascadeRouterConfig};
        use axum::{
            body::Body,
            extract::{Request, State},
        };
        let tok = ascii_chatml_tokenizer();
        let ids = vec![tok.token_to_id("x").unwrap() as i32, 0];
        let worker = crate::engine_worker::EngineWorker::for_test(
            tok,
            crate::chatml::ChatTemplate::default_qwen(),
        )
        .with_test_output(ids);
        let mut state = super::OpenAiServerState::with_worker("model".into(), worker, false);
        let router = std::sync::Arc::new(
            CascadeRouter::load(CascadeRouterConfig {
                cloud_model: None,
                local_base_effort: "none".into(),
                offline: true,
                reassess_interval: 0,
                escalate_rules: vec![],
            })
            .unwrap(),
        );
        std::sync::Arc::get_mut(&mut state).unwrap().cascade_router = Some(router.clone());
        let messages = json!([{"role":"user", "content":"Say x"}]);
        let mut expected = (0, 0, 0);
        for (api, body) in [
            ("chat", json!({"messages":messages,"max_tokens":2})),
            ("responses", json!({"input":"Say x","max_output_tokens":2})),
            ("messages", json!({"messages":messages,"max_tokens":2})),
        ] {
            let mut input = 0;
            for (model, stream, bypass) in [
                ("router", false, false),
                ("auto", true, false),
                ("model", false, false),
                ("router", true, true),
            ] {
                let mut body = body.clone();
                body["model"] = json!(model);
                body["stream"] = json!(stream);
                let mut req = Request::new(Body::from(body.to_string()));
                if bypass {
                    req.headers_mut()
                        .insert("x-warp34-bypass-router", "1".parse().unwrap());
                }
                let app = State(state.clone());
                let response = match api {
                    "chat" => super::chat(app, req).await,
                    "responses" => super::responses_create(app, req).await,
                    _ => super::anthropic_messages(app, req).await,
                }
                .unwrap();
                let bytes = super::to_bytes(response.into_body(), 1024 * 1024)
                    .await
                    .unwrap();
                if !stream && model == "router" {
                    let usage =
                        &serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()["usage"];
                    input = usage["input_tokens"]
                        .as_u64()
                        .or(usage["prompt_tokens"].as_u64())
                        .unwrap();
                    assert!(input > 0);
                }
                if model != "model" && !bypass {
                    expected = (expected.0 + 1, expected.1 + input, expected.2 + 2);
                }
                let snap = router.metrics().snapshot();
                let local = &snap.models[0];
                assert_eq!(
                    (local.requests, local.prompt_tokens, local.completion_tokens),
                    expected,
                    "{api}: {model}, stream={stream}, bypass={bypass}"
                );
            }
        }
    }

    fn bonsai_test_template() -> crate::chatml::ChatTemplate {
        crate::chatml::ChatTemplate::from_source(
            concat!(
                "{%- set reasoning_instructions = '' %}\n",
                "{%- if enable_thinking is undefined or enable_thinking is true %}\n",
                "    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}\n",
                "    {%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}\n",
                "        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) }}\n",
                "    {%- endif %}\n",
                "    {%- if resolved_reasoning_effort == 'xhigh' %}\n",
                "        {%- set reasoning_instructions = 'Reasoning effort is set to xhigh.' %}\n",
                "    {%- elif resolved_reasoning_effort == 'low' %}\n",
                "        {%- set reasoning_instructions = 'Reasoning effort is set to low.' %}\n",
                "    {%- endif %}\n",
                "{%- endif %}\n",
                "{%- if reasoning_instructions %}<|im_start|>system\n{{ reasoning_instructions }}<|im_end|>\n{%- endif %}",
                "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}",
                "{%- if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}{%- endif %}"
            ),
            "bonsai-test",
        )
        .unwrap()
    }

    fn sampling_state(startup_seed: Option<u64>) -> std::sync::Arc<super::OpenAiServerState> {
        super::OpenAiServerState::with_workers(
            "model".into(),
            crate::engine_worker::EngineWorker::for_test(
                ascii_chatml_tokenizer(),
                crate::chatml::ChatTemplate::default_qwen(),
            ),
            Vec::new(),
            crate::dp_router::DpRouterCore::new(1, crate::dp_router::DpRoutingPolicy::Prefix),
            false,
            super::SamplingOverrides {
                seed: startup_seed,
                ..Default::default()
            },
        )
    }

    #[test]
    fn text_requests_draw_a_new_seed_when_omitted_or_null() {
        // Exercise a reproducible sequence on this test thread.
        fastrand::seed(1);
        let state = sampling_state(None);
        let prepare_seed = |request| {
            super::prepare(&state, request, false, super::PrepareMode::Generate)
                .unwrap()
                .params
                .seed
        };
        for request in [
            json!({"prompt":"hi", "temperature":0.6}),
            json!({"prompt":"hi", "temperature":0.6, "seed":null}),
        ] {
            let first = prepare_seed(request.clone());
            let second = prepare_seed(request);
            assert_ne!(first, second);
            assert!(first < 1_u64 << 53 && second < 1_u64 << 53);
            assert_eq!(prepare_seed(json!({"prompt":"hi", "seed":first})), first);
        }
    }

    #[test]
    fn text_requests_can_override_or_inherit_a_fixed_startup_seed() {
        let state = sampling_state(Some(42));
        let prepare_seed = |request| {
            super::prepare(&state, request, true, super::PrepareMode::Generate)
                .unwrap()
                .params
                .seed
        };
        let messages = json!([{"role":"user", "content":"hi"}]);
        assert_eq!(prepare_seed(json!({"messages":messages})), 42);
        assert_eq!(prepare_seed(json!({"messages":messages, "seed":null})), 42);
        assert_eq!(prepare_seed(json!({"messages":messages, "seed":0})), 0);
    }

    #[test]
    fn prepare_preserves_mandatory_thinking_across_chat_responses_and_anthropic() {
        use crate::responses_api::ResponseStore;
        use serde_json::json;

        let tok = ascii_chatml_tokenizer();
        let bonsai_state = super::OpenAiServerState::with_worker(
            "bonsai-27b".into(),
            crate::engine_worker::EngineWorker::for_test(tok.clone(), bonsai_test_template()),
            false,
        );
        let hybrid_state = super::OpenAiServerState::with_worker(
            "qwen-27b".into(),
            crate::engine_worker::EngineWorker::for_test(
                tok.clone(),
                crate::chatml::ChatTemplate::default_qwen(),
            ),
            false,
        );
        let decode_prompt = |ids: &[i32]| -> String {
            ids.iter()
                .map(|&x| tok.id_to_token(x as u32).unwrap_or_default())
                .collect()
        };

        // 1. OpenAI Chat on mandatory-thinking Bonsai:
        //    - omitted effort -> open <think> + xhigh instructions + 95% budget (3800 on max=4000)
        //    - "none" / "minimal" / "low" -> open <think> + low instructions + 20% budget (800)
        //    - "medium" -> open <think> + unsteered + 50% budget (2000)
        //    - "high" -> open <think> + xhigh instructions + 95% budget (3800)
        let omitted = super::prepare(
            &bonsai_state,
            json!({"max_tokens": 4000, "messages": [{"role": "user", "content": "hi"}]}),
            true,
            super::PrepareMode::Generate,
        )
        .unwrap();
        assert_eq!(omitted.enable_thinking, Some(true));
        assert_eq!(omitted.reasoning_effort, None);
        assert_eq!(
            omitted.params.thinking_budget.as_ref().unwrap().budget,
            3800
        );
        let omitted_text = decode_prompt(&omitted.prompt);
        assert!(omitted_text.contains("Reasoning effort is set to xhigh."));
        assert!(omitted_text.ends_with("<|im_start|>assistant\n<think>\n"));

        for (eff, expected_eff, expected_budget, expected_instr) in [
            (
                "none",
                "low",
                800usize,
                Some("Reasoning effort is set to low."),
            ),
            (
                "minimal",
                "low",
                800,
                Some("Reasoning effort is set to low."),
            ),
            ("low", "low", 800, Some("Reasoning effort is set to low.")),
            ("medium", "medium", 2000, None),
            (
                "high",
                "xhigh",
                3800,
                Some("Reasoning effort is set to xhigh."),
            ),
        ] {
            let p = super::prepare(
                &bonsai_state,
                json!({
                    "max_tokens": 4000,
                    "reasoning_effort": eff,
                    "messages": [{"role": "user", "content": "hi"}]
                }),
                true,
                super::PrepareMode::Generate,
            )
            .unwrap();
            assert_eq!(p.enable_thinking, Some(true), "effort={eff}");
            assert_eq!(
                p.reasoning_effort.as_deref(),
                Some(expected_eff),
                "effort={eff}"
            );
            assert_eq!(
                p.params.thinking_budget.as_ref().unwrap().budget,
                expected_budget,
                "effort={eff}"
            );
            let txt = decode_prompt(&p.prompt);
            assert!(
                txt.ends_with("<|im_start|>assistant\n<think>\n"),
                "effort={eff} rendered closed think: {txt}"
            );
            assert!(!txt.contains("<think>\n\n</think>"));
            match expected_instr {
                Some(instr) => assert!(txt.contains(instr), "effort={eff}: {txt}"),
                None => assert!(
                    !txt.contains("Reasoning effort is set to"),
                    "effort={eff}: {txt}"
                ),
            }
        }

        // Contrast: hybrid Qwen model still disables thinking on `reasoning_effort: "none"`.
        let hybrid_none = super::prepare(
            &hybrid_state,
            json!({
                "max_tokens": 4000,
                "reasoning_effort": "none",
                "messages": [{"role": "user", "content": "hi"}]
            }),
            true,
            super::PrepareMode::Generate,
        )
        .unwrap();
        assert_eq!(hybrid_none.enable_thinking, Some(false));
        assert!(hybrid_none.params.thinking_budget.is_none());

        // 2. OpenAI Responses + Anthropic Messages end-to-end into `prepare()` on Bonsai vs Hybrid.
        let store = ResponseStore::default();
        let (resp_chat_bonsai, _) =
            crate::responses_api::translate_responses_to_chat_with_thinking(
                &json!({"input": "hi", "max_output_tokens": 4000, "reasoning": {"effort": "none"}}),
                "bonsai-27b",
                &store,
                None,
                1,
                bonsai_state.worker.chat_template.requires_thinking(),
            )
            .unwrap();
        let resp_prep = super::prepare(
            &bonsai_state,
            resp_chat_bonsai,
            true,
            super::PrepareMode::Generate,
        )
        .unwrap();
        assert_eq!(resp_prep.enable_thinking, Some(true));
        assert_eq!(resp_prep.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(
            resp_prep.params.thinking_budget.as_ref().unwrap().budget,
            800
        );

        let (anth_chat_bonsai, _) =
            crate::anthropic_api::translate_anthropic_to_chat_with_thinking(
                &json!({"max_tokens": 4000, "messages": [{"role": "user", "content": "hi"}]}),
                "bonsai-27b",
                1,
                true,
                bonsai_state.worker.chat_template.requires_thinking(),
            )
            .unwrap();
        let anth_prep = super::prepare(
            &bonsai_state,
            anth_chat_bonsai,
            true,
            super::PrepareMode::Generate,
        )
        .unwrap();
        assert_eq!(anth_prep.enable_thinking, Some(true));
        assert_eq!(anth_prep.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(
            anth_prep.params.thinking_budget.as_ref().unwrap().budget,
            800
        );
    }

    #[test]
    fn apply_local_cascade_decision_preserves_thinking_and_protocol_contracts() {
        use crate::cascade_router::{
            input::ApiProtocol,
            policy::{RouteTarget, RoutingBasis, RoutingDecision},
        };
        use serde_json::json;

        let tok = ascii_chatml_tokenizer();
        let bonsai_state = super::OpenAiServerState::with_worker(
            "bonsai-27b".into(),
            crate::engine_worker::EngineWorker::for_test(tok.clone(), bonsai_test_template()),
            false,
        );
        let hybrid_state = super::OpenAiServerState::with_worker(
            "qwen-27b".into(),
            crate::engine_worker::EngineWorker::for_test(
                tok,
                crate::chatml::ChatTemplate::default_qwen(),
            ),
            false,
        );

        let make_decision = |effort: &str| RoutingDecision {
            target: RouteTarget::Local,
            reasoning_effort: effort.to_string(),
            basis: RoutingBasis::CascadeLocal,
            latency_ms: 1.5,
            intake_tier: None,
            intake_confidence: None,
        };

        assert!(super::is_cascade_router_model("router", "bonsai-27b"));
        assert!(super::is_cascade_router_model("auto", "bonsai-27b"));
        assert!(!super::is_cascade_router_model("arc", "bonsai-27b"));
        assert!(super::is_cascade_router_model(
            "bonsai-27b-router",
            "bonsai-27b"
        ));
        assert!(super::is_cascade_router_model(
            "nchapman/Ornith-1.5-35B-A3B-W4A16-HGPTQ-router",
            "nchapman/Ornith-1.5-35B-A3B-W4A16-HGPTQ"
        ));
        assert!(!super::is_cascade_router_model("bonsai-27b", "bonsai-27b"));
        assert!(!super::is_cascade_router_model(
            "nchapman/Ornith-1.5-35B-A3B-W4A16-HGPTQ",
            "nchapman/Ornith-1.5-35B-A3B-W4A16-HGPTQ"
        ));
        assert!(!super::is_cascade_router_model("foo-router", "foo-router"));
        assert!(super::is_cascade_router_model(
            "foo-router-router",
            "foo-router"
        ));

        let mut resp_body = json!({
            "model": "bonsai-27b-router",
            "input": "solve",
            "reasoning": {"summary": "auto"}
        });
        bonsai_state.apply_local_cascade_decision_to_body(
            ApiProtocol::OpenAiResponses,
            &mut resp_body,
            &make_decision("medium"),
        );
        assert_eq!(resp_body["model"], "bonsai-27b");
        assert_eq!(resp_body["reasoning"]["summary"], "auto");
        assert_eq!(resp_body["reasoning"]["effort"], "medium");

        // Anthropic without `thinking`: hybrid keeps omitted (disabled), Bonsai receives clamped effort.
        let mut anth_omitted_hybrid = json!({
            "model": "router",
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": "solve"}]
        });
        hybrid_state.apply_local_cascade_decision_to_body(
            ApiProtocol::AnthropicMessages,
            &mut anth_omitted_hybrid,
            &make_decision("high"),
        );
        assert!(anth_omitted_hybrid.get("output_config").is_none());

        let mut anth_omitted_bonsai = json!({
            "model": "router",
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": "solve"}]
        });
        bonsai_state.apply_local_cascade_decision_to_body(
            ApiProtocol::AnthropicMessages,
            &mut anth_omitted_bonsai,
            &make_decision("high"),
        );
        assert_eq!(anth_omitted_bonsai["output_config"]["effort"], "xhigh");

        // Forced tool choice on Anthropic must not inject `output_config.effort` even on Bonsai.
        let mut anth_forced_bonsai = json!({
            "model": "router",
            "max_tokens": 2048,
            "tool_choice": {"type": "any"},
            "messages": [{"role": "user", "content": "call tool"}]
        });
        bonsai_state.apply_local_cascade_decision_to_body(
            ApiProtocol::AnthropicMessages,
            &mut anth_forced_bonsai,
            &make_decision("high"),
        );
        assert!(anth_forced_bonsai.get("output_config").is_none());

        // Adaptive Anthropic with `"none"` decision: hybrid disables, Bonsai clamps to `"low"`.
        let mut anth_adapt_hybrid = json!({
            "model": "router",
            "max_tokens": 2048,
            "thinking": {"type": "adaptive"},
            "messages": [{"role": "user", "content": "hi"}]
        });
        hybrid_state.apply_local_cascade_decision_to_body(
            ApiProtocol::AnthropicMessages,
            &mut anth_adapt_hybrid,
            &make_decision("none"),
        );
        assert_eq!(anth_adapt_hybrid["thinking"]["type"], "disabled");

        let mut anth_adapt_bonsai = json!({
            "model": "router",
            "max_tokens": 2048,
            "thinking": {"type": "adaptive"},
            "messages": [{"role": "user", "content": "hi"}]
        });
        bonsai_state.apply_local_cascade_decision_to_body(
            ApiProtocol::AnthropicMessages,
            &mut anth_adapt_bonsai,
            &make_decision("none"),
        );
        assert_eq!(anth_adapt_bonsai["thinking"]["type"], "adaptive");
        assert_eq!(anth_adapt_bonsai["output_config"]["effort"], "low");
    }

    #[test]
    fn context_assess_logit_readout_scoring_and_threshold() {
        // Strong LOCAL signal -> well below threshold.
        let p_local = super::score_local_vs_cloud_prob(&[8.0, 2.0, 1.0], 2).unwrap();
        assert!(p_local < super::CONTEXT_ASSESS_CLOUD_THRESHOLD);

        // Borderline 55/45 leaning CLOUD stays LOCAL under 0.65 threshold.
        let p_border = super::score_local_vs_cloud_prob(&[0.0, 0.2], 1).unwrap();
        assert!(p_border > 0.5 && p_border < super::CONTEXT_ASSESS_CLOUD_THRESHOLD);

        // Clear CLOUD signal crosses 0.65 threshold.
        let p_cloud = super::score_local_vs_cloud_prob(&[1.0, 0.5, 4.0], 2).unwrap();
        assert!(p_cloud >= super::CONTEXT_ASSESS_CLOUD_THRESHOLD);

        // Non-finite or invalid slice bounds fail cleanly.
        assert!(super::score_local_vs_cloud_prob(&[f64::NAN, 1.0], 1).is_none());
        assert!(super::score_local_vs_cloud_prob(&[1.0, f64::INFINITY], 1).is_none());
        assert!(super::score_local_vs_cloud_prob(&[1.0], 1).is_none());
    }

    #[test]
    fn context_assess_append_think_close_suffix_preserves_prefix() {
        use std::collections::HashMap;
        use tokenizers::Tokenizer;
        use tokenizers::models::wordlevel::WordLevel;

        let mut vocab = HashMap::new();
        vocab.insert("<think>".to_string(), 10u32);
        vocab.insert("</think>".to_string(), 11u32);
        vocab.insert("\n".to_string(), 12u32);
        vocab.insert("\n\n".to_string(), 13u32);
        vocab.insert("LOCAL".to_string(), 14u32);
        vocab.insert("L".to_string(), 15u32);
        vocab.insert("CLOUD".to_string(), 16u32);
        vocab.insert("C".to_string(), 17u32);
        vocab.insert("<unk>".to_string(), 0u32);
        let model = WordLevel::builder()
            .vocab(vocab.into_iter().collect())
            .unk_token("<unk>".to_string())
            .build()
            .unwrap();
        let tok = Tokenizer::new(model);

        // Open `<think>` at tail gets closed without touching earlier prefix tokens.
        let mut prompt = vec![1, 2, 3, 10, 12];
        super::append_think_close_suffix(&mut prompt, &tok, crate::loader::ModelFamily::Qwen3_5);
        assert_eq!(&prompt[..5], &[1, 2, 3, 10, 12]);
        assert!(prompt[5..].contains(&11));

        // Already closed `<think>...</think>` is a no-op.
        let mut closed = vec![1, 2, 10, 12, 11, 13];
        let orig = closed.clone();
        super::append_think_close_suffix(&mut closed, &tok, crate::loader::ModelFamily::Qwen3_5);
        assert_eq!(closed, orig);

        // Candidate token resolution produces disjoint LOCAL and CLOUD groups.
        let (ids, local_count) = super::resolve_local_cloud_candidate_tokens(&tok).unwrap();
        assert_eq!(local_count, 2);
        assert_eq!(ids, vec![14, 15, 16, 17]);

        // Muse Glimmer `<|start|>assistant` tail opens ` to=user<|message|>` without mutating prefix.
        let mut mv = HashMap::new();
        mv.insert("<|start|>".to_string(), 20u32);
        mv.insert("<|message|>".to_string(), 21u32);
        mv.insert("assistant".to_string(), 22u32);
        mv.insert("to=user".to_string(), 23u32);
        mv.insert("<unk>".to_string(), 0u32);
        let m_tok = Tokenizer::new(
            WordLevel::builder()
                .vocab(mv.into_iter().collect())
                .unk_token("<unk>".to_string())
                .build()
                .unwrap(),
        );
        let mut m_prompt = vec![1, 2, 20, 22];
        super::append_think_close_suffix(
            &mut m_prompt,
            &m_tok,
            crate::loader::ModelFamily::MuseGlimmer,
        );
        assert_eq!(&m_prompt[..4], &[1, 2, 20, 22]);
        assert_eq!(m_prompt.last().copied(), Some(21));

        // Already in `to=user<|message|>` is a no-op.
        let m_closed_orig = m_prompt.clone();
        super::append_think_close_suffix(
            &mut m_prompt,
            &m_tok,
            crate::loader::ModelFamily::MuseGlimmer,
        );
        assert_eq!(m_prompt, m_closed_orig);
    }
}
