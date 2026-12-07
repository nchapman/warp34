# Metrics and built-in dashboard

`warp34 serve` includes a built-in shadcn dark React dashboard at **`GET /`**,
an interactive API Playground at **`GET /playground`**, and a coding-agent setup
guide at **`GET /connect`** (disable UI routes with `--no-webui`).
No external collector, CDN, Node runtime, or frontend files are needed at runtime:
Vite's production assets are embedded in the Rust executable. Prometheus remains
optional; use it for durable history, alerting, and fleet-wide aggregation.

## Per-turn Docker logs

`warp34 serve` writes one JSON object to stderr when a prepared generation ends (Chat Completions, Completions, Responses, and Messages, including streaming). To diagnose a truncated turn without recording its content:

```sh
docker logs --since 1h qwen3.8-27b-warp34 2>&1 | jq -Rc 'fromjson? | select(.event == "inference.turn_end" and .length_limit != null) | {request_id, length_limit, prompt_tokens, cached_prompt_tokens, output_tokens, requested_max_output_tokens, effective_max_output_tokens, context_window}'
```

`length_limit` distinguishes a requested output budget, the server default, the remaining context window (including a tie with the requested budget), and runtime KV capacity. Output counts include reasoning (`reasoning_tokens`), emitted tool calls (`tool_calls`), and hidden stop tokens, alongside protocol/outcome metadata (`api`, `stream`, `status`, `finish_reason`), chat request shape (`messages`, `tools`, `enable_thinking`, `reasoning_effort`, `reasoning_budget_tokens`, `thinking_budget_exhausted`), and effective sampling parameters (`sampling`: `temperature`, `top_p`, `top_k`, `min_p`, `seed`). Request IDs (`chatcmpl-<32 hex>`, `cmpl-<32 hex>`, `resp_<32 hex>`, `msg_<32 hex>`) are 128-bit CSPRNG identifiers that remain globally unique across container restarts. `ttft_ms` and `duration_ms` start after request preparation, before worker submission; `output_tokens_per_s` measures tokens observed by the handler *after* the first token, not prompt throughput or network delivery. Missing observations are `null`. A dropped unfinished response is `cancelled`; a stream error is `error` even if SSE headers already returned HTTP 200. Non-success HTTP responses to inference POSTs, including pre-generation rejections, also emit `inference.http_error` with the route and status.

For slow follow-ups, compare three counts at admission alongside `messages` and `tools` counts instead of relying on a lifetime cache-hit percentage:

```sh
docker logs --since 1h qwen3.8-27b-warp34 2>&1 | jq -Rc 'fromjson? | select(.event == "inference.turn_end") | {request_id, messages, tools, prompt_tokens, cache_lookup, cached_prompt_tokens, output_tokens, reasoning_tokens, tool_calls, ttft_ms}'
```

`cache_lookup` distinguishes the page-aligned KV prefix the radix tree matched, the prefix with a usable recurrent checkpoint, and the prefix actually restored after scheduling. A large KV match but short checkpoint points to recurrent-state reuse rather than tokenization; a short KV match means the matching prefix was not in the tree at lookup. That alone does **not** distinguish eviction from a client changing the serialized history or tool schema. Missing admission evidence is `null`, not a zero-token miss.

Filter on `event`: startup diagnostics still share stderr. No prompts, completions, reasoning text, tool arguments, headers or raw error strings are included in these events. Model names and server-generated response IDs are operational metadata. Configure retention in the container's logging driver if you need history after `docker run --rm` containers exit.

## Interfaces

| Route | Contract |
|---|---|
| `/`, `/playground`, `/connect` | Embedded dashboard, interactive API Playground, and Connect guide; HTML revalidates on navigation (`404` when `--no-webui` is passed) |
| `/assets/*` | Content-hashed, immutable production assets (`404` when `--no-webui` is passed) |
| `/metrics` | Prometheus text exposition 0.0.4, with HELP/TYPE metadata |
| `/api/metrics` | Versioned JSON snapshot (`schema_version: 1`), `Cache-Control: no-store` |
| `/health` | Existing worker-health endpoint, independent of dashboard polling |

Prometheus and JSON are projections of **one shared telemetry snapshot**. Collection
reads CPU telemetry only: no CUDA synchronization, allocator traversal from the HTTP
thread, or engine request round-trip. Resource occupancy is published by the engine
at tick boundaries. No prompt/response content, request IDs, user labels, or credentials
are included. The configured model name is operational metadata; if you use a local
path as the served model name, that name is visible too.

**Exposure:** [optional API-key authentication](SERVING.md) protects inference,
model-list, tokenization, and stored-Responses APIs (including requests sent from
`/playground`). The dashboard pages, `/health`,
`/metrics`, and `/api/metrics` remain **unauthenticated**, even when a key is enabled.
Bind to loopback, use a trusted private network, or protect the entire service with
an authenticated TLS reverse proxy. Without `--api-key` or `--api-key-env`,
credentials used to scope stored Responses do not enforce access control.
Overview and Connect are read-only, while Playground issues ordinary client API requests
to the same origin.
Its production CSP restricts scripts and connections to the same origin, and assets
are served from an embedded allowlist, never the filesystem.

## Metric meanings

All counters reset with a process restart. Time measurements are monotonic seconds.
Model configuration labels appear only on `warp34_model_info`; labels on other families
have fixed, bounded values. Use Prometheus target labels to distinguish servers.
`warp34_lora_adapters_loaded` reports the number of static LoRA adapters loaded on the
engine (individual adapter names are listed in `/api/metrics` under
`config.lora_adapters` and in `/v1/models`).

### Work and outcomes

- `warp34_requests_total`: requests admitted to the worker ingress queue, across all
  inference APIs. A decision API call can create more than one engine request.
- `warp34_active_requests` / `warp34_waiting_requests`: scheduled unfinished requests vs
  ingress plus scheduler waiting. These are actual lifecycle gauges, not estimates
  from peak load.
- `warp34_completed_requests_total`, `warp34_cancelled_requests_total`,
  `warp34_failed_requests_total`: mutually exclusive terminal outcomes. Cancellation
  includes disconnected/slow consumers; failures include worker shutdown/panic.
- `warp34_http_responses_total{class="success|client_error|server_error"}`: inference
  HTTP response **headers**, including validation/admission errors before worker
  submission. A successful SSE header is not proof that generation later succeeded;
  consult worker outcomes too. Scrapes, dashboard assets, status, and token-count
  routes do not increase this counter.

### Tokens and reuse

The top-level `tokens` object in `/api/metrics` (and each `/api/metrics/history`
entry) counts **local engine work**, not cloud-provider usage or bytes delivered.
Read the top-level totals once: they already sum DP workers and are not multiplied
by the number of TP ranks.

| JSON field | Prometheus counter | What increments it |
|---|---|---|
| `tokens.prompt` | `warp34_prompt_tokens_total` | The full tokenized prompt when a request enters a local worker queue, including any prefix later restored from cache. |
| `tokens.cached` | `warp34_cached_prompt_tokens_total` | The prefix actually restored at scheduler admission, not a prospective radix match. This is part of `tokens.prompt`; do **not** add them. |
| `tokens.computed` | `warp34_computed_prompt_tokens_total` | Prompt tokens processed by prefill chunks, excluding restored tokens. A queued or cancelled prompt may not have been fully processed. |
| `tokens.generated` | `warp34_tokens_generated_total` | Model output committed by the local worker, including reasoning, tool and hidden stop/EOS tokens. Speculative output counts once after verification; neither rejected proposals nor the draft/accepted counters are additional output. |

Chat, Completions, Responses and Messages use the same counters for JSON and SSE;
`stream_options.include_usage` only affects the wire response. A slow or disconnected
reader or an HTTP stop string can see fewer tokens than the worker produced. A
prefill-only decision query adds input but no output. Count-only routes, stored
response reads, rejected submissions, image diffusion and upstream cloud completions
do not add local text tokens. A cascade context assessment that runs on the local
serving worker **does** count, even if the subsequent completion is routed to cloud.

`warp34_radix_cache_hit_rate` is the lifetime restored/submitted prompt-token ratio,
not a request hit rate. Use rates of the same underlying counters for a rolling ratio.

### Latency histograms

Each family exposes `_bucket{le=...}`, `_sum`, and `_count`, including the `+Inf`
bucket. Histograms measure **engine latency**, not HTTP client-perceived latency:
request parsing, tokenization, image preprocessing, network transport, and client
backpressure after output publication are not part of TTFT.

| Family | Observation |
|---|---|
| `warp34_queue_seconds` | Enqueue → first scheduler admission |
| `warp34_ttft_seconds` | Enqueue → first committed model token; prefill-only requests excluded |
| `warp34_e2e_seconds` | Enqueue → terminal outcome, including cancellation/failure |
| `warp34_time_per_output_token_seconds` | Per-request `(last token time - first token time) / (generated tokens - 1)`, when at least two tokens exist |

Do not interpret per-output-token time as an observed interval between every SSE
message. Speculation emits multiple tokens together; measuring rapid channel drains
would report misleading near-zero inter-token latency. Request-average pacing is
explicitly named instead. It is not pure GPU kernel time either.

### Resource capacity

`warp34_pool_units{pool="kv|gdn|gdn_ckpt_vram|gdn_ckpt_host",state="capacity|active|cached|free|used"}`:

- KV units are logical **pages** (16 tokens/page); GDN units are **state slots**.
- When the tiered `WHT128-Q8_0` GDN checkpoint pool is enabled, `gdn_ckpt_vram`
  (L1 VRAM) and `gdn_ckpt_host` (L2 pinned host RAM) expose `capacity` and `used`
  slot counts in Prometheus, and `/api/metrics` includes `pools.gdn_checkpoints`
  (`vram_capacity`, `vram_used`, `host_capacity`, `host_used`).
- Counted once across tensor-parallel ranks, not summed as if each rank served
  independent requests. These are target pools, not total device VRAM usage.
- `active` includes protected and reserved allocations.
- `cached` means evictable radix-cache resources; these can be reclaimed.
- `free` means immediately unallocated resources.
- Unknown values are omitted in Prometheus and represented by `null` in JSON.
  In particular, failed allocator accounting must not be disguised as zero pressure.

High cached occupancy is useful reuse, not automatically saturation. GDN state
pressure can block new requests even while KV capacity remains available.

### Speculation and engine information

- `warp34_speculation_rounds_total`, `warp34_speculation_accepted_tokens_total`: successful
  per-request verification rounds and accepted drafts (excluding the bonus token).
- `warp34_speculation_draft_tokens_total`: actual draft rows included in successful
  verification, after budget, stop, constraint, and capacity trimming. This is not
  the configured maximum or discarded proposal work. JSON permits `null` for an
  unavailable denominator; the shipped MTP/DFlash paths publish the actual count.
- `1 + accepted / rounds` is mean acceptance length (accepted drafts plus the normal
  bonus/anchor contribution), not a claim about wire-delivered tokens after stops.
- `warp34_model_info{model,tp_size,kv_format,speculation} 1`, `warp34_uptime_seconds`,
  and `warp34_status{state="ready|unhealthy|stopping"}` provide bounded operational context.

### Cascade router

When `--router-cloud` is enabled, the cascade router emits Prometheus counters (all prefixed
`warp34_cascade_router_`) and a JSON `cascade_router` block:

- `warp34_cascade_router_requests_total`, `..._local_total`, `..._cloud_total`: total routed requests
  and the local/cloud split.
- `..._intake_cloud_total`: requests sent to cloud by intake tier assessment.
- `..._reassess_cloud_total`: requests escalated to cloud by periodic difficulty re-assessment.
- `..._effort_total{effort="none|low|medium|high"}`: compatibility counters for the effort attached to each decision. These are not route tiers: the observational policy chooses a destination, not a local thinking level.
- `..._latency_ms_mean`: mean routing decision latency (ms).
- `..._fallbacks_total`: fail-open fallbacks to local; `..._cloud_errors_total`: upstream cloud
  proxy errors.

The JSON `cascade_router` block mirrors these as `total_requests`, `local_requests`, `cloud_requests`,
`intake_cloud_requests`, `reassess_cloud_requests`, `effort_none/low/medium/high`,
`mean_router_latency_ms`, `router_fallbacks`, and `cloud_upstream_errors`, plus per-model token/USD
spend. When `local_usage_tracked` is true, the local model row includes input, restored prefix and
output observed by the HTTP handler for routed-local turns (including fail-open), recorded at turn
end or stream drop. It excludes direct requests and internal router assessments. On older snapshots
local row usage is unavailable, not zero. Each routed request also logs a content-free `cascade.route` line (target, basis, effort,
latency, the intake-assessed `intake_tier`/`intake_confidence`, upstream status), and a failed cloud
proxy attempt logs `cascade.upstream_error` (provider, wire model, upstream status, a 500-char error
body preview — never request content) — see [Per-turn Docker logs](#per-turn-docker-logs).

## Dashboard behavior

The dashboard polls live JSON every two seconds with at most one live poll and one optional
history fetch in flight, each with a five-second timeout. Hidden tabs pause polling. It keeps at most 151 observations / five minutes
in memory. The text server exposes its recent snapshots at `/api/metrics/history` so charts can
backfill on page load, on tab return, and after live polling resumes across a gap of more than
eight seconds. Recovered observations do not replace the latest live sample. Without that endpoint
the window starts at the first live observation.
A new `instance_id` starts a new series. A break in **both** request count and token rate means
samples were unavailable for more than eight seconds; it does not mean throughput was zero or
token counters were lost. Check `/api/metrics/history` for the same `instance_id` and compare
adjacent `uptime_seconds` values. Gaps already present there cannot be recovered by the browser.
A gap only in latency can instead mean no requests contributed to that percentile window.
The five-minute axis also leaves the time before the first sample blank on a new server.

- The Tokens panel shows input and output since server startup, not just since the page opened.
  Local usage comes from the engine (all replicas for DP); cloud usage sums only reported
  usage from non-local router models. Cached input is already included; routed-local input
  and output are not added to engine totals a second time.
- Throughput is aggregate local output tokens/sec over the trailing ten observed seconds, or
  computed prompt tokens/sec for prefill-only decision workloads (solid line, left axis).
  The dashed line uses the right axis for outstanding local requests: running plus queued,
  not requests per second. The adjacent Tokens panel uses lifetime counters, not that chart window.
- TTFT and queue percentiles are approximate, derived by interpolating histogram
  bucket deltas within the observed window. Empty intervals show `—`, not zero latency.
  Overflow quantiles are shown as lower bounds (`≥`).
- Prefix reuse in the dashboard is `cached / (cached + computed)` over observed
  deltas, avoiding a misleading denominator of requests still waiting for prefill.
- The TTFT trend uses a shorter trailing observation window; summary percentiles use
  the full retained window. Pool/request gauges are current snapshots; outcome/token
  totals and speculative summaries are since startup.
- Disconnections keep the last snapshot visibly marked stale, suppress the live
  throughput number, and retry automatically. Worker health is distinct from whether
  the metrics HTTP request succeeded.
- The Connect page provides same-origin API and scrape setup information. No speed
  test is started automatically, and no UI controls mutate engine state.

## Prometheus examples

```yaml
scrape_configs:
  - job_name: warp34
    scrape_interval: 10s
    static_configs:
      - targets: ['127.0.0.1:8000']
```

```promql
# Aggregate generated output per second
rate(warp34_tokens_generated_total[1m])

# Engine TTFT p95
histogram_quantile(0.95, sum by (le, instance) (rate(warp34_ttft_seconds_bucket[5m])))

# Prefix reuse among processed tokens (dashboard denominator)
rate(warp34_cached_prompt_tokens_total[5m])
  / (rate(warp34_cached_prompt_tokens_total[5m]) + rate(warp34_computed_prompt_tokens_total[5m]))

# Restored fraction of all submitted tokens (warp34_radix_cache_hit_rate denominator)
rate(warp34_cached_prompt_tokens_total[5m]) / rate(warp34_prompt_tokens_total[5m])

# Active target KV occupancy (evictable cache is deliberately not pressure)
warp34_pool_units{pool="kv",state="active"}
  / ignoring(state) warp34_pool_units{pool="kv",state="capacity"}
```

### Migration from the initial endpoint

The original endpoint's request/token/cancellation names are retained where useful,
but now count the common engine lifecycle rather than selected HTTP consumers.
`warp34_last_ttft_ms` and `warp34_last_itl_ms` are removed in favor of seconds histograms.
The legacy `warp34_peak_active_requests` and internal `warp34_decode_bucket_mask` remain
as compatibility diagnostics; prefer current concurrency gauges and external
historical maxima for operational dashboards. Do not combine
old and new token-accounting definitions in a single historical comparison without
marking the deployment boundary.

## Development and build

Node and pnpm are pinned in `.mise.toml`; frontend package versions and transitive
resolution are pinned by `dashboard/package.json` and `dashboard/pnpm-lock.yaml`.

```sh
mise install
mise run dashboard-dev    # Vite on localhost:5173, API proxy to localhost:8000
mise run dashboard-check  # TypeScript, Prettier, Vitest / React Testing Library
mise run build            # locked install + Vite build + CUDA Rust binary
mise run check            # frontend checks plus existing CPU/CUDA/oracle/perf checks
```

For direct Cargo commands, first run `mise run dashboard-build`. The embedded
`dashboard/dist` is generated and ignored by Git, not a second hand-maintained source.
Docker builds the same locked frontend in a separate Node stage and copies only
`dist` into the Rust build; the runtime image contains no frontend toolchain.

## Donor requirements

The telemetry design follows `vLLM 0.34.0`'s counter/histogram approach
(`v1/metrics/{stats,loggers,buckets}.py`) and `SGLang v0.5.23`'s separation of active,
evictable, and free hybrid pools (`srt/observability/metrics_collector.py` and
`scheduler_components/pool_stats_observer.py`). We adopt their operational semantics,
not their entire metric inventory or Python implementation. High-cardinality request
tracing, device utilization polling, persistent chart storage, and benchmark controls
are intentionally outside this initial dashboard.
