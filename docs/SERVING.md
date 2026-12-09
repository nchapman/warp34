# Serving deployment controls

`warp34 serve` targets one Qwen model on 1, 2, or 4 GPUs (`--tp 1|2|4`), not a general-purpose model
gateway. Defaults remain loopback (`127.0.0.1:8000`), **no authentication**, 16 active
sequences, automatic KV capacity, and the existing scheduler tuning. The Web UI
is enabled by default; `--no-webui` disables its pages and assets without changing
API or metrics access.

```sh
# Export WARP34_API_KEY securely through your deployment's secret manager first.
CUDA_VISIBLE_DEVICES=0 warp34 serve \
  nchapman/Qwen3.5-4B-W4A16-HGPTQ --offline \
  --alias coding-model \
  --api-key-env WARP34_API_KEY \
  --max-num-seqs 4 -c 8k --max-model-len 8k

curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $WARP34_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"coding-model","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

## Sampling defaults

Set deployment-wide defaults for local text generation at startup:

```sh
warp34 serve MODEL --temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0.05
```

The other sampling flags are `--repetition-penalty` (alias `--repeat-penalty`),
`--presence-penalty`, `--frequency-penalty`, and `--seed`. `--temp` is an alias
for `--temperature`; use `--temperature 0` for greedy token selection.

Defaults are resolved **per field**: an explicit request value wins over a
startup flag, which wins over the checkpoint's `generation_config.json`, which
wins over Warp34's built-in default. Omitted and `null` request values inherit the
same default. For example, with the command above, a request can send
`"temperature": 0` and still inherit `top_p: 0.95`. This applies to locally served
Chat Completions, legacy Completions, Responses, and Anthropic Messages; it does
not configure cloud providers or image generation. The startup banner shows the
resolved defaults before any request overrides.

**Seed is the exception to checkpoint inheritance.** For local text generation,
an omitted or `null` request `seed` uses the server's `--seed` if set, otherwise
Warp34 draws a fresh seed per request. To keep the old fixed default, start the
server with `--seed 42`. When replaying a sampled request, use the original
request and pass all the logged `sampling` fields from `inference.turn_end` as
request fields, including `seed` and the three penalties. The seed alone won't
preserve sampling behavior if the server defaults change. Automatically generated
seeds are exactly representable as JSON numbers in JavaScript. Greedy decoding
(`temperature: 0`) does not use the seed to pick tokens.

## Optional API authentication

- `--api-key VALUE` enables one shared deployment key. Prefer
  **`--api-key-env NAME`**, which reads the named environment variable once at
  startup instead of exposing the secret in the server's process arguments.
  These flags are mutually exclusive. There is no implicit environment fallback.
  Missing, non-Unicode, empty, whitespace-containing, or non-visible-ASCII keys
  fail before model acquisition. Errors never print the supplied secret.
- Omit both flags to retain unauthenticated local use. `HF_TOKEN` is a separate
  Hub download credential, never a serving key.
- Clients can send `Authorization: Bearer <key>` (case-insensitive scheme) or
  `x-api-key: <key>`, including Anthropic clients. If Authorization is present it
  takes precedence; invalid Authorization does **not** fall back to x-api-key.
  Duplicate credential headers are rejected. Query-string credentials are ignored.
- When a key is configured, all inference, model-list, tokenization, token-count,
  and stored-Responses routes require authentication, including unversioned aliases (`/decisions`,
  `/systemone`, `/responses/input_tokens`, `/chat/completions/input_tokens`).
  Authentication runs before body processing, remote image fetching, or inference.
  Failures return HTTP 401 with an OpenAI error envelope, or an Anthropic envelope
  on `/v1/messages` and `/v1/messages/count_tokens`.
- **Enabled Web UI pages/assets, `/health`, `/metrics`, and `/api/metrics`
  remain unauthenticated**, so monitoring and the dashboard continue to work.
  Overview and Connect are read-only; Playground API requests require the same
  configured key as any other client.
  They expose operational metadata, including the served model name and load.
  Protect the **entire listener with a firewall or authenticated reverse proxy**
  if that information is private. The API key is not TLS, rate limiting, or
  multi-tenant isolation. Use TLS termination for traffic outside a trusted host.
- Keys are stored as SHA-256 digests and compared in constant time. Credentials
  are not rewritten: stored Responses retain their existing per-credential scope.
  All clients using the same credential scope share that scope; this is not a
  per-user authorization system. Restart to rotate the key; stored Responses are
  in-memory and do not survive restart.

For Docker, pass `-e WARP34_API_KEY` before the image name and
`--api-key-env WARP34_API_KEY` after `serve` to forward an already-exported secret.

## Listener and Web UI exposure

Network reachability controls access to observability and the Web UI; the optional
API key controls API operations. Binding is not per-user authentication.

| Surface | Access policy |
|---|---|
| Web UI: `/`, `/connect`, `/playground`, nested Playground paths, favicon, and `/assets/*` | Unauthenticated when enabled; HTTP 404 with `--no-webui` |
| Metrics: `/metrics` and `/api/metrics` | Always unauthenticated, including with API authentication or `--no-webui` |
| Health: `/health` | Always unauthenticated, minimal availability status only |
| Inference, models, tokenization/counts, decisions, stored Responses, and aliases | Require the configured API key; unauthenticated if none is configured |
| Stored Responses retrieval, deletion, cancellation, and chaining | Also enforce existing credential-scope ownership; a response ID alone grants no access |

Keep the default `--host 127.0.0.1` for local access (`WARP34_HOST` sets the fallback bind address when `--host` is omitted; the official Docker image sets `WARP34_HOST=0.0.0.0` so `-p 127.0.0.1:8000:8000` works out of the box). To expose the service, select
an explicit interface with `--host`; a Tailscale address limits the listener to
that interface but still requires appropriate tailnet access rules. `--host
0.0.0.0` listens on all IPv4 interfaces, subject to firewall rules. Use a firewall,
Tailscale ACLs/grants, or an authenticated HTTPS reverse proxy to restrict the
whole service. Prevent direct backend access when a proxy supplies access control.

Startup reports API authentication and Web UI status without printing secrets.
A non-loopback listener emits an exposure warning **even when an API key is set**:
health, metrics, and enabled Web UI pages are still unauthenticated.

```sh
# API-only presentation, still with public metrics/health on the selected interface:
warp34 serve MODEL --host 127.0.0.1 --no-webui --api-key-env WARP34_API_KEY
```

`--no-webui` is a serve-only boolean flag; it takes no value. It removes UI routes,
not the embedded bundle from the binary, and does not hide telemetry or change
API authentication. It is not a substitute for access control. There is no built-in
browser account/login system; use a proxy if the entire dashboard needs a login.

## Model identity

`--served-model-name NAME` (aliases: `--alias NAME`, `-a NAME`) sets the public
model identity in `/v1/models`, generative responses, and metrics. It does not
change the download repository, revision, tokenizer, or loaded weights. Without
an alias the original `--model` ID or local path is retained, not the resolved
Hub cache path. A public alias also avoids exposing local filesystem paths in
telemetry.

This is still a single-base-model server: request `model` can select a loaded LoRA
adapter, but it does not route to another base checkpoint or enforce strict
model-name validation. Decision adapter responses retain their existing wire
format. Configure clients to use the advertised names rather than relying on
permissive request-name handling.

## Named LoRA blends

Declare each source with `--lora-modules`, then name the combination with
`--lora-blend` (repeatable):

```sh
warp34 serve nchapman/Qwen4-35B-A3B-W4A16-HGPTQ --tp 2 \
  --lora-modules heretic=nchapman/Qwen4-35B-A3B-Heretic-LoRA \
  --lora-modules atticus=nchapman/Qwen4-35B-A3B-Atticus-0.1-LoRA \
  --lora-blend 'heretic-atticus=heretic:0.7,atticus:0.3'

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"heretic-atticus","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

`/v1/models` lists the blend and both source adapters. You can also select the
blend with the request field `"lora":"heretic-atticus"`. The base model is not
modified. Warp34 sums the already PEFT-scaled LoRA updates at the specified
weights; it does **not** normalize them. For example, `both=heretic,atticus`
applies both adapters at `1.0`. Scales must be finite; negative scales subtract
an update and zero disables it. At least one scale must be nonzero.

Blends name two or more distinct source adapters, not other blends. They are
composed at startup for text serving only; requests select a name, not a set of
weights. Sources and blends share the 62 registry IDs, but each projection
allocates weights only for adapters that target it. A blend still stores its
own weights and can increase rank padding for other adapters targeting the same
projection, reducing automatic KV capacity. Startup rejects
incompatible shapes, excessive packed rank, mixed fused/split representations of
the same projection within a blend, and active sources with decision profiles,
midloop adapters, or noncausal attention.

## Concurrency and context

| Option | Default | Meaning |
|---|---|---|
| `--max-num-seqs N` (aliases: `--max-running-requests`, `--parallel`, `-np`) | `16` | Active sequences, **1–16**; used for both GDN state-pool planning and worker scheduling (promoted to at least `6` for state-pool planning when `DFlash2` is active) |
| `-c N`, `--ctx-size N` (aliases: `--context-length`, `--kv-tokens`) | `auto` (up to `256k` / `262,144` tokens on `serve`) | Shared target KV pool in **tokens** (`auto`, or `k`/`M` suffixes like `8k`, `32k`, `64k`, `128k`, `256k`; rounds up to 16-token pages) |
| `--max-model-len N` | `min(allocated_kv_tokens, max_position_embeddings)` | Per-request total prompt + requested output admission ceiling (supports `k`/`M` suffixes; auto-expands target KV pool when `-c`/`--kv-pages` is omitted) |
| `--kv-pages N` (alias: `--num-gpu-blocks-override`) | `auto` (up to `16,384` pages on `serve`, including `--speculative`) | Low-level alternative to `--ctx-size`: shared target KV pool in 16-token pages (mutually exclusive with `--ctx-size`) |
| `--reasoning-effort LEVEL` | Checkpoint / request default | Server-wide default `reasoning_effort` (`off\|none\|minimal\|low\|medium\|high\|xhigh\|max`) |
| `--reasoning-budget <auto\|off\|N>` | `auto` | Default thinking token budget (`auto` applies OpenRouter effort ratios up to `32k`; `off`/`-1` disables budget forcing) |
| `--reasoning-budget-message TEXT` | Built-in cutoff prompt | Transition text injected before `</think>` on budget exhaustion (`""` for none; `--no-reasoning-effort-budget` disables percentage caps) |

`--max-num-seqs` is an upper bound, not a promise that N arbitrary contexts fit at
once. GPU memory may reduce state capacity, and KV availability can serialize or
queue requests. The ingress/admission bounds remain 32; this flag is not an HTTP
connection or queue-size control. Larger than 16 requires engine graph/IO changes,
not merely a CLI override. Lower concurrency can reduce planned GDN state memory.

### Speculative concurrency limits & `step_plain` fallback

Speculative batch limits apply **per engine replica** (`--tp 2` is 1 replica across
2 GPUs; `--dp 2` is 2 replicas, doubling total speculative concurrency):

- **`MTP-3`:** batched speculative decoding up to **`B = 16`** concurrent requests per replica on dense models (`k = 3`), and capped at **`B = 4`** on large MoE models (`num_experts >= 64`, where speculative verification above `B = 4` activates nearly all routed experts and runs slower than `step_plain`).
- **`DFlash2`:** batched speculative decoding up to **`B = 4`** concurrent requests per replica (`M = 8` on 27B and 35B-A3B, `32` verify rows at the GPU roofline knee; `B = 3` on 4B where `M = 16`). On `Qwen4-35B-A3B-W4A16-HGPTQ`, the quantized `DFlash2` drafter (`nchapman/Qwen4-35B-A3B-Dflash2-W4A16-HGPTQ`) uses only **~0.55 GiB total VRAM/GPU** (`390 MiB` weights + `43 MiB` sliding-window BF16 KV ring + `~95–130 MiB` scratch/graph/staging buffers) and replaces the native MTP reserve rather than stacking on top of it.
- **Fallback & mid-flight promotion:** bursts exceeding the speculative ceiling (`B > 4` for `DFlash2` or `num_experts >= 64` MoE `MTP`) or multi-request batches containing `logprobs=true` automatically yield to `step_plain` (including immediately mid-prefill; a lone `logprobs=true` request can still use single-slot speculation), while recording compact CoW `Arc`-shared projected `ctx` memos (`1×H×2B` in Host RAM) so active sequences promote back into batched speculation mid-flight as soon as the plain-only request finishes or concurrency drops to `B <= 4`.
- **Multi-agent scaling (`--dp 2` vs `--tp 2`):** On `2× 24 GB` GPUs (e.g. `2× RTX 3090`, `Qwen4-35B-A3B-W4A16-HGPTQ`, `--kv-format tq4`, full `262K` ctx/GPU), **`--dp 2`** outperforms `--tp 2` by **`1.6–2.0×`** on realistic 8-agent SWE-bench workloads (`26.5–30.6 s` vs `42.6–49.4 s`) while doubling total VRAM KV (`524K`) backed by the shared host-RAM L2 prefix/checkpoint pool (`dp_prefix_pool`). For workloads that idle at 1–2 agents and burst to 8, **`--dp 2` + `DFlash2`** gives the lowest p50 TTFT (`1.54 s`) and fastest 1–2 agent bursts while automatically yielding to `step_plain` if an uneven wave exceeds 4 active agents on one GPU; **`--dp 2` + `MTP-3`** gives the highest aggregate decode throughput under sustained `B = 8` (`209.9 tok/s`) with no extra drafter download; **`--dp 2 --no-speculate`** gives the shortest wall time under continuous `B >= 8` saturation (`26.51 s`).

`--ctx-size` (`-c`) sizes the shared GPU KV pool directly in tokens (so you never
have to divide by 16-token pages), accepting human-friendly suffixes (`4k`, `16k`,
`32k`, `64k`, `128k`, `256k`).

With `--kv-format auto`, the planner can choose `tq4_all` instead of `tq4` if
the smaller KV format lets it fit more pages. This does not guarantee the
model's full context window. The startup banner's **Context** line shows the
actual per-request limit; the **auto-fit ceiling** is the planner's upper bound,
not a promise that the whole window fits.

`--max-model-len` sets the per-request **admission ceiling** (in tokens, also
supporting `k`/`M` suffixes). When omitted, `warp34` defaults `max_model_len` to
`min(allocated_kv_tokens, max_position_embeddings)` when the checkpoint declares
`max_position_embeddings` (logging a warning if `--max-model-len` is explicitly
set above `max_position_embeddings`), and advertises `max_model_len` on every
`GET /v1/models` entry. When neither `--ctx-size` nor `--kv-pages` is
explicitly passed, `--max-model-len` automatically expands the target KV page
request when needed (for example, `warp34 serve Qwen/Qwen3.5-4B --max-model-len 64k`
or `warp34 serve Qwen/Qwen3.5-4B --speculative mtp --max-model-len 16k`
automatically requests `4,096` or `1,024` KV pages). When `--ctx-size` or
`--kv-pages` *is* explicitly passed alongside `--max-model-len`, `warp34` validates
`max_model_len <= kv_tokens` immediately at CLI parse time before any Hub download
or GPU initialization.

The limit checks the fully tokenized prompt (including expanded image tokens)
before worker enqueue across all generative APIs (streaming and non-streaming)
and decision-model prefills (zero output budget):
- Prompts with `prompt_tokens >= max_model_len` (or `prompt_tokens > max_model_len`
  for zero-output decision prefills) fail immediately with HTTP 400 (`code:
  "context_length_exceeded"` on OpenAI Chat/Completions and Responses; `"prompt is
  too long: X tokens > Y maximum"` on Anthropic `/v1/messages`) with no silent
  prompt truncation.
- Token-count/tokenization utilities (`/v1/messages/count_tokens`,
  `/v1/chat/completions/input_tokens`, `/v1/responses/input_tokens`, `/tokenize`)
  are exempt so coding agents can count oversized histories before compacting.
- When `prompt_tokens < max_model_len`, an explicit `max_completion_tokens` /
  `max_tokens` / `max_output_tokens` above the remaining window (`max_model_len -
  prompt_tokens`) is clamped to `max_model_len - prompt_tokens` rather than
  rejecting static client output budgets (such as Claude Code `32000` or OpenCode
  `8192`) mid-session.
- When `max_completion_tokens` / `max_tokens` / `max_output_tokens` is omitted on
  `/v1/chat/completions` or `/v1/responses`, it defaults to the remaining context
  budget (`max_model_len - prompt_tokens`); legacy `/v1/completions` defaults omitted
  `max_tokens` to `min(256, max_model_len - prompt_tokens)`.
- Physical KV pages are allocated incrementally (`128`-token / `8`-page decode
  slabs) rather than pre-allocating a request's entire `max_tokens` ceiling up front,
  preserving warm `MambaRadixCache` prefixes and gracefully finishing with `"length"`
  (`"max_tokens"` on Anthropic, `"incomplete"` on Responses) if the shared KV pool
  exhausts mid-decode.

## Readiness, shutdown, and bounded recovery

`GET /health` returns 200 while the worker is available, 503 with `status: "stopping"`
when HTTP admission closes or worker shutdown is requested, and 503 with
`status: "error"` after a worker panic. Error status takes precedence over stopping;
internal panic diagnostics remain in server logs, never in the public health body. This is **not a proof of GPU forward progress**: a stalled kernel or
collective may leave HTTP responsive. Monitor completion progress/latency and
use a bounded real inference probe appropriate to the deployment workload.

Graceful shutdown closes admission, allows up to **30 seconds for HTTP drain**,
then requests worker shutdown and joins its thread. The join deliberately waits
for safe CUDA/CPU-bridge teardown; the 30-second drain deadline is **not a total
process-exit deadline**. Timing out a blocking thread join cannot safely cancel
CUDA work or permit freeing in-flight mapped buffers.

Configure an external hard stop budget, for example Docker `--stop-timeout 45`
(or `docker stop --time 45 <container>`), or systemd `TimeoutStopSec=45s` with
`SendSIGKILL=yes`. Choose a budget compatible with your request/drain policy.
Docker health checks alone do not restart an unhealthy container; arrange the
watchdog/orchestrator policy explicitly. A manually stopped Docker container
also requires an explicit start rather than relying on its restart policy.

Before release, rehearse on an **isolated disposable instance**:

1. Send an inference request, initiate shutdown, and verify readiness becomes
   unavailable and the normal drain completes.
2. Exercise the supervisor's hard-stop path with a deliberately nonterminating
   test process or a controlled stalled instance; verify it is killed within the
   configured budget and GPU/process resources are gone before replacement.
3. Restart the pinned image/model/configuration, serve a real request, and test
   rollback to the last known-good combination. Record actual timings and status.

Do not inject GPU/rank failure into a shared production worker. This is an operator
qualification procedure, not a claim that the repository configures a supervisor
or that the hard-stop rehearsal has already passed. In-memory Responses history
is lost on restart; a partially delivered stream cannot be transparently retried.

## Hybrid local/cloud routing (`--router-cloud`)

`serve --router-cloud <model>` enables the in-process **cascade router** (no extra GPU model). It
routes each request to the local workhorse or the configured cloud model. Omit `--router-cloud` for
local-only serving (no cloud spend). This feature is experimental: the intake readout and the
periodic difficulty re-assessment are still being calibrated per workhorse, so escalation behavior
may need tuning per model.

- **Trivial turns** — pure chat pleasantries ("thanks") skip the intake readout and stay local
  (basis `cascade_trivial_local`); answer-shaped acks ("yes"/"ok") on a cloud-held session and
  tool/image-bearing turns are excluded so an in-flight cloud task is not blindly downgraded.
- **Intake** — on each task boundary (the opening request or a new human turn) the loaded model
  self-assesses a routing lane (`LOCAL`/`CLOUD`) via its own in-process decision readout, using the
  latest user request with the prior assistant response as truncated context (a referential
  follow-up like "continue" resolves against that prior response). The readout is local-biased: the
  workhorse handles the vast majority of coding work, and only tasks that genuinely exceed it spill
  to cloud. User escalation rules (`--router-escalate "send all cuda coding to cloud"`, repeatable)
  are natural-language one-liners appended to the readout that override the default for matching tasks.
- **Re-assessment** — every `--router-reassess <turns>` held-local turns (default 5, 0 disables) the
  router re-assesses difficulty by running the conversation through the normal generation engine: the
  whole trajectory rides the warm session KV cache (near-zero prefill), a high-signal evidence prompt
  is appended, and a constrained `LOCAL`/`CLOUD` choice is read out. A `CLOUD` verdict upgrades the
  held-local session to cloud (basis `cascade_reassess_cloud`); it is upgrade-only (no mid-task
  downgrade). OpenAI Chat ingress only — Responses/Anthropic sessions skip it (the review rides the
  chat body).
- **Sticky hold** — a cloud hold persists only across agent tool-loop (`ToolResult`) continuations
  (no mid-task downgrade). A new human turn re-runs intake, so a trivial follow-up in a long-lived
  chat returns to local.

The cloud escalation target is configured with `--router-cloud` (e.g. `alibaba-token-plan/qwen4-max`
or `openrouter/anthropic/claude-opus-4.6`); endpoints and pricing are
resolved via [`models.dev`](https://models.dev/); custom OpenAI-compatible endpoints use the
`https://host/v1#model` form. There is a **single cloud lane**, assumed frontier-capable: that one
model is the escalation target for both intake spill and difficulty re-assessment. Omit `--router-cloud`
for local-only serving. Spillover is **protocol-matched**: an OpenAI Chat
request spills to a Chat-capable cloud endpoint, an OpenAI Responses request to a `/responses`
endpoint (native OpenAI / OpenRouter), and an Anthropic Messages request to an Anthropic-native
endpoint. Each ingress protocol decides only against cloud candidates that natively speak it; a
cross-protocol pairing fails fast with an ingress-shaped `503` (never translated across APIs).

Point clients at the router alias: `"<model>-router"`, `"<model>/router"`, or the bare `router` / `auto`
model names. Every routed response carries `x-warp34-route*` transparency headers (`x-warp34-route`,
`x-warp34-route-basis`, `x-warp34-route-effort`,
`x-warp34-route-latency-ms`); bases include
`cascade_trivial_local`, `cascade_intake_local`, `cascade_intake_cloud`, `cascade_reassess_cloud`,
`session_held`, and `cascade_local`. PII pinning was dropped with the old PII head — prompt content ships to
configured cloud providers unguarded, so only configure providers you trust.

## CLI scope and intentional omissions

The deployment settings (`--api-key`, `--api-key-env`, `--no-webui`,
`--served-model-name` / `--alias` / `-a`, `--max-num-seqs`, `--max-model-len`,
`--reasoning-effort`, `--reasoning-budget`, `--reasoning-budget-message`,
`--no-reasoning-effort-budget`) are **serve-only**.
`serve` rejects single-prompt generation, benchmarking, and oracle-only options
it formerly accepted without effect (such as `--batch-size`, `--stage`, `--prompt`,
`--prompt-file`, `--prompt-len`, `--gen-len`, `--max-tokens`, `--golden`,
`--dump-dir`, `--compare-tp2`, and `--out`). In particular, `--batch-size` is a
benchmark option; use `--max-num-seqs` for serving.

We deliberately retain the fixed FP16 target spine, automatic checkpoint
quantization detection, SDK-owned Hub credentials/cache, built-in Qwen parsers,
and validated prefill/mixed-batch tuning. No arbitrary dtype/backend selection,
remote model code, `n>1` sampling, or scheduler tuning
flags are added. TLS/CORS remain reverse-proxy responsibilities. Request logging,
watchdogs, and graceful-drain policy are separate future operational work—not
features a reverse proxy can completely replace.
