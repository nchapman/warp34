# ARC-1.0 Universal Cloud Spillover & Cross-Dialect Router Plan

> **Branch:** `fix/arc-router-spillover`
> **Goal:** Make `warp34`'s ARC-1.0 router (`<alias>-router`) seamlessly multiplex local inference and heterogeneous cloud models across providers and wire dialects without cross-model 400 errors, stateful continuation leaks, or provider-specific spaghetti.

---

## 1. Problem Statement

When a client (such as `pi`, OpenCode, Claude Code, or Codex CLI) talks to `warp34` via a single logical model name (`<alias>-router`, e.g. `ornith-1.5-35b-a3b-router`), two structural mismatches arise:

1. **The client believes every turn is served by a single model (`isSameModel === true`).**
   - When switching models explicitly on the client side, clients strip model-specific replay state (encrypted reasoning tokens, cryptographic thinking signatures, provider-specific tool-call ID formats) because Model $B$ can never verify or decrypt cryptographic state minted by Model $A$.
   - Behind `<alias>-router`, ARC-1.0 can route Turn $1\dots k$ to Local Qwen, Turn $k+1\dots m$ to Cloud Model $A$ (e.g. `opencode-go/muse-spark-1.3-contributor`, backed by OpenAI Responses), and Turn $m+1$ to Cloud Model $B$ (e.g. `opencode-go/gemini-4-argon` or `anthropic/claude-sonnet-4-6`).
   - Because the client only sees `model = "ornith-1.5-35b-a3b-router"`, it replays Model $A$'s encrypted continuation tokens (`reasoning_details` with `format: "openai-responses-v1"`, `type: "reasoning.encrypted"`, `id: "rs_..."`, or Anthropic `signature` / `redacted_thinking`, or Gemini `thoughtSignature`) on Turn $m+1$, causing Model $B$'s gateway to fail with HTTP 400 (`"Responses continuation requires its original connection and model"` or signature verification errors).

2. **Cloud providers and multi-model gateways expose multiple wire dialects per provider.**
   - In `models.dev` (`https://models.dev/api.json`), a single provider like `opencode-go` or `opencode` defines a default top-level `{ npm, api }`, while individual models override `model.provider = { npm, api }`:
     - `@ai-sdk/openai-compatible` → OpenAI Chat Completions (`.../openai/v1/chat/completions`, e.g. `glm-5.3`, `kimi-k3`, `mimo-v2.6-pro`)
     - `@ai-sdk/openai` → OpenAI Responses / Chat (`.../openai/v1`, e.g. `muse-spark-1.3-contributor`, `gpt-5.6-luna`, `grok-4.7`)
     - `@ai-sdk/anthropic` → Anthropic Messages (`.../anthropic/v1/messages`, e.g. `claude-haiku-5-5`, `qwen3.8-max`, `qwen4-max`, `minimax-m3`)
     - `@ai-sdk/google` → Google GenAI (`.../google/v1beta`, e.g. `gemini-4-argon`)
   - Currently, `registry.rs` only inspects the top-level provider's `{ npm, api }` and ignores per-model `model.provider.{ npm, api }`, and `proxy.rs` (`supports_protocol`) refuses to translate across ingress/egress dialects.

---

## 2. Design Principles (Avoiding Complexity Explosion)

To prevent the router from growing into an $N \times M$ matrix of ad-hoc provider hacks (and to keep it under ~600 lines of clean, deterministic Rust):

1. **Single Canonical Hub (`OpenAiChat` JSON):**
   - `warp34` *already* translates all three ingress protocols (`/v1/chat/completions`, `/v1/responses` via `responses_api.rs`, `/v1/messages` via `anthropic_api.rs`) into a canonical OpenAI Chat Completions JSON representation for local GPU execution.
   - By using that same canonical OpenAI Chat representation as the hub for cloud spillover, we only need $N$ ingress adapters (already built!) and $M$ egress adapters ($N + M$, not $N \times M$).

2. **Source all provider & model dialect metadata from `models.dev`:**
   - Never hardcode per-model tables in Rust.
   - Read per-model `model.provider.api` and `model.provider.npm` overrides directly from `models.dev` in `registry.rs`, falling back to the top-level provider `{ api, npm }`.

3. **Enforce Universal Cross-Model History Invariants at the Hub Boundary:**
   - Just as `pi`'s `transformMessages` (`transform-messages.js:82-95`) and LiteLLM's `EncryptedContentAffinityCheck` (`encrypted_content_affinity_check.py:575-715`) enforce cross-model boundaries, `warp34` will enforce a single deterministic **Cross-Model History Sanitizer** whenever forwarding a conversation across backend models.

---

## 3. Architecture Overview

```text
Ingress (Client -> warp34)              Canonical Hub                  Egress (warp34 -> Target)
──────────────────────────              ─────────────                  ─────────────────────────
POST /v1/chat/completions ───────────┐                              ┌──► Local GPU Engine (Ornith / Qwen)
POST /v1/responses (responses_api.rs)├──► Canonical OpenAI Chat ────┼──► OpenAiChatCompat (/chat/completions)
POST /v1/messages  (anthropic_api.rs)┘    + History Sanitizer       ├──► OpenAiNative (/chat/completions or /responses)
                                          + Capability Adapter      ├──► AnthropicNative (/v1/messages)
                                                                    └──► GoogleGenAi (:GenerateContent / OpenAI compat)
```

---

## 4. Phase-by-Phase Implementation Plan

### Phase 1: Cross-Model History Sanitizer & Encrypted-Reasoning Boundary (`proxy.rs`)

**Objective:** Eliminate cross-model 400 errors (`"Responses continuation requires its original connection and model"`, foreign thinking signatures, and tool-call ID format incompatibilities) on multi-turn routed conversations.

1. **Encrypted Reasoning & Signature Stripping / Affinity (`sanitize_messages_for_target`):**
   - Cryptographic reasoning replay artifacts in `messages[]` or `input[]` are **only valid for the exact backend model and upstream session that minted them**:
     - OpenAI Responses / OpenCode Go `reasoning_details[]` entries (`type == "reasoning.encrypted"` or `format == "openai-responses-v1"` or `id` starting with `"rs_"`), and top-level `encrypted_content`.
     - Anthropic `thinking` block `signature` fields and `redacted_thinking` blocks when switching away from the minting Anthropic model.
     - Google Gemini `thoughtSignature` / `thought_signature` fields when switching away from the minting Gemini model.
   - **Rule:**
     - Track (or tag) which upstream `canonical_id` (`provider/model`) produced the assistant turn, or compare against the session's active held model.
     - Simpler & completely stateless rule (matching LiteLLM's fallback and `pi`'s `if (!isSameModel)`):
       - Tag outgoing encrypted reasoning item IDs or track the last upstream model per session key in `SessionState`.
       - When a request is routed to target model $T$:
         - If the conversation history contains turns from any model $\neq T$ (or if an encrypted reasoning block was not minted by $T$), strip `reasoning_details` (and `encrypted_content` / foreign `signature`s) from historical `role: "assistant"` messages before forwarding to $T$.
         - Furthermore, because OpenCode Go's `/openai/v1/chat/completions` bridge rejects `openai-responses-v1` `reasoning_details` whenever the upstream HTTP connection or model changes ("Responses continuation requires its original connection and model") and we verified via `curl` that `muse-spark-1.3-contributor` succeeds (`HTTP 200`) on multi-turn tool loops **without** `reasoning_details`, stripping `reasoning.encrypted` / `openai-responses-v1` items from `reasoning_details` in `prepare_upstream_body` guarantees zero continuation 400s across both model switches and connection-pool resets while preserving readable `reasoning_content` and `tool_calls`.

2. **Cross-Dialect Tool-Call ID Normalization:**
   - Already fixed at the local source (`Qwen3Parser::new` generates `call_<16 hex>_{idx}`).
   - In `sanitize_messages_for_target`, ensure any historical `tool_calls[].id` and matching `role: "tool"` `tool_call_id` conform to `^[a-zA-Z0-9_-]{1,64}$` (Anthropic and strict OpenAI gateways reject IDs >64 chars or containing `|` / `:`, which OpenAI Responses models sometimes emit). Remap consistently across the transcript using a deterministic per-request map when any ID violates `^[a-zA-Z0-9_-]{1,64}$`.

3. **Capability-Driven Downgrade from `models.dev` (`ModelCapabilities`):**
   - If `capabilities.reasoning == false` or `capabilities.effort_values` is empty on an `OpenAiChatCompat` model: do not inject `reasoning_effort` (already implemented in `proxy.rs:359`).
   - If `capabilities.supports_image == false` and `messages[]` contains `image_url` content parts: replace image parts with a compact text placeholder (`"[image omitted: target model does not support vision]"`) rather than failing or dropping the turn (matching `pi`'s `downgradeUnsupportedImages`).

---

### Phase 2: Per-Model `models.dev` Endpoint & Dialect Resolution (`registry.rs`)

**Objective:** Respect per-model `provider: { npm, api }` overrides in `models.dev` so multi-dialect providers (`opencode-go`, `opencode`, etc.) resolve each model's true upstream URL and `WireDialect`.

1. **Deserialize `RawModelProvider` in `registry.rs`:**
   ```rust
   #[derive(Debug, Clone, Default, Deserialize)]
   struct RawModelProvider {
       #[serde(default)]
       npm: Option<String>,
       #[serde(default)]
       api: Option<String>,
   }
   ```
   Add `#[serde(default)] provider: Option<RawModelProvider>` to `RawModel`.

2. **Resolve effective `(base_url, dialect)` per model:**
   - When `raw_model` has `provider.api` or `provider.npm`, compute the model's `base_url` and `WireDialect` from `(raw_model.provider.npm.or(prov.npm), raw_model.provider.api.or(prov.api))`.
   - Map `npm` packages cleanly to `WireDialect`:
     - `"@ai-sdk/anthropic"` → `WireDialect::AnthropicNative` (normalized `base_url` without trailing `/v1` duplication so `{base}/v1/messages` or `{base}/messages` resolves cleanly)
     - `"@ai-sdk/openai"` → `WireDialect::OpenAiNative` (supports both `/chat/completions` and `/responses`)
     - `"@ai-sdk/openai-compatible"` → `WireDialect::OpenAiChatCompat`
     - `"@ai-sdk/google"` → `WireDialect::GoogleGenAi` (or `OpenAiChatCompat` when routed via OpenCode Go's `/openai/v1/chat/completions` compatibility endpoint; see below)
   - **Important nuance for `opencode-go` / `opencode`:**
     - OpenCode Go exposes `/inference/go/openai/v1/chat/completions` (which accepts `muse-spark-1.3-contributor`, `gemini-4-argon`, `glm-5.3`, `kimi-k3`, `mimo-v2.6-pro`), `/inference/go/anthropic/v1/messages` (for `claude-haiku-5-5`, `qwen3.8-max`, `qwen4-max`, `minimax-m3`), and `/inference/go/google/v1beta/models/{model}:GenerateContent` (for `gemini-4-argon`).
     - Supporting `AnthropicNative` and `GoogleGenAi` (or `/openai/v1/chat/completions` where supported) lets `warp34` talk to **every** model in `opencode-go` and `models.dev`.

---

### Phase 3: Per-Protocol Endpoint Selection with Compat-Bridge Fallback (IMPLEMENTED)

**Status as built on `fix/arc-router-spillover`:** full hub translators (canonical Chat →
Anthropic request/SSE translation) are **deferred** — live probes showed multi-dialect gateways
(`opencode-go`, `opencode`) serve even their Anthropic-npm models (`qwen3.8-max`, `minimax-m3`)
through the `/openai/v1/chat/completions` compat bridge (`HTTP 200`), so native translation is not
required for correctness. Instead:

1. `ResolvedCloudSpec` / `CloudCandidate` / `CloudRouteTarget` carry an optional
   `fallback_endpoint` (provider-level compat bridge) alongside the per-model native endpoint.
2. `UpstreamProxy::endpoint_for_protocol` / `is_routable` select per request protocol: native
   when it matches the ingress dialect, compat bridge otherwise; unroutable pairs fall back to
   local inference exactly as before (no new 400 surface).
3. Full canonical-hub translators (`translate_chat_to_anthropic`, Chat↔Responses SSE folding)
   remain future work for single-dialect native providers unreachable via any compat bridge.

### Phase 3 (future): Cross-Dialect Egress Bridges via Canonical OpenAI Chat Hub (`proxy.rs`)

**Objective:** Allow any client ingress protocol (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`) to route to any cloud candidate regardless of the candidate's native `WireDialect`.

1. **Ingress → Canonical OpenAI Chat (Already Built!):**
   - `/v1/chat/completions`: already canonical OpenAI Chat JSON.
   - `/v1/responses`: `responses_api::translate_responses_to_chat(&body)` produces canonical OpenAI Chat JSON.
   - `/v1/messages`: `anthropic_api::translate_anthropic_to_chat(&body)` produces canonical OpenAI Chat JSON.
   - *Fast path:* When `ingress_protocol` matches the target endpoint's native `WireDialect` directly (e.g., `/v1/chat/completions` → `OpenAiChatCompat`/`OpenAiNative`, or `/v1/messages` → `AnthropicNative`, or `/v1/responses` → `OpenAiNative`), forward natively after running the Phase 1 sanitizer (zero double-translation overhead).

2. **Canonical OpenAI Chat → Egress Dialect (when `ingress_protocol != target.dialect`):**
   - **Target is `OpenAiChatCompat` / `OpenAiNative` / `OpenRouter` (`/chat/completions`):**
     - Send canonical OpenAI Chat JSON to `{base_url}/chat/completions`.
     - If ingress was `/v1/responses`, wrap the response / SSE stream with `ResponsesSseFormatter` / `build_responses_from_chat` (reusing `responses_api.rs`).
     - If ingress was `/v1/messages`, wrap the response / SSE stream with `AnthropicSseFormatter` / `build_anthropic_message` (reusing `anthropic_api.rs`).
   - **Target is `AnthropicNative` (`/v1/messages`):**
     - Add a focused `translate_chat_to_anthropic(&chat_body)` + `translate_anthropic_stream_to_chat` bridge:
       - Extracts `role: "system"` / `"developer"` into top-level `system`.
       - Converts `role: "user"` / `"assistant"` / `"tool"` messages into Anthropic `user` / `assistant` messages (merging consecutive `role: "tool"` messages into a single `role: "user"` message with `type: "tool_result"` blocks, and converting `tool_calls[]` into `type: "tool_use"` blocks).
       - Converts `tools[]` (`function.parameters` → `input_schema`) and `tool_choice` (`required` → `any`, `function` → `tool`).
       - Ensures `max_tokens` is always populated (Anthropic requires `max_tokens`; default to `16384` or model's `max_output` from `models.dev` if omitted by an OpenAI client).
       - Translates Anthropic response / SSE (`message_start`, `content_block_start/delta/stop`, `message_delta`) back into canonical OpenAI Chat chunks (or directly to `/v1/messages` on the fast path).

3. **Remove the `supports_protocol` filter exclusion:**
   - Once canonical hub translation is in place, `supports_protocol` returns `true` for all `(ClientProtocol, WireDialect)` pairs, so ARC-1.0 never silently drops a cloud candidate due to a protocol mismatch.

---

## 5. Verification & Testing Plan

1. **Unit & Property Tests (`crates/warp34-host/src/arc_router/proxy.rs` & `registry.rs`):**
   - Multi-turn transcript with `muse-spark-1.3-contributor` `reasoning_details` (`format: "openai-responses-v1"`, `type: "reasoning.encrypted"`) routed to `gemini-4-argon`: verify `reasoning_details` is stripped while `reasoning_content`, `content`, and `tool_calls` are preserved intact.
   - Multi-turn transcript with oversized/non-alphanumeric tool-call IDs (`fc_089123|item_abc...`) routed to `AnthropicNative`: verify consistent remapping across `assistant.tool_calls[].id` and `tool.tool_call_id` matching `^[a-zA-Z0-9_-]{1,64}$`.
   - `models.dev` per-model `provider.{npm, api}` resolution across `opencode-go` (`muse-spark-1.3-contributor`, `gemini-4-argon`, `qwen3.8-max`, `glm-5.3`).
   - Cross-dialect round-trip tests (OpenAI Chat ↔ Anthropic Messages, OpenAI Responses → OpenAI Chat → `ResponsesSseFormatter`, Anthropic Messages → OpenAI Chat → `AnthropicSseFormatter`).

2. **Live Integration Verification:**
   - Multi-turn tool-use conversation against `ornith-1.5-35b-a3b-router` forcing transitions across Local → `muse-spark-1.3-contributor` → `gemini-4-argon` → Local without a single HTTP 400.
   - Verify `arc.route` and `arc.upstream_error` structured logs in `docker logs`.
   - Run `mise run check-quick` and `mise run test-cpu` before merging `fix/arc-router-spillover` back to `main`.
