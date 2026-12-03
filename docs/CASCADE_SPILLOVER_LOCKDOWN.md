# Cascade Cloud Spillover — Protocol-Matched Lockdown (Decision Record)

> **Status:** adopted on `fix/arc-router-spillover` (`ec46a10`), relaxed to protocol-matched
> spillover (Chat / Responses / Anthropic each spill to their own matching endpoint). Supersedes the
> universal cross-dialect router plan (implementation and audit fixes archived on branch
> `archive/universal-router`, `4c75136`; the plan document itself is no longer in the tree).

## Problem (still real)

Clients (pi, OpenCode, Claude Code, Codex CLI) see one logical model
(`<alias>-router`) while the cascade router multiplexes local GPU turns and heterogeneous
cloud models. Clients therefore replay model-bound continuation state
(encrypted `reasoning_details`, Anthropic thinking signatures, foreign tool-call
ID formats) across backends, causing cross-model 400s. The cross-model history
sanitizer in `cascade_router/proxy.rs` (encrypted-reasoning stripping, thinking-
signature removal, tool-ID normalization, vision downgrade) addresses this and
is retained.

## Attempted solution: universal hub — abandoned

The original plan translated any ingress dialect (`/v1/chat/completions`,
`/v1/responses`, `/v1/messages`) through a canonical OpenAI Chat hub into any
egress dialect (OpenRouter / OpenAI-native / Anthropic-native / compat), with
per-model `models.dev` `provider.{npm,api}` resolution.

It was implemented, hardened twice, and audited against LiteLLM. The audit still
found 2 critical + 9 important defects (SSE EOF-without-terminal rendering
success, typeless Responses items dropped, `content_filter` erased, unbounded
accumulators, …). Each wire dialect pair is a permanent maintenance surface;
the N+M adapter count understates the protocol-state-machine complexity.

**Verdict: not safe to enable, not worth maintaining.** Full implementation and
audit fixes are archived on branch `archive/universal-router` (`4c75136`,
parent `f71a871`) — retrievable, not deleted.

## Adopted solution: wire-protocol lock (no translation)

Spillover is **protocol-matched**: the ingress API must equal the cloud endpoint's wire dialect — a
protocol lock, not a vendor lock, and **never a translation**. OpenAI Chat spills to any
Chat-speaking endpoint (OpenRouter, opencode, Gemini-openai, custom OpenAI-compatible gateways);
OpenAI Responses spills to a `/responses` endpoint (native OpenAI / OpenRouter); Anthropic
Messages spills to an Anthropic-native endpoint. This is native passthrough per protocol — the
universal-hub translation remains rejected for the audit reasons above.

1. **Egress:** native passthrough bodies to `{base}/chat/completions`, `{base}/responses`, or
   `{base}/messages` per the ingress protocol; Anthropic-native uses `x-api-key` +
   `anthropic-version` auth. Usage/spend accounting on raw bytes. Per-model `models.dev`
   overrides still resolve endpoints; an Anthropic-native primary with a provider-level Chat
   bridge fallback routes Chat ingress through the bridge.
2. **Startup fail-fast:** a `--router-cloud-models` entry resolving to an Anthropic-native
   endpoint with **no** Chat bridge is a config error naming the entry (`policy.rs`).
3. **Ingress fail-fast:** each ingress protocol decides only against cloud candidates that natively
   speak it. A cloud-bound decision with no protocol match returns an ingress-shaped **503**
   (`server/http.rs`) — never translated, never silently queued locally, not counted as an
   upstream cloud error.
4. **Stateless only:** no `previous_response_id` / server-state continuation across the cloud
   boundary.

Native safety-signal rendering was kept from the audit: Anthropic `refusal`
stop_reason outranks partial tool calls; Responses `content_filter` renders
`incomplete` with the provider reason, never `completed`.