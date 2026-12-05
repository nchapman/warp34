//! Serialization parity and cascade routing integration tests for the native cascade router.
//!
//! The encoder/heads/`P(pass)` goldens were removed with the old router; what remains
//! verifies the request serializer (role blocks the cascade observes) and the cascade decision
//! flow end to end.

use warp34_host::cascade_router::{
    cascade::{CascadeInput, Lane, decide_cascade, extract_reasoning},
    input::{ApiProtocol, TurnEvent, serialize_request},
    policy::{CloudCandidate, HeldTarget, RouteTarget, RoutingBasis},
    registry::{ProviderEndpoint, WireDialect},
};

#[test]
fn canonical_serializer_formats_openai_anthropic_and_responses() {
    let openai = serde_json::json!({
        "messages": [
            {"role": "system", "content": "x-anthropic-billing-header: foo\nBe terse."},
            {"role": "user", "content": "Run ls"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "bash", "arguments": "{\"cmd\":\"ls\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_abc", "content": "README.md"}
        ],
        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
    });
    let turn = serialize_request(ApiProtocol::OpenAiChat, &openai);
    assert!(turn.has_tools);
    assert_eq!(turn.last_role, "user");
    assert_eq!(turn.blocks.len(), 5);
    assert_eq!(turn.blocks[0].role, "system");
    assert!(
        turn.blocks[0]
            .content
            .contains("\"type\": \"tool_definitions\"")
    );
    assert_eq!(
        turn.blocks[1].content,
        "[{\"text\": \"Be terse.\", \"type\": \"text\"}]"
    );
    assert_eq!(
        turn.blocks[2].content,
        "[{\"text\": \"Run ls\", \"type\": \"text\"}]"
    );
    assert!(turn.blocks[3].content.contains("\"id\": \"t1\""));
    assert!(turn.blocks[3].content.contains("\"type\": \"tool_use\""));
    assert_eq!(turn.blocks[4].role, "user");
    assert!(turn.blocks[4].content.contains("\"tool_use_id\": \"t1\""));
    assert!(turn.blocks[4].content.contains("\"type\": \"tool_result\""));
    assert!(
        turn.blocks[4]
            .content
            .contains("\"content\": [{\"text\": \"README.md\", \"type\": \"text\"}]")
    );

    // Base64 media DoS guard: large inline image payloads must collapse to a tiny placeholder.
    let huge_b64 = "A".repeat(100_000);
    let media_req = serde_json::json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image."},
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{huge_b64}")}}
            ]
        }]
    });
    let media_turn = serialize_request(ApiProtocol::OpenAiChat, &media_req);
    assert!(media_turn.has_images);
    assert!(
        media_turn.serialized_text().len() < 256,
        "base64 media payload was not bounded: {} bytes",
        media_turn.serialized_text().len()
    );
}

#[test]
fn responses_reasoning_item_maps_to_assistant() {
    let resp_reasoning = serde_json::json!({
        "input": [
            {"role": "user", "content": "Solve x+1=2"},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "x must be 1"}]},
            {"role": "assistant", "content": "x = 1"}
        ]
    });
    let rturn = serialize_request(ApiProtocol::OpenAiResponses, &resp_reasoning);
    assert_eq!(rturn.blocks.len(), 2);
    assert_eq!(rturn.blocks[1].role, "assistant");
    assert!(rturn.blocks[1].content.contains("x must be 1"));
}

#[test]
fn canonical_serializer_handles_anthropic_and_responses() {
    let anth = serde_json::json!({
        "system": "Sys prompt",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
    });
    let turn = serialize_request(ApiProtocol::AnthropicMessages, &anth);
    assert!(!turn.has_tools);
    assert_eq!(turn.blocks.len(), 2);
    assert_eq!(
        turn.blocks[0].serialized(),
        "<|im_start|>system\n[{\"text\": \"Sys prompt\", \"type\": \"text\"}]<|im_end|>\n"
    );
    assert_eq!(
        turn.blocks[1].serialized(),
        "<|im_start|>user\n[{\"text\": \"Hi\", \"type\": \"text\"}]<|im_end|>\n"
    );

    let resp = serde_json::json!({
        "instructions": "Code carefully",
        "input": "Fix bug"
    });
    let turn = serialize_request(ApiProtocol::OpenAiResponses, &resp);
    assert_eq!(turn.blocks.len(), 2);
    assert_eq!(
        turn.blocks[0].serialized(),
        "<|im_start|>system\n[{\"text\": \"Code carefully\", \"type\": \"text\"}]<|im_end|>\n"
    );
    assert_eq!(
        turn.blocks[1].serialized(),
        "<|im_start|>user\n[{\"text\": \"Fix bug\", \"type\": \"text\"}]<|im_end|>\n"
    );
}

fn cloud_candidate(tier_label: &'static str, wire: &str) -> CloudCandidate {
    CloudCandidate {
        tier_label,
        name: wire.to_string(),
        wire: wire.to_string(),
        endpoint: ProviderEndpoint {
            provider_id: "test".to_string(),
            base_url: "http://localhost".to_string(),
            dialect: WireDialect::OpenAiChatCompat,
            api_key: None,
            env_hint: "TEST_KEY".to_string(),
        },
        fallback_endpoint: None,
        price_override: Some([1.0; 4]),
        capabilities: Default::default(),
    }
}

#[test]
fn cascade_intake_tier_routes_serialized_task() {
    // A serialized task-start request feeds the cascade: a CLOUD intake lane spills to the
    // primary (first-configured) cloud candidate; LOCAL stays local.
    let req = serde_json::json!({
        "messages": [{"role": "user", "content": "Refactor the parser across three modules."}]
    });
    let turn = serialize_request(ApiProtocol::OpenAiChat, &req);
    assert!(matches!(turn.event, TurnEvent::TaskStart));
    let cands = [
        cloud_candidate("standard", "std"),
        cloud_candidate("frontier", "front"),
    ];
    let cloud = decide_cascade(&CascadeInput {
        intake_tier: Some(Lane::Cloud),
        struggle_score: 0.0,
        struggle_threshold: 0.53,
        event: turn.event,
        held_target: None,
        cloud_candidates: &cands,
        local_base_effort: "high".to_string(),
    });
    match cloud.target {
        RouteTarget::Cloud(c) => assert_eq!(c.wire, "std"),
        RouteTarget::Local => panic!("CLOUD intake should spill to cloud"),
    }
    assert_eq!(cloud.basis, RoutingBasis::CascadeIntakeCloud);

    let local = decide_cascade(&CascadeInput {
        intake_tier: Some(Lane::Local),
        struggle_score: 0.0,
        struggle_threshold: 0.53,
        event: turn.event,
        held_target: None,
        cloud_candidates: &cands,
        local_base_effort: "high".to_string(),
    });
    assert!(matches!(local.target, RouteTarget::Local));
    assert_eq!(local.basis, RoutingBasis::CascadeIntakeLocal);
}

#[test]
fn cascade_observation_escalates_on_struggle_reasoning() {
    // A continuing turn with exposed struggle reasoning escalates a held-local session.
    let req = serde_json::json!({
        "messages": [
            {"role": "user", "content": "Fix the bug"},
            {"role": "assistant", "content": "hmm wait, let me reconsider. actually that failed. ugh, let me re-check the assumption again and again"},
            {"role": "tool", "content": "error: still failing"}
        ]
    });
    let turn = serialize_request(ApiProtocol::OpenAiChat, &req);
    let reasoning = extract_reasoning(&turn.blocks);
    assert!(reasoning.contains("hmm"));
    let cands = [cloud_candidate("standard", "std")];
    let held = HeldTarget::Local;
    let d = decide_cascade(&CascadeInput {
        intake_tier: None,
        struggle_score: 0.9,
        struggle_threshold: 0.53,
        event: turn.event,
        held_target: Some(&held),
        cloud_candidates: &cands,
        local_base_effort: "high".to_string(),
    });
    assert!(matches!(d.target, RouteTarget::Cloud(_)));
    assert_eq!(d.basis, RoutingBasis::CascadeObservationSpill);
}
