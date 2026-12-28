// SPDX-License-Identifier: MIT OR Apache-2.0

use axum::body::Body;
use axum::extract::State;
use axum::http::header::CONTENT_TYPE;
use axum::response::Response;
use axum::routing::post;
use axum::{Json, Router};
use petunia_providers::{
    collect_turn_stream, AnthropicMessagesProvider, GoogleGeminiProvider, ModelProvider,
    OpenAiResponsesProvider, TurnRequest,
};
use petunia_types::{
    ApiProtocol, CanonicalMessage, CanonicalRole, ContentBlock, ModelOrigin, ModelSpec,
    ToolDefinition, UsageStatus,
};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

fn test_http_client() -> reqwest::Client {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
    reqwest::Client::new()
}

#[derive(Clone)]
struct MockState {
    captured_bodies: Arc<Mutex<Vec<Value>>>,
    sse_chunks: Arc<Vec<String>>,
    hold_after_chunk: Option<usize>,
    gate: Arc<tokio::sync::Notify>,
}

async fn spawn_mock_sse_server(
    path: &str,
    sse_chunks: Vec<String>,
    hold_after_chunk: Option<usize>,
) -> (String, Arc<Mutex<Vec<Value>>>, Arc<tokio::sync::Notify>) {
    let captured = Arc::new(Mutex::new(Vec::new()));
    let gate = Arc::new(tokio::sync::Notify::new());
    let state = MockState {
        captured_bodies: captured.clone(),
        sse_chunks: Arc::new(sse_chunks),
        hold_after_chunk,
        gate: gate.clone(),
    };

    let app = Router::new()
        .route(
            path,
            post(|State(st): State<MockState>, Json(body): Json<Value>| async move {
                st.captured_bodies.lock().unwrap().push(body);
                let chunks = st.sse_chunks.clone();
                let hold = st.hold_after_chunk;
                let gate = st.gate.clone();

                let stream = async_stream(chunks, hold, gate);
                Response::builder()
                    .status(200)
                    .header(CONTENT_TYPE, "text/event-stream")
                    .header("x-request-id", "req_mock_123")
                    .header("request-id", "ant_req_456")
                    .body(Body::from_stream(stream))
                    .unwrap()
            }),
        )
        .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), captured, gate)
}

fn async_stream(
    chunks: Arc<Vec<String>>,
    hold_after: Option<usize>,
    gate: Arc<tokio::sync::Notify>,
) -> impl futures::Stream<Item = Result<bytes::Bytes, std::io::Error>> + Send + 'static {
    let (tx, rx) = tokio::sync::mpsc::channel(16);
    tokio::spawn(async move {
        for (i, chunk) in chunks.iter().enumerate() {
            if tx.send(Ok(bytes::Bytes::from(chunk.clone()))).await.is_err() {
                return;
            }
            if hold_after == Some(i) {
                gate.notified().await;
            }
        }
    });
    tokio_stream::wrappers::ReceiverStream::new(rx)
}

#[tokio::test]
async fn openai_responses_wire_cassette_parses_cache_ttl_and_discards_truncated_tool_json() {
    let sse = vec![
        "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_01\",\"model\":\"gpt-6.2-sol-2026\"}}\n\n".to_string(),
        "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Checking \"}\n\n".to_string(),
        "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"reasoning\",\"id\":\"rs_1\",\"encrypted_content\":\"ENC_BLOB\"}}\n\n".to_string(),
        // Valid tool call
        "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"call_ok_1\",\"name\":\"z_tool\",\"arguments\":\"{\\\"k\\\":1}\"}}\n\n".to_string(),
        // Truncated malformed tool call JSON — MUST be discarded!
        "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"call_bad\",\"name\":\"z_tool\",\"arguments\":\"{\\\"k\\\":\"}}\n\n".to_string(),
        "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_01\",\"model\":\"gpt-6.2-sol-2026\",\"status\":\"completed\",\"usage\":{\"input_tokens\":10000,\"input_tokens_details\":{\"cached_tokens\":6000,\"cache_write_tokens\":2500,\"cache_write_tokens_details\":{\"ttl_30m_tokens\":2000,\"ttl_12h_tokens\":500}},\"output_tokens\":500,\"output_tokens_details\":{\"reasoning_tokens\":150},\"total_tokens\":10500}}}\n\n".to_string(),
    ];

    let (base_url, captured, _) = spawn_mock_sse_server("/responses", sse, None).await;
    let provider = OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        base_url,
        test_http_client(),
        "test-key",
    );

    let req = TurnRequest {
        model: ModelSpec {
            provider: "openai".into(),
            api_protocol: ApiProtocol::OpenAiResponses,
            model: "gpt-6.2-sol".into(),
            reasoning_effort: Some("high".into()),
            context_window: 200_000,
            max_output_tokens: 4096,
        },
        prompt_cache_key: "petunia:conv:abc".into(),
        system_blocks: vec!["Base policy".into(), "Company rules".into()],
        tools: vec![
            ToolDefinition {
                name: "z_tool".into(),
                description: "Z".into(),
                input_schema: json!({"type":"object","properties":{"b":{},"a":{}}}),
            },
            ToolDefinition {
                name: "a_tool".into(),
                description: "A".into(),
                input_schema: json!({"type":"object"}),
            },
        ],
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::Text { text: "go".into() }],
        }],
        allow_parallel_tool_calls: true,
    };

    let stream = provider
        .stream_turn(req, CancellationToken::new())
        .await
        .unwrap();
    let out = collect_turn_stream(stream, "gpt-6.2-sol", |_| {}).await;

    assert!(!out.cancelled);
    assert!(out.error.is_none());
    assert_eq!(out.served_model, "gpt-6.2-sol-2026");
    assert_eq!(out.provider_request_id.as_deref(), Some("resp_01"));
    assert_eq!(out.usage.usage_status, UsageStatus::Exact);
    assert_eq!(out.usage.uncached_input_tokens, Some(1500));
    assert_eq!(out.usage.cache_read_tokens, Some(6000));
    assert_eq!(out.usage.cache_write_tokens, Some(2500));
    assert_eq!(out.usage.reasoning_tokens, Some(150));

    // Only the valid tool call survives; truncated JSON tool call was dropped!
    let tool_calls: Vec<_> = out
        .blocks
        .iter()
        .filter(|b| matches!(b, ContentBlock::ToolCall { .. }))
        .collect();
    assert_eq!(tool_calls.len(), 1);
    assert!(out
        .blocks
        .iter()
        .any(|b| matches!(b, ContentBlock::OpaqueReasoning { .. })));

    // Inspect captured request body invariants.
    let body = captured.lock().unwrap()[0].clone();
    assert_eq!(body["store"], false);
    assert_eq!(body["prompt_cache_key"], "petunia:conv:abc");
    assert_eq!(body["input"][0]["role"], "developer");
    // Tools must be sorted alphabetically: a_tool before z_tool.
    assert_eq!(body["tools"][0]["name"], "a_tool");
    assert_eq!(body["tools"][1]["name"], "z_tool");
}

#[tokio::test]
async fn anthropic_wire_cassette_preserves_message_start_ttl_split_even_on_midstream_cancel() {
    let sse = vec![
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_01\",\"model\":\"claude-opus-4-6\",\"usage\":{\"input_tokens\":400,\"cache_creation_input_tokens\":1200,\"cache_read_input_tokens\":8000,\"cache_creation\":{\"ephemeral_5m_input_tokens\":200,\"ephemeral_1h_input_tokens\":1000},\"output_tokens\":1}}}\n\n".to_string(),
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"Hello \"}}\n\n".to_string(),
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":99}}\n\n".to_string(),
    ];

    // Pause stream right after chunk 1 (after message_start + text delta) so we can cancel mid-stream!
    let (base_url, captured, _gate) = spawn_mock_sse_server("/v1/messages", sse, Some(1)).await;
    let provider = AnthropicMessagesProvider::with_base_url(
        "anthropic",
        base_url,
        test_http_client(),
        "ant-key",
    );

    let req = TurnRequest {
        model: ModelSpec {
            provider: "anthropic".into(),
            api_protocol: ApiProtocol::AnthropicMessages,
            model: "claude-opus-4-6".into(),
            reasoning_effort: None,
            context_window: 200_000,
            max_output_tokens: 4096,
        },
        prompt_cache_key: "petunia:conv:ant".into(),
        system_blocks: vec!["System".into()],
        tools: vec![ToolDefinition {
            name: "read_doc".into(),
            description: "Read doc".into(),
            input_schema: json!({"type":"object"}),
        }],
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::Text { text: "go".into() }],
        }],
        allow_parallel_tool_calls: true,
    };

    let cancel = CancellationToken::new();
    let stream = provider.stream_turn(req, cancel.clone()).await.unwrap();
    let cancel_on_delta = cancel.clone();
    let out = collect_turn_stream(stream, "claude-opus-4-6", move |_| {
        cancel_on_delta.cancel();
    })
    .await;

    assert!(out.cancelled);
    assert_eq!(out.usage.usage_status, UsageStatus::Partial);
    assert_eq!(out.usage.uncached_input_tokens, Some(400));
    assert_eq!(out.usage.cache_read_tokens, Some(8000));
    assert_eq!(out.usage.cache_write_tokens, Some(1200));
    let split = out.usage.cache_write_ttl_split.unwrap();
    assert_eq!(split.ephemeral_5m_tokens, Some(200));
    assert_eq!(split.ephemeral_1h_tokens, Some(1000));

    // Verify <= 4 cache_control breakpoints in wire payload.
    let body = captured.lock().unwrap()[0].clone();
    let s = serde_json::to_string(&body).unwrap();
    assert!(s.matches("cache_control").count() <= 4);
}

#[tokio::test]
async fn gemini_wire_cassette_replaces_cumulative_usage_and_leaves_cache_write_none() {
    let sse = vec![
        "data: {\"responseId\":\"gem_1\",\"modelVersion\":\"gemini-2.5-pro\",\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hi \"}]}}],\"usageMetadata\":{\"promptTokenCount\":2000,\"toolUsePromptTokenCount\":200,\"cachedContentTokenCount\":1500,\"candidatesTokenCount\":10,\"thoughtsTokenCount\":50,\"totalTokenCount\":2260}}\n\n".to_string(),
        "data: {\"responseId\":\"gem_1\",\"modelVersion\":\"gemini-2.5-pro\",\"candidates\":[{\"finishReason\":\"STOP\",\"content\":{\"parts\":[{\"text\":\"there\"}]}}],\"usageMetadata\":{\"promptTokenCount\":2000,\"toolUsePromptTokenCount\":200,\"cachedContentTokenCount\":1500,\"candidatesTokenCount\":40,\"thoughtsTokenCount\":100,\"totalTokenCount\":2340}}\n\n".to_string(),
    ];

    let (base_url, _, _) =
        spawn_mock_sse_server("/v1beta/models/gemini-2.5-pro:streamGenerateContent", sse, None)
            .await;
    let provider = GoogleGeminiProvider::with_base_url(
        "gemini",
        base_url,
        test_http_client(),
        "gem-key",
    );

    let req = TurnRequest {
        model: ModelSpec {
            provider: "gemini".into(),
            api_protocol: ApiProtocol::GoogleGemini,
            model: "gemini-2.5-pro".into(),
            reasoning_effort: None,
            context_window: 1_000_000,
            max_output_tokens: 4096,
        },
        prompt_cache_key: "petunia:conv:gem".into(),
        system_blocks: vec!["Sys".into()],
        tools: vec![],
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::Text { text: "hi".into() }],
        }],
        allow_parallel_tool_calls: true,
    };

    let stream = provider
        .stream_turn(req, CancellationToken::new())
        .await
        .unwrap();
    let out = collect_turn_stream(stream, "gemini-2.5-pro", |_| {}).await;
    assert_eq!(out.text, "Hi there");
    assert_eq!(out.usage.usage_status, UsageStatus::Exact);
    // Input = 2000 + 200 = 2200; cached = 1500 => uncached = 700
    assert_eq!(out.usage.uncached_input_tokens, Some(700));
    assert_eq!(out.usage.cache_read_tokens, Some(1500));
    assert_eq!(out.usage.cache_write_tokens, None);
    // Output = 40 + 100 = 140
    assert_eq!(out.usage.output_tokens, Some(140));
    assert_eq!(out.usage.reasoning_tokens, Some(100));
}

#[test]
fn cross_provider_request_builders_strip_foreign_opaque_reasoning() {
    let ant_origin = ModelOrigin {
        provider: "anthropic".into(),
        api_protocol: ApiProtocol::AnthropicMessages,
        model: "claude-opus-4-6".into(),
    };
    let gem_origin = ModelOrigin {
        provider: "gemini".into(),
        api_protocol: ApiProtocol::GoogleGemini,
        model: "gemini-2.5-pro".into(),
    };
    let oai_origin = ModelOrigin {
        provider: "openai".into(),
        api_protocol: ApiProtocol::OpenAiResponses,
        model: "gpt-6.2-sol".into(),
    };

    let req = TurnRequest {
        model: ModelSpec {
            provider: "openai".into(),
            api_protocol: ApiProtocol::OpenAiResponses,
            model: "gpt-6.2-sol".into(),
            reasoning_effort: None,
            context_window: 200_000,
            max_output_tokens: 4096,
        },
        prompt_cache_key: "petunia:conv:cross".into(),
        system_blocks: vec!["Sys".into()],
        tools: vec![],
        messages: vec![
            CanonicalMessage {
                role: CanonicalRole::User,
                blocks: vec![ContentBlock::Text { text: "q1".into() }],
            },
            CanonicalMessage {
                role: CanonicalRole::Assistant,
                blocks: vec![
                    ContentBlock::OpaqueReasoning {
                        origin: ant_origin,
                        raw: json!({"type":"thinking","thinking":"SECRET_ANT","signature":"SIG_A"}),
                    },
                    ContentBlock::OpaqueReasoning {
                        origin: gem_origin,
                        raw: json!({"thought":true,"thoughtSignature":"SIG_G"}),
                    },
                    ContentBlock::OpaqueReasoning {
                        origin: oai_origin,
                        raw: json!({"type":"reasoning","id":"rs_keep","encrypted_content":"KEEP_OAI"}),
                    },
                    ContentBlock::Text { text: "a1".into() },
                ],
            },
        ],
        allow_parallel_tool_calls: true,
    };

    let provider = OpenAiResponsesProvider::openai(test_http_client(), "k");
    let body = provider.build_request_body(&req).unwrap();
    let s = serde_json::to_string(&body).unwrap();
    assert!(s.contains("KEEP_OAI"), "same-origin OpenAI reasoning must replay");
    assert!(!s.contains("SECRET_ANT"), "foreign Anthropic thinking must be stripped");
    assert!(!s.contains("SIG_G"), "foreign Gemini signature must be stripped");
}

#[tokio::test]
async fn openai_failed_preserves_billed_usage_and_midstream_cancel_is_unavailable() {
    // 1. response.failed carrying billed usage
    let sse_failed = vec![
        "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_fail_1\",\"model\":\"gpt-6.2-sol\"}}\n\n".to_string(),
        "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"id\":\"resp_fail_1\",\"model\":\"gpt-6.2-sol\",\"error\":{\"message\":\"rate_limit\"},\"usage\":{\"input_tokens\":500,\"input_tokens_details\":{\"cached_tokens\":100},\"output_tokens\":20,\"total_tokens\":520}}}\n\n".to_string(),
    ];
    let (base_url, _, _) = spawn_mock_sse_server("/responses", sse_failed, None).await;
    let provider = OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        base_url,
        test_http_client(),
        "k",
    );
    let req = TurnRequest {
        model: ModelSpec {
            provider: "openai".into(),
            api_protocol: ApiProtocol::OpenAiResponses,
            model: "gpt-6.2-sol".into(),
            reasoning_effort: None,
            context_window: 200_000,
            max_output_tokens: 1024,
        },
        prompt_cache_key: "k1".into(),
        system_blocks: vec!["s".into()],
        tools: vec![],
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::Text { text: "hi".into() }],
        }],
        allow_parallel_tool_calls: true,
    };
    let stream = provider.stream_turn(req.clone(), CancellationToken::new()).await.unwrap();
    let out = collect_turn_stream(stream, "gpt-6.2-sol", |_| {}).await;
    assert!(out.error.is_some());
    assert_eq!(out.usage.usage_status, UsageStatus::Partial);
    assert_eq!(out.usage.uncached_input_tokens, Some(400));
    assert_eq!(out.usage.cache_read_tokens, Some(100));

    // 2. Mid-stream cancel before terminal OpenAI event -> UsageStatus::Unavailable (NOT fake 0!)
    let sse_cancel = vec![
        "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_c_1\",\"model\":\"gpt-6.2-sol\"}}\n\n".to_string(),
        "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n".to_string(),
    ];
    let (base_url2, _, _) = spawn_mock_sse_server("/responses", sse_cancel, Some(1)).await;
    let provider2 = OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        base_url2,
        test_http_client(),
        "k",
    );
    let cancel = CancellationToken::new();
    let stream2 = provider2.stream_turn(req, cancel.clone()).await.unwrap();
    let cancel_cb = cancel.clone();
    let out2 = collect_turn_stream(stream2, "gpt-6.2-sol", move |_| cancel_cb.cancel()).await;
    assert!(out2.cancelled);
    assert_eq!(out2.usage.usage_status, UsageStatus::Unavailable);
    assert_eq!(out2.usage.uncached_input_tokens, None);
    assert_eq!(out2.usage.output_tokens, None);
}

#[tokio::test]
async fn openrouter_responses_captures_provider_cost_and_session_id() {
    let sse = vec![
        "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"or_1\",\"model\":\"openai/gpt-6.2-sol\",\"status\":\"completed\",\"usage\":{\"input_tokens\":1000,\"input_tokens_details\":{\"cached_tokens\":500},\"output_tokens\":100,\"total_tokens\":1100,\"cost\":\"0.00235\"}}}\n\n".to_string(),
    ];
    let (base_url, captured, _) = spawn_mock_sse_server("/responses", sse, None).await;
    let provider = OpenAiResponsesProvider::with_base_url(
        "openrouter",
        ApiProtocol::OpenRouterResponses,
        base_url,
        test_http_client(),
        "or-key",
    );
    let req = TurnRequest {
        model: ModelSpec {
            provider: "openrouter".into(),
            api_protocol: ApiProtocol::OpenRouterResponses,
            model: "openai/gpt-6.2-sol".into(),
            reasoning_effort: None,
            context_window: 200_000,
            max_output_tokens: 1024,
        },
        prompt_cache_key: "petunia:conv:or1".into(),
        system_blocks: vec!["s".into()],
        tools: vec![],
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::Text { text: "hi".into() }],
        }],
        allow_parallel_tool_calls: true,
    };
    let stream = provider.stream_turn(req, CancellationToken::new()).await.unwrap();
    let out = collect_turn_stream(stream, "openai/gpt-6.2-sol", |_| {}).await;
    assert_eq!(
        out.usage.provider_cost_usd.map(|d| d.to_string()).as_deref(),
        Some("0.00235")
    );
    let body = captured.lock().unwrap()[0].clone();
    assert_eq!(body["session_id"], "petunia:conv:or1");
}
