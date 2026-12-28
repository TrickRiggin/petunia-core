// SPDX-License-Identifier: MIT OR Apache-2.0

use axum::body::Body;
use axum::extract::State;
use axum::http::header::CONTENT_TYPE;
use axum::response::Response;
use axum::routing::post;
use axum::{Json, Router};
use petunia_providers::{
    collect_turn_stream, AnthropicMessagesProvider, GoogleGeminiProvider, ModelProvider,
    OpenAiResponsesProvider, ProviderError, TurnRequest,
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
        "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"call_ok_1\",\"name\":\"z_tool\",\"arguments\":\"{\\\"k\\\":1}\"}}\n\n".to_string(),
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
            blocks: vec![ContentBlock::text("go")],
            origin: None,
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

    let body = captured.lock().unwrap()[0].clone();
    assert_eq!(body["store"], false);
    assert_eq!(body["prompt_cache_key"], "petunia:conv:abc");
    assert_eq!(body["input"][0]["role"], "developer");
    assert_eq!(body["tools"][0]["name"], "a_tool");
    assert_eq!(body["tools"][1]["name"], "z_tool");
}

#[tokio::test]
async fn anthropic_wire_cassette_preserves_message_start_ttl_split_even_on_midstream_cancel() {
    let sse = vec![
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_01\",\"model\":\"claude-opus-4-6\",\"usage\":{\"input_tokens\":400,\"cache_creation_input_tokens\":1200,\"cache_read_input_tokens\":8000,\"cache_creation\":{\"ephemeral_5m_input_tokens\":200,\"ephemeral_1h_input_tokens\":1000},\"output_tokens\":1}}}\n\n".to_string(),
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"Hello \"}}\n\n".to_string(),
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":99}}\n\n".to_string(),
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_string(),
    ];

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
            blocks: vec![ContentBlock::text("go")],
            origin: None,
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
            blocks: vec![ContentBlock::text("hi")],
            origin: None,
        }],
        allow_parallel_tool_calls: true,
    };

    let stream = provider
        .stream_turn(req, CancellationToken::new())
        .await
        .unwrap();
    let out = collect_turn_stream(stream, "gemini-2.5-pro", |_| {}).await;
    assert!(out.error.is_none());
    assert_eq!(out.text, "Hi there");
    assert_eq!(out.usage.usage_status, UsageStatus::Exact);
    assert_eq!(out.usage.uncached_input_tokens, Some(700));
    assert_eq!(out.usage.cache_read_tokens, Some(1500));
    assert_eq!(out.usage.cache_write_tokens, None);
    assert_eq!(out.usage.output_tokens, Some(140));
    assert_eq!(out.usage.reasoning_tokens, Some(100));
}

#[tokio::test]
async fn gemini_thought_signature_preserves_visible_text_single_call_and_merges_roles() {
    let sse = vec![
        "data: {\"responseId\":\"gem_ts\",\"modelVersion\":\"gemini-2.5-pro\",\"candidates\":[{\"finishReason\":\"STOP\",\"content\":{\"parts\":[{\"thought\":true,\"text\":\"internal thinking\"},{\"text\":\"Visible answer.\",\"thoughtSignature\":\"SIG_TEXT_1\"},{\"functionCall\":{\"id\":\"gem:raw/1\",\"name\":\"lookup\",\"args\":{\"q\":\"x\"}},\"thoughtSignature\":\"SIG_FC_1\"}]}}],\"usageMetadata\":{\"promptTokenCount\":100,\"candidatesTokenCount\":20,\"totalTokenCount\":120}}\n\n".to_string(),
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

    let model = ModelSpec {
        provider: "gemini".into(),
        api_protocol: ApiProtocol::GoogleGemini,
        model: "gemini-2.5-pro".into(),
        reasoning_effort: None,
        context_window: 1_000_000,
        max_output_tokens: 4096,
    };
    let req = TurnRequest {
        model: model.clone(),
        prompt_cache_key: "petunia:conv:gem_ts".into(),
        system_blocks: vec!["Sys".into()],
        tools: vec![],
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text("go")],
            origin: None,
        }],
        allow_parallel_tool_calls: true,
    };

    let stream = provider
        .stream_turn(req, CancellationToken::new())
        .await
        .unwrap();
    let out = collect_turn_stream(stream, "gemini-2.5-pro", |_| {}).await;
    assert!(out.error.is_none());
    // Visible answer carrying thoughtSignature MUST NOT be swallowed!
    assert_eq!(out.text, "Visible answer.");
    assert_eq!(out.blocks.len(), 3, "exact order: thought + text(sig) + functionCall(sig)");
    assert!(matches!(&out.blocks[0], ContentBlock::OpaqueReasoning { .. }));
    assert!(matches!(
        &out.blocks[1],
        ContentBlock::Text { text, thought_signature: Some(sig) }
        if text == "Visible answer." && sig == "SIG_TEXT_1"
    ));
    let (norm_call_id, prov_call_id) = match &out.blocks[2] {
        ContentBlock::ToolCall {
            call_id,
            provider_call_id,
            thought_signature: Some(sig),
            ..
        } => {
            assert_eq!(sig, "SIG_FC_1");
            (call_id.clone(), provider_call_id.clone())
        }
        other => panic!("expected signed ToolCall at index 2, got {other:?}"),
    };

    // Turn 2 same-origin Gemini replay: exact ONE functionCall with thoughtSignature + merged user turns!
    let turn2_history = vec![
        CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text("checkpoint")],
            origin: None,
        },
        CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text("go")],
            origin: None,
        },
        CanonicalMessage {
            role: CanonicalRole::Assistant,
            blocks: out.blocks.clone(),
            origin: Some(model.origin()),
        },
        CanonicalMessage {
            role: CanonicalRole::Tool,
            blocks: vec![ContentBlock::ToolResult {
                call_id: norm_call_id.clone(),
                provider_call_id: prov_call_id.clone(),
                tool_name: "lookup".into(),
                is_error: false,
                content: json!({"found": true}),
            }],
            origin: None,
        },
        CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text("steer note")],
            origin: None,
        },
    ];

    let body = provider
        .build_request_body(&TurnRequest {
            model: model.clone(),
            prompt_cache_key: "petunia:conv:gem_ts".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages: turn2_history.clone(),
            allow_parallel_tool_calls: true,
        })
        .unwrap();

    let contents = body["contents"].as_array().unwrap();
    // Adjacent user turns must be merged: [user(checkpoint+go), model(3 parts), user(functionResponse+steer)]
    assert_eq!(contents.len(), 3);
    assert_eq!(contents[0]["role"], "user");
    assert_eq!(contents[0]["parts"].as_array().unwrap().len(), 2);
    assert_eq!(contents[1]["role"], "model");
    let model_parts = contents[1]["parts"].as_array().unwrap();
    assert_eq!(model_parts.len(), 3);
    let fc_count = model_parts
        .iter()
        .filter(|p| p.get("functionCall").is_some())
        .count();
    assert_eq!(fc_count, 1, "functionCall must NEVER be duplicated on Turn 2 replay");
    assert_eq!(model_parts[1]["text"], "Visible answer.");
    assert_eq!(model_parts[1]["thoughtSignature"], "SIG_TEXT_1");
    assert_eq!(model_parts[2]["thoughtSignature"], "SIG_FC_1");
    assert_eq!(model_parts[2]["functionCall"]["id"], "gem:raw/1");
    assert_eq!(contents[2]["role"], "user");
    assert_eq!(contents[2]["parts"].as_array().unwrap().len(), 2);
    assert_eq!(contents[2]["parts"][0]["functionResponse"]["id"], "gem:raw/1");

    // Cross-provider replay to Anthropic strips thoughtSignature AND replaces raw `gem:raw/1` with normalized call_id!
    let ant = AnthropicMessagesProvider::new(test_http_client(), "k");
    let ant_body = ant
        .build_request_body(&TurnRequest {
            model: ModelSpec {
                provider: "anthropic".into(),
                api_protocol: ApiProtocol::AnthropicMessages,
                model: "claude-opus-4-6".into(),
                reasoning_effort: None,
                context_window: 200_000,
                max_output_tokens: 4096,
            },
            prompt_cache_key: "k".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages: turn2_history,
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let ant_s = serde_json::to_string(&ant_body).unwrap();
    assert!(!ant_s.contains("SIG_TEXT_1"));
    assert!(!ant_s.contains("SIG_FC_1"));
    assert!(!ant_s.contains("gem:raw/1"), "unnormalized foreign provider_call_id must NOT be sent to Anthropic");
    assert!(ant_s.contains(&norm_call_id), "normalized call_id must be used cross-provider");
}

#[tokio::test]
async fn incomplete_refused_and_premature_eof_streams_fail_closed_across_all_providers() {
    // 1. OpenAI premature EOF before response.completed -> Stream error
    let (u1, _, _) = spawn_mock_sse_server(
        "/responses",
        vec![
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r_eof\",\"model\":\"gpt-6.2-sol\"}}\n\n".into(),
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"half sentence\"}\n\n".into(),
        ],
        None,
    )
    .await;
    let oai1 = OpenAiResponsesProvider::with_base_url("openai", ApiProtocol::OpenAiResponses, u1, test_http_client(), "k");
    let req_oai = TurnRequest {
        model: ModelSpec {
            provider: "openai".into(),
            api_protocol: ApiProtocol::OpenAiResponses,
            model: "gpt-6.2-sol".into(),
            reasoning_effort: None,
            context_window: 200_000,
            max_output_tokens: 1024,
        },
        prompt_cache_key: "k".into(),
        system_blocks: vec![],
        tools: vec![],
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text("hi")],
            origin: None,
        }],
        allow_parallel_tool_calls: true,
    };
    let out1 = collect_turn_stream(oai1.stream_turn(req_oai.clone(), CancellationToken::new()).await.unwrap(), "gpt-6.2-sol", |_| {}).await;
    assert!(matches!(out1.error, Some(ProviderError::Stream { .. })));

    // 2. OpenAI response.incomplete -> IncompleteResponse error (never Done!)
    let (u2, _, _) = spawn_mock_sse_server(
        "/responses",
        vec![
            "data: {\"type\":\"response.incomplete\",\"response\":{\"id\":\"r_inc\",\"model\":\"gpt-6.2-sol\",\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"usage\":{\"input_tokens\":100,\"output_tokens\":50,\"total_tokens\":150}}}\n\n".into(),
        ],
        None,
    )
    .await;
    let oai2 = OpenAiResponsesProvider::with_base_url("openai", ApiProtocol::OpenAiResponses, u2, test_http_client(), "k");
    let out2 = collect_turn_stream(oai2.stream_turn(req_oai.clone(), CancellationToken::new()).await.unwrap(), "gpt-6.2-sol", |_| {}).await;
    assert!(matches!(out2.error, Some(ProviderError::IncompleteResponse { .. })));
    assert_eq!(out2.usage.usage_status, UsageStatus::Partial);

    // 2b. OpenAI refusal events + missing/non-string function_call arguments -> Refusal error & no invented `{}`!
    let (u2b, _, _) = spawn_mock_sse_server(
        "/responses",
        vec![
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r_ref\",\"model\":\"gpt-6.2-sol\"}}\n\n".into(),
            "data: {\"type\":\"response.output_item.done\",\"item\":{\"type\":\"function_call\",\"call_id\":\"c_missing\",\"name\":\"write_item\"}}\n\n".into(),
            "data: {\"type\":\"response.refusal.delta\",\"delta\":\"Cannot comply.\"}\n\n".into(),
            "data: {\"type\":\"response.refusal.done\",\"refusal\":\"Cannot comply.\"}\n\n".into(),
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"r_ref\",\"model\":\"gpt-6.2-sol\",\"status\":\"completed\",\"usage\":{\"input_tokens\":50,\"output_tokens\":5,\"total_tokens\":55}}}\n\n".into(),
        ],
        None,
    )
    .await;
    let oai2b = OpenAiResponsesProvider::with_base_url("openai", ApiProtocol::OpenAiResponses, u2b, test_http_client(), "k");
    let out2b = collect_turn_stream(oai2b.stream_turn(req_oai, CancellationToken::new()).await.unwrap(), "gpt-6.2-sol", |_| {}).await;
    assert!(matches!(out2b.error, Some(ProviderError::Refusal { .. })));
    assert!(
        !out2b.blocks.iter().any(|b| matches!(b, ContentBlock::ToolCall { .. })),
        "missing function_call arguments must NEVER fabricate empty JSON object"
    );

    // 3. Anthropic stop_reason=refusal with tool_use -> Refusal error!
    let (u3, _, _) = spawn_mock_sse_server(
        "/v1/messages",
        vec![
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m_ref\",\"model\":\"claude-opus-4-6\",\"usage\":{\"input_tokens\":100,\"output_tokens\":1}}}\n\n".into(),
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_1\",\"name\":\"write_item\"}}\n\n".into(),
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n".into(),
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"},\"usage\":{\"output_tokens\":15}}\n\n".into(),
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".into(),
        ],
        None,
    )
    .await;
    let ant3 = AnthropicMessagesProvider::with_base_url("anthropic", u3, test_http_client(), "k");
    let req_ant = TurnRequest {
        model: ModelSpec {
            provider: "anthropic".into(),
            api_protocol: ApiProtocol::AnthropicMessages,
            model: "claude-opus-4-6".into(),
            reasoning_effort: None,
            context_window: 200_000,
            max_output_tokens: 1024,
        },
        prompt_cache_key: "k".into(),
        system_blocks: vec![],
        tools: vec![],
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text("hi")],
            origin: None,
        }],
        allow_parallel_tool_calls: true,
    };
    let out3 = collect_turn_stream(ant3.stream_turn(req_ant.clone(), CancellationToken::new()).await.unwrap(), "claude-opus-4-6", |_| {}).await;
    assert!(matches!(out3.error, Some(ProviderError::Refusal { .. })));

    // 4. Anthropic clean EOF before message_stop -> Stream error!
    let (u4, _, _) = spawn_mock_sse_server(
        "/v1/messages",
        vec![
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m_eof\",\"model\":\"claude-opus-4-6\",\"usage\":{\"input_tokens\":100,\"output_tokens\":1}}}\n\n".into(),
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n".into(),
        ],
        None,
    )
    .await;
    let ant4 = AnthropicMessagesProvider::with_base_url("anthropic", u4, test_http_client(), "k");
    let out4 = collect_turn_stream(ant4.stream_turn(req_ant, CancellationToken::new()).await.unwrap(), "claude-opus-4-6", |_| {}).await;
    assert!(matches!(out4.error, Some(ProviderError::Stream { .. })));

    // 5. Gemini finishReason=SAFETY -> Refusal error; EOF without finishReason -> Stream error!
    let (u5, _, _) = spawn_mock_sse_server(
        "/v1beta/models/gemini-2.5-pro:streamGenerateContent",
        vec![
            "data: {\"responseId\":\"g_saf\",\"modelVersion\":\"gemini-2.5-pro\",\"candidates\":[{\"finishReason\":\"SAFETY\",\"content\":{\"parts\":[{\"text\":\"blocked\"}]}}]}\n\n".into(),
        ],
        None,
    )
    .await;
    let gem5 = GoogleGeminiProvider::with_base_url("gemini", u5, test_http_client(), "k");
    let req_gem = TurnRequest {
        model: ModelSpec {
            provider: "gemini".into(),
            api_protocol: ApiProtocol::GoogleGemini,
            model: "gemini-2.5-pro".into(),
            reasoning_effort: None,
            context_window: 1_000_000,
            max_output_tokens: 1024,
        },
        prompt_cache_key: "k".into(),
        system_blocks: vec![],
        tools: vec![],
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text("hi")],
            origin: None,
        }],
        allow_parallel_tool_calls: true,
    };
    let out5 = collect_turn_stream(gem5.stream_turn(req_gem.clone(), CancellationToken::new()).await.unwrap(), "gemini-2.5-pro", |_| {}).await;
    assert!(matches!(out5.error, Some(ProviderError::Refusal { .. })));

    let (u6, _, _) = spawn_mock_sse_server(
        "/v1beta/models/gemini-2.5-pro:streamGenerateContent",
        vec![
            "data: {\"responseId\":\"g_eof\",\"modelVersion\":\"gemini-2.5-pro\",\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"cut off\"}]}}]}\n\n".into(),
        ],
        None,
    )
    .await;
    let gem6 = GoogleGeminiProvider::with_base_url("gemini", u6, test_http_client(), "k");
    let out6 = collect_turn_stream(gem6.stream_turn(req_gem, CancellationToken::new()).await.unwrap(), "gemini-2.5-pro", |_| {}).await;
    assert!(matches!(out6.error, Some(ProviderError::Stream { .. })));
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
                blocks: vec![ContentBlock::text("q1")],
                origin: None,
            },
            CanonicalMessage {
                role: CanonicalRole::Assistant,
                origin: Some(oai_origin.clone()),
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
                    ContentBlock::text("a1"),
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
            blocks: vec![ContentBlock::text("hi")],
            origin: None,
        }],
        allow_parallel_tool_calls: true,
    };
    let stream = provider.stream_turn(req.clone(), CancellationToken::new()).await.unwrap();
    let out = collect_turn_stream(stream, "gpt-6.2-sol", |_| {}).await;
    assert!(out.error.is_some());
    assert_eq!(out.usage.usage_status, UsageStatus::Partial);
    assert_eq!(out.usage.uncached_input_tokens, Some(400));
    assert_eq!(out.usage.cache_read_tokens, Some(100));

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
            blocks: vec![ContentBlock::text("hi")],
            origin: None,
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

#[tokio::test]
async fn gemini_keeps_unsigned_and_signed_text_parts_distinct_and_generates_unique_fallback_ids() {
    let sse = vec![
        "data: {\"responseId\":\"g_part1\",\"modelVersion\":\"gemini-2.5-pro\",\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"First unsigned part. \"}]}}]}\n\n".to_string(),
        "data: {\"responseId\":\"g_part1\",\"modelVersion\":\"gemini-2.5-pro\",\"candidates\":[{\"finishReason\":\"STOP\",\"content\":{\"parts\":[{\"text\":\"Second signed part.\",\"thoughtSignature\":\"SIG_PART_2\"},{\"functionCall\":{\"name\":\"read_x\",\"args\":{\"a\":1}}}]}}],\"usageMetadata\":{\"promptTokenCount\":50,\"candidatesTokenCount\":10,\"totalTokenCount\":60}}\n\n".to_string(),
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
            max_output_tokens: 1024,
        },
        prompt_cache_key: "k".into(),
        system_blocks: vec![],
        tools: vec![],
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text("hi")],
            origin: None,
        }],
        allow_parallel_tool_calls: true,
    };

    let out1 = collect_turn_stream(
        provider.stream_turn(req.clone(), CancellationToken::new()).await.unwrap(),
        "gemini-2.5-pro",
        |_| {},
    )
    .await;
    let out2 = collect_turn_stream(
        provider.stream_turn(req, CancellationToken::new()).await.unwrap(),
        "gemini-2.5-pro",
        |_| {},
    )
    .await;

    // Unsigned text and signed text must remain two distinct parts (never merged)!
    assert_eq!(out1.blocks.len(), 3);
    assert!(matches!(
        &out1.blocks[0],
        ContentBlock::Text { text, thought_signature: None } if text == "First unsigned part. "
    ));
    assert!(matches!(
        &out1.blocks[1],
        ContentBlock::Text { text, thought_signature: Some(sig) } if text == "Second signed part." && sig == "SIG_PART_2"
    ));

    // Synthesized fallback call_ids without native `id` MUST be unique across turns!
    let id1 = match &out1.blocks[2] {
        ContentBlock::ToolCall { call_id, .. } => call_id.clone(),
        other => panic!("expected ToolCall, got {other:?}"),
    };
    let id2 = match &out2.blocks[2] {
        ContentBlock::ToolCall { call_id, .. } => call_id.clone(),
        other => panic!("expected ToolCall, got {other:?}"),
    };
    assert_ne!(id1, id2, "fallback Gemini call_ids must never repeat across turns");
}

#[tokio::test]
async fn gemini_empty_text_signature_carrier_replays_on_gemini_and_drops_on_anthropic() {
    let sse = vec![
        "data: {\"responseId\":\"g_empty_sig\",\"modelVersion\":\"gemini-2.5-pro\",\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Visible answer.\"}]}}]}\n\n".to_string(),
        "data: {\"responseId\":\"g_empty_sig\",\"modelVersion\":\"gemini-2.5-pro\",\"candidates\":[{\"finishReason\":\"STOP\",\"content\":{\"parts\":[{\"text\":\"\",\"thoughtSignature\":\"SIG_TRAILING_EMPTY\"}]}}],\"usageMetadata\":{\"promptTokenCount\":30,\"candidatesTokenCount\":5,\"totalTokenCount\":35}}\n\n".to_string(),
    ];
    let (base_url, _, _) =
        spawn_mock_sse_server("/v1beta/models/gemini-2.5-pro:streamGenerateContent", sse, None)
            .await;
    let gem = GoogleGeminiProvider::with_base_url("gemini", base_url, test_http_client(), "k");
    let gem_model = ModelSpec {
        provider: "gemini".into(),
        api_protocol: ApiProtocol::GoogleGemini,
        model: "gemini-2.5-pro".into(),
        reasoning_effort: None,
        context_window: 1_000_000,
        max_output_tokens: 1024,
    };
    let req = TurnRequest {
        model: gem_model.clone(),
        prompt_cache_key: "k".into(),
        system_blocks: vec!["Sys".into()],
        tools: vec![],
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text("hi")],
            origin: None,
        }],
        allow_parallel_tool_calls: true,
    };
    let out = collect_turn_stream(
        gem.stream_turn(req, CancellationToken::new()).await.unwrap(),
        "gemini-2.5-pro",
        |_| {},
    )
    .await;
    assert!(out.error.is_none());
    assert_eq!(out.blocks.len(), 2);

    let history = vec![
        CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text("hi")],
            origin: None,
        },
        CanonicalMessage {
            role: CanonicalRole::Assistant,
            blocks: out.blocks.clone(),
            origin: Some(gem_model.origin()),
        },
        CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text("next")],
            origin: None,
        },
    ];

    // Same-origin Gemini replay MUST preserve the empty-text signature carrier!
    let gem_body = gem
        .build_request_body(&TurnRequest {
            model: gem_model,
            prompt_cache_key: "k".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages: history.clone(),
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let gem_parts = gem_body["contents"][1]["parts"].as_array().unwrap();
    assert_eq!(gem_parts.len(), 2);
    assert_eq!(gem_parts[1]["thoughtSignature"], "SIG_TRAILING_EMPTY");

    // Cross-origin Anthropic replay MUST drop the empty text block so no `{"type":"text","text":""}` is emitted!
    let ant = AnthropicMessagesProvider::new(test_http_client(), "k");
    let ant_body = ant
        .build_request_body(&TurnRequest {
            model: ModelSpec {
                provider: "anthropic".into(),
                api_protocol: ApiProtocol::AnthropicMessages,
                model: "claude-opus-4-6".into(),
                reasoning_effort: None,
                context_window: 200_000,
                max_output_tokens: 1024,
            },
            prompt_cache_key: "k".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages: history,
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let ant_asst_blocks = ant_body["messages"][1]["content"].as_array().unwrap();
    assert_eq!(ant_asst_blocks.len(), 1);
    assert_eq!(ant_asst_blocks[0]["type"], "text");
    assert_eq!(ant_asst_blocks[0]["text"], "Visible answer.");
}

#[tokio::test]
async fn anthropic_and_gemini_reject_malformed_or_non_object_tool_arguments() {
    // Anthropic: missing input with no deltas -> rejected; non-object JSON delta -> rejected;
    // malformed delta (non-string partial_json) or whitespace-only delta on `input: {}` -> rejected;
    // live zero-parameter tool (`input: {}` + single `partial_json: ""` OR zero deltas) -> accepted!
    let ant_sse = vec![
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m_arg\",\"model\":\"claude-opus-4-6\",\"usage\":{\"input_tokens\":50,\"output_tokens\":1}}}\n\n".to_string(),
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_missing\",\"name\":\"write_item\"}}\n\n".to_string(),
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n".to_string(),
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_array\",\"name\":\"write_item\",\"input\":{}}}\n\n".to_string(),
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"[1,2,3]\"}}\n\n".to_string(),
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n".to_string(),
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_malformed_delta\",\"name\":\"write_item\",\"input\":{}}}\n\n".to_string(),
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":123}}\n\n".to_string(),
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":2}\n\n".to_string(),
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":3,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_ws_delta\",\"name\":\"write_item\",\"input\":{}}}\n\n".to_string(),
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":3,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"   \"}}\n\n".to_string(),
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":3}\n\n".to_string(),
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":4,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_zero_arg_live\",\"name\":\"m365_get_context\",\"input\":{}}}\n\n".to_string(),
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":4,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\"}}\n\n".to_string(),
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":4}\n\n".to_string(),
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":5,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_valid_empty\",\"name\":\"read_status\",\"input\":{}}}\n\n".to_string(),
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":5}\n\n".to_string(),
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":20}}\n\n".to_string(),
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_string(),
    ];
    let (u_ant, _, _) = spawn_mock_sse_server("/v1/messages", ant_sse, None).await;
    let ant = AnthropicMessagesProvider::with_base_url("anthropic", u_ant, test_http_client(), "k");
    let ant_out = collect_turn_stream(
        ant.stream_turn(
            TurnRequest {
                model: ModelSpec {
                    provider: "anthropic".into(),
                    api_protocol: ApiProtocol::AnthropicMessages,
                    model: "claude-opus-4-6".into(),
                    reasoning_effort: None,
                    context_window: 200_000,
                    max_output_tokens: 1024,
                },
                prompt_cache_key: "k".into(),
                system_blocks: vec![],
                tools: vec![],
                messages: vec![CanonicalMessage {
                    role: CanonicalRole::User,
                    blocks: vec![ContentBlock::text("go")],
                    origin: None,
                }],
                allow_parallel_tool_calls: true,
            },
            CancellationToken::new(),
        )
        .await
        .unwrap(),
        "claude-opus-4-6",
        |_| {},
    )
    .await;
    assert!(ant_out.error.is_none());
    let calls: Vec<_> = ant_out
        .blocks
        .iter()
        .filter_map(|b| match b {
            ContentBlock::ToolCall { call_id, .. } => Some(call_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(calls, vec!["tu_zero_arg_live", "tu_valid_empty"]);

    // Anthropic malformed JSON inside an SSE frame mid-tool-use MUST fail stream (never skip to `{}`)!
    let ant_bad_sse = vec![
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m_bad\",\"model\":\"claude-opus-4-6\",\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n".to_string(),
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_corrupt\",\"name\":\"write_item\",\"input\":{}}}\n\n".to_string(),
        "event: content_block_delta\ndata: {CORRUPT_JSON_FRAME\n\n".to_string(),
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n".to_string(),
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":5}}\n\n".to_string(),
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_string(),
    ];
    let (u_ant_bad, _, _) = spawn_mock_sse_server("/v1/messages", ant_bad_sse, None).await;
    let ant_bad = AnthropicMessagesProvider::with_base_url("anthropic", u_ant_bad, test_http_client(), "k");
    let ant_bad_out = collect_turn_stream(
        ant_bad
            .stream_turn(
                TurnRequest {
                    model: ModelSpec {
                        provider: "anthropic".into(),
                        api_protocol: ApiProtocol::AnthropicMessages,
                        model: "claude-opus-4-6".into(),
                        reasoning_effort: None,
                        context_window: 200_000,
                        max_output_tokens: 1024,
                    },
                    prompt_cache_key: "k".into(),
                    system_blocks: vec![],
                    tools: vec![],
                    messages: vec![CanonicalMessage {
                        role: CanonicalRole::User,
                        blocks: vec![ContentBlock::text("go")],
                        origin: None,
                    }],
                    allow_parallel_tool_calls: true,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap(),
        "claude-opus-4-6",
        |_| {},
    )
    .await;
    assert!(
        matches!(ant_bad_out.error, Some(ProviderError::Stream { .. })),
        "corrupted Anthropic SSE JSON frame must fail closed with ProviderError::Stream"
    );

    // Gemini: ProtoJSON absent `args` (zero-arg tool) -> accepted as `{}`;
    // explicit non-object `args` (array / null) -> rejected; object `args` -> accepted!
    let gem_sse = vec![
        "data: {\"responseId\":\"g_args\",\"modelVersion\":\"gemini-2.5-pro\",\"candidates\":[{\"finishReason\":\"STOP\",\"content\":{\"parts\":[{\"functionCall\":{\"id\":\"fc_zero_arg\",\"name\":\"m365_get_context\"}},{\"functionCall\":{\"id\":\"fc_null\",\"name\":\"write_item\",\"args\":null}},{\"functionCall\":{\"id\":\"fc_bad\",\"name\":\"write_item\",\"args\":[\"not_obj\"]}},{\"functionCall\":{\"id\":\"fc_ok\",\"name\":\"read_status\",\"args\":{\"k\":1}}}]}}],\"usageMetadata\":{\"promptTokenCount\":20,\"candidatesTokenCount\":5,\"totalTokenCount\":25}}\n\n".to_string(),
    ];
    let (u_gem, _, _) =
        spawn_mock_sse_server("/v1beta/models/gemini-2.5-pro:streamGenerateContent", gem_sse, None)
            .await;
    let gem = GoogleGeminiProvider::with_base_url("gemini", u_gem, test_http_client(), "k");
    let gem_out = collect_turn_stream(
        gem.stream_turn(
            TurnRequest {
                model: ModelSpec {
                    provider: "gemini".into(),
                    api_protocol: ApiProtocol::GoogleGemini,
                    model: "gemini-2.5-pro".into(),
                    reasoning_effort: None,
                    context_window: 1_000_000,
                    max_output_tokens: 1024,
                },
                prompt_cache_key: "k".into(),
                system_blocks: vec![],
                tools: vec![],
                messages: vec![CanonicalMessage {
                    role: CanonicalRole::User,
                    blocks: vec![ContentBlock::text("go")],
                    origin: None,
                }],
                allow_parallel_tool_calls: true,
            },
            CancellationToken::new(),
        )
        .await
        .unwrap(),
        "gemini-2.5-pro",
        |_| {},
    )
    .await;
    let gem_calls: Vec<_> = gem_out
        .blocks
        .iter()
        .filter_map(|b| match b {
            ContentBlock::ToolCall { call_id, .. } => Some(call_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(gem_calls, vec!["fc_zero_arg", "fc_ok"]);
}

#[tokio::test]
async fn non_2xx_error_body_reader_caps_oversized_response_to_64kib() {
    let app = Router::new().route(
        "/responses",
        post(|| async {
            let huge = "X".repeat(256 * 1024);
            Response::builder()
                .status(500)
                .header(CONTENT_TYPE, "text/plain")
                .body(Body::from(huge))
                .unwrap()
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let oai = OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        format!("http://{addr}"),
        test_http_client(),
        "k",
    );
    let err = oai
        .stream_turn(
            TurnRequest {
                model: ModelSpec {
                    provider: "openai".into(),
                    api_protocol: ApiProtocol::OpenAiResponses,
                    model: "gpt-6.2-sol".into(),
                    reasoning_effort: None,
                    context_window: 200_000,
                    max_output_tokens: 1024,
                },
                prompt_cache_key: "k".into(),
                system_blocks: vec![],
                tools: vec![],
                messages: vec![CanonicalMessage {
                    role: CanonicalRole::User,
                    blocks: vec![ContentBlock::text("go")],
                    origin: None,
                }],
                allow_parallel_tool_calls: true,
            },
            CancellationToken::new(),
        )
        .await
        .err()
        .expect("500 response must fail");

    match err {
        ProviderError::ApiStatus { status, body, .. } => {
            assert_eq!(status, 500);
            assert!(
                body.len() <= 65_536,
                "error body must be bounded to 64 KiB, got {} bytes",
                body.len()
            );
        }
        other => panic!("expected ApiStatus, got {other:?}"),
    }
}
