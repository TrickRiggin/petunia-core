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
    ApiProtocol, CanonicalMessage, CanonicalRole, ContentBlock, ImageContent, ModelOrigin,
    ModelSpec, ToolDefinition, UsageStatus,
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

    // Z5: Prefixed `models/gemini-3-flash` MUST strip the optional `models/` prefix when building
    // the HTTP endpoint URL (`/v1beta/models/gemini-3-flash:streamGenerateContent`), never
    // producing `/v1beta/models/models/gemini-3-flash:streamGenerateContent`.
    let flash_sse = vec![
        "data: {\"responseId\":\"gem_3f\",\"modelVersion\":\"gemini-3-flash\",\"candidates\":[{\"finishReason\":\"STOP\",\"content\":{\"parts\":[{\"text\":\"Prefixed ok\"}]}}],\"usageMetadata\":{\"promptTokenCount\":12,\"candidatesTokenCount\":4,\"totalTokenCount\":16}}\n\n".to_string(),
    ];
    let (flash_url, _, _) = spawn_mock_sse_server(
        "/v1beta/models/gemini-3-flash:streamGenerateContent",
        flash_sse,
        None,
    )
    .await;
    let flash_provider = GoogleGeminiProvider::with_base_url(
        "gemini",
        flash_url,
        test_http_client(),
        "gem-key",
    );
    let flash_req = TurnRequest {
        model: ModelSpec {
            provider: "gemini".into(),
            api_protocol: ApiProtocol::GoogleGemini,
            model: "models/gemini-3-flash".into(),
            reasoning_effort: Some("low".into()),
            context_window: 1_000_000,
            max_output_tokens: 4096,
        },
        prompt_cache_key: "petunia:conv:gem-prefixed".into(),
        system_blocks: vec!["Sys".into()],
        tools: vec![],
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text("hi")],
            origin: None,
        }],
        allow_parallel_tool_calls: true,
    };
    let flash_stream = flash_provider
        .stream_turn(flash_req, CancellationToken::new())
        .await
        .unwrap();
    let flash_out = collect_turn_stream(flash_stream, "models/gemini-3-flash", |_| {}).await;
    assert!(flash_out.error.is_none());
    assert_eq!(flash_out.text, "Prefixed ok");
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
                images: Vec::new(),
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

#[tokio::test]
async fn anthropic_reasoning_effort_wires_adaptive_thinking_and_output_config_on_wire() {
    let sse = vec![
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_eff\",\"model\":\"claude-opus-4-6\",\"usage\":{\"input_tokens\":50,\"output_tokens\":1}}}\n\n".to_string(),
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"ok\"}}\n\n".to_string(),
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":5}}\n\n".to_string(),
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_string(),
    ];
    let (base_url, captured, _) = spawn_mock_sse_server("/v1/messages", sse, None).await;
    let provider = AnthropicMessagesProvider::with_base_url(
        "anthropic",
        base_url,
        test_http_client(),
        "ant-key",
    );

    let make_req = |model: &str, effort: Option<&str>| TurnRequest {
        model: ModelSpec {
            provider: "anthropic".into(),
            api_protocol: ApiProtocol::AnthropicMessages,
            model: model.into(),
            reasoning_effort: effort.map(ToString::to_string),
            context_window: 200_000,
            max_output_tokens: 4096,
        },
        prompt_cache_key: "petunia:conv:eff".into(),
        system_blocks: vec!["System".into()],
        tools: vec![],
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text("hi")],
            origin: None,
        }],
        allow_parallel_tool_calls: true,
    };

    // Opus 4.6 + high effort -> adaptive thinking + output_config.effort="high" sent on the wire!
    let stream = provider
        .stream_turn(make_req("claude-opus-4-6", Some("high")), CancellationToken::new())
        .await
        .unwrap();
    let out = collect_turn_stream(stream, "claude-opus-4-6", |_| {}).await;
    assert!(out.error.is_none());
    let wire_body = captured.lock().unwrap()[0].clone();
    assert_eq!(wire_body["thinking"], json!({"type": "adaptive"}));
    assert_eq!(wire_body["output_config"], json!({"effort": "high"}));

    // Opus 4.6 supports max, minimal->low, and disabled; rejects xhigh!
    let max_body = provider
        .build_request_body(&make_req("claude-opus-4-6", Some("max")))
        .unwrap();
    assert_eq!(max_body["thinking"], json!({"type": "adaptive"}));
    assert_eq!(max_body["output_config"], json!({"effort": "max"}));

    let minimal_body = provider
        .build_request_body(&make_req("claude-opus-4-6", Some("minimal")))
        .unwrap();
    assert_eq!(minimal_body["thinking"], json!({"type": "adaptive"}));
    assert_eq!(minimal_body["output_config"], json!({"effort": "low"}));

    let disabled_body = provider
        .build_request_body(&make_req("claude-opus-4-6", Some("none")))
        .unwrap();
    assert_eq!(disabled_body["thinking"], json!({"type": "disabled"}));
    assert!(disabled_body.get("output_config").is_none());

    assert!(matches!(
        provider.build_request_body(&make_req("claude-opus-4-6", Some("xhigh"))),
        Err(ProviderError::InvalidPayload(_))
    ));

    // Opus 4.7 and Claude 5.x support xhigh; Opus/Sonnet 5.5/5.6 reject disabled/none,
    // while Haiku 5.5, Opus 5, and Sonnet 5 allow disabled/none!
    for model in [
        "claude-opus-4-7",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-haiku-5-5",
        "claude-opus-5-5",
        "claude-opus-5-6",
        "claude-sonnet-5-6",
    ] {
        let xhigh_body = provider
            .build_request_body(&make_req(model, Some("xhigh")))
            .unwrap();
        assert_eq!(xhigh_body["thinking"], json!({"type": "adaptive"}));
        assert_eq!(xhigh_body["output_config"], json!({"effort": "xhigh"}));
    }
    for model in [
        "claude-opus-5-5",
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-fable-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5",
        "claude-mythos-5-1",
        "claude-mythos-5-2",
        "claude-mythos-preview",
    ] {
        assert!(
            matches!(
                provider.build_request_body(&make_req(model, Some("none"))),
                Err(ProviderError::InvalidPayload(_))
            ),
            "{model} must reject thinking.type=disabled"
        );
        assert!(
            matches!(
                provider.build_request_body(&make_req(model, Some("between_tools"))),
                Err(ProviderError::InvalidPayload(_))
            ),
            "{model} must reject thinking.type=between_tools"
        );
    }
    // E3: `claude-mythos-preview` also rejects `xhigh` while accepting `high`/`max`.
    assert!(matches!(
        provider.build_request_body(&make_req("claude-mythos-preview", Some("xhigh"))),
        Err(ProviderError::InvalidPayload(_))
    ));
    let mythos_high = provider
        .build_request_body(&make_req("claude-mythos-preview", Some("high")))
        .unwrap();
    assert_eq!(mythos_high["thinking"], json!({"type": "adaptive"}));
    assert_eq!(mythos_high["output_config"], json!({"effort": "high"}));
    // R5-6 + A4: Anthropic supports `thinking.type = "between_tools"` strictly on Claude Sonnet 5.5!
    for eff in ["off", "none", "disabled", "between_tools"] {
        let bt = provider
            .build_request_body(&make_req("claude-sonnet-5-5", Some(eff)))
            .unwrap();
        assert_eq!(
            bt["thinking"],
            json!({"type": "between_tools"}),
            "claude-sonnet-5-5 reasoning_effort={eff} must map to between_tools"
        );
        assert!(bt.get("output_config").is_none());
    }
    for model in ["claude-haiku-5-5", "claude-opus-5", "claude-sonnet-5"] {
        let dis = provider
            .build_request_body(&make_req(model, Some("none")))
            .unwrap();
        assert_eq!(dis["thinking"], json!({"type": "disabled"}));
        assert!(dis.get("output_config").is_none());
    }

    // Claude Opus 4.5 supports output_config.effort (low/medium/high) independently of adaptive
    // thinking (omitting `thinking`), rejects xhigh/max, and allows disabled; other <=4.5 models
    // (e.g. Sonnet 4.5) reject effort while allowing disabled.
    let opus45_high = provider
        .build_request_body(&make_req("claude-opus-4-5-20251101", Some("high")))
        .unwrap();
    assert!(opus45_high.get("thinking").is_none());
    assert_eq!(opus45_high["output_config"], json!({"effort": "high"}));
    for bad in ["xhigh", "max"] {
        assert!(matches!(
            provider.build_request_body(&make_req("claude-opus-4-5-20251101", Some(bad))),
            Err(ProviderError::InvalidPayload(_))
        ));
    }
    let opus45_dis = provider
        .build_request_body(&make_req("claude-opus-4-5-20251101", Some("none")))
        .unwrap();
    assert_eq!(opus45_dis["thinking"], json!({"type": "disabled"}));
    assert!(matches!(
        provider.build_request_body(&make_req("claude-sonnet-4-5-20250929", Some("high"))),
        Err(ProviderError::InvalidPayload(_))
    ));

    let omitted_body = provider
        .build_request_body(&make_req("claude-opus-4-6", None))
        .unwrap();
    assert!(omitted_body.get("thinking").is_none());
    assert!(omitted_body.get("output_config").is_none());

    // AE7 + AH6: `anthropic_model_enables_thinking` accounts for BOTH explicit thinking settings
    // AND provider-default adaptive thinking when `reasoning_effort` is omitted across ALL Claude
    // 5.x models (including hybrid Haiku 5.5, Opus 5, Sonnet 5 that default to adaptive thinking
    // when omitted while still permitting explicit `none`/`disabled`!), while remaining false for
    // opt-in Claude <= 4.x models with omitted effort or effort-only Opus 4.5!
    for model in [
        "claude-haiku-5-5",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-opus-5-5",
        "claude-opus-5-6",
        "claude-sonnet-5-5",
        "claude-sonnet-5-6",
        "claude-fable-5",
        "claude-mythos-5",
        "claude-mythos-preview",
    ] {
        assert!(
            petunia_providers::anthropic_model_enables_thinking(model, None),
            "AE7+AH6: {model} defaults to adaptive thinking when reasoning_effort is omitted"
        );
    }
    for model in ["claude-haiku-5-5", "claude-opus-5", "claude-sonnet-5"] {
        assert!(
            !petunia_providers::anthropic_model_enables_thinking(model, Some("none")),
            "AH6: hybrid {model} disables thinking when reasoning_effort='none'"
        );
    }
    for model in [
        "claude-opus-4-5-20251101",
        "claude-opus-4-6",
        "claude-opus-4-7",
    ] {
        assert!(
            !petunia_providers::anthropic_model_enables_thinking(model, None),
            "AE7+AH6: opt-in {model} does NOT enable thinking by default when reasoning_effort is omitted"
        );
    }
    assert!(!petunia_providers::anthropic_model_enables_thinking(
        "claude-opus-4-5-20251101",
        Some("high")
    ));
    assert!(petunia_providers::anthropic_model_enables_thinking(
        "claude-opus-4-6",
        Some("high")
    ));
    assert!(!petunia_providers::anthropic_model_enables_thinking(
        "claude-opus-4-6",
        Some("none")
    ));
    assert!(petunia_providers::anthropic_model_enables_thinking(
        "claude-sonnet-5-5",
        Some("none")
    ));
}

#[test]
fn gemini_reasoning_effort_maps_thinking_level_for_v3_plus_and_budget_for_v2_5() {
    let provider = GoogleGeminiProvider::new(test_http_client(), "gem-key");
    let make_req = |model: &str, effort: Option<&str>| TurnRequest {
        model: ModelSpec {
            provider: "gemini".into(),
            api_protocol: ApiProtocol::GoogleGemini,
            model: model.into(),
            reasoning_effort: effort.map(ToString::to_string),
            context_window: 1_000_000,
            max_output_tokens: 4096,
        },
        prompt_cache_key: "petunia:conv:gem_eff".into(),
        system_blocks: vec![],
        tools: vec![],
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text("hi")],
            origin: None,
        }],
        allow_parallel_tool_calls: true,
    };

    // Gemini 3 Pro Preview: supports ONLY LOW and HIGH (rejects MINIMAL/none, MEDIUM, XHIGH).
    let v3_high = provider
        .build_request_body(&make_req("gemini-3-pro-preview", Some("high")))
        .unwrap();
    assert_eq!(
        v3_high["generationConfig"]["thinkingConfig"],
        json!({"thinkingLevel": "HIGH"})
    );
    let v3_low = provider
        .build_request_body(&make_req("gemini-3-pro-preview", Some("low")))
        .unwrap();
    assert_eq!(
        v3_low["generationConfig"]["thinkingConfig"],
        json!({"thinkingLevel": "LOW"})
    );
    for bad in ["none", "minimal", "medium", "xhigh"] {
        assert!(
            matches!(
                provider.build_request_body(&make_req("gemini-3-pro-preview", Some(bad))),
                Err(ProviderError::InvalidPayload(_))
            ),
            "gemini-3-pro-preview must reject effort={bad}"
        );
    }

    // Gemini 3.1 Pro Preview: supports LOW, MEDIUM, HIGH (rejects MINIMAL/none and XHIGH).
    let v31_med = provider
        .build_request_body(&make_req("gemini-3.1-pro-preview", Some("medium")))
        .unwrap();
    assert_eq!(
        v31_med["generationConfig"]["thinkingConfig"],
        json!({"thinkingLevel": "MEDIUM"})
    );
    assert!(matches!(
        provider.build_request_body(&make_req("gemini-3.1-pro-preview", Some("xhigh"))),
        Err(ProviderError::InvalidPayload(_))
    ));

    // Gemini 4 Carbon & Argon: support LOW, MEDIUM, HIGH (reject MINIMAL/none AND XHIGH)!
    for model in ["gemini-4-carbon", "gemini-4-argon"] {
        let med = provider
            .build_request_body(&make_req(model, Some("medium")))
            .unwrap();
        assert_eq!(
            med["generationConfig"]["thinkingConfig"],
            json!({"thinkingLevel": "MEDIUM"})
        );
        for bad in ["none", "minimal", "xhigh"] {
            assert!(
                matches!(
                    provider.build_request_body(&make_req(model, Some(bad))),
                    Err(ProviderError::InvalidPayload(_))
                ),
                "{model} must reject effort={bad}"
            );
        }
    }

    // Gemini 4 Neon & Hydrogen: support LOW/MEDIUM/HIGH/XHIGH; reject MINIMAL/none!
    for model in ["gemini-4-neon", "gemini-4-hydrogen"] {
        let v4_xhigh = provider
            .build_request_body(&make_req(model, Some("xhigh")))
            .unwrap();
        assert_eq!(
            v4_xhigh["generationConfig"]["thinkingConfig"],
            json!({"thinkingLevel": "XHIGH"})
        );
        assert!(matches!(
            provider.build_request_body(&make_req(model, Some("none"))),
            Err(ProviderError::InvalidPayload(_))
        ));
    }
    assert!(matches!(
        provider.build_request_body(&make_req("gemini-4-neon", Some("minimal"))),
        Err(ProviderError::InvalidPayload(_))
    ));
    assert!(matches!(
        provider.build_request_body(&make_req("gemini-4-neon", Some("2048"))),
        Err(ProviderError::InvalidPayload(_))
    ));

    // Models supporting MINIMAL (gemini-3-flash, gemini-helium) map none/minimal -> MINIMAL;
    // gemini-helium also supports XHIGH.
    for m in ["gemini-3-flash", "gemini-helium"] {
        let min_body = provider
            .build_request_body(&make_req(m, Some("none")))
            .unwrap();
        assert_eq!(
            min_body["generationConfig"]["thinkingConfig"],
            json!({"thinkingLevel": "MINIMAL"})
        );
    }
    let hel_xhigh = provider
        .build_request_body(&make_req("gemini-helium", Some("xhigh")))
        .unwrap();
    assert_eq!(
        hel_xhigh["generationConfig"]["thinkingConfig"],
        json!({"thinkingLevel": "XHIGH"})
    );

    // AI6: Model-specific thinkingLevel families per Google AI Studio docs:
    // - `gemini-3.1-flash-lite-image`: MINIMAL and HIGH only (rejects LOW, MEDIUM, XHIGH).
    for (eff, expected) in [("none", "MINIMAL"), ("minimal", "MINIMAL"), ("high", "HIGH")] {
        let b = provider
            .build_request_body(&make_req("gemini-3.1-flash-lite-image", Some(eff)))
            .unwrap();
        assert_eq!(
            b["generationConfig"]["thinkingConfig"],
            json!({"thinkingLevel": expected}),
            "gemini-3.1-flash-lite-image effort={eff}"
        );
    }
    for bad in ["low", "medium", "xhigh"] {
        assert!(
            matches!(
                provider.build_request_body(&make_req("gemini-3.1-flash-lite-image", Some(bad))),
                Err(ProviderError::InvalidPayload(_))
            ),
            "gemini-3.1-flash-lite-image must reject effort={bad}"
        );
    }
    // - `gemini-nano-banana-3` / `gemini-nano-banana-2.1`: MINIMAL, MEDIUM, HIGH (rejects LOW, XHIGH).
    for m in ["gemini-nano-banana-3", "gemini-nano-banana-2.1"] {
        for (eff, expected) in [("minimal", "MINIMAL"), ("medium", "MEDIUM"), ("high", "HIGH")] {
            let b = provider.build_request_body(&make_req(m, Some(eff))).unwrap();
            assert_eq!(
                b["generationConfig"]["thinkingConfig"],
                json!({"thinkingLevel": expected}),
                "{m} effort={eff}"
            );
        }
        for bad in ["low", "xhigh"] {
            assert!(
                matches!(
                    provider.build_request_body(&make_req(m, Some(bad))),
                    Err(ProviderError::InvalidPayload(_))
                ),
                "{m} must reject effort={bad}"
            );
        }
    }
    // - `gemini-robotics-er-2-preview`: MINIMAL, LOW, MEDIUM, HIGH (rejects XHIGH).
    for (eff, expected) in [
        ("none", "MINIMAL"),
        ("minimal", "MINIMAL"),
        ("low", "LOW"),
        ("medium", "MEDIUM"),
        ("high", "HIGH"),
    ] {
        let b = provider
            .build_request_body(&make_req("gemini-robotics-er-2-preview", Some(eff)))
            .unwrap();
        assert_eq!(
            b["generationConfig"]["thinkingConfig"],
            json!({"thinkingLevel": expected}),
            "gemini-robotics-er-2-preview effort={eff}"
        );
    }
    assert!(matches!(
        provider.build_request_body(&make_req("gemini-robotics-er-2-preview", Some("xhigh"))),
        Err(ProviderError::InvalidPayload(_))
    ));

    // Still-served `gemini-2.5-flash-lite` preserves documented `thinkingBudget` settings
    // (`none`/`0` disables thinking, `low|medium|high` map to valid budgets, `-1` enables dynamic),
    // while deprecated `gemini-2.5-flash` (rerouted to 3.5-flash-lite) and `gemini-2.5-pro`
    // reject explicit `reasoning_effort` clearly while still accepting `None`!
    for (eff, expected_budget) in [
        ("none", 0),
        ("0", 0),
        ("low", 1024),
        ("medium", 8192),
        ("high", 24576),
        ("dynamic", -1),
        ("-1", -1),
        ("2048", 2048),
    ] {
        let lite_body = provider
            .build_request_body(&make_req("gemini-2.5-flash-lite", Some(eff)))
            .unwrap();
        assert_eq!(
            lite_body["generationConfig"]["thinkingConfig"],
            json!({"thinkingBudget": expected_budget}),
            "gemini-2.5-flash-lite reasoning_effort={eff}"
        );
    }
    for bad_eff in ["-2", "100", "99999", "turbo"] {
        assert!(
            matches!(
                provider.build_request_body(&make_req("gemini-2.5-flash-lite", Some(bad_eff))),
                Err(ProviderError::InvalidPayload(_))
            ),
            "gemini-2.5-flash-lite must reject invalid reasoning_effort={bad_eff}"
        );
    }

    for deprecated in ["gemini-2.5-pro", "gemini-2.5-flash"] {
        for eff in ["none", "medium", "2048"] {
            assert!(
                matches!(
                    provider.build_request_body(&make_req(deprecated, Some(eff))),
                    Err(ProviderError::InvalidPayload(_))
                ),
                "deprecated {deprecated} must reject reasoning_effort={eff}"
            );
        }
        let dep_none = provider
            .build_request_body(&make_req(deprecated, None))
            .unwrap();
        assert!(dep_none["generationConfig"].get("thinkingConfig").is_none());
    }

    let none_set = provider
        .build_request_body(&make_req("gemini-3-pro", None))
        .unwrap();
    assert!(none_set["generationConfig"].get("thinkingConfig").is_none());
}

#[test]
fn multimodal_user_and_tool_result_images_serialize_natively_across_all_providers() {
    // 1x1 transparent PNG bytes.
    let png_bytes: &[u8] = &[
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F,
        0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x00,
        0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ];
    let img = ImageContent::from_raw_bytes(
        png_bytes,
        1024 * 1024,
        Some("high".into()),
        Some("inputs/pole_01.png".into()),
    )
    .unwrap();
    let expected_b64 = img.data_base64.clone();
    let expected_uri = img.data_uri();

    let ant_origin = ModelOrigin {
        provider: "anthropic".into(),
        api_protocol: ApiProtocol::AnthropicMessages,
        model: "claude-opus-4-6".into(),
    };
    let messages = vec![
        CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![
                ContentBlock::text("Inspect this pole photo."),
                ContentBlock::image(img.clone()),
            ],
            origin: None,
        },
        CanonicalMessage {
            role: CanonicalRole::Assistant,
            origin: Some(ant_origin.clone()),
            blocks: vec![
                ContentBlock::OpaqueReasoning {
                    origin: ant_origin,
                    raw: json!({"type": "thinking", "thinking": "internal", "signature": "sig"}),
                },
                ContentBlock::ToolCall {
                    call_id: "tc_view_1".into(),
                    provider_call_id: Some("toolu_view_1".into()),
                    name: "view_image".into(),
                    arguments: json!({"path": "inputs/pole_01.png", "detail": "high"}),
                    thought_signature: None,
                },
            ],
        },
        CanonicalMessage {
            role: CanonicalRole::Tool,
            origin: None,
            blocks: vec![ContentBlock::ToolResult {
                call_id: "tc_view_1".into(),
                provider_call_id: Some("toolu_view_1".into()),
                tool_name: "view_image".into(),
                is_error: false,
                content: json!({"relative_path": "inputs/pole_01.png", "media_type": "image/png"}),
                images: vec![img],
            }],
        },
    ];

    // 1. OpenAI Responses (also exercises cross-provider replay from Anthropic -> OpenAI!)
    let oai = OpenAiResponsesProvider::openai(test_http_client(), "k");
    let oai_body = oai
        .build_request_body(&TurnRequest {
            model: ModelSpec {
                provider: "openai".into(),
                api_protocol: ApiProtocol::OpenAiResponses,
                model: "gpt-6.2-sol".into(),
                reasoning_effort: Some("high".into()),
                context_window: 200_000,
                max_output_tokens: 4096,
            },
            prompt_cache_key: "k".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages: messages.clone(),
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    assert_eq!(oai_body["input"][1]["content"][1]["type"], "input_image");
    assert_eq!(oai_body["input"][1]["content"][1]["image_url"], expected_uri);
    assert_eq!(oai_body["input"][1]["content"][1]["detail"], "high");
    let fco = &oai_body["input"][3];
    assert_eq!(fco["type"], "function_call_output");
    assert_eq!(fco["call_id"], "tc_view_1");
    assert_eq!(fco["output"][0]["type"], "input_text");
    assert_eq!(fco["output"][1]["type"], "input_image");
    assert_eq!(fco["output"][1]["image_url"], expected_uri);
    assert_eq!(fco["output"][1]["detail"], "high");
    assert!(
        !serde_json::to_string(&oai_body).unwrap().contains("\"thinking\""),
        "foreign Anthropic thinking must be stripped while preserving images"
    );

    // 2. Anthropic Messages
    let ant = AnthropicMessagesProvider::new(test_http_client(), "k");
    let ant_body = ant
        .build_request_body(&TurnRequest {
            model: ModelSpec {
                provider: "anthropic".into(),
                api_protocol: ApiProtocol::AnthropicMessages,
                model: "claude-opus-4-6".into(),
                reasoning_effort: Some("medium".into()),
                context_window: 200_000,
                max_output_tokens: 4096,
            },
            prompt_cache_key: "k".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages: messages.clone(),
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    assert_eq!(ant_body["messages"][0]["content"][1]["type"], "image");
    assert_eq!(ant_body["messages"][0]["content"][1]["source"]["type"], "base64");
    assert_eq!(ant_body["messages"][0]["content"][1]["source"]["media_type"], "image/png");
    assert_eq!(ant_body["messages"][0]["content"][1]["source"]["data"], expected_b64);
    let tr = &ant_body["messages"][2]["content"][0];
    assert_eq!(tr["type"], "tool_result");
    assert_eq!(tr["tool_use_id"], "toolu_view_1");
    assert_eq!(tr["content"][0]["type"], "text");
    assert_eq!(tr["content"][1]["type"], "image");
    assert_eq!(tr["content"][1]["source"]["data"], expected_b64);
    assert!(serde_json::to_string(&ant_body).unwrap().matches("cache_control").count() <= 4);

    // 3. Google Gemini
    let gem = GoogleGeminiProvider::new(test_http_client(), "k");
    let gem_body = gem
        .build_request_body(&TurnRequest {
            model: ModelSpec {
                provider: "gemini".into(),
                api_protocol: ApiProtocol::GoogleGemini,
                model: "gemini-3-pro".into(),
                reasoning_effort: Some("high".into()),
                context_window: 1_000_000,
                max_output_tokens: 4096,
            },
            prompt_cache_key: "k".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages,
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    assert_eq!(gem_body["contents"][0]["parts"][1]["inlineData"]["mimeType"], "image/png");
    assert_eq!(gem_body["contents"][0]["parts"][1]["inlineData"]["data"], expected_b64);
    // Tool result image MUST be nested inside `functionResponse.parts`, NEVER as a sibling part!
    let tool_turn_parts = gem_body["contents"][2]["parts"].as_array().unwrap();
    assert_eq!(tool_turn_parts.len(), 1);
    let fr = &tool_turn_parts[0]["functionResponse"];
    assert_eq!(fr["name"], "view_image");
    assert_eq!(fr["parts"][0]["inlineData"]["mimeType"], "image/png");
    assert_eq!(fr["parts"][0]["inlineData"]["data"], expected_b64);
    assert_eq!(fr["parts"][0]["inlineData"]["displayName"], "inputs/pole_01.png");

    // 4. S3 cross-model replay: switching an existing conversation to Gemini 2.5 (or Gemini 3+
    //    with a stored GIF tool result) preserves the closed functionResponse and replaces ONLY
    //    the incompatible image with a fixed replay notice instead of failing the turn!
    // Valid decodable 1x1 GIF89a container.
    let valid_gif_bytes: &[u8] = &[
        0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0x01, 0x00, 0x01, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00,
        0x00, 0xFF, 0xFF, 0xFF, 0x2C, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x02,
        0x02, 0x4C, 0x01, 0x00, 0x3B,
    ];
    let gif_img = ImageContent::from_raw_bytes(valid_gif_bytes, 1024, None, None).unwrap();
    let png_img = ImageContent::from_raw_bytes(png_bytes, 1024, None, None).unwrap();
    let gem25_replay = gem
        .build_request_body(&TurnRequest {
            model: ModelSpec {
                provider: "gemini".into(),
                api_protocol: ApiProtocol::GoogleGemini,
                model: "gemini-2.5-pro".into(),
                reasoning_effort: None,
                context_window: 1_000_000,
                max_output_tokens: 4096,
            },
            prompt_cache_key: "k".into(),
            system_blocks: vec![],
            tools: vec![],
            messages: vec![CanonicalMessage {
                role: CanonicalRole::Tool,
                origin: None,
                blocks: vec![ContentBlock::ToolResult {
                    call_id: "tc_1".into(),
                    provider_call_id: Some("call_1".into()),
                    tool_name: "view_image".into(),
                    is_error: false,
                    content: json!({"ok": true}),
                    images: vec![png_img.clone()],
                }],
            }],
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let fr25 = &gem25_replay["contents"][0]["parts"][0]["functionResponse"];
    assert_eq!(fr25["name"], "view_image");
    assert!(fr25.get("id").is_none(), "foreign provider_call_id is stripped on model switch");
    assert_eq!(fr25["response"]["ok"], true);
    assert!(fr25["response"]["_replay_note"].as_str().unwrap().contains("1 stored tool-result image"));
    assert!(fr25.get("parts").is_none());

    let gem3_mixed_replay = gem
        .build_request_body(&TurnRequest {
            model: ModelSpec {
                provider: "gemini".into(),
                api_protocol: ApiProtocol::GoogleGemini,
                model: "gemini-3-pro-preview".into(),
                reasoning_effort: None,
                context_window: 1_000_000,
                max_output_tokens: 4096,
            },
            prompt_cache_key: "k".into(),
            system_blocks: vec![],
            tools: vec![],
            messages: vec![CanonicalMessage {
                role: CanonicalRole::Tool,
                origin: None,
                blocks: vec![ContentBlock::ToolResult {
                    call_id: "tc_2".into(),
                    provider_call_id: None,
                    tool_name: "view_image".into(),
                    is_error: false,
                    content: json!({"ok": true}),
                    images: vec![gif_img, png_img],
                }],
            }],
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let fr3 = &gem3_mixed_replay["contents"][0]["parts"][0]["functionResponse"];
    assert_eq!(fr3["response"]["ok"], true);
    assert!(fr3["response"]["_replay_note"].as_str().unwrap().contains("1 stored tool-result image"));
    assert_eq!(fr3["parts"].as_array().unwrap().len(), 1);
    assert_eq!(fr3["parts"][0]["inlineData"]["mimeType"], "image/png");

    // 5. R4-5 cross-model user-turn & animated-GIF replay degradation:
    //    - Switching to Gemini degrades a stored user-turn GIF to a fixed text notice.
    //    - Switching to OpenAI degrades an animated 2-frame GIF (both user-turn & tool-result)
    //      to a fixed text notice while keeping a static 1-frame GIF intact!
    let anim_gif_bytes: &[u8] = &[
        0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0x01, 0x00, 0x01, 0x00, 0x80, 0x00, 0x00, 0x00,
        0x00, 0x00, 0xFF, 0xFF, 0xFF,
        0x2C, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x02, 0x02, 0x4C, 0x01, 0x00,
        0x2C, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x02, 0x02, 0x4C, 0x01, 0x00,
        0x3B,
    ];
    let static_gif_img = ImageContent::from_raw_bytes(valid_gif_bytes, 1024, None, None).unwrap();
    let anim_gif_img = ImageContent::from_raw_bytes(anim_gif_bytes, 1024, None, None).unwrap();

    let gem_user_gif = gem
        .build_request_body(&TurnRequest {
            model: ModelSpec {
                provider: "gemini".into(),
                api_protocol: ApiProtocol::GoogleGemini,
                model: "gemini-3-flash".into(),
                reasoning_effort: None,
                context_window: 1_000_000,
                max_output_tokens: 4096,
            },
            prompt_cache_key: "k".into(),
            system_blocks: vec![],
            tools: vec![],
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                origin: None,
                blocks: vec![
                    ContentBlock::text("Old user GIF"),
                    ContentBlock::image(static_gif_img.clone()),
                ],
            }],
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let gem_user_parts = gem_user_gif["contents"][0]["parts"].as_array().unwrap();
    assert!(gem_user_parts[1].get("inlineData").is_none());
    assert!(gem_user_parts[1]["text"]
        .as_str()
        .unwrap()
        .contains("active Gemini model does not support this image format"));

    let oai_gif_replay = oai
        .build_request_body(&TurnRequest {
            model: ModelSpec {
                provider: "openai".into(),
                api_protocol: ApiProtocol::OpenAiResponses,
                model: "gpt-6.2-sol".into(),
                reasoning_effort: None,
                context_window: 200_000,
                max_output_tokens: 4096,
            },
            prompt_cache_key: "k".into(),
            system_blocks: vec![],
            tools: vec![],
            messages: vec![
                CanonicalMessage {
                    role: CanonicalRole::User,
                    origin: None,
                    blocks: vec![
                        ContentBlock::image(static_gif_img),
                        ContentBlock::image(anim_gif_img.clone()),
                    ],
                },
                CanonicalMessage {
                    role: CanonicalRole::Tool,
                    origin: None,
                    blocks: vec![ContentBlock::ToolResult {
                        call_id: "tc_anim".into(),
                        provider_call_id: None,
                        tool_name: "view_image".into(),
                        is_error: false,
                        content: json!({"ok": true}),
                        images: vec![anim_gif_img],
                    }],
                },
            ],
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let oai_user_content = oai_gif_replay["input"][0]["content"].as_array().unwrap();
    assert_eq!(oai_user_content[0]["type"], "input_image", "static GIF stays inline on OpenAI");
    assert_eq!(oai_user_content[1]["type"], "input_text", "animated GIF degrades to replay notice");
    assert!(oai_user_content[1]["text"]
        .as_str()
        .unwrap()
        .contains("active OpenAI model does not support animated GIFs"));
    let oai_fco_out = oai_gif_replay["input"][1]["output"].as_array().unwrap();
    assert_eq!(oai_fco_out.len(), 2);
    assert_eq!(oai_fco_out[1]["type"], "input_text");
    assert!(oai_fco_out[1]["text"]
        .as_str()
        .unwrap()
        .contains("stored tool-result image omitted"));

    // 6. A6 cross-model per-image size guard: an 8 MiB JPEG (~11.2 MB b64, valid on OpenAI's
    //    20 MiB per-image limit) degrades cleanly to a fixed omission notice when replayed on
    //    Claude (10 MB encoded limit) across BOTH user turns and tool results!
    let huge_oai_img = ImageContent {
        media_type: "image/jpeg".into(),
        data_base64: "A".repeat(11_200_000),
        detail: None,
        source_path: Some("inputs/huge_aerial.jpg".into()),
        width: None,
        height: None,
        is_animated: Some(false),
    };
    let claude_oversized_replay = ant
        .build_request_body(&TurnRequest {
            model: ModelSpec {
                provider: "anthropic".into(),
                api_protocol: ApiProtocol::AnthropicMessages,
                model: "claude-opus-5-6".into(),
                reasoning_effort: Some("high".into()),
                context_window: 200_000,
                max_output_tokens: 4096,
            },
            prompt_cache_key: "k".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages: vec![
                CanonicalMessage {
                    role: CanonicalRole::User,
                    origin: None,
                    blocks: vec![
                        ContentBlock::text("Old OpenAI aerial photo"),
                        ContentBlock::image(huge_oai_img.clone()),
                    ],
                },
                CanonicalMessage {
                    role: CanonicalRole::Assistant,
                    origin: None,
                    blocks: vec![ContentBlock::ToolCall {
                        call_id: "tc_big_jpg".into(),
                        provider_call_id: None,
                        name: "view_image".into(),
                        arguments: json!({"path": "inputs/huge_aerial.jpg"}),
                        thought_signature: None,
                    }],
                },
                CanonicalMessage {
                    role: CanonicalRole::Tool,
                    origin: None,
                    blocks: vec![ContentBlock::ToolResult {
                        call_id: "tc_big_jpg".into(),
                        provider_call_id: None,
                        tool_name: "view_image".into(),
                        is_error: false,
                        content: json!({"ok": true}),
                        images: vec![huge_oai_img],
                    }],
                },
            ],
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let c_user = claude_oversized_replay["messages"][0]["content"]
        .as_array()
        .unwrap();
    assert_eq!(c_user[1]["type"], "text", "oversized OpenAI image must degrade on Claude user turn");
    assert!(c_user[1]["text"]
        .as_str()
        .unwrap()
        .contains("earlier uploaded image omitted"));
    let c_tr = claude_oversized_replay["messages"][2]["content"][0]["content"]
        .as_array()
        .unwrap();
    assert_eq!(c_tr[1]["type"], "text", "oversized OpenAI image must degrade on Claude tool result");
    assert!(c_tr[1]["text"]
        .as_str()
        .unwrap()
        .contains("earlier workspace image omitted"));

    // 7. B4 Claude dimension limits on replay:
    //    - A real 9,000x800 PNG (even with `width: None, height: None`, proving header dimension
    //      detection works on legacy rows!) degrades cleanly on Claude replay.
    //    - When total request images exceed 20 (21 images: 20 small 100x100 + one 2,500x2,500),
    //      the 2,500x2,500 image degrades cleanly while the 20 small images remain inline!
    let mut wide_png_bytes = Vec::new();
    {
        let img = image::RgbImage::new(9_000, 800);
        let mut cur = std::io::Cursor::new(&mut wide_png_bytes);
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut cur, image::ImageFormat::Png)
            .unwrap();
    }
    let mut wide_img =
        ImageContent::from_raw_bytes(&wide_png_bytes, 10 * 1024 * 1024, None, Some("panorama.png".into()))
            .unwrap();
    assert_eq!((wide_img.width, wide_img.height), (Some(9_000), Some(800)));
    // Clear cached dims to verify fallback header inspection on legacy persisted rows!
    wide_img.width = None;
    wide_img.height = None;

    let claude_dim_model = ModelSpec {
        provider: "anthropic".into(),
        api_protocol: ApiProtocol::AnthropicMessages,
        model: "claude-opus-5-6".into(),
        reasoning_effort: Some("high".into()),
        context_window: 200_000,
        max_output_tokens: 4096,
    };
    let wide_replay = ant
        .build_request_body(&TurnRequest {
            model: claude_dim_model.clone(),
            prompt_cache_key: "k".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                origin: None,
                blocks: vec![
                    ContentBlock::text("Panorama"),
                    ContentBlock::image(wide_img),
                ],
            }],
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let wide_user_blks = wide_replay["messages"][0]["content"].as_array().unwrap();
    assert_eq!(wide_user_blks[1]["type"], "text", "9000x800 image must degrade on Claude replay");
    assert!(wide_user_blks[1]["text"]
        .as_str()
        .unwrap()
        .contains("earlier uploaded image omitted"));

    // B4: When >20 images are sent on Claude:
    // - 2,500x2,500 is VALID (<= 3,000 px documented limit for >20 images), so all 21 stay inline!
    // - 4,000x4,000 exceeds the 3,000 px >20-image limit, so it degrades while the 20 small stay!
    // - 105 small images on 200k-context Claude caps at 100, while 1M-context Claude keeps all 105!
    let mut twenty_one_valid = vec![ContentBlock::text("21 valid images")];
    for idx in 0..20 {
        twenty_one_valid.push(ContentBlock::Image {
            media_type: "image/png".into(),
            data_base64: "AAAA".into(),
            detail: None,
            source_path: Some(format!("small_{idx}.png")),
            width: Some(100),
            height: Some(100),
            is_animated: Some(false),
        });
    }
    twenty_one_valid.push(ContentBlock::Image {
        media_type: "image/png".into(),
        data_base64: "AAAA".into(),
        detail: None,
        source_path: Some("valid_2500.png".into()),
        width: Some(2_500),
        height: Some(2_500),
        is_animated: Some(false),
    });
    let valid_21_replay = ant
        .build_request_body(&TurnRequest {
            model: claude_dim_model.clone(),
            prompt_cache_key: "k".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                origin: None,
                blocks: twenty_one_valid.clone(),
            }],
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let valid_21_imgs = valid_21_replay["messages"][0]["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|b| b["type"] == "image")
        .count();
    assert_eq!(
        valid_21_imgs, 21,
        "2500x2500 image is valid under Claude's 3000px >20-image limit"
    );

    let mut twenty_one_over_3k = twenty_one_valid;
    twenty_one_over_3k[21] = ContentBlock::Image {
        media_type: "image/png".into(),
        data_base64: "AAAA".into(),
        detail: None,
        source_path: Some("over_3k.png".into()),
        width: Some(4_000),
        height: Some(4_000),
        is_animated: Some(false),
    };
    let many_replay = ant
        .build_request_body(&TurnRequest {
            model: claude_dim_model.clone(),
            prompt_cache_key: "k".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                origin: None,
                blocks: twenty_one_over_3k,
            }],
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let many_blks = many_replay["messages"][0]["content"].as_array().unwrap();
    let inline_img_count = many_blks.iter().filter(|b| b["type"] == "image").count();
    assert_eq!(
        inline_img_count, 20,
        "20 small images remain inline; 4000x4000 degrades on >20 image request"
    );
    assert_eq!(many_blks[21]["type"], "text");
    assert!(many_blks[21]["text"]
        .as_str()
        .unwrap()
        .contains("earlier uploaded image omitted"));

    let mut hundred_five = vec![ContentBlock::text("105 images")];
    for idx in 0..105 {
        hundred_five.push(ContentBlock::Image {
            media_type: "image/png".into(),
            data_base64: "AAAA".into(),
            detail: None,
            source_path: Some(format!("s_{idx}.png")),
            width: Some(64),
            height: Some(64),
            is_animated: Some(false),
        });
    }
    let cap_200k = ant
        .build_request_body(&TurnRequest {
            model: claude_dim_model.clone(),
            prompt_cache_key: "k".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                origin: None,
                blocks: hundred_five.clone(),
            }],
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let c200_imgs = cap_200k["messages"][0]["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|b| b["type"] == "image")
        .count();
    assert_eq!(c200_imgs, 100, "200k Claude model caps at 100 images per request");

    let claude_1m = ModelSpec {
        context_window: 1_000_000,
        ..claude_dim_model
    };
    let cap_1m = ant
        .build_request_body(&TurnRequest {
            model: claude_1m,
            prompt_cache_key: "k".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                origin: None,
                blocks: hundred_five,
            }],
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let c1m_imgs = cap_1m["messages"][0]["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|b| b["type"] == "image")
        .count();
    assert_eq!(c1m_imgs, 105, ">200k Claude tier permits up to 600 images per request");

    // G4: OpenAI caps total inline images at 1,500 per request, degrading oldest excess image(s)
    // to fixed omission notices while keeping the newest 1,500 inline!
    let mut oai_1501 = vec![ContentBlock::text("1501 tiny photos")];
    for idx in 0..1_501 {
        oai_1501.push(ContentBlock::Image {
            media_type: "image/png".into(),
            data_base64: "AAAA".into(),
            detail: Some("low".into()),
            source_path: Some(format!("o_{idx}.png")),
            width: Some(1),
            height: Some(1),
            is_animated: Some(false),
        });
    }
    let oai_prov = OpenAiResponsesProvider::openai(test_http_client(), "k");
    let oai_cap_body = oai_prov
        .build_request_body(&TurnRequest {
            model: ModelSpec {
                provider: "openai".into(),
                api_protocol: ApiProtocol::OpenAiResponses,
                model: "gpt-6.2-sol".into(),
                reasoning_effort: None,
                context_window: 272_000,
                max_output_tokens: 1024,
            },
            prompt_cache_key: "k".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                origin: None,
                blocks: oai_1501,
            }],
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let oai_parts = oai_cap_body["input"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["role"] == "user")
        .unwrap()["content"]
        .as_array()
        .unwrap();
    let oai_inline_imgs = oai_parts.iter().filter(|p| p["type"] == "input_image").count();
    assert_eq!(
        oai_inline_imgs, 1_500,
        "G4: OpenAI serializer MUST cap total inline images at 1,500 per request"
    );
    assert_eq!(oai_parts[1]["type"], "input_text");
    assert!(oai_parts[1]["text"]
        .as_str()
        .unwrap()
        .contains("earlier uploaded image omitted"));

    // H3: Gemini caps total inline images at 3,600 per request, degrading oldest excess image(s)
    // to fixed omission notices while keeping the newest 3,600 inline!
    let mut gem_3601 = vec![ContentBlock::text("3601 tiny photos")];
    for idx in 0..3_601 {
        gem_3601.push(ContentBlock::Image {
            media_type: "image/png".into(),
            data_base64: "AAAA".into(),
            detail: None,
            source_path: Some(format!("g_{idx}.png")),
            width: Some(1),
            height: Some(1),
            is_animated: Some(false),
        });
    }
    let gem_prov = GoogleGeminiProvider::new(test_http_client(), "k");
    let gem_cap_body = gem_prov
        .build_request_body(&TurnRequest {
            model: ModelSpec {
                provider: "gemini".into(),
                api_protocol: ApiProtocol::GoogleGemini,
                model: "gemini-3-flash".into(),
                reasoning_effort: None,
                context_window: 1_000_000,
                max_output_tokens: 1024,
            },
            prompt_cache_key: "k".into(),
            system_blocks: vec!["Sys".into()],
            tools: vec![],
            messages: vec![CanonicalMessage {
                role: CanonicalRole::User,
                origin: None,
                blocks: gem_3601,
            }],
            allow_parallel_tool_calls: true,
        })
        .unwrap();
    let gem_parts = gem_cap_body["contents"][0]["parts"].as_array().unwrap();
    let gem_inline_imgs = gem_parts
        .iter()
        .filter(|p| p.get("inlineData").is_some())
        .count();
    assert_eq!(
        gem_inline_imgs, 3_600,
        "H3: Gemini serializer MUST cap total inline images at 3,600 per request"
    );
    assert!(gem_parts[1]["text"]
        .as_str()
        .unwrap()
        .contains("earlier uploaded image omitted"));
}
