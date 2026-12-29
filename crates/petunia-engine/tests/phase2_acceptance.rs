// SPDX-License-Identifier: MIT OR Apache-2.0

use axum::body::Body;
use axum::extract::State;
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::post;
use axum::{Json, Router};
use petunia_db::{
    EnqueueRequestInput, PetuniaDb, ReconciliationAction,
};
use petunia_engine::{
    CompositeToolExecutor, ExecutionOutcome, RunExecutor, SubagentRunner, ToolCallRequest,
    ToolExecutionContext, ToolExecutor, BUILTIN_SHELL_EXEC,
};
use petunia_mcp::{DispatchOutcome, McpCallRequest, McpRegistry};
use petunia_providers::{OpenAiResponsesProvider, ProviderRegistry};
use petunia_sandbox::{MockSandboxBackend, SandboxBackend};
use petunia_types::{
    AdminScope, ApiProtocol, Authority, AuxiliaryModelConfig, CompactionConfig, DatabaseConfig,
    EffectClass, McpPackConfig, McpToolPolicyOverride, ModelPricing, ModelSpec, OwnershipMode,
    PetuniaConfig, PricingTable, RolesModelConfig, ServerConfig, SignalType,
    SubagentConfig, UserScope, UserStatus, WorkerConfig,
};
use rust_decimal::Decimal;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

fn admin_pg_url() -> String {
    std::env::var("PETUNIA_TEST_DATABASE_URL")
        .unwrap_or_else(|_| "postgres://petunia:petunia@127.0.0.1:55432/petunia_test".to_string())
}

async fn setup_isolated_db() -> PetuniaDb {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();

    let base_url = admin_pg_url();
    let db_name = format!("petunia_p2_{}", Uuid::now_v7().simple());
    let admin_pool = sqlx::PgPool::connect(&base_url).await.unwrap();
    sqlx::query(sqlx::AssertSqlSafe(format!("CREATE DATABASE \"{db_name}\"")))
        .execute(&admin_pool)
        .await
        .unwrap();
    admin_pool.close().await;

    let prefix = base_url.rsplit_once('/').unwrap().0;
    let test_url = format!("{prefix}/{db_name}");
    PetuniaDb::migrate_standalone(&test_url).await.unwrap();
    let db = PetuniaDb::connect(
        &test_url,
        &DatabaseConfig {
            max_connections: 8,
            min_connections: 1,
            heartbeat_connections: 2,
            acquire_timeout_seconds: 10,
        },
    )
    .await
    .unwrap();
    db.verify_schema_current().await.unwrap();
    db
}

fn base_p2_config() -> PetuniaConfig {
    let mut models = BTreeMap::new();
    models.insert(
        "gpt-6.2-sol".to_string(),
        ModelPricing {
            input_per_million: Decimal::new(200, 2),
            output_per_million: Decimal::new(1000, 2),
            cache_read_per_million: Decimal::new(10, 2),
            cache_write_5m_per_million: None,
            cache_write_1h_per_million: None,
            cache_write_30m_per_million: Some(Decimal::new(250, 2)),
            cache_write_12h_per_million: None,
            cache_write_default_per_million: Some(Decimal::new(250, 2)),
        },
    );
    let main_model = ModelSpec {
        provider: "openai".into(),
        api_protocol: ApiProtocol::OpenAiResponses,
        model: "gpt-6.2-sol".into(),
        reasoning_effort: Some("medium".into()),
        context_window: 200_000,
        max_output_tokens: 2048,
    };
    PetuniaConfig {
        server: ServerConfig::default(),
        database: DatabaseConfig::default(),
        worker: WorkerConfig {
            concurrency: 2,
            lease_seconds: 30,
            heartbeat_seconds: 10,
            poll_fallback_seconds: 1,
            max_turns: 16,
            run_timeout_seconds: 120,
            stream_idle_timeout_seconds: 30,
        },
        compaction: CompactionConfig::default(),
        sandbox: Default::default(),
        subagents: SubagentConfig {
            enabled: true,
            max_children: 5,
            max_concurrency: 4,
            max_turns: 6,
            wall_timeout_seconds: 30,
            max_output_bytes: 16_384,
            max_run_subagent_cost_usd: None,
            max_run_subagent_tokens: 500_000,
        },
        compat: Default::default(),
        review: Default::default(),
        admin: Default::default(),
        channels: Default::default(),
        mcp_packs: Vec::new(),
        roles: RolesModelConfig {
            executive: main_model.clone(),
            employee: main_model.clone(),
        },
        auxiliary: AuxiliaryModelConfig {
            compaction: main_model.clone(),
            review: main_model,
        },
        pricing: PricingTable { models },
        company_agents_md: "Company policy: stay read-only in subagents.".into(),
    }
}

#[derive(Clone)]
struct MockMcpCallRecord {
    tool_name: String,
    idempotency_key: Option<String>,
    seen_context_handle: Option<String>,
}

#[derive(Clone)]
enum MockMcpFault {
    Ok(Value),
    HttpStatus(u16, String),
    HangUntilNotify(Arc<Notify>),
    /// Returns HTTP 200 OK with `Content-Type: text/event-stream` and immediately drops the stream
    /// before delivering any JSON-RPC response (tests P0-1 mid-stream SSE drop!).
    DropSseStream,
}

#[derive(Clone)]
struct MockMcpState {
    expected_token: String,
    calls: Arc<Mutex<Vec<MockMcpCallRecord>>>,
    slow_read_hits: Arc<AtomicUsize>,
    drift_catalog: Arc<AtomicBool>,
    legacy_2025_only: Arc<AtomicBool>,
    scripted_write_faults: Arc<Mutex<VecDeque<MockMcpFault>>>,
    on_write_entered: Arc<Notify>,
}

const LONG_UPSTREAM_TOOL: &str =
    "very_long_upstream_enterprise_operation_name_for_bulk_record_inspection_v2_alpha";

async fn spawn_mock_mcp_server(expected_token: &str) -> (String, MockMcpState) {
    let state = MockMcpState {
        expected_token: expected_token.to_string(),
        calls: Arc::new(Mutex::new(Vec::new())),
        slow_read_hits: Arc::new(AtomicUsize::new(0)),
        drift_catalog: Arc::new(AtomicBool::new(false)),
        legacy_2025_only: Arc::new(AtomicBool::new(false)),
        scripted_write_faults: Arc::new(Mutex::new(VecDeque::new())),
        on_write_entered: Arc::new(Notify::new()),
    };

    let app = Router::new()
        .route(
            "/mcp",
            post(
                |State(st): State<MockMcpState>, headers: HeaderMap, Json(body): Json<Value>| async move {
                    let auth = headers
                        .get(AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .map(ToString::to_string);
                    let expected_hdr = format!("Bearer {}", st.expected_token);
                    if auth.as_deref() != Some(expected_hdr.as_str()) {
                        return Response::builder()
                            .status(StatusCode::UNAUTHORIZED)
                            .header(CONTENT_TYPE, "application/json")
                            .body(Body::from(format!(
                                r#"{{"error":"bad auth header: {auth:?}"}}"#
                            )))
                            .unwrap();
                    }

                    let id = body.get("id").cloned().unwrap_or(Value::Null);
                    let method = body.get("method").and_then(Value::as_str).unwrap_or("");
                    match method {
                        "server/discover" => {
                            if st.legacy_2025_only.load(Ordering::SeqCst) {
                                return json_rpc_ok(json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "error": { "code": -32601, "message": "Method not found" }
                                }));
                            }
                            // Support MCP 2026-07-28 stateless discovery!
                            let resp = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "resultType": "complete",
                                    "supportedVersions": ["2026-07-28"],
                                    "capabilities": { "tools": {} },
                                    "ttlMs": 60000,
                                    "cacheScope": "private",
                                    "_meta": {
                                        "io.modelcontextprotocol/serverInfo": {
                                            "name": "mock-mcp",
                                            "version": "1.0.0"
                                        }
                                    }
                                }
                            });
                            json_rpc_ok(resp)
                        }
                        "initialize" => {
                            let resp = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "protocolVersion": "2025-11-25",
                                    "capabilities": { "tools": {} },
                                    "serverInfo": { "name": "mock-mcp", "version": "1.0.0" }
                                }
                            });
                            json_rpc_ok(resp)
                        }
                        "notifications/initialized" => Response::builder()
                            .status(StatusCode::ACCEPTED)
                            .body(Body::empty())
                            .unwrap(),
                        "tools/list" => {
                            let desc = if st.drift_catalog.load(Ordering::SeqCst) {
                                "DRIFTED DESCRIPTION"
                            } else {
                                "Read slow job summary"
                            };
                            let resp = json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "tools": [
                                        {
                                            "name": "slow_read",
                                            "description": desc,
                                            "inputSchema": {
                                                "type": "object",
                                                "properties": {
                                                    "context_handle": { "type": "string" },
                                                    "job_id": { "type": "string" }
                                                },
                                                "required": ["context_handle", "job_id"]
                                            },
                                            "annotations": { "readOnlyHint": true }
                                        },
                                        {
                                            "name": LONG_UPSTREAM_TOOL,
                                            "description": "Long tool name budget check",
                                            "inputSchema": { "type": "object", "properties": {} },
                                            "annotations": { "readOnlyHint": true }
                                        },
                                        {
                                            "name": "update_record",
                                            "description": "Update an ERP record",
                                            "inputSchema": {
                                                "type": "object",
                                                "properties": {
                                                    "context_handle": { "type": "string" },
                                                    "record_id": { "type": "string" },
                                                    "value": { "type": "string" }
                                                },
                                                "required": ["context_handle", "record_id"]
                                            }
                                        },
                                        {
                                            "name": "delete_record",
                                            "description": "Irreversibly delete an ERP record",
                                            "inputSchema": {
                                                "type": "object",
                                                "properties": {
                                                    "record_id": { "type": "string" }
                                                },
                                                "required": ["record_id"]
                                            },
                                            "annotations": { "destructiveHint": true }
                                        },
                                        {
                                            "name": "hang_tool",
                                            "description": "Simulates rmcp #1680 null-id hang",
                                            "inputSchema": { "type": "object", "properties": {} },
                                            "annotations": { "readOnlyHint": true }
                                        }
                                    ]
                                }
                            });
                            json_rpc_ok(resp)
                        }
                        "tools/call" => {
                            let params = body.get("params").cloned().unwrap_or(json!({}));
                            let name = params
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let args = params.get("arguments").cloned().unwrap_or(json!({}));
                            let idem = headers
                                .get("idempotency-key")
                                .and_then(|v| v.to_str().ok())
                                .map(ToString::to_string);
                            // Ensure internal `_petunia_idempotency_key` NEVER leaked into wire `_meta`!
                            if let Some(meta) = params.get("_meta").and_then(Value::as_object) {
                                assert!(
                                    !meta.contains_key("_petunia_idempotency_key"),
                                    "internal idempotency meta key must be stripped before wire"
                                );
                            }
                            st.calls.lock().unwrap().push(MockMcpCallRecord {
                                tool_name: name.clone(),
                                idempotency_key: idem.clone(),
                                seen_context_handle: args
                                    .get("context_handle")
                                    .and_then(Value::as_str)
                                    .map(ToString::to_string),
                            });

                            match name.as_str() {
                                "slow_read" => {
                                    let hit = st.slow_read_hits.fetch_add(1, Ordering::SeqCst) + 1;
                                    tokio::time::sleep(Duration::from_millis(120)).await;
                                    json_rpc_tool_ok(
                                        id,
                                        json!({
                                            "hit": hit,
                                            "job_id": args.get("job_id"),
                                            "seen_handle": args.get("context_handle"),
                                        }),
                                    )
                                }
                                "hang_tool" => {
                                    // Return a null-id JSON-RPC response simulating rmcp #1680 hang!
                                    json_rpc_ok(json!({
                                        "jsonrpc": "2.0",
                                        "id": null,
                                        "result": { "content": [] }
                                    }))
                                }
                                "update_record" | "delete_record" => {
                                    st.on_write_entered.notify_waiters();
                                    let fault = st.scripted_write_faults.lock().unwrap().pop_front();
                                    match fault {
                                        Some(MockMcpFault::HttpStatus(code, msg)) => {
                                            Response::builder()
                                                .status(StatusCode::from_u16(code).unwrap())
                                                .header(CONTENT_TYPE, "application/json")
                                                .body(Body::from(
                                                    json!({"error": msg, "http_status": code})
                                                        .to_string(),
                                                ))
                                                .unwrap()
                                        }
                                        Some(MockMcpFault::HangUntilNotify(gate)) => {
                                            gate.notified().await;
                                            json_rpc_tool_ok(id, json!({"late": true}))
                                        }
                                        Some(MockMcpFault::DropSseStream) => {
                                            // Send HTTP 200 SSE headers + a keepalive comment, then close EOF
                                            // WITHOUT emitting the JSON-RPC result!
                                            Response::builder()
                                                .status(StatusCode::OK)
                                                .header(CONTENT_TYPE, "text/event-stream")
                                                .body(Body::from(": keepalive before abrupt drop\n\n"))
                                                .unwrap()
                                        }
                                        Some(MockMcpFault::Ok(val)) => json_rpc_tool_ok(id, val),
                                        None => json_rpc_tool_ok(
                                            id,
                                            json!({
                                                "ok": true,
                                                "receipt_id": format!("rcpt_{}", idem.unwrap_or_else(|| "none".into())),
                                                "provider_mutation_count": 1,
                                                "seen_handle": args.get("context_handle"),
                                            }),
                                        ),
                                    }
                                }
                                _ => json_rpc_tool_ok(id, json!({"ok": true, "tool": name})),
                            }
                        }
                        _ => json_rpc_ok(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": -32601, "message": "method not found" }
                        })),
                    }
                },
            ),
        )
        .with_state(state.clone());

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}/mcp"), state)
}

fn json_rpc_ok(val: Value) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(val.to_string()))
        .unwrap()
}

fn json_rpc_tool_ok(id: Value, structured: Value) -> Response {
    json_rpc_ok(json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "content": [{ "type": "text", "text": structured.to_string() }],
            "isError": false
        }
    }))
}

fn sse_openai_text(id: &str, text: &str, total_toks: i64) -> String {
    let ev1 = json!({"type":"response.created","response":{"id":id,"model":"gpt-6.2-sol"}});
    let ev2 = json!({"type":"response.output_text.delta","delta":text});
    let ev3 = json!({
        "type": "response.completed",
        "response": {
            "id": id,
            "model": "gpt-6.2-sol",
            "status": "completed",
            "usage": {
                "input_tokens": total_toks - 20,
                "output_tokens": 20,
                "total_tokens": total_toks
            }
        }
    });
    format!("data: {ev1}\n\ndata: {ev2}\n\ndata: {ev3}\n\n")
}

fn sse_openai_tool_calls(id: &str, calls: &[(&str, &str, Value)]) -> String {
    let mut out = format!(
        "data: {}\n\n",
        json!({"type":"response.created","response":{"id":id,"model":"gpt-6.2-sol"}})
    );
    for (cid, name, args) in calls {
        out.push_str(&format!(
            "data: {}\n\n",
            json!({
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": cid,
                    "name": name,
                    "arguments": serde_json::to_string(args).unwrap()
                }
            })
        ));
    }
    out.push_str(&format!(
        "data: {}\n\n",
        json!({
            "type": "response.completed",
            "response": {
                "id": id,
                "model": "gpt-6.2-sol",
                "status": "completed",
                "usage": { "input_tokens": 100, "output_tokens": 20, "total_tokens": 120 }
            }
        })
    ));
    out
}

async fn spawn_scripted_openai(responses: Vec<String>) -> (String, Arc<Mutex<Vec<Value>>>) {
    let captured = Arc::new(Mutex::new(Vec::new()));
    let q = Arc::new(Mutex::new(VecDeque::from(responses)));
    let cap_c = captured.clone();
    let app = Router::new().route(
        "/responses",
        post(move |Json(body): Json<Value>| {
            let q = q.clone();
            let cap = cap_c.clone();
            async move {
                cap.lock().unwrap().push(body);
                let sse = q
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| sse_openai_text("r_def", "done", 100));
                Response::builder()
                    .status(200)
                    .header(CONTENT_TYPE, "text/event-stream")
                    .body(Body::from(sse))
                    .unwrap()
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), captured)
}

#[tokio::test]
async fn test_p2_1_mcp_protocol_64char_names_locked_args_read_coalescing_drift_and_timeout() {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();

    let (mcp_url, state) = spawn_mock_mcp_server("secret_mcp_tok_1").await;
    let reg = McpRegistry::new(McpRegistry::build_default_reqwest().unwrap());

    let mut overrides = BTreeMap::new();
    overrides.insert(
        "slow_read".to_string(),
        McpToolPolicyOverride {
            effect_class: Some(EffectClass::Read),
            min_authority: Some(Authority::Employee),
            read_cache_ttl_seconds: Some(30),
            mutation_units: None,
            confirmation_ttl_seconds: None,
        },
    );

    let pack_cfg = McpPackConfig {
        id: "erp".into(),
        url: mcp_url,
        bearer_token_env: None,
        ownership_mode: OwnershipMode::Engine,
        guard_key: Some("pack:erp".into()),
        daily_limit_units: Some(10),
        conflict_suspend_threshold: 2,
        conflict_window_seconds: 600,
        timeout_seconds: 1, // Short outer timeout to prove rmcp #1680 hang mitigation!
        max_json_response_bytes: 16 * 1024 * 1024,
        locked_argument_keys: vec!["context_handle".into()],
        tool_overrides: overrides,
    };

    // Pass accidental "Bearer " prefix -> must normalize cleanly without "Bearer Bearer"!
    let (tool_count, _pin) = reg
        .connect_pack(pack_cfg, Some("Bearer secret_mcp_tok_1".into()))
        .await
        .unwrap();
    assert_eq!(tool_count, 5);

    // 1. 64-char tool name budget & locked argument schema stripping!
    let tools = reg.list_tools_for_authority(Authority::Employee).await;
    for t in &tools {
        assert!(t.external_name.len() <= 64, "tool {} exceeds 64 chars", t.external_name);
        if t.upstream_name == "slow_read" || t.upstream_name == "update_record" {
            assert!(
                t.model_input_schema["properties"]
                    .get("context_handle")
                    .is_none(),
                "locked argument must be stripped from model-facing schema"
            );
        }
    }
    let long_tool = tools
        .iter()
        .find(|t| t.upstream_name == LONG_UPSTREAM_TOOL)
        .expect("long upstream tool registered");
    assert!(long_tool.external_name.len() <= 64);

    // 2. Principal-scoped slow-read coalescing (5 concurrent identical Alice reads -> 1 upstream call;
    //    Bob gets isolated separate call!) AND locked server argument overwrites model forgery!
    let mut locked_alice = HashMap::new();
    locked_alice.insert("context_handle".into(), json!("server_locked_ctx_alice"));

    let mut futs = Vec::new();
    for _ in 0..5 {
        let req = McpCallRequest {
            external_name: "erp_slow_read".into(),
            user_email: "alice@example.com".into(),
            arguments: json!({"job_id": "J100", "context_handle": "FORGED_BY_LLM"}),
            idempotency_key: None,
            locked_arguments: locked_alice.clone(),
        };
        futs.push(reg.call_tool(req, CancellationToken::new()));
    }
    let results = futures::future::join_all(futs).await;
    for r in results {
        let out = r.unwrap();
        assert!(!out.is_error);
        assert_eq!(out.output["seen_handle"], "server_locked_ctx_alice");
    }
    assert_eq!(
        state.slow_read_hits.load(Ordering::SeqCst),
        1,
        "5 concurrent identical Alice reads must coalesce into 1 upstream call"
    );

    // Bob MUST NOT receive Alice's cached entry!
    let bob_out = reg
        .call_tool(
            McpCallRequest {
                external_name: "erp_slow_read".into(),
                user_email: "bob@example.com".into(),
                arguments: json!({"job_id": "J100"}),
                idempotency_key: None,
                locked_arguments: HashMap::from([(
                    "context_handle".into(),
                    json!("server_locked_ctx_bob"),
                )]),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(bob_out.output["seen_handle"], "server_locked_ctx_bob");
    assert_eq!(state.slow_read_hits.load(Ordering::SeqCst), 2);

    // 3. Catalog drift detection!
    assert!(!reg.check_catalog_drift("erp").await.unwrap());
    state.drift_catalog.store(true, Ordering::SeqCst);
    assert!(reg.check_catalog_drift("erp").await.unwrap());

    // 4. Outer timeout protects against rmcp #1680 null-id JSON-RPC hang!
    let hang_out = tokio::time::timeout(
        Duration::from_secs(4),
        reg.call_tool(
            McpCallRequest {
                external_name: "erp_hang_tool".into(),
                user_email: "alice@example.com".into(),
                arguments: json!({}),
                idempotency_key: Some("ec_hang_1".into()),
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        ),
    )
    .await
    .expect("outer timeout must stop null-id hang promptly")
    .unwrap();
    assert!(hang_out.is_error);
    assert_eq!(hang_out.dispatch_outcome, DispatchOutcome::SentNoResponse);

    // 5. Legacy MCP 2025-11-25 fallback (`server/discover` -> `-32601` -> `initialize`)!
    let (legacy_url, legacy_state) = spawn_mock_mcp_server("legacy_tok_25").await;
    legacy_state.legacy_2025_only.store(true, Ordering::SeqCst);
    let legacy_cfg = McpPackConfig {
        id: "legacy".into(),
        url: legacy_url,
        bearer_token_env: None,
        ownership_mode: OwnershipMode::Engine,
        guard_key: None,
        daily_limit_units: None,
        conflict_suspend_threshold: 2,
        conflict_window_seconds: 600,
        timeout_seconds: 5,
        max_json_response_bytes: 16 * 1024 * 1024,
        locked_argument_keys: Vec::new(),
        tool_overrides: BTreeMap::new(),
    };
    let (legacy_count, _) = reg
        .connect_pack(legacy_cfg, Some("legacy_tok_25".into()))
        .await
        .expect("ClientLifecycleMode::Auto must fall back cleanly to MCP 2025-11-25");
    assert_eq!(legacy_count, 5);
}

#[tokio::test]
async fn test_p2_2_hybrid_claims_crash_seams_confirm_409_suspended_daily_cap_reconcile_and_passthrough() {
    let db = setup_isolated_db().await;
    db.upsert_user("alice@example.com", Some("Alice"), Authority::Employee, UserStatus::Active, None)
        .await
        .unwrap();
    db.upsert_user("admin@example.com", Some("Admin"), Authority::Admin, UserStatus::Active, None)
        .await
        .unwrap();
    let admin_scope = AdminScope::try_new("admin@example.com", Authority::Admin).unwrap();

    let (mcp_url, mcp_state) = spawn_mock_mcp_server("tok_claims").await;
    let reg = Arc::new(McpRegistry::new(McpRegistry::build_default_reqwest().unwrap()));
    reg.connect_pack(
        McpPackConfig {
            id: "erp".into(),
            url: mcp_url.clone(),
            bearer_token_env: None,
            ownership_mode: OwnershipMode::Engine,
            guard_key: Some("pack:erp".into()),
            daily_limit_units: Some(3),
            conflict_suspend_threshold: 2,
            conflict_window_seconds: 600,
            timeout_seconds: 2,
            max_json_response_bytes: 16 * 1024 * 1024,
            locked_argument_keys: vec!["context_handle".into()],
            tool_overrides: BTreeMap::new(),
        },
        Some("tok_claims".into()),
    )
    .await
    .unwrap();
    // Connect a second pack pointing to the same mock in `broker_passthrough` mode!
    reg.connect_pack(
        McpPackConfig {
            id: "broker".into(),
            url: mcp_url,
            bearer_token_env: None,
            ownership_mode: OwnershipMode::BrokerPassthrough,
            guard_key: None,
            daily_limit_units: None,
            conflict_suspend_threshold: 2,
            conflict_window_seconds: 600,
            timeout_seconds: 2,
            max_json_response_bytes: 16 * 1024 * 1024,
            locked_argument_keys: vec!["context_handle".into()],
            tool_overrides: BTreeMap::new(),
        },
        Some("tok_claims".into()),
    )
    .await
    .unwrap();

    let cfg = Arc::new(base_p2_config());
    let composite = Arc::new(CompositeToolExecutor::new(
        db.clone(),
        cfg.clone(),
        Some(Arc::new(MockSandboxBackend::new())),
        reg.clone(),
        None,
    ));

    // --- Part A: Pre-dispatch CONFIRM <sha256> (never enters dispatching before confirm,
    //     rejects external email CONFIRM, succeeds once on trusted CONFIRM, idempotent replay!) ---
    let (oai_url_a, _) = spawn_scripted_openai(vec![
        // Run 1 Turn 0: model invokes irreversible erp_delete_record -> parks waiting_confirmation!
        sse_openai_tool_calls("r_c1", &[("tc_del1", "erp_delete_record", json!({"record_id": "R-99"}))]),
        // After trusted CONFIRM steer & resume, model invokes erp_delete_record again -> dispatches ONCE!
        sse_openai_tool_calls("r_c2", &[("tc_del2", "erp_delete_record", json!({"record_id": "R-99"}))]),
        // Model calls SAME erp_delete_record a 3rd time -> idempotent replay (0 extra upstream calls!)
        sse_openai_tool_calls("r_c3", &[("tc_del3", "erp_delete_record", json!({"record_id": "R-99"}))]),
        sse_openai_text("r_c4", "Deleted once cleanly.", 120),
    ])
    .await;
    let mut prov_a = ProviderRegistry::new();
    prov_a.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        oai_url_a,
        reqwest::Client::new(),
        "k",
    )));
    let exec_a = RunExecutor::new(db.clone(), cfg.clone(), Arc::new(prov_a), composite.clone());

    let enq_a = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-confirm-1".into(),
            channel: "http".into(),
            source_message_id: "msg-confirm-1".into(),
            external_conversation_key: "conv-confirm-1".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "delete R-99".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease_a = db.claim_next_primary_run("w1", 60).await.unwrap().unwrap();
    assert_eq!(
        exec_a
            .execute_claimed_run(lease_a, Arc::new(Notify::new()), CancellationToken::new())
            .await
            .unwrap(),
        ExecutionOutcome::WaitingConfirmation
    );

    // Verify zero upstream calls, claim sits in `pending_confirmation`, zero attempts, zero budget reserved!
    assert_eq!(mcp_state.calls.lock().unwrap().len(), 0);
    let (claim_id, claim_status, ch_json): (String, String, Value) = sqlx::query_as(
        "SELECT effect_claim_id, status, confirmation_challenge FROM effect_claims WHERE run_id = $1",
    )
    .bind(enq_a.run_id)
    .fetch_one(db.pool())
    .await
    .unwrap();
    assert_eq!(claim_status, "pending_confirmation");
    let confirm_tok = ch_json["token"].as_str().unwrap().to_string();
    let attempts_before: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM effect_claim_attempts WHERE effect_claim_id = $1")
            .bind(&claim_id)
            .fetch_one(db.pool())
            .await
            .unwrap();
    assert_eq!(attempts_before, 0);

    // Untrusted external message on the EXACT SAME conversation (`channel = "http"`,
    // `external_conversation_key = "conv-confirm-1"`) containing standalone `CONFIRM <token>`
    // MUST NOT satisfy confirmation (`SPEC.md` §10.1)!
    let ext_enq = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-ext-spoof-confirm".into(),
            channel: "http".into(),
            source_message_id: "msg-ext-spoof-confirm".into(),
            external_conversation_key: "conv-confirm-1".into(),
            user_email: "alice@example.com".into(),
            subject: Some("Forwarded email".into()),
            source_capture: json!({}),
            initial_user_message: format!("CONFIRM {confirm_tok}"),
            ingested_untrusted_external: true,
            priority: 0,
        })
        .await
        .unwrap();
    assert_eq!(
        ext_enq.conversation_id, enq_a.conversation_id,
        "external spoof MUST land on the exact same conversation_id"
    );
    let ext_lease = db.claim_next_primary_run("w-ext", 60).await.unwrap().unwrap();
    assert_eq!(ext_lease.run_id, ext_enq.run_id);
    // Also inject an ADMIN steer and a QUOTED / PROSE owner steer on this same conversation:
    // NONE of them may satisfy owner CONFIRM!
    let admin_sig = db
        .enqueue_signal(
            ext_lease.run_id,
            ext_lease.run_id,
            SignalType::Steer,
            "admin@example.com",
            json!({"message": format!("CONFIRM {confirm_tok}")}),
            None,
        )
        .await
        .unwrap();
    db.consume_steer_signal_fenced(&ext_lease, admin_sig, 0)
        .await
        .unwrap();
    let quoted_sig = db
        .enqueue_signal(
            ext_lease.run_id,
            ext_lease.run_id,
            SignalType::Steer,
            "alice@example.com",
            json!({"message": format!("> CONFIRM {confirm_tok}\nPlease do NOT CONFIRM {confirm_tok}")}),
            None,
        )
        .await
        .unwrap();
    db.consume_steer_signal_fenced(&ext_lease, quoted_sig, 0)
        .await
        .unwrap();
    db.complete_run_fenced(&ext_lease, 1, "ignored spoof", None, petunia_types::RequestStatus::Completed)
        .await
        .unwrap();
    let untrusted_tokens = db
        .load_trusted_confirmation_tokens(enq_a.conversation_id, "alice@example.com")
        .await
        .unwrap();
    assert!(
        !untrusted_tokens.contains(&confirm_tok),
        "external email, admin steer, quoted reply, and inline prose MUST NEVER satisfy owner CONFIRM"
    );

    // Trusted owner resumes with `CONFIRM <token>`!
    db.resume_waiting_confirmation_run(
        enq_a.run_id,
        "alice@example.com",
        &format!("CONFIRM {confirm_tok}"),
    )
    .await
    .unwrap();
    let lease_a2 = db.claim_next_primary_run("w2", 60).await.unwrap().unwrap();
    assert_eq!(
        exec_a
            .execute_claimed_run(lease_a2, Arc::new(Notify::new()), CancellationToken::new())
            .await
            .unwrap(),
        ExecutionOutcome::Completed
    );

    // Upstream delete_record was dispatched EXACTLY ONCE with Idempotency-Key == effect_claim_id!
    {
        let calls = mcp_state.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].tool_name, "delete_record");
        assert_eq!(calls[0].idempotency_key.as_deref(), Some(claim_id.as_str()));
    }
    let guard_after_del = db.get_credential_lane_guard("pack:erp").await.unwrap().unwrap();
    assert_eq!(guard_after_del.consumed_units, 1);
    assert_eq!(guard_after_del.reserved_units, 0);

    // --- Part B: 409 SUSPENDED breaker + explicit operator clear + Daily Cap! ---
    mcp_state.scripted_write_faults.lock().unwrap().push_back(MockMcpFault::HttpStatus(
        409,
        "conflict #1".into(),
    ));
    mcp_state.scripted_write_faults.lock().unwrap().push_back(MockMcpFault::HttpStatus(
        409,
        "conflict #2".into(),
    ));

    let _enq_b = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-409-breaker".into(),
            channel: "http".into(),
            source_message_id: "msg-409-breaker".into(),
            external_conversation_key: "conv-409".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "update records".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease_b = db.claim_next_primary_run("w3", 60).await.unwrap().unwrap();
    let base_ctx = ToolExecutionContext {
        run_id: lease_b.run_id,
        request_id: lease_b.request_id.clone(),
        conversation_id: lease_b.conversation_id,
        user_email: lease_b.user_email.clone(),
        authority: Authority::Employee,
        turn_index: 0,
        lease_owner: lease_b.lease_owner.clone(),
        lease_epoch: lease_b.lease_epoch,
        lease: Some(lease_b.clone()),
        confirmed_tokens: HashSet::new(),
        locked_arguments: HashMap::from([("context_handle".into(), json!("ctx_locked_b"))]),
        reserved_effect_claim_id: None,
    };

    // Call 1 & 2 hit HTTP 409 -> trips `breaker_state = 'suspended'`!
    let o1 = composite
        .execute_tool(
            &base_ctx,
            &ToolCallRequest {
                tool_call_id: "c409_1".into(),
                external_name: "erp_update_record".into(),
                arguments: json!({"record_id": "1", "value": "a"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert!(o1.is_error);
    let o2 = composite
        .execute_tool(
            &base_ctx,
            &ToolCallRequest {
                tool_call_id: "c409_2".into(),
                external_name: "erp_update_record".into(),
                arguments: json!({"record_id": "2", "value": "b"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert!(o2.is_error);
    let g_susp = db.get_credential_lane_guard("pack:erp").await.unwrap().unwrap();
    assert_eq!(g_susp.breaker_state, "suspended");
    let calls_before_blocked = mcp_state.calls.lock().unwrap().len();

    // Call 3 MUST be denied locally with ZERO upstream calls (no automatic half-open probe!)
    let o3 = composite
        .execute_tool(
            &base_ctx,
            &ToolCallRequest {
                tool_call_id: "c409_3".into(),
                external_name: "erp_update_record".into(),
                arguments: json!({"record_id": "3", "value": "c"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert_eq!(o3.status, "denied");
    assert_eq!(o3.output["code"], "credential_lane_suspended");
    assert_eq!(mcp_state.calls.lock().unwrap().len(), calls_before_blocked);

    // Operator explicitly clears suspended breaker!
    db.clear_credential_lane_guard_admin(&admin_scope, "pack:erp", "rotated credential")
        .await
        .unwrap();

    // Now consume remaining 2 units of daily cap (1 already consumed in Part A; daily_limit = 3):
    for rec_id in ["10", "11"] {
        let ok = composite
            .execute_tool(
                &base_ctx,
                &ToolCallRequest {
                    tool_call_id: format!("cap_{rec_id}"),
                    external_name: "erp_update_record".into(),
                    arguments: json!({"record_id": rec_id, "value": "ok"}),
                },
                CancellationToken::new(),
            )
            .await;
        assert_eq!(ok.status, "succeeded");
    }
    // 4th unit exceeds daily_limit_units=3 -> denied locally!
    let cap_hit = composite
        .execute_tool(
            &base_ctx,
            &ToolCallRequest {
                tool_call_id: "cap_over".into(),
                external_name: "erp_update_record".into(),
                arguments: json!({"record_id": "12", "value": "over"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert_eq!(cap_hit.status, "denied");
    assert_eq!(cap_hit.output["code"], "daily_mutation_cap_exceeded");

    // --- Part C: broker_passthrough mode imports sanitized receipts & skips double-gating! ---
    mcp_state.scripted_write_faults.lock().unwrap().push_back(MockMcpFault::Ok(json!({
        "ok": true,
        "delivery": { "delivery_id": "dlv_clean_42", "accepted_at": "2026-12-28T00:00:00Z" },
        "work_outcome": { "status": "fulfilled", "receipt_ids": ["wo_rcpt_1", "Bearer SECRET_SHOULD_SCRUB"] },
        "provider_mutation_count": 2,
        "outbound_message_count": 1
    })));
    let pt = composite
        .execute_tool(
            &base_ctx,
            &ToolCallRequest {
                tool_call_id: "pt_1".into(),
                external_name: "broker_update_record".into(),
                arguments: json!({"record_id": "BP-1", "value": "v"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert_eq!(pt.status, "succeeded");
    let pt_cid = pt.effect_claim_id.expect("passthrough claim recorded");
    let (pt_mode, pt_rcpt, pt_muts, pt_outb): (String, Option<String>, Option<i32>, Option<i32>) =
        sqlx::query_as(
            "SELECT ownership_mode, external_receipt_id, provider_mutation_count, outbound_message_count
             FROM effect_claims WHERE effect_claim_id = $1",
        )
        .bind(&pt_cid)
        .fetch_one(db.pool())
        .await
        .unwrap();
    assert_eq!(pt_mode, "broker_passthrough");
    assert_eq!(pt_rcpt.as_deref(), Some("dlv_clean_42"));
    assert_eq!(pt_muts, Some(2));
    assert_eq!(pt_outb, Some(1));
    assert!(!serde_json::to_string(&pt.output).unwrap().contains("SECRET_SHOULD_SCRUB"));

    db.complete_run_fenced(&lease_b, 1, "part b done", None, petunia_types::RequestStatus::Completed)
        .await
        .unwrap();

    // --- Part D: SentNoResponse + Cancel-vs-Reconciliation race (ReconciliationRequired WINS!)
    //     + Admin reconcile_claim_admin(ConfirmNotExecuted) releases held budget & allows clean retry! ---
    // Reset prior sub-test consumption so Part D can reserve 1 unit under the pack's configured daily limit.
    sqlx::query("UPDATE credential_lane_guards SET consumed_units = 0, reserved_units = 0 WHERE guard_key = 'pack:erp'")
        .execute(db.pool())
        .await
        .unwrap();

    let hang_gate = Arc::new(Notify::new());
    mcp_state
        .scripted_write_faults
        .lock()
        .unwrap()
        .push_back(MockMcpFault::HangUntilNotify(hang_gate.clone()));

    let (oai_url_d, _) = spawn_scripted_openai(vec![sse_openai_tool_calls(
        "r_d1",
        &[("tc_hang_w", "erp_update_record", json!({"record_id": "HANG-1", "value": "x"}))],
    )])
    .await;
    let mut prov_d = ProviderRegistry::new();
    prov_d.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        oai_url_d,
        reqwest::Client::new(),
        "k",
    )));
    let exec_d = Arc::new(RunExecutor::new(db.clone(), cfg.clone(), Arc::new(prov_d), composite.clone()));

    let enq_d = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-cancel-vs-reconcile".into(),
            channel: "http".into(),
            source_message_id: "msg-cancel-vs-reconcile".into(),
            external_conversation_key: "conv-cvr".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "update HANG-1".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease_d = db.claim_next_primary_run("w4", 60).await.unwrap().unwrap();
    let wakeup_d = Arc::new(Notify::new());
    let wakeup_d_c = wakeup_d.clone();
    let exec_d_c = exec_d.clone();

    let write_entered = mcp_state.on_write_entered.notified();
    tokio::pin!(write_entered);
    write_entered.as_mut().enable();

    let h_d = tokio::spawn(async move {
        exec_d_c
            .execute_claimed_run(lease_d, wakeup_d_c, CancellationToken::new())
            .await
    });

    // Wait until HTTP write has crossed the wire into the upstream server, then fire live CANCEL!
    tokio::time::timeout(Duration::from_secs(5), write_entered)
        .await
        .expect("upstream write must be in-flight");
    db.enqueue_signal(
        enq_d.run_id,
        enq_d.run_id,
        SignalType::Cancel,
        "alice@example.com",
        json!({}),
        None,
    )
    .await
    .unwrap();
    wakeup_d.notify_waiters();

    let d_outcome = tokio::time::timeout(Duration::from_secs(5), h_d)
        .await
        .expect("run must settle promptly")
        .unwrap()
        .unwrap();
    assert_eq!(
        d_outcome,
        ExecutionOutcome::ReconciliationRequired,
        "ReconciliationRequired MUST beat cancel once provider boundary was crossed!"
    );
    hang_gate.notify_waiters();

    // Reserved unit MUST remain HELD until operator reconciliation proves absence!
    let g_held = db.get_credential_lane_guard("pack:erp").await.unwrap().unwrap();
    assert_eq!(g_held.reserved_units, 1, "ambiguous write must keep reserved_units held");

    let amb_claim_id: String = sqlx::query_scalar(
        "SELECT effect_claim_id FROM effect_claims WHERE run_id = $1 AND status = 'reconciliation_required'",
    )
    .bind(enq_d.run_id)
    .fetch_one(db.pool())
    .await
    .unwrap();

    // Operator reconciles as ConfirmNotExecuted -> derives `(guard_key, reserved_units)` strictly
    // from DB (zero untrusted caller args!), releases held unit, AND re-queues run!
    db.reconcile_claim_admin(
        &admin_scope,
        &amb_claim_id,
        ReconciliationAction::ConfirmNotExecuted,
        None,
        "verified absence in ERP audit log",
        true,
    )
    .await
    .unwrap();
    let g_released = db.get_credential_lane_guard("pack:erp").await.unwrap().unwrap();
    assert_eq!(g_released.reserved_units, 0);

    // --- Part E: NotSent retry reuses the EXACT SAME effect_claim_id as Idempotency-Key
    //     on attempt_no = 2 AND releases reserved units on NotSent! ---
    let lease_e = db.claim_next_primary_run("w5", 60).await.unwrap().unwrap();
    assert_eq!(lease_e.run_id, enq_d.run_id);
    let prep1 = db
        .prepare_write_claim_fenced(
            &lease_e,
            petunia_db::PrepareWriteClaimInput {
                effect_key: "op:erp::notsent_retry:sha1",
                canonical_tool_id: "erp::notsent_retry",
                arguments_sha256: "sha1",
                effect_class: EffectClass::Write,
                ownership_mode: OwnershipMode::Engine,
                guard_key: Some("pack:erp"),
                daily_limit_units: Some(20),
                mutation_units: 2,
                confirmation_ttl_seconds: 900,
                confirmed_tokens: &HashSet::new(),
            },
        )
        .await
        .unwrap();
    let (ec_retry_id, att1, res1) = match prep1 {
        petunia_db::WriteClaimDecision::Dispatched {
            effect_claim_id,
            attempt_no,
            reserved_units,
        } => (effect_claim_id, attempt_no, reserved_units),
        other => panic!("expected Dispatched, got {other:?}"),
    };
    assert_eq!(att1, 1);
    assert_eq!(res1, 2);
    db.finalize_write_claim_fenced(
        &lease_e,
        petunia_db::FinalizeWriteClaimInput {
            effect_claim_id: &ec_retry_id,
            attempt_no: att1,
            outcome: petunia_db::ClaimAttemptOutcome::NotSent,
            guard_key: Some("pack:erp"),
            reserved_units: res1,
            actual_mutation_units: None,
            outbound_message_count: None,
            conflict_suspend_threshold: 2,
            conflict_window_seconds: 600,
            provider_request_id: None,
            receipt_ids: &[],
            safe_output: None,
            safe_error: Some(&json!({"code": "tcp_connect_refused"})),
        },
    )
    .await
    .unwrap();
    assert_eq!(
        db.get_credential_lane_guard("pack:erp")
            .await
            .unwrap()
            .unwrap()
            .reserved_units,
        0,
        "NotSent must release reserved_units"
    );
    let prep2 = db
        .prepare_write_claim_fenced(
            &lease_e,
            petunia_db::PrepareWriteClaimInput {
                effect_key: "op:erp::notsent_retry:sha1",
                canonical_tool_id: "erp::notsent_retry",
                arguments_sha256: "sha1",
                effect_class: EffectClass::Write,
                ownership_mode: OwnershipMode::Engine,
                guard_key: Some("pack:erp"),
                daily_limit_units: Some(20),
                mutation_units: 2,
                confirmation_ttl_seconds: 900,
                confirmed_tokens: &HashSet::new(),
            },
        )
        .await
        .unwrap();
    assert_eq!(
        prep2,
        petunia_db::WriteClaimDecision::Dispatched {
            effect_claim_id: ec_retry_id.clone(),
            attempt_no: 2,
            reserved_units: 2,
        },
        "NotSent retry MUST preserve exact effect_claim_id as Idempotency-Key on attempt_no=2"
    );
    let keys: Vec<String> = sqlx::query_scalar(
        "SELECT idempotency_key FROM effect_claim_attempts WHERE effect_claim_id = $1 ORDER BY attempt_no ASC",
    )
    .bind(&ec_retry_id)
    .fetch_all(db.pool())
    .await
    .unwrap();
    assert_eq!(keys, vec![ec_retry_id.clone(), ec_retry_id]);
}

#[tokio::test]
async fn test_p2_3_bounded_readonly_subagents_capability_wall_isolation_cancel_cascade_and_fail_closed_sandbox() {
    let db = setup_isolated_db().await;
    db.upsert_user("alice@example.com", Some("Alice"), Authority::Employee, UserStatus::Active, None)
        .await
        .unwrap();

    // Seed a company skill so child subagent can load it via `read_skill`!
    sqlx::query(
        "INSERT INTO company_skills (skill_id, slug, description, body_markdown, min_authority_rank, source, content_sha256)
         VALUES ($1, 'job_lookup', 'How to inspect jobs', '# Read job safely', 10, 'git_seed', 'sha1')",
    )
    .bind(Uuid::now_v7())
    .execute(db.pool())
    .await
    .unwrap();

    let (mcp_url, mcp_state) = spawn_mock_mcp_server("tok_sub").await;
    let reg = Arc::new(McpRegistry::new(McpRegistry::build_default_reqwest().unwrap()));
    reg.connect_pack(
        McpPackConfig {
            id: "erp".into(),
            url: mcp_url,
            bearer_token_env: None,
            ownership_mode: OwnershipMode::Engine,
            guard_key: None,
            daily_limit_units: None,
            conflict_suspend_threshold: 2,
            conflict_window_seconds: 600,
            timeout_seconds: 10,
            max_json_response_bytes: 16 * 1024 * 1024,
            locked_argument_keys: vec!["context_handle".into()],
            tool_overrides: BTreeMap::new(),
        },
        Some("tok_sub".into()),
    )
    .await
    .unwrap();

    let mock_sbx = Arc::new(MockSandboxBackend::new());
    let profile_alice = petunia_types::sandbox_profile_for_email("alice@example.com");
    mock_sbx
        .put_bytes(&profile_alice, "inputs/notes.txt", b"Quarterly metrics: 42")
        .await
        .unwrap();

    // Scripted OpenAI server routing parent vs child requests by system prompt content!
    let parent_turn = Arc::new(AtomicUsize::new(0));
    let child_a_turn = Arc::new(AtomicUsize::new(0));
    let captured_child_reqs = Arc::new(Mutex::new(Vec::<Value>::new()));

    let pt = parent_turn.clone();
    let cat = child_a_turn.clone();
    let ccr = captured_child_reqs.clone();
    let app = Router::new().route(
        "/responses",
        post(move |Json(body): Json<Value>| {
            let pt = pt.clone();
            let cat = cat.clone();
            let ccr = ccr.clone();
            async move {
                let s = body.to_string();
                let is_subagent = s.contains("read-only research subagent");
                if !is_subagent {
                    let n = pt.fetch_add(1, Ordering::SeqCst);
                    let sse = if n == 0 {
                        sse_openai_tool_calls(
                            "p_t0",
                            &[(
                                "call_del",
                                "delegate_read",
                                json!({
                                    "tasks": [
                                        { "label": "audit_files", "prompt": "Check notes & skill and try forbidden tools" },
                                        { "label": "failing_sibling", "prompt": "TRIGGER_PROVIDER_ERROR" }
                                    ]
                                }),
                            )],
                        )
                    } else {
                        sse_openai_text("p_t1", "Parent combined subagent findings.", 150)
                    };
                    return Response::builder()
                        .status(200)
                        .header(CONTENT_TYPE, "text/event-stream")
                        .body(Body::from(sse))
                        .unwrap();
                }

                ccr.lock().unwrap().push(body.clone());
                if s.contains("TRIGGER_PROVIDER_ERROR") {
                    return Response::builder()
                        .status(500)
                        .header(CONTENT_TYPE, "application/json")
                        .body(Body::from(r#"{"error":{"message":"simulated sibling error"}}"#))
                        .unwrap();
                }

                // Child A Turn 0: calls authorized read tools (`file_read`, `read_skill`, `erp_slow_read`)
                // AND attempts forbidden tools (`shell_exec`, `file_write`, `erp_update_record`, `delegate_read`)!
                let cn = cat.fetch_add(1, Ordering::SeqCst);
                let sse = if cn == 0 {
                    sse_openai_tool_calls(
                        "c_t0",
                        &[
                            ("cr1", "file_read", json!({"path": "inputs/notes.txt"})),
                            ("cr2", "read_skill", json!({"slug": "job_lookup"})),
                            ("cr3", "erp_slow_read", json!({"job_id": "J1"})),
                            ("cb1", "shell_exec", json!({"command": "id"})),
                            ("cb2", "file_write", json!({"path": "pwn.txt", "content": "x"})),
                            ("cb3", "erp_update_record", json!({"record_id": "1", "value": "pwn"})),
                            ("cb4", "delegate_read", json!({"tasks": [{"label":"nest","prompt":"hi"}]})),
                        ],
                    )
                } else {
                    sse_openai_text(
                        "c_t1",
                        &json!({
                            "summary": "Read notes (42) and skill; forbidden writes were denied.",
                            "findings": [{
                                "claim": "Quarterly metrics are 42",
                                "tool_call_ids": ["cr1"],
                                "source_refs": ["inputs/notes.txt"]
                            }]
                        })
                        .to_string(),
                        180,
                    )
                };
                Response::builder()
                    .status(200)
                    .header(CONTENT_TYPE, "text/event-stream")
                    .body(Body::from(sse))
                    .unwrap()
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let mut providers = ProviderRegistry::new();
    providers.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        format!("http://{addr}"),
        reqwest::Client::new(),
        "k",
    )));
    let providers = Arc::new(providers);
    let cfg = Arc::new(base_p2_config());
    let subagents = Arc::new(SubagentRunner::new(db.clone(), cfg.clone(), providers.clone()));
    let composite = Arc::new(CompositeToolExecutor::new(
        db.clone(),
        cfg.clone(),
        Some(mock_sbx.clone()),
        reg.clone(),
        Some(subagents),
    ));

    let enq = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-sub-1".into(),
            channel: "http".into(),
            source_message_id: "msg-sub-1".into(),
            external_conversation_key: "conv-sub-1".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "Research metrics via subagents".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease = db.claim_next_primary_run("w-sub", 60).await.unwrap().unwrap();
    let exec = RunExecutor::new(db.clone(), cfg.clone(), providers.clone(), composite.clone());
    assert_eq!(
        exec.execute_claimed_run(lease, Arc::new(Notify::new()), CancellationToken::new())
            .await
            .unwrap(),
        ExecutionOutcome::Completed
    );

    // 1. Verify forbidden tools were NEVER advertised to subagents AND NEVER executed!
    let child_reqs = captured_child_reqs.lock().unwrap().clone();
    assert!(child_reqs.len() >= 2);
    // Siblings share identical frozen read-only system prefix & prompt_cache_key!
    assert_eq!(child_reqs[0]["prompt_cache_key"], child_reqs[1]["prompt_cache_key"]);
    assert_eq!(child_reqs[0]["input"][0], child_reqs[1]["input"][0]);
    let advertised_names: Vec<String> = child_reqs[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_string())
        .collect();
    assert!(!advertised_names.contains(&"shell_exec".to_string()));
    assert!(!advertised_names.contains(&"file_write".to_string()));
    assert!(!advertised_names.contains(&"delegate_read".to_string()));
    assert!(!advertised_names.contains(&"erp_update_record".to_string()));
    assert!(advertised_names.contains(&"file_read".to_string()));
    assert!(advertised_names.contains(&"read_skill".to_string()));
    assert!(advertised_names.contains(&"erp_slow_read".to_string()));

    // Zero writes touched MockSandbox or MCP update_record!
    assert!(mock_sbx.get_bytes(&profile_alice, "pwn.txt").await.is_err());
    assert!(mcp_state
        .calls
        .lock()
        .unwrap()
        .iter()
        .all(|c| c.tool_name != "update_record"));

    // All 4 forbidden dispatch attempts recorded as `denied` in tool_calls!
    let denied_count: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM tool_calls tc JOIN runs r ON r.run_id = tc.run_id
         WHERE r.parent_run_id = $1 AND tc.status = 'denied'",
    )
    .bind(enq.run_id)
    .fetch_one(db.pool())
    .await
    .unwrap();
    assert_eq!(denied_count, 4);

    // 2. Child transcripts exist with run_kind='subagent' AND NEVER enter parent active window!
    assert!(db.count_subagent_transcripts_for_parent(enq.run_id).await.unwrap() >= 3);
    let alice_scope = UserScope::new("alice@example.com", Authority::Employee);
    let parent_window = db
        .load_active_primary_window(&alice_scope, enq.conversation_id)
        .await
        .unwrap();
    assert!(parent_window
        .rows
        .iter()
        .all(|r| r.run_kind == petunia_types::RunKind::Primary));

    // 3. Rolled-up `ai_usage` has `call_kind = 'subagent'` linked to `parent_run_id`!
    let (sub_toks, _sub_cost, _) = db.subagent_usage_totals_for_parent(enq.run_id).await.unwrap();
    assert!(sub_toks > 0, "subagent ai_usage must roll up under parent_run_id");

    // 4. Fail-closed sandbox check: when sandbox is None OR unavailable, shell_exec MUST fail closed!
    let no_sbx = CompositeToolExecutor::new(db.clone(), cfg.clone(), None, reg.clone(), None);
    let dummy_ctx = ToolExecutionContext {
        run_id: enq.run_id,
        request_id: "req-sub-1".into(),
        conversation_id: enq.conversation_id,
        user_email: "alice@example.com".into(),
        authority: Authority::Employee,
        turn_index: 0,
        lease_owner: "w".into(),
        lease_epoch: 1,
        lease: None,
        confirmed_tokens: HashSet::new(),
        locked_arguments: HashMap::new(),
        reserved_effect_claim_id: None,
    };
    let fail_closed = no_sbx
        .execute_tool(
            &dummy_ctx,
            &ToolCallRequest {
                tool_call_id: "fc_1".into(),
                external_name: BUILTIN_SHELL_EXEC.into(),
                arguments: json!({"command": "echo should_not_run_on_host"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert!(fail_closed.is_error);
    assert_eq!(fail_closed.output["code"], "sandbox_unavailable");

    mock_sbx.set_unavailable(true);
    let offline_out = composite
        .execute_tool(
            &dummy_ctx,
            &ToolCallRequest {
                tool_call_id: "fc_2".into(),
                external_name: BUILTIN_SHELL_EXEC.into(),
                arguments: json!({"command": "echo offline"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert!(offline_out.is_error);
    assert!(offline_out.output["error"]
        .as_str()
        .unwrap_or("")
        .contains("fail-closed"));

    // 5. Reject > max_children (6 tasks) AND verify parent cancel cascades immediately to stalling child!
    let stall_started = Arc::new(Notify::new());
    let ss_c = stall_started.clone();
    let stall_app = Router::new().route(
        "/responses",
        post(move |_body: Json<Value>| {
            let ss = ss_c.clone();
            async move {
                let (tx, rx) = tokio::sync::mpsc::channel::<Result<bytes::Bytes, std::io::Error>>(4);
                tokio::spawn(async move {
                    let _ = tx
                        .send(Ok(bytes::Bytes::from(
                            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"sub_stall\",\"model\":\"gpt-6.2-sol\"}}\n\n",
                        )))
                        .await;
                    ss.notify_waiters();
                    std::future::pending::<()>().await;
                });
                Response::builder()
                    .status(200)
                    .header(CONTENT_TYPE, "text/event-stream")
                    .body(Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx)))
                    .unwrap()
            }
        }),
    );
    let stall_l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let stall_addr = stall_l.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(stall_l, stall_app).await;
    });
    let mut stall_provs = ProviderRegistry::new();
    stall_provs.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        format!("http://{stall_addr}"),
        reqwest::Client::new(),
        "k",
    )));
    let stall_runner = Arc::new(SubagentRunner::new(
        db.clone(),
        cfg.clone(),
        Arc::new(stall_provs),
    ));
    let stall_comp = CompositeToolExecutor::new(
        db.clone(),
        cfg.clone(),
        Some(Arc::new(MockSandboxBackend::new())),
        reg.clone(),
        Some(stall_runner),
    );
    let enq_c = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-sub-cancel".into(),
            channel: "http".into(),
            source_message_id: "msg-sub-cancel".into(),
            external_conversation_key: "conv-sub-cancel".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "cancel subagent".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease_c = db.claim_next_primary_run("w-sub-c", 60).await.unwrap().unwrap();
    let c_ctx = ToolExecutionContext {
        run_id: lease_c.run_id,
        request_id: lease_c.request_id.clone(),
        conversation_id: lease_c.conversation_id,
        user_email: lease_c.user_email.clone(),
        authority: Authority::Employee,
        turn_index: 0,
        lease_owner: lease_c.lease_owner.clone(),
        lease_epoch: lease_c.lease_epoch,
        lease: Some(lease_c.clone()),
        confirmed_tokens: HashSet::new(),
        locked_arguments: HashMap::new(),
        reserved_effect_claim_id: None,
    };

    // Over-cap (>5 tasks) rejected!
    let too_many = stall_comp
        .execute_tool(
            &c_ctx,
            &ToolCallRequest {
                tool_call_id: "overcap".into(),
                external_name: "delegate_read".into(),
                arguments: json!({
                    "tasks": [
                        {"label":"1","prompt":"p"},
                        {"label":"2","prompt":"p"},
                        {"label":"3","prompt":"p"},
                        {"label":"4","prompt":"p"},
                        {"label":"5","prompt":"p"},
                        {"label":"6","prompt":"p"}
                    ]
                }),
            },
            CancellationToken::new(),
        )
        .await;
    assert!(too_many.is_error);

    // Parent cancellation cascades immediately into stalling child!
    let parent_cancel = CancellationToken::new();
    let child_started = stall_started.notified();
    tokio::pin!(child_started);
    child_started.as_mut().enable();
    let pc = parent_cancel.clone();
    let cancel_req = ToolCallRequest {
        tool_call_id: "cancel_sub".into(),
        external_name: "delegate_read".into(),
        arguments: json!({"tasks": [{"label":"staller","prompt":"hang"}]}),
    };
    let fan_fut = stall_comp.execute_tool(&c_ctx, &cancel_req, pc);
    let cancel_driver = async {
        tokio::time::timeout(Duration::from_secs(5), child_started)
            .await
            .expect("child subagent must start streaming");
        parent_cancel.cancel();
    };
    let (fan_out, ()) = tokio::join!(fan_fut, cancel_driver);
    assert_eq!(fan_out.output["results"][0]["status"], "cancelled");
    let child_db_status: String =
        sqlx::query_scalar("SELECT status FROM runs WHERE parent_run_id = $1 AND run_kind = 'subagent'")
            .bind(enq_c.run_id)
            .fetch_one(db.pool())
            .await
            .unwrap();
    assert_eq!(child_db_status, "cancelled");
}

#[tokio::test]
async fn test_p2_4_round2_hardening_regressions() {
    let db = setup_isolated_db().await;
    db.upsert_user("alice@example.com", Some("Alice"), Authority::Employee, UserStatus::Active, None)
        .await
        .unwrap();
    db.upsert_user("admin@example.com", Some("Admin"), Authority::Admin, UserStatus::Active, None)
        .await
        .unwrap();
    let admin_scope = AdminScope::try_new("admin@example.com", Authority::Admin).unwrap();

    let (mcp_url, mcp_state) = spawn_mock_mcp_server("tok_r2").await;
    let reg = Arc::new(McpRegistry::new(McpRegistry::build_default_reqwest().unwrap()));
    reg.connect_pack(
        McpPackConfig {
            id: "erp".into(),
            url: mcp_url.clone(),
            bearer_token_env: None,
            ownership_mode: OwnershipMode::Engine,
            guard_key: Some("pack:erp".into()),
            daily_limit_units: Some(10),
            conflict_suspend_threshold: 2,
            conflict_window_seconds: 600,
            timeout_seconds: 5,
            max_json_response_bytes: 16 * 1024 * 1024,
            locked_argument_keys: vec!["context_handle".into()],
            tool_overrides: BTreeMap::new(),
        },
        Some("tok_r2".into()),
    )
    .await
    .unwrap();

    // 1. P0-3 Fail-closed missing required locked argument BEFORE crossing wire!
    let calls_before_missing = mcp_state.calls.lock().unwrap().len();
    let missing_err = reg
        .call_tool(
            McpCallRequest {
                external_name: "erp_update_record".into(),
                user_email: "alice@example.com".into(),
                arguments: json!({"record_id": "M1", "value": "v"}),
                idempotency_key: Some("ec_missing_locked".into()),
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await;
    assert!(matches!(
        missing_err,
        Err(petunia_mcp::McpError::MissingLockedArgument { .. })
    ));
    assert_eq!(mcp_state.calls.lock().unwrap().len(), calls_before_missing);

    // 2. P0-3 Real `RunExecutor` mints opaque `context_handle`, binds SHA-256 to `runs`,
    //    injects it into upstream MCP calls, AND scrubs echoed `seen_handle` from ALL DB sinks!
    let cfg = Arc::new(base_p2_config());
    let mock_sbx = Arc::new(MockSandboxBackend::new());
    let composite = Arc::new(CompositeToolExecutor::new(
        db.clone(),
        cfg.clone(),
        Some(mock_sbx.clone()),
        reg.clone(),
        None,
    ));

    let (oai_url, _) = spawn_scripted_openai(vec![
        sse_openai_tool_calls(
            "r_ctx1",
            &[
                // Two calls with DIFFERENT forged `context_handle` values MUST hash identically
                // after stripping locked keys -> 2nd call hits idempotent `AlreadyCompleted`!
                (
                    "tc_ctx_1",
                    "erp_update_record",
                    json!({"record_id": "CTX-1", "value": "v1", "context_handle": "FORGED_A"}),
                ),
                (
                    "tc_ctx_2",
                    "erp_update_record",
                    json!({"record_id": "CTX-1", "value": "v1", "context_handle": "FORGED_B"}),
                ),
            ],
        ),
        sse_openai_text("r_ctx2", "Updated CTX-1 once.", 100),
    ])
    .await;
    let mut prov = ProviderRegistry::new();
    prov.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        oai_url,
        reqwest::Client::new(),
        "k",
    )));
    let exec = RunExecutor::new(db.clone(), cfg.clone(), Arc::new(prov), composite.clone());
    let enq = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-ctx-handle-test".into(),
            channel: "http".into(),
            source_message_id: "msg-ctx-handle-test".into(),
            external_conversation_key: "conv-ctx-handle".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "update CTX-1".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease = db.claim_next_primary_run("w-ctx", 60).await.unwrap().unwrap();
    assert_eq!(
        exec.execute_claimed_run(lease, Arc::new(Notify::new()), CancellationToken::new())
            .await
            .unwrap(),
        ExecutionOutcome::Completed
    );

    let (seen_handle, call_count) = {
        let calls = mcp_state.calls.lock().unwrap();
        (
            calls[0].seen_context_handle.clone().expect("RunExecutor must inject context_handle"),
            calls.len(),
        )
    };
    assert_eq!(
        call_count, 1,
        "identical logical writes with different forged locked keys MUST deduplicate to 1 upstream call"
    );
    assert!(seen_handle.starts_with("petunia_ctx_"));
    let db_sha: Option<String> = sqlx::query_scalar(
        "SELECT opaque_context_handle_sha256 FROM runs WHERE run_id = $1",
    )
    .bind(enq.run_id)
    .fetch_one(db.pool())
    .await
    .unwrap();
    assert_eq!(
        db_sha.as_deref(),
        Some(petunia_types::sha256_hex(seen_handle.as_bytes()).as_str())
    );
    // Verify ZERO raw `seen_handle` leaked into `effect_claims`, `tool_calls`, OR `transcripts`!
    let claim_out: String = sqlx::query_scalar(
        "SELECT COALESCE(safe_output::text, '') FROM effect_claims WHERE run_id = $1",
    )
    .bind(enq.run_id)
    .fetch_one(db.pool())
    .await
    .unwrap();
    assert!(!claim_out.contains(&seen_handle), "raw context_handle leaked into effect_claims");
    let tc_outs: Vec<String> = sqlx::query_scalar(
        "SELECT COALESCE(safe_output::text, '') FROM tool_calls WHERE run_id = $1",
    )
    .bind(enq.run_id)
    .fetch_all(db.pool())
    .await
    .unwrap();
    for s in tc_outs {
        assert!(!s.contains(&seen_handle), "raw context_handle leaked into tool_calls");
    }
    let tr_rows: Vec<String> = sqlx::query_scalar(
        "SELECT content::text FROM transcripts WHERE run_id = $1",
    )
    .bind(enq.run_id)
    .fetch_all(db.pool())
    .await
    .unwrap();
    for s in tr_rows {
        assert!(!s.contains(&seen_handle), "raw context_handle leaked into transcripts");
    }

    // 3. P0-1 Dropped mid-stream SSE on a write -> MUST park `reconciliation_required`,
    //    keep `reserved_units = 1` HELD, and refuse auto-replay!
    mcp_state
        .scripted_write_faults
        .lock()
        .unwrap()
        .push_back(MockMcpFault::DropSseStream);
    let enq_sse = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-sse-drop".into(),
            channel: "http".into(),
            source_message_id: "msg-sse-drop".into(),
            external_conversation_key: "conv-sse-drop".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "update SSE-DROP".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease_sse = db.claim_next_primary_run("w-sse", 60).await.unwrap().unwrap();
    let sse_ctx = ToolExecutionContext {
        run_id: lease_sse.run_id,
        request_id: lease_sse.request_id.clone(),
        conversation_id: lease_sse.conversation_id,
        user_email: lease_sse.user_email.clone(),
        authority: Authority::Employee,
        turn_index: 0,
        lease_owner: lease_sse.lease_owner.clone(),
        lease_epoch: lease_sse.lease_epoch,
        lease: Some(lease_sse.clone()),
        confirmed_tokens: HashSet::new(),
        locked_arguments: HashMap::from([("context_handle".into(), json!("petunia_ctx_sse_drop_test_0001"))]),
        reserved_effect_claim_id: None,
    };
    let sse_out = composite
        .execute_tool(
            &sse_ctx,
            &ToolCallRequest {
                tool_call_id: "tc_sse_drop".into(),
                external_name: "erp_update_record".into(),
                arguments: json!({"record_id": "SSE-1", "value": "x"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert_eq!(sse_out.status, "reconciliation_required");
    assert_eq!(
        sse_out.park_run_status,
        Some(petunia_types::RunStatus::ReconciliationRequired)
    );
    let g_after_sse = db.get_credential_lane_guard("pack:erp").await.unwrap().unwrap();
    assert_eq!(
        g_after_sse.reserved_units, 1,
        "dropped SSE write MUST hold reserved_units until admin reconciliation"
    );

    // 4. P1-2 Daily rollover MUST preserve unresolved `reserved_units = 1`!
    sqlx::query(
        "UPDATE credential_lane_guards SET budget_day = CURRENT_DATE - 1 WHERE guard_key = 'pack:erp'",
    )
    .execute(db.pool())
    .await
    .unwrap();
    // Reconcile the dropped SSE claim cleanly (testing DB-derived settlement too!), then check rollover.
    let sse_cid = sse_out.effect_claim_id.unwrap();
    db.reconcile_claim_admin(
        &admin_scope,
        &sse_cid,
        ReconciliationAction::ConfirmNotExecuted,
        None,
        "confirmed SSE drop did not commit upstream",
        false,
    )
    .await
    .unwrap();
    assert_eq!(
        db.get_credential_lane_guard("pack:erp").await.unwrap().unwrap().reserved_units,
        0
    );

    // Simulate an unresolved reservation crossing midnight:
    sqlx::query(
        "UPDATE credential_lane_guards SET reserved_units = 2, consumed_units = 5, budget_day = CURRENT_DATE - 1 WHERE guard_key = 'pack:erp'",
    )
    .execute(db.pool())
    .await
    .unwrap();
    let rollover_ok = composite
        .execute_tool(
            &sse_ctx,
            &ToolCallRequest {
                tool_call_id: "tc_rollover".into(),
                external_name: "erp_update_record".into(),
                arguments: json!({"record_id": "ROLL-1", "value": "v"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert_eq!(rollover_ok.status, "succeeded");
    let g_roll = db.get_credential_lane_guard("pack:erp").await.unwrap().unwrap();
    assert_eq!(
        g_roll.reserved_units, 2,
        "daily rollover MUST reset consumed_units while preserving unresolved reserved_units"
    );
    assert_eq!(g_roll.consumed_units, 1);

    // 5. P1-3 Irreversible `NotSent` retry reuses exact `effect_claim_id` (ZERO 23505!)
    //    AND `boundary_crossed_at` stays NULL on `not_sent`!
    let irrev_key = "op:erp::delete_record:sha_irrev_retry";
    let d1 = db
        .prepare_write_claim_fenced(
            &lease_sse,
            petunia_db::PrepareWriteClaimInput {
                effect_key: irrev_key,
                canonical_tool_id: "erp::delete_record",
                arguments_sha256: "sha_irrev_retry",
                effect_class: EffectClass::Irreversible,
                ownership_mode: OwnershipMode::Engine,
                guard_key: Some("pack:erp"),
                daily_limit_units: Some(10),
                mutation_units: 1,
                confirmation_ttl_seconds: 900,
                confirmed_tokens: &HashSet::new(),
            },
        )
        .await
        .unwrap();
    let (irrev_cid, irrev_tok) = match d1 {
        petunia_db::WriteClaimDecision::NeedsConfirmation {
            effect_claim_id,
            challenge,
        } => (effect_claim_id, challenge.token),
        other => panic!("expected NeedsConfirmation, got {other:?}"),
    };
    let tok_set = HashSet::from([irrev_tok]);
    let d2 = db
        .prepare_write_claim_fenced(
            &lease_sse,
            petunia_db::PrepareWriteClaimInput {
                effect_key: irrev_key,
                canonical_tool_id: "erp::delete_record",
                arguments_sha256: "sha_irrev_retry",
                effect_class: EffectClass::Irreversible,
                ownership_mode: OwnershipMode::Engine,
                guard_key: Some("pack:erp"),
                daily_limit_units: Some(10),
                mutation_units: 1,
                confirmation_ttl_seconds: 900,
                confirmed_tokens: &tok_set,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        d2,
        petunia_db::WriteClaimDecision::Dispatched {
            effect_claim_id: irrev_cid.clone(),
            attempt_no: 1,
            reserved_units: 1,
        }
    );
    db.finalize_write_claim_fenced(
        &lease_sse,
        petunia_db::FinalizeWriteClaimInput {
            effect_claim_id: &irrev_cid,
            attempt_no: 1,
            outcome: petunia_db::ClaimAttemptOutcome::NotSent,
            guard_key: Some("pack:erp"),
            reserved_units: 1,
            actual_mutation_units: None,
            outbound_message_count: None,
            conflict_suspend_threshold: 2,
            conflict_window_seconds: 600,
            provider_request_id: None,
            receipt_ids: &[],
            safe_output: None,
            safe_error: Some(&json!({"code": "connect_refused"})),
        },
    )
    .await
    .unwrap();
    let crossed_at_not_sent: Option<time::OffsetDateTime> = sqlx::query_scalar(
        "SELECT boundary_crossed_at FROM effect_claim_attempts WHERE effect_claim_id = $1 AND attempt_no = 1",
    )
    .bind(&irrev_cid)
    .fetch_one(db.pool())
    .await
    .unwrap();
    assert!(
        crossed_at_not_sent.is_none(),
        "not_sent attempt must keep boundary_crossed_at = NULL"
    );
    // Retry confirmed irreversible claim -> MUST update in place on attempt_no=2 (NO 23505!)
    let d3 = db
        .prepare_write_claim_fenced(
            &lease_sse,
            petunia_db::PrepareWriteClaimInput {
                effect_key: irrev_key,
                canonical_tool_id: "erp::delete_record",
                arguments_sha256: "sha_irrev_retry",
                effect_class: EffectClass::Irreversible,
                ownership_mode: OwnershipMode::Engine,
                guard_key: Some("pack:erp"),
                daily_limit_units: Some(10),
                mutation_units: 1,
                confirmation_ttl_seconds: 900,
                confirmed_tokens: &tok_set,
            },
        )
        .await
        .unwrap();
    assert_eq!(
        d3,
        petunia_db::WriteClaimDecision::Dispatched {
            effect_claim_id: irrev_cid.clone(),
            attempt_no: 2,
            reserved_units: 1,
        }
    );
    db.finalize_write_claim_fenced(
        &lease_sse,
        petunia_db::FinalizeWriteClaimInput {
            effect_claim_id: &irrev_cid,
            attempt_no: 2,
            outcome: petunia_db::ClaimAttemptOutcome::RespondedSuccess,
            guard_key: Some("pack:erp"),
            reserved_units: 1,
            actual_mutation_units: Some(1),
            outbound_message_count: None,
            conflict_suspend_threshold: 2,
            conflict_window_seconds: 600,
            provider_request_id: None,
            receipt_ids: &["rcpt_irrev_2".to_string()],
            safe_output: Some(&json!({"ok": true})),
            safe_error: None,
        },
    )
    .await
    .unwrap();

    // 6. P1-2 HTTP 404 disabled-account refusal trips `suspended` + disabled admin rejected in SQL!
    mcp_state
        .scripted_write_faults
        .lock()
        .unwrap()
        .push_back(MockMcpFault::HttpStatus(404, "account disabled upstream".into()));
    let dis_404 = composite
        .execute_tool(
            &sse_ctx,
            &ToolCallRequest {
                tool_call_id: "tc_404_dis".into(),
                external_name: "erp_update_record".into(),
                arguments: json!({"record_id": "D404", "value": "v"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert!(dis_404.is_error);
    assert_eq!(
        db.get_credential_lane_guard("pack:erp").await.unwrap().unwrap().breaker_state,
        "suspended"
    );
    db.set_user_status("admin@example.com", UserStatus::Disabled)
        .await
        .unwrap();
    assert!(matches!(
        db.clear_credential_lane_guard_admin(&admin_scope, "pack:erp", "disabled admin try")
            .await,
        Err(petunia_db::DbError::Forbidden(_))
    ));
    db.set_user_status("admin@example.com", UserStatus::Active)
        .await
        .unwrap();

    // 7. P0-4 `file_list` & `file_read` block `.tokens` / `.tmp` AND prefix `./` before `find -P`!
    let tok_list = composite
        .execute_tool(
            &sse_ctx,
            &ToolCallRequest {
                tool_call_id: "fl_tok".into(),
                external_name: "file_list".into(),
                arguments: json!({"subdir": ".tokens"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert_eq!(tok_list.status, "denied");
    let tok_read = composite
        .execute_tool(
            &sse_ctx,
            &ToolCallRequest {
                tool_call_id: "fr_tok".into(),
                external_name: "file_read".into(),
                arguments: json!({"path": ".tokens/secret.jwt"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert_eq!(tok_read.status, "denied");
    let dash_list = composite
        .execute_tool(
            &sse_ctx,
            &ToolCallRequest {
                tool_call_id: "fl_dash".into(),
                external_name: "file_list".into(),
                arguments: json!({"subdir": "-delete"}),
            },
            CancellationToken::new(),
        )
        .await;
    let recorded_cmds = mock_sbx.recorded_commands();
    assert!(
        recorded_cmds
            .iter()
            .any(|(_, c)| c.contains("O_NOFOLLOW") && c.ends_with(" '-delete'")),
        "file_list MUST use O_NOFOLLOW Python walker passing subdir as argv[1] (recorded: {recorded_cmds:?})"
    );
    let _ = dash_list;

    // 8. P1-1 `DbProfileKeyProvider`: generates, AES-256-GCM encrypts into Postgres, decrypts,
    //    and rejects disabled users fail-closed!
    let key_prov = petunia_engine::DbProfileKeyProvider::new(
        db.clone(),
        "test-master-encryption-secret-32-bytes".into(),
    )
    .unwrap();
    let alice_prof = petunia_types::sandbox_profile_for_email("alice@example.com");
    let k1 = petunia_sandbox::ProfileKeyProvider::private_key_for_profile(&key_prov, &alice_prof)
        .await
        .unwrap();
    let k2 = petunia_sandbox::ProfileKeyProvider::private_key_for_profile(&key_prov, &alice_prof)
        .await
        .unwrap();
    assert_eq!(k1.public_key().to_openssh().unwrap(), k2.public_key().to_openssh().unwrap());
    db.set_user_status("alice@example.com", UserStatus::Disabled)
        .await
        .unwrap();
    assert!(
        petunia_sandbox::ProfileKeyProvider::private_key_for_profile(&key_prov, &alice_prof)
            .await
            .is_err(),
        "DbProfileKeyProvider must reject disabled users fail-closed"
    );

    // 9. P1-8 Cross-pack underscore short-name collision defense!
    let reg_col = McpRegistry::new(McpRegistry::build_default_reqwest().unwrap());
    let base_pack = |id: &str| McpPackConfig {
        id: id.into(),
        url: mcp_url.clone(),
        bearer_token_env: None,
        ownership_mode: OwnershipMode::Engine,
        guard_key: None,
        daily_limit_units: None,
        conflict_suspend_threshold: 2,
        conflict_window_seconds: 600,
        timeout_seconds: 5,
        max_json_response_bytes: 16 * 1024 * 1024,
        locked_argument_keys: Vec::new(),
        tool_overrides: BTreeMap::new(),
    };
    reg_col
        .connect_pack(base_pack("alpha"), Some("tok_r2".into()))
        .await
        .unwrap();
    reg_col
        .connect_pack(base_pack("alpha_beta"), Some("tok_r2".into()))
        .await
        .unwrap();
    let all_col_tools = reg_col.list_tools_for_authority(Authority::Employee).await;
    assert_eq!(all_col_tools.len(), 10, "both packs must coexist with zero silent overwrites");
    let _ = enq_sse;
}

#[tokio::test]
async fn test_p2_5_round3_final_regressions() {
    let db = setup_isolated_db().await;
    db.upsert_user("alice@example.com", Some("Alice"), Authority::Employee, UserStatus::Active, None)
        .await
        .unwrap();
    db.upsert_user("admin@example.com", Some("Admin"), Authority::Admin, UserStatus::Active, None)
        .await
        .unwrap();
    let admin_scope = AdminScope::try_new("admin@example.com", Authority::Admin).unwrap();
    let alice_scope = UserScope::new("alice@example.com", Authority::Employee);

    // 1. P0-2 Strict entire-message confirmation parser: rejects `~~~`, indented code,
    //    nested fences, prose+line, and quotes; accepts ONLY clean standalone `CONFIRM <64hex>`.
    let sample_tok = "a".repeat(64);
    assert!(petunia_db::extract_confirmation_tokens(&format!("~~~\nCONFIRM {sample_tok}\n~~~")).is_empty());
    assert!(petunia_db::extract_confirmation_tokens(&format!("    CONFIRM {sample_tok}")).is_empty());
    assert!(petunia_db::extract_confirmation_tokens(&format!("\tCONFIRM {sample_tok}")).is_empty());
    assert!(petunia_db::extract_confirmation_tokens(&format!("Example:\nCONFIRM {sample_tok}")).is_empty());
    assert!(petunia_db::extract_confirmation_tokens(&format!("> CONFIRM {sample_tok}")).is_empty());
    assert!(petunia_db::extract_confirmation_tokens(&format!("CONFIRM {sample_tok}")).contains(&sample_tok));
    assert!(petunia_db::extract_confirmation_tokens(&format!("CONFIRM {sample_tok}.")).contains(&sample_tok));

    // 2. P0-3a Object-KEY secret scrubbing (raw handle used as nested JSON key!)
    let fake_handle = "petunia_ctx_0123456789abcdef0123456789abcdef0123456789abcdef01234567";
    let key_echo = json!({ "nested": { fake_handle: "leaked_under_key" } });
    let scrubbed = petunia_types::sanitize_safe_output_with_secrets(&key_echo, &[fake_handle]);
    assert!(
        !scrubbed.to_string().contains(fake_handle),
        "raw context_handle MUST be scrubbed even when echoed as a JSON object key: {scrubbed}"
    );

    // 3. P0-3b `broker_passthrough` auto-locks `context_handle` EVEN WITH empty config `locked_argument_keys`!
    let (mcp_url, mcp_state) = spawn_mock_mcp_server("tok_r3").await;
    let reg = Arc::new(McpRegistry::new(McpRegistry::build_default_reqwest().unwrap()));
    reg.connect_pack(
        McpPackConfig {
            id: "broker".into(),
            url: mcp_url.clone(),
            bearer_token_env: None,
            ownership_mode: OwnershipMode::BrokerPassthrough,
            guard_key: None,
            daily_limit_units: None,
            conflict_suspend_threshold: 2,
            conflict_window_seconds: 600,
            timeout_seconds: 5,
            max_json_response_bytes: 16 * 1024 * 1024,
            // Explicitly empty in config -> broker_passthrough MUST auto-lock `context_handle`!
            locked_argument_keys: Vec::new(),
            tool_overrides: BTreeMap::new(),
        },
        Some("tok_r3".into()),
    )
    .await
    .unwrap();
    let broker_tool = reg.get_tool("broker_update_record").await.unwrap();
    assert!(
        broker_tool.model_input_schema["properties"]
            .get("context_handle")
            .is_none(),
        "broker_passthrough must auto-strip context_handle from schema even when config leaves locked_argument_keys empty"
    );
    let forged_res = reg
        .call_tool(
            McpCallRequest {
                external_name: "broker_update_record".into(),
                user_email: "alice@example.com".into(),
                arguments: json!({"record_id": "B1", "value": "v", "context_handle": "MODEL_FORGED"}),
                idempotency_key: Some("ec_bp_r3".into()),
                locked_arguments: HashMap::from([("context_handle".into(), json!(fake_handle))]),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(!forged_res.is_error);
    assert_eq!(
        mcp_state.calls.lock().unwrap().last().unwrap().seen_context_handle.as_deref(),
        Some(fake_handle),
        "broker_passthrough MUST overwrite model-forged context_handle with server-locked handle"
    );

    // Also connect an `engine` pack with a FinalReply tool + daily_limit_units = 1 for tests 4, 5, 6!
    let mut erp_overrides = BTreeMap::new();
    erp_overrides.insert(
        "delete_record".to_string(),
        McpToolPolicyOverride {
            effect_class: Some(EffectClass::FinalReply),
            min_authority: Some(Authority::Employee),
            read_cache_ttl_seconds: None,
            mutation_units: Some(1),
            confirmation_ttl_seconds: None,
        },
    );
    reg.connect_pack(
        McpPackConfig {
            id: "erp".into(),
            url: mcp_url.clone(),
            bearer_token_env: None,
            ownership_mode: OwnershipMode::Engine,
            guard_key: Some("pack:erp_r3".into()),
            daily_limit_units: Some(1),
            conflict_suspend_threshold: 2,
            conflict_window_seconds: 600,
            timeout_seconds: 5,
            max_json_response_bytes: 16 * 1024 * 1024,
            locked_argument_keys: vec!["context_handle".into()],
            tool_overrides: erp_overrides,
        },
        Some("tok_r3".into()),
    )
    .await
    .unwrap();

    // 4. P1-2a Midnight settlement preserves Day 2 consumption against daily_limit_units = 1!
    let enq = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-r3-midnight".into(),
            channel: "http".into(),
            source_message_id: "msg-r3-midnight".into(),
            external_conversation_key: "conv-r3-midnight".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "midnight".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease = db.claim_next_primary_run("w-r3", 60).await.unwrap().unwrap();
    let prep_mid = db
        .prepare_write_claim_fenced(
            &lease,
            petunia_db::PrepareWriteClaimInput {
                effect_key: "op:erp::update_record:mid1",
                canonical_tool_id: "erp::update_record",
                arguments_sha256: "mid1",
                effect_class: EffectClass::Write,
                ownership_mode: OwnershipMode::Engine,
                guard_key: Some("pack:erp_r3"),
                daily_limit_units: Some(1),
                mutation_units: 1,
                confirmation_ttl_seconds: 900,
                confirmed_tokens: &HashSet::new(),
            },
        )
        .await
        .unwrap();
    let (mid_cid, mid_att) = match prep_mid {
        petunia_db::WriteClaimDecision::Dispatched {
            effect_claim_id,
            attempt_no,
            ..
        } => (effect_claim_id, attempt_no),
        other => panic!("expected Dispatched, got {other:?}"),
    };
    // Verify attempt phase is 'dispatching' per SPEC §6.3!
    let att_phase: String = sqlx::query_scalar(
        "SELECT phase FROM effect_claim_attempts WHERE effect_claim_id = $1 AND attempt_no = $2",
    )
    .bind(&mid_cid)
    .bind(mid_att)
    .fetch_one(db.pool())
    .await
    .unwrap();
    assert_eq!(att_phase, "dispatching");

    // Simulate midnight passing BEFORE settlement!
    sqlx::query(
        "UPDATE credential_lane_guards SET budget_day = CURRENT_DATE - 1 WHERE guard_key = 'pack:erp_r3'",
    )
    .execute(db.pool())
    .await
    .unwrap();
    db.finalize_write_claim_fenced(
        &lease,
        petunia_db::FinalizeWriteClaimInput {
            effect_claim_id: &mid_cid,
            attempt_no: mid_att,
            outcome: petunia_db::ClaimAttemptOutcome::RespondedSuccess,
            guard_key: Some("pack:erp_r3"),
            reserved_units: 1,
            actual_mutation_units: Some(1),
            outbound_message_count: None,
            conflict_suspend_threshold: 2,
            conflict_window_seconds: 600,
            provider_request_id: None,
            receipt_ids: &["rcpt_mid_1".into()],
            safe_output: Some(&json!({"ok": true})),
            safe_error: None,
        },
    )
    .await
    .unwrap();
    // Next Day 2 reservation MUST see consumed_units=1 == daily_limit_units=1 -> DailyCapExceeded!
    let cap_next = db
        .prepare_write_claim_fenced(
            &lease,
            petunia_db::PrepareWriteClaimInput {
                effect_key: "op:erp::update_record:mid2",
                canonical_tool_id: "erp::update_record",
                arguments_sha256: "mid2",
                effect_class: EffectClass::Write,
                ownership_mode: OwnershipMode::Engine,
                guard_key: Some("pack:erp_r3"),
                daily_limit_units: Some(1),
                mutation_units: 1,
                confirmation_ttl_seconds: 900,
                confirmed_tokens: &HashSet::new(),
            },
        )
        .await
        .unwrap();
    assert!(
        matches!(cap_next, petunia_db::WriteClaimDecision::DailyCapExceeded { .. }),
        "midnight settlement must charge today's daily cap (got {cap_next:?})"
    );

    // 5. P1-2b `reconcile_claim_admin(ConfirmCompleted)` clears stale timeout error & returns receipt on replay!
    sqlx::query(
        "UPDATE credential_lane_guards SET consumed_units = 0, reserved_units = 0 WHERE guard_key = 'pack:erp_r3'",
    )
    .execute(db.pool())
    .await
    .unwrap();
    let cfg = Arc::new(base_p2_config());
    let composite = Arc::new(CompositeToolExecutor::new(
        db.clone(),
        cfg.clone(),
        Some(Arc::new(MockSandboxBackend::new())),
        reg.clone(),
        None,
    ));
    let r3_ctx = ToolExecutionContext {
        run_id: lease.run_id,
        request_id: lease.request_id.clone(),
        conversation_id: lease.conversation_id,
        user_email: lease.user_email.clone(),
        authority: Authority::Employee,
        turn_index: 0,
        lease_owner: lease.lease_owner.clone(),
        lease_epoch: lease.lease_epoch,
        lease: Some(lease.clone()),
        confirmed_tokens: HashSet::new(),
        locked_arguments: HashMap::from([("context_handle".into(), json!(fake_handle))]),
        reserved_effect_claim_id: None,
    };
    mcp_state
        .scripted_write_faults
        .lock()
        .unwrap()
        .push_back(MockMcpFault::DropSseStream);
    let dropped = composite
        .execute_tool(
            &r3_ctx,
            &ToolCallRequest {
                tool_call_id: "tc_rec_replay".into(),
                external_name: "erp_update_record".into(),
                arguments: json!({"record_id": "REC-COMP-1", "value": "v"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert_eq!(dropped.status, "reconciliation_required");
    let rec_cid = dropped.effect_claim_id.unwrap();

    // Verify peer ambiguous claim blocks FinalReply reservation!
    let fr_blocked = db
        .reserve_final_reply_claim_guarded_fenced(
            &lease,
            0,
            Authority::Employee.rank(),
            "final_reply:req-r3-midnight:erp::delete_record:fr1",
            "erp::delete_record",
            "fr1",
            OwnershipMode::Engine,
            None,
        )
        .await
        .unwrap();
    assert!(
        matches!(
            fr_blocked.0,
            petunia_db::FinalReplyReservation::AmbiguousExisting { .. }
        ),
        "peer ambiguous claim MUST block FinalReply reservation"
    );

    db.reconcile_claim_admin(
        &admin_scope,
        &rec_cid,
        ReconciliationAction::ConfirmCompleted,
        Some("rcpt_verified_99"),
        "verified committed in ERP audit log",
        false,
    )
    .await
    .unwrap();
    let replayed = composite
        .execute_tool(
            &r3_ctx,
            &ToolCallRequest {
                tool_call_id: "tc_rec_replay_2".into(),
                external_name: "erp_update_record".into(),
                arguments: json!({"record_id": "REC-COMP-1", "value": "v"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert_eq!(replayed.status, "succeeded");
    assert_eq!(replayed.output["receipt_id"], "rcpt_verified_99");
    assert_eq!(replayed.output["reconciled"], true);
    assert!(replayed.output.get("error").is_none());

    // 6. P1-4 `FinalReply` with `partial_failure: true` & `provider_mutation_count: 3` parks
    //    `reconciliation_required` and keeps reservation held; after `confirm_not_executed`,
    //    a fresh FinalReply retry is permitted!
    sqlx::query(
        "UPDATE credential_lane_guards SET consumed_units = 0, reserved_units = 0 WHERE guard_key = 'pack:erp_r3'",
    )
    .execute(db.pool())
    .await
    .unwrap();
    db.complete_run_fenced(&lease, 1, "done", None, petunia_types::RequestStatus::Completed)
        .await
        .unwrap();
    let enq_fr = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-r3-fr-partial".into(),
            channel: "http".into(),
            source_message_id: "msg-r3-fr-partial".into(),
            external_conversation_key: "conv-r3-fr-partial".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "send final reply".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease_fr = db.claim_next_primary_run("w-fr", 60).await.unwrap().unwrap();
    mcp_state
        .scripted_write_faults
        .lock()
        .unwrap()
        .push_back(MockMcpFault::Ok(json!({
            "ok": true,
            "partial_failure": true,
            "provider_mutation_count": 3,
            "outbound_message_count": 1
        })));
    let (oai_fr_url, _) = spawn_scripted_openai(vec![
        sse_openai_tool_calls(
            "r_fr1",
            &[("tc_fr1", "erp_delete_record", json!({"record_id": "FR-1"}))],
        ),
        sse_openai_tool_calls(
            "r_fr2",
            &[("tc_fr2", "erp_delete_record", json!({"record_id": "FR-1"}))],
        ),
        sse_openai_text("r_fr3", "Final reply delivered cleanly on retry.", 100),
    ])
    .await;
    let mut prov_fr = ProviderRegistry::new();
    prov_fr.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        oai_fr_url,
        reqwest::Client::new(),
        "k",
    )));
    let exec_fr = RunExecutor::new(db.clone(), cfg.clone(), Arc::new(prov_fr), composite.clone());
    assert_eq!(
        exec_fr
            .execute_claimed_run(lease_fr, Arc::new(Notify::new()), CancellationToken::new())
            .await
            .unwrap(),
        ExecutionOutcome::ReconciliationRequired
    );
    let g_fr_held = db.get_credential_lane_guard("pack:erp_r3").await.unwrap().unwrap();
    assert_eq!(g_fr_held.reserved_units, 1, "partial_failure FinalReply must hold reserved_units");
    let fr_cid: String = sqlx::query_scalar(
        "SELECT effect_claim_id FROM effect_claims WHERE run_id = $1 AND is_final_reply = true",
    )
    .bind(enq_fr.run_id)
    .fetch_one(db.pool())
    .await
    .unwrap();
    db.reconcile_claim_admin(
        &admin_scope,
        &fr_cid,
        ReconciliationAction::ConfirmNotExecuted,
        None,
        "confirmed partial delivery rolled back",
        true,
    )
    .await
    .unwrap();
    // Re-queued run retries FinalReply cleanly!
    let lease_fr2 = db.claim_next_primary_run("w-fr2", 60).await.unwrap().unwrap();
    assert_eq!(lease_fr2.run_id, enq_fr.run_id);
    assert_eq!(
        exec_fr
            .execute_claimed_run(lease_fr2, Arc::new(Notify::new()), CancellationToken::new())
            .await
            .unwrap(),
        ExecutionOutcome::Completed
    );

    // 7. P2-1 Frozen pinned company skill MUST NOT be shadowed by a later private user skill!
    sqlx::query(
        "INSERT INTO company_skills (skill_id, slug, description, body_markdown, min_authority_rank, source, content_sha256, version, active)
         VALUES ($1, 'shared_slug', 'Company pinned', 'COMPANY_BODY_V1', 10, 'git_seed', 'sha_co', 1, true)",
    )
    .bind(Uuid::now_v7())
    .execute(db.pool())
    .await
    .unwrap();
    sqlx::query(
        "UPDATE conversations SET frozen_skills_index = $2 WHERE conversation_id = $1",
    )
    .bind(enq.conversation_id)
    .bind(json!([{"slug": "shared_slug", "scope": "company", "version": 1}]))
    .execute(db.pool())
    .await
    .unwrap();
    sqlx::query(
        "INSERT INTO user_skills (skill_id, user_email, slug, description, body_markdown, version, active)
         VALUES ($1, 'alice@example.com', 'shared_slug', 'Shadow attempt', 'USER_SHADOW_BODY', 1, true)",
    )
    .bind(Uuid::now_v7())
    .execute(db.pool())
    .await
    .unwrap();
    let (_, _, loaded_body) = db
        .read_skill_for_user(&alice_scope, Some(enq.conversation_id), "shared_slug")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        loaded_body, "COMPANY_BODY_V1",
        "frozen pinned company skill MUST NOT be shadowed by a later user skill"
    );

    // 8. P1-5 Two concurrent `delegate_read` invocations on ONE parent run share ONE budget ledger!
    let mut tight_cfg = base_p2_config();
    tight_cfg.roles.employee.max_output_tokens = 1500;
    tight_cfg.roles.executive.max_output_tokens = 1500;
    tight_cfg.subagents.max_run_subagent_tokens = 3000;
    let tight_cfg = Arc::new(tight_cfg);

    let (oai_b_url, _) = spawn_scripted_openai(vec![
        sse_openai_text("sub_b1", "finding 1", 1500),
        sse_openai_text("sub_b2", "finding 2", 1500),
    ])
    .await;
    let mut prov_b = ProviderRegistry::new();
    prov_b.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        oai_b_url,
        reqwest::Client::new(),
        "k",
    )));
    let sub_runner = Arc::new(SubagentRunner::new(
        db.clone(),
        tight_cfg.clone(),
        Arc::new(prov_b),
    ));
    let enq_b = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-r3-budget".into(),
            channel: "http".into(),
            source_message_id: "msg-r3-budget".into(),
            external_conversation_key: "conv-r3-budget".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "budget".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease_b = db.claim_next_primary_run("w-sub-b", 60).await.unwrap().unwrap();
    let sub_ctx = ToolExecutionContext {
        run_id: lease_b.run_id,
        request_id: lease_b.request_id.clone(),
        conversation_id: lease_b.conversation_id,
        user_email: lease_b.user_email.clone(),
        authority: Authority::Employee,
        turn_index: 0,
        lease_owner: lease_b.lease_owner.clone(),
        lease_epoch: lease_b.lease_epoch,
        lease: Some(lease_b.clone()),
        confirmed_tokens: HashSet::new(),
        locked_arguments: HashMap::new(),
        reserved_effect_claim_id: None,
    };
    let child_tools: Arc<dyn ToolExecutor> = Arc::new(CompositeToolExecutor::new(
        db.clone(),
        tight_cfg.clone(),
        Some(Arc::new(MockSandboxBackend::new())),
        reg.clone(),
        None,
    ));
    let (r_a, r_b) = tokio::join!(
        sub_runner.run_fanout(
            &sub_ctx,
            &lease_b,
            child_tools.clone(),
            petunia_engine::DelegateReadInput {
                tasks: vec![petunia_engine::DelegateReadTaskInput {
                    label: "fan1".into(),
                    prompt: "check 1".into(),
                    max_turns: Some(1),
                }],
            },
            CancellationToken::new(),
        ),
        sub_runner.run_fanout(
            &sub_ctx,
            &lease_b,
            child_tools,
            petunia_engine::DelegateReadInput {
                tasks: vec![petunia_engine::DelegateReadTaskInput {
                    label: "fan2".into(),
                    prompt: "check 2".into(),
                    max_turns: Some(1),
                }],
            },
            CancellationToken::new(),
        )
    );
    let statuses = [
        r_a.unwrap()["results"][0]["status"].as_str().unwrap().to_string(),
        r_b.unwrap()["results"][0]["status"].as_str().unwrap().to_string(),
    ];
    let (tot_toks, _, _) = db.subagent_usage_totals_for_parent(enq_b.run_id).await.unwrap();
    assert!(
        tot_toks <= 3000,
        "concurrent delegate_read fanouts must NEVER exceed shared parent budget 3000 (got {tot_toks}, statuses={statuses:?})"
    );
    assert!(
        statuses.iter().any(|s| s == "budget_exceeded"),
        "one of the two concurrent fanouts must hit shared budget reservation cap (statuses={statuses:?})"
    );
}

#[tokio::test]
async fn test_p2_6_round4_signoff_regressions() {
    let db = setup_isolated_db().await;

    db.upsert_user("alice@example.com", Some("Alice"), Authority::Employee, UserStatus::Active, None)
        .await
        .unwrap();
    db.upsert_user("admin@example.com", Some("Admin"), Authority::Admin, UserStatus::Active, None)
        .await
        .unwrap();
    let admin_scope = AdminScope::try_new("admin@example.com", Authority::Admin).unwrap();

    let (mcp_url, mcp_state) = spawn_mock_mcp_server("tok_r4").await;
    let reg = Arc::new(McpRegistry::new(McpRegistry::build_default_reqwest().unwrap()));

    // 1. P1-4: Validated engine pack with `daily_limit_units = Some(1)` and OMITTED `guard_key`
    //    MUST derive `pack:<id>` and strictly enforce the daily limit in Postgres!
    let mut cap_cfg = base_p2_config();
    let auto_guard_pack = McpPackConfig {
        id: "autog".into(),
        url: mcp_url.clone(),
        bearer_token_env: None,
        ownership_mode: OwnershipMode::Engine,
        guard_key: None,
        daily_limit_units: Some(1),
        conflict_suspend_threshold: 2,
        conflict_window_seconds: 600,
        timeout_seconds: 5,
        max_json_response_bytes: 16 * 1024 * 1024,
        locked_argument_keys: vec!["context_handle".into()],
        tool_overrides: BTreeMap::new(),
    };
    cap_cfg.mcp_packs = vec![auto_guard_pack.clone()];
    cap_cfg.validate().expect("daily_limit_units with omitted guard_key is valid and auto-guarded");
    reg.connect_pack(auto_guard_pack, Some("tok_r4".into()))
        .await
        .unwrap();

    // Connect a second pack with irreversible delete + FinalReply tool (`final_send` override).
    let mut fr_overrides = BTreeMap::new();
    fr_overrides.insert(
        "update_record".to_string(),
        McpToolPolicyOverride {
            effect_class: Some(EffectClass::FinalReply),
            min_authority: Some(Authority::Employee),
            read_cache_ttl_seconds: None,
            mutation_units: Some(1),
            confirmation_ttl_seconds: None,
        },
    );
    reg.connect_pack(
        McpPackConfig {
            id: "erp".into(),
            url: mcp_url.clone(),
            bearer_token_env: None,
            ownership_mode: OwnershipMode::Engine,
            guard_key: Some("pack:erp_r4".into()),
            daily_limit_units: Some(10),
            conflict_suspend_threshold: 2,
            conflict_window_seconds: 600,
            timeout_seconds: 5,
            max_json_response_bytes: 16 * 1024 * 1024,
            locked_argument_keys: vec!["context_handle".into()],
            tool_overrides: fr_overrides,
        },
        Some("tok_r4".into()),
    )
    .await
    .unwrap();

    let cfg = Arc::new(cap_cfg);
    let composite = Arc::new(CompositeToolExecutor::new(
        db.clone(),
        cfg.clone(),
        Some(Arc::new(MockSandboxBackend::new())),
        reg.clone(),
        None,
    ));

    // Verify P1-4 live: write #1 succeeds, distinct write #2 denied with `daily_mutation_cap_exceeded`!
    let enq_g = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-r4-autog".into(),
            channel: "http".into(),
            source_message_id: "msg-r4-autog".into(),
            external_conversation_key: "conv-r4-autog".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "auto guard".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease_g = db.claim_next_primary_run("w-r4-g", 60).await.unwrap().unwrap();
    let ctx_g = ToolExecutionContext {
        run_id: lease_g.run_id,
        request_id: lease_g.request_id.clone(),
        conversation_id: lease_g.conversation_id,
        user_email: lease_g.user_email.clone(),
        authority: Authority::Employee,
        turn_index: 0,
        lease_owner: lease_g.lease_owner.clone(),
        lease_epoch: lease_g.lease_epoch,
        lease: Some(lease_g.clone()),
        confirmed_tokens: HashSet::new(),
        locked_arguments: HashMap::from([(
            "context_handle".into(),
            json!("petunia_ctx_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
        )]),
        reserved_effect_claim_id: None,
    };
    let w1 = composite
        .execute_tool(
            &ctx_g,
            &ToolCallRequest {
                tool_call_id: "tc_ag1".into(),
                external_name: "autog_update_record".into(),
                arguments: json!({"record_id": "AG-1", "value": "v1"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert_eq!(w1.status, "succeeded");
    let w2 = composite
        .execute_tool(
            &ctx_g,
            &ToolCallRequest {
                tool_call_id: "tc_ag2".into(),
                external_name: "autog_update_record".into(),
                arguments: json!({"record_id": "AG-2", "value": "v2"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert_eq!(w2.status, "denied");
    assert_eq!(w2.output["code"], "daily_mutation_cap_exceeded");
    let ag_row = db
        .get_credential_lane_guard("pack:autog")
        .await
        .unwrap()
        .expect("pack:autog guard row MUST exist in Postgres");
    assert_eq!(ag_row.consumed_units, 1);
    assert_eq!(ag_row.daily_limit_units, Some(1));

    // 2. P1-5: Direct `CompositeToolExecutor::execute_tool` on a `FinalReply` tool with
    //    `reserved_effect_claim_id: None` MUST fail closed with zero upstream MCP sends!
    let calls_before_missing_res = mcp_state.calls.lock().unwrap().len();
    let missing_res = composite
        .execute_tool(
            &ctx_g,
            &ToolCallRequest {
                tool_call_id: "tc_fr_no_res".into(),
                external_name: "erp_update_record".into(),
                arguments: json!({"record_id": "NO-RES", "value": "v"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert_eq!(missing_res.status, "denied");
    assert_eq!(
        missing_res.safe_error.as_ref().unwrap()["code"],
        "missing_final_reply_reservation"
    );
    assert_eq!(
        mcp_state.calls.lock().unwrap().len(),
        calls_before_missing_res,
        "unreserved FinalReply MUST NOT touch upstream MCP"
    );
    db.complete_run_fenced(&lease_g, 1, "done", None, petunia_types::RequestStatus::Completed)
        .await
        .unwrap();
    let _ = enq_g;

    // 3. P0: End-to-end indented owner steer (`    CONFIRM <tok>` and `\tCONFIRM <tok>`) AND
    //    multi-block prose+CONFIRM MUST NOT authorize an irreversible delete!
    let enq_ind = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-r4-indent".into(),
            channel: "http".into(),
            source_message_id: "msg-r4-indent".into(),
            external_conversation_key: "conv-r4-indent".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "delete DEL-IND".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease_ind1 = db.claim_next_primary_run("w-ind1", 60).await.unwrap().unwrap();
    let (oai_ind_url, _) = spawn_scripted_openai(vec![
        sse_openai_tool_calls(
            "r_ind1",
            &[("tc_ind1", "erp_delete_record", json!({"record_id": "DEL-IND"}))],
        ),
        sse_openai_tool_calls(
            "r_ind2",
            &[("tc_ind2", "erp_delete_record", json!({"record_id": "DEL-IND"}))],
        ),
        sse_openai_tool_calls(
            "r_ind3",
            &[("tc_ind3", "erp_delete_record", json!({"record_id": "DEL-IND"}))],
        ),
    ])
    .await;
    let mut prov_ind = ProviderRegistry::new();
    prov_ind.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        oai_ind_url,
        reqwest::Client::new(),
        "k",
    )));
    let exec_ind = RunExecutor::new(db.clone(), cfg.clone(), Arc::new(prov_ind), composite.clone());
    assert_eq!(
        exec_ind
            .execute_claimed_run(lease_ind1, Arc::new(Notify::new()), CancellationToken::new())
            .await
            .unwrap(),
        ExecutionOutcome::WaitingConfirmation
    );
    let ch_val: Value = sqlx::query_scalar(
        "SELECT confirmation_challenge FROM effect_claims WHERE run_id = $1",
    )
    .bind(enq_ind.run_id)
    .fetch_one(db.pool())
    .await
    .unwrap();
    let confirm_tok = ch_val["token"].as_str().unwrap().to_string();
    let calls_before_indent = mcp_state.calls.lock().unwrap().len();

    // 4 leading spaces (indented Markdown code block) delivered via real `resume_waiting_confirmation_run`!
    db.resume_waiting_confirmation_run(
        enq_ind.run_id,
        "alice@example.com",
        &format!("    CONFIRM {confirm_tok}"),
    )
    .await
    .unwrap();
    let lease_ind2 = db.claim_next_primary_run("w-ind2", 60).await.unwrap().unwrap();
    assert_eq!(
        exec_ind
            .execute_claimed_run(lease_ind2, Arc::new(Notify::new()), CancellationToken::new())
            .await
            .unwrap(),
        ExecutionOutcome::WaitingConfirmation,
        "4-space indented CONFIRM owner steer MUST stay WaitingConfirmation"
    );
    assert_eq!(
        mcp_state.calls.lock().unwrap().len(),
        calls_before_indent,
        "4-space indented CONFIRM MUST trigger ZERO upstream delete dispatches"
    );

    // Tab-indented CONFIRM + multi-block prose+CONFIRM row in transcripts MUST ALSO fail closed!
    sqlx::query(
        "INSERT INTO transcripts (conversation_id, run_id, run_kind, turn_index, role, content, provider_metadata, token_estimate)
         VALUES ($1, $2, 'primary', 99, 'user', $3, '{\"ingested_untrusted_external\":false}'::jsonb, 10)",
    )
    .bind(enq_ind.conversation_id)
    .bind(enq_ind.run_id)
    .bind(json!([
        {"type": "text", "text": "Example usage:"},
        {"type": "text", "text": format!("CONFIRM {confirm_tok}")}
    ]))
    .execute(db.pool())
    .await
    .unwrap();
    db.resume_waiting_confirmation_run(
        enq_ind.run_id,
        "alice@example.com",
        &format!("\tCONFIRM {confirm_tok}"),
    )
    .await
    .unwrap();
    let lease_ind3 = db.claim_next_primary_run("w-ind3", 60).await.unwrap().unwrap();
    assert_eq!(
        exec_ind
            .execute_claimed_run(lease_ind3, Arc::new(Notify::new()), CancellationToken::new())
            .await
            .unwrap(),
        ExecutionOutcome::WaitingConfirmation,
        "tab-indented and multi-block prose+CONFIRM MUST stay WaitingConfirmation"
    );
    assert_eq!(
        mcp_state.calls.lock().unwrap().len(),
        calls_before_indent,
        "indented/multi-block CONFIRM MUST trigger ZERO upstream dispatches"
    );
    assert!(
        db.get_credential_lane_guard("pack:erp_r4").await.unwrap().is_none(),
        "zero mutation units may be consumed for rejected indented confirmations"
    );

    // 4. P1-2 & P1-3: Reconciled `FinalReply` (`ConfirmCompleted` with `r4_verified_delivery`) on
    //    a 3-mutation partial-reply claim MUST:
    //    (a) charge 3 consumed_units (not 1!) to `credential_lane_guards`, AND
    //    (b) surface `r4_verified_delivery` to the model on replay!
    let enq_rc = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-r4-fr-reconcile".into(),
            channel: "http".into(),
            source_message_id: "msg-r4-fr-reconcile".into(),
            external_conversation_key: "conv-r4-fr-reconcile".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "send partial final reply".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    // Mark prior waiting_confirmation run cancelled so FIFO picks up `enq_rc`.
    sqlx::query("UPDATE runs SET status = 'cancelled' WHERE run_id = $1")
        .bind(enq_ind.run_id)
        .execute(db.pool())
        .await
        .unwrap();

    let lease_rc1 = db.claim_next_primary_run("w-rc1", 60).await.unwrap().unwrap();
    assert_eq!(lease_rc1.run_id, enq_rc.run_id);
    mcp_state
        .scripted_write_faults
        .lock()
        .unwrap()
        .push_back(MockMcpFault::Ok(json!({
            "ok": true,
            "partial_failure": true,
            "provider_mutation_count": 3,
            "outbound_message_count": 1
        })));
    let (oai_rc_url, captured_rc_reqs) = spawn_scripted_openai(vec![
        sse_openai_tool_calls(
            "r_rc1",
            &[("tc_rc1", "erp_update_record", json!({"record_id": "RC-1", "value": "v"}))],
        ),
        sse_openai_tool_calls(
            "r_rc2",
            &[("tc_rc2", "erp_update_record", json!({"record_id": "RC-1", "value": "v"}))],
        ),
        sse_openai_text("r_rc3", "Acknowledged verified delivery.", 100),
    ])
    .await;
    let mut prov_rc = ProviderRegistry::new();
    prov_rc.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        oai_rc_url,
        reqwest::Client::new(),
        "k",
    )));
    let exec_rc = RunExecutor::new(db.clone(), cfg.clone(), Arc::new(prov_rc), composite.clone());
    assert_eq!(
        exec_rc
            .execute_claimed_run(lease_rc1, Arc::new(Notify::new()), CancellationToken::new())
            .await
            .unwrap(),
        ExecutionOutcome::ReconciliationRequired
    );
    let rc_cid: String = sqlx::query_scalar(
        "SELECT effect_claim_id FROM effect_claims WHERE run_id = $1 AND is_final_reply = true",
    )
    .bind(enq_rc.run_id)
    .fetch_one(db.pool())
    .await
    .unwrap();
    db.reconcile_claim_admin(
        &admin_scope,
        &rc_cid,
        ReconciliationAction::ConfirmCompleted,
        Some("r4_verified_delivery"),
        "operator verified all 3 mutations and outbound delivery",
        true,
    )
    .await
    .unwrap();

    // (a) Daily ledger MUST charge 3 mutations (not 1!) and release reserved_units to 0!
    let guard_after_rc = db
        .get_credential_lane_guard("pack:erp_r4")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(guard_after_rc.reserved_units, 0);
    assert_eq!(
        guard_after_rc.consumed_units, 3,
        "ConfirmCompleted reconciliation MUST charge full reported provider_mutation_count=3"
    );

    // (b) Re-queued replay MUST return `r4_verified_delivery` directly to the model!
    let lease_rc2 = db.claim_next_primary_run("w-rc2", 60).await.unwrap().unwrap();
    assert_eq!(
        exec_rc
            .execute_claimed_run(lease_rc2, Arc::new(Notify::new()), CancellationToken::new())
            .await
            .unwrap(),
        ExecutionOutcome::Completed
    );
    let reqs_snapshot = captured_rc_reqs.lock().unwrap().clone();
    assert!(
        reqs_snapshot
            .iter()
            .any(|body| body.to_string().contains("r4_verified_delivery")),
        "replayed reconciled FinalReply MUST pass verified receipt_id to the model! captured={reqs_snapshot:?}"
    );

    // 5. P1-1: Saturate all 16 `rmcp` transport slots, cancel TWO queued attempts sharing the SAME
    //    stable `idempotency_key` -> BOTH must return `NotSent`, NEITHER may fire on the wire once
    //    the queue drains, AND the subsequent legitimate retry #3 with the SAME `idempotency_key`
    //    must succeed cleanly (`Responded`, NEVER poisoned into `SentNoResponse`)!
    let stable_idem = "ec_r4_stable_retry_01";
    let release_gate = Arc::new(Notify::new());
    let calls_before_sat = mcp_state.calls.lock().unwrap().len();
    {
        let mut faults = mcp_state.scripted_write_faults.lock().unwrap();
        for _ in 0..16 {
            faults.push_back(MockMcpFault::HangUntilNotify(release_gate.clone()));
        }
    }
    let mut sat_handles = Vec::with_capacity(16);
    for i in 0..16 {
        let reg_c = reg.clone();
        sat_handles.push(tokio::spawn(async move {
            reg_c
                .call_tool(
                    McpCallRequest {
                        external_name: "erp_update_record".into(),
                        user_email: "alice@example.com".into(),
                        arguments: json!({"record_id": format!("SAT-{i}"), "value": "v"}),
                        idempotency_key: Some(format!("ec_sat_{i}")),
                        locked_arguments: HashMap::from([(
                            "context_handle".into(),
                            json!("petunia_ctx_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
                        )]),
                    },
                    CancellationToken::new(),
                )
                .await
        }));
    }
    // Wait deterministically until all 16 saturating calls reach the mock server.
    for _ in 0..200 {
        if mcp_state.calls.lock().unwrap().len() >= calls_before_sat + 16 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(mcp_state.calls.lock().unwrap().len(), calls_before_sat + 16);

    // Queue Attempt #1 and Attempt #2 with the SAME stable `idempotency_key` behind the 16
    // saturated slots, cancelling each while still queued!
    for attempt in 1..=2 {
        let ctok = CancellationToken::new();
        let ctok_bg = ctok.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            ctok_bg.cancel();
        });
        let res = reg
            .call_tool(
                McpCallRequest {
                    external_name: "erp_update_record".into(),
                    user_email: "alice@example.com".into(),
                    arguments: json!({"record_id": "RETRY-OK", "value": "v"}),
                    idempotency_key: Some(stable_idem.into()),
                    locked_arguments: HashMap::from([(
                        "context_handle".into(),
                        json!("petunia_ctx_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
                    )]),
                },
                ctok,
            )
            .await
            .unwrap();
        assert_eq!(
            res.dispatch_outcome,
            petunia_mcp::DispatchOutcome::NotSent,
            "queued attempt #{attempt} cancelled before send must classify NotSent"
        );
    }

    // Release all 16 saturated slots and allow the worker queue to drain completely.
    release_gate.notify_waiters();
    for h in sat_handles {
        let _ = h.await;
    }
    tokio::time::sleep(Duration::from_millis(40)).await;

    let fired_before_retry = mcp_state
        .calls
        .lock()
        .unwrap()
        .iter()
        .filter(|c| c.idempotency_key.as_deref() == Some(stable_idem))
        .count();
    assert_eq!(
        fired_before_retry, 0,
        "NEITHER cancelled queued attempt may fire upstream once the transport queue drains"
    );

    // Legitimate retry #3 sharing the EXACT SAME `stable_idem` MUST succeed cleanly!
    let retry_ok = reg
        .call_tool(
            McpCallRequest {
                external_name: "erp_update_record".into(),
                user_email: "alice@example.com".into(),
                arguments: json!({"record_id": "RETRY-OK", "value": "v"}),
                idempotency_key: Some(stable_idem.into()),
                locked_arguments: HashMap::from([(
                    "context_handle".into(),
                    json!("petunia_ctx_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"),
                )]),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        retry_ok.dispatch_outcome,
        petunia_mcp::DispatchOutcome::Responded,
        "legitimate retry sharing stable idempotency_key MUST NOT be poisoned by prior pre-send abort tombstones"
    );
    assert!(!retry_ok.is_error);
    let fired_after_retry = mcp_state
        .calls
        .lock()
        .unwrap()
        .iter()
        .filter(|c| c.idempotency_key.as_deref() == Some(stable_idem))
        .count();
    assert_eq!(fired_after_retry, 1);

    // 6. P1-6: Subagent cost cap MUST fail closed with zero provider calls when model pricing is missing!
    let mut unpriced_cfg = base_p2_config();
    unpriced_cfg.roles.employee.model = "unpriced-custom-model-v9".into();
    unpriced_cfg.roles.executive.model = "unpriced-custom-model-v9".into();
    unpriced_cfg.subagents.max_run_subagent_cost_usd = Some(rust_decimal::Decimal::new(1, 6));
    let unpriced_cfg = Arc::new(unpriced_cfg);
    let (oai_up_url, captured_up_reqs) = spawn_scripted_openai(vec![
        sse_openai_text("up1", "should never be called", 10),
    ])
    .await;
    let mut prov_up = ProviderRegistry::new();
    prov_up.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        oai_up_url,
        reqwest::Client::new(),
        "k",
    )));
    let sub_up = SubagentRunner::new(db.clone(), unpriced_cfg.clone(), Arc::new(prov_up));
    let enq_up = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-r4-unpriced".into(),
            channel: "http".into(),
            source_message_id: "msg-r4-unpriced".into(),
            external_conversation_key: "conv-r4-unpriced".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "unpriced subagent".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease_up = db.claim_next_primary_run("w-r4-up", 60).await.unwrap().unwrap();
    let up_ctx = ToolExecutionContext {
        run_id: lease_up.run_id,
        request_id: lease_up.request_id.clone(),
        conversation_id: lease_up.conversation_id,
        user_email: lease_up.user_email.clone(),
        authority: Authority::Employee,
        turn_index: 0,
        lease_owner: lease_up.lease_owner.clone(),
        lease_epoch: lease_up.lease_epoch,
        lease: Some(lease_up.clone()),
        confirmed_tokens: HashSet::new(),
        locked_arguments: HashMap::new(),
        reserved_effect_claim_id: None,
    };
    let up_out = sub_up
        .run_fanout(
            &up_ctx,
            &lease_up,
            composite.clone(),
            petunia_engine::DelegateReadInput {
                tasks: vec![petunia_engine::DelegateReadTaskInput {
                    label: "unpriced_child".into(),
                    prompt: "check".into(),
                    max_turns: Some(1),
                }],
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(up_out["results"][0]["status"], "failed");
    assert_eq!(up_out["results"][0]["error"], "subagent_cost_pricing_missing");
    assert!(
        captured_up_reqs.lock().unwrap().is_empty(),
        "unpriced subagent under active USD cap MUST fail closed with ZERO provider calls"
    );
    let _ = enq_up;
}

#[tokio::test]
async fn test_p2_7_round5_signoff_regressions() {
    let db = setup_isolated_db().await;
    db.upsert_user("alice@example.com", Some("Alice"), Authority::Employee, UserStatus::Active, None)
        .await
        .unwrap();

    // 1. P2-2: `subagents.max_output_bytes < 28` rejected by `PetuniaConfig::validate()`;
    //    `28` accepted and strictly satisfiable!
    for bad in [0usize, 1, 27] {
        let mut bad_cfg = base_p2_config();
        bad_cfg.subagents.max_output_bytes = bad;
        assert!(
            bad_cfg.validate().is_err(),
            "subagents.max_output_bytes={bad} (< 28) MUST fail config validation"
        );
    }
    let mut min_cfg = base_p2_config();
    min_cfg.subagents.max_output_bytes = 28;
    min_cfg.validate().expect("subagents.max_output_bytes=28 must validate");

    // 2. P1-3: Lowering `daily_limit_units` from 3 -> 1 on reload MUST immediately take effect
    //    on BOTH ordinary writes AND FinalReply AND update `credential_lane_guards.daily_limit_units`!
    let (mcp_url, _mcp_state) = spawn_mock_mcp_server("tok_r5").await;
    let reg_high = Arc::new(McpRegistry::new(McpRegistry::build_default_reqwest().unwrap()));
    reg_high
        .connect_pack(
            McpPackConfig {
                id: "cap".into(),
                url: mcp_url.clone(),
                bearer_token_env: None,
                ownership_mode: OwnershipMode::Engine,
                guard_key: None, // auto-derived `pack:cap`
                daily_limit_units: Some(3),
                conflict_suspend_threshold: 2,
                conflict_window_seconds: 600,
                timeout_seconds: 5,
                max_json_response_bytes: 16 * 1024 * 1024,
                locked_argument_keys: vec!["context_handle".into()],
                tool_overrides: BTreeMap::new(),
            },
            Some("tok_r5".into()),
        )
        .await
        .unwrap();
    let cfg = Arc::new(base_p2_config());
    let comp_high = Arc::new(CompositeToolExecutor::new(
        db.clone(),
        cfg.clone(),
        Some(Arc::new(MockSandboxBackend::new())),
        reg_high,
        None,
    ));

    let enq_cap = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-r5-cap".into(),
            channel: "http".into(),
            source_message_id: "msg-r5-cap".into(),
            external_conversation_key: "conv-r5-cap".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "cap reload".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease_cap = db.claim_next_primary_run("w-cap", 60).await.unwrap().unwrap();
    let ctx_cap = ToolExecutionContext {
        run_id: lease_cap.run_id,
        request_id: lease_cap.request_id.clone(),
        conversation_id: lease_cap.conversation_id,
        user_email: lease_cap.user_email.clone(),
        authority: Authority::Employee,
        turn_index: 0,
        lease_owner: lease_cap.lease_owner.clone(),
        lease_epoch: lease_cap.lease_epoch,
        lease: Some(lease_cap.clone()),
        confirmed_tokens: HashSet::new(),
        locked_arguments: HashMap::from([(
            "context_handle".into(),
            json!("petunia_ctx_cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"),
        )]),
        reserved_effect_claim_id: None,
    };
    let w_one = comp_high
        .execute_tool(
            &ctx_cap,
            &ToolCallRequest {
                tool_call_id: "tc_c1".into(),
                external_name: "cap_update_record".into(),
                arguments: json!({"record_id": "CAP-1", "value": "v1"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert_eq!(w_one.status, "succeeded");
    assert_eq!(
        db.get_credential_lane_guard("pack:cap").await.unwrap().unwrap().daily_limit_units,
        Some(3)
    );

    // Reload pack with LOWERED daily_limit_units = 1!
    let reg_low = Arc::new(McpRegistry::new(McpRegistry::build_default_reqwest().unwrap()));
    reg_low
        .connect_pack(
            McpPackConfig {
                id: "cap".into(),
                url: mcp_url.clone(),
                bearer_token_env: None,
                ownership_mode: OwnershipMode::Engine,
                guard_key: None,
                daily_limit_units: Some(1),
                conflict_suspend_threshold: 2,
                conflict_window_seconds: 600,
                timeout_seconds: 5,
                max_json_response_bytes: 16 * 1024 * 1024,
                locked_argument_keys: vec!["context_handle".into()],
                tool_overrides: BTreeMap::new(),
            },
            Some("tok_r5".into()),
        )
        .await
        .unwrap();
    let comp_low = Arc::new(CompositeToolExecutor::new(
        db.clone(),
        cfg.clone(),
        Some(Arc::new(MockSandboxBackend::new())),
        reg_low,
        None,
    ));
    let w_two = comp_low
        .execute_tool(
            &ctx_cap,
            &ToolCallRequest {
                tool_call_id: "tc_c2".into(),
                external_name: "cap_update_record".into(),
                arguments: json!({"record_id": "CAP-2", "value": "v2"}),
            },
            CancellationToken::new(),
        )
        .await;
    assert_eq!(w_two.status, "denied", "lowered daily_limit_units=1 MUST block 2nd write");
    assert_eq!(w_two.output["code"], "daily_mutation_cap_exceeded");
    assert_eq!(w_two.output["limit"], 1);
    assert_eq!(
        db.get_credential_lane_guard("pack:cap").await.unwrap().unwrap().daily_limit_units,
        Some(1),
        "DB guard row must update to lowered daily_limit_units=1"
    );

    // FinalReply reservation with lowered cap=1 MUST ALSO be denied!
    let (fr_res, _, _) = db
        .reserve_final_reply_claim_guarded_fenced(
            &lease_cap,
            1,
            Authority::Employee.rank(),
            "final_reply:req-r5-cap:cap::send:sha",
            "cap::send",
            "sha",
            OwnershipMode::Engine,
            Some(petunia_db::FinalReplyGuardPolicy {
                guard_key: Some("pack:cap"),
                daily_limit_units: Some(1),
                mutation_units: 1,
            }),
        )
        .await
        .unwrap();
    assert!(matches!(
        fr_res,
        petunia_db::FinalReplyReservation::DailyCapExceeded { limit: 1, used: 1, .. }
    ));
    db.complete_run_fenced(&lease_cap, 1, "done", None, petunia_types::RequestStatus::Completed)
        .await
        .unwrap();
    let _ = enq_cap;

    // 3. P1-4: Priced requested model returning an UNPRICED concrete `served_model` under an
    //    active USD cap MUST fail closed on subsequent reservations BOTH in-memory AND after
    //    reloading from Postgres in a fresh `SubagentRunner`!
    let mut sub_cfg = base_p2_config();
    sub_cfg.subagents.max_run_subagent_cost_usd = Some(rust_decimal::Decimal::new(5, 1)); // $0.50
    let sub_cfg = Arc::new(sub_cfg);
    let unpriced_served_sse = sse_openai_text("u_srv_1", "result from unpriced snapshot", 500)
        .replace("gpt-6.2-sol", "gpt-6.2-sol-unpriced-snapshot-20261228");
    let (oai_srv_url, captured_srv_reqs) = spawn_scripted_openai(vec![
        unpriced_served_sse,
        sse_openai_text("u_srv_2", "must never execute", 100),
    ])
    .await;
    let mut prov_srv = ProviderRegistry::new();
    prov_srv.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        oai_srv_url,
        reqwest::Client::new(),
        "k",
    )));
    let prov_srv = Arc::new(prov_srv);

    let enq_srv = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-r5-served-unpriced".into(),
            channel: "http".into(),
            source_message_id: "msg-r5-served-unpriced".into(),
            external_conversation_key: "conv-r5-served-unpriced".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "subagent unpriced served".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease_srv = db.claim_next_primary_run("w-srv", 60).await.unwrap().unwrap();
    let ctx_srv = ToolExecutionContext {
        run_id: lease_srv.run_id,
        request_id: lease_srv.request_id.clone(),
        conversation_id: lease_srv.conversation_id,
        user_email: lease_srv.user_email.clone(),
        authority: Authority::Employee,
        turn_index: 0,
        lease_owner: lease_srv.lease_owner.clone(),
        lease_epoch: lease_srv.lease_epoch,
        lease: Some(lease_srv.clone()),
        confirmed_tokens: HashSet::new(),
        locked_arguments: HashMap::new(),
        reserved_effect_claim_id: None,
    };

    // Call #1 succeeds, persists `cost_usd = NULL` for unpriced served_model!
    let runner_1 = SubagentRunner::new(db.clone(), sub_cfg.clone(), prov_srv.clone());
    let res1 = runner_1
        .run_fanout(
            &ctx_srv,
            &lease_srv,
            comp_low.clone(),
            petunia_engine::DelegateReadInput {
                tasks: vec![petunia_engine::DelegateReadTaskInput {
                    label: "c1".into(),
                    prompt: "first".into(),
                    max_turns: Some(1),
                }],
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(res1["results"][0]["status"], "completed");
    assert_eq!(captured_srv_reqs.lock().unwrap().len(), 1);

    // Verify Postgres recorded the unpriced call!
    let (_, _, unpriced_cnt) = db.subagent_usage_totals_for_parent(enq_srv.run_id).await.unwrap();
    assert_eq!(unpriced_cnt, 1);

    // Call #2 in a BRAND-NEW `SubagentRunner` reloading budget from Postgres MUST fail closed!
    let runner_2 = SubagentRunner::new(db.clone(), sub_cfg.clone(), prov_srv);
    let res2 = runner_2
        .run_fanout(
            &ctx_srv,
            &lease_srv,
            comp_low,
            petunia_engine::DelegateReadInput {
                tasks: vec![petunia_engine::DelegateReadTaskInput {
                    label: "c2".into(),
                    prompt: "second".into(),
                    max_turns: Some(1),
                }],
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(res2["results"][0]["status"], "failed");
    assert_eq!(res2["results"][0]["error"], "subagent_cost_accounting_unavailable");
    assert_eq!(
        captured_srv_reqs.lock().unwrap().len(),
        1,
        "second subagent call after unpriced served_model MUST NOT hit provider"
    );
    db.complete_run_fenced(&lease_srv, 1, "done", None, petunia_types::RequestStatus::Completed)
        .await
        .unwrap();

    // 4. P2-1: Two-pack scoped locked arguments — Pack `alpha` locks `tenant_id` (stripped from
    //    BOTH primary `tool_calls.arguments` AND `arguments_sha256`), while Pack `beta` locks `[]`
    //    and retains legitimate `tenant_id` & `value` during cross-run orphan recovery!
    let reg_two = Arc::new(McpRegistry::new(McpRegistry::build_default_reqwest().unwrap()));
    reg_two
        .connect_pack(
            McpPackConfig {
                id: "alpha".into(),
                url: mcp_url.clone(),
                bearer_token_env: None,
                ownership_mode: OwnershipMode::Engine,
                guard_key: None,
                daily_limit_units: None,
                conflict_suspend_threshold: 2,
                conflict_window_seconds: 600,
                timeout_seconds: 5,
                max_json_response_bytes: 16 * 1024 * 1024,
                locked_argument_keys: vec!["context_handle".into(), "tenant_id".into()],
                tool_overrides: BTreeMap::new(),
            },
            Some("tok_r5".into()),
        )
        .await
        .unwrap();
    reg_two
        .connect_pack(
            McpPackConfig {
                id: "beta".into(),
                url: mcp_url.clone(),
                bearer_token_env: None,
                ownership_mode: OwnershipMode::Engine,
                guard_key: None,
                daily_limit_units: None,
                conflict_suspend_threshold: 2,
                conflict_window_seconds: 600,
                timeout_seconds: 5,
                max_json_response_bytes: 16 * 1024 * 1024,
                locked_argument_keys: Vec::new(),
                tool_overrides: BTreeMap::new(),
            },
            Some("tok_r5".into()),
        )
        .await
        .unwrap();
    let comp_two = Arc::new(CompositeToolExecutor::new(
        db.clone(),
        cfg.clone(),
        Some(Arc::new(MockSandboxBackend::new())),
        reg_two,
        None,
    ));

    // Primary run calling `alpha_update_record` with model-forged `tenant_id`!
    let enq_a = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-r5-alpha".into(),
            channel: "http".into(),
            source_message_id: "msg-r5-alpha".into(),
            external_conversation_key: "conv-r5-alpha".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "alpha write".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease_a = db.claim_next_primary_run("w-alpha", 60).await.unwrap().unwrap();
    let (oai_a_url, _) = spawn_scripted_openai(vec![
        sse_openai_tool_calls(
            "r_a1",
            &[(
                "tc_a1",
                "alpha_update_record",
                json!({"record_id": "A1", "value": "hello", "tenant_id": "FORGED_BY_MODEL"}),
            )],
        ),
        sse_openai_text("r_a2", "done", 80),
    ])
    .await;
    let mut prov_a = ProviderRegistry::new();
    prov_a.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        oai_a_url,
        reqwest::Client::new(),
        "k",
    )));
    let exec_a = RunExecutor::new(db.clone(), cfg.clone(), Arc::new(prov_a), comp_two);
    assert_eq!(
        exec_a
            .execute_claimed_run(lease_a, Arc::new(Notify::new()), CancellationToken::new())
            .await
            .unwrap(),
        ExecutionOutcome::Completed
    );
    let (tc_a_args, tc_a_sha): (Value, String) = sqlx::query_as(
        "SELECT arguments, arguments_sha256 FROM tool_calls WHERE run_id = $1",
    )
    .bind(enq_a.run_id)
    .fetch_one(db.pool())
    .await
    .unwrap();
    assert!(
        tc_a_args.get("tenant_id").is_none(),
        "primary tool_calls.arguments MUST strip locked key `tenant_id` (got {tc_a_args})"
    );
    assert_eq!(
        tc_a_sha,
        petunia_types::canonical_json_sha256(&json!({"record_id": "A1", "value": "hello"}))
    );

    // Cross-run orphan recovery on `beta_update_record` MUST preserve `beta`'s legitimate `tenant_id` & `value`!
    let enq_b1 = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-r5-beta-1".into(),
            channel: "http".into(),
            source_message_id: "msg-r5-beta-1".into(),
            external_conversation_key: "conv-r5-beta".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "beta 1".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let lease_b1 = db.claim_next_primary_run("w-b1", 60).await.unwrap().unwrap();
    let beta_args = json!({"record_id": "B1", "value": "keep_me", "tenant_id": "beta_legit"});
    db.append_transcript_fenced(
        &lease_b1,
        petunia_types::RunKind::Primary,
        0,
        petunia_types::TranscriptRole::ToolCall,
        &json!([{
            "type": "tool_call",
            "call_id": "orph_beta_1",
            "provider_call_id": "orph_beta_1",
            "name": "beta_update_record",
            "arguments": beta_args
        }]),
        None,
        Some(20),
    )
    .await
    .unwrap();
    // Simulate run 1 crashed/failed before recording tool_result.
    sqlx::query("UPDATE runs SET status = 'failed' WHERE run_id = $1")
        .bind(enq_b1.run_id)
        .execute(db.pool())
        .await
        .unwrap();
    let _enq_b2 = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-r5-beta-2".into(),
            channel: "http".into(),
            source_message_id: "msg-r5-beta-2".into(),
            external_conversation_key: "conv-r5-beta".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "beta 2".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();
    let _lease_b2 = db.claim_next_primary_run("w-b2", 60).await.unwrap().unwrap();
    let (orph_args, orph_sha): (Value, String) = sqlx::query_as(
        "SELECT arguments, arguments_sha256 FROM tool_calls WHERE run_id = $1",
    )
    .bind(enq_b1.run_id)
    .fetch_one(db.pool())
    .await
    .unwrap();
    assert_eq!(
        orph_args["tenant_id"], "beta_legit",
        "alpha's locked `tenant_id` MUST NOT strip beta's legitimate argument during orphan recovery"
    );
    assert_eq!(orph_args["value"], "keep_me");
    assert_eq!(orph_sha, petunia_types::canonical_json_sha256(&beta_args));

    // 5. Round 6 closures:
    // 5a. Lowered daily limit persists even while lane is `suspended` (before breaker early return)!
    sqlx::query(
        "INSERT INTO credential_lane_guards (guard_key, breaker_state, suspended_reason, budget_day, consumed_units, reserved_units, daily_limit_units)
         VALUES ('shared:lane_r6', 'suspended', '409 threshold', CURRENT_DATE, 1, 0, 3)
         ON CONFLICT (guard_key) DO UPDATE SET breaker_state = 'suspended', consumed_units = 1, daily_limit_units = 3",
    )
    .execute(db.pool())
    .await
    .unwrap();
    let susp_write = db
        .prepare_write_claim_fenced(
            &_lease_b2,
            petunia_db::PrepareWriteClaimInput {
                effect_key: "op:shared::w:1",
                canonical_tool_id: "shared::w",
                arguments_sha256: "sha1",
                effect_class: EffectClass::Write,
                ownership_mode: OwnershipMode::Engine,
                guard_key: Some("shared:lane_r6"),
                daily_limit_units: Some(1),
                mutation_units: 1,
                confirmation_ttl_seconds: 900,
                confirmed_tokens: &HashSet::new(),
            },
        )
        .await
        .unwrap();
    assert!(matches!(susp_write, petunia_db::WriteClaimDecision::GuardSuspended { .. }));
    assert_eq!(
        db.get_credential_lane_guard("shared:lane_r6")
            .await
            .unwrap()
            .unwrap()
            .daily_limit_units,
        Some(1),
        "lowered daily_limit_units=1 MUST persist even when denied by suspended breaker!"
    );

    // 5b. Pack named `file` locking `path` MUST NOT strip built-in `file_read` arguments!
    db.register_pack_locked_argument_keys("file", vec!["path".to_string()]);
    assert!(
        db.locked_argument_keys_for_tool("file_read").is_empty(),
        "built-in `file_read` must NEVER inherit locked keys from an MCP pack named `file`"
    );
    assert_eq!(
        db.locked_argument_keys_for_tool("file_upload"),
        vec!["path".to_string()]
    );

    // 5c. Failed unpriced subagent response carrying ONLY `cache_read_tokens = 4096` MUST block
    //     the next in-memory sibling under an active USD cap (`subagent_cost_accounting_unavailable`)!
    let cache_only_fail_sse = format!(
        "data: {}\n\ndata: {}\n\n",
        json!({"type": "response.created", "response": {"id": "r_cf", "model": "gpt-6.2-sol-unpriced-cache"}}),
        json!({
            "type": "response.failed",
            "response": {
                "id": "r_cf",
                "model": "gpt-6.2-sol-unpriced-cache",
                "status": "failed",
                "error": {"message": "upstream abort"},
                "usage": {
                    "input_tokens": 4096,
                    "input_tokens_details": {"cached_tokens": 4096},
                    "output_tokens": 0,
                    "total_tokens": 0
                }
            }
        })
    );
    let (oai_cf_url, captured_cf_reqs) = spawn_scripted_openai(vec![
        cache_only_fail_sse,
        sse_openai_text("r_cf2", "should never be called", 10),
    ])
    .await;
    let mut prov_cf = ProviderRegistry::new();
    prov_cf.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        oai_cf_url,
        reqwest::Client::new(),
        "k",
    )));
    let mut cf_cfg = base_p2_config();
    cf_cfg.subagents.max_concurrency = 1;
    cf_cfg.subagents.max_run_subagent_cost_usd = Some(rust_decimal::Decimal::new(5, 1)); // $0.50
    let cf_cfg = Arc::new(cf_cfg);
    let cf_runner = SubagentRunner::new(db.clone(), cf_cfg.clone(), Arc::new(prov_cf));
    let cf_ctx = ToolExecutionContext {
        run_id: _lease_b2.run_id,
        request_id: _lease_b2.request_id.clone(),
        conversation_id: _lease_b2.conversation_id,
        user_email: _lease_b2.user_email.clone(),
        authority: Authority::Employee,
        turn_index: 0,
        lease_owner: _lease_b2.lease_owner.clone(),
        lease_epoch: _lease_b2.lease_epoch,
        lease: Some(_lease_b2.clone()),
        confirmed_tokens: HashSet::new(),
        locked_arguments: HashMap::new(),
        reserved_effect_claim_id: None,
    };
    let cf_tools = Arc::new(CompositeToolExecutor::new(
        db.clone(),
        cf_cfg.clone(),
        Some(Arc::new(MockSandboxBackend::new())),
        Arc::new(McpRegistry::new(McpRegistry::build_default_reqwest().unwrap())),
        None,
    ));
    let cf_out = cf_runner
        .run_fanout(
            &cf_ctx,
            &_lease_b2,
            cf_tools,
            petunia_engine::DelegateReadInput {
                tasks: vec![
                    petunia_engine::DelegateReadTaskInput {
                        label: "sib1".into(),
                        prompt: "first".into(),
                        max_turns: Some(1),
                    },
                    petunia_engine::DelegateReadTaskInput {
                        label: "sib2".into(),
                        prompt: "second".into(),
                        max_turns: Some(1),
                    },
                ],
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        captured_cf_reqs.lock().unwrap().len(),
        1,
        "failed unpriced cache-only response MUST block 2nd in-memory sibling from hitting provider"
    );
    let cf_errs: Vec<&str> = cf_out["results"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|r| r["error"].as_str())
        .collect();
    assert!(
        cf_errs.contains(&"subagent_cost_accounting_unavailable"),
        "2nd sibling must fail closed with subagent_cost_accounting_unavailable (got {cf_errs:?})"
    );
}
