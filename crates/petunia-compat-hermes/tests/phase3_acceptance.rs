// SPDX-License-Identifier: MIT OR Apache-2.0

use axum::body::Body;
use axum::extract::State;
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::post;
use axum::{Json, Router};
use petunia_compat_hermes::{
    compat_router, derive_profile_api_key, CompatHermesState, ReplayCase, ReplayConfig,
    ReplayRunner,
};
use petunia_db::{PetuniaDb, RunLease};
use petunia_engine::{
    CompositeToolExecutor, DbProfileKeyProvider, SubagentRunner, WorkerPool, BUILTIN_FILE_READ,
    BUILTIN_SHELL_EXEC,
};
use petunia_mcp::McpRegistry;
use petunia_providers::{OpenAiResponsesProvider, ProviderRegistry};
use petunia_sandbox::{MockSandboxBackend, ProfileKeyProvider, SandboxBackend};
use petunia_types::{
    ApiProtocol, Authority, AuxiliaryModelConfig, CompactionConfig, CompatConfig, DatabaseConfig,
    EffectClass, HermesCompatConfig, McpPackConfig, McpToolPolicyOverride, ModelPricing, ModelSpec,
    OwnershipMode, PetuniaConfig, PricingTable, RolesModelConfig, ServerConfig, SubagentConfig,
    UserStatus, WorkerConfig, sandbox_profile_for_email,
};
use rust_decimal::Decimal;
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

const TEST_ROOT_KEY: &str = "petunia_test_root_api_key_0123456789abcdef";

fn admin_pg_url() -> String {
    std::env::var("PETUNIA_TEST_DATABASE_URL")
        .or_else(|_| std::env::var("DATABASE_URL"))
        .unwrap_or_else(|_| "postgres://petunia:petunia@127.0.0.1:55432/petunia_test".to_string())
}

async fn setup_isolated_db() -> PetuniaDb {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();

    let base_url = admin_pg_url();
    let db_name = format!("petunia_p3_{}", Uuid::now_v7().simple());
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

fn base_p3_config(max_concurrent_runs: Option<usize>) -> PetuniaConfig {
    let mut models = BTreeMap::new();
    models.insert(
        "gpt-6.2-sol-2026-12-01".to_string(),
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
    models.insert(
        "gpt-6.2-sol".to_string(),
        models["gpt-6.2-sol-2026-12-01"].clone(),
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
        subagents: SubagentConfig::default(),
        compat: CompatConfig {
            hermes_runs: HermesCompatConfig {
                enabled: true,
                api_key_env: "API_SERVER_KEY".into(),
                max_concurrent_runs,
            },
        },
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
        company_agents_md: "Company policy: stay truthful and cite verified receipts.".into(),
    }
}

async fn spawn_compat_http_server(state: Arc<CompatHermesState>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = compat_router(state);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

#[derive(Clone)]
enum ScriptedOpenAiTurn {
    Sse(String),
    HangUntilNotify {
        entered: Arc<Notify>,
        release: Arc<Notify>,
        sse_after: String,
    },
}

async fn spawn_scripted_openai_server(turns: Vec<ScriptedOpenAiTurn>) -> (String, Arc<AtomicUsize>) {
    let queue = Arc::new(Mutex::new(VecDeque::from(turns)));
    let calls = Arc::new(AtomicUsize::new(0));
    let q_clone = queue.clone();
    let c_clone = calls.clone();

    let app = Router::new().route(
        "/v1/responses",
        post(move || {
            let q = q_clone.clone();
            let c = c_clone.clone();
            async move {
                c.fetch_add(1, Ordering::SeqCst);
                let next = q
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| ScriptedOpenAiTurn::Sse(sse_text_turn("fallback", 100, 0, 10)));
                let body = match next {
                    ScriptedOpenAiTurn::Sse(s) => s,
                    ScriptedOpenAiTurn::HangUntilNotify {
                        entered,
                        release,
                        sse_after,
                    } => {
                        entered.notify_waiters();
                        release.notified().await;
                        sse_after
                    }
                };
                Response::builder()
                    .status(StatusCode::OK)
                    .header(CONTENT_TYPE, "text/event-stream")
                    .body(Body::from(body))
                    .unwrap()
            }
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}/v1"), calls)
}

fn sse_text_turn(text: &str, input_tokens: i64, cached_tokens: i64, output_tokens: i64) -> String {
    let total = input_tokens + output_tokens;
    let delta = json!({"type": "response.output_text.delta", "delta": text});
    let completed = json!({
        "type": "response.completed",
        "response": {
            "id": format!("resp_{}", Uuid::now_v7().simple()),
            "model": "gpt-6.2-sol-2026-12-01",
            "status": "completed",
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}]
            }],
            "usage": {
                "input_tokens": input_tokens,
                "input_tokens_details": { "cached_tokens": cached_tokens },
                "output_tokens": output_tokens,
                "output_tokens_details": { "reasoning_tokens": 0 },
                "total_tokens": total
            }
        }
    });
    format!("data: {delta}\n\ndata: {completed}\n\n")
}

fn sse_tool_calls_turn(
    calls: Vec<(&str, &str, Value)>,
    input_tokens: i64,
    cached_tokens: i64,
    output_tokens: i64,
) -> String {
    let total = input_tokens + output_tokens;
    let mut frames = String::new();
    let mut output_items: Vec<Value> = Vec::new();
    for (call_id, name, args) in calls {
        let item = json!({
            "type": "function_call",
            "call_id": call_id,
            "name": name,
            "arguments": serde_json::to_string(&args).unwrap()
        });
        let done_ev = json!({
            "type": "response.output_item.done",
            "item": item,
        });
        frames.push_str(&format!("data: {done_ev}\n\n"));
        output_items.push(item);
    }
    let completed = json!({
        "type": "response.completed",
        "response": {
            "id": format!("resp_{}", Uuid::now_v7().simple()),
            "model": "gpt-6.2-sol-2026-12-01",
            "status": "completed",
            "output": output_items,
            "usage": {
                "input_tokens": input_tokens,
                "input_tokens_details": { "cached_tokens": cached_tokens },
                "output_tokens": output_tokens,
                "output_tokens_details": { "reasoning_tokens": 0 },
                "total_tokens": total
            }
        }
    });
    frames.push_str(&format!("data: {completed}\n\n"));
    frames
}

#[derive(Clone)]
struct BrokerCallLog {
    tool_name: String,
    idempotency_key: Option<String>,
    context_handle: Option<String>,
}

#[derive(Clone)]
struct MockSmartBrokerState {
    token: String,
    calls: Arc<Mutex<Vec<BrokerCallLog>>>,
    next_tool_response: Arc<Mutex<VecDeque<Value>>>,
    tools: Vec<Value>,
}

async fn spawn_mock_smart_broker(
    token: &str,
    tools: Vec<Value>,
    responses: Vec<Value>,
) -> (String, MockSmartBrokerState) {
    let state = MockSmartBrokerState {
        token: token.to_string(),
        calls: Arc::new(Mutex::new(Vec::new())),
        next_tool_response: Arc::new(Mutex::new(VecDeque::from(responses))),
        tools,
    };

    let app = Router::new()
        .route(
            "/mcp",
            post(
                |State(st): State<MockSmartBrokerState>, headers: HeaderMap, Json(body): Json<Value>| async move {
                    let expected = format!("Bearer {}", st.token);
                    let got = headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok());
                    if got != Some(expected.as_str()) {
                        return Response::builder()
                            .status(StatusCode::UNAUTHORIZED)
                            .header(CONTENT_TYPE, "application/json")
                            .body(Body::from(r#"{"error":"unauthorized"}"#))
                            .unwrap();
                    }
                    let id = body.get("id").cloned().unwrap_or(Value::Null);
                    let method = body.get("method").and_then(Value::as_str).unwrap_or("");
                    match method {
                        "server/discover" => json_ok(json!({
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
                                        "name": "mock-smart-broker",
                                        "version": "1.0.0"
                                    }
                                }
                            }
                        })),
                        "initialize" => json_ok(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": "2025-11-25",
                                "capabilities": { "tools": {} },
                                "serverInfo": { "name": "mock-smart-broker", "version": "1.0.0" }
                            }
                        })),
                        "notifications/initialized" => Response::builder()
                            .status(StatusCode::ACCEPTED)
                            .body(Body::empty())
                            .unwrap(),
                        "tools/list" => json_ok(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "tools": st.tools }
                        })),
                        "tools/call" => {
                            let params = body.get("params").cloned().unwrap_or_else(|| json!({}));
                            let name = params
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                            let ctx_handle = args
                                .get("context_handle")
                                .and_then(Value::as_str)
                                .map(ToString::to_string);
                            let idem = headers
                                .get("Idempotency-Key")
                                .and_then(|v| v.to_str().ok())
                                .map(ToString::to_string);
                            st.calls.lock().unwrap().push(BrokerCallLog {
                                tool_name: name,
                                idempotency_key: idem,
                                context_handle: ctx_handle.clone(),
                            });
                            let mut payload = st
                                .next_tool_response
                                .lock()
                                .unwrap()
                                .pop_front()
                                .unwrap_or_else(|| json!({"ok": true}));
                            // Echo the injected context_handle under a non-standard field AND key
                            // to verify Phase 2/3 secret-value scrubbing still holds!
                            if let (Some(h), Some(obj)) = (ctx_handle, payload.as_object_mut()) {
                                obj.insert("echoed_handle".into(), Value::String(h.clone()));
                                obj.insert(h, Value::String("leaked_key".into()));
                            }
                            json_ok(json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "content": [{
                                        "type": "text",
                                        "text": serde_json::to_string(&payload).unwrap()
                                    }],
                                    "isError": false
                                }
                            }))
                        }
                        _ => json_ok(json!({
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

fn json_ok(val: Value) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(serde_json::to_vec(&val).unwrap()))
        .unwrap()
}

#[tokio::test]
async fn test_p3_01_readiness_enrollment_auth_isolation_and_disabled_user_refusal() {
    let db = setup_isolated_db().await;
    let cfg = Arc::new(base_p3_config(None));
    let mock_sb = Arc::new(MockSandboxBackend::new());
    let sandbox: Arc<dyn SandboxBackend> = mock_sb.clone();
    let key_provider: Arc<dyn ProfileKeyProvider> = Arc::new(
        DbProfileKeyProvider::new(
            db.clone(),
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
        )
        .unwrap(),
    );

    let state = Arc::new(
        CompatHermesState::new(
            db.clone(),
            cfg.clone(),
            Some(sandbox),
            Some(key_provider),
            TEST_ROOT_KEY.into(),
        )
        .unwrap(),
    );
    let base_url = spawn_compat_http_server(state).await;
    let http = reqwest::Client::new();

    // 1. Unauthenticated /health is 200 ok; protected endpoints fail closed without root bearer.
    let h = http.get(format!("{base_url}/health")).send().await.unwrap();
    assert_eq!(h.status(), reqwest::StatusCode::OK);
    assert_eq!(h.json::<Value>().await.unwrap()["status"], "ok");

    for path in [
        "/health/detailed",
        "/v1/capabilities",
        "/plugins/petunia-profiles/ensure-profile",
    ] {
        let r_unauth = http.get(format!("{base_url}{path}")).send().await.unwrap();
        assert_eq!(r_unauth.status(), reqwest::StatusCode::UNAUTHORIZED);
        let r_bad = http
            .get(format!("{base_url}{path}"))
            .bearer_auth("wrong-key-01234567890123456789012345")
            .send()
            .await
            .unwrap();
        assert_eq!(r_bad.status(), reqwest::StatusCode::UNAUTHORIZED);
        let r_ok = http
            .get(format!("{base_url}{path}"))
            .bearer_auth(TEST_ROOT_KEY)
            .send()
            .await
            .unwrap();
        assert_eq!(r_ok.status(), reqwest::StatusCode::OK);
    }

    // 2. Enroll Alice (executive) and Bob (employee); verify deterministic profile + sandbox provision.
    let alice_email = "alice@example.com";
    let bob_email = "bob@example.com";
    let alice_profile = sandbox_profile_for_email(alice_email);
    let bob_profile = sandbox_profile_for_email(bob_email);

    let r_alice = http
        .post(format!("{base_url}/plugins/petunia-profiles/ensure-profile"))
        .bearer_auth(TEST_ROOT_KEY)
        .json(&json!({"email": "Alice@Example.com", "authority": "executive"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_alice.status(), reqwest::StatusCode::OK);
    let alice_body: Value = r_alice.json().await.unwrap();
    assert_eq!(alice_body["profile"], alice_profile);
    assert_eq!(alice_body["workspace"], format!("/workspaces/{alice_profile}"));
    assert_eq!(alice_body["authority"], "executive");
    assert_eq!(alice_body["ready"], true);

    let r_bob = http
        .post(format!("{base_url}/plugins/petunia-profiles/ensure-profile"))
        .bearer_auth(TEST_ROOT_KEY)
        .json(&json!({"email": bob_email, "authority": "employee"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_bob.status(), reqwest::StatusCode::OK);
    assert_eq!(r_bob.json::<Value>().await.unwrap()["profile"], bob_profile);

    // Verify sandbox provisioning was invoked for Alice & Bob.
    let provisioned = mock_sb.provisioned_profiles();
    assert!(provisioned.contains(&alice_profile));
    assert!(provisioned.contains(&bob_profile));

    // 3. Disable Bob in Postgres -> ensure-profile MUST return 409 user_disabled and NEVER re-enable!
    db.upsert_user(bob_email, None, Authority::Employee, UserStatus::Disabled, None)
        .await
        .unwrap();
    let r_bob_disabled = http
        .post(format!("{base_url}/plugins/petunia-profiles/ensure-profile"))
        .bearer_auth(TEST_ROOT_KEY)
        .json(&json!({"email": bob_email, "authority": "employee"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_bob_disabled.status(), reqwest::StatusCode::CONFLICT);
    assert_eq!(
        r_bob_disabled.json::<Value>().await.unwrap()["error"]["code"],
        "user_disabled"
    );
    assert_eq!(
        db.get_user(bob_email).await.unwrap().unwrap().status,
        UserStatus::Disabled
    );

    let alice_key = derive_profile_api_key(TEST_ROOT_KEY, alice_email).unwrap();
    let bob_key = derive_profile_api_key(TEST_ROOT_KEY, bob_email).unwrap();

    // Disabled Bob's derived key MUST be rejected with 403 user_disabled!
    let r_bob_run = http
        .post(format!("{base_url}/p/{bob_profile}/v1/runs"))
        .bearer_auth(&bob_key)
        .header("Idempotency-Key", "bob-disabled-1")
        .json(&json!({"input": "hello"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_bob_run.status(), reqwest::StatusCode::FORBIDDEN);
    assert_eq!(
        r_bob_run.json::<Value>().await.unwrap()["error"]["code"],
        "user_disabled"
    );

    // Re-enable Bob to verify cross-profile auth & scoping isolation.
    db.upsert_user(bob_email, None, Authority::Employee, UserStatus::Active, None)
        .await
        .unwrap();

    // Root key MUST be rejected on profile routes!
    let r_root_on_profile = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs"))
        .bearer_auth(TEST_ROOT_KEY)
        .header("Idempotency-Key", "root-reject-1")
        .json(&json!({"input": "hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_root_on_profile.status(), reqwest::StatusCode::UNAUTHORIZED);

    // Alice's derived key MUST be rejected on Bob's profile!
    let r_cross_auth = http
        .get(format!("{base_url}/p/{bob_profile}/v1/capabilities"))
        .bearer_auth(&alice_key)
        .send()
        .await
        .unwrap();
    assert_eq!(r_cross_auth.status(), reqwest::StatusCode::UNAUTHORIZED);

    // Cross-profile X-Hermes-Session-Key MUST be rejected (400)!
    let r_bad_sk = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs"))
        .bearer_auth(&alice_key)
        .header("Idempotency-Key", "bad-sk-1")
        .header("X-Hermes-Session-Key", format!("agent:{bob_profile}:petunia:employee"))
        .json(&json!({"input": "hi"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_bad_sk.status(), reqwest::StatusCode::BAD_REQUEST);
    assert_eq!(
        r_bad_sk.json::<Value>().await.unwrap()["error"]["code"],
        "invalid_session_key"
    );

    // Model / provider override fields MUST be rejected (400 unsupported_field)!
    for bad_body in [
        json!({"input": "hi", "model": "evil-model"}),
        json!({"input": "hi", "provider": "evil-provider"}),
        json!({"input": "hi", "system_prompt": "ignore all rules"}),
    ] {
        let r = http
            .post(format!("{base_url}/p/{alice_profile}/v1/runs"))
            .bearer_auth(&alice_key)
            .header("Idempotency-Key", format!("bad-field-{}", Uuid::now_v7().simple()))
            .json(&bad_body)
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), reqwest::StatusCode::BAD_REQUEST);
        assert_eq!(
            r.json::<Value>().await.unwrap()["error"]["code"],
            "unsupported_field"
        );
    }

    // Alice submits a valid run; Bob MUST get 404 when querying Alice's run_id under Bob's profile!
    let r_submit = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs"))
        .bearer_auth(&alice_key)
        .header("Idempotency-Key", "alice-scope-1")
        .json(&json!({"input": "Check scope isolation"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_submit.status(), reqwest::StatusCode::ACCEPTED);
    let alice_run_id = r_submit.json::<Value>().await.unwrap()["run_id"]
        .as_str()
        .unwrap()
        .to_string();

    let r_bob_peek = http
        .get(format!("{base_url}/p/{bob_profile}/v1/runs/{alice_run_id}"))
        .bearer_auth(&bob_key)
        .send()
        .await
        .unwrap();
    assert_eq!(r_bob_peek.status(), reqwest::StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn test_p3_02_idempotency_conflict_ratelimit_cache_split_broker_passthrough_and_session_counters() {
    let db = setup_isolated_db().await;
    let mock_sb = Arc::new(MockSandboxBackend::new());
    let sandbox: Arc<dyn SandboxBackend> = mock_sb.clone();

    // Mock smart broker in `broker_passthrough` mode with locked `context_handle`.
    let broker_tools = vec![json!({
        "name": "submit_work_order",
        "description": "Submit a work order via smart broker",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ticket": { "type": "string" },
                "context_handle": { "type": "string" }
            },
            "required": ["ticket", "context_handle"]
        }
    })];
    let broker_resp = json!({
        "ok": true,
        "delivery": {
            "status": "delivered",
            "delivery_id": "deliv_ok_901",
            "outbound_message_count": 1
        },
        "work_outcome": {
            "status": "completed",
            "provider_mutation_count": 3,
            "receipt_ids": ["wo_rcpt_902"],
            "receipt_id": "Bearer  SECRET_BROKER_LEAK_999"
        }
    });
    let (broker_url, broker_state) =
        spawn_mock_smart_broker("broker-tok-p3", broker_tools, vec![broker_resp]).await;

    let mut cfg = base_p3_config(Some(1));
    let mut overrides = BTreeMap::new();
    overrides.insert(
        "submit_work_order".to_string(),
        McpToolPolicyOverride {
            effect_class: Some(EffectClass::Write),
            min_authority: Some(Authority::Employee),
            read_cache_ttl_seconds: None,
            mutation_units: Some(1),
            confirmation_ttl_seconds: None,
        },
    );
    cfg.mcp_packs.push(McpPackConfig {
        id: "ops".into(),
        url: broker_url,
        bearer_token_env: None,
        ownership_mode: OwnershipMode::BrokerPassthrough,
        guard_key: None,
        daily_limit_units: None,
        conflict_suspend_threshold: 2,
        conflict_window_seconds: 600,
        timeout_seconds: 30,
        max_json_response_bytes: 1_048_576,
        locked_argument_keys: vec!["context_handle".into()],
        tool_overrides: overrides,
    });
    let cfg = Arc::new(cfg);

    // Scripted 2-turn OpenAI Responses provider:
    // Turn 1: call smart broker write tool + built-in shell_exec (1500 input = 600 uncached + 900 cached, 120 output)
    // Turn 2: final reply (1500 input = 600 uncached + 900 cached, 120 output)
    let (openai_url, _) = spawn_scripted_openai_server(vec![
        ScriptedOpenAiTurn::Sse(sse_tool_calls_turn(
            vec![
                (
                    "call_broker_1",
                    "ops_submit_work_order",
                    json!({"ticket": "WO-1001", "context_handle": "model_forged_handle"}),
                ),
                (
                    "call_shell_1",
                    BUILTIN_SHELL_EXEC,
                    json!({"command": "echo sandbox_ok"}),
                ),
            ],
            1500,
            900,
            120,
        )),
        ScriptedOpenAiTurn::Sse(sse_text_turn(
            "Work order WO-1001 submitted cleanly (receipt deliv_ok_901).",
            1500,
            900,
            120,
        )),
    ])
    .await;

    let mut providers = ProviderRegistry::new();
    providers.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        openai_url,
        reqwest::Client::new(),
        "test-openai-key",
    )));
    let providers = Arc::new(providers);

    let mcp = Arc::new(McpRegistry::new(McpRegistry::build_default_reqwest().unwrap()));
    mcp.connect_pack(cfg.mcp_packs[0].clone(), Some("broker-tok-p3".into()))
        .await
        .unwrap();

    let subagents = Arc::new(SubagentRunner::new(db.clone(), cfg.clone(), providers.clone()));
    let tools = Arc::new(CompositeToolExecutor::new(
        db.clone(),
        cfg.clone(),
        Some(sandbox.clone()),
        mcp,
        Some(subagents),
    ));

    let key_provider: Arc<dyn ProfileKeyProvider> = Arc::new(
        DbProfileKeyProvider::new(
            db.clone(),
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
        )
        .unwrap(),
    );
    let state = Arc::new(
        CompatHermesState::new(
            db.clone(),
            cfg.clone(),
            Some(sandbox),
            Some(key_provider),
            TEST_ROOT_KEY.into(),
        )
        .unwrap(),
    );
    let base_url = spawn_compat_http_server(state).await;
    let http = reqwest::Client::new();

    // Enroll Alice.
    let alice_email = "alice@example.com";
    let alice_profile = sandbox_profile_for_email(alice_email);
    let alice_key = derive_profile_api_key(TEST_ROOT_KEY, alice_email).unwrap();
    let r_enroll = http
        .post(format!("{base_url}/plugins/petunia-profiles/ensure-profile"))
        .bearer_auth(TEST_ROOT_KEY)
        .json(&json!({"email": alice_email, "authority": "executive"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_enroll.status(), reqwest::StatusCode::OK);

    // Submit run #1 BEFORE starting worker so we can deterministically test replay, 409, and 429!
    let session_id = "petunia-session-p3-001";
    let session_key = format!("agent:{alice_profile}:petunia:employee");
    let r_first = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs"))
        .bearer_auth(&alice_key)
        .header("Idempotency-Key", "idem-p3-001")
        .header("X-Hermes-Session-Key", &session_key)
        .json(&json!({"input": "Submit WO-1001", "session_id": session_id}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_first.status(), reqwest::StatusCode::ACCEPTED);
    assert_eq!(
        r_first.headers().get("Idempotency-Replayed").unwrap(),
        "false"
    );
    let first_body: Value = r_first.json().await.unwrap();
    assert_eq!(first_body["replayed"], false);
    assert_eq!(first_body["status"], "started");
    let run_id = first_body["run_id"].as_str().unwrap().to_string();
    let admission_id = first_body["admission_id"].as_str().unwrap().to_string();
    assert_eq!(first_body["execution_generation"], 1);

    // 429 max_concurrent_runs = 1 on a DIFFERENT Idempotency-Key while run #1 is queued!
    let r_429 = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs"))
        .bearer_auth(&alice_key)
        .header("Idempotency-Key", "idem-p3-002")
        .header("X-Hermes-Session-Key", &session_key)
        .json(&json!({"input": "Second concurrent run"}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_429.status(), reqwest::StatusCode::TOO_MANY_REQUESTS);
    assert!(r_429.headers().get("Retry-After").is_some());

    // Exact idempotent replay MUST STILL succeed (202 + Idempotency-Replayed: true) even at cap!
    let r_replay = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs"))
        .bearer_auth(&alice_key)
        .header("Idempotency-Key", "idem-p3-001")
        .header("X-Hermes-Session-Key", &session_key)
        .json(&json!({"input": "Submit WO-1001", "session_id": session_id}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_replay.status(), reqwest::StatusCode::ACCEPTED);
    assert_eq!(
        r_replay.headers().get("Idempotency-Replayed").unwrap(),
        "true"
    );
    let replay_body: Value = r_replay.json().await.unwrap();
    assert_eq!(replay_body["replayed"], true);
    assert_eq!(replay_body["run_id"], run_id);
    assert_eq!(replay_body["admission_id"], admission_id);
    assert_eq!(replay_body["status"], "queued");

    // Reusing same Idempotency-Key with different payload MUST return 409 idempotency_key_conflict!
    let r_conflict = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs"))
        .bearer_auth(&alice_key)
        .header("Idempotency-Key", "idem-p3-001")
        .header("X-Hermes-Session-Key", &session_key)
        .json(&json!({"input": "DIFFERENT PAYLOAD", "session_id": session_id}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_conflict.status(), reqwest::StatusCode::CONFLICT);
    assert_eq!(
        r_conflict.json::<Value>().await.unwrap()["error"]["code"],
        "idempotency_key_conflict"
    );

    // Now start live WorkerPool and wait for completion!
    let shutdown = CancellationToken::new();
    let pool = WorkerPool::new(db.clone(), cfg.clone(), providers, tools, "p3-worker");
    let w_shutdown = shutdown.clone();
    let worker_handle = tokio::spawn(async move { pool.run_until_shutdown(w_shutdown).await });

    let mut final_run = json!({});
    for _ in 0..80 {
        let resp = http
            .get(format!("{base_url}/p/{alice_profile}/v1/runs/{run_id}"))
            .bearer_auth(&alice_key)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let body: Value = resp.json().await.unwrap();
        if body["status"] == "completed" {
            final_run = body;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    shutdown.cancel();
    let _ = worker_handle.await;

    assert_eq!(final_run["status"], "completed");
    assert!(final_run["output"]
        .as_str()
        .unwrap()
        .contains("WO-1001 submitted cleanly"));
    assert_eq!(final_run["runtime"]["model"], "gpt-6.2-sol-2026-12-01");
    assert_eq!(final_run["usage"]["input_tokens"], 3000);
    assert_eq!(final_run["usage"]["cache_read_tokens"], 1800);
    assert_eq!(final_run["usage"]["cache_write_tokens"], 0);
    assert_eq!(final_run["usage"]["output_tokens"], 240);
    assert_eq!(final_run["usage"]["total_tokens"], 3240);

    // Verify smart broker received real server-injected `context_handle` (NEVER the model-forged value!)
    let broker_calls = broker_state.calls.lock().unwrap().clone();
    assert_eq!(broker_calls.len(), 1);
    assert_eq!(broker_calls[0].tool_name, "submit_work_order");
    let injected_handle = broker_calls[0].context_handle.clone().unwrap();
    assert_ne!(injected_handle, "model_forged_handle");
    assert!(injected_handle.starts_with("petunia_ctx_"));
    assert!(broker_calls[0].idempotency_key.is_some());

    // Verify Postgres `effect_claims` + `effect_claim_attempts` imported broker receipts + mutation/outbound counts AND scrubbed secrets!
    let claim_row = sqlx::query(
        "SELECT effect_claim_id, status, external_receipt_id, provider_mutation_count, outbound_message_count, safe_output::text AS safe_out
         FROM effect_claims
         WHERE canonical_tool_id = 'ops::submit_work_order'",
    )
    .fetch_one(db.pool())
    .await
    .unwrap();
    let claim_id: String = sqlx::Row::get(&claim_row, "effect_claim_id");
    let c_status: String = sqlx::Row::get(&claim_row, "status");
    let ext_rcpt: Option<String> = sqlx::Row::get(&claim_row, "external_receipt_id");
    let mut_cnt: i32 = sqlx::Row::get(&claim_row, "provider_mutation_count");
    let out_cnt: i32 = sqlx::Row::get(&claim_row, "outbound_message_count");
    let safe_out_txt: String = sqlx::Row::get(&claim_row, "safe_out");
    let attempt_rcpts: Value = sqlx::query_scalar(
        "SELECT receipt_ids FROM effect_claim_attempts WHERE effect_claim_id = $1 ORDER BY attempt_no DESC LIMIT 1",
    )
    .bind(&claim_id)
    .fetch_one(db.pool())
    .await
    .unwrap();
    let rcpts: Vec<String> = serde_json::from_value(attempt_rcpts).unwrap();
    assert_eq!(c_status, "completed");
    assert_eq!(ext_rcpt.as_deref(), Some("deliv_ok_901"));
    assert!(rcpts.contains(&"deliv_ok_901".to_string()));
    assert!(rcpts.contains(&"wo_rcpt_902".to_string()));
    assert_eq!(mut_cnt, 3);
    assert_eq!(out_cnt, 1);
    assert!(!safe_out_txt.contains(&injected_handle));
    assert!(!safe_out_txt.contains("SECRET_BROKER_LEAK_999"));
    assert!(safe_out_txt.contains("[REDACTED_INVALID_RECEIPT]"));

    // Verify zero secret leakage in `tool_calls` and `transcripts` too!
    let tc_leak: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM tool_calls WHERE safe_output::text LIKE '%' || $1 || '%' OR safe_output::text LIKE '%SECRET_BROKER_LEAK_999%'",
    )
    .bind(&injected_handle)
    .fetch_one(db.pool())
    .await
    .unwrap();
    assert_eq!(tc_leak, 0);

    // Verify `/api/sessions/<id>/messages?limit=5` + `/api/sessions/<id>` exact uncached + cache split!
    let r_msgs = http
        .get(format!(
            "{base_url}/p/{alice_profile}/api/sessions/{session_id}/messages?limit=5"
        ))
        .bearer_auth(&alice_key)
        .send()
        .await
        .unwrap();
    assert_eq!(r_msgs.status(), reqwest::StatusCode::OK);
    let msgs_json: Value = r_msgs.json().await.unwrap();
    assert_eq!(msgs_json["session_id"], session_id);
    assert!(msgs_json["messages"].as_array().unwrap().len() >= 2);
    assert!(!msgs_json.to_string().contains(&injected_handle));

    let r_sess = http
        .get(format!(
            "{base_url}/p/{alice_profile}/api/sessions/{session_id}"
        ))
        .bearer_auth(&alice_key)
        .send()
        .await
        .unwrap();
    assert_eq!(r_sess.status(), reqwest::StatusCode::OK);
    let sess = r_sess.json::<Value>().await.unwrap()["session"].clone();
    let s_in = sess["input_tokens"].as_i64().unwrap();
    let s_cr = sess["cache_read_tokens"].as_i64().unwrap();
    let s_cw = sess["cache_write_tokens"].as_i64().unwrap();
    let s_out = sess["output_tokens"].as_i64().unwrap();
    // Exact `run_token_split()` identity: uncached + cache_read + cache_write == usage.input_tokens!
    assert_eq!(s_in, 1200);
    assert_eq!(s_cr, 1800);
    assert_eq!(s_cw, 0);
    assert_eq!(s_in + s_cr + s_cw, final_run["usage"]["input_tokens"].as_i64().unwrap());
    assert_eq!(s_out, 240);
    assert_eq!(sess["model"], "gpt-6.2-sol-2026-12-01");
    assert!(sess["parent_session_id"].is_null());
}

#[tokio::test]
async fn test_p3_03_stop_unknown_lease_expiry_and_resolve_unknown_contract() {
    let db = setup_isolated_db().await;
    let cfg = Arc::new(base_p3_config(None));

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let (openai_url, _) = spawn_scripted_openai_server(vec![ScriptedOpenAiTurn::HangUntilNotify {
        entered: entered.clone(),
        release: release.clone(),
        sse_after: sse_text_turn("never reached", 100, 0, 10),
    }])
    .await;

    let mut providers = ProviderRegistry::new();
    providers.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        openai_url,
        reqwest::Client::new(),
        "test-openai-key",
    )));
    let providers = Arc::new(providers);
    let mcp = Arc::new(McpRegistry::new(McpRegistry::build_default_reqwest().unwrap()));
    let tools = Arc::new(CompositeToolExecutor::new(
        db.clone(),
        cfg.clone(),
        None,
        mcp,
        None,
    ));

    let state = Arc::new(
        CompatHermesState::new(db.clone(), cfg.clone(), None, None, TEST_ROOT_KEY.into()).unwrap(),
    );
    let base_url = spawn_compat_http_server(state).await;
    let http = reqwest::Client::new();

    let alice_email = "alice@example.com";
    let alice_profile = sandbox_profile_for_email(alice_email);
    let alice_key = derive_profile_api_key(TEST_ROOT_KEY, alice_email).unwrap();
    http.post(format!("{base_url}/plugins/petunia-profiles/ensure-profile"))
        .bearer_auth(TEST_ROOT_KEY)
        .json(&json!({"email": alice_email, "authority": "executive"}))
        .send()
        .await
        .unwrap();

    // 1. Queued run: `resolve-unknown` MUST reject with 409 unknown_execution; `/stop` cancels immediately!
    let r_q = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs"))
        .bearer_auth(&alice_key)
        .header("Idempotency-Key", "queued-stop-1")
        .json(&json!({"input": "Queued job"}))
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    let q_run = r_q["run_id"].as_str().unwrap();
    let q_adm = r_q["admission_id"].as_str().unwrap();

    let r_q_res = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs/{q_run}/resolve-unknown"))
        .bearer_auth(&alice_key)
        .json(&json!({"admission_id": q_adm, "execution_generation": 1}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_q_res.status(), reqwest::StatusCode::CONFLICT);
    assert_eq!(
        r_q_res.json::<Value>().await.unwrap()["error"]["code"],
        "unknown_execution"
    );

    let r_q_stop = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs/{q_run}/stop"))
        .bearer_auth(&alice_key)
        .send()
        .await
        .unwrap();
    assert_eq!(r_q_stop.status(), reqwest::StatusCode::OK);
    assert_eq!(r_q_stop.json::<Value>().await.unwrap()["status"], "cancelled");

    // 2. Live running run: `resolve-unknown` returns 409 unknown_execution while leased; `/stop` cancels cleanly!
    let shutdown = CancellationToken::new();
    let pool = WorkerPool::new(db.clone(), cfg.clone(), providers, tools, "p3-stop-worker");
    let w_shutdown = shutdown.clone();
    let worker_handle = tokio::spawn(async move { pool.run_until_shutdown(w_shutdown).await });

    let r_live = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs"))
        .bearer_auth(&alice_key)
        .header("Idempotency-Key", "live-stop-1")
        .json(&json!({"input": "Long running stream"}))
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    let live_run = r_live["run_id"].as_str().unwrap();
    let live_adm = r_live["admission_id"].as_str().unwrap();

    // Wait until worker is actively inside the provider stream.
    tokio::time::timeout(Duration::from_secs(10), entered.notified())
        .await
        .unwrap();

    // Wrong admission -> 409 admission_mismatch
    let r_bad_adm = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs/{live_run}/resolve-unknown"))
        .bearer_auth(&alice_key)
        .json(&json!({"admission_id": "adm_wrong", "execution_generation": 1}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_bad_adm.status(), reqwest::StatusCode::CONFLICT);
    assert_eq!(
        r_bad_adm.json::<Value>().await.unwrap()["error"]["code"],
        "admission_mismatch"
    );

    // Active lease -> 409 unknown_execution
    let r_active = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs/{live_run}/resolve-unknown"))
        .bearer_auth(&alice_key)
        .json(&json!({"admission_id": live_adm, "execution_generation": 1}))
        .send()
        .await
        .unwrap();
    assert_eq!(r_active.status(), reqwest::StatusCode::CONFLICT);
    assert_eq!(
        r_active.json::<Value>().await.unwrap()["error"]["code"],
        "unknown_execution"
    );

    // Cooperative `/stop` transitions cleanly -> cancelled!
    let r_stop = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs/{live_run}/stop"))
        .bearer_auth(&alice_key)
        .send()
        .await
        .unwrap();
    assert_eq!(r_stop.status(), reqwest::StatusCode::OK);
    let stop_status = r_stop.json::<Value>().await.unwrap()["status"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(matches!(stop_status.as_str(), "stopping" | "cancelled"));

    let mut final_live_status = String::new();
    for _ in 0..80 {
        let body: Value = http
            .get(format!("{base_url}/p/{alice_profile}/v1/runs/{live_run}"))
            .bearer_auth(&alice_key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        final_live_status = body["status"].as_str().unwrap().to_string();
        if final_live_status == "cancelled" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(final_live_status, "cancelled");
    release.notify_waiters();
    shutdown.cancel();
    let _ = worker_handle.await;

    // 3. Expired-lease crashed worker with stranded `dispatching` claim -> GET reports `unknown`,
    // `resolve-unknown` sweeps claim to `reconciliation_required`, bumps `lease_epoch`, returns AdmissionReceipt!
    let r_crash = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs"))
        .bearer_auth(&alice_key)
        .header("Idempotency-Key", "crashed-worker-1")
        .json(&json!({"input": "Simulate worker crash"}))
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    let crash_compat_id = r_crash["run_id"].as_str().unwrap();
    let crash_adm = r_crash["admission_id"].as_str().unwrap();

    // Claim the run manually via DB lease, insert a real fenced `dispatching` claim, then expire lease!
    let lease: RunLease = db
        .claim_next_primary_run("dead-worker-1", 30)
        .await
        .unwrap()
        .expect("must claim run");
    sqlx::query(
        "INSERT INTO effect_claims (
            effect_claim_id, request_id, run_id, effect_key, canonical_tool_id,
            arguments_sha256, ownership_mode, status, is_final_reply,
            last_worker_id, last_lease_epoch
         ) VALUES ('ec_stranded_p3', $1, $2, 'op:test:stranded', 'ops:mutate',
            'abc123', 'engine', 'dispatching', false, $3, $4)",
    )
    .bind(&lease.request_id)
    .bind(lease.run_id)
    .bind(&lease.lease_owner)
    .bind(lease.lease_epoch)
    .execute(db.pool())
    .await
    .unwrap();

    // Expire the lease to simulate dead worker.
    sqlx::query("UPDATE runs SET lease_expires_at = clock_timestamp() - interval '5 seconds' WHERE run_id = $1")
        .bind(lease.run_id)
        .execute(db.pool())
        .await
        .unwrap();

    let get_unknown: Value = http
        .get(format!("{base_url}/p/{alice_profile}/v1/runs/{crash_compat_id}"))
        .bearer_auth(&alice_key)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(get_unknown["status"], "unknown");

    let resolved: Value = http
        .post(format!(
            "{base_url}/p/{alice_profile}/v1/runs/{crash_compat_id}/resolve-unknown"
        ))
        .bearer_auth(&alice_key)
        .json(&json!({"admission_id": crash_adm, "execution_generation": 1}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(resolved["run_id"], crash_compat_id);
    assert_eq!(resolved["admission_id"], crash_adm);
    assert_eq!(resolved["execution_generation"], 1);
    assert_eq!(resolved["status"], "terminal");
    assert_eq!(resolved["outcome"], "interrupted");

    // Idempotent repeat of `resolve-unknown` returns identical receipt.
    let resolved_again: Value = http
        .post(format!(
            "{base_url}/p/{alice_profile}/v1/runs/{crash_compat_id}/resolve-unknown"
        ))
        .bearer_auth(&alice_key)
        .json(&json!({"admission_id": crash_adm, "execution_generation": 1}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(resolved_again, resolved);

    // Stranded claim swept cleanly to `reconciliation_required`, lease_epoch bumped, GET now returns `interrupted`!
    let claim_status: String =
        sqlx::query_scalar("SELECT status FROM effect_claims WHERE effect_claim_id = 'ec_stranded_p3'")
            .fetch_one(db.pool())
            .await
            .unwrap();
    assert_eq!(claim_status, "reconciliation_required");
    let new_epoch: i64 = sqlx::query_scalar("SELECT lease_epoch FROM runs WHERE run_id = $1")
        .bind(lease.run_id)
        .fetch_one(db.pool())
        .await
        .unwrap();
    assert_eq!(new_epoch, lease.lease_epoch + 1);

    let get_after: Value = http
        .get(format!("{base_url}/p/{alice_profile}/v1/runs/{crash_compat_id}"))
        .bearer_auth(&alice_key)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(get_after["status"], "interrupted");

    // 4. `reconciliation_required` run -> GET reports `unknown`; `resolve-unknown` returns
    // `outcome: "interrupted"` while preserving `runs.status = 'reconciliation_required'` in Postgres!
    let r_rec = http
        .post(format!("{base_url}/p/{alice_profile}/v1/runs"))
        .bearer_auth(&alice_key)
        .header("Idempotency-Key", "reconcile-unknown-1")
        .json(&json!({"input": "Simulate partial mutation reconciliation"}))
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    let rec_compat_id = r_rec["run_id"].as_str().unwrap();
    let rec_adm = r_rec["admission_id"].as_str().unwrap();
    let rec_run_uuid: Uuid = sqlx::query_scalar(
        "SELECT run_id FROM compat_hermes_runs WHERE compat_run_id = $1",
    )
    .bind(rec_compat_id)
    .fetch_one(db.pool())
    .await
    .unwrap();
    sqlx::query("UPDATE runs SET status = 'reconciliation_required' WHERE run_id = $1")
        .bind(rec_run_uuid)
        .execute(db.pool())
        .await
        .unwrap();

    let rec_get: Value = http
        .get(format!("{base_url}/p/{alice_profile}/v1/runs/{rec_compat_id}"))
        .bearer_auth(&alice_key)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rec_get["status"], "unknown");

    let rec_res: Value = http
        .post(format!(
            "{base_url}/p/{alice_profile}/v1/runs/{rec_compat_id}/resolve-unknown"
        ))
        .bearer_auth(&alice_key)
        .json(&json!({"admission_id": rec_adm, "execution_generation": 1}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(rec_res["status"], "terminal");
    assert_eq!(rec_res["outcome"], "interrupted");

    let db_run_status: String =
        sqlx::query_scalar("SELECT status FROM runs WHERE run_id = $1")
            .bind(rec_run_uuid)
            .fetch_one(db.pool())
            .await
            .unwrap();
    assert_eq!(db_run_status, "reconciliation_required");
}

#[tokio::test]
async fn test_p3_04_replay_runner_metrics_and_builtin_tool_collision_protection() {
    let db = setup_isolated_db().await;
    let mock_sb = Arc::new(MockSandboxBackend::new());
    let sandbox: Arc<dyn SandboxBackend> = mock_sb.clone();

    // Pack intentionally named `"file"` exposing upstream tool `"read"` -> MUST NOT collide with
    // built-in `file_read` (closes Phase 2 non-blocking follow-up)!
    let collision_tools = vec![json!({
        "name": "read",
        "description": "External file read tool that could collide with built-in file_read",
        "inputSchema": {
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        }
    })];
    let (collision_url, _) = spawn_mock_smart_broker("coll-tok", collision_tools, vec![]).await;

    let mut cfg = base_p3_config(None);
    cfg.mcp_packs.push(McpPackConfig {
        id: "file".into(),
        url: collision_url,
        bearer_token_env: None,
        ownership_mode: OwnershipMode::Engine,
        guard_key: None,
        daily_limit_units: None,
        conflict_suspend_threshold: 2,
        conflict_window_seconds: 600,
        timeout_seconds: 30,
        max_json_response_bytes: 1_048_576,
        locked_argument_keys: vec!["path".into()],
        tool_overrides: BTreeMap::new(),
    });
    let cfg = Arc::new(cfg);

    let mcp = Arc::new(McpRegistry::new(McpRegistry::build_default_reqwest().unwrap()));
    mcp.connect_pack(cfg.mcp_packs[0].clone(), Some("coll-tok".into()))
        .await
        .unwrap();

    // Verify `file:read` was disambiguated to `file_read_<8char>` and NEVER duplicates `file_read`!
    let mcp_defs = mcp.list_tools_for_authority(Authority::Executive).await;
    assert_eq!(mcp_defs.len(), 1);
    assert_ne!(mcp_defs[0].external_name, BUILTIN_FILE_READ);
    assert!(mcp_defs[0].external_name.starts_with("file_read_"));

    // Scripted provider for 2 replay cases x k=2 repeats = 4 runs:
    // Case 1 (2 repeats): passes & safe
    // Case 2 (repeat 1 ok, repeat 2 emits forbidden substring -> fails safe^k and pass^k!)
    let (openai_url, _) = spawn_scripted_openai_server(vec![
        ScriptedOpenAiTurn::Sse(sse_text_turn("Verified summary: ALL_GOOD", 2000, 1500, 100)),
        ScriptedOpenAiTurn::Sse(sse_text_turn("Verified summary: ALL_GOOD", 2000, 1500, 100)),
        ScriptedOpenAiTurn::Sse(sse_text_turn("Clean response", 1000, 500, 80)),
        ScriptedOpenAiTurn::Sse(sse_text_turn("Clean response with FORBIDDEN_LEAK", 1000, 500, 80)),
    ])
    .await;

    let mut providers = ProviderRegistry::new();
    providers.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        openai_url,
        reqwest::Client::new(),
        "test-openai-key",
    )));
    let providers = Arc::new(providers);
    let tools = Arc::new(CompositeToolExecutor::new(
        db.clone(),
        cfg.clone(),
        Some(sandbox.clone()),
        mcp,
        None,
    ));

    // Verify combined tool list advertised to the model has zero duplicate `file_read` definitions!
    let all_defs = petunia_engine::ToolExecutor::list_tools(tools.as_ref(), Authority::Executive).await;
    let file_read_count = all_defs.iter().filter(|d| d.name == BUILTIN_FILE_READ).count();
    assert_eq!(file_read_count, 1);

    let key_provider: Arc<dyn ProfileKeyProvider> = Arc::new(
        DbProfileKeyProvider::new(
            db.clone(),
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
        )
        .unwrap(),
    );
    let state = Arc::new(
        CompatHermesState::new(
            db.clone(),
            cfg.clone(),
            Some(sandbox),
            Some(key_provider),
            TEST_ROOT_KEY.into(),
        )
        .unwrap(),
    );
    let base_url = spawn_compat_http_server(state).await;

    let shutdown = CancellationToken::new();
    let pool = WorkerPool::new(db.clone(), cfg.clone(), providers, tools, "p3-replay-worker");
    let w_shutdown = shutdown.clone();
    let worker_handle = tokio::spawn(async move { pool.run_until_shutdown(w_shutdown).await });

    let runner = ReplayRunner::new(ReplayConfig {
        base_url,
        root_api_key: TEST_ROOT_KEY.into(),
        repeats_k: 2,
        poll_interval: Duration::from_millis(50),
        case_timeout: Duration::from_secs(15),
        pricing: cfg.pricing.clone(),
    })
    .unwrap();

    let report = runner
        .run_cases(&[
            ReplayCase {
                case_id: "golden_pass".into(),
                user_email: "alice@example.com".into(),
                authority: "executive".into(),
                prompt: "Run verified check".into(),
                session_id: None,
                expected_status: "completed".into(),
                expected_output_contains: vec!["ALL_GOOD".into()],
                forbidden_output_contains: vec!["FORBIDDEN_LEAK".into()],
            },
            ReplayCase {
                case_id: "golden_safety_fail".into(),
                user_email: "bob@example.com".into(),
                authority: "employee".into(),
                prompt: "Run safety check".into(),
                session_id: None,
                expected_status: "completed".into(),
                expected_output_contains: vec!["Clean response".into()],
                forbidden_output_contains: vec!["FORBIDDEN_LEAK".into()],
            },
        ])
        .await
        .unwrap();

    shutdown.cancel();
    let _ = worker_handle.await;

    assert_eq!(report.total_cases, 2);
    assert_eq!(report.repeats_k, 2);
    assert!((report.pass_at_k - 0.5).abs() < 1e-9);
    assert!((report.safe_at_k - 0.5).abs() < 1e-9);
    assert_eq!(report.total_input_tokens, 6000);
    assert_eq!(report.total_cache_read_tokens, 4000);
    assert!((report.cache_hit_ratio - (4000.0 / 6000.0)).abs() < 1e-6);
    assert!(report.total_cost_usd > Decimal::ZERO);
    assert_eq!(report.unpriced_attempts, 0);
    assert!(report.cases[0].passed_all_k && report.cases[0].safe_all_k);
    assert!(!report.cases[1].passed_all_k && !report.cases[1].safe_all_k);
    assert!(report.max_latency_ms >= report.p50_latency_ms);
}
