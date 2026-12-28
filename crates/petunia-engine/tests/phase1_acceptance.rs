// SPDX-License-Identifier: MIT OR Apache-2.0

use async_trait::async_trait;
use axum::body::Body;
use axum::extract::State;
use axum::http::header::CONTENT_TYPE;
use axum::response::Response;
use axum::routing::post;
use axum::{Json, Router};
use petunia_db::{EnqueueRequestInput, PetuniaDb};
use petunia_engine::{
    ExecutionOutcome, RunExecutor, ToolCallOutcome, ToolCallRequest, ToolExecutionContext,
    ToolExecutor,
};
use petunia_providers::{OpenAiResponsesProvider, ProviderRegistry};
use petunia_types::{
    ApiProtocol, Authority, AuxiliaryModelConfig, CompactionConfig, DatabaseConfig, EffectClass,
    ModelPricing, ModelSpec, PetuniaConfig, PricingTable, RolesModelConfig, RunKind, RunStatus,
    ServerConfig, SignalType, ToolDefinition, TranscriptRole, UserScope, UserStatus, WorkerConfig,
};
use rust_decimal::Decimal;
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

fn admin_pg_url() -> String {
    std::env::var("PETUNIA_TEST_DATABASE_URL")
        .unwrap_or_else(|_| "postgres://petunia:petunia@127.0.0.1:55432/petunia_test".to_string())
}

/// Creates a brand-new isolated database per test on the disposable Postgres instance
/// and executes `PetuniaDb::migrate_standalone` + `verify_schema_current`.
async fn setup_isolated_db() -> PetuniaDb {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();

    let base_url = admin_pg_url();
    let db_name = format!("petunia_p1_{}", Uuid::now_v7().simple());

    let admin_pool = sqlx::PgPool::connect(&base_url)
        .await
        .expect("connect to disposable test postgres");
    sqlx::query(sqlx::AssertSqlSafe(format!("CREATE DATABASE \"{db_name}\"")))
        .execute(&admin_pool)
        .await
        .expect("create isolated test db");
    admin_pool.close().await;

    let base_prefix = base_url
        .rsplit_once('/')
        .map(|(prefix, _)| prefix)
        .expect("valid postgres url");
    let test_url = format!("{base_prefix}/{db_name}");

    PetuniaDb::migrate_standalone(&test_url)
        .await
        .expect("migrate isolated test db");

    let db = PetuniaDb::connect(
        &test_url,
        &DatabaseConfig {
            max_connections: 8,
            min_connections: 1,
            acquire_timeout_seconds: 10,
        },
    )
    .await
    .expect("connect isolated test db");
    db.verify_schema_current()
        .await
        .expect("schema current check passes");
    db
}

#[derive(Clone)]
struct ScriptedProviderServer {
    responses: Arc<Mutex<VecDeque<String>>>,
    captured: Arc<Mutex<Vec<Value>>>,
}

async fn spawn_scripted_openai(responses: Vec<String>) -> (String, Arc<Mutex<Vec<Value>>>) {
    let captured = Arc::new(Mutex::new(Vec::new()));
    let state = ScriptedProviderServer {
        responses: Arc::new(Mutex::new(responses.into())),
        captured: captured.clone(),
    };
    let app = Router::new()
        .route(
            "/responses",
            post(
                |State(st): State<ScriptedProviderServer>, Json(body): Json<Value>| async move {
                    st.captured.lock().unwrap().push(body);
                    let sse = st
                        .responses
                        .lock()
                        .unwrap()
                        .pop_front()
                        .unwrap_or_else(|| {
                            sse_openai_text("resp_default", "gpt-6.2-sol", "done", 100, 0, 0, 10)
                        });
                    Response::builder()
                        .status(200)
                        .header(CONTENT_TYPE, "text/event-stream")
                        .body(Body::from(sse))
                        .unwrap()
                },
            ),
        )
        .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), captured)
}

fn sse_openai_text(
    id: &str,
    model: &str,
    text: &str,
    input: i64,
    cached: i64,
    cache_write_30m: i64,
    output: i64,
) -> String {
    let ev1 = json!({"type":"response.created","response":{"id":id,"model":model}});
    let ev2 = json!({"type":"response.output_text.delta","delta":text});
    let ev3 = json!({
        "type": "response.completed",
        "response": {
            "id": id,
            "model": model,
            "status": "completed",
            "usage": {
                "input_tokens": input,
                "input_tokens_details": {
                    "cached_tokens": cached,
                    "cache_write_tokens": cache_write_30m,
                    "cache_write_tokens_details": { "ttl_30m_tokens": cache_write_30m }
                },
                "output_tokens": output,
                "output_tokens_details": { "reasoning_tokens": 0 },
                "total_tokens": input + output
            }
        }
    });
    format!("data: {ev1}\n\ndata: {ev2}\n\ndata: {ev3}\n\n")
}

fn sse_openai_tool_calls(
    id: &str,
    model: &str,
    calls: &[(&str, &str, Value)],
    input: i64,
    cached: i64,
    output: i64,
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "data: {}\n\n",
        json!({"type":"response.created","response":{"id":id,"model":model}})
    ));
    for (call_id, name, args) in calls {
        out.push_str(&format!(
            "data: {}\n\n",
            json!({
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": call_id,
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
                "model": model,
                "status": "completed",
                "usage": {
                    "input_tokens": input,
                    "input_tokens_details": { "cached_tokens": cached },
                    "output_tokens": output,
                    "total_tokens": input + output
                }
            }
        })
    ));
    out
}

fn base_test_config(context_window: u64, keep_recent_tokens: u64) -> PetuniaConfig {
    let mut models = BTreeMap::new();
    models.insert(
        "gpt-6.2-sol".to_string(),
        ModelPricing {
            input_per_million: Decimal::new(200, 2),       // $2.00
            output_per_million: Decimal::new(1000, 2),     // $10.00
            cache_read_per_million: Decimal::new(10, 2),   // $0.10
            cache_write_5m_per_million: None,
            cache_write_1h_per_million: None,
            cache_write_30m_per_million: Some(Decimal::new(250, 2)), // $2.50
            cache_write_12h_per_million: Some(Decimal::new(500, 2)), // $5.00
            cache_write_default_per_million: Some(Decimal::new(250, 2)),
        },
    );
    models.insert(
        "gpt-6.1-terra".to_string(),
        ModelPricing {
            input_per_million: Decimal::new(40, 2),
            output_per_million: Decimal::new(160, 2),
            cache_read_per_million: Decimal::new(4, 2),
            cache_write_5m_per_million: None,
            cache_write_1h_per_million: None,
            cache_write_30m_per_million: Some(Decimal::new(50, 2)),
            cache_write_12h_per_million: None,
            cache_write_default_per_million: Some(Decimal::new(50, 2)),
        },
    );

    let main_model = ModelSpec {
        provider: "openai".into(),
        api_protocol: ApiProtocol::OpenAiResponses,
        model: "gpt-6.2-sol".into(),
        reasoning_effort: Some("medium".into()),
        context_window,
        max_output_tokens: 2048,
    };
    let aux_model = ModelSpec {
        provider: "openai".into(),
        api_protocol: ApiProtocol::OpenAiResponses,
        model: "gpt-6.1-terra".into(),
        reasoning_effort: None,
        context_window: 128_000,
        max_output_tokens: 1024,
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
        },
        compaction: CompactionConfig {
            enabled: true,
            threshold: 0.75,
            reserve_tokens: 100,
            keep_recent_tokens,
            max_tool_result_bytes_shell: 1024,
            max_tool_result_bytes_mcp: 2048,
        },
        roles: RolesModelConfig {
            executive: main_model.clone(),
            employee: main_model,
        },
        auxiliary: AuxiliaryModelConfig {
            compaction: aux_model.clone(),
            review: aux_model,
        },
        pricing: PricingTable { models },
        company_agents_md: "Company policy: keep answers factual.".into(),
    }
}

#[tokio::test]
async fn test_1_schema_immutability_triggers_numeric_authority_and_user_scope() {
    let db = setup_isolated_db().await;

    let alice = db
        .upsert_user("alice@example.com", Some("Alice"), Authority::Employee, UserStatus::Active, None)
        .await
        .unwrap();
    let admin = db
        .upsert_user("admin@example.com", Some("Admin"), Authority::Admin, UserStatus::Active, None)
        .await
        .unwrap();
    assert_eq!(alice.authority.rank(), 10);
    assert_eq!(admin.authority.rank(), 30);

    // Seed company skills at rank 10 (employee), 20 (executive), 30 (admin).
    for (slug, rank) in [("common_skill", 10i16), ("exec_skill", 20i16), ("admin_skill", 30i16)] {
        sqlx::query(
            "INSERT INTO company_skills (skill_id, slug, description, body_markdown, min_authority_rank, source, content_sha256)
             VALUES ($1, $2, 'desc', 'body', $3, 'git_seed', 'sha')",
        )
        .bind(Uuid::now_v7())
        .bind(slug)
        .bind(rank)
        .execute(db.pool())
        .await
        .unwrap();
    }

    // Employee sees ONLY rank <= 10; Admin sees ALL 3 (never lexical 'admin' < 'employee'!).
    let emp_skills = db
        .list_skills_index_for_user(&UserScope::new(&alice.email, Authority::Employee))
        .await
        .unwrap();
    assert_eq!(emp_skills.len(), 1);
    assert_eq!(emp_skills[0].slug, "common_skill");

    let admin_skills = db
        .list_skills_index_for_user(&UserScope::new(&admin.email, Authority::Admin))
        .await
        .unwrap();
    assert_eq!(admin_skills.len(), 3);

    // Enqueue request & verify immutability triggers.
    let enq = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-1".into(),
            channel: "http".into(),
            source_message_id: "msg-1".into(),
            external_conversation_key: "thread-1".into(),
            user_email: "alice@example.com".into(),
            subject: Some("Hi".into()),
            source_capture: json!({"raw":"original"}),
            initial_user_message: "hello".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();

    // Cross-user UserScope cannot read Alice's conversation!
    let cross = db
        .get_conversation_scoped(
            &UserScope::new(&admin.email, Authority::Admin),
            enq.conversation_id,
        )
        .await;
    assert!(cross.is_err(), "UserScope must isolate conversations by user_email");

    // Trigger: requests.source_capture immutable
    let upd_req = sqlx::query("UPDATE requests SET source_capture = '{}'::jsonb WHERE request_id = 'req-1'")
        .execute(db.pool())
        .await;
    assert!(upd_req.is_err(), "source_capture update must be rejected by trigger");

    // Trigger: transcripts append-only (UPDATE and DELETE forbidden)
    let upd_tr = sqlx::query("UPDATE transcripts SET turn_index = 99 WHERE run_id = $1")
        .bind(enq.run_id)
        .execute(db.pool())
        .await;
    assert!(upd_tr.is_err(), "transcripts UPDATE must be forbidden");
    let del_tr = sqlx::query("DELETE FROM transcripts WHERE run_id = $1")
        .bind(enq.run_id)
        .execute(db.pool())
        .await;
    assert!(del_tr.is_err(), "transcripts DELETE must be forbidden");

    // Trigger: effect_claims cannot leave reconciliation_required without resolution
    sqlx::query(
        "INSERT INTO effect_claims (effect_claim_id, run_id, request_id, effect_key, canonical_tool_id, arguments_sha256, ownership_mode, status)
         VALUES ('ec-1', $1, 'req-1', 'k1', 'write_rec', 'abc', 'engine', 'reconciliation_required')",
    )
    .bind(enq.run_id)
    .execute(db.pool())
    .await
    .unwrap();

    let bad_reconcile = sqlx::query("UPDATE effect_claims SET status = 'completed' WHERE effect_claim_id = 'ec-1'")
        .execute(db.pool())
        .await;
    assert!(
        bad_reconcile.is_err(),
        "leaving reconciliation_required without resolution must be blocked by trigger"
    );

    // Trigger: user_memory content/trust immutable
    let mem_id = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO user_memory (memory_id, user_email, subject_key, content, trust)
         VALUES ($1, 'alice@example.com', 'pref', 'likes concise tables', 'confirmed')",
    )
    .bind(mem_id)
    .execute(db.pool())
    .await
    .unwrap();
    let bad_mem = sqlx::query("UPDATE user_memory SET content = 'poisoned' WHERE memory_id = $1")
        .bind(mem_id)
        .execute(db.pool())
        .await;
    assert!(bad_mem.is_err(), "user_memory content update must be blocked by trigger");
}

#[tokio::test]
async fn test_2_per_user_fifo_and_lease_fencing_rejects_stale_worker() {
    let db = setup_isolated_db().await;
    db.upsert_user("alice@example.com", None, Authority::Employee, UserStatus::Active, None)
        .await
        .unwrap();
    db.upsert_user("bob@example.com", None, Authority::Employee, UserStatus::Active, None)
        .await
        .unwrap();

    let a1 = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-a1".into(),
            channel: "http".into(),
            source_message_id: "m-a1".into(),
            external_conversation_key: "t-a".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "first".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();

    let a2 = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-a2".into(),
            channel: "http".into(),
            source_message_id: "m-a2".into(),
            external_conversation_key: "t-a".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "second".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();

    let b1 = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-b1".into(),
            channel: "http".into(),
            source_message_id: "m-b1".into(),
            external_conversation_key: "t-b".into(),
            user_email: "bob@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "bob".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();

    // Worker A gets Alice's oldest run (a1).
    let lease_a1 = db.claim_next_primary_run("worker-A", 60).await.unwrap().unwrap();
    assert_eq!(lease_a1.run_id, a1.run_id);
    assert_eq!(lease_a1.lease_epoch, 1);

    // Worker B MUST get Bob's run (b1), NEVER Alice's a2 while a1 is running!
    let lease_b1 = db.claim_next_primary_run("worker-B", 60).await.unwrap().unwrap();
    assert_eq!(lease_b1.run_id, b1.run_id);

    // Worker C gets None because Alice already has an active primary run.
    assert!(db.claim_next_primary_run("worker-C", 60).await.unwrap().is_none());

    // Simulate lease expiry on a1 and reap -> Worker C reclaims with lease_epoch = 2.
    sqlx::query("UPDATE runs SET lease_expires_at = now() - interval '5 seconds' WHERE run_id = $1")
        .bind(a1.run_id)
        .execute(db.pool())
        .await
        .unwrap();
    let (requeued, parked) = db.reap_expired_leases().await.unwrap();
    assert_eq!((requeued, parked), (1, 0));

    let lease_a1_new = db.claim_next_primary_run("worker-C", 60).await.unwrap().unwrap();
    assert_eq!(lease_a1_new.run_id, a1.run_id);
    assert_eq!(lease_a1_new.lease_epoch, 2);

    // Stale Worker A (lease_epoch 1) MUST be rejected on heartbeat, transcript append, and completion!
    assert!(db.renew_lease(&lease_a1, 60).await.unwrap().is_none());
    let stale_append = db
        .append_transcript_fenced(
            &lease_a1,
            RunKind::Primary,
            1,
            TranscriptRole::Assistant,
            &json!([{"type":"text","text":"stale"}]),
            None,
            Some(5),
        )
        .await;
    assert!(stale_append.is_err());
    let stale_complete = db
        .complete_run_fenced(&lease_a1, 1, "stale", None, petunia_types::RequestStatus::Completed)
        .await;
    assert!(stale_complete.is_err());

    // After Worker C completes a1, a2 becomes claimable in strict FIFO order.
    db.complete_run_fenced(
        &lease_a1_new,
        1,
        "done",
        None,
        petunia_types::RequestStatus::Completed,
    )
    .await
    .unwrap();
    let lease_a2 = db.claim_next_primary_run("worker-C", 60).await.unwrap().unwrap();
    assert_eq!(lease_a2.run_id, a2.run_id);
}

struct BarrierToolExecutor {
    read_hits: Arc<AtomicUsize>,
    write_hits: Arc<AtomicUsize>,
    on_first_tool_entered: Option<Arc<Notify>>,
    release_first_tool: Option<Arc<Notify>>,
}

#[async_trait]
impl ToolExecutor for BarrierToolExecutor {
    async fn list_tools(&self, _authority: Authority) -> Vec<ToolDefinition> {
        vec![
            ToolDefinition {
                name: "read_status".into(),
                description: "Read status".into(),
                input_schema: json!({"type":"object"}),
            },
            ToolDefinition {
                name: "write_item".into(),
                description: "Write item".into(),
                input_schema: json!({"type":"object"}),
            },
        ]
    }

    async fn classify_tool(&self, external_name: &str) -> (String, EffectClass) {
        if external_name.starts_with("read_") {
            (external_name.to_string(), EffectClass::Read)
        } else {
            (external_name.to_string(), EffectClass::Write)
        }
    }

    async fn execute_tool(
        &self,
        _ctx: &ToolExecutionContext,
        call: &ToolCallRequest,
        _cancel: CancellationToken,
    ) -> ToolCallOutcome {
        let is_read = call.external_name.starts_with("read_");
        let count = if is_read {
            self.read_hits.fetch_add(1, Ordering::SeqCst)
        } else {
            self.write_hits.fetch_add(1, Ordering::SeqCst)
        };
        if count == 0 {
            if let Some(entered) = &self.on_first_tool_entered {
                entered.notify_one();
            }
            if let Some(release) = &self.release_first_tool {
                release.notified().await;
            }
        }
        ToolCallOutcome {
            mcp_server: Some("mock".into()),
            canonical_tool_id: call.external_name.clone(),
            effect_class: if is_read {
                EffectClass::Read
            } else {
                EffectClass::Write
            },
            status: "succeeded".into(),
            is_error: false,
            output: json!({"ok": true, "tool": call.external_name, "args": call.arguments}),
            safe_error: None,
            effect_claim_id: None,
            duration_ms: 5,
            park_run_status: None,
        }
    }
}

#[tokio::test]
async fn test_3_frozen_prefix_stability_and_exact_ai_usage() {
    let db = setup_isolated_db().await;
    db.upsert_user(
        "alice@example.com",
        Some("Alice"),
        Authority::Employee,
        UserStatus::Active,
        Some("Be concise."),
    )
    .await
    .unwrap();

    let (base_url, captured) = spawn_scripted_openai(vec![
        sse_openai_tool_calls(
            "resp_t1",
            "gpt-6.2-sol",
            &[("call_1", "read_status", json!({"id": 42}))],
            4000,
            0,
            100,
        ),
        sse_openai_text("resp_t2", "gpt-6.2-sol", "All set: status is ok.", 4200, 3800, 200, 80),
    ])
    .await;

    let mut reg = ProviderRegistry::new();
    reg.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        base_url,
        reqwest::Client::new(),
        "test-key",
    )));

    let enq = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-prefix".into(),
            channel: "http".into(),
            source_message_id: "msg-prefix".into(),
            external_conversation_key: "conv-prefix".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({"body":"check status"}),
            initial_user_message: "check status 42".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();

    let lease = db.claim_next_primary_run("w1", 60).await.unwrap().unwrap();
    let executor = RunExecutor::new(
        db.clone(),
        Arc::new(base_test_config(200_000, 16_000)),
        Arc::new(reg),
        Arc::new(BarrierToolExecutor {
            read_hits: Arc::new(AtomicUsize::new(0)),
            write_hits: Arc::new(AtomicUsize::new(0)),
            on_first_tool_entered: None,
            release_first_tool: None,
        }),
    );

    let outcome = executor
        .execute_claimed_run(lease, CancellationToken::new(), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(outcome, ExecutionOutcome::Completed);

    // Verify Turn 1 and Turn 2 sent byte-identical frozen developer prefix & prompt_cache_key!
    let bodies = captured.lock().unwrap().clone();
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[0]["prompt_cache_key"], bodies[1]["prompt_cache_key"]);
    assert_eq!(bodies[0]["input"][0], bodies[1]["input"][0]);
    assert_eq!(bodies[0]["tools"], bodies[1]["tools"]);

    // Verify exact ai_usage summary.
    let summary = db.summarize_usage_for_run(enq.run_id).await.unwrap();
    assert_eq!(summary.call_count, 2);
    assert_eq!(summary.cache_read_tokens, 3800);
    assert_eq!(summary.cache_write_tokens, 200);
    assert!(summary.total_cost_usd > Decimal::ZERO);
}

#[tokio::test]
async fn test_4_compaction_preserves_first_kept_seq_pinned_state_and_audit_history() {
    let db = setup_isolated_db().await;
    db.upsert_user("alice@example.com", None, Authority::Employee, UserStatus::Active, None)
        .await
        .unwrap();

    let summary_json = json!({
        "goal": "Update job 99",
        "verified_facts": ["Job 99 exists"],
        "decisions_and_constraints": ["Keep existing ID"],
        "errors_and_fixes": [],
        "remaining_steps": ["Send final reply"]
    })
    .to_string();

    // Call 1 = compaction auxiliary model; Call 2 = main model post-compaction!
    let (base_url, captured) = spawn_scripted_openai(vec![
        sse_openai_text("resp_compact", "gpt-6.1-terra", &summary_json, 900, 0, 0, 120),
        sse_openai_text("resp_after", "gpt-6.2-sol", "Finished using receipt rcpt-777.", 500, 0, 0, 40),
    ])
    .await;

    let mut reg = ProviderRegistry::new();
    reg.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        base_url,
        reqwest::Client::new(),
        "test-key",
    )));

    let enq = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-compact".into(),
            channel: "http".into(),
            source_message_id: "msg-compact".into(),
            external_conversation_key: "conv-compact".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "A".repeat(2000), // ~500 est tokens
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();

    let lease = db.claim_next_primary_run("w1", 60).await.unwrap().unwrap();

    // Seed older turns + a completed effect_claim receipt before compaction triggers!
    db.append_transcript_fenced(
        &lease,
        RunKind::Primary,
        1,
        TranscriptRole::Assistant,
        &json!([{"type":"text","text":"B".repeat(2000)}]),
        None,
        Some(500),
    )
    .await
    .unwrap();
    db.append_transcript_fenced(
        &lease,
        RunKind::Primary,
        2,
        TranscriptRole::User,
        &json!([{"type":"text","text":"TAIL_KEEP_VERBATIM"}]),
        None,
        Some(80),
    )
    .await
    .unwrap();

    sqlx::query(
        "INSERT INTO effect_claims (effect_claim_id, run_id, request_id, effect_key, canonical_tool_id, arguments_sha256, ownership_mode, status, external_receipt_id)
         VALUES ('ec-pin-1', $1, 'req-compact', 'k-pin', 'update_job', 'sha1', 'engine', 'completed', 'rcpt-777')",
    )
    .bind(enq.run_id)
    .execute(db.pool())
    .await
    .unwrap();

    // Low context window (1200) -> usable 1100 * 0.75 = 825 -> current ~1080 triggers compaction!
    // keep_recent_tokens = 150 -> keeps TAIL_KEEP_VERBATIM verbatim, covers earlier rows!
    let cfg = base_test_config(1200, 150);
    let executor = RunExecutor::new(
        db.clone(),
        Arc::new(cfg),
        Arc::new(reg),
        Arc::new(petunia_engine::NoopToolExecutor),
    );

    let outcome = executor
        .execute_claimed_run(lease, CancellationToken::new(), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(outcome, ExecutionOutcome::Completed);

    // Check active window & captured main-model request!
    let bodies = captured.lock().unwrap().clone();
    assert_eq!(bodies.len(), 2, "expected compaction call + main call");
    let main_req_str = serde_json::to_string(&bodies[1]).unwrap();
    assert!(
        main_req_str.contains("rcpt-777"),
        "deterministic pinned_state receipt MUST appear post-compaction"
    );
    assert!(
        main_req_str.contains("TAIL_KEEP_VERBATIM"),
        "verbatim kept tail MUST survive compaction"
    );
    assert!(
        !main_req_str.contains(&"B".repeat(500)),
        "covered old row must not be resent in active window"
    );
    // prompt_cache_key stays conversation-scoped (does NOT roll with prompt_epoch)!
    assert_eq!(
        bodies[1]["prompt_cache_key"],
        format!("petunia:conv:{}", enq.conversation_id)
    );

    // Verify prompt_epoch bumped to 2 and full append-only audit trail retains ALL rows.
    let conv = db
        .get_conversation_scoped(
            &UserScope::new("alice@example.com", Authority::Employee),
            enq.conversation_id,
        )
        .await
        .unwrap();
    assert_eq!(conv.prompt_epoch, 2);

    let audit = db
        .load_full_transcript_for_audit(enq.conversation_id)
        .await
        .unwrap();
    assert!(audit.len() >= 5, "raw pre-compaction rows must remain intact for audit");

    // Verify compaction usage was logged under call_kind = 'compaction'.
    let compact_usage_count: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM ai_usage WHERE run_id = $1 AND call_kind = 'compaction'",
    )
    .bind(enq.run_id)
    .fetch_one(db.pool())
    .await
    .unwrap();
    assert_eq!(compact_usage_count, 1);
}

#[tokio::test]
async fn test_5_safe_boundary_steer_cancel_synthetic_closure_and_reconciliation_wins() {
    let db = setup_isolated_db().await;
    db.upsert_user("alice@example.com", None, Authority::Employee, UserStatus::Active, None)
        .await
        .unwrap();
    db.upsert_user("ghost@example.com", None, Authority::Employee, UserStatus::Disabled, None)
        .await
        .unwrap();

    // Part A: Steer injected while Turn 1 read tool is blocked on a barrier -> delivered ONLY after tool_result!
    let (base_url, captured) = spawn_scripted_openai(vec![
        sse_openai_tool_calls(
            "resp_s1",
            "gpt-6.2-sol",
            &[("c1", "read_status", json!({}))],
            1000,
            0,
            50,
        ),
        sse_openai_text("resp_s2", "gpt-6.2-sol", "Acknowledged steer.", 1200, 900, 0, 30),
    ])
    .await;

    let mut reg = ProviderRegistry::new();
    reg.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        base_url,
        reqwest::Client::new(),
        "k",
    )));

    let enq = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-steer".into(),
            channel: "http".into(),
            source_message_id: "msg-steer".into(),
            external_conversation_key: "conv-steer".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "start".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let lease = db.claim_next_primary_run("w1", 60).await.unwrap().unwrap();

    let executor = Arc::new(RunExecutor::new(
        db.clone(),
        Arc::new(base_test_config(200_000, 16_000)),
        Arc::new(reg),
        Arc::new(BarrierToolExecutor {
            read_hits: Arc::new(AtomicUsize::new(0)),
            write_hits: Arc::new(AtomicUsize::new(0)),
            on_first_tool_entered: Some(entered.clone()),
            release_first_tool: Some(release.clone()),
        }),
    ));

    let exec_clone = executor.clone();
    let run_id = enq.run_id;
    let handle = tokio::spawn(async move {
        exec_clone
            .execute_claimed_run(lease, CancellationToken::new(), CancellationToken::new())
            .await
    });

    // Wait deterministically until Turn 1 tool is mid-execution (zero sleep!).
    entered.notified().await;

    // Enqueue valid steer (with idempotency dedupe) AND a disabled-sender steer (must be rejected_stale!).
    let s1 = db
        .enqueue_signal(
            run_id,
            run_id,
            SignalType::Steer,
            "alice@example.com",
            json!({"message": "STEER_FOCUS_Q4"}),
            Some("steer-key-1"),
        )
        .await
        .unwrap();
    let s1_dup = db
        .enqueue_signal(
            run_id,
            run_id,
            SignalType::Steer,
            "alice@example.com",
            json!({"message": "STEER_FOCUS_Q4"}),
            Some("steer-key-1"),
        )
        .await
        .unwrap();
    assert_eq!(s1, s1_dup, "duplicate steer idempotency key must deduplicate");

    let s_ghost = db
        .enqueue_signal(
            run_id,
            run_id,
            SignalType::Steer,
            "ghost@example.com",
            json!({"message": "POISON_STEER"}),
            None,
        )
        .await
        .unwrap();

    release.notify_one();
    assert_eq!(handle.await.unwrap().unwrap(), ExecutionOutcome::Completed);

    // Check transcript ordering: ToolCall -> ToolResult -> Steer -> Assistant (never Steer between call & result!).
    let audit = db.load_full_transcript_for_audit(enq.conversation_id).await.unwrap();
    let roles: Vec<TranscriptRole> = audit.iter().map(|r| r.role).collect();
    assert_eq!(
        roles,
        vec![
            TranscriptRole::User,
            TranscriptRole::ToolCall,
            TranscriptRole::ToolResult,
            TranscriptRole::Steer,
            TranscriptRole::Assistant
        ]
    );
    let turn2_body = serde_json::to_string(&captured.lock().unwrap()[1]).unwrap();
    assert!(turn2_body.contains("STEER_FOCUS_Q4"));
    assert!(!turn2_body.contains("POISON_STEER"));

    let ghost_status: String =
        sqlx::query_scalar("SELECT status FROM run_signals WHERE signal_id = $1")
            .bind(s_ghost)
            .fetch_one(db.pool())
            .await
            .unwrap();
    assert_eq!(ghost_status, "rejected_stale");

    // Part B: Cancel between two writes skips Write #2 with synthetic ToolResult AND
    // if an ambiguous `dispatching` claim exists, `reconciliation_required` wins over clean cancel!
    let (base_url2, _) = spawn_scripted_openai(vec![sse_openai_tool_calls(
        "resp_w1",
        "gpt-6.2-sol",
        &[
            ("w1", "write_item", json!({"n": 1})),
            ("w2", "write_item", json!({"n": 2})),
        ],
        1000,
        0,
        50,
    )])
    .await;
    let mut reg2 = ProviderRegistry::new();
    reg2.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        base_url2,
        reqwest::Client::new(),
        "k",
    )));

    let enq2 = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-cancel".into(),
            channel: "http".into(),
            source_message_id: "msg-cancel".into(),
            external_conversation_key: "conv-cancel".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "do two writes".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();

    let entered2 = Arc::new(Notify::new());
    let release2 = Arc::new(Notify::new());
    let write_hits = Arc::new(AtomicUsize::new(0));
    let lease2 = db.claim_next_primary_run("w1", 60).await.unwrap().unwrap();
    let exec2 = Arc::new(RunExecutor::new(
        db.clone(),
        Arc::new(base_test_config(200_000, 16_000)),
        Arc::new(reg2),
        Arc::new(BarrierToolExecutor {
            read_hits: Arc::new(AtomicUsize::new(0)),
            write_hits: write_hits.clone(),
            on_first_tool_entered: Some(entered2.clone()),
            release_first_tool: Some(release2.clone()),
        }),
    ));

    let run2 = enq2.run_id;
    let h2 = tokio::spawn(async move {
        exec2
            .execute_claimed_run(lease2, CancellationToken::new(), CancellationToken::new())
            .await
    });

    entered2.notified().await;
    // Simulate an in-flight post-boundary claim + incoming cancel signal!
    sqlx::query(
        "INSERT INTO effect_claims (effect_claim_id, run_id, request_id, effect_key, canonical_tool_id, arguments_sha256, ownership_mode, status)
         VALUES ('ec-inflight', $1, 'req-cancel', 'w1', 'write_item', 'sha', 'engine', 'dispatching')",
    )
    .bind(run2)
    .execute(db.pool())
    .await
    .unwrap();

    db.enqueue_signal(run2, run2, SignalType::Cancel, "alice@example.com", json!({}), None)
        .await
        .unwrap();
    release2.notify_one();

    // Cancel during ambiguous write MUST become ReconciliationRequired, NOT clean Cancelled!
    assert_eq!(h2.await.unwrap().unwrap(), ExecutionOutcome::ReconciliationRequired);
    // Write #2 MUST NOT have executed!
    assert_eq!(write_hits.load(Ordering::SeqCst), 1);

    // Verify synthetic ToolResult was written for w2 so no dangling tool call exists!
    let w2_status: String = sqlx::query_scalar(
        "SELECT status FROM tool_calls WHERE run_id = $1 AND external_tool_name = 'write_item' ORDER BY created_at DESC LIMIT 1",
    )
    .bind(run2)
    .fetch_one(db.pool())
    .await
    .unwrap();
    assert_eq!(w2_status, "aborted_synthetic");
}

#[tokio::test]
async fn test_6_step_level_sigterm_drain_and_clean_worker_resume() {
    let db = setup_isolated_db().await;
    db.upsert_user("alice@example.com", None, Authority::Employee, UserStatus::Active, None)
        .await
        .unwrap();

    let (base_url, _) = spawn_scripted_openai(vec![
        sse_openai_tool_calls("r1", "gpt-6.2-sol", &[("c1", "read_status", json!({}))], 500, 0, 20),
        sse_openai_text("r2", "gpt-6.2-sol", "Resumed and finished!", 600, 400, 0, 25),
    ])
    .await;

    let mut reg = ProviderRegistry::new();
    reg.register(Arc::new(OpenAiResponsesProvider::with_base_url(
        "openai",
        ApiProtocol::OpenAiResponses,
        base_url,
        reqwest::Client::new(),
        "k",
    )));
    let providers = Arc::new(reg);

    let enq = db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id: "req-drain".into(),
            channel: "http".into(),
            source_message_id: "msg-drain".into(),
            external_conversation_key: "conv-drain".into(),
            user_email: "alice@example.com".into(),
            subject: None,
            source_capture: json!({}),
            initial_user_message: "run across deploy".into(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
        .unwrap();

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let read_hits = Arc::new(AtomicUsize::new(0));
    let shutdown = CancellationToken::new();

    let lease1 = db.claim_next_primary_run("old-pod", 60).await.unwrap().unwrap();
    let exec1 = RunExecutor::new(
        db.clone(),
        Arc::new(base_test_config(200_000, 16_000)),
        providers.clone(),
        Arc::new(BarrierToolExecutor {
            read_hits: read_hits.clone(),
            write_hits: Arc::new(AtomicUsize::new(0)),
            on_first_tool_entered: Some(entered.clone()),
            release_first_tool: Some(release.clone()),
        }),
    );

    let sd_clone = shutdown.clone();
    let h1 = tokio::spawn(async move {
        exec1
            .execute_claimed_run(lease1, CancellationToken::new(), sd_clone)
            .await
    });

    entered.notified().await;
    // Simulate Railway SIGTERM while Turn 1 tool is finishing!
    shutdown.cancel();
    release.notify_one();

    assert_eq!(h1.await.unwrap().unwrap(), ExecutionOutcome::DrainedForShutdown);
    assert_eq!(db.get_run(enq.run_id).await.unwrap().unwrap().status, RunStatus::Queued);

    // New deployment claims the drained run and finishes Turn 2 without re-running Turn 1!
    let lease2 = db.claim_next_primary_run("new-pod", 60).await.unwrap().unwrap();
    assert_eq!(lease2.run_id, enq.run_id);
    assert_eq!(lease2.lease_epoch, 2);
    assert_eq!(lease2.turn_count, 1);

    let exec2 = RunExecutor::new(
        db.clone(),
        Arc::new(base_test_config(200_000, 16_000)),
        providers,
        Arc::new(BarrierToolExecutor {
            read_hits: read_hits.clone(),
            write_hits: Arc::new(AtomicUsize::new(0)),
            on_first_tool_entered: None,
            release_first_tool: None,
        }),
    );
    let o2 = exec2
        .execute_claimed_run(lease2, CancellationToken::new(), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(o2, ExecutionOutcome::Completed);
    assert_eq!(read_hits.load(Ordering::SeqCst), 1, "Turn 1 tool must NOT replay on resume");
}
