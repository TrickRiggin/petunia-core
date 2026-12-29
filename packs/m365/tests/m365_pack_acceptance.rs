// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Reusable `packs/m365` Streamable HTTP MCP pack end-to-end acceptance tests (`SPEC.md` §§7.3, 11):
// 1. Fail-closed caller auth (zero anonymous binds) + broad Entra scope startup refusal
// 2. `M365_ENABLE_SEND` gate + Exchange RBAC explicit mailbox aliases + zero tenant search tools
// 3. SharePoint `Sites.Selected` conflict=fail default, `overwrite=true` requiring `if_match_etag`,
//    320 KiB chunked upload, streaming SHA-256 pre-commit check, path-traversal rejection, and
//    strict `uploadUrl` secrecy across responses & errors.

use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine;
use petunia_mcp::{McpCallRequest, McpRegistry};
use petunia_pack_m365::{
    build_m365_router, GraphClient, GraphError, M365CallerAuth, M365PackConfig,
    MailboxAliasConfig, SharePointAliasConfig, GRAPH_UPLOAD_ALIGNMENT_BYTES,
};
use petunia_types::{sha256_hex, McpPackConfig};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

const CALLER_TOKEN: &str = "m365_caller_secret_token_0123456789";
const CLIENT_SECRET: &str = "m365_app_client_secret_9876543210";
const UPLOAD_SECRET_SEGMENT: &str = "SIG_UPLOAD_SECRET_DO_NOT_LEAK_XYZ";

fn fake_jwt_with_roles(roles: &[&str]) -> String {
    let hdr = URL_SAFE_NO_PAD.encode(r#"{"alg":"RS256","typ":"JWT"}"#);
    let payload = URL_SAFE_NO_PAD.encode(
        json!({
            "aud": "https://graph.microsoft.com",
            "roles": roles,
        })
        .to_string(),
    );
    format!("{hdr}.{payload}.fakesig")
}

type MockUploadEntry = (String, bool, Option<String>, Vec<u8>, bool);

#[derive(Default)]
struct MockGraphState {
    token_roles: Vec<String>,
    /// Keyed by full relative path under drive root (`AgentStaging/...`) -> (etag, bytes)
    files: HashMap<String, (String, Vec<u8>)>,
    /// Keyed by upload id -> (target_path, overwrite, if_match, accumulated bytes, aborted)
    uploads: HashMap<String, MockUploadEntry>,
    saw_immutable_id_prefer: bool,
    sent_drafts: Vec<String>,
    aborted_uploads: Vec<String>,
    upload_base_url: String,
    fail_next_chunk_with_url_echo: bool,
}

async fn spawn_mock_graph(initial_roles: Vec<String>) -> (String, Arc<Mutex<MockGraphState>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base = format!("http://{addr}");
    let st = Arc::new(Mutex::new(MockGraphState {
        token_roles: initial_roles,
        upload_base_url: base.clone(),
        ..Default::default()
    }));

    let app = Router::new()
        .route("/oauth2/token", post(mock_oauth_token))
        .route(
            "/v1.0/users/{upn}/mailFolders/{folder}/messages",
            get(mock_mail_list),
        )
        .route("/v1.0/users/{upn}/messages", post(mock_mail_create_draft))
        .route(
            "/v1.0/users/{upn}/messages/{draft_id}/send",
            post(mock_mail_send_draft),
        )
        .route(
            "/v1.0/sites/{site}/drives/{drive}/{*tail}",
            put(mock_sp_put).post(mock_sp_post).get(mock_sp_get),
        )
        .route(
            "/upload-sessions/{session_id}/{secret}",
            put(mock_upload_chunk).delete(mock_upload_abort),
        )
        .with_state(st.clone());

    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (base, st)
}

async fn mock_oauth_token(State(st): State<Arc<Mutex<MockGraphState>>>) -> Response {
    let roles = {
        let g = st.lock().unwrap();
        g.token_roles.clone()
    };
    let role_refs: Vec<&str> = roles.iter().map(String::as_str).collect();
    let tok = fake_jwt_with_roles(&role_refs);
    Json(json!({
        "token_type": "Bearer",
        "expires_in": 3600,
        "access_token": tok,
    }))
    .into_response()
}

async fn mock_mail_list(
    State(st): State<Arc<Mutex<MockGraphState>>>,
    headers: HeaderMap,
) -> Response {
    if headers
        .get("Prefer")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.contains("ImmutableId"))
        .unwrap_or(false)
    {
        st.lock().unwrap().saw_immutable_id_prefer = true;
    }
    Json(json!({
        "value": [
            {"id": "AAMkIMMUTABLE01", "subject": "Invoice check"}
        ]
    }))
    .into_response()
}

async fn mock_mail_create_draft() -> Response {
    Json(json!({
        "id": "AAMkDRAFT001",
        "subject": "Draft reply",
        "isDraft": true,
    }))
    .into_response()
}

async fn mock_mail_send_draft(
    State(st): State<Arc<Mutex<MockGraphState>>>,
    Path((_upn, draft_id)): Path<(String, String)>,
) -> Response {
    st.lock().unwrap().sent_drafts.push(draft_id);
    StatusCode::ACCEPTED.into_response()
}

fn extract_root_colon_path(tail: &str) -> String {
    let stripped = tail.strip_prefix("root:/").unwrap_or(tail);
    stripped
        .split(":/")
        .next()
        .unwrap_or(stripped)
        .trim_end_matches(':')
        .to_string()
}

async fn mock_sp_get(
    State(st): State<Arc<Mutex<MockGraphState>>>,
    Path((_site, _drive, tail)): Path<(String, String, String)>,
) -> Response {
    let rel = extract_root_colon_path(&tail);
    let g = st.lock().unwrap();
    if let Some((etag, bytes)) = g.files.get(&rel) {
        Json(json!({
            "id": format!("item_{}", rel.replace('/', "_")),
            "name": rel.rsplit('/').next().unwrap_or(&rel),
            "size": bytes.len(),
            "eTag": etag,
        }))
        .into_response()
    } else {
        (StatusCode::NOT_FOUND, Json(json!({"error": "not found"}))).into_response()
    }
}

async fn mock_sp_put(
    State(st): State<Arc<Mutex<MockGraphState>>>,
    Path((_site, _drive, tail)): Path<(String, String, String)>,
    Query(q): Query<HashMap<String, String>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let rel = extract_root_colon_path(&tail);
    let conflict = q
        .get("@microsoft.graph.conflictBehavior")
        .map(String::as_str)
        .unwrap_or("fail");
    let if_match = headers
        .get(axum::http::header::IF_MATCH)
        .and_then(|v| v.to_str().ok())
        .map(ToString::to_string);

    let mut g = st.lock().unwrap();
    if let Some((existing_etag, _)) = g.files.get(&rel) {
        if conflict == "fail" {
            return (
                StatusCode::CONFLICT,
                Json(json!({"error": {"code": "nameAlreadyExists"}})),
            )
                .into_response();
        }
        if if_match.as_deref() != Some(existing_etag.as_str()) {
            return (
                StatusCode::PRECONDITION_FAILED,
                Json(json!({"error": {"code": "etagMismatch"}})),
            )
                .into_response();
        }
    }
    let next_etag = format!("\"etag-v{}\"", g.files.len() + 1);
    g.files.insert(rel.clone(), (next_etag.clone(), body.to_vec()));
    Json(json!({
        "id": format!("item_{}", rel.replace('/', "_")),
        "name": rel.rsplit('/').next().unwrap_or(&rel),
        "size": body.len(),
        "eTag": next_etag,
    }))
    .into_response()
}

async fn mock_sp_post(
    State(st): State<Arc<Mutex<MockGraphState>>>,
    Path((_site, _drive, tail)): Path<(String, String, String)>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let rel = extract_root_colon_path(&tail);
    if !tail.ends_with(":/createUploadSession") {
        return Json(json!({"id": "folder_001", "name": body["name"]})).into_response();
    }
    let conflict = body
        .pointer("/item/@microsoft.graph.conflictBehavior")
        .and_then(Value::as_str)
        .unwrap_or("fail");
    let if_match = headers
        .get(axum::http::header::IF_MATCH)
        .and_then(|v| v.to_str().ok())
        .map(ToString::to_string);

    let mut g = st.lock().unwrap();
    if let Some((existing_etag, _)) = g.files.get(&rel) {
        if conflict == "fail" {
            return (
                StatusCode::CONFLICT,
                Json(json!({"error": {"code": "nameAlreadyExists"}})),
            )
                .into_response();
        }
        if if_match.as_deref() != Some(existing_etag.as_str()) {
            return (
                StatusCode::PRECONDITION_FAILED,
                Json(json!({"error": {"code": "etagMismatch"}})),
            )
                .into_response();
        }
    }
    let sid = format!("sess_{}", g.uploads.len() + 1);
    let upload_url = format!(
        "{}/upload-sessions/{}/{}",
        g.upload_base_url, sid, UPLOAD_SECRET_SEGMENT
    );
    g.uploads.insert(
        sid,
        (rel, conflict == "replace", if_match, Vec::new(), false),
    );
    Json(json!({
        "uploadUrl": upload_url,
        "expirationDateTime": "2027-01-01T00:00:00Z",
    }))
    .into_response()
}

async fn mock_upload_chunk(
    State(st): State<Arc<Mutex<MockGraphState>>>,
    Path((sid, _secret)): Path<(String, String)>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let content_range = headers
        .get(axum::http::header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let mut g = st.lock().unwrap();
    if g.fail_next_chunk_with_url_echo {
        g.fail_next_chunk_with_url_echo = false;
        let leaked = format!(
            "upstream rejected {}/upload-sessions/{}/{}",
            g.upload_base_url, sid, UPLOAD_SECRET_SEGMENT
        );
        return (StatusCode::INTERNAL_SERVER_ERROR, leaked).into_response();
    }
    let Some((rel, _overwrite, _etag, buf, _aborted)) = g.uploads.get_mut(&sid) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    buf.extend_from_slice(&body);
    let total: usize = content_range
        .split('/')
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if buf.len() == total {
        let rel_owned = rel.clone();
        let data = buf.clone();
        let next_etag = format!("\"etag-chunked-{}\"", g.files.len() + 1);
        g.files.insert(rel_owned.clone(), (next_etag.clone(), data));
        return Json(json!({
            "id": format!("chunked_{}", rel_owned.replace('/', "_")),
            "name": rel_owned.rsplit('/').next().unwrap_or(&rel_owned),
            "size": total,
            "eTag": next_etag,
        }))
        .into_response();
    }
    (StatusCode::ACCEPTED, Json(json!({"nextExpectedRanges": [format!("{}-", buf.len())]})))
        .into_response()
}

async fn mock_upload_abort(
    State(st): State<Arc<Mutex<MockGraphState>>>,
    Path((sid, _secret)): Path<(String, String)>,
) -> Response {
    let mut g = st.lock().unwrap();
    g.aborted_uploads.push(sid.clone());
    if let Some(entry) = g.uploads.get_mut(&sid) {
        entry.4 = true;
    }
    StatusCode::NO_CONTENT.into_response()
}

fn make_m365_config(graph_base: &str, enable_send: bool) -> M365PackConfig {
    let mut mailboxes = BTreeMap::new();
    mailboxes.insert(
        "ops".to_string(),
        MailboxAliasConfig {
            upn: "ops@example.com".to_string(),
            allow_draft: true,
            allow_send: true,
        },
    );
    mailboxes.insert(
        "readonly_mb".to_string(),
        MailboxAliasConfig {
            upn: "readonly@example.com".to_string(),
            allow_draft: false,
            allow_send: false,
        },
    );
    let mut sites = BTreeMap::new();
    sites.insert(
        "docs".to_string(),
        SharePointAliasConfig {
            site_id: "site-001".to_string(),
            drive_id: "drive-001".to_string(),
            staging_root: "AgentStaging".to_string(),
            allow_write: true,
        },
    );
    M365PackConfig {
        bind_addr: "127.0.0.1:0".to_string(),
        tenant_id: "tenant-123".to_string(),
        client_id: "client-456".to_string(),
        client_secret_env: "M365_TEST_SECRET".to_string(),
        graph_base_url: format!("{graph_base}/v1.0"),
        token_url: Some(format!("{graph_base}/oauth2/token")),
        caller_bearer_token_env: Some("M365_TEST_CALLER".to_string()),
        caller_entra_jwks_url: None,
        caller_entra_issuer: None,
        caller_entra_audience: None,
        strict_broad_scope_check: true,
        enable_send,
        allow_exec_token_staging: false,
        exec_ro_client_id: None,
        exec_ro_client_secret_env: None,
        mailboxes,
        sharepoint_sites: sites,
    }
}

async fn spawn_m365_pack(cfg: M365PackConfig) -> (String, CancellationToken) {
    let http = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap();
    let auth = Arc::new(
        M365CallerAuth::new(http.clone(), Some(CALLER_TOKEN.to_string()), None, None, None)
            .unwrap(),
    );
    let graph = Arc::new(GraphClient::with_extra_secrets(
        Arc::new(cfg),
        http,
        CLIENT_SECRET.to_string(),
        vec![CALLER_TOKEN.to_string()],
    ));
    graph.startup_scope_check().await.unwrap();

    let sd = CancellationToken::new();
    let app = build_m365_router(graph, auth, sd.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), sd)
}

fn init_rustls() {
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();
}

#[tokio::test]
async fn test_m365_01_fail_closed_auth_and_broad_scope_startup_guard() {
    init_rustls();
    let http = reqwest::Client::new();
    // 1. Refuses anonymous bind when neither bearer nor Entra JWT is configured.
    let anon = M365CallerAuth::new(http.clone(), None, None, None, None);
    assert!(anon.is_err(), "anonymous bind MUST be rejected fail-closed");

    // 2. Rejects short weak bearer tokens (< 24 chars).
    let weak = M365CallerAuth::new(http.clone(), Some("short-token".into()), None, None, None);
    assert!(weak.is_err(), "short bearer token MUST be rejected");

    // 3. Startup broad-scope check FAILS when wildcard broad roles (`Sites.Manage.All`, `Mail.*`,
    //    `Files.*.All`) appear in token, including padded base64url JWTs, AND `strict_broad_scope_check=false`
    //    cannot be disabled in config validation!
    let (graph_bad, _) = spawn_mock_graph(vec![
        "Sites.Selected".to_string(),
        "Sites.Manage.All".to_string(),
        "Mail.ReadBasic".to_string(),
    ])
    .await;
    let mut cfg_bypass = make_m365_config(&graph_bad, false);
    cfg_bypass.strict_broad_scope_check = false;
    assert!(
        cfg_bypass.validate().is_err(),
        "strict_broad_scope_check=false MUST be refused by config validation"
    );
    let cfg_bad = Arc::new(make_m365_config(&graph_bad, false));
    let client_bad = GraphClient::new(cfg_bad, http.clone(), CLIENT_SECRET.to_string());
    let err = client_bad.startup_scope_check().await.unwrap_err();
    match err {
        GraphError::BroadScopesDetected(roles) => {
            assert!(roles.contains(&"Sites.Manage.All".to_string()));
            assert!(roles.contains(&"Mail.ReadBasic".to_string()));
        }
        other => panic!("expected BroadScopesDetected, got {other:?}"),
    }

    // Verify padded base64url JWT payload still detects broad scopes and malformed token fails closed!
    let padded_payload = base64::engine::general_purpose::URL_SAFE
        .encode(json!({"roles": ["Files.ReadWrite.All"]}).to_string());
    let padded_jwt = format!("eyJhbGciOiJSUzI1NiJ9.{padded_payload}.sig");
    let detected = petunia_pack_m365::detect_broad_entra_roles(&padded_jwt).unwrap();
    assert_eq!(detected, vec!["Files.ReadWrite.All".to_string()]);
    assert!(
        petunia_pack_m365::detect_broad_entra_roles("not-a-jwt").is_err(),
        "malformed non-JWT token MUST fail closed"
    );

    // 4. Startup PASSES with least-privilege `Sites.Selected`, and HTTP /mcp rejects unauth callers.
    let (graph_ok, _) = spawn_mock_graph(vec!["Sites.Selected".to_string()]).await;
    let (pack_url, sd) = spawn_m365_pack(make_m365_config(&graph_ok, false)).await;

    let health = http.get(format!("{pack_url}/health")).send().await.unwrap();
    assert_eq!(health.status(), StatusCode::OK);

    let unauth = http
        .post(format!("{pack_url}/mcp"))
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    let wrong = http
        .post(format!("{pack_url}/mcp"))
        .bearer_auth("wrong_bearer_token_0000000000000000")
        .json(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}))
        .send()
        .await
        .unwrap();
    assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);

    sd.cancel();
}

#[tokio::test]
async fn test_m365_02_send_gate_mail_aliases_and_no_tenant_search() {
    init_rustls();
    let (graph_url, graph_st) = spawn_mock_graph(vec!["Sites.Selected".to_string()]).await;

    // A. `enable_send = false`: `mail_send_draft` MUST NOT be advertised and MUST fail if invoked.
    let (pack_nosend, sd1) = spawn_m365_pack(make_m365_config(&graph_url, false)).await;
    let reg = McpRegistry::new(McpRegistry::build_default_reqwest().unwrap());
    let pack_cfg = McpPackConfig {
        id: "m365".to_string(),
        url: format!("{pack_nosend}/mcp"),
        bearer_token_env: None,
        timeout_seconds: 30,
        max_json_response_bytes: 16 * 1024 * 1024,
        ownership_mode: petunia_types::OwnershipMode::Engine,
        guard_key: None,
        daily_limit_units: None,
        conflict_suspend_threshold: 2,
        conflict_window_seconds: 600,
        locked_argument_keys: Vec::new(),
        tool_overrides: BTreeMap::new(),
    };
    reg.connect_pack(pack_cfg.clone(), Some(CALLER_TOKEN.to_string()))
        .await
        .unwrap();

    let tools = reg
        .list_tools_for_authority(petunia_types::Authority::Admin)
        .await;
    let names: Vec<String> = tools.iter().map(|t| t.upstream_name.clone()).collect();
    assert!(names.contains(&"m365_get_context".to_string()));
    assert!(names.contains(&"mail_list_messages".to_string()));
    assert!(names.contains(&"mail_create_draft".to_string()));
    assert!(names.contains(&"sp_stage_file".to_string()));
    assert!(names.contains(&"sp_upload_begin".to_string()));
    assert!(
        !names.contains(&"mail_send_draft".to_string()),
        "mail_send_draft MUST be hidden when M365_ENABLE_SEND=false"
    );
    assert!(
        !names.iter().any(|n| n.contains("search") || n.contains("teams")),
        "zero tenant search or app-only Teams write tools allowed in packs/m365: {names:?}"
    );

    // Call `mail_list_messages` and verify Prefer: IdType="ImmutableId" reached Graph.
    let list_res = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_mail_list_messages".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({"mailbox_alias": "ops", "folder": "inbox", "top": 5}),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(!list_res.is_error);
    assert!(graph_st.lock().unwrap().saw_immutable_id_prefer);

    // Unknown mailbox alias fails cleanly.
    let bad_alias = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_mail_list_messages".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({"mailbox_alias": "ceo@example.com"}),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(bad_alias.is_error);
    sd1.cancel();

    // B. `enable_send = true`: `mail_send_draft` is exposed, succeeds on `ops`, rejected on `readonly_mb`.
    let (pack_send, sd2) = spawn_m365_pack(make_m365_config(&graph_url, true)).await;
    let reg2 = McpRegistry::new(McpRegistry::build_default_reqwest().unwrap());
    let mut cfg2 = pack_cfg;
    cfg2.url = format!("{pack_send}/mcp");
    reg2.connect_pack(cfg2, Some(CALLER_TOKEN.to_string()))
        .await
        .unwrap();

    let draft_res = reg2
        .call_tool(
            McpCallRequest {
                external_name: "m365_mail_create_draft".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({
                    "mailbox_alias": "ops",
                    "to": ["bob@example.com"],
                    "subject": "Status",
                    "body_text": "All good."
                }),
                idempotency_key: Some("ec_draft_1".to_string()),
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(!draft_res.is_error);
    let draft_id = draft_res.output["id"].as_str().unwrap().to_string();

    // Denied on mailbox alias with `allow_send = false`
    let denied_send = reg2
        .call_tool(
            McpCallRequest {
                external_name: "m365_mail_send_draft".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({"mailbox_alias": "readonly_mb", "draft_id": draft_id}),
                idempotency_key: Some("ec_send_denied".to_string()),
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(denied_send.is_error);

    // Allowed on `ops`
    let ok_send = reg2
        .call_tool(
            McpCallRequest {
                external_name: "m365_mail_send_draft".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({"mailbox_alias": "ops", "draft_id": draft_id}),
                idempotency_key: Some("ec_send_ok".to_string()),
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(!ok_send.is_error);
    assert_eq!(graph_st.lock().unwrap().sent_drafts, vec!["AAMkDRAFT001"]);
    sd2.cancel();
}

#[tokio::test]
async fn test_m365_03_sharepoint_conflict_etag_chunked_upload_and_upload_url_secrecy() {
    init_rustls();
    let (graph_url, graph_st) = spawn_mock_graph(vec!["Sites.Selected".to_string()]).await;
    let (pack_url, sd) = spawn_m365_pack(make_m365_config(&graph_url, false)).await;

    let reg = McpRegistry::new(McpRegistry::build_default_reqwest().unwrap());
    reg.connect_pack(
        McpPackConfig {
            id: "m365".to_string(),
            url: format!("{pack_url}/mcp"),
            bearer_token_env: None,
            timeout_seconds: 30,
            max_json_response_bytes: 16 * 1024 * 1024,
            ownership_mode: petunia_types::OwnershipMode::Engine,
            guard_key: None,
            daily_limit_units: None,
            conflict_suspend_threshold: 2,
            conflict_window_seconds: 600,
            locked_argument_keys: Vec::new(),
            tool_overrides: BTreeMap::new(),
        },
        Some(CALLER_TOKEN.to_string()),
    )
    .await
    .unwrap();

    // 1. Path traversal escapes staging root -> rejected!
    let trav = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_sp_stage_file".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({
                    "site_alias": "docs",
                    "relative_path": "../Outside/escape.txt",
                    "content_base64": STANDARD.encode(b"nope"),
                }),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(trav.is_error, "path traversal MUST be rejected");

    // 2. First small file stage succeeds (`conflictBehavior=fail` default).
    let v1_bytes = b"version one payload";
    let v1_sha = sha256_hex(v1_bytes);
    let stage1 = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_sp_stage_file".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({
                    "site_alias": "docs",
                    "relative_path": "Batch1/report.txt",
                    "content_base64": STANDARD.encode(v1_bytes),
                    "expected_sha256": v1_sha,
                }),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(!stage1.is_error, "initial stage should succeed: {:?}", stage1.output);
    let etag1 = stage1.output["eTag"].as_str().unwrap().to_string();

    // 3. Second write to same path with default `overwrite=false` -> 409 Conflict!
    let conflict_res = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_sp_stage_file".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({
                    "site_alias": "docs",
                    "relative_path": "Batch1/report.txt",
                    "content_base64": STANDARD.encode(b"overwrite attempt"),
                }),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(conflict_res.is_error);
    assert_eq!(conflict_res.output["http_status"].as_u64(), Some(409));

    // 4. `overwrite=true` WITHOUT `if_match_etag` -> rejected locally!
    let no_etag = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_sp_stage_file".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({
                    "site_alias": "docs",
                    "relative_path": "Batch1/report.txt",
                    "content_base64": STANDARD.encode(b"v2"),
                    "overwrite": true,
                }),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(no_etag.is_error);

    // 5. `overwrite=true` WITH wrong eTag -> 409/412 Conflict!
    let bad_etag = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_sp_stage_file".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({
                    "site_alias": "docs",
                    "relative_path": "Batch1/report.txt",
                    "content_base64": STANDARD.encode(b"v2"),
                    "overwrite": true,
                    "if_match_etag": "\"wrong-etag\"",
                }),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(bad_etag.is_error);

    // 6. `overwrite=true` WITH matching eTag -> succeeds!
    let ok_overwrite = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_sp_stage_file".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({
                    "site_alias": "docs",
                    "relative_path": "Batch1/report.txt",
                    "content_base64": STANDARD.encode(b"version two payload"),
                    "overwrite": true,
                    "if_match_etag": etag1,
                }),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(!ok_overwrite.is_error);

    // 7. Chunked 320-KiB-aligned upload + strict `uploadUrl` secrecy across responses & errors!
    let chunk1 = vec![0x41u8; GRAPH_UPLOAD_ALIGNMENT_BYTES as usize]; // exact 320 KiB
    let chunk2 = b"final trailing 123 bytes!".to_vec();
    let mut full = Vec::with_capacity(chunk1.len() + chunk2.len());
    full.extend_from_slice(&chunk1);
    full.extend_from_slice(&chunk2);
    let full_sha = sha256_hex(&full);

    let begin_res = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_sp_upload_begin".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({
                    "site_alias": "docs",
                    "relative_path": "Batch2/large.bin",
                    "total_size": full.len(),
                    "expected_sha256": full_sha,
                }),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(!begin_res.is_error);
    assert!(
        !begin_res.output.to_string().contains(UPLOAD_SECRET_SEGMENT),
        "signed uploadUrl MUST NEVER appear in sp_upload_begin output"
    );
    let session_id = begin_res.output["upload_session_id"]
        .as_str()
        .unwrap()
        .to_string();

    // Non-final misaligned chunk (100 bytes) rejected!
    let misalign = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_sp_upload_chunk".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({
                    "upload_session_id": session_id,
                    "offset": 0,
                    "chunk_base64": STANDARD.encode(&chunk1[..100]),
                }),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(misalign.is_error);

    // Simulate upstream 500 echoing the signed `uploadUrl`: pack MUST redact it!
    graph_st.lock().unwrap().fail_next_chunk_with_url_echo = true;
    let err_chunk = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_sp_upload_chunk".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({
                    "upload_session_id": session_id,
                    "offset": 0,
                    "chunk_base64": STANDARD.encode(&chunk1),
                }),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(err_chunk.is_error);
    assert!(
        !err_chunk.output.to_string().contains(UPLOAD_SECRET_SEGMENT),
        "signed uploadUrl MUST be redacted even in upstream 500 error text: {}",
        err_chunk.output
    );

    // Upload chunk 1 (320 KiB) & chunk 2 (final) cleanly, then commit!
    let c1 = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_sp_upload_chunk".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({
                    "upload_session_id": session_id,
                    "offset": 0,
                    "chunk_base64": STANDARD.encode(&chunk1),
                }),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(!c1.is_error);

    let c2 = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_sp_upload_chunk".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({
                    "upload_session_id": session_id,
                    "offset": chunk1.len(),
                    "chunk_base64": STANDARD.encode(&chunk2),
                }),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(!c2.is_error);
    assert_eq!(c2.output["complete_ready"].as_bool(), Some(true));

    let committed = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_sp_upload_commit".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({"upload_session_id": session_id}),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(!committed.is_error, "commit failed: {}", committed.output);
    assert_eq!(committed.output["sha256"].as_str(), Some(full_sha.as_str()));
    assert!(!committed.output.to_string().contains(UPLOAD_SECRET_SEGMENT));

    // 8. Corrupt SHA-256 on final chunk aborts session BEFORE committing into SharePoint!
    let bad_begin = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_sp_upload_begin".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({
                    "site_alias": "docs",
                    "relative_path": "Batch2/corrupt.bin",
                    "total_size": 10,
                    "expected_sha256": "0".repeat(64),
                }),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    let bad_sid = bad_begin.output["upload_session_id"]
        .as_str()
        .unwrap()
        .to_string();
    let bad_chunk = reg
        .call_tool(
            McpCallRequest {
                external_name: "m365_sp_upload_chunk".to_string(),
                user_email: "alice@example.com".to_string(),
                arguments: json!({
                    "upload_session_id": bad_sid,
                    "offset": 0,
                    "chunk_base64": STANDARD.encode(b"0123456789"),
                }),
                idempotency_key: None,
                locked_arguments: HashMap::new(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(bad_chunk.is_error);
    {
        let g = graph_st.lock().unwrap();
        assert!(
            !g.files.contains_key("AgentStaging/Batch2/corrupt.bin"),
            "corrupt final chunk MUST NOT be committed to SharePoint"
        );
        assert!(
            !g.aborted_uploads.is_empty(),
            "corrupt session MUST send DELETE to abort uploadUrl"
        );
    }

    tokio::time::sleep(Duration::from_millis(20)).await;
    sd.cancel();
}
