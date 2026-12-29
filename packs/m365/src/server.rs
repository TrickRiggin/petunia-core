// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::graph::{GraphClient, GraphError};
use axum::extract::Request;
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use petunia_channels::{
    constant_time_eq_str, extract_bearer, JwtValidationPolicy, Rs256JwksVerifier,
};
use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ListToolsResult,
    PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool, ToolAnnotations,
};
use rmcp::service::{RequestContext, RoleServer};
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use rmcp::ErrorData as McpError;
use serde_json::{json, Map, Value};
use std::borrow::Cow;
use std::sync::Arc;
use time::OffsetDateTime;
use tokio_util::sync::CancellationToken;

pub const MIN_M365_CALLER_TOKEN_LEN: usize = 24;

#[derive(Clone)]
pub struct M365CallerAuth {
    bearer_token: Option<String>,
    entra_verifier: Option<Rs256JwksVerifier>,
    entra_issuer: Option<String>,
    entra_audience: Option<String>,
}

impl M365CallerAuth {
    pub fn new(
        http: reqwest::Client,
        bearer_token: Option<String>,
        entra_jwks_url: Option<String>,
        entra_issuer: Option<String>,
        entra_audience: Option<String>,
    ) -> Result<Self, String> {
        let clean_bearer = match bearer_token {
            Some(tok) if !tok.trim().is_empty() => {
                let t = tok.trim().to_string();
                if t.len() < MIN_M365_CALLER_TOKEN_LEN {
                    return Err(format!(
                        "M365 caller bearer token must be at least {MIN_M365_CALLER_TOKEN_LEN} characters"
                    ));
                }
                Some(t)
            }
            _ => None,
        };
        let entra_verifier = match (&entra_jwks_url, &entra_issuer, &entra_audience) {
            (Some(jwks), Some(iss), Some(aud))
                if !jwks.trim().is_empty() && !iss.trim().is_empty() && !aud.trim().is_empty() =>
            {
                Some(Rs256JwksVerifier::from_jwks_url(http, jwks.clone()))
            }
            _ => None,
        };

        // Fail closed (`SPEC.md` §7.3): ZERO anonymous binds allowed!
        if clean_bearer.is_none() && entra_verifier.is_none() {
            return Err(
                "packs/m365 refuses anonymous bind: configure caller_bearer_token_env or Entra JWT verification"
                    .into(),
            );
        }

        Ok(Self {
            bearer_token: clean_bearer,
            entra_verifier,
            entra_issuer,
            entra_audience,
        })
    }

    pub async fn verify_headers(&self, headers: &HeaderMap) -> bool {
        let Some(provided) = extract_bearer(headers) else {
            return false;
        };
        if let Some(ref expected) = self.bearer_token
            && constant_time_eq_str(expected, provided)
        {
            return true;
        }
        if let (Some(verifier), Some(iss), Some(aud)) = (
            &self.entra_verifier,
            &self.entra_issuer,
            &self.entra_audience,
        ) {
            let policy = JwtValidationPolicy {
                expected_issuers: vec![iss.clone()],
                expected_audience: aud.clone(),
                required_endorsement: None,
                max_clock_skew_seconds: 60,
            };
            let now = OffsetDateTime::now_utc().unix_timestamp();
            if verifier.verify(provided, &policy, now).await.is_ok() {
                return true;
            }
        }
        false
    }
}

#[derive(Clone)]
pub struct M365McpHandler {
    graph: Arc<GraphClient>,
}

impl M365McpHandler {
    pub fn new(graph: Arc<GraphClient>) -> Self {
        Self { graph }
    }

    fn tool_catalog(&self) -> Vec<Tool> {
        let mut tools = vec![
            mk_tool(
                "m365_get_context",
                "List configured Exchange mailbox aliases and SharePoint Sites.Selected aliases.",
                json!({"type": "object", "properties": {}}),
                true,
                false,
            ),
            mk_tool(
                "mail_list_messages",
                "List recent messages in an explicitly configured Exchange mailbox alias.",
                json!({
                    "type": "object",
                    "properties": {
                        "mailbox_alias": { "type": "string" },
                        "folder": { "type": "string", "default": "inbox" },
                        "top": { "type": "integer", "minimum": 1, "maximum": 50 }
                    },
                    "required": ["mailbox_alias"]
                }),
                true,
                false,
            ),
            mk_tool(
                "mail_get_message",
                "Read a single message by ImmutableId in an explicitly configured Exchange mailbox alias.",
                json!({
                    "type": "object",
                    "properties": {
                        "mailbox_alias": { "type": "string" },
                        "message_id": { "type": "string" }
                    },
                    "required": ["mailbox_alias", "message_id"]
                }),
                true,
                false,
            ),
            mk_tool(
                "mail_list_attachments",
                "List attachment metadata for a message in an explicitly configured Exchange mailbox alias.",
                json!({
                    "type": "object",
                    "properties": {
                        "mailbox_alias": { "type": "string" },
                        "message_id": { "type": "string" }
                    },
                    "required": ["mailbox_alias", "message_id"]
                }),
                true,
                false,
            ),
            mk_tool(
                "mail_create_draft",
                "Create a draft email inside an explicitly configured Exchange mailbox alias.",
                json!({
                    "type": "object",
                    "properties": {
                        "mailbox_alias": { "type": "string" },
                        "to": { "type": "array", "items": { "type": "string" } },
                        "subject": { "type": "string" },
                        "body_text": { "type": "string" }
                    },
                    "required": ["mailbox_alias", "to", "subject", "body_text"]
                }),
                false,
                false,
            ),
            mk_tool(
                "sp_list_libraries",
                "List document libraries on an explicitly configured Sites.Selected SharePoint alias.",
                json!({
                    "type": "object",
                    "properties": { "site_alias": { "type": "string" } },
                    "required": ["site_alias"]
                }),
                true,
                false,
            ),
            mk_tool(
                "sp_list_children",
                "List children of a folder inside an explicitly configured SharePoint alias.",
                json!({
                    "type": "object",
                    "properties": {
                        "site_alias": { "type": "string" },
                        "relative_path": { "type": "string" }
                    },
                    "required": ["site_alias"]
                }),
                true,
                false,
            ),
            mk_tool(
                "sp_get_item",
                "Get DriveItem metadata and eTag for a relative path inside a configured SharePoint alias.",
                json!({
                    "type": "object",
                    "properties": {
                        "site_alias": { "type": "string" },
                        "relative_path": { "type": "string" }
                    },
                    "required": ["site_alias", "relative_path"]
                }),
                true,
                false,
            ),
            mk_tool(
                "sp_create_folder",
                "Create a folder beneath the configured SharePoint staging root (conflictBehavior=fail).",
                json!({
                    "type": "object",
                    "properties": {
                        "site_alias": { "type": "string" },
                        "parent_relative_path": { "type": "string" },
                        "folder_name": { "type": "string" }
                    },
                    "required": ["site_alias", "folder_name"]
                }),
                false,
                false,
            ),
            mk_tool(
                "sp_stage_file",
                "Stage a small file (<= 4 MiB) under the SharePoint staging root. Defaults to conflictBehavior=fail; overwrite requires explicit overwrite=true + if_match_etag.",
                json!({
                    "type": "object",
                    "properties": {
                        "site_alias": { "type": "string" },
                        "relative_path": { "type": "string" },
                        "content_base64": { "type": "string" },
                        "expected_sha256": { "type": "string" },
                        "overwrite": { "type": "boolean", "default": false },
                        "if_match_etag": { "type": "string" }
                    },
                    "required": ["site_alias", "relative_path", "content_base64"]
                }),
                false,
                false,
            ),
            mk_tool(
                "sp_upload_begin",
                "Start a 320-KiB-aligned chunked SharePoint upload session under staging_root (uploadUrl stays strictly server-side; defaults to conflictBehavior=fail).",
                json!({
                    "type": "object",
                    "properties": {
                        "site_alias": { "type": "string" },
                        "relative_path": { "type": "string" },
                        "total_size": { "type": "integer", "minimum": 1 },
                        "expected_sha256": { "type": "string" },
                        "overwrite": { "type": "boolean", "default": false },
                        "if_match_etag": { "type": "string" }
                    },
                    "required": ["site_alias", "relative_path", "total_size", "expected_sha256"]
                }),
                false,
                false,
            ),
            mk_tool(
                "sp_upload_chunk",
                "Upload one sequential 320-KiB-aligned (or final) chunk to an active SharePoint upload session.",
                json!({
                    "type": "object",
                    "properties": {
                        "upload_session_id": { "type": "string" },
                        "offset": { "type": "integer", "minimum": 0 },
                        "chunk_base64": { "type": "string" }
                    },
                    "required": ["upload_session_id", "offset", "chunk_base64"]
                }),
                false,
                false,
            ),
            mk_tool(
                "sp_upload_commit",
                "Verify total bytes + streaming SHA-256 and commit an active SharePoint chunked upload session.",
                json!({
                    "type": "object",
                    "properties": { "upload_session_id": { "type": "string" } },
                    "required": ["upload_session_id"]
                }),
                false,
                false,
            ),
            mk_tool(
                "sp_upload_abort",
                "Abort and delete an active SharePoint upload session.",
                json!({
                    "type": "object",
                    "properties": { "upload_session_id": { "type": "string" } },
                    "required": ["upload_session_id"]
                }),
                false,
                false,
            ),
        ];

        // `mail_send_draft` is strictly gated by `M365_ENABLE_SEND=true` (`SPEC.md` §7.3)!
        if self.graph.config.enable_send {
            tools.push(mk_tool(
                "mail_send_draft",
                "Send an existing draft email from an explicitly authorized Exchange mailbox alias.",
                json!({
                    "type": "object",
                    "properties": {
                        "mailbox_alias": { "type": "string" },
                        "draft_id": { "type": "string" }
                    },
                    "required": ["mailbox_alias", "draft_id"]
                }),
                false,
                true,
            ));
        }

        tools
    }

    async fn dispatch(&self, name: &str, args: &Map<String, Value>) -> Result<Value, GraphError> {
        let req_str = |k: &str| -> Result<&str, GraphError> {
            args.get(k)
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| GraphError::InvalidInput(format!("missing required string '{k}'")))
        };

        match name {
            "m365_get_context" => Ok(self.graph.get_context()),
            "mail_list_messages" => {
                let mb = req_str("mailbox_alias")?;
                let folder = args
                    .get("folder")
                    .and_then(Value::as_str)
                    .unwrap_or("inbox");
                let top = args.get("top").and_then(Value::as_u64).unwrap_or(20) as u32;
                self.graph.mail_list_messages(mb, folder, top).await
            }
            "mail_get_message" => {
                self.graph
                    .mail_get_message(req_str("mailbox_alias")?, req_str("message_id")?)
                    .await
            }
            "mail_list_attachments" => {
                self.graph
                    .mail_list_attachments(req_str("mailbox_alias")?, req_str("message_id")?)
                    .await
            }
            "mail_create_draft" => {
                let mb = req_str("mailbox_alias")?;
                let to: Vec<String> = args
                    .get("to")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(Value::as_str)
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                self.graph
                    .mail_create_draft(mb, &to, req_str("subject")?, req_str("body_text")?)
                    .await
            }
            "mail_send_draft" => {
                self.graph
                    .mail_send_draft(req_str("mailbox_alias")?, req_str("draft_id")?)
                    .await
            }
            "sp_list_libraries" => self.graph.sp_list_libraries(req_str("site_alias")?).await,
            "sp_list_children" => {
                self.graph
                    .sp_list_children(
                        req_str("site_alias")?,
                        args.get("relative_path").and_then(Value::as_str),
                    )
                    .await
            }
            "sp_get_item" => {
                self.graph
                    .sp_get_item(req_str("site_alias")?, req_str("relative_path")?)
                    .await
            }
            "sp_create_folder" => {
                self.graph
                    .sp_create_folder(
                        req_str("site_alias")?,
                        args.get("parent_relative_path").and_then(Value::as_str),
                        req_str("folder_name")?,
                    )
                    .await
            }
            "sp_stage_file" => {
                self.graph
                    .sp_stage_file(
                        req_str("site_alias")?,
                        req_str("relative_path")?,
                        req_str("content_base64")?,
                        args.get("expected_sha256").and_then(Value::as_str),
                        args.get("overwrite").and_then(Value::as_bool).unwrap_or(false),
                        args.get("if_match_etag").and_then(Value::as_str),
                    )
                    .await
            }
            "sp_upload_begin" => {
                let total_size = args
                    .get("total_size")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| GraphError::InvalidInput("missing integer 'total_size'".into()))?;
                self.graph
                    .sp_upload_begin(
                        req_str("site_alias")?,
                        req_str("relative_path")?,
                        total_size,
                        req_str("expected_sha256")?,
                        args.get("overwrite").and_then(Value::as_bool).unwrap_or(false),
                        args.get("if_match_etag").and_then(Value::as_str),
                    )
                    .await
            }
            "sp_upload_chunk" => {
                let offset = args
                    .get("offset")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| GraphError::InvalidInput("missing integer 'offset'".into()))?;
                self.graph
                    .sp_upload_chunk(
                        req_str("upload_session_id")?,
                        offset,
                        req_str("chunk_base64")?,
                    )
                    .await
            }
            "sp_upload_commit" => {
                self.graph
                    .sp_upload_commit(req_str("upload_session_id")?)
                    .await
            }
            "sp_upload_abort" => {
                self.graph
                    .sp_upload_abort(req_str("upload_session_id")?)
                    .await
            }
            other => Err(GraphError::InvalidInput(format!("unknown M365 tool '{other}'"))),
        }
    }
}

impl ServerHandler for M365McpHandler {
    fn get_info(&self) -> ServerConfig {
        let mut cfg = ServerConfig::default();
        cfg.capabilities = ServerCapabilities::builder().enable_tools().build();
        cfg
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult::with_all_items(self.tool_catalog()))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let empty = Map::new();
        let args = request.arguments.as_ref().unwrap_or(&empty);
        let result = match self.dispatch(request.name.as_ref(), args).await {
            Ok(val) => {
                let mut res = CallToolResult::success(vec![ContentBlock::text(val.to_string())]);
                res.structured_content = Some(val);
                res
            }
            Err(err) => {
                let http_status = match &err {
                    GraphError::Conflict(_) => Some(409),
                    GraphError::NotFound(_) => Some(404),
                    GraphError::Http { status, .. } => Some(*status),
                    _ => None,
                };
                let body = json!({
                    "ok": false,
                    "http_status": http_status,
                    "error": self.graph.redact_error(&err.to_string()),
                });
                let mut res = CallToolResult::error(vec![ContentBlock::text(body.to_string())]);
                res.structured_content = Some(body);
                res
            }
        };
        Ok(CallToolResponse::Complete(result))
    }
}

fn mk_tool(
    name: &'static str,
    desc: &'static str,
    schema: Value,
    read_only: bool,
    destructive: bool,
) -> Tool {
    let schema_map = match schema {
        Value::Object(m) => Arc::new(m),
        _ => Arc::new(Map::new()),
    };
    Tool::new(Cow::Borrowed(name), Cow::Borrowed(desc), schema_map).with_annotations(
        ToolAnnotations::from_raw(
            None,
            Some(read_only),
            Some(destructive),
            Some(read_only),
            Some(true),
        ),
    )
}

/// Builds the authenticated Streamable HTTP MCP server router for `packs/m365` (`SPEC.md` §7.3):
/// - `legacy_session_mode: false` (stateless Streamable HTTP on `/mcp`)
/// - Fail-closed caller auth middleware (Bearer token or verified Entra RS256 JWT; zero anonymous binds!)
/// - Unauthenticated `GET /health` liveness endpoint
pub fn build_m365_router(
    graph: Arc<GraphClient>,
    auth: Arc<M365CallerAuth>,
    shutdown: CancellationToken,
) -> Router {
    let handler = M365McpHandler::new(graph);
    let mut http_cfg = StreamableHttpServerConfig::default();
    http_cfg.legacy_session_mode = false;
    http_cfg.json_response = true;
    http_cfg.cancellation_token = shutdown;

    let service = StreamableHttpService::new(
        move || Ok(handler.clone()),
        Arc::new(LocalSessionManager::default()),
        http_cfg,
    );

    let mcp_router = Router::new()
        .nest_service("/mcp", service)
        .layer(middleware::from_fn_with_state(auth, require_m365_caller_auth));

    Router::new()
        .route("/health", get(|| async { Json(json!({"status": "ok"})) }))
        .merge(mcp_router)
}

async fn require_m365_caller_auth(
    axum::extract::State(auth): axum::extract::State<Arc<M365CallerAuth>>,
    req: Request,
    next: Next,
) -> Response {
    if !auth.verify_headers(req.headers()).await {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"code": "unauthorized", "message": "valid caller bearer token or Entra JWT required"}})),
        )
            .into_response();
    }
    next.run(req).await
}
