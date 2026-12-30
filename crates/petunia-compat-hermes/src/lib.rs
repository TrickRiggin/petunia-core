// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod auth;
pub mod replay;

pub use auth::{
    derive_profile_api_key, extract_bearer_token, validate_idempotency_key, validate_profile_slug,
    validate_requester_email, validate_root_api_key, validate_run_id, validate_session_id,
    verify_constant_time, CompatAuthError, MIN_ROOT_API_KEY_LEN,
};
pub use replay::{
    ReplayAttemptRecord, ReplayCase, ReplayCaseReport, ReplayConfig, ReplayError, ReplayReport,
    ReplayRunner,
};

use axum::body::{to_bytes, Body};
use axum::extract::{DefaultBodyLimit, Path, Query, State};
use axum::http::header::CONTENT_LENGTH;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use petunia_db::{
    CompatRunView, CompatSubmitOutcome, DbError, PetuniaDb, SubmitCompatHermesRunInput, UserRow,
};
use petunia_sandbox::{ProfileKeyProvider, SandboxBackend};
use petunia_types::{
    canonical_json_sha256, normalize_bearer_secret, redact_sensitive_text,
    redact_sensitive_text_with_secrets, sanitize_safe_output_with_secrets,
    sandbox_profile_for_email, sha256_hex, Authority, ContentBlock, ModelSpec,
    PetuniaConfig, UserStatus,
};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use tracing::{info, warn};

/// Allowed JSON fields on `POST /p/<profile>/v1/runs`.
/// Per-request model/provider/system-prompt overrides are intentionally rejected so attested
/// server configuration remains the sole inference authority.
const ALLOWED_SUBMIT_FIELDS: &[&str] = &["input", "session_id"];

pub struct CompatHermesState {
    pub db: PetuniaDb,
    pub config: Arc<PetuniaConfig>,
    pub sandbox: Option<Arc<dyn SandboxBackend>>,
    pub key_provider: Option<Arc<dyn ProfileKeyProvider>>,
    root_api_key: String,
    pub max_concurrent_runs: Option<usize>,
    enroll_locks: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

impl fmt::Debug for CompatHermesState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompatHermesState")
            .field("has_sandbox", &self.sandbox.is_some())
            .field("has_key_provider", &self.key_provider.is_some())
            .field("max_concurrent_runs", &self.max_concurrent_runs)
            .field("root_api_key", &"[REDACTED]")
            .finish()
    }
}

impl CompatHermesState {
    pub fn new(
        db: PetuniaDb,
        config: Arc<PetuniaConfig>,
        sandbox: Option<Arc<dyn SandboxBackend>>,
        key_provider: Option<Arc<dyn ProfileKeyProvider>>,
        root_api_key: String,
    ) -> Result<Self, CompatAuthError> {
        validate_root_api_key(&root_api_key)?;
        // Register root key + all env-resolved MCP pack bearer tokens directly on `db` so even
        // standalone/split-DB `CompatHermesState` instances scrub short tokens on ingress, errors,
        // GET runs, and `/api/sessions/<id>/messages` (`SPEC.md` §10.3).
        let mut init_secrets = vec![root_api_key.clone()];
        for pack in &config.mcp_packs {
            if let Some(env_name) = pack.bearer_token_env.as_deref()
                && let Ok(raw) = std::env::var(env_name)
                && let Some(norm) = normalize_bearer_secret(&raw)
            {
                init_secrets.push(norm);
            }
        }
        db.register_redaction_secrets(init_secrets);
        let max_concurrent_runs = config.compat.hermes_runs.max_concurrent_runs;
        Ok(Self {
            db,
            config,
            sandbox,
            key_provider,
            root_api_key,
            max_concurrent_runs,
            enroll_locks: Mutex::new(HashMap::new()),
        })
    }

    fn redact_text(&self, text: &str) -> String {
        let db_secrets = self.db.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        redact_sensitive_text_with_secrets(text, &refs)
    }

    fn json_error(&self, status: StatusCode, code: &str, message: &str) -> Response {
        (
            status,
            Json(json!({
                "error": {
                    "code": code,
                    "message": self.redact_text(message),
                }
            })),
        )
            .into_response()
    }

    fn enroll_lock_for_profile(&self, profile: &str) -> Arc<tokio::sync::Mutex<()>> {
        let mut map = self.enroll_locks.lock().unwrap_or_else(|e| e.into_inner());
        map.entry(profile.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }

    fn verify_root_auth(&self, headers: &HeaderMap) -> bool {
        let Some(tok) = extract_bearer_token(headers) else {
            return false;
        };
        verify_constant_time(&self.root_api_key, tok)
    }

    async fn authenticate_profile(
        &self,
        profile: &str,
        headers: &HeaderMap,
    ) -> Result<UserRow, Response> {
        if validate_profile_slug(profile).is_err() {
            return Err(json_error(
                StatusCode::BAD_REQUEST,
                "invalid_profile",
                "profile must match employee-<20hex>",
            ));
        }
        let Some(provided) = extract_bearer_token(headers) else {
            return Err(json_error(
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "missing or malformed bearer token",
            ));
        };
        let user = match self.db.get_user_by_sandbox_profile(profile).await {
            Ok(Some(u)) => u,
            Ok(None) => {
                return Err(json_error(
                    StatusCode::UNAUTHORIZED,
                    "unauthorized",
                    "unknown profile",
                ));
            }
            Err(e) => {
                warn!(error = %self.redact_text(&e.to_string()), "compat profile lookup failed");
                return Err(self.json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "database_unavailable",
                    "profile lookup failed",
                ));
            }
        };

        let expected = match derive_profile_api_key(&self.root_api_key, &user.email) {
            Ok(k) => k,
            Err(_) => {
                return Err(json_error(
                    StatusCode::UNAUTHORIZED,
                    "unauthorized",
                    "invalid profile credential",
                ));
            }
        };
        if !verify_constant_time(&expected, provided) {
            return Err(json_error(
                StatusCode::UNAUTHORIZED,
                "unauthorized",
                "invalid profile bearer token",
            ));
        }
        // Register the verified derived profile bearer key on `db` immediately so no caller
        // echoing their own bare profile credential in `input`, errors, or session messages can
        // ever persist or return it unredacted (`SPEC.md` §10.3)!
        self.db.register_redaction_secrets([expected]);
        if user.status != UserStatus::Active {
            return Err(json_error(
                StatusCode::FORBIDDEN,
                "user_disabled",
                "profile user is disabled",
            ));
        }
        Ok(user)
    }

    fn model_spec_for_authority(&self, authority: Authority) -> &ModelSpec {
        match authority {
            Authority::Executive | Authority::Admin => &self.config.roles.executive,
            Authority::Employee => &self.config.roles.employee,
        }
    }

    fn default_model_for_authority(&self, authority: Authority) -> &str {
        &self.model_spec_for_authority(authority).model
    }
}

struct ParsedCompatInput {
    text: String,
    blocks: Option<petunia_types::ValidatedUserBlocks>,
}

/// Parses `input` on `POST /p/<profile>/v1/runs`:
/// - Plain non-empty string -> `(text, None)` (exact legacy Hermes contract).
/// - Non-empty JSON array of multimodal content blocks (`input_text`/`text`,
///   `input_image`/`image_url`/`image` with inline base64 or `data:` URI) -> `(plain_summary, Some(blocks))`,
///   bounded by provider-specific formats, per-image size, and request-byte budgets.
fn parse_compat_run_input(
    val: &Value,
    target_model: &ModelSpec,
    max_image_bytes: usize,
    max_request_bytes: usize,
) -> Result<ParsedCompatInput, (&'static str, String)> {
    match val {
        Value::String(s) => {
            if s.trim().is_empty() {
                Err(("empty_input", "input must be a non-empty string".to_string()))
            } else {
                Ok(ParsedCompatInput {
                    text: s.clone(),
                    blocks: None,
                })
            }
        }
        Value::Array(items) => {
            if items.is_empty() {
                return Err((
                    "empty_input",
                    "input array must contain at least one text or image block".to_string(),
                ));
            }
            let mut builder = petunia_types::ValidatedUserBlocksBuilder::with_capacity(items.len());
            let mut text_parts: Vec<String> = Vec::new();
            let mut image_count: usize = 0;
            let mut total_payload_bytes: usize = 0;

            for item in items {
                let Some(obj) = item.as_object() else {
                    return Err((
                        "invalid_input_block",
                        "each input array element must be a JSON object".to_string(),
                    ));
                };
                let block_type = obj
                    .get("type")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("");
                match block_type {
                    "text" | "input_text" => {
                        let Some(text) = obj.get("text").and_then(Value::as_str) else {
                            return Err((
                                "invalid_input_block",
                                "text block requires string 'text' field".to_string(),
                            ));
                        };
                        if !text.trim().is_empty() {
                            total_payload_bytes = total_payload_bytes.saturating_add(text.len());
                            text_parts.push(text.to_string());
                            builder.push_text(text);
                        }
                    }
                    "input_image" | "image_url" | "image" => {
                        image_count += 1;
                        let (raw_payload, declared_mime, detail_opt) = match block_type {
                            "input_image" | "image_url" => {
                                let top_detail = obj
                                    .get("detail")
                                    .and_then(Value::as_str)
                                    .map(ToString::to_string);
                                match obj.get("image_url") {
                                    Some(Value::String(u)) => (u.as_str(), None, top_detail),
                                    Some(Value::Object(iu)) => {
                                        let Some(u) = iu.get("url").and_then(Value::as_str) else {
                                            return Err((
                                                "invalid_image",
                                                "image_url object requires string 'url'".to_string(),
                                            ));
                                        };
                                        let d = iu
                                            .get("detail")
                                            .and_then(Value::as_str)
                                            .map(ToString::to_string)
                                            .or(top_detail);
                                        (u, None, d)
                                    }
                                    _ => {
                                        return Err((
                                            "invalid_image",
                                            "image block requires 'image_url' data URI".to_string(),
                                        ));
                                    }
                                }
                            }
                            _ => {
                                // Supports both Anthropic `{"type":"image","source":{"type":"base64","media_type":...,"data":...}}`
                                // and canonical `{"type":"image","media_type":...,"data_base64":...}`.
                                let detail = obj
                                    .get("detail")
                                    .and_then(Value::as_str)
                                    .map(ToString::to_string);
                                if let Some(src) = obj.get("source").and_then(Value::as_object) {
                                    let src_type = src
                                        .get("type")
                                        .and_then(Value::as_str)
                                        .unwrap_or("");
                                    if src_type != "base64" {
                                        return Err((
                                            "invalid_image",
                                            "image source.type must be 'base64'".to_string(),
                                        ));
                                    }
                                    let Some(data) = src.get("data").and_then(Value::as_str) else {
                                        return Err((
                                            "invalid_image",
                                            "image source requires string 'data'".to_string(),
                                        ));
                                    };
                                    let mime = src.get("media_type").and_then(Value::as_str);
                                    (data, mime, detail)
                                } else if let Some(data) =
                                    obj.get("data_base64").and_then(Value::as_str)
                                {
                                    let mime = obj.get("media_type").and_then(Value::as_str);
                                    (data, mime, detail)
                                } else {
                                    return Err((
                                        "invalid_image",
                                        "image block requires base64 'source' or 'data_base64'"
                                            .to_string(),
                                    ));
                                }
                            }
                        };
                        let source_path = obj
                            .get("source_path")
                            .or_else(|| obj.get("name"))
                            .and_then(Value::as_str)
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                        let img = builder
                            .push_image_from_base64_or_data_uri(
                                raw_payload,
                                declared_mime,
                                max_image_bytes,
                                detail_opt,
                                source_path,
                            )
                            .map_err(|msg| ("invalid_image", msg))?;
                        let is_anim = img.is_animated.unwrap_or_else(|| {
                            petunia_types::is_animated_gif_base64(
                                &img.media_type,
                                &img.data_base64,
                            )
                        });
                        target_model
                            .validate_image_support(&img.media_type, is_anim, false)
                            .map_err(|msg| ("unsupported_image_format", msg))?;
                        total_payload_bytes =
                            total_payload_bytes.saturating_add(img.data_base64.len() + 128);
                        if total_payload_bytes > max_request_bytes {
                            return Err((
                                "payload_too_large",
                                format!(
                                    "inline multimodal payload ({total_payload_bytes} bytes) exceeds the configured provider request limit ({max_request_bytes} bytes)"
                                ),
                            ));
                        }
                    }
                    other => {
                        return Err((
                            "invalid_input_block",
                            format!("unsupported input block type '{other}'"),
                        ));
                    }
                }
            }

            if builder.is_empty() {
                return Err((
                    "empty_input",
                    "input must contain at least one non-empty text or image block".to_string(),
                ));
            }
            // B4 + D7: Enforce provider pixel-dimension, patch, and detail rules against the
            // actual total uploaded image count.
            for blk in builder.blocks() {
                if let ContentBlock::Image {
                    detail,
                    width: Some(w),
                    height: Some(h),
                    ..
                } = blk
                {
                    target_model
                        .validate_image_dimensions_with_detail(
                            *w,
                            *h,
                            detail.as_deref(),
                            image_count,
                        )
                        .map_err(|msg| ("image_dimensions_exceeded", msg))?;
                }
            }
            let validated_blocks = builder
                .finish()
                .map_err(|msg| ("empty_input", msg))?;
            let summary = if text_parts.is_empty() {
                format!("[{image_count} inline image(s)]")
            } else {
                text_parts.join("\n")
            };
            Ok(ParsedCompatInput {
                text: summary,
                blocks: Some(validated_blocks),
            })
        }
        _ => Err((
            "empty_input",
            "input must be a non-empty string or multimodal content array".to_string(),
        )),
    }
}

/// Builds the complete `--compat-hermes` HTTP router (`SPEC.md` §9).
/// Mounted ONLY when `--compat-hermes` / `compat.hermes_runs.enabled = true`.
pub fn compat_router(state: Arc<CompatHermesState>) -> Router {
    Router::new()
        .route("/health", get(health_liveness))
        .route("/health/detailed", get(health_detailed))
        .route("/v1/capabilities", get(root_capabilities))
        .route(
            "/plugins/petunia-profiles/ensure-profile",
            get(ensure_profile_probe).post(ensure_profile_enroll),
        )
        .route("/p/{profile}/v1/capabilities", get(profile_capabilities))
        .route(
            "/p/{profile}/v1/runs",
            // Disable Axum's pre-handler body buffering cap; `submit_profile_run` authenticates
            // strictly from headers first, then stream-reads bounded to the profile's model budget.
            post(submit_profile_run).layer(DefaultBodyLimit::disable()),
        )
        .route("/p/{profile}/v1/runs/{run_id}", get(get_profile_run))
        .route("/p/{profile}/v1/runs/{run_id}/stop", post(stop_profile_run))
        .route(
            "/p/{profile}/v1/runs/{run_id}/resolve-unknown",
            post(resolve_profile_unknown),
        )
        .route(
            "/p/{profile}/api/sessions/{session_id}/messages",
            get(get_profile_session_messages),
        )
        .route(
            "/p/{profile}/api/sessions/{session_id}",
            get(get_profile_session_usage),
        )
        .with_state(state)
}

fn json_error(status: StatusCode, code: &str, message: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "code": code,
                "message": redact_sensitive_text(message),
            }
        })),
    )
        .into_response()
}

fn format_run_view_json(
    view: &CompatRunView,
    fallback_model: &str,
    secret_refs: &[&str],
) -> Value {
    let model = view
        .served_model
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(fallback_model);

    let safe_err = view
        .safe_error
        .as_ref()
        .map(|e| sanitize_safe_output_with_secrets(e, secret_refs));
    let safe_out = view
        .output
        .as_deref()
        .map(|o| redact_sensitive_text_with_secrets(o, secret_refs));

    let mut obj = Map::new();
    obj.insert("run_id".into(), json!(view.compat_run_id));
    obj.insert("status".into(), json!(view.status));
    obj.insert("session_id".into(), json!(view.session_id));
    obj.insert("admission_id".into(), json!(view.admission_id));
    obj.insert(
        "execution_generation".into(),
        json!(view.execution_generation),
    );
    if let Some(out) = safe_out {
        obj.insert("output".into(), json!(out));
    }
    if let Some(err) = safe_err {
        obj.insert("error".into(), err);
    }
    if let Some(ref u) = view.usage {
        obj.insert("usage".into(), json!(u));
    }
    obj.insert("runtime".into(), json!({"model": model}));
    Value::Object(obj)
}

async fn health_liveness() -> impl IntoResponse {
    (StatusCode::OK, Json(json!({"status": "ok"})))
}

async fn health_detailed(
    State(state): State<Arc<CompatHermesState>>,
    headers: HeaderMap,
) -> Response {
    if !state.verify_root_auth(&headers) {
        return json_error(StatusCode::UNAUTHORIZED, "unauthorized", "invalid root bearer token");
    }
    if let Err(e) = state.db.health_check().await {
        warn!(error = %state.redact_text(&e.to_string()), "compat /health/detailed DB check failed");
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "unhealthy", "database": "error"})),
        )
            .into_response();
    }
    let sandbox_status = if let Some(ref sb) = state.sandbox {
        match sb.health().await {
            Ok(_) => "ok",
            Err(e) => {
                warn!(error = %state.redact_text(&e.to_string()), "compat /health/detailed sandbox check failed");
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({"status": "unhealthy", "database": "ok", "sandbox": "error"})),
                )
                    .into_response();
            }
        }
    } else {
        "disabled"
    };
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "database": "ok",
            "sandbox": sandbox_status,
        })),
    )
        .into_response()
}

async fn root_capabilities(
    State(state): State<Arc<CompatHermesState>>,
    headers: HeaderMap,
) -> Response {
    if !state.verify_root_auth(&headers) {
        return json_error(StatusCode::UNAUTHORIZED, "unauthorized", "invalid root bearer token");
    }
    (
        StatusCode::OK,
        Json(json!({
            "features": {
                "run_submission": true,
            }
        })),
    )
        .into_response()
}

async fn profile_capabilities(
    State(state): State<Arc<CompatHermesState>>,
    Path(profile): Path<String>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = state.authenticate_profile(&profile, &headers).await {
        return resp;
    }
    (
        StatusCode::OK,
        Json(json!({
            "features": {
                "run_submission": true,
            }
        })),
    )
        .into_response()
}

async fn ensure_profile_probe(
    State(state): State<Arc<CompatHermesState>>,
    headers: HeaderMap,
) -> Response {
    if !state.verify_root_auth(&headers) {
        return json_error(StatusCode::UNAUTHORIZED, "unauthorized", "invalid root bearer token");
    }
    if state.db.health_check().await.is_err() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"ready": false})),
        )
            .into_response();
    }
    if let Some(ref sb) = state.sandbox
        && sb.health().await.is_err()
    {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"ready": false})),
        )
            .into_response();
    }
    (StatusCode::OK, Json(json!({"ready": true}))).into_response()
}

#[derive(Debug, Deserialize)]
struct EnsureProfileBody {
    email: String,
    authority: String,
}

async fn ensure_profile_enroll(
    State(state): State<Arc<CompatHermesState>>,
    headers: HeaderMap,
    Json(body): Json<EnsureProfileBody>,
) -> Response {
    if !state.verify_root_auth(&headers) {
        return json_error(StatusCode::UNAUTHORIZED, "unauthorized", "invalid root bearer token");
    }
    let email = match validate_requester_email(&body.email) {
        Ok(e) => e,
        Err(_) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_email",
                "a valid requester email is required",
            );
        }
    };
    let authority = match Authority::parse(&body.authority) {
        Ok(a) => a,
        Err(_) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_authority",
                "authority must be employee, executive, or admin",
            );
        }
    };

    let profile = sandbox_profile_for_email(&email);
    let profile_lock = state.enroll_lock_for_profile(&profile);
    let _enroll_guard = profile_lock.lock().await;

    // 1. Pre-check disabled status read-only so disabled accounts fail immediately without
    // touching the sandbox!
    match state.db.get_user(&email).await {
        Ok(Some(existing)) if existing.status == UserStatus::Disabled => {
            return json_error(
                StatusCode::CONFLICT,
                "user_disabled",
                "user is disabled and cannot be enrolled",
            );
        }
        Ok(_) => {}
        Err(e) => {
            warn!(error = %state.redact_text(&e.to_string()), "compat pre-enroll user lookup failed");
            return state.json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "enrollment_failed",
                "failed to verify user enrollment state",
            );
        }
    }

    // 2. Provision the deterministic isolated chroot profile on the SSH sandbox STRICTLY BEFORE
    // committing user creation or authority mutations in Postgres! If provisioning fails (503),
    // zero rows are inserted or modified in `users`.
    let mut pending_ssh_key: Option<(Vec<u8>, String)> = None;
    if let Some(ref sandbox) = state.sandbox {
        let Some(ref kp) = state.key_provider else {
            return json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "sandbox_key_provider_missing",
                "sandbox enabled without profile key provider",
            );
        };
        let prepared = match kp.prepare_enrollment_key(&profile).await {
            Ok(p) => p,
            Err(petunia_sandbox::SandboxError::AuthFailed(msg)) if msg == "user_disabled" => {
                return json_error(
                    StatusCode::CONFLICT,
                    "user_disabled",
                    "user is disabled and cannot be enrolled",
                );
            }
            Err(e) => {
                warn!(
                    profile = %profile,
                    error = %state.redact_text(&e.to_string()),
                    "failed to prepare profile SSH key during compat enrollment"
                );
                return state.json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "sandbox_key_error",
                    "failed to prepare profile SSH identity",
                );
            }
        };
        if let Err(e) = sandbox
            .provision(&profile, &prepared.public_key_openssh)
            .await
        {
            warn!(
                profile = %profile,
                error = %state.redact_text(&e.to_string()),
                "sandbox provision failed during compat enrollment; zero DB changes committed"
            );
            return state.json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "sandbox_provision_failed",
                "sandbox profile provisioning failed",
            );
        }
        pending_ssh_key = prepared.pending_encrypted_key;
    }

    // 3. Commit enrollment (new user OR authority change + prefix invalidation + SSH keypair)
    // atomically under `FOR UPDATE` ONLY AFTER sandbox provisioning succeeded!
    let user = match state
        .db
        .enroll_compat_user_with_ssh_key(&email, authority, pending_ssh_key.as_ref())
        .await
    {
        Ok(u) => u,
        Err(DbError::Conflict(code)) if code == "user_disabled" => {
            return state.json_error(
                StatusCode::CONFLICT,
                "user_disabled",
                "user is disabled and cannot be enrolled",
            );
        }
        Err(DbError::Conflict(code)) if code == "sandbox_ssh_key_mismatch" => {
            warn!(profile = %profile, "compat enrollment detected conflicting sandbox SSH key; failing closed");
            return state.json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "sandbox_ssh_key_mismatch",
                "sandbox SSH identity mismatch; retry enrollment",
            );
        }
        Err(e) => {
            warn!(error = %state.redact_text(&e.to_string()), "compat enroll_compat_user failed");
            return state.json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "enrollment_failed",
                "failed to persist user enrollment",
            );
        }
    };

    if let Ok(derived) = derive_profile_api_key(&state.root_api_key, &user.email) {
        state.db.register_redaction_secrets([derived]);
    }
    info!(
        profile = %user.sandbox_profile,
        authority = %user.authority.as_str(),
        "compat profile enrolled and ready"
    );
    (
        StatusCode::OK,
        Json(json!({
            "profile": user.sandbox_profile,
            "workspace": format!("/workspaces/{}", user.sandbox_profile),
            "authority": user.authority.as_str(),
            "ready": true,
        })),
    )
        .into_response()
}

async fn submit_profile_run(
    State(state): State<Arc<CompatHermesState>>,
    Path(profile): Path<String>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    // Authenticate strictly from request headers BEFORE reading any body bytes so unauthenticated
    // callers can never force the server to buffer large multimodal payloads.
    let user = match state.authenticate_profile(&profile, &headers).await {
        Ok(u) => u,
        Err(resp) => return resp,
    };

    let active_model = state.model_spec_for_authority(user.authority);
    let max_req_bytes = active_model
        .effective_max_request_body_bytes(state.config.compaction.max_request_body_bytes);
    let max_img_bytes = active_model.effective_max_inline_image_bytes(
        state.config.compaction.max_inline_image_bytes,
        state.config.compaction.max_request_body_bytes,
    );

    // Validate Idempotency-Key from headers BEFORE reading body bytes so we can detect an
    // existing admission (C2) and replay it cleanly even if the profile switched to a provider
    // with stricter image format or request-byte limits since the original admission.
    let idem_raw = match headers.get("Idempotency-Key") {
        Some(v) => match v.to_str() {
            Ok(s) => s,
            Err(_) => {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_idempotency_key",
                    "Idempotency-Key header must be valid ASCII",
                );
            }
        },
        None => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "missing_idempotency_key",
                "Idempotency-Key header is required",
            );
        }
    };
    let idempotency_key = match validate_idempotency_key(idem_raw) {
        Ok(k) => k,
        Err(msg) => return json_error(StatusCode::BAD_REQUEST, "invalid_idempotency_key", msg),
    };

    // D5: Propagate transient DB errors as retryable 503 Service Unavailable (never swallow as
    // `false`, which would turn an identical retry after a provider switch into a misleading 413!).
    let has_existing_idem = match state
        .db
        .has_compat_hermes_idempotency_key(&profile, idempotency_key)
        .await
    {
        Ok(exists) => exists,
        Err(e) => {
            warn!(error = %state.redact_text(&e.to_string()), "compat_hermes idempotency pre-check failed");
            return state.json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "database_unavailable",
                "failed to verify idempotency key; retry shortly",
            );
        }
    };
    // For brand-new admissions enforce the active profile's cap immediately; for an existing
    // idempotency key allow up to the highest supported provider budget (120 MiB) so an identical
    // retry after switching to a smaller-budget provider (e.g. OpenAI -> Gemini) still hashes and
    // replays the existing run instead of falsely returning 413/400.
    let body_read_cap = if has_existing_idem {
        max_req_bytes.max(120 * 1024 * 1024)
    } else {
        max_req_bytes
    };

    if let Some(cl_val) = headers.get(CONTENT_LENGTH)
        && let Ok(cl_str) = cl_val.to_str()
        && let Ok(cl) = cl_str.trim().parse::<usize>()
        && cl > body_read_cap
    {
        return state.json_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            &format!(
                "request body ({cl} bytes) exceeds the configured provider request limit ({max_req_bytes} bytes)"
            ),
        );
    }

    let raw_bytes = match to_bytes(body, body_read_cap).await {
        Ok(b) => b,
        Err(_) => {
            return state.json_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "payload_too_large",
                &format!(
                    "request body exceeds the configured provider request limit ({max_req_bytes} bytes)"
                ),
            );
        }
    };
    let raw_body: Value = match serde_json::from_slice(&raw_bytes) {
        Ok(v) => v,
        Err(e) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_json",
                &format!("request body must be valid JSON: {e}"),
            );
        }
    };

    let Some(body_obj) = raw_body.as_object() else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_body",
            "request body must be a JSON object",
        );
    };
    for key in body_obj.keys() {
        if !ALLOWED_SUBMIT_FIELDS.contains(&key.as_str()) {
            return state.json_error(
                StatusCode::BAD_REQUEST,
                "unsupported_field",
                &format!("field '{key}' is not permitted on compat run submission"),
            );
        }
    }

    let Some(input_val) = body_obj.get("input") else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "empty_input",
            "input must be a non-empty string or multimodal content array",
        );
    };

    let session_id = match body_obj.get("session_id") {
        Some(Value::Null) | None => {
            let digest = sha256_hex(format!("{profile}\n{idempotency_key}").as_bytes());
            format!("petunia-{}", &digest[..40])
        }
        Some(Value::String(s)) => match validate_session_id(s) {
            Ok(valid) => valid.to_string(),
            Err(msg) => return json_error(StatusCode::BAD_REQUEST, "invalid_session_id", msg),
        },
        Some(_) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_session_id",
                "session_id must be a string",
            );
        }
    };

    let session_key = match headers.get("X-Hermes-Session-Key") {
        Some(hv) => match hv.to_str() {
            Ok(raw) => {
                let trimmed = raw.trim();
                let expected_prefix = format!("agent:{profile}:");
                if !trimmed.starts_with(&expected_prefix)
                    || trimmed.len() > 255
                    || trimmed.bytes().any(|b| b <= 0x20 || b >= 0x7f)
                {
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_session_key",
                        "X-Hermes-Session-Key must match agent:<profile>:<scope>",
                    );
                }
                trimmed.to_string()
            }
            Err(_) => {
                return json_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_session_key",
                    "X-Hermes-Session-Key must be valid ASCII",
                );
            }
        },
        None => format!("agent:{profile}:petunia:employee"),
    };

    let payload_sha256 = canonical_json_sha256(&json!({
        "profile": profile,
        "input": input_val,
        "session_id": session_id,
        "session_key": session_key,
    }));

    // C2 + D5: Compare existing admission fingerprint BEFORE applying new-run provider
    // restrictions so identical retries replay cleanly after a provider switch; propagate transient
    // DB errors as retryable 503 and share outcome-to-HTTP response mapping.
    match state
        .db
        .lookup_compat_hermes_idempotency(&profile, &user.email, idempotency_key, &payload_sha256)
        .await
    {
        Ok(Some(outcome)) => return compat_submit_outcome_response(outcome),
        Ok(None) => {}
        Err(DbError::Forbidden(msg)) => {
            return json_error(StatusCode::FORBIDDEN, "user_disabled", &msg);
        }
        Err(e) => {
            warn!(error = %state.redact_text(&e.to_string()), "compat_hermes idempotency lookup failed");
            return state.json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "database_unavailable",
                "failed to verify idempotency key; retry shortly",
            );
        }
    }

    if raw_bytes.len() > max_req_bytes {
        return state.json_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            &format!(
                "request body ({} bytes) exceeds the configured provider request limit ({max_req_bytes} bytes)",
                raw_bytes.len()
            ),
        );
    }

    let ParsedCompatInput {
        text: input_text,
        blocks: initial_blocks,
    } = match parse_compat_run_input(input_val, active_model, max_img_bytes, max_req_bytes) {
        Ok(parsed) => parsed,
        Err((code, msg)) => {
            let status = if code == "payload_too_large" {
                StatusCode::PAYLOAD_TOO_LARGE
            } else {
                StatusCode::BAD_REQUEST
            };
            return state.json_error(status, code, &msg);
        }
    };

    match state
        .db
        .submit_compat_hermes_run(SubmitCompatHermesRunInput {
            profile: &profile,
            user_email: &user.email,
            idempotency_key,
            payload_sha256: &payload_sha256,
            input_text: &input_text,
            initial_blocks: None,
            validated_blocks: initial_blocks.as_ref(),
            session_id: &session_id,
            session_key: &session_key,
            max_concurrent_runs: state.max_concurrent_runs,
        })
        .await
    {
        Ok(outcome) => compat_submit_outcome_response(outcome),
        Err(DbError::Forbidden(msg)) => json_error(StatusCode::FORBIDDEN, "user_disabled", &msg),
        Err(e) => {
            warn!(error = %state.redact_text(&e.to_string()), "compat submit_run failed");
            state.json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "submit_failed",
                "failed to submit compat run",
            )
        }
    }
}

fn compat_submit_outcome_response(outcome: CompatSubmitOutcome) -> Response {
    match outcome {
        CompatSubmitOutcome::Started(acc) => {
            let mut resp = (
                StatusCode::ACCEPTED,
                Json(json!({
                    "run_id": acc.compat_run_id,
                    "status": "started",
                    "replayed": false,
                    "session_id": acc.session_id,
                    "admission_id": acc.admission_id,
                    "execution_generation": acc.execution_generation,
                })),
            )
                .into_response();
            resp.headers_mut().insert(
                http::header::HeaderName::from_static("idempotency-replayed"),
                HeaderValue::from_static("false"),
            );
            resp
        }
        CompatSubmitOutcome::Replayed(acc) => {
            let mut resp = (
                StatusCode::ACCEPTED,
                Json(json!({
                    "run_id": acc.compat_run_id,
                    "status": acc.status,
                    "replayed": true,
                    "session_id": acc.session_id,
                    "admission_id": acc.admission_id,
                    "execution_generation": acc.execution_generation,
                })),
            )
                .into_response();
            resp.headers_mut().insert(
                http::header::HeaderName::from_static("idempotency-replayed"),
                HeaderValue::from_static("true"),
            );
            resp
        }
        CompatSubmitOutcome::PayloadConflict => json_error(
            StatusCode::CONFLICT,
            "idempotency_key_conflict",
            "idempotency key was already used with a different request payload",
        ),
        CompatSubmitOutcome::RateLimited => {
            let mut resp = json_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limited",
                "maximum concurrent compat runs reached",
            );
            resp.headers_mut().insert(
                http::header::RETRY_AFTER,
                HeaderValue::from_static("5"),
            );
            resp
        }
    }
}

async fn get_profile_run(
    State(state): State<Arc<CompatHermesState>>,
    Path((profile, run_id)): Path<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let user = match state.authenticate_profile(&profile, &headers).await {
        Ok(u) => u,
        Err(resp) => return resp,
    };
    let run_id = match validate_run_id(&run_id) {
        Ok(r) => r,
        Err(msg) => return json_error(StatusCode::BAD_REQUEST, "invalid_run_id", msg),
    };
    match state.db.get_compat_hermes_run(&profile, run_id).await {
        Ok(Some(view)) => {
            let fallback_model = state.default_model_for_authority(user.authority);
            let db_secrets = state.db.redaction_secrets();
            let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
            (
                StatusCode::OK,
                Json(format_run_view_json(&view, fallback_model, &secret_refs)),
            )
                .into_response()
        }
        Ok(None) => json_error(StatusCode::NOT_FOUND, "run_not_found", "run not found"),
        Err(e) => {
            warn!(error = %state.redact_text(&e.to_string()), "compat get_run failed");
            state.json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "run_lookup_failed",
                "failed to fetch run status",
            )
        }
    }
}

async fn stop_profile_run(
    State(state): State<Arc<CompatHermesState>>,
    Path((profile, run_id)): Path<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let user = match state.authenticate_profile(&profile, &headers).await {
        Ok(u) => u,
        Err(resp) => return resp,
    };
    let run_id = match validate_run_id(&run_id) {
        Ok(r) => r,
        Err(msg) => return json_error(StatusCode::BAD_REQUEST, "invalid_run_id", msg),
    };
    match state.db.stop_compat_hermes_run(&profile, run_id).await {
        Ok(Some(view)) => {
            let fallback_model = state.default_model_for_authority(user.authority);
            let db_secrets = state.db.redaction_secrets();
            let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
            (
                StatusCode::OK,
                Json(format_run_view_json(&view, fallback_model, &secret_refs)),
            )
                .into_response()
        }
        Ok(None) => json_error(StatusCode::NOT_FOUND, "run_not_found", "run not found"),
        Err(e) => {
            warn!(error = %state.redact_text(&e.to_string()), "compat stop_run failed");
            state.json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "stop_failed",
                "failed to stop run",
            )
        }
    }
}

#[derive(Debug, Deserialize)]
struct ResolveUnknownBody {
    admission_id: String,
    execution_generation: i32,
}

async fn resolve_profile_unknown(
    State(state): State<Arc<CompatHermesState>>,
    Path((profile, run_id)): Path<(String, String)>,
    headers: HeaderMap,
    Json(body): Json<ResolveUnknownBody>,
) -> Response {
    if let Err(resp) = state.authenticate_profile(&profile, &headers).await {
        return resp;
    }
    let run_id = match validate_run_id(&run_id) {
        Ok(r) => r,
        Err(msg) => return json_error(StatusCode::BAD_REQUEST, "invalid_run_id", msg),
    };
    let adm = body.admission_id.trim();
    if adm.is_empty() || body.execution_generation < 1 {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_admission",
            "admission_id must be non-empty and execution_generation must be >= 1",
        );
    }

    match state
        .db
        .resolve_compat_hermes_unknown(&profile, run_id, adm, body.execution_generation)
        .await
    {
        Ok(receipt) => (
            StatusCode::OK,
            Json(json!({
                "run_id": receipt.compat_run_id,
                "admission_id": receipt.admission_id,
                "execution_generation": receipt.execution_generation,
                "status": "terminal",
                "outcome": receipt.outcome,
            })),
        )
            .into_response(),
        Err(DbError::NotFound(_)) => {
            json_error(StatusCode::NOT_FOUND, "run_not_found", "run not found")
        }
        Err(DbError::Conflict(code)) => {
            let msg = if code == "unknown_execution" {
                "execution lease is still active; wait before resolving unknown execution"
            } else {
                "admission_id or execution_generation does not match this run"
            };
            json_error(StatusCode::CONFLICT, &code, msg)
        }
        Err(e) => {
            warn!(error = %state.redact_text(&e.to_string()), "compat resolve-unknown failed");
            state.json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "resolve_failed",
                "failed to resolve unknown execution",
            )
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct SessionMessagesQuery {
    limit: Option<i64>,
}

async fn get_profile_session_messages(
    State(state): State<Arc<CompatHermesState>>,
    Path((profile, session_id)): Path<(String, String)>,
    Query(query): Query<SessionMessagesQuery>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = state.authenticate_profile(&profile, &headers).await {
        return resp;
    }
    let session_id = match validate_session_id(&session_id) {
        Ok(s) => s,
        Err(msg) => return json_error(StatusCode::BAD_REQUEST, "invalid_session_id", msg),
    };
    let limit = query.limit.unwrap_or(50).clamp(1, 200);
    match state
        .db
        .get_compat_session_messages(&profile, session_id, limit)
        .await
    {
        Ok(Some(messages)) => (
            StatusCode::OK,
            Json(json!({
                "session_id": session_id,
                "messages": messages,
            })),
        )
            .into_response(),
        Ok(None) => json_error(StatusCode::NOT_FOUND, "session_not_found", "session not found"),
        Err(e) => {
            warn!(error = %state.redact_text(&e.to_string()), "compat session lookup failed");
            state.json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "session_lookup_failed",
                "failed to fetch session",
            )
        }
    }
}

async fn get_profile_session_usage(
    State(state): State<Arc<CompatHermesState>>,
    Path((profile, session_id)): Path<(String, String)>,
    headers: HeaderMap,
) -> Response {
    let user = match state.authenticate_profile(&profile, &headers).await {
        Ok(u) => u,
        Err(resp) => return resp,
    };
    let session_id = match validate_session_id(&session_id) {
        Ok(s) => s,
        Err(msg) => return json_error(StatusCode::BAD_REQUEST, "invalid_session_id", msg),
    };
    match state.db.get_compat_session_counters(&profile, session_id).await {
        Ok(Some(c)) => {
            let model = if c.model.trim().is_empty() {
                state.default_model_for_authority(user.authority)
            } else {
                c.model.as_str()
            };
            (
                StatusCode::OK,
                Json(json!({
                    "session": {
                        "session_id": c.session_id,
                        "input_tokens": c.input_tokens,
                        "cache_read_tokens": c.cache_read_tokens,
                        "cache_write_tokens": c.cache_write_tokens,
                        "output_tokens": c.output_tokens,
                        "model": model,
                        "parent_session_id": Value::Null,
                    }
                })),
            )
                .into_response()
        }
        Ok(None) => json_error(StatusCode::NOT_FOUND, "session_not_found", "session not found"),
        Err(e) => {
            warn!(error = %state.redact_text(&e.to_string()), "compat session usage failed");
            state.json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "session_lookup_failed",
                "failed to fetch session usage",
            )
        }
    }
}
