// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::jwt::{constant_time_eq_str, extract_bearer};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use petunia_db::{DbError, EnqueueRequestInput, PetuniaDb};
use petunia_types::{
    normalize_email, redact_sensitive_text_with_secrets, Authority, HttpIntakeConfig,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::Arc;
use tracing::warn;
use uuid::Uuid;

pub const MIN_INTAKE_TOKEN_LEN: usize = 24;

#[derive(Clone)]
pub struct HttpIntakeState {
    pub db: PetuniaDb,
    bearer_token: String,
    allowed_user_emails: HashSet<String>,
    allow_admin_impersonation: bool,
}

impl HttpIntakeState {
    pub fn new(db: PetuniaDb, bearer_token: String) -> Result<Self, String> {
        Self::from_config(db, bearer_token, &HttpIntakeConfig::default())
    }

    pub fn from_config(
        db: PetuniaDb,
        bearer_token: String,
        cfg: &HttpIntakeConfig,
    ) -> Result<Self, String> {
        let trimmed = bearer_token.trim().to_string();
        if trimmed.len() < MIN_INTAKE_TOKEN_LEN {
            return Err(format!(
                "HTTP intake bearer token must be at least {MIN_INTAKE_TOKEN_LEN} characters"
            ));
        }
        db.register_redaction_secrets([trimmed.clone()]);
        let allowed_user_emails: HashSet<String> = cfg
            .allowed_user_emails
            .iter()
            .map(|e| normalize_email(e))
            .filter(|e| !e.is_empty())
            .collect();
        Ok(Self {
            db,
            bearer_token: trimmed,
            allowed_user_emails,
            allow_admin_impersonation: cfg.allow_admin_impersonation,
        })
    }
}

#[derive(Debug, Deserialize)]
struct IntakeRequestBody {
    user_email: String,
    source_message_id: String,
    #[serde(default)]
    conversation_key: Option<String>,
    #[serde(default)]
    channel: Option<String>,
    #[serde(default)]
    subject: Option<String>,
    message: String,
    #[serde(default)]
    ingested_untrusted_external: bool,
    #[serde(default)]
    priority: i32,
    #[serde(default)]
    metadata: Option<Value>,
}

/// Mounts authenticated generic HTTP request intake (`POST /v1/requests`, `SPEC.md` §8.1).
pub fn http_intake_router(state: Arc<HttpIntakeState>) -> Router {
    Router::new()
        .route("/v1/requests", post(handle_post_request))
        .with_state(state)
}

async fn handle_post_request(
    State(state): State<Arc<HttpIntakeState>>,
    headers: HeaderMap,
    Json(body): Json<IntakeRequestBody>,
) -> Response {
    let Some(provided) = extract_bearer(&headers) else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"code": "unauthorized", "message": "missing bearer token"}})),
        )
            .into_response();
    };
    if !constant_time_eq_str(&state.bearer_token, provided) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"error": {"code": "unauthorized", "message": "invalid bearer token"}})),
        )
            .into_response();
    }

    let email = normalize_email(&body.user_email);
    if !email.contains('@') || email.len() > 254 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"code": "invalid_email", "message": "valid user_email required"}})),
        )
            .into_response();
    }
    if !state.allowed_user_emails.is_empty() && !state.allowed_user_emails.contains(&email) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"error": {"code": "user_not_allowlisted", "message": "intake token is not permitted to submit for this user"}})),
        )
            .into_response();
    }
    if !state.allow_admin_impersonation {
        match state.db.get_user(&email).await {
            Ok(Some(u)) if u.authority == Authority::Admin => {
                return (
                    StatusCode::FORBIDDEN,
                    Json(json!({"error": {"code": "admin_impersonation_forbidden", "message": "shared HTTP intake token cannot submit as an admin user"}})),
                )
                    .into_response();
            }
            Ok(_) => {}
            Err(_) => {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({"error": {"code": "db_unavailable", "message": "failed to verify target user"}})),
                )
                    .into_response();
            }
        }
    }
    let src_id = body.source_message_id.trim();
    if src_id.is_empty() || src_id.len() > 255 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"code": "invalid_source_message_id", "message": "source_message_id is required"}})),
        )
            .into_response();
    }
    if body.message.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"code": "empty_message", "message": "message must be non-empty"}})),
        )
            .into_response();
    }

    let channel = body
        .channel
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("http")
        .to_string();
    let conv_key = body
        .conversation_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(src_id)
        .to_string();
    let request_id = format!("req_http_{}", Uuid::now_v7().simple());
    let source_capture = json!({
        "transport": "http_intake",
        "channel": channel,
        "source_message_id": src_id,
        "conversation_key": conv_key,
        "user_email": email,
        "subject": body.subject,
        "ingested_untrusted_external": body.ingested_untrusted_external,
        "metadata": body.metadata.unwrap_or_else(|| json!({})),
    });

    match state
        .db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id,
            channel,
            source_message_id: src_id.to_string(),
            external_conversation_key: conv_key,
            user_email: email,
            subject: body.subject,
            source_capture,
            initial_user_message: body.message,
            ingested_untrusted_external: body.ingested_untrusted_external,
            priority: body.priority,
        })
        .await
    {
        Ok(res) => (
            StatusCode::ACCEPTED,
            Json(json!({
                "request_id": res.request_id,
                "run_id": res.run_id,
                "conversation_id": res.conversation_id,
                "deduplicated": res.deduplicated,
                "status": "queued",
            })),
        )
            .into_response(),
        Err(DbError::Forbidden(msg)) => {
            let db_secrets = state.db.redaction_secrets();
            let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
            (
                StatusCode::FORBIDDEN,
                Json(json!({
                    "error": {
                        "code": "forbidden",
                        "message": redact_sensitive_text_with_secrets(&msg, &refs),
                    }
                })),
            )
                .into_response()
        }
        Err(e) => {
            let db_secrets = state.db.redaction_secrets();
            let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
            warn!(error = %redact_sensitive_text_with_secrets(&e.to_string(), &refs), "http intake enqueue failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error": {"code": "enqueue_failed", "message": "failed to enqueue request"}})),
            )
                .into_response()
        }
    }
}
