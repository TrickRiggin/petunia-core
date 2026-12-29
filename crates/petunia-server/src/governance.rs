// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::admin_auth::{admin_err, AdminAuth};
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use petunia_db::{DbError, PetuniaDb, ReconciliationAction};
use petunia_types::{Authority, SignalType, UserStatus};
use rust_embed::RustEmbed;
use serde::Deserialize;
use serde_json::json;
use std::sync::Arc;
use uuid::Uuid;

#[derive(RustEmbed)]
#[folder = "../../ui/dist"]
struct GovernanceUiAssets;

#[derive(Clone)]
pub struct GovernanceState {
    pub db: PetuniaDb,
    pub auth: AdminAuth,
    pub embedded_ui_enabled: bool,
}

/// Mounts the Governance JSON REST API (`/v1/admin/*`, fail-closed admin auth) AND the
/// embedded Preact SPA (`/admin` & `/admin/*`, `SPEC.md` §8.2).
pub fn governance_api_and_ui_router(state: Arc<GovernanceState>) -> Router {
    let mut router = Router::new()
        .route("/v1/admin/needs-attention", get(get_needs_attention))
        .route("/v1/admin/runs", get(list_runs))
        .route("/v1/admin/runs/{run_id}", get(get_run_detail))
        .route("/v1/admin/runs/{run_id}/steer", post(steer_run))
        .route("/v1/admin/runs/{run_id}/cancel", post(cancel_run))
        .route("/v1/admin/requests/{request_id}", get(get_request_detail))
        .route("/v1/admin/reconciliation", get(get_needs_attention))
        .route(
            "/v1/admin/reconciliation/{claim_id}/resolve",
            post(resolve_reconciliation_claim),
        )
        .route(
            "/v1/admin/outbox/{outbox_id}/resolve",
            post(resolve_outbox_item),
        )
        .route("/v1/admin/guards/{guard_key}/clear", post(clear_lane_guard))
        .route("/v1/admin/usage", get(get_usage_analytics))
        .route("/v1/admin/skills", get(list_skills))
        .route(
            "/v1/admin/skills/proposals/{proposal_id}/approve",
            post(approve_skill_proposal),
        )
        .route(
            "/v1/admin/skills/proposals/{proposal_id}/reject",
            post(reject_skill_proposal),
        )
        .route("/v1/admin/users", get(list_users).post(upsert_user))
        .route("/v1/admin/users/{email}/status", post(set_user_status))
        .route(
            "/v1/admin/users/{email}/authority",
            post(set_user_authority),
        );

    if state.embedded_ui_enabled {
        router = router
            .route("/admin", get(serve_ui_index))
            .route("/admin/", get(serve_ui_index))
            .route("/admin/{*path}", get(serve_ui_asset));
    }

    router.with_state(state)
}

async fn get_needs_attention(
    State(state): State<Arc<GovernanceState>>,
    headers: HeaderMap,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    match state.db.get_needs_attention_admin(&admin).await {
        Ok(snap) => (StatusCode::OK, Json(snap)).into_response(),
        Err(_) => admin_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "query_failed",
            "failed to load needs-attention snapshot",
        ),
    }
}

#[derive(Debug, Default, Deserialize)]
struct RunsQuery {
    status: Option<String>,
    limit: Option<i64>,
}

async fn list_runs(
    State(state): State<Arc<GovernanceState>>,
    headers: HeaderMap,
    Query(q): Query<RunsQuery>,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    match state
        .db
        .list_runs_admin(&admin, q.status.as_deref(), q.limit.unwrap_or(50))
        .await
    {
        Ok(runs) => (StatusCode::OK, Json(runs)).into_response(),
        Err(_) => admin_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "query_failed",
            "failed to list runs",
        ),
    }
}

async fn get_run_detail(
    State(state): State<Arc<GovernanceState>>,
    Path(run_id_raw): Path<String>,
    headers: HeaderMap,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    let Ok(run_id) = Uuid::parse_str(run_id_raw.trim()) else {
        return admin_err(StatusCode::BAD_REQUEST, "invalid_run_id", "run_id must be UUID");
    };
    match state.db.get_run_detail_admin(&admin, run_id).await {
        Ok(Some(detail)) => (StatusCode::OK, Json(detail)).into_response(),
        Ok(None) => admin_err(StatusCode::NOT_FOUND, "run_not_found", "run not found"),
        Err(_) => admin_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "query_failed",
            "failed to load run detail",
        ),
    }
}

async fn get_request_detail(
    State(state): State<Arc<GovernanceState>>,
    Path(request_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    match state.db.get_request_detail_admin(&admin, &request_id).await {
        Ok(Some(detail)) => (StatusCode::OK, Json(detail)).into_response(),
        Ok(None) => admin_err(StatusCode::NOT_FOUND, "request_not_found", "request not found"),
        Err(_) => admin_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "query_failed",
            "failed to load request detail",
        ),
    }
}

#[derive(Debug, Deserialize)]
struct SteerBody {
    message: String,
    #[serde(default)]
    idempotency_key: Option<String>,
}

async fn steer_run(
    State(state): State<Arc<GovernanceState>>,
    Path(run_id_raw): Path<String>,
    headers: HeaderMap,
    Json(body): Json<SteerBody>,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    let Ok(run_id) = Uuid::parse_str(run_id_raw.trim()) else {
        return admin_err(StatusCode::BAD_REQUEST, "invalid_run_id", "run_id must be UUID");
    };
    if body.message.trim().is_empty() {
        return admin_err(StatusCode::BAD_REQUEST, "empty_steer", "steer message required");
    }
    match state
        .db
        .enqueue_signal(
            run_id,
            run_id,
            SignalType::Steer,
            admin.email(),
            json!({"message": body.message}),
            body.idempotency_key.as_deref(),
        )
        .await
    {
        Ok(sig_id) => (
            StatusCode::ACCEPTED,
            Json(json!({"signal_id": sig_id, "signal_type": "steer"})),
        )
            .into_response(),
        Err(DbError::Conflict(msg)) => admin_err(StatusCode::CONFLICT, "steer_rejected", &msg),
        Err(DbError::NotFound(_)) => admin_err(StatusCode::NOT_FOUND, "run_not_found", "run not found"),
        Err(DbError::Forbidden(msg)) => admin_err(StatusCode::FORBIDDEN, "forbidden", &msg),
        Err(_) => admin_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "signal_failed",
            "failed to enqueue steer signal",
        ),
    }
}

#[derive(Debug, Default, Deserialize)]
struct CancelBody {
    #[serde(default)]
    idempotency_key: Option<String>,
}

async fn cancel_run(
    State(state): State<Arc<GovernanceState>>,
    Path(run_id_raw): Path<String>,
    headers: HeaderMap,
    Json(body): Json<CancelBody>,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    let Ok(run_id) = Uuid::parse_str(run_id_raw.trim()) else {
        return admin_err(StatusCode::BAD_REQUEST, "invalid_run_id", "run_id must be UUID");
    };
    match state
        .db
        .enqueue_signal(
            run_id,
            run_id,
            SignalType::Cancel,
            admin.email(),
            json!({"source": "governance_admin"}),
            body.idempotency_key.as_deref(),
        )
        .await
    {
        Ok(sig_id) => (
            StatusCode::ACCEPTED,
            Json(json!({"signal_id": sig_id, "signal_type": "cancel"})),
        )
            .into_response(),
        Err(DbError::Conflict(msg)) => admin_err(StatusCode::CONFLICT, "cancel_rejected", &msg),
        Err(DbError::NotFound(_)) => admin_err(StatusCode::NOT_FOUND, "run_not_found", "run not found"),
        Err(DbError::Forbidden(msg)) => admin_err(StatusCode::FORBIDDEN, "forbidden", &msg),
        Err(_) => admin_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "signal_failed",
            "failed to enqueue cancel signal",
        ),
    }
}

#[derive(Debug, Deserialize)]
struct ResolveClaimBody {
    action: String, // "confirm_completed" | "confirm_not_executed" | "keep_open"
    #[serde(default)]
    external_receipt_id: Option<String>,
    evidence: String,
    #[serde(default = "default_true")]
    requeue_run_if_clear: bool,
}

fn default_true() -> bool {
    true
}

async fn resolve_reconciliation_claim(
    State(state): State<Arc<GovernanceState>>,
    Path(claim_id): Path<String>,
    headers: HeaderMap,
    Json(body): Json<ResolveClaimBody>,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    let action = match body.action.trim() {
        "confirm_completed" => ReconciliationAction::ConfirmCompleted,
        "confirm_not_executed" => ReconciliationAction::ConfirmNotExecuted,
        "keep_open" => ReconciliationAction::KeepOpen,
        _ => {
            return admin_err(
                StatusCode::BAD_REQUEST,
                "invalid_reconciliation_action",
                "action must be confirm_completed, confirm_not_executed, or keep_open",
            );
        }
    };
    match state
        .db
        .reconcile_claim_admin(
            &admin,
            &claim_id,
            action,
            body.external_receipt_id.as_deref(),
            &body.evidence,
            body.requeue_run_if_clear,
        )
        .await
    {
        Ok(()) => (
            StatusCode::OK,
            Json(json!({
                "effect_claim_id": claim_id,
                "action": body.action,
                "resolved": true,
            })),
        )
            .into_response(),
        Err(DbError::NotFound(_)) => admin_err(StatusCode::NOT_FOUND, "claim_not_found", "claim not found"),
        Err(DbError::Conflict(msg)) => admin_err(StatusCode::CONFLICT, "reconcile_conflict", &msg),
        Err(DbError::Forbidden(msg)) => admin_err(StatusCode::FORBIDDEN, "forbidden", &msg),
        Err(DbError::InvalidData(msg)) => admin_err(StatusCode::BAD_REQUEST, "invalid_reconciliation", &msg),
        Err(_) => admin_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "reconcile_failed",
            "failed to reconcile claim",
        ),
    }
}

#[derive(Debug, Deserialize)]
struct ResolveOutboxBody {
    action: String, // "confirm_sent" | "confirm_not_sent_retry" | "mark_failed"
    #[serde(default)]
    platform_receipt_id: Option<String>,
    evidence: String,
}

async fn resolve_outbox_item(
    State(state): State<Arc<GovernanceState>>,
    Path(outbox_id_raw): Path<String>,
    headers: HeaderMap,
    Json(body): Json<ResolveOutboxBody>,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    let Ok(outbox_id) = Uuid::parse_str(outbox_id_raw.trim()) else {
        return admin_err(StatusCode::BAD_REQUEST, "invalid_outbox_id", "outbox_id must be UUID");
    };
    match state
        .db
        .resolve_channel_outbox_admin(
            &admin,
            outbox_id,
            body.action.trim(),
            body.platform_receipt_id.as_deref(),
            &body.evidence,
        )
        .await
    {
        Ok(next_status) => (
            StatusCode::OK,
            Json(json!({
                "outbox_id": outbox_id,
                "action": body.action,
                "status": next_status,
                "resolved": true,
            })),
        )
            .into_response(),
        Err(DbError::NotFound(_)) => admin_err(StatusCode::NOT_FOUND, "outbox_not_found", "outbox item not found"),
        Err(DbError::Conflict(msg)) => admin_err(StatusCode::CONFLICT, "outbox_conflict", &msg),
        Err(DbError::Forbidden(msg)) => admin_err(StatusCode::FORBIDDEN, "forbidden", &msg),
        Err(DbError::InvalidData(msg)) => admin_err(StatusCode::BAD_REQUEST, "invalid_outbox_resolution", &msg),
        Err(_) => admin_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "outbox_resolve_failed",
            "failed to resolve outbox item",
        ),
    }
}

#[derive(Debug, Deserialize)]
struct ClearGuardBody {
    reason: String,
}

async fn clear_lane_guard(
    State(state): State<Arc<GovernanceState>>,
    Path(guard_key): Path<String>,
    headers: HeaderMap,
    Json(body): Json<ClearGuardBody>,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    match state
        .db
        .clear_credential_lane_guard_admin(&admin, &guard_key, &body.reason)
        .await
    {
        Ok(()) => (StatusCode::OK, Json(json!({"guard_key": guard_key, "cleared": true}))).into_response(),
        Err(DbError::NotFound(_)) => admin_err(StatusCode::NOT_FOUND, "guard_not_found", "guard not found"),
        Err(DbError::Forbidden(msg)) => admin_err(StatusCode::FORBIDDEN, "forbidden", &msg),
        Err(DbError::InvalidData(msg)) => admin_err(StatusCode::BAD_REQUEST, "invalid_reason", &msg),
        Err(_) => admin_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "clear_guard_failed",
            "failed to clear credential lane guard",
        ),
    }
}

async fn get_usage_analytics(
    State(state): State<Arc<GovernanceState>>,
    headers: HeaderMap,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    match state.db.get_usage_analytics_admin(&admin).await {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err(_) => admin_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "usage_query_failed",
            "failed to query usage analytics",
        ),
    }
}

async fn list_skills(
    State(state): State<Arc<GovernanceState>>,
    headers: HeaderMap,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    match state.db.list_skills_and_proposals_admin(&admin).await {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err(_) => admin_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "skills_query_failed",
            "failed to query skills and proposals",
        ),
    }
}

#[derive(Debug, Default, Deserialize)]
struct ProposalDecisionBody {
    #[serde(default)]
    review_note: String,
}

async fn approve_skill_proposal(
    State(state): State<Arc<GovernanceState>>,
    Path(proposal_id_raw): Path<String>,
    headers: HeaderMap,
    Json(body): Json<ProposalDecisionBody>,
) -> Response {
    handle_skill_proposal_decision(state, proposal_id_raw, headers, true, &body.review_note).await
}

async fn reject_skill_proposal(
    State(state): State<Arc<GovernanceState>>,
    Path(proposal_id_raw): Path<String>,
    headers: HeaderMap,
    Json(body): Json<ProposalDecisionBody>,
) -> Response {
    handle_skill_proposal_decision(state, proposal_id_raw, headers, false, &body.review_note).await
}

async fn handle_skill_proposal_decision(
    state: Arc<GovernanceState>,
    proposal_id_raw: String,
    headers: HeaderMap,
    approve: bool,
    note: &str,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    let Ok(proposal_id) = Uuid::parse_str(proposal_id_raw.trim()) else {
        return admin_err(
            StatusCode::BAD_REQUEST,
            "invalid_proposal_id",
            "proposal_id must be a UUID",
        );
    };
    let effective_note = if note.trim().is_empty() {
        if approve { "approved" } else { "rejected" }
    } else {
        note.trim()
    };
    match state
        .db
        .review_skill_proposal_admin(&admin, proposal_id, approve, effective_note)
        .await
    {
        Ok(updated) => (StatusCode::OK, Json(updated)).into_response(),
        Err(DbError::NotFound(_)) => admin_err(StatusCode::NOT_FOUND, "proposal_not_found", "proposal not found"),
        Err(DbError::Conflict(msg)) => admin_err(StatusCode::CONFLICT, "proposal_conflict", &msg),
        Err(DbError::Forbidden(msg)) => admin_err(StatusCode::FORBIDDEN, "forbidden", &msg),
        Err(_) => admin_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "proposal_review_failed",
            "failed to review skill proposal",
        ),
    }
}

async fn list_users(
    State(state): State<Arc<GovernanceState>>,
    headers: HeaderMap,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    match state.db.list_users_admin(&admin).await {
        Ok(users) => (StatusCode::OK, Json(users)).into_response(),
        Err(_) => admin_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "users_query_failed",
            "failed to list users",
        ),
    }
}

#[derive(Debug, Deserialize)]
struct UpsertUserBody {
    email: String,
    #[serde(default)]
    display_name: Option<String>,
    authority: String,
    #[serde(default = "default_active_status")]
    status: String,
}

fn default_active_status() -> String {
    "active".to_string()
}

async fn upsert_user(
    State(state): State<Arc<GovernanceState>>,
    headers: HeaderMap,
    Json(body): Json<UpsertUserBody>,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    let Ok(authority) = Authority::parse(&body.authority) else {
        return admin_err(StatusCode::BAD_REQUEST, "invalid_authority", "invalid authority");
    };
    let status = match body.status.trim() {
        "active" => UserStatus::Active,
        "disabled" => UserStatus::Disabled,
        _ => return admin_err(StatusCode::BAD_REQUEST, "invalid_status", "status must be active or disabled"),
    };
    match state
        .db
        .upsert_user(&body.email, body.display_name.as_deref(), authority, status, None)
        .await
    {
        Ok(u) => {
            let _ = state
                .db
                .append_admin_event(
                    None,
                    None,
                    "admin.user_upserted",
                    &json!({
                        "actor": admin.email(),
                        "email": u.email,
                        "authority": u.authority.as_str(),
                        "status": u.status.as_str(),
                    }),
                )
                .await;
            (
                StatusCode::OK,
                Json(json!({
                    "email": u.email,
                    "authority": u.authority.as_str(),
                    "status": u.status.as_str(),
                    "sandbox_profile": u.sandbox_profile,
                })),
            )
                .into_response()
        }
        Err(_) => admin_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            "user_upsert_failed",
            "failed to upsert user",
        ),
    }
}

#[derive(Debug, Deserialize)]
struct SetStatusBody {
    status: String,
}

async fn set_user_status(
    State(state): State<Arc<GovernanceState>>,
    Path(email): Path<String>,
    headers: HeaderMap,
    Json(body): Json<SetStatusBody>,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    let status = match body.status.trim() {
        "active" => UserStatus::Active,
        "disabled" => UserStatus::Disabled,
        _ => return admin_err(StatusCode::BAD_REQUEST, "invalid_status", "status must be active or disabled"),
    };
    match state.db.set_user_status(&email, status).await {
        Ok(()) => {
            let _ = state
                .db
                .append_admin_event(
                    None,
                    None,
                    "admin.user_status_changed",
                    &json!({
                        "actor": admin.email(),
                        "email": email,
                        "status": status.as_str(),
                    }),
                )
                .await;
            (StatusCode::OK, Json(json!({"email": email, "status": status.as_str()}))).into_response()
        }
        Err(DbError::NotFound(_)) => admin_err(StatusCode::NOT_FOUND, "user_not_found", "user not found"),
        Err(_) => admin_err(StatusCode::INTERNAL_SERVER_ERROR, "update_failed", "failed to update user status"),
    }
}

#[derive(Debug, Deserialize)]
struct SetAuthorityBody {
    authority: String,
}

async fn set_user_authority(
    State(state): State<Arc<GovernanceState>>,
    Path(email): Path<String>,
    headers: HeaderMap,
    Json(body): Json<SetAuthorityBody>,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    let Ok(authority) = Authority::parse(&body.authority) else {
        return admin_err(StatusCode::BAD_REQUEST, "invalid_authority", "invalid authority");
    };
    match state.db.set_user_authority(&email, authority).await {
        Ok(()) => {
            let _ = state
                .db
                .append_admin_event(
                    None,
                    None,
                    "admin.user_authority_changed",
                    &json!({
                        "actor": admin.email(),
                        "email": email,
                        "authority": authority.as_str(),
                    }),
                )
                .await;
            (StatusCode::OK, Json(json!({"email": email, "authority": authority.as_str()}))).into_response()
        }
        Err(DbError::NotFound(_)) => admin_err(StatusCode::NOT_FOUND, "user_not_found", "user not found"),
        Err(_) => admin_err(StatusCode::INTERNAL_SERVER_ERROR, "update_failed", "failed to update user authority"),
    }
}

async fn serve_ui_index() -> Response {
    serve_embedded_path("index.html")
}

async fn serve_ui_asset(Path(path): Path<String>) -> Response {
    let clean = path.trim_start_matches('/');
    if !clean.is_empty() && GovernanceUiAssets::get(clean).is_some() {
        return serve_embedded_path(clean);
    }
    if clean.starts_with("assets/")
        || clean.ends_with(".js")
        || clean.ends_with(".css")
        || clean.ends_with(".map")
        || clean.ends_with(".ico")
        || clean.ends_with(".svg")
        || clean.ends_with(".png")
    {
        return (StatusCode::NOT_FOUND, "UI asset not found").into_response();
    }
    // Deep-linked SPA routes (`/admin/runs/{id}`, `/admin/reconciliation`, etc.) return `index.html`.
    serve_embedded_path("index.html")
}

fn serve_embedded_path(path: &str) -> Response {
    let Some(asset) = GovernanceUiAssets::get(path) else {
        return (StatusCode::NOT_FOUND, "UI asset not found").into_response();
    };
    let mime = mime_guess::from_path(path).first_or_octet_stream();
    let mut resp = (StatusCode::OK, asset.data.into_owned()).into_response();
    if let Ok(hv) = HeaderValue::from_str(mime.as_ref()) {
        resp.headers_mut().insert(header::CONTENT_TYPE, hv);
    }
    resp
}
