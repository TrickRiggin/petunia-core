// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::jwt::{
    extract_bearer, percent_encode_path_segment, JwtValidationPolicy, Rs256JwksVerifier,
};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use petunia_db::{DbError, EnqueueRequestInput, PetuniaDb};
use petunia_types::{normalize_email, redact_sensitive_text_with_secrets, TeamsBotChannelConfig};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use time::OffsetDateTime;
use tracing::warn;
use uuid::Uuid;

#[derive(Clone)]
pub struct TeamsBotState {
    pub db: PetuniaDb,
    pub http: reqwest::Client,
    pub config: TeamsBotChannelConfig,
    pub verifier: Rs256JwksVerifier,
    app_password: String,
}

impl TeamsBotState {
    pub fn new(
        db: PetuniaDb,
        http: reqwest::Client,
        config: TeamsBotChannelConfig,
        app_password: String,
    ) -> Self {
        db.register_redaction_secrets([app_password.clone()]);
        let verifier = Rs256JwksVerifier::from_openid_or_jwks(
            http.clone(),
            Some(config.openid_config_url.clone()),
            config.jwks_url_override.clone(),
        );
        Self {
            db,
            http,
            config,
            verifier,
            app_password,
        }
    }

    pub async fn fetch_connector_token(&self) -> Result<String, String> {
        let resp = self
            .http
            .post(&self.config.token_url)
            .form(&[
                ("grant_type", "client_credentials"),
                ("client_id", self.config.app_id.as_str()),
                ("client_secret", self.app_password.as_str()),
                ("scope", "https://api.botframework.com/.default"),
            ])
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .map_err(|e| {
                let msg = redact_sensitive_text_with_secrets(
                    &e.to_string(),
                    &[self.app_password.as_str()],
                );
                format!("connector token request failed: {msg}")
            })?;
        if !resp.status().is_success() {
            return Err(format!("connector token HTTP {}", resp.status()));
        }
        let body: Value = resp
            .json()
            .await
            .map_err(|e| format!("connector token JSON error: {e}"))?;
        let tok = body
            .get("access_token")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing access_token".to_string())?
            .to_string();
        self.db.register_redaction_secrets([tok.clone()]);
        Ok(tok)
    }

    /// Check #8: Live Bot Connector roster lookup verifying the sender is a real non-guest member
    /// inside the conversation and returning their authoritative email/UPN.
    async fn verify_roster_non_guest_member(
        &self,
        service_url: &str,
        conversation_id: &str,
        member_id: &str,
        expected_aad_object_id: Option<&str>,
        expected_tenant: &str,
    ) -> Result<String, (StatusCode, &'static str)> {
        let token = self
            .fetch_connector_token()
            .await
            .map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, "connector_auth_failed"))?;
        let url = format!(
            "{}/v3/conversations/{}/members/{}",
            service_url.trim_end_matches('/'),
            percent_encode_path_segment(conversation_id),
            percent_encode_path_segment(member_id),
        );
        let resp = self
            .http
            .get(&url)
            .bearer_auth(&token)
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .map_err(|_| (StatusCode::FORBIDDEN, "roster_lookup_failed"))?;
        if !resp.status().is_success() {
            return Err((StatusCode::FORBIDDEN, "roster_member_not_found"));
        }
        let member: Value = resp
            .json()
            .await
            .map_err(|_| (StatusCode::FORBIDDEN, "roster_invalid_payload"))?;

        // Verify returned member matches claimed identity when present.
        if let Some(returned_id) = member.get("id").and_then(Value::as_str)
            && returned_id != member_id
        {
            return Err((StatusCode::FORBIDDEN, "roster_member_id_mismatch"));
        }
        if let (Some(claimed_aad), Some(roster_aad)) = (
            expected_aad_object_id.map(str::trim).filter(|s| !s.is_empty()),
            member
                .get("aadObjectId")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty()),
        ) && !claimed_aad.eq_ignore_ascii_case(roster_aad)
        {
            return Err((StatusCode::FORBIDDEN, "roster_aad_mismatch"));
        }

        // Require authoritative `userRole == "user"` unconditionally (fail closed if missing, guest, or anonymous)!
        let Some(role) = member
            .get("userRole")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err((StatusCode::FORBIDDEN, "roster_missing_user_role"));
        };
        if !role.eq_ignore_ascii_case("user") {
            return Err((StatusCode::FORBIDDEN, "non_member_role_forbidden"));
        }
        // Require authoritative tenantId in roster response and verify exact match!
        let Some(m_tenant) = member
            .get("tenantId")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            return Err((StatusCode::FORBIDDEN, "roster_missing_tenant"));
        };
        if !m_tenant.eq_ignore_ascii_case(expected_tenant) {
            return Err((StatusCode::FORBIDDEN, "roster_tenant_mismatch"));
        }

        let upn = member
            .get("userPrincipalName")
            .and_then(Value::as_str)
            .unwrap_or("");
        let email = member
            .get("email")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(upn);
        let norm_upn = upn.to_ascii_lowercase();
        let norm_email = normalize_email(email);
        if norm_upn.contains("#ext#") || norm_email.contains("#ext#") {
            return Err((StatusCode::FORBIDDEN, "guest_ext_upn_forbidden"));
        }
        if !norm_email.contains('@') {
            return Err((StatusCode::FORBIDDEN, "roster_missing_email"));
        }
        Ok(norm_email)
    }
}

/// Validates Bot Framework `serviceUrl` against scheme, allowlisted hosts, and JWT `serviceurl` claim.
pub fn validate_service_url(
    cfg: &TeamsBotChannelConfig,
    activity_service_url: &str,
    jwt_service_url: Option<&str>,
) -> Result<String, &'static str> {
    let norm_act = activity_service_url.trim().trim_end_matches('/').to_string();
    let parsed = reqwest::Url::parse(&norm_act).map_err(|_| "invalid_service_url")?;
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err("invalid_service_url_components");
    }
    let host = parsed
        .host_str()
        .ok_or("missing_service_url_host")?
        .to_ascii_lowercase();

    let scheme = parsed.scheme();
    let is_loopback = host == "127.0.0.1" || host == "localhost";
    if scheme != "https" && !(cfg.allow_insecure_loopback_service_url && scheme == "http" && is_loopback) {
        return Err("insecure_service_url_scheme");
    }

    let host_allowed = cfg.allowed_service_url_hosts.iter().any(|pattern| {
        let p = pattern.trim().to_ascii_lowercase();
        if let Some(suffix) = p.strip_prefix("*.") {
            host == suffix || host.ends_with(&format!(".{suffix}"))
        } else {
            host == p
        }
    });
    if !host_allowed {
        return Err("service_url_host_not_allowlisted");
    }

    // Check #7b: JWT `serviceurl` claim MUST be present and match activity `serviceUrl`!
    let claim_url = jwt_service_url
        .map(|s| s.trim().trim_end_matches('/'))
        .filter(|s| !s.is_empty())
        .ok_or("missing_jwt_serviceurl_claim")?;
    if !claim_url.eq_ignore_ascii_case(&norm_act) {
        return Err("service_url_claim_mismatch");
    }

    Ok(norm_act)
}

#[derive(Debug, Deserialize)]
struct TeamsAccount {
    id: String,
    #[serde(rename = "aadObjectId")]
    #[allow(dead_code)]
    aad_object_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TeamsConversation {
    id: String,
    #[serde(rename = "conversationType")]
    conversation_type: Option<String>,
    #[serde(rename = "tenantId")]
    tenant_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TeamsActivity {
    #[serde(rename = "type")]
    activity_type: String,
    id: String,
    #[serde(rename = "serviceUrl")]
    service_url: String,
    #[serde(rename = "channelId")]
    channel_id: Option<String>,
    from: TeamsAccount,
    recipient: Option<TeamsAccount>,
    conversation: TeamsConversation,
    text: Option<String>,
    #[serde(rename = "channelData")]
    channel_data: Option<Value>,
}

/// Mounts `POST /v1/webhooks/teams-bot` (`SPEC.md` §8.1 — full 8-check Bot Framework verification).
pub fn teams_bot_router(state: Arc<TeamsBotState>) -> Router {
    Router::new()
        .route("/v1/webhooks/teams-bot", post(handle_teams_webhook))
        .with_state(state)
}

async fn handle_teams_webhook(
    State(state): State<Arc<TeamsBotState>>,
    headers: HeaderMap,
    Json(activity): Json<TeamsActivity>,
) -> Response {
    // Checks 1–6: RS256 signature, strict `alg=RS256`, `iss`, `aud=app_id`, `exp`/`nbf`, `msteams` endorsement!
    let Some(jwt_raw) = extract_bearer(&headers) else {
        return teams_err(StatusCode::UNAUTHORIZED, "missing_bearer_jwt");
    };
    let policy = JwtValidationPolicy {
        expected_issuers: vec![state.config.expected_issuer.clone()],
        expected_audience: state.config.app_id.clone(),
        required_endorsement: Some("msteams".to_string()),
        max_clock_skew_seconds: 300,
    };
    let now_unix = OffsetDateTime::now_utc().unix_timestamp();
    let verified = match state.verifier.verify(jwt_raw, &policy, now_unix).await {
        Ok(v) => v,
        Err(e) => {
            warn!(error = %e, "Teams Bot webhook JWT rejected");
            return teams_err(StatusCode::UNAUTHORIZED, "invalid_bot_jwt");
        }
    };

    // Check 7: `serviceUrl` HTTPS + allowlisted host + exact match with JWT `serviceurl` claim!
    let jwt_service_url = verified.claims.get("serviceurl").and_then(Value::as_str);
    let service_url =
        match validate_service_url(&state.config, &activity.service_url, jwt_service_url) {
            Ok(u) => u,
            Err(code) => return teams_err(StatusCode::FORBIDDEN, code),
        };

    // Require `channelId == "msteams"` unconditionally (fail closed if omitted).
    let Some(ref ch) = activity.channel_id else {
        return teams_err(StatusCode::FORBIDDEN, "missing_channel_id");
    };
    if !ch.eq_ignore_ascii_case("msteams") {
        return teams_err(StatusCode::FORBIDDEN, "unsupported_channel_id");
    }

    // Check 8a: Tenant allowlist!
    let tenant_id = activity
        .channel_data
        .as_ref()
        .and_then(|cd| cd.get("tenant"))
        .and_then(|t| t.get("id"))
        .and_then(Value::as_str)
        .or(activity.conversation.tenant_id.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let Some(tenant_id) = tenant_id else {
        return teams_err(StatusCode::FORBIDDEN, "missing_tenant_id");
    };
    if !state
        .config
        .allowed_tenant_ids
        .iter()
        .any(|t| t.eq_ignore_ascii_case(tenant_id))
    {
        return teams_err(StatusCode::FORBIDDEN, "tenant_not_allowed");
    }

    // Require explicit `conversationType` unconditionally (`SPEC.md` §8.1).
    // Personal 1:1 chats default in v1; when `allow_group_channels = true`, still reject missing
    // or unrecognized `conversationType` values fail-closed!
    let Some(conv_type) = activity
        .conversation
        .conversation_type
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return teams_err(StatusCode::FORBIDDEN, "missing_conversation_type");
    };
    if state.config.allow_group_channels {
        if !conv_type.eq_ignore_ascii_case("personal")
            && !conv_type.eq_ignore_ascii_case("groupchat")
            && !conv_type.eq_ignore_ascii_case("channel")
        {
            return teams_err(StatusCode::FORBIDDEN, "unsupported_conversation_type");
        }
    } else if !conv_type.eq_ignore_ascii_case("personal") {
        return teams_err(StatusCode::FORBIDDEN, "group_channels_disabled");
    }

    // Non-message activities (e.g. typing/installationUpdate) acknowledged cleanly after auth.
    if !activity.activity_type.eq_ignore_ascii_case("message") {
        return (StatusCode::ACCEPTED, Json(json!({"ignored": true}))).into_response();
    }

    let Some(text) = activity
        .text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return teams_err(StatusCode::BAD_REQUEST, "empty_activity_text");
    };

    // Reject control characters or empty identifiers before Connector / DB use.
    if activity.id.trim().is_empty()
        || activity.conversation.id.trim().is_empty()
        || activity.from.id.trim().is_empty()
        || activity.id.chars().any(char::is_control)
        || activity.conversation.id.chars().any(char::is_control)
        || activity.from.id.chars().any(char::is_control)
    {
        return teams_err(StatusCode::BAD_REQUEST, "invalid_activity_identifiers");
    }

    // Check 8b: Live Bot Connector roster check rejecting guests and resolving authoritative email!
    let user_email = match state
        .verify_roster_non_guest_member(
            &service_url,
            &activity.conversation.id,
            &activity.from.id,
            activity.from.aad_object_id.as_deref(),
            tenant_id,
        )
        .await
    {
        Ok(email) => email,
        Err((status, code)) => return teams_err(status, code),
    };

    let request_id = format!("req_teams_{}", Uuid::now_v7().simple());
    let source_message_id = format!("teams:{}:{}", activity.conversation.id, activity.id);
    let source_capture = json!({
        "transport": "teams_bot",
        "service_url": service_url,
        "conversation_id": activity.conversation.id,
        "conversation_type": conv_type,
        "activity_id": activity.id,
        "tenant_id": tenant_id,
        "from_id": activity.from.id,
        "bot_id": activity.recipient.as_ref().map(|r| r.id.as_str()),
    });

    match state
        .db
        .enqueue_request_idempotent(EnqueueRequestInput {
            request_id,
            channel: "teams_bot".to_string(),
            source_message_id,
            external_conversation_key: format!("teams:{}", activity.conversation.id),
            user_email,
            subject: None,
            source_capture,
            initial_user_message: text.to_string(),
            ingested_untrusted_external: false,
            priority: 0,
        })
        .await
    {
        Ok(enq) => (
            StatusCode::ACCEPTED,
            Json(json!({
                "request_id": enq.request_id,
                "run_id": enq.run_id,
                "deduplicated": enq.deduplicated,
                "status": "queued",
            })),
        )
            .into_response(),
        Err(DbError::Forbidden(_)) => teams_err(StatusCode::FORBIDDEN, "user_not_authorized"),
        Err(e) => {
            let db_secrets = state.db.redaction_secrets();
            let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
            warn!(error = %redact_sensitive_text_with_secrets(&e.to_string(), &refs), "teams webhook enqueue failed");
            teams_err(StatusCode::SERVICE_UNAVAILABLE, "enqueue_failed")
        }
    }
}

fn teams_err(status: StatusCode, code: &str) -> Response {
    (status, Json(json!({"error": {"code": code}}))).into_response()
}
