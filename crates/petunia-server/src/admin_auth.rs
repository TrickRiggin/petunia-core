// SPDX-License-Identifier: MIT OR Apache-2.0

use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use petunia_channels::{
    constant_time_eq_str, extract_bearer, JwtValidationPolicy, Rs256JwksVerifier,
};
use petunia_db::PetuniaDb;
use petunia_types::{normalize_email, AdminConfig, AdminScope};
use serde_json::{json, Value};
use time::OffsetDateTime;
use tracing::warn;

pub const MIN_ADMIN_TOKEN_LEN: usize = 32;

#[derive(Clone)]
pub struct AdminAuth {
    db: PetuniaDb,
    bearer_token: Option<String>,
    cf_verifier: Option<Rs256JwksVerifier>,
    cf_issuer: Option<String>,
    cf_audience: Option<String>,
}

impl AdminAuth {
    pub fn from_config(
        db: PetuniaDb,
        http: reqwest::Client,
        cfg: &AdminConfig,
        bearer_token: Option<String>,
    ) -> Result<Self, String> {
        let clean_bearer = match bearer_token {
            Some(tok) if !tok.trim().is_empty() => {
                let t = tok.trim().to_string();
                if t.len() < MIN_ADMIN_TOKEN_LEN {
                    return Err(format!(
                        "admin bearer token must be at least {MIN_ADMIN_TOKEN_LEN} characters"
                    ));
                }
                db.register_redaction_secrets([t.clone()]);
                Some(t)
            }
            _ => None,
        };

        let (cf_verifier, cf_issuer, cf_audience) =
            if let (Some(domain), Some(aud)) = (
                cfg.cloudflare_access_team_domain
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty()),
                cfg.cloudflare_access_aud
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty()),
            ) {
                let norm_domain = domain
                    .trim_start_matches("https://")
                    .trim_start_matches("http://")
                    .trim_end_matches('/');
                let jwks = cfg
                    .cloudflare_access_jwks_url
                    .clone()
                    .unwrap_or_else(|| format!("https://{norm_domain}/cdn-cgi/access/certs"));
                (
                    Some(Rs256JwksVerifier::from_jwks_url(http, jwks)),
                    Some(format!("https://{norm_domain}")),
                    Some(aud.to_string()),
                )
            } else {
                (None, None, None)
            };

        Ok(Self {
            db,
            bearer_token: clean_bearer,
            cf_verifier,
            cf_issuer,
            cf_audience,
        })
    }

    pub fn is_configured(&self) -> bool {
        self.bearer_token.is_some() || self.cf_verifier.is_some()
    }

    /// Authenticates an admin caller fail-closed (`SPEC.md` §§8.2, 10.2) via:
    /// 1. Verified Cloudflare Access RS256 JWT (`Cf-Access-Jwt-Assertion`), OR
    /// 2. Constant-time Admin Bearer token + `X-Petunia-Admin-Email`.
    ///
    /// ALWAYS verifies the resolved operator email is an **active `admin`** in Postgres `users`!
    pub async fn authenticate(&self, headers: &HeaderMap) -> Result<AdminScope, Response> {
        if !self.is_configured() {
            return Err(admin_err(
                StatusCode::SERVICE_UNAVAILABLE,
                "admin_auth_unconfigured",
                "admin authentication is not configured (fail-closed)",
            ));
        }

        // Path 1: Cloudflare Access JWT
        if let (Some(verifier), Some(iss), Some(aud)) =
            (&self.cf_verifier, &self.cf_issuer, &self.cf_audience)
            && let Some(cf_jwt) = headers
                .get("Cf-Access-Jwt-Assertion")
                .and_then(|h| h.to_str().ok())
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            let policy = JwtValidationPolicy {
                expected_issuers: vec![iss.clone()],
                expected_audience: aud.clone(),
                required_endorsement: None,
                max_clock_skew_seconds: 60,
            };
            let now_unix = OffsetDateTime::now_utc().unix_timestamp();
            let verified = verifier
                .verify(cf_jwt, &policy, now_unix)
                .await
                .map_err(|e| {
                    warn!(error = %e, "Cloudflare Access JWT rejected");
                    admin_err(
                        StatusCode::UNAUTHORIZED,
                        "invalid_cf_access_jwt",
                        "invalid Cloudflare Access JWT",
                    )
                })?;
            let email = verified
                .claims
                .get("email")
                .and_then(Value::as_str)
                .map(normalize_email)
                .filter(|s| s.contains('@'))
                .ok_or_else(|| {
                    admin_err(
                        StatusCode::UNAUTHORIZED,
                        "missing_email_claim",
                        "Cloudflare Access JWT missing valid email claim",
                    )
                })?;
            return self.resolve_active_admin(&email).await;
        }

        // Path 2: Admin Bearer token + operator email
        if let Some(expected_bearer) = &self.bearer_token
            && let Some(provided) = extract_bearer(headers)
        {
            if !constant_time_eq_str(expected_bearer, provided) {
                return Err(admin_err(
                    StatusCode::UNAUTHORIZED,
                    "invalid_admin_token",
                    "invalid admin bearer token",
                ));
            }
            let email = headers
                .get("X-Petunia-Admin-Email")
                .and_then(|h| h.to_str().ok())
                .map(normalize_email)
                .filter(|s| s.contains('@'))
                .ok_or_else(|| {
                    admin_err(
                        StatusCode::BAD_REQUEST,
                        "missing_admin_email",
                        "X-Petunia-Admin-Email header identifying an active admin is required",
                    )
                })?;
            return self.resolve_active_admin(&email).await;
        }

        Err(admin_err(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "admin authentication required",
        ))
    }

    async fn resolve_active_admin(&self, email: &str) -> Result<AdminScope, Response> {
        match self.db.verify_active_admin(email).await {
            Ok(Some(scope)) => Ok(scope),
            Ok(None) => Err(admin_err(
                StatusCode::FORBIDDEN,
                "not_active_admin",
                "authenticated identity is not an active admin user",
            )),
            Err(_) => Err(admin_err(
                StatusCode::SERVICE_UNAVAILABLE,
                "auth_db_unavailable",
                "failed to verify admin status",
            )),
        }
    }
}

pub fn admin_err(status: StatusCode, code: &str, message: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "code": code,
                "message": message,
            }
        })),
    )
        .into_response()
}
