// SPDX-License-Identifier: MIT OR Apache-2.0

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use ring::signature::{RsaPublicKeyComponents, RSA_PKCS1_2048_8192_SHA256};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio::sync::RwLock;

#[derive(Debug, Error)]
pub enum JwtError {
    #[error("malformed JWT format")]
    Malformed,
    #[error("disallowed JWT alg '{0}'; strictly RS256 required")]
    InvalidAlgorithm(String),
    #[error("missing JWT kid header")]
    MissingKid,
    #[error("unknown signing key kid '{0}'")]
    UnknownKey(String),
    #[error("JWT signature verification failed")]
    InvalidSignature,
    #[error("JWT issuer mismatch (got '{0}')")]
    IssuerMismatch(String),
    #[error("JWT audience mismatch")]
    AudienceMismatch,
    #[error("JWT token expired")]
    Expired,
    #[error("JWT token not yet valid")]
    NotYetValid,
    #[error("signing key lacks required endorsement '{0}'")]
    MissingEndorsement(String),
    #[error("JWKS fetch failed: {0}")]
    JwksFetch(String),
}

#[derive(Debug, Clone, Deserialize)]
struct JwtHeader {
    alg: String,
    #[serde(default)]
    kid: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JwkKey {
    pub kty: String,
    #[serde(default)]
    pub kid: Option<String>,
    #[serde(default)]
    pub n: Option<String>,
    #[serde(default)]
    pub e: Option<String>,
    #[serde(default)]
    pub endorsements: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct JwksDocument {
    keys: Vec<JwkKey>,
}

#[derive(Debug, Clone, Deserialize)]
struct OpenIdConfig {
    jwks_uri: String,
}

#[derive(Debug, Clone)]
pub struct JwtValidationPolicy {
    pub expected_issuers: Vec<String>,
    pub expected_audience: String,
    pub required_endorsement: Option<String>,
    pub max_clock_skew_seconds: i64,
}

#[derive(Debug, Clone)]
pub struct VerifiedJwt {
    pub kid: String,
    pub claims: Value,
    pub key_endorsements: Vec<String>,
}

struct CachedJwks {
    keys_by_kid: HashMap<String, JwkKey>,
    fetched_at: Instant,
}

/// Pure-Rust RS256 JWKS verifier (`ring::signature::RsaPublicKeyComponents`) with TTL caching,
/// bounded single-refresh on unknown `kid`, strict `alg == "RS256"`, `iss`, `aud` (string or
/// array), `exp`/`nbf`, and optional Bot Framework `endorsements` enforcement.
#[derive(Clone)]
pub struct Rs256JwksVerifier {
    http: reqwest::Client,
    openid_config_url: Option<String>,
    jwks_url: Option<String>,
    cache_ttl: Duration,
    cache: Arc<RwLock<Option<CachedJwks>>>,
}

impl Rs256JwksVerifier {
    pub fn from_jwks_url(http: reqwest::Client, jwks_url: impl Into<String>) -> Self {
        Self {
            http,
            openid_config_url: None,
            jwks_url: Some(jwks_url.into()),
            cache_ttl: Duration::from_secs(3600),
            cache: Arc::new(RwLock::new(None)),
        }
    }

    pub fn from_openid_or_jwks(
        http: reqwest::Client,
        openid_config_url: Option<String>,
        jwks_url: Option<String>,
    ) -> Self {
        Self {
            http,
            openid_config_url,
            jwks_url,
            cache_ttl: Duration::from_secs(3600),
            cache: Arc::new(RwLock::new(None)),
        }
    }

    async fn resolve_key(&self, kid: &str) -> Result<JwkKey, JwtError> {
        {
            let guard = self.cache.read().await;
            if let Some(ref c) = *guard
                && c.fetched_at.elapsed() < self.cache_ttl
            {
                if let Some(k) = c.keys_by_kid.get(kid) {
                    return Ok(k.clone());
                }
                // Rate-limit unknown-kid JWKS refreshes to prevent DoS amplification on bogus kids.
                if c.fetched_at.elapsed() < Duration::from_secs(30) {
                    return Err(JwtError::UnknownKey(kid.to_string()));
                }
            }
        }

        // Refresh once on cache miss or expired TTL (never unbounded loop).
        let refreshed = self.fetch_jwks().await?;
        let found = refreshed.get(kid).cloned();
        {
            let mut guard = self.cache.write().await;
            *guard = Some(CachedJwks {
                keys_by_kid: refreshed,
                fetched_at: Instant::now(),
            });
        }
        found.ok_or_else(|| JwtError::UnknownKey(kid.to_string()))
    }

    async fn fetch_jwks(&self) -> Result<HashMap<String, JwkKey>, JwtError> {
        let jwks_url = if let Some(ref url) = self.jwks_url {
            url.clone()
        } else if let Some(ref oidc) = self.openid_config_url {
            let resp = self
                .http
                .get(oidc)
                .timeout(Duration::from_secs(10))
                .send()
                .await
                .map_err(|e| JwtError::JwksFetch(e.to_string()))?;
            if !resp.status().is_success() {
                return Err(JwtError::JwksFetch(format!(
                    "OpenID config returned HTTP {}",
                    resp.status()
                )));
            }
            let doc: OpenIdConfig = resp
                .json()
                .await
                .map_err(|e| JwtError::JwksFetch(e.to_string()))?;
            doc.jwks_uri
        } else {
            return Err(JwtError::JwksFetch("no JWKS or OpenID URL configured".into()));
        };

        let resp = self
            .http
            .get(&jwks_url)
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .map_err(|e| JwtError::JwksFetch(e.to_string()))?;
        if !resp.status().is_success() {
            return Err(JwtError::JwksFetch(format!(
                "JWKS endpoint returned HTTP {}",
                resp.status()
            )));
        }
        let doc: JwksDocument = resp
            .json()
            .await
            .map_err(|e| JwtError::JwksFetch(e.to_string()))?;
        let mut map = HashMap::new();
        for key in doc.keys {
            if key.kty == "RSA"
                && let Some(ref kid) = key.kid
            {
                map.insert(kid.clone(), key);
            }
        }
        Ok(map)
    }

    pub async fn verify(
        &self,
        token: &str,
        policy: &JwtValidationPolicy,
        now_unix: i64,
    ) -> Result<VerifiedJwt, JwtError> {
        let mut parts = token.trim().split('.');
        let header_b64 = parts.next().ok_or(JwtError::Malformed)?;
        let payload_b64 = parts.next().ok_or(JwtError::Malformed)?;
        let sig_b64 = parts.next().ok_or(JwtError::Malformed)?;
        if parts.next().is_some() {
            return Err(JwtError::Malformed);
        }

        let header_bytes = URL_SAFE_NO_PAD
            .decode(header_b64)
            .map_err(|_| JwtError::Malformed)?;
        let header: JwtHeader =
            serde_json::from_slice(&header_bytes).map_err(|_| JwtError::Malformed)?;
        if header.alg != "RS256" {
            return Err(JwtError::InvalidAlgorithm(header.alg));
        }
        let kid = header
            .kid
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(JwtError::MissingKid)?
            .to_string();

        let jwk = self.resolve_key(&kid).await?;
        if let Some(ref req_end) = policy.required_endorsement
            && !jwk.endorsements.iter().any(|e| e == req_end)
        {
            return Err(JwtError::MissingEndorsement(req_end.clone()));
        }

        let n_b64 = jwk.n.as_deref().ok_or(JwtError::InvalidSignature)?;
        let e_b64 = jwk.e.as_deref().ok_or(JwtError::InvalidSignature)?;
        let n_bytes = URL_SAFE_NO_PAD
            .decode(n_b64)
            .map_err(|_| JwtError::InvalidSignature)?;
        let e_bytes = URL_SAFE_NO_PAD
            .decode(e_b64)
            .map_err(|_| JwtError::InvalidSignature)?;
        let sig_bytes = URL_SAFE_NO_PAD
            .decode(sig_b64)
            .map_err(|_| JwtError::InvalidSignature)?;

        let signing_input = format!("{header_b64}.{payload_b64}");
        let public_key = RsaPublicKeyComponents {
            n: n_bytes.as_slice(),
            e: e_bytes.as_slice(),
        };
        public_key
            .verify(
                &RSA_PKCS1_2048_8192_SHA256,
                signing_input.as_bytes(),
                &sig_bytes,
            )
            .map_err(|_| JwtError::InvalidSignature)?;

        let payload_bytes = URL_SAFE_NO_PAD
            .decode(payload_b64)
            .map_err(|_| JwtError::Malformed)?;
        let claims: Value =
            serde_json::from_slice(&payload_bytes).map_err(|_| JwtError::Malformed)?;

        // Check `iss`
        let iss = claims
            .get("iss")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim_end_matches('/');
        if !policy
            .expected_issuers
            .iter()
            .any(|allowed| allowed.trim_end_matches('/') == iss)
        {
            return Err(JwtError::IssuerMismatch(iss.to_string()));
        }

        // Check `aud` (either exact string or array containing expected audience)
        let aud_ok = match claims.get("aud") {
            Some(Value::String(s)) => s == &policy.expected_audience,
            Some(Value::Array(arr)) => arr
                .iter()
                .any(|v| v.as_str() == Some(policy.expected_audience.as_str())),
            _ => false,
        };
        if !aud_ok {
            return Err(JwtError::AudienceMismatch);
        }

        // Check `exp` (mandatory!) and optional `nbf` within bounded clock skew
        let skew = policy.max_clock_skew_seconds.clamp(0, 300);
        let exp = claims
            .get("exp")
            .and_then(Value::as_i64)
            .ok_or(JwtError::Expired)?;
        if now_unix > exp.saturating_add(skew) {
            return Err(JwtError::Expired);
        }
        if let Some(nbf) = claims.get("nbf").and_then(Value::as_i64)
            && now_unix.saturating_add(skew) < nbf
        {
            return Err(JwtError::NotYetValid);
        }

        Ok(VerifiedJwt {
            kid,
            claims,
            key_endorsements: jwk.endorsements,
        })
    }
}

/// Constant-time equality check on raw UTF-8 strings (bearer tokens) without relying on
/// deprecated `ring::constant_time` helpers.
pub fn constant_time_eq_str(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
}

/// RFC 3986 percent-encoder for a single URL path segment (preserves unreserved chars only).
pub fn percent_encode_path_segment(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            use std::fmt::Write;
            let _ = write!(&mut out, "%{b:02X}");
        }
    }
    out
}

/// Extracts raw bearer token from `Authorization: Bearer <token>`.
pub fn extract_bearer(headers: &http::HeaderMap) -> Option<&str> {
    let raw = headers.get(http::header::AUTHORIZATION)?.to_str().ok()?;
    let trimmed = raw.trim();
    if trimmed.len() >= 7
        && trimmed[..6].eq_ignore_ascii_case("bearer")
        && trimmed.as_bytes()[6].is_ascii_whitespace()
    {
        let tok = trimmed[6..].trim();
        (!tok.is_empty()).then_some(tok)
    } else {
        None
    }
}
