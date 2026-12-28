// SPDX-License-Identifier: MIT OR Apache-2.0

use http::HeaderMap;
use petunia_types::normalize_email;
use ring::hmac;
use ring::rand::{SecureRandom, SystemRandom};
use std::sync::OnceLock;
use thiserror::Error;

pub const MIN_ROOT_API_KEY_LEN: usize = 32;
pub const PROFILE_KEY_DOMAIN_PREFIX: &str = "petunia-native-profile-v1\n";

#[derive(Debug, Error)]
pub enum CompatAuthError {
    #[error("root API key must be at least {MIN_ROOT_API_KEY_LEN} visible ASCII characters")]
    RootKeyTooShort,
    #[error("invalid requester email address")]
    InvalidEmail,
}

/// Validates that the root API key has at least `MIN_ROOT_API_KEY_LEN` visible ASCII characters
/// (preventing multi-byte UTF-8 characters from inflating byte length or breaking HTTP Bearer headers).
pub fn validate_root_api_key(root_key: &str) -> Result<(), CompatAuthError> {
    if root_key.chars().count() < MIN_ROOT_API_KEY_LEN
        || !root_key.bytes().all(|b| (0x21..=0x7e).contains(&b))
    {
        return Err(CompatAuthError::RootKeyTooShort);
    }
    Ok(())
}

/// Validates a normalized email address (`[^\s/@]+@[^\s/@]+\.[^\s/@]+`), matching Hermes native profiles.
pub fn validate_requester_email(raw: &str) -> Result<String, CompatAuthError> {
    let email = normalize_email(raw);
    if email.is_empty()
        || email.len() > 254
        || email.chars().any(|c| c.is_whitespace() || c.is_control() || c == '/')
    {
        return Err(CompatAuthError::InvalidEmail);
    }
    let mut parts = email.split('@');
    let Some(local) = parts.next() else {
        return Err(CompatAuthError::InvalidEmail);
    };
    let Some(domain) = parts.next() else {
        return Err(CompatAuthError::InvalidEmail);
    };
    if parts.next().is_some() || local.is_empty() || domain.is_empty() {
        return Err(CompatAuthError::InvalidEmail);
    }
    let mut dom_parts = domain.split('.');
    let first = dom_parts.next().unwrap_or("");
    let rest: Vec<&str> = dom_parts.collect();
    if first.is_empty() || rest.is_empty() || rest.iter().any(|p| p.is_empty()) {
        return Err(CompatAuthError::InvalidEmail);
    }
    Ok(email)
}

/// Derives the exact per-profile bearer credential specified in `SPEC.md` §9:
/// `HMAC-SHA256(root_api_key, "petunia-native-profile-v1\n" + normalized_email)` as lowercase hex.
/// Possessing one employee's derived key cannot derive any other employee's key or the root key.
pub fn derive_profile_api_key(root_key: &str, email: &str) -> Result<String, CompatAuthError> {
    validate_root_api_key(root_key)?;
    let normalized = validate_requester_email(email)?;
    let key = hmac::Key::new(hmac::HMAC_SHA256, root_key.as_bytes());
    let message = format!("{PROFILE_KEY_DOMAIN_PREFIX}{normalized}");
    let tag = hmac::sign(&key, message.as_bytes());
    Ok(hex::encode(tag.as_ref()))
}

/// Constant-time, length-hiding string equality check backed by an ephemeral per-process
/// `HMAC-SHA256` key and `ring::hmac::verify` (avoids deprecated `ring::constant_time`).
pub fn verify_constant_time(expected: &str, provided: &str) -> bool {
    if expected.is_empty() || provided.is_empty() {
        return false;
    }
    static CT_KEY: OnceLock<hmac::Key> = OnceLock::new();
    let key = CT_KEY.get_or_init(|| {
        let mut raw = [0u8; 32];
        let rng = SystemRandom::new();
        rng.fill(&mut raw)
            .expect("OS CSPRNG must succeed for constant-time auth key");
        hmac::Key::new(hmac::HMAC_SHA256, &raw)
    });
    let expected_tag = hmac::sign(key, expected.as_bytes());
    hmac::verify(key, provided.as_bytes(), expected_tag.as_ref()).is_ok()
}

/// Extracts a raw bearer token from `Authorization: Bearer <token>`, rejecting blank or
/// control-character-bearing values.
pub fn extract_bearer_token(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get(http::header::AUTHORIZATION)?.to_str().ok()?;
    let token = raw.strip_prefix("Bearer ")?.trim();
    if token.is_empty() || token.bytes().any(|b| b <= 0x20 || b >= 0x7f) {
        return None;
    }
    Some(token)
}

/// Validates an `Idempotency-Key` header (1–255 visible ASCII chars `0x21..=0x7e`).
pub fn validate_idempotency_key(raw: &str) -> Result<&str, &'static str> {
    if raw.is_empty() || raw.len() > 255 || !raw.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return Err("Idempotency-Key must be 1-255 visible ASCII characters");
    }
    Ok(raw)
}

/// Validates a Hermes run ID (`^[A-Za-z0-9._:-]{1,255}$`).
pub fn validate_run_id(raw: &str) -> Result<&str, &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 255
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
    {
        return Err("run_id contains unsupported characters");
    }
    Ok(trimmed)
}

/// Validates a Hermes session ID (`^[A-Za-z0-9_.:-]{1,255}$`).
pub fn validate_session_id(raw: &str) -> Result<&str, &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 255
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-'))
    {
        return Err("session_id contains unsupported characters");
    }
    Ok(trimmed)
}

/// Validates a deterministic profile slug (`employee-<20 lowercase hex>`).
pub fn validate_profile_slug(raw: &str) -> Result<&str, &'static str> {
    let Some(hex_part) = raw.strip_prefix("employee-") else {
        return Err("profile must match employee-<20hex>");
    };
    if hex_part.len() != 20
        || !hex_part
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err("profile must match employee-<20hex>");
    }
    Ok(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derived_hmac_key_is_deterministic_case_insensitive_and_user_isolated() {
        let root = "0123456789abcdef0123456789abcdef";
        let k1 = derive_profile_api_key(root, "Alice@Example.com").unwrap();
        let k2 = derive_profile_api_key(root, "  alice@example.com  ").unwrap();
        let k_bob = derive_profile_api_key(root, "bob@example.com").unwrap();
        assert_eq!(k1, k2);
        assert_eq!(k1.len(), 64);
        assert_ne!(k1, k_bob);
        assert_ne!(k1, root);

        // Exact RFC 2104 / Python `hmac.new(b"0123456789abcdef0123456789abcdef", b"petunia-native-profile-v1\nalice@example.com", hashlib.sha256).hexdigest()`
        assert_eq!(
            k1,
            "adaeb29cfffbbc43c7adea92bb2e8d4cfbe273ced393674c6ab569002e54dcfc"
        );
    }

    #[test]
    fn rejects_short_root_key_and_bad_identifiers() {
        assert!(derive_profile_api_key("short", "alice@example.com").is_err());
        assert!(validate_requester_email("not-an-email").is_err());
        assert!(validate_requester_email("a@b").is_err());
        assert!(validate_requester_email("a b@example.com").is_err());
        assert!(validate_idempotency_key("").is_err());
        assert!(validate_idempotency_key("bad space").is_err());
        assert!(validate_idempotency_key("ok-key_1:2").is_ok());
        assert!(validate_profile_slug("employee-0123456789abcdef0123").is_ok());
        assert!(validate_profile_slug("employee-0123456789ABCDEF0123").is_err());
        assert!(validate_profile_slug("../root").is_err());
    }
}
