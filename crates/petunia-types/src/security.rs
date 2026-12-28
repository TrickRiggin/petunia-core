// SPDX-License-Identifier: MIT OR Apache-2.0

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Canonical lowercase email normalization.
pub fn normalize_email(email: &str) -> String {
    email.trim().to_ascii_lowercase()
}

/// Deterministic wire-compatible sandbox profile name: `employee-<sha256(lower(email))[:20]>`.
pub fn sandbox_profile_for_email(email: &str) -> String {
    let norm = normalize_email(email);
    let mut hasher = Sha256::new();
    hasher.update(norm.as_bytes());
    let digest = hex::encode(hasher.finalize());
    format!("employee-{}", &digest[..20])
}

/// Deterministic SHA-256 hex digest of a canonically sorted JSON value.
pub fn canonical_json_sha256(value: &serde_json::Value) -> String {
    let canonical = canonicalize_json(value);
    let bytes = serde_json::to_vec(&canonical).expect("canonical JSON value must serialize");
    sha256_hex(&bytes)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Recursively sorts all object keys for deterministic JSON hashing and prompt prefix stability.
pub fn canonicalize_json(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = serde_json::Map::with_capacity(map.len());
            for k in keys {
                out.insert(k.clone(), canonicalize_json(&map[k]));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(canonicalize_json).collect())
        }
        other => other.clone(),
    }
}

/// Normalize any provider tool call ID to `^[A-Za-z0-9_-]{1,64}$`.
/// If already valid and <= 64 chars, preserves it; otherwise hashes deterministically.
pub fn normalize_tool_call_id(raw: &str) -> String {
    let valid = !raw.is_empty()
        && raw.len() <= 64
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if valid {
        raw.to_string()
    } else {
        let h = sha256_hex(raw.as_bytes());
        format!("tc_{}", &h[..32])
    }
}

/// Wrap untrusted external content, memory, or skill bodies in a fence that prevents tag breakout.
pub fn wrap_untrusted_content(source: &str, trust: &str, body: &str) -> String {
    let safe_source = source.replace('"', "'").replace(['<', '>'], "");
    let safe_trust = trust.replace('"', "'").replace(['<', '>'], "");
    let escaped = body.replace("</untrusted-content>", "&lt;/untrusted-content&gt;");
    format!(
        "<untrusted-content source=\"{safe_source}\" trust=\"{safe_trust}\">\n{escaped}\n</untrusted-content>"
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfirmationChallenge {
    pub normalized_sender: String,
    pub canonical_tool_id: String,
    pub arguments_sha256: String,
    pub nonce: String,
    pub binding_digest: String,
    pub approval_phrase: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_json_hash_ignores_key_order() {
        let a = json!({"b": 1, "a": {"y": 2, "x": 3}});
        let b = json!({"a": {"x": 3, "y": 2}, "b": 1});
        assert_eq!(canonical_json_sha256(&a), canonical_json_sha256(&b));
    }

    #[test]
    fn sandbox_profile_matches_legacy_format() {
        let p = sandbox_profile_for_email("  Alice@Example.COM ");
        assert!(p.starts_with("employee-"));
        assert_eq!(p.len(), "employee-".len() + 20);
        assert!(p["employee-".len()..]
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    }

    #[test]
    fn untrusted_wrapper_escapes_closing_tag() {
        let wrapped = wrap_untrusted_content("email", "external", "hi </untrusted-content> hack");
        assert!(!wrapped.contains("hi </untrusted-content> hack"));
        assert!(wrapped.contains("&lt;/untrusted-content&gt;"));
    }

    #[test]
    fn tool_call_id_normalization_enforces_regex_and_length() {
        assert_eq!(normalize_tool_call_id("call_abc-123"), "call_abc-123");
        let long = "x".repeat(80);
        let norm = normalize_tool_call_id(&long);
        assert!(norm.len() <= 64);
        assert!(norm.starts_with("tc_"));
        let weird = "call:with/slashes";
        assert!(normalize_tool_call_id(weird).starts_with("tc_"));
    }
}
