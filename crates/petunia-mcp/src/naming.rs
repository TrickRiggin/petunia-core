// SPDX-License-Identifier: MIT OR Apache-2.0

use petunia_types::{canonical_json_sha256, canonicalize_json};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const MAX_EXTERNAL_TOOL_NAME_LEN: usize = 64;

/// Reserved built-in harness tool names that NO external MCP tool may ever claim.
pub const RESERVED_BUILTIN_TOOL_NAMES: &[&str] = &[
    "shell_exec",
    "file_read",
    "file_list",
    "file_write",
    "view_image",
    "read_skill",
    "delegate_read",
];

pub fn is_reserved_builtin_tool_name(name: &str) -> bool {
    RESERVED_BUILTIN_TOOL_NAMES.contains(&name)
}

/// Deterministic RFC 4648 lowercase base32 encoding (no padding) of the first 5 bytes (40 bits -> 8 chars).
fn base32_lower_8(digest: &[u8]) -> String {
    const ALPHABET: &[u8; 32] = b"abcdefghijklmnopqrstuvwxyz234567";
    let mut bits: u64 = 0;
    for &b in digest.iter().take(5) {
        bits = (bits << 8) | u64::from(b);
    }
    let mut out = String::with_capacity(8);
    for shift in (0..8).rev() {
        let idx = ((bits >> (shift * 5)) & 0x1f) as usize;
        out.push(ALPHABET[idx] as char);
    }
    out
}

/// Computes a safe, deterministic external model-facing tool name guaranteed to satisfy
/// `^[A-Za-z0-9_-]{1,64}$` (`SPEC.md` §7.2).
///
/// Format: `<pack>_<slug>` when both pack and tool are clean, `pack_id` contains no `_`
/// (preventing cross-pack ambiguity like `("alpha", "beta_gamma")` vs `("alpha_beta", "gamma")`),
/// and length `<= 64`; otherwise `<truncated_55>_<8-char base32 hash>` over `SHA256(pack_id \0 upstream_name)`.
pub fn external_tool_name(pack_id: &str, upstream_name: &str) -> String {
    let clean_pack = sanitize_slug(pack_id);
    let clean_tool = sanitize_slug(upstream_name);
    let candidate = format!("{clean_pack}_{clean_tool}");
    let unambiguous_short = candidate.len() <= MAX_EXTERNAL_TOOL_NAME_LEN
        && pack_id == clean_pack
        && upstream_name == clean_tool
        && !pack_id.contains('_')
        && !is_reserved_builtin_tool_name(&candidate);
    if unambiguous_short {
        return candidate;
    }

    let mut hasher = Sha256::new();
    hasher.update(pack_id.as_bytes());
    hasher.update([0u8]);
    hasher.update(upstream_name.as_bytes());
    let hash8 = base32_lower_8(&hasher.finalize());

    let max_prefix = MAX_EXTERNAL_TOOL_NAME_LEN - 9; // '_' + 8 chars
    let prefix: String = candidate.chars().take(max_prefix).collect();
    let prefix = prefix.trim_end_matches('_');
    if prefix.is_empty() {
        format!("mcp_{hash8}")
    } else {
        format!("{prefix}_{hash8}")
    }
}

pub use petunia_types::strip_locked_arguments_from_value;

/// Extracts the subset of `locked_keys` that the upstream tool's original input schema actually
/// declares in `properties` or `required`.
pub fn detect_required_locked_keys(raw_schema: &Value, locked_keys: &[String]) -> Vec<String> {
    if locked_keys.is_empty() {
        return Vec::new();
    }
    let props = raw_schema.get("properties").and_then(Value::as_object);
    let req = raw_schema.get("required").and_then(Value::as_array);
    locked_keys
        .iter()
        .filter(|k| {
            let in_props = props.is_some_and(|p| p.contains_key(k.as_str()));
            let in_req = req.is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some(k.as_str())));
            in_props || in_req
        })
        .cloned()
        .collect()
}

fn sanitize_slug(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "tool".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Removes server-side locked argument keys (such as `context_handle`) from both `properties`
/// and `required` arrays in the model-facing JSON schema so the LLM never observes or authors them.
pub fn strip_locked_arguments_from_schema(schema: &Value, locked_keys: &[String]) -> Value {
    let mut out = schema.clone();
    if locked_keys.is_empty() {
        return canonicalize_json(&out);
    }
    if let Some(obj) = out.as_object_mut() {
        if let Some(props) = obj.get_mut("properties").and_then(Value::as_object_mut) {
            for k in locked_keys {
                props.remove(k);
            }
        }
        if let Some(req) = obj.get_mut("required").and_then(Value::as_array_mut) {
            req.retain(|v| v.as_str().is_none_or(|s| !locked_keys.iter().any(|k| k == s)));
        }
    }
    canonicalize_json(&out)
}

/// Computes a deterministic catalog pin SHA-256 over `(canonical_id, external_name, description, schema)`
/// for drift detection (`SPEC.md` §7.2).
pub fn compute_catalog_pin_hash(entries: &[(String, String, String, Value)]) -> String {
    let mut sorted = entries.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let val = Value::Array(
        sorted
            .into_iter()
            .map(|(cid, ext, desc, schema)| {
                json!({
                    "canonical_id": cid,
                    "external_name": ext,
                    "description": desc,
                    "input_schema": canonicalize_json(&schema),
                })
            })
            .collect(),
    );
    canonical_json_sha256(&val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_name_respects_64_char_budget_and_is_collision_resistant() {
        assert_eq!(external_tool_name("m365", "mail_list"), "m365_mail_list");

        let long_a = "very_long_upstream_enterprise_tool_name_for_sharepoint_bulk_staging_v1_alpha";
        let long_b = "very_long_upstream_enterprise_tool_name_for_sharepoint_bulk_staging_v1_beta";
        let ext_a = external_tool_name("enterprise_pack", long_a);
        let ext_b = external_tool_name("enterprise_pack", long_b);
        assert!(ext_a.len() <= 64);
        assert!(ext_b.len() <= 64);
        assert_ne!(ext_a, ext_b);
        assert!(ext_a
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'));

        // Short cross-pack underscore ambiguity (`alpha` + `beta_gamma` vs `alpha_beta` + `gamma`)
        // MUST NEVER collide!
        assert_ne!(
            external_tool_name("alpha", "beta_gamma"),
            external_tool_name("alpha_beta", "gamma")
        );

        // Built-in harness tool names MUST NEVER be claimed by an MCP pack (e.g., pack `file`, tool `read`)!
        let file_read_mcp = external_tool_name("file", "read");
        assert_ne!(file_read_mcp, "file_read");
        assert!(file_read_mcp.starts_with("file_read_"));
        assert!(file_read_mcp.len() <= 64);
        assert_ne!(external_tool_name("shell", "exec"), "shell_exec");
        assert_ne!(external_tool_name("view", "image"), "view_image");
        assert_ne!(external_tool_name("read", "skill"), "read_skill");
        assert_ne!(external_tool_name("delegate", "read"), "delegate_read");
    }

    #[test]
    fn strips_locked_arguments_from_properties_and_required() {
        let schema = json!({
            "type": "object",
            "properties": {
                "context_handle": {"type": "string"},
                "query": {"type": "string"}
            },
            "required": ["context_handle", "query"]
        });
        let stripped = strip_locked_arguments_from_schema(&schema, &["context_handle".into()]);
        assert!(stripped["properties"].get("context_handle").is_none());
        assert!(stripped["properties"].get("query").is_some());
        assert_eq!(stripped["required"], json!(["query"]));
    }
}
