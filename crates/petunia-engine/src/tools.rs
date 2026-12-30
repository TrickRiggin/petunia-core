// SPDX-License-Identifier: MIT OR Apache-2.0

use async_trait::async_trait;
use petunia_db::RunLease;
use petunia_types::{
    collect_locked_secret_values, redact_sensitive_text_with_secrets,
    sanitize_safe_output_with_secrets, sha256_hex, Authority, EffectClass, ImageContent,
    OwnershipMode, ToolDefinition,
};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct ToolExecutionContext {
    pub run_id: Uuid,
    pub request_id: String,
    pub conversation_id: Uuid,
    pub user_email: String,
    pub authority: Authority,
    pub turn_index: i32,
    pub lease_owner: String,
    pub lease_epoch: i64,
    /// Active run lease for fenced claim/subagent DB writes inside `CompositeToolExecutor`.
    pub lease: Option<RunLease>,
    /// Verified `CONFIRM <sha256>` tokens extracted strictly from trusted user/steer messages.
    pub confirmed_tokens: HashSet<String>,
    /// Server-side locked arguments (e.g., opaque `context_handle`), never authored by the model.
    pub locked_arguments: HashMap<String, Value>,
    /// Pre-reserved `effect_claims.effect_claim_id` (set atomically for `EffectClass::FinalReply`).
    pub reserved_effect_claim_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ToolCallRequest {
    pub tool_call_id: String,
    pub external_name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone)]
pub struct ToolCallOutcome {
    pub mcp_server: Option<String>,
    pub canonical_tool_id: String,
    pub effect_class: EffectClass,
    /// `succeeded`, `failed`, `waiting_confirmation`, `reconciliation_required`, `denied`
    pub status: String,
    pub is_error: bool,
    pub output: Value,
    /// Optional validated multimodal images returned by tools like `view_image`.
    /// Stored on `ContentBlock::ToolResult.images` (NOT in `tool_calls.safe_output`) so
    /// text output caps and redaction never truncate or corrupt image bytes.
    pub images: Vec<ImageContent>,
    pub safe_error: Option<Value>,
    pub effect_claim_id: Option<String>,
    pub duration_ms: i32,
    /// Set if this call must park the run (`waiting_confirmation` or `reconciliation_required`).
    pub park_run_status: Option<petunia_types::RunStatus>,
}

/// Pre-redaction classification of a structured smart-broker (`broker_passthrough`) response
/// envelope so short exact-secret redaction can NEVER mutate JSON keys or status strings before
/// write accounting or claim settlement runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrokerEnvelopeVerdict {
    Ok,
    AmbiguousOrPartial,
    UpstreamFailed,
}

/// Pre-redaction broker envelope verdict, HTTP status, dispatch boundary state & typed
/// mutation/outbound counts extracted from a raw MCP response strictly BEFORE secret redaction
/// runs, so short bearer tokens (e.g. `"status"`, `"http"`, `"count"`, `"unknown"`) can NEVER
/// hide a 409 conflict or distort settlement!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BrokerEnvelopeMeta {
    pub verdict: BrokerEnvelopeVerdict,
    pub mutation_count: Option<i32>,
    pub outbound_count: Option<i32>,
    pub http_status: Option<u16>,
    pub not_sent: bool,
    pub ambiguous: bool,
}

/// Deterministically replaces a `call_id` or `provider_call_id` containing an exact secret or
/// sensitive credential pattern with a safe hash-derived alias (`call_<24hex>`), preserving
/// 100% `ToolCall` <-> `ToolResult` pairing while keeping zero secret bytes out of Postgres.
pub(crate) fn scrub_call_id(raw: &str, secret_refs: &[&str]) -> String {
    if redact_sensitive_text_with_secrets(raw, secret_refs) == raw {
        raw.to_string()
    } else {
        format!("call_{}", &sha256_hex(raw.as_bytes())[..24])
    }
}

/// Optional credential-lane & locked-argument policy for an external tool (used by `RunExecutor`
/// when reserving and settling `EffectClass::FinalReply` claims).
#[derive(Debug, Clone)]
pub struct ToolGuardInfo {
    pub ownership_mode: OwnershipMode,
    pub guard_key: Option<String>,
    pub daily_limit_units: Option<i32>,
    pub mutation_units: i32,
    pub conflict_suspend_threshold: u32,
    pub conflict_window_seconds: u64,
    pub locked_argument_keys: Vec<String>,
}

#[async_trait]
pub trait ToolExecutor: Send + Sync {
    /// Returns role-authorized tool definitions (will be sorted deterministically by engine).
    async fn list_tools(&self, authority: Authority) -> Vec<ToolDefinition>;

    /// Classifies an external tool name for concurrency and safety gating.
    async fn classify_tool(&self, external_name: &str) -> (String, EffectClass);

    /// Optional guard / ownership / locked-argument metadata for an external tool.
    async fn tool_guard_info(&self, _external_name: &str) -> Option<ToolGuardInfo> {
        None
    }

    /// Executes a single tool call.
    async fn execute_tool(
        &self,
        ctx: &ToolExecutionContext,
        call: &ToolCallRequest,
        cancel: CancellationToken,
    ) -> ToolCallOutcome;

    /// Optional secret strings (e.g. configured MCP pack bearer credentials) that must be scrubbed
    /// verbatim from all persisted tool outputs, claims, receipts, and transcripts (`SPEC.md` §10.3).
    async fn redaction_secrets(&self) -> Vec<String> {
        Vec::new()
    }

    /// Pops pre-redaction broker envelope verdict & typed counts captured during a `FinalReply`
    /// MCP dispatch for `claim_id` so settlement never re-parses redacted JSON.
    fn take_final_reply_broker_meta(&self, _claim_id: &str) -> Option<BrokerEnvelopeMeta> {
        None
    }

    /// Optional artifact sink for offloading oversized tool output before replacing it with a
    /// retrievable stub (wired to sandbox workspace `/outputs/` in Phase 2).
    async fn offload_large_output(
        &self,
        _ctx: &ToolExecutionContext,
        _tool_call_id: &str,
        _bytes: &[u8],
        _sha256: &str,
    ) -> Option<String> {
        None
    }
}

/// Empty no-op executor useful for text-only conversations and Phase 1 tests.
#[derive(Debug, Default)]
pub struct NoopToolExecutor;

#[async_trait]
impl ToolExecutor for NoopToolExecutor {
    async fn list_tools(&self, _authority: Authority) -> Vec<ToolDefinition> {
        Vec::new()
    }

    async fn classify_tool(&self, external_name: &str) -> (String, EffectClass) {
        (external_name.to_string(), EffectClass::Write)
    }

    async fn execute_tool(
        &self,
        _ctx: &ToolExecutionContext,
        call: &ToolCallRequest,
        _cancel: CancellationToken,
    ) -> ToolCallOutcome {
        ToolCallOutcome {
            mcp_server: None,
            canonical_tool_id: call.external_name.clone(),
            effect_class: EffectClass::Write,
            status: "denied".to_string(),
            is_error: true,
            output: json!({"error": "no tool executor registered for tool", "tool": call.external_name}),
            images: Vec::new(),
            safe_error: Some(json!({"code": "unknown_tool"})),
            effect_claim_id: None,
            duration_ms: 0,
            park_run_status: None,
        }
    }
}

/// Harness-projected tool output separating untrusted tool JSON from harness-owned offload provenance.
#[derive(Debug, Clone)]
pub struct ProjectedToolOutput {
    pub safe_output: Value,
    /// `Some(path)` ONLY when the harness itself offloaded an oversized non-error output.
    /// Tool-supplied JSON fields can NEVER populate this field.
    pub harness_offloaded_path: Option<String>,
}

/// Projects tool output safely (`SPEC.md` §6.1 & §10):
/// 1. Redacts credentials, bearer tokens, signed upload URLs, private keys, and context handles first.
/// 2. Preserves error diagnostics verbatim (never silently truncating error payloads).
/// 3. For oversized non-error outputs, persists via `offload_large_output` when available and
///    emits a deterministic hash-addressed stub + separate harness-owned provenance path.
pub async fn project_and_cap_tool_output(
    executor: &dyn ToolExecutor,
    ctx: &ToolExecutionContext,
    tool_call_id: &str,
    output: &Value,
    is_error: bool,
    max_bytes: usize,
    extra_secrets: &[String],
) -> ProjectedToolOutput {
    let mut locked_secrets = collect_locked_secret_values(&ctx.locked_arguments);
    locked_secrets.extend(executor.redaction_secrets().await);
    locked_secrets.extend(extra_secrets.iter().cloned());
    let secret_refs: Vec<&str> = locked_secrets.iter().map(String::as_str).collect();
    let sanitized = sanitize_safe_output_with_secrets(output, &secret_refs);
    if is_error {
        return ProjectedToolOutput {
            safe_output: sanitized,
            harness_offloaded_path: None,
        };
    }

    let serialized = match &sanitized {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    };
    if serialized.len() <= max_bytes {
        return ProjectedToolOutput {
            safe_output: sanitized,
            harness_offloaded_path: None,
        };
    }

    let digest = sha256_hex(serialized.as_bytes());
    let offloaded_path = executor
        .offload_large_output(ctx, tool_call_id, serialized.as_bytes(), &digest)
        .await
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty());

    let safe_output =
        enforce_tool_output_cap(&sanitized, false, max_bytes, offloaded_path.as_deref());
    ProjectedToolOutput {
        safe_output,
        harness_offloaded_path: offloaded_path,
    }
}

/// Synchronous deterministic capping helper (assumes input is already sanitized).
pub fn enforce_tool_output_cap(
    output: &Value,
    is_error: bool,
    max_bytes: usize,
    offload_path: Option<&str>,
) -> Value {
    if is_error {
        return output.clone();
    }

    let serialized = match output {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    };
    let byte_len = serialized.len();
    if byte_len <= max_bytes {
        return output.clone();
    }

    let digest = sha256_hex(serialized.as_bytes());
    let preview_half = (max_bytes / 4).clamp(256, 2048);
    let head: String = serialized.chars().take(preview_half).collect();
    let tail_chars: Vec<char> = serialized.chars().rev().take(preview_half).collect();
    let tail: String = tail_chars.into_iter().rev().collect();

    let mut stub = json!({
        "truncated": true,
        "offloaded": offload_path.is_some(),
        "original_bytes": byte_len,
        "sha256": digest,
        "offloaded_path": offload_path,
        "preview_head": head,
        "preview_tail": tail,
    });
    if offload_path.is_none() {
        stub["offload_error"] = Value::String(
            "artifact offloader unavailable or failed; only bounded head/tail preview retained"
                .to_string(),
        );
    }
    stub
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_tool_output_becomes_immutable_hash_stub_and_errors_stay_verbatim() {
        let big = Value::String("A".repeat(4000) + &"Z".repeat(4000));
        let capped = enforce_tool_output_cap(&big, false, 1024, Some("/workspaces/u/outputs/a.txt"));
        assert_eq!(capped["truncated"], true);
        assert_eq!(capped["offloaded"], true);
        assert_eq!(capped["original_bytes"], 8000);
        assert_eq!(capped["offloaded_path"], "/workspaces/u/outputs/a.txt");
        assert!(capped["sha256"].as_str().unwrap().len() == 64);

        let no_offload = enforce_tool_output_cap(&big, false, 1024, None);
        assert_eq!(no_offload["offloaded"], false);
        assert!(no_offload["offload_error"].is_string());

        let big_err = enforce_tool_output_cap(&big, true, 1024, None);
        assert_eq!(big_err, big, "error diagnostics must stay verbatim");
    }
}
