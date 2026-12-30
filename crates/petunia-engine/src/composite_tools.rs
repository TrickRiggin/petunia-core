// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::subagent::{
    delegate_read_tool_definition, DelegateReadInput, SubagentRunner, BUILTIN_FILE_LIST,
    BUILTIN_FILE_READ, BUILTIN_FILE_WRITE, BUILTIN_READ_SKILL, BUILTIN_SHELL_EXEC,
    BUILTIN_VIEW_IMAGE, DELEGATE_READ_TOOL_NAME,
};
pub use crate::tools::BrokerEnvelopeVerdict;
use crate::tools::{
    BrokerEnvelopeMeta, ToolCallOutcome, ToolCallRequest, ToolExecutionContext, ToolExecutor,
    ToolGuardInfo,
};
use async_trait::async_trait;
use petunia_db::{
    ClaimAttemptOutcome, FinalizeWriteClaimInput, PetuniaDb, PrepareWriteClaimInput,
    WriteClaimDecision,
};
use petunia_mcp::{
    strip_locked_arguments_from_value, DispatchOutcome, McpCallRequest, McpRegistry,
    RegisteredMcpTool,
};
use petunia_sandbox::{validate_relative_path, ExecRequest, SandboxBackend};
use petunia_types::{
    canonical_json_sha256, collect_locked_secret_values, normalize_bearer_secret,
    redact_sensitive_text_with_secrets, sandbox_profile_for_email, sanitize_receipt_id,
    sanitize_safe_output_with_secrets, validate_image_detail, wrap_untrusted_content, Authority,
    EffectClass, ImageContent, OwnershipMode, PetuniaConfig, RunStatus, ToolDefinition, UserScope,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::io::AsyncWrite;
use tokio_util::sync::CancellationToken;

/// Validates user-accessible workspace relative paths, blocking traversal AND internal control
/// directories (`.tokens`, `.tmp`, `.identities`, `.host`) across `file_read`, `file_list`,
/// `file_write`, and `view_image`.
fn validate_user_workspace_path(rel_path: &str) -> Result<(), String> {
    validate_relative_path(rel_path).map_err(|e| e.to_string())?;
    for seg in rel_path.split('/') {
        if matches!(seg, ".tokens" | ".tmp" | ".identities" | ".host") {
            return Err(format!(
                "access to reserved sandbox path segment '{seg}' is forbidden"
            ));
        }
    }
    Ok(())
}

/// Bounded `AsyncWrite` sink capturing only the first `max_bytes` bytes while counting `total_bytes`,
/// guaranteeing O(48 KiB) RAM even when reading a 128 MiB workspace file!
struct BoundedPreviewWriter {
    buf: Vec<u8>,
    max_bytes: usize,
    total_bytes: u64,
}

impl BoundedPreviewWriter {
    fn new(max_bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(max_bytes.min(64 * 1024)),
            max_bytes,
            total_bytes: 0,
        }
    }
}

impl AsyncWrite for BoundedPreviewWriter {
    fn poll_write(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
        data: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        self.total_bytes = self.total_bytes.saturating_add(data.len() as u64);
        if self.buf.len() < self.max_bytes {
            let take = (self.max_bytes - self.buf.len()).min(data.len());
            self.buf.extend_from_slice(&data[..take]);
        }
        Poll::Ready(Ok(data.len()))
    }

    fn poll_flush(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

/// Unified production `ToolExecutor` wiring together:
/// 1. Isolated sandbox built-ins (`shell_exec`, `file_read`, `file_list`, `file_write`, `view_image`) + large-output offloading.
/// 2. Scoped progressive-disclosure skill loading (`read_skill`).
/// 3. Bounded read-only subagent fan-out (`delegate_read`).
/// 4. Multi-MCP Streamable HTTP packs (`McpRegistry`) routed through the full Hybrid
///    `effect_claims` + `effect_claim_attempts` + `CONFIRM <sha256>` + `credential_lane_guards`
///    + `broker_passthrough` state machine (`SPEC.md` §§6.3, 6.4, 7.1, 7.2).
pub struct CompositeToolExecutor {
    db: PetuniaDb,
    config: Arc<PetuniaConfig>,
    sandbox: Option<Arc<dyn SandboxBackend>>,
    mcp: Arc<McpRegistry>,
    subagents: Option<Arc<SubagentRunner>>,
    final_reply_broker_meta: Arc<Mutex<HashMap<String, BrokerEnvelopeMeta>>>,
}

impl CompositeToolExecutor {
    pub fn new(
        db: PetuniaDb,
        config: Arc<PetuniaConfig>,
        sandbox: Option<Arc<dyn SandboxBackend>>,
        mcp: Arc<McpRegistry>,
        subagents: Option<Arc<SubagentRunner>>,
    ) -> Self {
        let mut env_secrets = Vec::new();
        for pack in &config.mcp_packs {
            let mut keys = pack.locked_argument_keys.clone();
            if pack.ownership_mode == OwnershipMode::BrokerPassthrough
                && !keys.iter().any(|k| k == "context_handle")
            {
                keys.push("context_handle".to_string());
            }
            db.register_pack_locked_argument_keys(&pack.id, keys);
            if let Some(env_name) = pack.bearer_token_env.as_deref()
                && let Ok(raw) = std::env::var(env_name)
                && let Some(norm) = normalize_bearer_secret(&raw)
            {
                env_secrets.push(norm);
            }
        }
        let snap = mcp.try_snapshot_locked_keys();
        for (pack_id, keys) in snap.by_pack {
            db.register_pack_locked_argument_keys(&pack_id, keys);
        }
        for (ext_tool, keys) in snap.by_tool {
            db.register_tool_locked_argument_keys(&ext_tool, keys);
        }
        db.register_redaction_secrets(env_secrets);
        db.register_redaction_secrets(mcp.try_snapshot_secret_values());
        let db_sink = db.clone();
        mcp.register_secret_sink(Arc::new(move |tok| {
            db_sink.register_redaction_secrets([tok]);
        }));
        Self {
            db,
            config,
            sandbox,
            mcp,
            subagents,
            final_reply_broker_meta: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    async fn all_secret_values(&self, ctx: &ToolExecutionContext) -> Vec<String> {
        let mut secrets = collect_locked_secret_values(&ctx.locked_arguments);
        let mcp_secrets = self.mcp.secret_values().await;
        self.db.register_redaction_secrets(mcp_secrets.iter().cloned());
        secrets.extend(mcp_secrets);
        secrets.extend(self.db.redaction_secrets());
        secrets
    }

    /// Creates a read-only self-reference adapter for `SubagentRunner` (without circular `Arc` leaks).
    fn as_child_executor(&self) -> Arc<dyn ToolExecutor> {
        Arc::new(CompositeToolExecutor {
            db: self.db.clone(),
            config: self.config.clone(),
            sandbox: self.sandbox.clone(),
            mcp: self.mcp.clone(),
            // Never allow subagents to nest further subagents (max_depth = 1)!
            subagents: None,
            final_reply_broker_meta: self.final_reply_broker_meta.clone(),
        })
    }

    async fn execute_sandbox_shell(
        &self,
        ctx: &ToolExecutionContext,
        call: &ToolCallRequest,
        cancel: CancellationToken,
    ) -> ToolCallOutcome {
        let started = Instant::now();
        let Some(sandbox) = &self.sandbox else {
            return fail_closed_sandbox(BUILTIN_SHELL_EXEC, EffectClass::Write);
        };
        let Some(command) = call.arguments.get("command").and_then(Value::as_str) else {
            return ToolCallOutcome {
                mcp_server: None,
                canonical_tool_id: BUILTIN_SHELL_EXEC.into(),
                effect_class: EffectClass::Write,
                status: "failed".into(),
                is_error: true,
                output: json!({"error": "missing string 'command' argument"}),
                safe_error: Some(json!({"code": "invalid_arguments"})),
                effect_claim_id: None,
                duration_ms: 0,
                images: Vec::new(),
                park_run_status: None,
            };
        };
        let timeout_secs = call
            .arguments
            .get("timeout_seconds")
            .and_then(Value::as_u64)
            .unwrap_or(self.config.sandbox.exec_timeout_seconds)
            .clamp(1, self.config.sandbox.exec_timeout_seconds.max(1));
        let profile = sandbox_profile_for_email(&ctx.user_email);
        let mut req = ExecRequest::shell(command);
        req.timeout = Duration::from_secs(timeout_secs);

        match sandbox.exec_stream(&profile, req, cancel).await {
            Ok(res) => {
                let mut sh_secrets = collect_locked_secret_values(&ctx.locked_arguments);
                sh_secrets.extend(self.mcp.secret_values().await);
                sh_secrets.extend(self.db.redaction_secrets());
                let sh_refs: Vec<&str> = sh_secrets.iter().map(String::as_str).collect();
                let stdout = redact_sensitive_text_with_secrets(
                    &String::from_utf8_lossy(&res.stdout),
                    &sh_refs,
                );
                let stderr = redact_sensitive_text_with_secrets(
                    &String::from_utf8_lossy(&res.stderr),
                    &sh_refs,
                );
                let is_err = res.exit_code != 0 || res.timed_out || res.cancelled;
                ToolCallOutcome {
                    mcp_server: Some("sandbox".into()),
                    canonical_tool_id: BUILTIN_SHELL_EXEC.into(),
                    effect_class: EffectClass::Write,
                    status: if is_err { "failed" } else { "succeeded" }.into(),
                    is_error: is_err,
                    output: json!({
                        "exit_code": res.exit_code,
                        "stdout": stdout,
                        "stderr": stderr,
                        "stdout_truncated": res.stdout_truncated,
                        "stderr_truncated": res.stderr_truncated,
                    }),
                    safe_error: is_err.then(|| json!({"exit_code": res.exit_code})),
                    effect_claim_id: None,
                    duration_ms: started.elapsed().as_millis() as i32,
                    images: Vec::new(),
                    park_run_status: None,
                }
            }
            Err(e) => {
                let sh_secrets = self.all_secret_values(ctx).await;
                let sh_refs: Vec<&str> = sh_secrets.iter().map(String::as_str).collect();
                let safe_msg = redact_sensitive_text_with_secrets(&e.to_string(), &sh_refs);
                ToolCallOutcome {
                    mcp_server: Some("sandbox".into()),
                    canonical_tool_id: BUILTIN_SHELL_EXEC.into(),
                    effect_class: EffectClass::Write,
                    status: "failed".into(),
                    is_error: true,
                    output: json!({"error": safe_msg}),
                    safe_error: Some(json!({"code": "sandbox_error", "message": safe_msg})),
                    effect_claim_id: None,
                    duration_ms: started.elapsed().as_millis() as i32,
                    images: Vec::new(),
                    park_run_status: None,
                }
            }
        }
    }

    async fn execute_file_read(
        &self,
        ctx: &ToolExecutionContext,
        call: &ToolCallRequest,
    ) -> ToolCallOutcome {
        let started = Instant::now();
        let Some(sandbox) = &self.sandbox else {
            return fail_closed_sandbox(BUILTIN_FILE_READ, EffectClass::Read);
        };
        let Some(rel_path) = call.arguments.get("path").and_then(Value::as_str) else {
            return ToolCallOutcome {
                mcp_server: Some("sandbox".into()),
                canonical_tool_id: BUILTIN_FILE_READ.into(),
                effect_class: EffectClass::Read,
                status: "failed".into(),
                is_error: true,
                output: json!({"error": "missing string 'path' argument"}),
                safe_error: Some(json!({"code": "invalid_arguments"})),
                effect_claim_id: None,
                duration_ms: 0,
                images: Vec::new(),
                park_run_status: None,
            };
        };
        if let Err(msg) = validate_user_workspace_path(rel_path) {
            return ToolCallOutcome {
                mcp_server: Some("sandbox".into()),
                canonical_tool_id: BUILTIN_FILE_READ.into(),
                effect_class: EffectClass::Read,
                status: "denied".into(),
                is_error: true,
                output: json!({"denied": true, "error": msg}),
                safe_error: Some(json!({"code": "invalid_path"})),
                effect_claim_id: None,
                duration_ms: 0,
                images: Vec::new(),
                park_run_status: None,
            };
        }
        let profile = sandbox_profile_for_email(&ctx.user_email);
        // Bound in-memory bytes directly during streaming download so reading a 128 MiB artifact
        // uses O(48 KiB) RAM and never re-uploads a duplicate 128 MiB offload copy!
        let max_preview = self
            .config
            .compaction
            .max_tool_result_bytes_mcp
            .clamp(4096, 48 * 1024);
        let mut preview = BoundedPreviewWriter::new(max_preview);
        match sandbox
            .get_to_writer(&profile, rel_path, Box::pin(&mut preview))
            .await
        {
            Ok(meta) => {
                let locked_secrets = self.all_secret_values(ctx).await;
                let secret_refs: Vec<&str> = locked_secrets.iter().map(String::as_str).collect();
                let text = redact_sensitive_text_with_secrets(
                    &String::from_utf8_lossy(&preview.buf),
                    &secret_refs,
                );
                let fenced =
                    wrap_untrusted_content(&format!("sandbox:{rel_path}"), "workspace_file", &text);
                let truncated = preview.total_bytes > max_preview as u64;
                ToolCallOutcome {
                    mcp_server: Some("sandbox".into()),
                    canonical_tool_id: BUILTIN_FILE_READ.into(),
                    effect_class: EffectClass::Read,
                    status: "succeeded".into(),
                    is_error: false,
                    output: json!({
                        "path": meta.path,
                        "relative_path": meta.relative_path,
                        "size": meta.size,
                        "sha256": meta.sha256,
                        "truncated": truncated,
                        "preview_bytes": preview.buf.len(),
                        "content": fenced,
                    }),
                    safe_error: None,
                    effect_claim_id: None,
                    duration_ms: started.elapsed().as_millis() as i32,
                    images: Vec::new(),
                    park_run_status: None,
                }
            }
            Err(e) => {
                let locked_secrets = self.all_secret_values(ctx).await;
                let secret_refs: Vec<&str> = locked_secrets.iter().map(String::as_str).collect();
                let safe_msg = redact_sensitive_text_with_secrets(&e.to_string(), &secret_refs);
                ToolCallOutcome {
                    mcp_server: Some("sandbox".into()),
                    canonical_tool_id: BUILTIN_FILE_READ.into(),
                    effect_class: EffectClass::Read,
                    status: "failed".into(),
                    is_error: true,
                    output: json!({"error": safe_msg}),
                    safe_error: Some(json!({"code": "sandbox_read_error"})),
                    effect_claim_id: None,
                    duration_ms: started.elapsed().as_millis() as i32,
                    images: Vec::new(),
                    park_run_status: None,
                }
            }
        }
    }

    async fn execute_file_list(
        &self,
        ctx: &ToolExecutionContext,
        call: &ToolCallRequest,
        cancel: CancellationToken,
    ) -> ToolCallOutcome {
        let started = Instant::now();
        let Some(sandbox) = &self.sandbox else {
            return fail_closed_sandbox(BUILTIN_FILE_LIST, EffectClass::Read);
        };
        let subdir = call
            .arguments
            .get("subdir")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(sub) = subdir
            && let Err(msg) = validate_user_workspace_path(sub)
        {
            return ToolCallOutcome {
                mcp_server: Some("sandbox".into()),
                canonical_tool_id: BUILTIN_FILE_LIST.into(),
                effect_class: EffectClass::Read,
                status: "denied".into(),
                is_error: true,
                output: json!({"denied": true, "error": msg}),
                safe_error: Some(json!({"code": "invalid_path"})),
                effect_claim_id: None,
                duration_ms: 0,
                images: Vec::new(),
                park_run_status: None,
            };
        }
        // Walk strictly with `O_NOFOLLOW` on every path segment & directory using Python 3 inside
        // the chroot (passing `subdir` directly as `sys.argv[1]` right after `-c <script>`;
        // Python stops parsing interpreter flags at `-c`, so option-shaped paths like `-delete`
        // are passed verbatim as `sys.argv[1]`):
        // - Zero GNU `find` option/predicate injection (`-delete`, `!`, `(`)
        // - Zero intermediate symlink traversal into `.tmp` / `.tokens` / outside `$HOME`
        // - Excludes `.tokens`, `.tmp`, `.identities`, `.host` at ALL depths
        // - Zero `SIGPIPE 141` on large workspaces (sorts & slices `[:500]` in-process)
        let sub_arg = match subdir {
            Some(sub) => format!("'{}'", sub.replace('\'', "'\\''")),
            None => "''".to_string(),
        };
        let py_walker = "\
import os, stat, sys
BLOCKED = {'.tokens', '.tmp', '.identities', '.host'}
sub = sys.argv[1] if len(sys.argv) > 1 else ''
cur = os.open('.', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
try:
    if sub:
        for seg in sub.split('/'):
            if not seg or seg in {'.', '..'} or seg in BLOCKED:
                sys.stderr.write('invalid or blocked path segment\\n')
                sys.exit(1)
            nxt = os.open(seg, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur)
            os.close(cur)
            cur = nxt
    entries = []
    stack = [(cur, '', 0, False)]
    while stack:
        dfd, rel, depth, close_fd = stack.pop()
        try:
            if depth >= 4:
                continue
            for name in os.listdir(dfd):
                if name in BLOCKED:
                    continue
                try:
                    st = os.lstat(name, dir_fd=dfd)
                except OSError:
                    continue
                child_rel = f'{rel}/{name}' if rel else name
                entries.append(child_rel)
                if stat.S_ISDIR(st.st_mode) and depth + 1 < 4:
                    try:
                        cfd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=dfd)
                        stack.append((cfd, child_rel, depth + 1, True))
                    except OSError:
                        continue
        finally:
            if close_fd:
                os.close(dfd)
    entries.sort()
    for e in entries[:500]:
        sys.stdout.write(e + '\\n')
finally:
    os.close(cur)
";
        let cmd = format!(
            "python3 -c '{}' {}",
            py_walker.replace('\'', "'\\''"),
            sub_arg
        );
        let profile = sandbox_profile_for_email(&ctx.user_email);
        let mut req = ExecRequest::shell(cmd);
        req.timeout = Duration::from_secs(15);
        match sandbox.exec_stream(&profile, req, cancel).await {
            Ok(res) => {
                let list_secrets = self.all_secret_values(ctx).await;
                let list_refs: Vec<&str> = list_secrets.iter().map(String::as_str).collect();
                if res.exit_code != 0 || res.timed_out || res.cancelled {
                    let stderr_safe = redact_sensitive_text_with_secrets(
                        &String::from_utf8_lossy(&res.stderr),
                        &list_refs,
                    );
                    return ToolCallOutcome {
                        mcp_server: Some("sandbox".into()),
                        canonical_tool_id: BUILTIN_FILE_LIST.into(),
                        effect_class: EffectClass::Read,
                        status: "failed".into(),
                        is_error: true,
                        output: json!({
                            "error": if stderr_safe.trim().is_empty() {
                                format!("file_list failed with exit code {}", res.exit_code)
                            } else {
                                stderr_safe
                            },
                            "exit_code": res.exit_code,
                        }),
                        safe_error: Some(json!({"code": "sandbox_list_failed", "exit_code": res.exit_code})),
                        effect_claim_id: None,
                        duration_ms: started.elapsed().as_millis() as i32,
                        images: Vec::new(),
                        park_run_status: None,
                    };
                }
                let text = redact_sensitive_text_with_secrets(
                    &String::from_utf8_lossy(&res.stdout),
                    &list_refs,
                );
                let entries: Vec<String> = text
                    .lines()
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(ToString::to_string)
                    .collect();
                ToolCallOutcome {
                    mcp_server: Some("sandbox".into()),
                    canonical_tool_id: BUILTIN_FILE_LIST.into(),
                    effect_class: EffectClass::Read,
                    status: "succeeded".into(),
                    is_error: false,
                    output: json!({ "entries": entries }),
                    safe_error: None,
                    effect_claim_id: None,
                    duration_ms: started.elapsed().as_millis() as i32,
                    images: Vec::new(),
                    park_run_status: None,
                }
            }
            Err(e) => {
                let list_secrets = self.all_secret_values(ctx).await;
                let list_refs: Vec<&str> = list_secrets.iter().map(String::as_str).collect();
                let safe_msg = redact_sensitive_text_with_secrets(&e.to_string(), &list_refs);
                ToolCallOutcome {
                    mcp_server: Some("sandbox".into()),
                    canonical_tool_id: BUILTIN_FILE_LIST.into(),
                    effect_class: EffectClass::Read,
                    status: "failed".into(),
                    is_error: true,
                    output: json!({"error": safe_msg}),
                    safe_error: Some(json!({"code": "sandbox_list_error"})),
                    effect_claim_id: None,
                    duration_ms: started.elapsed().as_millis() as i32,
                    images: Vec::new(),
                    park_run_status: None,
                }
            }
        }
    }

    async fn execute_file_write(
        &self,
        ctx: &ToolExecutionContext,
        call: &ToolCallRequest,
    ) -> ToolCallOutcome {
        let started = Instant::now();
        let Some(sandbox) = &self.sandbox else {
            return fail_closed_sandbox(BUILTIN_FILE_WRITE, EffectClass::Write);
        };
        let Some(rel_path) = call.arguments.get("path").and_then(Value::as_str) else {
            return ToolCallOutcome {
                mcp_server: Some("sandbox".into()),
                canonical_tool_id: BUILTIN_FILE_WRITE.into(),
                effect_class: EffectClass::Write,
                status: "failed".into(),
                is_error: true,
                output: json!({"error": "missing string 'path' argument"}),
                safe_error: Some(json!({"code": "invalid_arguments"})),
                effect_claim_id: None,
                duration_ms: 0,
                images: Vec::new(),
                park_run_status: None,
            };
        };
        if let Err(msg) = validate_user_workspace_path(rel_path) {
            return ToolCallOutcome {
                mcp_server: Some("sandbox".into()),
                canonical_tool_id: BUILTIN_FILE_WRITE.into(),
                effect_class: EffectClass::Write,
                status: "denied".into(),
                is_error: true,
                output: json!({"denied": true, "error": msg}),
                safe_error: Some(json!({"code": "invalid_path"})),
                effect_claim_id: None,
                duration_ms: 0,
                images: Vec::new(),
                park_run_status: None,
            };
        }
        let Some(content) = call.arguments.get("content").and_then(Value::as_str) else {
            return ToolCallOutcome {
                mcp_server: Some("sandbox".into()),
                canonical_tool_id: BUILTIN_FILE_WRITE.into(),
                effect_class: EffectClass::Write,
                status: "failed".into(),
                is_error: true,
                output: json!({"error": "missing string 'content' argument"}),
                safe_error: Some(json!({"code": "invalid_arguments"})),
                effect_claim_id: None,
                duration_ms: 0,
                images: Vec::new(),
                park_run_status: None,
            };
        };
        let profile = sandbox_profile_for_email(&ctx.user_email);
        match sandbox.put_bytes(&profile, rel_path, content.as_bytes()).await {
            Ok(meta) => ToolCallOutcome {
                mcp_server: Some("sandbox".into()),
                canonical_tool_id: BUILTIN_FILE_WRITE.into(),
                effect_class: EffectClass::Write,
                status: "succeeded".into(),
                is_error: false,
                output: json!({
                    "path": meta.path,
                    "relative_path": meta.relative_path,
                    "size": meta.size,
                    "sha256": meta.sha256,
                }),
                safe_error: None,
                effect_claim_id: None,
                duration_ms: started.elapsed().as_millis() as i32,
                images: Vec::new(),
                park_run_status: None,
            },
            Err(e) => {
                let w_secrets = self.all_secret_values(ctx).await;
                let w_refs: Vec<&str> = w_secrets.iter().map(String::as_str).collect();
                let safe_msg = redact_sensitive_text_with_secrets(&e.to_string(), &w_refs);
                ToolCallOutcome {
                    mcp_server: Some("sandbox".into()),
                    canonical_tool_id: BUILTIN_FILE_WRITE.into(),
                    effect_class: EffectClass::Write,
                    status: "failed".into(),
                    is_error: true,
                    output: json!({"error": safe_msg}),
                    safe_error: Some(json!({"code": "sandbox_write_error"})),
                    effect_claim_id: None,
                    duration_ms: started.elapsed().as_millis() as i32,
                    images: Vec::new(),
                    park_run_status: None,
                }
            }
        }
    }

    async fn execute_view_image(
        &self,
        ctx: &ToolExecutionContext,
        call: &ToolCallRequest,
    ) -> ToolCallOutcome {
        let started = Instant::now();
        let Some(sandbox) = &self.sandbox else {
            return fail_closed_sandbox(BUILTIN_VIEW_IMAGE, EffectClass::Read);
        };
        let Some(rel_path) = call.arguments.get("path").and_then(Value::as_str) else {
            return ToolCallOutcome {
                mcp_server: Some("sandbox".into()),
                canonical_tool_id: BUILTIN_VIEW_IMAGE.into(),
                effect_class: EffectClass::Read,
                status: "failed".into(),
                is_error: true,
                output: json!({"error": "missing string 'path' argument"}),
                images: Vec::new(),
                safe_error: Some(json!({"code": "invalid_arguments"})),
                effect_claim_id: None,
                duration_ms: 0,
                park_run_status: None,
            };
        };
        if let Err(msg) = validate_user_workspace_path(rel_path) {
            return ToolCallOutcome {
                mcp_server: Some("sandbox".into()),
                canonical_tool_id: BUILTIN_VIEW_IMAGE.into(),
                effect_class: EffectClass::Read,
                status: "denied".into(),
                is_error: true,
                output: json!({"denied": true, "error": msg}),
                images: Vec::new(),
                safe_error: Some(json!({"code": "invalid_path"})),
                effect_claim_id: None,
                duration_ms: 0,
                park_run_status: None,
            };
        }
        let detail = match call.arguments.get("detail") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => match validate_image_detail(s) {
                Ok(d) => Some(d),
                Err(msg) => {
                    return ToolCallOutcome {
                        mcp_server: Some("sandbox".into()),
                        canonical_tool_id: BUILTIN_VIEW_IMAGE.into(),
                        effect_class: EffectClass::Read,
                        status: "failed".into(),
                        is_error: true,
                        output: json!({"error": msg}),
                        images: Vec::new(),
                        safe_error: Some(json!({"code": "invalid_arguments"})),
                        effect_claim_id: None,
                        duration_ms: 0,
                        park_run_status: None,
                    };
                }
            },
            Some(_) => {
                return ToolCallOutcome {
                    mcp_server: Some("sandbox".into()),
                    canonical_tool_id: BUILTIN_VIEW_IMAGE.into(),
                    effect_class: EffectClass::Read,
                    status: "failed".into(),
                    is_error: true,
                    output: json!({"error": "'detail' must be one of 'auto', 'low', 'high', or 'original'"}),
                    images: Vec::new(),
                    safe_error: Some(json!({"code": "invalid_arguments"})),
                    effect_claim_id: None,
                    duration_ms: 0,
                    park_run_status: None,
                };
            }
        };

        let active_model = match ctx.authority {
            Authority::Executive | Authority::Admin => &self.config.roles.executive,
            Authority::Employee => &self.config.roles.employee,
        };
        let max_image_bytes = active_model.effective_max_inline_image_bytes(
            self.config.compaction.max_inline_image_bytes,
            self.config.compaction.max_request_body_bytes,
        );
        let profile = sandbox_profile_for_email(&ctx.user_email);
        // Bound RAM strictly to the active provider's per-image cap during streaming download.
        let mut writer = BoundedPreviewWriter::new(max_image_bytes);
        match sandbox
            .get_to_writer(&profile, rel_path, Box::pin(&mut writer))
            .await
        {
            Ok(meta) => {
                if writer.total_bytes > max_image_bytes as u64 {
                    return ToolCallOutcome {
                        mcp_server: Some("sandbox".into()),
                        canonical_tool_id: BUILTIN_VIEW_IMAGE.into(),
                        effect_class: EffectClass::Read,
                        status: "failed".into(),
                        is_error: true,
                        output: json!({
                            "error": format!(
                                "image '{}' is {} bytes, exceeding the {} byte inline limit for {}; resize or compress it in the sandbox and retry view_image",
                                meta.relative_path, writer.total_bytes, max_image_bytes, active_model.model
                            ),
                            "relative_path": meta.relative_path,
                            "size": writer.total_bytes,
                            "max_bytes": max_image_bytes,
                        }),
                        images: Vec::new(),
                        safe_error: Some(json!({"code": "image_too_large"})),
                        effect_claim_id: None,
                        duration_ms: started.elapsed().as_millis() as i32,
                        park_run_status: None,
                    };
                }
                match ImageContent::from_raw_bytes(
                    &writer.buf,
                    max_image_bytes,
                    detail.clone(),
                    Some(meta.relative_path.clone()),
                ) {
                    Ok(image) => {
                        let is_anim = image.is_animated.unwrap_or_else(|| {
                            petunia_types::is_animated_gif_base64(
                                &image.media_type,
                                &image.data_base64,
                            )
                        });
                        if let Err(msg) = active_model
                            .validate_tool_result_image_support(&image.media_type, is_anim)
                        {
                            return ToolCallOutcome {
                                mcp_server: Some("sandbox".into()),
                                canonical_tool_id: BUILTIN_VIEW_IMAGE.into(),
                                effect_class: EffectClass::Read,
                                status: "failed".into(),
                                is_error: true,
                                output: json!({
                                    "error": msg,
                                    "relative_path": meta.relative_path,
                                    "media_type": image.media_type,
                                    "model": active_model.model,
                                }),
                                images: Vec::new(),
                                safe_error: Some(json!({"code": "unsupported_model_image_format"})),
                                effect_claim_id: None,
                                duration_ms: started.elapsed().as_millis() as i32,
                                park_run_status: None,
                            };
                        }
                        if let (Some(w), Some(h)) = (image.width, image.height)
                            && let Err(msg) = active_model.validate_image_dimensions_with_detail(
                                w,
                                h,
                                image.detail.as_deref(),
                                1,
                            )
                        {
                            return ToolCallOutcome {
                                mcp_server: Some("sandbox".into()),
                                canonical_tool_id: BUILTIN_VIEW_IMAGE.into(),
                                effect_class: EffectClass::Read,
                                status: "failed".into(),
                                is_error: true,
                                output: json!({
                                    "error": msg,
                                    "relative_path": meta.relative_path,
                                    "width": w,
                                    "height": h,
                                    "model": active_model.model,
                                }),
                                images: Vec::new(),
                                safe_error: Some(json!({"code": "image_dimensions_exceeded"})),
                                effect_claim_id: None,
                                duration_ms: started.elapsed().as_millis() as i32,
                                park_run_status: None,
                            };
                        }
                        let media_type = image.media_type.clone();
                        ToolCallOutcome {
                            mcp_server: Some("sandbox".into()),
                            canonical_tool_id: BUILTIN_VIEW_IMAGE.into(),
                            effect_class: EffectClass::Read,
                            status: "succeeded".into(),
                            is_error: false,
                            output: json!({
                                "path": meta.path,
                                "relative_path": meta.relative_path,
                                "media_type": media_type,
                                "size": meta.size,
                                "sha256": meta.sha256,
                                "detail": detail.as_deref().unwrap_or("auto"),
                            }),
                            images: vec![image],
                            safe_error: None,
                            effect_claim_id: None,
                            duration_ms: started.elapsed().as_millis() as i32,
                            park_run_status: None,
                        }
                    }
                    Err(msg) => ToolCallOutcome {
                        mcp_server: Some("sandbox".into()),
                        canonical_tool_id: BUILTIN_VIEW_IMAGE.into(),
                        effect_class: EffectClass::Read,
                        status: "failed".into(),
                        is_error: true,
                        output: json!({
                            "error": msg,
                            "relative_path": meta.relative_path,
                            "size": meta.size,
                        }),
                        images: Vec::new(),
                        safe_error: Some(json!({"code": "unsupported_image_format"})),
                        effect_claim_id: None,
                        duration_ms: started.elapsed().as_millis() as i32,
                        park_run_status: None,
                    },
                }
            }
            Err(e) => {
                let locked_secrets = self.all_secret_values(ctx).await;
                let secret_refs: Vec<&str> = locked_secrets.iter().map(String::as_str).collect();
                let safe_msg = redact_sensitive_text_with_secrets(&e.to_string(), &secret_refs);
                ToolCallOutcome {
                    mcp_server: Some("sandbox".into()),
                    canonical_tool_id: BUILTIN_VIEW_IMAGE.into(),
                    effect_class: EffectClass::Read,
                    status: "failed".into(),
                    is_error: true,
                    output: json!({"error": safe_msg}),
                    images: Vec::new(),
                    safe_error: Some(json!({"code": "sandbox_read_error"})),
                    effect_claim_id: None,
                    duration_ms: started.elapsed().as_millis() as i32,
                    park_run_status: None,
                }
            }
        }
    }

    async fn execute_read_skill(
        &self,
        ctx: &ToolExecutionContext,
        call: &ToolCallRequest,
    ) -> ToolCallOutcome {
        let started = Instant::now();
        let Some(slug) = call.arguments.get("slug").and_then(Value::as_str) else {
            return ToolCallOutcome {
                mcp_server: None,
                canonical_tool_id: BUILTIN_READ_SKILL.into(),
                effect_class: EffectClass::Read,
                status: "failed".into(),
                is_error: true,
                output: json!({"error": "missing string 'slug' argument"}),
                safe_error: Some(json!({"code": "invalid_arguments"})),
                effect_claim_id: None,
                duration_ms: 0,
                images: Vec::new(),
                park_run_status: None,
            };
        };
        let scope = UserScope::new(&ctx.user_email, ctx.authority);
        match self
            .db
            .read_skill_for_user(&scope, Some(ctx.conversation_id), slug)
            .await
        {
            Ok(Some((found_slug, desc, body))) => ToolCallOutcome {
                mcp_server: None,
                canonical_tool_id: BUILTIN_READ_SKILL.into(),
                effect_class: EffectClass::Read,
                status: "succeeded".into(),
                is_error: false,
                output: json!({
                    "slug": found_slug,
                    "description": desc,
                    "body": wrap_untrusted_content(&format!("skill:{slug}"), "skill", &body),
                }),
                safe_error: None,
                effect_claim_id: None,
                duration_ms: started.elapsed().as_millis() as i32,
                images: Vec::new(),
                park_run_status: None,
            },
            Ok(None) => ToolCallOutcome {
                mcp_server: None,
                canonical_tool_id: BUILTIN_READ_SKILL.into(),
                effect_class: EffectClass::Read,
                status: "failed".into(),
                is_error: true,
                output: json!({"error": format!("skill '{slug}' not found or not authorized")}),
                safe_error: Some(json!({"code": "skill_not_found"})),
                effect_claim_id: None,
                duration_ms: started.elapsed().as_millis() as i32,
                images: Vec::new(),
                park_run_status: None,
            },
            Err(e) => ToolCallOutcome {
                mcp_server: None,
                canonical_tool_id: BUILTIN_READ_SKILL.into(),
                effect_class: EffectClass::Read,
                status: "failed".into(),
                is_error: true,
                output: json!({"error": format!("failed to load skill: {e}")}),
                safe_error: Some(json!({"code": "db_error"})),
                effect_claim_id: None,
                duration_ms: started.elapsed().as_millis() as i32,
                images: Vec::new(),
                park_run_status: None,
            },
        }
    }

    async fn execute_delegate_read(
        &self,
        ctx: &ToolExecutionContext,
        call: &ToolCallRequest,
        cancel: CancellationToken,
    ) -> ToolCallOutcome {
        let started = Instant::now();
        let Some(runner) = &self.subagents else {
            return ToolCallOutcome {
                mcp_server: None,
                canonical_tool_id: DELEGATE_READ_TOOL_NAME.into(),
                effect_class: EffectClass::Read,
                status: "denied".into(),
                is_error: true,
                output: json!({"denied": true, "reason": "nested delegate_read is forbidden"}),
                safe_error: Some(json!({"code": "subagent_nesting_forbidden"})),
                effect_claim_id: None,
                duration_ms: 0,
                images: Vec::new(),
                park_run_status: None,
            };
        };
        let Some(lease) = &ctx.lease else {
            return ToolCallOutcome {
                mcp_server: None,
                canonical_tool_id: DELEGATE_READ_TOOL_NAME.into(),
                effect_class: EffectClass::Read,
                status: "failed".into(),
                is_error: true,
                output: json!({"error": "missing active parent lease for delegate_read"}),
                safe_error: Some(json!({"code": "missing_parent_lease"})),
                effect_claim_id: None,
                duration_ms: 0,
                images: Vec::new(),
                park_run_status: None,
            };
        };
        let parsed: DelegateReadInput = match serde_json::from_value(call.arguments.clone()) {
            Ok(v) => v,
            Err(e) => {
                return ToolCallOutcome {
                    mcp_server: None,
                    canonical_tool_id: DELEGATE_READ_TOOL_NAME.into(),
                    effect_class: EffectClass::Read,
                    status: "failed".into(),
                    is_error: true,
                    output: json!({"error": format!("invalid delegate_read arguments: {e}")}),
                    safe_error: Some(json!({"code": "invalid_arguments"})),
                    effect_claim_id: None,
                    duration_ms: 0,
                    images: Vec::new(),
                    park_run_status: None,
                };
            }
        };

        match runner
            .run_fanout(ctx, lease, self.as_child_executor(), parsed, cancel)
            .await
        {
            Ok(out) => ToolCallOutcome {
                mcp_server: None,
                canonical_tool_id: DELEGATE_READ_TOOL_NAME.into(),
                effect_class: EffectClass::Read,
                status: "succeeded".into(),
                is_error: false,
                output: out,
                safe_error: None,
                effect_claim_id: None,
                duration_ms: started.elapsed().as_millis() as i32,
                images: Vec::new(),
                park_run_status: None,
            },
            Err(msg) => ToolCallOutcome {
                mcp_server: None,
                canonical_tool_id: DELEGATE_READ_TOOL_NAME.into(),
                effect_class: EffectClass::Read,
                status: "failed".into(),
                is_error: true,
                output: json!({"error": msg}),
                safe_error: Some(json!({"code": "delegate_read_rejected"})),
                effect_claim_id: None,
                duration_ms: started.elapsed().as_millis() as i32,
                images: Vec::new(),
                park_run_status: None,
            },
        }
    }

    async fn execute_mcp_tool(
        &self,
        ctx: &ToolExecutionContext,
        call: &ToolCallRequest,
        tool: RegisteredMcpTool,
        cancel: CancellationToken,
    ) -> ToolCallOutcome {
        let started = Instant::now();
        if ctx.authority.rank() < tool.min_authority.rank() {
            return ToolCallOutcome {
                mcp_server: Some(tool.pack_id),
                canonical_tool_id: tool.canonical_tool_id,
                effect_class: tool.effect_class,
                status: "denied".into(),
                is_error: true,
                output: json!({"denied": true, "reason": "insufficient user authority for MCP tool"}),
                safe_error: Some(json!({"code": "insufficient_authority"})),
                effect_claim_id: None,
                duration_ms: 0,
                images: Vec::new(),
                park_run_status: None,
            };
        }

        let mut locked_secrets = collect_locked_secret_values(&ctx.locked_arguments);
        let mcp_secrets = self.mcp.secret_values().await;
        self.db.register_redaction_secrets(mcp_secrets.iter().cloned());
        locked_secrets.extend(mcp_secrets);
        locked_secrets.extend(self.db.redaction_secrets());
        let secret_refs: Vec<&str> = locked_secrets.iter().map(String::as_str).collect();

        // 1. Read-only MCP tool: direct dispatch with principal-scoped read cache & coalescing.
        if tool.effect_class == EffectClass::Read {
            return match self
                .mcp
                .call_tool(
                    McpCallRequest {
                        external_name: call.external_name.clone(),
                        user_email: ctx.user_email.clone(),
                        arguments: call.arguments.clone(),
                        idempotency_key: None,
                        locked_arguments: ctx.locked_arguments.clone(),
                    },
                    cancel,
                )
                .await
            {
                Ok(res) => ToolCallOutcome {
                    mcp_server: Some(res.pack_id),
                    canonical_tool_id: res.canonical_tool_id,
                    effect_class: EffectClass::Read,
                    status: if res.is_error { "failed" } else { "succeeded" }.into(),
                    is_error: res.is_error,
                    output: sanitize_safe_output_with_secrets(&res.output, &secret_refs),
                    safe_error: res.is_error.then(|| {
                        json!({
                            "http_status": res.http_status,
                            "error": res.error_message.as_deref().map(|m| redact_sensitive_text_with_secrets(m, &secret_refs)),
                        })
                    }),
                    effect_claim_id: None,
                    duration_ms: started.elapsed().as_millis() as i32,
                    images: Vec::new(),
                    park_run_status: None,
                },
                Err(e) => {
                    let safe = redact_sensitive_text_with_secrets(&e.to_string(), &secret_refs);
                    ToolCallOutcome {
                        mcp_server: Some(tool.pack_id),
                        canonical_tool_id: tool.canonical_tool_id,
                        effect_class: EffectClass::Read,
                        status: "failed".into(),
                        is_error: true,
                        output: json!({"error": safe}),
                        safe_error: Some(json!({"code": "mcp_error"})),
                        effect_claim_id: None,
                        duration_ms: started.elapsed().as_millis() as i32,
                        images: Vec::new(),
                        park_run_status: None,
                    }
                }
            };
        }

        // 2. FinalReply MCP tool: MUST carry the `reserved_effect_claim_id` atomically acquired
        // under the run lock by `RunExecutor`; fail closed without touching MCP if absent!
        if tool.effect_class == EffectClass::FinalReply {
            let Some(claim_id) = ctx
                .reserved_effect_claim_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
            else {
                return ToolCallOutcome {
                    mcp_server: Some(tool.pack_id),
                    canonical_tool_id: tool.canonical_tool_id,
                    effect_class: EffectClass::FinalReply,
                    status: "denied".into(),
                    is_error: true,
                    output: json!({
                        "denied": true,
                        "error": "final_reply requires a pre-reserved effect_claim_id under the active run lock",
                    }),
                    safe_error: Some(json!({"code": "missing_final_reply_reservation"})),
                    effect_claim_id: None,
                    duration_ms: 0,
                    images: Vec::new(),
                    park_run_status: None,
                };
            };
            return match self
                .mcp
                .call_tool(
                    McpCallRequest {
                        external_name: call.external_name.clone(),
                        user_email: ctx.user_email.clone(),
                        arguments: call.arguments.clone(),
                        idempotency_key: Some(claim_id.clone()),
                        locked_arguments: ctx.locked_arguments.clone(),
                    },
                    cancel,
                )
                .await
            {
                Ok(res) => {
                    // Classify broker envelope, extract HTTP status & typed counts STRICTLY BEFORE
                    // redaction so short exact-secret bearers (e.g. `"status"`, `"http"`, `"count"`,
                    // `"unknown"`) can never hide a 409 conflict or corrupt JSON keys before settlement!
                    let envelope = classify_broker_envelope(&res.output);
                    let raw_mutations = extract_broker_mutation_count(&res.output);
                    let raw_outbound = extract_broker_outbound_count(&res.output);
                    let embedded_status = extract_embedded_http_status(&res.output);
                    let partial_batch = envelope == BrokerEnvelopeVerdict::AmbiguousOrPartial;
                    let envelope_failed = envelope == BrokerEnvelopeVerdict::UpstreamFailed;
                    let ambiguous = res.dispatch_outcome == DispatchOutcome::SentNoResponse
                        || (res.dispatch_outcome == DispatchOutcome::Responded && partial_batch);
                    let not_sent = res.dispatch_outcome == DispatchOutcome::NotSent;
                    let failed_cleanly = !ambiguous && (res.is_error || envelope_failed || not_sent);
                    let dispatch_tag = if partial_batch && res.dispatch_outcome == DispatchOutcome::Responded {
                        json!("partial_batch")
                    } else {
                        json!(res.dispatch_outcome)
                    };
                    let detected_status = match res.http_status {
                        Some(200) | None => embedded_status.or(res.http_status),
                        other => other,
                    };

                    if let Ok(mut meta_map) = self.final_reply_broker_meta.lock() {
                        meta_map.insert(
                            claim_id.clone(),
                            BrokerEnvelopeMeta {
                                verdict: envelope,
                                mutation_count: raw_mutations,
                                outbound_count: raw_outbound,
                                http_status: detected_status,
                                not_sent,
                                ambiguous,
                            },
                        );
                    }

                    let mut safe_out = sanitize_safe_output_with_secrets(&res.output, &secret_refs);
                    let receipts = extract_and_scrub_receipts(&mut safe_out);
                    if let Some(first_rcpt) = receipts.first()
                        && let Some(obj) = safe_out.as_object_mut()
                    {
                        obj.entry("receipt_id".to_string())
                            .or_insert_with(|| Value::String(first_rcpt.clone()));
                    }
                    ToolCallOutcome {
                        mcp_server: Some(res.pack_id),
                        canonical_tool_id: res.canonical_tool_id,
                        effect_class: EffectClass::FinalReply,
                        status: if ambiguous {
                            "reconciliation_required"
                        } else if failed_cleanly {
                            "failed"
                        } else {
                            "succeeded"
                        }
                        .into(),
                        is_error: ambiguous || failed_cleanly,
                        output: safe_out,
                        safe_error: (ambiguous || failed_cleanly).then(|| {
                            json!({
                                "dispatch_outcome": dispatch_tag,
                                "http_status": detected_status,
                            })
                        }),
                        effect_claim_id: Some(claim_id),
                        duration_ms: started.elapsed().as_millis() as i32,
                        images: Vec::new(),
                        park_run_status: ambiguous.then_some(RunStatus::ReconciliationRequired),
                    }
                }
                Err(e) => {
                    let safe = redact_sensitive_text_with_secrets(&e.to_string(), &secret_refs);
                    let not_sent = matches!(
                        e,
                        petunia_mcp::McpError::Cancelled
                            | petunia_mcp::McpError::MissingLockedArgument { .. }
                            | petunia_mcp::McpError::ToolNotFound(_)
                            | petunia_mcp::McpError::PackNotFound(_)
                    );
                    if let Ok(mut meta_map) = self.final_reply_broker_meta.lock() {
                        meta_map.insert(
                            claim_id.clone(),
                            BrokerEnvelopeMeta {
                                verdict: if not_sent {
                                    BrokerEnvelopeVerdict::UpstreamFailed
                                } else {
                                    BrokerEnvelopeVerdict::AmbiguousOrPartial
                                },
                                mutation_count: None,
                                outbound_count: None,
                                http_status: None,
                                not_sent,
                                ambiguous: !not_sent,
                            },
                        );
                    }
                    ToolCallOutcome {
                        mcp_server: Some(tool.pack_id),
                        canonical_tool_id: tool.canonical_tool_id,
                        effect_class: EffectClass::FinalReply,
                        status: if not_sent { "failed" } else { "reconciliation_required" }.into(),
                        is_error: true,
                        output: json!({"error": safe}),
                        safe_error: Some(json!({
                            "code": if not_sent { "mcp_final_reply_not_sent" } else { "mcp_final_reply_ambiguous" },
                            "dispatch_outcome": if not_sent { "not_sent" } else { "sent_no_response" },
                        })),
                        effect_claim_id: Some(claim_id),
                        duration_ms: started.elapsed().as_millis() as i32,
                        images: Vec::new(),
                        park_run_status: (!not_sent).then_some(RunStatus::ReconciliationRequired),
                    }
                }
            };
        }

        // 3. Write / Irreversible MCP tool: Full Hybrid Claim-Before-Write state machine!
        let Some(lease) = &ctx.lease else {
            return ToolCallOutcome {
                mcp_server: Some(tool.pack_id),
                canonical_tool_id: tool.canonical_tool_id,
                effect_class: tool.effect_class,
                status: "failed".into(),
                is_error: true,
                output: json!({"error": "missing active run lease for mutating tool"}),
                safe_error: Some(json!({"code": "missing_lease"})),
                effect_claim_id: None,
                duration_ms: 0,
                images: Vec::new(),
                park_run_status: None,
            };
        };

        // Strip server-locked keys BEFORE hashing `arguments_sha256` & `effect_key` so
        // model-authored forged keys cannot mint distinct claims for identical upstream operations!
        let effective_args =
            strip_locked_arguments_from_value(&call.arguments, &tool.locked_argument_keys);
        let args_sha = canonical_json_sha256(&effective_args);
        let effect_key = format!("op:{}:{}", tool.canonical_tool_id, args_sha);

        let decision = match self
            .db
            .prepare_write_claim_fenced(
                lease,
                PrepareWriteClaimInput {
                    effect_key: &effect_key,
                    canonical_tool_id: &tool.canonical_tool_id,
                    arguments_sha256: &args_sha,
                    effect_class: tool.effect_class,
                    ownership_mode: tool.ownership_mode,
                    guard_key: tool.guard_key.as_deref(),
                    daily_limit_units: tool.daily_limit_units,
                    mutation_units: tool.mutation_units,
                    confirmation_ttl_seconds: tool.confirmation_ttl_seconds,
                    confirmed_tokens: &ctx.confirmed_tokens,
                },
            )
            .await
        {
            Ok(d) => d,
            Err(e) => {
                let safe = redact_sensitive_text_with_secrets(&e.to_string(), &secret_refs);
                return ToolCallOutcome {
                    mcp_server: Some(tool.pack_id),
                    canonical_tool_id: tool.canonical_tool_id,
                    effect_class: tool.effect_class,
                    status: "failed".into(),
                    is_error: true,
                    output: json!({"error": safe}),
                    safe_error: Some(json!({"code": "claim_prepare_error"})),
                    effect_claim_id: None,
                    duration_ms: started.elapsed().as_millis() as i32,
                    images: Vec::new(),
                    park_run_status: None,
                };
            }
        };

        match decision {
            WriteClaimDecision::AlreadyCompleted {
                effect_claim_id,
                safe_output,
                external_receipt_id,
            } => {
                let mut out = sanitize_safe_output_with_secrets(
                    &safe_output.unwrap_or_else(|| {
                        json!({
                            "deduplicated": true,
                            "effect_claim_id": effect_claim_id,
                            "receipt_id": external_receipt_id,
                        })
                    }),
                    &secret_refs,
                );
                if let Some(ref rcpt) = external_receipt_id
                    && let Some(obj) = out.as_object_mut()
                {
                    obj.insert("receipt_id".to_string(), Value::String(rcpt.clone()));
                }
                ToolCallOutcome {
                    mcp_server: Some(tool.pack_id),
                    canonical_tool_id: tool.canonical_tool_id,
                    effect_class: tool.effect_class,
                    status: "succeeded".into(),
                    is_error: false,
                    output: out,
                    safe_error: None,
                    effect_claim_id: Some(effect_claim_id),
                    duration_ms: started.elapsed().as_millis() as i32,
                    images: Vec::new(),
                    park_run_status: None,
                }
            }
            WriteClaimDecision::NeedsConfirmation {
                effect_claim_id,
                challenge,
            } => ToolCallOutcome {
                mcp_server: Some(tool.pack_id),
                canonical_tool_id: tool.canonical_tool_id,
                effect_class: tool.effect_class,
                status: "waiting_confirmation".into(),
                is_error: false,
                output: json!({
                    "waiting_confirmation": true,
                    "effect_claim_id": effect_claim_id,
                    "instruction": format!("Ask the user to confirm by replying: CONFIRM {}", challenge.token),
                    "confirmation_token": challenge.token,
                    "expires_at_unix": challenge.expires_at_unix,
                }),
                safe_error: None,
                effect_claim_id: Some(effect_claim_id),
                duration_ms: started.elapsed().as_millis() as i32,
                images: Vec::new(),
                park_run_status: Some(RunStatus::WaitingConfirmation),
            },
            WriteClaimDecision::ReconciliationRequired {
                effect_claim_id,
                reason,
            } => ToolCallOutcome {
                mcp_server: Some(tool.pack_id),
                canonical_tool_id: tool.canonical_tool_id,
                effect_class: tool.effect_class,
                status: "reconciliation_required".into(),
                is_error: true,
                output: json!({
                    "reconciliation_required": true,
                    "effect_claim_id": effect_claim_id,
                    "reason": reason,
                }),
                safe_error: Some(json!({"code": "reconciliation_required", "reason": reason})),
                effect_claim_id: Some(effect_claim_id),
                duration_ms: started.elapsed().as_millis() as i32,
                images: Vec::new(),
                park_run_status: Some(RunStatus::ReconciliationRequired),
            },
            WriteClaimDecision::ActionMismatch { effect_claim_id } => ToolCallOutcome {
                mcp_server: Some(tool.pack_id),
                canonical_tool_id: tool.canonical_tool_id,
                effect_class: tool.effect_class,
                status: "denied".into(),
                is_error: true,
                output: json!({"denied": true, "reason": "pending claim targets different arguments"}),
                safe_error: Some(json!({"code": "claim_action_mismatch"})),
                effect_claim_id: Some(effect_claim_id),
                duration_ms: started.elapsed().as_millis() as i32,
                images: Vec::new(),
                park_run_status: None,
            },
            WriteClaimDecision::GuardSuspended { guard_key, reason } => ToolCallOutcome {
                mcp_server: Some(tool.pack_id),
                canonical_tool_id: tool.canonical_tool_id,
                effect_class: tool.effect_class,
                status: "denied".into(),
                is_error: true,
                output: json!({
                    "denied": true,
                    "code": "credential_lane_suspended",
                    "guard_key": guard_key,
                    "reason": reason,
                }),
                safe_error: Some(json!({"code": "credential_lane_suspended", "guard_key": guard_key})),
                effect_claim_id: None,
                duration_ms: started.elapsed().as_millis() as i32,
                images: Vec::new(),
                park_run_status: None,
            },
            WriteClaimDecision::GuardOpen { guard_key } => ToolCallOutcome {
                mcp_server: Some(tool.pack_id),
                canonical_tool_id: tool.canonical_tool_id,
                effect_class: tool.effect_class,
                status: "denied".into(),
                is_error: true,
                output: json!({
                    "denied": true,
                    "code": "credential_lane_open",
                    "guard_key": guard_key,
                }),
                safe_error: Some(json!({"code": "credential_lane_open", "guard_key": guard_key})),
                effect_claim_id: None,
                duration_ms: started.elapsed().as_millis() as i32,
                images: Vec::new(),
                park_run_status: None,
            },
            WriteClaimDecision::DailyCapExceeded {
                guard_key,
                limit,
                used,
            } => ToolCallOutcome {
                mcp_server: Some(tool.pack_id),
                canonical_tool_id: tool.canonical_tool_id,
                effect_class: tool.effect_class,
                status: "denied".into(),
                is_error: true,
                output: json!({
                    "denied": true,
                    "code": "daily_mutation_cap_exceeded",
                    "guard_key": guard_key,
                    "limit": limit,
                    "used": used,
                }),
                safe_error: Some(json!({"code": "daily_mutation_cap_exceeded", "guard_key": guard_key})),
                effect_claim_id: None,
                duration_ms: started.elapsed().as_millis() as i32,
                images: Vec::new(),
                park_run_status: None,
            },
            WriteClaimDecision::Dispatched {
                effect_claim_id,
                attempt_no,
                reserved_units,
            } => {
                let call_res = self
                    .mcp
                    .call_tool(
                        McpCallRequest {
                            external_name: call.external_name.clone(),
                            user_email: ctx.user_email.clone(),
                            arguments: call.arguments.clone(),
                            idempotency_key: Some(effect_claim_id.clone()),
                            locked_arguments: ctx.locked_arguments.clone(),
                        },
                        cancel,
                    )
                    .await;

                let (
                    attempt_outcome,
                    mut safe_out,
                    safe_err,
                    http_status,
                    is_err,
                    park_status,
                    actual_mutations,
                    outbound_count,
                ) = match call_res {
                    Ok(res) => {
                        // Classify envelope, extract HTTP status & typed counts STRICTLY BEFORE redaction!
                        let envelope = classify_broker_envelope(&res.output);
                        let raw_mutations = extract_broker_mutation_count(&res.output);
                        let raw_outbound = extract_broker_outbound_count(&res.output);
                        let embedded_status = extract_embedded_http_status(&res.output);

                        let mut cleaned =
                            sanitize_safe_output_with_secrets(&res.output, &secret_refs);
                        let partial_batch = envelope == BrokerEnvelopeVerdict::AmbiguousOrPartial;
                        let envelope_failed = envelope == BrokerEnvelopeVerdict::UpstreamFailed;
                        match res.dispatch_outcome {
                            DispatchOutcome::NotSent => (
                                ClaimAttemptOutcome::NotSent,
                                cleaned,
                                Some(json!({"code": "not_sent_retryable"})),
                                None,
                                true,
                                None,
                                None,
                                None,
                            ),
                            DispatchOutcome::SentNoResponse => (
                                ClaimAttemptOutcome::SentNoResponse,
                                cleaned,
                                Some(json!({"code": "sent_no_response"})),
                                None,
                                true,
                                Some(RunStatus::ReconciliationRequired),
                                raw_mutations,
                                raw_outbound,
                            ),
                            DispatchOutcome::Responded if partial_batch => (
                                ClaimAttemptOutcome::PartialBatch,
                                cleaned,
                                Some(json!({"code": "partial_batch_mutation"})),
                                res.http_status,
                                true,
                                Some(RunStatus::ReconciliationRequired),
                                raw_mutations,
                                raw_outbound,
                            ),
                            DispatchOutcome::Responded if !res.is_error && !envelope_failed => (
                                ClaimAttemptOutcome::RespondedSuccess,
                                cleaned,
                                None,
                                res.http_status,
                                false,
                                None,
                                raw_mutations,
                                raw_outbound,
                            ),
                            DispatchOutcome::Responded => {
                                let detected_status = match res.http_status {
                                    Some(200) | None => embedded_status.or(res.http_status),
                                    other => other,
                                };
                                let err_json = json!({
                                    "code": "upstream_error",
                                    "http_status": detected_status,
                                });
                                // Scrub any rejected receipt_id inside error outputs too.
                                let _ = extract_and_scrub_receipts(&mut cleaned);
                                (
                                    ClaimAttemptOutcome::RespondedError {
                                        http_status: detected_status,
                                    },
                                    cleaned,
                                    Some(err_json),
                                    detected_status,
                                    true,
                                    None,
                                    raw_mutations,
                                    raw_outbound,
                                )
                            }
                        }
                    }
                    Err(e) => {
                        let safe = redact_sensitive_text_with_secrets(&e.to_string(), &secret_refs);
                        let outcome = if matches!(
                            e,
                            petunia_mcp::McpError::Cancelled
                                | petunia_mcp::McpError::MissingLockedArgument { .. }
                                | petunia_mcp::McpError::ToolNotFound(_)
                                | petunia_mcp::McpError::PackNotFound(_)
                        ) {
                            ClaimAttemptOutcome::NotSent
                        } else {
                            ClaimAttemptOutcome::SentNoResponse
                        };
                        let park = (outcome == ClaimAttemptOutcome::SentNoResponse)
                            .then_some(RunStatus::ReconciliationRequired);
                        (
                            outcome,
                            json!({"error": safe}),
                            Some(json!({"code": "mcp_transport_error"})),
                            None,
                            true,
                            park,
                            None,
                            None,
                        )
                    }
                };

                let receipts = extract_and_scrub_receipts(&mut safe_out);

                let guard_key_for_finalize = if tool.ownership_mode == OwnershipMode::Engine {
                    tool.guard_key.as_deref()
                } else {
                    None
                };

                if let Err(db_err) = self
                    .db
                    .finalize_write_claim_fenced(
                        lease,
                        FinalizeWriteClaimInput {
                            effect_claim_id: &effect_claim_id,
                            attempt_no,
                            outcome: attempt_outcome,
                            guard_key: guard_key_for_finalize,
                            reserved_units,
                            actual_mutation_units: actual_mutations,
                            outbound_message_count: outbound_count,
                            conflict_suspend_threshold: tool.conflict_suspend_threshold,
                            conflict_window_seconds: tool.conflict_window_seconds,
                            provider_request_id: None,
                            receipt_ids: &receipts,
                            safe_output: Some(&safe_out),
                            safe_error: safe_err.as_ref(),
                        },
                    )
                    .await
                {
                    let safe_db = redact_sensitive_text_with_secrets(&db_err.to_string(), &secret_refs);
                    return ToolCallOutcome {
                        mcp_server: Some(tool.pack_id),
                        canonical_tool_id: tool.canonical_tool_id,
                        effect_class: tool.effect_class,
                        status: "reconciliation_required".into(),
                        is_error: true,
                        output: json!({"error": safe_db}),
                        safe_error: Some(json!({"code": "claim_finalize_failed"})),
                        effect_claim_id: Some(effect_claim_id),
                        duration_ms: started.elapsed().as_millis() as i32,
                        images: Vec::new(),
                        park_run_status: Some(RunStatus::ReconciliationRequired),
                    };
                }

                let status_str = match attempt_outcome {
                    ClaimAttemptOutcome::RespondedSuccess => "succeeded",
                    ClaimAttemptOutcome::SentNoResponse | ClaimAttemptOutcome::PartialBatch => {
                        "reconciliation_required"
                    }
                    ClaimAttemptOutcome::NotSent | ClaimAttemptOutcome::RespondedError { .. } => {
                        "failed"
                    }
                };
                let _ = http_status;
                ToolCallOutcome {
                    mcp_server: Some(tool.pack_id),
                    canonical_tool_id: tool.canonical_tool_id,
                    effect_class: tool.effect_class,
                    status: status_str.into(),
                    is_error: is_err,
                    output: safe_out,
                    safe_error: safe_err,
                    effect_claim_id: Some(effect_claim_id),
                    duration_ms: started.elapsed().as_millis() as i32,
                    images: Vec::new(),
                    park_run_status: park_status,
                }
            }
        }
    }
}

#[async_trait]
impl ToolExecutor for CompositeToolExecutor {
    async fn list_tools(&self, authority: Authority) -> Vec<ToolDefinition> {
        let mut tools = Vec::new();
        if self.sandbox.is_some() {
            tools.push(ToolDefinition {
                name: BUILTIN_SHELL_EXEC.into(),
                description: "Execute a bash command inside the user's isolated chroot workspace."
                    .into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "command": { "type": "string" },
                        "timeout_seconds": { "type": "integer", "minimum": 1 }
                    },
                    "required": ["command"]
                }),
            });
            tools.push(ToolDefinition {
                name: BUILTIN_FILE_READ.into(),
                description: "Read a file from the user's isolated workspace by relative path."
                    .into(),
                input_schema: json!({
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"]
                }),
            });
            tools.push(ToolDefinition {
                name: BUILTIN_FILE_LIST.into(),
                description: "List files inside the user's isolated workspace.".into(),
                input_schema: json!({
                    "type": "object",
                    "properties": { "subdir": { "type": "string" } }
                }),
            });
            tools.push(ToolDefinition {
                name: BUILTIN_FILE_WRITE.into(),
                description: "Write a new immutable file inside the user's isolated workspace."
                    .into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "content": { "type": "string" }
                    },
                    "required": ["path", "content"]
                }),
            });
            tools.push(ToolDefinition {
                name: BUILTIN_VIEW_IMAGE.into(),
                description: "Inspect an image file (PNG, JPEG, WebP, or GIF) from the user's \
                     isolated workspace so you can examine photos, maps, diagrams, or rendered PDF pages directly."
                    .into(),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "detail": {
                            "type": "string",
                            "enum": ["auto", "low", "high", "original"]
                        }
                    },
                    "required": ["path"]
                }),
            });
        }

        tools.push(ToolDefinition {
            name: BUILTIN_READ_SKILL.into(),
            description: "Load the full markdown body of an authorized company or private user skill by slug.".into(),
            input_schema: json!({
                "type": "object",
                "properties": { "slug": { "type": "string" } },
                "required": ["slug"]
            }),
        });

        if self.subagents.is_some() && self.config.subagents.enabled {
            tools.push(delegate_read_tool_definition(
                self.config.subagents.max_children,
                self.config.subagents.max_turns,
            ));
        }

        for mcp_tool in self.mcp.list_tools_for_authority(authority).await {
            tools.push(mcp_tool.to_tool_definition());
        }

        tools.sort_by(|a, b| a.name.cmp(&b.name));
        tools
    }

    async fn classify_tool(&self, external_name: &str) -> (String, EffectClass) {
        match external_name {
            BUILTIN_SHELL_EXEC => (BUILTIN_SHELL_EXEC.into(), EffectClass::Write),
            BUILTIN_FILE_WRITE => (BUILTIN_FILE_WRITE.into(), EffectClass::Write),
            BUILTIN_FILE_READ => (BUILTIN_FILE_READ.into(), EffectClass::Read),
            BUILTIN_FILE_LIST => (BUILTIN_FILE_LIST.into(), EffectClass::Read),
            BUILTIN_VIEW_IMAGE => (BUILTIN_VIEW_IMAGE.into(), EffectClass::Read),
            BUILTIN_READ_SKILL => (BUILTIN_READ_SKILL.into(), EffectClass::Read),
            DELEGATE_READ_TOOL_NAME => (DELEGATE_READ_TOOL_NAME.into(), EffectClass::Read),
            other => match self.mcp.get_tool(other).await {
                Some(t) => (t.canonical_tool_id, t.effect_class),
                None => (other.to_string(), EffectClass::Write),
            },
        }
    }

    async fn tool_guard_info(&self, external_name: &str) -> Option<ToolGuardInfo> {
        self.mcp.get_tool(external_name).await.map(|t| ToolGuardInfo {
            ownership_mode: t.ownership_mode,
            guard_key: t.guard_key,
            daily_limit_units: t.daily_limit_units,
            mutation_units: t.mutation_units,
            conflict_suspend_threshold: t.conflict_suspend_threshold,
            conflict_window_seconds: t.conflict_window_seconds,
            locked_argument_keys: t.locked_argument_keys,
        })
    }

    async fn execute_tool(
        &self,
        ctx: &ToolExecutionContext,
        call: &ToolCallRequest,
        cancel: CancellationToken,
    ) -> ToolCallOutcome {
        match call.external_name.as_str() {
            BUILTIN_SHELL_EXEC => self.execute_sandbox_shell(ctx, call, cancel).await,
            BUILTIN_FILE_READ => self.execute_file_read(ctx, call).await,
            BUILTIN_FILE_LIST => self.execute_file_list(ctx, call, cancel).await,
            BUILTIN_FILE_WRITE => self.execute_file_write(ctx, call).await,
            BUILTIN_VIEW_IMAGE => self.execute_view_image(ctx, call).await,
            BUILTIN_READ_SKILL => self.execute_read_skill(ctx, call).await,
            DELEGATE_READ_TOOL_NAME => self.execute_delegate_read(ctx, call, cancel).await,
            other => match self.mcp.get_tool(other).await {
                Some(tool) => self.execute_mcp_tool(ctx, call, tool, cancel).await,
                None => ToolCallOutcome {
                    mcp_server: None,
                    canonical_tool_id: other.to_string(),
                    effect_class: EffectClass::Write,
                    status: "denied".into(),
                    is_error: true,
                    output: json!({"error": "unknown tool", "tool": other}),
                    safe_error: Some(json!({"code": "unknown_tool"})),
                    effect_claim_id: None,
                    duration_ms: 0,
                    images: Vec::new(),
                    park_run_status: None,
                },
            },
        }
    }

    async fn redaction_secrets(&self) -> Vec<String> {
        let mut secrets = self.mcp.secret_values().await;
        self.db.register_redaction_secrets(secrets.iter().cloned());
        secrets.extend(self.db.redaction_secrets());
        secrets
    }

    fn take_final_reply_broker_meta(&self, claim_id: &str) -> Option<BrokerEnvelopeMeta> {
        self.final_reply_broker_meta
            .lock()
            .ok()
            .and_then(|mut map| map.remove(claim_id))
    }

    async fn offload_large_output(
        &self,
        ctx: &ToolExecutionContext,
        _tool_call_id: &str,
        bytes: &[u8],
        sha256: &str,
    ) -> Option<String> {
        let sandbox = self.sandbox.as_ref()?;
        let profile = sandbox_profile_for_email(&ctx.user_email);
        let rel = format!("outputs/offload_{}.txt", &sha256[..sha256.len().min(20)]);
        match sandbox.put_bytes(&profile, &rel, bytes).await {
            Ok(meta) => Some(meta.path),
            Err(_) => None,
        }
    }
}

fn fail_closed_sandbox(tool: &str, eff: EffectClass) -> ToolCallOutcome {
    ToolCallOutcome {
        mcp_server: Some("sandbox".into()),
        canonical_tool_id: tool.to_string(),
        effect_class: eff,
        status: "failed".into(),
        is_error: true,
        output: json!({
            "error": "sandbox backend is not configured or unavailable (fail-closed; zero host fallback)",
            "code": "sandbox_unavailable",
        }),
        safe_error: Some(json!({"code": "sandbox_unavailable"})),
        effect_claim_id: None,
        duration_ms: 0,
        images: Vec::new(),
        park_run_status: None,
    }
}

/// Parses a non-negative integer JSON count safely without allowing top-level `null` to mask
/// nested counts or allowing large integers to wrap negative/zero via `i64 as i32`.
pub fn parse_nonneg_i32_json(val: Option<&Value>) -> Option<i32> {
    let n = val?.as_number()?;
    if let Some(u) = n.as_u64() {
        Some(i32::try_from(u).unwrap_or(i32::MAX))
    } else if let Some(i) = n.as_i64() {
        (i >= 0).then(|| i32::try_from(i).unwrap_or(i32::MAX))
    } else {
        None
    }
}

pub fn extract_broker_mutation_count(safe_out: &Value) -> Option<i32> {
    parse_nonneg_i32_json(safe_out.get("provider_mutation_count"))
        .or_else(|| {
            parse_nonneg_i32_json(
                safe_out
                    .get("work_outcome")
                    .and_then(|w| w.get("provider_mutation_count")),
            )
        })
        .or_else(|| {
            parse_nonneg_i32_json(
                safe_out
                    .get("work_outcome")
                    .and_then(|w| w.get("mutation_count")),
            )
        })
}

pub fn extract_broker_outbound_count(safe_out: &Value) -> Option<i32> {
    parse_nonneg_i32_json(safe_out.get("outbound_message_count"))
        .or_else(|| {
            parse_nonneg_i32_json(
                safe_out
                    .get("delivery")
                    .and_then(|d| d.get("outbound_message_count")),
            )
        })
        .or_else(|| {
            matches!(
                safe_out
                    .get("delivery")
                    .and_then(|d| d.get("status"))
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_ascii_lowercase())
                    .as_deref(),
                Some("delivered" | "sent")
            )
            .then_some(1)
        })
}

/// Extracts an embedded HTTP error status (`400..=599`) from top-level or nested broker
/// envelope fields strictly BEFORE secret redaction runs.
pub fn extract_embedded_http_status(raw: &Value) -> Option<u16> {
    let parse_code = |v: Option<&Value>| -> Option<u16> {
        let v = v?;
        let n = v
            .as_u64()
            .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))?;
        let code = u16::try_from(n).ok()?;
        (400..=599).contains(&code).then_some(code)
    };
    parse_code(raw.get("http_status"))
        .or_else(|| parse_code(raw.get("work_outcome").and_then(|w| w.get("http_status"))))
        .or_else(|| parse_code(raw.get("delivery").and_then(|d| d.get("http_status"))))
}

/// Classifies structured smart-broker (`broker_passthrough`) envelopes so failed or unknown
/// nested delivery/work outcomes (or embedded 4xx/5xx `http_status`) NEVER masquerade as
/// `RespondedSuccess`.
pub fn classify_broker_envelope(safe_out: &Value) -> BrokerEnvelopeVerdict {
    let norm = |opt: Option<&Value>| -> Option<String> {
        opt.and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
    };
    let work_status = norm(safe_out.get("work_outcome").and_then(|w| w.get("status")));
    let deliv_status = norm(safe_out.get("delivery").and_then(|d| d.get("status")));
    let top_status = norm(safe_out.get("status"));

    let is_ambig = |s: &Option<String>| {
        matches!(
            s.as_deref(),
            Some("partial" | "reconciliation_required" | "ambiguous" | "unknown" | "pending" | "in_progress")
        )
    };
    let is_failed = |s: &Option<String>| {
        matches!(
            s.as_deref(),
            Some("failed" | "error" | "rejected" | "denied" | "cancelled" | "canceled" | "not_executed")
        )
    };
    let is_mutated = |s: &Option<String>| {
        matches!(
            s.as_deref(),
            Some("completed" | "succeeded" | "success" | "delivered" | "sent")
        )
    };

    if safe_out
        .get("partial_failure")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || is_ambig(&work_status)
        || is_ambig(&deliv_status)
        || is_ambig(&top_status)
    {
        return BrokerEnvelopeVerdict::AmbiguousOrPartial;
    }

    let any_failed = is_failed(&work_status)
        || is_failed(&deliv_status)
        || is_failed(&top_status)
        || safe_out.get("ok").and_then(Value::as_bool) == Some(false)
        || extract_embedded_http_status(safe_out).is_some();
    if any_failed {
        let partial_effect = is_mutated(&work_status)
            || is_mutated(&deliv_status)
            || extract_broker_mutation_count(safe_out).unwrap_or(0) > 0
            || extract_broker_outbound_count(safe_out).unwrap_or(0) > 0;
        return if partial_effect {
            BrokerEnvelopeVerdict::AmbiguousOrPartial
        } else {
            BrokerEnvelopeVerdict::UpstreamFailed
        };
    }

    BrokerEnvelopeVerdict::Ok
}

/// Extracts and validates upstream receipt IDs from either direct engine responses or
/// `broker_passthrough` envelopes (`receipt_id`, `delivery.delivery_id`, `delivery.message_id`,
/// `work_outcome.receipt_ids`), scrubbing any invalid/secret-bearing receipt field in place while
/// preserving benign JSON `null` optional fields.
pub fn extract_and_scrub_receipts(safe_out: &mut Value) -> Vec<String> {
    let mut receipts = Vec::new();
    let mut push_checked = |raw: &str| -> bool {
        if let Some(clean) = sanitize_receipt_id(raw) {
            if !receipts.contains(&clean) {
                receipts.push(clean);
            }
            true
        } else {
            false
        }
    };

    if let Some(obj) = safe_out.as_object_mut() {
        for key in [
            "receipt_id",
            "delivery_id",
            "provider_delivery_id",
            "message_id",
            "workflow_run_id",
            "correlation_id",
        ] {
            if let Some(val) = obj.get(key) {
                if val.is_null() {
                    continue;
                }
                let ok = val.as_str().is_some_and(&mut push_checked);
                if !ok {
                    obj.insert(key.to_string(), json!("[REDACTED_INVALID_RECEIPT]"));
                }
            }
        }
        if let Some(del) = obj.get_mut("delivery").and_then(Value::as_object_mut) {
            for key in [
                "receipt_id",
                "delivery_id",
                "provider_delivery_id",
                "message_id",
                "workflow_run_id",
            ] {
                if let Some(val) = del.get(key) {
                    if val.is_null() {
                        continue;
                    }
                    let ok = val.as_str().is_some_and(&mut push_checked);
                    if !ok {
                        del.insert(key.to_string(), json!("[REDACTED_INVALID_RECEIPT]"));
                    }
                }
            }
        }
        if let Some(wo) = obj.get_mut("work_outcome").and_then(Value::as_object_mut) {
            if let Some(val) = wo.get("receipt_id")
                && !val.is_null()
            {
                let ok = val.as_str().is_some_and(&mut push_checked);
                if !ok {
                    wo.insert("receipt_id".to_string(), json!("[REDACTED_INVALID_RECEIPT]"));
                }
            }
            if let Some(val) = wo.get_mut("receipt_ids") {
                if val.is_null() {
                    // Benign unset optional array.
                } else if let Some(arr) = val.as_array_mut() {
                    for item in arr.iter_mut() {
                        let ok = item.as_str().is_some_and(&mut push_checked);
                        if !ok {
                            *item = json!("[REDACTED_INVALID_RECEIPT]");
                        }
                    }
                } else {
                    // Non-array `receipt_ids` (e.g. secret string/object) must fail closed!
                    *val = json!("[REDACTED_INVALID_RECEIPT]");
                }
            }
        }
    }

    receipts
}
