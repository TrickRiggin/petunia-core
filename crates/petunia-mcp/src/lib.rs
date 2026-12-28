// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod cache;
pub mod client;
pub mod naming;

pub use cache::{CacheLookup, CachedReadValue, ReadCache, ReadCacheKey};
pub use client::{HttpBoundaryTrace, PetuniaHttpMcpClient, INTERNAL_META_IDEMPOTENCY_KEY};
pub use naming::{
    compute_catalog_pin_hash, external_tool_name, strip_locked_arguments_from_schema,
};

use petunia_types::{
    canonical_json_sha256, Authority, EffectClass, McpPackConfig, OwnershipMode, ToolDefinition,
};
use rmcp::model::{
    CallToolRequestParams, CallToolResult, MetaObject, ProtocolVersion, RequestMetaObject, Tool,
};
use rmcp::service::{ClientLifecycleMode, ClientServiceExt, RunningService};
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::RoleClient;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

#[derive(Debug, Error)]
pub enum McpError {
    #[error("MCP pack '{0}' not found")]
    PackNotFound(String),
    #[error("MCP tool '{0}' not found")]
    ToolNotFound(String),
    #[error("MCP connection/init failed for pack '{pack}': {message}")]
    Connect { pack: String, message: String },
    #[error("MCP call timed out after {timeout_secs}s")]
    Timeout { timeout_secs: u64 },
    #[error("MCP call cancelled")]
    Cancelled,
    #[error("MCP transport error: {0}")]
    Transport(String),
}

/// Classification of whether an upstream MCP call crossed the provider network boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DispatchOutcome {
    /// Failed before establishing TCP connection / sending bytes (safe to retry).
    NotSent,
    /// Upstream returned an HTTP or JSON-RPC response (check `is_error` / `http_status`).
    Responded,
    /// Timeout, connection drop, or SSE abort after dispatch started (MUST reconcile, never auto-replay).
    SentNoResponse,
}

#[derive(Debug, Clone)]
pub struct RegisteredMcpTool {
    pub pack_id: String,
    pub upstream_name: String,
    pub canonical_tool_id: String,
    pub external_name: String,
    pub description: String,
    pub model_input_schema: Value,
    pub schema_hash: String,
    pub effect_class: EffectClass,
    pub min_authority: Authority,
    pub ownership_mode: OwnershipMode,
    pub guard_key: Option<String>,
    pub daily_limit_units: Option<i32>,
    pub conflict_suspend_threshold: u32,
    pub conflict_window_seconds: u64,
    pub mutation_units: i32,
    pub read_cache_ttl_seconds: u64,
    pub confirmation_ttl_seconds: u64,
    pub locked_argument_keys: Vec<String>,
}

impl RegisteredMcpTool {
    pub fn to_tool_definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.external_name.clone(),
            description: self.description.clone(),
            input_schema: self.model_input_schema.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct McpCallRequest {
    pub external_name: String,
    pub user_email: String,
    pub arguments: Value,
    /// Stable logical `Idempotency-Key` (`effect_claim_id`) attached as HTTP header.
    pub idempotency_key: Option<String>,
    /// Server-side locked arguments (e.g., `context_handle`) injected unconditionally,
    /// overwriting any same-named key in `arguments`.
    pub locked_arguments: HashMap<String, Value>,
}

#[derive(Debug, Clone)]
pub struct McpCallOutcome {
    pub pack_id: String,
    pub canonical_tool_id: String,
    pub dispatch_outcome: DispatchOutcome,
    pub is_error: bool,
    pub http_status: Option<u16>,
    pub output: Value,
    pub error_message: Option<String>,
    pub from_cache: bool,
}

struct ConnectedPack {
    config: McpPackConfig,
    http_client: PetuniaHttpMcpClient,
    service: RunningService<RoleClient, ()>,
    catalog_pin_hash: String,
}

/// Multi-MCP client registry (`SPEC.md` §7.2):
/// - Connects to Streamable HTTP packs via `rmcp 3.17.1` (`ClientLifecycleMode::Auto`).
/// - Enforces mandatory outer `tokio::time::timeout` on every RPC (mitigating `rmcp #1680`).
/// - Strips accidental `"Bearer "` prefix from raw tokens so `rmcp` never sends `Bearer Bearer`.
/// - Budgets external tool names to `<= 64` chars, pins catalog hash for drift alerts,
///   strips locked server arguments from schemas, and coalesces/caches declared read tools.
pub struct McpRegistry {
    packs: RwLock<HashMap<String, Arc<ConnectedPack>>>,
    tools_by_external: RwLock<HashMap<String, RegisteredMcpTool>>,
    read_cache: ReadCache,
    base_reqwest: reqwest::Client,
}

impl McpRegistry {
    pub fn new(base_reqwest: reqwest::Client) -> Self {
        Self {
            packs: RwLock::new(HashMap::new()),
            tools_by_external: RwLock::new(HashMap::new()),
            read_cache: ReadCache::new(),
            base_reqwest,
        }
    }

    pub fn build_default_reqwest() -> Result<reqwest::Client, McpError> {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(60))
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .map_err(|e| McpError::Transport(format!("failed to build reqwest client: {e}")))
    }

    /// Strips any accidental leading `"Bearer "` prefix because `rmcp`'s reqwest client calls
    /// `.bearer_auth(token)` internally (`SPEC.md` §7.2).
    pub fn normalize_raw_bearer_token(raw: &str) -> Option<String> {
        let trimmed = raw.trim();
        let stripped = if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
            trimmed[7..].trim()
        } else {
            trimmed
        };
        if stripped.is_empty() {
            None
        } else {
            Some(stripped.to_string())
        }
    }

    /// Connects a configured MCP pack, discovers and pins its tool catalog, and registers tools.
    pub async fn connect_pack(
        &self,
        config: McpPackConfig,
        raw_bearer_token: Option<String>,
    ) -> Result<(usize, String), McpError> {
        let auth_token = raw_bearer_token
            .as_deref()
            .and_then(Self::normalize_raw_bearer_token);

        let http_client = PetuniaHttpMcpClient::new(self.base_reqwest.clone());
        let mut transport_cfg =
            StreamableHttpClientTransportConfig::with_uri(Arc::<str>::from(config.url.as_str()));
        transport_cfg.allow_stateless = true;
        transport_cfg.auth_header = auth_token;
        transport_cfg.max_json_response_size = config.max_json_response_bytes;
        let transport = StreamableHttpClientTransport::with_client(http_client.clone(), transport_cfg);

        let lifecycle = ClientLifecycleMode::Auto {
            preferred_versions: vec![ProtocolVersion::V_2026_07_28],
            legacy_version: Some(ProtocolVersion::V_2025_11_25),
        };
        let connect_timeout = Duration::from_secs(config.timeout_seconds.min(60));
        let service = tokio::time::timeout(connect_timeout, ().serve_with_lifecycle(transport, lifecycle))
            .await
            .map_err(|_| McpError::Connect {
                pack: config.id.clone(),
                message: "MCP handshake timed out".into(),
            })?
            .map_err(|e| McpError::Connect {
                pack: config.id.clone(),
                message: e.to_string(),
            })?;

        let raw_tools = tokio::time::timeout(connect_timeout, service.list_all_tools())
            .await
            .map_err(|_| McpError::Connect {
                pack: config.id.clone(),
                message: "MCP tools/list timed out".into(),
            })?
            .map_err(|e| McpError::Connect {
                pack: config.id.clone(),
                message: format!("tools/list failed: {e}"),
            })?;

        let (registered, pin_hash) = Self::build_catalog(&config, raw_tools);
        let count = registered.len();

        // Check drift if reconnecting an existing pack.
        {
            let packs = self.packs.read().await;
            if let Some(existing) = packs.get(&config.id)
                && existing.catalog_pin_hash != pin_hash
            {
                warn!(
                    pack = %config.id,
                    old_pin = %existing.catalog_pin_hash,
                    new_pin = %pin_hash,
                    "MCP tool catalog drift detected on reconnect"
                );
            }
        }

        let pack_id = config.id.clone();
        self.read_cache.clear_for_pack(&pack_id);
        {
            let mut packs = self.packs.write().await;
            packs.insert(
                pack_id.clone(),
                Arc::new(ConnectedPack {
                    config,
                    http_client,
                    service,
                    catalog_pin_hash: pin_hash.clone(),
                }),
            );
        }
        {
            let mut map = self.tools_by_external.write().await;
            map.retain(|_, t| t.pack_id != pack_id);
            for tool in registered {
                map.insert(tool.external_name.clone(), tool);
            }
        }

        info!(pack = %pack_id, tool_count = count, pin_hash = %pin_hash, "connected MCP pack");
        Ok((count, pin_hash))
    }

    /// Refreshes a pack's tool catalog and returns `Ok(true)` if catalog drift occurred.
    pub async fn check_catalog_drift(&self, pack_id: &str) -> Result<bool, McpError> {
        let pack = self
            .packs
            .read()
            .await
            .get(pack_id)
            .cloned()
            .ok_or_else(|| McpError::PackNotFound(pack_id.to_string()))?;
        let timeout = Duration::from_secs(pack.config.timeout_seconds.min(60));
        let raw_tools = tokio::time::timeout(timeout, pack.service.list_all_tools())
            .await
            .map_err(|_| McpError::Timeout {
                timeout_secs: timeout.as_secs(),
            })?
            .map_err(|e| McpError::Transport(e.to_string()))?;
        let (_reg, new_hash) = Self::build_catalog(&pack.config, raw_tools);
        let drifted = new_hash != pack.catalog_pin_hash;
        if drifted {
            warn!(
                pack = %pack_id,
                pinned = %pack.catalog_pin_hash,
                observed = %new_hash,
                "MCP tool catalog drift detected"
            );
        }
        Ok(drifted)
    }

    fn build_catalog(config: &McpPackConfig, raw_tools: Vec<Tool>) -> (Vec<RegisteredMcpTool>, String) {
        let mut out = Vec::with_capacity(raw_tools.len());
        let mut pin_entries = Vec::with_capacity(raw_tools.len());

        for t in raw_tools {
            let upstream_name = t.name.to_string();
            let canonical_tool_id = format!("{}::{}", config.id, upstream_name);
            let external_name = external_tool_name(&config.id, &upstream_name);
            let description = t.description.map(|d| d.to_string()).unwrap_or_default();
            let raw_schema = Value::Object(t.input_schema.as_ref().clone());
            let model_input_schema =
                strip_locked_arguments_from_schema(&raw_schema, &config.locked_argument_keys);
            let schema_hash = canonical_json_sha256(&model_input_schema);

            // Policy classification: config override > MCP annotations > default `Write` (fail-safe!).
            let override_pol = config.tool_overrides.get(&upstream_name);
            let effect_class = override_pol
                .and_then(|p| p.effect_class)
                .unwrap_or_else(|| {
                    if let Some(ann) = &t.annotations {
                        if ann.destructive_hint == Some(true) {
                            EffectClass::Irreversible
                        } else if ann.read_only_hint == Some(true) {
                            EffectClass::Read
                        } else {
                            EffectClass::Write
                        }
                    } else {
                        EffectClass::Write
                    }
                });

            let min_authority = override_pol
                .and_then(|p| p.min_authority)
                .unwrap_or(Authority::Employee);
            let read_cache_ttl_seconds = if effect_class == EffectClass::Read {
                override_pol
                    .and_then(|p| p.read_cache_ttl_seconds)
                    .unwrap_or(0)
            } else {
                0
            };
            let mutation_units = override_pol
                .and_then(|p| p.mutation_units)
                .unwrap_or(1)
                .max(1);
            let confirmation_ttl_seconds = override_pol
                .and_then(|p| p.confirmation_ttl_seconds)
                .unwrap_or(900);

            pin_entries.push((
                canonical_tool_id.clone(),
                external_name.clone(),
                description.clone(),
                model_input_schema.clone(),
            ));

            out.push(RegisteredMcpTool {
                pack_id: config.id.clone(),
                upstream_name,
                canonical_tool_id,
                external_name,
                description,
                model_input_schema,
                schema_hash,
                effect_class,
                min_authority,
                ownership_mode: config.ownership_mode,
                guard_key: config.guard_key.clone(),
                daily_limit_units: config.daily_limit_units,
                conflict_suspend_threshold: config.conflict_suspend_threshold,
                conflict_window_seconds: config.conflict_window_seconds,
                mutation_units,
                read_cache_ttl_seconds,
                confirmation_ttl_seconds,
                locked_argument_keys: config.locked_argument_keys.clone(),
            });
        }

        let pin_hash = compute_catalog_pin_hash(&pin_entries);
        (out, pin_hash)
    }

    pub async fn list_tools_for_authority(&self, authority: Authority) -> Vec<RegisteredMcpTool> {
        let map = self.tools_by_external.read().await;
        let mut list: Vec<RegisteredMcpTool> = map
            .values()
            .filter(|t| authority.rank() >= t.min_authority.rank())
            .cloned()
            .collect();
        list.sort_by(|a, b| a.external_name.cmp(&b.external_name));
        list
    }

    pub async fn list_read_only_tools_for_authority(
        &self,
        authority: Authority,
    ) -> Vec<RegisteredMcpTool> {
        let map = self.tools_by_external.read().await;
        let mut list: Vec<RegisteredMcpTool> = map
            .values()
            .filter(|t| {
                t.effect_class == EffectClass::Read && authority.rank() >= t.min_authority.rank()
            })
            .cloned()
            .collect();
        list.sort_by(|a, b| a.external_name.cmp(&b.external_name));
        list
    }

    pub async fn get_tool(&self, external_name: &str) -> Option<RegisteredMcpTool> {
        self.tools_by_external
            .read()
            .await
            .get(external_name)
            .cloned()
    }

    /// Executes an MCP tool call with mandatory outer timeout (`rmcp #1680`), locked server-side
    /// argument injection, per-call `Idempotency-Key` header, principal-scoped read caching +
    /// in-flight coalescing, and precise `DispatchOutcome` boundary classification.
    pub async fn call_tool(
        &self,
        req: McpCallRequest,
        cancel: CancellationToken,
    ) -> Result<McpCallOutcome, McpError> {
        if cancel.is_cancelled() {
            return Err(McpError::Cancelled);
        }
        let tool = self
            .get_tool(&req.external_name)
            .await
            .ok_or_else(|| McpError::ToolNotFound(req.external_name.clone()))?;
        let pack = self
            .packs
            .read()
            .await
            .get(&tool.pack_id)
            .cloned()
            .ok_or_else(|| McpError::PackNotFound(tool.pack_id.clone()))?;

        // Build final JSON object arguments, stripping any model-supplied attempts to spoof
        // locked keys and unconditionally injecting server-locked values!
        let mut arg_map: Map<String, Value> = match req.arguments {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        for locked in &tool.locked_argument_keys {
            arg_map.remove(locked);
            if let Some(val) = req.locked_arguments.get(locked) {
                arg_map.insert(locked.clone(), val.clone());
            }
        }

        // Principal-scoped TTL cache & coalescing ONLY for declared `EffectClass::Read` tools!
        let mut leader_guard = None;
        if tool.effect_class == EffectClass::Read && tool.read_cache_ttl_seconds > 0 {
            let cache_key = ReadCacheKey {
                user_email: req.user_email.clone(),
                pack_id: tool.pack_id.clone(),
                canonical_tool_id: tool.canonical_tool_id.clone(),
                args_sha256: canonical_json_sha256(&Value::Object(arg_map.clone())),
                schema_hash: tool.schema_hash.clone(),
            };
            match self.read_cache.lookup_or_begin(cache_key) {
                CacheLookup::Hit(val) => {
                    return Ok(McpCallOutcome {
                        pack_id: tool.pack_id,
                        canonical_tool_id: tool.canonical_tool_id,
                        dispatch_outcome: DispatchOutcome::Responded,
                        is_error: false,
                        http_status: Some(200),
                        output: val.output,
                        error_message: None,
                        from_cache: true,
                    });
                }
                CacheLookup::Follower(mut rx) => {
                    let awaited = tokio::select! {
                        biased;
                        _ = cancel.cancelled() => return Err(McpError::Cancelled),
                        res = rx.recv() => res,
                    };
                    if let Ok(Ok(val)) = awaited {
                        return Ok(McpCallOutcome {
                            pack_id: tool.pack_id,
                            canonical_tool_id: tool.canonical_tool_id,
                            dispatch_outcome: DispatchOutcome::Responded,
                            is_error: false,
                            http_status: Some(200),
                            output: val.output,
                            error_message: None,
                            from_cache: true,
                        });
                    }
                    // If leader failed, fall through and execute directly so errors are never cached!
                }
                CacheLookup::Leader(g) => {
                    leader_guard = Some(g);
                }
            }
        }

        let trace_key = req
            .idempotency_key
            .clone()
            .unwrap_or_else(|| format!("mcp_{}", uuid::Uuid::now_v7().simple()));

        let mut params = CallToolRequestParams::new(tool.upstream_name.clone()).with_arguments(arg_map);
        let mut meta_map = Map::new();
        meta_map.insert(
            INTERNAL_META_IDEMPOTENCY_KEY.to_string(),
            Value::String(trace_key.clone()),
        );
        params.meta = Some(RequestMetaObject(MetaObject(meta_map)));

        let timeout = Duration::from_secs(pack.config.timeout_seconds);
        let call_fut = pack.service.call_tool(params);

        let outcome = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                let trace = pack.http_client.take_trace(&trace_key);
                let dispatch_outcome = match trace {
                    None | Some(HttpBoundaryTrace::NotSent) => DispatchOutcome::NotSent,
                    _ => DispatchOutcome::SentNoResponse,
                };
                McpCallOutcome {
                    pack_id: tool.pack_id.clone(),
                    canonical_tool_id: tool.canonical_tool_id.clone(),
                    dispatch_outcome,
                    is_error: true,
                    http_status: None,
                    output: json!({"error": "cancelled during MCP dispatch"}),
                    error_message: Some("cancelled during MCP dispatch".into()),
                    from_cache: false,
                }
            }
            timed = tokio::time::timeout(timeout, call_fut) => {
                let trace = pack.http_client.take_trace(&trace_key);
                match timed {
                    Ok(Ok(res)) => {
                        let (is_error, output) = normalize_call_tool_result(res);
                        McpCallOutcome {
                            pack_id: tool.pack_id.clone(),
                            canonical_tool_id: tool.canonical_tool_id.clone(),
                            dispatch_outcome: DispatchOutcome::Responded,
                            is_error,
                            http_status: Some(200),
                            output,
                            error_message: None,
                            from_cache: false,
                        }
                    }
                    Ok(Err(service_err)) => {
                        let err_str = service_err.to_string();
                        let (dispatch_outcome, http_status) = match trace {
                            Some(HttpBoundaryTrace::NotSent) => (DispatchOutcome::NotSent, None),
                            Some(HttpBoundaryTrace::HttpStatus(st)) => {
                                (DispatchOutcome::Responded, Some(st))
                            }
                            Some(HttpBoundaryTrace::Responded) => {
                                (DispatchOutcome::Responded, Some(200))
                            }
                            None => {
                                // Transport closed before entering HTTP send or JSON-RPC protocol error
                                // from a server response.
                                if err_str.contains("McpError") || err_str.contains("code:") {
                                    (DispatchOutcome::Responded, None)
                                } else {
                                    (DispatchOutcome::SentNoResponse, None)
                                }
                            }
                            Some(HttpBoundaryTrace::InFlight | HttpBoundaryTrace::SentNoResponse) => {
                                (DispatchOutcome::SentNoResponse, None)
                            }
                        };
                        McpCallOutcome {
                            pack_id: tool.pack_id.clone(),
                            canonical_tool_id: tool.canonical_tool_id.clone(),
                            dispatch_outcome,
                            is_error: true,
                            http_status,
                            output: json!({
                                "error": err_str,
                                "http_status": http_status,
                                "dispatch_outcome": dispatch_outcome,
                            }),
                            error_message: Some(err_str),
                            from_cache: false,
                        }
                    }
                    Err(_) => {
                        let dispatch_outcome = match trace {
                            None | Some(HttpBoundaryTrace::NotSent) => DispatchOutcome::NotSent,
                            _ => DispatchOutcome::SentNoResponse,
                        };
                        let msg = format!("MCP call timed out after {}s", timeout.as_secs());
                        McpCallOutcome {
                            pack_id: tool.pack_id.clone(),
                            canonical_tool_id: tool.canonical_tool_id.clone(),
                            dispatch_outcome,
                            is_error: true,
                            http_status: None,
                            output: json!({
                                "error": msg,
                                "dispatch_outcome": dispatch_outcome,
                            }),
                            error_message: Some(msg),
                            from_cache: false,
                        }
                    }
                }
            }
        };

        if let Some(guard) = leader_guard {
            if outcome.dispatch_outcome == DispatchOutcome::Responded
                && !outcome.is_error
                && outcome.http_status == Some(200)
            {
                guard.finish_ok(
                    CachedReadValue {
                        output: outcome.output.clone(),
                    },
                    Duration::from_secs(tool.read_cache_ttl_seconds),
                );
            } else {
                guard.finish_err(
                    outcome
                        .error_message
                        .clone()
                        .unwrap_or_else(|| "MCP read error".into()),
                );
            }
        }

        Ok(outcome)
    }
}

fn normalize_call_tool_result(res: CallToolResult) -> (bool, Value) {
    let is_error = res.is_error.unwrap_or(false);
    if let Some(structured) = res.structured_content {
        return (is_error, structured);
    }
    if res.content.len() == 1
        && let Some(text) = res.content[0].as_text()
    {
        if let Ok(parsed) = serde_json::from_str::<Value>(&text.text) {
            return (is_error, parsed);
        }
        return (is_error, json!({"text": text.text}));
    }
    let items: Vec<Value> = res
        .content
        .into_iter()
        .map(|c| serde_json::to_value(c).unwrap_or(Value::Null))
        .collect();
    (is_error, json!({"content": items}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_raw_bearer_token_without_double_prefix() {
        assert_eq!(
            McpRegistry::normalize_raw_bearer_token("Bearer tok_123").as_deref(),
            Some("tok_123")
        );
        assert_eq!(
            McpRegistry::normalize_raw_bearer_token("bearer   tok_456").as_deref(),
            Some("tok_456")
        );
        assert_eq!(
            McpRegistry::normalize_raw_bearer_token("tok_789").as_deref(),
            Some("tok_789")
        );
        assert_eq!(McpRegistry::normalize_raw_bearer_token("   "), None);
    }
}
