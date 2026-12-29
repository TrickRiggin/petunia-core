// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod cache;
pub mod client;
pub mod naming;

pub use cache::{CacheLookup, CachedReadValue, ReadCache, ReadCacheKey};
pub use client::{
    HttpBoundaryTrace, PetuniaHttpMcpClient, INTERNAL_META_IDEMPOTENCY_KEY, INTERNAL_META_TRACE_ID,
};
pub use naming::{
    compute_catalog_pin_hash, detect_required_locked_keys, external_tool_name,
    strip_locked_arguments_from_schema, strip_locked_arguments_from_value,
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
    #[error("MCP external tool name collision: '{external_name}' maps to both '{existing_canonical}' and '{new_canonical}'")]
    NameCollision {
        external_name: String,
        existing_canonical: String,
        new_canonical: String,
    },
    #[error("MCP tool '{tool}' requires server-locked argument '{key}', which was not supplied")]
    MissingLockedArgument { tool: String, key: String },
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

#[derive(Debug, Clone, Default)]
pub struct LockedKeysSnapshot {
    pub by_pack: Vec<(String, Vec<String>)>,
    pub by_tool: Vec<(String, Vec<String>)>,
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
    /// Subset of `locked_argument_keys` actually declared by the upstream tool schema;
    /// `call_tool` fails closed (`MissingLockedArgument`) if any of these are missing at runtime.
    pub required_locked_argument_keys: Vec<String>,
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
pub type SecretSink = Arc<dyn Fn(String) + Send + Sync>;

#[derive(Default)]
struct SecretRegistry {
    known: Vec<String>,
    sinks: Vec<SecretSink>,
}

pub struct McpRegistry {
    packs: RwLock<HashMap<String, Arc<ConnectedPack>>>,
    tools_by_external: RwLock<HashMap<String, RegisteredMcpTool>>,
    read_cache: ReadCache,
    base_reqwest: reqwest::Client,
    secret_registry: std::sync::Mutex<SecretRegistry>,
}

impl McpRegistry {
    pub fn new(base_reqwest: reqwest::Client) -> Self {
        Self {
            packs: RwLock::new(HashMap::new()),
            tools_by_external: RwLock::new(HashMap::new()),
            read_cache: ReadCache::new(),
            base_reqwest,
            secret_registry: std::sync::Mutex::new(SecretRegistry::default()),
        }
    }

    /// Registers a synchronous callback under ONE unified `SecretRegistry` lock (atomically
    /// inserting the sink AND snapshotting all previously recorded tokens) so concurrent
    /// `register_secret_sink` and `connect_pack` calls are strictly linearizable with ZERO
    /// missed tokens!
    pub fn register_secret_sink(&self, sink: SecretSink) {
        let existing = {
            let mut reg = self
                .secret_registry
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            reg.sinks.push(sink.clone());
            reg.known.clone()
        };
        for tok in existing {
            sink(tok);
        }
    }

    fn record_and_notify_secret(&self, token: &str) {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            return;
        }
        let sinks = {
            let mut reg = self
                .secret_registry
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !reg.known.iter().any(|k| k == trimmed) {
                reg.known.push(trimmed.to_string());
            }
            reg.sinks.clone()
        };
        for sink in sinks {
            sink(trimmed.to_string());
        }
    }

    pub fn build_default_reqwest() -> Result<reqwest::Client, McpError> {
        // Disable redirects on credentialed MCP clients so `Authorization`, `Mcp-Session-Id`,
        // and `Idempotency-Key` never leak cross-origin and POSTs never silently convert to GETs.
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(60))
            .pool_idle_timeout(Duration::from_secs(90))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| McpError::Transport(format!("failed to build reqwest client: {e}")))
    }

    /// Strips any accidental leading `"Bearer "` prefix because `rmcp`'s reqwest client calls
    /// `.bearer_auth(token)` internally (`SPEC.md` §7.2).
    pub fn normalize_raw_bearer_token(raw: &str) -> Option<String> {
        petunia_types::normalize_bearer_secret(raw)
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
        if let Some(ref tok) = auth_token {
            self.record_and_notify_secret(tok);
        }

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

        let (registered, pin_hash) = Self::build_catalog(&config, raw_tools)?;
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

        // Acquire write locks in fixed order (`packs` -> `tools_by_external`) so collision checks
        // and tool registration execute atomically with ZERO concurrent TOCTOU overwrite race!
        {
            let mut packs = self.packs.write().await;
            let mut map = self.tools_by_external.write().await;

            for tool in &registered {
                if let Some(existing) = map.get(&tool.external_name)
                    && existing.pack_id != pack_id
                {
                    return Err(McpError::NameCollision {
                        external_name: tool.external_name.clone(),
                        existing_canonical: existing.canonical_tool_id.clone(),
                        new_canonical: tool.canonical_tool_id.clone(),
                    });
                }
            }

            self.read_cache.clear_for_pack(&pack_id);
            packs.insert(
                pack_id.clone(),
                Arc::new(ConnectedPack {
                    config,
                    http_client,
                    service,
                    catalog_pin_hash: pin_hash.clone(),
                }),
            );
            map.retain(|_, t| t.pack_id != pack_id);
            for tool in registered {
                map.insert(tool.external_name.clone(), tool);
            }
        }

        info!(pack = %pack_id, tool_count = count, pin_hash = %pin_hash, "connected MCP pack");
        Ok((count, pin_hash))
    }

    /// Returns all non-empty configured MCP pack bearer tokens so the engine's redaction
    /// pipeline scrubs raw credential echoes from claims, tool calls, receipts, and transcripts.
    pub async fn secret_values(&self) -> Vec<String> {
        self.try_snapshot_secret_values()
    }

    /// Synchronous snapshot of all configured MCP pack bearer tokens recorded in `SecretRegistry`
    /// (never contends on `packs.write()`).
    pub fn try_snapshot_secret_values(&self) -> Vec<String> {
        self.secret_registry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .known
            .clone()
    }

    /// Checks catalog pin drift across all currently connected packs (used by periodic server sweep).
    pub async fn check_all_catalog_drift(&self) -> Vec<(String, Result<bool, McpError>)> {
        let ids: Vec<String> = self.packs.read().await.keys().cloned().collect();
        let mut results = Vec::with_capacity(ids.len());
        for id in ids {
            let res = self.check_catalog_drift(&id).await;
            results.push((id, res));
        }
        results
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
        let (_reg, new_hash) = Self::build_catalog(&pack.config, raw_tools)?;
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

    fn build_catalog(
        config: &McpPackConfig,
        raw_tools: Vec<Tool>,
    ) -> Result<(Vec<RegisteredMcpTool>, String), McpError> {
        let mut out = Vec::with_capacity(raw_tools.len());
        let mut pin_entries = Vec::with_capacity(raw_tools.len());
        let mut seen_external: HashMap<String, String> = HashMap::with_capacity(raw_tools.len());

        // In `broker_passthrough` mode, `context_handle` is ALWAYS server-locked (never model-authored!)
        // per `SPEC.md` §6.3, even if omitted from `config.locked_argument_keys`.
        let mut effective_locked_keys = config.locked_argument_keys.clone();
        if config.ownership_mode == OwnershipMode::BrokerPassthrough
            && !effective_locked_keys.iter().any(|k| k == "context_handle")
        {
            effective_locked_keys.push("context_handle".to_string());
        }

        for t in raw_tools {
            let upstream_name = t.name.to_string();
            let canonical_tool_id = format!("{}::{}", config.id, upstream_name);
            let external_name = external_tool_name(&config.id, &upstream_name);
            if naming::is_reserved_builtin_tool_name(&external_name) {
                return Err(McpError::NameCollision {
                    external_name,
                    existing_canonical: "builtin::reserved".to_string(),
                    new_canonical: canonical_tool_id,
                });
            }
            if let Some(prev_canon) = seen_external.insert(external_name.clone(), canonical_tool_id.clone())
                && prev_canon != canonical_tool_id
            {
                return Err(McpError::NameCollision {
                    external_name,
                    existing_canonical: prev_canon,
                    new_canonical: canonical_tool_id,
                });
            }
            let description = t.description.map(|d| d.to_string()).unwrap_or_default();
            let raw_schema = Value::Object(t.input_schema.as_ref().clone());
            let required_locked_argument_keys =
                detect_required_locked_keys(&raw_schema, &effective_locked_keys);
            let model_input_schema =
                strip_locked_arguments_from_schema(&raw_schema, &effective_locked_keys);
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
                guard_key: config.effective_guard_key(),
                daily_limit_units: config.daily_limit_units,
                conflict_suspend_threshold: config.conflict_suspend_threshold,
                conflict_window_seconds: config.conflict_window_seconds,
                mutation_units,
                read_cache_ttl_seconds,
                confirmation_ttl_seconds,
                locked_argument_keys: effective_locked_keys.clone(),
                required_locked_argument_keys,
            });
        }

        let pin_hash = compute_catalog_pin_hash(&pin_entries);
        Ok((out, pin_hash))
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

    /// Returns `(pack_id, effective_locked_argument_keys)` for every connected pack plus exact
    /// `(external_name, locked_argument_keys)` mappings for every connected tool.
    pub fn try_snapshot_locked_keys(&self) -> LockedKeysSnapshot {
        let mut by_pack = Vec::new();
        let mut by_tool = Vec::new();
        if let Ok(packs) = self.packs.try_read() {
            for (id, p) in packs.iter() {
                let mut keys = p.config.locked_argument_keys.clone();
                if p.config.ownership_mode == OwnershipMode::BrokerPassthrough
                    && !keys.iter().any(|k| k == "context_handle")
                {
                    keys.push("context_handle".to_string());
                }
                by_pack.push((id.clone(), keys));
            }
        }
        if let Ok(tools) = self.tools_by_external.try_read() {
            for (ext, t) in tools.iter() {
                by_tool.push((ext.clone(), t.locked_argument_keys.clone()));
            }
        }
        LockedKeysSnapshot { by_pack, by_tool }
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
        // Fail closed BEFORE crossing the wire if a locked key declared by the upstream tool
        // schema is missing from `req.locked_arguments`.
        let mut arg_map: Map<String, Value> = match req.arguments {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        for locked in &tool.locked_argument_keys {
            arg_map.remove(locked);
        }
        for req_locked in &tool.required_locked_argument_keys {
            let Some(val) = req.locked_arguments.get(req_locked) else {
                return Err(McpError::MissingLockedArgument {
                    tool: tool.canonical_tool_id.clone(),
                    key: req_locked.clone(),
                });
            };
            if val.is_null() || val.as_str().is_some_and(|s| s.trim().is_empty()) {
                return Err(McpError::MissingLockedArgument {
                    tool: tool.canonical_tool_id.clone(),
                    key: req_locked.clone(),
                });
            }
        }
        for locked in &tool.locked_argument_keys {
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

        // Per-attempt `trace_id` is ALWAYS unique (1:1 per invocation) and pinned via RAII
        // `ActiveTraceGuard` so NEITHER pre-send abort tombstones NOR post-send dispatch evidence
        // can ever expire before this invocation settles!
        let trace_id = format!("tr_{}", uuid::Uuid::now_v7().simple());
        let mut active_trace_guard = pack.http_client.register_active_call(&trace_id);
        let idem_key = req
            .idempotency_key
            .clone()
            .unwrap_or_else(|| format!("mcp_{}", uuid::Uuid::now_v7().simple()));

        let mut params = CallToolRequestParams::new(tool.upstream_name.clone()).with_arguments(arg_map);
        let mut meta_map = Map::new();
        meta_map.insert(
            INTERNAL_META_TRACE_ID.to_string(),
            Value::String(trace_id.clone()),
        );
        meta_map.insert(
            INTERNAL_META_IDEMPOTENCY_KEY.to_string(),
            Value::String(idem_key),
        );
        params.meta = Some(RequestMetaObject(MetaObject(meta_map)));

        let timeout = Duration::from_secs(pack.config.timeout_seconds);
        let call_fut = pack.service.call_tool(params);

        let outcome = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                // Atomically check trace OR plant per-attempt `AbortedBeforeSend` tombstone so a
                // queued `rmcp` worker task cannot fire an upstream POST after `NotSent`!
                let trace = pack.http_client.abort_or_take_trace(&trace_id);
                active_trace_guard.mark_settled();
                let dispatch_outcome = match trace {
                    None | Some(HttpBoundaryTrace::NotSent | HttpBoundaryTrace::AbortedBeforeSend) => {
                        DispatchOutcome::NotSent
                    }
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
                match timed {
                    Ok(Ok(res)) => {
                        let _ = pack.http_client.take_trace(&trace_id);
                        active_trace_guard.mark_settled();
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
                        let trace = pack.http_client.take_trace(&trace_id);
                        active_trace_guard.mark_settled();
                        let err_str = service_err.to_string();
                        let (dispatch_outcome, http_status) = match &service_err {
                            // ONLY a real JSON-RPC `McpError` returned by the server proves the
                            // server completed processing and returned a definitive RPC error!
                            // (`rmcp` already converts dropped SSE streams to `ServiceError::TransportClosed`!)
                            rmcp::ServiceError::McpError(_) => {
                                let st = match trace {
                                    Some(HttpBoundaryTrace::HttpStatus(code)) => Some(code),
                                    _ => Some(200),
                                };
                                (DispatchOutcome::Responded, st)
                            }
                            _ => match trace {
                                Some(HttpBoundaryTrace::NotSent | HttpBoundaryTrace::AbortedBeforeSend) => {
                                    (DispatchOutcome::NotSent, None)
                                }
                                Some(HttpBoundaryTrace::HttpStatus(st)) => {
                                    (DispatchOutcome::Responded, Some(st))
                                }
                                // `TransportClosed` (including dropped SSE / 202 streams!),
                                // `InFlight`, `SentNoResponse`, or `None` after an error MUST
                                // fail closed as `SentNoResponse` -> `reconciliation_required`!
                                _ => (DispatchOutcome::SentNoResponse, None),
                            },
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
                        // Atomically plant per-attempt `AbortedBeforeSend` tombstone if worker has not entered send!
                        let trace = pack.http_client.abort_or_take_trace(&trace_id);
                        active_trace_guard.mark_settled();
                        let dispatch_outcome = match trace {
                            None | Some(HttpBoundaryTrace::NotSent | HttpBoundaryTrace::AbortedBeforeSend) => {
                                DispatchOutcome::NotSent
                            }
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

    #[test]
    fn secret_sink_and_concurrent_secret_recording_never_drop_tokens() {
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
        let reg = Arc::new(McpRegistry::new(McpRegistry::build_default_reqwest().unwrap()));
        let seen = Arc::new(std::sync::Mutex::new(std::collections::HashSet::new()));
        let barrier = Arc::new(std::sync::Barrier::new(2));

        let reg_a = reg.clone();
        let bar_a = barrier.clone();
        let writer = std::thread::spawn(move || {
            bar_a.wait();
            for i in 0..200 {
                reg_a.record_and_notify_secret(&format!("tok_{i}"));
            }
        });

        let reg_b = reg.clone();
        let seen_b = seen.clone();
        let bar_b = barrier.clone();
        let registrar = std::thread::spawn(move || {
            bar_b.wait();
            let s = seen_b.clone();
            reg_b.register_secret_sink(Arc::new(move |tok| {
                s.lock().unwrap().insert(tok);
            }));
        });

        writer.join().unwrap();
        registrar.join().unwrap();

        let observed = seen.lock().unwrap();
        for i in 0..200 {
            assert!(
                observed.contains(&format!("tok_{i}")),
                "missed concurrently registered secret tok_{i}"
            );
        }
    }
}
