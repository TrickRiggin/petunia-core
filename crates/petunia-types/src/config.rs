// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::authority::{Authority, EffectClass, OwnershipMode};
use crate::message::ModelSpec;
use crate::pricing::PricingTable;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config file: {0}")]
    Io(#[from] std::io::Error),
    #[error("failed to parse TOML config: {0}")]
    Toml(#[from] toml::de::Error),
    #[error("invalid configuration: {0}")]
    Validation(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ServerRole {
    #[default]
    All,
    Api,
    Worker,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    #[serde(default)]
    pub role: ServerRole,
    #[serde(default = "default_bind_addr")]
    pub bind_addr: String,
    #[serde(default = "default_graceful_drain")]
    pub graceful_drain_seconds: u64,
    #[serde(default = "default_true")]
    pub embedded_ui_enabled: bool,
    #[serde(default = "default_catalog_drift_interval")]
    pub catalog_drift_check_interval_seconds: u64,
}

fn default_bind_addr() -> String {
    "0.0.0.0:8080".to_string()
}
fn default_graceful_drain() -> u64 {
    25
}
fn default_true() -> bool {
    true
}
fn default_catalog_drift_interval() -> u64 {
    900
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            role: ServerRole::All,
            bind_addr: default_bind_addr(),
            graceful_drain_seconds: default_graceful_drain(),
            embedded_ui_enabled: true,
            catalog_drift_check_interval_seconds: default_catalog_drift_interval(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatabaseConfig {
    #[serde(default = "default_max_conns")]
    pub max_connections: u32,
    #[serde(default = "default_min_conns")]
    pub min_connections: u32,
    #[serde(default = "default_heartbeat_conns")]
    pub heartbeat_connections: u32,
    #[serde(default = "default_acquire_timeout")]
    pub acquire_timeout_seconds: u64,
}

fn default_max_conns() -> u32 {
    16
}
fn default_min_conns() -> u32 {
    2
}
fn default_heartbeat_conns() -> u32 {
    2
}
fn default_acquire_timeout() -> u64 {
    10
}

impl Default for DatabaseConfig {
    fn default() -> Self {
        Self {
            max_connections: default_max_conns(),
            min_connections: default_min_conns(),
            heartbeat_connections: default_heartbeat_conns(),
            acquire_timeout_seconds: default_acquire_timeout(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerConfig {
    #[serde(default = "default_concurrency")]
    pub concurrency: usize,
    #[serde(default = "default_lease_secs")]
    pub lease_seconds: u64,
    #[serde(default = "default_heartbeat_secs")]
    pub heartbeat_seconds: u64,
    #[serde(default = "default_poll_fallback")]
    pub poll_fallback_seconds: u64,
    #[serde(default = "default_max_turns")]
    pub max_turns: u32,
    #[serde(default = "default_run_timeout")]
    pub run_timeout_seconds: u64,
    #[serde(default = "default_stream_idle_timeout")]
    pub stream_idle_timeout_seconds: u64,
}

fn default_concurrency() -> usize {
    8
}
fn default_lease_secs() -> u64 {
    60
}
fn default_heartbeat_secs() -> u64 {
    20
}
fn default_poll_fallback() -> u64 {
    5
}
fn default_max_turns() -> u32 {
    96
}
fn default_run_timeout() -> u64 {
    2700
}
fn default_stream_idle_timeout() -> u64 {
    120
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            concurrency: default_concurrency(),
            lease_seconds: default_lease_secs(),
            heartbeat_seconds: default_heartbeat_secs(),
            poll_fallback_seconds: default_poll_fallback(),
            max_turns: default_max_turns(),
            run_timeout_seconds: default_run_timeout(),
            stream_idle_timeout_seconds: default_stream_idle_timeout(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_threshold")]
    pub threshold: f64,
    #[serde(default = "default_reserve_tokens")]
    pub reserve_tokens: u64,
    #[serde(default = "default_keep_recent_tokens")]
    pub keep_recent_tokens: u64,
    #[serde(default = "default_max_shell_bytes")]
    pub max_tool_result_bytes_shell: usize,
    #[serde(default = "default_max_mcp_bytes")]
    pub max_tool_result_bytes_mcp: usize,
    /// Optional lower operational per-image raw byte cap (clamped to each model's operational
    /// default ceiling). When omitted (`None`), each model uses its protocol default
    /// (Anthropic: 7.5 MB raw / 10 MB encoded; OpenAI/OpenRouter: 20 MiB raw; Gemini: 12 MiB raw).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_inline_image_bytes: Option<usize>,
    /// Optional lower operational serialized request-body byte budget (clamped to each
    /// protocol's default budget). When omitted (`None`), each model uses Petunia's operational
    /// default (Anthropic: 120 MiB; OpenAI/OpenRouter: 70 MiB; Gemini: 19 MiB).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_request_body_bytes: Option<usize>,
}

fn default_threshold() -> f64 {
    0.75
}
fn default_reserve_tokens() -> u64 {
    8_192
}
fn default_keep_recent_tokens() -> u64 {
    16_000
}
fn default_max_shell_bytes() -> usize {
    32_768
}
fn default_max_mcp_bytes() -> usize {
    49_152
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: default_threshold(),
            reserve_tokens: default_reserve_tokens(),
            keep_recent_tokens: default_keep_recent_tokens(),
            max_tool_result_bytes_shell: default_max_shell_bytes(),
            max_tool_result_bytes_mcp: default_max_mcp_bytes(),
            max_inline_image_bytes: None,
            max_request_body_bytes: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RolesModelConfig {
    pub executive: ModelSpec,
    pub employee: ModelSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuxiliaryModelConfig {
    pub compaction: ModelSpec,
    pub review: ModelSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxConfig {
    /// `"disabled"` (default when omitted) or `"ssh_chroot"`.
    #[serde(default = "default_sandbox_backend")]
    pub backend: String,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_sandbox_host")]
    pub host: String,
    #[serde(default = "default_sandbox_port")]
    pub port: u16,
    #[serde(default = "default_control_user")]
    pub control_username: String,
    /// Optional inline pinned `ssh-ed25519 AAAA...` host public key (or set via `host_key_env`).
    #[serde(default)]
    pub pinned_host_public_key: String,
    #[serde(default = "default_host_key_env")]
    pub host_key_env: String,
    /// Environment variable holding the OpenSSH Ed25519 private key for `petunia-control`.
    #[serde(default = "default_control_key_env")]
    pub control_private_key_env: String,
    /// Environment variable holding the master secret used to AES-256-GCM encrypt per-user
    /// sandbox SSH private keys persisted in `users.sandbox_ssh_private_key_enc`.
    #[serde(default = "default_key_encryption_secret_env")]
    pub key_encryption_secret_env: String,
    #[serde(default = "default_exec_timeout")]
    pub exec_timeout_seconds: u64,
    #[serde(default = "default_connect_timeout")]
    pub connect_timeout_seconds: u64,
    #[serde(default = "default_control_timeout")]
    pub control_timeout_seconds: u64,
    #[serde(default = "default_prune_interval")]
    pub prune_interval_seconds: u64,
}

fn default_sandbox_backend() -> String {
    "disabled".to_string()
}
fn default_host_key_env() -> String {
    "PETUNIA_SANDBOX_HOST_KEY".to_string()
}
fn default_control_timeout() -> u64 {
    300
}
fn default_sandbox_host() -> String {
    "127.0.0.1".to_string()
}
fn default_sandbox_port() -> u16 {
    22
}
fn default_control_user() -> String {
    "petunia-control".to_string()
}
fn default_control_key_env() -> String {
    "PETUNIA_SANDBOX_CONTROL_KEY".to_string()
}
fn default_key_encryption_secret_env() -> String {
    "PETUNIA_SANDBOX_KEY_ENCRYPTION_SECRET".to_string()
}
fn default_exec_timeout() -> u64 {
    120
}
fn default_connect_timeout() -> u64 {
    15
}
fn default_prune_interval() -> u64 {
    3600
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            backend: default_sandbox_backend(),
            enabled: false,
            host: default_sandbox_host(),
            port: default_sandbox_port(),
            control_username: default_control_user(),
            pinned_host_public_key: String::new(),
            host_key_env: default_host_key_env(),
            control_private_key_env: default_control_key_env(),
            key_encryption_secret_env: default_key_encryption_secret_env(),
            exec_timeout_seconds: default_exec_timeout(),
            connect_timeout_seconds: default_connect_timeout(),
            control_timeout_seconds: default_control_timeout(),
            prune_interval_seconds: default_prune_interval(),
        }
    }
}

impl SandboxConfig {
    pub fn is_ssh_enabled(&self) -> bool {
        self.enabled || self.backend.eq_ignore_ascii_case("ssh_chroot")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolPolicyOverride {
    #[serde(default)]
    pub effect_class: Option<EffectClass>,
    #[serde(default)]
    pub min_authority: Option<Authority>,
    #[serde(default)]
    pub read_cache_ttl_seconds: Option<u64>,
    #[serde(default)]
    pub mutation_units: Option<i32>,
    #[serde(default)]
    pub confirmation_ttl_seconds: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpPackConfig {
    pub id: String,
    pub url: String,
    /// Optional environment variable holding the raw bearer token (without `"Bearer "` prefix).
    #[serde(default, alias = "token_env")]
    pub bearer_token_env: Option<String>,
    #[serde(default = "default_ownership_engine", alias = "receipt_mode")]
    pub ownership_mode: OwnershipMode,
    /// Optional credential lane guard key (`credential_lane_guards.guard_key`).
    #[serde(default)]
    pub guard_key: Option<String>,
    #[serde(default)]
    pub daily_limit_units: Option<i32>,
    #[serde(default = "default_conflict_suspend_threshold")]
    pub conflict_suspend_threshold: u32,
    #[serde(default = "default_conflict_window_seconds")]
    pub conflict_window_seconds: u64,
    #[serde(default = "default_mcp_timeout_seconds", alias = "tool_timeout_seconds")]
    pub timeout_seconds: u64,
    #[serde(default = "default_mcp_max_response_bytes")]
    pub max_json_response_bytes: usize,
    /// Server-side locked argument keys stripped from the model-facing schema and injected
    /// strictly by the harness (e.g., `["context_handle"]`).
    #[serde(default)]
    pub locked_argument_keys: Vec<String>,
    /// Per-upstream-tool policy overrides. Unknown tools default to `EffectClass::Write`.
    #[serde(default)]
    pub tool_overrides: BTreeMap<String, McpToolPolicyOverride>,
}

impl McpPackConfig {
    /// Returns the effective `credential_lane_guards.guard_key`.
    /// When `daily_limit_units` is configured on an `engine` pack without an explicit `guard_key`,
    /// derives a deterministic pack-scoped key (`pack:<id>`) so daily limits can NEVER silently
    /// go unenforced.
    pub fn effective_guard_key(&self) -> Option<String> {
        if let Some(gk) = self
            .guard_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(gk.to_string());
        }
        if self.ownership_mode == OwnershipMode::Engine && self.daily_limit_units.is_some() {
            return Some(format!("pack:{}", self.id));
        }
        None
    }
}

fn default_ownership_engine() -> OwnershipMode {
    OwnershipMode::Engine
}
fn default_conflict_suspend_threshold() -> u32 {
    2
}
fn default_conflict_window_seconds() -> u64 {
    600
}
fn default_mcp_timeout_seconds() -> u64 {
    300
}
fn default_mcp_max_response_bytes() -> usize {
    16 * 1024 * 1024
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubagentConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_max_children", alias = "max_children_per_call")]
    pub max_children: usize,
    #[serde(default = "default_max_concurrency")]
    pub max_concurrency: usize,
    #[serde(default = "default_subagent_max_turns")]
    pub max_turns: u32,
    #[serde(default = "default_subagent_timeout_secs", alias = "max_wall_seconds")]
    pub wall_timeout_seconds: u64,
    #[serde(default = "default_subagent_max_output_bytes")]
    pub max_output_bytes: usize,
    /// Optional total USD budget cap across all subagent calls in a single parent run.
    #[serde(default)]
    pub max_run_subagent_cost_usd: Option<rust_decimal::Decimal>,
    /// Optional total token budget cap across all subagent calls in a single parent run.
    #[serde(default = "default_subagent_max_tokens")]
    pub max_run_subagent_tokens: u64,
}

fn default_max_children() -> usize {
    5
}
fn default_max_concurrency() -> usize {
    4
}
fn default_subagent_max_turns() -> u32 {
    12
}
fn default_subagent_timeout_secs() -> u64 {
    180
}
fn default_subagent_max_output_bytes() -> usize {
    32_768
}
fn default_subagent_max_tokens() -> u64 {
    500_000
}

impl Default for SubagentConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_children: default_max_children(),
            max_concurrency: default_max_concurrency(),
            max_turns: default_subagent_max_turns(),
            wall_timeout_seconds: default_subagent_timeout_secs(),
            max_output_bytes: default_subagent_max_output_bytes(),
            max_run_subagent_cost_usd: None,
            max_run_subagent_tokens: default_subagent_max_tokens(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompatConfig {
    #[serde(default)]
    pub hermes_runs: HermesCompatConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HermesCompatConfig {
    #[serde(default)]
    pub enabled: bool,
    /// Environment variable holding the root Hermes API key (>= 32 chars required when enabled).
    #[serde(default = "default_hermes_api_key_env")]
    pub api_key_env: String,
    /// Optional cap on concurrent non-terminal compat runs (returns HTTP 429 + Retry-After).
    #[serde(default)]
    pub max_concurrent_runs: Option<usize>,
}

fn default_hermes_api_key_env() -> String {
    "API_SERVER_KEY".to_string()
}

impl Default for HermesCompatConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            api_key_env: default_hermes_api_key_env(),
            max_concurrent_runs: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_review_min_tool_calls")]
    pub min_tool_calls: u32,
    #[serde(default = "default_review_poll_secs")]
    pub poll_interval_seconds: u64,
    #[serde(default = "default_review_max_actions")]
    pub max_actions_per_run: usize,
}

fn default_review_min_tool_calls() -> u32 {
    1
}
fn default_review_poll_secs() -> u64 {
    5
}
fn default_review_max_actions() -> usize {
    1
}

impl Default for ReviewConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_tool_calls: default_review_min_tool_calls(),
            poll_interval_seconds: default_review_poll_secs(),
            max_actions_per_run: default_review_max_actions(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdminConfig {
    /// Environment variable holding the admin bearer token (>= 32 chars required when set).
    #[serde(default = "default_admin_token_env")]
    pub bearer_token_env: Option<String>,
    /// Optional Cloudflare Access team domain (e.g. `myteam.cloudflareaccess.com`).
    #[serde(default)]
    pub cloudflare_access_team_domain: Option<String>,
    /// Required Cloudflare Access JWT `aud` tag when Cloudflare Access auth is enabled.
    #[serde(default)]
    pub cloudflare_access_aud: Option<String>,
    /// Optional override URL for Cloudflare Access JWKS (defaults to `https://<team>/cdn-cgi/access/certs`).
    #[serde(default)]
    pub cloudflare_access_jwks_url: Option<String>,
    #[serde(default = "default_sse_heartbeat_secs")]
    pub sse_heartbeat_seconds: u64,
    #[serde(default = "default_sse_channel_capacity")]
    pub sse_channel_capacity: usize,
}

fn default_admin_token_env() -> Option<String> {
    Some("PETUNIA_ADMIN_TOKEN".to_string())
}
fn default_sse_heartbeat_secs() -> u64 {
    15
}
fn default_sse_channel_capacity() -> usize {
    256
}

impl Default for AdminConfig {
    fn default() -> Self {
        Self {
            bearer_token_env: default_admin_token_env(),
            cloudflare_access_team_domain: None,
            cloudflare_access_aud: None,
            cloudflare_access_jwks_url: None,
            sse_heartbeat_seconds: default_sse_heartbeat_secs(),
            sse_channel_capacity: default_sse_channel_capacity(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpIntakeConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_intake_token_env")]
    pub bearer_token_env: Option<String>,
    /// Optional explicit allowlist of enrolled `user_email`s this shared intake token may submit for.
    /// Empty = any active non-admin user (unless `allow_admin_impersonation = true`).
    #[serde(default)]
    pub allowed_user_emails: Vec<String>,
    /// Fails closed by default (`false`): shared HTTP intake tokens cannot submit requests on
    /// behalf of `admin` authority users unless explicitly opted in.
    #[serde(default)]
    pub allow_admin_impersonation: bool,
}

fn default_intake_token_env() -> Option<String> {
    Some("PETUNIA_INTAKE_TOKEN".to_string())
}

impl Default for HttpIntakeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            bearer_token_env: default_intake_token_env(),
            allowed_user_emails: Vec::new(),
            allow_admin_impersonation: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M365MailIntakeConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub mailbox_upn: String,
    #[serde(default)]
    pub tenant_id: String,
    #[serde(default)]
    pub client_id: String,
    #[serde(default = "default_mail_client_secret_env")]
    pub client_secret_env: String,
    #[serde(default = "default_graph_base_url")]
    pub graph_base_url: String,
    #[serde(default)]
    pub token_url: Option<String>,
    #[serde(default = "default_mail_poll_secs")]
    pub poll_interval_seconds: u64,
    /// Verified internal company email domains (e.g. `["example.com"]`).
    #[serde(default)]
    pub internal_domains: Vec<String>,
    /// Explicit external sender emails or `@domain` entries allowed to ingest as TAINTED
    /// (`ingested_untrusted_external = true`). Empty by default = reject all external mail.
    #[serde(default)]
    pub allow_external_senders: Vec<String>,
    /// When true, allows any external sender to ingest strictly as TAINTED
    /// (`ingested_untrusted_external = true`) bound to `external_target_user_email`.
    #[serde(default)]
    pub allow_all_external_tainted: bool,
    /// Enrolled active user who owns quarantined runs from explicitly allowlisted external senders.
    #[serde(default)]
    pub external_target_user_email: Option<String>,
}

fn default_mail_client_secret_env() -> String {
    "PETUNIA_MAIL_INTAKE_CLIENT_SECRET".to_string()
}
fn default_graph_base_url() -> String {
    "https://graph.microsoft.com/v1.0".to_string()
}
fn default_mail_poll_secs() -> u64 {
    30
}

impl Default for M365MailIntakeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mailbox_upn: String::new(),
            tenant_id: String::new(),
            client_id: String::new(),
            client_secret_env: default_mail_client_secret_env(),
            graph_base_url: default_graph_base_url(),
            token_url: None,
            poll_interval_seconds: default_mail_poll_secs(),
            internal_domains: Vec::new(),
            allow_external_senders: Vec::new(),
            allow_all_external_tainted: false,
            external_target_user_email: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeamsBotChannelConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub app_id: String,
    #[serde(default = "default_teams_secret_env")]
    pub app_password_env: String,
    #[serde(default)]
    pub allowed_tenant_ids: Vec<String>,
    #[serde(default = "default_teams_service_url_hosts")]
    pub allowed_service_url_hosts: Vec<String>,
    #[serde(default = "default_teams_openid_url")]
    pub openid_config_url: String,
    #[serde(default)]
    pub jwks_url_override: Option<String>,
    #[serde(default = "default_teams_issuer")]
    pub expected_issuer: String,
    #[serde(default = "default_teams_token_url")]
    pub token_url: String,
    /// Personal 1:1 chats only by default in v1 (`SPEC.md` §8.1).
    #[serde(default)]
    pub allow_group_channels: bool,
    /// Allow plain `http://127.0.0.1` / `http://localhost` serviceUrl ONLY for local test harnesses.
    #[serde(default)]
    pub allow_insecure_loopback_service_url: bool,
    #[serde(default = "default_outbox_poll_secs")]
    pub outbox_poll_seconds: u64,
}

fn default_teams_secret_env() -> String {
    "PETUNIA_TEAMS_BOT_SECRET".to_string()
}
fn default_teams_service_url_hosts() -> Vec<String> {
    vec![
        "smba.trafficmanager.net".to_string(),
        "*.botframework.com".to_string(),
    ]
}
fn default_teams_openid_url() -> String {
    "https://login.botframework.com/v1/.well-known/openidconfiguration".to_string()
}
fn default_teams_issuer() -> String {
    "https://api.botframework.com".to_string()
}
fn default_teams_token_url() -> String {
    "https://login.microsoftonline.com/botframework.com/oauth2/v2.0/token".to_string()
}
fn default_outbox_poll_secs() -> u64 {
    2
}

impl Default for TeamsBotChannelConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            app_id: String::new(),
            app_password_env: default_teams_secret_env(),
            allowed_tenant_ids: Vec::new(),
            allowed_service_url_hosts: default_teams_service_url_hosts(),
            openid_config_url: default_teams_openid_url(),
            jwks_url_override: None,
            expected_issuer: default_teams_issuer(),
            token_url: default_teams_token_url(),
            allow_group_channels: false,
            allow_insecure_loopback_service_url: false,
            outbox_poll_seconds: default_outbox_poll_secs(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CronChannelConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_cron_tick_secs")]
    pub tick_interval_seconds: u64,
}

fn default_cron_tick_secs() -> u64 {
    15
}

impl Default for CronChannelConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            tick_interval_seconds: default_cron_tick_secs(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChannelsConfig {
    #[serde(default)]
    pub http_intake: HttpIntakeConfig,
    #[serde(default)]
    pub m365_mail: M365MailIntakeConfig,
    #[serde(default)]
    pub teams_bot: TeamsBotChannelConfig,
    #[serde(default)]
    pub cron: CronChannelConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PetuniaConfig {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub database: DatabaseConfig,
    #[serde(default)]
    pub worker: WorkerConfig,
    #[serde(default)]
    pub compaction: CompactionConfig,
    #[serde(default)]
    pub sandbox: SandboxConfig,
    #[serde(default)]
    pub subagents: SubagentConfig,
    #[serde(default)]
    pub review: ReviewConfig,
    #[serde(default)]
    pub admin: AdminConfig,
    #[serde(default)]
    pub channels: ChannelsConfig,
    #[serde(default)]
    pub compat: CompatConfig,
    #[serde(default, alias = "mcp_servers")]
    pub mcp_packs: Vec<McpPackConfig>,
    pub roles: RolesModelConfig,
    pub auxiliary: AuxiliaryModelConfig,
    #[serde(default)]
    pub pricing: PricingTable,
    #[serde(default)]
    pub company_agents_md: String,
}

impl PetuniaConfig {
    pub fn from_toml_str(s: &str) -> Result<Self, ConfigError> {
        let cfg: Self = toml::from_str(s)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.worker.concurrency == 0 {
            return Err(ConfigError::Validation("worker.concurrency must be >= 1".into()));
        }
        if self.worker.heartbeat_seconds == 0
            || self.worker.heartbeat_seconds * 2 >= self.worker.lease_seconds
        {
            return Err(ConfigError::Validation(
                "worker.heartbeat_seconds must be > 0 and less than half of worker.lease_seconds"
                    .into(),
            ));
        }
        if !(0.1..=0.98).contains(&self.compaction.threshold) {
            return Err(ConfigError::Validation(
                "compaction.threshold must be between 0.1 and 0.98".into(),
            ));
        }
        if self.database.max_connections < 2 {
            return Err(ConfigError::Validation(
                "database.max_connections must be >= 2".into(),
            ));
        }
        if self.database.heartbeat_connections == 0 {
            return Err(ConfigError::Validation(
                "database.heartbeat_connections must be >= 1".into(),
            ));
        }
        if self.worker.stream_idle_timeout_seconds == 0 {
            return Err(ConfigError::Validation(
                "worker.stream_idle_timeout_seconds must be >= 1".into(),
            ));
        }
        if self.sandbox.is_ssh_enabled()
            && self.sandbox.pinned_host_public_key.trim().is_empty()
            && self.sandbox.host_key_env.trim().is_empty()
        {
            return Err(ConfigError::Validation(
                "sandbox.pinned_host_public_key or sandbox.host_key_env is required when sandbox is enabled".into(),
            ));
        }
        if self.subagents.max_children == 0 || self.subagents.max_children > 5 {
            return Err(ConfigError::Validation(
                "subagents.max_children must be between 1 and 5".into(),
            ));
        }
        if self.subagents.max_output_bytes < 28 {
            return Err(ConfigError::Validation(
                "subagents.max_output_bytes must be >= 28 (minimum valid JSON envelope size)".into(),
            ));
        }
        if self.compat.hermes_runs.enabled
            && self.compat.hermes_runs.api_key_env.trim().is_empty()
        {
            return Err(ConfigError::Validation(
                "compat.hermes_runs.api_key_env cannot be empty when hermes_runs is enabled".into(),
            ));
        }
        if let Some(max_c) = self.compat.hermes_runs.max_concurrent_runs
            && max_c == 0
        {
            return Err(ConfigError::Validation(
                "compat.hermes_runs.max_concurrent_runs must be >= 1 when set".into(),
            ));
        }
        if self.review.enabled && self.review.max_actions_per_run == 0 {
            return Err(ConfigError::Validation(
                "review.max_actions_per_run must be >= 1 when review is enabled".into(),
            ));
        }
        if self.admin.sse_heartbeat_seconds == 0 {
            return Err(ConfigError::Validation(
                "admin.sse_heartbeat_seconds must be >= 1".into(),
            ));
        }
        if self.channels.m365_mail.enabled
            && (self.channels.m365_mail.mailbox_upn.trim().is_empty()
                || self.channels.m365_mail.tenant_id.trim().is_empty()
                || self.channels.m365_mail.client_id.trim().is_empty())
        {
            return Err(ConfigError::Validation(
                "channels.m365_mail requires mailbox_upn, tenant_id, and client_id when enabled"
                    .into(),
            ));
        }
        if self.channels.teams_bot.enabled
            && (self.channels.teams_bot.app_id.trim().is_empty()
                || self.channels.teams_bot.allowed_tenant_ids.is_empty())
        {
            return Err(ConfigError::Validation(
                "channels.teams_bot requires app_id and non-empty allowed_tenant_ids when enabled"
                    .into(),
            ));
        }
        let mut pack_ids = std::collections::HashSet::new();
        for pack in &self.mcp_packs {
            if pack.id.trim().is_empty()
                || !pack
                    .id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            {
                return Err(ConfigError::Validation(format!(
                    "invalid mcp_packs.id '{}'",
                    pack.id
                )));
            }
            if !pack_ids.insert(pack.id.as_str()) {
                return Err(ConfigError::Validation(format!(
                    "duplicate mcp_packs.id '{}'",
                    pack.id
                )));
            }
            if pack.timeout_seconds == 0 {
                return Err(ConfigError::Validation(format!(
                    "mcp_packs[{}].timeout_seconds must be >= 1",
                    pack.id
                )));
            }
            if let Some(limit) = pack.daily_limit_units
                && limit <= 0
            {
                return Err(ConfigError::Validation(format!(
                    "mcp_packs[{}].daily_limit_units must be >= 1",
                    pack.id
                )));
            }
            if let Some(ref gk) = pack.guard_key
                && gk.trim().is_empty()
            {
                return Err(ConfigError::Validation(format!(
                    "mcp_packs[{}].guard_key cannot be empty or whitespace",
                    pack.id
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ApiProtocol;

    #[test]
    fn shipped_config_example_toml_parses_and_validates() {
        let raw = include_str!("../../../config.example.toml");
        let cfg = PetuniaConfig::from_toml_str(raw).expect("config.example.toml must parse");
        assert_eq!(cfg.roles.executive.api_protocol, ApiProtocol::OpenAiResponses);
        assert_eq!(cfg.roles.employee.api_protocol, ApiProtocol::OpenAiResponses);
        assert_eq!(cfg.auxiliary.compaction.api_protocol, ApiProtocol::OpenAiResponses);
        assert_eq!(cfg.auxiliary.review.api_protocol, ApiProtocol::OpenAiResponses);
    }

    #[test]
    fn all_api_protocol_serde_names_roundtrip() {
        for (wire, expected) in [
            ("\"openai_responses\"", ApiProtocol::OpenAiResponses),
            ("\"anthropic_messages\"", ApiProtocol::AnthropicMessages),
            ("\"google_gemini\"", ApiProtocol::GoogleGemini),
            ("\"openrouter_responses\"", ApiProtocol::OpenRouterResponses),
        ] {
            let parsed: ApiProtocol = serde_json::from_str(wire).unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(serde_json::to_string(&parsed).unwrap(), wire);
        }
    }
}
