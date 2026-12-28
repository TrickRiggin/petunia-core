// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::message::ModelSpec;
use crate::pricing::PricingTable;
use serde::{Deserialize, Serialize};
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

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            role: ServerRole::All,
            bind_addr: default_bind_addr(),
            graceful_drain_seconds: default_graceful_drain(),
            embedded_ui_enabled: true,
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
pub struct PetuniaConfig {
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub database: DatabaseConfig,
    #[serde(default)]
    pub worker: WorkerConfig,
    #[serde(default)]
    pub compaction: CompactionConfig,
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
