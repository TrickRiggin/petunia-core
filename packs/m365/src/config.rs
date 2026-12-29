// SPDX-License-Identifier: MIT OR Apache-2.0

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Wildcard classifier for forbidden tenant-wide Entra application roles (`SPEC.md` §7.3).
/// Least-privilege deployments MUST use Exchange RBAC for Applications (NEVER Entra `Mail.*`)
/// and SharePoint `Sites.Selected` (NEVER `Sites.*.All` or `Files.*.All`).
pub fn is_forbidden_broad_entra_role(role: &str) -> bool {
    let lower = role.trim().to_ascii_lowercase();
    lower.starts_with("mail.")
        || (lower.starts_with("sites.") && lower.ends_with(".all"))
        || (lower.starts_with("files.") && lower.ends_with(".all"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MailboxAliasConfig {
    pub upn: String,
    #[serde(default = "default_true")]
    pub allow_draft: bool,
    #[serde(default)]
    pub allow_send: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SharePointAliasConfig {
    pub site_id: String,
    pub drive_id: String,
    /// Relative root folder inside the drive where writes/staging are strictly confined.
    #[serde(default = "default_staging_root")]
    pub staging_root: String,
    #[serde(default = "default_true")]
    pub allow_write: bool,
}

fn default_true() -> bool {
    true
}
fn default_staging_root() -> String {
    "PetuniaStaging".to_string()
}
fn default_bind_addr() -> String {
    "127.0.0.1:8765".to_string()
}
fn default_graph_base_url() -> String {
    "https://graph.microsoft.com/v1.0".to_string()
}
fn default_client_secret_env() -> String {
    "M365_CLIENT_SECRET".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct M365PackConfig {
    #[serde(default = "default_bind_addr")]
    pub bind_addr: String,
    pub tenant_id: String,
    pub client_id: String,
    #[serde(default = "default_client_secret_env")]
    pub client_secret_env: String,
    #[serde(default = "default_graph_base_url")]
    pub graph_base_url: String,
    #[serde(default)]
    pub token_url: Option<String>,
    /// Caller authentication (at least one of `caller_bearer_token_env` or Entra JWT MUST be set;
    /// zero anonymous binds allowed!).
    #[serde(default)]
    pub caller_bearer_token_env: Option<String>,
    #[serde(default)]
    pub caller_entra_jwks_url: Option<String>,
    #[serde(default)]
    pub caller_entra_issuer: Option<String>,
    #[serde(default)]
    pub caller_entra_audience: Option<String>,
    /// Refuses startup if broad tenant-wide Entra `Mail.*` / `Sites.*.All` scopes appear in Graph JWT `roles`.
    #[serde(default = "default_true")]
    pub strict_broad_scope_check: bool,
    /// Gates `mail_send_draft` registration & execution (default `false`; also enabled by `M365_ENABLE_SEND=true`).
    #[serde(default)]
    pub enable_send: bool,
    /// Opt-in executive sandbox read-only token staging (default `false` per `SPEC.md` §7.3).
    #[serde(default)]
    pub allow_exec_token_staging: bool,
    #[serde(default)]
    pub exec_ro_client_id: Option<String>,
    #[serde(default)]
    pub exec_ro_client_secret_env: Option<String>,
    #[serde(default)]
    pub mailboxes: BTreeMap<String, MailboxAliasConfig>,
    #[serde(default)]
    pub sharepoint_sites: BTreeMap<String, SharePointAliasConfig>,
}

impl M365PackConfig {
    pub fn from_toml_str(raw: &str) -> Result<Self, String> {
        let cfg: Self = toml::from_str(raw).map_err(|e| format!("invalid M365 pack TOML: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.strict_broad_scope_check {
            return Err(
                "strict_broad_scope_check cannot be disabled: packs/m365 enforces least-privilege Exchange RBAC + Sites.Selected"
                    .into(),
            );
        }
        if self.tenant_id.trim().is_empty() || self.client_id.trim().is_empty() {
            return Err("tenant_id and client_id are required".into());
        }
        if self.allow_exec_token_staging
            && (self.exec_ro_client_id.as_deref().unwrap_or("").trim().is_empty()
                || self
                    .exec_ro_client_secret_env
                    .as_deref()
                    .unwrap_or("")
                    .trim()
                    .is_empty())
        {
            return Err(
                "allow_exec_token_staging=true requires separate read-only exec_ro_client_id and exec_ro_client_secret_env"
                    .into(),
            );
        }
        for (alias, sp) in &self.sharepoint_sites {
            if sp.site_id.trim().is_empty() || sp.drive_id.trim().is_empty() {
                return Err(format!(
                    "sharepoint_sites.{alias} requires explicit site_id and drive_id"
                ));
            }
            validate_sp_relative_path(&sp.staging_root)
                .map_err(|e| format!("sharepoint_sites.{alias}.staging_root invalid: {e}"))?;
        }
        for (alias, mb) in &self.mailboxes {
            if !mb.upn.contains('@') {
                return Err(format!("mailboxes.{alias}.upn must be a valid UPN/email"));
            }
        }
        Ok(())
    }
}

/// Validates a relative SharePoint path segment list (blocking traversal, absolute paths,
/// backslashes, null bytes, or control characters).
pub fn validate_sp_relative_path(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim().trim_matches('/');
    if trimmed.is_empty() {
        return Err("path cannot be empty".into());
    }
    if trimmed.len() > 512
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || trimmed.chars().any(|c| c.is_control())
    {
        return Err("path contains forbidden characters or exceeds 512 chars".into());
    }
    let mut parts = Vec::new();
    for seg in trimmed.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(format!("forbidden path segment '{seg}'"));
        }
        parts.push(seg);
    }
    Ok(parts.join("/"))
}

/// Joins a validated user relative path strictly beneath the configured `staging_root`.
pub fn confine_to_staging_root(staging_root: &str, rel_path: &str) -> Result<String, String> {
    let root = validate_sp_relative_path(staging_root)?;
    let rel = validate_sp_relative_path(rel_path)?;
    Ok(format!("{root}/{rel}"))
}
