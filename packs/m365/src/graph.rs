// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::config::{
    confine_to_staging_root, is_forbidden_broad_entra_role, validate_sp_relative_path,
    M365PackConfig,
};
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine;
use petunia_channels::percent_encode_path_segment;
use petunia_types::{
    redact_sensitive_text_with_secrets, sanitize_safe_output_with_secrets, sha256_hex,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio::sync::RwLock;
use uuid::Uuid;

/// Microsoft Graph chunk upload alignment quantum (320 KiB) and recommended 5 MiB chunk size.
pub const GRAPH_UPLOAD_ALIGNMENT_BYTES: u64 = 327_680; // 320 KiB
pub const GRAPH_UPLOAD_DEFAULT_CHUNK_BYTES: u64 = 16 * GRAPH_UPLOAD_ALIGNMENT_BYTES; // 5 MiB = 5_242_880

#[derive(Debug, Error)]
pub enum GraphError {
    #[error("invalid argument: {0}")]
    InvalidInput(String),
    #[error("forbidden broad Entra application roles detected in Graph token: {0:?}")]
    BroadScopesDetected(Vec<String>),
    #[error("upload conflict (HTTP 409/412): {0}")]
    Conflict(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("Graph HTTP error ({status}): {message}")]
    Http { status: u16, message: String },
    #[error("Graph transport error: {0}")]
    Transport(String),
}

/// Inspects a JWT access token's `roles` claim (without logging the token!) and returns any
/// forbidden tenant-wide broad scopes (`Mail.*`, `Sites.*.All`, `Files.*.All`).
/// Handles both unpadded and `=`-padded base64url JWT segments, failing closed on malformed JWTs.
pub fn detect_broad_entra_roles(access_token: &str) -> Result<Vec<String>, GraphError> {
    let mut parts = access_token.trim().split('.');
    let Some(_hdr) = parts.next() else {
        return Err(GraphError::Transport("malformed Graph JWT (missing header)".into()));
    };
    let Some(payload_b64) = parts.next() else {
        return Err(GraphError::Transport("malformed Graph JWT (missing payload)".into()));
    };
    let Some(_sig) = parts.next() else {
        return Err(GraphError::Transport("malformed Graph JWT (missing signature)".into()));
    };
    let clean_b64 = payload_b64.trim_end_matches('=');
    let bytes = URL_SAFE_NO_PAD
        .decode(clean_b64)
        .map_err(|_| GraphError::Transport("malformed Graph JWT payload base64".into()))?;
    let claims = serde_json::from_slice::<Value>(&bytes)
        .map_err(|_| GraphError::Transport("malformed Graph JWT claims JSON".into()))?;
    let Some(roles) = claims.get("roles").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut forbidden = Vec::new();
    for r in roles {
        if let Some(s) = r.as_str()
            && is_forbidden_broad_entra_role(s)
        {
            forbidden.push(s.to_string());
        }
    }
    forbidden.sort();
    forbidden.dedup();
    Ok(forbidden)
}

struct CachedToken {
    access_token: String,
    expires_at: Instant,
}

/// Server-side upload session holding the signed Microsoft Graph `uploadUrl` strictly in memory
/// (NEVER returned to the model or transcripts, `SPEC.md` §§7.3, 10.3!).
struct ActiveUploadSession {
    upload_url: String,
    site_alias: String,
    full_path: String,
    total_size: u64,
    expected_sha256: String,
    bytes_uploaded: u64,
    in_flight: bool,
    hasher: Sha256,
    last_item_response: Option<Value>,
}

struct InFlightGuard {
    uploads: Arc<Mutex<HashMap<String, ActiveUploadSession>>>,
    session_id: String,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if let Ok(mut map) = self.uploads.lock()
            && let Some(sess) = map.get_mut(&self.session_id)
        {
            sess.in_flight = false;
        }
    }
}

#[derive(Clone)]
pub struct GraphClient {
    pub config: Arc<M365PackConfig>,
    http: reqwest::Client,
    client_secret: String,
    extra_secrets: Vec<String>,
    token_cache: Arc<RwLock<Option<CachedToken>>>,
    uploads: Arc<Mutex<HashMap<String, ActiveUploadSession>>>,
}

impl GraphClient {
    pub fn new(
        config: Arc<M365PackConfig>,
        http: reqwest::Client,
        client_secret: String,
    ) -> Self {
        Self::with_extra_secrets(config, http, client_secret, Vec::new())
    }

    pub fn with_extra_secrets(
        config: Arc<M365PackConfig>,
        http: reqwest::Client,
        client_secret: String,
        extra_secrets: Vec<String>,
    ) -> Self {
        Self {
            config,
            http,
            client_secret,
            extra_secrets,
            token_cache: Arc::new(RwLock::new(None)),
            uploads: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn collect_secrets<'a>(&'a self, ephemeral: &'a [&'a str]) -> Vec<&'a str> {
        let mut secrets = Vec::with_capacity(1 + self.extra_secrets.len() + ephemeral.len());
        if !self.client_secret.is_empty() {
            secrets.push(self.client_secret.as_str());
        }
        for s in &self.extra_secrets {
            if !s.is_empty() {
                secrets.push(s.as_str());
            }
        }
        for s in ephemeral {
            if !s.is_empty() {
                secrets.push(*s);
            }
        }
        secrets
    }

    pub fn redact_error(&self, raw: &str) -> String {
        self.redact_str(raw, &[])
    }

    fn redact_str(&self, raw: &str, ephemeral: &[&str]) -> String {
        let secrets = self.collect_secrets(ephemeral);
        redact_sensitive_text_with_secrets(raw, &secrets)
    }

    fn sanitize_json(&self, val: &Value, ephemeral: &[&str]) -> Value {
        let secrets = self.collect_secrets(ephemeral);
        sanitize_safe_output_with_secrets(val, &secrets)
    }

    /// Acquires an app-only Graph token and unconditionally enforces least-privilege scope
    /// checking (`SPEC.md` §7.3): refuses any `Mail.*`, `Sites.*.All`, or `Files.*.All` role.
    pub async fn startup_scope_check(&self) -> Result<(), GraphError> {
        let tok = self.acquire_token().await?;
        let forbidden = detect_broad_entra_roles(&tok)?;
        if !forbidden.is_empty() {
            return Err(GraphError::BroadScopesDetected(forbidden));
        }
        Ok(())
    }

    async fn acquire_token(&self) -> Result<String, GraphError> {
        {
            let guard = self.token_cache.read().await;
            if let Some(ref c) = *guard
                && Instant::now() + Duration::from_secs(60) < c.expires_at
            {
                return Ok(c.access_token.clone());
            }
        }
        let token_url = self.config.token_url.clone().unwrap_or_else(|| {
            format!(
                "https://login.microsoftonline.com/{}/oauth2/v2.0/token",
                percent_encode_path_segment(&self.config.tenant_id)
            )
        });
        let resp = self
            .http
            .post(&token_url)
            .form(&[
                ("grant_type", "client_credentials"),
                ("client_id", self.config.client_id.as_str()),
                ("client_secret", self.client_secret.as_str()),
                ("scope", "https://graph.microsoft.com/.default"),
            ])
            .timeout(Duration::from_secs(15))
            .send()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[])))?;
        let status = resp.status().as_u16();
        if !resp.status().is_success() {
            return Err(GraphError::Http {
                status,
                message: "failed to acquire Graph OAuth token".into(),
            });
        }
        let val: Value = resp
            .json()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[])))?;
        let access_token = val
            .get("access_token")
            .and_then(Value::as_str)
            .ok_or_else(|| GraphError::Transport("missing access_token".into()))?
            .to_string();
        let expires_in = val
            .get("expires_in")
            .and_then(Value::as_u64)
            .unwrap_or(3600)
            .max(120);

        let forbidden = detect_broad_entra_roles(&access_token)?;
        if !forbidden.is_empty() {
            return Err(GraphError::BroadScopesDetected(forbidden));
        }

        let mut guard = self.token_cache.write().await;
        *guard = Some(CachedToken {
            access_token: access_token.clone(),
            expires_at: Instant::now() + Duration::from_secs(expires_in),
        });
        Ok(access_token)
    }

    fn graph_base(&self) -> &str {
        self.config.graph_base_url.trim_end_matches('/')
    }

    fn resolve_mailbox(&self, alias: &str) -> Result<&crate::config::MailboxAliasConfig, GraphError> {
        self.config
            .mailboxes
            .get(alias.trim())
            .ok_or_else(|| GraphError::InvalidInput(format!("unknown mailbox alias '{alias}'")))
    }

    fn resolve_site(&self, alias: &str) -> Result<&crate::config::SharePointAliasConfig, GraphError> {
        self.config
            .sharepoint_sites
            .get(alias.trim())
            .ok_or_else(|| GraphError::InvalidInput(format!("unknown SharePoint alias '{alias}'")))
    }

    async fn parse_graph_json(
        &self,
        resp: reqwest::Response,
        ephemeral_secrets: &[&str],
    ) -> Result<Value, GraphError> {
        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), ephemeral_secrets)))?;
        if status.is_success() {
            if text.trim().is_empty() {
                return Ok(json!({"ok": true}));
            }
            let val: Value =
                serde_json::from_str(&text).unwrap_or_else(|_| json!({"raw": text}));
            return Ok(self.sanitize_json(&val, ephemeral_secrets));
        }
        let clean_msg = self.redact_str(&text, ephemeral_secrets);
        match status.as_u16() {
            404 => Err(GraphError::NotFound(clean_msg)),
            409 | 412 => Err(GraphError::Conflict(clean_msg)),
            code => Err(GraphError::Http {
                status: code,
                message: clean_msg,
            }),
        }
    }

    // =========================================================================
    // Exchange RBAC Mail Tools (`/users/{upn}/...` strictly via explicit aliases)
    // =========================================================================

    pub fn get_context(&self) -> Value {
        let mailboxes: Vec<Value> = self
            .config
            .mailboxes
            .iter()
            .map(|(alias, m)| {
                json!({
                    "alias": alias,
                    "upn": m.upn,
                    "allow_draft": m.allow_draft,
                    "allow_send": self.config.enable_send && m.allow_send,
                })
            })
            .collect();
        let sites: Vec<Value> = self
            .config
            .sharepoint_sites
            .iter()
            .map(|(alias, s)| {
                json!({
                    "alias": alias,
                    "site_id": s.site_id,
                    "drive_id": s.drive_id,
                    "staging_root": s.staging_root,
                    "allow_write": s.allow_write,
                })
            })
            .collect();
        json!({
            "mailboxes": mailboxes,
            "sharepoint_sites": sites,
            "mail_send_enabled": self.config.enable_send,
            "exec_token_staging_enabled": self.config.allow_exec_token_staging,
            "upload_chunk_alignment_bytes": GRAPH_UPLOAD_ALIGNMENT_BYTES,
            "upload_recommended_chunk_bytes": GRAPH_UPLOAD_DEFAULT_CHUNK_BYTES,
        })
    }

    pub async fn mail_list_messages(
        &self,
        mailbox_alias: &str,
        folder: &str,
        top: u32,
    ) -> Result<Value, GraphError> {
        let mb = self.resolve_mailbox(mailbox_alias)?;
        let safe_folder = folder.trim();
        if safe_folder.is_empty()
            || !safe_folder
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(GraphError::InvalidInput("invalid mail folder name".into()));
        }
        let tok = self.acquire_token().await?;
        let url = format!(
            "{}/users/{}/mailFolders/{}/messages?$top={}&$select=id,subject,from,receivedDateTime,hasAttachments,internetMessageId,conversationId",
            self.graph_base(),
            percent_encode_path_segment(&mb.upn),
            safe_folder,
            top.clamp(1, 50)
        );
        let resp = self
            .http
            .get(&url)
            .bearer_auth(&tok)
            .header("Prefer", r#"IdType="ImmutableId""#)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[&tok])))?;
        self.parse_graph_json(resp, &[&tok]).await
    }

    pub async fn mail_get_message(
        &self,
        mailbox_alias: &str,
        message_id: &str,
    ) -> Result<Value, GraphError> {
        let mb = self.resolve_mailbox(mailbox_alias)?;
        let mid = validate_graph_id(message_id, "message_id")?;
        let tok = self.acquire_token().await?;
        let url = format!(
            "{}/users/{}/messages/{}",
            self.graph_base(),
            percent_encode_path_segment(&mb.upn),
            percent_encode_path_segment(mid),
        );
        let resp = self
            .http
            .get(&url)
            .bearer_auth(&tok)
            .header("Prefer", r#"IdType="ImmutableId""#)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[&tok])))?;
        self.parse_graph_json(resp, &[&tok]).await
    }

    pub async fn mail_list_attachments(
        &self,
        mailbox_alias: &str,
        message_id: &str,
    ) -> Result<Value, GraphError> {
        let mb = self.resolve_mailbox(mailbox_alias)?;
        let mid = validate_graph_id(message_id, "message_id")?;
        let tok = self.acquire_token().await?;
        let url = format!(
            "{}/users/{}/messages/{}/attachments?$select=id,name,contentType,size,isInline",
            self.graph_base(),
            percent_encode_path_segment(&mb.upn),
            percent_encode_path_segment(mid),
        );
        let resp = self
            .http
            .get(&url)
            .bearer_auth(&tok)
            .header("Prefer", r#"IdType="ImmutableId""#)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[&tok])))?;
        self.parse_graph_json(resp, &[&tok]).await
    }

    pub async fn mail_create_draft(
        &self,
        mailbox_alias: &str,
        to: &[String],
        subject: &str,
        body_text: &str,
    ) -> Result<Value, GraphError> {
        let mb = self.resolve_mailbox(mailbox_alias)?;
        if !mb.allow_draft {
            return Err(GraphError::InvalidInput(format!(
                "mailbox alias '{mailbox_alias}' does not allow draft creation"
            )));
        }
        if to.is_empty() || to.iter().any(|r| !r.contains('@')) {
            return Err(GraphError::InvalidInput(
                "at least one valid recipient email is required".into(),
            ));
        }
        let tok = self.acquire_token().await?;
        let url = format!(
            "{}/users/{}/messages",
            self.graph_base(),
            percent_encode_path_segment(&mb.upn)
        );
        let recipients: Vec<Value> = to
            .iter()
            .map(|addr| json!({"emailAddress": {"address": addr.trim()}}))
            .collect();
        let payload = json!({
            "subject": subject,
            "body": {"contentType": "Text", "content": body_text},
            "toRecipients": recipients,
        });
        let resp = self
            .http
            .post(&url)
            .bearer_auth(&tok)
            .header("Prefer", r#"IdType="ImmutableId""#)
            .json(&payload)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[&tok])))?;
        let mut out = self.parse_graph_json(resp, &[&tok]).await?;
        if let Some(id) = out.get("id").and_then(Value::as_str).map(ToString::to_string)
            && let Some(obj) = out.as_object_mut()
        {
            obj.insert("receipt_id".into(), Value::String(id));
        }
        Ok(out)
    }

    pub async fn mail_send_draft(
        &self,
        mailbox_alias: &str,
        draft_id: &str,
    ) -> Result<Value, GraphError> {
        if !self.config.enable_send {
            return Err(GraphError::InvalidInput(
                "mail_send_draft is disabled (set M365_ENABLE_SEND=true to enable)".into(),
            ));
        }
        let mb = self.resolve_mailbox(mailbox_alias)?;
        if !mb.allow_send {
            return Err(GraphError::InvalidInput(format!(
                "mailbox alias '{mailbox_alias}' does not allow sending mail"
            )));
        }
        let did = validate_graph_id(draft_id, "draft_id")?;
        let tok = self.acquire_token().await?;
        let url = format!(
            "{}/users/{}/messages/{}/send",
            self.graph_base(),
            percent_encode_path_segment(&mb.upn),
            percent_encode_path_segment(did),
        );
        let resp = self
            .http
            .post(&url)
            .bearer_auth(&tok)
            .header("Prefer", r#"IdType="ImmutableId""#)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[&tok])))?;
        let _ = self.parse_graph_json(resp, &[&tok]).await?;
        Ok(json!({
            "sent": true,
            "mailbox_alias": mailbox_alias,
            "draft_id": did,
            "receipt_id": format!("mail_sent_{did}"),
            "outbound_message_count": 1,
        }))
    }

    // =========================================================================
    // SharePoint `Sites.Selected` Tools (explicit siteId/driveId/stagingRoot aliases ONLY)
    // =========================================================================

    pub async fn sp_list_libraries(&self, site_alias: &str) -> Result<Value, GraphError> {
        let sp = self.resolve_site(site_alias)?;
        let tok = self.acquire_token().await?;
        let url = format!(
            "{}/sites/{}/drives?$select=id,name,driveType,webUrl",
            self.graph_base(),
            percent_encode_path_segment(&sp.site_id),
        );
        let resp = self
            .http
            .get(&url)
            .bearer_auth(&tok)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[&tok])))?;
        self.parse_graph_json(resp, &[&tok]).await
    }

    pub async fn sp_list_children(
        &self,
        site_alias: &str,
        relative_path: Option<&str>,
    ) -> Result<Value, GraphError> {
        let sp = self.resolve_site(site_alias)?;
        let tok = self.acquire_token().await?;
        let url = match relative_path.map(str::trim).filter(|s| !s.is_empty()) {
            Some(rel) => {
                let clean = validate_sp_relative_path(rel).map_err(GraphError::InvalidInput)?;
                format!(
                    "{}/sites/{}/drives/{}/root:/{}:/children?$select=id,name,size,eTag,folder,file,lastModifiedDateTime",
                    self.graph_base(),
                    percent_encode_path_segment(&sp.site_id),
                    percent_encode_path_segment(&sp.drive_id),
                    encode_sp_path(&clean),
                )
            }
            None => format!(
                "{}/sites/{}/drives/{}/root/children?$select=id,name,size,eTag,folder,file,lastModifiedDateTime",
                self.graph_base(),
                percent_encode_path_segment(&sp.site_id),
                percent_encode_path_segment(&sp.drive_id),
            ),
        };
        let resp = self
            .http
            .get(&url)
            .bearer_auth(&tok)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[&tok])))?;
        self.parse_graph_json(resp, &[&tok]).await
    }

    pub async fn sp_get_item(
        &self,
        site_alias: &str,
        relative_path: &str,
    ) -> Result<Value, GraphError> {
        let sp = self.resolve_site(site_alias)?;
        let clean = validate_sp_relative_path(relative_path).map_err(GraphError::InvalidInput)?;
        let tok = self.acquire_token().await?;
        let url = format!(
            "{}/sites/{}/drives/{}/root:/{}?$select=id,name,size,eTag,folder,file,lastModifiedDateTime,webUrl",
            self.graph_base(),
            percent_encode_path_segment(&sp.site_id),
            percent_encode_path_segment(&sp.drive_id),
            encode_sp_path(&clean),
        );
        let resp = self
            .http
            .get(&url)
            .bearer_auth(&tok)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[&tok])))?;
        self.parse_graph_json(resp, &[&tok]).await
    }

    pub async fn sp_create_folder(
        &self,
        site_alias: &str,
        parent_relative_path: Option<&str>,
        folder_name: &str,
    ) -> Result<Value, GraphError> {
        let sp = self.resolve_site(site_alias)?;
        if !sp.allow_write {
            return Err(GraphError::InvalidInput(format!(
                "SharePoint alias '{site_alias}' is read-only"
            )));
        }
        let clean_name = validate_sp_relative_path(folder_name).map_err(GraphError::InvalidInput)?;
        if clean_name.contains('/') {
            return Err(GraphError::InvalidInput(
                "folder_name must be a single folder name".into(),
            ));
        }
        let full_parent = match parent_relative_path.map(str::trim).filter(|s| !s.is_empty()) {
            Some(rel) => {
                confine_to_staging_root(&sp.staging_root, rel).map_err(GraphError::InvalidInput)?
            }
            None => validate_sp_relative_path(&sp.staging_root).map_err(GraphError::InvalidInput)?,
        };
        let tok = self.acquire_token().await?;
        let url = format!(
            "{}/sites/{}/drives/{}/root:/{}:/children",
            self.graph_base(),
            percent_encode_path_segment(&sp.site_id),
            percent_encode_path_segment(&sp.drive_id),
            encode_sp_path(&full_parent),
        );
        let body = json!({
            "name": clean_name,
            "folder": {},
            "@microsoft.graph.conflictBehavior": "fail",
        });
        let resp = self
            .http
            .post(&url)
            .bearer_auth(&tok)
            .json(&body)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[&tok])))?;
        let mut out = self.parse_graph_json(resp, &[&tok]).await?;
        if let Some(id) = out.get("id").and_then(Value::as_str).map(ToString::to_string)
            && let Some(obj) = out.as_object_mut()
        {
            obj.insert("receipt_id".into(), Value::String(id));
        }
        Ok(out)
    }

    /// Single-shot small file staging (<= 4 MiB) strictly confined to `staging_root`,
    /// defaulting to `conflictBehavior: "fail"` and requiring `If-Match` eTag when `overwrite = true`!
    pub async fn sp_stage_file(
        &self,
        site_alias: &str,
        relative_path: &str,
        content_base64: &str,
        expected_sha256: Option<&str>,
        overwrite: bool,
        if_match_etag: Option<&str>,
    ) -> Result<Value, GraphError> {
        let sp = self.resolve_site(site_alias)?;
        if !sp.allow_write {
            return Err(GraphError::InvalidInput(format!(
                "SharePoint alias '{site_alias}' is read-only"
            )));
        }
        if overwrite && if_match_etag.map(str::trim).unwrap_or("").is_empty() {
            return Err(GraphError::InvalidInput(
                "overwrite=true requires an explicit if_match_etag (`If-Match` concurrency guard)"
                    .into(),
            ));
        }
        let bytes = STANDARD
            .decode(content_base64.trim())
            .map_err(|_| GraphError::InvalidInput("invalid base64 content".into()))?;
        if bytes.len() > 4 * 1024 * 1024 {
            return Err(GraphError::InvalidInput(
                "file exceeds 4 MiB; use sp_upload_begin/sp_upload_chunk/sp_upload_commit".into(),
            ));
        }
        let actual_sha = sha256_hex(&bytes);
        if let Some(exp) = expected_sha256.map(str::trim).filter(|s| !s.is_empty())
            && !actual_sha.eq_ignore_ascii_case(exp)
        {
            return Err(GraphError::InvalidInput(format!(
                "SHA-256 mismatch: expected {exp}, computed {actual_sha}"
            )));
        }

        let full_path = confine_to_staging_root(&sp.staging_root, relative_path)
            .map_err(GraphError::InvalidInput)?;
        let conflict_behavior = if overwrite { "replace" } else { "fail" };
        let tok = self.acquire_token().await?;
        let url = format!(
            "{}/sites/{}/drives/{}/root:/{}:/content?@microsoft.graph.conflictBehavior={}",
            self.graph_base(),
            percent_encode_path_segment(&sp.site_id),
            percent_encode_path_segment(&sp.drive_id),
            encode_sp_path(&full_path),
            conflict_behavior
        );
        let mut req = self
            .http
            .put(&url)
            .bearer_auth(&tok)
            .header(http::header::CONTENT_TYPE, "application/octet-stream")
            .body(bytes)
            .timeout(Duration::from_secs(60));
        if overwrite && let Some(etag) = if_match_etag.map(str::trim).filter(|s| !s.is_empty()) {
            req = req.header(http::header::IF_MATCH, etag);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[&tok])))?;
        let mut out = self.parse_graph_json(resp, &[&tok]).await?;
        if let Some(obj) = out.as_object_mut() {
            obj.insert("sha256".into(), Value::String(actual_sha));
            obj.insert("staged_path".into(), Value::String(full_path));
            if let Some(id) = obj.get("id").and_then(Value::as_str).map(ToString::to_string) {
                obj.insert("receipt_id".into(), Value::String(id));
            }
        }
        Ok(out)
    }

    /// Starts a chunked Graph upload session (`SPEC.md` §7.3):
    /// - Confines target path under `staging_root`
    /// - Defaults `conflictBehavior` to `"fail"`; requires `if_match_etag` when `overwrite = true`
    /// - Stores Graph's signed `uploadUrl` STRICTLY server-side (NEVER returned in tool output!)
    pub async fn sp_upload_begin(
        &self,
        site_alias: &str,
        relative_path: &str,
        total_size: u64,
        expected_sha256: &str,
        overwrite: bool,
        if_match_etag: Option<&str>,
    ) -> Result<Value, GraphError> {
        let sp = self.resolve_site(site_alias)?;
        if !sp.allow_write {
            return Err(GraphError::InvalidInput(format!(
                "SharePoint alias '{site_alias}' is read-only"
            )));
        }
        if total_size == 0 || total_size > 250 * 1024 * 1024 {
            return Err(GraphError::InvalidInput(
                "total_size must be between 1 byte and 250 MiB".into(),
            ));
        }
        let exp_sha = expected_sha256.trim().to_ascii_lowercase();
        if exp_sha.len() != 64 || !exp_sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(GraphError::InvalidInput(
                "expected_sha256 must be a 64-char hex SHA-256 digest".into(),
            ));
        }
        if overwrite && if_match_etag.map(str::trim).unwrap_or("").is_empty() {
            return Err(GraphError::InvalidInput(
                "overwrite=true requires an explicit if_match_etag (`If-Match` concurrency guard)"
                    .into(),
            ));
        }

        let full_path = confine_to_staging_root(&sp.staging_root, relative_path)
            .map_err(GraphError::InvalidInput)?;
        let conflict_behavior = if overwrite { "replace" } else { "fail" };
        let tok = self.acquire_token().await?;
        let url = format!(
            "{}/sites/{}/drives/{}/root:/{}:/createUploadSession",
            self.graph_base(),
            percent_encode_path_segment(&sp.site_id),
            percent_encode_path_segment(&sp.drive_id),
            encode_sp_path(&full_path),
        );
        let body = json!({
            "item": {
                "@microsoft.graph.conflictBehavior": conflict_behavior
            }
        });
        let mut req = self
            .http
            .post(&url)
            .bearer_auth(&tok)
            .json(&body)
            .timeout(Duration::from_secs(30));
        if overwrite && let Some(etag) = if_match_etag.map(str::trim).filter(|s| !s.is_empty()) {
            req = req.header(http::header::IF_MATCH, etag);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[&tok])))?;
        let status = resp.status();
        let raw_text = resp
            .text()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[&tok])))?;
        if !status.is_success() {
            let clean_msg = self.redact_str(&raw_text, &[&tok]);
            return match status.as_u16() {
                404 => Err(GraphError::NotFound(clean_msg)),
                409 | 412 => Err(GraphError::Conflict(clean_msg)),
                code => Err(GraphError::Http {
                    status: code,
                    message: clean_msg,
                }),
            };
        }
        let raw_val: Value = serde_json::from_str(&raw_text)
            .map_err(|e| GraphError::Transport(format!("invalid createUploadSession JSON: {e}")))?;
        let upload_url = raw_val
            .get("uploadUrl")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                GraphError::Transport("Graph createUploadSession missing uploadUrl".into())
            })?
            .to_string();

        let session_id = format!("up_{}", Uuid::now_v7().simple());
        {
            let mut map = self.uploads.lock().unwrap_or_else(|e| e.into_inner());
            map.insert(
                session_id.clone(),
                ActiveUploadSession {
                    upload_url,
                    site_alias: site_alias.to_string(),
                    full_path: full_path.clone(),
                    total_size,
                    expected_sha256: exp_sha,
                    bytes_uploaded: 0,
                    in_flight: false,
                    hasher: Sha256::new(),
                    last_item_response: None,
                },
            );
        }

        // NEVER return `uploadUrl` — only the opaque server-side `upload_session_id`!
        Ok(json!({
            "upload_session_id": session_id,
            "site_alias": site_alias,
            "staged_path": full_path,
            "total_size": total_size,
            "conflict_behavior": conflict_behavior,
            "chunk_alignment_bytes": GRAPH_UPLOAD_ALIGNMENT_BYTES,
            "recommended_chunk_bytes": GRAPH_UPLOAD_DEFAULT_CHUNK_BYTES,
        }))
    }

    /// Uploads one sequential 320-KiB-aligned (or final) chunk to Graph using the server-side
    /// stored `uploadUrl`. Verifies final streaming SHA-256 BEFORE sending the final chunk so a
    /// corrupted byte stream is aborted rather than committed into SharePoint!
    pub async fn sp_upload_chunk(
        &self,
        upload_session_id: &str,
        offset: u64,
        chunk_base64: &str,
    ) -> Result<Value, GraphError> {
        let bytes = STANDARD
            .decode(chunk_base64.trim())
            .map_err(|_| GraphError::InvalidInput("invalid base64 chunk".into()))?;
        if bytes.is_empty() {
            return Err(GraphError::InvalidInput("chunk cannot be empty".into()));
        }
        let chunk_len = bytes.len() as u64;

        let (upload_url, total_size, sha_mismatch_to_abort) = {
            let mut map = self.uploads.lock().unwrap_or_else(|e| e.into_inner());
            let sess = map.get_mut(upload_session_id).ok_or_else(|| {
                GraphError::NotFound(format!("unknown upload_session_id '{upload_session_id}'"))
            })?;
            if sess.in_flight {
                return Err(GraphError::Conflict(
                    "another upload chunk is already in flight for this session".into(),
                ));
            }
            if offset != sess.bytes_uploaded {
                return Err(GraphError::InvalidInput(format!(
                    "chunk offset {offset} does not match expected sequential offset {}",
                    sess.bytes_uploaded
                )));
            }
            let end_exclusive = offset
                .checked_add(chunk_len)
                .ok_or_else(|| GraphError::InvalidInput("chunk offset overflow".into()))?;
            if end_exclusive > sess.total_size {
                return Err(GraphError::InvalidInput(format!(
                    "chunk exceeds declared total_size {}",
                    sess.total_size
                )));
            }
            let is_final = end_exclusive == sess.total_size;
            if !is_final && !chunk_len.is_multiple_of(GRAPH_UPLOAD_ALIGNMENT_BYTES) {
                return Err(GraphError::InvalidInput(format!(
                    "non-final chunk length {chunk_len} must be a multiple of 320 KiB ({GRAPH_UPLOAD_ALIGNMENT_BYTES} bytes)"
                )));
            }

            // Pre-verify final SHA-256 BEFORE uploading the final chunk so corrupt payloads NEVER commit!
            let mut mismatch = None;
            if is_final {
                let mut probe = sess.hasher.clone();
                probe.update(&bytes);
                let computed = hex::encode(probe.finalize());
                if !computed.eq_ignore_ascii_case(&sess.expected_sha256) {
                    mismatch = Some((sess.expected_sha256.clone(), computed));
                }
            }
            sess.in_flight = true;
            (sess.upload_url.clone(), sess.total_size, mismatch)
        };

        let _guard = InFlightGuard {
            uploads: self.uploads.clone(),
            session_id: upload_session_id.to_string(),
        };

        if let Some((expected, computed)) = sha_mismatch_to_abort {
            {
                let mut map = self.uploads.lock().unwrap_or_else(|e| e.into_inner());
                map.remove(upload_session_id);
            }
            let _ = self
                .http
                .delete(&upload_url)
                .timeout(Duration::from_secs(15))
                .send()
                .await;
            return Err(GraphError::InvalidInput(format!(
                "SHA-256 verification failed before final chunk commit (session aborted): expected {expected}, computed {computed}"
            )));
        }

        let range_end = offset + chunk_len - 1;
        let content_range = format!("bytes {offset}-{range_end}/{total_size}");
        let resp = self
            .http
            .put(&upload_url)
            .header(http::header::CONTENT_LENGTH, chunk_len.to_string())
            .header(http::header::CONTENT_RANGE, &content_range)
            .body(bytes.clone())
            .timeout(Duration::from_secs(120))
            .send()
            .await
            .map_err(|e| GraphError::Transport(self.redact_str(&e.to_string(), &[&upload_url])))?;
        let parsed = self.parse_graph_json(resp, &[&upload_url]).await?;

        let new_uploaded = {
            let mut map = self.uploads.lock().unwrap_or_else(|e| e.into_inner());
            let sess = map.get_mut(upload_session_id).ok_or_else(|| {
                GraphError::NotFound(format!("upload_session_id '{upload_session_id}' vanished"))
            })?;
            sess.hasher.update(&bytes);
            sess.bytes_uploaded = offset + chunk_len;
            if sess.bytes_uploaded == sess.total_size {
                sess.last_item_response = Some(parsed);
            }
            sess.bytes_uploaded
        };

        Ok(json!({
            "upload_session_id": upload_session_id,
            "bytes_uploaded": new_uploaded,
            "total_size": total_size,
            "complete_ready": new_uploaded == total_size,
        }))
    }

    /// Verifies exact total size + streaming SHA-256 across all uploaded chunks and closes the
    /// server-side upload session, returning the DriveItem receipt metadata (never `uploadUrl`).
    pub async fn sp_upload_commit(&self, upload_session_id: &str) -> Result<Value, GraphError> {
        let sess = {
            let mut map = self.uploads.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(upload_session_id)
                && existing.in_flight
            {
                return Err(GraphError::Conflict(
                    "upload chunk is currently in flight; wait before committing".into(),
                ));
            }
            map.remove(upload_session_id).ok_or_else(|| {
                GraphError::NotFound(format!("unknown upload_session_id '{upload_session_id}'"))
            })?
        };
        if sess.bytes_uploaded != sess.total_size {
            let _ = self
                .http
                .delete(&sess.upload_url)
                .timeout(Duration::from_secs(15))
                .send()
                .await;
            return Err(GraphError::InvalidInput(format!(
                "upload incomplete: uploaded {} of {} bytes",
                sess.bytes_uploaded, sess.total_size
            )));
        }
        let actual_sha = hex::encode(sess.hasher.finalize());
        if !actual_sha.eq_ignore_ascii_case(&sess.expected_sha256) {
            return Err(GraphError::InvalidInput(format!(
                "SHA-256 verification failed on commit: expected {}, computed {actual_sha}",
                sess.expected_sha256
            )));
        }

        let mut item = sess
            .last_item_response
            .unwrap_or_else(|| json!({"committed": true}));
        if let Some(obj) = item.as_object_mut() {
            obj.insert("site_alias".into(), Value::String(sess.site_alias));
            obj.insert("staged_path".into(), Value::String(sess.full_path));
            obj.insert("sha256".into(), Value::String(actual_sha));
            obj.insert("bytes_uploaded".into(), json!(sess.bytes_uploaded));
            if let Some(id) = obj.get("id").and_then(Value::as_str).map(ToString::to_string) {
                obj.insert("receipt_id".into(), Value::String(id));
            }
        }
        Ok(self.sanitize_json(&item, &[&sess.upload_url]))
    }

    /// Cancels an active Graph upload session (`DELETE uploadUrl`) and removes it from server memory.
    pub async fn sp_upload_abort(&self, upload_session_id: &str) -> Result<Value, GraphError> {
        let sess = {
            let mut map = self.uploads.lock().unwrap_or_else(|e| e.into_inner());
            map.remove(upload_session_id).ok_or_else(|| {
                GraphError::NotFound(format!("unknown upload_session_id '{upload_session_id}'"))
            })?
        };
        let _ = self
            .http
            .delete(&sess.upload_url)
            .timeout(Duration::from_secs(15))
            .send()
            .await;
        Ok(json!({
            "upload_session_id": upload_session_id,
            "aborted": true,
        }))
    }
}

fn encode_sp_path(clean_rel: &str) -> String {
    clean_rel
        .split('/')
        .map(percent_encode_path_segment)
        .collect::<Vec<_>>()
        .join("/")
}

fn validate_graph_id<'a>(raw: &'a str, field: &str) -> Result<&'a str, GraphError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > 256
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(GraphError::InvalidInput(format!("invalid {field}")));
    }
    Ok(trimmed)
}
