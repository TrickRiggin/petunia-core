// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::jwt::percent_encode_path_segment;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use petunia_db::{DbError, EnqueueRequestInput, PetuniaDb};
use petunia_types::{normalize_email, redact_sensitive_text_with_secrets, M365MailIntakeConfig};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Duration;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};
use uuid::Uuid;

#[derive(Debug, Clone, Deserialize)]
pub struct GraphEmailAddress {
    pub address: Option<String>,
    #[allow(dead_code)]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GraphRecipient {
    #[serde(rename = "emailAddress")]
    pub email_address: Option<GraphEmailAddress>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GraphInternetHeader {
    pub name: String,
    pub value: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GraphMessageBody {
    #[allow(dead_code)]
    #[serde(rename = "contentType")]
    pub content_type: Option<String>,
    pub content: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GraphMailMessage {
    pub id: String,
    #[serde(rename = "internetMessageId")]
    pub internet_message_id: Option<String>,
    #[serde(rename = "conversationId")]
    pub conversation_id: Option<String>,
    #[serde(rename = "conversationIndex")]
    pub conversation_index: Option<String>,
    pub subject: Option<String>,
    #[serde(rename = "hasAttachments", default)]
    pub has_attachments: bool,
    pub from: Option<GraphRecipient>,
    #[serde(default)]
    pub sender: Option<GraphRecipient>,
    pub body: Option<GraphMessageBody>,
    #[serde(rename = "bodyPreview")]
    pub body_preview: Option<String>,
    #[serde(rename = "internetMessageHeaders", default)]
    pub internet_message_headers: Vec<GraphInternetHeader>,
    #[serde(rename = "@removed")]
    pub removed: Option<Value>,
}

#[derive(Debug, Clone, Deserialize)]
struct GraphDeltaPage {
    #[serde(default)]
    value: Vec<GraphMailMessage>,
    #[serde(rename = "@odata.nextLink")]
    next_link: Option<String>,
    #[serde(rename = "@odata.deltaLink")]
    delta_link: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MailPollReport {
    pub fetched: usize,
    pub ingested_internal: usize,
    pub ingested_external_tainted: usize,
    pub skipped_auto_reply: usize,
    pub rejected_external: usize,
    pub rejected_spoofed_internal: usize,
    pub deduplicated: usize,
    pub delta_link_updated: bool,
    pub lease_skipped: bool,
}

/// RFC 3834 auto-reply / OOO / NDR filter (`SPEC.md` §8.1).
/// Evaluated STRICTLY REGARDLESS of `hasAttachments` so an OOO/NDR with a signature image or
/// bounced attachment can NEVER trigger an infinite mail loop!
pub fn is_rfc3834_auto_reply(msg: &GraphMailMessage) -> bool {
    for h in &msg.internet_message_headers {
        let name = h.name.trim().to_ascii_lowercase();
        let val = h.value.trim().to_ascii_lowercase();
        if name == "auto-submitted" && !val.is_empty() && val != "no" {
            return true;
        }
        if name == "x-autoreply" && !val.is_empty() && val != "no" && val != "false" {
            return true;
        }
        if name == "x-auto-response-suppress"
            && (val.contains("oof")
                || val.contains("dr")
                || val.contains("autoreply")
                || val.contains("all"))
        {
            return true;
        }
        if name == "precedence"
            && matches!(val.as_str(), "bulk" | "junk" | "auto_reply" | "list")
        {
            return true;
        }
        if name == "return-path" && (val == "<>" || val.is_empty()) {
            return true;
        }
        if name == "content-class" && val.contains("ooftemplate") {
            return true;
        }
    }

    if let Some(sender) = msg
        .from
        .as_ref()
        .and_then(|f| f.email_address.as_ref())
        .and_then(|a| a.address.as_deref())
    {
        let s = sender.trim().to_ascii_lowercase();
        if s.starts_with("mailer-daemon@")
            || s.starts_with("postmaster@")
            || s.starts_with("noreply@")
            || s.starts_with("no-reply@")
        {
            return true;
        }
    }

    if let Some(subj) = msg.subject.as_deref() {
        let s = subj.trim().to_ascii_lowercase();
        if s.starts_with("automatic reply:")
            || s.starts_with("out of office:")
            || s.starts_with("undeliverable:")
            || s.starts_with("delivery status notification")
            || s.starts_with("mail delivery failed")
        {
            return true;
        }
    }

    false
}

/// Extracts the 22-byte root thread identifier from Microsoft Graph's base64 `conversationIndex`
/// (`SPEC.md` §8.1), falling back to `conversationId` or normalized `internetMessageId`.
pub fn extract_mail_thread_key(msg: &GraphMailMessage) -> String {
    if let Some(raw_idx) = msg.conversation_index.as_deref()
        && let Ok(bytes) = STANDARD.decode(raw_idx.trim())
        && bytes.len() >= 22
    {
        return format!("mail:convidx:{}", hex::encode(&bytes[..22]));
    }
    if let Some(conv_id) = msg
        .conversation_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return format!("mail:conv:{conv_id}");
    }
    let mid = msg
        .internet_message_id
        .as_deref()
        .unwrap_or(&msg.id)
        .trim();
    format!("mail:msg:{mid}")
}

/// Verifies server-stamped Microsoft Exchange / EOP sender authentication headers before ANY
/// message claiming an `internal_domains` `From:` address may be granted internal authority!
///
/// Prevents forged external SMTP messages (`From: admin@example.com`) from assuming an enrolled
/// user's authority:
/// - Rejects any message with `X-MS-Exchange-Organization-AuthAs: Anonymous|External` or
///   `X-MS-Exchange-CrossTenant-AuthAs: Anonymous|External`.
/// - Rejects any message where `Sender` differs from `From` (on-behalf-of spoofing).
/// - Requires EITHER:
///   1. Exchange Online server-stamped `X-MS-Exchange-Organization-AuthAs: Internal` (which EOP
///      strips on all unauthenticated external SMTP ingress), OR
///   2. Authenticated `Authentication-Results` proving `dmarc=pass` AND (`compauth=pass` OR
///      (`spf=pass` AND `dkim=pass`)) with NO `*=fail`/`*=softfail`/`*=temperror`/`*=none` on
///      DMARC/compauth and `header.from` matching the `From` domain.
pub fn is_authenticated_internal_exchange_mail(
    msg: &GraphMailMessage,
    from_email: &str,
) -> bool {
    let norm_from = normalize_email(from_email);
    let Some((_, from_domain)) = norm_from.split_once('@') else {
        return false;
    };

    // If Graph reports a distinct `sender` (Send-On-Behalf / forged envelope), fail closed.
    if let Some(env_sender) = msg
        .sender
        .as_ref()
        .and_then(|s| s.email_address.as_ref())
        .and_then(|a| a.address.as_deref())
        .map(normalize_email)
        .filter(|s| !s.is_empty())
        && env_sender != norm_from
    {
        return false;
    }

    let mut saw_exchange_internal = false;
    let mut saw_verified_auth_results = false;

    for h in &msg.internet_message_headers {
        let name = h.name.trim().to_ascii_lowercase();
        let val = h.value.trim().to_ascii_lowercase();

        if name == "x-ms-exchange-organization-authas"
            || name == "x-ms-exchange-crosstenant-authas"
        {
            if val == "anonymous" || val == "external" {
                return false;
            }
            if name == "x-ms-exchange-organization-authas" && val == "internal" {
                saw_exchange_internal = true;
            }
        }

        if name == "authentication-results" {
            let has_explicit_fail = has_auth_token(&val, "dmarc=fail")
                || has_auth_token(&val, "dmarc=none")
                || has_auth_token(&val, "dmarc=temperror")
                || has_auth_token(&val, "dmarc=permerror")
                || has_auth_token(&val, "compauth=fail")
                || has_auth_token(&val, "compauth=softpass")
                || has_auth_token(&val, "spf=fail")
                || has_auth_token(&val, "spf=softfail")
                || has_auth_token(&val, "dkim=fail");
            if has_explicit_fail {
                return false;
            }
            let has_dmarc_pass = has_auth_token(&val, "dmarc=pass");
            let has_compauth_pass = has_auth_token(&val, "compauth=pass");
            let has_spf_dkim_pass =
                has_auth_token(&val, "spf=pass") && has_auth_token(&val, "dkim=pass");
            let aligned_domain = has_auth_token(&val, &format!("header.from={from_domain}"))
                || has_auth_token(&val, &format!("header.d={from_domain}"));
            if has_dmarc_pass && (has_compauth_pass || has_spf_dkim_pass) && aligned_domain {
                saw_verified_auth_results = true;
            }
        }
    }

    saw_exchange_internal || saw_verified_auth_results
}

/// Checks for an exact token boundary around an `Authentication-Results` key=value pair so
/// `header.from=example.com.evil.com` NEVER matches `header.from=example.com`.
fn has_auth_token(header_lower: &str, needle: &str) -> bool {
    let bytes = header_lower.as_bytes();
    let nlen = needle.len();
    let mut start = 0usize;
    while let Some(rel) = header_lower[start..].find(needle) {
        let idx = start + rel;
        let before_ok = idx == 0
            || matches!(
                bytes[idx - 1],
                b' ' | b'\t' | b';' | b'(' | b',' | b'\r' | b'\n'
            );
        let after = idx + nlen;
        let after_ok = after == bytes.len()
            || matches!(
                bytes[after],
                b' ' | b'\t' | b';' | b')' | b',' | b'>' | b'\r' | b'\n'
            );
        if before_ok && after_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MailSenderClassification {
    InternalAuthenticated { owner_email: String },
    ExternalAllowlistedTainted { owner_email: String },
    RejectedSpoofedInternal,
    RejectedExternal,
}

/// Classifies sender trust against `internal_domains`, server-stamped Exchange authentication
/// headers, and explicit external allowlist.
pub fn classify_mail_sender(
    cfg: &M365MailIntakeConfig,
    msg: &GraphMailMessage,
    sender_email: &str,
) -> MailSenderClassification {
    let norm = normalize_email(sender_email);
    let Some((_, domain)) = norm.split_once('@') else {
        return MailSenderClassification::RejectedExternal;
    };

    let claims_internal_domain = cfg
        .internal_domains
        .iter()
        .any(|d| d.trim().trim_start_matches('@').eq_ignore_ascii_case(domain));

    if claims_internal_domain {
        // NEVER trust `From:` domain without verified Exchange/DMARC sender authentication!
        if is_authenticated_internal_exchange_mail(msg, &norm) {
            return MailSenderClassification::InternalAuthenticated { owner_email: norm };
        }
        return MailSenderClassification::RejectedSpoofedInternal;
    }

    // External sender: rejected by default unless explicitly allowlisted!
    let explicitly_allowed = cfg.allow_all_external_tainted
        || cfg.allow_external_senders.iter().any(|rule| {
            let r = rule.trim().to_ascii_lowercase();
            if let Some(dom) = r.strip_prefix('@') {
                domain.eq_ignore_ascii_case(dom)
            } else {
                r == norm
            }
        });
    if !explicitly_allowed {
        return MailSenderClassification::RejectedExternal;
    }

    let target_owner = cfg
        .external_target_user_email
        .as_deref()
        .map(normalize_email)
        .filter(|e| e.contains('@'))
        .unwrap_or_else(|| normalize_email(&cfg.mailbox_upn));
    MailSenderClassification::ExternalAllowlistedTainted {
        owner_email: target_owner,
    }
}

/// Dedicated read-only M365 Graph delta mail poller (`SPEC.md` §8.1).
/// Runs strictly on `--role api` / `--role all` with its own read-only intake Entra credential
/// strictly separated from `packs/m365` and multi-replica Postgres lease fencing on `mail_poll_cursors`.
pub struct M365MailPoller {
    db: PetuniaDb,
    http: reqwest::Client,
    config: M365MailIntakeConfig,
    client_secret: String,
    worker_id: String,
}

impl M365MailPoller {
    pub fn new(
        db: PetuniaDb,
        http: reqwest::Client,
        config: M365MailIntakeConfig,
        client_secret: String,
    ) -> Self {
        Self::with_worker_id(
            db,
            http,
            config,
            client_secret,
            format!("mail-poller-{}", Uuid::now_v7().simple()),
        )
    }

    pub fn with_worker_id(
        db: PetuniaDb,
        http: reqwest::Client,
        config: M365MailIntakeConfig,
        client_secret: String,
        worker_id: impl Into<String>,
    ) -> Self {
        db.register_redaction_secrets([client_secret.clone()]);
        Self {
            db,
            http,
            config,
            client_secret,
            worker_id: worker_id.into(),
        }
    }

    async fn fetch_app_token(&self) -> Result<String, String> {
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
            .map_err(|e| {
                let safe = redact_sensitive_text_with_secrets(
                    &e.to_string(),
                    &[self.client_secret.as_str()],
                );
                format!("token request failed: {safe}")
            })?;
        if !resp.status().is_success() {
            return Err(format!("token endpoint HTTP {}", resp.status()));
        }
        let val: Value = resp
            .json()
            .await
            .map_err(|e| format!("invalid token JSON: {e}"))?;
        let tok = val
            .get("access_token")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing access_token in OAuth response".to_string())?
            .to_string();
        self.db.register_redaction_secrets([tok.clone()]);
        Ok(tok)
    }

    /// Runs one lease-fenced delta-poll cycle across pages, checkpointing validated same-origin
    /// `@odata.nextLink` after each page (preventing >20-page starvation) and aborting WITHOUT
    /// advancing the cursor on any transient DB error!
    pub async fn poll_once(&self) -> Result<MailPollReport, String> {
        const LEASE_SECS: u64 = 120;
        let Some(saved_cursor_opt) = self
            .db
            .try_acquire_mail_poll_lease(&self.config.mailbox_upn, &self.worker_id, LEASE_SECS)
            .await
            .map_err(|e| e.to_string())?
        else {
            return Ok(MailPollReport {
                lease_skipped: true,
                ..Default::default()
            });
        };

        let result = self.poll_once_leased(saved_cursor_opt, LEASE_SECS).await;
        let _ = self
            .db
            .release_mail_poll_lease(&self.config.mailbox_upn, &self.worker_id)
            .await;
        result
    }

    async fn poll_once_leased(
        &self,
        saved_cursor_opt: Option<String>,
        lease_secs: u64,
    ) -> Result<MailPollReport, String> {
        let access_token = self.fetch_app_token().await?;
        let saved_cursor =
            saved_cursor_opt.filter(|link| same_graph_origin(&self.config.graph_base_url, link));

        let self_mailbox_norm = normalize_email(&self.config.mailbox_upn);
        let mut next_url = saved_cursor.unwrap_or_else(|| {
            format!(
                "{}/users/{}/mailFolders/inbox/messages/delta?$select=id,internetMessageId,conversationId,conversationIndex,subject,hasAttachments,from,sender,body,bodyPreview,internetMessageHeaders",
                self.config.graph_base_url.trim_end_matches('/'),
                percent_encode_path_segment(&self.config.mailbox_upn)
            )
        });

        let mut report = MailPollReport::default();
        for _page in 0..50 {
            let resp = self
                .http
                .get(&next_url)
                .bearer_auth(&access_token)
                // Required by `SPEC.md` §8.1: Immutable IDs survive folder moves!
                .header("Prefer", r#"IdType="ImmutableId""#)
                .timeout(Duration::from_secs(30))
                .send()
                .await
                .map_err(|e| {
                    let db_secrets = self.db.redaction_secrets();
                    let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
                    format!(
                        "Graph delta GET failed: {}",
                        redact_sensitive_text_with_secrets(&e.to_string(), &refs)
                    )
                })?;
            if !resp.status().is_success() {
                let code = resp.status();
                let _ = self
                    .db
                    .update_mail_poll_cursor_fenced(
                        &self.config.mailbox_upn,
                        &self.worker_id,
                        None,
                        Some(&format!("Graph delta HTTP {code}")),
                        lease_secs,
                    )
                    .await;
                return Err(format!("Graph delta returned HTTP {code}"));
            }
            let page: GraphDeltaPage = resp
                .json()
                .await
                .map_err(|e| format!("invalid Graph delta JSON: {e}"))?;

            for msg in page.value {
                if msg.removed.is_some() {
                    continue;
                }
                report.fetched += 1;
                if is_rfc3834_auto_reply(&msg) {
                    report.skipped_auto_reply += 1;
                    continue;
                }
                let Some(sender) = msg
                    .from
                    .as_ref()
                    .and_then(|f| f.email_address.as_ref())
                    .and_then(|a| a.address.as_deref())
                    .map(normalize_email)
                    .filter(|s| s.contains('@'))
                else {
                    report.rejected_external += 1;
                    continue;
                };
                // Never ingest mail sent by the intake mailbox itself (prevents self-reply loops).
                if sender == self_mailbox_norm {
                    report.skipped_auto_reply += 1;
                    continue;
                }

                let (owner_email, is_external_tainted) =
                    match classify_mail_sender(&self.config, &msg, &sender) {
                        MailSenderClassification::InternalAuthenticated { owner_email } => {
                            (owner_email, false)
                        }
                        MailSenderClassification::ExternalAllowlistedTainted { owner_email } => {
                            (owner_email, true)
                        }
                        MailSenderClassification::RejectedSpoofedInternal => {
                            warn!(
                                claimed_from = %sender,
                                graph_id = %msg.id,
                                "rejected unauthenticated/forged internal-domain email"
                            );
                            report.rejected_spoofed_internal += 1;
                            continue;
                        }
                        MailSenderClassification::RejectedExternal => {
                            report.rejected_external += 1;
                            continue;
                        }
                    };

                let internet_msg_id = msg
                    .internet_message_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&msg.id);
                let source_message_id = format!("mail:{internet_msg_id}");
                let conv_key = extract_mail_thread_key(&msg);
                let body_text = msg
                    .body
                    .as_ref()
                    .and_then(|b| b.content.as_deref())
                    .filter(|s| !s.trim().is_empty())
                    .or(msg.body_preview.as_deref())
                    .unwrap_or("(empty email body)")
                    .to_string();
                let request_id = format!("req_mail_{}", Uuid::now_v7().simple());
                let capture = json!({
                    "transport": "m365_mail",
                    "mailbox_upn": self.config.mailbox_upn,
                    "graph_immutable_id": msg.id,
                    "internet_message_id": internet_msg_id,
                    "conversation_id": msg.conversation_id,
                    "conversation_index": msg.conversation_index,
                    "thread_key": conv_key,
                    "sender": sender,
                    "subject": msg.subject,
                    "has_attachments": msg.has_attachments,
                    "ingested_untrusted_external": is_external_tainted,
                });

                match self
                    .db
                    .enqueue_request_idempotent(EnqueueRequestInput {
                        request_id,
                        channel: "m365_mail".to_string(),
                        source_message_id,
                        external_conversation_key: conv_key,
                        user_email: owner_email,
                        subject: msg.subject.clone(),
                        source_capture: capture,
                        initial_user_message: body_text,
                        ingested_untrusted_external: is_external_tainted,
                        priority: 0,
                    })
                    .await
                {
                    Ok(res) if res.deduplicated => report.deduplicated += 1,
                    Ok(_) => {
                        if is_external_tainted {
                            report.ingested_external_tainted += 1;
                        } else {
                            report.ingested_internal += 1;
                        }
                    }
                    Err(DbError::Forbidden(msg_err)) => {
                        let db_secrets = self.db.redaction_secrets();
                        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
                        warn!(
                            sender = %sender,
                            error = %redact_sensitive_text_with_secrets(&msg_err, &refs),
                            "rejected mail for disabled or unenrolled user"
                        );
                        report.rejected_external += 1;
                    }
                    Err(transient_err) => {
                        // NEVER advance `@odata.nextLink` / `@odata.deltaLink` past a transient DB error!
                        let db_secrets = self.db.redaction_secrets();
                        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
                        let safe =
                            redact_sensitive_text_with_secrets(&transient_err.to_string(), &refs);
                        let _ = self
                            .db
                            .update_mail_poll_cursor_fenced(
                                &self.config.mailbox_upn,
                                &self.worker_id,
                                None,
                                Some(&format!("transient_enqueue_error: {safe}")),
                                lease_secs,
                            )
                            .await;
                        return Err(format!(
                            "aborted mail poll without advancing cursor due to transient DB error: {safe}"
                        ));
                    }
                }
            }

            if let Some(dl) = page.delta_link {
                if !same_graph_origin(&self.config.graph_base_url, &dl) {
                    return Err("rejected cross-origin Graph @odata.deltaLink".into());
                }
                self.db
                    .update_mail_poll_cursor_fenced(
                        &self.config.mailbox_upn,
                        &self.worker_id,
                        Some(&dl),
                        None,
                        lease_secs,
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                report.delta_link_updated = true;
                break;
            }
            if let Some(nl) = page.next_link {
                if !same_graph_origin(&self.config.graph_base_url, &nl) {
                    return Err("rejected cross-origin Graph @odata.nextLink".into());
                }
                // Checkpoint validated `@odata.nextLink` after every completed page so multi-page
                // backlogs resume smoothly on the next tick instead of restarting from page 1!
                self.db
                    .update_mail_poll_cursor_fenced(
                        &self.config.mailbox_upn,
                        &self.worker_id,
                        Some(&nl),
                        None,
                        lease_secs,
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                report.delta_link_updated = true;
                next_url = nl;
            } else {
                break;
            }
        }

        Ok(report)
    }

    pub async fn run_until_shutdown(self, shutdown: CancellationToken) -> Result<(), String> {
        let interval = Duration::from_secs(self.config.poll_interval_seconds.max(5));
        loop {
            if shutdown.is_cancelled() {
                return Ok(());
            }
            match self.poll_once().await {
                Ok(rep) => {
                    if rep.ingested_internal > 0
                        || rep.ingested_external_tainted > 0
                        || rep.rejected_spoofed_internal > 0
                    {
                        info!(
                            internal = rep.ingested_internal,
                            external_tainted = rep.ingested_external_tainted,
                            auto_replies = rep.skipped_auto_reply,
                            spoofed_internal = rep.rejected_spoofed_internal,
                            rejected = rep.rejected_external,
                            "M365 mail delta poll completed"
                        );
                    }
                }
                Err(e) => {
                    let db_secrets = self.db.redaction_secrets();
                    let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
                    warn!(error = %redact_sensitive_text_with_secrets(&e, &refs), "M365 mail poll failed");
                }
            }
            tokio::select! {
                _ = shutdown.cancelled() => return Ok(()),
                _ = tokio::time::sleep(interval) => {}
            }
        }
    }
}

fn same_graph_origin(graph_base_url: &str, candidate: &str) -> bool {
    let Ok(base) = reqwest::Url::parse(graph_base_url) else {
        return false;
    };
    let Ok(cand) = reqwest::Url::parse(candidate) else {
        return false;
    };
    cand.username().is_empty()
        && cand.password().is_none()
        && cand.scheme().eq_ignore_ascii_case(base.scheme())
        && cand.host_str().map(str::to_ascii_lowercase)
            == base.host_str().map(str::to_ascii_lowercase)
        && cand.port_or_known_default() == base.port_or_known_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_msg(from: &str, headers: Vec<(&str, &str)>) -> GraphMailMessage {
        GraphMailMessage {
            id: "m1".into(),
            internet_message_id: Some("<m1@example.com>".into()),
            conversation_id: Some("c1".into()),
            conversation_index: None,
            subject: Some("Status".into()),
            has_attachments: false,
            from: Some(GraphRecipient {
                email_address: Some(GraphEmailAddress {
                    address: Some(from.into()),
                    name: None,
                }),
            }),
            sender: None,
            body: None,
            body_preview: Some("hello".into()),
            internet_message_headers: headers
                .into_iter()
                .map(|(n, v)| GraphInternetHeader {
                    name: n.into(),
                    value: v.into(),
                })
                .collect(),
            removed: None,
        }
    }

    #[test]
    fn rfc3834_auto_reply_filter_blocks_even_with_attachments() {
        let mut msg = mk_msg("bob@example.com", vec![("Auto-Submitted", "auto-replied")]);
        msg.has_attachments = true;
        assert!(is_rfc3834_auto_reply(&msg));
    }

    #[test]
    fn forged_internal_from_without_exchange_auth_is_rejected() {
        let cfg = M365MailIntakeConfig {
            internal_domains: vec!["example.com".into()],
            ..Default::default()
        };
        let forged_anon = mk_msg(
            "admin@example.com",
            vec![("X-MS-Exchange-Organization-AuthAs", "Anonymous")],
        );
        assert_eq!(
            classify_mail_sender(&cfg, &forged_anon, "admin@example.com"),
            MailSenderClassification::RejectedSpoofedInternal
        );

        let forged_no_hdrs = mk_msg("admin@example.com", vec![]);
        assert_eq!(
            classify_mail_sender(&cfg, &forged_no_hdrs, "admin@example.com"),
            MailSenderClassification::RejectedSpoofedInternal
        );

        let legit_internal = mk_msg(
            "admin@example.com",
            vec![("X-MS-Exchange-Organization-AuthAs", "Internal")],
        );
        assert_eq!(
            classify_mail_sender(&cfg, &legit_internal, "admin@example.com"),
            MailSenderClassification::InternalAuthenticated {
                owner_email: "admin@example.com".into()
            }
        );
    }

    #[test]
    fn conversation_index_slices_exact_22_byte_root() {
        let mut raw = vec![0x01u8; 27];
        raw[22..27].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0xEE]);
        let mut msg = mk_msg("bob@example.com", vec![]);
        msg.conversation_index = Some(STANDARD.encode(&raw));
        let key = extract_mail_thread_key(&msg);
        assert_eq!(key, format!("mail:convidx:{}", hex::encode(&raw[..22])));
    }
}
