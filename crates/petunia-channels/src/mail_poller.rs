// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::jwt::percent_encode_path_segment;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use petunia_db::{EnqueueRequestInput, PetuniaDb};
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
    pub deduplicated: usize,
    pub delta_link_updated: bool,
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
            && (val.contains("oof") || val.contains("dr") || val.contains("autoreply") || val.contains("all"))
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

/// Classifies sender trust against `internal_domains` and explicit external allowlist.
/// Returns `Some((target_user_email, ingested_untrusted_external))` or `None` if rejected.
pub fn classify_mail_sender(
    cfg: &M365MailIntakeConfig,
    sender_email: &str,
) -> Option<(String, bool)> {
    let norm = normalize_email(sender_email);
    let (_, domain) = norm.split_once('@')?;

    let is_internal = cfg
        .internal_domains
        .iter()
        .any(|d| d.trim().trim_start_matches('@').eq_ignore_ascii_case(domain));
    if is_internal {
        return Some((norm, false));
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
        return None;
    }

    let target_owner = cfg
        .external_target_user_email
        .as_deref()
        .map(normalize_email)
        .filter(|e| e.contains('@'))
        .unwrap_or_else(|| normalize_email(&cfg.mailbox_upn));
    Some((target_owner, true))
}

/// Dedicated read-only M365 Graph delta mail poller (`SPEC.md` §8.1).
/// Uses its own read-only intake Entra credential strictly separated from `packs/m365`.
pub struct M365MailPoller {
    db: PetuniaDb,
    http: reqwest::Client,
    config: M365MailIntakeConfig,
    client_secret: String,
}

impl M365MailPoller {
    pub fn new(
        db: PetuniaDb,
        http: reqwest::Client,
        config: M365MailIntakeConfig,
        client_secret: String,
    ) -> Self {
        db.register_redaction_secrets([client_secret.clone()]);
        Self {
            db,
            http,
            config,
            client_secret,
        }
    }

    async fn fetch_app_token(&self) -> Result<String, String> {
        let token_url = self.config.token_url.clone().unwrap_or_else(|| {
            format!(
                "https://login.microsoftonline.com/{}/oauth2/v2.0/token",
                self.config.tenant_id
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

    /// Runs one complete delta-poll cycle across all pages until `@odata.deltaLink` is persisted.
    pub async fn poll_once(&self) -> Result<MailPollReport, String> {
        let access_token = self.fetch_app_token().await?;
        let saved_cursor = self
            .db
            .get_mail_poll_cursor(&self.config.mailbox_upn)
            .await
            .map_err(|e| e.to_string())?
            .filter(|link| same_graph_origin(&self.config.graph_base_url, link));

        let self_mailbox_norm = normalize_email(&self.config.mailbox_upn);
        let mut next_url = saved_cursor.unwrap_or_else(|| {
            format!(
                "{}/users/{}/mailFolders/inbox/messages/delta?$select=id,internetMessageId,conversationId,conversationIndex,subject,hasAttachments,from,body,bodyPreview,internetMessageHeaders",
                self.config.graph_base_url.trim_end_matches('/'),
                percent_encode_path_segment(&self.config.mailbox_upn)
            )
        });

        let mut report = MailPollReport::default();
        for _page in 0..20 {
            let resp = self
                .http
                .get(&next_url)
                .bearer_auth(&access_token)
                // Required by `SPEC.md` §8.1: Immutable IDs survive folder moves!
                .header("Prefer", r#"IdType="ImmutableId""#)
                .timeout(Duration::from_secs(30))
                .send()
                .await
                .map_err(|e| format!("Graph delta GET failed: {e}"))?;
            if !resp.status().is_success() {
                let code = resp.status();
                let _ = self
                    .db
                    .upsert_mail_poll_cursor(
                        &self.config.mailbox_upn,
                        None,
                        Some(&format!("Graph delta HTTP {code}")),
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

                let Some((owner_email, is_external_tainted)) =
                    classify_mail_sender(&self.config, &sender)
                else {
                    report.rejected_external += 1;
                    continue;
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
                    Err(e) => {
                        let db_secrets = self.db.redaction_secrets();
                        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
                        warn!(
                            sender = %sender,
                            error = %redact_sensitive_text_with_secrets(&e.to_string(), &refs),
                            "skipped mail message during enqueue"
                        );
                        report.rejected_external += 1;
                    }
                }
            }

            if let Some(dl) = page.delta_link {
                if !same_graph_origin(&self.config.graph_base_url, &dl) {
                    return Err("rejected cross-origin Graph @odata.deltaLink".into());
                }
                self.db
                    .upsert_mail_poll_cursor(&self.config.mailbox_upn, Some(&dl), None)
                    .await
                    .map_err(|e| e.to_string())?;
                report.delta_link_updated = true;
                break;
            }
            if let Some(nl) = page.next_link {
                if !same_graph_origin(&self.config.graph_base_url, &nl) {
                    return Err("rejected cross-origin Graph @odata.nextLink".into());
                }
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
                    if rep.ingested_internal > 0 || rep.ingested_external_tainted > 0 {
                        info!(
                            internal = rep.ingested_internal,
                            external_tainted = rep.ingested_external_tainted,
                            auto_replies = rep.skipped_auto_reply,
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

    #[test]
    fn rfc3834_auto_reply_filter_blocks_even_with_attachments() {
        let msg = GraphMailMessage {
            id: "m1".into(),
            internet_message_id: Some("<ooo1@example.com>".into()),
            conversation_id: Some("c1".into()),
            conversation_index: None,
            subject: Some("Re: Schedule".into()),
            has_attachments: true,
            from: Some(GraphRecipient {
                email_address: Some(GraphEmailAddress {
                    address: Some("bob@example.com".into()),
                    name: None,
                }),
            }),
            body: None,
            body_preview: Some("Out of office".into()),
            internet_message_headers: vec![GraphInternetHeader {
                name: "Auto-Submitted".into(),
                value: "auto-replied".into(),
            }],
            removed: None,
        };
        assert!(is_rfc3834_auto_reply(&msg));
    }

    #[test]
    fn conversation_index_slices_exact_22_byte_root() {
        let mut raw = vec![0x01u8; 27];
        raw[22..27].copy_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD, 0xEE]);
        let msg = GraphMailMessage {
            id: "m2".into(),
            internet_message_id: None,
            conversation_id: Some("fallback".into()),
            conversation_index: Some(STANDARD.encode(&raw)),
            subject: None,
            has_attachments: false,
            from: None,
            body: None,
            body_preview: None,
            internet_message_headers: vec![],
            removed: None,
        };
        let key = extract_mail_thread_key(&msg);
        assert_eq!(key, format!("mail:convidx:{}", hex::encode(&raw[..22])));
    }
}
