// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::jwt::percent_encode_path_segment;
use crate::teams::{validate_service_url, TeamsBotState};
use petunia_db::{DbDoorbell, DoorbellEvent, CHANNEL_OUTBOX};
use petunia_types::redact_sensitive_text_with_secrets;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

/// Lease-fenced durable outbox worker delivering async Teams Bot replies via the Bot Connector API
/// (`SPEC.md` §8.1). Ambiguous network timeouts/drops park in `reconciliation_required` (never
/// silently double-posting a Teams reply!).
pub struct TeamsOutboxWorker {
    state: Arc<TeamsBotState>,
    worker_id: String,
}

impl TeamsOutboxWorker {
    pub fn new(state: Arc<TeamsBotState>, worker_id: impl Into<String>) -> Self {
        Self {
            state,
            worker_id: worker_id.into(),
        }
    }

    pub async fn process_next(&self) -> Result<bool, String> {
        let Some(item) = self
            .state
            .db
            .claim_next_channel_outbox("teams_bot", &self.worker_id, 60)
            .await
            .map_err(|e| e.to_string())?
        else {
            return Ok(false);
        };

        let service_url_raw = item
            .target_ref
            .get("service_url")
            .and_then(Value::as_str)
            .unwrap_or("");
        let conv_id = item
            .target_ref
            .get("conversation_id")
            .and_then(Value::as_str)
            .unwrap_or("");
        let activity_id = item
            .target_ref
            .get("activity_id")
            .and_then(Value::as_str)
            .unwrap_or("");
        let text = item
            .payload
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("");

        // Re-validate serviceUrl host allowlist before sending Connector bearer token!
        let service_url =
            match validate_service_url(&self.state.config, service_url_raw, Some(service_url_raw)) {
                Ok(u) => u,
                Err(code) => {
                    let _ = self
                        .state
                        .db
                        .mark_outbox_not_sent_retry_or_fail(
                            item.outbox_id,
                            &self.worker_id,
                            item.attempt_count,
                            code,
                            true,
                        )
                        .await;
                    return Ok(true);
                }
            };
        if conv_id.is_empty() || activity_id.is_empty() || text.is_empty() {
            let _ = self
                .state
                .db
                .mark_outbox_not_sent_retry_or_fail(
                    item.outbox_id,
                    &self.worker_id,
                    item.attempt_count,
                    "missing_target_or_text",
                    true,
                )
                .await;
            return Ok(true);
        }

        // Fetch Bot Connector OAuth token BEFORE crossing the reply POST boundary.
        let token = match self.state.fetch_connector_token().await {
            Ok(t) => t,
            Err(e) => {
                let _ = self
                    .state
                    .db
                    .mark_outbox_not_sent_retry_or_fail(
                        item.outbox_id,
                        &self.worker_id,
                        item.attempt_count,
                        &e,
                        false,
                    )
                    .await;
                return Ok(true);
            }
        };

        let post_url = format!(
            "{}/v3/conversations/{}/activities/{}",
            service_url.trim_end_matches('/'),
            percent_encode_path_segment(conv_id),
            percent_encode_path_segment(activity_id),
        );
        let reply_body = json!({
            "type": "message",
            "text": text,
            "replyToId": activity_id,
        });

        match self
            .state
            .http
            .post(&post_url)
            .bearer_auth(&token)
            .json(&reply_body)
            .timeout(Duration::from_secs(20))
            .send()
            .await
        {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    let receipt = resp
                        .json::<Value>()
                        .await
                        .ok()
                        .and_then(|v| v.get("id").and_then(Value::as_str).map(ToString::to_string));
                    let _ = self
                        .state
                        .db
                        .mark_outbox_sent(item.outbox_id, &self.worker_id, receipt.as_deref())
                        .await;
                    info!(outbox_id = %item.outbox_id, request_id = %item.request_id, "delivered teams_bot outbox reply");
                } else if status.is_client_error() && status != reqwest::StatusCode::TOO_MANY_REQUESTS {
                    let _ = self
                        .state
                        .db
                        .mark_outbox_not_sent_retry_or_fail(
                            item.outbox_id,
                            &self.worker_id,
                            item.attempt_count,
                            &format!("connector_http_{}", status.as_u16()),
                            true,
                        )
                        .await;
                } else {
                    // 5xx or 429 after request crossed wire: ambiguous -> park in reconciliation_required!
                    let _ = self
                        .state
                        .db
                        .mark_outbox_reconciliation_required(
                            item.outbox_id,
                            &self.worker_id,
                            &format!("connector_ambiguous_http_{}", status.as_u16()),
                        )
                        .await;
                }
            }
            Err(e) => {
                let db_secrets = self.state.db.redaction_secrets();
                let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
                let safe_err = redact_sensitive_text_with_secrets(&e.to_string(), &refs);
                if e.is_connect() {
                    // Failed before TCP established -> safe retry!
                    let _ = self
                        .state
                        .db
                        .mark_outbox_not_sent_retry_or_fail(
                            item.outbox_id,
                            &self.worker_id,
                            item.attempt_count,
                            &format!("connect_error: {safe_err}"),
                            false,
                        )
                        .await;
                } else {
                    // Timeout or drop after sending -> MUST park in reconciliation_required!
                    let _ = self
                        .state
                        .db
                        .mark_outbox_reconciliation_required(
                            item.outbox_id,
                            &self.worker_id,
                            &format!("ambiguous_post_send_error: {safe_err}"),
                        )
                        .await;
                }
            }
        }

        Ok(true)
    }

    pub async fn run_until_shutdown(self, shutdown: CancellationToken) -> Result<(), String> {
        let wakeup = Arc::new(tokio::sync::Notify::new());
        let bell_handle = {
            let db_url = self.state.db.database_url().to_string();
            let wakeup = wakeup.clone();
            let sd = shutdown.clone();
            tokio::spawn(async move {
                loop {
                    if sd.is_cancelled() {
                        return;
                    }
                    match DbDoorbell::connect(&db_url, &[CHANNEL_OUTBOX]).await {
                        Ok(mut bell) => {
                            wakeup.notify_one();
                            loop {
                                tokio::select! {
                                    _ = sd.cancelled() => return,
                                    ev = bell.next_event() => match ev {
                                        Ok(DoorbellEvent::Notification { .. } | DoorbellEvent::ResyncRequired) => {
                                            wakeup.notify_one();
                                        }
                                        Err(_) => break,
                                    }
                                }
                            }
                        }
                        Err(_) => {
                            tokio::select! {
                                _ = sd.cancelled() => return,
                                _ = tokio::time::sleep(Duration::from_secs(3)) => {}
                            }
                        }
                    }
                }
            })
        };

        let poll_secs = Duration::from_secs(self.state.config.outbox_poll_seconds.max(1));
        loop {
            if shutdown.is_cancelled() {
                break;
            }
            match self.process_next().await {
                Ok(true) => continue,
                Ok(false) => {
                    tokio::select! {
                        _ = shutdown.cancelled() => break,
                        _ = wakeup.notified() => {}
                        _ = tokio::time::sleep(poll_secs) => {}
                    }
                }
                Err(e) => {
                    warn!(error = %e, "teams outbox worker error");
                    tokio::select! {
                        _ = shutdown.cancelled() => break,
                        _ = tokio::time::sleep(Duration::from_secs(2)) => {}
                    }
                }
            }
        }
        bell_handle.abort();
        Ok(())
    }
}
