// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{DbError, EnqueueRequestInput, PetuniaDb};
use petunia_types::{
    normalize_email, redact_sensitive_text_with_secrets, sanitize_receipt_id,
    sanitize_safe_output_with_secrets, AdminScope,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sqlx::Row;
use time::OffsetDateTime;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelOutboxRow {
    pub outbox_id: Uuid,
    pub request_id: String,
    pub reply_kind: String,
    pub channel: String,
    pub target_ref: Value,
    pub payload: Value,
    pub status: String,
    pub platform_receipt_id: Option<String>,
    pub attempt_count: i32,
    pub last_error: Option<String>,
    pub lease_owner: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduledJobRow {
    pub job_id: String,
    pub name: String,
    pub cron_expression: String,
    pub timezone: String,
    pub user_email: String,
    pub prompt_payload: Value,
    pub enabled: bool,
    pub next_run_at: Option<OffsetDateTime>,
}

impl PetuniaDb {
    /// Acquires an exclusive multi-replica lease on `mail_poll_cursors` for `mailbox_upn`
    /// (`FOR UPDATE SKIP LOCKED`), returning `Ok(Some(saved_delta_or_next_link))` when acquired
    /// or `Ok(None)` when another `--role api` replica currently holds an unexpired lease.
    pub async fn try_acquire_mail_poll_lease(
        &self,
        mailbox_upn: &str,
        worker_id: &str,
        lease_seconds: u64,
    ) -> Result<Option<Option<String>>, DbError> {
        let upn = normalize_email(mailbox_upn);
        let mut tx = self.pool.begin().await?;
        sqlx::query(
            "INSERT INTO mail_poll_cursors (mailbox_upn)
             VALUES ($1)
             ON CONFLICT (mailbox_upn) DO NOTHING",
        )
        .bind(&upn)
        .execute(&mut *tx)
        .await?;

        let row = sqlx::query(
            "SELECT delta_link, lease_owner, lease_expires_at
             FROM mail_poll_cursors
             WHERE mailbox_upn = $1
             FOR UPDATE SKIP LOCKED",
        )
        .bind(&upn)
        .fetch_optional(&mut *tx)
        .await?;

        let Some(row) = row else {
            tx.commit().await?;
            return Ok(None);
        };

        let existing_owner: Option<String> = row.get("lease_owner");
        let is_held_by_other: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM mail_poll_cursors
                WHERE mailbox_upn = $1
                  AND lease_owner IS NOT NULL
                  AND lease_owner <> $2
                  AND lease_expires_at IS NOT NULL
                  AND lease_expires_at > clock_timestamp()
            )",
        )
        .bind(&upn)
        .bind(worker_id)
        .fetch_one(&mut *tx)
        .await?;
        let _ = existing_owner;
        if is_held_by_other {
            tx.commit().await?;
            return Ok(None);
        }

        let delta_link: Option<String> = row.get("delta_link");
        sqlx::query(
            "UPDATE mail_poll_cursors
             SET lease_owner = $2,
                 lease_expires_at = clock_timestamp() + ($3 * interval '1 second'),
                 updated_at = clock_timestamp()
             WHERE mailbox_upn = $1",
        )
        .bind(&upn)
        .bind(worker_id)
        .bind(lease_seconds.max(15) as f64)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(Some(delta_link))
    }

    pub async fn update_mail_poll_cursor_fenced(
        &self,
        mailbox_upn: &str,
        worker_id: &str,
        delta_link: Option<&str>,
        last_error: Option<&str>,
        lease_seconds: u64,
    ) -> Result<(), DbError> {
        let upn = normalize_email(mailbox_upn);
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_err = last_error.map(|e| redact_sensitive_text_with_secrets(e, &refs));
        sqlx::query(
            "UPDATE mail_poll_cursors
             SET delta_link = COALESCE($3, delta_link),
                 last_polled_at = clock_timestamp(),
                 last_error = $4,
                 lease_expires_at = clock_timestamp() + ($5 * interval '1 second'),
                 updated_at = clock_timestamp()
             WHERE mailbox_upn = $1 AND lease_owner = $2",
        )
        .bind(&upn)
        .bind(worker_id)
        .bind(delta_link)
        .bind(safe_err.as_deref())
        .bind(lease_seconds.max(15) as f64)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn release_mail_poll_lease(
        &self,
        mailbox_upn: &str,
        worker_id: &str,
    ) -> Result<(), DbError> {
        let upn = normalize_email(mailbox_upn);
        sqlx::query(
            "UPDATE mail_poll_cursors
             SET lease_owner = NULL,
                 lease_expires_at = NULL,
                 updated_at = clock_timestamp()
             WHERE mailbox_upn = $1 AND lease_owner = $2",
        )
        .bind(&upn)
        .bind(worker_id)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn get_mail_poll_cursor(&self, mailbox_upn: &str) -> Result<Option<String>, DbError> {
        let upn = normalize_email(mailbox_upn);
        let link: Option<Option<String>> = sqlx::query_scalar(
            "SELECT delta_link FROM mail_poll_cursors WHERE mailbox_upn = $1",
        )
        .bind(&upn)
        .fetch_optional(&self.pool)
        .await?;
        Ok(link.flatten())
    }

    pub async fn upsert_mail_poll_cursor(
        &self,
        mailbox_upn: &str,
        delta_link: Option<&str>,
        last_error: Option<&str>,
    ) -> Result<(), DbError> {
        let upn = normalize_email(mailbox_upn);
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_err = last_error.map(|e| redact_sensitive_text_with_secrets(e, &refs));
        sqlx::query(
            "INSERT INTO mail_poll_cursors (mailbox_upn, delta_link, last_polled_at, last_error, updated_at)
             VALUES ($1, $2, clock_timestamp(), $3, clock_timestamp())
             ON CONFLICT (mailbox_upn) DO UPDATE SET
                 delta_link = COALESCE(EXCLUDED.delta_link, mail_poll_cursors.delta_link),
                 last_polled_at = clock_timestamp(),
                 last_error = EXCLUDED.last_error,
                 updated_at = clock_timestamp()",
        )
        .bind(&upn)
        .bind(delta_link)
        .bind(safe_err.as_deref())
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Idempotently inserts an outbound channel reply into `channel_outbox`
    /// (`UNIQUE (request_id, reply_kind)` prevents duplicate outbound messages!).
    pub async fn enqueue_channel_outbox_idempotent(
        &self,
        request_id: &str,
        reply_kind: &str,
        channel: &str,
        target_ref: &Value,
        payload: &Value,
    ) -> Result<Option<Uuid>, DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_target = sanitize_safe_output_with_secrets(target_ref, &refs);
        let safe_payload = sanitize_safe_output_with_secrets(payload, &refs);
        let outbox_id = Uuid::now_v7();
        let inserted: Option<Uuid> = sqlx::query_scalar(
            "INSERT INTO channel_outbox (
                outbox_id, request_id, reply_kind, channel, target_ref, payload, status
             ) VALUES ($1, $2, $3, $4, $5, $6, 'pending')
             ON CONFLICT (request_id, reply_kind) DO NOTHING
             RETURNING outbox_id",
        )
        .bind(outbox_id)
        .bind(request_id)
        .bind(reply_kind)
        .bind(channel)
        .bind(&safe_target)
        .bind(&safe_payload)
        .fetch_optional(&self.pool)
        .await?;
        Ok(inserted)
    }

    /// Reads immutable `requests.channel` and `requests.source_capture` for post-run reply routing.
    pub async fn get_request_channel_and_capture(
        &self,
        request_id: &str,
    ) -> Result<Option<(String, Value)>, DbError> {
        let row = sqlx::query(
            "SELECT channel, source_capture FROM requests WHERE request_id = $1",
        )
        .bind(request_id)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|r| (r.get("channel"), r.get("source_capture"))))
    }

    /// Claims the next pending outbox item via `FOR UPDATE SKIP LOCKED` for lease-fenced delivery.
    /// Any expired `'sending'` row is transitioned to `'reconciliation_required'` (never auto-replayed!).
    pub async fn claim_next_channel_outbox(
        &self,
        channel: &str,
        worker_id: &str,
        lease_seconds: u64,
    ) -> Result<Option<ChannelOutboxRow>, DbError> {
        let mut tx = self.pool.begin().await?;

        // Any stranded expired `'sending'` item crossed the provider boundary and MUST park in
        // `reconciliation_required` rather than auto-replaying an outbound message!
        sqlx::query(
            "UPDATE channel_outbox
             SET status = 'reconciliation_required',
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 last_error = COALESCE(last_error, 'sending_lease_expired_ambiguous'),
                 updated_at = clock_timestamp()
             WHERE channel = $1
               AND status = 'sending'
               AND (lease_expires_at IS NULL OR lease_expires_at <= clock_timestamp())",
        )
        .bind(channel)
        .execute(&mut *tx)
        .await?;

        let row = sqlx::query(
            "SELECT outbox_id, request_id, reply_kind, channel, target_ref, payload,
                    status, platform_receipt_id, attempt_count, last_error
             FROM channel_outbox
             WHERE channel = $1
               AND status = 'pending'
               AND next_attempt_at <= clock_timestamp()
             ORDER BY created_at ASC
             FOR UPDATE SKIP LOCKED
             LIMIT 1",
        )
        .bind(channel)
        .fetch_optional(&mut *tx)
        .await?;

        let Some(row) = row else {
            tx.commit().await?;
            return Ok(None);
        };

        let outbox_id: Uuid = row.get("outbox_id");
        let next_attempt: i32 = row.get::<i32, _>("attempt_count") + 1;
        sqlx::query(
            "UPDATE channel_outbox
             SET status = 'sending',
                 lease_owner = $2,
                 lease_expires_at = clock_timestamp() + ($3 * interval '1 second'),
                 attempt_count = $4,
                 updated_at = clock_timestamp()
             WHERE outbox_id = $1",
        )
        .bind(outbox_id)
        .bind(worker_id)
        .bind(lease_seconds as f64)
        .bind(next_attempt)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(Some(ChannelOutboxRow {
            outbox_id,
            request_id: row.get("request_id"),
            reply_kind: row.get("reply_kind"),
            channel: row.get("channel"),
            target_ref: row.get("target_ref"),
            payload: row.get("payload"),
            status: "sending".to_string(),
            platform_receipt_id: row.get("platform_receipt_id"),
            attempt_count: next_attempt,
            last_error: row.get("last_error"),
            lease_owner: Some(worker_id.to_string()),
        }))
    }

    pub async fn mark_outbox_sent(
        &self,
        outbox_id: Uuid,
        worker_id: &str,
        receipt_id: Option<&str>,
    ) -> Result<(), DbError> {
        let clean_rcpt = receipt_id.and_then(sanitize_receipt_id);
        sqlx::query(
            "UPDATE channel_outbox
             SET status = 'sent',
                 platform_receipt_id = COALESCE($3, platform_receipt_id),
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 sent_at = clock_timestamp(),
                 last_error = NULL,
                 updated_at = clock_timestamp()
             WHERE outbox_id = $1 AND lease_owner = $2 AND status = 'sending'",
        )
        .bind(outbox_id)
        .bind(worker_id)
        .bind(clean_rcpt.as_deref())
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn mark_outbox_reconciliation_required(
        &self,
        outbox_id: Uuid,
        worker_id: &str,
        reason: &str,
    ) -> Result<(), DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_reason = redact_sensitive_text_with_secrets(reason, &refs);
        sqlx::query(
            "UPDATE channel_outbox
             SET status = 'reconciliation_required',
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 last_error = $3,
                 updated_at = clock_timestamp()
             WHERE outbox_id = $1 AND lease_owner = $2 AND status = 'sending'",
        )
        .bind(outbox_id)
        .bind(worker_id)
        .bind(&safe_reason)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn mark_outbox_not_sent_retry_or_fail(
        &self,
        outbox_id: Uuid,
        worker_id: &str,
        attempt_count: i32,
        reason: &str,
        permanent: bool,
    ) -> Result<(), DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_reason = redact_sensitive_text_with_secrets(reason, &refs);
        let next_status = if permanent || attempt_count >= 5 {
            "failed"
        } else {
            "pending"
        };
        let backoff_secs = (2_i64.saturating_pow(attempt_count.clamp(1, 5) as u32)).min(60);
        sqlx::query(
            "UPDATE channel_outbox
             SET status = $3,
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 last_error = $4,
                 next_attempt_at = clock_timestamp() + ($5 * interval '1 second'),
                 updated_at = clock_timestamp()
             WHERE outbox_id = $1 AND lease_owner = $2 AND status = 'sending'",
        )
        .bind(outbox_id)
        .bind(worker_id)
        .bind(next_status)
        .bind(&safe_reason)
        .bind(backoff_secs as f64)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Audited active-admin resolution of a `channel_outbox` item parked in
    /// `reconciliation_required` or `failed`:
    /// - `"confirm_sent"`: marks `sent` with optional sanitized `platform_receipt_id` (no resend)
    /// - `"confirm_not_sent_retry"`: proven absent -> re-queues `pending` for delivery
    /// - `"mark_failed"`: terminal `failed` with operator audit note
    pub async fn resolve_channel_outbox_admin(
        &self,
        admin: &AdminScope,
        outbox_id: Uuid,
        action: &str,
        receipt_id: Option<&str>,
        evidence: &str,
    ) -> Result<String, DbError> {
        let admin_email = normalize_email(admin.email());
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_evidence = redact_sensitive_text_with_secrets(evidence.trim(), &refs);
        if safe_evidence.is_empty() {
            return Err(DbError::InvalidData("evidence is required".into()));
        }

        let mut tx = self.pool.begin().await?;
        let is_active_admin: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM users
                WHERE email = $1 AND status = 'active' AND authority_rank >= 30
            )",
        )
        .bind(&admin_email)
        .fetch_one(&mut *tx)
        .await?;
        if !is_active_admin {
            return Err(DbError::Forbidden(format!(
                "operator {admin_email} is not an active admin"
            )));
        }

        let row = sqlx::query(
            "SELECT request_id, status FROM channel_outbox WHERE outbox_id = $1 FOR UPDATE",
        )
        .bind(outbox_id)
        .fetch_optional(&mut *tx)
        .await?
        .ok_or_else(|| DbError::NotFound(format!("channel_outbox {outbox_id}")))?;
        let request_id: String = row.get("request_id");
        let cur_status: String = row.get("status");
        if cur_status != "reconciliation_required" && cur_status != "failed" {
            return Err(DbError::Conflict(format!(
                "channel_outbox {outbox_id} is in status '{cur_status}' and cannot be reconciled"
            )));
        }

        let next_status = match action {
            "confirm_sent" => {
                let clean_rcpt = receipt_id.and_then(sanitize_receipt_id);
                sqlx::query(
                    "UPDATE channel_outbox
                     SET status = 'sent',
                         platform_receipt_id = COALESCE($2, platform_receipt_id),
                         lease_owner = NULL,
                         lease_expires_at = NULL,
                         sent_at = COALESCE(sent_at, clock_timestamp()),
                         last_error = NULL,
                         updated_at = clock_timestamp()
                     WHERE outbox_id = $1",
                )
                .bind(outbox_id)
                .bind(clean_rcpt.as_deref())
                .execute(&mut *tx)
                .await?;
                "sent"
            }
            "confirm_not_sent_retry" => {
                sqlx::query(
                    "UPDATE channel_outbox
                     SET status = 'pending',
                         lease_owner = NULL,
                         lease_expires_at = NULL,
                         attempt_count = 0,
                         next_attempt_at = clock_timestamp(),
                         last_error = NULL,
                         updated_at = clock_timestamp()
                     WHERE outbox_id = $1",
                )
                .bind(outbox_id)
                .execute(&mut *tx)
                .await?;
                "pending"
            }
            "mark_failed" => {
                sqlx::query(
                    "UPDATE channel_outbox
                     SET status = 'failed',
                         lease_owner = NULL,
                         lease_expires_at = NULL,
                         last_error = $2,
                         updated_at = clock_timestamp()
                     WHERE outbox_id = $1",
                )
                .bind(outbox_id)
                .bind(&safe_evidence)
                .execute(&mut *tx)
                .await?;
                "failed"
            }
            other => {
                return Err(DbError::InvalidData(format!(
                    "invalid outbox reconciliation action '{other}'"
                )));
            }
        };

        tx.commit().await?;
        let _ = self
            .append_admin_event(
                None,
                Some(&request_id),
                "admin.outbox_resolved",
                &json!({
                    "outbox_id": outbox_id,
                    "actor": admin_email,
                    "action": action,
                    "next_status": next_status,
                    "evidence": safe_evidence,
                }),
            )
            .await;

        Ok(next_status.to_string())
    }

    /// Upserts a claim-based scheduled job (`scheduled_jobs`).
    #[allow(clippy::too_many_arguments)]
    pub async fn upsert_scheduled_job(
        &self,
        job_id: &str,
        name: &str,
        cron_expression: &str,
        timezone: &str,
        user_email: &str,
        prompt_payload: &Value,
        enabled: bool,
        next_run_at: Option<OffsetDateTime>,
    ) -> Result<(), DbError> {
        let email = normalize_email(user_email);
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_payload = sanitize_safe_output_with_secrets(prompt_payload, &refs);
        sqlx::query(
            "INSERT INTO scheduled_jobs (
                job_id, name, cron_expression, timezone, user_email, prompt_payload,
                enabled, next_run_at, updated_at
             ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, clock_timestamp())
             ON CONFLICT (job_id) DO UPDATE SET
                 name = EXCLUDED.name,
                 cron_expression = EXCLUDED.cron_expression,
                 timezone = EXCLUDED.timezone,
                 user_email = EXCLUDED.user_email,
                 prompt_payload = EXCLUDED.prompt_payload,
                 enabled = EXCLUDED.enabled,
                 next_run_at = EXCLUDED.next_run_at,
                 updated_at = clock_timestamp()",
        )
        .bind(job_id)
        .bind(name)
        .bind(cron_expression)
        .bind(timezone)
        .bind(&email)
        .bind(&safe_payload)
        .bind(enabled)
        .bind(next_run_at)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn list_due_scheduled_jobs(
        &self,
        now: OffsetDateTime,
        limit: i64,
    ) -> Result<Vec<ScheduledJobRow>, DbError> {
        let rows = sqlx::query(
            "SELECT job_id, name, cron_expression, timezone, user_email,
                    prompt_payload, enabled, next_run_at
             FROM scheduled_jobs
             WHERE enabled = true
               AND (next_run_at IS NULL OR next_run_at <= $1)
             ORDER BY next_run_at ASC NULLS FIRST
             LIMIT $2",
        )
        .bind(now)
        .bind(limit.clamp(1, 100))
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .into_iter()
            .map(|r| ScheduledJobRow {
                job_id: r.get("job_id"),
                name: r.get("name"),
                cron_expression: r.get("cron_expression"),
                timezone: r.get("timezone"),
                user_email: r.get("user_email"),
                prompt_payload: r.get("prompt_payload"),
                enabled: r.get("enabled"),
                next_run_at: r.get("next_run_at"),
            })
            .collect())
    }

    /// Atomically claims one scheduled slot `(job_id, scheduled_for)` under `FOR UPDATE SKIP LOCKED`
    /// plus `UNIQUE (job_id, scheduled_for)` so multiple replicas NEVER double-fire a cron job.
    ///
    /// Advances `scheduled_jobs.next_run_at` to `following_run_at` and enqueues the request.
    pub async fn claim_and_fire_scheduled_slot(
        &self,
        job_id: &str,
        scheduled_for: OffsetDateTime,
        following_run_at: OffsetDateTime,
        claimed_by: &str,
        enqueue_input: EnqueueRequestInput,
    ) -> Result<Option<String>, DbError> {
        let mut tx = self.pool.begin().await?;
        let locked = sqlx::query(
            "SELECT job_id, enabled, next_run_at
             FROM scheduled_jobs
             WHERE job_id = $1
             FOR UPDATE SKIP LOCKED",
        )
        .bind(job_id)
        .fetch_optional(&mut *tx)
        .await?;

        let Some(locked) = locked else {
            tx.commit().await?;
            return Ok(None);
        };
        let enabled: bool = locked.get("enabled");
        if !enabled {
            tx.commit().await?;
            return Ok(None);
        }

        let job_run_id = Uuid::now_v7();
        let inserted_slot: Option<Uuid> = sqlx::query_scalar(
            "INSERT INTO scheduled_job_runs (job_run_id, job_id, scheduled_for, claimed_by)
             VALUES ($1, $2, $3, $4)
             ON CONFLICT (job_id, scheduled_for) DO NOTHING
             RETURNING job_run_id",
        )
        .bind(job_run_id)
        .bind(job_id)
        .bind(scheduled_for)
        .bind(claimed_by)
        .fetch_optional(&mut *tx)
        .await?;

        if inserted_slot.is_none() {
            sqlx::query(
                "UPDATE scheduled_jobs
                 SET next_run_at = GREATEST(COALESCE(next_run_at, $2), $2),
                     updated_at = clock_timestamp()
                 WHERE job_id = $1",
            )
            .bind(job_id)
            .bind(following_run_at)
            .execute(&mut *tx)
            .await?;
            tx.commit().await?;
            return Ok(None);
        }

        // Enqueue request + primary run atomically inside the SAME transaction so a crash,
        // disabled owner, or transient DB error rolls back the slot claim cleanly (zero lost runs!).
        let enq = self
            .enqueue_request_idempotent_tx(&mut tx, enqueue_input)
            .await?;

        sqlx::query("UPDATE scheduled_job_runs SET request_id = $2 WHERE job_run_id = $1")
            .bind(job_run_id)
            .bind(&enq.request_id)
            .execute(&mut *tx)
            .await?;

        sqlx::query(
            "UPDATE scheduled_jobs
             SET next_run_at = GREATEST(COALESCE(next_run_at, $2), $2),
                 updated_at = clock_timestamp()
             WHERE job_id = $1",
        )
        .bind(job_id)
        .bind(following_run_at)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(Some(enq.request_id))
    }
}
