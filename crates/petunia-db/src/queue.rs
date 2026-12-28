// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::models::{PendingSignal, RunLease, RunRow};
use crate::{DbError, PetuniaDb};
use petunia_types::{
    canonical_json_sha256, normalize_email, Authority, RequestStatus, RunKind, RunStatus,
    SignalType, TranscriptRole, UserScope, UserStatus,
};
use serde_json::Value;
use sqlx::Row;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct EnqueueRequestInput {
    pub request_id: String,
    pub channel: String,
    pub source_message_id: String,
    pub external_conversation_key: String,
    pub user_email: String,
    pub subject: Option<String>,
    pub source_capture: Value,
    pub initial_user_message: String,
    pub ingested_untrusted_external: bool,
    pub priority: i32,
}

#[derive(Debug, Clone)]
pub struct EnqueueRequestResult {
    pub request_id: String,
    pub run_id: Uuid,
    pub conversation_id: Uuid,
    pub deduplicated: bool,
}

impl PetuniaDb {
    /// Atomically creates (or deduplicates on `source_message_id`) a request, its conversation,
    /// initial primary run, and initial `user` transcript row.
    pub async fn enqueue_request_idempotent(
        &self,
        input: EnqueueRequestInput,
    ) -> Result<EnqueueRequestResult, DbError> {
        let email = normalize_email(&input.user_email);
        let user = self
            .get_user(&email)
            .await?
            .ok_or_else(|| DbError::Forbidden(format!("user {email} is not enrolled")))?;
        if user.status != UserStatus::Active {
            return Err(DbError::Forbidden(format!("user {email} is disabled")));
        }

        let scope = UserScope::new(&user.email, user.authority);
        let conv = self
            .get_or_create_conversation(&scope, &input.channel, &input.external_conversation_key)
            .await?;

        let capture_sha = canonical_json_sha256(&input.source_capture);
        let mut tx = self.pool.begin().await?;

        // Check existing deduplication key first.
        if let Some(existing) = sqlx::query(
            "SELECT r.request_id, r.conversation_id, run.run_id
             FROM requests r
             JOIN runs run ON run.request_id = r.request_id AND run.run_kind = 'primary'
             WHERE r.source_message_id = $1
             ORDER BY run.created_at ASC
             LIMIT 1",
        )
        .bind(&input.source_message_id)
        .fetch_optional(&mut *tx)
        .await?
        {
            tx.commit().await?;
            return Ok(EnqueueRequestResult {
                request_id: existing.get("request_id"),
                run_id: existing.get("run_id"),
                conversation_id: existing.get("conversation_id"),
                deduplicated: true,
            });
        }

        sqlx::query(
            "INSERT INTO requests (
                request_id, conversation_id, channel, source_message_id, user_email,
                authority_snapshot, subject, source_capture, source_capture_sha256,
                ingested_untrusted_external, status
             ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, 'queued')",
        )
        .bind(&input.request_id)
        .bind(conv.conversation_id)
        .bind(&input.channel)
        .bind(&input.source_message_id)
        .bind(&user.email)
        .bind(user.authority.as_str())
        .bind(input.subject.as_deref())
        .bind(&input.source_capture)
        .bind(&capture_sha)
        .bind(input.ingested_untrusted_external)
        .execute(&mut *tx)
        .await?;

        let run_id = Uuid::now_v7();
        sqlx::query(
            "INSERT INTO runs (
                run_id, request_id, conversation_id, run_kind, user_email,
                authority, authority_rank, status, priority
             ) VALUES ($1, $2, $3, 'primary', $4, $5, $6, 'queued', $7)",
        )
        .bind(run_id)
        .bind(&input.request_id)
        .bind(conv.conversation_id)
        .bind(&user.email)
        .bind(user.authority.as_str())
        .bind(user.authority.rank())
        .bind(input.priority)
        .execute(&mut *tx)
        .await?;

        let user_blocks = serde_json::json!([{"type": "text", "text": input.initial_user_message}]);
        let est = (input.initial_user_message.len() / 4).max(1) as i32;
        sqlx::query(
            "INSERT INTO transcripts (
                conversation_id, run_id, run_kind, turn_index, role, content, token_estimate
             ) VALUES ($1, $2, 'primary', 0, $3, $4, $5)",
        )
        .bind(conv.conversation_id)
        .bind(run_id)
        .bind(TranscriptRole::User.as_str())
        .bind(&user_blocks)
        .bind(est)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(EnqueueRequestResult {
            request_id: input.request_id,
            run_id,
            conversation_id: conv.conversation_id,
            deduplicated: false,
        })
    }

    /// Claims the next eligible primary run enforcing strict per-user FIFO and active-user checks.
    /// Uses Postgres `now()` exclusively for lease expiry and increments `lease_epoch` as fencing token.
    pub async fn claim_next_primary_run(
        &self,
        worker_id: &str,
        lease_seconds: u64,
    ) -> Result<Option<RunLease>, DbError> {
        for _ in 0..3 {
            let mut tx = self.pool.begin().await?;
            let candidate = sqlx::query(
                "SELECT r.run_id, r.request_id, r.conversation_id, r.user_email,
                        u.authority_rank, r.turn_count
                 FROM runs r
                 JOIN users u ON u.email = r.user_email AND u.status = 'active'
                 WHERE r.status = 'queued'
                   AND r.run_kind = 'primary'
                   AND NOT EXISTS (
                       SELECT 1 FROM runs active
                       WHERE active.user_email = r.user_email
                         AND active.run_kind = 'primary'
                         AND active.status = 'running'
                   )
                   AND NOT EXISTS (
                       SELECT 1 FROM runs earlier
                       WHERE earlier.user_email = r.user_email
                         AND earlier.run_kind = 'primary'
                         AND earlier.status = 'queued'
                         AND (
                             earlier.priority > r.priority
                             OR (earlier.priority = r.priority AND earlier.created_at < r.created_at)
                             OR (earlier.priority = r.priority AND earlier.created_at = r.created_at AND earlier.run_id < r.run_id)
                         )
                   )
                 ORDER BY r.priority DESC, r.created_at ASC, r.run_id ASC
                 FOR UPDATE OF r SKIP LOCKED
                 LIMIT 1",
            )
            .fetch_optional(&mut *tx)
            .await?;

            let Some(cand) = candidate else {
                tx.commit().await?;
                return Ok(None);
            };

            let run_id: Uuid = cand.get("run_id");
            let request_id: String = cand.get("request_id");
            let conversation_id: Uuid = cand.get("conversation_id");
            let user_email: String = cand.get("user_email");
            let rank: i16 = cand.get("authority_rank");
            let authority = Authority::from_rank(rank)
                .map_err(|e| DbError::InvalidData(e.to_string()))?;

            let update_res = sqlx::query(
                "UPDATE runs
                 SET status = 'running',
                     authority = $4,
                     authority_rank = $5,
                     lease_owner = $2,
                     lease_epoch = lease_epoch + 1,
                     attempt_count = attempt_count + 1,
                     lease_expires_at = now() + make_interval(secs => $3),
                     started_at = COALESCE(started_at, now()),
                     updated_at = now()
                 WHERE run_id = $1 AND status = 'queued'
                 RETURNING lease_epoch, attempt_count, turn_count, lease_expires_at",
            )
            .bind(run_id)
            .bind(worker_id)
            .bind(lease_seconds as f64)
            .bind(authority.as_str())
            .bind(authority.rank())
            .fetch_one(&mut *tx)
            .await;

            match update_res {
                Ok(updated) => {
                    sqlx::query(
                        "UPDATE requests SET status = 'running', updated_at = now()
                         WHERE request_id = $1 AND status = 'queued'",
                    )
                    .bind(&request_id)
                    .execute(&mut *tx)
                    .await?;

                    tx.commit().await?;
                    return Ok(Some(RunLease {
                        run_id,
                        request_id,
                        conversation_id,
                        user_email,
                        authority,
                        lease_owner: worker_id.to_string(),
                        lease_epoch: updated.get("lease_epoch"),
                        attempt_count: updated.get("attempt_count"),
                        turn_count: updated.get("turn_count"),
                        lease_expires_at: updated.get("lease_expires_at"),
                    }));
                }
                Err(sqlx::Error::Database(db_err))
                    if db_err.code().as_deref() == Some("23505") =>
                {
                    // Another worker concurrently claimed a run for the same user.
                    let _ = tx.rollback().await;
                    continue;
                }
                Err(e) => return Err(DbError::Sqlx(e)),
            }
        }
        Ok(None)
    }

    /// Fenced lease heartbeat using DB `now()`. Returns `Ok(Some(new_expiry))` if still owner,
    /// or `Ok(None)` if the lease was lost (caller MUST self-abort immediately).
    pub async fn renew_lease(
        &self,
        lease: &RunLease,
        lease_seconds: u64,
    ) -> Result<Option<chrono::DateTime<chrono::Utc>>, DbError> {
        let row = sqlx::query(
            "UPDATE runs
             SET lease_expires_at = now() + make_interval(secs => $4),
                 updated_at = now()
             WHERE run_id = $1
               AND lease_epoch = $2
               AND lease_owner = $3
               AND status = 'running'
             RETURNING lease_expires_at",
        )
        .bind(lease.run_id)
        .bind(lease.lease_epoch)
        .bind(&lease.lease_owner)
        .bind(lease_seconds as f64)
        .fetch_optional(&self.pool)
        .await?;

        Ok(row.map(|r| r.get("lease_expires_at")))
    }

    /// Clean step-boundary handoff on SIGTERM drain: returns run to `queued` so the next replica resumes.
    pub async fn release_lease_for_drain(
        &self,
        lease: &RunLease,
        turn_count: i32,
    ) -> Result<bool, DbError> {
        let res = sqlx::query(
            "UPDATE runs
             SET status = 'queued',
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 turn_count = $4,
                 updated_at = now()
             WHERE run_id = $1
               AND lease_epoch = $2
               AND lease_owner = $3
               AND status = 'running'",
        )
        .bind(lease.run_id)
        .bind(lease.lease_epoch)
        .bind(&lease.lease_owner)
        .bind(turn_count)
        .execute(&self.pool)
        .await?;
        Ok(res.rows_affected() == 1)
    }

    /// Reaps expired leases safely:
    /// - If the run has any `dispatching` or `reconciliation_required` effect claim, moves to `reconciliation_required` (NEVER auto-replays!).
    /// - Otherwise returns run to `queued` for clean reclaim with a higher `lease_epoch`.
    pub async fn reap_expired_leases(&self) -> Result<(u64, u64), DbError> {
        let mut tx = self.pool.begin().await?;

        let expired_runs = sqlx::query(
            "SELECT run_id, request_id
             FROM runs
             WHERE status = 'running' AND lease_expires_at < now()
             FOR UPDATE SKIP LOCKED",
        )
        .fetch_all(&mut *tx)
        .await?;

        let mut requeued = 0u64;
        let mut parked_reconcile = 0u64;

        for row in expired_runs {
            let run_id: Uuid = row.get("run_id");
            let request_id: String = row.get("request_id");

            let has_ambiguous_effect: bool = sqlx::query_scalar(
                "SELECT EXISTS (
                    SELECT 1 FROM effect_claims
                    WHERE run_id = $1 AND status IN ('dispatching', 'reconciliation_required')
                )",
            )
            .bind(run_id)
            .fetch_one(&mut *tx)
            .await?;

            if has_ambiguous_effect {
                sqlx::query(
                    "UPDATE effect_claims
                     SET status = 'reconciliation_required', updated_at = now()
                     WHERE run_id = $1 AND status = 'dispatching'",
                )
                .bind(run_id)
                .execute(&mut *tx)
                .await?;

                sqlx::query(
                    "UPDATE runs
                     SET status = 'reconciliation_required',
                         lease_owner = NULL,
                         lease_expires_at = NULL,
                         updated_at = now()
                     WHERE run_id = $1",
                )
                .bind(run_id)
                .execute(&mut *tx)
                .await?;

                sqlx::query(
                    "UPDATE requests SET status = 'reconciliation_required', updated_at = now()
                     WHERE request_id = $1",
                )
                .bind(&request_id)
                .execute(&mut *tx)
                .await?;

                parked_reconcile += 1;
            } else {
                sqlx::query(
                    "UPDATE runs
                     SET status = 'queued',
                         lease_owner = NULL,
                         lease_expires_at = NULL,
                         updated_at = now()
                     WHERE run_id = $1",
                )
                .bind(run_id)
                .execute(&mut *tx)
                .await?;
                requeued += 1;
            }
        }

        tx.commit().await?;
        Ok((requeued, parked_reconcile))
    }

    pub async fn complete_run_fenced(
        &self,
        lease: &RunLease,
        turn_count: i32,
        final_output: &str,
        final_outcome: Option<&Value>,
        request_status: RequestStatus,
    ) -> Result<(), DbError> {
        let mut tx = self.pool.begin().await?;

        // Boundary 4 check: if a pending signal arrived while we were finalizing, reject completion
        // so the runner consumes it cleanly.
        let pending_signals: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM run_signals WHERE run_id = $1 AND status = 'pending'",
        )
        .bind(lease.run_id)
        .fetch_one(&mut *tx)
        .await?;
        if pending_signals > 0 {
            return Err(DbError::Conflict("pending_signal_arrived".to_string()));
        }

        let res = sqlx::query(
            "UPDATE runs
             SET status = 'completed',
                 turn_count = $4,
                 final_output = $5,
                 final_outcome = $6,
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 completed_at = now(),
                 updated_at = now()
             WHERE run_id = $1
               AND lease_epoch = $2
               AND lease_owner = $3
               AND status = 'running'",
        )
        .bind(lease.run_id)
        .bind(lease.lease_epoch)
        .bind(&lease.lease_owner)
        .bind(turn_count)
        .bind(final_output)
        .bind(final_outcome)
        .execute(&mut *tx)
        .await?;

        if res.rows_affected() == 0 {
            return Err(DbError::LeaseLost {
                run_id: lease.run_id,
                lease_epoch: lease.lease_epoch,
                lease_owner: lease.lease_owner.clone(),
            });
        }

        sqlx::query(
            "UPDATE requests
             SET status = $2, work_outcome = COALESCE($3, work_outcome), updated_at = now()
             WHERE request_id = $1",
        )
        .bind(&lease.request_id)
        .bind(request_status.as_str())
        .bind(final_outcome)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(())
    }

    pub async fn fail_run_fenced(
        &self,
        lease: &RunLease,
        turn_count: i32,
        error_payload: &Value,
    ) -> Result<(), DbError> {
        let mut tx = self.pool.begin().await?;
        let res = sqlx::query(
            "UPDATE runs
             SET status = 'failed',
                 turn_count = $4,
                 error = $5,
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 completed_at = now(),
                 updated_at = now()
             WHERE run_id = $1
               AND lease_epoch = $2
               AND lease_owner = $3
               AND status = 'running'",
        )
        .bind(lease.run_id)
        .bind(lease.lease_epoch)
        .bind(&lease.lease_owner)
        .bind(turn_count)
        .bind(error_payload)
        .execute(&mut *tx)
        .await?;

        if res.rows_affected() == 0 {
            return Err(DbError::LeaseLost {
                run_id: lease.run_id,
                lease_epoch: lease.lease_epoch,
                lease_owner: lease.lease_owner.clone(),
            });
        }

        sqlx::query(
            "UPDATE requests SET status = 'failed', updated_at = now() WHERE request_id = $1",
        )
        .bind(&lease.request_id)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(())
    }

    /// Cancels a run unless an ambiguous/post-boundary effect claim exists—in which case
    /// `reconciliation_required` wins over clean `cancelled` (SPEC §6.2/§6.3 invariant).
    pub async fn cancel_run_fenced(
        &self,
        lease: &RunLease,
        turn_count: i32,
    ) -> Result<RunStatus, DbError> {
        let mut tx = self.pool.begin().await?;

        let has_ambiguous: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM effect_claims
                WHERE run_id = $1 AND status IN ('dispatching', 'reconciliation_required')
            )",
        )
        .bind(lease.run_id)
        .fetch_one(&mut *tx)
        .await?;

        let target_status = if has_ambiguous {
            sqlx::query(
                "UPDATE effect_claims
                 SET status = 'reconciliation_required', updated_at = now()
                 WHERE run_id = $1 AND status = 'dispatching'",
            )
            .bind(lease.run_id)
            .execute(&mut *tx)
            .await?;
            RunStatus::ReconciliationRequired
        } else {
            RunStatus::Cancelled
        };

        let res = sqlx::query(
            "UPDATE runs
             SET status = $4,
                 turn_count = $5,
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 completed_at = now(),
                 updated_at = now()
             WHERE run_id = $1
               AND lease_epoch = $2
               AND lease_owner = $3
               AND status = 'running'",
        )
        .bind(lease.run_id)
        .bind(lease.lease_epoch)
        .bind(&lease.lease_owner)
        .bind(target_status.as_str())
        .bind(turn_count)
        .execute(&mut *tx)
        .await?;

        if res.rows_affected() == 0 {
            return Err(DbError::LeaseLost {
                run_id: lease.run_id,
                lease_epoch: lease.lease_epoch,
                lease_owner: lease.lease_owner.clone(),
            });
        }

        // Mark any remaining pending steers as superseded_by_cancel, and pending cancels as applied.
        sqlx::query(
            "UPDATE run_signals
             SET status = CASE WHEN signal_type = 'cancel' THEN 'applied' ELSE 'superseded_by_cancel' END,
                 consumed_at = now(),
                 consumed_turn_index = $2
             WHERE run_id = $1 AND status = 'pending'",
        )
        .bind(lease.run_id)
        .bind(turn_count)
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            "UPDATE requests SET status = $2, updated_at = now() WHERE request_id = $1",
        )
        .bind(&lease.request_id)
        .bind(target_status.as_str())
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(target_status)
    }

    /// Enqueues a `steer` or `cancel` signal fenced by `expected_run_id` and optional `idempotency_key`.
    /// Rejects late steers against non-active runs (`already_delivered` / `run_not_active`).
    pub async fn enqueue_signal(
        &self,
        run_id: Uuid,
        expected_run_id: Uuid,
        signal_type: SignalType,
        sender_email: &str,
        payload: Value,
        idempotency_key: Option<&str>,
    ) -> Result<i64, DbError> {
        if run_id != expected_run_id {
            return Err(DbError::Conflict(format!(
                "expected_run_id {expected_run_id} does not match target run_id {run_id}"
            )));
        }

        let mut tx = self.pool.begin().await?;

        // Idempotent replay check first.
        if let Some(key) = idempotency_key
            && let Some(existing_id) = sqlx::query_scalar::<_, i64>(
                "SELECT signal_id FROM run_signals WHERE run_id = $1 AND idempotency_key = $2",
            )
            .bind(run_id)
            .bind(key)
            .fetch_optional(&mut *tx)
            .await?
            {
                tx.commit().await?;
                return Ok(existing_id);
            }

        let run_status: Option<String> =
            sqlx::query_scalar("SELECT status FROM runs WHERE run_id = $1 FOR UPDATE")
                .bind(run_id)
                .fetch_optional(&mut *tx)
                .await?;

        let Some(status_s) = run_status else {
            return Err(DbError::NotFound(format!("run {run_id}")));
        };

        if !matches!(status_s.as_str(), "queued" | "running" | "waiting_confirmation") {
            return Err(DbError::Conflict(format!(
                "run {run_id} is {status_s}; late {:?} rejected",
                signal_type
            )));
        }

        if signal_type == SignalType::Steer {
            let final_reply_done: bool = sqlx::query_scalar(
                "SELECT EXISTS (
                    SELECT 1 FROM effect_claims
                    WHERE run_id = $1 AND status = 'completed' AND outbound_message_count > 0
                )",
            )
            .bind(run_id)
            .fetch_one(&mut *tx)
            .await?;
            if final_reply_done {
                return Err(DbError::Conflict("already_delivered".to_string()));
            }
        }

        let sender = normalize_email(sender_email);
        let signal_id: i64 = sqlx::query_scalar(
            "INSERT INTO run_signals (run_id, expected_run_id, idempotency_key, signal_type, sender_email, payload)
             VALUES ($1, $2, $3, $4, $5, $6)
             RETURNING signal_id",
        )
        .bind(run_id)
        .bind(expected_run_id)
        .bind(idempotency_key)
        .bind(signal_type.as_str())
        .bind(&sender)
        .bind(&payload)
        .fetch_one(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(signal_id)
    }

    /// Reads pending signals in FIFO `signal_id` order while verifying active lease ownership.
    pub async fn fetch_pending_signals_fenced(
        &self,
        lease: &RunLease,
    ) -> Result<Vec<PendingSignal>, DbError> {
        let owns: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM runs
                WHERE run_id = $1 AND lease_epoch = $2 AND lease_owner = $3 AND status = 'running'
            )",
        )
        .bind(lease.run_id)
        .bind(lease.lease_epoch)
        .bind(&lease.lease_owner)
        .fetch_one(&self.pool)
        .await?;
        if !owns {
            return Err(DbError::LeaseLost {
                run_id: lease.run_id,
                lease_epoch: lease.lease_epoch,
                lease_owner: lease.lease_owner.clone(),
            });
        }

        let rows = sqlx::query(
            "SELECT signal_id, run_id, signal_type, sender_email, payload, created_at
             FROM run_signals
             WHERE run_id = $1 AND status = 'pending'
             ORDER BY signal_id ASC",
        )
        .bind(lease.run_id)
        .fetch_all(&self.pool)
        .await?;

        let mut out = Vec::with_capacity(rows.len());
        for r in rows {
            let st: String = r.get("signal_type");
            let signal_type = SignalType::parse(&st)
                .ok_or_else(|| DbError::InvalidData(format!("invalid signal type {st}")))?;
            out.push(PendingSignal {
                signal_id: r.get("signal_id"),
                run_id: r.get("run_id"),
                signal_type,
                sender_email: r.get("sender_email"),
                payload: r.get("payload"),
                created_at: r.get("created_at"),
            });
        }
        Ok(out)
    }

    pub async fn mark_signal_consumed_fenced(
        &self,
        lease: &RunLease,
        signal_id: i64,
        status: &str,
        turn_index: i32,
    ) -> Result<(), DbError> {
        let mut tx = self.pool.begin().await?;
        let owns: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM runs
                WHERE run_id = $1 AND lease_epoch = $2 AND lease_owner = $3 AND status = 'running'
            )",
        )
        .bind(lease.run_id)
        .bind(lease.lease_epoch)
        .bind(&lease.lease_owner)
        .fetch_one(&mut *tx)
        .await?;
        if !owns {
            return Err(DbError::LeaseLost {
                run_id: lease.run_id,
                lease_epoch: lease.lease_epoch,
                lease_owner: lease.lease_owner.clone(),
            });
        }

        sqlx::query(
            "UPDATE run_signals
             SET status = $2, consumed_at = now(), consumed_turn_index = $3
             WHERE signal_id = $1 AND run_id = $4 AND status = 'pending'",
        )
        .bind(signal_id)
        .bind(status)
        .bind(turn_index)
        .bind(lease.run_id)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(())
    }

    pub async fn has_pending_cancel_signal(&self, run_id: Uuid) -> Result<bool, DbError> {
        let has_cancel: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM run_signals
                WHERE run_id = $1 AND status = 'pending' AND signal_type = 'cancel'
            )",
        )
        .bind(run_id)
        .fetch_one(&self.pool)
        .await?;
        Ok(has_cancel)
    }

    pub async fn get_run(&self, run_id: Uuid) -> Result<Option<RunRow>, DbError> {
        let row = sqlx::query(
            "SELECT run_id, request_id, conversation_id, parent_run_id, run_kind,
                    user_email, authority_rank, status, lease_owner, lease_epoch,
                    turn_count, attempt_count, final_output, final_outcome, error
             FROM runs WHERE run_id = $1",
        )
        .bind(run_id)
        .fetch_optional(&self.pool)
        .await?;

        let Some(r) = row else {
            return Ok(None);
        };
        let rank: i16 = r.get("authority_rank");
        let authority = Authority::from_rank(rank)
            .map_err(|e| DbError::InvalidData(e.to_string()))?;
        let status_s: String = r.get("status");
        let status = RunStatus::parse(&status_s)
            .ok_or_else(|| DbError::InvalidData(format!("invalid run status {status_s}")))?;
        let kind_s: String = r.get("run_kind");
        let run_kind = match kind_s.as_str() {
            "primary" => RunKind::Primary,
            "subagent" => RunKind::Subagent,
            other => return Err(DbError::InvalidData(format!("invalid run_kind {other}"))),
        };
        Ok(Some(RunRow {
            run_id: r.get("run_id"),
            request_id: r.get("request_id"),
            conversation_id: r.get("conversation_id"),
            parent_run_id: r.get("parent_run_id"),
            run_kind,
            user_email: r.get("user_email"),
            authority,
            status,
            lease_owner: r.get("lease_owner"),
            lease_epoch: r.get("lease_epoch"),
            turn_count: r.get("turn_count"),
            attempt_count: r.get("attempt_count"),
            final_output: r.get("final_output"),
            final_outcome: r.get("final_outcome"),
            error: r.get("error"),
        }))
    }
}
