// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::models::{PendingSignal, RunLease, RunRow};
use crate::{DbError, PetuniaDb};
use petunia_types::{
    canonical_json_sha256, normalize_email, Authority, RequestStatus, RunKind, RunStatus,
    SignalType, TranscriptRole, UserScope, UserStatus,
};
use serde_json::{json, Value};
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrainReleaseOutcome {
    Released,
    ReconciliationRequired,
    LeaseLost,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SteerConsumeOutcome {
    Applied {
        sender_is_owner: bool,
        sender_authority: Authority,
    },
    RejectedStale,
    AlreadyConsumed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreWriteSignalCheck {
    pub authorized_cancel: bool,
    pub authorized_steer: bool,
}

impl PetuniaDb {
    /// Atomically creates (or deduplicates on `source_message_id`) a request, its conversation,
    /// and its initial primary run.
    ///
    /// Security & isolation invariants:
    /// - Uses atomic `ON CONFLICT DO NOTHING` so concurrent duplicate retries never raise 23505.
    /// - Strictly rejects cross-user deduplication matches (`DbError::Forbidden`) so one user
    ///   can never discover another user's `request_id`, `conversation_id`, or `run_id`.
    /// - Does NOT append the `User` transcript row at enqueue time; the row is materialized
    ///   atomically on first claim so queued Request B never contaminates active Run A.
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

        let inserted_req: Option<String> = sqlx::query_scalar(
            "INSERT INTO requests (
                request_id, conversation_id, channel, source_message_id, user_email,
                authority_snapshot, subject, initial_user_message, source_capture,
                source_capture_sha256, ingested_untrusted_external, status
             ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, 'queued')
             ON CONFLICT (source_message_id) DO NOTHING
             RETURNING request_id",
        )
        .bind(&input.request_id)
        .bind(conv.conversation_id)
        .bind(&input.channel)
        .bind(&input.source_message_id)
        .bind(&user.email)
        .bind(user.authority.as_str())
        .bind(input.subject.as_deref())
        .bind(&input.initial_user_message)
        .bind(&input.source_capture)
        .bind(&capture_sha)
        .bind(input.ingested_untrusted_external)
        .fetch_optional(&mut *tx)
        .await?;

        if inserted_req.is_none() {
            // Another transaction already created this source_message_id; verify strict ownership!
            let existing = sqlx::query(
                "SELECT r.request_id, r.conversation_id, r.user_email, run.run_id
                 FROM requests r
                 JOIN runs run ON run.request_id = r.request_id AND run.run_kind = 'primary'
                 WHERE r.source_message_id = $1
                 ORDER BY run.created_at ASC
                 LIMIT 1",
            )
            .bind(&input.source_message_id)
            .fetch_optional(&mut *tx)
            .await?;

            let Some(existing) = existing else {
                return Err(DbError::Conflict(format!(
                    "source_message_id {} exists without primary run",
                    input.source_message_id
                )));
            };

            let existing_owner: String = existing.get("user_email");
            if existing_owner != user.email {
                return Err(DbError::Forbidden(
                    "source_message_id belongs to another user".to_string(),
                ));
            }

            tx.commit().await?;
            return Ok(EnqueueRequestResult {
                request_id: existing.get("request_id"),
                run_id: existing.get("run_id"),
                conversation_id: existing.get("conversation_id"),
                deduplicated: true,
            });
        }

        let run_id = Uuid::now_v7();
        sqlx::query(
            "INSERT INTO runs (
                run_id, request_id, conversation_id, run_kind, user_email,
                authority, authority_rank, status, priority, initial_message_materialized
             ) VALUES ($1, $2, $3, 'primary', $4, $5, $6, 'queued', $7, false)",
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

        tx.commit().await?;
        Ok(EnqueueRequestResult {
            request_id: input.request_id,
            run_id,
            conversation_id: conv.conversation_id,
            deduplicated: false,
        })
    }

    /// Claims the next eligible primary run enforcing strict per-user FIFO and active-user checks.
    /// Uses Postgres `now()` exclusively for lease expiry, increments `lease_epoch` as fencing
    /// token, and materializes the initial `User` transcript row once on first claim.
    pub async fn claim_next_primary_run(
        &self,
        worker_id: &str,
        lease_seconds: u64,
    ) -> Result<Option<RunLease>, DbError> {
        for _ in 0..3 {
            let mut tx = self.pool.begin().await?;
            let candidate = sqlx::query(
                "SELECT r.run_id, r.request_id, r.conversation_id, r.user_email,
                        u.authority_rank, r.turn_count, r.initial_message_materialized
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
            let already_materialized: bool = cand.get("initial_message_materialized");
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
                     initial_message_materialized = true,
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
                    // Materialize initial User transcript row once upon first activation so
                    // queued runs never interleave into an earlier active run's transcript.
                    if !already_materialized {
                        let req_row = sqlx::query(
                            "SELECT initial_user_message, ingested_untrusted_external, channel
                             FROM requests WHERE request_id = $1",
                        )
                        .bind(&request_id)
                        .fetch_one(&mut *tx)
                        .await?;

                        let initial_msg: String = req_row.get("initial_user_message");
                        let untrusted: bool = req_row.get("ingested_untrusted_external");
                        let channel: String = req_row.get("channel");
                        let user_blocks = json!([{"type": "text", "text": initial_msg}]);
                        let meta = json!({
                            "ingested_untrusted_external": untrusted,
                            "source_channel": channel,
                        });
                        let est = (initial_msg.len() / 4).max(1) as i32;

                        sqlx::query(
                            "INSERT INTO transcripts (
                                conversation_id, run_id, run_kind, turn_index, role,
                                content, provider_metadata, token_estimate
                             ) VALUES ($1, $2, 'primary', 0, $3, $4, $5, $6)",
                        )
                        .bind(conversation_id)
                        .bind(run_id)
                        .bind(TranscriptRole::User.as_str())
                        .bind(&user_blocks)
                        .bind(&meta)
                        .bind(est)
                        .execute(&mut *tx)
                        .await?;
                    }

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
                    let _ = tx.rollback().await;
                    continue;
                }
                Err(e) => return Err(DbError::Sqlx(e)),
            }
        }
        Ok(None)
    }

    /// Fenced lease heartbeat executed on the dedicated `heartbeat_pool` using DB `now()`.
    /// Requires `lease_expires_at > now()` so an expired lease can NEVER be resurrected.
    pub async fn renew_lease(
        &self,
        lease: &RunLease,
        lease_seconds: u64,
    ) -> Result<Option<time::OffsetDateTime>, DbError> {
        let row = sqlx::query(
            "UPDATE runs
             SET lease_expires_at = now() + make_interval(secs => $4),
                 updated_at = now()
             WHERE run_id = $1
               AND lease_epoch = $2
               AND lease_owner = $3
               AND status = 'running'
               AND lease_expires_at > now()
             RETURNING lease_expires_at",
        )
        .bind(lease.run_id)
        .bind(lease.lease_epoch)
        .bind(&lease.lease_owner)
        .bind(lease_seconds as f64)
        .fetch_optional(&self.heartbeat_pool)
        .await?;

        Ok(row.map(|r| r.get("lease_expires_at")))
    }

    /// Clean step-boundary handoff on SIGTERM drain.
    /// If any `dispatching` / `reconciliation_required` effect claim exists, promotes to
    /// `reconciliation_required` instead of re-queueing.
    pub async fn release_lease_for_drain(
        &self,
        lease: &RunLease,
        turn_count: i32,
    ) -> Result<DrainReleaseOutcome, DbError> {
        let mut tx = self.pool.begin().await?;
        match Self::lock_fenced_run(&mut tx, lease).await {
            Ok(()) => {}
            Err(DbError::LeaseLost { .. }) => return Ok(DrainReleaseOutcome::LeaseLost),
            Err(e) => return Err(e),
        }

        let has_ambiguous: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM effect_claims
                WHERE run_id = $1 AND status IN ('dispatching', 'reconciliation_required')
            )",
        )
        .bind(lease.run_id)
        .fetch_one(&mut *tx)
        .await?;

        if has_ambiguous {
            sqlx::query(
                "UPDATE effect_claims
                 SET status = 'reconciliation_required', updated_at = now()
                 WHERE run_id = $1 AND status = 'dispatching'",
            )
            .bind(lease.run_id)
            .execute(&mut *tx)
            .await?;

            sqlx::query(
                "UPDATE runs
                 SET status = 'reconciliation_required',
                     lease_owner = NULL,
                     lease_expires_at = NULL,
                     turn_count = $2,
                     updated_at = now()
                 WHERE run_id = $1",
            )
            .bind(lease.run_id)
            .bind(turn_count)
            .execute(&mut *tx)
            .await?;

            sqlx::query(
                "UPDATE requests SET status = 'reconciliation_required', updated_at = now()
                 WHERE request_id = $1",
            )
            .bind(&lease.request_id)
            .execute(&mut *tx)
            .await?;

            tx.commit().await?;
            return Ok(DrainReleaseOutcome::ReconciliationRequired);
        }

        sqlx::query(
            "UPDATE runs
             SET status = 'queued',
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 turn_count = $2,
                 updated_at = now()
             WHERE run_id = $1",
        )
        .bind(lease.run_id)
        .bind(turn_count)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(DrainReleaseOutcome::Released)
    }

    /// Reaps expired leases safely:
    /// - If the run has any `dispatching` or `reconciliation_required` effect claim, moves to
    ///   `reconciliation_required` (NEVER auto-replays!).
    /// - Otherwise returns run to `queued` for clean reclaim with a higher `lease_epoch`.
    pub async fn reap_expired_leases(&self) -> Result<(u64, u64), DbError> {
        let mut tx = self.pool.begin().await?;

        let expired_runs = sqlx::query(
            "SELECT run_id, request_id
             FROM runs
             WHERE status = 'running' AND lease_expires_at <= now()
             FOR NO KEY UPDATE SKIP LOCKED",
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

    /// Boundary 4 fenced finalization: acquires row lock on `runs` FIRST, THEN verifies zero
    /// pending `run_signals` while holding that lock so an accepted signal can never be swallowed.
    pub async fn complete_run_fenced(
        &self,
        lease: &RunLease,
        turn_count: i32,
        final_output: &str,
        final_outcome: Option<&Value>,
        request_status: RequestStatus,
    ) -> Result<(), DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        let pending_signals: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM run_signals WHERE run_id = $1 AND status = 'pending'",
        )
        .bind(lease.run_id)
        .fetch_one(&mut *tx)
        .await?;
        if pending_signals > 0 {
            return Err(DbError::Conflict("pending_signal_arrived".to_string()));
        }

        sqlx::query(
            "UPDATE runs
             SET status = 'completed',
                 turn_count = $2,
                 final_output = $3,
                 final_outcome = $4,
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 completed_at = now(),
                 updated_at = now()
             WHERE run_id = $1",
        )
        .bind(lease.run_id)
        .bind(turn_count)
        .bind(final_output)
        .bind(final_outcome)
        .execute(&mut *tx)
        .await?;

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

    /// Atomically parks an active run in `waiting_confirmation` or `reconciliation_required`,
    /// updating `runs`, `requests`, and releasing the lease under the fenced run lock.
    pub async fn park_run_fenced(
        &self,
        lease: &RunLease,
        turn_count: i32,
        target_status: RunStatus,
    ) -> Result<(), DbError> {
        if !matches!(
            target_status,
            RunStatus::WaitingConfirmation | RunStatus::ReconciliationRequired
        ) {
            return Err(DbError::InvalidData(format!(
                "invalid park status {:?}",
                target_status
            )));
        }

        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        sqlx::query(
            "UPDATE runs
             SET status = $2,
                 turn_count = $3,
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 updated_at = now()
             WHERE run_id = $1",
        )
        .bind(lease.run_id)
        .bind(target_status.as_str())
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
        Ok(())
    }

    /// Fails a run under the fenced run lock. If any ambiguous (`dispatching` /
    /// `reconciliation_required`) effect claim exists, promotes to `reconciliation_required`
    /// instead of plain `failed`.
    pub async fn fail_run_fenced(
        &self,
        lease: &RunLease,
        turn_count: i32,
        error_payload: &Value,
    ) -> Result<RunStatus, DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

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
            RunStatus::Failed
        };

        sqlx::query(
            "UPDATE runs
             SET status = $2,
                 turn_count = $3,
                 error = $4,
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 completed_at = now(),
                 updated_at = now()
             WHERE run_id = $1",
        )
        .bind(lease.run_id)
        .bind(target_status.as_str())
        .bind(turn_count)
        .bind(error_payload)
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

    /// Cancels a run unless an ambiguous/post-boundary effect claim exists—in which case
    /// `reconciliation_required` wins over clean `cancelled` (SPEC §6.2/§6.3 invariant).
    pub async fn cancel_run_fenced(
        &self,
        lease: &RunLease,
        turn_count: i32,
    ) -> Result<RunStatus, DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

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

        sqlx::query(
            "UPDATE runs
             SET status = $2,
                 turn_count = $3,
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 completed_at = now(),
                 updated_at = now()
             WHERE run_id = $1",
        )
        .bind(lease.run_id)
        .bind(target_status.as_str())
        .bind(turn_count)
        .execute(&mut *tx)
        .await?;

        // Mark pending authorized cancels as `applied`, unauthorized/disabled cancels as
        // `rejected_stale`, and pending steers as `superseded_by_cancel`.
        sqlx::query(
            "UPDATE run_signals s
             SET status = CASE
                     WHEN s.signal_type = 'steer' THEN 'superseded_by_cancel'
                     WHEN EXISTS (
                         SELECT 1 FROM users u
                         WHERE u.email = s.sender_email
                           AND u.status = 'active'
                           AND (u.email = $3 OR u.authority = 'admin')
                     ) THEN 'applied'
                     ELSE 'rejected_stale'
                 END,
                 consumed_at = now(),
                 consumed_turn_index = $2
             WHERE s.run_id = $1 AND s.status = 'pending'",
        )
        .bind(lease.run_id)
        .bind(turn_count)
        .bind(&lease.user_email)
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

    /// Enqueues a `steer` or `cancel` signal fenced by `expected_run_id`, active owner/admin
    /// authorization, and atomic `idempotency_key` deduplication.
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

        let sender = normalize_email(sender_email);
        let mut tx = self.pool.begin().await?;

        let run_row = sqlx::query(
            "SELECT status, user_email FROM runs WHERE run_id = $1 FOR NO KEY UPDATE",
        )
        .bind(run_id)
        .fetch_optional(&mut *tx)
        .await?;

        let Some(run_row) = run_row else {
            return Err(DbError::NotFound(format!("run {run_id}")));
        };
        let status_s: String = run_row.get("status");
        let run_owner: String = run_row.get("user_email");

        // Enforce active owner-or-admin authorization BEFORE inspecting idempotency keys or inserting!
        let sender_row = sqlx::query(
            "SELECT status, authority_rank FROM users WHERE email = $1",
        )
        .bind(&sender)
        .fetch_optional(&mut *tx)
        .await?;

        let authorized = match sender_row {
            Some(r) => {
                let u_status: String = r.get("status");
                let u_rank: i16 = r.get("authority_rank");
                u_status == "active"
                    && (sender == run_owner || u_rank == Authority::Admin.rank())
            }
            None => false,
        };
        if !authorized {
            return Err(DbError::Forbidden(format!(
                "sender {sender} is not authorized to signal run {run_id}"
            )));
        }

        // Idempotent replay check (authorized sender only).
        if let Some(key) = idempotency_key
            && let Some(existing) = sqlx::query(
                "SELECT signal_id, sender_email, signal_type
                 FROM run_signals
                 WHERE run_id = $1 AND idempotency_key = $2",
            )
            .bind(run_id)
            .bind(key)
            .fetch_optional(&mut *tx)
            .await?
        {
            let ex_sender: String = existing.get("sender_email");
            let ex_type: String = existing.get("signal_type");
            if ex_sender != sender || ex_type != signal_type.as_str() {
                return Err(DbError::Conflict(
                    "idempotency_key already used with a different sender or signal_type"
                        .to_string(),
                ));
            }
            tx.commit().await?;
            return Ok(existing.get("signal_id"));
        }

        if !matches!(status_s.as_str(), "queued" | "running" | "waiting_confirmation") {
            return Err(DbError::Conflict(format!(
                "run {run_id} is {status_s}; late {:?} rejected",
                signal_type
            )));
        }

        if signal_type == SignalType::Steer {
            // Only a completed FINAL REPLY blocks late steers (not arbitrary intermediate writes).
            let final_reply_done: bool = sqlx::query_scalar(
                "SELECT EXISTS (
                    SELECT 1 FROM effect_claims
                    WHERE run_id = $1 AND status = 'completed' AND is_final_reply = true
                )",
            )
            .bind(run_id)
            .fetch_one(&mut *tx)
            .await?;
            if final_reply_done {
                return Err(DbError::Conflict("already_delivered".to_string()));
            }
        }

        let inserted: Option<i64> = sqlx::query_scalar(
            "INSERT INTO run_signals (run_id, expected_run_id, idempotency_key, signal_type, sender_email, payload)
             VALUES ($1, $2, $3, $4, $5, $6)
             ON CONFLICT (run_id, idempotency_key) WHERE idempotency_key IS NOT NULL DO NOTHING
             RETURNING signal_id",
        )
        .bind(run_id)
        .bind(expected_run_id)
        .bind(idempotency_key)
        .bind(signal_type.as_str())
        .bind(&sender)
        .bind(&payload)
        .fetch_optional(&mut *tx)
        .await?;

        let signal_id = if let Some(id) = inserted {
            id
        } else if let Some(key) = idempotency_key {
            let existing = sqlx::query(
                "SELECT signal_id, sender_email, signal_type
                 FROM run_signals
                 WHERE run_id = $1 AND idempotency_key = $2",
            )
            .bind(run_id)
            .bind(key)
            .fetch_one(&mut *tx)
            .await?;
            let ex_sender: String = existing.get("sender_email");
            let ex_type: String = existing.get("signal_type");
            if ex_sender != sender || ex_type != signal_type.as_str() {
                return Err(DbError::Conflict(
                    "idempotency_key conflict with different sender or signal_type".to_string(),
                ));
            }
            existing.get("signal_id")
        } else {
            return Err(DbError::InvalidData("signal insert returned no row".into()));
        };

        tx.commit().await?;
        Ok(signal_id)
    }

    /// Reads pending signals in FIFO `signal_id` order while verifying active unexpired lease ownership.
    pub async fn fetch_pending_signals_fenced(
        &self,
        lease: &RunLease,
    ) -> Result<Vec<PendingSignal>, DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        let rows = sqlx::query(
            "SELECT signal_id, run_id, signal_type, sender_email, payload, created_at
             FROM run_signals
             WHERE run_id = $1 AND status = 'pending'
             ORDER BY signal_id ASC",
        )
        .bind(lease.run_id)
        .fetch_all(&mut *tx)
        .await?;

        tx.commit().await?;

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

    /// Atomically locks the fenced run, re-resolves sender status/authority in Postgres,
    /// appends `TranscriptRole::Steer`, and marks the signal `applied` (or `rejected_stale`)
    /// inside ONE transaction so a crash can never apply a steer twice.
    pub async fn consume_steer_signal_fenced(
        &self,
        lease: &RunLease,
        signal_id: i64,
        turn_index: i32,
    ) -> Result<SteerConsumeOutcome, DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        let sig_row = sqlx::query(
            "SELECT sender_email, payload, status
             FROM run_signals
             WHERE signal_id = $1 AND run_id = $2 AND signal_type = 'steer'
             FOR UPDATE",
        )
        .bind(signal_id)
        .bind(lease.run_id)
        .fetch_optional(&mut *tx)
        .await?;

        let Some(sig_row) = sig_row else {
            tx.commit().await?;
            return Ok(SteerConsumeOutcome::AlreadyConsumed);
        };
        let status: String = sig_row.get("status");
        if status != "pending" {
            tx.commit().await?;
            return Ok(SteerConsumeOutcome::AlreadyConsumed);
        }

        let sender_email: String = sig_row.get("sender_email");
        let payload: Value = sig_row.get("payload");

        let sender_row = sqlx::query(
            "SELECT status, authority_rank FROM users WHERE email = $1",
        )
        .bind(&sender_email)
        .fetch_optional(&mut *tx)
        .await?;

        let valid_sender = match sender_row {
            Some(r) => {
                let u_status: String = r.get("status");
                let u_rank: i16 = r.get("authority_rank");
                if u_status == "active" {
                    let auth = Authority::from_rank(u_rank)
                        .map_err(|e| DbError::InvalidData(e.to_string()))?;
                    let is_owner = sender_email == lease.user_email;
                    let is_admin = auth == Authority::Admin;
                    if is_owner || is_admin {
                        Some((is_owner, auth))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            None => None,
        };

        let steer_text = payload
            .get("message")
            .or_else(|| payload.get("text"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();

        let Some((sender_is_owner, sender_authority)) = valid_sender else {
            sqlx::query(
                "UPDATE run_signals
                 SET status = 'rejected_stale', consumed_at = now(), consumed_turn_index = $2
                 WHERE signal_id = $1 AND status = 'pending'",
            )
            .bind(signal_id)
            .bind(turn_index)
            .execute(&mut *tx)
            .await?;
            tx.commit().await?;
            return Ok(SteerConsumeOutcome::RejectedStale);
        };

        if steer_text.is_empty() {
            sqlx::query(
                "UPDATE run_signals
                 SET status = 'rejected_stale', consumed_at = now(), consumed_turn_index = $2
                 WHERE signal_id = $1 AND status = 'pending'",
            )
            .bind(signal_id)
            .bind(turn_index)
            .execute(&mut *tx)
            .await?;
            tx.commit().await?;
            return Ok(SteerConsumeOutcome::RejectedStale);
        }

        let content = json!([{"type": "text", "text": steer_text}]);
        let est = (steer_text.len() / 4).max(1) as i32;
        sqlx::query(
            "INSERT INTO transcripts (
                conversation_id, run_id, run_kind, turn_index, role, content, token_estimate
             ) VALUES ($1, $2, 'primary', $3, $4, $5, $6)",
        )
        .bind(lease.conversation_id)
        .bind(lease.run_id)
        .bind(turn_index)
        .bind(TranscriptRole::Steer.as_str())
        .bind(&content)
        .bind(est)
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            "UPDATE run_signals
             SET status = 'applied', consumed_at = now(), consumed_turn_index = $2
             WHERE signal_id = $1 AND status = 'pending'",
        )
        .bind(signal_id)
        .bind(turn_index)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(SteerConsumeOutcome::Applied {
            sender_is_owner,
            sender_authority,
        })
    }

    /// Pre-write / pre-final-reply fenced boundary check under the run row lock.
    /// Rejects stale/unauthorized pending cancel signals as `rejected_stale` and returns
    /// whether any authorized `cancel` (or, when `check_steer = true`, authorized `steer`)
    /// is currently pending. Fails closed with `DbError::LeaseLost` if ownership expired.
    pub async fn check_pre_write_signals_fenced(
        &self,
        lease: &RunLease,
        turn_index: i32,
        check_steer: bool,
    ) -> Result<PreWriteSignalCheck, DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        let rows = sqlx::query(
            "SELECT s.signal_id, s.signal_type, s.sender_email, s.payload,
                    (u.status = 'active' AND (u.email = $2 OR u.authority = 'admin')) AS is_authorized
             FROM run_signals s
             LEFT JOIN users u ON u.email = s.sender_email
             WHERE s.run_id = $1 AND s.status = 'pending'
             ORDER BY s.signal_id ASC
             FOR UPDATE OF s",
        )
        .bind(lease.run_id)
        .bind(&lease.user_email)
        .fetch_all(&mut *tx)
        .await?;

        let mut authorized_cancel = false;
        let mut authorized_steer = false;
        let mut stale_ids: Vec<i64> = Vec::new();

        for r in rows {
            let sid: i64 = r.get("signal_id");
            let stype: String = r.get("signal_type");
            let is_auth: bool = r.get::<Option<bool>, _>("is_authorized").unwrap_or(false);
            if !is_auth {
                stale_ids.push(sid);
                continue;
            }
            if stype == "cancel" {
                authorized_cancel = true;
            } else if check_steer && stype == "steer" {
                let payload: Value = r.get("payload");
                let text = payload
                    .get("message")
                    .or_else(|| payload.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if text.is_empty() {
                    stale_ids.push(sid);
                } else {
                    authorized_steer = true;
                }
            }
        }

        if !stale_ids.is_empty() {
            sqlx::query(
                "UPDATE run_signals
                 SET status = 'rejected_stale', consumed_at = now(), consumed_turn_index = $2
                 WHERE signal_id = ANY($1) AND status = 'pending'",
            )
            .bind(&stale_ids)
            .bind(turn_index)
            .execute(&mut *tx)
            .await?;
        }

        tx.commit().await?;
        Ok(PreWriteSignalCheck {
            authorized_cancel,
            authorized_steer,
        })
    }

    pub async fn mark_signal_consumed_fenced(
        &self,
        lease: &RunLease,
        signal_id: i64,
        status: &str,
        turn_index: i32,
    ) -> Result<(), DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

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

    /// Checks whether an active, owner-or-admin-authorized pending cancel signal exists for `run_id`.
    /// Used by the worker doorbell and reconnect reconciliation to trigger live stream aborts.
    pub async fn has_authorized_pending_cancel_signal(&self, run_id: Uuid) -> Result<bool, DbError> {
        let has_cancel: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1
                FROM run_signals s
                JOIN runs r ON r.run_id = s.run_id
                JOIN users u ON u.email = s.sender_email
                WHERE s.run_id = $1
                  AND s.status = 'pending'
                  AND s.signal_type = 'cancel'
                  AND u.status = 'active'
                  AND (u.email = r.user_email OR u.authority = 'admin')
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
