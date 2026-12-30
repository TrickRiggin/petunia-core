// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::models::{PendingSignal, RunLease, RunRow};
use crate::{DbError, PetuniaDb};
use petunia_types::{
    canonical_json_sha256, normalize_email,
    AdminScope, Authority, ContentBlock, EffectClass, OwnershipMode, RequestStatus, RunKind,
    RunStatus, SignalType, TranscriptRole, UserScope, UserStatus,
};
use serde_json::{json, Value};
use sqlx::Row;
use std::time::Instant;
use time::OffsetDateTime;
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
pub struct LeaseRenewal {
    pub lease_expires_at: OffsetDateTime,
    pub db_now: OffsetDateTime,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrainReleaseOutcome {
    Released,
    ReconciliationRequired,
    LeaseLost,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelRunOutcome {
    Cancelled,
    ReconciliationRequired,
    /// No active owner-or-admin pending cancel signal remained at lock time (e.g., sender was disabled
    /// after live doorbell fired). The run remains `running` and stale signals are marked `rejected_stale`.
    NoAuthorizedCancel,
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
    pub requester_active: bool,
    pub requester_authority: Authority,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinalReplyReservation {
    Reserved {
        effect_claim_id: String,
    },
    AlreadyCompleted {
        effect_claim_id: String,
        external_receipt_id: Option<String>,
        safe_output: Option<Value>,
    },
    AmbiguousExisting {
        effect_claim_id: String,
    },
    AlreadyNotExecuted { effect_claim_id: String },
    PendingConfirmation { effect_claim_id: String },
    ActionMismatch { effect_claim_id: String },
    BlockedByCancel,
    BlockedBySteer,
    RequesterDisabled,
    RequesterDemoted { new_authority: Authority },
    GuardSuspended { guard_key: String, reason: String },
    GuardOpen { guard_key: String },
    DailyCapExceeded { guard_key: String, limit: i32, used: i32 },
}

#[derive(Debug, Clone, Copy)]
pub struct FinalReplyGuardPolicy<'a> {
    pub guard_key: Option<&'a str>,
    pub daily_limit_units: Option<i32>,
    pub mutation_units: i32,
}

impl PetuniaDb {
    /// Atomically creates (or deduplicates on `source_message_id`) a request, its conversation,
    /// and its initial primary run.
    ///
    /// - Uses atomic `ON CONFLICT DO NOTHING` so concurrent duplicate retries never raise 23505.
    /// - Strictly rejects cross-user deduplication matches (`DbError::Forbidden`).
    /// - Defers materializing the `User` transcript row until first claim so queued runs never
    ///   contaminate an active run on the same conversation.
    pub async fn enqueue_request_idempotent(
        &self,
        input: EnqueueRequestInput,
    ) -> Result<EnqueueRequestResult, DbError> {
        let mut tx = self.pool.begin().await?;
        let res = self
            .enqueue_request_idempotent_with_blocks_tx(&mut tx, input, None)
            .await?;
        tx.commit().await?;
        Ok(res)
    }

    /// Same as `enqueue_request_idempotent`, atomically validating, redacting, and persisting
    /// immutable multimodal `initial_user_blocks` (strictly `Text` / `Image` blocks) at admission.
    pub async fn enqueue_request_with_blocks(
        &self,
        input: EnqueueRequestInput,
        initial_user_blocks: Option<&[petunia_types::ContentBlock]>,
    ) -> Result<EnqueueRequestResult, DbError> {
        // Q5: Validate untrusted multimodal blocks BEFORE opening the Postgres transaction so
        // strict image decoding never holds transaction locks.
        let validated = match initial_user_blocks {
            Some(blocks) => Some(
                petunia_types::ValidatedUserBlocks::try_new(blocks)
                    .map_err(DbError::InvalidData)?,
            ),
            None => None,
        };
        let mut tx = self.pool.begin().await?;
        let res = self
            .enqueue_request_idempotent_with_blocks_tx(&mut tx, input, validated.as_ref())
            .await?;
        tx.commit().await?;
        Ok(res)
    }

    /// Transactional request + conversation + primary run enqueue used by both standalone
    /// `enqueue_request_idempotent` and atomic multi-replica Cron slot firing.
    pub(crate) async fn enqueue_request_idempotent_tx(
        &self,
        tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
        input: EnqueueRequestInput,
    ) -> Result<EnqueueRequestResult, DbError> {
        self.enqueue_request_idempotent_with_blocks_tx(tx, input, None)
            .await
    }

    async fn enqueue_request_idempotent_with_blocks_tx(
        &self,
        tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
        input: EnqueueRequestInput,
        initial_user_blocks: Option<&petunia_types::ValidatedUserBlocks>,
    ) -> Result<EnqueueRequestResult, DbError> {
        let email = normalize_email(&input.user_email);
        let user_row = sqlx::query(
            "SELECT email, authority_rank, status FROM users WHERE email = $1",
        )
        .bind(&email)
        .fetch_optional(&mut **tx)
        .await?
        .ok_or_else(|| DbError::Forbidden(format!("user {email} is not enrolled")))?;

        let status_str: String = user_row.get("status");
        if status_str != UserStatus::Active.as_str() {
            return Err(DbError::Forbidden(format!("user {email} is disabled")));
        }
        let rank: i16 = user_row.get("authority_rank");
        let authority =
            Authority::from_rank(rank).map_err(|e| DbError::InvalidData(e.to_string()))?;
        let user_email: String = user_row.get("email");

        let new_conv_id = Uuid::now_v7();
        let conv_id: Uuid = sqlx::query_scalar(
            "INSERT INTO conversations (conversation_id, channel, external_key, user_email)
             VALUES ($1, $2, $3, $4)
             ON CONFLICT (channel, external_key, user_email)
             DO UPDATE SET updated_at = clock_timestamp()
             RETURNING conversation_id",
        )
        .bind(new_conv_id)
        .bind(&input.channel)
        .bind(&input.external_conversation_key)
        .bind(&user_email)
        .fetch_one(&mut **tx)
        .await?;

        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_initial_msg = petunia_types::redact_sensitive_text_with_secrets(
            &input.initial_user_message,
            &secret_refs,
        );
        let safe_subject = input
            .subject
            .as_deref()
            .map(|s| petunia_types::redact_sensitive_text_with_secrets(s, &secret_refs));
        let safe_initial_blocks: Option<Value> = match initial_user_blocks {
            Some(validated) => {
                let redacted = validated.redact_for_storage(&secret_refs);
                Some(
                    serde_json::to_value(&redacted)
                        .map_err(|e| DbError::InvalidData(e.to_string()))?,
                )
            }
            None => None,
        };
        let safe_source_capture =
            petunia_types::sanitize_safe_output_with_secrets(&input.source_capture, &secret_refs);
        let capture_sha = canonical_json_sha256(&safe_source_capture);

        let inserted_req: Option<String> = sqlx::query_scalar(
            "INSERT INTO requests (
                request_id, conversation_id, channel, source_message_id, user_email,
                authority_snapshot, subject, initial_user_message, initial_user_blocks,
                source_capture, source_capture_sha256, ingested_untrusted_external, status
             ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, 'queued')
             ON CONFLICT (source_message_id) DO NOTHING
             RETURNING request_id",
        )
        .bind(&input.request_id)
        .bind(conv_id)
        .bind(&input.channel)
        .bind(&input.source_message_id)
        .bind(&user_email)
        .bind(authority.as_str())
        .bind(safe_subject.as_deref())
        .bind(&safe_initial_msg)
        .bind(&safe_initial_blocks)
        .bind(&safe_source_capture)
        .bind(&capture_sha)
        .bind(input.ingested_untrusted_external)
        .fetch_optional(&mut **tx)
        .await?;

        if inserted_req.is_none() {
            let existing = sqlx::query(
                "SELECT r.request_id, r.conversation_id, r.user_email, run.run_id
                 FROM requests r
                 JOIN runs run ON run.request_id = r.request_id AND run.run_kind = 'primary'
                 WHERE r.source_message_id = $1
                 ORDER BY run.created_at ASC
                 LIMIT 1",
            )
            .bind(&input.source_message_id)
            .fetch_optional(&mut **tx)
            .await?;

            let Some(existing) = existing else {
                return Err(DbError::Conflict(format!(
                    "source_message_id {} exists without primary run",
                    input.source_message_id
                )));
            };

            let existing_owner: String = existing.get("user_email");
            if existing_owner != user_email {
                return Err(DbError::Forbidden(
                    "source_message_id belongs to another user".to_string(),
                ));
            }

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
        .bind(conv_id)
        .bind(&user_email)
        .bind(authority.as_str())
        .bind(authority.rank())
        .bind(input.priority)
        .execute(&mut **tx)
        .await?;

        Ok(EnqueueRequestResult {
            request_id: input.request_id,
            run_id,
            conversation_id: conv_id,
            deduplicated: false,
        })
    }

    /// Claims the next eligible primary run enforcing strict per-user FIFO and active-user checks.
    /// Uses Postgres `clock_timestamp()` for lease expiry, increments `lease_epoch` as fencing token,
    /// closes any stranded prior-run `ToolCall` row BEFORE materializing this run's initial `User`
    /// message, and materializes the `User` row once on first claim.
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

            // Apply any deferred skill/memory prefix refresh strictly on a FRESH run claim (never
            // when reclaiming an already-materialized mid-run lease after a worker crash, which
            // would mutate the system prefix mid-tool-loop; `complete_run_fenced` consumes it on exit).
            if !already_materialized {
                sqlx::query(
                    "UPDATE conversations
                     SET prompt_epoch = prompt_epoch + 1,
                         frozen_system_hash = NULL,
                         frozen_request_shape = NULL,
                         frozen_tool_contract_hash = NULL,
                         frozen_memory_snapshot = NULL,
                         frozen_skills_index = NULL,
                         metadata = COALESCE(metadata, '{}'::jsonb) - 'prefix_refresh_pending',
                         updated_at = clock_timestamp()
                     WHERE conversation_id = $1
                       AND COALESCE((metadata->>'prefix_refresh_pending')::boolean, false) = true",
                )
                .bind(conversation_id)
                .execute(&mut *tx)
                .await?;
            }

            let claimed_at_monotonic = Instant::now();
            let update_res = sqlx::query(
                "UPDATE runs
                 SET status = 'running',
                     authority = $4,
                     authority_rank = $5,
                     lease_owner = $2,
                     lease_epoch = lease_epoch + 1,
                     attempt_count = attempt_count + 1,
                     initial_message_materialized = true,
                     lease_expires_at = clock_timestamp() + make_interval(secs => $3),
                     started_at = COALESCE(started_at, clock_timestamp()),
                     updated_at = clock_timestamp()
                 WHERE run_id = $1 AND status = 'queued'
                 RETURNING lease_epoch, attempt_count, turn_count, lease_expires_at, clock_timestamp() AS db_now",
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
                    if !already_materialized {
                        // Cross-run orphan guard: if a prior failed/reconciled run left an unanswered
                        // `tool_call` as the latest primary transcript row on this conversation,
                        // close it synthetically BEFORE appending this run's `user` message!
                        let latest_row = sqlx::query(
                            "SELECT run_id, turn_index, role, content, provider_metadata
                             FROM transcripts
                             WHERE conversation_id = $1
                               AND run_kind = 'primary'
                               AND role <> 'compaction_checkpoint'
                             ORDER BY seq DESC
                             LIMIT 1",
                        )
                        .bind(conversation_id)
                        .fetch_optional(&mut *tx)
                        .await?;

                        if let Some(last) = latest_row
                            && last.get::<String, _>("role") == "tool_call"
                        {
                            let orphan_run_id: Uuid = last.get("run_id");
                            let orphan_turn: i32 = last.get("turn_index");
                            let orphan_content: Value = last.get("content");
                            let orphan_meta: Option<Value> = last.get("provider_metadata");
                            let blocks: Vec<ContentBlock> =
                                serde_json::from_value(orphan_content).unwrap_or_default();

                            let mut synthetic_results = Vec::new();
                            for blk in blocks {
                                if let ContentBlock::ToolCall {
                                    call_id,
                                    provider_call_id,
                                    name,
                                    arguments,
                                    ..
                                } = blk
                                {
                                    let safe_out = json!({
                                        "aborted": true,
                                        "reason": "previous run terminated before tool results were recorded; verify system state before retrying",
                                        "tool": name,
                                    });
                                    let tc_id = format!(
                                        "{}_{}_{}_xrun_recover",
                                        orphan_run_id.simple(),
                                        orphan_turn,
                                        call_id
                                    );
                                    let locked_keys = self.locked_argument_keys_for_tool(&name);
                                    let effective_args =
                                        petunia_types::strip_locked_arguments_from_value(
                                            &arguments,
                                            &locked_keys,
                                        );
                                    let db_secrets = self.redaction_secrets();
                                    let secret_refs: Vec<&str> =
                                        db_secrets.iter().map(String::as_str).collect();
                                    let safe_orphan_args =
                                        petunia_types::sanitize_safe_output_with_secrets(
                                            &effective_args,
                                            &secret_refs,
                                        );
                                    sqlx::query(
                                        "INSERT INTO tool_calls (
                                            tool_call_id, run_id, turn_index, canonical_tool_id,
                                            external_tool_name, arguments, arguments_sha256,
                                            effect_class, status, safe_output, safe_error, duration_ms
                                         ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, 'aborted_synthetic', $9, $10, 0)
                                         ON CONFLICT (tool_call_id) DO NOTHING",
                                    )
                                    .bind(&tc_id)
                                    .bind(orphan_run_id)
                                    .bind(orphan_turn)
                                    .bind(&name)
                                    .bind(&name)
                                    .bind(safe_orphan_args)
                                    .bind(canonical_json_sha256(&effective_args))
                                    .bind(EffectClass::Write.as_str())
                                    .bind(&safe_out)
                                    .bind(json!({"code": "cross_run_orphan_recovery"}))
                                    .execute(&mut *tx)
                                    .await?;

                                    synthetic_results.push(ContentBlock::ToolResult {
                                        call_id,
                                        provider_call_id,
                                        tool_name: name,
                                        is_error: true,
                                        content: safe_out,
                                        images: Vec::new(),
                                    });
                                }
                            }

                            if !synthetic_results.is_empty() {
                                let res_json = serde_json::to_value(&synthetic_results)
                                    .map_err(|e| DbError::InvalidData(e.to_string()))?;
                                let est = (res_json.to_string().len() / 4).max(1) as i32;
                                sqlx::query(
                                    "INSERT INTO transcripts (
                                        conversation_id, run_id, run_kind, turn_index, role,
                                        content, provider_metadata, token_estimate
                                     ) VALUES ($1, $2, 'primary', $3, 'tool_result', $4, $5, $6)",
                                )
                                .bind(conversation_id)
                                .bind(orphan_run_id)
                                .bind(orphan_turn)
                                .bind(&res_json)
                                .bind(orphan_meta.as_ref())
                                .bind(est)
                                .execute(&mut *tx)
                                .await?;
                            }
                        }

                        let req_row = sqlx::query(
                            "SELECT initial_user_message, initial_user_blocks, ingested_untrusted_external, channel
                             FROM requests WHERE request_id = $1",
                        )
                        .bind(&request_id)
                        .fetch_one(&mut *tx)
                        .await?;

                        let db_secrets = self.redaction_secrets();
                        let secret_refs: Vec<&str> =
                            db_secrets.iter().map(String::as_str).collect();
                        let initial_msg: String = petunia_types::redact_sensitive_text_with_secrets(
                            &req_row.get::<String, _>("initial_user_message"),
                            &secret_refs,
                        );
                        let initial_blocks_raw: Option<Value> = req_row.get("initial_user_blocks");
                        let untrusted: bool = req_row.get("ingested_untrusted_external");
                        let channel: String = req_row.get("channel");
                        let (user_blocks, est) = if let Some(raw_blocks) = initial_blocks_raw
                            && let Ok(parsed) = serde_json::from_value::<Vec<ContentBlock>>(raw_blocks)
                            && !parsed.is_empty()
                        {
                            let sanitized: Vec<ContentBlock> = parsed
                                .into_iter()
                                .map(|blk| match blk {
                                    ContentBlock::Text {
                                        text,
                                        thought_signature,
                                    } => ContentBlock::Text {
                                        text: petunia_types::redact_sensitive_text_with_secrets(
                                            &text,
                                            &secret_refs,
                                        ),
                                        thought_signature,
                                    },
                                    ContentBlock::Image {
                                        media_type,
                                        data_base64,
                                        detail,
                                        source_path,
                                        width,
                                        height,
                                        is_animated,
                                    } => ContentBlock::Image {
                                        media_type,
                                        data_base64,
                                        detail,
                                        source_path: source_path.map(|sp| {
                                            petunia_types::redact_sensitive_text_with_secrets(
                                                &sp,
                                                &secret_refs,
                                            )
                                        }),
                                        width,
                                        height,
                                        is_animated,
                                    },
                                    other => other,
                                })
                                .collect();
                            let tokens = petunia_types::estimate_content_blocks_tokens(&sanitized)
                                .min(i32::MAX as u64) as i32;
                            let val = serde_json::to_value(&sanitized)
                                .map_err(|e| DbError::InvalidData(e.to_string()))?;
                            (val, tokens)
                        } else {
                            let est = (initial_msg.len() / 4).max(1) as i32;
                            (json!([{"type": "text", "text": initial_msg}]), est)
                        };
                        let meta = json!({
                            "ingested_untrusted_external": untrusted,
                            "source_channel": channel,
                        });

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
                        "UPDATE requests SET status = 'running', updated_at = clock_timestamp()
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
                        claimed_db_now: updated.get("db_now"),
                        claimed_at_monotonic,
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

    /// Fenced lease heartbeat executed on the dedicated `heartbeat_pool`.
    /// Uses a two-statement lock-then-check transaction so `clock_timestamp()` is ALWAYS
    /// evaluated strictly AFTER acquiring the `FOR NO KEY UPDATE` row lock!
    pub async fn renew_lease(
        &self,
        lease: &RunLease,
        lease_seconds: u64,
    ) -> Result<Option<LeaseRenewal>, DbError> {
        let mut tx = self.heartbeat_pool.begin().await?;
        let expires_at: Option<OffsetDateTime> = sqlx::query_scalar(
            "SELECT lease_expires_at
             FROM runs
             WHERE run_id = $1
               AND request_id = $2
               AND conversation_id = $3
               AND user_email = $4
               AND lease_epoch = $5
               AND lease_owner = $6
               AND status = 'running'
             FOR NO KEY UPDATE",
        )
        .bind(lease.run_id)
        .bind(&lease.request_id)
        .bind(lease.conversation_id)
        .bind(&lease.user_email)
        .bind(lease.lease_epoch)
        .bind(&lease.lease_owner)
        .fetch_optional(&mut *tx)
        .await?;

        let Some(expires_at) = expires_at else {
            tx.rollback().await?;
            return Ok(None);
        };

        let still_valid: bool = sqlx::query_scalar("SELECT ($1 > clock_timestamp())")
            .bind(expires_at)
            .fetch_one(&mut *tx)
            .await?;
        if !still_valid {
            tx.rollback().await?;
            return Ok(None);
        }

        let row = sqlx::query(
            "UPDATE runs
             SET lease_expires_at = clock_timestamp() + make_interval(secs => $2),
                 updated_at = clock_timestamp()
             WHERE run_id = $1
             RETURNING lease_expires_at, clock_timestamp() AS db_now",
        )
        .bind(lease.run_id)
        .bind(lease_seconds as f64)
        .fetch_one(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(Some(LeaseRenewal {
            lease_expires_at: row.get("lease_expires_at"),
            db_now: row.get("db_now"),
        }))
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
                 SET status = 'reconciliation_required', updated_at = clock_timestamp()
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
                     turn_count = GREATEST(turn_count, $2),
                     updated_at = clock_timestamp()
                 WHERE run_id = $1",
            )
            .bind(lease.run_id)
            .bind(turn_count)
            .execute(&mut *tx)
            .await?;

            sqlx::query(
                "UPDATE requests SET status = 'reconciliation_required', updated_at = clock_timestamp()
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
                 turn_count = GREATEST(turn_count, $2),
                 updated_at = clock_timestamp()
             WHERE run_id = $1",
        )
        .bind(lease.run_id)
        .bind(turn_count)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(DrainReleaseOutcome::Released)
    }

    /// Reaps expired leases safely using `clock_timestamp()`:
    /// - If the run has any `dispatching` or `reconciliation_required` effect claim, moves to
    ///   `reconciliation_required` (NEVER auto-replays!).
    /// - Otherwise returns run to `queued` for clean reclaim with a higher `lease_epoch`.
    pub async fn reap_expired_leases(&self) -> Result<(u64, u64), DbError> {
        let mut tx = self.pool.begin().await?;

        let expired_runs = sqlx::query(
            "SELECT run_id, request_id, run_kind
             FROM runs
             WHERE status = 'running' AND lease_expires_at <= clock_timestamp()
             FOR NO KEY UPDATE SKIP LOCKED",
        )
        .fetch_all(&mut *tx)
        .await?;

        let mut requeued = 0u64;
        let mut parked_reconcile = 0u64;

        for row in expired_runs {
            let run_id: Uuid = row.get("run_id");
            let request_id: String = row.get("request_id");
            let run_kind: String = row.get("run_kind");

            // Expired child subagent runs are driven inline by their parent and NEVER requeued!
            if run_kind == "subagent" {
                sqlx::query(
                    "UPDATE runs
                     SET status = 'failed',
                         lease_owner = NULL,
                         lease_expires_at = NULL,
                         error = COALESCE(error, '{\"code\":\"subagent_lease_expired\"}'::jsonb),
                         completed_at = clock_timestamp(),
                         updated_at = clock_timestamp()
                     WHERE run_id = $1",
                )
                .bind(run_id)
                .execute(&mut *tx)
                .await?;
                continue;
            }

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
                     SET status = 'reconciliation_required', updated_at = clock_timestamp()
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
                         updated_at = clock_timestamp()
                     WHERE run_id = $1",
                )
                .bind(run_id)
                .execute(&mut *tx)
                .await?;

                sqlx::query(
                    "UPDATE requests SET status = 'reconciliation_required', updated_at = clock_timestamp()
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
                         updated_at = clock_timestamp()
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
                 turn_count = GREATEST(turn_count, $2),
                 final_output = $3,
                 final_outcome = $4,
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 completed_at = clock_timestamp(),
                 updated_at = clock_timestamp()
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
             SET status = $2, work_outcome = COALESCE($3, work_outcome), updated_at = clock_timestamp()
             WHERE request_id = $1",
        )
        .bind(&lease.request_id)
        .bind(request_status.as_str())
        .bind(final_outcome)
        .execute(&mut *tx)
        .await?;

        // Apply any deferred skill/memory prefix refresh cleanly now that this run has completed.
        sqlx::query(
            "UPDATE conversations
             SET prompt_epoch = prompt_epoch + 1,
                 frozen_system_hash = NULL,
                 frozen_request_shape = NULL,
                 frozen_tool_contract_hash = NULL,
                 frozen_memory_snapshot = NULL,
                 frozen_skills_index = NULL,
                 metadata = COALESCE(metadata, '{}'::jsonb) - 'prefix_refresh_pending',
                 updated_at = clock_timestamp()
             WHERE conversation_id = $1
               AND COALESCE((metadata->>'prefix_refresh_pending')::boolean, false) = true",
        )
        .bind(lease.conversation_id)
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

        if target_status == RunStatus::ReconciliationRequired {
            sqlx::query(
                "UPDATE effect_claims
                 SET status = 'reconciliation_required',
                     last_worker_id = $2,
                     last_lease_epoch = $3,
                     updated_at = clock_timestamp()
                 WHERE run_id = $1 AND status = 'dispatching'",
            )
            .bind(lease.run_id)
            .bind(&lease.lease_owner)
            .bind(lease.lease_epoch)
            .execute(&mut *tx)
            .await?;
        }

        sqlx::query(
            "UPDATE runs
             SET status = $2,
                 turn_count = GREATEST(turn_count, $3),
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 updated_at = clock_timestamp()
             WHERE run_id = $1",
        )
        .bind(lease.run_id)
        .bind(target_status.as_str())
        .bind(turn_count)
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            "UPDATE requests SET status = $2, updated_at = clock_timestamp() WHERE request_id = $1",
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
                 SET status = 'reconciliation_required', updated_at = clock_timestamp()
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
                 turn_count = GREATEST(turn_count, $3),
                 error = $4,
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 completed_at = clock_timestamp(),
                 updated_at = clock_timestamp()
             WHERE run_id = $1",
        )
        .bind(lease.run_id)
        .bind(target_status.as_str())
        .bind(turn_count)
        .bind(error_payload)
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            "UPDATE requests SET status = $2, updated_at = clock_timestamp() WHERE request_id = $1",
        )
        .bind(&lease.request_id)
        .bind(target_status.as_str())
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(target_status)
    }

    /// Cancels a run ONLY if at least one currently active owner-or-admin pending `cancel` signal
    /// exists under the fenced run lock. If all pending cancel signals have been revoked (e.g.,
    /// the admin was disabled after the doorbell fired), marks them `rejected_stale`, leaves the
    /// run `running`, and returns `CancelRunOutcome::NoAuthorizedCancel`.
    pub async fn cancel_run_fenced(
        &self,
        lease: &RunLease,
        turn_count: i32,
    ) -> Result<CancelRunOutcome, DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        let pending_cancels = sqlx::query(
            "SELECT s.signal_id,
                    (u.status = 'active' AND (u.email = $2 OR u.authority = 'admin')) AS is_authorized
             FROM run_signals s
             LEFT JOIN users u ON u.email = s.sender_email
             WHERE s.run_id = $1 AND s.status = 'pending' AND s.signal_type = 'cancel'
             FOR UPDATE OF s",
        )
        .bind(lease.run_id)
        .bind(&lease.user_email)
        .fetch_all(&mut *tx)
        .await?;

        let mut authorized_ids: Vec<i64> = Vec::new();
        let mut stale_ids: Vec<i64> = Vec::new();
        for r in pending_cancels {
            let sid: i64 = r.get("signal_id");
            if r.get::<Option<bool>, _>("is_authorized").unwrap_or(false) {
                authorized_ids.push(sid);
            } else {
                stale_ids.push(sid);
            }
        }

        if !stale_ids.is_empty() {
            sqlx::query(
                "UPDATE run_signals
                 SET status = 'rejected_stale', consumed_at = clock_timestamp(), consumed_turn_index = $2
                 WHERE signal_id = ANY($1) AND status = 'pending'",
            )
            .bind(&stale_ids)
            .bind(turn_count)
            .execute(&mut *tx)
            .await?;
        }

        if authorized_ids.is_empty() {
            // No authorized pending cancel signal remains! Do NOT terminate the run.
            tx.commit().await?;
            return Ok(CancelRunOutcome::NoAuthorizedCancel);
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

        let (target_status, outcome) = if has_ambiguous {
            sqlx::query(
                "UPDATE effect_claims
                 SET status = 'reconciliation_required', updated_at = clock_timestamp()
                 WHERE run_id = $1 AND status = 'dispatching'",
            )
            .bind(lease.run_id)
            .execute(&mut *tx)
            .await?;
            (
                RunStatus::ReconciliationRequired,
                CancelRunOutcome::ReconciliationRequired,
            )
        } else {
            (RunStatus::Cancelled, CancelRunOutcome::Cancelled)
        };

        sqlx::query(
            "UPDATE runs
             SET status = $2,
                 turn_count = GREATEST(turn_count, $3),
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 completed_at = clock_timestamp(),
                 updated_at = clock_timestamp()
             WHERE run_id = $1",
        )
        .bind(lease.run_id)
        .bind(target_status.as_str())
        .bind(turn_count)
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            "UPDATE run_signals
             SET status = 'applied', consumed_at = clock_timestamp(), consumed_turn_index = $2
             WHERE signal_id = ANY($1) AND status = 'pending'",
        )
        .bind(&authorized_ids)
        .bind(turn_count)
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            "UPDATE run_signals
             SET status = 'superseded_by_cancel', consumed_at = clock_timestamp(), consumed_turn_index = $2
             WHERE run_id = $1 AND status = 'pending' AND signal_type = 'steer'",
        )
        .bind(lease.run_id)
        .bind(turn_count)
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            "UPDATE requests SET status = $2, updated_at = clock_timestamp() WHERE request_id = $1",
        )
        .bind(&lease.request_id)
        .bind(target_status.as_str())
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(outcome)
    }

    /// Enqueues a `steer` or `cancel` signal fenced by `expected_run_id`, active owner/admin
    /// authorization, and atomic `idempotency_key` deduplication.
    ///
    /// Boundary 5 invariant: checks `already_delivered` (any `is_final_reply = true` claim in
    /// `claimed`, `dispatching`, or `completed`) BEFORE rejecting completed runs for `Steer`.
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

        let sender_row =
            sqlx::query("SELECT status, authority_rank FROM users WHERE email = $1")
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

        // Boundary 5: Check final-reply reservation/delivery BEFORE run-status check for Steer!
        if signal_type == SignalType::Steer {
            let final_reply_claimed_or_done: bool = sqlx::query_scalar(
                "SELECT EXISTS (
                    SELECT 1 FROM effect_claims
                    WHERE run_id = $1
                      AND is_final_reply = true
                      AND status IN ('claimed', 'dispatching', 'completed')
                )",
            )
            .bind(run_id)
            .fetch_one(&mut *tx)
            .await?;
            if final_reply_claimed_or_done {
                return Err(DbError::Conflict("already_delivered".to_string()));
            }
        }

        if !matches!(status_s.as_str(), "queued" | "running" | "waiting_confirmation") {
            return Err(DbError::Conflict(format!(
                "run {run_id} is {status_s}; late {:?} rejected",
                signal_type
            )));
        }

        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_payload =
            petunia_types::sanitize_safe_output_with_secrets(&payload, &secret_refs);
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
        .bind(&safe_payload)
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

        let sender_row =
            sqlx::query("SELECT status, authority_rank FROM users WHERE email = $1")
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

        // Preserve leading horizontal indentation (spaces/tabs) so indented Markdown code blocks
        // like `"    CONFIRM <64hex>"` are NEVER normalized into valid confirmation commands!
        let raw_steer = payload
            .get("message")
            .or_else(|| payload.get("text"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let steer_text = raw_steer
            .trim_matches(|c| c == '\r' || c == '\n')
            .to_string();

        let Some((sender_is_owner, sender_authority)) = valid_sender else {
            sqlx::query(
                "UPDATE run_signals
                 SET status = 'rejected_stale', consumed_at = clock_timestamp(), consumed_turn_index = $2
                 WHERE signal_id = $1 AND status = 'pending'",
            )
            .bind(signal_id)
            .bind(turn_index)
            .execute(&mut *tx)
            .await?;
            tx.commit().await?;
            return Ok(SteerConsumeOutcome::RejectedStale);
        };

        if steer_text.trim().is_empty() {
            sqlx::query(
                "UPDATE run_signals
                 SET status = 'rejected_stale', consumed_at = clock_timestamp(), consumed_turn_index = $2
                 WHERE signal_id = $1 AND status = 'pending'",
            )
            .bind(signal_id)
            .bind(turn_index)
            .execute(&mut *tx)
            .await?;
            tx.commit().await?;
            return Ok(SteerConsumeOutcome::RejectedStale);
        }

        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_steer =
            petunia_types::redact_sensitive_text_with_secrets(&steer_text, &secret_refs);
        let content = json!([{"type": "text", "text": safe_steer}]);
        let steer_meta = json!({
            "sender_email": sender_email,
            "sender_is_owner": sender_is_owner,
            "signal_id": signal_id,
        });
        let est = (safe_steer.len() / 4).max(1) as i32;
        sqlx::query(
            "INSERT INTO transcripts (
                conversation_id, run_id, run_kind, turn_index, role, content, provider_metadata, token_estimate
             ) VALUES ($1, $2, 'primary', $3, $4, $5, $6, $7)",
        )
        .bind(lease.conversation_id)
        .bind(lease.run_id)
        .bind(turn_index)
        .bind(TranscriptRole::Steer.as_str())
        .bind(&content)
        .bind(&steer_meta)
        .bind(est)
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            "UPDATE run_signals
             SET status = 'applied', consumed_at = clock_timestamp(), consumed_turn_index = $2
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

    /// Pre-write fenced boundary check under the run row lock.
    /// Re-verifies BOTH live requester status/authority AND pending signals, rejecting stale/
    /// unauthorized signals as `rejected_stale`. Fails closed with `DbError::LeaseLost` if expired.
    pub async fn check_pre_write_signals_fenced(
        &self,
        lease: &RunLease,
        turn_index: i32,
        check_steer: bool,
    ) -> Result<PreWriteSignalCheck, DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        let req_user = sqlx::query("SELECT status, authority_rank FROM users WHERE email = $1")
            .bind(&lease.user_email)
            .fetch_optional(&mut *tx)
            .await?;
        let (requester_active, requester_authority) = match req_user {
            Some(r) => {
                let s: String = r.get("status");
                let rank: i16 = r.get("authority_rank");
                let auth = Authority::from_rank(rank)
                    .map_err(|e| DbError::InvalidData(e.to_string()))?;
                (s == "active", auth)
            }
            None => (false, Authority::Employee),
        };

        let (authorized_cancel, authorized_steer) =
            Self::evaluate_pending_signals_in_tx(&mut tx, lease, turn_index, check_steer).await?;

        tx.commit().await?;
        Ok(PreWriteSignalCheck {
            authorized_cancel,
            authorized_steer,
            requester_active,
            requester_authority,
        })
    }

    /// Binds a minted opaque `context_handle` SHA-256 digest and expiry to the active fenced run.
    pub async fn bind_run_context_handle_fenced(
        &self,
        lease: &RunLease,
        handle_sha256: &str,
        ttl_seconds: u64,
    ) -> Result<(), DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;
        sqlx::query(
            "UPDATE runs
             SET opaque_context_handle_sha256 = $2,
                 opaque_context_expires_at = clock_timestamp() + make_interval(secs => $3::DOUBLE PRECISION),
                 updated_at = clock_timestamp()
             WHERE run_id = $1",
        )
        .bind(lease.run_id)
        .bind(handle_sha256)
        .bind(ttl_seconds.max(60) as f64)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }

    /// Atomic pre-FinalReply boundary (`SPEC.md` §6.2): acquires `lock_fenced_run`, verifies live
    /// requester active status + required authority, checks BOTH pending cancel AND pending steer
    /// signals, and—only if neither blocks—atomically inserts/claims the `is_final_reply = true`
    /// `effect_claims` row in `'dispatching'` state inside the SAME transaction so no concurrent
    /// `enqueue_signal(..., Steer)` can squeeze between checking and dispatch!
    #[allow(clippy::too_many_arguments)]
    pub async fn reserve_final_reply_claim_fenced(
        &self,
        lease: &RunLease,
        turn_index: i32,
        min_authority_rank: i16,
        effect_key: &str,
        canonical_tool_id: &str,
        arguments_sha256: &str,
        ownership_mode: OwnershipMode,
    ) -> Result<FinalReplyReservation, DbError> {
        let (res, _attempt_no, _reserved_units) = self
            .reserve_final_reply_claim_guarded_fenced(
                lease,
                turn_index,
                min_authority_rank,
                effect_key,
                canonical_tool_id,
                arguments_sha256,
                ownership_mode,
                None,
            )
            .await?;
        Ok(res)
    }

    /// Full lane-guarded + attempt-tracked variant of `reserve_final_reply_claim_fenced`:
    /// reserves worst-case units in `credential_lane_guards` (when configured in `engine` mode),
    /// persists `(guard_key, reserved_units)` on `effect_claims`, and inserts an immutable
    /// `effect_claim_attempts` row with `phase = 'claimed'` and `boundary_crossed_at = NULL`.
    #[allow(clippy::too_many_arguments)]
    pub async fn reserve_final_reply_claim_guarded_fenced(
        &self,
        lease: &RunLease,
        turn_index: i32,
        min_authority_rank: i16,
        effect_key: &str,
        canonical_tool_id: &str,
        arguments_sha256: &str,
        ownership_mode: OwnershipMode,
        guard_policy: Option<FinalReplyGuardPolicy<'_>>,
    ) -> Result<(FinalReplyReservation, i32, i32), DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        let req_user = sqlx::query("SELECT status, authority_rank FROM users WHERE email = $1")
            .bind(&lease.user_email)
            .fetch_optional(&mut *tx)
            .await?;
        let Some(r) = req_user else {
            tx.commit().await?;
            return Ok((FinalReplyReservation::RequesterDisabled, 0, 0));
        };
        if r.get::<String, _>("status") != "active" {
            tx.commit().await?;
            return Ok((FinalReplyReservation::RequesterDisabled, 0, 0));
        }
        let live_rank: i16 = r.get("authority_rank");
        if live_rank < min_authority_rank {
            let new_authority = Authority::from_rank(live_rank)
                .map_err(|e| DbError::InvalidData(e.to_string()))?;
            tx.commit().await?;
            return Ok((FinalReplyReservation::RequesterDemoted { new_authority }, 0, 0));
        }

        let (authorized_cancel, authorized_steer) =
            Self::evaluate_pending_signals_in_tx(&mut tx, lease, turn_index, true).await?;

        if authorized_cancel {
            tx.commit().await?;
            return Ok((FinalReplyReservation::BlockedByCancel, 0, 0));
        }
        if authorized_steer {
            tx.commit().await?;
            return Ok((FinalReplyReservation::BlockedBySteer, 0, 0));
        }

        // Lock ALL existing `is_final_reply = true` claims on this request so a completed,
        // ambiguous, pending, or mismatched claim can NEVER be bypassed across turns or edits!
        let existing_rows = sqlx::query(
            "SELECT effect_claim_id, run_id, status, canonical_tool_id, arguments_sha256,
                    external_receipt_id, safe_output
             FROM effect_claims
             WHERE request_id = $1 AND is_final_reply = true
             ORDER BY created_at ASC
             FOR UPDATE",
        )
        .bind(&lease.request_id)
        .fetch_all(&mut *tx)
        .await?;

        let mut matching_reclaim: Option<String> = None;
        let mut not_executed_count: usize = 0;
        for ex in &existing_rows {
            let cid: String = ex.get("effect_claim_id");
            let ex_run_id: Uuid = ex.get("run_id");
            let st: String = ex.get("status");
            let ex_tool: String = ex.get("canonical_tool_id");
            let ex_sha: String = ex.get("arguments_sha256");

            match st.as_str() {
                "completed" => {
                    let external_receipt_id: Option<String> = ex.get("external_receipt_id");
                    let safe_output: Option<Value> = ex.get("safe_output");
                    tx.commit().await?;
                    return Ok((
                        FinalReplyReservation::AlreadyCompleted {
                            effect_claim_id: cid,
                            external_receipt_id,
                            safe_output,
                        },
                        0,
                        0,
                    ));
                }
                "dispatching" => {
                    if ex_run_id == lease.run_id {
                        sqlx::query(
                            "UPDATE effect_claims
                             SET status = 'reconciliation_required',
                                 last_worker_id = $2,
                                 last_lease_epoch = $3,
                                 updated_at = clock_timestamp()
                             WHERE effect_claim_id = $1 AND status = 'dispatching'",
                        )
                        .bind(&cid)
                        .bind(&lease.lease_owner)
                        .bind(lease.lease_epoch)
                        .execute(&mut *tx)
                        .await?;
                    } else {
                        sqlx::query(
                            "UPDATE effect_claims
                             SET status = 'reconciliation_required',
                                 updated_at = clock_timestamp()
                             WHERE effect_claim_id = $1 AND status = 'dispatching'",
                        )
                        .bind(&cid)
                        .execute(&mut *tx)
                        .await?;
                    }
                    tx.commit().await?;
                    return Ok((
                        FinalReplyReservation::AmbiguousExisting {
                            effect_claim_id: cid,
                        },
                        0,
                        0,
                    ));
                }
                "reconciliation_required" => {
                    tx.commit().await?;
                    return Ok((
                        FinalReplyReservation::AmbiguousExisting {
                            effect_claim_id: cid,
                        },
                        0,
                        0,
                    ));
                }
                "not_executed" => {
                    // Explicit operator `confirm_not_executed` proved absence; permit a fresh
                    // policy-gated retry claim with a suffixed effect_key (`SPEC.md` §6.3)!
                    not_executed_count += 1;
                }
                "pending_confirmation" => {
                    tx.commit().await?;
                    return Ok((
                        FinalReplyReservation::PendingConfirmation {
                            effect_claim_id: cid,
                        },
                        0,
                        0,
                    ));
                }
                "claimed" | "retryable" => {
                    if ex_run_id == lease.run_id
                        && ex_tool == canonical_tool_id
                        && ex_sha == arguments_sha256
                    {
                        if matching_reclaim.is_none() {
                            matching_reclaim = Some(cid);
                        }
                    } else {
                        tx.commit().await?;
                        return Ok((
                            FinalReplyReservation::ActionMismatch {
                                effect_claim_id: cid,
                            },
                            0,
                            0,
                        ));
                    }
                }
                "failed" => {
                    if ex_run_id == lease.run_id
                        && ex_tool == canonical_tool_id
                        && ex_sha == arguments_sha256
                        && matching_reclaim.is_none()
                    {
                        matching_reclaim = Some(cid);
                    }
                }
                _ => {
                    tx.commit().await?;
                    return Ok((
                        FinalReplyReservation::AmbiguousExisting {
                            effect_claim_id: cid,
                        },
                        0,
                        0,
                    ));
                }
            }
        }

        // Block if ANY peer non-final-reply claim on this run is currently `dispatching` or
        // `reconciliation_required` (`SPEC.md` §6.3)!
        let peer_ambiguous: Option<String> = sqlx::query_scalar(
            "SELECT effect_claim_id
             FROM effect_claims
             WHERE run_id = $1
               AND is_final_reply = false
               AND status IN ('dispatching', 'reconciliation_required')
             LIMIT 1",
        )
        .bind(lease.run_id)
        .fetch_optional(&mut *tx)
        .await?;
        if let Some(peer_cid) = peer_ambiguous {
            tx.commit().await?;
            return Ok((
                FinalReplyReservation::AmbiguousExisting {
                    effect_claim_id: peer_cid,
                },
                0,
                0,
            ));
        }

        let effective_key = if matching_reclaim.is_none() && not_executed_count > 0 {
            format!("{effect_key}:retry:{not_executed_count}")
        } else {
            effect_key.to_string()
        };

        // Fail closed if a daily limit is configured on an engine-mode final reply without a guard_key!
        if ownership_mode == OwnershipMode::Engine
            && let Some(gp) = guard_policy
            && gp.daily_limit_units.is_some()
            && gp
                .guard_key
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none()
        {
            return Err(DbError::InvalidData(
                "daily_limit_units requires a non-empty guard_key".into(),
            ));
        }

        // Check credential_lane_guards and reserve worst-case units (when in `engine` mode).
        let mut reserved_units = 0i32;
        let mut stored_guard_key: Option<String> = None;
        if ownership_mode == OwnershipMode::Engine
            && let Some(gp) = guard_policy
            && let Some(guard_key) = gp.guard_key.map(str::trim).filter(|s| !s.is_empty())
        {
            let units = gp.mutation_units.max(1);
            sqlx::query(
                "INSERT INTO credential_lane_guards (guard_key, breaker_state, budget_day, daily_limit_units)
                 VALUES ($1, 'closed', CURRENT_DATE, $2)
                 ON CONFLICT (guard_key) DO NOTHING",
            )
            .bind(guard_key)
            .bind(gp.daily_limit_units)
            .execute(&mut *tx)
            .await?;

            let grow = sqlx::query(
                "SELECT breaker_state, suspended_reason, reserved_units,
                        consumed_units, daily_limit_units,
                        (cooldown_until IS NOT NULL AND cooldown_until > clock_timestamp()) AS in_cooldown,
                        (budget_day IS DISTINCT FROM CURRENT_DATE) AS new_day
                 FROM credential_lane_guards
                 WHERE guard_key = $1
                 FOR UPDATE",
            )
            .bind(guard_key)
            .fetch_one(&mut *tx)
            .await?;

            // Sync any configured `gp.daily_limit_units` IMMEDIATELY under the lock (before breaker
            // early returns!) so lowering a pack's cap persists even while a lane is suspended/open!
            let db_limit: Option<i32> = grow.get::<Option<i32>, _>("daily_limit_units");
            if gp.daily_limit_units.is_some() && db_limit != gp.daily_limit_units {
                sqlx::query(
                    "UPDATE credential_lane_guards
                     SET daily_limit_units = $2, updated_at = clock_timestamp()
                     WHERE guard_key = $1",
                )
                .bind(guard_key)
                .bind(gp.daily_limit_units)
                .execute(&mut *tx)
                .await?;
            }

            let breaker_state: String = grow.get("breaker_state");
            if breaker_state == "suspended" {
                let reason = grow
                    .get::<Option<String>, _>("suspended_reason")
                    .unwrap_or_else(|| "credential lane suspended; requires operator clear".into());
                tx.commit().await?;
                return Ok((
                    FinalReplyReservation::GuardSuspended {
                        guard_key: guard_key.to_string(),
                        reason,
                    },
                    0,
                    0,
                ));
            }
            if breaker_state == "open" && grow.get::<bool, _>("in_cooldown") {
                tx.commit().await?;
                return Ok((
                    FinalReplyReservation::GuardOpen {
                        guard_key: guard_key.to_string(),
                    },
                    0,
                    0,
                ));
            }

            let new_day: bool = grow.get("new_day");
            // Never erase unresolved in-flight/reconciliation reservations on daily rollover!
            let cur_reserved: i32 = grow.get("reserved_units");
            let cur_consumed: i32 = if new_day { 0 } else { grow.get("consumed_units") };
            let limit: Option<i32> = gp.daily_limit_units.or(db_limit);

            if let Some(cap) = limit
                && i64::from(cur_consumed) + i64::from(cur_reserved) + i64::from(units)
                    > i64::from(cap)
            {
                tx.commit().await?;
                return Ok((
                    FinalReplyReservation::DailyCapExceeded {
                        guard_key: guard_key.to_string(),
                        limit: cap,
                        used: cur_consumed.saturating_add(cur_reserved),
                    },
                    0,
                    0,
                ));
            }

            sqlx::query(
                "UPDATE credential_lane_guards
                 SET breaker_state = 'closed',
                     budget_day = CURRENT_DATE,
                     reserved_units = $2,
                     consumed_units = $3,
                     daily_limit_units = COALESCE($4, daily_limit_units),
                     updated_at = clock_timestamp()
                 WHERE guard_key = $1",
            )
            .bind(guard_key)
            .bind(cur_reserved.saturating_add(units))
            .bind(cur_consumed)
            .bind(gp.daily_limit_units)
            .execute(&mut *tx)
            .await?;

            reserved_units = units;
            stored_guard_key = Some(guard_key.to_string());
        }

        let claim_id = if let Some(cid) = matching_reclaim {
            sqlx::query(
                "UPDATE effect_claims
                 SET status = 'dispatching',
                     last_worker_id = $2,
                     last_lease_epoch = $3,
                     guard_key = COALESCE($4, guard_key),
                     reserved_units = $5,
                     safe_error = NULL,
                     completed_at = NULL,
                     updated_at = clock_timestamp()
                 WHERE effect_claim_id = $1",
            )
            .bind(&cid)
            .bind(&lease.lease_owner)
            .bind(lease.lease_epoch)
            .bind(stored_guard_key.as_deref())
            .bind(reserved_units)
            .execute(&mut *tx)
            .await?;
            cid
        } else {
            let cid = format!("ec_{}", Uuid::now_v7().simple());
            sqlx::query(
                "INSERT INTO effect_claims (
                    effect_claim_id, run_id, request_id, effect_key, canonical_tool_id,
                    arguments_sha256, ownership_mode, is_final_reply, last_worker_id,
                    last_lease_epoch, guard_key, reserved_units, status
                 ) VALUES ($1, $2, $3, $4, $5, $6, $7, true, $8, $9, $10, $11, 'dispatching')",
            )
            .bind(&cid)
            .bind(lease.run_id)
            .bind(&lease.request_id)
            .bind(&effective_key)
            .bind(canonical_tool_id)
            .bind(arguments_sha256)
            .bind(ownership_mode.as_str())
            .bind(&lease.lease_owner)
            .bind(lease.lease_epoch)
            .bind(stored_guard_key.as_deref())
            .bind(reserved_units)
            .execute(&mut *tx)
            .await?;
            cid
        };

        let next_attempt_no: i32 = sqlx::query_scalar(
            "SELECT COALESCE(MAX(attempt_no), 0) + 1
             FROM effect_claim_attempts
             WHERE effect_claim_id = $1",
        )
        .bind(&claim_id)
        .fetch_one(&mut *tx)
        .await?;

        sqlx::query(
            "INSERT INTO effect_claim_attempts (
                effect_claim_id, attempt_no, worker_id, lease_epoch,
                idempotency_key, phase, boundary_crossed_at
             ) VALUES ($1, $2, $3, $4, $1, 'dispatching', NULL)",
        )
        .bind(&claim_id)
        .bind(next_attempt_no)
        .bind(&lease.lease_owner)
        .bind(lease.lease_epoch)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok((
            FinalReplyReservation::Reserved {
                effect_claim_id: claim_id,
            },
            next_attempt_no,
            reserved_units,
        ))
    }

    /// Finalizes a previously reserved `is_final_reply` claim under the fenced run lock.
    #[allow(clippy::too_many_arguments)]
    pub async fn finalize_final_reply_claim_fenced(
        &self,
        lease: &RunLease,
        effect_claim_id: &str,
        status: &str,
        external_receipt_id: Option<&str>,
        safe_output: Option<&Value>,
        safe_error: Option<&Value>,
    ) -> Result<(), DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        let outbound_count: Option<i32> = if status == "completed" { Some(1) } else { None };
        sqlx::query(
            "UPDATE effect_claims
             SET status = $2,
                 external_receipt_id = COALESCE($3, external_receipt_id),
                 outbound_message_count = COALESCE($4, outbound_message_count),
                 safe_output = COALESCE($5, safe_output),
                 safe_error = CASE WHEN $2 = 'completed' THEN $6 ELSE COALESCE($6, safe_error) END,
                 last_worker_id = $7,
                 last_lease_epoch = $8,
                 completed_at = CASE WHEN $2 IN ('completed', 'failed', 'not_executed') THEN clock_timestamp() ELSE completed_at END,
                 updated_at = clock_timestamp()
             WHERE effect_claim_id = $1 AND run_id = $9",
        )
        .bind(effect_claim_id)
        .bind(status)
        .bind(external_receipt_id)
        .bind(outbound_count)
        .bind(safe_output)
        .bind(safe_error)
        .bind(&lease.lease_owner)
        .bind(lease.lease_epoch)
        .bind(lease.run_id)
        .execute(&mut *tx)
        .await?;

        let attempt_phase = match status {
            "retryable" => "not_sent",
            "reconciliation_required" => "sent_no_response",
            _ => "responded",
        };
        sqlx::query(
            "UPDATE effect_claim_attempts
             SET phase = $2,
                 boundary_crossed_at = CASE
                     WHEN $2 = 'not_sent' THEN NULL
                     ELSE COALESCE(boundary_crossed_at, clock_timestamp())
                 END,
                 safe_error = COALESCE($3, safe_error),
                 completed_at = clock_timestamp()
             WHERE effect_claim_id = $1
               AND attempt_no = (
                   SELECT COALESCE(MAX(attempt_no), 1)
                   FROM effect_claim_attempts
                   WHERE effect_claim_id = $1
               )",
        )
        .bind(effect_claim_id)
        .bind(attempt_phase)
        .bind(safe_error)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(())
    }

    async fn evaluate_pending_signals_in_tx(
        tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
        lease: &RunLease,
        turn_index: i32,
        check_steer: bool,
    ) -> Result<(bool, bool), DbError> {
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
        .fetch_all(&mut **tx)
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
                 SET status = 'rejected_stale', consumed_at = clock_timestamp(), consumed_turn_index = $2
                 WHERE signal_id = ANY($1) AND status = 'pending'",
            )
            .bind(&stale_ids)
            .bind(turn_index)
            .execute(&mut **tx)
            .await?;
        }

        Ok((authorized_cancel, authorized_steer))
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
             SET status = $2, consumed_at = clock_timestamp(), consumed_turn_index = $3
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

    /// User-scoped run lookup: enforces `runs.user_email = scope.email()`.
    pub async fn get_run_scoped(
        &self,
        scope: &UserScope,
        run_id: Uuid,
    ) -> Result<Option<RunRow>, DbError> {
        let row = sqlx::query(
            "SELECT run_id, request_id, conversation_id, parent_run_id, run_kind,
                    user_email, authority_rank, status, lease_owner, lease_epoch,
                    turn_count, attempt_count, final_output, final_outcome, error
             FROM runs WHERE run_id = $1 AND user_email = $2",
        )
        .bind(run_id)
        .bind(scope.email())
        .fetch_optional(&self.pool)
        .await?;

        row.as_ref().map(parse_run_row).transpose()
    }

    /// Privileged admin run lookup across any user.
    pub async fn get_run_admin(
        &self,
        _admin: &AdminScope,
        run_id: Uuid,
    ) -> Result<Option<RunRow>, DbError> {
        let row = sqlx::query(
            "SELECT run_id, request_id, conversation_id, parent_run_id, run_kind,
                    user_email, authority_rank, status, lease_owner, lease_epoch,
                    turn_count, attempt_count, final_output, final_outcome, error
             FROM runs WHERE run_id = $1",
        )
        .bind(run_id)
        .fetch_optional(&self.pool)
        .await?;

        row.as_ref().map(parse_run_row).transpose()
    }
}

fn parse_run_row(r: &sqlx::postgres::PgRow) -> Result<RunRow, DbError> {
    let rank: i16 = r.get("authority_rank");
    let authority =
        Authority::from_rank(rank).map_err(|e| DbError::InvalidData(e.to_string()))?;
    let status_s: String = r.get("status");
    let status = RunStatus::parse(&status_s)
        .ok_or_else(|| DbError::InvalidData(format!("invalid run status {status_s}")))?;
    let kind_s: String = r.get("run_kind");
    let run_kind = match kind_s.as_str() {
        "primary" => RunKind::Primary,
        "subagent" => RunKind::Subagent,
        other => return Err(DbError::InvalidData(format!("invalid run_kind {other}"))),
    };
    Ok(RunRow {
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
    })
}
