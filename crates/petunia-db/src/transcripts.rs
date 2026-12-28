// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::models::{ActiveWindow, CompactionCheckpointRow, RunLease, TranscriptRow};
use crate::{DbError, PetuniaDb};
use petunia_types::{
    AdminScope, EffectClass, PinnedClaim, PinnedState, RunKind, RunStatus, TranscriptRole,
    UserScope,
};
use serde_json::Value;
use sqlx::Row;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct ToolCallAuditRecord {
    pub tool_call_id: String,
    pub turn_index: i32,
    pub mcp_server: Option<String>,
    pub canonical_tool_id: String,
    pub external_tool_name: String,
    pub arguments: Value,
    pub arguments_sha256: String,
    pub effect_class: EffectClass,
    pub status: String,
    pub safe_output: Option<Value>,
    pub safe_error: Option<Value>,
    pub harness_offloaded_path: Option<String>,
    pub effect_claim_id: Option<String>,
    pub duration_ms: Option<i32>,
}

impl PetuniaDb {
    /// Appends a single immutable transcript row while holding a row-level `FOR NO KEY UPDATE`
    /// lock on the active unexpired `runs` lease row.
    #[allow(clippy::too_many_arguments)]
    pub async fn append_transcript_fenced(
        &self,
        lease: &RunLease,
        run_kind: RunKind,
        turn_index: i32,
        role: TranscriptRole,
        content: &Value,
        provider_metadata: Option<&Value>,
        token_estimate: Option<i32>,
    ) -> Result<i64, DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        let seq: i64 = sqlx::query_scalar(
            "INSERT INTO transcripts (
                conversation_id, run_id, run_kind, turn_index, role,
                content, provider_metadata, token_estimate
             ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
             RETURNING seq",
        )
        .bind(lease.conversation_id)
        .bind(lease.run_id)
        .bind(run_kind.as_str())
        .bind(turn_index)
        .bind(role.as_str())
        .bind(content)
        .bind(provider_metadata)
        .bind(token_estimate)
        .fetch_one(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(seq)
    }

    /// Atomically commits all `tool_calls` audit records, the source-ordered `ToolResult`
    /// transcript row, the durable `runs.turn_count` increment, and (when `park_status` is set)
    /// the parked `waiting_confirmation` / `reconciliation_required` state on `runs` + `requests`
    /// inside ONE fenced transaction.
    #[allow(clippy::too_many_arguments)]
    pub async fn commit_tool_batch_fenced(
        &self,
        lease: &RunLease,
        run_kind: RunKind,
        turn_index: i32,
        next_turn_count: i32,
        audits: &[ToolCallAuditRecord],
        result_blocks_json: &Value,
        provider_metadata: Option<&Value>,
        token_estimate: Option<i32>,
        park_status: Option<RunStatus>,
    ) -> Result<(i64, Option<RunStatus>), DbError> {
        if let Some(ps) = park_status
            && !matches!(
                ps,
                RunStatus::WaitingConfirmation | RunStatus::ReconciliationRequired
            )
        {
            return Err(DbError::InvalidData(format!("invalid park_status {ps:?}")));
        }

        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        for rec in audits {
            sqlx::query(
                "INSERT INTO tool_calls (
                    tool_call_id, run_id, turn_index, mcp_server, canonical_tool_id,
                    external_tool_name, arguments, arguments_sha256, effect_class, status,
                    safe_output, safe_error, harness_offloaded_path, effect_claim_id, duration_ms
                 ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)
                 ON CONFLICT (tool_call_id) DO NOTHING",
            )
            .bind(&rec.tool_call_id)
            .bind(lease.run_id)
            .bind(rec.turn_index)
            .bind(rec.mcp_server.as_deref())
            .bind(&rec.canonical_tool_id)
            .bind(&rec.external_tool_name)
            .bind(&rec.arguments)
            .bind(&rec.arguments_sha256)
            .bind(rec.effect_class.as_str())
            .bind(&rec.status)
            .bind(rec.safe_output.as_ref())
            .bind(rec.safe_error.as_ref())
            .bind(rec.harness_offloaded_path.as_deref())
            .bind(rec.effect_claim_id.as_deref())
            .bind(rec.duration_ms)
            .execute(&mut *tx)
            .await?;
        }

        let seq: i64 = sqlx::query_scalar(
            "INSERT INTO transcripts (
                conversation_id, run_id, run_kind, turn_index, role,
                content, provider_metadata, token_estimate
             ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
             RETURNING seq",
        )
        .bind(lease.conversation_id)
        .bind(lease.run_id)
        .bind(run_kind.as_str())
        .bind(turn_index)
        .bind(TranscriptRole::ToolResult.as_str())
        .bind(result_blocks_json)
        .bind(provider_metadata)
        .bind(token_estimate)
        .fetch_one(&mut *tx)
        .await?;

        let mut effective_park = park_status;
        if effective_park == Some(RunStatus::WaitingConfirmation) {
            // Re-check `run_signals` under the SAME `lock_fenced_run` transaction so a late
            // authorized cancel arriving after pre-write checks always beats `WaitingConfirmation`!
            let late_cancel: bool = sqlx::query_scalar(
                "SELECT EXISTS (
                    SELECT 1
                    FROM run_signals s
                    JOIN users u ON u.email = s.sender_email
                    WHERE s.run_id = $1
                      AND s.status = 'pending'
                      AND s.signal_type = 'cancel'
                      AND u.status = 'active'
                      AND (u.email = $2 OR u.authority = 'admin')
                )",
            )
            .bind(lease.run_id)
            .bind(&lease.user_email)
            .fetch_one(&mut *tx)
            .await?;
            if late_cancel {
                effective_park = None;
            }
        }

        if let Some(ps) = effective_park {
            if ps == RunStatus::ReconciliationRequired {
                // Ensure NO claim on this run stays stranded in `dispatching` once the run parks!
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
                     turn_count = $3,
                     lease_owner = NULL,
                     lease_expires_at = NULL,
                     updated_at = now()
                 WHERE run_id = $1",
            )
            .bind(lease.run_id)
            .bind(ps.as_str())
            .bind(next_turn_count)
            .execute(&mut *tx)
            .await?;

            sqlx::query(
                "UPDATE requests SET status = $2, updated_at = now() WHERE request_id = $1",
            )
            .bind(&lease.request_id)
            .bind(ps.as_str())
            .execute(&mut *tx)
            .await?;
        } else {
            sqlx::query("UPDATE runs SET turn_count = $2, updated_at = now() WHERE run_id = $1")
                .bind(lease.run_id)
                .bind(next_turn_count)
                .execute(&mut *tx)
                .await?;
        }

        tx.commit().await?;
        Ok((seq, effective_park))
    }

    /// Reconstructs the active primary-run prompt window using `compaction_checkpoints.first_kept_seq`.
    /// Strictly filters `run_kind = 'primary'` so child subagent rows never leak into parent context,
    /// and excludes `compaction_checkpoint` marker rows from the trailing sequence list.
    pub async fn load_active_primary_window(
        &self,
        scope: &UserScope,
        conversation_id: Uuid,
    ) -> Result<ActiveWindow, DbError> {
        let owned: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM conversations WHERE conversation_id = $1 AND user_email = $2
            )",
        )
        .bind(conversation_id)
        .bind(scope.email())
        .fetch_one(&self.pool)
        .await?;
        if !owned {
            return Err(DbError::NotFound(format!("conversation {conversation_id}")));
        }

        let checkpoint_row = sqlx::query(
            "SELECT checkpoint_id, conversation_id, run_id, transcript_seq, prompt_epoch,
                    covers_through_seq, first_kept_seq, summary, pinned_state,
                    tokens_before, tokens_after, usage_id, created_at
             FROM compaction_checkpoints
             WHERE conversation_id = $1
             ORDER BY created_at DESC, transcript_seq DESC
             LIMIT 1",
        )
        .bind(conversation_id)
        .fetch_optional(&self.pool)
        .await?;

        let latest_checkpoint = checkpoint_row.map(|r| CompactionCheckpointRow {
            checkpoint_id: r.get("checkpoint_id"),
            conversation_id: r.get("conversation_id"),
            run_id: r.get("run_id"),
            transcript_seq: r.get("transcript_seq"),
            prompt_epoch: r.get("prompt_epoch"),
            covers_through_seq: r.get("covers_through_seq"),
            first_kept_seq: r.get("first_kept_seq"),
            summary: r.get("summary"),
            pinned_state: r.get("pinned_state"),
            tokens_before: r.get("tokens_before"),
            tokens_after: r.get("tokens_after"),
            usage_id: r.get("usage_id"),
            created_at: r.get("created_at"),
        });

        let min_seq = latest_checkpoint
            .as_ref()
            .map(|c| c.first_kept_seq)
            .unwrap_or(0);

        let rows = sqlx::query(
            "SELECT seq, conversation_id, run_id, run_kind, turn_index, role,
                    content, provider_metadata, token_estimate, created_at
             FROM transcripts
             WHERE conversation_id = $1
               AND run_kind = 'primary'
               AND seq >= $2
               AND role <> 'compaction_checkpoint'
             ORDER BY seq ASC",
        )
        .bind(conversation_id)
        .bind(min_seq)
        .fetch_all(&self.pool)
        .await?;

        let mut parsed = Vec::with_capacity(rows.len());
        for r in rows {
            parsed.push(parse_transcript_row(&r)?);
        }

        Ok(ActiveWindow {
            latest_checkpoint,
            rows: parsed,
        })
    }

    /// Loads complete append-only audit history (including pre-compaction turns) strictly scoped to `UserScope`.
    pub async fn load_full_transcript_for_audit_scoped(
        &self,
        scope: &UserScope,
        conversation_id: Uuid,
    ) -> Result<Vec<TranscriptRow>, DbError> {
        let owned: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM conversations WHERE conversation_id = $1 AND user_email = $2
            )",
        )
        .bind(conversation_id)
        .bind(scope.email())
        .fetch_one(&self.pool)
        .await?;
        if !owned {
            return Err(DbError::NotFound(format!("conversation {conversation_id}")));
        }
        self.load_full_transcript_inner(conversation_id).await
    }

    /// Privileged admin audit history loader across any user's conversation.
    pub async fn load_full_transcript_for_audit_admin(
        &self,
        _admin: &AdminScope,
        conversation_id: Uuid,
    ) -> Result<Vec<TranscriptRow>, DbError> {
        self.load_full_transcript_inner(conversation_id).await
    }

    async fn load_full_transcript_inner(
        &self,
        conversation_id: Uuid,
    ) -> Result<Vec<TranscriptRow>, DbError> {
        let rows = sqlx::query(
            "SELECT seq, conversation_id, run_id, run_kind, turn_index, role,
                    content, provider_metadata, token_estimate, created_at
             FROM transcripts
             WHERE conversation_id = $1
             ORDER BY seq ASC",
        )
        .bind(conversation_id)
        .fetch_all(&self.pool)
        .await?;

        let mut parsed = Vec::with_capacity(rows.len());
        for r in rows {
            parsed.push(parse_transcript_row(&r)?);
        }
        Ok(parsed)
    }

    /// Atomically appends a `compaction_checkpoint` transcript marker, inserts into
    /// `compaction_checkpoints` with explicit `covers_through_seq` & `first_kept_seq`,
    /// bumps `conversations.prompt_epoch`, and clears stale `frozen_*` columns so the
    /// new epoch re-freezes cleanly on its first turn.
    #[allow(clippy::too_many_arguments)]
    pub async fn commit_compaction_checkpoint_fenced(
        &self,
        lease: &RunLease,
        turn_index: i32,
        covers_through_seq: i64,
        first_kept_seq: i64,
        summary: &Value,
        pinned_state: &PinnedState,
        tokens_before: Option<i64>,
        tokens_after: Option<i64>,
        usage_id: Option<Uuid>,
    ) -> Result<(CompactionCheckpointRow, i64), DbError> {
        if first_kept_seq <= covers_through_seq {
            return Err(DbError::InvalidData(format!(
                "first_kept_seq ({first_kept_seq}) must be > covers_through_seq ({covers_through_seq})"
            )));
        }

        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        let new_epoch: i64 = sqlx::query_scalar(
            "UPDATE conversations
             SET prompt_epoch = prompt_epoch + 1,
                 frozen_system_hash = NULL,
                 frozen_request_shape = NULL,
                 frozen_tool_contract_hash = NULL,
                 frozen_memory_snapshot = NULL,
                 frozen_skills_index = NULL,
                 last_prompt_tokens = NULL,
                 last_usage_epoch = NULL,
                 updated_at = now()
             WHERE conversation_id = $1
             RETURNING prompt_epoch",
        )
        .bind(lease.conversation_id)
        .fetch_one(&mut *tx)
        .await?;

        let pinned_json = serde_json::to_value(pinned_state)
            .map_err(|e| DbError::InvalidData(e.to_string()))?;
        let marker_content = serde_json::json!({
            "covers_through_seq": covers_through_seq,
            "first_kept_seq": first_kept_seq,
            "prompt_epoch": new_epoch,
            "summary": summary,
            "pinned_state": pinned_json,
        });

        let transcript_seq: i64 = sqlx::query_scalar(
            "INSERT INTO transcripts (
                conversation_id, run_id, run_kind, turn_index, role, content
             ) VALUES ($1, $2, 'primary', $3, 'compaction_checkpoint', $4)
             RETURNING seq",
        )
        .bind(lease.conversation_id)
        .bind(lease.run_id)
        .bind(turn_index)
        .bind(&marker_content)
        .fetch_one(&mut *tx)
        .await?;

        let checkpoint_id = Uuid::now_v7();
        let row = sqlx::query(
            "INSERT INTO compaction_checkpoints (
                checkpoint_id, conversation_id, run_id, transcript_seq, prompt_epoch,
                covers_through_seq, first_kept_seq, summary, pinned_state,
                tokens_before, tokens_after, usage_id
             ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
             RETURNING created_at",
        )
        .bind(checkpoint_id)
        .bind(lease.conversation_id)
        .bind(lease.run_id)
        .bind(transcript_seq)
        .bind(new_epoch)
        .bind(covers_through_seq)
        .bind(first_kept_seq)
        .bind(summary)
        .bind(&pinned_json)
        .bind(tokens_before)
        .bind(tokens_after)
        .bind(usage_id)
        .fetch_one(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok((
            CompactionCheckpointRow {
                checkpoint_id,
                conversation_id: lease.conversation_id,
                run_id: lease.run_id,
                transcript_seq,
                prompt_epoch: new_epoch,
                covers_through_seq,
                first_kept_seq,
                summary: summary.clone(),
                pinned_state: pinned_json,
                tokens_before,
                tokens_after,
                usage_id,
                created_at: row.get("created_at"),
            },
            new_epoch,
        ))
    }

    /// Deterministically extracts active claims, completed receipt IDs, pending confirmations,
    /// and staged artifact paths across the ENTIRE conversation (`conversation_id`), verified
    /// under `UserScope` ownership.
    pub async fn extract_pinned_state(
        &self,
        scope: &UserScope,
        conversation_id: Uuid,
        prior_staged_paths: &[String],
    ) -> Result<PinnedState, DbError> {
        let owned: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM conversations WHERE conversation_id = $1 AND user_email = $2
            )",
        )
        .bind(conversation_id)
        .bind(scope.email())
        .fetch_one(&self.pool)
        .await?;
        if !owned {
            return Err(DbError::NotFound(format!("conversation {conversation_id}")));
        }

        let claim_rows = sqlx::query(
            "SELECT ec.effect_claim_id, ec.canonical_tool_id, ec.status, ec.external_receipt_id
             FROM effect_claims ec
             JOIN runs r ON r.run_id = ec.run_id
             WHERE r.conversation_id = $1 AND r.user_email = $2
             ORDER BY ec.created_at ASC",
        )
        .bind(conversation_id)
        .bind(scope.email())
        .fetch_all(&self.pool)
        .await?;

        let mut pinned = PinnedState::default();
        for p in prior_staged_paths {
            if is_valid_harness_artifact_path(p) && !pinned.staged_artifact_paths.contains(p) {
                pinned.staged_artifact_paths.push(p.clone());
            }
        }

        for r in claim_rows {
            let status: String = r.get("status");
            let receipt: Option<String> = r
                .get::<Option<String>, _>("external_receipt_id")
                .and_then(|raw| petunia_types::sanitize_receipt_id(&raw));
            let claim = PinnedClaim {
                effect_claim_id: r.get("effect_claim_id"),
                canonical_tool_id: r.get("canonical_tool_id"),
                status: status.clone(),
                external_receipt_id: receipt.clone(),
            };
            match status.as_str() {
                "completed" => {
                    let id = receipt.unwrap_or_else(|| claim.effect_claim_id.clone());
                    if !pinned.completed_receipt_ids.contains(&id) {
                        pinned.completed_receipt_ids.push(id);
                    }
                }
                "pending_confirmation" => pinned.pending_confirmations.push(claim),
                "claimed" | "dispatching" | "reconciliation_required" | "retryable" => {
                    pinned.active_claims.push(claim);
                }
                _ => {}
            }
        }

        // Extract ONLY harness-populated `harness_offloaded_path` columns (never trusting any
        // field inside tool-supplied `safe_output` JSON, and never treating read calls as receipts!).
        let tool_rows = sqlx::query(
            "SELECT tc.harness_offloaded_path
             FROM tool_calls tc
             JOIN runs r ON r.run_id = tc.run_id
             WHERE r.conversation_id = $1
               AND r.user_email = $2
               AND tc.status = 'succeeded'
               AND tc.harness_offloaded_path IS NOT NULL
             ORDER BY tc.created_at ASC",
        )
        .bind(conversation_id)
        .bind(scope.email())
        .fetch_all(&self.pool)
        .await?;

        for row in tool_rows {
            if let Some(path) = row.get::<Option<String>, _>("harness_offloaded_path")
                && is_valid_harness_artifact_path(&path)
                && !pinned.staged_artifact_paths.contains(&path)
            {
                pinned.staged_artifact_paths.push(path);
            }
        }

        Ok(pinned)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn record_tool_call_fenced(
        &self,
        lease: &RunLease,
        tool_call_id: &str,
        turn_index: i32,
        mcp_server: Option<&str>,
        canonical_tool_id: &str,
        external_tool_name: &str,
        arguments: &Value,
        arguments_sha256: &str,
        effect_class: EffectClass,
        status: &str,
        safe_output: Option<&Value>,
        safe_error: Option<&Value>,
        harness_offloaded_path: Option<&str>,
        effect_claim_id: Option<&str>,
        duration_ms: Option<i32>,
    ) -> Result<(), DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        sqlx::query(
            "INSERT INTO tool_calls (
                tool_call_id, run_id, turn_index, mcp_server, canonical_tool_id,
                external_tool_name, arguments, arguments_sha256, effect_class, status,
                safe_output, safe_error, harness_offloaded_path, effect_claim_id, duration_ms
             ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)",
        )
        .bind(tool_call_id)
        .bind(lease.run_id)
        .bind(turn_index)
        .bind(mcp_server)
        .bind(canonical_tool_id)
        .bind(external_tool_name)
        .bind(arguments)
        .bind(arguments_sha256)
        .bind(effect_class.as_str())
        .bind(status)
        .bind(safe_output)
        .bind(safe_error)
        .bind(harness_offloaded_path)
        .bind(effect_claim_id)
        .bind(duration_ms)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(())
    }
}

fn parse_transcript_row(r: &sqlx::postgres::PgRow) -> Result<TranscriptRow, DbError> {
    let kind_s: String = r.get("run_kind");
    let run_kind = match kind_s.as_str() {
        "primary" => RunKind::Primary,
        "subagent" => RunKind::Subagent,
        other => return Err(DbError::InvalidData(format!("invalid run_kind {other}"))),
    };
    let role_s: String = r.get("role");
    let role = TranscriptRole::parse(&role_s)
        .ok_or_else(|| DbError::InvalidData(format!("invalid transcript role {role_s}")))?;
    Ok(TranscriptRow {
        seq: r.get("seq"),
        conversation_id: r.get("conversation_id"),
        run_id: r.get("run_id"),
        run_kind,
        turn_index: r.get("turn_index"),
        role,
        content: r.get("content"),
        provider_metadata: r.get("provider_metadata"),
        token_estimate: r.get("token_estimate"),
        created_at: r.get("created_at"),
    })
}

fn is_valid_harness_artifact_path(path: &str) -> bool {
    !path.is_empty()
        && path.len() <= 512
        && (path.starts_with("/workspaces/") || path.starts_with("outputs/"))
        && !path.contains("..")
        && !path
            .chars()
            .any(|c| c.is_control() || matches!(c, '<' | '>' | '"' | '\''))
}
