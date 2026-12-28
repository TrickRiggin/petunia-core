// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::models::{ActiveWindow, CompactionCheckpointRow, RunLease, TranscriptRow};
use crate::{DbError, PetuniaDb};
use petunia_types::{
    EffectClass, PinnedClaim, PinnedState, RunKind, TranscriptRole, UserScope,
};
use serde_json::Value;
use sqlx::Row;
use uuid::Uuid;

impl PetuniaDb {
    /// Appends a single immutable transcript row while verifying active lease ownership.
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

    /// Reconstructs the active primary-run prompt window using `compaction_checkpoints.first_kept_seq`.
    /// Strictly filters `run_kind = 'primary'` so child subagent rows never leak into parent context,
    /// and excludes `compaction_checkpoint` marker rows from the trailing sequence list.
    pub async fn load_active_primary_window(
        &self,
        scope: &UserScope,
        conversation_id: Uuid,
    ) -> Result<ActiveWindow, DbError> {
        // Verify conversation ownership under UserScope.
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

    /// Loads complete append-only audit history (including pre-compaction turns) for Governance.
    pub async fn load_full_transcript_for_audit(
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
    /// and bumps `conversations.prompt_epoch`.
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

        let new_epoch: i64 = sqlx::query_scalar(
            "UPDATE conversations
             SET prompt_epoch = prompt_epoch + 1,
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

    /// Deterministically extracts active claims, completed receipt IDs, and pending confirmations
    /// directly from Postgres so compaction summaries can never lose operational receipts.
    pub async fn extract_pinned_state(&self, run_id: Uuid) -> Result<PinnedState, DbError> {
        let claim_rows = sqlx::query(
            "SELECT effect_claim_id, canonical_tool_id, status, external_receipt_id
             FROM effect_claims
             WHERE run_id = $1
             ORDER BY created_at ASC",
        )
        .bind(run_id)
        .fetch_all(&self.pool)
        .await?;

        let mut pinned = PinnedState::default();
        for r in claim_rows {
            let status: String = r.get("status");
            let receipt: Option<String> = r.get("external_receipt_id");
            let claim = PinnedClaim {
                effect_claim_id: r.get("effect_claim_id"),
                canonical_tool_id: r.get("canonical_tool_id"),
                status: status.clone(),
                external_receipt_id: receipt.clone(),
            };
            match status.as_str() {
                "completed" => {
                    if let Some(rid) = receipt {
                        pinned.completed_receipt_ids.push(rid);
                    } else {
                        pinned.completed_receipt_ids.push(claim.effect_claim_id.clone());
                    }
                }
                "pending_confirmation" => pinned.pending_confirmations.push(claim),
                "claimed" | "dispatching" | "reconciliation_required" | "retryable" => {
                    pinned.active_claims.push(claim);
                }
                _ => {}
            }
        }

        // Also include completed read tool_call_ids for receipt citation continuity.
        let read_receipts: Vec<String> = sqlx::query_scalar(
            "SELECT tool_call_id FROM tool_calls
             WHERE run_id = $1 AND status = 'succeeded'
             ORDER BY created_at ASC",
        )
        .bind(run_id)
        .fetch_all(&self.pool)
        .await?;
        for id in read_receipts {
            if !pinned.completed_receipt_ids.contains(&id) {
                pinned.completed_receipt_ids.push(id);
            }
        }

        Ok(pinned)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn record_tool_call(
        &self,
        tool_call_id: &str,
        run_id: Uuid,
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
        effect_claim_id: Option<&str>,
        duration_ms: Option<i32>,
    ) -> Result<(), DbError> {
        sqlx::query(
            "INSERT INTO tool_calls (
                tool_call_id, run_id, turn_index, mcp_server, canonical_tool_id,
                external_tool_name, arguments, arguments_sha256, effect_class, status,
                safe_output, safe_error, effect_claim_id, duration_ms
             ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)",
        )
        .bind(tool_call_id)
        .bind(run_id)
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
        .bind(effect_claim_id)
        .bind(duration_ms)
        .execute(&self.pool)
        .await?;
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
