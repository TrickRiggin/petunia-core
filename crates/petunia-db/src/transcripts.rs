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
        self.load_active_primary_window_bounded(scope, conversation_id, None)
            .await
    }

    /// Loads ONLY the single latest active primary transcript row (returning `[]` for `content`
    /// unless `role = 'tool_call'`) so crash recovery checks never materialize historical image blobs.
    pub async fn load_latest_active_primary_row(
        &self,
        scope: &UserScope,
        conversation_id: Uuid,
    ) -> Result<Option<TranscriptRow>, DbError> {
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

        let row = sqlx::query(
            "SELECT seq, conversation_id, run_id, run_kind, turn_index, role,
                    CASE WHEN role = 'tool_call' THEN content ELSE '[]'::jsonb END AS content,
                    provider_metadata, token_estimate, created_at
             FROM transcripts
             WHERE conversation_id = $1
               AND run_kind = 'primary'
               AND seq >= COALESCE(
                   (SELECT first_kept_seq FROM compaction_checkpoints
                    WHERE conversation_id = $1
                    ORDER BY created_at DESC, transcript_seq DESC
                    LIMIT 1),
                   0
               )
               AND role <> 'compaction_checkpoint'
             ORDER BY seq DESC
             LIMIT 1",
        )
        .bind(conversation_id)
        .fetch_optional(&self.pool)
        .await?;

        match row {
            Some(r) => Ok(Some(parse_transcript_row(&r)?)),
            None => Ok(None),
        }
    }

    /// Same as `load_active_primary_window`, optionally bounding total fetched inline-image base64
    /// bytes inside Postgres BEFORE materializing historical rows into Rust memory.
    pub async fn load_active_primary_window_bounded(
        &self,
        scope: &UserScope,
        conversation_id: Uuid,
        max_image_bytes: Option<usize>,
    ) -> Result<ActiveWindow, DbError> {
        let (window, _) = self
            .load_active_primary_window_for_replay(
                scope,
                conversation_id,
                max_image_bytes,
                None,
                None,
                None,
                None,
            )
            .await?;
        Ok(window)
    }

    /// Restores durable `replay_dropped_image_slots` persisted on the active open tool turn's
    /// `tool_call` metadata (if the conversation currently ends in a `tool_result`), fetching ZERO
    /// image bytes so a worker restart or `WaitingConfirmation` resume preserves the exact signed
    /// prefix expected by Claude Opus 5.6.
    /// Restores the latest open-tool-turn replay pins (`replay_dropped_image_slots` AND
    /// `replay_retained_reasoning_seqs` — R4-2 + G1 + J3 + AH7) so crash/restart recovery or
    /// `WaitingConfirmation` resume replays the EXACT same omitted image slots and historical
    /// reasoning blocks preceding an active signed thinking turn.
    pub async fn load_open_tool_turn_replay_pins(
        &self,
        scope: &UserScope,
        conversation_id: Uuid,
    ) -> Result<Option<(Vec<String>, Option<Vec<i64>>)>, DbError> {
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

        let min_seq: i64 = sqlx::query_scalar(
            "SELECT COALESCE((
                SELECT first_kept_seq
                FROM compaction_checkpoints
                WHERE conversation_id = $1
                ORDER BY created_at DESC, transcript_seq DESC
                LIMIT 1
            ), 0)",
        )
        .bind(conversation_id)
        .fetch_one(&self.pool)
        .await?;

        // J3: Ignore trailing `steer` rows (which can arrive right after a freshly committed
        // `tool_result` before the next inference!) when checking if the conversation is in an
        // active open tool turn.
        let last_non_steer: Option<(String, i64)> = sqlx::query_as(
            "SELECT role, seq
             FROM transcripts
             WHERE conversation_id = $1
               AND run_kind = 'primary'
               AND seq >= $2
               AND role NOT IN ('compaction_checkpoint', 'steer')
             ORDER BY seq DESC
             LIMIT 1",
        )
        .bind(conversation_id)
        .bind(min_seq)
        .fetch_optional(&self.pool)
        .await?;
        let Some((last_role, last_tool_result_seq)) = last_non_steer else {
            return Ok(None);
        };
        if last_role != "tool_result" {
            return Ok(None);
        }

        let open_turn_boundary_seq: i64 = sqlx::query_scalar(
            "SELECT COALESCE(MAX(seq), 0)
             FROM transcripts
             WHERE conversation_id = $1
               AND run_kind = 'primary'
               AND seq >= $2
               AND seq < $3
               AND role IN ('user', 'system_note', 'assistant')",
        )
        .bind(conversation_id)
        .bind(min_seq)
        .bind(last_tool_result_seq)
        .fetch_one(&self.pool)
        .await?;

        // G1 + J3: Restore the LATEST tool_call row's replay pins (`ORDER BY seq DESC`)
        // within the active open tool turn so crash/restart recovery preserves later evictions
        // and reasoning selection even when a trailing `steer` arrived before the next inference!
        let meta_opt: Option<Option<Value>> = sqlx::query_scalar(
            "SELECT provider_metadata
             FROM transcripts
             WHERE conversation_id = $1
               AND run_kind = 'primary'
               AND seq >= $2
               AND seq > $3
               AND seq < $4
               AND role = 'tool_call'
             ORDER BY seq DESC
             LIMIT 1",
        )
        .bind(conversation_id)
        .bind(min_seq)
        .bind(open_turn_boundary_seq)
        .bind(last_tool_result_seq)
        .fetch_optional(&self.pool)
        .await?;

        let Some(Some(meta)) = meta_opt else {
            return Ok(None);
        };
        let Some(arr) = meta
            .get("replay_dropped_image_slots")
            .and_then(Value::as_array)
        else {
            return Ok(None);
        };
        let slots: Vec<String> = arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        let retained_reasoning_seqs: Option<Vec<i64>> = meta
            .get("replay_retained_reasoning_seqs")
            .and_then(Value::as_array)
            .map(|r_arr| r_arr.iter().filter_map(Value::as_i64).collect());
        Ok(Some((slots, retained_reasoning_seqs)))
    }

    /// Replay-aware bounded window loader returning `(ActiveWindow, dropped_slot_keys)`:
    /// - When `pinned_dropped_slots = Some(slots)` (during an active open tool turn), strips ONLY
    ///   those exact previously dropped historical image slots so the prefix before an active
    ///   signed thinking block stays 100% byte-identical across tool loop turns.
    /// - Otherwise, when `max_image_bytes = Some(budget)`, inspects individual image slots
    ///   `(seq, block_ord, img_ord, b64_bytes)` in Postgres, always protects trailing unseen
    ///   user upload rows belonging strictly to `protect_current_run_id`
    ///   (`run_id == current_run_id && seq > last_assistant_or_tool_seq`) so prior failed runs'
    ///   oversized uploads remain evictable, selects newest historical images fitting the
    ///   remaining budget, and strips ONLY dropped historical slots inside Postgres.
    #[allow(clippy::too_many_arguments)]
    pub async fn load_active_primary_window_for_replay(
        &self,
        scope: &UserScope,
        conversation_id: Uuid,
        max_image_bytes: Option<usize>,
        pinned_dropped_slots: Option<&[String]>,
        protect_current_run_id: Option<Uuid>,
        target_model: Option<&petunia_types::ModelSpec>,
        max_inline_image_raw_bytes: Option<usize>,
    ) -> Result<(ActiveWindow, Vec<String>), DbError> {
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

        let dropped_plan: Option<(Vec<String>, Vec<i64>)> = if let Some(pinned) = pinned_dropped_slots
        {
            if pinned.is_empty() {
                None
            } else {
                let mut affected_seqs: Vec<i64> = Vec::new();
                for key in pinned {
                    if let Some(seq_str) = key.split(':').next()
                        && let Ok(seq) = seq_str.parse::<i64>()
                        && !affected_seqs.contains(&seq)
                    {
                        affected_seqs.push(seq);
                    }
                }
                if affected_seqs.is_empty() {
                    None
                } else {
                    Some((pinned.to_vec(), affected_seqs))
                }
            }
        } else if let Some(budget) = max_image_bytes {
            // Protect BOTH:
            // 1. Trailing unseen `user`/`steer` upload rows of `protect_current_run_id`
            //    (`seq > last_non_user_seq`), AND
            // 2. Trailing unseen `tool_result` rows of `protect_current_run_id`
            //    (`seq > last_non_tool_result_seq`, G2: prevents routine post-compaction reload
            //    from stripping a freshly committed `view_image` result before the model sees it!).
            let (protected_user_after_seq, protected_tool_after_seq): (Option<i64>, Option<i64>) =
                if protect_current_run_id.is_some() {
                    let last_non_user_seq: Option<i64> = sqlx::query_scalar(
                        "SELECT MAX(seq)
                         FROM transcripts
                         WHERE conversation_id = $1
                           AND run_kind = 'primary'
                           AND seq >= $2
                           AND role IN ('assistant', 'tool_call', 'tool_result')",
                    )
                    .bind(conversation_id)
                    .bind(min_seq)
                    .fetch_one(&self.pool)
                    .await?;
                    // G2: Exclude `'steer'` here so a follow-up steer arriving before the next
                    // inference does NOT make freshly committed unseen `tool_result` images
                    // evictable! Protection clears once the next assistant/tool_call/user arrives.
                    let last_non_tool_result_seq: Option<i64> = sqlx::query_scalar(
                        "SELECT MAX(seq)
                         FROM transcripts
                         WHERE conversation_id = $1
                           AND run_kind = 'primary'
                           AND seq >= $2
                           AND role IN ('assistant', 'tool_call', 'user')",
                    )
                    .bind(conversation_id)
                    .bind(min_seq)
                    .fetch_one(&self.pool)
                    .await?;
                    (
                        Some(last_non_user_seq.unwrap_or(0)),
                        Some(last_non_tool_result_seq.unwrap_or(0)),
                    )
                } else {
                    (None, None)
                };

            let slot_rows = sqlx::query(
                "SELECT t.seq,
                        t.run_id,
                        t.role,
                        blk.ord::BIGINT AS block_ord,
                        CASE
                            WHEN blk.elem->>'type' = 'image' THEN -1::BIGINT
                            ELSE img.img_ord::BIGINT
                        END AS img_ord,
                        CASE
                            WHEN blk.elem->>'type' = 'image' THEN length(blk.elem->>'data_base64')::BIGINT
                            ELSE length(img.val->>'data_base64')::BIGINT
                        END AS b64_bytes,
                        CASE
                            WHEN blk.elem->>'type' = 'image' THEN (
                                (length(blk.elem->>'data_base64') / 4) * 3
                                - CASE
                                    WHEN blk.elem->>'data_base64' LIKE '%==' THEN 2
                                    WHEN blk.elem->>'data_base64' LIKE '%=' THEN 1
                                    ELSE 0
                                  END
                            )::BIGINT
                            ELSE (
                                (length(img.val->>'data_base64') / 4) * 3
                                - CASE
                                    WHEN img.val->>'data_base64' LIKE '%==' THEN 2
                                    WHEN img.val->>'data_base64' LIKE '%=' THEN 1
                                    ELSE 0
                                  END
                            )::BIGINT
                        END AS raw_bytes,
                        (blk.elem->>'type' = 'tool_result') AS is_tool_result,
                        CASE
                            WHEN blk.elem->>'type' = 'image' THEN COALESCE(blk.elem->>'media_type', '')
                            ELSE COALESCE(img.val->>'media_type', '')
                        END AS media_type,
                        CASE
                            WHEN blk.elem->>'type' = 'image' THEN
                                CASE WHEN jsonb_typeof(blk.elem->'width') = 'number' THEN (blk.elem->>'width')::INT ELSE NULL END
                            ELSE
                                CASE WHEN jsonb_typeof(img.val->'width') = 'number' THEN (img.val->>'width')::INT ELSE NULL END
                        END AS width,
                        CASE
                            WHEN blk.elem->>'type' = 'image' THEN
                                CASE WHEN jsonb_typeof(blk.elem->'height') = 'number' THEN (blk.elem->>'height')::INT ELSE NULL END
                            ELSE
                                CASE WHEN jsonb_typeof(img.val->'height') = 'number' THEN (img.val->>'height')::INT ELSE NULL END
                        END AS height,
                        CASE
                            WHEN blk.elem->>'type' = 'image' THEN blk.elem->>'detail'
                            ELSE img.val->>'detail'
                        END AS detail,
                        CASE
                            WHEN blk.elem->>'type' = 'image' THEN
                                CASE WHEN jsonb_typeof(blk.elem->'is_animated') = 'boolean' THEN (blk.elem->>'is_animated')::BOOLEAN ELSE NULL END
                            ELSE
                                CASE WHEN jsonb_typeof(img.val->'is_animated') = 'boolean' THEN (img.val->>'is_animated')::BOOLEAN ELSE NULL END
                        END AS is_animated
                 FROM transcripts t
                 CROSS JOIN LATERAL jsonb_array_elements(
                     CASE WHEN jsonb_typeof(t.content) = 'array' THEN t.content ELSE '[]'::jsonb END
                 ) WITH ORDINALITY AS blk(elem, ord)
                 LEFT JOIN LATERAL jsonb_array_elements(
                     CASE
                         WHEN blk.elem->>'type' = 'tool_result' AND jsonb_typeof(blk.elem->'images') = 'array'
                         THEN blk.elem->'images'
                         ELSE '[]'::jsonb
                     END
                 ) WITH ORDINALITY AS img(val, img_ord) ON TRUE
                 WHERE t.conversation_id = $1
                   AND t.run_kind = 'primary'
                   AND t.seq >= $2
                   AND t.role <> 'compaction_checkpoint'
                   AND (
                       (blk.elem->>'type' = 'image' AND jsonb_typeof(blk.elem->'data_base64') = 'string')
                       OR (blk.elem->>'type' = 'tool_result' AND img.val IS NOT NULL AND jsonb_typeof(img.val->'data_base64') = 'string')
                   )
                 ORDER BY t.seq ASC, blk.ord ASC, img.img_ord ASC NULLS FIRST",
            )
            .bind(conversation_id)
            .bind(min_seq)
            .fetch_all(&self.pool)
            .await?;

            struct SlotInfo {
                seq: i64,
                block_ord: i64,
                img_ord: i64,
                bytes: usize,
                is_protected: bool,
                incompatible: bool,
                width: Option<u32>,
                height: Option<u32>,
                detail: Option<String>,
                gt_anthropic_many_dim: bool,
            }

            // O4 + P4: First count protected current-run images so historical compatibility checks
            // evaluate dimensions against at least `protected_count + 1` total images (e.g. with
            // 20 protected Claude uploads, a 4,000-px historical PNG is ALREADY incompatible at
            // count 21 and MUST be skipped BEFORE spending the remaining replay byte budget!).
            struct ParsedSlotRow {
                seq: i64,
                block_ord: i64,
                img_ord: i64,
                bytes: usize,
                raw_bytes: usize,
                is_protected: bool,
                is_tool_res: bool,
                media_type: String,
                width: Option<u32>,
                height: Option<u32>,
                detail: Option<String>,
                is_animated: bool,
            }
            let many_thresh = petunia_types::ModelSpec::ANTHROPIC_MANY_IMAGE_THRESHOLD;
            let many_dim = petunia_types::ModelSpec::ANTHROPIC_MANY_IMAGE_MAX_DIM;
            let is_anthropic = target_model.is_some_and(|m| {
                m.api_protocol == petunia_types::ApiProtocol::AnthropicMessages
            });
            let mut protected_count: usize = 0;
            let mut protected_bytes: usize = 0;
            let mut protected_has_gt_many = false;
            let mut parsed_rows: Vec<ParsedSlotRow> = Vec::with_capacity(slot_rows.len());
            for r in &slot_rows {
                let b = usize::try_from(r.get::<i64, _>("b64_bytes").max(0)).unwrap_or(0);
                if b > 0 {
                    let seq: i64 = r.get("seq");
                    let row_run_id: Uuid = r.get("run_id");
                    let role: String = r.get("role");
                    let is_protected = protect_current_run_id == Some(row_run_id)
                        && ((protected_user_after_seq.is_some_and(|after| {
                            seq > after && matches!(role.as_str(), "user" | "steer")
                        })) || (protected_tool_after_seq.is_some_and(|after| {
                            seq > after && role == "tool_result"
                        })));
                    let width = r
                        .get::<Option<i32>, _>("width")
                        .and_then(|v| u32::try_from(v).ok());
                    let height = r
                        .get::<Option<i32>, _>("height")
                        .and_then(|v| u32::try_from(v).ok());
                    if is_protected {
                        protected_count += 1;
                        protected_bytes = protected_bytes.saturating_add(b);
                        if width.zip(height).is_some_and(|(w, h)| w > many_dim || h > many_dim) {
                            protected_has_gt_many = true;
                        }
                    }
                    let raw_bytes =
                        usize::try_from(r.get::<i64, _>("raw_bytes").max(0)).unwrap_or(0);
                    parsed_rows.push(ParsedSlotRow {
                        seq,
                        block_ord: r.get("block_ord"),
                        img_ord: r.get("img_ord"),
                        bytes: b,
                        raw_bytes,
                        is_protected,
                        is_tool_res: r.get("is_tool_result"),
                        media_type: r.get("media_type"),
                        width,
                        height,
                        detail: r.get("detail"),
                        is_animated: r.get::<Option<bool>, _>("is_animated").unwrap_or(false),
                    });
                }
            }

            let min_total_with_history = protected_count.saturating_add(1);
            let mut max_request_images = target_model.and_then(|m| m.max_images_per_request());
            if is_anthropic && protected_has_gt_many && protected_count <= many_thresh {
                // Keep total count <= 20 so a protected >3,000px current upload stays valid!
                max_request_images = Some(
                    max_request_images
                        .map(|c| c.min(many_thresh))
                        .unwrap_or(many_thresh),
                );
            }
            let mut total_compatible_bytes: usize = 0;
            let mut any_incompatible = false;
            let mut slots: Vec<SlotInfo> = Vec::with_capacity(parsed_rows.len());
            for row in parsed_rows {
                let ParsedSlotRow {
                    seq,
                    block_ord,
                    img_ord,
                    bytes: b,
                    raw_bytes,
                    is_protected,
                    is_tool_res,
                    media_type,
                    width,
                    height,
                    detail,
                    is_animated,
                } = row;
                let gt_anthropic_many_dim =
                    width.zip(height).is_some_and(|(w, h)| w > many_dim || h > many_dim);
                let exceeds_configured_raw_cap =
                    max_inline_image_raw_bytes.is_some_and(|cap| raw_bytes > cap);
                let incompatible = !is_protected
                    && (exceeds_configured_raw_cap
                        || target_model.is_some_and(|model| {
                            b > model.max_inline_image_b64_bytes()
                                || max_request_images
                                    .is_some_and(|cap| min_total_with_history > cap)
                                || (!media_type.is_empty()
                                    && model
                                        .validate_image_support(
                                            &media_type,
                                            is_animated,
                                            is_tool_res,
                                        )
                                        .is_err())
                                || width.zip(height).is_some_and(|(w, h)| {
                                    model
                                        .validate_image_dimensions_with_detail(
                                            w,
                                            h,
                                            detail.as_deref(),
                                            min_total_with_history,
                                        )
                                        .is_err()
                                })
                        }));
                if incompatible {
                    any_incompatible = true;
                } else {
                    total_compatible_bytes = total_compatible_bytes.saturating_add(b);
                }
                slots.push(SlotInfo {
                    seq,
                    block_ord,
                    img_ord,
                    bytes: b,
                    is_protected,
                    incompatible,
                    width,
                    height,
                    detail,
                    gt_anthropic_many_dim,
                });
            }
            let total_compatible_count = slots.iter().filter(|s| !s.incompatible).count();
            let exceeds_count_cap =
                max_request_images.is_some_and(|cap| total_compatible_count > cap);
            let anthropic_many_conflict = is_anthropic
                && total_compatible_count > many_thresh
                && slots
                    .iter()
                    .any(|s| !s.is_protected && !s.incompatible && s.gt_anthropic_many_dim);
            if !any_incompatible
                && !exceeds_count_cap
                && !anthropic_many_conflict
                && total_compatible_bytes <= budget
            {
                None
            } else {
                // Keep all protected current-turn uploads + newest compatible historical slots
                // fitting both the remaining byte budget and provider image count/dimension caps!
                // P4: When adding a newer/older `<=3,000px` historical image crosses Anthropic's
                // 20-image threshold while a previously retained historical `>3,000px` image is
                // in `kept_hist`, reconcile by evicting the oldest retained `>3,000px` historical
                // image (reclaiming its bytes so subsequent small photos can still fit, matching
                // `compaction.rs`!).
                let mut kept_bytes: usize = protected_bytes;
                let mut kept_count: usize = protected_count;
                let mut kept_hist: Vec<usize> = Vec::new();
                for (idx, slot) in slots.iter().enumerate().rev() {
                    if slot.is_protected || slot.incompatible {
                        continue;
                    }
                    let next_count = kept_count.saturating_add(1);
                    // Q4: Enforce the effective count cap BEFORE threshold reconciliation so when
                    // a protected >3,000px upload already fixes the cap at 20, excess older photos
                    // are skipped instead of evicting the newest compatible historical photo!
                    if max_request_images.is_some_and(|cap| next_count > cap) {
                        continue;
                    }
                    if is_anthropic && next_count > many_thresh {
                        if slot.gt_anthropic_many_dim {
                            continue;
                        }
                        // Crossing >20 with a `<=3,000px` photo: if any previously retained
                        // historical `>3,000px` photo exists, check whether evicting the oldest
                        // retained `>3,000px` photo (mirroring `compaction.rs` Pass 3) lets this
                        // photo fit and reclaims its bytes!
                        if let Some(evict_pos) = kept_hist
                            .iter()
                            .rposition(|&k| slots[k].gt_anthropic_many_dim)
                        {
                            let evict_idx = kept_hist[evict_pos];
                            let reclaimed = slots[evict_idx].bytes;
                            let new_bytes =
                                kept_bytes.saturating_sub(reclaimed).saturating_add(slot.bytes);
                            if new_bytes <= budget {
                                kept_hist.remove(evict_pos);
                                kept_bytes = new_bytes;
                                // `kept_count` stays equal (-1 evicted, +1 admitted).
                                kept_hist.push(idx);
                            }
                            continue;
                        }
                    }
                    let dims_ok = target_model.is_none_or(|model| {
                        slot.width.zip(slot.height).is_none_or(|(w, h)| {
                            model
                                .validate_image_dimensions_with_detail(
                                    w,
                                    h,
                                    slot.detail.as_deref(),
                                    next_count,
                                )
                                .is_ok()
                        })
                    });
                    if dims_ok && kept_bytes.saturating_add(slot.bytes) <= budget {
                        kept_bytes = kept_bytes.saturating_add(slot.bytes);
                        kept_count = next_count;
                        kept_hist.push(idx);
                    }
                }
                let kept_set: std::collections::HashSet<usize> = kept_hist.into_iter().collect();
                let mut dropped_keys: Vec<String> = Vec::new();
                let mut affected_seqs: Vec<i64> = Vec::new();
                for (idx, slot) in slots.iter().enumerate() {
                    if !slot.is_protected && !kept_set.contains(&idx) {
                        dropped_keys.push(format!("{}:{}:{}", slot.seq, slot.block_ord, slot.img_ord));
                        if !affected_seqs.contains(&slot.seq) {
                            affected_seqs.push(slot.seq);
                        }
                    }
                }
                if dropped_keys.is_empty() {
                    None
                } else {
                    Some((dropped_keys, affected_seqs))
                }
            }
        } else {
            None
        };

        let dropped_slot_keys = dropped_plan
            .as_ref()
            .map(|(keys, _)| keys.clone())
            .unwrap_or_default();

        let rows = match dropped_plan {
            None => {
                sqlx::query(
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
                .await?
            }
            Some((ref drop_keys, ref affected_seqs)) => {
                sqlx::query(
                    "SELECT seq, conversation_id, run_id, run_kind, turn_index, role,
                            CASE
                                WHEN NOT (seq = ANY($4::BIGINT[])) OR jsonb_typeof(content) <> 'array' THEN content
                                ELSE (
                                    SELECT COALESCE(jsonb_agg(
                                        CASE
                                            WHEN elem->>'type' = 'image'
                                                 AND jsonb_typeof(elem->'data_base64') = 'string'
                                                 AND (transcripts.seq::text || ':' || ord::text || ':-1') = ANY($3::TEXT[]) THEN
                                                (elem - 'data_base64') || '{\"data_base64\":\"\"}'::jsonb
                                            WHEN elem->>'type' = 'tool_result' AND jsonb_typeof(elem->'images') = 'array' THEN
                                                jsonb_set(
                                                    elem,
                                                    '{images}',
                                                    COALESCE((
                                                        SELECT jsonb_agg(
                                                            CASE
                                                                WHEN jsonb_typeof(img->'data_base64') = 'string'
                                                                     AND (transcripts.seq::text || ':' || ord::text || ':' || img_ord::text) = ANY($3::TEXT[]) THEN
                                                                    (img - 'data_base64') || '{\"data_base64\":\"\"}'::jsonb
                                                                ELSE img
                                                            END
                                                            ORDER BY img_ord
                                                        )
                                                        FROM jsonb_array_elements(elem->'images') WITH ORDINALITY AS img_t(img, img_ord)
                                                    ), '[]'::jsonb)
                                                )
                                            ELSE elem
                                        END
                                        ORDER BY ord
                                    ), '[]'::jsonb)
                                    FROM jsonb_array_elements(content) WITH ORDINALITY AS t(elem, ord)
                                )
                            END AS content,
                            provider_metadata, token_estimate, created_at
                     FROM transcripts
                     WHERE conversation_id = $1
                       AND run_kind = 'primary'
                       AND seq >= $2
                       AND role <> 'compaction_checkpoint'
                     ORDER BY seq ASC",
                )
                .bind(conversation_id)
                .bind(min_seq)
                .bind(drop_keys)
                .bind(affected_seqs)
                .fetch_all(&self.pool)
                .await?
            }
        };

        let mut parsed = Vec::with_capacity(rows.len());
        for r in rows {
            parsed.push(parse_transcript_row(&r)?);
        }

        Ok((
            ActiveWindow {
                latest_checkpoint,
                rows: parsed,
            },
            dropped_slot_keys,
        ))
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

        // AW9: Unconditionally preserve `frozen_memory_snapshot` and `frozen_skills_index` across
        // mid-run compaction (regardless of whether `prefix_refresh_pending` was set before or
        // after compaction!) so newly activated preferences wait strictly for the between-run
        // refresh boundary (`complete_run_fenced` / next run claim) instead of entering an active
        // run mid-flight.
        let new_epoch: i64 = sqlx::query_scalar(
            "UPDATE conversations
             SET prompt_epoch = prompt_epoch + 1,
                 frozen_system_hash = NULL,
                 frozen_request_shape = NULL,
                 frozen_tool_contract_hash = NULL,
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
