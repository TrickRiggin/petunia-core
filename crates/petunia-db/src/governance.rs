// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::review::{parse_skill_proposal_row, SkillProposalRow};
use crate::{DbError, PetuniaDb};
use petunia_types::{
    redact_sensitive_text_with_secrets, sanitize_safe_output_with_secrets, AdminScope,
};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sqlx::Row;
use time::OffsetDateTime;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeedsAttentionSnapshot {
    pub open_reconciliation_claims: Vec<Value>,
    pub stuck_leases: Vec<Value>,
    pub pending_skill_proposals: Vec<SkillProposalRow>,
    pub suspended_or_open_guards: Vec<Value>,
    pub failed_or_unpriced_runs: Vec<Value>,
    pub outbox_reconciliation: Vec<Value>,
}

impl PetuniaDb {
    /// Verifies that an operator email is an active `admin` in `users` (`SPEC.md` §§8.2, 10.2).
    pub async fn verify_active_admin(&self, email: &str) -> Result<Option<AdminScope>, DbError> {
        let norm = petunia_types::normalize_email(email);
        let is_admin: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM users
                WHERE email = $1 AND status = 'active' AND authority_rank >= 30
            )",
        )
        .bind(&norm)
        .fetch_one(&self.pool)
        .await?;
        if !is_admin {
            return Ok(None);
        }
        Ok(AdminScope::try_new(&norm, petunia_types::Authority::Admin).ok())
    }

    /// Governance landing-page snapshot (`SPEC.md` §8.2 "Needs Attention").
    pub async fn get_needs_attention_admin(
        &self,
        _admin: &AdminScope,
    ) -> Result<NeedsAttentionSnapshot, DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();

        let claim_rows = sqlx::query(
            "SELECT effect_claim_id, request_id, run_id, canonical_tool_id, ownership_mode,
                    status, guard_key, reserved_units, safe_error, created_at, updated_at
             FROM effect_claims
             WHERE status = 'reconciliation_required'
             ORDER BY updated_at DESC
             LIMIT 100",
        )
        .fetch_all(&self.pool)
        .await?;
        let open_reconciliation_claims: Vec<Value> = claim_rows
            .into_iter()
            .map(|r| {
                let err: Option<Value> = r.get("safe_error");
                json!({
                    "effect_claim_id": r.get::<String, _>("effect_claim_id"),
                    "request_id": r.get::<String, _>("request_id"),
                    "run_id": r.get::<Uuid, _>("run_id"),
                    "canonical_tool_id": r.get::<String, _>("canonical_tool_id"),
                    "ownership_mode": r.get::<String, _>("ownership_mode"),
                    "status": r.get::<String, _>("status"),
                    "guard_key": r.get::<Option<String>, _>("guard_key"),
                    "reserved_units": r.get::<i32, _>("reserved_units"),
                    "safe_error": err.map(|v| sanitize_safe_output_with_secrets(&v, &refs)),
                    "created_at": r.get::<OffsetDateTime, _>("created_at").to_string(),
                    "updated_at": r.get::<OffsetDateTime, _>("updated_at").to_string(),
                })
            })
            .collect();

        let stuck_rows = sqlx::query(
            "SELECT run_id, request_id, user_email, lease_owner, lease_epoch, lease_expires_at, turn_count
             FROM runs
             WHERE status = 'running'
               AND (lease_expires_at IS NULL OR lease_expires_at <= clock_timestamp())
             ORDER BY lease_expires_at ASC NULLS FIRST
             LIMIT 50",
        )
        .fetch_all(&self.pool)
        .await?;
        let stuck_leases: Vec<Value> = stuck_rows
            .into_iter()
            .map(|r| {
                json!({
                    "run_id": r.get::<Uuid, _>("run_id"),
                    "request_id": r.get::<String, _>("request_id"),
                    "user_email": r.get::<String, _>("user_email"),
                    "lease_owner": r.get::<Option<String>, _>("lease_owner"),
                    "lease_epoch": r.get::<i64, _>("lease_epoch"),
                    "lease_expires_at": r.get::<Option<OffsetDateTime>, _>("lease_expires_at").map(|t| t.to_string()),
                    "turn_count": r.get::<i32, _>("turn_count"),
                })
            })
            .collect();

        let prop_rows = sqlx::query(
            "SELECT proposal_id, scope, target_user_email, min_authority_rank, action,
                    target_slug, proposed_name, proposed_description, proposed_body,
                    evidence, origin, risk_flags, status, reviewed_by, review_note,
                    source_run_id, created_at
             FROM skill_proposals
             WHERE status = 'pending'
             ORDER BY created_at ASC
             LIMIT 100",
        )
        .fetch_all(&self.pool)
        .await?;
        let pending_skill_proposals = prop_rows
            .iter()
            .map(|r| scrub_proposal_row(parse_skill_proposal_row(r), &refs))
            .collect();

        let guard_rows = sqlx::query(
            "SELECT guard_key, breaker_state, suspended_reason, reserved_units, consumed_units,
                    daily_limit_units, cooldown_until, updated_at
             FROM credential_lane_guards
             WHERE breaker_state IN ('suspended', 'open')
             ORDER BY updated_at DESC
             LIMIT 50",
        )
        .fetch_all(&self.pool)
        .await?;
        let suspended_or_open_guards: Vec<Value> = guard_rows
            .into_iter()
            .map(|r| {
                let reason: Option<String> = r.get("suspended_reason");
                json!({
                    "guard_key": r.get::<String, _>("guard_key"),
                    "breaker_state": r.get::<String, _>("breaker_state"),
                    "suspended_reason": reason.map(|s| redact_sensitive_text_with_secrets(&s, &refs)),
                    "reserved_units": r.get::<i32, _>("reserved_units"),
                    "consumed_units": r.get::<i32, _>("consumed_units"),
                    "daily_limit_units": r.get::<Option<i32>, _>("daily_limit_units"),
                    "cooldown_until": r.get::<Option<OffsetDateTime>, _>("cooldown_until").map(|t| t.to_string()),
                    "updated_at": r.get::<OffsetDateTime, _>("updated_at").to_string(),
                })
            })
            .collect();

        let failed_rows = sqlx::query(
            "SELECT r.run_id, r.request_id, r.user_email, r.status, r.turn_count, r.error, r.updated_at,
                    EXISTS (
                        SELECT 1 FROM ai_usage u
                        WHERE (u.run_id = r.run_id OR u.parent_run_id = r.run_id)
                          AND (u.cost_usd IS NULL OR u.cost_completeness <> 'exact')
                    ) AS has_unpriced
             FROM runs r
             WHERE r.run_kind = 'primary'
               AND (
                   r.status IN ('failed', 'reconciliation_required')
                   OR EXISTS (
                       SELECT 1 FROM ai_usage u
                       WHERE (u.run_id = r.run_id OR u.parent_run_id = r.run_id)
                         AND (u.cost_usd IS NULL OR u.cost_completeness <> 'exact')
                   )
               )
             ORDER BY r.updated_at DESC
             LIMIT 50",
        )
        .fetch_all(&self.pool)
        .await?;
        let failed_or_unpriced_runs: Vec<Value> = failed_rows
            .into_iter()
            .map(|r| {
                let err: Option<Value> = r.get("error");
                json!({
                    "run_id": r.get::<Uuid, _>("run_id"),
                    "request_id": r.get::<String, _>("request_id"),
                    "user_email": r.get::<String, _>("user_email"),
                    "status": r.get::<String, _>("status"),
                    "turn_count": r.get::<i32, _>("turn_count"),
                    "has_unpriced": r.get::<bool, _>("has_unpriced"),
                    "error": err.map(|v| sanitize_safe_output_with_secrets(&v, &refs)),
                    "updated_at": r.get::<OffsetDateTime, _>("updated_at").to_string(),
                })
            })
            .collect();

        let outbox_rows = sqlx::query(
            "SELECT outbox_id, request_id, channel, reply_kind, status, attempt_count, last_error, updated_at
             FROM channel_outbox
             WHERE status IN ('reconciliation_required', 'failed')
             ORDER BY updated_at DESC
             LIMIT 50",
        )
        .fetch_all(&self.pool)
        .await?;
        let outbox_reconciliation: Vec<Value> = outbox_rows
            .into_iter()
            .map(|r| {
                let err: Option<String> = r.get("last_error");
                json!({
                    "outbox_id": r.get::<Uuid, _>("outbox_id"),
                    "request_id": r.get::<String, _>("request_id"),
                    "channel": r.get::<String, _>("channel"),
                    "reply_kind": r.get::<String, _>("reply_kind"),
                    "status": r.get::<String, _>("status"),
                    "attempt_count": r.get::<i32, _>("attempt_count"),
                    "last_error": err.map(|s| redact_sensitive_text_with_secrets(&s, &refs)),
                    "updated_at": r.get::<OffsetDateTime, _>("updated_at").to_string(),
                })
            })
            .collect();

        Ok(NeedsAttentionSnapshot {
            open_reconciliation_claims,
            stuck_leases,
            pending_skill_proposals,
            suspended_or_open_guards,
            failed_or_unpriced_runs,
            outbox_reconciliation,
        })
    }

    pub async fn list_runs_admin(
        &self,
        _admin: &AdminScope,
        status_filter: Option<&str>,
        limit: i64,
    ) -> Result<Vec<Value>, DbError> {
        let rows = sqlx::query(
            "SELECT r.run_id, r.request_id, r.conversation_id, r.run_kind, r.parent_run_id,
                    r.user_email, r.authority, r.status, r.turn_count, r.created_at, r.updated_at, r.completed_at,
                    req.channel, req.ingested_untrusted_external
             FROM runs r
             JOIN requests req ON req.request_id = r.request_id
             WHERE ($1::TEXT IS NULL OR r.status = $1)
               AND r.run_kind = 'primary'
             ORDER BY r.created_at DESC
             LIMIT $2",
        )
        .bind(status_filter)
        .bind(limit.clamp(1, 200))
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .into_iter()
            .map(|r| {
                json!({
                    "run_id": r.get::<Uuid, _>("run_id"),
                    "request_id": r.get::<String, _>("request_id"),
                    "conversation_id": r.get::<Uuid, _>("conversation_id"),
                    "user_email": r.get::<String, _>("user_email"),
                    "authority": r.get::<String, _>("authority"),
                    "status": r.get::<String, _>("status"),
                    "channel": r.get::<String, _>("channel"),
                    "ingested_untrusted_external": r.get::<bool, _>("ingested_untrusted_external"),
                    "turn_count": r.get::<i32, _>("turn_count"),
                    "created_at": r.get::<OffsetDateTime, _>("created_at").to_string(),
                    "updated_at": r.get::<OffsetDateTime, _>("updated_at").to_string(),
                    "completed_at": r.get::<Option<OffsetDateTime>, _>("completed_at").map(|t| t.to_string()),
                })
            })
            .collect())
    }

    pub async fn get_run_detail_admin(
        &self,
        _admin: &AdminScope,
        run_id: Uuid,
    ) -> Result<Option<Value>, DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();

        let run_row = sqlx::query(
            "SELECT r.run_id, r.request_id, r.conversation_id, r.run_kind, r.parent_run_id,
                    r.user_email, r.authority, r.status, r.turn_count, r.lease_owner, r.lease_epoch,
                    r.lease_expires_at, r.final_output, r.error, r.created_at, r.updated_at, r.completed_at,
                    req.channel, req.subject, req.ingested_untrusted_external
             FROM runs r
             JOIN requests req ON req.request_id = r.request_id
             WHERE r.run_id = $1",
        )
        .bind(run_id)
        .fetch_optional(&self.pool)
        .await?;

        let Some(run_row) = run_row else {
            return Ok(None);
        };

        let transcript_rows = sqlx::query(concat!(
            "SELECT seq, run_id, run_kind, turn_index, role, ",
            sql_strip_canonical_inline_images!(),
            " AS content, created_at
             FROM transcripts
             WHERE run_id = $1
             ORDER BY seq ASC
             LIMIT 400"
        ))
        .bind(run_id)
        .fetch_all(&self.pool)
        .await?;
        let transcripts: Vec<Value> = transcript_rows
            .into_iter()
            .map(|r| {
                let raw: Value = r.get("content");
                json!({
                    "seq": r.get::<i64, _>("seq"),
                    "run_id": r.get::<Uuid, _>("run_id"),
                    "run_kind": r.get::<String, _>("run_kind"),
                    "turn_index": r.get::<i32, _>("turn_index"),
                    "role": r.get::<String, _>("role"),
                    "content": sanitize_safe_output_with_secrets(&raw, &refs),
                    "created_at": r.get::<OffsetDateTime, _>("created_at").to_string(),
                })
            })
            .collect();

        let tc_rows = sqlx::query(
            "SELECT tool_call_id, turn_index, mcp_server, canonical_tool_id, external_tool_name,
                    effect_class, status, safe_output, safe_error, effect_claim_id, duration_ms, created_at
             FROM tool_calls
             WHERE run_id = $1
             ORDER BY created_at ASC
             LIMIT 200",
        )
        .bind(run_id)
        .fetch_all(&self.pool)
        .await?;
        let tool_calls: Vec<Value> = tc_rows
            .into_iter()
            .map(|r| {
                let out: Option<Value> = r.get("safe_output");
                let err: Option<Value> = r.get("safe_error");
                json!({
                    "tool_call_id": r.get::<String, _>("tool_call_id"),
                    "turn_index": r.get::<i32, _>("turn_index"),
                    "mcp_server": r.get::<Option<String>, _>("mcp_server"),
                    "canonical_tool_id": r.get::<String, _>("canonical_tool_id"),
                    "external_tool_name": r.get::<String, _>("external_tool_name"),
                    "effect_class": r.get::<String, _>("effect_class"),
                    "status": r.get::<String, _>("status"),
                    "safe_output": out.map(|v| sanitize_safe_output_with_secrets(&v, &refs)),
                    "safe_error": err.map(|v| sanitize_safe_output_with_secrets(&v, &refs)),
                    "effect_claim_id": r.get::<Option<String>, _>("effect_claim_id"),
                    "duration_ms": r.get::<Option<i32>, _>("duration_ms"),
                    "created_at": r.get::<OffsetDateTime, _>("created_at").to_string(),
                })
            })
            .collect();

        let claim_rows = sqlx::query(
            "SELECT effect_claim_id, canonical_tool_id, ownership_mode, status, is_final_reply,
                    external_receipt_id, provider_mutation_count, outbound_message_count,
                    guard_key, reserved_units, resolution, reconciled_at, safe_output, safe_error, updated_at
             FROM effect_claims
             WHERE run_id = $1
             ORDER BY created_at ASC",
        )
        .bind(run_id)
        .fetch_all(&self.pool)
        .await?;
        let claims: Vec<Value> = claim_rows
            .into_iter()
            .map(|r| {
                let out: Option<Value> = r.get("safe_output");
                let err: Option<Value> = r.get("safe_error");
                let res: Option<Value> = r.get("resolution");
                json!({
                    "effect_claim_id": r.get::<String, _>("effect_claim_id"),
                    "canonical_tool_id": r.get::<String, _>("canonical_tool_id"),
                    "ownership_mode": r.get::<String, _>("ownership_mode"),
                    "status": r.get::<String, _>("status"),
                    "is_final_reply": r.get::<bool, _>("is_final_reply"),
                    "external_receipt_id": r.get::<Option<String>, _>("external_receipt_id"),
                    "provider_mutation_count": r.get::<Option<i32>, _>("provider_mutation_count"),
                    "outbound_message_count": r.get::<Option<i32>, _>("outbound_message_count"),
                    "guard_key": r.get::<Option<String>, _>("guard_key"),
                    "reserved_units": r.get::<i32, _>("reserved_units"),
                    "resolution": res.map(|v| sanitize_safe_output_with_secrets(&v, &refs)),
                    "reconciled_at": r.get::<Option<OffsetDateTime>, _>("reconciled_at").map(|t| t.to_string()),
                    "safe_output": out.map(|v| sanitize_safe_output_with_secrets(&v, &refs)),
                    "safe_error": err.map(|v| sanitize_safe_output_with_secrets(&v, &refs)),
                    "updated_at": r.get::<OffsetDateTime, _>("updated_at").to_string(),
                })
            })
            .collect();

        let sub_rows = sqlx::query(
            "SELECT run_id, status, turn_count, final_output, error, created_at, completed_at
             FROM runs
             WHERE parent_run_id = $1
             ORDER BY created_at ASC",
        )
        .bind(run_id)
        .fetch_all(&self.pool)
        .await?;
        let subagents: Vec<Value> = sub_rows
            .into_iter()
            .map(|r| {
                let fo: Option<String> = r.get("final_output");
                let err: Option<Value> = r.get("error");
                json!({
                    "run_id": r.get::<Uuid, _>("run_id"),
                    "status": r.get::<String, _>("status"),
                    "turn_count": r.get::<i32, _>("turn_count"),
                    "final_output": fo.map(|s| redact_sensitive_text_with_secrets(&s, &refs)),
                    "error": err.map(|v| sanitize_safe_output_with_secrets(&v, &refs)),
                    "created_at": r.get::<OffsetDateTime, _>("created_at").to_string(),
                    "completed_at": r.get::<Option<OffsetDateTime>, _>("completed_at").map(|t| t.to_string()),
                })
            })
            .collect();

        let usage_rows = sqlx::query(
            "SELECT usage_id, run_id, call_kind, provider, served_model, status, usage_status,
                    uncached_input_tokens, cache_read_tokens, cache_write_tokens, output_tokens,
                    cache_write_ttl_split, cost_usd, cost_completeness, latency_ms, created_at
             FROM ai_usage
             WHERE run_id = $1 OR parent_run_id = $1
             ORDER BY created_at ASC",
        )
        .bind(run_id)
        .fetch_all(&self.pool)
        .await?;
        let usage: Vec<Value> = usage_rows
            .into_iter()
            .map(|r| {
                json!({
                    "usage_id": r.get::<Uuid, _>("usage_id"),
                    "run_id": r.get::<Option<Uuid>, _>("run_id"),
                    "call_kind": r.get::<String, _>("call_kind"),
                    "provider": r.get::<String, _>("provider"),
                    "served_model": r.get::<String, _>("served_model"),
                    "status": r.get::<String, _>("status"),
                    "usage_status": r.get::<String, _>("usage_status"),
                    "uncached_input_tokens": r.get::<Option<i64>, _>("uncached_input_tokens"),
                    "cache_read_tokens": r.get::<Option<i64>, _>("cache_read_tokens"),
                    "cache_write_tokens": r.get::<Option<i64>, _>("cache_write_tokens"),
                    "output_tokens": r.get::<Option<i64>, _>("output_tokens"),
                    "cache_write_ttl_split": r.get::<Option<Value>, _>("cache_write_ttl_split"),
                    "cost_usd": r.get::<Option<Decimal>, _>("cost_usd").map(|d| d.to_string()),
                    "cost_completeness": r.get::<String, _>("cost_completeness"),
                    "latency_ms": r.get::<Option<i32>, _>("latency_ms"),
                    "created_at": r.get::<OffsetDateTime, _>("created_at").to_string(),
                })
            })
            .collect();

        let fo: Option<String> = run_row.get("final_output");
        let err: Option<Value> = run_row.get("error");
        let subj: Option<String> = run_row.get("subject");
        Ok(Some(json!({
            "run": {
                "run_id": run_row.get::<Uuid, _>("run_id"),
                "request_id": run_row.get::<String, _>("request_id"),
                "conversation_id": run_row.get::<Uuid, _>("conversation_id"),
                "run_kind": run_row.get::<String, _>("run_kind"),
                "parent_run_id": run_row.get::<Option<Uuid>, _>("parent_run_id"),
                "user_email": run_row.get::<String, _>("user_email"),
                "authority": run_row.get::<String, _>("authority"),
                "status": run_row.get::<String, _>("status"),
                "channel": run_row.get::<String, _>("channel"),
                "subject": subj.map(|s| redact_sensitive_text_with_secrets(&s, &refs)),
                "ingested_untrusted_external": run_row.get::<bool, _>("ingested_untrusted_external"),
                "turn_count": run_row.get::<i32, _>("turn_count"),
                "lease_owner": run_row.get::<Option<String>, _>("lease_owner"),
                "lease_epoch": run_row.get::<i64, _>("lease_epoch"),
                "lease_expires_at": run_row.get::<Option<OffsetDateTime>, _>("lease_expires_at").map(|t| t.to_string()),
                "final_output": fo.map(|s| redact_sensitive_text_with_secrets(&s, &refs)),
                "error": err.map(|v| sanitize_safe_output_with_secrets(&v, &refs)),
                "created_at": run_row.get::<OffsetDateTime, _>("created_at").to_string(),
                "updated_at": run_row.get::<OffsetDateTime, _>("updated_at").to_string(),
                "completed_at": run_row.get::<Option<OffsetDateTime>, _>("completed_at").map(|t| t.to_string()),
            },
            "transcripts": transcripts,
            "tool_calls": tool_calls,
            "effect_claims": claims,
            "subagents": subagents,
            "ai_usage": usage,
        })))
    }

    pub async fn get_request_detail_admin(
        &self,
        _admin: &AdminScope,
        request_id: &str,
    ) -> Result<Option<Value>, DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();

        let req_row = sqlx::query(
            "SELECT request_id, conversation_id, channel, source_message_id, user_email,
                    authority_snapshot, subject, initial_user_message, source_capture,
                    source_capture_sha256, ingested_untrusted_external, status, created_at, updated_at
             FROM requests
             WHERE request_id = $1",
        )
        .bind(request_id)
        .fetch_optional(&self.pool)
        .await?;
        let Some(r) = req_row else {
            return Ok(None);
        };

        let run_rows = sqlx::query(
            "SELECT run_id, run_kind, status, turn_count, created_at, completed_at
             FROM runs WHERE request_id = $1 ORDER BY created_at ASC",
        )
        .bind(request_id)
        .fetch_all(&self.pool)
        .await?;
        let runs: Vec<Value> = run_rows
            .into_iter()
            .map(|rr| {
                json!({
                    "run_id": rr.get::<Uuid, _>("run_id"),
                    "run_kind": rr.get::<String, _>("run_kind"),
                    "status": rr.get::<String, _>("status"),
                    "turn_count": rr.get::<i32, _>("turn_count"),
                    "created_at": rr.get::<OffsetDateTime, _>("created_at").to_string(),
                    "completed_at": rr.get::<Option<OffsetDateTime>, _>("completed_at").map(|t| t.to_string()),
                })
            })
            .collect();

        let raw_cap: Value = r.get("source_capture");
        let raw_msg: String = r.get("initial_user_message");
        let raw_subj: Option<String> = r.get("subject");
        Ok(Some(json!({
            "request_id": r.get::<String, _>("request_id"),
            "conversation_id": r.get::<Uuid, _>("conversation_id"),
            "channel": r.get::<String, _>("channel"),
            "source_message_id": r.get::<String, _>("source_message_id"),
            "user_email": r.get::<String, _>("user_email"),
            "authority_snapshot": r.get::<String, _>("authority_snapshot"),
            "subject": raw_subj.map(|s| redact_sensitive_text_with_secrets(&s, &refs)),
            "initial_user_message": redact_sensitive_text_with_secrets(&raw_msg, &refs),
            "source_capture": sanitize_safe_output_with_secrets(&raw_cap, &refs),
            "source_capture_sha256": r.get::<String, _>("source_capture_sha256"),
            "ingested_untrusted_external": r.get::<bool, _>("ingested_untrusted_external"),
            "status": r.get::<String, _>("status"),
            "created_at": r.get::<OffsetDateTime, _>("created_at").to_string(),
            "updated_at": r.get::<OffsetDateTime, _>("updated_at").to_string(),
            "runs": runs,
        })))
    }

    pub async fn get_usage_analytics_admin(&self, _admin: &AdminScope) -> Result<Value, DbError> {
        let by_kind_rows = sqlx::query(
            "SELECT call_kind,
                    COUNT(*)::BIGINT AS calls,
                    COALESCE(SUM(COALESCE(uncached_input_tokens, 0)), 0)::BIGINT AS uncached_input_tokens,
                    COALESCE(SUM(COALESCE(cache_read_tokens, 0)), 0)::BIGINT AS cache_read_tokens,
                    COALESCE(SUM(COALESCE(cache_write_tokens, 0)), 0)::BIGINT AS cache_write_tokens,
                    COALESCE(SUM(COALESCE(output_tokens, 0)), 0)::BIGINT AS output_tokens,
                    COALESCE(SUM(COALESCE(cost_usd, 0)), 0) AS cost_usd,
                    COUNT(*) FILTER (WHERE cost_usd IS NULL OR cost_completeness <> 'exact')::BIGINT AS unpriced_calls
             FROM ai_usage
             GROUP BY call_kind
             ORDER BY call_kind ASC",
        )
        .fetch_all(&self.pool)
        .await?;

        let by_call_kind: Vec<Value> = by_kind_rows
            .into_iter()
            .map(|r| {
                let uncached: i64 = r.get("uncached_input_tokens");
                let read: i64 = r.get("cache_read_tokens");
                let write: i64 = r.get("cache_write_tokens");
                let prompt_total = uncached + read + write;
                let cache_hit_ratio = if prompt_total > 0 {
                    (read as f64) / (prompt_total as f64)
                } else {
                    0.0
                };
                json!({
                    "call_kind": r.get::<String, _>("call_kind"),
                    "calls": r.get::<i64, _>("calls"),
                    "uncached_input_tokens": uncached,
                    "cache_read_tokens": read,
                    "cache_write_tokens": write,
                    "output_tokens": r.get::<i64, _>("output_tokens"),
                    "cache_hit_ratio": cache_hit_ratio,
                    "cost_usd": r.get::<Decimal, _>("cost_usd").to_string(),
                    "unpriced_calls": r.get::<i64, _>("unpriced_calls"),
                })
            })
            .collect();

        let ttl_rows = sqlx::query(
            "SELECT kv.key AS ttl_bucket,
                    COALESCE(SUM((kv.value)::BIGINT), 0)::BIGINT AS tokens
             FROM ai_usage u,
                  LATERAL jsonb_each_text(u.cache_write_ttl_split) AS kv(key, value)
             WHERE u.cache_write_ttl_split IS NOT NULL
               AND jsonb_typeof(u.cache_write_ttl_split) = 'object'
               AND kv.value ~ '^[0-9]+$'
             GROUP BY kv.key
             ORDER BY kv.key ASC",
        )
        .fetch_all(&self.pool)
        .await?;
        let by_ttl_bucket: Vec<Value> = ttl_rows
            .into_iter()
            .map(|r| {
                json!({
                    "ttl_bucket": r.get::<String, _>("ttl_bucket"),
                    "tokens": r.get::<i64, _>("tokens"),
                })
            })
            .collect();

        Ok(json!({
            "by_call_kind": by_call_kind,
            "by_cache_write_ttl": by_ttl_bucket,
        }))
    }

    pub async fn list_skills_and_proposals_admin(
        &self,
        _admin: &AdminScope,
    ) -> Result<Value, DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let comp_rows = sqlx::query(
            "SELECT skill_id, slug, description, min_authority_rank, source, version, active, approved_by, updated_at
             FROM company_skills
             WHERE active = true
             ORDER BY slug ASC",
        )
        .fetch_all(&self.pool)
        .await?;
        let company_skills: Vec<Value> = comp_rows
            .into_iter()
            .map(|r| {
                let desc: String = r.get("description");
                json!({
                    "skill_id": r.get::<Uuid, _>("skill_id"),
                    "slug": r.get::<String, _>("slug"),
                    "description": redact_sensitive_text_with_secrets(&desc, &refs),
                    "min_authority_rank": r.get::<i16, _>("min_authority_rank"),
                    "source": r.get::<String, _>("source"),
                    "version": r.get::<i32, _>("version"),
                    "approved_by": r.get::<Option<String>, _>("approved_by"),
                    "updated_at": r.get::<OffsetDateTime, _>("updated_at").to_string(),
                })
            })
            .collect();

        let prop_rows = sqlx::query(
            "SELECT proposal_id, scope, target_user_email, min_authority_rank, action,
                    target_slug, proposed_name, proposed_description, proposed_body,
                    evidence, origin, risk_flags, status, reviewed_by, review_note,
                    source_run_id, created_at
             FROM skill_proposals
             ORDER BY CASE WHEN status = 'pending' THEN 0 ELSE 1 END, created_at DESC
             LIMIT 100",
        )
        .fetch_all(&self.pool)
        .await?;
        let proposals: Vec<SkillProposalRow> = prop_rows
            .iter()
            .map(|r| scrub_proposal_row(parse_skill_proposal_row(r), &refs))
            .collect();

        Ok(json!({
            "company_skills": company_skills,
            "proposals": proposals,
        }))
    }

    pub async fn list_users_admin(&self, _admin: &AdminScope) -> Result<Vec<Value>, DbError> {
        let rows = sqlx::query(
            "SELECT email, display_name, authority, authority_rank, status, sandbox_profile,
                    (sandbox_ssh_public_key IS NOT NULL) AS has_sandbox_key, created_at, updated_at
             FROM users
             ORDER BY email ASC
             LIMIT 500",
        )
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .into_iter()
            .map(|r| {
                json!({
                    "email": r.get::<String, _>("email"),
                    "display_name": r.get::<Option<String>, _>("display_name"),
                    "authority": r.get::<String, _>("authority"),
                    "authority_rank": r.get::<i16, _>("authority_rank"),
                    "status": r.get::<String, _>("status"),
                    "sandbox_profile": r.get::<String, _>("sandbox_profile"),
                    "has_sandbox_key": r.get::<bool, _>("has_sandbox_key"),
                    "created_at": r.get::<OffsetDateTime, _>("created_at").to_string(),
                    "updated_at": r.get::<OffsetDateTime, _>("updated_at").to_string(),
                })
            })
            .collect())
    }
}

fn scrub_proposal_row(mut row: SkillProposalRow, secret_refs: &[&str]) -> SkillProposalRow {
    row.proposed_name = redact_sensitive_text_with_secrets(&row.proposed_name, secret_refs);
    row.proposed_description =
        redact_sensitive_text_with_secrets(&row.proposed_description, secret_refs);
    row.proposed_body = redact_sensitive_text_with_secrets(&row.proposed_body, secret_refs);
    row.evidence = sanitize_safe_output_with_secrets(&row.evidence, secret_refs);
    row.review_note = row
        .review_note
        .map(|n| redact_sensitive_text_with_secrets(&n, secret_refs));
    row
}
