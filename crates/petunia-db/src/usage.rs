// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::models::AdminEventRow;
use crate::{DbError, PetuniaDb};
use petunia_types::{
    AdminScope, ApiProtocol, CallKind, CallOutcomeStatus, CostCompleteness, NormalizedUsage,
    UserScope,
};
use rust_decimal::Decimal;
use serde_json::Value;
use sqlx::Row;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct RecordUsageInput<'a> {
    pub run_id: Option<Uuid>,
    pub parent_run_id: Option<Uuid>,
    pub request_id: Option<&'a str>,
    pub user_email: Option<&'a str>,
    pub call_kind: CallKind,
    pub turn_index: Option<i32>,
    pub provider: &'a str,
    pub api_protocol: ApiProtocol,
    pub requested_model: &'a str,
    pub served_model: &'a str,
    pub provider_request_id: Option<&'a str>,
    pub status: CallOutcomeStatus,
    pub usage: &'a NormalizedUsage,
    pub cost_usd: Option<Decimal>,
    pub cost_completeness: CostCompleteness,
    pub latency_ms: Option<i32>,
    pub metadata: &'a Value,
}

#[derive(Debug, Clone)]
pub struct UsageSummary {
    pub call_count: i64,
    pub exact_call_count: i64,
    pub partial_call_count: i64,
    pub unavailable_call_count: i64,
    pub uncached_input_tokens: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
    pub output_tokens: Option<i64>,
    pub reasoning_tokens: Option<i64>,
    pub total_cost_usd: Option<Decimal>,
    pub cost_completeness: CostCompleteness,
}

impl PetuniaDb {
    pub async fn record_ai_usage(&self, input: RecordUsageInput<'_>) -> Result<Uuid, DbError> {
        let usage_id = Uuid::now_v7();
        let ttl_split = input
            .usage
            .cache_write_ttl_split
            .as_ref()
            .map(serde_json::to_value)
            .transpose()
            .map_err(|e| DbError::InvalidData(e.to_string()))?;

        sqlx::query(
            "INSERT INTO ai_usage (
                usage_id, run_id, parent_run_id, request_id, user_email, call_kind,
                turn_index, provider, api_protocol, requested_model, served_model,
                provider_request_id, status, usage_status,
                uncached_input_tokens, cache_read_tokens, cache_write_tokens,
                output_tokens, reasoning_tokens, tool_use_prompt_tokens, total_tokens,
                cache_write_ttl_split, raw_usage, provider_cost_usd, cost_usd,
                cost_completeness, latency_ms, metadata
             ) VALUES (
                $1, $2, $3, $4, $5, $6,
                $7, $8, $9, $10, $11,
                $12, $13, $14,
                $15, $16, $17,
                $18, $19, $20, $21,
                $22, $23, $24, $25,
                $26, $27, $28
             )",
        )
        .bind(usage_id)
        .bind(input.run_id)
        .bind(input.parent_run_id)
        .bind(input.request_id)
        .bind(input.user_email)
        .bind(input.call_kind.as_str())
        .bind(input.turn_index)
        .bind(input.provider)
        .bind(input.api_protocol.as_str())
        .bind(input.requested_model)
        .bind(input.served_model)
        .bind(input.provider_request_id)
        .bind(input.status.as_str())
        .bind(input.usage.usage_status.as_str())
        .bind(input.usage.uncached_input_tokens)
        .bind(input.usage.cache_read_tokens)
        .bind(input.usage.cache_write_tokens)
        .bind(input.usage.output_tokens)
        .bind(input.usage.reasoning_tokens)
        .bind(input.usage.tool_use_prompt_tokens)
        .bind(input.usage.total_tokens)
        .bind(ttl_split)
        .bind(&input.usage.raw_usage)
        .bind(input.usage.provider_cost_usd)
        .bind(input.cost_usd)
        .bind(input.cost_completeness.as_str())
        .bind(input.latency_ms)
        .bind(input.metadata)
        .execute(&self.pool)
        .await?;

        Ok(usage_id)
    }

    /// User-scoped usage rollup: verifies `run_id` belongs to `scope.email()`.
    pub async fn summarize_usage_for_run_scoped(
        &self,
        scope: &UserScope,
        run_id: Uuid,
    ) -> Result<UsageSummary, DbError> {
        let owned: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM runs WHERE run_id = $1 AND user_email = $2)",
        )
        .bind(run_id)
        .bind(scope.email())
        .fetch_one(&self.pool)
        .await?;
        if !owned {
            return Err(DbError::NotFound(format!("run {run_id}")));
        }
        self.summarize_usage_for_run_inner(run_id).await
    }

    /// Admin-scoped usage rollup across any user's run.
    pub async fn summarize_usage_for_run_admin(
        &self,
        _admin: &AdminScope,
        run_id: Uuid,
    ) -> Result<UsageSummary, DbError> {
        self.summarize_usage_for_run_inner(run_id).await
    }

    async fn summarize_usage_for_run_inner(&self, run_id: Uuid) -> Result<UsageSummary, DbError> {
        let row = sqlx::query(
            "SELECT
                COUNT(*)::bigint AS call_count,
                COUNT(*) FILTER (WHERE usage_status = 'exact')::bigint AS exact_call_count,
                COUNT(*) FILTER (WHERE usage_status = 'partial')::bigint AS partial_call_count,
                COUNT(*) FILTER (WHERE usage_status = 'unavailable')::bigint AS unavailable_call_count,
                COUNT(*) FILTER (WHERE cost_completeness = 'exact')::bigint AS exact_cost_count,
                COUNT(*) FILTER (WHERE cost_usd IS NOT NULL)::bigint AS priced_call_count,
                SUM(uncached_input_tokens)::bigint AS uncached_input_tokens,
                SUM(cache_read_tokens)::bigint AS cache_read_tokens,
                SUM(cache_write_tokens)::bigint AS cache_write_tokens,
                SUM(output_tokens)::bigint AS output_tokens,
                SUM(reasoning_tokens)::bigint AS reasoning_tokens,
                SUM(cost_usd) AS total_cost_usd
             FROM ai_usage
             WHERE run_id = $1 OR parent_run_id = $1",
        )
        .bind(run_id)
        .fetch_one(&self.pool)
        .await?;

        let call_count: i64 = row.get("call_count");
        let exact_cost_count: i64 = row.get("exact_cost_count");
        let priced_call_count: i64 = row.get("priced_call_count");
        let cost_completeness = if call_count == 0 || priced_call_count == 0 {
            CostCompleteness::Unavailable
        } else if exact_cost_count == call_count {
            CostCompleteness::Exact
        } else {
            CostCompleteness::LowerBound
        };

        Ok(UsageSummary {
            call_count,
            exact_call_count: row.get("exact_call_count"),
            partial_call_count: row.get("partial_call_count"),
            unavailable_call_count: row.get("unavailable_call_count"),
            uncached_input_tokens: row.get("uncached_input_tokens"),
            cache_read_tokens: row.get("cache_read_tokens"),
            cache_write_tokens: row.get("cache_write_tokens"),
            output_tokens: row.get("output_tokens"),
            reasoning_tokens: row.get("reasoning_tokens"),
            total_cost_usd: row.get("total_cost_usd"),
            cost_completeness,
        })
    }

    pub async fn append_admin_event(
        &self,
        run_id: Option<Uuid>,
        request_id: Option<&str>,
        event_type: &str,
        payload: &Value,
    ) -> Result<i64, DbError> {
        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_payload =
            petunia_types::sanitize_safe_output_with_secrets(payload, &secret_refs);
        let event_id: i64 = sqlx::query_scalar(
            "INSERT INTO admin_events (run_id, request_id, event_type, payload)
             VALUES ($1, $2, $3, $4)
             RETURNING event_id",
        )
        .bind(run_id)
        .bind(request_id)
        .bind(event_type)
        .bind(&safe_payload)
        .fetch_one(&self.pool)
        .await?;
        Ok(event_id)
    }

    /// Appends a redacted `admin_events` audit row inside an existing Postgres transaction so
    /// state mutations, durable audit trails, and `NOTIFY petunia_admin_events` commit atomically.
    pub(crate) async fn append_admin_event_tx(
        &self,
        tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
        run_id: Option<Uuid>,
        request_id: Option<&str>,
        event_type: &str,
        payload: &Value,
    ) -> Result<i64, DbError> {
        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_payload =
            petunia_types::sanitize_safe_output_with_secrets(payload, &secret_refs);
        let event_id: i64 = sqlx::query_scalar(
            "INSERT INTO admin_events (run_id, request_id, event_type, payload)
             VALUES ($1, $2, $3, $4)
             RETURNING event_id",
        )
        .bind(run_id)
        .bind(request_id)
        .bind(event_type)
        .bind(&safe_payload)
        .fetch_one(&mut **tx)
        .await?;
        Ok(event_id)
    }

    /// Returns the highest MVCC-closed `admin_events.event_id` (where every older transaction has
    /// already committed), preventing out-of-order `BIGSERIAL` commits from being skipped!
    pub async fn latest_admin_event_id(&self) -> Result<i64, DbError> {
        let id: i64 = sqlx::query_scalar(
            "SELECT COALESCE(MAX(event_id), 0)
             FROM admin_events
             WHERE commit_xid < pg_snapshot_xmin(pg_current_snapshot())",
        )
        .fetch_one(&self.pool)
        .await?;
        Ok(id)
    }

    /// Admin-scoped Governance SSE event reader (re-scrubbing against current runtime secrets).
    /// Restricts reads strictly to MVCC-closed rows (`commit_xid < pg_snapshot_xmin(...)`) so a
    /// concurrent slower transaction holding a lower `BIGSERIAL` ID can NEVER be skipped by
    /// advancing the cursor past it.
    pub async fn list_admin_events_after_admin(
        &self,
        _admin: &AdminScope,
        after_event_id: i64,
        limit: i64,
    ) -> Result<Vec<AdminEventRow>, DbError> {
        let rows = sqlx::query(
            "SELECT event_id, run_id, request_id, event_type, payload, created_at
             FROM admin_events
             WHERE event_id > $1
               AND commit_xid < pg_snapshot_xmin(pg_current_snapshot())
             ORDER BY event_id ASC
             LIMIT $2",
        )
        .bind(after_event_id)
        .bind(limit.clamp(1, 500))
        .fetch_all(&self.pool)
        .await?;

        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        Ok(rows
            .into_iter()
            .map(|r| {
                let raw: Value = r.get("payload");
                AdminEventRow {
                    event_id: r.get("event_id"),
                    run_id: r.get("run_id"),
                    request_id: r.get("request_id"),
                    event_type: r.get("event_type"),
                    payload: petunia_types::sanitize_safe_output_with_secrets(&raw, &secret_refs),
                    created_at: r.get("created_at"),
                }
            })
            .collect())
    }

    /// Admin-scoped Governance SSE event reader filtered to a single `run_id` (MVCC-closed only).
    pub async fn list_admin_events_for_run_after_admin(
        &self,
        _admin: &AdminScope,
        run_id: Uuid,
        after_event_id: i64,
        limit: i64,
    ) -> Result<Vec<AdminEventRow>, DbError> {
        let rows = sqlx::query(
            "SELECT event_id, run_id, request_id, event_type, payload, created_at
             FROM admin_events
             WHERE run_id = $1
               AND event_id > $2
               AND commit_xid < pg_snapshot_xmin(pg_current_snapshot())
             ORDER BY event_id ASC
             LIMIT $3",
        )
        .bind(run_id)
        .bind(after_event_id)
        .bind(limit.clamp(1, 500))
        .fetch_all(&self.pool)
        .await?;

        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        Ok(rows
            .into_iter()
            .map(|r| {
                let raw: Value = r.get("payload");
                AdminEventRow {
                    event_id: r.get("event_id"),
                    run_id: r.get("run_id"),
                    request_id: r.get("request_id"),
                    event_type: r.get("event_type"),
                    payload: petunia_types::sanitize_safe_output_with_secrets(&raw, &secret_refs),
                    created_at: r.get("created_at"),
                }
            })
            .collect())
    }
}
