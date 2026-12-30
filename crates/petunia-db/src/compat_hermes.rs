// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{DbError, PetuniaDb, CHANNEL_RUNS, CHANNEL_SIGNALS};
use petunia_types::{
    canonical_json_sha256, normalize_email, redact_sensitive_text_with_secrets,
    sanitize_safe_output_with_secrets, sandbox_profile_for_email, Authority, ContentBlock,
    RequestStatus, RunStatus, SignalType, UserStatus,
};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sqlx::Row;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct SubmitCompatHermesRunInput<'a> {
    pub profile: &'a str,
    pub user_email: &'a str,
    pub idempotency_key: &'a str,
    pub payload_sha256: &'a str,
    pub input_text: &'a str,
    pub initial_blocks: Option<&'a [ContentBlock]>,
    pub validated_blocks: Option<&'a petunia_types::ValidatedUserBlocks>,
    pub session_id: &'a str,
    pub session_key: &'a str,
    pub max_concurrent_runs: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct CompatSubmitAccepted {
    pub compat_run_id: String,
    pub run_id: Uuid,
    pub request_id: String,
    pub session_id: String,
    pub admission_id: String,
    pub execution_generation: i32,
    pub status: String,
    pub replayed: bool,
}

#[derive(Debug, Clone)]
pub enum CompatSubmitOutcome {
    Started(CompatSubmitAccepted),
    Replayed(CompatSubmitAccepted),
    PayloadConflict,
    RateLimited,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompatRunUsage {
    /// Total prompt input tokens matching Hermes v1.1.1 convention:
    /// `uncached_input_tokens + cache_read_tokens + cache_write_tokens`.
    pub input_tokens: i64,
    pub output_tokens: i64,
    pub total_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    /// Exact server-computed USD cost summed from `ai_usage` (preserving exact 5m/1h/30m/12h
    /// cache-write TTL splits) ONLY when every `ai_usage` row on the run is priced and available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<Decimal>,
    /// True iff at least one `ai_usage` row exists and zero rows have `usage_status = 'unavailable'`
    /// or `cost_usd IS NULL`.
    pub cost_complete: bool,
}

#[derive(Debug, Clone)]
pub struct CompatRunView {
    pub compat_run_id: String,
    pub run_id: Uuid,
    pub request_id: String,
    pub profile: String,
    pub user_email: String,
    pub session_id: String,
    pub admission_id: String,
    pub execution_generation: i32,
    pub status: String,
    pub output: Option<String>,
    pub safe_error: Option<Value>,
    pub usage: Option<CompatRunUsage>,
    pub served_model: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CompatResolveReceipt {
    pub compat_run_id: String,
    pub admission_id: String,
    pub execution_generation: i32,
    pub outcome: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompatSessionCounters {
    pub session_id: String,
    /// Uncached input tokens only (matching Hermes `/api/sessions/<id>` split so
    /// `input_tokens + cache_read_tokens + cache_write_tokens == prompt_total`).
    pub input_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub output_tokens: i64,
    pub model: String,
}

/// Determines the active `(execution_generation, effective_resolved_outcome)` for a compat run.
/// A historical `resolved_outcome` applies ONLY to the exact `(execution_generation, lease_epoch)`
/// that was acknowledged; if the run was reopened and executed at a newer generation or lease epoch,
/// `effective_resolved_outcome` is `None` so any new ambiguity is surfaced cleanly as `"unknown"`
/// with an advanced `execution_generation`!
fn effective_generation_and_resolution(
    db_gen: i32,
    resolved_gen: Option<i32>,
    resolved_lease_epoch: Option<i64>,
    resolved_outcome: Option<&str>,
    run_lease_epoch: i64,
) -> (i32, Option<&str>) {
    match (resolved_gen, resolved_lease_epoch, resolved_outcome) {
        (Some(rg), Some(re), Some(out)) if rg == db_gen => {
            if run_lease_epoch > re {
                (db_gen.saturating_add(1), None)
            } else {
                (db_gen, Some(out))
            }
        }
        _ => (db_gen, None),
    }
}

fn map_hermes_status(
    run_status: &str,
    lease_expired: bool,
    has_pending_cancel: bool,
    resolved_outcome: Option<&str>,
) -> String {
    // Never let an earlier `resolved_outcome` mask an operator-reopened run (`queued`, `running`,
    // `waiting_confirmation`) or its subsequent `completed` outcome!
    match run_status {
        "queued" => {
            if has_pending_cancel {
                "stopping".to_string()
            } else {
                "queued".to_string()
            }
        }
        "running" => {
            if lease_expired {
                "unknown".to_string()
            } else if has_pending_cancel {
                "stopping".to_string()
            } else {
                "running".to_string()
            }
        }
        "waiting_confirmation" => "waiting_for_approval".to_string(),
        "completed" => "completed".to_string(),
        "cancelled" => "cancelled".to_string(),
        "reconciliation_required" => resolved_outcome.unwrap_or("unknown").to_string(),
        "failed" => resolved_outcome.unwrap_or("failed").to_string(),
        _ => resolved_outcome.unwrap_or("failed").to_string(),
    }
}

impl PetuniaDb {
    /// Lightweight database readiness probe (`SELECT 1`).
    pub async fn health_check(&self) -> Result<(), DbError> {
        let one: i32 = sqlx::query_scalar("SELECT 1").fetch_one(&self.pool).await?;
        if one != 1 {
            return Err(DbError::InvalidData("unexpected health check result".into()));
        }
        Ok(())
    }

    /// Lightweight index-only check for whether `(profile, idempotency_key)` already has a
    /// recorded compat admission (used by HTTP admission to allow idempotent retries even after
    /// switching to a provider with a smaller request budget — C2).
    pub async fn has_compat_hermes_idempotency_key(
        &self,
        profile: &str,
        idempotency_key: &str,
    ) -> Result<bool, DbError> {
        let exists: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                 SELECT 1 FROM compat_hermes_runs
                 WHERE profile = $1 AND idempotency_key = $2
             )",
        )
        .bind(profile)
        .bind(idempotency_key)
        .fetch_one(self.pool())
        .await?;
        Ok(exists)
    }

    /// Checks whether an authenticated `(profile, idempotency_key)` already exists and compares
    /// `payload_sha256` BEFORE new-run provider validation runs (C2), so identical retries of a
    /// previously admitted run (e.g. an OpenAI GIF retried after switching to Gemini) still
    /// replay the existing run instead of failing with HTTP 400.
    pub async fn lookup_compat_hermes_idempotency(
        &self,
        profile: &str,
        user_email: &str,
        idempotency_key: &str,
        payload_sha256: &str,
    ) -> Result<Option<CompatSubmitOutcome>, DbError> {
        let email = normalize_email(user_email);
        if sandbox_profile_for_email(&email) != profile {
            return Err(DbError::Forbidden(
                "profile does not match authenticated user".into(),
            ));
        }

        let existing = sqlx::query(
            "SELECT c.compat_run_id, c.run_id, c.request_id, c.payload_sha256,
                    c.session_id, c.admission_id, c.execution_generation,
                    c.resolved_generation, c.resolved_lease_epoch, c.resolved_outcome,
                    r.status AS run_status, r.lease_epoch AS run_lease_epoch,
                    (r.status = 'running' AND (r.lease_expires_at IS NULL OR r.lease_expires_at <= clock_timestamp())) AS lease_expired,
                    EXISTS (
                        SELECT 1 FROM run_signals s
                        JOIN users u ON u.email = s.sender_email AND u.status = 'active'
                        WHERE s.run_id = r.run_id
                          AND s.signal_type = 'cancel'
                          AND s.status = 'pending'
                          AND (u.email = r.user_email OR u.authority = 'admin')
                    ) AS has_pending_cancel
             FROM compat_hermes_runs c
             JOIN runs r ON r.run_id = c.run_id
             WHERE c.profile = $1 AND c.idempotency_key = $2",
        )
        .bind(profile)
        .bind(idempotency_key)
        .fetch_optional(self.pool())
        .await?;

        let Some(row) = existing else {
            return Ok(None);
        };

        let u_status: Option<String> = sqlx::query_scalar(
            "SELECT status FROM users WHERE email = $1 AND sandbox_profile = $2",
        )
        .bind(&email)
        .bind(profile)
        .fetch_optional(self.pool())
        .await?;
        if u_status.as_deref() != Some(UserStatus::Active.as_str()) {
            return Err(DbError::Forbidden(format!("user {email} is disabled")));
        }

        let existing_sha: String = row.get("payload_sha256");
        if existing_sha != payload_sha256 {
            return Ok(Some(CompatSubmitOutcome::PayloadConflict));
        }

        let run_status: String = row.get("run_status");
        let lease_expired: bool = row.get("lease_expired");
        let has_pending_cancel: bool = row.get("has_pending_cancel");
        let db_gen: i32 = row.get("execution_generation");
        let resolved_gen: Option<i32> = row.get("resolved_generation");
        let resolved_epoch: Option<i64> = row.get("resolved_lease_epoch");
        let resolved_outcome: Option<String> = row.get("resolved_outcome");
        let run_lease_epoch: i64 = row.get("run_lease_epoch");
        let (eff_gen, active_resolved) = effective_generation_and_resolution(
            db_gen,
            resolved_gen,
            resolved_epoch,
            resolved_outcome.as_deref(),
            run_lease_epoch,
        );
        let mapped = map_hermes_status(
            &run_status,
            lease_expired,
            has_pending_cancel,
            active_resolved,
        );
        Ok(Some(CompatSubmitOutcome::Replayed(CompatSubmitAccepted {
            compat_run_id: row.get("compat_run_id"),
            run_id: row.get("run_id"),
            request_id: row.get("request_id"),
            session_id: row.get("session_id"),
            admission_id: row.get("admission_id"),
            execution_generation: eff_gen,
            status: mapped,
            replayed: true,
        })))
    }

    /// Atomically submits or idempotently replays a `--compat-hermes` run under a per-key
    /// transaction advisory lock so concurrent duplicate retries never produce 23505 or orphan rows.
    pub async fn submit_compat_hermes_run(
        &self,
        input: SubmitCompatHermesRunInput<'_>,
    ) -> Result<CompatSubmitOutcome, DbError> {
        let email = normalize_email(input.user_email);
        if sandbox_profile_for_email(&email) != input.profile {
            return Err(DbError::Forbidden(
                "profile does not match authenticated user".into(),
            ));
        }

        // Q5: Validate and redact multimodal user blocks BEFORE starting the Postgres transaction
        // or acquiring advisory/concurrency locks, reusing pre-validated blocks from the HTTP
        // handler so large photographs are never decoded twice (or decoded under DB locks)!
        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_initial_blocks: Option<Value> = if let Some(validated) = input.validated_blocks {
            let redacted = validated.redact_for_storage(&secret_refs);
            Some(serde_json::to_value(&redacted).map_err(|e| DbError::InvalidData(e.to_string()))?)
        } else if let Some(blocks) = input.initial_blocks.filter(|b| !b.is_empty()) {
            let validated =
                petunia_types::ValidatedUserBlocks::try_new(blocks).map_err(DbError::InvalidData)?;
            let redacted = validated.redact_for_storage(&secret_refs);
            Some(serde_json::to_value(&redacted).map_err(|e| DbError::InvalidData(e.to_string()))?)
        } else {
            None
        };

        let mut tx = self.pool.begin().await?;

        // Serialize concurrent retries sharing the exact `(profile, idempotency_key)`.
        let lock_key = format!("compat_hermes:{}:{}", input.profile, input.idempotency_key);
        sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))")
            .bind(&lock_key)
            .execute(&mut *tx)
            .await?;

        // 1. Idempotency check FIRST (before taking global concurrency gate so replays never 429).
        let existing = sqlx::query(
            "SELECT c.compat_run_id, c.run_id, c.request_id, c.payload_sha256,
                    c.session_id, c.admission_id, c.execution_generation,
                    c.resolved_generation, c.resolved_lease_epoch, c.resolved_outcome,
                    r.status AS run_status, r.lease_epoch AS run_lease_epoch,
                    (r.status = 'running' AND (r.lease_expires_at IS NULL OR r.lease_expires_at <= clock_timestamp())) AS lease_expired,
                    EXISTS (
                        SELECT 1 FROM run_signals s
                        JOIN users u ON u.email = s.sender_email AND u.status = 'active'
                        WHERE s.run_id = r.run_id
                          AND s.signal_type = 'cancel'
                          AND s.status = 'pending'
                          AND (u.email = r.user_email OR u.authority = 'admin')
                    ) AS has_pending_cancel
             FROM compat_hermes_runs c
             JOIN runs r ON r.run_id = c.run_id
             WHERE c.profile = $1 AND c.idempotency_key = $2",
        )
        .bind(input.profile)
        .bind(input.idempotency_key)
        .fetch_optional(&mut *tx)
        .await?;

        if let Some(row) = existing {
            // Re-verify active user status under lock before honoring replay.
            let u_status: Option<String> = sqlx::query_scalar(
                "SELECT status FROM users WHERE email = $1 AND sandbox_profile = $2 FOR SHARE",
            )
            .bind(&email)
            .bind(input.profile)
            .fetch_optional(&mut *tx)
            .await?;
            if u_status.as_deref() != Some(UserStatus::Active.as_str()) {
                tx.commit().await?;
                return Err(DbError::Forbidden(format!("user {email} is disabled")));
            }
            let existing_sha: String = row.get("payload_sha256");
            if existing_sha != input.payload_sha256 {
                tx.commit().await?;
                return Ok(CompatSubmitOutcome::PayloadConflict);
            }
            let run_status: String = row.get("run_status");
            let lease_expired: bool = row.get("lease_expired");
            let has_pending_cancel: bool = row.get("has_pending_cancel");
            let db_gen: i32 = row.get("execution_generation");
            let resolved_gen: Option<i32> = row.get("resolved_generation");
            let resolved_epoch: Option<i64> = row.get("resolved_lease_epoch");
            let resolved_outcome: Option<String> = row.get("resolved_outcome");
            let run_lease_epoch: i64 = row.get("run_lease_epoch");
            let (eff_gen, active_resolved) = effective_generation_and_resolution(
                db_gen,
                resolved_gen,
                resolved_epoch,
                resolved_outcome.as_deref(),
                run_lease_epoch,
            );
            let mapped = map_hermes_status(
                &run_status,
                lease_expired,
                has_pending_cancel,
                active_resolved,
            );
            tx.commit().await?;
            return Ok(CompatSubmitOutcome::Replayed(CompatSubmitAccepted {
                compat_run_id: row.get("compat_run_id"),
                run_id: row.get("run_id"),
                request_id: row.get("request_id"),
                session_id: row.get("session_id"),
                admission_id: row.get("admission_id"),
                execution_generation: eff_gen,
                status: mapped,
                replayed: true,
            }));
        }

        // 2. Acquire global concurrency gate BEFORE locking `users FOR SHARE` (fixed lock order
        // `idempotency_key -> conc_gate -> users`), eliminating the admission-vs-disablement race!
        if let Some(max_conc) = input.max_concurrent_runs {
            sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended('compat_hermes_conc_gate', 0))")
                .execute(&mut *tx)
                .await?;
            // Count ALL live runs belonging to active users (including operator-reopened runs,
            // while excluding unclaimable runs of disabled users so disablement never poisons slots).
            let active_cnt: i64 = sqlx::query_scalar(
                "SELECT COUNT(*)
                 FROM compat_hermes_runs c
                 JOIN runs r ON r.run_id = c.run_id
                 JOIN users u ON u.email = r.user_email AND u.status = 'active'
                 WHERE r.status IN ('queued', 'running', 'waiting_confirmation')",
            )
            .fetch_one(&mut *tx)
            .await?;
            if active_cnt >= max_conc as i64 {
                tx.commit().await?;
                return Ok(CompatSubmitOutcome::RateLimited);
            }
        }

        // Lock `users FOR SHARE` strictly AFTER `compat_hermes_conc_gate` so a concurrent
        // disable cannot slip past admission and consume a global concurrency slot!
        let user_row = sqlx::query(
            "SELECT status, authority, authority_rank
             FROM users
             WHERE email = $1 AND sandbox_profile = $2
             FOR SHARE",
        )
        .bind(&email)
        .bind(input.profile)
        .fetch_optional(&mut *tx)
        .await?
        .ok_or_else(|| DbError::Forbidden(format!("user {email} is not enrolled")))?;

        let u_status: String = user_row.get("status");
        if u_status != UserStatus::Active.as_str() {
            return Err(DbError::Forbidden(format!("user {email} is disabled")));
        }
        let u_auth_rank: i16 = user_row.get("authority_rank");
        let authority = Authority::from_rank(u_auth_rank)
            .map_err(|e| DbError::InvalidData(e.to_string()))?;

        // 3. Create or fetch scoped conversation for `(channel='compat_hermes', external_key=session_id, user_email)`.
        let conv_id_new = Uuid::now_v7();
        sqlx::query(
            "INSERT INTO conversations (conversation_id, channel, external_key, user_email)
             VALUES ($1, 'compat_hermes', $2, $3)
             ON CONFLICT (channel, external_key, user_email) DO NOTHING",
        )
        .bind(conv_id_new)
        .bind(input.session_id)
        .bind(&email)
        .execute(&mut *tx)
        .await?;

        let conversation_id: Uuid = sqlx::query_scalar(
            "SELECT conversation_id
             FROM conversations
             WHERE channel = 'compat_hermes' AND external_key = $1 AND user_email = $2",
        )
        .bind(input.session_id)
        .bind(&email)
        .fetch_one(&mut *tx)
        .await?;

        let run_id = Uuid::now_v7();
        let compat_run_id = format!("run_{}", run_id.simple());
        let request_id = format!("req_hermes_{}", run_id.simple());
        let admission_id = format!("adm_{}", Uuid::now_v7().simple());
        let source_msg_id = format!("compat_hermes:{}:{}", input.profile, input.idempotency_key);
        let safe_input = redact_sensitive_text_with_secrets(input.input_text, &secret_refs);
        let source_capture = sanitize_safe_output_with_secrets(
            &json!({
                "transport": "compat_hermes",
                "profile": input.profile,
                "session_id": input.session_id,
                "session_key": input.session_key,
                "idempotency_key": input.idempotency_key,
                "compat_run_id": compat_run_id,
                "admission_id": admission_id,
            }),
            &secret_refs,
        );
        let source_capture_sha256 = canonical_json_sha256(&source_capture);

        sqlx::query(
            "INSERT INTO requests (
                request_id, conversation_id, channel, source_message_id, user_email,
                authority_snapshot, subject, initial_user_message, initial_user_blocks,
                source_capture, source_capture_sha256, ingested_untrusted_external, status
             ) VALUES ($1, $2, 'compat_hermes', $3, $4, $5, NULL, $6, $7, $8, $9, false, $10)",
        )
        .bind(&request_id)
        .bind(conversation_id)
        .bind(&source_msg_id)
        .bind(&email)
        .bind(authority.as_str())
        .bind(&safe_input)
        .bind(safe_initial_blocks.as_ref())
        .bind(&source_capture)
        .bind(&source_capture_sha256)
        .bind(RequestStatus::Queued.as_str())
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            "INSERT INTO runs (
                run_id, request_id, conversation_id, run_kind, user_email,
                authority, authority_rank, status, priority, initial_message_materialized
             ) VALUES ($1, $2, $3, 'primary', $4, $5, $6, $7, 0, false)",
        )
        .bind(run_id)
        .bind(&request_id)
        .bind(conversation_id)
        .bind(&email)
        .bind(authority.as_str())
        .bind(authority.rank())
        .bind(RunStatus::Queued.as_str())
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            "INSERT INTO compat_hermes_runs (
                compat_run_id, run_id, request_id, profile, user_email,
                idempotency_key, payload_sha256, session_id, session_key,
                admission_id, execution_generation
             ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, 1)",
        )
        .bind(&compat_run_id)
        .bind(run_id)
        .bind(&request_id)
        .bind(input.profile)
        .bind(&email)
        .bind(input.idempotency_key)
        .bind(input.payload_sha256)
        .bind(input.session_id)
        .bind(input.session_key)
        .bind(&admission_id)
        .execute(&mut *tx)
        .await?;

        // Wake idle worker pools immediately via LISTEN/NOTIFY doorbell.
        sqlx::query("SELECT pg_notify($1, $2)")
            .bind(CHANNEL_RUNS)
            .bind(run_id.to_string())
            .execute(&mut *tx)
            .await?;

        tx.commit().await?;

        Ok(CompatSubmitOutcome::Started(CompatSubmitAccepted {
            compat_run_id,
            run_id,
            request_id,
            session_id: input.session_id.to_string(),
            admission_id,
            execution_generation: 1,
            status: "started".to_string(),
            replayed: false,
        }))
    }

    /// Reads the Hermes v1.1.1 run status, output, exact native token split, and served model
    /// strictly scoped to `profile` (returning `None` for unknown or cross-profile run IDs).
    pub async fn get_compat_hermes_run(
        &self,
        profile: &str,
        compat_run_id: &str,
    ) -> Result<Option<CompatRunView>, DbError> {
        let row = sqlx::query(
            "SELECT c.compat_run_id, c.run_id, c.request_id, c.profile, c.user_email,
                    c.session_id, c.admission_id, c.execution_generation,
                    c.resolved_generation, c.resolved_lease_epoch, c.resolved_outcome,
                    r.status AS run_status, r.lease_epoch AS run_lease_epoch,
                    r.final_output, r.error AS safe_error,
                    (r.status = 'running' AND (r.lease_expires_at IS NULL OR r.lease_expires_at <= clock_timestamp())) AS lease_expired,
                    EXISTS (
                        SELECT 1 FROM run_signals s
                        JOIN users u ON u.email = s.sender_email AND u.status = 'active'
                        WHERE s.run_id = r.run_id
                          AND s.signal_type = 'cancel'
                          AND s.status = 'pending'
                          AND (u.email = r.user_email OR u.authority = 'admin')
                    ) AS has_pending_cancel
             FROM compat_hermes_runs c
             JOIN runs r ON r.run_id = c.run_id
             WHERE c.profile = $1 AND c.compat_run_id = $2",
        )
        .bind(profile)
        .bind(compat_run_id)
        .fetch_optional(&self.pool)
        .await?;

        let Some(row) = row else {
            return Ok(None);
        };

        let run_id: Uuid = row.get("run_id");
        let run_status: String = row.get("run_status");
        let lease_expired: bool = row.get("lease_expired");
        let has_pending_cancel: bool = row.get("has_pending_cancel");
        let db_gen: i32 = row.get("execution_generation");
        let resolved_gen: Option<i32> = row.get("resolved_generation");
        let resolved_epoch: Option<i64> = row.get("resolved_lease_epoch");
        let resolved_outcome: Option<String> = row.get("resolved_outcome");
        let run_lease_epoch: i64 = row.get("run_lease_epoch");
        let (eff_gen, active_resolved) = effective_generation_and_resolution(
            db_gen,
            resolved_gen,
            resolved_epoch,
            resolved_outcome.as_deref(),
            run_lease_epoch,
        );
        let status = map_hermes_status(
            &run_status,
            lease_expired,
            has_pending_cancel,
            active_resolved,
        );

        // Aggregate ONLY non-unavailable `ai_usage` rows so `usage_status = 'unavailable'` never
        // fabricates 0 counters (`SPEC.md` §§1, 5), and never double-count `reasoning_tokens` /
        // `tool_use_prompt_tokens` (already normalized into `output_tokens` / `uncached_input_tokens`).
        let usage_row = sqlx::query(
            "SELECT COUNT(*)::BIGINT AS total_rows,
                    COUNT(*) FILTER (WHERE usage_status <> 'unavailable')::BIGINT AS available_rows,
                    COUNT(*) FILTER (WHERE usage_status = 'unavailable' OR cost_usd IS NULL OR cost_completeness <> 'exact')::BIGINT AS incomplete_cost_rows,
                    COALESCE(SUM(COALESCE(uncached_input_tokens, 0)) FILTER (WHERE usage_status <> 'unavailable'), 0)::BIGINT AS uncached_in,
                    COALESCE(SUM(COALESCE(cache_read_tokens, 0)) FILTER (WHERE usage_status <> 'unavailable'), 0)::BIGINT AS cache_read,
                    COALESCE(SUM(COALESCE(cache_write_tokens, 0)) FILTER (WHERE usage_status <> 'unavailable'), 0)::BIGINT AS cache_write,
                    COALESCE(SUM(COALESCE(output_tokens, 0)) FILTER (WHERE usage_status <> 'unavailable'), 0)::BIGINT AS out_toks,
                    COALESCE(SUM(COALESCE(
                        total_tokens,
                        COALESCE(uncached_input_tokens, 0)
                            + COALESCE(cache_read_tokens, 0)
                            + COALESCE(cache_write_tokens, 0)
                            + COALESCE(output_tokens, 0)
                    )) FILTER (WHERE usage_status <> 'unavailable'), 0)::BIGINT AS tot_toks,
                    SUM(cost_usd) FILTER (WHERE usage_status <> 'unavailable') AS sum_cost_usd
             FROM ai_usage
             WHERE run_id = $1 OR parent_run_id = $1",
        )
        .bind(run_id)
        .fetch_one(&self.pool)
        .await?;

        let total_rows: i64 = usage_row.get("total_rows");
        let available_rows: i64 = usage_row.get("available_rows");
        let incomplete_cost_rows: i64 = usage_row.get("incomplete_cost_rows");
        let usage = if available_rows > 0 {
            let uncached_in: i64 = usage_row.get("uncached_in");
            let cache_read: i64 = usage_row.get("cache_read");
            let cache_write: i64 = usage_row.get("cache_write");
            let out_toks: i64 = usage_row.get("out_toks");
            let tot_toks: i64 = usage_row.get("tot_toks");
            let cost_complete = total_rows > 0 && incomplete_cost_rows == 0;
            let sum_cost_usd: Option<Decimal> = usage_row.get("sum_cost_usd");
            let cost_usd = if cost_complete { sum_cost_usd } else { None };
            // Hermes v1.1.1 convention: `usage.input_tokens` includes cache reads and writes.
            let prompt_total = uncached_in + cache_read + cache_write;
            let total = tot_toks.max(prompt_total + out_toks);
            Some(CompatRunUsage {
                input_tokens: prompt_total,
                output_tokens: out_toks,
                total_tokens: total,
                cache_read_tokens: cache_read,
                cache_write_tokens: cache_write,
                cost_usd,
                cost_complete,
            })
        } else {
            None
        };

        let served_model: Option<String> = sqlx::query_scalar(
            "SELECT served_model
             FROM ai_usage
             WHERE (run_id = $1 OR parent_run_id = $1)
               AND call_kind = 'main'
               AND served_model <> ''
             ORDER BY created_at DESC, usage_id DESC
             LIMIT 1",
        )
        .bind(run_id)
        .fetch_optional(&self.pool)
        .await?;

        Ok(Some(CompatRunView {
            compat_run_id: row.get("compat_run_id"),
            run_id,
            request_id: row.get("request_id"),
            profile: row.get("profile"),
            user_email: row.get("user_email"),
            session_id: row.get("session_id"),
            admission_id: row.get("admission_id"),
            execution_generation: eff_gen,
            status,
            output: row.get("final_output"),
            safe_error: row.get("safe_error"),
            usage,
            served_model,
        }))
    }

    /// Requests cooperative cancellation of a `--compat-hermes` run strictly scoped to `profile`.
    /// - Queued or `waiting_confirmation` runs are cancelled immediately under lock.
    /// - Actively leased `running` runs receive an authorized `cancel` signal + doorbell notify.
    /// - Terminal or already-resolved runs are an idempotent no-op.
    pub async fn stop_compat_hermes_run(
        &self,
        profile: &str,
        compat_run_id: &str,
    ) -> Result<Option<CompatRunView>, DbError> {
        let mut tx = self.pool.begin().await?;
        // Acquire row locks FIRST without evaluating `clock_timestamp()` in the same statement
        // so lock contention cannot produce a stale pre-wait timestamp comparison.
        let row = sqlx::query(
            "SELECT c.run_id, c.request_id, c.user_email, c.resolved_outcome,
                    r.status AS run_status
             FROM compat_hermes_runs c
             JOIN runs r ON r.run_id = c.run_id
             WHERE c.profile = $1 AND c.compat_run_id = $2
             FOR UPDATE OF r",
        )
        .bind(profile)
        .bind(compat_run_id)
        .fetch_optional(&mut *tx)
        .await?;

        let Some(row) = row else {
            tx.commit().await?;
            return Ok(None);
        };

        let run_id: Uuid = row.get("run_id");
        let request_id: String = row.get("request_id");
        let user_email: String = row.get("user_email");
        let run_status: String = row.get("run_status");

        // Evaluate lease expiry strictly AFTER acquiring `FOR UPDATE OF r` (preserved for audit
        // consistency; `/stop` records cancel unconditionally on `'running'` so expired runs cannot
        // be resurrected and executed by `reap_expired_leases()`).
        let _lease_expired: bool = sqlx::query_scalar(
            "SELECT (status = 'running' AND (lease_expires_at IS NULL OR lease_expires_at <= clock_timestamp()))
             FROM runs WHERE run_id = $1",
        )
        .bind(run_id)
        .fetch_one(&mut *tx)
        .await?;

        // Always honor `/stop` on active/queued/waiting runs even if the run was previously resolved
        // and later reopened via operator reconciliation!
        match run_status.as_str() {
            "queued" | "waiting_confirmation" => {
                sqlx::query(
                    "UPDATE runs
                     SET status = 'cancelled',
                         completed_at = clock_timestamp(),
                         updated_at = clock_timestamp()
                     WHERE run_id = $1",
                )
                .bind(run_id)
                .execute(&mut *tx)
                .await?;
                sqlx::query(
                    "UPDATE requests
                     SET status = 'cancelled', updated_at = clock_timestamp()
                     WHERE request_id = $1 AND status IN ('queued', 'running', 'waiting_confirmation')",
                )
                .bind(&request_id)
                .execute(&mut *tx)
                .await?;
                sqlx::query(
                    "UPDATE run_signals
                     SET status = 'superseded_by_cancel', consumed_at = clock_timestamp()
                     WHERE run_id = $1 AND status = 'pending' AND signal_type = 'steer'",
                )
                .bind(run_id)
                .execute(&mut *tx)
                .await?;
            }
            "running" => {
                let already_pending: bool = sqlx::query_scalar(
                    "SELECT EXISTS (
                        SELECT 1 FROM run_signals
                        WHERE run_id = $1
                          AND signal_type = 'cancel'
                          AND status = 'pending'
                          AND sender_email = $2
                    )",
                )
                .bind(run_id)
                .bind(&user_email)
                .fetch_one(&mut *tx)
                .await?;
                if !already_pending {
                    sqlx::query(
                        "INSERT INTO run_signals (run_id, expected_run_id, signal_type, sender_email, payload)
                         VALUES ($1, $1, $2, $3, '{}'::jsonb)",
                    )
                    .bind(run_id)
                    .bind(SignalType::Cancel.as_str())
                    .bind(&user_email)
                    .execute(&mut *tx)
                    .await?;
                }

                sqlx::query("SELECT pg_notify($1, $2)")
                    .bind(CHANNEL_SIGNALS)
                    .bind(run_id.to_string())
                    .execute(&mut *tx)
                    .await?;
            }
            _ => {}
        }

        tx.commit().await?;
        self.get_compat_hermes_run(profile, compat_run_id).await
    }

    /// Acknowledges an interrupted / unknown execution (`POST /p/<profile>/v1/runs/<id>/resolve-unknown`).
    /// - Rejects with `DbError::NotFound` on missing or cross-profile run.
    /// - Rejects with `DbError::Conflict("admission_mismatch")` if `(admission_id, execution_generation)`
    ///   does not match the persisted admission.
    /// - Rejects with `DbError::Conflict("unknown_execution")` (HTTP 409) if the run still holds
    ///   an active unexpired worker lease!
    /// - Otherwise sweeps any stranded `dispatching` claims to `reconciliation_required`, settles
    ///   non-terminal runs cleanly, records `resolved_outcome` idempotently, and returns the exact
    ///   `AdmissionReceipt`.
    pub async fn resolve_compat_hermes_unknown(
        &self,
        profile: &str,
        compat_run_id: &str,
        admission_id: &str,
        execution_generation: i32,
    ) -> Result<CompatResolveReceipt, DbError> {
        let mut tx = self.pool.begin().await?;
        // Acquire row locks FIRST without evaluating `clock_timestamp()` in the same statement!
        let row = sqlx::query(
            "SELECT c.run_id, c.request_id, c.admission_id, c.execution_generation,
                    c.resolved_generation, c.resolved_lease_epoch, c.resolved_outcome,
                    r.status AS run_status, r.lease_epoch AS run_lease_epoch
             FROM compat_hermes_runs c
             JOIN runs r ON r.run_id = c.run_id
             WHERE c.profile = $1 AND c.compat_run_id = $2
             FOR UPDATE OF c, r",
        )
        .bind(profile)
        .bind(compat_run_id)
        .fetch_optional(&mut *tx)
        .await?
        .ok_or_else(|| DbError::NotFound(format!("compat run {compat_run_id}")))?;

        let db_admission: String = row.get("admission_id");
        let db_gen: i32 = row.get("execution_generation");
        let resolved_gen: Option<i32> = row.get("resolved_generation");
        let resolved_epoch: Option<i64> = row.get("resolved_lease_epoch");
        let resolved_outcome: Option<String> = row.get("resolved_outcome");
        let mut run_lease_epoch: i64 = row.get("run_lease_epoch");
        let (eff_gen, active_resolved) = effective_generation_and_resolution(
            db_gen,
            resolved_gen,
            resolved_epoch,
            resolved_outcome.as_deref(),
            run_lease_epoch,
        );
        if db_admission != admission_id || eff_gen != execution_generation {
            tx.commit().await?;
            return Err(DbError::Conflict("admission_mismatch".into()));
        }

        let run_id: Uuid = row.get("run_id");
        let request_id: String = row.get("request_id");
        let run_status: String = row.get("run_status");

        // Evaluate lease liveness strictly AFTER acquiring `FOR UPDATE OF c, r`.
        let lease_active: bool = sqlx::query_scalar(
            "SELECT (status = 'running' AND lease_expires_at IS NOT NULL AND lease_expires_at > clock_timestamp())
             FROM runs WHERE run_id = $1",
        )
        .bind(run_id)
        .fetch_one(&mut *tx)
        .await?;

        if lease_active || matches!(run_status.as_str(), "queued" | "waiting_confirmation") {
            // Detached/live worker has not expired yet, or run is actively queued/awaiting approval
            // (including runs reopened by operator reconciliation!) — never bypass!
            tx.commit().await?;
            return Err(DbError::Conflict("unknown_execution".into()));
        }

        if let Some(prev) = active_resolved {
            // Exact idempotent replay for an already-settled `(eff_gen, run_lease_epoch)`.
            tx.commit().await?;
            return Ok(CompatResolveReceipt {
                compat_run_id: compat_run_id.to_string(),
                admission_id: db_admission,
                execution_generation: eff_gen,
                outcome: prev.to_string(),
            });
        }

        let outcome = match run_status.as_str() {
            "completed" => "completed",
            "failed" => "failed",
            "cancelled" => "interrupted",
            _ => {
                // `running` (lease expired) or `reconciliation_required`:
                // Lease-less sweep of any stranded `dispatching` claims -> `reconciliation_required`
                // (touches ONLY `status` and `updated_at`, honoring `trg_effect_claims_guard`).
                sqlx::query(
                    "UPDATE effect_claims
                     SET status = 'reconciliation_required', updated_at = clock_timestamp()
                     WHERE run_id = $1 AND status = 'dispatching'",
                )
                .bind(run_id)
                .execute(&mut *tx)
                .await?;

                let has_reconciliation_claim: bool = sqlx::query_scalar(
                    "SELECT EXISTS (
                        SELECT 1 FROM effect_claims
                        WHERE run_id = $1 AND status = 'reconciliation_required'
                    )",
                )
                .bind(run_id)
                .fetch_one(&mut *tx)
                .await?;

                if run_status == "running" {
                    run_lease_epoch += 1;
                    if has_reconciliation_claim {
                        // Preserve `SPEC.md` §6.3 invariant: any run with an ambiguous/stranded
                        // claim MUST settle to `reconciliation_required` so operator reconciliation
                        // (`reconcile_claim_admin`) can resume or close it cleanly!
                        sqlx::query(
                            "UPDATE runs
                             SET status = 'reconciliation_required',
                                 lease_owner = NULL,
                                 lease_expires_at = NULL,
                                 lease_epoch = $2,
                                 completed_at = NULL,
                                 updated_at = clock_timestamp()
                             WHERE run_id = $1",
                        )
                        .bind(run_id)
                        .bind(run_lease_epoch)
                        .execute(&mut *tx)
                        .await?;

                        sqlx::query(
                            "UPDATE requests
                             SET status = 'reconciliation_required', updated_at = clock_timestamp()
                             WHERE request_id = $1 AND status IN ('queued', 'running')",
                        )
                        .bind(&request_id)
                        .execute(&mut *tx)
                        .await?;
                    } else {
                        sqlx::query(
                            "UPDATE runs
                             SET status = 'failed',
                                 lease_owner = NULL,
                                 lease_expires_at = NULL,
                                 lease_epoch = $2,
                                 error = COALESCE(error, '{\"code\":\"hermes_unknown_resolved\"}'::jsonb),
                                 completed_at = COALESCE(completed_at, clock_timestamp()),
                                 updated_at = clock_timestamp()
                             WHERE run_id = $1",
                        )
                        .bind(run_id)
                        .bind(run_lease_epoch)
                        .execute(&mut *tx)
                        .await?;

                        sqlx::query(
                            "UPDATE requests
                             SET status = 'failed', updated_at = clock_timestamp()
                             WHERE request_id = $1 AND status IN ('queued', 'running')",
                        )
                        .bind(&request_id)
                        .execute(&mut *tx)
                        .await?;
                    }
                }
                "interrupted"
            }
        };

        // Append strictly immutable per-generation audit record BEFORE updating latest pointer!
        sqlx::query(
            "INSERT INTO compat_hermes_resolutions (
                compat_run_id, admission_id, execution_generation, settled_lease_epoch, outcome
             ) VALUES ($1, $2, $3, $4, $5)",
        )
        .bind(compat_run_id)
        .bind(&db_admission)
        .bind(eff_gen)
        .bind(run_lease_epoch)
        .bind(outcome)
        .execute(&mut *tx)
        .await?;

        sqlx::query(
            "UPDATE compat_hermes_runs
             SET execution_generation = $2,
                 resolved_generation = $2,
                 resolved_lease_epoch = $3,
                 resolved_unknown_at = clock_timestamp(),
                 resolved_outcome = $4,
                 updated_at = clock_timestamp()
             WHERE compat_run_id = $1",
        )
        .bind(compat_run_id)
        .bind(eff_gen)
        .bind(run_lease_epoch)
        .bind(outcome)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(CompatResolveReceipt {
            compat_run_id: compat_run_id.to_string(),
            admission_id: db_admission,
            execution_generation: eff_gen,
            outcome: outcome.to_string(),
        })
    }

    /// Aggregates exact uncached/cache-read/cache-write/output counters for a Hermes `session_id`
    /// scoped strictly to `profile` (backing `/p/<profile>/api/sessions/<session_id>`).
    pub async fn get_compat_session_counters(
        &self,
        profile: &str,
        session_id: &str,
    ) -> Result<Option<CompatSessionCounters>, DbError> {
        let exists: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM compat_hermes_runs
                WHERE profile = $1 AND session_id = $2
            )",
        )
        .bind(profile)
        .bind(session_id)
        .fetch_one(&self.pool)
        .await?;
        if !exists {
            return Ok(None);
        }

        let row = sqlx::query(
            "SELECT COALESCE(SUM(COALESCE(u.uncached_input_tokens, 0)), 0)::BIGINT AS uncached_in,
                    COALESCE(SUM(COALESCE(u.cache_read_tokens, 0)), 0)::BIGINT AS cache_read,
                    COALESCE(SUM(COALESCE(u.cache_write_tokens, 0)), 0)::BIGINT AS cache_write,
                    COALESCE(SUM(COALESCE(u.output_tokens, 0)), 0)::BIGINT AS out_toks
             FROM ai_usage u
             WHERE u.usage_status <> 'unavailable'
               AND (
                   u.run_id IN (
                       SELECT run_id FROM compat_hermes_runs
                       WHERE profile = $1 AND session_id = $2
                   )
                   OR u.parent_run_id IN (
                       SELECT run_id FROM compat_hermes_runs
                       WHERE profile = $1 AND session_id = $2
                   )
               )",
        )
        .bind(profile)
        .bind(session_id)
        .fetch_one(&self.pool)
        .await?;

        let model: Option<String> = sqlx::query_scalar(
            "SELECT u.served_model
             FROM ai_usage u
             JOIN compat_hermes_runs c ON c.run_id = u.run_id
             WHERE c.profile = $1 AND c.session_id = $2
               AND u.call_kind = 'main' AND u.served_model <> ''
             ORDER BY u.created_at DESC, u.usage_id DESC
             LIMIT 1",
        )
        .bind(profile)
        .bind(session_id)
        .fetch_optional(&self.pool)
        .await?;

        Ok(Some(CompatSessionCounters {
            session_id: session_id.to_string(),
            input_tokens: row.get("uncached_in"),
            cache_read_tokens: row.get("cache_read"),
            cache_write_tokens: row.get("cache_write"),
            output_tokens: row.get("out_toks"),
            model: model.unwrap_or_default(),
        }))
    }

    /// Loads up to `limit` most recent sanitized primary transcript messages (`user` / `assistant`)
    /// for a Hermes `session_id` scoped strictly to `profile`. Returns `None` if no compat run
    /// exists for `(profile, session_id)`.
    pub async fn get_compat_session_messages(
        &self,
        profile: &str,
        session_id: &str,
        limit: i64,
    ) -> Result<Option<Vec<Value>>, DbError> {
        let conv_id: Option<Uuid> = sqlx::query_scalar(
            "SELECT r.conversation_id
             FROM compat_hermes_runs c
             JOIN runs r ON r.run_id = c.run_id
             WHERE c.profile = $1 AND c.session_id = $2
             ORDER BY c.created_at DESC
             LIMIT 1",
        )
        .bind(profile)
        .bind(session_id)
        .fetch_optional(&self.pool)
        .await?;

        let Some(conversation_id) = conv_id else {
            return Ok(None);
        };

        let clamped = limit.clamp(1, 200);
        let rows = sqlx::query(concat!(
            "SELECT seq, role, content, turn_index
             FROM (
                 SELECT seq, role, ",
            sql_strip_canonical_inline_images!(),
            " AS content, turn_index
                 FROM transcripts
                 WHERE conversation_id = $1
                   AND run_kind = 'primary'
                   AND role IN ('user', 'assistant')
                 ORDER BY seq DESC
                 LIMIT $2
             ) recent
             ORDER BY seq ASC"
        ))
        .bind(conversation_id)
        .bind(clamped)
        .fetch_all(&self.pool)
        .await?;

        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let messages = rows
            .into_iter()
            .filter_map(|r| {
                let role: String = r.get("role");
                let content: Value = r.get("content");
                let turn_index: i32 = r.get("turn_index");
                let visible = project_visible_message_content(&content, &secret_refs)?;
                Some(json!({
                    "role": role,
                    "content": visible,
                    "turn_index": turn_index,
                }))
            })
            .collect();

        Ok(Some(messages))
    }
}

/// Projects ONLY visible user/assistant text blocks for `/api/sessions/<id>/messages`, strictly
/// excluding opaque reasoning blobs (`opaque_reasoning`, `thinking`, `redacted_thinking`,
/// `encrypted_content`, `thought_signature`, `signature`) and redacting sensitive text & exact secrets.
fn project_visible_message_content(content: &Value, secret_refs: &[&str]) -> Option<Value> {
    match content {
        Value::String(s) => Some(Value::String(redact_sensitive_text_with_secrets(
            s,
            secret_refs,
        ))),
        Value::Array(blocks) => {
            let visible: Vec<Value> = blocks
                .iter()
                .filter_map(|b| {
                    let obj = b.as_object()?;
                    match obj.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            let text = obj.get("text").and_then(Value::as_str)?;
                            Some(json!({
                                "type": "text",
                                "text": redact_sensitive_text_with_secrets(text, secret_refs),
                            }))
                        }
                        Some("image") => {
                            let media_type = obj
                                .get("media_type")
                                .and_then(Value::as_str)
                                .unwrap_or("application/octet-stream");
                            let mut out = json!({
                                "type": "image",
                                "media_type": media_type,
                                "data_base64_omitted": true,
                            });
                            if let Some(sp) = obj.get("source_path").and_then(Value::as_str) {
                                out["source_path"] = Value::String(
                                    redact_sensitive_text_with_secrets(sp, secret_refs),
                                );
                            }
                            Some(out)
                        }
                        _ => None,
                    }
                })
                .collect();
            if visible.is_empty() {
                None
            } else {
                Some(Value::Array(visible))
            }
        }
        Value::Object(obj) => {
            if obj.get("type").and_then(Value::as_str) == Some("text") {
                obj.get("text")
                    .and_then(Value::as_str)
                    .map(|text| Value::String(redact_sensitive_text_with_secrets(text, secret_refs)))
            } else {
                None
            }
        }
        _ => None,
    }
}
