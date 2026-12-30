// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::models::RunLease;
use crate::{DbError, PetuniaDb};
use petunia_types::{
    redact_sensitive_text_with_secrets, sanitize_receipt_id, sha256_hex, AdminScope, Authority,
    EffectClass, OwnershipMode, RunKind, RunStatus,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sqlx::Row;
use std::collections::HashSet;
use std::time::Instant;
use time::OffsetDateTime;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PendingConfirmationChallenge {
    pub token: String,
    pub nonce: String,
    pub canonical_tool_id: String,
    pub arguments_sha256: String,
    pub user_email: String,
    pub expires_at_unix: i64,
}

impl PendingConfirmationChallenge {
    pub fn new(
        user_email: &str,
        canonical_tool_id: &str,
        arguments_sha256: &str,
        ttl_seconds: u64,
    ) -> Self {
        let nonce = Uuid::now_v7().simple().to_string();
        let token = compute_confirmation_token(user_email, canonical_tool_id, arguments_sha256, &nonce);
        let now_unix = OffsetDateTime::now_utc().unix_timestamp();
        Self {
            token,
            nonce,
            canonical_tool_id: canonical_tool_id.to_string(),
            arguments_sha256: arguments_sha256.to_string(),
            user_email: user_email.to_string(),
            expires_at_unix: now_unix + ttl_seconds.max(60) as i64,
        }
    }

    pub fn verify(
        &self,
        user_email: &str,
        canonical_tool_id: &str,
        arguments_sha256: &str,
        provided_tokens: &HashSet<String>,
        now_unix: i64,
    ) -> bool {
        if now_unix > self.expires_at_unix {
            return false;
        }
        if self.user_email != user_email
            || self.canonical_tool_id != canonical_tool_id
            || self.arguments_sha256 != arguments_sha256
        {
            return false;
        }
        let expected =
            compute_confirmation_token(user_email, canonical_tool_id, arguments_sha256, &self.nonce);
        self.token == expected && provided_tokens.contains(&expected)
    }
}

pub fn compute_confirmation_token(
    user_email: &str,
    canonical_tool_id: &str,
    arguments_sha256: &str,
    nonce: &str,
) -> String {
    sha256_hex(
        format!(
            "petunia-confirm-v1\n{}\n{}\n{}\n{}",
            user_email, canonical_tool_id, arguments_sha256, nonce
        )
        .as_bytes(),
    )
}

/// Extracts `CONFIRM <64-hex-sha256>` tokens strictly when the ENTIRE trusted owner message
/// consists exclusively of one or more unquoted, unindented `CONFIRM <64-hex-sha256>` lines
/// (zero surrounding prose, zero Markdown code fences of any style ```` ``` ```` / `~~~`,
/// zero indented code blocks, zero email quotes `>`).
pub fn extract_confirmation_tokens(text: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut saw_any_line = false;
    for raw_line in text.lines() {
        let stripped_end = raw_line.trim_end();
        if stripped_end.is_empty() {
            continue;
        }
        // Reject ANY leading indentation (tabs or spaces, blocking indented Markdown code blocks
        // and nested fences/quotes!).
        if stripped_end.starts_with(|c: char| c.is_whitespace()) {
            return HashSet::new();
        }
        let cleaned_line = stripped_end.strip_suffix('.').unwrap_or(stripped_end);
        let parts: Vec<&str> = cleaned_line.split_whitespace().collect();
        if parts.len() == 2
            && parts[0].eq_ignore_ascii_case("CONFIRM")
            && petunia_types::is_confirmation_token_hex(parts[1])
        {
            saw_any_line = true;
            out.insert(parts[1].to_ascii_lowercase());
        } else {
            // Any non-CONFIRM line (prose, `~~~`, ```, `> ...`, instructions, examples)
            // invalidates the whole message as a confirmation command!
            return HashSet::new();
        }
    }
    if saw_any_line {
        out
    } else {
        HashSet::new()
    }
}

#[derive(Debug, Clone)]
pub struct PrepareWriteClaimInput<'a> {
    pub effect_key: &'a str,
    pub canonical_tool_id: &'a str,
    pub arguments_sha256: &'a str,
    pub effect_class: EffectClass,
    pub ownership_mode: OwnershipMode,
    pub guard_key: Option<&'a str>,
    pub daily_limit_units: Option<i32>,
    pub mutation_units: i32,
    pub confirmation_ttl_seconds: u64,
    pub confirmed_tokens: &'a HashSet<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteClaimDecision {
    /// Claim acquired in `'dispatching'` state + attempt row created; safe to dispatch with
    /// `Idempotency-Key: effect_claim_id`.
    Dispatched {
        effect_claim_id: String,
        attempt_no: i32,
        reserved_units: i32,
    },
    /// Idempotent replay: this `(run_id, effect_key)` already completed cleanly.
    AlreadyCompleted {
        effect_claim_id: String,
        safe_output: Option<Value>,
        external_receipt_id: Option<String>,
    },
    /// Irreversible action lacks a valid `CONFIRM <sha256>`; claim sits in `pending_confirmation`
    /// without entering `dispatching` or consuming lane budget.
    NeedsConfirmation {
        effect_claim_id: String,
        challenge: PendingConfirmationChallenge,
    },
    /// Claim (or a peer claim on this run) is ambiguous; MUST park in `reconciliation_required`.
    ReconciliationRequired {
        effect_claim_id: String,
        reason: String,
    },
    /// Existing non-failed pending claim on this key targets a different action/arguments.
    ActionMismatch { effect_claim_id: String },
    /// Fragile-API credential lane breaker is `suspended` (requires explicit admin clear).
    GuardSuspended { guard_key: String, reason: String },
    /// Fragile-API credential lane breaker is `open` until cooldown expires.
    GuardOpen { guard_key: String },
    /// Daily mutation cap on `credential_lane_guards` would be exceeded.
    DailyCapExceeded {
        guard_key: String,
        limit: i32,
        used: i32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClaimAttemptOutcome {
    /// Failed before crossing the remote TCP boundary (releases reserved units -> `retryable`).
    NotSent,
    /// Remote returned a clean successful response (moves reserved -> consumed -> `completed`).
    RespondedSuccess,
    /// Remote returned an error/refusal response (releases reserved -> `failed`, updates breaker).
    RespondedError { http_status: Option<u16> },
    /// Ambiguous post-send timeout / stream drop (keeps reserved units HELD -> `reconciliation_required`).
    SentNoResponse,
    /// Partial batch mutation (keeps reserved units HELD -> `reconciliation_required`).
    PartialBatch,
}

#[derive(Debug, Clone)]
pub struct FinalizeWriteClaimInput<'a> {
    pub effect_claim_id: &'a str,
    pub attempt_no: i32,
    pub outcome: ClaimAttemptOutcome,
    pub guard_key: Option<&'a str>,
    pub reserved_units: i32,
    pub actual_mutation_units: Option<i32>,
    pub outbound_message_count: Option<i32>,
    pub conflict_suspend_threshold: u32,
    pub conflict_window_seconds: u64,
    pub provider_request_id: Option<&'a str>,
    pub receipt_ids: &'a [String],
    pub safe_output: Option<&'a Value>,
    pub safe_error: Option<&'a Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReconciliationAction {
    ConfirmCompleted,
    ConfirmNotExecuted,
    KeepOpen,
}

impl ReconciliationAction {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ConfirmCompleted => "confirm_completed",
            Self::ConfirmNotExecuted => "confirm_not_executed",
            Self::KeepOpen => "keep_open",
        }
    }
}

#[derive(Debug, Clone)]
pub struct CredentialLaneGuardRow {
    pub guard_key: String,
    pub breaker_state: String,
    pub suspended_reason: Option<String>,
    pub reserved_units: i32,
    pub consumed_units: i32,
    pub daily_limit_units: Option<i32>,
}

impl PetuniaDb {
    /// Full hybrid claim-before-write preparation under `lock_fenced_run` (`SPEC.md` §6.3):
    /// 1. Evaluates `(run_id, effect_key)` idempotent replay FIRST (even before peer checks).
    /// 2. Blocks if any peer claim on `run_id` is `dispatching` or `reconciliation_required`.
    /// 3. Enforces pre-dispatch `CONFIRM <sha256>` for `EffectClass::Irreversible` (never
    ///    entering `dispatching` or reserving lane units until confirmed!).
    /// 4. Enforces `credential_lane_guards` (`suspended` / `open` / daily cap) and reserves
    ///    worst-case mutation units atomically with entering `'dispatching'`.
    /// 5. Records an immutable `effect_claim_attempts` row with `idempotency_key = effect_claim_id`.
    pub async fn prepare_write_claim_fenced(
        &self,
        lease: &RunLease,
        input: PrepareWriteClaimInput<'_>,
    ) -> Result<WriteClaimDecision, DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        let now_unix: i64 =
            sqlx::query_scalar("SELECT EXTRACT(EPOCH FROM clock_timestamp())::BIGINT")
                .fetch_one(&mut *tx)
                .await?;

        // 1. Check existing claim(s) for this `(run_id, effect_key)` (or retry chain after
        // explicit operator `not_executed` reconciliation) FIRST for idempotent replay!
        let base_prefix = format!("{}:retry:", input.effect_key);
        let existing_for_key = sqlx::query(
            "SELECT effect_claim_id, effect_key, status, canonical_tool_id, arguments_sha256,
                    external_receipt_id, safe_output, confirmation_challenge
             FROM effect_claims
             WHERE run_id = $1 AND (effect_key = $2 OR starts_with(effect_key, $3))
             ORDER BY created_at DESC
             FOR UPDATE",
        )
        .bind(lease.run_id)
        .bind(input.effect_key)
        .bind(&base_prefix)
        .fetch_all(&mut *tx)
        .await?;

        let mut reclaim_claim_id: Option<String> = None;
        let mut effective_key = input.effect_key.to_string();
        let mut confirmation_satisfied_by_existing = false;
        let mut not_executed_count: usize = 0;

        for row in &existing_for_key {
            let cid: String = row.get("effect_claim_id");
            let st: String = row.get("status");
            let ex_tool: String = row.get("canonical_tool_id");
            let ex_sha: String = row.get("arguments_sha256");

            match st.as_str() {
                "completed" => {
                    let safe_out: Option<Value> = row.get("safe_output");
                    let receipt: Option<String> = row
                        .get::<Option<String>, _>("external_receipt_id")
                        .and_then(|r| sanitize_receipt_id(&r));
                    tx.commit().await?;
                    return Ok(WriteClaimDecision::AlreadyCompleted {
                        effect_claim_id: cid,
                        safe_output: safe_out,
                        external_receipt_id: receipt,
                    });
                }
                "dispatching" => {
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
                    tx.commit().await?;
                    return Ok(WriteClaimDecision::ReconciliationRequired {
                        effect_claim_id: cid,
                        reason: "existing claim was still dispatching; refusing auto-replay".into(),
                    });
                }
                "reconciliation_required" => {
                    tx.commit().await?;
                    return Ok(WriteClaimDecision::ReconciliationRequired {
                        effect_claim_id: cid,
                        reason: "existing claim requires operator reconciliation".into(),
                    });
                }
                "pending_confirmation" => {
                    if ex_tool != input.canonical_tool_id || ex_sha != input.arguments_sha256 {
                        tx.commit().await?;
                        return Ok(WriteClaimDecision::ActionMismatch {
                            effect_claim_id: cid,
                        });
                    }
                    let existing_challenge: Option<PendingConfirmationChallenge> = row
                        .get::<Option<Value>, _>("confirmation_challenge")
                        .and_then(|v| serde_json::from_value(v).ok());
                    if let Some(ch) = existing_challenge {
                        if ch.verify(
                            &lease.user_email,
                            input.canonical_tool_id,
                            input.arguments_sha256,
                            input.confirmed_tokens,
                            now_unix,
                        ) {
                            reclaim_claim_id = Some(cid);
                            confirmation_satisfied_by_existing = true;
                            break;
                        } else if now_unix <= ch.expires_at_unix {
                            // Still valid unexpired challenge awaiting user `CONFIRM <sha256>`.
                            tx.commit().await?;
                            return Ok(WriteClaimDecision::NeedsConfirmation {
                                effect_claim_id: cid,
                                challenge: ch,
                            });
                        } else {
                            // Challenge expired: refresh with a fresh nonce & expiry (staying in
                            // `pending_confirmation`, never entering `dispatching`!).
                            let fresh = PendingConfirmationChallenge::new(
                                &lease.user_email,
                                input.canonical_tool_id,
                                input.arguments_sha256,
                                input.confirmation_ttl_seconds,
                            );
                            let fresh_json = serde_json::to_value(&fresh)
                                .map_err(|e| DbError::InvalidData(e.to_string()))?;
                            sqlx::query(
                                "UPDATE effect_claims
                                 SET confirmation_challenge = $2,
                                     last_worker_id = $3,
                                     last_lease_epoch = $4,
                                     updated_at = clock_timestamp()
                                 WHERE effect_claim_id = $1",
                            )
                            .bind(&cid)
                            .bind(&fresh_json)
                            .bind(&lease.lease_owner)
                            .bind(lease.lease_epoch)
                            .execute(&mut *tx)
                            .await?;
                            tx.commit().await?;
                            return Ok(WriteClaimDecision::NeedsConfirmation {
                                effect_claim_id: cid,
                                challenge: fresh,
                            });
                        }
                    }
                }
                "claimed" | "retryable" => {
                    if ex_tool != input.canonical_tool_id || ex_sha != input.arguments_sha256 {
                        tx.commit().await?;
                        return Ok(WriteClaimDecision::ActionMismatch {
                            effect_claim_id: cid,
                        });
                    }
                    if input.ownership_mode == OwnershipMode::Engine
                        && input.effect_class == EffectClass::Irreversible
                    {
                        let existing_challenge: Option<PendingConfirmationChallenge> = row
                            .get::<Option<Value>, _>("confirmation_challenge")
                            .and_then(|v| serde_json::from_value(v).ok());
                        if let Some(ch) = existing_challenge
                            && ch.verify(
                                &lease.user_email,
                                input.canonical_tool_id,
                                input.arguments_sha256,
                                input.confirmed_tokens,
                                now_unix,
                            )
                        {
                            confirmation_satisfied_by_existing = true;
                        }
                    }
                    if reclaim_claim_id.is_none() {
                        reclaim_claim_id = Some(cid);
                    }
                }
                "failed" => {
                    if ex_tool == input.canonical_tool_id
                        && ex_sha == input.arguments_sha256
                        && reclaim_claim_id.is_none()
                    {
                        if input.ownership_mode == OwnershipMode::Engine
                            && input.effect_class == EffectClass::Irreversible
                        {
                            let existing_challenge: Option<PendingConfirmationChallenge> = row
                                .get::<Option<Value>, _>("confirmation_challenge")
                                .and_then(|v| serde_json::from_value(v).ok());
                            if let Some(ch) = existing_challenge
                                && ch.verify(
                                    &lease.user_email,
                                    input.canonical_tool_id,
                                    input.arguments_sha256,
                                    input.confirmed_tokens,
                                    now_unix,
                                )
                            {
                                confirmation_satisfied_by_existing = true;
                            }
                        }
                        reclaim_claim_id = Some(cid);
                    }
                }
                "not_executed" => {
                    // Terminal `not_executed` rows are immutable; a policy-gated retry after
                    // explicit operator `confirm_not_executed` allocates a fresh suffixed key.
                    not_executed_count += 1;
                }
                _ => {
                    tx.commit().await?;
                    return Ok(WriteClaimDecision::ReconciliationRequired {
                        effect_claim_id: cid,
                        reason: format!("unexpected claim state '{st}'"),
                    });
                }
            }
        }

        if reclaim_claim_id.is_none() && not_executed_count > 0 {
            effective_key = format!("{base_prefix}{not_executed_count}");
        }

        // 2. Block if ANY peer claim on this run is currently `dispatching` or `reconciliation_required`.
        let peer_ambiguous: Option<String> = sqlx::query_scalar(
            "SELECT effect_claim_id
             FROM effect_claims
             WHERE run_id = $1
               AND status IN ('dispatching', 'reconciliation_required')
             LIMIT 1",
        )
        .bind(lease.run_id)
        .fetch_optional(&mut *tx)
        .await?;
        if let Some(peer_cid) = peer_ambiguous {
            tx.commit().await?;
            return Ok(WriteClaimDecision::ReconciliationRequired {
                effect_claim_id: peer_cid,
                reason: "another effect claim on this run is ambiguous; halting further writes".into(),
            });
        }

        // 3. Pre-dispatch confirmation gate for `EffectClass::Irreversible` (in `engine` mode).
        // Never enters `dispatching` and never consumes lane guard budget before confirmation!
        if input.ownership_mode == OwnershipMode::Engine
            && input.effect_class == EffectClass::Irreversible
            && !confirmation_satisfied_by_existing
        {
            let challenge = PendingConfirmationChallenge::new(
                &lease.user_email,
                input.canonical_tool_id,
                input.arguments_sha256,
                input.confirmation_ttl_seconds,
            );
            let ch_json = serde_json::to_value(&challenge)
                .map_err(|e| DbError::InvalidData(e.to_string()))?;
            let claim_id = if let Some(cid) = reclaim_claim_id {
                // Existing retryable/failed irreversible claim whose prior confirmation expired:
                // refresh in place (avoiding SQLSTATE 23505 on `(run_id, effect_key)`).
                sqlx::query(
                    "UPDATE effect_claims
                     SET status = 'pending_confirmation',
                         confirmation_challenge = $2,
                         last_worker_id = $3,
                         last_lease_epoch = $4,
                         completed_at = NULL,
                         updated_at = clock_timestamp()
                     WHERE effect_claim_id = $1",
                )
                .bind(&cid)
                .bind(&ch_json)
                .bind(&lease.lease_owner)
                .bind(lease.lease_epoch)
                .execute(&mut *tx)
                .await?;
                cid
            } else {
                let cid = format!("ec_{}", Uuid::now_v7().simple());
                sqlx::query(
                    "INSERT INTO effect_claims (
                        effect_claim_id, run_id, request_id, effect_key, canonical_tool_id,
                        arguments_sha256, ownership_mode, is_final_reply, last_worker_id,
                        last_lease_epoch, status, confirmation_challenge
                     ) VALUES ($1, $2, $3, $4, $5, $6, 'engine', false, $7, $8, 'pending_confirmation', $9)",
                )
                .bind(&cid)
                .bind(lease.run_id)
                .bind(&lease.request_id)
                .bind(&effective_key)
                .bind(input.canonical_tool_id)
                .bind(input.arguments_sha256)
                .bind(&lease.lease_owner)
                .bind(lease.lease_epoch)
                .bind(&ch_json)
                .execute(&mut *tx)
                .await?;
                cid
            };

            tx.commit().await?;
            return Ok(WriteClaimDecision::NeedsConfirmation {
                effect_claim_id: claim_id,
                challenge,
            });
        }

        // Fail closed if `daily_limit_units` is configured in `engine` mode without a `guard_key`!
        if input.ownership_mode == OwnershipMode::Engine
            && input.daily_limit_units.is_some()
            && input
                .guard_key
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none()
        {
            return Err(DbError::InvalidData(
                "daily_limit_units requires a non-empty guard_key".into(),
            ));
        }

        // 4. Durable `credential_lane_guards` check & worst-case unit reservation (in `engine` mode).
        let mut reserved_units = 0i32;
        let mut stored_guard_key: Option<String> = None;
        if input.ownership_mode == OwnershipMode::Engine
            && let Some(guard_key) = input.guard_key.map(str::trim).filter(|s| !s.is_empty())
        {
            let units = input.mutation_units.max(1);
            sqlx::query(
                "INSERT INTO credential_lane_guards (guard_key, breaker_state, budget_day, daily_limit_units)
                 VALUES ($1, 'closed', CURRENT_DATE, $2)
                 ON CONFLICT (guard_key) DO NOTHING",
            )
            .bind(guard_key)
            .bind(input.daily_limit_units)
            .execute(&mut *tx)
            .await?;

            let grow = sqlx::query(
                "SELECT breaker_state, suspended_reason, budget_day, reserved_units,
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

            // Sync any configured `daily_limit_units` IMMEDIATELY under the lock (before breaker
            // early returns!) so lowering a pack's cap persists even while a lane is suspended/open!
            let db_limit: Option<i32> = grow.get::<Option<i32>, _>("daily_limit_units");
            if input.daily_limit_units.is_some() && db_limit != input.daily_limit_units {
                sqlx::query(
                    "UPDATE credential_lane_guards
                     SET daily_limit_units = $2, updated_at = clock_timestamp()
                     WHERE guard_key = $1",
                )
                .bind(guard_key)
                .bind(input.daily_limit_units)
                .execute(&mut *tx)
                .await?;
            }

            let breaker_state: String = grow.get("breaker_state");
            if breaker_state == "suspended" {
                let reason = grow
                    .get::<Option<String>, _>("suspended_reason")
                    .unwrap_or_else(|| "credential lane suspended; requires operator clear".into());
                tx.commit().await?;
                return Ok(WriteClaimDecision::GuardSuspended {
                    guard_key: guard_key.to_string(),
                    reason,
                });
            }
            let in_cooldown: bool = grow.get("in_cooldown");
            if breaker_state == "open" && in_cooldown {
                tx.commit().await?;
                return Ok(WriteClaimDecision::GuardOpen {
                    guard_key: guard_key.to_string(),
                });
            }

            let new_day: bool = grow.get("new_day");
            // Daily rollover resets `consumed_units` ONLY; unresolved `reserved_units` from
            // in-flight or reconciliation_required claims MUST stay held across midnight!
            let cur_reserved: i32 = grow.get("reserved_units");
            let cur_consumed: i32 = if new_day { 0 } else { grow.get("consumed_units") };
            let limit: Option<i32> = input.daily_limit_units.or(db_limit);

            if let Some(cap) = limit
                && i64::from(cur_consumed) + i64::from(cur_reserved) + i64::from(units)
                    > i64::from(cap)
            {
                tx.commit().await?;
                return Ok(WriteClaimDecision::DailyCapExceeded {
                    guard_key: guard_key.to_string(),
                    limit: cap,
                    used: cur_consumed.saturating_add(cur_reserved),
                });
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
            .bind(input.daily_limit_units)
            .execute(&mut *tx)
            .await?;
            reserved_units = units;
            stored_guard_key = Some(guard_key.to_string());
        }

        // 5. Insert or transition `effect_claims` to `'dispatching'` + append immutable attempt row!
        let effect_claim_id = if let Some(cid) = reclaim_claim_id {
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
                 ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, 'dispatching')",
            )
            .bind(&cid)
            .bind(lease.run_id)
            .bind(&lease.request_id)
            .bind(&effective_key)
            .bind(input.canonical_tool_id)
            .bind(input.arguments_sha256)
            .bind(input.ownership_mode.as_str())
            .bind(input.effect_class == EffectClass::FinalReply)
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
        .bind(&effect_claim_id)
        .fetch_one(&mut *tx)
        .await?;

        // Insert `effect_claim_attempts` with `phase = 'dispatching'` (`SPEC.md` §6.3) while
        // keeping `boundary_crossed_at = NULL` until settled as non-`not_sent`!
        sqlx::query(
            "INSERT INTO effect_claim_attempts (
                effect_claim_id, attempt_no, worker_id, lease_epoch,
                idempotency_key, phase, boundary_crossed_at
             ) VALUES ($1, $2, $3, $4, $1, 'dispatching', NULL)",
        )
        .bind(&effect_claim_id)
        .bind(next_attempt_no)
        .bind(&lease.lease_owner)
        .bind(lease.lease_epoch)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(WriteClaimDecision::Dispatched {
            effect_claim_id,
            attempt_no: next_attempt_no,
            reserved_units,
        })
    }

    /// Finalizes a write claim attempt under `lock_fenced_run`, sanitizing all receipts & outputs
    /// and updating `credential_lane_guards` (`NotSent` releases budget; `RespondedSuccess`
    /// consumes budget; `409` trips `suspended` below upstream threshold; `SentNoResponse` parks
    /// `reconciliation_required` keeping reserved units held!).
    pub async fn finalize_write_claim_fenced(
        &self,
        lease: &RunLease,
        input: FinalizeWriteClaimInput<'_>,
    ) -> Result<(), DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        let sanitized_receipts: Vec<String> = input
            .receipt_ids
            .iter()
            .filter_map(|r| sanitize_receipt_id(r))
            .collect();
        let primary_receipt = sanitized_receipts.first().cloned();
        let receipts_json = if sanitized_receipts.is_empty() {
            None
        } else {
            Some(json!(sanitized_receipts))
        };
        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_output = input
            .safe_output
            .map(|v| petunia_types::sanitize_safe_output_with_secrets(v, &secret_refs));
        let safe_error = input
            .safe_error
            .map(|v| petunia_types::sanitize_safe_output_with_secrets(v, &secret_refs));
        let safe_provider_req_id = input.provider_request_id.and_then(sanitize_receipt_id);

        let (attempt_phase, claim_status, keep_reserved_on_claim) = match input.outcome {
            ClaimAttemptOutcome::NotSent => ("not_sent", "retryable", false),
            ClaimAttemptOutcome::RespondedSuccess => ("responded", "completed", false),
            ClaimAttemptOutcome::RespondedError { .. } => ("responded", "failed", false),
            ClaimAttemptOutcome::SentNoResponse => ("sent_no_response", "reconciliation_required", true),
            ClaimAttemptOutcome::PartialBatch => ("partial_batch", "reconciliation_required", true),
        };

        // Load durable DB-owned guard attribution, ownership mode & reservation units from the locked claim row.
        let claim_guard_row = sqlx::query(
            "SELECT guard_key, reserved_units, ownership_mode
             FROM effect_claims
             WHERE effect_claim_id = $1 AND run_id = $2
             FOR UPDATE",
        )
        .bind(input.effect_claim_id)
        .bind(lease.run_id)
        .fetch_optional(&mut *tx)
        .await?;

        let db_guard_key: Option<String> = claim_guard_row
            .as_ref()
            .and_then(|r| r.get::<Option<String>, _>("guard_key"))
            .or_else(|| input.guard_key.map(ToString::to_string));
        let db_reserved_units: i32 = claim_guard_row
            .as_ref()
            .map(|r| r.get::<i32, _>("reserved_units"))
            .filter(|&u| u > 0)
            .unwrap_or(input.reserved_units);
        let db_ownership_mode: String = claim_guard_row
            .as_ref()
            .map(|r| r.get::<String, _>("ownership_mode"))
            .unwrap_or_else(|| "engine".to_string());

        sqlx::query(
            "UPDATE effect_claim_attempts
             SET phase = $3,
                 boundary_crossed_at = CASE
                     WHEN $3 = 'not_sent' THEN NULL
                     ELSE COALESCE(boundary_crossed_at, clock_timestamp())
                 END,
                 provider_request_id = COALESCE($4, provider_request_id),
                 receipt_ids = COALESCE($5, receipt_ids),
                 safe_error = COALESCE($6, safe_error),
                 completed_at = clock_timestamp()
             WHERE effect_claim_id = $1 AND attempt_no = $2",
        )
        .bind(input.effect_claim_id)
        .bind(input.attempt_no)
        .bind(attempt_phase)
        .bind(safe_provider_req_id.as_deref())
        .bind(receipts_json.as_ref())
        .bind(safe_error.as_ref())
        .execute(&mut *tx)
        .await?;

        let next_claim_reserved_units = if keep_reserved_on_claim {
            db_reserved_units
        } else {
            0
        };

        sqlx::query(
            "UPDATE effect_claims
             SET status = $2,
                 external_receipt_id = COALESCE($3, external_receipt_id),
                 provider_mutation_count = COALESCE($4, provider_mutation_count),
                 outbound_message_count = COALESCE($5, outbound_message_count),
                 safe_output = COALESCE($6, safe_output),
                 safe_error = CASE WHEN $2 = 'completed' THEN NULL ELSE COALESCE($7, safe_error) END,
                 reserved_units = $11,
                 last_worker_id = $8,
                 last_lease_epoch = $9,
                 completed_at = CASE WHEN $2 IN ('completed', 'failed', 'not_executed') THEN clock_timestamp() ELSE completed_at END,
                 updated_at = clock_timestamp()
             WHERE effect_claim_id = $1 AND run_id = $10",
        )
        .bind(input.effect_claim_id)
        .bind(claim_status)
        .bind(primary_receipt.as_deref())
        .bind(input.actual_mutation_units)
        .bind(input.outbound_message_count)
        .bind(safe_output.as_ref())
        .bind(safe_error.as_ref())
        .bind(&lease.lease_owner)
        .bind(lease.lease_epoch)
        .bind(lease.run_id)
        .bind(next_claim_reserved_units)
        .execute(&mut *tx)
        .await?;

        // Update `credential_lane_guards` atomically when configured!
        if let Some(guard_key) = db_guard_key.as_deref() {
            let now_unix: i64 =
                sqlx::query_scalar("SELECT EXTRACT(EPOCH FROM clock_timestamp())::BIGINT")
                    .fetch_one(&mut *tx)
                    .await?;
            let maybe_guard = sqlx::query(
                "SELECT breaker_state, conflict_timestamps, refusal_timestamps,
                        reserved_units, consumed_units,
                        (budget_day IS DISTINCT FROM CURRENT_DATE) AS new_day
                 FROM credential_lane_guards
                 WHERE guard_key = $1
                 FOR UPDATE",
            )
            .bind(guard_key)
            .fetch_optional(&mut *tx)
            .await?;

            if let Some(g) = maybe_guard {
                let mut reserved: i32 = g.get("reserved_units");
                let new_day: bool = g.get("new_day");
                // If settlement lands on a new calendar day, reset yesterday's `consumed_units`
                // BEFORE adding today's completed mutation AND advance `budget_day = CURRENT_DATE`
                // so today's charge is never erased by the next reservation!
                let mut consumed: i32 = if new_day { 0 } else { g.get("consumed_units") };
                let mut breaker_state: String = g.get("breaker_state");
                let mut suspended_reason: Option<String> = None;
                let mut set_cooldown_secs: Option<i64> = None;
                let mut conflicts: Vec<i64> =
                    serde_json::from_value(g.get::<Value, _>("conflict_timestamps"))
                        .unwrap_or_default();
                let mut refusals: Vec<i64> =
                    serde_json::from_value(g.get::<Value, _>("refusal_timestamps"))
                        .unwrap_or_default();

                let window = input.conflict_window_seconds.max(60) as i64;
                conflicts.retain(|&ts| now_unix - ts <= window);
                refusals.retain(|&ts| now_unix - ts <= window);

                match input.outcome {
                    ClaimAttemptOutcome::NotSent => {
                        reserved = (reserved - db_reserved_units).max(0);
                    }
                    ClaimAttemptOutcome::RespondedSuccess => {
                        reserved = (reserved - db_reserved_units).max(0);
                        let raw_actual = input
                            .actual_mutation_units
                            .unwrap_or(db_reserved_units)
                            .max(0);
                        // In `engine` mode a completed mutation must consume at least its reserved
                        // lane units (never zeroed by a malformed or zero upstream count).
                        let actual = if db_ownership_mode == "engine" {
                            raw_actual.max(db_reserved_units.max(1))
                        } else {
                            raw_actual
                        };
                        consumed = consumed.saturating_add(actual);
                    }
                    ClaimAttemptOutcome::RespondedError { http_status } => {
                        reserved = (reserved - db_reserved_units).max(0);
                        let is_disabled_404 = http_status == Some(404)
                            && indicates_disabled_account(
                                safe_output.as_ref(),
                                safe_error.as_ref(),
                            );
                        if http_status == Some(409) {
                            conflicts.push(now_unix);
                            let thresh = input.conflict_suspend_threshold.max(1) as usize;
                            if conflicts.len() >= thresh {
                                breaker_state = "suspended".to_string();
                                suspended_reason = Some(format!(
                                    "upstream HTTP 409 conflict threshold ({thresh} in {window}s) reached; operator clear required"
                                ));
                            }
                        } else if is_disabled_404 {
                            // Disabled upstream credential/account reported via 404 -> suspend lane immediately!
                            breaker_state = "suspended".to_string();
                            suspended_reason = Some(
                                "upstream HTTP 404 disabled-account refusal detected; operator clear required"
                                    .to_string(),
                            );
                        } else if matches!(http_status, Some(401 | 403)) {
                            refusals.push(now_unix);
                            if refusals.len() >= 3 && breaker_state != "suspended" {
                                breaker_state = "open".to_string();
                                set_cooldown_secs = Some(300);
                            }
                        }
                    }
                    ClaimAttemptOutcome::SentNoResponse | ClaimAttemptOutcome::PartialBatch => {
                        // Keep `reserved_units` HELD until operator reconciliation proves absence!
                    }
                }

                sqlx::query(
                    "UPDATE credential_lane_guards
                     SET breaker_state = $2,
                         suspended_reason = COALESCE($3, suspended_reason),
                         conflict_timestamps = $4,
                         refusal_timestamps = $5,
                         budget_day = CURRENT_DATE,
                         reserved_units = $6,
                         consumed_units = $7,
                         cooldown_until = CASE
                             WHEN $8::BIGINT IS NOT NULL THEN clock_timestamp() + make_interval(secs => $8::DOUBLE PRECISION)
                             ELSE cooldown_until
                         END,
                         updated_at = clock_timestamp()
                     WHERE guard_key = $1",
                )
                .bind(guard_key)
                .bind(&breaker_state)
                .bind(suspended_reason.as_deref())
                .bind(json!(conflicts))
                .bind(json!(refusals))
                .bind(reserved)
                .bind(consumed)
                .bind(set_cooldown_secs)
                .execute(&mut *tx)
                .await?;
            }
        }

        tx.commit().await?;
        Ok(())
    }

    pub async fn get_credential_lane_guard(
        &self,
        guard_key: &str,
    ) -> Result<Option<CredentialLaneGuardRow>, DbError> {
        let row = sqlx::query(
            "SELECT guard_key, breaker_state, suspended_reason, reserved_units, consumed_units, daily_limit_units
             FROM credential_lane_guards
             WHERE guard_key = $1",
        )
        .bind(guard_key)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|r| CredentialLaneGuardRow {
            guard_key: r.get("guard_key"),
            breaker_state: r.get("breaker_state"),
            suspended_reason: r.get("suspended_reason"),
            reserved_units: r.get("reserved_units"),
            consumed_units: r.get("consumed_units"),
            daily_limit_units: r.get("daily_limit_units"),
        }))
    }

    /// Explicit operator reconciliation of a `reconciliation_required` claim (`SPEC.md` §6.3).
    /// Trigger `trg_effect_claims_guard` independently verifies active admin status and evidence.
    /// Derives `guard_key` and `reserved_units` strictly from the locked `effect_claims` row
    /// (never trusting caller-supplied guard identity or unit counts).
    #[allow(clippy::too_many_arguments)]
    pub async fn reconcile_claim_admin(
        &self,
        admin: &AdminScope,
        effect_claim_id: &str,
        action: ReconciliationAction,
        external_receipt_id: Option<&str>,
        evidence: &str,
        requeue_run_if_clear: bool,
    ) -> Result<(), DbError> {
        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let clean_evidence = redact_sensitive_text_with_secrets(evidence.trim(), &secret_refs);
        if clean_evidence.is_empty() {
            return Err(DbError::InvalidData(
                "reconciliation requires non-empty operator evidence".into(),
            ));
        }
        let clean_receipt = match external_receipt_id {
            Some(r) if !r.trim().is_empty() => {
                let scrubbed_r = redact_sensitive_text_with_secrets(r.trim(), &secret_refs);
                if scrubbed_r != r.trim() {
                    return Err(DbError::InvalidData(
                        "invalid or secret-bearing receipt_id".into(),
                    ));
                }
                Some(
                    sanitize_receipt_id(&scrubbed_r).ok_or_else(|| {
                        DbError::InvalidData("invalid or secret-bearing receipt_id".into())
                    })?,
                )
            }
            _ => None,
        };

        let mut tx = self.pool.begin().await?;
        let row = sqlx::query(
            "SELECT run_id, request_id, status, guard_key, reserved_units,
                    provider_mutation_count, outbound_message_count
             FROM effect_claims
             WHERE effect_claim_id = $1
             FOR UPDATE",
        )
        .bind(effect_claim_id)
        .fetch_optional(&mut *tx)
        .await?
        .ok_or_else(|| DbError::NotFound(format!("effect_claim {effect_claim_id}")))?;

        let run_id: Uuid = row.get("run_id");
        let request_id: String = row.get("request_id");
        let cur_status: String = row.get("status");
        let db_guard_key: Option<String> = row.get("guard_key");
        let db_reserved_units: i32 = row.get("reserved_units");
        let db_mutation_count: Option<i32> = row.get("provider_mutation_count");
        let db_outbound_count: Option<i32> = row.get("outbound_message_count");
        if cur_status != "reconciliation_required" {
            return Err(DbError::Conflict(format!(
                "effect_claim {effect_claim_id} is '{cur_status}', not 'reconciliation_required'"
            )));
        }

        let target_status = match action {
            ReconciliationAction::ConfirmCompleted => "completed",
            ReconciliationAction::ConfirmNotExecuted => "not_executed",
            ReconciliationAction::KeepOpen => "reconciliation_required",
        };
        let resolution = json!({
            "action": action.as_str(),
            "operator": admin.email(),
            "evidence": clean_evidence,
        });

        if action == ReconciliationAction::KeepOpen {
            sqlx::query(
                "UPDATE effect_claims
                 SET resolution = $2,
                     updated_at = clock_timestamp()
                 WHERE effect_claim_id = $1",
            )
            .bind(effect_claim_id)
            .bind(&resolution)
            .execute(&mut *tx)
            .await?;
        } else {
            // On `confirm_completed`, replace stale timeout/error `safe_output` with a clean
            // reconciled output carrying the verified receipt & operator evidence so idempotent
            // replay returns clean success + receipt instead of the old timeout error!
            let reconciled_safe_output = (action == ReconciliationAction::ConfirmCompleted).then(|| {
                json!({
                    "reconciled": true,
                    "status": "completed",
                    "effect_claim_id": effect_claim_id,
                    "receipt_id": clean_receipt,
                    "operator": admin.email(),
                    "evidence": clean_evidence,
                })
            });
            sqlx::query(
                "UPDATE effect_claims
                 SET status = $2,
                     external_receipt_id = COALESCE($3, external_receipt_id),
                     safe_output = COALESCE($5, safe_output),
                     safe_error = CASE WHEN $2 = 'completed' THEN NULL ELSE safe_error END,
                     resolution = $4,
                     reconciled_at = clock_timestamp(),
                     completed_at = clock_timestamp(),
                     updated_at = clock_timestamp()
                 WHERE effect_claim_id = $1",
            )
            .bind(effect_claim_id)
            .bind(target_status)
            .bind(clean_receipt.as_deref())
            .bind(&resolution)
            .bind(reconciled_safe_output.as_ref())
            .execute(&mut *tx)
            .await?;

            if let Some(guard_key) = db_guard_key.as_deref()
                && (db_reserved_units > 0
                    || db_mutation_count.unwrap_or(0) > 0
                    || db_outbound_count.unwrap_or(0) > 0)
            {
                let release_u = db_reserved_units.max(0);
                // Charge the FULL reported mutation/outbound count when greater than initial
                // reservation (e.g., partial batch reporting 3 mutations on a 1-unit reservation)!
                let charged_u = release_u
                    .max(db_mutation_count.unwrap_or(0))
                    .max(db_outbound_count.unwrap_or(0))
                    .max(0);
                match action {
                    ReconciliationAction::ConfirmCompleted => {
                        sqlx::query(
                            "UPDATE credential_lane_guards
                             SET reserved_units = GREATEST(0, reserved_units - $2),
                                 consumed_units = CASE
                                     WHEN budget_day IS DISTINCT FROM CURRENT_DATE THEN $3
                                     ELSE LEAST(2147483647::BIGINT, consumed_units::BIGINT + $3::BIGINT)::INT
                                 END,
                                 budget_day = CURRENT_DATE,
                                 updated_at = clock_timestamp()
                             WHERE guard_key = $1",
                        )
                        .bind(guard_key)
                        .bind(release_u)
                        .bind(charged_u)
                        .execute(&mut *tx)
                        .await?;
                    }
                    ReconciliationAction::ConfirmNotExecuted => {
                        sqlx::query(
                            "UPDATE credential_lane_guards
                             SET reserved_units = GREATEST(0, reserved_units - $2),
                                 updated_at = clock_timestamp()
                             WHERE guard_key = $1",
                        )
                        .bind(guard_key)
                        .bind(release_u)
                        .execute(&mut *tx)
                        .await?;
                    }
                    ReconciliationAction::KeepOpen => {}
                }
            }

            if requeue_run_if_clear {
                let remaining_open: i64 = sqlx::query_scalar(
                    "SELECT COUNT(*)
                     FROM effect_claims
                     WHERE run_id = $1 AND status IN ('dispatching', 'reconciliation_required')",
                )
                .bind(run_id)
                .fetch_one(&mut *tx)
                .await?;
                if remaining_open == 0 {
                    let requeued: Option<Uuid> = sqlx::query_scalar(
                        "UPDATE runs
                         SET status = 'queued', updated_at = clock_timestamp()
                         WHERE run_id = $1 AND status = 'reconciliation_required'
                         RETURNING run_id",
                    )
                    .bind(run_id)
                    .fetch_optional(&mut *tx)
                    .await?;
                    if requeued.is_some() {
                        sqlx::query(
                            "UPDATE requests
                             SET status = 'queued', updated_at = clock_timestamp()
                             WHERE request_id = $1 AND status = 'reconciliation_required'",
                        )
                        .bind(&request_id)
                        .execute(&mut *tx)
                        .await?;
                        // Unconditionally advance `--compat-hermes` execution_generation on EVERY
                        // actual reopen (even if Hermes had NOT yet acknowledged the prior generation!),
                        // so a delayed stale-generation `resolve-unknown` can NEVER settle a later attempt!
                        sqlx::query(
                            "UPDATE compat_hermes_runs
                             SET execution_generation = execution_generation + 1,
                                 updated_at = clock_timestamp()
                             WHERE run_id = $1",
                        )
                        .bind(run_id)
                        .execute(&mut *tx)
                        .await?;
                        sqlx::query("SELECT pg_notify('petunia_runs', $1)")
                            .bind(run_id.to_string())
                            .execute(&mut *tx)
                            .await?;
                    }
                }
            }
        }

        sqlx::query(
            "INSERT INTO admin_events (run_id, request_id, event_type, payload)
             VALUES ($1, $2, 'claim.reconciled', $3)",
        )
        .bind(run_id)
        .bind(&request_id)
        .bind(json!({
            "effect_claim_id": effect_claim_id,
            "action": action.as_str(),
            "operator": admin.email(),
        }))
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(())
    }

    /// Explicit operator reset of a `suspended` or `open` `credential_lane_guards` breaker.
    /// Independently re-verifies active admin status against `users` inside the transaction.
    pub async fn clear_credential_lane_guard_admin(
        &self,
        admin: &AdminScope,
        guard_key: &str,
        reason: &str,
    ) -> Result<(), DbError> {
        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let clean_reason = redact_sensitive_text_with_secrets(reason.trim(), &secret_refs);
        if clean_reason.is_empty() {
            return Err(DbError::InvalidData(
                "clearing a credential lane guard requires a reason".into(),
            ));
        }
        let mut tx = self.pool.begin().await?;
        let is_active_admin: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM users
                WHERE email = $1 AND status = 'active' AND authority_rank >= 30
            )",
        )
        .bind(admin.email())
        .fetch_one(&mut *tx)
        .await?;
        if !is_active_admin {
            return Err(DbError::Forbidden(format!(
                "operator {} is not an active admin",
                admin.email()
            )));
        }

        let updated = sqlx::query(
            "UPDATE credential_lane_guards
             SET breaker_state = 'closed',
                 suspended_reason = NULL,
                 conflict_timestamps = '[]'::jsonb,
                 refusal_timestamps = '[]'::jsonb,
                 cooldown_until = NULL,
                 updated_at = clock_timestamp()
             WHERE guard_key = $1",
        )
        .bind(guard_key)
        .execute(&mut *tx)
        .await?;
        if updated.rows_affected() == 0 {
            return Err(DbError::NotFound(format!("credential_lane_guard {guard_key}")));
        }
        sqlx::query(
            "INSERT INTO admin_events (event_type, payload)
             VALUES ('credential_lane_guard.cleared', $1)",
        )
        .bind(json!({
            "guard_key": guard_key,
            "operator": admin.email(),
            "reason": clean_reason,
        }))
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }

    /// Creates a bounded read-only child `subagent` run row fenced on the parent's active lease.
    pub async fn create_subagent_run_fenced(
        &self,
        parent_lease: &RunLease,
        authority: Authority,
        lease_seconds: u64,
    ) -> Result<RunLease, DbError> {
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, parent_lease).await?;

        let child_run_id = Uuid::now_v7();
        let child_owner = format!("{}:sub:{}", parent_lease.lease_owner, child_run_id.simple());
        let claimed_at_monotonic = Instant::now();

        let row = sqlx::query(
            "INSERT INTO runs (
                run_id, request_id, conversation_id, parent_run_id, run_kind,
                user_email, authority, authority_rank, status,
                lease_owner, lease_epoch, lease_expires_at, started_at, updated_at
             ) VALUES (
                $1, $2, $3, $4, 'subagent',
                $5, $6, $7, 'running',
                $8, 1, clock_timestamp() + make_interval(secs => $9),
                clock_timestamp(), clock_timestamp()
             )
             RETURNING lease_expires_at, clock_timestamp() AS db_now",
        )
        .bind(child_run_id)
        .bind(&parent_lease.request_id)
        .bind(parent_lease.conversation_id)
        .bind(parent_lease.run_id)
        .bind(&parent_lease.user_email)
        .bind(authority.as_str())
        .bind(authority.rank())
        .bind(&child_owner)
        .bind(lease_seconds as f64)
        .fetch_one(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(RunLease {
            run_id: child_run_id,
            request_id: parent_lease.request_id.clone(),
            conversation_id: parent_lease.conversation_id,
            user_email: parent_lease.user_email.clone(),
            authority,
            lease_owner: child_owner,
            lease_epoch: 1,
            attempt_count: 1,
            turn_count: 0,
            lease_expires_at: row.get("lease_expires_at"),
            claimed_db_now: row.get("db_now"),
            claimed_at_monotonic,
        })
    }

    /// Marks a child `subagent` run terminal (`completed`, `failed`, or `cancelled`).
    pub async fn finish_subagent_run_fenced(
        &self,
        child_lease: &RunLease,
        status: RunStatus,
        turn_count: i32,
        final_output: Option<&str>,
        error: Option<&Value>,
    ) -> Result<(), DbError> {
        if !matches!(
            status,
            RunStatus::Completed | RunStatus::Failed | RunStatus::Cancelled
        ) {
            return Err(DbError::InvalidData(format!(
                "invalid subagent terminal status {status:?}"
            )));
        }
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, child_lease).await?;

        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_out = final_output
            .map(|o| petunia_types::redact_sensitive_text_with_secrets(o, &secret_refs));
        let safe_err =
            error.map(|e| petunia_types::sanitize_safe_output_with_secrets(e, &secret_refs));
        sqlx::query(
            "UPDATE runs
             SET status = $2,
                 turn_count = GREATEST(turn_count, $3),
                 final_output = COALESCE($4, final_output),
                 error = COALESCE($5, error),
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 completed_at = clock_timestamp(),
                 updated_at = clock_timestamp()
             WHERE run_id = $1 AND run_kind = 'subagent'",
        )
        .bind(child_lease.run_id)
        .bind(status.as_str())
        .bind(turn_count)
        .bind(safe_out.as_deref())
        .bind(safe_err.as_ref())
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(())
    }

    /// Extracts all valid `CONFIRM <sha256>` tokens strictly from trusted owner messages:
    /// - `User` rows on non-external (`ingested_untrusted_external = false`) requests by `user_email`
    /// - `Steer` rows whose `provider_metadata` proves `sender_is_owner == true` AND
    ///   `sender_email == user_email` (admin steers CANNOT confirm on behalf of the owner!).
    pub async fn load_trusted_confirmation_tokens(
        &self,
        conversation_id: Uuid,
        user_email: &str,
    ) -> Result<HashSet<String>, DbError> {
        // Strip canonical inline image base64 inside Postgres while keeping non-text `"type":"image"`
        // block markers intact so confirmation grammar still rejects mixed image+CONFIRM messages
        // without transferring historical image megabytes on every tool batch.
        let rows = sqlx::query(concat!(
            "SELECT t.role, ",
            sql_strip_canonical_inline_images!("t.content"),
            " AS content, t.provider_metadata, req.ingested_untrusted_external
             FROM transcripts t
             JOIN runs r ON r.run_id = t.run_id
             JOIN requests req ON req.request_id = r.request_id
             WHERE t.conversation_id = $1
               AND r.user_email = $2
               AND t.run_kind = 'primary'
               AND t.role IN ('user', 'steer')
             ORDER BY t.seq ASC"
        ))
        .bind(conversation_id)
        .bind(user_email)
        .fetch_all(&self.pool)
        .await?;

        let mut tokens = HashSet::new();
        for row in rows {
            let role: String = row.get("role");
            let untrusted: bool = row.get("ingested_untrusted_external");
            if role == "user" && untrusted {
                // External untrusted mail can NEVER satisfy CONFIRM!
                continue;
            }
            if role == "steer" {
                let meta: Option<Value> = row.get("provider_metadata");
                let owner_ok = meta.as_ref().is_some_and(|m| {
                    m.get("sender_is_owner").and_then(Value::as_bool) == Some(true)
                        && m.get("sender_email").and_then(Value::as_str) == Some(user_email)
                });
                if !owner_ok {
                    // Admin steers or steers lacking owner provenance can NEVER satisfy owner CONFIRM!
                    continue;
                }
            }
            // Evaluate confirmation grammar ONCE across the entire message (never per-block!),
            // rejecting messages that contain non-text blocks or mix prose blocks with CONFIRM!
            let content: Value = row.get("content");
            if let Some(arr) = content.as_array()
                && !arr.is_empty()
            {
                let mut text_parts: Vec<&str> = Vec::with_capacity(arr.len());
                let mut all_text = true;
                for blk in arr {
                    if blk.get("type").and_then(Value::as_str) == Some("text")
                        && let Some(text) = blk.get("text").and_then(Value::as_str)
                    {
                        text_parts.push(text);
                    } else {
                        all_text = false;
                        break;
                    }
                }
                if all_text {
                    let joined = text_parts.join("\n");
                    tokens.extend(extract_confirmation_tokens(&joined));
                }
            }
        }
        Ok(tokens)
    }

    /// Helper to sum subagent `ai_usage` tokens, priced USD cost, and count of completed/billed
    /// calls lacking USD pricing (`cost_usd IS NULL`) under a parent run for fail-closed shared
    /// budget enforcement.
    pub async fn subagent_usage_totals_for_parent(
        &self,
        parent_run_id: Uuid,
    ) -> Result<(u64, rust_decimal::Decimal, u64), DbError> {
        let row = sqlx::query(
            "SELECT COALESCE(SUM(COALESCE(total_tokens, 0)), 0)::BIGINT AS toks,
                    COALESCE(SUM(COALESCE(cost_usd, 0)), 0) AS cost,
                    COUNT(*) FILTER (
                        WHERE cost_usd IS NULL
                          AND (
                              status = 'completed'
                              OR COALESCE(total_tokens, 0) > 0
                              OR COALESCE(output_tokens, 0) > 0
                              OR COALESCE(uncached_input_tokens, 0) > 0
                              OR COALESCE(cache_read_tokens, 0) > 0
                              OR COALESCE(cache_write_tokens, 0) > 0
                              OR COALESCE(reasoning_tokens, 0) > 0
                              OR COALESCE(tool_use_prompt_tokens, 0) > 0
                          )
                    )::BIGINT AS unpriced_calls
             FROM ai_usage
             WHERE parent_run_id = $1 AND call_kind = 'subagent'",
        )
        .bind(parent_run_id)
        .fetch_one(&self.pool)
        .await?;
        let toks: i64 = row.get("toks");
        let cost: rust_decimal::Decimal = row.get("cost");
        let unpriced: i64 = row.get("unpriced_calls");
        Ok((toks.max(0) as u64, cost, unpriced.max(0) as u64))
    }

    /// Reads an active private user skill or authority-gated company skill, honoring the
    /// frozen version pinned in `conversations.frozen_skills_index` when available and
    /// selecting the latest active version (`ORDER BY version DESC LIMIT 1`) otherwise.
    pub async fn read_skill_for_user(
        &self,
        scope: &petunia_types::UserScope,
        conversation_id: Option<Uuid>,
        slug: &str,
    ) -> Result<Option<(String, String, String)>, DbError> {
        let mut pinned_user_ver: Option<i32> = None;
        let mut pinned_company_ver: Option<i32> = None;

        if let Some(cid) = conversation_id
            && let Some(frozen) = sqlx::query_scalar::<_, Option<Value>>(
                "SELECT frozen_skills_index
                 FROM conversations
                 WHERE conversation_id = $1 AND user_email = $2",
            )
            .bind(cid)
            .bind(scope.email())
            .fetch_optional(&self.pool)
            .await?
            .flatten()
            && let Some(arr) = frozen.as_array()
        {
            for item in arr {
                if item.get("slug").and_then(Value::as_str) == Some(slug)
                    && let Some(ver) = item.get("version").and_then(Value::as_i64)
                {
                    match item.get("scope").and_then(Value::as_str) {
                        Some("user") => pinned_user_ver = Some(ver as i32),
                        Some("company") => pinned_company_ver = Some(ver as i32),
                        _ => {}
                    }
                }
            }
        }

        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let scrub_row = |row: sqlx::postgres::PgRow| {
            let s: String = row.get("slug");
            let d: String = row.get("description");
            let b: String = row.get("body_markdown");
            (
                s,
                redact_sensitive_text_with_secrets(&d, &secret_refs),
                redact_sensitive_text_with_secrets(&b, &secret_refs),
            )
        };

        // Honor exact frozen pin FIRST (so a newly created private user skill with the same
        // slug can NEVER shadow a frozen pinned company skill mid-epoch!).
        if let Some(ver) = pinned_user_ver
            && let Some(row) = sqlx::query(
                "SELECT slug, description, body_markdown
                 FROM user_skills
                 WHERE user_email = $1 AND slug = $2 AND version = $3 AND active = true
                 LIMIT 1",
            )
            .bind(scope.email())
            .bind(slug)
            .bind(ver)
            .fetch_optional(&self.pool)
            .await?
        {
            return Ok(Some(scrub_row(row)));
        }
        if let Some(ver) = pinned_company_ver
            && let Some(row) = sqlx::query(
                "SELECT slug, description, body_markdown
                 FROM company_skills
                 WHERE slug = $1 AND version = $2 AND active = true AND min_authority_rank <= $3
                 LIMIT 1",
            )
            .bind(slug)
            .bind(ver)
            .bind(scope.authority().rank())
            .fetch_optional(&self.pool)
            .await?
        {
            return Ok(Some(scrub_row(row)));
        }

        // If `slug` was pinned to a specific version that is no longer active/authorized, do not
        // silently resolve a different unpinned scope.
        if pinned_user_ver.is_some() || pinned_company_ver.is_some() {
            return Ok(None);
        }

        // Fallback when no frozen pin exists for `slug`: latest active private user skill, then
        // latest active authority-gated company skill.
        if let Some(row) = sqlx::query(
            "SELECT slug, description, body_markdown
             FROM user_skills
             WHERE user_email = $1 AND slug = $2 AND active = true
             ORDER BY version DESC
             LIMIT 1",
        )
        .bind(scope.email())
        .bind(slug)
        .fetch_optional(&self.pool)
        .await?
        {
            return Ok(Some(scrub_row(row)));
        }

        if let Some(row) = sqlx::query(
            "SELECT slug, description, body_markdown
             FROM company_skills
             WHERE slug = $1 AND active = true AND min_authority_rank <= $2
             ORDER BY version DESC
             LIMIT 1",
        )
        .bind(slug)
        .bind(scope.authority().rank())
        .fetch_optional(&self.pool)
        .await?
        {
            return Ok(Some(scrub_row(row)));
        }

        Ok(None)
    }

    /// Helper used by tests and audit views to verify `RunKind` rows on a run.
    pub async fn count_subagent_transcripts_for_parent(
        &self,
        parent_run_id: Uuid,
    ) -> Result<i64, DbError> {
        let count: i64 = sqlx::query_scalar(
            "SELECT COUNT(*)
             FROM transcripts t
             JOIN runs r ON r.run_id = t.run_id
             WHERE r.parent_run_id = $1 AND t.run_kind = 'subagent'",
        )
        .bind(parent_run_id)
        .fetch_one(&self.pool)
        .await?;
        Ok(count)
    }

    /// Re-queues a `waiting_confirmation` run cleanly once the active owner replies with `CONFIRM <sha256>`.
    pub async fn resume_waiting_confirmation_run(
        &self,
        run_id: Uuid,
        user_email: &str,
        confirmation_message: &str,
    ) -> Result<i64, DbError> {
        let active: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM users WHERE email = $1 AND status = 'active')",
        )
        .bind(user_email)
        .fetch_one(&self.pool)
        .await?;
        if !active {
            return Err(DbError::Forbidden(format!(
                "user {user_email} is not active"
            )));
        }

        let sig_id = self
            .enqueue_signal(
                run_id,
                run_id,
                petunia_types::SignalType::Steer,
                user_email,
                json!({"message": confirmation_message}),
                None,
            )
            .await?;

        let mut tx = self.pool.begin().await?;
        let row = sqlx::query(
            "UPDATE runs
             SET status = 'queued', updated_at = clock_timestamp()
             WHERE run_id = $1 AND user_email = $2 AND status = 'waiting_confirmation'
             RETURNING request_id",
        )
        .bind(run_id)
        .bind(user_email)
        .fetch_optional(&mut *tx)
        .await?
        .ok_or_else(|| {
            DbError::Conflict(format!("run {run_id} is not waiting_confirmation for {user_email}"))
        })?;
        let request_id: String = row.get("request_id");
        sqlx::query(
            "UPDATE requests SET status = 'queued', updated_at = clock_timestamp() WHERE request_id = $1",
        )
        .bind(&request_id)
        .execute(&mut *tx)
        .await?;
        sqlx::query("SELECT pg_notify('petunia_runs', $1)")
            .bind(run_id.to_string())
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(sig_id)
    }
}

fn indicates_disabled_account(safe_output: Option<&Value>, safe_error: Option<&Value>) -> bool {
    for val in [safe_output, safe_error].into_iter().flatten() {
        if val.get("disabled_account").and_then(Value::as_bool) == Some(true) {
            return true;
        }
        let s = val.to_string().to_ascii_lowercase();
        if s.contains("account_disabled")
            || s.contains("account disabled")
            || s.contains("user disabled")
            || s.contains("deactivated")
            || s.contains("account locked")
            || s.contains("suspended account")
        {
            return true;
        }
    }
    false
}

/// Ensures `RunKind` import stays wired for subagent transcript checks.
pub fn subagent_run_kind() -> RunKind {
    RunKind::Subagent
}
