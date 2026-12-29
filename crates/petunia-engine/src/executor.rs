// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::compaction::{build_canonical_messages, maybe_compact_window, CompactionOutcome};
use crate::prefix::assemble_or_load_prefix;
use crate::subagent::BUILTIN_SHELL_EXEC;
use crate::tools::{
    project_and_cap_tool_output, scrub_call_id, BrokerEnvelopeVerdict, ToolCallOutcome,
    ToolCallRequest, ToolExecutionContext, ToolExecutor,
};
use crate::EngineError;
use petunia_db::transcripts::ToolCallAuditRecord;
use petunia_db::{
    CancelRunOutcome, ClaimAttemptOutcome, DbError, DrainReleaseOutcome, FinalReplyGuardPolicy,
    FinalReplyReservation, FinalizeWriteClaimInput, PetuniaDb, RecordUsageInput, RunLease,
    SteerConsumeOutcome,
};
use petunia_mcp::strip_locked_arguments_from_value;
use petunia_providers::{collect_turn_stream_bounded, ProviderError, ProviderRegistry, TurnRequest};
use petunia_types::{
    canonical_json_sha256, collect_locked_secret_values, normalize_bearer_secret,
    redact_sensitive_text_with_secrets, sanitize_safe_output_with_secrets,
    scrub_exact_secrets_in_json, sha256_hex, Authority, CallKind, CallOutcomeStatus, ContentBlock,
    EffectClass, ModelSpec, NormalizedUsage, OwnershipMode, PetuniaConfig, RequestStatus, RunKind,
    RunStatus, SignalType, TranscriptRole, UserScope, UserStatus,
};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Notify, Semaphore};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

/// RAII guard that unconditionally cancels a `CancellationToken` when dropped—even during a panic unwind.
struct CancelOnDrop(CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Scoped per-turn abort token that cancels immediately when `lease_cancel`, `shutdown`, or
/// an authorized live `cancel_wakeup` fires, and cleanly stops its watcher task on drop.
struct ScopedTurnAbort {
    token: CancellationToken,
    _watcher_stop: CancelOnDrop,
}

impl ScopedTurnAbort {
    fn new(
        db: PetuniaDb,
        run_id: uuid::Uuid,
        lease_cancel: &CancellationToken,
        shutdown: &CancellationToken,
        cancel_wakeup: Option<Arc<Notify>>,
    ) -> Self {
        let token = CancellationToken::new();
        let watcher_stop = CancellationToken::new();
        if lease_cancel.is_cancelled() || shutdown.is_cancelled() {
            token.cancel();
            return Self {
                token,
                _watcher_stop: CancelOnDrop(watcher_stop),
            };
        }

        let lease_c = lease_cancel.clone();
        let sd_c = shutdown.clone();
        let tok_c = token.clone();
        let stop_c = watcher_stop.clone();

        tokio::spawn(async move {
            if let Some(notify) = cancel_wakeup {
                loop {
                    // Register the Notify waiter BEFORE querying Postgres so a cancel
                    // notification arriving before or during the DB query can NEVER be missed!
                    let notified = notify.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();

                    // Race the DB check against stop/lease/shutdown so slow DB queries can NEVER
                    // delay shutdown or lease-loss propagation!
                    let check_res = tokio::select! {
                        biased;
                        _ = stop_c.cancelled() => return,
                        _ = lease_c.cancelled() => {
                            tok_c.cancel();
                            return;
                        }
                        _ = sd_c.cancelled() => {
                            tok_c.cancel();
                            return;
                        }
                        res = db.has_authorized_pending_cancel_signal(run_id) => res,
                    };

                    let retry_after_err = match check_res {
                        Ok(true) => {
                            tok_c.cancel();
                            return;
                        }
                        Ok(false) => false,
                        Err(e) => {
                            warn!(run_id = %run_id, error = %e, "transient DB error checking live cancel; retrying shortly");
                            true
                        }
                    };

                    if retry_after_err {
                        tokio::select! {
                            biased;
                            _ = stop_c.cancelled() => return,
                            _ = lease_c.cancelled() => {
                                tok_c.cancel();
                                return;
                            }
                            _ = sd_c.cancelled() => {
                                tok_c.cancel();
                                return;
                            }
                            _ = notified => {}
                            _ = tokio::time::sleep(Duration::from_millis(500)) => {}
                        }
                    } else {
                        tokio::select! {
                            biased;
                            _ = stop_c.cancelled() => return,
                            _ = lease_c.cancelled() => {
                                tok_c.cancel();
                                return;
                            }
                            _ = sd_c.cancelled() => {
                                tok_c.cancel();
                                return;
                            }
                            _ = notified => {
                                // Re-check Postgres immediately at the top of the loop.
                            }
                        }
                    }
                }
            } else {
                tokio::select! {
                    biased;
                    _ = stop_c.cancelled() => {}
                    _ = lease_c.cancelled() => {
                        tok_c.cancel();
                    }
                    _ = sd_c.cancelled() => {
                        tok_c.cancel();
                    }
                }
            }
        });

        Self {
            token,
            _watcher_stop: CancelOnDrop(watcher_stop),
        }
    }

    fn token(&self) -> CancellationToken {
        self.token.clone()
    }
}

pub struct RunExecutor {
    pub db: PetuniaDb,
    pub config: Arc<PetuniaConfig>,
    pub providers: Arc<ProviderRegistry>,
    pub tools: Arc<dyn ToolExecutor>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutionOutcome {
    Completed,
    Cancelled,
    ReconciliationRequired,
    WaitingConfirmation,
    Failed(String),
    DrainedForShutdown,
    LeaseLost,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SignalDrainResult {
    Continue { applied_steers: usize },
    CancelAuthorized,
    LeaseLost,
}

impl RunExecutor {
    pub fn new(
        db: PetuniaDb,
        config: Arc<PetuniaConfig>,
        providers: Arc<ProviderRegistry>,
        tools: Arc<dyn ToolExecutor>,
    ) -> Self {
        petunia_types::install_safe_panic_hook();
        let env_secrets: Vec<String> = config
            .mcp_packs
            .iter()
            .filter_map(|p| p.bearer_token_env.as_deref())
            .filter_map(|env_name| std::env::var(env_name).ok())
            .filter_map(|raw| normalize_bearer_secret(&raw))
            .collect();
        db.register_redaction_secrets(env_secrets);
        Self {
            db,
            config,
            providers,
            tools,
        }
    }

    /// Executes one claimed primary run through all 5 safe step boundaries (`SPEC.md` §6.2),
    /// with an independent RAII-guarded lease-heartbeat task enforcing a DB-anchored monotonic
    /// safety deadline.
    pub async fn execute_claimed_run(
        &self,
        lease: RunLease,
        cancel_wakeup: Arc<Notify>,
        shutdown_token: CancellationToken,
    ) -> Result<ExecutionOutcome, EngineError> {
        let lease_cancel = CancellationToken::new();
        let heartbeat_stop = CancellationToken::new();
        // RAII guard ensures a panic inside `run_loop` ALWAYS stops the heartbeat task immediately!
        let _hb_drop_guard = CancelOnDrop(heartbeat_stop.clone());

        let hb_handle = {
            let db = self.db.clone();
            let lease_clone = lease.clone();
            let hb_interval = Duration::from_secs(self.config.worker.heartbeat_seconds);
            let lease_secs = self.config.worker.lease_seconds;
            let safety_margin = Duration::from_secs((lease_secs / 6).clamp(1, 10));
            // Anchor the initial local deadline directly to the DB-granted TTL from claim time
            // (`claimed_at_monotonic`), accounting for any delay between claim and executor start!
            let granted_db_ttl = (lease_clone.lease_expires_at - lease_clone.claimed_db_now)
                .max(time::Duration::ZERO)
                .unsigned_abs();
            let initial_safe_ttl = granted_db_ttl.saturating_sub(safety_margin);
            let initial_deadline = lease_clone.claimed_at_monotonic + initial_safe_ttl;
            let lease_cancel = lease_cancel.clone();
            let hb_stop = heartbeat_stop.clone();

            tokio::spawn(async move {
                let mut local_deadline = initial_deadline;
                if Instant::now() >= local_deadline {
                    warn!(run_id = %lease_clone.run_id, "claim-to-start delay exceeded safe lease window; self-aborting");
                    lease_cancel.cancel();
                    return;
                }
                let mut next_tick = (lease_clone.claimed_at_monotonic + hb_interval).max(Instant::now());
                loop {
                    tokio::select! {
                        biased;
                        _ = hb_stop.cancelled() => return,
                        _ = tokio::time::sleep_until(tokio::time::Instant::from_std(local_deadline)) => {
                            warn!(run_id = %lease_clone.run_id, "local monotonic lease deadline reached; self-aborting");
                            lease_cancel.cancel();
                            return;
                        }
                        _ = tokio::time::sleep_until(tokio::time::Instant::from_std(next_tick)) => {
                            // Anchor new deadline to `renew_started` (BEFORE the RPC!) using the DB's
                            // returned `(lease_expires_at - db_now)` so slow renewals can never overrun expiry!
                            let renew_started = Instant::now();
                            let remaining = local_deadline.saturating_duration_since(renew_started);
                            match tokio::time::timeout(remaining, db.renew_lease(&lease_clone, lease_secs)).await {
                                Ok(Ok(Some(renewal))) => {
                                    let db_ttl = (renewal.lease_expires_at - renewal.db_now)
                                        .max(time::Duration::ZERO)
                                        .unsigned_abs();
                                    let safe_ttl = db_ttl.saturating_sub(safety_margin);
                                    if safe_ttl.is_zero() {
                                        warn!(run_id = %lease_clone.run_id, "renewed DB TTL smaller than safety margin; self-aborting");
                                        lease_cancel.cancel();
                                        return;
                                    }
                                    local_deadline = renew_started + safe_ttl;
                                    next_tick = Instant::now() + hb_interval;
                                }
                                Ok(Ok(None)) => {
                                    warn!(run_id = %lease_clone.run_id, "lease lost on heartbeat; self-aborting run");
                                    lease_cancel.cancel();
                                    return;
                                }
                                Ok(Err(e)) => {
                                    warn!(run_id = %lease_clone.run_id, error = %e, "heartbeat DB error; self-aborting run");
                                    lease_cancel.cancel();
                                    return;
                                }
                                Err(_) => {
                                    warn!(run_id = %lease_clone.run_id, "heartbeat timed out before lease deadline; self-aborting run");
                                    lease_cancel.cancel();
                                    return;
                                }
                            }
                        }
                    }
                }
            })
        };

        let result = self
            .run_loop(&lease, cancel_wakeup, lease_cancel.clone(), shutdown_token)
            .await;

        heartbeat_stop.cancel();
        let _ = hb_handle.await;

        result
    }

    async fn run_loop(
        &self,
        lease: &RunLease,
        cancel_wakeup: Arc<Notify>,
        lease_cancel: CancellationToken,
        shutdown_token: CancellationToken,
    ) -> Result<ExecutionOutcome, EngineError> {
        let initial_user = self
            .db
            .get_user(&lease.user_email)
            .await?
            .ok_or_else(|| EngineError::Invariant(format!("missing user {}", lease.user_email)))?;

        if initial_user.status != UserStatus::Active {
            return self
                .finish_failed(
                    lease,
                    lease.turn_count,
                    &json!({"code": "user_disabled", "message": "user was disabled before execution"}),
                    "user_disabled",
                )
                .await;
        }

        let mut active_authority = initial_user.authority;
        let compaction_spec = self.config.auxiliary.compaction.clone();
        let compaction_provider = self.providers.resolve(&compaction_spec)?;

        let run_deadline =
            Instant::now() + Duration::from_secs(self.config.worker.run_timeout_seconds);
        let idle_timeout = Duration::from_secs(self.config.worker.stream_idle_timeout_seconds);
        let mut turn_index = lease.turn_count;
        let mut overflow_retried = false;

        // Mint a true 256-bit CSPRNG opaque `context_handle` (`ring::rand::SystemRandom`,
        // zero timestamp bits!) bound strictly to `runs.opaque_context_handle_sha256`.
        let rand_hex = petunia_sandbox::random_hex_bytes(32)
            .map_err(|e| EngineError::Invariant(format!("CSPRNG context handle failure: {e}")))?;
        let run_context_handle = format!("petunia_ctx_{rand_hex}");
        let ctx_handle_sha = sha256_hex(run_context_handle.as_bytes());
        match self
            .db
            .bind_run_context_handle_fenced(
                lease,
                &ctx_handle_sha,
                (self.config.worker.run_timeout_seconds + 300).max(600),
            )
            .await
        {
            Ok(()) => {}
            Err(DbError::LeaseLost { .. }) => return Ok(ExecutionOutcome::LeaseLost),
            Err(e) => return Err(e.into()),
        }

        let _ = self
            .db
            .append_admin_event(
                Some(lease.run_id),
                Some(&lease.request_id),
                "run.started",
                &json!({"user_email": lease.user_email, "lease_epoch": lease.lease_epoch}),
            )
            .await;

        // Same-run crash recovery: if a prior worker crashed AFTER committing a `ToolCall` row and
        // BEFORE committing its `ToolResult`, synthetically close the dangling batch cleanly now.
        if let Some(outcome) = self
            .recover_dangling_tool_batch_if_any(lease, active_authority, &mut turn_index)
            .await?
        {
            return Ok(outcome);
        }

        loop {
            if lease_cancel.is_cancelled() {
                return Ok(ExecutionOutcome::LeaseLost);
            }

            if shutdown_token.is_cancelled() {
                return self.finish_drain(lease, turn_index).await;
            }

            if Instant::now() >= run_deadline {
                return self
                    .finish_failed(
                        lease,
                        turn_index,
                        &json!({"code": "run_timeout", "message": "run exceeded configured timeout"}),
                        "run_timeout",
                    )
                    .await;
            }

            if turn_index as u32 >= self.config.worker.max_turns {
                return self
                    .finish_failed(
                        lease,
                        turn_index,
                        &json!({"code": "max_turns_exceeded", "max_turns": self.config.worker.max_turns}),
                        "max_turns_exceeded",
                    )
                    .await;
            }

            // Re-verify user status & authority on EVERY turn.
            let user = self.db.get_user(&lease.user_email).await?.ok_or_else(|| {
                EngineError::Invariant(format!("missing user {}", lease.user_email))
            })?;
            if user.status != UserStatus::Active {
                return self
                    .finish_failed(
                        lease,
                        turn_index,
                        &json!({"code": "user_disabled", "message": "user was disabled mid-run"}),
                        "user_disabled",
                    )
                    .await;
            }
            if user.authority.rank() < active_authority.rank() {
                active_authority = user.authority;
            }

            // ================================================================
            // BOUNDARY 1: Pre-LLM dispatch — Authorized Cancel wins; atomic FIFO Steer drain.
            // ================================================================
            match self
                .drain_boundary1_signals(lease, turn_index, &mut active_authority)
                .await?
            {
                SignalDrainResult::LeaseLost => return Ok(ExecutionOutcome::LeaseLost),
                SignalDrainResult::CancelAuthorized => {
                    if let Some(outcome) = self.finish_cancelled(lease, turn_index).await? {
                        return Ok(outcome);
                    }
                    // Cancel was revoked concurrently between check and lock; continue run cleanly!
                }
                SignalDrainResult::Continue { .. } => {}
            }

            if lease_cancel.is_cancelled() {
                return Ok(ExecutionOutcome::LeaseLost);
            }
            if shutdown_token.is_cancelled() {
                return self.finish_drain(lease, turn_index).await;
            }

            let model_spec = self.model_for_authority(active_authority).clone();
            let main_provider = self.providers.resolve(&model_spec)?;

            let scope = UserScope::new(&lease.user_email, active_authority);
            let mut conv = self
                .db
                .get_conversation_scoped(&scope, lease.conversation_id)
                .await?;
            let mut window = self
                .db
                .load_active_primary_window(&scope, lease.conversation_id)
                .await?;

            {
                let mut compact_secrets = vec![run_context_handle.clone()];
                compact_secrets.extend(self.tools.redaction_secrets().await);
                compact_secrets.extend(self.db.redaction_secrets());
                let compact_abort = ScopedTurnAbort::new(
                    self.db.clone(),
                    lease.run_id,
                    &lease_cancel,
                    &shutdown_token,
                    Some(cancel_wakeup.clone()),
                );
                match maybe_compact_window(
                    &self.db,
                    &scope,
                    lease,
                    &conv,
                    &window,
                    turn_index,
                    &model_spec,
                    &compaction_spec,
                    compaction_provider.clone(),
                    &self.config.compaction,
                    &self.config.pricing,
                    idle_timeout,
                    Some(run_deadline),
                    compact_abort.token(),
                    false,
                    &compact_secrets,
                )
                .await
                {
                    Ok(CompactionOutcome::Compacted(_, _)) => {
                        conv = self
                            .db
                            .get_conversation_scoped(&scope, lease.conversation_id)
                            .await?;
                        window = self
                            .db
                            .load_active_primary_window(&scope, lease.conversation_id)
                            .await?;
                    }
                    Ok(CompactionOutcome::Cancelled) => {
                        if lease_cancel.is_cancelled() {
                            return Ok(ExecutionOutcome::LeaseLost);
                        }
                        if shutdown_token.is_cancelled() {
                            return self.finish_drain(lease, turn_index).await;
                        }
                        if let Some(outcome) = self.finish_cancelled(lease, turn_index).await? {
                            return Ok(outcome);
                        }
                        // Revoked live cancel: retry turn cleanly.
                        continue;
                    }
                    Ok(CompactionOutcome::Failed(reason)) => {
                        warn!(run_id = %lease.run_id, %reason, "routine compaction failed; proceeding without advancing checkpoint");
                    }
                    Ok(CompactionOutcome::Skipped) => {}
                    Err(EngineError::Db(DbError::LeaseLost { .. })) => {
                        return Ok(ExecutionOutcome::LeaseLost);
                    }
                    Err(e) => return Err(e),
                }
            }

            let mut authorized_tools = self.tools.list_tools(active_authority).await;
            let (prefix, updated_conv) = match assemble_or_load_prefix(
                &self.db,
                lease,
                &scope,
                &user,
                &conv,
                &self.config.company_agents_md,
                &model_spec,
                authorized_tools.clone(),
                true,
            )
            .await
            {
                Ok(pair) => pair,
                Err(EngineError::Db(DbError::LeaseLost { .. })) => {
                    return Ok(ExecutionOutcome::LeaseLost);
                }
                Err(e) => return Err(e),
            };
            conv = updated_conv;

            let messages = build_canonical_messages(&window);
            let turn_req = TurnRequest {
                model: model_spec.clone(),
                prompt_cache_key: prefix.prompt_cache_key.clone(),
                system_blocks: prefix.system_blocks.clone(),
                tools: prefix.sorted_tools.clone(),
                messages,
                allow_parallel_tool_calls: true,
            };

            let _ = self
                .db
                .append_admin_event(
                    Some(lease.run_id),
                    Some(&lease.request_id),
                    "turn.started",
                    &json!({"turn_index": turn_index, "prompt_epoch": prefix.prompt_epoch}),
                )
                .await;

            // ================================================================
            // LLM STREAM & BOUNDARY 2: Stream terminal + exact usage recording
            // ================================================================
            let call_started = Instant::now();
            let remaining_budget = run_deadline.saturating_duration_since(Instant::now());
            if remaining_budget.is_zero() {
                return self
                    .finish_failed(
                        lease,
                        turn_index,
                        &json!({"code": "run_timeout", "message": "run deadline reached before model call"}),
                        "run_timeout",
                    )
                    .await;
            }

            let collected = {
                let stream_abort = ScopedTurnAbort::new(
                    self.db.clone(),
                    lease.run_id,
                    &lease_cancel,
                    &shutdown_token,
                    Some(cancel_wakeup.clone()),
                );
                let stream_res = tokio::time::timeout(
                    remaining_budget,
                    main_provider.stream_turn(turn_req, stream_abort.token()),
                )
                .await;

                match stream_res {
                    Ok(Ok(stream)) => {
                        collect_turn_stream_bounded(
                            stream,
                            &model_spec.model,
                            idle_timeout,
                            Some(run_deadline),
                            stream_abort.token(),
                            |_| {},
                        )
                        .await
                    }
                    Ok(Err(e)) => {
                        let latency_ms = call_started.elapsed().as_millis() as i32;
                        let mut err_secrets = vec![run_context_handle.clone()];
                        err_secrets.extend(self.tools.redaction_secrets().await);
                        err_secrets.extend(self.db.redaction_secrets());
                        let err_secret_refs: Vec<&str> =
                            err_secrets.iter().map(String::as_str).collect();
                        let safe_err =
                            redact_sensitive_text_with_secrets(&e.to_string(), &err_secret_refs);
                        let usage = e
                            .partial_usage()
                            .cloned()
                            .unwrap_or_else(NormalizedUsage::unavailable);
                        let (cost_usd, completeness) =
                            self.config.pricing.compute_cost(&model_spec.model, &usage);
                        if let Err(usage_err) = self
                            .db
                            .record_ai_usage(RecordUsageInput {
                                run_id: Some(lease.run_id),
                                parent_run_id: None,
                                request_id: Some(&lease.request_id),
                                user_email: Some(&lease.user_email),
                                call_kind: CallKind::Main,
                                turn_index: Some(turn_index),
                                provider: &model_spec.provider,
                                api_protocol: model_spec.api_protocol,
                                requested_model: &model_spec.model,
                                served_model: &model_spec.model,
                                provider_request_id: e.provider_request_id(),
                                status: if e.is_timeout() {
                                    CallOutcomeStatus::Timeout
                                } else {
                                    CallOutcomeStatus::Failed
                                },
                                usage: &usage,
                                cost_usd,
                                cost_completeness: completeness,
                                latency_ms: Some(latency_ms),
                                metadata: &json!({
                                    "prompt_epoch": prefix.prompt_epoch,
                                    "prefix_hash": prefix.system_hash,
                                    "cache_key_scope": "conversation",
                                    "error": safe_err,
                                }),
                            })
                            .await
                        {
                            warn!(run_id = %lease.run_id, error = %usage_err, "failed to record pre-stream error ai_usage");
                        }

                        if !overflow_retried && e.is_context_overflow() {
                            overflow_retried = true;
                            match self
                                .run_forced_overflow_compaction(
                                    &scope,
                                    lease,
                                    &conv,
                                    &window,
                                    turn_index,
                                    &model_spec,
                                    &compaction_spec,
                                    compaction_provider.clone(),
                                    idle_timeout,
                                    run_deadline,
                                    &lease_cancel,
                                    &shutdown_token,
                                    cancel_wakeup.clone(),
                                )
                                .await?
                            {
                                OverflowAction::RetryTurn => continue,
                                OverflowAction::RetryAfterRevokedCancel => {
                                    overflow_retried = false;
                                    continue;
                                }
                                OverflowAction::Stop(outcome) => return Ok(outcome),
                                OverflowAction::Fail => {}
                            }
                        }

                        return self
                            .finish_failed(
                                lease,
                                turn_index,
                                &json!({"error": safe_err}),
                                &safe_err,
                            )
                            .await;
                    }
                    Err(_) => {
                        let latency_ms = call_started.elapsed().as_millis() as i32;
                        let usage = NormalizedUsage::unavailable();
                        let (cost_usd, completeness) =
                            self.config.pricing.compute_cost(&model_spec.model, &usage);
                        if let Err(usage_err) = self
                            .db
                            .record_ai_usage(RecordUsageInput {
                                run_id: Some(lease.run_id),
                                parent_run_id: None,
                                request_id: Some(&lease.request_id),
                                user_email: Some(&lease.user_email),
                                call_kind: CallKind::Main,
                                turn_index: Some(turn_index),
                                provider: &model_spec.provider,
                                api_protocol: model_spec.api_protocol,
                                requested_model: &model_spec.model,
                                served_model: &model_spec.model,
                                provider_request_id: None,
                                status: CallOutcomeStatus::Timeout,
                                usage: &usage,
                                cost_usd,
                                cost_completeness: completeness,
                                latency_ms: Some(latency_ms),
                                metadata: &json!({"error": "run_timeout_opening_stream"}),
                            })
                            .await
                        {
                            warn!(run_id = %lease.run_id, error = %usage_err, "failed to record timeout ai_usage");
                        }
                        return self
                            .finish_failed(
                                lease,
                                turn_index,
                                &json!({"code": "run_timeout", "message": "model stream open exceeded run deadline"}),
                                "run_timeout",
                            )
                            .await;
                    }
                }
            };

            let latency_ms = call_started.elapsed().as_millis() as i32;
            let call_status = if collected.cancelled {
                CallOutcomeStatus::Cancelled
            } else if collected.timed_out {
                CallOutcomeStatus::Timeout
            } else if collected.error.is_some() {
                CallOutcomeStatus::Failed
            } else {
                CallOutcomeStatus::Completed
            };

            let (cost_usd, completeness) = self
                .config
                .pricing
                .compute_cost(&collected.served_model, &collected.usage);
            self.db
                .record_ai_usage(RecordUsageInput {
                    run_id: Some(lease.run_id),
                    parent_run_id: None,
                    request_id: Some(&lease.request_id),
                    user_email: Some(&lease.user_email),
                    call_kind: CallKind::Main,
                    turn_index: Some(turn_index),
                    provider: &model_spec.provider,
                    api_protocol: model_spec.api_protocol,
                    requested_model: &model_spec.model,
                    served_model: &collected.served_model,
                    provider_request_id: collected.provider_request_id.as_deref(),
                    status: call_status,
                    usage: &collected.usage,
                    cost_usd,
                    cost_completeness: completeness,
                    latency_ms: Some(latency_ms),
                    metadata: &json!({
                        "prompt_epoch": prefix.prompt_epoch,
                        "prefix_hash": prefix.system_hash,
                        "tool_contract_hash": prefix.tool_contract_hash,
                        "cache_key_scope": "conversation",
                    }),
                })
                .await?;

            if !lease_cancel.is_cancelled()
                && let Some(prompt_tokens) = collected.usage.total_prompt_input_tokens()
                && let Err(DbError::LeaseLost { .. }) = self
                    .db
                    .update_conversation_usage_fenced(
                        lease,
                        &scope,
                        lease.conversation_id,
                        prompt_tokens,
                        prefix.prompt_epoch,
                    )
                    .await
            {
                return Ok(ExecutionOutcome::LeaseLost);
            }

            if collected.cancelled {
                if lease_cancel.is_cancelled() {
                    return Ok(ExecutionOutcome::LeaseLost);
                }
                if shutdown_token.is_cancelled() {
                    return self.finish_drain(lease, turn_index).await;
                }
                // Re-verify an active authorized cancel exists BEFORE committing partial text & cancelling!
                match self.finish_cancelled(lease, turn_index).await? {
                    Some(outcome) => return Ok(outcome),
                    None => {
                        // Cancel was revoked mid-stream before consumption; continue loop cleanly!
                        continue;
                    }
                }
            }

            // Load exact runtime secrets (run context_handle + configured MCP pack bearers)
            // BEFORE handling provider errors OR appending any model text / tool call IDs /
            // tool arguments to immutable transcripts or `runs.final_output` (`SPEC.md` §10.3)!
            let mut turn_exact_secrets = vec![run_context_handle.clone()];
            turn_exact_secrets.extend(self.tools.redaction_secrets().await);
            turn_exact_secrets.extend(self.db.redaction_secrets());
            let turn_secret_refs: Vec<&str> =
                turn_exact_secrets.iter().map(String::as_str).collect();

            if let Some(err) = collected.error {
                let safe_err =
                    redact_sensitive_text_with_secrets(&err.to_string(), &turn_secret_refs);
                if !overflow_retried && err.is_context_overflow() {
                    overflow_retried = true;
                    match self
                        .run_forced_overflow_compaction(
                            &scope,
                            lease,
                            &conv,
                            &window,
                            turn_index,
                            &model_spec,
                            &compaction_spec,
                            compaction_provider.clone(),
                            idle_timeout,
                            run_deadline,
                            &lease_cancel,
                            &shutdown_token,
                            cancel_wakeup.clone(),
                        )
                        .await?
                    {
                        OverflowAction::RetryTurn => continue,
                        OverflowAction::RetryAfterRevokedCancel => {
                            overflow_retried = false;
                            continue;
                        }
                        OverflowAction::Stop(outcome) => return Ok(outcome),
                        OverflowAction::Fail => {}
                    }
                }

                let err_code = match &err {
                    ProviderError::Refusal { .. } => "provider_refusal",
                    ProviderError::IncompleteResponse { .. } => "provider_incomplete_response",
                    ProviderError::StreamTimeout { .. } => "stream_timeout",
                    _ => "provider_stream_error",
                };
                return self
                    .finish_failed(
                        lease,
                        turn_index,
                        &json!({"code": err_code, "error": safe_err}),
                        &safe_err,
                    )
                    .await;
            }

            // Scrub call_id / provider_call_id deterministically via hash alias whenever they
            // contain a secret so ToolCall <-> ToolResult pairing stays 100% intact with zero
            // raw secrets in `transcripts` or `tool_calls.tool_call_id`!
            let tool_calls: Vec<(String, Option<String>, String, Value)> = collected
                .blocks
                .iter()
                .filter_map(|b| match b {
                    ContentBlock::ToolCall {
                        call_id,
                        provider_call_id,
                        name,
                        arguments,
                        ..
                    } => Some((
                        scrub_call_id(call_id, &turn_secret_refs),
                        provider_call_id
                            .as_deref()
                            .map(|p| scrub_call_id(p, &turn_secret_refs)),
                        name.clone(),
                        arguments.clone(),
                    )),
                    _ => None,
                })
                .collect();

            let safe_final_text =
                redact_sensitive_text_with_secrets(&collected.text, &turn_secret_refs);
            let scrub_sig = |sig: &Option<String>| -> Option<String> {
                sig.as_deref().map(|s| {
                    if redact_sensitive_text_with_secrets(s, &turn_secret_refs) == s {
                        s.to_string()
                    } else {
                        redact_sensitive_text_with_secrets(s, &turn_secret_refs)
                    }
                })
            };
            let sanitized_blocks: Vec<ContentBlock> = collected
                .blocks
                .iter()
                .map(|blk| match blk {
                    ContentBlock::Text {
                        text,
                        thought_signature,
                    } => ContentBlock::Text {
                        text: redact_sensitive_text_with_secrets(text, &turn_secret_refs),
                        thought_signature: scrub_sig(thought_signature),
                    },
                    ContentBlock::ToolCall {
                        call_id,
                        provider_call_id,
                        name,
                        arguments,
                        thought_signature,
                    } => ContentBlock::ToolCall {
                        call_id: scrub_call_id(call_id, &turn_secret_refs),
                        provider_call_id: provider_call_id
                            .as_deref()
                            .map(|p| scrub_call_id(p, &turn_secret_refs)),
                        name: name.clone(),
                        arguments: sanitize_safe_output_with_secrets(arguments, &turn_secret_refs),
                        thought_signature: scrub_sig(thought_signature),
                    },
                    ContentBlock::ToolResult {
                        call_id,
                        provider_call_id,
                        tool_name,
                        is_error,
                        content,
                    } => ContentBlock::ToolResult {
                        call_id: scrub_call_id(call_id, &turn_secret_refs),
                        provider_call_id: provider_call_id
                            .as_deref()
                            .map(|p| scrub_call_id(p, &turn_secret_refs)),
                        tool_name: tool_name.clone(),
                        is_error: *is_error,
                        content: sanitize_safe_output_with_secrets(content, &turn_secret_refs),
                    },
                    ContentBlock::OpaqueReasoning { origin, raw } => {
                        ContentBlock::OpaqueReasoning {
                            origin: origin.clone(),
                            raw: scrub_exact_secrets_in_json(raw, &turn_secret_refs),
                        }
                    }
                })
                .collect();

            let role = if tool_calls.is_empty() {
                TranscriptRole::Assistant
            } else {
                TranscriptRole::ToolCall
            };
            let blocks_json = serde_json::to_value(&sanitized_blocks)
                .map_err(|e| EngineError::Invariant(e.to_string()))?;
            let safe_provider_req_id = collected
                .provider_request_id
                .as_deref()
                .map(|r| redact_sensitive_text_with_secrets(r, &turn_secret_refs));
            let provider_meta = json!({
                "origin": model_spec.origin(),
                "provider": model_spec.provider,
                "api_protocol": model_spec.api_protocol.as_str(),
                "model": collected.served_model,
                "provider_request_id": safe_provider_req_id,
                "request_prefix_hash": prefix.system_hash,
            });
            let est = (blocks_json.to_string().len() / 4).max(1) as i32;

            match self
                .db
                .append_transcript_fenced(
                    lease,
                    RunKind::Primary,
                    turn_index,
                    role,
                    &blocks_json,
                    Some(&provider_meta),
                    Some(est),
                )
                .await
            {
                Ok(_) => {}
                Err(DbError::LeaseLost { .. }) => return Ok(ExecutionOutcome::LeaseLost),
                Err(e) => return Err(e.into()),
            }

            // ================================================================
            // BOUNDARY 4: No tool calls -> check late pending signals & complete.
            // ================================================================
            if tool_calls.is_empty() {
                loop {
                    match self
                        .db
                        .complete_run_fenced(
                            lease,
                            turn_index + 1,
                            &safe_final_text,
                            None,
                            RequestStatus::Completed,
                        )
                        .await
                    {
                        Ok(()) => {
                            let _ = self
                                .db
                                .append_admin_event(
                                    Some(lease.run_id),
                                    Some(&lease.request_id),
                                    "run.completed",
                                    &json!({"turn_count": turn_index + 1}),
                                )
                                .await;
                            // Enqueue async cheap-model review when enabled & run is substantive
                            // (`SPEC.md` §6.5 — never on subagents or disabled users).
                            if self.config.review.enabled
                                && let Err(re) = self
                                    .db
                                    .enqueue_review_job_if_eligible(
                                        lease.run_id,
                                        self.config.review.min_tool_calls,
                                    )
                                    .await
                            {
                                warn!(run_id = %lease.run_id, error = %re, "failed to enqueue async review job");
                            }
                            // Enqueue durable outbound reply into `channel_outbox` for Teams Bot
                            // requests (`SPEC.md` §8.1 — `UNIQUE (request_id, reply_kind)`).
                            if let Ok(Some((chan, capture))) = self
                                .db
                                .get_request_channel_and_capture(&lease.request_id)
                                .await
                                && chan == "teams_bot"
                            {
                                let target_ref = json!({
                                    "service_url": capture.get("service_url"),
                                    "conversation_id": capture.get("conversation_id"),
                                    "activity_id": capture.get("activity_id"),
                                    "tenant_id": capture.get("tenant_id"),
                                    "bot_id": capture.get("bot_id"),
                                });
                                let out_payload = json!({
                                    "type": "message",
                                    "text": safe_final_text,
                                });
                                if let Err(oe) = self
                                    .db
                                    .enqueue_channel_outbox_idempotent(
                                        &lease.request_id,
                                        "final_reply",
                                        "teams_bot",
                                        &target_ref,
                                        &out_payload,
                                    )
                                    .await
                                {
                                    warn!(run_id = %lease.run_id, error = %oe, "failed to enqueue teams_bot channel_outbox reply");
                                }
                            }
                            return Ok(ExecutionOutcome::Completed);
                        }
                        Err(DbError::Conflict(msg)) if msg == "pending_signal_arrived" => {
                            match self
                                .drain_boundary1_signals(
                                    lease,
                                    turn_index + 1,
                                    &mut active_authority,
                                )
                                .await?
                            {
                                SignalDrainResult::LeaseLost => {
                                    return Ok(ExecutionOutcome::LeaseLost);
                                }
                                SignalDrainResult::CancelAuthorized => {
                                    if let Some(outcome) =
                                        self.finish_cancelled(lease, turn_index + 1).await?
                                    {
                                        return Ok(outcome);
                                    }
                                    continue;
                                }
                                SignalDrainResult::Continue { applied_steers } => {
                                    if applied_steers > 0 {
                                        turn_index += 1;
                                        break;
                                    }
                                    continue;
                                }
                            }
                        }
                        Err(DbError::LeaseLost { .. }) => return Ok(ExecutionOutcome::LeaseLost),
                        Err(e) => return Err(e.into()),
                    }
                }
                continue;
            }

            // ================================================================
            // BOUNDARY 3: Tool batch dispatch — re-verify requester status & authority
            // AND authorized tool allowlist right BEFORE dispatching ANY tool!
            // ================================================================
            let post_inf_user = self.db.get_user(&lease.user_email).await?.ok_or_else(|| {
                EngineError::Invariant(format!("missing user {}", lease.user_email))
            })?;
            let mut requester_disabled_mid_turn = post_inf_user.status != UserStatus::Active;
            if post_inf_user.authority.rank() < active_authority.rank() {
                active_authority = post_inf_user.authority;
                authorized_tools = self.tools.list_tools(active_authority).await;
            }
            let mut authorized_names: HashSet<String> =
                authorized_tools.iter().map(|t| t.name.clone()).collect();

            let confirmed_tokens = self
                .db
                .load_trusted_confirmation_tokens(lease.conversation_id, &lease.user_email)
                .await?;

            let mut locked_arguments = HashMap::new();
            locked_arguments.insert(
                "context_handle".to_string(),
                Value::String(run_context_handle.clone()),
            );

            let mut ctx = ToolExecutionContext {
                run_id: lease.run_id,
                request_id: lease.request_id.clone(),
                conversation_id: lease.conversation_id,
                user_email: lease.user_email.clone(),
                authority: active_authority,
                turn_index,
                lease_owner: lease.lease_owner.clone(),
                lease_epoch: lease.lease_epoch,
                lease: Some(lease.clone()),
                confirmed_tokens,
                locked_arguments,
                reserved_effect_claim_id: None,
            };
            let mut locked_secrets = collect_locked_secret_values(&ctx.locked_arguments);
            locked_secrets.extend(self.tools.redaction_secrets().await);
            locked_secrets.extend(self.db.redaction_secrets());
            let secret_refs: Vec<&str> = locked_secrets.iter().map(String::as_str).collect();

            let mut classified = Vec::with_capacity(tool_calls.len());
            for (idx, (call_id, prov_id, name, args)) in tool_calls.into_iter().enumerate() {
                let (canon, eff) = self.tools.classify_tool(&name).await;
                classified.push((idx, call_id, prov_id, name, canon, args, eff));
            }

            type IndexedToolOutcome = (String, Option<String>, String, ToolCallOutcome);
            let mut results: Vec<Option<IndexedToolOutcome>> = vec![None; classified.len()];

            let tool_abort = ScopedTurnAbort::new(
                self.db.clone(),
                lease.run_id,
                &lease_cancel,
                &CancellationToken::new(),
                Some(cancel_wakeup.clone()),
            );

            // 3a. Run authorized read-only calls concurrently in a JoinSet (auto-aborts children on drop!).
            let read_sem = Arc::new(Semaphore::new(8));
            let mut read_set: JoinSet<IndexedToolOutcome> = JoinSet::new();
            let mut read_task_meta: std::collections::HashMap<
                tokio::task::Id,
                (usize, String, Option<String>, String, String),
            > = std::collections::HashMap::new();
            let mut read_idx_map: std::collections::HashMap<tokio::task::Id, usize> =
                std::collections::HashMap::new();

            for (idx, call_id, prov_id, name, canon, args, eff) in &classified {
                if *eff == EffectClass::Read {
                    let idx = *idx;
                    let call_id_c = call_id.clone();
                    let prov_id_c = prov_id.clone();
                    let name_c = name.clone();
                    let canon_c = canon.clone();
                    let args_c = args.clone();
                    let tools = self.tools.clone();
                    let ctx_c = ctx.clone();
                    let cancel = tool_abort.token();
                    let sem = read_sem.clone();
                    let is_allowed =
                        !requester_disabled_mid_turn && authorized_names.contains(name);

                    let handle = read_set.spawn(async move {
                        let _permit = sem.acquire_owned().await;
                        let outcome = if !is_allowed {
                            synthetic_denied_outcome(
                                &name_c,
                                &canon_c,
                                EffectClass::Read,
                                if requester_disabled_mid_turn {
                                    "user was disabled before tool dispatch"
                                } else {
                                    "tool is not authorized for current user authority"
                                },
                            )
                        } else if cancel.is_cancelled() {
                            synthetic_cancelled_outcome(&name_c, EffectClass::Read)
                        } else {
                            tools
                                .execute_tool(
                                    &ctx_c,
                                    &ToolCallRequest {
                                        tool_call_id: call_id_c.clone(),
                                        external_name: name_c.clone(),
                                        arguments: args_c,
                                    },
                                    cancel,
                                )
                                .await
                        };
                        (call_id_c, prov_id_c, name_c, outcome)
                    });
                    let tid = handle.id();
                    read_idx_map.insert(tid, idx);
                    read_task_meta.insert(
                        tid,
                        (idx, call_id.clone(), prov_id.clone(), name.clone(), canon.clone()),
                    );
                }
            }
            while let Some(res) = read_set.join_next_with_id().await {
                match res {
                    Ok((tid, outcome_tuple)) => {
                        if let Some(idx) = read_idx_map.remove(&tid) {
                            read_task_meta.remove(&tid);
                            results[idx] = Some(outcome_tuple);
                        }
                    }
                    Err(join_err) => {
                        let tid = join_err.id();
                        if let Some((idx, call_id, prov_id, name, canon)) =
                            read_task_meta.remove(&tid)
                        {
                            read_idx_map.remove(&tid);
                            // Never log or persist raw panic payloads (which may contain sensitive data)!
                            let code = if join_err.is_panic() {
                                "tool_task_panic"
                            } else {
                                "tool_task_cancelled"
                            };
                            warn!(run_id = %lease.run_id, tool = %name, code, "read tool task did not complete");
                            results[idx] = Some((
                                call_id,
                                prov_id,
                                name.clone(),
                                ToolCallOutcome {
                                    mcp_server: None,
                                    canonical_tool_id: canon,
                                    effect_class: EffectClass::Read,
                                    status: "failed".to_string(),
                                    is_error: true,
                                    output: json!({
                                        "error": "read tool execution failed unexpectedly",
                                        "code": code,
                                        "tool": name,
                                    }),
                                    safe_error: Some(json!({"code": code})),
                                    effect_claim_id: None,
                                    duration_ms: 0,
                                    park_run_status: None,
                                },
                            ));
                        }
                    }
                }
            }

            // 3b. Run mutating & FinalReply calls strictly sequentially, failing closed on lease/DB error
            // AND atomically reserving `is_final_reply` claims under the run lock before FinalReply dispatch!
            let mut parked_status: Option<RunStatus> = None;
            let mut cancel_triggered = false;

            for (idx, call_id, prov_id, name, canon, args, eff) in &classified {
                if !eff.is_mutating() {
                    continue;
                }
                if lease_cancel.is_cancelled() {
                    return Ok(ExecutionOutcome::LeaseLost);
                }

                if requester_disabled_mid_turn {
                    results[*idx] = Some((
                        call_id.clone(),
                        prov_id.clone(),
                        name.clone(),
                        synthetic_denied_outcome(
                            name,
                            canon,
                            *eff,
                            "user was disabled before tool dispatch",
                        ),
                    ));
                    continue;
                }

                if !authorized_names.contains(name) {
                    results[*idx] = Some((
                        call_id.clone(),
                        prov_id.clone(),
                        name.clone(),
                        synthetic_denied_outcome(
                            name,
                            canon,
                            *eff,
                            "tool is not authorized for current user authority",
                        ),
                    ));
                    continue;
                }

                if *eff == EffectClass::FinalReply {
                    if cancel_triggered || parked_status.is_some() {
                        results[*idx] = Some((
                            call_id.clone(),
                            prov_id.clone(),
                            name.clone(),
                            synthetic_cancelled_outcome(name, *eff),
                        ));
                        continue;
                    }

                    let guard_info = self.tools.tool_guard_info(name).await;
                    let ownership_mode = guard_info
                        .as_ref()
                        .map(|g| g.ownership_mode)
                        .unwrap_or(OwnershipMode::Engine);
                    let effective_args = match guard_info.as_ref() {
                        Some(g) => strip_locked_arguments_from_value(args, &g.locked_argument_keys),
                        None => args.clone(),
                    };
                    let args_sha = canonical_json_sha256(&effective_args);
                    let guard_policy = guard_info.as_ref().map(|g| FinalReplyGuardPolicy {
                        guard_key: g.guard_key.as_deref(),
                        daily_limit_units: g.daily_limit_units,
                        mutation_units: g.mutation_units,
                    });
                    // Include args_sha in effect_key so a corrected retry after an explicit `failed`
                    // attempt gets its own immutable audit row while request-wide `is_final_reply`
                    // locking still guarantees at-most-one completed/active final reply!
                    let effect_key = format!("final_reply:{}:{}:{}", lease.request_id, canon, args_sha);
                    let (mut reservation, mut attempt_no, mut reserved_units) = match self
                        .db
                        .reserve_final_reply_claim_guarded_fenced(
                            lease,
                            turn_index,
                            active_authority.rank(),
                            &effect_key,
                            canon,
                            &args_sha,
                            ownership_mode,
                            guard_policy,
                        )
                        .await
                    {
                        Ok(r) => r,
                        Err(DbError::LeaseLost { .. }) => return Ok(ExecutionOutcome::LeaseLost),
                        Err(e) => return Err(e.into()),
                    };

                    // If the requester was demoted before FinalReply dispatch, immediately narrow
                    // active authority, tool context, and allowlist for this AND all subsequent writes.
                    if let FinalReplyReservation::RequesterDemoted { new_authority } = reservation {
                        active_authority = new_authority;
                        ctx.authority = active_authority;
                        authorized_tools = self.tools.list_tools(active_authority).await;
                        authorized_names =
                            authorized_tools.iter().map(|t| t.name.clone()).collect();
                        if !authorized_names.contains(name) {
                            results[*idx] = Some((
                                call_id.clone(),
                                prov_id.clone(),
                                name.clone(),
                                synthetic_denied_outcome(
                                    name,
                                    canon,
                                    *eff,
                                    "user was demoted before final reply dispatch",
                                ),
                            ));
                            continue;
                        }
                        let retry_res = match self
                            .db
                            .reserve_final_reply_claim_guarded_fenced(
                                lease,
                                turn_index,
                                active_authority.rank(),
                                &effect_key,
                                canon,
                                &args_sha,
                                ownership_mode,
                                guard_policy,
                            )
                            .await
                        {
                            Ok(r) => r,
                            Err(DbError::LeaseLost { .. }) => {
                                return Ok(ExecutionOutcome::LeaseLost)
                            }
                            Err(e) => return Err(e.into()),
                        };
                        reservation = retry_res.0;
                        attempt_no = retry_res.1;
                        reserved_units = retry_res.2;
                    }

                    let outcome = match reservation {
                        FinalReplyReservation::BlockedByCancel => {
                            cancel_triggered = true;
                            synthetic_cancelled_outcome(name, *eff)
                        }
                        FinalReplyReservation::BlockedBySteer => {
                            synthetic_steered_final_reply_outcome(name)
                        }
                        FinalReplyReservation::RequesterDisabled => {
                            requester_disabled_mid_turn = true;
                            synthetic_denied_outcome(
                                name,
                                canon,
                                *eff,
                                "requester disabled before final reply dispatch",
                            )
                        }
                        FinalReplyReservation::RequesterDemoted { new_authority } => {
                            active_authority = new_authority;
                            ctx.authority = active_authority;
                            authorized_tools = self.tools.list_tools(active_authority).await;
                            authorized_names =
                                authorized_tools.iter().map(|t| t.name.clone()).collect();
                            synthetic_denied_outcome(
                                name,
                                canon,
                                *eff,
                                "requester authority narrowed again before final reply dispatch",
                            )
                        }
                        FinalReplyReservation::GuardSuspended { guard_key, reason } => {
                            ToolCallOutcome {
                                mcp_server: None,
                                canonical_tool_id: canon.clone(),
                                effect_class: EffectClass::FinalReply,
                                status: "denied".to_string(),
                                is_error: true,
                                output: json!({
                                    "denied": true,
                                    "code": "credential_lane_suspended",
                                    "guard_key": guard_key,
                                    "reason": reason,
                                }),
                                safe_error: Some(json!({"code": "credential_lane_suspended", "guard_key": guard_key})),
                                effect_claim_id: None,
                                duration_ms: 0,
                                park_run_status: None,
                            }
                        }
                        FinalReplyReservation::GuardOpen { guard_key } => ToolCallOutcome {
                            mcp_server: None,
                            canonical_tool_id: canon.clone(),
                            effect_class: EffectClass::FinalReply,
                            status: "denied".to_string(),
                            is_error: true,
                            output: json!({
                                "denied": true,
                                "code": "credential_lane_open",
                                "guard_key": guard_key,
                            }),
                            safe_error: Some(json!({"code": "credential_lane_open", "guard_key": guard_key})),
                            effect_claim_id: None,
                            duration_ms: 0,
                            park_run_status: None,
                        },
                        FinalReplyReservation::DailyCapExceeded {
                            guard_key,
                            limit,
                            used,
                        } => ToolCallOutcome {
                            mcp_server: None,
                            canonical_tool_id: canon.clone(),
                            effect_class: EffectClass::FinalReply,
                            status: "denied".to_string(),
                            is_error: true,
                            output: json!({
                                "denied": true,
                                "code": "daily_mutation_cap_exceeded",
                                "guard_key": guard_key,
                                "limit": limit,
                                "used": used,
                            }),
                            safe_error: Some(json!({"code": "daily_mutation_cap_exceeded", "guard_key": guard_key})),
                            effect_claim_id: None,
                            duration_ms: 0,
                            park_run_status: None,
                        },
                        FinalReplyReservation::AlreadyCompleted {
                            effect_claim_id,
                            external_receipt_id,
                            safe_output,
                        } => {
                            let mut out = sanitize_safe_output_with_secrets(
                                &safe_output.unwrap_or_else(|| {
                                    json!({
                                        "deduplicated": true,
                                        "effect_claim_id": effect_claim_id,
                                        "reason": "final reply already delivered for this request",
                                    })
                                }),
                                &secret_refs,
                            );
                            if let Some(obj) = out.as_object_mut() {
                                obj.insert("deduplicated".to_string(), Value::Bool(true));
                                obj.entry("effect_claim_id".to_string())
                                    .or_insert_with(|| Value::String(effect_claim_id.clone()));
                                if let Some(ref rcpt) = external_receipt_id {
                                    obj.insert("receipt_id".to_string(), Value::String(rcpt.clone()));
                                }
                            }
                            ToolCallOutcome {
                                mcp_server: None,
                                canonical_tool_id: canon.clone(),
                                effect_class: EffectClass::FinalReply,
                                status: "succeeded".to_string(),
                                is_error: false,
                                output: out,
                                safe_error: None,
                                effect_claim_id: Some(effect_claim_id),
                                duration_ms: 0,
                                park_run_status: None,
                            }
                        }
                        FinalReplyReservation::AmbiguousExisting { effect_claim_id } => {
                            ToolCallOutcome {
                                mcp_server: None,
                                canonical_tool_id: canon.clone(),
                                effect_class: EffectClass::FinalReply,
                                status: "reconciliation_required".to_string(),
                                is_error: true,
                                output: json!({
                                    "reconciliation_required": true,
                                    "effect_claim_id": effect_claim_id,
                                    "reason": "existing final reply claim is ambiguous; refusing to auto-replay",
                                }),
                                safe_error: Some(json!({"code": "ambiguous_existing_final_reply"})),
                                effect_claim_id: Some(effect_claim_id),
                                duration_ms: 0,
                                park_run_status: Some(RunStatus::ReconciliationRequired),
                            }
                        }
                        FinalReplyReservation::AlreadyNotExecuted { effect_claim_id } => {
                            ToolCallOutcome {
                                mcp_server: None,
                                canonical_tool_id: canon.clone(),
                                effect_class: EffectClass::FinalReply,
                                status: "denied".to_string(),
                                is_error: true,
                                output: json!({
                                    "denied": true,
                                    "effect_claim_id": effect_claim_id,
                                    "reason": "final reply claim was reconciled as not_executed",
                                }),
                                safe_error: Some(json!({"code": "reconciled_not_executed"})),
                                effect_claim_id: Some(effect_claim_id),
                                duration_ms: 0,
                                park_run_status: None,
                            }
                        }
                        FinalReplyReservation::PendingConfirmation { effect_claim_id } => {
                            ToolCallOutcome {
                                mcp_server: None,
                                canonical_tool_id: canon.clone(),
                                effect_class: EffectClass::FinalReply,
                                status: "waiting_confirmation".to_string(),
                                is_error: false,
                                output: json!({
                                    "waiting_confirmation": true,
                                    "effect_claim_id": effect_claim_id,
                                }),
                                safe_error: None,
                                effect_claim_id: Some(effect_claim_id),
                                duration_ms: 0,
                                park_run_status: Some(RunStatus::WaitingConfirmation),
                            }
                        }
                        FinalReplyReservation::ActionMismatch { effect_claim_id } => {
                            ToolCallOutcome {
                                mcp_server: None,
                                canonical_tool_id: canon.clone(),
                                effect_class: EffectClass::FinalReply,
                                status: "denied".to_string(),
                                is_error: true,
                                output: json!({
                                    "denied": true,
                                    "effect_claim_id": effect_claim_id,
                                    "reason": "existing pending final reply claim targets a different tool or arguments",
                                }),
                                safe_error: Some(json!({"code": "final_reply_action_mismatch"})),
                                effect_claim_id: Some(effect_claim_id),
                                duration_ms: 0,
                                park_run_status: None,
                            }
                        }
                        FinalReplyReservation::Reserved { effect_claim_id } => {
                            let mut fr_ctx = ctx.clone();
                            fr_ctx.reserved_effect_claim_id = Some(effect_claim_id.clone());
                            let mut out = self
                                .tools
                                .execute_tool(
                                    &fr_ctx,
                                    &ToolCallRequest {
                                        tool_call_id: call_id.clone(),
                                        external_name: name.clone(),
                                        arguments: args.clone(),
                                    },
                                    tool_abort.token(),
                                )
                                .await;
                            if out.effect_claim_id.is_none() {
                                out.effect_claim_id = Some(effect_claim_id.clone());
                            }
                            let pre_meta = self.tools.take_final_reply_broker_meta(&effect_claim_id);
                            // Extract dispatch tag, broker verdict & HTTP status STRICTLY BEFORE
                            // secret redaction so short exact-secret bearers (e.g. `"status"`,
                            // `"http"`, `"dispatch"`) can NEVER mask an HTTP 409 conflict or
                            // `not_sent`/`partial_batch` outcome!
                            let raw_dispatch_tag: Option<String> = out
                                .safe_error
                                .as_ref()
                                .and_then(|e| e.get("dispatch_outcome"))
                                .and_then(Value::as_str)
                                .map(ToString::to_string);
                            let raw_http_status: Option<u16> = pre_meta
                                .and_then(|m| m.http_status)
                                .or_else(|| {
                                    out.safe_error
                                        .as_ref()
                                        .and_then(|e| e.get("http_status"))
                                        .and_then(Value::as_u64)
                                        .and_then(|n| u16::try_from(n).ok())
                                })
                                .or_else(|| {
                                    crate::composite_tools::extract_embedded_http_status(
                                        &out.output,
                                    )
                                });
                            let raw_envelope = pre_meta
                                .map(|m| m.verdict)
                                .unwrap_or_else(|| {
                                    crate::composite_tools::classify_broker_envelope(&out.output)
                                });
                            let raw_mutations = match pre_meta {
                                Some(m) => m.mutation_count,
                                None => crate::composite_tools::extract_broker_mutation_count(
                                    &out.output,
                                ),
                            };
                            let raw_outbound = match pre_meta {
                                Some(m) => m.outbound_count,
                                None => crate::composite_tools::extract_broker_outbound_count(
                                    &out.output,
                                ),
                            };

                            let mut safe_out_val =
                                sanitize_safe_output_with_secrets(&out.output, &secret_refs);
                            let safe_err_val = out
                                .safe_error
                                .as_ref()
                                .map(|v| sanitize_safe_output_with_secrets(v, &secret_refs));
                            // Extract & validate ALL direct and nested `broker_passthrough` receipt IDs,
                            // scrubbing any rejected/secret-bearing receipt field from BOTH `safe_out_val`
                            // AND `out.output` before effect_claims / tool_calls / transcripts persistence!
                            let receipts_vec =
                                crate::composite_tools::extract_and_scrub_receipts(&mut safe_out_val);
                            out.output = safe_out_val.clone();
                            let receipt = receipts_vec.first().cloned();

                            if out.park_run_status == Some(RunStatus::WaitingConfirmation) {
                                match self
                                    .db
                                    .finalize_final_reply_claim_fenced(
                                        lease,
                                        &effect_claim_id,
                                        "pending_confirmation",
                                        receipt.as_deref(),
                                        Some(&safe_out_val),
                                        safe_err_val.as_ref(),
                                    )
                                    .await
                                {
                                    Ok(()) => {}
                                    Err(DbError::LeaseLost { .. }) => {
                                        return Ok(ExecutionOutcome::LeaseLost);
                                    }
                                    Err(e) => return Err(e.into()),
                                }
                            } else {
                                let not_sent = pre_meta
                                    .map(|m| m.not_sent)
                                    .unwrap_or_else(|| raw_dispatch_tag.as_deref() == Some("not_sent"));
                                let partial_batch = raw_dispatch_tag.as_deref()
                                    == Some("partial_batch")
                                    || raw_envelope == BrokerEnvelopeVerdict::AmbiguousOrPartial;
                                let ambiguous = pre_meta.map(|m| m.ambiguous).unwrap_or(false)
                                    || partial_batch
                                    || out.park_run_status
                                        == Some(RunStatus::ReconciliationRequired);
                                let envelope_failed =
                                    raw_envelope == BrokerEnvelopeVerdict::UpstreamFailed;
                                if ambiguous && out.park_run_status.is_none() {
                                    out.park_run_status = Some(RunStatus::ReconciliationRequired);
                                    out.status = "reconciliation_required".to_string();
                                    out.is_error = true;
                                } else if envelope_failed && !out.is_error && out.park_run_status.is_none() {
                                    out.status = "failed".to_string();
                                    out.is_error = true;
                                }
                                let attempt_outcome = if partial_batch {
                                    ClaimAttemptOutcome::PartialBatch
                                } else if ambiguous {
                                    ClaimAttemptOutcome::SentNoResponse
                                } else if not_sent {
                                    ClaimAttemptOutcome::NotSent
                                } else if out.is_error || envelope_failed {
                                    ClaimAttemptOutcome::RespondedError {
                                        http_status: raw_http_status,
                                    }
                                } else {
                                    ClaimAttemptOutcome::RespondedSuccess
                                };
                                let succeeded_cleanly =
                                    attempt_outcome == ClaimAttemptOutcome::RespondedSuccess;
                                let actual_mutations = raw_mutations
                                    .or_else(|| succeeded_cleanly.then_some(1));
                                let outbound_cnt = raw_outbound
                                    .or_else(|| succeeded_cleanly.then_some(1));
                                let gk = if ownership_mode == OwnershipMode::Engine {
                                    guard_info.as_ref().and_then(|g| g.guard_key.as_deref())
                                } else {
                                    None
                                };
                                match self
                                    .db
                                    .finalize_write_claim_fenced(
                                        lease,
                                        FinalizeWriteClaimInput {
                                            effect_claim_id: &effect_claim_id,
                                            attempt_no: attempt_no.max(1),
                                            outcome: attempt_outcome,
                                            guard_key: gk,
                                            reserved_units,
                                            actual_mutation_units: actual_mutations,
                                            outbound_message_count: outbound_cnt,
                                            conflict_suspend_threshold: guard_info
                                                .as_ref()
                                                .map(|g| g.conflict_suspend_threshold)
                                                .unwrap_or(2),
                                            conflict_window_seconds: guard_info
                                                .as_ref()
                                                .map(|g| g.conflict_window_seconds)
                                                .unwrap_or(600),
                                            provider_request_id: None,
                                            receipt_ids: &receipts_vec,
                                            safe_output: Some(&safe_out_val),
                                            safe_error: safe_err_val.as_ref(),
                                        },
                                    )
                                    .await
                                {
                                    Ok(()) => {}
                                    Err(DbError::LeaseLost { .. }) => {
                                        return Ok(ExecutionOutcome::LeaseLost);
                                    }
                                    Err(e) => return Err(e.into()),
                                }
                            }
                            out
                        }
                    };

                    if let Some(park) = outcome.park_run_status {
                        parked_status = Some(park);
                    }
                    results[*idx] =
                        Some((call_id.clone(), prov_id.clone(), name.clone(), outcome));
                    continue;
                }

                // Regular Write / Irreversible tool call: re-check requester & cancel under run lock!
                let sig_check = match self
                    .db
                    .check_pre_write_signals_fenced(lease, turn_index, false)
                    .await
                {
                    Ok(c) => c,
                    Err(DbError::LeaseLost { .. }) => return Ok(ExecutionOutcome::LeaseLost),
                    Err(e) => return Err(e.into()),
                };

                if !sig_check.requester_active {
                    requester_disabled_mid_turn = true;
                    results[*idx] = Some((
                        call_id.clone(),
                        prov_id.clone(),
                        name.clone(),
                        synthetic_denied_outcome(
                            name,
                            canon,
                            *eff,
                            "user was disabled before write dispatch",
                        ),
                    ));
                    continue;
                }
                if sig_check.requester_authority.rank() < active_authority.rank() {
                    active_authority = sig_check.requester_authority;
                    ctx.authority = active_authority;
                    authorized_tools = self.tools.list_tools(active_authority).await;
                    authorized_names = authorized_tools.iter().map(|t| t.name.clone()).collect();
                    if !authorized_names.contains(name) {
                        results[*idx] = Some((
                            call_id.clone(),
                            prov_id.clone(),
                            name.clone(),
                            synthetic_denied_outcome(
                                name,
                                canon,
                                *eff,
                                "user was demoted before write dispatch",
                            ),
                        ));
                        continue;
                    }
                }

                if sig_check.authorized_cancel {
                    cancel_triggered = true;
                }

                let outcome = if cancel_triggered || parked_status.is_some() {
                    synthetic_cancelled_outcome(name, *eff)
                } else {
                    self.tools
                        .execute_tool(
                            &ctx,
                            &ToolCallRequest {
                                tool_call_id: call_id.clone(),
                                external_name: name.clone(),
                                arguments: args.clone(),
                            },
                            tool_abort.token(),
                        )
                        .await
                };

                if let Some(park) = outcome.park_run_status {
                    parked_status = Some(park);
                }
                results[*idx] = Some((call_id.clone(), prov_id.clone(), name.clone(), outcome));
            }
            drop(tool_abort);

            if lease_cancel.is_cancelled() {
                return Ok(ExecutionOutcome::LeaseLost);
            }

            // 3c. Build source-ordered ToolResults & audit rows, then commit ATOMICALLY with turn_count
            // and optional parked status!
            let mut result_blocks = Vec::with_capacity(classified.len());
            let mut audits = Vec::with_capacity(classified.len());
            for (idx, call_id, prov_id, name, _canon, args, eff) in classified {
                let (_, _, _, outcome) = results[idx].take().unwrap_or_else(|| {
                    (
                        call_id.clone(),
                        prov_id.clone(),
                        name.clone(),
                        synthetic_cancelled_outcome(&name, eff),
                    )
                });

                let guard_meta = self.tools.tool_guard_info(&name).await;
                let effective_args = match guard_meta.as_ref() {
                    Some(g) => strip_locked_arguments_from_value(&args, &g.locked_argument_keys),
                    None => args.clone(),
                };
                let args_sha = canonical_json_sha256(&effective_args);
                let unique_tc_id = format!("{}_{}_{}", lease.run_id.simple(), turn_index, call_id);
                let result_byte_cap = if name == BUILTIN_SHELL_EXEC {
                    self.config.compaction.max_tool_result_bytes_shell
                } else {
                    self.config.compaction.max_tool_result_bytes_mcp
                };
                let projected = project_and_cap_tool_output(
                    self.tools.as_ref(),
                    &ctx,
                    &unique_tc_id,
                    &outcome.output,
                    outcome.is_error,
                    result_byte_cap,
                    &locked_secrets,
                )
                .await;
                let safe_output = projected.safe_output;
                let safe_error = outcome
                    .safe_error
                    .as_ref()
                    .map(|v| sanitize_safe_output_with_secrets(v, &secret_refs));

                audits.push(ToolCallAuditRecord {
                    tool_call_id: unique_tc_id,
                    turn_index,
                    mcp_server: outcome.mcp_server,
                    canonical_tool_id: outcome.canonical_tool_id,
                    external_tool_name: name.clone(),
                    arguments: sanitize_safe_output_with_secrets(&effective_args, &secret_refs),
                    arguments_sha256: args_sha,
                    effect_class: outcome.effect_class,
                    status: outcome.status,
                    safe_output: Some(safe_output.clone()),
                    safe_error,
                    harness_offloaded_path: projected.harness_offloaded_path,
                    effect_claim_id: outcome.effect_claim_id,
                    duration_ms: Some(outcome.duration_ms),
                });

                result_blocks.push(ContentBlock::ToolResult {
                    call_id,
                    provider_call_id: prov_id,
                    tool_name: name,
                    is_error: outcome.is_error,
                    content: safe_output,
                });
            }

            let res_json = serde_json::to_value(&result_blocks)
                .map_err(|e| EngineError::Invariant(e.to_string()))?;
            let est = (res_json.to_string().len() / 4).max(1) as i32;
            let next_turn = turn_index + 1;

            // ReconciliationRequired ALWAYS beats cancel; cancel beats WaitingConfirmation!
            let effective_park = match parked_status {
                Some(RunStatus::ReconciliationRequired) => Some(RunStatus::ReconciliationRequired),
                Some(RunStatus::WaitingConfirmation) if !cancel_triggered => {
                    Some(RunStatus::WaitingConfirmation)
                }
                _ => None,
            };

            let (_seq, actual_parked) = match self
                .db
                .commit_tool_batch_fenced(
                    lease,
                    RunKind::Primary,
                    turn_index,
                    next_turn,
                    &audits,
                    &res_json,
                    Some(&provider_meta),
                    Some(est),
                    effective_park,
                )
                .await
            {
                Ok(v) => v,
                Err(DbError::LeaseLost { .. }) => return Ok(ExecutionOutcome::LeaseLost),
                Err(e) => return Err(e.into()),
            };

            // If a late authorized cancel arrived after pre-write checks and superseded
            // `WaitingConfirmation` inside `commit_tool_batch_fenced`, cancel cleanly right now!
            if effective_park == Some(RunStatus::WaitingConfirmation) && actual_parked.is_none() {
                cancel_triggered = true;
            }

            if let Some(park) = actual_parked {
                return match park {
                    RunStatus::WaitingConfirmation => Ok(ExecutionOutcome::WaitingConfirmation),
                    RunStatus::ReconciliationRequired => {
                        Ok(ExecutionOutcome::ReconciliationRequired)
                    }
                    _ => Ok(ExecutionOutcome::Failed(format!("parked with {park:?}"))),
                };
            }

            if requester_disabled_mid_turn {
                return self
                    .finish_failed(
                        lease,
                        next_turn,
                        &json!({"code": "user_disabled", "message": "user was disabled during tool batch"}),
                        "user_disabled",
                    )
                    .await;
            }

            if cancel_triggered
                && let Some(outcome) = self.finish_cancelled(lease, next_turn).await?
            {
                return Ok(outcome);
            }

            turn_index = next_turn;
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_forced_overflow_compaction(
        &self,
        scope: &UserScope,
        lease: &RunLease,
        conv: &petunia_db::ConversationRow,
        window: &petunia_db::ActiveWindow,
        turn_index: i32,
        model_spec: &ModelSpec,
        compaction_spec: &ModelSpec,
        compaction_provider: Arc<dyn petunia_providers::ModelProvider>,
        idle_timeout: Duration,
        run_deadline: Instant,
        lease_cancel: &CancellationToken,
        shutdown_token: &CancellationToken,
        cancel_wakeup: Arc<Notify>,
    ) -> Result<OverflowAction, EngineError> {
        let mut compact_secrets = self.tools.redaction_secrets().await;
        compact_secrets.extend(self.db.redaction_secrets());
        let compact_abort = ScopedTurnAbort::new(
            self.db.clone(),
            lease.run_id,
            lease_cancel,
            shutdown_token,
            Some(cancel_wakeup),
        );
        match maybe_compact_window(
            &self.db,
            scope,
            lease,
            conv,
            window,
            turn_index,
            model_spec,
            compaction_spec,
            compaction_provider,
            &self.config.compaction,
            &self.config.pricing,
            idle_timeout,
            Some(run_deadline),
            compact_abort.token(),
            true,
            &compact_secrets,
        )
        .await
        {
            Ok(CompactionOutcome::Compacted(_, _)) => Ok(OverflowAction::RetryTurn),
            Ok(CompactionOutcome::Cancelled) => {
                if lease_cancel.is_cancelled() {
                    return Ok(OverflowAction::Stop(ExecutionOutcome::LeaseLost));
                }
                if shutdown_token.is_cancelled() {
                    return Ok(OverflowAction::Stop(
                        self.finish_drain(lease, turn_index).await?,
                    ));
                }
                if let Some(outcome) = self.finish_cancelled(lease, turn_index).await? {
                    return Ok(OverflowAction::Stop(outcome));
                }
                // Cancel was revoked mid-compaction; restore overflow_retried and retry turn cleanly!
                Ok(OverflowAction::RetryAfterRevokedCancel)
            }
            Ok(CompactionOutcome::Failed(_) | CompactionOutcome::Skipped) => {
                Ok(OverflowAction::Fail)
            }
            Err(EngineError::Db(DbError::LeaseLost { .. })) => {
                Ok(OverflowAction::Stop(ExecutionOutcome::LeaseLost))
            }
            Err(e) => Err(e),
        }
    }

    async fn recover_dangling_tool_batch_if_any(
        &self,
        lease: &RunLease,
        authority: Authority,
        turn_index: &mut i32,
    ) -> Result<Option<ExecutionOutcome>, EngineError> {
        let scope = UserScope::new(&lease.user_email, authority);
        let window = self
            .db
            .load_active_primary_window(&scope, lease.conversation_id)
            .await?;

        let Some(last_row) = window.rows.last() else {
            return Ok(None);
        };
        if last_row.role != TranscriptRole::ToolCall {
            return Ok(None);
        }

        let blocks: Vec<ContentBlock> =
            serde_json::from_value(last_row.content.clone()).unwrap_or_default();
        let calls: Vec<(String, Option<String>, String, Value)> = blocks
            .into_iter()
            .filter_map(|b| match b {
                ContentBlock::ToolCall {
                    call_id,
                    provider_call_id,
                    name,
                    arguments,
                    ..
                } => Some((call_id, provider_call_id, name, arguments)),
                _ => None,
            })
            .collect();

        if calls.is_empty() {
            return Ok(None);
        }

        let crash_turn = last_row.turn_index;
        let next_turn = (*turn_index).max(crash_turn + 1);
        let mut audits = Vec::with_capacity(calls.len());
        let mut result_blocks = Vec::with_capacity(calls.len());

        let mut rec_secrets = self.tools.redaction_secrets().await;
        rec_secrets.extend(self.db.redaction_secrets());
        let rec_secret_refs: Vec<&str> = rec_secrets.iter().map(String::as_str).collect();

        for (call_id, prov_id, name, args) in calls {
            let (canon, eff) = self.tools.classify_tool(&name).await;
            let locked_keys = self
                .tools
                .tool_guard_info(&name)
                .await
                .map(|g| g.locked_argument_keys)
                .unwrap_or_else(|| self.db.locked_argument_keys_for_tool(&name));
            let effective_args =
                petunia_types::strip_locked_arguments_from_value(&args, &locked_keys);
            let safe_out = json!({
                "aborted": true,
                "reason": "previous worker crashed before tool results were recorded; do not assume write succeeded without checking state",
                "tool": name,
            });
            let safe_call_id = scrub_call_id(&call_id, &rec_secret_refs);
            let safe_prov_id = prov_id
                .as_deref()
                .map(|p| scrub_call_id(p, &rec_secret_refs));
            let unique_tc_id = format!(
                "{}_{}_{}_recover",
                lease.run_id.simple(),
                crash_turn,
                safe_call_id
            );
            audits.push(ToolCallAuditRecord {
                tool_call_id: unique_tc_id,
                turn_index: crash_turn,
                mcp_server: None,
                canonical_tool_id: canon,
                external_tool_name: name.clone(),
                arguments: sanitize_safe_output_with_secrets(&effective_args, &rec_secret_refs),
                arguments_sha256: canonical_json_sha256(&effective_args),
                effect_class: eff,
                status: "aborted_synthetic".to_string(),
                safe_output: Some(safe_out.clone()),
                safe_error: Some(json!({"code": "worker_crash_recovery"})),
                harness_offloaded_path: None,
                effect_claim_id: None,
                duration_ms: Some(0),
            });
            result_blocks.push(ContentBlock::ToolResult {
                call_id: safe_call_id,
                provider_call_id: safe_prov_id,
                tool_name: name,
                is_error: true,
                content: safe_out,
            });
        }

        let res_json = serde_json::to_value(&result_blocks)
            .map_err(|e| EngineError::Invariant(e.to_string()))?;
        let est = (res_json.to_string().len() / 4).max(1) as i32;

        match self
            .db
            .commit_tool_batch_fenced(
                lease,
                RunKind::Primary,
                crash_turn,
                next_turn,
                &audits,
                &res_json,
                last_row.provider_metadata.as_ref(),
                Some(est),
                None,
            )
            .await
        {
            Ok(_) => {
                *turn_index = next_turn;
                Ok(None)
            }
            Err(DbError::LeaseLost { .. }) => Ok(Some(ExecutionOutcome::LeaseLost)),
            Err(e) => Err(e.into()),
        }
    }

    async fn drain_boundary1_signals(
        &self,
        lease: &RunLease,
        turn_index: i32,
        active_authority: &mut Authority,
    ) -> Result<SignalDrainResult, EngineError> {
        let cancel_check = match self
            .db
            .check_pre_write_signals_fenced(lease, turn_index, false)
            .await
        {
            Ok(c) => c,
            Err(DbError::LeaseLost { .. }) => return Ok(SignalDrainResult::LeaseLost),
            Err(e) => return Err(e.into()),
        };
        if cancel_check.authorized_cancel {
            return Ok(SignalDrainResult::CancelAuthorized);
        }

        let pending_signals = match self.db.fetch_pending_signals_fenced(lease).await {
            Ok(s) => s,
            Err(DbError::LeaseLost { .. }) => return Ok(SignalDrainResult::LeaseLost),
            Err(e) => return Err(e.into()),
        };

        let mut applied_steers = 0usize;
        for sig in pending_signals
            .into_iter()
            .filter(|s| s.signal_type == SignalType::Steer)
        {
            match self
                .db
                .consume_steer_signal_fenced(lease, sig.signal_id, turn_index)
                .await
            {
                Ok(SteerConsumeOutcome::Applied {
                    sender_is_owner,
                    sender_authority,
                }) => {
                    applied_steers += 1;
                    if sender_is_owner && sender_authority.rank() < active_authority.rank() {
                        *active_authority = sender_authority;
                    }
                    let _ = self
                        .db
                        .append_admin_event(
                            Some(lease.run_id),
                            Some(&lease.request_id),
                            "signal.applied",
                            &json!({"signal_id": sig.signal_id, "signal_type": "steer"}),
                        )
                        .await;
                }
                Ok(SteerConsumeOutcome::RejectedStale | SteerConsumeOutcome::AlreadyConsumed) => {}
                Err(DbError::LeaseLost { .. }) => return Ok(SignalDrainResult::LeaseLost),
                Err(e) => return Err(e.into()),
            }
        }

        Ok(SignalDrainResult::Continue { applied_steers })
    }

    fn model_for_authority(&self, authority: Authority) -> &ModelSpec {
        match authority {
            Authority::Executive | Authority::Admin => &self.config.roles.executive,
            Authority::Employee => &self.config.roles.employee,
        }
    }

    async fn finish_drain(
        &self,
        lease: &RunLease,
        turn_index: i32,
    ) -> Result<ExecutionOutcome, EngineError> {
        match self.db.release_lease_for_drain(lease, turn_index).await? {
            DrainReleaseOutcome::Released => {
                info!(run_id = %lease.run_id, "drained run cleanly at step boundary for SIGTERM");
                Ok(ExecutionOutcome::DrainedForShutdown)
            }
            DrainReleaseOutcome::ReconciliationRequired => {
                warn!(run_id = %lease.run_id, "drain promoted run with ambiguous write to reconciliation_required");
                Ok(ExecutionOutcome::ReconciliationRequired)
            }
            DrainReleaseOutcome::LeaseLost => Ok(ExecutionOutcome::LeaseLost),
        }
    }

    async fn finish_failed(
        &self,
        lease: &RunLease,
        turn_index: i32,
        error_payload: &Value,
        reason: &str,
    ) -> Result<ExecutionOutcome, EngineError> {
        let mut err_secrets = self.tools.redaction_secrets().await;
        err_secrets.extend(self.db.redaction_secrets());
        let err_secret_refs: Vec<&str> = err_secrets.iter().map(String::as_str).collect();
        let safe_payload = sanitize_safe_output_with_secrets(error_payload, &err_secret_refs);
        let safe_reason = redact_sensitive_text_with_secrets(reason, &err_secret_refs);
        match self
            .db
            .fail_run_fenced(lease, turn_index, &safe_payload)
            .await
        {
            Ok(RunStatus::ReconciliationRequired) => Ok(ExecutionOutcome::ReconciliationRequired),
            Ok(_) => Ok(ExecutionOutcome::Failed(safe_reason)),
            Err(DbError::LeaseLost { .. }) => Ok(ExecutionOutcome::LeaseLost),
            Err(e) => Err(e.into()),
        }
    }

    /// Returns `Ok(Some(outcome))` if the run was terminated/lost, or `Ok(None)` if no authorized
    /// pending cancel signal remained (e.g., sender was disabled before consumption).
    async fn finish_cancelled(
        &self,
        lease: &RunLease,
        turn_index: i32,
    ) -> Result<Option<ExecutionOutcome>, EngineError> {
        match self.db.cancel_run_fenced(lease, turn_index).await {
            Ok(CancelRunOutcome::ReconciliationRequired) => {
                let _ = self
                    .db
                    .append_admin_event(
                        Some(lease.run_id),
                        Some(&lease.request_id),
                        "run.reconciliation_required",
                        &json!({"reason": "cancel_during_ambiguous_write"}),
                    )
                    .await;
                Ok(Some(ExecutionOutcome::ReconciliationRequired))
            }
            Ok(CancelRunOutcome::Cancelled) => {
                let _ = self
                    .db
                    .append_admin_event(
                        Some(lease.run_id),
                        Some(&lease.request_id),
                        "run.cancelled",
                        &json!({"turn_index": turn_index}),
                    )
                    .await;
                Ok(Some(ExecutionOutcome::Cancelled))
            }
            Ok(CancelRunOutcome::NoAuthorizedCancel) => Ok(None),
            Err(DbError::LeaseLost { .. }) => Ok(Some(ExecutionOutcome::LeaseLost)),
            Err(e) => Err(e.into()),
        }
    }
}

enum OverflowAction {
    RetryTurn,
    RetryAfterRevokedCancel,
    Stop(ExecutionOutcome),
    Fail,
}

fn synthetic_cancelled_outcome(tool_name: &str, effect_class: EffectClass) -> ToolCallOutcome {
    ToolCallOutcome {
        mcp_server: None,
        canonical_tool_id: tool_name.to_string(),
        effect_class,
        status: "aborted_synthetic".to_string(),
        is_error: true,
        output: json!({
            "aborted": true,
            "reason": "run cancelled before tool dispatch",
            "tool": tool_name,
        }),
        safe_error: Some(json!({"code": "aborted_before_dispatch"})),
        effect_claim_id: None,
        duration_ms: 0,
        park_run_status: None,
    }
}

fn synthetic_denied_outcome(
    tool_name: &str,
    canonical_tool_id: &str,
    effect_class: EffectClass,
    reason: &str,
) -> ToolCallOutcome {
    ToolCallOutcome {
        mcp_server: None,
        canonical_tool_id: canonical_tool_id.to_string(),
        effect_class,
        status: "denied".to_string(),
        is_error: true,
        output: json!({
            "denied": true,
            "reason": reason,
            "tool": tool_name,
        }),
        safe_error: Some(json!({"code": "unauthorized_tool_dispatch", "reason": reason})),
        effect_claim_id: None,
        duration_ms: 0,
        park_run_status: None,
    }
}

fn synthetic_steered_final_reply_outcome(tool_name: &str) -> ToolCallOutcome {
    ToolCallOutcome {
        mcp_server: None,
        canonical_tool_id: tool_name.to_string(),
        effect_class: EffectClass::FinalReply,
        status: "aborted_synthetic".to_string(),
        is_error: true,
        output: json!({
            "aborted": true,
            "reason": "new steering instruction arrived before final reply dispatch; read the steer and re-evaluate before replying",
            "tool": tool_name,
        }),
        safe_error: Some(json!({"code": "steered_before_final_reply"})),
        effect_claim_id: None,
        duration_ms: 0,
        park_run_status: None,
    }
}
