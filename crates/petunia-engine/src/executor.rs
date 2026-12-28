// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::compaction::{build_canonical_messages, maybe_compact_window, CompactionOutcome};
use crate::prefix::assemble_or_load_prefix;
use crate::tools::{
    project_and_cap_tool_output, ToolCallOutcome, ToolCallRequest, ToolExecutionContext,
    ToolExecutor,
};
use crate::EngineError;
use petunia_db::transcripts::ToolCallAuditRecord;
use petunia_db::{
    DbError, DrainReleaseOutcome, PetuniaDb, RecordUsageInput, RunLease, SteerConsumeOutcome,
};
use petunia_providers::{collect_turn_stream_bounded, ProviderError, ProviderRegistry, TurnRequest};
use petunia_types::{
    canonical_json_sha256, sanitize_safe_output, Authority, CallKind, CallOutcomeStatus,
    ContentBlock, EffectClass, ModelSpec, NormalizedUsage, PetuniaConfig, RequestStatus, RunKind,
    RunStatus, SignalType, TranscriptRole, UserScope, UserStatus,
};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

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
        Self {
            db,
            config,
            providers,
            tools,
        }
    }

    /// Executes one claimed primary run through all 5 safe step boundaries (`SPEC.md` §6.2),
    /// with an independent lease-heartbeat task enforcing a monotonic local safety deadline.
    pub async fn execute_claimed_run(
        &self,
        lease: RunLease,
        user_cancel: CancellationToken,
        shutdown_token: CancellationToken,
    ) -> Result<ExecutionOutcome, EngineError> {
        let lease_cancel = CancellationToken::new();
        let heartbeat_stop = CancellationToken::new();

        // Spawn dedicated lease heartbeat with monotonic local safety deadline;
        // self-abort via `lease_cancel` (distinct from `user_cancel` and `shutdown_token`)
        // before lease expiry if renewal fails or stalls!
        let hb_handle = {
            let db = self.db.clone();
            let lease_clone = lease.clone();
            let hb_interval = Duration::from_secs(self.config.worker.heartbeat_seconds);
            let lease_secs = self.config.worker.lease_seconds;
            // Abort slightly ahead of DB lease expiry so two workers cannot overlap.
            let safety_margin_secs = (lease_secs / 6).clamp(1, 10);
            let safe_window = Duration::from_secs(lease_secs.saturating_sub(safety_margin_secs).max(1));
            let lease_cancel = lease_cancel.clone();
            let hb_stop = heartbeat_stop.clone();

            tokio::spawn(async move {
                let mut local_deadline = Instant::now() + safe_window;
                let mut next_tick = Instant::now() + hb_interval;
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
                            let renew_fut = db.renew_lease(&lease_clone, lease_secs);
                            let remaining = local_deadline.saturating_duration_since(Instant::now());
                            match tokio::time::timeout(remaining, renew_fut).await {
                                Ok(Ok(Some(_new_db_expiry))) => {
                                    local_deadline = Instant::now() + safe_window;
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
            .run_loop(&lease, user_cancel, lease_cancel.clone(), shutdown_token)
            .await;

        heartbeat_stop.cancel();
        let _ = hb_handle.await;

        result
    }

    async fn run_loop(
        &self,
        lease: &RunLease,
        user_cancel: CancellationToken,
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

        let _ = self
            .db
            .append_admin_event(
                Some(lease.run_id),
                Some(&lease.request_id),
                "run.started",
                &json!({"user_email": lease.user_email, "lease_epoch": lease.lease_epoch}),
            )
            .await;

        // Crash recovery: if a prior worker crashed AFTER committing a `ToolCall` row and BEFORE
        // committing its matching `ToolResult` row, synthetically close the dangling batch cleanly
        // so the model never receives an invalid open tool batch on reclaim.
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

            // Step-level SIGTERM drain: cleanly release lease at step boundary for next deployment.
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

            // Re-verify user status & authority on EVERY turn (mid-run disable or demotion takes effect!).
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
                    return self.finish_cancelled(lease, turn_index).await;
                }
                SignalDrainResult::Continue { .. } => {}
            }

            if lease_cancel.is_cancelled() {
                return Ok(ExecutionOutcome::LeaseLost);
            }
            if shutdown_token.is_cancelled() {
                return self.finish_drain(lease, turn_index).await;
            }
            if user_cancel.is_cancelled() {
                return self.finish_cancelled(lease, turn_index).await;
            }

            let model_spec = self.model_for_authority(active_authority).clone();
            let main_provider = self.providers.resolve(&model_spec)?;

            // Load active primary window & check hybrid compaction trigger.
            let scope = UserScope::new(&lease.user_email, active_authority);
            let mut conv = self
                .db
                .get_conversation_scoped(&scope, lease.conversation_id)
                .await?;
            let mut window = self
                .db
                .load_active_primary_window(&scope, lease.conversation_id)
                .await?;

            let compact_abort = combined_abort_token(&lease_cancel, &user_cancel, &shutdown_token);
            match maybe_compact_window(
                &self.db,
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
                compact_abort,
                false,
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
                    if user_cancel.is_cancelled() {
                        return self.finish_cancelled(lease, turn_index).await;
                    }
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

            let authorized_tools = self.tools.list_tools(active_authority).await;
            let (prefix, updated_conv) = match assemble_or_load_prefix(
                &self.db,
                lease,
                &scope,
                &user,
                &conv,
                &self.config.company_agents_md,
                &model_spec,
                authorized_tools,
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
            let stream_abort = combined_abort_token(&lease_cancel, &user_cancel, &shutdown_token);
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

            let stream_res = tokio::time::timeout(
                remaining_budget,
                main_provider.stream_turn(turn_req, stream_abort.clone()),
            )
            .await;

            let collected = match stream_res {
                Ok(Ok(stream)) => {
                    collect_turn_stream_bounded(
                        stream,
                        &model_spec.model,
                        idle_timeout,
                        Some(run_deadline),
                        stream_abort.clone(),
                        |_| {},
                    )
                    .await
                }
                Ok(Err(e)) => {
                    let latency_ms = call_started.elapsed().as_millis() as i32;
                    let usage = e
                        .partial_usage()
                        .cloned()
                        .unwrap_or_else(NormalizedUsage::unavailable);
                    let (cost_usd, completeness) =
                        self.config.pricing.compute_cost(&model_spec.model, &usage);
                    let _ = self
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
                                "error": e.to_string(),
                            }),
                        })
                        .await;

                    if !overflow_retried && e.is_context_overflow() {
                        overflow_retried = true;
                        let compact_abort =
                            combined_abort_token(&lease_cancel, &user_cancel, &shutdown_token);
                        match maybe_compact_window(
                            &self.db,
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
                            compact_abort,
                            true,
                        )
                        .await
                        {
                            Ok(CompactionOutcome::Compacted(_, _)) => continue,
                            Err(EngineError::Db(DbError::LeaseLost { .. })) => {
                                return Ok(ExecutionOutcome::LeaseLost);
                            }
                            _ => {}
                        }
                    }

                    return self
                        .finish_failed(
                            lease,
                            turn_index,
                            &json!({"error": e.to_string()}),
                            &e.to_string(),
                        )
                        .await;
                }
                Err(_) => {
                    let latency_ms = call_started.elapsed().as_millis() as i32;
                    let usage = NormalizedUsage::unavailable();
                    let (cost_usd, completeness) =
                        self.config.pricing.compute_cost(&model_spec.model, &usage);
                    let _ = self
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
                        .await;
                    return self
                        .finish_failed(
                            lease,
                            turn_index,
                            &json!({"code": "run_timeout", "message": "model stream open exceeded run deadline"}),
                            "run_timeout",
                        )
                        .await;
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

            // Lease-fenced conversation token usage update (skipped if lease already lost).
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
                // User cancel: commit visible text only (never unfinished reasoning/tool calls).
                if !collected.text.is_empty() {
                    let _ = self
                        .db
                        .append_transcript_fenced(
                            lease,
                            RunKind::Primary,
                            turn_index,
                            TranscriptRole::Assistant,
                            &json!([{"type": "text", "text": collected.text}]),
                            None,
                            Some((collected.text.len() / 4).max(1) as i32),
                        )
                        .await;
                }
                return self.finish_cancelled(lease, turn_index).await;
            }

            if let Some(err) = collected.error {
                // Uniform overflow compact-and-retry for in-stream SSE context-overflow errors too!
                if !overflow_retried && err.is_context_overflow() {
                    overflow_retried = true;
                    let compact_abort =
                        combined_abort_token(&lease_cancel, &user_cancel, &shutdown_token);
                    match maybe_compact_window(
                        &self.db,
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
                        compact_abort,
                        true,
                    )
                    .await
                    {
                        Ok(CompactionOutcome::Compacted(_, _)) => continue,
                        Err(EngineError::Db(DbError::LeaseLost { .. })) => {
                            return Ok(ExecutionOutcome::LeaseLost);
                        }
                        _ => {}
                    }
                }

                // NEVER dispatch tool calls from refused, incomplete, timed-out, or errored turns!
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
                        &json!({"code": err_code, "error": err.to_string()}),
                        &err.to_string(),
                    )
                    .await;
            }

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
                        call_id.clone(),
                        provider_call_id.clone(),
                        name.clone(),
                        arguments.clone(),
                    )),
                    _ => None,
                })
                .collect();

            let role = if tool_calls.is_empty() {
                TranscriptRole::Assistant
            } else {
                TranscriptRole::ToolCall
            };
            let blocks_json = serde_json::to_value(&collected.blocks)
                .map_err(|e| EngineError::Invariant(e.to_string()))?;
            let provider_meta = json!({
                "origin": model_spec.origin(),
                "provider": model_spec.provider,
                "api_protocol": model_spec.api_protocol.as_str(),
                "model": collected.served_model,
                "provider_request_id": collected.provider_request_id,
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
                            &collected.text,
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
                            return Ok(ExecutionOutcome::Completed);
                        }
                        Err(DbError::Conflict(msg)) if msg == "pending_signal_arrived" => {
                            // Evaluate pending signals BEFORE looping into another LLM call so
                            // rejected/stale signals never cause a spurious trailing-assistant turn.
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
                                    return self.finish_cancelled(lease, turn_index + 1).await;
                                }
                                SignalDrainResult::Continue { applied_steers } => {
                                    if applied_steers > 0 {
                                        turn_index += 1;
                                        break;
                                    }
                                    // Zero signals were applied (all late signals were stale/rejected);
                                    // retry completion immediately!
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
            // BOUNDARY 3: Tool batch dispatch (parallel reads, sequential writes,
            // fail-closed lease/signal checks, synthetic closure in source order).
            // ================================================================
            let ctx = ToolExecutionContext {
                run_id: lease.run_id,
                request_id: lease.request_id.clone(),
                conversation_id: lease.conversation_id,
                user_email: lease.user_email.clone(),
                authority: active_authority,
                turn_index,
                lease_owner: lease.lease_owner.clone(),
                lease_epoch: lease.lease_epoch,
            };

            let mut classified = Vec::with_capacity(tool_calls.len());
            for (idx, (call_id, prov_id, name, args)) in tool_calls.into_iter().enumerate() {
                let (_canon, eff) = self.tools.classify_tool(&name).await;
                classified.push((idx, call_id, prov_id, name, args, eff));
            }

            type IndexedToolOutcome = (String, Option<String>, String, ToolCallOutcome);
            let mut results: Vec<Option<IndexedToolOutcome>> = vec![None; classified.len()];

            let tool_abort = combined_abort_token(&lease_cancel, &user_cancel, &CancellationToken::new());

            // 3a. Run read-only calls concurrently with bounded semaphore.
            let read_sem = Arc::new(Semaphore::new(8));
            let mut read_handles = Vec::new();
            for (idx, call_id, prov_id, name, args, eff) in &classified {
                if *eff == EffectClass::Read {
                    let idx = *idx;
                    let call_id = call_id.clone();
                    let prov_id = prov_id.clone();
                    let name = name.clone();
                    let args = args.clone();
                    let tools = self.tools.clone();
                    let ctx = ctx.clone();
                    let cancel = tool_abort.clone();
                    let sem = read_sem.clone();

                    read_handles.push(tokio::spawn(async move {
                        let _permit = sem.acquire_owned().await;
                        let outcome = if cancel.is_cancelled() {
                            synthetic_cancelled_outcome(&name, EffectClass::Read)
                        } else {
                            tools
                                .execute_tool(
                                    &ctx,
                                    &ToolCallRequest {
                                        tool_call_id: call_id.clone(),
                                        external_name: name.clone(),
                                        arguments: args,
                                    },
                                    cancel,
                                )
                                .await
                        };
                        (idx, call_id, prov_id, name, outcome)
                    }));
                }
            }
            for h in read_handles {
                if let Ok((idx, call_id, prov_id, name, outcome)) = h.await {
                    results[idx] = Some((call_id, prov_id, name, outcome));
                }
            }

            // 3b. Run mutating & FinalReply calls strictly sequentially, failing closed on lease/DB error!
            let mut parked_status: Option<RunStatus> = None;
            let mut cancel_triggered = false;

            for (idx, call_id, prov_id, name, args, eff) in &classified {
                if !eff.is_mutating() {
                    continue;
                }
                if lease_cancel.is_cancelled() {
                    return Ok(ExecutionOutcome::LeaseLost);
                }

                let check_steer = *eff == EffectClass::FinalReply;
                let sig_check = match self
                    .db
                    .check_pre_write_signals_fenced(lease, turn_index, check_steer)
                    .await
                {
                    Ok(c) => c,
                    Err(DbError::LeaseLost { .. }) => return Ok(ExecutionOutcome::LeaseLost),
                    Err(e) => return Err(e.into()), // Fail closed — NEVER dispatch write on DB error!
                };

                if user_cancel.is_cancelled() || sig_check.authorized_cancel {
                    cancel_triggered = true;
                }

                let outcome = if cancel_triggered || parked_status.is_some() {
                    synthetic_cancelled_outcome(name, *eff)
                } else if check_steer && sig_check.authorized_steer {
                    synthetic_steered_final_reply_outcome(name)
                } else {
                    self.tools
                        .execute_tool(
                            &ctx,
                            &ToolCallRequest {
                                tool_call_id: call_id.clone(),
                                external_name: name.clone(),
                                arguments: args.clone(),
                            },
                            tool_abort.clone(),
                        )
                        .await
                };

                if let Some(park) = outcome.park_run_status {
                    parked_status = Some(park);
                }
                results[*idx] = Some((call_id.clone(), prov_id.clone(), name.clone(), outcome));
            }

            if lease_cancel.is_cancelled() {
                return Ok(ExecutionOutcome::LeaseLost);
            }

            // 3c. Build source-ordered ToolResults & audit rows, then commit ATOMICALLY with turn_count!
            let mut result_blocks = Vec::with_capacity(classified.len());
            let mut audits = Vec::with_capacity(classified.len());
            for (idx, call_id, prov_id, name, args, eff) in classified {
                let (_, _, _, outcome) = results[idx].take().unwrap_or_else(|| {
                    (
                        call_id.clone(),
                        prov_id.clone(),
                        name.clone(),
                        synthetic_cancelled_outcome(&name, eff),
                    )
                });

                let args_sha = canonical_json_sha256(&args);
                let unique_tc_id = format!("{}_{}_{}", lease.run_id.simple(), turn_index, call_id);
                let safe_output = project_and_cap_tool_output(
                    self.tools.as_ref(),
                    &ctx,
                    &unique_tc_id,
                    &outcome.output,
                    outcome.is_error,
                    self.config.compaction.max_tool_result_bytes_mcp,
                )
                .await;
                let safe_error = outcome.safe_error.as_ref().map(sanitize_safe_output);

                audits.push(ToolCallAuditRecord {
                    tool_call_id: unique_tc_id,
                    turn_index,
                    mcp_server: outcome.mcp_server,
                    canonical_tool_id: outcome.canonical_tool_id,
                    external_tool_name: name.clone(),
                    arguments: sanitize_safe_output(&args),
                    arguments_sha256: args_sha,
                    effect_class: outcome.effect_class,
                    status: outcome.status,
                    safe_output: Some(safe_output.clone()),
                    safe_error,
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

            match self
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
                    parked_status,
                )
                .await
            {
                Ok(_) => {}
                Err(DbError::LeaseLost { .. }) => return Ok(ExecutionOutcome::LeaseLost),
                Err(e) => return Err(e.into()),
            }

            if let Some(park) = parked_status {
                return match park {
                    RunStatus::WaitingConfirmation => Ok(ExecutionOutcome::WaitingConfirmation),
                    RunStatus::ReconciliationRequired => {
                        Ok(ExecutionOutcome::ReconciliationRequired)
                    }
                    _ => Ok(ExecutionOutcome::Failed(format!("parked with {park:?}"))),
                };
            }

            if cancel_triggered || user_cancel.is_cancelled() {
                return self.finish_cancelled(lease, next_turn).await;
            }

            turn_index = next_turn;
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

        for (call_id, prov_id, name, args) in calls {
            let (canon, eff) = self.tools.classify_tool(&name).await;
            let safe_out = json!({
                "aborted": true,
                "reason": "previous worker crashed before tool results were recorded; do not assume write succeeded without checking state",
                "tool": name,
            });
            let unique_tc_id = format!("{}_{}_{}_recover", lease.run_id.simple(), crash_turn, call_id);
            audits.push(ToolCallAuditRecord {
                tool_call_id: unique_tc_id,
                turn_index: crash_turn,
                mcp_server: None,
                canonical_tool_id: canon,
                external_tool_name: name.clone(),
                arguments: sanitize_safe_output(&args),
                arguments_sha256: canonical_json_sha256(&args),
                effect_class: eff,
                status: "aborted_synthetic".to_string(),
                safe_output: Some(safe_out.clone()),
                safe_error: Some(json!({"code": "worker_crash_recovery"})),
                effect_claim_id: None,
                duration_ms: Some(0),
            });
            result_blocks.push(ContentBlock::ToolResult {
                call_id,
                provider_call_id: prov_id,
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
        // First atomically validate all pending Cancel signals under the fenced run lock
        // (marking unauthorized/disabled cancels `rejected_stale` immediately).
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

        // Atomically consume pending Steer signals in FIFO order (single tx per steer).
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
        match self
            .db
            .fail_run_fenced(lease, turn_index, error_payload)
            .await
        {
            Ok(RunStatus::ReconciliationRequired) => Ok(ExecutionOutcome::ReconciliationRequired),
            Ok(_) => Ok(ExecutionOutcome::Failed(reason.to_string())),
            Err(DbError::LeaseLost { .. }) => Ok(ExecutionOutcome::LeaseLost),
            Err(e) => Err(e.into()),
        }
    }

    async fn finish_cancelled(
        &self,
        lease: &RunLease,
        turn_index: i32,
    ) -> Result<ExecutionOutcome, EngineError> {
        match self.db.cancel_run_fenced(lease, turn_index).await {
            Ok(RunStatus::ReconciliationRequired) => {
                let _ = self
                    .db
                    .append_admin_event(
                        Some(lease.run_id),
                        Some(&lease.request_id),
                        "run.reconciliation_required",
                        &json!({"reason": "cancel_during_ambiguous_write"}),
                    )
                    .await;
                Ok(ExecutionOutcome::ReconciliationRequired)
            }
            Ok(_) => {
                let _ = self
                    .db
                    .append_admin_event(
                        Some(lease.run_id),
                        Some(&lease.request_id),
                        "run.cancelled",
                        &json!({"turn_index": turn_index}),
                    )
                    .await;
                Ok(ExecutionOutcome::Cancelled)
            }
            Err(DbError::LeaseLost { .. }) => Ok(ExecutionOutcome::LeaseLost),
            Err(e) => Err(e.into()),
        }
    }
}

/// Returns a child token that cancels as soon as any of the three parent tokens cancels.
fn combined_abort_token(
    a: &CancellationToken,
    b: &CancellationToken,
    c: &CancellationToken,
) -> CancellationToken {
    let out = CancellationToken::new();
    if a.is_cancelled() || b.is_cancelled() || c.is_cancelled() {
        out.cancel();
        return out;
    }
    let a = a.clone();
    let b = b.clone();
    let c = c.clone();
    let out_clone = out.clone();
    tokio::spawn(async move {
        tokio::select! {
            _ = a.cancelled() => out_clone.cancel(),
            _ = b.cancelled() => out_clone.cancel(),
            _ = c.cancelled() => out_clone.cancel(),
            _ = out_clone.cancelled() => {}
        }
    });
    out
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
