// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::compaction::{build_canonical_messages, maybe_compact_window};
use crate::prefix::assemble_or_load_prefix;
use crate::tools::{
    enforce_tool_output_cap, ToolCallOutcome, ToolCallRequest, ToolExecutionContext, ToolExecutor,
};
use crate::EngineError;
use petunia_db::{DbError, PetuniaDb, RecordUsageInput, RunLease};
use petunia_providers::{collect_turn_stream, ProviderRegistry, TurnRequest};
use petunia_types::{
    canonical_json_sha256, Authority, CallKind, CallOutcomeStatus, ContentBlock, EffectClass,
    ModelSpec, PetuniaConfig, RequestStatus, RunKind, RunStatus, SignalType, TranscriptRole,
    UserScope, UserStatus,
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
    /// with an independent lease-heartbeat task that self-aborts on lease loss.
    pub async fn execute_claimed_run(
        &self,
        lease: RunLease,
        external_cancel: CancellationToken,
        shutdown_token: CancellationToken,
    ) -> Result<ExecutionOutcome, EngineError> {
        let run_cancel = external_cancel.child_token();
        let heartbeat_stop = CancellationToken::new();

        // Spawn dedicated lease heartbeat on its own task; self-abort if lease is lost!
        let hb_handle = {
            let db = self.db.clone();
            let lease_clone = lease.clone();
            let hb_interval = Duration::from_secs(self.config.worker.heartbeat_seconds);
            let lease_secs = self.config.worker.lease_seconds;
            let run_cancel = run_cancel.clone();
            let hb_stop = heartbeat_stop.clone();

            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(hb_interval);
                ticker.tick().await; // skip immediate first tick
                loop {
                    tokio::select! {
                        _ = hb_stop.cancelled() => return,
                        _ = ticker.tick() => {
                            match db.renew_lease(&lease_clone, lease_secs).await {
                                Ok(Some(_)) => {}
                                Ok(None) => {
                                    warn!(run_id = %lease_clone.run_id, "lease lost on heartbeat; self-aborting run");
                                    run_cancel.cancel();
                                    return;
                                }
                                Err(e) => {
                                    warn!(run_id = %lease_clone.run_id, error = %e, "heartbeat error; self-aborting run");
                                    run_cancel.cancel();
                                    return;
                                }
                            }
                        }
                    }
                }
            })
        };

        let result = self
            .run_loop(&lease, run_cancel.clone(), shutdown_token)
            .await;

        heartbeat_stop.cancel();
        let _ = hb_handle.await;

        result
    }

    async fn run_loop(
        &self,
        lease: &RunLease,
        run_cancel: CancellationToken,
        shutdown_token: CancellationToken,
    ) -> Result<ExecutionOutcome, EngineError> {
        let user = self
            .db
            .get_user(&lease.user_email)
            .await?
            .ok_or_else(|| EngineError::Invariant(format!("missing user {}", lease.user_email)))?;

        if user.status != UserStatus::Active {
            let _ = self
                .db
                .fail_run_fenced(
                    lease,
                    lease.turn_count,
                    &json!({"code": "user_disabled", "message": "user was disabled before execution"}),
                )
                .await;
            return Ok(ExecutionOutcome::Failed("user_disabled".into()));
        }

        let mut active_authority = user.authority;
        let model_spec = self.model_for_authority(active_authority).clone();
        let main_provider = self.providers.resolve(&model_spec)?;
        let compaction_spec = self.config.auxiliary.compaction.clone();
        let compaction_provider = self.providers.resolve(&compaction_spec)?;

        let run_deadline = Instant::now() + Duration::from_secs(self.config.worker.run_timeout_seconds);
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

        loop {
            // Step-level SIGTERM drain: cleanly release lease at step boundary for next deployment.
            if shutdown_token.is_cancelled() {
                let released = self.db.release_lease_for_drain(lease, turn_index).await?;
                info!(run_id = %lease.run_id, released, "drained run at step boundary for SIGTERM");
                return Ok(if released {
                    ExecutionOutcome::DrainedForShutdown
                } else {
                    ExecutionOutcome::LeaseLost
                });
            }

            if Instant::now() >= run_deadline {
                let _ = self
                    .db
                    .fail_run_fenced(
                        lease,
                        turn_index,
                        &json!({"code": "run_timeout", "message": "run exceeded configured timeout"}),
                    )
                    .await;
                return Ok(ExecutionOutcome::Failed("run_timeout".into()));
            }

            if turn_index as u32 >= self.config.worker.max_turns {
                let _ = self
                    .db
                    .fail_run_fenced(
                        lease,
                        turn_index,
                        &json!({"code": "max_turns_exceeded", "max_turns": self.config.worker.max_turns}),
                    )
                    .await;
                return Ok(ExecutionOutcome::Failed("max_turns_exceeded".into()));
            }

            // ================================================================
            // BOUNDARY 1: Pre-LLM dispatch — Cancel wins; drain Steer in FIFO order.
            // ================================================================
            let pending_signals = match self.db.fetch_pending_signals_fenced(lease).await {
                Ok(s) => s,
                Err(DbError::LeaseLost { .. }) => return Ok(ExecutionOutcome::LeaseLost),
                Err(e) => return Err(e.into()),
            };

            if pending_signals.iter().any(|s| s.signal_type == SignalType::Cancel) {
                return self.finish_cancelled(lease, turn_index).await;
            }

            for sig in pending_signals {
                if sig.signal_type == SignalType::Steer {
                    // Re-resolve sender status & authority on consumption (never trust enqueue-time only).
                    let sender_opt = self.db.get_user(&sig.sender_email).await?;
                    let valid_sender = match sender_opt {
                        Some(ref s) if s.status == UserStatus::Active => {
                            let is_owner = s.email == lease.user_email;
                            let is_admin = s.authority == Authority::Admin;
                            if is_owner || is_admin {
                                // Authority ceiling can only narrow during an active run.
                                if is_owner && s.authority.rank() < active_authority.rank() {
                                    active_authority = s.authority;
                                }
                                true
                            } else {
                                false
                            }
                        }
                        _ => false,
                    };

                    if !valid_sender {
                        self.db
                            .mark_signal_consumed_fenced(lease, sig.signal_id, "rejected_stale", turn_index)
                            .await?;
                        continue;
                    }

                    let steer_text = sig
                        .payload
                        .get("message")
                        .or_else(|| sig.payload.get("text"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if !steer_text.is_empty() {
                        let content = json!([{"type": "text", "text": steer_text}]);
                        let est = (steer_text.len() / 4).max(1) as i32;
                        self.db
                            .append_transcript_fenced(
                                lease,
                                RunKind::Primary,
                                turn_index,
                                TranscriptRole::Steer,
                                &content,
                                None,
                                Some(est),
                            )
                            .await?;
                    }
                    self.db
                        .mark_signal_consumed_fenced(lease, sig.signal_id, "applied", turn_index)
                        .await?;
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
            }

            if run_cancel.is_cancelled() {
                // Distinguish lease loss vs live cancel signal.
                return self.handle_cancellation_or_lease_loss(lease, turn_index).await;
            }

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

            if let Some((_cp, _new_epoch)) = maybe_compact_window(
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
                run_cancel.clone(),
                false,
            )
            .await?
            {
                conv = self
                    .db
                    .get_conversation_scoped(&scope, lease.conversation_id)
                    .await?;
                window = self
                    .db
                    .load_active_primary_window(&scope, lease.conversation_id)
                    .await?;
            }

            let authorized_tools = self.tools.list_tools(active_authority).await;
            let prefix = assemble_or_load_prefix(
                &self.db,
                &scope,
                &user,
                &conv,
                &self.config.company_agents_md,
                &model_spec,
                authorized_tools,
                true,
            )
            .await?;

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
            let stream_res = main_provider
                .stream_turn(turn_req, run_cancel.clone())
                .await;

            let collected = match stream_res {
                Ok(stream) => collect_turn_stream(stream, &model_spec.model, |_| {}).await,
                Err(e) => {
                    let latency_ms = call_started.elapsed().as_millis() as i32;
                    let (req_id, partial_usage) = match &e {
                        petunia_providers::ProviderError::ApiStatus {
                            provider_request_id,
                            partial_usage,
                            ..
                        }
                        | petunia_providers::ProviderError::Stream {
                            provider_request_id,
                            partial_usage,
                            ..
                        } => (
                            provider_request_id.clone(),
                            partial_usage.as_deref().cloned(),
                        ),
                        _ => (None, None),
                    };
                    let usage = partial_usage.unwrap_or_else(petunia_types::NormalizedUsage::unavailable);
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
                            provider_request_id: req_id.as_deref(),
                            status: CallOutcomeStatus::Failed,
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

                    // One overflow compact-and-retry if provider signaled context length exceeded.
                    let err_lower = e.to_string().to_ascii_lowercase();
                    if !overflow_retried
                        && (err_lower.contains("context_length")
                            || err_lower.contains("maximum context")
                            || err_lower.contains("prompt is too long"))
                    {
                        overflow_retried = true;
                        let _ = maybe_compact_window(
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
                            run_cancel.clone(),
                            true,
                        )
                        .await?;
                        continue;
                    }

                    let _ = self
                        .db
                        .fail_run_fenced(lease, turn_index, &json!({"error": e.to_string()}))
                        .await;
                    return Ok(ExecutionOutcome::Failed(e.to_string()));
                }
            };

            let latency_ms = call_started.elapsed().as_millis() as i32;
            let call_status = if collected.cancelled {
                CallOutcomeStatus::Cancelled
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

            if let Some(prompt_tokens) = collected.usage.total_prompt_input_tokens() {
                let _ = self
                    .db
                    .update_conversation_usage(
                        &scope,
                        lease.conversation_id,
                        prompt_tokens,
                        prefix.prompt_epoch,
                    )
                    .await;
            }

            if collected.cancelled {
                // Commit visible text only (never unfinished reasoning/tool calls on abort).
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
                return self.handle_cancellation_or_lease_loss(lease, turn_index).await;
            }

            if let Some(err_msg) = collected.error {
                let _ = self
                    .db
                    .fail_run_fenced(lease, turn_index, &json!({"error": err_msg}))
                    .await;
                return Ok(ExecutionOutcome::Failed(err_msg));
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
                        // A steer or cancel arrived during finalization; loop back to Boundary 1!
                        turn_index += 1;
                        continue;
                    }
                    Err(DbError::LeaseLost { .. }) => return Ok(ExecutionOutcome::LeaseLost),
                    Err(e) => return Err(e.into()),
                }
            }

            // ================================================================
            // BOUNDARY 3: Tool batch dispatch (parallel reads, sequential writes,
            // synthetic closure in source order on cancel).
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
            let mut results: Vec<Option<IndexedToolOutcome>> =
                vec![None; classified.len()];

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
                    let cancel = run_cancel.clone();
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

            // 3b. Run mutating calls strictly sequentially, checking cancel before every write!
            let mut parked_status: Option<RunStatus> = None;
            for (idx, call_id, prov_id, name, args, eff) in &classified {
                if !eff.is_mutating() {
                    continue;
                }
                let cancel_pending = run_cancel.is_cancelled()
                    || self
                        .db
                        .fetch_pending_signals_fenced(lease)
                        .await
                        .map(|s| s.iter().any(|x| x.signal_type == SignalType::Cancel))
                        .unwrap_or(false);

                let outcome = if cancel_pending || parked_status.is_some() {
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
                            run_cancel.clone(),
                        )
                        .await
                };

                if let Some(park) = outcome.park_run_status {
                    parked_status = Some(park);
                }
                results[*idx] = Some((call_id.clone(), prov_id.clone(), name.clone(), outcome));
            }

            // 3c. Commit EVERY tool result in exact source order (preventing dangling tool calls!).
            let mut result_blocks = Vec::with_capacity(classified.len());
            for (idx, call_id, prov_id, name, args, eff) in classified {
                let (_, _, _, outcome) = results[idx]
                    .take()
                    .unwrap_or_else(|| (call_id.clone(), prov_id.clone(), name.clone(), synthetic_cancelled_outcome(&name, eff)));

                let args_sha = canonical_json_sha256(&args);
                let capped_output = enforce_tool_output_cap(
                    &outcome.output,
                    outcome.is_error,
                    self.config.compaction.max_tool_result_bytes_mcp,
                    None,
                );

                // Record immutable audit row in `tool_calls`.
                let unique_tc_id = format!("{}_{}_{}", lease.run_id.simple(), turn_index, call_id);
                let _ = self
                    .db
                    .record_tool_call(
                        &unique_tc_id,
                        lease.run_id,
                        turn_index,
                        outcome.mcp_server.as_deref(),
                        &outcome.canonical_tool_id,
                        &name,
                        &args,
                        &args_sha,
                        outcome.effect_class,
                        &outcome.status,
                        Some(&capped_output),
                        outcome.safe_error.as_ref(),
                        outcome.effect_claim_id.as_deref(),
                        Some(outcome.duration_ms),
                    )
                    .await;

                result_blocks.push(ContentBlock::ToolResult {
                    call_id,
                    provider_call_id: prov_id,
                    tool_name: name,
                    is_error: outcome.is_error,
                    content: capped_output,
                });
            }

            let res_json = serde_json::to_value(&result_blocks)
                .map_err(|e| EngineError::Invariant(e.to_string()))?;
            let est = (res_json.to_string().len() / 4).max(1) as i32;
            match self
                .db
                .append_transcript_fenced(
                    lease,
                    RunKind::Primary,
                    turn_index,
                    TranscriptRole::ToolResult,
                    &res_json,
                    None,
                    Some(est),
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

            turn_index += 1;
        }
    }

    fn model_for_authority(&self, authority: Authority) -> &ModelSpec {
        match authority {
            Authority::Executive | Authority::Admin => &self.config.roles.executive,
            Authority::Employee => &self.config.roles.employee,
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

    async fn handle_cancellation_or_lease_loss(
        &self,
        lease: &RunLease,
        turn_index: i32,
    ) -> Result<ExecutionOutcome, EngineError> {
        match self.db.fetch_pending_signals_fenced(lease).await {
            Ok(_) => self.finish_cancelled(lease, turn_index).await,
            Err(DbError::LeaseLost { .. }) => Ok(ExecutionOutcome::LeaseLost),
            Err(e) => Err(e.into()),
        }
    }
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
