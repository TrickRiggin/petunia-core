// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::EngineError;
use petunia_db::{
    ActiveWindow, CompactionCheckpointRow, ConversationRow, PetuniaDb, RecordUsageInput, RunLease,
    TranscriptRow,
};
use petunia_providers::{collect_turn_stream_bounded, ModelProvider, TurnRequest};
use petunia_types::{
    wrap_untrusted_content, CallKind, CallOutcomeStatus, CanonicalMessage, CanonicalRole,
    CompactionConfig, CompactionSummary, ContentBlock, ModelOrigin, ModelSpec, NormalizedUsage,
    PinnedState, PricingTable, TranscriptRole,
};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

#[derive(Debug)]
pub enum CompactionOutcome {
    Skipped,
    Compacted(CompactionCheckpointRow, i64),
    Cancelled,
    Failed(String),
}

/// Reconstructs `Vec<CanonicalMessage>` from `ActiveWindow`:
/// `[latest checkpoint summary + pinned_state (if any)] + primary rows where seq >= first_kept_seq`.
/// Preserves explicit `origin` metadata from `transcripts.provider_metadata` and wraps externally
/// ingested untrusted user messages in an escaped `<untrusted-content>` envelope at prompt build time.
pub fn build_canonical_messages(window: &ActiveWindow) -> Vec<CanonicalMessage> {
    let mut messages = Vec::new();

    if let Some(cp) = &window.latest_checkpoint {
        let rendered = render_checkpoint_message(cp);
        messages.push(CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text(rendered)],
            origin: None,
        });
    }

    for row in &window.rows {
        let mut blocks: Vec<ContentBlock> =
            serde_json::from_value(row.content.clone()).unwrap_or_else(|_| {
                vec![ContentBlock::text(row.content.to_string())]
            });

        // Apply untrusted-content isolation envelope for externally ingested user messages.
        if row.role == TranscriptRole::User
            && let Some(meta) = row.provider_metadata.as_ref()
            && meta
                .get("ingested_untrusted_external")
                .and_then(Value::as_bool)
                == Some(true)
        {
            let source = meta
                .get("source_channel")
                .and_then(Value::as_str)
                .unwrap_or("external_channel");
            for blk in &mut blocks {
                if let ContentBlock::Text { text, .. } = blk {
                    *text = wrap_untrusted_content(source, "external", text);
                }
            }
        }

        let origin: Option<ModelOrigin> = row
            .provider_metadata
            .as_ref()
            .and_then(|m| m.get("origin"))
            .and_then(|o| serde_json::from_value(o.clone()).ok());

        let role = match row.role {
            TranscriptRole::User | TranscriptRole::Steer | TranscriptRole::SystemNote => {
                CanonicalRole::User
            }
            TranscriptRole::Assistant | TranscriptRole::ToolCall => CanonicalRole::Assistant,
            TranscriptRole::ToolResult => CanonicalRole::Tool,
            TranscriptRole::CompactionCheckpoint => continue,
        };
        if !blocks.is_empty() {
            messages.push(CanonicalMessage {
                role,
                blocks,
                origin,
            });
        }
    }

    messages
}

fn render_checkpoint_message(cp: &CompactionCheckpointRow) -> String {
    format!(
        "[COMPACTION CHECKPOINT — covers transcript seq <= {}, keeping verbatim seq >= {}]\n\
         Summary:\n{}\n\n\
         Deterministic Operational State Pin (authoritative receipts & claims from database):\n{}",
        cp.covers_through_seq,
        cp.first_kept_seq,
        serde_json::to_string_pretty(&cp.summary).unwrap_or_else(|_| cp.summary.to_string()),
        serde_json::to_string_pretty(&cp.pinned_state)
            .unwrap_or_else(|_| cp.pinned_state.to_string()),
    )
}

/// Computes hybrid token count (`SPEC.md` §6.1):
/// uses provider-reported `last_prompt_tokens` for the current `prompt_epoch` plus
/// character-based delta estimates ONLY for rows appended after `last_usage_at`.
pub fn estimate_effective_prompt_tokens(conv: &ConversationRow, window: &ActiveWindow) -> u64 {
    if conv.last_usage_epoch == Some(conv.prompt_epoch)
        && let (Some(base), Some(usage_at)) = (conv.last_prompt_tokens, conv.last_usage_at)
    {
        let delta: u64 = window
            .rows
            .iter()
            .filter(|r| r.created_at > usage_at)
            .map(estimate_row_tokens)
            .sum();
        return (base.max(0) as u64).saturating_add(delta);
    }

    let cp_tokens = window
        .latest_checkpoint
        .as_ref()
        .and_then(|c| c.tokens_after)
        .unwrap_or(0)
        .max(0) as u64;
    let row_tokens: u64 = window.rows.iter().map(estimate_row_tokens).sum();
    cp_tokens.saturating_add(row_tokens)
}

pub fn estimate_row_tokens(row: &TranscriptRow) -> u64 {
    if let Some(est) = row.token_estimate
        && est > 0
    {
        return est as u64;
    }
    let bytes = serde_json::to_vec(&row.content).map(|v| v.len()).unwrap_or(0);
    ((bytes / 4) as u64).max(1)
}

/// Determines the compaction split `(covers_through_seq, first_kept_seq)` using a token budget
/// (`keep_recent_tokens`) while NEVER splitting a `ToolCall`/`ToolResult` pair.
pub fn select_compaction_split(
    rows: &[TranscriptRow],
    keep_recent_tokens: u64,
) -> Option<(i64, i64)> {
    if rows.len() < 2 {
        return None;
    }

    let mut group_starts: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < rows.len() {
        group_starts.push(i);
        let has_tool_call = row_has_tool_call(&rows[i]);
        i += 1;
        if has_tool_call {
            while i < rows.len() && rows[i].role == TranscriptRole::ToolResult {
                i += 1;
            }
        }
    }

    if group_starts.len() < 2 {
        return None;
    }

    let mut kept_tokens = 0u64;
    let mut keep_group_idx = group_starts.len() - 1;

    for g_idx in (0..group_starts.len()).rev() {
        let start = group_starts[g_idx];
        let end = if g_idx + 1 < group_starts.len() {
            group_starts[g_idx + 1]
        } else {
            rows.len()
        };
        let group_tokens: u64 = rows[start..end].iter().map(estimate_row_tokens).sum();
        if g_idx == group_starts.len() - 1
            || kept_tokens.saturating_add(group_tokens) <= keep_recent_tokens
        {
            kept_tokens = kept_tokens.saturating_add(group_tokens);
            keep_group_idx = g_idx;
        } else {
            break;
        }
    }

    if keep_group_idx == 0 {
        return None;
    }

    let first_kept_idx = group_starts[keep_group_idx];
    let covers_through_seq = rows[first_kept_idx - 1].seq;
    let first_kept_seq = rows[first_kept_idx].seq;
    Some((covers_through_seq, first_kept_seq))
}

fn row_has_tool_call(row: &TranscriptRow) -> bool {
    if row.role == TranscriptRole::ToolCall {
        return true;
    }
    if let Ok(blocks) = serde_json::from_value::<Vec<ContentBlock>>(row.content.clone()) {
        return blocks
            .iter()
            .any(|b| matches!(b, ContentBlock::ToolCall { .. }));
    }
    false
}

/// Checks hybrid compaction threshold and, when exceeded (or `force = true`), executes structured
/// compaction on the auxiliary compaction model, persists conversation-wide deterministic
/// `pinned_state`, logs `call_kind = compaction` usage on BOTH success and pre-stream failure,
/// rejects malformed summaries without advancing the checkpoint, and bumps `prompt_epoch`.
#[allow(clippy::too_many_arguments)]
pub async fn maybe_compact_window(
    db: &PetuniaDb,
    lease: &RunLease,
    conv: &ConversationRow,
    window: &ActiveWindow,
    turn_index: i32,
    main_model: &ModelSpec,
    compaction_model: &ModelSpec,
    compaction_provider: Arc<dyn ModelProvider>,
    compaction_cfg: &CompactionConfig,
    pricing: &PricingTable,
    idle_timeout: Duration,
    deadline: Option<Instant>,
    cancel: CancellationToken,
    force: bool,
) -> Result<CompactionOutcome, EngineError> {
    if !compaction_cfg.enabled && !force {
        return Ok(CompactionOutcome::Skipped);
    }

    let effective_tokens = estimate_effective_prompt_tokens(conv, window);
    let usable = main_model
        .context_window
        .saturating_sub(compaction_cfg.reserve_tokens);
    let trigger_at = ((usable as f64) * compaction_cfg.threshold) as u64;

    if !force && effective_tokens < trigger_at {
        return Ok(CompactionOutcome::Skipped);
    }

    let Some((covers_through_seq, first_kept_seq)) =
        select_compaction_split(&window.rows, compaction_cfg.keep_recent_tokens)
    else {
        return Ok(CompactionOutcome::Skipped);
    };

    // Serialize rows <= covers_through_seq: strip opaque reasoning and cap ONLY tool-result payloads
    // so user instructions and steers are NEVER silently truncated.
    let mut transcript_digest = String::new();
    if let Some(prev_cp) = &window.latest_checkpoint {
        transcript_digest.push_str("Previous compaction summary:\n");
        transcript_digest.push_str(&prev_cp.summary.to_string());
        transcript_digest.push_str("\n\n");
    }
    for row in window.rows.iter().filter(|r| r.seq <= covers_through_seq) {
        let cleaned = digest_row_preserving_user_instructions(row, 4096);
        transcript_digest.push_str(&format!(
            "[seq={} role={}] {}\n",
            row.seq,
            row.role.as_str(),
            cleaned
        ));
    }

    let prior_staged_paths: Vec<String> = window
        .latest_checkpoint
        .as_ref()
        .and_then(|cp| cp.pinned_state.get("staged_artifact_paths"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();

    let pinned_state: PinnedState = db
        .extract_pinned_state(conv.conversation_id, &prior_staged_paths)
        .await?;
    let pinned_str = serde_json::to_string_pretty(&pinned_state).unwrap_or_default();

    let system_prompt = "\
You are a context compaction summarizer. Produce ONLY valid JSON matching this schema:\n\
{\"goal\": string, \"verified_facts\": [string], \"decisions_and_constraints\": [string], \
\"errors_and_fixes\": [string], \"remaining_steps\": [string]}.\n\
Preserve exact IDs, file paths, receipt IDs, and user instructions. Do not invent facts.";

    let user_prompt = format!(
        "Compact the following conversation history.\n\n\
         Authoritative database state (must stay consistent):\n{pinned_str}\n\n\
         History to summarize:\n{transcript_digest}"
    );

    let req = TurnRequest {
        model: compaction_model.clone(),
        prompt_cache_key: format!("petunia:compact:{}", conv.conversation_id),
        system_blocks: vec![system_prompt.to_string()],
        tools: Vec::new(),
        messages: vec![CanonicalMessage {
            role: CanonicalRole::User,
            blocks: vec![ContentBlock::text(user_prompt)],
            origin: None,
        }],
        allow_parallel_tool_calls: false,
    };

    let started = Instant::now();
    let stream_res = match deadline {
        Some(dl) => {
            let remaining = dl.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                let usage = NormalizedUsage::unavailable();
                let (cost_usd, cost_completeness) =
                    pricing.compute_cost(&compaction_model.model, &usage);
                let _ = db
                    .record_ai_usage(RecordUsageInput {
                        run_id: Some(lease.run_id),
                        parent_run_id: None,
                        request_id: Some(&lease.request_id),
                        user_email: Some(&lease.user_email),
                        call_kind: CallKind::Compaction,
                        turn_index: Some(turn_index),
                        provider: &compaction_model.provider,
                        api_protocol: compaction_model.api_protocol,
                        requested_model: &compaction_model.model,
                        served_model: &compaction_model.model,
                        provider_request_id: None,
                        status: CallOutcomeStatus::Timeout,
                        usage: &usage,
                        cost_usd,
                        cost_completeness,
                        latency_ms: Some(0),
                        metadata: &json!({"error": "deadline_exceeded_before_compaction"}),
                    })
                    .await;
                return Ok(CompactionOutcome::Failed("compaction_timeout".into()));
            }
            match tokio::time::timeout(
                remaining,
                compaction_provider.stream_turn(req, cancel.clone()),
            )
            .await
            {
                Ok(res) => res,
                Err(_) => {
                    let latency_ms = started.elapsed().as_millis() as i32;
                    let usage = NormalizedUsage::unavailable();
                    let (cost_usd, cost_completeness) =
                        pricing.compute_cost(&compaction_model.model, &usage);
                    let _ = db
                        .record_ai_usage(RecordUsageInput {
                            run_id: Some(lease.run_id),
                            parent_run_id: None,
                            request_id: Some(&lease.request_id),
                            user_email: Some(&lease.user_email),
                            call_kind: CallKind::Compaction,
                            turn_index: Some(turn_index),
                            provider: &compaction_model.provider,
                            api_protocol: compaction_model.api_protocol,
                            requested_model: &compaction_model.model,
                            served_model: &compaction_model.model,
                            provider_request_id: None,
                            status: CallOutcomeStatus::Timeout,
                            usage: &usage,
                            cost_usd,
                            cost_completeness,
                            latency_ms: Some(latency_ms),
                            metadata: &json!({"error": "compaction_stream_open_timeout"}),
                        })
                        .await;
                    return Ok(CompactionOutcome::Failed("compaction_timeout".into()));
                }
            }
        }
        None => compaction_provider.stream_turn(req, cancel.clone()).await,
    };

    let stream = match stream_res {
        Ok(s) => s,
        Err(e) => {
            let latency_ms = started.elapsed().as_millis() as i32;
            let usage = e
                .partial_usage()
                .cloned()
                .unwrap_or_else(NormalizedUsage::unavailable);
            let (cost_usd, cost_completeness) =
                pricing.compute_cost(&compaction_model.model, &usage);
            let _ = db
                .record_ai_usage(RecordUsageInput {
                    run_id: Some(lease.run_id),
                    parent_run_id: None,
                    request_id: Some(&lease.request_id),
                    user_email: Some(&lease.user_email),
                    call_kind: CallKind::Compaction,
                    turn_index: Some(turn_index),
                    provider: &compaction_model.provider,
                    api_protocol: compaction_model.api_protocol,
                    requested_model: &compaction_model.model,
                    served_model: &compaction_model.model,
                    provider_request_id: e.provider_request_id(),
                    status: if e.is_timeout() {
                        CallOutcomeStatus::Timeout
                    } else {
                        CallOutcomeStatus::Failed
                    },
                    usage: &usage,
                    cost_usd,
                    cost_completeness,
                    latency_ms: Some(latency_ms),
                    metadata: &json!({
                        "covers_through_seq": covers_through_seq,
                        "first_kept_seq": first_kept_seq,
                        "error": e.to_string(),
                    }),
                })
                .await;
            return Ok(CompactionOutcome::Failed(e.to_string()));
        }
    };

    let collected = collect_turn_stream_bounded(
        stream,
        &compaction_model.model,
        idle_timeout,
        deadline,
        cancel.clone(),
        |_| {},
    )
    .await;
    let latency_ms = started.elapsed().as_millis() as i32;

    let call_status = if collected.cancelled {
        CallOutcomeStatus::Cancelled
    } else if collected.timed_out {
        CallOutcomeStatus::Timeout
    } else if collected.error.is_some() {
        CallOutcomeStatus::Failed
    } else {
        CallOutcomeStatus::Completed
    };

    let (cost_usd, cost_completeness) =
        pricing.compute_cost(&collected.served_model, &collected.usage);
    let usage_id = db
        .record_ai_usage(RecordUsageInput {
            run_id: Some(lease.run_id),
            parent_run_id: None,
            request_id: Some(&lease.request_id),
            user_email: Some(&lease.user_email),
            call_kind: CallKind::Compaction,
            turn_index: Some(turn_index),
            provider: &compaction_model.provider,
            api_protocol: compaction_model.api_protocol,
            requested_model: &compaction_model.model,
            served_model: &collected.served_model,
            provider_request_id: collected.provider_request_id.as_deref(),
            status: call_status,
            usage: &collected.usage,
            cost_usd,
            cost_completeness,
            latency_ms: Some(latency_ms),
            metadata: &json!({
                "covers_through_seq": covers_through_seq,
                "first_kept_seq": first_kept_seq,
            }),
        })
        .await?;

    // Fault rule (SPEC §11): on cancel, timeout, or error, commit NO partial checkpoint!
    if collected.cancelled {
        return Ok(CompactionOutcome::Cancelled);
    }
    if let Some(err) = collected.error {
        return Ok(CompactionOutcome::Failed(err.to_string()));
    }

    // Strict schema validation: reject malformed summary JSON WITHOUT advancing checkpoint!
    let summary_val = match parse_validated_summary(&collected.text) {
        Ok(v) => v,
        Err(reason) => {
            return Ok(CompactionOutcome::Failed(reason));
        }
    };

    let kept_tokens: i64 = window
        .rows
        .iter()
        .filter(|r| r.seq >= first_kept_seq)
        .map(estimate_row_tokens)
        .sum::<u64>() as i64;
    let summary_tokens = (summary_val.to_string().len() / 4) as i64;

    let (checkpoint, new_epoch) = db
        .commit_compaction_checkpoint_fenced(
            lease,
            turn_index,
            covers_through_seq,
            first_kept_seq,
            &summary_val,
            &pinned_state,
            Some(effective_tokens as i64),
            Some(kept_tokens + summary_tokens),
            Some(usage_id),
        )
        .await?;

    Ok(CompactionOutcome::Compacted(checkpoint, new_epoch))
}

/// Strictly validates the compaction model's JSON against `CompactionSummary`.
/// Returns `Err` on malformed JSON or empty `goal` so we never advance the checkpoint on junk.
pub fn parse_validated_summary(raw: &str) -> Result<Value, String> {
    let trimmed = raw
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
    let parsed: CompactionSummary = serde_json::from_str(trimmed)
        .map_err(|e| format!("malformed compaction summary JSON: {e}"))?;
    if parsed.goal.trim().is_empty() {
        return Err("compaction summary goal must be non-empty".to_string());
    }
    serde_json::to_value(parsed).map_err(|e| e.to_string())
}

/// Strips `OpaqueReasoning` blocks and caps ONLY `ToolResult` content payloads to `max_tool_chars`,
/// preserving `User`, `Steer`, and `Assistant` instructions intact.
pub fn digest_row_preserving_user_instructions(
    row: &TranscriptRow,
    max_tool_chars: usize,
) -> String {
    if let Ok(blocks) = serde_json::from_value::<Vec<ContentBlock>>(row.content.clone()) {
        let mut cleaned: Vec<ContentBlock> = Vec::with_capacity(blocks.len());
        for blk in blocks {
            match blk {
                ContentBlock::OpaqueReasoning { .. } => {}
                ContentBlock::ToolResult {
                    call_id,
                    provider_call_id,
                    tool_name,
                    is_error,
                    content,
                } => {
                    let s = match &content {
                        Value::String(s) => s.clone(),
                        other => serde_json::to_string(other).unwrap_or_default(),
                    };
                    let capped_val = if s.chars().count() > max_tool_chars {
                        let snippet: String = s.chars().take(max_tool_chars).collect();
                        json!({"truncated_for_compaction": true, "preview": snippet})
                    } else {
                        content
                    };
                    cleaned.push(ContentBlock::ToolResult {
                        call_id,
                        provider_call_id,
                        tool_name,
                        is_error,
                        content: capped_val,
                    });
                }
                other => cleaned.push(other),
            }
        }
        return serde_json::to_string(&cleaned).unwrap_or_default();
    }
    row.content.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use time::OffsetDateTime;
    use petunia_types::RunKind;
    use uuid::Uuid;

    fn mk_row(seq: i64, role: TranscriptRole, content: Value, est: i32) -> TranscriptRow {
        TranscriptRow {
            seq,
            conversation_id: Uuid::nil(),
            run_id: Uuid::nil(),
            run_kind: RunKind::Primary,
            turn_index: seq as i32,
            role,
            content,
            provider_metadata: None,
            token_estimate: Some(est),
            created_at: OffsetDateTime::now_utc(),
        }
    }

    #[test]
    fn compaction_split_never_breaks_tool_call_result_pair() {
        let rows = vec![
            mk_row(1, TranscriptRole::User, json!([{"type":"text","text":"old1"}]), 500),
            mk_row(2, TranscriptRole::Assistant, json!([{"type":"text","text":"old2"}]), 500),
            mk_row(
                3,
                TranscriptRole::ToolCall,
                json!([{"type":"tool_call","call_id":"c1","name":"read","arguments":{}}]),
                300,
            ),
            mk_row(
                4,
                TranscriptRole::ToolResult,
                json!([{"type":"tool_result","call_id":"c1","tool_name":"read","is_error":false,"content":"ok"}]),
                300,
            ),
            mk_row(5, TranscriptRole::Assistant, json!([{"type":"text","text":"recent"}]), 200),
        ];

        let (covers, first_kept) = select_compaction_split(&rows, 400).unwrap();
        assert_eq!(covers, 4);
        assert_eq!(first_kept, 5);

        let (covers2, first_kept2) = select_compaction_split(&rows, 900).unwrap();
        assert_eq!(covers2, 2);
        assert_eq!(first_kept2, 3);
    }

    #[test]
    fn digest_preserves_long_user_instructions_and_caps_tool_payloads() {
        let long_instruction = format!("START {} END_MARKER_MUST_SURVIVE", "x".repeat(5000));
        let user_row = mk_row(
            1,
            TranscriptRole::User,
            json!([{"type": "text", "text": long_instruction}]),
            1500,
        );
        let user_digest = digest_row_preserving_user_instructions(&user_row, 256);
        assert!(user_digest.contains("END_MARKER_MUST_SURVIVE"));

        let big_tool = "T".repeat(1000);
        let tool_row = mk_row(
            2,
            TranscriptRole::ToolResult,
            json!([{"type": "tool_result", "call_id": "c1", "tool_name": "read", "is_error": false, "content": big_tool}]),
            300,
        );
        let tool_digest = digest_row_preserving_user_instructions(&tool_row, 128);
        assert!(tool_digest.contains("truncated_for_compaction"));
        assert!(tool_digest.len() < 400);
    }

    #[test]
    fn malformed_summary_json_is_rejected() {
        assert!(parse_validated_summary("not valid json at all").is_err());
        assert!(parse_validated_summary(r#"{"goal": "", "verified_facts": [], "decisions_and_constraints": [], "errors_and_fixes": [], "remaining_steps": []}"#).is_err());
        let valid = r#"{"goal": "ship", "verified_facts": ["f1"], "decisions_and_constraints": [], "errors_and_fixes": [], "remaining_steps": []}"#;
        assert!(parse_validated_summary(valid).is_ok());
    }
}
