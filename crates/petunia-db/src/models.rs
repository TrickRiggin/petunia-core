// SPDX-License-Identifier: MIT OR Apache-2.0

use petunia_types::{Authority, RunKind, RunStatus, SignalType, TranscriptRole, UserStatus};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::Instant;
use time::OffsetDateTime;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct UserRow {
    pub email: String,
    pub display_name: Option<String>,
    pub authority: Authority,
    pub status: UserStatus,
    pub sandbox_profile: String,
    pub soul_markdown: Option<String>,
    pub preferences: Value,
}

#[derive(Debug, Clone)]
pub struct ConversationRow {
    pub conversation_id: Uuid,
    pub channel: String,
    pub external_key: String,
    pub user_email: String,
    pub prompt_epoch: i64,
    pub frozen_system_hash: Option<String>,
    pub frozen_request_shape: Option<Value>,
    pub frozen_tool_contract_hash: Option<String>,
    pub frozen_memory_snapshot: Option<String>,
    pub frozen_skills_index: Option<Value>,
    pub last_prompt_tokens: Option<i64>,
    pub last_usage_epoch: Option<i64>,
    pub last_usage_at: Option<OffsetDateTime>,
}

/// Fenced lease token proving active ownership of a claimed run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunLease {
    pub run_id: Uuid,
    pub request_id: String,
    pub conversation_id: Uuid,
    pub user_email: String,
    pub authority: Authority,
    pub lease_owner: String,
    pub lease_epoch: i64,
    pub attempt_count: i32,
    pub turn_count: i32,
    pub lease_expires_at: OffsetDateTime,
    /// Postgres `clock_timestamp()` at the moment the lease was granted.
    pub claimed_db_now: OffsetDateTime,
    /// Local monotonic `Instant` captured BEFORE the claim transaction committed.
    pub claimed_at_monotonic: Instant,
}

#[derive(Debug, Clone)]
pub struct RunRow {
    pub run_id: Uuid,
    pub request_id: String,
    pub conversation_id: Uuid,
    pub parent_run_id: Option<Uuid>,
    pub run_kind: RunKind,
    pub user_email: String,
    pub authority: Authority,
    pub status: RunStatus,
    pub lease_owner: Option<String>,
    pub lease_epoch: i64,
    pub turn_count: i32,
    pub attempt_count: i32,
    pub final_output: Option<String>,
    pub final_outcome: Option<Value>,
    pub error: Option<Value>,
}

#[derive(Debug, Clone)]
pub struct PendingSignal {
    pub signal_id: i64,
    pub run_id: Uuid,
    pub signal_type: SignalType,
    pub sender_email: String,
    pub payload: Value,
    pub created_at: OffsetDateTime,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptRow {
    pub seq: i64,
    pub conversation_id: Uuid,
    pub run_id: Uuid,
    pub run_kind: RunKind,
    pub turn_index: i32,
    pub role: TranscriptRole,
    pub content: Value,
    pub provider_metadata: Option<Value>,
    pub token_estimate: Option<i32>,
    pub created_at: OffsetDateTime,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionCheckpointRow {
    pub checkpoint_id: Uuid,
    pub conversation_id: Uuid,
    pub run_id: Uuid,
    pub transcript_seq: i64,
    pub prompt_epoch: i64,
    pub covers_through_seq: i64,
    pub first_kept_seq: i64,
    pub summary: Value,
    pub pinned_state: Value,
    pub tokens_before: Option<i64>,
    pub tokens_after: Option<i64>,
    pub usage_id: Option<Uuid>,
    pub created_at: OffsetDateTime,
}

#[derive(Debug, Clone)]
pub struct ActiveWindow {
    pub latest_checkpoint: Option<CompactionCheckpointRow>,
    pub rows: Vec<TranscriptRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillSummaryRow {
    pub slug: String,
    pub description: String,
    pub version: i32,
    pub scope: String, // "company" | "user"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRow {
    pub memory_id: Uuid,
    pub subject_key: String,
    pub content: String,
    pub trust: String,
    pub status: String,
    pub created_at: OffsetDateTime,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdminEventRow {
    pub event_id: i64,
    pub run_id: Option<Uuid>,
    pub request_id: Option<String>,
    pub event_type: String,
    pub payload: Value,
    pub created_at: OffsetDateTime,
}
