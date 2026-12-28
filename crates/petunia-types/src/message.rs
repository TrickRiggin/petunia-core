// SPDX-License-Identifier: MIT OR Apache-2.0

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ApiProtocol {
    #[serde(rename = "openai_responses")]
    OpenAiResponses,
    #[serde(rename = "anthropic_messages")]
    AnthropicMessages,
    #[serde(rename = "google_gemini")]
    GoogleGemini,
    #[serde(rename = "openrouter_responses")]
    OpenRouterResponses,
}

impl ApiProtocol {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiResponses => "openai_responses",
            Self::AnthropicMessages => "anthropic_messages",
            Self::GoogleGemini => "google_gemini",
            Self::OpenRouterResponses => "openrouter_responses",
        }
    }
}

/// Exact origin tuple guarding opaque reasoning-block replay.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ModelOrigin {
    pub provider: String,
    pub api_protocol: ApiProtocol,
    pub model: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub provider: String,
    pub api_protocol: ApiProtocol,
    pub model: String,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default = "default_context_window")]
    pub context_window: u64,
    #[serde(default = "default_max_output_tokens")]
    pub max_output_tokens: u32,
}

fn default_context_window() -> u64 {
    200_000
}

fn default_max_output_tokens() -> u32 {
    16_384
}

impl ModelSpec {
    pub fn origin(&self) -> ModelOrigin {
        ModelOrigin {
            provider: self.provider.clone(),
            api_protocol: self.api_protocol,
            model: self.model.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// Model-facing external tool name (guaranteed <= 64 chars `[A-Za-z0-9_-]`).
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptRole {
    User,
    Assistant,
    ToolCall,
    ToolResult,
    Steer,
    CompactionCheckpoint,
    SystemNote,
}

impl TranscriptRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::ToolCall => "tool_call",
            Self::ToolResult => "tool_result",
            Self::Steer => "steer",
            Self::CompactionCheckpoint => "compaction_checkpoint",
            Self::SystemNote => "system_note",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "user" => Some(Self::User),
            "assistant" => Some(Self::Assistant),
            "tool_call" => Some(Self::ToolCall),
            "tool_result" => Some(Self::ToolResult),
            "steer" => Some(Self::Steer),
            "compaction_checkpoint" => Some(Self::CompactionCheckpoint),
            "system_note" => Some(Self::SystemNote),
            _ => None,
        }
    }
}

/// Canonical provider-agnostic message block stored in `transcripts.content`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
        /// Optional provider-native thought signature attached to a visible text part
        /// (e.g., Gemini 2.5/3 `thoughtSignature`). Replayed ONLY on exact same-origin turns.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thought_signature: Option<String>,
    },
    ToolCall {
        /// Canonical normalized ID `^[A-Za-z0-9_-]{1,64}$`.
        call_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider_call_id: Option<String>,
        name: String,
        arguments: Value,
        /// Optional provider-native thought signature attached to a functionCall part
        /// (e.g., Gemini 2.5/3 `thoughtSignature`). Replayed ONLY on exact same-origin turns.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thought_signature: Option<String>,
    },
    ToolResult {
        call_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider_call_id: Option<String>,
        tool_name: String,
        is_error: bool,
        content: Value,
    },
    /// Provider-native opaque reasoning / thinking / thoughtSignature blob.
    /// Replayed ONLY when `origin` matches `{provider, api_protocol, model}` exactly;
    /// otherwise stripped silently (never stringified into text).
    OpaqueReasoning {
        origin: ModelOrigin,
        raw: Value,
    },
}

impl ContentBlock {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text {
            text: text.into(),
            thought_signature: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalMessage {
    pub role: CanonicalRole,
    pub blocks: Vec<ContentBlock>,
    /// Origin tuple that produced this message (for assistant/tool turns).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<ModelOrigin>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CanonicalRole {
    User,
    Assistant,
    Tool,
}

/// Deterministically extracted operational facts pinned across compaction boundaries
/// so LLM summarization can never lose active claims, receipts, or workspace artifacts.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PinnedState {
    pub active_claims: Vec<PinnedClaim>,
    pub completed_receipt_ids: Vec<String>,
    pub pending_confirmations: Vec<PinnedClaim>,
    pub staged_artifact_paths: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PinnedClaim {
    pub effect_claim_id: String,
    pub canonical_tool_id: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub external_receipt_id: Option<String>,
}

/// Schema-validated compaction summary produced by the auxiliary compaction model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompactionSummary {
    pub goal: String,
    pub verified_facts: Vec<String>,
    pub decisions_and_constraints: Vec<String>,
    pub errors_and_fixes: Vec<String>,
    pub remaining_steps: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkOutcomeStatus {
    Fulfilled,
    Partial,
    Blocked,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkOutcome {
    pub status: WorkOutcomeStatus,
    pub receipt_ids: Vec<String>,
    #[serde(default)]
    pub artifact_refs: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolution_check: Option<String>,
}
