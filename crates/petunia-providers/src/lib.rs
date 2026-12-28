// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod anthropic;
pub mod gemini;
pub mod openai;
pub mod replay;
pub mod sse;

pub use anthropic::AnthropicMessagesProvider;
pub use gemini::GoogleGeminiProvider;
pub use openai::OpenAiResponsesProvider;
pub use replay::adapt_messages_for_origin;

use async_trait::async_trait;
use futures::Stream;
use petunia_types::{
    ApiProtocol, CanonicalMessage, ContentBlock, ModelOrigin, ModelSpec, NormalizedUsage,
    ToolDefinition, UsageStatus,
};
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use thiserror::Error;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("provider returned HTTP {status}: {body}")]
    ApiStatus {
        status: u16,
        body: String,
        provider_request_id: Option<String>,
        partial_usage: Option<Box<NormalizedUsage>>,
    },
    #[error("provider stream error: {message}")]
    Stream {
        message: String,
        provider_request_id: Option<String>,
        partial_usage: Option<Box<NormalizedUsage>>,
    },
    #[error("cannot switch provider/model while a tool call batch is still open")]
    OpenToolBatchSwitchForbidden,
    #[error("provider not registered: {0}")]
    UnknownProvider(String),
    #[error("invalid response payload: {0}")]
    InvalidPayload(String),
}

#[derive(Debug, Clone)]
pub struct TurnRequest {
    pub model: ModelSpec,
    /// Stable prompt-cache routing key (conversation-scoped; never rolled on compaction epoch).
    pub prompt_cache_key: String,
    /// Frozen system prefix blocks (stable across turns within one epoch).
    pub system_blocks: Vec<String>,
    /// Deterministically sorted tool definitions.
    pub tools: Vec<ToolDefinition>,
    /// Canonical conversation history.
    pub messages: Vec<CanonicalMessage>,
    pub allow_parallel_tool_calls: bool,
}

#[derive(Debug, Clone)]
pub enum TurnEvent {
    Meta {
        provider_request_id: Option<String>,
        served_model: Option<String>,
    },
    TextDelta(String),
    ToolCallComplete {
        call_id: String,
        provider_call_id: Option<String>,
        name: String,
        arguments: serde_json::Value,
    },
    OpaqueReasoning {
        origin: ModelOrigin,
        raw: serde_json::Value,
    },
    UsageSnapshot(NormalizedUsage),
    Done {
        stop_reason: Option<String>,
    },
    Cancelled,
}

pub type TurnEventStream =
    Pin<Box<dyn Stream<Item = Result<TurnEvent, ProviderError>> + Send>>;

#[async_trait]
pub trait ModelProvider: Send + Sync {
    fn provider_id(&self) -> &str;
    fn api_protocol(&self) -> ApiProtocol;
    async fn stream_turn(
        &self,
        req: TurnRequest,
        cancel: CancellationToken,
    ) -> Result<TurnEventStream, ProviderError>;
}

/// Collected terminal outcome of one streamed LLM turn (success, error, or cancellation).
#[derive(Debug, Clone)]
pub struct CollectedTurn {
    pub provider_request_id: Option<String>,
    pub served_model: String,
    pub text: String,
    pub blocks: Vec<ContentBlock>,
    pub usage: NormalizedUsage,
    pub stop_reason: Option<String>,
    pub cancelled: bool,
    pub error: Option<String>,
}

/// Consumes a `TurnEventStream` cleanly, capturing partial usage and complete blocks
/// even if cancelled or errored mid-stream.
pub async fn collect_turn_stream(
    mut stream: TurnEventStream,
    requested_model: &str,
    mut on_delta: impl FnMut(&str),
) -> CollectedTurn {
    use futures::StreamExt;

    let mut provider_request_id = None;
    let mut served_model = requested_model.to_string();
    let mut text = String::new();
    let mut non_text_blocks: Vec<ContentBlock> = Vec::new();
    let mut latest_usage = NormalizedUsage::unavailable();
    let mut stop_reason = None;
    let mut cancelled = false;
    let mut error = None;

    while let Some(item) = stream.next().await {
        match item {
            Ok(TurnEvent::Meta {
                provider_request_id: req_id,
                served_model: sm,
            }) => {
                if req_id.is_some() {
                    provider_request_id = req_id;
                }
                if let Some(m) = sm
                    && !m.is_empty() {
                        served_model = m;
                    }
            }
            Ok(TurnEvent::TextDelta(d)) => {
                on_delta(&d);
                text.push_str(&d);
            }
            Ok(TurnEvent::ToolCallComplete {
                call_id,
                provider_call_id,
                name,
                arguments,
            }) => {
                non_text_blocks.push(ContentBlock::ToolCall {
                    call_id,
                    provider_call_id,
                    name,
                    arguments,
                });
            }
            Ok(TurnEvent::OpaqueReasoning { origin, raw }) => {
                non_text_blocks.push(ContentBlock::OpaqueReasoning { origin, raw });
            }
            Ok(TurnEvent::UsageSnapshot(u)) => {
                latest_usage = u;
            }
            Ok(TurnEvent::Done { stop_reason: sr }) => {
                stop_reason = sr;
            }
            Ok(TurnEvent::Cancelled) => {
                cancelled = true;
                if latest_usage.usage_status == UsageStatus::Exact {
                    latest_usage.usage_status = UsageStatus::Partial;
                }
                break;
            }
            Err(e) => {
                match &e {
                    ProviderError::ApiStatus {
                        provider_request_id: rid,
                        partial_usage,
                        ..
                    }
                    | ProviderError::Stream {
                        provider_request_id: rid,
                        partial_usage,
                        ..
                    } => {
                        if rid.is_some() {
                            provider_request_id = rid.clone();
                        }
                        if let Some(u) = partial_usage {
                            latest_usage = (**u).clone();
                        }
                    }
                    _ => {}
                }
                if latest_usage.usage_status == UsageStatus::Exact {
                    latest_usage.usage_status = UsageStatus::Partial;
                }
                error = Some(e.to_string());
                break;
            }
        }
    }

    let mut blocks = Vec::new();
    // Preserve reasoning items first (OpenAI/Anthropic require reasoning before text/tool_calls).
    for b in &non_text_blocks {
        if matches!(b, ContentBlock::OpaqueReasoning { .. }) {
            blocks.push(b.clone());
        }
    }
    if !text.is_empty() {
        blocks.push(ContentBlock::Text { text: text.clone() });
    }
    for b in non_text_blocks {
        if !matches!(b, ContentBlock::OpaqueReasoning { .. }) {
            blocks.push(b);
        }
    }

    CollectedTurn {
        provider_request_id,
        served_model,
        text,
        blocks,
        usage: latest_usage,
        stop_reason,
        cancelled,
        error,
    }
}

#[derive(Default)]
pub struct ProviderRegistry {
    providers: HashMap<(String, ApiProtocol), Arc<dyn ModelProvider>>,
}

impl ProviderRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, provider: Arc<dyn ModelProvider>) {
        self.providers.insert(
            (provider.provider_id().to_string(), provider.api_protocol()),
            provider,
        );
    }

    pub fn resolve(&self, spec: &ModelSpec) -> Result<Arc<dyn ModelProvider>, ProviderError> {
        self.providers
            .get(&(spec.provider.clone(), spec.api_protocol))
            .cloned()
            .ok_or_else(|| {
                ProviderError::UnknownProvider(format!(
                    "{}/{}",
                    spec.provider,
                    spec.api_protocol.as_str()
                ))
            })
    }
}
