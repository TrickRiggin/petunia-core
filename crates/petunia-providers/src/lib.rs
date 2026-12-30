// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod anthropic;
pub mod gemini;
pub mod openai;
pub mod replay;
pub mod sse;

pub use anthropic::{anthropic_model_enables_thinking, AnthropicMessagesProvider};
pub use gemini::GoogleGeminiProvider;
pub use openai::OpenAiResponsesProvider;
pub use replay::{adapt_messages_for_origin, adapt_messages_for_origin_with_kept_indices};

/// Builds the exact provider JSON request payload for `req` using the protocol's real serializer
/// (without network I/O), used for exact pre-dispatch sizing and budget verification (C3 + D3).
pub fn build_provider_request_body(req: &TurnRequest) -> Result<serde_json::Value, ProviderError> {
    match req.model.api_protocol {
        ApiProtocol::OpenAiResponses | ApiProtocol::OpenRouterResponses => {
            OpenAiResponsesProvider::build_request_body_for_protocol(req, req.model.api_protocol)
        }
        ApiProtocol::AnthropicMessages => AnthropicMessagesProvider::build_request_body_static(req),
        ApiProtocol::GoogleGemini => GoogleGeminiProvider::build_request_body_static(req),
    }
}

/// Measures the exact UTF-8 JSON byte length of `req` as serialized by the target provider (C3 + D3).
pub fn measure_provider_request_bytes(req: &TurnRequest) -> Result<usize, ProviderError> {
    let body = build_provider_request_body(req)?;
    serde_json::to_string(&body)
        .map(|s| s.len())
        .map_err(|e| ProviderError::Stream {
            message: format!("failed to serialize provider request for sizing: {e}"),
            provider_request_id: None,
            partial_usage: None,
        })
}

/// Validates that `model` (including its `api_protocol`, model ID, and `reasoning_effort`) is
/// accepted by the target provider's request serializer before committing costly work such as
/// routine compaction on text-only windows (AO8).
pub fn validate_model_request_config(model: &ModelSpec) -> Result<(), ProviderError> {
    let probe = TurnRequest {
        model: model.clone(),
        prompt_cache_key: "petunia:validate".to_string(),
        system_blocks: Vec::new(),
        tools: Vec::new(),
        messages: vec![petunia_types::CanonicalMessage {
            role: petunia_types::CanonicalRole::User,
            blocks: vec![petunia_types::ContentBlock::text(".")],
            origin: None,
        }],
        allow_parallel_tool_calls: true,
    };
    build_provider_request_body(&probe).map(|_| ())
}

/// Measures the exact serialized JSON byte length of the provider prefix (model, system blocks,
/// sorted tool definitions, cache keys, thinking/reasoning config, and top-level envelope) using
/// the target protocol's real serializer (D3: accounts for provider-specific tool expansion!).
pub fn measure_provider_prefix_bytes(
    model: &ModelSpec,
    prompt_cache_key: &str,
    system_blocks: &[String],
    tools: &[ToolDefinition],
) -> usize {
    let empty_req = TurnRequest {
        model: model.clone(),
        prompt_cache_key: prompt_cache_key.to_string(),
        system_blocks: system_blocks.to_vec(),
        tools: tools.to_vec(),
        messages: Vec::new(),
        allow_parallel_tool_calls: true,
    };
    if let Ok(exact) = measure_provider_request_bytes(&empty_req) {
        return exact;
    }
    // Fallback if model/effort validation rejects an unsupported setting before dispatch.
    system_blocks
        .iter()
        .map(|s| serde_json::to_string(s).map_or(s.len() + 2, |j| j.len()) + 64)
        .sum::<usize>()
        .saturating_add(
            tools
                .iter()
                .map(|t| serde_json::to_string(t).map_or(0, |s| s.len()) + 64)
                .sum::<usize>(),
        )
        .saturating_add(512)
}

const MAX_ERROR_BODY_BYTES: usize = 65_536;

/// Reads a non-2xx HTTP error response body bounded to 64 KiB and 15 seconds while honoring
/// cancellation. Returns `None` if `cancel` fired before reading finished.
pub(crate) async fn read_bounded_error_body(
    resp: reqwest::Response,
    cancel: &CancellationToken,
) -> Option<String> {
    use futures::StreamExt;
    let mut stream = resp.bytes_stream();
    let mut buf: Vec<u8> = Vec::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(15);

    loop {
        let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
        if rem.is_zero() {
            if buf.is_empty() {
                return Some("timed out reading provider error body".to_string());
            }
            break;
        }
        let next = tokio::select! {
            biased;
            _ = cancel.cancelled() => return None,
            r = tokio::time::timeout(rem, stream.next()) => {
                match r {
                    Ok(item) => item,
                    Err(_) => {
                        if buf.is_empty() {
                            return Some("timed out reading provider error body".to_string());
                        }
                        break;
                    }
                }
            }
        };
        match next {
            Some(Ok(chunk)) => {
                let space = MAX_ERROR_BODY_BYTES.saturating_sub(buf.len());
                if space == 0 {
                    break;
                }
                let take = chunk.len().min(space);
                buf.extend_from_slice(&chunk[..take]);
                if buf.len() >= MAX_ERROR_BODY_BYTES {
                    break;
                }
            }
            Some(Err(e)) => {
                if buf.is_empty() {
                    return Some(format!("error reading provider error body: {e}"));
                }
                break;
            }
            None => break,
        }
    }

    Some(String::from_utf8_lossy(&buf).into_owned())
}

use async_trait::async_trait;
use futures::Stream;
use petunia_types::{
    ApiProtocol, CanonicalMessage, ContentBlock, ModelOrigin, ModelSpec, NormalizedUsage,
    ToolDefinition, UsageStatus,
};
use std::collections::HashMap;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};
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
    #[error("provider returned incomplete response: {reason}")]
    IncompleteResponse {
        reason: String,
        provider_request_id: Option<String>,
        partial_usage: Option<Box<NormalizedUsage>>,
    },
    #[error("provider refused response: {reason}")]
    Refusal {
        reason: String,
        provider_request_id: Option<String>,
        partial_usage: Option<Box<NormalizedUsage>>,
    },
    #[error("provider stream timed out after {idle_seconds}s")]
    StreamTimeout {
        idle_seconds: u64,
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

impl ProviderError {
    pub fn provider_request_id(&self) -> Option<&str> {
        match self {
            Self::ApiStatus {
                provider_request_id,
                ..
            }
            | Self::Stream {
                provider_request_id,
                ..
            }
            | Self::IncompleteResponse {
                provider_request_id,
                ..
            }
            | Self::Refusal {
                provider_request_id,
                ..
            }
            | Self::StreamTimeout {
                provider_request_id,
                ..
            } => provider_request_id.as_deref(),
            _ => None,
        }
    }

    pub fn partial_usage(&self) -> Option<&NormalizedUsage> {
        match self {
            Self::ApiStatus { partial_usage, .. }
            | Self::Stream { partial_usage, .. }
            | Self::IncompleteResponse { partial_usage, .. }
            | Self::Refusal { partial_usage, .. }
            | Self::StreamTimeout { partial_usage, .. } => partial_usage.as_deref(),
            _ => None,
        }
    }

    /// Detects HTTP 413 / request-body byte-size rejections distinct from pure token-window
    /// overflow so the executor can shrink inline image replay payloads directly before falling
    /// back to text compaction.
    pub fn is_payload_too_large(&self) -> bool {
        if matches!(self, Self::ApiStatus { status: 413, .. }) {
            return true;
        }
        let text = match self {
            Self::ApiStatus { body, .. } => body.as_str(),
            Self::Stream { message, .. } => message.as_str(),
            _ => return false,
        };
        let lower = text.to_ascii_lowercase();
        lower.contains("request_too_large")
            || lower.contains("payload too large")
            || lower.contains("request entity too large")
            || lower.contains("request size exceeds")
            || lower.contains("body too large")
    }

    /// Detects context-window or payload-size overflow across both pre-stream HTTP errors
    /// (including HTTP 413 Request Entity Too Large) and in-stream SSE errors.
    pub fn is_context_overflow(&self) -> bool {
        if self.is_payload_too_large() {
            return true;
        }
        let text = match self {
            Self::ApiStatus { body, .. } => body.as_str(),
            Self::Stream { message, .. } => message.as_str(),
            _ => return false,
        };
        let lower = text.to_ascii_lowercase();
        lower.contains("context_length")
            || lower.contains("maximum context")
            || lower.contains("prompt is too long")
            || lower.contains("exceeds the maximum number of tokens")
            || lower.contains("too many tokens")
    }

    pub fn is_timeout(&self) -> bool {
        matches!(self, Self::StreamTimeout { .. })
    }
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
    TextDelta {
        text: String,
        thought_signature: Option<String>,
    },
    ToolCallComplete {
        call_id: String,
        provider_call_id: Option<String>,
        name: String,
        arguments: serde_json::Value,
        thought_signature: Option<String>,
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

pub type TurnEventStream = Pin<Box<dyn Stream<Item = Result<TurnEvent, ProviderError>> + Send>>;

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

/// Collected terminal outcome of one streamed LLM turn (success, error, timeout, or cancellation).
#[derive(Debug)]
pub struct CollectedTurn {
    pub provider_request_id: Option<String>,
    pub served_model: String,
    pub text: String,
    pub blocks: Vec<ContentBlock>,
    pub usage: NormalizedUsage,
    pub stop_reason: Option<String>,
    pub cancelled: bool,
    pub timed_out: bool,
    pub error: Option<ProviderError>,
}

/// Consumes a `TurnEventStream` with default 120s per-chunk idle timeout.
pub async fn collect_turn_stream(
    stream: TurnEventStream,
    requested_model: &str,
    on_delta: impl FnMut(&str),
) -> CollectedTurn {
    collect_turn_stream_bounded(
        stream,
        requested_model,
        Duration::from_secs(120),
        None,
        CancellationToken::new(),
        on_delta,
    )
    .await
}

/// Consumes a `TurnEventStream` with strict terminal-event enforcement, exact part ordering,
/// per-chunk SSE idle timeout, overall deadline, and external abort token.
pub async fn collect_turn_stream_bounded(
    mut stream: TurnEventStream,
    requested_model: &str,
    idle_timeout: Duration,
    deadline: Option<Instant>,
    abort: CancellationToken,
    mut on_delta: impl FnMut(&str),
) -> CollectedTurn {
    use futures::StreamExt;

    let mut provider_request_id = None;
    let mut served_model = requested_model.to_string();
    let mut text = String::new();
    let mut blocks: Vec<ContentBlock> = Vec::new();
    let mut latest_usage = NormalizedUsage::unavailable();
    let mut stop_reason = None;
    let mut saw_done = false;
    let mut cancelled = false;
    let mut timed_out = false;
    let mut error: Option<ProviderError> = None;

    loop {
        let step_budget = match deadline {
            Some(dl) => {
                let now = Instant::now();
                if now >= dl {
                    timed_out = true;
                    if latest_usage.usage_status == UsageStatus::Exact {
                        latest_usage.usage_status = UsageStatus::Partial;
                    }
                    error = Some(ProviderError::StreamTimeout {
                        idle_seconds: 0,
                        provider_request_id: provider_request_id.clone(),
                        partial_usage: Some(Box::new(latest_usage.clone())),
                    });
                    break;
                }
                idle_timeout.min(dl.saturating_duration_since(now))
            }
            None => idle_timeout,
        };

        let next_item = tokio::select! {
            biased;
            _ = abort.cancelled() => {
                cancelled = true;
                if latest_usage.usage_status == UsageStatus::Exact {
                    latest_usage.usage_status = UsageStatus::Partial;
                }
                break;
            }
            res = tokio::time::timeout(step_budget, stream.next()) => {
                match res {
                    Ok(item) => item,
                    Err(_) => {
                        timed_out = true;
                        if latest_usage.usage_status == UsageStatus::Exact {
                            latest_usage.usage_status = UsageStatus::Partial;
                        }
                        error = Some(ProviderError::StreamTimeout {
                            idle_seconds: step_budget.as_secs().max(1),
                            provider_request_id: provider_request_id.clone(),
                            partial_usage: Some(Box::new(latest_usage.clone())),
                        });
                        break;
                    }
                }
            }
        };

        let Some(item) = next_item else {
            break;
        };

        match item {
            Ok(TurnEvent::Meta {
                provider_request_id: req_id,
                served_model: sm,
            }) => {
                if req_id.is_some() {
                    provider_request_id = req_id;
                }
                if let Some(m) = sm
                    && !m.is_empty()
                {
                    served_model = m;
                }
            }
            Ok(TurnEvent::TextDelta {
                text: delta,
                thought_signature,
            }) => {
                if !delta.is_empty() {
                    on_delta(&delta);
                    text.push_str(&delta);
                }
                // Preserve exact original part boundaries: never merge a signed Gemini part
                // into a preceding unsigned text block.
                if thought_signature.is_some() {
                    blocks.push(ContentBlock::Text {
                        text: delta,
                        thought_signature,
                    });
                } else {
                    match blocks.last_mut() {
                        Some(ContentBlock::Text {
                            text: existing,
                            thought_signature: None,
                        }) => {
                            existing.push_str(&delta);
                        }
                        _ => {
                            if !delta.is_empty() {
                                blocks.push(ContentBlock::Text {
                                    text: delta,
                                    thought_signature: None,
                                });
                            }
                        }
                    }
                }
            }
            Ok(TurnEvent::ToolCallComplete {
                call_id,
                provider_call_id,
                name,
                arguments,
                thought_signature,
            }) => {
                blocks.push(ContentBlock::ToolCall {
                    call_id,
                    provider_call_id,
                    name,
                    arguments,
                    thought_signature,
                });
            }
            Ok(TurnEvent::OpaqueReasoning { origin, raw }) => {
                blocks.push(ContentBlock::OpaqueReasoning { origin, raw });
            }
            Ok(TurnEvent::UsageSnapshot(u)) => {
                latest_usage = u;
            }
            Ok(TurnEvent::Done { stop_reason: sr }) => {
                stop_reason = sr;
                saw_done = true;
            }
            Ok(TurnEvent::Cancelled) => {
                cancelled = true;
                if latest_usage.usage_status == UsageStatus::Exact {
                    latest_usage.usage_status = UsageStatus::Partial;
                }
                break;
            }
            Err(e) => {
                if let Some(rid) = e.provider_request_id() {
                    provider_request_id = Some(rid.to_string());
                }
                if let Some(u) = e.partial_usage() {
                    latest_usage = u.clone();
                }
                if latest_usage.usage_status == UsageStatus::Exact {
                    latest_usage.usage_status = UsageStatus::Partial;
                }
                if e.is_timeout() {
                    timed_out = true;
                }
                error = Some(e);
                break;
            }
        }
    }

    // Strict fail-closed terminal verification: clean EOF without an explicit Done event
    // is NEVER treated as a completed turn and must NEVER dispatch tool calls.
    if !cancelled && error.is_none() && !saw_done {
        if latest_usage.usage_status == UsageStatus::Exact {
            latest_usage.usage_status = UsageStatus::Partial;
        }
        error = Some(ProviderError::Stream {
            message: "stream ended without explicit terminal Done event".to_string(),
            provider_request_id: provider_request_id.clone(),
            partial_usage: Some(Box::new(latest_usage.clone())),
        });
    }

    CollectedTurn {
        provider_request_id,
        served_model,
        text,
        blocks,
        usage: latest_usage,
        stop_reason,
        cancelled,
        timed_out,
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
