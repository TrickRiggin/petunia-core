// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::replay::adapt_messages_for_origin;
use crate::sse::SseParser;
use crate::{ModelProvider, ProviderError, TurnEvent, TurnEventStream, TurnRequest};
use async_trait::async_trait;
use futures::StreamExt;
use petunia_types::{
    canonicalize_json, normalize_tool_call_id, ApiProtocol, CanonicalRole, ContentBlock,
    NormalizedUsage, UsageStatus,
};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Thin native adapter for Anthropic Messages API (`POST /v1/messages`).
/// Preserves strict `tools -> system -> messages` order, keeps cache breakpoints <= 4,
/// retains `message_start` 5m/1h cache-creation splits across `message_delta`, and
/// requires an explicit `message_stop` with `stop_reason` in `{"end_turn", "tool_use"}`.
pub struct AnthropicMessagesProvider {
    provider_id: String,
    base_url: String,
    api_key: String,
    client: reqwest::Client,
}

impl AnthropicMessagesProvider {
    pub fn new(client: reqwest::Client, api_key: impl Into<String>) -> Self {
        Self::with_base_url("anthropic", "https://api.anthropic.com", client, api_key)
    }

    pub fn with_base_url(
        provider_id: impl Into<String>,
        base_url: impl Into<String>,
        client: reqwest::Client,
        api_key: impl Into<String>,
    ) -> Self {
        Self {
            provider_id: provider_id.into(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            client,
        }
    }

    /// Builds request body with deterministic prefix order (`tools`, `system`, `messages`)
    /// and strictly <= 4 `cache_control` breakpoints.
    pub fn build_request_body(&self, req: &TurnRequest) -> Result<Value, ProviderError> {
        Self::build_request_body_static(req)
    }

    pub(crate) fn build_request_body_static(req: &TurnRequest) -> Result<Value, ProviderError> {
        let origin = req.model.origin();
        let adapted = adapt_messages_for_origin(&req.messages, &origin)?;

        let mut sorted_tools = req.tools.clone();
        sorted_tools.sort_by(|a, b| a.name.cmp(&b.name));
        let mut tools_json: Vec<Value> = sorted_tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": canonicalize_json(&t.input_schema),
                })
            })
            .collect();
        // Breakpoint #1 on final tool definition.
        if let Some(last_tool) = tools_json.last_mut() {
            last_tool["cache_control"] = json!({"type": "ephemeral"});
        }

        let mut system_blocks: Vec<Value> = req
            .system_blocks
            .iter()
            .map(|s| json!({"type": "text", "text": s}))
            .collect();
        // Breakpoint #2 on final static system block.
        if let Some(last_sys) = system_blocks.last_mut() {
            last_sys["cache_control"] = json!({"type": "ephemeral"});
        }

        // B4: Count total candidate inline images across the request so Anthropic's stricter
        // 2,000 px per-image limit (when total request images > 20) and 8,000 px limit (<= 20)
        // are enforced consistently across both user uploads and tool results!
        let max_b64 = req.model.max_inline_image_b64_bytes();
        let resolve_dims = |media_type: &str,
                            data_base64: &str,
                            w: Option<u32>,
                            h: Option<u32>|
         -> Option<(u32, u32)> {
            match (w, h) {
                (Some(pw), Some(ph)) => Some((pw, ph)),
                _ => petunia_types::image_dimensions_from_base64(media_type, data_base64),
            }
        };
        let mut total_candidate_images: usize = 0;
        for msg in &adapted {
            for blk in &msg.blocks {
                match blk {
                    ContentBlock::Image {
                        media_type,
                        data_base64,
                        width,
                        height,
                        ..
                    } if data_base64.len() <= max_b64 => {
                        let ok_8k = resolve_dims(media_type, data_base64, *width, *height)
                            .is_none_or(|(w, h)| {
                                req.model.validate_image_dimensions(w, h, 1).is_ok()
                            });
                        if ok_8k {
                            total_candidate_images += 1;
                        }
                    }
                    ContentBlock::ToolResult { images, .. } => {
                        for img in images {
                            if img.data_base64.len() <= max_b64 {
                                let ok_8k = resolve_dims(
                                    &img.media_type,
                                    &img.data_base64,
                                    img.width,
                                    img.height,
                                )
                                .is_none_or(|(w, h)| {
                                    req.model.validate_image_dimensions(w, h, 1).is_ok()
                                });
                                if ok_8k {
                                    total_candidate_images += 1;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let max_request_images = req.model.anthropic_max_images_per_request();
        let mut remaining_to_drop_for_limit = total_candidate_images.saturating_sub(max_request_images);
        let effective_image_count = total_candidate_images.min(max_request_images);

        let mut messages_json: Vec<Value> = Vec::new();
        for msg in &adapted {
            let (role_str, blocks) = match msg.role {
                CanonicalRole::User => {
                    let b: Vec<Value> = msg
                        .blocks
                        .iter()
                        .filter_map(|blk| match blk {
                            ContentBlock::Text { text, .. } => {
                                Some(json!({"type": "text", "text": text}))
                            }
                            ContentBlock::Image {
                                media_type,
                                data_base64,
                                source_path,
                                width,
                                height,
                                ..
                            } => {
                                let ok_8k = resolve_dims(media_type, data_base64, *width, *height)
                                    .is_none_or(|(w, h)| {
                                        req.model.validate_image_dimensions(w, h, 1).is_ok()
                                    });
                                let count_dropped = if data_base64.len() <= max_b64
                                    && ok_8k
                                    && remaining_to_drop_for_limit > 0
                                {
                                    remaining_to_drop_for_limit -= 1;
                                    true
                                } else {
                                    false
                                };
                                let dim_rejected =
                                    resolve_dims(media_type, data_base64, *width, *height)
                                        .is_some_and(|(w, h)| {
                                            req.model
                                                .validate_image_dimensions(
                                                    w,
                                                    h,
                                                    effective_image_count,
                                                )
                                                .is_err()
                                        });
                                if data_base64.len() > max_b64 || count_dropped || dim_rejected {
                                    Some(json!({
                                        "type": "text",
                                        "text": petunia_types::format_omitted_image_notice(
                                            source_path.as_deref(),
                                            false,
                                        )
                                    }))
                                } else {
                                    Some(json!({
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": media_type,
                                            "data": data_base64,
                                        }
                                    }))
                                }
                            }
                            _ => None,
                        })
                        .collect();
                    ("user", b)
                }
                CanonicalRole::Tool => {
                    let b: Vec<Value> = msg
                        .blocks
                        .iter()
                        .filter_map(|blk| match blk {
                            ContentBlock::ToolResult {
                                call_id,
                                provider_call_id,
                                is_error,
                                content,
                                images,
                                ..
                            } => {
                                let wire_id = provider_call_id.as_deref().unwrap_or(call_id);
                                let text = match content {
                                    Value::String(s) => s.clone(),
                                    other => serde_json::to_string(other).unwrap_or_default(),
                                };
                                let content_val = if images.is_empty() {
                                    Value::String(text)
                                } else {
                                    let mut parts = Vec::with_capacity(images.len() + 1);
                                    if !text.is_empty() {
                                        parts.push(json!({"type": "text", "text": text}));
                                    }
                                    for img in images {
                                        let ok_8k = resolve_dims(
                                            &img.media_type,
                                            &img.data_base64,
                                            img.width,
                                            img.height,
                                        )
                                        .is_none_or(|(w, h)| {
                                            req.model.validate_image_dimensions(w, h, 1).is_ok()
                                        });
                                        let count_dropped = if img.data_base64.len() <= max_b64
                                            && ok_8k
                                            && remaining_to_drop_for_limit > 0
                                        {
                                            remaining_to_drop_for_limit -= 1;
                                            true
                                        } else {
                                            false
                                        };
                                        let dim_rejected = resolve_dims(
                                            &img.media_type,
                                            &img.data_base64,
                                            img.width,
                                            img.height,
                                        )
                                        .is_some_and(|(w, h)| {
                                            req.model
                                                .validate_image_dimensions(
                                                    w,
                                                    h,
                                                    effective_image_count,
                                                )
                                                .is_err()
                                        });
                                        if img.data_base64.len() > max_b64
                                            || count_dropped
                                            || dim_rejected
                                        {
                                            parts.push(json!({
                                                "type": "text",
                                                "text": petunia_types::format_omitted_image_notice(
                                                    img.source_path.as_deref(),
                                                    true,
                                                )
                                            }));
                                        } else {
                                            parts.push(json!({
                                                "type": "image",
                                                "source": {
                                                    "type": "base64",
                                                    "media_type": img.media_type,
                                                    "data": img.data_base64,
                                                }
                                            }));
                                        }
                                    }
                                    Value::Array(parts)
                                };
                                Some(json!({
                                    "type": "tool_result",
                                    "tool_use_id": wire_id,
                                    "is_error": is_error,
                                    "content": content_val,
                                }))
                            }
                            _ => None,
                        })
                        .collect();
                    ("user", b)
                }
                CanonicalRole::Assistant => {
                    let b: Vec<Value> = msg
                        .blocks
                        .iter()
                        .filter_map(|blk| match blk {
                            ContentBlock::OpaqueReasoning { raw, .. } => Some(raw.clone()),
                            ContentBlock::Text { text, .. } => {
                                Some(json!({"type": "text", "text": text}))
                            }
                            ContentBlock::ToolCall {
                                call_id,
                                provider_call_id,
                                name,
                                arguments,
                                ..
                            } => {
                                let wire_id = provider_call_id.as_deref().unwrap_or(call_id);
                                Some(json!({
                                    "type": "tool_use",
                                    "id": wire_id,
                                    "name": name,
                                    "input": canonicalize_json(arguments),
                                }))
                            }
                            ContentBlock::Image { .. } | ContentBlock::ToolResult { .. } => None,
                        })
                        .collect();
                    ("assistant", b)
                }
            };
            if blocks.is_empty() {
                continue;
            }
            // Merge adjacent same-role messages (Anthropic requires alternating user/assistant).
            if let Some(prev) = messages_json.last_mut()
                && prev.get("role").and_then(Value::as_str) == Some(role_str)
                && let Some(arr) = prev.get_mut("content").and_then(Value::as_array_mut)
            {
                arr.extend(blocks);
                continue;
            }
            messages_json.push(json!({"role": role_str, "content": blocks}));
        }

        // Breakpoint #3 on trailing history block (total <= 3, safely below Anthropic's 4-marker limit).
        if let Some(last_msg) = messages_json.last_mut()
            && let Some(arr) = last_msg.get_mut("content").and_then(Value::as_array_mut)
            && let Some(last_blk) = arr.last_mut()
        {
            let blk_type = last_blk.get("type").and_then(Value::as_str).unwrap_or("");
            if matches!(blk_type, "text" | "tool_result" | "tool_use" | "image") {
                last_blk["cache_control"] = json!({"type": "ephemeral"});
            }
        }

        let mut body = json!({
            "model": req.model.model,
            "max_tokens": req.model.max_output_tokens,
            "stream": true,
            "messages": messages_json,
        });
        let (thinking_val, output_config_val) = build_anthropic_thinking_and_effort(
            &req.model.model,
            req.model.reasoning_effort.as_deref(),
        )?;
        if let Some(thinking) = thinking_val {
            body["thinking"] = thinking;
        }
        if let Some(output_config) = output_config_val {
            body["output_config"] = output_config;
        }
        if !tools_json.is_empty() {
            body["tools"] = Value::Array(tools_json);
            if !req.allow_parallel_tool_calls {
                body["tool_choice"] = json!({"type": "auto", "disable_parallel_tool_use": true});
            }
        }
        if !system_blocks.is_empty() {
            body["system"] = Value::Array(system_blocks);
        }
        Ok(body)
    }
}

#[derive(Debug, Clone, Copy)]
struct AnthropicThinkingCaps {
    allow_disabled: bool,
    allow_between_tools: bool,
    allow_adaptive_thinking: bool,
    /// Whether Anthropic enables adaptive thinking by default when `thinking` / `reasoning_effort`
    /// is omitted (true for Claude 5.x/6+ including hybrid Haiku 5.5, Opus 5, and Sonnet 5; false
    /// for opt-in Claude <= 4.x — AH6).
    default_thinking_enabled: bool,
    allow_effort: bool,
    allow_xhigh: bool,
    allow_max: bool,
}

/// Model-specific thinking & effort capabilities per Anthropic's Messages API docs
/// (`platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration` & `effort`):
/// - Always-on adaptive (rejects `thinking.type="disabled"`): Opus 5.5/5.6, Sonnet 5.5/5.6,
///   Fable 5/5.1/5.2, Mythos 5/5.1/5.2 (and future Opus/Sonnet 5.5+ / 6+).
/// - Hybrid Claude 5 (`claude-haiku-5-5`, `claude-opus-5`, `claude-sonnet-5`): defaults to
///   adaptive thinking when omitted (`default_thinking_enabled = true`) while supporting both
///   `disabled` and adaptive `low|medium|high|xhigh|max`.
/// - Claude 4.7+ (`4.7..=4.99`): opt-in (`default_thinking_enabled = false`); supports `disabled`
///   and adaptive `low|medium|high|xhigh|max`.
/// - Claude 4.6 (`opus-4-6`, `sonnet-4-6`): opt-in; supports `disabled` and adaptive
///   `low|medium|high|max`; rejects `xhigh`.
/// - Claude Opus 4.5 (`claude-opus-4-5*`): opt-in; supports `disabled` and `output_config.effort`
///   (`low|medium|high`) independently of adaptive thinking (omits `thinking.type="adaptive"`).
/// - Other legacy Claude (`<= 4.5`): opt-in; supports `disabled`; rejects `output_config.effort`.
fn anthropic_model_thinking_caps(model: &str) -> AnthropicThinkingCaps {
    let bare = model
        .trim()
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    let version = petunia_types::parse_anthropic_claude_version(&bare);
    let is_opus = bare.contains("opus");
    let is_sonnet = bare.contains("sonnet");
    let is_haiku = bare.contains("haiku");
    let is_fable_or_mythos = bare.contains("fable") || bare.contains("mythos");

    // E3: Explicit capability entry for unversioned `claude-mythos-preview` / `claude-mythos`
    // (always-on adaptive thinking; rejects `disabled` and `xhigh`).
    if version.is_none() && (bare.contains("mythos-preview") || bare == "claude-mythos") {
        return AnthropicThinkingCaps {
            allow_disabled: false,
            allow_between_tools: false,
            allow_adaptive_thinking: true,
            default_thinking_enabled: true,
            allow_effort: true,
            allow_xhigh: false,
            allow_max: true,
        };
    }

    match version {
        Some((4, 5)) if is_opus => AnthropicThinkingCaps {
            allow_disabled: true,
            allow_between_tools: false,
            allow_adaptive_thinking: false,
            default_thinking_enabled: false,
            allow_effort: true,
            allow_xhigh: false,
            allow_max: false,
        },
        Some((major, minor)) if major < 4 || (major == 4 && minor < 6) => AnthropicThinkingCaps {
            allow_disabled: true,
            allow_between_tools: false,
            allow_adaptive_thinking: false,
            default_thinking_enabled: false,
            allow_effort: false,
            allow_xhigh: false,
            allow_max: false,
        },
        Some((4, 6)) => AnthropicThinkingCaps {
            allow_disabled: true,
            allow_between_tools: false,
            allow_adaptive_thinking: true,
            default_thinking_enabled: false,
            allow_effort: true,
            allow_xhigh: false,
            allow_max: true,
        },
        Some((4, _)) => AnthropicThinkingCaps {
            allow_disabled: true,
            allow_between_tools: false,
            allow_adaptive_thinking: true,
            default_thinking_enabled: false,
            allow_effort: true,
            allow_xhigh: true,
            allow_max: true,
        },
        Some((5, minor)) => {
            let always_on = if is_haiku {
                false
            } else if is_fable_or_mythos {
                // Fable 5/5.1/5.2 and Mythos 5/5.1/5.2 always require adaptive thinking.
                true
            } else {
                // Opus 5 / Sonnet 5 (`minor == 0`) allow `disabled`; Opus/Sonnet 5.5+ require adaptive.
                minor >= 5
            };
            // Anthropic explicitly supports `thinking.type="between_tools"` ONLY on Claude Sonnet 5.5.
            let allow_between_tools = is_sonnet && minor == 5;
            AnthropicThinkingCaps {
                allow_disabled: !always_on,
                allow_between_tools,
                allow_adaptive_thinking: true,
                // AH6: All Claude 5.x models (including Haiku 5.5, Opus 5, Sonnet 5) default to
                // adaptive thinking when `thinking` is omitted, even when `disabled` is allowed.
                default_thinking_enabled: true,
                allow_effort: true,
                allow_xhigh: true,
                allow_max: true,
            }
        }
        Some((major, _)) if major >= 6 => AnthropicThinkingCaps {
            allow_disabled: is_haiku,
            allow_between_tools: false,
            allow_adaptive_thinking: true,
            default_thinking_enabled: true,
            allow_effort: true,
            allow_xhigh: true,
            allow_max: true,
        },
        _ => AnthropicThinkingCaps {
            allow_disabled: true,
            allow_between_tools: false,
            allow_adaptive_thinking: true,
            default_thinking_enabled: false,
            allow_effort: true,
            allow_xhigh: true,
            allow_max: true,
        },
    }
}

/// Validates and maps `ModelSpec.reasoning_effort` to Anthropic Messages `thinking` and
/// `output_config.effort`, rejecting model/effort combinations that Anthropic returns HTTP 400 on.
fn build_anthropic_thinking_and_effort(
    model: &str,
    raw_effort: Option<&str>,
) -> Result<(Option<Value>, Option<Value>), ProviderError> {
    let Some(raw) = raw_effort.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((None, None));
    };
    let norm = raw.to_ascii_lowercase();
    let caps = anthropic_model_thinking_caps(model);

    if matches!(norm.as_str(), "none" | "off" | "disabled" | "between_tools") {
        if norm == "between_tools" {
            if !caps.allow_between_tools {
                return Err(ProviderError::InvalidPayload(format!(
                    "Anthropic model '{model}' does not support thinking.type=between_tools"
                )));
            }
            return Ok((Some(json!({"type": "between_tools"})), None));
        }
        if caps.allow_disabled {
            return Ok((Some(json!({"type": "disabled"})), None));
        }
        if caps.allow_between_tools {
            return Ok((Some(json!({"type": "between_tools"})), None));
        }
        return Err(ProviderError::InvalidPayload(format!(
            "Anthropic model '{model}' requires adaptive thinking and rejects thinking.type=disabled (reasoning_effort='{norm}'); use 'low' instead"
        )));
    }

    if !caps.allow_effort {
        return Err(ProviderError::InvalidPayload(format!(
            "Anthropic model '{model}' does not support output_config.effort; omit reasoning_effort or use Claude Opus 4.5 / 4.6+ / 5.x"
        )));
    }

    let effort = match norm.as_str() {
        "minimal" => "low",
        "low" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" => "xhigh",
        "max" => "max",
        other => {
            return Err(ProviderError::InvalidPayload(format!(
                "unsupported Anthropic reasoning_effort '{other}' for model '{model}'"
            )));
        }
    };

    if effort == "xhigh" && !caps.allow_xhigh {
        return Err(ProviderError::InvalidPayload(format!(
            "Anthropic model '{model}' does not support reasoning_effort='xhigh'"
        )));
    }
    if effort == "max" && !caps.allow_max {
        return Err(ProviderError::InvalidPayload(format!(
            "Anthropic model '{model}' does not support reasoning_effort='max'; supported effort levels are low, medium, high (or none/disabled)"
        )));
    }

    let thinking = if caps.allow_adaptive_thinking {
        Some(json!({"type": "adaptive"}))
    } else {
        None
    };

    Ok((thinking, Some(json!({"effort": effort}))))
}

/// Returns `true` iff Anthropic will emit signed thinking blocks for `(model, raw_effort)`,
/// accounting for BOTH explicit thinking configurations (`adaptive` or `between_tools`) AND
/// models whose documented provider default enables adaptive thinking when `thinking` /
/// `reasoning_effort` is omitted (all Claude 5.x/6+ including Haiku 5.5, Opus 5, Sonnet 5, Opus
/// 5.5/5.6, Sonnet 5.5/5.6, Fable 5.x, Mythos 5.x — M4 + AE7 + AH6).
pub fn anthropic_model_enables_thinking(model: &str, raw_effort: Option<&str>) -> bool {
    match build_anthropic_thinking_and_effort(model, raw_effort) {
        Ok((Some(ref thinking), _)) => {
            thinking.get("type").and_then(Value::as_str) != Some("disabled")
        }
        Ok((None, _)) => anthropic_model_thinking_caps(model).default_thinking_enabled,
        Err(_) => false,
    }
}

#[derive(Debug)]
enum ActiveBlock {
    Text,
    ToolUse {
        raw_id: String,
        name: String,
        initial_input: Option<Value>,
        json_buf: String,
        saw_json_delta: bool,
        malformed_delta: bool,
    },
    Thinking {
        thinking_buf: String,
        signature_buf: String,
    },
    RedactedThinking {
        data: String,
    },
}

#[async_trait]
impl ModelProvider for AnthropicMessagesProvider {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }

    fn api_protocol(&self) -> ApiProtocol {
        ApiProtocol::AnthropicMessages
    }

    async fn stream_turn(
        &self,
        req: TurnRequest,
        cancel: CancellationToken,
    ) -> Result<TurnEventStream, ProviderError> {
        let body = self.build_request_body(&req)?;
        let url = format!("{}/v1/messages", self.base_url);
        let origin = req.model.origin();

        let resp = tokio::select! {
            _ = cancel.cancelled() => {
                let (tx, rx) = mpsc::channel(2);
                let _ = tx.send(Ok(TurnEvent::Cancelled)).await;
                return Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)));
            }
            r = self.client
                .post(&url)
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", "2023-06-01")
                .header("Accept", "text/event-stream")
                .json(&body)
                .send() => r?,
        };

        let header_req_id = resp
            .headers()
            .get("request-id")
            .and_then(|v| v.to_str().ok())
            .map(ToString::to_string);

        let status = resp.status();
        if !status.is_success() {
            let Some(text) = crate::read_bounded_error_body(resp, &cancel).await else {
                let (tx, rx) = mpsc::channel(2);
                let _ = tx.send(Ok(TurnEvent::Cancelled)).await;
                return Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)));
            };
            return Err(ProviderError::ApiStatus {
                status: status.as_u16(),
                body: text,
                provider_request_id: header_req_id,
                partial_usage: None,
            });
        }

        let (tx, rx) = mpsc::channel::<Result<TurnEvent, ProviderError>>(64);
        let mut byte_stream = resp.bytes_stream();

        tokio::spawn(async move {
            let mut parser = SseParser::new();
            let mut provider_request_id = header_req_id;
            let mut start_usage: Option<Value> = None;
            let mut latest_usage: Option<NormalizedUsage> = None;
            let mut active_block: Option<ActiveBlock> = None;
            let mut pending_stop_reason: Option<String> = None;

            loop {
                let next_chunk = tokio::select! {
                    biased;
                    _ = tx.closed() => return,
                    _ = cancel.cancelled() => {
                        let _ = tx.send(Ok(TurnEvent::Cancelled)).await;
                        return;
                    }
                    c = byte_stream.next() => c,
                };

                let is_eof = next_chunk.is_none();
                let frames = match next_chunk {
                    Some(Ok(bytes)) => parser.push_bytes(&bytes),
                    Some(Err(e)) => {
                        let _ = tx
                            .send(Err(ProviderError::Stream {
                                message: e.to_string(),
                                provider_request_id,
                                partial_usage: latest_usage.map(Box::new),
                            }))
                            .await;
                        return;
                    }
                    None => parser.finish(),
                };

                for frame in frames {
                    if frame.data.trim().is_empty() {
                        continue;
                    }
                    let val = match serde_json::from_str::<Value>(&frame.data) {
                        Ok(v) => v,
                        Err(e) => {
                            let _ = tx
                                .send(Err(ProviderError::Stream {
                                    message: format!("malformed JSON in Anthropic SSE frame: {e}"),
                                    provider_request_id,
                                    partial_usage: latest_usage.map(Box::new),
                                }))
                                .await;
                            return;
                        }
                    };
                    let ev_type = val
                        .get("type")
                        .and_then(Value::as_str)
                        .or(frame.event.as_deref())
                        .unwrap_or("");

                    match ev_type {
                        "message_start" => {
                            if let Some(msg) = val.get("message") {
                                if let Some(id) = msg.get("id").and_then(Value::as_str) {
                                    provider_request_id = Some(id.to_string());
                                }
                                let served = msg
                                    .get("model")
                                    .and_then(Value::as_str)
                                    .map(ToString::to_string);
                                let _ = tx
                                    .send(Ok(TurnEvent::Meta {
                                        provider_request_id: provider_request_id.clone(),
                                        served_model: served,
                                    }))
                                    .await;

                                if let Some(u) = msg.get("usage") {
                                    start_usage = Some(u.clone());
                                    let partial = NormalizedUsage::from_anthropic_parts(
                                        start_usage.as_ref(),
                                        None,
                                        UsageStatus::Partial,
                                    );
                                    latest_usage = Some(partial.clone());
                                    let _ = tx.send(Ok(TurnEvent::UsageSnapshot(partial))).await;
                                }
                            }
                        }
                        "content_block_start" => {
                            if let Some(cb) = val.get("content_block") {
                                match cb.get("type").and_then(Value::as_str) {
                                    Some("text") => {
                                        active_block = Some(ActiveBlock::Text);
                                        if let Some(t) = cb.get("text").and_then(Value::as_str)
                                            && !t.is_empty()
                                        {
                                            let _ = tx
                                                .send(Ok(TurnEvent::TextDelta {
                                                    text: t.to_string(),
                                                    thought_signature: None,
                                                }))
                                                .await;
                                        }
                                    }
                                    Some("tool_use") => {
                                        let raw_id = cb
                                            .get("id")
                                            .and_then(Value::as_str)
                                            .unwrap_or("")
                                            .to_string();
                                        let name = cb
                                            .get("name")
                                            .and_then(Value::as_str)
                                            .unwrap_or("")
                                            .to_string();
                                        let initial_input = cb.get("input").cloned();
                                        active_block = Some(ActiveBlock::ToolUse {
                                            raw_id,
                                            name,
                                            initial_input,
                                            json_buf: String::new(),
                                            saw_json_delta: false,
                                            malformed_delta: false,
                                        });
                                    }
                                    Some("thinking") => {
                                        active_block = Some(ActiveBlock::Thinking {
                                            thinking_buf: cb
                                                .get("thinking")
                                                .and_then(Value::as_str)
                                                .unwrap_or("")
                                                .to_string(),
                                            signature_buf: cb
                                                .get("signature")
                                                .and_then(Value::as_str)
                                                .unwrap_or("")
                                                .to_string(),
                                        });
                                    }
                                    Some("redacted_thinking") => {
                                        active_block = Some(ActiveBlock::RedactedThinking {
                                            data: cb
                                                .get("data")
                                                .and_then(Value::as_str)
                                                .unwrap_or("")
                                                .to_string(),
                                        });
                                    }
                                    _ => active_block = None,
                                }
                            }
                        }
                        "content_block_delta" => {
                            if let Some(delta) = val.get("delta") {
                                match delta.get("type").and_then(Value::as_str) {
                                    Some("text_delta") => {
                                        if let Some(t) = delta.get("text").and_then(Value::as_str) {
                                            let _ = tx
                                                .send(Ok(TurnEvent::TextDelta {
                                                    text: t.to_string(),
                                                    thought_signature: None,
                                                }))
                                                .await;
                                        }
                                    }
                                    Some("input_json_delta") => {
                                        if let Some(ActiveBlock::ToolUse {
                                            json_buf,
                                            saw_json_delta,
                                            malformed_delta,
                                            ..
                                        }) = &mut active_block
                                        {
                                            *saw_json_delta = true;
                                            if let Some(p) =
                                                delta.get("partial_json").and_then(Value::as_str)
                                            {
                                                json_buf.push_str(p);
                                            } else {
                                                *malformed_delta = true;
                                            }
                                        }
                                    }
                                    Some("thinking_delta") => {
                                        if let Some(ActiveBlock::Thinking { thinking_buf, .. }) =
                                            &mut active_block
                                            && let Some(t) =
                                                delta.get("thinking").and_then(Value::as_str)
                                        {
                                            thinking_buf.push_str(t);
                                        }
                                    }
                                    Some("signature_delta") => {
                                        if let Some(ActiveBlock::Thinking { signature_buf, .. }) =
                                            &mut active_block
                                            && let Some(s) =
                                                delta.get("signature").and_then(Value::as_str)
                                        {
                                            signature_buf.push_str(s);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        "content_block_stop" => {
                            if let Some(blk) = active_block.take() {
                                match blk {
                                    ActiveBlock::ToolUse {
                                        raw_id,
                                        name,
                                        initial_input,
                                        json_buf,
                                        saw_json_delta: _,
                                        malformed_delta,
                                    } => {
                                        // Require an explicit JSON object:
                                        // - Reject any malformed delta (missing/non-string partial_json).
                                        // - If non-empty delta bytes arrived (including whitespace `" "`),
                                        //   `json_buf` MUST parse directly to a JSON object (no fallback!).
                                        // - If `json_buf` is literally empty (`""`, which live Anthropic SSE
                                        //   emits for zero-parameter tools alongside `input: {}`), accept
                                        //   `initial_input` only if it is a JSON object.
                                        let parsed_obj = if malformed_delta {
                                            None
                                        } else if !json_buf.is_empty() {
                                            serde_json::from_str::<Value>(&json_buf)
                                                .ok()
                                                .filter(|v| v.is_object())
                                        } else {
                                            initial_input.filter(|v| v.is_object())
                                        };
                                        if let Some(arguments) = parsed_obj
                                            && !raw_id.is_empty()
                                            && !name.is_empty()
                                        {
                                            let _ = tx
                                                .send(Ok(TurnEvent::ToolCallComplete {
                                                    call_id: normalize_tool_call_id(&raw_id),
                                                    provider_call_id: Some(raw_id),
                                                    name,
                                                    arguments,
                                                    thought_signature: None,
                                                }))
                                                .await;
                                        }
                                    }
                                    ActiveBlock::Thinking {
                                        thinking_buf,
                                        signature_buf,
                                    } => {
                                        let _ = tx
                                            .send(Ok(TurnEvent::OpaqueReasoning {
                                                origin: origin.clone(),
                                                raw: json!({
                                                    "type": "thinking",
                                                    "thinking": thinking_buf,
                                                    "signature": signature_buf,
                                                }),
                                            }))
                                            .await;
                                    }
                                    ActiveBlock::RedactedThinking { data } => {
                                        let _ = tx
                                            .send(Ok(TurnEvent::OpaqueReasoning {
                                                origin: origin.clone(),
                                                raw: json!({
                                                    "type": "redacted_thinking",
                                                    "data": data,
                                                }),
                                            }))
                                            .await;
                                    }
                                    ActiveBlock::Text => {}
                                }
                            }
                        }
                        "message_delta" => {
                            if let Some(delta_usage) = val.get("usage") {
                                let exact = NormalizedUsage::from_anthropic_parts(
                                    start_usage.as_ref(),
                                    Some(delta_usage),
                                    UsageStatus::Exact,
                                );
                                latest_usage = Some(exact.clone());
                                let _ = tx.send(Ok(TurnEvent::UsageSnapshot(exact))).await;
                            }
                            if let Some(sr) = val
                                .get("delta")
                                .and_then(|d| d.get("stop_reason"))
                                .and_then(Value::as_str)
                            {
                                pending_stop_reason = Some(sr.to_string());
                            }
                        }
                        "message_stop" => {
                            match pending_stop_reason.as_deref() {
                                Some("end_turn") | Some("tool_use") => {
                                    let _ = tx
                                        .send(Ok(TurnEvent::Done {
                                            stop_reason: pending_stop_reason,
                                        }))
                                        .await;
                                    return;
                                }
                                Some("refusal") => {
                                    if let Some(ref mut u) = latest_usage
                                        && u.usage_status == UsageStatus::Exact
                                    {
                                        u.usage_status = UsageStatus::Partial;
                                    }
                                    let _ = tx
                                        .send(Err(ProviderError::Refusal {
                                            reason: "anthropic stop_reason=refusal".to_string(),
                                            provider_request_id,
                                            partial_usage: latest_usage.map(Box::new),
                                        }))
                                        .await;
                                    return;
                                }
                                Some(other) => {
                                    if let Some(ref mut u) = latest_usage
                                        && u.usage_status == UsageStatus::Exact
                                    {
                                        u.usage_status = UsageStatus::Partial;
                                    }
                                    let _ = tx
                                        .send(Err(ProviderError::IncompleteResponse {
                                            reason: format!("anthropic stop_reason={other}"),
                                            provider_request_id,
                                            partial_usage: latest_usage.map(Box::new),
                                        }))
                                        .await;
                                    return;
                                }
                                None => {
                                    if let Some(ref mut u) = latest_usage
                                        && u.usage_status == UsageStatus::Exact
                                    {
                                        u.usage_status = UsageStatus::Partial;
                                    }
                                    let _ = tx
                                        .send(Err(ProviderError::Stream {
                                            message:
                                                "anthropic message_stop received without stop_reason"
                                                    .to_string(),
                                            provider_request_id,
                                            partial_usage: latest_usage.map(Box::new),
                                        }))
                                        .await;
                                    return;
                                }
                            }
                        }
                        "error" => {
                            let msg = val
                                .get("error")
                                .map(|e| e.to_string())
                                .unwrap_or_else(|| "anthropic stream error".to_string());
                            let _ = tx
                                .send(Err(ProviderError::Stream {
                                    message: msg,
                                    provider_request_id,
                                    partial_usage: latest_usage.map(Box::new),
                                }))
                                .await;
                            return;
                        }
                        _ => {}
                    }
                }

                if is_eof {
                    break;
                }
            }

            // Reaching loop exit means EOF arrived before any `message_stop` or `error` event.
            if let Some(ref mut u) = latest_usage
                && u.usage_status == UsageStatus::Exact
            {
                u.usage_status = UsageStatus::Partial;
            }
            let _ = tx
                .send(Err(ProviderError::Stream {
                    message: "unexpected EOF before Anthropic message_stop".to_string(),
                    provider_request_id,
                    partial_usage: latest_usage.map(Box::new),
                }))
                .await;
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}
