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
                                ..
                            } => {
                                let wire_id = provider_call_id.as_deref().unwrap_or(call_id);
                                let text = match content {
                                    Value::String(s) => s.clone(),
                                    other => serde_json::to_string(other).unwrap_or_default(),
                                };
                                Some(json!({
                                    "type": "tool_result",
                                    "tool_use_id": wire_id,
                                    "is_error": is_error,
                                    "content": text,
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
                            ContentBlock::ToolResult { .. } => None,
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
            if matches!(blk_type, "text" | "tool_result" | "tool_use") {
                last_blk["cache_control"] = json!({"type": "ephemeral"});
            }
        }

        let mut body = json!({
            "model": req.model.model,
            "max_tokens": req.model.max_output_tokens,
            "stream": true,
            "messages": messages_json,
        });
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
