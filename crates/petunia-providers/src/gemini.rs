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
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// Thin native adapter for Google Gemini `streamGenerateContent?alt=sse`.
/// Preserves `thought: true` opaque parts and part-attached `thoughtSignature` metadata
/// verbatim in exact part order on same-origin replay, merges adjacent same-role `contents`
/// turns, and requires `finishReason == "STOP"` before completing a turn.
pub struct GoogleGeminiProvider {
    provider_id: String,
    base_url: String,
    api_key: String,
    client: reqwest::Client,
}

impl GoogleGeminiProvider {
    pub fn new(client: reqwest::Client, api_key: impl Into<String>) -> Self {
        Self::with_base_url(
            "gemini",
            "https://generativelanguage.googleapis.com",
            client,
            api_key,
        )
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

    pub fn build_request_body(&self, req: &TurnRequest) -> Result<Value, ProviderError> {
        let origin = req.model.origin();
        let adapted = adapt_messages_for_origin(&req.messages, &origin)?;

        let mut contents: Vec<Value> = Vec::new();
        for msg in &adapted {
            let (role, parts) = match msg.role {
                CanonicalRole::User => {
                    let p: Vec<Value> = msg
                        .blocks
                        .iter()
                        .filter_map(|b| match b {
                            ContentBlock::Text { text, .. } => Some(json!({"text": text})),
                            _ => None,
                        })
                        .collect();
                    ("user", p)
                }
                CanonicalRole::Assistant => {
                    let p: Vec<Value> = msg
                        .blocks
                        .iter()
                        .filter_map(|b| match b {
                            ContentBlock::OpaqueReasoning { raw, .. } => Some(raw.clone()),
                            ContentBlock::Text {
                                text,
                                thought_signature,
                            } => {
                                let mut part = json!({"text": text});
                                if let Some(sig) = thought_signature {
                                    part["thoughtSignature"] = Value::String(sig.clone());
                                }
                                Some(part)
                            }
                            ContentBlock::ToolCall {
                                provider_call_id,
                                name,
                                arguments,
                                thought_signature,
                                ..
                            } => {
                                let mut fc = json!({
                                    "name": name,
                                    "args": canonicalize_json(arguments),
                                });
                                if let Some(pid) = provider_call_id {
                                    fc["id"] = Value::String(pid.clone());
                                }
                                let mut part = json!({"functionCall": fc});
                                if let Some(sig) = thought_signature {
                                    part["thoughtSignature"] = Value::String(sig.clone());
                                }
                                Some(part)
                            }
                            ContentBlock::ToolResult { .. } => None,
                        })
                        .collect();
                    ("model", p)
                }
                CanonicalRole::Tool => {
                    let p: Vec<Value> = msg
                        .blocks
                        .iter()
                        .filter_map(|b| match b {
                            ContentBlock::ToolResult {
                                provider_call_id,
                                tool_name,
                                content,
                                ..
                            } => {
                                let resp_obj = match content {
                                    Value::Object(_) => content.clone(),
                                    other => json!({"result": other}),
                                };
                                let mut fr = json!({
                                    "name": tool_name,
                                    "response": resp_obj,
                                });
                                if let Some(pid) = provider_call_id {
                                    fr["id"] = Value::String(pid.clone());
                                }
                                Some(json!({"functionResponse": fr}))
                            }
                            _ => None,
                        })
                        .collect();
                    ("user", p)
                }
            };
            if parts.is_empty() {
                continue;
            }
            // Merge adjacent same-role contents entries (Gemini expects alternating user/model).
            if let Some(prev) = contents.last_mut()
                && prev.get("role").and_then(Value::as_str) == Some(role)
                && let Some(arr) = prev.get_mut("parts").and_then(Value::as_array_mut)
            {
                arr.extend(parts);
                continue;
            }
            contents.push(json!({"role": role, "parts": parts}));
        }

        let mut body = json!({
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": req.model.max_output_tokens,
            }
        });

        if !req.system_blocks.is_empty() {
            let sys_parts: Vec<Value> = req
                .system_blocks
                .iter()
                .map(|s| json!({"text": s}))
                .collect();
            body["systemInstruction"] = json!({"parts": sys_parts});
        }

        if !req.tools.is_empty() {
            let mut sorted_tools = req.tools.clone();
            sorted_tools.sort_by(|a, b| a.name.cmp(&b.name));
            let decls: Vec<Value> = sorted_tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "parameters": canonicalize_json(&t.input_schema),
                    })
                })
                .collect();
            body["tools"] = json!([{"functionDeclarations": decls}]);
        }

        Ok(body)
    }
}

#[async_trait]
impl ModelProvider for GoogleGeminiProvider {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }

    fn api_protocol(&self) -> ApiProtocol {
        ApiProtocol::GoogleGemini
    }

    async fn stream_turn(
        &self,
        req: TurnRequest,
        cancel: CancellationToken,
    ) -> Result<TurnEventStream, ProviderError> {
        let body = self.build_request_body(&req)?;
        let url = format!(
            "{}/v1beta/models/{}:streamGenerateContent?alt=sse",
            self.base_url, req.model.model
        );
        let origin = req.model.origin();

        let resp = tokio::select! {
            _ = cancel.cancelled() => {
                let (tx, rx) = mpsc::channel(2);
                let _ = tx.send(Ok(TurnEvent::Cancelled)).await;
                return Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)));
            }
            r = self.client
                .post(&url)
                .header("x-goog-api-key", &self.api_key)
                .header("Accept", "text/event-stream")
                .json(&body)
                .send() => r?,
        };

        let status = resp.status();
        if !status.is_success() {
            let text = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    let (tx, rx) = mpsc::channel(2);
                    let _ = tx.send(Ok(TurnEvent::Cancelled)).await;
                    return Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)));
                }
                r = tokio::time::timeout(Duration::from_secs(15), resp.text()) => {
                    match r {
                        Ok(Ok(t)) => t,
                        Ok(Err(e)) => format!("error reading error body: {e}"),
                        Err(_) => "timed out reading provider error body".to_string(),
                    }
                }
            };
            return Err(ProviderError::ApiStatus {
                status: status.as_u16(),
                body: text,
                provider_request_id: None,
                partial_usage: None,
            });
        }

        let (tx, rx) = mpsc::channel::<Result<TurnEvent, ProviderError>>(64);
        let mut byte_stream = resp.bytes_stream();

        tokio::spawn(async move {
            let mut parser = SseParser::new();
            let mut provider_request_id: Option<String> = None;
            let mut latest_usage: Option<NormalizedUsage> = None;
            let mut latest_finish_reason: Option<String> = None;
            let mut call_seq: usize = 0;
            let turn_nonce = Uuid::now_v7().simple().to_string();
            let turn_suffix = &turn_nonce[20..];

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
                    let Ok(val) = serde_json::from_str::<Value>(&frame.data) else {
                        continue;
                    };

                    if let Some(err_obj) = val.get("error") {
                        let _ = tx
                            .send(Err(ProviderError::Stream {
                                message: err_obj.to_string(),
                                provider_request_id,
                                partial_usage: latest_usage.map(Box::new),
                            }))
                            .await;
                        return;
                    }

                    if let Some(id) = val.get("responseId").and_then(Value::as_str) {
                        provider_request_id = Some(id.to_string());
                    }
                    if let Some(served) = val.get("modelVersion").and_then(Value::as_str) {
                        let _ = tx
                            .send(Ok(TurnEvent::Meta {
                                provider_request_id: provider_request_id.clone(),
                                served_model: Some(served.to_string()),
                            }))
                            .await;
                    }

                    if let Some(cands) = val.get("candidates").and_then(Value::as_array)
                        && let Some(cand) = cands.first()
                    {
                        if let Some(fr) = cand.get("finishReason").and_then(Value::as_str) {
                            latest_finish_reason = Some(fr.to_string());
                        }

                        if let Some(parts) = cand
                            .get("content")
                            .and_then(|c| c.get("parts"))
                            .and_then(Value::as_array)
                        {
                            for part in parts {
                                // 1. Pure thinking part (`thought: true`): store opaque verbatim.
                                if part.get("thought").and_then(Value::as_bool) == Some(true) {
                                    let _ = tx
                                        .send(Ok(TurnEvent::OpaqueReasoning {
                                            origin: origin.clone(),
                                            raw: part.clone(),
                                        }))
                                        .await;
                                    continue;
                                }

                                let thought_sig = part
                                    .get("thoughtSignature")
                                    .and_then(Value::as_str)
                                    .map(ToString::to_string);

                                // 2. Function call part: emit ONCE with attached thoughtSignature (never double-emit!).
                                if let Some(fc) = part.get("functionCall") {
                                    let name = fc
                                        .get("name")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_string();
                                    let args =
                                        fc.get("args").cloned().unwrap_or_else(|| json!({}));
                                    call_seq += 1;
                                    let native_id = fc
                                        .get("id")
                                        .and_then(Value::as_str)
                                        .map(ToString::to_string);
                                    let canonical_id = match &native_id {
                                        Some(raw) => normalize_tool_call_id(raw),
                                        None => format!("gemini_fc_{turn_suffix}_{call_seq}"),
                                    };
                                    if !name.is_empty() {
                                        let _ = tx
                                            .send(Ok(TurnEvent::ToolCallComplete {
                                                call_id: canonical_id,
                                                provider_call_id: native_id,
                                                name,
                                                arguments: args,
                                                thought_signature: thought_sig,
                                            }))
                                            .await;
                                    }
                                    continue;
                                }

                                // 3. Visible text part (with optional attached thoughtSignature!).
                                if let Some(text) = part.get("text").and_then(Value::as_str) {
                                    if !text.is_empty() || thought_sig.is_some() {
                                        let _ = tx
                                            .send(Ok(TurnEvent::TextDelta {
                                                text: text.to_string(),
                                                thought_signature: thought_sig,
                                            }))
                                            .await;
                                    }
                                    continue;
                                }

                                // 4. Signature-only carrier part without text/functionCall.
                                if thought_sig.is_some() {
                                    let _ = tx
                                        .send(Ok(TurnEvent::OpaqueReasoning {
                                            origin: origin.clone(),
                                            raw: part.clone(),
                                        }))
                                        .await;
                                }
                            }
                        }
                    }

                    // Gemini usageMetadata is cumulative on each chunk; replace rather than sum.
                    if let Some(meta) = val.get("usageMetadata") {
                        let u_status = if latest_finish_reason.as_deref() == Some("STOP") {
                            UsageStatus::Exact
                        } else {
                            UsageStatus::Partial
                        };
                        let u = NormalizedUsage::from_gemini_metadata(meta, u_status);
                        latest_usage = Some(u.clone());
                        let _ = tx.send(Ok(TurnEvent::UsageSnapshot(u))).await;
                    }
                }

                if is_eof {
                    break;
                }
            }

            // Evaluate terminal finishReason after all chunks and final usageMetadata arrived.
            match latest_finish_reason.as_deref() {
                Some("STOP") => {
                    let _ = tx
                        .send(Ok(TurnEvent::Done {
                            stop_reason: Some("STOP".to_string()),
                        }))
                        .await;
                }
                Some("MAX_TOKENS") => {
                    if let Some(ref mut u) = latest_usage
                        && u.usage_status == UsageStatus::Exact
                    {
                        u.usage_status = UsageStatus::Partial;
                    }
                    let _ = tx
                        .send(Err(ProviderError::IncompleteResponse {
                            reason: "gemini finishReason=MAX_TOKENS".to_string(),
                            provider_request_id,
                            partial_usage: latest_usage.map(Box::new),
                        }))
                        .await;
                }
                Some(other) => {
                    if let Some(ref mut u) = latest_usage
                        && u.usage_status == UsageStatus::Exact
                    {
                        u.usage_status = UsageStatus::Partial;
                    }
                    let _ = tx
                        .send(Err(ProviderError::Refusal {
                            reason: format!("gemini finishReason={other}"),
                            provider_request_id,
                            partial_usage: latest_usage.map(Box::new),
                        }))
                        .await;
                }
                None => {
                    if let Some(ref mut u) = latest_usage
                        && u.usage_status == UsageStatus::Exact
                    {
                        u.usage_status = UsageStatus::Partial;
                    }
                    let _ = tx
                        .send(Err(ProviderError::Stream {
                            message: "unexpected EOF before Gemini finishReason".to_string(),
                            provider_request_id,
                            partial_usage: latest_usage.map(Box::new),
                        }))
                        .await;
                }
            }
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}
