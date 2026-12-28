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

/// Thin native adapter for Google Gemini `streamGenerateContent?alt=sse`.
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
                            ContentBlock::Text { text } => Some(json!({"text": text})),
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
                            ContentBlock::Text { text } => Some(json!({"text": text})),
                            ContentBlock::ToolCall { name, arguments, .. } => Some(json!({
                                "functionCall": {
                                    "name": name,
                                    "args": canonicalize_json(arguments),
                                }
                            })),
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
                                tool_name, content, ..
                            } => {
                                let resp_obj = match content {
                                    Value::Object(_) => content.clone(),
                                    other => json!({"result": other}),
                                };
                                Some(json!({
                                    "functionResponse": {
                                        "name": tool_name,
                                        "response": resp_obj,
                                    }
                                }))
                            }
                            _ => None,
                        })
                        .collect();
                    ("user", p)
                }
            };
            if !parts.is_empty() {
                contents.push(json!({"role": role, "parts": parts}));
            }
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
            let text = resp.text().await.unwrap_or_default();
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
            let mut latest_usage: Option<NormalizedUsage> = None;
            let mut call_seq: usize = 0;

            loop {
                let next_chunk = tokio::select! {
                    biased;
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
                                provider_request_id: None,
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

                    if let Some(served) = val.get("modelVersion").and_then(Value::as_str) {
                        let req_id = val
                            .get("responseId")
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        let _ = tx
                            .send(Ok(TurnEvent::Meta {
                                provider_request_id: req_id,
                                served_model: Some(served.to_string()),
                            }))
                            .await;
                    }

                    let mut finish_reason: Option<String> = None;
                    if let Some(cands) = val.get("candidates").and_then(Value::as_array)
                        && let Some(cand) = cands.first() {
                            finish_reason = cand
                                .get("finishReason")
                                .and_then(Value::as_str)
                                .map(ToString::to_string);
                            if let Some(parts) = cand
                                .get("content")
                                .and_then(|c| c.get("parts"))
                                .and_then(Value::as_array)
                            {
                                for part in parts {
                                    // Preserve opaque Gemini thought parts / thoughtSignatures verbatim for same-origin replay.
                                    if (part.get("thought").and_then(Value::as_bool) == Some(true)
                                        || part.get("thoughtSignature").is_some())
                                        && part.get("functionCall").is_none() {
                                            let _ = tx
                                                .send(Ok(TurnEvent::OpaqueReasoning {
                                                    origin: origin.clone(),
                                                    raw: part.clone(),
                                                }))
                                                .await;
                                            continue;
                                        }

                                    if let Some(text) = part.get("text").and_then(Value::as_str)
                                        && !text.is_empty() {
                                            let _ = tx
                                                .send(Ok(TurnEvent::TextDelta(text.to_string())))
                                                .await;
                                        }

                                    if let Some(fc) = part.get("functionCall") {
                                        if part.get("thoughtSignature").is_some() {
                                            let _ = tx
                                                .send(Ok(TurnEvent::OpaqueReasoning {
                                                    origin: origin.clone(),
                                                    raw: part.clone(),
                                                }))
                                                .await;
                                        }
                                        let name = fc
                                            .get("name")
                                            .and_then(Value::as_str)
                                            .unwrap_or("")
                                            .to_string();
                                        let args = fc
                                            .get("args")
                                            .cloned()
                                            .unwrap_or_else(|| json!({}));
                                        call_seq += 1;
                                        let raw_id = fc
                                            .get("id")
                                            .and_then(Value::as_str)
                                            .map(ToString::to_string)
                                            .unwrap_or_else(|| format!("gemini_fc_{call_seq}"));
                                        if !name.is_empty() {
                                            let _ = tx
                                                .send(Ok(TurnEvent::ToolCallComplete {
                                                    call_id: normalize_tool_call_id(&raw_id),
                                                    provider_call_id: Some(raw_id),
                                                    name,
                                                    arguments: args,
                                                }))
                                                .await;
                                        }
                                    }
                                }
                            }
                        }

                    // Gemini usageMetadata is cumulative on each chunk; replace rather than sum.
                    if let Some(meta) = val.get("usageMetadata") {
                        let u_status = if finish_reason.is_some() {
                            UsageStatus::Exact
                        } else {
                            UsageStatus::Partial
                        };
                        let u = NormalizedUsage::from_gemini_metadata(meta, u_status);
                        latest_usage = Some(u.clone());
                        let _ = tx.send(Ok(TurnEvent::UsageSnapshot(u))).await;
                    }

                    if finish_reason.is_some() {
                        let _ = tx
                            .send(Ok(TurnEvent::Done {
                                stop_reason: finish_reason,
                            }))
                            .await;
                    }
                }

                if is_eof {
                    break;
                }
            }
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}
