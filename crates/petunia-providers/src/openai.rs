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
use rust_decimal::Decimal;
use serde_json::{json, Value};
use std::str::FromStr;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Thin native adapter for both OpenAI Responses (`POST /v1/responses`)
/// and OpenRouter Stateless Responses (`POST /api/v1/responses`).
pub struct OpenAiResponsesProvider {
    provider_id: String,
    api_protocol: ApiProtocol,
    base_url: String,
    api_key: String,
    client: reqwest::Client,
}

impl OpenAiResponsesProvider {
    pub fn openai(client: reqwest::Client, api_key: impl Into<String>) -> Self {
        Self::with_base_url(
            "openai",
            ApiProtocol::OpenAiResponses,
            "https://api.openai.com/v1",
            client,
            api_key,
        )
    }

    pub fn openrouter(client: reqwest::Client, api_key: impl Into<String>) -> Self {
        Self::with_base_url(
            "openrouter",
            ApiProtocol::OpenRouterResponses,
            "https://openrouter.ai/api/v1",
            client,
            api_key,
        )
    }

    pub fn with_base_url(
        provider_id: impl Into<String>,
        api_protocol: ApiProtocol,
        base_url: impl Into<String>,
        client: reqwest::Client,
        api_key: impl Into<String>,
    ) -> Self {
        Self {
            provider_id: provider_id.into(),
            api_protocol,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            client,
        }
    }

    /// Builds the deterministic JSON request body (public for snapshot/cache-prefix tests).
    pub fn build_request_body(&self, req: &TurnRequest) -> Result<Value, ProviderError> {
        Self::build_request_body_for_protocol(req, self.api_protocol)
    }

    pub(crate) fn build_request_body_for_protocol(
        req: &TurnRequest,
        api_protocol: ApiProtocol,
    ) -> Result<Value, ProviderError> {
        let origin = req.model.origin();
        let adapted = adapt_messages_for_origin(&req.messages, &origin)?;

        let mut input: Vec<Value> = Vec::new();
        // Place reusable frozen prefix in developer `input_text` blocks (top-level `instructions`
        // cannot take explicit breakpoints on GPT-5.6+).
        if !req.system_blocks.is_empty() {
            let content: Vec<Value> = req
                .system_blocks
                .iter()
                .map(|b| json!({"type": "input_text", "text": b}))
                .collect();
            input.push(json!({
                "role": "developer",
                "content": content,
            }));
        }

        // G4: Enforce OpenAI's documented 1,500-image aggregate per-request limit on replay,
        // degrading oldest excess images to fixed omission notices if > 1,500 survive.
        let max_oai_images = req
            .model
            .max_images_per_request()
            .unwrap_or(petunia_types::ModelSpec::OPENAI_MAX_IMAGES_PER_REQUEST);
        let mut total_oai_candidate_images = 0usize;
        for msg in &adapted {
            for blk in &msg.blocks {
                match blk {
                    ContentBlock::Image {
                        media_type,
                        data_base64,
                        detail,
                        width,
                        height,
                        is_animated,
                        ..
                    } if data_base64.len() <= req.model.max_inline_image_b64_bytes() => {
                        let is_anim = is_animated.unwrap_or_else(|| {
                            petunia_types::is_animated_gif_base64(media_type, data_base64)
                        });
                        let dims = match (*width, *height) {
                            (Some(w), Some(h)) => Some((w, h)),
                            _ => petunia_types::image_dimensions_from_base64(
                                media_type,
                                data_base64,
                            ),
                        };
                        let ok = req
                            .model
                            .validate_image_support(media_type, is_anim, false)
                            .is_ok()
                            && dims.is_none_or(|(w, h)| {
                                req.model
                                    .validate_image_dimensions_with_detail(
                                        w,
                                        h,
                                        detail.as_deref(),
                                        1,
                                    )
                                    .is_ok()
                            });
                        if ok {
                            total_oai_candidate_images += 1;
                        }
                    }
                    ContentBlock::ToolResult { images, .. } => {
                        for img in images {
                            if img.data_base64.len() <= req.model.max_inline_image_b64_bytes() {
                                let is_anim = img.is_animated.unwrap_or_else(|| {
                                    petunia_types::is_animated_gif_base64(
                                        &img.media_type,
                                        &img.data_base64,
                                    )
                                });
                                let dims = match (img.width, img.height) {
                                    (Some(w), Some(h)) => Some((w, h)),
                                    _ => petunia_types::image_dimensions_from_base64(
                                        &img.media_type,
                                        &img.data_base64,
                                    ),
                                };
                                let ok = req
                                    .model
                                    .validate_tool_result_image_support(&img.media_type, is_anim)
                                    .is_ok()
                                    && dims.is_none_or(|(w, h)| {
                                        req.model
                                            .validate_image_dimensions_with_detail(
                                                w,
                                                h,
                                                img.detail.as_deref(),
                                                1,
                                            )
                                            .is_ok()
                                    });
                                if ok {
                                    total_oai_candidate_images += 1;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut remaining_oai_excess = total_oai_candidate_images.saturating_sub(max_oai_images);

        for msg in &adapted {
            match msg.role {
                CanonicalRole::User => {
                    let parts: Vec<Value> = msg
                        .blocks
                        .iter()
                        .filter_map(|b| match b {
                            ContentBlock::Text { text, .. } => {
                                Some(json!({"type": "input_text", "text": text}))
                            }
                            ContentBlock::Image {
                                media_type,
                                data_base64,
                                detail,
                                source_path,
                                width,
                                height,
                                is_animated,
                            } => {
                                let is_anim = is_animated.unwrap_or_else(|| {
                                    petunia_types::is_animated_gif_base64(media_type, data_base64)
                                });
                                let dims = match (*width, *height) {
                                    (Some(w), Some(h)) => Some((w, h)),
                                    _ => petunia_types::image_dimensions_from_base64(
                                        media_type,
                                        data_base64,
                                    ),
                                };
                                let dim_rejected = dims.is_some_and(|(w, h)| {
                                    req.model
                                        .validate_image_dimensions_with_detail(
                                            w,
                                            h,
                                            detail.as_deref(),
                                            1,
                                        )
                                        .is_err()
                                });
                                if data_base64.len() > req.model.max_inline_image_b64_bytes()
                                    || dim_rejected
                                {
                                    Some(json!({
                                        "type": "input_text",
                                        "text": petunia_types::format_omitted_image_notice(
                                            source_path.as_deref(),
                                            false,
                                        )
                                    }))
                                } else if req
                                    .model
                                    .validate_image_support(media_type, is_anim, false)
                                    .is_err()
                                {
                                    Some(json!({
                                        "type": "input_text",
                                        "text": "[stored image omitted because the active OpenAI model does not support animated GIFs]"
                                    }))
                                } else if remaining_oai_excess > 0 {
                                    remaining_oai_excess -= 1;
                                    Some(json!({
                                        "type": "input_text",
                                        "text": petunia_types::format_omitted_image_notice(
                                            source_path.as_deref(),
                                            false,
                                        )
                                    }))
                                } else {
                                    let mut part = json!({
                                        "type": "input_image",
                                        "image_url": format!("data:{media_type};base64,{data_base64}"),
                                    });
                                    if let Some(d) = detail {
                                        part["detail"] = Value::String(d.clone());
                                    }
                                    Some(part)
                                }
                            }
                            _ => None,
                        })
                        .collect();
                    if !parts.is_empty() {
                        input.push(json!({"role": "user", "content": parts}));
                    }
                }
                CanonicalRole::Assistant => {
                    let mut text_parts: Vec<Value> = Vec::new();
                    for block in &msg.blocks {
                        match block {
                            ContentBlock::OpaqueReasoning { raw, .. } => {
                                if !text_parts.is_empty() {
                                    input.push(json!({
                                        "role": "assistant",
                                        "content": std::mem::take(&mut text_parts),
                                    }));
                                }
                                input.push(raw.clone());
                            }
                            ContentBlock::Text { text, .. } => {
                                text_parts.push(json!({"type": "output_text", "text": text}));
                            }
                            ContentBlock::ToolCall {
                                call_id,
                                provider_call_id,
                                name,
                                arguments,
                                ..
                            } => {
                                if !text_parts.is_empty() {
                                    input.push(json!({
                                        "role": "assistant",
                                        "content": std::mem::take(&mut text_parts),
                                    }));
                                }
                                let wire_id = provider_call_id.as_deref().unwrap_or(call_id);
                                let args_str = serde_json::to_string(&canonicalize_json(arguments))
                                    .unwrap_or_else(|_| "{}".to_string());
                                input.push(json!({
                                    "type": "function_call",
                                    "call_id": wire_id,
                                    "name": name,
                                    "arguments": args_str,
                                }));
                            }
                            ContentBlock::Image { .. } | ContentBlock::ToolResult { .. } => {}
                        }
                    }
                    if !text_parts.is_empty() {
                        input.push(json!({"role": "assistant", "content": text_parts}));
                    }
                }
                CanonicalRole::Tool => {
                    for block in &msg.blocks {
                        if let ContentBlock::ToolResult {
                            call_id,
                            provider_call_id,
                            content,
                            images,
                            ..
                        } = block
                        {
                            let wire_id = provider_call_id.as_deref().unwrap_or(call_id);
                            let output_str = match content {
                                Value::String(s) => s.clone(),
                                other => serde_json::to_string(other).unwrap_or_default(),
                            };
                            let output_val = if images.is_empty() {
                                Value::String(output_str)
                            } else {
                                let mut parts = Vec::with_capacity(images.len() + 1);
                                if !output_str.is_empty() {
                                    parts.push(json!({
                                        "type": "input_text",
                                        "text": output_str,
                                    }));
                                }
                                for img in images {
                                    let is_anim = img.is_animated.unwrap_or_else(|| {
                                        petunia_types::is_animated_gif_base64(
                                            &img.media_type,
                                            &img.data_base64,
                                        )
                                    });
                                    let dims = match (img.width, img.height) {
                                        (Some(w), Some(h)) => Some((w, h)),
                                        _ => petunia_types::image_dimensions_from_base64(
                                            &img.media_type,
                                            &img.data_base64,
                                        ),
                                    };
                                    let dim_rejected = dims.is_some_and(|(w, h)| {
                                        req.model
                                            .validate_image_dimensions_with_detail(
                                                w,
                                                h,
                                                img.detail.as_deref(),
                                                1,
                                            )
                                            .is_err()
                                    });
                                    if img.data_base64.len() > req.model.max_inline_image_b64_bytes()
                                        || dim_rejected
                                    {
                                        parts.push(json!({
                                            "type": "input_text",
                                            "text": petunia_types::format_omitted_image_notice(
                                                img.source_path.as_deref(),
                                                true,
                                            )
                                        }));
                                    } else if req
                                        .model
                                        .validate_tool_result_image_support(
                                            &img.media_type,
                                            is_anim,
                                        )
                                        .is_err()
                                    {
                                        parts.push(json!({
                                            "type": "input_text",
                                            "text": "[stored tool-result image omitted because the active OpenAI model does not support animated GIFs]"
                                        }));
                                    } else if remaining_oai_excess > 0 {
                                        remaining_oai_excess -= 1;
                                        parts.push(json!({
                                            "type": "input_text",
                                            "text": petunia_types::format_omitted_image_notice(
                                                img.source_path.as_deref(),
                                                true,
                                            )
                                        }));
                                    } else {
                                        let mut img_part = json!({
                                            "type": "input_image",
                                            "image_url": img.data_uri(),
                                        });
                                        if let Some(d) = &img.detail {
                                            img_part["detail"] = Value::String(d.clone());
                                        }
                                        parts.push(img_part);
                                    }
                                }
                                Value::Array(parts)
                            };
                            input.push(json!({
                                "type": "function_call_output",
                                "call_id": wire_id,
                                "output": output_val,
                            }));
                        }
                    }
                }
            }
        }

        let mut sorted_tools = req.tools.clone();
        sorted_tools.sort_by(|a, b| a.name.cmp(&b.name));
        let tools_json: Vec<Value> = sorted_tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": canonicalize_json(&t.input_schema),
                })
            })
            .collect();

        let mut body = json!({
            "model": req.model.model,
            "store": false,
            "stream": true,
            "input": input,
            "max_output_tokens": req.model.max_output_tokens,
            "parallel_tool_calls": req.allow_parallel_tool_calls,
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": req.prompt_cache_key,
        });

        if !tools_json.is_empty() {
            body["tools"] = Value::Array(tools_json);
        }
        if let Some(effort) = req
            .model
            .reasoning_effort
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            body["reasoning"] = json!({"effort": effort});
        }
        if api_protocol == ApiProtocol::OpenRouterResponses {
            body["session_id"] = Value::String(req.prompt_cache_key.clone());
        }
        Ok(body)
    }
}

#[async_trait]
impl ModelProvider for OpenAiResponsesProvider {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }

    fn api_protocol(&self) -> ApiProtocol {
        self.api_protocol
    }

    async fn stream_turn(
        &self,
        req: TurnRequest,
        cancel: CancellationToken,
    ) -> Result<TurnEventStream, ProviderError> {
        let body = self.build_request_body(&req)?;
        let url = format!("{}/responses", self.base_url);
        let origin = req.model.origin();

        let resp = tokio::select! {
            _ = cancel.cancelled() => {
                let (tx, rx) = mpsc::channel(2);
                let _ = tx.send(Ok(TurnEvent::Cancelled)).await;
                return Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)));
            }
            r = self.client
                .post(&url)
                .bearer_auth(&self.api_key)
                .header("Accept", "text/event-stream")
                .json(&body)
                .send() => r?,
        };

        let header_req_id = resp
            .headers()
            .get("x-request-id")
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
            let mut latest_usage: Option<NormalizedUsage> = None;
            let mut refusal_buf = String::new();
            let mut saw_refusal = false;

            if provider_request_id.is_some() {
                let _ = tx
                    .send(Ok(TurnEvent::Meta {
                        provider_request_id: provider_request_id.clone(),
                        served_model: None,
                    }))
                    .await;
            }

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
                    if frame.data == "[DONE]" {
                        break;
                    }
                    let Ok(val) = serde_json::from_str::<Value>(&frame.data) else {
                        continue;
                    };
                    let ev_type = val
                        .get("type")
                        .and_then(Value::as_str)
                        .or(frame.event.as_deref())
                        .unwrap_or("");

                    match ev_type {
                        "response.created" => {
                            let resp_obj = val.get("response");
                            if let Some(id) =
                                resp_obj.and_then(|r| r.get("id")).and_then(Value::as_str)
                            {
                                provider_request_id = Some(id.to_string());
                            }
                            let served = resp_obj
                                .and_then(|r| r.get("model"))
                                .and_then(Value::as_str)
                                .map(ToString::to_string);
                            let _ = tx
                                .send(Ok(TurnEvent::Meta {
                                    provider_request_id: provider_request_id.clone(),
                                    served_model: served,
                                }))
                                .await;
                        }
                        "response.output_text.delta" => {
                            if let Some(delta) = val.get("delta").and_then(Value::as_str) {
                                let _ = tx
                                    .send(Ok(TurnEvent::TextDelta {
                                        text: delta.to_string(),
                                        thought_signature: None,
                                    }))
                                    .await;
                            }
                        }
                        "response.refusal.delta" => {
                            saw_refusal = true;
                            if let Some(d) = val.get("delta").and_then(Value::as_str) {
                                refusal_buf.push_str(d);
                            }
                        }
                        "response.refusal.done" => {
                            saw_refusal = true;
                            if let Some(r) = val.get("refusal").and_then(Value::as_str)
                                && refusal_buf.is_empty()
                            {
                                refusal_buf.push_str(r);
                            }
                        }
                        "response.output_item.done" => {
                            if let Some(item) = val.get("item") {
                                // Check for refusal content blocks inside message items.
                                if let Some(contents) = item.get("content").and_then(Value::as_array)
                                {
                                    for c in contents {
                                        if c.get("type").and_then(Value::as_str) == Some("refusal")
                                        {
                                            saw_refusal = true;
                                            if let Some(r) =
                                                c.get("refusal").and_then(Value::as_str)
                                                && refusal_buf.is_empty()
                                            {
                                                refusal_buf.push_str(r);
                                            }
                                        }
                                    }
                                }
                                match item.get("type").and_then(Value::as_str) {
                                    Some("reasoning") => {
                                        let _ = tx
                                            .send(Ok(TurnEvent::OpaqueReasoning {
                                                origin: origin.clone(),
                                                raw: item.clone(),
                                            }))
                                            .await;
                                    }
                                    Some("function_call") => {
                                        let raw_call_id = item
                                            .get("call_id")
                                            .or_else(|| item.get("id"))
                                            .and_then(Value::as_str)
                                            .unwrap_or("");
                                        let name = item
                                            .get("name")
                                            .and_then(Value::as_str)
                                            .unwrap_or("")
                                            .to_string();
                                        // Require explicit string `arguments` parsing to a JSON object;
                                        // never fabricate `{}` when `arguments` is missing/non-string.
                                        if let Some(args_raw) =
                                            item.get("arguments").and_then(Value::as_str)
                                            && let Ok(arguments) =
                                                serde_json::from_str::<Value>(args_raw)
                                            && arguments.is_object()
                                            && !name.is_empty()
                                            && !raw_call_id.is_empty()
                                        {
                                            let _ = tx
                                                .send(Ok(TurnEvent::ToolCallComplete {
                                                    call_id: normalize_tool_call_id(raw_call_id),
                                                    provider_call_id: Some(raw_call_id.to_string()),
                                                    name,
                                                    arguments,
                                                    thought_signature: None,
                                                }))
                                                .await;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        "response.completed" | "response.incomplete" | "response.failed" => {
                            let resp_obj = val.get("response").unwrap_or(&val);
                            if let Some(id) = resp_obj.get("id").and_then(Value::as_str) {
                                provider_request_id = Some(id.to_string());
                            }
                            let served = resp_obj
                                .get("model")
                                .and_then(Value::as_str)
                                .map(ToString::to_string);
                            if served.is_some() {
                                let _ = tx
                                    .send(Ok(TurnEvent::Meta {
                                        provider_request_id: provider_request_id.clone(),
                                        served_model: served,
                                    }))
                                    .await;
                            }
                            let resp_status = resp_obj
                                .get("status")
                                .and_then(Value::as_str)
                                .unwrap_or(if ev_type == "response.completed" {
                                    "completed"
                                } else if ev_type == "response.incomplete" {
                                    "incomplete"
                                } else {
                                    "failed"
                                });

                            if let Some(usage_val) = resp_obj.get("usage").filter(|u| !u.is_null())
                            {
                                let cost = usage_val.get("cost").and_then(|c| {
                                    c.as_str()
                                        .and_then(|s| Decimal::from_str(s).ok())
                                        .or_else(|| {
                                            c.as_f64()
                                                .and_then(|f| Decimal::from_str(&f.to_string()).ok())
                                        })
                                });
                                let u_status = if ev_type == "response.completed"
                                    && resp_status == "completed"
                                {
                                    UsageStatus::Exact
                                } else {
                                    UsageStatus::Partial
                                };
                                let normalized = NormalizedUsage::from_openai_responses(
                                    usage_val, u_status, cost,
                                );
                                latest_usage = Some(normalized.clone());
                                let _ = tx.send(Ok(TurnEvent::UsageSnapshot(normalized))).await;
                            }

                            // Also inspect response.output for any refusal content parts.
                            if let Some(outputs) = resp_obj.get("output").and_then(Value::as_array)
                            {
                                for item in outputs {
                                    if let Some(contents) =
                                        item.get("content").and_then(Value::as_array)
                                    {
                                        for c in contents {
                                            if c.get("type").and_then(Value::as_str)
                                                == Some("refusal")
                                            {
                                                saw_refusal = true;
                                                if let Some(r) =
                                                    c.get("refusal").and_then(Value::as_str)
                                                    && refusal_buf.is_empty()
                                                {
                                                    refusal_buf.push_str(r);
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if ev_type == "response.failed" || resp_status == "failed" {
                                let err_msg = resp_obj
                                    .get("error")
                                    .map(|e| e.to_string())
                                    .unwrap_or_else(|| "response.failed".to_string());
                                let _ = tx
                                    .send(Err(ProviderError::Stream {
                                        message: err_msg,
                                        provider_request_id,
                                        partial_usage: latest_usage.map(Box::new),
                                    }))
                                    .await;
                                return;
                            } else if saw_refusal {
                                let reason = if refusal_buf.trim().is_empty() {
                                    "openai response refusal".to_string()
                                } else {
                                    format!("openai refusal: {}", refusal_buf.trim())
                                };
                                let _ = tx
                                    .send(Err(ProviderError::Refusal {
                                        reason,
                                        provider_request_id,
                                        partial_usage: latest_usage.map(Box::new),
                                    }))
                                    .await;
                                return;
                            } else if ev_type == "response.incomplete" || resp_status != "completed"
                            {
                                let reason = resp_obj
                                    .get("incomplete_details")
                                    .and_then(|d| d.get("reason"))
                                    .and_then(Value::as_str)
                                    .unwrap_or(resp_status)
                                    .to_string();
                                let _ = tx
                                    .send(Err(ProviderError::IncompleteResponse {
                                        reason,
                                        provider_request_id,
                                        partial_usage: latest_usage.map(Box::new),
                                    }))
                                    .await;
                                return;
                            } else {
                                let _ = tx
                                    .send(Ok(TurnEvent::Done {
                                        stop_reason: Some("completed".to_string()),
                                    }))
                                    .await;
                                return;
                            }
                        }
                        "error" => {
                            let msg = val
                                .get("message")
                                .and_then(Value::as_str)
                                .or_else(|| {
                                    val.get("error")
                                        .and_then(|e| e.get("message"))
                                        .and_then(Value::as_str)
                                })
                                .unwrap_or("provider error event")
                                .to_string();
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

            // Reaching loop exit means EOF arrived before any terminal response event.
            if let Some(ref mut u) = latest_usage
                && u.usage_status == UsageStatus::Exact
            {
                u.usage_status = UsageStatus::Partial;
            }
            let _ = tx
                .send(Err(ProviderError::Stream {
                    message: "unexpected EOF before terminal OpenAI response event".to_string(),
                    provider_request_id,
                    partial_usage: latest_usage.map(Box::new),
                }))
                .await;
        });

        Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
    }
}
