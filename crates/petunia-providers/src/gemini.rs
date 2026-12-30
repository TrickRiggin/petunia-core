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
        Self::build_request_body_static(req)
    }

    pub(crate) fn build_request_body_static(req: &TurnRequest) -> Result<Value, ProviderError> {
        let origin = req.model.origin();
        let adapted = adapt_messages_for_origin(&req.messages, &origin)?;

        // H3: Enforce Gemini's documented 3,600-image per-request ceiling across user uploads
        // and tool results, degrading the oldest excess images to fixed omission notices on replay!
        let max_gem_images = req
            .model
            .max_images_per_request()
            .unwrap_or(petunia_types::ModelSpec::GEMINI_MAX_IMAGES_PER_REQUEST);
        let mut total_gem_candidate_images = 0usize;
        for msg in &adapted {
            for blk in &msg.blocks {
                match blk {
                    ContentBlock::Image {
                        media_type,
                        data_base64,
                        ..
                    } if data_base64.len() <= req.model.max_inline_image_b64_bytes()
                        && req.model.validate_image_support(media_type, false, false).is_ok() =>
                    {
                        total_gem_candidate_images += 1;
                    }
                    ContentBlock::ToolResult { images, .. } => {
                        for img in images {
                            if img.data_base64.len() <= req.model.max_inline_image_b64_bytes()
                                && req
                                    .model
                                    .validate_tool_result_image_support(&img.media_type, false)
                                    .is_ok()
                            {
                                total_gem_candidate_images += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut remaining_gem_excess = total_gem_candidate_images.saturating_sub(max_gem_images);

        let mut contents: Vec<Value> = Vec::new();
        for msg in &adapted {
            let (role, parts) = match msg.role {
                CanonicalRole::User => {
                    let p: Vec<Value> = msg
                        .blocks
                        .iter()
                        .filter_map(|b| match b {
                            ContentBlock::Text { text, .. } => Some(json!({"text": text})),
                            ContentBlock::Image {
                                media_type,
                                data_base64,
                                source_path,
                                ..
                            } => {
                                // Degrade historical incompatible or oversized user-turn images
                                // (e.g., GIF or 20 MiB OpenAI photo replayed on Gemini's 12 MiB
                                // limit) into a fixed text notice without mutating stored DB.
                                if data_base64.len() > req.model.max_inline_image_b64_bytes() {
                                    Some(json!({
                                        "text": petunia_types::format_omitted_image_notice(
                                            source_path.as_deref(),
                                            false,
                                        )
                                    }))
                                } else if req
                                    .model
                                    .validate_image_support(media_type, false, false)
                                    .is_err()
                                {
                                    Some(json!({
                                        "text": "[stored image omitted because the active Gemini model does not support this image format]"
                                    }))
                                } else if remaining_gem_excess > 0 {
                                    remaining_gem_excess -= 1;
                                    Some(json!({
                                        "text": petunia_types::format_omitted_image_notice(
                                            source_path.as_deref(),
                                            false,
                                        )
                                    }))
                                } else {
                                    Some(json!({
                                        "inlineData": {
                                            "mimeType": media_type,
                                            "data": data_base64,
                                        }
                                    }))
                                }
                            }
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
                            ContentBlock::Image { .. } | ContentBlock::ToolResult { .. } => None,
                        })
                        .collect();
                    ("model", p)
                }
                CanonicalRole::Tool => {
                    let mut p: Vec<Value> = Vec::new();
                    for b in &msg.blocks {
                        if let ContentBlock::ToolResult {
                            provider_call_id,
                            tool_name,
                            content,
                            images,
                            ..
                        } = b
                        {
                            let mut resp_obj = match content {
                                Value::Object(_) => content.clone(),
                                other => json!({"result": other}),
                            };
                            let mut fr_parts: Vec<Value> = Vec::new();
                            let mut omitted_incompatible: usize = 0;
                            let mut omitted_excess: usize = 0;
                            for img in images {
                                // Preserve closed tool-result turns cleanly after a model switch
                                // (e.g., OpenAI/Anthropic -> Gemini 2.5, or Gemini 3+ replaying
                                // a stored GIF): drop only incompatible images in the replay copy
                                // and attach a fixed notice without mutating stored history.
                                if img.data_base64.len() > req.model.max_inline_image_b64_bytes()
                                    || req
                                        .model
                                        .validate_tool_result_image_support(&img.media_type, false)
                                        .is_err()
                                {
                                    omitted_incompatible += 1;
                                    continue;
                                }
                                if remaining_gem_excess > 0 {
                                    remaining_gem_excess -= 1;
                                    omitted_excess += 1;
                                    continue;
                                }
                                let mut blob = json!({
                                    "mimeType": img.media_type,
                                    "data": img.data_base64,
                                });
                                if let Some(ref sp) = img.source_path {
                                    blob["displayName"] = Value::String(sp.clone());
                                }
                                fr_parts.push(json!({"inlineData": blob}));
                            }
                            if (omitted_incompatible > 0 || omitted_excess > 0)
                                && let Some(obj) = resp_obj.as_object_mut()
                            {
                                let mut notes = Vec::new();
                                if omitted_incompatible > 0 {
                                    notes.push(format!(
                                        "{omitted_incompatible} stored tool-result image(s) omitted because the active Gemini model does not support that image format in function responses"
                                    ));
                                }
                                if omitted_excess > 0 {
                                    notes.push(format!(
                                        "{omitted_excess} stored tool-result image(s) omitted to stay within Gemini's {max_gem_images}-image per-request limit"
                                    ));
                                }
                                obj.insert(
                                    "_replay_note".to_string(),
                                    Value::String(notes.join("; ")),
                                );
                            }
                            let mut fr = json!({
                                "name": tool_name,
                                "response": resp_obj,
                            });
                            if let Some(pid) = provider_call_id {
                                fr["id"] = Value::String(pid.clone());
                            }
                            if !fr_parts.is_empty() {
                                fr["parts"] = Value::Array(fr_parts);
                            }
                            p.push(json!({"functionResponse": fr}));
                        }
                    }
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

        let mut gen_cfg = json!({
            "maxOutputTokens": req.model.max_output_tokens,
        });
        if let Some(thinking_cfg) =
            build_gemini_thinking_config(&req.model.model, req.model.reasoning_effort.as_deref())?
        {
            gen_cfg["thinkingConfig"] = thinking_cfg;
        }

        let mut body = json!({
            "contents": contents,
            "generationConfig": gen_cfg,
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

#[derive(Debug, Clone, Copy)]
struct GeminiThinkingLevelCaps {
    minimal: bool,
    low: bool,
    medium: bool,
    high: bool,
    xhigh: bool,
}

impl GeminiThinkingLevelCaps {
    fn supported_list(self) -> String {
        let mut levels = Vec::new();
        if self.minimal {
            levels.push("minimal");
        }
        if self.low {
            levels.push("low");
        }
        if self.medium {
            levels.push("medium");
        }
        if self.high {
            levels.push("high");
        }
        if self.xhigh {
            levels.push("xhigh");
        }
        levels.join(", ")
    }
}

/// Model-specific `thinkingLevel` capabilities per Google AI Studio documentation
/// (`aistudio.google.com/docs/thinking#thinking-levels`).
fn gemini_thinking_level_caps(bare: &str) -> GeminiThinkingLevelCaps {
    if bare.contains("helium") {
        // Gemini Helium: MINIMAL, LOW, MEDIUM, HIGH, XHIGH
        GeminiThinkingLevelCaps {
            minimal: true,
            low: true,
            medium: true,
            high: true,
            xhigh: true,
        }
    } else if bare.starts_with("gemini-4-neon") || bare.starts_with("gemini-4-hydrogen") {
        // Gemini 4 Neon & Hydrogen: LOW, MEDIUM, HIGH, XHIGH
        GeminiThinkingLevelCaps {
            minimal: false,
            low: true,
            medium: true,
            high: true,
            xhigh: true,
        }
    } else if bare.starts_with("gemini-4-carbon") || bare.starts_with("gemini-4-argon") {
        // Gemini 4 Carbon & Argon: LOW, MEDIUM, HIGH (no MINIMAL, no XHIGH)
        GeminiThinkingLevelCaps {
            minimal: false,
            low: true,
            medium: true,
            high: true,
            xhigh: false,
        }
    } else if bare.starts_with("gemini-3-pro") {
        // Gemini 3 Pro Preview: LOW, HIGH only (no MINIMAL, no MEDIUM, no XHIGH)
        GeminiThinkingLevelCaps {
            minimal: false,
            low: true,
            medium: false,
            high: true,
            xhigh: false,
        }
    } else if bare.starts_with("gemini-3.1-pro") {
        // Gemini 3.1 Pro Preview: LOW, MEDIUM, HIGH
        GeminiThinkingLevelCaps {
            minimal: false,
            low: true,
            medium: true,
            high: true,
            xhigh: false,
        }
    } else if bare.starts_with("gemini-3.1-flash-lite-image") || bare.contains("flash-lite-image") {
        // Gemini 3.1 Flash-Lite Image: MINIMAL, HIGH only (no LOW, no MEDIUM, no XHIGH)
        GeminiThinkingLevelCaps {
            minimal: true,
            low: false,
            medium: false,
            high: true,
            xhigh: false,
        }
    } else if bare.starts_with("gemini-nano-banana") {
        // Gemini Nano Banana 2.1 / 3: MINIMAL, MEDIUM, HIGH (no LOW, no XHIGH)
        GeminiThinkingLevelCaps {
            minimal: true,
            low: false,
            medium: true,
            high: true,
            xhigh: false,
        }
    } else if bare.starts_with("gemini-robotics-er-2")
        || bare.contains("flash-lite")
        || bare.starts_with("gemini-3-flash")
        || bare.starts_with("gemini-3.5-flash")
        || bare.starts_with("gemini-3.6-flash")
    {
        // Gemini 3 / 3.1-flash-lite / 3.5 / 3.6 Flash & Robotics-ER 2: MINIMAL, LOW, MEDIUM, HIGH
        GeminiThinkingLevelCaps {
            minimal: true,
            low: true,
            medium: true,
            high: true,
            xhigh: false,
        }
    } else {
        // Gemini 3.7/3.8 Flash and other Gemini 3+/4+ models: conservative LOW, MEDIUM, HIGH
        GeminiThinkingLevelCaps {
            minimal: false,
            low: true,
            medium: true,
            high: true,
            xhigh: false,
        }
    }
}

/// Validates and maps `ModelSpec.reasoning_effort` to Gemini's `generationConfig.thinkingConfig`:
/// - Gemini 1.x / 2.0: rejects `thinkingConfig`.
/// - `gemini-2.5-flash-lite*` (still served): supports integer `thinkingBudget` (`0` off,
///   `512..=24576`, or `-1` dynamic).
/// - Deprecated `gemini-2.5-flash` / `gemini-2.5-pro` aliases (`gemini-2.5-flash` auto-routes to
///   `gemini-3.5-flash-lite` which rejects `thinkingBudget: 0`): omit `reasoning_effort` or
///   configure an explicit Gemini 3+/4+ / 2.5-flash-lite model ID.
/// - Gemini 3+ / 4+ / Helium models use model-specific `thinkingLevel` and reject numeric budgets.
fn build_gemini_thinking_config(
    model: &str,
    raw_effort: Option<&str>,
) -> Result<Option<Value>, ProviderError> {
    let Some(effort) = raw_effort.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let norm = effort.to_ascii_lowercase();
    let model_l = model.trim().to_ascii_lowercase();
    let bare = model_l.strip_prefix("models/").unwrap_or(&model_l);
    if bare.starts_with("gemini-1.") || bare.starts_with("gemini-2.0") {
        return Err(ProviderError::InvalidPayload(format!(
            "Gemini model '{model}' does not support thinkingConfig (reasoning_effort='{norm}')"
        )));
    }
    if bare.starts_with("gemini-2.5-flash-lite") {
        if let Ok(budget) = norm.parse::<i32>() {
            if budget != -1 && budget != 0 && !(512..=24_576).contains(&budget) {
                return Err(ProviderError::InvalidPayload(format!(
                    "Gemini model '{model}' rejects thinkingBudget={budget} (supported: -1 dynamic, 0 off, or 512..=24576)"
                )));
            }
            return Ok(Some(json!({"thinkingBudget": budget})));
        }
        let budget = match norm.as_str() {
            "none" | "off" | "disabled" => 0,
            "minimal" => 512,
            "low" => 1024,
            "medium" => 8192,
            "high" | "xhigh" | "max" => 24_576,
            "auto" | "dynamic" => -1,
            other => {
                return Err(ProviderError::InvalidPayload(format!(
                    "unsupported Gemini 2.5 Flash-Lite reasoning_effort '{other}' for model '{model}'"
                )));
            }
        };
        return Ok(Some(json!({"thinkingBudget": budget})));
    }
    if bare.starts_with("gemini-2.5") {
        return Err(ProviderError::InvalidPayload(format!(
            "deprecated Gemini 2.5 model '{model}' cannot safely configure reasoning_effort='{norm}' (gemini-2.5-flash routes to gemini-3.5-flash-lite which rejects thinkingBudget=0); omit reasoning_effort or migrate to gemini-2.5-flash-lite / Gemini 3+/4+"
        )));
    }
    if norm.parse::<i32>().is_ok() {
        return Err(ProviderError::InvalidPayload(format!(
            "Gemini model '{model}' uses thinkingLevel rather than numeric thinkingBudget='{norm}'"
        )));
    }

    let caps = gemini_thinking_level_caps(bare);
    // AX6: Gemini 3+ `thinkingLevel` has no true `OFF`/`DISABLED` enum value; per Google's docs
    // `MINIMAL` is the lowest available near-off thinking level (the model may still think lightly
    // on complex tasks). Map `none`/`off`/`disabled`/`minimal` to `MINIMAL` where supported (and
    // reject locally on models like Gemini 3 Pro / 4 Neon where `caps.minimal == false`). True
    // zero-budget disablement (`thinkingBudget: 0`) is used above for Gemini 2.5 Flash-Lite.
    let (level, allowed) = match norm.as_str() {
        "none" | "off" | "disabled" | "minimal" => ("MINIMAL", caps.minimal),
        "low" => ("LOW", caps.low),
        "medium" => ("MEDIUM", caps.medium),
        "high" => ("HIGH", caps.high),
        "xhigh" | "max" => ("XHIGH", caps.xhigh),
        other => {
            return Err(ProviderError::InvalidPayload(format!(
                "unsupported Gemini reasoning_effort '{other}' for model '{model}'"
            )));
        }
    };

    if !allowed {
        return Err(ProviderError::InvalidPayload(format!(
            "Gemini model '{model}' does not support thinking level {level} (reasoning_effort='{norm}'); supported levels: {}",
            caps.supported_list()
        )));
    }

    Ok(Some(json!({"thinkingLevel": level})))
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
        // Z5 + AA5: Strip optional `models/` resource prefix consistently with capability/effort
        // checks using safe UTF-8 `.get(..7)` slicing so non-ASCII hyphens never panic.
        let raw_model = req.model.model.trim();
        let model_id = if raw_model
            .get(..7)
            .is_some_and(|pfx| pfx.eq_ignore_ascii_case("models/"))
        {
            &raw_model[7..]
        } else {
            raw_model
        };
        let url = format!(
            "{}/v1beta/models/{}:streamGenerateContent?alt=sse",
            self.base_url, model_id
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
            let Some(text) = crate::read_bounded_error_body(resp, &cancel).await else {
                let (tx, rx) = mpsc::channel(2);
                let _ = tx.send(Ok(TurnEvent::Cancelled)).await;
                return Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)));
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
                                    // Gemini ProtoJSON omits optional empty `args` struct on zero-arg
                                    // function calls; reject explicit non-object values (null/array/etc).
                                    let args = match fc.get("args") {
                                        Some(v) if v.is_object() => v.clone(),
                                        None => json!({}),
                                        Some(_) => continue,
                                    };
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
