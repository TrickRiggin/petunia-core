// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::ProviderError;
use petunia_types::{CanonicalMessage, CanonicalRole, ContentBlock, ModelOrigin};
use std::collections::{HashMap, HashSet};

/// Cross-provider replay adapter (`SPEC.md` §5):
/// - Replays `OpaqueReasoning`, `thought_signature`, and native `provider_call_id` ONLY when
///   origin matches `{provider, api_protocol, model}` exactly.
/// - Strips foreign opaque reasoning blocks cleanly (never stringifies into assistant text).
/// - Clears foreign `provider_call_id` and `thought_signature` so cross-provider replays
///   always use canonical normalized `^[A-Za-z0-9_-]{1,64}$` `call_id`s.
/// - Forbids switching providers while ANY tool-call batch is still open (unanswered `call_id`s),
///   including ordinary non-thinking tool calls and batches with unknown origin.
pub fn adapt_messages_for_origin(
    messages: &[CanonicalMessage],
    target_origin: &ModelOrigin,
) -> Result<Vec<CanonicalMessage>, ProviderError> {
    let mut pending_calls: HashSet<String> = HashSet::new();
    let mut open_batch_origin: Option<ModelOrigin> = None;
    let mut open_batch_unknown_origin = false;
    let mut call_origins: HashMap<String, Option<ModelOrigin>> = HashMap::new();

    for msg in messages {
        let inferred_origin = msg.origin.clone().or_else(|| {
            msg.blocks.iter().find_map(|b| match b {
                ContentBlock::OpaqueReasoning { origin, .. } => Some(origin.clone()),
                _ => None,
            })
        });

        let mut msg_opened_calls = false;
        for block in &msg.blocks {
            match block {
                ContentBlock::ToolCall { call_id, .. } => {
                    pending_calls.insert(call_id.clone());
                    call_origins.insert(call_id.clone(), inferred_origin.clone());
                    msg_opened_calls = true;
                }
                ContentBlock::ToolResult { call_id, .. } => {
                    pending_calls.remove(call_id);
                }
                ContentBlock::OpaqueReasoning { .. } | ContentBlock::Text { .. } => {}
            }
        }

        if msg_opened_calls {
            match &inferred_origin {
                Some(orig) => {
                    open_batch_origin = Some(orig.clone());
                    open_batch_unknown_origin = false;
                }
                None => {
                    open_batch_origin = None;
                    open_batch_unknown_origin = true;
                }
            }
        }

        if pending_calls.is_empty() {
            open_batch_origin = None;
            open_batch_unknown_origin = false;
        }
    }

    if !pending_calls.is_empty()
        && (open_batch_unknown_origin || open_batch_origin.as_ref() != Some(target_origin))
    {
        return Err(ProviderError::OpenToolBatchSwitchForbidden);
    }

    let mut out = Vec::with_capacity(messages.len());
    for msg in messages {
        let msg_origin = msg.origin.as_ref().or_else(|| {
            msg.blocks.iter().find_map(|b| match b {
                ContentBlock::OpaqueReasoning { origin, .. } => Some(origin),
                _ => None,
            })
        });
        let msg_same_origin = msg_origin == Some(target_origin);

        let mut filtered_blocks = Vec::with_capacity(msg.blocks.len());
        for block in &msg.blocks {
            match block {
                ContentBlock::OpaqueReasoning { origin, .. } => {
                    if origin == target_origin {
                        filtered_blocks.push(block.clone());
                    }
                    // Foreign opaque reasoning is stripped silently, never stringified.
                }
                ContentBlock::Text {
                    text,
                    thought_signature,
                } => {
                    filtered_blocks.push(ContentBlock::Text {
                        text: text.clone(),
                        thought_signature: if msg_same_origin {
                            thought_signature.clone()
                        } else {
                            None
                        },
                    });
                }
                ContentBlock::ToolCall {
                    call_id,
                    provider_call_id,
                    name,
                    arguments,
                    thought_signature,
                } => {
                    filtered_blocks.push(ContentBlock::ToolCall {
                        call_id: call_id.clone(),
                        provider_call_id: if msg_same_origin {
                            provider_call_id.clone()
                        } else {
                            None
                        },
                        name: name.clone(),
                        arguments: arguments.clone(),
                        thought_signature: if msg_same_origin {
                            thought_signature.clone()
                        } else {
                            None
                        },
                    });
                }
                ContentBlock::ToolResult {
                    call_id,
                    provider_call_id,
                    tool_name,
                    is_error,
                    content,
                } => {
                    let result_same_origin = call_origins
                        .get(call_id)
                        .and_then(|o| o.as_ref())
                        .or(msg_origin)
                        == Some(target_origin);
                    filtered_blocks.push(ContentBlock::ToolResult {
                        call_id: call_id.clone(),
                        provider_call_id: if result_same_origin {
                            provider_call_id.clone()
                        } else {
                            None
                        },
                        tool_name: tool_name.clone(),
                        is_error: *is_error,
                        content: content.clone(),
                    });
                }
            }
        }
        if !filtered_blocks.is_empty() {
            out.push(CanonicalMessage {
                role: msg.role,
                blocks: filtered_blocks,
                origin: if msg.role == CanonicalRole::Assistant && !msg_same_origin {
                    None
                } else {
                    msg.origin.clone()
                },
            });
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use petunia_types::ApiProtocol;
    use serde_json::json;

    #[test]
    fn strips_foreign_opaque_reasoning_signatures_and_provider_ids() {
        let anthropic = ModelOrigin {
            provider: "anthropic".into(),
            api_protocol: ApiProtocol::AnthropicMessages,
            model: "claude-sonnet".into(),
        };
        let openai = ModelOrigin {
            provider: "openai".into(),
            api_protocol: ApiProtocol::OpenAiResponses,
            model: "gpt-5.2".into(),
        };

        let history = vec![
            CanonicalMessage {
                role: CanonicalRole::User,
                blocks: vec![ContentBlock::text("hi")],
                origin: None,
            },
            CanonicalMessage {
                role: CanonicalRole::Assistant,
                origin: Some(anthropic.clone()),
                blocks: vec![
                    ContentBlock::OpaqueReasoning {
                        origin: anthropic.clone(),
                        raw: json!({"type": "thinking", "thinking": "secret", "signature": "sig1"}),
                    },
                    ContentBlock::Text {
                        text: "hello".into(),
                        thought_signature: Some("tsig".into()),
                    },
                    ContentBlock::ToolCall {
                        call_id: "tc_norm_1".into(),
                        provider_call_id: Some("weird:raw/id".into()),
                        name: "read_file".into(),
                        arguments: json!({}),
                        thought_signature: Some("fcsig".into()),
                    },
                ],
            },
            CanonicalMessage {
                role: CanonicalRole::Tool,
                origin: None,
                blocks: vec![ContentBlock::ToolResult {
                    call_id: "tc_norm_1".into(),
                    provider_call_id: Some("weird:raw/id".into()),
                    tool_name: "read_file".into(),
                    is_error: false,
                    content: json!({"ok": true}),
                }],
            },
        ];

        // Same origin preserves opaque reasoning, signatures, and provider_call_id.
        let same = adapt_messages_for_origin(&history, &anthropic).unwrap();
        assert_eq!(same[1].blocks.len(), 3);
        assert!(matches!(
            &same[1].blocks[2],
            ContentBlock::ToolCall {
                provider_call_id: Some(pid),
                thought_signature: Some(_),
                ..
            } if pid == "weird:raw/id"
        ));
        assert!(matches!(
            &same[2].blocks[0],
            ContentBlock::ToolResult {
                provider_call_id: Some(pid),
                ..
            } if pid == "weird:raw/id"
        ));

        // Foreign origin strips opaque reasoning, signatures, and foreign provider_call_id.
        let foreign = adapt_messages_for_origin(&history, &openai).unwrap();
        assert_eq!(foreign[1].blocks.len(), 2);
        assert!(matches!(
            &foreign[1].blocks[0],
            ContentBlock::Text {
                text,
                thought_signature: None
            } if text == "hello"
        ));
        assert!(matches!(
            &foreign[1].blocks[1],
            ContentBlock::ToolCall {
                call_id,
                provider_call_id: None,
                thought_signature: None,
                ..
            } if call_id == "tc_norm_1"
        ));
        assert!(matches!(
            &foreign[2].blocks[0],
            ContentBlock::ToolResult {
                call_id,
                provider_call_id: None,
                ..
            } if call_id == "tc_norm_1"
        ));
    }

    #[test]
    fn forbids_provider_switch_with_open_ordinary_tool_batch() {
        let anthropic = ModelOrigin {
            provider: "anthropic".into(),
            api_protocol: ApiProtocol::AnthropicMessages,
            model: "claude-sonnet".into(),
        };
        let openai = ModelOrigin {
            provider: "openai".into(),
            api_protocol: ApiProtocol::OpenAiResponses,
            model: "gpt-5.2".into(),
        };
        // No OpaqueReasoning block at all — ordinary tool call batch only!
        let history = vec![CanonicalMessage {
            role: CanonicalRole::Assistant,
            origin: Some(anthropic),
            blocks: vec![ContentBlock::ToolCall {
                call_id: "tc_1".into(),
                provider_call_id: None,
                name: "read_file".into(),
                arguments: json!({}),
                thought_signature: None,
            }],
        }];
        let err = adapt_messages_for_origin(&history, &openai).unwrap_err();
        assert!(matches!(err, ProviderError::OpenToolBatchSwitchForbidden));
    }

    #[test]
    fn forbids_switch_when_open_tool_batch_origin_is_unknown() {
        let openai = ModelOrigin {
            provider: "openai".into(),
            api_protocol: ApiProtocol::OpenAiResponses,
            model: "gpt-5.2".into(),
        };
        let history = vec![CanonicalMessage {
            role: CanonicalRole::Assistant,
            origin: None,
            blocks: vec![ContentBlock::ToolCall {
                call_id: "tc_1".into(),
                provider_call_id: None,
                name: "read_file".into(),
                arguments: json!({}),
                thought_signature: None,
            }],
        }];
        let err = adapt_messages_for_origin(&history, &openai).unwrap_err();
        assert!(matches!(err, ProviderError::OpenToolBatchSwitchForbidden));
    }
}
