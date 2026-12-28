// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::ProviderError;
use petunia_types::{CanonicalMessage, CanonicalRole, ContentBlock, ModelOrigin};
use std::collections::HashSet;

/// Cross-provider replay adapter (`SPEC.md` §5):
/// - Replays `OpaqueReasoning` blocks byte-for-byte ONLY when `origin == target_origin`.
/// - Strips foreign opaque blocks cleanly without ever stringifying them into assistant text.
/// - Forbids switching providers while a tool-call batch is still open (unanswered call_ids).
pub fn adapt_messages_for_origin(
    messages: &[CanonicalMessage],
    target_origin: &ModelOrigin,
) -> Result<Vec<CanonicalMessage>, ProviderError> {
    // Check whether the trailing conversation has an open tool batch from a different origin.
    let mut pending_calls: HashSet<String> = HashSet::new();
    let mut open_batch_origin: Option<&ModelOrigin> = None;

    for msg in messages {
        for block in &msg.blocks {
            match block {
                ContentBlock::OpaqueReasoning { origin, .. } => {
                    if !pending_calls.is_empty() || msg.role == CanonicalRole::Assistant {
                        open_batch_origin = Some(origin);
                    }
                }
                ContentBlock::ToolCall { call_id, .. } => {
                    pending_calls.insert(call_id.clone());
                }
                ContentBlock::ToolResult { call_id, .. } => {
                    pending_calls.remove(call_id);
                }
                ContentBlock::Text { .. } => {}
            }
        }
        if pending_calls.is_empty() {
            open_batch_origin = None;
        }
    }

    if !pending_calls.is_empty()
        && let Some(orig) = open_batch_origin
            && orig != target_origin {
                return Err(ProviderError::OpenToolBatchSwitchForbidden);
            }

    let mut out = Vec::with_capacity(messages.len());
    for msg in messages {
        let mut filtered_blocks = Vec::with_capacity(msg.blocks.len());
        for block in &msg.blocks {
            match block {
                ContentBlock::OpaqueReasoning { origin, .. } => {
                    if origin == target_origin {
                        filtered_blocks.push(block.clone());
                    }
                    // Foreign opaque reasoning is stripped silently, never stringified.
                }
                other => filtered_blocks.push(other.clone()),
            }
        }
        if !filtered_blocks.is_empty() {
            out.push(CanonicalMessage {
                role: msg.role,
                blocks: filtered_blocks,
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
    fn strips_foreign_opaque_reasoning_and_preserves_same_origin() {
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
                blocks: vec![ContentBlock::Text { text: "hi".into() }],
            },
            CanonicalMessage {
                role: CanonicalRole::Assistant,
                blocks: vec![
                    ContentBlock::OpaqueReasoning {
                        origin: anthropic.clone(),
                        raw: json!({"type": "thinking", "thinking": "secret", "signature": "sig1"}),
                    },
                    ContentBlock::Text { text: "hello".into() },
                ],
            },
        ];

        // Same origin keeps opaque reasoning verbatim.
        let same = adapt_messages_for_origin(&history, &anthropic).unwrap();
        assert_eq!(same[1].blocks.len(), 2);

        // Foreign origin strips opaque reasoning without stringifying.
        let foreign = adapt_messages_for_origin(&history, &openai).unwrap();
        assert_eq!(foreign[1].blocks.len(), 1);
        assert!(matches!(&foreign[1].blocks[0], ContentBlock::Text { text } if text == "hello"));
    }

    #[test]
    fn forbids_provider_switch_with_open_tool_batch() {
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
        let history = vec![CanonicalMessage {
            role: CanonicalRole::Assistant,
            blocks: vec![
                ContentBlock::OpaqueReasoning {
                    origin: anthropic,
                    raw: json!({"type": "thinking", "signature": "sig"}),
                },
                ContentBlock::ToolCall {
                    call_id: "tc_1".into(),
                    provider_call_id: None,
                    name: "read_file".into(),
                    arguments: json!({}),
                },
            ],
        }];
        let err = adapt_messages_for_origin(&history, &openai).unwrap_err();
        assert!(matches!(err, ProviderError::OpenToolBatchSwitchForbidden));
    }
}
