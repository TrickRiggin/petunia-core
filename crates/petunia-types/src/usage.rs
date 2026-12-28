// SPDX-License-Identifier: MIT OR Apache-2.0

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageStatus {
    Exact,
    Partial,
    Unavailable,
}

impl UsageStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Partial => "partial",
            Self::Unavailable => "unavailable",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostCompleteness {
    Exact,
    LowerBound,
    Unavailable,
}

impl CostCompleteness {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::LowerBound => "lower_bound",
            Self::Unavailable => "unavailable",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallKind {
    Main,
    Subagent,
    Compaction,
    Review,
    VisionFallback,
}

impl CallKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Subagent => "subagent",
            Self::Compaction => "compaction",
            Self::Review => "review",
            Self::VisionFallback => "vision_fallback",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallOutcomeStatus {
    Completed,
    Failed,
    Cancelled,
    Timeout,
}

impl CallOutcomeStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Timeout => "timeout",
        }
    }
}

/// Provider-native cache write TTL buckets (Anthropic 5m/1h; OpenAI GPT-5.6+ 30m/12h).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheWriteTtlSplit {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ephemeral_5m_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ephemeral_1h_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl_30m_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl_12h_tokens: Option<i64>,
}

impl CacheWriteTtlSplit {
    pub fn is_empty(&self) -> bool {
        self.ephemeral_5m_tokens.is_none()
            && self.ephemeral_1h_tokens.is_none()
            && self.ttl_30m_tokens.is_none()
            && self.ttl_12h_tokens.is_none()
    }
}

/// Canonical, provider-normalized token accounting with strict unknown vs. zero distinction.
/// Never adds `reasoning_tokens` on top of `output_tokens` (reasoning is a subset of output_total).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedUsage {
    pub usage_status: UsageStatus,
    pub uncached_input_tokens: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
    pub output_tokens: Option<i64>,
    pub reasoning_tokens: Option<i64>,
    pub tool_use_prompt_tokens: Option<i64>,
    pub total_tokens: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_write_ttl_split: Option<CacheWriteTtlSplit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider_cost_usd: Option<Decimal>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_usage: Option<Value>,
}

impl NormalizedUsage {
    pub fn unavailable() -> Self {
        Self {
            usage_status: UsageStatus::Unavailable,
            uncached_input_tokens: None,
            cache_read_tokens: None,
            cache_write_tokens: None,
            output_tokens: None,
            reasoning_tokens: None,
            tool_use_prompt_tokens: None,
            total_tokens: None,
            cache_write_ttl_split: None,
            provider_cost_usd: None,
            raw_usage: None,
        }
    }

    /// Total prompt input tokens (uncached + cache_read + cache_write), used for hybrid compaction trigger.
    pub fn total_prompt_input_tokens(&self) -> Option<i64> {
        let u = self.uncached_input_tokens?;
        let r = self.cache_read_tokens.unwrap_or(0);
        let w = self.cache_write_tokens.unwrap_or(0);
        Some(u.saturating_add(r).saturating_add(w))
    }

    /// OpenAI Responses / OpenRouter Responses canonical conversion.
    /// `input_tokens` includes `cached_tokens` AND `cache_write_tokens` (GPT-5.6+).
    /// `output_tokens` includes `reasoning_tokens`.
    pub fn from_openai_responses(raw: &Value, status: UsageStatus, provider_cost: Option<Decimal>) -> Self {
        let input_total = raw.get("input_tokens").and_then(Value::as_i64);
        let input_details = raw.get("input_tokens_details");
        let cached = input_details
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let cache_write = raw
            .get("cache_write_tokens")
            .and_then(Value::as_i64)
            .or_else(|| {
                input_details
                    .and_then(|d| d.get("cache_write_tokens"))
                    .and_then(Value::as_i64)
            });

        let ttl_details = input_details.and_then(|d| d.get("cache_write_tokens_details"));
        let ttl_30m = ttl_details
            .and_then(|d| d.get("ttl_30m_tokens"))
            .and_then(Value::as_i64);
        let ttl_12h = ttl_details
            .and_then(|d| d.get("ttl_12h_tokens"))
            .and_then(Value::as_i64);

        let split = CacheWriteTtlSplit {
            ttl_30m_tokens: ttl_30m,
            ttl_12h_tokens: ttl_12h,
            ..Default::default()
        };

        let inferred_cache_write = cache_write.or_else(|| match (ttl_30m, ttl_12h) {
            (Some(a), Some(b)) => Some(a + b),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        });

        let uncached = input_total
            .map(|t| (t - cached - inferred_cache_write.unwrap_or(0)).max(0));
        let output = raw.get("output_tokens").and_then(Value::as_i64);
        let reasoning = raw
            .get("output_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(Value::as_i64);
        let total = raw
            .get("total_tokens")
            .and_then(Value::as_i64)
            .or_else(|| match (input_total, output) {
                (Some(i), Some(o)) => Some(i + o),
                _ => None,
            });

        Self {
            usage_status: status,
            uncached_input_tokens: uncached,
            cache_read_tokens: input_total.map(|_| cached),
            cache_write_tokens: inferred_cache_write.or_else(|| input_total.map(|_| 0)),
            output_tokens: output,
            reasoning_tokens: reasoning,
            tool_use_prompt_tokens: None,
            total_tokens: total,
            cache_write_ttl_split: (!split.is_empty()).then_some(split),
            provider_cost_usd: provider_cost,
            raw_usage: Some(raw.clone()),
        }
    }

    /// Anthropic Messages canonical conversion.
    /// Raw `input_tokens` is ONLY uncached input; cache_read and cache_creation are separate.
    /// `cache_creation.{ephemeral_5m_input_tokens, ephemeral_1h_input_tokens}` arrives in `message_start`.
    pub fn from_anthropic_parts(
        start_usage: Option<&Value>,
        delta_usage: Option<&Value>,
        status: UsageStatus,
    ) -> Self {
        let pick_i64 = |key: &str| -> Option<i64> {
            delta_usage
                .and_then(|v| v.get(key))
                .and_then(Value::as_i64)
                .or_else(|| start_usage.and_then(|v| v.get(key)).and_then(Value::as_i64))
        };

        let uncached = pick_i64("input_tokens");
        let cache_read = pick_i64("cache_read_input_tokens");
        let cache_write = pick_i64("cache_creation_input_tokens");
        let output = pick_i64("output_tokens");
        let reasoning = delta_usage
            .and_then(|v| v.get("output_tokens_details"))
            .and_then(|d| d.get("thinking_tokens"))
            .and_then(Value::as_i64)
            .or_else(|| {
                start_usage
                    .and_then(|v| v.get("output_tokens_details"))
                    .and_then(|d| d.get("thinking_tokens"))
                    .and_then(Value::as_i64)
            });

        // 5m/1h split comes ONLY on message_start (preserve it across message_delta).
        let cc = start_usage
            .and_then(|v| v.get("cache_creation"))
            .or_else(|| delta_usage.and_then(|v| v.get("cache_creation")));
        let split = CacheWriteTtlSplit {
            ephemeral_5m_tokens: cc
                .and_then(|v| v.get("ephemeral_5m_input_tokens"))
                .and_then(Value::as_i64),
            ephemeral_1h_tokens: cc
                .and_then(|v| v.get("ephemeral_1h_input_tokens"))
                .and_then(Value::as_i64),
            ..Default::default()
        };

        let total = match (uncached, output) {
            (Some(u), Some(o)) => Some(u + cache_read.unwrap_or(0) + cache_write.unwrap_or(0) + o),
            _ => None,
        };

        let raw_merged = serde_json::json!({
            "message_start_usage": start_usage,
            "message_delta_usage": delta_usage,
        });

        Self {
            usage_status: status,
            uncached_input_tokens: uncached,
            cache_read_tokens: cache_read,
            cache_write_tokens: cache_write,
            output_tokens: output,
            reasoning_tokens: reasoning,
            tool_use_prompt_tokens: None,
            total_tokens: total,
            cache_write_ttl_split: (!split.is_empty()).then_some(split),
            provider_cost_usd: None,
            raw_usage: Some(raw_merged),
        }
    }

    /// Google Gemini `usageMetadata` canonical conversion.
    /// `input_total = promptTokenCount + toolUsePromptTokenCount`.
    /// `output_total = candidatesTokenCount + thoughtsTokenCount`.
    /// `cache_write_tokens` is strictly `None` (unavailable natively in Gemini usageMetadata).
    pub fn from_gemini_metadata(raw: &Value, status: UsageStatus) -> Self {
        let prompt = raw.get("promptTokenCount").and_then(Value::as_i64);
        let tool_use_prompt = raw.get("toolUsePromptTokenCount").and_then(Value::as_i64);
        let cached = raw.get("cachedContentTokenCount").and_then(Value::as_i64);
        let candidates = raw.get("candidatesTokenCount").and_then(Value::as_i64);
        let thoughts = raw.get("thoughtsTokenCount").and_then(Value::as_i64);
        let total = raw.get("totalTokenCount").and_then(Value::as_i64);

        let input_total = prompt.map(|p| p + tool_use_prompt.unwrap_or(0));
        let uncached = input_total.map(|t| (t - cached.unwrap_or(0)).max(0));
        let output = match (candidates, thoughts) {
            (Some(c), Some(t)) => Some(c + t),
            (Some(c), None) => Some(c),
            (None, Some(t)) => Some(t),
            (None, None) => None,
        };

        Self {
            usage_status: status,
            uncached_input_tokens: uncached,
            cache_read_tokens: cached.or_else(|| input_total.map(|_| 0)),
            cache_write_tokens: None, // Gemini does not report written cache tokens natively.
            output_tokens: output,
            reasoning_tokens: thoughts,
            tool_use_prompt_tokens: tool_use_prompt,
            total_tokens: total,
            cache_write_ttl_split: None,
            provider_cost_usd: None,
            raw_usage: Some(raw.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn openai_responses_subtracts_both_cached_and_cache_write() {
        let raw = json!({
            "input_tokens": 10000,
            "input_tokens_details": {
                "cached_tokens": 6000,
                "cache_write_tokens": 2500,
                "cache_write_tokens_details": {
                    "ttl_30m_tokens": 2000,
                    "ttl_12h_tokens": 500
                }
            },
            "output_tokens": 1200,
            "output_tokens_details": { "reasoning_tokens": 400 },
            "total_tokens": 11200
        });
        let u = NormalizedUsage::from_openai_responses(&raw, UsageStatus::Exact, None);
        assert_eq!(u.uncached_input_tokens, Some(1500));
        assert_eq!(u.cache_read_tokens, Some(6000));
        assert_eq!(u.cache_write_tokens, Some(2500));
        assert_eq!(u.output_tokens, Some(1200));
        assert_eq!(u.reasoning_tokens, Some(400));
        let split = u.cache_write_ttl_split.unwrap();
        assert_eq!(split.ttl_30m_tokens, Some(2000));
        assert_eq!(split.ttl_12h_tokens, Some(500));
    }

    #[test]
    fn anthropic_preserves_message_start_ttl_split_across_message_delta() {
        let start = json!({
            "input_tokens": 800,
            "cache_creation_input_tokens": 3000,
            "cache_read_input_tokens": 12000,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 1000,
                "ephemeral_1h_input_tokens": 2000
            },
            "output_tokens": 5
        });
        let delta = json!({
            "output_tokens": 450,
            "output_tokens_details": { "thinking_tokens": 180 }
        });
        let u = NormalizedUsage::from_anthropic_parts(Some(&start), Some(&delta), UsageStatus::Exact);
        assert_eq!(u.uncached_input_tokens, Some(800));
        assert_eq!(u.cache_read_tokens, Some(12000));
        assert_eq!(u.cache_write_tokens, Some(3000));
        assert_eq!(u.output_tokens, Some(450));
        assert_eq!(u.reasoning_tokens, Some(180));
        assert_eq!(u.total_tokens, Some(16250));
        let split = u.cache_write_ttl_split.unwrap();
        assert_eq!(split.ephemeral_5m_tokens, Some(1000));
        assert_eq!(split.ephemeral_1h_tokens, Some(2000));
    }

    #[test]
    fn gemini_adds_tool_use_prompt_and_thoughts_and_marks_cache_write_none() {
        let raw = json!({
            "promptTokenCount": 5000,
            "toolUsePromptTokenCount": 500,
            "cachedContentTokenCount": 4000,
            "candidatesTokenCount": 300,
            "thoughtsTokenCount": 200,
            "totalTokenCount": 6000
        });
        let u = NormalizedUsage::from_gemini_metadata(&raw, UsageStatus::Exact);
        assert_eq!(u.uncached_input_tokens, Some(1500));
        assert_eq!(u.cache_read_tokens, Some(4000));
        assert_eq!(u.cache_write_tokens, None);
        assert_eq!(u.output_tokens, Some(500));
        assert_eq!(u.reasoning_tokens, Some(200));
        assert_eq!(u.tool_use_prompt_tokens, Some(500));
    }
}
