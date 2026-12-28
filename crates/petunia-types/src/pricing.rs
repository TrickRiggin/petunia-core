// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::usage::{CostCompleteness, NormalizedUsage, UsageStatus};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Prices in USD per 1,000,000 tokens.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPricing {
    pub input_per_million: Decimal,
    pub output_per_million: Decimal,
    pub cache_read_per_million: Decimal,
    #[serde(default)]
    pub cache_write_5m_per_million: Option<Decimal>,
    #[serde(default)]
    pub cache_write_1h_per_million: Option<Decimal>,
    #[serde(default)]
    pub cache_write_30m_per_million: Option<Decimal>,
    #[serde(default)]
    pub cache_write_12h_per_million: Option<Decimal>,
    #[serde(default)]
    pub cache_write_default_per_million: Option<Decimal>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PricingTable {
    #[serde(default)]
    pub models: BTreeMap<String, ModelPricing>,
}

impl PricingTable {
    pub fn compute_cost(&self, served_model: &str, usage: &NormalizedUsage) -> (Option<Decimal>, CostCompleteness) {
        if let Some(provider_cost) = usage.provider_cost_usd {
            let completeness = match usage.usage_status {
                UsageStatus::Exact => CostCompleteness::Exact,
                UsageStatus::Partial => CostCompleteness::LowerBound,
                UsageStatus::Unavailable => CostCompleteness::Unavailable,
            };
            return (Some(provider_cost), completeness);
        }

        if usage.usage_status == UsageStatus::Unavailable {
            return (None, CostCompleteness::Unavailable);
        }

        let Some(p) = self.models.get(served_model) else {
            return (None, CostCompleteness::Unavailable);
        };

        let million = Decimal::from(1_000_000i64);
        let rate = |tokens: i64, per_m: Decimal| -> Decimal {
            (Decimal::from(tokens) * per_m) / million
        };

        let mut total = Decimal::ZERO;
        let mut exact = usage.usage_status == UsageStatus::Exact;

        if let Some(u) = usage.uncached_input_tokens {
            total += rate(u, p.input_per_million);
        } else {
            exact = false;
        }

        if let Some(r) = usage.cache_read_tokens {
            total += rate(r, p.cache_read_per_million);
        }

        if let Some(o) = usage.output_tokens {
            total += rate(o, p.output_per_million);
        } else {
            exact = false;
        }

        // Handle cache writes accurately by TTL split when available.
        if let Some(split) = &usage.cache_write_ttl_split {
            let mut priced_split_tokens = 0i64;
            let mut missing_rate = false;

            if let Some(t) = split.ephemeral_5m_tokens {
                priced_split_tokens += t;
                if let Some(r) = p.cache_write_5m_per_million.or(p.cache_write_default_per_million) {
                    total += rate(t, r);
                } else {
                    missing_rate = true;
                }
            }
            if let Some(t) = split.ephemeral_1h_tokens {
                priced_split_tokens += t;
                if let Some(r) = p.cache_write_1h_per_million {
                    total += rate(t, r);
                } else {
                    missing_rate = true;
                }
            }
            if let Some(t) = split.ttl_30m_tokens {
                priced_split_tokens += t;
                if let Some(r) = p.cache_write_30m_per_million.or(p.cache_write_default_per_million) {
                    total += rate(t, r);
                } else {
                    missing_rate = true;
                }
            }
            if let Some(t) = split.ttl_12h_tokens {
                priced_split_tokens += t;
                if let Some(r) = p.cache_write_12h_per_million {
                    total += rate(t, r);
                } else {
                    missing_rate = true;
                }
            }
            if missing_rate {
                exact = false;
            }
            if let Some(total_cw) = usage.cache_write_tokens {
                let rem = total_cw - priced_split_tokens;
                if rem > 0 {
                    if let Some(r) = p.cache_write_default_per_million {
                        total += rate(rem, r);
                    } else {
                        exact = false;
                    }
                }
            }
        } else if let Some(cw) = usage.cache_write_tokens {
            if cw > 0 {
                let ttl_rates: Vec<Decimal> = [
                    p.cache_write_5m_per_million,
                    p.cache_write_1h_per_million,
                    p.cache_write_30m_per_million,
                    p.cache_write_12h_per_million,
                    p.cache_write_default_per_million,
                ]
                .into_iter()
                .flatten()
                .collect();

                if let Some(min_rate) = ttl_rates.iter().copied().min() {
                    let all_equal = ttl_rates.iter().all(|r| *r == min_rate);
                    if all_equal {
                        total += rate(cw, min_rate);
                    } else {
                        // Multiple TTL tiers exist and no split was returned: use minimum rate
                        // and explicitly mark completeness as LowerBound (never falsely Exact).
                        total += rate(cw, min_rate);
                        exact = false;
                    }
                } else {
                    exact = false;
                }
            }
        } else if usage.raw_usage.is_some() {
            // e.g. Gemini where cache_write_tokens is natively None
            exact = false;
        }

        let completeness = if exact {
            CostCompleteness::Exact
        } else {
            CostCompleteness::LowerBound
        };
        (Some(total), completeness)
    }
}
