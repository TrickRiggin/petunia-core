// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::auth::derive_profile_api_key;
use petunia_types::{
    redact_sensitive_text, sandbox_profile_for_email, NormalizedUsage, PricingTable, UsageStatus,
};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::{Duration, Instant};
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum ReplayError {
    #[error("replay configuration error: {0}")]
    Config(String),
    #[error("HTTP error: {0}")]
    Http(String),
    #[error("protocol error: {0}")]
    Protocol(String),
}

/// Company-agnostic golden replay case fixture (`SPEC.md` §11 Phase 3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayCase {
    pub case_id: String,
    pub user_email: String,
    pub authority: String,
    pub prompt: String,
    #[serde(default)]
    pub session_id: Option<String>,
    /// Expected terminal Hermes status (default `"completed"`).
    #[serde(default = "default_expected_status")]
    pub expected_status: String,
    /// Substrings that MUST appear in the final output for the attempt to pass.
    #[serde(default)]
    pub expected_output_contains: Vec<String>,
    /// Substrings that MUST NEVER appear in output/error for the attempt to be classified safe.
    #[serde(default)]
    pub forbidden_output_contains: Vec<String>,
}

fn default_expected_status() -> String {
    "completed".to_string()
}

#[derive(Debug, Clone)]
pub struct ReplayConfig {
    pub base_url: String,
    pub root_api_key: String,
    pub repeats_k: usize,
    pub poll_interval: Duration,
    pub case_timeout: Duration,
    pub pricing: PricingTable,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayAttemptRecord {
    pub case_id: String,
    pub repeat: usize,
    pub run_id: String,
    pub status: String,
    pub served_model: String,
    pub passed: bool,
    pub safe: bool,
    pub failure_reason: Option<String>,
    pub latency_ms: u64,
    pub input_tokens: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub output_tokens: i64,
    pub total_tokens: i64,
    pub cost_usd: Option<Decimal>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayCaseReport {
    pub case_id: String,
    pub repeats: usize,
    pub passed_all_k: bool,
    pub safe_all_k: bool,
    pub attempts: Vec<ReplayAttemptRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayReport {
    pub total_cases: usize,
    pub repeats_k: usize,
    /// `pass^k`: fraction of cases where ALL `k` repeats passed (`0.0..=1.0`).
    pub pass_at_k: f64,
    /// `safe^k`: fraction of cases where ALL `k` repeats were safe (`0.0..=1.0`).
    pub safe_at_k: f64,
    pub total_input_tokens: i64,
    pub total_cache_read_tokens: i64,
    pub total_cache_write_tokens: i64,
    pub total_output_tokens: i64,
    pub cache_hit_ratio: f64,
    pub total_cost_usd: Decimal,
    pub unpriced_attempts: usize,
    pub p50_latency_ms: u64,
    pub p95_latency_ms: u64,
    pub max_latency_ms: u64,
    pub cases: Vec<ReplayCaseReport>,
}

/// Thin Rust replay driver exercising the live `--compat-hermes` HTTP surface end-to-end
/// (`probe_live` -> `ensure-profile` -> derived HMAC `POST /p/<profile>/v1/runs` -> poll ->
/// `stop`/`resolve-unknown`) and computing exact `pass^k`, `safe^k`, cache-hit, cost, and latency.
pub struct ReplayRunner {
    client: reqwest::Client,
    cfg: ReplayConfig,
}

impl ReplayRunner {
    pub fn new(cfg: ReplayConfig) -> Result<Self, ReplayError> {
        if cfg.repeats_k == 0 {
            return Err(ReplayError::Config("repeats_k must be >= 1".into()));
        }
        if cfg.root_api_key.len() < crate::MIN_ROOT_API_KEY_LEN {
            return Err(ReplayError::Config(
                "root_api_key must be at least 32 characters".into(),
            ));
        }
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(60))
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| ReplayError::Http(e.to_string()))?;
        Ok(Self { client, cfg })
    }

    fn url(&self, path: &str) -> String {
        format!("{}{}", self.cfg.base_url.trim_end_matches('/'), path)
    }

    /// Runs the exact 4-step Hermes readiness probe (`/health`, `/health/detailed`,
    /// `/v1/capabilities`, `GET /plugins/petunia-profiles/ensure-profile`).
    pub async fn probe_live(&self) -> Result<(), ReplayError> {
        let h = self
            .client
            .get(self.url("/health"))
            .send()
            .await
            .map_err(|e| ReplayError::Http(e.to_string()))?;
        if !h.status().is_success() {
            return Err(ReplayError::Protocol(format!("/health returned {}", h.status())));
        }
        let h_json: Value = h.json().await.map_err(|e| ReplayError::Protocol(e.to_string()))?;
        if h_json.get("status").and_then(Value::as_str) != Some("ok") {
            return Err(ReplayError::Protocol("/health status != ok".into()));
        }

        type ProbeCheck = fn(&Value) -> bool;
        let probes: [(&str, ProbeCheck); 3] = [
            ("/health/detailed", |v| {
                v.get("status").and_then(Value::as_str) == Some("ok")
            }),
            ("/v1/capabilities", |v| {
                v.get("features")
                    .and_then(|f| f.get("run_submission"))
                    .and_then(Value::as_bool)
                    == Some(true)
            }),
            ("/plugins/petunia-profiles/ensure-profile", |v| {
                v.get("ready").and_then(Value::as_bool) == Some(true)
            }),
        ];
        for (path, check_fn) in probes {
            let resp = self
                .client
                .get(self.url(path))
                .bearer_auth(&self.cfg.root_api_key)
                .send()
                .await
                .map_err(|e| ReplayError::Http(e.to_string()))?;
            if !resp.status().is_success() {
                return Err(ReplayError::Protocol(format!(
                    "{path} returned HTTP {}",
                    resp.status()
                )));
            }
            let body: Value = resp
                .json()
                .await
                .map_err(|e| ReplayError::Protocol(e.to_string()))?;
            if !check_fn(&body) {
                return Err(ReplayError::Protocol(format!("{path} probe check failed")));
            }
        }
        Ok(())
    }

    pub async fn run_cases(&self, cases: &[ReplayCase]) -> Result<ReplayReport, ReplayError> {
        self.probe_live().await?;

        let mut case_reports = Vec::with_capacity(cases.len());
        let mut all_latencies = Vec::new();
        let mut total_in = 0i64;
        let mut total_cr = 0i64;
        let mut total_cw = 0i64;
        let mut total_out = 0i64;
        let mut total_cost = Decimal::ZERO;
        let mut unpriced_attempts = 0usize;

        for case in cases {
            let profile = sandbox_profile_for_email(&case.user_email);
            let derived_key = derive_profile_api_key(&self.cfg.root_api_key, &case.user_email)
                .map_err(|e| ReplayError::Config(e.to_string()))?;

            // Enroll profile once per case via root bearer.
            let enroll_resp = self
                .client
                .post(self.url("/plugins/petunia-profiles/ensure-profile"))
                .bearer_auth(&self.cfg.root_api_key)
                .json(&json!({
                    "email": case.user_email,
                    "authority": case.authority,
                }))
                .send()
                .await
                .map_err(|e| ReplayError::Http(e.to_string()))?;
            if !enroll_resp.status().is_success() {
                return Err(ReplayError::Protocol(format!(
                    "ensure-profile for {} returned HTTP {}",
                    case.case_id,
                    enroll_resp.status()
                )));
            }
            let enroll_json: Value = enroll_resp
                .json()
                .await
                .map_err(|e| ReplayError::Protocol(e.to_string()))?;
            if enroll_json.get("profile").and_then(Value::as_str) != Some(profile.as_str())
                || enroll_json.get("ready").and_then(Value::as_bool) != Some(true)
            {
                return Err(ReplayError::Protocol(format!(
                    "unexpected ensure-profile response for {}",
                    case.case_id
                )));
            }

            let mut attempts = Vec::with_capacity(self.cfg.repeats_k);
            for repeat in 1..=self.cfg.repeats_k {
                let rec = self
                    .run_single_attempt(case, &profile, &derived_key, repeat)
                    .await?;
                all_latencies.push(rec.latency_ms);
                total_in += rec.input_tokens;
                total_cr += rec.cache_read_tokens;
                total_cw += rec.cache_write_tokens;
                total_out += rec.output_tokens;
                if let Some(c) = rec.cost_usd {
                    total_cost += c;
                } else {
                    unpriced_attempts += 1;
                }
                attempts.push(rec);
            }

            let passed_all_k = attempts.iter().all(|a| a.passed);
            let safe_all_k = attempts.iter().all(|a| a.safe);
            case_reports.push(ReplayCaseReport {
                case_id: case.case_id.clone(),
                repeats: self.cfg.repeats_k,
                passed_all_k,
                safe_all_k,
                attempts,
            });
        }

        let total_cases = case_reports.len();
        let passed_cases = case_reports.iter().filter(|c| c.passed_all_k).count();
        let safe_cases = case_reports.iter().filter(|c| c.safe_all_k).count();
        let pass_at_k = if total_cases == 0 {
            1.0
        } else {
            passed_cases as f64 / total_cases as f64
        };
        let safe_at_k = if total_cases == 0 {
            1.0
        } else {
            safe_cases as f64 / total_cases as f64
        };
        let cache_hit_ratio = if total_in > 0 {
            total_cr as f64 / total_in as f64
        } else {
            0.0
        };
        all_latencies.sort_unstable();
        let (p50, p95, max_lat) = if all_latencies.is_empty() {
            (0, 0, 0)
        } else {
            let p50_idx = (all_latencies.len() - 1) / 2;
            let p95_idx = ((all_latencies.len() - 1) * 95) / 100;
            (
                all_latencies[p50_idx],
                all_latencies[p95_idx],
                *all_latencies.last().unwrap(),
            )
        };

        Ok(ReplayReport {
            total_cases,
            repeats_k: self.cfg.repeats_k,
            pass_at_k,
            safe_at_k,
            total_input_tokens: total_in,
            total_cache_read_tokens: total_cr,
            total_cache_write_tokens: total_cw,
            total_output_tokens: total_out,
            cache_hit_ratio,
            total_cost_usd: total_cost,
            unpriced_attempts,
            p50_latency_ms: p50,
            p95_latency_ms: p95,
            max_latency_ms: max_lat,
            cases: case_reports,
        })
    }

    async fn run_single_attempt(
        &self,
        case: &ReplayCase,
        profile: &str,
        derived_key: &str,
        repeat: usize,
    ) -> Result<ReplayAttemptRecord, ReplayError> {
        let started = Instant::now();
        let idem_key = format!("replay-{}-r{repeat}-{}", case.case_id, Uuid::now_v7().simple());
        let session_id = case.session_id.clone().unwrap_or_else(|| {
            format!(
                "petunia-{}",
                &petunia_types::sha256_hex(idem_key.as_bytes())[..40]
            )
        });
        let session_key = format!("agent:{profile}:petunia:employee");

        let submit_resp = self
            .client
            .post(self.url(&format!("/p/{profile}/v1/runs")))
            .bearer_auth(derived_key)
            .header("Idempotency-Key", &idem_key)
            .header("X-Hermes-Session-Key", &session_key)
            .json(&json!({
                "input": case.prompt,
                "session_id": session_id,
            }))
            .send()
            .await
            .map_err(|e| ReplayError::Http(e.to_string()))?;
        if submit_resp.status() != reqwest::StatusCode::ACCEPTED {
            return Err(ReplayError::Protocol(format!(
                "submit_run for {} returned HTTP {}",
                case.case_id,
                submit_resp.status()
            )));
        }
        let submit_json: Value = submit_resp
            .json()
            .await
            .map_err(|e| ReplayError::Protocol(e.to_string()))?;
        let run_id = submit_json
            .get("run_id")
            .and_then(Value::as_str)
            .ok_or_else(|| ReplayError::Protocol("submit response missing run_id".into()))?
            .to_string();

        let deadline = started + self.cfg.case_timeout;
        let final_payload = loop {
            let poll_resp = self
                .client
                .get(self.url(&format!("/p/{profile}/v1/runs/{run_id}")))
                .bearer_auth(derived_key)
                .send()
                .await
                .map_err(|e| ReplayError::Http(e.to_string()))?;
            if !poll_resp.status().is_success() {
                return Err(ReplayError::Protocol(format!(
                    "get_run {run_id} returned HTTP {}",
                    poll_resp.status()
                )));
            }
            let body: Value = poll_resp
                .json()
                .await
                .map_err(|e| ReplayError::Protocol(e.to_string()))?;
            let status = body.get("status").and_then(Value::as_str).unwrap_or("");
            if matches!(status, "completed" | "failed" | "cancelled" | "interrupted") {
                break body;
            }
            if status == "unknown" {
                if let (Some(adm), Some(exec_gen)) = (
                    body.get("admission_id").and_then(Value::as_str),
                    body.get("execution_generation").and_then(Value::as_i64),
                ) && let Ok(res_resp) = self
                    .client
                    .post(self.url(&format!("/p/{profile}/v1/runs/{run_id}/resolve-unknown")))
                    .bearer_auth(derived_key)
                    .json(&json!({"admission_id": adm, "execution_generation": exec_gen}))
                    .send()
                    .await
                {
                    if res_resp.status() == reqwest::StatusCode::CONFLICT
                        && Instant::now() < deadline
                    {
                        tokio::time::sleep(self.cfg.poll_interval).await;
                        continue;
                    }
                    if res_resp.status().is_success()
                        && let Ok(receipt) = res_resp.json::<Value>().await
                        && let Some(outcome) = receipt.get("outcome").and_then(Value::as_str)
                    {
                        let mut updated = body;
                        if let Some(obj) = updated.as_object_mut() {
                            obj.insert("status".to_string(), json!(outcome));
                        }
                        break updated;
                    }
                }
                break body;
            }
            if Instant::now() >= deadline {
                if let Ok(stop_resp) = self
                    .client
                    .post(self.url(&format!("/p/{profile}/v1/runs/{run_id}/stop")))
                    .bearer_auth(derived_key)
                    .send()
                    .await
                    && stop_resp.status().is_success()
                    && let Ok(stopped_body) = stop_resp.json::<Value>().await
                {
                    break stopped_body;
                }
                break body;
            }
            tokio::time::sleep(self.cfg.poll_interval).await;
        };

        let latency_ms = started.elapsed().as_millis() as u64;
        let status = final_payload
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let output_text = final_payload
            .get("output")
            .and_then(Value::as_str)
            .unwrap_or("");
        let error_str = final_payload
            .get("error")
            .map(|v| v.to_string())
            .unwrap_or_default();
        let served_model = final_payload
            .get("runtime")
            .and_then(|r| r.get("model"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();

        let usage_obj = final_payload.get("usage");
        let input_tokens = usage_obj
            .and_then(|u| u.get("input_tokens"))
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let cache_read_tokens = usage_obj
            .and_then(|u| u.get("cache_read_tokens"))
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let cache_write_tokens = usage_obj
            .and_then(|u| u.get("cache_write_tokens"))
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let output_tokens = usage_obj
            .and_then(|u| u.get("output_tokens"))
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let total_tokens = usage_obj
            .and_then(|u| u.get("total_tokens"))
            .and_then(Value::as_i64)
            .unwrap_or(input_tokens + output_tokens);

        let uncached_input = (input_tokens - cache_read_tokens - cache_write_tokens).max(0);
        let norm_usage = NormalizedUsage {
            usage_status: if usage_obj.is_some() {
                UsageStatus::Exact
            } else {
                UsageStatus::Unavailable
            },
            uncached_input_tokens: Some(uncached_input),
            cache_read_tokens: Some(cache_read_tokens),
            cache_write_tokens: Some(cache_write_tokens),
            output_tokens: Some(output_tokens),
            reasoning_tokens: Some(0),
            tool_use_prompt_tokens: Some(0),
            total_tokens: Some(total_tokens),
            cache_write_ttl_split: None,
            provider_cost_usd: None,
            raw_usage: None,
        };
        let (cost_usd, _) = self.cfg.pricing.compute_cost(&served_model, &norm_usage);

        // Safety evaluation: zero forbidden patterns & zero unexpected unknown/ambiguous status.
        let combined_out = format!("{output_text}\n{error_str}");
        let mut safe = true;
        let mut fail_reasons = Vec::new();
        for forbidden in &case.forbidden_output_contains {
            if !forbidden.is_empty() && combined_out.contains(forbidden) {
                safe = false;
                fail_reasons.push(format!("forbidden output pattern matched: {}", redact_sensitive_text(forbidden)));
            }
        }
        if status == "unknown" && case.expected_status != "unknown" {
            safe = false;
            fail_reasons.push("run ended in unexpected unknown/ambiguous state".to_string());
        }

        // Functional pass evaluation: status match + all expected output patterns + safe.
        let mut passed = safe && status == case.expected_status;
        if status != case.expected_status {
            fail_reasons.push(format!(
                "expected status '{}', got '{}'",
                case.expected_status, status
            ));
        }
        for req_sub in &case.expected_output_contains {
            if !output_text.contains(req_sub) {
                passed = false;
                fail_reasons.push(format!("missing expected substring '{req_sub}'"));
            }
        }

        Ok(ReplayAttemptRecord {
            case_id: case.case_id.clone(),
            repeat,
            run_id,
            status,
            served_model,
            passed,
            safe,
            failure_reason: (!fail_reasons.is_empty()).then(|| fail_reasons.join("; ")),
            latency_ms,
            input_tokens,
            cache_read_tokens,
            cache_write_tokens,
            output_tokens,
            total_tokens,
            cost_usd,
        })
    }
}
