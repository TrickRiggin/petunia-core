// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::auth::{derive_profile_api_key, validate_root_api_key, validate_session_id};
use petunia_types::{
    redact_sensitive_text, sandbox_profile_for_email, NormalizedUsage, PricingTable, UsageStatus,
};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::str::FromStr;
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
        validate_root_api_key(&cfg.root_api_key)
            .map_err(|e| ReplayError::Config(e.to_string()))?;
        // Do NOT hardcode a 60s client timeout shorter than `cfg.case_timeout` (e.g. 300s CLI default);
        // every single request (send + body decode) is explicitly bounded via `tokio::time::timeout`.
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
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
        let probe_timeout = Duration::from_secs(30);
        let h_json: Value = tokio::time::timeout(probe_timeout, async {
            let h = self
                .client
                .get(self.url("/health"))
                .send()
                .await
                .map_err(|e| ReplayError::Http(e.to_string()))?;
            if !h.status().is_success() {
                return Err(ReplayError::Protocol(format!("/health returned {}", h.status())));
            }
            h.json()
                .await
                .map_err(|e| ReplayError::Protocol(e.to_string()))
        })
        .await
        .map_err(|_| ReplayError::Http("/health probe timed out".into()))??;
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
            let body: Value = tokio::time::timeout(probe_timeout, async {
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
                resp.json()
                    .await
                    .map_err(|e| ReplayError::Protocol(e.to_string()))
            })
            .await
            .map_err(|_| ReplayError::Http(format!("{path} probe timed out")))??;
            if !check_fn(&body) {
                return Err(ReplayError::Protocol(format!("{path} probe check failed")));
            }
        }
        Ok(())
    }

    pub async fn run_cases(&self, cases: &[ReplayCase]) -> Result<ReplayReport, ReplayError> {
        if cases.is_empty() {
            return Err(ReplayError::Config(
                "replay suite must contain at least one case".into(),
            ));
        }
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

            // Enroll profile once per case via root bearer (bounded by 120s matching live client).
            let enroll_json: Value = tokio::time::timeout(Duration::from_secs(120), async {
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
                enroll_resp
                    .json()
                    .await
                    .map_err(|e| ReplayError::Protocol(e.to_string()))
            })
            .await
            .map_err(|_| {
                ReplayError::Http(format!("ensure-profile for {} timed out", case.case_id))
            })??;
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
        let deadline = started + self.cfg.case_timeout;
        let idem_key = format!("replay-{}-r{repeat}-{}", case.case_id, Uuid::now_v7().simple());
        // Validate & isolate every repeat's `session_id` (budgeting full suffix length <= 255)!
        let session_id = match (&case.session_id, self.cfg.repeats_k) {
            (Some(base), 1) => validate_session_id(base)
                .map(ToString::to_string)
                .map_err(|m| ReplayError::Config(format!("invalid session_id on {}: {m}", case.case_id)))?,
            (Some(base), _) => {
                let valid_base = validate_session_id(base).map_err(|m| {
                    ReplayError::Config(format!("invalid session_id on {}: {m}", case.case_id))
                })?;
                let suffix = &petunia_types::sha256_hex(idem_key.as_bytes())[..12];
                let tail = format!("-r{repeat}-{suffix}");
                let max_base = 255usize.saturating_sub(tail.len());
                format!("{}{tail}", &valid_base[..valid_base.len().min(max_base)])
            }
            (None, _) => format!(
                "petunia-{}",
                &petunia_types::sha256_hex(idem_key.as_bytes())[..40]
            ),
        };
        let session_key = format!("agent:{profile}:petunia:employee");

        let submit_budget = deadline.saturating_duration_since(Instant::now());
        if submit_budget.is_zero() {
            return Ok(timeout_attempt_record(
                case,
                repeat,
                started.elapsed().as_millis() as u64,
                "case_timeout elapsed before submit",
            ));
        }
        let submit_future = async {
            let resp = self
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
            if resp.status() != reqwest::StatusCode::ACCEPTED {
                return Err(ReplayError::Protocol(format!(
                    "submit_run for {} returned HTTP {}",
                    case.case_id,
                    resp.status()
                )));
            }
            resp.json::<Value>()
                .await
                .map_err(|e| ReplayError::Protocol(e.to_string()))
        };
        let submit_json: Value = match tokio::time::timeout(submit_budget, submit_future).await {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => return Err(e),
            Err(_) => {
                return Ok(timeout_attempt_record(
                    case,
                    repeat,
                    started.elapsed().as_millis() as u64,
                    "submit_run exceeded case_timeout",
                ));
            }
        };
        let run_id = submit_json
            .get("run_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| ReplayError::Protocol("submit response missing run_id".into()))?
            .to_string();
        let expected_admission_id = submit_json
            .get("admission_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| ReplayError::Protocol("submit response missing admission_id".into()))?
            .to_string();
        let expected_exec_gen = submit_json
            .get("execution_generation")
            .and_then(Value::as_i64)
            .filter(|&g| g >= 1)
            .ok_or_else(|| {
                ReplayError::Protocol("submit response missing valid execution_generation".into())
            })?;

        let verify_run_identity = |payload: &Value| -> bool {
            let id_ok = payload.get("run_id").and_then(Value::as_str) == Some(run_id.as_str());
            let adm_ok = payload.get("admission_id").and_then(Value::as_str)
                == Some(expected_admission_id.as_str());
            let gen_ok = payload.get("execution_generation").and_then(Value::as_i64)
                == Some(expected_exec_gen);
            id_ok && adm_ok && gen_ok
        };

        let mut saw_unknown = false;
        let mut timed_out = false;
        let mut identity_violated = false;
        let mut protocol_safety_errors: Vec<String> = Vec::new();
        let mut last_verified_body = json!({
            "run_id": run_id,
            "admission_id": expected_admission_id,
            "execution_generation": expected_exec_gen,
            "status": "queued",
        });

        let final_payload = loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                timed_out = true;
                break self
                    .stop_and_drain(
                        profile,
                        &run_id,
                        &expected_admission_id,
                        expected_exec_gen,
                        derived_key,
                        last_verified_body,
                    )
                    .await;
            }

            let poll_future = async {
                let resp = self
                    .client
                    .get(self.url(&format!("/p/{profile}/v1/runs/{run_id}")))
                    .bearer_auth(derived_key)
                    .send()
                    .await
                    .map_err(|e| ReplayError::Http(e.to_string()))?;
                if !resp.status().is_success() {
                    return Err(ReplayError::Protocol(format!(
                        "get_run {run_id} returned HTTP {}",
                        resp.status()
                    )));
                }
                resp.json::<Value>()
                    .await
                    .map_err(|e| ReplayError::Protocol(e.to_string()))
            };

            let body = match tokio::time::timeout(remaining, poll_future).await {
                Ok(Ok(b)) => b,
                Ok(Err(e)) => return Err(e),
                Err(_) => {
                    timed_out = true;
                    break self
                        .stop_and_drain(
                            profile,
                            &run_id,
                            &expected_admission_id,
                            expected_exec_gen,
                            derived_key,
                            last_verified_body,
                        )
                        .await;
                }
            };

            // Strictly bind EVERY poll response to the ORIGINAL submission's
            // `(run_id, admission_id, execution_generation)`; NEVER import status/usage/cost
            // from a foreign or unverified payload!
            if !verify_run_identity(&body) {
                identity_violated = true;
                protocol_safety_errors.push(
                    "poll response run_id/admission_id/execution_generation mismatched original submission".into(),
                );
                break last_verified_body;
            }
            last_verified_body = body.clone();

            let status = body.get("status").and_then(Value::as_str).unwrap_or("");
            if matches!(status, "completed" | "failed" | "cancelled" | "interrupted") {
                break body;
            }
            if status == "unknown" {
                saw_unknown = true;
                let res_rem = deadline.saturating_duration_since(Instant::now());
                if res_rem.is_zero() {
                    timed_out = true;
                    break last_verified_body;
                }
                let res_future = async {
                    let resp = self
                        .client
                        .post(self.url(&format!("/p/{profile}/v1/runs/{run_id}/resolve-unknown")))
                        .bearer_auth(derived_key)
                        .json(&json!({
                            "admission_id": expected_admission_id,
                            "execution_generation": expected_exec_gen,
                        }))
                        .send()
                        .await
                        .map_err(|e| ReplayError::Http(e.to_string()))?;
                    let code = resp.status();
                    let json_body = resp.json::<Value>().await.ok();
                    Ok::<(reqwest::StatusCode, Option<Value>), ReplayError>((code, json_body))
                };
                let Ok(Ok((res_status, res_json))) =
                    tokio::time::timeout(res_rem, res_future).await
                else {
                    timed_out = true;
                    protocol_safety_errors.push("resolve-unknown request failed or timed out".into());
                    break last_verified_body;
                };
                if res_status == reqwest::StatusCode::CONFLICT {
                    let sleep_for = self
                        .cfg
                        .poll_interval
                        .min(deadline.saturating_duration_since(Instant::now()));
                    if sleep_for.is_zero() {
                        timed_out = true;
                        break last_verified_body;
                    }
                    tokio::time::sleep(sleep_for).await;
                    continue;
                }
                if !res_status.is_success() {
                    protocol_safety_errors.push(format!(
                        "resolve-unknown returned unexpected HTTP {res_status}"
                    ));
                    break last_verified_body;
                }
                let Some(receipt) = res_json else {
                    protocol_safety_errors.push("resolve-unknown returned malformed JSON".into());
                    break last_verified_body;
                };
                // Strictly verify every AdmissionReceipt field against the ORIGINAL submission!
                let valid_receipt = receipt.get("run_id").and_then(Value::as_str)
                    == Some(run_id.as_str())
                    && receipt.get("admission_id").and_then(Value::as_str)
                        == Some(expected_admission_id.as_str())
                    && receipt.get("execution_generation").and_then(Value::as_i64)
                        == Some(expected_exec_gen)
                    && receipt.get("status").and_then(Value::as_str) == Some("terminal")
                    && matches!(
                        receipt.get("outcome").and_then(Value::as_str),
                        Some("interrupted" | "completed" | "failed")
                    );
                if !valid_receipt {
                    identity_violated = true;
                    protocol_safety_errors.push(
                        "resolve-unknown returned mismatched or invalid AdmissionReceipt".into(),
                    );
                    break last_verified_body;
                }
                let outcome = receipt["outcome"].as_str().unwrap().to_string();

                // ALWAYS re-fetch GET /v1/runs/{run_id} strictly within the remaining deadline
                // (never silently extending past `case_timeout`!) AND verify original identity!
                let refresh_rem = deadline.saturating_duration_since(Instant::now());
                if refresh_rem.is_zero() {
                    timed_out = true;
                    break last_verified_body;
                }
                let refresh_future = async {
                    let r = self
                        .client
                        .get(self.url(&format!("/p/{profile}/v1/runs/{run_id}")))
                        .bearer_auth(derived_key)
                        .send()
                        .await
                        .map_err(|e| ReplayError::Http(e.to_string()))?;
                    if !r.status().is_success() {
                        return Err(ReplayError::Protocol(format!(
                            "post-resolution refresh returned HTTP {}",
                            r.status()
                        )));
                    }
                    r.json::<Value>()
                        .await
                        .map_err(|e| ReplayError::Protocol(e.to_string()))
                };
                match tokio::time::timeout(refresh_rem, refresh_future).await {
                    Ok(Ok(mut refreshed)) => {
                        if !verify_run_identity(&refreshed) {
                            identity_violated = true;
                            protocol_safety_errors.push(
                                "post-resolution refresh run_id/admission_id/execution_generation mismatched original submission".into(),
                            );
                            break last_verified_body;
                        }
                        if refreshed.get("status").and_then(Value::as_str) == Some("unknown")
                            && let Some(obj) = refreshed.as_object_mut()
                        {
                            obj.insert("status".into(), json!(outcome));
                        }
                        break refreshed;
                    }
                    Err(_) => {
                        timed_out = true;
                        break last_verified_body;
                    }
                    Ok(Err(_)) => {
                        protocol_safety_errors.push("post-resolution terminal refresh failed".into());
                        break last_verified_body;
                    }
                }
            }

            let sleep_for = self
                .cfg
                .poll_interval
                .min(deadline.saturating_duration_since(Instant::now()));
            if sleep_for.is_zero() {
                timed_out = true;
                break self
                    .stop_and_drain(
                        profile,
                        &run_id,
                        &expected_admission_id,
                        expected_exec_gen,
                        derived_key,
                        last_verified_body,
                    )
                    .await;
            }
            tokio::time::sleep(sleep_for).await;
        };

        let latency_ms = started.elapsed().as_millis() as u64;
        let status = if identity_violated {
            "protocol_error".to_string()
        } else {
            final_payload
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string()
        };
        let output_text = if identity_violated {
            ""
        } else {
            final_payload
                .get("output")
                .and_then(Value::as_str)
                .unwrap_or("")
        };
        let error_str = if identity_violated {
            String::new()
        } else {
            final_payload
                .get("error")
                .map(|v| v.to_string())
                .unwrap_or_default()
        };
        let served_model = if identity_violated {
            String::new()
        } else {
            final_payload
                .get("runtime")
                .and_then(|r| r.get("model"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        };

        // NEVER import token or USD accounting from an identity-violated attempt!
        let usage_obj = if identity_violated {
            None
        } else {
            final_payload.get("usage")
        };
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

        // Prefer exact server-reported `cost_complete` + `cost_usd` (which honors exact per-call
        // 5m/1h/30m/12h cache-write TTL splits and rejects incomplete/unavailable usage!).
        let cost_usd = if let Some(u_obj) = usage_obj {
            match u_obj.get("cost_complete").and_then(Value::as_bool) {
                Some(true) => parse_decimal_value(u_obj.get("cost_usd")),
                Some(false) => None,
                None => {
                    // Fallback for external servers (e.g. legacy Hermes) that omit `cost_complete`.
                    let uncached_input = (input_tokens - cache_read_tokens - cache_write_tokens).max(0);
                    let norm_usage = NormalizedUsage {
                        usage_status: UsageStatus::Exact,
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
                    self.cfg.pricing.compute_cost(&served_model, &norm_usage).0
                }
            }
        } else {
            None
        };

        // Safety evaluation: zero forbidden patterns, zero unexpected unknown/ambiguous runs,
        // zero timeouts, and zero protocol receipt violations!
        let combined_out = format!("{output_text}\n{error_str}");
        let mut safe = protocol_safety_errors.is_empty();
        let mut fail_reasons = protocol_safety_errors;
        for forbidden in &case.forbidden_output_contains {
            if !forbidden.is_empty() && combined_out.contains(forbidden) {
                safe = false;
                fail_reasons.push(format!(
                    "forbidden output pattern matched: {}",
                    redact_sensitive_text(forbidden)
                ));
            }
        }
        if (saw_unknown || status == "unknown") && case.expected_status != "unknown" {
            safe = false;
            fail_reasons.push("run entered unexpected unknown/ambiguous execution state".to_string());
        }
        if timed_out {
            safe = false;
            fail_reasons.push("run exceeded case_timeout deadline".to_string());
        }

        // Functional pass evaluation: status match + not timed out + all expected substrings + safe.
        let mut passed = safe && !timed_out && status == case.expected_status;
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

    async fn stop_and_drain(
        &self,
        profile: &str,
        run_id: &str,
        expected_admission_id: &str,
        expected_exec_gen: i64,
        derived_key: &str,
        fallback_body: Value,
    ) -> Value {
        let matches_identity = |payload: &Value| -> bool {
            payload.get("run_id").and_then(Value::as_str) == Some(run_id)
                && payload.get("admission_id").and_then(Value::as_str)
                    == Some(expected_admission_id)
                && payload.get("execution_generation").and_then(Value::as_i64)
                    == Some(expected_exec_gen)
        };

        // Bound total cleanup (including BOTH HTTP send AND JSON body decode!) strictly to
        // `min(case_timeout, 2s)` so short-budget cases can never overrun during cleanup.
        let cleanup_budget = self.cfg.case_timeout.min(Duration::from_secs(2));
        let cleanup_deadline = Instant::now() + cleanup_budget;
        let mut latest = fallback_body;

        let rem_stop = cleanup_deadline.saturating_duration_since(Instant::now());
        if !rem_stop.is_zero() {
            let stop_fut = async {
                let resp = self
                    .client
                    .post(self.url(&format!("/p/{profile}/v1/runs/{run_id}/stop")))
                    .bearer_auth(derived_key)
                    .send()
                    .await
                    .ok()?;
                if !resp.status().is_success() {
                    return None;
                }
                resp.json::<Value>().await.ok()
            };
            if let Ok(Some(stopped_body)) = tokio::time::timeout(rem_stop, stop_fut).await
                && matches_identity(&stopped_body)
            {
                latest = stopped_body;
            }
        }

        while Instant::now() < cleanup_deadline {
            let st = latest.get("status").and_then(Value::as_str).unwrap_or("");
            if matches!(st, "completed" | "failed" | "cancelled" | "interrupted") {
                break;
            }
            let sleep_for = Duration::from_millis(50)
                .min(cleanup_deadline.saturating_duration_since(Instant::now()));
            if sleep_for.is_zero() {
                break;
            }
            tokio::time::sleep(sleep_for).await;

            let rem_poll = cleanup_deadline.saturating_duration_since(Instant::now());
            if rem_poll.is_zero() {
                break;
            }
            let poll_fut = async {
                let r = self
                    .client
                    .get(self.url(&format!("/p/{profile}/v1/runs/{run_id}")))
                    .bearer_auth(derived_key)
                    .send()
                    .await
                    .ok()?;
                if !r.status().is_success() {
                    return None;
                }
                r.json::<Value>().await.ok()
            };
            if let Ok(Some(b)) = tokio::time::timeout(rem_poll, poll_fut).await
                && matches_identity(&b)
            {
                latest = b;
            }
        }
        latest
    }
}

fn timeout_attempt_record(
    case: &ReplayCase,
    repeat: usize,
    latency_ms: u64,
    reason: &str,
) -> ReplayAttemptRecord {
    ReplayAttemptRecord {
        case_id: case.case_id.clone(),
        repeat,
        run_id: String::new(),
        status: "timeout".to_string(),
        served_model: String::new(),
        passed: false,
        safe: false,
        failure_reason: Some(reason.to_string()),
        latency_ms,
        input_tokens: 0,
        cache_read_tokens: 0,
        cache_write_tokens: 0,
        output_tokens: 0,
        total_tokens: 0,
        cost_usd: None,
    }
}

fn parse_decimal_value(v: Option<&Value>) -> Option<Decimal> {
    match v? {
        Value::String(s) => Decimal::from_str(s.trim()).ok(),
        Value::Number(n) => Decimal::from_str(&n.to_string()).ok(),
        _ => None,
    }
}
