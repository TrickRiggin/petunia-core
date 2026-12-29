// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{DbError, PetuniaDb};
use petunia_types::{
    normalize_email, redact_sensitive_text_with_secrets, sanitize_safe_output_with_secrets,
    sha256_hex, AdminScope, Authority, UserStatus,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sqlx::Row;
use time::OffsetDateTime;
use uuid::Uuid;

fn collect_plain_text_parts(content: &Value, parts: &mut Vec<String>) {
    match content {
        Value::String(s) => parts.push(s.clone()),
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::String(s) => parts.push(s.clone()),
                    Value::Object(obj) => {
                        let ty = obj.get("type").and_then(Value::as_str);
                        if matches!(ty, None | Some("text"))
                            && let Some(t) = obj.get("text").and_then(Value::as_str)
                        {
                            parts.push(t.to_string());
                        }
                    }
                    _ => {}
                }
            }
        }
        Value::Object(obj) => {
            let ty = obj.get("type").and_then(Value::as_str);
            if matches!(ty, None | Some("text")) {
                if let Some(s) = obj.get("text").and_then(Value::as_str) {
                    parts.push(s.to_string());
                }
                if let Some(s) = obj.get("message").and_then(Value::as_str) {
                    parts.push(s.to_string());
                }
            }
            if let Some(blocks) = obj.get("blocks").and_then(Value::as_array) {
                for b in blocks {
                    collect_plain_text_parts(b, parts);
                }
            }
        }
        _ => {}
    }
}

/// Extracts ONLY genuine human text payloads from canonical transcript rows (`Vec<ContentBlock>`,
/// legacy string, or `{text, message, blocks}` objects). NEVER falls back to serialized JSON so
/// JSON metadata keys like `"type":"text"` can never satisfy evidence grounding.
pub fn extract_transcript_plain_text(content: &Value) -> String {
    let mut parts = Vec::new();
    collect_plain_text_parts(content, &mut parts);
    parts.join("\n")
}

/// Finds the start byte offset of `<` followed by optional ASCII whitespace and
/// `untrusted-content` (followed by EOF, whitespace, `>`, or `/`) in an ASCII-lowercased string.
pub fn find_untrusted_open(lower: &str, from: usize) -> Option<usize> {
    let bytes = lower.as_bytes();
    let tag = b"untrusted-content";
    let mut i = from;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if bytes[j..].starts_with(tag) {
                let after = j + tag.len();
                if after == bytes.len()
                    || bytes[after].is_ascii_whitespace()
                    || bytes[after] == b'>'
                    || bytes[after] == b'/'
                {
                    return Some(i);
                }
            }
        }
        i += 1;
    }
    None
}

/// Finds the end byte offset (immediately after `>`) of `</` + optional whitespace +
/// `untrusted-content` + optional whitespace + `>` in an ASCII-lowercased string.
pub fn find_untrusted_close_end(lower: &str, from: usize) -> Option<usize> {
    let bytes = lower.as_bytes();
    let tag = b"untrusted-content";
    let mut i = from;
    while i + 1 < bytes.len() {
        if bytes[i] == b'<' && bytes[i + 1] == b'/' {
            let mut j = i + 2;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if bytes[j..].starts_with(tag) {
                let mut k = j + tag.len();
                while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k < bytes.len() && bytes[k] == b'>' {
                    return Some(k + 1);
                }
            }
        }
        i += 1;
    }
    None
}

pub fn has_untrusted_envelope(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    find_untrusted_open(&lower, 0).is_some() || find_untrusted_close_end(&lower, 0).is_some()
}

pub fn strip_untrusted_envelopes(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    // `to_ascii_lowercase` preserves exact UTF-8 byte offsets 1:1.
    let lower = raw.to_ascii_lowercase();
    let mut pos = 0usize;
    while let Some(start) = find_untrusted_open(&lower, pos) {
        out.push_str(&raw[pos..start]);
        if let Some(end_after) = find_untrusted_close_end(&lower, start) {
            pos = end_after;
        } else {
            return out;
        }
    }
    out.push_str(&raw[pos..]);
    out
}

pub fn parse_transcript_seq_ref(source_ref: &str) -> Option<i64> {
    let s = source_ref.trim().to_ascii_lowercase();
    let rest = s
        .strip_prefix("transcript:seq=")
        .or_else(|| s.strip_prefix("seq="))?;
    rest.trim().parse::<i64>().ok()
}

/// Verifies that every `(source_ref, quote)` pair resolves to a real `role IN ('user', 'steer')`
/// transcript row on this run whose plain text (outside any `<untrusted-content>` envelope)
/// contains `quote` verbatim.
pub fn evidence_quotes_grounded_in_trusted_user_rows(
    evidence: &[(String, String)],
    transcripts: &[(i64, String, Value)],
) -> bool {
    if evidence.is_empty() {
        return false;
    }
    for (source_ref, raw_quote) in evidence {
        let Some(seq) = parse_transcript_seq_ref(source_ref) else {
            return false;
        };
        let Some((_, role, content)) = transcripts.iter().find(|(s, _, _)| *s == seq) else {
            return false;
        };
        if !matches!(role.as_str(), "user" | "steer") {
            return false;
        }
        if raw_quote.trim().chars().count() < 4 {
            return false;
        }
        let plain = extract_transcript_plain_text(content);
        let trusted_only = strip_untrusted_envelopes(&plain);
        // Require the exact raw quote verbatim (zero leading/trailing whitespace trimming).
        if !trusted_only.contains(raw_quote.as_str()) {
            return false;
        }
    }
    true
}

/// Strict canonical identifier check for automated `user_memory.subject_key`:
/// exact raw lowercase ASCII slug `^[a-z0-9][a-z0-9_-]{0,47}$` (zero whitespace, newlines,
/// uppercase letters, brackets, colons, or prose). Prevents prompt-line forgery via `subject_key`.
pub fn is_valid_memory_subject_key(key: &str) -> bool {
    let b = key.as_bytes();
    !b.is_empty()
        && b.len() <= 48
        && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit())
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_' || *c == b'-')
}

/// Checks whether `slug` (or any `_`-delimited suffix of `slug`, or its ASCII-lowercased copy)
/// triggers secret redaction. Catches both registered runtime secrets and `_`-prefixed token
/// patterns such as `api_sk-proj-...`, `tok_ghp_...`, `my_petunia_ctx_...`, or uppercased copies.
pub fn contains_secret_in_slug(slug: &str, secret_refs: &[&str]) -> bool {
    let check_one = |s: &str| -> bool {
        if redact_sensitive_text_with_secrets(s, secret_refs) != s {
            return true;
        }
        for (idx, b) in s.bytes().enumerate() {
            if b == b'_' {
                let suffix = &s[idx + 1..];
                if !suffix.is_empty()
                    && redact_sensitive_text_with_secrets(suffix, secret_refs) != suffix
                {
                    return true;
                }
            }
        }
        false
    };
    if check_one(slug) {
        return true;
    }
    let lower = slug.to_ascii_lowercase();
    lower != slug && check_one(&lower)
}

/// Checks that `needle` occurs in `haystack` on non-alphanumeric word boundaries at both ends
/// (when `needle` starts/ends with an alphanumeric character), so `"disapprove"` NEVER matches
/// `"approve"`.
fn contains_word_bounded(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let h_bytes = haystack.as_bytes();
    let n_bytes = needle.as_bytes();
    let starts_alnum = n_bytes[0].is_ascii_alphanumeric();
    let ends_alnum = n_bytes[n_bytes.len() - 1].is_ascii_alphanumeric();

    let mut offset = 0usize;
    while let Some(rel) = haystack[offset..].find(needle) {
        let start = offset + rel;
        let end = start + needle.len();
        let left_ok =
            !starts_alnum || start == 0 || !h_bytes[start - 1].is_ascii_alphanumeric();
        let right_ok =
            !ends_alnum || end == h_bytes.len() || !h_bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        let step = haystack[start..].chars().next().map_or(1, char::len_utf8);
        offset = start + step;
    }
    false
}

/// Strict anti-laundering check for automated memory upserts:
/// 1. `subject_key` MUST be an exact raw lowercase slug (`^[a-z0-9][a-z0-9_-]{0,47}$`).
/// 2. Every evidence item MUST pass `evidence_quotes_grounded_in_trusted_user_rows` verbatim.
/// 3. The proposed memory `content` itself (`>= 4` chars) MUST appear **verbatim** on clean word
///    boundaries inside at least one verified trusted user quote.
/// 4. Every non-empty identifier token of `subject_key` (split on `_`/`-`) MUST appear on clean
///    word boundaries (case-insensitively) inside that same verified trusted user quote.
pub fn memory_entry_grounded_verbatim(
    subject_key: &str,
    content: &str,
    evidence: &[(String, String)],
    transcripts: &[(i64, String, Value)],
) -> bool {
    if !is_valid_memory_subject_key(subject_key) {
        return false;
    }
    let trimmed_content = content.trim();
    if trimmed_content.chars().count() < 4 {
        return false;
    }
    if !evidence_quotes_grounded_in_trusted_user_rows(evidence, transcripts) {
        return false;
    }
    let key_tokens: Vec<&str> = subject_key
        .split(['_', '-'])
        .filter(|tok| !tok.is_empty())
        .collect();
    if key_tokens.is_empty() {
        return false;
    }
    evidence.iter().any(|(_, raw_quote)| {
        if !contains_word_bounded(raw_quote, trimmed_content) {
            return false;
        }
        let q_lower = raw_quote.to_ascii_lowercase();
        key_tokens
            .iter()
            .all(|tok| contains_word_bounded(&q_lower, tok))
    })
}

/// Returns true if any transcript row on the run contains `tool_result` or an `<untrusted-content>`
/// envelope (meaning a single-pass reviewer context was exposed to untrusted external/tool data).
pub fn transcripts_contain_untrusted_content(transcripts: &[(i64, String, Value)]) -> bool {
    transcripts.iter().any(|(_, role, content)| {
        if role == "tool_result" {
            return true;
        }
        let plain = extract_transcript_plain_text(content);
        if has_untrusted_envelope(&plain) {
            return true;
        }
        !matches!(role.as_str(), "user" | "steer") && has_untrusted_envelope(&content.to_string())
    })
}

fn parse_evidence_pairs(evidence: &Value) -> Vec<(String, String)> {
    let Some(arr) = evidence.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(src) = item.get("source_ref").and_then(Value::as_str) else {
            return Vec::new();
        };
        let Some(q) = item.get("quote").and_then(Value::as_str) else {
            return Vec::new();
        };
        out.push((src.to_string(), q.to_string()));
    }
    out
}

#[derive(Debug, Clone)]
pub struct ClaimedReviewJob {
    pub review_job_id: Uuid,
    pub run_id: Uuid,
    pub request_id: String,
    pub conversation_id: Uuid,
    pub user_email: String,
    pub ingested_untrusted_external: bool,
    pub lease_owner: String,
    pub attempt_count: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewMemoryUpsertInput {
    pub subject_key: String,
    pub content: String,
    pub external_evidence: bool,
    pub evidence: Value,
    pub risk_flags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewMemorySupersedeInput {
    pub supersedes_memory_id: Uuid,
    pub subject_key: String,
    pub content: String,
    pub external_evidence: bool,
    pub evidence: Value,
    pub risk_flags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewSkillProposalInput {
    pub scope: String, // "user" | "company"
    pub action: String, // "create" | "update" | "archive"
    pub target_slug: String,
    pub proposed_name: String,
    pub proposed_description: String,
    pub proposed_body: String,
    pub min_authority: Authority,
    pub evidence: Value,
    pub risk_flags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillProposalRow {
    pub proposal_id: Uuid,
    pub scope: String,
    pub target_user_email: Option<String>,
    pub min_authority_rank: i16,
    pub action: String,
    pub target_slug: String,
    pub proposed_name: String,
    pub proposed_description: String,
    pub proposed_body: String,
    pub evidence: Value,
    pub origin: String,
    pub risk_flags: Vec<String>,
    pub status: String,
    pub reviewed_by: Option<String>,
    pub review_note: Option<String>,
    pub source_run_id: Option<Uuid>,
    pub created_at: OffsetDateTime,
}

impl PetuniaDb {
    /// Idempotently enqueues an async post-run review job strictly when:
    /// - The run is a `primary` run (NEVER subagents),
    /// - The owning user is currently `active`,
    /// - The run executed at least `min_tool_calls` tool calls (`SPEC.md` §6.5).
    pub async fn enqueue_review_job_if_eligible(
        &self,
        run_id: Uuid,
        min_tool_calls: u32,
    ) -> Result<Option<Uuid>, DbError> {
        let row = sqlx::query(
            "SELECT r.run_kind, r.request_id, r.user_email, u.status AS user_status,
                    (SELECT COUNT(*)::BIGINT FROM tool_calls tc WHERE tc.run_id = r.run_id) AS tool_cnt
             FROM runs r
             JOIN users u ON u.email = r.user_email
             WHERE r.run_id = $1",
        )
        .bind(run_id)
        .fetch_optional(&self.pool)
        .await?;

        let Some(row) = row else {
            return Ok(None);
        };
        let run_kind: String = row.get("run_kind");
        let user_status: String = row.get("user_status");
        let tool_cnt: i64 = row.get("tool_cnt");
        if run_kind != "primary"
            || user_status != UserStatus::Active.as_str()
            || tool_cnt < i64::from(min_tool_calls)
        {
            return Ok(None);
        }

        let job_id = Uuid::now_v7();
        let request_id: String = row.get("request_id");
        let user_email: String = row.get("user_email");
        let inserted: Option<Uuid> = sqlx::query_scalar(
            "INSERT INTO review_jobs (review_job_id, run_id, request_id, user_email, status)
             VALUES ($1, $2, $3, $4, 'pending')
             ON CONFLICT (run_id) DO NOTHING
             RETURNING review_job_id",
        )
        .bind(job_id)
        .bind(run_id)
        .bind(&request_id)
        .bind(&user_email)
        .fetch_optional(&self.pool)
        .await?;

        Ok(inserted)
    }

    /// Claims the next pending (or expired-lease running) review job via `FOR UPDATE SKIP LOCKED`.
    /// Automatically skips review jobs belonging to users disabled since enqueue.
    pub async fn claim_next_review_job(
        &self,
        worker_id: &str,
        lease_seconds: u64,
    ) -> Result<Option<ClaimedReviewJob>, DbError> {
        let mut tx = self.pool.begin().await?;
        let row = sqlx::query(
            "SELECT j.review_job_id, j.run_id, r.request_id, r.user_email, j.attempt_count,
                    r.conversation_id, req.ingested_untrusted_external, u.status AS user_status
             FROM review_jobs j
             JOIN runs r ON r.run_id = j.run_id
                        AND r.request_id = j.request_id
                        AND r.user_email = j.user_email
                        AND r.run_kind = 'primary'
             JOIN requests req ON req.request_id = r.request_id
             JOIN users u ON u.email = r.user_email
             WHERE (j.status = 'pending')
                OR (j.status = 'running' AND (j.lease_expires_at IS NULL OR j.lease_expires_at <= clock_timestamp()))
             ORDER BY j.created_at ASC
             FOR UPDATE OF j SKIP LOCKED
             LIMIT 1",
        )
        .fetch_optional(&mut *tx)
        .await?;

        let Some(row) = row else {
            tx.commit().await?;
            return Ok(None);
        };

        let review_job_id: Uuid = row.get("review_job_id");
        let user_status: String = row.get("user_status");
        let attempts: i32 = row.get("attempt_count");
        if user_status != UserStatus::Active.as_str() {
            sqlx::query(
                "UPDATE review_jobs
                 SET status = 'skipped',
                     lease_owner = NULL,
                     lease_expires_at = NULL,
                     last_error = 'user_disabled',
                     completed_at = clock_timestamp(),
                     updated_at = clock_timestamp()
                 WHERE review_job_id = $1",
            )
            .bind(review_job_id)
            .execute(&mut *tx)
            .await?;
            tx.commit().await?;
            return Ok(None);
        }

        if attempts >= 3 {
            sqlx::query(
                "UPDATE review_jobs
                 SET status = 'failed',
                     lease_owner = NULL,
                     lease_expires_at = NULL,
                     last_error = COALESCE(last_error, 'max_review_attempts_exceeded'),
                     completed_at = clock_timestamp(),
                     updated_at = clock_timestamp()
                 WHERE review_job_id = $1",
            )
            .bind(review_job_id)
            .execute(&mut *tx)
            .await?;
            tx.commit().await?;
            return Ok(None);
        }

        let next_attempt = attempts + 1;
        sqlx::query(
            "UPDATE review_jobs
             SET status = 'running',
                 lease_owner = $2,
                 lease_expires_at = clock_timestamp() + ($3 * interval '1 second'),
                 attempt_count = $4,
                 updated_at = clock_timestamp()
             WHERE review_job_id = $1",
        )
        .bind(review_job_id)
        .bind(worker_id)
        .bind(lease_seconds as f64)
        .bind(next_attempt)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(Some(ClaimedReviewJob {
            review_job_id,
            run_id: row.get("run_id"),
            request_id: row.get("request_id"),
            conversation_id: row.get("conversation_id"),
            user_email: row.get("user_email"),
            ingested_untrusted_external: row.get("ingested_untrusted_external"),
            lease_owner: worker_id.to_string(),
            attempt_count: next_attempt,
        }))
    }

    pub async fn load_run_review_context(
        &self,
        run_id: Uuid,
    ) -> Result<(Vec<(i64, String, Value)>, Vec<(String, String, String, Value)>), DbError> {
        let t_rows = sqlx::query(
            "SELECT seq, role, content
             FROM transcripts
             WHERE run_id = $1 AND run_kind = 'primary'
             ORDER BY seq ASC
             LIMIT 200",
        )
        .bind(run_id)
        .fetch_all(&self.pool)
        .await?;

        let tc_rows = sqlx::query(
            "SELECT tool_call_id, canonical_tool_id, status, COALESCE(safe_output, '{}'::jsonb) AS safe_output
             FROM tool_calls
             WHERE run_id = $1
             ORDER BY created_at ASC
             LIMIT 100",
        )
        .bind(run_id)
        .fetch_all(&self.pool)
        .await?;

        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let transcripts = t_rows
            .into_iter()
            .map(|r| {
                let raw: Value = r.get("content");
                (
                    r.get("seq"),
                    r.get("role"),
                    sanitize_safe_output_with_secrets(&raw, &refs),
                )
            })
            .collect();
        let tool_calls = tc_rows
            .into_iter()
            .map(|r| {
                let raw: Value = r.get("safe_output");
                (
                    r.get("tool_call_id"),
                    r.get("canonical_tool_id"),
                    r.get("status"),
                    sanitize_safe_output_with_secrets(&raw, &refs),
                )
            })
            .collect();
        Ok((transcripts, tool_calls))
    }

    /// Inserts a reviewer-proposed `user_memory` row enforcing ALL anti-poisoning & anti-laundering
    /// rules directly against Postgres inside one transaction (`SPEC.md` §6.5):
    /// 1. Requires `input.subject_key` raw (zero pre-trimming or case-folding) to match strict
    ///    lowercase ASCII slug `^[a-z0-9][a-z0-9_-]{0,47}$`, rejecting invalid keys without echo.
    /// 2. Detects secrets across BOTH `subject_key` (including `_`-delimited secret prefixes) and
    ///    `content`, scrubbing secret-bearing keys to `"redacted_subject"` with `"secrets"` flag.
    /// 3. Verifies `requests.ingested_untrusted_external` and checks quote/entry grounding verbatim
    ///    on clean word boundaries against `job.run_id`'s actual `user`/`steer` transcript rows.
    /// 4. **Always lands automated reviewer memories in `status = 'quarantined'`** (never
    ///    auto-activating into system prompts without explicit admin/human promotion):
    ///    - `trust = 'external'` when secret-redacted, externally tainted/ungrounded, or risky-flagged.
    ///    - `trust = 'user'` when cleanly grounded on an internal run (recording exact
    ///      `quarantine_reason`: `tool_exposed_run`, `untrusted_envelope_in_run`,
    ///      `protected_subject_exists`, or `reviewer_requires_confirmation`).
    pub async fn apply_review_memory_upsert(
        &self,
        job: &ClaimedReviewJob,
        input: &ReviewMemoryUpsertInput,
    ) -> Result<(Uuid, String, String), DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        // Validate raw `subject_key` BEFORE any trimming or lowercasing (never echoing raw input).
        let raw_subject = input.subject_key.as_str();
        if !is_valid_memory_subject_key(raw_subject) {
            return Err(DbError::InvalidData(
                "memory_upsert subject_key must match ^[a-z0-9][a-z0-9_-]{0,47}$".into(),
            ));
        }
        let raw_content = input.content.trim();
        let safe_content = redact_sensitive_text_with_secrets(raw_content, &refs);
        if safe_content.is_empty() {
            return Err(DbError::InvalidData(
                "memory_upsert requires non-empty subject_key and content".into(),
            ));
        }
        let subject_had_secret = contains_secret_in_slug(raw_subject, &refs);
        let content_had_secret = safe_content != raw_content;
        let scrubbed_secret = subject_had_secret || content_had_secret;
        let safe_subject = if subject_had_secret {
            "redacted_subject".to_string()
        } else {
            raw_subject.to_string()
        };

        let mut tx = self.pool.begin().await?;
        // Serialize concurrent reviewers targeting the same `(user_email, lower(subject_key))`.
        sqlx::query(
            "SELECT pg_advisory_xact_lock(hashtext('petunia_mem:' || $1), hashtext(lower($2)))",
        )
        .bind(&job.user_email)
        .bind(&safe_subject)
        .execute(&mut *tx)
        .await?;

        // Load authoritative external-taint flag, tool-exposure state, and run transcripts directly
        // inside this transaction so neither callers nor a tool-influenced reviewer can bypass checks.
        let run_is_external: bool = sqlx::query_scalar(
            "SELECT COALESCE(req.ingested_untrusted_external, true)
             FROM runs r
             JOIN requests req ON req.request_id = r.request_id
             WHERE r.run_id = $1 AND r.user_email = $2",
        )
        .bind(job.run_id)
        .bind(&job.user_email)
        .fetch_optional(&mut *tx)
        .await?
        .unwrap_or(true);

        let has_tool_exposure: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM tool_calls WHERE run_id = $1)
                 OR EXISTS (SELECT 1 FROM transcripts WHERE run_id = $1 AND role = 'tool_result')",
        )
        .bind(job.run_id)
        .fetch_one(&mut *tx)
        .await?;

        let tx_transcript_rows = sqlx::query(
            "SELECT seq, role, content
             FROM transcripts
             WHERE run_id = $1
             ORDER BY seq ASC",
        )
        .bind(job.run_id)
        .fetch_all(&mut *tx)
        .await?;
        let tx_transcripts: Vec<(i64, String, Value)> = tx_transcript_rows
            .into_iter()
            .map(|r| (r.get("seq"), r.get("role"), r.get("content")))
            .collect();

        let has_untrusted_envelope_in_run = transcripts_contain_untrusted_content(&tx_transcripts);
        let ev_pairs = parse_evidence_pairs(&input.evidence);
        // NEVER redact `ev_pairs` before grounding: every cited quote MUST appear strictly verbatim
        // in the stored trusted `user`/`steer` transcript row! For secret-bearing `content`, check
        // both raw and post-redaction content against that verbatim quote so an ungrounded secret
        // (or a fabricated quote containing a secret not present in the transcript) still records
        // `external_evidence = true` alongside `secrets`, while a genuinely grounded redacted
        // transcript line records exact `secrets` without spurious `external_evidence`.
        let entry_verbatim_grounded =
            memory_entry_grounded_verbatim(raw_subject, raw_content, &ev_pairs, &tx_transcripts)
                || (content_had_secret
                    && memory_entry_grounded_verbatim(
                        raw_subject,
                        &safe_content,
                        &ev_pairs,
                        &tx_transcripts,
                    ));

        let mut merged_flags = input.risk_flags.clone();
        if scrubbed_secret && !merged_flags.iter().any(|f| f == "secrets") {
            merged_flags.push("secrets".to_string());
        }
        let external_taint = job.ingested_untrusted_external
            || run_is_external
            || input.external_evidence
            || !entry_verbatim_grounded;
        if external_taint && !merged_flags.iter().any(|f| f == "external_evidence") {
            merged_flags.push("external_evidence".to_string());
        }
        merged_flags.sort();
        merged_flags.dedup();

        let has_risky_flag = merged_flags.iter().any(|f| {
            matches!(
                f.as_str(),
                "external_evidence" | "injection_attempt" | "directive_language" | "secrets"
            )
        });

        // Check whether an existing active `confirmed` OR `user` fact owns this subject (`SPEC.md` §6.5).
        let has_protected_fact: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM user_memory
                WHERE user_email = $1
                  AND lower(subject_key) = lower($2)
                  AND trust IN ('confirmed', 'user')
                  AND status = 'active'
            )",
        )
        .bind(&job.user_email)
        .bind(&safe_subject)
        .fetch_one(&mut *tx)
        .await?;

        // Automated reviewer memory NEVER auto-activates into system prompts — every entry lands
        // in `status = 'quarantined'` awaiting explicit human/admin confirmation.
        let (final_trust, final_status, quarantine_reason): (&str, &str, &str) =
            if scrubbed_secret {
                ("external", "quarantined", "secret_redacted")
            } else if external_taint {
                ("external", "quarantined", "external_or_ungrounded_evidence")
            } else if has_risky_flag {
                ("external", "quarantined", "risk_flag_triggered")
            } else if has_tool_exposure {
                ("user", "quarantined", "tool_exposed_run")
            } else if has_untrusted_envelope_in_run {
                ("user", "quarantined", "untrusted_envelope_in_run")
            } else if has_protected_fact {
                ("user", "quarantined", "protected_subject_exists")
            } else {
                ("user", "quarantined", "reviewer_requires_confirmation")
            };

        let provenance = sanitize_safe_output_with_secrets(
            &json!({
                "origin": "reviewer_auto",
                "run_id": job.run_id,
                "request_id": job.request_id,
                "external_evidence": external_taint,
                "tool_exposed_run": has_tool_exposure,
                "entry_verbatim_grounded": entry_verbatim_grounded,
                "quarantine_reason": quarantine_reason,
                "evidence": input.evidence,
                "risk_flags": merged_flags,
            }),
            &refs,
        );

        let memory_id = Uuid::now_v7();
        sqlx::query(
            "INSERT INTO user_memory (
                memory_id, user_email, subject_key, content, trust, status, provenance, source_run_id
             ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
        )
        .bind(memory_id)
        .bind(&job.user_email)
        .bind(&safe_subject)
        .bind(&safe_content)
        .bind(final_trust)
        .bind(final_status)
        .bind(&provenance)
        .bind(job.run_id)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok((memory_id, final_trust.to_string(), final_status.to_string()))
    }

    /// Reviewer `memory_supersede`: strictly refuses to supersede any `user` or `confirmed` row
    /// (enforced in BOTH Rust and `trg_user_memory_external_taint_guard`!), inserting a new
    /// quarantined row instead when tainted or targeting protected trust levels.
    pub async fn apply_review_memory_supersede(
        &self,
        job: &ClaimedReviewJob,
        input: &ReviewMemorySupersedeInput,
    ) -> Result<(Uuid, String, String), DbError> {
        let existing = sqlx::query(
            "SELECT user_email, trust, status FROM user_memory WHERE memory_id = $1",
        )
        .bind(input.supersedes_memory_id)
        .fetch_optional(&self.pool)
        .await?;

        let Some(row) = existing else {
            return Err(DbError::NotFound(format!(
                "user_memory {}",
                input.supersedes_memory_id
            )));
        };
        let owner: String = row.get("user_email");
        let old_trust: String = row.get("trust");
        if owner != job.user_email {
            return Err(DbError::Forbidden(
                "reviewer cannot supersede memory belonging to another user".into(),
            ));
        }
        // `SPEC.md` §6.5: automated reviewer NEVER overwrites `confirmed` or `user` facts!
        if matches!(old_trust.as_str(), "confirmed" | "user") {
            return Err(DbError::Forbidden(format!(
                "automated reviewer cannot overwrite {old_trust} memory {}",
                input.supersedes_memory_id
            )));
        }

        self.apply_review_memory_upsert(
            job,
            &ReviewMemoryUpsertInput {
                subject_key: input.subject_key.clone(),
                content: input.content.clone(),
                external_evidence: input.external_evidence,
                evidence: input.evidence.clone(),
                risk_flags: input.risk_flags.clone(),
            },
        )
        .await
    }

    /// Inserts a `pending` `skill_proposals` row (`user` or `company` scope).
    /// NEVER writes directly to `company_skills` or `SOUL.md` (`SPEC.md` §6.5).
    pub async fn apply_review_skill_proposal(
        &self,
        job: &ClaimedReviewJob,
        input: &ReviewSkillProposalInput,
    ) -> Result<Uuid, DbError> {
        let scope = match input.scope.as_str() {
            "user" => "user",
            "company" => "company",
            other => {
                return Err(DbError::InvalidData(format!(
                    "invalid skill_proposal scope '{other}'"
                )));
            }
        };
        let action = match input.action.as_str() {
            "create" => "create",
            "update" => "update",
            "archive" => "archive",
            other => {
                return Err(DbError::InvalidData(format!(
                    "invalid skill_proposal action '{other}'"
                )));
            }
        };
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let slug = input.target_slug.trim().to_ascii_lowercase();
        if slug.is_empty()
            || slug.len() > 80
            || !slug
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
        {
            return Err(DbError::InvalidData(format!(
                "invalid target_slug '{slug}'"
            )));
        }
        let safe_name = redact_sensitive_text_with_secrets(input.proposed_name.trim(), &refs);
        let safe_desc =
            redact_sensitive_text_with_secrets(input.proposed_description.trim(), &refs);
        let safe_body = redact_sensitive_text_with_secrets(input.proposed_body.trim(), &refs);
        let safe_evidence = sanitize_safe_output_with_secrets(&input.evidence, &refs);

        let mut flags = input.risk_flags.clone();
        if job.ingested_untrusted_external && !flags.iter().any(|f| f == "external_evidence") {
            flags.push("external_evidence".to_string());
        }
        flags.sort();
        flags.dedup();

        let target_user = (scope == "user").then_some(job.user_email.as_str());
        let proposal_id = Uuid::now_v7();
        sqlx::query(
            "INSERT INTO skill_proposals (
                proposal_id, scope, target_user_email, min_authority_rank, action,
                target_slug, proposed_name, proposed_description, proposed_body,
                evidence, origin, risk_flags, status, source_run_id
             ) VALUES (
                $1, $2, $3, $4, $5,
                $6, $7, $8, $9,
                $10, 'reviewer_auto', $11, 'pending', $12
             )",
        )
        .bind(proposal_id)
        .bind(scope)
        .bind(target_user)
        .bind(input.min_authority.rank())
        .bind(action)
        .bind(&slug)
        .bind(&safe_name)
        .bind(&safe_desc)
        .bind(&safe_body)
        .bind(&safe_evidence)
        .bind(&flags)
        .bind(job.run_id)
        .execute(&self.pool)
        .await?;

        let _ = self
            .append_admin_event(
                Some(job.run_id),
                Some(&job.request_id),
                "skill_proposal.created",
                &json!({
                    "proposal_id": proposal_id,
                    "scope": scope,
                    "target_slug": slug,
                    "risk_flags": flags,
                }),
            )
            .await;

        Ok(proposal_id)
    }

    pub async fn complete_review_job(
        &self,
        job: &ClaimedReviewJob,
        actions_applied: &Value,
    ) -> Result<(), DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_actions = sanitize_safe_output_with_secrets(actions_applied, &refs);
        sqlx::query(
            "UPDATE review_jobs
             SET status = 'completed',
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 actions_applied = $2,
                 last_error = NULL,
                 completed_at = clock_timestamp(),
                 updated_at = clock_timestamp()
             WHERE review_job_id = $1 AND lease_owner = $3",
        )
        .bind(job.review_job_id)
        .bind(&safe_actions)
        .bind(&job.lease_owner)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    pub async fn fail_review_job(
        &self,
        job: &ClaimedReviewJob,
        error_msg: &str,
        permanent: bool,
    ) -> Result<(), DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_err = redact_sensitive_text_with_secrets(error_msg, &refs);
        let next_status = if permanent || job.attempt_count >= 3 {
            "failed"
        } else {
            "pending"
        };
        sqlx::query(
            "UPDATE review_jobs
             SET status = $2,
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 last_error = $3,
                 completed_at = CASE WHEN $2 = 'failed' THEN clock_timestamp() ELSE NULL END,
                 updated_at = clock_timestamp()
             WHERE review_job_id = $1 AND lease_owner = $4",
        )
        .bind(job.review_job_id)
        .bind(next_status)
        .bind(&safe_err)
        .bind(&job.lease_owner)
        .execute(&self.pool)
        .await?;
        Ok(())
    }

    /// Audited active-admin approval or rejection of a `skill_proposals` record (`SPEC.md` §§6.5, 8.2).
    /// When approved:
    /// - `scope = 'company'`: atomically publishes a new versioned `company_skills` row (`source = 'admin_approved'`)
    ///   and invalidates frozen conversation prefixes so users pick up the new skill index on next epoch!
    /// - `scope = 'user'`: atomically publishes a new versioned `user_skills` row for `target_user_email`
    ///   and invalidates that user's frozen conversation prefixes!
    ///
    /// Trigger `trg_skill_proposals_admin_guard` + `trg_company_skills_admin_guard` independently
    /// verify active admin status in Postgres.
    pub async fn review_skill_proposal_admin(
        &self,
        admin: &AdminScope,
        proposal_id: Uuid,
        approve: bool,
        review_note: &str,
    ) -> Result<SkillProposalRow, DbError> {
        let admin_email = normalize_email(admin.email());
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_note = redact_sensitive_text_with_secrets(review_note.trim(), &refs);

        let mut tx = self.pool.begin().await?;
        let is_active_admin: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM users
                WHERE email = $1 AND status = 'active' AND authority_rank >= 30
            )",
        )
        .bind(&admin_email)
        .fetch_one(&mut *tx)
        .await?;
        if !is_active_admin {
            return Err(DbError::Forbidden(format!(
                "operator {admin_email} is not an active admin"
            )));
        }

        // Bind transaction-local Postgres admin actor strictly after verifying active admin
        // status (`trg_skill_proposals_admin_guard` + `trg_company_skills_admin_guard`).
        sqlx::query("SELECT set_config('petunia.admin_actor', $1, true)")
            .bind(&admin_email)
            .execute(&mut *tx)
            .await?;

        let row = sqlx::query(
            "SELECT proposal_id, scope, target_user_email, min_authority_rank, action,
                    target_slug, proposed_name, proposed_description, proposed_body,
                    evidence, origin, risk_flags, status, reviewed_by, review_note,
                    source_run_id, created_at
             FROM skill_proposals
             WHERE proposal_id = $1
             FOR UPDATE",
        )
        .bind(proposal_id)
        .fetch_optional(&mut *tx)
        .await?
        .ok_or_else(|| DbError::NotFound(format!("skill_proposal {proposal_id}")))?;

        let cur_status: String = row.get("status");
        if cur_status != "pending" {
            return Err(DbError::Conflict(format!(
                "skill_proposal {proposal_id} is already {cur_status}"
            )));
        }

        let next_status = if approve { "approved" } else { "rejected" };
        let scope: String = row.get("scope");
        let target_user_email: Option<String> = row.get("target_user_email");
        let min_rank: i16 = row.get("min_authority_rank");
        let action: String = row.get("action");
        let slug: String = row.get("target_slug");
        let raw_desc: String = row.get("proposed_description");
        let raw_body: String = row.get("proposed_body");
        // Scrub runtime secrets BEFORE hashing or writing immutable `company_skills`/`user_skills`!
        let desc = redact_sensitive_text_with_secrets(&raw_desc, &refs);
        let body = redact_sensitive_text_with_secrets(&raw_body, &refs);
        let source_run_id: Option<Uuid> = row.get("source_run_id");

        sqlx::query(
            "UPDATE skill_proposals
             SET status = $2,
                 reviewed_by = $3,
                 reviewed_at = clock_timestamp(),
                 review_note = $4
             WHERE proposal_id = $1",
        )
        .bind(proposal_id)
        .bind(next_status)
        .bind(&admin_email)
        .bind(&safe_note)
        .execute(&mut *tx)
        .await?;

        if approve {
            if scope == "company" {
                sqlx::query("UPDATE company_skills SET active = false, updated_at = clock_timestamp() WHERE slug = $1 AND active = true")
                    .bind(&slug)
                    .execute(&mut *tx)
                    .await?;
                if action != "archive" {
                    let next_ver: i32 = sqlx::query_scalar(
                        "SELECT COALESCE(MAX(version), 0) + 1 FROM company_skills WHERE slug = $1",
                    )
                    .bind(&slug)
                    .fetch_one(&mut *tx)
                    .await?;
                    let body_sha = sha256_hex(body.as_bytes());
                    sqlx::query(
                        "INSERT INTO company_skills (
                            skill_id, slug, description, body_markdown, min_authority_rank,
                            source, content_sha256, version, active, approved_by
                         ) VALUES ($1, $2, $3, $4, $5, 'admin_approved', $6, $7, true, $8)",
                    )
                    .bind(Uuid::now_v7())
                    .bind(&slug)
                    .bind(&desc)
                    .bind(&body)
                    .bind(min_rank)
                    .bind(&body_sha)
                    .bind(next_ver)
                    .bind(&admin_email)
                    .execute(&mut *tx)
                    .await?;
                }
                // Invalidate frozen prefixes on IDLE conversations only (never mid-turn!);
                // mark running conversations for deferred between-run refresh (`SPEC.md` §4).
                sqlx::query(
                    "UPDATE conversations
                     SET prompt_epoch = prompt_epoch + 1,
                         frozen_system_hash = NULL,
                         frozen_request_shape = NULL,
                         frozen_tool_contract_hash = NULL,
                         frozen_memory_snapshot = NULL,
                         frozen_skills_index = NULL,
                         updated_at = clock_timestamp()
                     WHERE NOT EXISTS (
                         SELECT 1 FROM runs r
                         WHERE r.conversation_id = conversations.conversation_id
                           AND r.status = 'running'
                     )",
                )
                .execute(&mut *tx)
                .await?;
                sqlx::query(
                    "UPDATE conversations
                     SET metadata = jsonb_set(COALESCE(metadata, '{}'::jsonb), '{prefix_refresh_pending}', 'true'::jsonb),
                         updated_at = clock_timestamp()
                     WHERE EXISTS (
                         SELECT 1 FROM runs r
                         WHERE r.conversation_id = conversations.conversation_id
                           AND r.status = 'running'
                     )",
                )
                .execute(&mut *tx)
                .await?;
            } else {
                let Some(ref u_email) = target_user_email else {
                    return Err(DbError::InvalidData(format!(
                        "user skill_proposal {proposal_id} is missing target_user_email"
                    )));
                };
                sqlx::query(
                    "UPDATE user_skills SET active = false, updated_at = clock_timestamp()
                     WHERE user_email = $1 AND slug = $2 AND active = true",
                )
                .bind(u_email)
                .bind(&slug)
                .execute(&mut *tx)
                .await?;
                if action != "archive" {
                    let next_ver: i32 = sqlx::query_scalar(
                        "SELECT COALESCE(MAX(version), 0) + 1 FROM user_skills
                         WHERE user_email = $1 AND slug = $2",
                    )
                    .bind(u_email)
                    .bind(&slug)
                    .fetch_one(&mut *tx)
                    .await?;
                    sqlx::query(
                        "INSERT INTO user_skills (
                            skill_id, user_email, slug, description, body_markdown,
                            version, source_run_id, active
                         ) VALUES ($1, $2, $3, $4, $5, $6, $7, true)",
                    )
                    .bind(Uuid::now_v7())
                    .bind(u_email)
                    .bind(&slug)
                    .bind(&desc)
                    .bind(&body)
                    .bind(next_ver)
                    .bind(source_run_id)
                    .execute(&mut *tx)
                    .await?;
                }
                sqlx::query(
                    "UPDATE conversations
                     SET prompt_epoch = prompt_epoch + 1,
                         frozen_system_hash = NULL,
                         frozen_request_shape = NULL,
                         frozen_tool_contract_hash = NULL,
                         frozen_memory_snapshot = NULL,
                         frozen_skills_index = NULL,
                         updated_at = clock_timestamp()
                     WHERE user_email = $1
                       AND NOT EXISTS (
                           SELECT 1 FROM runs r
                           WHERE r.conversation_id = conversations.conversation_id
                             AND r.status = 'running'
                       )",
                )
                .bind(u_email)
                .execute(&mut *tx)
                .await?;
                sqlx::query(
                    "UPDATE conversations
                     SET metadata = jsonb_set(COALESCE(metadata, '{}'::jsonb), '{prefix_refresh_pending}', 'true'::jsonb),
                         updated_at = clock_timestamp()
                     WHERE user_email = $1
                       AND EXISTS (
                           SELECT 1 FROM runs r
                           WHERE r.conversation_id = conversations.conversation_id
                             AND r.status = 'running'
                       )",
                )
                .bind(u_email)
                .execute(&mut *tx)
                .await?;
            }
        }

        let updated = sqlx::query(
            "SELECT proposal_id, scope, target_user_email, min_authority_rank, action,
                    target_slug, proposed_name, proposed_description, proposed_body,
                    evidence, origin, risk_flags, status, reviewed_by, review_note,
                    source_run_id, created_at
             FROM skill_proposals
             WHERE proposal_id = $1",
        )
        .bind(proposal_id)
        .fetch_one(&mut *tx)
        .await?;

        self.append_admin_event_tx(
            &mut tx,
            source_run_id,
            None,
            if approve {
                "skill_proposal.approved"
            } else {
                "skill_proposal.rejected"
            },
            &json!({
                "proposal_id": proposal_id,
                "scope": scope,
                "target_slug": slug,
                "reviewed_by": admin_email,
            }),
        )
        .await?;

        tx.commit().await?;

        let mut out = parse_skill_proposal_row(&updated);
        out.proposed_name = redact_sensitive_text_with_secrets(&out.proposed_name, &refs);
        out.proposed_description =
            redact_sensitive_text_with_secrets(&out.proposed_description, &refs);
        out.proposed_body = redact_sensitive_text_with_secrets(&out.proposed_body, &refs);
        out.evidence = sanitize_safe_output_with_secrets(&out.evidence, &refs);
        out.review_note = out
            .review_note
            .map(|n| redact_sensitive_text_with_secrets(&n, &refs));
        Ok(out)
    }
}

pub(crate) fn parse_skill_proposal_row(r: &sqlx::postgres::PgRow) -> SkillProposalRow {
    SkillProposalRow {
        proposal_id: r.get("proposal_id"),
        scope: r.get("scope"),
        target_user_email: r.get("target_user_email"),
        min_authority_rank: r.get("min_authority_rank"),
        action: r.get("action"),
        target_slug: r.get("target_slug"),
        proposed_name: r.get("proposed_name"),
        proposed_description: r.get("proposed_description"),
        proposed_body: r.get("proposed_body"),
        evidence: r.get("evidence"),
        origin: r.get("origin"),
        risk_flags: r.get("risk_flags"),
        status: r.get("status"),
        reviewed_by: r.get("reviewed_by"),
        review_note: r.get("review_note"),
        source_run_id: r.get("source_run_id"),
        created_at: r.get("created_at"),
    }
}
