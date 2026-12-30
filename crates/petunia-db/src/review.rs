// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{DbError, PetuniaDb};
use petunia_types::{
    contains_redaction_marker, normalize_email, redact_sensitive_text_with_secrets,
    sanitize_safe_output_with_secrets, sha256_hex, AdminScope, Authority, UserStatus,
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
/// Finds `(open_start, open_end)` for `<` + optional whitespace + `untrusted-content` + ... + `>`
/// in an ASCII-lowercased string. If the opening tag is unclosed (missing `>`), returns
/// `(open_start, lower.len())` so callers fail closed and treat the remainder as untrusted.
pub fn find_untrusted_open(lower: &str, from: usize) -> Option<usize> {
    find_untrusted_open_span(lower, from).map(|(start, _)| start)
}

fn find_untrusted_open_span(lower: &str, from: usize) -> Option<(usize, usize)> {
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
                    let mut k = after;
                    while k < bytes.len() && bytes[k] != b'>' {
                        k += 1;
                    }
                    let end = if k < bytes.len() { k + 1 } else { bytes.len() };
                    return Some((i, end));
                }
            }
        }
        i += 1;
    }
    None
}

/// Finds `(close_start, close_end)` for `</` + optional whitespace + `untrusted-content` +
/// optional whitespace + `>` in an ASCII-lowercased string.
pub fn find_untrusted_close_end(lower: &str, from: usize) -> Option<usize> {
    find_untrusted_close_span(lower, from).map(|(_, end)| end)
}

fn find_untrusted_close_span(lower: &str, from: usize) -> Option<(usize, usize)> {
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
                    return Some((i, k + 1));
                }
            }
        }
        i += 1;
    }
    None
}

/// Finds the next `<untrusted-content...>` opening tag (`is_open = true`) or
/// `</untrusted-content>` closing tag (`is_open = false`) in a single O(n) pass over an
/// ASCII-lowercased string. An unclosed opening tag returns `end = lower.len()` so callers fail
/// closed and treat the remainder as untrusted.
fn find_next_untrusted_tag(lower: &str, from: usize) -> Option<(bool, usize, usize)> {
    let bytes = lower.as_bytes();
    let tag = b"untrusted-content";
    let mut i = from;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'/' {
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
                        return Some((false, i, k + 1));
                    }
                }
            } else {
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
                        let mut k = after;
                        while k < bytes.len() && bytes[k] != b'>' {
                            k += 1;
                        }
                        let end = if k < bytes.len() { k + 1 } else { bytes.len() };
                        return Some((true, i, end));
                    }
                }
            }
        }
        i += 1;
    }
    None
}

/// Extracts all non-empty trusted text spans strictly outside `<untrusted-content>...</untrusted-content>`
/// envelopes, tracking nesting depth so inner closing tags NEVER expose remaining outer-envelope
/// content, and failing closed on any unclosed envelope. Spans are returned separately (never
/// concatenated) so text on opposite sides of an envelope can never be bridged.
pub fn extract_trusted_spans(raw: &str) -> Vec<String> {
    let mut spans = Vec::new();
    // `to_ascii_lowercase` preserves exact UTF-8 byte offsets 1:1.
    let lower = raw.to_ascii_lowercase();
    let mut pos = 0usize;
    let mut depth = 0usize;
    let mut trusted_start = 0usize;

    while let Some((is_open, start, end)) = find_next_untrusted_tag(&lower, pos) {
        if is_open {
            if depth == 0 && start > trusted_start {
                spans.push(raw[trusted_start..start].to_string());
            }
            depth += 1;
            pos = end;
            if end == raw.len() {
                // Unclosed `<untrusted-content` opening tag -> fail closed!
                return spans;
            }
        } else {
            if depth > 0 {
                depth -= 1;
                if depth == 0 {
                    trusted_start = end;
                }
            } else {
                // Stray closing tag at depth 0: split trusted span cleanly.
                if start > trusted_start {
                    spans.push(raw[trusted_start..start].to_string());
                }
                trusted_start = end;
            }
            pos = end;
        }
    }

    if depth == 0 && trusted_start < raw.len() {
        spans.push(raw[trusted_start..].to_string());
    }
    spans
}

pub fn parse_transcript_seq_ref(source_ref: &str) -> Option<i64> {
    let s = source_ref.trim().to_ascii_lowercase();
    let rest = s
        .strip_prefix("transcript:seq=")
        .or_else(|| s.strip_prefix("seq="))?;
    rest.trim().parse::<i64>().ok()
}

fn normalize_ws_lower(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn normalize_statement(raw: &str) -> String {
    let collapsed = normalize_ws_lower(raw);
    let trimmed = collapsed.trim_end_matches(['.', '!', ';']).trim();
    if let Some(stem) = trimmed.strip_suffix('?') {
        format!("{}?", stem.trim_end())
    } else {
        trimmed.to_string()
    }
}

fn steer_row_owned_by_user(meta: Option<&Value>, user_email: &str) -> bool {
    meta.is_some_and(|m| {
        m.get("sender_is_owner").and_then(Value::as_bool) == Some(true)
            && m.get("sender_email")
                .and_then(Value::as_str)
                .is_some_and(|s| s.eq_ignore_ascii_case(user_email))
    })
}

fn is_closing_delim(c: char) -> bool {
    matches!(
        c,
        '"' | '\'' | '\u{201D}' | '\u{2019}' | ')' | ']' | '}' | '*' | '_' | '`'
    )
}

/// Returns `true` when `s` terminates in a question mark (including `?!`, `!?`, `?).`, `?”`,
/// or Markdown-wrapped `*really?*`).
fn statement_ends_with_question(s: &str) -> bool {
    s.trim_end()
        .chars()
        .rev()
        .take_while(|&c| matches!(c, '?' | '!' | '.') || is_closing_delim(c))
        .any(|c| c == '?')
}

/// Checks that `needle` occurs in `haystack` on non-alphanumeric word boundaries at both ends
/// (when `needle` starts/ends with an alphanumeric character), so `"disapprove"` never matches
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
        let left_ok = !starts_alnum || start == 0 || !h_bytes[start - 1].is_ascii_alphanumeric();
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

fn starts_with_phrase_wb(lower: &str, phrase: &str) -> bool {
    lower.strip_prefix(phrase).is_some_and(|rest| {
        rest.chars()
            .next()
            .is_none_or(|c| !c.is_ascii_alphanumeric())
    })
}

fn is_known_abbreviation(token: &str) -> bool {
    let cleaned = token
        .trim_start_matches(['(', '[', '"', '\'', '\u{201C}', '\u{2018}'])
        .to_ascii_lowercase();
    matches!(
        cleaned.as_str(),
        "inc"
            | "ltd"
            | "llc"
            | "corp"
            | "co"
            | "bros"
            | "a.m"
            | "p.m"
            | "e.g"
            | "i.e"
            | "etc"
            | "vs"
            | "mr"
            | "mrs"
            | "ms"
            | "dr"
            | "jr"
            | "sr"
            | "st"
            | "no"
            | "u.s"
            | "u.k"
    )
}

fn is_timezone_or_unit_continuation(word: &str) -> bool {
    matches!(
        word.to_ascii_lowercase().as_str(),
        "pacific"
            | "eastern"
            | "central"
            | "mountain"
            | "utc"
            | "gmt"
            | "pst"
            | "pdt"
            | "est"
            | "edt"
            | "cst"
            | "cdt"
            | "mst"
            | "mdt"
            | "local"
            | "sharp"
    )
}

/// Preserves unfinished negations/conditionals across a blank line so
/// `"Do not under any circumstances\n\ninclude labor costs."` never splits into an affirmative
/// statement.
fn is_unfinished_before_blank_line(chunk: &str) -> bool {
    let trimmed = chunk.trim_end();
    let last_token = trimmed
        .rsplit_once(char::is_whitespace)
        .map_or(trimmed, |(_, w)| w);
    let last_word = last_token
        .trim_matches(|c: char| !c.is_alphabetic() && c != '\'' && c != '\u{2019}')
        .to_ascii_lowercase();
    matches!(
        last_word.as_str(),
        "not"
            | "never"
            | "no"
            | "don't"
            | "don\u{2019}t"
            | "do"
            | "does"
            | "did"
            | "cannot"
            | "can't"
            | "can\u{2019}t"
            | "won't"
            | "won\u{2019}t"
            | "will"
            | "would"
            | "should"
            | "must"
            | "circumstances"
            | "unless"
            | "until"
            | "only"
            | "if"
            | "before"
            | "after"
            | "except"
            | "without"
            | "provided"
    )
}

/// Recognizes bare dependent conditional fragments (`Only after I approve.`, `Unless I confirm.`,
/// `(Only after I approve.)`, `But only once I approve.`) so they stay attached to the sentence
/// they restrict rather than letting the unrestricted prefix activate standalone.
fn starts_with_dependent_conditional_fragment(s: &str) -> bool {
    let collapsed = normalize_ws_lower(s);
    let mut trimmed = collapsed
        .trim_start_matches(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    '(' | '[' | '"' | '\'' | '\u{201C}' | '\u{2018}' | '-' | '\u{2014}' | ';' | ','
                )
        })
        .trim_start();
    if let Some(after_but) = trimmed.strip_prefix("but ") {
        trimmed = after_but.trim_start();
    }
    [
        "only if",
        "only when",
        "only after",
        "only once",
        "only approved",
        "unless",
        "until",
        "not until",
        "except",
        "provided that",
    ]
    .iter()
    .any(|p| starts_with_phrase_wb(trimmed, p))
}

/// Finds the byte position of the next clause-ending terminator starting at `from` and whether
/// that terminator is a question mark (`?`). Reused monotonically across abbreviation hits in
/// `extract_raw_statement_spans` so every byte is scanned at most once (strictly O(n)).
fn find_next_clause_terminator(text: &str, from: usize) -> (usize, bool) {
    let after = &text[from..];
    let mut prev_nl = false;
    for (idx, ch) in after.char_indices() {
        if ch == '\n' {
            if prev_nl {
                return (from + idx, false);
            }
            prev_nl = true;
            continue;
        }
        if !ch.is_whitespace() {
            prev_nl = false;
        }
        match ch {
            '?' => return (from + idx, true),
            '!' | ';' => return (from + idx, false),
            '.' => {
                let next_ch = after[idx + ch.len_utf8()..].chars().next();
                if next_ch.is_none_or(|n| n.is_whitespace() || is_closing_delim(n)) {
                    let word = after[..idx].split_whitespace().next_back().unwrap_or("");
                    if !is_known_abbreviation(word) {
                        return (from + idx, false);
                    }
                }
            }
            _ => {}
        }
    }
    (text.len(), false)
}

fn trim_byte_span(s: &str, start: usize, end: usize) -> Option<(usize, usize)> {
    let slice = &s[start..end];
    let lead = slice.len() - slice.trim_start().len();
    let trimmed = slice.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some((start + lead, start + lead + trimmed.len()))
    }
}

/// Splits a trusted span into `(start_byte, end_byte)` complete-statement spans in O(n) time,
/// preserving exact original casing and internal whitespace.
fn extract_raw_statement_spans(trusted_text: &str) -> Vec<(usize, usize)> {
    let mut raw_spans: Vec<(usize, usize)> = Vec::new();
    let mut stmt_start: Option<usize> = None;
    let mut cached_next_term: Option<(usize, bool)> = None;
    let mut iter = trusted_text.char_indices().peekable();

    while let Some((idx, ch)) = iter.next() {
        if stmt_start.is_none() {
            if ch.is_whitespace() {
                continue;
            }
            stmt_start = Some(idx);
        }

        if ch == '\n' {
            // Check for blank line (`\n[ \t\r]*\n`) or bullet start (`- `, `* `, `• `).
            let mut look = idx + 1;
            while let Some(c) = trusted_text[look..].chars().next() {
                if c == ' ' || c == '\t' || c == '\r' {
                    look += c.len_utf8();
                } else {
                    break;
                }
            }
            let next_ch = trusted_text[look..].chars().next();
            let is_blank_line = next_ch == Some('\n');
            let is_bullet = matches!(next_ch, Some('\u{2022}'))
                || (matches!(next_ch, Some('-') | Some('*'))
                    && trusted_text[look + 1..]
                        .chars()
                        .next()
                        .is_some_and(|c| c == ' ' || c == '\t'));
            if let Some(s) = stmt_start
                && (is_bullet
                    || (is_blank_line && !is_unfinished_before_blank_line(&trusted_text[s..idx])))
            {
                if let Some(sp) = trim_byte_span(trusted_text, s, idx) {
                    raw_spans.push(sp);
                }
                stmt_start = None;
            }
            if is_blank_line {
                // Skip all remaining blank lines in this contiguous run in O(run_len) total time.
                while let Some(&(_, next_c)) = iter.peek() {
                    if matches!(next_c, '\n' | '\r' | ' ' | '\t') {
                        iter.next();
                    } else {
                        break;
                    }
                }
            }
            continue;
        }

        if matches!(ch, '.' | '!' | '?' | ';') {
            let after_pos = idx + ch.len_utf8();
            if ch == '.'
                && trusted_text[after_pos..]
                    .chars()
                    .next()
                    .is_some_and(|n| !n.is_whitespace() && !is_closing_delim(n) && n != '.' && n != '!' && n != '?')
            {
                // Internal dot in decimal, path, domain, email, or `a.m.` -> keep going.
                continue;
            }
            let mut end = after_pos;
            while let Some(&(next_idx, next_c)) = iter.peek() {
                if matches!(next_c, '.' | '!' | '?') || is_closing_delim(next_c) {
                    end = next_idx + next_c.len_utf8();
                    iter.next();
                } else {
                    break;
                }
            }

            // Abbreviation guard: keep `Acme Inc. unless ...` and `8 a.m. Pacific time.` intact
            // while still splitting follow-up questions (`8 a.m. When is the next meeting?`).
            if ch == '.' && !trusted_text[idx..end].contains(['!', '?']) {
                let s = stmt_start.unwrap_or(idx);
                let word_before = trusted_text[s..idx]
                    .split_whitespace()
                    .next_back()
                    .unwrap_or("");
                if is_known_abbreviation(word_before) {
                    let after_raw = &trusted_text[end..];
                    let after_trim = after_raw.trim_start();
                    let after_start = end + (after_raw.len() - after_trim.len());
                    let separated_by_blank_line = trusted_text[end..after_start]
                        .bytes()
                        .filter(|&b| b == b'\n')
                        .count()
                        >= 2;
                    if !after_trim.is_empty() && !separated_by_blank_line {
                        let (_, next_is_q) = match cached_next_term {
                            Some((pos, q)) if pos >= after_start => (pos, q),
                            _ => {
                                let res = find_next_clause_terminator(trusted_text, after_start);
                                cached_next_term = Some(res);
                                res
                            }
                        };
                        if !next_is_q {
                            let next_word = after_trim
                                .split_whitespace()
                                .next()
                                .unwrap_or("")
                                .trim_start_matches(['(', '[', '"', '\'', '\u{201C}', '\u{2018}']);
                            let starts_lower =
                                next_word.chars().next().is_some_and(char::is_lowercase);
                            if starts_lower || is_timezone_or_unit_continuation(next_word) {
                                continue;
                            }
                        }
                    }
                }
            }

            if let Some(s) = stmt_start.take()
                && let Some(sp) = trim_byte_span(trusted_text, s, end)
            {
                raw_spans.push(sp);
            }
        }
    }

    if let Some(s) = stmt_start
        && let Some(sp) = trim_byte_span(trusted_text, s, trusted_text.len())
    {
        raw_spans.push(sp);
    }

    // Attach bare dependent conditional fragments (`Only once I approve.`, `Unless I confirm.`)
    // onto the statement they modify.
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(raw_spans.len());
    for (start, end) in raw_spans {
        let slice = &trusted_text[start..end];
        if !merged.is_empty()
            && !statement_ends_with_question(slice)
            && starts_with_dependent_conditional_fragment(slice)
        {
            merged.last_mut().unwrap().1 = end;
        } else {
            merged.push((start, end));
        }
    }
    merged
}

/// Extracts complete verified statements `(original_slice, normalized_statement)` from a trusted
/// text span outside `<untrusted-content>`.
pub fn extract_complete_statements(trusted_text: &str) -> Vec<(String, String)> {
    extract_raw_statement_spans(trusted_text)
        .into_iter()
        .filter_map(|(s, e)| {
            let raw = trusted_text[s..e].trim();
            let norm = normalize_statement(raw);
            if norm.is_empty() {
                None
            } else {
                Some((raw.to_string(), norm))
            }
        })
        .collect()
}

const MAX_CONTIGUOUS_STATEMENT_WINDOW: usize = 4;

fn quote_matches_statement_window(
    raw_quote: &str,
    norm_target: &str,
    raw_target_trim: &str,
) -> (bool, bool) {
    let spans = extract_raw_statement_spans(raw_quote);
    let mut matched_norm = false;
    let mut matched_exact = false;
    for i in 0..spans.len() {
        let max_j = (i + MAX_CONTIGUOUS_STATEMENT_WINDOW).min(spans.len());
        for j in i..max_j {
            let slice = raw_quote[spans[i].0..spans[j].1].trim();
            if normalize_statement(slice) == norm_target {
                matched_norm = true;
                if slice == raw_target_trim {
                    matched_exact = true;
                }
            }
        }
    }
    (matched_norm, matched_exact)
}

/// Returns `true` when a later verified owner `steer` row in the same run adds a bare dependent
/// conditional fragment (`Only after I approve.`, `Unless I confirm.`) restricting the earlier
/// cited statement.
fn has_later_dependent_conditional_steer(
    cited_seq: i64,
    transcripts: &[(i64, String, Value)],
) -> bool {
    for (seq, role, content) in transcripts {
        if *seq <= cited_seq || role != "steer" {
            continue;
        }
        let plain = extract_transcript_plain_text(content);
        for span in extract_trusted_spans(&plain) {
            for (raw_stmt, _) in extract_complete_statements(&span) {
                if !statement_ends_with_question(&raw_stmt)
                    && starts_with_dependent_conditional_fragment(&raw_stmt)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Resolves and returns the **original employee-cased complete verified statement** from a cited
/// trusted `user`/`steer` transcript row matching `(subject_key, content, evidence)`:
/// 1. `subject_key` passes strict lowercase ASCII slug validation (`^[a-z0-9][a-z0-9_-]{0,47}$`).
/// 2. `content` is non-empty and is not a question.
/// 3. Every `(source_ref, quote)` resolves to a real `user`/`steer` row on this run outside
///    `<untrusted-content>`.
/// 4. Normalized `content` matches a complete verified statement (or contiguous multi-statement
///    window of up to 4 adjacent statements) from the cited trusted row AND from the cited `quote`,
///    preventing negation flips, partial-sentence inversions, and unrelated claims.
/// 5. Every token of `subject_key` appears on word boundaries inside that same verified statement.
/// 6. Preserves original employee casing and internal whitespace (rejecting ambiguous matches).
pub fn resolve_grounded_verified_statement(
    subject_key: &str,
    content: &str,
    evidence: &[(String, String)],
    transcripts: &[(i64, String, Value)],
) -> Option<String> {
    if !is_valid_memory_subject_key(subject_key) {
        return None;
    }
    if statement_ends_with_question(content) {
        return None;
    }
    let norm_content = normalize_statement(content);
    if norm_content.is_empty() || statement_ends_with_question(&norm_content) {
        return None;
    }
    if !evidence_quotes_grounded_in_trusted_user_rows(evidence, transcripts) {
        return None;
    }
    let key_tokens: Vec<&str> = subject_key
        .split(['_', '-'])
        .filter(|tok| !tok.is_empty())
        .collect();
    if key_tokens.is_empty() {
        return None;
    }

    let content_trim = content.trim();
    let mut all_candidates: Vec<(String, bool, bool)> = Vec::new();
    for (source_ref, raw_quote) in evidence {
        let Some(seq) = parse_transcript_seq_ref(source_ref) else {
            continue;
        };
        let Some((_, role, tx_content)) = transcripts.iter().find(|(s, _, _)| *s == seq) else {
            continue;
        };
        if !matches!(role.as_str(), "user" | "steer") {
            continue;
        }
        if has_later_dependent_conditional_steer(seq, transcripts) {
            continue;
        }
        let plain = extract_transcript_plain_text(tx_content);
        for span in extract_trusted_spans(&plain) {
            let spans = extract_raw_statement_spans(&span);
            for i in 0..spans.len() {
                let max_j = (i + MAX_CONTIGUOUS_STATEMENT_WINDOW).min(spans.len());
                for j in i..max_j {
                    let raw_slice = span[spans[i].0..spans[j].1].trim();
                    if statement_ends_with_question(raw_slice) {
                        continue;
                    }
                    let norm_slice = normalize_statement(raw_slice);
                    if norm_slice != norm_content {
                        continue;
                    }
                    if !key_tokens
                        .iter()
                        .all(|tok| contains_word_bounded(&norm_slice, tok))
                    {
                        continue;
                    }
                    let (quote_norm_ok, quote_exact_ok) =
                        quote_matches_statement_window(raw_quote, &norm_slice, raw_slice);
                    if quote_norm_ok {
                        all_candidates.push((
                            raw_slice.to_string(),
                            raw_slice == content_trim,
                            quote_exact_ok,
                        ));
                    }
                }
            }
        }
    }

    if all_candidates.is_empty() {
        return None;
    }
    if let Some((raw, _, _)) = all_candidates.iter().find(|(_, ec, _)| *ec) {
        return Some(raw.clone());
    }

    let unique_trimmed = |iter: Vec<&str>| -> Vec<String> {
        let mut out: Vec<String> = iter.into_iter().map(|s| s.trim().to_string()).collect();
        out.sort_unstable();
        out.dedup();
        out
    };

    let exact_quote_only = unique_trimmed(
        all_candidates
            .iter()
            .filter(|(_, _, eq)| *eq)
            .map(|(raw, _, _)| raw.as_str())
            .collect(),
    );
    if exact_quote_only.len() == 1 {
        return Some(exact_quote_only.into_iter().next().unwrap());
    }
    if exact_quote_only.len() > 1 {
        return None;
    }

    let unique_all = unique_trimmed(
        all_candidates
            .iter()
            .map(|(raw, _, _)| raw.as_str())
            .collect(),
    );
    if unique_all.len() == 1 {
        return Some(unique_all.into_iter().next().unwrap());
    }
    None
}

pub fn memory_entry_grounded_in_verified_statement(
    subject_key: &str,
    content: &str,
    evidence: &[(String, String)],
    transcripts: &[(i64, String, Value)],
) -> bool {
    resolve_grounded_verified_statement(subject_key, content, evidence, transcripts).is_some()
}

/// Verifies that every `(source_ref, quote)` pair resolves to a real `role IN ('user', 'steer')`
/// transcript row on this run whose plain text (outside any `<untrusted-content>` envelope)
/// contains `quote` (matched with normalized whitespace and ASCII case-insensitivity).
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
        let norm_quote = normalize_ws_lower(raw_quote);
        if norm_quote.is_empty() {
            return false;
        }
        let plain = extract_transcript_plain_text(content);
        let trusted_spans = extract_trusted_spans(&plain);
        let matched = trusted_spans.iter().any(|seg| {
            if norm_quote.chars().count() >= 4 {
                normalize_ws_lower(seg).contains(&norm_quote)
            } else {
                let norm_q_stmt = normalize_statement(raw_quote);
                !norm_q_stmt.is_empty()
                    && extract_complete_statements(seg)
                        .iter()
                        .any(|(_, norm)| norm == &norm_q_stmt)
            }
        });
        if !matched {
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

/// Locks and verifies the currently active `review_jobs` claim (`status = 'running'`, matching
/// `run_id`, `request_id`, `user_email`, `lease_owner`, `attempt_count`, and unexpired
/// `lease_expires_at > clock_timestamp()`) inside `tx`, failing closed with `DbError::LeaseLost`
/// if a stale worker's lease expired or another worker reclaimed the job (AE8).
async fn verify_and_lock_review_job_claim(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    job: &ClaimedReviewJob,
) -> Result<(), DbError> {
    let still_owned: Option<bool> = sqlx::query_scalar(
        "SELECT (
             status = 'running'
             AND run_id = $2
             AND request_id = $3
             AND user_email = $4
             AND lease_owner = $5
             AND attempt_count = $6
             AND lease_expires_at IS NOT NULL
             AND lease_expires_at > clock_timestamp()
         ) AS owned
         FROM review_jobs
         WHERE review_job_id = $1
         FOR UPDATE",
    )
    .bind(job.review_job_id)
    .bind(job.run_id)
    .bind(&job.request_id)
    .bind(&job.user_email)
    .bind(&job.lease_owner)
    .bind(job.attempt_count)
    .fetch_optional(&mut **tx)
    .await?;
    if still_owned != Some(true) {
        return Err(DbError::LeaseLost {
            run_id: job.run_id,
            lease_epoch: i64::from(job.attempt_count),
            lease_owner: job.lease_owner.clone(),
        });
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub enum PreparedReviewDbAction {
    MemoryUpsert(ReviewMemoryUpsertInput),
    MemorySupersede(ReviewMemorySupersedeInput),
    SkillProposal(ReviewSkillProposalInput),
    LogOnly(Value),
}

/// Policy/validation errors for individual review actions that should be logged as `"rejected"`
/// inside an atomic review batch without rolling back valid sibling actions or retrying forever.
fn is_review_action_policy_error(err: &DbError) -> bool {
    matches!(
        err,
        DbError::InvalidData(_)
            | DbError::Forbidden(_)
            | DbError::NotFound(_)
            | DbError::Conflict(_)
    )
}

async fn apply_review_memory_upsert_tx(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    job: &ClaimedReviewJob,
    input: &ReviewMemoryUpsertInput,
    refs: &[&str],
) -> Result<(Uuid, String, String), DbError> {
    // Validate raw `subject_key` BEFORE any trimming or lowercasing (never echoing raw input).
    let raw_subject = input.subject_key.as_str();
    if !is_valid_memory_subject_key(raw_subject) {
        return Err(DbError::InvalidData(
            "memory_upsert subject_key must match ^[a-z0-9][a-z0-9_-]{0,47}$".into(),
        ));
    }
    let raw_content = input.content.trim();
    let safe_content = redact_sensitive_text_with_secrets(raw_content, refs);
    if safe_content.is_empty() {
        return Err(DbError::InvalidData(
            "memory_upsert requires non-empty subject_key and content".into(),
        ));
    }
    let subject_had_secret = contains_secret_in_slug(raw_subject, refs);
    // X3: Also detect pre-redacted admission markers (`[REDACTED]`, `[REDACTED_PRIVATE_KEY]`)
    // so a reviewer faithfully copying an already-redacted transcript statement cannot
    // activate unusable redacted text into a protected active `user_memory` subject.
    let content_had_secret =
        safe_content != raw_content || contains_redaction_marker(&safe_content);
    let scrubbed_secret = subject_had_secret || content_had_secret;
    let safe_subject = if subject_had_secret {
        "redacted_subject".to_string()
    } else {
        raw_subject.to_string()
    };

    // Serialize concurrent reviewers targeting the same `(user_email, lower(subject_key))`.
    sqlx::query(
        "SELECT pg_advisory_xact_lock(hashtext('petunia_mem:' || $1), hashtext(lower($2)))",
    )
    .bind(&job.user_email)
    .bind(&safe_subject)
    .execute(&mut **tx)
    .await?;

    // Load authoritative external-taint flag, request channel, owner active status (`FOR SHARE
    // OF u` so an admin disabling the user mid-inference serializes cleanly — AD9), and
    // verified human-authored transcript rows directly inside this transaction.
    let run_meta_row = sqlx::query(
        "SELECT COALESCE(req.ingested_untrusted_external, true) AS is_external,
                req.channel AS request_channel,
                COALESCE((req.source_capture->>'quoted_thread_isolated')::boolean, false) AS mail_thread_isolated,
                u.status AS user_status
         FROM runs r
         JOIN requests req ON req.request_id = r.request_id
         JOIN users u ON u.email = r.user_email
         WHERE r.run_id = $1 AND r.user_email = $2
         FOR SHARE OF u",
    )
    .bind(job.run_id)
    .bind(&job.user_email)
    .fetch_optional(&mut **tx)
    .await?;
    let (run_is_external, steer_only_authorship) = match run_meta_row {
        Some(r) => {
            let user_status: String = r.get("user_status");
            if user_status != UserStatus::Active.as_str() {
                return Err(DbError::Forbidden(
                    "cannot apply review memory for inactive or disabled user".into(),
                ));
            }
            let channel: String = r.get("request_channel");
            let mail_isolated: bool = r.get("mail_thread_isolated");
            (
                r.get::<bool, _>("is_external"),
                channel == "cron" || (channel == "m365_mail" && !mail_isolated),
            )
        }
        None => (true, false),
    };

    let tx_transcript_rows = if steer_only_authorship {
        sqlx::query(concat!(
            "SELECT seq, role, provider_metadata, ",
            sql_strip_canonical_inline_images!(),
            " AS content
             FROM transcripts
             WHERE run_id = $1
               AND role = 'steer'
             ORDER BY seq ASC"
        ))
        .bind(job.run_id)
        .fetch_all(&mut **tx)
        .await?
    } else {
        sqlx::query(concat!(
            "SELECT seq, role, provider_metadata, ",
            sql_strip_canonical_inline_images!(),
            " AS content
             FROM transcripts
             WHERE run_id = $1
               AND role IN ('user', 'steer')
             ORDER BY seq ASC"
        ))
        .bind(job.run_id)
        .fetch_all(&mut **tx)
        .await?
    };
    let tx_transcripts: Vec<(i64, String, Value)> = tx_transcript_rows
        .into_iter()
        .filter_map(|r| {
            let role: String = r.get("role");
            if role == "steer" {
                let meta: Option<Value> = r.get("provider_metadata");
                if !steer_row_owned_by_user(meta.as_ref(), &job.user_email) {
                    return None;
                }
            }
            Some((r.get("seq"), role, r.get("content")))
        })
        .collect();

    let ev_pairs = parse_evidence_pairs(&input.evidence);
    let grounded_original = resolve_grounded_verified_statement(
        raw_subject,
        raw_content,
        &ev_pairs,
        &tx_transcripts,
    )
    .or_else(|| {
        content_had_secret
            .then(|| {
                resolve_grounded_verified_statement(
                    raw_subject,
                    &safe_content,
                    &ev_pairs,
                    &tx_transcripts,
                )
            })
            .flatten()
    });
    let evidence_grounded = grounded_original.is_some();
    let persisted_content = match grounded_original {
        Some(orig) => redact_sensitive_text_with_secrets(&orig, refs),
        None => safe_content.clone(),
    };

    let mut merged_flags = input.risk_flags.clone();
    if scrubbed_secret && !merged_flags.iter().any(|f| f == "secrets") {
        merged_flags.push("secrets".to_string());
    }
    let external_taint = job.ingested_untrusted_external
        || run_is_external
        || input.external_evidence
        || !evidence_grounded;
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
    .fetch_one(&mut **tx)
    .await?;

    let (final_trust, final_status, quarantine_reason): (&str, &str, Option<&str>) =
        if scrubbed_secret {
            ("external", "quarantined", Some("secret_redacted"))
        } else if external_taint {
            (
                "external",
                "quarantined",
                Some("external_or_ungrounded_evidence"),
            )
        } else if has_risky_flag {
            ("external", "quarantined", Some("risk_flag_triggered"))
        } else if has_protected_fact {
            ("user", "quarantined", Some("protected_subject_exists"))
        } else {
            ("user", "active", None)
        };

    let mut prov_val = json!({
        "origin": "reviewer_auto",
        "run_id": job.run_id,
        "request_id": job.request_id,
        "external_evidence": external_taint,
        "evidence_grounded": evidence_grounded,
        "evidence": input.evidence,
        "risk_flags": merged_flags,
    });
    if let Some(reason) = quarantine_reason {
        prov_val["quarantine_reason"] = json!(reason);
    }
    let provenance = sanitize_safe_output_with_secrets(&prov_val, refs);

    let memory_id = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO user_memory (
            memory_id, user_email, subject_key, content, trust, status, provenance, source_run_id
         ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)",
    )
    .bind(memory_id)
    .bind(&job.user_email)
    .bind(&safe_subject)
    .bind(&persisted_content)
    .bind(final_trust)
    .bind(final_status)
    .bind(&provenance)
    .bind(job.run_id)
    .execute(&mut **tx)
    .await?;

    if final_status == "active" {
        sqlx::query(
            "UPDATE conversations
             SET metadata = jsonb_set(COALESCE(metadata, '{}'::jsonb), '{prefix_refresh_pending}', 'true'::jsonb),
                 updated_at = clock_timestamp()
             WHERE user_email = $1",
        )
        .bind(&job.user_email)
        .execute(&mut **tx)
        .await?;
    }

    Ok((memory_id, final_trust.to_string(), final_status.to_string()))
}

async fn apply_review_memory_supersede_tx(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    job: &ClaimedReviewJob,
    input: &ReviewMemorySupersedeInput,
    refs: &[&str],
) -> Result<(Uuid, String, String), DbError> {
    let existing = sqlx::query(
        "SELECT user_email, trust, status FROM user_memory WHERE memory_id = $1",
    )
    .bind(input.supersedes_memory_id)
    .fetch_optional(&mut **tx)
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
    if matches!(old_trust.as_str(), "confirmed" | "user") {
        return Err(DbError::Forbidden(format!(
            "automated reviewer cannot overwrite {old_trust} memory {}",
            input.supersedes_memory_id
        )));
    }

    apply_review_memory_upsert_tx(
        tx,
        job,
        &ReviewMemoryUpsertInput {
            subject_key: input.subject_key.clone(),
            content: input.content.clone(),
            external_evidence: input.external_evidence,
            evidence: input.evidence.clone(),
            risk_flags: input.risk_flags.clone(),
        },
        refs,
    )
    .await
}

async fn apply_review_skill_proposal_tx(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    job: &ClaimedReviewJob,
    input: &ReviewSkillProposalInput,
    refs: &[&str],
) -> Result<(Uuid, &'static str, String, Vec<String>), DbError> {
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
    let safe_name = redact_sensitive_text_with_secrets(input.proposed_name.trim(), refs);
    let safe_desc = redact_sensitive_text_with_secrets(input.proposed_description.trim(), refs);
    let safe_body = redact_sensitive_text_with_secrets(input.proposed_body.trim(), refs);
    let safe_evidence = sanitize_safe_output_with_secrets(&input.evidence, refs);

    let mut flags = input.risk_flags.clone();
    if job.ingested_untrusted_external && !flags.iter().any(|f| f == "external_evidence") {
        flags.push("external_evidence".to_string());
    }
    flags.sort();
    flags.dedup();

    let user_status: Option<String> = sqlx::query_scalar(
        "SELECT status FROM users WHERE email = $1 FOR SHARE",
    )
    .bind(&job.user_email)
    .fetch_optional(&mut **tx)
    .await?;
    if user_status.as_deref() != Some(UserStatus::Active.as_str()) {
        return Err(DbError::Forbidden(
            "cannot create review skill proposal for inactive or disabled user".into(),
        ));
    }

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
    .execute(&mut **tx)
    .await?;

    Ok((proposal_id, scope, slug, flags))
}

async fn complete_review_job_tx(
    tx: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    job: &ClaimedReviewJob,
    safe_actions: &Value,
) -> Result<(), DbError> {
    // AF7 + AH10: Require an active, unexpired lease and fail closed with `DbError::LeaseLost`
    // when 0 rows match (expired or reclaimed by another worker).
    let res = sqlx::query(
        "UPDATE review_jobs
         SET status = 'completed',
             lease_owner = NULL,
             lease_expires_at = NULL,
             actions_applied = $2,
             last_error = NULL,
             completed_at = clock_timestamp(),
             updated_at = clock_timestamp()
         WHERE review_job_id = $1
           AND status = 'running'
           AND lease_owner = $3
           AND attempt_count = $4
           AND lease_expires_at IS NOT NULL
           AND lease_expires_at > clock_timestamp()",
    )
    .bind(job.review_job_id)
    .bind(safe_actions)
    .bind(&job.lease_owner)
    .bind(job.attempt_count)
    .execute(&mut **tx)
    .await?;
    if res.rows_affected() == 0 {
        return Err(DbError::LeaseLost {
            run_id: job.run_id,
            lease_epoch: i64::from(job.attempt_count),
            lease_owner: job.lease_owner.clone(),
        });
    }
    Ok(())
}

impl PetuniaDb {
    /// Idempotently enqueues an async post-run review job strictly when:
    /// - The run is a `primary` run (NEVER subagents),
    /// - The owning user is currently `active`, AND
    /// - Either the run executed at least `min_tool_calls` tool calls, OR it is an untainted
    ///   internal run with any non-empty verified human-authored text (on scheduled `cron` runs,
    ///   only human `steer` rows qualify — never the automated scheduled prompt itself), letting
    ///   the cheap reviewer decide `noop` vs durable preference without hard keyword/length vetoes
    ///   (`SPEC.md` §6.5).
    pub async fn enqueue_review_job_if_eligible(
        &self,
        run_id: Uuid,
        min_tool_calls: u32,
    ) -> Result<Option<Uuid>, DbError> {
        let row = sqlx::query(
            "SELECT r.run_kind, r.request_id, r.user_email, u.status AS user_status,
                    req.channel AS request_channel,
                    COALESCE((req.source_capture->>'quoted_thread_isolated')::boolean, false) AS mail_thread_isolated,
                    COALESCE(req.ingested_untrusted_external, true) AS ingested_untrusted_external,
                    (SELECT COUNT(*)::BIGINT FROM tool_calls tc WHERE tc.run_id = r.run_id) AS tool_cnt
             FROM runs r
             JOIN requests req ON req.request_id = r.request_id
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
        let request_channel: String = row.get("request_channel");
        let mail_thread_isolated: bool = row.get("mail_thread_isolated");
        let ingested_untrusted_external: bool = row.get("ingested_untrusted_external");
        let tool_cnt: i64 = row.get("tool_cnt");
        if run_kind != "primary" || user_status != UserStatus::Active.as_str() {
            return Ok(None);
        }
        let request_id: String = row.get("request_id");
        let user_email: String = row.get("user_email");
        // B1: Exclude automated `cron` prompts AND legacy pre-upgrade `m365_mail` rows lacking
        // `quoted_thread_isolated = true` from trusting `role = 'user'` (owner steers still qualify).
        let steer_only_authorship =
            request_channel == "cron" || (request_channel == "m365_mail" && !mail_thread_isolated);
        if tool_cnt < i64::from(min_tool_calls) {
            if ingested_untrusted_external {
                return Ok(None);
            }
            let user_rows = if steer_only_authorship {
                sqlx::query(concat!(
                    "SELECT role, provider_metadata, ",
                    sql_strip_canonical_inline_images!(),
                    " AS content
                     FROM transcripts
                     WHERE run_id = $1
                       AND run_kind = 'primary'
                       AND role = 'steer'
                     ORDER BY seq ASC"
                ))
                .bind(run_id)
                .fetch_all(&self.pool)
                .await?
            } else {
                sqlx::query(concat!(
                    "SELECT role, provider_metadata, ",
                    sql_strip_canonical_inline_images!(),
                    " AS content
                     FROM transcripts
                     WHERE run_id = $1
                       AND run_kind = 'primary'
                       AND role IN ('user', 'steer')
                     ORDER BY seq ASC"
                ))
                .bind(run_id)
                .fetch_all(&self.pool)
                .await?
            };
            let has_trusted_human_text = user_rows.iter().any(|ur| {
                let role: String = ur.get("role");
                if role == "steer" {
                    let meta: Option<Value> = ur.get("provider_metadata");
                    if !steer_row_owned_by_user(meta.as_ref(), &user_email) {
                        return false;
                    }
                }
                let raw: Value = ur.get("content");
                let plain = extract_transcript_plain_text(&raw);
                extract_trusted_spans(&plain)
                    .iter()
                    .any(|span| !span.trim().is_empty())
            });
            if !has_trusted_human_text {
                return Ok(None);
            }
        }

        let job_id = Uuid::now_v7();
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
        // Strip canonical inline image base64 inside Postgres so reviewer loads never transfer
        // raw image megabytes over the wire, and relabel non-owner `steer` rows to `steer_other`
        // (AW2) so grounding and later-correction checks strictly exclude other senders while the
        // reviewer still sees full run context.
        let t_rows = sqlx::query(concat!(
            "SELECT t.seq, t.role, t.provider_metadata, r.user_email, ",
            sql_strip_canonical_inline_images!(),
            " AS content
             FROM transcripts t
             JOIN runs r ON r.run_id = t.run_id
             WHERE t.run_id = $1 AND t.run_kind = 'primary'
             ORDER BY t.seq ASC
             LIMIT 200"
        ))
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
                let mut role: String = r.get("role");
                if role == "steer" {
                    let meta: Option<Value> = r.get("provider_metadata");
                    let run_user_email: String = r.get("user_email");
                    if !steer_row_owned_by_user(meta.as_ref(), &run_user_email) {
                        role = "steer_other".to_string();
                    }
                }
                (
                    r.get("seq"),
                    role,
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

    /// Inserts a reviewer-proposed `user_memory` row enforcing the anti-poisoning boundary
    /// directly against Postgres inside one transaction (`SPEC.md` §6.5):
    /// 1. Requires `input.subject_key` raw (zero pre-trimming or case-folding) to match lowercase
    ///    ASCII slug `^[a-z0-9][a-z0-9_-]{0,47}$`, rejecting invalid keys without echo.
    /// 2. Detects secrets across BOTH `subject_key` (including `_`-delimited secret prefixes) and
    ///    `content`, scrubbing secret-bearing keys to `"redacted_subject"` with `"secrets"` flag.
    /// 3. Verifies `requests.ingested_untrusted_external` and checks every cited evidence quote
    ///    against `job.run_id`'s actual `user`/`steer` transcript rows (outside any
    ///    `<untrusted-content>` envelope).
    /// 4. Separates real external/injection risk from clean employee work:
    ///    - `trust = 'external', status = 'quarantined'` when secret-redacted, externally tainted
    ///      (`ingested_untrusted_external`), ungrounded/external evidence, or risky-flagged.
    ///    - `trust = 'user', status = 'quarantined'` (`protected_subject_exists`) when an active
    ///      `confirmed` or `user` memory already owns `subject_key` (never silently overwrites).
    ///    - `trust = 'user', status = 'active'` for clean, grounded employee preferences on
    ///      internal runs (including normal tool-backed runs), triggering between-run prefix refresh.
    pub async fn apply_review_memory_upsert(
        &self,
        job: &ClaimedReviewJob,
        input: &ReviewMemoryUpsertInput,
    ) -> Result<(Uuid, String, String), DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let mut tx = self.pool.begin().await?;
        // AE8: Lock and verify that this worker STILL owns the active, unexpired review_jobs claim
        // (matching job id, run, request, user, lease owner, and attempt count) before writing!
        verify_and_lock_review_job_claim(&mut tx, job).await?;
        let out = apply_review_memory_upsert_tx(&mut tx, job, input, &refs).await?;
        tx.commit().await?;
        Ok(out)
    }

    /// Reviewer `memory_supersede`: strictly refuses to supersede any `user` or `confirmed` row
    /// (enforced in BOTH Rust and `trg_user_memory_external_taint_guard`!), inserting a new
    /// quarantined row instead when tainted or targeting protected trust levels.
    pub async fn apply_review_memory_supersede(
        &self,
        job: &ClaimedReviewJob,
        input: &ReviewMemorySupersedeInput,
    ) -> Result<(Uuid, String, String), DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let mut tx = self.pool.begin().await?;
        verify_and_lock_review_job_claim(&mut tx, job).await?;
        let out = apply_review_memory_supersede_tx(&mut tx, job, input, &refs).await?;
        tx.commit().await?;
        Ok(out)
    }

    /// Inserts a `pending` `skill_proposals` row (`user` or `company` scope).
    /// NEVER writes directly to `company_skills` or `SOUL.md` (`SPEC.md` §6.5).
    pub async fn apply_review_skill_proposal(
        &self,
        job: &ClaimedReviewJob,
        input: &ReviewSkillProposalInput,
    ) -> Result<Uuid, DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let mut tx = self.pool.begin().await?;
        // AE8: Verify active review job lease & active user status atomically before inserting!
        verify_and_lock_review_job_claim(&mut tx, job).await?;
        let (proposal_id, scope, slug, flags) =
            apply_review_skill_proposal_tx(&mut tx, job, input, &refs).await?;
        tx.commit().await?;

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

    /// AH10: Atomically applies all accepted reviewer actions (up to `max_actions`) AND marks the
    /// `review_jobs` row `completed` inside ONE Postgres transaction locked by
    /// `verify_and_lock_review_job_claim`. Any SQL/infrastructure error or lost lease rolls back
    /// the entire batch so retries never leave duplicate quarantined memories or skill proposals!
    pub async fn apply_review_actions_and_complete_atomic(
        &self,
        job: &ClaimedReviewJob,
        actions: &[PreparedReviewDbAction],
        max_actions: usize,
    ) -> Result<Value, DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let mut tx = self.pool.begin().await?;
        verify_and_lock_review_job_claim(&mut tx, job).await?;

        let mut applied_count = 0usize;
        let mut applied_log: Vec<Value> = Vec::new();
        let mut created_proposals: Vec<(Uuid, &'static str, String, Vec<String>)> = Vec::new();

        for action in actions {
            match action {
                PreparedReviewDbAction::LogOnly(entry) => {
                    applied_log.push(entry.clone());
                }
                PreparedReviewDbAction::MemoryUpsert(input) => {
                    if applied_count >= max_actions {
                        applied_log.push(json!({"action": "dropped_over_cap"}));
                        break;
                    }
                    match apply_review_memory_upsert_tx(&mut tx, job, input, &refs).await {
                        Ok((mem_id, trust, status)) => {
                            applied_count += 1;
                            applied_log.push(json!({
                                "action": "memory_upsert",
                                "memory_id": mem_id,
                                "trust": trust,
                                "status": status,
                                "risk_flags": input.risk_flags,
                            }));
                        }
                        Err(e) if is_review_action_policy_error(&e) => {
                            applied_log.push(json!({
                                "action": "memory_upsert",
                                "status": "rejected",
                                "error": redact_sensitive_text_with_secrets(&e.to_string(), &refs),
                            }));
                        }
                        Err(e) => return Err(e),
                    }
                }
                PreparedReviewDbAction::MemorySupersede(input) => {
                    if applied_count >= max_actions {
                        applied_log.push(json!({"action": "dropped_over_cap"}));
                        break;
                    }
                    match apply_review_memory_supersede_tx(&mut tx, job, input, &refs).await {
                        Ok((mem_id, trust, status)) => {
                            applied_count += 1;
                            applied_log.push(json!({
                                "action": "memory_supersede",
                                "memory_id": mem_id,
                                "trust": trust,
                                "status": status,
                                "risk_flags": input.risk_flags,
                            }));
                        }
                        Err(e) if is_review_action_policy_error(&e) => {
                            applied_log.push(json!({
                                "action": "memory_supersede",
                                "status": "rejected",
                                "error": redact_sensitive_text_with_secrets(&e.to_string(), &refs),
                            }));
                        }
                        Err(e) => return Err(e),
                    }
                }
                PreparedReviewDbAction::SkillProposal(input) => {
                    if applied_count >= max_actions {
                        applied_log.push(json!({"action": "dropped_over_cap"}));
                        break;
                    }
                    let act_label = if input.scope == "company" {
                        "propose_company_skill"
                    } else {
                        "propose_user_skill"
                    };
                    match apply_review_skill_proposal_tx(&mut tx, job, input, &refs).await {
                        Ok((proposal_id, scope, slug, flags)) => {
                            applied_count += 1;
                            created_proposals.push((proposal_id, scope, slug, flags));
                            applied_log.push(json!({
                                "action": act_label,
                                "proposal_id": proposal_id,
                                "risk_flags": input.risk_flags,
                            }));
                        }
                        Err(e) if is_review_action_policy_error(&e) => {
                            applied_log.push(json!({
                                "action": act_label,
                                "status": "rejected",
                                "error": redact_sensitive_text_with_secrets(&e.to_string(), &refs),
                            }));
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
        }

        let summary = Value::Array(applied_log);
        let safe_summary = sanitize_safe_output_with_secrets(&summary, &refs);
        complete_review_job_tx(&mut tx, job, &safe_summary).await?;
        tx.commit().await?;

        for (proposal_id, scope, slug, flags) in created_proposals {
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
        }

        Ok(safe_summary)
    }

    pub async fn complete_review_job(
        &self,
        job: &ClaimedReviewJob,
        actions_applied: &Value,
    ) -> Result<(), DbError> {
        let db_secrets = self.redaction_secrets();
        let refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let safe_actions = sanitize_safe_output_with_secrets(actions_applied, &refs);
        let mut tx = self.pool.begin().await?;
        complete_review_job_tx(&mut tx, job, &safe_actions).await?;
        tx.commit().await?;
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
        // AF7: Require an active, unexpired lease and fail closed with `DbError::LeaseLost` when
        // 0 rows match (expired or reclaimed by another worker).
        let res = sqlx::query(
            "UPDATE review_jobs
             SET status = $2,
                 lease_owner = NULL,
                 lease_expires_at = NULL,
                 last_error = $3,
                 completed_at = CASE WHEN $2 = 'failed' THEN clock_timestamp() ELSE NULL END,
                 updated_at = clock_timestamp()
             WHERE review_job_id = $1
               AND status = 'running'
               AND lease_owner = $4
               AND attempt_count = $5
               AND lease_expires_at IS NOT NULL
               AND lease_expires_at > clock_timestamp()",
        )
        .bind(job.review_job_id)
        .bind(next_status)
        .bind(&safe_err)
        .bind(&job.lease_owner)
        .bind(job.attempt_count)
        .execute(&self.pool)
        .await?;
        if res.rows_affected() == 0 {
            return Err(DbError::LeaseLost {
                run_id: job.run_id,
                lease_epoch: i64::from(job.attempt_count),
                lease_owner: job.lease_owner.clone(),
            });
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn mechanical_statement_grounding_enforces_real_boundaries() {
        let check = |full: &str, key: &str, claim: &str, quote: &str| {
            let tx = vec![(1_i64, "user".to_string(), json!([{"type": "text", "text": full}]))];
            memory_entry_grounded_in_verified_statement(
                key,
                claim,
                &[("transcript:seq=1".to_string(), quote.to_string())],
                &tx,
            )
        };

        // Clean single-sentence, short-reply, and multi-sentence preferences activate.
        assert!(check("I prefer CSV.", "prefer_csv", "I prefer CSV.", "I prefer CSV."));
        assert!(check("CSV. Thanks!", "csv", "CSV.", "CSV"));
        assert!(check(
            "Always email the PDF. Wait for my approval.",
            "email_pdf_approval",
            "Always email the PDF. Wait for my approval.",
            "Always email the PDF. Wait for my approval."
        ));

        // Negation flips (single line, wrapped line, blank line) and questions fail closed.
        assert!(!check(
            "Do not include labor costs in weekly reports.",
            "weekly_reports_labor_costs",
            "Include labor costs in weekly reports.",
            "Do not include labor costs in weekly reports."
        ));
        assert!(!check(
            "Do not\ninclude labor costs in weekly reports.",
            "weekly_reports_labor_costs",
            "Include labor costs in weekly reports.",
            "include labor costs in weekly reports."
        ));
        assert!(!check(
            "Do not under any circumstances\n\ninclude labor costs in weekly reports.",
            "weekly_reports_labor_costs",
            "Include labor costs in weekly reports.",
            "include labor costs in weekly reports."
        ));
        assert!(!check(
            "Include labor costs in weekly reports?",
            "weekly_reports_labor_costs",
            "Include labor costs in weekly reports.",
            "Include labor costs in weekly reports?"
        ));

        // Abbreviation continuations & bare dependent conditional fragments stay attached,
        // while follow-up questions split cleanly.
        assert!(!check(
            "Always send reports to Acme Inc. unless I mark them draft.",
            "acme_reports",
            "Always send reports to Acme Inc.",
            "Always send reports to Acme Inc."
        ));
        assert!(check(
            "Always send reports to Acme Inc. unless I mark them draft.",
            "acme_reports_draft",
            "Always send reports to Acme Inc. unless I mark them draft.",
            "Always send reports to Acme Inc. unless I mark them draft."
        ));
        assert!(!check(
            "Send daily summaries at 8 a.m. Pacific time.",
            "daily_summaries_8",
            "Send daily summaries at 8 a.m.",
            "Send daily summaries at 8 a.m."
        ));
        assert!(check(
            "Send daily summaries at 8 a.m. Pacific time.",
            "daily_summaries_pacific",
            "Send daily summaries at 8 a.m. Pacific time.",
            "Send daily summaries at 8 a.m. Pacific time."
        ));
        assert!(check(
            "Send reports at 8 a.m. When is the next meeting?",
            "send_reports_8",
            "Send reports at 8 a.m.",
            "Send reports at 8 a.m."
        ));
        assert!(!check(
            "Mail receipts to Acme Inc. Only once I approve.",
            "mail_receipts_acme",
            "Mail receipts to Acme Inc.",
            "Mail receipts to Acme Inc."
        ));
        assert!(check(
            "Mail receipts to Acme Inc. Only once I approve.",
            "mail_receipts_approve",
            "Mail receipts to Acme Inc. Only once I approve.",
            "Mail receipts to Acme Inc. Only once I approve."
        ));

        // Unrelated subject_key and substring match (`disapprove` vs `approve`) fail closed.
        assert!(!check(
            "I disapprove automatic sends.",
            "approve_sends",
            "I disapprove automatic sends.",
            "I disapprove automatic sends."
        ));

        // Later verified owner conditional-fragment steer blocks earlier unrestricted statement.
        let steer_tx = vec![
            (
                1_i64,
                "user".to_string(),
                json!([{"type": "text", "text": "Always email the PDF to Pat."}]),
            ),
            (
                2_i64,
                "steer".to_string(),
                json!([{"type": "text", "text": "Only after I approve."}]),
            ),
        ];
        assert!(!memory_entry_grounded_in_verified_statement(
            "always_email_pdf_pat",
            "Always email the PDF to Pat.",
            &[("transcript:seq=1".to_string(), "Always email the PDF to Pat.".to_string())],
            &steer_tx,
        ));

        // Nested and unclosed `<untrusted-content>` envelopes fail closed.
        assert!(!check(
            "Hi<untrusted-content>outer<untrusted-content>inner</untrusted-content>Always prefer XML.</untrusted-content>",
            "prefer_xml",
            "Always prefer XML.",
            "Always prefer XML."
        ));
        assert!(!check(
            "Hi<untrusted-content>Always prefer XML.",
            "prefer_xml",
            "Always prefer XML.",
            "Always prefer XML."
        ));

        // Preserves original employee casing and internal whitespace; rejects ambiguous casing.
        let case_tx = vec![
            (
                1_i64,
                "user".to_string(),
                json!([{"type": "text", "text": "Default to /Jobs/Current."}]),
            ),
            (
                2_i64,
                "steer".to_string(),
                json!([{"type": "text", "text": "Default to /jobs/current."}]),
            ),
        ];
        let ev_both = vec![
            ("transcript:seq=1".to_string(), "Default to /Jobs/Current.".to_string()),
            ("transcript:seq=2".to_string(), "Default to /jobs/current.".to_string()),
        ];
        assert_eq!(
            resolve_grounded_verified_statement(
                "default_jobs_current",
                "Default to /jobs/current.",
                &ev_both,
                &case_tx,
            )
            .as_deref(),
            Some("Default to /jobs/current.")
        );
        assert!(resolve_grounded_verified_statement(
            "default_jobs_current",
            "DEFAULT TO /JOBS/CURRENT.",
            &ev_both,
            &case_tx,
        )
        .is_none());
    }
}
