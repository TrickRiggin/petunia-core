// SPDX-License-Identifier: MIT OR Apache-2.0

use futures::stream::BoxStream;
use http::header::{HeaderName, HeaderValue};
use rmcp::model::{ClientJsonRpcMessage, ClientRequest};
use rmcp::transport::streamable_http_client::{
    StreamableHttpClient, StreamableHttpError, StreamableHttpPostResponse,
    StreamableHttpResponseLimits,
};
use sse_stream::{Error as SseError, Sse};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Internal `_meta` key used strictly inside this process to pass per-call `Idempotency-Key`
/// across `rmcp`'s background `WorkerTransport` channel; stripped before sending over HTTP!
pub const INTERNAL_META_IDEMPOTENCY_KEY: &str = "_petunia_idempotency_key";

/// Internal per-invocation `_meta` key stripped by `PetuniaHttpMcpClient` before sending over HTTP
/// and used strictly to key per-attempt `HttpBoundaryTrace` / `AbortedBeforeSend` tombstones so
/// retries sharing a stable `Idempotency-Key` NEVER collide with or erase another attempt's state!
pub const INTERNAL_META_TRACE_ID: &str = "_petunia_trace_id";

/// Terminal trace entries older than this TTL are pruned incrementally (never pruning `InFlight`!).
const TERMINAL_TRACE_TTL: Duration = Duration::from_secs(600);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpBoundaryTrace {
    /// Caller cancelled/timed out BEFORE `post_message_with_response_limits` began sending;
    /// background worker MUST abort locally before touching the wire!
    AbortedBeforeSend,
    InFlight,
    NotSent,
    HttpStatus(u16),
    SentNoResponse,
    Responded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TraceEntry {
    /// Active caller-cancelled tombstone awaiting `rmcp`'s background worker dequeue.
    /// NEVER evicted by TTL (lives until `begin_send_or_abort` discards the queued message
    /// or the pack transport itself is dropped).
    AbortedPendingWorker,
    /// Worker already dequeued and discarded the cancelled request; eligible for TTL pruning.
    AbortedConsumed,
    /// Request has entered `reqwest` and has not yet settled; NEVER evicted by TTL.
    InFlight,
    Terminal(HttpBoundaryTrace),
}

impl TraceEntry {
    fn to_boundary_trace(self) -> HttpBoundaryTrace {
        match self {
            Self::AbortedPendingWorker | Self::AbortedConsumed => {
                HttpBoundaryTrace::AbortedBeforeSend
            }
            Self::InFlight => HttpBoundaryTrace::InFlight,
            Self::Terminal(t) => t,
        }
    }
}

/// Thin `StreamableHttpClient` wrapper around `reqwest::Client` (`SPEC.md` §7.2):
/// 1. Extracts per-call `Idempotency-Key` from `_meta`, strips it from the JSON-RPC body,
///    and attaches it as an HTTP `Idempotency-Key` header.
/// 2. Records exact pre-connect (`NotSent`) vs. HTTP status vs. post-send ambiguity
///    (`SentNoResponse`) per unique `trace_id`, plus an un-evictable `AbortedPendingWorker`
///    tombstone preventing queued `rmcp` background sends after caller cancel/timeout regardless
///    of pack timeout duration or queue depth.
#[derive(Clone)]
pub struct PetuniaHttpMcpClient {
    inner: reqwest::Client,
    traces: Arc<Mutex<HashMap<String, (Instant, TraceEntry)>>>,
}

impl PetuniaHttpMcpClient {
    pub fn new(inner: reqwest::Client) -> Self {
        Self {
            inner,
            traces: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn take_trace(&self, trace_id: &str) -> Option<HttpBoundaryTrace> {
        self.traces
            .lock()
            .unwrap()
            .remove(trace_id)
            .map(|(_, t)| t.to_boundary_trace())
    }

    /// Atomically either removes and returns an existing trace (`InFlight`, `HttpStatus`, etc.)
    /// OR—if `post_message_with_response_limits` has not yet entered for `trace_id`—plants an
    /// `AbortedPendingWorker` tombstone that is NEVER evicted by TTL until `rmcp`'s background
    /// worker dequeues and discards the request (or the pack transport is dropped).
    /// Keyed strictly by unique per-attempt `trace_id` (NEVER the reusable `Idempotency-Key`).
    pub fn abort_or_take_trace(&self, trace_id: &str) -> Option<HttpBoundaryTrace> {
        let mut map = self.traces.lock().unwrap();
        Self::prune_expired_terminal(&mut map);
        if let Some((_, existing)) = map.remove(trace_id) {
            Some(existing.to_boundary_trace())
        } else {
            map.insert(
                trace_id.to_string(),
                (Instant::now(), TraceEntry::AbortedPendingWorker),
            );
            None
        }
    }

    /// Atomically transitions a per-attempt `trace_id` into `InFlight` unless an
    /// `AbortedPendingWorker` tombstone was already planted by a cancelled/timed-out caller (in
    /// which case transitions it to `AbortedConsumed`—now eligible for TTL cleanup—and returns
    /// `false` so the worker aborts locally BEFORE touching the wire).
    fn begin_send_or_abort(&self, trace_id: &str) -> bool {
        let mut map = self.traces.lock().unwrap();
        Self::prune_expired_terminal(&mut map);
        if matches!(
            map.get(trace_id),
            Some((_, TraceEntry::AbortedPendingWorker | TraceEntry::AbortedConsumed))
        ) {
            map.insert(
                trace_id.to_string(),
                (Instant::now(), TraceEntry::AbortedConsumed),
            );
            return false;
        }
        map.insert(trace_id.to_string(), (Instant::now(), TraceEntry::InFlight));
        true
    }

    fn set_trace(&self, trace_id: &str, trace: HttpBoundaryTrace) {
        let mut map = self.traces.lock().unwrap();
        Self::prune_expired_terminal(&mut map);
        let entry = match trace {
            HttpBoundaryTrace::InFlight => TraceEntry::InFlight,
            HttpBoundaryTrace::AbortedBeforeSend => TraceEntry::AbortedConsumed,
            other => TraceEntry::Terminal(other),
        };
        map.insert(trace_id.to_string(), (Instant::now(), entry));
    }

    fn prune_expired_terminal(map: &mut HashMap<String, (Instant, TraceEntry)>) {
        if map.len() <= 64 {
            return;
        }
        let now = Instant::now();
        // NEVER evict active `InFlight` OR unconsumed `AbortedPendingWorker` entries!
        map.retain(|_, (ts, tr)| {
            matches!(tr, TraceEntry::InFlight | TraceEntry::AbortedPendingWorker)
                || now.saturating_duration_since(*ts) < TERMINAL_TRACE_TTL
        });
    }

    fn extract_and_strip_internal_meta(
        message: &mut ClientJsonRpcMessage,
    ) -> (Option<String>, Option<String>) {
        let ClientJsonRpcMessage::Request(req) = message else {
            return (None, None);
        };
        let ClientRequest::CallToolRequest(call_req) = &mut req.request else {
            return (None, None);
        };
        let Some(meta) = call_req.params.meta.as_mut() else {
            return (None, None);
        };
        let trace_id = meta
            .0
            .remove(INTERNAL_META_TRACE_ID)
            .and_then(|v| v.as_str().map(ToString::to_string));
        let idem_key = meta
            .0
            .remove(INTERNAL_META_IDEMPOTENCY_KEY)
            .and_then(|v| v.as_str().map(ToString::to_string));
        if meta.0.is_empty() {
            call_req.params.meta = None;
        }
        (trace_id, idem_key)
    }

    fn parse_http_status_prefix(msg: &str) -> Option<u16> {
        let rest = msg.strip_prefix("HTTP ")?;
        if rest.len() < 3 {
            return None;
        }
        let (digits, tail) = rest.split_at(3);
        if !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        if !tail.is_empty() && !matches!(tail.as_bytes()[0], b' ' | b':') {
            return None;
        }
        let code: u16 = digits.parse().ok()?;
        (100..=599).contains(&code).then_some(code)
    }

    fn classify_error(err: &StreamableHttpError<reqwest::Error>) -> HttpBoundaryTrace {
        match err {
            StreamableHttpError::Client(req_err) => {
                if req_err.is_connect() || req_err.is_builder() {
                    HttpBoundaryTrace::NotSent
                } else if let Some(st) = req_err.status() {
                    HttpBoundaryTrace::HttpStatus(st.as_u16())
                } else {
                    HttpBoundaryTrace::SentNoResponse
                }
            }
            StreamableHttpError::HttpStatus(st) => HttpBoundaryTrace::HttpStatus(st.status),
            StreamableHttpError::AuthRequired(_) => HttpBoundaryTrace::HttpStatus(401),
            StreamableHttpError::InsufficientScope(_) => HttpBoundaryTrace::HttpStatus(403),
            StreamableHttpError::SessionExpired => HttpBoundaryTrace::HttpStatus(404),
            StreamableHttpError::UnexpectedServerResponse(msg) => {
                if let Some(code) = Self::parse_http_status_prefix(msg) {
                    HttpBoundaryTrace::HttpStatus(code)
                } else {
                    HttpBoundaryTrace::SentNoResponse
                }
            }
            StreamableHttpError::SessionRecoveryTimeout
            | StreamableHttpError::ServerDoesNotSupportSse
            | StreamableHttpError::UnexpectedContentType(_)
            | _ => HttpBoundaryTrace::SentNoResponse,
        }
    }
}

impl StreamableHttpClient for PetuniaHttpMcpClient {
    type Error = reqwest::Error;

    async fn post_message(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>> {
        self.post_message_with_response_limits(
            uri,
            message,
            session_id,
            auth_header,
            custom_headers,
            StreamableHttpResponseLimits::default(),
        )
        .await
    }

    async fn post_message_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        max_sse_event_size: usize,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>> {
        let mut limits = StreamableHttpResponseLimits::default();
        limits.max_sse_event_size = max_sse_event_size;
        self.post_message_with_response_limits(
            uri,
            message,
            session_id,
            auth_header,
            custom_headers,
            limits,
        )
        .await
    }

    async fn post_message_with_response_limits(
        &self,
        uri: Arc<str>,
        mut message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        mut custom_headers: HashMap<HeaderName, HeaderValue>,
        limits: StreamableHttpResponseLimits,
    ) -> Result<StreamableHttpPostResponse, StreamableHttpError<Self::Error>> {
        let (trace_id, idem_key) = Self::extract_and_strip_internal_meta(&mut message);
        let trace_key = trace_id.or_else(|| idem_key.clone());
        if let Some(ref tk) = trace_key
            && !self.begin_send_or_abort(tk)
        {
            return Err(StreamableHttpError::UnexpectedServerResponse(Cow::Borrowed(
                "request aborted before HTTP dispatch",
            )));
        }
        if let Some(ref key) = idem_key
            && let Ok(hv) = HeaderValue::from_str(key)
        {
            custom_headers.insert(HeaderName::from_static("idempotency-key"), hv);
        }

        let res = self
            .inner
            .post_message_with_response_limits(
                uri,
                message,
                session_id,
                auth_header,
                custom_headers,
                limits,
            )
            .await;

        if let Some(ref tk) = trace_key {
            match &res {
                // ONLY a complete synchronous JSON-RPC body (`Json`) proves the server finished
                // handling the request and returned its final RPC response. `Sse`, `Accepted`,
                // or any future non-JSON response returns headers BEFORE the JSON-RPC tool result
                // is delivered, so a mid-stream drop MUST stay `InFlight` -> `SentNoResponse`!
                Ok(StreamableHttpPostResponse::Json(_, _)) => {
                    self.set_trace(tk, HttpBoundaryTrace::Responded);
                }
                Ok(_) => {
                    self.set_trace(tk, HttpBoundaryTrace::InFlight);
                }
                Err(e) => self.set_trace(tk, Self::classify_error(e)),
            }
        }
        res
    }

    async fn delete_session(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<(), StreamableHttpError<Self::Error>> {
        self.inner
            .delete_session(uri, session_id, auth_header, custom_headers)
            .await
    }

    async fn get_stream(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> Result<BoxStream<'static, Result<Sse, SseError>>, StreamableHttpError<Self::Error>> {
        self.inner
            .get_stream(uri, session_id, last_event_id, auth_header, custom_headers)
            .await
    }

    async fn get_stream_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        max_sse_event_size: usize,
    ) -> Result<BoxStream<'static, Result<Sse, SseError>>, StreamableHttpError<Self::Error>> {
        self.inner
            .get_stream_with_max_sse_event_size(
                uri,
                session_id,
                last_event_id,
                auth_header,
                custom_headers,
                max_sse_event_size,
            )
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::borrow::Cow;

    #[test]
    fn parses_http_status_prefixes_and_keeps_parse_errors_ambiguous() {
        assert_eq!(
            PetuniaHttpMcpClient::parse_http_status_prefix("HTTP 409 Conflict: lane busy"),
            Some(409)
        );
        assert_eq!(
            PetuniaHttpMcpClient::parse_http_status_prefix("HTTP 401 Unauthorized: bad token"),
            Some(401)
        );
        assert_eq!(
            PetuniaHttpMcpClient::parse_http_status_prefix("HTTP 422: invalid"),
            Some(422)
        );
        assert_eq!(
            PetuniaHttpMcpClient::parse_http_status_prefix(
                "failed to parse JSON-RPC message: expected value"
            ),
            None
        );
        assert_eq!(
            PetuniaHttpMcpClient::parse_http_status_prefix("HTTP 999 bogus"),
            None
        );

        let err_409: StreamableHttpError<reqwest::Error> =
            StreamableHttpError::UnexpectedServerResponse(Cow::Borrowed(
                "HTTP 409 Conflict: conflict #1",
            ));
        assert_eq!(
            PetuniaHttpMcpClient::classify_error(&err_409),
            HttpBoundaryTrace::HttpStatus(409)
        );

        let err_parse: StreamableHttpError<reqwest::Error> =
            StreamableHttpError::UnexpectedServerResponse(Cow::Borrowed(
                "could not parse JSON-RPC body",
            ));
        assert_eq!(
            PetuniaHttpMcpClient::classify_error(&err_parse),
            HttpBoundaryTrace::SentNoResponse
        );
    }

    #[test]
    fn per_attempt_trace_ids_prevent_tombstone_collision_across_retries() {
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
        let client = PetuniaHttpMcpClient::new(reqwest::Client::new());

        // Attempt #1 cancelled before worker enters send -> plants tombstone on tr_1.
        assert_eq!(client.abort_or_take_trace("tr_1"), None);
        // Attempt #2 (same claim, distinct trace_id tr_2) also cancelled before send -> plants
        // independent tombstone on tr_2 without deleting tr_1!
        assert_eq!(client.abort_or_take_trace("tr_2"), None);

        // When worker later dequeues tr_1 and tr_2, BOTH abort locally BEFORE hitting the wire
        // and leave AbortedBeforeSend visible to any late take_trace().
        assert!(!client.begin_send_or_abort("tr_1"));
        assert_eq!(
            client.take_trace("tr_1"),
            Some(HttpBoundaryTrace::AbortedBeforeSend)
        );
        assert!(!client.begin_send_or_abort("tr_2"));
        assert_eq!(
            client.take_trace("tr_2"),
            Some(HttpBoundaryTrace::AbortedBeforeSend)
        );

        // Attempt #3 (legitimate retry of the SAME idempotency_key under fresh tr_3) proceeds
        // cleanly into InFlight and Responded without ever colliding with tr_1/tr_2!
        assert!(client.begin_send_or_abort("tr_3"));
        client.set_trace("tr_3", HttpBoundaryTrace::Responded);
        assert_eq!(client.take_trace("tr_3"), Some(HttpBoundaryTrace::Responded));

        // 1,024 queued cancellations aged past TERMINAL_TRACE_TTL MUST NEVER be evicted before
        // `begin_send_or_abort` consumes them!
        for i in 0..1024usize {
            assert_eq!(client.abort_or_take_trace(&format!("aged_{i}")), None);
        }
        {
            let mut map = client.traces.lock().unwrap();
            let old = Instant::now() - Duration::from_secs(3600);
            for (ts, _) in map.values_mut() {
                *ts = old;
            }
            PetuniaHttpMcpClient::prune_expired_terminal(&mut map);
            assert_eq!(
                map.len(),
                1024,
                "AbortedPendingWorker tombstones MUST NEVER be evicted by TTL"
            );
        }
        for i in 0..1024usize {
            assert!(
                !client.begin_send_or_abort(&format!("aged_{i}")),
                "aged queued cancellation #{i} must STILL abort locally before wire"
            );
        }
        // Once consumed by the worker, aged `AbortedConsumed` entries ARE pruned cleanly!
        {
            let mut map = client.traces.lock().unwrap();
            let old = Instant::now() - Duration::from_secs(3600);
            for (ts, _) in map.values_mut() {
                *ts = old;
            }
            PetuniaHttpMcpClient::prune_expired_terminal(&mut map);
            assert_eq!(
                map.len(),
                0,
                "consumed AbortedConsumed tombstones must be reclaimed after TTL"
            );
        }
    }
}
