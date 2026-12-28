// SPDX-License-Identifier: MIT OR Apache-2.0

use futures::stream::BoxStream;
use http::header::{HeaderName, HeaderValue};
use rmcp::model::{ClientJsonRpcMessage, ClientRequest};
use rmcp::transport::streamable_http_client::{
    StreamableHttpClient, StreamableHttpError, StreamableHttpPostResponse,
    StreamableHttpResponseLimits,
};
use sse_stream::{Error as SseError, Sse};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Internal `_meta` key used strictly inside this process to pass per-call `Idempotency-Key`
/// across `rmcp`'s background `WorkerTransport` channel; stripped before sending over HTTP!
pub const INTERNAL_META_IDEMPOTENCY_KEY: &str = "_petunia_idempotency_key";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpBoundaryTrace {
    InFlight,
    NotSent,
    HttpStatus(u16),
    SentNoResponse,
    Responded,
}

/// Thin `StreamableHttpClient` wrapper around `reqwest::Client` (`SPEC.md` §7.2):
/// 1. Extracts per-call `Idempotency-Key` from `_meta`, strips it from the JSON-RPC body,
///    and attaches it as an HTTP `Idempotency-Key` header.
/// 2. Records exact pre-connect (`NotSent`) vs. HTTP status vs. post-send ambiguity
///    (`SentNoResponse`) per `Idempotency-Key` so the claim engine can classify failures accurately.
#[derive(Clone)]
pub struct PetuniaHttpMcpClient {
    inner: reqwest::Client,
    traces: Arc<Mutex<HashMap<String, HttpBoundaryTrace>>>,
}

impl PetuniaHttpMcpClient {
    pub fn new(inner: reqwest::Client) -> Self {
        Self {
            inner,
            traces: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn take_trace(&self, idempotency_key: &str) -> Option<HttpBoundaryTrace> {
        self.traces.lock().unwrap().remove(idempotency_key)
    }

    fn set_trace(&self, key: &str, trace: HttpBoundaryTrace) {
        let mut map = self.traces.lock().unwrap();
        if map.len() > 4096 {
            map.clear();
        }
        map.insert(key.to_string(), trace);
    }

    fn extract_and_strip_idempotency_key(message: &mut ClientJsonRpcMessage) -> Option<String> {
        let ClientJsonRpcMessage::Request(req) = message else {
            return None;
        };
        let ClientRequest::CallToolRequest(call_req) = &mut req.request else {
            return None;
        };
        let meta = call_req.params.meta.as_mut()?;
        let val = meta.0.remove(INTERNAL_META_IDEMPOTENCY_KEY)?;
        if meta.0.is_empty() {
            call_req.params.meta = None;
        }
        val.as_str().map(ToString::to_string)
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
        let idem_key = Self::extract_and_strip_idempotency_key(&mut message);
        if let Some(ref key) = idem_key {
            if let Ok(hv) = HeaderValue::from_str(key) {
                custom_headers.insert(HeaderName::from_static("idempotency-key"), hv);
            }
            self.set_trace(key, HttpBoundaryTrace::InFlight);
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

        if let Some(ref key) = idem_key {
            match &res {
                // ONLY a complete synchronous JSON-RPC body (`Json`) proves the server finished
                // handling the request and returned its final RPC response. `Sse`, `Accepted`,
                // or any future non-JSON response returns headers BEFORE the JSON-RPC tool result
                // is delivered, so a mid-stream drop MUST stay `InFlight` -> `SentNoResponse`!
                Ok(StreamableHttpPostResponse::Json(_, _)) => {
                    self.set_trace(key, HttpBoundaryTrace::Responded);
                }
                Ok(_) => {
                    self.set_trace(key, HttpBoundaryTrace::InFlight);
                }
                Err(e) => self.set_trace(key, Self::classify_error(e)),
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
}
