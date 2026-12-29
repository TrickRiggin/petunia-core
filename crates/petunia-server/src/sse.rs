// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::admin_auth::{admin_err, AdminAuth};
use axum::extract::{Path, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;
use futures::stream::Stream;
use petunia_db::{AdminEventRow, DbDoorbell, DoorbellEvent, PetuniaDb, CHANNEL_ADMIN_EVENTS};
use petunia_types::AdminScope;
use serde::Deserialize;
use serde_json::json;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;
use tracing::warn;
use uuid::Uuid;

/// Per-process durable Governance SSE tailer (`SPEC.md` §8.2):
/// Backed by Postgres `admin_events` (`BIGSERIAL event_id`) + `NOTIFY petunia_admin_events`
/// doorbell + periodic fallback tail + `tokio::broadcast` fanout.
#[derive(Clone)]
pub struct AdminEventBus {
    db: PetuniaDb,
    tx: broadcast::Sender<AdminEventRow>,
    heartbeat_interval: Duration,
    initial_cursor: i64,
}

impl AdminEventBus {
    /// Initializes the event bus by snapshotting the current durable `admin_events` watermark
    /// BEFORE any HTTP SSE subscriber can attach, eliminating startup-window event loss.
    pub async fn init(db: PetuniaDb, capacity: usize, heartbeat_seconds: u64) -> Self {
        let initial_cursor = db.latest_admin_event_id().await.unwrap_or(0);
        Self::new_at_cursor(db, capacity, heartbeat_seconds, initial_cursor)
    }

    pub fn new_at_cursor(
        db: PetuniaDb,
        capacity: usize,
        heartbeat_seconds: u64,
        initial_cursor: i64,
    ) -> Self {
        let (tx, _) = broadcast::channel(capacity.max(32));
        Self {
            db,
            tx,
            heartbeat_interval: Duration::from_secs(heartbeat_seconds.max(1)),
            initial_cursor: initial_cursor.max(0),
        }
    }

    pub fn subscribe(&self) -> broadcast::Receiver<AdminEventRow> {
        self.tx.subscribe()
    }

    /// Runs the Postgres `admin_events` tailer loop until `shutdown` is cancelled.
    pub async fn run_tailer_until_shutdown(self, shutdown: CancellationToken) -> Result<(), String> {
        let mut cursor = self.initial_cursor;
        let wakeup = Arc::new(tokio::sync::Notify::new());

        let bell_handle = {
            let db_url = self.db.database_url().to_string();
            let wakeup = wakeup.clone();
            let sd = shutdown.clone();
            tokio::spawn(async move {
                loop {
                    if sd.is_cancelled() {
                        return;
                    }
                    match DbDoorbell::connect(&db_url, &[CHANNEL_ADMIN_EVENTS]).await {
                        Ok(mut bell) => {
                            wakeup.notify_one();
                            loop {
                                tokio::select! {
                                    _ = sd.cancelled() => return,
                                    ev = bell.next_event() => match ev {
                                        Ok(DoorbellEvent::Notification { .. } | DoorbellEvent::ResyncRequired) => {
                                            wakeup.notify_one();
                                        }
                                        Err(_) => break,
                                    }
                                }
                            }
                        }
                        Err(_) => {
                            tokio::select! {
                                _ = sd.cancelled() => return,
                                _ = tokio::time::sleep(Duration::from_secs(2)) => {}
                            }
                        }
                    }
                }
            })
        };

        let internal_admin =
            AdminScope::try_new("system-tailer@internal", petunia_types::Authority::Admin)
                .expect("admin authority is always valid");

        loop {
            if shutdown.is_cancelled() {
                break;
            }
            match self
                .db
                .list_admin_events_after_admin(&internal_admin, cursor, 200)
                .await
            {
                Ok(rows) if !rows.is_empty() => {
                    for row in rows {
                        cursor = cursor.max(row.event_id);
                        let _ = self.tx.send(row);
                    }
                    continue;
                }
                Ok(_) => {}
                Err(e) => {
                    warn!(error = %e, "admin_events tailer query failed");
                }
            }
            tokio::select! {
                _ = shutdown.cancelled() => break,
                _ = wakeup.notified() => {}
                _ = tokio::time::sleep(Duration::from_secs(1)) => {}
            }
        }

        bell_handle.abort();
        Ok(())
    }
}

#[derive(Clone)]
pub struct SseState {
    pub db: PetuniaDb,
    pub auth: AdminAuth,
    pub bus: AdminEventBus,
    pub shutdown: CancellationToken,
}

#[derive(Debug, Default, Deserialize)]
struct SseQuery {
    last_event_id: Option<i64>,
}

/// Builds the **uncompressed** Governance SSE router (`SPEC.md` §8.2: MUST be mounted OUTSIDE
/// `tower_http::compression::CompressionLayer` so SSE frames are never buffered!).
pub fn governance_sse_router(state: Arc<SseState>) -> Router {
    Router::new()
        .route("/v1/admin/events", get(stream_all_events))
        .route("/v1/admin/runs/{run_id}/events", get(stream_run_events))
        .with_state(state)
}

fn parse_last_event_id(headers: &HeaderMap, query: &SseQuery) -> Option<i64> {
    if let Some(hdr) = headers
        .get("Last-Event-ID")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<i64>().ok())
    {
        return Some(hdr.max(0));
    }
    query.last_event_id.map(|id| id.max(0))
}

async fn stream_all_events(
    State(state): State<Arc<SseState>>,
    headers: HeaderMap,
    Query(query): Query<SseQuery>,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    let last_id = parse_last_event_id(&headers, &query);
    build_sse_response(state, admin, None, last_id).await
}

async fn stream_run_events(
    State(state): State<Arc<SseState>>,
    Path(run_id_raw): Path<String>,
    headers: HeaderMap,
    Query(query): Query<SseQuery>,
) -> Response {
    let admin = match state.auth.authenticate(&headers).await {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    let Ok(run_id) = Uuid::parse_str(run_id_raw.trim()) else {
        return admin_err(StatusCode::BAD_REQUEST, "invalid_run_id", "run_id must be a UUID");
    };
    let last_id = parse_last_event_id(&headers, &query);
    build_sse_response(state, admin, Some(run_id), last_id).await
}

fn encode_sse_event(row: &AdminEventRow) -> Event {
    let data = json!({
        "event_id": row.event_id,
        "run_id": row.run_id,
        "request_id": row.request_id,
        "event_type": row.event_type,
        "payload": row.payload,
        "created_at": row.created_at.to_string(),
    })
    .to_string();
    Event::default()
        .id(row.event_id.to_string())
        .event(row.event_type.clone())
        .data(data)
}

async fn build_sse_response(
    state: Arc<SseState>,
    admin: AdminScope,
    run_filter: Option<Uuid>,
    last_event_id: Option<i64>,
) -> Response {
    // Subscribe to live broadcast BEFORE reading Postgres replay backlog so zero events
    // emitted between backlog query and live loop can ever be dropped!
    let rx = state.bus.subscribe();
    let db = state.db.clone();
    let heartbeat = state.bus.heartbeat_interval;
    let shutdown = state.shutdown.clone();

    let initial_cursor = match last_event_id {
        Some(id) => id,
        None => db.latest_admin_event_id().await.unwrap_or(0),
    };

    let stream = async_stream_sse(
        db,
        admin,
        run_filter,
        initial_cursor,
        last_event_id.is_some(),
        rx,
        shutdown,
    );

    let sse = Sse::new(stream).keep_alive(KeepAlive::new().interval(heartbeat).text("heartbeat"));
    let mut resp = sse.into_response();
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache, no-transform"),
    );
    resp.headers_mut().insert(
        header::HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    resp
}

fn async_stream_sse(
    db: PetuniaDb,
    admin: AdminScope,
    run_filter: Option<Uuid>,
    initial_cursor: i64,
    replay_on_start: bool,
    mut rx: broadcast::Receiver<AdminEventRow>,
    shutdown: CancellationToken,
) -> impl Stream<Item = Result<Event, Infallible>> + Send + 'static {
    let (tx_out, rx_out) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(128);

    tokio::spawn(async move {
        let mut last_sent = initial_cursor;

        // 1. Replay missed durable events from Postgres when `Last-Event-ID` was provided.
        if replay_on_start {
            loop {
                if shutdown.is_cancelled() {
                    return;
                }
                let batch = match run_filter {
                    Some(rid) => db
                        .list_admin_events_for_run_after_admin(&admin, rid, last_sent, 200)
                        .await,
                    None => db.list_admin_events_after_admin(&admin, last_sent, 200).await,
                };
                match batch {
                    Ok(rows) if rows.is_empty() => break,
                    Ok(rows) => {
                        let count = rows.len();
                        for row in rows {
                            if shutdown.is_cancelled() {
                                return;
                            }
                            if row.event_id > last_sent {
                                last_sent = row.event_id;
                                if tx_out.send(Ok(encode_sse_event(&row))).await.is_err() {
                                    return;
                                }
                            }
                        }
                        if count < 200 {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        }

        // 2. Live fanout with automatic Postgres DB replay on `RecvError::Lagged` (slow subscribers),
        //    periodic active-admin revocation check, and immediate SIGTERM shutdown exit so
        //    `axum::serve(...).with_graceful_shutdown(...)` never hangs on open SSE clients!
        let mut auth_check = tokio::time::interval(Duration::from_secs(10));
        auth_check.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        auth_check.tick().await;

        loop {
            tokio::select! {
                biased;
                _ = shutdown.cancelled() => return,
                _ = auth_check.tick() => {
                    if !matches!(db.verify_active_admin(admin.email()).await, Ok(Some(_))) {
                        return;
                    }
                }
                recv = rx.recv() => match recv {
                    Ok(row) => {
                        if let Some(rid) = run_filter
                            && row.run_id != Some(rid)
                        {
                            continue;
                        }
                        if row.event_id <= last_sent {
                            continue;
                        }
                        if !matches!(db.verify_active_admin(admin.email()).await, Ok(Some(_))) {
                            return;
                        }
                        last_sent = row.event_id;
                        if tx_out.send(Ok(encode_sse_event(&row))).await.is_err() {
                            return;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        if !matches!(db.verify_active_admin(admin.email()).await, Ok(Some(_))) {
                            return;
                        }
                        // Slow subscriber seamlessly catches up from Postgres `admin_events`!
                        loop {
                            let batch = match run_filter {
                                Some(rid) => db
                                    .list_admin_events_for_run_after_admin(&admin, rid, last_sent, 200)
                                    .await,
                                None => db.list_admin_events_after_admin(&admin, last_sent, 200).await,
                            };
                            match batch {
                                Ok(rows) if rows.is_empty() => break,
                                Ok(rows) => {
                                    let count = rows.len();
                                    for row in rows {
                                        if row.event_id > last_sent {
                                            last_sent = row.event_id;
                                            if tx_out.send(Ok(encode_sse_event(&row))).await.is_err() {
                                                return;
                                            }
                                        }
                                    }
                                    if count < 200 {
                                        break;
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => return,
                }
            }
        }
    });

    tokio_stream::wrappers::ReceiverStream::new(rx_out)
}
