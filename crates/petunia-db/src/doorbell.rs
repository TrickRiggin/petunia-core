// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::DbError;
use sqlx::postgres::PgListener;

pub const CHANNEL_RUNS: &str = "petunia_runs";
pub const CHANNEL_SIGNALS: &str = "petunia_signals";
pub const CHANNEL_ADMIN_EVENTS: &str = "petunia_admin_events";
pub const CHANNEL_REVIEWS: &str = "petunia_reviews";
pub const CHANNEL_OUTBOX: &str = "petunia_outbox";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DoorbellEvent {
    Notification { channel: String, payload: String },
    /// Emitted when the dedicated `PgListener` reconnected after a drop.
    /// Callers MUST re-scan Postgres tables because notifications during the gap are lost.
    ResyncRequired,
}

/// Dedicated non-pooled Postgres `LISTEN` connection.
/// `NOTIFY` is strictly a wakeup hint—never the source of truth.
pub struct DbDoorbell {
    listener: PgListener,
}

impl DbDoorbell {
    pub async fn connect(database_url: &str, channels: &[&str]) -> Result<Self, DbError> {
        let mut listener = PgListener::connect(database_url).await?;
        listener.listen_all(channels.iter().copied()).await?;
        Ok(Self { listener })
    }

    /// Uses `try_recv()` so disconnect/reconnect gaps are surfaced as `ResyncRequired`
    /// instead of silently hidden by `recv()`.
    pub async fn next_event(&mut self) -> Result<DoorbellEvent, DbError> {
        match self.listener.try_recv().await? {
            Some(notification) => Ok(DoorbellEvent::Notification {
                channel: notification.channel().to_string(),
                payload: notification.payload().to_string(),
            }),
            None => Ok(DoorbellEvent::ResyncRequired),
        }
    }
}
