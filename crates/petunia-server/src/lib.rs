// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod admin_auth;
pub mod governance;
pub mod sse;

pub use admin_auth::*;
pub use governance::*;
pub use sse::*;

use axum::routing::get;
use axum::{Json, Router};
use petunia_channels::{http_intake_router, teams_bot_router, HttpIntakeState, TeamsBotState};
use petunia_compat_hermes::{compat_router, CompatHermesState};
use petunia_db::PetuniaDb;
use serde_json::json;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use tower_http::compression::CompressionLayer;

pub struct ServerComponents {
    pub db: PetuniaDb,
    pub admin_auth: AdminAuth,
    pub event_bus: AdminEventBus,
    pub shutdown: CancellationToken,
    pub embedded_ui_enabled: bool,
    pub http_intake: Option<Arc<HttpIntakeState>>,
    pub teams_bot: Option<Arc<TeamsBotState>>,
    pub compat_hermes: Option<Arc<CompatHermesState>>,
}

/// Composes the full production HTTP router (`SPEC.md` §§8, 9):
/// - Unauthenticated liveness `GET /health`
/// - **Uncompressed** durable Governance SSE (`/v1/admin/events`, `/v1/admin/runs/{id}/events`)
///   mounted strictly OUTSIDE `CompressionLayer` so SSE frames are NEVER buffered by `tower-http`!
/// - Gzip-compressed Governance JSON API, embedded Preact SPA (`/admin/*`), optional HTTP intake
///   (`POST /v1/requests`), optional Teams Bot webhook (`POST /v1/webhooks/teams-bot`), and
///   optional `--compat-hermes` v1.1.1 drop-in shim!
pub fn build_app_router(components: ServerComponents) -> Router {
    let sse_state = Arc::new(SseState {
        db: components.db.clone(),
        auth: components.admin_auth.clone(),
        bus: components.event_bus,
        shutdown: components.shutdown,
    });
    let gov_state = Arc::new(GovernanceState {
        db: components.db,
        auth: components.admin_auth,
        embedded_ui_enabled: components.embedded_ui_enabled,
    });

    // Routes compressed with gzip (JSON API, static UI, intake, webhooks, compat shim).
    let mut compressed = governance_api_and_ui_router(gov_state);
    if let Some(intake) = components.http_intake {
        compressed = compressed.merge(http_intake_router(intake));
    }
    if let Some(teams) = components.teams_bot {
        compressed = compressed.merge(teams_bot_router(teams));
    }
    if let Some(compat) = components.compat_hermes {
        compressed = compressed.merge(compat_router(compat));
    } else {
        // When compat_router isn't mounted, expose unauthenticated liveness `/health`.
        compressed =
            compressed.route("/health", get(|| async { Json(json!({"status": "ok"})) }));
    }
    let compressed = compressed.layer(CompressionLayer::new());

    // Merge uncompressed SSE routes at top level so `CompressionLayer` NEVER wraps SSE!
    Router::new()
        .merge(governance_sse_router(sse_state))
        .merge(compressed)
}
