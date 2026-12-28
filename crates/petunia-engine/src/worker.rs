// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::executor::RunExecutor;
use crate::tools::ToolExecutor;
use petunia_db::{DbDoorbell, DoorbellEvent, PetuniaDb, CHANNEL_RUNS, CHANNEL_SIGNALS};
use petunia_providers::ProviderRegistry;
use petunia_types::PetuniaConfig;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Mutex, Notify};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};
use uuid::Uuid;

/// Active worker pool backed by Postgres `FOR UPDATE SKIP LOCKED`, a dedicated `PgListener`
/// doorbell, authorized live in-flight cancellation routing + reconnect reconciliation,
/// expired-lease reaping, and bounded SIGTERM step drain.
pub struct WorkerPool {
    db: PetuniaDb,
    config: Arc<PetuniaConfig>,
    providers: Arc<ProviderRegistry>,
    tools: Arc<dyn ToolExecutor>,
    worker_prefix: String,
    active_cancels: Arc<Mutex<HashMap<Uuid, CancellationToken>>>,
}

impl WorkerPool {
    pub fn new(
        db: PetuniaDb,
        config: Arc<PetuniaConfig>,
        providers: Arc<ProviderRegistry>,
        tools: Arc<dyn ToolExecutor>,
        worker_prefix: impl Into<String>,
    ) -> Self {
        Self {
            db,
            config,
            providers,
            tools,
            worker_prefix: worker_prefix.into(),
            active_cancels: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub async fn run_until_shutdown(self, shutdown: CancellationToken) {
        let wakeup = Arc::new(Notify::new());

        // 1. Dedicated non-pooled PgListener doorbell for runs + authorized live cancel signals.
        let doorbell_handle = {
            let db_url = self.db.database_url().to_string();
            let wakeup = wakeup.clone();
            let active_cancels = self.active_cancels.clone();
            let db = self.db.clone();
            let shutdown = shutdown.clone();

            tokio::spawn(async move {
                loop {
                    if shutdown.is_cancelled() {
                        return;
                    }
                    match DbDoorbell::connect(&db_url, &[CHANNEL_RUNS, CHANNEL_SIGNALS]).await {
                        Ok(mut bell) => {
                            // Always rescan queued runs AND active cancel signals after LISTEN!
                            wakeup.notify_waiters();
                            reconcile_active_cancels(&db, &active_cancels).await;

                            loop {
                                tokio::select! {
                                    _ = shutdown.cancelled() => return,
                                    ev = bell.next_event() => match ev {
                                        Ok(DoorbellEvent::Notification { channel, payload }) => {
                                            if channel == CHANNEL_RUNS {
                                                wakeup.notify_waiters();
                                            } else if channel == CHANNEL_SIGNALS
                                                && let Ok(run_id) = Uuid::parse_str(payload.trim())
                                                && let Ok(true) = db.has_authorized_pending_cancel_signal(run_id).await
                                            {
                                                let guard = active_cancels.lock().await;
                                                if let Some(tok) = guard.get(&run_id) {
                                                    tok.cancel();
                                                }
                                            }
                                        }
                                        Ok(DoorbellEvent::ResyncRequired) => {
                                            warn!("PgListener reconnected; rescanning queued runs and active cancellations");
                                            wakeup.notify_waiters();
                                            reconcile_active_cancels(&db, &active_cancels).await;
                                        }
                                        Err(e) => {
                                            warn!(error = %e, "PgListener error; reconnecting");
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            warn!(error = %e, "failed to connect PgListener; retrying in 2s");
                            tokio::select! {
                                _ = shutdown.cancelled() => return,
                                _ = tokio::time::sleep(Duration::from_secs(2)) => {}
                            }
                        }
                    }
                }
            })
        };

        // 2. Expired-lease reaper task.
        let reaper_handle = {
            let db = self.db.clone();
            let wakeup = wakeup.clone();
            let shutdown = shutdown.clone();
            let interval = Duration::from_secs((self.config.worker.lease_seconds / 2).max(5));
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(interval);
                loop {
                    tokio::select! {
                        _ = shutdown.cancelled() => return,
                        _ = ticker.tick() => {
                            match db.reap_expired_leases().await {
                                Ok((requeued, parked)) if requeued > 0 || parked > 0 => {
                                    info!(requeued, parked, "reaped expired leases");
                                    if requeued > 0 {
                                        wakeup.notify_waiters();
                                    }
                                }
                                Ok(_) => {}
                                Err(e) => warn!(error = %e, "lease reaper failed"),
                            }
                        }
                    }
                }
            })
        };

        // 3. Worker consumers.
        let mut worker_handles = Vec::with_capacity(self.config.worker.concurrency);
        for slot in 0..self.config.worker.concurrency {
            let worker_id = format!("{}-slot-{}", self.worker_prefix, slot);
            let db = self.db.clone();
            let config = self.config.clone();
            let providers = self.providers.clone();
            let tools = self.tools.clone();
            let wakeup = wakeup.clone();
            let active_cancels = self.active_cancels.clone();
            let shutdown = shutdown.clone();

            worker_handles.push(tokio::spawn(async move {
                let executor = RunExecutor::new(db.clone(), config.clone(), providers, tools);
                let poll_interval = Duration::from_secs(config.worker.poll_fallback_seconds);

                loop {
                    if shutdown.is_cancelled() {
                        return;
                    }
                    match db
                        .claim_next_primary_run(&worker_id, config.worker.lease_seconds)
                        .await
                    {
                        Ok(Some(lease)) => {
                            let run_id = lease.run_id;
                            let cancel_tok = CancellationToken::new();
                            {
                                let mut guard = active_cancels.lock().await;
                                guard.insert(run_id, cancel_tok.clone());
                            }

                            // Reconcile once right after registration in case a cancel arrived
                            // between claim and registration.
                            if let Ok(true) = db.has_authorized_pending_cancel_signal(run_id).await {
                                cancel_tok.cancel();
                            }

                            let outcome = executor
                                .execute_claimed_run(lease.clone(), cancel_tok, shutdown.clone())
                                .await;

                            {
                                let mut guard = active_cancels.lock().await;
                                guard.remove(&run_id);
                            }

                            match outcome {
                                Ok(o) => info!(%run_id, ?o, "run finished"),
                                Err(e) => {
                                    warn!(%run_id, error = %e, "unrecoverable run error; transitioning run to failed");
                                    let _ = db
                                        .fail_run_fenced(
                                            &lease,
                                            lease.turn_count,
                                            &json!({"code": "engine_error", "message": e.to_string()}),
                                        )
                                        .await;
                                }
                            }
                            continue;
                        }
                        Ok(None) => {
                            tokio::select! {
                                _ = shutdown.cancelled() => return,
                                _ = wakeup.notified() => {}
                                _ = tokio::time::sleep(poll_interval) => {}
                            }
                        }
                        Err(e) => {
                            warn!(%worker_id, error = %e, "claim loop error");
                            tokio::select! {
                                _ = shutdown.cancelled() => return,
                                _ = tokio::time::sleep(Duration::from_secs(1)) => {}
                            }
                        }
                    }
                }
            }));
        }

        // Wait for shutdown signal, then wait bounded drain period for workers to finish current step.
        shutdown.cancelled().await;
        let drain_limit = Duration::from_secs(self.config.server.graceful_drain_seconds);
        let _ = tokio::time::timeout(drain_limit, async {
            for h in worker_handles {
                let _ = h.await;
            }
        })
        .await;

        doorbell_handle.abort();
        reaper_handle.abort();
    }
}

/// Checks Postgres for authorized pending cancel signals across every locally running run.
/// Called on initial `PgListener` connect and after every reconnect (`ResyncRequired`).
async fn reconcile_active_cancels(
    db: &PetuniaDb,
    active_cancels: &Arc<Mutex<HashMap<Uuid, CancellationToken>>>,
) {
    let entries: Vec<(Uuid, CancellationToken)> = {
        let guard = active_cancels.lock().await;
        guard.iter().map(|(id, tok)| (*id, tok.clone())).collect()
    };

    for (run_id, tok) in entries {
        if !tok.is_cancelled()
            && let Ok(true) = db.has_authorized_pending_cancel_signal(run_id).await
        {
            tok.cancel();
        }
    }
}
