// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::executor::RunExecutor;
use crate::tools::ToolExecutor;
use petunia_db::{DbDoorbell, DoorbellEvent, PetuniaDb, CHANNEL_RUNS, CHANNEL_SIGNALS};
use petunia_providers::ProviderRegistry;
use petunia_types::{
    normalize_bearer_secret, redact_sensitive_text_with_secrets, PetuniaConfig,
};
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Mutex, Notify};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};
use uuid::Uuid;

/// Active worker pool backed by Postgres `FOR UPDATE SKIP LOCKED`, a dedicated `PgListener`
/// doorbell, revocable authorized live cancellation wakeups + reconnect reconciliation,
/// expired-lease reaping, supervised worker `JoinSet`, and bounded SIGTERM step drain.
pub struct WorkerPool {
    db: PetuniaDb,
    config: Arc<PetuniaConfig>,
    providers: Arc<ProviderRegistry>,
    tools: Arc<dyn ToolExecutor>,
    worker_prefix: String,
    active_cancels: Arc<Mutex<HashMap<Uuid, Arc<Notify>>>>,
}

impl WorkerPool {
    pub fn new(
        db: PetuniaDb,
        config: Arc<PetuniaConfig>,
        providers: Arc<ProviderRegistry>,
        tools: Arc<dyn ToolExecutor>,
        worker_prefix: impl Into<String>,
    ) -> Self {
        petunia_types::install_safe_panic_hook();
        let mut env_secrets = Vec::new();
        for pack in &config.mcp_packs {
            let mut keys = pack.locked_argument_keys.clone();
            if pack.ownership_mode == petunia_types::OwnershipMode::BrokerPassthrough
                && !keys.iter().any(|k| k == "context_handle")
            {
                keys.push("context_handle".to_string());
            }
            db.register_pack_locked_argument_keys(&pack.id, keys);
            if let Some(env_name) = pack.bearer_token_env.as_deref()
                && let Ok(raw) = std::env::var(env_name)
                && let Some(norm) = normalize_bearer_secret(&raw)
            {
                env_secrets.push(norm);
            }
        }
        db.register_redaction_secrets(env_secrets);
        Self {
            db,
            config,
            providers,
            tools,
            worker_prefix: worker_prefix.into(),
            active_cancels: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Runs the worker pool until `shutdown` is triggered, OR returns `Err(...)` immediately if
    /// any worker task exits or panics unexpectedly so the supervisor can fail loudly instead of
    /// serving `/health` with dead workers.
    pub async fn run_until_shutdown(self, shutdown: CancellationToken) -> Result<(), String> {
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
                                                if let Some(notify) = guard.get(&run_id) {
                                                    notify.notify_waiters();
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

        // 3. Continuously supervised worker consumers in a JoinSet.
        let mut worker_set: JoinSet<String> = JoinSet::new();
        for slot in 0..self.config.worker.concurrency {
            let worker_id = format!("{}-slot-{}", self.worker_prefix, slot);
            let db = self.db.clone();
            let config = self.config.clone();
            let providers = self.providers.clone();
            let tools = self.tools.clone();
            let wakeup = wakeup.clone();
            let active_cancels = self.active_cancels.clone();
            let shutdown = shutdown.clone();

            worker_set.spawn(async move {
                let executor = RunExecutor::new(db.clone(), config.clone(), providers, tools.clone());
                let poll_interval = Duration::from_secs(config.worker.poll_fallback_seconds);

                loop {
                    if shutdown.is_cancelled() {
                        return worker_id;
                    }
                    // Ensure `db.redaction_secrets()` has every live MCP pack secret BEFORE
                    // `claim_next_primary_run` materializes `initial_user_message` into `transcripts`.
                    db.register_redaction_secrets(tools.redaction_secrets().await);
                    match db
                        .claim_next_primary_run(&worker_id, config.worker.lease_seconds)
                        .await
                    {
                        Ok(Some(lease)) => {
                            let run_id = lease.run_id;
                            let cancel_notify = Arc::new(Notify::new());
                            {
                                let mut guard = active_cancels.lock().await;
                                guard.insert(run_id, cancel_notify.clone());
                            }

                            if let Ok(true) = db.has_authorized_pending_cancel_signal(run_id).await {
                                cancel_notify.notify_waiters();
                            }

                            let outcome = executor
                                .execute_claimed_run(lease.clone(), cancel_notify, shutdown.clone())
                                .await;

                            {
                                let mut guard = active_cancels.lock().await;
                                guard.remove(&run_id);
                            }

                            match outcome {
                                Ok(o) => info!(%run_id, ?o, "run finished"),
                                Err(e) => {
                                    let mut err_secrets = tools.redaction_secrets().await;
                                    err_secrets.extend(db.redaction_secrets());
                                    let refs: Vec<&str> =
                                        err_secrets.iter().map(String::as_str).collect();
                                    let safe_err =
                                        redact_sensitive_text_with_secrets(&e.to_string(), &refs);
                                    warn!(%run_id, error = %safe_err, "unrecoverable run error; transitioning run to failed");
                                    let _ = db
                                        .fail_run_fenced(
                                            &lease,
                                            lease.turn_count,
                                            &json!({"code": "engine_error", "message": safe_err}),
                                        )
                                        .await;
                                }
                            }
                            continue;
                        }
                        Ok(None) => {
                            tokio::select! {
                                _ = shutdown.cancelled() => return worker_id,
                                _ = wakeup.notified() => {}
                                _ = tokio::time::sleep(poll_interval) => {}
                            }
                        }
                        Err(e) => {
                            warn!(%worker_id, error = %e, "claim loop error");
                            tokio::select! {
                                _ = shutdown.cancelled() => return worker_id,
                                _ = tokio::time::sleep(Duration::from_secs(1)) => {}
                            }
                        }
                    }
                }
            });
        }

        // Continuously observe worker JoinSet while waiting for shutdown so any worker panic
        // triggers immediate pool failure instead of silently wedging a user's queue!
        let mut fatal_worker_err: Option<String> = None;
        loop {
            tokio::select! {
                _ = shutdown.cancelled() => {
                    break;
                }
                joined = worker_set.join_next() => {
                    match joined {
                        Some(Ok(wid)) => {
                            if !shutdown.is_cancelled() {
                                error!(worker_id = %wid, "worker exited unexpectedly; initiating shutdown");
                                fatal_worker_err = Some(format!("worker `{wid}` exited unexpectedly"));
                                shutdown.cancel();
                                break;
                            }
                        }
                        Some(Err(join_err)) => {
                            let code = if join_err.is_panic() {
                                "worker_task_panicked"
                            } else {
                                "worker_task_cancelled"
                            };
                            error!(code, "worker task terminated abnormally; initiating shutdown");
                            fatal_worker_err = Some(code.to_string());
                            shutdown.cancel();
                            break;
                        }
                        None => break,
                    }
                }
            }
        }

        // Wait bounded drain period for remaining workers to finish their current step.
        let drain_limit = Duration::from_secs(self.config.server.graceful_drain_seconds);
        let _ = tokio::time::timeout(drain_limit, async {
            while let Some(res) = worker_set.join_next().await {
                if let Err(join_err) = res {
                    let code = if join_err.is_panic() {
                        "worker_task_panicked_during_drain"
                    } else {
                        "worker_task_cancelled_during_drain"
                    };
                    error!(code, "worker task terminated abnormally during drain");
                    if fatal_worker_err.is_none() {
                        fatal_worker_err = Some(code.to_string());
                    }
                }
            }
        })
        .await;

        worker_set.abort_all();
        doorbell_handle.abort();
        reaper_handle.abort();

        if let Some(err) = fatal_worker_err {
            Err(err)
        } else {
            Ok(())
        }
    }
}

async fn reconcile_active_cancels(
    db: &PetuniaDb,
    active_cancels: &Arc<Mutex<HashMap<Uuid, Arc<Notify>>>>,
) {
    let entries: Vec<(Uuid, Arc<Notify>)> = {
        let guard = active_cancels.lock().await;
        guard.iter().map(|(id, n)| (*id, n.clone())).collect()
    };

    for (run_id, notify) in entries {
        if let Ok(true) = db.has_authorized_pending_cancel_signal(run_id).await {
            notify.notify_waiters();
        }
    }
}
