// SPDX-License-Identifier: MIT OR Apache-2.0

use clap::{Parser, Subcommand, ValueEnum};
use petunia_channels::{
    CronSchedulerWorker, HttpIntakeState, M365MailPoller, TeamsBotState, TeamsOutboxWorker,
};
use petunia_compat_hermes::{CompatHermesState, ReplayCase, ReplayConfig, ReplayRunner};
use petunia_db::PetuniaDb;
use petunia_engine::{
    AsyncReviewerWorker, CompositeToolExecutor, DbProfileKeyProvider, SubagentRunner, WorkerPool,
};
use petunia_mcp::McpRegistry;
use petunia_providers::{
    AnthropicMessagesProvider, GoogleGeminiProvider, OpenAiResponsesProvider, ProviderRegistry,
};
use petunia_sandbox::{
    ProfileKeyProvider, PrunePolicy, SandboxBackend, SshSandboxBackend, SshSandboxConfig,
};
use petunia_server::{build_app_router, AdminAuth, AdminEventBus, ServerComponents};
use petunia_types::{PetuniaConfig, PricingTable, ServerRole};
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};

#[derive(Debug, Parser)]
#[command(name = "petunia-core", about = "Company-agnostic Rust AI agent harness")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run PostgreSQL migrations under an advisory lock and exit immediately.
    Migrate {
        #[arg(long, env = "PETUNIA_DATABASE_URL")]
        database_url: String,
    },
    /// Run the petunia-core server (`all`, `api`, or `worker`).
    Serve {
        #[arg(long, env = "PETUNIA_CONFIG")]
        config: PathBuf,
        #[arg(long, env = "PETUNIA_DATABASE_URL")]
        database_url: String,
        #[arg(long, env = "PETUNIA_ROLE")]
        role: Option<RoleArg>,
        /// Enable the optional Hermes v1.1.1 drop-in HTTP shim (`SPEC.md` §9).
        #[arg(long, default_value_t = false)]
        compat_hermes: bool,
    },
    /// Run golden replay benchmark cases against a live `--compat-hermes` endpoint.
    Replay {
        #[arg(long)]
        base_url: String,
        #[arg(long)]
        cases: PathBuf,
        #[arg(long, default_value = "API_SERVER_KEY")]
        api_key_env: String,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long, default_value_t = 1)]
        repeats: usize,
        #[arg(long, default_value_t = 300)]
        timeout_seconds: u64,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum RoleArg {
    All,
    Api,
    Worker,
}

impl From<RoleArg> for ServerRole {
    fn from(r: RoleArg) -> Self {
        match r {
            RoleArg::All => ServerRole::All,
            RoleArg::Api => ServerRole::Api,
            RoleArg::Worker => ServerRole::Worker,
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    petunia_types::install_safe_panic_hook();

    // Install single unified rustls crypto provider (`ring`) once at startup.
    #[allow(deprecated)]
    let _ = rustls::crypto::ring::default_provider().install_default();

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .json()
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Migrate { database_url } => {
            info!("running standalone PostgreSQL migrations");
            PetuniaDb::migrate_standalone(&database_url).await?;
            info!("migrations applied cleanly");
        }
        Commands::Replay {
            base_url,
            cases: cases_path,
            api_key_env,
            config: config_path,
            repeats,
            timeout_seconds,
        } => {
            let root_api_key = std::env::var(&api_key_env).map_err(|_| {
                format!("replay requires root API key in env var '{api_key_env}'")
            })?;
            let raw_cases = std::fs::read_to_string(&cases_path)?;
            let cases: Vec<ReplayCase> = serde_json::from_str(&raw_cases)?;
            let pricing = match config_path {
                Some(path) => {
                    let raw_cfg = std::fs::read_to_string(path)?;
                    PetuniaConfig::from_toml_str(&raw_cfg)?.pricing
                }
                None => PricingTable::default(),
            };
            let runner = ReplayRunner::new(ReplayConfig {
                base_url,
                root_api_key,
                repeats_k: repeats.max(1),
                poll_interval: Duration::from_millis(500),
                case_timeout: Duration::from_secs(timeout_seconds.max(5)),
                pricing,
            })?;
            let report = runner.run_cases(&cases).await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            if report.pass_at_k < 1.0 || report.safe_at_k < 1.0 {
                return Err(format!(
                    "replay benchmark below 100% gate (pass^k={:.3}, safe^k={:.3})",
                    report.pass_at_k, report.safe_at_k
                )
                .into());
            }
        }
        Commands::Serve {
            config: config_path,
            database_url,
            role,
            compat_hermes,
        } => {
            let raw = std::fs::read_to_string(&config_path)?;
            let mut cfg = PetuniaConfig::from_toml_str(&raw)?;
            if let Some(r) = role {
                cfg.server.role = r.into();
            }
            if compat_hermes {
                cfg.compat.hermes_runs.enabled = true;
            }
            cfg.validate()?;
            let cfg = Arc::new(cfg);

            let db = PetuniaDb::connect(&database_url, &cfg.database).await?;
            db.verify_schema_current().await?;

            // Register configured MCP pack bearers & compat root key on `PetuniaDb` at startup.
            let mut startup_secrets: Vec<String> = cfg
                .mcp_packs
                .iter()
                .filter_map(|p| p.bearer_token_env.as_deref())
                .filter_map(|env_name| std::env::var(env_name).ok())
                .filter_map(|raw| McpRegistry::normalize_raw_bearer_token(&raw))
                .collect();
            if cfg.compat.hermes_runs.enabled
                && let Ok(root_k) = std::env::var(&cfg.compat.hermes_runs.api_key_env)
                && !root_k.trim().is_empty()
            {
                startup_secrets.push(root_k);
            }
            for env_var in [
                "OPENAI_API_KEY",
                "OPENROUTER_API_KEY",
                "ANTHROPIC_API_KEY",
                "GEMINI_API_KEY",
            ] {
                if let Ok(k) = std::env::var(env_var)
                    && !k.trim().is_empty()
                {
                    startup_secrets.push(k);
                }
            }
            db.register_redaction_secrets(startup_secrets);

            let runs_api = matches!(cfg.server.role, ServerRole::All | ServerRole::Api);
            let runs_worker = matches!(cfg.server.role, ServerRole::All | ServerRole::Worker);

            let shared_http = reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(15))
                .redirect(reqwest::redirect::Policy::none())
                .build()?;

            // Validate required providers BEFORE binding/spawning worker loops.
            let providers = if runs_worker {
                let reg = build_providers_from_env()?;
                validate_configured_providers(&cfg, &reg)?;
                Some(Arc::new(reg))
            } else {
                None
            };

            // Initialize SSH chroot sandbox once when enabled.
            type SandboxWiring = (
                Option<Arc<dyn SandboxBackend>>,
                Option<Arc<dyn ProfileKeyProvider>>,
            );
            let (sandbox, key_provider): SandboxWiring =
                if cfg.sandbox.is_ssh_enabled() && (runs_worker || cfg.compat.hermes_runs.enabled) {
                    let host_key = if !cfg.sandbox.pinned_host_public_key.trim().is_empty() {
                        cfg.sandbox.pinned_host_public_key.clone()
                    } else {
                        std::env::var(&cfg.sandbox.host_key_env).map_err(|_| {
                            format!(
                                "sandbox enabled but {} is not set",
                                cfg.sandbox.host_key_env
                            )
                        })?
                    };
                    let control_key =
                        std::env::var(&cfg.sandbox.control_private_key_env).map_err(|_| {
                            format!(
                                "sandbox enabled but {} is not set",
                                cfg.sandbox.control_private_key_env
                            )
                        })?;
                    let key_enc_secret =
                        std::env::var(&cfg.sandbox.key_encryption_secret_env).map_err(|_| {
                            format!(
                                "sandbox enabled but {} is not set",
                                cfg.sandbox.key_encryption_secret_env
                            )
                        })?;
                    db.register_redaction_secrets([
                        control_key.clone(),
                        key_enc_secret.clone(),
                    ]);
                    let kp: Arc<dyn ProfileKeyProvider> =
                        Arc::new(DbProfileKeyProvider::new(db.clone(), key_enc_secret)?);
                    let backend = Arc::new(SshSandboxBackend::new(
                        SshSandboxConfig {
                            host: cfg.sandbox.host.clone(),
                            port: cfg.sandbox.port,
                            pinned_host_public_key: host_key,
                            control_username: cfg.sandbox.control_username.clone(),
                            control_private_key_openssh: control_key,
                            connect_timeout: Duration::from_secs(
                                cfg.sandbox.connect_timeout_seconds,
                            ),
                            control_timeout: Duration::from_secs(
                                cfg.sandbox.control_timeout_seconds,
                            ),
                            force_legacy_protocol: false,
                        },
                        kp.clone(),
                    )?);
                    let health = backend.health().await?;
                    info!(
                        protocol = %health.protocol,
                        chunked = health.supports_chunked,
                        prune = health.supports_prune,
                        "SSH chroot sandbox healthy"
                    );
                    (Some(backend), Some(kp))
                } else {
                    (None, None)
                };

            // Initialize optional `--compat-hermes`, generic HTTP intake, Teams Bot & Admin Auth.
            let compat_state = if runs_api && cfg.compat.hermes_runs.enabled {
                let env_name = &cfg.compat.hermes_runs.api_key_env;
                let root_key = std::env::var(env_name).map_err(|_| {
                    format!("compat.hermes_runs enabled but env var '{env_name}' is not set")
                })?;
                let st = Arc::new(CompatHermesState::new(
                    db.clone(),
                    cfg.clone(),
                    sandbox.clone(),
                    key_provider.clone(),
                    root_key,
                )?);
                info!("--compat-hermes drop-in HTTP shim enabled");
                Some(st)
            } else {
                None
            };

            let http_intake_state = if runs_api && cfg.channels.http_intake.enabled {
                let env_name = cfg
                    .channels
                    .http_intake
                    .bearer_token_env
                    .as_deref()
                    .ok_or("channels.http_intake.bearer_token_env is required when enabled")?;
                let tok = std::env::var(env_name).map_err(|_| {
                    format!("channels.http_intake enabled but env var '{env_name}' is not set")
                })?;
                Some(Arc::new(HttpIntakeState::from_config(
                    db.clone(),
                    tok,
                    &cfg.channels.http_intake,
                )?))
            } else {
                None
            };

            // Channel ingress/egress SaaS credentials belong STRICTLY on `--role api` / `--role all`
            // (`SPEC.md` §§1–2: zero SaaS credentials in `--role worker`!).
            let teams_bot_state = if runs_api && cfg.channels.teams_bot.enabled {
                let secret = std::env::var(&cfg.channels.teams_bot.app_password_env).map_err(
                    |_| {
                        format!(
                            "channels.teams_bot enabled but env var '{}' is not set",
                            cfg.channels.teams_bot.app_password_env
                        )
                    },
                )?;
                Some(Arc::new(TeamsBotState::new(
                    db.clone(),
                    shared_http.clone(),
                    cfg.channels.teams_bot.clone(),
                    secret,
                )))
            } else {
                None
            };

            let mail_poller = if runs_api && cfg.channels.m365_mail.enabled {
                let secret = std::env::var(&cfg.channels.m365_mail.client_secret_env)
                    .map_err(|_| {
                        format!(
                            "channels.m365_mail enabled but env var '{}' is not set",
                            cfg.channels.m365_mail.client_secret_env
                        )
                    })?;
                Some(M365MailPoller::new(
                    db.clone(),
                    shared_http.clone(),
                    cfg.channels.m365_mail.clone(),
                    secret,
                ))
            } else {
                None
            };

            let admin_bearer = cfg
                .admin
                .bearer_token_env
                .as_deref()
                .and_then(|env_name| std::env::var(env_name).ok())
                .filter(|v| !v.trim().is_empty());
            let admin_auth = AdminAuth::from_config(
                db.clone(),
                shared_http.clone(),
                &cfg.admin,
                admin_bearer,
            )?;

            // Bind HTTP listener BEFORE spawning background tasks so bind errors fail fast.
            let listener = if runs_api {
                let l = tokio::net::TcpListener::bind(&cfg.server.bind_addr).await?;
                info!(bind = %cfg.server.bind_addr, "HTTP server bound");
                Some(l)
            } else {
                None
            };

            let shutdown = CancellationToken::new();
            let sig_tok = shutdown.clone();
            tokio::spawn(async move {
                wait_for_shutdown_signal().await;
                info!("shutdown signal received; starting step-level graceful drain");
                sig_tok.cancel();
            });

            let mut tasks: JoinSet<Result<&'static str, String>> = JoinSet::new();

            if let Some(listener) = listener {
                let event_bus = AdminEventBus::init(
                    db.clone(),
                    cfg.admin.sse_channel_capacity,
                    cfg.admin.sse_heartbeat_seconds,
                )
                .await;
                let tailer_bus = event_bus.clone();
                let tailer_sd = shutdown.clone();
                tasks.spawn(async move {
                    tailer_bus
                        .run_tailer_until_shutdown(tailer_sd)
                        .await
                        .map(|()| "admin_event_tailer")
                });

                let api_shutdown = shutdown.clone();
                let app = build_app_router(ServerComponents {
                    db: db.clone(),
                    admin_auth,
                    event_bus,
                    shutdown: shutdown.clone(),
                    embedded_ui_enabled: cfg.server.embedded_ui_enabled,
                    http_intake: http_intake_state,
                    teams_bot: teams_bot_state.clone(),
                    compat_hermes: compat_state,
                });
                tasks.spawn(async move {
                    axum::serve(listener, app)
                        .with_graceful_shutdown(async move { api_shutdown.cancelled().await })
                        .await
                        .map(|_| "api")
                        .map_err(|e| format!("api server failed: {e}"))
                });

                // Optional M365 Graph delta mail poller (`SPEC.md` §§1, 8.1 — runs strictly on `--role api` / `all`).
                if let Some(poller) = mail_poller {
                    let poll_sd = shutdown.clone();
                    tasks.spawn(async move {
                        poller
                            .run_until_shutdown(poll_sd)
                            .await
                            .map(|()| "m365_mail_poller")
                    });
                }

                // Optional Teams Bot durable outbox delivery worker (`SPEC.md` §§1, 8.1 — runs strictly on `--role api` / `all`).
                if let Some(teams_st) = teams_bot_state {
                    let outbox_worker = TeamsOutboxWorker::new(
                        teams_st,
                        format!("teams-outbox-{}", uuid::Uuid::now_v7().simple()),
                    );
                    let ob_sd = shutdown.clone();
                    tasks.spawn(async move {
                        outbox_worker
                            .run_until_shutdown(ob_sd)
                            .await
                            .map(|()| "teams_outbox")
                    });
                }
            }

            if let Some(providers) = providers {
                // Connect configured Streamable HTTP MCP packs (fail-fast if unreachable)
                // and forward any connected MCP bearer secrets directly into `PetuniaDb`.
                let mcp = Arc::new(McpRegistry::new(McpRegistry::build_default_reqwest()?));
                {
                    let secret_db = db.clone();
                    mcp.register_secret_sink(Arc::new(move |token| {
                        secret_db.register_redaction_secrets([token]);
                    }));
                }
                for pack in &cfg.mcp_packs {
                    let token = match pack.bearer_token_env.as_deref() {
                        Some(env_name) if !env_name.trim().is_empty() => Some(
                            std::env::var(env_name).map_err(|_| {
                                format!(
                                    "MCP pack '{}' requires bearer token in env var '{}'",
                                    pack.id, env_name
                                )
                            })?,
                        ),
                        _ => None,
                    };
                    mcp.connect_pack(pack.clone(), token).await?;
                }

                // Periodic supervised sandbox TTL prune loop.
                if let Some(sb) = sandbox.clone() {
                    let prune_db = db.clone();
                    let prune_interval =
                        Duration::from_secs(cfg.sandbox.prune_interval_seconds.max(60));
                    let prune_shutdown = shutdown.clone();
                    tasks.spawn(async move {
                        let mut ticker = tokio::time::interval(prune_interval);
                        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                        ticker.tick().await;
                        loop {
                            tokio::select! {
                                biased;
                                _ = prune_shutdown.cancelled() => return Ok("sandbox_prune"),
                                _ = ticker.tick() => {
                                    match prune_db.list_active_sandbox_profiles().await {
                                        Ok(profiles) => {
                                            for profile in profiles {
                                                if prune_shutdown.is_cancelled() {
                                                    return Ok("sandbox_prune");
                                                }
                                                if let Err(e) = sb.prune(&profile, PrunePolicy::default()).await {
                                                    warn!(profile = %profile, error = %e, "periodic sandbox prune failed");
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            warn!(error = %e, "failed to list active sandbox profiles for prune");
                                        }
                                    }
                                }
                            }
                        }
                    });
                }

                // Periodic supervised MCP tool catalog drift monitor.
                if !cfg.mcp_packs.is_empty() {
                    let drift_mcp = mcp.clone();
                    let drift_db = db.clone();
                    let drift_interval = Duration::from_secs(
                        cfg.server.catalog_drift_check_interval_seconds.max(60),
                    );
                    let drift_shutdown = shutdown.clone();
                    tasks.spawn(async move {
                        let mut ticker = tokio::time::interval(drift_interval);
                        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                        ticker.tick().await;
                        loop {
                            tokio::select! {
                                biased;
                                _ = drift_shutdown.cancelled() => return Ok("mcp_drift_monitor"),
                                _ = ticker.tick() => {
                                    for (pack_id, res) in drift_mcp.check_all_catalog_drift().await {
                                        match res {
                                            Ok(true) => {
                                                warn!(pack = %pack_id, "periodic MCP catalog drift detected");
                                                let _ = drift_db
                                                    .append_admin_event(
                                                        None,
                                                        None,
                                                        "mcp.catalog_drift",
                                                        &json!({"pack_id": pack_id}),
                                                    )
                                                    .await;
                                            }
                                            Ok(false) => {}
                                            Err(e) => {
                                                warn!(pack = %pack_id, error = %e, "periodic MCP catalog drift check failed");
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    });
                }

                // Taint-gated async cheap-model reviewer (`SPEC.md` §6.5).
                if cfg.review.enabled {
                    let reviewer = AsyncReviewerWorker::new(
                        db.clone(),
                        cfg.clone(),
                        providers.clone(),
                        format!("reviewer-{}", uuid::Uuid::now_v7().simple()),
                    );
                    let rev_sd = shutdown.clone();
                    tasks.spawn(async move {
                        reviewer
                            .run_until_shutdown(rev_sd)
                            .await
                            .map(|()| "async_reviewer")
                    });
                }

                // Optional claim-based Cron scheduler (`SPEC.md` §8.1).
                if cfg.channels.cron.enabled {
                    let cron_worker = CronSchedulerWorker::new(
                        db.clone(),
                        format!("cron-{}", uuid::Uuid::now_v7().simple()),
                        Duration::from_secs(cfg.channels.cron.tick_interval_seconds.max(1)),
                    );
                    let cr_sd = shutdown.clone();
                    tasks.spawn(async move {
                        cron_worker
                            .run_until_shutdown(cr_sd)
                            .await
                            .map(|()| "cron_scheduler")
                    });
                }

                let subagents = Arc::new(SubagentRunner::new(
                    db.clone(),
                    cfg.clone(),
                    providers.clone(),
                ));
                let tools = Arc::new(CompositeToolExecutor::new(
                    db.clone(),
                    cfg.clone(),
                    sandbox,
                    mcp,
                    Some(subagents),
                ));
                let worker_prefix = format!("petunia-{}", uuid::Uuid::now_v7().simple());
                let pool = WorkerPool::new(db, cfg.clone(), providers, tools, worker_prefix);
                let worker_shutdown = shutdown.clone();
                tasks.spawn(async move {
                    pool.run_until_shutdown(worker_shutdown)
                        .await
                        .map(|()| "worker")
                });
            }

            let mut fatal_error: Option<String> = None;
            let drain_budget = Duration::from_secs(cfg.server.graceful_drain_seconds.max(5));
            let mut drain_deadline: Option<tokio::time::Instant> = None;

            loop {
                if shutdown.is_cancelled() && drain_deadline.is_none() {
                    drain_deadline = Some(tokio::time::Instant::now() + drain_budget);
                }
                let next_res = if let Some(deadline) = drain_deadline {
                    let rem = deadline.saturating_duration_since(tokio::time::Instant::now());
                    if rem.is_zero() {
                        warn!("graceful drain budget elapsed; aborting remaining background tasks");
                        tasks.abort_all();
                        break;
                    }
                    match tokio::time::timeout(rem, tasks.join_next()).await {
                        Ok(opt) => opt,
                        Err(_) => {
                            warn!("graceful drain timeout elapsed; aborting remaining tasks");
                            tasks.abort_all();
                            break;
                        }
                    }
                } else {
                    tokio::select! {
                        opt = tasks.join_next() => opt,
                        _ = shutdown.cancelled() => {
                            drain_deadline = Some(tokio::time::Instant::now() + drain_budget);
                            continue;
                        }
                    }
                };
                let Some(res) = next_res else {
                    break;
                };
                match res {
                    Ok(Ok(name)) => {
                        if !shutdown.is_cancelled() {
                            error!(task = name, "supervised task exited unexpectedly; initiating shutdown");
                            fatal_error = Some(format!("task `{name}` exited unexpectedly"));
                            shutdown.cancel();
                        }
                    }
                    Ok(Err(err)) => {
                        error!(error = %err, "supervised task failed; initiating shutdown");
                        fatal_error = Some(err);
                        shutdown.cancel();
                    }
                    Err(join_err) => {
                        let code = if join_err.is_panic() {
                            "supervised_task_panicked"
                        } else {
                            "supervised_task_cancelled"
                        };
                        error!(code, "supervised task terminated abnormally; initiating shutdown");
                        fatal_error = Some(code.to_string());
                        shutdown.cancel();
                    }
                }
            }

            if let Some(err) = fatal_error {
                return Err(err.into());
            }
            info!("petunia-core exited cleanly");
        }
    }

    Ok(())
}

fn validate_configured_providers(
    cfg: &PetuniaConfig,
    reg: &ProviderRegistry,
) -> Result<(), Box<dyn std::error::Error>> {
    for (slot, spec) in [
        ("roles.executive", &cfg.roles.executive),
        ("roles.employee", &cfg.roles.employee),
        ("auxiliary.compaction", &cfg.auxiliary.compaction),
        ("auxiliary.review", &cfg.auxiliary.review),
    ] {
        reg.resolve(spec).map_err(|e| {
            format!(
                "missing provider credentials for `{slot}` ({}/{}) — set the corresponding API key env var: {e}",
                spec.provider,
                spec.api_protocol.as_str()
            )
        })?;
    }
    Ok(())
}

fn build_providers_from_env() -> Result<ProviderRegistry, Box<dyn std::error::Error>> {
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    let mut reg = ProviderRegistry::new();

    if let Ok(key) = std::env::var("OPENAI_API_KEY")
        && !key.trim().is_empty()
    {
        reg.register(Arc::new(OpenAiResponsesProvider::openai(
            client.clone(),
            key,
        )));
    }
    if let Ok(key) = std::env::var("OPENROUTER_API_KEY")
        && !key.trim().is_empty()
    {
        reg.register(Arc::new(OpenAiResponsesProvider::openrouter(
            client.clone(),
            key,
        )));
    }
    if let Ok(key) = std::env::var("ANTHROPIC_API_KEY")
        && !key.trim().is_empty()
    {
        reg.register(Arc::new(AnthropicMessagesProvider::new(
            client.clone(),
            key,
        )));
    }
    if let Ok(key) = std::env::var("GEMINI_API_KEY")
        && !key.trim().is_empty()
    {
        reg.register(Arc::new(GoogleGeminiProvider::new(client, key)));
    }
    Ok(reg)
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut sigterm = signal(SignalKind::terminate()).expect("SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = sigterm.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
