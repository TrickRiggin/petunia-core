// SPDX-License-Identifier: MIT OR Apache-2.0

use axum::{routing::get, Json, Router};
use clap::{Parser, Subcommand, ValueEnum};
use petunia_db::PetuniaDb;
use petunia_engine::{NoopToolExecutor, WorkerPool};
use petunia_providers::{
    AnthropicMessagesProvider, GoogleGeminiProvider, OpenAiResponsesProvider, ProviderRegistry,
};
use petunia_types::{PetuniaConfig, ServerRole};
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use tracing::info;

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
        Commands::Serve {
            config: config_path,
            database_url,
            role,
        } => {
            let raw = std::fs::read_to_string(&config_path)?;
            let mut cfg = PetuniaConfig::from_toml_str(&raw)?;
            if let Some(r) = role {
                cfg.server.role = r.into();
            }
            let cfg = Arc::new(cfg);

            let db = PetuniaDb::connect(&database_url, &cfg.database).await?;
            db.verify_schema_current().await?;

            let shutdown = CancellationToken::new();
            let sig_tok = shutdown.clone();
            tokio::spawn(async move {
                wait_for_shutdown_signal().await;
                info!("shutdown signal received; starting step-level graceful drain");
                sig_tok.cancel();
            });

            let mut tasks = Vec::new();

            if matches!(cfg.server.role, ServerRole::All | ServerRole::Api) {
                let bind = cfg.server.bind_addr.clone();
                let api_shutdown = shutdown.clone();
                tasks.push(tokio::spawn(async move {
                    let app = Router::new()
                        .route("/health", get(|| async { Json(json!({"status": "ok"})) }));
                    let listener = tokio::net::TcpListener::bind(&bind)
                        .await
                        .expect("failed to bind HTTP listener");
                    info!(%bind, "HTTP server listening");
                    let _ = axum::serve(listener, app)
                        .with_graceful_shutdown(async move { api_shutdown.cancelled().await })
                        .await;
                }));
            }

            if matches!(cfg.server.role, ServerRole::All | ServerRole::Worker) {
                let providers = Arc::new(build_providers_from_env()?);
                let tools = Arc::new(NoopToolExecutor);
                let worker_prefix = format!("petunia-{}", uuid::Uuid::now_v7().simple());
                let pool = WorkerPool::new(db, cfg.clone(), providers, tools, worker_prefix);
                let worker_shutdown = shutdown.clone();
                tasks.push(tokio::spawn(async move {
                    pool.run_until_shutdown(worker_shutdown).await;
                }));
            }

            for t in tasks {
                let _ = t.await;
            }
            info!("petunia-core exited cleanly");
        }
    }

    Ok(())
}

fn build_providers_from_env() -> Result<ProviderRegistry, Box<dyn std::error::Error>> {
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .build()?;
    let mut reg = ProviderRegistry::new();

    if let Ok(key) = std::env::var("OPENAI_API_KEY")
        && !key.trim().is_empty() {
            reg.register(Arc::new(OpenAiResponsesProvider::openai(
                client.clone(),
                key,
            )));
        }
    if let Ok(key) = std::env::var("OPENROUTER_API_KEY")
        && !key.trim().is_empty() {
            reg.register(Arc::new(OpenAiResponsesProvider::openrouter(
                client.clone(),
                key,
            )));
        }
    if let Ok(key) = std::env::var("ANTHROPIC_API_KEY")
        && !key.trim().is_empty() {
            reg.register(Arc::new(AnthropicMessagesProvider::new(
                client.clone(),
                key,
            )));
        }
    if let Ok(key) = std::env::var("GEMINI_API_KEY")
        && !key.trim().is_empty() {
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
