// SPDX-License-Identifier: MIT OR Apache-2.0

use clap::Parser;
use petunia_pack_m365::{build_m365_router, GraphClient, M365CallerAuth, M365PackConfig};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;
use tracing::info;

#[derive(Debug, Parser)]
#[command(
    name = "petunia-pack-m365",
    about = "Reusable least-privilege Microsoft 365 Streamable HTTP MCP pack"
)]
struct Cli {
    #[arg(long, env = "PETUNIA_M365_CONFIG")]
    config: PathBuf,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    petunia_types::install_safe_panic_hook();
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
    let raw = std::fs::read_to_string(&cli.config)?;
    let mut cfg = M365PackConfig::from_toml_str(&raw)?;
    if std::env::var("M365_ENABLE_SEND")
        .map(|v| v.eq_ignore_ascii_case("true") || v == "1")
        .unwrap_or(false)
    {
        cfg.enable_send = true;
    }
    cfg.validate()?;

    let client_secret = std::env::var(&cfg.client_secret_env).map_err(|_| {
        format!(
            "missing Graph app client secret in env var '{}'",
            cfg.client_secret_env
        )
    })?;
    let caller_bearer = cfg
        .caller_bearer_token_env
        .as_deref()
        .and_then(|env_name| std::env::var(env_name).ok())
        .filter(|s| !s.trim().is_empty());

    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .redirect(reqwest::redirect::Policy::none())
        .build()?;

    let auth = Arc::new(M365CallerAuth::new(
        http.clone(),
        caller_bearer.clone(),
        cfg.caller_entra_jwks_url.clone(),
        cfg.caller_entra_issuer.clone(),
        cfg.caller_entra_audience.clone(),
    )?);

    let cfg = Arc::new(cfg);
    let extra_secrets: Vec<String> = caller_bearer.into_iter().collect();
    let graph = Arc::new(GraphClient::with_extra_secrets(
        cfg.clone(),
        http,
        client_secret,
        extra_secrets,
    ));
    // Fail fast at startup if broad tenant-wide Entra roles appear in Graph token!
    graph.startup_scope_check().await?;

    let listener = tokio::net::TcpListener::bind(&cfg.bind_addr).await?;
    info!(
        bind = %cfg.bind_addr,
        send_enabled = cfg.enable_send,
        "petunia-pack-m365 listening on /mcp"
    );

    let shutdown = CancellationToken::new();
    let sd_sig = shutdown.clone();
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            let mut sigterm = signal(SignalKind::terminate()).expect("SIGTERM handler");
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = sigterm.recv() => {}
            }
        }
        sd_sig.cancel();
    });

    let app = build_m365_router(graph, auth, shutdown.clone());
    axum::serve(listener, app)
        .with_graceful_shutdown(async move { shutdown.cancelled().await })
        .await?;
    Ok(())
}
