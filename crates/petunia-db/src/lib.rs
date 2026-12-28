// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod doorbell;
pub mod models;
pub mod queue;
pub mod transcripts;
pub mod usage;
pub mod users;

pub use doorbell::*;
pub use models::*;
pub use queue::*;
pub use usage::*;

use petunia_types::DatabaseConfig;
use sqlx::postgres::{PgConnectOptions, PgPoolOptions};
use sqlx::{Connection, PgConnection, PgPool};
use std::str::FromStr;
use std::time::Duration;
use thiserror::Error;

const MIGRATION_ADVISORY_LOCK_ID: i64 = 0x5045_5455_4E49_4101; // "PETUNIA\x01"
pub static MIGRATOR: sqlx::migrate::Migrator = sqlx::migrate!("./migrations");

#[derive(Debug, Error)]
pub enum DbError {
    #[error("database error: {0}")]
    Sqlx(#[from] sqlx::Error),
    #[error("migration error: {0}")]
    Migrate(#[from] sqlx::migrate::MigrateError),
    #[error("schema out of date: expected {expected} applied migrations, found {actual}")]
    SchemaOutOfDate { expected: usize, actual: usize },
    #[error("lease lost for run {run_id} (epoch {lease_epoch}, owner {lease_owner})")]
    LeaseLost {
        run_id: uuid::Uuid,
        lease_epoch: i64,
        lease_owner: String,
    },
    #[error("entity not found: {0}")]
    NotFound(String),
    #[error("conflict: {0}")]
    Conflict(String),
    #[error("forbidden: {0}")]
    Forbidden(String),
    #[error("invalid data: {0}")]
    InvalidData(String),
}

#[derive(Debug, Clone)]
pub struct PetuniaDb {
    pool: PgPool,
    database_url: String,
}

impl PetuniaDb {
    pub async fn connect(database_url: &str, cfg: &DatabaseConfig) -> Result<Self, DbError> {
        let pool = PgPoolOptions::new()
            .max_connections(cfg.max_connections)
            .min_connections(cfg.min_connections)
            .acquire_timeout(Duration::from_secs(cfg.acquire_timeout_seconds))
            .connect(database_url)
            .await?;
        Ok(Self {
            pool,
            database_url: database_url.to_string(),
        })
    }

    pub fn pool(&self) -> &PgPool {
        &self.pool
    }

    pub fn database_url(&self) -> &str {
        &self.database_url
    }

    /// Runs migrations on a dedicated connection under a Postgres advisory lock.
    /// Closing the dedicated connection guarantees the advisory lock is released even on error.
    pub async fn migrate_standalone(database_url: &str) -> Result<(), DbError> {
        let opts = PgConnectOptions::from_str(database_url)?;
        let mut conn = PgConnection::connect_with(&opts).await?;
        sqlx::query("SELECT pg_advisory_lock($1)")
            .bind(MIGRATION_ADVISORY_LOCK_ID)
            .execute(&mut conn)
            .await?;

        let result = MIGRATOR.run(&mut conn).await;

        // Best-effort unlock before closing the dedicated connection.
        let _ = sqlx::query("SELECT pg_advisory_unlock($1)")
            .bind(MIGRATION_ADVISORY_LOCK_ID)
            .execute(&mut conn)
            .await;
        let _ = conn.close().await;

        result?;
        Ok(())
    }

    /// Read-only schema verification executed on `serve` boot.
    pub async fn verify_schema_current(&self) -> Result<(), DbError> {
        let expected = MIGRATOR.migrations.len();
        let table_exists: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM information_schema.tables
                WHERE table_schema = current_schema() AND table_name = '_sqlx_migrations'
            )",
        )
        .fetch_one(&self.pool)
        .await?;

        if !table_exists {
            return Err(DbError::SchemaOutOfDate {
                expected,
                actual: 0,
            });
        }

        let applied: i64 =
            sqlx::query_scalar("SELECT COUNT(*) FROM _sqlx_migrations WHERE success = true")
                .fetch_one(&self.pool)
                .await?;
        let actual = applied as usize;
        if actual < expected {
            return Err(DbError::SchemaOutOfDate { expected, actual });
        }
        Ok(())
    }
}
