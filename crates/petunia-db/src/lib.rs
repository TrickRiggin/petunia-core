// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod claims;
pub mod doorbell;
pub mod models;
pub mod queue;
pub mod transcripts;
pub mod usage;
pub mod users;

pub use claims::*;
pub use doorbell::*;
pub use models::*;
pub use queue::*;
pub use usage::*;

use petunia_types::DatabaseConfig;
use sqlx::postgres::{PgConnectOptions, PgPoolOptions};
use sqlx::{Connection, PgConnection, PgPool, Postgres, Row, Transaction};
use std::collections::HashSet;
use std::str::FromStr;
use std::sync::{Arc, RwLock};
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
    #[error("schema mismatch: {0}")]
    SchemaOutOfDate(String),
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
    /// Dedicated pool reserved exclusively for lease heartbeats so worker/API pool contention
    /// can never starve `renew_lease`.
    heartbeat_pool: PgPool,
    database_url: String,
    /// Server-locked argument keys (always includes `"context_handle"` plus any pack-configured
    /// keys) stripped before hashing `tool_calls.arguments_sha256` during cross-run orphan recovery.
    locked_argument_keys: Arc<RwLock<HashSet<String>>>,
}

impl PetuniaDb {
    pub async fn connect(database_url: &str, cfg: &DatabaseConfig) -> Result<Self, DbError> {
        let pool = PgPoolOptions::new()
            .max_connections(cfg.max_connections)
            .min_connections(cfg.min_connections)
            .acquire_timeout(Duration::from_secs(cfg.acquire_timeout_seconds))
            .connect(database_url)
            .await?;

        let hb_max = cfg.heartbeat_connections.max(1);
        let heartbeat_pool = PgPoolOptions::new()
            .max_connections(hb_max)
            .min_connections(1)
            .acquire_timeout(Duration::from_secs(cfg.acquire_timeout_seconds.min(5)))
            .connect(database_url)
            .await?;

        let mut defaults = HashSet::new();
        defaults.insert("context_handle".to_string());

        Ok(Self {
            pool,
            heartbeat_pool,
            database_url: database_url.to_string(),
            locked_argument_keys: Arc::new(RwLock::new(defaults)),
        })
    }

    pub fn register_locked_argument_keys<I, S>(&self, keys: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        if let Ok(mut set) = self.locked_argument_keys.write() {
            for k in keys {
                let s = k.into();
                if !s.trim().is_empty() {
                    set.insert(s);
                }
            }
        }
    }

    pub fn locked_argument_keys(&self) -> Vec<String> {
        self.locked_argument_keys
            .read()
            .map(|s| s.iter().cloned().collect())
            .unwrap_or_else(|_| vec!["context_handle".to_string()])
    }

    pub fn pool(&self) -> &PgPool {
        &self.pool
    }

    pub fn heartbeat_pool(&self) -> &PgPool {
        &self.heartbeat_pool
    }

    pub fn database_url(&self) -> &str {
        &self.database_url
    }

    /// Acquires a row-level `FOR NO KEY UPDATE` lock on the active `runs` row and verifies
    /// full lease identity (`run_id`, `request_id`, `conversation_id`, `user_email`, `lease_epoch`,
    /// `lease_owner`) in Statement 1, then evaluates `lease_expires_at > clock_timestamp()` in a
    /// SEPARATE Statement 2 strictly AFTER the lock is held.
    ///
    /// Separating lock acquisition from `clock_timestamp()` evaluation prevents PostgreSQL's
    /// `LockRows` scan targetlist from evaluating `clock_timestamp()` before a lock wait completes.
    pub(crate) async fn lock_fenced_run(
        tx: &mut Transaction<'_, Postgres>,
        lease: &RunLease,
    ) -> Result<(), DbError> {
        let expires_at: Option<time::OffsetDateTime> = sqlx::query_scalar(
            "SELECT lease_expires_at
             FROM runs
             WHERE run_id = $1
               AND request_id = $2
               AND conversation_id = $3
               AND user_email = $4
               AND lease_epoch = $5
               AND lease_owner = $6
               AND status = 'running'
             FOR NO KEY UPDATE",
        )
        .bind(lease.run_id)
        .bind(&lease.request_id)
        .bind(lease.conversation_id)
        .bind(&lease.user_email)
        .bind(lease.lease_epoch)
        .bind(&lease.lease_owner)
        .fetch_optional(&mut **tx)
        .await?;

        let Some(expires_at) = expires_at else {
            return Err(DbError::LeaseLost {
                run_id: lease.run_id,
                lease_epoch: lease.lease_epoch,
                lease_owner: lease.lease_owner.clone(),
            });
        };

        let still_valid: bool = sqlx::query_scalar("SELECT ($1 > clock_timestamp())")
            .bind(expires_at)
            .fetch_one(&mut **tx)
            .await?;

        if !still_valid {
            return Err(DbError::LeaseLost {
                run_id: lease.run_id,
                lease_epoch: lease.lease_epoch,
                lease_owner: lease.lease_owner.clone(),
            });
        }
        Ok(())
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

    /// Strict read-only schema verification executed on `serve` boot.
    /// Rejects missing, extra, failed (`success = false`), or checksum-mismatched migrations.
    pub async fn verify_schema_current(&self) -> Result<(), DbError> {
        let table_exists: bool = sqlx::query_scalar(
            "SELECT EXISTS (
                SELECT 1 FROM information_schema.tables
                WHERE table_schema = current_schema() AND table_name = '_sqlx_migrations'
            )",
        )
        .fetch_one(&self.pool)
        .await?;

        if !table_exists {
            return Err(DbError::SchemaOutOfDate(
                "table _sqlx_migrations does not exist; run `petunia-core migrate` first".into(),
            ));
        }

        let applied_rows = sqlx::query(
            "SELECT version, checksum, success
             FROM _sqlx_migrations
             ORDER BY version ASC",
        )
        .fetch_all(&self.pool)
        .await?;

        let mut expected: Vec<(i64, &[u8])> = MIGRATOR
            .migrations
            .iter()
            .filter(|m| !m.migration_type.is_down_migration())
            .map(|m| (m.version, m.checksum.as_ref()))
            .collect();
        expected.sort_by_key(|(v, _)| *v);

        let mut actual: Vec<(i64, Vec<u8>)> = Vec::with_capacity(applied_rows.len());
        for row in applied_rows {
            let version: i64 = row.get("version");
            let checksum: Vec<u8> = row.get("checksum");
            let success: bool = row.get("success");
            if !success {
                return Err(DbError::SchemaOutOfDate(format!(
                    "dirty/failed migration version {version} present in _sqlx_migrations"
                )));
            }
            actual.push((version, checksum));
        }

        if actual.len() != expected.len() {
            return Err(DbError::SchemaOutOfDate(format!(
                "expected {} applied migrations, found {}",
                expected.len(),
                actual.len()
            )));
        }

        for ((exp_v, exp_sum), (act_v, act_sum)) in expected.iter().zip(actual.iter()) {
            if exp_v != act_v {
                return Err(DbError::SchemaOutOfDate(format!(
                    "migration version mismatch: expected {exp_v}, found {act_v}"
                )));
            }
            if *exp_sum != act_sum.as_slice() {
                return Err(DbError::SchemaOutOfDate(format!(
                    "migration checksum mismatch for version {exp_v}"
                )));
            }
        }

        Ok(())
    }
}
