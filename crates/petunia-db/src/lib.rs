// SPDX-License-Identifier: MIT OR Apache-2.0

/// Compile-time SQL fragment stripping canonical inline image `data_base64` blobs inside Postgres
/// (leaving MCP `tool_call.arguments` and `tool_result.content` fields untouched) so session,
/// governance, and review queries stay `&'static str` and never pull multi-megabyte image payloads
/// over the database wire.
macro_rules! sql_strip_canonical_inline_images {
    () => {
        sql_strip_canonical_inline_images!("content")
    };
    ($col:literal) => {
        concat!(
            "CASE
            WHEN jsonb_typeof(",
            $col,
            ") <> 'array' THEN ",
            $col,
            "
            ELSE (
                SELECT COALESCE(jsonb_agg(
                    CASE
                        WHEN elem->>'type' = 'image'
                             AND jsonb_typeof(elem->'media_type') = 'string'
                             AND jsonb_typeof(elem->'data_base64') = 'string' THEN
                            (elem - 'data_base64') || jsonb_build_object(
                                'data_base64_omitted', true,
                                'approx_bytes', ((length(elem->>'data_base64') / 4) * 3)
                            )
                        WHEN elem->>'type' = 'tool_result' AND jsonb_typeof(elem->'images') = 'array' THEN
                            jsonb_set(
                                elem,
                                '{images}',
                                COALESCE((
                                    SELECT jsonb_agg(
                                        CASE
                                            WHEN jsonb_typeof(img->'media_type') = 'string'
                                                 AND jsonb_typeof(img->'data_base64') = 'string' THEN
                                                (img - 'data_base64') || jsonb_build_object(
                                                    'data_base64_omitted', true,
                                                    'approx_bytes', ((length(img->>'data_base64') / 4) * 3)
                                                )
                                            ELSE img
                                        END
                                        ORDER BY img_ord
                                    )
                                    FROM jsonb_array_elements(elem->'images') WITH ORDINALITY AS img_t(img, img_ord)
                                ), '[]'::jsonb)
                            )
                        ELSE elem
                    END
                    ORDER BY ord
                ), '[]'::jsonb)
                FROM jsonb_array_elements(",
            $col,
            ") WITH ORDINALITY AS blk_t(elem, ord)
            )
        END"
        )
    };
}

pub mod channels;
pub mod claims;
pub mod compat_hermes;
pub mod doorbell;
pub mod governance;
pub mod models;
pub mod queue;
pub mod review;
pub mod transcripts;
pub mod usage;
pub mod users;

pub use channels::*;
pub use claims::*;
pub use compat_hermes::*;
pub use doorbell::*;
pub use governance::*;
pub use models::*;
pub use queue::*;
pub use review::*;
pub use usage::*;
pub use users::ProfileKeyResolution;

use petunia_types::DatabaseConfig;
use sqlx::postgres::{PgConnectOptions, PgPoolOptions};
use sqlx::{Connection, PgConnection, PgPool, Postgres, Row, Transaction};
use std::collections::HashMap;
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

#[derive(Debug, Default)]
struct LockedKeyRegistry {
    by_tool: HashMap<String, Vec<String>>,
    by_pack_prefix: HashMap<String, Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct PetuniaDb {
    pool: PgPool,
    /// Dedicated pool reserved exclusively for lease heartbeats so worker/API pool contention
    /// can never starve `renew_lease`.
    heartbeat_pool: PgPool,
    database_url: String,
    /// Scoped per-tool / per-pack server-locked argument keys so cross-run orphan recovery strips
    /// ONLY the keys actually locked for that specific tool/pack (never a global cross-pack union).
    locked_argument_keys: Arc<RwLock<LockedKeyRegistry>>,
    /// Exact runtime credential values (e.g. configured MCP pack bearer tokens) registered so
    /// all DB ingress/transcript/projection paths scrub raw echoes (`SPEC.md` §10.3).
    redaction_secrets: Arc<RwLock<Vec<String>>>,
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

        Ok(Self {
            pool,
            heartbeat_pool,
            database_url: database_url.to_string(),
            locked_argument_keys: Arc::new(RwLock::new(LockedKeyRegistry::default())),
            redaction_secrets: Arc::new(RwLock::new(Vec::new())),
        })
    }

    /// Registers exact runtime secret values (e.g. configured MCP bearer tokens) for redaction
    /// across all DB transcript, request, claim, and compat response boundaries.
    pub fn register_redaction_secrets<I, S>(&self, secrets: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        if let Ok(mut reg) = self.redaction_secrets.write() {
            for s in secrets {
                let trimmed = s.into().trim().to_string();
                if !trimmed.is_empty() && !reg.contains(&trimmed) {
                    reg.push(trimmed);
                }
            }
        }
    }

    /// Returns a snapshot of registered exact runtime secret values.
    pub fn redaction_secrets(&self) -> Vec<String> {
        self.redaction_secrets
            .read()
            .map(|r| r.clone())
            .unwrap_or_default()
    }

    /// Registers locked argument keys for a specific pack ID (`<pack_id>_*` external tool names).
    pub fn register_pack_locked_argument_keys<I, S>(&self, pack_id: &str, keys: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let clean: Vec<String> = keys
            .into_iter()
            .map(Into::into)
            .filter(|s| !s.trim().is_empty())
            .collect();
        if let Ok(mut reg) = self.locked_argument_keys.write() {
            reg.by_pack_prefix.insert(pack_id.to_string(), clean);
        }
    }

    /// Registers locked argument keys for an exact external tool name (takes precedence over pack prefix).
    pub fn register_tool_locked_argument_keys<I, S>(&self, external_tool_name: &str, keys: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let clean: Vec<String> = keys
            .into_iter()
            .map(Into::into)
            .filter(|s| !s.trim().is_empty())
            .collect();
        if let Ok(mut reg) = self.locked_argument_keys.write() {
            reg.by_tool.insert(external_tool_name.to_string(), clean);
        }
    }

    /// Returns the scoped locked argument keys for a specific external tool name.
    /// Built-in harness tools NEVER inherit MCP pack prefixes. For MCP tools, matches exact
    /// external name first, then longest matching `<pack_id>_` prefix; returns empty for unknown
    /// tools so one pack's keys NEVER strip another pack's or built-in tool's arguments.
    pub fn locked_argument_keys_for_tool(&self, external_tool_name: &str) -> Vec<String> {
        if matches!(
            external_tool_name,
            "shell_exec"
                | "file_read"
                | "file_list"
                | "file_write"
                | "view_image"
                | "read_skill"
                | "delegate_read"
        ) {
            return Vec::new();
        }
        let Ok(reg) = self.locked_argument_keys.read() else {
            return Vec::new();
        };
        if let Some(exact) = reg.by_tool.get(external_tool_name) {
            return exact.clone();
        }
        reg.by_pack_prefix
            .iter()
            .filter(|(pack_id, _)| {
                external_tool_name
                    .strip_prefix(pack_id.as_str())
                    .is_some_and(|rest| rest.starts_with('_'))
            })
            .max_by_key(|(pack_id, _)| pack_id.len())
            .map(|(_, keys)| keys.clone())
            .unwrap_or_default()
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
