// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::models::{ConversationRow, MemoryRow, RunLease, SkillSummaryRow, UserRow};
use crate::{DbError, PetuniaDb};
use petunia_types::{
    normalize_email, redact_sensitive_text_with_secrets, sandbox_profile_for_email, Authority,
    UserScope, UserStatus,
};
use serde_json::Value;
use sqlx::Row;
use uuid::Uuid;

/// Outcome of atomically resolving or staging a profile's Ed25519 SSH keypair under a
/// per-profile transaction advisory lock so concurrent enrollments and workers NEVER generate
/// two diverging keypairs for the same `sandbox_profile`.
#[derive(Debug, Clone)]
pub enum ProfileKeyResolution {
    /// Keypair is already durably committed on `users` for this profile.
    UserCommitted {
        encrypted_private_key: Vec<u8>,
        public_key: String,
    },
    /// Keypair is durably staged in `compat_pending_profile_keys` (zero rows modified in `users`).
    PendingStaged {
        encrypted_private_key: Vec<u8>,
        public_key: String,
    },
}

const PROFILE_SSH_KEY_LOCK_PREFIX: &str = "petunia_profile_ssh_key:";

impl PetuniaDb {
    pub async fn upsert_user(
        &self,
        email: &str,
        display_name: Option<&str>,
        authority: Authority,
        status: UserStatus,
        soul_markdown: Option<&str>,
    ) -> Result<UserRow, DbError> {
        let email = normalize_email(email);
        let profile = sandbox_profile_for_email(&email);

        let row = sqlx::query(
            "INSERT INTO users (email, display_name, authority, authority_rank, status, sandbox_profile, soul_markdown)
             VALUES ($1, $2, $3, $4, $5, $6, $7)
             ON CONFLICT (email) DO UPDATE SET
                 display_name = COALESCE(EXCLUDED.display_name, users.display_name),
                 authority = EXCLUDED.authority,
                 authority_rank = EXCLUDED.authority_rank,
                 status = EXCLUDED.status,
                 soul_markdown = COALESCE(EXCLUDED.soul_markdown, users.soul_markdown),
                 updated_at = now()
             RETURNING email, display_name, authority_rank, status, sandbox_profile, soul_markdown, preferences",
        )
        .bind(&email)
        .bind(display_name)
        .bind(authority.as_str())
        .bind(authority.rank())
        .bind(status.as_str())
        .bind(&profile)
        .bind(soul_markdown)
        .fetch_one(&self.pool)
        .await?;

        parse_user_row(&row)
    }

    pub async fn get_user(&self, email: &str) -> Result<Option<UserRow>, DbError> {
        let email = normalize_email(email);
        let row = sqlx::query(
            "SELECT email, display_name, authority_rank, status, sandbox_profile, soul_markdown, preferences
             FROM users WHERE email = $1",
        )
        .bind(&email)
        .fetch_optional(&self.pool)
        .await?;

        row.as_ref().map(parse_user_row).transpose()
    }

    /// Looks up a user (active OR disabled) by deterministic `sandbox_profile` (`employee-<20hex>`).
    pub async fn get_user_by_sandbox_profile(
        &self,
        sandbox_profile: &str,
    ) -> Result<Option<UserRow>, DbError> {
        let row = sqlx::query(
            "SELECT email, display_name, authority_rank, status, sandbox_profile, soul_markdown, preferences
             FROM users WHERE sandbox_profile = $1",
        )
        .bind(sandbox_profile)
        .fetch_optional(&self.pool)
        .await?;

        row.as_ref().map(parse_user_row).transpose()
    }

    /// Enrolls or updates an active user for `--compat-hermes` (`/plugins/petunia-profiles/ensure-profile`).
    /// Strictly refuses (`DbError::Conflict("user_disabled")`) if an existing user is `disabled`
    /// so profile enrollment can NEVER silently re-enable a disabled account (`SPEC.md` §9).
    /// Also invalidates frozen conversation prefixes if the user's authority changes!
    pub async fn enroll_compat_user(
        &self,
        email: &str,
        authority: Authority,
    ) -> Result<UserRow, DbError> {
        self.enroll_compat_user_with_ssh_key(email, authority, None)
            .await
    }

    /// Atomically enrolls or updates an active compat user and optionally persists a newly
    /// provisioned encrypted SSH keypair (`COALESCE` preserves any already-stored keypair).
    /// Called strictly AFTER `SandboxBackend::provision` succeeds so failed provisioning never
    /// commits an unprovisioned user or an unauthorized authority change.
    pub async fn enroll_compat_user_with_ssh_key(
        &self,
        email: &str,
        authority: Authority,
        pending_ssh_key: Option<&(Vec<u8>, String)>,
    ) -> Result<UserRow, DbError> {
        let email = normalize_email(email);
        let profile = sandbox_profile_for_email(&email);
        let enc_priv_opt: Option<&[u8]> = pending_ssh_key.map(|(enc, _)| enc.as_slice());
        let pub_key_opt: Option<&str> = pending_ssh_key.map(|(_, pk)| pk.as_str());
        let mut tx = self.pool.begin().await?;
        // Serialize ALL SSH keypair staging/promotion/enrollment operations for this profile across
        // concurrent API replicas AND workers so Docker and Postgres ALWAYS converge on one keypair!
        let ssh_lock_key = format!("{PROFILE_SSH_KEY_LOCK_PREFIX}{profile}");
        sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))")
            .bind(&ssh_lock_key)
            .execute(&mut *tx)
            .await?;

        let existing = sqlx::query(
            "SELECT email, display_name, authority_rank, status, sandbox_profile, soul_markdown, preferences,
                    sandbox_ssh_public_key
             FROM users
             WHERE email = $1
             FOR UPDATE",
        )
        .bind(&email)
        .fetch_optional(&mut *tx)
        .await?;

        if let Some(row) = existing {
            let user = parse_user_row(&row)?;
            if user.status == UserStatus::Disabled {
                tx.commit().await?;
                return Err(DbError::Conflict("user_disabled".into()));
            }
            let existing_pub: Option<String> = row.get("sandbox_ssh_public_key");
            if let (Some(ex_pk), Some(new_pk)) = (existing_pub.as_deref(), pub_key_opt)
                && ex_pk != new_pk
            {
                tx.commit().await?;
                return Err(DbError::Conflict("sandbox_ssh_key_mismatch".into()));
            }
            if user.authority == authority && (pending_ssh_key.is_none() || existing_pub.is_some()) {
                sqlx::query("DELETE FROM compat_pending_profile_keys WHERE sandbox_profile = $1")
                    .bind(&profile)
                    .execute(&mut *tx)
                    .await?;
                tx.commit().await?;
                return Ok(user);
            }
            let updated = sqlx::query(
                "UPDATE users
                 SET authority = $2,
                     authority_rank = $3,
                     sandbox_ssh_private_key_enc = COALESCE(sandbox_ssh_private_key_enc, $4),
                     sandbox_ssh_public_key = COALESCE(sandbox_ssh_public_key, $5),
                     updated_at = now()
                 WHERE email = $1
                 RETURNING email, display_name, authority_rank, status, sandbox_profile, soul_markdown, preferences",
            )
            .bind(&email)
            .bind(authority.as_str())
            .bind(authority.rank())
            .bind(enc_priv_opt)
            .bind(pub_key_opt)
            .fetch_one(&mut *tx)
            .await?;

            if user.authority != authority {
                // Invalidate frozen prefixes / skills snapshots on authority change.
                sqlx::query(
                    "UPDATE conversations
                     SET prompt_epoch = prompt_epoch + 1,
                         frozen_system_hash = NULL,
                         frozen_request_shape = NULL,
                         frozen_tool_contract_hash = NULL,
                         frozen_memory_snapshot = NULL,
                         frozen_skills_index = NULL,
                         last_prompt_tokens = NULL,
                         last_usage_epoch = NULL,
                         updated_at = now()
                     WHERE user_email = $1",
                )
                .bind(&email)
                .execute(&mut *tx)
                .await?;
            }

            sqlx::query("DELETE FROM compat_pending_profile_keys WHERE sandbox_profile = $1")
                .bind(&profile)
                .execute(&mut *tx)
                .await?;

            tx.commit().await?;
            return parse_user_row(&updated);
        }

        let inserted = sqlx::query(
            "INSERT INTO users (
                email, display_name, authority, authority_rank, status, sandbox_profile,
                sandbox_ssh_private_key_enc, sandbox_ssh_public_key
             ) VALUES ($1, NULL, $2, $3, 'active', $4, $5, $6)
             ON CONFLICT (email) DO NOTHING
             RETURNING email, display_name, authority_rank, status, sandbox_profile, soul_markdown, preferences",
        )
        .bind(&email)
        .bind(authority.as_str())
        .bind(authority.rank())
        .bind(&profile)
        .bind(enc_priv_opt)
        .bind(pub_key_opt)
        .fetch_optional(&mut *tx)
        .await?;

        if let Some(row) = inserted {
            sqlx::query("DELETE FROM compat_pending_profile_keys WHERE sandbox_profile = $1")
                .bind(&profile)
                .execute(&mut *tx)
                .await?;
            tx.commit().await?;
            return parse_user_row(&row);
        }

        // Concurrent insert won the race; re-read under lock and enforce identical disabled/authority logic.
        let raced = sqlx::query(
            "SELECT email, display_name, authority_rank, status, sandbox_profile, soul_markdown, preferences,
                    sandbox_ssh_public_key
             FROM users WHERE email = $1 FOR UPDATE",
        )
        .bind(&email)
        .fetch_one(&mut *tx)
        .await?;
        let user = parse_user_row(&raced)?;
        if user.status == UserStatus::Disabled {
            tx.commit().await?;
            return Err(DbError::Conflict("user_disabled".into()));
        }
        let existing_pub: Option<String> = raced.get("sandbox_ssh_public_key");
        if let (Some(ex_pk), Some(new_pk)) = (existing_pub.as_deref(), pub_key_opt)
            && ex_pk != new_pk
        {
            tx.commit().await?;
            return Err(DbError::Conflict("sandbox_ssh_key_mismatch".into()));
        }
        if user.authority == authority && (pending_ssh_key.is_none() || existing_pub.is_some()) {
            sqlx::query("DELETE FROM compat_pending_profile_keys WHERE sandbox_profile = $1")
                .bind(&profile)
                .execute(&mut *tx)
                .await?;
            tx.commit().await?;
            return Ok(user);
        }
        let updated = sqlx::query(
            "UPDATE users
             SET authority = $2,
                 authority_rank = $3,
                 sandbox_ssh_private_key_enc = COALESCE(sandbox_ssh_private_key_enc, $4),
                 sandbox_ssh_public_key = COALESCE(sandbox_ssh_public_key, $5),
                 updated_at = now()
             WHERE email = $1
             RETURNING email, display_name, authority_rank, status, sandbox_profile, soul_markdown, preferences",
        )
        .bind(&email)
        .bind(authority.as_str())
        .bind(authority.rank())
        .bind(enc_priv_opt)
        .bind(pub_key_opt)
        .fetch_one(&mut *tx)
        .await?;
        if user.authority != authority {
            sqlx::query(
                "UPDATE conversations
                 SET prompt_epoch = prompt_epoch + 1,
                     frozen_system_hash = NULL,
                     frozen_request_shape = NULL,
                     frozen_tool_contract_hash = NULL,
                     frozen_memory_snapshot = NULL,
                     frozen_skills_index = NULL,
                     last_prompt_tokens = NULL,
                     last_usage_epoch = NULL,
                     updated_at = now()
                 WHERE user_email = $1",
            )
            .bind(&email)
            .execute(&mut *tx)
            .await?;
        }
        sqlx::query("DELETE FROM compat_pending_profile_keys WHERE sandbox_profile = $1")
            .bind(&profile)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        parse_user_row(&updated)
    }

    /// Atomically resolves an existing committed user SSH key OR stages a pending encrypted
    /// Ed25519 profile keypair in ONE transaction under `pg_advisory_xact_lock`, closing the
    /// multi-replica / enrollment-vs-worker TOCTOU race where one caller promotes and deletes
    /// `compat_pending_profile_keys` between another caller's `users` and pending lookups!
    pub async fn get_or_stage_profile_ssh_key(
        &self,
        sandbox_profile: &str,
        candidate_encrypted_private_key: &[u8],
        candidate_public_key: &str,
    ) -> Result<ProfileKeyResolution, DbError> {
        let mut tx = self.pool.begin().await?;
        let ssh_lock_key = format!("{PROFILE_SSH_KEY_LOCK_PREFIX}{sandbox_profile}");
        sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))")
            .bind(&ssh_lock_key)
            .execute(&mut *tx)
            .await?;

        if let Some(u_row) = sqlx::query(
            "SELECT status, sandbox_ssh_private_key_enc, sandbox_ssh_public_key
             FROM users
             WHERE sandbox_profile = $1
             FOR SHARE",
        )
        .bind(sandbox_profile)
        .fetch_optional(&mut *tx)
        .await?
        {
            let status: String = u_row.get("status");
            if status != UserStatus::Active.as_str() {
                tx.commit().await?;
                return Err(DbError::Conflict("user_disabled".into()));
            }
            let enc: Option<Vec<u8>> = u_row.get("sandbox_ssh_private_key_enc");
            let pub_k: Option<String> = u_row.get("sandbox_ssh_public_key");
            if let (Some(encrypted_private_key), Some(public_key)) = (enc, pub_k) {
                sqlx::query("DELETE FROM compat_pending_profile_keys WHERE sandbox_profile = $1")
                    .bind(sandbox_profile)
                    .execute(&mut *tx)
                    .await?;
                tx.commit().await?;
                return Ok(ProfileKeyResolution::UserCommitted {
                    encrypted_private_key,
                    public_key,
                });
            }
        }

        if let Some(p_row) = sqlx::query(
            "SELECT ssh_private_key_enc, ssh_public_key
             FROM compat_pending_profile_keys
             WHERE sandbox_profile = $1
             FOR UPDATE",
        )
        .bind(sandbox_profile)
        .fetch_optional(&mut *tx)
        .await?
        {
            let encrypted_private_key: Vec<u8> = p_row.get("ssh_private_key_enc");
            let public_key: String = p_row.get("ssh_public_key");
            tx.commit().await?;
            return Ok(ProfileKeyResolution::PendingStaged {
                encrypted_private_key,
                public_key,
            });
        }

        sqlx::query(
            "INSERT INTO compat_pending_profile_keys (
                sandbox_profile, ssh_private_key_enc, ssh_public_key
             ) VALUES ($1, $2, $3)
             ON CONFLICT (sandbox_profile) DO NOTHING",
        )
        .bind(sandbox_profile)
        .bind(candidate_encrypted_private_key)
        .bind(candidate_public_key)
        .execute(&mut *tx)
        .await?;

        let row = sqlx::query(
            "SELECT ssh_private_key_enc, ssh_public_key
             FROM compat_pending_profile_keys
             WHERE sandbox_profile = $1",
        )
        .bind(sandbox_profile)
        .fetch_one(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(ProfileKeyResolution::PendingStaged {
            encrypted_private_key: row.get::<Vec<u8>, _>("ssh_private_key_enc"),
            public_key: row.get::<String, _>("ssh_public_key"),
        })
    }

    /// Reads a staged, AES-256-GCM encrypted pending Ed25519 profile keypair if one exists.
    pub async fn get_pending_profile_key(
        &self,
        sandbox_profile: &str,
    ) -> Result<Option<(Vec<u8>, String)>, DbError> {
        let row = sqlx::query(
            "SELECT ssh_private_key_enc, ssh_public_key
             FROM compat_pending_profile_keys
             WHERE sandbox_profile = $1",
        )
        .bind(sandbox_profile)
        .fetch_optional(&self.pool)
        .await?;
        Ok(row.map(|r| {
            (
                r.get::<Vec<u8>, _>("ssh_private_key_enc"),
                r.get::<String, _>("ssh_public_key"),
            )
        }))
    }

    /// Atomically stages a pending encrypted Ed25519 profile keypair BEFORE `sandbox.provision()`
    /// (without touching `users`), returning the winning durable `(enc_priv, pub_key)` so retries
    /// after process loss or concurrent replicas always present the exact same public key.
    pub async fn get_or_insert_pending_profile_key(
        &self,
        sandbox_profile: &str,
        encrypted_private_key: &[u8],
        public_key: &str,
    ) -> Result<(Vec<u8>, String), DbError> {
        let mut tx = self.pool.begin().await?;
        sqlx::query(
            "INSERT INTO compat_pending_profile_keys (
                sandbox_profile, ssh_private_key_enc, ssh_public_key
             ) VALUES ($1, $2, $3)
             ON CONFLICT (sandbox_profile) DO NOTHING",
        )
        .bind(sandbox_profile)
        .bind(encrypted_private_key)
        .bind(public_key)
        .execute(&mut *tx)
        .await?;

        let row = sqlx::query(
            "SELECT ssh_private_key_enc, ssh_public_key
             FROM compat_pending_profile_keys
             WHERE sandbox_profile = $1",
        )
        .bind(sandbox_profile)
        .fetch_one(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok((
            row.get::<Vec<u8>, _>("ssh_private_key_enc"),
            row.get::<String, _>("ssh_public_key"),
        ))
    }

    /// Loads encrypted SSH key material for an active user's sandbox profile.
    pub async fn get_user_ssh_key_by_profile(
        &self,
        sandbox_profile: &str,
    ) -> Result<Option<(String, Option<Vec<u8>>, Option<String>)>, DbError> {
        let row = sqlx::query(
            "SELECT email, sandbox_ssh_private_key_enc, sandbox_ssh_public_key
             FROM users
             WHERE sandbox_profile = $1 AND status = 'active'",
        )
        .bind(sandbox_profile)
        .fetch_optional(&self.pool)
        .await?;

        Ok(row.map(|r| {
            (
                r.get::<String, _>("email"),
                r.get::<Option<Vec<u8>>, _>("sandbox_ssh_private_key_enc"),
                r.get::<Option<String>, _>("sandbox_ssh_public_key"),
            )
        }))
    }

    /// Atomically persists an encrypted SSH keypair for an active user profile only if none exists
    /// yet, returning the winning durable `(encrypted_private_key, public_key)` pair so concurrent
    /// workers always converge on one keypair.
    pub async fn store_user_ssh_key_if_missing(
        &self,
        sandbox_profile: &str,
        encrypted_private_key: &[u8],
        public_key: &str,
    ) -> Result<(Vec<u8>, String), DbError> {
        let mut tx = self.pool.begin().await?;
        let ssh_lock_key = format!("{PROFILE_SSH_KEY_LOCK_PREFIX}{sandbox_profile}");
        sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))")
            .bind(&ssh_lock_key)
            .execute(&mut *tx)
            .await?;

        let row = sqlx::query(
            "SELECT sandbox_ssh_private_key_enc, sandbox_ssh_public_key
             FROM users
             WHERE sandbox_profile = $1 AND status = 'active'
             FOR UPDATE",
        )
        .bind(sandbox_profile)
        .fetch_optional(&mut *tx)
        .await?
        .ok_or_else(|| DbError::NotFound(format!("active user for profile {sandbox_profile}")))?;

        let existing_priv: Option<Vec<u8>> = row.get("sandbox_ssh_private_key_enc");
        let existing_pub: Option<String> = row.get("sandbox_ssh_public_key");
        if let (Some(priv_enc), Some(pub_k)) = (existing_priv, existing_pub) {
            sqlx::query("DELETE FROM compat_pending_profile_keys WHERE sandbox_profile = $1")
                .bind(sandbox_profile)
                .execute(&mut *tx)
                .await?;
            tx.commit().await?;
            return Ok((priv_enc, pub_k));
        }

        // Coordinate with `compat_pending_profile_keys` so a worker never overwrites an already-
        // provisioned staged keypair on an existing keyless user!
        let pending_row = sqlx::query(
            "SELECT ssh_private_key_enc, ssh_public_key
             FROM compat_pending_profile_keys
             WHERE sandbox_profile = $1
             FOR UPDATE",
        )
        .bind(sandbox_profile)
        .fetch_optional(&mut *tx)
        .await?;

        let (winning_priv, winning_pub): (Vec<u8>, String) = match pending_row {
            Some(pr) => (
                pr.get::<Vec<u8>, _>("ssh_private_key_enc"),
                pr.get::<String, _>("ssh_public_key"),
            ),
            None => (encrypted_private_key.to_vec(), public_key.to_string()),
        };

        sqlx::query(
            "UPDATE users
             SET sandbox_ssh_private_key_enc = $2,
                 sandbox_ssh_public_key = $3,
                 updated_at = now()
             WHERE sandbox_profile = $1 AND status = 'active'",
        )
        .bind(sandbox_profile)
        .bind(&winning_priv)
        .bind(&winning_pub)
        .execute(&mut *tx)
        .await?;
        sqlx::query("DELETE FROM compat_pending_profile_keys WHERE sandbox_profile = $1")
            .bind(sandbox_profile)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok((winning_priv, winning_pub))
    }

    /// Lists all sandbox profiles for active users (used by periodic sandbox TTL prune).
    pub async fn list_active_sandbox_profiles(&self) -> Result<Vec<String>, DbError> {
        let profiles: Vec<String> = sqlx::query_scalar(
            "SELECT sandbox_profile
             FROM users
             WHERE status = 'active'
               AND sandbox_ssh_public_key IS NOT NULL
             ORDER BY sandbox_profile ASC",
        )
        .fetch_all(&self.pool)
        .await?;
        Ok(profiles)
    }

    pub async fn set_user_status(&self, email: &str, status: UserStatus) -> Result<(), DbError> {
        let email = normalize_email(email);
        let res = sqlx::query(
            "UPDATE users SET status = $2, updated_at = now() WHERE email = $1",
        )
        .bind(&email)
        .bind(status.as_str())
        .execute(&self.pool)
        .await?;
        if res.rows_affected() == 0 {
            return Err(DbError::NotFound(format!("user {email}")));
        }
        Ok(())
    }

    pub async fn set_user_authority(
        &self,
        email: &str,
        authority: Authority,
    ) -> Result<(), DbError> {
        let email = normalize_email(email);
        let mut tx = self.pool.begin().await?;
        let res = sqlx::query(
            "UPDATE users
             SET authority = $2, authority_rank = $3, updated_at = now()
             WHERE email = $1",
        )
        .bind(&email)
        .bind(authority.as_str())
        .bind(authority.rank())
        .execute(&mut *tx)
        .await?;
        if res.rows_affected() == 0 {
            return Err(DbError::NotFound(format!("user {email}")));
        }

        // Invalidate frozen prefixes / skills snapshots on all of this user's conversations
        // so demotions never retain higher-rank skills or request shapes.
        sqlx::query(
            "UPDATE conversations
             SET prompt_epoch = prompt_epoch + 1,
                 frozen_system_hash = NULL,
                 frozen_request_shape = NULL,
                 frozen_tool_contract_hash = NULL,
                 frozen_memory_snapshot = NULL,
                 frozen_skills_index = NULL,
                 last_prompt_tokens = NULL,
                 last_usage_epoch = NULL,
                 updated_at = now()
             WHERE user_email = $1",
        )
        .bind(&email)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(())
    }

    pub async fn get_or_create_conversation(
        &self,
        scope: &UserScope,
        channel: &str,
        external_key: &str,
    ) -> Result<ConversationRow, DbError> {
        let new_id = Uuid::now_v7();
        let row = sqlx::query(
            "INSERT INTO conversations (conversation_id, channel, external_key, user_email)
             VALUES ($1, $2, $3, $4)
             ON CONFLICT (channel, external_key, user_email)
             DO UPDATE SET updated_at = now()
             RETURNING conversation_id, channel, external_key, user_email, prompt_epoch,
                       frozen_system_hash, frozen_request_shape, frozen_tool_contract_hash,
                       frozen_memory_snapshot, frozen_skills_index, last_prompt_tokens,
                       last_usage_epoch, last_usage_at",
        )
        .bind(new_id)
        .bind(channel)
        .bind(external_key)
        .bind(scope.email())
        .fetch_one(&self.pool)
        .await?;

        Ok(parse_conversation_row(&row))
    }

    pub async fn get_conversation_scoped(
        &self,
        scope: &UserScope,
        conversation_id: Uuid,
    ) -> Result<ConversationRow, DbError> {
        let row = sqlx::query(
            "SELECT conversation_id, channel, external_key, user_email, prompt_epoch,
                    frozen_system_hash, frozen_request_shape, frozen_tool_contract_hash,
                    frozen_memory_snapshot, frozen_skills_index, last_prompt_tokens,
                    last_usage_epoch, last_usage_at
             FROM conversations
             WHERE conversation_id = $1 AND user_email = $2",
        )
        .bind(conversation_id)
        .bind(scope.email())
        .fetch_optional(&self.pool)
        .await?
        .ok_or_else(|| DbError::NotFound(format!("conversation {conversation_id}")))?;

        Ok(parse_conversation_row(&row))
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn freeze_conversation_prefix_fenced(
        &self,
        lease: &RunLease,
        scope: &UserScope,
        conversation_id: Uuid,
        expected_epoch: i64,
        system_hash: &str,
        request_shape: &Value,
        tool_contract_hash: &str,
        memory_snapshot: &str,
        skills_index: &Value,
    ) -> Result<(), DbError> {
        if conversation_id != lease.conversation_id || scope.email() != lease.user_email {
            return Err(DbError::Forbidden(
                "conversation/scope does not match active run lease".to_string(),
            ));
        }
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        let res = sqlx::query(
            "UPDATE conversations
             SET frozen_system_hash = $3,
                 frozen_request_shape = $4,
                 frozen_tool_contract_hash = $5,
                 frozen_memory_snapshot = $6,
                 frozen_skills_index = $7,
                 updated_at = now()
             WHERE conversation_id = $1 AND user_email = $2 AND prompt_epoch = $8",
        )
        .bind(conversation_id)
        .bind(scope.email())
        .bind(system_hash)
        .bind(request_shape)
        .bind(tool_contract_hash)
        .bind(memory_snapshot)
        .bind(skills_index)
        .bind(expected_epoch)
        .execute(&mut *tx)
        .await?;

        if res.rows_affected() == 0 {
            return Err(DbError::Conflict(format!(
                "conversation {conversation_id} epoch mismatch ({expected_epoch})"
            )));
        }
        tx.commit().await?;
        Ok(())
    }

    pub async fn bump_prompt_epoch_fenced(
        &self,
        lease: &RunLease,
        scope: &UserScope,
        conversation_id: Uuid,
    ) -> Result<i64, DbError> {
        if conversation_id != lease.conversation_id || scope.email() != lease.user_email {
            return Err(DbError::Forbidden(
                "conversation/scope does not match active run lease".to_string(),
            ));
        }
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        let new_epoch: i64 = sqlx::query_scalar(
            "UPDATE conversations
             SET prompt_epoch = prompt_epoch + 1,
                 frozen_system_hash = NULL,
                 frozen_request_shape = NULL,
                 frozen_tool_contract_hash = NULL,
                 frozen_memory_snapshot = NULL,
                 frozen_skills_index = NULL,
                 last_prompt_tokens = NULL,
                 last_usage_epoch = NULL,
                 updated_at = now()
             WHERE conversation_id = $1 AND user_email = $2
             RETURNING prompt_epoch",
        )
        .bind(conversation_id)
        .bind(scope.email())
        .fetch_one(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(new_epoch)
    }

    pub async fn update_conversation_usage_fenced(
        &self,
        lease: &RunLease,
        scope: &UserScope,
        conversation_id: Uuid,
        prompt_tokens: i64,
        prompt_epoch: i64,
    ) -> Result<(), DbError> {
        if conversation_id != lease.conversation_id || scope.email() != lease.user_email {
            return Err(DbError::Forbidden(
                "conversation/scope does not match active run lease".to_string(),
            ));
        }
        let mut tx = self.pool.begin().await?;
        Self::lock_fenced_run(&mut tx, lease).await?;

        sqlx::query(
            "UPDATE conversations
             SET last_prompt_tokens = $3,
                 last_usage_epoch = $4,
                 last_usage_at = now(),
                 updated_at = now()
             WHERE conversation_id = $1 AND user_email = $2 AND prompt_epoch = $4",
        )
        .bind(conversation_id)
        .bind(scope.email())
        .bind(prompt_tokens)
        .bind(prompt_epoch)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;
        Ok(())
    }

    pub async fn list_active_user_memory(&self, scope: &UserScope) -> Result<Vec<MemoryRow>, DbError> {
        let rows = sqlx::query(
            "SELECT memory_id, subject_key, content, trust, status, created_at
             FROM user_memory
             WHERE user_email = $1 AND status = 'active'
             ORDER BY created_at ASC, memory_id ASC",
        )
        .bind(scope.email())
        .fetch_all(&self.pool)
        .await?;

        Ok(rows
            .into_iter()
            .map(|r| MemoryRow {
                memory_id: r.get("memory_id"),
                subject_key: r.get("subject_key"),
                content: r.get("content"),
                trust: r.get("trust"),
                status: r.get("status"),
                created_at: r.get("created_at"),
            })
            .collect())
    }

    /// Loads company skills filtered strictly by numeric `authority_rank` plus private user skills.
    pub async fn list_skills_index_for_user(
        &self,
        scope: &UserScope,
    ) -> Result<Vec<SkillSummaryRow>, DbError> {
        let company_rows = sqlx::query(
            "SELECT DISTINCT ON (slug) slug, description, version
             FROM company_skills
             WHERE active = true AND min_authority_rank <= $1
             ORDER BY slug ASC, version DESC",
        )
        .bind(scope.authority().rank())
        .fetch_all(&self.pool)
        .await?;

        let user_rows = sqlx::query(
            "SELECT DISTINCT ON (slug) slug, description, version
             FROM user_skills
             WHERE user_email = $1 AND active = true
             ORDER BY slug ASC, version DESC",
        )
        .bind(scope.email())
        .fetch_all(&self.pool)
        .await?;

        let db_secrets = self.redaction_secrets();
        let secret_refs: Vec<&str> = db_secrets.iter().map(String::as_str).collect();
        let mut out = Vec::with_capacity(company_rows.len() + user_rows.len());
        for r in company_rows {
            let desc: String = r.get("description");
            out.push(SkillSummaryRow {
                slug: r.get("slug"),
                description: redact_sensitive_text_with_secrets(&desc, &secret_refs),
                version: r.get("version"),
                scope: "company".to_string(),
            });
        }
        for r in user_rows {
            let desc: String = r.get("description");
            out.push(SkillSummaryRow {
                slug: r.get("slug"),
                description: redact_sensitive_text_with_secrets(&desc, &secret_refs),
                version: r.get("version"),
                scope: "user".to_string(),
            });
        }
        Ok(out)
    }
}

fn parse_user_row(row: &sqlx::postgres::PgRow) -> Result<UserRow, DbError> {
    let rank: i16 = row.get("authority_rank");
    let authority = Authority::from_rank(rank)
        .map_err(|e| DbError::InvalidData(e.to_string()))?;
    let status_s: String = row.get("status");
    let status = UserStatus::parse(&status_s)
        .ok_or_else(|| DbError::InvalidData(format!("invalid user status {status_s}")))?;
    Ok(UserRow {
        email: row.get("email"),
        display_name: row.get("display_name"),
        authority,
        status,
        sandbox_profile: row.get("sandbox_profile"),
        soul_markdown: row.get("soul_markdown"),
        preferences: row.get("preferences"),
    })
}

fn parse_conversation_row(row: &sqlx::postgres::PgRow) -> ConversationRow {
    ConversationRow {
        conversation_id: row.get("conversation_id"),
        channel: row.get("channel"),
        external_key: row.get("external_key"),
        user_email: row.get("user_email"),
        prompt_epoch: row.get("prompt_epoch"),
        frozen_system_hash: row.get("frozen_system_hash"),
        frozen_request_shape: row.get("frozen_request_shape"),
        frozen_tool_contract_hash: row.get("frozen_tool_contract_hash"),
        frozen_memory_snapshot: row.get("frozen_memory_snapshot"),
        frozen_skills_index: row.get("frozen_skills_index"),
        last_prompt_tokens: row.get("last_prompt_tokens"),
        last_usage_epoch: row.get("last_usage_epoch"),
        last_usage_at: row.get("last_usage_at"),
    }
}
