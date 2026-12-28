// SPDX-License-Identifier: MIT OR Apache-2.0

use async_trait::async_trait;
use petunia_db::{DbError, PetuniaDb, ProfileKeyResolution};
use petunia_sandbox::{
    decrypt_profile_private_key, encrypt_profile_private_key, parse_ed25519_private_key,
    Ed25519Keypair, PreparedEnrollmentKey, ProfileKeyProvider, SandboxError, SshPrivateKey,
};
use std::sync::Arc;

/// Production Postgres-backed `ProfileKeyProvider` (`SPEC.md` §§4, 7.1):
/// - Looks up active users by `sandbox_profile`.
/// - Atomically coordinates keypair generation, staging (`compat_pending_profile_keys`), and
///   commitment (`users`) under one per-profile Postgres advisory lock so concurrent multi-replica
///   enrollments and workers ALWAYS converge on one single Ed25519 keypair.
/// - Rejects missing or disabled users fail-closed with `SandboxError::AuthFailed`.
pub struct DbProfileKeyProvider {
    db: PetuniaDb,
    master_secret: String,
}

impl DbProfileKeyProvider {
    pub fn new(db: PetuniaDb, master_secret: String) -> Result<Self, SandboxError> {
        if master_secret.trim().len() < 16 {
            return Err(SandboxError::InvalidInput(
                "sandbox key encryption master secret must be at least 16 characters".into(),
            ));
        }
        Ok(Self { db, master_secret })
    }
}

#[async_trait]
impl ProfileKeyProvider for DbProfileKeyProvider {
    async fn private_key_for_profile(
        &self,
        profile: &str,
    ) -> Result<Arc<SshPrivateKey>, SandboxError> {
        let Some((_email, existing_priv, existing_pub)) = self
            .db
            .get_user_ssh_key_by_profile(profile)
            .await
            .map_err(|e| {
                SandboxError::Unavailable(format!("DB lookup for sandbox profile failed: {e}"))
            })?
        else {
            return Err(SandboxError::AuthFailed(format!(
                "no active user found for sandbox profile {profile}"
            )));
        };

        if let (Some(enc_priv), Some(_pub_k)) = (existing_priv, existing_pub) {
            let pem = decrypt_profile_private_key(&self.master_secret, profile, &enc_priv)?;
            return parse_ed25519_private_key(&pem);
        }

        // Single atomic transaction under `pg_advisory_xact_lock(petunia_profile_ssh_key:<profile>)`:
        // promotes any already-staged pending enrollment key OR commits our newly generated
        // candidate keypair into `users`, guaranteeing 100% convergence with concurrent enrollments!
        let kp = Ed25519Keypair::generate()?;
        let cand_enc =
            encrypt_profile_private_key(&self.master_secret, profile, &kp.private_key_openssh)?;
        let (winning_enc, _winning_pub) = self
            .db
            .store_user_ssh_key_if_missing(profile, &cand_enc, &kp.public_key_openssh)
            .await
            .map_err(|e| match e {
                DbError::NotFound(_) => {
                    SandboxError::AuthFailed(format!("no active user found for sandbox profile {profile}"))
                }
                other => SandboxError::Unavailable(format!(
                    "failed to persist sandbox SSH keypair for {profile}: {other}"
                )),
            })?;
        let pem = decrypt_profile_private_key(&self.master_secret, profile, &winning_enc)?;
        parse_ed25519_private_key(&pem)
    }

    async fn prepare_enrollment_key(
        &self,
        profile: &str,
    ) -> Result<PreparedEnrollmentKey, SandboxError> {
        // Fast-path check for already-committed active users (avoids generating throwaway Ed25519
        // keypairs on repeated idempotent enrollments).
        if let Some(existing) = self
            .db
            .get_user_by_sandbox_profile(profile)
            .await
            .map_err(|e| {
                SandboxError::Unavailable(format!("DB lookup for sandbox profile failed: {e}"))
            })?
        {
            if existing.status != petunia_types::UserStatus::Active {
                return Err(SandboxError::AuthFailed("user_disabled".into()));
            }
            if let Some((_, Some(enc_priv), Some(pub_k))) = self
                .db
                .get_user_ssh_key_by_profile(profile)
                .await
                .map_err(|e| {
                    SandboxError::Unavailable(format!("DB lookup for sandbox key failed: {e}"))
                })?
            {
                let _ = decrypt_profile_private_key(&self.master_secret, profile, &enc_priv)?;
                return Ok(PreparedEnrollmentKey {
                    public_key_openssh: pub_k,
                    pending_encrypted_key: None,
                });
            }
        }

        // Single atomic advisory-locked transaction checking `users` -> `compat_pending_profile_keys`
        // -> staging candidate (WITHOUT creating/modifying `users`), closing the TOCTOU window
        // against concurrent multi-replica enrollments and worker key promotions!
        let kp = Ed25519Keypair::generate()?;
        let cand_enc =
            encrypt_profile_private_key(&self.master_secret, profile, &kp.private_key_openssh)?;
        match self
            .db
            .get_or_stage_profile_ssh_key(profile, &cand_enc, &kp.public_key_openssh)
            .await
        {
            Ok(ProfileKeyResolution::UserCommitted {
                encrypted_private_key,
                public_key,
            }) => {
                let _ = decrypt_profile_private_key(
                    &self.master_secret,
                    profile,
                    &encrypted_private_key,
                )?;
                Ok(PreparedEnrollmentKey {
                    public_key_openssh: public_key,
                    pending_encrypted_key: None,
                })
            }
            Ok(ProfileKeyResolution::PendingStaged {
                encrypted_private_key,
                public_key,
            }) => {
                let _ = decrypt_profile_private_key(
                    &self.master_secret,
                    profile,
                    &encrypted_private_key,
                )?;
                Ok(PreparedEnrollmentKey {
                    public_key_openssh: public_key.clone(),
                    pending_encrypted_key: Some((encrypted_private_key, public_key)),
                })
            }
            Err(DbError::Conflict(code)) if code == "user_disabled" => {
                Err(SandboxError::AuthFailed("user_disabled".into()))
            }
            Err(e) => Err(SandboxError::Unavailable(format!(
                "failed to stage pending sandbox SSH keypair for {profile}: {e}"
            ))),
        }
    }
}
