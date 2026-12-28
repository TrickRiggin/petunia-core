// SPDX-License-Identifier: MIT OR Apache-2.0

use async_trait::async_trait;
use petunia_db::PetuniaDb;
use petunia_sandbox::{
    decrypt_profile_private_key, encrypt_profile_private_key, parse_ed25519_private_key,
    Ed25519Keypair, PreparedEnrollmentKey, ProfileKeyProvider, SandboxError, SshPrivateKey,
};
use std::sync::Arc;

/// Production Postgres-backed `ProfileKeyProvider` (`SPEC.md` §§4, 7.1):
/// - Looks up active users by `sandbox_profile`.
/// - Lazily generates an Ed25519 keypair, encrypts the private key PEM with AES-256-GCM
///   (AAD bound to `sandbox_profile`), and atomically persists `(sandbox_ssh_private_key_enc,
///   sandbox_ssh_public_key)` so concurrent workers converge on one durable keypair.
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
            .map_err(|e| SandboxError::Unavailable(format!("DB lookup for sandbox profile failed: {e}")))?
        else {
            return Err(SandboxError::AuthFailed(format!(
                "no active user found for sandbox profile {profile}"
            )));
        };

        if let (Some(enc_priv), Some(_pub_k)) = (existing_priv, existing_pub) {
            let pem = decrypt_profile_private_key(&self.master_secret, profile, &enc_priv)?;
            return parse_ed25519_private_key(&pem);
        }

        let kp = Ed25519Keypair::generate()?;
        let enc_priv =
            encrypt_profile_private_key(&self.master_secret, profile, &kp.private_key_openssh)?;
        let (winning_enc, _winning_pub) = self
            .db
            .store_user_ssh_key_if_missing(profile, &enc_priv, &kp.public_key_openssh)
            .await
            .map_err(|e| {
                SandboxError::Unavailable(format!(
                    "failed to persist sandbox SSH keypair for {profile}: {e}"
                ))
            })?;
        let pem = decrypt_profile_private_key(&self.master_secret, profile, &winning_enc)?;
        parse_ed25519_private_key(&pem)
    }

    async fn prepare_enrollment_key(
        &self,
        profile: &str,
    ) -> Result<PreparedEnrollmentKey, SandboxError> {
        if let Some(existing) = self
            .db
            .get_user_by_sandbox_profile(profile)
            .await
            .map_err(|e| SandboxError::Unavailable(format!("DB lookup for sandbox profile failed: {e}")))?
        {
            if existing.status != petunia_types::UserStatus::Active {
                return Err(SandboxError::AuthFailed("user_disabled".into()));
            }
            if let Some((_, Some(_enc_priv), Some(pub_k))) = self
                .db
                .get_user_ssh_key_by_profile(profile)
                .await
                .map_err(|e| SandboxError::Unavailable(format!("DB lookup for sandbox key failed: {e}")))?
            {
                return Ok(PreparedEnrollmentKey {
                    public_key_openssh: pub_k,
                    pending_encrypted_key: None,
                });
            }
        }
        // Generate and encrypt strictly in memory without mutating `users`; the caller persists
        // `(enc_priv, pub_openssh)` atomically ONLY AFTER `SandboxBackend::provision` succeeds!
        let kp = Ed25519Keypair::generate()?;
        let enc_priv =
            encrypt_profile_private_key(&self.master_secret, profile, &kp.private_key_openssh)?;
        Ok(PreparedEnrollmentKey {
            public_key_openssh: kp.public_key_openssh.clone(),
            pending_encrypted_key: Some((enc_priv, kp.public_key_openssh)),
        })
    }
}
