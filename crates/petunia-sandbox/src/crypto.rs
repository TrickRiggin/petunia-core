// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::SandboxError;
use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM, NONCE_LEN};
use ring::rand::{SecureRandom, SystemRandom};
use sha2::{Digest, Sha256};

const VERSION_TAG_V1: u8 = 1;

/// Generates `byte_len` bytes of CSPRNG randomness via `ring::rand::SystemRandom` as lowercase hex.
pub fn random_hex_bytes(byte_len: usize) -> Result<String, SandboxError> {
    let rng = SystemRandom::new();
    let mut buf = vec![0u8; byte_len];
    rng.fill(&mut buf)
        .map_err(|_| SandboxError::Unavailable("CSPRNG failure generating random bytes".into()))?;
    Ok(hex::encode(buf))
}

fn derive_aes256_key(master_secret: &str) -> Result<LessSafeKey, SandboxError> {
    let trimmed = master_secret.trim();
    if trimmed.len() < 16 {
        return Err(SandboxError::InvalidInput(
            "sandbox key encryption master secret must be at least 16 characters".into(),
        ));
    }
    let mut hasher = Sha256::new();
    hasher.update(b"petunia-sandbox-ssh-key-v1\n");
    hasher.update(trimmed.as_bytes());
    let key_bytes = hasher.finalize();
    let unbound = UnboundKey::new(&AES_256_GCM, &key_bytes)
        .map_err(|_| SandboxError::InvalidInput("failed to initialize AES-256-GCM key".into()))?;
    Ok(LessSafeKey::new(unbound))
}

/// Encrypts a per-user OpenSSH Ed25519 private key PEM using AES-256-GCM with AAD bound to
/// `sandbox_profile`. Output format: `[version=1 (1B) || nonce (12B) || ciphertext+tag]`.
pub fn encrypt_profile_private_key(
    master_secret: &str,
    sandbox_profile: &str,
    private_key_openssh_pem: &str,
) -> Result<Vec<u8>, SandboxError> {
    let key = derive_aes256_key(master_secret)?;
    let rng = SystemRandom::new();
    let mut nonce_bytes = [0u8; NONCE_LEN];
    rng.fill(&mut nonce_bytes)
        .map_err(|_| SandboxError::Unavailable("CSPRNG failure generating AES nonce".into()))?;
    let nonce = Nonce::assume_unique_for_key(nonce_bytes);
    let mut in_out = private_key_openssh_pem.as_bytes().to_vec();
    key.seal_in_place_append_tag(nonce, Aad::from(sandbox_profile.as_bytes()), &mut in_out)
        .map_err(|_| SandboxError::InvalidInput("AES-256-GCM encryption failed".into()))?;

    let mut out = Vec::with_capacity(1 + NONCE_LEN + in_out.len());
    out.push(VERSION_TAG_V1);
    out.extend_from_slice(&nonce_bytes);
    out.extend_from_slice(&in_out);
    Ok(out)
}

/// Decrypts an AES-256-GCM encrypted OpenSSH private key bound via AAD to `sandbox_profile`.
pub fn decrypt_profile_private_key(
    master_secret: &str,
    sandbox_profile: &str,
    ciphertext_blob: &[u8],
) -> Result<String, SandboxError> {
    if ciphertext_blob.len() < 1 + NONCE_LEN + 16 {
        return Err(SandboxError::Integrity(
            "encrypted sandbox SSH key blob is truncated".into(),
        ));
    }
    if ciphertext_blob[0] != VERSION_TAG_V1 {
        return Err(SandboxError::Integrity(format!(
            "unsupported encrypted sandbox SSH key version {}",
            ciphertext_blob[0]
        )));
    }
    let key = derive_aes256_key(master_secret)?;
    let mut nonce_bytes = [0u8; NONCE_LEN];
    nonce_bytes.copy_from_slice(&ciphertext_blob[1..1 + NONCE_LEN]);
    let nonce = Nonce::assume_unique_for_key(nonce_bytes);
    let mut buf = ciphertext_blob[1 + NONCE_LEN..].to_vec();
    let plain = key
        .open_in_place(nonce, Aad::from(sandbox_profile.as_bytes()), &mut buf)
        .map_err(|_| {
            SandboxError::AuthFailed(format!(
                "failed to decrypt sandbox SSH key for {sandbox_profile} (wrong secret or profile AAD mismatch)"
            ))
        })?;
    String::from_utf8(plain.to_vec())
        .map_err(|_| SandboxError::Integrity("decrypted sandbox SSH key is not UTF-8".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Ed25519Keypair;

    #[test]
    fn aes_256_gcm_roundtrip_and_aad_profile_binding() {
        let kp = Ed25519Keypair::generate().unwrap();
        let master = "unit-test-master-secret-at-least-32-bytes-long";
        let blob = encrypt_profile_private_key(master, "employee-0123456789abcdef0123", &kp.private_key_openssh)
            .unwrap();
        let dec = decrypt_profile_private_key(master, "employee-0123456789abcdef0123", &blob).unwrap();
        assert_eq!(dec, kp.private_key_openssh);

        // Wrong profile AAD MUST fail!
        assert!(
            decrypt_profile_private_key(master, "employee-ffffffffffffffffffff", &blob).is_err()
        );
        // Wrong master secret MUST fail!
        assert!(
            decrypt_profile_private_key("different-master-secret-32-bytes", "employee-0123456789abcdef0123", &blob).is_err()
        );
    }
}
