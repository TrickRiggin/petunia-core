// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod crypto;
pub mod mock;
pub mod ssh;

pub use crypto::{decrypt_profile_private_key, encrypt_profile_private_key, random_hex_bytes};
pub use mock::MockSandboxBackend;
pub use ssh::{
    parse_ed25519_private_key, Ed25519Keypair, PreparedEnrollmentKey, ProfileKeyProvider,
    SshPrivateKey, SshSandboxBackend, SshSandboxConfig, StaticProfileKeyProvider,
};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::pin::Pin;
use std::time::Duration;
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio_util::sync::CancellationToken;

/// Maximum artifact transfer size (128 MiB raw bytes, matching companion `sandbox/control.py`).
pub const MAX_ARTIFACT_BYTES: usize = 128 * 1024 * 1024;
/// Raw chunk size for streaming `put_begin`/`get_begin` transfers (1 MiB).
pub const STREAM_CHUNK_BYTES: usize = 1024 * 1024;

#[derive(Debug, Error)]
pub enum SandboxError {
    #[error("sandbox unavailable (fail-closed, zero host fallback): {0}")]
    Unavailable(String),
    #[error("SSH host key verification failed: {0}")]
    HostKeyRejected(String),
    #[error("SSH authentication failed for '{0}'")]
    AuthFailed(String),
    #[error("invalid sandbox input: {0}")]
    InvalidInput(String),
    #[error("sandbox operation rejected: {0}")]
    RemoteError(String),
    #[error("artifact integrity check failed: {0}")]
    Integrity(String),
    #[error("sandbox operation timed out")]
    Timeout,
    #[error("sandbox operation cancelled")]
    Cancelled,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProvisionedWorkspace {
    pub profile: String,
    pub username: String,
    pub workspace: String,
}

#[derive(Debug, Clone)]
pub struct ExecRequest {
    pub command: String,
    pub stdin: Option<Vec<u8>>,
    pub timeout: Duration,
    pub max_stdout_bytes: usize,
    pub max_stderr_bytes: usize,
}

impl ExecRequest {
    pub fn shell(command: impl Into<String>) -> Self {
        Self {
            command: command.into(),
            stdin: None,
            timeout: Duration::from_secs(120),
            max_stdout_bytes: 512 * 1024,
            max_stderr_bytes: 256 * 1024,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExecResult {
    pub exit_code: i32,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub stdout_truncated: bool,
    pub stderr_truncated: bool,
    pub timed_out: bool,
    pub cancelled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArtifactMeta {
    pub profile: String,
    pub relative_path: String,
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct PrunePolicy {
    pub token_ttl_secs: u64,
    pub tmp_ttl_secs: u64,
    pub inputs_ttl_secs: u64,
}

impl Default for PrunePolicy {
    fn default() -> Self {
        Self {
            token_ttl_secs: 300,
            tmp_ttl_secs: 3600,
            inputs_ttl_secs: 7 * 86_400,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PruneReport {
    pub profile: String,
    pub removed_tokens: u64,
    pub removed_tmp: u64,
    pub removed_inputs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SandboxHealth {
    pub reachable: bool,
    pub protocol: String,
    pub supports_chunked: bool,
    pub supports_prune: bool,
    pub max_raw_bytes: u64,
}

pub type BoxAsyncRead<'a> = Pin<Box<dyn AsyncRead + Send + 'a>>;
pub type BoxAsyncWrite<'a> = Pin<Box<dyn AsyncWrite + Send + 'a>>;

/// Pluggable isolated execution & artifact storage backend (`SPEC.md` §7.1).
/// Must ALWAYS fail closed when unreachable—never fall back to host execution.
#[async_trait]
pub trait SandboxBackend: Send + Sync {
    async fn provision(
        &self,
        profile: &str,
        public_key: &str,
    ) -> Result<ProvisionedWorkspace, SandboxError>;

    async fn exec_stream(
        &self,
        profile: &str,
        req: ExecRequest,
        cancel: CancellationToken,
    ) -> Result<ExecResult, SandboxError>;

    async fn put_reader<'a>(
        &'a self,
        profile: &'a str,
        relative_path: &'a str,
        declared_size: Option<u64>,
        reader: BoxAsyncRead<'a>,
    ) -> Result<ArtifactMeta, SandboxError>;

    async fn get_to_writer<'a>(
        &'a self,
        profile: &'a str,
        relative_path: &'a str,
        writer: BoxAsyncWrite<'a>,
    ) -> Result<ArtifactMeta, SandboxError>;

    async fn prune(
        &self,
        profile: &str,
        policy: PrunePolicy,
    ) -> Result<PruneReport, SandboxError>;

    async fn health(&self) -> Result<SandboxHealth, SandboxError>;

    async fn put_bytes(
        &self,
        profile: &str,
        relative_path: &str,
        data: &[u8],
    ) -> Result<ArtifactMeta, SandboxError> {
        let len = data.len() as u64;
        let cursor = std::io::Cursor::new(data);
        self.put_reader(profile, relative_path, Some(len), Box::pin(cursor))
            .await
    }

    async fn get_bytes(
        &self,
        profile: &str,
        relative_path: &str,
    ) -> Result<(ArtifactMeta, Vec<u8>), SandboxError> {
        let mut buf = Vec::new();
        let meta = self
            .get_to_writer(profile, relative_path, Box::pin(&mut buf))
            .await?;
        Ok((meta, buf))
    }
}

/// Strict client-side profile validation matching `sandbox/control.py`: `employee-<20 lowercase hex>`.
pub fn validate_profile_name(profile: &str) -> Result<(), SandboxError> {
    let Some(suffix) = profile.strip_prefix("employee-") else {
        return Err(SandboxError::InvalidInput(format!(
            "invalid sandbox profile '{profile}'"
        )));
    };
    if suffix.len() != 20
        || !suffix
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(SandboxError::InvalidInput(format!(
            "invalid sandbox profile '{profile}'"
        )));
    }
    Ok(())
}

/// Strict client-side relative workspace path validation matching `sandbox/control.py`.
pub fn validate_relative_path(relative: &str) -> Result<(), SandboxError> {
    if relative.is_empty()
        || relative.len() > 1024
        || relative.starts_with('/')
        || relative.contains('\\')
        || relative.contains('\0')
    {
        return Err(SandboxError::InvalidInput(
            "path must be a safe relative path inside the workspace".into(),
        ));
    }
    for part in relative.split('/') {
        if part.is_empty() || part == "." || part == ".." {
            return Err(SandboxError::InvalidInput(
                "path must not contain empty, '.', or '..' segments".into(),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_profile_and_relative_paths() {
        assert!(validate_profile_name("employee-0123456789abcdef0123").is_ok());
        assert!(validate_profile_name("employee-0123456789ABCDEF0123").is_err());
        assert!(validate_profile_name("root").is_err());
        assert!(validate_profile_name("employee-short").is_err());

        assert!(validate_relative_path("inputs/report.csv").is_ok());
        assert!(validate_relative_path("/etc/passwd").is_err());
        assert!(validate_relative_path("../other/secret").is_err());
        assert!(validate_relative_path("a/../b").is_err());
        assert!(validate_relative_path("a//b").is_err());
        assert!(validate_relative_path("a\\b").is_err());
    }
}
